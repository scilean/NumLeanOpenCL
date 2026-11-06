// The device-buffer pool. Some drivers make the first use of a freshly created buffer expensive (on an
// NVIDIA RTX 5070 Ti about 90–240 µs per `clCreateBuffer`, against 3 µs for a kernel on a buffer that
// exists), and the library allocates per operation (partial sums, pending scalars, unshared outputs). So
// plain read-write buffers (`CL_MEM_READ_WRITE`, no host pointer) are allocated in size classes, and a
// released one is kept and handed to the next request of its class instead of being freed.
//
// Safety: there is one in-order queue (plan rule 4), so every command of a later owner runs after every
// command of the earlier one; a buffer may be pooled while commands that use it are pending. The contents
// of a new buffer are unspecified in OpenCL anyway. Nothing observable changes: the counters count requests
// (`allocations` is the same with or without the pool), results and syncs are the same.
//
// The pool holds at most `global memory / 16` bytes by default (`NUMLEAN_OPENCL_POOL_BYTES` overrides it; 0
// disables the pool) and 64 buffers per class; beyond that, released buffers are freed. Size classes round
// small requests up by at most 25% and requests above 1 MiB to a multiple of 64 KiB.
//
// Running out of device memory gives the pool back: a failed `clCreateBuffer` drains it and is retried once,
// and so is every enqueue that fails with CL_MEM_OBJECT_ALLOCATION_FAILURE / CL_OUT_OF_RESOURCES
// (`NUMLEANOPENCL_ENQUEUE`), which is where drivers that defer allocations (NVIDIA) report it.
// `OpenCL.trimBufferPool` frees everything.
#include "numleanopencl.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define POOL_MAX_CLASSES 256
#define POOL_MAX_PER_CLASS 64

typedef struct {
    size_t size;  // the class size in bytes (0: unused slot)
    size_t n;
    cl_mem mems[POOL_MAX_PER_CLASS];
} pool_bucket;

static pthread_mutex_t g_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
static pool_bucket g_buckets[POOL_MAX_CLASSES];
static size_t g_pooled_bytes = 0;

size_t numleanopencl_pool_class(size_t bytes) {
    if (bytes <= 256) return 256;
    // Large buffers: a multiple of 64 KiB, so a big tensor wastes at most 64 KiB of device memory (an
    // iterative computation requests the same sizes again, which is what the pool serves).
    if (bytes > ((size_t)1 << 20)) return (bytes + 0xFFFF) & ~(size_t)0xFFFF;
    // Small buffers: steps of a quarter of the largest power of two below `bytes` (at most 25% more).
    size_t b = bytes - 1;
    size_t hp = (size_t)1 << (63 - __builtin_clzll((unsigned long long)b));
    size_t step = hp / 4;
    return (bytes + step - 1) / step * step;
}

// The most bytes the pool keeps: `NUMLEAN_OPENCL_POOL_BYTES` (a decimal byte count, optionally with a suffix
// K, M or G; 0 disables the pool), else a sixteenth of the device's global memory. Read once.
static size_t pool_budget(void) {
    static _Atomic long long budget = -1;
    long long b = atomic_load_explicit(&budget, memory_order_relaxed);
    if (b >= 0) return (size_t)b;
    const char* env = getenv("NUMLEAN_OPENCL_POOL_BYTES");
    if (env && *env) {
        char* end = NULL;
        unsigned long long v = strtoull(env, &end, 10);
        if (end && (*end == 'K' || *end == 'k')) v <<= 10;
        else if (end && (*end == 'M' || *end == 'm')) v <<= 20;
        else if (end && (*end == 'G' || *end == 'g')) v <<= 30;
        b = (long long)v;
    } else {
        const numleanopencl_runtime* rt = numleanopencl_rt();
        if (!rt) return (size_t)256 << 20;  // before init: not cached
        b = rt->global_mem_size > 0 ? (long long)(rt->global_mem_size / 16) : (256LL << 20);
    }
    atomic_store_explicit(&budget, b, memory_order_relaxed);
    return (size_t)b;
}

static pool_bucket* find_bucket_locked(size_t size, int create) {
    pool_bucket* free_slot = NULL;
    for (size_t i = 0; i < POOL_MAX_CLASSES; i++) {
        if (g_buckets[i].size == size) return &g_buckets[i];
        if (!free_slot && g_buckets[i].size == 0) free_slot = &g_buckets[i];
    }
    if (create && free_slot) {
        free_slot->size = size;
        free_slot->n = 0;
        return free_slot;
    }
    return NULL;
}

cl_mem numleanopencl_pool_take(size_t class_size) {
    cl_mem m = NULL;
    pthread_mutex_lock(&g_pool_mutex);
    pool_bucket* b = find_bucket_locked(class_size, 0);
    if (b && b->n > 0) {
        m = b->mems[--b->n];
        g_pooled_bytes -= class_size;
    }
    pthread_mutex_unlock(&g_pool_mutex);
    return m;
}

void numleanopencl_release_mem(cl_mem m) {
    if (!m) return;
    cl_mem_flags flags = 0;
    size_t size = 0;
    void* host = NULL;
    if (clGetMemObjectInfo(m, CL_MEM_FLAGS, sizeof flags, &flags, NULL) != CL_SUCCESS ||
        clGetMemObjectInfo(m, CL_MEM_SIZE, sizeof size, &size, NULL) != CL_SUCCESS ||
        clGetMemObjectInfo(m, CL_MEM_HOST_PTR, sizeof host, &host, NULL) != CL_SUCCESS || flags != CL_MEM_READ_WRITE ||
        host != NULL || size != numleanopencl_pool_class(size)) {
        clReleaseMemObject(m);
        return;
    }
    int kept = 0;
    pthread_mutex_lock(&g_pool_mutex);
    if (g_pooled_bytes + size <= pool_budget()) {
        pool_bucket* b = find_bucket_locked(size, 1);
        if (b && b->n < POOL_MAX_PER_CLASS) {
            b->mems[b->n++] = m;
            g_pooled_bytes += size;
            kept = 1;
        }
    }
    pthread_mutex_unlock(&g_pool_mutex);
    if (!kept) clReleaseMemObject(m);
}

// ---------------------------------------------------------------------------------------------
// Pinned staging for large uploads. A `CL_MEM_COPY_HOST_PTR` buffer, or a write from pageable memory,
// moves about 4–5 GB/s on an RTX 5070 Ti; a non-blocking write whose source is page-locked memory 12–16
// GB/s. Page-locked blocks are buffers made with `CL_MEM_ALLOC_HOST_PTR` and mapped once, on a side queue
// (so the blocking map waits for nothing on the main queue: no hidden sync). An upload copies the bytes into
// a free block and enqueues a non-blocking `clEnqueueWriteBuffer` from the block's host pointer (the main
// queue never uses the block's `cl_mem`, which stays mapped); an event callback puts the block back when the
// write has completed. At most 256 MB of blocks; beyond that, uploads take the plain path.
// ---------------------------------------------------------------------------------------------

#define PIN_BUDGET ((size_t)256 << 20)

typedef struct pin_block {
    cl_mem mem;
    void* ptr;
    size_t size;
    struct pin_block* next;
} pin_block;

static pin_block* g_pin_free = NULL;
static size_t g_pin_total = 0;
static cl_command_queue g_side_queue = NULL;

static pin_block* pin_take_locked(size_t cls) {
    for (pin_block** pp = &g_pin_free; *pp; pp = &(*pp)->next)
        if ((*pp)->size == cls) {
            pin_block* b = *pp;
            *pp = b->next;
            b->next = NULL;
            return b;
        }
    if (g_pin_total + cls > PIN_BUDGET) return NULL;
    const numleanopencl_runtime* rt = numleanopencl_rt();
    if (!rt) return NULL;
    cl_int e;
    if (!g_side_queue) {
        g_side_queue = clCreateCommandQueueWithProperties(rt->context, rt->device, NULL, &e);
        if (e != CL_SUCCESS) {
            g_side_queue = NULL;
            return NULL;
        }
    }
    cl_mem m = clCreateBuffer(rt->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, cls, NULL, &e);
    if (e != CL_SUCCESS) return NULL;
    void* ptr = clEnqueueMapBuffer(g_side_queue, m, CL_TRUE, CL_MAP_WRITE, 0, cls, 0, NULL, NULL, &e);
    if (e != CL_SUCCESS || !ptr) {
        clReleaseMemObject(m);
        return NULL;
    }
    pin_block* b = malloc(sizeof *b);
    if (!b) lean_internal_panic_out_of_memory();
    b->mem = m;
    b->ptr = ptr;
    b->size = cls;
    b->next = NULL;
    g_pin_total += cls;
    return b;
}

static void pin_give_back(pin_block* b) {
    pthread_mutex_lock(&g_pool_mutex);
    b->next = g_pin_free;
    g_pin_free = b;
    pthread_mutex_unlock(&g_pool_mutex);
}

static void CL_CALLBACK pin_done(cl_event ev, cl_int status, void* p) {
    (void)ev;
    (void)status;
    pin_give_back((pin_block*)p);
}

cl_int numleanopencl_upload_pinned(cl_mem dst, const void* src, size_t len) {
    size_t cls = numleanopencl_pool_class(len);
    pthread_mutex_lock(&g_pool_mutex);
    pin_block* b = pin_take_locked(cls);
    pthread_mutex_unlock(&g_pool_mutex);
    if (!b) return CL_OUT_OF_RESOURCES;
    memcpy(b->ptr, src, len);
    cl_event ev;
    cl_int e;
    NUMLEANOPENCL_ENQUEUE(e, clEnqueueWriteBuffer(numleanopencl_queue(), dst, CL_FALSE, 0, len, b->ptr, 0, NULL, &ev));
    if (e != CL_SUCCESS) {
        pin_give_back(b);
        return e;
    }
    if (clSetEventCallback(ev, CL_COMPLETE, pin_done, b) != CL_SUCCESS) {
        clWaitForEvents(1, &ev);
        numleanopencl_count_host_sync();
        pin_give_back(b);
    }
    clReleaseEvent(ev);
    return CL_SUCCESS;
}

int numleanopencl_pool_relieve(void) {
    pthread_mutex_lock(&g_pool_mutex);
    int any = g_pooled_bytes > 0 || g_pin_free != NULL;
    pthread_mutex_unlock(&g_pool_mutex);
    if (any) numleanopencl_pool_drain();
    return any;
}

void numleanopencl_pool_drain(void) {
    pthread_mutex_lock(&g_pool_mutex);
    for (size_t i = 0; i < POOL_MAX_CLASSES; i++) {
        for (size_t k = 0; k < g_buckets[i].n; k++) clReleaseMemObject(g_buckets[i].mems[k]);
        g_buckets[i].n = 0;
        g_buckets[i].size = 0;
    }
    g_pooled_bytes = 0;
    // Free pinned blocks (blocks still in flight come back later and stay pooled).
    pin_block* pins = g_pin_free;
    g_pin_free = NULL;
    cl_command_queue side = g_side_queue;
    for (pin_block* b = pins; b; b = b->next) g_pin_total -= b->size;
    pthread_mutex_unlock(&g_pool_mutex);
    while (pins) {
        pin_block* next = pins->next;
        if (side) clEnqueueUnmapMemObject(side, pins->mem, pins->ptr, 0, NULL, NULL);
        clReleaseMemObject(pins->mem);
        free(pins);
        pins = next;
    }
    if (side) clFinish(side);
}

// `NumLean.OpenCL.trimBufferPool : IO Unit`: frees every pooled buffer.
LEAN_EXPORT lean_obj_res numleanopencl_trim_buffer_pool(lean_obj_arg world) {
    (void)world;
    numleanopencl_pool_drain();
    return lean_io_result_mk_ok(lean_box(0));
}

// `NumLean.OpenCL.bufferPoolBytes : IO Nat`: the bytes held by the pool.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_pool_bytes(lean_obj_arg world) {
    (void)world;
    pthread_mutex_lock(&g_pool_mutex);
    size_t n = g_pooled_bytes;
    pthread_mutex_unlock(&g_pool_mutex);
    return lean_io_result_mk_ok(lean_usize_to_nat(n));
}
