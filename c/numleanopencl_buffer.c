// The buffer external class (plan rule 1): `CLBuffer K` at run time, and its first externs
// `ofBuffer`, `toBuffer`, `size` (`NumLeanOpenCL/Data/CLBuffer/Basic.lean`).
//
// Every extern on `CLBuffer K` is called `f(n, inst, x, ...)`: `n` is the element byte size (a
// boxed `Nat`) and `inst` the `ByteRepr K n` instance, both borrowed (`{n : @& Nat} [inst : @&
// ByteRepr K n]`), so they are never `lean_dec`ed here. A `CLBuffer K` argument is the buffer
// external object or, by rule 1, a host `ByteArray`; `numleanopencl_view_of` is the only place
// that tells them apart.
#include "numleanopencl.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------------------------
// The external class
// ---------------------------------------------------------------------------------------------

// Releasing a `cl_mem` is safe while commands that use it are pending: OpenCL frees the memory
// once they complete.
static void buffer_finalize(void* p) {
    numleanopencl_buffer* b = (numleanopencl_buffer*)p;
    if (b->mem) clReleaseMemObject(b->mem);
    free(b);
}

// The payload holds no Lean objects.
static void buffer_foreach(void* p, b_lean_obj_arg f) {
    (void)p;
    (void)f;
}

static lean_external_class* g_buffer_class = NULL;
static pthread_once_t g_class_once = PTHREAD_ONCE_INIT;

static void register_class(void) {
    g_buffer_class = lean_register_external_class(buffer_finalize, buffer_foreach);
}

static lean_external_class* buffer_class(void) {
    pthread_once(&g_class_once, register_class);
    return g_buffer_class;
}

lean_obj_res numleanopencl_buffer_box(cl_mem mem, size_t elem_bytes, size_t count, size_t capacity) {
    numleanopencl_buffer* b = (numleanopencl_buffer*)malloc(sizeof *b);
    if (!b) lean_internal_panic_out_of_memory();
    b->mem = mem;
    b->elem_bytes = elem_bytes;
    b->count = count;
    b->capacity = capacity;
    return lean_alloc_external(buffer_class(), b);
}

// ---------------------------------------------------------------------------------------------
// Views and allocation
// ---------------------------------------------------------------------------------------------

size_t numleanopencl_elem_bytes(b_lean_obj_arg n) {
    // `NeZero n`, and an element larger than the address space cannot exist.
    if (!lean_is_scalar(n) || lean_unbox(n) == 0) lean_internal_panic("NumLeanOpenCL: bad element size");
    return lean_unbox(n);
}

void numleanopencl_view_of(b_lean_obj_arg n, b_lean_obj_arg x, numleanopencl_view* v) {
    size_t eb = numleanopencl_elem_bytes(n);
    v->elem_bytes = eb;
    v->temp = NULL;
    if (lean_is_sarray(x)) {
        v->is_host = 1;
        v->count = lean_sarray_size(x) / eb;
        v->host = lean_sarray_cptr(x);
        v->mem = NULL;
    } else if (lean_is_external(x) && lean_get_external_class(x) == buffer_class()) {
        numleanopencl_buffer* b = (numleanopencl_buffer*)lean_get_external_data(x);
        if (b->elem_bytes != eb) lean_internal_panic("NumLeanOpenCL: buffer element size mismatch");
        v->is_host = 0;
        v->count = b->count;
        v->host = NULL;
        v->mem = b->mem;
    } else {
        lean_internal_panic("NumLeanOpenCL: a CLBuffer is neither a buffer object nor a ByteArray");
    }
}

cl_mem numleanopencl_alloc(size_t bytes, cl_mem_flags flags, void* host_ptr, cl_int* err) {
    cl_mem mem = clCreateBuffer(numleanopencl_context(), flags, bytes, host_ptr, err);
    if (*err != CL_SUCCESS) return NULL;
    numleanopencl_count_allocation();
    return mem;
}

// An upload never reads Lean memory after the call returns and never enqueues a blocking write
// (in the in-order queue that waits for every earlier command: a hidden sync). With
// `CL_MEM_COPY_HOST_PTR` the bytes are copied while `clCreateBuffer` runs, outside the queue.
static cl_mem upload(const uint8_t* bytes, size_t len, cl_int* err) {
    if (!numleanopencl_ensure_init()) {
        *err = CL_INVALID_CONTEXT;
        return NULL;
    }
    cl_mem mem = numleanopencl_alloc(len, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, (void*)bytes, err);
    if (mem) numleanopencl_count_bytes_up(len);
    return mem;
}

cl_int numleanopencl_view_device_mem(numleanopencl_view* v, cl_mem* out) {
    if (!v->is_host || v->count == 0) {
        *out = v->mem;
        return CL_SUCCESS;
    }
    if (!v->temp) {
        cl_int err;
        v->temp = upload(v->host, v->count * v->elem_bytes, &err);
        if (!v->temp) return err;
    }
    *out = v->mem = v->temp;
    return CL_SUCCESS;
}

void numleanopencl_view_release(numleanopencl_view* v) {
    if (v->temp) clReleaseMemObject(v->temp);
    v->temp = NULL;
    if (v->is_host) v->mem = NULL;
}

// ---------------------------------------------------------------------------------------------
// `ofBuffer`, `toBuffer`, `size`
// ---------------------------------------------------------------------------------------------

// `CLBuffer.ofBuffer (b : @& Buffer K) : CLBuffer K`. One allocation and `count * n` bytes up
// (trailing bytes of `b` are not uploaded), no sync. Size 0: an empty buffer object, no OpenCL
// call. On failure it panics and returns `b` itself, the host view, which is the same value.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_of_buffer(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg b) {
    (void)inst;
    size_t eb = numleanopencl_elem_bytes(n);
    size_t count = lean_sarray_size(b) / eb;
    if (count == 0) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    if (!numleanopencl_ensure_init()) {
        lean_inc(b);
        return numleanopencl_panic_init(b);
    }
    size_t bytes = count * eb;
    cl_int err;
    cl_mem mem = upload(lean_sarray_cptr(b), bytes, &err);
    if (!mem) {
        lean_inc(b);
        return numleanopencl_panic_cl(b, "clCreateBuffer", err);
    }
    return numleanopencl_buffer_box(mem, eb, count, bytes);
}

// `CLBuffer.toBuffer (x : @& CLBuffer K) : Buffer K`. A blocking read into a fresh `ByteArray` of
// `count * n` bytes: one host sync and the bytes down. Size 0 and a host view: no sync, no
// OpenCL call (a host view is returned as it is).
LEAN_EXPORT lean_obj_res numleanopencl_buffer_to_buffer(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg x) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, x, &v);
    if (v.is_host) {
        lean_inc(x);
        return x;
    }
    size_t bytes = v.count * v.elem_bytes;
    lean_object* r = lean_alloc_sarray(1, bytes, bytes);
    if (bytes == 0) return r;
    // A non-empty buffer object exists only after a successful init.
    cl_int err = clEnqueueReadBuffer(numleanopencl_queue(), v.mem, CL_TRUE, 0, bytes, lean_sarray_cptr(r), 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        memset(lean_sarray_cptr(r), 0, bytes);
        return numleanopencl_panic_cl(r, "clEnqueueReadBuffer", err);
    }
    numleanopencl_count_host_sync();
    numleanopencl_count_bytes_down(bytes);
    return r;
}

// `CLBuffer.size (x : @& CLBuffer K) : Nat`: from the metadata, no sync, no init.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_size(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg x) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, x, &v);
    return lean_usize_to_nat(v.count);
}

// Test hook `debugHostView (b : @& Buffer K) : CLBuffer K` (in the tests): returns `b`, a host
// `ByteArray` where a buffer object is expected (rule 1).
LEAN_EXPORT lean_obj_res numleanopencl_debug_host_view(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg b) {
    (void)n;
    (void)inst;
    lean_inc(b);
    return b;
}
