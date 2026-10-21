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
#include <stdio.h>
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

// ---------------------------------------------------------------------------------------------
// `uninit`, `replicateInto` and the fill kernel
// ---------------------------------------------------------------------------------------------

cl_int numleanopencl_fill(cl_mem dst, size_t elem_bytes, size_t count, const void* host_pattern,
                          cl_mem dev_pattern, char* err, size_t errlen) {
    char opts[64];
    snprintf(opts, sizeof opts, "-DELEM_BYTES=%zu", elem_bytes);
    numleanopencl_kernel* k = numleanopencl_get_kernel("fill", opts, "fill", err, errlen);
    if (!k) return CL_BUILD_PROGRAM_FAILURE;
    cl_mem pattern_mem = dev_pattern;
    cl_int e = CL_SUCCESS;
    const void* by_value = host_pattern;
    if (host_pattern && elem_bytes > NUMLEANOPENCL_MAX_BY_VALUE_BYTES) {
        // Too large for a kernel argument: a small counted upload.
        if (!numleanopencl_ensure_init()) return CL_INVALID_CONTEXT;
        pattern_mem = numleanopencl_alloc(elem_bytes, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (void*)host_pattern, &e);
        if (!pattern_mem) return e;
        numleanopencl_count_bytes_up(elem_bytes);
        by_value = NULL;
    }
    cl_ulong n = (cl_ulong)count;
    cl_int on_device = by_value == NULL;
    cl_mem null_mem = NULL;
    // With the pattern on the device the by-value argument is not read: pass zeros. Above the
    // limit the kernel's `value` is a one-byte placeholder.
    size_t value_bytes = elem_bytes > NUMLEANOPENCL_MAX_BY_VALUE_BYTES ? 1 : elem_bytes;
    void* zeros = NULL;
    if (on_device) {
        zeros = calloc(1, value_bytes);
        if (!zeros) lean_internal_panic_out_of_memory();
    }
    numleanopencl_arg args[5] = {
        {sizeof dst, &dst},
        {sizeof n, &n},
        {value_bytes, on_device ? (const void*)zeros : by_value},
        {sizeof(cl_mem), on_device ? &pattern_mem : &null_mem},
        {sizeof on_device, &on_device},
    };
    e = numleanopencl_launch(k, 5, args, 1, &count, NULL);
    free(zeros);
    if (pattern_mem != dev_pattern) clReleaseMemObject(pattern_mem);
    return e;
}

static lean_obj_res host_default(void) {
    return lean_mk_empty_byte_array(lean_box(0));
}

// `CLBuffer.uninit (m : @& Nat) : CLBuffer (Uninitialized n)`: one allocation of `m * n` bytes,
// not written, no kernel. Size 0: an empty buffer object, no OpenCL call. On failure it panics and
// returns an empty host buffer.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_uninit(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg m) {
    (void)inst;
    size_t eb = numleanopencl_elem_bytes(n);
    if (!lean_is_scalar(m)) lean_internal_panic_out_of_memory();
    size_t count = lean_unbox(m);
    if (count == 0) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    if (count > SIZE_MAX / eb) lean_internal_panic_out_of_memory();
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(host_default());
    size_t bytes = count * eb;
    cl_int err;
    cl_mem mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE, NULL, &err);
    if (!mem) return numleanopencl_panic_cl(host_default(), "clCreateBuffer", err);
    return numleanopencl_buffer_box(mem, eb, count, bytes);
}

// `CLBuffer.replicateInto (xs : CLBuffer (Uninitialized n)) (pattern : @& Buffer K) h`. `xs` is
// owned. If it is an exclusive buffer object, the fill kernel writes into its `cl_mem` and `xs`
// itself is returned: no allocation. Otherwise (shared, a host view) a new buffer is allocated and
// `xs` released. Size 0: no kernel. One launch, no sync, 0 bytes up for a pattern up to
// `NUMLEANOPENCL_MAX_BY_VALUE_BYTES`.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_replicate_into(b_lean_obj_arg n, b_lean_obj_arg inst,
                                                             lean_obj_arg xs, b_lean_obj_arg pattern) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    size_t eb = v.elem_bytes;
    size_t count = v.count;
    if (lean_sarray_size(pattern) < eb) lean_internal_panic("NumLeanOpenCL: replicateInto: pattern shorter than an element");
    if (count == 0) {
        if (!v.is_host) return xs;
        lean_dec(xs);
        return numleanopencl_buffer_box(NULL, eb, 0, 0);
    }
    char err[4096];
    cl_int e;
    if (!v.is_host && lean_is_exclusive(xs)) {
        e = numleanopencl_fill(v.mem, eb, count, lean_sarray_cptr(pattern), NULL, err, sizeof err);
        if (e == CL_SUCCESS) return xs;
        if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(xs, err);
        return numleanopencl_panic_cl(xs, "fill kernel", e);
    }
    lean_dec(xs);
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(host_default());
    size_t bytes = count * eb;
    cl_mem mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE, NULL, &e);
    if (!mem) return numleanopencl_panic_cl(host_default(), "clCreateBuffer", e);
    lean_object* r = numleanopencl_buffer_box(mem, eb, count, bytes);
    e = numleanopencl_fill(mem, eb, count, lean_sarray_cptr(pattern), NULL, err, sizeof err);
    if (e == CL_SUCCESS) return r;
    if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(r, err);
    return numleanopencl_panic_cl(r, "fill kernel", e);
}
