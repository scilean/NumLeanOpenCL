/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// The buffer external class (design rule 1): `CLBuffer K` at run time, and its first externs
// `ofBuffer`, `toBuffer`, `size` (`NumLeanOpenCL/Data/CLBuffer/Basic.lean`).
//
// Every extern on `CLBuffer K` is called `f(n, inst, x, ...)`: `n` is the element byte size (a
// boxed `Nat`) and `inst` the `ByteRepr K n` instance, both borrowed (`{n : @& Nat} [inst : @&
// ByteRepr K n]`), so they are never `lean_dec`ed here. A `CLBuffer K` argument is the buffer
// external object or, by rule 1, a host `ByteArray`; `numleanopencl_view_of` is the only place
// that tells them apart. The device scalars of `numleanopencl_scalar.c` are one-element buffers of
// this kind, or host `ByteArray`s; scalar kernel results are such buffers too, and are reused in place when exclusive (`CLComplex32` results too).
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
    _Atomic uint32_t* h = atomic_load_explicit(&b->holders, memory_order_acquire);
    if (h) {
        // the memory is released by the last object that holds it
        if (atomic_fetch_sub_explicit(h, 1, memory_order_acq_rel) == 1) {
            free(h);
            if (b->mem) numleanopencl_release_mem(b->mem);
        }
    } else if (b->mem) {
        numleanopencl_release_mem(b->mem);
    }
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
    atomic_init(&b->holders, NULL);
    return lean_alloc_external(buffer_class(), b);
}

int numleanopencl_buffer_exclusive(b_lean_obj_arg x) {
    if (!lean_is_exclusive(x)) return 0;
    numleanopencl_buffer* b = (numleanopencl_buffer*)lean_get_external_data(x);
    _Atomic uint32_t* h = atomic_load_explicit(&b->holders, memory_order_acquire);
    return !h || atomic_load_explicit(h, memory_order_acquire) == 1;
}

// `CLBuffer.reinterpretObj (x : CLBufferObj) (newElemBytes : @& Nat) : CLBufferObj`: the same bytes read as
// elements of `newElemBytes` bytes: `count * elem_bytes / newElemBytes` elements (whole ones). **No copy**:
// * a host `ByteArray` is returned as it is (its elements are read at the size of the type of the caller);
// * an exclusive Lean object is changed in place (the element size and the count) and returned;
// * for a shared Lean object a second buffer object on the same `cl_mem` is made (no allocation, no OpenCL
//   call) and counted as a holder of the memory: neither object is written in place while the other lives
//   (`numleanopencl_buffer_exclusive`; a write to one of them copies it on the device first, as for any shared
//   buffer), and the memory is released when both are gone.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_reinterpret(lean_obj_arg x, b_lean_obj_arg new_eb_obj) {
    size_t neb = numleanopencl_elem_bytes(new_eb_obj);
    if (lean_is_sarray(x)) return x;
    if (!lean_is_external(x) || lean_get_external_class(x) != buffer_class())
        lean_internal_panic("NumLeanOpenCL: reinterpret: not a buffer");
    numleanopencl_buffer* b = (numleanopencl_buffer*)lean_get_external_data(x);
    size_t count = b->count * b->elem_bytes / neb;
    if (b->elem_bytes == neb) return x;
    if (lean_is_exclusive(x)) {
        b->elem_bytes = neb;
        b->count = count;
        return x;
    }
    // shared: a second object on the same memory, with the counter of the holders
    _Atomic uint32_t* h = atomic_load_explicit(&b->holders, memory_order_acquire);
    if (!h) {
        _Atomic uint32_t* fresh = (_Atomic uint32_t*)malloc(sizeof *fresh);
        if (!fresh) lean_internal_panic_out_of_memory();
        atomic_init(fresh, 1);  // the object `x`
        _Atomic uint32_t* expected = NULL;
        if (atomic_compare_exchange_strong_explicit(&b->holders, &expected, fresh, memory_order_acq_rel,
                                                    memory_order_acquire)) {
            h = fresh;
        } else {
            free(fresh);
            h = expected;
        }
    }
    atomic_fetch_add_explicit(h, 1, memory_order_acq_rel);
    numleanopencl_buffer* r = (numleanopencl_buffer*)malloc(sizeof *r);
    if (!r) lean_internal_panic_out_of_memory();
    r->mem = b->mem;
    r->elem_bytes = neb;
    r->count = count;
    r->capacity = b->capacity;
    atomic_init(&r->holders, h);
    lean_dec(x);
    return lean_alloc_external(buffer_class(), r);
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
        if (b->elem_bytes != eb) {
            char msg[128];
            snprintf(msg, sizeof msg, "NumLeanOpenCL: buffer element size mismatch (buffer %zu bytes, expected %zu)",
                     b->elem_bytes, eb);
            lean_internal_panic(msg);
        }
        v->is_host = 0;
        v->count = b->count;
        v->host = NULL;
        v->mem = b->mem;
    } else {
        lean_internal_panic("NumLeanOpenCL: a CLBuffer is neither a buffer object nor a ByteArray");
    }
}

static cl_int write_staged_uncounted(cl_mem mem, size_t offset, const void* src, size_t len);

// Uploads up to this size go to a pooled buffer by a staged non-blocking write instead of a fresh
// `CL_MEM_COPY_HOST_PTR` buffer (on an RTX 5070 Ti about 8 µs against 270–380 µs per small upload).
#define NUMLEANOPENCL_SMALL_UPLOAD_BYTES ((size_t)64 << 10)
// Uploads from this size go through the transfer queue (`numleanopencl_upload_xfer`) when there is one.
#define NUMLEANOPENCL_XFER_UPLOAD_BYTES ((size_t)4 << 20)

// A plain read-write buffer of at least `bytes` bytes, from the pool or new (its size class). Not counted.
static cl_mem alloc_plain(size_t bytes, cl_int* err) {
    size_t cls = numleanopencl_pool_class(bytes);
    cl_mem mem = numleanopencl_pool_take(cls);
    if (mem) {
        *err = CL_SUCCESS;
        return mem;
    }
    mem = clCreateBuffer(numleanopencl_context(), CL_MEM_READ_WRITE, cls, NULL, err);
    if (*err != CL_SUCCESS) {
        // Memory held by the pool may be what is missing: free it and retry once.
        numleanopencl_pool_drain();
        mem = clCreateBuffer(numleanopencl_context(), CL_MEM_READ_WRITE, cls, NULL, err);
    }
    return *err == CL_SUCCESS ? mem : NULL;
}

cl_mem numleanopencl_alloc(size_t bytes, cl_mem_flags flags, void* host_ptr, cl_int* err) {
    // Some drivers (NVIDIA) defer the allocation and accept any size in `clCreateBuffer`, failing only
    // at first use. A request beyond the device's global memory can never succeed: reject it here, as
    // the specification's CL_INVALID_BUFFER_SIZE, so that the failure is reported where it happens.
    const numleanopencl_runtime* rt = numleanopencl_rt();
    if (rt && rt->global_mem_size > 0 && bytes > rt->global_mem_size) {
        *err = CL_INVALID_BUFFER_SIZE;
        return NULL;
    }
    cl_mem mem = NULL;
    if (flags == CL_MEM_READ_WRITE && host_ptr == NULL) {
        mem = alloc_plain(bytes, err);
    } else if ((flags & CL_MEM_COPY_HOST_PTR) && host_ptr != NULL) {
        // An upload (the caller counts the bytes up). Instead of a fresh `CL_MEM_COPY_HOST_PTR` buffer (slow on
        // some drivers: the first use of a new buffer, and copies from pageable memory), a plain pooled buffer
        // and a non-blocking write: from a malloc'ed copy for small uploads, from page-locked staging for large
        // ones. The bytes are copied before this returns, and no sync: the in-order queue orders every later
        // command after the write. A large upload without a free staging block takes the plain path below.
        // Large uploads first try the transfer queue (overlap with earlier commands), into a fresh buffer of the
        // size class (pooled when released later).
        if (bytes >= NUMLEANOPENCL_XFER_UPLOAD_BYTES && rt && rt->xfer_queue) {
            size_t cls = numleanopencl_pool_class(bytes);
            cl_event mark = NULL;
            cl_int e2 = CL_SUCCESS;
            cl_mem dst = numleanopencl_pool_take_ordered(cls, &mark);
            if (!dst) dst = clCreateBuffer(numleanopencl_context(), CL_MEM_READ_WRITE, cls, NULL, &e2);
            if (dst && e2 == CL_SUCCESS) {
                cl_int e3 = numleanopencl_upload_xfer(dst, mark, host_ptr, bytes);
                if (mark) clReleaseEvent(mark);
                if (e3 == CL_SUCCESS) {
                    *err = CL_SUCCESS;
                    numleanopencl_count_allocation();
                    return dst;
                }
                // not uploaded: back to the pool (with a new marker), then the paths below
                numleanopencl_release_mem(dst);
            } else if (mark) {
                clReleaseEvent(mark);
            }
        }
        mem = alloc_plain(bytes, err);
        if (mem) {
            cl_int e = bytes <= NUMLEANOPENCL_SMALL_UPLOAD_BYTES ? write_staged_uncounted(mem, 0, host_ptr, bytes)
                                                                 : numleanopencl_upload_pinned(mem, host_ptr, bytes);
            if (e != CL_SUCCESS) {
                numleanopencl_release_mem(mem);
                mem = NULL;
            }
        }
        if (!mem) mem = clCreateBuffer(numleanopencl_context(), flags, bytes, host_ptr, err);
    } else {
        mem = clCreateBuffer(numleanopencl_context(), flags, bytes, host_ptr, err);
    }
    if (!mem) return NULL;
    *err = CL_SUCCESS;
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
    if (v->temp) numleanopencl_release_mem(v->temp);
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
    cl_int err;
    NUMLEANOPENCL_ENQUEUE(err, clEnqueueReadBuffer(numleanopencl_queue(), v.mem, CL_TRUE, 0, bytes, lean_sarray_cptr(r), 0,
                                                   NULL, NULL));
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
    size_t global = numleanopencl_round_global(count);  // `fill.cl` returns beyond `count`
    e = numleanopencl_launch(k, 5, args, 1, &global, NULL);
    free(zeros);
    if (pattern_mem != dev_pattern) numleanopencl_release_mem(pattern_mem);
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
    if (!v.is_host && numleanopencl_buffer_exclusive(xs)) {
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

// ---------------------------------------------------------------------------------------------
// `push`, `pop`
// ---------------------------------------------------------------------------------------------

static void CL_CALLBACK free_staging(cl_event ev, cl_int status, void* staging) {
    (void)ev;
    (void)status;
    free(staging);
}

static cl_int write_staged_uncounted(cl_mem mem, size_t offset, const void* src, size_t len) {
    void* staging = malloc(len);
    if (!staging) lean_internal_panic_out_of_memory();
    memcpy(staging, src, len);
    cl_event ev;
    cl_int e;
    NUMLEANOPENCL_ENQUEUE(e, clEnqueueWriteBuffer(numleanopencl_queue(), mem, CL_FALSE, offset, len, staging, 0, NULL, &ev));
    if (e != CL_SUCCESS) {
        free(staging);
        return e;
    }
    if (clSetEventCallback(ev, CL_COMPLETE, free_staging, staging) != CL_SUCCESS) {
        clWaitForEvents(1, &ev);
        numleanopencl_count_host_sync();
        free(staging);
    }
    clReleaseEvent(ev);
    return CL_SUCCESS;
}

cl_int numleanopencl_write_staged(cl_mem mem, size_t offset, const void* src, size_t len) {
    cl_int e = write_staged_uncounted(mem, offset, src, len);
    if (e == CL_SUCCESS) numleanopencl_count_bytes_up(len);
    return e;
}

static cl_int copy_buffer(cl_mem src, cl_mem dst, size_t bytes) {
    cl_int e;
    NUMLEANOPENCL_ENQUEUE(e, clEnqueueCopyBuffer(numleanopencl_queue(), src, dst, 0, 0, bytes, 0, NULL, NULL));
    return e;
}

// The capacity, in elements, of a buffer grown to hold `count + 1` elements.
static size_t grown_capacity(size_t count) {
    if (count > (SIZE_MAX / 2 - 1)) lean_internal_panic_out_of_memory();
    return 2 * count + 1;
}

// The element source of a push or a set: a view with at least one element, whose first element is
// placed in the destination. Host: its bytes; device: the first element of its `cl_mem`.
// Writes `elem_bytes` bytes at byte offset `off` of `dst`: a staged non-blocking write for host
// bytes (`elem_bytes` bytes up), a `clEnqueueCopyBuffer` for device memory (0 bytes up, no sync: the
// in-order queue orders it after the command that wrote the source).
static cl_int place_elem(const numleanopencl_view* e, cl_mem dst, size_t off) {
    if (e->is_host) return numleanopencl_write_staged(dst, off, e->host, e->elem_bytes);
    cl_int r;
    NUMLEANOPENCL_ENQUEUE(r, clEnqueueCopyBuffer(numleanopencl_queue(), e->mem, dst, 0, off, e->elem_bytes, 0, NULL, NULL));
    return r;
}

// The view of a (borrowed) scalar object `x` of element size `eb`: a host `ByteArray` of exactly
// `eb` bytes or a buffer object with exactly one element. Anything else is an internal panic.
static void scalar_view_of(size_t eb, b_lean_obj_arg x, numleanopencl_view* e) {
    numleanopencl_view_of(lean_box(eb), x, e);
    if (e->is_host ? lean_sarray_size(x) != eb : e->count != 1)
        lean_internal_panic("NumLeanOpenCL: a device scalar is not exactly one element");
}

// The body of `pushPattern` and `pushElem`: appends the first element of the view `e`. `xs` is
// owned.
// * Exclusive buffer object with room (`(count + 1) * n <= capacity`; an empty one with capacity
//   from `emptyWithCapacity` or `pop` counts): the element is placed at offset `count * n`, the
//   count is bumped and `xs` is returned: no allocation, no copy.
// * Otherwise a new buffer of `2 * count + 1` elements is allocated, the old contents are copied
//   on the device (`clEnqueueCopyBuffer`; the old `cl_mem` is released with `xs`, which is safe with
//   pending commands) and the element is placed: 1 allocation. A host view (rule 1) is first
//   written to the new buffer by a staged write instead of the copy.
// On failure it panics and returns `xs`.
static lean_obj_res push_view(lean_obj_arg xs, const numleanopencl_view* e) {
    numleanopencl_view v;
    numleanopencl_view_of(lean_box(e->elem_bytes), xs, &v);
    size_t eb = v.elem_bytes;
    size_t count = v.count;
    cl_int err;
    if (!v.is_host && numleanopencl_buffer_exclusive(xs)) {
        numleanopencl_buffer* b = (numleanopencl_buffer*)lean_get_external_data(xs);
        if ((count + 1) * eb <= b->capacity && (e->is_host || e->mem != b->mem)) {
            err = place_elem(e, b->mem, count * eb);
            if (err != CL_SUCCESS) return numleanopencl_panic_cl(xs, "pushing an element", err);
            b->count = count + 1;
            return xs;
        }
    }
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    size_t cap = grown_capacity(count);
    if (cap > SIZE_MAX / eb) lean_internal_panic_out_of_memory();
    size_t cap_bytes = cap * eb;
    cl_mem mem = numleanopencl_alloc(cap_bytes, CL_MEM_READ_WRITE, NULL, &err);
    if (!mem) return numleanopencl_panic_cl(xs, "clCreateBuffer", err);
    if (count > 0) {
        err = v.is_host ? numleanopencl_write_staged(mem, 0, v.host, count * eb) : copy_buffer(v.mem, mem, count * eb);
        if (err != CL_SUCCESS) {
            numleanopencl_release_mem(mem);
            return numleanopencl_panic_cl(xs, v.is_host ? "clEnqueueWriteBuffer" : "clEnqueueCopyBuffer", err);
        }
    }
    err = place_elem(e, mem, count * eb);
    if (err != CL_SUCCESS) {
        numleanopencl_release_mem(mem);
        return numleanopencl_panic_cl(xs, "pushing an element", err);
    }
    lean_dec(xs);
    return numleanopencl_buffer_box(mem, eb, count + 1, cap_bytes);
}

// `CLBuffer.pushPattern (xs : CLBuffer K) (pattern : @& Buffer K) h`: appends the one element of
// `pattern` (see `push_view`). `xs` is owned.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_push_pattern(b_lean_obj_arg n, b_lean_obj_arg inst,
                                                           lean_obj_arg xs, b_lean_obj_arg pattern) {
    (void)inst;
    numleanopencl_view e;
    numleanopencl_view_of(n, pattern, &e);
    if (lean_sarray_size(pattern) < e.elem_bytes) lean_internal_panic("NumLeanOpenCL: pushPattern: pattern shorter than an element");
    return push_view(xs, &e);
}

lean_obj_res numleanopencl_buffer_push_elem(lean_obj_arg xs, b_lean_obj_arg x, size_t eb) {
    numleanopencl_view e;
    scalar_view_of(eb, x, &e);
    return push_view(xs, &e);
}

// `CLBuffer.pop (xs : CLBuffer K) : CLBuffer K`. `xs` is owned.
// * Empty: `xs` itself (as `Buffer.pop` returns an empty buffer).
// * Exclusive buffer object: the count is decremented, no device command, no allocation.
// * Shared: a new buffer of `count - 1` elements and a device copy; the original is intact (a
//   `cl_mem` is never shared between two objects). `count - 1 == 0` gives an empty object.
// * Host view: the first `count - 1` elements are uploaded to a new buffer.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_pop(b_lean_obj_arg n, b_lean_obj_arg inst, lean_obj_arg xs) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    size_t eb = v.elem_bytes;
    size_t count = v.count;
    if (count == 0) return xs;
    if (!v.is_host && numleanopencl_buffer_exclusive(xs)) {
        ((numleanopencl_buffer*)lean_get_external_data(xs))->count = count - 1;
        return xs;
    }
    if (count == 1) {
        lean_dec(xs);
        return numleanopencl_buffer_box(NULL, eb, 0, 0);
    }
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    size_t bytes = (count - 1) * eb;
    cl_int e;
    cl_mem mem;
    if (v.is_host) {
        mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, (void*)v.host, &e);
        if (mem) numleanopencl_count_bytes_up(bytes);
    } else {
        mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE, NULL, &e);
        if (mem && (e = copy_buffer(v.mem, mem, bytes)) != CL_SUCCESS) {
            numleanopencl_release_mem(mem);
            return numleanopencl_panic_cl(xs, "clEnqueueCopyBuffer", e);
        }
    }
    if (!mem) return numleanopencl_panic_cl(xs, "clCreateBuffer", e);
    lean_dec(xs);
    return numleanopencl_buffer_box(mem, eb, count - 1, bytes);
}

// ---------------------------------------------------------------------------------------------
// `append`, `extract`
// ---------------------------------------------------------------------------------------------

static cl_int copy_range(cl_mem src, size_t src_off, cl_mem dst, size_t dst_off, size_t bytes) {
    cl_int e;
    NUMLEANOPENCL_ENQUEUE(e, clEnqueueCopyBuffer(numleanopencl_queue(), src, dst, src_off, dst_off, bytes, 0, NULL, NULL));
    return e;
}

// Writes the elements of `v` (`count * elem_bytes` bytes) to `dst` at byte offset `dst_off`: a
// device copy for a buffer object, a staged non-blocking write for a host view.
static cl_int place_view(const numleanopencl_view* v, cl_mem dst, size_t dst_off) {
    size_t bytes = v->count * v->elem_bytes;
    if (v->is_host) return numleanopencl_write_staged(dst, dst_off, v->host, bytes);
    return copy_range(v->mem, 0, dst, dst_off, bytes);
}

// See `numleanopencl.h`.
lean_obj_res numleanopencl_buffer_unshare(lean_obj_arg xs, const numleanopencl_view* v, int may_reuse,
                                          cl_int* err, const char** what) {
    if (may_reuse && !v->is_host && numleanopencl_buffer_exclusive(xs)) return xs;
    size_t bytes = v->count * v->elem_bytes;
    cl_mem mem;
    if (v->is_host) {
        mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, (void*)v->host, err);
        if (mem) numleanopencl_count_bytes_up(bytes);
    } else {
        mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE, NULL, err);
        if (mem && (*err = copy_buffer(v->mem, mem, bytes)) != CL_SUCCESS) {
            numleanopencl_release_mem(mem);
            *what = "clEnqueueCopyBuffer";
            return NULL;
        }
    }
    if (!mem) {
        *what = "clCreateBuffer";
        return NULL;
    }
    lean_dec(xs);
    return numleanopencl_buffer_box(mem, v->elem_bytes, v->count, bytes);
}

cl_mem numleanopencl_buffer_mem(b_lean_obj_arg x) {
    return ((numleanopencl_buffer*)lean_get_external_data(x))->mem;
}

// `CLBuffer.append (xs : CLBuffer K) (ys : @& CLBuffer K) : CLBuffer K`. `xs` is owned.
// * `ys` empty: `xs`.
// * `xs` an exclusive buffer object other than `ys` whose capacity holds both (an empty one with
//   capacity, as made by `emptyWithCapacity` or by `pop`, counts): `ys` is copied behind it on the
//   device (a host view: a staged write), the count is bumped and `xs` returned: no allocation.
// * `xs` empty (no room for `ys`): `ys` itself (shared, so never mutated in place): no OpenCL call.
// * Otherwise a new buffer of `max(total, 2 * |xs| + 1)` elements (the policy of `push`: a push is
//   the case `|ys| = 1`) is allocated and both operands are placed in it (device copies, staged
//   writes for host views): 1 allocation, no sync. `append xs xs` takes this path, since `xs` is
//   shared. No copy has overlapping ranges: source and destination are different `cl_mem`s.
// On failure it panics and returns `xs`.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_append(b_lean_obj_arg n, b_lean_obj_arg inst,
                                                     lean_obj_arg xs, b_lean_obj_arg ys) {
    (void)inst;
    numleanopencl_view vx, vy;
    numleanopencl_view_of(n, xs, &vx);
    numleanopencl_view_of(n, ys, &vy);
    size_t eb = vx.elem_bytes;
    size_t cx = vx.count, cy = vy.count;
    if (cy == 0) return xs;
    if (cx > SIZE_MAX - cy) lean_internal_panic_out_of_memory();
    size_t total = cx + cy;
    cl_int e;
    if (!vx.is_host && xs != ys && numleanopencl_buffer_exclusive(xs)) {
        numleanopencl_buffer* b = (numleanopencl_buffer*)lean_get_external_data(xs);
        if (total <= SIZE_MAX / eb && total * eb <= b->capacity) {
            e = place_view(&vy, b->mem, cx * eb);
            if (e != CL_SUCCESS) return numleanopencl_panic_cl(xs, "append copy", e);
            b->count = total;
            return xs;
        }
    }
    if (cx == 0) {
        lean_dec(xs);
        lean_inc(ys);
        return ys;
    }
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    size_t cap = grown_capacity(cx);
    if (cap < total) cap = total;
    if (cap > SIZE_MAX / eb) lean_internal_panic_out_of_memory();
    size_t cap_bytes = cap * eb;
    cl_mem mem = numleanopencl_alloc(cap_bytes, CL_MEM_READ_WRITE, NULL, &e);
    if (!mem) return numleanopencl_panic_cl(xs, "clCreateBuffer", e);
    if ((e = place_view(&vx, mem, 0)) != CL_SUCCESS || (e = place_view(&vy, mem, cx * eb)) != CL_SUCCESS) {
        numleanopencl_release_mem(mem);
        return numleanopencl_panic_cl(xs, "append copy", e);
    }
    lean_dec(xs);
    return numleanopencl_buffer_box(mem, eb, total, cap_bytes);
}

// `CLBuffer.extract (xs : @& CLBuffer K) (start stop : @& Nat) : CLBuffer K`, as `Array.extract`:
// `stop` is clamped to the size; the result is empty (no OpenCL call) when `start >= min stop size`.
// Otherwise one allocation of exactly the result and one copy (a host view: one allocation that
// uploads the range), no sync.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_extract(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg xs,
                                                      b_lean_obj_arg start, b_lean_obj_arg stop) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    size_t eb = v.elem_bytes;
    size_t count = v.count;
    // A `Nat` that is not a scalar is larger than any size.
    size_t s = lean_is_scalar(start) ? lean_unbox(start) : SIZE_MAX;
    size_t t = lean_is_scalar(stop) ? lean_unbox(stop) : SIZE_MAX;
    if (t > count) t = count;
    if (s >= t) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    size_t len = t - s;
    size_t bytes = len * eb;
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(host_default());
    cl_int e;
    cl_mem mem;
    if (v.is_host) {
        mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, (void*)(v.host + s * eb), &e);
        if (mem) numleanopencl_count_bytes_up(bytes);
    } else {
        mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE, NULL, &e);
        if (mem && (e = copy_range(v.mem, s * eb, mem, 0, bytes)) != CL_SUCCESS) {
            numleanopencl_release_mem(mem);
            return numleanopencl_panic_cl(host_default(), "clEnqueueCopyBuffer", e);
        }
    }
    if (!mem) return numleanopencl_panic_cl(host_default(), "clCreateBuffer", e);
    return numleanopencl_buffer_box(mem, eb, len, bytes);
}

// ---------------------------------------------------------------------------------------------
// `swap`, `emptyWithCapacity`
// ---------------------------------------------------------------------------------------------

// `CLBuffer.swap (xs : CLBuffer K) (i j : @& Nat) hi hj : CLBuffer K`. `xs` is owned.
// * `i = j`: `xs`, no OpenCL call.
// * Otherwise `xs` is first made exclusive: an exclusive buffer object is used in place; a shared
//   one is copied to a new buffer of `count` elements on the device (1 allocation; the original is
//   intact); a host view is uploaded to a new buffer (1 allocation, `count * n` bytes up).
// * Then the two elements are exchanged by three `clEnqueueCopyBuffer` through a one-element
//   temporary (1 allocation, released after the enqueue, which is safe with pending commands). The
//   two ranges are distinct elements, so no copy overlaps.
// An exclusive buffer object thus costs 1 allocation, 3 device copies, 0 syncs, 0 launches, 0 bytes
// up. On failure it panics and returns `xs`.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_swap(b_lean_obj_arg n, b_lean_obj_arg inst, lean_obj_arg xs,
                                                   b_lean_obj_arg i, b_lean_obj_arg j) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    size_t eb = v.elem_bytes;
    size_t count = v.count;
    // `i, j < count` and a buffer larger than the address space cannot exist.
    if (!lean_is_scalar(i) || !lean_is_scalar(j)) lean_internal_panic("NumLeanOpenCL: swap: index out of range");
    size_t a = lean_unbox(i), c = lean_unbox(j);
    if (a >= count || c >= count) lean_internal_panic("NumLeanOpenCL: swap: index out of range");
    if (a == c) return xs;
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    cl_int e;
    const char* what;
    // The buffer written: `xs` itself if exclusive, else a copy.
    lean_object* r = numleanopencl_buffer_unshare(xs, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(xs, what, e);
    cl_mem dst = numleanopencl_buffer_mem(r);
    cl_mem tmp = numleanopencl_alloc(eb, CL_MEM_READ_WRITE, NULL, &e);
    if (!tmp) return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    cl_command_queue q = numleanopencl_queue();
    NUMLEANOPENCL_ENQUEUE(e, clEnqueueCopyBuffer(q, dst, tmp, a * eb, 0, eb, 0, NULL, NULL));
    if (e == CL_SUCCESS) NUMLEANOPENCL_ENQUEUE(e, clEnqueueCopyBuffer(q, dst, dst, c * eb, a * eb, eb, 0, NULL, NULL));
    if (e == CL_SUCCESS) NUMLEANOPENCL_ENQUEUE(e, clEnqueueCopyBuffer(q, tmp, dst, 0, c * eb, eb, 0, NULL, NULL));
    numleanopencl_release_mem(tmp);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "clEnqueueCopyBuffer", e);
    return r;
}

// `CLBuffer.emptyWithCapacity (c : @& Nat) : CLBuffer K`. `c = 0`: the empty object (no `cl_mem`, no
// OpenCL call). Otherwise one allocation of `c * n` bytes, not written, with count 0: an exclusive
// empty buffer object with capacity is filled in place by `push` and `append`. The capacity is only
// a hint: a `c` that is not a scalar or overflows, a failed init and a failed allocation give the
// empty object without capacity, with no panic.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_empty_with_capacity(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg c) {
    (void)inst;
    size_t eb = numleanopencl_elem_bytes(n);
    if (!lean_is_scalar(c)) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    size_t cap = lean_unbox(c);
    if (cap == 0 || cap > SIZE_MAX / eb) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    if (!numleanopencl_ensure_init()) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    size_t bytes = cap * eb;
    // A hint beyond the largest single allocation the device promises is ignored (no capacity).
    if (bytes > numleanopencl_rt()->max_mem_alloc_size) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    cl_int err;
    cl_mem mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE, NULL, &err);
    if (!mem) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    return numleanopencl_buffer_box(mem, eb, 0, bytes);
}

// `setElem`: `xs` with element `i` replaced by the (borrowed) device scalar `x` of element size
// `eb`. `xs` is owned.
// * Exclusive buffer object: the scalar is placed at offset `i * n` in place: 0 allocations. A host
//   `x` is a staged non-blocking write (`eb` bytes up), a pending `x` a device copy (0 bytes up).
// * Shared buffer object: a new buffer of `count` elements is allocated and the contents copied on
//   the device (1 allocation), then the scalar is placed in it; the original is intact. A host view
//   of `xs` (rule 1) is uploaded to the new buffer instead (1 allocation, `count * n` bytes up).
// No kernel, no sync. On failure it panics and returns `xs`.
lean_obj_res numleanopencl_buffer_set_elem(lean_obj_arg xs, b_lean_obj_arg i, b_lean_obj_arg x, size_t eb) {
    numleanopencl_view e;
    scalar_view_of(eb, x, &e);
    numleanopencl_view v;
    numleanopencl_view_of(lean_box(eb), xs, &v);
    size_t count = v.count;
    if (!lean_is_scalar(i) || lean_unbox(i) >= count) lean_internal_panic("NumLeanOpenCL: setElem: index out of range");
    size_t off = lean_unbox(i) * eb;
    cl_int err;
    if (!v.is_host && numleanopencl_buffer_exclusive(xs) && (e.is_host || e.mem != v.mem)) {
        err = place_elem(&e, v.mem, off);
        if (err != CL_SUCCESS) return numleanopencl_panic_cl(xs, "setting an element", err);
        return xs;
    }
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(xs, &v, 0, &err, &what);
    if (!r) return numleanopencl_panic_cl(xs, what, err);
    err = place_elem(&e, numleanopencl_buffer_mem(r), off);
    if (err != CL_SUCCESS) return numleanopencl_panic_cl(r, "setting an element", err);
    return r;
}
