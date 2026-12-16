/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Layout-aware ring kernels (design rules 2, 5 and 8): the externs of
// `NumLeanOpenCL/Data/Ring/Elementwise.lean` and the launcher shared by every ring kernel. Kernels in
// `opencl/ring.cl`; the layout descriptor and its normalisation are those of
// `c/numleanopencl_layout.c`.
#include "numleanopencl.h"

#include <stdio.h>

const char* numleanopencl_ring_options(uint32_t kind, size_t* eb) {
    // With FMA on, the same options plus `-DUSE_FMA=1` (used by the reductions' accumulations only).
    const numleanopencl_runtime* rt = numleanopencl_rt();
    int fma = rt && rt->fma;
    switch (kind) {
    case NUMLEANOPENCL_RING_FLOAT32:
        *eb = 4;
        return fma ? NUMLEANOPENCL_F32_OPTIONS " -DUSE_FMA=1" : NUMLEANOPENCL_F32_OPTIONS;
    case NUMLEANOPENCL_RING_COMPLEX32:
        *eb = 8;
        return fma ? NUMLEANOPENCL_C32_OPTIONS " -DUSE_FMA=1" : NUMLEANOPENCL_C32_OPTIONS;
    case NUMLEANOPENCL_RING_FLOAT64:
        *eb = 8;
        return fma ? NUMLEANOPENCL_F64_OPTIONS " -DUSE_FMA=1" : NUMLEANOPENCL_F64_OPTIONS;
    case NUMLEANOPENCL_RING_COMPLEX64:
        *eb = 16;
        return fma ? NUMLEANOPENCL_C64_OPTIONS " -DUSE_FMA=1" : NUMLEANOPENCL_C64_OPTIONS;
    default:
        lean_internal_panic("NumLeanOpenCL: ring: unknown scalar kind");
    }
    return NULL;
}

// The number of axes looped over on the host.
static size_t ring_outer_axes(const numleanopencl_layout* L) {
    return L->rank > NUMLEANOPENCL_MAX_RANK ? L->rank - NUMLEANOPENCL_MAX_RANK : 0;
}

cl_int numleanopencl_ring_launch(const numleanopencl_layout* L, numleanopencl_kernel* k, const cl_mem* mems,
                                 const numleanopencl_arg* extra, cl_uint n_extra) {
    size_t nl = L->nlayouts;
    if (n_extra > NUMLEANOPENCL_RING_MAX_EXTRA) lean_internal_panic("NumLeanOpenCL: ring: too many kernel arguments");
    size_t outer = ring_outer_axes(L);
    // The inner axes, by value: unused axes have extent 1 and stride 0.
    cl_uint rank = (cl_uint)(L->rank - outer);
    cl_ulong4 ext, str[NUMLEANOPENCL_MAX_LAYOUTS];
    cl_ulong inner = 1;
    for (cl_uint d = 0; d < NUMLEANOPENCL_MAX_RANK; d++) {
        int used = d < rank;
        ext.s[d] = used ? L->ext[outer + d] : 1;
        for (size_t l = 0; l < nl; l++) str[l].s[d] = used ? L->str[l][outer + d] : 0;
        inner *= ext.s[d];
    }
    size_t global = (size_t)inner;
    // The test cap on the local size (`OpenCL.debugSetLocalSizeCap`): an explicit local size, the global
    // size rounded up to a multiple (the kernels skip the work items `g >= total`). Without a cap the
    // local size is left to the driver.
    size_t local = 0;
    if (numleanopencl_local_size_cap() > 0) {
        local = numleanopencl_local_size(k, numleanopencl_local_size_cap());
        global = (global + local - 1) / local * local;
    }
    // The odometer over the outer axes (row-major, the last outer axis fastest).
    size_t idx[NUMLEANOPENCL_LAYOUT_AXES] = {0};
    for (;;) {
        cl_ulong off[NUMLEANOPENCL_MAX_LAYOUTS];
        for (size_t l = 0; l < nl; l++) {
            off[l] = L->off[l];
            for (size_t d = 0; d < outer; d++) off[l] += idx[d] * L->str[l][d];
        }
        numleanopencl_arg args[2 * NUMLEANOPENCL_MAX_LAYOUTS + 3 + NUMLEANOPENCL_MAX_LAYOUTS + NUMLEANOPENCL_RING_MAX_EXTRA];
        cl_uint na = 0;
        for (size_t l = 0; l < nl; l++) {
            args[na++] = (numleanopencl_arg){sizeof mems[l], &mems[l]};
            args[na++] = (numleanopencl_arg){sizeof off[l], &off[l]};
        }
        args[na++] = (numleanopencl_arg){sizeof inner, &inner};
        args[na++] = (numleanopencl_arg){sizeof rank, &rank};
        args[na++] = (numleanopencl_arg){sizeof ext, &ext};
        for (size_t l = 0; l < nl; l++) args[na++] = (numleanopencl_arg){sizeof str[l], &str[l]};
        for (cl_uint j = 0; j < n_extra; j++) args[na++] = extra[j];
        cl_int e = numleanopencl_launch(k, na, args, 1, &global, local ? &local : NULL);
        if (e != CL_SUCCESS) return e;
        size_t d = outer;
        while (d > 0 && ++idx[d - 1] == L->ext[d - 1]) idx[--d] = 0;
        if (d == 0) return CL_SUCCESS;
    }
}

// The element size of the scalar kind, checked against the buffer's.
static size_t ring_check_elem(uint32_t kind, const numleanopencl_view* v, const char** opts) {
    size_t eb;
    *opts = numleanopencl_ring_options(kind, &eb);
    if (v->elem_bytes != eb) lean_internal_panic("NumLeanOpenCL: ring: the element size does not match the scalar kind");
    return eb;
}

// `CLScalar.tensorScalRaw (kind : UInt32) (a : @& KCL) (xs : CLBuffer K) (extents : @& Array USize)
// (off : USize) (strides : @& Array USize)`: `xs[off + Σ idx·stride] := a * xs[…]` for every `idx`
// below `extents` (the kernel `ring_scal`). `a` is borrowed, `xs` owned.
// * No index (a zero extent): `xs` itself, no OpenCL call.
// * The layout must stay in the buffer: an internal panic otherwise. It is trusted to be injective
//   (the Lean caller has the proof).
// * `xs` an exclusive buffer object: written in place, 0 allocations. A shared one is copied on the
//   device first (1 allocation, the original intact); a host `ByteArray` is uploaded (1 allocation and
//   its bytes up).
// * `a` by `numleanopencl_scalar_set_args`: a host scalar by value (0 bytes up), a pending one as its
//   `cl_mem` (no sync).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `xs` (or
//   its copy).
LEAN_EXPORT lean_obj_res numleanopencl_ring_scal(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                 b_lean_obj_arg a, lean_obj_arg xs, b_lean_obj_arg extents,
                                                 size_t off, b_lean_obj_arg strides) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    const char* opts;
    size_t eb = ring_check_elem(kind, &v, &opts);
    numleanopencl_layout L;
    size_t offs[1] = {off};
    b_lean_obj_arg strs[1] = {strides};
    numleanopencl_layout_read(&L, extents, 1, offs, strs);
    if (L.total == 0) return xs;
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count)) lean_internal_panic("NumLeanOpenCL: tensorScal: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("ring", opts, "ring_scal", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(xs, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(xs, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(xs, what, e);
    cl_mem mems[1] = {numleanopencl_buffer_mem(r)};
    numleanopencl_scalar_arg st;
    numleanopencl_arg sargs[3];
    numleanopencl_scalar_set_args(a, eb, &st, sargs);
    e = numleanopencl_ring_launch(&L, k, mems, sargs, 3);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "ring_scal kernel", e);
    return r;
}

// `CLScalar.tensorAxpyRaw (kind : UInt32) (a : @& KCL) (xs : @& CLBuffer K) (ys : CLBuffer K)
// (extents : @& Array USize) (xOff : USize) (xStrides : @& Array USize) (yOff : USize)
// (yStrides : @& Array USize)`: `ys[yOff + Σ idx·yStride] := ys[…] + a * xs[xOff + Σ idx·xStride]` for
// every `idx` below `extents` (the kernel `ring_axpy`). `a` and `xs` are borrowed, `ys` owned.
// * No index (a zero extent): `ys` itself, no OpenCL call.
// * Both layouts must stay in their buffers: an internal panic otherwise. The `ys` layout is trusted to
//   be injective; the `xs` layout may repeat (a broadcast).
// * `ys` an exclusive buffer object other than `xs`: written in place, 0 allocations. A shared `ys`
//   (also `xs` and `ys` the same object) is copied on the device first (1 allocation, the original
//   intact); a host `ByteArray` `ys` is uploaded (1 allocation and its bytes up).
// * A host-view `xs` is uploaded to a temporary (1 allocation, its bytes up), released after the
//   launches (safe with pending commands).
// * `a` by `numleanopencl_scalar_set_args` (host: by value, pending: its `cl_mem`, no sync).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `ys` (or
//   its copy).
LEAN_EXPORT lean_obj_res numleanopencl_ring_axpy(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                 b_lean_obj_arg a, b_lean_obj_arg xs, lean_obj_arg ys,
                                                 b_lean_obj_arg extents, size_t x_off, b_lean_obj_arg x_strides,
                                                 size_t y_off, b_lean_obj_arg y_strides) {
    (void)inst;
    numleanopencl_view vx, vy;
    numleanopencl_view_of(n, xs, &vx);
    numleanopencl_view_of(n, ys, &vy);
    const char* opts;
    size_t eb = ring_check_elem(kind, &vy, &opts);
    numleanopencl_layout L;
    size_t offs[2] = {x_off, y_off};
    b_lean_obj_arg strs[2] = {x_strides, y_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return ys;
    if (!numleanopencl_layout_in_bounds(&L, 0, vx.count) || !numleanopencl_layout_in_bounds(&L, 1, vy.count))
        lean_internal_panic("NumLeanOpenCL: tensorAxpy: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(ys);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("ring", opts, "ring_axpy", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(ys, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(ys, &vy, xs != ys, &e, &what);
    if (!r) return numleanopencl_panic_cl(ys, what, e);
    cl_mem xmem;
    e = numleanopencl_view_device_mem(&vx, &xmem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    cl_mem mems[2] = {xmem, numleanopencl_buffer_mem(r)};
    numleanopencl_scalar_arg st;
    numleanopencl_arg sargs[3];
    numleanopencl_scalar_set_args(a, eb, &st, sargs);
    e = numleanopencl_ring_launch(&L, k, mems, sargs, 3);
    numleanopencl_view_release(&vx);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "ring_axpy kernel", e);
    return r;
}

// `CLScalar.tensorAxpySelfRaw (kind : UInt32) (a : @& KCL) (data : CLBuffer K) (extents : @& Array USize)
// (srcOff : USize) (srcStrides : @& Array USize) (dstOff : USize) (dstStrides : @& Array USize)`:
// `data[dstOff + Σ idx·dstStride] := data[…] + a * data[srcOff + Σ idx·srcStride]` for every `idx`
// below `extents` (the kernel `ring_axpy_self`). `a` is borrowed, `data` owned.
// * No index (a zero extent): `data` itself, no OpenCL call.
// * Both layouts must stay in the buffer: an internal panic otherwise. The destination layout is
//   trusted to be injective and disjoint from the source layout (the Lean caller has the proofs): then
//   one pass is correct, since no work item reads an element another one writes.
// * `data` an exclusive buffer object: written in place, 0 allocations. A shared one is copied on the
//   device first (1 allocation, the original intact); a host `ByteArray` is uploaded (1 allocation and
//   its bytes up). The one `cl_mem` is passed as both buffer arguments.
// * `a` by `numleanopencl_scalar_set_args` (host: by value, pending: its `cl_mem`, no sync).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `data` (or
//   its copy).
LEAN_EXPORT lean_obj_res numleanopencl_ring_axpy_self(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                      b_lean_obj_arg a, lean_obj_arg data,
                                                      b_lean_obj_arg extents, size_t src_off,
                                                      b_lean_obj_arg src_strides, size_t dst_off,
                                                      b_lean_obj_arg dst_strides) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, data, &v);
    const char* opts;
    size_t eb = ring_check_elem(kind, &v, &opts);
    numleanopencl_layout L;
    size_t offs[2] = {src_off, dst_off};
    b_lean_obj_arg strs[2] = {src_strides, dst_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return data;
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count) || !numleanopencl_layout_in_bounds(&L, 1, v.count))
        lean_internal_panic("NumLeanOpenCL: tensorAxpySelf: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(data);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("ring", opts, "ring_axpy_self", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(data, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(data, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(data, what, e);
    cl_mem m = numleanopencl_buffer_mem(r);
    cl_mem mems[2] = {m, m};
    numleanopencl_scalar_arg st;
    numleanopencl_arg sargs[3];
    numleanopencl_scalar_set_args(a, eb, &st, sargs);
    e = numleanopencl_ring_launch(&L, k, mems, sargs, 3);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "ring_axpy_self kernel", e);
    return r;
}

// `CLScalar.tensorMulRaw (kind : UInt32) (xs : @& CLBuffer K) (ys : CLBuffer K) (extents : @& Array USize)
// (xOff : USize) (xStrides : @& Array USize) (yOff : USize) (yStrides : @& Array USize)`:
// `ys[yOff + Σ idx·yStride] := ys[…] * xs[xOff + Σ idx·xStride]` for every `idx` below `extents` (the
// kernel `ring_mul`, the operand order of `Vector.tensorMul`). `xs` is borrowed, `ys` owned; the same
// cases as `numleanopencl_ring_axpy` without the scalar.
// * No index (a zero extent): `ys` itself, no OpenCL call.
// * Both layouts must stay in their buffers: an internal panic otherwise. The `ys` layout is trusted to
//   be injective; the `xs` layout may repeat (a broadcast).
// * `ys` an exclusive buffer object other than `xs`: written in place, 0 allocations. A shared `ys`
//   (also `xs` and `ys` the same object) is copied on the device first (1 allocation, the original
//   intact); a host `ByteArray` `ys` is uploaded (1 allocation and its bytes up).
// * A host-view `xs` is uploaded to a temporary (1 allocation, its bytes up), released after the
//   launches (safe with pending commands).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `ys` (or
//   its copy).
LEAN_EXPORT lean_obj_res numleanopencl_ring_mul(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                b_lean_obj_arg xs, lean_obj_arg ys, b_lean_obj_arg extents,
                                                size_t x_off, b_lean_obj_arg x_strides, size_t y_off,
                                                b_lean_obj_arg y_strides) {
    (void)inst;
    numleanopencl_view vx, vy;
    numleanopencl_view_of(n, xs, &vx);
    numleanopencl_view_of(n, ys, &vy);
    const char* opts;
    (void)ring_check_elem(kind, &vy, &opts);
    numleanopencl_layout L;
    size_t offs[2] = {x_off, y_off};
    b_lean_obj_arg strs[2] = {x_strides, y_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return ys;
    if (!numleanopencl_layout_in_bounds(&L, 0, vx.count) || !numleanopencl_layout_in_bounds(&L, 1, vy.count))
        lean_internal_panic("NumLeanOpenCL: tensorMul: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(ys);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("ring", opts, "ring_mul", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(ys, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(ys, &vy, xs != ys, &e, &what);
    if (!r) return numleanopencl_panic_cl(ys, what, e);
    cl_mem xmem;
    e = numleanopencl_view_device_mem(&vx, &xmem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    cl_mem mems[2] = {xmem, numleanopencl_buffer_mem(r)};
    e = numleanopencl_ring_launch(&L, k, mems, NULL, 0);
    numleanopencl_view_release(&vx);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "ring_mul kernel", e);
    return r;
}

// ---------------------------------------------------------------------------------------------
// The reductions: `tensorSum` and `tensorDot` (`opencl/reduce.cl`)
// ---------------------------------------------------------------------------------------------

#define REDUCE_LANES ((size_t)1 << NUMLEANOPENCL_REDUCE_LOG2_LANES)

// The groups of the sum tree for `total` terms, a function of the length only (`Spec.reduceLog2GroupsFor`): from
// 2^NUMLEANOPENCL_REDUCE_LOG2_GROUPS, doubled while a lane would add more than NUMLEANOPENCL_REDUCE_LANE_TERMS terms, at
// most 2^NUMLEANOPENCL_REDUCE_MAX_LOG2_GROUPS (the local buffer of stage 2). Few groups leave a device memory-latency
// bound: 64 groups read 10^8 Float32 at about 200 GB/s, 1024 at the copy bandwidth (RTX 5070 Ti, 2026-11-19, `docs/performance/hand-written.md`).
size_t numleanopencl_reduce_groups(size_t total) {
    size_t g = (size_t)1 << NUMLEANOPENCL_REDUCE_LOG2_GROUPS;
    while (g < ((size_t)1 << NUMLEANOPENCL_REDUCE_MAX_LOG2_GROUPS) &&
           g * REDUCE_LANES * NUMLEANOPENCL_REDUCE_LANE_TERMS < total)
        g *= 2;
    return g;
}

// Layout `l` of `L` (more than `MAX_RANK` axes) copied into a new contiguous buffer `*out` of `L->total`
// elements of `eb` bytes in row-major order (`copy_layout`, `numleanopencl_layout_launches` launches, 1
// allocation): exact data movement, so a reduction over the copy reads the same values in the same order.
// The `copy_layout` program must be built already. Returns the OpenCL error code (`err` for a build
// failure).
static cl_int numleanopencl_reduce_pack(const numleanopencl_layout* L, size_t l, size_t eb, cl_mem src, cl_mem* out,
                                        char* err, size_t errlen) {
    numleanopencl_layout P;
    P.nlayouts = 2;
    P.rank = L->rank;
    P.total = L->total;
    P.off[0] = L->off[l];
    P.off[1] = 0;
    size_t stride = 1;
    for (size_t d = L->rank; d-- > 0;) {
        P.ext[d] = L->ext[d];
        P.str[0][d] = L->str[l][d];
        P.str[1][d] = stride;
        stride *= L->ext[d];
    }
    cl_int e;
    cl_mem t = numleanopencl_alloc(L->total * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (!t) return e;
    e = numleanopencl_layout_copy(&P, eb, src, t, err, errlen);
    if (e != CL_SUCCESS) {
        numleanopencl_release_mem(t);
        return e;
    }
    *out = t;
    return CL_SUCCESS;
}

// A host scalar of `eb` zero bytes: `+0`, the value of the tree on no terms.
static lean_obj_res reduce_zero(size_t eb) {
    static const uint8_t zeros[16] = {0};
    return numleanopencl_scalar_host(zeros, eb);
}

// The two-stage reduction over `nl` layouts (1: sum of `xs`, 2: dot of `xs` and `ys`). See the externs.
static lean_obj_res reduce_run(uint32_t kind, b_lean_obj_arg n, size_t nl, b_lean_obj_arg* bufs, b_lean_obj_arg extents,
                               const size_t* offs, b_lean_obj_arg const* strides) {
    numleanopencl_view v[2];
    for (size_t l = 0; l < nl; l++) numleanopencl_view_of(n, bufs[l], &v[l]);
    const char* opts;
    size_t eb = ring_check_elem(kind, &v[0], &opts);
    numleanopencl_layout L;
    numleanopencl_layout_read(&L, extents, nl, offs, strides);
    // No term: the tree of `N = 0` terms is `+0` (every lane is `0`, `0 + 0 = +0`), a host scalar.
    if (L.total == 0) return reduce_zero(eb);
    for (size_t l = 0; l < nl; l++)
        if (!numleanopencl_layout_in_bounds(&L, l, v[l].count))
            lean_internal_panic(nl == 1 ? "NumLeanOpenCL: tensorSum: layout out of bounds"
                                        : "NumLeanOpenCL: tensorDot: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(reduce_zero(eb));
    // Build every program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k1 =
        numleanopencl_get_kernel("reduce", opts, nl == 1 ? "reduce_sum_stage1" : "reduce_dot_stage1", err, sizeof err);
    if (!k1) return numleanopencl_panic_msg(reduce_zero(eb), err);
    numleanopencl_kernel* k2 = numleanopencl_get_kernel("reduce", opts, "reduce_stage2", err, sizeof err);
    if (!k2) return numleanopencl_panic_msg(reduce_zero(eb), err);
    int pack = L.rank > NUMLEANOPENCL_MAX_RANK;
    if (pack) {
        char lopts[64];
        snprintf(lopts, sizeof lopts, "-DELEM_BYTES=%zu", eb);
        if (!numleanopencl_get_kernel("layout", lopts, "copy_layout", err, sizeof err))
            return numleanopencl_panic_msg(reduce_zero(eb), err);
    }
    cl_int e = CL_SUCCESS;
    cl_mem mems[2] = {NULL, NULL}, packed[2] = {NULL, NULL}, partials = NULL, out = NULL;
    size_t got = 0;
    for (; got < nl; got++) {
        e = numleanopencl_view_device_mem(&v[got], &mems[got]);
        if (e != CL_SUCCESS) break;
    }
    const char* what = "clCreateBuffer";
    // More than `MAX_RANK` axes after merging: pack each operand into a contiguous temporary first.
    if (e == CL_SUCCESS && pack) {
        for (size_t l = 0; l < nl && e == CL_SUCCESS; l++) {
            e = numleanopencl_reduce_pack(&L, l, eb, mems[l], &packed[l], err, sizeof err);
            if (e != CL_SUCCESS) what = "copy_layout kernel";
        }
        if (e == CL_SUCCESS) {
            for (size_t l = 0; l < nl; l++) {
                mems[l] = packed[l];
                L.off[l] = 0;
                L.str[l][0] = 1;
            }
            L.rank = 1;
            L.ext[0] = L.total;
        }
    }
    size_t groups = numleanopencl_reduce_groups(L.total);
    cl_ulong ngroups = (cl_ulong)groups;
    if (e == CL_SUCCESS) partials = numleanopencl_alloc(groups * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (e == CL_SUCCESS) out = numleanopencl_alloc(eb, CL_MEM_READ_WRITE, NULL, &e);
    if (e == CL_SUCCESS) {
        // Stage 1: `(x, xoff, [y, yoff,] total, rank, ext, xstr, [ystr,] partials)`, `G` work-groups.
        cl_uint rank = (cl_uint)L.rank;
        cl_ulong4 ext, str[2];
        cl_ulong off[2], total = (cl_ulong)L.total;
        for (cl_uint d = 0; d < NUMLEANOPENCL_MAX_RANK; d++) {
            int used = d < rank;
            ext.s[d] = used ? L.ext[d] : 1;
            for (size_t l = 0; l < nl; l++) str[l].s[d] = used ? L.str[l][d] : 0;
        }
        numleanopencl_arg args[10];
        cl_uint na = 0;
        for (size_t l = 0; l < nl; l++) {
            off[l] = (cl_ulong)L.off[l];
            args[na++] = (numleanopencl_arg){sizeof mems[l], &mems[l]};
            args[na++] = (numleanopencl_arg){sizeof off[l], &off[l]};
        }
        args[na++] = (numleanopencl_arg){sizeof total, &total};
        args[na++] = (numleanopencl_arg){sizeof rank, &rank};
        args[na++] = (numleanopencl_arg){sizeof ext, &ext};
        for (size_t l = 0; l < nl; l++) args[na++] = (numleanopencl_arg){sizeof str[l], &str[l]};
        args[na++] = (numleanopencl_arg){sizeof partials, &partials};
        size_t local1 = numleanopencl_local_size(k1, REDUCE_LANES), global1 = groups * local1;
        e = numleanopencl_launch(k1, na, args, 1, &global1, &local1);
        what = "reduce stage 1 kernel";
        if (e == CL_SUCCESS) {
            // Stage 2: `(partials, out, ngroups)`, one work-group.
            numleanopencl_arg args2[3] = {{sizeof partials, &partials}, {sizeof out, &out}, {sizeof ngroups, &ngroups}};
            size_t local2 = numleanopencl_local_size(k2, groups < REDUCE_LANES ? groups : REDUCE_LANES), global2 = local2;
            e = numleanopencl_launch(k2, 3, args2, 1, &global2, &local2);
            what = "reduce stage 2 kernel";
        }
    }
    // The temporaries are released after the enqueue (safe with pending commands).
    if (partials) numleanopencl_release_mem(partials);
    for (size_t l = 0; l < nl; l++)
        if (packed[l]) numleanopencl_release_mem(packed[l]);
    for (size_t l = 0; l < got; l++) numleanopencl_view_release(&v[l]);
    if (e != CL_SUCCESS) {
        if (out) numleanopencl_release_mem(out);
        if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(reduce_zero(eb), err);
        return numleanopencl_panic_cl(reduce_zero(eb), what, e);
    }
    return numleanopencl_buffer_box(out, eb, 1, eb);
}

// `CLScalar.tensorSumRaw [Inhabited KCL] (kind : UInt32) (xs : @& CLBuffer K) (extents : @& Array USize)
// (off : USize) (strides : @& Array USize) : KCL`: the reduction tree (`OpenCL.Spec.treeSum`) over
// `xs[off + Σ idx·stride]` for the row-major indices `idx` below `extents`, as a **pending** device scalar
// (a one-element buffer object). The `Inhabited KCL` instance (`dflt`, borrowed) only gives the unsafe Lean
// body a value; it is not used.
// * No index: a host scalar `+0` (the spec value), no OpenCL call.
// * The layout must stay in the buffer (an internal panic otherwise); repeated elements are fine.
// * A host-view `xs` is uploaded to a temporary (1 allocation, its bytes up).
// * More than `MAX_RANK` axes after merging: first packed into a contiguous temporary (1 allocation and
//   `numleanopencl_layout_launches` launches of `copy_layout`).
// * Then 2 launches (stage 1 with `G` work-groups, stage 2 with one), 2 allocations (the `G` partials,
//   released after the enqueue, and the result), 0 syncs, 0 bytes up.
LEAN_EXPORT lean_obj_res numleanopencl_ring_sum(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg dflt,
                                                uint32_t kind, b_lean_obj_arg xs, b_lean_obj_arg extents, size_t off,
                                                b_lean_obj_arg strides) {
    (void)inst;
    (void)dflt;
    b_lean_obj_arg bufs[1] = {xs};
    size_t offs[1] = {off};
    b_lean_obj_arg strs[1] = {strides};
    return reduce_run(kind, n, 1, bufs, extents, offs, strs);
}

// `CLScalar.tensorDotRaw [Inhabited KCL] (kind : UInt32) (xs ys : @& CLBuffer K) (extents : @& Array USize)
// (xOff : USize) (xStrides : @& Array USize) (yOff : USize) (yStrides : @& Array USize) : KCL`: the
// reduction tree over `star xs[…] * ys[…]` (sesquilinear, `star` on the left), as a pending device scalar.
// Empty shapes, bounds, host views and packing (of both operands: up to 2 allocations and their launches) as
// for `numleanopencl_ring_sum`; otherwise 2 launches, 2 allocations, 0 syncs, 0 bytes up.
LEAN_EXPORT lean_obj_res numleanopencl_ring_dot(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg dflt,
                                                uint32_t kind, b_lean_obj_arg xs, b_lean_obj_arg ys,
                                                b_lean_obj_arg extents, size_t x_off, b_lean_obj_arg x_strides,
                                                size_t y_off, b_lean_obj_arg y_strides) {
    (void)inst;
    (void)dflt;
    b_lean_obj_arg bufs[2] = {xs, ys};
    size_t offs[2] = {x_off, y_off};
    b_lean_obj_arg strs[2] = {x_strides, y_strides};
    return reduce_run(kind, n, 2, bufs, extents, offs, strs);
}

// ---------------------------------------------------------------------------------------------
// `tensorGemv` (`opencl/gemv.cl`)
// ---------------------------------------------------------------------------------------------

// The largest element offset of layout `l` of `L` (from its offset), in `*hi`; 0 on overflow.
static int ring_max_offset(const numleanopencl_layout* L, size_t l, size_t* hi) {
    size_t h = L->off[l];
    for (size_t d = 0; d < L->rank; d++) {
        size_t p;
        if (__builtin_mul_overflow(L->ext[d] - 1, L->str[l][d], &p) || __builtin_add_overflow(h, p, &h)) return 0;
    }
    *hi = h;
    return 1;
}

// Copies `A` (rows `R`, layout 0; columns `C`, layout 0, offsets relative to the row offset) into a new
// row-major `[rows, cols]` buffer, and `x` (columns, layout 1) into a new contiguous one: exact data
// movement (`copy_layout`), 2 allocations. Afterwards `R` (layout 0) and `C` describe the packed
// buffers: the columns are one axis of stride 1, the rows have the strides of the row-major packing.
static cl_int gemv_pack(numleanopencl_layout* R, numleanopencl_layout* C, size_t eb, cl_mem a, cl_mem x, cl_mem* pa,
                        cl_mem* px, char* err, size_t errlen) {
    size_t ra = R->rank, rc = C->rank;
    if (ra + rc > NUMLEANOPENCL_LAYOUT_AXES) lean_internal_panic("NumLeanOpenCL: tensorGemv: too many axes");
    // `A`: the row axes then the column axes, into row-major strides.
    numleanopencl_layout P;
    P.nlayouts = 2;
    P.rank = ra + rc;
    P.total = R->total * C->total;
    P.off[0] = R->off[0];
    P.off[1] = 0;
    for (size_t d = 0; d < ra; d++) {
        P.ext[d] = R->ext[d];
        P.str[0][d] = R->str[0][d];
    }
    for (size_t d = 0; d < rc; d++) {
        P.ext[ra + d] = C->ext[d];
        P.str[0][ra + d] = C->str[0][d];
    }
    size_t stride = 1;
    for (size_t d = P.rank; d-- > 0;) {
        P.str[1][d] = stride;
        stride *= P.ext[d];
    }
    cl_int e;
    *pa = numleanopencl_alloc(P.total * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (!*pa) return e;
    e = numleanopencl_layout_copy(&P, eb, a, *pa, err, errlen);
    if (e != CL_SUCCESS) return e;
    // `x`: the column axes into a contiguous buffer.
    numleanopencl_layout Q;
    Q.nlayouts = 2;
    Q.rank = rc;
    Q.total = C->total;
    Q.off[0] = C->off[1];
    Q.off[1] = 0;
    stride = 1;
    for (size_t d = rc; d-- > 0;) {
        Q.ext[d] = C->ext[d];
        Q.str[0][d] = C->str[1][d];
        Q.str[1][d] = stride;
        stride *= C->ext[d];
    }
    *px = numleanopencl_alloc(Q.total * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (!*px) return e;
    e = numleanopencl_layout_copy(&Q, eb, x, *px, err, errlen);
    if (e != CL_SUCCESS) return e;
    // The packed descriptors.
    R->off[0] = 0;
    for (size_t d = 0; d < ra; d++) R->str[0][d] = P.str[1][d];
    C->rank = 1;
    C->ext[0] = C->total;
    C->off[0] = 0;
    C->off[1] = 0;
    C->str[0][0] = 1;
    C->str[1][0] = 1;
    return CL_SUCCESS;
}

// `CLScalar.tensorGemvRaw (kind lgL : UInt32) (conjA hasBeta : UInt8) (alpha beta : @& KCL) (A x : @& CLBuffer K)
// (y : CLBuffer K)
// (rowExtents colExtents : @& Array USize) (aOff : USize) (aRowStrides aColStrides : @& Array USize)
// (xOff : USize) (xStrides : @& Array USize) (yOff : USize) (yStrides : @& Array USize)`:
// `y[yOff + Σ i·yStride] := alpha * dot i + beta * y[…]` for every row `i` below `rowExtents`, where `dot i`
// is the row dot of `OpenCL.Spec.gemvRowDot` over the columns `j` below `colExtents` of `A[aOff + Σ i·aRowStride
// + Σ j·aColStride] * x[xOff + Σ j·xStride]`: `lgL = 0` the sequential fold (`gemv_short`), `lgL =
// NUMLEANOPENCL_REDUCE_LOG2_LANES` the 256-lane tree (`gemv_long`); the Lean side chooses `lgL` with
// `gemvLog2Lanes`. `alpha`, `beta`, `A`, `x` are borrowed, `y` owned.
// * No row: `y` itself, no OpenCL call. No column: still `alpha * 0 + beta * y` at every row.
// * The layouts must stay in their buffers (an internal panic otherwise); the `y` layout is trusted to be
//   injective.
// * `y` an exclusive buffer object other than `A` and `x`: written in place; shared: copied on the device
//   first (1 allocation); a host view: uploaded (1 allocation and its bytes up). Host-view `A`/`x` are
//   uploaded to temporaries.
// * More than `MAX_RANK` column axes after merging: `A` and `x` are packed into contiguous temporaries first
//   (2 allocations and the launches of `copy_layout`). More than `MAX_RANK` row axes: one launch per index
//   of the outer row axes.
// * `alpha`, `beta` by `numleanopencl_scalar_set_args` (host: by value, pending: their `cl_mem`, no sync).
// The column slices per row of a wide GEMV (`gemv_split_partial`): enough work-groups for a GPU (about
// GEMV_SPLIT_GROUPS over all rows) while every slice keeps at least GEMV_SPLIT_MIN_COLS columns, at most
// GEMV_SPLIT_MAX. A function of the shape only, so the order of the additions is the same on every device.
// 1 (no split) for rows that already give enough work-groups or are too short.
#define GEMV_SPLIT_GROUPS 512
#define GEMV_SPLIT_MIN_COLS 2048
#define GEMV_SPLIT_MAX 256
// Column-major `A` (`gemv_cm`): enough column slices for about GEMV_CM_ITEMS work items, each slice at least
// GEMV_CM_MIN_COLS columns, at most GEMV_SPLIT_MAX; 1 for short rows (NumLean's sequential order). A function of the
// shape only.
#define GEMV_CM_ITEMS 65536
#define GEMV_CM_MIN_COLS 64
#define GEMV_CM_MIN_ROWS 64
static size_t gemv_cm_splits(size_t rows, size_t cols, uint32_t lgl) {
    if (lgl == 0 || rows == 0) return 1;
    size_t s = (GEMV_CM_ITEMS + rows - 1) / rows;
    if (s > GEMV_SPLIT_MAX) s = GEMV_SPLIT_MAX;
    size_t bycols = cols / GEMV_CM_MIN_COLS;
    if (s > bycols) s = bycols;
    return s > 1 ? s : 1;
}

static size_t gemv_splits(size_t rows, size_t cols) {
    if (rows == 0 || rows >= GEMV_SPLIT_GROUPS) return 1;
    size_t s = (GEMV_SPLIT_GROUPS + rows - 1) / rows;
    if (s > GEMV_SPLIT_MAX) s = GEMV_SPLIT_MAX;
    size_t bycols = cols / GEMV_SPLIT_MIN_COLS;
    if (s > bycols) s = bycols;
    return s > 1 ? s : 1;
}

LEAN_EXPORT lean_obj_res numleanopencl_ring_gemv(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind, uint32_t lgl,
                                                 uint8_t conj_a, uint8_t has_beta,
                                                 b_lean_obj_arg alpha, b_lean_obj_arg beta, b_lean_obj_arg a,
                                                 b_lean_obj_arg x, lean_obj_arg y, b_lean_obj_arg row_extents,
                                                 b_lean_obj_arg col_extents, size_t a_off, b_lean_obj_arg a_row_strides,
                                                 b_lean_obj_arg a_col_strides, size_t x_off, b_lean_obj_arg x_strides,
                                                 size_t y_off, b_lean_obj_arg y_strides) {
    (void)inst;
    numleanopencl_view va, vx, vy;
    numleanopencl_view_of(n, a, &va);
    numleanopencl_view_of(n, x, &vx);
    numleanopencl_view_of(n, y, &vy);
    const char* base_opts;
    size_t eb = ring_check_elem(kind, &vy, &base_opts);
    if (lgl != 0 && lgl != NUMLEANOPENCL_REDUCE_LOG2_LANES) lean_internal_panic("NumLeanOpenCL: tensorGemv: bad lane count");
    // `conjA` (complex kinds only: on a real scalar `star` is the identity) and `beta = none` are build options.
    int complex = kind == NUMLEANOPENCL_RING_COMPLEX32 || kind == NUMLEANOPENCL_RING_COMPLEX64;
    char opts[320];
    snprintf(opts, sizeof opts, "%s -DHAS_BETA=%d%s", base_opts, has_beta ? 1 : 0,
             complex && conj_a ? " -DCONJ_A=1" : "");
    // Rows `(A rows, y)` and columns `(A columns relative to the row offset, x)`.
    numleanopencl_layout R, C;
    size_t roffs[2] = {a_off, y_off};
    b_lean_obj_arg rstrs[2] = {a_row_strides, y_strides};
    numleanopencl_layout_read(&R, row_extents, 2, roffs, rstrs);
    if (R.total == 0) return y;
    size_t coffs[2] = {0, x_off};
    b_lean_obj_arg cstrs[2] = {a_col_strides, x_strides};
    numleanopencl_layout_read(&C, col_extents, 2, coffs, cstrs);
    if (!numleanopencl_layout_in_bounds(&R, 1, vy.count)) lean_internal_panic("NumLeanOpenCL: tensorGemv: y layout out of bounds");
    if (C.total > 0) {
        size_t ar, ac;
        if (!ring_max_offset(&R, 0, &ar) || !ring_max_offset(&C, 0, &ac) || __builtin_add_overflow(ar, ac, &ar) ||
            ar >= va.count || !numleanopencl_layout_in_bounds(&C, 1, vx.count))
            lean_internal_panic("NumLeanOpenCL: tensorGemv: A or x layout out of bounds");
    }
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(y);
    // Wide rows: split each row into `splits` column slices (a function of the shape only), so that about
    // GEMV_SPLIT_GROUPS work-groups run; one launch over all rows (no outer row axes).
    size_t router0 = R.rank > NUMLEANOPENCL_MAX_RANK ? R.rank - NUMLEANOPENCL_MAX_RANK : 0;
    // Column-major `A` (rank-1 rows contiguous before the columns, enough rows to fill a warp): `gemv_cm`.
    int cm = R.rank == 1 && C.rank == 1 && R.total >= GEMV_CM_MIN_ROWS && C.total > 0 && R.str[0][0] < C.str[0][0];
    size_t splits = cm ? gemv_cm_splits(R.total, C.total, lgl)
                       : lgl != 0 && router0 == 0 ? gemv_splits(R.total, C.total) : 1;
    // Build every program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel(
        "gemv", opts,
        cm ? (splits > 1 ? "gemv_cm_partial" : "gemv_cm")
           : lgl == 0 ? "gemv_short" : splits > 1 ? "gemv_split_partial" : "gemv_long",
        err, sizeof err);
    if (!k) return numleanopencl_panic_msg(y, err);
    numleanopencl_kernel* kfin = NULL;
    if (splits > 1) {
        kfin = numleanopencl_get_kernel("gemv", opts, "gemv_split_final", err, sizeof err);
        if (!kfin) return numleanopencl_panic_msg(y, err);
    }
    int pack = C.rank > NUMLEANOPENCL_MAX_RANK;
    if (pack) {
        char lopts[64];
        snprintf(lopts, sizeof lopts, "-DELEM_BYTES=%zu", eb);
        if (!numleanopencl_get_kernel("layout", lopts, "copy_layout", err, sizeof err)) return numleanopencl_panic_msg(y, err);
    }
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(y, &vy, y != a && y != x, &e, &what);
    if (!r) return numleanopencl_panic_cl(y, what, e);
    cl_mem amem = NULL, xmem = NULL, pa = NULL, px = NULL;
    int got_a = 0, got_x = 0;
    what = "clCreateBuffer";
    e = numleanopencl_view_device_mem(&va, &amem);
    if (e == CL_SUCCESS) {
        got_a = 1;
        e = numleanopencl_view_device_mem(&vx, &xmem);
    }
    if (e == CL_SUCCESS) got_x = 1;
    if (e == CL_SUCCESS && pack) {
        e = gemv_pack(&R, &C, eb, amem, xmem, &pa, &px, err, sizeof err);
        what = "copy_layout kernel";
        amem = pa;
        xmem = px;
    }
    cl_mem partials = NULL;
    if (e == CL_SUCCESS && splits > 1) {
        partials = numleanopencl_alloc(R.total * splits * eb, CL_MEM_READ_WRITE, NULL, &e);
        what = "clCreateBuffer";
    }
    if (e == CL_SUCCESS) {
        // `(A, aoff, y, yoff, rtotal, rrank, rext, arstr, ystr, x, xoff, ctotal, crank, cext, acstr, xstr,
        // alpha triple, beta triple)`, one launch per index of the outer row axes.
        cl_mem ymem = numleanopencl_buffer_mem(r);
        size_t router = R.rank > NUMLEANOPENCL_MAX_RANK ? R.rank - NUMLEANOPENCL_MAX_RANK : 0;
        cl_uint rrank = (cl_uint)(R.rank - router), crank = (cl_uint)C.rank;
        cl_ulong4 rext, arstr, ystr, cext, acstr, xstr;
        cl_ulong rinner = 1, ctotal = (cl_ulong)C.total, xoff = (cl_ulong)C.off[1];
        for (cl_uint d = 0; d < NUMLEANOPENCL_MAX_RANK; d++) {
            int used = d < rrank;
            rext.s[d] = used ? R.ext[router + d] : 1;
            arstr.s[d] = used ? R.str[0][router + d] : 0;
            ystr.s[d] = used ? R.str[1][router + d] : 0;
            rinner *= rext.s[d];
            int cused = d < crank;
            cext.s[d] = cused ? C.ext[d] : 1;
            acstr.s[d] = cused ? C.str[0][d] : 0;
            xstr.s[d] = cused ? C.str[1][d] : 0;
        }
        numleanopencl_scalar_arg sa, sb;
        numleanopencl_arg alpha_args[3], beta_args[3];
        numleanopencl_scalar_set_args(alpha, eb, &sa, alpha_args);
        numleanopencl_scalar_set_args(has_beta ? beta : alpha, eb, &sb, beta_args);  // `none`: never read
        size_t local, global;
        size_t* plocal;
        if (cm) {
            // one work item per (row, slice)
            global = (size_t)rinner * splits;
            plocal = NULL;
            if (numleanopencl_local_size_cap() > 0) {
                local = numleanopencl_local_size(k, numleanopencl_local_size_cap());
                global = (global + local - 1) / local * local;
                plocal = &local;
            }
        } else if (lgl == 0) {
            global = (size_t)rinner;
            plocal = NULL;
            if (numleanopencl_local_size_cap() > 0) {
                local = numleanopencl_local_size(k, numleanopencl_local_size_cap());
                global = (global + local - 1) / local * local;
                plocal = &local;
            }
        } else {
            local = numleanopencl_local_size(k, (size_t)1 << NUMLEANOPENCL_REDUCE_LOG2_LANES);
            global = (size_t)rinner * splits * local;
            plocal = &local;
        }
        size_t idx[NUMLEANOPENCL_LAYOUT_AXES] = {0};
        for (;;) {
            cl_ulong aoff = R.off[0], yoff = R.off[1];
            for (size_t d = 0; d < router; d++) {
                aoff += idx[d] * R.str[0][d];
                yoff += idx[d] * R.str[1][d];
            }
            numleanopencl_arg args[22] = {
                {sizeof amem, &amem},   {sizeof aoff, &aoff},     {sizeof ymem, &ymem},   {sizeof yoff, &yoff},
                {sizeof rinner, &rinner}, {sizeof rrank, &rrank}, {sizeof rext, &rext},   {sizeof arstr, &arstr},
                {sizeof ystr, &ystr},   {sizeof xmem, &xmem},     {sizeof xoff, &xoff},   {sizeof ctotal, &ctotal},
                {sizeof crank, &crank}, {sizeof cext, &cext},     {sizeof acstr, &acstr}, {sizeof xstr, &xstr},
                alpha_args[0],          alpha_args[1],            alpha_args[2],          beta_args[0],
                beta_args[1],           beta_args[2],
            };
            if (cm || splits > 1) {
                // stage 1 into the partials (or, `gemv_cm` with one slice, straight into `y`), stage 2 one work item
                // per row
                cl_ulong sp = splits;
                numleanopencl_arg args2[24];
                for (int q = 0; q < 22; q++) args2[q] = args[q];
                args2[22] = (numleanopencl_arg){sizeof sp, &sp};
                args2[23] = (numleanopencl_arg){sizeof partials, &partials};
                e = numleanopencl_launch(k, 24, args2, 1, &global, plocal);
                what = cm ? "gemv_cm kernel" : "gemv_split_partial kernel";
                if (e != CL_SUCCESS || splits == 1) break;
                size_t gfin = (size_t)rinner, lfin;
                size_t* plfin = NULL;
                if (numleanopencl_local_size_cap() > 0) {
                    lfin = numleanopencl_local_size(kfin, numleanopencl_local_size_cap());
                    gfin = (gfin + lfin - 1) / lfin * lfin;
                    plfin = &lfin;
                }
                e = numleanopencl_launch(kfin, 24, args2, 1, &gfin, plfin);
                what = "gemv_split_final kernel";
                break;  // splits > 1 only without outer row axes: one pass
            }
            e = numleanopencl_launch(k, 22, args, 1, &global, plocal);
            what = lgl == 0 ? "gemv_short kernel" : "gemv_long kernel";
            if (e != CL_SUCCESS) break;
            size_t d = router;
            while (d > 0 && ++idx[d - 1] == R.ext[d - 1]) idx[--d] = 0;
            if (d == 0) break;
        }
    }
    // Temporaries are released after the enqueue (safe with pending commands).
    if (partials) numleanopencl_release_mem(partials);
    if (pa) numleanopencl_release_mem(pa);
    if (px) numleanopencl_release_mem(px);
    if (got_a) numleanopencl_view_release(&va);
    if (got_x) numleanopencl_view_release(&vx);
    if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(r, err);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, what, e);
    return r;
}

// `CLScalar.tensorGerRaw (kind : UInt32) (alpha : @& KCL) (xs ys : @& CLBuffer K) (a : CLBuffer K)
// (extents : @& Array USize) (xOff : USize) (xStrides : @& Array USize) (yOff : USize)
// (yStrides : @& Array USize) (aOff : USize) (aStrides : @& Array USize)`: `a[aOff + Σ idx·aStride] :=
// a[…] + (alpha * xs[xOff + Σ idx·xStride]) * ys[yOff + Σ idx·yStride]` for every `idx` below `extents`
// (the kernel `ring_ger`). `extents` is the concatenated shape `rows ++ cols`; the strides of `xs` are
// 0 on the column axes and those of `ys` 0 on the row axes (the Lean caller builds them), so one
// descriptor of three layouts covers the outer product. `alpha`, `xs` and `ys` are borrowed, `a` owned.
// * No index (a zero extent): `a` itself, no OpenCL call.
// * All three layouts must stay in their buffers: an internal panic otherwise. The `a` layout is trusted
//   to be injective (the Lean caller has the proof); `xs` and `ys` are broadcast along the other axes.
// * `a` an exclusive buffer object other than `xs` and `ys`: written in place, 0 allocations. A shared
//   `a` (also the same object as `xs` or `ys`) is copied on the device first (1 allocation, the original
//   intact); a host `ByteArray` `a` is uploaded (1 allocation and its bytes up).
// * A host-view `xs` or `ys` is uploaded to a temporary (1 allocation each, its bytes up), released after
//   the launches (safe with pending commands).
// * `alpha` by `numleanopencl_scalar_set_args` (host: by value, pending: its `cl_mem`, no sync).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `a` (or its
//   copy).
LEAN_EXPORT lean_obj_res numleanopencl_ring_ger(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                b_lean_obj_arg alpha, b_lean_obj_arg xs, b_lean_obj_arg ys,
                                                lean_obj_arg a, b_lean_obj_arg extents, size_t x_off,
                                                b_lean_obj_arg x_strides, size_t y_off, b_lean_obj_arg y_strides,
                                                size_t a_off, b_lean_obj_arg a_strides) {
    (void)inst;
    numleanopencl_view vx, vy, va;
    numleanopencl_view_of(n, xs, &vx);
    numleanopencl_view_of(n, ys, &vy);
    numleanopencl_view_of(n, a, &va);
    const char* opts;
    size_t eb = ring_check_elem(kind, &va, &opts);
    numleanopencl_layout L;
    size_t offs[3] = {x_off, y_off, a_off};
    b_lean_obj_arg strs[3] = {x_strides, y_strides, a_strides};
    numleanopencl_layout_read(&L, extents, 3, offs, strs);
    if (L.total == 0) return a;
    if (!numleanopencl_layout_in_bounds(&L, 0, vx.count) || !numleanopencl_layout_in_bounds(&L, 1, vy.count) ||
        !numleanopencl_layout_in_bounds(&L, 2, va.count))
        lean_internal_panic("NumLeanOpenCL: tensorGer: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(a);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("ring", opts, "ring_ger", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(a, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(a, &va, xs != a && ys != a, &e, &what);
    if (!r) return numleanopencl_panic_cl(a, what, e);
    cl_mem xmem, ymem;
    e = numleanopencl_view_device_mem(&vx, &xmem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    e = numleanopencl_view_device_mem(&vy, &ymem);
    if (e != CL_SUCCESS) {
        numleanopencl_view_release(&vx);
        return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    }
    cl_mem mems[3] = {xmem, ymem, numleanopencl_buffer_mem(r)};
    numleanopencl_scalar_arg st;
    numleanopencl_arg sargs[3];
    numleanopencl_scalar_set_args(alpha, eb, &st, sargs);
    e = numleanopencl_ring_launch(&L, k, mems, sargs, 3);
    numleanopencl_view_release(&vx);
    numleanopencl_view_release(&vy);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "ring_ger kernel", e);
    return r;
}

// `CLScalar.tensorGemvNewRaw (kind lgL : UInt32) (conjA : UInt8) (alpha : @& KCL) (A x : @& CLBuffer K)
// (count : USize) (rowExtents colExtents : @& Array USize) (aOff : USize) (aRowStrides aColStrides : @& Array USize)
// (xOff : USize) (xStrides yStrides : @& Array USize)`: `numleanopencl_ring_gemv` with `beta = none` into a fresh
// buffer of `count` elements (offset `0`, the dense row-major strides `yStrides` from the Lean side): no fill, no
// read of the destination.
LEAN_EXPORT lean_obj_res numleanopencl_ring_gemv_new(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind, uint32_t lgl,
                                                     uint8_t conj_a, b_lean_obj_arg alpha, b_lean_obj_arg a,
                                                     b_lean_obj_arg x, size_t count, b_lean_obj_arg row_extents,
                                                     b_lean_obj_arg col_extents, size_t a_off,
                                                     b_lean_obj_arg a_row_strides, b_lean_obj_arg a_col_strides,
                                                     size_t x_off, b_lean_obj_arg x_strides,
                                                     b_lean_obj_arg y_strides) {
    lean_object* y = numleanopencl_ring_fresh_output(numleanopencl_elem_bytes(n), count);
    return numleanopencl_ring_gemv(n, inst, kind, lgl, conj_a, 0, alpha, alpha, a, x, y, row_extents, col_extents,
                                   a_off, a_row_strides, a_col_strides, x_off, x_strides, 0, y_strides);
}
