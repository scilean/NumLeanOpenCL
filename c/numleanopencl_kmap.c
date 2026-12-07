/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Kernel maps (the hand-written reference): the externs of `NumLeanOpenCL/Data/Kernel/Map.lean` and `ComplexMap.lean`,
// NumLean's `TensorKernelOps` / `ComplexTensorKernelOps` on device tensors of real (`Float32`, `Float64`) and complex
// (`Complex32`, `Complex64`; `opencl/kcmap.cl`) scalars. The kernels are `opencl/kmap.cl`, compiled after a
// prelude that the Lean side generates from the `MapExpr` (`KF1`/`KF2`, `KPARAMS`, `KLOAD`); the program cache
// keys on the prelude's text (`numleanopencl_get_kernel_prelude`), so a printed kernel is built once per process.
// The parameters are device scalars, each passed as the triple of design rule 2 (`numleanopencl_scalar_set_args`:
// host by value, pending as its `cl_mem`, no sync).
#include "numleanopencl.h"

#include <stdio.h>

// The most parameters of one kernel (each is 3 kernel arguments, `NUMLEANOPENCL_RING_MAX_EXTRA`).
#define KMAP_MAX_PARAMS 16
#define KMAP_LANES ((size_t)1 << NUMLEANOPENCL_ROPS_LOG2_LANES)
#define KMAP_SUM_LANES ((size_t)1 << NUMLEANOPENCL_REDUCE_LOG2_LANES)

// The program options of a kernel map: real (`eb` 4: `Float32`, 8: `Float64`) or complex (`eb` 8: `Complex32`,
// 16: `Complex64`); any other element size is an internal panic.
static const char* kmap_options(const char* fname, size_t eb, int complex) {
    if (!complex && (eb == 4 || eb == 8)) return eb == 8 ? NUMLEANOPENCL_F64_OPTIONS : NUMLEANOPENCL_F32_OPTIONS;
    if (complex && (eb == 8 || eb == 16)) return eb == 16 ? NUMLEANOPENCL_C64_OPTIONS : NUMLEANOPENCL_C32_OPTIONS;
    char msg[160];
    snprintf(msg, sizeof msg, "NumLeanOpenCL: %s: the element size %zu is not that of a %s scalar", fname, eb,
             complex ? "complex" : "real");
    lean_internal_panic(msg);
}

// The kernel arguments of the parameters, 3 each into `args` (`st` holds their state for the launch): the borrowed
// `Array` of real parameters (`ebr` bytes each), then, for a complex kernel, the complex ones (`ebc` bytes; `cparams`
// NULL for a real kernel). Returns the number of arguments.
static cl_uint kmap_params(const char* fname, b_lean_obj_arg rparams, size_t ebr, b_lean_obj_arg cparams, size_t ebc,
                           numleanopencl_scalar_arg* st, numleanopencl_arg* args) {
    size_t nr = lean_array_size(rparams), nc = cparams ? lean_array_size(cparams) : 0;
    if (nr + nc > KMAP_MAX_PARAMS) {
        char msg[160];
        snprintf(msg, sizeof msg, "NumLeanOpenCL: %s: more than %d parameters", fname, KMAP_MAX_PARAMS);
        lean_internal_panic(msg);
    }
    for (size_t i = 0; i < nr; i++) numleanopencl_scalar_set_args(lean_array_get_core(rparams, i), ebr, &st[i], args + 3 * i);
    for (size_t i = 0; i < nc; i++)
        numleanopencl_scalar_set_args(lean_array_get_core(cparams, i), ebc, &st[nr + i], args + 3 * (nr + i));
    return (cl_uint)(3 * (nr + nc));
}

static lean_obj_res kmap_neg_inf(size_t eb) {
    if (eb == 8) {
        double v = -__builtin_inf();
        return numleanopencl_scalar_host(&v, 8);
    }
    float v = -__builtin_inff();
    return numleanopencl_scalar_host(&v, 4);
}

static lean_obj_res kmap_zero(size_t eb) {
    static const uint8_t zero[8] = {0};
    return numleanopencl_scalar_host(zero, eb);
}

// The map core: `xs[off + Σ idx·stride] := KF1(xs[…])` (the kernel `kmap`, or `kcmap` for a complex scalar). `xs`
// owned: written in place when it is an exclusive buffer object, copied on the device first when shared (1
// allocation), uploaded when a host `ByteArray`. The layout must stay in the buffer (an internal panic otherwise)
// and is trusted to be injective. No index: `xs` itself, no OpenCL call. Then `numleanopencl_layout_launches`
// launches (1 for at most `MAX_RANK` axes), no sync.
static lean_obj_res kmap_map_core(int complex, b_lean_obj_arg n, b_lean_obj_arg prelude, b_lean_obj_arg rparams,
                                  b_lean_obj_arg cparams, lean_obj_arg xs, b_lean_obj_arg extents, size_t off,
                                  b_lean_obj_arg strides) {
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    const char* opts = kmap_options("tensorMap", v.elem_bytes, complex);
    numleanopencl_layout L;
    size_t offs[1] = {off};
    b_lean_obj_arg strs[1] = {strides};
    numleanopencl_layout_read(&L, extents, 1, offs, strs);
    if (L.total == 0) return xs;
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count)) lean_internal_panic("NumLeanOpenCL: tensorMap: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel_prelude(complex ? "kcmap" : "kmap", lean_string_cstr(prelude),
                                                              opts, complex ? "kcmap" : "kmap", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(xs, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(xs, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(xs, what, e);
    cl_mem mems[1] = {numleanopencl_buffer_mem(r)};
    numleanopencl_scalar_arg st[KMAP_MAX_PARAMS];
    numleanopencl_arg pargs[3 * KMAP_MAX_PARAMS];
    size_t ebr = complex ? v.elem_bytes / 2 : v.elem_bytes;
    cl_uint np = kmap_params("tensorMap", rparams, ebr, cparams, v.elem_bytes, st, pargs);
    e = numleanopencl_ring_launch(&L, k, mems, pargs, np);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "kmap kernel", e);
    return r;
}

// The zip core: `xs[xOff + Σ idx·xStride] := KF2(xs[…], ys[yOff + Σ idx·yStride])` (the kernel `kzip`/`kczip`). `xs`
// owned as in `kmap_map_core`, also copied when it is the same object as `ys` (so that no work item reads an entry
// another one wrote); `ys` borrowed (a host view is uploaded to a temporary). The `xs` layout is trusted to be
// injective, the `ys` layout may repeat (a broadcast).
static lean_obj_res kmap_zip_core(int complex, b_lean_obj_arg n, b_lean_obj_arg prelude, b_lean_obj_arg rparams,
                                  b_lean_obj_arg cparams, lean_obj_arg xs, b_lean_obj_arg extents, size_t x_off,
                                  b_lean_obj_arg x_strides, b_lean_obj_arg ys, size_t y_off, b_lean_obj_arg y_strides) {
    numleanopencl_view vx, vy;
    numleanopencl_view_of(n, xs, &vx);
    numleanopencl_view_of(n, ys, &vy);
    const char* opts = kmap_options("tensorZip", vx.elem_bytes, complex);
    numleanopencl_layout L;
    size_t offs[2] = {x_off, y_off};
    b_lean_obj_arg strs[2] = {x_strides, y_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return xs;
    if (!numleanopencl_layout_in_bounds(&L, 0, vx.count) || !numleanopencl_layout_in_bounds(&L, 1, vy.count))
        lean_internal_panic("NumLeanOpenCL: tensorZip: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel_prelude(complex ? "kcmap" : "kmap", lean_string_cstr(prelude),
                                                              opts, complex ? "kczip" : "kzip", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(xs, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(xs, &vx, xs != ys, &e, &what);
    if (!r) return numleanopencl_panic_cl(xs, what, e);
    cl_mem ymem = NULL;
    e = numleanopencl_view_device_mem(&vy, &ymem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    cl_mem mems[2] = {numleanopencl_buffer_mem(r), ymem};
    numleanopencl_scalar_arg st[KMAP_MAX_PARAMS];
    numleanopencl_arg pargs[3 * KMAP_MAX_PARAMS];
    size_t ebr = complex ? vx.elem_bytes / 2 : vx.elem_bytes;
    cl_uint np = kmap_params("tensorZip", rparams, ebr, cparams, vx.elem_bytes, st, pargs);
    e = numleanopencl_ring_launch(&L, k, mems, pargs, np);
    numleanopencl_view_release(&vy);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "kzip kernel", e);
    return r;
}

// `CLKernel.mapRaw (prelude : @& String) (params : @& Array KCL) (xs : CLBuffer K) (extents : @& Array USize)
// (off : USize) (strides : @& Array USize) : CLBuffer K`: `kmap_map_core` for a real scalar.
LEAN_EXPORT lean_obj_res numleanopencl_kmap_map(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg prelude,
                                                b_lean_obj_arg params, lean_obj_arg xs, b_lean_obj_arg extents,
                                                size_t off, b_lean_obj_arg strides) {
    (void)inst;
    return kmap_map_core(0, n, prelude, params, NULL, xs, extents, off, strides);
}

// `CLKernel.zipRaw (prelude : @& String) (params : @& Array KCL) (xs : CLBuffer K) (extents : @& Array USize)
// (xOff : USize) (xStrides : @& Array USize) (ys : @& CLBuffer K) (yOff : USize) (yStrides : @& Array USize)`:
// `kmap_zip_core` for a real scalar.
LEAN_EXPORT lean_obj_res numleanopencl_kmap_zip(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg prelude,
                                                b_lean_obj_arg params, lean_obj_arg xs, b_lean_obj_arg extents,
                                                size_t x_off, b_lean_obj_arg x_strides, b_lean_obj_arg ys,
                                                size_t y_off, b_lean_obj_arg y_strides) {
    (void)inst;
    return kmap_zip_core(0, n, prelude, params, NULL, xs, extents, x_off, x_strides, ys, y_off, y_strides);
}

// `CLKernel.cmapRaw (prelude : @& String) (rparams : @& Array RCL) (cparams : @& Array KCL) (xs : CLBuffer K) …`:
// `kmap_map_core` for a complex scalar (`kcmap.cl`).
LEAN_EXPORT lean_obj_res numleanopencl_kcmap_map(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg prelude,
                                                 b_lean_obj_arg rparams, b_lean_obj_arg cparams, lean_obj_arg xs,
                                                 b_lean_obj_arg extents, size_t off, b_lean_obj_arg strides) {
    (void)inst;
    return kmap_map_core(1, n, prelude, rparams, cparams, xs, extents, off, strides);
}

// `CLKernel.czipRaw …`: `kmap_zip_core` for a complex scalar.
LEAN_EXPORT lean_obj_res numleanopencl_kcmap_zip(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg prelude,
                                                 b_lean_obj_arg rparams, b_lean_obj_arg cparams, lean_obj_arg xs,
                                                 b_lean_obj_arg extents, size_t x_off, b_lean_obj_arg x_strides,
                                                 b_lean_obj_arg ys, size_t y_off, b_lean_obj_arg y_strides) {
    (void)inst;
    return kmap_zip_core(1, n, prelude, rparams, cparams, xs, extents, x_off, x_strides, ys, y_off, y_strides);
}

// The max tree's group count for `total` elements (as `rmax_groups` of `numleanopencl_rops.c`, a function of the
// length only; every choice gives the same bits).
static size_t kmap_max_groups(size_t total) {
    size_t want = total / (KMAP_LANES * 16);
    size_t g = 64;
    while (g < want && g < 16384) g *= 2;
    return g;
}

// The two-stage reductions `kmax_stage1/2` (`max = 1`, `G` from `kmap_max_groups`) and `ksum_stage1/2` (the sum
// tree, `numleanopencl_reduce_groups` groups) of `KF1` over the layout of the borrowed `xs`, as a pending device scalar (a
// one-element buffer object). No index: the host scalar `empty`. More than `MAX_RANK` axes after merging: `xs` is
// packed into a contiguous temporary first. Then 2 launches and 2 allocations (the partials, released after the
// enqueue, and the result), 0 syncs.
static lean_obj_res kmap_reduce(const char* fname, int max, int complex, b_lean_obj_arg n, b_lean_obj_arg prelude,
                                b_lean_obj_arg rparams, b_lean_obj_arg cparams, b_lean_obj_arg xs,
                                b_lean_obj_arg extents, size_t off, b_lean_obj_arg strides) {
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    const size_t ebx = v.elem_bytes;
    const char* opts = kmap_options(fname, ebx, complex);
    // the result, the partials and the real parameters are of the real scalar
    const size_t eb = complex ? ebx / 2 : ebx;
    lean_obj_res (*empty)(size_t) = max ? kmap_neg_inf : kmap_zero;
    numleanopencl_layout L;
    size_t offs[1] = {off};
    b_lean_obj_arg strs[1] = {strides};
    numleanopencl_layout_read(&L, extents, 1, offs, strs);
    if (L.total == 0) return empty(eb);
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count)) {
        char msg[160];
        snprintf(msg, sizeof msg, "NumLeanOpenCL: %s: layout out of bounds", fname);
        lean_internal_panic(msg);
    }
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(empty(eb));
    // Build every program before allocating anything.
    char err[4096];
    const char* pre = lean_string_cstr(prelude);
    const char* src = complex ? "kcmap" : "kmap";
    numleanopencl_kernel* k1 = numleanopencl_get_kernel_prelude(
        src, pre, opts, complex ? (max ? "kcmax_stage1" : "kcsum_stage1") : (max ? "kmax_stage1" : "ksum_stage1"), err,
        sizeof err);
    if (!k1) return numleanopencl_panic_msg(empty(eb), err);
    numleanopencl_kernel* k2 = numleanopencl_get_kernel_prelude(
        src, pre, opts, complex ? (max ? "kcmax_stage2" : "kcsum_stage2") : (max ? "kmax_stage2" : "ksum_stage2"), err,
        sizeof err);
    if (!k2) return numleanopencl_panic_msg(empty(eb), err);
    int pack = L.rank > NUMLEANOPENCL_MAX_RANK;
    if (pack) {
        char lopts[64];
        snprintf(lopts, sizeof lopts, "-DELEM_BYTES=%zu", ebx);
        if (!numleanopencl_get_kernel("layout", lopts, "copy_layout", err, sizeof err))
            return numleanopencl_panic_msg(empty(eb), err);
    }
    cl_mem mem = NULL, packed = NULL, partials = NULL, out = NULL;
    const char* what = "clCreateBuffer";
    cl_int e = numleanopencl_view_device_mem(&v, &mem);
    int got = e == CL_SUCCESS;
    if (e == CL_SUCCESS && pack) {
        e = numleanopencl_reduce_pack(&L, 0, ebx, mem, &packed, err, sizeof err);
        if (e != CL_SUCCESS) what = "copy_layout kernel";
        else {
            mem = packed;
            L.off[0] = 0;
            L.str[0][0] = 1;
            L.rank = 1;
            L.ext[0] = L.total;
        }
    }
    size_t lanes = max ? KMAP_LANES : KMAP_SUM_LANES;
    size_t groups = max ? kmap_max_groups(L.total) : numleanopencl_reduce_groups(L.total);
    cl_ulong ngroups = (cl_ulong)groups;
    if (e == CL_SUCCESS) partials = numleanopencl_alloc(groups * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (e == CL_SUCCESS) out = numleanopencl_alloc(eb, CL_MEM_READ_WRITE, NULL, &e);
    if (e == CL_SUCCESS) {
        // Stage 1: `(x, xoff, total, rank, ext, xstr, partials[, ngroups], params…)`, `G` work-groups.
        cl_uint rank = (cl_uint)L.rank;
        cl_ulong4 ext, str;
        cl_ulong xoff = (cl_ulong)L.off[0], total = (cl_ulong)L.total;
        for (cl_uint d = 0; d < NUMLEANOPENCL_MAX_RANK; d++) {
            int used = d < rank;
            ext.s[d] = used ? L.ext[d] : 1;
            str.s[d] = used ? L.str[0][d] : 0;
        }
        numleanopencl_arg args[8 + 3 * KMAP_MAX_PARAMS] = {
            {sizeof mem, &mem}, {sizeof xoff, &xoff}, {sizeof total, &total},       {sizeof rank, &rank},
            {sizeof ext, &ext}, {sizeof str, &str},   {sizeof partials, &partials},
        };
        cl_uint nargs = 7;
        if (max) args[nargs++] = (numleanopencl_arg){sizeof ngroups, &ngroups};
        numleanopencl_scalar_arg st[KMAP_MAX_PARAMS];
        nargs += kmap_params(fname, rparams, eb, cparams, ebx, st, args + nargs);
        size_t local1 = numleanopencl_local_size(k1, lanes), global1 = groups * local1;
        e = numleanopencl_launch(k1, nargs, args, 1, &global1, &local1);
        what = "stage 1 kernel";
        if (e == CL_SUCCESS) {
            // Stage 2: `(partials, out[, ngroups])`, one work-group.
            numleanopencl_arg args2[3] = {{sizeof partials, &partials}, {sizeof out, &out}, {sizeof ngroups, &ngroups}};
            size_t local2 = numleanopencl_local_size(k2, max ? lanes : (groups < lanes ? groups : lanes)), global2 = local2;
            e = numleanopencl_launch(k2, 3, args2, 1, &global2, &local2);
            what = "stage 2 kernel";
        }
    }
    if (partials) numleanopencl_release_mem(partials);
    if (packed) numleanopencl_release_mem(packed);
    if (got) numleanopencl_view_release(&v);
    if (e != CL_SUCCESS) {
        if (out) numleanopencl_release_mem(out);
        if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(empty(eb), err);
        char w[96];
        snprintf(w, sizeof w, "%s %s", fname, what);
        return numleanopencl_panic_cl(empty(eb), w, e);
    }
    return numleanopencl_buffer_box(out, eb, 1, eb);
}

// `CLKernel.mapMaxRaw (dflt : @& KCL) (prelude : @& String) (params : @& Array KCL) (xs : @& CLBuffer K) (extents : @& Array USize)
// (off : USize) (strides : @& Array USize) : KCL`: the order-preserving max tree of `KF1` over the layout
// (`kmap_reduce`), a pending device scalar; it equals the left fold of `ROps.max` from the first entry (the Lean
// caller has at least one entry). `dflt` only gives the unsafe Lean body a value; it is not used.
LEAN_EXPORT lean_obj_res numleanopencl_kmap_max(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg dflt,
                                                b_lean_obj_arg prelude,
                                                b_lean_obj_arg params, b_lean_obj_arg xs, b_lean_obj_arg extents,
                                                size_t off, b_lean_obj_arg strides) {
    (void)inst;
    (void)dflt;
    return kmap_reduce("tensorMapMax", 1, 0, n, prelude, params, NULL, xs, extents, off, strides);
}

// `CLKernel.mapSumRaw …`: the sum tree of `KF1` over the layout (`kmap_reduce`), a pending device scalar; no index
// gives the host scalar `+0`.
LEAN_EXPORT lean_obj_res numleanopencl_kmap_sum(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg dflt,
                                                b_lean_obj_arg prelude,
                                                b_lean_obj_arg params, b_lean_obj_arg xs, b_lean_obj_arg extents,
                                                size_t off, b_lean_obj_arg strides) {
    (void)inst;
    (void)dflt;
    return kmap_reduce("tensorMapSum", 0, 0, n, prelude, params, NULL, xs, extents, off, strides);
}

// `CLKernel.cmapMaxRaw (dflt : @& RCL) (prelude : @& String) (rparams : @& Array RCL) (cparams : @& Array KCL)
// (xs : @& CLBuffer K) …`: the max tree of the real-valued `KR1` over the complex entries (`kcmap.cl`), a pending
// real device scalar.
LEAN_EXPORT lean_obj_res numleanopencl_kcmap_max(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg dflt,
                                                 b_lean_obj_arg prelude, b_lean_obj_arg rparams,
                                                 b_lean_obj_arg cparams, b_lean_obj_arg xs, b_lean_obj_arg extents,
                                                 size_t off, b_lean_obj_arg strides) {
    (void)inst;
    (void)dflt;
    return kmap_reduce("tensorMapMax", 1, 1, n, prelude, rparams, cparams, xs, extents, off, strides);
}

// `CLKernel.cmapSumRaw …`: the sum tree of the real-valued `KR1` over the complex entries, a pending real scalar.
LEAN_EXPORT lean_obj_res numleanopencl_kcmap_sum(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg dflt,
                                                 b_lean_obj_arg prelude, b_lean_obj_arg rparams,
                                                 b_lean_obj_arg cparams, b_lean_obj_arg xs, b_lean_obj_arg extents,
                                                 size_t off, b_lean_obj_arg strides) {
    (void)inst;
    (void)dflt;
    return kmap_reduce("tensorMapSum", 0, 1, n, prelude, rparams, cparams, xs, extents, off, strides);
}
