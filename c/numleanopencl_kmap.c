// Kernel maps (plan Phase 10, s4): the externs of `NumLeanOpenCL/Data/Kernel/Map.lean`, NumLean's `TensorKernelOps`
// on device tensors of real scalars (`Float32`, `Float64`). The kernels are `opencl/kmap.cl`, compiled after a
// prelude that the Lean side generates from the `KernelExpr` (`KF1`/`KF2`, `KPARAMS`, `KLOAD`); the program cache
// keys on the prelude's text (`numleanopencl_get_kernel_prelude`), so a printed kernel is built once per process.
// The parameters are device scalars, each passed as the triple of plan rule 2 (`numleanopencl_scalar_set_args`:
// host by value, pending as its `cl_mem`, no sync).
#include "numleanopencl.h"

#include <stdio.h>

// The most parameters of one kernel (each is 3 kernel arguments, `NUMLEANOPENCL_RING_MAX_EXTRA`).
#define KMAP_MAX_PARAMS 16
#define KMAP_LANES ((size_t)1 << NUMLEANOPENCL_ROPS_LOG2_LANES)
#define KMAP_SUM_LANES ((size_t)1 << NUMLEANOPENCL_REDUCE_LOG2_LANES)
#define KMAP_SUM_GROUPS ((size_t)1 << NUMLEANOPENCL_REDUCE_LOG2_GROUPS)

// The element size (4: `Float32`, 8: `Float64`) and the program options of a real kernel map.
static const char* kmap_options(const char* fname, size_t eb) {
    if (eb != 4 && eb != 8) {
        char msg[160];
        snprintf(msg, sizeof msg, "NumLeanOpenCL: %s: the element size is neither that of Float32 nor of Float64", fname);
        lean_internal_panic(msg);
    }
    return eb == 8 ? NUMLEANOPENCL_F64_OPTIONS : NUMLEANOPENCL_F32_OPTIONS;
}

// The kernel arguments of the parameters (`params`: a borrowed `Array KCL`), 3 each, into `args`; `st` holds their
// state for the launch. Returns the number of arguments.
static cl_uint kmap_params(const char* fname, b_lean_obj_arg params, size_t eb, numleanopencl_scalar_arg* st,
                           numleanopencl_arg* args) {
    size_t np = lean_array_size(params);
    if (np > KMAP_MAX_PARAMS) {
        char msg[160];
        snprintf(msg, sizeof msg, "NumLeanOpenCL: %s: more than %d parameters", fname, KMAP_MAX_PARAMS);
        lean_internal_panic(msg);
    }
    for (size_t i = 0; i < np; i++) numleanopencl_scalar_set_args(lean_array_get_core(params, i), eb, &st[i], args + 3 * i);
    return (cl_uint)(3 * np);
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

// `CLKernel.mapRaw (prelude : @& String) (params : @& Array KCL) (xs : CLBuffer K) (extents : @& Array USize)
// (off : USize) (strides : @& Array USize) : CLBuffer K`: `xs[off + Σ idx·stride] := KF1(xs[…])` for every `idx`
// below `extents` (the kernel `kmap`). `xs` owned: written in place when it is an exclusive buffer object, copied on
// the device first when shared (1 allocation), uploaded when a host `ByteArray`. The layout must stay in the buffer
// (an internal panic otherwise) and is trusted to be injective. No index: `xs` itself, no OpenCL call. Then
// `numleanopencl_layout_launches` launches (1 for at most `MAX_RANK` axes), no sync.
LEAN_EXPORT lean_obj_res numleanopencl_kmap_map(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg prelude,
                                                b_lean_obj_arg params, lean_obj_arg xs, b_lean_obj_arg extents,
                                                size_t off, b_lean_obj_arg strides) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    const char* opts = kmap_options("tensorMap", v.elem_bytes);
    numleanopencl_layout L;
    size_t offs[1] = {off};
    b_lean_obj_arg strs[1] = {strides};
    numleanopencl_layout_read(&L, extents, 1, offs, strs);
    if (L.total == 0) return xs;
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count)) lean_internal_panic("NumLeanOpenCL: tensorMap: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel_prelude("kmap", lean_string_cstr(prelude), opts, "kmap", err,
                                                              sizeof err);
    if (!k) return numleanopencl_panic_msg(xs, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(xs, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(xs, what, e);
    cl_mem mems[1] = {numleanopencl_buffer_mem(r)};
    numleanopencl_scalar_arg st[KMAP_MAX_PARAMS];
    numleanopencl_arg pargs[3 * KMAP_MAX_PARAMS];
    cl_uint np = kmap_params("tensorMap", params, v.elem_bytes, st, pargs);
    e = numleanopencl_ring_launch(&L, k, mems, pargs, np);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "kmap kernel", e);
    return r;
}

// `CLKernel.zipRaw (prelude : @& String) (params : @& Array KCL) (xs : CLBuffer K) (extents : @& Array USize)
// (xOff : USize) (xStrides : @& Array USize) (ys : @& CLBuffer K) (yOff : USize) (yStrides : @& Array USize) :
// CLBuffer K`: `xs[xOff + Σ idx·xStride] := KF2(xs[…], ys[yOff + Σ idx·yStride])` (the kernel `kzip`). `xs` owned as
// in `numleanopencl_kmap_map`, also copied when it is the same object as `ys` (so that no work item reads an
// entry another one wrote); `ys` borrowed (a host view is uploaded to a temporary). The `xs` layout is trusted to be
// injective, the `ys` layout may repeat (a broadcast).
LEAN_EXPORT lean_obj_res numleanopencl_kmap_zip(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg prelude,
                                                b_lean_obj_arg params, lean_obj_arg xs, b_lean_obj_arg extents,
                                                size_t x_off, b_lean_obj_arg x_strides, b_lean_obj_arg ys,
                                                size_t y_off, b_lean_obj_arg y_strides) {
    (void)inst;
    numleanopencl_view vx, vy;
    numleanopencl_view_of(n, xs, &vx);
    numleanopencl_view_of(n, ys, &vy);
    const char* opts = kmap_options("tensorZip", vx.elem_bytes);
    numleanopencl_layout L;
    size_t offs[2] = {x_off, y_off};
    b_lean_obj_arg strs[2] = {x_strides, y_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return xs;
    if (!numleanopencl_layout_in_bounds(&L, 0, vx.count) || !numleanopencl_layout_in_bounds(&L, 1, vy.count))
        lean_internal_panic("NumLeanOpenCL: tensorZip: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel_prelude("kmap", lean_string_cstr(prelude), opts, "kzip", err,
                                                              sizeof err);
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
    cl_uint np = kmap_params("tensorZip", params, vx.elem_bytes, st, pargs);
    e = numleanopencl_ring_launch(&L, k, mems, pargs, np);
    numleanopencl_view_release(&vy);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "kzip kernel", e);
    return r;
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
// tree, `KMAP_SUM_GROUPS` groups) of `KF1` over the layout of the borrowed `xs`, as a pending device scalar (a
// one-element buffer object). No index: the host scalar `empty`. More than `MAX_RANK` axes after merging: `xs` is
// packed into a contiguous temporary first. Then 2 launches and 2 allocations (the partials, released after the
// enqueue, and the result), 0 syncs.
static lean_obj_res kmap_reduce(const char* fname, int max, b_lean_obj_arg n, b_lean_obj_arg prelude,
                                b_lean_obj_arg params, b_lean_obj_arg xs, b_lean_obj_arg extents, size_t off,
                                b_lean_obj_arg strides) {
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    const size_t eb = v.elem_bytes;
    const char* opts = kmap_options(fname, eb);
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
    numleanopencl_kernel* k1 =
        numleanopencl_get_kernel_prelude("kmap", pre, opts, max ? "kmax_stage1" : "ksum_stage1", err, sizeof err);
    if (!k1) return numleanopencl_panic_msg(empty(eb), err);
    numleanopencl_kernel* k2 =
        numleanopencl_get_kernel_prelude("kmap", pre, opts, max ? "kmax_stage2" : "ksum_stage2", err, sizeof err);
    if (!k2) return numleanopencl_panic_msg(empty(eb), err);
    int pack = L.rank > NUMLEANOPENCL_MAX_RANK;
    if (pack) {
        char lopts[64];
        snprintf(lopts, sizeof lopts, "-DELEM_BYTES=%zu", eb);
        if (!numleanopencl_get_kernel("layout", lopts, "copy_layout", err, sizeof err))
            return numleanopencl_panic_msg(empty(eb), err);
    }
    cl_mem mem = NULL, packed = NULL, partials = NULL, out = NULL;
    const char* what = "clCreateBuffer";
    cl_int e = numleanopencl_view_device_mem(&v, &mem);
    int got = e == CL_SUCCESS;
    if (e == CL_SUCCESS && pack) {
        e = numleanopencl_reduce_pack(&L, 0, eb, mem, &packed, err, sizeof err);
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
    size_t groups = max ? kmap_max_groups(L.total) : KMAP_SUM_GROUPS;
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
        nargs += kmap_params(fname, params, eb, st, args + nargs);
        size_t local1 = numleanopencl_local_size(k1, lanes), global1 = groups * local1;
        e = numleanopencl_launch(k1, nargs, args, 1, &global1, &local1);
        what = "stage 1 kernel";
        if (e == CL_SUCCESS) {
            // Stage 2: `(partials, out[, ngroups])`, one work-group.
            numleanopencl_arg args2[3] = {{sizeof partials, &partials}, {sizeof out, &out}, {sizeof ngroups, &ngroups}};
            size_t local2 = numleanopencl_local_size(k2, max ? lanes : groups), global2 = local2;
            e = numleanopencl_launch(k2, max ? 3 : 2, args2, 1, &global2, &local2);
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
    return kmap_reduce("tensorMapMax", 1, n, prelude, params, xs, extents, off, strides);
}

// `CLKernel.mapSumRaw …`: the sum tree of `KF1` over the layout (`kmap_reduce`), a pending device scalar; no index
// gives the host scalar `+0`.
LEAN_EXPORT lean_obj_res numleanopencl_kmap_sum(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg dflt,
                                                b_lean_obj_arg prelude,
                                                b_lean_obj_arg params, b_lean_obj_arg xs, b_lean_obj_arg extents,
                                                size_t off, b_lean_obj_arg strides) {
    (void)inst;
    (void)dflt;
    return kmap_reduce("tensorMapSum", 0, n, prelude, params, xs, extents, off, strides);
}
