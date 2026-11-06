// Reductions of real scalars (plan rules 2, 5 and 8): the externs of
// `NumLeanOpenCL/Data/CLTensor/MaxEntry.lean` (`maxEntry`) and `SoftMax.lean` (`sumExpSub`, `softmax`). Kernels in
// `opencl/rops.cl` (and `reduce_stage2` of `opencl/reduce.cl` for `sumExpSub`); the layout descriptor and
// its normalisation are those of `c/numleanopencl_layout.c`, the packing of a high-rank layout that of
// the sum reduction (`numleanopencl_reduce_pack`, `c/numleanopencl_ring.c`).
#include "numleanopencl.h"

#include <stdio.h>

#define ROPS_LANES ((size_t)1 << NUMLEANOPENCL_ROPS_LOG2_LANES)
#define ROPS_GROUPS ((size_t)1 << NUMLEANOPENCL_ROPS_LOG2_GROUPS)
// The lanes and groups of the `sumExpSub` tree (`Spec.reduceLog2Lanes` / `reduceLog2Groups`, those of
// `reduce.cl`).
#define SUM_LANES ((size_t)1 << NUMLEANOPENCL_REDUCE_LOG2_LANES)
#define SUM_GROUPS ((size_t)1 << NUMLEANOPENCL_REDUCE_LOG2_GROUPS)

// The program options of `rops.cl`: real `float` only.
#define ROPS_FLOAT32_OPTIONS "-DT=float -DR=float -DIS_COMPLEX=0"

// A host scalar of the 4 bytes `bytes` (little-endian): the value of the tree on no terms.
static lean_obj_res rops_host_scalar(const uint8_t bytes[4]) {
    return numleanopencl_scalar_host(bytes, 4);
}

// `-∞` (`0xff800000`): the value of the max tree on no terms.
static lean_obj_res rops_neg_inf(void) {
    static const uint8_t neg_inf[4] = {0x00, 0x00, 0x80, 0xff};
    return rops_host_scalar(neg_inf);
}

// `+0`: the value of the sum tree on no terms.
static lean_obj_res rops_zero(void) {
    static const uint8_t zero[4] = {0x00, 0x00, 0x00, 0x00};
    return rops_host_scalar(zero);
}

// The two-stage reduction behind `numleanopencl_rops_max` and `numleanopencl_rops_sumexpsub`: the stage-1
// kernel `stage1` of `rops.cl` over `G = groups` work-groups of `lanes` lanes, and the stage-2 kernel
// `stage2` of the program `prog2` in one work-group of `groups` lanes. If `m` is not NULL it is the
// (borrowed) scalar argument of stage 1, set by `numleanopencl_scalar_set_args` after the 7 layout
// arguments. `empty` is the result for no index, `fname` names the function in panic messages.
static lean_obj_res rops_run(const char* fname, b_lean_obj_arg n, b_lean_obj_arg xs, b_lean_obj_arg extents,
                             size_t off, b_lean_obj_arg strides, const char* stage1, const char* prog2,
                             const char* stage2, size_t lanes, size_t groups, b_lean_obj_arg m,
                             lean_obj_res (*empty)(void)) {
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    const size_t eb = 4;
    char msg[160];
    if (v.elem_bytes != eb) {
        snprintf(msg, sizeof msg, "NumLeanOpenCL: %s: the element size is not that of Float32", fname);
        lean_internal_panic(msg);
    }
    numleanopencl_layout L;
    size_t offs[1] = {off};
    b_lean_obj_arg strs[1] = {strides};
    numleanopencl_layout_read(&L, extents, 1, offs, strs);
    if (L.total == 0) return empty();
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count)) {
        snprintf(msg, sizeof msg, "NumLeanOpenCL: %s: layout out of bounds", fname);
        lean_internal_panic(msg);
    }
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(empty());
    // Build every program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k1 = numleanopencl_get_kernel("rops", ROPS_FLOAT32_OPTIONS, stage1, err, sizeof err);
    if (!k1) return numleanopencl_panic_msg(empty(), err);
    numleanopencl_kernel* k2 = numleanopencl_get_kernel(prog2, ROPS_FLOAT32_OPTIONS, stage2, err, sizeof err);
    if (!k2) return numleanopencl_panic_msg(empty(), err);
    int pack = L.rank > NUMLEANOPENCL_MAX_RANK;
    if (pack) {
        char lopts[64];
        snprintf(lopts, sizeof lopts, "-DELEM_BYTES=%zu", eb);
        if (!numleanopencl_get_kernel("layout", lopts, "copy_layout", err, sizeof err))
            return numleanopencl_panic_msg(empty(), err);
    }
    cl_mem mem = NULL, packed = NULL, partials = NULL, out = NULL;
    const char* what = "clCreateBuffer";
    cl_int e = numleanopencl_view_device_mem(&v, &mem);
    int got = e == CL_SUCCESS;
    // More than `MAX_RANK` axes after merging: pack the operand into a contiguous temporary first.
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
    if (e == CL_SUCCESS) partials = numleanopencl_alloc(groups * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (e == CL_SUCCESS) out = numleanopencl_alloc(eb, CL_MEM_READ_WRITE, NULL, &e);
    if (e == CL_SUCCESS) {
        // Stage 1: `(x, xoff, total, rank, ext, xstr, partials[, m triple])`, `G` work-groups.
        cl_uint rank = (cl_uint)L.rank;
        cl_ulong4 ext, str;
        cl_ulong xoff = (cl_ulong)L.off[0], total = (cl_ulong)L.total;
        for (cl_uint d = 0; d < NUMLEANOPENCL_MAX_RANK; d++) {
            int used = d < rank;
            ext.s[d] = used ? L.ext[d] : 1;
            str.s[d] = used ? L.str[0][d] : 0;
        }
        numleanopencl_arg args[10] = {
            {sizeof mem, &mem},   {sizeof xoff, &xoff}, {sizeof total, &total},       {sizeof rank, &rank},
            {sizeof ext, &ext},   {sizeof str, &str},   {sizeof partials, &partials},
        };
        numleanopencl_scalar_arg st;
        cl_uint nargs = 7;
        if (m) {
            numleanopencl_scalar_set_args(m, eb, &st, args + 7);
            nargs = 10;
        }
        size_t local1 = numleanopencl_local_size(k1, lanes), global1 = groups * local1;
        e = numleanopencl_launch(k1, nargs, args, 1, &global1, &local1);
        what = "stage 1 kernel";
        if (e == CL_SUCCESS) {
            // Stage 2: `(partials, out)`, one work-group.
            numleanopencl_arg args2[2] = {{sizeof partials, &partials}, {sizeof out, &out}};
            size_t local2 = numleanopencl_local_size(k2, groups), global2 = local2;
            e = numleanopencl_launch(k2, 2, args2, 1, &global2, &local2);
            what = "stage 2 kernel";
        }
    }
    // The temporaries are released after the enqueue (safe with pending commands).
    if (partials) numleanopencl_release_mem(partials);
    if (packed) numleanopencl_release_mem(packed);
    if (got) numleanopencl_view_release(&v);
    if (e != CL_SUCCESS) {
        if (out) numleanopencl_release_mem(out);
        if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(empty(), err);
        char w[96];
        snprintf(w, sizeof w, "%s %s", fname, what);
        return numleanopencl_panic_cl(empty(), w, e);
    }
    return numleanopencl_buffer_box(out, eb, 1, eb);
}

// `CLTensor.maxEntryRaw [Inhabited CLFloat32] (xs : @& CLBuffer Float32) (extents : @& Array USize)
// (off : USize) (strides : @& Array USize) : CLFloat32`: the order-preserving max tree
// (`OpenCL.Spec.orderedTree` with `maxLog2Lanes`/`maxLog2Groups`, `ROps.max` from `-∞`) over
// `xs[off + Σ idx·stride]` for the row-major indices `idx` below `extents`, as a **pending** device scalar
// (a one-element buffer object). `n` and `inst` are the `ByteRepr Float32 4` arguments; the `Inhabited`
// instance (`dflt`, borrowed) only gives the unsafe Lean body a value; neither is used.
// * The Lean caller has `N ≥ 1` terms. No index (not reachable from Lean): a host scalar `-∞` (the spec
//   value), no OpenCL call.
// * The layout must stay in the buffer (an internal panic otherwise); repeated elements are fine.
// * Programs are built before anything is allocated.
// * A host-view `xs` is uploaded to a temporary (1 allocation, its bytes up).
// * More than `MAX_RANK` axes after merging: first packed into a contiguous temporary (1 allocation and
//   `numleanopencl_layout_launches` launches of `copy_layout`).
// * Then 2 launches (stage 1 with `G` work-groups, stage 2 with one), 2 allocations (the `G` partials,
//   released after the enqueue, and the result), 0 syncs, 0 bytes up.
LEAN_EXPORT lean_obj_res numleanopencl_rops_max(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg dflt,
                                                b_lean_obj_arg xs, b_lean_obj_arg extents, size_t off,
                                                b_lean_obj_arg strides) {
    (void)inst;
    (void)dflt;
    return rops_run("maxEntry", n, xs, extents, off, strides, "rmax_stage1", "rops", "rmax_stage2", ROPS_LANES,
                    ROPS_GROUPS, NULL, rops_neg_inf);
}

// `CLTensor.sumExpSubRaw [Inhabited CLFloat32] (m : @& CLFloat32) (xs : @& CLBuffer Float32) (extents :
// @& Array USize) (off : USize) (strides : @& Array USize) : CLFloat32`: the tree sum (`OpenCL.Spec.treeSum`,
// the strided lanes and halving tree of `reduce.cl`) of `exp (xs[off + Σ idx·stride] - m)` over the
// row-major indices `idx` below `extents`, as a **pending** device scalar. As `numleanopencl_rops_max`
// (borrowed `xs`, `n`, `inst`, `dflt`; no index: the host scalar `+0`), with:
// * `m` by `numleanopencl_scalar_set_args` (the scalar triple of plan rule 2): a host scalar by value (0
//   bytes up), a pending one as its `cl_mem` (read on the device, no sync);
// * stage 1 is `rsumexp_stage1` of `rops.cl`, stage 2 is `reduce_stage2` of `reduce.cl` (the same halving
//   tree over the partials as `tensorSum`);
// * 2 launches, 2 allocations, 0 syncs, 0 bytes up (a host-view `xs` adds 1 allocation and its bytes up).
LEAN_EXPORT lean_obj_res numleanopencl_rops_sumexpsub(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg dflt,
                                                      b_lean_obj_arg m, b_lean_obj_arg xs, b_lean_obj_arg extents,
                                                      size_t off, b_lean_obj_arg strides) {
    (void)inst;
    (void)dflt;
    return rops_run("sumExpSub", n, xs, extents, off, strides, "rsumexp_stage1", "reduce", "reduce_stage2",
                    SUM_LANES, SUM_GROUPS, m, rops_zero);
}

// `CLTensor.softmaxRaw (m s : @& CLFloat32) (xs : CLBuffer Float32) (extents : @& Array USize) (off : USize)
// (strides : @& Array USize) : CLBuffer Float32`: `xs[off + Σ idx·stride] := exp (xs[…] - m) / s` for every
// `idx` below `extents` (the kernel `rsoftmax`, x and y the same layout of one buffer). `m` and `s` are
// borrowed device scalars, `xs` owned. `n` and `inst` are the `ByteRepr Float32 4` arguments; neither is used.
// * No index (a zero extent; not reachable from Lean): `xs` itself, no OpenCL call.
// * The layout must stay in the buffer: an internal panic otherwise. It is trusted to be injective (the Lean
//   caller passes the identity layout).
// * `xs` an exclusive buffer object: written in place, 0 allocations. A shared one is copied on the device
//   first (1 allocation, the original intact); a host `ByteArray` is uploaded (1 allocation and its bytes
//   up). This is safe in place because the reductions that read `xs` were enqueued earlier on the in-order
//   queue, and each work item reads and writes only its own element.
// * `m` and `s` by `numleanopencl_scalar_set_args` (host: by value, pending: their `cl_mem`, no sync).
// * Then `numleanopencl_layout_launches` launches (1 for at most `MAX_RANK` axes), no sync. On failure it
//   panics and returns `xs` (or its copy).
LEAN_EXPORT lean_obj_res numleanopencl_rops_softmax(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg m,
                                                    b_lean_obj_arg s, lean_obj_arg xs, b_lean_obj_arg extents,
                                                    size_t off, b_lean_obj_arg strides) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    const size_t eb = 4;
    if (v.elem_bytes != eb) lean_internal_panic("NumLeanOpenCL: softmax: the element size is not that of Float32");
    numleanopencl_layout L;
    size_t offs[2] = {off, off};
    b_lean_obj_arg strs[2] = {strides, strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return xs;
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count)) lean_internal_panic("NumLeanOpenCL: softmax: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("rops", ROPS_FLOAT32_OPTIONS, "rsoftmax", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(xs, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(xs, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(xs, what, e);
    cl_mem mem = numleanopencl_buffer_mem(r);
    cl_mem mems[2] = {mem, mem};
    numleanopencl_scalar_arg sm, ss;
    numleanopencl_arg sargs[6];
    numleanopencl_scalar_set_args(m, eb, &sm, sargs);
    numleanopencl_scalar_set_args(s, eb, &ss, sargs + 3);
    e = numleanopencl_ring_launch(&L, k, mems, sargs, 6);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "rsoftmax kernel", e);
    return r;
}
