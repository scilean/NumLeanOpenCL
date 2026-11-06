// Reductions of real scalars: `CLTensor.maxEntry` (`NumLeanOpenCL/Data/CLTensor/MaxEntry.lean`), the
// order-preserving tree of `NumLeanOpenCL/Spec/OrderedTree.lean`, and `CLTensor.sumExpSub`
// (`NumLeanOpenCL/Data/CLTensor/SoftMax.lean`), the strided lane/halving tree of `reduce.cl`, each in two
// launches; and the element-wise `CLTensor.softmax` (`rsoftmax`), one launch.
//
// Build options (all required): -D T=float -D R=float -D IS_COMPLEX=0, or the same with `double` and NUMLEAN_FP64
// (`Float64`). The source stays generic in the
// real scalar `T`; complex scalars have no `ROps` and are rejected.
//
// The tree (`maxTreeAt` in `Spec/OrderedTree.lean`), with `L = 2^LOG2_LANES` lanes per group and `G` groups, a
// power of two between 64 and 16384 that the host chooses from `total` (about 16 elements per lane), `P = L·G`
// lanes and the chunk size `C = ⌈total / P⌉` (`chunkSize`):
// * stage 1 (`rmax_stage1`), `G` work-groups: lane `v` of group `g` is lane `q = g·L + v`; it computes
//   `acc = -∞; acc = s_max(acc, x[xmap i])` for `i = q·C, q·C + 1, …` below `min((q + 1)·C, total)`, in
//   increasing `i` (`chunkFold`; an empty chunk gives `-∞`), where `i` is the row-major index of the shape,
//   split by `layout_offsets`. The `L` lane values go to local memory and the adjacent-pair tree
//   `for s = 1, 2, …, L/2: buf[2·s·v] = s_max(buf[2·s·v], buf[2·s·v + s])` (a barrier per level) gives the
//   group value (`orderedGroup`, `pairTree`), written to `partials[g]`. The left operand always covers the
//   lower indices;
// * stage 2 (`rmax_stage2`), one work-group of `L` lanes: lane `v` folds the partials `[v·C₂, (v+1)·C₂)`,
//   `C₂ = ⌈G / L⌉`, in order, then the adjacent-pair tree (`orderedTree … maxLog2Lanes 0`), written to `out[0]`.
// `s_max(a, b) = isnan(b) ? b : (a < b ? b : a)` is NumLean's `ROps.max` (the `SCALAR_OP_MAX` of
// `scalar.cl`), a selection, not `fmax`: associative with the identity `-∞` but not commutative. Every
// order-preserving tree (contiguous chunks combined left to right) is therefore the sequential fold
// (`maxTreeAt_eq_foldl`), so the result is `Tensor.maxEntry` bit for bit whatever `G` is; the logical body
// `maxTree` (`G = 64`) and this tree agree (`maxTreeAt_eq_maxTree`).
// A work-group of `lsz` work items (any `lsz ≥ 1`, chosen by the host) runs the virtual lanes
// `v = lid, lid + lsz, …` in loops, at every level of the pair tree too: what is combined with what is a
// function of the lane numbers only, so the result does not depend on the local size or the schedule. No
// atomics, no communication between work-groups within a launch (the two stages are two launches of the
// in-order queue).
//
// `sumExpSub` (`rsumexp_stage1`, then `reduce_stage2` of `reduce.cl`): `Σ exp (x[i] - m)` in the tree of
// `Spec.treeSum` (the same as `reduce_sum_stage1`: `L = 256` lanes, `G = 64` groups, lane `p = g·L + v`
// adds the terms `p, p + P, p + 2P, …` below `total` from `+0`, then the halving tree
// `for s = L/2 … 1: buf[v] = buf[v] + buf[v + s]`, then the halving tree over the `G` partials). The term
// is formed per element, one float operation per statement: `d = x[xmap i] - m; t = exp(d); acc = acc + t`
// with the OpenCL built-in `exp` (as `SCALAR_OP_EXP` of `scalar.cl`), so the device `exp` may differ from
// the host's by a few ulps (plan rule 5). `m` is the scalar triple of plan rule 2,
// `(T m_val, __global const T* m_buf, int m_on_device)`: a pending `m` is read on the device, no sync.
//
// `softmax` (`rsoftmax`): `y[i] = exp (x[i] - m) / s` element-wise, one work item per element of the shape
// (global size `total`, local size NULL), `m` and `s` scalar triples. `d = x[xmap i] - m; e = exp(d); q =
// e / s; y[ymap i] = q`, one float operation per statement. `x` and `y` may be the same buffer with the same
// layout (the host passes it twice when it is exclusive): every work item reads and writes only its own
// element. `/` is the OpenCL division, correctly rounded only on devices that guarantee it (no
// `-cl-fp32-correctly-rounded-divide-sqrt`), so the result may differ from the host's by an ulp.
#pragma OPENCL FP_CONTRACT OFF

// Must equal NUMLEANOPENCL_MAX_RANK in c/numleanopencl.h.
#define MAX_RANK 4
// Must equal `NumLean.OpenCL.Spec.maxLog2Lanes` / `maxLog2Groups` and
// NUMLEANOPENCL_ROPS_LOG2_LANES / _GROUPS in c/numleanopencl.h.
#define LOG2_LANES 8
#define LOG2_GROUPS 6
#define LANES (1u << LOG2_LANES)
#define GROUPS (1u << LOG2_GROUPS)
// The tree of `sumExpSub`: must equal `NumLean.OpenCL.Spec.reduceLog2Lanes` / `reduceLog2Groups` (and the
// `LOG2_LANES` / `LOG2_GROUPS` of `reduce.cl`, whose `reduce_stage2` finishes the reduction).
#define SUM_LOG2_LANES 8
#define SUM_LOG2_GROUPS 6
#define SUM_LANES (1u << SUM_LOG2_LANES)
#define SUM_GROUPS (1u << SUM_LOG2_GROUPS)

#ifndef T
#error "rops.cl: define T (the real scalar type)"
#endif
#ifndef R
#error "rops.cl: define R (the real type of the scalar)"
#endif
#ifndef IS_COMPLEX
#error "rops.cl: define IS_COMPLEX (0)"
#endif
#if IS_COMPLEX
#error "rops.cl: real scalars only (complex scalars have no ROps)"
#endif

// NumLean's `ROps.max a b = if b.isNaN then b else if a < b then b else a`: the last NaN, else the first
// of equal values (`+0` and `-0` compare equal, so the left one stays).
static T s_max(T a, T b) {
    return isnan(b) ? b : (a < b ? b : a);
}

// `-∞`, the identity of `s_max` (`Spec.Float32.negInf`, bits `0xff800000` for `float`).
static T s_neg_inf(void) {
    return (T)(-INFINITY);
}

// One axis of the layout split (`layout_offsets`): `idx = rest % e`, `rest = rest / e`, then the offsets
// advance by `idx` times the axis strides. In 32-bit arithmetic when `rest` and `e` fit (the usual case:
// 64-bit division is a long software sequence on GPUs). Exact integer arithmetic either way.
#define LAYOUT_SPLIT(e, ACC)                                         \
    do {                                                             \
        ulong idx_;                                                  \
        if (((rest | (e)) >> 32) == 0) {                             \
            uint r_ = (uint)rest, e_ = (uint)(e);                    \
            uint q_ = r_ / e_;                                       \
            idx_ = (ulong)(r_ - q_ * e_);                            \
            rest = (ulong)q_;                                        \
        } else {                                                     \
            ulong q_ = rest / (e);                                   \
            idx_ = rest - q_ * (e);                                  \
            rest = q_;                                               \
        }                                                            \
        ACC;                                                         \
    } while (0)

// The element offsets `*a`, `*b` of the index `g` in two layouts over the same axes (the last axis
// fastest). A copy of `layout_offsets` of `layout.cl`.
static void layout_offsets(ulong g, uint rank, ulong4 ext, ulong4 str_a, ulong4 str_b, ulong* a, ulong* b) {
    // The axes `rank-1 .. 1` by division, unrolled on the vector components (a private array indexed at
    // run time would live in slow per-thread memory on GPUs); the outermost index is what remains.
    ulong rest = g;
    if (rank > 3) LAYOUT_SPLIT(ext.s3, (*a += idx_ * str_a.s3, *b += idx_ * str_b.s3));
    if (rank > 2) LAYOUT_SPLIT(ext.s2, (*a += idx_ * str_a.s2, *b += idx_ * str_b.s2));
    if (rank > 1) LAYOUT_SPLIT(ext.s1, (*a += idx_ * str_a.s1, *b += idx_ * str_b.s1));
    *a += rest * str_a.s0;
    *b += rest * str_b.s0;
}

// The adjacent-pair tree on `buf[0 .. n)` (`n` a power of two, `pairTree`): `for s = 1, 2, …, n/2:
// buf[2·s·v] = s_max(buf[2·s·v], buf[2·s·v + s])` for `v < n / (2·s)`, the work items taking the virtual
// lanes `v = lid, lid + lsz, …`. A level reads `buf[2·s·v]` and `buf[2·s·v + s]`, both written at the
// level before (or by the lanes); the barrier before each level orders them. Every work item runs the
// same number of barriers. Afterwards `buf[0]` is the result.
static void pair_tree(__local T* buf, uint n, uint lid, uint lsz) {
    for (uint s = 1; s < n; s <<= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        uint pairs = n / (2 * s);
        for (uint v = lid; v < pairs; v += lsz) {
            uint lo = 2 * s * v;
            T a = buf[lo];
            T b = buf[lo + s];
            buf[lo] = s_max(a, b);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Stage 1 of `maxEntry`: `partials[g]` is the value of group `g` (`orderedGroup`).
// Stage 1 of `maxEntry`: `partials[g]` is the value of group `g` (`orderedGroup`) of the order-preserving tree with
// `ngroups` groups (a power of two chosen by the host from the length, `c/numleanopencl_rops.c`): lane `q = g·L + v`
// folds its contiguous chunk `[q·C, (q+1)·C)`, `C = ⌈total / (L·ngroups)⌉`, in order. More groups mean shorter
// chunks, which neighbouring work items read close together (`OpenCL.Spec.maxTreeAt` in Lean).
__kernel void rmax_stage1(__global const T* x, ulong xoff, ulong total, uint rank, ulong4 ext, ulong4 xstr,
                          __global T* partials, ulong ngroups) {
    __local T buf[LANES];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong g = (ulong)get_group_id(0);
    ulong lanes = (ulong)LANES * ngroups;
    // `chunkSize P total = (total + P - 1) / P`
    ulong chunk = (total + lanes - 1) / lanes;
    for (uint v = lid; v < LANES; v += lsz) {
        ulong q = g * LANES + v;
        ulong start = q * chunk;
        ulong end = start + chunk < total ? start + chunk : total;
        T acc = s_neg_inf();
        if (rank <= 1) {
            // One axis: affine offsets, no division (the branch is hoisted out of the loop).
            ulong xs = xstr.s0;
            for (ulong i = start; i < end; i++) acc = s_max(acc, x[xoff + i * xs]);
        } else {
            for (ulong i = start; i < end; i++) {
                ulong xi = xoff, unused = 0;
                layout_offsets(i, rank, ext, xstr, xstr, &xi, &unused);
                acc = s_max(acc, x[xi]);
            }
        }
        buf[v] = acc;
    }
    pair_tree(buf, LANES, lid, lsz);
    if (lid == 0) partials[g] = buf[0];
}

// Stage 2, one work-group: `out[0]` is the order-preserving tree of the `ngroups` group values with one group of
// `L` lanes (lane `v` folds the partials `[v·C₂, (v+1)·C₂)`, `C₂ = ⌈ngroups / L⌉`, then the pair tree).
__kernel void rmax_stage2(__global const T* partials, __global T* out, ulong ngroups) {
    __local T buf[LANES];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong c2 = (ngroups + LANES - 1) / LANES;
    for (uint v = lid; v < LANES; v += lsz) {
        ulong start = (ulong)v * c2;
        ulong end = start + c2 < ngroups ? start + c2 : ngroups;
        T acc = s_neg_inf();
        for (ulong i = start; i < end; i++) acc = s_max(acc, partials[i]);
        buf[v] = acc;
    }
    pair_tree(buf, LANES, lid, lsz);
    if (lid == 0) out[0] = buf[0];
}

// The halving tree on `buf[0 .. n)` (`n` a power of two, `halvingTree`): `for s = n/2 … 1: buf[v] = buf[v] +
// buf[v + s]` for `v < s`, the work items taking the virtual lanes `v = lid, lid + lsz, …`. A copy of
// `halving_tree` of `reduce.cl`. Afterwards `buf[0]` is the result.
static void halving_tree(__local T* buf, uint n, uint lid, uint lsz) {
    for (uint s = n >> 1; s >= 1; s >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint v = lid; v < s; v += lsz) {
            T lo = buf[v];
            T hi = buf[v + s];
            buf[v] = lo + hi;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Stage 1 of `sumExpSub`: `partials[g]` is the sum of group `g` (`groupSum`) of the terms
// `exp (x[xmap i] - m)`.
__kernel void rsumexp_stage1(__global const T* x, ulong xoff, ulong total, uint rank, ulong4 ext, ulong4 xstr,
                             __global T* partials, T m_val, __global const T* m_buf, int m_on_device) {
    __local T buf[SUM_LANES];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong g = (ulong)get_group_id(0);
    ulong stride = (ulong)SUM_LANES * (ulong)SUM_GROUPS;
    T m = m_on_device ? m_buf[0] : m_val;
    for (uint v = lid; v < SUM_LANES; v += lsz) {
        T acc = (T)0;
        if (rank <= 1) {
            // One axis: affine offsets, no division (the branch is hoisted out of the loop).
            ulong xs = xstr.s0;
            for (ulong i = g * SUM_LANES + v; i < total; i += stride) {
                T d = x[xoff + i * xs] - m;
                T t = exp(d);
                acc = acc + t;
            }
        } else {
            for (ulong i = g * SUM_LANES + v; i < total; i += stride) {
                ulong xi = xoff, unused = 0;
                layout_offsets(i, rank, ext, xstr, xstr, &xi, &unused);
                T d = x[xi] - m;
                T t = exp(d);
                acc = acc + t;
            }
        }
        buf[v] = acc;
    }
    halving_tree(buf, SUM_LANES, lid, lsz);
    if (lid == 0) partials[g] = buf[0];
}

// Softmax: `y[yoff + Σ idx·ystr] := exp (x[xoff + Σ idx·xstr] - m) / s` (the body of NumLean's
// `Tensor.softmax` with the shift `m` and the sum `s` as scalar triples). Layouts as in `ring.cl`.
__kernel void rsoftmax(__global const T* x, ulong xoff, __global T* y, ulong yoff, ulong total, uint rank,
                       ulong4 ext, ulong4 xstr, ulong4 ystr, T m_val, __global const T* m_buf,
                       int m_on_device, T s_val, __global const T* s_buf, int s_on_device) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong xi = xoff, yi = yoff;
    layout_offsets(g, rank, ext, xstr, ystr, &xi, &yi);
    T m = m_on_device ? m_buf[0] : m_val;
    T s = s_on_device ? s_buf[0] : s_val;
    T d = x[xi] - m;
    T e = exp(d);
    T q = e / s;
    y[yi] = q;
}
