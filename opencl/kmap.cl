/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Kernel maps (the hand-written reference): NumLean's `TensorKernelOps` on device tensors of real scalars
// (`NumLeanOpenCL/Data/Kernel/`, `c/numleanopencl_kmap.c`). The function is a `MapExpr` printed by the Lean side
// into a generated *prelude* compiled before this file (`numleanopencl_get_kernel_prelude`); the prelude defines
//
// * `KF1(v0)` or `KF2(v0, v1)`: the printed expression, fully parenthesised, over the input element(s) `v0`, `v1`
//   and the parameters `p0, p1, …`, with literals as exact hexadecimal constants and the functions `fabs`, `sqrt`,
//   `exp`, `log`, `sin`, `cos` (OpenCL's, the device's: the same built-ins as the scalar kernels of `scalar.cl`),
//   `pow` (exponents above 3), `k_min`, `k_max` (below: NumLean's `ROps.min`/`ROps.max`, not C's `fmin`/`fmax`)
//   and `k_sq`, `k_cube` (below);
// * `KPARAMS`: the parameter list appended to every kernel's arguments, one scalar triple per parameter
//   (design rule 2: `T p{i}_val, __global const T* p{i}_buf, int p{i}_dev`), empty without parameters;
// * `KLOAD`: the statements `T p{i} = p{i}_dev ? p{i}_buf[0] : p{i}_val;` (a pending parameter is read on the
//   device, no sync).
//
// Build options: those of `rops.cl` (-D T=float -D R=float -D IS_COMPLEX=0, or `double` with NUMLEAN_FP64).
// FP_CONTRACT OFF: the printed `a * b + c` is a product and a sum, never fused.
//
// * `kmap`: `x[xmap i] = KF1(x[xmap i])` for every index `i` of the shape, one work item each (global size `total`);
//   the host passes an exclusive buffer (in place) or a copy. Every work item reads and writes only its element
//   (`xmap` is injective).
// * `kzip`: `x[xmap i] = KF2(x[xmap i], y[ymap i])`, `y` read only (it may be `x` itself: then `y`'s layout is read
//   at the same index before the write, as NumLean's `Vector.tensorZip` reads `ys` from the input).
// * `kmax_stage1/2`: the order-preserving max tree of `rops.cl` (`rmax_stage1/2`, `OpenCL.Spec.maxTreeAt`) over
//   `KF1(x[xmap i])`: each lane folds its contiguous chunk in increasing `i` from `-∞`, then the adjacent-pair tree;
//   since `k_max` is associative with identity `-∞`, the result is the left fold of the law `tensorMapMax_eq_foldl`
//   whatever the group count.
// * `ksum_stage1/2`: the sum tree of `reduce.cl` (`reduce_sum_stage1`, `reduce_stage2`, `Spec.treeSum`) over
//   `KF1(x[xmap i])`: lane `p = g·L + v` adds the terms `p, p + P, …` from `+0`, then the halving trees.
#pragma OPENCL FP_CONTRACT OFF

// Must equal NUMLEANOPENCL_MAX_RANK in c/numleanopencl.h.
#define MAX_RANK 4
// The max tree: `rops.cl`'s constants.
#define LOG2_LANES 8
#define LANES (1u << LOG2_LANES)
// The sum tree: `reduce.cl`'s constants (`Spec.reduceLog2Lanes` / `reduceLog2Groups`).
#define SUM_LOG2_LANES 8
#define SUM_LOG2_GROUPS 6
#define SUM_LANES (1u << SUM_LOG2_LANES)
#define SUM_GROUPS (1u << SUM_LOG2_GROUPS)
// The most groups of the sum tree (`NUMLEANOPENCL_REDUCE_MAX_LOG2_GROUPS`): the group count is chosen from the length by
// the host (`numleanopencl_reduce_groups`, `Spec.reduceLog2GroupsFor`), stage 1 reads it as `get_num_groups(0)`.
#define MAX_SUM_GROUPS 1024u

#ifndef T
#error "kmap.cl: define T (the real scalar type)"
#endif
#if IS_COMPLEX
#error "kmap.cl: real scalars only (the complex kernel maps are `kcmap.cl`)"
#endif
#ifndef KPARAMS
#error "kmap.cl: the generated prelude must define KPARAMS and KLOAD"
#endif

// NumLean's `ROps.max a b = if b.isNaN then b else if a < b then b else a` (`rops.cl`'s `s_max`).
static T k_max(T a, T b) {
    return isnan(b) ? b : (a < b ? b : a);
}

// NumLean's `ROps.min a b = if b.isNaN then b else if b < a then b else a`.
static T k_min(T a, T b) {
    return isnan(b) ? b : (b < a ? b : a);
}

// The powers `a ^ 2`, `a ^ 3` of NumLean's real scalars (`Float32.powNat`, `Float64.powNat`): products, left to right.
static T k_sq(T a) {
    return a * a;
}

static T k_cube(T a) {
    return a * a * a;
}

static T s_add(T a, T b) {
    return a + b;
}

static T s_zero(void) {
    return (T)0;
}

static T s_neg_inf(void) {
    return (T)(-INFINITY);
}

// One axis of the layout split, as in `rops.cl` (exact integer arithmetic).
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

// The element offsets `*a`, `*b` of the row-major index `g` in two layouts over the same axes.
static void layout_offsets(ulong g, uint rank, ulong4 ext, ulong4 str_a, ulong4 str_b, ulong* a, ulong* b) {
    ulong rest = g;
    if (rank > 3) LAYOUT_SPLIT(ext.s3, (*a += idx_ * str_a.s3, *b += idx_ * str_b.s3));
    if (rank > 2) LAYOUT_SPLIT(ext.s2, (*a += idx_ * str_a.s2, *b += idx_ * str_b.s2));
    if (rank > 1) LAYOUT_SPLIT(ext.s1, (*a += idx_ * str_a.s1, *b += idx_ * str_b.s1));
    *a += rest * str_a.s0;
    *b += rest * str_b.s0;
}

#ifdef KF1
__kernel void kmap(__global T* x, ulong xoff, ulong total, uint rank, ulong4 ext, ulong4 xstr KPARAMS) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    KLOAD
    ulong xi = xoff, unused = 0;
    layout_offsets(g, rank, ext, xstr, xstr, &xi, &unused);
    T v0 = x[xi];
    x[xi] = KF1(v0);
}

// The adjacent-pair tree of `rops.cl` (`pairTree`) with `k_max`.
static void pair_tree(__local T* buf, uint n, uint lid, uint lsz) {
    for (uint s = 1; s < n; s <<= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        uint pairs = n / (2 * s);
        for (uint v = lid; v < pairs; v += lsz) {
            uint lo = 2 * s * v;
            T a = buf[lo];
            T b = buf[lo + s];
            buf[lo] = k_max(a, b);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void kmax_stage1(__global const T* x, ulong xoff, ulong total, uint rank, ulong4 ext, ulong4 xstr,
                          __global T* partials, ulong ngroups KPARAMS) {
    __local T buf[LANES];
    KLOAD
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong g = (ulong)get_group_id(0);
    ulong lanes = (ulong)LANES * ngroups;
    ulong chunk = (total + lanes - 1) / lanes;
    for (uint v = lid; v < LANES; v += lsz) {
        ulong q = g * LANES + v;
        ulong start = q * chunk;
        ulong end = start + chunk < total ? start + chunk : total;
        T acc = s_neg_inf();
        if (rank <= 1) {
            ulong xs = xstr.s0;
            for (ulong i = start; i < end; i++) {
                T v0 = x[xoff + i * xs];
                acc = k_max(acc, KF1(v0));
            }
        } else {
            for (ulong i = start; i < end; i++) {
                ulong xi = xoff, unused = 0;
                layout_offsets(i, rank, ext, xstr, xstr, &xi, &unused);
                T v0 = x[xi];
                acc = k_max(acc, KF1(v0));
            }
        }
        buf[v] = acc;
    }
    pair_tree(buf, LANES, lid, lsz);
    if (lid == 0) partials[g] = buf[0];
}

// Stage 2 (`rmax_stage2`): the order-preserving tree of the group values.
__kernel void kmax_stage2(__global const T* partials, __global T* out, ulong ngroups) {
    __local T buf[LANES];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong c2 = (ngroups + LANES - 1) / LANES;
    for (uint v = lid; v < LANES; v += lsz) {
        ulong start = (ulong)v * c2;
        ulong end = start + c2 < ngroups ? start + c2 : ngroups;
        T acc = s_neg_inf();
        for (ulong i = start; i < end; i++) acc = k_max(acc, partials[i]);
        buf[v] = acc;
    }
    pair_tree(buf, LANES, lid, lsz);
    if (lid == 0) out[0] = buf[0];
}

// The halving tree of `reduce.cl`.
static void halving_tree(__local T* buf, uint n, uint lid, uint lsz) {
    for (uint s = n >> 1; s >= 1; s >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint v = lid; v < s; v += lsz) {
            T lo = buf[v];
            T hi = buf[v + s];
            buf[v] = s_add(lo, hi);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void ksum_stage1(__global const T* x, ulong xoff, ulong total, uint rank, ulong4 ext, ulong4 xstr,
                          __global T* partials KPARAMS) {
    __local T buf[SUM_LANES];
    KLOAD
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong g = (ulong)get_group_id(0);
    ulong stride = (ulong)SUM_LANES * (ulong)get_num_groups(0);
    for (uint v = lid; v < SUM_LANES; v += lsz) {
        T acc = s_zero();
        if (rank <= 1) {
            ulong xs = xstr.s0;
            for (ulong i = g * SUM_LANES + v; i < total; i += stride) {
                T v0 = x[xoff + i * xs];
                T t = KF1(v0);
                acc = s_add(acc, t);
            }
        } else {
            for (ulong i = g * SUM_LANES + v; i < total; i += stride) {
                ulong xi = xoff, unused = 0;
                layout_offsets(i, rank, ext, xstr, xstr, &xi, &unused);
                T v0 = x[xi];
                T t = KF1(v0);
                acc = s_add(acc, t);
            }
        }
        buf[v] = acc;
    }
    halving_tree(buf, SUM_LANES, lid, lsz);
    if (lid == 0) partials[g] = buf[0];
}

// Stage 2 (`reduce_stage2`): the halving tree of the `G` group sums.
__kernel void ksum_stage2(__global const T* partials, __global T* out, ulong ngroups) {
    __local T buf[MAX_SUM_GROUPS];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    for (uint v = lid; v < (uint)ngroups; v += lsz) buf[v] = partials[v];
    halving_tree(buf, (uint)ngroups, lid, lsz);
    if (lid == 0) out[0] = buf[0];
}
#endif  // KF1

#ifdef KF2
__kernel void kzip(__global T* x, ulong xoff, __global const T* y, ulong yoff, ulong total, uint rank, ulong4 ext,
                   ulong4 xstr, ulong4 ystr KPARAMS) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    KLOAD
    ulong xi = xoff, yi = yoff;
    layout_offsets(g, rank, ext, xstr, ystr, &xi, &yi);
    T v0 = x[xi];
    T v1 = y[yi];
    x[xi] = KF2(v0, v1);
}
#endif  // KF2
