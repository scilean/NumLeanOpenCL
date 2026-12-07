/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// The fixed reduction tree of design rule 5 (`NumLeanOpenCL/Spec/Reduce.lean`): `tensorSum` and
// `tensorDot` on device tensors, in two launches.
//
// Build options (all required, those of `ring.cl`): -D T=<scalar type>, -D R=<its real type> and
// -D IS_COMPLEX=<0|1> (`float`/`float`/0 and `float2`/`float`/1, `.x` the real part).
//
// The tree, with `L = 2^LOG2_LANES` lanes per group, `G = 2^LOG2_GROUPS` groups, `P = L·G` lanes:
// * stage 1 (`reduce_sum_stage1`, `reduce_dot_stage1`), `G` work-groups: lane `v` of group `g` is lane
//   `p = g·L + v`; it computes `acc = 0; acc = acc + f(i)` for `i = p, p + P, p + 2P, …` below `total`
//   (`laneSum`), where `f(i)` is `x[xmap i]` (sum) or `star x[xmap i] * y[ymap i]` (dot) and `i` is the
//   row-major index of the shape, split by `layout_offsets`. The `L` lane values go to local memory and
//   the halving tree `for s = L/2 … 1: buf[v] = buf[v] + buf[v + s]` (a barrier per level) gives the
//   group sum (`groupSum`), written to `partials[g]`;
// * stage 2 (`reduce_stage2`), one work-group: the same halving tree over the `G` partials
//   (`treeReduce`), written to `out[0]`.
// The constants are literals and must equal `reduceLog2Lanes`/`reduceLog2Groups` in Lean. A work-group
// of `lsz` work items (any `lsz ≥ 1`, chosen by the host) runs the virtual lanes `v = lid, lid + lsz, …`
// in loops, at every level of the halving tree too: what is added to what is a function of the lane
// numbers only, so the bits do not depend on the local size or the schedule. No atomics, no
// communication between work-groups within a launch (the two stages are two launches of the in-order
// queue).
#pragma OPENCL FP_CONTRACT OFF

// Must equal NUMLEANOPENCL_MAX_RANK in c/numleanopencl.h.
#define MAX_RANK 4
// Must equal `NumLean.OpenCL.Spec.reduceLog2Lanes` / `reduceLog2Groups` and
// NUMLEANOPENCL_REDUCE_LOG2_LANES / _GROUPS in c/numleanopencl.h.
#define LOG2_LANES 8
#define LOG2_GROUPS 6
#define LANES (1u << LOG2_LANES)
#define GROUPS (1u << LOG2_GROUPS)
// The most groups of the sum tree (`NUMLEANOPENCL_REDUCE_MAX_LOG2_GROUPS`): the group count is chosen from the length by
// the host (`numleanopencl_reduce_groups`, `Spec.reduceLog2GroupsFor`), stage 1 reads it as `get_num_groups(0)`.
#define MAX_SUM_GROUPS 1024u

#ifndef T
#error "reduce.cl: define T (the scalar type)"
#endif
#ifndef R
#error "reduce.cl: define R (the real type of the scalar)"
#endif
#ifndef IS_COMPLEX
#error "reduce.cl: define IS_COMPLEX (0 or 1)"
#endif

#if IS_COMPLEX

// `Complex32`: `⟨x, y⟩ + ⟨x', y'⟩ = ⟨x + x', y + y'⟩`.
static T s_add(T p, T q) {
    R re = p.x + q.x;
    R im = p.y + q.y;
    return (T)(re, im);
}

// `Complex32`: `⟨a, b⟩ * ⟨c, d⟩ = ⟨a * c - b * d, a * d + b * c⟩`.
static T s_mul(T p, T q) {
    R ac = p.x * q.x;
    R bd = p.y * q.y;
    R re = ac - bd;
    R ad = p.x * q.y;
    R bc = p.y * q.x;
    R im = ad + bc;
    return (T)(re, im);
}

// `Complex32`: `star ⟨re, im⟩ = ⟨re, -im⟩`.
static T s_star(T p) {
    R im = -p.y;
    return (T)(p.x, im);
}

#else

static T s_add(T p, T q) {
    return p + q;
}

static T s_mul(T p, T q) {
    return p * q;
}

// `star` is the identity on a real scalar.
static T s_star(T p) {
    return p;
}

#endif

// The `0` of the scalar (`+0`, both components for a complex scalar).
static T s_zero(void) {
    return (T)((R)0);
}

// `acc + p * q`: with USE_FMA (`OpenCL.enableFMA`, `NUMLEAN_OPENCL_FMA=1`) one fused multiply-add per real
// component (`fma`, correctly rounded, deterministic; a complex product-sum is two nested `fma`s per component),
// otherwise the separate product and sum of NumLean's definitions. Only the accumulations of the reductions use it
// (their logical bodies are admissible values, and NumLean's rounding bounds hold with or without FMA).
#ifdef USE_FMA
#if IS_COMPLEX
static T s_muladd(T acc, T p, T q) {
    R re = fma(p.x, q.x, fma(-p.y, q.y, acc.x));
    R im = fma(p.x, q.y, fma(p.y, q.x, acc.y));
    return (T)(re, im);
}
#else
static T s_muladd(T acc, T p, T q) {
    return fma(p, q, acc);
}
#endif
#else
static T s_muladd(T acc, T p, T q) {
    return s_add(acc, s_mul(p, q));
}
#endif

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

// The halving tree on `buf[0 .. n)` (`n` a power of two): `for s = n/2 … 1: buf[v] = buf[v] + buf[v + s]`
// for `v < s`, the work items taking the virtual lanes `v = lid, lid + lsz, …`. A level reads only
// `buf[v]` and `buf[v + s]` with `v + s < 2s`, written at the level before; the barrier before each level
// orders them. Every work item runs the same number of barriers. Afterwards `buf[0]` is the result.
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

// Stage 1 of `tensorSum`: `partials[g]` is the sum of group `g` (`groupSum`).
__kernel void reduce_sum_stage1(__global const T* x, ulong xoff, ulong total, uint rank, ulong4 ext, ulong4 xstr,
                                __global T* partials) {
    __local T buf[LANES];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong g = (ulong)get_group_id(0);
    ulong stride = (ulong)LANES * (ulong)get_num_groups(0);
    for (uint v = lid; v < LANES; v += lsz) {
        T acc = s_zero();
        if (rank <= 1) {
            // One axis (the common case): the offset is affine in `i`, no division. The same terms in the
            // same order; hoisting the branch out of the loop keeps the loop body small, so the compiler keeps
            // several loads in flight.
            ulong xs = xstr.s0;
            for (ulong i = g * LANES + v; i < total; i += stride) acc = s_add(acc, x[xoff + i * xs]);
        } else {
            for (ulong i = g * LANES + v; i < total; i += stride) {
                ulong xi = xoff, unused = 0;
                layout_offsets(i, rank, ext, xstr, xstr, &xi, &unused);
                acc = s_add(acc, x[xi]);
            }
        }
        buf[v] = acc;
    }
    halving_tree(buf, LANES, lid, lsz);
    if (lid == 0) partials[g] = buf[0];
}

// Stage 1 of `tensorDot`: as `reduce_sum_stage1` with the term `star x[xmap i] * y[ymap i]`.
__kernel void reduce_dot_stage1(__global const T* x, ulong xoff, __global const T* y, ulong yoff, ulong total,
                                uint rank, ulong4 ext, ulong4 xstr, ulong4 ystr, __global T* partials) {
    __local T buf[LANES];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong g = (ulong)get_group_id(0);
    ulong stride = (ulong)LANES * (ulong)get_num_groups(0);
    for (uint v = lid; v < LANES; v += lsz) {
        T acc = s_zero();
        if (rank <= 1) {
            // One axis: as in `reduce_sum_stage1`.
            ulong xs = xstr.s0, ys = ystr.s0;
            for (ulong i = g * LANES + v; i < total; i += stride) {
                T sx = s_star(x[xoff + i * xs]);
                acc = s_muladd(acc, sx, y[yoff + i * ys]);
            }
        } else {
            for (ulong i = g * LANES + v; i < total; i += stride) {
                ulong xi = xoff, yi = yoff;
                layout_offsets(i, rank, ext, xstr, ystr, &xi, &yi);
                T sx = s_star(x[xi]);
                acc = s_muladd(acc, sx, y[yi]);
            }
        }
        buf[v] = acc;
    }
    halving_tree(buf, LANES, lid, lsz);
    if (lid == 0) partials[g] = buf[0];
}

// Stage 2, one work-group: `out[0]` is the halving tree of the `G` group sums (`treeReduce`).
__kernel void reduce_stage2(__global const T* partials, __global T* out, ulong ngroups) {
    __local T buf[MAX_SUM_GROUPS];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    for (uint v = lid; v < (uint)ngroups; v += lsz) buf[v] = partials[v];
    halving_tree(buf, (uint)ngroups, lid, lsz);
    if (lid == 0) out[0] = buf[0];
}
