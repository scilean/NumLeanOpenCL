/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Complex kernel maps (the hand-written reference): NumLean's `ComplexTensorKernelOps` on device tensors of complex scalars
// (`NumLeanOpenCL/Data/Kernel/ComplexMap.lean`, `c/numleanopencl_kmap.c`). As `kmap.cl`, compiled after a prelude
// that the Lean side prints from the two-sorted tree (`ComplexMapExpr`, `RealMapExpr`):
//
// * `KF1(v0)`, `KF2(v0, v1)`: a complex expression (type `T`, `float2`/`double2`), and `KR1(v0)`: a real one (type
//   `R`), over the complex inputs `v0`, `v1`, the real parameters `p0, p1, …` and the complex ones `q0, q1, …`;
// * `KPARAMS`, `KLOAD`: the parameters, one triple each (design rule 2), the real ones first.
//
// NumLean's `ComplexMapExpr.toCExpr` is not used: its C99 complex `*`, `/` are not componentwise on the vector
// types. The complex operations are those of the device scalars (`scalar.cl`): `c_add`, `c_sub` componentwise,
// `c_mul` `(a c - b d, a d + b c)`, `c_div a b = c_mul(a, c_inv(b))`, `c_neg`, `c_conj` (exact), `c_abs` the scaled
// hypot of NumLean's `Complex32.abs` / `Complex64.abs` — NumLean's formulas, one float operation at a time (the
// limitation: device float semantics = host float semantics, `docs/design/device-scalars.md`). Real operations as in `kmap.cl`.
//
// Kernels: `kcmap`, `kczip` (complex to complex, in place), `kcmax_stage1/2` and `kcsum_stage1/2` (the real-valued
// `KR1` over the entries, the max tree and the sum tree of `kmap.cl`, real partials and result).
// Build options: -D T=float2 -D R=float -D IS_COMPLEX=1, or `double2`/`double` with NUMLEAN_FP64.
#pragma OPENCL FP_CONTRACT OFF

#define MAX_RANK 4
#define LOG2_LANES 8
#define LANES (1u << LOG2_LANES)
#define SUM_LOG2_LANES 8
#define SUM_LOG2_GROUPS 6
#define SUM_LANES (1u << SUM_LOG2_LANES)
#define SUM_GROUPS (1u << SUM_LOG2_GROUPS)
// The most groups of the sum tree (`NUMLEANOPENCL_REDUCE_MAX_LOG2_GROUPS`): the group count is chosen from the length by
// the host (`numleanopencl_reduce_groups`, `Spec.reduceLog2GroupsFor`), stage 1 reads it as `get_num_groups(0)`.
#define MAX_SUM_GROUPS 1024u

#ifndef T
#error "kcmap.cl: define T (the complex scalar type)"
#endif
#ifndef R
#error "kcmap.cl: define R (the real type of the scalar)"
#endif
#if !IS_COMPLEX
#error "kcmap.cl: complex scalars only (the real kernel maps are `kmap.cl`)"
#endif
#ifndef KPARAMS
#error "kcmap.cl: the generated prelude must define KPARAMS and KLOAD"
#endif

// NumLean's `ROps.max` / `ROps.min` of the real scalar.
static R k_max(R a, R b) {
    return isnan(b) ? b : (a < b ? b : a);
}

static R k_min(R a, R b) {
    return isnan(b) ? b : (b < a ? b : a);
}

// The powers `a ^ 2`, `a ^ 3` of NumLean's real scalars (`Float32.powNat`, `Float64.powNat`): products, left to right.
static R k_sq(R a) {
    return a * a;
}

static R k_cube(R a) {
    return a * a * a;
}

// NumLean's complex operations (`scalar.cl`).
static T c_add(T p, T q) {
    R re = p.x + q.x;
    R im = p.y + q.y;
    return (T)(re, im);
}

static T c_sub(T p, T q) {
    R re = p.x - q.x;
    R im = p.y - q.y;
    return (T)(re, im);
}

static T c_mul(T p, T q) {
    R re = p.x * q.x - p.y * q.y;
    R im = p.x * q.y + p.y * q.x;
    return (T)(re, im);
}

static T c_inv(T p) {
    R d = p.x * p.x + p.y * p.y;
    R re = p.x / d;
    R im = (-p.y) / d;
    return (T)(re, im);
}

static T c_div(T p, T q) {
    return c_mul(p, c_inv(q));
}

static T c_neg(T p) {
    return (T)(-p.x, -p.y);
}

static T c_conj(T p) {
    return (T)(p.x, -p.y);
}

static T c_make(R a, R b) {
    return (T)(a, b);
}

// `Complex32.abs`: the scaled hypot (`scalar.cl`'s `c_abs`).
static R c_abs(T z) {
    R a = fabs(z.x);
    R b = fabs(z.y);
    if (isinf(a) || isinf(b)) return INFINITY;
    if (isnan(a) || isnan(b)) return a + b;
    R m = a < b ? b : a;
    R s = a < b ? a : b;
    if (m == (R)0) return (R)0;
    R r = s / m;
    return m * sqrt((R)1 + r * r);
}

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

static void layout_offsets(ulong g, uint rank, ulong4 ext, ulong4 str_a, ulong4 str_b, ulong* a, ulong* b) {
    ulong rest = g;
    if (rank > 3) LAYOUT_SPLIT(ext.s3, (*a += idx_ * str_a.s3, *b += idx_ * str_b.s3));
    if (rank > 2) LAYOUT_SPLIT(ext.s2, (*a += idx_ * str_a.s2, *b += idx_ * str_b.s2));
    if (rank > 1) LAYOUT_SPLIT(ext.s1, (*a += idx_ * str_a.s1, *b += idx_ * str_b.s1));
    *a += rest * str_a.s0;
    *b += rest * str_b.s0;
}

#ifdef KF1
__kernel void kcmap(__global T* x, ulong xoff, ulong total, uint rank, ulong4 ext, ulong4 xstr KPARAMS) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    KLOAD
    ulong xi = xoff, unused = 0;
    layout_offsets(g, rank, ext, xstr, xstr, &xi, &unused);
    T v0 = x[xi];
    x[xi] = KF1(v0);
}
#endif  // KF1

#ifdef KF2
__kernel void kczip(__global T* x, ulong xoff, __global const T* y, ulong yoff, ulong total, uint rank, ulong4 ext,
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

#ifdef KR1
static void pair_tree(__local R* buf, uint n, uint lid, uint lsz) {
    for (uint s = 1; s < n; s <<= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        uint pairs = n / (2 * s);
        for (uint v = lid; v < pairs; v += lsz) {
            uint lo = 2 * s * v;
            R a = buf[lo];
            R b = buf[lo + s];
            buf[lo] = k_max(a, b);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void kcmax_stage1(__global const T* x, ulong xoff, ulong total, uint rank, ulong4 ext, ulong4 xstr,
                           __global R* partials, ulong ngroups KPARAMS) {
    __local R buf[LANES];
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
        R acc = (R)(-INFINITY);
        for (ulong i = start; i < end; i++) {
            ulong xi = xoff, unused = 0;
            layout_offsets(i, rank, ext, xstr, xstr, &xi, &unused);
            T v0 = x[xi];
            acc = k_max(acc, KR1(v0));
        }
        buf[v] = acc;
    }
    pair_tree(buf, LANES, lid, lsz);
    if (lid == 0) partials[g] = buf[0];
}

__kernel void kcmax_stage2(__global const R* partials, __global R* out, ulong ngroups) {
    __local R buf[LANES];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong c2 = (ngroups + LANES - 1) / LANES;
    for (uint v = lid; v < LANES; v += lsz) {
        ulong start = (ulong)v * c2;
        ulong end = start + c2 < ngroups ? start + c2 : ngroups;
        R acc = (R)(-INFINITY);
        for (ulong i = start; i < end; i++) acc = k_max(acc, partials[i]);
        buf[v] = acc;
    }
    pair_tree(buf, LANES, lid, lsz);
    if (lid == 0) out[0] = buf[0];
}

static void halving_tree(__local R* buf, uint n, uint lid, uint lsz) {
    for (uint s = n >> 1; s >= 1; s >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint v = lid; v < s; v += lsz) {
            R lo = buf[v];
            R hi = buf[v + s];
            buf[v] = lo + hi;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void kcsum_stage1(__global const T* x, ulong xoff, ulong total, uint rank, ulong4 ext, ulong4 xstr,
                           __global R* partials KPARAMS) {
    __local R buf[SUM_LANES];
    KLOAD
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong g = (ulong)get_group_id(0);
    ulong stride = (ulong)SUM_LANES * (ulong)get_num_groups(0);
    for (uint v = lid; v < SUM_LANES; v += lsz) {
        R acc = (R)0;
        for (ulong i = g * SUM_LANES + v; i < total; i += stride) {
            ulong xi = xoff, unused = 0;
            layout_offsets(i, rank, ext, xstr, xstr, &xi, &unused);
            T v0 = x[xi];
            R t = KR1(v0);
            acc = acc + t;
        }
        buf[v] = acc;
    }
    halving_tree(buf, SUM_LANES, lid, lsz);
    if (lid == 0) partials[g] = buf[0];
}

__kernel void kcsum_stage2(__global const R* partials, __global R* out, ulong ngroups) {
    __local R buf[MAX_SUM_GROUPS];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    for (uint v = lid; v < (uint)ngroups; v += lsz) buf[v] = partials[v];
    halving_tree(buf, (uint)ngroups, lid, lsz);
    if (lid == 0) out[0] = buf[0];
}
#endif  // KR1
