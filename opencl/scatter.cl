/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// `tensorScatterAdd` (design rules 5 and 8): NumLean's ordered scatter-add `Vector.tensorScatterAdd`,
// `dst[dstMap i] := dst[dstMap i] + src[srcMap i]` for `i` in row-major order of the shape. Deterministic in
// source order per destination, without atomics.
//
// Build options (all required, those of `ring.cl`): -D T=<scalar type>, -D R=<its real type> and
// -D IS_COMPLEX=<0|1>. Only `+` of the scalar type is used (componentwise for a complex scalar).
//
// * `scatter_injective(src, soff, dst, doff, total, rank, ext, sstr, dstr)` (the ring argument order): the
//   destination layout is injective (the host's sufficient test), so every destination is visited once:
//   one work item per index, `dst[d] = dst[d] + src[s]`. `src` and `dst` are different buffers.
// * `scatter_csr(src, dst, dests, starts, offs, ndest)`: the CSR by destination built on the host
//   (`c/numleanopencl_scatter.c`): work item `w < ndest` owns the destination `dests[w]` and adds the
//   sources `offs[starts[w]] … offs[starts[w+1] - 1]`, which are in the row-major order of the logical
//   index (stable), into `acc = dst[d]`: exactly the order of the ordered fold restricted to `d`. Every
//   destination is written by one work item only.
#pragma OPENCL FP_CONTRACT OFF

// Must equal NUMLEANOPENCL_MAX_RANK in c/numleanopencl.h.
#define MAX_RANK 4

#ifndef T
#error "scatter.cl: define T (the scalar type)"
#endif
#ifndef R
#error "scatter.cl: define R (the real type of the scalar)"
#endif
#ifndef IS_COMPLEX
#error "scatter.cl: define IS_COMPLEX (0 or 1)"
#endif

#if IS_COMPLEX

// `Complex32`: `⟨x, y⟩ + ⟨x', y'⟩ = ⟨x + x', y + y'⟩`.
static T s_add(T p, T q) {
    R re = p.x + q.x;
    R im = p.y + q.y;
    return (T)(re, im);
}

#else

static T s_add(T p, T q) {
    return p + q;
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

__kernel void scatter_injective(__global const T* src, ulong soff, __global T* dst, ulong doff, ulong total, uint rank,
                                ulong4 ext, ulong4 sstr, ulong4 dstr) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong si = soff, di = doff;
    layout_offsets(g, rank, ext, sstr, dstr, &si, &di);
    T d = dst[di];
    dst[di] = s_add(d, src[si]);
}

__kernel void scatter_csr(__global const T* src, __global T* dst, __global const ulong* dests,
                          __global const ulong* starts, __global const ulong* offs, ulong ndest) {
    ulong w = (ulong)get_global_id(0);
    if (w >= ndest) return;
    ulong d = dests[w];
    T acc = dst[d];
    ulong end = starts[w + 1];
    for (ulong t = starts[w]; t < end; t++) acc = s_add(acc, src[offs[t]]);
    dst[d] = acc;
}
