// `tensorScatterAdd` (plan rules 5 and 8): NumLean's ordered scatter-add `Vector.tensorScatterAdd`,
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

// The element offsets `*a`, `*b` of the index `g` in two layouts over the same axes (the last axis
// fastest). A copy of `layout_offsets` of `layout.cl`.
static void layout_offsets(ulong g, uint rank, ulong4 ext, ulong4 str_a, ulong4 str_b, ulong* a, ulong* b) {
    ulong e[MAX_RANK] = {ext.s0, ext.s1, ext.s2, ext.s3};
    ulong sa[MAX_RANK] = {str_a.s0, str_a.s1, str_a.s2, str_a.s3};
    ulong sb[MAX_RANK] = {str_b.s0, str_b.s1, str_b.s2, str_b.s3};
    ulong rest = g;
    for (int d = (int)rank - 1; d > 0; d--) {
        ulong idx = rest % e[d];
        rest /= e[d];
        *a += idx * sa[d];
        *b += idx * sb[d];
    }
    if (rank > 0) {
        *a += rest * sa[0];
        *b += rest * sb[0];
    }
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
