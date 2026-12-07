/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Byte-generic layout copy (design rules 7 and 8): `CLBuffer.copySlice` and the other `TensorType`
// data movement.
//
// Build option: -D ELEM_BYTES=<n>, the element size in bytes. The sizes 1, 2, 4, 8 and 16 move one
// typed value per element; every other size copies byte by byte.
//
// The layout is at most MAX_RANK axes after the host's normalisation (`c/numleanopencl_layout.c`):
// extents `ext` and element strides `src_str`, `dst_str`, passed by value; the axes `rank..3` are
// unused. Work item `g < total` splits `g` row-major over the extents (the last axis fastest) and
// copies element `src_off + Σ idx·src_str` to `dst_off + Σ idx·dst_str`, in `ulong` arithmetic.
// One work item moves one element and reads nothing another one writes (the destination layout is
// injective, and a source that shares the buffer is disjoint from the destination), so the result
// does not depend on the work-group size or the schedule. No `restrict`: source and destination
// may be the same buffer (`CLBuffer.copySliceSelf`). `swap_layout` exchanges two layouts of one
// buffer (`CLBuffer.swapSliceSelf`). `gather_blocks` is `CLBuffer.copyGather`.
#pragma OPENCL FP_CONTRACT OFF

// Must equal NUMLEANOPENCL_MAX_RANK in c/numleanopencl.h.
#define MAX_RANK 4

#ifndef ELEM_BYTES
#error "layout.cl: define ELEM_BYTES (the element size in bytes)"
#endif

#if ELEM_BYTES == 1
typedef uchar elem_t;
#define TYPED_COPY
#elif ELEM_BYTES == 2
typedef ushort elem_t;
#define TYPED_COPY
#elif ELEM_BYTES == 4
typedef uint elem_t;
#define TYPED_COPY
#elif ELEM_BYTES == 8
typedef ulong elem_t;
#define TYPED_COPY
#elif ELEM_BYTES == 16
typedef uint4 elem_t;
#define TYPED_COPY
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

// The element offsets `*a`, `*b` of the index `g` (below `total`) in two layouts over the same
// axes: `off_a + Σ idx·str_a`, `off_b + Σ idx·str_b` (the last axis fastest).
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

// `dst[dst_off + Σ idx·dst_str] := src[src_off + Σ idx·src_str]`. `src` and `dst` may be the same
// buffer (`CLBuffer.copySliceSelf`): the host guarantees that no work item reads an element that
// another one writes.
__kernel void copy_layout(__global const uchar* src, ulong src_off, __global uchar* dst, ulong dst_off,
                          ulong total, uint rank, ulong4 ext, ulong4 src_str, ulong4 dst_str) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong si = src_off, di = dst_off;
    layout_offsets(g, rank, ext, src_str, dst_str, &si, &di);
#ifdef TYPED_COPY
    ((__global elem_t*)dst)[di] = ((__global const elem_t*)src)[si];
#else
    __global const uchar* s = src + si * ELEM_BYTES;
    __global uchar* t = dst + di * ELEM_BYTES;
    for (int k = 0; k < ELEM_BYTES; k++) t[k] = s[k];
#endif
}

// Exchanges `data[off + Σ idx·str]` and `data[off2 + Σ idx·str2]` for every index (`CLBuffer.
// swapSliceSelf`). Work item `g` reads both elements, then writes them exchanged. The host
// guarantees that both layouts are injective and have disjoint ranges, so the 2·total elements
// touched are all different and no other work item reads or writes them.
__kernel void swap_layout(__global uchar* data, ulong off, ulong off2, ulong total, uint rank,
                          ulong4 ext, ulong4 str, ulong4 str2) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong a = off, b = off2;
    layout_offsets(g, rank, ext, str, str2, &a, &b);
#ifdef TYPED_COPY
    __global elem_t* p = (__global elem_t*)data;
    elem_t x = p[a];
    elem_t y = p[b];
    p[a] = y;
    p[b] = x;
#else
    __global uchar* s = data + a * ELEM_BYTES;
    __global uchar* t = data + b * ELEM_BYTES;
    for (int k = 0; k < ELEM_BYTES; k++) {
        uchar x = s[k];
        uchar y = t[k];
        s[k] = y;
        t[k] = x;
    }
#endif
}

// `CLBuffer.copyGather`: `dst` is `m` blocks of `width` elements; block `b` is block `table[b]` of
// `src` (elements `table[b]·width .. table[b]·width + width - 1`). Work item `g < total = m·width`
// copies element `table[g / width]·width + g % width` of `src` to `dst[g]`. The table is `ulong`
// (uploaded per call); repeated and out-of-order entries are fine, since only `src` is read and every
// work item writes its own element. `src` and `dst` are different buffers.
__kernel void gather_blocks(__global const uchar* src, __global uchar* dst, __global const ulong* table,
                            ulong width, ulong total) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong block = g / width;
    ulong si = table[block] * width + (g - block * width);
#ifdef TYPED_COPY
    ((__global elem_t*)dst)[g] = ((__global const elem_t*)src)[si];
#else
    __global const uchar* s = src + si * ELEM_BYTES;
    __global uchar* t = dst + g * ELEM_BYTES;
    for (int k = 0; k < ELEM_BYTES; k++) t[k] = s[k];
#endif
}
