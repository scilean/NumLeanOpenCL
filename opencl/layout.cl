// Byte-generic layout copy (plan rules 7 and 8): `CLBuffer.copySlice` and the other `TensorType`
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
// may be the same buffer.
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

__kernel void copy_layout(__global const uchar* src, ulong src_off, __global uchar* dst, ulong dst_off,
                          ulong total, uint rank, ulong4 ext, ulong4 src_str, ulong4 dst_str) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong e[MAX_RANK] = {ext.s0, ext.s1, ext.s2, ext.s3};
    ulong ss[MAX_RANK] = {src_str.s0, src_str.s1, src_str.s2, src_str.s3};
    ulong ds[MAX_RANK] = {dst_str.s0, dst_str.s1, dst_str.s2, dst_str.s3};
    ulong si = src_off, di = dst_off;
    // The axes `rank-1 .. 1` by division; the outermost index is what remains (no division).
    ulong rest = g;
    for (int d = (int)rank - 1; d > 0; d--) {
        ulong idx = rest % e[d];
        rest /= e[d];
        si += idx * ss[d];
        di += idx * ds[d];
    }
    if (rank > 0) {
        si += rest * ss[0];
        di += rest * ds[0];
    }
#ifdef TYPED_COPY
    ((__global elem_t*)dst)[di] = ((__global const elem_t*)src)[si];
#else
    __global const uchar* s = src + si * ELEM_BYTES;
    __global uchar* t = dst + di * ELEM_BYTES;
    for (int k = 0; k < ELEM_BYTES; k++) t[k] = s[k];
#endif
}
