// Byte-generic fill: element `i` of `dst` (`count` elements of ELEM_BYTES bytes) gets one pattern.
//
// Build option: -D ELEM_BYTES=<n>, the element size in bytes. The sizes 1, 2, 4, 8 and 16 store
// one typed value per element; every other size copies the pattern byte by byte.
//
// The pattern is the kernel argument `value`, or element 0 of `value_buf` when `on_device != 0`
// (plan rule 2: `(value, buf, on_device)`; the branch is uniform over the work items). The kernel
// only moves bits, and one work item writes one element, so the result does not depend on the
// work-group size.
#pragma OPENCL FP_CONTRACT OFF

#ifndef ELEM_BYTES
#error "fill.cl: define ELEM_BYTES (the element size in bytes)"
#endif

#if ELEM_BYTES == 1
typedef uchar elem_t;
#define TYPED_STORE
#elif ELEM_BYTES == 2
typedef ushort elem_t;
#define TYPED_STORE
#elif ELEM_BYTES == 4
typedef uint elem_t;
#define TYPED_STORE
#elif ELEM_BYTES == 8
typedef ulong elem_t;
#define TYPED_STORE
#elif ELEM_BYTES == 16
typedef uint4 elem_t;
#define TYPED_STORE
#else
typedef struct { uchar b[ELEM_BYTES]; } elem_t;
#endif

__kernel void fill(__global uchar* dst, ulong count,
                   elem_t value, __global const elem_t* value_buf, int on_device) {
    size_t i = get_global_id(0);
    if (i >= count) return;
    elem_t v = on_device ? value_buf[0] : value;
#ifdef TYPED_STORE
    ((__global elem_t*)dst)[i] = v;
#else
    __global uchar* p = dst + i * ELEM_BYTES;
    for (int k = 0; k < ELEM_BYTES; k++) p[k] = v.b[k];
#endif
}
