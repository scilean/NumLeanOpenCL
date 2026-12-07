/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Byte-generic fill: element `i` of `dst` (`count` elements of ELEM_BYTES bytes) gets one pattern.
//
// Build option: -D ELEM_BYTES=<n>, the element size in bytes. The sizes 1, 2, 4, 8 and 16 store
// one typed value per element; every other size copies the pattern byte by byte.
//
// The pattern is the kernel argument `value` (for elements of at most MAX_BY_VALUE_BYTES bytes), or element 0 of `value_buf` when `on_device != 0`
// (design rule 2: `(value, buf, on_device)`; the branch is uniform over the work items). The kernel
// only moves bits, and one work item writes one element, so the result does not depend on the
// work-group size.
#pragma OPENCL FP_CONTRACT OFF

// Must equal NUMLEANOPENCL_MAX_BY_VALUE_BYTES in c/numleanopencl.h. A larger pattern is always
// on the device, and `value` is a one-byte placeholder (kernel arguments have a size limit).
#define MAX_BY_VALUE_BYTES 128

#ifndef ELEM_BYTES
#error "fill.cl: define ELEM_BYTES (the element size in bytes)"
#endif

#if ELEM_BYTES == 1
typedef uchar elem_t;
typedef elem_t value_t;
#define TYPED_STORE
#elif ELEM_BYTES == 2
typedef ushort elem_t;
typedef elem_t value_t;
#define TYPED_STORE
#elif ELEM_BYTES == 4
typedef uint elem_t;
typedef elem_t value_t;
#define TYPED_STORE
#elif ELEM_BYTES == 8
typedef ulong elem_t;
typedef elem_t value_t;
#define TYPED_STORE
#elif ELEM_BYTES == 16
typedef uint4 elem_t;
typedef elem_t value_t;
#define TYPED_STORE
#else
typedef struct { uchar b[ELEM_BYTES]; } elem_t;
#if ELEM_BYTES <= MAX_BY_VALUE_BYTES
typedef elem_t value_t;
#else
typedef struct { uchar b[1]; } value_t;
#endif
#endif

__kernel void fill(__global uchar* dst, ulong count,
                   value_t value, __global const elem_t* value_buf, int on_device) {
    size_t i = get_global_id(0);
    if (i >= count) return;
#ifdef TYPED_STORE
    elem_t v = on_device ? value_buf[0] : value;
    ((__global elem_t*)dst)[i] = v;
#else
    // No private copy of a possibly large pattern: copy from where it is.
    __global uchar* p = dst + i * ELEM_BYTES;
    if (on_device) {
        __global const uchar* src = (__global const uchar*)value_buf;
        for (int k = 0; k < ELEM_BYTES; k++) p[k] = src[k];
    }
#if ELEM_BYTES <= MAX_BY_VALUE_BYTES
    else {
        for (int k = 0; k < ELEM_BYTES; k++) p[k] = value.b[k];
    }
#endif
#endif
}
