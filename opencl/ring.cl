// Layout-aware ring kernels (plan rules 2, 5 and 8): `TensorRingOps` on device tensors.
//
// Build options (all required, as for `scalar.cl`): -D T=<scalar type>, -D R=<its real type> and
// -D IS_COMPLEX=<0|1>. The real program is `-DT=float -DR=float -DIS_COMPLEX=0`; the complex one
// `-DT=float2 -DR=float -DIS_COMPLEX=1`, where `.x` is the real and `.y` the imaginary part (the
// `ByteRepr Complex32` layout).
//
// The scalar operations are NumLean's, one float operation per statement and in the same order
// (`s_add`, `s_mul`, `s_star`), so that each kernel computes exactly its logical body: the
// expression of NumLean's `Vector.tensor*` at every index. A scalar argument is the triple of plan
// rule 2, `(T val, __global const T* buf, int on_device)` (`scalar_arg`: the branch is uniform; a
// host scalar is a kernel argument by value, a pending one is read from its one-element buffer).
//
// Layouts as in `layout.cl` (the host normalises them, `c/numleanopencl_layout.c`): at most MAX_RANK
// axes, extents `ext` and element strides per operand, by value, the axes `rank..3` unused (extent 1,
// stride 0); work item `g < total` splits `g` row-major over the extents (the last axis fastest).
// One work item per element of the shape, global size `total`, local size NULL: every work item
// writes its own output element (the output layout is injective) and reads only its own elements, so
// the result does not depend on the work-group size or the schedule. No atomics. No `restrict`.
#pragma OPENCL FP_CONTRACT OFF

// Must equal NUMLEANOPENCL_MAX_RANK in c/numleanopencl.h.
#define MAX_RANK 4

#ifndef T
#error "ring.cl: define T (the scalar type)"
#endif
#ifndef R
#error "ring.cl: define R (the real type of the scalar)"
#endif
#ifndef IS_COMPLEX
#error "ring.cl: define IS_COMPLEX (0 or 1)"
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

// The value of a scalar argument (plan rule 2): `on_device ? buf[0] : val`.
static T scalar_arg(T val, __global const T* buf, int on_device) {
    return on_device ? buf[0] : val;
}

// The element offsets `*a`, `*b` of the index `g` (below `total`) in two layouts over the same
// axes: `off_a + Σ idx·str_a`, `off_b + Σ idx·str_b` (the last axis fastest). A copy of
// `layout_offsets` of `layout.cl` (the sources are embedded separately, there is no `#include`).
static void layout_offsets(ulong g, uint rank, ulong4 ext, ulong4 str_a, ulong4 str_b, ulong* a, ulong* b) {
    ulong e[MAX_RANK] = {ext.s0, ext.s1, ext.s2, ext.s3};
    ulong sa[MAX_RANK] = {str_a.s0, str_a.s1, str_a.s2, str_a.s3};
    ulong sb[MAX_RANK] = {str_b.s0, str_b.s1, str_b.s2, str_b.s3};
    // The axes `rank-1 .. 1` by division; the outermost index is what remains (no division).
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

// `Vector.tensorScal`: `data[off + Σ idx·str] := a * data[off + Σ idx·str]`.
__kernel void ring_scal(__global T* data, ulong off, ulong total, uint rank, ulong4 ext, ulong4 str,
                        T a_val, __global const T* a_buf, int a_on_device) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong i = off, unused = 0;
    layout_offsets(g, rank, ext, str, str, &i, &unused);
    T a = scalar_arg(a_val, a_buf, a_on_device);
    T x = data[i];
    data[i] = s_mul(a, x);
}

// `Vector.tensorAxpy`: `y[yoff + Σ idx·ystr] := y[…] + a * x[xoff + Σ idx·xstr]`. `x` and `y` are
// different buffers (the host copies a shared `y`); `x` may be a broadcast layout.
__kernel void ring_axpy(__global const T* x, ulong xoff, __global T* y, ulong yoff, ulong total, uint rank,
                        ulong4 ext, ulong4 xstr, ulong4 ystr, T a_val, __global const T* a_buf,
                        int a_on_device) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong xi = xoff, yi = yoff;
    layout_offsets(g, rank, ext, xstr, ystr, &xi, &yi);
    T a = scalar_arg(a_val, a_buf, a_on_device);
    T ax = s_mul(a, x[xi]);
    T yv = y[yi];
    y[yi] = s_add(yv, ax);
}

// `Vector.tensorAxpySelf`: `data[dst] := data[dst] + a * data[src]` for the two layouts `src` and `dst`
// of one buffer (`src` and `dst` are the same `cl_mem`, the host passes it twice). Legal in one pass:
// the destination layout is injective and the two ranges are disjoint, so no work item reads an
// element another one writes (the source layout may repeat: a broadcast).
__kernel void ring_axpy_self(__global T* src, ulong soff, __global T* dst, ulong doff, ulong total, uint rank,
                             ulong4 ext, ulong4 sstr, ulong4 dstr, T a_val, __global const T* a_buf,
                             int a_on_device) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong si = soff, di = doff;
    layout_offsets(g, rank, ext, sstr, dstr, &si, &di);
    T a = scalar_arg(a_val, a_buf, a_on_device);
    T ax = s_mul(a, src[si]);
    T dv = dst[di];
    dst[di] = s_add(dv, ax);
}

// `Vector.tensorMul`: `y[yoff + Σ idx·ystr] := y[…] * x[xoff + Σ idx·xstr]`, in this operand order
// (`ys[i] * xs[i]`; complex multiplication does not commute bitwise). `x` and `y` are different
// buffers (the host copies a shared `y`); `x` may be a broadcast layout.
__kernel void ring_mul(__global const T* x, ulong xoff, __global T* y, ulong yoff, ulong total, uint rank,
                       ulong4 ext, ulong4 xstr, ulong4 ystr) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong xi = xoff, yi = yoff;
    layout_offsets(g, rank, ext, xstr, ystr, &xi, &yi);
    T yv = y[yi];
    y[yi] = s_mul(yv, x[xi]);
}

// The element offsets `*a`, `*b`, `*c` of the index `g` (below `total`) in three layouts over the same
// axes (`layout_offsets` for three layouts).
static void layout_offsets3(ulong g, uint rank, ulong4 ext, ulong4 str_a, ulong4 str_b, ulong4 str_c, ulong* a,
                            ulong* b, ulong* c) {
    ulong e[MAX_RANK] = {ext.s0, ext.s1, ext.s2, ext.s3};
    ulong sa[MAX_RANK] = {str_a.s0, str_a.s1, str_a.s2, str_a.s3};
    ulong sb[MAX_RANK] = {str_b.s0, str_b.s1, str_b.s2, str_b.s3};
    ulong sc[MAX_RANK] = {str_c.s0, str_c.s1, str_c.s2, str_c.s3};
    ulong rest = g;
    for (int d = (int)rank - 1; d > 0; d--) {
        ulong idx = rest % e[d];
        rest /= e[d];
        *a += idx * sa[d];
        *b += idx * sb[d];
        *c += idx * sc[d];
    }
    if (rank > 0) {
        *a += rest * sa[0];
        *b += rest * sb[0];
        *c += rest * sc[0];
    }
}

// `Vector.tensorGer`: `A[aoff + Σ idx·astr] := A[…] + (alpha * x[xoff + Σ idx·xstr]) * y[yoff + Σ idx·ystr]`
// over the concatenated shape `rows ++ cols` (one work item per element): `xstr` is `x`'s layout on the row
// axes and 0 on the column axes, `ystr` is 0 on the row axes and `y`'s layout on the column axes. The
// product is `(alpha * x) * y`, as written in NumLean. `A` is a different buffer from `x` and `y` (the host
// copies a shared `A`); its layout is injective.
__kernel void ring_ger(__global const T* x, ulong xoff, __global const T* y, ulong yoff, __global T* A,
                       ulong aoff, ulong total, uint rank, ulong4 ext, ulong4 xstr, ulong4 ystr, ulong4 astr,
                       T alpha_val, __global const T* alpha_buf, int alpha_on_device) {
    ulong g = (ulong)get_global_id(0);
    if (g >= total) return;
    ulong xi = xoff, yi = yoff, ai = aoff;
    layout_offsets3(g, rank, ext, xstr, ystr, astr, &xi, &yi, &ai);
    T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
    T ax = s_mul(alpha, x[xi]);
    T axy = s_mul(ax, y[yi]);
    T av = A[ai];
    A[ai] = s_add(av, axy);
}
