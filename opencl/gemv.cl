/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// `tensorGemv` (design rules 2, 5 and 8): `y[ymap i] := alpha * dot i + beta * y[ymap i]` with the row dot
// `dot i` in the order of `OpenCL.Spec.gemvRowDot` (`NumLeanOpenCL/Spec/Gemv.lean`).
//
// Build options (all required, those of `ring.cl`): -D T=<scalar type>, -D R=<its real type> and
// -D IS_COMPLEX=<0|1> (`float`/`float`/0 and `float2`/`float`/1, `.x` the real part).
//
// Two descriptors, normalised on the host (`c/numleanopencl_ring.c`): the rows `(A rows, y)`, at most
// MAX_RANK axes per launch (more are looped on the host), and the columns `(A columns, x)`, at most
// MAX_RANK axes (more are packed into contiguous temporaries first). Element `(i, j)` of `A` is
// `A[aoff + Σ i·arstr + Σ j·acstr]`, element `j` of `x` is `x[xoff + Σ j·xstr]`, `i` and `j` the row-major
// indices of the row and column shapes (the last axis fastest).
//
// * `gemv_short` (rows of fewer than `gemvTreeMinCols` columns, one lane): one work item per row,
//   `acc = 0; acc = acc + A(i, j) * x(j)` for `j = 0, 1, …` in order (`treeReduce 0 0`, the sequential
//   fold); global size the number of rows, local size NULL (or the test cap).
// * `gemv_long` (`2^LOG2_LANES` lanes, one group, the tree of `reduce.cl` without the second stage): one
//   work-group per row; virtual lane `v` sums `j = v, v + L, …` from `0`, the `L` lane sums go to local
//   memory and the halving tree `buf[v] = buf[v] + buf[v + s]`, `s = L/2 … 1`, gives the dot. A work item
//   takes the virtual lanes `v = lid, lid + lsz, …`, so the bits do not depend on the local size.
//
// Both then write `y(i) = alpha * acc + beta * y(i)` (`alpha * acc`, `y` not read, under `HAS_BETA=0`: NumLean's
// `beta = none`), the entries of `A` conjugated under `CONJ_A` (NumLean's `conjA`), with `alpha` and `beta` the scalar triples of plan
// rule 2. Every row is written by one work item (or group) and `y` is not read by another row (`ymap` is
// injective), so the result does not depend on the schedule. No atomics.
#pragma OPENCL FP_CONTRACT OFF

// Must equal NUMLEANOPENCL_MAX_RANK in c/numleanopencl.h.
#define MAX_RANK 4
// Must equal `NumLean.OpenCL.Spec.reduceLog2Lanes` and NUMLEANOPENCL_REDUCE_LOG2_LANES.
#define LOG2_LANES 8
#define LANES (1u << LOG2_LANES)

#ifndef T
#error "gemv.cl: define T (the scalar type)"
#endif
#ifndef R
#error "gemv.cl: define R (the real type of the scalar)"
#endif
#ifndef IS_COMPLEX
#error "gemv.cl: define IS_COMPLEX (0 or 1)"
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

#else

static T s_add(T p, T q) {
    return p + q;
}

static T s_mul(T p, T q) {
    return p * q;
}

#endif

// The `0` of the scalar (`+0`).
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

// The value of a scalar argument (design rule 2): `on_device ? buf[0] : val`.
static T scalar_arg(T val, __global const T* buf, int on_device) {
    return on_device ? buf[0] : val;
}

// `star` of the scalar: `⟨x, -y⟩` on a complex scalar (exact).
#if IS_COMPLEX
static T s_conj(T p) {
    return (T)(p.x, -p.y);
}
#endif

// The entries of `A` as the product reads them: `star a` under `CONJ_A` (`conjA`, complex scalars only; a
// compile-time choice, no per-element branch).
#if IS_COMPLEX && defined(CONJ_A) && CONJ_A
#define LOAD_A(v) s_conj(v)
#else
#define LOAD_A(v) (v)
#endif

#ifndef HAS_BETA
#error "gemv.cl: define HAS_BETA (0 or 1)"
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

// `acc + A(i, j) * x(j)` for column `j` of the row whose `A` offset is `ai`.
static T gemv_acc(T acc, __global const T* A, ulong ai, __global const T* x, ulong xoff, ulong j, uint crank,
                  ulong4 cext, ulong4 acstr, ulong4 xstr) {
    ulong ca = ai, cx = xoff;
    layout_offsets(j, crank, cext, acstr, xstr, &ca, &cx);
    return s_muladd(acc, LOAD_A(A[ca]), x[cx]);
}

// `y(i) = alpha * acc + beta * y(i)`.
static T gemv_out(T alpha, T acc, T beta, T yv) {
    T a = s_mul(alpha, acc);
    T b = s_mul(beta, yv);
    return s_add(a, b);
}

// `y(i) = alpha * acc + beta * y(i)`, or `alpha * acc` without reading `y` when `beta = none` (`HAS_BETA=0`).
#if HAS_BETA
#define STORE_Y(yi, v) (y[(yi)] = gemv_out(alpha, (v), beta, y[(yi)]))
#else
#define STORE_Y(yi, v) (y[(yi)] = s_mul(alpha, (v)))
#endif

// Short rows: one work item per row, the sequential dot.
__kernel void gemv_short(__global const T* A, ulong aoff, __global T* y, ulong yoff, ulong rtotal, uint rrank,
                         ulong4 rext, ulong4 arstr, ulong4 ystr, __global const T* x, ulong xoff, ulong ctotal,
                         uint crank, ulong4 cext, ulong4 acstr, ulong4 xstr, T alpha_val,
                         __global const T* alpha_buf, int alpha_on_device, T beta_val, __global const T* beta_buf,
                         int beta_on_device) {
    ulong g = (ulong)get_global_id(0);
    if (g >= rtotal) return;
    ulong ai = aoff, yi = yoff;
    layout_offsets(g, rrank, rext, arstr, ystr, &ai, &yi);
    T acc = s_zero();
    if (crank <= 1) {
        // One column axis: affine offsets, no division (the branch is hoisted out of the loop).
        ulong acs = acstr.s0, xs = xstr.s0;
        for (ulong j = 0; j < ctotal; j++) acc = s_muladd(acc, LOAD_A(A[ai + j * acs]), x[xoff + j * xs]);
    } else {
        for (ulong j = 0; j < ctotal; j++) acc = gemv_acc(acc, A, ai, x, xoff, j, crank, cext, acstr, xstr);
    }
    T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
    T beta = scalar_arg(beta_val, beta_buf, beta_on_device);
    STORE_Y(yi, acc);
}

// Long rows: one work-group per row, `L` virtual lanes and the halving tree.
__kernel void gemv_long(__global const T* A, ulong aoff, __global T* y, ulong yoff, ulong rtotal, uint rrank,
                        ulong4 rext, ulong4 arstr, ulong4 ystr, __global const T* x, ulong xoff, ulong ctotal,
                        uint crank, ulong4 cext, ulong4 acstr, ulong4 xstr, T alpha_val,
                        __global const T* alpha_buf, int alpha_on_device, T beta_val, __global const T* beta_buf,
                        int beta_on_device) {
    __local T buf[LANES];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong g = (ulong)get_group_id(0);
    // `rtotal` is the number of groups, so `g < rtotal`: every work item reaches every barrier.
    ulong ai = aoff, yi = yoff;
    layout_offsets(g, rrank, rext, arstr, ystr, &ai, &yi);
    for (uint v = lid; v < LANES; v += lsz) {
        T acc = s_zero();
        if (crank <= 1) {
            // One column axis: affine offsets, no division (the branch is hoisted out of the loop).
            ulong acs = acstr.s0, xs = xstr.s0;
            for (ulong j = v; j < ctotal; j += LANES) acc = s_muladd(acc, LOAD_A(A[ai + j * acs]), x[xoff + j * xs]);
        } else {
            for (ulong j = v; j < ctotal; j += LANES)
                acc = gemv_acc(acc, A, ai, x, xoff, j, crank, cext, acstr, xstr);
        }
        buf[v] = acc;
    }
    for (uint s = LANES >> 1; s >= 1; s >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint v = lid; v < s; v += lsz) {
            T lo = buf[v];
            T hi = buf[v + s];
            buf[v] = s_add(lo, hi);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
        T beta = scalar_arg(beta_val, beta_buf, beta_on_device);
        STORE_Y(yi, buf[0]);
    }
}

// Wide rows (few rows, many columns): each row is split into `splits` column slices (chosen on the host from the
// shape only, `c/numleanopencl_ring.c`), so that enough work-groups run. Stage 1 (`gemv_split_partial`): work-group
// `g = row·splits + s` sums the columns `j` of slice `s` (`[s·chunk, min((s+1)·chunk, ctotal))`, `chunk =
// ⌈ctotal / splits⌉`) as `gemv_long` does over a whole row (virtual lane `v` takes `j = start + v, start + v + L, …`
// from `0`, then the halving tree), into `partials[g]`. Stage 2 (`gemv_split_final`): one work item per row adds
// the row's partials from `0` in slice order and writes `y(i) = alpha * acc + beta * y(i)`. The order is a function
// of the shape only (no dependence on the device or the local size). Both kernels take `gemv_long`'s arguments
// followed by `splits` and `partials`.
__kernel void gemv_split_partial(__global const T* A, ulong aoff, __global T* y, ulong yoff, ulong rtotal, uint rrank,
                                 ulong4 rext, ulong4 arstr, ulong4 ystr, __global const T* x, ulong xoff, ulong ctotal,
                                 uint crank, ulong4 cext, ulong4 acstr, ulong4 xstr, T alpha_val,
                                 __global const T* alpha_buf, int alpha_on_device, T beta_val,
                                 __global const T* beta_buf, int beta_on_device, ulong splits,
                                 __global T* partials) {
    __local T buf[LANES];
    uint lid = (uint)get_local_id(0);
    uint lsz = (uint)get_local_size(0);
    ulong g = (ulong)get_group_id(0);
    ulong row = g / splits, s = g - row * splits;
    ulong chunk = (ctotal + splits - 1) / splits;
    ulong start = s * chunk;
    ulong end = start + chunk < ctotal ? start + chunk : ctotal;
    ulong ai = aoff, yi = yoff;
    layout_offsets(row, rrank, rext, arstr, ystr, &ai, &yi);
    for (uint v = lid; v < LANES; v += lsz) {
        T acc = s_zero();
        if (crank <= 1) {
            ulong acs = acstr.s0, xs = xstr.s0;
            for (ulong j = start + v; j < end; j += LANES) acc = s_muladd(acc, LOAD_A(A[ai + j * acs]), x[xoff + j * xs]);
        } else {
            for (ulong j = start + v; j < end; j += LANES)
                acc = gemv_acc(acc, A, ai, x, xoff, j, crank, cext, acstr, xstr);
        }
        buf[v] = acc;
    }
    for (uint h = LANES >> 1; h >= 1; h >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint v = lid; v < h; v += lsz) {
            T lo = buf[v];
            T hi = buf[v + h];
            buf[v] = s_add(lo, hi);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) partials[g] = buf[0];
}

__kernel void gemv_split_final(__global const T* A, ulong aoff, __global T* y, ulong yoff, ulong rtotal, uint rrank,
                               ulong4 rext, ulong4 arstr, ulong4 ystr, __global const T* x, ulong xoff, ulong ctotal,
                               uint crank, ulong4 cext, ulong4 acstr, ulong4 xstr, T alpha_val,
                               __global const T* alpha_buf, int alpha_on_device, T beta_val,
                               __global const T* beta_buf, int beta_on_device, ulong splits,
                               __global const T* partials) {
    ulong row = (ulong)get_global_id(0);
    if (row >= rtotal) return;
    ulong ai = aoff, yi = yoff;
    layout_offsets(row, rrank, rext, arstr, ystr, &ai, &yi);
    T acc = s_zero();
    for (ulong s = 0; s < splits; s++) acc = s_add(acc, partials[row * splits + s]);
    T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
    T beta = scalar_arg(beta_val, beta_buf, beta_on_device);
    STORE_Y(yi, acc);
}

// Column-major `A` (`c/numleanopencl_ring.c` chooses it when the rows are a single axis whose stride in `A` is smaller
// than the column stride, e.g. `vecMatMul`, the GEMV of a transposed matrix): one work item per (row, column slice),
// adjacent work items on adjacent rows, so that the loads of a warp are adjacent in memory at every column. Work item
// `g` is row `g % rtotal` of slice `g / rtotal`; it folds the columns of its slice in increasing order from `0`
// (`acc = acc + A[row, j] * x[j]`). `gemv_cm` (one slice, the whole row: NumLean's sequential order, as `gemv_short`)
// writes `y`; `gemv_cm_partial` writes `partials[row * splits + s]`, which `gemv_split_final` adds in slice order (an
// order other than the spec's tree for long rows: an admissible value). The rows are rank 1 here.
static T gemv_cm_fold(__global const T* A, ulong ai, __global const T* x, ulong xoff, ulong start, ulong end,
                      ulong acs, ulong xs) {
    T acc = s_zero();
    for (ulong j = start; j < end; j++) acc = s_muladd(acc, LOAD_A(A[ai + j * acs]), x[xoff + j * xs]);
    return acc;
}

__kernel void gemv_cm(__global const T* A, ulong aoff, __global T* y, ulong yoff, ulong rtotal, uint rrank,
                      ulong4 rext, ulong4 arstr, ulong4 ystr, __global const T* x, ulong xoff, ulong ctotal,
                      uint crank, ulong4 cext, ulong4 acstr, ulong4 xstr, T alpha_val, __global const T* alpha_buf,
                      int alpha_on_device, T beta_val, __global const T* beta_buf, int beta_on_device, ulong splits,
                      __global T* partials) {
    ulong row = (ulong)get_global_id(0);
    if (row >= rtotal) return;
    ulong ai = aoff + row * arstr.s0, yi = yoff + row * ystr.s0;
    T acc = gemv_cm_fold(A, ai, x, xoff, 0, ctotal, acstr.s0, xstr.s0);
    T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
    T beta = scalar_arg(beta_val, beta_buf, beta_on_device);
    STORE_Y(yi, acc);
}

__kernel void gemv_cm_partial(__global const T* A, ulong aoff, __global T* y, ulong yoff, ulong rtotal, uint rrank,
                              ulong4 rext, ulong4 arstr, ulong4 ystr, __global const T* x, ulong xoff, ulong ctotal,
                              uint crank, ulong4 cext, ulong4 acstr, ulong4 xstr, T alpha_val,
                              __global const T* alpha_buf, int alpha_on_device, T beta_val,
                              __global const T* beta_buf, int beta_on_device, ulong splits, __global T* partials) {
    ulong g = (ulong)get_global_id(0);
    if (g >= rtotal * splits) return;
    ulong s = g / rtotal, row = g - s * rtotal;
    ulong chunk = (ctotal + splits - 1) / splits;
    ulong start = s * chunk;
    ulong end = start + chunk < ctotal ? start + chunk : ctotal;
    partials[row * splits + s] = gemv_cm_fold(A, aoff + row * arstr.s0, x, xoff, start, end, acstr.s0, xstr.s0);
}
