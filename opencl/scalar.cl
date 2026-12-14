/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Scalar kernels: one work item computes one device scalar from one or two scalar operands.
//
// Build options (all required): -D T=<scalar type>, -D R=<its real type>, and -D IS_COMPLEX=<0|1>.
// The real programs are `-DT=float -DR=float -DIS_COMPLEX=0` and `-DT=double -DR=double -DIS_COMPLEX=0`;
// the complex ones `-DT=float2 -DR=float -DIS_COMPLEX=1` and `-DT=double2 -DR=double -DIS_COMPLEX=1`,
// where `.x` is the real and `.y` the imaginary part (the `ByteRepr Complex32`/`Complex64` layout). The
// double programs also define NUMLEAN_FP64 (the program cache enables `cl_khr_fp64`). The few constants
// that differ between the precisions are the macros below (`PI_R`, `TAN_CUTOFF`).
//
// Every operand is the triple of design rule 2: `on_device ? buf[0] : val` (the branch is uniform;
// a host operand is a kernel argument by value, a pending one is read from its buffer). All
// operands are read before `out[0]` is written and there is no `restrict`, because `out` may
// alias an operand: the C side passes the `cl_mem` of an exclusive pending operand as `out` and as
// that operand's buffer (in-place reuse, design rule 4). The same holds for the cross-type kernels of
// the complex program, where `out` is only aliased with an operand of its own type. One work item,
// so the result depends on nothing but the operands. No atomics.
#pragma OPENCL FP_CONTRACT OFF

#ifndef T
#error "scalar.cl: define T (the scalar type)"
#endif
#ifndef R
#error "scalar.cl: define R (the real type of the scalar)"
#endif
#ifndef IS_COMPLEX
#error "scalar.cl: define IS_COMPLEX (0 or 1)"
#endif

#ifdef NUMLEAN_FP64
// `π` correctly rounded to binary64 (NumLean's `RCOps.carg` on `Float64`: bits 0x400921FB54442D18).
#define PI_R 3.141592653589793
// `Complex64.tan`/`tanh` switch to the asymptotic branch at `|y| > 20` (`Complex32`: 10).
#define TAN_CUTOFF 20
#else
// `π` correctly rounded to binary32 (bits 0x40490FDB).
#define PI_R 3.1415927f
#define TAN_CUTOFF 10
#endif
#if IS_COMPLEX

// The op codes of the complex program. They must equal the Lean constants
// `NumLean.CLComplex32.Op.*` and `NumLean.CLComplex64.Op.*` (NumLeanOpenCL/Data/Scalar/Complex32.lean,
// Complex64.lean; the elementary functions in Complex32Functions.lean, Complex64Functions.lean). Same-type ops (`scalar_unop`, `scalar_binop`), complex to real
// (`scalar_c2r`).
#define SCALAR_OP_ADD 0
#define SCALAR_OP_SUB 1
#define SCALAR_OP_MUL 2
#define SCALAR_OP_DIV 3
#define SCALAR_OP_NEG 4
#define SCALAR_OP_INV 5
#define SCALAR_OP_STAR 6
#define SCALAR_OP_EXP 7
#define SCALAR_OP_LOG 8
#define SCALAR_OP_SQRT 9
#define SCALAR_OP_SIN 10
#define SCALAR_OP_COS 11
#define SCALAR_OP_TAN 12
#define SCALAR_OP_SINH 13
#define SCALAR_OP_COSH 14
#define SCALAR_OP_TANH 15
#define SCALAR_OP_POW 16
#define SCALAR_OP_RE 0
#define SCALAR_OP_IM 1
#define SCALAR_OP_ABS 2
#define SCALAR_OP_ARG 3

// NumLean's `Complex32` operations, one float operation at a time and in the same order.
// `(a, b) * (c, d) = (a * c - b * d, a * d + b * c)`.
static T c_mul(T p, T q) {
    R re = p.x * q.x - p.y * q.y;
    R im = p.x * q.y + p.y * q.x;
    return (T)(re, im);
}

// `(a, b)⁻¹ = (a / d, -b / d)` with `d = a * a + b * b`.
static T c_inv(T p) {
    R d = p.x * p.x + p.y * p.y;
    R re = p.x / d;
    R im = (-p.y) / d;
    return (T)(re, im);
}

// The elementary functions of NumLean's `Complex32` (`NumLean/Data/Scalars/Complex32/Algebra.lean`),
// branch by branch and operation by operation: the Lean terms associate to the left
// (`4 * sx * cx * e` is `((4 * sx) * cx) * e`), `Float32.f` is the OpenCL built-in `f`
// (`docs/design/device-scalars.md`: device float semantics = host float semantics), `Float32.inf` is `INFINITY`,
// `Float32.abs` is `fabs`, `x == 0` and `<` are the IEEE comparisons, `isInf`/`isNaN` are
// `isinf`/`isnan`, and the literals are exact floats.

// `Complex32.signBit x`: `x.toBits >>> 31 == 1` (`Complex64`: `>>> 63`), the IEEE sign bit.
static int c_sign_bit(R x) {
#ifdef NUMLEAN_FP64
    return (as_ulong(x) >> 63) == 1ul;
#else
    return (as_uint(x) >> 31) == 1u;
#endif
}

// `Complex32.copySign t s`: `if signBit s then -t.abs else t.abs` (not the built-in `copysign`).
static R c_copy_sign(R t, R s) {
    return c_sign_bit(s) ? -fabs(t) : fabs(t);
}

// `Complex32.abs`: the scaled hypot.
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

// `Complex32.arg`: `Float32.atan2 z.im z.re`.
static R c_arg(T z) {
    return atan2(z.y, z.x);
}

// `Complex32.log`: `⟨Float32.log z.abs, z.arg⟩`.
static T c_log(T z) {
    return (T)(log(c_abs(z)), c_arg(z));
}

// `Complex32.exp`: `r := Float32.exp z.re; ⟨r * Float32.cos z.im, r * Float32.sin z.im⟩`.
static T c_exp(T z) {
    R r = exp(z.x);
    return (T)(r * cos(z.y), r * sin(z.y));
}

// `Complex32.sin`: `⟨sin re * cosh im, cos re * sinh im⟩`.
static T c_sin(T z) {
    return (T)(sin(z.x) * cosh(z.y), cos(z.x) * sinh(z.y));
}

// `Complex32.cos`: `⟨cos re * cosh im, -(sin re * sinh im)⟩`.
static T c_cos(T z) {
    return (T)(cos(z.x) * cosh(z.y), -(sin(z.x) * sinh(z.y)));
}

// `Complex32.sqrt` (Kahan).
static T c_sqrt(T z) {
    R x = z.x;
    R y = z.y;
    if (isinf(y)) return (T)(INFINITY, y);
    if (x == (R)0 && y == (R)0) return (T)((R)0, y);
    R t = sqrt(fabs(x) * (R)0.5f + c_abs(z) * (R)0.5f);
    if (c_sign_bit(x)) return (T)(fabs(y) / ((R)2 * t), c_copy_sign(t, y));
    return (T)(t, y / ((R)2 * t));
}

// `Complex32.sinh`: `⟨sinh re * cos im, cosh re * sin im⟩`.
static T c_sinh(T z) {
    return (T)(sinh(z.x) * cos(z.y), cosh(z.x) * sin(z.y));
}

// `Complex32.cosh`: `⟨cosh re * cos im, sinh re * sin im⟩`.
static T c_cosh(T z) {
    return (T)(cosh(z.x) * cos(z.y), sinh(z.x) * sin(z.y));
}

// `Complex32.tan`: the `|y| > 10` branch, else `(sx cx + i sy cy) / (cx cx + sy sy)`.
static T c_tan(T z) {
    R x = z.x;
    R y = z.y;
    R sx = sin(x);
    R cx = cos(x);
    if (fabs(y) > (R)TAN_CUTOFF) return (T)((R)4 * sx * cx * exp((R)(-2) * fabs(y)), c_copy_sign((R)1, y));
    R sy = sinh(y);
    R cy = cosh(y);
    R d = cx * cx + sy * sy;
    return (T)(sx * cx / d, sy * cy / d);
}

// `Complex32.tanh`: the `|x| > 10` branch, else `(sx cx + i sy cy) / (sx sx + cy cy)`.
static T c_tanh(T z) {
    R x = z.x;
    R y = z.y;
    R sy = sin(y);
    R cy = cos(y);
    if (fabs(x) > (R)TAN_CUTOFF) return (T)(c_copy_sign((R)1, x), (R)4 * sy * cy * exp((R)(-2) * fabs(x)));
    R sx = sinh(x);
    R cx = cosh(x);
    R d = sx * sx + cy * cy;
    return (T)(sx * cx / d, sy * cy / d);
}

// `Complex32.pow z w`: `0 ^ w = if w = 0 then 1 else 0` (`-0` counts as `0`), otherwise
// `exp ⟨w.re * l.re - w.im * l.im, w.re * l.im + w.im * l.re⟩` with `l = log z`.
static T c_pow(T z, T w) {
    if (z.x == (R)0 && z.y == (R)0) {
        if (w.x == (R)0 && w.y == (R)0) return (T)((R)1, (R)0);
        return (T)((R)0, (R)0);
    }
    T l = c_log(z);
    return c_exp((T)(w.x * l.x - w.y * l.y, w.x * l.y + w.y * l.x));
}

__kernel void scalar_unop(int op, __global T* out,
                          T a_val, __global const T* a_buf, int a_on_device) {
    T a = a_on_device ? a_buf[0] : a_val;
    T r;
    switch (op) {
    case SCALAR_OP_NEG: r = (T)(-a.x, -a.y); break;
    case SCALAR_OP_INV: r = c_inv(a); break;
    case SCALAR_OP_STAR: r = (T)(a.x, -a.y); break;
    case SCALAR_OP_EXP: r = c_exp(a); break;
    case SCALAR_OP_LOG: r = c_log(a); break;
    case SCALAR_OP_SQRT: r = c_sqrt(a); break;
    case SCALAR_OP_SIN: r = c_sin(a); break;
    case SCALAR_OP_COS: r = c_cos(a); break;
    case SCALAR_OP_TAN: r = c_tan(a); break;
    case SCALAR_OP_SINH: r = c_sinh(a); break;
    case SCALAR_OP_COSH: r = c_cosh(a); break;
    case SCALAR_OP_TANH: r = c_tanh(a); break;
    default: r = (T)((R)(NAN), (R)(NAN)); break;
    }
    out[0] = r;
}

__kernel void scalar_binop(int op, __global T* out,
                           T a_val, __global const T* a_buf, int a_on_device,
                           T b_val, __global const T* b_buf, int b_on_device) {
    T a = a_on_device ? a_buf[0] : a_val;
    T b = b_on_device ? b_buf[0] : b_val;
    T r;
    switch (op) {
    case SCALAR_OP_ADD: r = (T)(a.x + b.x, a.y + b.y); break;
    case SCALAR_OP_SUB: r = (T)(a.x - b.x, a.y - b.y); break;
    case SCALAR_OP_MUL: r = c_mul(a, b); break;
    // `z / w = z * w⁻¹`: the inverse, then the product
    case SCALAR_OP_DIV: r = c_mul(a, c_inv(b)); break;
    case SCALAR_OP_POW: r = c_pow(a, b); break;
    default: r = (T)((R)(NAN), (R)(NAN)); break;
    }
    out[0] = r;
}

// Complex to real: `re`, `im`, `abs`, `arg`.
__kernel void scalar_c2r(int op, __global R* out,
                         T a_val, __global const T* a_buf, int a_on_device) {
    T a = a_on_device ? a_buf[0] : a_val;
    R r;
    switch (op) {
    case SCALAR_OP_RE: r = a.x; break;
    case SCALAR_OP_IM: r = a.y; break;
    case SCALAR_OP_ABS: r = c_abs(a); break;
    case SCALAR_OP_ARG: r = c_arg(a); break;
    default: r = (R)(NAN); break;
    }
    out[0] = r;
}

// Real × real to complex: `make a b = (a, b)`.
__kernel void scalar_rr2c(int op, __global T* out,
                          R a_val, __global const R* a_buf, int a_on_device,
                          R b_val, __global const R* b_buf, int b_on_device) {
    R a = a_on_device ? a_buf[0] : a_val;
    R b = b_on_device ? b_buf[0] : b_val;
    out[0] = (T)(a, b);
}

// Real to complex: `algebraMap r = (r, 0)`.
__kernel void scalar_r2c(int op, __global T* out,
                         R a_val, __global const R* a_buf, int a_on_device) {
    R a = a_on_device ? a_buf[0] : a_val;
    out[0] = (T)(a, (R)0);
}

// Real × complex to complex: `r • z = (r * re z, r * im z)`.
__kernel void scalar_rc2c(int op, __global T* out,
                          R a_val, __global const R* a_buf, int a_on_device,
                          T b_val, __global const T* b_buf, int b_on_device) {
    R a = a_on_device ? a_buf[0] : a_val;
    T b = b_on_device ? b_buf[0] : b_val;
    out[0] = (T)(a * b.x, a * b.y);
}

// `z ^ n` with the cases of NumLean's `Complex32.powNat`: `1`, `z`, `z * z`, `z * z * z` for `n <= 3` (no product with
// `1`, which would change signed zeros and non-finite components), and above `npowBinRec n z`, LSB first: `acc = 1;
// x = z; per bit: if set, acc = acc * x; x = x * x`. With `neg != 0` (`zpow` of `negSucc`) the result is the inverse
// of that power.
__kernel void scalar_cpow(int op, __global T* out,
                          T a_val, __global const T* a_buf, int a_on_device,
                          ulong n, int neg) {
    T z = a_on_device ? a_buf[0] : a_val;
    T acc = (T)((R)1, (R)0);
    if (n == 1) {
        acc = z;
    } else if (n == 2) {
        acc = c_mul(z, z);
    } else if (n == 3) {
        acc = c_mul(c_mul(z, z), z);
    } else {
        for (ulong k = n; k != 0; k >>= 1) {
            if (k & 1) acc = c_mul(acc, z);
            z = c_mul(z, z);
        }
    }
    out[0] = neg ? c_inv(acc) : acc;
}

#else

// The op codes (the elementary functions are the OpenCL built-ins of the same name; `max`/`min`
// propagate NaN as NumLean's `ROps.max`/`ROps.min`, `carg` is `RCOps.carg` of a real, `inv` is
// `1 / a`). They must equal the Lean constants `NumLean.CLFloat32.Op.*` and `NumLean.CLFloat64.Op.*`
// (NumLeanOpenCL/Data/Scalar/Float32.lean, Float64.lean).
#define SCALAR_OP_ADD 0
#define SCALAR_OP_SUB 1
#define SCALAR_OP_MUL 2
#define SCALAR_OP_DIV 3
#define SCALAR_OP_NEG 4
#define SCALAR_OP_ABS 5
#define SCALAR_OP_SQRT 6
#define SCALAR_OP_EXP 7
#define SCALAR_OP_LOG 8
#define SCALAR_OP_SIN 9
#define SCALAR_OP_COS 10
#define SCALAR_OP_TAN 11
#define SCALAR_OP_SINH 12
#define SCALAR_OP_COSH 13
#define SCALAR_OP_TANH 14
#define SCALAR_OP_ASIN 15
#define SCALAR_OP_ACOS 16
#define SCALAR_OP_ATAN 17
#define SCALAR_OP_ASINH 18
#define SCALAR_OP_ACOSH 19
#define SCALAR_OP_ATANH 20
#define SCALAR_OP_EXP2 21
#define SCALAR_OP_LOG2 22
#define SCALAR_OP_LOG10 23
#define SCALAR_OP_CBRT 24
#define SCALAR_OP_FLOOR 25
#define SCALAR_OP_CEIL 26
#define SCALAR_OP_ROUND 27
#define SCALAR_OP_INV 28
#define SCALAR_OP_CARG 29
#define SCALAR_OP_POW 30
#define SCALAR_OP_ATAN2 31
#define SCALAR_OP_MAX 32
#define SCALAR_OP_MIN 33

__kernel void scalar_unop(int op, __global T* out,
                          T a_val, __global const T* a_buf, int a_on_device) {
    T a = a_on_device ? a_buf[0] : a_val;
    T r;
    switch (op) {
    case SCALAR_OP_NEG: r = -a; break;
    case SCALAR_OP_ABS: r = fabs(a); break;
    case SCALAR_OP_SQRT: r = sqrt(a); break;
    case SCALAR_OP_EXP: r = exp(a); break;
    case SCALAR_OP_LOG: r = log(a); break;
    case SCALAR_OP_SIN: r = sin(a); break;
    case SCALAR_OP_COS: r = cos(a); break;
    case SCALAR_OP_TAN: r = tan(a); break;
    case SCALAR_OP_SINH: r = sinh(a); break;
    case SCALAR_OP_COSH: r = cosh(a); break;
    case SCALAR_OP_TANH: r = tanh(a); break;
    case SCALAR_OP_ASIN: r = asin(a); break;
    case SCALAR_OP_ACOS: r = acos(a); break;
    case SCALAR_OP_ATAN: r = atan(a); break;
    case SCALAR_OP_ASINH: r = asinh(a); break;
    case SCALAR_OP_ACOSH: r = acosh(a); break;
    case SCALAR_OP_ATANH: r = atanh(a); break;
    case SCALAR_OP_EXP2: r = exp2(a); break;
    case SCALAR_OP_LOG2: r = log2(a); break;
    case SCALAR_OP_LOG10: r = log10(a); break;
    case SCALAR_OP_CBRT: r = cbrt(a); break;
    case SCALAR_OP_FLOOR: r = floor(a); break;
    case SCALAR_OP_CEIL: r = ceil(a); break;
    case SCALAR_OP_ROUND: r = round(a); break;
    case SCALAR_OP_INV: r = ((T)1 / a); break;
    case SCALAR_OP_CARG: r = (a < (T)0 ? (T)PI_R : (isnan(a) ? a : (T)0)); break;
    default: r = (T)(NAN); break;
    }
    out[0] = r;
}

__kernel void scalar_binop(int op, __global T* out,
                           T a_val, __global const T* a_buf, int a_on_device,
                           T b_val, __global const T* b_buf, int b_on_device) {
    T a = a_on_device ? a_buf[0] : a_val;
    T b = b_on_device ? b_buf[0] : b_val;
    T r;
    switch (op) {
    case SCALAR_OP_ADD: r = a + b; break;
    case SCALAR_OP_SUB: r = a - b; break;
    case SCALAR_OP_MUL: r = a * b; break;
    case SCALAR_OP_DIV: r = a / b; break;
    case SCALAR_OP_POW: r = pow(a, b); break;
    case SCALAR_OP_ATAN2: r = atan2(a, b); break;
    case SCALAR_OP_MAX: r = (isnan(b) ? b : (a < b ? b : a)); break;
    case SCALAR_OP_MIN: r = (isnan(b) ? b : (b < a ? b : a)); break;
    default: r = (T)(NAN); break;
    }
    out[0] = r;
}

#endif  // IS_COMPLEX
