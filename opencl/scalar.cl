// Scalar kernels: one work item computes one device scalar from one or two scalar operands.
//
// Build options (all required): -D T=<scalar type> (float), -D R=<its real type> (float), and
// -D IS_COMPLEX=<0|1>. The real program is `-DT=float -DR=float -DIS_COMPLEX=0`; the complex one
// `-DT=float2 -DR=float -DIS_COMPLEX=1`, where `.x` is the real and `.y` the imaginary part (the
// `ByteRepr Complex32` layout).
//
// Every operand is the triple of plan rule 2: `on_device ? buf[0] : val` (the branch is uniform;
// a host operand is a kernel argument by value, a pending one is read from its buffer). All
// operands are read before `out[0]` is written and there is no `restrict`, because `out` may
// alias an operand: the C side passes the `cl_mem` of an exclusive pending operand as `out` and as
// that operand's buffer (in-place reuse, plan rule 4). The same holds for the cross-type kernels of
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
#if IS_COMPLEX

// The op codes of the complex program. They must equal the Lean constants
// `NumLean.CLComplex32.Op.*` (NumLeanOpenCL/Data/Scalar/Complex32.lean). Same-type ops
// (`scalar_unop`, `scalar_binop`), complex to real (`scalar_c2r`).
#define SCALAR_OP_ADD 0
#define SCALAR_OP_SUB 1
#define SCALAR_OP_MUL 2
#define SCALAR_OP_DIV 3
#define SCALAR_OP_NEG 4
#define SCALAR_OP_INV 5
#define SCALAR_OP_STAR 6
#define SCALAR_OP_RE 0
#define SCALAR_OP_IM 1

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

__kernel void scalar_unop(int op, __global T* out,
                          T a_val, __global const T* a_buf, int a_on_device) {
    T a = a_on_device ? a_buf[0] : a_val;
    T r;
    switch (op) {
    case SCALAR_OP_NEG: r = (T)(-a.x, -a.y); break;
    case SCALAR_OP_INV: r = c_inv(a); break;
    case SCALAR_OP_STAR: r = (T)(a.x, -a.y); break;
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
    default: r = (T)((R)(NAN), (R)(NAN)); break;
    }
    out[0] = r;
}

// Complex to real: `re`, `im`.
__kernel void scalar_c2r(int op, __global R* out,
                         T a_val, __global const T* a_buf, int a_on_device) {
    T a = a_on_device ? a_buf[0] : a_val;
    R r;
    switch (op) {
    case SCALAR_OP_RE: r = a.x; break;
    case SCALAR_OP_IM: r = a.y; break;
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

// `npowRec z n`: `acc = 1; n times: acc = acc * z`. With `neg != 0` (`zpow` of `negSucc`) the
// result is the inverse of `npowRec z n`.
__kernel void scalar_cpow(int op, __global T* out,
                          T a_val, __global const T* a_buf, int a_on_device,
                          ulong n, int neg) {
    T z = a_on_device ? a_buf[0] : a_val;
    T acc = (T)((R)1, (R)0);
    for (ulong i = 0; i < n; i++) acc = c_mul(acc, z);
    out[0] = neg ? c_inv(acc) : acc;
}

#else

// The op codes (the elementary functions are the OpenCL built-ins of the same name; `max`/`min`
// propagate NaN as NumLean's `ROps.max`/`ROps.min`, `carg` is `RCOps.carg` of a real, `inv` is
// `1 / a`). They must equal the Lean constants `NumLean.CLFloat32.Op.*`
// (NumLeanOpenCL/Data/Scalar/Float32.lean).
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
    case SCALAR_OP_CARG: r = (a < (T)0 ? (T)3.1415927f : (isnan(a) ? a : (T)0)); break;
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
