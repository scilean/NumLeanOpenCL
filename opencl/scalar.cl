// Scalar kernels: one work item computes one device scalar from one or two scalar operands.
//
// Build options (all required): -D T=<scalar type> (float), -D R=<its real type> (float), and
// -D IS_COMPLEX=<0|1>. Only real scalars are implemented so far.
//
// Every operand is the triple of plan rule 2: `on_device ? buf[0] : val` (the branch is uniform;
// a host operand is a kernel argument by value, a pending one is read from its buffer). All
// operands are read before `out[0]` is written and there is no `restrict`, because `out` may
// alias an operand: the C side passes the `cl_mem` of an exclusive pending operand as `out` and as
// that operand's buffer (in-place reuse, plan rule 4). One work item, so the result depends on nothing but the
// operands. No atomics.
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
#error "scalar.cl: complex scalars are not implemented yet"
#endif

// The op codes. They must equal the Lean constants `NumLean.CLFloat32.Op.*`
// (NumLeanOpenCL/Data/Scalar/Float32.lean).
#define SCALAR_OP_ADD 0
#define SCALAR_OP_SUB 1
#define SCALAR_OP_MUL 2
#define SCALAR_OP_DIV 3
#define SCALAR_OP_NEG 4

__kernel void scalar_unop(int op, __global T* out,
                          T a_val, __global const T* a_buf, int a_on_device) {
    T a = a_on_device ? a_buf[0] : a_val;
    T r;
    switch (op) {
    case SCALAR_OP_NEG: r = -a; break;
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
    default: r = (T)(NAN); break;
    }
    out[0] = r;
}
