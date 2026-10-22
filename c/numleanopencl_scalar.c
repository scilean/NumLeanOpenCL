// Device scalars (plan note, "Settled in Phase 2"): `CLFloat32` and `CLComplex32` at run time, and
// the externs of `NumLeanOpenCL/Data/Scalar/Basic.lean`.
//
// A device scalar is a `lean_object*`: a host `ByteArray` of the value's `ByteRepr` bytes (the
// host state), or the one-element buffer external object of `numleanopencl_buffer.c` (a pending
// kernel result or `ofElem`). The helpers `numleanopencl_scalar_*` are byte-generic in the element
// size; the externs below only convert between the Lean types and bytes.
#include "numleanopencl.h"

#include <stdlib.h>
#include <string.h>

lean_obj_res numleanopencl_scalar_host(const void* bytes, size_t eb) {
    lean_object* r = lean_alloc_sarray(1, eb, eb);
    memcpy(lean_sarray_cptr(r), bytes, eb);
    return r;
}

uint8_t numleanopencl_scalar_is_host(b_lean_obj_arg x) {
    return lean_is_sarray(x);
}

void numleanopencl_scalar_read(b_lean_obj_arg x, size_t eb, void* out) {
    numleanopencl_view v;
    numleanopencl_view_of(lean_box(eb), x, &v);
    if (v.is_host) {
        if (lean_sarray_size(x) != eb) lean_internal_panic("NumLeanOpenCL: a host scalar has the wrong byte size");
        memcpy(out, v.host, eb);
        return;
    }
    if (v.count != 1) lean_internal_panic("NumLeanOpenCL: a device scalar buffer does not have exactly one element");
    // A buffer object with one element exists only after a successful init.
    cl_int err = clEnqueueReadBuffer(numleanopencl_queue(), v.mem, CL_TRUE, 0, eb, out, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        memset(out, 0, eb);
        lean_dec(numleanopencl_panic_cl(lean_box(0), "clEnqueueReadBuffer", err));
        return;
    }
    numleanopencl_count_host_sync();
    numleanopencl_count_bytes_down(eb);
    numleanopencl_count_scalar_transfer();
}

static lean_obj_res zero_scalar(size_t eb) {
    lean_object* r = lean_alloc_sarray(1, eb, eb);
    memset(lean_sarray_cptr(r), 0, eb);
    return r;
}

lean_obj_res numleanopencl_scalar_of_elem(b_lean_obj_arg xs, b_lean_obj_arg i, size_t eb) {
    numleanopencl_view v;
    numleanopencl_view_of(lean_box(eb), xs, &v);
    if (!lean_is_scalar(i) || lean_unbox(i) >= v.count) lean_internal_panic("NumLeanOpenCL: ofElem: index out of range");
    size_t idx = lean_unbox(i);
    if (v.is_host) return numleanopencl_scalar_host(v.host + idx * eb, eb);
    cl_int e;
    cl_mem mem = numleanopencl_alloc(eb, CL_MEM_READ_WRITE, NULL, &e);
    if (!mem) return numleanopencl_panic_cl(zero_scalar(eb), "clCreateBuffer", e);
    e = clEnqueueCopyBuffer(numleanopencl_queue(), v.mem, mem, idx * eb, 0, eb, 0, NULL, NULL);
    if (e != CL_SUCCESS) {
        clReleaseMemObject(mem);
        return numleanopencl_panic_cl(zero_scalar(eb), "clEnqueueCopyBuffer", e);
    }
    return numleanopencl_buffer_box(mem, eb, 1, eb);
}

// ---------------------------------------------------------------------------------------------
// Scalar kernels: `opencl/scalar.cl`
// ---------------------------------------------------------------------------------------------

void numleanopencl_scalar_set_args(b_lean_obj_arg x, size_t eb, numleanopencl_scalar_arg* st,
                                   numleanopencl_arg out[3]) {
    static const uint8_t zeros[16] = {0};
    if (eb > sizeof zeros) lean_internal_panic("NumLeanOpenCL: a scalar is larger than 16 bytes");
    numleanopencl_view v;
    numleanopencl_view_of(lean_box(eb), x, &v);
    if (v.is_host) {
        if (lean_sarray_size(x) != eb) lean_internal_panic("NumLeanOpenCL: a host scalar has the wrong byte size");
        out[0].size = eb;
        out[0].value = v.host;
        st->mem = NULL;
        st->on_device = 0;
    } else {
        if (v.count != 1) lean_internal_panic("NumLeanOpenCL: a device scalar buffer does not have exactly one element");
        out[0].size = eb;
        out[0].value = zeros;
        st->mem = v.mem;
        st->on_device = 1;
    }
    out[1].size = sizeof st->mem;
    out[1].value = &st->mem;
    out[2].size = sizeof st->on_device;
    out[2].value = &st->on_device;
}

// The op on the borrowed operands (`b == NULL` for a unary op). Returns the pending result.
static lean_obj_res scalar_op_core(size_t eb, const char* options, int op, b_lean_obj_arg a,
                                   b_lean_obj_arg b) {
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(zero_scalar(eb));
    char err[4096];
    numleanopencl_kernel* k =
        numleanopencl_get_kernel("scalar", options, b ? "scalar_binop" : "scalar_unop", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(zero_scalar(eb), err);
    cl_int e;
    cl_mem mem = numleanopencl_alloc(eb, CL_MEM_READ_WRITE, NULL, &e);
    if (!mem) return numleanopencl_panic_cl(zero_scalar(eb), "clCreateBuffer", e);
    cl_int cop = op;
    numleanopencl_scalar_arg sa, sb;
    numleanopencl_arg args[8];
    args[0].size = sizeof cop;
    args[0].value = &cop;
    args[1].size = sizeof mem;
    args[1].value = &mem;
    numleanopencl_scalar_set_args(a, eb, &sa, args + 2);
    if (b) numleanopencl_scalar_set_args(b, eb, &sb, args + 5);
    size_t global = 1;
    e = numleanopencl_launch(k, b ? 8 : 5, args, 1, &global, NULL);
    if (e != CL_SUCCESS) {
        clReleaseMemObject(mem);
        return numleanopencl_panic_cl(zero_scalar(eb), "scalar kernel", e);
    }
    return numleanopencl_buffer_box(mem, eb, 1, eb);
}

lean_obj_res numleanopencl_scalar_unop(size_t eb, const char* options, int op, lean_obj_arg a) {
    lean_object* r = scalar_op_core(eb, options, op, a, NULL);
    lean_dec(a);
    return r;
}

lean_obj_res numleanopencl_scalar_binop(size_t eb, const char* options, int op, lean_obj_arg a,
                                        lean_obj_arg b) {
    lean_object* r = scalar_op_core(eb, options, op, a, b);
    lean_dec(a);
    lean_dec(b);
    return r;
}

// ---------------------------------------------------------------------------------------------
// `CLFloat32`: 4 bytes, the bytes of the `float`.
// ---------------------------------------------------------------------------------------------

// `CLFloat32.toDevice (x : Float32) : CLFloat32`: a host scalar.
LEAN_EXPORT lean_obj_res numleanopencl_float32_to_device(float x) {
    return numleanopencl_scalar_host(&x, sizeof x);
}

// `CLFloat32.toHost (x : @& CLFloat32) : Float32`.
LEAN_EXPORT float numleanopencl_float32_to_host(b_lean_obj_arg x) {
    float r;
    numleanopencl_scalar_read(x, sizeof r, &r);
    return r;
}

// `CLFloat32.ofElem (xs : @& CLBuffer Float32) (i : @& Nat) h : CLFloat32`.
LEAN_EXPORT lean_obj_res numleanopencl_float32_of_elem(b_lean_obj_arg xs, b_lean_obj_arg i) {
    return numleanopencl_scalar_of_elem(xs, i, sizeof(float));
}

// ---------------------------------------------------------------------------------------------
// `CLComplex32`: 8 bytes, `re` then `im` as `ByteRepr Complex32`. A `Complex32` is a constructor
// object with no object fields and 8 scalar bytes (`re` at offset 0, `im` at offset 4).
// ---------------------------------------------------------------------------------------------

// `CLComplex32.toDevice (z : @& Complex32) : CLComplex32`: a host scalar.
LEAN_EXPORT lean_obj_res numleanopencl_complex32_to_device(b_lean_obj_arg z) {
    float p[2] = {lean_ctor_get_float32(z, 0), lean_ctor_get_float32(z, 4)};
    return numleanopencl_scalar_host(p, sizeof p);
}

// `CLComplex32.toHost (x : @& CLComplex32) : Complex32`.
LEAN_EXPORT lean_obj_res numleanopencl_complex32_to_host(b_lean_obj_arg x) {
    float p[2];
    numleanopencl_scalar_read(x, sizeof p, p);
    lean_object* z = lean_alloc_ctor(0, 0, 8);
    lean_ctor_set_float32(z, 0, p[0]);
    lean_ctor_set_float32(z, 4, p[1]);
    return z;
}

// `CLComplex32.ofElem (xs : @& CLBuffer Complex32) (i : @& Nat) h : CLComplex32`.
LEAN_EXPORT lean_obj_res numleanopencl_complex32_of_elem(b_lean_obj_arg xs, b_lean_obj_arg i) {
    return numleanopencl_scalar_of_elem(xs, i, 2 * sizeof(float));
}

// ---------------------------------------------------------------------------------------------
// `CLFloat32` ops with a pending result: `opencl/scalar.cl` with T = R = float.
// ---------------------------------------------------------------------------------------------

#define F32_OPTIONS "-DT=float -DR=float -DIS_COMPLEX=0"

// `CLFloat32.devUnop (op : UInt32) (a : CLFloat32) : CLFloat32`; the op codes are `CLFloat32.Op.*`.
LEAN_EXPORT lean_obj_res numleanopencl_f32_unop(uint32_t op, lean_obj_arg a) {
    return numleanopencl_scalar_unop(sizeof(float), F32_OPTIONS, (int)op, a);
}

// `CLFloat32.devBinop (op : UInt32) (a b : CLFloat32) : CLFloat32`.
LEAN_EXPORT lean_obj_res numleanopencl_f32_binop(uint32_t op, lean_obj_arg a, lean_obj_arg b) {
    return numleanopencl_scalar_binop(sizeof(float), F32_OPTIONS, (int)op, a, b);
}
