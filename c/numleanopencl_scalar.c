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

// Whether the owned operand `x` is a pending scalar whose buffer the result may be written into:
// a buffer object (never a host `ByteArray`) of the result's element size, with one element, that
// is exclusive. A shared object, and a persistent one (reference count 0, e.g. a closed term), are
// never exclusive.
static int can_reuse(lean_object* x, size_t eb) {
    if (!lean_is_exclusive(x) || lean_is_sarray(x)) return 0;
    numleanopencl_view v;
    numleanopencl_view_of(lean_box(eb), x, &v);
    return !v.is_host && v.count == 1 && v.mem != NULL;
}

// The device memory of a buffer object checked by `can_reuse`.
static cl_mem reuse_mem(lean_object* x) {
    return ((numleanopencl_buffer*)lean_get_external_data(x))->mem;
}

// The op on the owned operands (`b == NULL` for a unary op); consumes them and returns the pending
// result. In place (plan rule 4): if the first operand, else the second, can be reused, the kernel
// writes the result into its `cl_mem` and that object is returned: no allocation. This is legal
// because `scalar.cl` reads every operand before it writes `out[0]` and has no `restrict`, so `out`
// may be the buffer of an operand (the same `cl_mem` is passed as `out` and as that operand's
// buffer). Otherwise one allocation. On an error the operands are released and a host scalar is
// returned after the panic.
static lean_obj_res scalar_op(size_t eb, const char* options, int op, lean_obj_arg a, lean_obj_arg b) {
    lean_object* fail = NULL;
    lean_object* reuse = NULL;
    cl_mem mem = NULL;
    char err[4096];
    cl_int e;
    if (!numleanopencl_ensure_init()) {
        fail = numleanopencl_panic_init(zero_scalar(eb));
    } else {
        numleanopencl_kernel* k =
            numleanopencl_get_kernel("scalar", options, b ? "scalar_binop" : "scalar_unop", err, sizeof err);
        if (!k) {
            fail = numleanopencl_panic_msg(zero_scalar(eb), err);
        } else {
            if (can_reuse(a, eb)) reuse = a;
            else if (b && can_reuse(b, eb)) reuse = b;
            if (reuse) {
                mem = reuse_mem(reuse);
            } else {
                mem = numleanopencl_alloc(eb, CL_MEM_READ_WRITE, NULL, &e);
                if (!mem) fail = numleanopencl_panic_cl(zero_scalar(eb), "clCreateBuffer", e);
            }
            if (!fail) {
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
                    if (!reuse) clReleaseMemObject(mem);
                    fail = numleanopencl_panic_cl(zero_scalar(eb), "scalar kernel", e);
                }
            }
        }
    }
    if (fail) {
        lean_dec(a);
        if (b) lean_dec(b);
        return fail;
    }
    // Releasing the operands is safe with pending commands.
    if (reuse) {
        if (reuse == a) {
            if (b) lean_dec(b);
        } else {
            lean_dec(a);
        }
        return reuse;
    }
    lean_dec(a);
    if (b) lean_dec(b);
    return numleanopencl_buffer_box(mem, eb, 1, eb);
}

lean_obj_res numleanopencl_scalar_unop(size_t eb, const char* options, int op, lean_obj_arg a) {
    return scalar_op(eb, options, op, a, NULL);
}

lean_obj_res numleanopencl_scalar_binop(size_t eb, const char* options, int op, lean_obj_arg a,
                                        lean_obj_arg b) {
    return scalar_op(eb, options, op, a, b);
}

// ---------------------------------------------------------------------------------------------
// `replicate` from a scalar: `opencl/fill.cl` (rule 2's alpha convention)
// ---------------------------------------------------------------------------------------------

// `m` copies of the (borrowed) scalar `x` of element size `eb` as a device buffer: 1 allocation and
// 1 launch of the fill kernel, no sync. A host `x` is the by-value pattern (0 bytes up); a pending
// `x` gives its `cl_mem` as the device pattern (no sync, no upload): the in-order queue orders the
// fill after the command that wrote `x`. `m = 0`: an empty buffer object, no OpenCL call.
lean_obj_res numleanopencl_scalar_replicate(b_lean_obj_arg m, b_lean_obj_arg x, size_t eb) {
    if (!lean_is_scalar(m)) lean_internal_panic_out_of_memory();
    size_t count = lean_unbox(m);
    if (count == 0) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    if (count > SIZE_MAX / eb) lean_internal_panic_out_of_memory();
    numleanopencl_view v;
    numleanopencl_view_of(lean_box(eb), x, &v);
    if (v.is_host) {
        if (lean_sarray_size(x) != eb) lean_internal_panic("NumLeanOpenCL: a host scalar has the wrong byte size");
    } else if (v.count != 1) {
        lean_internal_panic("NumLeanOpenCL: a device scalar buffer does not have exactly one element");
    }
    lean_object* fail = lean_mk_empty_byte_array(lean_box(0));
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(fail);
    size_t bytes = count * eb;
    cl_int e;
    cl_mem mem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE, NULL, &e);
    if (!mem) return numleanopencl_panic_cl(fail, "clCreateBuffer", e);
    lean_dec(fail);
    lean_object* r = numleanopencl_buffer_box(mem, eb, count, bytes);
    char err[4096];
    e = numleanopencl_fill(mem, eb, count, v.is_host ? (const void*)v.host : NULL,
                           v.is_host ? NULL : v.mem, err, sizeof err);
    if (e == CL_SUCCESS) return r;
    if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(r, err);
    return numleanopencl_panic_cl(r, "fill kernel", e);
}

// `CLFloat32.replicate (m : @& Nat) (x : @& CLFloat32) : CLBuffer Float32`.
LEAN_EXPORT lean_obj_res numleanopencl_float32_replicate(b_lean_obj_arg m, b_lean_obj_arg x) {
    return numleanopencl_scalar_replicate(m, x, sizeof(float));
}

// `CLComplex32.replicate (m : @& Nat) (x : @& CLComplex32) : CLBuffer Complex32`.
LEAN_EXPORT lean_obj_res numleanopencl_complex32_replicate(b_lean_obj_arg m, b_lean_obj_arg x) {
    return numleanopencl_scalar_replicate(m, x, 2 * sizeof(float));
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
