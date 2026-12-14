/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Device scalars (`docs/design/device-scalars.md`): `CLFloat32`, `CLComplex32`, `CLFloat64` and
// `CLComplex64` at run time, and the externs of `NumLeanOpenCL/Data/Scalar/Basic.lean` / `Basic64.lean`.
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

// `NumLean.scalarFnOnDevice (u : Unit) : Bool` (`NumLeanOpenCL/Data/Scalar/Basic.lean`): where the elementary
// functions of the device scalars run, the environment variable `NUMLEAN_OPENCL_SCALAR_FN` equal to `device`. Read
// once per process (every thread that reads it first computes the same value).
uint8_t numleanopencl_scalar_fn_on_device(b_lean_obj_arg unit) {
    (void)unit;
    static int mode = -1;
    int m = __atomic_load_n(&mode, __ATOMIC_RELAXED);
    if (m < 0) {
        const char* s = getenv("NUMLEAN_OPENCL_SCALAR_FN");
        m = (s != NULL && strcmp(s, "device") == 0) ? 1 : 0;
        __atomic_store_n(&mode, m, __ATOMIC_RELAXED);
    }
    return (uint8_t)m;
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
    cl_int err;
    NUMLEANOPENCL_ENQUEUE(err, clEnqueueReadBuffer(numleanopencl_queue(), v.mem, CL_TRUE, 0, eb, out, 0, NULL, NULL));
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
    // The element of a device buffer of one element is that buffer: a pending scalar is a buffer object of one
    // element (`numleanopencl_buffer_box(mem, eb, 1, eb)`), and a buffer object has no offset. The two values share
    // the object; a write in place needs an exclusive object (`numleanopencl_buffer_exclusive`), so a later write to
    // either copies first. No allocation and no device copy (the result of a reduction, `tensorSum`, `tensorDot`).
    if (v.count == 1) {
        lean_inc(xs);
        return xs;
    }
    cl_int e;
    cl_mem mem = numleanopencl_alloc(eb, CL_MEM_READ_WRITE, NULL, &e);
    if (!mem) return numleanopencl_panic_cl(zero_scalar(eb), "clCreateBuffer", e);
    NUMLEANOPENCL_ENQUEUE(e, clEnqueueCopyBuffer(numleanopencl_queue(), v.mem, mem, idx * eb, 0, eb, 0, NULL, NULL));
    if (e != CL_SUCCESS) {
        numleanopencl_release_mem(mem);
        return numleanopencl_panic_cl(zero_scalar(eb), "clEnqueueCopyBuffer", e);
    }
    return numleanopencl_buffer_box(mem, eb, 1, eb);
}

// `CLFloat32.setElem (xs : CLBuffer Float32) (i : @& Nat) (x : @& CLFloat32) h` and `pushElem`.
LEAN_EXPORT lean_obj_res numleanopencl_float32_set_elem(lean_obj_arg xs, b_lean_obj_arg i, b_lean_obj_arg x) {
    return numleanopencl_buffer_set_elem(xs, i, x, sizeof(float));
}

LEAN_EXPORT lean_obj_res numleanopencl_float32_push_elem(lean_obj_arg xs, b_lean_obj_arg x) {
    return numleanopencl_buffer_push_elem(xs, x, sizeof(float));
}

// `CLComplex32.setElem` and `pushElem`.
LEAN_EXPORT lean_obj_res numleanopencl_complex32_set_elem(lean_obj_arg xs, b_lean_obj_arg i, b_lean_obj_arg x) {
    return numleanopencl_buffer_set_elem(xs, i, x, 2 * sizeof(float));
}

LEAN_EXPORT lean_obj_res numleanopencl_complex32_push_elem(lean_obj_arg xs, b_lean_obj_arg x) {
    return numleanopencl_buffer_push_elem(xs, x, 2 * sizeof(float));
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

// Whether the owned operand `x` (of element size `eb_x`) is a pending scalar whose buffer the result
// (of element size `eb_out`) may be written into: a buffer object (never a host `ByteArray`) of the
// result's element size, with one element, that is exclusive. A shared object, and a persistent one
// (reference count 0, e.g. a closed term), are never exclusive.
static int can_reuse(lean_object* x, size_t eb_x, size_t eb_out) {
    if (eb_x != eb_out || lean_is_sarray(x) || !numleanopencl_buffer_exclusive(x)) return 0;
    numleanopencl_view v;
    numleanopencl_view_of(lean_box(eb_x), x, &v);
    return !v.is_host && v.count == 1 && v.mem != NULL;
}

// The device memory of a buffer object checked by `can_reuse`.
static cl_mem reuse_mem(lean_object* x) {
    return ((numleanopencl_buffer*)lean_get_external_data(x))->mem;
}

lean_obj_res numleanopencl_scalar_apply(const char* options, const char* kernel, size_t eb_out, int op,
                                        lean_obj_arg a, size_t eb_a, lean_obj_arg b, size_t eb_b,
                                        const numleanopencl_arg* extra, cl_uint n_extra) {
    lean_object* fail = NULL;
    lean_object* reuse = NULL;
    cl_mem mem = NULL;
    char err[4096];
    cl_int e;
    if (n_extra > 4) lean_internal_panic("NumLeanOpenCL: too many extra scalar kernel arguments");
    if (!numleanopencl_ensure_init()) {
        fail = numleanopencl_panic_init(zero_scalar(eb_out));
    } else {
        numleanopencl_kernel* k = numleanopencl_get_kernel("scalar", options, kernel, err, sizeof err);
        if (!k) {
            fail = numleanopencl_panic_msg(zero_scalar(eb_out), err);
        } else {
            if (can_reuse(a, eb_a, eb_out)) reuse = a;
            else if (b && can_reuse(b, eb_b, eb_out)) reuse = b;
            if (reuse) {
                mem = reuse_mem(reuse);
            } else {
                mem = numleanopencl_alloc(eb_out, CL_MEM_READ_WRITE, NULL, &e);
                if (!mem) fail = numleanopencl_panic_cl(zero_scalar(eb_out), "clCreateBuffer", e);
            }
            if (!fail) {
                cl_int cop = op;
                numleanopencl_scalar_arg sa, sb;
                numleanopencl_arg args[12];
                cl_uint n = 0;
                args[n].size = sizeof cop;
                args[n++].value = &cop;
                args[n].size = sizeof mem;
                args[n++].value = &mem;
                numleanopencl_scalar_set_args(a, eb_a, &sa, args + n);
                n += 3;
                if (b) {
                    numleanopencl_scalar_set_args(b, eb_b, &sb, args + n);
                    n += 3;
                }
                for (cl_uint i = 0; i < n_extra; i++) args[n++] = extra[i];
                size_t global = 1;
                e = numleanopencl_launch(k, n, args, 1, &global, NULL);
                if (e != CL_SUCCESS) {
                    if (!reuse) numleanopencl_release_mem(mem);
                    fail = numleanopencl_panic_cl(zero_scalar(eb_out), "scalar kernel", e);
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
    return numleanopencl_buffer_box(mem, eb_out, 1, eb_out);
}

lean_obj_res numleanopencl_scalar_unop(size_t eb, const char* options, int op, lean_obj_arg a) {
    return numleanopencl_scalar_apply(options, "scalar_unop", eb, op, a, eb, NULL, 0, NULL, 0);
}

lean_obj_res numleanopencl_scalar_binop(size_t eb, const char* options, int op, lean_obj_arg a,
                                        lean_obj_arg b) {
    return numleanopencl_scalar_apply(options, "scalar_binop", eb, op, a, eb, b, eb, NULL, 0);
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

#define F32_OPTIONS NUMLEANOPENCL_F32_OPTIONS

// `CLFloat32.devUnop (op : UInt32) (a : CLFloat32) : CLFloat32`; the op codes are `CLFloat32.Op.*`.
LEAN_EXPORT lean_obj_res numleanopencl_f32_unop(uint32_t op, lean_obj_arg a) {
    return numleanopencl_scalar_unop(sizeof(float), F32_OPTIONS, (int)op, a);
}

// `CLFloat32.devBinop (op : UInt32) (a b : CLFloat32) : CLFloat32`.
LEAN_EXPORT lean_obj_res numleanopencl_f32_binop(uint32_t op, lean_obj_arg a, lean_obj_arg b) {
    return numleanopencl_scalar_binop(sizeof(float), F32_OPTIONS, (int)op, a, b);
}

// ---------------------------------------------------------------------------------------------
// `CLComplex32` ops with a pending result: `opencl/scalar.cl` with T = float2, R = float.
// ---------------------------------------------------------------------------------------------

#define C32_OPTIONS NUMLEANOPENCL_C32_OPTIONS
#define F4 sizeof(float)
#define C8 (2 * sizeof(float))

// `CLComplex32.devUnop (op : UInt32) (a : CLComplex32) : CLComplex32`: neg, inv, star.
LEAN_EXPORT lean_obj_res numleanopencl_c32_unop(uint32_t op, lean_obj_arg a) {
    return numleanopencl_scalar_unop(C8, C32_OPTIONS, (int)op, a);
}

// `CLComplex32.devBinop (op : UInt32) (a b : CLComplex32) : CLComplex32`: add, sub, mul, div.
LEAN_EXPORT lean_obj_res numleanopencl_c32_binop(uint32_t op, lean_obj_arg a, lean_obj_arg b) {
    return numleanopencl_scalar_binop(C8, C32_OPTIONS, (int)op, a, b);
}

// `CLComplex32.devToReal (op : UInt32) (a : CLComplex32) : CLFloat32`: `re`, `im`.
LEAN_EXPORT lean_obj_res numleanopencl_c32_to_real(uint32_t op, lean_obj_arg a) {
    return numleanopencl_scalar_apply(C32_OPTIONS, "scalar_c2r", F4, (int)op, a, C8, NULL, 0, NULL, 0);
}

// `CLComplex32.devMake (a b : CLFloat32) : CLComplex32`.
LEAN_EXPORT lean_obj_res numleanopencl_c32_make(lean_obj_arg a, lean_obj_arg b) {
    return numleanopencl_scalar_apply(C32_OPTIONS, "scalar_rr2c", C8, 0, a, F4, b, F4, NULL, 0);
}

// `CLComplex32.devOfReal (r : CLFloat32) : CLComplex32` (`algebraMap`): `⟨r, 0⟩`.
LEAN_EXPORT lean_obj_res numleanopencl_c32_of_real(lean_obj_arg r) {
    return numleanopencl_scalar_apply(C32_OPTIONS, "scalar_r2c", C8, 0, r, F4, NULL, 0, NULL, 0);
}

// `CLComplex32.devRsmul (r : CLFloat32) (z : CLComplex32) : CLComplex32`: `⟨r * re z, r * im z⟩`.
LEAN_EXPORT lean_obj_res numleanopencl_c32_rsmul(lean_obj_arg r, lean_obj_arg z) {
    return numleanopencl_scalar_apply(C32_OPTIONS, "scalar_rc2c", C8, 0, r, F4, z, C8, NULL, 0);
}

static lean_obj_res cpow_apply(lean_obj_arg z, cl_ulong count, cl_int negative) {
    numleanopencl_arg extra[2] = {{sizeof count, &count}, {sizeof negative, &negative}};
    return numleanopencl_scalar_apply(C32_OPTIONS, "scalar_cpow", C8, 0, z, C8, NULL, 0, extra, 2);
}

// `CLComplex32.devNpow (n : @& Nat) (z : CLComplex32) : CLComplex32`: `Complex32.powNat z n`,
// products for `n ≤ 3` and repeated squaring above, in the kernel. A count that is not a scalar `Nat`
// panics (returning a host zero).
LEAN_EXPORT lean_obj_res numleanopencl_c32_npow(b_lean_obj_arg n, lean_obj_arg z) {
    if (!lean_is_scalar(n)) {
        lean_dec(z);
        return numleanopencl_panic_msg(zero_scalar(C8), "NumLeanOpenCL: CLComplex32.npow: the exponent is not a scalar Nat");
    }
    return cpow_apply(z, (cl_ulong)lean_unbox(n), 0);
}

// `CLComplex32.devZpow (n : @& Int) (z : CLComplex32) : CLComplex32`: `zpowRec` over
// `Complex32.powNat`: `powNat z n` for `n ≥ 0`, else the inverse of `powNat z |n|`. A big `Int` panics.
LEAN_EXPORT lean_obj_res numleanopencl_c32_zpow(b_lean_obj_arg n, lean_obj_arg z) {
    if (!lean_is_scalar(n)) {
        lean_dec(z);
        return numleanopencl_panic_msg(zero_scalar(C8), "NumLeanOpenCL: CLComplex32.zpow: the exponent is not a scalar Int");
    }
    int64_t v = lean_scalar_to_int64(n);
    return cpow_apply(z, (cl_ulong)(v < 0 ? -v : v), v < 0 ? 1 : 0);
}

// ---------------------------------------------------------------------------------------------
// `CLFloat64` (8 bytes, the bytes of the `double`) and `CLComplex64` (16 bytes, `re` then `im` as
// `ByteRepr Complex64`; a `Complex64` is a constructor object with 16 scalar bytes, `re` at offset 0,
// `im` at offset 8). The same byte-generic helpers; the kernels are the programs of `opencl/scalar.cl`
// with T = R = double and T = double2, R = double, which need a device with double precision (the
// program cache checks it, `-DNUMLEAN_FP64`).
// ---------------------------------------------------------------------------------------------

#define F64_OPTIONS NUMLEANOPENCL_F64_OPTIONS
#define C64_OPTIONS NUMLEANOPENCL_C64_OPTIONS
#define F8 sizeof(double)
#define C16 (2 * sizeof(double))

// `CLFloat64.setElem` / `pushElem` / `replicate`.
LEAN_EXPORT lean_obj_res numleanopencl_float64_set_elem(lean_obj_arg xs, b_lean_obj_arg i, b_lean_obj_arg x) {
    return numleanopencl_buffer_set_elem(xs, i, x, F8);
}

LEAN_EXPORT lean_obj_res numleanopencl_float64_push_elem(lean_obj_arg xs, b_lean_obj_arg x) {
    return numleanopencl_buffer_push_elem(xs, x, F8);
}

LEAN_EXPORT lean_obj_res numleanopencl_float64_replicate(b_lean_obj_arg m, b_lean_obj_arg x) {
    return numleanopencl_scalar_replicate(m, x, F8);
}

// `CLComplex64.setElem` / `pushElem` / `replicate`.
LEAN_EXPORT lean_obj_res numleanopencl_complex64_set_elem(lean_obj_arg xs, b_lean_obj_arg i, b_lean_obj_arg x) {
    return numleanopencl_buffer_set_elem(xs, i, x, C16);
}

LEAN_EXPORT lean_obj_res numleanopencl_complex64_push_elem(lean_obj_arg xs, b_lean_obj_arg x) {
    return numleanopencl_buffer_push_elem(xs, x, C16);
}

LEAN_EXPORT lean_obj_res numleanopencl_complex64_replicate(b_lean_obj_arg m, b_lean_obj_arg x) {
    return numleanopencl_scalar_replicate(m, x, C16);
}

// `CLFloat64.toDevice (x : Float64) : CLFloat64`: a host scalar.
LEAN_EXPORT lean_obj_res numleanopencl_float64_to_device(double x) {
    return numleanopencl_scalar_host(&x, sizeof x);
}

// `CLFloat64.toHost (x : @& CLFloat64) : Float64`.
LEAN_EXPORT double numleanopencl_float64_to_host(b_lean_obj_arg x) {
    double r;
    numleanopencl_scalar_read(x, sizeof r, &r);
    return r;
}

// `CLFloat64.ofElem (xs : @& CLBuffer Float64) (i : @& Nat) h : CLFloat64`.
LEAN_EXPORT lean_obj_res numleanopencl_float64_of_elem(b_lean_obj_arg xs, b_lean_obj_arg i) {
    return numleanopencl_scalar_of_elem(xs, i, F8);
}

// `CLComplex64.toDevice (z : @& Complex64) : CLComplex64`: a host scalar.
LEAN_EXPORT lean_obj_res numleanopencl_complex64_to_device(b_lean_obj_arg z) {
    double p[2] = {lean_ctor_get_float(z, 0), lean_ctor_get_float(z, 8)};
    return numleanopencl_scalar_host(p, sizeof p);
}

// `CLComplex64.toHost (x : @& CLComplex64) : Complex64`.
LEAN_EXPORT lean_obj_res numleanopencl_complex64_to_host(b_lean_obj_arg x) {
    double p[2];
    numleanopencl_scalar_read(x, sizeof p, p);
    lean_object* z = lean_alloc_ctor(0, 0, 16);
    lean_ctor_set_float(z, 0, p[0]);
    lean_ctor_set_float(z, 8, p[1]);
    return z;
}

// `CLComplex64.ofElem (xs : @& CLBuffer Complex64) (i : @& Nat) h : CLComplex64`.
LEAN_EXPORT lean_obj_res numleanopencl_complex64_of_elem(b_lean_obj_arg xs, b_lean_obj_arg i) {
    return numleanopencl_scalar_of_elem(xs, i, C16);
}

// `CLFloat64.devUnop` / `devBinop`; the op codes are `CLFloat64.Op.*` (those of `CLFloat32`).
LEAN_EXPORT lean_obj_res numleanopencl_f64_unop(uint32_t op, lean_obj_arg a) {
    return numleanopencl_scalar_unop(F8, F64_OPTIONS, (int)op, a);
}

LEAN_EXPORT lean_obj_res numleanopencl_f64_binop(uint32_t op, lean_obj_arg a, lean_obj_arg b) {
    return numleanopencl_scalar_binop(F8, F64_OPTIONS, (int)op, a, b);
}

// `CLComplex64.devUnop`, `devBinop`, `devToReal`, `devMake`, `devOfReal`, `devRsmul`, `devNpow`, `devZpow`.
LEAN_EXPORT lean_obj_res numleanopencl_c64_unop(uint32_t op, lean_obj_arg a) {
    return numleanopencl_scalar_unop(C16, C64_OPTIONS, (int)op, a);
}

LEAN_EXPORT lean_obj_res numleanopencl_c64_binop(uint32_t op, lean_obj_arg a, lean_obj_arg b) {
    return numleanopencl_scalar_binop(C16, C64_OPTIONS, (int)op, a, b);
}

LEAN_EXPORT lean_obj_res numleanopencl_c64_to_real(uint32_t op, lean_obj_arg a) {
    return numleanopencl_scalar_apply(C64_OPTIONS, "scalar_c2r", F8, (int)op, a, C16, NULL, 0, NULL, 0);
}

LEAN_EXPORT lean_obj_res numleanopencl_c64_make(lean_obj_arg a, lean_obj_arg b) {
    return numleanopencl_scalar_apply(C64_OPTIONS, "scalar_rr2c", C16, 0, a, F8, b, F8, NULL, 0);
}

LEAN_EXPORT lean_obj_res numleanopencl_c64_of_real(lean_obj_arg r) {
    return numleanopencl_scalar_apply(C64_OPTIONS, "scalar_r2c", C16, 0, r, F8, NULL, 0, NULL, 0);
}

LEAN_EXPORT lean_obj_res numleanopencl_c64_rsmul(lean_obj_arg r, lean_obj_arg z) {
    return numleanopencl_scalar_apply(C64_OPTIONS, "scalar_rc2c", C16, 0, r, F8, z, C16, NULL, 0);
}

static lean_obj_res cpow64_apply(lean_obj_arg z, cl_ulong count, cl_int negative) {
    numleanopencl_arg extra[2] = {{sizeof count, &count}, {sizeof negative, &negative}};
    return numleanopencl_scalar_apply(C64_OPTIONS, "scalar_cpow", C16, 0, z, C16, NULL, 0, extra, 2);
}

LEAN_EXPORT lean_obj_res numleanopencl_c64_npow(b_lean_obj_arg n, lean_obj_arg z) {
    if (!lean_is_scalar(n)) {
        lean_dec(z);
        return numleanopencl_panic_msg(zero_scalar(C16), "NumLeanOpenCL: CLComplex64.npow: the exponent is not a scalar Nat");
    }
    return cpow64_apply(z, (cl_ulong)lean_unbox(n), 0);
}

LEAN_EXPORT lean_obj_res numleanopencl_c64_zpow(b_lean_obj_arg n, lean_obj_arg z) {
    if (!lean_is_scalar(n)) {
        lean_dec(z);
        return numleanopencl_panic_msg(zero_scalar(C16), "NumLeanOpenCL: CLComplex64.zpow: the exponent is not a scalar Int");
    }
    int64_t v = lean_scalar_to_int64(n);
    return cpow64_apply(z, (cl_ulong)(v < 0 ? -v : v), v < 0 ? 1 : 0);
}
