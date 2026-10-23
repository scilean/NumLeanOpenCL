// Layout-aware ring kernels (plan rules 2, 5 and 8): the externs of
// `NumLeanOpenCL/Data/Ring/Elementwise.lean` and the launcher shared by every ring kernel. Kernels in
// `opencl/ring.cl`; the layout descriptor and its normalisation are those of
// `c/numleanopencl_layout.c`.
#include "numleanopencl.h"

#include <stdio.h>

const char* numleanopencl_ring_options(uint32_t kind, size_t* eb) {
    switch (kind) {
    case NUMLEANOPENCL_RING_FLOAT32:
        *eb = 4;
        return "-DT=float -DR=float -DIS_COMPLEX=0";
    case NUMLEANOPENCL_RING_COMPLEX32:
        *eb = 8;
        return "-DT=float2 -DR=float -DIS_COMPLEX=1";
    default:
        lean_internal_panic("NumLeanOpenCL: ring: unknown scalar kind");
    }
    return NULL;
}

// The number of axes looped over on the host.
static size_t ring_outer_axes(const numleanopencl_layout* L) {
    return L->rank > NUMLEANOPENCL_MAX_RANK ? L->rank - NUMLEANOPENCL_MAX_RANK : 0;
}

cl_int numleanopencl_ring_launch(const numleanopencl_layout* L, numleanopencl_kernel* k, const cl_mem* mems,
                                 const numleanopencl_arg* extra, cl_uint n_extra) {
    size_t nl = L->nlayouts;
    if (n_extra > NUMLEANOPENCL_RING_MAX_EXTRA) lean_internal_panic("NumLeanOpenCL: ring: too many kernel arguments");
    size_t outer = ring_outer_axes(L);
    // The inner axes, by value: unused axes have extent 1 and stride 0.
    cl_uint rank = (cl_uint)(L->rank - outer);
    cl_ulong4 ext, str[NUMLEANOPENCL_MAX_LAYOUTS];
    cl_ulong inner = 1;
    for (cl_uint d = 0; d < NUMLEANOPENCL_MAX_RANK; d++) {
        int used = d < rank;
        ext.s[d] = used ? L->ext[outer + d] : 1;
        for (size_t l = 0; l < nl; l++) str[l].s[d] = used ? L->str[l][outer + d] : 0;
        inner *= ext.s[d];
    }
    size_t global = (size_t)inner;
    // The odometer over the outer axes (row-major, the last outer axis fastest).
    size_t idx[NUMLEANOPENCL_LAYOUT_AXES] = {0};
    for (;;) {
        cl_ulong off[NUMLEANOPENCL_MAX_LAYOUTS];
        for (size_t l = 0; l < nl; l++) {
            off[l] = L->off[l];
            for (size_t d = 0; d < outer; d++) off[l] += idx[d] * L->str[l][d];
        }
        numleanopencl_arg args[2 * NUMLEANOPENCL_MAX_LAYOUTS + 3 + NUMLEANOPENCL_MAX_LAYOUTS + NUMLEANOPENCL_RING_MAX_EXTRA];
        cl_uint na = 0;
        for (size_t l = 0; l < nl; l++) {
            args[na++] = (numleanopencl_arg){sizeof mems[l], &mems[l]};
            args[na++] = (numleanopencl_arg){sizeof off[l], &off[l]};
        }
        args[na++] = (numleanopencl_arg){sizeof inner, &inner};
        args[na++] = (numleanopencl_arg){sizeof rank, &rank};
        args[na++] = (numleanopencl_arg){sizeof ext, &ext};
        for (size_t l = 0; l < nl; l++) args[na++] = (numleanopencl_arg){sizeof str[l], &str[l]};
        for (cl_uint j = 0; j < n_extra; j++) args[na++] = extra[j];
        cl_int e = numleanopencl_launch(k, na, args, 1, &global, NULL);
        if (e != CL_SUCCESS) return e;
        size_t d = outer;
        while (d > 0 && ++idx[d - 1] == L->ext[d - 1]) idx[--d] = 0;
        if (d == 0) return CL_SUCCESS;
    }
}

// The element size of the scalar kind, checked against the buffer's.
static size_t ring_check_elem(uint32_t kind, const numleanopencl_view* v, const char** opts) {
    size_t eb;
    *opts = numleanopencl_ring_options(kind, &eb);
    if (v->elem_bytes != eb) lean_internal_panic("NumLeanOpenCL: ring: the element size does not match the scalar kind");
    return eb;
}

// `CLScalar.tensorScalRaw (kind : UInt32) (a : @& KCL) (xs : CLBuffer K) (extents : @& Array USize)
// (off : USize) (strides : @& Array USize)`: `xs[off + Σ idx·stride] := a * xs[…]` for every `idx`
// below `extents` (the kernel `ring_scal`). `a` is borrowed, `xs` owned.
// * No index (a zero extent): `xs` itself, no OpenCL call.
// * The layout must stay in the buffer: an internal panic otherwise. It is trusted to be injective
//   (the Lean caller has the proof).
// * `xs` an exclusive buffer object: written in place, 0 allocations. A shared one is copied on the
//   device first (1 allocation, the original intact); a host `ByteArray` is uploaded (1 allocation and
//   its bytes up).
// * `a` by `numleanopencl_scalar_set_args`: a host scalar by value (0 bytes up), a pending one as its
//   `cl_mem` (no sync).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `xs` (or
//   its copy).
LEAN_EXPORT lean_obj_res numleanopencl_ring_scal(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                 b_lean_obj_arg a, lean_obj_arg xs, b_lean_obj_arg extents,
                                                 size_t off, b_lean_obj_arg strides) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, xs, &v);
    const char* opts;
    size_t eb = ring_check_elem(kind, &v, &opts);
    numleanopencl_layout L;
    size_t offs[1] = {off};
    b_lean_obj_arg strs[1] = {strides};
    numleanopencl_layout_read(&L, extents, 1, offs, strs);
    if (L.total == 0) return xs;
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count)) lean_internal_panic("NumLeanOpenCL: tensorScal: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(xs);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("ring", opts, "ring_scal", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(xs, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(xs, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(xs, what, e);
    cl_mem mems[1] = {numleanopencl_buffer_mem(r)};
    numleanopencl_scalar_arg st;
    numleanopencl_arg sargs[3];
    numleanopencl_scalar_set_args(a, eb, &st, sargs);
    e = numleanopencl_ring_launch(&L, k, mems, sargs, 3);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "ring_scal kernel", e);
    return r;
}

// `CLScalar.tensorAxpyRaw (kind : UInt32) (a : @& KCL) (xs : @& CLBuffer K) (ys : CLBuffer K)
// (extents : @& Array USize) (xOff : USize) (xStrides : @& Array USize) (yOff : USize)
// (yStrides : @& Array USize)`: `ys[yOff + Σ idx·yStride] := ys[…] + a * xs[xOff + Σ idx·xStride]` for
// every `idx` below `extents` (the kernel `ring_axpy`). `a` and `xs` are borrowed, `ys` owned.
// * No index (a zero extent): `ys` itself, no OpenCL call.
// * Both layouts must stay in their buffers: an internal panic otherwise. The `ys` layout is trusted to
//   be injective; the `xs` layout may repeat (a broadcast).
// * `ys` an exclusive buffer object other than `xs`: written in place, 0 allocations. A shared `ys`
//   (also `xs` and `ys` the same object) is copied on the device first (1 allocation, the original
//   intact); a host `ByteArray` `ys` is uploaded (1 allocation and its bytes up).
// * A host-view `xs` is uploaded to a temporary (1 allocation, its bytes up), released after the
//   launches (safe with pending commands).
// * `a` by `numleanopencl_scalar_set_args` (host: by value, pending: its `cl_mem`, no sync).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `ys` (or
//   its copy).
LEAN_EXPORT lean_obj_res numleanopencl_ring_axpy(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                 b_lean_obj_arg a, b_lean_obj_arg xs, lean_obj_arg ys,
                                                 b_lean_obj_arg extents, size_t x_off, b_lean_obj_arg x_strides,
                                                 size_t y_off, b_lean_obj_arg y_strides) {
    (void)inst;
    numleanopencl_view vx, vy;
    numleanopencl_view_of(n, xs, &vx);
    numleanopencl_view_of(n, ys, &vy);
    const char* opts;
    size_t eb = ring_check_elem(kind, &vy, &opts);
    numleanopencl_layout L;
    size_t offs[2] = {x_off, y_off};
    b_lean_obj_arg strs[2] = {x_strides, y_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return ys;
    if (!numleanopencl_layout_in_bounds(&L, 0, vx.count) || !numleanopencl_layout_in_bounds(&L, 1, vy.count))
        lean_internal_panic("NumLeanOpenCL: tensorAxpy: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(ys);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("ring", opts, "ring_axpy", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(ys, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(ys, &vy, xs != ys, &e, &what);
    if (!r) return numleanopencl_panic_cl(ys, what, e);
    cl_mem xmem;
    e = numleanopencl_view_device_mem(&vx, &xmem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    cl_mem mems[2] = {xmem, numleanopencl_buffer_mem(r)};
    numleanopencl_scalar_arg st;
    numleanopencl_arg sargs[3];
    numleanopencl_scalar_set_args(a, eb, &st, sargs);
    e = numleanopencl_ring_launch(&L, k, mems, sargs, 3);
    numleanopencl_view_release(&vx);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "ring_axpy kernel", e);
    return r;
}

// `CLScalar.tensorAxpySelfRaw (kind : UInt32) (a : @& KCL) (data : CLBuffer K) (extents : @& Array USize)
// (srcOff : USize) (srcStrides : @& Array USize) (dstOff : USize) (dstStrides : @& Array USize)`:
// `data[dstOff + Σ idx·dstStride] := data[…] + a * data[srcOff + Σ idx·srcStride]` for every `idx`
// below `extents` (the kernel `ring_axpy_self`). `a` is borrowed, `data` owned.
// * No index (a zero extent): `data` itself, no OpenCL call.
// * Both layouts must stay in the buffer: an internal panic otherwise. The destination layout is
//   trusted to be injective and disjoint from the source layout (the Lean caller has the proofs): then
//   one pass is correct, since no work item reads an element another one writes.
// * `data` an exclusive buffer object: written in place, 0 allocations. A shared one is copied on the
//   device first (1 allocation, the original intact); a host `ByteArray` is uploaded (1 allocation and
//   its bytes up). The one `cl_mem` is passed as both buffer arguments.
// * `a` by `numleanopencl_scalar_set_args` (host: by value, pending: its `cl_mem`, no sync).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `data` (or
//   its copy).
LEAN_EXPORT lean_obj_res numleanopencl_ring_axpy_self(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                      b_lean_obj_arg a, lean_obj_arg data,
                                                      b_lean_obj_arg extents, size_t src_off,
                                                      b_lean_obj_arg src_strides, size_t dst_off,
                                                      b_lean_obj_arg dst_strides) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, data, &v);
    const char* opts;
    size_t eb = ring_check_elem(kind, &v, &opts);
    numleanopencl_layout L;
    size_t offs[2] = {src_off, dst_off};
    b_lean_obj_arg strs[2] = {src_strides, dst_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return data;
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count) || !numleanopencl_layout_in_bounds(&L, 1, v.count))
        lean_internal_panic("NumLeanOpenCL: tensorAxpySelf: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(data);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("ring", opts, "ring_axpy_self", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(data, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(data, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(data, what, e);
    cl_mem m = numleanopencl_buffer_mem(r);
    cl_mem mems[2] = {m, m};
    numleanopencl_scalar_arg st;
    numleanopencl_arg sargs[3];
    numleanopencl_scalar_set_args(a, eb, &st, sargs);
    e = numleanopencl_ring_launch(&L, k, mems, sargs, 3);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "ring_axpy_self kernel", e);
    return r;
}

// `CLScalar.tensorMulRaw (kind : UInt32) (xs : @& CLBuffer K) (ys : CLBuffer K) (extents : @& Array USize)
// (xOff : USize) (xStrides : @& Array USize) (yOff : USize) (yStrides : @& Array USize)`:
// `ys[yOff + Σ idx·yStride] := ys[…] * xs[xOff + Σ idx·xStride]` for every `idx` below `extents` (the
// kernel `ring_mul`, the operand order of `Vector.tensorMul`). `xs` is borrowed, `ys` owned; the same
// cases as `numleanopencl_ring_axpy` without the scalar.
// * No index (a zero extent): `ys` itself, no OpenCL call.
// * Both layouts must stay in their buffers: an internal panic otherwise. The `ys` layout is trusted to
//   be injective; the `xs` layout may repeat (a broadcast).
// * `ys` an exclusive buffer object other than `xs`: written in place, 0 allocations. A shared `ys`
//   (also `xs` and `ys` the same object) is copied on the device first (1 allocation, the original
//   intact); a host `ByteArray` `ys` is uploaded (1 allocation and its bytes up).
// * A host-view `xs` is uploaded to a temporary (1 allocation, its bytes up), released after the
//   launches (safe with pending commands).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `ys` (or
//   its copy).
LEAN_EXPORT lean_obj_res numleanopencl_ring_mul(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                b_lean_obj_arg xs, lean_obj_arg ys, b_lean_obj_arg extents,
                                                size_t x_off, b_lean_obj_arg x_strides, size_t y_off,
                                                b_lean_obj_arg y_strides) {
    (void)inst;
    numleanopencl_view vx, vy;
    numleanopencl_view_of(n, xs, &vx);
    numleanopencl_view_of(n, ys, &vy);
    const char* opts;
    (void)ring_check_elem(kind, &vy, &opts);
    numleanopencl_layout L;
    size_t offs[2] = {x_off, y_off};
    b_lean_obj_arg strs[2] = {x_strides, y_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return ys;
    if (!numleanopencl_layout_in_bounds(&L, 0, vx.count) || !numleanopencl_layout_in_bounds(&L, 1, vy.count))
        lean_internal_panic("NumLeanOpenCL: tensorMul: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(ys);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("ring", opts, "ring_mul", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(ys, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(ys, &vy, xs != ys, &e, &what);
    if (!r) return numleanopencl_panic_cl(ys, what, e);
    cl_mem xmem;
    e = numleanopencl_view_device_mem(&vx, &xmem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    cl_mem mems[2] = {xmem, numleanopencl_buffer_mem(r)};
    e = numleanopencl_ring_launch(&L, k, mems, NULL, 0);
    numleanopencl_view_release(&vx);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "ring_mul kernel", e);
    return r;
}
