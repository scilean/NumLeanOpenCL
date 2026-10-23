// Layout-aware data movement (plan rules 7 and 8): the layout descriptor shared by the
// `TensorType` kernels, its normalisation, the host loop over the axes beyond
// `NUMLEANOPENCL_MAX_RANK`, and the extern `CLBuffer.copySliceRaw`
// (`NumLeanOpenCL/Data/CLBuffer/Layout.lean`). Kernels in `opencl/layout.cl`.
#include "numleanopencl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------------------------
// The descriptor
// ---------------------------------------------------------------------------------------------

static size_t usize_at(b_lean_obj_arg a, size_t i) {
    return lean_unbox_usize(lean_array_get_core(a, i));
}

// Whether axis `d` (the last output axis) and the next axis `(e, s[l])` merge: every layout has
// `str[l][d] = s[l] * e`.
static int mergeable(const numleanopencl_layout* L, size_t d, size_t e, const size_t* s) {
    for (size_t l = 0; l < L->nlayouts; l++) {
        size_t p;
        if (__builtin_mul_overflow(s[l], e, &p) || L->str[l][d] != p) return 0;
    }
    return 1;
}

void numleanopencl_layout_read(numleanopencl_layout* L, b_lean_obj_arg extents, size_t nlayouts,
                               const size_t* offs, b_lean_obj_arg const* strides) {
    if (nlayouts == 0 || nlayouts > NUMLEANOPENCL_MAX_LAYOUTS)
        lean_internal_panic("NumLeanOpenCL: layout: bad number of layouts");
    size_t r = lean_array_size(extents);
    for (size_t l = 0; l < nlayouts; l++)
        if (lean_array_size(strides[l]) != r) lean_internal_panic("NumLeanOpenCL: layout: strides and extents differ in length");
    L->nlayouts = nlayouts;
    L->rank = 0;
    for (size_t l = 0; l < nlayouts; l++) L->off[l] = offs[l];
    // The element count first: an empty shape is no axes at all.
    size_t total = 1;
    for (size_t d = 0; d < r; d++) {
        size_t e = usize_at(extents, d);
        if (e == 0) {
            L->total = 0;
            return;
        }
        if (__builtin_mul_overflow(total, e, &total)) lean_internal_panic("NumLeanOpenCL: layout: element count overflows");
    }
    L->total = total;
    // Drop extent-1 axes and merge greedily from the outermost axis inwards.
    for (size_t d = 0; d < r; d++) {
        size_t e = usize_at(extents, d);
        if (e == 1) continue;
        size_t s[NUMLEANOPENCL_MAX_LAYOUTS];
        for (size_t l = 0; l < nlayouts; l++) s[l] = usize_at(strides[l], d);
        if (L->rank > 0 && mergeable(L, L->rank - 1, e, s)) {
            size_t k = L->rank - 1;
            L->ext[k] *= e;  // at most `total`
            for (size_t l = 0; l < nlayouts; l++) L->str[l][k] = s[l];
        } else {
            // Every kept axis has extent >= 2 and their product is at most SIZE_MAX.
            size_t k = L->rank++;
            L->ext[k] = e;
            for (size_t l = 0; l < nlayouts; l++) L->str[l][k] = s[l];
        }
    }
}

int numleanopencl_layout_in_bounds(const numleanopencl_layout* L, size_t l, size_t count) {
    if (L->total == 0) return 1;
    size_t hi = L->off[l];
    for (size_t d = 0; d < L->rank; d++) {
        size_t p;
        if (__builtin_mul_overflow(L->ext[d] - 1, L->str[l][d], &p) || __builtin_add_overflow(hi, p, &hi)) return 0;
    }
    return hi < count;
}

// The number of axes looped over on the host.
static size_t outer_axes(const numleanopencl_layout* L) {
    return L->rank > NUMLEANOPENCL_MAX_RANK ? L->rank - NUMLEANOPENCL_MAX_RANK : 0;
}

size_t numleanopencl_layout_launches(const numleanopencl_layout* L) {
    if (L->total == 0) return 0;
    size_t k = 1;
    for (size_t d = 0; d < outer_axes(L); d++) k *= L->ext[d];
    return k;
}

// ---------------------------------------------------------------------------------------------
// The kernels
// ---------------------------------------------------------------------------------------------

// Launches `kernel` of `layout.cl` once per index of the outer axes. With `dst != NULL` (`copy_layout`)
// the arguments are `(src, so, dst, dso, inner, rank, ext, sstr, dstr)`; with `dst == NULL`
// (`swap_layout`, `src` the only buffer) `(src, so, dso, inner, rank, ext, sstr, dstr)`, where layout
// 0 is walked by `so`/`sstr` and layout 1 by `dso`/`dstr`.
static cl_int layout_launch(const numleanopencl_layout* L, size_t eb, const char* kernel, cl_mem src,
                            cl_mem dst, char* err, size_t errlen) {
    char opts[64];
    snprintf(opts, sizeof opts, "-DELEM_BYTES=%zu", eb);
    numleanopencl_kernel* k = numleanopencl_get_kernel("layout", opts, kernel, err, errlen);
    if (!k) return CL_BUILD_PROGRAM_FAILURE;
    size_t outer = outer_axes(L);
    // The inner axes, by value: unused axes have extent 1 and stride 0.
    cl_uint rank = (cl_uint)(L->rank - outer);
    cl_ulong4 ext, sstr, dstr;
    cl_ulong inner = 1;
    for (cl_uint d = 0; d < NUMLEANOPENCL_MAX_RANK; d++) {
        int used = d < rank;
        ext.s[d] = used ? L->ext[outer + d] : 1;
        sstr.s[d] = used ? L->str[0][outer + d] : 0;
        dstr.s[d] = used ? L->str[1][outer + d] : 0;
        inner *= ext.s[d];
    }
    size_t global = (size_t)inner;
    // The odometer over the outer axes (row-major, the last outer axis fastest).
    size_t idx[NUMLEANOPENCL_LAYOUT_AXES] = {0};
    for (;;) {
        cl_ulong so = L->off[0], dso = L->off[1];
        for (size_t d = 0; d < outer; d++) {
            so += idx[d] * L->str[0][d];
            dso += idx[d] * L->str[1][d];
        }
        numleanopencl_arg args[9];
        cl_uint na = 0;
        args[na++] = (numleanopencl_arg){sizeof src, &src};
        args[na++] = (numleanopencl_arg){sizeof so, &so};
        if (dst) args[na++] = (numleanopencl_arg){sizeof dst, &dst};
        args[na++] = (numleanopencl_arg){sizeof dso, &dso};
        args[na++] = (numleanopencl_arg){sizeof inner, &inner};
        args[na++] = (numleanopencl_arg){sizeof rank, &rank};
        args[na++] = (numleanopencl_arg){sizeof ext, &ext};
        args[na++] = (numleanopencl_arg){sizeof sstr, &sstr};
        args[na++] = (numleanopencl_arg){sizeof dstr, &dstr};
        cl_int e = numleanopencl_launch(k, na, args, 1, &global, NULL);
        if (e != CL_SUCCESS) return e;
        size_t d = outer;
        while (d > 0 && ++idx[d - 1] == L->ext[d - 1]) idx[--d] = 0;
        if (d == 0) return CL_SUCCESS;
    }
}

cl_int numleanopencl_layout_copy(const numleanopencl_layout* L, size_t eb, cl_mem src, cl_mem dst,
                                 char* err, size_t errlen) {
    return layout_launch(L, eb, "copy_layout", src, dst, err, errlen);
}

cl_int numleanopencl_layout_swap(const numleanopencl_layout* L, size_t eb, cl_mem data, char* err,
                                 size_t errlen) {
    return layout_launch(L, eb, "swap_layout", data, NULL, err, errlen);
}

// ---------------------------------------------------------------------------------------------
// `CLBuffer.copySliceRaw`
// ---------------------------------------------------------------------------------------------

// `CLBuffer.copySliceRaw (src : @& CLBuffer K) (dst : CLBuffer K) (extents : @& Array USize)
// (srcOff : USize) (srcStrides : @& Array USize) (dstOff : USize) (dstStrides : @& Array USize)`:
// `dst[dstOff + Σ idx·dstStride] := src[srcOff + Σ idx·srcStride]` for every `idx` below `extents`.
// `src` is borrowed, `dst` owned.
// * No index (a zero extent): `dst` itself, no OpenCL call.
// * Both layouts must stay in their buffers: an internal panic otherwise. The destination layout is
//   trusted to be injective (the Lean caller has the proof).
// * `dst` an exclusive buffer object other than `src`: written in place, 0 allocations. A shared
//   `dst` (also `src` and `dst` the same object) is copied on the device first, 1 allocation, the
//   original intact; a host `ByteArray` `dst` (rule 1) is uploaded, 1 allocation and its bytes up.
// * A host-view `src` is uploaded to a temporary (1 allocation, its bytes up), released after the
//   launches (safe with pending commands).
// * Then `numleanopencl_layout_launches` launches of `copy_layout`, no sync.
// On failure it panics and returns `dst` (or its copy).
LEAN_EXPORT lean_obj_res numleanopencl_buffer_copy_slice(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg src,
                                                         lean_obj_arg dst, b_lean_obj_arg extents, size_t src_off,
                                                         b_lean_obj_arg src_strides, size_t dst_off,
                                                         b_lean_obj_arg dst_strides) {
    (void)inst;
    numleanopencl_view vs, vd;
    numleanopencl_view_of(n, src, &vs);
    numleanopencl_view_of(n, dst, &vd);
    size_t eb = vd.elem_bytes;
    numleanopencl_layout L;
    size_t offs[2] = {src_off, dst_off};
    b_lean_obj_arg strides[2] = {src_strides, dst_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strides);
    if (L.total == 0) return dst;
    if (!numleanopencl_layout_in_bounds(&L, 0, vs.count) || !numleanopencl_layout_in_bounds(&L, 1, vd.count))
        lean_internal_panic("NumLeanOpenCL: copySlice: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(dst);
    // Build the program before allocating anything.
    char err[4096], opts[64];
    snprintf(opts, sizeof opts, "-DELEM_BYTES=%zu", eb);
    if (!numleanopencl_get_kernel("layout", opts, "copy_layout", err, sizeof err)) return numleanopencl_panic_msg(dst, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(dst, &vd, src != dst, &e, &what);
    if (!r) return numleanopencl_panic_cl(dst, what, e);
    cl_mem smem;
    e = numleanopencl_view_device_mem(&vs, &smem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    e = numleanopencl_layout_copy(&L, eb, smem, numleanopencl_buffer_mem(r), err, sizeof err);
    numleanopencl_view_release(&vs);
    if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(r, err);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "copy_layout kernel", e);
    return r;
}

// `CLBuffer.copySliceSelfRaw (data : CLBuffer K) (extents : @& Array USize) (srcOff : USize)
// (srcStrides : @& Array USize) (dstOff : USize) (dstStrides : @& Array USize)`:
// `data[dstOff + Σ idx·dstStride] := data[srcOff + Σ idx·srcStride]` for every `idx` below `extents`.
// `data` is owned. The Lean caller has the proofs that the destination layout is injective and that
// the two ranges are disjoint, so no work item reads an element another one writes: one pass of
// `copy_layout` with `data` as source and destination, no temporary.
// * No index (a zero extent): `data` itself, no OpenCL call.
// * Both layouts must stay in the buffer: an internal panic otherwise.
// * `data` an exclusive buffer object: written in place, 0 allocations. A shared one is copied on the
//   device first (1 allocation, the original intact); a host `ByteArray` is uploaded (1 allocation
//   and its bytes up).
// * Then `numleanopencl_layout_launches` launches, no sync. On failure it panics and returns `data`
//   (or its copy).
LEAN_EXPORT lean_obj_res numleanopencl_buffer_copy_slice_self(b_lean_obj_arg n, b_lean_obj_arg inst,
                                                              lean_obj_arg data, b_lean_obj_arg extents,
                                                              size_t src_off, b_lean_obj_arg src_strides,
                                                              size_t dst_off, b_lean_obj_arg dst_strides) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, data, &v);
    size_t eb = v.elem_bytes;
    numleanopencl_layout L;
    size_t offs[2] = {src_off, dst_off};
    b_lean_obj_arg strides[2] = {src_strides, dst_strides};
    numleanopencl_layout_read(&L, extents, 2, offs, strides);
    if (L.total == 0) return data;
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count) || !numleanopencl_layout_in_bounds(&L, 1, v.count))
        lean_internal_panic("NumLeanOpenCL: copySliceSelf: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(data);
    // Build the program before allocating anything.
    char err[4096], opts[64];
    snprintf(opts, sizeof opts, "-DELEM_BYTES=%zu", eb);
    if (!numleanopencl_get_kernel("layout", opts, "copy_layout", err, sizeof err)) return numleanopencl_panic_msg(data, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(data, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(data, what, e);
    cl_mem mem = numleanopencl_buffer_mem(r);
    e = numleanopencl_layout_copy(&L, eb, mem, mem, err, sizeof err);
    if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(r, err);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "copy_layout kernel", e);
    return r;
}

// `CLBuffer.swapSliceSelfRaw (data : CLBuffer K) (extents : @& Array USize) (off : USize)
// (strides : @& Array USize) (off' : USize) (strides' : @& Array USize)`: exchanges
// `data[off + Σ idx·stride]` and `data[off' + Σ idx·stride']` for every `idx` below `extents`. `data`
// is owned. Both layouts are injective with disjoint ranges (the Lean caller has the proofs), so one
// pass of `swap_layout` (each work item reads its two elements, then writes them exchanged) needs no
// temporary buffer. Buffer ownership, bounds, empty shapes and launch counts as for
// `numleanopencl_buffer_copy_slice_self`.
LEAN_EXPORT lean_obj_res numleanopencl_buffer_swap_slice_self(b_lean_obj_arg n, b_lean_obj_arg inst,
                                                              lean_obj_arg data, b_lean_obj_arg extents,
                                                              size_t off, b_lean_obj_arg strides, size_t off2,
                                                              b_lean_obj_arg strides2) {
    (void)inst;
    numleanopencl_view v;
    numleanopencl_view_of(n, data, &v);
    size_t eb = v.elem_bytes;
    numleanopencl_layout L;
    size_t offs[2] = {off, off2};
    b_lean_obj_arg strs[2] = {strides, strides2};
    numleanopencl_layout_read(&L, extents, 2, offs, strs);
    if (L.total == 0) return data;
    if (!numleanopencl_layout_in_bounds(&L, 0, v.count) || !numleanopencl_layout_in_bounds(&L, 1, v.count))
        lean_internal_panic("NumLeanOpenCL: swapSliceSelf: layout out of bounds");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(data);
    char err[4096], opts[64];
    snprintf(opts, sizeof opts, "-DELEM_BYTES=%zu", eb);
    if (!numleanopencl_get_kernel("layout", opts, "swap_layout", err, sizeof err)) return numleanopencl_panic_msg(data, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(data, &v, 1, &e, &what);
    if (!r) return numleanopencl_panic_cl(data, what, e);
    e = numleanopencl_layout_swap(&L, eb, numleanopencl_buffer_mem(r), err, sizeof err);
    if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(r, err);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "swap_layout kernel", e);
    return r;
}

// ---------------------------------------------------------------------------------------------
// `CLBuffer.copyGather`
// ---------------------------------------------------------------------------------------------

// `CLBuffer.copyGather {m n' width} (src : @& CLBuffer K) (srcMap : @& LookupMap m n') : CLBuffer K`
// (the extern receives `n`, `inst`, `m`, `n'`, `width`, `src`, `table`, all borrowed: a `LookupMap` is
// its `table : USizeArray` at run time, the proofs are erased). The result has `m * width` elements,
// block `b` being block `table[b]` of `src`.
// * `m * width = 0`: the empty buffer object, no OpenCL call (also no init).
// * Otherwise the program is built first, then: the result is 1 allocation of `m * width` elements;
//   the table is uploaded per call with `CL_MEM_COPY_HOST_PTR` (1 allocation, `m * 8` bytes up, no
//   write command, no sync) and released after the launch (safe with pending commands); then one
//   launch of `gather_blocks`. A host-view `src` gets a temporary upload (1 allocation, its bytes up),
//   released after the launch.
// * A `USizeArray` is a packed scalar array of `size_t` or a boxed `Array USize` (see NumLean's
//   `c/scalar_arrays.c`): a packed table of 8-byte entries is uploaded straight from its memory, any
//   other is first packed into a temporary host array of `ulong`.
// * The table entries are trusted to be below `n'` (`LookupMap.table_bound`); `m` and `n' * width` are
//   checked against the table size and the source size (an internal panic if they differ).
// On failure it panics and returns the empty buffer object.
static size_t usize_table_size(b_lean_obj_arg t) {
    return lean_is_sarray(t) ? lean_sarray_size(t) / sizeof(size_t) : lean_array_size(t);
}

LEAN_EXPORT lean_obj_res numleanopencl_buffer_copy_gather(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg m_arg,
                                                          b_lean_obj_arg np_arg, b_lean_obj_arg width_arg,
                                                          b_lean_obj_arg src, b_lean_obj_arg table) {
    (void)inst;
    numleanopencl_view vs;
    numleanopencl_view_of(n, src, &vs);
    size_t eb = vs.elem_bytes;
#define GATHER_EMPTY() numleanopencl_buffer_box(NULL, eb, 0, 0)
    size_t m = usize_table_size(table);
    if (!lean_is_scalar(m_arg) || lean_unbox(m_arg) != m) lean_internal_panic("NumLeanOpenCL: copyGather: table size differs from m");
    if (m == 0) return GATHER_EMPTY();
    // `m > 0`: the width and `n' * width` must be scalars.
    if (!lean_is_scalar(width_arg) || !lean_is_scalar(np_arg)) lean_internal_panic("NumLeanOpenCL: copyGather: size overflows");
    size_t width = lean_unbox(width_arg), np = lean_unbox(np_arg), total, need;
    if (__builtin_mul_overflow(np, width, &need) || need != vs.count) lean_internal_panic("NumLeanOpenCL: copyGather: source size differs from n' * width");
    if (width == 0) return GATHER_EMPTY();
    if (__builtin_mul_overflow(m, width, &total) || total > SIZE_MAX / eb) lean_internal_panic("NumLeanOpenCL: copyGather: result size overflows");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(GATHER_EMPTY());
    // Build the program before allocating anything.
    char err[4096], opts[64];
    snprintf(opts, sizeof opts, "-DELEM_BYTES=%zu", eb);
    numleanopencl_kernel* k = numleanopencl_get_kernel("layout", opts, "gather_blocks", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(GATHER_EMPTY(), err);
    cl_int e;
    cl_mem smem;
    e = numleanopencl_view_device_mem(&vs, &smem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(GATHER_EMPTY(), "clCreateBuffer", e);
    // The table as `ulong`s on the device.
    cl_ulong* packed = NULL;
    const void* host_table;
    if (lean_is_sarray(table) && sizeof(size_t) == sizeof(cl_ulong)) {
        host_table = lean_sarray_cptr(table);
    } else {
        packed = (cl_ulong*)malloc(m * sizeof(cl_ulong));
        if (!packed) {
            numleanopencl_view_release(&vs);
            lean_internal_panic_out_of_memory();
        }
        for (size_t i = 0; i < m; i++)
            packed[i] = lean_is_sarray(table) ? (cl_ulong)((const size_t*)lean_sarray_cptr(table))[i]
                                              : (cl_ulong)usize_at(table, i);
        host_table = packed;
    }
    size_t table_bytes = m * sizeof(cl_ulong);
    cl_mem tmem = numleanopencl_alloc(table_bytes, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (void*)host_table, &e);
    free(packed);
    if (!tmem) {
        numleanopencl_view_release(&vs);
        return numleanopencl_panic_cl(GATHER_EMPTY(), "clCreateBuffer", e);
    }
    numleanopencl_count_bytes_up(table_bytes);
    size_t bytes = total * eb;
    cl_mem dmem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE, NULL, &e);
    if (!dmem) {
        clReleaseMemObject(tmem);
        numleanopencl_view_release(&vs);
        return numleanopencl_panic_cl(GATHER_EMPTY(), "clCreateBuffer", e);
    }
    cl_ulong w = (cl_ulong)width, tot = (cl_ulong)total;
    numleanopencl_arg args[5] = {
        {sizeof smem, &smem}, {sizeof dmem, &dmem}, {sizeof tmem, &tmem}, {sizeof w, &w}, {sizeof tot, &tot},
    };
    size_t global = total;
    e = numleanopencl_launch(k, 5, args, 1, &global, NULL);
    clReleaseMemObject(tmem);
    numleanopencl_view_release(&vs);
    if (e != CL_SUCCESS) {
        clReleaseMemObject(dmem);
        return numleanopencl_panic_cl(GATHER_EMPTY(), "gather_blocks kernel", e);
    }
    return numleanopencl_buffer_box(dmem, eb, total, bytes);
}
#undef GATHER_EMPTY
