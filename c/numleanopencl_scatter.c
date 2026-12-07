/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// `tensorScatterAdd` (design rules 5 and 8): the extern of `NumLeanOpenCL/Data/Ring/Scatter.lean`, kernels in
// `opencl/scatter.cl`. The logical body is NumLean's ordered fold `Vector.tensorScatterAdd`:
// `dst[dstMap i] := dst[dstMap i] + src[srcMap i]` for `i` in row-major order of the shape, the destination
// layout possibly non-injective. No atomics:
// * an injective destination (sufficient test below): one elementwise launch;
// * otherwise the CSR by destination is built on the host (a counting sort, stable in the row-major order of
//   the logical index), uploaded, and one work item per touched destination adds its sources in that order.
#include "numleanopencl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The element size of the scalar kind, checked against the buffer's.
static size_t scatter_check_elem(uint32_t kind, const numleanopencl_view* v, const char** opts) {
    size_t eb;
    *opts = numleanopencl_ring_options(kind, &eb);
    if (v->elem_bytes != eb) lean_internal_panic("NumLeanOpenCL: tensorScatterAdd: the element size does not match the scalar kind");
    return eb;
}

int numleanopencl_layout_injective(const numleanopencl_layout* L, size_t l) {
    size_t r = L->rank;
    size_t ext[NUMLEANOPENCL_LAYOUT_AXES], str[NUMLEANOPENCL_LAYOUT_AXES];
    for (size_t d = 0; d < r; d++) {
        if (L->str[l][d] == 0) return 0;  // every kept axis has extent >= 2
        // insertion sort by stride
        size_t k = d;
        while (k > 0 && str[k - 1] > L->str[l][d]) {
            str[k] = str[k - 1];
            ext[k] = ext[k - 1];
            k--;
        }
        str[k] = L->str[l][d];
        ext[k] = L->ext[d];
    }
    // The largest offset reachable with the axes below `k` must stay below the stride of axis `k`.
    size_t reach = 0;
    for (size_t k = 0; k < r; k++) {
        if (k > 0 && str[k] <= reach) return 0;
        size_t p;
        if (__builtin_mul_overflow(ext[k] - 1, str[k], &p) || __builtin_add_overflow(reach, p, &reach)) return 0;
    }
    return 1;
}

// The CSR by destination of the two-layout descriptor `L` (layout 0 the source, 1 the destination; `total >
// 0`), for a destination buffer of `m` elements: `dests[w]` the touched destinations in increasing order,
// `starts[w] .. starts[w+1]` the range of destination `w` in `offs`, `offs` the source element offsets in the
// row-major order of the logical index (stable). O(total + m) host work, no OpenCL call. Returns 0 when out of
// memory.
static int scatter_csr_build(const numleanopencl_layout* L, size_t m, cl_ulong** dests_out, cl_ulong** starts_out,
                             cl_ulong** offs_out, size_t* ndest_out) {
    size_t total = L->total, r = L->rank;
    cl_ulong* sofs = malloc(total * sizeof(cl_ulong));
    size_t* dofs = malloc(total * sizeof(size_t));
    size_t* cnt = calloc(m, sizeof(size_t));
    cl_ulong* offs = malloc(total * sizeof(cl_ulong));
    if (!sofs || !dofs || !cnt || !offs) {
        free(sofs), free(dofs), free(cnt), free(offs);
        return 0;
    }
    // The offsets of every index in row-major order (an odometer, the last axis fastest).
    size_t idx[NUMLEANOPENCL_LAYOUT_AXES] = {0};
    size_t s = L->off[0], d = L->off[1];
    for (size_t t = 0; t < total; t++) {
        sofs[t] = (cl_ulong)s;
        dofs[t] = d;
        cnt[d]++;
        size_t a = r;
        while (a > 0) {
            a--;
            if (++idx[a] < L->ext[a]) {
                s += L->str[0][a];
                d += L->str[1][a];
                break;
            }
            s -= (L->ext[a] - 1) * L->str[0][a];
            d -= (L->ext[a] - 1) * L->str[1][a];
            idx[a] = 0;
        }
    }
    size_t ndest = 0;
    for (size_t x = 0; x < m; x++)
        if (cnt[x]) ndest++;
    cl_ulong* dests = malloc((ndest ? ndest : 1) * sizeof(cl_ulong));
    cl_ulong* starts = malloc((ndest + 1) * sizeof(cl_ulong));
    if (!dests || !starts) {
        free(sofs), free(dofs), free(cnt), free(offs), free(dests), free(starts);
        return 0;
    }
    // `cnt[x]` becomes the cursor of destination `x` into `offs`.
    size_t w = 0, start = 0;
    for (size_t x = 0; x < m; x++) {
        if (!cnt[x]) continue;
        dests[w] = (cl_ulong)x;
        starts[w] = (cl_ulong)start;
        size_t c = cnt[x];
        cnt[x] = start;
        start += c;
        w++;
    }
    starts[ndest] = (cl_ulong)start;
    for (size_t t = 0; t < total; t++) offs[cnt[dofs[t]]++] = sofs[t];
    free(sofs), free(dofs), free(cnt);
    *dests_out = dests;
    *starts_out = starts;
    *offs_out = offs;
    *ndest_out = ndest;
    return 1;
}

// A read-only device copy of `bytes` host bytes (`CL_MEM_COPY_HOST_PTR`: no write command, no sync), counted as
// 1 allocation and the bytes up.
static cl_mem scatter_upload(const void* host, size_t bytes, cl_int* e) {
    cl_mem mem = numleanopencl_alloc(bytes, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (void*)host, e);
    if (mem) numleanopencl_count_bytes_up(bytes);
    return mem;
}

// `CLScalar.tensorScatterAddRaw (kind : UInt32) (src : @& CLBuffer K) (dst : CLBuffer K) (extents : @& Array
// USize) (srcOff : USize) (srcStrides : @& Array USize) (dstOff : USize) (dstStrides : @& Array USize)`:
// `dst[dstOff + Σ i·dstStride] := dst[…] + src[srcOff + Σ i·srcStride]` for `i` below `extents` in row-major
// order (NumLean's ordered fold), `src` borrowed, `dst` owned.
// * No index: `dst`, no OpenCL call. Both layouts must stay in their buffers (an internal panic otherwise).
// * `dst` an exclusive buffer object other than `src`: written in place; shared (also `src` and `dst` the same
//   object, so that `src` stays the original as in the spec): copied on the device first (1 allocation); a host
//   view: uploaded. A host-view `src` is uploaded to a temporary.
// * Injective destination (`numleanopencl_layout_injective` on the normalised layout): `scatter_injective`,
//   `numleanopencl_layout_launches` launches, nothing uploaded.
// * Otherwise the CSR is built on the host and uploaded as three `ulong` arrays (`dests`, `starts`, `offs`: 3
//   allocations, `8·(2·ndest + 1 + total)` bytes up, released after the launch), then one launch of
//   `scatter_csr` with one work item per touched destination. No sync in either path.
LEAN_EXPORT lean_obj_res numleanopencl_ring_scatter_add(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                        b_lean_obj_arg src, lean_obj_arg dst, b_lean_obj_arg extents,
                                                        size_t src_off, b_lean_obj_arg src_strides, size_t dst_off,
                                                        b_lean_obj_arg dst_strides) {
    (void)inst;
    numleanopencl_view vs, vd;
    numleanopencl_view_of(n, src, &vs);
    numleanopencl_view_of(n, dst, &vd);
    const char* opts;
    size_t eb = scatter_check_elem(kind, &vd, &opts);
    numleanopencl_layout L;
    size_t offs2[2] = {src_off, dst_off};
    b_lean_obj_arg strs[2] = {src_strides, dst_strides};
    numleanopencl_layout_read(&L, extents, 2, offs2, strs);
    if (L.total == 0) return dst;
    if (!numleanopencl_layout_in_bounds(&L, 0, vs.count) || !numleanopencl_layout_in_bounds(&L, 1, vd.count))
        lean_internal_panic("NumLeanOpenCL: tensorScatterAdd: layout out of bounds");
    int injective = numleanopencl_layout_injective(&L, 1);
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(dst);
    // Build the program before allocating anything.
    char err[4096];
    numleanopencl_kernel* k =
        numleanopencl_get_kernel("scatter", opts, injective ? "scatter_injective" : "scatter_csr", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(dst, err);
    // The CSR on the host first (no OpenCL call).
    cl_ulong *dests = NULL, *starts = NULL, *offs = NULL;
    size_t ndest = 0;
    if (!injective && !scatter_csr_build(&L, vd.count, &dests, &starts, &offs, &ndest)) lean_internal_panic_out_of_memory();
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(dst, &vd, src != dst, &e, &what);
    if (!r) {
        free(dests), free(starts), free(offs);
        return numleanopencl_panic_cl(dst, what, e);
    }
    cl_mem smem, dmem = numleanopencl_buffer_mem(r);
    e = numleanopencl_view_device_mem(&vs, &smem);
    if (e != CL_SUCCESS) {
        free(dests), free(starts), free(offs);
        return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    }
    if (injective) {
        cl_mem mems[2] = {smem, dmem};
        e = numleanopencl_ring_launch(&L, k, mems, NULL, 0);
        what = "scatter_injective kernel";
    } else {
        cl_mem dm = NULL, sm = NULL, om = NULL;
        what = "clCreateBuffer";
        dm = scatter_upload(dests, ndest * sizeof(cl_ulong), &e);
        if (dm) sm = scatter_upload(starts, (ndest + 1) * sizeof(cl_ulong), &e);
        if (sm) om = scatter_upload(offs, L.total * sizeof(cl_ulong), &e);
        if (om) {
            cl_ulong nd = (cl_ulong)ndest;
            numleanopencl_arg args[6] = {
                {sizeof smem, &smem}, {sizeof dmem, &dmem}, {sizeof dm, &dm},
                {sizeof sm, &sm},     {sizeof om, &om},     {sizeof nd, &nd},
            };
            size_t global = ndest, local = 0;
            if (numleanopencl_local_size_cap() > 0) {
                local = numleanopencl_local_size(k, numleanopencl_local_size_cap());
                global = (global + local - 1) / local * local;
            }
            e = numleanopencl_launch(k, 6, args, 1, &global, local ? &local : NULL);
            what = "scatter_csr kernel";
        }
        // Released after the enqueue (safe with pending commands).
        if (dm) numleanopencl_release_mem(dm);
        if (sm) numleanopencl_release_mem(sm);
        if (om) numleanopencl_release_mem(om);
        free(dests), free(starts), free(offs);
    }
    numleanopencl_view_release(&vs);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, what, e);
    return r;
}
