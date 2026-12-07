/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Device-resident lookup maps (`NumLeanOpenCL/Data/CLTensor/Lookup.lean`): `CLLookupMap m n` at run time.
//
// A `LookupMap m n` is, at run time, its table, an `IndexArray m` (`NumLean/Storage/IndexArray.lean`); `ofHost` takes
// its entries as a `ByteArray` of `m` little-endian `UInt64`s, all below `n`, and `toHost` builds the storage `u64`.
// `CLLookupMap.ofHost` uploads it once, together with the CSR by destination that a table-driven scatter-add
// needs: the touched destinations `dests` (increasing), `starts` (`ndest + 1` offsets) and `offs` (the source
// indices of each destination, increasing: a stable sort of `(table[i], i)`). Gathers (`gather_blocks` of
// `opencl/layout.cl`) and scatter-adds (`scatter_csr` of `opencl/scatter.cl`) then run without uploading
// anything. The object owns its four `cl_mem`s and releases them (through the pool) when Lean frees it.
#include "numleanopencl.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t m, n;          // entries, and the bound of the entries
    size_t ndest;         // touched destinations
    cl_mem table;         // m ulongs (NULL when m == 0)
    cl_mem dests, starts, offs;  // the CSR (NULL when m == 0)
} lookup_map;

static void lookup_finalize(void* p) {
    lookup_map* t = (lookup_map*)p;
    numleanopencl_release_mem(t->table);
    numleanopencl_release_mem(t->dests);
    numleanopencl_release_mem(t->starts);
    numleanopencl_release_mem(t->offs);
    free(t);
}

static void lookup_foreach(void* p, b_lean_obj_arg f) {
    (void)p;
    (void)f;
}

static lean_external_class* g_lookup_class = NULL;
static pthread_once_t g_lookup_once = PTHREAD_ONCE_INIT;
static void lookup_register(void) { g_lookup_class = lean_register_external_class(lookup_finalize, lookup_foreach); }

static lookup_map* lookup_of(b_lean_obj_arg o) {
    pthread_once(&g_lookup_once, lookup_register);
    if (!lean_is_external(o) || lean_get_external_class(o) != g_lookup_class)
        lean_internal_panic("NumLeanOpenCL: a CLLookupMap is not a lookup map object");
    return (lookup_map*)lean_get_external_data(o);
}

static lean_obj_res lookup_box(lookup_map* t) {
    pthread_once(&g_lookup_once, lookup_register);
    return lean_alloc_external(g_lookup_class, t);
}

static size_t nat_arg(b_lean_obj_arg x, const char* what) {
    if (!lean_is_scalar(x)) {
        char msg[128];
        snprintf(msg, sizeof msg, "NumLeanOpenCL: CLLookupMap: %s is too large", what);
        lean_internal_panic(msg);
    }
    return lean_unbox(x);
}

typedef struct {
    cl_ulong dest, src;
} pair;

static int pair_cmp(const void* a, const void* b) {
    const pair* p = a;
    const pair* q = b;
    if (p->dest != q->dest) return p->dest < q->dest ? -1 : 1;
    return p->src < q->src ? -1 : p->src > q->src;
}

// A device copy of host bytes, counted as 1 allocation and the bytes up.
static cl_mem lookup_upload(const void* host, size_t bytes, cl_int* e) {
    cl_mem mem = numleanopencl_alloc(bytes, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (void*)host, e);
    if (mem) numleanopencl_count_bytes_up(bytes);
    return mem;
}

// `CLLookupMap.ofHost {m n : @& Nat} (map : @& LookupMap m n) : CLLookupMap m n`: the table and its CSR by
// destination on the device (4 allocations and `8·(2m + 2·ndest + 1)` bytes up, no sync). `m = 0`: no OpenCL
// call. Errors panic and return an empty map object.
LEAN_EXPORT lean_obj_res numleanopencl_lookup_of_host(b_lean_obj_arg m_arg, b_lean_obj_arg n_arg, b_lean_obj_arg map,
                                                       b_lean_obj_arg table) {
    (void)map;  // the table is passed as 64-bit words (`IndexArray.toBuffer64Wrapping` of the map's table)
    lookup_map* t = calloc(1, sizeof *t);
    if (!t) lean_internal_panic_out_of_memory();
    size_t m = nat_arg(m_arg, "m");
    if (lean_sarray_size(table) != m * sizeof(cl_ulong))
        lean_internal_panic("NumLeanOpenCL: CLLookupMap.ofHost: the table size differs from m");
    t->m = m;
    t->n = lean_is_scalar(n_arg) ? lean_unbox(n_arg) : SIZE_MAX;
    lean_object* r = lookup_box(t);
    if (m == 0) return r;
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(r);
    const cl_ulong* tab = (const cl_ulong*)lean_sarray_cptr(table);
    pair* ps = malloc(m * sizeof *ps);
    cl_ulong* offs = malloc(m * sizeof *offs);
    cl_ulong* dests = malloc(m * sizeof *dests);
    cl_ulong* starts = malloc((m + 1) * sizeof *starts);
    if (!ps || !offs || !dests || !starts) lean_internal_panic_out_of_memory();
    for (size_t i = 0; i < m; i++) {
        ps[i].dest = tab[i];
        ps[i].src = i;
    }
    qsort(ps, m, sizeof *ps, pair_cmp);
    size_t nd = 0;
    for (size_t k = 0; k < m; k++) {
        if (k == 0 || ps[k].dest != ps[k - 1].dest) {
            dests[nd] = ps[k].dest;
            starts[nd] = k;
            nd++;
        }
        offs[k] = ps[k].src;
    }
    starts[nd] = m;
    t->ndest = nd;
    cl_int e = CL_SUCCESS;
    t->table = lookup_upload(tab, m * sizeof(cl_ulong), &e);
    if (t->table) t->offs = lookup_upload(offs, m * sizeof(cl_ulong), &e);
    if (t->offs) t->dests = lookup_upload(dests, nd * sizeof(cl_ulong), &e);
    if (t->dests) t->starts = lookup_upload(starts, (nd + 1) * sizeof(cl_ulong), &e);
    free(ps), free(offs), free(dests), free(starts);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "CLLookupMap.ofHost", e);
    return r;
}

// `CLLookupMap.toHost {m n : @& Nat} (map : @& CLLookupMap m n) : LookupMap m n`: the table read back (1 sync,
// `8m` bytes down); at run time a `LookupMap` is its table `ByteArray`.
LEAN_EXPORT lean_obj_res numleanopencl_lookup_to_host(b_lean_obj_arg m_arg, b_lean_obj_arg n_arg, b_lean_obj_arg o) {
    (void)m_arg;
    (void)n_arg;
    lookup_map* t = lookup_of(o);
    lean_object* words = lean_alloc_sarray(1, t->m * sizeof(cl_ulong), t->m * sizeof(cl_ulong));
    // a `LookupMap` is its table (the bound is a proof), an `IndexArray`: the storage `u64 words` (constructor 1 of
    // `IndexArray.Storage`, one object field; the size is a proof)
    lean_object* r = lean_alloc_ctor(1, 1, 0);
    lean_ctor_set(r, 0, words);
    if (t->m == 0) return r;
    cl_int e;
    NUMLEANOPENCL_ENQUEUE(e, clEnqueueReadBuffer(numleanopencl_queue(), t->table, CL_TRUE, 0, t->m * sizeof(cl_ulong),
                                                 lean_sarray_cptr(words), 0, NULL, NULL));
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "CLLookupMap.toHost", e);
    numleanopencl_count_host_sync();
    numleanopencl_count_bytes_down(t->m * sizeof(cl_ulong));
    return r;
}

// `CLBuffer.copyGatherDev {e : @& Nat} [ByteRepr K e] {m n' width : @& Nat} (src : @& CLBuffer K)
// (map : @& CLLookupMap m n') h : CLBuffer K`: `copyGather` with the resident table (1 allocation, 1 launch of
// `gather_blocks`, nothing up, no sync).
LEAN_EXPORT lean_obj_res numleanopencl_lookup_copy_gather(b_lean_obj_arg n, b_lean_obj_arg inst, b_lean_obj_arg m_arg,
                                                          b_lean_obj_arg np_arg, b_lean_obj_arg width_arg,
                                                          b_lean_obj_arg src, b_lean_obj_arg map) {
    (void)inst;
    (void)m_arg;
    numleanopencl_view vs;
    numleanopencl_view_of(n, src, &vs);
    size_t eb = vs.elem_bytes;
    lookup_map* t = lookup_of(map);
    size_t m = t->m;
    if (m == 0) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    size_t width = nat_arg(width_arg, "width"), np = nat_arg(np_arg, "n'"), need, total;
    if (__builtin_mul_overflow(np, width, &need) || need != vs.count)
        lean_internal_panic("NumLeanOpenCL: CLTensor.gather: source size differs from n' * width");
    if (width == 0) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    if (__builtin_mul_overflow(m, width, &total) || total > SIZE_MAX / eb)
        lean_internal_panic("NumLeanOpenCL: CLTensor.gather: result size overflows");
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(numleanopencl_buffer_box(NULL, eb, 0, 0));
    char err[4096], opts[64];
    snprintf(opts, sizeof opts, "-DELEM_BYTES=%zu", eb);
    numleanopencl_kernel* k = numleanopencl_get_kernel("layout", opts, "gather_blocks", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(numleanopencl_buffer_box(NULL, eb, 0, 0), err);
    cl_int e;
    cl_mem smem;
    e = numleanopencl_view_device_mem(&vs, &smem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(numleanopencl_buffer_box(NULL, eb, 0, 0), "clCreateBuffer", e);
    size_t bytes = total * eb;
    cl_mem dmem = numleanopencl_alloc(bytes, CL_MEM_READ_WRITE, NULL, &e);
    if (!dmem) {
        numleanopencl_view_release(&vs);
        return numleanopencl_panic_cl(numleanopencl_buffer_box(NULL, eb, 0, 0), "clCreateBuffer", e);
    }
    cl_mem tmem = t->table;
    cl_ulong w = (cl_ulong)width, tot = (cl_ulong)total;
    numleanopencl_arg args[5] = {
        {sizeof smem, &smem}, {sizeof dmem, &dmem}, {sizeof tmem, &tmem}, {sizeof w, &w}, {sizeof tot, &tot},
    };
    size_t global = numleanopencl_round_global(total);  // `gather_blocks` returns beyond `total`
    e = numleanopencl_launch(k, 5, args, 1, &global, NULL);
    numleanopencl_view_release(&vs);
    if (e != CL_SUCCESS) {
        numleanopencl_release_mem(dmem);
        return numleanopencl_panic_cl(numleanopencl_buffer_box(NULL, eb, 0, 0), "gather_blocks kernel", e);
    }
    return numleanopencl_buffer_box(dmem, eb, total, bytes);
}

// `CLTensor.scatterAddRaw (kind : UInt32) {m n : @& Nat} (map : @& CLLookupMap m n) (src : @& CLBuffer K)
// (dst : CLBuffer K) : CLBuffer K`: `dst[table[i]] := dst[table[i]] + src[i]` for `i = 0, 1, …, m - 1` in order
// (per destination, the sources in increasing `i`: the CSR of the map). `dst` owned: in place when exclusive and
// not `src`, else a device copy (1 allocation). 1 launch of `scatter_csr`, nothing up, no sync.
LEAN_EXPORT lean_obj_res numleanopencl_lookup_scatter_add(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                          b_lean_obj_arg m_arg, b_lean_obj_arg np_arg,
                                                          b_lean_obj_arg map, b_lean_obj_arg src, lean_obj_arg dst) {
    (void)inst;
    (void)m_arg;
    (void)np_arg;
    numleanopencl_view vs, vd;
    numleanopencl_view_of(n, src, &vs);
    numleanopencl_view_of(n, dst, &vd);
    size_t eb;
    const char* opts = numleanopencl_ring_options(kind, &eb);
    if (vd.elem_bytes != eb) lean_internal_panic("NumLeanOpenCL: CLTensor.scatterAdd: the element size does not match");
    lookup_map* t = lookup_of(map);
    if (vs.count != t->m || (t->m > 0 && vd.count != t->n))
        lean_internal_panic("NumLeanOpenCL: CLTensor.scatterAdd: the tensor sizes do not match the map");
    if (t->m == 0) return dst;
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(dst);
    char err[4096];
    numleanopencl_kernel* k = numleanopencl_get_kernel("scatter", opts, "scatter_csr", err, sizeof err);
    if (!k) return numleanopencl_panic_msg(dst, err);
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(dst, &vd, dst != src, &e, &what);
    if (!r) return numleanopencl_panic_cl(dst, what, e);
    cl_mem smem;
    e = numleanopencl_view_device_mem(&vs, &smem);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "clCreateBuffer", e);
    cl_mem dmem = numleanopencl_buffer_mem(r);
    cl_ulong nd = (cl_ulong)t->ndest;
    numleanopencl_arg args[6] = {
        {sizeof smem, &smem},       {sizeof dmem, &dmem}, {sizeof t->dests, &t->dests},
        {sizeof t->starts, &t->starts}, {sizeof t->offs, &t->offs}, {sizeof nd, &nd},
    };
    size_t global = numleanopencl_round_global(t->ndest);  // `scatter_csr` returns beyond `ndest`
    e = numleanopencl_launch(k, 6, args, 1, &global, NULL);
    numleanopencl_view_release(&vs);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, "scatter_csr kernel", e);
    return r;
}
