/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// `tensorGemm` (design rules 2, 5 and 8): the extern of `NumLeanOpenCL/Data/Ring/Gemm.lean`, kernel
// `gemm_tiled` of `opencl/gemm.cl`. The logical body is NumLean's generic `ArrayType.tensorGemm`: every
// output accumulates `A[i, k] * B[k, j]` over `k` in index order from `0`, then `alpha * acc + beta * C`.
#include <string.h>
#include "numleanopencl.h"

#include <stdio.h>

// The element size of the scalar kind, checked against the buffer's.
static size_t gemm_check_elem(uint32_t kind, const numleanopencl_view* v, const char** opts) {
    size_t eb;
    *opts = numleanopencl_ring_options(kind, &eb);
    if (v->elem_bytes != eb) lean_internal_panic("NumLeanOpenCL: tensorGemm: the element size does not match the scalar kind");
    return eb;
}

// The largest element offset of layout `l` of `G` relative to its (zero) offset, in `*hi`; 0 on overflow.
static int gemm_max_offset(const numleanopencl_layout* G, size_t l, size_t* hi) {
    size_t h = 0;
    for (size_t d = 0; d < G->rank; d++) {
        size_t p;
        if (__builtin_mul_overflow(G->ext[d] - 1, G->str[l][d], &p) || __builtin_add_overflow(h, p, &h)) return 0;
    }
    *hi = h;
    return 1;
}

// Whether `off + max(G0, l0) + max(G1, l1) + max(G2, l2) < count` (`G0` the batch group, maybe of rank 0).
static int gemm_in_bounds(size_t off, const numleanopencl_layout* G0, size_t l0, const numleanopencl_layout* G1,
                          size_t l1, const numleanopencl_layout* G2, size_t l2, size_t count) {
    size_t h0, h1, h2, h;
    if (!gemm_max_offset(G0, l0, &h0) || !gemm_max_offset(G1, l1, &h1) || !gemm_max_offset(G2, l2, &h2)) return 0;
    if (__builtin_add_overflow(off, h0, &h) || __builtin_add_overflow(h, h1, &h) || __builtin_add_overflow(h, h2, &h))
        return 0;
    return h < count;
}

// The kernel with the largest tile size `TS ≤ NUMLEANOPENCL_GEMM_TS` (a power of two) whose `TS×TS`
// work-group the device, the kernel and the test cap allow. The result does not depend on `TS`.
static numleanopencl_kernel* gemm_kernel(const char* opts, size_t* ts, char* err, size_t errlen) {
    const numleanopencl_runtime* rt = numleanopencl_rt();
    size_t maxwg = rt ? rt->max_work_group_size : 1;
    size_t cap = numleanopencl_local_size_cap();
    if (cap > 0 && cap < maxwg) maxwg = cap;
    size_t t = NUMLEANOPENCL_GEMM_TS;
    while (t > 1 && t * t > maxwg) t /= 2;
    for (;;) {
        char o[384];
        snprintf(o, sizeof o, "%s -DTS=%zu", opts, t);
        numleanopencl_kernel* k = numleanopencl_get_kernel("gemm", o, "gemm_tiled", err, errlen);
        if (!k) return NULL;
        if (t == 1 || numleanopencl_local_size(k, t * t) >= t * t) {
            *ts = t;
            return k;
        }
        t /= 2;
    }
}

// Split-K: the slices of `k` for an `I × J` output with `K` terms (`gemm_splitk_partial`), a function of the shape
// only (so the order of the additions is the same on every device): when the output has fewer than GEMM_SPLITK_TILES
// tiles of 16×16, enough slices for about 256 work-groups, each of at least GEMM_SPLITK_MIN_K terms, at most 64.
#define GEMM_SPLITK_TILES 64
#define GEMM_SPLITK_MIN_K 1024
static size_t gemm_splitk(size_t I, size_t J, size_t K) {
    size_t tiles = ((I + 15) / 16) * ((J + 15) / 16);
    if (tiles == 0 || tiles >= GEMM_SPLITK_TILES) return 1;
    size_t s = (256 + tiles - 1) / tiles;
    if (s > 64) s = 64;
    if (s > K / GEMM_SPLITK_MIN_K) s = K / GEMM_SPLITK_MIN_K;
    return s > 1 ? s : 1;
}

// A configuration of `gemm_reg` (`opencl/gemm.cl`): the output tile `bm × bn` of a work-group of
// `(bn/tn) × (bm/tm)` work items, `bk` values of `k` per local-memory slice.
typedef struct {
    unsigned bm, bn, bk, tm, tn;
} gemm_reg_cfg;

// Configurations that failed to build or cannot run with their work-group size on this device (per kind and
// configuration index): not retried.
static _Atomic int g_reg_unusable[4][2];

// The register-blocked kernel for an `I × J` output, or NULL for `gemm_tiled`. Only on GPUs, without the test
// cap, for `Float32` (when `gemm_rg` cannot be used) and `Complex32` (on consumer GPUs double precision runs at a small fraction of the
// single-precision rate and `gemm_tiled` already reaches it), and only when the tile leaves enough work-groups
// to fill about half the compute units (measured on an RTX 5070 Ti: the large tile wins from about 768², the
// medium one from about 384²). The bits are those of `gemm_tiled`; only the speed depends on the choice.
static numleanopencl_kernel* gemm_reg_kernel(uint32_t kind, const char* opts, size_t I, size_t J,
                                             gemm_reg_cfg* out) {
    const numleanopencl_runtime* rt = numleanopencl_rt();
    if (!rt || !rt->is_gpu || numleanopencl_local_size_cap() > 0) return NULL;
    static const gemm_reg_cfg f32_cfgs[] = {{128, 128, 16, 8, 8}, {64, 64, 16, 4, 4}};
    static const gemm_reg_cfg c32_cfgs[] = {{64, 128, 16, 4, 8}};
    const gemm_reg_cfg* cfgs;
    size_t ncfg;
    if (kind == NUMLEANOPENCL_RING_FLOAT32) {
        cfgs = f32_cfgs;
        ncfg = sizeof f32_cfgs / sizeof *f32_cfgs;
    } else if (kind == NUMLEANOPENCL_RING_COMPLEX32) {
        cfgs = c32_cfgs;
        ncfg = sizeof c32_cfgs / sizeof *c32_cfgs;
    } else {
        return NULL;
    }
    size_t want_groups = rt->compute_units > 1 ? rt->compute_units / 2 : 1;
    for (size_t c = 0; c < ncfg; c++) {
        const gemm_reg_cfg* g = &cfgs[c];
        size_t groups = ((I + g->bm - 1) / g->bm) * ((J + g->bn - 1) / g->bn);
        if (groups < want_groups) continue;
        size_t wg = (size_t)(g->bn / g->tn) * (g->bm / g->tm);
        if (wg > rt->max_work_group_size || atomic_load_explicit(&g_reg_unusable[kind][c], memory_order_relaxed)) continue;
        char o[384], err[4096];
        snprintf(o, sizeof o, "%s -DTS=16 -DBM=%u -DBN=%u -DBK=%u -DTM=%u -DTN=%u", opts, g->bm, g->bn, g->bk, g->tm,
                 g->tn);
        // A device that cannot build or run it falls back to `gemm_tiled` (no error).
        numleanopencl_kernel* k = numleanopencl_get_kernel("gemm", o, "gemm_reg", err, sizeof err);
        if (!k || numleanopencl_local_size(k, wg) < wg) {
            atomic_store_explicit(&g_reg_unusable[kind][c], 1, memory_order_relaxed);
            continue;
        }
        *out = *g;
        return k;
    }
    return NULL;
}

// `gemm_rc` (`opencl/gemm.cl`): `gemm_reg`'s tiling with vector loads and the next tile prefetched, for `Float32`
// operands with unit stride along `k` (A) and `j` (B), 16-byte aligned rows, dimensions multiples of the tile and 32-bit
// offsets (`rc_ok`, decided by the caller). Work-groups of 128 (two to four resident per compute unit at 127-128
// registers); the tile per mode measured on an RTX 5070 Ti. The bits are those of `gemm_tiled`.
static _Atomic int g_rc_unusable[2];

static numleanopencl_kernel* gemm_rc_kernel(uint32_t kind, const char* opts, size_t I, size_t J, size_t Kn,
                                            gemm_reg_cfg* out) {
    const numleanopencl_runtime* rt = numleanopencl_rt();
    if (!rt || !rt->is_gpu || numleanopencl_local_size_cap() > 0 || kind != NUMLEANOPENCL_RING_FLOAT32) return NULL;
    static const gemm_reg_cfg cfgs[] = {{64, 128, 8, 8, 8}, {128, 64, 16, 8, 8}};
    int fma = strstr(opts, "USE_FMA") != NULL;
    size_t want_groups = rt->compute_units > 1 ? rt->compute_units / 2 : 1;
    for (size_t c = fma ? 0 : 1; c < (fma ? 1u : 2u); c++) {
        const gemm_reg_cfg* g = &cfgs[c];
        if (Kn == 0 || I % g->bm || J % g->bn || Kn % g->bk) continue;
        if ((I / g->bm) * (J / g->bn) < want_groups) continue;
        size_t wg = (size_t)(g->bn / g->tn) * (g->bm / g->tm);
        if (wg > rt->max_work_group_size || atomic_load_explicit(&g_rc_unusable[c], memory_order_relaxed)) continue;
        char o[384], err[4096];
        snprintf(o, sizeof o, "%s -DTS=16 -DRC=1 -DBM=%u -DBN=%u -DBK=%u -DTM=%u -DTN=%u", opts, g->bm, g->bn, g->bk,
                 g->tm, g->tn);
        numleanopencl_kernel* k = numleanopencl_get_kernel("gemm", o, "gemm_rc", err, sizeof err);
        if (!k || numleanopencl_local_size(k, wg) < wg) {
            atomic_store_explicit(&g_rc_unusable[c], 1, memory_order_relaxed);
            continue;
        }
        *out = *g;
        return k;
    }
    return NULL;
}

// `gemm_rg` (`opencl/gemm.cl`): gemm_rc's pipeline with scalar loads, for `Float32` operands of any shape and strides
// (32-bit indices: decided by the caller). The tile: the first of 128 × 128, 64 × 128, 64 × 64 (BK = 16, 8 × 8 per work
// item) whose work-groups fill about half the compute units, else 64 × 64 (measured on an RTX 5070 Ti from 200² to
// 4095², exact and fused: 1.3-2.5x gemm_reg's best tile). The bits are those of `gemm_tiled`.
static _Atomic int g_rg_unusable[3];

static numleanopencl_kernel* gemm_rg_kernel(uint32_t kind, const char* opts, size_t I, size_t J, gemm_reg_cfg* out) {
    const numleanopencl_runtime* rt = numleanopencl_rt();
    if (!rt || !rt->is_gpu || numleanopencl_local_size_cap() > 0 || kind != NUMLEANOPENCL_RING_FLOAT32) return NULL;
    static const gemm_reg_cfg cfgs[] = {{128, 128, 16, 8, 8}, {64, 128, 16, 8, 8}, {64, 64, 16, 8, 8}};
    const size_t ncfg = sizeof cfgs / sizeof *cfgs;
    size_t want_groups = rt->compute_units > 1 ? rt->compute_units / 2 : 1;
    size_t first = ncfg - 1;
    for (size_t c = 0; c < ncfg; c++)
        if (((I + cfgs[c].bm - 1) / cfgs[c].bm) * ((J + cfgs[c].bn - 1) / cfgs[c].bn) >= want_groups) {
            first = c;
            break;
        }
    for (size_t c = first; c < ncfg; c++) {
        const gemm_reg_cfg* g = &cfgs[c];
        size_t wg = (size_t)(g->bn / g->tn) * (g->bm / g->tm);
        if (wg > rt->max_work_group_size || atomic_load_explicit(&g_rg_unusable[c], memory_order_relaxed)) continue;
        char o[384], err[4096];
        snprintf(o, sizeof o, "%s -DTS=16 -DRG=1 -DBM=%u -DBN=%u -DBK=%u -DTM=%u -DTN=%u", opts, g->bm, g->bn, g->bk,
                 g->tm, g->tn);
        numleanopencl_kernel* k = numleanopencl_get_kernel("gemm", o, "gemm_rg", err, sizeof err);
        if (!k || numleanopencl_local_size(k, wg) < wg) {
            atomic_store_explicit(&g_rg_unusable[c], 1, memory_order_relaxed);
            continue;
        }
        *out = *g;
        return k;
    }
    return NULL;
}

// Copies between the operand whose element `(u, v)` is at `off + u·G1.str[l1] + v·G2.str[l2]` (the axes of
// `G1` then those of `G2`) and a contiguous row-major buffer: `strided → packed`, or with `back`
// `packed → strided` (`copy_layout`, exact data movement, `numleanopencl_layout_launches` launches).
static cl_int gemm_copy(const numleanopencl_layout* G1, size_t l1, const numleanopencl_layout* G2, size_t l2, size_t off,
                        size_t eb, cl_mem strided, cl_mem packed, int back, char* err, size_t errlen) {
    size_t r1 = G1->rank, r2 = G2->rank;
    if (r1 + r2 > NUMLEANOPENCL_LAYOUT_AXES) lean_internal_panic("NumLeanOpenCL: tensorGemm: too many axes");
    size_t s = back ? 1 : 0, p = back ? 0 : 1;  // the layout of the strided and of the packed buffer
    numleanopencl_layout P;
    P.nlayouts = 2;
    P.rank = r1 + r2;
    P.total = G1->total * G2->total;
    P.off[s] = off;
    P.off[p] = 0;
    for (size_t d = 0; d < r1; d++) {
        P.ext[d] = G1->ext[d];
        P.str[s][d] = G1->str[l1][d];
    }
    for (size_t d = 0; d < r2; d++) {
        P.ext[r1 + d] = G2->ext[d];
        P.str[s][r1 + d] = G2->str[l2][d];
    }
    size_t stride = 1;
    for (size_t d = P.rank; d-- > 0;) {
        P.str[p][d] = stride;
        stride *= P.ext[d];
    }
    return back ? numleanopencl_layout_copy(&P, eb, packed, strided, err, errlen)
                : numleanopencl_layout_copy(&P, eb, strided, packed, err, errlen);
}

// The stride of layout `l` of a group with at most one axis (0 for no axis).
static size_t gemm_stride(const numleanopencl_layout* G, size_t l) {
    return G->rank == 0 ? 0 : G->str[l][0];
}

// The offset of batch index `b` (row-major over `G->ext`) in layout `l` of the batch group `G`.
static size_t gemm_batch_offset(const numleanopencl_layout* G, size_t l, size_t b) {
    size_t o = 0;
    for (size_t d = G->rank; d-- > 0;) {
        size_t e = G->ext[d];
        o += (b % e) * G->str[l][d];
        b /= e;
    }
    return o;
}

// `CLScalar.tensorGemmRaw (kind : UInt32) (conjA conjB hasBeta : UInt8) (alpha beta : @& KCL) (A B : @& CLBuffer K)
// (C : CLBuffer K) (bsExtents isExtents jsExtents ksExtents : @& Array USize) (aOff : USize)
// (aBs aIs aKs : @& Array USize) (bOff : USize) (bBs bKs bJs : @& Array USize) (cOff : USize)
// (cBs cIs cJs : @& Array USize)`: for every batch index `b` below `bsExtents` and `(i, j)` below
// `isExtents × jsExtents`, `C[cOff + b·cBs + i·cIs + j·cJs] := alpha * acc + beta * C[…]` (`hasBeta = 0`:
// `alpha * acc`, `C` not read) with `acc` the fold from `0` of `op(A)[b, i, k] * op(B)[b, k, j]` over `k` below
// `ksExtents` in row-major order; `op` conjugates the entries under `conjA`/`conjB` (complex kinds only; on a real
// scalar `star` is the identity). `alpha`, `beta`, `A`, `B` are borrowed, `C` owned.
// * The groups `bs` (A, B, C), `is` (A, C), `js` (B, C) and `ks` (A, B) are each normalised by
//   `numleanopencl_layout_read`. A group of `is`, `js`, `ks` that keeps more than one axis makes its operands
//   packed (per batch index): `A` into a row-major `[I, K]` temporary, `B` into `[K, J]`; `C` into an `[I, J]`
//   temporary initialised from `C`, computed there and copied back.
// * The batch: one launch over grid dimension 2 when `bs` normalises to at most one axis, nothing is packed and
//   split-K is not used; otherwise the host loops over the batch indices in row-major order, one product each,
//   with the offsets shifted (still asynchronous, no sync). The temporaries are allocated once.
// * No output (`B·I·J = 0`): `C` itself, no OpenCL call. `K = 0`: still writes `alpha * 0 (+ beta * C)`.
// * The layouts must stay in their buffers (an internal panic otherwise); `C`'s is trusted to be injective.
// * `C` an exclusive buffer object other than `A` and `B`: written in place; shared: copied on the device
//   first (1 allocation); a host view: uploaded. Host-view `A`/`B` are uploaded to temporaries.
// * `alpha`, `beta` by `numleanopencl_scalar_set_args` (host: by value, pending: their `cl_mem`, no sync).
// * `gemm_rc` (`gemm_rc_kernel`) for large `Float32` outputs with unit-stride operands and dimensions multiples of the
//   tile on GPUs, else `gemm_rg` (`gemm_rg_kernel`) for any other `Float32` product on GPUs with 32-bit indices, else
//   `gemm_reg` (register-blocked, `gemm_reg_kernel`; `Complex32`) for large outputs on GPUs, else `gemm_tiled`
//   with `TS×TS` work-groups. The bits do not depend on the kernel, its tile sizes or the batch path.
LEAN_EXPORT lean_obj_res numleanopencl_ring_gemm(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind, uint8_t conj_a,
                                                 uint8_t conj_b, uint8_t has_beta, b_lean_obj_arg alpha,
                                                 b_lean_obj_arg beta, b_lean_obj_arg a, b_lean_obj_arg b,
                                                 lean_obj_arg c, b_lean_obj_arg bs_ext, b_lean_obj_arg is_ext,
                                                 b_lean_obj_arg js_ext, b_lean_obj_arg ks_ext, size_t a_off,
                                                 b_lean_obj_arg a_bs, b_lean_obj_arg a_is, b_lean_obj_arg a_ks,
                                                 size_t b_off, b_lean_obj_arg b_bs, b_lean_obj_arg b_ks,
                                                 b_lean_obj_arg b_js, size_t c_off, b_lean_obj_arg c_bs,
                                                 b_lean_obj_arg c_is, b_lean_obj_arg c_js) {
    (void)inst;
    numleanopencl_view va, vb, vc;
    numleanopencl_view_of(n, a, &va);
    numleanopencl_view_of(n, b, &vb);
    numleanopencl_view_of(n, c, &vc);
    const char* base_opts;
    size_t eb = gemm_check_elem(kind, &vc, &base_opts);
    int complex = kind == NUMLEANOPENCL_RING_COMPLEX32 || kind == NUMLEANOPENCL_RING_COMPLEX64;
    char opts[320];
    snprintf(opts, sizeof opts, "%s -DHAS_BETA=%d%s%s", base_opts, has_beta ? 1 : 0,
             complex && conj_a ? " -DCONJ_A=1" : "", complex && conj_b ? " -DCONJ_B=1" : "");
    numleanopencl_layout Gb, Gi, Gj, Gk;
    size_t zero[3] = {0, 0, 0};
    b_lean_obj_arg sb[3] = {a_bs, b_bs, c_bs}, si[2] = {a_is, c_is}, sj[2] = {b_js, c_js}, sk[2] = {a_ks, b_ks};
    numleanopencl_layout_read(&Gb, bs_ext, 3, zero, sb);
    numleanopencl_layout_read(&Gi, is_ext, 2, zero, si);
    numleanopencl_layout_read(&Gj, js_ext, 2, zero, sj);
    numleanopencl_layout_read(&Gk, ks_ext, 2, zero, sk);
    size_t NB = Gb.total, I = Gi.total, J = Gj.total, Kn = Gk.total;
    if (NB == 0 || I == 0 || J == 0) return c;
    if (!gemm_in_bounds(c_off, &Gb, 2, &Gi, 1, &Gj, 1, vc.count))
        lean_internal_panic("NumLeanOpenCL: tensorGemm: C layout out of bounds");
    if (Kn > 0 && (!gemm_in_bounds(a_off, &Gb, 0, &Gi, 0, &Gk, 0, va.count) ||
                   !gemm_in_bounds(b_off, &Gb, 1, &Gk, 1, &Gj, 0, vb.count)))
        lean_internal_panic("NumLeanOpenCL: tensorGemm: A or B layout out of bounds");
    int mi = Gi.rank > 1, mj = Gj.rank > 1, mk = Gk.rank > 1;
    int pack_a = Kn > 0 && (mi || mk), pack_b = Kn > 0 && (mk || mj), pack_c = mi || mj;
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(c);
    // Build every program before allocating anything.
    char err[4096];
    size_t ts = 0;
    gemm_reg_cfg cfg;
    size_t splits = gemm_splitk(I, J, Kn);
    // `gemm_rc` needs unit strides along `k` of A and `j` of B (packed operands are row-major) and 32-bit offsets.
    const size_t lim = (size_t)1 << 32;
    // Its float4 reads of A's and B's rows need 16-byte alignment: offsets, row strides and batch strides multiples of 4
    // (a packed operand is a fresh row-major buffer with `K` resp. `J` a multiple of the tile).
    int rc_ok = splits <= 1 && Kn > 0 && (pack_a || gemm_stride(&Gk, 0) == 1) && (pack_b || gemm_stride(&Gj, 0) == 1) &&
                va.count < lim && vb.count < lim && vc.count < lim && I * Kn < lim && Kn * J < lim && I * J < lim &&
                (pack_a || (a_off % 4 == 0 && gemm_stride(&Gi, 0) % 4 == 0)) &&
                (pack_b || (b_off % 4 == 0 && gemm_stride(&Gk, 1) % 4 == 0));
    for (size_t d = 0; d < Gb.rank; d++)
        if ((!pack_a && Gb.str[0][d] % 4) || (!pack_b && Gb.str[1][d] % 4)) rc_ok = 0;
    // `gemm_rg` needs only 32-bit indices: every index it forms for a load it performs, or a store, is an element's
    // index in its buffer (or packed temporary), and I, J, K stay below 2^31 so its tile arithmetic cannot wrap.
    const size_t lim31 = (size_t)1 << 31;
    int rg_ok = splits <= 1 && Kn > 0 && va.count < lim && vb.count < lim && vc.count < lim && I * Kn < lim &&
                Kn * J < lim && I * J < lim && I < lim31 && J < lim31 && Kn < lim31;
    numleanopencl_kernel* k = rc_ok ? gemm_rc_kernel(kind, opts, I, J, Kn, &cfg) : NULL;
    int rc = k != NULL;
    if (!k && rg_ok) k = gemm_rg_kernel(kind, opts, I, J, &cfg);
    int rg = k != NULL && !rc;
    if (!k && splits <= 1) k = gemm_reg_kernel(kind, opts, I, J, &cfg);
    int reg = k != NULL;
    if (!k) k = gemm_kernel(opts, &ts, err, sizeof err);
    if (!k) return numleanopencl_panic_msg(c, err);
    numleanopencl_kernel *kpart = NULL, *kfin = NULL;
    if (splits > 1) {
        char o[384];
        snprintf(o, sizeof o, "%s -DTS=%zu", opts, ts);
        kpart = numleanopencl_get_kernel("gemm", o, "gemm_splitk_partial", err, sizeof err);
        if (kpart) kfin = numleanopencl_get_kernel("gemm", o, "gemm_splitk_final", err, sizeof err);
        if (!kfin) return numleanopencl_panic_msg(c, err);
    }
    if (pack_a || pack_b || pack_c) {
        char lopts[64];
        snprintf(lopts, sizeof lopts, "-DELEM_BYTES=%zu", eb);
        if (!numleanopencl_get_kernel("layout", lopts, "copy_layout", err, sizeof err)) return numleanopencl_panic_msg(c, err);
    }
    // One launch for the whole batch, or a host loop over it.
    int batch_grid = Gb.rank <= 1 && !pack_a && !pack_b && !pack_c && splits <= 1;
    size_t nloop = batch_grid ? 1 : NB;
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(c, &vc, c != a && c != b, &e, &what);
    if (!r) return numleanopencl_panic_cl(c, what, e);
    cl_mem amem = NULL, bmem = NULL, cmem = numleanopencl_buffer_mem(r), pa = NULL, pb = NULL, pc = NULL;
    cl_mem partials = NULL;
    int got_a = 0, got_b = 0;
    what = "clCreateBuffer";
    e = numleanopencl_view_device_mem(&va, &amem);
    if (e == CL_SUCCESS) {
        got_a = 1;
        e = numleanopencl_view_device_mem(&vb, &bmem);
        if (e == CL_SUCCESS) got_b = 1;
    }
    if (e == CL_SUCCESS && pack_a) pa = numleanopencl_alloc(I * Kn * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (e == CL_SUCCESS && pack_b) pb = numleanopencl_alloc(Kn * J * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (e == CL_SUCCESS && pack_c) pc = numleanopencl_alloc(I * J * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (e == CL_SUCCESS && splits > 1) partials = numleanopencl_alloc(splits * I * J * eb, CL_MEM_READ_WRITE, NULL, &e);
    numleanopencl_scalar_arg sa, sbeta;
    numleanopencl_arg alpha_args[3], beta_args[3];
    numleanopencl_scalar_set_args(alpha, eb, &sa, alpha_args);
    // `beta = none`: the kernel never reads it; the arguments are `alpha`'s, valid values of the right type.
    numleanopencl_scalar_set_args(has_beta ? beta : alpha, eb, &sbeta, beta_args);
    for (size_t q = 0; e == CL_SUCCESS && q < nloop; q++) {
        // The offsets of this batch index (the grid path: index 0, the batch strides go to the kernel).
        size_t qa = a_off + (batch_grid ? 0 : gemm_batch_offset(&Gb, 0, q));
        size_t qb = b_off + (batch_grid ? 0 : gemm_batch_offset(&Gb, 1, q));
        size_t qc = c_off + (batch_grid ? 0 : gemm_batch_offset(&Gb, 2, q));
        cl_ulong ab = batch_grid ? gemm_stride(&Gb, 0) : 0, bb = batch_grid ? gemm_stride(&Gb, 1) : 0,
                 cb = batch_grid ? gemm_stride(&Gb, 2) : 0;
        // The kernel's strides: one axis per group, or the row-major strides of a packed operand.
        cl_ulong aoff = qa, ai = gemm_stride(&Gi, 0), ak = gemm_stride(&Gk, 0);
        cl_ulong boff = qb, bk = gemm_stride(&Gk, 1), bj = gemm_stride(&Gj, 0);
        cl_ulong coff = qc, ci = gemm_stride(&Gi, 1), cj = gemm_stride(&Gj, 1);
        if (pa) {
            e = gemm_copy(&Gi, 0, &Gk, 0, qa, eb, amem, pa, 0, err, sizeof err);
            what = "copy_layout kernel";
            aoff = 0, ai = Kn, ak = 1;
        }
        if (e == CL_SUCCESS && pb) {
            e = gemm_copy(&Gk, 1, &Gj, 0, qb, eb, bmem, pb, 0, err, sizeof err);
            what = "copy_layout kernel";
            boff = 0, bk = J, bj = 1;
        }
        if (e == CL_SUCCESS && pc) {
            // `C` is read only with `beta`; without it the temporary is written whole.
            if (has_beta) e = gemm_copy(&Gi, 1, &Gj, 1, qc, eb, cmem, pc, 0, err, sizeof err);
            what = "copy_layout kernel";
            coff = 0, ci = J, cj = 1;
        }
        if (e != CL_SUCCESS) break;
        cl_mem ka = pa ? pa : amem, kb = pb ? pb : bmem, kc = pc ? pc : cmem;
        cl_ulong ci_ = I, cj_ = J, ck_ = Kn;
        numleanopencl_arg args[24] = {
            {sizeof ka, &ka},     {sizeof aoff, &aoff}, {sizeof ai, &ai},   {sizeof ak, &ak},   {sizeof kb, &kb},
            {sizeof boff, &boff}, {sizeof bk, &bk},     {sizeof bj, &bj},   {sizeof kc, &kc},   {sizeof coff, &coff},
            {sizeof ci, &ci},     {sizeof cj, &cj},     {sizeof ci_, &ci_}, {sizeof cj_, &cj_}, {sizeof ck_, &ck_},
            {sizeof ab, &ab},     {sizeof bb, &bb},     {sizeof cb, &cb},   alpha_args[0],      alpha_args[1],
            alpha_args[2],        beta_args[0],         beta_args[1],       beta_args[2],
        };
        if (splits > 1) {
            // stage 1 over (j tiles, i tiles, slices), stage 2 one work item per output
            cl_ulong sp = splits;
            numleanopencl_arg args3[26];
            for (int t = 0; t < 24; t++) args3[t] = args[t];
            args3[24] = (numleanopencl_arg){sizeof sp, &sp};
            args3[25] = (numleanopencl_arg){sizeof partials, &partials};
            size_t l3[3] = {ts, ts, 1};
            size_t g3[3] = {(J + ts - 1) / ts * ts, (I + ts - 1) / ts * ts, splits};
            e = numleanopencl_launch(kpart, 26, args3, 3, g3, l3);
            what = "gemm_splitk_partial kernel";
            if (e == CL_SUCCESS) {
                size_t gfin = I * J, lfin;
                size_t* plfin = NULL;
                if (numleanopencl_local_size_cap() > 0) {
                    lfin = numleanopencl_local_size(kfin, numleanopencl_local_size_cap());
                    gfin = (gfin + lfin - 1) / lfin * lfin;
                    plfin = &lfin;
                }
                e = numleanopencl_launch(kfin, 26, args3, 1, &gfin, plfin);
                what = "gemm_splitk_final kernel";
            }
        } else {
            size_t local[3], global[3];
            if (reg) {
                local[0] = cfg.bn / cfg.tn;
                local[1] = cfg.bm / cfg.tm;
                global[0] = (J + cfg.bn - 1) / cfg.bn * local[0];
                global[1] = (I + cfg.bm - 1) / cfg.bm * local[1];
            } else {
                local[0] = local[1] = ts;
                global[0] = (J + ts - 1) / ts * ts;
                global[1] = (I + ts - 1) / ts * ts;
            }
            local[2] = 1;
            global[2] = batch_grid ? NB : 1;
            e = numleanopencl_launch(k, 24, args, 3, global, local);
            what = rc ? "gemm_rc kernel" : rg ? "gemm_rg kernel" : reg ? "gemm_reg kernel" : "gemm_tiled kernel";
        }
        if (e == CL_SUCCESS && pc) {
            e = gemm_copy(&Gi, 1, &Gj, 1, qc, eb, cmem, pc, 1, err, sizeof err);
            what = "copy_layout kernel";
        }
    }
    // Temporaries are released after the enqueue (safe with pending commands).
    if (partials) numleanopencl_release_mem(partials);
    if (pa) numleanopencl_release_mem(pa);
    if (pb) numleanopencl_release_mem(pb);
    if (pc) numleanopencl_release_mem(pc);
    if (got_a) numleanopencl_view_release(&va);
    if (got_b) numleanopencl_view_release(&vb);
    if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(r, err);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, what, e);
    return r;
}

// A fresh device buffer of `count` elements of `eb` bytes, not written (the destination of a `New` product,
// which overwrites every entry). 1 allocation; none for `count = 0`.
lean_obj_res numleanopencl_ring_fresh_output(size_t eb, size_t count) {
    if (count == 0) return numleanopencl_buffer_box(NULL, eb, 0, 0);
    if (count > SIZE_MAX / eb) lean_internal_panic_out_of_memory();
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(numleanopencl_buffer_box(NULL, eb, 0, 0));
    cl_int e;
    cl_mem mem = numleanopencl_alloc(count * eb, CL_MEM_READ_WRITE, NULL, &e);
    if (!mem) return numleanopencl_panic_cl(numleanopencl_buffer_box(NULL, eb, 0, 0), "clCreateBuffer", e);
    return numleanopencl_buffer_box(mem, eb, count, count * eb);
}

// `CLScalar.tensorGemmNewRaw (kind : UInt32) (conjA conjB : UInt8) (alpha : @& KCL) (A B : @& CLBuffer K)
// (count : USize) (bsExtents isExtents jsExtents ksExtents : @& Array USize) (aOff : USize)
// (aBs aIs aKs : @& Array USize) (bOff : USize) (bBs bKs bJs : @& Array USize) (cBs cIs cJs : @& Array USize)`:
// `numleanopencl_ring_gemm` with `beta = none` into a fresh buffer of `count` elements whose layout (offset `0`,
// the strides `cBs`, `cIs`, `cJs`) is the dense row-major one the Lean side computes: no fill, no read of the
// destination. 1 allocation more than the product itself.
LEAN_EXPORT lean_obj_res numleanopencl_ring_gemm_new(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                     uint8_t conj_a, uint8_t conj_b, b_lean_obj_arg alpha,
                                                     b_lean_obj_arg a, b_lean_obj_arg b, size_t count,
                                                     b_lean_obj_arg bs_ext, b_lean_obj_arg is_ext,
                                                     b_lean_obj_arg js_ext, b_lean_obj_arg ks_ext, size_t a_off,
                                                     b_lean_obj_arg a_bs, b_lean_obj_arg a_is, b_lean_obj_arg a_ks,
                                                     size_t b_off, b_lean_obj_arg b_bs, b_lean_obj_arg b_ks,
                                                     b_lean_obj_arg b_js, b_lean_obj_arg c_bs, b_lean_obj_arg c_is,
                                                     b_lean_obj_arg c_js) {
    lean_object* c = numleanopencl_ring_fresh_output(numleanopencl_elem_bytes(n), count);
    return numleanopencl_ring_gemm(n, inst, kind, conj_a, conj_b, 0, alpha, alpha, a, b, c, bs_ext, is_ext, js_ext,
                                   ks_ext, a_off, a_bs, a_is, a_ks, b_off, b_bs, b_ks, b_js, 0, c_bs, c_is, c_js);
}
