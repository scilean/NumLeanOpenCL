// `tensorGemm` (plan rules 2, 5 and 8): the extern of `NumLeanOpenCL/Data/Ring/Gemm.lean`, kernel
// `gemm_tiled` of `opencl/gemm.cl`. The logical body is NumLean's generic `ArrayType.tensorGemm`: every
// output accumulates `A[i, k] * B[k, j]` over `k` in index order from `0`, then `alpha * acc + beta * C`.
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

// Whether `off + max(G1, l1) + max(G2, l2) < count`.
static int gemm_in_bounds(size_t off, const numleanopencl_layout* G1, size_t l1, const numleanopencl_layout* G2,
                          size_t l2, size_t count) {
    size_t h1, h2, h;
    if (!gemm_max_offset(G1, l1, &h1) || !gemm_max_offset(G2, l2, &h2)) return 0;
    if (__builtin_add_overflow(off, h1, &h) || __builtin_add_overflow(h, h2, &h)) return 0;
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
        char o[256];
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
// cap, for `Float32` and `Complex32` (on consumer GPUs double precision runs at a small fraction of the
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
        char o[256], err[4096];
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

// `CLScalar.tensorGemmRaw (kind : UInt32) (alpha beta : @& KCL) (A B : @& CLBuffer K) (C : CLBuffer K)
// (isExtents jsExtents ksExtents : @& Array USize) (aOff : USize) (aIs aKs : @& Array USize) (bOff : USize)
// (bKs bJs : @& Array USize) (cOff : USize) (cIs cJs : @& Array USize)`: for every `(i, j)` below
// `isExtents × jsExtents`, `C[cOff + i·cIs + j·cJs] := alpha * acc + beta * C[…]` with `acc` the fold from `0`
// of `A[aOff + i·aIs + k·aKs] * B[bOff + k·bKs + j·bJs]` over `k` below `ksExtents` in row-major order.
// `alpha`, `beta`, `A`, `B` are borrowed, `C` owned.
// * The groups `is` (A, C), `js` (B, C) and `ks` (A, B) are each normalised by `numleanopencl_layout_read`.
//   A group that keeps more than one axis makes its operands packed: `A` into a row-major `[I, K]`
//   temporary, `B` into `[K, J]` (1 allocation and the `copy_layout` launches each); `C` into an `[I, J]`
//   temporary initialised from `C`, computed there and copied back (1 allocation, two copies).
// * No output (`I·J = 0`): `C` itself, no OpenCL call. `K = 0`: still one launch writing `alpha * 0 + beta * C`.
// * The layouts must stay in their buffers (an internal panic otherwise); `C`'s is trusted to be injective.
// * `C` an exclusive buffer object other than `A` and `B`: written in place; shared: copied on the device
//   first (1 allocation); a host view: uploaded. Host-view `A`/`B` are uploaded to temporaries.
// * `alpha`, `beta` by `numleanopencl_scalar_set_args` (host: by value, pending: their `cl_mem`, no sync).
// * One launch, no sync: `gemm_reg` (register-blocked, `gemm_reg_kernel`) for large outputs on GPUs, else
//   `gemm_tiled` with `TS×TS` work-groups (`TS` from the device, the kernel and the test cap). The bits do not
//   depend on the kernel or its tile sizes.
LEAN_EXPORT lean_obj_res numleanopencl_ring_gemm(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind,
                                                 b_lean_obj_arg alpha, b_lean_obj_arg beta, b_lean_obj_arg a,
                                                 b_lean_obj_arg b, lean_obj_arg c, b_lean_obj_arg is_ext,
                                                 b_lean_obj_arg js_ext, b_lean_obj_arg ks_ext, size_t a_off,
                                                 b_lean_obj_arg a_is, b_lean_obj_arg a_ks, size_t b_off,
                                                 b_lean_obj_arg b_ks, b_lean_obj_arg b_js, size_t c_off,
                                                 b_lean_obj_arg c_is, b_lean_obj_arg c_js) {
    (void)inst;
    numleanopencl_view va, vb, vc;
    numleanopencl_view_of(n, a, &va);
    numleanopencl_view_of(n, b, &vb);
    numleanopencl_view_of(n, c, &vc);
    const char* opts;
    size_t eb = gemm_check_elem(kind, &vc, &opts);
    numleanopencl_layout Gi, Gj, Gk;
    size_t zero[2] = {0, 0};
    b_lean_obj_arg si[2] = {a_is, c_is}, sj[2] = {b_js, c_js}, sk[2] = {a_ks, b_ks};
    numleanopencl_layout_read(&Gi, is_ext, 2, zero, si);
    numleanopencl_layout_read(&Gj, js_ext, 2, zero, sj);
    numleanopencl_layout_read(&Gk, ks_ext, 2, zero, sk);
    size_t I = Gi.total, J = Gj.total, Kn = Gk.total;
    if (I == 0 || J == 0) return c;
    if (!gemm_in_bounds(c_off, &Gi, 1, &Gj, 1, vc.count)) lean_internal_panic("NumLeanOpenCL: tensorGemm: C layout out of bounds");
    if (Kn > 0 && (!gemm_in_bounds(a_off, &Gi, 0, &Gk, 0, va.count) || !gemm_in_bounds(b_off, &Gk, 1, &Gj, 0, vb.count)))
        lean_internal_panic("NumLeanOpenCL: tensorGemm: A or B layout out of bounds");
    int mi = Gi.rank > 1, mj = Gj.rank > 1, mk = Gk.rank > 1;
    int pack_a = Kn > 0 && (mi || mk), pack_b = Kn > 0 && (mk || mj), pack_c = mi || mj;
    if (!numleanopencl_ensure_init()) return numleanopencl_panic_init(c);
    // Build every program before allocating anything.
    char err[4096];
    size_t ts = 0;
    gemm_reg_cfg cfg;
    size_t splits = gemm_splitk(I, J, Kn);
    numleanopencl_kernel* k = splits > 1 ? NULL : gemm_reg_kernel(kind, opts, I, J, &cfg);
    int reg = k != NULL;
    if (!k) k = gemm_kernel(opts, &ts, err, sizeof err);
    if (!k) return numleanopencl_panic_msg(c, err);
    numleanopencl_kernel *kpart = NULL, *kfin = NULL;
    if (splits > 1) {
        char o[256];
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
    cl_int e;
    const char* what;
    lean_object* r = numleanopencl_buffer_unshare(c, &vc, c != a && c != b, &e, &what);
    if (!r) return numleanopencl_panic_cl(c, what, e);
    cl_mem amem = NULL, bmem = NULL, cmem = numleanopencl_buffer_mem(r), pa = NULL, pb = NULL, pc = NULL;
    int got_a = 0, got_b = 0;
    what = "clCreateBuffer";
    e = numleanopencl_view_device_mem(&va, &amem);
    if (e == CL_SUCCESS) {
        got_a = 1;
        e = numleanopencl_view_device_mem(&vb, &bmem);
        if (e == CL_SUCCESS) got_b = 1;
    }
    // The kernel's strides: one axis per group, or the row-major strides of a packed operand.
    cl_ulong aoff = a_off, ai = gemm_stride(&Gi, 0), ak = gemm_stride(&Gk, 0);
    cl_ulong boff = b_off, bk = gemm_stride(&Gk, 1), bj = gemm_stride(&Gj, 0);
    cl_ulong coff = c_off, ci = gemm_stride(&Gi, 1), cj = gemm_stride(&Gj, 1);
    if (e == CL_SUCCESS && pack_a) {
        pa = numleanopencl_alloc(I * Kn * eb, CL_MEM_READ_WRITE, NULL, &e);
        if (pa) {
            e = gemm_copy(&Gi, 0, &Gk, 0, a_off, eb, amem, pa, 0, err, sizeof err);
            what = "copy_layout kernel";
            aoff = 0, ai = Kn, ak = 1;
        }
    }
    if (e == CL_SUCCESS && pack_b) {
        pb = numleanopencl_alloc(Kn * J * eb, CL_MEM_READ_WRITE, NULL, &e);
        if (pb) {
            e = gemm_copy(&Gk, 1, &Gj, 0, b_off, eb, bmem, pb, 0, err, sizeof err);
            what = "copy_layout kernel";
            boff = 0, bk = J, bj = 1;
        }
    }
    if (e == CL_SUCCESS && pack_c) {
        pc = numleanopencl_alloc(I * J * eb, CL_MEM_READ_WRITE, NULL, &e);
        if (pc) {
            e = gemm_copy(&Gi, 1, &Gj, 1, c_off, eb, cmem, pc, 0, err, sizeof err);
            what = "copy_layout kernel";
            coff = 0, ci = J, cj = 1;
        }
    }
    if (e == CL_SUCCESS) {
        cl_mem ka = pa ? pa : amem, kb = pb ? pb : bmem, kc = pc ? pc : cmem;
        cl_ulong ci_ = I, cj_ = J, ck_ = Kn;
        numleanopencl_scalar_arg sa, sb;
        numleanopencl_arg alpha_args[3], beta_args[3];
        numleanopencl_scalar_set_args(alpha, eb, &sa, alpha_args);
        numleanopencl_scalar_set_args(beta, eb, &sb, beta_args);
        numleanopencl_arg args[21] = {
            {sizeof ka, &ka},     {sizeof aoff, &aoff}, {sizeof ai, &ai},   {sizeof ak, &ak},   {sizeof kb, &kb},
            {sizeof boff, &boff}, {sizeof bk, &bk},     {sizeof bj, &bj},   {sizeof kc, &kc},   {sizeof coff, &coff},
            {sizeof ci, &ci},     {sizeof cj, &cj},     {sizeof ci_, &ci_}, {sizeof cj_, &cj_}, {sizeof ck_, &ck_},
            alpha_args[0],        alpha_args[1],        alpha_args[2],      beta_args[0],       beta_args[1],
            beta_args[2],
        };
        size_t local[2], global[2];
        cl_mem partials = NULL;
        if (splits > 1) {
            // stage 1 over (j tiles, i tiles, slices), stage 2 one work item per output
            partials = numleanopencl_alloc(splits * I * J * eb, CL_MEM_READ_WRITE, NULL, &e);
            what = "clCreateBuffer";
            if (partials) {
                cl_ulong sp = splits;
                numleanopencl_arg args3[23];
                for (int q = 0; q < 21; q++) args3[q] = args[q];
                args3[21] = (numleanopencl_arg){sizeof sp, &sp};
                args3[22] = (numleanopencl_arg){sizeof partials, &partials};
                size_t l3[3] = {ts, ts, 1};
                size_t g3[3] = {(J + ts - 1) / ts * ts, (I + ts - 1) / ts * ts, splits};
                e = numleanopencl_launch(kpart, 23, args3, 3, g3, l3);
                what = "gemm_splitk_partial kernel";
                if (e == CL_SUCCESS) {
                    size_t gfin = I * J, lfin;
                    size_t* plfin = NULL;
                    if (numleanopencl_local_size_cap() > 0) {
                        lfin = numleanopencl_local_size(kfin, numleanopencl_local_size_cap());
                        gfin = (gfin + lfin - 1) / lfin * lfin;
                        plfin = &lfin;
                    }
                    e = numleanopencl_launch(kfin, 23, args3, 1, &gfin, plfin);
                    what = "gemm_splitk_final kernel";
                }
                numleanopencl_release_mem(partials);
            }
        } else if (reg) {
            local[0] = cfg.bn / cfg.tn;
            local[1] = cfg.bm / cfg.tm;
            global[0] = (J + cfg.bn - 1) / cfg.bn * local[0];
            global[1] = (I + cfg.bm - 1) / cfg.bm * local[1];
        } else {
            local[0] = local[1] = ts;
            global[0] = (J + ts - 1) / ts * ts;
            global[1] = (I + ts - 1) / ts * ts;
        }
        if (splits <= 1) {
            e = numleanopencl_launch(k, 21, args, 2, global, local);
            what = reg ? "gemm_reg kernel" : "gemm_tiled kernel";
        }
        if (e == CL_SUCCESS && pc) {
            e = gemm_copy(&Gi, 1, &Gj, 1, c_off, eb, cmem, pc, 1, err, sizeof err);
            what = "copy_layout kernel";
        }
    }
    // Temporaries are released after the enqueue (safe with pending commands).
    if (pa) numleanopencl_release_mem(pa);
    if (pb) numleanopencl_release_mem(pb);
    if (pc) numleanopencl_release_mem(pc);
    if (got_a) numleanopencl_view_release(&va);
    if (got_b) numleanopencl_view_release(&vb);
    if (e == CL_BUILD_PROGRAM_FAILURE) return numleanopencl_panic_msg(r, err);
    if (e != CL_SUCCESS) return numleanopencl_panic_cl(r, what, e);
    return r;
}
