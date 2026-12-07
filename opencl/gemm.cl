/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// `tensorGemm` (design rules 2, 5 and 8): `C[cmap (i, j)] := alpha * acc + beta * C[cmap (i, j)]` with
// `acc = 0; acc = acc + A[i, k] * B[k, j]` for `k = 0, 1, …, K - 1` in index order: exactly NumLean's
// `Vector.tensorGemm`, so the logical body is NumLean's generic `ArrayType.tensorGemm`.
//
// Build options (all required): those of `ring.cl` (-D T=<scalar type>, -D R=<its real type>,
// -D IS_COMPLEX=<0|1>), -D TS=<tile size> and -D HAS_BETA=<0|1>; optional -D CONJ_A=1, -D CONJ_B=1.
//
// NumLean's signature (`TensorRingOps.tensorGemm`): `conjA`, `conjB` read the operand's entries as `star a`
// (`CONJ_A`/`CONJ_B`, applied at the load, a compile-time choice: no per-element branch; on a real scalar
// `star` is the identity and the host never sets them); `beta = none` (`HAS_BETA=0`) writes `alpha * acc`
// and never reads `C`. The batch is grid dimension 2 of `gemm_tiled` and `gemm_reg`: batch `b` shifts the
// three offsets by `b·a_b`, `b·b_b`, `b·c_b` (a stride `0` is an operand shared by the batch). The split-K
// kernels use dimension 2 for the slices; for them the host loops over the batch with shifted offsets.
//
// Layouts: each axis group (`is`, `js`, `ks`) is one strided axis after the host's normalisation
// (`c/numleanopencl_gemm.c` packs operands whose groups do not normalise to one axis): element `(i, k)`
// of `A` is `A[aoff + i·a_i + k·a_k]`, `(k, j)` of `B` is `B[boff + k·b_k + j·b_j]`, `(i, j)` of `C` is
// `C[coff + i·c_i + j·c_j]`. Transposed operands are just strides.
//
// `gemm_tiled`: `TS×TS` work-groups (dimension 0: `j`, dimension 1: `i`). For each tile of `TS` values of
// `k`, the work-group loads the `TS×TS` tiles of `A` and `B` into local memory (positions outside the
// matrices load `0` but are never added), then every work item adds `A[i, k] * B[k, j]` for the `k` of the
// tile that are below `K`, in increasing order, into its one accumulator. So each output is the fold over
// `k = 0 … K-1` in order whatever `TS` is: the bits do not depend on the tile size (`acc + 0·0` would turn
// `-0` into `+0`, and `∞·0` is NaN, so out-of-range positions must not be added). Work items outside the
// output compute but do not write. Every output is written by one work item, read only by it (`cmap` is
// injective). No atomics.
#pragma OPENCL FP_CONTRACT OFF

#ifndef T
#error "gemm.cl: define T (the scalar type)"
#endif
#ifndef R
#error "gemm.cl: define R (the real type of the scalar)"
#endif
#ifndef IS_COMPLEX
#error "gemm.cl: define IS_COMPLEX (0 or 1)"
#endif
#ifndef TS
#error "gemm.cl: define TS (the tile size)"
#endif

#if IS_COMPLEX

// `Complex32`: `⟨x, y⟩ + ⟨x', y'⟩ = ⟨x + x', y + y'⟩`.
static T s_add(T p, T q) {
    R re = p.x + q.x;
    R im = p.y + q.y;
    return (T)(re, im);
}

// `Complex32`: `⟨a, b⟩ * ⟨c, d⟩ = ⟨a * c - b * d, a * d + b * c⟩`.
static T s_mul(T p, T q) {
    R ac = p.x * q.x;
    R bd = p.y * q.y;
    R re = ac - bd;
    R ad = p.x * q.y;
    R bc = p.y * q.x;
    R im = ad + bc;
    return (T)(re, im);
}

#else

static T s_add(T p, T q) {
    return p + q;
}

static T s_mul(T p, T q) {
    return p * q;
}

#endif

// The `0` of the scalar (`+0`).
static T s_zero(void) {
    return (T)((R)0);
}

// `acc + p * q`: with USE_FMA (`OpenCL.enableFMA`, `NUMLEAN_OPENCL_FMA=1`) one fused multiply-add per real
// component (`fma`, correctly rounded, deterministic; a complex product-sum is two nested `fma`s per component),
// otherwise the separate product and sum of NumLean's definitions. Only the accumulations of the reductions use it
// (their logical bodies are admissible values, and NumLean's rounding bounds hold with or without FMA).
#ifdef USE_FMA
#if IS_COMPLEX
static T s_muladd(T acc, T p, T q) {
    R re = fma(p.x, q.x, fma(-p.y, q.y, acc.x));
    R im = fma(p.x, q.y, fma(p.y, q.x, acc.y));
    return (T)(re, im);
}
#else
static T s_muladd(T acc, T p, T q) {
    return fma(p, q, acc);
}
#endif
#else
static T s_muladd(T acc, T p, T q) {
    return s_add(acc, s_mul(p, q));
}
#endif

// `star` of the scalar: `⟨x, -y⟩` on a complex scalar (exact).
#if IS_COMPLEX
static T s_conj(T p) {
    return (T)(p.x, -p.y);
}
#endif

// The entries of `A` and `B` as the product reads them: `star a` under `CONJ_A`/`CONJ_B`.
#if IS_COMPLEX && defined(CONJ_A) && CONJ_A
#define LOAD_A(v) s_conj(v)
#else
#define LOAD_A(v) (v)
#endif
#if IS_COMPLEX && defined(CONJ_B) && CONJ_B
#define LOAD_B(v) s_conj(v)
#else
#define LOAD_B(v) (v)
#endif

#ifndef HAS_BETA
#error "gemm.cl: define HAS_BETA (0 or 1)"
#endif

// The output entry at `ci` from the accumulator: `alpha * acc + beta * C[ci]`, or `alpha * acc` without
// reading `C` when `beta = none`.
#if HAS_BETA
#define STORE_C(ci, acc) (C[(ci)] = s_add(s_mul(alpha, (acc)), s_mul(beta, C[(ci)])))
#else
#define STORE_C(ci, acc) (C[(ci)] = s_mul(alpha, (acc)))
#endif

// The value of a scalar argument (design rule 2): `on_device ? buf[0] : val`.
static T scalar_arg(T val, __global const T* buf, int on_device) {
    return on_device ? buf[0] : val;
}

__kernel void gemm_tiled(__global const T* A, ulong aoff, ulong a_i, ulong a_k, __global const T* B, ulong boff,
                         ulong b_k, ulong b_j, __global T* C, ulong coff, ulong c_i, ulong c_j, ulong I, ulong J,
                         ulong Kn, ulong a_b, ulong b_b, ulong c_b, T alpha_val, __global const T* alpha_buf, int alpha_on_device, T beta_val,
                         __global const T* beta_buf, int beta_on_device) {
    __local T As[TS][TS];
    __local T Bs[TS][TS];
    uint lj = (uint)get_local_id(0);
    uint li = (uint)get_local_id(1);
    ulong j = (ulong)get_group_id(0) * TS + lj;
    ulong i = (ulong)get_group_id(1) * TS + li;
    T acc = s_zero();
    // batch `get_group_id(2)`: shift the three operands
    {
        ulong bidx = (ulong)get_group_id(2);
        aoff += bidx * a_b;
        boff += bidx * b_b;
        coff += bidx * c_b;
    }
    for (ulong k0 = 0; k0 < Kn; k0 += TS) {
        ulong ka = k0 + lj;
        ulong kb = k0 + li;
        As[li][lj] = (i < I && ka < Kn) ? LOAD_A(A[aoff + i * a_i + ka * a_k]) : s_zero();
        Bs[li][lj] = (kb < Kn && j < J) ? LOAD_B(B[boff + kb * b_k + j * b_j]) : s_zero();
        barrier(CLK_LOCAL_MEM_FENCE);
        // Only the `k` below `K`, in increasing order.
        ulong rest = Kn - k0;
        uint kend = rest < (ulong)TS ? (uint)rest : (uint)TS;
        for (uint kk = 0; kk < kend; kk++) {
            acc = s_muladd(acc, As[li][kk], Bs[kk][lj]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < I && j < J) {
        ulong ci = coff + i * c_i + j * c_j;
        T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
        T beta = scalar_arg(beta_val, beta_buf, beta_on_device);
        STORE_C(ci, acc);
    }
}

// Split-K (small outputs with a long `k`, chosen on the host from the shape only, `c/numleanopencl_gemm.c`): the
// `k` range is cut into `splits` slices of `chunk = ⌈K / splits⌉`. `gemm_splitk_partial` is `gemm_tiled` over one
// slice (dimension 2 of the grid), the terms of `k` in the slice in increasing order from `0`, written to
// `partials[(s·I + i)·J + j]`; `gemm_splitk_final`, one work item per output, adds the slices' partials in slice
// order from `0` and writes `C = alpha * acc + beta * C`. The order is a function of the shape only.
__kernel void gemm_splitk_partial(__global const T* A, ulong aoff, ulong a_i, ulong a_k, __global const T* B,
                                  ulong boff, ulong b_k, ulong b_j, __global T* C, ulong coff, ulong c_i, ulong c_j,
                                  ulong I, ulong J, ulong Kn, ulong a_b, ulong b_b, ulong c_b, T alpha_val, __global const T* alpha_buf,
                                  int alpha_on_device, T beta_val, __global const T* beta_buf, int beta_on_device,
                                  ulong splits, __global T* partials) {
    __local T As[TS][TS];
    __local T Bs[TS][TS];
    uint lj = (uint)get_local_id(0);
    uint li = (uint)get_local_id(1);
    ulong j = (ulong)get_group_id(0) * TS + lj;
    ulong i = (ulong)get_group_id(1) * TS + li;
    ulong s = (ulong)get_group_id(2);
    ulong chunk = (Kn + splits - 1) / splits;
    ulong kbeg = s * chunk;
    ulong kend_all = kbeg + chunk < Kn ? kbeg + chunk : Kn;
    T acc = s_zero();
    for (ulong k0 = kbeg; k0 < kend_all; k0 += TS) {
        ulong ka = k0 + lj;
        ulong kb = k0 + li;
        As[li][lj] = (i < I && ka < kend_all) ? LOAD_A(A[aoff + i * a_i + ka * a_k]) : s_zero();
        Bs[li][lj] = (kb < kend_all && j < J) ? LOAD_B(B[boff + kb * b_k + j * b_j]) : s_zero();
        barrier(CLK_LOCAL_MEM_FENCE);
        ulong rest = kend_all - k0;
        uint kend = rest < (ulong)TS ? (uint)rest : (uint)TS;
        for (uint kk = 0; kk < kend; kk++) {
            acc = s_muladd(acc, As[li][kk], Bs[kk][lj]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < I && j < J) partials[(s * I + i) * J + j] = acc;
}

__kernel void gemm_splitk_final(__global const T* A, ulong aoff, ulong a_i, ulong a_k, __global const T* B,
                                ulong boff, ulong b_k, ulong b_j, __global T* C, ulong coff, ulong c_i, ulong c_j,
                                ulong I, ulong J, ulong Kn, ulong a_b, ulong b_b, ulong c_b, T alpha_val, __global const T* alpha_buf,
                                int alpha_on_device, T beta_val, __global const T* beta_buf, int beta_on_device,
                                ulong splits, __global const T* partials) {
    ulong g = (ulong)get_global_id(0);
    if (g >= I * J) return;
    ulong i = g / J, j = g - i * J;
    T acc = s_zero();
    for (ulong s = 0; s < splits; s++) acc = s_add(acc, partials[(s * I + i) * J + j]);
    ulong ci = coff + i * c_i + j * c_j;
    T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
    T beta = scalar_arg(beta_val, beta_buf, beta_on_device);
    STORE_C(ci, acc);
}

#ifdef BM
// `gemm_reg`: the register-blocked GEMM for GPUs (`c/numleanopencl_gemm.c` chooses it for large enough
// outputs). Extra build options BM, BN (the output tile of a work-group), BK (the slice of `k` staged in local
// memory), TM, TN (outputs per work item along rows and columns). The work-group is (BN/TN) × (BM/TM) work
// items (dimension 0: columns). Work item (tx, ty) owns the TM·TN outputs (row0 + ty + m·(BM/TM),
// col0 + tx + n·(BN/TN)), each with its own register accumulator updated exactly as in `gemm_tiled`:
// `acc = 0; acc = acc + A[i, k] * B[k, j]` for k = 0 … K-1 in increasing order, a separate multiply and add
// (FP_CONTRACT OFF), and positions with `k ≥ K` are never added. So every output is NumLean's fold and the
// bits equal `gemm_tiled`'s whatever the tile sizes are (checked by the tests against the host). The strided
// mapping of outputs to work items keeps the local-memory reads conflict-free and the stores of `C` coalesced
// for a row-major `C`.
#define WX (BN / TN)
#define WY (BM / TM)
#define NT (WX * WY)

__kernel __attribute__((reqd_work_group_size(WX, WY, 1)))
void gemm_reg(__global const T* A, ulong aoff, ulong a_i, ulong a_k, __global const T* B, ulong boff,
              ulong b_k, ulong b_j, __global T* C, ulong coff, ulong c_i, ulong c_j, ulong I, ulong J,
              ulong Kn, ulong a_b, ulong b_b, ulong c_b, T alpha_val, __global const T* alpha_buf, int alpha_on_device, T beta_val,
              __global const T* beta_buf, int beta_on_device) {
    __local T As[BK][BM];
    __local T Bs[BK][BN];
    const uint tx = (uint)get_local_id(0);
    const uint ty = (uint)get_local_id(1);
    const uint tid = ty * WX + tx;
    const ulong row0 = (ulong)get_group_id(1) * BM;
    const ulong col0 = (ulong)get_group_id(0) * BN;
    // batch `get_group_id(2)`: shift the three operands
    {
        ulong bidx = (ulong)get_group_id(2);
        aoff += bidx * a_b;
        boff += bidx * b_b;
        coff += bidx * c_b;
    }
    T acc[TM][TN];
#pragma unroll
    for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] = s_zero();
    // The loads of a tile walk the operand's contiguous axis first (uniform choice).
    const int a_kfast = a_k <= a_i;
    const int b_jfast = b_j <= b_k;
    for (ulong k0 = 0; k0 < Kn; k0 += BK) {
#pragma unroll
        for (uint e = tid; e < BM * BK; e += NT) {
            uint r = a_kfast ? e / BK : e % BM;
            uint kk = a_kfast ? e % BK : e / BM;
            ulong i = row0 + r, k = k0 + kk;
            As[kk][r] = (i < I && k < Kn) ? LOAD_A(A[aoff + i * a_i + k * a_k]) : s_zero();
        }
#pragma unroll
        for (uint e = tid; e < BN * BK; e += NT) {
            uint c = b_jfast ? e % BN : e / BK;
            uint kk = b_jfast ? e / BN : e % BK;
            ulong j = col0 + c, k = k0 + kk;
            Bs[kk][c] = (j < J && k < Kn) ? LOAD_B(B[boff + k * b_k + j * b_j]) : s_zero();
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        ulong rest = Kn - k0;
        if (rest >= BK) {
#pragma unroll
            for (uint kk = 0; kk < BK; kk++) {
                T ar[TM], br[TN];
#pragma unroll
                for (int m = 0; m < TM; m++) ar[m] = As[kk][ty + m * WY];
#pragma unroll
                for (int n = 0; n < TN; n++) br[n] = Bs[kk][tx + n * WX];
#pragma unroll
                for (int m = 0; m < TM; m++)
#pragma unroll
                    for (int n = 0; n < TN; n++) {
                        acc[m][n] = s_muladd(acc[m][n], ar[m], br[n]);
                    }
            }
        } else {
            // The last slice: only the k below K, in increasing order.
            uint kend = (uint)rest;
            for (uint kk = 0; kk < kend; kk++) {
                T ar[TM], br[TN];
#pragma unroll
                for (int m = 0; m < TM; m++) ar[m] = As[kk][ty + m * WY];
#pragma unroll
                for (int n = 0; n < TN; n++) br[n] = Bs[kk][tx + n * WX];
#pragma unroll
                for (int m = 0; m < TM; m++)
#pragma unroll
                    for (int n = 0; n < TN; n++) {
                        acc[m][n] = s_muladd(acc[m][n], ar[m], br[n]);
                    }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
    T beta = scalar_arg(beta_val, beta_buf, beta_on_device);
#pragma unroll
    for (int m = 0; m < TM; m++) {
        ulong i = row0 + ty + m * WY;
        if (i >= I) continue;
#pragma unroll
        for (int n = 0; n < TN; n++) {
            ulong j = col0 + tx + n * WX;
            if (j < J) {
                ulong ci = coff + i * c_i + j * c_j;
                STORE_C(ci, acc[m][n]);
            }
        }
    }
}
#endif  // BM

// gemm_rc (with -DRC=1 and the tile options of gemm_reg): the fast path of `Float32` products whose A has unit stride
// along k (a_k = 1) and B along j (b_j = 1), with I % BM = J % BN = K % BK = 0, K > 0, every offset below 2^32, and
// A's and B's offsets, row strides and batch strides multiples of 4 (`gemm_rc_kernel` and its caller in
// `c/numleanopencl_gemm.c` check), so that their rows are read as aligned float4. No bounds checks, 32-bit offsets, the
// next k-tile's loads in flight in registers while this one is computed (two local buffers, one barrier per tile), the
// local tiles stored as float4 and the work item's TM rows and TN columns in groups of 4 contiguous indices, read as
// one `ld.shared.v4` each (`vload4` from a `float` array is split into scalar loads: the alignment is not known). Every
// output still adds A[i,k] * B[k,j] for k = 0, 1, … in order (s_muladd): the bits of gemm_tiled. Measured on an
// RTX 5070 Ti (2.86 GHz, 70 SMs; separate multiply and add peak 24.7 TFLOP/s, fused 48): 19.2-19.7 TFLOP/s at
// 4096-8192 exact (128 x 64, BK = 16), 31-33 with USE_FMA (64 x 128, BK = 8); gemm_reg 13.1 resp. 14.6.
#if defined(BM) && !IS_COMPLEX && defined(RC)
#define RC_WX (BN / TN)
#define RC_WY (BM / TM)
#define RC_NT (RC_WX * RC_WY)
// float4 loads per work item and tile: A is BM x BK (k contiguous), B is BK x BN (j contiguous)
#define RC_NA (BM * BK / 4 / RC_NT)
#define RC_NB (BK * BN / 4 / RC_NT)
__kernel __attribute__((reqd_work_group_size(RC_WX, RC_WY, 1)))
void gemm_rc(__global const T* A, ulong aoff, ulong a_i, ulong a_k, __global const T* B, ulong boff,
             ulong b_k, ulong b_j, __global T* C, ulong coff, ulong c_i, ulong c_j, ulong I, ulong J,
             ulong Kn, ulong a_b, ulong b_b, ulong c_b, T alpha_val, __global const T* alpha_buf, int alpha_on_device,
             T beta_val, __global const T* beta_buf, int beta_on_device) {
    __local float4 As[2][BK][BM / 4];
    __local float4 Bs[2][BK][BN / 4];
    const uint tx = (uint)get_local_id(0);
    const uint ty = (uint)get_local_id(1);
    const uint tid = ty * RC_WX + tx;
    const uint bidx = (uint)get_group_id(2);
    const uint ai_ = (uint)a_i, bk_ = (uint)b_k;
    // this work item's float4 loads: A rows ar_q, k offset ak; B rows bk_q, column bc
    const uint ak = (tid % (BK / 4)) * 4;
    const uint arow = tid / (BK / 4);
    const uint bc = (tid % (BN / 4)) * 4;
    const uint brow = tid / (BN / 4);
    __global const float* Ab = A + (uint)aoff + bidx * (uint)a_b + ((uint)get_group_id(1) * BM + arow) * ai_ + ak;
    __global const float* Bb = B + (uint)boff + bidx * (uint)b_b + brow * bk_ + (uint)get_group_id(0) * BN + bc;
    float4 pa[RC_NA], pb[RC_NB];
#define RC_LOAD(t)                                                                                          \
    do {                                                                                                    \
        _Pragma("unroll") for (uint q = 0; q < RC_NA; q++)                                                  \
            pa[q] = *(__global const float4*)(Ab + q * (RC_NT / (BK / 4)) * ai_ + (t) * BK);               \
        _Pragma("unroll") for (uint q = 0; q < RC_NB; q++)                                                  \
            pb[q] = *(__global const float4*)(Bb + (q * (RC_NT / (BN / 4)) + (t) * BK) * bk_);             \
    } while (0)
#define RC_STORE(buf)                                                                                       \
    do {                                                                                                    \
        _Pragma("unroll") for (uint q = 0; q < RC_NA; q++) {                                                \
            uint r = arow + q * (RC_NT / (BK / 4));                                                         \
            __local float* as_ = (__local float*)As[buf];                                                   \
            as_[ak * BM + r] = pa[q].x;                                                                     \
            as_[(ak + 1) * BM + r] = pa[q].y;                                                               \
            as_[(ak + 2) * BM + r] = pa[q].z;                                                               \
            as_[(ak + 3) * BM + r] = pa[q].w;                                                               \
        }                                                                                                   \
        _Pragma("unroll") for (uint q = 0; q < RC_NB; q++)                                                  \
            Bs[buf][brow + q * (RC_NT / (BN / 4))][bc / 4] = pb[q];                                         \
    } while (0)
    float acc[TM][TN];
#pragma unroll
    for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] = 0.0f;
    const uint ntiles = (uint)Kn / BK;
    RC_LOAD(0);
    RC_STORE(0);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint t = 0; t < ntiles; t++) {
        const uint cur = t & 1;
        if (t + 1 < ntiles) RC_LOAD(t + 1);
#pragma unroll
        for (uint kk = 0; kk < BK; kk++) {
            float ar[TM], br[TN];
#pragma unroll
            for (int g = 0; g < TM / 4; g++) {
                float4 v = As[cur][kk][ty + g * RC_WY];
                ar[4 * g] = v.x; ar[4 * g + 1] = v.y; ar[4 * g + 2] = v.z; ar[4 * g + 3] = v.w;
            }
#pragma unroll
            for (int g = 0; g < TN / 4; g++) {
                float4 v = Bs[cur][kk][tx + g * RC_WX];
                br[4 * g] = v.x; br[4 * g + 1] = v.y; br[4 * g + 2] = v.z; br[4 * g + 3] = v.w;
            }
#pragma unroll
            for (int m = 0; m < TM; m++)
#pragma unroll
                for (int n = 0; n < TN; n++) acc[m][n] = s_muladd(acc[m][n], ar[m], br[n]);
        }
        if (t + 1 < ntiles) RC_STORE(cur ^ 1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
    T beta = scalar_arg(beta_val, beta_buf, beta_on_device);
    const uint row0 = (uint)get_group_id(1) * BM, col0 = (uint)get_group_id(0) * BN;
    const uint cbase = (uint)coff + bidx * (uint)c_b;
#pragma unroll
    for (int m = 0; m < TM; m++) {
        uint i = row0 + ty * 4 + (m / 4) * 4 * RC_WY + (m % 4);
#pragma unroll
        for (int n = 0; n < TN; n++) {
            uint j = col0 + tx * 4 + (n / 4) * 4 * RC_WX + (n % 4);
            uint ci = cbase + i * (uint)c_i + j * (uint)c_j;
            STORE_C(ci, acc[m][n]);
        }
    }
}
#endif

// gemm_rg (with -DRG=1 and the tile options of gemm_reg, TM = TN = 8): gemm_rc's pipeline (the next k-tile's loads in
// flight in registers, two local buffers, float4 local reads) for `Float32` products of any shape and any strides:
// scalar loads through a per-work-item pointer advanced by one k-tile per step, so it covers what gemm_rc's float4
// reads exclude (sizes that are not multiples of the tile, unaligned rows, transposed operands). Each operand's loads
// walk its contiguous axis across the work items (`a_kfast`, `b_jfast`, uniform). Work-groups inside the output and
// k-tiles inside `K` load without bounds checks; the others zero-pad: positions of `A` outside it load `-0`, of `B`
// `+0`. Every padded product that reaches a written output is `(-0)·(+0) = -0` (`k ≥ K`), and `x + (-0) = x` and
// `fma(-0, +0, x) = x` for every `x` (round to nearest, `±0` included), so each written output is still the fold
// `acc + A[i,k]·B[k,j]` over `k = 0, 1, …, K - 1` in order: the bits of gemm_tiled, separate or fused. 32-bit indices:
// the caller checks that every index the kernel forms is below 2^32 (`c/numleanopencl_gemm.c`). Local rows padded by
// 4 floats (the scalar stores of a k-fast operand would otherwise hit one bank 8 times). Measured on an RTX 5070 Ti
// at 128 x 128, BK = 16 (256 work items, 127 registers): 4095³ 18.7 TFLOP/s exact and 27.6 fused (gemm_reg 13.6 and
// 15.2), 2047³ 17.4 and 26.0 (13.0 and 14.7).
#if defined(BM) && !IS_COMPLEX && defined(RG)
#define G_WX (BN / TN)
#define G_WY (BM / TM)
#define G_NT (G_WX * G_WY)
#define G_NA (BM * BK / G_NT)
#define G_NB (BK * BN / G_NT)
#define G_BMP (BM + 4)
#define G_BNP (BN + 4)
#if G_NT % BK || G_NT % BM || G_NT % BN || TM != 8 || TN != 8
#error "gemm_rg: unsupported tile"
#endif
__kernel __attribute__((reqd_work_group_size(G_WX, G_WY, 1)))
void gemm_rg(__global const T* A, ulong aoff, ulong a_i, ulong a_k, __global const T* B, ulong boff,
             ulong b_k, ulong b_j, __global T* C, ulong coff, ulong c_i, ulong c_j, ulong I, ulong J,
             ulong Kn, ulong a_b, ulong b_b, ulong c_b, T alpha_val, __global const T* alpha_buf, int alpha_on_device,
             T beta_val, __global const T* beta_buf, int beta_on_device) {
    __local float4 As[2][BK][G_BMP / 4];
    __local float4 Bs[2][BK][G_BNP / 4];
    const uint tx = (uint)get_local_id(0);
    const uint ty = (uint)get_local_id(1);
    const uint tid = ty * G_WX + tx;
    const uint bidx = (uint)get_group_id(2);
    const uint I_ = (uint)I, J_ = (uint)J, K_ = (uint)Kn;
    const uint row0 = (uint)get_group_id(1) * BM, col0 = (uint)get_group_id(0) * BN;
    const uint ai_ = (uint)a_i, ak_ = (uint)a_k, bk_ = (uint)b_k, bj_ = (uint)b_j;
    // load q of this work item: A element (row0 + ar0 + q·adr, k0 + akk0 + q·adk), B element (k0 + bkk0 + q·bdk,
    // col0 + bc0 + q·bdc); consecutive work items along the operand's contiguous axis
    const int a_kfast = a_k <= a_i;
    const uint ar0 = a_kfast ? tid / BK : tid % BM;
    const uint akk0 = a_kfast ? tid % BK : tid / BM;
    const uint adr = a_kfast ? G_NT / BK : 0, adk = a_kfast ? 0 : G_NT / BM;
    const int b_jfast = b_j <= b_k;
    const uint bc0 = b_jfast ? tid % BN : tid / BK;
    const uint bkk0 = b_jfast ? tid / BN : tid % BK;
    const uint bdc = b_jfast ? 0 : G_NT / BK, bdk = b_jfast ? G_NT / BN : 0;
    const uint astep = adr * ai_ + adk * ak_, bstep = bdk * bk_ + bdc * bj_;
    __global const float* pA = A + ((uint)aoff + bidx * (uint)a_b + (row0 + ar0) * ai_ + akk0 * ak_);
    __global const float* pB = B + ((uint)boff + bidx * (uint)b_b + bkk0 * bk_ + (col0 + bc0) * bj_);
    const uint atile = BK * ak_, btile = BK * bk_;
    const int interior = row0 + BM <= I_ && col0 + BN <= J_;
    const uint nfull = K_ / BK, ntiles = (K_ + BK - 1) / BK;
    float pa[G_NA], pb[G_NB];
#define RG_LOAD(t)                                                                                          \
    do {                                                                                                    \
        if (interior && (t) < nfull) {                                                                      \
            _Pragma("unroll") for (uint q = 0; q < G_NA; q++) pa[q] = pA[q * astep];                        \
            _Pragma("unroll") for (uint q = 0; q < G_NB; q++) pb[q] = pB[q * bstep];                        \
        } else {                                                                                            \
            _Pragma("unroll") for (uint q = 0; q < G_NA; q++) {                                             \
                uint r = row0 + ar0 + q * adr, k = (t) * BK + akk0 + q * adk;                               \
                pa[q] = (r < I_ && k < K_) ? pA[q * astep] : -0.0f;                                         \
            }                                                                                               \
            _Pragma("unroll") for (uint q = 0; q < G_NB; q++) {                                             \
                uint c = col0 + bc0 + q * bdc, k = (t) * BK + bkk0 + q * bdk;                               \
                pb[q] = (c < J_ && k < K_) ? pB[q * bstep] : 0.0f;                                          \
            }                                                                                               \
        }                                                                                                   \
        pA += atile;                                                                                        \
        pB += btile;                                                                                        \
    } while (0)
#define RG_STORE(buf)                                                                                       \
    do {                                                                                                    \
        __local float* as_ = (__local float*)As[buf];                                                       \
        __local float* bs_ = (__local float*)Bs[buf];                                                       \
        _Pragma("unroll") for (uint q = 0; q < G_NA; q++)                                                   \
            as_[(akk0 + q * adk) * G_BMP + ar0 + q * adr] = pa[q];                                          \
        _Pragma("unroll") for (uint q = 0; q < G_NB; q++)                                                   \
            bs_[(bkk0 + q * bdk) * G_BNP + bc0 + q * bdc] = pb[q];                                          \
    } while (0)
    float acc[TM][TN];
#pragma unroll
    for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] = 0.0f;
    if (ntiles > 0) {
        RG_LOAD(0u);
        RG_STORE(0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint t = 0; t < ntiles; t++) {
        const uint cur = t & 1;
        if (t + 1 < ntiles) RG_LOAD(t + 1);
#pragma unroll
        for (uint kk = 0; kk < BK; kk++) {
            float ar[TM], br[TN];
#pragma unroll
            for (int g = 0; g < TM / 4; g++) {
                float4 v = As[cur][kk][ty + g * G_WY];
                ar[4 * g] = v.x; ar[4 * g + 1] = v.y; ar[4 * g + 2] = v.z; ar[4 * g + 3] = v.w;
            }
#pragma unroll
            for (int g = 0; g < TN / 4; g++) {
                float4 v = Bs[cur][kk][tx + g * G_WX];
                br[4 * g] = v.x; br[4 * g + 1] = v.y; br[4 * g + 2] = v.z; br[4 * g + 3] = v.w;
            }
#pragma unroll
            for (int m = 0; m < TM; m++)
#pragma unroll
                for (int n = 0; n < TN; n++) acc[m][n] = s_muladd(acc[m][n], ar[m], br[n]);
        }
        if (t + 1 < ntiles) RG_STORE(cur ^ 1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    T alpha = scalar_arg(alpha_val, alpha_buf, alpha_on_device);
    T beta = scalar_arg(beta_val, beta_buf, beta_on_device);
    const uint cbase = (uint)coff + bidx * (uint)c_b;
#pragma unroll
    for (int m = 0; m < TM; m++) {
        uint i = row0 + ty * 4 + (m / 4) * 4 * G_WY + (m % 4);
#pragma unroll
        for (int n = 0; n < TN; n++) {
            uint j = col0 + tx * 4 + (n / 4) * 4 * G_WX + (n % 4);
            if (i < I_ && j < J_) {
                uint ci = cbase + i * (uint)c_i + j * (uint)c_j;
                STORE_C(ci, acc[m][n]);
            }
        }
    }
}
#endif
