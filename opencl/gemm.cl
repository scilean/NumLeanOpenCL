// `tensorGemm` (plan rules 2, 5 and 8): `C[cmap (i, j)] := alpha * acc + beta * C[cmap (i, j)]` with
// `acc = 0; acc = acc + A[i, k] * B[k, j]` for `k = 0, 1, …, K - 1` in index order: exactly NumLean's
// `Vector.tensorGemm`, so the logical body is NumLean's generic `ArrayType.tensorGemm`.
//
// Build options (all required): those of `ring.cl` (-D T=<scalar type>, -D R=<its real type>,
// -D IS_COMPLEX=<0|1>) and -D TS=<tile size>.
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

// The value of a scalar argument (plan rule 2): `on_device ? buf[0] : val`.
static T scalar_arg(T val, __global const T* buf, int on_device) {
    return on_device ? buf[0] : val;
}

__kernel void gemm_tiled(__global const T* A, ulong aoff, ulong a_i, ulong a_k, __global const T* B, ulong boff,
                         ulong b_k, ulong b_j, __global T* C, ulong coff, ulong c_i, ulong c_j, ulong I, ulong J,
                         ulong Kn, T alpha_val, __global const T* alpha_buf, int alpha_on_device, T beta_val,
                         __global const T* beta_buf, int beta_on_device) {
    __local T As[TS][TS];
    __local T Bs[TS][TS];
    uint lj = (uint)get_local_id(0);
    uint li = (uint)get_local_id(1);
    ulong j = (ulong)get_group_id(0) * TS + lj;
    ulong i = (ulong)get_group_id(1) * TS + li;
    T acc = s_zero();
    for (ulong k0 = 0; k0 < Kn; k0 += TS) {
        ulong ka = k0 + lj;
        ulong kb = k0 + li;
        As[li][lj] = (i < I && ka < Kn) ? A[aoff + i * a_i + ka * a_k] : s_zero();
        Bs[li][lj] = (kb < Kn && j < J) ? B[boff + kb * b_k + j * b_j] : s_zero();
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
        T a = s_mul(alpha, acc);
        T b = s_mul(beta, C[ci]);
        C[ci] = s_add(a, b);
    }
}

// Split-K (small outputs with a long `k`, chosen on the host from the shape only, `c/numleanopencl_gemm.c`): the
// `k` range is cut into `splits` slices of `chunk = ⌈K / splits⌉`. `gemm_splitk_partial` is `gemm_tiled` over one
// slice (dimension 2 of the grid), the terms of `k` in the slice in increasing order from `0`, written to
// `partials[(s·I + i)·J + j]`; `gemm_splitk_final`, one work item per output, adds the slices' partials in slice
// order from `0` and writes `C = alpha * acc + beta * C`. The order is a function of the shape only.
__kernel void gemm_splitk_partial(__global const T* A, ulong aoff, ulong a_i, ulong a_k, __global const T* B,
                                  ulong boff, ulong b_k, ulong b_j, __global T* C, ulong coff, ulong c_i, ulong c_j,
                                  ulong I, ulong J, ulong Kn, T alpha_val, __global const T* alpha_buf,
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
        As[li][lj] = (i < I && ka < kend_all) ? A[aoff + i * a_i + ka * a_k] : s_zero();
        Bs[li][lj] = (kb < kend_all && j < J) ? B[boff + kb * b_k + j * b_j] : s_zero();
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
                                ulong I, ulong J, ulong Kn, T alpha_val, __global const T* alpha_buf,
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
    T a = s_mul(alpha, acc);
    T b = s_mul(beta, C[ci]);
    C[ci] = s_add(a, b);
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
              ulong Kn, T alpha_val, __global const T* alpha_buf, int alpha_on_device, T beta_val,
              __global const T* beta_buf, int beta_on_device) {
    __local T As[BK][BM];
    __local T Bs[BK][BN];
    const uint tx = (uint)get_local_id(0);
    const uint ty = (uint)get_local_id(1);
    const uint tid = ty * WX + tx;
    const ulong row0 = (ulong)get_group_id(1) * BM;
    const ulong col0 = (ulong)get_group_id(0) * BN;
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
            As[kk][r] = (i < I && k < Kn) ? A[aoff + i * a_i + k * a_k] : s_zero();
        }
#pragma unroll
        for (uint e = tid; e < BN * BK; e += NT) {
            uint c = b_jfast ? e % BN : e / BK;
            uint kk = b_jfast ? e / BN : e % BK;
            ulong j = col0 + c, k = k0 + kk;
            Bs[kk][c] = (j < J && k < Kn) ? B[boff + k * b_k + j * b_j] : s_zero();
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
                T a = s_mul(alpha, acc[m][n]);
                T b = s_mul(beta, C[ci]);
                C[ci] = s_add(a, b);
            }
        }
    }
}
#endif  // BM
