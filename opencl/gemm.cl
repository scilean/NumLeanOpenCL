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
            T term = s_mul(As[li][kk], Bs[kk][lj]);
            acc = s_add(acc, term);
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
