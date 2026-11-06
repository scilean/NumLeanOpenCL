module

public import NumLeanOpenCL.Data.Ring.Admissible

/-!
# `tensorGemm` as a tiled local-memory kernel

`CLScalar.tensorGemm alpha beta A amap B bmap C cmap hcmap` on `(CL K)^[_]` runs `gemm_tiled` or the
register-blocked `gemm_reg` of `opencl/gemm.cl` (`c/numleanopencl_gemm.c`): `C[cmap (i, j)] := alpha * acc +
beta * C[cmap (i, j)]` with `acc = Σₖ A[amap (i, k)] * B[bmap (k, j)]`. Its logical body is an admissible
value (`Data/Ring/Admissible.lean`): `Tensor.ofHost` of `Classical.choose` of "some lawful host kernel's
result exists", so the only provable fact is `tensorGemm_admissible` and the kernels may use any order. The
current kernels add the terms of each output in increasing `k` (NumLean's `Vector.tensorGemm`), and the
tests compare bit for bit against it, except for small outputs with a long `k`, which split `k` into slices
added in slice order (split-K, a function of the shape only; checked by the rounding bound).

The layers are those of `Elementwise.lean`: the launcher `tensorGemmRaw`, the safe `tensorGemmBuf` (the `data`
of the logical value) `implemented_by` the descriptor building, and the wrapper rebuilt with
`tensorOfBuffer`. The descriptor gives the three axis groups `is`, `js`, `ks` with the strides of each
operand (`amap.stride.fst`/`.snd` etc., as NumLean's `ArrayType.tensorGemmImpl`); groups that do not
normalise to one axis are packed in C (data movement only). `alpha`, `beta` are dual scalars; `C` is
consumed (in place when exclusive). No output: no OpenCL call; `K = 0`: `alpha * 0 + beta * C`.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor Interfaces.Algebra
open OpenCL (loopShape loopStrides)

section Raw

-- The `…Raw` externs keep `KCL`: an `OpenCLType` binder would become an extern argument.
variable {K : Type} {KCL : Type}

/-- The launcher behind `tensorGemm` (`c/numleanopencl_gemm.c`, kernel `gemm_tiled`): for every `(i, j)`
below `isExtents × jsExtents`, `C[cOff + i·cIs + j·cJs] := alpha * acc + beta * C[…]` with `acc` the fold
from `0` of `A[aOff + i·aIs + k·aKs] * B[bOff + k·bKs + j·bJs]` over `k` below `ksExtents` in row-major
order. `alpha`, `beta`, `A`, `B` are borrowed, `C` consumed. Only `tensorGemmBufImpl` calls it. -/
@[extern "numleanopencl_ring_gemm"]
unsafe def tensorGemmRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind : UInt32)
    (_alpha _beta : @& KCL) (_A _B : @& CLBuffer K) (C : CLBuffer K)
    (_isExtents _jsExtents _ksExtents : @& Array USize) (_aOff : USize) (_aIs _aKs : @& Array USize)
    (_bOff : USize) (_bKs _bJs : @& Array USize) (_cOff : USize) (_cIs _cJs : @& Array USize) :
    CLBuffer K :=
  C

end Raw

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]

-- As in `Elementwise.lean`, every declaration takes the ring instances explicitly.

/-- The logical value of `tensorGemm`: an admissible host result (`CLRoundingSpec.GemmOK`) on the host data,
moved to the device. Not run: `tensorGemmBuf` and `tensorGemm` are `implemented_by` the kernel. -/
noncomputable def tensorGemmSpec {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) : (CL K)^[cn] :=
  Tensor.ofHost (Classical.choose (CLRoundingSpec.gemmOK_exists (OpenCLType.toHost alpha)
    (OpenCLType.toHost beta) (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) B) bmap
    (Tensor.toHost (X := K) C) cmap hcmap))

/-- Run-time body of `tensorGemmBuf`: the three groups and one call of `tensorGemmRaw`. -/
@[inline] unsafe def tensorGemmBufImpl {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (_hcmap : cmap.Injective) : CLBuffer K :=
  let aIs := (loopStrides (amap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let aKs := (loopStrides (amap.stride.snd.toVector.map (·.toScalar.toUSize))).toArray
  let bKs := (loopStrides (bmap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let bJs := (loopStrides (bmap.stride.snd.toVector.map (·.toScalar.toUSize))).toArray
  let cIs := (loopStrides (cmap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let cJs := (loopStrides (cmap.stride.snd.toVector.map (·.toScalar.toUSize))).toArray
  tensorGemmRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K)) alpha beta A.data B.data C.data
    (layoutExtents is) (layoutExtents js) (layoutExtents ks)
    (layoutOffset amap) aIs aKs (layoutOffset bmap) bKs bJs (layoutOffset cmap) cIs cJs

/-- The storage of `tensorGemm …`; at run time one launch of `gemm_tiled` (plus the copies of packed
operands), in place when the storage of `C` is exclusive. -/
@[implemented_by tensorGemmBufImpl]
def tensorGemmBuf {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) : CLBuffer K :=
  (tensorGemmSpec alpha beta A amap B bmap C cmap hcmap).data

theorem size_tensorGemmBuf {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    (tensorGemmBuf alpha beta A amap B bmap C cmap hcmap).size = cn :=
  size_data_eq _

/-- Run-time body of `tensorGemm`: `tensorGemmBuf` with its size proof. -/
def tensorGemmImpl {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    (CL K)^[cn] :=
  tensorOfBuffer (tensorGemmBuf alpha beta A amap B bmap C cmap hcmap)
    (size_tensorGemmBuf alpha beta A amap B bmap C cmap hcmap)

/-- `C[cmap (i, j)] := alpha * ∑ₖ A[amap (i, k)] * B[bmap (k, j)] + beta * C[cmap (i, j)]` on device
tensors, in an unspecified order: logically an admissible value (`tensorGemm_admissible`); at run time one
kernel launch (dual `alpha`/`beta`, no sync), in place when `C` is exclusive. -/
@[expose, implemented_by tensorGemmImpl]
def tensorGemm {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    (CL K)^[cn] :=
  tensorGemmSpec alpha beta A amap B bmap C cmap hcmap

/-- `tensorGemm` brought to the host is what some lawful host kernel returns on the host data. -/
theorem tensorGemm_admissible {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    CLRoundingSpec.GemmOK (OpenCLType.toHost alpha) (OpenCLType.toHost beta) (Tensor.toHost (X := K) A) amap
      (Tensor.toHost (X := K) B) bmap (Tensor.toHost (X := K) C) cmap hcmap
      (Tensor.toHost (X := K) (tensorGemm alpha beta A amap B bmap C cmap hcmap)) := by
  rw [tensorGemm, tensorGemmSpec, Tensor.toHost_ofHost]
  exact Classical.choose_spec (CLRoundingSpec.gemmOK_exists _ _ _ _ _ _ _ _ _)

end CLScalar

end NumLean
