module

public import NumLeanOpenCL.Data.Ring.Basic

/-!
# `tensorGemm` as a tiled local-memory kernel

`CLScalar.tensorGemm alpha beta A amap B bmap C cmap hcmap` on `(CL K)^[_]` runs the kernel
`gemm_tiled` of `opencl/gemm.cl` (`c/numleanopencl_gemm.c`): `C[cmap (i, j)] := alpha * acc + beta *
C[cmap (i, j)]`, where `acc` starts at `0` and adds `A[amap (i, k)] * B[bmap (k, j)]` for `k` in index order.
That is exactly NumLean's `Vector.tensorGemm`, so the logical body is NumLean's generic
`ArrayType.tensorGemm` at `Ks := CLBuffer K` and no GPU specification is needed
(`toVector_tensorGemm`). The tiles only stage the operands in local memory: every output still adds its
terms in increasing `k`, never adding out-of-range tile positions, so the bits do not depend on the tile
size.

The layers are those of `Elementwise.lean`: the launcher `tensorGemmRaw`, the safe `tensorGemmBuf` (the `data`
of the generic operation) `implemented_by` the descriptor building, and the wrapper rebuilt with
`tensorOfBuffer`. The descriptor gives the three axis groups `is`, `js`, `ks` with the strides of each
operand (`amap.stride.fst`/`.snd` etc., as NumLean's `ArrayType.tensorGemmImpl`); groups that do not
normalise to one axis are packed in C (data movement only). `alpha`, `beta` are dual scalars; `C` is
consumed (in place when exclusive). No output: no OpenCL call; `K = 0`: `alpha * 0 + beta * C`.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor Interfaces.Algebra
open CLBuffer (loopShape loopStrides)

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
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]

-- As in `Elementwise.lean`, every declaration takes the ring instances explicitly.

/-- Run-time body of `tensorGemmBuf`: the three groups and one call of `tensorGemmRaw`. -/
@[inline] unsafe def tensorGemmBufImpl {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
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
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) : CLBuffer K :=
  (ArrayType.tensorGemm alpha beta A amap B bmap C cmap hcmap).data

theorem size_tensorGemmBuf {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    (tensorGemmBuf alpha beta A amap B bmap C cmap hcmap).size = cn :=
  size_data_eq _

/-- Run-time body of `tensorGemm`: `tensorGemmBuf` with its size proof. -/
def tensorGemmImpl {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    (CL K)^[cn] :=
  tensorOfBuffer (tensorGemmBuf alpha beta A amap B bmap C cmap hcmap)
    (size_tensorGemmBuf alpha beta A amap B bmap C cmap hcmap)

/-- `C[cmap (i, j)] := alpha * ∑ₖ A[amap (i, k)] * B[bmap (k, j)] + beta * C[cmap (i, j)]` on device
tensors, the sum in index order. Logically NumLean's generic `ArrayType.tensorGemm` at
`Ks := CLBuffer K`; at run time one launch of the tiled kernel (dual `alpha`/`beta`, no sync), in place when
`C` is exclusive. -/
@[expose, implemented_by tensorGemmImpl]
def tensorGemm {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    (CL K)^[cn] :=
  ArrayType.tensorGemm alpha beta A amap B bmap C cmap hcmap

/-- The logical body of `tensorGemm` is NumLean's `Vector.tensorGemm` on the specification vectors. -/
theorem toVector_tensorGemm {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod is ks) h(an))
    (B : (CL K)^[bn]) (bmap : Layout (.prod ks js) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    (tensorGemm alpha beta A amap B bmap C cmap hcmap).toVector =
      Vector.tensorGemm alpha beta A.toVector amap B.toVector bmap C.toVector cmap hcmap :=
  ArrayType.toVector_tensorGemm alpha beta A amap B bmap C cmap hcmap

end CLScalar

end NumLean
