/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Ring.Admissible

/-!
# `tensorGemm` as a tiled local-memory kernel

`CLScalar.tensorGemm conjA conjB alpha beta A amap B bmap C cmap hcmap` on `(CL K)^[_]` (NumLean's signature:
a batch `bs`, conjugation flags, `beta : Option`) runs `gemm_tiled`, the register-blocked `gemm_reg` or its unit-stride fast
path `gemm_rc` of `opencl/gemm.cl` (`c/numleanopencl_gemm.c`): `C[cmap (b, i, j)] := alpha * acc + beta * C[cmap (b, i, j)]`
(`beta = none`: `alpha * acc`, `C` not read) with `acc = Σₖ op(A)[amap (b, i, k)] * op(B)[bmap (b, k, j)]`,
`op` reading the entries as `star a` under the flags. `tensorGemmNew` is the same product into a fresh dense
row-major output (allocated by the extern, not filled). Its logical body is an admissible
value (`Data/Ring/Admissible.lean`): `Tensor.ofHost` of `Classical.choose` of "some lawful host kernel's
result exists", so the only provable fact is `tensorGemm_admissible` and the kernels may use any order. The
current kernels add the terms of each output in increasing `k` (NumLean's `Vector.tensorGemm`), and the
tests compare bit for bit against it, except for small outputs with a long `k`, which split `k` into slices
added in slice order (split-K, a function of the shape only; checked by the rounding bound).

The layers are those of `Elementwise.lean`: the launcher `tensorGemmRaw`, the safe `tensorGemmBuf` (the `data`
of the logical value) `implemented_by` the descriptor building, and the wrapper rebuilt with
`tensorOfBuffer`. The descriptor gives the four axis groups `bs`, `is`, `js`, `ks` with the strides of each
operand (`amap.stride.fst` the batch, `amap.stride.snd.fst`/`.snd.snd` the matrix axes, as NumLean's
`ArrayType.tensorGemmImpl`); the batch is a grid dimension of the kernel, or a host loop where it does not
normalise to one axis (see the C file); matrix groups that do not normalise to one axis are packed in C (data
movement only). `alpha`, `beta` are dual scalars; `C` is consumed (in place when exclusive). No output: no
OpenCL call; `K = 0`: `alpha * 0 (+ beta * C)`.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor
open OpenCL (loopShape loopStrides)

section Raw

-- The `…Raw` externs keep `KCL`: an `OpenCLType` binder would become an extern argument.
variable {K : Type} {KCL : Type}

/-- The launcher behind `tensorGemm` (`c/numleanopencl_gemm.c`): for every batch index `b` below `bsExtents`
and `(i, j)` below `isExtents × jsExtents`, `C[cOff + b·cBs + i·cIs + j·cJs] := alpha * acc + beta * C[…]`
(`hasBeta = 0`: `alpha * acc`, `C` not read) with `acc` the fold from `0` of
`op(A)[aOff + b·aBs + i·aIs + k·aKs] * op(B)[bOff + b·bBs + k·bKs + j·bJs]` over `k` below `ksExtents` in
row-major order, `op` conjugating under `conjA`/`conjB`. `alpha`, `beta`, `A`, `B` are borrowed, `C`
consumed. Only `tensorGemmBufImpl` calls it. -/
@[extern "numleanopencl_ring_gemm"]
unsafe def tensorGemmRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind : UInt32)
    (_conjA _conjB _hasBeta : UInt8) (_alpha _beta : @& KCL) (_A _B : @& CLBuffer K) (C : CLBuffer K)
    (_bsExtents _isExtents _jsExtents _ksExtents : @& Array USize) (_aOff : USize)
    (_aBs _aIs _aKs : @& Array USize) (_bOff : USize) (_bBs _bKs _bJs : @& Array USize) (_cOff : USize)
    (_cBs _cIs _cJs : @& Array USize) : CLBuffer K :=
  C

/-- The launcher behind `tensorGemmNew` (`c/numleanopencl_gemm.c`): `tensorGemmRaw` with `beta = none` into a
fresh buffer of `count` elements with offset `0` and the strides `cBs`, `cIs`, `cJs`. Only
`tensorGemmNewBufImpl` calls it; the logical value is never used at run time. -/
@[extern "numleanopencl_ring_gemm_new"]
unsafe def tensorGemmNewRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e]
    (_kind : UInt32) (_conjA _conjB : UInt8) (_alpha : @& KCL) (A _B : @& CLBuffer K) (_count : USize)
    (_bsExtents _isExtents _jsExtents _ksExtents : @& Array USize) (_aOff : USize)
    (_aBs _aIs _aKs : @& Array USize) (_bOff : USize) (_bBs _bKs _bJs : @& Array USize)
    (_cBs _cIs _cJs : @& Array USize) : CLBuffer K :=
  A

end Raw

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]

-- As in `Elementwise.lean`, every declaration takes the ring instances explicitly.

section Gemm

/-- The logical value of `tensorGemm`: an admissible host result (`CLRoundingSpec.GemmOK`) on the host data,
moved to the device. Not run: `tensorGemmBuf` and `tensorGemm` are `implemented_by` the kernel. -/
noncomputable def tensorGemmSpec {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hcmap : cmap.Injective) : (CL K)^[cn] :=
  Tensor.ofHost (Classical.choose (CLRoundingSpec.gemmOK_exists conjA conjB (OpenCLType.toHost alpha)
    (beta.map OpenCLType.toHost) (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) B) bmap
    (Tensor.toHost (X := K) C) cmap hcmap))

/-- Run-time body of `tensorGemmBuf`: the four groups and one call of `tensorGemmRaw`. -/
@[inline] unsafe def tensorGemmBufImpl {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (beta : Option (CL K))
    (A : (CL K)^[an]) (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn])
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (C : (CL K)^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn))
    (_hcmap : cmap.Injective) : CLBuffer K :=
  let aBs := (loopStrides (amap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let aIs := (loopStrides (amap.stride.snd.fst.toVector.map (·.toScalar.toUSize))).toArray
  let aKs := (loopStrides (amap.stride.snd.snd.toVector.map (·.toScalar.toUSize))).toArray
  let bBs := (loopStrides (bmap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let bKs := (loopStrides (bmap.stride.snd.fst.toVector.map (·.toScalar.toUSize))).toArray
  let bJs := (loopStrides (bmap.stride.snd.snd.toVector.map (·.toScalar.toUSize))).toArray
  let cBs := (loopStrides (cmap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let cIs := (loopStrides (cmap.stride.snd.fst.toVector.map (·.toScalar.toUSize))).toArray
  let cJs := (loopStrides (cmap.stride.snd.snd.toVector.map (·.toScalar.toUSize))).toArray
  tensorGemmRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K)) conjA.toUInt8 conjB.toUInt8
    beta.isSome.toUInt8 alpha (beta.getD alpha) A.data B.data C.data
    (layoutExtents bs) (layoutExtents is) (layoutExtents js) (layoutExtents ks)
    (layoutOffset amap) aBs aIs aKs (layoutOffset bmap) bBs bKs bJs (layoutOffset cmap) cBs cIs cJs

/-- The storage of `tensorGemm …`; at run time one launch (or one per batch index, see the C file), in place
when the storage of `C` is exclusive. -/
@[implemented_by tensorGemmBufImpl]
def tensorGemmBuf {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hcmap : cmap.Injective) : CLBuffer K :=
  (tensorGemmSpec conjA conjB alpha beta A amap B bmap C cmap hcmap).data

theorem size_tensorGemmBuf {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hcmap : cmap.Injective) :
    (tensorGemmBuf conjA conjB alpha beta A amap B bmap C cmap hcmap).size = cn :=
  size_data_eq _

/-- Run-time body of `tensorGemm`: `tensorGemmBuf` with its size proof. -/
def tensorGemmImpl {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hcmap : cmap.Injective) : (CL K)^[cn] :=
  tensorOfBuffer (tensorGemmBuf conjA conjB alpha beta A amap B bmap C cmap hcmap)
    (size_tensorGemmBuf conjA conjB alpha beta A amap B bmap C cmap hcmap)

/-- `C[cmap (b, i, j)] := alpha * ∑ₖ op(A)[amap (b, i, k)] * op(B)[bmap (b, k, j)] + beta * C[cmap (b, i, j)]`
(`beta = none`: `C` not read) on device tensors, in an unspecified order: logically an admissible value
(`tensorGemm_admissible`); at run time one kernel launch for a batch of at most one axis (dual `alpha`/`beta`,
no sync), in place when `C` is exclusive. -/
@[expose, implemented_by tensorGemmImpl]
def tensorGemm {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hcmap : cmap.Injective) : (CL K)^[cn] :=
  tensorGemmSpec conjA conjB alpha beta A amap B bmap C cmap hcmap

/-- `tensorGemm` brought to the host is what some lawful host kernel returns on the host data. -/
theorem tensorGemm_admissible {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : (CL K)^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hcmap : cmap.Injective) :
    CLRoundingSpec.GemmOK conjA conjB (OpenCLType.toHost alpha) (beta.map OpenCLType.toHost)
      (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) B) bmap (Tensor.toHost (X := K) C) cmap hcmap
      (Tensor.toHost (X := K) (tensorGemm conjA conjB alpha beta A amap B bmap C cmap hcmap)) := by
  rw [tensorGemm, tensorGemmSpec, Tensor.toHost_ofHost]
  exact Classical.choose_spec (CLRoundingSpec.gemmOK_exists _ _ _ _ _ _ _ _ _ _ _)

end Gemm

section GemmNew

/-- The logical value of `tensorGemmNew`: an admissible host result (`CLRoundingSpec.GemmNewOK`), moved to the
device. -/
noncomputable def tensorGemmNewSpec {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn])
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) : (CL K)^[(bs.prod (is.prod js)).numel] :=
  Tensor.ofHost (Classical.choose (CLRoundingSpec.gemmNewOK_exists conjA conjB (OpenCLType.toHost alpha)
    (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) B) bmap))

/-- Run-time body of `tensorGemmNewBuf`: the dense row-major strides of the output and one call of
`tensorGemmNewRaw`. -/
@[inline] unsafe def tensorGemmNewBufImpl {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn])
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) : CLBuffer K :=
  let aBs := (loopStrides (amap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let aIs := (loopStrides (amap.stride.snd.fst.toVector.map (·.toScalar.toUSize))).toArray
  let aKs := (loopStrides (amap.stride.snd.snd.toVector.map (·.toScalar.toUSize))).toArray
  let bBs := (loopStrides (bmap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let bKs := (loopStrides (bmap.stride.snd.fst.toVector.map (·.toScalar.toUSize))).toArray
  let bJs := (loopStrides (bmap.stride.snd.snd.toVector.map (·.toScalar.toUSize))).toArray
  let (cBs, cIs, cJs) := rowMajorStrides₃ (layoutExtents bs) (layoutExtents is) (layoutExtents js)
  tensorGemmNewRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K)) conjA.toUInt8 conjB.toUInt8 alpha
    A.data B.data (bs.prod (is.prod js)).numel.toUSize
    (layoutExtents bs) (layoutExtents is) (layoutExtents js) (layoutExtents ks)
    (layoutOffset amap) aBs aIs aKs (layoutOffset bmap) bBs bKs bJs cBs cIs cJs

/-- The storage of `tensorGemmNew …`; at run time one allocation and the launch(es) of `tensorGemm`, no fill. -/
@[implemented_by tensorGemmNewBufImpl]
def tensorGemmNewBuf {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn])
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) : CLBuffer K :=
  (tensorGemmNewSpec conjA conjB alpha A amap B bmap).data

theorem size_tensorGemmNewBuf {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn])
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
    (tensorGemmNewBuf conjA conjB alpha A amap B bmap).size = (bs.prod (is.prod js)).numel :=
  size_data_eq _

/-- Run-time body of `tensorGemmNew`. -/
def tensorGemmNewImpl {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn])
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) : (CL K)^[(bs.prod (is.prod js)).numel] :=
  tensorOfBuffer (tensorGemmNewBuf conjA conjB alpha A amap B bmap)
    (size_tensorGemmNewBuf conjA conjB alpha A amap B bmap)

/-- The batched product `alpha * op(A[b]) op(B[b])` into a fresh dense row-major tensor over `(b, i, j)`, in an
unspecified order: logically an admissible value (`tensorGemmNew_admissible`); at run time one allocation (not
filled) and the launch(es) of `tensorGemm` with `beta = none`. -/
@[expose, implemented_by tensorGemmNewImpl]
def tensorGemmNew {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn])
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) : (CL K)^[(bs.prod (is.prod js)).numel] :=
  tensorGemmNewSpec conjA conjB alpha A amap B bmap

/-- `tensorGemmNew` brought to the host is what some lawful host kernel returns on the host data. -/
theorem tensorGemmNew_admissible {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA conjB : Bool) (alpha : CL K) (A : (CL K)^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : (CL K)^[bn])
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
    CLRoundingSpec.GemmNewOK conjA conjB (OpenCLType.toHost alpha) (Tensor.toHost (X := K) A) amap
      (Tensor.toHost (X := K) B) bmap (Tensor.toHost (X := K) (tensorGemmNew conjA conjB alpha A amap B bmap)) := by
  rw [tensorGemmNew, tensorGemmNewSpec, Tensor.toHost_ofHost]
  exact Classical.choose_spec (CLRoundingSpec.gemmNewOK_exists _ _ _ _ _ _ _)

end GemmNew

end CLScalar

end NumLean
