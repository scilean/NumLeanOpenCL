/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.HandWritten.Ring.Reduce
public import NumLeanOpenCL.Spec.Gemv

/-!
# `tensorGemv` on the device

`CLScalar.tensorGemv conjA alpha beta A amap x xmap y ymap hymap` on `(CL K)^[_]` runs the kernels of
`opencl/gemv.cl` (`c/numleanopencl_ring.c`): `y[ymap i] := alpha * dot i + beta * y[ymap i]` at every row
`i`. Its logical body is an admissible value (`Data/Ring/Admissible.lean`): `Tensor.ofHost` of
`Classical.choose` of "some lawful host kernel's result exists", so the only provable fact is
`tensorGemv_admissible` and the kernels may use any order of the operations. The current kernels compute
`OpenCL.Spec.tensorGemv` (the sequential fold for rows of fewer than `gemvTreeMinCols` columns, one work
item per row; the 256-lane tree of one work-group otherwise), and the tests compare against it.

The layers are those of `Elementwise.lean`: the launcher `tensorGemvRaw`, the safe `tensorGemvBuf` (the
`data` of the logical value) `implemented_by` the descriptor building, and the wrapper rebuilt with
`tensorOfBuffer`. The descriptor splits `amap`'s strides into the row and the column part
(`amap.stride.fst`/`.snd`, as NumLean's `ArrayType.tensorGemvImpl`). `alpha` and `beta` are dual scalars;
`y` is consumed (in place when exclusive). No row: no OpenCL call; no column: `alpha * 0 + beta * y`.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor
open OpenCL (loopShape loopStrides)

section Raw

-- The `…Raw` externs keep `KCL`: an `OpenCLType` binder would become an extern argument.
variable {K : Type} {KCL : Type}

/-- The launcher behind `tensorGemv` (`c/numleanopencl_ring.c`, kernels `gemv_short`/`gemv_long`): for every
row `i` below `rowExtents`, `y[yOff + Σ i·yStride] := alpha * dot i + beta * y[…]`, with `dot i` over the
columns below `colExtents` of `op(A)[aOff + Σ i·aRowStride + Σ j·aColStride] * x[xOff + Σ j·xStride]`, the
sequential fold for `lgL = 0` and the 256-lane tree for `lgL = 8`; `op` conjugates under `conjA`, and
`hasBeta = 0` writes `alpha * dot i` without reading `y`. `alpha`, `beta`, `A`, `x` are borrowed, `y`
consumed. Only `tensorGemvBufImpl` calls it. -/
@[extern "numleanopencl_ring_gemv"]
unsafe def tensorGemvRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind _lgL : UInt32)
    (_conjA _hasBeta : UInt8) (_alpha _beta : @& KCL) (_A _x : @& CLBuffer K) (y : CLBuffer K) (_rowExtents _colExtents : @& Array USize)
    (_aOff : USize) (_aRowStrides _aColStrides : @& Array USize) (_xOff : USize)
    (_xStrides : @& Array USize) (_yOff : USize) (_yStrides : @& Array USize) : CLBuffer K :=
  y

/-- The launcher behind `tensorGemvNew` (`c/numleanopencl_ring.c`): `tensorGemvRaw` with `beta = none` into a
fresh buffer of `count` elements with offset `0` and the strides `yStrides`. Only `tensorGemvNewBufImpl` calls
it. -/
@[extern "numleanopencl_ring_gemv_new"]
unsafe def tensorGemvNewRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e]
    (_kind _lgL : UInt32) (_conjA : UInt8) (_alpha : @& KCL) (A _x : @& CLBuffer K) (_count : USize)
    (_rowExtents _colExtents : @& Array USize) (_aOff : USize) (_aRowStrides _aColStrides : @& Array USize)
    (_xOff : USize) (_xStrides _yStrides : @& Array USize) : CLBuffer K :=
  A

end Raw

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]

-- As in `Elementwise.lean`, every declaration takes the ring instances explicitly.

/-- The logical value of `tensorGemv`: an admissible host result (`CLRoundingSpec.GemvOK`) on the host data,
moved to the device. Not run: `tensorGemvBuf` and `tensorGemv` are `implemented_by` the kernel. -/
noncomputable def tensorGemvSpec {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : (CL K)^[yn] :=
  Tensor.ofHost (Classical.choose (CLRoundingSpec.gemvOK_exists conjA (OpenCLType.toHost alpha)
    (beta.map OpenCLType.toHost) (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) x) xmap
    (Tensor.toHost (X := K) y) ymap hymap))

/-- Run-time body of `tensorGemvBuf`: the row and column descriptors and one call of `tensorGemvRaw`. -/
@[inline] unsafe def tensorGemvBufImpl {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (_hymap : ymap.Injective) : CLBuffer K :=
  let aRowStrides := (loopStrides (amap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let aColStrides := (loopStrides (amap.stride.snd.toVector.map (·.toScalar.toUSize))).toArray
  tensorGemvRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K))
    (OpenCL.Spec.gemvLog2Lanes (HTuple.numel cols)).toUInt32 conjA.toUInt8 beta.isSome.toUInt8 alpha
    (beta.getD alpha) A.data x.data y.data
    (layoutExtents rows) (layoutExtents cols) (layoutOffset amap) aRowStrides aColStrides
    (layoutOffset xmap) (layoutStrides xmap) (layoutOffset ymap) (layoutStrides ymap)

/-- The storage of `tensorGemv …`; at run time one launch of `gemv_short` or `gemv_long` (per index of the
outer row axes), in place when the storage of `y` is exclusive. -/
@[implemented_by tensorGemvBufImpl]
def tensorGemvBuf {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : CLBuffer K :=
  (tensorGemvSpec conjA alpha beta A amap x xmap y ymap hymap).data

theorem size_tensorGemvBuf {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    (tensorGemvBuf conjA alpha beta A amap x xmap y ymap hymap).size = yn :=
  size_data_eq _

/-- Run-time body of `tensorGemv`: `tensorGemvBuf` with its size proof. -/
def tensorGemvImpl {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : (CL K)^[yn] :=
  tensorOfBuffer (tensorGemvBuf conjA alpha beta A amap x xmap y ymap hymap)
    (size_tensorGemvBuf conjA alpha beta A amap x xmap y ymap hymap)

/-- `y[ymap i] := alpha * dot i + beta * y[ymap i]` (`beta = none`: `y` not read; `dot i` over `op(A)`,
conjugated under `conjA`) on device tensors, in an unspecified order: logically
an admissible value (`tensorGemv_admissible`); at run time one kernel launch (dual `alpha`/`beta`, no sync),
in place when `y` is exclusive. -/
@[expose, implemented_by tensorGemvImpl]
def tensorGemv {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : (CL K)^[yn] :=
  tensorGemvSpec conjA alpha beta A amap x xmap y ymap hymap

/-- `tensorGemv` brought to the host is what some lawful host kernel returns on the host data. -/
theorem tensorGemv_admissible {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    CLRoundingSpec.GemvOK conjA (OpenCLType.toHost alpha) (beta.map OpenCLType.toHost) (Tensor.toHost (X := K) A) amap
      (Tensor.toHost (X := K) x) xmap (Tensor.toHost (X := K) y) ymap hymap
      (Tensor.toHost (X := K) (tensorGemv conjA alpha beta A amap x xmap y ymap hymap)) := by
  rw [tensorGemv, tensorGemvSpec, Tensor.toHost_ofHost]
  exact Classical.choose_spec (CLRoundingSpec.gemvOK_exists _ _ _ _ _ _ _ _ _ _)

/-! ### `tensorGemvNew`: into a fresh dense output -/

/-- The logical value of `tensorGemvNew`: an admissible host result (`CLRoundingSpec.GemvNewOK`), moved to the
device. -/
noncomputable def tensorGemvNewSpec {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) : (CL K)^[rows.numel] :=
  Tensor.ofHost (Classical.choose (CLRoundingSpec.gemvNewOK_exists conjA (OpenCLType.toHost alpha)
    (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) x) xmap))

/-- Run-time body of `tensorGemvNewBuf`: the dense row-major strides of the output and one call of
`tensorGemvNewRaw`. -/
@[inline] unsafe def tensorGemvNewBufImpl {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) : CLBuffer K :=
  let aRowStrides := (loopStrides (amap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let aColStrides := (loopStrides (amap.stride.snd.toVector.map (·.toScalar.toUSize))).toArray
  tensorGemvNewRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K))
    (OpenCL.Spec.gemvLog2Lanes (HTuple.numel cols)).toUInt32 conjA.toUInt8 alpha A.data x.data
    rows.numel.toUSize (layoutExtents rows) (layoutExtents cols) (layoutOffset amap) aRowStrides aColStrides
    (layoutOffset xmap) (layoutStrides xmap) (rowMajorStrides (layoutExtents rows))

/-- The storage of `tensorGemvNew …`; at run time one allocation (not filled) and the launch of `tensorGemv`. -/
@[implemented_by tensorGemvNewBufImpl]
def tensorGemvNewBuf {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) : CLBuffer K :=
  (tensorGemvNewSpec conjA alpha A amap x xmap).data

theorem size_tensorGemvNewBuf {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) :
    (tensorGemvNewBuf conjA alpha A amap x xmap).size = rows.numel :=
  size_data_eq _

/-- Run-time body of `tensorGemvNew`. -/
def tensorGemvNewImpl {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) : (CL K)^[rows.numel] :=
  tensorOfBuffer (tensorGemvNewBuf conjA alpha A amap x xmap) (size_tensorGemvNewBuf conjA alpha A amap x xmap)

/-- `alpha * op(A) x` into a fresh dense row-major tensor over `rows`, in an unspecified order: logically an
admissible value (`tensorGemvNew_admissible`); at run time one allocation (not filled) and one launch. -/
@[expose, implemented_by tensorGemvNewImpl]
def tensorGemvNew {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) : (CL K)^[rows.numel] :=
  tensorGemvNewSpec conjA alpha A amap x xmap

/-- `tensorGemvNew` brought to the host is what some lawful host kernel returns on the host data. -/
theorem tensorGemvNew_admissible {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (conjA : Bool) (alpha : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) :
    CLRoundingSpec.GemvNewOK conjA (OpenCLType.toHost alpha) (Tensor.toHost (X := K) A) amap
      (Tensor.toHost (X := K) x) xmap (Tensor.toHost (X := K) (tensorGemvNew conjA alpha A amap x xmap)) := by
  rw [tensorGemvNew, tensorGemvNewSpec, Tensor.toHost_ofHost]
  exact Classical.choose_spec (CLRoundingSpec.gemvNewOK_exists _ _ _ _ _ _)

end CLScalar

end NumLean
