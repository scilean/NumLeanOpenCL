module

public import NumLeanOpenCL.Data.Ring.Reduce
public import NumLeanOpenCL.Spec.Gemv

/-!
# `tensorGemv` on the device

`CLScalar.tensorGemv alpha beta A amap x xmap y ymap hymap` on `(CL K)^[_]` runs the kernels of
`opencl/gemv.cl` (`c/numleanopencl_ring.c`): `y[ymap i] := alpha * dot i + beta * y[ymap i]` at every row
`i`. Its logical body is the GPU specification `OpenCL.Spec.tensorGemv` at `Ks := CLBuffer K`
(`tensorGemv_eq`): the row dot is the sequential fold for rows of fewer than `gemvTreeMinCols` columns
(one work item per row, NumLean's order) and the 256-lane tree of one work-group otherwise (one work-group
per row, independent of the work-group size). The Lean side chooses the kernel with
`OpenCL.Spec.gemvLog2Lanes`, so the run-time path and the logical body cannot disagree.

The layers are those of `Elementwise.lean`: the launcher `tensorGemvRaw`, the safe `tensorGemvBuf` (the
`data` of the spec) `implemented_by` the descriptor building, and the wrapper rebuilt with
`tensorOfBuffer`. The descriptor splits `amap`'s strides into the row and the column part
(`amap.stride.fst`/`.snd`, as NumLean's `ArrayType.tensorGemvImpl`). `alpha` and `beta` are dual scalars;
`y` is consumed (in place when exclusive). No row: no OpenCL call; no column: `alpha * 0 + beta * y`.
`toHost_tensorGemv`: on the host the result is the same spec on the host data.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor Interfaces.Algebra
open CLBuffer (loopShape loopStrides)

section Raw

-- The `…Raw` externs keep `KCL`: an `OpenCLType` binder would become an extern argument.
variable {K : Type} {KCL : Type}

/-- The launcher behind `tensorGemv` (`c/numleanopencl_ring.c`, kernels `gemv_short`/`gemv_long`): for every
row `i` below `rowExtents`, `y[yOff + Σ i·yStride] := alpha * dot i + beta * y[…]`, with `dot i` over the
columns below `colExtents` of `A[aOff + Σ i·aRowStride + Σ j·aColStride] * x[xOff + Σ j·xStride]`, the
sequential fold for `lgL = 0` and the 256-lane tree for `lgL = 8`. `alpha`, `beta`, `A`, `x` are borrowed,
`y` consumed. Only `tensorGemvBufImpl` calls it. -/
@[extern "numleanopencl_ring_gemv"]
unsafe def tensorGemvRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind _lgL : UInt32)
    (_alpha _beta : @& KCL) (_A _x : @& CLBuffer K) (y : CLBuffer K) (_rowExtents _colExtents : @& Array USize)
    (_aOff : USize) (_aRowStrides _aColStrides : @& Array USize) (_xOff : USize)
    (_xStrides : @& Array USize) (_yOff : USize) (_yStrides : @& Array USize) : CLBuffer K :=
  y

end Raw

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]

-- As in `Elementwise.lean`, every declaration takes the ring instances explicitly.

/-- Run-time body of `tensorGemvBuf`: the row and column descriptors and one call of `tensorGemvRaw`. -/
@[inline] unsafe def tensorGemvBufImpl {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (_hymap : ymap.Injective) : CLBuffer K :=
  let aRowStrides := (loopStrides (amap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
  let aColStrides := (loopStrides (amap.stride.snd.toVector.map (·.toScalar.toUSize))).toArray
  tensorGemvRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K))
    (OpenCL.Spec.gemvLog2Lanes (HTuple.numel cols)).toUInt32 alpha beta A.data x.data y.data
    (layoutExtents rows) (layoutExtents cols) (layoutOffset amap) aRowStrides aColStrides
    (layoutOffset xmap) (layoutStrides xmap) (layoutOffset ymap) (layoutStrides ymap)

/-- The storage of `tensorGemv …`; at run time one launch of `gemv_short` or `gemv_long` (per index of the
outer row axes), in place when the storage of `y` is exclusive. -/
@[implemented_by tensorGemvBufImpl]
def tensorGemvBuf {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : CLBuffer K :=
  (OpenCL.Spec.tensorGemv alpha beta A amap x xmap y ymap hymap).data

theorem size_tensorGemvBuf {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    (tensorGemvBuf alpha beta A amap x xmap y ymap hymap).size = yn :=
  size_data_eq _

/-- Run-time body of `tensorGemv`: `tensorGemvBuf` with its size proof. -/
def tensorGemvImpl {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : (CL K)^[yn] :=
  tensorOfBuffer (tensorGemvBuf alpha beta A amap x xmap y ymap hymap)
    (size_tensorGemvBuf alpha beta A amap x xmap y ymap hymap)

/-- `y[ymap i] := alpha * dot i + beta * y[ymap i]` on device tensors, the row dot in the order of
`OpenCL.Spec.gemvRowDot`. Logically `OpenCL.Spec.tensorGemv` at `Ks := CLBuffer K`; at run time one
kernel launch (dual `alpha`/`beta`, no sync), in place when `y` is exclusive. -/
@[expose, implemented_by tensorGemvImpl]
def tensorGemv {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : (CL K)^[yn] :=
  OpenCL.Spec.tensorGemv alpha beta A amap x xmap y ymap hymap

theorem tensorGemv_eq {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    tensorGemv alpha beta A amap x xmap y ymap hymap =
      OpenCL.Spec.tensorGemv alpha beta A amap x xmap y ymap hymap := rfl

/-- The host value of a row dot is the row dot of the host data. -/
theorem toHost_gemvRowDot [HasDefaultFlatRepr K (Buffer K)] {an xn : Nat} {ra rc : Rank}
    {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (i : FinHTuple rows) :
    (OpenCLType.toHost (OpenCL.Spec.gemvRowDot A amap x xmap i) : K) =
      OpenCL.Spec.gemvRowDot (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) x) xmap i := by
  unfold OpenCL.Spec.gemvRowDot
  rw [OpenCL.Spec.map_treeReduce (OpenCLType.toHost : CL K → K)
    (CLRingScalar.toHost_zero (K := K) (n := e)) (CLRingScalar.toHost_add (K := K) (n := e))]
  congr 1
  funext j
  simp only [Function.comp_apply, CLRingScalar.toHost_mul (K := K) (n := e), atLayout_toHost]

/-- `tensorGemv` on the device, brought to the host, is the same spec on the host data. -/
theorem toHost_tensorGemv [HasDefaultFlatRepr K (Buffer K)] {an xn yn : Nat} {ra rc : Rank}
    {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    Tensor.toHost (X := K) (tensorGemv alpha beta A amap x xmap y ymap hymap) =
      OpenCL.Spec.tensorGemv (Ks := Buffer K) (OpenCLType.toHost alpha) (OpenCLType.toHost beta)
        (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) x) xmap (Tensor.toHost (X := K) y) ymap
        hymap := by
  apply toHost_eq_of_toVector
  rw [tensorGemv, OpenCL.Spec.toVector_tensorGemv, OpenCL.Spec.toVector_tensorGemv, toVector_toHost]
  ext k hk
  simp only [Vector.getElem_map, Layout.getElem_map _ _ _ hymap]
  split
  · simp only [CLRingScalar.toHost_add (K := K) (n := e), CLRingScalar.toHost_mul (K := K) (n := e),
      toHost_gemvRowDot]
  · rfl

end CLScalar

end NumLean
