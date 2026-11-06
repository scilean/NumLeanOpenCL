module

public import NumLeanOpenCL.Data.Ring.Reduce
public import NumLeanOpenCL.Spec.Gemv

/-!
# `tensorGemv` on the device

`CLScalar.tensorGemv alpha beta A amap x xmap y ymap hymap` on `(CL K)^[_]` runs the kernels of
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

open Tensor Interfaces.Algebra
open OpenCL (loopShape loopStrides)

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
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]

-- As in `Elementwise.lean`, every declaration takes the ring instances explicitly.

/-- The logical value of `tensorGemv`: an admissible host result (`CLRoundingSpec.GemvOK`) on the host data,
moved to the device. Not run: `tensorGemvBuf` and `tensorGemv` are `implemented_by` the kernel. -/
noncomputable def tensorGemvSpec {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : (CL K)^[yn] :=
  Tensor.ofHost (Classical.choose (CLRoundingSpec.gemvOK_exists (OpenCLType.toHost alpha)
    (OpenCLType.toHost beta) (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) x) xmap
    (Tensor.toHost (X := K) y) ymap hymap))

/-- Run-time body of `tensorGemvBuf`: the row and column descriptors and one call of `tensorGemvRaw`. -/
@[inline] unsafe def tensorGemvBufImpl {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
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
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : CLBuffer K :=
  (tensorGemvSpec alpha beta A amap x xmap y ymap hymap).data

theorem size_tensorGemvBuf {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    (tensorGemvBuf alpha beta A amap x xmap y ymap hymap).size = yn :=
  size_data_eq _

/-- Run-time body of `tensorGemv`: `tensorGemvBuf` with its size proof. -/
def tensorGemvImpl {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : (CL K)^[yn] :=
  tensorOfBuffer (tensorGemvBuf alpha beta A amap x xmap y ymap hymap)
    (size_tensorGemvBuf alpha beta A amap x xmap y ymap hymap)

/-- `y[ymap i] := alpha * dot i + beta * y[ymap i]` on device tensors, in an unspecified order: logically
an admissible value (`tensorGemv_admissible`); at run time one kernel launch (dual `alpha`/`beta`, no sync),
in place when `y` is exclusive. -/
@[expose, implemented_by tensorGemvImpl]
def tensorGemv {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) : (CL K)^[yn] :=
  tensorGemvSpec alpha beta A amap x xmap y ymap hymap

/-- `tensorGemv` brought to the host is what some lawful host kernel returns on the host data. -/
theorem tensorGemv_admissible {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (alpha beta : CL K) (A : (CL K)^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : (CL K)^[xn]) (xmap : Layout cols h(xn)) (y : (CL K)^[yn])
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    CLRoundingSpec.GemvOK (OpenCLType.toHost alpha) (OpenCLType.toHost beta) (Tensor.toHost (X := K) A) amap
      (Tensor.toHost (X := K) x) xmap (Tensor.toHost (X := K) y) ymap hymap
      (Tensor.toHost (X := K) (tensorGemv alpha beta A amap x xmap y ymap hymap)) := by
  rw [tensorGemv, tensorGemvSpec, Tensor.toHost_ofHost]
  exact Classical.choose_spec (CLRoundingSpec.gemvOK_exists _ _ _ _ _ _ _ _ _)

end CLScalar

end NumLean
