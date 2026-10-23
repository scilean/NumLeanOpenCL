module

public import NumLeanOpenCL.Data.Tensor.ArrayType
public import NumLeanOpenCL.Data.CLBuffer.Layout
public import NumLeanOpenCL.Data.CLBuffer.Gather
public import NumLean.Data.ArrayType.TensorType

/-!
# `TensorType (CLBuffer K)`: data movement on device tensors

`instTensorTypeCLBuffer : TensorType (CLBuffer K)` makes `copySlice`, `copySliceSelf`,
`swapSliceSelf` and `copyGather` on `(CL K)^[I]` run as the OpenCL kernels of Phase 4
(`CLBuffer.copySlice`, `copySliceSelf`, `swapSliceSelf`, `copyGather`; `opencl/layout.cl`).

NumLean's generic `instTensorType : TensorType Ks` for every `ArrayType Ks K` already resolves on
`CLBuffer K` (Phase 3). It runs through `ArrayType.uget`/`uset`, i.e. one device-side copy per
element. This instance is declared later at the same (default) priority, so it is tried first; the
test `OpenCLTests.TensorTypeInstance` checks that it is the one selected.

The logical body of each wrapper below is NumLean's generic definition at `Ks := CLBuffer K`
(`ArrayType.copySlice`, …), so the laws are NumLean's (`Tensor.toVector_ofVector`,
`ArrayType.toVector_copyGather`), with no new lemma. Each wrapper is `@[implemented_by]` an
implementation that runs the `CLBuffer` operation on `.data` and rebuilds the tensor with a real
size proof (`size_copySlice`, … and `CLScalar.arraySize_eq`): nothing is trusted about sizes. The
implementations are ordinary (not `unsafe`) definitions that call the externs.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K KCL] [HasDefaultFlatRepr KCL (CLBuffer K)]

/-- The size of the storage of a tensor of `N` scalars. -/
theorem size_data_eq {N : Nat} (x : Tensor KCL (Fin N)) : x.data.size = N := by
  simpa [arraySize_eq] using x.size_data

/-- The tensor of `N` scalars stored in `xs`, given the size of `xs`. -/
def tensorOfBuffer {N : Nat} (xs : CLBuffer K) (h : xs.size = N) : Tensor KCL (Fin N) :=
  ⟨xs, by simpa [arraySize_eq] using h⟩

/-- Run-time body of `copySlice`: `CLBuffer.copySlice` on the storages. -/
def copySliceImpl {m n' : Nat} {r : Rank} {shape : Shape r} (src : Tensor KCL (Fin n'))
    (srcMap : Layout shape h(n')) (dst : Tensor KCL (Fin m)) (dstMap : Layout shape h(m))
    (hdst : dstMap.Injective) : Tensor KCL (Fin m) :=
  tensorOfBuffer (CLBuffer.copySlice src.data srcMap dst.data dstMap hdst (size_data_eq src)
    (size_data_eq dst)) (by rw [CLBuffer.size_copySlice]; exact size_data_eq dst)

/-- `dst[dstMap i] := src[srcMap i]` on device tensors. Logically NumLean's generic
`ArrayType.copySlice` at `Ks := CLBuffer K`; at run time one `CLBuffer.copySlice` kernel launch. -/
@[expose, implemented_by copySliceImpl]
def copySlice {m n' : Nat} {r : Rank} {shape : Shape r} (src : Tensor KCL (Fin n'))
    (srcMap : Layout shape h(n')) (dst : Tensor KCL (Fin m)) (dstMap : Layout shape h(m))
    (hdst : dstMap.Injective) : Tensor KCL (Fin m) :=
  ArrayType.copySlice src srcMap dst dstMap hdst

/-- Run-time body of `copySliceSelf`: `CLBuffer.copySliceSelf` on the storage. -/
def copySliceSelfImpl {m : Nat} {r : Rank} {shape : Shape r} (data : Tensor KCL (Fin m))
    (srcMap dstMap : Layout shape h(m)) (hdst : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) : Tensor KCL (Fin m) :=
  tensorOfBuffer (CLBuffer.copySliceSelf data.data srcMap dstMap hdst h (size_data_eq data))
    (by rw [CLBuffer.size_copySliceSelf]; exact size_data_eq data)

/-- `data[dstMap i] := data[srcMap i]` on a device tensor. Logically NumLean's generic
`ArrayType.copySliceSelf`; at run time one `CLBuffer.copySliceSelf` kernel launch. -/
@[expose, implemented_by copySliceSelfImpl]
def copySliceSelf {m : Nat} {r : Rank} {shape : Shape r} (data : Tensor KCL (Fin m))
    (srcMap dstMap : Layout shape h(m)) (hdst : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) : Tensor KCL (Fin m) :=
  ArrayType.copySliceSelf data srcMap dstMap hdst h

/-- Run-time body of `swapSliceSelf`: `CLBuffer.swapSliceSelf` on the storage. -/
def swapSliceSelfImpl {m : Nat} {r : Rank} {shape : Shape r} (data : Tensor KCL (Fin m))
    (map map' : Layout shape h(m)) (hmap : map.Injective) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) : Tensor KCL (Fin m) :=
  tensorOfBuffer (CLBuffer.swapSliceSelf data.data map map' hmap hmap' h (size_data_eq data))
    (by rw [CLBuffer.size_swapSliceSelf]; exact size_data_eq data)

/-- Swaps two layouts of a device tensor. Logically NumLean's generic `ArrayType.swapSliceSelf`; at
run time one `CLBuffer.swapSliceSelf` kernel launch. -/
@[expose, implemented_by swapSliceSelfImpl]
def swapSliceSelf {m : Nat} {r : Rank} {shape : Shape r} (data : Tensor KCL (Fin m))
    (map map' : Layout shape h(m)) (hmap : map.Injective) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) : Tensor KCL (Fin m) :=
  ArrayType.swapSliceSelf data map map' hmap hmap' h

/-- Run-time body of `copyGather`: `CLBuffer.copyGather` on the storage. -/
def copyGatherImpl {m n' width : Nat} (src : Tensor KCL (Fin (n' * width)))
    (srcMap : LookupMap m n') : Tensor KCL (Fin (m * width)) :=
  tensorOfBuffer (CLBuffer.copyGather src.data srcMap (size_data_eq src))
    (by rw [CLBuffer.size_copyGather])

/-- Gathers blocks of a device tensor. Logically NumLean's generic `ArrayType.copyGather`; at run
time one `CLBuffer.copyGather` (a table upload and one kernel launch). -/
@[expose, implemented_by copyGatherImpl]
def copyGather {m n' width : Nat} (src : Tensor KCL (Fin (n' * width)))
    (srcMap : LookupMap m n') : Tensor KCL (Fin (m * width)) :=
  ArrayType.copyGather src srcMap

end CLScalar

/-- The data-moving tensor operations on device tensors run as kernels. Declared after NumLean's
generic `instTensorType` at the same priority, so it is the one found for `CLBuffer K`. The laws
are NumLean's: the logical bodies are the generic definitions. -/
instance instTensorTypeCLBuffer {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type}
    [OpenCLType K KCL] [CLScalar K KCL] [HasDefaultFlatRepr KCL (CLBuffer K)] :
    TensorType (CLBuffer K) (K := KCL) where
  copyGather := CLScalar.copyGather
  toVector_copyGather := ArrayType.toVector_copyGather
  copySlice := CLScalar.copySlice
  toVector_copySlice _ _ _ _ _ := Tensor.toVector_ofVector _
  copySliceSelf := CLScalar.copySliceSelf
  toVector_copySliceSelf _ _ _ _ _ := Tensor.toVector_ofVector _
  swapSliceSelf := CLScalar.swapSliceSelf
  toVector_swapSliceSelf _ _ _ _ _ _ := Tensor.toVector_ofVector _

end NumLean
