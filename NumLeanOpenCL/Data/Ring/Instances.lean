module

public import NumLeanOpenCL.Data.Ring.Elementwise
public import NumLeanOpenCL.Data.Ring.Reduce
public import NumLeanOpenCL.Data.Ring.Gemv
public import NumLeanOpenCL.Data.Ring.Gemm
public import NumLeanOpenCL.Data.Ring.Scatter
public import NumLeanOpenCL.Data.Tensor.TensorType
public import NumLean.Interface.TensorAlgebra
public import NumLean.Interface.TensorAlgebraLemmas
public import NumLean.Interface.TensorScatter

/-!
# `TensorRingOps (CLBuffer K) (CL K)` and `TensorScatterAddOps (CLBuffer K) (CL K)`

The algebra of NumLean's `Tensor` on device tensors runs as the OpenCL kernels of Phase 5: the nine fields
of `TensorRingOps` are the wrappers `CLScalar.tensorSum`, `tensorAxpy`, `tensorAxpySelf`, `tensorScal`,
`tensorDot`, `tensorMul`, `tensorGemv`, `tensorGer` and `tensorGemm`, and the field of
`TensorScatterAddOps` is `CLScalar.tensorScatterAdd`. The elementwise wrappers' logical bodies are NumLean's
generic definitions at `Ks := CLBuffer K`; `tensorSum`, `tensorDot`, `tensorGemv` and `tensorGemm` have admissible
values (`Data/Ring/Admissible.lean`), which is why the instance needs `[CLRoundingSpec K]`.

Both instances are declared at the default priority, after NumLean's generic low-priority
`instTensorRingOpsOfArrayType` and `instTensorScatterAddOpsOfArrayType`, which also resolve on
`CLBuffer K` (Phase 3) and would run through per-element `uget`/`uset`. The build-time checks in
`Tests/OpenCLTests/RingInstance.lean` look at the head constant of the instance found.

NumLean's `LawfulTensorRingOps` is deliberately not instantiated (floating-point sums are not the exact
ones); NumLean's rounding laws are (`Data/Ring/Rounding.lean`).
-/

public section

namespace NumLean


/-- The ring operations of the tensor algebra on device tensors run as kernels. -/
instance instTensorRingOpsCLBuffer {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type}
    [OpenCLType K KCL] [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K] :
    TensorRingOps (CLBuffer K) (CL K) where
  tensorSum := CLScalar.tensorSum
  tensorAxpy := CLScalar.tensorAxpy
  tensorAxpySelf := CLScalar.tensorAxpySelf
  tensorScal := CLScalar.tensorScal
  tensorDot := CLScalar.tensorDot
  tensorMul := CLScalar.tensorMul
  tensorGemv := CLScalar.tensorGemv
  tensorGer := CLScalar.tensorGer
  tensorGemm := CLScalar.tensorGemm
  tensorGemvNew := CLScalar.tensorGemvNew
  tensorGemmNew := CLScalar.tensorGemmNew

/-- Ordered scatter-add on device tensors runs as a kernel. -/
instance instTensorScatterAddOpsCLBuffer {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type}
    [OpenCLType K KCL] [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] :
    TensorScatterAddOps (CLBuffer K) (CL K) where
  tensorScatterAdd := CLScalar.tensorScatterAdd

end NumLean
