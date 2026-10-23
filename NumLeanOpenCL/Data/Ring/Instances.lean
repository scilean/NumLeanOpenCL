module

public import NumLeanOpenCL.Data.Ring.Elementwise
public import NumLeanOpenCL.Data.Ring.Reduce
public import NumLeanOpenCL.Data.Ring.Gemv
public import NumLeanOpenCL.Data.Ring.Gemm
public import NumLeanOpenCL.Data.Ring.Scatter
public import NumLeanOpenCL.Data.Tensor.TensorType
public import NumLean.Interfaces.TensorAlgebra
public import NumLean.Interfaces.TensorScatter

/-!
# `TensorRingOps (CLBuffer K) (CL K)` and `TensorScatterAddOps (CLBuffer K) (CL K)`

The algebra of NumLean's `Tensor` on device tensors runs as the OpenCL kernels of Phase 5: the nine fields
of `TensorRingOps` are the wrappers `CLScalar.tensorSum`, `tensorAxpy`, `tensorAxpySelf`, `tensorScal`,
`tensorDot`, `tensorMul`, `tensorGemv`, `tensorGer` and `tensorGemm`, and the field of
`TensorScatterAddOps` is `CLScalar.tensorScatterAdd`. Each wrapper's logical body is NumLean's generic
definition at `Ks := CLBuffer K` (`tensorGemv`, `tensorSum` and `tensorDot` the GPU specifications
`OpenCL.Spec.tensorGemv`/`tensorSum`/`tensorDot`).

Both instances are declared at the default priority, after NumLean's generic low-priority
`instTensorRingOpsOfArrayType` and `instTensorScatterAddOpsOfArrayType`, which also resolve on
`CLBuffer K` (Phase 3) and would run through per-element `uget`/`uset`. The build-time checks in
`Tests/OpenCLTests/RingInstance.lean` look at the head constant of the instance found.

NumLean's `LawfulTensorRingOps` is deliberately not instantiated (floating-point sums are not the exact
ones); the refinement lemmas of the wrappers (`CLScalar.toVector_*`, `toHost_*`) carry the logical bodies.
-/

public section

namespace NumLean

open Interfaces.Algebra

/-- The ring operations of the tensor algebra on device tensors run as kernels. -/
instance instTensorRingOpsCLBuffer {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type}
    [OpenCLType K KCL] [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] :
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

/-- Ordered scatter-add on device tensors runs as a kernel. -/
instance instTensorScatterAddOpsCLBuffer {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type}
    [OpenCLType K KCL] [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] :
    TensorScatterAddOps (CLBuffer K) (CL K) where
  tensorScatterAdd := CLScalar.tensorScatterAdd

end NumLean
