/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.HandWritten.Ring.Elementwise
public import NumLeanOpenCL.HandWritten.Ring.Reduce
public import NumLeanOpenCL.HandWritten.Ring.Gemv
public import NumLeanOpenCL.HandWritten.Ring.Gemm
public import NumLeanOpenCL.Data.Tensor.ArrayType
public import NumLean.Interface.TensorAlgebra
public import NumLean.Interface.TensorAlgebraLemmas

/-!
# The hand-written tensor algebra: a reference for optimisation

`HandWritten.tensorRingOps : TensorRingOps (CLBuffer K) (CL K)`: the OpenCL kernels written by hand for this
library (`opencl/ring.cl`, `reduce.cl`, `gemv.cl`, `gemm.cl` through `c/numleanopencl_ring.c`, `…_gemm.c`): the
nine fields of `TensorRingOps` are the wrappers `CLScalar.tensorSum`, `tensorAxpy`, `tensorAxpySelf`,
`tensorScal`, `tensorDot`, `tensorMul`, `tensorGemv`, `tensorGer` and `tensorGemm`. The elementwise wrappers'
logical bodies are NumLean's generic definitions at `Ks := CLBuffer K`; `tensorSum`, `tensorDot`, `tensorGemv` and
`tensorGemm` have admissible values (`Data/Ring/Admissible.lean`), which is why it needs `[CLRoundingSpec K]`.

**It is not an implementation of the library**: the instances `TensorRingOps (CLBuffer K) (CL K)` are NumLean's
kernel language (`Kernel/RingInstance.lean`). These kernels are kept, built and tested for correctness, as the
reference that the generated kernels are measured against (`Benchmarks/RingBenchmark.lean`, side `hand`;
`docs/performance/device.md`): the gaps between the two are the optimisation backlog of the generated side
(`docs/design/kernels.md`). To compute with them in a file:
`attribute [local instance] NumLean.HandWritten.tensorRingOps`.

NumLean's rounding laws hold for it (`HandWritten/Ring/Rounding.lean`).
-/

@[expose] public section

namespace NumLean


/-- **The hand-written tensor algebra on device tensors** (`opencl/ring.cl`, `reduce.cl`, `gemv.cl`, `gemm.cl`): a
reference for optimisation, not an implementation. Not an instance: the instances of the library are NumLean's
kernels (`Kernel/RingInstance.lean`). -/
@[reducible] def HandWritten.tensorRingOps {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type}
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

end NumLean
