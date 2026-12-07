/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Tensor.ArrayType
public import NumLean.Tensor.Notation

/-!
# Device tensors from their storage

`CLScalar.size_data_eq`: the storage of a device tensor of `N` scalars holds `N` scalars;
`CLScalar.tensorOfBuffer`: the tensor of `N` scalars stored in a device buffer of size `N`. The wrappers of the
operations on device buffers (`HandWritten/`, `Data/Kernel/`) rebuild their results with them.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]

/-- The size of the storage of a tensor of `N` scalars. -/
theorem size_data_eq {N : Nat} (x : (CL K)^[N]) : x.data.size = N := by
  simpa [arraySize_eq] using x.size_data

/-- The tensor of `N` scalars stored in `xs`, given the size of `xs`. -/
def tensorOfBuffer {N : Nat} (xs : CLBuffer K) (h : xs.size = N) : (CL K)^[N] :=
  ⟨xs, by simpa [arraySize_eq] using h⟩

end CLScalar

end NumLean
