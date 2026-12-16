/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Model
public import NumLeanOpenCL.Kernel.Scalar
public import NumLeanOpenCL.Kernel.Copy
public import NumLeanOpenCL.Kernel.RingInstance

/-!
# The scalar models of the device scalars

The instances of NumLean's `RealModelOps` for the real device scalars:

* `RealModelOps CLFloat32 (CLBuffer Float32)`;
* `RealModelOps CLFloat64 (CLBuffer Float64)`.

With them, code written once against `[RealModelOps R Rs]` runs on the device at `R := CL Float32` or
`CL Float64`, as it runs on the host at `Float32` or `Float64`. Its maps and their reductions (`Tensor.map`,
`mapSum`, `maxEntry`, …) are launches on the device through the field `toKernelOps`, the driver of this library; with
another backend there (the host's applies to every scalar) they would be Lean loops over the entries.

Every field is the standalone instance of the library: the scalar operations (`Data/Scalar/`), the storage
`CLBuffer K`, the device `TensorType` (`Kernel/Copy.lean`), the tensor algebra (`Kernel/RingInstance.lean`), the
launches of kernels (`Kernel/Run.lean`) and the small tensors (`Kernel/Scalar.lean`). The standalone instances
of the parents have high priority, so a search for one of them selects the standalone instance and not the
projection out of the model (`Tests/OpenCLTests/RingInstance.lean`, `Tests/OpenCLTests/ModelInstance.lean`).

There is no `ComplexModelOps` for the complex device scalars yet: its data maps (`ofRealData`, `reData`,
`imData`) have per-element defaults, which on a device buffer would transfer every element.
-/

@[expose] public section

namespace NumLean

/-- `CL Float32` stored in `CLBuffer Float32`. All fields are the standalone instances. -/
instance instRealModelOpsCLFloat32 : RealModelOps CLFloat32 (CLBuffer Float32) where
  toAxpy := inferInstance
  SmallRep := fun s => SmallTensor.Packed (Array CLFloat32) s.numel
  toSmallTensorOps := KernelLang.instSmallTensorOpsCLFloat32
  toKernelOps := KernelLang.instKernelOpsCLFloat32

/-- `CL Float64` stored in `CLBuffer Float64`. All fields are the standalone instances. -/
instance instRealModelOpsCLFloat64 : RealModelOps CLFloat64 (CLBuffer Float64) where
  toAxpy := inferInstance
  SmallRep := fun s => SmallTensor.Packed (Array CLFloat64) s.numel
  toSmallTensorOps := KernelLang.instSmallTensorOpsCLFloat64
  toKernelOps := KernelLang.instKernelOpsCLFloat64

end NumLean
