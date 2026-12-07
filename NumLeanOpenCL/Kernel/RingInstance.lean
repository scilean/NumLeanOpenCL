/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Kernel.Ring
public import NumLeanOpenCL.Kernel.Complex

/-!
# The tensor algebra of the device scalars: NumLean's kernel language

The instances `TensorRingOps (CLBuffer K) (CL K)` of the library, for the four scalars, are **the structures of
NumLean's kernel language** launched by this library's driver (`Kernel/Run.lean`):

| scalar | instance | structure |
|---|---|---|
| `CL Float32` | `instTensorRingOpsCLFloat32` | `deviceRingOps32` (`tensorRingOpsByLanes`) |
| `CL Float64` | `instTensorRingOpsCLFloat64` | `deviceRingOps64` (`tensorRingOpsByLanes true`) |
| `CL Complex32` | `instTensorRingOpsCLComplex32` | `deviceCxLanes32` (`Cx.tensorRingOpsLanes`) |
| `CL Complex64` | `instTensorRingOpsCLComplex64` | `deviceCxLanes64` (`Cx.tensorRingOpsLanes`) |

Every method is launches of generated kernels; nothing falls back to the hand-written kernels, which are kept
as a reference for optimisation only (`NumLeanOpenCL/HandWritten/`, `docs/design/kernels.md`;
their speed against these is the table of `docs/performance/device.md`).

**The laws.** On floats only the rounding laws are promised, and they are NumLean's theorems at the device
scalars: `lawfulRoundingCLFloat32`, `lawfulRoundingCLFloat64` (`LawfulRoundingTensorRingOps`, from
`Lemmas.lawfulRoundingTensorRingOps`), `lawfulRoundingCLComplex32`, `lawfulRoundingCLComplex64`
(`LawfulRoundingComplexTensorRingOps`, from `Cx.Lemmas.lawfulRoundingComplexTensorRingOpsLanes`). The kernels fuse
(`fma`) and add in the order of NumLean's lanes, so the results are not those of NumLean's generic loops bit for
bit.

The instances have a high priority: they are found before NumLean's generic `instTensorRingOpsOfArrayType`, which
also resolves on `CLBuffer K` and would run per element.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean

/-- **The tensor algebra of `CL Float32`**: NumLean's kernels (`deviceRingOps32`). -/
instance (priority := high) instTensorRingOpsCLFloat32 : TensorRingOps (CLBuffer Float32) CLFloat32 :=
  deviceRingOps32

/-- **The tensor algebra of `CL Float64`**: NumLean's kernels (`deviceRingOps64`). -/
instance (priority := high) instTensorRingOpsCLFloat64 : TensorRingOps (CLBuffer Float64) CLFloat64 :=
  deviceRingOps64

/-- **The tensor algebra of `CL Complex32`**: NumLean's complex kernels by lanes (`deviceCxLanes32`). -/
instance (priority := high) instTensorRingOpsCLComplex32 : TensorRingOps (CLBuffer Complex32) CLComplex32 :=
  deviceCxLanes32

/-- **The tensor algebra of `CL Complex64`**: NumLean's complex kernels by lanes (`deviceCxLanes64`). -/
instance (priority := high) instTensorRingOpsCLComplex64 : TensorRingOps (CLBuffer Complex64) CLComplex64 :=
  deviceCxLanes64

/-- **The rounding laws of the tensor algebra of `CL Float32`** (NumLean's theorem). -/
instance lawfulRoundingCLFloat32 :
    @LawfulRoundingTensorRingOps (CLBuffer Float32) CLFloat32 _ _ _ _ instTensorRingOpsCLFloat32 :=
  lawfulRounding_deviceRingOps32

/-- **The rounding laws of the tensor algebra of `CL Float64`** (NumLean's theorem). -/
instance lawfulRoundingCLFloat64 :
    @LawfulRoundingTensorRingOps (CLBuffer Float64) CLFloat64 _ _ _ _ instTensorRingOpsCLFloat64 :=
  lawfulRounding_deviceRingOps64

/-- **The rounding laws of the tensor algebra of `CL Complex32`** (NumLean's theorem for the lanes). -/
instance lawfulRoundingCLComplex32 :
    @LawfulRoundingComplexTensorRingOps (CLBuffer Complex32) CLComplex32 CLFloat32 _ _ _ _ _
      instTensorRingOpsCLComplex32 :=
  lawfulRounding_deviceCxLanes32

/-- **The rounding laws of the tensor algebra of `CL Complex64`** (NumLean's theorem for the lanes). -/
instance lawfulRoundingCLComplex64 :
    @LawfulRoundingComplexTensorRingOps (CLBuffer Complex64) CLComplex64 CLFloat64 _ _ _ _ _
      instTensorRingOpsCLComplex64 :=
  lawfulRounding_deviceCxLanes64

end NumLean.KernelLang
