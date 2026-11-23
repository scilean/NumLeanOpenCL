module

public import NumLeanOpenCL.Kernel.Run
public import NumLeanOpenCL.Data.Scalar.Rounding
public import NumLean.Kernel.Ring.TensorRingOpsLemmas
public import NumLeanOpenCL.Kernel.Tuning.Built

/-!
# The tensor algebra of the real device scalars by generated kernels

`deviceRingOps32 : TensorRingOps (CLBuffer Float32) CLFloat32` and `deviceRingOps64` are NumLean's
`tensorRingOpsOfKernels` (`NumLean/Kernel/Ring/TensorRingOps.lean`) over the instances `KernelOps (CL Float32)`
and `KernelOps (CL Float64)` of this library (`Kernel/Run.lean`): every method of the tensor algebra is launches
of the generated kernels of `NumLean/Kernel/Ops/` on the device, their device choices (groups of the reductions,
lanes of the matrix-vector products, tiles of the matrix products) by the tuning table of this run
(`OpenCL.Tuning.current`, `Kernel/Tuning.lean`; by default the constants measured on the RTX 5070 Ti).

* `addZeroExact32`, `addZeroExact64`: adding a zero is exact on the device scalars (the hypothesis of NumLean's
  theorem), from the host scalars;
* `lawfulRounding_deviceRingOps32`, `lawfulRounding_deviceRingOps64`: **`LawfulRoundingTensorRingOps` for the
  two structures**, from NumLean's theorem `Lemmas.lawfulRoundingTensorRingOps` at the scalar `CL K`
  (`LawfulRoundingROps (CL K)`: `Data/Scalar/Rounding.lean`).

They are **definitions, not instances**. The instance `TensorRingOps (CLBuffer K) (CL K)` of this library is the
one of the hand-written kernels (`Data/Ring/Instances.lean`): at small sizes a method of `tensorRingOpsOfKernels`
is several launches where a hand-written kernel is one, and every launch costs more on the host
(`ai/notes/kernel_benchmarks.md` has the measurements per operation and size and what NumLean must change;
`ai/notes/generated_kernels_migration.md` the state of the replacement). To compute with the generated kernels
in a file: `attribute [local instance] NumLean.KernelLang.deviceRingOps32` (the local instance is found before
the instance of the library).

Nothing here is trusted beyond the instances `KernelOps (CL K)` (`Kernel/Run.lean`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean

/-- **The tensor algebra of `CL Float32` by generated kernels** (`tensorRingOpsOfKernels` with the table
`OpenCL.Tuning.current.f32`). Not an instance. -/
@[reducible] def deviceRingOps32 : TensorRingOps (CLBuffer Float32) CLFloat32 :=
  tensorRingOpsOfKernels OpenCL.Tuning.current.f32

/-- **The tensor algebra of `CL Float64` by generated kernels** (`tensorRingOpsOfKernels` with the table
`OpenCL.Tuning.current.f64`; by default `DeviceTune.f64`: the tiles of the matrix products for a scalar of 8 bytes,
which the device multiplies at a small fraction of the rate of 4-byte ones: many small tiles keep its compute units
busy). Not an instance. -/
@[reducible] def deviceRingOps64 : TensorRingOps (CLBuffer Float64) CLFloat64 :=
  tensorRingOpsOfKernels OpenCL.Tuning.current.f64

/-- Adding a zero is exact on `CL Float32`: it is on `Float32`. -/
theorem addZeroExact32 : AddZeroExact CLFloat32 := fun a b h => by
  rw [CLFloat32.isFinite_toHost, CLFloat32.toHost_add] at h
  rw [CLFloat32.toReal_def a, CLFloat32.toReal_def b, CLFloat32.toReal_def, CLFloat32.toHost_add]
  exact AddZeroExact.of_ieeeBinary (F := Float32) a.toHost b.toHost h

/-- Adding a zero is exact on `CL Float64`: it is on `Float64`. -/
theorem addZeroExact64 : AddZeroExact CLFloat64 := fun a b h => by
  rw [CLFloat64.isFinite_toHost, CLFloat64.toHost_add] at h
  rw [CLFloat64.toReal_def a, CLFloat64.toReal_def b, CLFloat64.toReal_def, CLFloat64.toHost_add]
  exact AddZeroExact.of_ieeeBinary (F := Float64) a.toHost b.toHost h

/-- **The rounding laws of the tensor algebra by generated kernels on `CL Float32`**: every field of
`LawfulRoundingTensorRingOps`, from NumLean's theorem. -/
theorem lawfulRounding_deviceRingOps32 :
    @LawfulRoundingTensorRingOps (CLBuffer Float32) CLFloat32 _ _ _ _ deviceRingOps32 :=
  Lemmas.lawfulRoundingTensorRingOps OpenCL.Tuning.current.f32 addZeroExact32

/-- **The rounding laws of the tensor algebra by generated kernels on `CL Float64`.** -/
theorem lawfulRounding_deviceRingOps64 :
    @LawfulRoundingTensorRingOps (CLBuffer Float64) CLFloat64 _ _ _ _ deviceRingOps64 :=
  Lemmas.lawfulRoundingTensorRingOps OpenCL.Tuning.current.f64 addZeroExact64

end NumLean.KernelLang
