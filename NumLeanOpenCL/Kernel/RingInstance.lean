module

public import NumLeanOpenCL.Kernel.Ring
public import NumLeanOpenCL.Data.Ring

/-!
# The tensor algebra of `CL Float32` and `CL Float64`: the reductions by generated kernels

The instances `TensorRingOps (CLBuffer Float32) CLFloat32` and `TensorRingOps (CLBuffer Float64) CLFloat64` of
the library: the hand-written kernels (`instTensorRingOpsCLBuffer`) with **`tensorSum` and `tensorDot` from the
generated structure** (`deviceRingOps32/64`: NumLean's `Ops.sumD`, `Ops.dotD`), the family that is at parity with
the hand-written one at every size measured (`ai/notes/kernel_benchmarks.md`, 2026-11-22: one launch below
`2 ^ 14` entries, 0.5x of the hand-written two launches there, 0.99–1.03x above, 0.83x for the sum of `10 ^ 7`
`Float32`). The other methods stay hand-written (`ai/notes/generated_kernels_migration.md` says why, per method).

The two reductions add in the order of NumLean's lanes, not in the fixed tree of `opencl/reduce.cl`: on floats
only the rounding law is promised, and it holds (`lawfulRoundingCLFloat32`, `lawfulRoundingCLFloat64`: the
fields of the generated structure for the reductions, those of the hand-written one for the others).

The instances have a high priority: they are found before the generic `instTensorRingOpsCLBuffer`. No module of
the library below this one resolves `TensorRingOps (CLBuffer Float32) CLFloat32` (the rounding instance of
`Data/Ring/Rounding.lean` is the law of the hand-written structure, named by it).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean

/-- **The tensor algebra of `CL Float32` of the library**: the hand-written kernels, with the reductions
`tensorSum` and `tensorDot` by generated kernels (`deviceRingOps32`). -/
instance (priority := high) instTensorRingOpsCLFloat32 : TensorRingOps (CLBuffer Float32) CLFloat32 :=
  { (instTensorRingOpsCLBuffer : TensorRingOps (CLBuffer Float32) CLFloat32) with
    tensorSum := deviceRingOps32.tensorSum
    tensorDot := deviceRingOps32.tensorDot }

/-- **The tensor algebra of `CL Float64` of the library**: the hand-written kernels, with the reductions
`tensorSum` and `tensorDot` by generated kernels (`deviceRingOps64`). -/
instance (priority := high) instTensorRingOpsCLFloat64 : TensorRingOps (CLBuffer Float64) CLFloat64 :=
  { (instTensorRingOpsCLBuffer : TensorRingOps (CLBuffer Float64) CLFloat64) with
    tensorSum := deviceRingOps64.tensorSum
    tensorDot := deviceRingOps64.tensorDot }

/-- The rounding law of the hand-written structure on `CL Float32`, named. -/
theorem lawfulRoundingHand32 :
    @LawfulRoundingTensorRingOps (CLBuffer Float32) CLFloat32 _ _ _ _ instTensorRingOpsCLBuffer :=
  CLScalar.lawfulRoundingTensorRingOps CLFloat32.toReal_def CLFloat32.isFinite_toHost
    CLFloat32.unitRoundoff_eq CLFloat32.underflowBound_eq (fun _ h => h)

/-- The rounding law of the hand-written structure on `CL Float64`, named. -/
theorem lawfulRoundingHand64 :
    @LawfulRoundingTensorRingOps (CLBuffer Float64) CLFloat64 _ _ _ _ instTensorRingOpsCLBuffer :=
  CLScalar.lawfulRoundingTensorRingOps CLFloat64.toReal_def CLFloat64.isFinite_toHost
    CLFloat64.unitRoundoff_eq CLFloat64.underflowBound_eq (fun _ h => h)

/-- **The rounding laws of the tensor algebra of `CL Float32`**: the reductions from the generated structure,
the other methods from the hand-written one. -/
instance lawfulRoundingCLFloat32 :
    @LawfulRoundingTensorRingOps (CLBuffer Float32) CLFloat32 _ _ _ _ instTensorRingOpsCLFloat32 where
  tensorSum_error_le := lawfulRounding_deviceRingOps32.tensorSum_error_le
  tensorDot_error_le := lawfulRounding_deviceRingOps32.tensorDot_error_le
  tensorScal_error_le := lawfulRoundingHand32.tensorScal_error_le
  tensorMul_error_le := lawfulRoundingHand32.tensorMul_error_le
  tensorAxpy_error_le := lawfulRoundingHand32.tensorAxpy_error_le
  tensorAxpySelf_error_le := lawfulRoundingHand32.tensorAxpySelf_error_le
  tensorGer_error_le := lawfulRoundingHand32.tensorGer_error_le
  tensorGemv_error_le := lawfulRoundingHand32.tensorGemv_error_le
  tensorGemm_error_le := lawfulRoundingHand32.tensorGemm_error_le
  tensorGemvNew_error_le := lawfulRoundingHand32.tensorGemvNew_error_le
  tensorGemmNew_error_le := lawfulRoundingHand32.tensorGemmNew_error_le

/-- **The rounding laws of the tensor algebra of `CL Float64`**: the reductions from the generated structure,
the other methods from the hand-written one. -/
instance lawfulRoundingCLFloat64 :
    @LawfulRoundingTensorRingOps (CLBuffer Float64) CLFloat64 _ _ _ _ instTensorRingOpsCLFloat64 where
  tensorSum_error_le := lawfulRounding_deviceRingOps64.tensorSum_error_le
  tensorDot_error_le := lawfulRounding_deviceRingOps64.tensorDot_error_le
  tensorScal_error_le := lawfulRoundingHand64.tensorScal_error_le
  tensorMul_error_le := lawfulRoundingHand64.tensorMul_error_le
  tensorAxpy_error_le := lawfulRoundingHand64.tensorAxpy_error_le
  tensorAxpySelf_error_le := lawfulRoundingHand64.tensorAxpySelf_error_le
  tensorGer_error_le := lawfulRoundingHand64.tensorGer_error_le
  tensorGemv_error_le := lawfulRoundingHand64.tensorGemv_error_le
  tensorGemm_error_le := lawfulRoundingHand64.tensorGemm_error_le
  tensorGemvNew_error_le := lawfulRoundingHand64.tensorGemvNew_error_le
  tensorGemmNew_error_le := lawfulRoundingHand64.tensorGemmNew_error_le

end NumLean.KernelLang
