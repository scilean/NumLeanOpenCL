/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.HandWritten.Ring.Instances
public import NumLeanOpenCL.Data.Scalar.Rounding

/-!
# NumLean's rounding laws for the hand-written kernels

`LawfulRoundingTensorRingOps (CLBuffer K) (CL K)` for `Float32`, `Float64` and
`LawfulRoundingComplexTensorRingOps (CLBuffer K) (CL K)` for `Complex32`, `Complex64`, of the reference
`HandWritten.tensorRingOps` (`HandWritten.lawfulRoundingFloat32`, …; the instances of the library are NumLean's
kernels, `Kernel/RingInstance.lean`, with NumLean's theorems): the bounds of every
`TensorRingOps` kernel against the exact real (complex) result, valid for every order of the operations.

* The reductions (`tensorSum`, `tensorDot`, `tensorGemv`, `tensorGemm`) are admissible values
  (`Data/Ring/Admissible.lean`): their host images are what some lawful host kernel returns, so each field is
  that kernel's field, read through `toHost`.
* The elementwise kernels (`tensorScal`, `tensorMul`, `tensorAxpy`, `tensorAxpySelf`, `tensorGer`) have
  NumLean's generic bodies (`toHost_tensorScal`, …), so each field is the field of NumLean's generic proof
  (`ArrayType.lawfulRoundingTensorRingOps`) on the host data.

Device scalars are read through their host values: `toReal (x : CL K) = toReal (toHost x)` (the `ToReal`
instances below), `ROps.IsFinite` and the constants `unitRoundoff`, `underflowBound` agree with the host
type's. The transfer is proved once for every real `K` (`CLScalar.lawfulRoundingTensorRingOps`) and every
complex `K` (`CLScalar.lawfulRoundingComplexTensorRingOps`) from these agreements.
-/

public section

namespace NumLean

attribute [local instance] HandWritten.tensorRingOps

open Tensor

/-! ### The transfer for real scalars -/

namespace CLScalar

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]

set_option linter.unusedSimpArgs false in
/-- `LawfulRoundingTensorRingOps (CLBuffer K) (CL K)` for a real scalar `K` whose device type reads
`toReal`, `ROps.IsFinite`, `unitRoundoff` and `underflowBound` through `toHost`, when the admissible
results are those of NumLean's rounding laws (`hlaw`). -/
theorem lawfulRoundingTensorRingOps [ROps K] [ToReal K] [ROps (CL K)] [ToReal (CL K)]
    [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (htoReal : ∀ a : CL K, toReal a = toReal (OpenCLType.toHost a : K))
    (hfin : ∀ a : CL K, ROps.IsFinite a ↔ ROps.IsFinite (OpenCLType.toHost a : K))
    (hu : unitRoundoff (CL K) = unitRoundoff K) (hη : underflowBound (CL K) = underflowBound K)
    (hlaw : ∀ inst, CLRoundingSpec.Lawful (K := K) inst →
      @LawfulRoundingTensorRingOps (Buffer K) K _ _ _ _ inst) :
    LawfulRoundingTensorRingOps (CLBuffer K) (CL K) where
  tensorSum_error_le {r n shape} xs xmap := by
    intro N u γ s x hs hg
    have hadm := tensorSum_admissible xs xmap
    unfold CLRoundingSpec.SumOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorSum_error_le (Tensor.toHost (X := K) xs) xmap
    simp only at h
    have e1 : (OpenCLType.toHost s : K) = _ := heq
    have hs' : ROps.IsFinite (OpenCLType.toHost s : K) := (hfin s).mp hs
    rw [e1] at hs'
    have hx : ∀ j, x j = toReal ((Tensor.toHost (X := K) xs).atLayout xmap j) := fun j => by
      simp only [x, htoReal, atLayout_toHost]
    simp only [hx]
    rw [htoReal, e1]
    simp only [γ, u, N, hu] at hg ⊢
    exact h hs' hg
  tensorDot_error_le {r m n shape} xs xmap ys ymap := by
    intro N u η γ s p hs hg
    have hadm := tensorDot_admissible xs xmap ys ymap
    unfold CLRoundingSpec.DotOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorDot_error_le (Tensor.toHost (X := K) xs) xmap
      (Tensor.toHost (X := K) ys) ymap
    simp only at h
    have e1 : (OpenCLType.toHost s : K) = _ := heq
    have hs' : ROps.IsFinite (OpenCLType.toHost s : K) := (hfin s).mp hs
    rw [e1] at hs'
    have hp : ∀ j, p j = toReal ((Tensor.toHost (X := K) xs).atLayout xmap j) *
        toReal ((Tensor.toHost (X := K) ys).atLayout ymap j) := fun j => by
      simp only [p, htoReal, atLayout_toHost]
    simp only [hp]
    rw [htoReal, e1]
    simp only [γ, u, η, N, hu, hη] at hg ⊢
    exact h hs' hg
  tensorScal_error_le {r n shape} a xs xmap hxmap i := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorScal_error_le (OpenCLType.toHost a)
      (Tensor.toHost (X := K) xs) xmap hxmap i
    have hd : TensorRingOps.tensorScal (Ks := CLBuffer K) a xs xmap hxmap = tensorScal a xs xmap hxmap := rfl
    simp only [hd, htoReal, hfin, ← atLayout_toHost, toHost_tensorScal, hu, hη] at h ⊢
    exact h
  tensorMul_error_le {r m n shape} xs xmap ys ymap hymap i := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorMul_error_le (Tensor.toHost (X := K) xs) xmap
      (Tensor.toHost (X := K) ys) ymap hymap i
    have hd : TensorRingOps.tensorMul (Ks := CLBuffer K) xs xmap ys ymap hymap =
      tensorMul xs xmap ys ymap hymap := rfl
    simp only [hd, htoReal, hfin, ← atLayout_toHost, toHost_tensorMul, hu, hη] at h ⊢
    exact h
  tensorAxpy_error_le {r m n shape} a xs xmap ys ymap hymap i := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorAxpy_error_le (OpenCLType.toHost a)
      (Tensor.toHost (X := K) xs) xmap (Tensor.toHost (X := K) ys) ymap hymap i
    have hd : TensorRingOps.tensorAxpy (Ks := CLBuffer K) a xs xmap ys ymap hymap =
      tensorAxpy a xs xmap ys ymap hymap := rfl
    simp only [hd, htoReal, hfin, ← atLayout_toHost, toHost_tensorAxpy, hu, hη] at h ⊢
    exact h
  tensorAxpySelf_error_le {r n shape} a data srcMap dstMap hdst hdisj i := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorAxpySelf_error_le (OpenCLType.toHost a)
      (Tensor.toHost (X := K) data) srcMap dstMap hdst hdisj i
    have hd : TensorRingOps.tensorAxpySelf (Ks := CLBuffer K) a data srcMap dstMap hdst hdisj =
      tensorAxpySelf a data srcMap dstMap hdst hdisj := rfl
    simp only [hd, htoReal, hfin, ← atLayout_toHost, toHost_tensorAxpySelf, hu, hη] at h ⊢
    exact h
  tensorGer_error_le {an xn yn rr rc rows cols} alpha x xmap y ymap A amap hamap i j := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorGer_error_le (OpenCLType.toHost alpha)
      (Tensor.toHost (X := K) x) xmap (Tensor.toHost (X := K) y) ymap (Tensor.toHost (X := K) A) amap
      hamap i j
    have hd : TensorRingOps.tensorGer (Ks := CLBuffer K) alpha x xmap y ymap A amap hamap =
      tensorGer alpha x xmap y ymap A amap hamap := rfl
    simp only [hd, htoReal, hfin, ← atLayout_toHost, toHost_tensorGer, hu, hη] at h ⊢
    exact h
  tensorGemv_error_le {an xn yn ra rc rows cols} conjA alpha beta A amap x xmap y ymap hymap i := by
    have hadm := tensorGemv_admissible conjA alpha beta A amap x xmap y ymap hymap
    unfold CLRoundingSpec.GemvOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorGemv_error_le conjA (OpenCLType.toHost alpha) (beta.map OpenCLType.toHost)
      (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) x) xmap (Tensor.toHost (X := K) y) ymap
      hymap i
    have hd : TensorRingOps.tensorGemv (Ks := CLBuffer K) conjA alpha beta A amap x xmap y ymap hymap =
      tensorGemv conjA alpha beta A amap x xmap y ymap hymap := rfl
    have hfun : (toReal : CL K → ℝ) = fun a => toReal (OpenCLType.toHost a : K) := funext htoReal
    simp only [hd, hfun, hfin, ← atLayout_toHost, heq, hu, hη, Option.map_map, Function.comp_def] at h ⊢
    exact h
  tensorGemm_error_le {an bn cn rb ri rj rk bs is js ks} conjA conjB alpha beta A amap B bmap C cmap hcmap
      b i j := by
    have hadm := tensorGemm_admissible conjA conjB alpha beta A amap B bmap C cmap hcmap
    unfold CLRoundingSpec.GemmOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorGemm_error_le conjA conjB (OpenCLType.toHost alpha)
      (beta.map OpenCLType.toHost) (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) B) bmap
      (Tensor.toHost (X := K) C) cmap hcmap b i j
    have hd : TensorRingOps.tensorGemm (Ks := CLBuffer K) conjA conjB alpha beta A amap B bmap C cmap hcmap =
      tensorGemm conjA conjB alpha beta A amap B bmap C cmap hcmap := rfl
    have hfun : (toReal : CL K → ℝ) = fun a => toReal (OpenCLType.toHost a : K) := funext htoReal
    simp only [hd, hfun, hfin, ← atLayout_toHost, heq, hu, hη, Option.map_map, Function.comp_def] at h ⊢
    exact h
  tensorGemvNew_error_le {an xn ra rc rows cols} conjA alpha A amap x xmap i := by
    have hadm := tensorGemvNew_admissible conjA alpha A amap x xmap
    unfold CLRoundingSpec.GemvNewOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorGemvNew_error_le conjA (OpenCLType.toHost alpha)
      (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) x) xmap i
    have hd : TensorRingOps.tensorGemvNew (Ks := CLBuffer K) conjA alpha A amap x xmap =
      tensorGemvNew conjA alpha A amap x xmap := rfl
    simp only [hd, htoReal, hfin, ← atLayout_toHost, ← getElem_toHost, heq, hu, hη] at h ⊢
    exact h
  tensorGemmNew_error_le {an bn rb ri rj rk bs is js ks} conjA conjB alpha A amap B bmap b i j := by
    have hadm := tensorGemmNew_admissible conjA conjB alpha A amap B bmap
    unfold CLRoundingSpec.GemmNewOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorGemmNew_error_le conjA conjB (OpenCLType.toHost alpha)
      (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) B) bmap b i j
    have hd : TensorRingOps.tensorGemmNew (Ks := CLBuffer K) conjA conjB alpha A amap B bmap =
      tensorGemmNew conjA conjB alpha A amap B bmap := rfl
    simp only [hd, htoReal, hfin, ← atLayout_toHost, ← getElem_toHost, heq, hu, hη] at h ⊢
    exact h

/-! ### The transfer for complex scalars -/

set_option linter.unusedSimpArgs false in
/-- The complex counterpart of `lawfulRoundingTensorRingOps`: `toComplex`, `RCOps.IsFinite` and the
constants of the real type agree with the host's. -/
theorem lawfulRoundingComplexTensorRingOps {R : Type} {RCL : Type} [OpenCLType R RCL]
    [ROps R] [ToReal R] [RCOps R K] [ROps (CL R)] [ToReal (CL R)] [RCOps (CL R) (CL K)]
    [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (htoC : ∀ z : CL K, RCOps.toComplex z = RCOps.toComplex (OpenCLType.toHost z : K))
    (hfin : ∀ z : CL K, RCOps.IsFinite z ↔ RCOps.IsFinite (OpenCLType.toHost z : K))
    (hu : unitRoundoff (CL R) = unitRoundoff R) (hη : underflowBound (CL R) = underflowBound R)
    (hlaw : ∀ inst, CLRoundingSpec.Lawful (K := K) inst →
      @LawfulRoundingComplexTensorRingOps (Buffer K) K R _ _ _ _ _ inst) :
    LawfulRoundingComplexTensorRingOps (CLBuffer K) (CL K) where
  tensorSum_error_le {r n shape} xs xmap := by
    have hadm := tensorSum_admissible xs xmap
    unfold CLRoundingSpec.SumOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorSum_error_le (Tensor.toHost (X := K) xs) xmap
    have hd : TensorRingOps.tensorSum (Ks := CLBuffer K) xs xmap = tensorSum xs xmap := rfl
    simp only [hd, heq, htoC, hfin, ← atLayout_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr] at h ⊢
    exact h
  tensorDot_error_le {r m n shape} xs xmap ys ymap := by
    have hadm := tensorDot_admissible xs xmap ys ymap
    unfold CLRoundingSpec.DotOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorDot_error_le (Tensor.toHost (X := K) xs) xmap
      (Tensor.toHost (X := K) ys) ymap
    have hd : TensorRingOps.tensorDot (Ks := CLBuffer K) xs xmap ys ymap = tensorDot xs xmap ys ymap := rfl
    simp only [hd, heq, htoC, hfin, ← atLayout_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr] at h ⊢
    exact h
  tensorScal_error_le {r n shape} a xs xmap hxmap i := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorScal_error_le (OpenCLType.toHost a)
      (Tensor.toHost (X := K) xs) xmap hxmap i
    have hd : TensorRingOps.tensorScal (Ks := CLBuffer K) a xs xmap hxmap = tensorScal a xs xmap hxmap := rfl
    simp only [hd, toHost_tensorScal, htoC, hfin, ← atLayout_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr] at h ⊢
    exact h
  tensorMul_error_le {r m n shape} xs xmap ys ymap hymap i := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorMul_error_le (Tensor.toHost (X := K) xs) xmap
      (Tensor.toHost (X := K) ys) ymap hymap i
    have hd : TensorRingOps.tensorMul (Ks := CLBuffer K) xs xmap ys ymap hymap =
      tensorMul xs xmap ys ymap hymap := rfl
    simp only [hd, toHost_tensorMul, htoC, hfin, ← atLayout_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr] at h ⊢
    exact h
  tensorAxpy_error_le {r m n shape} a xs xmap ys ymap hymap i := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorAxpy_error_le (OpenCLType.toHost a)
      (Tensor.toHost (X := K) xs) xmap (Tensor.toHost (X := K) ys) ymap hymap i
    have hd : TensorRingOps.tensorAxpy (Ks := CLBuffer K) a xs xmap ys ymap hymap =
      tensorAxpy a xs xmap ys ymap hymap := rfl
    simp only [hd, toHost_tensorAxpy, htoC, hfin, ← atLayout_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr] at h ⊢
    exact h
  tensorAxpySelf_error_le {r n shape} a data srcMap dstMap hdst hdisj i := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorAxpySelf_error_le (OpenCLType.toHost a)
      (Tensor.toHost (X := K) data) srcMap dstMap hdst hdisj i
    have hd : TensorRingOps.tensorAxpySelf (Ks := CLBuffer K) a data srcMap dstMap hdst hdisj =
      tensorAxpySelf a data srcMap dstMap hdst hdisj := rfl
    simp only [hd, toHost_tensorAxpySelf, htoC, hfin, ← atLayout_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr] at h ⊢
    exact h
  tensorGer_error_le {an xn yn rr rc rows cols} alpha x xmap y ymap A amap hamap i j := by
    have h := (hlaw _ CLRoundingSpec.generic_lawful).tensorGer_error_le (OpenCLType.toHost alpha)
      (Tensor.toHost (X := K) x) xmap (Tensor.toHost (X := K) y) ymap (Tensor.toHost (X := K) A) amap
      hamap i j
    have hd : TensorRingOps.tensorGer (Ks := CLBuffer K) alpha x xmap y ymap A amap hamap =
      tensorGer alpha x xmap y ymap A amap hamap := rfl
    simp only [hd, toHost_tensorGer, htoC, hfin, ← atLayout_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr] at h ⊢
    exact h
  tensorGemv_error_le {an xn yn ra rc rows cols} conjA alpha beta A amap x xmap y ymap hymap i := by
    have hadm := tensorGemv_admissible conjA alpha beta A amap x xmap y ymap hymap
    unfold CLRoundingSpec.GemvOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorGemv_error_le conjA (OpenCLType.toHost alpha) (beta.map OpenCLType.toHost)
      (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) x) xmap (Tensor.toHost (X := K) y) ymap
      hymap i
    have hd : TensorRingOps.tensorGemv (Ks := CLBuffer K) conjA alpha beta A amap x xmap y ymap hymap =
      tensorGemv conjA alpha beta A amap x xmap y ymap hymap := rfl
    have hfun : (RCOps.toComplex : CL K → ℂ) = fun z => RCOps.toComplex (OpenCLType.toHost z : K) := funext htoC
    simp only [hd, heq, hfun, hfin, ← atLayout_toHost, ← getElem_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr,
      Option.map_map, Function.comp_def] at h ⊢
    exact h
  tensorGemm_error_le {an bn cn rb ri rj rk bs is js ks} conjA conjB alpha beta A amap B bmap C cmap hcmap
      b i j := by
    have hadm := tensorGemm_admissible conjA conjB alpha beta A amap B bmap C cmap hcmap
    unfold CLRoundingSpec.GemmOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorGemm_error_le conjA conjB (OpenCLType.toHost alpha)
      (beta.map OpenCLType.toHost) (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) B) bmap
      (Tensor.toHost (X := K) C) cmap hcmap b i j
    have hd : TensorRingOps.tensorGemm (Ks := CLBuffer K) conjA conjB alpha beta A amap B bmap C cmap hcmap =
      tensorGemm conjA conjB alpha beta A amap B bmap C cmap hcmap := rfl
    have hfun : (RCOps.toComplex : CL K → ℂ) = fun z => RCOps.toComplex (OpenCLType.toHost z : K) := funext htoC
    simp only [hd, heq, hfun, hfin, ← atLayout_toHost, ← getElem_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr,
      Option.map_map, Function.comp_def] at h ⊢
    exact h
  tensorGemvNew_error_le {an xn ra rc rows cols} conjA alpha A amap x xmap i := by
    have hadm := tensorGemvNew_admissible conjA alpha A amap x xmap
    unfold CLRoundingSpec.GemvNewOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorGemvNew_error_le conjA (OpenCLType.toHost alpha)
      (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) x) xmap i
    have hd : TensorRingOps.tensorGemvNew (Ks := CLBuffer K) conjA alpha A amap x xmap =
      tensorGemvNew conjA alpha A amap x xmap := rfl
    have hfun : (RCOps.toComplex : CL K → ℂ) = fun z => RCOps.toComplex (OpenCLType.toHost z : K) := funext htoC
    simp only [hd, heq, hfun, hfin, ← atLayout_toHost, ← getElem_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr,
      Option.map_map, Function.comp_def] at h ⊢
    exact h
  tensorGemmNew_error_le {an bn rb ri rj rk bs is js ks} conjA conjB alpha A amap B bmap b i j := by
    have hadm := tensorGemmNew_admissible conjA conjB alpha A amap B bmap
    unfold CLRoundingSpec.GemmNewOK at hadm
    obtain ⟨inst, hL, heq⟩ := hadm
    have h := (hlaw inst hL).tensorGemmNew_error_le conjA conjB (OpenCLType.toHost alpha)
      (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) B) bmap b i j
    have hd : TensorRingOps.tensorGemmNew (Ks := CLBuffer K) conjA conjB alpha A amap B bmap =
      tensorGemmNew conjA conjB alpha A amap B bmap := rfl
    have hfun : (RCOps.toComplex : CL K → ℂ) = fun z => RCOps.toComplex (OpenCLType.toHost z : K) := funext htoC
    simp only [hd, heq, hfun, hfin, ← atLayout_toHost, ← getElem_toHost, hu, hη, cmulRelErr, cmulAbsErr, cdotAbsErr,
      Option.map_map, Function.comp_def] at h ⊢
    exact h

end CLScalar

/-! ### The instances -/

/-- The rounding laws of the hand-written tensor algebra on `CLFloat32`. -/
theorem HandWritten.lawfulRoundingFloat32 :
    @LawfulRoundingTensorRingOps (CLBuffer Float32) CLFloat32 _ _ _ _ HandWritten.tensorRingOps :=
  CLScalar.lawfulRoundingTensorRingOps CLFloat32.toReal_def CLFloat32.isFinite_toHost
    CLFloat32.unitRoundoff_eq CLFloat32.underflowBound_eq (fun _ h => h)

/-- The rounding laws of the hand-written tensor algebra on `CLFloat64`. -/
theorem HandWritten.lawfulRoundingFloat64 :
    @LawfulRoundingTensorRingOps (CLBuffer Float64) CLFloat64 _ _ _ _ HandWritten.tensorRingOps :=
  CLScalar.lawfulRoundingTensorRingOps CLFloat64.toReal_def CLFloat64.isFinite_toHost
    CLFloat64.unitRoundoff_eq CLFloat64.underflowBound_eq (fun _ h => h)

/-- The rounding laws of the hand-written tensor algebra on `CLComplex32`. -/
theorem HandWritten.lawfulRoundingComplex32 :
    @LawfulRoundingComplexTensorRingOps (CLBuffer Complex32) CLComplex32 CLFloat32 _ _ _ _ _ HandWritten.tensorRingOps :=
  CLScalar.lawfulRoundingComplexTensorRingOps (R := Float32) CLComplex32.toComplex_toHost
    CLComplex32.isFinite_toHost CLFloat32.unitRoundoff_eq CLFloat32.underflowBound_eq (fun _ h => h)

/-- The rounding laws of the hand-written tensor algebra on `CLComplex64`. -/
theorem HandWritten.lawfulRoundingComplex64 :
    @LawfulRoundingComplexTensorRingOps (CLBuffer Complex64) CLComplex64 CLFloat64 _ _ _ _ _ HandWritten.tensorRingOps :=
  CLScalar.lawfulRoundingComplexTensorRingOps (R := Float64) CLComplex64.toComplex_toHost
    CLComplex64.isFinite_toHost CLFloat64.unitRoundoff_eq CLFloat64.underflowBound_eq (fun _ h => h)

end NumLean
