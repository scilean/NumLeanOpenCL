module

public import NumLeanOpenCL.Data.Ring.Instances

/-!
# NumLean's rounding laws on device tensors

`LawfulRoundingTensorRingOps (CLBuffer K) (CL K)` for `Float32`, `Float64` and
`LawfulRoundingComplexTensorRingOps (CLBuffer K) (CL K)` for `Complex32`, `Complex64`: the bounds of every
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

open Tensor

/-! ### `ToReal` on device scalars: the host value's -/

namespace CLFloat32

noncomputable instance : ToReal CLFloat32 where
  toReal x := toReal (toHost x)
  ofReal r := toDevice (ToReal.ofReal r)
  toReal_ofReal hs r := by
    have hs' : Function.Surjective (toReal : Float32 → ℝ) := fun r => by
      obtain ⟨x, hx⟩ := hs r
      exact ⟨toHost x, hx⟩
    show toReal (toHost (toDevice _)) = r
    rw [toHost_toDevice, ToReal.toReal_ofReal hs']
  ofReal_toReal hi x := by
    have hi' : Function.Injective (toReal : Float32 → ℝ) := fun a b h => by
      apply toDevice_injective
      apply hi
      show toReal (toHost (toDevice a)) = toReal (toHost (toDevice b))
      rw [toHost_toDevice, toHost_toDevice, h]
    show toDevice (ToReal.ofReal (toReal (toHost x))) = x
    rw [ToReal.ofReal_toReal hi', toDevice_toHost]

theorem toReal_def (x : CLFloat32) : toReal x = toReal x.toHost := rfl

end CLFloat32

namespace CLFloat64

noncomputable instance : ToReal CLFloat64 where
  toReal x := toReal (toHost x)
  ofReal r := toDevice (ToReal.ofReal r)
  toReal_ofReal hs r := by
    have hs' : Function.Surjective (toReal : Float64 → ℝ) := fun r => by
      obtain ⟨x, hx⟩ := hs r
      exact ⟨toHost x, hx⟩
    show toReal (toHost (toDevice _)) = r
    rw [toHost_toDevice, ToReal.toReal_ofReal hs']
  ofReal_toReal hi x := by
    have hi' : Function.Injective (toReal : Float64 → ℝ) := fun a b h => by
      apply toDevice_injective
      apply hi
      show toReal (toHost (toDevice a)) = toReal (toHost (toDevice b))
      rw [toHost_toDevice, toHost_toDevice, h]
    show toDevice (ToReal.ofReal (toReal (toHost x))) = x
    rw [ToReal.ofReal_toReal hi', toDevice_toHost]

theorem toReal_def (x : CLFloat64) : toReal x = toReal x.toHost := rfl

end CLFloat64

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

namespace CLFloat32

theorem unitRoundoff_eq : unitRoundoff CLFloat32 = unitRoundoff Float32 := by
  unfold unitRoundoff
  rw [toReal_def, toHost_machinePrec]

theorem underflowBound_eq : underflowBound CLFloat32 = underflowBound Float32 := by
  unfold underflowBound
  rw [toReal_def, toHost_minSubnormal]

end CLFloat32

namespace CLFloat64

theorem unitRoundoff_eq : unitRoundoff CLFloat64 = unitRoundoff Float64 := by
  unfold unitRoundoff
  rw [toReal_def, toHost_machinePrec]

theorem underflowBound_eq : underflowBound CLFloat64 = underflowBound Float64 := by
  unfold underflowBound
  rw [toReal_def, toHost_minSubnormal]

end CLFloat64

namespace CLComplex32

theorem toComplex_toHost (z : CLComplex32) : RCOps.toComplex z = RCOps.toComplex z.toHost := by
  show (⟨toReal (re z), toReal (im z)⟩ : ℂ) = ⟨toReal z.toHost.re, toReal z.toHost.im⟩
  rw [CLFloat32.toReal_def, CLFloat32.toReal_def, toHost_re, toHost_im]

theorem isFinite_toHost (z : CLComplex32) : RCOps.IsFinite z ↔ RCOps.IsFinite z.toHost := by
  show ROps.IsFinite (re z) ∧ ROps.IsFinite (im z) ↔ ROps.IsFinite z.toHost.re ∧ ROps.IsFinite z.toHost.im
  rw [CLFloat32.isFinite_toHost, CLFloat32.isFinite_toHost, toHost_re, toHost_im]

end CLComplex32

namespace CLComplex64

theorem toComplex_toHost (z : CLComplex64) : RCOps.toComplex z = RCOps.toComplex z.toHost := by
  show (⟨toReal (re z), toReal (im z)⟩ : ℂ) = ⟨toReal z.toHost.re, toReal z.toHost.im⟩
  rw [CLFloat64.toReal_def, CLFloat64.toReal_def, toHost_re, toHost_im]

theorem isFinite_toHost (z : CLComplex64) : RCOps.IsFinite z ↔ RCOps.IsFinite z.toHost := by
  show ROps.IsFinite (re z) ∧ ROps.IsFinite (im z) ↔ ROps.IsFinite z.toHost.re ∧ ROps.IsFinite z.toHost.im
  rw [CLFloat64.isFinite_toHost, CLFloat64.isFinite_toHost, toHost_re, toHost_im]

end CLComplex64

instance : LawfulRoundingTensorRingOps (CLBuffer Float32) CLFloat32 :=
  CLScalar.lawfulRoundingTensorRingOps CLFloat32.toReal_def CLFloat32.isFinite_toHost
    CLFloat32.unitRoundoff_eq CLFloat32.underflowBound_eq (fun _ h => h)

instance : LawfulRoundingTensorRingOps (CLBuffer Float64) CLFloat64 :=
  CLScalar.lawfulRoundingTensorRingOps CLFloat64.toReal_def CLFloat64.isFinite_toHost
    CLFloat64.unitRoundoff_eq CLFloat64.underflowBound_eq (fun _ h => h)

instance : LawfulRoundingComplexTensorRingOps (CLBuffer Complex32) CLComplex32 :=
  CLScalar.lawfulRoundingComplexTensorRingOps (R := Float32) CLComplex32.toComplex_toHost
    CLComplex32.isFinite_toHost CLFloat32.unitRoundoff_eq CLFloat32.underflowBound_eq (fun _ h => h)

instance : LawfulRoundingComplexTensorRingOps (CLBuffer Complex64) CLComplex64 :=
  CLScalar.lawfulRoundingComplexTensorRingOps (R := Float64) CLComplex64.toComplex_toHost
    CLComplex64.isFinite_toHost CLFloat64.unitRoundoff_eq CLFloat64.underflowBound_eq (fun _ h => h)

end NumLean
