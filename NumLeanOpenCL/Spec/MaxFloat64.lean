/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Spec.MaxFloat32

/-!
# `ROps.max` on `Float64` is associative with identity `-∞`; the tree max is `Tensor.maxEntry`

The `binary64` counterpart of `Spec/MaxFloat32.lean`, through the IEEE model of core's `Float` (`Float64`):
`Float64.rmax_assoc`, `rmax_negInf_left`/`right` (`-∞` is the bit pattern `0xfff0000000000000`), the same on
`CLFloat64`, and the tree max equals `Tensor.maxEntry` (`tensorMax_eq_maxEntry`, `tensorMax_eq_maxEntry_cl`).
The precision-independent lemmas (`sel_assoc`, `extReal`) are those of the `Float32` file.
-/

@[expose] public section

namespace NumLean.OpenCL.Spec

open Float.Model Float.Model.UnpackedFloat

/-- On canonical non-NaN floats, IEEE `<` is the order of the extended reals. -/
theorem lt_iff_extReal_lt64 {x y : UnpackedFloat} (hx : IsCanonical .binary64 x)
    (hy : IsCanonical .binary64 y) (hnx : x.isNaN = false) (hny : y.isNaN = false) :
    x.lt y = true ↔ extReal x < extReal y := by
  have hfin : ∀ (z w : UnpackedFloat), IsCanonical .binary64 z → IsCanonical .binary64 w →
      z.IsFinite → w.IsFinite → (z.lt w = true ↔ extReal z < extReal w) := by
    intro z w hz hw hfz hfw
    rw [UnpackedFloat.lt_iff_toReal_lt z w hz hw hfz hfw, extReal_of_isFinite hfz,
      extReal_of_isFinite hfw, EReal.coe_lt_coe_iff]
  cases x with
  | notANumber => simp [UnpackedFloat.isNaN] at hnx
  | infinity s =>
    cases y with
    | notANumber => simp [UnpackedFloat.isNaN] at hny
    | infinity t => cases s <;> cases t <;> decide
    | zero t => cases s <;> simp [UnpackedFloat.lt, UnpackedFloat.compare, extReal]
    | finite t m e hm => cases s <;> cases t <;> simp [UnpackedFloat.lt, UnpackedFloat.compare, extReal]
  | zero s =>
    cases y with
    | notANumber => simp [UnpackedFloat.isNaN] at hny
    | infinity t => cases s <;> cases t <;> simp [UnpackedFloat.lt, UnpackedFloat.compare, extReal]
    | zero t => exact hfin _ _ hx hy rfl rfl
    | finite t m e hm => exact hfin _ _ hx hy rfl rfl
  | finite s m e hm =>
    cases y with
    | notANumber => simp [UnpackedFloat.isNaN] at hny
    | infinity t => cases s <;> cases t <;> simp [UnpackedFloat.lt, UnpackedFloat.compare, extReal]
    | zero t => exact hfin _ _ hx hy rfl rfl
    | finite t m e hm => exact hfin _ _ hx hy rfl rfl

/-- The only bit pattern that unpacks to `-∞` is `0xff800000`. -/
theorem bits_eq_of_unpack_eq_negInfinity64 (b : BitVec 64)
    (h : UnpackedFloat.unpack .binary64 b = .infinity .negative) : b = 0xfff0000000000000#64 := by
  unfold UnpackedFloat.unpack at h
  simp only at h
  split_ifs at h with h1 h2
  · injection h with hs
    unfold Sign.ofBitVec at hs
    split_ifs at hs with h3
    have e1 := congrArg BitVec.toNat h1
    have e2 := congrArg BitVec.toNat h2
    have e3 : (unpackSign (spec := .binary64) b).toNat ≠ 0 := fun h => h3 (BitVec.eq_of_toNat_eq h)
    simp [unpackExponent, unpackMantissa, unpackSign, BitVec.extractLsb'_toNat,
      Nat.shiftRight_eq_div_pow] at e1 e2 e3
    apply BitVec.eq_of_toNat_eq
    have := b.isLt
    simp only [BitVec.toNat_ofNat]
    omega

/-! ### `ROps.max` on `Float64` -/

/-- `-∞`, the bit pattern `0xfff0000000000000`. -/
def Float64.negInf : Float64 := Float.ofBits 0xfff0000000000000

namespace Float64

theorem negInf_toBits : negInf.toBits = 0xfff0000000000000 := by decide

theorem unpack_negInf : negInf.toModel.unpack = .infinity .negative := rfl

theorem rmax_def (a b : Float64) : ROps.max a b = if b.isNaN then b else if a < b then b else a :=
  rfl

theorem isNaN_def (a : Float64) : a.isNaN = a.toModel.unpack.isNaN := rfl

theorem lt_iff_unpack (a b : Float64) : a < b ↔ a.toModel.unpack.lt b.toModel.unpack = true := by
  simp only [LT.lt, Float.lt, decide_eq_true_eq]
  rfl

theorem negInf_isNaN : negInf.isNaN = false := by
  rw [isNaN_def, unpack_negInf]; rfl

theorem not_lt_of_isNaN_left {a : Float64} (b : Float64) (h : a.isNaN = true) : ¬a < b := by
  rw [lt_iff_unpack]
  rw [isNaN_def] at h
  generalize a.toModel.unpack = x at h
  cases x <;> simp_all [UnpackedFloat.isNaN, UnpackedFloat.lt, UnpackedFloat.compare]

theorem not_lt_of_isNaN_right (a : Float64) {b : Float64} (h : b.isNaN = true) : ¬a < b := by
  rw [lt_iff_unpack]
  rw [isNaN_def] at h
  generalize b.toModel.unpack = y at h
  cases y <;> simp_all [UnpackedFloat.isNaN]
  cases a.toModel.unpack <;> simp [UnpackedFloat.lt, UnpackedFloat.compare]

/-- On non-NaN values, `<` is the order of the extended reals. -/
theorem lt_iff_extReal {a b : Float64} (ha : a.isNaN = false) (hb : b.isNaN = false) :
    a < b ↔ extReal a.toModel.unpack < extReal b.toModel.unpack :=
  (lt_iff_unpack a b).trans <| lt_iff_extReal_lt64 (UnpackedFloat.unpack_isCanonical _ _) (UnpackedFloat.unpack_isCanonical _ _)
    ha hb

theorem rmax_of_not_isNaN (a : Float64) {b : Float64} (hb : b.isNaN = false) :
    ROps.max a b = if a < b then b else a := by
  rw [rmax_def, hb]; rfl

/-- **`ROps.max` on `Float64` is associative**, bit for bit, NaNs, infinities and signed zeros
included. -/
theorem rmax_assoc (a b c : Float64) :
    ROps.max (ROps.max a b) c = ROps.max a (ROps.max b c) := by
  by_cases hc : c.isNaN = true
  · simp [-Float.isNaN_eq_decide_eq_nan, rmax_def, hc]
  rw [Bool.not_eq_true] at hc
  by_cases hb : b.isNaN = true
  · simp [-Float.isNaN_eq_decide_eq_nan, rmax_def, hb, hc, not_lt_of_isNaN_left c hb]
  rw [Bool.not_eq_true] at hb
  have hbc : (if b < c then c else b).isNaN = false := by split <;> assumption
  by_cases ha : a.isNaN = true
  · simp [-Float.isNaN_eq_decide_eq_nan, rmax_of_not_isNaN _ hb, rmax_of_not_isNaN _ hc,
      rmax_of_not_isNaN _ hbc, not_lt_of_isNaN_left _ ha]
  rw [Bool.not_eq_true] at ha
  rw [rmax_of_not_isNaN a hb, rmax_of_not_isNaN b hc, rmax_of_not_isNaN _ hc,
    rmax_of_not_isNaN a hbc]
  refine sel_assoc (fun h1 h2 => ?_) (fun h1 h2 => ?_)
  · rw [lt_iff_extReal ha hb] at h1
    rw [lt_iff_extReal hb hc] at h2
    exact (lt_iff_extReal ha hc).2 (h1.trans h2)
  · rw [lt_iff_extReal ha hb, not_lt] at h1
    rw [lt_iff_extReal hb hc, not_lt] at h2
    rw [lt_iff_extReal ha hc, not_lt]
    exact h2.trans h1

theorem extReal_eq_bot {x : UnpackedFloat} (hx : x.isNaN = false) (h : extReal x = ⊥) :
    x = .infinity .negative := by
  cases x with
  | infinity s => cases s <;> simp_all [extReal]
  | notANumber => simp [UnpackedFloat.isNaN] at hx
  | zero s => simp [extReal] at h
  | finite s m e hm => simp [extReal] at h

/-- `-∞` is a right identity of `ROps.max`. -/
theorem rmax_negInf_right (a : Float64) : ROps.max a negInf = a := by
  rw [rmax_of_not_isNaN a negInf_isNaN]
  by_cases ha : a.isNaN = true
  · simp [-Float.isNaN_eq_decide_eq_nan, not_lt_of_isNaN_left _ ha]
  rw [Bool.not_eq_true] at ha
  have : ¬a < negInf := by
    rw [lt_iff_extReal ha negInf_isNaN, unpack_negInf]
    exact not_lt_bot
  simp [this]

/-- `-∞` is a left identity of `ROps.max`, bit for bit: a non-NaN `a` with `¬(-∞ < a)` unpacks
to `-∞`, whose only bit pattern is `0xfff0000000000000`. -/
theorem rmax_negInf_left (a : Float64) : ROps.max negInf a = a := by
  rw [rmax_def]
  by_cases ha : a.isNaN = true
  · simp [-Float.isNaN_eq_decide_eq_nan, ha]
  simp only [ha, Bool.false_eq_true, ↓reduceIte]
  rw [Bool.not_eq_true] at ha
  split
  · rfl
  next h =>
    rw [lt_iff_extReal negInf_isNaN ha, unpack_negInf, not_lt] at h
    have hu := extReal_eq_bot ha (le_bot_iff.1 h)
    apply Float.toBits_inj.1
    rw [negInf_toBits]
    apply UInt64.toBitVec_inj.1
    exact (bits_eq_of_unpack_eq_negInfinity64 _ hu).symm

end Float64

/-! ### `ROps.max` on `CLFloat64`, through `toHost` -/

/-- `-∞` on the device: a host scalar (no upload until a kernel needs it). -/
def CLFloat64.negInf : CLFloat64 := CLFloat64.toDevice Float64.negInf

namespace CLFloat64

theorem negInf_toHost : negInf.toHost = Float64.negInf := CLFloat64.toHost_toDevice _

theorem rmax_toHost (a b : CLFloat64) : (ROps.max a b).toHost = ROps.max a.toHost b.toHost :=
  CLFloat64.toHost_max a b

theorem rmax_assoc (a b c : CLFloat64) :
    ROps.max (ROps.max a b) c = ROps.max a (ROps.max b c) :=
  CLFloat64.ext (by simp only [rmax_toHost, Float64.rmax_assoc])

theorem rmax_negInf_left (a : CLFloat64) : ROps.max negInf a = a :=
  CLFloat64.ext (by rw [rmax_toHost, negInf_toHost, Float64.rmax_negInf_left])

theorem rmax_negInf_right (a : CLFloat64) : ROps.max a negInf = a :=
  CLFloat64.ext (by rw [rmax_toHost, negInf_toHost, Float64.rmax_negInf_right])

/-- The tree the max kernel evaluates, with any number of groups, is the logical body `maxTree` (bit for bit:
`ROps.max` on `CLFloat64` is associative with identity `-∞`). -/
theorem maxTreeAt_eq_maxTree (lgG N : Nat) (f : Fin N → CLFloat64) :
    maxTreeAt (fun a b : CLFloat64 => ROps.max a b) negInf lgG N f =
      maxTree (fun a b : CLFloat64 => ROps.max a b) negInf N f :=
  Spec.maxTreeAt_eq_maxTree rmax_assoc rmax_negInf_left rmax_negInf_right lgG N f

end CLFloat64

/-! ### The tree max is `Tensor.maxEntry` -/

section Tensor

open Tensor

/-- **The max kernel's logical body is `Tensor.maxEntry`, bit for bit**, on host `Float64` vectors. -/
theorem tensorMax_eq_maxEntry64 {n : Nat} (x : Float64^[n + 1]) :
    tensorMaxWith (Ks := Buffer Float64) ROps.max Float64.negInf x (Layout.id h(n + 1)) =
      Tensor.maxEntry x :=
  tensorMaxWith_id_eq_maxEntry Float64.rmax_assoc Float64.rmax_negInf_left
    Float64.rmax_negInf_right x

/-- The same on device vectors `(CL Float64)^[n + 1]`, against NumLean's generic `Tensor.maxEntry`
(the per-element device path): both sides by NumLean's generic loops (`instTensorKernelOpsOfArrayType`, a definition
since NumLean `fac0d53e`; the instance of the device storage, which launches the tree, is
`instTensorKernelOpsCLFloat64` of `Data/Kernel/Map.lean`, which imports this module). -/
theorem tensorMax_eq_maxEntry_cl64 {n : Nat} (x : (CL Float64)^[n + 1]) :
    letI : TensorKernelOps (CLBuffer Float64) CLFloat64 := instTensorKernelOpsOfArrayType
    tensorMaxWith (Ks := CLBuffer Float64) ROps.max CLFloat64.negInf x (Layout.id h(n + 1)) =
      Tensor.maxEntry x :=
  letI : TensorKernelOps (CLBuffer Float64) CLFloat64 := instTensorKernelOpsOfArrayType
  tensorMaxWith_id_eq_maxEntry CLFloat64.rmax_assoc CLFloat64.rmax_negInf_left
    CLFloat64.rmax_negInf_right x

end Tensor

end NumLean.OpenCL.Spec
