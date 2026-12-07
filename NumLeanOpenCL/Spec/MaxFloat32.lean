/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Spec.OrderedTree
public import NumLeanOpenCL.Data.Scalar
public import NumLeanOpenCL.Data.Tensor

/-!
# `ROps.max` on `Float32` is associative with identity `-∞`; the tree max is `Tensor.maxEntry`

NumLean's `ROps.max x y = if y.isNaN then y else if x < y then y else x` is a *selection*: it returns
one of its operands, bit for bit. Its result is the last NaN, or else the first operand of the
maximum (`+0` and `-0` compare equal, so the earlier zero stays). On `Float32` it is associative
(`Float32.rmax_assoc`) and `negInf` (`0xff800000`) is a two-sided identity (`Float32.rmax_negInf_left`,
`Float32.rmax_negInf_right`), bit for bit. (The model of core's `Float32` has one NaN, and `toBits`
canonicalizes every NaN to `0x7fc00000`, so NaN payloads are not observable from Lean.) The proofs go through the IEEE model
of core's `Float32` (`x.toModel.unpack`): `isNaN` and `<` are defined there, and on non-NaN values `<`
is the order of the extended reals (`lt_iff_extReal_lt`), hence transitive and negatively transitive,
which is what a left-biased selection needs (`sel_assoc`).

The same holds on `CLFloat32` (through `toHost`), so by `orderedTree_succ_eq_foldl` the order-preserving
tree of the max kernel equals NumLean's sequential `Tensor.maxEntry`, exactly:
`tensorMax_eq_maxEntry` on host tensors (`Buffer Float32`), `tensorMax_eq_maxEntry_cl` on
`(CL Float32)^[n + 1]`.

The selection is not commutative (`max (+0) (-0) = +0`, `max (-0) (+0) = -0`; of two NaNs the right
one wins), so the strided tree of `treeReduce` would give other bits on these inputs.
-/

@[expose] public section

namespace NumLean.OpenCL.Spec

open Float.Model Float.Model.UnpackedFloat

/-! ### A left-biased selection is associative -/

/-- The selection `if lt x y then y else x` is associative when `lt` is transitive and negatively
transitive on the three operands. -/
theorem sel_assoc {α : Type*} {lt : α → α → Prop} [DecidableRel lt] {a b c : α}
    (htrans : lt a b → lt b c → lt a c) (hntrans : ¬lt a b → ¬lt b c → ¬lt a c) :
    (if lt (if lt a b then b else a) c then c else if lt a b then b else a) =
      if lt a (if lt b c then c else b) then (if lt b c then c else b) else a := by
  by_cases hab : lt a b <;> by_cases hbc : lt b c
  · simp [hab, hbc, htrans hab hbc]
  · simp [hab, hbc]
  · simp [hab, hbc]
  · simp [hab, hbc, hntrans hab hbc]

/-! ### The order of the IEEE model on non-NaN values -/

/-- The value of an unpacked float in the extended reals (`NaN` is sent to `0`; it is never
compared). -/
noncomputable def extReal : UnpackedFloat → EReal
  | .infinity .positive => ⊤
  | .infinity .negative => ⊥
  | .notANumber => 0
  | .zero s => ((UnpackedFloat.zero s).toReal : EReal)
  | .finite s m e hm => ((UnpackedFloat.finite s m e hm).toReal : EReal)

theorem extReal_of_isFinite {z : UnpackedFloat} (h : z.IsFinite) : extReal z = (z.toReal : EReal) := by
  cases z with
  | infinity s => simp only [UnpackedFloat.IsFinite, UnpackedFloat.isFinite] at h; cases h
  | notANumber => simp only [UnpackedFloat.IsFinite, UnpackedFloat.isFinite] at h; cases h
  | zero s => rfl
  | finite s m e hm => rfl

/-- On canonical non-NaN floats, IEEE `<` is the order of the extended reals. -/
theorem lt_iff_extReal_lt {x y : UnpackedFloat} (hx : IsCanonical .binary32 x)
    (hy : IsCanonical .binary32 y) (hnx : x.isNaN = false) (hny : y.isNaN = false) :
    x.lt y = true ↔ extReal x < extReal y := by
  have hfin : ∀ (z w : UnpackedFloat), IsCanonical .binary32 z → IsCanonical .binary32 w →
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
theorem bits_eq_of_unpack_eq_negInfinity (b : BitVec 32)
    (h : UnpackedFloat.unpack .binary32 b = .infinity .negative) : b = 0xff800000#32 := by
  unfold UnpackedFloat.unpack at h
  simp only at h
  split_ifs at h with h1 h2
  · injection h with hs
    unfold Sign.ofBitVec at hs
    split_ifs at hs with h3
    have e1 := congrArg BitVec.toNat h1
    have e2 := congrArg BitVec.toNat h2
    have e3 : (unpackSign (spec := .binary32) b).toNat ≠ 0 := fun h => h3 (BitVec.eq_of_toNat_eq h)
    simp [unpackExponent, unpackMantissa, unpackSign, BitVec.extractLsb'_toNat,
      Nat.shiftRight_eq_div_pow] at e1 e2 e3
    apply BitVec.eq_of_toNat_eq
    have := b.isLt
    simp only [BitVec.toNat_ofNat]
    omega

/-! ### `ROps.max` on `Float32` -/

/-- `-∞`, the bit pattern `0xff800000`. -/
def Float32.negInf : Float32 := Float32.ofBits 0xff800000

namespace Float32

theorem negInf_toBits : negInf.toBits = 0xff800000 := by decide

theorem unpack_negInf : negInf.toModel.unpack = .infinity .negative := rfl

theorem rmax_def (a b : Float32) : ROps.max a b = if b.isNaN then b else if a < b then b else a :=
  rfl

theorem isNaN_def (a : Float32) : a.isNaN = a.toModel.unpack.isNaN := rfl

theorem lt_iff_unpack (a b : Float32) : a < b ↔ a.toModel.unpack.lt b.toModel.unpack = true := by
  simp only [LT.lt, Float32.lt, decide_eq_true_eq]
  rfl

theorem negInf_isNaN : negInf.isNaN = false := by
  rw [isNaN_def, unpack_negInf]; rfl

theorem not_lt_of_isNaN_left {a : Float32} (b : Float32) (h : a.isNaN = true) : ¬a < b := by
  rw [lt_iff_unpack]
  rw [isNaN_def] at h
  generalize a.toModel.unpack = x at h
  cases x <;> simp_all [UnpackedFloat.isNaN, UnpackedFloat.lt, UnpackedFloat.compare]

theorem not_lt_of_isNaN_right (a : Float32) {b : Float32} (h : b.isNaN = true) : ¬a < b := by
  rw [lt_iff_unpack]
  rw [isNaN_def] at h
  generalize b.toModel.unpack = y at h
  cases y <;> simp_all [UnpackedFloat.isNaN]
  cases a.toModel.unpack <;> simp [UnpackedFloat.lt, UnpackedFloat.compare]

/-- On non-NaN values, `<` is the order of the extended reals. -/
theorem lt_iff_extReal {a b : Float32} (ha : a.isNaN = false) (hb : b.isNaN = false) :
    a < b ↔ extReal a.toModel.unpack < extReal b.toModel.unpack :=
  (lt_iff_unpack a b).trans <| lt_iff_extReal_lt (UnpackedFloat.unpack_isCanonical _ _) (UnpackedFloat.unpack_isCanonical _ _)
    ha hb

theorem rmax_of_not_isNaN (a : Float32) {b : Float32} (hb : b.isNaN = false) :
    ROps.max a b = if a < b then b else a := by
  rw [rmax_def, hb]; rfl

/-- **`ROps.max` on `Float32` is associative**, bit for bit, NaNs, infinities and signed zeros
included. -/
theorem rmax_assoc (a b c : Float32) :
    ROps.max (ROps.max a b) c = ROps.max a (ROps.max b c) := by
  by_cases hc : c.isNaN = true
  · simp [-Float32.isNaN_eq_decide_eq_nan, rmax_def, hc]
  rw [Bool.not_eq_true] at hc
  by_cases hb : b.isNaN = true
  · simp [-Float32.isNaN_eq_decide_eq_nan, rmax_def, hb, hc, not_lt_of_isNaN_left c hb]
  rw [Bool.not_eq_true] at hb
  have hbc : (if b < c then c else b).isNaN = false := by split <;> assumption
  by_cases ha : a.isNaN = true
  · simp [-Float32.isNaN_eq_decide_eq_nan, rmax_of_not_isNaN _ hb, rmax_of_not_isNaN _ hc,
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
theorem rmax_negInf_right (a : Float32) : ROps.max a negInf = a := by
  rw [rmax_of_not_isNaN a negInf_isNaN]
  by_cases ha : a.isNaN = true
  · simp [-Float32.isNaN_eq_decide_eq_nan, not_lt_of_isNaN_left _ ha]
  rw [Bool.not_eq_true] at ha
  have : ¬a < negInf := by
    rw [lt_iff_extReal ha negInf_isNaN, unpack_negInf]
    exact not_lt_bot
  simp [this]

/-- `-∞` is a left identity of `ROps.max`, bit for bit: a non-NaN `a` with `¬(-∞ < a)` unpacks
to `-∞`, whose only bit pattern is `0xff800000`. -/
theorem rmax_negInf_left (a : Float32) : ROps.max negInf a = a := by
  rw [rmax_def]
  by_cases ha : a.isNaN = true
  · simp [-Float32.isNaN_eq_decide_eq_nan, ha]
  simp only [ha, Bool.false_eq_true, ↓reduceIte]
  rw [Bool.not_eq_true] at ha
  split
  · rfl
  next h =>
    rw [lt_iff_extReal negInf_isNaN ha, unpack_negInf, not_lt] at h
    have hu := extReal_eq_bot ha (le_bot_iff.1 h)
    apply Float32.toBits_inj.1
    rw [negInf_toBits]
    apply UInt32.toBitVec_inj.1
    exact (bits_eq_of_unpack_eq_negInfinity _ hu).symm

end Float32

/-! ### `ROps.max` on `CLFloat32`, through `toHost` -/

/-- `-∞` on the device: a host scalar (no upload until a kernel needs it). -/
def CLFloat32.negInf : CLFloat32 := CLFloat32.toDevice Float32.negInf

namespace CLFloat32

theorem negInf_toHost : negInf.toHost = Float32.negInf := CLFloat32.toHost_toDevice _

theorem rmax_toHost (a b : CLFloat32) : (ROps.max a b).toHost = ROps.max a.toHost b.toHost :=
  CLFloat32.toHost_max a b

theorem rmax_assoc (a b c : CLFloat32) :
    ROps.max (ROps.max a b) c = ROps.max a (ROps.max b c) :=
  CLFloat32.ext (by simp only [rmax_toHost, Float32.rmax_assoc])

theorem rmax_negInf_left (a : CLFloat32) : ROps.max negInf a = a :=
  CLFloat32.ext (by rw [rmax_toHost, negInf_toHost, Float32.rmax_negInf_left])

theorem rmax_negInf_right (a : CLFloat32) : ROps.max a negInf = a :=
  CLFloat32.ext (by rw [rmax_toHost, negInf_toHost, Float32.rmax_negInf_right])

/-- The tree the max kernel evaluates, with any number of groups, is the logical body `maxTree` (bit for bit:
`ROps.max` on `CLFloat32` is associative with identity `-∞`). -/
theorem maxTreeAt_eq_maxTree (lgG N : Nat) (f : Fin N → CLFloat32) :
    maxTreeAt (fun a b : CLFloat32 => ROps.max a b) negInf lgG N f =
      maxTree (fun a b : CLFloat32 => ROps.max a b) negInf N f :=
  Spec.maxTreeAt_eq_maxTree rmax_assoc rmax_negInf_left rmax_negInf_right lgG N f

end CLFloat32

/-! ### The tree max is `Tensor.maxEntry` -/

section Tensor

open Tensor

/-- A left fold over `Fin m` is the left fold over `Fin n` for `m = n`, through `Fin.cast`. -/
theorem fin_foldl_cast {α β : Type*} (g : β → α → β) (z : β) :
    ∀ {m n : Nat} (h : m = n) (F : Fin m → α) (G : Fin n → α), (∀ j, F j = G (Fin.cast h j)) →
      Fin.foldl m (fun acc j => g acc (F j)) z = Fin.foldl n (fun acc k => g acc (G k)) z
  | _, _, rfl, F, G, hFG => by
    congr 1; funext acc j; rw [hFG j]; rfl

variable {R Rs : Type} [ROps R] [ArrayType Rs R] [HasDefaultFlatRepr R Rs]

omit [ROps R] in
/-- At the identity layout, the left fold over the entries in row-major order is the left fold over
`x[0], x[1], …`. -/
theorem foldl_entryAt_id (g : R → R → R) (z : R) {n : Nat} (x : Tensor R (Fin n)) :
    Fin.foldl (HTuple.numel (h(n) : HTuple Nat _))
        (fun acc j => g acc (entryAt x (Layout.id h(n)) j)) z =
      Fin.foldl n (fun acc k => g acc x[k]) z :=
  fin_foldl_cast g z (by simp) _ (fun k => x[k]) fun j =>
    (Lemmas.atLayout_def x _ _).trans ((Lemmas.getElem_nat_congr x (Lemmas.layout_id_fromFin n j) _ (by simpa using j.2)).trans
      (Lemmas.getElem_fin_eq_getElem_nat x (Fin.cast (by simp) j)).symm)

/-- For a type whose `ROps.max` is associative with a two-sided identity `e`, the order-preserving
tree of the max kernel over a vector is NumLean's sequential `Tensor.maxEntry`. -/
theorem tensorMaxWith_id_eq_maxEntry [TensorKernelOps Rs R] [LawfulTensorKernelOps Rs R] {e : R}
    (hassoc : ∀ a b c : R, ROps.max (ROps.max a b) c = ROps.max a (ROps.max b c))
    (hleft : ∀ a : R, ROps.max e a = a) (hright : ∀ a : R, ROps.max a e = a) {n : Nat}
    (x : Tensor R (Fin (n + 1))) :
    tensorMaxWith ROps.max e x (Layout.id h(n + 1)) = Tensor.maxEntry x := by
  rw [tensorMaxWith_eq_foldl hassoc hleft hright, foldl_entryAt_id, Fin.foldl_succ, hleft,
    Tensor.Lemmas.maxEntry_eq_foldl]

/-- **The max kernel's logical body is `Tensor.maxEntry`, bit for bit**, on host `Float32` vectors. -/
theorem tensorMax_eq_maxEntry {n : Nat} (x : Float32^[n + 1]) :
    tensorMaxWith (Ks := Buffer Float32) ROps.max Float32.negInf x (Layout.id h(n + 1)) =
      Tensor.maxEntry x :=
  tensorMaxWith_id_eq_maxEntry Float32.rmax_assoc Float32.rmax_negInf_left
    Float32.rmax_negInf_right x

/-- The same on device vectors `(CL Float32)^[n + 1]`, against NumLean's generic `Tensor.maxEntry`
(the per-element device path): both sides by NumLean's generic loops (`instTensorKernelOpsOfArrayType`, a definition
since NumLean `fac0d53e`; the instance of the device storage, which launches the tree, is
`instTensorKernelOpsCLFloat32` of `Data/Kernel/Map.lean`, which imports this module). -/
theorem tensorMax_eq_maxEntry_cl {n : Nat} (x : (CL Float32)^[n + 1]) :
    letI : TensorKernelOps (CLBuffer Float32) CLFloat32 := instTensorKernelOpsOfArrayType
    tensorMaxWith (Ks := CLBuffer Float32) ROps.max CLFloat32.negInf x (Layout.id h(n + 1)) =
      Tensor.maxEntry x :=
  letI : TensorKernelOps (CLBuffer Float32) CLFloat32 := instTensorKernelOpsOfArrayType
  tensorMaxWith_id_eq_maxEntry CLFloat32.rmax_assoc CLFloat32.rmax_negInf_left
    CLFloat32.rmax_negInf_right x

end Tensor

end NumLean.OpenCL.Spec
