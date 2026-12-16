/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Spec.ReduceSum

/-!
# The sum of shifted exponentials: `sumExpSub` on the fixed reduction tree

`Spec.sumExpSub xs xmap m` was the logical body of the library's `sumExpSub` kernel (removed 2026-11-19; NumLean's `Tensor.sumExpSub`
is a `mapSum`: one work item in the order of the fold): the strided lane/halving tree of
`NumLeanOpenCL/Spec/Reduce.lean` (`treeSum`: `L = 256` lanes, `G = 64` groups), with the term formed per
element, `ROps.exp (entryAt xs xmap j - m)`, where `entryAt` is the entry at the `j`-th position of the
shape in row-major order. It is NumLean's `Tensor.sumExpSub` (`Fin.foldl` from `0` of `s + exp (x[i] - m)`)
with the additions in the order of the tree; it is not that fold, not even in the model, and the tree
and the fold agree only up to the rounding of the additions and the `exp` of the device
(`sumExpSub_eq_sum`: over a commutative monoid they are the same sum).

`sumExpSubWith ex` takes the function `ex` as an argument, so that the statements over a commutative
monoid do not need a second `Add` instance next to the one of `ROps`.

No law about floating point is stated: the theorems are about the shape of the tree and the
commutation with maps that preserve `0`, `+`, `-` and `exp`.
-/

@[expose] public section

namespace NumLean.OpenCL.Spec

open Tensor

section Tensor

variable {Ks : Type} {K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks]
  {r : Rank} {shape : Shape r}

/-- The reduction tree over `ex (entry - m)`, in the row-major order of the shape: the logical body of
`sumExpSub` with the function `ex` (the `exp`) as a parameter. -/
def sumExpSubWith [Add K] [Zero K] [Sub K] (ex : K → K) {n : Nat} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (m : K) : K :=
  treeSum (HTuple.numel shape) fun j => ex (entryAt xs xmap j - m)

/-- The logical body of `sumExpSub` on the device: the reduction tree over the terms
`ROps.exp (entry - m)` of the entries selected by `xmap`, in row-major order of the shape. -/
def sumExpSub [ROps K] {n : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) (m : K) : K :=
  sumExpSubWith ROps.exp xs xmap m

theorem sumExpSub_def [ROps K] {n : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) (m : K) :
    sumExpSub xs xmap m = treeSum (HTuple.numel shape) fun j => ROps.exp (entryAt xs xmap j - m) := rfl

section Map

variable {Ks' : Type} {K' : Type} [ArrayType Ks' K'] [HasDefaultFlatRepr K' Ks']

/-- A map `φ` that preserves `0`, `+` and `-` and takes `ex` to `ex'` commutes with `sumExpSubWith`, given
that `xs'` has the entries `φ` of those of `xs` at the selected positions. -/
theorem map_sumExpSubWith [Add K] [Zero K] [Sub K] [Add K'] [Zero K'] [Sub K'] (ex : K → K)
    (ex' : K' → K') (φ : K → K') (h0 : φ 0 = 0) (hadd : ∀ a b, φ (a + b) = φ a + φ b)
    (hsub : ∀ a b, φ (a - b) = φ a - φ b) (hex : ∀ a, φ (ex a) = ex' (φ a)) {n n' : Nat}
    (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) (xs' : Tensor K' (Fin n'))
    (xmap' : Layout shape h(n')) (hxs : ∀ j, entryAt xs' xmap' j = φ (entryAt xs xmap j)) (m : K) :
    φ (sumExpSubWith ex xs xmap m) = sumExpSubWith ex' xs' xmap' (φ m) := by
  unfold sumExpSubWith
  rw [map_treeSum φ h0 hadd]
  congr 1
  funext j
  simp only [Function.comp_apply, hex, hsub, hxs]

/-- A map `φ` that preserves `0`, `+`, `-` and `exp` commutes with `sumExpSub`. -/
theorem map_sumExpSub [ROps K] [ROps K'] (φ : K → K') (h0 : φ 0 = 0)
    (hadd : ∀ a b, φ (a + b) = φ a + φ b) (hsub : ∀ a b, φ (a - b) = φ a - φ b)
    (hexp : ∀ a, φ (ROps.exp a) = ROps.exp (φ a)) {n n' : Nat} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (xs' : Tensor K' (Fin n')) (xmap' : Layout shape h(n'))
    (hxs : ∀ j, entryAt xs' xmap' j = φ (entryAt xs xmap j)) (m : K) :
    φ (sumExpSub xs xmap m) = sumExpSub xs' xmap' (φ m) :=
  map_sumExpSubWith ROps.exp ROps.exp φ h0 hadd hsub hexp xs xmap xs' xmap' hxs m

end Map

/-- Over a commutative monoid the tree is the sum of the terms over all positions of the shape: the
tree and NumLean's sequential `sumExpSub` differ only in the order of the additions (and so, on floating
point, in their rounding errors). -/
theorem sumExpSubWith_eq_sum [AddCommMonoid K] [Sub K] (ex : K → K) {n : Nat} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (m : K) :
    sumExpSubWith ex xs xmap m = ∑ i : FinHTuple shape, ex (xs.atLayout xmap i - m) := by
  rw [sumExpSubWith, treeSum_eq_sum]
  exact FinHTuple.Lemmas.sum_fromFin shape (fun i => ex (xs.atLayout xmap i - m))

end Tensor

end NumLean.OpenCL.Spec
