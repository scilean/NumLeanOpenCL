module

public import NumLeanOpenCL.Data.Ring.Laws
public import NumLeanOpenCL.Data.Ring.Reduce
public import NumLeanOpenCL.Data.Ring.Gemv
public import NumLeanOpenCL.Data.Ring.Gemm

/-!
# Facts about the GEMV specification; the device reductions are admissible values

The device reductions (`tensorSum`, `tensorDot`, `tensorGemv`, `tensorGemm`) have admissible values as
logical bodies (`Data/Ring/Admissible.lean`): their host images are what some lawful host kernel returns
(`CLScalar.tensorSum_admissible`, …), and `Data/Ring/Rounding.lean` gives NumLean's rounding laws. Nothing
fixes their order, so there are no exact host-image laws for them.

What remains here is about the specifications that the current kernels happen to compute (the tests compare
against them): `OpenCL.Spec.tensorGemv_eq_of_lt`, for rows of fewer than `gemvTreeMinCols` columns the GPU
GEMV specification *is* NumLean's `ArrayType.tensorGemv` in any storage (one lane of the tree is the
sequential fold, `treeReduce_zero_zero`, and the row-major order of `gemvCol` is that of
`NumLean.entries (0...cols)`, `OpenCL.Spec.foldl_entries_zeroRange`); and `Vector.map_tensorGemm`, NumLean's
GEMM commutes with any map preserving `0`, `+` and `*`. No statement here is about floating-point
arithmetic.
-/

public section

namespace NumLean

open Tensor Interfaces.Algebra

/-! ### Short-row GEMV is NumLean's GEMV -/

namespace OpenCL.Spec

variable {Ks : Type} {K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [RingOps K]

/-- Short rows: the row dot of the GPU specification is the fold of NumLean's GEMV. -/
theorem gemvRowDot_eq_fold_of_lt {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) (i : FinHTuple rows)
    (h : HTuple.numel cols < gemvTreeMinCols) :
    gemvRowDot A amap x xmap i =
      (NumLean.entries ((0 : Shape rc)...cols)).foldl
        (fun acc a => acc + A.atLayout amap (i.prod (FinHTuple.ofEntry a)) *
          x.atLayout xmap (FinHTuple.ofEntry a)) 0 := by
  rw [gemvRowDot_of_lt A amap x xmap i h]
  exact foldl_entries_zeroRange cols
    (fun acc c => acc + A.atLayout amap (i.prod c) * x.atLayout xmap c) 0

/-- **Short-row GEMV is NumLean's GEMV.** For rows of fewer than `gemvTreeMinCols` columns the GPU
specification `OpenCL.Spec.tensorGemv` equals NumLean's generic `ArrayType.tensorGemv`, in every storage. -/
theorem tensorGemv_eq_of_lt {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    (alpha beta : K) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) (y : Tensor K (Fin yn))
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) (h : HTuple.numel cols < gemvTreeMinCols) :
    tensorGemv alpha beta A amap x xmap y ymap hymap =
      ArrayType.tensorGemv alpha beta A amap x xmap y ymap hymap := by
  apply Tensor.toVector_injective
  rw [toVector_tensorGemv, ArrayType.toVector_tensorGemv]
  ext k hk
  unfold Vector.tensorGemv
  rw [Layout.getElem_map _ _ _ hymap, Layout.getElem_map _ _ _ hymap]
  split
  · rw [gemvRowDot_eq_fold_of_lt A amap x xmap _ h, LawfulFold.fold_eq_foldl]
    simp only [atLayout_eq_getElem_toVector]
    rfl
  · rfl

end OpenCL.Spec

/-! ### `Fold.fold` along a map: the GEMM of NumLean commutes with `toHost` -/

namespace Vector

/-- A left fold commutes with a map when the step does. -/
theorem map_list_foldl {α β ι : Type} (φ : α → β) (l : List ι) (f : α → ι → α) (g : β → ι → β)
    (hfg : ∀ a i, φ (f a i) = g (φ a) i) (a : α) : φ (l.foldl f a) = l.foldl g (φ a) := by
  induction l generalizing a with
  | nil => rfl
  | cons i l ih => simp only [List.foldl_cons]; rw [ih, hfg]

/-- NumLean's `Vector.tensorGemm` commutes with a map that preserves `0`, `+` and `*`. -/
theorem map_tensorGemm {K K' : Type} [Add K] [Mul K] [Zero K] [Add K'] [Mul K'] [Zero K']
    (φ : K → K') (h0 : φ 0 = 0) (hadd : ∀ a b, φ (a + b) = φ a + φ b)
    (hmul : ∀ a b, φ (a * b) = φ a * φ b) {an bn cn : Nat} {ri rj rk : Rank}
    {is : Shape ri} {js : Shape rj} {ks : Shape rk} (alpha beta : K)
    (A : Vector K an) (amap : Layout (.prod is ks) h(an))
    (B : Vector K bn) (bmap : Layout (.prod ks js) h(bn))
    (C : Vector K cn) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    (tensorGemm alpha beta A amap B bmap C cmap hcmap).map φ =
      tensorGemm (φ alpha) (φ beta) (A.map φ) amap (B.map φ) bmap (C.map φ) cmap hcmap := by
  unfold tensorGemm
  apply Tensor.Layout.map_vector_map φ cmap hcmap
  intro ij c
  rcases ij with ⟨v, hv⟩
  cases v with
  | prod i j =>
    simp only
    rw [hadd, hmul, hmul, LawfulFold.fold_eq_foldl, LawfulFold.fold_eq_foldl,
      map_list_foldl φ _ _ (fun acc k =>
        acc + getElem (A.map φ) (amap (i.prod k.1) : Nat) (by
          apply amap.eval_toScalar_lt
          exact ⟨hv.1, (HTuple.Range.mem_iff_le_lt.mp k.2).2⟩) *
          getElem (B.map φ) (bmap (k.1.prod j) : Nat) (by
            apply bmap.eval_toScalar_lt
            exact ⟨(HTuple.Range.mem_iff_le_lt.mp k.2).2, hv.2⟩)), h0]
    intro a k
    simp only [hadd, hmul, Vector.getElem_map]

end Vector

/-! ### Examples -/

section Examples

variable {an bn cn xn yn : Nat} {ra rc rk : Rank} {rows : Shape ra} {cols : Shape rc} {ks : Shape rk}

-- Short-row GEMV is NumLean's GEMV: on the host storage `Buffer K` and on the device storage.
example (alpha beta : Float32) (A : Tensor Float32 (Fin an)) (amap : Layout (.prod rows h(17)) h(an))
    (x : Tensor Float32 (Fin xn)) (xmap : Layout h(17) h(xn)) (y : Tensor Float32 (Fin yn))
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    OpenCL.Spec.tensorGemv (Ks := Buffer Float32) alpha beta A amap x xmap y ymap hymap =
      ArrayType.tensorGemv (Ks := Buffer Float32) alpha beta A amap x xmap y ymap hymap :=
  OpenCL.Spec.tensorGemv_eq_of_lt alpha beta A amap x xmap y ymap hymap (by decide)

example (alpha beta : Complex32) (A : Tensor Complex32 (Fin an))
    (amap : Layout (.prod rows h(3, 5)) h(an)) (x : Tensor Complex32 (Fin xn)) (xmap : Layout h(3, 5) h(xn))
    (y : Tensor Complex32 (Fin yn)) (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    OpenCL.Spec.tensorGemv (Ks := Buffer Complex32) alpha beta A amap x xmap y ymap hymap =
      ArrayType.tensorGemv (Ks := Buffer Complex32) alpha beta A amap x xmap y ymap hymap :=
  OpenCL.Spec.tensorGemv_eq_of_lt alpha beta A amap x xmap y ymap hymap (by decide)

end Examples

end NumLean
