module

public import NumLeanOpenCL.Data.Ring.Laws
public import NumLeanOpenCL.Data.Ring.Reduce
public import NumLeanOpenCL.Data.Ring.Gemv
public import NumLeanOpenCL.Data.Ring.Gemm

/-!
# Host-image laws for the reductions, GEMV and GEMM; short-row GEMV is NumLean's GEMV

The host image of every reduction-type operation is its logical body evaluated on the host data:

* `CLScalar.toHost_tensorSum`, `CLScalar.toHost_tensorDot` (`Reduce.lean`): `OpenCLType.toHost` of the
  device result is `OpenCL.Spec.tensorSum`/`tensorDot (Ks := Buffer K)` of `Tensor.toHost`, from
  `OpenCL.Spec.map_tensorSum`/`map_tensorDot` (built on `map_treeReduce`) and the data laws of
  `CLRingScalar` (`toHost_star` for the dot);
* `CLScalar.toHost_tensorGemv` (`Gemv.lean`): `Tensor.toHost` of the device result is
  `OpenCL.Spec.tensorGemv (Ks := Buffer K)` of the host values;
* `CLScalar.toHost_tensorGemm` (here): `Tensor.toHost` of the device result is NumLean's
  `ArrayType.tensorGemm (Ks := Buffer K)` of the host values. It transports `Fold.fold` along `toHost`
  (`Vector.map_tensorGemm`, for any map preserving `0`, `+` and `*`).

`OpenCL.Spec.tensorGemv_eq_of_lt`: for rows of fewer than `gemvTreeMinCols` columns the GPU specification
of GEMV *is* NumLean's `ArrayType.tensorGemv`, in any storage: one lane of the tree is the sequential fold
(`treeReduce_zero_zero`), and the row-major order of `gemvCol` is the order of `NumLean.entries (0...cols)`
(`OpenCL.Spec.foldl_entries_zeroRange`). So short-row GEMV on the device computes exactly NumLean's GEMV,
operation for operation; with an IEEE device (plan note, Settled in Phase 2 (f)) it is bitwise NumLean's
result. No statement here is about floating-point arithmetic.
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

/-! ### The host image of `tensorGemm` -/

namespace CLScalar

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K KCL] [HasDefaultFlatRepr KCL (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]

/-- `tensorGemm` on the device, brought to the host, is NumLean's `ArrayType.tensorGemm` on `Buffer K` with
the host data. -/
theorem toHost_tensorGemm {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (alpha beta : KCL) (A : Tensor KCL (Fin an)) (amap : Layout (.prod is ks) h(an))
    (B : Tensor KCL (Fin bn)) (bmap : Layout (.prod ks js) h(bn))
    (C : Tensor KCL (Fin cn)) (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) :
    Tensor.toHost (X := K) (tensorGemm alpha beta A amap B bmap C cmap hcmap) =
      ArrayType.tensorGemm (Ks := Buffer K) (OpenCLType.toHost alpha) (OpenCLType.toHost beta)
        (Tensor.toHost (X := K) A) amap (Tensor.toHost (X := K) B) bmap (Tensor.toHost (X := K) C) cmap
        hcmap := by
  apply toHost_eq_of_toVector
  rw [toVector_tensorGemm, ArrayType.toVector_tensorGemm, toVector_toHost, toVector_toHost,
    toVector_toHost]
  exact Vector.map_tensorGemm (OpenCLType.toHost : KCL → K) (CLRingScalar.toHost_zero (K := K) (n := e))
    (CLRingScalar.toHost_add (K := K) (n := e)) (CLRingScalar.toHost_mul (K := K) (n := e)) _ _ _ _ _ _ _ _
    hcmap

end CLScalar

/-! ### Instances at `Float32` and `Complex32` -/

section Examples

variable {n m : Nat} {r : Rank} {shape : Shape r}

example (xs : Tensor CLFloat32 (Fin n)) (xmap : Layout shape h(n)) :
    (CLScalar.tensorSum xs xmap).toHost =
      OpenCL.Spec.tensorSum (Ks := Buffer Float32) (Tensor.toHost (X := Float32) xs) xmap :=
  CLScalar.toHost_tensorSum xs xmap

example (xs : Tensor CLComplex32 (Fin n)) (xmap : Layout shape h(n)) :
    (CLScalar.tensorSum xs xmap).toHost =
      OpenCL.Spec.tensorSum (Ks := Buffer Complex32) (Tensor.toHost (X := Complex32) xs) xmap :=
  CLScalar.toHost_tensorSum xs xmap

example (xs : Tensor CLFloat32 (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor CLFloat32 (Fin m))
    (ymap : Layout shape h(m)) :
    (CLScalar.tensorDot xs xmap ys ymap).toHost =
      OpenCL.Spec.tensorDot (Ks := Buffer Float32) (Tensor.toHost (X := Float32) xs) xmap
        (Tensor.toHost (X := Float32) ys) ymap :=
  CLScalar.toHost_tensorDot xs xmap ys ymap

example (xs : Tensor CLComplex32 (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor CLComplex32 (Fin m))
    (ymap : Layout shape h(m)) :
    (CLScalar.tensorDot xs xmap ys ymap).toHost =
      OpenCL.Spec.tensorDot (Ks := Buffer Complex32) (Tensor.toHost (X := Complex32) xs) xmap
        (Tensor.toHost (X := Complex32) ys) ymap :=
  CLScalar.toHost_tensorDot xs xmap ys ymap

variable {an bn cn xn yn : Nat} {ra rc rk : Rank} {rows : Shape ra} {cols : Shape rc} {ks : Shape rk}

example (alpha beta : CLFloat32) (A : Tensor CLFloat32 (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor CLFloat32 (Fin xn)) (xmap : Layout cols h(xn)) (y : Tensor CLFloat32 (Fin yn))
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    Tensor.toHost (X := Float32) (CLScalar.tensorGemv alpha beta A amap x xmap y ymap hymap) =
      OpenCL.Spec.tensorGemv (Ks := Buffer Float32) alpha.toHost beta.toHost
        (Tensor.toHost (X := Float32) A) amap (Tensor.toHost (X := Float32) x) xmap
        (Tensor.toHost (X := Float32) y) ymap hymap :=
  CLScalar.toHost_tensorGemv alpha beta A amap x xmap y ymap hymap

example (alpha beta : CLComplex32) (A : Tensor CLComplex32 (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (x : Tensor CLComplex32 (Fin xn)) (xmap : Layout cols h(xn))
    (y : Tensor CLComplex32 (Fin yn)) (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    Tensor.toHost (X := Complex32) (CLScalar.tensorGemv alpha beta A amap x xmap y ymap hymap) =
      OpenCL.Spec.tensorGemv (Ks := Buffer Complex32) alpha.toHost beta.toHost
        (Tensor.toHost (X := Complex32) A) amap (Tensor.toHost (X := Complex32) x) xmap
        (Tensor.toHost (X := Complex32) y) ymap hymap :=
  CLScalar.toHost_tensorGemv alpha beta A amap x xmap y ymap hymap

example (alpha beta : CLFloat32) (A : Tensor CLFloat32 (Fin an)) (amap : Layout (.prod rows ks) h(an))
    (B : Tensor CLFloat32 (Fin bn)) (bmap : Layout (.prod ks cols) h(bn))
    (C : Tensor CLFloat32 (Fin cn)) (cmap : Layout (.prod rows cols) h(cn)) (hcmap : cmap.Injective) :
    Tensor.toHost (X := Float32) (CLScalar.tensorGemm alpha beta A amap B bmap C cmap hcmap) =
      ArrayType.tensorGemm (Ks := Buffer Float32) alpha.toHost beta.toHost (Tensor.toHost (X := Float32) A)
        amap (Tensor.toHost (X := Float32) B) bmap (Tensor.toHost (X := Float32) C) cmap hcmap :=
  CLScalar.toHost_tensorGemm alpha beta A amap B bmap C cmap hcmap

example (alpha beta : CLComplex32) (A : Tensor CLComplex32 (Fin an))
    (amap : Layout (.prod rows ks) h(an)) (B : Tensor CLComplex32 (Fin bn))
    (bmap : Layout (.prod ks cols) h(bn)) (C : Tensor CLComplex32 (Fin cn))
    (cmap : Layout (.prod rows cols) h(cn)) (hcmap : cmap.Injective) :
    Tensor.toHost (X := Complex32) (CLScalar.tensorGemm alpha beta A amap B bmap C cmap hcmap) =
      ArrayType.tensorGemm (Ks := Buffer Complex32) alpha.toHost beta.toHost
        (Tensor.toHost (X := Complex32) A) amap (Tensor.toHost (X := Complex32) B) bmap
        (Tensor.toHost (X := Complex32) C) cmap hcmap :=
  CLScalar.toHost_tensorGemm alpha beta A amap B bmap C cmap hcmap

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

-- the device wrapper of short-row GEMV is, logically, NumLean's generic GEMV on device scalars
example (alpha beta : CLFloat32) (A : Tensor CLFloat32 (Fin an)) (amap : Layout (.prod rows h(17)) h(an))
    (x : Tensor CLFloat32 (Fin xn)) (xmap : Layout h(17) h(xn)) (y : Tensor CLFloat32 (Fin yn))
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    CLScalar.tensorGemv alpha beta A amap x xmap y ymap hymap =
      ArrayType.tensorGemv (Ks := CLBuffer Float32) alpha beta A amap x xmap y ymap hymap := by
  rw [CLScalar.tensorGemv_eq]
  exact OpenCL.Spec.tensorGemv_eq_of_lt alpha beta A amap x xmap y ymap hymap (by decide)

end Examples

end NumLean
