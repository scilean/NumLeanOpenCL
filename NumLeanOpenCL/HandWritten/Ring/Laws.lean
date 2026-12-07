/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.HandWritten.Ring.Instances
public import NumLeanOpenCL.Data.Ring.Scatter

/-!
# Host-image laws of the elementwise operations, `tensorGer` and `tensorScatterAdd`

From the data laws of `CLRingScalar` (`toHost` maps `+`, `*`, `0`, `star` of the device scalar to those of
the host scalar), the host image of each device operation is NumLean's generic operation on the host
images: with `h x := Tensor.toHost x`,

* `CLScalar.toHost_tensorScal`: `h (tensorScal a xs xmap hx) = ArrayType.tensorScal (toHost a) (h xs) xmap hx`;
* `CLScalar.toHost_tensorAxpy`, `toHost_tensorAxpySelf`, `toHost_tensorMul`, `toHost_tensorGer`
  (`Data/Ring/Elementwise.lean`, proved there next to the operations) and
* `CLScalar.toHost_tensorScatterAdd` (here), all of the same shape, at `Ks := Buffer K`.

They are statements about the logical bodies only (nothing about floating point), and they are what the
tests compare the kernels against. This module adds what the scatter law needs and the pieces that make
such transports one-liners:

* `Tensor.Layout.map_vector_map` and `map₂_vector_map`: `Layout.map`/`Layout.map₂` commute with an
  elementwise map `φ` on the vector when the update function does (`φ (f i x) = g i (φ x)`);
* `Vector.map_tensorScatterAddAt` and `Vector.map_tensorScatterAdd`: the ordered scatter fold (a `Fold.fold` of
  `setElem`, read per destination as the scalar fold `tensorScatterAddAt`) commutes with a map that
  preserves `+`;
* `CLScalar.toHost_tensorScatterAdd`, and `examples` that instantiate all six host-image theorems at
  `Float32` and `Complex32`.
-/

public section

namespace NumLean

attribute [local instance] HandWritten.tensorRingOps

open Tensor

/-! ### `Layout.map` and `Layout.map₂` commute with an elementwise map -/

namespace Tensor.Layout

theorem map_vector_map {α β : Type} (φ : α → β) {n : Nat} {r : Rank} {shape : Shape r}
    (layout : Layout shape h(n)) (hlayout : layout.Injective) (xs : Vector α n)
    (f : FinHTuple shape → α → α) (g : FinHTuple shape → β → β)
    (hfg : ∀ i x, φ (f i x) = g i (φ x)) :
    (Layout.map layout xs f).map φ = Layout.map layout (xs.map φ) g := by
  ext k hk
  simp only [Vector.getElem_map, Layout.Lemmas.getElem_map _ _ _ hlayout]
  split
  · exact hfg _ _
  · rfl

theorem map₂_vector_map {α β : Type} (φ : α → β) {n : Nat} {r : Rank} {shape : Shape r}
    (layout layout' : Layout shape h(n)) (hlayout : layout.Injective)
    (h : Disjoint layout.range layout'.range) (xs : Vector α n)
    (f : FinHTuple shape → α → α → α) (g : FinHTuple shape → β → β → β)
    (hfg : ∀ i x y, φ (f i x y) = g i (φ x) (φ y)) :
    (Layout.map₂ layout layout' xs f).map φ = Layout.map₂ layout layout' (xs.map φ) g := by
  ext k hk
  simp only [Vector.getElem_map, Layout.Lemmas.getElem_map₂ _ _ _ _ hlayout h]
  split
  · simp [hfg]
  · rfl

end Tensor.Layout

/-! ### The ordered scatter fold commutes with a map that preserves `+` -/

namespace Vector

private theorem map_foldl_scalar {α β : Type} (φ : α → β) {ι : Type} (l : List ι) (f : α → ι → α)
    (g : β → ι → β) (hfg : ∀ a i, φ (f a i) = g (φ a) i) (a : α) :
    φ (l.foldl f a) = l.foldl g (φ a) := by
  induction l generalizing a with
  | nil => rfl
  | cons i l ih => simp only [List.foldl_cons]; rw [ih, hfg]

/-- The per-destination scalar fold of the scatter commutes with a map that preserves `+`. -/
theorem map_tensorScatterAddAt {K K' : Type} [Add K] [Add K'] (φ : K → K')
    (hadd : ∀ a b, φ (a + b) = φ a + φ b) {m n : Nat} {r : Rank} {shape : Shape r}
    (src : Vector K n) (srcMap : Layout shape h(n)) (dst : Vector K m) (dstMap : Layout shape h(m))
    (destination : Fin m) :
    φ (tensorScatterAddAt src srcMap dst dstMap destination) =
      tensorScatterAddAt (src.map φ) srcMap (dst.map φ) dstMap destination := by
  unfold tensorScatterAddAt
  rw [LawfulFold.fold_eq_foldl, LawfulFold.fold_eq_foldl]
  rw [map_foldl_scalar φ _ _ (fun acc i =>
    if (dstMap i.1 : Nat) = destination.1 then
      acc + getElem (src.map φ) (srcMap i.1 : Nat) (by
        simpa using FinHTupleMap.Lemmas.eval_toScalar_lt_of_mem srcMap i.1 i.2)
    else acc)]
  · simp
  · intro a i
    by_cases hi : (dstMap i.1 : Nat) = destination.1
    · simp [hi, hadd]
    · simp [hi]

/-- The ordered scatter-add commutes with a map that preserves `+`. -/
theorem map_tensorScatterAdd {K K' : Type} [Add K] [Add K'] (φ : K → K')
    (hadd : ∀ a b, φ (a + b) = φ a + φ b) {m n : Nat} {r : Rank} {shape : Shape r}
    (src : Vector K n) (srcMap : Layout shape h(n)) (dst : Vector K m) (dstMap : Layout shape h(m)) :
    (tensorScatterAdd src srcMap dst dstMap).map φ =
      tensorScatterAdd (src.map φ) srcMap (dst.map φ) dstMap := by
  ext k hk
  have h1 := getElem_tensorScatterAdd src srcMap dst dstMap ⟨k, hk⟩
  have h2 := getElem_tensorScatterAdd (src.map φ) srcMap (dst.map φ) dstMap ⟨k, hk⟩
  simp only [Vector.getElem_map]
  change φ (tensorScatterAdd src srcMap dst dstMap)[(⟨k, hk⟩ : Fin m)] = _
  rw [h1, map_tensorScatterAddAt φ hadd]
  exact h2.symm

end Vector

/-! ### The host image of `tensorScatterAdd` -/

namespace CLScalar

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]

/-- `tensorScatterAdd` on the device, brought to the host, is NumLean's ordered `tensorScatterAdd` on
`Buffer K` with the host data. -/
theorem toHost_tensorScatterAdd {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (src : (CL K)^[n]) (srcMap : Layout shape h(n)) (dst : (CL K)^[m])
    (dstMap : Layout shape h(m)) :
    Tensor.toHost (X := K) (tensorScatterAdd src srcMap dst dstMap) =
      ArrayType.tensorScatterAdd (Ks := Buffer K) (Tensor.toHost (X := K) src) srcMap
        (Tensor.toHost (X := K) dst) dstMap := by
  apply toHost_eq_of_toVector
  rw [toVector_tensorScatterAdd, ArrayType.toVector_tensorScatterAdd, toVector_toHost, toVector_toHost,
    Vector.map_tensorScatterAdd OpenCLType.toHost (CLRingScalar.toHost_add (K := K) (n := e))]

end CLScalar

/-! ### The six laws at `Float32` and `Complex32` -/

section Examples

variable {m n : Nat} {r : Rank} {shape : Shape r}

example (a : CLFloat32) (xs : Tensor CLFloat32 (Fin n)) (xmap : Layout shape h(n)) (hx : xmap.Injective) :
    Tensor.toHost (X := Float32) (CLScalar.tensorScal a xs xmap hx) =
      ArrayType.tensorScal (Ks := Buffer Float32) (OpenCLType.toHost a) (Tensor.toHost (X := Float32) xs)
        xmap hx :=
  CLScalar.toHost_tensorScal a xs xmap hx

example (a : CLComplex32) (xs : Tensor CLComplex32 (Fin n)) (xmap : Layout shape h(n))
    (hx : xmap.Injective) :
    Tensor.toHost (X := Complex32) (CLScalar.tensorScal a xs xmap hx) =
      ArrayType.tensorScal (Ks := Buffer Complex32) (OpenCLType.toHost a)
        (Tensor.toHost (X := Complex32) xs) xmap hx :=
  CLScalar.toHost_tensorScal a xs xmap hx

example (a : CLFloat32) (xs : Tensor CLFloat32 (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor CLFloat32 (Fin m)) (ymap : Layout shape h(m)) (hy : ymap.Injective) :
    Tensor.toHost (X := Float32) (CLScalar.tensorAxpy a xs xmap ys ymap hy) =
      ArrayType.tensorAxpy (Ks := Buffer Float32) (OpenCLType.toHost a) (Tensor.toHost (X := Float32) xs)
        xmap (Tensor.toHost (X := Float32) ys) ymap hy :=
  CLScalar.toHost_tensorAxpy a xs xmap ys ymap hy

example (a : CLComplex32) (xs : Tensor CLComplex32 (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor CLComplex32 (Fin m)) (ymap : Layout shape h(m)) (hy : ymap.Injective) :
    Tensor.toHost (X := Complex32) (CLScalar.tensorAxpy a xs xmap ys ymap hy) =
      ArrayType.tensorAxpy (Ks := Buffer Complex32) (OpenCLType.toHost a)
        (Tensor.toHost (X := Complex32) xs) xmap (Tensor.toHost (X := Complex32) ys) ymap hy :=
  CLScalar.toHost_tensorAxpy a xs xmap ys ymap hy

example (a : CLFloat32) (d : Tensor CLFloat32 (Fin n)) (srcMap dstMap : Layout shape h(n))
    (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    Tensor.toHost (X := Float32) (CLScalar.tensorAxpySelf a d srcMap dstMap hd h) =
      ArrayType.tensorAxpySelf (Ks := Buffer Float32) (OpenCLType.toHost a)
        (Tensor.toHost (X := Float32) d) srcMap dstMap hd h :=
  CLScalar.toHost_tensorAxpySelf a d srcMap dstMap hd h

example (a : CLComplex32) (d : Tensor CLComplex32 (Fin n)) (srcMap dstMap : Layout shape h(n))
    (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    Tensor.toHost (X := Complex32) (CLScalar.tensorAxpySelf a d srcMap dstMap hd h) =
      ArrayType.tensorAxpySelf (Ks := Buffer Complex32) (OpenCLType.toHost a)
        (Tensor.toHost (X := Complex32) d) srcMap dstMap hd h :=
  CLScalar.toHost_tensorAxpySelf a d srcMap dstMap hd h

example (xs : Tensor CLFloat32 (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor CLFloat32 (Fin m))
    (ymap : Layout shape h(m)) (hy : ymap.Injective) :
    Tensor.toHost (X := Float32) (CLScalar.tensorMul xs xmap ys ymap hy) =
      ArrayType.tensorMul (Ks := Buffer Float32) (Tensor.toHost (X := Float32) xs) xmap
        (Tensor.toHost (X := Float32) ys) ymap hy :=
  CLScalar.toHost_tensorMul xs xmap ys ymap hy

example (xs : Tensor CLComplex32 (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor CLComplex32 (Fin m))
    (ymap : Layout shape h(m)) (hy : ymap.Injective) :
    Tensor.toHost (X := Complex32) (CLScalar.tensorMul xs xmap ys ymap hy) =
      ArrayType.tensorMul (Ks := Buffer Complex32) (Tensor.toHost (X := Complex32) xs) xmap
        (Tensor.toHost (X := Complex32) ys) ymap hy :=
  CLScalar.toHost_tensorMul xs xmap ys ymap hy

example {an xn yn : Nat} {rr rc : Rank} {rows : Shape rr} {cols : Shape rc} (alpha : CLFloat32)
    (x : Tensor CLFloat32 (Fin xn)) (xmap : Layout rows h(xn)) (y : Tensor CLFloat32 (Fin yn))
    (ymap : Layout cols h(yn)) (A : Tensor CLFloat32 (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (hamap : amap.Injective) :
    Tensor.toHost (X := Float32) (CLScalar.tensorGer alpha x xmap y ymap A amap hamap) =
      ArrayType.tensorGer (Ks := Buffer Float32) (OpenCLType.toHost alpha) (Tensor.toHost (X := Float32) x)
        xmap (Tensor.toHost (X := Float32) y) ymap (Tensor.toHost (X := Float32) A) amap hamap :=
  CLScalar.toHost_tensorGer alpha x xmap y ymap A amap hamap

example {an xn yn : Nat} {rr rc : Rank} {rows : Shape rr} {cols : Shape rc} (alpha : CLComplex32)
    (x : Tensor CLComplex32 (Fin xn)) (xmap : Layout rows h(xn)) (y : Tensor CLComplex32 (Fin yn))
    (ymap : Layout cols h(yn)) (A : Tensor CLComplex32 (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (hamap : amap.Injective) :
    Tensor.toHost (X := Complex32) (CLScalar.tensorGer alpha x xmap y ymap A amap hamap) =
      ArrayType.tensorGer (Ks := Buffer Complex32) (OpenCLType.toHost alpha)
        (Tensor.toHost (X := Complex32) x) xmap (Tensor.toHost (X := Complex32) y) ymap
        (Tensor.toHost (X := Complex32) A) amap hamap :=
  CLScalar.toHost_tensorGer alpha x xmap y ymap A amap hamap

example (src : Tensor CLFloat32 (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor CLFloat32 (Fin m))
    (dstMap : Layout shape h(m)) :
    Tensor.toHost (X := Float32) (CLScalar.tensorScatterAdd src srcMap dst dstMap) =
      ArrayType.tensorScatterAdd (Ks := Buffer Float32) (Tensor.toHost (X := Float32) src) srcMap
        (Tensor.toHost (X := Float32) dst) dstMap :=
  CLScalar.toHost_tensorScatterAdd src srcMap dst dstMap

example (src : Tensor CLComplex32 (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor CLComplex32 (Fin m))
    (dstMap : Layout shape h(m)) :
    Tensor.toHost (X := Complex32) (CLScalar.tensorScatterAdd src srcMap dst dstMap) =
      ArrayType.tensorScatterAdd (Ks := Buffer Complex32) (Tensor.toHost (X := Complex32) src) srcMap
        (Tensor.toHost (X := Complex32) dst) dstMap :=
  CLScalar.toHost_tensorScatterAdd src srcMap dst dstMap

end Examples

end NumLean
