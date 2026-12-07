/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Kernel.Complex
public import NumLean.Kernel.Ops.UpdateLemmas
public import NumLean.Kernel.Complex.OpsLemmas
public import NumLean.Kernel.Complex.ReprLemmas
public import NumLean.Kernel.Run.ElemKernelLemmas
public import NumLean.Kernel.OfFn.Internal.Lookup
public import NumLean.Interface.Spec.TensorTypeLemmas
public import NumLean.Interface.TensorType
public import NumLean.Index.Internal.LayoutRange
public import NumLean.Index.Internal.LayoutInjective
public import NumLean.Kernel.Ops.Internal.Update
public import NumLean.Kernel.Complex.Internal.Ops
public import NumLean.Kernel.Complex.Internal.Lib
public import NumLean.Kernel.IR.AxesLemmas
public import NumLean.Kernel.IR.LoadsLemmas
public import NumLean.Kernel.Run.StoreKernelLemmas
public import NumLean.Kernel.Run.StoreKernel.RunLemmas

/-!
# `TensorType` of the device scalars by kernels of NumLean's language

`TensorType (CLBuffer K) (K := CL K)` for `K = Float32, Float64, Complex32, Complex64`: every method is launches of
kernels of NumLean's kernel language through `KernelOps (CL R)` (`Kernel/Run.lean`), with the exact laws of the
class (`Vector.copySlice`, `Vector.copySliceSelf`, `Vector.swapSliceSelf`, `Vector.copyGather`) proved in every
model. Nothing is trusted beyond the launch of `KernelOps` (and, for the complex scalars, the reinterpretation
`PairStorage` of `Kernel/Complex.lean`).

* `copySlice`: one launch in place, `KernelLang.Ops.copySlice` (real: `updN .set`) or `Ops.cupd .set` (complex:
  `cupdN .set` on the pairs of the parts);
* `copySliceSelf data src dst`: real scalars, **one launch in place** of `copySelfN` (below: a store kernel that reads
  the source slice of the buffer it stores into the destination slice of; the disjointness of the slices is what
  lets it, `Copy.Lemmas.copySelfN_inPlace`); complex scalars, **two copies through a fresh row-major buffer**
  (`copySliceSelfVia`): the source slice into a buffer of `shape.numel` entries (a fill and one launch), then the
  buffer into the destination slice (one launch);
* `swapSliceSelf data map map'` (`swapSliceSelfVia`): the slice `map'` into a fresh row-major buffer (a fill and one
  launch), `copySliceSelf` from `map` to `map'`, the buffer into `map` (one launch);
* `copyGather src map`: **one launch** of `lookupK τ` (below), whose work item `e` reads the table of the lookup map
  at the block `e / width` and the source at `table[e / width] * width + e % width`; the table is an input buffer
  of integers (`AnyBuf.ofLookupMap`: 32-bit words for `n ≤ 2 ^ 31`). For complex scalars the source is read as
  pairs (`Cx.toPairs`) and the result is read as complex scalars (`Cx.ofPairs`).

The laws: `Copy.Lemmas.toVector_copyGatherR`, `toVector_copyGatherC`, `toVector_copySliceSelfR`, the field
`toVector_run` of `copySliceFnR`, `copySliceFnC`, and `Copy.Lemmas.toVector_copySliceSelfVia`,
`toVector_swapSliceSelfVia` (from `Copy.Lemmas.copySlice_rowMajor_eq_copySliceSelf`,
`copySlice_rowMajor_eq_swapSliceSelf`: the copies through a row-major buffer are the specifications, on vectors).

The hand-written kernels of `opencl/layout.cl` that ran these methods before are `HandWritten/TensorType.lean`,
kept as a reference for the benchmarks.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-! ## The copies through a row-major buffer, on vectors -/

section VectorLemmas

variable {α : Type} {n : Nat} {r : Rank} {shape : Shape r}

/-- The row-major layout is injective. -/
theorem Copy.Lemmas.injective_rowMajor (shape : Shape r) : (Layout.rowMajor shape).Injective :=
  FinHTupleMap.Lemmas.injective_rowMajorMap shape

/-- An entry of a copy into a row-major buffer, read at the row-major position of an index: the entry of the
source the source layout sends the index to. -/
theorem Copy.Lemmas.getElem_copySlice_rowMajor {m : Nat} (v : Vector α m) (srcMap : Layout shape h(m))
    (w : Vector α shape.numel) (t : FinHTuple shape) :
    (Vector.copySlice v srcMap w (Layout.rowMajor shape) (injective_rowMajor shape))[(Layout.rowMajor shape t : Nat)]'
      (FinHTupleMap.Lemmas.eval_toScalar_lt _ _ t.isLt)
      = v[srcMap t] := by
  rw [Vector.getElem_copySlice]
  simp only [FinHTupleMap.Lemmas.mem_rangeNat_eval, ↓reduceDIte,
    FinHTupleMap.Lemmas.rangeNatInv_eval _ t (injective_rowMajor shape)]

/-- **`copySliceSelf` is two copies through a row-major buffer**: the source slice into the buffer, the buffer into
the destination slice. -/
theorem Copy.Lemmas.copySlice_rowMajor_eq_copySliceSelf (data : Vector α n) (srcMap dstMap : Layout shape h(n))
    (w : Vector α shape.numel) (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    Vector.copySlice (Vector.copySlice data srcMap w (Layout.rowMajor shape) (injective_rowMajor shape))
        (Layout.rowMajor shape) data dstMap hdst
      = Vector.copySliceSelf data srcMap dstMap hdst h := by
  apply Vector.ext
  intro j hj
  rw [Vector.getElem_copySlice, Vector.getElem_copySliceSelf]
  split
  · exact getElem_copySlice_rowMajor data srcMap w _
  · rfl

/-- **`swapSliceSelf` is three copies**: the slice `map'` into a row-major buffer, the slice `map` onto `map'`, the
buffer onto `map`. -/
theorem Copy.Lemmas.copySlice_rowMajor_eq_swapSliceSelf (data : Vector α n) (map map' : Layout shape h(n))
    (w : Vector α shape.numel) (hmap : map.Injective) (hmap' : map'.Injective) (h : Disjoint map.range map'.range) :
    Vector.copySlice (Vector.copySlice data map' w (Layout.rowMajor shape) (injective_rowMajor shape))
        (Layout.rowMajor shape) (Vector.copySliceSelf data map map' hmap' h) map hmap
      = Vector.swapSliceSelf data map map' hmap hmap' h := by
  apply Vector.ext
  intro j hj
  rw [Vector.getElem_copySlice, Vector.getElem_swapSliceSelf]
  split
  · exact getElem_copySlice_rowMajor data map' w _
  · rw [Vector.getElem_copySliceSelf]

end VectorLemmas

/-! ## The copies through a row-major buffer, for any `copySlice` -/

section Via

variable {X Ks : Type} [ArrayType Ks X] [HasDefaultFlatRepr X Ks]

/-- A `copySlice` with its law: what `copySliceSelfVia` and `swapSliceSelfVia` are built from. -/
structure CopySliceFn (X Ks : Type) [ArrayType Ks X] [HasDefaultFlatRepr X Ks] where
  /-- `dst[dstMap t] := src[srcMap t]`. -/
  run {m n : Nat} {r : Rank} {shape : Shape r} (src : Tensor X (Fin n)) (srcMap : Layout shape h(n))
    (dst : Tensor X (Fin m)) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) : Tensor X (Fin m)
  /-- It is `Vector.copySlice`. -/
  toVector_run {m n : Nat} {r : Rank} {shape : Shape r} (src : Tensor X (Fin n)) (srcMap : Layout shape h(n))
    (dst : Tensor X (Fin m)) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) :
    (run src srcMap dst dstMap hdst).toVector = Vector.copySlice src.toVector srcMap dst.toVector dstMap hdst

/-- **`data[dstMap t] := data[srcMap t]` by two copies**: the source slice into a fresh row-major buffer (of the
entries `z`), then the buffer into the destination slice. -/
@[inline] def copySliceSelfVia (cs : CopySliceFn X Ks) (z : X) {n : Nat} {r : Rank} {shape : Shape r}
    (data : Tensor X (Fin n)) (srcMap dstMap : Layout shape h(n)) (hdst : dstMap.Injective) : Tensor X (Fin n) :=
  cs.run (cs.run data srcMap (Tensor.replicate z : Tensor X (Fin shape.numel)) (Layout.rowMajor shape)
    (Copy.Lemmas.injective_rowMajor shape)) (Layout.rowMajor shape) data dstMap hdst

/-- `copySliceSelfVia` is `Vector.copySliceSelf`. -/
theorem Copy.Lemmas.toVector_copySliceSelfVia (cs : CopySliceFn X Ks) (z : X) {n : Nat} {r : Rank}
    {shape : Shape r} (data : Tensor X (Fin n)) (srcMap dstMap : Layout shape h(n)) (hdst : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) :
    (copySliceSelfVia cs z data srcMap dstMap hdst).toVector
      = Vector.copySliceSelf data.toVector srcMap dstMap hdst h := by
  rw [copySliceSelfVia, cs.toVector_run, cs.toVector_run]
  exact copySlice_rowMajor_eq_copySliceSelf _ _ _ _ _ h

/-- A `copySliceSelf` with its law: what `swapSliceSelfVia` is built from, with a `copySlice`. -/
structure CopySliceSelfFn (X Ks : Type) [ArrayType Ks X] [HasDefaultFlatRepr X Ks] where
  /-- `data[dstMap t] := data[srcMap t]` for two disjoint slices. -/
  run {n : Nat} {r : Rank} {shape : Shape r} (data : Tensor X (Fin n)) (srcMap dstMap : Layout shape h(n))
    (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) : Tensor X (Fin n)
  /-- It is `Vector.copySliceSelf`. -/
  toVector_run {n : Nat} {r : Rank} {shape : Shape r} (data : Tensor X (Fin n)) (srcMap dstMap : Layout shape h(n))
    (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    (run data srcMap dstMap hdst h).toVector = Vector.copySliceSelf data.toVector srcMap dstMap hdst h

/-- `copySliceSelfVia cs z` with its law. -/
def CopySliceFn.self (cs : CopySliceFn X Ks) (z : X) : CopySliceSelfFn X Ks where
  run data srcMap dstMap hdst _ := copySliceSelfVia cs z data srcMap dstMap hdst
  toVector_run data srcMap dstMap hdst h := Copy.Lemmas.toVector_copySliceSelfVia cs z data srcMap dstMap hdst h

/-- **The two slices `map`, `map'` of `data` exchanged**: `map'` into a fresh row-major buffer (of the entries
`z`), `map` onto `map'` (`cself`), the buffer onto `map`. -/
@[inline] def swapSliceSelfVia (cs : CopySliceFn X Ks) (cself : CopySliceSelfFn X Ks) (z : X) {n : Nat} {r : Rank}
    {shape : Shape r} (data : Tensor X (Fin n)) (map map' : Layout shape h(n)) (hmap : map.Injective)
    (hmap' : map'.Injective) (h : Disjoint map.range map'.range) : Tensor X (Fin n) :=
  let t := cs.run data map' (Tensor.replicate z : Tensor X (Fin shape.numel)) (Layout.rowMajor shape)
    (Copy.Lemmas.injective_rowMajor shape)
  cs.run t (Layout.rowMajor shape) (cself.run data map map' hmap' h) map hmap

/-- `swapSliceSelfVia` is `Vector.swapSliceSelf`. -/
theorem Copy.Lemmas.toVector_swapSliceSelfVia (cs : CopySliceFn X Ks) (cself : CopySliceSelfFn X Ks) (z : X)
    {n : Nat} {r : Rank} {shape : Shape r} (data : Tensor X (Fin n)) (map map' : Layout shape h(n))
    (hmap : map.Injective) (hmap' : map'.Injective) (h : Disjoint map.range map'.range) :
    (swapSliceSelfVia cs cself z data map map' hmap hmap' h).toVector
      = Vector.swapSliceSelf data.toVector map map' hmap hmap' h := by
  rw [swapSliceSelfVia, cs.toVector_run, cs.toVector_run, cself.toVector_run]
  exact copySlice_rowMajor_eq_swapSliceSelf _ _ _ _ _ _ h

end Via

/-! ## The gather of blocks through a lookup map -/

/-- **The gather of blocks through a lookup map** (`TensorType.copyGather`), for elements of the type `τ` (`real`, or
`real[2]` for the pairs of complex scalars): the work item `e` is the element of the source at
`table[e / width] * width + e % width`. Parameter: `width`. Buffers: the source, the table (integers). -/
@[reducible] def lookupK (τ : Ty) : ElemKernel τ where
  sig := { params := [.int], bufs := [τ, .int] }
  body := .ret (.load .here (.ibin .add (.ibin .mul (.load (.there .here) (.ibin .div .gid (.param .here)))
    (.param .here)) (.ibin .mod .gid (.param .here))))

/-- The kernel of `lookupK τ` as one object. -/
def lookupK.built (τ : Ty) : Kernel := (lookupK τ).toKernel

section Lookup

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- The integer division and remainder of the kernel on natural numbers. -/
theorem Copy.Lemmas.tdiv_tmod_natCast (e w : Nat) :
    ((e : Int).tdiv (w : Int) = ((e / w : Nat) : Int)) ∧ ((e : Int).tmod (w : Int) = ((e % w : Nat) : Int)) :=
  ⟨by rw [Int.tdiv_eq_ediv_of_nonneg (by omega)]; rfl, by rw [Int.tmod_eq_emod_of_nonneg (by omega)]; rfl⟩

/-- The table of a lookup map, read as an input buffer at the block `b`: the entry `map.get b`. -/
theorem Copy.Lemmas.read_ofLookupMap {m n : Nat} (map : LookupMap m n) (b : Fin m) :
    (AnyBuf.ofLookupMap (R := R) map).view.read ((b.val : Nat) : Int) = ((IndexType.toFin (map.get b)).val : Int) := by
  have hi : (b : Nat) < (AnyBuf.ofLookupMap (R := R) map).view.size := by
    show (b : Nat) < (lookupStore map).size
    rw [Lemmas.size_lookupStore]; exact b.isLt
  rw [BufView.Lemmas.read_natCast _ _ hi]
  show (lookupStore map).get b = _
  rw [Lemmas.get_lookupStore]
  simp only [b.isLt, ↓reduceDIte]
  rfl

/-- **The work item `e` of `lookupK τ`**: the element of the source at `table[e / width] * width + e % width`. -/
theorem Copy.Lemmas.evalAt_lookupK (τ : Ty) {m n width : Nat} (src : BufView R τ) (map : LookupMap m n)
    (e : Nat) (he : e < m * width) (odims : List Nat) :
    (lookupK τ).evalAt (R := R) ((width : Int), ()) (src, ((AnyBuf.ofLookupMap (R := R) map).view, ())) e odims
      = src.read ((((IndexType.toFin (map.get ⟨e / width, Nat.div_lt_of_lt_mul (Nat.mul_comm m width ▸ he)⟩)).val
          * width + e % width : Nat) : Int)) := by
  have hdm := tdiv_tmod_natCast e width
  unfold ElemKernel.evalAt
  simp only [Body.eval, Expr.eval, IBin.eval, Env.get, Bufs.get]
  rw [hdm.1, hdm.2, read_ofLookupMap map ⟨e / width, Nat.div_lt_of_lt_mul (Nat.mul_comm m width ▸ he)⟩]
  push_cast
  rfl

end Lookup

/-! ## `copySelfN`: a copy between two slices of one buffer -/

/-- The signature of `copySelfN r`: the two layouts; the one buffer `d`. -/
@[reducible] def copySelfN.sig (r : Nat) : Sig :=
  { params := List.replicate (2 * r + 2) .int, bufs := [.real] }

/-- **`d[dst] := d[src]` through two layouts of `r` axes of the one buffer `d`**, in place. Parameters: the offset
and the `r` strides of the source, then the offset and the `r` strides of the destination. Buffer: `d`. The
launch may store into the buffer it reads when no source position is a destination position
(`Copy.Lemmas.copySelfN_inPlace`): `NumLean`'s `axpySelfN` without the arithmetic. -/
def copySelfN (r : Nat) : StoreKernel where
  sig := copySelfN.sig r
  count := .ret (.litInt 1)
  dest := .ret (Expr.layoutPos r (2 * r + 2) (r + 1) (by omega) Update.lift0)
  val := .ret (Expr.load .here (Expr.layoutPos r (2 * r + 2) 0 (by omega) Update.lift0))

/-- The kernel of `copySelfN r` as one object. -/
def copySelfN.built (r : Nat) : Kernel := (copySelfN r).toKernel

section CopySelf

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- A work item of `copySelfN` has one slot. -/
theorem Copy.Lemmas.copySelfN_countAt (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (i : Nat) :
    (copySelfN r).countAt (R := R) (Env.ints f (2 * r + 2)) (d, ()) n i = 1 := rfl

/-- The destination of a work item of `copySelfN`: its position in the layout of the destination. -/
theorem Copy.Lemmas.copySelfN_destAt (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (i s : Nat) :
    (copySelfN r).destAt (R := R) (Env.ints f (2 * r + 2)) (d, ()) n i s = Update.posN f r (r + 1) n i :=
  Expr.Lemmas.eval_layoutPos _ _ r _ _ _ _ f fun k hk => Env.Lemmas.get_ints _ k hk f

/-- The source position that a work item of `copySelfN` computes: its position in the layout of the source. -/
theorem Copy.Lemmas.copySelfN_srcPos (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (i s : Nat)
    (p : Int) :
    (Expr.layoutPos (Γ := []) r (2 * r + 2) 0 (by omega) Update.lift0).eval
        (sctx (S := copySelfN.sig r) (Env.ints f (2 * r + 2)) (d, ()) n i s p) ()
      = Update.posN f r 0 n i :=
  Expr.Lemmas.eval_layoutPos (Γ := []) (sctx (S := copySelfN.sig r) (Env.ints f (2 * r + 2)) (d, ()) n i s p) () r
    (2 * r + 2) 0 (by omega) Update.lift0 f (fun k hk => Env.Lemmas.get_ints _ k hk f)

/-- **What a work item of `copySelfN` stores**: the entry at its source position. -/
theorem Copy.Lemmas.copySelfN_valAt (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (i s : Nat) :
    (copySelfN r).valAt (R := R) (Env.ints f (2 * r + 2)) (d, ()) n i s = d.read (Update.posN f r 0 n i) := by
  unfold StoreKernel.valAt
  simp only [copySelfN, Body.eval]
  exact congrArg d.read (copySelfN_srcPos r f d n i s _)

/-- **`copySelfN` is independent** when different work items have different positions in the layout of the
destination. -/
theorem Copy.Lemmas.copySelfN_independent (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (m : Nat)
    (hinj : ∀ i i' : Nat, i < n.n → i' < n.n →
      Update.posN f r (r + 1) n i = Update.posN f r (r + 1) n i' → i = i') :
    (copySelfN r).Independent (R := R) (Env.ints f (2 * r + 2)) (d, ()) n m := by
  refine StoreKernel.Lemmas.independent_of_inj _ _ _ _ _ fun i s i' s' hi hs hi' hs' _ he => ?_
  rw [copySelfN_countAt] at hs hs'
  rw [copySelfN_destAt, copySelfN_destAt] at he
  exact ⟨hinj i i' hi hi' he, by omega⟩

/-- **`copySelfN` may store into the buffer it reads** when no source position of a work item is a destination
position of a work item: a work item loads only its source, which nobody stores to. -/
theorem Copy.Lemmas.copySelfN_inPlace (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (m : Nat)
    (hdisj : ∀ i i' : Nat, i < n.n → i' < n.n → Update.posN f r 0 n i ≠ Update.posN f r (r + 1) n i') :
    (copySelfN r).InPlace (R := R) (Env.ints f (2 * r + 2)) (d, ()) n m 0 := by
  refine StoreKernel.Lemmas.inPlace_of_dests _ _ _ _ _ _ fun i hi => ?_
  refine ⟨trivial, trivial, fun s _ => ⟨Expr.Lemmas.loads_layoutPos _ _ _ r _ _ _ _, ?_⟩⟩
  refine ⟨Expr.Lemmas.loads_layoutPos _ _ _ r _ _ _ _, ?_⟩
  intro _ _ hmem
  exfalso
  obtain ⟨i', s', hi', _, he⟩ := (StoreKernel.Lemmas.mem_dests _ _ _ _ _).mp hmem
  rw [copySelfN_destAt] at he
  exact hdisj i i' hi hi' ((copySelfN_srcPos r f d n i s _).symm.trans he.symm)

/-! ### `ccopySelfN`: the same on the pairs of the parts of complex scalars -/

/-- **`d[dst] := d[src]` on complex entries through two layouts of `r` axes of the one flat buffer `d` of their
parts**, in place: the store kernel whose slot is the element `real[2]` at the destination, its value the vector
load of the two scalars at the source. Parameters and buffer as `copySelfN`. -/
def ccopySelfN (r : Nat) : StoreKernel (.vec 2) where
  sig := copySelfN.sig r
  count := .ret (.litInt 1)
  dest := .ret (Expr.layoutPos r (2 * r + 2) (r + 1) (by omega) Update.lift0)
  val := .ret (Expr.loadv .here 2 (Expr.layoutPos r (2 * r + 2) 0 (by omega) Update.lift0))

/-- The kernel of `ccopySelfN r` as one object. -/
def ccopySelfN.built (r : Nat) : Kernel := (ccopySelfN r).toKernel

/-- A work item of `ccopySelfN` has one slot. -/
theorem Copy.Lemmas.ccopySelfN_countAt (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (i : Nat) :
    (ccopySelfN r).countAt (R := R) (Env.ints f (2 * r + 2)) (d, ()) n i = 1 := rfl

/-- The destination of a work item of `ccopySelfN`: its position in the layout of the destination. -/
theorem Copy.Lemmas.ccopySelfN_destAt (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (i s : Nat) :
    (ccopySelfN r).destAt (R := R) (Env.ints f (2 * r + 2)) (d, ()) n i s = Update.posN f r (r + 1) n i :=
  Expr.Lemmas.eval_layoutPos _ _ r _ _ _ _ f fun k hk => Env.Lemmas.get_ints _ k hk f

/-- **What a work item of `ccopySelfN` stores**: the pair of the scalars at its source position. -/
theorem Copy.Lemmas.ccopySelfN_valAt (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (i s : Nat) :
    (ccopySelfN r).valAt (R := R) (Env.ints f (2 * r + 2)) (d, ()) n i s
      = Cx.readPair d (Update.posN f r 0 n i) := by
  unfold StoreKernel.valAt
  simp only [ccopySelfN, Body.eval]
  rw [Cx.Internal.eval_loadv2]
  exact congrArg (Cx.readPair d) (copySelfN_srcPos r f d n i s _)

/-- **`ccopySelfN` is independent** when different work items have different positions in the layout of the
destination. -/
theorem Copy.Lemmas.ccopySelfN_independent (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (m : Nat)
    (hinj : ∀ i i' : Nat, i < n.n → i' < n.n →
      Update.posN f r (r + 1) n i = Update.posN f r (r + 1) n i' → i = i') :
    (ccopySelfN r).Independent (R := R) (Env.ints f (2 * r + 2)) (d, ()) n m := by
  refine StoreKernel.Lemmas.independent_of_injW _ _ _ _ m fun i s i' s' hi hs hi' hs' h => ?_
  rw [ccopySelfN_countAt] at hs hs'
  rw [ccopySelfN_destAt, ccopySelfN_destAt] at h
  exact ⟨hinj i i' hi hi' h, by omega⟩

/-- **`ccopySelfN` may store into the buffer it reads** when no source position of a work item is a destination
position of a work item: the two scalars it loads are no scalars of a destination. -/
theorem Copy.Lemmas.ccopySelfN_inPlace (r : Nat) (f : Nat → Int) (d : BufView R .real) (n : Grid) (m : Nat)
    (hdisj : ∀ i i' : Nat, i < n.n → i' < n.n → Update.posN f r 0 n i ≠ Update.posN f r (r + 1) n i') :
    (ccopySelfN r).InPlace (R := R) (Env.ints f (2 * r + 2)) (d, ()) n m 0 := by
  intro i hi
  refine ⟨trivial, trivial, fun s _ => ⟨Expr.Lemmas.loads_layoutPos _ _ _ r _ _ _ _, ?_⟩⟩
  refine ⟨Expr.Lemmas.loads_layoutPos _ _ _ r _ _ _ _, fun k _ c hc _ hmem => ?_⟩
  exfalso
  obtain ⟨i', s', c', hi', hs', hc', he⟩ := (StoreKernel.Lemmas.mem_destsW _ _ _ _ _).mp hmem
  rw [ccopySelfN_destAt] at he
  have hc0 : c = 0 := by omega
  subst hc0
  have hw : (Ty.vec 2).outWidth = 2 := rfl
  rw [hw] at hc' he
  have key : ∀ E : Int, E = Update.posN f r 0 n i →
      (2 : Int) * Update.posN f r (r + 1) n i' + (c' : Int) = ((1 : Nat) : Int) * ((2 : Nat) * E + (k.val : Int))
        + ((0 : Nat) : Int) → False := by
    intro E hE h
    subst hE
    have := (StoreKernel.Lemmas.scalar_dest_inj (w := 2) hc' k.isLt (by simpa using h)).1
    exact hdisj i i' hi hi' this.symm
  exact key _ (copySelfN_srcPos r f d n i s _) he

end CopySelf

/-! ## The operations on real scalars -/

section Real

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **`copySlice` of real scalars**: one launch of `updN .set` in place (`Ops.copySlice`). -/
def copySliceFnR : CopySliceFn R Rs where
  run src srcMap dst dstMap hdst := Ops.copySlice src srcMap dst dstMap hdst
  toVector_run src srcMap dst dstMap hdst := Ops.Lemmas.toVector_copySlice src srcMap dst dstMap hdst

/-- **`copyGather` of real scalars**: one launch of `lookupK .real` into a fresh output. -/
def copyGatherR {m n width : Nat} (src : R^[n * width]) (map : LookupMap m n) : R^[m * width] :=
  (lookupK .real).run ((width : Int), ()) (AnyBuf.ofTensor src, (AnyBuf.ofLookupMap map, ())) (Fin (m * width))
    (K := lookupK.built .real)

/-- **`copyGatherR` is `Vector.copyGather`**, in every model. -/
theorem Copy.Lemmas.toVector_copyGatherR {m n width : Nat} (src : R^[n * width]) (map : LookupMap m n) :
    (copyGatherR src map).toVector = Vector.copyGather src.toVector map := by
  apply Vector.ext
  intro e he
  rw [Tensor.Lemmas.getElem_toVector]
  unfold copyGatherR
  rw [ElemKernel.Lemmas.getElem_run, IndexType.toFin_fromFin]
  refine (Copy.Lemmas.evalAt_lookupK .real _ map e he _).trans ?_
  simp only [Vector.copyGather, Vector.getElem_ofFn]
  rw [Tensor.Lemmas.getElem_toVector]
  exact AnyBuf.Lemmas.read_ofTensor src ⟨_, _⟩

/-- **`data[dstMap t] := data[srcMap t]` for two disjoint layouts of any shape**, in place: what NumLean's
`TensorType.copySliceSelf` takes. One launch of `copySelfN` over the normalised axes of the shape; nothing is
gathered. -/
def copySliceSelfR {n : Nat} {r : Rank} {shape : Shape r} (data : R^[n]) (srcMap dstMap : Layout shape h(n))
    (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) : R^[n] :=
  (copySelfN (Layout.grid2 srcMap dstMap).dims.length).runInPlace (K := copySelfN.built _)
    (Env.ints (Layout.ints2 srcMap dstMap) _) (AnyBuf.ofTensor data, ()) (Layout.grid2 srcMap dstMap) .here
    (Copy.Lemmas.copySelfN_independent _ _ _ _ n (Layout.Lemmas.posN_ints2_y_inj srcMap dstMap hd))
    (Copy.Lemmas.copySelfN_inPlace _ _ _ _ n (Layout.Lemmas.posN_ints2_disj srcMap dstMap h))

/-- **The entry of `copySliceSelfR` at the destination position of the work item `i`**: the entry of `data` at its
source position. -/
theorem Copy.Lemmas.getElem_copySliceSelfR_dest {n : Nat} {r : Rank} {shape : Shape r} (data : R^[n])
    (srcMap dstMap : Layout shape h(n)) (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) (i : Nat)
    (hi : i < shape.numel) (j k : Fin n)
    (hj : (dstMap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar = j.val)
    (hk : (srcMap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar = k.val) :
    (copySliceSelfR data srcMap dstMap hd h)[j] = data[k] := by
  unfold copySliceSelfR
  refine (StoreKernel.Lemmas.getElem_runInPlace (copySelfN (Layout.grid2 srcMap dstMap).dims.length) _
    (AnyBuf.ofTensor data, ()) (Layout.grid2 srcMap dstMap) .here _ _ j).trans ?_
  have hdst := copySelfN_destAt (Layout.grid2 srcMap dstMap).dims.length (Layout.ints2 srcMap dstMap)
    (AnyBuf.ofTensor data).view (Layout.grid2 srcMap dstMap) i 0
  have hv := copySelfN_valAt (Layout.grid2 srcMap dstMap).dims.length (Layout.ints2 srcMap dstMap)
    (AnyBuf.ofTensor data).view (Layout.grid2 srcMap dstMap) i 0
  rw [Layout.Lemmas.posN_ints2_y srcMap dstMap i hi, hj] at hdst
  rw [Layout.Lemmas.posN_ints2_x srcMap dstMap i hi, hk, AnyBuf.Lemmas.read_ofTensor] at hv
  have key := StoreKernel.Lemmas.evalSeq_dest (copySelfN (Layout.grid2 srcMap dstMap).dims.length)
    (Env.ints (Layout.ints2 srcMap dstMap) _) ((AnyBuf.ofTensor data).view, ()) (Layout.grid2 srcMap dstMap) n
    (copySelfN_independent _ _ _ _ n (Layout.Lemmas.posN_ints2_y_inj srcMap dstMap hd)) (initFn data) (i := i)
    (s := 0) hi (by rw [copySelfN_countAt]; omega)
    (by rw [hdst]; exact ⟨Int.natCast_nonneg _, by exact_mod_cast j.isLt⟩)
  rw [hdst, hv] at key
  exact key

/-- **An entry of `copySliceSelfR` outside the destination layout is the entry of `data`.** -/
theorem Copy.Lemmas.getElem_copySliceSelfR_other {n : Nat} {r : Rank} {shape : Shape r} (data : R^[n])
    (srcMap dstMap : Layout shape h(n)) (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range)
    (j : Fin n) (hno : ∀ (i : Nat) (hi : i < shape.numel),
      (dstMap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar ≠ j.val) :
    (copySliceSelfR data srcMap dstMap hd h)[j] = data[j] := by
  unfold copySliceSelfR
  refine (StoreKernel.Lemmas.getElem_runInPlace (copySelfN (Layout.grid2 srcMap dstMap).dims.length) _
    (AnyBuf.ofTensor data, ()) (Layout.grid2 srcMap dstMap) .here _ _ j).trans ?_
  refine (StoreKernel.Lemmas.evalSeq_untouched (copySelfN (Layout.grid2 srcMap dstMap).dims.length)
    (Env.ints (Layout.ints2 srcMap dstMap) _) ((AnyBuf.ofTensor data).view, ()) (Layout.grid2 srcMap dstMap) n
    (initFn data) j.val fun i s hi _ => ?_).trans (KernelLang.Lemmas.initFn_fin data j)
  rw [copySelfN_destAt, Layout.Lemmas.posN_ints2_y srcMap dstMap i hi]
  intro he
  exact hno i hi (by exact_mod_cast he)

/-- **`copySliceSelfR` is `Vector.copySliceSelf`**, in every model. -/
theorem Copy.Lemmas.toVector_copySliceSelfR {n : Nat} {r : Rank} {shape : Shape r} (data : R^[n])
    (srcMap dstMap : Layout shape h(n)) (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    (copySliceSelfR data srcMap dstMap hd h).toVector = Vector.copySliceSelf data.toVector srcMap dstMap hd h := by
  apply Vector.ext
  intro idx hidx
  rw [Tensor.Lemmas.getElem_toVector, IndexType.fromFin_fin, Vector.getElem_copySliceSelf]
  split
  · rename_i hi
    have hspec : (dstMap.eval (dstMap.rangeNatInv idx hi).val).toScalar = idx := Classical.choose_spec hi
    have hft : IndexType.fromFin (I := FinHTuple shape) (IndexType.toFin (dstMap.rangeNatInv idx hi))
        = dstMap.rangeNatInv idx hi := IndexType.fromFin_toFin _
    have hsp' := hspec
    rw [← hft] at hsp'
    have hx : (srcMap.eval (IndexType.fromFin (I := FinHTuple shape)
        (IndexType.toFin (dstMap.rangeNatInv idx hi))).val).toScalar
        = (srcMap.eval (dstMap.rangeNatInv idx hi).val).toScalar := by rw [hft]
    rw [getElem_copySliceSelfR_dest data srcMap dstMap hd h _ (IndexType.toFin (dstMap.rangeNatInv idx hi)).isLt
      ⟨idx, hidx⟩ ⟨(srcMap.eval (dstMap.rangeNatInv idx hi).val).toScalar,
        FinHTupleMap.Lemmas.eval_toScalar_lt srcMap _ (dstMap.rangeNatInv idx hi).isLt⟩ hsp' hx]
    simp only [HTuple.Lemmas.getElem_leaf, Tensor.Lemmas.getElem_toVector]
    rfl
  · rename_i hi
    rw [getElem_copySliceSelfR_other data srcMap dstMap hd h ⟨idx, hidx⟩ fun i hil he => hi ?_,
      Tensor.Lemmas.getElem_toVector]
    · rfl
    · exact ⟨IndexType.fromFin (I := FinHTuple shape) ⟨i, hil⟩, he⟩

/-- `copySliceSelfR` with its law. -/
def copySliceSelfFnR : CopySliceSelfFn R Rs where
  run data srcMap dstMap hd h := copySliceSelfR data srcMap dstMap hd h
  toVector_run data srcMap dstMap hd h := Copy.Lemmas.toVector_copySliceSelfR data srcMap dstMap hd h

/-- **`TensorType` of a real scalar by kernels**: `copySlice` and `copyGather` one launch each, `copySliceSelf` and
`swapSliceSelf` copies through a row-major buffer; every law exact. -/
@[reducible] def tensorTypeOfKernels : TensorType Rs (K := R) where
  copyGather := copyGatherR
  toVector_copyGather := Copy.Lemmas.toVector_copyGatherR
  copySlice := copySliceFnR.run
  toVector_copySlice := copySliceFnR.toVector_run
  copySliceSelf := copySliceSelfFnR.run
  toVector_copySliceSelf := copySliceSelfFnR.toVector_run
  swapSliceSelf := swapSliceSelfVia copySliceFnR copySliceSelfFnR 0
  toVector_swapSliceSelf := Copy.Lemmas.toVector_swapSliceSelfVia copySliceFnR copySliceSelfFnR 0

end Real

/-! ## The operations on complex scalars, on the pairs of their parts -/

section Complex

variable {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks] [PairStorage R K Rs Ks]
  [KernelOps R]

/-- **`copySlice` of complex scalars**: one launch of `cupdN .set` in place on the pairs of the parts
(`Ops.cupd .set`). -/
def copySliceFnC : CopySliceFn K Ks where
  run src srcMap dst dstMap hdst := Ops.cupd .set (RCOps.make 0 0) (Cx.toPairs (R := R) src) srcMap dst dstMap hdst
  toVector_run src srcMap dst dstMap hdst := by
    apply Vector.ext
    intro i hi
    rw [Tensor.Lemmas.getElem_toVector, IndexType.fromFin_fin, Tensor.Lemmas.getElem_fin_eq_getElem_nat,
      Ops.Lemmas.getElem_cupd, Vector.getElem_copySlice]
    split
    · simp only [Cx.Op.usesX, Cx.Op.eval, ↓reduceIte, Cx.Lemmas.getElem_toPairs, Cx.Lemmas.ofPair_toPair]
      simp only [HTuple.Lemmas.getElem_leaf, Tensor.Lemmas.getElem_toVector]
      rfl
    · rw [Tensor.Lemmas.getElem_toVector]
      rfl

/-- **`copyGather` of complex scalars**: one launch of `lookupK (.vec 2)` on the pairs of the parts of the source,
into a fresh output read as complex scalars. -/
def copyGatherC {m n width : Nat} (src : Tensor K (Fin (n * width))) (map : LookupMap m n) :
    Tensor K (Fin (m * width)) :=
  Cx.ofPairs ((lookupK (.vec 2)).runArr ((width : Int), ())
    (AnyBuf.ofTensorArr (Cx.toPairs (R := R) src), (AnyBuf.ofLookupMap map, ())) (Fin (m * width))
    (K := lookupK.built (.vec 2)))

/-- **`copyGatherC` is `Vector.copyGather`**, in every model. -/
theorem Copy.Lemmas.toVector_copyGatherC {m n width : Nat} (src : Tensor K (Fin (n * width)))
    (map : LookupMap m n) : (copyGatherC (R := R) src map).toVector = Vector.copyGather src.toVector map := by
  apply Vector.ext
  intro e he
  rw [Tensor.Lemmas.getElem_toVector]
  unfold copyGatherC
  rw [Cx.Lemmas.getElem_ofPairs, ElemKernel.Lemmas.getElem_runArr, IndexType.toFin_fromFin]
  refine (congrArg Cx.ofPair (Copy.Lemmas.evalAt_lookupK (.vec 2) _ map e he _)).trans ?_
  simp only [Vector.copyGather, Vector.getElem_ofFn]
  have hk : (IndexType.toFin (map.get ⟨e / width, Nat.div_lt_of_lt_mul (Nat.mul_comm m width ▸ he)⟩)).val * width
      + e % width < n * width :=
    Nat.mul_add_lt_mul_of_lt_of_lt_right (map.get _).isLt (Nat.mod_lt _ (Nat.pos_of_ne_zero (by
      rintro rfl; simp at he)))
  rw [BufView.Lemmas.read_natCast _ _ hk, AnyBuf.Lemmas.view_ofTensorArr_get _ ⟨_, hk⟩, Cx.Lemmas.getElem_toPairs,
    Cx.Lemmas.ofPair_toPair, Tensor.Lemmas.getElem_toVector]
  rfl

/-- **`ys[dstMap t] := ys[srcMap t]` on the flat storage of the parts of `m` complex scalars**, two disjoint layouts
of any shape, in place: one launch of `ccopySelfN` over the normalised axes of the shape. -/
def ccopySelfFlat {m : Nat} {r : Rank} {shape : Shape r} (ys : Tensor R (Fin (m * 2)))
    (srcMap dstMap : Layout shape h(m)) (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    Tensor R (Fin (m * 2)) :=
  (ccopySelfN (Layout.grid2 srcMap dstMap).dims.length).runInPlace (K := ccopySelfN.built _)
    (Env.ints (Layout.ints2 srcMap dstMap) _) (AnyBuf.ofTensor ys, ()) (Layout.grid2 srcMap dstMap) .here
    (Copy.Lemmas.ccopySelfN_independent _ _ _ _ (m * 2) (Layout.Lemmas.posN_ints2_y_inj srcMap dstMap hd))
    (Copy.Lemmas.ccopySelfN_inPlace _ _ _ _ (m * 2) (Layout.Lemmas.posN_ints2_disj srcMap dstMap h))

/-- **`data[dstMap t] := data[srcMap t]` on complex scalars, two disjoint layouts**, in place: one launch of
`ccopySelfN` on the flat storage of the parts. -/
def copySliceSelfC {n : Nat} {r : Rank} {shape : Shape r} (data : Tensor K (Fin n))
    (srcMap dstMap : Layout shape h(n)) (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    Tensor K (Fin n) :=
  Cx.ofFlatPairs (ccopySelfFlat (Cx.flatPairs (R := R) data) srcMap dstMap hd h)

/-- **A scalar of `ccopySelfFlat` at the destination position of the work item `i`**: the scalar of the pair at
its source position. -/
theorem Copy.Lemmas.getElem_ccopySelfFlat_dest {m : Nat} {r : Rank} {shape : Shape r} (ys : Tensor R (Fin (m * 2)))
    (srcMap dstMap : Layout shape h(m)) (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) (i : Nat)
    (hi : i < shape.numel) (j k : Fin m)
    (hj : (dstMap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar = j.val)
    (hk : (srcMap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar = k.val) (c : Fin 2) :
    (ccopySelfFlat ys srcMap dstMap hd h)[(⟨2 * j.val + c.val, by have := j.isLt; omega⟩ : Fin (m * 2))]
      = ys[(⟨2 * k.val + c.val, by have := k.isLt; omega⟩ : Fin (m * 2))] := by
  have hdst := ccopySelfN_destAt (Layout.grid2 srcMap dstMap).dims.length (Layout.ints2 srcMap dstMap)
    (AnyBuf.ofTensor ys).view (Layout.grid2 srcMap dstMap) i 0
  have hv := ccopySelfN_valAt (Layout.grid2 srcMap dstMap).dims.length (Layout.ints2 srcMap dstMap)
    (AnyBuf.ofTensor ys).view (Layout.grid2 srcMap dstMap) i 0
  rw [Layout.Lemmas.posN_ints2_y srcMap dstMap i hi, hj] at hdst
  rw [Layout.Lemmas.posN_ints2_x srcMap dstMap i hi, hk, Ops.Internal.readPair_ofTensor] at hv
  unfold ccopySelfFlat
  refine (StoreKernel.Lemmas.getElem_runInPlace (ccopySelfN (Layout.grid2 srcMap dstMap).dims.length) _
    (AnyBuf.ofTensor ys, ()) (Layout.grid2 srcMap dstMap) .here _ _
    ⟨2 * j.val + c.val, show 2 * j.val + c.val < m * 2 by have := j.isLt; have := c.isLt; omega⟩).trans ?_
  have hin : Stores.InB (m * 2) (((Ty.vec 2).outWidth : Int) *
      (ccopySelfN (Layout.grid2 srcMap dstMap).dims.length).destAt (Env.ints (Layout.ints2 srcMap dstMap) _)
        ((AnyBuf.ofTensor ys).view, ()) (Layout.grid2 srcMap dstMap) i 0 + (c.val : Int)) := by
    rw [hdst]
    have := j.isLt
    have := c.isLt
    constructor <;> simp [Ty.outWidth] <;> omega
  have key := StoreKernel.Lemmas.evalSeq_destW (ccopySelfN (Layout.grid2 srcMap dstMap).dims.length)
    (Env.ints (Layout.ints2 srcMap dstMap) _) ((AnyBuf.ofTensor ys).view, ()) (Layout.grid2 srcMap dstMap) (m * 2)
    (ccopySelfN_independent _ _ _ _ (m * 2) (Layout.Lemmas.posN_ints2_y_inj srcMap dstMap hd))
    (initFn ys) (i := i) (s := 0) (c := c.val) hi Nat.one_pos c.isLt hin
  have e : ((((Ty.vec 2).outWidth : Int) *
      (ccopySelfN (Layout.grid2 srcMap dstMap).dims.length).destAt (Env.ints (Layout.ints2 srcMap dstMap) _)
        ((AnyBuf.ofTensor ys).view, ()) (Layout.grid2 srcMap dstMap) i 0 + (c.val : Int)).toNat)
      = 2 * j.val + c.val := by
    rw [hdst]
    simp [Ty.outWidth]
    omega
  rw [e, hv] at key
  refine key.trans ?_
  match c with
  | ⟨0, _⟩ => exact Cx.Lemmas.re_mk _ _
  | ⟨1, _⟩ => exact Cx.Lemmas.im_mk _ _

/-- **A scalar of `ccopySelfFlat` outside the destination layout is the scalar of `ys`.** -/
theorem Copy.Lemmas.getElem_ccopySelfFlat_other {m : Nat} {r : Rank} {shape : Shape r}
    (ys : Tensor R (Fin (m * 2))) (srcMap dstMap : Layout shape h(m)) (hd : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) (j : Fin m)
    (hno : ∀ (i : Nat) (hi : i < shape.numel),
      (dstMap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar ≠ j.val) (c : Fin 2) :
    (ccopySelfFlat ys srcMap dstMap hd h)[(⟨2 * j.val + c.val, by have := j.isLt; omega⟩ : Fin (m * 2))]
      = ys[(⟨2 * j.val + c.val, by have := j.isLt; omega⟩ : Fin (m * 2))] := by
  unfold ccopySelfFlat
  refine (StoreKernel.Lemmas.getElem_runInPlace (ccopySelfN (Layout.grid2 srcMap dstMap).dims.length) _
    (AnyBuf.ofTensor ys, ()) (Layout.grid2 srcMap dstMap) .here _ _
    ⟨2 * j.val + c.val, show 2 * j.val + c.val < m * 2 by have := j.isLt; have := c.isLt; omega⟩).trans ?_
  refine (StoreKernel.Lemmas.evalSeq_untouchedW (ccopySelfN (Layout.grid2 srcMap dstMap).dims.length)
    (Env.ints (Layout.ints2 srcMap dstMap) _) ((AnyBuf.ofTensor ys).view, ())
    (Layout.grid2 srcMap dstMap) (m * 2) (initFn ys) (2 * j.val + c.val) fun g s c' hg _ hc' => ?_).trans
      (KernelLang.Lemmas.initFn_fin ys ⟨2 * j.val + c.val, by have := j.isLt; have := c.isLt; omega⟩)
  have hdst := ccopySelfN_destAt (Layout.grid2 srcMap dstMap).dims.length (Layout.ints2 srcMap dstMap)
    (AnyBuf.ofTensor ys).view (Layout.grid2 srcMap dstMap) g s
  rw [Layout.Lemmas.posN_ints2_y srcMap dstMap g hg] at hdst
  rw [hdst]
  intro he
  have hc : c.val < 2 := c.isLt
  have hc'' : c' < 2 := hc'
  simp [Ty.outWidth] at he
  exact hno g hg (by omega)

/-- **`copySliceSelfC` is `Vector.copySliceSelf`**, in every model. -/
theorem Copy.Lemmas.toVector_copySliceSelfC {n : Nat} {r : Rank} {shape : Shape r} (data : Tensor K (Fin n))
    (srcMap dstMap : Layout shape h(n)) (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    (copySliceSelfC (R := R) data srcMap dstMap hd h).toVector
      = Vector.copySliceSelf data.toVector srcMap dstMap hd h := by
  apply Vector.ext
  intro idx hidx
  rw [Tensor.Lemmas.getElem_toVector, IndexType.fromFin_fin, Vector.getElem_copySliceSelf]
  unfold copySliceSelfC
  rw [Cx.Lemmas.getElem_ofFlatPairs]
  split
  · rename_i hi
    have hspec : (dstMap.eval (dstMap.rangeNatInv idx hi).val).toScalar = idx := Classical.choose_spec hi
    have hft : IndexType.fromFin (I := FinHTuple shape) (IndexType.toFin (dstMap.rangeNatInv idx hi))
        = dstMap.rangeNatInv idx hi := IndexType.fromFin_toFin _
    have hsp' := hspec
    rw [← hft] at hsp'
    have hx : (srcMap.eval (IndexType.fromFin (I := FinHTuple shape)
        (IndexType.toFin (dstMap.rangeNatInv idx hi))).val).toScalar
        = (srcMap.eval (dstMap.rangeNatInv idx hi).val).toScalar := by rw [hft]
    let k : Fin n := ⟨(srcMap.eval (dstMap.rangeNatInv idx hi).val).toScalar,
      FinHTupleMap.Lemmas.eval_toScalar_lt srcMap _ (dstMap.rangeNatInv idx hi).isLt⟩
    have h0 := getElem_ccopySelfFlat_dest (Cx.flatPairs (R := R) data) srcMap dstMap hd h _
      (IndexType.toFin (dstMap.rangeNatInv idx hi)).isLt ⟨idx, hidx⟩ k hsp' hx ⟨0, by decide⟩
    have h1 := getElem_ccopySelfFlat_dest (Cx.flatPairs (R := R) data) srcMap dstMap hd h _
      (IndexType.toFin (dstMap.rangeNatInv idx hi)).isLt ⟨idx, hidx⟩ k hsp' hx ⟨1, by decide⟩
    simp only [Nat.add_zero] at h0
    rw [h0, h1]
    erw [Cx.Lemmas.flatPairs_pair (R := R) data k]
    rw [Cx.Lemmas.ofPair_toPair]
    simp only [HTuple.Lemmas.getElem_leaf, Tensor.Lemmas.getElem_toVector]
    rfl
  · rename_i hi
    have hno : ∀ (i : Nat) (hil : i < shape.numel),
        (dstMap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hil⟩).val).toScalar ≠ idx :=
      fun i hil he => hi ⟨IndexType.fromFin (I := FinHTuple shape) ⟨i, hil⟩, he⟩
    have h0 := getElem_ccopySelfFlat_other (Cx.flatPairs (R := R) data) srcMap dstMap hd h ⟨idx, hidx⟩ hno
      ⟨0, by decide⟩
    have h1 := getElem_ccopySelfFlat_other (Cx.flatPairs (R := R) data) srcMap dstMap hd h ⟨idx, hidx⟩ hno
      ⟨1, by decide⟩
    simp only [Nat.add_zero] at h0
    rw [h0, h1]
    erw [Cx.Lemmas.flatPairs_pair (R := R) data ⟨idx, hidx⟩]
    rw [Cx.Lemmas.ofPair_toPair, Tensor.Lemmas.getElem_toVector]
    rfl

/-- `copySliceSelfC` with its law. -/
def copySliceSelfFnC : CopySliceSelfFn K Ks where
  run data srcMap dstMap hd h := copySliceSelfC (R := R) data srcMap dstMap hd h
  toVector_run data srcMap dstMap hd h := Copy.Lemmas.toVector_copySliceSelfC data srcMap dstMap hd h

/-- **`TensorType` of a complex scalar by kernels on the pairs of its parts**: as `tensorTypeOfKernels`, with
`copySliceFnC` and `copyGatherC`; every law exact. -/
@[reducible] def complexTensorTypeOfKernels : TensorType Ks (K := K) where
  copyGather := copyGatherC (R := R)
  toVector_copyGather := Copy.Lemmas.toVector_copyGatherC (R := R)
  copySlice := (copySliceFnC (R := R)).run
  toVector_copySlice := (copySliceFnC (R := R)).toVector_run
  copySliceSelf := (copySliceSelfFnC (R := R)).run
  toVector_copySliceSelf := (copySliceSelfFnC (R := R)).toVector_run
  swapSliceSelf := swapSliceSelfVia (copySliceFnC (R := R)) (copySliceSelfFnC (R := R)) 0
  toVector_swapSliceSelf :=
    Copy.Lemmas.toVector_swapSliceSelfVia (copySliceFnC (R := R)) (copySliceSelfFnC (R := R)) 0

end Complex

end NumLean.KernelLang

namespace NumLean

/-- **The data movement of `CL Float32` by kernels of NumLean's language** (`KernelLang.tensorTypeOfKernels`). -/
instance (priority := high) instTensorTypeCLFloat32 : TensorType (CLBuffer Float32) (K := CLFloat32) :=
  KernelLang.tensorTypeOfKernels

/-- **The data movement of `CL Float64` by kernels of NumLean's language**. -/
instance (priority := high) instTensorTypeCLFloat64 : TensorType (CLBuffer Float64) (K := CLFloat64) :=
  KernelLang.tensorTypeOfKernels

/-- **The data movement of `CL Complex32` by kernels on the pairs of its parts**
(`KernelLang.complexTensorTypeOfKernels`). -/
instance (priority := high) instTensorTypeCLComplex32 : TensorType (CLBuffer Complex32) (K := CLComplex32) :=
  KernelLang.complexTensorTypeOfKernels (R := CLFloat32)

/-- **The data movement of `CL Complex64` by kernels on the pairs of its parts**. -/
instance (priority := high) instTensorTypeCLComplex64 : TensorType (CLBuffer Complex64) (K := CLComplex64) :=
  KernelLang.complexTensorTypeOfKernels (R := CLFloat64)

end NumLean
