/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean

/-!
# The fixed reduction tree (design rule 5)

`treeReduce` is the order in which the OpenCL reduction kernels currently add (`tensorSum`, `tensorDot` and
the unsplit row dots of `tensorGemv`); the tests compare the kernels against it. It is no longer their
logical body: that is an admissible value (`Data/Ring/Admissible.lean`), so the kernels may change order. It may
reassociate and permute, but its constants are literals (`reduceLog2Lanes`, and the group count
`reduceLog2GroupsFor N`, a function of the length only), never queried from the device. A device with smaller work-groups emulates the lanes by loops in the
same order.

With `L = 2^lgL` lanes per group, `G = 2^lgG` groups and `P = L * G` lanes in all, for `N` terms:

* lane `p = g * L + l` adds the terms `p, p + P, p + 2P, …` below `N` in increasing order, starting
  from `0` (`laneSum`): stage 1 of the kernel, strided and coalesced;
* group `g` adds its `L` lane sums with the halving tree (`halvingTree`): `for s = L/2 … 1:
  buf[i] = buf[i] + buf[i + s]`;
* the result adds the `G` group sums with the same halving tree: stage 2.

A lane with no term contributes `0`: that is part of the specification (it is not neutral for
floating point: `-0 + 0 = +0`), and so is the `0 +` in front of the first term of every non-empty
lane. No laws about floating point arithmetic are stated, only about the shape of the tree.
-/

@[expose] public section

namespace NumLean.OpenCL.Spec

universe u v

section Tree

variable {K : Type u} [Add K] [Zero K]

/-- The number of terms `p, p + P, p + 2P, …` below `N` of lane `p` of `P` lanes. -/
def laneCount (P N p : Nat) : Nat := (N + P - 1 - p) / P

theorem lane_lt {P N p k : Nat} (h : k < laneCount P N p) : p + k * P < N := by
  have hP : 0 < P := by
    refine Nat.pos_of_ne_zero fun hP => ?_
    simp [laneCount, hP] at h
  have h1 : (k + 1) * P ≤ N + P - 1 - p := (Nat.le_div_iff_mul_le hP).1 h
  rw [Nat.succ_mul] at h1
  omega

theorem laneCount_eq_zero_of_le {P N p : Nat} (h : N ≤ p) (hp : p < P) : laneCount P N p = 0 :=
  Nat.div_eq_of_lt (by omega)

/-- Lane `p` of `P` lanes: `((0 + f p) + f (p + P)) + …` over the indices `p + k * P < N`, in
increasing `k`. -/
def laneSum (P N p : Nat) (f : Fin N → K) : K :=
  Nat.fold (laneCount P N p) (fun k hk acc => acc + f ⟨p + k * P, lane_lt hk⟩) 0

/-- The halving tree on `2^k` values: `halvingTree (k + 1) v` adds `v (i + 2^k)` to `v i` for
`i < 2^k` and halves again. It is the kernel loop `for s = L/2 … 1: buf[i] = buf[i] + buf[i + s]`. -/
def halvingTree : (k : Nat) → (Fin (2 ^ k) → K) → K
  | 0, v => v ⟨0, Nat.two_pow_pos 0⟩
  | k + 1, v =>
    halvingTree k fun i =>
      v ⟨i.1, by have := i.2; rw [Nat.pow_succ]; omega⟩ +
        v ⟨i.1 + 2 ^ k, by have := i.2; rw [Nat.pow_succ]; omega⟩

/-- The number of lanes `P = L * G`, with `L = 2^lgL` lanes per group and `G = 2^lgG` groups. -/
def lanes (lgL lgG : Nat) : Nat := 2 ^ lgL * 2 ^ lgG

/-- The sum of group `g`: the halving tree of the sums of its lanes `g * L + l`. -/
def groupSum (lgL lgG N : Nat) (f : Fin N → K) (g : Fin (2 ^ lgG)) : K :=
  halvingTree lgL fun l => laneSum (lanes lgL lgG) N (g.1 * 2 ^ lgL + l.1) f

/-- The reduction tree of the kernels, for `L = 2^lgL` lanes per group and `G = 2^lgG` groups: the
halving tree over the `G` group sums. -/
def treeReduce (lgL lgG N : Nat) (f : Fin N → K) : K :=
  halvingTree lgG (groupSum lgL lgG N f)

/-- `log₂` of the lanes per work-group of the reduction kernels: 256 lanes. -/
def reduceLog2Lanes : Nat := 8

/-- `log₂` of the fewest work-groups of the sum tree: 64 groups. -/
def reduceLog2Groups : Nat := 6

/-- `log₂` of the most work-groups of the sum tree: 1024 (the local buffer of stage 2). -/
def reduceMaxLog2Groups : Nat := 10

/-- The sum tree doubles its groups while a lane would add more than this many terms. -/
def reduceLaneTerms : Nat := 32

/-- `log₂` of the work-groups of the sum tree for `N` terms, a function of the length only (`c/numleanopencl_ring.c`,
`numleanopencl_reduce_groups`): from `reduceLog2Groups`, one more for every doubling `2^lgG · 2^lgL · reduceLaneTerms < N`,
at most `reduceMaxLog2Groups`. More groups keep the device's memory busy (`docs/performance/hand-written.md`, 2026-11-19). -/
def reduceLog2GroupsFor (N : Nat) : Nat :=
  reduceLog2Groups + ((List.range (reduceMaxLog2Groups - reduceLog2Groups)).filter fun k =>
    2 ^ (reduceLog2Groups + k) * 2 ^ reduceLog2Lanes * reduceLaneTerms < N).length

/-- The reduction tree of `tensorSum`, `tensorDot` and the long-row dots of `tensorGemv`: `2^reduceLog2Lanes` lanes per
group, `2^(reduceLog2GroupsFor N)` groups. -/
def treeSum (N : Nat) (f : Fin N → K) : K :=
  treeReduce reduceLog2Lanes (reduceLog2GroupsFor N) N f

end Tree

section Laws

variable {K : Type u} {K' : Type v} [Add K] [Add K']

theorem laneSum_def [Zero K] (P N p : Nat) (f : Fin N → K) :
    laneSum P N p f =
      Nat.fold (laneCount P N p) (fun k hk acc => acc + f ⟨p + k * P, lane_lt hk⟩) 0 := rfl

omit [Add K] in
theorem fold_of_eq_zero {c : Nat} (g : (k : Nat) → k < c → K → K) (h : c = 0) (z : K) :
    Nat.fold c g z = z := by
  subst h; exact Nat.fold_zero ..

theorem laneSum_of_le [Zero K] {P N p : Nat} (f : Fin N → K) (h : N ≤ p) (hp : p < P) :
    laneSum P N p f = 0 :=
  fold_of_eq_zero _ (laneCount_eq_zero_of_le h hp) 0

theorem halvingTree_zero (v : Fin (2 ^ 0) → K) : halvingTree 0 v = v ⟨0, Nat.two_pow_pos 0⟩ := rfl

theorem halvingTree_succ (k : Nat) (v : Fin (2 ^ (k + 1)) → K) :
    halvingTree (k + 1) v =
      halvingTree k fun i =>
        v ⟨i.1, by have := i.2; rw [Nat.pow_succ]; omega⟩ +
          v ⟨i.1 + 2 ^ k, by have := i.2; rw [Nat.pow_succ]; omega⟩ := rfl

theorem treeReduce_def [Zero K] (lgL lgG N : Nat) (f : Fin N → K) :
    treeReduce lgL lgG N f = halvingTree lgG (groupSum lgL lgG N f) := rfl

theorem groupSum_def [Zero K] (lgL lgG N : Nat) (f : Fin N → K) (g : Fin (2 ^ lgG)) :
    groupSum lgL lgG N f g =
      halvingTree lgL fun l => laneSum (lanes lgL lgG) N (g.1 * 2 ^ lgL + l.1) f := rfl

theorem treeSum_def [Zero K] (N : Nat) (f : Fin N → K) :
    treeSum N f = treeReduce reduceLog2Lanes (reduceLog2GroupsFor N) N f := rfl

theorem fold_eq_foldl [Zero K] {N : Nat} (f : Fin N → K) :
    ∀ (m : Nat) (hm : m ≤ N) (g : (k : Nat) → k < m → K → K),
      (∀ k hk acc, g k hk acc = acc + f ⟨k, by omega⟩) →
      Nat.fold m g 0 = Fin.foldl m (fun acc i => acc + f ⟨i.1, by omega⟩) 0
  | 0, _, _, _ => by simp
  | m + 1, hm, g, hg => by
    rw [Nat.fold_succ, Fin.foldl_succ_last, hg]
    have := fold_eq_foldl f m (by omega) (fun k hk => g k (by omega)) (fun k hk acc => hg k _ acc)
    rw [this]
    rfl

theorem fold_eq_foldl' [Zero K] {N : Nat} (f : Fin N → K) {c : Nat} (hc : c = N)
    (g : (k : Nat) → k < c → K → K) (hg : ∀ k hk acc, g k hk acc = acc + f ⟨k, by omega⟩) :
    Nat.fold c g 0 = Fin.foldl N (fun acc i => acc + f i) 0 := by
  subst hc
  exact fold_eq_foldl f c le_rfl g hg

/-- One lane: the sequential left fold. -/
theorem laneSum_one [Zero K] (N : Nat) (f : Fin N → K) :
    laneSum 1 N 0 f = Fin.foldl N (fun acc i => acc + f i) 0 := by
  have hc : laneCount 1 N 0 = N := by simp [laneCount]
  rw [laneSum_def]
  exact fold_eq_foldl' f hc _ fun k hk acc => by simp

/-- One lane and one group: the sequential left fold from `0`. -/
theorem treeReduce_zero_zero [Zero K] (N : Nat) (f : Fin N → K) :
    treeReduce 0 0 N f = Fin.foldl N (fun acc i => acc + f i) 0 := by
  rw [treeReduce_def, halvingTree_zero, groupSum_def, halvingTree_zero]
  have hP : lanes 0 0 = 1 := rfl
  simp only [hP, Nat.zero_mul, Nat.zero_add]
  exact laneSum_one N f

omit [Add K] [Add K'] in
theorem map_fold (φ : K → K') :
    ∀ (c : Nat) (g : (k : Nat) → k < c → K → K) (g' : (k : Nat) → k < c → K' → K') (z : K),
      (∀ k hk acc, φ (g k hk acc) = g' k hk (φ acc)) → φ (Nat.fold c g z) = Nat.fold c g' (φ z)
  | 0, _, _, _, _ => by simp
  | c + 1, g, g', z, h => by
    rw [Nat.fold_succ, Nat.fold_succ, h,
      map_fold φ c (fun k hk => g k (by omega)) (fun k hk => g' k (by omega)) z
        (fun k hk acc => h k _ acc)]

/-- A map that preserves `0` and `+` commutes with a lane sum. -/
theorem map_laneSum [Zero K] [Zero K'] (φ : K → K') (h0 : φ 0 = 0)
    (hadd : ∀ a b, φ (a + b) = φ a + φ b) (P N p : Nat) (f : Fin N → K) :
    φ (laneSum P N p f) = laneSum P N p (φ ∘ f) := by
  rw [laneSum_def, laneSum_def]
  rw [map_fold φ _ _ (fun k hk acc => acc + (φ ∘ f) ⟨p + k * P, lane_lt hk⟩) 0
    (fun k hk acc => hadd _ _)]
  rw [h0]

theorem map_halvingTree (φ : K → K') (hadd : ∀ a b, φ (a + b) = φ a + φ b) :
    ∀ (k : Nat) (v : Fin (2 ^ k) → K), φ (halvingTree k v) = halvingTree k (φ ∘ v)
  | 0, v => rfl
  | k + 1, v => by
    rw [halvingTree_succ, halvingTree_succ, map_halvingTree φ hadd k]
    simp only [Function.comp_def, hadd]

/-- A map that preserves `0` and `+` commutes with the reduction tree. -/
theorem map_treeReduce [Zero K] [Zero K'] (φ : K → K') (h0 : φ 0 = 0)
    (hadd : ∀ a b, φ (a + b) = φ a + φ b) (lgL lgG N : Nat) (f : Fin N → K) :
    φ (treeReduce lgL lgG N f) = treeReduce lgL lgG N (φ ∘ f) := by
  rw [treeReduce_def, treeReduce_def, map_halvingTree φ hadd]
  congr 1
  funext g
  rw [Function.comp_apply, groupSum_def, groupSum_def, map_halvingTree φ hadd]
  congr 1
  funext l
  exact map_laneSum φ h0 hadd _ _ _ f

theorem map_treeSum [Zero K] [Zero K'] (φ : K → K') (h0 : φ 0 = 0)
    (hadd : ∀ a b, φ (a + b) = φ a + φ b) (N : Nat) (f : Fin N → K) :
    φ (treeSum N f) = treeSum N (φ ∘ f) :=
  map_treeReduce φ h0 hadd _ _ N f

end Laws

section Tensor

open Tensor

variable {Ks : Type} {K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks]
  {r : Rank} {shape : Shape r}

/-- The `j`-th entry, in row-major order of `shape` (last axis fastest, the order in which the
kernels split their flat work index), of `xs` read through the layout `xmap`. -/
def entryAt {n : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (j : Fin (HTuple.numel shape)) : K :=
  xs.atLayout xmap (IndexType.fromFin j)

/-- The logical body of `tensorSum` on the device: the reduction tree over the entries selected by
`xmap`, in row-major order of the shape. -/
def tensorSum [Add K] [Zero K] {n : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) : K :=
  treeSum (HTuple.numel shape) (entryAt xs xmap)

/-- The logical body of `tensorDot` on the device (sesquilinear, `star` on the left): the reduction
tree over `star (xs entry) * (ys entry)`, in row-major order of the shape. -/
def tensorDot [Add K] [Zero K] [Mul K] [Star K] {m n : Nat} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) : K :=
  treeSum (HTuple.numel shape) fun j => star (entryAt xs xmap j) * entryAt ys ymap j

section MapTensor

open Tensor

variable {Ks Ks' : Type} {K K' : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks]
  [ArrayType Ks' K'] [HasDefaultFlatRepr K' Ks'] {r : Rank} {shape : Shape r}

/-- A map `φ` that preserves `0` and `+` commutes with `tensorSum`, given that `xs'` has the
entries `φ` of those of `xs` at the selected positions. -/
theorem map_tensorSum [Add K] [Zero K] [Add K'] [Zero K'] (φ : K → K') (h0 : φ 0 = 0)
    (hadd : ∀ a b, φ (a + b) = φ a + φ b) {n n' : Nat} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (xs' : Tensor K' (Fin n')) (xmap' : Layout shape h(n'))
    (hxs : ∀ j, entryAt xs' xmap' j = φ (entryAt xs xmap j)) :
    φ (tensorSum xs xmap) = tensorSum xs' xmap' := by
  unfold tensorSum
  rw [map_treeSum φ h0 hadd]
  congr 1
  funext j
  exact (hxs j).symm

/-- A multiplicative `star`-preserving `φ` that preserves `0` and `+` commutes with `tensorDot`. -/
theorem map_tensorDot [Add K] [Zero K] [Mul K] [Star K] [Add K'] [Zero K'] [Mul K'] [Star K']
    (φ : K → K') (h0 : φ 0 = 0) (hadd : ∀ a b, φ (a + b) = φ a + φ b)
    (hmul : ∀ a b, φ (a * b) = φ a * φ b) (hstar : ∀ a, φ (star a) = star (φ a))
    {m n m' n' : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m))
    (xs' : Tensor K' (Fin n')) (xmap' : Layout shape h(n'))
    (ys' : Tensor K' (Fin m')) (ymap' : Layout shape h(m'))
    (hxs : ∀ j, entryAt xs' xmap' j = φ (entryAt xs xmap j))
    (hys : ∀ j, entryAt ys' ymap' j = φ (entryAt ys ymap j)) :
    φ (tensorDot xs xmap ys ymap) = tensorDot xs' xmap' ys' ymap' := by
  unfold tensorDot
  rw [map_treeSum φ h0 hadd]
  congr 1
  funext j
  simp only [Function.comp_apply, hmul, hstar, hxs, hys]

end MapTensor

end Tensor

/-! ### The element order of `entryAt` is NumLean's `entries (0...shape)`

`entryAt` enumerates the positions of a shape by `IndexType.fromFin` (`(FinHTuple.equivFin shape).symm`,
row-major); NumLean's loops (`Fold.fold (0...shape)`, `Vector.tensorSum_eq_foldl`, …) fold over the list
`NumLean.entries (0...shape)`. The two orders agree (`entries_zeroRange_map_ofEntry`), so a left fold over
`Fin shape.numel` through `fromFin` is the left fold over the entries (`foldl_entries_zeroRange`). -/

section EntriesOrder

/-- A left fold over `Fin n` is the left fold over `List.ofFn`. -/
theorem fin_foldl_eq_foldl_ofFn {α β : Type*} :
    ∀ (n : Nat) (f : Fin n → α) (g : β → α → β) (z : β),
      Fin.foldl n (fun acc j => g acc (f j)) z = (List.ofFn f).foldl g z
  | 0, _, _, _ => by simp
  | n + 1, f, g, z => by
    rw [Fin.foldl_succ, List.ofFn_succ, List.foldl_cons]
    exact fin_foldl_eq_foldl_ofFn n (fun j => f j.succ) g (g z (f 0))

/-- The entries of `0...ns` are the row-major enumeration `(equivFin ns).symm 0, (equivFin ns).symm 1, …`
(values). -/
theorem entries_zeroRange_map_val {p : HTuple.Profile} (ns : HTuple Nat p) :
    (NumLean.entries ((0 : HTuple Nat p)...ns)).map Subtype.val =
      List.ofFn (fun j : Fin ns.numel => ((FinHTuple.equivFin ns).symm j).val) := by
  induction ns with
  | unit => rfl
  | leaf n =>
    show ((HTuple.Range.entries (⟨.leaf 0, .leaf n⟩ : Std.Rco (HTuple Nat .leaf))).map Subtype.val) = _
    rw [HTuple.Range.entries.eq_2, List.map_map]
    change ((rcoNativeEntries (0...n : Std.Rco Nat)).map (HTuple.leaf ∘ Subtype.val)) = _
    rw [← List.map_map, rcoNativeEntries_nat_map_val]
    apply List.ext_getElem
    · simp [HTuple.numel]
    · intro k h1 h2
      simp [FinHTuple.equivFin, FinHTuple.leafEquiv]
      rfl
  | @prod p q ns ms hns hms =>
    show ((HTuple.Range.entries (⟨.prod 0 0, .prod ns ms⟩ :
      Std.Rco (HTuple Nat (.prod p q)))).map Subtype.val) = _
    rw [HTuple.Range.entries.eq_3, List.map_flatMap]
    simp only [List.map_map, Function.comp_def]
    have h1 : ∀ a : HTuple Nat p, ((HTuple.Range.entries ((0 : HTuple Nat q)...ms)).map
        fun b => HTuple.prod a b.1) =
        (List.ofFn fun j : Fin ms.numel => ((FinHTuple.equivFin ms).symm j).val).map (HTuple.prod a) := by
      intro a
      rw [← hms, List.map_map]
      rfl
    simp only [h1]
    trans ((NumLean.entries ((0 : HTuple Nat p)...ns)).map Subtype.val).flatMap
      (fun v => (List.ofFn fun j : Fin ms.numel => ((FinHTuple.equivFin ms).symm j).val).map
        (HTuple.prod v))
    · rw [List.flatMap_map]; rfl
    rw [hns]
    show _ = List.ofFn (fun j : Fin (ns.numel * ms.numel) => _)
    rw [List.ofFn_mul, List.flatMap_def, List.map_ofFn]
    congr 1
    apply congrArg List.ofFn
    funext i
    rw [Function.comp_apply, List.map_ofFn]
    apply congrArg List.ofFn
    funext j
    have hq : ∀ h, (finProdFinEquiv.symm ⟨i.1 * ms.numel + j.1, h⟩ : Fin ns.numel × Fin ms.numel) =
        (i, j) := by
      intro h
      rw [Equiv.symm_apply_eq]
      ext
      simp only [finProdFinEquiv_apply_val]
      rw [Nat.add_comm, Nat.mul_comm]
    show _ = ((FinHTuple.prodEquiv ns ms).symm ((Equiv.prodCongr (FinHTuple.equivFin ns)
      (FinHTuple.equivFin ms)).symm (finProdFinEquiv.symm ⟨_, _⟩))).val
    rw [hq]
    rfl

/-- The entries of `0...ns`, as bounded tuples, are the row-major enumeration `fromFin 0, fromFin 1, …`. -/
theorem entries_zeroRange_map_ofEntry {p : HTuple.Profile} (ns : HTuple Nat p) :
    (NumLean.entries ((0 : HTuple Nat p)...ns)).map FinHTuple.ofEntry =
      List.ofFn (fun j : Fin ns.numel => (FinHTuple.equivFin ns).symm j) := by
  apply List.map_injective_iff.2 (fun (a b : FinHTuple ns) (h : a.val = b.val) => FinHTuple.Lemmas.ext h)
  rw [List.map_map, List.map_ofFn]
  exact entries_zeroRange_map_val ns

/-- A left fold over the positions of `ns` in row-major order (`fromFin`, the order of `entryAt`) is the
left fold over NumLean's `entries (0...ns)`. -/
theorem foldl_entries_zeroRange {β : Type*} {p : HTuple.Profile} (ns : HTuple Nat p)
    (g : β → FinHTuple ns → β) (z : β) :
    Fin.foldl ns.numel (fun acc j => g acc (IndexType.fromFin j)) z =
      (NumLean.entries ((0 : HTuple Nat p)...ns)).foldl (fun acc a => g acc (FinHTuple.ofEntry a)) z := by
  rw [← List.foldl_map (f := FinHTuple.ofEntry), entries_zeroRange_map_ofEntry]
  exact fin_foldl_eq_foldl_ofFn _ _ g z

end EntriesOrder

end NumLean.OpenCL.Spec
