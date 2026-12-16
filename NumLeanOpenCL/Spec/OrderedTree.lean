/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Spec.Reduce

/-!
# The order-preserving fixed tree (a parallel maximum)

No kernel runs this tree since 2026-12-16: the hand-written max kernel that did (`opencl/kmap.cl`) is gone, and
`Tensor.mapMax` is one work item in the order of its law. The module states, and `Spec/MaxFloat32.lean` proves for the
maximum, what a parallel kernel may compute in its place: it is called "the max kernel" below.

`orderedTree op e` is the logical body of that kernel. Unlike `treeReduce`
(`Spec/Reduce.lean`), whose strided lanes and halving tree interleave the terms, it keeps the order
of the terms: every `op` has the lower indices on the left. So for an `op` that is associative with
a two-sided identity `e`, but not commutative (`ROps.max` on `Float32` as a selection: the NaN
payload and the sign of zero depend on the order), it equals the sequential left fold
(`orderedTree_eq_foldl`), and the fold from the first term (`orderedTree_succ_eq_foldl`, the shape
of NumLean's `Tensor.maxEntry`).

Its constants are literals (`maxLog2Lanes`, `maxLog2Groups`), never queried from the device. With
`L = 2^lgL` lanes per group, `G = 2^lgG` groups and `P = L * G` lanes in all, for `N` terms:

* lane `q < P` folds the contiguous chunk `[q * C, min ((q + 1) * C, N))`, `C = ⌈N / P⌉`, left to
  right from `e` (`chunkFold`); an empty chunk gives `e`: stage 1 of the kernel;
* group `g` combines its lanes `g * L + l` with the adjacent-pair tree (`pairTree`): `for s = 1, 2,
  …, L/2: buf[2 s v] = op (buf[2 s v], buf[2 s v + s])`;
* the result combines the `G` group values with the same adjacent-pair tree: stage 2.

No law about floating point is stated: the theorems take associativity and the identity laws of
`op` as hypotheses.
-/

@[expose] public section

namespace NumLean.OpenCL.Spec

universe u v

section Tree

variable {K : Type u} (op : K → K → K) (e : K)

/-- The chunk size `C = ⌈N / P⌉` of `P` lanes for `N` terms. -/
def chunkSize (P N : Nat) : Nat := (N + P - 1) / P

/-- The number of terms `min C (N - q * C)` of the chunk `[q * C, min ((q + 1) * C, N))`. -/
def chunkCount (C N q : Nat) : Nat := min C (N - q * C)

theorem chunk_lt {C N q k : Nat} (h : k < chunkCount C N q) : q * C + k < N := by
  unfold chunkCount at h; omega

/-- Lane `q` with chunks of size `C`: `op (… (op (op e (f (q C))) (f (q C + 1))) …)` over the indices
`q * C + k < min ((q + 1) * C, N)`, in increasing `k`. An empty chunk gives `e`. -/
def chunkFold (C N : Nat) (f : Fin N → K) (q : Nat) : K :=
  Fin.foldl (chunkCount C N q) (fun acc k => op acc (f ⟨q * C + k.1, chunk_lt k.2⟩)) e

/-- The adjacent-pair tree on `2^k` values: `pairTree op (k + 1) v` combines `v (2 i)` with
`v (2 i + 1)` for `i < 2^k` and pairs again. The left operand covers the lower indices. It is the
kernel loop `for s = 1, 2, …: buf[2 s v] = op (buf[2 s v], buf[2 s v + s])`. -/
def pairTree : (k : Nat) → (Fin (2 ^ k) → K) → K
  | 0, v => v ⟨0, Nat.two_pow_pos 0⟩
  | k + 1, v =>
    pairTree k fun i =>
      op (v ⟨2 * i.1, by have := i.2; rw [Nat.pow_succ]; omega⟩)
        (v ⟨2 * i.1 + 1, by have := i.2; rw [Nat.pow_succ]; omega⟩)

/-- The value of group `g`: the adjacent-pair tree of its lanes `g * L + l`, with chunks of
`⌈N / P⌉` terms. -/
def orderedGroup (lgL lgG N : Nat) (f : Fin N → K) (g : Fin (2 ^ lgG)) : K :=
  pairTree op lgL fun l =>
    chunkFold op e (chunkSize (lanes lgL lgG) N) N f (g.1 * 2 ^ lgL + l.1)

/-- The order-preserving tree of the max kernel, for `L = 2^lgL` lanes per group and `G = 2^lgG`
groups: the adjacent-pair tree over the `G` group values. -/
def orderedTree (lgL lgG N : Nat) (f : Fin N → K) : K :=
  pairTree op lgG (orderedGroup op e lgL lgG N f)

/-- `log₂` of the lanes per work-group of the max kernel: 256 lanes, as `reduceLog2Lanes`. -/
def maxLog2Lanes : Nat := 8

/-- `log₂` of the work-groups of the max kernel: 64 groups, as `reduceLog2Groups`. -/
def maxLog2Groups : Nat := 6

/-- The order-preserving tree of the max kernel with its constants. -/
def maxTree (N : Nat) (f : Fin N → K) : K :=
  orderedTree op e maxLog2Lanes maxLog2Groups N f

/-- The tree the max kernel evaluates: stage 1 with `2 ^ lgG` groups, `lgG` chosen by the host
from `N`, then the order-preserving tree of one group of `2 ^ maxLog2Lanes` lanes over
the group values. For an associative `op` with identity `e` it is the sequential fold whatever `lgG` is
(`maxTreeAt_eq_foldl`), so it equals `maxTree`. -/
def maxTreeAt (lgG N : Nat) (f : Fin N → K) : K :=
  orderedTree op e maxLog2Lanes 0 (2 ^ lgG) (orderedGroup op e maxLog2Lanes lgG N f)

end Tree

section Laws

variable {K : Type u} {K' : Type v} (op : K → K → K) (e : K)

theorem chunkFold_def (C N : Nat) (f : Fin N → K) (q : Nat) :
    chunkFold op e C N f q =
      Fin.foldl (chunkCount C N q) (fun acc k => op acc (f ⟨q * C + k.1, chunk_lt k.2⟩)) e := rfl

theorem pairTree_zero (v : Fin (2 ^ 0) → K) : pairTree op 0 v = v ⟨0, Nat.two_pow_pos 0⟩ := rfl

theorem pairTree_succ (k : Nat) (v : Fin (2 ^ (k + 1)) → K) :
    pairTree op (k + 1) v =
      pairTree op k fun i =>
        op (v ⟨2 * i.1, by have := i.2; rw [Nat.pow_succ]; omega⟩)
          (v ⟨2 * i.1 + 1, by have := i.2; rw [Nat.pow_succ]; omega⟩) := rfl

theorem orderedGroup_def (lgL lgG N : Nat) (f : Fin N → K) (g : Fin (2 ^ lgG)) :
    orderedGroup op e lgL lgG N f g =
      pairTree op lgL fun l =>
        chunkFold op e (chunkSize (lanes lgL lgG) N) N f (g.1 * 2 ^ lgL + l.1) := rfl

theorem orderedTree_def (lgL lgG N : Nat) (f : Fin N → K) :
    orderedTree op e lgL lgG N f = pairTree op lgG (orderedGroup op e lgL lgG N f) := rfl

theorem maxTree_def (N : Nat) (f : Fin N → K) :
    maxTree op e N f = orderedTree op e maxLog2Lanes maxLog2Groups N f := rfl

/-- `P` chunks of `⌈N / P⌉` terms cover the `N` terms. -/
theorem le_mul_chunkSize {P : Nat} (hP : 0 < P) (N : Nat) : N ≤ P * chunkSize P N := by
  unfold chunkSize
  have h1 := Nat.div_add_mod (N + P - 1) P
  have h2 := Nat.mod_lt (N + P - 1) hP
  omega

/-! ### Maps -/

variable {op} {e} {op' : K' → K' → K'} {e' : K'}

theorem map_chunkFold (φ : K → K') (he : φ e = e') (hop : ∀ a b, φ (op a b) = op' (φ a) (φ b))
    (C N : Nat) (f : Fin N → K) (q : Nat) :
    φ (chunkFold op e C N f q) = chunkFold op' e' C N (φ ∘ f) q := by
  rw [chunkFold_def, chunkFold_def, Fin.foldl_eq_finRange_foldl, Fin.foldl_eq_finRange_foldl, ← he]
  exact (List.foldl_hom φ fun _ _ => (hop _ _).symm).symm

theorem map_pairTree (φ : K → K') (hop : ∀ a b, φ (op a b) = op' (φ a) (φ b)) :
    ∀ (k : Nat) (v : Fin (2 ^ k) → K), φ (pairTree op k v) = pairTree op' k (φ ∘ v)
  | 0, v => rfl
  | k + 1, v => by
    rw [pairTree_succ, pairTree_succ, map_pairTree φ hop k]
    simp only [Function.comp_def, hop]

/-- A map that preserves `e` and `op` commutes with the order-preserving tree. -/
theorem map_orderedTree (φ : K → K') (he : φ e = e') (hop : ∀ a b, φ (op a b) = op' (φ a) (φ b))
    (lgL lgG N : Nat) (f : Fin N → K) :
    φ (orderedTree op e lgL lgG N f) = orderedTree op' e' lgL lgG N (φ ∘ f) := by
  rw [orderedTree_def, orderedTree_def, map_pairTree φ hop]
  congr 1
  funext g
  rw [Function.comp_apply, orderedGroup_def, orderedGroup_def, map_pairTree φ hop]
  congr 1
  funext l
  exact map_chunkFold φ he hop _ _ f _

theorem map_maxTree (φ : K → K') (he : φ e = e') (hop : ∀ a b, φ (op a b) = op' (φ a) (φ b))
    (N : Nat) (f : Fin N → K) : φ (maxTree op e N f) = maxTree op' e' N (φ ∘ f) :=
  map_orderedTree φ he hop _ _ N f

end Laws

/-! ### The tree is the sequential fold

For `op` associative with a two-sided identity `e`, the left fold `l.foldl op e` of a list is a
monoid product: it splits over `++` and `flatten`, and ignores the padding by `e`. The tree is
then the fold over the lanes' chunks in order, which is the fold over `0, 1, …, N - 1`. -/

section Fold

variable {K : Type u} {op : K → K → K} {e : K}

/-- `f` on `0, 1, …, N - 1`, then `e`: the value of an empty lane slot. -/
def padded (e : K) {N : Nat} (f : Fin N → K) (i : Nat) : K := if h : i < N then f ⟨i, h⟩ else e

theorem foldl_eq_op (hassoc : ∀ a b c, op (op a b) c = op a (op b c)) (hleft : ∀ a, op e a = a)
    (hright : ∀ a, op a e = a) : ∀ (l : List K) (a : K), l.foldl op a = op a (l.foldl op e)
  | [], a => by simp [hright]
  | x :: l, a => by
    rw [List.foldl_cons, List.foldl_cons, foldl_eq_op hassoc hleft hright l (op a x),
      foldl_eq_op hassoc hleft hright l (op e x), hleft, hassoc]

theorem foldl_append_eq (hassoc : ∀ a b c, op (op a b) c = op a (op b c)) (hleft : ∀ a, op e a = a)
    (hright : ∀ a, op a e = a) (l₁ l₂ : List K) :
    (l₁ ++ l₂).foldl op e = op (l₁.foldl op e) (l₂.foldl op e) := by
  rw [List.foldl_append, foldl_eq_op hassoc hleft hright]

theorem foldl_flatten_eq (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) :
    ∀ L : List (List K), L.flatten.foldl op e = (L.map (·.foldl op e)).foldl op e
  | [] => rfl
  | l :: L => by
    rw [List.flatten_cons, foldl_append_eq hassoc hleft hright,
      foldl_flatten_eq hassoc hleft hright L, List.map_cons, List.foldl_cons, hleft,
      foldl_eq_op hassoc hleft hright _ (l.foldl op e)]

theorem foldl_of_forall_eq (hleft : ∀ a, op e a = a) :
    ∀ l : List K, (∀ x ∈ l, x = e) → l.foldl op e = e
  | [], _ => rfl
  | x :: l, h => by
    rw [List.foldl_cons, h x List.mem_cons_self, hleft]
    exact foldl_of_forall_eq hleft l fun y hy => h y (List.mem_cons_of_mem _ hy)

/-- Trailing `e`s do not change the fold. -/
theorem foldl_ofFn_pad (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) (h : Nat → K) {N M : Nat} (hNM : N ≤ M)
    (hpad : ∀ i, N ≤ i → i < M → h i = e) :
    (List.ofFn fun i : Fin M => h i).foldl op e = (List.ofFn fun i : Fin N => h i).foldl op e := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hNM
  rw [List.ofFn_add, foldl_append_eq hassoc hleft hright,
    foldl_of_forall_eq hleft (List.ofFn fun i : Fin r => h (i.natAdd N)), hright]
  · rfl
  · intro x hx
    obtain ⟨i, rfl⟩ := List.mem_ofFn.1 hx
    apply hpad <;> simp [Fin.natAdd]

/-- The fold over `m * n` terms is the fold over `m` blocks of `n`. -/
theorem foldl_ofFn_mul (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) (h : Nat → K) (m n : Nat) :
    (List.ofFn fun i : Fin (m * n) => h i).foldl op e =
      (List.ofFn fun i : Fin m => (List.ofFn fun j : Fin n => h (i * n + j)).foldl op e).foldl op e := by
  rw [List.ofFn_mul, foldl_flatten_eq hassoc hleft hright, List.map_ofFn]
  rfl

/-- The adjacent-pair tree is the fold of its values in order. -/
theorem pairTree_eq_foldl (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) :
    ∀ (k : Nat) (v : Fin (2 ^ k) → K), pairTree op k v = (List.ofFn v).foldl op e
  | 0, v => by simp [pairTree_zero, hleft]
  | k + 1, v => by
    rw [pairTree_succ, pairTree_eq_foldl hassoc hleft hright k, List.ofFn_congr (Nat.pow_succ 2 k) v,
      List.ofFn_mul, foldl_flatten_eq hassoc hleft hright, List.map_ofFn]
    congr 1
    apply congrArg List.ofFn
    funext i
    simp [hleft]
    congr 2 <;> ext <;> simp <;> omega

/-- A lane is the fold of its chunk of `C` terms, padded by `e`. -/
theorem chunkFold_eq_foldl (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) (C N : Nat) (f : Fin N → K) (q : Nat) :
    chunkFold op e C N f q = (List.ofFn fun k : Fin C => padded e f (q * C + k)).foldl op e := by
  rw [chunkFold_def, fin_foldl_eq_foldl_ofFn _ (fun k : Fin _ => f ⟨q * C + k.1, chunk_lt k.2⟩) op e,
    foldl_ofFn_pad hassoc hleft hright (fun k => padded e f (q * C + k)) (N := chunkCount C N q)
      (by unfold chunkCount; omega)]
  · congr 1
    apply congrArg List.ofFn
    funext k
    simp [padded, chunk_lt k.2]
  · intro i hi hiC
    have : N ≤ q * C + i := by unfold chunkCount at hi; omega
    simp [padded]; omega

/-- **The order-preserving tree is the sequential left fold from `e`**, for `op` associative with
a two-sided identity `e`. -/
theorem orderedTree_eq_foldl (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) (lgL lgG N : Nat) (f : Fin N → K) :
    orderedTree op e lgL lgG N f = Fin.foldl N (fun acc i => op acc (f i)) e := by
  have hP : 0 < 2 ^ lgG * 2 ^ lgL := Nat.mul_pos (Nat.two_pow_pos _) (Nat.two_pow_pos _)
  have hNP : N ≤ 2 ^ lgG * 2 ^ lgL * chunkSize (lanes lgL lgG) N := by
    have := le_mul_chunkSize (P := lanes lgL lgG) (by unfold lanes; rw [Nat.mul_comm]; exact hP) N
    unfold lanes at this ⊢
    rwa [Nat.mul_comm (2 ^ lgG)]
  rw [orderedTree_def, pairTree_eq_foldl hassoc hleft hright, fin_foldl_eq_foldl_ofFn N f op e]
  -- the groups' lanes, in order, are the lanes `0, 1, …, P - 1`
  have h1 : (List.ofFn (orderedGroup op e lgL lgG N f)).foldl op e =
      (List.ofFn fun q : Fin (2 ^ lgG * 2 ^ lgL) =>
        chunkFold op e (chunkSize (lanes lgL lgG) N) N f q).foldl op e := by
    rw [foldl_ofFn_mul hassoc hleft hright
      (fun q => chunkFold op e (chunkSize (lanes lgL lgG) N) N f q)]
    congr 1
    apply congrArg List.ofFn
    funext g
    rw [orderedGroup_def, pairTree_eq_foldl hassoc hleft hright]
  -- the lanes' chunks, in order, are the terms `0, 1, …, P C - 1`, padded by `e`
  rw [h1]
  simp only [chunkFold_eq_foldl hassoc hleft hright]
  rw [← foldl_ofFn_mul hassoc hleft hright (padded e f),
    foldl_ofFn_pad hassoc hleft hright (padded e f) hNP]
  · congr 1
    apply congrArg List.ofFn
    funext i
    simp [padded]
  · intro i hi _
    simp [padded]; omega

/-- The tree of `n + 1` terms is the fold from the first term: the shape of NumLean's
`Tensor.maxEntry`. -/
theorem orderedTree_succ_eq_foldl (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) (lgL lgG n : Nat) (f : Fin (n + 1) → K) :
    orderedTree op e lgL lgG (n + 1) f = Fin.foldl n (fun m i => op m (f i.succ)) (f 0) := by
  rw [orderedTree_eq_foldl hassoc hleft hright, Fin.foldl_succ, hleft]

theorem maxTree_eq_foldl (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) (N : Nat) (f : Fin N → K) :
    maxTree op e N f = Fin.foldl N (fun acc i => op acc (f i)) e :=
  orderedTree_eq_foldl hassoc hleft hright _ _ N f

/-- The kernel's two-level tree is the sequential fold, for every number of groups. -/
theorem maxTreeAt_eq_foldl (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) (lgG N : Nat) (f : Fin N → K) :
    maxTreeAt op e lgG N f = Fin.foldl N (fun acc i => op acc (f i)) e := by
  unfold maxTreeAt
  rw [orderedTree_eq_foldl hassoc hleft hright, ← orderedTree_eq_foldl hassoc hleft hright maxLog2Lanes lgG N f,
    orderedTree_def, pairTree_eq_foldl hassoc hleft hright]
  exact fin_foldl_eq_foldl_ofFn _ _ op e

/-- The kernel's tree equals the logical body `maxTree`, for every number of groups. -/
theorem maxTreeAt_eq_maxTree (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hleft : ∀ a, op e a = a) (hright : ∀ a, op a e = a) (lgG N : Nat) (f : Fin N → K) :
    maxTreeAt op e lgG N f = maxTree op e N f := by
  rw [maxTreeAt_eq_foldl hassoc hleft hright, maxTree_eq_foldl hassoc hleft hright]

end Fold

section Tensor

open Tensor

variable {Ks : Type} {K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks]
  {r : Rank} {shape : Shape r}

/-- The logical body of the max kernel on the device: the order-preserving tree of `op` from `e`
over the entries selected by `xmap`, in row-major order of the shape (`entryAt`). -/
def tensorMaxWith (op : K → K → K) (e : K) {n : Nat} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) : K :=
  maxTree op e (HTuple.numel shape) (entryAt xs xmap)

/-- For `op` associative with a two-sided identity `e`, `tensorMaxWith` is the left fold over the
entries in row-major order. -/
theorem tensorMaxWith_eq_foldl {op : K → K → K} {e : K}
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c)) (hleft : ∀ a, op e a = a)
    (hright : ∀ a, op a e = a) {n : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) :
    tensorMaxWith op e xs xmap =
      Fin.foldl (HTuple.numel shape) (fun acc j => op acc (entryAt xs xmap j)) e :=
  maxTree_eq_foldl hassoc hleft hright _ _

section MapTensor

variable {Ks' : Type} {K' : Type} [ArrayType Ks' K'] [HasDefaultFlatRepr K' Ks']

/-- A map `φ` that preserves `e` and `op` commutes with `tensorMaxWith`, given that `xs'` has the
entries `φ` of those of `xs` at the selected positions. -/
theorem map_tensorMaxWith {op : K → K → K} {e : K} {op' : K' → K' → K'} {e' : K'} (φ : K → K')
    (he : φ e = e') (hop : ∀ a b, φ (op a b) = op' (φ a) (φ b)) {n n' : Nat}
    (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) (xs' : Tensor K' (Fin n'))
    (xmap' : Layout shape h(n')) (hxs : ∀ j, entryAt xs' xmap' j = φ (entryAt xs xmap j)) :
    φ (tensorMaxWith op e xs xmap) = tensorMaxWith op' e' xs' xmap' := by
  unfold tensorMaxWith
  rw [map_maxTree φ he hop]
  congr 1
  funext j
  exact (hxs j).symm

end MapTensor

end Tensor

end NumLean.OpenCL.Spec
