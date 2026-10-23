module

public import NumLeanOpenCL.Spec.Reduce

/-!
# The reduction tree is a reordered, reassociated sum

Over a commutative monoid the tree of `NumLeanOpenCL/Spec/Reduce.lean` is the sum `∑ i, f i`
(`treeReduce_eq_sum`): it only permutes and reassociates the terms, and adds `0`s (plan rule 5).
The proof splits it into its three parts: a lane is the sum over the indices `i < N` with
`i % P = p` (`laneSum_eq_sum`), the halving tree is the sum of its values (`halvingTree_eq_sum`),
and the lanes `p = g * 2^lgL + l` run over `Fin (2^lgL * 2^lgG)` and partition `Fin N` by `i % P`.

At the tensor level, `Spec.tensorSum` and `Spec.tensorDot` are the sums over all positions of the
shape (`tensorSum_eq_sum`, `tensorDot_eq_sum`), hence NumLean's `Vector.tensorSum` and
`Vector.tensorDot` (`tensorSum_eq_vector_tensorSum`, `tensorDot_eq_vector_tensorDot`).
-/

@[expose] public section

namespace NumLean.OpenCL.Spec

open Finset

universe u

section Sum

variable {K : Type u} [AddCommMonoid K]

/-- A `Nat.fold` that adds one term per step, from `0`, is the sum of the terms. -/
theorem fold_add_eq_sum :
    ∀ (c : Nat) (t : (k : Nat) → k < c → K),
      Nat.fold c (fun k hk acc => acc + t k hk) 0 = ∑ k : Fin c, t k.1 k.2
  | 0, _ => by simp
  | c + 1, t => by
    rw [Nat.fold_succ, Fin.sum_univ_castSucc,
      fold_add_eq_sum c (fun k hk => t k (by omega))]
    rfl

/-- The halving tree is the sum of its `2^k` values. -/
theorem halvingTree_eq_sum : ∀ (k : Nat) (v : Fin (2 ^ k) → K), halvingTree k v = ∑ i, v i
  | 0, v => by simp [halvingTree_zero]
  | k + 1, v => by
    have h : 2 ^ k + 2 ^ k = 2 ^ (k + 1) := by rw [Nat.pow_succ]; omega
    rw [halvingTree_succ, halvingTree_eq_sum k, Finset.sum_add_distrib,
      ← Fin.sum_congr' v h, Fin.sum_univ_add]
    congr 1
    refine Finset.sum_congr rfl fun i _ => congrArg v (Fin.ext ?_)
    simp only [Fin.val_cast, Fin.val_natAdd]
    omega

/-- Lane `p < P` is the sum over the indices `i < N` with `i % P = p`. -/
theorem laneSum_eq_sum {P N p : Nat} (hp : p < P) (f : Fin N → K) :
    laneSum P N p f = ∑ i ∈ univ.filter (fun i : Fin N => i.1 % P = p), f i := by
  have hP : 0 < P := by omega
  rw [laneSum_def, fold_add_eq_sum (laneCount P N p) (fun k hk => f ⟨p + k * P, lane_lt hk⟩)]
  refine Finset.sum_bij (fun k _ => ⟨p + k.1 * P, lane_lt k.2⟩) ?_ ?_ ?_ ?_
  · intro k _
    simp only [mem_filter, mem_univ, true_and]
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp]
  · intro k₁ _ k₂ _ h
    have h' : k₁.1 * P = k₂.1 * P := by
      have := congrArg Fin.val h; simp only at this; omega
    exact Fin.ext (Nat.eq_of_mul_eq_mul_right hP h')
  · intro i hi
    simp only [mem_filter, mem_univ, true_and] at hi
    have hdiv : i.1 = p + i.1 / P * P := by
      have := Nat.mod_add_div i.1 P
      rw [hi, Nat.mul_comm] at this; omega
    refine ⟨⟨i.1 / P, ?_⟩, mem_univ _, Fin.ext hdiv.symm⟩
    unfold laneCount
    have := i.2
    rw [Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le hP, Nat.succ_mul]
    omega
  · intro k _
    rfl

/-- The lanes partition the terms: every `i < N` is in lane `i % P`. -/
theorem sum_laneSum_eq_sum {P : Nat} (hP : 0 < P) (N : Nat) (f : Fin N → K) :
    ∑ p : Fin P, laneSum P N p.1 f = ∑ i, f i := by
  simp only [fun p : Fin P => laneSum_eq_sum p.2 f]
  have h := Finset.sum_fiberwise (univ : Finset (Fin N))
    (fun i : Fin N => (⟨i.1 % P, Nat.mod_lt _ hP⟩ : Fin P)) f
  rw [← h]
  refine Finset.sum_congr rfl fun p _ => Finset.sum_congr ?_ fun _ _ => rfl
  ext i
  simp [Fin.ext_iff]

/-- Lane `l` of group `g` is lane `g * L + l`: the pairs `(g, l)` run over the `L * G` lanes. -/
theorem sum_groups_lanes (L G : Nat) (F : Nat → K) :
    ∑ g : Fin G, ∑ l : Fin L, F (g.1 * L + l.1) = ∑ p : Fin (L * G), F p.1 := by
  rw [← Fintype.sum_prod_type']
  refine Fintype.sum_equiv (finProdFinEquiv.trans (finCongr (Nat.mul_comm G L))) _ _ ?_
  intro x
  simp only [Equiv.trans_apply, finCongr_apply, Fin.val_cast, finProdFinEquiv_apply_val]
  rw [Nat.add_comm, Nat.mul_comm]

/-- **The tree only permutes and reassociates.** Over a commutative monoid the reduction tree is the
sum of the terms, for every number of lanes and groups. -/
theorem treeReduce_eq_sum (lgL lgG N : Nat) (f : Fin N → K) :
    treeReduce lgL lgG N f = ∑ i, f i := by
  rw [treeReduce_def, halvingTree_eq_sum]
  simp only [groupSum_def, halvingTree_eq_sum]
  rw [sum_groups_lanes (2 ^ lgL) (2 ^ lgG) (fun p => laneSum (lanes lgL lgG) N p f)]
  exact sum_laneSum_eq_sum (P := lanes lgL lgG) (Nat.mul_pos (Nat.two_pow_pos _) (Nat.two_pow_pos _)) N f

theorem treeSum_eq_sum (N : Nat) (f : Fin N → K) : treeSum N f = ∑ i, f i :=
  treeReduce_eq_sum _ _ N f

end Sum

section Tensor

open Tensor

variable {Ks : Type} {K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [AddCommMonoid K]
  {r : Rank} {shape : Shape r}

/-- A left fold that adds one term per entry, from `0`, is the sum of the terms. -/
theorem foldl_add_eq_sum_map {α : Type*} (g : α → K) :
    ∀ (l : List α) (z : K), l.foldl (fun acc a => acc + g a) z = z + (l.map g).sum
  | [], z => by simp
  | a :: l, z => by
    rw [List.foldl_cons, foldl_add_eq_sum_map g l, List.map_cons, List.sum_cons, add_assoc]

/-- The sum over the positions `j : Fin shape.numel` of the row-major order is the sum over the
index tuples of the shape. -/
theorem sum_fromFin_eq_sum (F : FinHTuple shape → K) :
    ∑ j : Fin (HTuple.numel shape), F (IndexType.fromFin j) = ∑ i : FinHTuple shape, F i :=
  (FinHTuple.equivFin shape).symm.sum_comp F

/-- The sum over the positions of the shape, enumerated by `NumLean.entries (0...shape)`, is the
sum over the index tuples. -/
theorem foldl_entries_eq_sum (F : FinHTuple shape → K) :
    (NumLean.entries ((0 : Shape r)...shape)).foldl
        (fun acc a => acc + F (FinHTuple.ofEntry a)) 0 = ∑ i : FinHTuple shape, F i := by
  rw [foldl_add_eq_sum_map, zero_add, FinHTuple.sum_map_entries_zeroRange]
  exact sum_fromFin_eq_sum F

/-- Over a commutative monoid, `Spec.tensorSum` is the sum over all positions of the shape. -/
theorem tensorSum_eq_sum {n : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) :
    tensorSum xs xmap = ∑ i : FinHTuple shape, xs.atLayout xmap i := by
  rw [tensorSum, treeSum_eq_sum]
  exact sum_fromFin_eq_sum _

/-- Over a commutative monoid, `Spec.tensorDot` is the sum over all positions of the shape of
`star x * y`. -/
theorem tensorDot_eq_sum [Mul K] [Star K] {m n : Nat} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) :
    tensorDot xs xmap ys ymap =
      ∑ i : FinHTuple shape, star (xs.atLayout xmap i) * ys.atLayout ymap i := by
  rw [tensorDot, treeSum_eq_sum]
  exact sum_fromFin_eq_sum (fun i => star (xs.atLayout xmap i) * ys.atLayout ymap i)

/-- Over a commutative monoid the tree of the kernels and NumLean's sequential reference sum agree:
they differ only in the order of the additions. -/
theorem tensorSum_eq_vector_tensorSum {n : Nat} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) :
    tensorSum xs xmap = Vector.tensorSum xs.toVector xmap := by
  rw [tensorSum_eq_sum, Vector.tensorSum_eq_foldl, ← foldl_entries_eq_sum]
  simp only [atLayout_eq_getElem_toVector]
  rfl

/-- `Spec.tensorDot` and NumLean's sequential reference `Vector.tensorDot` agree over a commutative
monoid. -/
theorem tensorDot_eq_vector_tensorDot [Mul K] [Star K] {m n : Nat} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) :
    tensorDot xs xmap ys ymap = Vector.tensorDot xs.toVector xmap ys.toVector ymap := by
  rw [tensorDot_eq_sum, Vector.tensorDot_eq_foldl,
    ← foldl_entries_eq_sum (fun i => star (xs.atLayout xmap i) * ys.atLayout ymap i)]
  simp only [atLayout_eq_getElem_toVector]
  rfl

end Tensor

end NumLean.OpenCL.Spec
