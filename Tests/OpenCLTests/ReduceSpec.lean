/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL

/-!
# The reduction-tree specification `NumLean.OpenCL.Spec` (`NumLeanOpenCL/Spec/Reduce.lean`)

Build-time `#guard`s pin the shape of the tree: on a free term algebra (`Tm`, whose `+` is
syntax), the tree of small sizes is compared with the hand-written term, so that the order of the
additions, the `0 +` in front of every lane and the `0` of an empty lane are checked, not only the
value. On `Nat` and `Int` the values are hand-computed. A `Float32` case shows that the order is
part of the specification: the tree and the sequential fold give different bits.

`run` (the test group `ReduceSpec`) times the host evaluation of `OpenCL.Spec.tensorSum (Ks := Buffer
Float32)` for `n = 10^6` and checks it against the exact sum.
-/

open NumLean NumLean.OpenCL.Spec

namespace OpenCLTests.ReduceSpec

/-- Free terms: `+` is syntax. -/
inductive Tm where
  | zero
  | leaf (i : Nat)
  | add (a b : Tm)
  deriving DecidableEq, Repr

instance : Zero Tm := ⟨.zero⟩
instance : Add Tm := ⟨.add⟩

section Shape

/-- `0 + leaf i` -/
local notation "L" => fun (i : Nat) => Tm.add Tm.zero (Tm.leaf i)

-- one lane, one group: the sequential left fold from `0`
#guard treeReduce 0 0 3 (fun i : Fin 3 => Tm.leaf i) ==
  Tm.add (Tm.add (Tm.add .zero (.leaf 0)) (.leaf 1)) (.leaf 2)
-- no terms: `0`
#guard treeReduce 0 0 0 (fun i : Fin 0 => Tm.leaf i) == Tm.zero
-- 4 lanes in one group: `(l0 + l2) + (l1 + l3)`
#guard treeReduce 2 0 4 (fun i : Fin 4 => Tm.leaf i) ==
  Tm.add (Tm.add (L 0) (L 2)) (Tm.add (L 1) (L 3))
-- 2 lanes in each of 2 groups (`P = 4`): lane 0 also takes term 4
#guard treeReduce 1 1 5 (fun i : Fin 5 => Tm.leaf i) ==
  Tm.add (Tm.add (Tm.add (L 0) (.leaf 4)) (L 1)) (Tm.add (L 2) (L 3))
-- an empty lane contributes `0`: lane 1 has no term
#guard treeReduce 1 0 1 (fun i : Fin 1 => Tm.leaf i) == Tm.add (L 0) Tm.zero
-- the groups are summed by the same halving tree: 4 groups of one lane
#guard treeReduce 0 2 4 (fun i : Fin 4 => Tm.leaf i) ==
  Tm.add (Tm.add (L 0) (L 2)) (Tm.add (L 1) (L 3))
-- lanes
#guard laneSum 3 10 1 (fun i : Fin 10 => Tm.leaf i) ==
  Tm.add (Tm.add (L 1) (.leaf 4)) (.leaf 7)
#guard laneSum 3 10 2 (fun i : Fin 10 => Tm.leaf i) ==
  Tm.add (Tm.add (L 2) (.leaf 5)) (.leaf 8)
#guard laneSum 3 10 0 (fun i : Fin 10 => Tm.leaf i) ==
  Tm.add (Tm.add (Tm.add (L 0) (.leaf 3)) (.leaf 6)) (.leaf 9)
#guard halvingTree 3 (fun i : Fin 8 => Tm.leaf i) ==
  Tm.add (Tm.add (Tm.add (.leaf 0) (.leaf 4)) (Tm.add (.leaf 2) (.leaf 6)))
    (Tm.add (Tm.add (.leaf 1) (.leaf 5)) (Tm.add (.leaf 3) (.leaf 7)))

end Shape

-- hand-computed values on `Nat` and `Int`
#guard laneSum 3 10 1 (fun i : Fin 10 => i.1 + 1) == 2 + 5 + 8
#guard laneSum 3 10 0 (fun i : Fin 10 => i.1 + 1) == 1 + 4 + 7 + 10
#guard laneSum 3 10 5 (fun i : Fin 10 => i.1 + 1) == 6 + 9
#guard laneSum 3 10 10 (fun i : Fin 10 => i.1 + 1) == 0
#guard laneCount 3 10 0 == 4 && laneCount 3 10 1 == 3 && laneCount 3 10 2 == 3 && laneCount 3 10 3 == 3
#guard laneCount 3 2 2 == 0 && laneCount 3 0 0 == 0
#guard halvingTree 2 (fun i : Fin 4 => (10 : Int) ^ i.1) == 1111
#guard treeReduce 2 3 100 (fun i : Fin 100 => (i.1 : Nat)) == 4950
#guard treeReduce 1 2 1000 (fun i : Fin 1000 => (i.1 : Int) - 500) == -500
#guard treeSum 1000 (fun i : Fin 1000 => (i.1 : Nat)) == 499500
#guard treeSum 0 (fun i : Fin 0 => (i.1 : Nat)) == 0
#guard (List.range 40).all fun N =>
  (List.range 3).all fun lgL => (List.range 3).all fun lgG =>
    treeReduce lgL lgG N (fun i : Fin N => (i.1 * i.1 : Nat)) == ((List.range N).map (· ^ 2)).sum

-- `treeReduce 0 0` is the sequential fold
#guard (List.range 30).all fun N =>
  treeReduce 0 0 N (fun i : Fin N => Tm.leaf i) ==
    Fin.foldl N (fun acc i => acc + Tm.leaf i) 0
#guard (List.range 30).all fun N =>
  treeReduce 0 0 N (fun i : Fin N => ((i.1 * 37 % 11 : Nat) : Float32)) ==
    Fin.foldl N (fun acc i => acc + ((i.1 * 37 % 11 : Nat) : Float32)) 0

example (N : Nat) (f : Fin N → Tm) :
    treeReduce 0 0 N f = Fin.foldl N (fun acc i => acc + f i) 0 := treeReduce_zero_zero N f

-- `Float32`: the order is part of the specification
/-- `2^24, 1, 1, 1`: adding the ones one at a time loses them (`2^24 + 1 = 2^24`). -/
def ones : Fin 4 → Float32 := fun i => if i.1 = 0 then 16777216 else 1

#guard Fin.foldl 4 (fun acc i => acc + ones i) 0 == 16777216
-- `(2^24 + 1) + (1 + 1) = 2^24 + 2`
#guard treeReduce 2 0 4 ones == 16777218
#guard treeSum 4 ones == 16777218
#guard treeReduce 0 0 4 ones == 16777216
-- the `0 +` in front of the first term: `0 + (-0) = +0`
#guard (treeSum 1 fun _ => (-0.0 : Float32)).toBits == (0.0 : Float32).toBits
#guard (treeReduce 0 0 0 (fun _ : Fin 0 => (-0.0 : Float32))).toBits == (0.0 : Float32).toBits

-- the `map` laws on a concrete instance
example (N : Nat) (f : Fin N → Nat) :
    ((treeReduce 2 1 N f : Nat) : Int) = treeReduce 2 1 N (fun i => (f i : Int)) :=
  map_treeReduce (fun n : Nat => (n : Int)) rfl (fun a b => Int.natCast_add a b) 2 1 N f

/-! ### Over a commutative monoid the tree is the sum (`ReduceSum.lean`) -/

example (lgL lgG N : Nat) (f : Fin N → ℕ) : treeReduce lgL lgG N f = ∑ i, f i :=
  treeReduce_eq_sum lgL lgG N f

example (N : Nat) (f : Fin N → ℤ) : treeSum N f = ∑ i, f i := treeSum_eq_sum N f

example (k : Nat) (v : Fin (2 ^ k) → ℕ) : halvingTree k v = ∑ i, v i := halvingTree_eq_sum k v

example (N : Nat) (f : Fin N → ℕ) :
    laneSum 3 N 1 f = ∑ i ∈ Finset.univ.filter (fun i : Fin N => i.1 % 3 = 1), f i :=
  laneSum_eq_sum (by decide) f

-- a concrete instance: the tree of 100 terms in 2 groups of 8 lanes is Gauss's sum
example : treeReduce 3 1 100 (fun i : Fin 100 => i.1) = 4950 := by
  rw [treeReduce_eq_sum, Fin.sum_univ_eq_sum_range (fun i => i) 100, Finset.sum_range_id]

/-! ### Tensor level -/

instance : HasDefaultFlatRepr Tm (Array Tm) where

/-- The tensor with `leaf k` at flat index `k`. -/
def leaves (n : Nat) : Tensor Tm (Fin n) := Tensor.ofFn (Ks := Array Tm) fun i => Tm.leaf i.1

-- the identity layout reads in storage order
#guard OpenCL.Spec.tensorSum (Ks := Array Tm) (leaves 6) (Tensor.Layout.id h(6)) ==
  treeSum 6 fun j : Fin 6 => Tm.leaf j.1
-- a column-major layout of the `2 × 3` shape: the logical row-major order is `0 2 4 1 3 5`
#guard OpenCL.Spec.tensorSum (Ks := Array Tm) (leaves 6) (Tensor.Layout.colMajor h(2, 3)) ==
  treeSum 6 fun j : Fin 6 => Tm.leaf (#[0, 2, 4, 1, 3, 5][j.1]!)
-- the row-major layout of the same shape is the storage order
#guard OpenCL.Spec.tensorSum (Ks := Array Tm) (leaves 6) (Tensor.Layout.rowMajor h(2, 3)) ==
  treeSum 6 fun j : Fin 6 => Tm.leaf j.1

section MonoidTensor

open Tensor

variable {Ks : Type} [ArrayType Ks ℕ] [HasDefaultFlatRepr ℕ Ks] {r : Rank} {shape : Shape r}
  {m n : Nat} (xs : Tensor ℕ (Fin n)) (xmap : Layout shape h(n))
  (ys : Tensor ℕ (Fin m)) (ymap : Layout shape h(m))

example : OpenCL.Spec.tensorSum xs xmap = ∑ i : FinHTuple shape, xs.atLayout xmap i :=
  tensorSum_eq_sum xs xmap

example : OpenCL.Spec.tensorDot xs xmap ys ymap =
    ∑ i : FinHTuple shape, star (xs.atLayout xmap i) * ys.atLayout ymap i :=
  tensorDot_eq_sum xs xmap ys ymap

-- the kernels' tree and NumLean's sequential reference agree over `ℕ`
example : OpenCL.Spec.tensorSum xs xmap = Vector.tensorSum xs.toVector xmap :=
  tensorSum_eq_vector_tensorSum xs xmap

example : OpenCL.Spec.tensorDot xs xmap ys ymap =
    Vector.tensorDot xs.toVector xmap ys.toVector ymap :=
  tensorDot_eq_vector_tensorDot xs xmap ys ymap

end MonoidTensor

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.ReduceSpec: {msg}")

/-- Small integers: every partial sum is exact in `Float32`, so any order gives the exact sum. -/
def val (i : Nat) : Float32 := ((i % 7 : Nat) : Float32)

def exactSum (n : Nat) : Nat := (n / 7) * 21 + ((List.range (n % 7)).foldl (· + ·) 0)

/-- The evaluation is a run-time action, so that the timing around it cannot move it. -/
@[noinline] def sumIO {n : Nat} (xs : Float32^[n]) : IO Float32 :=
  pure (OpenCL.Spec.tensorSum (Ks := Buffer Float32) xs (Tensor.Layout.id h(n)))

/-- The tree alone, without tensor indexing (to see what the layout path costs). -/
@[noinline] def treeIO (n : Nat) : IO Float32 :=
  pure (treeSum n fun i => val i.1)

def run : IO Unit := do
  for n in [0, 1, 31, 4096, 1000000] do
    let xs : Float32^[n] := Tensor.ofFn fun i => val i.1
    let t0 ← IO.monoMsNow
    let s ← sumIO xs
    let t1 ← IO.monoMsNow
    IO.println s!"ReduceSpec: OpenCL.Spec.tensorSum on host Float32^[{n}] = {s} in {t1 - t0} ms"
    check (s == ((exactSum n : Nat) : Float32)) s!"tensorSum n={n}: {s}, expected {exactSum n}"
    let t2 ← IO.monoMsNow
    let s' ← treeIO n
    let t3 ← IO.monoMsNow
    IO.println s!"ReduceSpec: treeSum alone on {n} values in {t3 - t2} ms"
    check (s'.toBits == s.toBits) s!"treeSum n={n}: {s'}, tensorSum {s}"
    -- the dot product with itself: `∑ x²`, exact for these values below 2^24 only for small n
    if n ≤ 4096 then
      let d := OpenCL.Spec.tensorDot (Ks := Buffer Float32) xs (Tensor.Layout.id h(n)) xs
        (Tensor.Layout.id h(n))
      let want := (List.range n).foldl (fun a i => a + (i % 7) * (i % 7)) 0
      check (d == ((want : Nat) : Float32)) s!"tensorDot n={n}: {d}, expected {want}"
  -- the order is part of the spec (same case as the `#guard`s)
  let x : Float32^[4] := Tensor.ofFn fun i => ones i
  let s := OpenCL.Spec.tensorSum (Ks := Buffer Float32) x (Tensor.Layout.id h(4))
  check (s == 16777218) s!"tensorSum of 2^24,1,1,1: {s}"

end OpenCLTests.ReduceSpec
