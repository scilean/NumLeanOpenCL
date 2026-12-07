/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL

/-!
# The order-preserving tree `NumLean.OpenCL.Spec.orderedTree` (`NumLeanOpenCL/Spec/OrderedTree.lean`)

Build-time `#guard`s pin the shape of the tree on a free term algebra (`Tm`, whose `op` is syntax):
contiguous lanes, `e` in front of every lane and as the value of an empty lane, and the
adjacent-pair tree `(v0 ⊕ v1) ⊕ (v2 ⊕ v3)`. On strings with `++` (associative, not commutative,
identity `""`) the tree equals the sequential fold for `N = 1, 31, P + 3` with the kernel's
constants (`P = 2^8 * 2^6`) and for every small `N` and small trees.

On `Float32` (`NumLeanOpenCL/Spec/MaxFloat32.lean`), `Spec.tensorMaxWith ROps.max negInf` is compared
bit for bit (`toBits`) with NumLean's `Tensor.maxEntry` on vectors with `+0`/`-0` ties, NaNs built from
different payloads (`toBits` canonicalizes them) and `±∞`, and the non-commutativity of `ROps.max` (which rules out the strided
tree) is pinned.

`run` (the test group `OrderedTreeSpec`) evaluates `maxTree` on strings for `N = P + 3` and on
`Nat` with `max` for `N = 10^6` at run time and compares them with the left fold, and repeats the
`Float32` comparison on a vector of `P + 3` entries with ties, NaNs and infinities.
-/

open NumLean NumLean.OpenCL.Spec

namespace OpenCLTests.OrderedTreeSpec

/-- Free terms: `op` is syntax, `e` the empty lane. -/
inductive Tm where
  | e
  | leaf (i : Nat)
  | op (a b : Tm)
  deriving DecidableEq, Repr

section Shape

/-- `op e (leaf i)`: the first term of a lane. -/
local notation "L" => fun (i : Nat) => Tm.op Tm.e (Tm.leaf i)

-- one lane, one group: the sequential left fold from `e`
#guard orderedTree Tm.op .e 0 0 3 (fun i : Fin 3 => Tm.leaf i) ==
  Tm.op (Tm.op (L 0) (.leaf 1)) (.leaf 2)
-- no terms: `e`
#guard orderedTree Tm.op .e 0 0 0 (fun i : Fin 0 => Tm.leaf i) == Tm.e
-- 4 lanes in one group: adjacent pairs `(l0 ⊕ l1) ⊕ (l2 ⊕ l3)`, not the dot's `(l0 ⊕ l2) ⊕ (l1 ⊕ l3)`
#guard orderedTree Tm.op .e 2 0 4 (fun i : Fin 4 => Tm.leaf i) ==
  Tm.op (Tm.op (L 0) (L 1)) (Tm.op (L 2) (L 3))
-- 2 lanes in each of 2 groups (`P = 4`), `N = 5`: chunks of `C = 2`, lane 3 is empty
#guard orderedTree Tm.op .e 1 1 5 (fun i : Fin 5 => Tm.leaf i) ==
  Tm.op (Tm.op (Tm.op (L 0) (.leaf 1)) (Tm.op (L 2) (.leaf 3))) (Tm.op (L 4) .e)
-- 4 groups of one lane: the groups are combined by the same adjacent-pair tree
#guard orderedTree Tm.op .e 0 2 8 (fun i : Fin 8 => Tm.leaf i) ==
  Tm.op (Tm.op (Tm.op (L 0) (.leaf 1)) (Tm.op (L 2) (.leaf 3)))
    (Tm.op (Tm.op (L 4) (.leaf 5)) (Tm.op (L 6) (.leaf 7)))
-- lanes
#guard chunkFold Tm.op .e 3 10 (fun i : Fin 10 => Tm.leaf i) 1 ==
  Tm.op (Tm.op (L 3) (.leaf 4)) (.leaf 5)
#guard chunkFold Tm.op .e 3 10 (fun i : Fin 10 => Tm.leaf i) 3 == L 9
#guard chunkFold Tm.op .e 3 10 (fun i : Fin 10 => Tm.leaf i) 4 == Tm.e
#guard chunkSize 4 5 == 2 && chunkSize 4 8 == 2 && chunkSize 4 9 == 3 && chunkSize 4 0 == 0
#guard chunkCount 3 10 3 == 1 && chunkCount 3 10 4 == 0 && chunkCount 3 10 0 == 3
#guard pairTree Tm.op 3 (fun i : Fin 8 => Tm.leaf i) ==
  Tm.op (Tm.op (Tm.op (.leaf 0) (.leaf 1)) (Tm.op (.leaf 2) (.leaf 3)))
    (Tm.op (Tm.op (.leaf 4) (.leaf 5)) (Tm.op (.leaf 6) (.leaf 7)))

end Shape

/-! ### On strings the tree is the sequential fold -/

/-- A distinct token per index, so that any change of order shows. -/
def tok (i : Nat) : String := s!"{i},"

/-- The left fold from `""`. -/
def foldStr (N : Nat) : String := Fin.foldl N (fun acc i => acc ++ tok i.1) ""

/-- The kernel's tree. -/
def treeStr (N : Nat) : String := maxTree (· ++ ·) "" N (fun i => tok i.1)

/-- The number of lanes of the max kernel, `P = 2^8 * 2^6`. -/
def P : Nat := lanes maxLog2Lanes maxLog2Groups

#guard P == 16384
#guard treeStr 1 == foldStr 1
#guard treeStr 31 == foldStr 31
#guard treeStr (P + 3) == foldStr (P + 3)
#guard treeStr 0 == ""
-- the shape of `Tensor.maxEntry`: the fold from the first term
#guard treeStr 31 == Fin.foldl 30 (fun m i => m ++ tok i.succ.1) (tok 0)
-- every small tree and size
#guard (List.range 40).all fun N =>
  (List.range 3).all fun lgL => (List.range 3).all fun lgG =>
    orderedTree (· ++ ·) "" lgL lgG N (fun i : Fin N => tok i.1) == foldStr N

example (lgL lgG N : Nat) (f : Fin N → String) :
    orderedTree (· ++ ·) "" lgL lgG N f = Fin.foldl N (fun acc i => acc ++ f i) "" :=
  orderedTree_eq_foldl (fun _ _ _ => String.append_assoc) (fun _ => String.empty_append)
    (fun _ => String.append_empty) lgL lgG N f

/-! ### Maps and the tensor level -/

example (N : Nat) (f : Fin N → String) :
    (maxTree (· ++ ·) "" N f).length = maxTree (· + ·) 0 N (fun i => (f i).length) :=
  map_maxTree String.length rfl (fun _ _ => String.length_append ..) N f

instance : HasDefaultFlatRepr String (Array String) where

-- a column-major layout of the `2 × 3` shape: the logical row-major order is `0 2 4 1 3 5`
#guard tensorMaxWith (Ks := Array String) (· ++ ·) ""
    (Tensor.ofFn (Ks := Array String) fun i : Fin 6 => tok i.1) (Tensor.Layout.colMajor h(2, 3)) ==
  "0,2,4,1,3,5,"

/-! ### `Float32`: the tree max is `Tensor.maxEntry`, bit for bit -/

/-- NaNs with the payloads `1` and `2` (quiet). -/
def nan1 : Float32 := Float32.ofBits 0x7fc00001
def nan2 : Float32 := Float32.ofBits 0x7fc00002
def pz : Float32 := 0.0
def nz : Float32 := -0.0
def pinf : Float32 := Float32.inf
def ninf : Float32 := -Float32.inf

/-- The vector of the entries `l` (padded with `0`). -/
def vec (n : Nat) (l : List Float32) : Float32^[n] := Tensor.ofFn fun i => l.getD i.1 0

/-- The tree max of the kernel on a host vector. -/
def treeMax {n : Nat} (x : Float32^[n]) : Float32 :=
  tensorMaxWith (Ks := Buffer Float32) ROps.max Float32.negInf x (Tensor.Layout.id h(n))

/-- Tree max and `Tensor.maxEntry` agree bit for bit, and are `expected`. -/
def agrees {n : Nat} (x : Float32^[n + 1]) (expected : Float32) : Bool :=
  (treeMax x).toBits == (Tensor.maxEntry x).toBits && (treeMax x).toBits == expected.toBits

-- the constants
#guard Float32.negInf.toBits == 0xff800000 && Float32.negInf.toBits == ninf.toBits
-- Lean's `toBits` canonicalizes every NaN (payload and sign) to `0x7fc00000`, as the model of core's
-- `Float32` has one NaN: payloads are not observable from Lean, on the host or after a readback
#guard nan1.toBits == 0x7fc00000 && nan2.toBits == 0x7fc00000
#guard (Float32.ofBits 0xffc00001).toBits == 0x7fc00000 && ((0 : Float32) / 0).toBits == 0x7fc00000
-- `ROps.max` is a selection and not commutative: signed zeros and NaN payloads depend on the order
#guard (ROps.max pz nz).toBits == pz.toBits && (ROps.max nz pz).toBits == nz.toBits
#guard (ROps.max nan1 nan2).toBits == nan2.toBits && (ROps.max nan2 nan1).toBits == nan1.toBits
-- NaN propagates from either side
#guard (ROps.max nan1 (1 : Float32)).isNaN && (ROps.max (1 : Float32) nan1).isNaN
-- the strided pattern of `treeReduce`, `(v0 ⊕ v2) ⊕ (v1 ⊕ v3)`, gives the wrong zero sign
#guard (ROps.max (ROps.max (-1 : Float32) pz) (ROps.max nz (-1 : Float32))).toBits == pz.toBits &&
  (Tensor.maxEntry (vec 4 [-1, nz, pz, -1])).toBits == nz.toBits
-- a zero maximum has the sign of its first occurrence
#guard agrees (vec 4 [-1, nz, pz, -1]) nz
#guard agrees (vec 4 [nz, pz, nz, -1]) nz
#guard agrees (vec 4 [pz, nz, -3, nz]) pz
#guard agrees (vec 3 [ninf, nz, pz]) nz
-- a NaN wins (the last one; payloads are canonical in `toBits`)
#guard agrees (vec 5 [1, nan1, 3, nan2, 2]) nan2
#guard agrees (vec 5 [nan2, 1, nan1, pinf, ninf]) nan1
-- infinities
#guard agrees (vec 4 [ninf, ninf, ninf, ninf]) ninf
#guard agrees (vec 4 [1, pinf, 2, pinf]) pinf
#guard agrees (vec 1 [ninf]) ninf
#guard agrees (vec 1 [nan1]) nan1
-- many lanes (`P + 3` entries): a `-0` maximum first at `4097`, `+0` later, NaNs only in the
-- `nan` variant
/-- `-0` at `4097`, `+0` at `9000`, negative values elsewhere; with `nan`, NaN payloads at `100`
and `12000`. -/
def big (nan : Bool) (i : Nat) : Float32 :=
  if nan && i = 100 then nan1 else if nan && i = 12000 then nan2
  else if i = 4097 then nz else if i = 9000 then pz
  else if i = 16000 then ninf else -((i % 13 + 1 : Nat) : Float32)

/-- The big vector of `P + 3` entries. -/
def bigVec (nan : Bool) : Float32^[P + 3] := Tensor.ofFn fun i => big nan i.1

#guard agrees (bigVec false) nz
#guard agrees (bigVec true) nan2

example {n : Nat} (x : Float32^[n + 1]) : treeMax x = Tensor.maxEntry x := tensorMax_eq_maxEntry x

example (a b c : Float32) : ROps.max (ROps.max a b) c = ROps.max a (ROps.max b c) :=
  Float32.rmax_assoc a b c

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.OrderedTreeSpec: {msg}")

/-- `max` that keeps the earlier of two equal values (on `Nat` the same as `max`). -/
def selMax (a b : Nat) : Nat := if a < b then b else a

@[noinline] def treeNatIO (n : Nat) : IO Nat :=
  pure (maxTree selMax 0 n fun i => i.1 * 7919 % 1000003)

def run : IO Unit := do
  let N := P + 3
  let t ← pure (treeStr N)
  check (t == foldStr N) s!"orderedTree on {N} strings differs from the fold"
  for n in [0, 1, 31, 1000000] do
    let t0 ← IO.monoMsNow
    let m ← treeNatIO n
    let t1 ← IO.monoMsNow
    let m' := Fin.foldl n (fun acc i => selMax acc (i.1 * 7919 % 1000003)) 0
    IO.println s!"OrderedTreeSpec: maxTree on {n} values = {m} in {t1 - t0} ms"
    check (m == m') s!"maxTree n={n}: {m}, fold {m'}"
  for nan in [false, true] do
    let x := bigVec nan
    let m := treeMax x
    IO.println s!"OrderedTreeSpec: Float32 tree max on {P + 3} values (NaNs: {nan}) = {m}"
    check (m.toBits == (Tensor.maxEntry x).toBits)
      s!"Float32 tree max {m.toBits}, maxEntry {(Tensor.maxEntry x).toBits}"
    check (m.toBits == (if nan then nan2 else nz).toBits) s!"Float32 tree max {m.toBits}"

end OpenCLTests.OrderedTreeSpec
