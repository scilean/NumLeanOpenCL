/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Spec.Reduce

/-!
# The GPU specification of `tensorGemv`

`OpenCL.Spec.tensorGemv conjA alpha beta A amap x xmap y ymap hymap` is what the unsplit OpenCL GEMV kernels compute
(the tests compare against it; the logical body of `CLScalar.tensorGemv` is an admissible value, and wide rows
are split over work-groups in another order): at every row `i` of `ymap`, `y[ymap i] := alpha * dot i + beta * y[ymap i]`, NumLean's
`Vector.tensorGemv` with the row dot `dot i` taken in the reduction tree of design rule 5 restricted to one
work-group (`treeReduce (gemvLog2Lanes c) 0 c`, `c = cols.numel`), the entries of `A` read as
`starIf conjA a` and `beta = none` writing `alpha * dot i` (NumLean's signature):

* short rows (`c < gemvTreeMinCols`): one lane, `treeReduce 0 0`, the sequential left fold from `0`
  over the columns in row-major order (`treeReduce_zero_zero`), which is NumLean's order; one work item
  per row in the kernel;
* long rows: `2^reduceLog2Lanes = 256` lanes and the halving tree, as one work-group of
  `tensorSum`/`tensorDot` (no second stage: one group); one work-group per row in the kernel.

The column `j` (`gemvCol j`) is the index of `cols` at row-major position `j`, the element order of
`entryAt` (s1). The threshold `gemvTreeMinCols` is a literal, chosen by measurement; like the tree constants it is never queried from the device.
-/

@[expose] public section

namespace NumLean.OpenCL.Spec

open Tensor

/-- Rows with at least this many columns are reduced with the 256-lane tree; shorter rows sequentially
(measured). -/
def gemvTreeMinCols : Nat := 128

/-- `log₂` of the lanes of the row dot of a row of `c` columns: `0` (one lane, the sequential fold) for
short rows, `reduceLog2Lanes` for long ones. -/
def gemvLog2Lanes (c : Nat) : Nat := if c < gemvTreeMinCols then 0 else reduceLog2Lanes

/-- The index of `cols` at row-major position `j` (last axis fastest), as in `entryAt`. -/
def gemvCol {rc : Rank} {cols : Shape rc} (j : Fin (HTuple.numel cols)) : FinHTuple cols :=
  IndexType.fromFin j

variable {Ks : Type} {K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks]

/-- The row dot of row `i`: the tree of `gemvLog2Lanes c` lanes in one group over
`op(A)[amap (i, col j)] * x[xmap (col j)]`, `j` in row-major order, `op` = `starIf conjA`. -/
def gemvRowDot [Add K] [Zero K] [Mul K] [Star K] {an xn : Nat} {ra rc : Rank} {rows : Shape ra}
    {cols : Shape rc} (conjA : Bool) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) (i : FinHTuple rows) : K :=
  treeReduce (gemvLog2Lanes (HTuple.numel cols)) 0 (HTuple.numel cols) fun j =>
    starIf conjA (A.atLayout amap (i.prod (gemvCol j))) * x.atLayout xmap (gemvCol j)

/-- The output entry of a row: `alpha * dot + beta * yi`, or `alpha * dot` for `beta = none` (`y` not
read), as NumLean's `Vector.tensorGemv`. -/
def gemvOut [Add K] [Mul K] (alpha : K) (beta : Option K) (dot yi : K) : K :=
  match beta with
  | some β => alpha * dot + β * yi
  | none => alpha * dot

/-- What the unsplit OpenCL `tensorGemv` computes: `y[ymap i] := gemvOut alpha beta (gemvRowDot i) y[ymap i]`
at every row `i`, the other entries of `y` unchanged. -/
def tensorGemv [Add K] [Zero K] [Mul K] [Star K] {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra}
    {cols : Shape rc} (conjA : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an))
    (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) (y : Tensor K (Fin yn))
    (ymap : Layout rows h(yn)) (_hymap : ymap.Injective) : Tensor K (Fin yn) :=
  ofVector (Layout.map ymap y.toVector fun i yi =>
    gemvOut alpha beta (gemvRowDot conjA A amap x xmap i) yi)

theorem gemvLog2Lanes_of_lt {c : Nat} (h : c < gemvTreeMinCols) : gemvLog2Lanes c = 0 := by
  simp [gemvLog2Lanes, h]

theorem gemvLog2Lanes_of_le {c : Nat} (h : gemvTreeMinCols ≤ c) : gemvLog2Lanes c = reduceLog2Lanes := by
  simp [gemvLog2Lanes, Nat.not_lt.mpr h]

/-- Short rows: the row dot is the sequential left fold from `0` over the columns in row-major order. -/
theorem gemvRowDot_of_lt [Add K] [Zero K] [Mul K] [Star K] {an xn : Nat} {ra rc : Rank} {rows : Shape ra}
    {cols : Shape rc} (conjA : Bool) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) (i : FinHTuple rows)
    (h : HTuple.numel cols < gemvTreeMinCols) :
    gemvRowDot conjA A amap x xmap i =
      Fin.foldl (HTuple.numel cols) (fun acc j =>
        acc + starIf conjA (A.atLayout amap (i.prod (gemvCol j))) * x.atLayout xmap (gemvCol j)) 0 := by
  rw [gemvRowDot, gemvLog2Lanes_of_lt h]
  exact treeReduce_zero_zero _ _

/-- The entries of `tensorGemv`: at a row position the GEMV expression, elsewhere `y` unchanged. -/
theorem toVector_tensorGemv [Add K] [Zero K] [Mul K] [Star K] {an xn yn : Nat} {ra rc : Rank}
    {rows : Shape ra} {cols : Shape rc} (conjA : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) (y : Tensor K (Fin yn))
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    (tensorGemv conjA alpha beta A amap x xmap y ymap hymap).toVector =
      Layout.map ymap y.toVector fun i yi => gemvOut alpha beta (gemvRowDot conjA A amap x xmap i) yi :=
  Tensor.Lemmas.toVector_ofVector _

end NumLean.OpenCL.Spec
