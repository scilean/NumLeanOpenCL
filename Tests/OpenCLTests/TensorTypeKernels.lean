/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer

/-!
# `TensorType` kernels: `CLBuffer.copySlice`, `copySliceSelf`, `swapSliceSelf`, `copyGather`

`CLBuffer.copySlice` (the layout copy kernel `opencl/layout.cl`) on `Float32` and `UInt8`, with
layouts built from NumLean's combinators: contiguous, strided, a rank-2 transposed source, a strided
submatrix (`pair`, `linearizeRowMajor`), broadcast sources along either axis (`sndMap`/`fstMap`), a rank-0
layout, empty shapes, and rank-5 and rank-6 layouts, merging (row-major on both sides: one launch)
and not merging (a row-major source against a column-major destination: the host loops over the
axes beyond rank 4, one launch per outer index).

Every result is compared element by element (the bytes of each element) with NumLean's host
`TensorType.copySlice` on `Buffer K`. Every case runs with an exclusive, a shared and a host-view
destination and with a host-view source, and the counters are exact:

* exclusive device `dst`: `L` launches, nothing else;
* shared `dst`: `L` launches, 1 allocation (a device copy; the original is unchanged);
* host-view `dst`: `L` launches, 1 allocation, `m * n` bytes up;
* host-view `src`: `L` launches, 1 allocation, `ns * n` bytes up;

where `L` is the number of launches the case predicts (1 up to rank 4 after merging) and every row
is all zeros when the shape has no index.

`copySliceSelf` and `swapSliceSelf` (one buffer, consumed) run on `Float32` and `UInt8` against NumLean's
host `TensorType.copySliceSelf`/`swapSliceSelf` on `Buffer K`, bit for bit, with the layouts:
interleaved ranges (the even and the odd elements of a buffer, `Layout.col … 0` against `… 1`, disjoint
by `disjoint_range_pair_right`, `disjoint_range_point` and `disjoint_range_linearize`), two blocks of one
buffer, two rows of a matrix, a broadcast source (`copySliceSelf` only) and an empty shape. Counters:
exclusive `data`: `L` launches, nothing else; shared `data`: plus 1 allocation, the original is
unchanged; host-view `data`: plus 1 allocation and `m * n` bytes up; an empty shape: all zeros.

`copyGather` (the kernel `gather_blocks`, the table uploaded per call) on `Float32` and `UInt8`:
`m = 0`, `width = 0`, widths 1, 3 and 16, permutations, repeated and out-of-order indices, tables from
`LookupMap.mk?` of a `push`-built, an `ofFn` and a `replicate` `Buffer UInt64`, and a host-view source.
Bit for bit against the host `TensorType.copyGather` on `Buffer K`. Counters: 1 launch, 2 allocations
(result and table), `m * 8` bytes up, 0 syncs (a host-view source adds 1 allocation and its bytes up);
an empty result: all zeros. `measureGather` prints (does not check) what the per-call table upload costs.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside debugHostView sameElems)

namespace OpenCLTests.TensorTypeKernels

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.TensorTypeKernels: {msg}")

/-- `() ↦ off` on the rank-0 shape. -/
def at0 (n off : Nat) (h : off < n := by omega) : Layout h() h(n) :=
  FinHTupleMap.const h() h(n) h(off) (by simpa using h)

theorem injective_rank0 {n : Nat} (f : Layout h() h(n)) : f.Injective := by
  intro ⟨.unit, _⟩ ⟨.unit, _⟩ _
  rfl

/-- `i ↦ off + rowMajor i`: a row-major block of `shape` at offset `off` in a buffer of `n`. -/
abbrev rowMajorAt {r : Rank} (shape : Shape r) (n off : Nat) (h : off + shape.numel ≤ n) :
    Layout shape h(n) :=
  (Layout.contiguous1D off h).comp (Layout.rowMajor shape)

theorem injective_rowMajorAt {r : Rank} (shape : Shape r) (n off : Nat)
    (h : off + shape.numel ≤ n) : (rowMajorAt shape n off h).Injective :=
  FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
    (FinHTupleMap.Lemmas.injective_rowMajorMap _)

/-- `i ↦ off + colMajor i`. -/
abbrev colMajorAt {r : Rank} (shape : Shape r) (n off : Nat) (h : off + shape.numel ≤ n) :
    Layout shape h(n) :=
  (Layout.contiguous1D off h).comp (Layout.colMajor shape)
theorem injective_colMajorAt {r : Rank} (shape : Shape r) (n off : Nat)
    (h : off + shape.numel ≤ n) : (colMajorAt shape n off h).Injective :=
  FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
    (FinHTupleMap.Lemmas.bijective_colMajorMap _).1

/-- The host reference: NumLean's `TensorType.copySlice` on `Buffer K`. -/
def hostCopySlice {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    {ns m : Nat} {r : Rank} {shape : Shape r} (src : Buffer K) (srcMap : Layout shape h(ns))
    (dst : Buffer K) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) (hs : src.size = ns)
    (hd : dst.size = m) : Buffer K :=
  (TensorType.copySlice (Ks := Buffer K) (⟨src, by rw [Nat.mul_one]; exact hs⟩ : Tensor K (Fin ns)) srcMap
    (⟨dst, by rw [Nat.mul_one]; exact hd⟩ : Tensor K (Fin m)) dstMap hdst).data

/-- The data of the tests: `gen` at `seed + i`. -/
def mkBuffer {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (gen : Nat → K) (size seed : Nat) :
    Buffer K :=
  Buffer.ofArray (Array.ofFn fun (i : Fin size) => gen (seed + i.val))

/-- Runs one layout pair with every kind of operand (see the module docstring). -/
def runLayouts {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (tag : String) (gen : Nat → K) {ns m : Nat} {r : Rank} {shape : Shape r}
    (srcMap : Layout shape h(ns)) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective)
    (launches : Nat) : IO Unit := do
  let lost : IO Unit := check false s!"{tag}: buffer lost"
  let srcB := mkBuffer gen ns 1000
  let dstB := mkBuffer gen m 0
  if hs : srcB.size = ns then
  if hd : dstB.size = m then
  let expected := hostCopySlice srcB srcMap dstB dstMap hdst hs hd
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  -- device operands
  let src ← inside CLBuffer.ofBuffer srcB
  if hs' : src.size = ns then
  -- exclusive `dst`: taken out of the reference, so the call owns the only reference
  let d0 ← inside CLBuffer.ofBuffer dstB
  if hd0 : d0.size = m then
    let ref ← IO.mkRef (some (⟨d0, hd0⟩ : {x : CLBuffer K // x.size = m}))
    let (c?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun x => CLBuffer.copySlice src srcMap x.1 dstMap hdst hs' x.2, none)
    let some c := c? | lost
    check (d == { kernelLaunches := launches }) s!"{tag}: exclusive dst counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: exclusive dst result differs from the host"
  else lost
  -- shared `dst`: the original is used afterwards
  let d1 ← inside CLBuffer.ofBuffer dstB
  if hd1 : d1.size = m then
    let (c, d) ← OpenCL.withCounters
      (inside (fun (x : {x : CLBuffer K // x.size = m}) =>
        CLBuffer.copySlice src srcMap x.1 dstMap hdst hs' x.2) ⟨d1, hd1⟩)
    check (d == { kernelLaunches := launches, allocations := alloc }) s!"{tag}: shared dst counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: shared dst result differs from the host"
    check (sameElems d1.toBuffer dstB) s!"{tag}: shared dst changed the original"
  else lost
  -- host-view `dst` (rule 1)
  let hv : CLBuffer K ← inside debugHostView dstB
  if hhv : hv.size = m then
    let (c, d) ← OpenCL.withCounters
      (inside (fun (x : {x : CLBuffer K // x.size = m}) =>
        CLBuffer.copySlice src srcMap x.1 dstMap hdst hs' x.2) ⟨hv, hhv⟩)
    check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else m * n })
      s!"{tag}: host-view dst counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: host-view dst result differs from the host"
    check (sameElems hv.toBuffer dstB) s!"{tag}: host-view dst changed the view"
  else lost
  -- host-view `src`, exclusive device `dst`
  let hsv : CLBuffer K ← inside debugHostView srcB
  let d2 ← inside CLBuffer.ofBuffer dstB
  if hsv' : hsv.size = ns then
  if hd2 : d2.size = m then
    let ref ← IO.mkRef (some (⟨d2, hd2⟩ : {x : CLBuffer K // x.size = m}))
    let (c?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun x => CLBuffer.copySlice hsv srcMap x.1 dstMap hdst hsv' x.2, none)
    let some c := c? | lost
    check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else ns * n })
      s!"{tag}: host-view src counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: host-view src result differs from the host"
  else lost
  else lost
  -- the source is unchanged
  check (sameElems src.toBuffer srcB) s!"{tag}: copySlice changed the source"
  else lost
  else lost
  else lost

/-- All layout cases for one element type. -/
def runAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (label : String) (gen : Nat → K) : IO Unit := do
  let t := fun (s : String) => s!"{label} {s}"
  -- contiguous: 37 elements from offset 5 of 50 to offset 11 of 60
  runLayouts (t "contiguous") gen (Layout.contiguous1D (n := 50) (len := 37) 5 (by omega))
    (Layout.contiguous1D (n := 60) 11 (by omega)) (FinHTupleMap.Lemmas.injective_contiguous1D _ _) 1
  -- strided: every third element from 2 into every second one from 1
  runLayouts (t "strided") gen (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.strided1D (n := 45) 1 2 (by omega)) (FinHTupleMap.Lemmas.injective_strided1D _ _ _) 1
  -- rank-2 transposed source: a column-major 5×7 block read into a row-major one
  runLayouts (t "transposed") gen (colMajorAt h(5, 7) 40 3 (by decide))
    (rowMajorAt h(5, 7) 39 4 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- strided submatrix (`pair`, `linearizeRowMajor`): rows 1, 3, 5, 7 and columns 3..7 of a 10×9 matrix,
  -- into a column-major block
  runLayouts (t "submatrix") gen
    ((FinHTupleMap.strided1D (len := 4) (n := 10) 1 2 (by omega)).pair
      (Layout.contiguous1D (len := 5) (n := 9) 3 (by omega))).linearizeRowMajor
    (colMajorAt h(4, 5) 25 2 (by decide)) (injective_colMajorAt _ _ _ _) 1
  -- broadcast sources: a row of 6 repeated over 4 rows (`sndMap`), a column of 4 over 6 columns
  -- (`fstMap`, strided)
  runLayouts (t "broadcast row") gen
    ((Layout.contiguous1D (len := 6) (n := 10) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6)))
    (rowMajorAt (h(4).prod h(6)) 30 1 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  runLayouts (t "broadcast column") gen
    ((FinHTupleMap.strided1D (len := 4) (n := 12) 0 3 (by omega)).comp
      (FinHTupleMap.fstMap h(4) h(6)))
    (colMajorAt (h(4).prod h(6)) 24 0 (by decide)) (injective_colMajorAt _ _ _ _) 1
  -- rank 0: one element
  runLayouts (t "rank 0") gen (at0 7 4) (at0 9 2) (injective_rank0 _) 1
  -- empty shapes: no OpenCL call
  runLayouts (t "empty 1D") gen (Layout.contiguous1D (len := 0) (n := 5) 2 (by omega))
    (Layout.contiguous1D (n := 3) 1 (by omega)) (FinHTupleMap.Lemmas.injective_contiguous1D _ _) 0
  runLayouts (t "empty 2D") gen (rowMajorAt h(3, 0) 4 1 (by decide))
    (colMajorAt h(3, 0) 2 0 (by decide)) (injective_colMajorAt _ _ _ _) 0
  -- rank 5, row-major on both sides: merges to one axis, one launch
  runLayouts (t "rank 5 merged") gen (rowMajorAt h(3, 2, 3, 2, 2) 80 5 (by decide))
    (rowMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- rank 5, row-major against column-major: no axis merges, the host loops over the outer axis
  -- (extent 3)
  runLayouts (t "rank 5 host loop") gen (rowMajorAt h(3, 2, 3, 2, 2) 80 5 (by decide))
    (colMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide)) (injective_colMajorAt _ _ _ _) 3
  -- rank 6: two outer axes (extents 2 and 3), six launches
  runLayouts (t "rank 6 host loop") gen (rowMajorAt h(2, 3, 2, 2, 3, 2) 144 0 (by decide))
    (colMajorAt h(2, 3, 2, 2, 3, 2) 150 6 (by decide)) (injective_colMajorAt _ _ _ _) 6

/-! ### `copySliceSelf` and `swapSliceSelf` -/

/-- The host reference `TensorType.copySliceSelf` on `Buffer K`. -/
def hostCopySliceSelf {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    {m : Nat} {r : Rank} {shape : Shape r} (data : Buffer K) (srcMap dstMap : Layout shape h(m))
    (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) (hd : data.size = m) :
    Buffer K :=
  (TensorType.copySliceSelf (Ks := Buffer K) (⟨data, by rw [Nat.mul_one]; exact hd⟩ : Tensor K (Fin m))
    srcMap dstMap hdst h).data

/-- The host reference `TensorType.swapSliceSelf` on `Buffer K`. -/
def hostSwapSliceSelf {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    {m : Nat} {r : Rank} {shape : Shape r} (data : Buffer K) (map map' : Layout shape h(m))
    (hmap : map.Injective) (hmap' : map'.Injective) (h : Disjoint map.range map'.range)
    (hd : data.size = m) : Buffer K :=
  (TensorType.swapSliceSelf (Ks := Buffer K) (⟨data, by rw [Nat.mul_one]; exact hd⟩ : Tensor K (Fin m))
    map map' hmap hmap' h).data

/-- Runs one self operation on a buffer of `m` elements with every kind of `data` (exclusive, shared,
host view), against `host` (the host reference on the buffer) and with exact counters. -/
def runSelf {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (tag : String) (gen : Nat → K) (m launches : Nat)
    (dev : (x : CLBuffer K) → x.size = m → CLBuffer K) (host : Buffer K → Buffer K) : IO Unit := do
  let lost : IO Unit := check false s!"{tag}: buffer lost"
  let dataB := mkBuffer gen m 0
  let expected := host dataB
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  -- exclusive `data`: taken out of the reference, so the call owns the only reference
  let d0 ← inside CLBuffer.ofBuffer dataB
  if hd0 : d0.size = m then
    let ref ← IO.mkRef (some (⟨d0, hd0⟩ : {x : CLBuffer K // x.size = m}))
    let (c?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun x => dev x.1 x.2, none)
    let some c := c? | lost
    check (d == { kernelLaunches := launches }) s!"{tag}: exclusive counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: exclusive result differs from the host"
  else lost
  -- shared `data`: the original is used afterwards
  let d1 ← inside CLBuffer.ofBuffer dataB
  if hd1 : d1.size = m then
    let (c, d) ← OpenCL.withCounters
      (inside (fun (x : {x : CLBuffer K // x.size = m}) => dev x.1 x.2) ⟨d1, hd1⟩)
    check (d == { kernelLaunches := launches, allocations := alloc }) s!"{tag}: shared counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: shared result differs from the host"
    check (sameElems d1.toBuffer dataB) s!"{tag}: shared data changed the original"
  else lost
  -- host-view `data` (rule 1)
  let hv : CLBuffer K ← inside debugHostView dataB
  if hhv : hv.size = m then
    let (c, d) ← OpenCL.withCounters
      (inside (fun (x : {x : CLBuffer K // x.size = m}) => dev x.1 x.2) ⟨hv, hhv⟩)
    check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else m * n })
      s!"{tag}: host-view counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: host-view result differs from the host"
    check (sameElems hv.toBuffer dataB) s!"{tag}: host-view data changed the view"
  else lost

/-- `copySliceSelf` (both directions) and `swapSliceSelf` against the host, for two disjoint
injective layouts. -/
def runSelfBoth {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (tag : String) (gen : Nat → K) {m : Nat} {r : Rank} {shape : Shape r}
    (map map' : Layout shape h(m)) (hmap : map.Injective) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) (launches : Nat) : IO Unit := do
  runSelf (n := n) (tag ++ " copy") gen m launches
    (fun x hx => CLBuffer.copySliceSelf x map map' hmap' h hx)
    (fun b => if hb : b.size = m then hostCopySliceSelf (n := n) b map map' hmap' h hb else b)
  runSelf (n := n) (tag ++ " swap") gen m launches
    (fun x hx => CLBuffer.swapSliceSelf x map map' hmap hmap' h hx)
    (fun b => if hb : b.size = m then hostSwapSliceSelf (n := n) b map map' hmap hmap' h hb else b)
  runSelf (n := n) (tag ++ " copy reversed") gen m launches
    (fun x hx => CLBuffer.copySliceSelf x map' map hmap h.symm hx)
    (fun b => if hb : b.size = m then hostCopySliceSelf (n := n) b map' map hmap h.symm hb else b)


/-- `(f.pair g).linearizeRowMajor` is injective when `f` and `g` are. -/
theorem injective_linearize_pair {p q p' q' : Rank} {src : Shape p} {dst : Shape q} {src' : Shape p'}
    {dst' : Shape q'} {f : FinHTupleMap src dst} {g : FinHTupleMap src' dst'} (hf : f.Injective)
    (hg : g.Injective) : (f.pair g).linearizeRowMajor.Injective :=
  FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
    (FinHTupleMap.Lemmas.injective_of_pair hf hg)

/-- Two blocks `[a, a + len)` and `[b, b + len)` of one buffer are disjoint when `a + len ≤ b`. -/
theorem disjoint_contiguous1D {len n : Nat} (a b : Nat) (ha : a + len ≤ n) (hb : b + len ≤ n)
    (hab : a + len ≤ b) :
    Disjoint (Layout.contiguous1D (len := len) a ha).range (Layout.contiguous1D (len := len) b hb).range := by
  apply FinHTupleMap.Lemmas.disjoint_range_of_eval_ne
  rintro ⟨i, hi⟩ ⟨j, hj⟩
  cases i with | leaf i =>
  cases j with | leaf j =>
  simp at hi hj
  simp [FinHTupleMap.Lemmas.eval_contiguous1D]
  omega

/-- A row of 6 broadcast over 4 rows, read from `[2, 8)`, against the row-major block `[10, 34)`. -/
theorem disjoint_broadcast :
    Disjoint
      ((Layout.contiguous1D (len := 6) (n := 40) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6))).range
      (rowMajorAt (h(4).prod h(6)) 40 10 (by decide)).range := by
  apply FinHTupleMap.Lemmas.disjoint_range_of_eval_ne
  intro i j
  rcases i with ⟨i, hi⟩
  cases i with | prod il ir =>
  cases il with | leaf a =>
  cases ir with | leaf b =>
  simp at hi
  simp [FinHTupleMap.Lemmas.eval_contiguous1D]
  erw [FinHTupleMap.Lemmas.eval_contiguous1D]
  simp
  omega

def runSelfAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (label : String) (gen : Nat → K) : IO Unit := do
  let t := fun (s : String) => s!"{label} {s}"
  -- interleaved ranges: the even and the odd elements of 74 (`pair`, `point`, `linearizeRowMajor`)
  runSelfBoth (n := n) (t "interleaved") gen
    ((FinHTupleMap.id h(37)).pair (FinHTupleMap.point h(2) h(0))).linearizeRowMajor
    ((FinHTupleMap.id h(37)).pair (FinHTupleMap.point h(2) h(1))).linearizeRowMajor
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (FinHTupleMap.Lemmas.disjoint_range_linearize
      (FinHTupleMap.Lemmas.disjoint_range_pair_right (FinHTupleMap.Lemmas.disjoint_range_point (by simp)))) 1
  -- the same with a column of an 8×3 matrix against another one (strides 3)
  runSelfBoth (n := n) (t "columns") gen
    ((FinHTupleMap.id h(8)).pair (FinHTupleMap.point h(3) h(0))).linearizeRowMajor
    ((FinHTupleMap.id h(8)).pair (FinHTupleMap.point h(3) h(2))).linearizeRowMajor
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (FinHTupleMap.Lemmas.disjoint_range_linearize
      (FinHTupleMap.Lemmas.disjoint_range_pair_right (FinHTupleMap.Lemmas.disjoint_range_point (by simp)))) 1
  -- two blocks of 10 elements of 30
  runSelfBoth (n := n) (t "blocks") gen
    (Layout.contiguous1D (len := 10) (n := 30) 2 (by omega))
    (Layout.contiguous1D (len := 10) (n := 30) 15 (by omega))
    (FinHTupleMap.Lemmas.injective_contiguous1D _ _) (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
    (disjoint_contiguous1D 2 15 (by omega) (by omega) (by omega)) 1
  -- adjacent blocks: the first block ends where the second starts
  runSelfBoth (n := n) (t "adjacent blocks") gen
    (Layout.contiguous1D (len := 12) (n := 24) 0 (by omega))
    (Layout.contiguous1D (len := 12) (n := 24) 12 (by omega))
    (FinHTupleMap.Lemmas.injective_contiguous1D _ _) (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
    (disjoint_contiguous1D 0 12 (by omega) (by omega) (by omega)) 1
  -- rank 2: rows 0 and 3 of a 4×6 matrix (`pair`, `point`)
  runSelfBoth (n := n) (t "rows") gen
    ((FinHTupleMap.point h(4) h(0)).pair (FinHTupleMap.id h(6))).linearizeRowMajor ((FinHTupleMap.point h(4) h(3)).pair (FinHTupleMap.id h(6))).linearizeRowMajor
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_point _ _) (FinHTupleMap.Lemmas.injective_id _))
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_point _ _) (FinHTupleMap.Lemmas.injective_id _))
    (FinHTupleMap.Lemmas.disjoint_range_linearize
      (FinHTupleMap.Lemmas.disjoint_range_pair_left (FinHTupleMap.Lemmas.disjoint_range_point (by simp)))) 1
  -- empty shape: no OpenCL call
  runSelfBoth (n := n) (t "empty") gen
    (Layout.contiguous1D (len := 0) (n := 5) 1 (by omega))
    (Layout.contiguous1D (len := 0) (n := 5) 3 (by omega))
    (FinHTupleMap.Lemmas.injective_contiguous1D _ _) (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
    (disjoint_contiguous1D 1 3 (by omega) (by omega) (by omega)) 0
  -- `copySliceSelf` with a broadcast source (not injective): a row of 6 read from `[2, 8)` copied
  -- to every row of the block `[10, 34)`
  let bsrc : Layout (h(4).prod h(6)) h(40) :=
    (Layout.contiguous1D (len := 6) (n := 40) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6))
  let bdst : Layout (h(4).prod h(6)) h(40) := rowMajorAt (h(4).prod h(6)) 40 10 (by decide)
  runSelf (n := n) (t "broadcast source copy") gen 40 1
    (fun x hx => CLBuffer.copySliceSelf x bsrc bdst (injective_rowMajorAt _ _ _ _) disjoint_broadcast hx)
    (fun b => if hb : b.size = 40 then
      hostCopySliceSelf (n := n) b bsrc bdst (injective_rowMajorAt _ _ _ _) disjoint_broadcast hb else b)

/-- `Float32` data with the special values: ±0, ±∞, NaN, subnormals. -/
def genFloat32 (i : Nat) : Float32 :=
  match i % 11 with
  | 0 => -0.0
  | 1 => Float32.ofBits 0x7F800000
  | 2 => Float32.ofBits 0xFF800000
  | 3 => Float32.ofBits 0x7FC00000
  | 4 => Float32.ofBits 0x00000001
  | _ => Float32.ofNat i * 0.25 - 7.0

def genUInt8 (i : Nat) : UInt8 := (i * 37 + 11).toUInt8

/-! ### `copyGather` -/

/-- The host reference `TensorType.copyGather` on `Buffer K`. -/
def hostCopyGather {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    {m n' width : Nat} (src : Buffer K) (hs : src.size = n' * width) (map : LookupMap m n') : Buffer K :=
  (TensorType.copyGather (Ks := Buffer K) (width := width)
    (⟨src, by rw [Nat.mul_one]; exact hs⟩ : Tensor K (Fin (n' * width))) map).data

/-- A packed table (`push` on an empty scalar array). -/
def pushTable (xs : List Nat) : Buffer UInt64 :=
  xs.foldl (fun t x => t.push x.toUInt64) (Buffer.emptyWithCapacity xs.length)

/-- A lookup map of `m` entries below `n` from a table of 64-bit words (`IndexArray.ofBuffer`, `LookupMap.mk?`):
`none` when the table does not have `m` entries or an entry is not below `n`. -/
def lookupOf? (m n : Nat) (t : Buffer UInt64) : Option (LookupMap m n) :=
  if h : t.size = m then LookupMap.mk? n (IndexArray.ofBuffer t h) else none

/-- One gather, with a device source and a host-view source, against the host. -/
def runGather {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (tag : String) (gen : Nat → K) (m n' width : Nat) (map : LookupMap m n') : IO Unit := do
  let lost : IO Unit := check false s!"{tag}: buffer lost"
  let srcB := mkBuffer gen (n' * width) 1000
  if hs : srcB.size = n' * width then
  let expected := hostCopyGather (n := n) srcB hs map
  let empty := m * width == 0
  let alloc := if empty then 0 else 2
  let up := if empty then 0 else m * 8
  -- device source
  let src ← inside CLBuffer.ofBuffer srcB
  if hs' : src.size = n' * width then
    let (c, d) ← OpenCL.withCounters
      (inside (fun (p : {x : CLBuffer K // x.size = n' * width} × LookupMap m n') =>
        CLBuffer.copyGather p.1.1 p.2 p.1.2) (⟨src, hs'⟩, map))
    check (d == { kernelLaunches := if empty then 0 else 1, allocations := alloc, bytesUp := up })
      s!"{tag}: counters {repr d}"
    check (c.size == m * width && sameElems c.toBuffer expected) s!"{tag}: result differs from the host"
    check (sameElems src.toBuffer srcB) s!"{tag}: copyGather changed the source"
  else lost
  -- host-view source
  let hv : CLBuffer K ← inside debugHostView srcB
  if hhv : hv.size = n' * width then
    let (c, d) ← OpenCL.withCounters
      (inside (fun (p : {x : CLBuffer K // x.size = n' * width} × LookupMap m n') =>
        CLBuffer.copyGather p.1.1 p.2 p.1.2) (⟨hv, hhv⟩, map))
    check (d == { kernelLaunches := if empty then 0 else 1, allocations := if empty then 0 else 3,
                  bytesUp := if empty then 0 else m * 8 + n' * width * n })
      s!"{tag}: host-view source counters {repr d}"
    check (c.size == m * width && sameElems c.toBuffer expected) s!"{tag}: host-view source result differs"
  else lost
  else lost

/-- `runGather` for a table that must be a valid `LookupMap m n'`. -/
def runGatherTable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (tag : String) (gen : Nat → K) (m n' width : Nat) (table : Buffer UInt64) : IO Unit :=
  match OpenCLTests.TensorTypeKernels.lookupOf? m n' table with
  | some map => runGather (n := n) tag gen m n' width map
  | none => check false s!"{tag}: invalid table"

def runGatherAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (label : String) (gen : Nat → K) : IO Unit := do
  let t := fun (s : String) => s!"{label} gather {s}"
  let go := runGatherTable (n := n) (K := K)
  -- empty results
  go (t "m = 0") gen 0 4 3 (pushTable [])
  go (t "width = 0") gen 5 4 0 (pushTable [0, 3, 1, 1, 2])
  go (t "m = 0, width = 0") gen 0 0 0 (pushTable [])
  -- permutation, width 1
  go (t "permutation w=1") gen 8 8 1 (pushTable [3, 7, 0, 1, 6, 2, 5, 4])
  go (t "single block") gen 1 1 1 (pushTable [0])
  -- repeated and out-of-order, widths 3 and 16
  go (t "repeated w=3") gen 7 6 3 (pushTable [5, 5, 0, 3, 3, 1, 0])
  go (t "repeated w=16") gen 6 5 16 (pushTable [4, 0, 2, 2, 1, 4])
  -- more blocks than source blocks, the last source block only
  go (t "last block w=3") gen 10 4 3 (pushTable (List.replicate 10 3))
  -- a pseudo-random table, 5000 blocks of 3
  go (t "random w=3") gen 5000 301 3 (pushTable ((List.range 5000).map fun i => (i * 7919 + 13) % 301))
  go (t "random w=16") gen 300 41 16 (pushTable ((List.range 300).map fun i => (i * 31 + 5) % 41))
  -- `ofFn` and `replicate`
  go (t "ofFn w=3") gen 100 100 3 (Buffer.ofFn 100 fun i => i.1.toUInt64)
  go (t "replicate w=16") gen 50 9 16 (Buffer.replicate 50 4)

/-- Prints (does not check) the cost of the per-call table upload: a gather of `m` blocks of `width`
elements against an upload of the same table bytes (`ofBuffer` of a `UInt64` buffer of `m` entries),
each ended by a sync that reads one element back. Median of five runs, in milliseconds. -/
def measureGather (m n' width : Nat) : IO Unit := do
  let srcB := mkBuffer genFloat32 (n' * width) 0
  let tableB : Buffer UInt64 := mkBuffer (fun i => (i * 7919 + 13) % n' |>.toUInt64) m 0
  let some map := OpenCLTests.TensorTypeKernels.lookupOf? m n' tableB | check false "measureGather: invalid table"
  let src ← inside CLBuffer.ofBuffer srcB
  if hs : src.size = n' * width then
    let sync (x : CLBuffer Float32) : IO Unit := do
      let b ← inside (fun (y : CLBuffer Float32) => (y.extract 0 1).toBuffer) x
      check (b.size == 1) "measureGather: sync"
    let time (act : IO Unit) : IO Float := do
      let mut ts : Array Nat := #[]
      for _ in [0:6] do
        let t0 ← IO.monoNanosNow
        act
        let t1 ← IO.monoNanosNow
        ts := ts.push (t1 - t0)
      -- the first run also builds the program: drop it
      let sorted := (ts.extract 1 6).qsort (· < ·)
      return Float.ofNat sorted[2]! / 1.0e6
    let gather ← time do
      let r ← inside (fun (p : {x : CLBuffer Float32 // x.size = n' * width} × LookupMap m n') =>
        CLBuffer.copyGather p.1.1 p.2 p.1.2) (⟨src, hs⟩, map)
      sync r
    let upload ← time do
      let u ← inside CLBuffer.ofBuffer tableB
      let one ← inside (fun (y : CLBuffer UInt64) => (y.extract 0 1).toBuffer) u
      check (one.size == 1) "measureGather: sync"
    IO.println s!"OpenCLTests.TensorTypeKernels: measure: gather {m} blocks of {width} Float32 \
      (source {n' * width} elements): {gather} ms; upload of the {m * 8}-byte table alone: {upload} ms"
  else check false "measureGather: size"

def run : IO Unit := do
  runAll "Float32" genFloat32
  runAll "UInt8" genUInt8
  runSelfAll "Float32" genFloat32
  runSelfAll "UInt8" genUInt8
  runGatherAll "Float32" genFloat32
  runGatherAll "UInt8" genUInt8
  measureGather 1000000 1000000 1
  measureGather 100000 100000 16
  IO.println "OpenCLTests.TensorTypeKernels: ok"

end OpenCLTests.TensorTypeKernels
