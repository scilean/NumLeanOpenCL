import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer

/-!
# `TensorType` kernels: `CLBuffer.copySlice`, `copySliceSelf`, `swapSliceSelf`

`CLBuffer.copySlice` (the layout copy kernel `opencl/layout.cl`) on `Float32` and `UInt8`, with
layouts built from NumLean's combinators: contiguous, strided, a rank-2 transposed source, a strided
submatrix (`pair`, `linearize`), broadcast sources along either axis (`sndMap`/`fstMap`), a rank-0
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
  FinHTupleMap.injective_comp _ _ (FinHTupleMap.injective_contiguous1D _ _)
    (FinHTupleMap.injective_rowMajorMap _)

/-- `i ↦ off + colMajor i`. -/
abbrev colMajorAt {r : Rank} (shape : Shape r) (n off : Nat) (h : off + shape.numel ≤ n) :
    Layout shape h(n) :=
  (Layout.contiguous1D off h).comp (Layout.colMajor shape)
theorem injective_colMajorAt {r : Rank} (shape : Shape r) (n off : Nat)
    (h : off + shape.numel ≤ n) : (colMajorAt shape n off h).Injective :=
  FinHTupleMap.injective_comp _ _ (FinHTupleMap.injective_contiguous1D _ _)
    (FinHTupleMap.bijective_colMajorMap _).1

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
    (Layout.contiguous1D (n := 60) 11 (by omega)) (FinHTupleMap.injective_contiguous1D _ _) 1
  -- strided: every third element from 2 into every second one from 1
  runLayouts (t "strided") gen (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.strided1D (n := 45) 1 2 (by omega)) (FinHTupleMap.injective_strided1D _ _ _) 1
  -- rank-2 transposed source: a column-major 5×7 block read into a row-major one
  runLayouts (t "transposed") gen (colMajorAt h(5, 7) 40 3 (by decide))
    (rowMajorAt h(5, 7) 39 4 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- strided submatrix (`pair`, `linearize`): rows 1, 3, 5, 7 and columns 3..7 of a 10×9 matrix,
  -- into a column-major block
  runLayouts (t "submatrix") gen
    ((FinHTupleMap.strided1D (len := 4) (n := 10) 1 2 (by omega)).pair
      (Layout.contiguous1D (len := 5) (n := 9) 3 (by omega))).linearize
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
    (Layout.contiguous1D (n := 3) 1 (by omega)) (FinHTupleMap.injective_contiguous1D _ _) 0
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


/-- `(f.pair g).linearize` is injective when `f` and `g` are. -/
theorem injective_linearize_pair {p q p' q' : Rank} {src : Shape p} {dst : Shape q} {src' : Shape p'}
    {dst' : Shape q'} {f : FinHTupleMap src dst} {g : FinHTupleMap src' dst'} (hf : f.Injective)
    (hg : g.Injective) : (f.pair g).linearize.Injective :=
  FinHTupleMap.injective_comp _ _ (FinHTupleMap.injective_rowMajorMap _)
    (FinHTupleMap.injective_of_pair hf hg)

/-- Two blocks `[a, a + len)` and `[b, b + len)` of one buffer are disjoint when `a + len ≤ b`. -/
theorem disjoint_contiguous1D {len n : Nat} (a b : Nat) (ha : a + len ≤ n) (hb : b + len ≤ n)
    (hab : a + len ≤ b) :
    Disjoint (Layout.contiguous1D (len := len) a ha).range (Layout.contiguous1D (len := len) b hb).range := by
  apply FinHTupleMap.disjoint_range_of_eval_ne
  rintro ⟨i, hi⟩ ⟨j, hj⟩
  cases i with | leaf i =>
  cases j with | leaf j =>
  simp at hi hj
  simp [FinHTupleMap.eval_contiguous1D]
  omega

/-- A row of 6 broadcast over 4 rows, read from `[2, 8)`, against the row-major block `[10, 34)`. -/
theorem disjoint_broadcast :
    Disjoint
      ((Layout.contiguous1D (len := 6) (n := 40) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6))).range
      (rowMajorAt (h(4).prod h(6)) 40 10 (by decide)).range := by
  apply FinHTupleMap.disjoint_range_of_eval_ne
  intro i j
  rcases i with ⟨i, hi⟩
  cases i with | prod il ir =>
  cases il with | leaf a =>
  cases ir with | leaf b =>
  simp at hi
  simp [FinHTupleMap.eval_contiguous1D]
  erw [FinHTupleMap.eval_contiguous1D]
  simp
  omega

def runSelfAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (label : String) (gen : Nat → K) : IO Unit := do
  let t := fun (s : String) => s!"{label} {s}"
  -- interleaved ranges: the even and the odd elements of 74 (`pair`, `point`, `linearize`)
  runSelfBoth (n := n) (t "interleaved") gen
    ((FinHTupleMap.id h(37)).pair (FinHTupleMap.point h(2) h(0))).linearize
    ((FinHTupleMap.id h(37)).pair (FinHTupleMap.point h(2) h(1))).linearize
    (injective_linearize_pair (FinHTupleMap.injective_id _) (FinHTupleMap.injective_point _ _))
    (injective_linearize_pair (FinHTupleMap.injective_id _) (FinHTupleMap.injective_point _ _))
    (FinHTupleMap.disjoint_range_linearize
      (FinHTupleMap.disjoint_range_pair_right (FinHTupleMap.disjoint_range_point (by simp)))) 1
  -- the same with a column of an 8×3 matrix against another one (strides 3)
  runSelfBoth (n := n) (t "columns") gen
    ((FinHTupleMap.id h(8)).pair (FinHTupleMap.point h(3) h(0))).linearize
    ((FinHTupleMap.id h(8)).pair (FinHTupleMap.point h(3) h(2))).linearize
    (injective_linearize_pair (FinHTupleMap.injective_id _) (FinHTupleMap.injective_point _ _))
    (injective_linearize_pair (FinHTupleMap.injective_id _) (FinHTupleMap.injective_point _ _))
    (FinHTupleMap.disjoint_range_linearize
      (FinHTupleMap.disjoint_range_pair_right (FinHTupleMap.disjoint_range_point (by simp)))) 1
  -- two blocks of 10 elements of 30
  runSelfBoth (n := n) (t "blocks") gen
    (Layout.contiguous1D (len := 10) (n := 30) 2 (by omega))
    (Layout.contiguous1D (len := 10) (n := 30) 15 (by omega))
    (FinHTupleMap.injective_contiguous1D _ _) (FinHTupleMap.injective_contiguous1D _ _)
    (disjoint_contiguous1D 2 15 (by omega) (by omega) (by omega)) 1
  -- adjacent blocks: the first block ends where the second starts
  runSelfBoth (n := n) (t "adjacent blocks") gen
    (Layout.contiguous1D (len := 12) (n := 24) 0 (by omega))
    (Layout.contiguous1D (len := 12) (n := 24) 12 (by omega))
    (FinHTupleMap.injective_contiguous1D _ _) (FinHTupleMap.injective_contiguous1D _ _)
    (disjoint_contiguous1D 0 12 (by omega) (by omega) (by omega)) 1
  -- rank 2: rows 0 and 3 of a 4×6 matrix (`Layout.row`)
  runSelfBoth (n := n) (t "rows") gen
    (Layout.row h(4) h(6) h(0)).linearize (Layout.row h(4) h(6) h(3)).linearize
    (injective_linearize_pair (FinHTupleMap.injective_point _ _) (FinHTupleMap.injective_id _))
    (injective_linearize_pair (FinHTupleMap.injective_point _ _) (FinHTupleMap.injective_id _))
    (FinHTupleMap.disjoint_range_linearize
      (FinHTupleMap.disjoint_range_pair_left (FinHTupleMap.disjoint_range_point (by simp)))) 1
  -- empty shape: no OpenCL call
  runSelfBoth (n := n) (t "empty") gen
    (Layout.contiguous1D (len := 0) (n := 5) 1 (by omega))
    (Layout.contiguous1D (len := 0) (n := 5) 3 (by omega))
    (FinHTupleMap.injective_contiguous1D _ _) (FinHTupleMap.injective_contiguous1D _ _)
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

def run : IO Unit := do
  runAll "Float32" genFloat32
  runAll "UInt8" genUInt8
  runSelfAll "Float32" genFloat32
  runSelfAll "UInt8" genUInt8
  IO.println "OpenCLTests.TensorTypeKernels: ok"

end OpenCLTests.TensorTypeKernels
