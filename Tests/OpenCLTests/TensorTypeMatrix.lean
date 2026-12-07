/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.CLBufferMatrix
import OpenCLTests.TensorTypeKernels

/-!
# `TensorType` kernels: the random-layout matrix

The four `CLBuffer` data-movement operations (`copySlice`, `copySliceSelf`, `swapSliceSelf`,
`copyGather`) on random layouts, for seven element types: `UInt8` (1 byte), `UInt16` (2), `Float32`
(4), `Float` (8), `Complex64` (16), `Float32 × Int8` (8, padded) and `Float32 × Float32 × Float32`
(12, the byte loop of the kernels).

**Layouts.** A fixed-seed generator picks the axes of a shape: extent `e` and the size `N = 1 + 2e +
pad` of the matching axis of a strided space. Each layout picks per axis an offset `o ≤ 1` and a
stride `1 ≤ inc ≤ 2` (`strided1D o inc` into `h(N)`), combines the axes with `pair`, and is flattened
row-major (`linearizeRowMajor`) or column-major (`linearizeColMajor`, the transposed axis order), then shifted by
a random offset into a larger buffer (`comp` with `contiguous1D`). A source may also broadcast: an
axis ignored by `const … |>.prod (rest.comp sndMap)`, or all later axes ignored by
`(axis.comp fstMap).prod (const …)`. The injectivity proofs are `injective_strided1D`,
`injective_of_pair`, `injective_comp`, `injective_rowMajorMap`, `bijective_colMajorMap`,
`injective_contiguous1D`.

Self ranges are interleaved (`(A.pair (point h(2) h(0)))` against `(B.pair (point h(2) h(1)))`) or
blocks (`((point h(2) h(0)).pair A)` against `((point h(2) h(1)).pair B)`), flattened by the same
`linearizeRowMajor`/`linearizeColMajor`; disjointness by `disjoint_range_point`, `disjoint_range_pair_right`/
`_left`, `disjoint_range_linearize` and `disjoint_range_comp_of_injective`.

**Launch counts.** With `N ≥ 1 + 2e` and strides at most 2, no two axes of extent ≥ 2 ever merge
(`str[d] = str[d+1]·e[d+1]` fails for every injective flattened layout here), so the expected count
is independent of the C normalisation: 0 for an empty shape, otherwise 1, unless more than 4 axes
of extent ≥ 2 remain, then the product of the extents of the outer ones (the host loop). Ranks 1–4
are random; ranks 5 and 6 (and the self layouts of rank 5 and 6 plus the point axis) have every
extent ≥ 2 and exercise the host loop, with the count asserted.

**Checks.** Every call is compared element by element (`sameElems`: the bytes of each element as
`ByteRepr` writes it, so padding is not part of the value) with NumLean's host `TensorType` on
`Buffer K`, with exact counters for every operand kind (the runners of `OpenCLTests.TensorTypeKernels`).
Determinism: every case is run a second time on fresh exclusive operands and the downloaded bytes,
padding included, must be identical.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside debugHostView sameElems)
open OpenCLTests.CLBufferMatrix (rawBytes)
open OpenCLTests.TensorTypeKernels (check mkBuffer runLayouts runSelf hostCopySliceSelf
  hostSwapSliceSelf runGatherTable disjoint_contiguous1D)

/-- Packed product (8 bytes, 3 of padding) on the host: one element per scalar. -/
instance instHasDefaultFlatReprMatrixF32I8 :
    HasDefaultFlatRepr (Float32 × Int8) (Buffer (Float32 × Int8)) where

/-- Three `Float32` (12 bytes, no typed path in the kernels). -/
instance instHasDefaultFlatReprMatrixF32x3 :
    HasDefaultFlatRepr (Float32 × Float32 × Float32) (Buffer (Float32 × Float32 × Float32)) where

namespace OpenCLTests.TensorTypeMatrix

/-! ### Shapes over a list of axes -/

/-- An axis: the extent of the shape and the size of the matching axis of the strided space. -/
structure Ax where
  e : Nat
  N : Nat
deriving Repr, Inhabited

/-- The rank of the axes `a :: as`. -/
def rk : List Ax → Rank
  | [] => .leaf
  | _ :: as => .prod .leaf (rk as)

/-- The shape of the axes `a :: as`. -/
def shp (a : Ax) : (as : List Ax) → Shape (rk as)
  | [] => h(a.e)
  | b :: bs => HTuple.prod h(a.e) (shp b bs)

/-- The strided space of the axes `a :: as`. -/
def spc (a : Ax) : (as : List Ax) → Shape (rk as)
  | [] => h(a.N)
  | b :: bs => HTuple.prod h(a.N) (spc b bs)

/-- The extents of the axes, outermost first. -/
def extents (a : Ax) (as : List Ax) : List Nat := (a :: as).map (·.e)

/-- What a layout does on one axis: offset and stride in the space axis, and for a source whether
the axis is broadcast (`1`: this axis ignored, `2`: this and all later axes but this one ignored,
i.e. only this axis is read). -/
structure Ch where
  o : Nat
  inc : Nat
  bc : Nat := 0
deriving Repr, Inhabited

def chAt (cs : List Ch) (d : Nat) : Ch := cs.getD d { o := 0, inc := 1 }

/-- `i ↦ o + i·inc` into the space axis. -/
def axMap (a : Ax) (c : Ch) : Option {f : Layout h(a.e) h(a.N) // f.Injective} :=
  if h : c.o + a.e * c.inc ≤ a.N ∧ c.inc ≠ 0 then
    some ⟨FinHTupleMap.strided1D c.o c.inc h, FinHTupleMap.Lemmas.injective_strided1D _ _ _⟩
  else none

/-- An injective layout of the shape into the space: one `strided1D` per axis, `pair`ed. -/
def injMap (cs : List Ch) (d : Nat) (a : Ax) :
    (as : List Ax) → Option {f : Layout (shp a as) (spc a as) // f.Injective}
  | [] => axMap a (chAt cs d)
  | b :: bs => do
    let ⟨f, hf⟩ ← axMap a (chAt cs d)
    let ⟨g, hg⟩ ← injMap cs (d + 1) b bs
    pure ⟨f.pair g, FinHTupleMap.Lemmas.injective_of_pair hf hg⟩

/-- The origin of the space, with its bound (every space axis is non-empty). -/
def origin (a : Ax) : (as : List Ax) → Option {x : Shape (rk as) // x <ₑ spc a as}
  | [] => if h : 0 < a.N then
      some ⟨h(0), show (h(0) : HTuple Nat .leaf) <ₑ h(a.N) by simpa using h⟩ else none
  | b :: bs => do
    let ⟨x, hx⟩ ← origin b bs
    if h : 0 < a.N then some ⟨HTuple.prod h(0) x, by simp [spc]; exact ⟨h, hx⟩⟩ else none

/-- A source layout, possibly broadcasting (see `Ch.bc`). -/
def anyMap (cs : List Ch) (d : Nat) (a : Ax) : (as : List Ax) → Option (Layout (shp a as) (spc a as))
  | [] =>
    let c := chAt cs d
    if c.bc != 0 then
      if h : c.o < a.N then
        some (FinHTupleMap.const (shp a []) h(a.N) h(c.o) (by simpa using h))
      else none
    else (axMap a c).map (·.1)
  | b :: bs => do
    let c := chAt cs d
    if c.bc == 1 then
      -- this axis is ignored: the rest through `sndMap`, a constant offset in this space axis
      let g ← anyMap cs (d + 1) b bs
      if h : c.o < a.N then
        some ((FinHTupleMap.const (shp a (b :: bs)) h(a.N) h(c.o) (by simpa using h)).prod
          (g.comp (FinHTupleMap.sndMap h(a.e) (shp b bs))))
      else none
    else if c.bc == 2 then
      -- every later axis is ignored: this axis through `fstMap`, the rest at the origin
      let ⟨f, _⟩ ← axMap a c
      let ⟨x, hx⟩ ← origin b bs
      some ((f.comp (FinHTupleMap.fstMap h(a.e) (shp b bs))).prod
        (FinHTupleMap.const (shp a (b :: bs)) (spc b bs) x hx))
    else
      let ⟨f, _⟩ ← axMap a c
      let g ← anyMap cs (d + 1) b bs
      some (f.pair g)

/-! ### Flattening into a buffer -/

/-- `f` flattened row-major (`linearizeRowMajor`) or column-major (`linearizeColMajor`) and shifted by `off` into a
buffer of `n` elements. -/
def flatten {r q : Rank} {S : Shape r} {D : Shape q} (col : Bool) (off n : Nat)
    (h : off + D.numel ≤ n) (f : Layout S D) : Layout S h(n) :=
  (Layout.contiguous1D off h).comp (if col then f.linearizeColMajor else f.linearizeRowMajor)

theorem injective_flatten {r q : Rank} {S : Shape r} {D : Shape q} (col : Bool) (off n : Nat)
    (h : off + D.numel ≤ n) {f : Layout S D} (hf : f.Injective) :
    (flatten col off n h f).Injective := by
  unfold flatten
  apply FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
  cases col
  · exact FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _) hf
  · exact FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.bijective_colMajorMap _).1 hf

theorem disjoint_flatten {r r' q : Rank} {S : Shape r} {S' : Shape r'} {D : Shape q} (col : Bool)
    (off n : Nat) (h : off + D.numel ≤ n) {f : Layout S D} {g : Layout S' D}
    (hfg : Disjoint f.range g.range) :
    Disjoint (flatten col off n h f).range (flatten col off n h g).range := by
  unfold flatten
  apply FinHTupleMap.Lemmas.disjoint_range_comp_of_injective _ (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
  cases col
  · exact FinHTupleMap.Lemmas.disjoint_range_linearize hfg
  · exact FinHTupleMap.Lemmas.disjoint_range_comp_of_injective hfg (FinHTupleMap.Lemmas.bijective_colMajorMap _).1

/-- The expected number of launches (see the module docstring): no axis of extent ≥ 2 merges. -/
def expectLaunches (ext : List Nat) : Nat :=
  if ext.any (· == 0) then 0
  else
    let ks := ext.filter (· ≥ 2)
    if ks.length > 4 then (ks.take (ks.length - 4)).foldl (· * ·) 1 else 1

/-! ### The generator -/

/-- A fixed-seed generator (64-bit LCG, high bits). -/
abbrev Rng := IO.Ref UInt64

def Rng.below (g : Rng) (k : Nat) : IO Nat := do
  let x ← g.modifyGet fun s =>
    let s' := s * 6364136223846793005 + 1442695040888963407
    (s' >>> 33, s')
  return if k == 0 then 0 else x.toNat % k

/-- `lo + [0, hi - lo]`. -/
def Rng.range (g : Rng) (lo hi : Nat) : IO Nat := do
  return lo + (← g.below (hi + 1 - lo))

def Rng.coin (g : Rng) : IO Bool := do
  return (← g.below 2) == 1

/-- `rank` axes with extents in `[eMin, eMax]` and space axes `N = 1 + 2e + pad`, `pad ≤ 1`. -/
def randAxes (g : Rng) (rank eMin eMax : Nat) : IO (Ax × List Ax) := do
  let mut axes : Array Ax := #[]
  for _ in [0:max rank 1] do
    let e ← g.range eMin eMax
    let pad ← g.below 2
    axes := axes.push { e, N := 1 + 2 * e + pad }
  return (axes[0]!, axes.toList.drop 1)

/-- Per-axis choices: `o ≤ 1`, `1 ≤ inc ≤ 2`; with `bcast`, some axes of a source broadcast. -/
def randChs (g : Rng) (rank : Nat) (bcast : Bool) : IO (List Ch) := do
  let mut cs : Array Ch := #[]
  for _ in [0:max rank 1] do
    let o ← g.below 2
    let inc ← g.range 1 2
    let bc ← if bcast then do
      let k ← g.below 4
      pure (if k == 0 then 1 else if k == 1 then 2 else 0)
    else pure 0
    cs := cs.push { o, inc, bc }
  -- at least one broadcast axis when asked for
  if bcast && cs.all (·.bc == 0) then cs := cs.set! 0 { cs[0]! with bc := 1 }
  return cs.toList

/-! ### Determinism -/

/-- Runs `act` twice (fresh operands each time): the downloaded bytes, padding included, agree. -/
def twice {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (tag : String) (act : IO (CLBuffer K)) :
    IO Unit := do
  let a ← act
  let b ← act
  check ((rawBytes a.toBuffer).data == (rawBytes b.toBuffer).data) s!"{tag}: two runs differ"

/-- A fresh exclusive device buffer of `b`, with its size. -/
def exclusive {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (b : Buffer K) (m : Nat)
    (f : (x : CLBuffer K) → x.size = m → CLBuffer K) : IO (CLBuffer K) := do
  let x ← inside CLBuffer.ofBuffer b
  if hx : x.size = m then
    let ref ← IO.mkRef (some (⟨x, hx⟩ : {x : CLBuffer K // x.size = m}))
    let r? ← ref.modifyGet fun o => (o.map fun x => f x.1 x.2, none)
    match r? with
    | some r => return r
    | none => throw (IO.userError "OpenCLTests.TensorTypeMatrix: buffer lost")
  else throw (IO.userError "OpenCLTests.TensorTypeMatrix: size")

/-! ### Cases -/

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]

/-- `copySlice` with the given layouts (all operand kinds, exact counters, against the host) and
the determinism check. -/
def copyRun (tag : String) (gen : Nat → K) {ns m : Nat} {r : Rank} {shape : Shape r}
    (srcMap : Layout shape h(ns)) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective)
    (launches : Nat) : IO Unit := do
  runLayouts tag gen srcMap dstMap hdst launches
  let srcB := mkBuffer gen ns 1000
  let dstB := mkBuffer gen m 0
  twice tag do
    let src ← inside CLBuffer.ofBuffer srcB
    if hs : src.size = ns then
      exclusive dstB m fun x hx => CLBuffer.copySlice src srcMap x dstMap hdst hs hx
    else throw (IO.userError s!"{tag}: size")

/-- A random `copySlice` of rank `rank` (extents in `[eMin, eMax]`), the source broadcasting when
`bcast`; flattened row- or column-major at random offsets. Returns the expected launch count. -/
def copyCase (g : Rng) (tag : String) (gen : Nat → K) (rank eMin eMax : Nat) (bcast : Bool) :
    IO Nat := do
  let (a, as) ← randAxes g rank eMin eMax
  let cs ← randChs g rank bcast
  let cd ← randChs g rank false
  let (colS, colD) := (← g.coin, ← g.coin)
  let (offS, offD, slS, slD) := (← g.below 5, ← g.below 5, ← g.below 3, ← g.below 3)
  let D := spc a as
  let nS := offS + D.numel + slS
  let nD := offD + D.numel + slD
  let some src := anyMap cs 0 a as | check false s!"{tag}: source layout" *> pure 0
  let some ⟨dst, hd⟩ := injMap cd 0 a as | check false s!"{tag}: destination layout" *> pure 0
  if hS : offS + D.numel ≤ nS then
  if hD : offD + D.numel ≤ nD then
    let L := expectLaunches (extents a as)
    copyRun (n := n) s!"{tag} {repr (extents a as)} col={colS},{colD}" gen (flatten colS offS nS hS src)
      (flatten colD offD nD hD dst) (injective_flatten colD offD nD hD hd) L
    return L
  else check false s!"{tag}: size" *> pure 0
  else check false s!"{tag}: size" *> pure 0

/-- The self operations on two disjoint layouts of one buffer: `copySliceSelf` both ways and
`swapSliceSelf` (or only `copySliceSelf` from `map` when `map` broadcasts), each with all operand
kinds, exact counters and against the host, and the determinism check. -/
def selfRun (tag : String) (gen : Nat → K) {m : Nat} {r : Rank} {shape : Shape r}
    (map map' : Layout shape h(m)) (hmap : Option (PLift map.Injective)) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) (launches : Nat) : IO Unit := do
  let dataB := mkBuffer gen m 0
  runSelf (n := n) (tag ++ " copy") gen m launches
    (fun x hx => CLBuffer.copySliceSelf x map map' hmap' h hx)
    (fun b => if hb : b.size = m then hostCopySliceSelf (n := n) b map map' hmap' h hb else b)
  twice (tag ++ " copy") (exclusive dataB m fun x hx => CLBuffer.copySliceSelf x map map' hmap' h hx)
  if let some ⟨hmap⟩ := hmap then
    runSelf (n := n) (tag ++ " swap") gen m launches
      (fun x hx => CLBuffer.swapSliceSelf x map map' hmap hmap' h hx)
      (fun b => if hb : b.size = m then hostSwapSliceSelf (n := n) b map map' hmap hmap' h hb else b)
    twice (tag ++ " swap")
      (exclusive dataB m fun x hx => CLBuffer.swapSliceSelf x map map' hmap hmap' h hx)
    runSelf (n := n) (tag ++ " copy reversed") gen m launches
      (fun x hx => CLBuffer.copySliceSelf x map' map hmap h.symm hx)
      (fun b => if hb : b.size = m then hostCopySliceSelf (n := n) b map' map hmap h.symm hb else b)

/-- A random pair of disjoint self layouts of rank `rank` + 1: `A` and `B` (random, `A` broadcasting
when `bcast`) paired with the points 0 and 1 of an axis of 2, interleaved (the point axis last) or
as two blocks (first), flattened the same way at one offset. Returns the expected launch count. -/
def selfCase (g : Rng) (tag : String) (gen : Nat → K) (rank eMin eMax : Nat) (bcast : Bool)
    (interleaved : Bool) : IO Nat := do
  let (a, as) ← randAxes g rank eMin eMax
  let cs ← randChs g rank bcast
  let cd ← randChs g rank false
  let col ← g.coin
  let (off, sl) := (← g.below 5, ← g.below 3)
  let D := spc a as
  let some ⟨B, hB⟩ := injMap cd 0 a as | check false s!"{tag}: layout" *> pure 0
  -- `A`: injective (with its proof) unless it broadcasts
  let A? : Option (Σ' A : Layout (shp a as) D, Option (PLift A.Injective)) :=
    if bcast then (anyMap cs 0 a as).map fun A => ⟨A, none⟩
    else (injMap cs 0 a as).map fun ⟨A, hA⟩ => ⟨A, some ⟨hA⟩⟩
  let some ⟨A, hA?⟩ := A? | check false s!"{tag}: layout" *> pure 0
  let L := expectLaunches (extents a as)
  let tag := s!"{tag} {repr (extents a as)} col={col}"
  let p0 := FinHTupleMap.point h(2) h(0)
  let p1 := FinHTupleMap.point h(2) h(1)
  if interleaved then
    let Dp := D.prod h(2)
    let nn := off + Dp.numel + sl
    if hn : off + Dp.numel ≤ nn then
      let hdis : Disjoint (A.pair p0).range (B.pair p1).range :=
        FinHTupleMap.Lemmas.disjoint_range_pair_right (FinHTupleMap.Lemmas.disjoint_range_point (by simp))
      selfRun (n := n) (tag ++ " interleaved") gen (flatten col off nn hn (A.pair p0))
        (flatten col off nn hn (B.pair p1))
        (hA?.map fun ⟨hA⟩ => PLift.up <| injective_flatten col off nn hn
          (FinHTupleMap.Lemmas.injective_of_pair hA (FinHTupleMap.Lemmas.injective_point h(2) h(0))))
        (injective_flatten col off nn hn
          (FinHTupleMap.Lemmas.injective_of_pair hB (FinHTupleMap.Lemmas.injective_point h(2) h(1))))
        (disjoint_flatten col off nn hn hdis) L
    else check false s!"{tag}: size"
  else
    let Dp := (h(2) : Shape .leaf).prod D
    let nn := off + Dp.numel + sl
    if hn : off + Dp.numel ≤ nn then
      let hdis : Disjoint (p0.pair A).range (p1.pair B).range :=
        FinHTupleMap.Lemmas.disjoint_range_pair_left (FinHTupleMap.Lemmas.disjoint_range_point (by simp))
      selfRun (n := n) (tag ++ " blocks") gen (flatten col off nn hn (p0.pair A))
        (flatten col off nn hn (p1.pair B))
        (hA?.map fun ⟨hA⟩ => PLift.up <| injective_flatten col off nn hn
          (FinHTupleMap.Lemmas.injective_of_pair (FinHTupleMap.Lemmas.injective_point h(2) h(0)) hA))
        (injective_flatten col off nn hn
          (FinHTupleMap.Lemmas.injective_of_pair (FinHTupleMap.Lemmas.injective_point h(2) h(1)) hB))
        (disjoint_flatten col off nn hn hdis) L
    else check false s!"{tag}: size"
  return L

/-- A random gather: `m` blocks of `width` from `n'` source blocks, random entries. -/
def gatherCase (g : Rng) (tag : String) (gen : Nat → K) (m n' width : Nat) : IO Unit := do
  let mut t : Buffer UInt64 := Buffer.emptyWithCapacity m
  for _ in [0:m] do
    t := t.push (← g.below n').toUInt64
  runGatherTable (n := n) s!"{tag} m={m} n'={n'} w={width}" gen m n' width t
  match OpenCLTests.TensorTypeKernels.lookupOf? m n' t with
  | some map =>
    let srcB := mkBuffer gen (n' * width) 1000
    twice s!"{tag} m={m} n'={n'} w={width}" do
      let src ← inside CLBuffer.ofBuffer srcB
      if hs : src.size = n' * width then
        inside (fun (p : {x : CLBuffer K // x.size = n' * width} × LookupMap m n') =>
          CLBuffer.copyGather p.1.1 p.2 p.1.2) (⟨src, hs⟩, map)
      else throw (IO.userError s!"{tag}: size")
  | none => check false s!"{tag}: invalid table"

/-! ### The matrix -/

/-- Every case for one element type. -/
def matrix (label : String) (gen : Nat → K) (seed : UInt64) : IO Unit := do
  let g : Rng ← IO.mkRef seed
  let t := fun (s : String) => s!"{label} {s}"
  let mut copies := 0
  let mut selfs := 0
  let mut loops : Array String := #[]
  -- `copySlice`: ranks 1–4 (offsets, strides, both flattenings), broadcast sources
  for rank in [1, 2, 3, 4] do
    let eMax := if rank == 1 then 40 else if rank == 2 then 9 else if rank == 3 then 5 else 4
    for _ in [0:3] do
      let L ← copyCase (n := n) g (t s!"copySlice rank {rank}") gen rank 1 eMax false
      check (L == 1) s!"{label}: rank {rank} copySlice expects one launch ({L})"
      copies := copies + 1
    for _ in [0:2] do
      let L ← copyCase (n := n) g (t s!"copySlice broadcast rank {rank}") gen rank 1 eMax true
      check (L == 1) s!"{label}: rank {rank} copySlice expects one launch ({L})"
      copies := copies + 1
  -- empty shapes (a zero extent) and `n = 0`
  for rank in [1, 2, 3] do
    let L ← copyCase (n := n) g (t s!"copySlice empty rank {rank}") gen rank 0 0 false
    check (L == 0) s!"{label}: empty copySlice expects no launch"
    copies := copies + 1
  copyRun (n := n) (t "copySlice n = 0") gen (Layout.contiguous1D (len := 0) (n := 0) 0 (by omega))
    (Layout.contiguous1D (n := 0) 0 (by omega)) (FinHTupleMap.Lemmas.injective_contiguous1D _ _) 0
  copies := copies + 1
  -- ranks 5 and 6 (every extent ≥ 2): the host loop
  for (rank, eMax) in [(5, 3), (6, 2)] do
    for bc in [false, true] do
      let L ← copyCase (n := n) g (t s!"copySlice host loop rank {rank} broadcast={bc}") gen rank 2 eMax bc
      check (L > 1) s!"{label}: rank {rank} copySlice expects the host loop ({L} launches)"
      copies := copies + 1
      loops := loops.push s!"copySlice rank {rank}: {L}"
  -- self copies and swaps: interleaved and blocks, ranks 1–4 (+ the point axis), broadcast sources
  for rank in [1, 2, 3, 4] do
    let eMax := if rank == 1 then 40 else if rank == 2 then 8 else if rank == 3 then 4 else 3
    for il in [true, false] do
      for bc in [false, true] do
        let L ← selfCase (n := n) g (t s!"self rank {rank} broadcast={bc}") gen rank 1 eMax bc il
        check (L == 1) s!"{label}: rank {rank} self expects one launch ({L})"
        selfs := selfs + 1
  let L ← selfCase (n := n) g (t "self empty") gen 2 0 0 false true
  check (L == 0) s!"{label}: empty self expects no launch"
  selfRun (n := n) (t "self n = 0") gen (Layout.contiguous1D (len := 0) (n := 0) 0 (by omega))
    (Layout.contiguous1D (len := 0) (n := 0) 0 (by omega)) (some ⟨FinHTupleMap.Lemmas.injective_contiguous1D _ _⟩)
    (FinHTupleMap.Lemmas.injective_contiguous1D _ _) (disjoint_contiguous1D 0 0 (by omega) (by omega) (by omega)) 0
  selfs := selfs + 2
  -- ranks 5 and 6 self layouts: the host loop
  for (rank, il) in [(5, true), (6, false)] do
    let L ← selfCase (n := n) g (t s!"self host loop rank {rank}") gen rank 2 2 false il
    check (L > 1) s!"{label}: rank {rank} self expects the host loop ({L} launches)"
    selfs := selfs + 1
    loops := loops.push s!"self rank {rank}: {L}"
  -- gathers: random tables, widths 1, 3, 16 and random, `m = 0`, `width = 0`, `n = 0`
  for width in [1, 3, 16] do
    gatherCase (n := n) g (t "gather") gen ((← g.range 1 300)) ((← g.range 1 50)) width
  gatherCase (n := n) g (t "gather") gen ((← g.range 1 200)) ((← g.range 1 30)) ((← g.range 2 20))
  gatherCase (n := n) g (t "gather") gen 0 ((← g.range 1 30)) 5
  gatherCase (n := n) g (t "gather") gen ((← g.range 1 30)) ((← g.range 1 30)) 0
  gatherCase (n := n) g (t "gather n = 0") gen 0 0 ((← g.range 0 7))
  IO.println s!"OpenCLTests.TensorTypeMatrix: {label}: {copies} copySlice layouts, {selfs} self layout \
    pairs, 7 gathers; host-loop launches {loops}"

/-! ### Element types -/

def genFloat32 (i : Nat) : Float32 :=
  match i % 11 with
  | 0 => -0.0
  | 1 => Float32.ofBits 0x7F800000
  | 2 => Float32.ofBits 0xFF800000
  | 3 => Float32.ofBits 0x7FC00000
  | 4 => Float32.ofBits 0x00000001
  | _ => Float32.ofNat i * 0.25 - 7.0

def genFloat (i : Nat) : Float :=
  match i % 11 with
  | 0 => -0.0
  | 1 => Float.ofBits 0x7FF0000000000000
  | 2 => Float.ofBits 0xFFF0000000000000
  | 3 => Float.ofBits 0x7FF8000000000000
  | 4 => Float.ofBits 0x0000000000000001
  | _ => Float.ofNat i * 0.37 - 100.0

def run : IO Unit := do
  matrix "UInt8" (fun i => (i * 37 + 11).toUInt8) 1
  matrix "UInt16" (fun i => (i * 4099 + 7).toUInt16) 2
  matrix "Float32" genFloat32 3
  matrix "Float" genFloat 4
  matrix "Complex64" (fun i => (⟨genFloat i, genFloat (i + 5)⟩ : Complex64)) 5
  matrix "Float32 × Int8 (8, padded)" (fun i => (genFloat32 i, Int8.ofInt ((i : Int) % 200 - 100))) 6
  matrix "Float32 × Float32 × Float32 (12)" (fun i => (genFloat32 i, genFloat32 (i + 3), genFloat32 (i + 7))) 7
  IO.println "OpenCLTests.TensorTypeMatrix: ok"

end OpenCLTests.TensorTypeMatrix
