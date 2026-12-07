/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTypeKernels
import OpenCLTests.TensorTypeMatrix

/-!
# The `TensorType` instances of the device scalars on random layouts

The instances of `Kernel/Copy.lean` (kernels of NumLean's language) for `Float32`, `Float64`, `Complex32` and
`Complex64`, through `TensorType.*` on device tensors, on the random layouts of `OpenCLTests.TensorTypeMatrix`
(ranks 1–4 and the ranks 5 and 6 that a launch splits, offsets, strides, both flattenings, broadcast sources,
interleaved and block self layouts, empty shapes), and random gathers (widths 0, 1, 3, 16, `m = 0`). Every result is
compared bit for bit (`sameElems`: NaN payloads, signed zeros and subnormals included) with NumLean's host
`TensorType` on `Buffer K`, the generic loops of the specification.
-/

open NumLean Tensor

namespace OpenCLTests.TensorTypeLanguage

open OpenCLTests.CLBuffer (inside sameElems)
open OpenCLTests.TensorTypeMatrix (Ax Ch shp spc extents injMap anyMap flatten injective_flatten disjoint_flatten
  Rng Rng.below Rng.range Rng.coin randAxes randChs genFloat32 genFloat)

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.TensorTypeLanguage: {msg}")

section Cases

variable {K KCL : Type} {n : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TensorType (CLBuffer K) (K := KCL)]

/-- The host tensor of `N` elements `gen (seed + i)`. -/
def hostTensor (gen : Nat → K) (N seed : Nat) : Tensor K (Fin N) :=
  Tensor.ofFn fun i => gen (seed + i.val)

/-- `copySlice` on the device against the host. -/
def copyRun (tag : String) (gen : Nat → K) {ns m : Nat} {r : Rank} {shape : Shape r}
    (srcMap : Layout shape h(ns)) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) : IO Unit := do
  let srcH := hostTensor gen ns 1000
  let dstH := hostTensor gen m 0
  let expected := (TensorType.copySlice (Ks := Buffer K) srcH srcMap dstH dstMap hdst).data
  let srcD : (CL K)^[ns] ← inside Tensor.ofHost srcH
  let dstD : (CL K)^[m] ← inside Tensor.ofHost dstH
  let res ← inside (fun x => TensorType.copySlice (Ks := CLBuffer K) srcD srcMap x dstMap hdst) dstD
  check (sameElems res.data.toBuffer expected) s!"{tag}: copySlice differs from the host"

/-- `copySliceSelf` both ways and `swapSliceSelf` (when `map` is injective) on the device against the host. -/
def selfRun (tag : String) (gen : Nat → K) {m : Nat} {r : Rank} {shape : Shape r}
    (map map' : Layout shape h(m)) (hmap : Option (PLift map.Injective)) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) : IO Unit := do
  let dataH := hostTensor gen m 0
  let dev : IO ((CL K)^[m]) := inside Tensor.ofHost dataH
  let expC := (TensorType.copySliceSelf (Ks := Buffer K) dataH map map' hmap' h).data
  let res ← inside (fun x => TensorType.copySliceSelf (Ks := CLBuffer K) x map map' hmap' h) (← dev)
  check (sameElems res.data.toBuffer expC) s!"{tag}: copySliceSelf differs from the host"
  if let some ⟨hmap⟩ := hmap then
    let expS := (TensorType.swapSliceSelf (Ks := Buffer K) dataH map map' hmap hmap' h).data
    let res ← inside (fun x => TensorType.swapSliceSelf (Ks := CLBuffer K) x map map' hmap hmap' h) (← dev)
    check (sameElems res.data.toBuffer expS) s!"{tag}: swapSliceSelf differs from the host"
    let expR := (TensorType.copySliceSelf (Ks := Buffer K) dataH map' map hmap h.symm).data
    let res ← inside (fun x => TensorType.copySliceSelf (Ks := CLBuffer K) x map' map hmap h.symm) (← dev)
    check (sameElems res.data.toBuffer expR) s!"{tag}: copySliceSelf reversed differs from the host"

/-- A random `copySlice` of rank `rank`, as `OpenCLTests.TensorTypeMatrix.copyCase`. -/
def copyCase (g : Rng) (tag : String) (gen : Nat → K) (rank eMin eMax : Nat) (bcast : Bool) : IO Unit := do
  let (a, as) ← randAxes g rank eMin eMax
  let cs ← randChs g rank bcast
  let cd ← randChs g rank false
  let (colS, colD) := (← g.coin, ← g.coin)
  let (offS, offD, slS, slD) := (← g.below 5, ← g.below 5, ← g.below 3, ← g.below 3)
  let D := spc a as
  let nS := offS + D.numel + slS
  let nD := offD + D.numel + slD
  let some src := anyMap cs 0 a as | check false s!"{tag}: source layout"
  let some ⟨dst, hd⟩ := injMap cd 0 a as | check false s!"{tag}: destination layout"
  if hS : offS + D.numel ≤ nS then
  if hD : offD + D.numel ≤ nD then
    copyRun (KCL := KCL) s!"{tag} {repr (extents a as)} col={colS},{colD}" gen (flatten colS offS nS hS src)
      (flatten colD offD nD hD dst) (injective_flatten colD offD nD hD hd)
  else check false s!"{tag}: size"
  else check false s!"{tag}: size"

/-- A random pair of disjoint self layouts, as `OpenCLTests.TensorTypeMatrix.selfCase`. -/
def selfCase (g : Rng) (tag : String) (gen : Nat → K) (rank eMin eMax : Nat) (bcast interleaved : Bool) :
    IO Unit := do
  let (a, as) ← randAxes g rank eMin eMax
  let cs ← randChs g rank bcast
  let cd ← randChs g rank false
  let col ← g.coin
  let (off, sl) := (← g.below 5, ← g.below 3)
  let D := spc a as
  let some ⟨B, hB⟩ := injMap cd 0 a as | check false s!"{tag}: layout"
  let A? : Option (Σ' A : Layout (shp a as) D, Option (PLift A.Injective)) :=
    if bcast then (anyMap cs 0 a as).map fun A => ⟨A, none⟩
    else (injMap cs 0 a as).map fun ⟨A, hA⟩ => ⟨A, some ⟨hA⟩⟩
  let some ⟨A, hA?⟩ := A? | check false s!"{tag}: layout"
  let tag := s!"{tag} {repr (extents a as)} col={col}"
  let p0 := FinHTupleMap.point h(2) h(0)
  let p1 := FinHTupleMap.point h(2) h(1)
  if interleaved then
    let Dp := D.prod h(2)
    let nn := off + Dp.numel + sl
    if hn : off + Dp.numel ≤ nn then
      let hdis : Disjoint (A.pair p0).range (B.pair p1).range :=
        FinHTupleMap.Lemmas.disjoint_range_pair_right (FinHTupleMap.Lemmas.disjoint_range_point (by simp))
      selfRun (KCL := KCL) (tag ++ " interleaved") gen (flatten col off nn hn (A.pair p0))
        (flatten col off nn hn (B.pair p1))
        (hA?.map fun ⟨hA⟩ => PLift.up <| injective_flatten col off nn hn
          (FinHTupleMap.Lemmas.injective_of_pair hA (FinHTupleMap.Lemmas.injective_point h(2) h(0))))
        (injective_flatten col off nn hn
          (FinHTupleMap.Lemmas.injective_of_pair hB (FinHTupleMap.Lemmas.injective_point h(2) h(1))))
        (disjoint_flatten col off nn hn hdis)
    else check false s!"{tag}: size"
  else
    let Dp := (h(2) : Shape .leaf).prod D
    let nn := off + Dp.numel + sl
    if hn : off + Dp.numel ≤ nn then
      let hdis : Disjoint (p0.pair A).range (p1.pair B).range :=
        FinHTupleMap.Lemmas.disjoint_range_pair_left (FinHTupleMap.Lemmas.disjoint_range_point (by simp))
      selfRun (KCL := KCL) (tag ++ " blocks") gen (flatten col off nn hn (p0.pair A))
        (flatten col off nn hn (p1.pair B))
        (hA?.map fun ⟨hA⟩ => PLift.up <| injective_flatten col off nn hn
          (FinHTupleMap.Lemmas.injective_of_pair (FinHTupleMap.Lemmas.injective_point h(2) h(0)) hA))
        (injective_flatten col off nn hn
          (FinHTupleMap.Lemmas.injective_of_pair (FinHTupleMap.Lemmas.injective_point h(2) h(1)) hB))
        (disjoint_flatten col off nn hn hdis)
    else check false s!"{tag}: size"

/-- A random gather: `m` blocks of `width` from `n'` source blocks. -/
def gatherCase (g : Rng) (tag : String) (gen : Nat → K) (m n' width : Nat) : IO Unit := do
  let mut t : Buffer UInt64 := Buffer.emptyWithCapacity m
  for _ in [0:m] do
    t := t.push (← g.below n').toUInt64
  let some map := OpenCLTests.TensorTypeKernels.lookupOf? m n' t | check false s!"{tag}: invalid table"
  let srcH := hostTensor gen (n' * width) 1000
  let expected := (TensorType.copyGather (Ks := Buffer K) (width := width) srcH map).data
  let srcD : (CL K)^[(n' * width)] ← inside Tensor.ofHost srcH
  let res ← inside (fun x => TensorType.copyGather (Ks := CLBuffer K) (width := width) x map) srcD
  check (sameElems res.data.toBuffer expected) s!"{tag} m={m} n'={n'} w={width}: copyGather differs from the host"

/-- Every case for one element type. -/
def matrix (label : String) (gen : Nat → K) (seed : UInt64) : IO Unit := do
  let g : Rng ← IO.mkRef seed
  let t := fun (s : String) => s!"{label} {s}"
  for rank in [1, 2, 3, 4] do
    let eMax := if rank == 1 then 40 else if rank == 2 then 9 else if rank == 3 then 5 else 4
    for _ in [0:3] do copyCase (KCL := KCL) g (t s!"copySlice rank {rank}") gen rank 1 eMax false
    for _ in [0:2] do copyCase (KCL := KCL) g (t s!"copySlice broadcast rank {rank}") gen rank 1 eMax true
  for rank in [1, 2, 3] do copyCase (KCL := KCL) g (t s!"copySlice empty rank {rank}") gen rank 0 0 false
  for (rank, eMax) in [(5, 3), (6, 2)] do
    for bc in [false, true] do
      copyCase (KCL := KCL) g (t s!"copySlice rank {rank} broadcast={bc}") gen rank 2 eMax bc
  for rank in [1, 2, 3, 4] do
    let eMax := if rank == 1 then 40 else if rank == 2 then 8 else if rank == 3 then 4 else 3
    for il in [true, false] do
      for bc in [false, true] do
        selfCase (KCL := KCL) g (t s!"self rank {rank} broadcast={bc}") gen rank 1 eMax bc il
  selfCase (KCL := KCL) g (t "self empty") gen 2 0 0 false true
  for (rank, il) in [(5, true), (6, false)] do
    selfCase (KCL := KCL) g (t s!"self rank {rank}") gen rank 2 2 false il
  for width in [1, 3, 16] do
    gatherCase (KCL := KCL) g (t "gather") gen ((← g.range 1 300)) ((← g.range 1 50)) width
  gatherCase (KCL := KCL) g (t "gather") gen ((← g.range 1 200)) ((← g.range 1 30)) ((← g.range 2 20))
  gatherCase (KCL := KCL) g (t "gather") gen 0 ((← g.range 1 30)) 5
  gatherCase (KCL := KCL) g (t "gather") gen ((← g.range 1 30)) ((← g.range 1 30)) 0

end Cases

def run : IO Unit := do
  matrix (KCL := CLFloat32) "Float32" genFloat32 3
  matrix (KCL := CLFloat64) "Float64" genFloat 4
  matrix (KCL := CLComplex32) "Complex32" (fun i => (⟨genFloat32 i, genFloat32 (i + 5)⟩ : Complex32)) 5
  matrix (KCL := CLComplex64) "Complex64" (fun i => (⟨genFloat i, genFloat (i + 5)⟩ : Complex64)) 6
  IO.println "OpenCLTests.TensorTypeLanguage: ok"

end OpenCLTests.TensorTypeLanguage
