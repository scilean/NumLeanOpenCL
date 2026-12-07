/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelOpsUtil
import NumLean.Kernel.Ring.TensorRingOps

/-!
# `TensorRingOps` written with the kernels, on the device

`tensorRingOpsByLanes` (`NumLean/Kernel/Ring/TensorRingOps.lean`) is NumLean's tensor algebra interface with
every method an operation of `NumLean/Kernel/Ops/`: launches of library kernels. It is used here **as a term**,
not as an instance (this project has its own instance `TensorRingOps` for device buffers), at the host scalar
(`R := K`: the launches are interpreted) and at the device scalar (`R := CL K`: the launches run on the device),
for `K = Float32` and `K = Float64`.

For `tensorSum`, `tensorDot`, `tensorAxpy`, `tensorScal`, `tensorMul`, `tensorGemv`, `tensorGemvNew`, `tensorGer`,
`tensorGemm` and `tensorGemmNew`, on small sizes, through row-major and column-major layouts:

* with rounding data, the device against the host, **bit for bit**;
* with small integers (the arithmetic is exact), the device also against NumLean's generic `TensorRingOps` on host
  tensors, bit for bit.

`tensorAxpySelf` is not run (it takes a proof that two layouts into one buffer are disjoint). The zero tensors
the methods store into are made by `Tensor.ofFn` (`zeros`), which on device tensors is one push per element: the
sizes are small.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil OpenCLTests.KernelOpsUtil

namespace OpenCLTests.KernelRing

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
  [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt] [SmallTensorOps KCL KCLt]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]
  [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]

/-- The methods on vectors over a shape: `tensorSum`, `tensorDot`, `tensorAxpy`, `tensorScal`, `tensorMul`. -/
def vectors (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]
    {q : Rank} (shape : Shape q) (name : String) : IO Unit := do
  let TH : TensorRingOps (Buffer K) K := tensorRingOpsByLanes
  let TD : TensorRingOps (CLBuffer K) KCL := tensorRingOpsByLanes
  let tag := s!"Ring {TestReal.name K} {name}"
  let N := shape.numel
  let row : Layout shape h(N) := Layout.rowMajor shape
  let col : Layout shape h(N) := Layout.colMajor shape
  let hrow : row.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  let hcol : col.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap _).1
  let cmp (what : String) (host dev : Array K) (generic : Option (Array K)) : IO Unit := do
    check (mism host dev == 0)
      s!"{tag}: {what}: device differs from host: {mism host dev} of {host.size} ({firstDiff host dev})"
    match generic with
    | some gen =>
      check (mism gen dev == 0)
        s!"{tag}: {what}: device differs from NumLean's generic TensorRingOps on exact data ({firstDiff gen dev})"
    | none => pure ()
  for (x, y, a, exact) in [(vec N (g K 51), vec N (g K 52), TestReal.ofFloat 0.731, false),
      ((ivec N 7 3 13 6 : Tensor K (Fin N)), (ivec N 5 1 7 3 : Tensor K (Fin N)), (TestReal.ofFloat 2 : K), true)] do
    let ex := if exact then "exact data" else "rounding data"
    let xd : Tensor KCL (Fin N) ← up x
    let yd : Tensor KCL (Fin N) ← up y
    let ad : KCL := OpenCLType.toDevice a
    let opt (v : Array K) : Option (Array K) := if exact then some v else none
    let one (xmap ymap : Layout shape h(N)) (hy : ymap.Injective) (lname : String) : IO Unit := do
      let w := s!"{ex}, {lname}"
      cmp s!"tensorSum, {w}" #[TH.tensorSum x xmap] #[OpenCLType.toHost (TD.tensorSum xd xmap)]
        (opt #[TensorRingOps.tensorSum x xmap])
      cmp s!"tensorDot, {w}" #[TH.tensorDot x xmap y ymap] #[OpenCLType.toHost (TD.tensorDot xd xmap yd ymap)]
        (opt #[TensorRingOps.tensorDot x xmap y ymap])
      cmp s!"tensorAxpy, {w}" (TH.tensorAxpy a x xmap y ymap hy).data.toArray (down (TD.tensorAxpy ad xd xmap yd ymap hy))
        (opt (TensorRingOps.tensorAxpy a x xmap y ymap hy).data.toArray)
      cmp s!"tensorScal, {w}" (TH.tensorScal a y ymap hy).data.toArray (down (TD.tensorScal ad yd ymap hy))
        (opt (TensorRingOps.tensorScal a y ymap hy).data.toArray)
      cmp s!"tensorMul, {w}" (TH.tensorMul x xmap y ymap hy).data.toArray (down (TD.tensorMul xd xmap yd ymap hy))
        (opt (TensorRingOps.tensorMul x xmap y ymap hy).data.toArray)
    one row row hrow "row/row"
    one col row hrow "col/row"
    one row col hcol "row/col"
  IO.println s!"Kernel: {tag}: tensorSum, tensorDot, tensorAxpy, tensorScal, tensorMul of tensorRingOpsByLanes: \
    device = host bit for bit (row- and column-major layouts), = NumLean's generic TensorRingOps on exact data"

/-- The methods on a matrix and vectors: `tensorGemv`, `tensorGemvNew`, `tensorGer`. -/
def matVec (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]
    {rr rc : Rank} (rows : Shape rr) (cols : Shape rc) (name : String) : IO Unit := do
  let TH : TensorRingOps (Buffer K) K := tensorRingOpsByLanes
  let TD : TensorRingOps (CLBuffer K) KCL := tensorRingOpsByLanes
  let tag := s!"Ring {TestReal.name K} {name}"
  let xn := cols.numel
  let yn := rows.numel
  let an := (rows.prod cols).numel
  let cmp (what : String) (host dev : Array K) (generic : Option (Array K)) : IO Unit := do
    check (mism host dev == 0)
      s!"{tag}: {what}: device differs from host: {mism host dev} of {host.size} ({firstDiff host dev})"
    match generic with
    | some gen =>
      check (mism gen dev == 0)
        s!"{tag}: {what}: device differs from NumLean's generic TensorRingOps on exact data ({firstDiff gen dev})"
    | none => pure ()
  for (A, x, y, a, exact) in [(vec an (g K 53), vec xn (g K 54), vec yn (g K 55), TestReal.ofFloat 0.731, false),
      ((ivec an 3 2 7 3 : Tensor K (Fin an)), (ivec xn 7 3 13 6 : Tensor K (Fin xn)),
        (ivec yn 5 1 11 5 : Tensor K (Fin yn)), (TestReal.ofFloat 2 : K), true)] do
    let ex := if exact then "exact data" else "rounding data"
    let Ad : Tensor KCL (Fin an) ← up A
    let xd : Tensor KCL (Fin xn) ← up x
    let yd : Tensor KCL (Fin yn) ← up y
    let ad : KCL := OpenCLType.toDevice a
    let opt (v : Array K) : Option (Array K) := if exact then some v else none
    let one (amap : Layout (rows.prod cols) h(an)) (hA : amap.Injective) (xmap : Layout cols h(xn))
        (ymap : Layout rows h(yn)) (hy : ymap.Injective) (beta : Option K) (lname : String) : IO Unit := do
      let w := s!"{ex}, {lname}"
      let betaD : Option KCL := beta.map OpenCLType.toDevice
      cmp s!"tensorGemv, {w}" (TH.tensorGemv false a beta A amap x xmap y ymap hy).data.toArray
        (down (TD.tensorGemv false ad betaD Ad amap xd xmap yd ymap hy))
        (opt (TensorRingOps.tensorGemv false a beta A amap x xmap y ymap hy).data.toArray)
      cmp s!"tensorGemvNew, {w}" (TH.tensorGemvNew false a A amap x xmap).data.toArray
        (down (TD.tensorGemvNew false ad Ad amap xd xmap))
        (opt (TensorRingOps.tensorGemvNew false a A amap x xmap).data.toArray)
      cmp s!"tensorGer, {w}" (TH.tensorGer a y ymap x xmap A amap hA).data.toArray
        (down (TD.tensorGer ad yd ymap xd xmap Ad amap hA))
        (opt (TensorRingOps.tensorGer a y ymap x xmap A amap hA).data.toArray)
    one (Layout.rowMajor _) (FinHTupleMap.Lemmas.injective_rowMajorMap _) (Layout.rowMajor _) (Layout.rowMajor _)
      (FinHTupleMap.Lemmas.injective_rowMajorMap _) none "row-major, no beta"
    one (Layout.colMajor _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1 (Layout.colMajor _) (Layout.colMajor _)
      (FinHTupleMap.Lemmas.bijective_colMajorMap _).1 (some (TestReal.ofFloat 3)) "column-major, beta"
  IO.println s!"Kernel: {tag}: tensorGemv (with and without beta), tensorGemvNew, tensorGer of \
    tensorRingOpsByLanes: device = host bit for bit (row- and column-major layouts), = NumLean's generic \
    TensorRingOps on exact data"

/-- The methods on matrices: `tensorGemm`, `tensorGemmNew`. -/
def matMat (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]
    {rb ri rj rk : Rank} (bs : Shape rb) (is : Shape ri) (js : Shape rj) (ks : Shape rk) (name : String) :
    IO Unit := do
  let TH : TensorRingOps (Buffer K) K := tensorRingOpsByLanes
  let TD : TensorRingOps (CLBuffer K) KCL := tensorRingOpsByLanes
  let tag := s!"Ring {TestReal.name K} {name}"
  let an := (bs.prod (is.prod ks)).numel
  let bn := (bs.prod (ks.prod js)).numel
  let cn := (bs.prod (is.prod js)).numel
  let cmp (what : String) (host dev : Array K) (generic : Option (Array K)) : IO Unit := do
    check (mism host dev == 0)
      s!"{tag}: {what}: device differs from host: {mism host dev} of {host.size} ({firstDiff host dev})"
    match generic with
    | some gen =>
      check (mism gen dev == 0)
        s!"{tag}: {what}: device differs from NumLean's generic TensorRingOps on exact data ({firstDiff gen dev})"
    | none => pure ()
  for (A, B, C, a, exact) in [(vec an (g K 56), vec bn (g K 57), vec cn (g K 58), TestReal.ofFloat 0.731, false),
      ((ivec an 7 3 13 6 : Tensor K (Fin an)), (ivec bn 5 1 11 5 : Tensor K (Fin bn)),
        (ivec cn 3 2 7 3 : Tensor K (Fin cn)), (TestReal.ofFloat 2 : K), true)] do
    let ex := if exact then "exact data" else "rounding data"
    let Ad : Tensor KCL (Fin an) ← up A
    let Bd : Tensor KCL (Fin bn) ← up B
    let Cd : Tensor KCL (Fin cn) ← up C
    let ad : KCL := OpenCLType.toDevice a
    let opt (v : Array K) : Option (Array K) := if exact then some v else none
    let one (amap : Layout (bs.prod (is.prod ks)) h(an)) (bmap : Layout (bs.prod (ks.prod js)) h(bn))
        (cmap : Layout (bs.prod (is.prod js)) h(cn)) (hc : cmap.Injective) (beta : Option K) (lname : String) :
        IO Unit := do
      let w := s!"{ex}, {lname}"
      let betaD : Option KCL := beta.map OpenCLType.toDevice
      cmp s!"tensorGemm, {w}" (TH.tensorGemm false false a beta A amap B bmap C cmap hc).data.toArray
        (down (TD.tensorGemm false false ad betaD Ad amap Bd bmap Cd cmap hc))
        (opt (TensorRingOps.tensorGemm false false a beta A amap B bmap C cmap hc).data.toArray)
      cmp s!"tensorGemmNew, {w}" (TH.tensorGemmNew false false a A amap B bmap).data.toArray
        (down (TD.tensorGemmNew false false ad Ad amap Bd bmap))
        (opt (TensorRingOps.tensorGemmNew false false a A amap B bmap).data.toArray)
    one (Layout.rowMajor _) (Layout.rowMajor _) (Layout.rowMajor _) (FinHTupleMap.Lemmas.injective_rowMajorMap _) none
      "row-major, no beta"
    one (Layout.colMajor _) (Layout.rowMajor _) (Layout.colMajor _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1
      (some (TestReal.ofFloat (-2))) "A and C column-major, beta"
  IO.println s!"Kernel: {tag}: tensorGemm (with and without beta), tensorGemmNew of tensorRingOpsByLanes: device = \
    host bit for bit (row- and column-major layouts), = NumLean's generic TensorRingOps on exact data"

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K] : IO Unit := do
  vectors K h(300) "h(300)"
  vectors K h(4, 5) "h(4, 5)"
  vectors K h(2, 3, 4) "h(2, 3, 4)"
  matVec K h(5) h(7) "5 x 7"
  matVec K h(3, 4) h(5, 2) "(3, 4) x (5, 2)"
  matMat K h(1) h(3) h(5) h(4) "1 x (3 x 4) (4 x 5)"
  matMat K h(2) h(3) h(5) h(4) "2 x (3 x 4) (4 x 5)"
  matMat K h(2, 2) h(2, 3) h(5) h(2, 2) "(2, 2) x ((2, 3) x (2, 2)) ((2, 2) x 5)"

end

/-- The checks at both precisions. **Every launch of generated code that the methods make on the device runs the
code without bounds tests**: the launches of `NumLean/Kernel/Ops/` are inside their buffers and NumLean's test
(`Kernel.launchInBounds`, `Kernel.deviceAllIn`) accepts each of them (the flag `all_in` of a per-element kernel,
the entry `kmain_in` of the lane kernels and of the products). -/
def run : IO Unit := do
  let ((), gen, unchecked) ← countGenerated do
    launches Float32
    if ← hasFp64 then launches Float64
    else IO.println "Kernel: Float64 skipped (the device has no double precision)"
  check (gen > 0 && unchecked == gen)
    s!"Ring: {gen} launches of generated code, of which {unchecked} without bounds tests: every launch of Ops \
      must be accepted by Kernel.deviceAllIn"
  IO.println s!"Kernel: Ring: {gen} launches of generated code by the methods of tensorRingOpsByLanes, all of \
    them without bounds tests (Kernel.deviceAllIn)"

end OpenCLTests.KernelRing
