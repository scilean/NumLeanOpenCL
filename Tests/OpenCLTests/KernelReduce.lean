/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelOpsUtil
import OpenCLTests.KernelExamplesLib

/-!
# The sum and the dot product as work-group programs, on the device

The device half of NumLean's `Tests/Kernel/Lib/Reduce.lean` and `Tests/Kernel/Ops/ReduceRank.lean`. The kernels
are library kernels (`NumLean/Kernel/Lib/Reduce.lean`, `ReduceN.lean`, `ReduceRun.lean`, `Ops/Reduce.lean`) and
`dotLanes8` (NumLean's `Tests/Kernel/Lib/Examples/Reduce.lean`, copied to `KernelExamplesLib.lean` with the value
of a lane, `laneDot`). At `Float32` and `Float64`, **bit for bit**:

* one launch of `sumLanes8`, `dotLanes8` (the partial sums of `G` groups of 256 lanes, a halving tree in shared
  memory) on device tensors against the interpreter on host tensors, for lengths that are no multiple of the
  number of lanes and for a length below it;
* one launch of `sumLanesN8 r`, `dotLanesN8 r` (the same through layouts over `r` normalised axes) for shapes of
  ranks 1 to 5, through the row-major and the column-major layout;
* the instance: `sumT` (`sumPartials 1 (sumPartials G …)`: two launches through `Kernel.run` with the proofs of
  independence) and `Ops.dotByLanes` (through the row-major layout: the partial products of `dotLanesN8`, then
  their sum by `sumPartials 1`; one launch for one group) on device tensors against the same functions on host
  tensors and against the value the theorems state, the halving tree (`Reduce.tree`) over the lane sums
  (`Reduce.laneSum`, `laneDot`) evaluated in plain Lean; `sumPartials` and `Ops.dotPartialsByLanes` likewise; with
  the launch counters (1 launch per partial, 2 per sum, 0 syncs, nothing uploaded, and no fill: the compiled
  `sumPartials`, `sumT` and the `…ByLanes` operations are launches into fresh outputs, `Kernel.runNew`, which this
  driver leaves uninitialised for a reduction over lanes; the allocations, one per fresh output, are asserted in
  `runStrict`);
* the instance: `Ops.sumByLanes`, `Ops.dotByLanes` over the shapes, device against host, and on small integers
  (every sum is exact) both against NumLean's `tensorSum` and `tensorDot`.
-/

open NumLean NumLean.KernelLang NumLean.KernelLang.Ops NumLean.Tensor
open OpenCLTests.KernelUtil OpenCLTests.KernelOpsUtil OpenCLTests.KernelExamplesLib

namespace OpenCLTests.KernelReduce

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The sum of `x`** by two launches of `sumLanes8`: the partial sums of `G` groups, then their sum by one group
(NumLean's former `sumT`, `Lib/ReduceRun.lean`). -/
def sumT (G : Nat) {n : Nat} (x : R^[n]) (zero : R^[G]) (zero1 : R^[1]) : R^[1] :=
  sumPartials 1 (sumPartials G x zero) zero1

end

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
  [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt] [SmallTensorOps KCL KCLt]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]
  [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]

/-- The value the theorems state for the partial sums of `G` groups: for every group the tree over its lane
sums. -/
def partSpec (G : Nat) (xs : Array K) : Array K :=
  let n := xs.size
  let xv : BufView K .real := { size := n, get := fun j => xs.getD j 0 }
  Array.ofFn fun (g : Fin G) =>
    Reduce.tree 8 (fun v => Reduce.laneSum xv (n : Int) ((G * 2 ^ 8 : Nat) : Int) ((g.val : Int) * 2 ^ 8 + (v : Int))) 8 0

/-- The value the theorems state for the partial dot products of `G` groups. -/
def partDotSpec (G : Nat) (xs ys : Array K) : Array K :=
  let n := xs.size
  let xv : BufView K .real := { size := n, get := fun j => xs.getD j 0 }
  let yv : BufView K .real := { size := n, get := fun j => ys.getD j 0 }
  Array.ofFn fun (g : Fin G) =>
    Reduce.tree 8 (fun v => laneDot xv yv (n : Int) ((G * 2 ^ 8 : Nat) : Int) ((g.val : Int) * 2 ^ 8 + (v : Int))) 8 0

/-- The value the theorems state for the two launches of a sum: the tree over the partial sums of the groups,
each the tree over its lane sums. -/
def sumSpec (G : Nat) (xs : Array K) : K := (partSpec 1 (partSpec G xs)).getD 0 0

/-- The value the theorems state for `dotByLanes G`: for one group its tree of the lane products (one launch), else
the tree over the partial dot products of the groups. -/
def dotSpec (G : Nat) (xs ys : Array K) : K :=
  if G = 1 then (partDotSpec 1 xs ys).getD 0 0 else (partSpec 1 (partDotSpec G xs ys)).getD 0 0

/-- One launch of `sumLanes8` and of `dotLanes8` over `G` groups, device against host. -/
def lanes (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] (n G : Nat) : IO Unit := do
  let x : Tensor K (Fin n) := vec n (g K 11)
  let y : Tensor K (Fin n) := vec n (g K 12)
  checkLaunch s!"sumLanes8 n={n}" sumLanes8 ((n : Int), (((G * 2 ^ 8 : Nat) : Int), ())) (↑x, ()) [G] (zeros K G)
    (.code .i32)
  checkLaunch s!"dotLanes8 n={n}" dotLanes8 ((n : Int), (((G * 2 ^ 8 : Nat) : Int), ())) (↑x, ↑y, ()) [G] (zeros K G)
    (.code .i32)

/-- `sumT`, `dotByLanes`, `sumPartials`, `dotPartialsByLanes` through the instance: on device tensors against host tensors
(when `host`: the interpreter is slow) and against the tree of the lane sums, with the counters. -/
def trees (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] (n G : Nat) (host : Bool) (strict : Bool := false) : IO Unit := do
  let tag := s!"Reduce {TestReal.name K} n={n} G={G}"
  let xh : Tensor K (Fin n) := vec n (g K 13)
  let yh : Tensor K (Fin n) := vec n (g K 14)
  let dl (t : Tensor KCL (Fin G)) : Array K := (Tensor.toHost t : Tensor K (Fin G)).data.toArray
  let d1 (t : Tensor KCL (Fin 1)) : Array K := (Tensor.toHost t : Tensor K (Fin 1)).data.toArray
  let xd : Tensor KCL (Fin n) ← up xh
  let yd : Tensor KCL (Fin n) ← up yh
  let row : Layout h(n) h(n) := Layout.rowMajor h(n)
  -- the partial sums: one launch each
  let (pD, c) ← counted (fun (z : Tensor KCL (Fin G)) => sumPartials G xd z) (← zd G)
  checkCounts strict s!"{tag}: sumPartials" c 1 1
  let pS := partSpec G xh.data.toArray
  check (mism pS (dl pD) == 0) s!"{tag}: sumPartials: device differs from the trees of the lane sums ({firstDiff pS (dl pD)})"
  let (qD, c) ← counted (fun (x : Tensor KCL (Fin n)) => dotPartialsByLanes G x row yd row) xd
  checkCounts strict s!"{tag}: dotPartialsByLanes" c 1 1
  let qS := partDotSpec G xh.data.toArray yh.data.toArray
  check (mism qS (dl qD) == 0)
    s!"{tag}: dotPartialsByLanes: device differs from the trees of the lane products ({firstDiff qS (dl qD)})"
  -- the sum and the dot product: two launches each
  let (sD, c) ← counted2 (fun (z : Tensor KCL (Fin G)) (z1 : Tensor KCL (Fin 1)) => sumT G xd z z1)
    (← zd G) (← zd 1)
  checkCounts strict s!"{tag}: sumT" c 2 2
  -- `dotByLanes`: one launch for one group
  let nd := if G = 1 then 1 else 2
  let (dD, c) ← counted (fun (x : Tensor KCL (Fin n)) => dotByLanes G x row yd row) xd
  checkCounts strict s!"{tag}: dotByLanes" c nd nd
  let sS := sumSpec G xh.data.toArray
  let dS := dotSpec G xh.data.toArray yh.data.toArray
  check (mism #[sS] (d1 sD) == 0) s!"{tag}: sumT: device differs from the tree of the lane sums ({firstDiff #[sS] (d1 sD)})"
  check (mism #[dS] (d1 dD) == 0)
    s!"{tag}: dotByLanes: device differs from the tree of the lane products ({firstDiff #[dS] (d1 dD)})"
  if host then
    let sH := (sumT G xh (zeros K G) (zeros K 1)).data.toArray
    let dH := (dotByLanes G xh row yh row).data.toArray
    check (mism sH (d1 sD) == 0) s!"{tag}: sumT: device differs from host ({firstDiff sH (d1 sD)})"
    check (mism dH (d1 dD) == 0) s!"{tag}: dotByLanes: device differs from host ({firstDiff dH (d1 dD)})"
  IO.println (s!"Kernel: {tag}: sumPartials, dotPartialsByLanes, sumT, dotByLanes on the device = the tree of the \
    lane sums" ++ (if host then " = the host" else "") ++
    ", bit for bit; 1 launch per partial, 2 per sum (dotByLanes: 1 for one group), 0 syncs" ++
    (if strict then ", 1 allocation per fresh output" else ""))

/-- `sumLanesN8`, `dotLanesN8` (one launch) and `sumByLanes`, `dotByLanes` (the instance) over a shape, through the row-major
and the column-major layout: device against host, bit for bit; with small integers (every sum is exact) both
against NumLean's `tensorSum`, `tensorDot`. -/
def testShape (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]
    {q : Rank} (shape : Shape q) (name : String) (strict : Bool := false) : IO Unit := do
  let N := shape.numel
  let row : Layout shape h(N) := Layout.rowMajor shape
  let col : Layout shape h(N) := Layout.colMajor shape
  let xr : Tensor K (Fin N) := vec N (g K 15)
  let yr : Tensor K (Fin N) := vec N (g K 16)
  let xe : Tensor K (Fin N) := vec N fun i => TestReal.ofFloat (Float.ofNat ((i * 7 + 3) % 13) - 6)
  let ye : Tensor K (Fin N) := vec N fun i => TestReal.ofFloat (Float.ofNat ((i * 5 + 1) % 7) - 3)
  let d1 (t : Tensor KCL (Fin 1)) : Array K := (Tensor.toHost t : Tensor K (Fin 1)).data.toArray
  for G in [1, 3] do
    let P : Int := ((G * 2 ^ 8 : Nat) : Int)
    let one (xmap ymap : Layout shape h(N)) (lname : String) : IO Unit := do
      let tag := s!"{name}, {lname}, G={G}"
      -- one launch of the lane kernels
      checkLaunch s!"sumLanesN8 {tag}" (sumLanesN8 (Layout.dims1 xmap).length)
        ((N : Int), (P, Env.ints (Layout.ints1 xmap) _)) (↑xr, ()) [G] (zeros K G) (.code .i32)
      checkLaunch s!"dotLanesN8 {tag}" (dotLanesN8 (Layout.dims2 xmap ymap).length)
        ((N : Int), (P, Env.ints (dotInts xmap ymap) _)) (↑xr, ↑yr, ()) [G] (zeros K G) (.code .i32)
      -- the instance
      let tagK := s!"ReduceRank {TestReal.name K} {tag}"
      for (x, y, exact) in [(xr, yr, false), (xe, ye, true)] do
        let sH := (sumByLanes G x xmap).data.toArray
        let dH := (dotByLanes G x xmap y ymap).data.toArray
        let xd : Tensor KCL (Fin N) ← up x
        let yd : Tensor KCL (Fin N) ← up y
        -- one launch (into a fresh output) for one group; else the partials and their sum
        let nl := if G = 1 then 1 else 2
        let (sD, c) ← counted (fun (x : Tensor KCL (Fin N)) => sumByLanes G x xmap) xd
        checkCounts strict s!"{tagK}: sumByLanes" c nl nl
        let (dD, c) ← counted (fun (x : Tensor KCL (Fin N)) => dotByLanes G x xmap yd ymap) xd
        checkCounts strict s!"{tagK}: dotByLanes" c nl nl
        check (mism sH (d1 sD) == 0) s!"{tagK}: sumByLanes: device differs from host ({firstDiff sH (d1 sD)})"
        check (mism dH (d1 dD) == 0) s!"{tagK}: dotByLanes: device differs from host ({firstDiff dH (d1 dD)})"
        if exact then
          let sN : K := TensorRingOps.tensorSum x xmap
          let dN : K := TensorRingOps.tensorDot x xmap y ymap
          check (mism #[sN] (d1 sD) == 0)
            s!"{tagK}: sumByLanes on integers differs from NumLean's tensorSum ({firstDiff #[sN] (d1 sD)})"
          check (mism #[dN] (d1 dD) == 0)
            s!"{tagK}: dotByLanes on integers differs from NumLean's tensorDot ({firstDiff #[dN] (d1 dD)})"
    one row col "row-major (dot with column-major)"
    one col row "column-major (dot with row-major)"
    one col col "column-major (dot with column-major)"
  IO.println s!"Kernel: ReduceRank {TestReal.name K} {name}: sumByLanes, dotByLanes through the instance: device = \
    host bit for bit, = NumLean's tensorSum, tensorDot on exact data; 1 launch for one group, 2 for three, 0 syncs \
    each"

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K] : IO Unit := do
  lanes K 700 2
  lanes K 100 1
  lanes K 5000 4
  lanes K 0 1
  trees K 700 2 true
  trees K 100 1 true
  trees K 5000 4 true
  trees K 70001 16 false
  testShape K h(7) "h(7)"
  testShape K h(1000) "h(1000)"
  testShape K h(3, 5) "h(3, 5)"
  testShape K h(17, 9, 11) "h(17, 9, 11)"
  testShape K h(2, 3, 2, 2) "h(2, 3, 2, 2)"
  testShape K h(2, 1, 3, 1, 4) "h(2, 1, 3, 1, 4)"
  testShape K h(1, 1) "h(1, 1)"

end

/-- **The allocations**: a launch through `Kernel.run` whose output buffer is held by the launch alone allocates
nothing (`NumLeanOpenCL/Kernel/Run.lean`). The same launches as in `run`, with the allocations asserted. (The
first driver copied the output on the device first: it kept a second reference to the buffer across the launch.) -/
def runStrict : IO Unit := do
  trees Float32 700 2 true (strict := true)
  testShape Float32 h(3, 5) "h(3, 5)" (strict := true)

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelReduce
