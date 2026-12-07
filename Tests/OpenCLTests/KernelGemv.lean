/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelOpsUtil
import OpenCLTests.KernelExamplesLib

/-!
# The matrix-vector products of the kernel library, on the device

The device half of NumLean's `Tests/Kernel/Ops/GemvRank.lean` and `Tests/Kernel/Lib/GemvTheorems.lean`. The
kernels are `gemv` (NumLean's `Tests/Kernel/Lib/Examples/Gemv.lean`, copied to `KernelExamplesLib.lean`) and
library kernels (`Lib/ReduceN.lean`: `gemvLanesN8`, `dotLanesN8`; `Ops/Gemv.lean`: `gemvByLanes`;
`Ops/Reduce.lean`: `dotByLanes`). At `Float32` and `Float64`, **bit for bit**:

* one launch of `gemv` (a per-element kernel: a row per work item, the terms added without fusing) and of
  `gemvLanesN8 r` (a work-group per row: 256 lanes of fused terms and a halving tree) on device tensors against
  the interpreter on host tensors;
* the instance: `gemvT` (`ElemKernel.run`, from NumLean's `Tests/Kernel/Lib/GemvTheorems.lean`) on device tensors
  against host tensors and against the fold over `k` in plain Lean (`acc + A[i, k] * x[k]`, two roundings per
  term); 1 launch, 0 syncs;
* the instance: `gemvByLanes` (the operation of the device: one launch of `gemvLanesANc lg` into a fresh output (`256`
  lanes per row, or `64`, `32` with `wide`, from `512` rows on), one
  into `y`) for two groups of axes (ranks 1 and 2) through row-major and column-major layouts of `A`, `x` and `y`,
  with and without `beta`, and `dotByLanes` of two tensors over `rows x cols`: the device against the host, and
  with small integers (the arithmetic is exact) both against NumLean's `tensorGemv` and `tensorDot`.
-/

open NumLean NumLean.KernelLang NumLean.KernelLang.Ops NumLean.Tensor
open OpenCLTests.KernelUtil OpenCLTests.KernelOpsUtil OpenCLTests.KernelExamplesLib

namespace OpenCLTests.KernelGemv

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The matrix-vector product on tensors: one launch of `gemv` over the rows (NumLean's test function `gemvT`,
with a flat row-major matrix). -/
def gemvT (I K : Nat) {an : Nat} (A : R^[an]) (x : R^[K]) : R^[I] :=
  gemv.run ((K : Int), ()) (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) (Fin I)

end

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
  [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt] [SmallTensorOps KCL KCLt]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]
  [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]

/-- `gemv`: one launch against the interpreter, and `gemvT` through the instance on the device against the host
and the plain fold. -/
def gemvTest (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] (I KK : Nat) : IO Unit := do
  let tag := s!"Gemv {TestReal.name K} {I}x{KK}"
  let A : Tensor K (Fin (I * KK)) := vec (I * KK) (g K 31)
  let x : Tensor K (Fin KK) := vec KK (g K 32)
  checkLaunch s!"gemv {I}x{KK}" gemv.toKernel ((KK : Int), ()) (↑A, ↑x, ()) [I] (zeros K I) (.code .i32)
  let host := (gemvT I KK A x).data.toArray
  let Ad : Tensor KCL (Fin (I * KK)) ← up A
  let xd : Tensor KCL (Fin KK) ← up x
  let c0 ← OpenCL.counters
  let devT ← inside (fun (p : Tensor KCL (Fin (I * KK)) × Tensor KCL (Fin KK)) => gemvT I KK p.1 p.2) (Ad, xd)
  let c := (← OpenCL.counters) - c0
  let dev := down devT
  check (c.kernelLaunches == 1 && c.hostSyncs == 0)
    s!"{tag}: gemvT: {c.kernelLaunches} launches, {c.hostSyncs} syncs, expected 1, 0"
  let aArr := A.data.toArray
  let xArr := x.data.toArray
  let ref : Array K := Array.ofFn fun (i : Fin I) =>
    (List.range KK).foldl (fun acc k => acc + aArr.getD (i.val * KK + k) 0 * xArr.getD k 0) 0
  check (mism host dev == 0) s!"{tag}: gemvT: device differs from host: {mism host dev} of {I} ({firstDiff host dev})"
  check (mism ref dev == 0) s!"{tag}: gemvT: device differs from the plain fold: {mism ref dev} of {I} ({firstDiff ref dev})"
  IO.println s!"Kernel: {tag}: gemvT through the instance: device = host = the fold over k in plain Lean, bit for \
    bit; 1 launch, 0 syncs"

/-- `gemvLanesN8` (one launch), `gemvByLanes` and `dotByLanes` (the instance) for two shapes with row- and column-major
layouts. -/
def testShapes (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]
    {rr rc : Rank} (rows : Shape rr) (cols : Shape rc) (name : String) : IO Unit := do
  let tag := s!"GemvRank {TestReal.name K} {name}"
  let xn := cols.numel
  let yn := rows.numel
  let an := (rows.prod cols).numel
  let xr : Tensor K (Fin xn) := vec xn (g K 33)
  let yr : Tensor K (Fin yn) := vec yn (g K 34)
  let Ar : Tensor K (Fin an) := vec an (g K 35)
  let Br : Tensor K (Fin an) := vec an (g K 36)
  let xe : Tensor K (Fin xn) := ivec xn 7 3 13 6
  let ye : Tensor K (Fin yn) := ivec yn 5 1 11 5
  let Ae : Tensor K (Fin an) := ivec an 3 2 7 3
  let Be : Tensor K (Fin an) := ivec an 11 4 9 4
  let one (amap : Layout (rows.prod cols) h(an)) (xmap : Layout cols h(xn)) (ymap : Layout rows h(yn))
      (hy : ymap.Injective) (beta : Option K) (lname : String) : IO Unit := do
    -- one launch of the lane kernel: a group per row (`x` row-major)
    checkLaunch s!"gemvLanesN8 {name}, {lname}" (gemvLanesN8 (Layout.dims1 amap).length)
      ((xn : Int), Env.ints (Layout.ints1 amap) _) (↑Ar, ↑xr, ()) [yn] (zeros K yn) (.code .i32)
    -- the instance
    let alpha : K := TestReal.ofFloat 2
    let alphaD : KCL := OpenCLType.toDevice alpha
    let betaD : Option KCL := beta.map OpenCLType.toDevice
    for (A, x, y, exact) in [(Ar, xr, yr, false), (Ae, xe, ye, true)] do
     -- both widths of the scalar: the lanes of a row (`Ops.gemvLanesD`) from 512 rows on
     for wide in [DeviceTune.f32, DeviceTune.f64] do
      let host := (gemvByLanes alpha beta A amap x xmap y ymap hy wide).data.toArray
      let Ad : Tensor KCL (Fin an) ← up A
      let xd : Tensor KCL (Fin xn) ← up x
      let (devT, c) ← counted (fun (y : Tensor KCL (Fin yn)) =>
        gemvByLanes alphaD betaD Ad amap xd xmap y ymap hy wide) (← up y)
      check (c.kernelLaunches == 2 && c.hostSyncs == 0)
        s!"{tag}, {lname}: gemvByLanes: {c.kernelLaunches} launches, {c.hostSyncs} syncs, expected 2 (the rows into \
          a fresh output, the scatter) and 0"
      let dev := down devT
      check (mism host dev == 0)
        s!"{tag}, {lname}, wide = {wide.wide}: gemvByLanes: device differs from host: {mism host dev} of {yn} \
          ({firstDiff host dev})"
      if exact then
        let nl : Tensor K (Fin yn) := TensorRingOps.tensorGemv false alpha beta A amap x xmap y ymap hy
        check (mism nl.data.toArray dev == 0)
          s!"{tag}, {lname}, wide = {wide.wide}: gemvByLanes on the device differs from NumLean's tensorGemv \
            ({firstDiff nl.data.toArray dev})"
  one (Layout.rowMajor _) (Layout.rowMajor _) (Layout.rowMajor _) (FinHTupleMap.Lemmas.injective_rowMajorMap _) none
    "row-major, no beta"
  one (Layout.colMajor _) (Layout.colMajor _) (Layout.colMajor _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1
    (some (TestReal.ofFloat 3)) "column-major, beta"
  one (Layout.colMajor _) (Layout.rowMajor _) (Layout.colMajor _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1
    none "A and y column-major, x row-major, no beta"
  -- the dot product of two tensors over `rows x cols`
  for G in [1, 3] do
    let amap : Layout (rows.prod cols) h(an) := Layout.colMajor _
    let bmap : Layout (rows.prod cols) h(an) := Layout.rowMajor _
    for (A, B, exact) in [(Ar, Br, false), (Ae, Be, true)] do
      let host := (dotByLanes G A amap B bmap).data.toArray
      let Ad : Tensor KCL (Fin an) ← up A
      let Bd : Tensor KCL (Fin an) ← up B
      let (devT, c) ← counted2 (fun (a : Tensor KCL (Fin an)) (b : Tensor KCL (Fin an)) => dotByLanes G a amap b bmap)
        Ad Bd
      -- one launch for one group; else the partial products and their sum
      checkCounts false s!"{tag}, dotByLanes, G={G}" c (if G = 1 then 1 else 2)
      let dev := down devT
      check (mism host dev == 0) s!"{tag}, dotByLanes, G={G}: device differs from host ({firstDiff host dev})"
      if exact then
        let nl : K := TensorRingOps.tensorDot A amap B bmap
        check (mism #[nl] dev == 0)
          s!"{tag}, dotByLanes, G={G}: device differs from NumLean's tensorDot ({firstDiff #[nl] dev})"
  IO.println s!"Kernel: {tag}: gemvByLanes (row- and column-major layouts, with and without beta; 2 launches, 0 \
    syncs) and dotByLanes (1 launch for one group, 2 for three; 0 syncs) through the instance: device = host bit for bit, = NumLean's tensorGemv and \
    tensorDot on exact data"

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K] : IO Unit := do
  gemvTest K 37 53
  gemvTest K 1 1
  gemvTest K 64 1000
  testShapes K h(5) h(7) "5 x 7"
  testShapes K h(1) h(1) "1 x 1"
  testShapes K h(37) h(53) "37 x 53"
  testShapes K h(3, 4) h(5, 2) "(3, 4) x (5, 2)"
  testShapes K h(300) h(700) "300 x 700"
  -- `64` lanes per row (`32` with `wide`)
  testShapes K h(600) h(70) "600 x 70"

end

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelGemv
