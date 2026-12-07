/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelOpsUtil
import OpenCLTests.KernelExamplesLib

/-!
# The vector and matrix kernels of the kernel library, on the device

The device half of NumLean's `Tests/Kernel/Lib/BlasTheorems.lean`. The kernels are the per-element kernels of
NumLean's `Tests/Kernel/Lib/Examples/Blas.lean` (copied to `KernelExamplesLib.lean`): `vecMat`, `outerK` (launched
over the grid of its entries: two axes), `axpyK`, `addK`, `subK`, `negK`, `scalK`. At `Float32` and `Float64`, **bit for bit**:

* one launch of each on device tensors against the interpreter on host tensors;
* the instance: `vecMatT`, `outerT`, `axpyT`, `addT`, `subT`, `negT`, `scalT` (`ElemKernel.run`, from NumLean's
  test) on device tensors against host tensors and against the same arithmetic in plain Lean (`a * x + y` is two
  roundings: nothing is fused); 1 launch, 0 syncs each.

The source test ran `vecMatT`, `outerT` and `axpyT` on the device; the other four are added.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil OpenCLTests.KernelOpsUtil OpenCLTests.KernelExamplesLib

namespace OpenCLTests.KernelBlas

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The vector-matrix product on tensors: one launch of `vecMat` over the columns. -/
def vecMatT {K J : Nat} (x : R^[K]) (A : R^[K, J]) : R^[J] :=
  vecMat.run ((K : Int), ((J : Int), ())) (↑x, (↑A, ())) (Fin J)

/-- The outer product on tensors: one launch of `outerK` over the grid of its entries. -/
def outerT {I J : Nat} (u : R^[I]) (v : R^[J]) : R^[I, J] :=
  outerK.run () (↑u, (↑v, ())) _

/-- `a x + y` on tensors. -/
def axpyT {n : Nat} (a : R) (x y : R^[n]) : R^[n] :=
  axpyK.run (a, ()) (↑x, (↑y, ())) (Fin n)

def addT {n : Nat} (x y : R^[n]) : R^[n] := addK.run () (↑x, (↑y, ())) (Fin n)
def subT {n : Nat} (x y : R^[n]) : R^[n] := subK.run () (↑x, (↑y, ())) (Fin n)
def negT {n : Nat} (x : R^[n]) : R^[n] := negK.run () (↑x, ()) (Fin n)
def scalT {n : Nat} (a : R) (x : R^[n]) : R^[n] := scalK.run (a, ()) (↑x, ()) (Fin n)

end

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
  [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt] [SmallTensorOps KCL KCLt]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]
  [KernelOps K] [KernelOps KCL]

/-- A launch through the instance, run when the action runs, with its counters: 1 launch, no sync. -/
def launch1 {α : Type} (tag : String) (f : Unit → α) : IO α := do
  let c0 ← OpenCL.counters
  let r ← inside f ()
  let c := (← OpenCL.counters) - c0
  check (c.kernelLaunches == 1 && c.hostSyncs == 0)
    s!"{tag}: {c.kernelLaunches} launches, {c.hostSyncs} syncs, expected 1, 0"
  return r

/-- The launches at `I x J`: device against the interpreter on the host, and through the instance against the
host and plain Lean. -/
def blasTest (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] (I J : Nat) : IO Unit := do
  let tag := s!"Blas {TestReal.name K} {I}x{J}"
  let Af : Tensor K (Fin (I * J)) := vec (I * J) (g K 41)
  let x : Tensor K (Fin I) := vec I (g K 42)
  let y : Tensor K (Fin I) := vec I (g K 43)
  let v : Tensor K (Fin J) := vec J (g K 44)
  let a : K := TestReal.ofFloat 0.75
  -- one launch of each kernel against the interpreter
  checkLaunch s!"vecMat {I}x{J}" vecMat.toKernel ((I : Int), ((J : Int), ())) (↑x, ↑Af, ()) [J] (zeros K J) (.code .i32)
  checkLaunch s!"outerK {I}x{J}" outerK.toKernel () (↑x, ↑v, ()) [I, J] (zeros K (I * J)) (.code .i32)
  checkLaunch s!"axpyK {I}" axpyK.toKernel (a, ()) (↑x, ↑y, ()) [I] (zeros K I) (.code .i32)
  checkLaunch s!"addK {I}" addK.toKernel () (↑x, ↑y, ()) [I] (zeros K I) (.code .i32)
  checkLaunch s!"subK {I}" subK.toKernel () (↑x, ↑y, ()) [I] (zeros K I) (.code .i32)
  checkLaunch s!"negK {I}" negK.toKernel () (↑x, ()) [I] (zeros K I) (.code .i32)
  checkLaunch s!"scalK {I}" scalK.toKernel (a, ()) (↑x, ()) [I] (zeros K I) (.code .i32)
  -- the instance
  let A : Tensor K (Fin I × Fin J) := Tensor.ofFn fun ij => g K 41 (ij.1.val * J + ij.2.val)
  let (xa, ya, va, Aa) := (x.data.toArray, y.data.toArray, v.data.toArray, A.data.toArray)
  let xd : Tensor KCL (Fin I) ← up x
  let yd : Tensor KCL (Fin I) ← up y
  let vd : Tensor KCL (Fin J) ← up v
  let Ad : Tensor KCL (Fin I × Fin J) ← inside (fun t => Tensor.ofHost t) A
  let ad : KCL := OpenCLType.toDevice a
  let cmp (name : String) (host dev plain : Array K) : IO Unit := do
    check (mism host dev == 0)
      s!"{tag}: {name}: device differs from host: {mism host dev} of {host.size} ({firstDiff host dev})"
    check (mism plain dev == 0)
      s!"{tag}: {name}: device differs from plain Lean: {mism plain dev} of {plain.size} ({firstDiff plain dev})"
  let d1 ← launch1 s!"{tag}: vecMatT" fun _ => vecMatT xd Ad
  cmp "vecMatT" (vecMatT x A).data.toArray (down d1)
    (Array.ofFn fun (j : Fin J) => (List.range I).foldl (fun acc k => acc + xa.getD k 0 * Aa.getD (k * J + j.val) 0) 0)
  let d2 ← launch1 s!"{tag}: outerT" fun _ => outerT xd vd
  cmp "outerT" (outerT x v).data.toArray (Tensor.toHost d2 : Tensor K (Fin I × Fin J)).data.toArray
    (Array.ofFn fun (p : Fin (I * J)) => xa.getD (p.val / J) 0 * va.getD (p.val % J) 0)
  let d3 ← launch1 s!"{tag}: axpyT" fun _ => axpyT ad xd yd
  cmp "axpyT" (axpyT a x y).data.toArray (down d3) (Array.ofFn fun (i : Fin I) => a * xa.getD i.val 0 + ya.getD i.val 0)
  let d4 ← launch1 s!"{tag}: addT" fun _ => addT xd yd
  cmp "addT" (addT x y).data.toArray (down d4) (Array.ofFn fun (i : Fin I) => xa.getD i.val 0 + ya.getD i.val 0)
  let d5 ← launch1 s!"{tag}: subT" fun _ => subT xd yd
  cmp "subT" (subT x y).data.toArray (down d5) (Array.ofFn fun (i : Fin I) => xa.getD i.val 0 - ya.getD i.val 0)
  let d6 ← launch1 s!"{tag}: negT" fun _ => negT xd
  cmp "negT" (negT x).data.toArray (down d6) (Array.ofFn fun (i : Fin I) => -xa.getD i.val 0)
  let d7 ← launch1 s!"{tag}: scalT" fun _ => scalT ad xd
  cmp "scalT" (scalT a x).data.toArray (down d7) (Array.ofFn fun (i : Fin I) => a * xa.getD i.val 0)
  IO.println s!"Kernel: {tag}: vecMatT, outerT, axpyT, addT, subT, negT, scalT through the instance: device = host = \
    plain Lean, bit for bit; 1 launch, 0 syncs each"

end

def run : IO Unit := do
  for (I, J) in [(37, 53), (1, 1), (300, 64)] do
    blasTest Float32 I J
  if ← hasFp64 then
    for (I, J) in [(37, 53), (1, 1), (300, 64)] do
      blasTest Float64 I J
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelBlas
