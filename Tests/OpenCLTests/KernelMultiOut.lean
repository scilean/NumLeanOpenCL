/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil

/-!
# A launch that returns every output, on the device

The device half of NumLean's `Tests/Kernel/Run/MultiOut.lean` (the kernel `pair` and the proof
`pair_independentAll` are copied from there). `pair` has two outputs: the work item `lid` of the group `gid`
stores `z[4 gid + lid] := 2 x[4 gid + lid]` and `dz[4 gid + lid] := x[4 gid + lid] + 1`. Compared, **bit for
bit**, at `Float32` and at `Float64`:

* one launch that returns both outputs on device tensors against `Kernel.evalAll` on host tensors (`checkAll`):
  outputs of different sizes (a store beyond an output is dropped), and a grid with more groups than the input
  has (loads outside);
* `Kernel.runAll` itself with its proof (`pair_independentAll`) through the instances `KernelOps (CL K)`: on
  device tensors against host tensors and against the loop in plain Lean, with the counters (1 launch, no sync, no
  allocation: the launch holds the buffers of its outputs alone), and the input is not changed;
* `Kernel.run` of the same kernel: a launch that returns the first output only (the second is not stored). At
  `Float64` this launch is in `runStrict`.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelMultiOut

/-- Two outputs, stored by one step. -/
def pair : Kernel := kernel% [x] -> [z, dz] items 4 =>
  z[gid * 4 + lid] := x[gid * 4 + lid] * 2.0
  dz[gid * 4 + lid] := x[gid * 4 + lid] + 1.0

section Independence

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

open NumLean.KernelLang.Prog.Lemmas

/-- The step of `pair` stores to no shared array. -/
theorem pair_stepsSafe (x : BufView R .real) (groups g : Nat) :
    pair.body.AllSteps (fun s => Stmt.StepSafe (R := R) 4 [groups] () (x, ()) g s) := by
  simp only [pair, Prog.AllSteps]
  exact ⟨stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩

/-- The destinations of the stores of the group `g` to either output: its four work items store at `4 g + lid`. -/
theorem pair_outKeys (x : BufView R .real) (groups g j : Nat) (hj : j < 2) :
    ((pair.evalGroup (R := R) () (x, ()) [groups] g).flatMap (Write.scalarsAt j)).map Prod.fst
      = (List.finRange 4).map fun lid => ((g * 4 + lid.val : Nat) : Int) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
  simp only [pair, eval_seq, eval_skip]
  rw [out_eval_step]
  obtain rfl | rfl : j = 0 ∨ j = 1 := by omega
  all_goals
    simp [Stmt.writes, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, stepCtx, Var.idx, List.finRange_succ, axesSize,
      IBin.eval, Env.get]

/-- **The launch of `pair` is independent for every output**, for every input, number of groups and output
sizes. -/
theorem pair_independentAll (x : BufView R .real) (groups m m' : Nat) :
    pair.IndependentAll (R := R) () (x, ()) [groups] [m, m'] := by
  refine ⟨fun g _ => raceFree_of_allSteps _ _ _ _ _ _ (pair_stepsSafe x groups g) () _, fun j hj => ?_⟩
  have hj2 : j < 2 := by simpa using hj
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine Stores.Lemmas.independent_flatMap _ _ List.nodup_range (fun g _ => ?_) (fun i _ i' _ a ha b hb _ hab => ?_)
  · have hk := pair_outKeys x groups g j hj2
    unfold Stores.Independent
    refine List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) ?_
    rw [hk]
    refine (List.nodup_finRange 4).map fun a b h => Fin.ext ?_
    simp only [Int.natCast_inj] at h
    omega
  · have ha' : a.1 ∈ (List.finRange 4).map fun lid => ((i * 4 + lid.val : Nat) : Int) :=
      pair_outKeys x groups i j hj2 ▸ List.mem_map_of_mem ha
    have hb' : b.1 ∈ (List.finRange 4).map fun lid => ((i' * 4 + lid.val : Nat) : Int) :=
      pair_outKeys x groups i' j hj2 ▸ List.mem_map_of_mem hb
    obtain ⟨la, _, ea⟩ := List.mem_map.mp ha'
    obtain ⟨lb, _, eb⟩ := List.mem_map.mp hb'
    have := la.isLt
    have := lb.isLt
    omega

end Independence

/--
info: 'OpenCLTests.KernelMultiOut.pair_independentAll' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms pair_independentAll

/-- **`Kernel.runAll` of `pair` with its proof of independence**, for any scalar with kernels. -/
def pairRun {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
    [ArrayType Rs R] [KernelOps R] (groups : Nat) {n m m' : Nat} (x : R^[n]) (inits : Outs R [m, m']) :
    Outs R [m, m'] :=
  pair.runAll () (AnyBuf.ofTensor x, ()) [groups] inits (pair_independentAll _ groups m m')

/-- `f a` computed when the action runs, with the counters of the computation; `a` is held by the call alone. -/
def counted {α β : Type} (f : α → β) (a : α) : IO (β × OpenCL.Counters) := do
  let c0 ← OpenCL.counters
  let b ← inside f a
  return (b, (← OpenCL.counters) - c0)

/-- A host tensor moved to the device when the action runs (so that the upload is not counted with a launch). -/
def up {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] {n : Nat} (t : Tensor K (Fin n)) :
    IO (Tensor KCL (Fin n)) :=
  inside (fun t => Tensor.ofHost t) t

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [KernelOps K] [KernelOps KCL] [TestReal K] : IO Unit := do
  let name := TestReal.name K
  let groups := 5
  let n := 4 * groups
  -- the second output is shorter: the stores beyond it are dropped
  let m' := 13
  let xh : Tensor K (Fin n) := vec n fun i => TestReal.ofFloat (Float.ofNat ((i * 13 + 5) % 23) * 0.257 - 2)
  let zh : Tensor K (Fin n) := vec n fun i => TestReal.ofFloat (Float.ofNat i)
  let dh : Tensor K (Fin m') := vec m' fun i => TestReal.ofFloat (100 + Float.ofNat i)
  -- one launch against the interpreter, output by output
  checkAll "pair" pair () (↑xh, ()) [groups] (ms := [n, m']) (zh, dh, ()) (.code .i32)
  -- more groups than the input has, and a first output that is longer than the grid
  checkAll "pair_out" pair () (↑xh, ()) [groups + 2] (ms := [n + 11, m'])
    (vec (n + 11) (g K 3), dh, ()) (.code .i32)
  -- `Kernel.runAll` with its proof, on host tensors and on device tensors
  let xa := xh.data.toArray
  let refZ : Array K := Array.ofFn fun i : Fin n => xa.getD i.val 0 * TestReal.ofFloat 2.0
  let refD : Array K := Array.ofFn fun i : Fin m' => xa.getD i.val 0 + TestReal.ofFloat 1.0
  let (z, dz, ()) := pairRun groups xh (zh, dh, ())
  check (mism refZ z.data.toArray == 0) s!"pair {name}: the first output on the host differs from the loop"
  check (mism refD dz.data.toArray == 0) s!"pair {name}: the second output on the host differs from the loop"
  let xd : Tensor KCL (Fin n) ← up xh
  let zd : Tensor KCL (Fin n) ← up zh
  let dd : Tensor KCL (Fin m') ← up dh
  let ((zD, dzD, ()), cnt) ← counted (fun (o : Outs KCL [n, m']) => pairRun groups xd o) (zd, dd, ())
  let zA := (Tensor.toHost zD : Tensor K (Fin n)).data.toArray
  let dA := (Tensor.toHost dzD : Tensor K (Fin m')).data.toArray
  check (mism refZ zA == 0) s!"pair {name}: the first output on the device differs from the loop ({firstDiff refZ zA})"
  check (mism refD dA == 0) s!"pair {name}: the second output on the device differs from the loop ({firstDiff refD dA})"
  check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0 && cnt.allocations == 0)
    s!"pair {name}: Kernel.runAll: {cnt.kernelLaunches} launches, {cnt.hostSyncs} syncs and {cnt.allocations} \
      allocations, expected 1, 0, 0 (the launch holds the buffers of its outputs alone)"
  -- the operand is not changed
  check (mism xa (Tensor.toHost xd : Tensor K (Fin n)).data.toArray == 0) s!"pair {name}: the input changed"
  IO.println s!"Kernel: pair {name}: Kernel.runAll with pair_independentAll (two outputs of {n} and {m'} entries \
    from one launch): device tensors = host tensors = the loop in plain Lean, bit for bit (1 launch, 0 syncs, 0 allocations); the \
    input is unchanged"

/-- `Kernel.run` of `pair`: the launch that returns the first output only. -/
def first (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] : IO Unit := do
  let xh : Tensor K (Fin 20) := vec 20 fun i => TestReal.ofFloat (Float.ofNat ((i * 13 + 5) % 23) * 0.257 - 2)
  checkLaunch "pair_first" pair () (↑xh, ()) [5] (vec 20 fun i => (TestReal.ofFloat (Float.ofNat i) : K)) (.code .i32)

def run : IO Unit := do
  launches Float32
  first Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

/-- **A launch that returns fewer outputs than the kernel has, at `Float64`**: `Kernel.run` of a kernel with two
outputs returns the first only, and the second is bound to an empty buffer. (The first driver declared that empty
buffer with the element size of a real and stopped the process at `Float64` with `buffer element size mismatch`.) -/
def runStrict : IO Unit := do
  if ← hasFp64 then first Float64

end OpenCLTests.KernelMultiOut
