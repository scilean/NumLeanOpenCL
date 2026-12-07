/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil

/-!
# Work-group programs with shared arrays and barriers, on the device

The device half of NumLean's `Tests/Kernel/Run/WorkGroups.lean` (the kernels and the proof of independence are
copied from there). Compared, **bit for bit**, at `Float32` and at `Float64`:

* `demo` (built from the IR) and `demoN` (the same program in the notation): four work items, a shared array, a
  private variable kept across the steps, a loop of the group. One launch on device tensors against the
  interpreter on host tensors (`checkLaunch`), and against the values written in plain Lean
  (`x[4 g + lid] + x[4 g + (lid + 1) % 4]`);
* `Kernel.run` itself with its proof of independence (`demoN_independent`), through the instances
  `KernelOps (CL K)`: on device tensors against host tensors, with the counters (1 launch, no sync, no
  allocation: the launch holds the buffer of `init` alone);
* the barriers of the generated text: one after the shared arrays are zeroed and one before the loop that reads
  what the first step stored, in each of the two branches of the text (`all_in` and with bounds tests), none
  inside the loop;
* `gemmTiled 3` on two axes (`3 x 3` work-groups on a `2 x 3` grid of groups, extents that are no multiples of the
  tile): `Kernel.run` with `Gemm.Lemmas.tiled_independent` on device tensors against the fold over `k`
  (`Gemm.entry`, fused multiply-add) and against the launch on host tensors;
* `vdemo`: vector loads from a shared array, from the input, and beyond the input (with every element tested);
  and with an input that reaches beyond the last group, so that every load is inside: the text without bounds
  tests, whose loads are vector loads (the `unchecked` variant of the source test), is launched too (`inside` of
  `checkLaunch`), as it is for `demo` and `demoN`.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelWorkGroups

def demo : Kernel where
  sig := { params := [], bufs := [.real], outs := [.real] }
  shared := [.real]
  sharedSizes := [4]
  groupAxes := [4]
  body :=
    .letMut (.litNat 0) <|
    .seq (.step (.store .here (.param .here)
      (.load (.there .here) (.ibin .add (.ibin .mul .gid (.litInt 4)) (.param .here))))) <|
    .seq (.forRange (.litInt 0) (.litInt 2)
      (.step (.assign .here (.rbin .add (.var .here)
        (.load .here (.ibin .mod (.ibin .add (.param .here) (.param (.there .here))) (.litInt 4))))))) <|
    .step (.store (.there .here) (.ibin .add (.ibin .mul .gid (.litInt 4)) (.param .here)) (.var .here))

/-- The same program in the notation. -/
def demoN : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  let mut acc : real := 0
  s[lid] := x[gid * 4 + lid]
  syncgroup
  for t in [0:2] do
    acc := acc + s[(lid + t) % 4]
    syncgroup
  out[gid * 4 + lid] := acc

/-! ### The launch is independent

The proof that `Kernel.run` demands, for every input and every number of groups. It does not run the program:
the steps are checked one by one (`raceFree_of_allSteps`), and the destinations of the output stores are read off
the last step. -/

section Independence

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

open NumLean.KernelLang.Prog.Lemmas

/-- Every step of `demoN` is safe: the first stores `s[lid]`, the others store to no shared array. -/
theorem demoN_stepsSafe (x : BufView R .real) (groups g : Nat) :
    demoN.body.AllSteps (fun s => Stmt.StepSafe (R := R) 4 [groups] () (x, ()) g s) := by
  simp only [demoN, Prog.AllSteps]
  refine ⟨?_, ⟨stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩,
    stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩
  refine stepSafe_of_disjoint _ _ _ _ _ _ ?_ ?_
  · intro δ sh ρ lid
    rw [sharedKeysAll_eq]
    simp [Stmt.writes, Var.idx]
  · intro δ sh ρ ρ' lid lid' k hk hk'
    rw [sharedKeysAll_eq] at hk hk'
    simp [Stmt.writes, Var.idx, Expr.eval, stepCtx, Env.get] at hk hk'
    have h := hk.symm.trans hk'
    simp only [Prod.mk.injEq, true_and] at h
    exact Fin.ext (by exact_mod_cast h)

/-- The destinations of the output stores of the group `g`: its four work items store at `4 g + lid`. -/
theorem demoN_outKeys (x : BufView R .real) (groups g : Nat) :
    ((demoN.evalGroup (R := R) () (x, ()) [groups] g).flatMap (Write.scalarsAt 0)).map Prod.fst
      = (List.finRange 4).map fun lid => ((g * 4 + lid.val : Nat) : Int) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
  simp only [demoN, eval_seq, out_eval_letMut, eval_skip]
  rw [out_eval_step, out_eval_of_noOut _ _ _ _ _ _ (by decide), out_eval_of_noOut _ _ _ _ _ _ (by decide)]
  simp [Stmt.writes, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, stepCtx, Var.idx, List.finRange_succ, axesSize,
    IBin.eval, Env.get]

/-- **The launch of `demoN` is independent**, for every input, number of groups and output size. -/
theorem demoN_independent (x : BufView R .real) (groups m : Nat) :
    demoN.Independent (R := R) () (x, ()) [groups] m := by
  refine Kernel.Lemmas.independent_of (fun g _ => raceFree_of_allSteps _ _ _ _ _ _ (demoN_stepsSafe x groups g) () _) ?_
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine Stores.Lemmas.independent_flatMap _ _ List.nodup_range (fun g _ => ?_) (fun i _ j _ a ha b hb _ hab => ?_)
  · -- one group: four different destinations
    have hk := demoN_outKeys x groups g
    unfold Stores.Independent
    refine List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) ?_
    rw [hk]
    refine (List.nodup_finRange 4).map fun a b h => Fin.ext ?_
    simp only [Int.natCast_inj] at h
    omega
  · -- two groups: the destination gives the group
    have ha' : a.1 ∈ (List.finRange 4).map fun lid => ((i * 4 + lid.val : Nat) : Int) :=
      demoN_outKeys x groups i ▸ List.mem_map_of_mem ha
    have hb' : b.1 ∈ (List.finRange 4).map fun lid => ((j * 4 + lid.val : Nat) : Int) :=
      demoN_outKeys x groups j ▸ List.mem_map_of_mem hb
    obtain ⟨la, _, ea⟩ := List.mem_map.mp ha'
    obtain ⟨lb, _, eb⟩ := List.mem_map.mp hb'
    have := la.isLt
    have := lb.isLt
    omega

end Independence

/--
info: 'OpenCLTests.KernelWorkGroups.demoN_independent' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms demoN_independent

/-- **`Kernel.run` of `demoN` with its proof of independence**, for any scalar with kernels. -/
def demoRun {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
    [ArrayType Rs R] [KernelOps R] (groups : Nat) {m : Nat} (x : R^[m]) (init : R^[m]) : R^[m] :=
  demoN.run () (AnyBuf.ofTensor x, ()) [groups] init (demoN_independent _ groups m)

/-- **`Kernel.run` of the tiled product with its proof of independence**, for any scalar with kernels. -/
def gemmRun {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
    [ArrayType Rs R] [KernelOps R] (ts I J K : Nat) (a : R^[I * K]) (b : R^[K * J]) (init : R^[I * J]) : R^[I * J] :=
  (gemmTiled ts).run ((I : Int), ((J : Int), ((K : Int), ()))) (AnyBuf.ofTensor a, (AnyBuf.ofTensor b, ()))
    [(I + ts - 1) / ts, (J + ts - 1) / ts] init (Gemm.Lemmas.tiled_independent ts I J K _ _ _ _ _)

/-- Vector loads: from a shared array, from the input inside it (the vector `gid`), and from the input at a
vector that is outside it for the last group (`gid + 1`: its elements are zero). -/
def vdemo : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid] * 2.0
  syncgroup
  let u : real[4] := vload(s, 4, 0)
  let w : real[4] := vload(x, 4, gid)
  let z : real[4] := vload(x, 4, gid + 1)
  out[gid * 4 + lid] := (u[0] - u[1]) + u[2] * u[3] + w[3 - lid] + z[lid] * 0.5

/-- The number of occurrences of `pat` in `s`. -/
def occurrences (s pat : String) : Nat := (s.splitOn pat).length - 1

/-- The counters of a launch through the instance that holds the buffer of its output alone: one launch, no sync
and no allocation (the launch stores into the buffer of `init`). -/
def checkExclusive (tag : String) (cnt : OpenCL.Counters) : IO Unit :=
  check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0 && cnt.allocations == 0)
    s!"{tag}: {cnt.kernelLaunches} launches, {cnt.hostSyncs} syncs and {cnt.allocations} allocations, expected 1, 0, 0"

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
  let z (n : Nat) : Tensor K (Fin n) := vec n fun _ => TestReal.ofFloat 0
  let groups := 3
  let m := 4 * groups
  let xH : Tensor K (Fin m) := vec m (g K 5)
  let xs := xH.data.toArray
  -- the launch against the interpreter, with the bounds tests and without them (every load and store is inside)
  checkLaunch "demo" demo () (↑xH, ()) [groups] (z m) (.code .i32) (inside := true)
  checkLaunch "demoN" demoN () (↑xH, ()) [groups] (z m) (.code .i32) (inside := true)
  -- with a group more than the input has, and an output that is too short: loads and stores outside
  checkLaunch "demoN_out" demoN () (↑xH, ()) [groups + 1] (vec (m + 2) (g K 6))
  -- `Kernel.run` with its proof of independence, on host tensors and on device tensors
  let want : Array K := Array.ofFn fun (i : Fin m) =>
    ((TestReal.ofFloat 0 : K) + xs.getD i.val 0) + xs.getD (i.val / 4 * 4 + (i.val % 4 + 1) % 4) 0
  let yH : Tensor K (Fin m) := demoRun groups xH (z m)
  check (mism want yH.data.toArray == 0) s!"demoN {name}: Kernel.run on host tensors differs from plain Lean"
  let xD : Tensor KCL (Fin m) ← up xH
  let iD : Tensor KCL (Fin m) ← up (z m)
  let (yD, cnt) ← counted (fun (i : Tensor KCL (Fin m)) => demoRun groups xD i) iD
  let y := (Tensor.toHost yD : Tensor K (Fin m)).data.toArray
  check (mism want y == 0)
    s!"demoN {name}: Kernel.run on device tensors differs from plain Lean: {mism want y} of {m} ({firstDiff want y})"
  checkExclusive s!"demoN {name}: Kernel.run" cnt
  IO.println s!"Kernel: demoN {name}: Kernel.run with demoN_independent on device tensors = on host tensors = plain \
    Lean, bit for bit (1 launch, 0 syncs, 0 allocations)"
  -- two axes: the tiled product with `3 x 3` work-groups on a `2 x 3` grid of groups
  let (ts, I, J, KK) := (3, 5, 7, 4)
  let gdims := [(I + ts - 1) / ts, (J + ts - 1) / ts]
  let aH : Tensor K (Fin (I * KK)) := vec (I * KK) fun i =>
    TestReal.ofFloat (Float.ofNat ((i * 31 + 7) % 23) * 0.125 - 1)
  let bH : Tensor K (Fin (KK * J)) := vec (KK * J) fun i =>
    TestReal.ofFloat (Float.ofNat ((i * 13 + 5) % 19) * 0.25 - 2)
  let aV : BufView K .real := { size := I * KK, get := fun j => aH.data.toArray.getD j 0 }
  let bV : BufView K .real := { size := KK * J, get := fun j => bH.data.toArray.getD j 0 }
  let fold : Array K := Array.ofFn fun (p : Fin (I * J)) => Gemm.entry aV bV J KK (p.val / J) (p.val % J) KK
  let prm : Env K (gemmTiled ts).sig.params := ((I : Int), ((J : Int), ((KK : Int), ())))
  checkLaunch "gemmTiled3" (gemmTiled ts) prm (↑aH, ↑bH, ()) gdims (z (I * J)) (.code .i32)
  let cH : Tensor K (Fin (I * J)) := gemmRun ts I J KK aH bH (z (I * J))
  check (mism fold cH.data.toArray == 0) s!"gemmTiled {name}: Kernel.run on host tensors differs from the fold over k"
  let aD : Tensor KCL (Fin (I * KK)) ← up aH
  let bD : Tensor KCL (Fin (KK * J)) ← up bH
  let ciD : Tensor KCL (Fin (I * J)) ← up (z (I * J))
  let (cD, cnt) ← counted (fun (i : Tensor KCL (Fin (I * J))) => gemmRun ts I J KK aD bD i) ciD
  let c := (Tensor.toHost cD : Tensor K (Fin (I * J))).data.toArray
  check (mism fold c == 0)
    s!"gemmTiled {name}: the tiled product on the device differs from the fold over k: {mism fold c} of {I * J} \
      ({firstDiff fold c})"
  checkExclusive s!"gemmTiled {name}: Kernel.run" cnt
  IO.println s!"Kernel: gemmTiled {name}: two axes, {I}x{KK} by {KK}x{J} with {ts}x{ts} work-groups on a grid of \
    {gdims} groups: Kernel.run on device tensors = on host tensors = the fold over k (fused multiply-add), bit \
    for bit (1 launch, 0 syncs, 0 allocations)"
  -- vector loads: from a shared array, from the input, beyond the input
  checkLaunch "vdemo" vdemo () (↑xH, ()) [groups] (z m) (.code .i32)
  -- with an input that has the vector after the last group: every load is inside, and the text without bounds
  -- tests (the three vector loads) is launched too
  checkLaunch "vdemo_in" vdemo () (↑(vec (m + 4) (g K 7)), ()) [groups] (z m) (.code .i32) (inside := true)

def run : IO Unit := do
  -- the barriers the printer places: a kernel with shared arrays is two kernels, `kmain` (bounds tests) and
  -- `kmain_in` (none), each with one barrier after the shared arrays are zeroed and one before the loop
  let src := demo.toOpenCL .f64 .i32
  check (occurrences src "barrier(" == 4) s!"WorkGroups: unexpected barriers in the generated kernel:\n{src}"
  check (occurrences (demoN.toOpenCL .f64 .i32) "barrier(" == 4) "WorkGroups: unexpected barriers in demoN"
  check (occurrences src "__kernel" == 2 && occurrences src "kmain_in(" == 1)
    s!"WorkGroups: expected the two kernels kmain and kmain_in in the generated text:\n{src}"
  IO.println "Kernel: demo, demoN: two kernels in the generated text (kmain, kmain_in), 4 barriers (in each kernel \
    one after the shared arrays are zeroed and one before the loop, none inside the loop)"
  -- the vector loads of the branch without bounds tests
  let srcV := vdemo.toOpenCL .f64 .i32
  check (occurrences srcV "const double4*)" == 3) s!"WorkGroups: expected three vector loads in the generated kernel:\n{srcV}"
  IO.println "Kernel: vdemo: 3 vector loads in the branch of the text without bounds tests"
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelWorkGroups
