import OpenCLTests.KernelUtil

/-!
# Updates in place on the device: a launch that stores into a buffer it reads

The device half of NumLean's `Tests/Kernel/Run/InPlace.lean` (the kernel `accum` and its proofs are copied from
there). Every work item of `accum` computes `dx[gid] + w[gid] x[gid]` and stores it to its first output, and
stores `2 x[gid]` to a second output; the first output is the storage of the input `dx`. Compared, **bit for
bit**, at `Float32` and at `Float64`:

* the launch that stores into its input `dx` on device tensors against the interpreter on host tensors
  (`checkInPlace`: one launch, no sync, no allocation), also with loads and stores outside the buffers;
* `Kernel.runInPlace` with its proofs (`accum_independentAll`, `accum_inPlace`) through the instances
  `KernelOps (CL K)`, on device tensors against host tensors and against the loop in plain Lean:
  * the launch holds the buffer of `dx` alone: 1 launch, 0 syncs, 0 allocations (the update is in place);
  * the buffer of `dx` is also held elsewhere: 1 launch, 0 syncs, 1 allocation (the buffer is copied on the
    device), and the other holder keeps its contents;
* `Kernel.runAllInPlace` with the outputs declared `[.buf dx, .fresh m']` (`accumRun`), likewise: both outputs
  against host tensors and the plain loops (1 launch, 0 syncs, 0 allocations when the launch holds `dx` and the
  tensor of the second output alone); with `dx` held elsewhere: 1 allocation, and the other holder keeps its
  contents.

At `Float64` the launches that return the first output only (`checkInPlace`, `Kernel.runInPlace`) are in
`runStrict`.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelInPlace

/-- `o[i] := dx[i] + w[i] x[i]` and `p[i] := 2 x[i]`. -/
def accum : Kernel := kernel% [dx, w, x] -> [o, p] items 1 =>
  o[gid] := dx[gid] + w[gid] * x[gid]
  p[gid] := x[gid] * 2.0

section Proofs

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

open NumLean.KernelLang.Prog.Lemmas

/-- Every step of `accum` may run with its first output stored into `dx`: the load of `dx` is at the destination
of the work item's own store, which it has not issued yet. -/
theorem accum_steps (dx w x : BufView R .real) (n g m : Nat) (dests : List Int) :
    accum.body.InPlaceSteps (R := R) accum.lsize [n] () (dx, w, x, ()) g 0 0 m dests := by
  simp only [accum, Prog.InPlaceSteps]
  refine ⟨stepInPlace_of_loads _ _ _ _ _ _ _ _ _ _ fun δ sh ρ lid => ?_, trivial⟩
  simp [Stmt.Loads, Expr.Loads, Expr.loadN, Stmt.writes, Stmt.eval, Expr.eval, Write.toOuts, Var.split,
    Write.outDestsAt, Write.scalarsAt, Var.idx]

/-- **The launch of `accum` may store its first output into `dx`.** -/
theorem accum_inPlace (dx w x : BufView R .real) (n m : Nat) : accum.InPlace (R := R) () (dx, w, x, ()) [n] 0 m :=
  Kernel.Lemmas.inPlace_of_steps accum () (dx, w, x, ()) [n] 0 m fun g _ => accum_steps dx w x n g m _

/-- The step of `accum` stores to no shared array. -/
theorem accum_stepsSafe (dx w x : BufView R .real) (n g : Nat) :
    accum.body.AllSteps (fun s => Stmt.StepSafe (R := R) 1 [n] () (dx, w, x, ()) g s) := by
  simp only [accum, Prog.AllSteps]
  exact ⟨stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩

/-- The stores of the group `g` to the first output: `dx[g] + w[g] x[g]` at `g`. -/
theorem accum_stores0 (dx w x : BufView R .real) (n g : Nat) :
    (accum.evalGroup (R := R) () (dx, w, x, ()) [n] g).flatMap (Write.scalarsAt 0)
      = [((g : Int), dx.read g + w.read g * x.read g)] := by
  unfold Kernel.evalGroup Kernel.initState Kernel.lsize
  simp only [accum, eval_seq, eval_skip]
  rw [out_eval_step]
  simp [Stmt.writes, Stmt.eval, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, Expr.loadN, wctx, Var.idx,
    List.finRange_succ, axesSize, Bufs.get, Bufs.append, RBin.eval]

/-- The destinations of the stores of the group `g` to either output: `g`. -/
theorem accum_outKeys (dx w x : BufView R .real) (n g j : Nat) (hj : j < 2) :
    ((accum.evalGroup (R := R) () (dx, w, x, ()) [n] g).flatMap (Write.scalarsAt j)).map Prod.fst = [(g : Int)] := by
  unfold Kernel.evalGroup Kernel.initState Kernel.lsize
  simp only [accum, eval_seq, eval_skip]
  rw [out_eval_step]
  obtain rfl | rfl : j = 0 ∨ j = 1 := by omega
  all_goals
    simp [Stmt.writes, Stmt.eval, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, wctx, Var.idx,
      List.finRange_succ, axesSize]

/-- **The launch of `accum` is independent for every output.** -/
theorem accum_independentAll (dx w x : BufView R .real) (n m m' : Nat) :
    accum.IndependentAll (R := R) () (dx, w, x, ()) [n] [m, m'] := by
  refine ⟨fun g _ => raceFree_of_allSteps _ _ _ _ _ _ (accum_stepsSafe dx w x n g) () _, fun j hj => ?_⟩
  have hj2 : j < 2 := by simpa using hj
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine Stores.Lemmas.independent_flatMap _ _ List.nodup_range (fun g _ => ?_) (fun i _ i' _ a ha b hb _ hab => ?_)
  · unfold Stores.Independent
    refine List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) ?_
    rw [accum_outKeys dx w x n g j hj2]
    exact List.nodup_singleton _
  · have ha' : a.1 ∈ [(i : Int)] := accum_outKeys dx w x n i j hj2 ▸ List.mem_map_of_mem ha
    have hb' : b.1 ∈ [(i' : Int)] := accum_outKeys dx w x n i' j hj2 ▸ List.mem_map_of_mem hb
    simp only [List.mem_singleton] at ha' hb'
    omega

end Proofs

section Launch

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- The outputs of `accum`: the first is the storage of `dx`, the second a tensor of its own. -/
abbrev accumDecls (m' : Nat) : List (OutDecl accum.sig.bufs) := [.buf .here, .fresh m']

/-- **The launch of `accum` may store its outputs as declared.** -/
theorem accum_inPlaceAll {n : Nat} (dx w x : R^[n]) (m' : Nat) :
    accum.InPlaceAll (R := R) () (AnyBuf.ofTensor dx, AnyBuf.ofTensor w, AnyBuf.ofTensor x, ()) [n]
      (accumDecls m') :=
  ⟨⟨(Kernel.Lemmas.inPlace_iff_inPlaceAt_zero _ _ _ _ _ _).mp (accum_inPlace _ _ _ n _), trivial⟩, by simp [OutDecl.bufIdxs, Var.idx]⟩

variable [KernelOps R]

/-- The pullback step in place: `dx` and the second output after one launch. -/
def accumRun {n : Nat} (dx w x : R^[n]) {m' : Nat} (p : R^[m']) : R^[n] × R^[m'] :=
  let r := accum.runAllInPlace () (AnyBuf.ofTensor dx, AnyBuf.ofTensor w, AnyBuf.ofTensor x, ()) [n]
    (accumDecls m') (p, ()) (accum_independentAll _ _ _ n n m') (accum_inPlaceAll dx w x m')
  (r.1, r.2.1)

/-- The first output alone, stored into `dx`: `Kernel.runInPlace` with its proofs. -/
def accumFirst {n : Nat} (dx w x : R^[n]) : R^[n] :=
  accum.runInPlace () (AnyBuf.ofTensor dx, AnyBuf.ofTensor w, AnyBuf.ofTensor x, ()) [n] .here
    ((Kernel.Lemmas.independent_iff_independentAll _ _ _ _ _).mpr
      ⟨(accum_independentAll _ _ _ n n 0).1, fun j hj => by
        have : j = 0 := by simpa using hj
        subst this
        exact (accum_independentAll _ _ _ n n 0).2 0 (by simp)⟩)
    (accum_inPlace _ _ _ n _)

end Launch

/-- `accum` without its second output (not in NumLean's test: so that the launch in place is also compared at
`Float64`, where a launch that leaves out an output of `accum` stops the process). -/
def accum1 : Kernel := kernel% [dx, w, x] -> [o] items 1 =>
  o[gid] := dx[gid] + w[gid] * x[gid]

/-- A host tensor moved to the device when the action runs (so that the upload is not counted with a launch). -/
def up {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] {n : Nat} (t : Tensor K (Fin n)) :
    IO (Tensor KCL (Fin n)) :=
  inside (fun t => Tensor.ofHost t) t

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
  [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
  [KernelOps K] [KernelOps KCL] [TestReal K]

/-- The data of the checks: `dx`, `w`, `x` of `n = 17` entries and the initial second output of `m' = 11`. -/
def data : Tensor K (Fin 17) × Tensor K (Fin 17) × Tensor K (Fin 17) × Tensor K (Fin 11) :=
  (vec 17 (g K 0), vec 17 (g K 100), vec 17 (g K 200), vec 11 fun i => TestReal.ofFloat (100 + Float.ofNat i))

/-- The loops in plain Lean: `dx[i] + w[i] x[i]` and `2 x[i]`. -/
def refs : Array K × Array K :=
  let (dx, w, x, _) := data K
  let da := dx.data.toArray
  let wa := w.data.toArray
  let xa := x.data.toArray
  (Array.ofFn fun i : Fin 17 => da.getD i.val 0 + wa.getD i.val 0 * xa.getD i.val 0,
   Array.ofFn fun i : Fin 11 => xa.getD i.val 0 * TestReal.ofFloat 2.0)

/-- The launch that stores into its input against the interpreter (`checkInPlace`: 1 launch, 0 syncs, 0
allocations). -/
def unchecked : IO Unit := do
  let (dx, w, x, _) := data K
  checkInPlace (K := K) "accum" accum () (AnyBuf.ofTensor dx, AnyBuf.ofTensor w, AnyBuf.ofTensor x, ()) [17] .here
    (.code .i32)
  -- more work items than `dx` has entries, `w` shorter than the grid: loads and stores outside
  checkInPlace (K := K) "accum_out" accum ()
    (AnyBuf.ofTensor dx, AnyBuf.ofTensor (vec 9 (g K 7)), AnyBuf.ofTensor (vec 25 (g K 8)), ()) [21] .here (.code .i32)

/-- The launch of `accum1` that stores into its input against the interpreter. -/
def unchecked1 : IO Unit := do
  let (dx, w, x, _) := data K
  checkInPlace (K := K) "accum1" accum1 () (AnyBuf.ofTensor dx, AnyBuf.ofTensor w, AnyBuf.ofTensor x, ()) [17] .here
    (.code .i32)
  checkInPlace (K := K) "accum1_out" accum1 ()
    (AnyBuf.ofTensor dx, AnyBuf.ofTensor (vec 9 (g K 7)), AnyBuf.ofTensor (vec 25 (g K 8)), ()) [21] .here (.code .i32)

/-- `Kernel.runInPlace` through the instance: the buffer of `dx` held by the launch alone, and held elsewhere. -/
def first : IO Unit := do
  let name := TestReal.name K
  let (dx, w, x, _) := data K
  let (refO, _) := refs K
  let oH := (accumFirst dx w x).data.toArray
  check (mism refO oH == 0) s!"accum {name}: Kernel.runInPlace on host tensors differs from the loop"
  let wD : Tensor KCL (Fin 17) ← up w
  let xD : Tensor KCL (Fin 17) ← up x
  -- exclusive: in place
  let dxD : Tensor KCL (Fin 17) ← up dx
  let c0 ← OpenCL.counters
  let oD ← inside (fun (d : Tensor KCL (Fin 17)) => accumFirst d wD xD) dxD
  let cnt := (← OpenCL.counters) - c0
  let o := (Tensor.toHost oD : Tensor K (Fin 17)).data.toArray
  check (mism refO o == 0) s!"accum {name}: Kernel.runInPlace on device tensors differs from the loop ({firstDiff refO o})"
  check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0 && cnt.allocations == 0 && cnt.bytesUp == 0)
    s!"accum {name}: Kernel.runInPlace of a buffer held by the launch alone: {cnt.kernelLaunches} launches, \
      {cnt.hostSyncs} syncs, {cnt.allocations} allocations, {cnt.bytesUp} bytes up, expected 1, 0, 0, 0"
  -- shared: the buffer is copied, the other holder keeps its contents
  let dxS : Tensor KCL (Fin 17) ← up dx
  let c0 ← OpenCL.counters
  let oS ← inside (fun (_ : Unit) => accumFirst dxS wD xD) ()
  let cnt := (← OpenCL.counters) - c0
  let o := (Tensor.toHost oS : Tensor K (Fin 17)).data.toArray
  check (mism refO o == 0) s!"accum {name}: Kernel.runInPlace of a shared buffer differs from the loop ({firstDiff refO o})"
  check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0 && cnt.allocations == 1 && cnt.bytesUp == 0)
    s!"accum {name}: Kernel.runInPlace of a buffer that is held elsewhere: {cnt.kernelLaunches} launches, \
      {cnt.hostSyncs} syncs, {cnt.allocations} allocations, {cnt.bytesUp} bytes up, expected 1, 0, 1, 0"
  let kept := (Tensor.toHost dxS : Tensor K (Fin 17)).data.toArray
  check (mism dx.data.toArray kept == 0) s!"accum {name}: the other holder of the buffer lost its contents"
  check (mism w.data.toArray (Tensor.toHost wD : Tensor K (Fin 17)).data.toArray == 0
      && mism x.data.toArray (Tensor.toHost xD : Tensor K (Fin 17)).data.toArray == 0)
    s!"accum {name}: an input changed"
  IO.println s!"Kernel: accum {name}: Kernel.runInPlace with its proofs: device tensors = host tensors = the loop, \
    bit for bit; a buffer held by the launch alone: 1 launch, 0 syncs, 0 allocations; a buffer held elsewhere: 1 \
    launch, 1 allocation, and the other holder keeps its contents"

/-- `Kernel.runAllInPlace` through the instance (`accumRun`): the first output is the storage of `dx`, the second
a tensor of its own. -/
def all : IO Unit := do
  let name := TestReal.name K
  let (dx, w, x, p) := data K
  let (refO, refP) := refs K
  let (oH, qH) := accumRun dx w x p
  check (mism refO oH.data.toArray == 0) s!"accum {name}: the output stored into its input on the host differs from the loop"
  check (mism refP qH.data.toArray == 0) s!"accum {name}: the second output on the host differs from the loop"
  let wD : Tensor KCL (Fin 17) ← up w
  let xD : Tensor KCL (Fin 17) ← up x
  -- exclusive
  let dxD : Tensor KCL (Fin 17) ← up dx
  let pD : Tensor KCL (Fin 11) ← up p
  let c0 ← OpenCL.counters
  let (oD, qD) ← inside2 (fun (d : Tensor KCL (Fin 17)) (q : Tensor KCL (Fin 11)) => accumRun d wD xD q) dxD pD
  let cnt := (← OpenCL.counters) - c0
  let o := (Tensor.toHost oD : Tensor K (Fin 17)).data.toArray
  let q := (Tensor.toHost qD : Tensor K (Fin 11)).data.toArray
  check (mism refO o == 0) s!"accum {name}: the output stored into its input differs from the loop ({firstDiff refO o})"
  check (mism refP q == 0) s!"accum {name}: the second output differs from the loop ({firstDiff refP q})"
  check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0 && cnt.bytesUp == 0 && cnt.allocations == 0)
    s!"accum {name}: Kernel.runAllInPlace of buffers held by the launch alone: {cnt.kernelLaunches} launches, \
      {cnt.hostSyncs} syncs, {cnt.bytesUp} bytes up, {cnt.allocations} allocations, expected 1, 0, 0, 0"
  -- `dx` held elsewhere: the other holder keeps its contents
  let dxS : Tensor KCL (Fin 17) ← up dx
  let pS : Tensor KCL (Fin 11) ← up p
  let c0 ← OpenCL.counters
  let (oS, qS) ← inside (fun (q : Tensor KCL (Fin 11)) => accumRun dxS wD xD q) pS
  let cnt2 := (← OpenCL.counters) - c0
  let o := (Tensor.toHost oS : Tensor K (Fin 17)).data.toArray
  let q := (Tensor.toHost qS : Tensor K (Fin 11)).data.toArray
  check (mism refO o == 0) s!"accum {name}: shared: the output stored into its input differs from the loop ({firstDiff refO o})"
  check (mism refP q == 0) s!"accum {name}: shared: the second output differs from the loop ({firstDiff refP q})"
  check (cnt2.kernelLaunches == 1 && cnt2.hostSyncs == 0 && cnt2.bytesUp == 0 && cnt2.allocations == 1)
    s!"accum {name}: Kernel.runAllInPlace with the buffer of dx held elsewhere: {cnt2.kernelLaunches} launches, \
      {cnt2.hostSyncs} syncs, {cnt2.bytesUp} bytes up, {cnt2.allocations} allocations, expected 1, 0, 0, 1"
  check (mism dx.data.toArray (Tensor.toHost dxS : Tensor K (Fin 17)).data.toArray == 0)
    s!"accum {name}: the other holder of the buffer lost its contents"
  IO.println s!"Kernel: accum {name}: Kernel.runAllInPlace [buf dx, fresh 11] with its proofs: device tensors = \
    host tensors = the loops, bit for bit (1 launch, 0 syncs, 0 allocations); with dx held elsewhere: 1 \
    allocation, and the other holder keeps its contents"

end

def run : IO Unit := do
  unchecked Float32
  unchecked1 Float32
  first Float32
  all Float32
  if ← hasFp64 then
    unchecked1 Float64
    all Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

/-- **The launches of `accum` that return the first output only, at `Float64`** (`checkInPlace`,
`Kernel.runInPlace`): the second output is bound to an empty buffer. (The first driver declared that empty buffer
with the element size of a real and stopped the process at `Float64`.) -/
def runStrict : IO Unit := do
  if ← hasFp64 then
    unchecked Float64
    first Float64

end OpenCLTests.KernelInPlace
