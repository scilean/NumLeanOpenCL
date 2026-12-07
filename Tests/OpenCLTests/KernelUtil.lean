/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLean.Kernel.Codegen.Print
import NumLeanOpenCL

/-!
# Helpers of the kernel-language tests: one launch on the device against the interpreter on the host

`checkLaunch` runs one launch of a `Kernel` twice and compares the outputs **bit for bit**:

* on host tensors by the interpreter, `Kernel.evalTensor` (the reference of the kernel language);
* on device tensors by the driver (`NumLeanOpenCL/Kernel/`): the inputs are moved to the device
  (`Ins.toDevice`: the tensors and the buffers of integers), the launch is `Kernel.runUnchecked`, the body of the
  instance `KernelOps (CL K)` without the proof of independence (a test of the generated code launches kernels
  whose independence it has not proved; the comparison is the check), and the output is downloaded.

`checkInPlace` does the same for the launch that stores into one of its inputs, and `checkAll` for every output.
Each also checks the decision of the launch (`Kernel.deviceWidth`: 32-bit integers, 64-bit integers, or the
semantics) when the caller states it, and that a launch of generated code is exactly one kernel launch with no
sync.

Everything is generic in the host scalar `K` (`TestReal K`: `Float32`, `Float64`).
-/

open NumLean NumLean.KernelLang NumLean.Tensor

namespace OpenCLTests.KernelUtil

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.Kernel: {msg}")

/-- A host scalar of the tests: its name, its bits and its values from `Float`. -/
class TestReal (K : Type) where
  name : String
  bits : K → UInt64
  ofFloat : Float → K

instance : TestReal Float32 := ⟨"Float32", fun x => x.toBits.toUInt64, fun x => x.toFloat32⟩
instance : TestReal Float64 := ⟨"Float64", fun x => x.toBits, fun x => x⟩

/-- The device has double precision. -/
def hasFp64 : IO Bool := do
  return ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1

/-- `f a`, computed when the action runs (the value passes through a reference, so the compiler cannot move the
call out of the counted region), with `a` held by nothing else. -/
@[noinline] def inside {α β : Type} (f : α → β) (a : α) : IO β := do
  let r ← IO.mkRef (some a)
  let b ← r.modifyGet fun o => (o.map f, none)
  match b with
  | some b => return b
  | none => throw (IO.userError "OpenCLTests.Kernel: lost")

/-- `f a b`, computed when the action runs, with `a` and `b` held by nothing else (the pair is taken apart before
the call, and the arguments of an unknown function are owned). -/
@[noinline] def inside2 {α β γ : Type} (f : α → β → γ) (a : α) (b : β) : IO γ := do
  let r ← IO.mkRef (some (a, b))
  let c ← r.modifyGet fun o =>
    match o with
    | some (a, b) => (some (f a b), none)
    | none => (none, none)
  match c with
  | some c => return c
  | none => throw (IO.userError "OpenCLTests.Kernel: lost")

/-- The number of positions where two arrays of scalars differ in their bits (more than their sizes when the
sizes differ). -/
def mism {K : Type} [TestReal K] (a b : Array K) : Nat :=
  if a.size != b.size then a.size + b.size + 1
  else (Array.zipWith (fun x y => if TestReal.bits x == TestReal.bits y then 0 else 1) a b).foldl (· + ·) 0

/-- The first position where two arrays differ, with the bits of both. -/
def firstDiff {K : Type} [TestReal K] (a b : Array K) : String :=
  let ab := a.map TestReal.bits
  let bb := b.map TestReal.bits
  match (List.range (min ab.size bb.size)).find? fun i => ab[i]! != bb[i]! with
  | some i => s!"first at {i}: host {ab[i]!}, device {bb[i]!}"
  | none => s!"sizes {a.size} and {b.size}"

/-- The variable of the buffer of reals at a position of a list of buffers. -/
def varAt : (Γ : List Ty) → Nat → Option (Var Γ .real)
  | .real :: _, 0 => some .here
  | _ :: Γ, i + 1 => (varAt Γ i).map .there
  | _, _ => none

-- Every pair of definitions takes the same binders explicitly (`implemented_by` compares the types).

unsafe def devRunImpl {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {m : Nat} (init : Tensor KCL (Fin m)) (inBounds : Option Bool := none) :
    Tensor KCL (Fin m) :=
  k.runUnchecked params ins gdims init inBounds

/-- One launch on the device without the proof of independence (`Kernel.runUnchecked`). `inBounds`: `none`, the
driver decides (`Kernel.deviceAllIn`); `some true`, the test states that every load and store of the launch is
inside its buffer, and the code without bounds tests runs; `some false`, the code with bounds tests runs. The
logical body is only there for the type. -/
@[implemented_by devRunImpl]
def devRun {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {m : Nat} (init : Tensor KCL (Fin m)) (inBounds : Option Bool := none) :
    Tensor KCL (Fin m) :=
  k.evalTensor params ins gdims init

unsafe def devRunInPlaceImpl {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL]
    [CLScalar K (CL K)] [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (j : Var k.sig.bufs .real) : Tensor KCL (Fin (ins.get j).size) :=
  k.runInPlaceUnchecked params ins gdims j

/-- One launch on the device that stores into its input `j`, without the proofs. -/
@[implemented_by devRunInPlaceImpl]
def devRunInPlace {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL]
    [CLScalar K (CL K)] [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (j : Var k.sig.bufs .real) : Tensor KCL (Fin (ins.get j).size) :=
  k.evalTensor params ins gdims (ins.get j).tensor

unsafe def devRunAllImpl {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL]
    [CLScalar K (CL K)] [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {ms : List Nat} (inits : Outs KCL ms) : Outs KCL ms :=
  unsafeCast (k.runAllInPlaceUnchecked params ins gdims (ms.map .fresh) (OutDecl.freshInits inits))

/-- One launch on the device that returns every output, without the proof (`Kernel.runAllInPlaceUnchecked` with
outputs that all have a tensor of their own, as `Kernel.runAll`). -/
@[implemented_by devRunAllImpl]
def devRunAll {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL]
    [CLScalar K (CL K)] [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {ms : List Nat} (inits : Outs KCL ms) : Outs KCL ms :=
  k.evalAll params ins gdims inits

unsafe def devRunNewImpl {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (m : Nat) : Tensor KCL (Fin m) :=
  k.runNewUnchecked params ins gdims m

/-- One launch on the device into a fresh output, without the proof (`Kernel.runNewUnchecked`). -/
@[implemented_by devRunNewImpl]
def devRunNew {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (m : Nat) : Tensor KCL (Fin m) :=
  k.evalTensor params ins gdims (Tensor.replicate 0)

unsafe def devRunAllNewImpl {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL]
    [CLScalar K (CL K)] [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) : Outs KCL ms :=
  k.runAllNewUnchecked params ins gdims ms

/-- One launch on the device into fresh outputs that returns every output, without the proof. -/
@[implemented_by devRunAllNewImpl]
def devRunAllNew {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL]
    [CLScalar K (CL K)] [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) : Outs KCL ms :=
  k.evalAll params ins gdims (Outs.zeros ms)

unsafe def devRunInPlaceArrImpl {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL]
    [CLScalar K (CL K)] [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {r : Rank} {s : Shape r} (j : Var k.sig.bufs (.arr s)) :
    Tensor (SmallTensor KCL s) (Fin (ins.get j).size) :=
  Tensor.ofFlat (k.runInPlaceArrFlatUnchecked params ins gdims j)

/-- One launch on the device that stores into its input `j` of small arrays, without the proofs. -/
@[implemented_by devRunInPlaceArrImpl]
def devRunInPlaceArr {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL]
    [CLScalar K (CL K)] [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)] (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {r : Rank} {s : Shape r} (j : Var k.sig.bufs (.arr s)) :
    Tensor (SmallTensor KCL s) (Fin (ins.get j).size) :=
  Tensor.ofFlat (k.evalTensor params ins gdims (ins.get j).flat)

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
  [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt] [SmallTensorOps KCL KCLt]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]

/-- Deterministic data in `[-2, 2]`. -/
def g (K : Type) [TestReal K] (seed i : Nat) : K :=
  TestReal.ofFloat ((Float.ofNat (((i + seed) * 7919 + 13) % 4001) - 2000.0) * 0.001)

/-- A tensor of reals from a function of the position. -/
def vec (n : Nat) (f : Nat → K) : Tensor K (Fin n) := Tensor.ofFn fun i => f i.val

/-- A tensor of small arrays from a function of the position and the component. -/
def vecs (n : Nat) {r : Rank} (s : Shape r) (f : Nat → Nat → K) : Tensor (SmallTensor K s) (Fin n) :=
  Tensor.ofFn fun i => SmallTensor.ofFlat fun c => f i.val c.val

/-- The scalars of the outputs of a launch, output by output. -/
def outsArrs : {ms : List Nat} → Outs K ms → List (Array K)
  | [], _ => []
  | _ :: _, (t, ts) => t.data.toArray :: outsArrs ts

/-- The outputs of a launch on the device. -/
def outsToDevice : {ms : List Nat} → Outs K ms → Outs KCL ms
  | [], _ => ()
  | _ :: _, (t, ts) => (Tensor.ofHost t, outsToDevice ts)

/-- The scalars of the outputs of a device launch, downloaded. -/
def outsArrsDev : {ms : List Nat} → Outs KCL ms → List (Array K)
  | [], _ => []
  | m :: _, (t, ts) => (Tensor.toHost t : Tensor K (Fin m)).data.toArray :: outsArrsDev ts

/-- What a launch is expected to run with: generated code with 32-bit or 64-bit integers, or the semantics. -/
inductive Want where
  | any
  | code (w : IntW)
  | semantics

/-- The decision of a launch is the expected one. -/
def checkWidth (tag : String) (want : Want) (got : Option IntW) : IO Unit :=
  match want, got with
  | .any, _ => pure ()
  | .code .i32, some .i32 | .code .i64, some .i64 | .semantics, none => pure ()
  | _, _ =>
    throw (IO.userError (s!"OpenCLTests.Kernel: {tag}: the launch runs with " ++
      (match got with | some .i32 => "32-bit integers" | some .i64 => "64-bit integers" | none => "the semantics") ++
      ", which is not what the test states"))

def widthName : Option IntW → String
  | some .i32 => "i32"
  | some .i64 => "i64"
  | none => "semantics"

/-- **Every output of one launch, checked**: `Kernel.evalAll` on host tensors against one launch on device
tensors, bit for bit, output by output. -/
def checkAll (name : String) (k : Kernel) (params : Env K k.sig.params) (ins : Ins K k.sig.bufs)
    (gdims : List Nat) {ms : List Nat} (inits : Outs K ms) (want : Want := .any) : IO Unit := do
  let tag := s!"{name} {TestReal.name K} (all outputs)"
  let host := outsArrs (k.evalAll params ins gdims inits)
  let paramsD : Env KCL k.sig.params := Env.toDevice k.sig.params params
  let insD : Ins KCL k.sig.bufs := Ins.toDevice k.sig.bufs ins
  let w := k.deviceWidth paramsD insD gdims ms
  checkWidth tag want w
  let initsD : Outs KCL ms := outsToDevice inits
  let c0 ← OpenCL.counters
  let devT ← inside (fun (p : Ins KCL k.sig.bufs × Outs KCL ms) => devRunAll k paramsD p.1 gdims p.2) (insD, initsD)
  let cnt := (← OpenCL.counters) - c0
  let dev := outsArrsDev (K := K) devT
  check (host.length == dev.length) s!"{tag}: {dev.length} outputs, expected {host.length}"
  for (h, d) in host.zip dev, j in [0:host.length] do
    check (mism h d == 0) s!"{tag}: output {j}: {mism h d} of {h.size} scalars differ ({firstDiff h d})"
  if w.isSome && axesSize gdims != 0 && !ms.all (· == 0) && k.groupSize != 0 then
    check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0)
      s!"{tag}: {cnt.kernelLaunches} launches and {cnt.hostSyncs} syncs, expected 1 and 0"
  IO.println s!"Kernel: {tag} {gdims} -> {ms}: bit for bit ({widthName w})"

/-- **One launch, checked**: `Kernel.evalTensor` on host tensors against one launch on device tensors, bit for
bit. `want`: the decision the launch must take. A launch of generated code must be exactly one kernel launch
with no sync and no allocation: the launch holds the buffer of the output alone and stores into it (the upload of
host data is not counted: the inputs are moved before). `inside`: every load and every store of the launch is
inside its buffer; then the launch is run a second time with the flag `all_in` set, so that the generated code
without bounds tests is compared too. -/
def checkLaunch (name : String) (k : Kernel) (params : Env K k.sig.params) (ins : Ins K k.sig.bufs)
    (gdims : List Nat) {m : Nat} (init : Tensor K (Fin m)) (want : Want := .any) (inside : Bool := false) :
    IO Unit := do
  let tag := s!"{name} {TestReal.name K}"
  let host := (k.evalTensor params ins gdims init).data.toArray
  let paramsD : Env KCL k.sig.params := Env.toDevice k.sig.params params
  let w := k.deviceWidth paramsD (Ins.toDevice k.sig.bufs ins : Ins KCL k.sig.bufs) gdims [m]
  checkWidth tag want w
  check (host.size == m) s!"{tag}: the host output has {host.size} scalars, not {m}"
  let code := w.isSome && axesSize gdims != 0 && m != 0 && k.groupSize != 0 && !k.sig.outs.isEmpty
  -- the driver's own choice of the copy first; then, for a launch that is inside its buffers, each copy
  for flag in (if inside && code then [none, some false, some true] else [none]) do
    let tag := match flag with
      | some true => s!"{tag} (all_in)"
      | some false => s!"{tag} (bounds tests)"
      | none => tag
    let insD : Ins KCL k.sig.bufs := Ins.toDevice k.sig.bufs ins
    let initD : Tensor KCL (Fin m) := Tensor.ofHost init
    let c0 ← OpenCL.counters
    let devT ← inside2 (fun (i : Ins KCL k.sig.bufs) (t : Tensor KCL (Fin m)) => devRun k paramsD i gdims t flag)
      insD initD
    let cnt := (← OpenCL.counters) - c0
    let dev := (Tensor.toHost devT : Tensor K (Fin m)).data.toArray
    check (mism host dev == 0) s!"{tag}: {mism host dev} of {m} scalars differ ({firstDiff host dev})"
    if code then
      check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0 && cnt.allocations == 0)
        s!"{tag}: {cnt.kernelLaunches} launches, {cnt.hostSyncs} syncs and {cnt.allocations} allocations, expected 1, 0, 0"
  IO.println s!"Kernel: {tag} {gdims} -> {m}: bit for bit ({widthName w}{if inside && code then ", both copies" else ""})"

/-- **One launch in place, checked**: the launch stores into its input `j`; the reference is `Kernel.evalTensor`
from the contents of that input. The device buffer of the input is held by the launch alone, so the launch must
allocate nothing. -/
def checkInPlace (name : String) (k : Kernel) (params : Env K k.sig.params) (ins : Ins K k.sig.bufs)
    (gdims : List Nat) (j : Var k.sig.bufs .real) (want : Want := .any) : IO Unit := do
  let tag := s!"{name} {TestReal.name K} (in place)"
  let m := (ins.get j).size
  let host := (k.evalTensor params ins gdims (ins.get j).tensor).data.toArray
  let paramsD : Env KCL k.sig.params := Env.toDevice k.sig.params params
  let insD : Ins KCL k.sig.bufs := Ins.toDevice k.sig.bufs ins
  let w := k.deviceWidth paramsD insD gdims [m]
  checkWidth tag want w
  let c0 ← OpenCL.counters
  let devB ← inside (fun (p : Ins KCL k.sig.bufs) => (devRunInPlace k paramsD p gdims j).data) insD
  let cnt := (← OpenCL.counters) - c0
  let dev := devB.toBuffer.toArray
  check (host.size == m) s!"{tag}: the host output has {host.size} scalars, not {m}"
  check (mism host dev == 0) s!"{tag}: {mism host dev} of {m} scalars differ ({firstDiff host dev})"
  if w.isSome && axesSize gdims != 0 && m != 0 && k.groupSize != 0 then
    check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0 && cnt.allocations == 0)
      s!"{tag}: {cnt.kernelLaunches} launches, {cnt.hostSyncs} syncs and {cnt.allocations} allocations, expected 1, 0, 0"
  IO.println s!"Kernel: {tag} {gdims} -> {m}: bit for bit ({widthName w})"

/-- **One launch into a fresh output, checked**: `Kernel.evalTensor` from the tensor of zeros on host tensors
against `Kernel.runNew` on device tensors, bit for bit. A launch of generated code must be one allocation (the
output), no sync, and `fills` fill launches before the one launch of the kernel: `0` when the driver knows that
the launch stores every scalar (`DevPlan.fresh`), `1` otherwise. -/
def checkNew (name : String) (k : Kernel) (params : Env K k.sig.params) (ins : Ins K k.sig.bufs)
    (gdims : List Nat) (m : Nat) (fills : Nat) (want : Want := .any) : IO Unit := do
  let tag := s!"{name} {TestReal.name K} (fresh output)"
  let host := (k.evalTensor params ins gdims (Tensor.replicate 0 : Tensor K (Fin m))).data.toArray
  let paramsD : Env KCL k.sig.params := Env.toDevice k.sig.params params
  let insD : Ins KCL k.sig.bufs := Ins.toDevice k.sig.bufs ins
  let w := k.deviceWidth paramsD insD gdims [m]
  checkWidth tag want w
  let c0 ← OpenCL.counters
  let g0 ← generatedLaunches
  let devT ← inside (fun (i : Ins KCL k.sig.bufs) => devRunNew k paramsD i gdims m) insD
  let cnt := (← OpenCL.counters) - c0
  let gen := (← generatedLaunches) - g0
  let dev := (Tensor.toHost devT : Tensor K (Fin m)).data.toArray
  check (mism host dev == 0) s!"{tag}: {mism host dev} of {m} scalars differ ({firstDiff host dev})"
  if w.isSome && axesSize gdims != 0 && m != 0 && k.groupSize != 0 && !k.sig.outs.isEmpty then
    check (gen == 1 && cnt.kernelLaunches == 1 + fills && cnt.hostSyncs == 0 && cnt.allocations == 1 && cnt.bytesUp == 0)
      s!"{tag}: {gen} launches of generated code, {cnt.kernelLaunches} launches in all, {cnt.hostSyncs} syncs, \
        {cnt.allocations} allocations, {cnt.bytesUp} bytes up, expected 1, {1 + fills}, 0, 1, 0"
  IO.println s!"Kernel: {tag} {gdims} -> {m}: bit for bit ({widthName w}; 1 allocation, {fills} fills)"

/-- **Every output of one launch into fresh outputs, checked**: `Kernel.evalAll` from tensors of zeros against
`Kernel.runAllNew` on device tensors, bit for bit; one allocation per output, `fills` fill launches. -/
def checkAllNew (name : String) (k : Kernel) (params : Env K k.sig.params) (ins : Ins K k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) (fills : Nat) (want : Want := .any) : IO Unit := do
  let tag := s!"{name} {TestReal.name K} (fresh outputs)"
  let host := outsArrs (k.evalAll params ins gdims (Outs.zeros ms : Outs K ms))
  let paramsD : Env KCL k.sig.params := Env.toDevice k.sig.params params
  let insD : Ins KCL k.sig.bufs := Ins.toDevice k.sig.bufs ins
  let w := k.deviceWidth paramsD insD gdims ms
  checkWidth tag want w
  let c0 ← OpenCL.counters
  let g0 ← generatedLaunches
  let devT ← inside (fun (i : Ins KCL k.sig.bufs) => devRunAllNew k paramsD i gdims ms) insD
  let cnt := (← OpenCL.counters) - c0
  let gen := (← generatedLaunches) - g0
  let dev := outsArrsDev (K := K) devT
  check (host.length == dev.length) s!"{tag}: {dev.length} outputs, expected {host.length}"
  for (h, d) in host.zip dev, j in [0:host.length] do
    check (mism h d == 0) s!"{tag}: output {j}: {mism h d} of {h.size} scalars differ ({firstDiff h d})"
  if w.isSome && axesSize gdims != 0 && !ms.all (· == 0) && k.groupSize != 0 then
    let allocs := (ms.filter (· != 0)).length
    check (gen == 1 && cnt.kernelLaunches == 1 + fills && cnt.hostSyncs == 0 && cnt.allocations == allocs)
      s!"{tag}: {gen} launches of generated code, {cnt.kernelLaunches} launches in all, {cnt.hostSyncs} syncs, \
        {cnt.allocations} allocations, expected 1, {1 + fills}, 0, {allocs}"
  IO.println s!"Kernel: {tag} {gdims} -> {ms}: bit for bit ({widthName w}; {fills} fills)"

/-- **One launch in place on a buffer of small arrays, checked**: the launch stores into its input `j`; the
reference is `Kernel.evalTensor` from the flat storage of that input. The launch holds the device buffer alone:
one launch, no allocation, no sync. -/
def checkInPlaceArr (name : String) (k : Kernel) (params : Env K k.sig.params) (ins : Ins K k.sig.bufs)
    (gdims : List Nat) {r : Rank} {s : Shape r} (j : Var k.sig.bufs (.arr s)) (want : Want := .any) : IO Unit := do
  let tag := s!"{name} {TestReal.name K} (in place, small arrays)"
  let m := (ins.get j).size * s.numel
  let host := (k.evalTensor params ins gdims (ins.get j).flat).data.toArray
  let paramsD : Env KCL k.sig.params := Env.toDevice k.sig.params params
  let insD : Ins KCL k.sig.bufs := Ins.toDevice k.sig.bufs ins
  let w := k.deviceWidth paramsD insD gdims [m]
  checkWidth tag want w
  let c0 ← OpenCL.counters
  let devB ← inside (fun (p : Ins KCL k.sig.bufs) => (devRunInPlaceArr k paramsD p gdims j).data) insD
  let cnt := (← OpenCL.counters) - c0
  let dev := devB.toBuffer.toArray
  check (host.size == m) s!"{tag}: the host output has {host.size} scalars, not {m}"
  check (mism host dev == 0) s!"{tag}: {mism host dev} of {m} scalars differ ({firstDiff host dev})"
  if w.isSome && axesSize gdims != 0 && m != 0 && k.groupSize != 0 then
    check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0 && cnt.allocations == 0)
      s!"{tag}: {cnt.kernelLaunches} launches, {cnt.hostSyncs} syncs and {cnt.allocations} allocations, expected 1, 0, 0"
  IO.println s!"Kernel: {tag} {gdims} -> {m}: bit for bit ({widthName w}; 1 launch, 0 allocations)"

/-- `act`, with the numbers of launches of generated code it made: all of them, and those that ran the code
without bounds tests. -/
def countGenerated {α : Type} (act : IO α) : IO (α × Nat × Nat) := do
  let g0 ← generatedLaunches
  let u0 ← uncheckedLaunches
  let a ← act
  return (a, (← generatedLaunches) - g0, (← uncheckedLaunches) - u0)

end

end OpenCLTests.KernelUtil
