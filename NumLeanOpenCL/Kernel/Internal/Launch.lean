module

public import NumLeanOpenCL.Kernel.Plan
public import NumLeanOpenCL.Unsafe.Launch

/-!
# Run-time bodies of the launches of a kernel on device tensors

Unsafe code, used by the `@[implemented_by]` bodies of `Kernel/Run.lean` only:

* `planOf`, `sourceOf`: the plan of a kernel object and its source text for a precision, an integer width and a
  storage of its integer buffers, each computed once per kernel object (`memoFor`). The text is
  `Kernel.toOpenCL`: one text per (kernel, precision, width, storage), independent of the numbers of a launch,
  so the program cache of the runtime builds it once;
* `IntStore.toObj`, `AnyBuf.toObj`, `Ins.objs`: the device buffers of the inputs;
* `DevPlan.launch`: **one launch** (`CLBuffer.launchArgs`): the arguments bound from the roles of
  `Kernel.launchSig`, the device grid as `LaunchSig` says, every output stored into its buffer (a buffer of its
  own, or the buffer of an input: an update in place);
* `runImpl`, `runInPlaceImpl`, `runAllImpl`, `runAllInPlaceImpl`: the bodies of the four launches of `KernelOps`.

**Ownership** (the rule of this library for updates in place, `c/numleanopencl_launch.c`): the buffer of an
output is written in place when the launch holds its only reference, and is copied on the device first when it
is shared (the other holders keep their contents). So a body takes the buffers out of the tensors and of `ins`
and does not mention the tensors or `ins` after that.
-/

public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

/-- The plan of the kernel object `k`, computed once. -/
unsafe def planOf (k : Kernel) : DevPlan := memoFor k 0 fun _ => k.devPlan

/-- The storage of the integer buffers as bits (two per buffer), with the precision and the width: the tag of a
source text of a kernel. `none` for more buffers than fit. -/
def sourceTag (p : Prec) (w : IntW) (istore : List (Nat × Bool)) : Option UInt64 :=
  if istore.length > 30 then none
  else
    let bits := istore.foldl (fun (acc : UInt64) (s : Nat × Bool) =>
      acc * 4 + (if s.1 == 4 then 0 else 2) + (if s.2 then 1 else 0)) 1
    let pw : UInt64 := (match p with | .f32 => 0 | .f64 => 2) + (match w with | .i32 => 0 | .i64 => 1)
    some ((bits * 4 + pw) * 2 + 1)

/-- The source text of the kernel object `k` (`Kernel.toOpenCL`), generated once per precision, width and storage
of the integer buffers: the same `String` object at every launch, which the runtime finds by its address. -/
unsafe def sourceOf (k : Kernel) (p : Prec) (w : IntW) (istore : List (Nat × Bool)) : String :=
  match sourceTag p w istore with
  | some tag => memoFor k tag fun _ => k.toOpenCL p w istore
  | none => k.toOpenCL p w istore

/-- A buffer of integers on the device, with its element size: a host buffer is uploaded (one upload per launch;
keep the buffer on the device with `AnyBuf.toDevice` or `AnyBuf.ofCLInt32` to avoid it), a device buffer is
passed as it is. -/
unsafe def IntStore.toObj : IntStore → CLBufferObj × Nat
  | .i32 b => ((CLBuffer.ofBuffer b).toObj, 4)
  | .i64 b => ((CLBuffer.ofBuffer b).toObj, 8)
  | .u32 b => ((CLBuffer.ofBuffer b).toObj, 4)
  | .u64 b => ((CLBuffer.ofBuffer b).toObj, 8)
  | .dev bytes _ h => (unsafeCast h, bytes)

/-- Where an output of a launch is stored: in the buffer of the input `i`, or in a buffer of its own; with its
number of scalars. -/
inductive OutSlot where
  | input (i m : Nat)
  | fresh (b : CLBufferObj) (m : Nat)

/-- The number `n` rounded up to a multiple of `b`. -/
def roundUp (n b : Nat) : Nat := (n + b - 1) / b * b

/-- **One launch of the generated code** `src` of a kernel with the plan `p`, with the integers `w`: a grid of
`gdims` groups. `ins` are the buffers of the inputs with their element sizes, `sizes` their numbers of elements,
`dims` their extents; `outs` says where every output is stored (an output beyond `outs` is not stored: it gets an
empty buffer); `params` are the machine values of the parameters; `eb` is the size of a real. The result has, for
every entry of `outs`, the buffer that holds that output after the launch.

The device launch is what `Kernel.launchSig` asks for: the axis `a` is the device dimension `rank - 1 - a`; a
kernel without work-groups runs on a global size rounded up (the work items beyond the grid return at once); a
kernel with work-groups runs in work-groups of its own extents, over the grid when the kernel reads its position
from the device, and else over `axesSize gdims` groups along the last axis. -/
unsafe def DevPlan.launch (p : DevPlan) (src options : String) (w : IntW) (eb : Nat) (ins : Array (CLBufferObj × Nat))
    (sizes : Array Nat) (dims : Array (List Nat)) (gdims : List Nat) (outs : Array OutSlot)
    (params : Array (Array ByteArray)) (allIn : Bool) : Array CLBufferObj :=
  let nin := ins.size
  let ebs := ins.map (·.2)
  let bufs := ins.map (·.1)
  -- the buffers of the outputs: the position among the buffers and the number of scalars of each
  let (bufs, ebs, slots) := outs.foldl (init := (bufs, ebs, (#[] : Array (Nat × Nat)))) fun (bufs, ebs, slots) o =>
    match o with
    | .input i m => (bufs, ebs, slots.push (i, m))
    | .fresh b m => (bufs.push b, ebs.push eb, slots.push (bufs.size, m))
  -- an output of the kernel that the launch does not return: an empty buffer, so every store to it is dropped
  let (bufs, ebs, slots) :=
    if slots.size < p.outWidths.size then
      let e : CLBuffer UInt32 := CLBuffer.emptyWithCapacity 0
      (bufs.push e.toObj, ebs.push eb,
        slots ++ Array.replicate (p.outWidths.size - slots.size) (bufs.size, 0))
    else (bufs, ebs, slots)
  let written := (Array.range bufs.size).map fun i => slots.any (·.1 == i)
  let ng := axesSize gdims
  let int (n : Nat) : ByteArray := leInt w (n : Int)
  let (order, scalars) := p.roles.foldl (init := ((#[] : Array Nat), (#[] : Array ByteArray))) fun (order, scalars) role =>
    let sc (b : ByteArray) := (order.push (2 * scalars.size + 1), scalars.push b)
    match role with
    | .input i => (order.push (2 * i), scalars)
    | .output j => (order.push (2 * (slots.getD j (nin, 0)).1), scalars)
    | .inputSize i => sc (int (sizes.getD i 0))
    | .outputSize j => sc (int (slots.getD j (nin, 0)).2)
    | .inputDim i a => sc (int ((dims.getD i []).getD a 1))
    | .groups => sc (int ng)
    | .gridDim a => sc (int (gdims.getD a 1))
    | .param i c => sc ((params.getD i #[]).getD c (le32 0))
    | .inBounds => sc (le32 (if allIn then 1 else 0))
  let D := max p.rank 1
  let (gsz, lsz) : Array Nat × Array Nat :=
    if p.wg.isEmpty then
      if p.grid then
        let b := if D == 1 then 64 else if D == 2 then 8 else 4
        ((Array.range D).map fun d => roundUp (gdims.getD (D - 1 - d) 1) b, #[])
      else ((Array.range D).map fun d => if d == 0 then roundUp ng 64 else 1, #[])
    else
      -- the number of groups along the axis `a`
      let groups (a : Nat) : Nat :=
        if gdims.length ≤ D then gdims.getD a 1 else if a == D - 1 then ng else 1
      ((Array.range D).map fun d => groups (D - 1 - d) * p.wg.getD (D - 1 - d) 1,
        (Array.range D).map fun d => p.wg.getD (D - 1 - d) 1)
  let r := CLBuffer.launchArgs src options Codegen.fnName bufs ebs written scalars order gsz lsz
  slots.extract 0 outs.size |>.map fun s => r[s.1]!

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
  [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]

/-- The device buffers of the inputs, with their element sizes. -/
unsafe def Ins.objs (Γ : List Ty) (ins : Ins KCL Γ) : List (CLBufferObj × Nat) :=
  (Ins.storages Γ ins).map fun s =>
    s.1.elim
      (s.2.elim ((CLBuffer.emptyWithCapacity 0 : CLBuffer UInt32).toObj, 4) IntStore.toObj)
      (fun d => (d.toObj, CLReal.elemBytes K))

/-- The tensor of `m` scalars whose storage is the buffer `b` (the buffer of an output after a launch). -/
unsafe def tensorOf (m : Nat) (b : CLBufferObj) : Tensor KCL (Fin m) :=
  let buf : CLBuffer K := CLBuffer.ofObj K b
  if h : buf.size = m then ⟨buf, by simpa using h⟩ else Tensor.ofFn fun _ => 0

/-- The buffers of the tensors of the outputs, as outputs with buffers of their own. -/
unsafe def Outs.slots {ms : List Nat} (outs : Outs KCL ms) : List OutSlot :=
  (Outs.storages outs).map fun s => .fresh s.1.toObj s.2

/-- The tensors of the outputs from their buffers after a launch. -/
unsafe def Outs.ofObjs : (ms : List Nat) → List CLBufferObj → Outs KCL ms
  | [], _ => ()
  | m :: ms, b :: bs => (tensorOf m b, Outs.ofObjs ms bs)
  | _ :: ms, [] => (Tensor.ofFn fun _ => 0, Outs.ofObjs ms [])

/-- The decision of a launch (`Kernel.deviceWidth`) with the plan of the kernel object: `none` also for a
work-group that the device cannot launch. -/
unsafe def deviceWidthOf (p : DevPlan) (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims ms : List Nat) : Option IntW :=
  if p.wg.isEmpty || p.lsize ≤ maxLocalSize () then
    p.width (k.atoms params (Ins.views k.sig.bufs ins) gdims (p.osizes ms) (Ins.emags k.sig.bufs ins)) gdims
  else none

/-- The launch stores nothing: no group, no work item in a group, or no scalar in any output. -/
def nothingToDo (p : DevPlan) (gdims ms : List Nat) : Bool :=
  axesSize gdims == 0 || p.lsize == 0 || ms.all (· == 0) || p.outWidths.isEmpty

/-- What a launch takes from the kernel, the parameters and the inputs: the source text and the build options,
the machine values of the parameters, and the buffers of the inputs with their numbers of elements and their
extents. -/
structure Prep where
  src : String
  options : String
  eb : Nat
  args : Array (Array ByteArray)
  sizes : Array Nat
  dims : Array (List Nat)
  objs : Array (CLBufferObj × Nat)

/-- The source and the arguments of a launch of `k` with the integers `w` on the inputs `ins`. After it a body
does not mention `ins` again, so that the launch holds the only reference to the buffer of an input that it
stores into. -/
unsafe def prepare (k : Kernel) (w : IntW) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) : Prep :=
  { src := sourceOf k (CLReal.prec K) w (Ins.istore k.sig.bufs ins)
    options := CLReal.options K
    eb := CLReal.elemBytes K
    args := (Env.toArgs (K := K) w k.sig.params params).toArray
    sizes := (Ins.sizes k.sig.bufs ins).toArray
    dims := (Ins.dimss k.sig.bufs ins).toArray
    objs := (Ins.objs k.sig.bufs ins).toArray }

/-- The launch of the generated code on prepared inputs, with the outputs stored as `outs` says
(`DevPlan.launch`). -/
unsafe def Prep.launch (x : Prep) (p : DevPlan) (w : IntW) (gdims : List Nat) (outs : Array OutSlot)
    (allIn : Bool) : Array CLBufferObj :=
  p.launch x.src x.options w x.eb x.objs x.sizes x.dims gdims outs x.args allIn

/-! ### The launches

The four launches without the proofs that `KernelOps` demands (`Kernel.runUnchecked`, …): what a launch does is
the same with or without them, since they are erased. They are named so that a test of the generated code can
launch a kernel whose independence it has not proved, and compare with the interpreter. -/

/-- One launch that stores into the buffer of `init` (the body of `runCL`, without the proof). -/
unsafe def Kernel.runUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {m : Nat} (init : Tensor KCL (Fin m)) : Tensor KCL (Fin m) :=
  let p := planOf k
  if nothingToDo p gdims [m] then init
  else
    match deviceWidthOf p k params ins gdims [m] with
    | some w =>
      let allIn := k.deviceAllIn params ins gdims [m]
      let slots := #[OutSlot.fresh init.data.toObj m]
      let x := prepare k w params ins
      tensorOf m (x.launch p w gdims slots allIn)[0]!
    | none => dbgTrace (slowMessage p gdims) fun _ => k.evalTensor params ins gdims init

/-- One launch that reads and stores into the buffer of the input `j` (the body of `runInPlaceCL`, without the
proofs). -/
unsafe def Kernel.runInPlaceUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (j : Var k.sig.bufs .real) : Tensor KCL (Fin (ins.get j).size) :=
  let p := planOf k
  let m := (ins.get j).size
  if nothingToDo p gdims [m] then (ins.get j).tensor
  else
    match deviceWidthOf p k params ins gdims [m] with
    | some w =>
      let allIn := k.deviceAllIn params ins gdims [m]
      let slots := #[OutSlot.input j.idx m]
      let x := prepare k w params ins
      (tensorOf m (x.launch p w gdims slots allIn)[0]! : Tensor KCL (Fin m))
    | none => dbgTrace (slowMessage p gdims) fun _ => k.evalTensor params ins gdims (ins.get j).tensor

/-- One launch that stores into the buffers of all the outputs (the body of `runAllCL`, without the proof). -/
unsafe def Kernel.runAllUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {ms : List Nat} (inits : Outs KCL ms) : Outs KCL ms :=
  let p := planOf k
  if nothingToDo p gdims ms then inits
  else
    match deviceWidthOf p k params ins gdims ms with
    | some w =>
      let allIn := k.deviceAllIn params ins gdims ms
      let slots := (Outs.slots inits).toArray
      let x := prepare k w params ins
      Outs.ofObjs ms (x.launch p w gdims slots allIn).toList
    | none => dbgTrace (slowMessage p gdims) fun _ => k.evalAll params ins gdims inits

/-- The declared outputs as the outputs of a launch: a tensor of its own, or the buffer of an input. -/
unsafe def OutDecl.slots {Γ : List Ty} (ins : Ins KCL Γ) (ds : List (OutDecl Γ)) (inits : OutDecl.Inits KCL ds) :
    List OutSlot :=
  (OutDecl.places ins ds inits).map fun s => s.1.elim (fun d => .fresh d.toObj s.2) (fun i => .input i s.2)

/-- One launch that stores every output as declared (the body of `runAllInPlaceCL`, without the proofs). -/
unsafe def Kernel.runAllInPlaceUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits KCL ds) :
    Outs KCL (OutDecl.sizes ins ds) :=
  let p := planOf k
  let ms := OutDecl.sizes ins ds
  if nothingToDo p gdims ms then OutDecl.outs ins ds inits
  else
    match deviceWidthOf p k params ins gdims ms with
    | some w =>
      let allIn := k.deviceAllIn params ins gdims ms
      let slots := (OutDecl.slots ins ds inits).toArray
      let x := prepare k w params ins
      (Outs.ofObjs ms (x.launch p w gdims slots allIn).toList : Outs KCL ms)
    | none => dbgTrace (slowMessage p gdims) fun _ => k.evalAll params ins gdims (OutDecl.outs ins ds inits)

/-- Run-time body of `runCL`. -/
unsafe def runImpl (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat)
    {m : Nat} (init : Tensor KCL (Fin m)) (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims m) :
    Tensor KCL (Fin m) :=
  k.runUnchecked params ins gdims init

/-- Run-time body of `runInPlaceCL`. -/
unsafe def runInPlaceImpl (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (j : Var k.sig.bufs .real)
    (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims (ins.get j).size)
    (_ : k.InPlace params (Ins.views k.sig.bufs ins) gdims j.idx (ins.get j).size) :
    Tensor KCL (Fin (ins.get j).size) :=
  k.runInPlaceUnchecked params ins gdims j

/-- Run-time body of `runAllCL`. -/
unsafe def runAllImpl (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat)
    {ms : List Nat} (inits : Outs KCL ms) (_ : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms) :
    Outs KCL ms :=
  k.runAllUnchecked params ins gdims inits

/-- Run-time body of `runAllInPlaceCL`. -/
unsafe def runAllInPlaceImpl (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits KCL ds)
    (_ : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (_ : k.InPlaceAll params ins gdims ds) : Outs KCL (OutDecl.sizes ins ds) :=
  k.runAllInPlaceUnchecked params ins gdims ds inits

end

end NumLean.KernelLang
