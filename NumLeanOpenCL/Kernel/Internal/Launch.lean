module

public import NumLeanOpenCL.Kernel.Plan
public import NumLeanOpenCL.Unsafe.Launch

/-!
# Run-time bodies of the launches of a kernel on device tensors

Unsafe code, used by the `@[implemented_by]` bodies of `Kernel/Run.lean` only:

* `planOf`, `sourceOf`: the plan of a kernel and its source text for a precision, an integer width and a
  storage of its integer buffers, each computed once per kernel (`memoFor`: by the address of the kernel object,
  or by its structure). The text is
  `Kernel.toOpenCL`: one text per (kernel, precision, width, storage), independent of the numbers of a launch,
  so the program cache of the runtime builds it once;
* `decisionOf`: the machine integers and the flag `all_in` of a launch, computed once per kernel and numbers of
  the launch (`launchNums`);
* `IntStore.toObj`, `AnyBuf.toObj`, `Ins.objs`: the device buffers of the inputs;
* `freshObj`: the buffer of a fresh output, uninitialised or filled with zeros on the device;
* `DevPlan.launch`: **one launch** (`CLBuffer.launchArgs`): the arguments bound from the roles of
  `Kernel.launchSig`, the device grid as `LaunchSig` says, every output stored into its buffer (a buffer of its
  own, or the buffer of an input: an update in place);
* `runImpl`, `runInPlaceImpl`, `runAllImpl`, `runAllInPlaceImpl`, `runNewImpl`, `runNewCoveredImpl`, `runAllNewImpl`,
  `runInPlaceArrImpl`: the bodies of the launches of `KernelOps`.

**Ownership** (the rule of this library for updates in place, `c/numleanopencl_launch.c`): the buffer of an
output is written in place when the launch holds its only reference, and is copied on the device first when it
is shared (the other holders keep their contents). So a body takes the buffers out of the tensors and of `ins`
and does not mention the tensors or `ins` after that.
-/

public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

/-- The plan of the kernel `k`, computed once: `memoFor` finds it by the address of the kernel object, or else by
the structure of the kernel (a kernel that is built again at every call, as `StoreKernel.toKernel` of a store
kernel that is a constant, costs one walk of its tree, not the analysis of its integers). The plan keeps the
kernel object it was made for (`DevPlan.kernel`), which is the key of the source texts. -/
unsafe def planOf (k : Kernel) : DevPlan := memoFor k 0 fun _ => k.devPlan

/-- The storage of the integer buffers as bits (two per buffer), with the precision and the width: the tag of a
source text of a kernel. `none` for more buffers than fit. -/
def sourceTag (p : Prec) (w : IntW) (istore : List (Nat × Bool)) (onto : Option Nat := none) : Option UInt64 :=
  if istore.length > 24 || onto.any (· ≥ 15) then none
  else
    let bits := istore.foldl (fun (acc : UInt64) (s : Nat × Bool) =>
      acc * 4 + (if s.1 == 4 then 0 else 2) + (if s.2 then 1 else 0)) 1
    let pw : UInt64 := (match p with | .f32 => 0 | .f64 => 2) + (match w with | .i32 => 0 | .i64 => 1)
    -- the form of the text: `0` for an output of its own, `j + 1` for the output in the buffer of the input `j`
    let al : UInt64 := match onto with
      | none => 0
      | some j => j.toUInt64 + 1
    some (((bits * 16 + al) * 4 + pw) * 2 + 1)

/-- The device text of the kernel of a plan with its integers by value packed (`packText` of
`Kernel.toOpenCL`) and `true`, or the text as NumLean prints it and `false` when it cannot be packed. -/
def DevPlan.text (plan : DevPlan) (p : Prec) (w : IntW) (istore : List (Nat × Bool))
    (onto : Option Nat := none) : String × Bool :=
  let src := plan.kernel.toOpenCL p w istore
  match packText src w (plan.packs.toList.count true) plan.entryIn.isSome onto with
  | some t => (t, true)
  | none => (src, false)

/-- The source text of the kernel of a plan (`DevPlan.text`), generated once per precision, width and storage
of the integer buffers: the same `String` object at every launch, which the runtime finds by its address; and
whether its integers are packed. -/
unsafe def sourceOf (plan : DevPlan) (p : Prec) (w : IntW) (istore : List (Nat × Bool))
    (onto : Option Nat := none) : String × Bool :=
  match sourceTag p w istore onto with
  | some tag => memoFor plan.kernel tag fun _ => plan.text p w istore onto
  | none => plan.text p w istore onto

/-- A buffer of integers on the device, with its element size: a host buffer is uploaded (one upload per launch;
keep the buffer on the device with `AnyBuf.toDevice` or `AnyBuf.ofCLInt32` to avoid it), a device buffer is
passed as it is. -/
unsafe def IntStore.toObj : IntStore → CLBufferObj × Nat
  | .i32 b => ((CLBuffer.ofBuffer b).toObj, 4)
  | .i64 b => ((CLBuffer.ofBuffer b).toObj, 8)
  | .u32 b => ((CLBuffer.ofBuffer b).toObj, 4)
  | .u64 b => ((CLBuffer.ofBuffer b).toObj, 8)
  | .dev bytes _ h => (unsafeCast h, bytes)

/-- Where an output of a launch is stored: in the buffer of the input `i`, or in the buffer number `f` of the
buffers of the launch that are not inputs; with its number of scalars. -/
inductive OutSlot where
  | input (i m : Nat)
  | fresh (f m : Nat)

/-- The number `n` rounded up to a multiple of `b`. -/
def roundUp (n b : Nat) : Nat := (n + b - 1) / b * b

/-- **One launch of the generated code** `src` of a kernel with the plan `p`, with the integers `w`: a grid of
`gdims` groups. `bufs` are the buffers of the launch: those of the `nin` inputs, then the buffers of the outputs
that have one of their own; `ebs` are their element sizes, `sizes` the numbers of elements of the inputs, `dims`
their extents; `outs` says where every output is stored (an output beyond `outs` is not stored: it gets an empty
buffer); `params` are the machine values of the parameters. The result has, for every
entry of `outs`, the buffer that holds that output after the launch.

**`bufs` must hold the only reference to a buffer that is to be written in place** (`CLBuffer.launchArgs`): this
function passes the array on and keeps nothing else that holds a buffer, and its callers build the array from
values that are dead after it.

The device launch is what `Kernel.launchSig` asks for: the axis `a` is the device dimension `rank - 1 - a`; a
kernel without work-groups runs on a global size rounded up (the work items beyond the grid return at once); a
kernel with work-groups runs in work-groups of its own extents, over the grid when the kernel reads its position
from the device, and else over `axesSize gdims` groups along the last axis. -/
unsafe def DevPlan.launch (p : DevPlan) (src options : String) (packed onto : Bool) (w : IntW)
    (bufs : Array CLBufferObj)
    (ebs : Array Nat) (nin : Nat) (sizes : Array Nat) (dims : Array (List Nat)) (gdims : List Nat)
    (outs : Array OutSlot) (params : Array (Array (ByteArray × Option CLBufferObj))) (allIn : Bool) :
    Array CLBufferObj :=
  let nouts := outs.size
  -- the position among the buffers and the number of scalars of every output
  let slots : Array (Nat × Nat) := outs.map fun
    | .input i m => (i, m)
    | .fresh f m => (nin + f, m)
  -- an output of the kernel that the launch does not return: an empty buffer, so every store to it is dropped
  let (bufs, ebs, slots) :=
    if slots.size < p.outWidths.size then
      let e : CLBuffer UInt32 := CLBuffer.emptyWithCapacity 0
      (bufs.push e.toObj, ebs.push 4,
        slots ++ Array.replicate (p.outWidths.size - slots.size) (bufs.size, 0))
    else (bufs, ebs, slots)
  let written := (Array.range bufs.size).map fun i => slots.any (·.1 == i)
  let ng := axesSize gdims
  let int (n : Nat) : ByteArray := leInt w (n : Int)
  -- the arguments in the order of the text: with the packed text (`packText`) the integers by value are taken
  -- out, in order, into `ints`, and follow the other arguments in packs of 16 (each widened to the integer of
  -- the launch)
  let wb : Nat := match w with
    | .i32 => 4
    | .i64 => 8
  -- the pointers of the `real` parameters of the packed text (`packText`): the buffer of a pending scalar, or an
  -- empty buffer (a null pointer) for a host one; they follow the buffers of the launch
  let nb0 := bufs.size
  let (order, scalars, ints, extra) := p.roles.zipIdx.foldl
      (init := ((#[] : Array Nat), (#[] : Array ByteArray), (#[] : Array ByteArray), (#[] : Array (CLBufferObj × Nat))))
      fun (order, scalars, ints, extra) (role, r) =>
    let sc (b : ByteArray) : Array Nat × Array ByteArray × Array ByteArray × Array (CLBufferObj × Nat) :=
      if packed && p.packs.getD r false then
        (order, scalars, ints.push (b ++ ByteArray.mk (Array.replicate (wb - b.size) 0)), extra)
      else (order.push (2 * scalars.size + 1), scalars.push b, ints, extra)
    match role with
    | .input i => (order.push (2 * i), scalars, ints, extra)
    | .output j =>
      if onto then (order, scalars, ints, extra) else (order.push (2 * (slots.getD j (nin, 0)).1), scalars, ints, extra)
    | .inputSize i => sc (int (sizes.getD i 0))
    | .outputSize j => sc (int (slots.getD j (nin, 0)).2)
    | .inputDim i a => sc (int ((dims.getD i []).getD a 1))
    | .groups => sc (int ng)
    | .gridDim a => sc (int (gdims.getD a 1))
    | .param i c =>
      let (b, o) := (params.getD i #[]).getD c (le32 0, none)
      if packed && p.reals.getD r false then
        let ptr : CLBufferObj := o.getD (CLBuffer.emptyWithCapacity 0 : CLBuffer UInt32).toObj
        ((order.push (2 * scalars.size + 1)).push (2 * (nb0 + extra.size)), scalars.push b, ints, extra.push (ptr, if o.isSome then b.size else 4))
      else sc b
    | .inBounds => sc (le32 (if allIn then 1 else 0))
  let (order, scalars) := (List.range ((ints.size + 15) / 16)).foldl (init := (order, scalars))
    fun (order, scalars) j =>
      let pk := (ints.extract (16 * j) (16 * j + 16)).foldl (· ++ ·) ByteArray.empty
      let pk := pk ++ ByteArray.mk (Array.replicate (16 * wb - pk.size) 0)
      (order.push (2 * scalars.size + 1), scalars.push pk)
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
  let ebs := ebs ++ extra.map (·.2)
  let written := written ++ extra.map fun _ => false
  let bufs := bufs ++ extra.map (·.1)
  let r := CLBuffer.launchArgs src options (p.entry allIn) bufs ebs written scalars order gsz lsz allIn
  slots.extract 0 nouts |>.map fun s => r[s.1]!

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
  [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]

/-- A `real` parameter as an argument: with `pend` (the packed text) a pending scalar is its buffer, read on the
device (the value is zeros), and a host scalar its bytes; without `pend` its bytes (a pending scalar is read
back: one sync). -/
unsafe def realArg (pend : Bool) (x : KCL) : ByteArray × Option CLBufferObj :=
  if pend && CLBuffer.scalarPending x then (ByteArray.mk (Array.replicate (CLReal.elemBytes K) 0), some (unsafeCast x))
  else (CLReal.bytes (OpenCLType.toHost x : K), none)

/-- **The by-value arguments of the parameters** (`Env.toArgs`), with the pointer of every `real` of the packed
text (`pend`): a pending device scalar is not read back. -/
unsafe def Env.toArgsP (w : IntW) (pend : Bool) : (Γ : List Ty) → Env KCL Γ → List (Array (ByteArray × Option CLBufferObj))
  | [], _ => []
  | .real :: Γ, ρ => #[realArg (K := K) pend ρ.1] :: Env.toArgsP w pend Γ ρ.2
  | .arr s :: Γ, ρ =>
    (Array.ofFn fun (k : Fin s.numel) => realArg (K := K) pend ((ρ.1 : SmallTensor KCL s).getFlat k))
      :: Env.toArgsP w pend Γ ρ.2
  | τ :: Γ, ρ => ((Env.toArgs (K := K) w [τ] (ρ.1, ())).headD #[]).map (·, none) :: Env.toArgsP w pend Γ ρ.2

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

/-- The buffers of the tensors of the outputs. -/
unsafe def Outs.objs {ms : List Nat} (outs : Outs KCL ms) : Array CLBufferObj :=
  ((Outs.storages outs).map fun s => s.1.toObj).toArray

/-- The tensors of the outputs from their buffers after a launch. -/
unsafe def Outs.ofObjs : (ms : List Nat) → List CLBufferObj → Outs KCL ms
  | [], _ => ()
  | m :: ms, b :: bs => (tensorOf m b, Outs.ofObjs ms bs)
  | _ :: ms, [] => (Tensor.ofFn fun _ => 0, Outs.ofObjs ms [])

/-- The decision of a launch (`Kernel.deviceWidth`) with the plan of the kernel object: the polynomial of the
plan at the numbers of the launch, and else the analysis of this launch (`Kernel.launchWidthAt`: once per
launch, for the kernels without a polynomial). `none` also for a work-group that the device cannot launch. -/
unsafe def deviceWidthOf (p : DevPlan) (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims ms : List Nat) : Option IntW :=
  if p.wg.isEmpty || p.lsize ≤ maxLocalSize () then
    if p.runs gdims then
      match p.width
          (k.atoms params (Ins.views k.sig.bufs ins) gdims (p.osizes ms) (Ins.emags k.sig.bufs ins)) with
      | some w => some w
      | none => k.launchWidthAt params ins gdims (p.osizes ms)
    else none
  else dbgTrace s!"NumLeanOpenCL: a work-group of {p.lsize} work items is more than the device has" fun _ => none

/-- The flag `all_in` of a launch (`Kernel.deviceAllIn`) with the plan of the kernel object: the conditions of
the plan at the numbers of the launch. -/
unsafe def deviceAllInOf (p : DevPlan) (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims ms : List Nat) : Bool :=
  match p.conds with
  | none => false
  | some cs =>
    k.condsHold cs params (Ins.views k.sig.bufs ins) gdims (p.osizes ms) (Ins.emags k.sig.bufs ins)
      (Ins.enonneg k.sig.bufs ins)

/-- The `int` parameters of an environment, in order (the other parameters are not numbers of a launch). -/
def Env.intList : (Γ : List Ty) → Env KCL Γ → List Int
  | [], _ => []
  | .int :: Γ, ρ => (ρ.1 : Int) :: Env.intList Γ ρ.2
  | .real :: Γ, ρ => Env.intList Γ ρ.2
  | .bool :: Γ, ρ => Env.intList Γ ρ.2
  | .uint _ :: Γ, ρ => Env.intList Γ ρ.2
  | .iarr _ :: Γ, ρ => Env.intList Γ ρ.2
  | .arr _ :: Γ, ρ => Env.intList Γ ρ.2

/-- **The numbers of a launch**: everything that the decisions of a launch read from the parameters and the
inputs: the grid, the numbers of scalars of the outputs, the sizes and the extents of the inputs, the `int`
parameters, and the proved range of every buffer of integers. `Kernel.deviceWidth` and `Kernel.deviceAllIn` are
functions of the kernel and of these numbers (`Kernel.atoms`, `Kernel.launchAt`, `Kernel.condsHold` read nothing
else), so their values are kept by them (`decisionOf`). The lists are separated by `-1`, which is no size. -/
def launchNums (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims ms : List Nat) :
    List Int :=
  let nat (l : List Nat) (rest : List Int) : List Int := l.foldr (fun n acc => (n : Int) :: acc) (-1 :: rest)
  let er : List Int := (Ins.eranges k.sig.bufs ins).foldr
    (fun o acc => match o with
      | some i => 1 :: i.lo :: i.hi :: acc
      | none => 0 :: acc) []
  nat gdims (nat ms (nat (Ins.sizes k.sig.bufs ins)
    ((Ins.dimss k.sig.bufs ins).foldr (fun d acc => nat d acc) (-1 :: (Env.intList k.sig.params params ++ (-1 :: er))))))

/-- **The decisions of a launch**: the machine integers (`deviceWidthOf`) and the flag `all_in`
(`deviceAllInOf`), computed once per kernel object and numbers of the launch (`launchNums`) while the entry stays
in the memo of the runtime: a launch that is repeated with the same sizes (a loop of a solver) evaluates no
polynomial and no condition. The entry is found by a hash of the numbers and kept with the numbers themselves,
which are compared: a different launch with the same hash is computed as it is. -/
unsafe def decisionOf (p : DevPlan) (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims ms : List Nat) : Option IntW × Bool :=
  let nums := launchNums k params ins gdims ms
  let h : UInt64 := nums.foldl (fun acc x => mixHash acc (hash x)) 7
  let compute (_ : Unit) : Option IntW × Bool :=
    match deviceWidthOf (K := K) p k params ins gdims ms with
    | some w => (some w, deviceAllInOf p k params ins gdims ms)
    | none => (none, false)
  -- an even tag that is not `0`: the tags of the plan (`0`) and of the source texts (odd) are others
  let e : List Int × Option IntW × Bool := memoFor p.kernel ((h ||| 1) <<< 1) fun _ => (nums, compute ())
  if e.1 == nums then e.2 else compute ()

/-- A fresh buffer of `m` scalars for an output of a launch: uninitialised when the launch stores every scalar
(`covered`), and else filled with zeros on the device (one allocation, one fill launch, no sync). -/
unsafe def freshObj (m : Nat) (covered : Bool) : CLBufferObj :=
  if covered then unsafeCast (CLBuffer.uninit m : CLBuffer (Uninitialized e))
  else (CLBuffer.replicate m (OpenCLType.toHost (0 : KCL) : K)).toObj

/-- The launch stores nothing: no group, no work item in a group, or no scalar in any output. -/
def nothingToDo (p : DevPlan) (gdims ms : List Nat) : Bool :=
  axesSize gdims == 0 || p.lsize == 0 || ms.all (· == 0) || p.outWidths.isEmpty

/-- What a launch takes from the kernel, the parameters and the inputs, besides the buffers: the source text and
the build options, the machine values of the parameters, the numbers of elements and the extents of the
inputs. It holds no buffer. -/
structure Prep where
  src : String
  /-- The integers by value of the text are packed (`packText`). -/
  packed : Bool
  /-- The text is the form for a launch that stores into the buffer of an input: the output is no argument. -/
  onto : Bool
  options : String
  eb : Nat
  /-- The machine values of the parameters; a `real` of the packed text also has its pointer (`packText`). -/
  args : Array (Array (ByteArray × Option CLBufferObj))
  sizes : Array Nat
  dims : Array (List Nat)

/-- The source and the arguments of a launch of `k` with the integers `w` on the inputs `ins`. -/
unsafe def prepare (p : DevPlan) (k : Kernel) (w : IntW) (params : Env KCL k.sig.params)
    (ins : Ins KCL k.sig.bufs) (onto : Option Nat := none) : Prep :=
  let t := sourceOf p (CLReal.prec K) w (Ins.istore k.sig.bufs ins) onto
  { src := t.1
    packed := t.2
    onto := onto.isSome && t.2
    options := CLReal.options K
    eb := CLReal.elemBytes K
    args := (Env.toArgsP (K := K) w t.2 k.sig.params params).toArray
    sizes := (Ins.sizes k.sig.bufs ins).toArray
    dims := (Ins.dimss k.sig.bufs ins).toArray }

/-- The launch of the generated code on the buffers `io` of the inputs (with their element sizes) and the
buffers `fresh` of the outputs that have one of their own, with the outputs stored as `outs` says
(`DevPlan.launch`). Inlined into the bodies below, where `io` and `fresh` are values that are dead after it: the
array of the launch then holds the only reference of this code to every buffer. -/
@[inline] unsafe def Prep.launch (x : Prep) (p : DevPlan) (w : IntW) (gdims : List Nat)
    (io : List (CLBufferObj × Nat)) (fresh : Array CLBufferObj) (outs : Array OutSlot) (allIn : Bool) :
    Array CLBufferObj :=
  let ebs := (io.map (·.2)).toArray ++ fresh.map fun _ => x.eb
  let nin := io.length
  let bufs := (io.map (·.1)).toArray ++ fresh
  p.launch x.src x.options x.packed x.onto w bufs ebs nin x.sizes x.dims gdims outs x.args allIn

/-! ### The launch by the runtime

`CLBuffer.kfast` makes a launch from the objects of the kernel language when the runtime has the plan of the
kernel object and the decision of a launch with the same numbers. The bodies below call it first; on a miss they
run the driver above, which hands the runtime the plan (`planFast`) and its decision (`Prep.decided`) for the
next launch. So the driver above is what a launch does, and `kfast` is a second implementation of it for the
launches it has already decided. -/

/-- The precision as the runtime numbers it. -/
def precTag : Prec → UInt8
  | .f32 => 0
  | .f64 => 1

/-- The plan of `k` (`planOf`); when `k` is the kernel object the plan was made for (an object that lasts: a
constant, an entry of a table), the runtime is given the plan for `CLBuffer.kfast`. -/
unsafe def planFast (tag : UInt8) (k : Kernel) : DevPlan :=
  let p := planOf k
  if ptrAddrUnsafe p.kernel == ptrAddrUnsafe k then CLBuffer.kfastRegister k tag p.fast p else p

/-- `x`, after the runtime was given the decision (`w`, `allIn`) of the launch of `k` with these arguments
(`CLBuffer.kfastDecide`; `mode` and `jm` as for `CLBuffer.kfast`). -/
unsafe def Prep.decided (x : Prep) (tag : UInt8) (p : DevPlan) (k : Kernel) (params : Env KCL k.sig.params)
    (ins : Ins KCL k.sig.bufs) (gdims : List Nat) (mode : UInt8) (jm : Nat) (w : IntW) (allIn : Bool) : Prep :=
  let w64 : UInt8 := match w with
    | .i32 => 0
    | .i64 => 1
  let flag : UInt8 := if allIn then 1 else 0
  let pk : UInt8 := (if x.packed then 1 else 0) + (if x.onto then 2 else 0)
  { x with src := CLBuffer.kfastDecide k tag params ins gdims mode jm w64 flag pk x.options (p.entry allIn) x.src }

/-! ### The launches

The four launches without the proofs that `KernelOps` demands (`Kernel.runUnchecked`, …): what a launch does is
the same with or without them, since they are erased. They are named so that a test of the generated code can
launch a kernel whose independence it has not proved, and compare with the interpreter. -/

/-- One launch that stores into the buffer of `init` (the body of `runCL`, without the proof). `inBounds`:
`none` for the instances (the flag `all_in` is `Kernel.deviceAllIn`); `some b` for the tests of the generated
code, which choose the copy to run: with `some true` the caller states that every load and every store of the
launch is inside its buffer, and with `some false` the code with bounds tests runs. -/
unsafe def Kernel.runDriver (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {m : Nat} (init : Tensor KCL (Fin m)) (inBounds : Option Bool := none) :
    Tensor KCL (Fin m) :=
  let p := if inBounds.isNone then planFast (precTag (CLReal.prec K)) k else planOf k
  if nothingToDo p gdims [m] then init
  else
    match decisionOf (K := K) p k params ins gdims [m] with
    | (some w, allIn) =>
      let x := prepare p k w params ins
      let x := if inBounds.isNone then x.decided (precTag (CLReal.prec K)) p k params ins gdims 0 m w allIn else x
      let allIn := inBounds.getD allIn
      let io := Ins.objs k.sig.bufs ins
      tensorOf m (x.launch p w gdims io #[init.data.toObj] #[.fresh 0 m] allIn)[0]!
    | (none, _) => dbgTrace (slowMessage p gdims) fun _ => k.evalTensor params ins gdims init

@[inherit_doc Kernel.runDriver]
unsafe def Kernel.runUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {m : Nat} (init : Tensor KCL (Fin m)) (inBounds : Option Bool := none) :
    Tensor KCL (Fin m) :=
  if inBounds.isSome then k.runDriver params ins gdims init inBounds
  else
    let r := CLBuffer.kfast k (precTag (CLReal.prec K)) params ins gdims 0 m init.data.toObj
    if r.isHit then tensorOf m r.out
    else k.runDriver params (@CLBuffer.KFast.ins _ ⟨unsafeCast ()⟩ r) gdims (tensorOf (K := K) m r.out)

/-- One launch that reads and stores into the buffer of the input `j` (the body of `runInPlaceCL`, without the
proofs). -/
unsafe def Kernel.runInPlaceDriver (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (j : Var k.sig.bufs .real) : Tensor KCL (Fin (ins.get j).size) :=
  let p := planFast (precTag (CLReal.prec K)) k
  let m := (ins.get j).size
  if nothingToDo p gdims [m] then (ins.get j).tensor
  else
    match decisionOf (K := K) p k params ins gdims [m] with
    | (some w, allIn) =>
      let x := (prepare p k w params ins (if p.outWidths.size == 1 then some j.idx else none)).decided
        (precTag (CLReal.prec K)) p k params ins gdims 1 j.idx w allIn
      let io := Ins.objs k.sig.bufs ins
      (tensorOf m (x.launch p w gdims io #[] #[.input j.idx m] allIn)[0]! : Tensor KCL (Fin m))
    | (none, _) => dbgTrace (slowMessage p gdims) fun _ => k.evalTensor params ins gdims (ins.get j).tensor

@[inherit_doc Kernel.runInPlaceDriver]
unsafe def Kernel.runInPlaceUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (j : Var k.sig.bufs .real) : Tensor KCL (Fin (ins.get j).size) :=
  let m := (ins.get j).size
  let r := CLBuffer.kfast k (precTag (CLReal.prec K)) params ins gdims 1 j.idx (unsafeCast ())
  if r.isHit then unsafeCast (tensorOf (K := K) m r.out)
  else unsafeCast (k.runInPlaceDriver (K := K) params (@CLBuffer.KFast.ins _ ⟨unsafeCast ()⟩ r) gdims j)

/-- One launch that stores into the buffers of all the outputs (the body of `runAllCL`, without the proof). -/
unsafe def Kernel.runAllUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {ms : List Nat} (inits : Outs KCL ms) : Outs KCL ms :=
  let p := planOf k
  if nothingToDo p gdims ms then inits
  else
    match decisionOf (K := K) p k params ins gdims ms with
    | (some w, allIn) =>
      let x := prepare p k w params ins
      let io := Ins.objs k.sig.bufs ins
      let slots := (ms.zipIdx.map fun (m, f) => OutSlot.fresh f m).toArray
      Outs.ofObjs ms (x.launch p w gdims io (Outs.objs inits) slots allIn).toList
    | (none, _) => dbgTrace (slowMessage p gdims) fun _ => k.evalAll params ins gdims inits

/-- The buffers of the declared outputs that have a tensor of their own, in order. -/
unsafe def OutDecl.objs {Γ : List Ty} (ins : Ins KCL Γ) (ds : List (OutDecl Γ)) (inits : OutDecl.Inits KCL ds) :
    Array CLBufferObj :=
  ((OutDecl.places ins ds inits).filterMap fun s => s.1.elim (fun d => some d.toObj) (fun _ => none)).toArray

/-- The declared outputs as the outputs of a launch: the buffer of its own tensor (numbered in order), or the
buffer of an input. -/
def OutDecl.slots {Γ : List Ty} (sizes : List Nat) : List (OutDecl Γ) → Nat → List OutSlot
  | [], _ => []
  | .fresh m :: ds, f => .fresh f m :: OutDecl.slots sizes ds (f + 1)
  | .buf v :: ds, f => .input v.idx (sizes.getD v.idx 0) :: OutDecl.slots sizes ds f

/-- One launch that stores every output as declared (the body of `runAllInPlaceCL`, without the proofs). -/
unsafe def Kernel.runAllInPlaceUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits KCL ds) :
    Outs KCL (OutDecl.sizes ins ds) :=
  let p := planOf k
  let ms := OutDecl.sizes ins ds
  if nothingToDo p gdims ms then OutDecl.outs ins ds inits
  else
    match decisionOf (K := K) p k params ins gdims ms with
    | (some w, allIn) =>
      let x := prepare p k w params ins
      let slots := (OutDecl.slots (Γ := k.sig.bufs) x.sizes.toList ds 0).toArray
      let fresh := OutDecl.objs ins ds inits
      let io := Ins.objs k.sig.bufs ins
      (Outs.ofObjs ms (x.launch p w gdims io fresh slots allIn).toList : Outs KCL ms)
    | (none, _) => dbgTrace (slowMessage p gdims) fun _ => k.evalAll params ins gdims (OutDecl.outs ins ds inits)

/-- One launch into a fresh output of `m` scalars (the body of `runNewCL`, without the proof): one allocation,
no zeros when the launch stores every scalar (`DevPlan.fresh`, or `covered`: the caller's proof of
`Kernel.runNewCovered`), and else one fill on the device. -/
unsafe def Kernel.runNewDriver (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (m : Nat) (covered : Bool := false) : Tensor KCL (Fin m) :=
  let p := planFast (precTag (CLReal.prec K)) k
  if nothingToDo p gdims [m] then tensorOf (K := K) m (freshObj (K := K) (KCL := KCL) m false)
  else
    match decisionOf (K := K) p k params ins gdims [m] with
    | (some w, allIn) =>
      let x := (prepare p k w params ins).decided (precTag (CLReal.prec K)) p k params ins gdims 2 m w allIn
      let io := Ins.objs k.sig.bufs ins
      let out := freshObj (K := K) (KCL := KCL) m (covered || p.fresh (axesSize gdims) 0 m)
      tensorOf m (x.launch p w gdims io #[out] #[.fresh 0 m] allIn)[0]!
    | (none, _) =>
      dbgTrace (slowMessage p gdims) fun _ =>
        k.evalTensor params ins gdims (tensorOf (K := K) m (freshObj (K := K) (KCL := KCL) m false))

@[inherit_doc Kernel.runNewDriver]
unsafe def Kernel.runNewUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (m : Nat) (covered : Bool := false) : Tensor KCL (Fin m) :=
  let r := CLBuffer.kfast k (precTag (CLReal.prec K)) params ins gdims (if covered then 3 else 2) m (unsafeCast ())
  if r.isHit then tensorOf m r.out
  else k.runNewDriver params (@CLBuffer.KFast.ins _ ⟨unsafeCast ()⟩ r) gdims m covered

/-- One launch into fresh outputs of `ms[j]` scalars (the body of `runAllNewCL`, without the proof). -/
unsafe def Kernel.runAllNewUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) : Outs KCL ms :=
  let p := planOf k
  let zeros (_ : Unit) : Outs KCL ms :=
    Outs.ofObjs (K := K) ms (ms.map fun m => freshObj (K := K) (KCL := KCL) m false)
  if nothingToDo p gdims ms then zeros ()
  else
    match decisionOf (K := K) p k params ins gdims ms with
    | (some w, allIn) =>
      let x := prepare p k w params ins
      let io := Ins.objs k.sig.bufs ins
      let slots := (ms.zipIdx.map fun (m, f) => OutSlot.fresh f m).toArray
      let ng := axesSize gdims
      let fresh := (ms.zipIdx.map fun (m, j) => freshObj (K := K) (KCL := KCL) m (p.fresh ng j m)).toArray
      Outs.ofObjs ms (x.launch p w gdims io fresh slots allIn).toList
    | (none, _) => dbgTrace (slowMessage p gdims) fun _ => k.evalAll params ins gdims (zeros ())

/-- One launch that reads and stores into the buffer of the input `j` of small arrays (the body of
`runInPlaceArrCL`, without the proofs): the output is the flat storage of that buffer. -/
unsafe def Kernel.runInPlaceArrDriver (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {r : Rank} {s : Shape r} (j : Var k.sig.bufs (.arr s)) :
    Tensor (SmallTensor KCL s) (Fin (ins.get j).size) :=
  let p := planFast (precTag (CLReal.prec K)) k
  let m := (ins.get j).size * s.numel
  if nothingToDo p gdims [m] then Tensor.ofFlat (ins.get j).flat
  else
    match decisionOf (K := K) p k params ins gdims [m] with
    | (some w, allIn) =>
      let x := (prepare p k w params ins (if p.outWidths.size == 1 then some j.idx else none)).decided
        (precTag (CLReal.prec K)) p k params ins gdims 1 j.idx w allIn
      let io := Ins.objs k.sig.bufs ins
      Tensor.ofFlat (tensorOf m (x.launch p w gdims io #[] #[.input j.idx m] allIn)[0]! : Tensor KCL (Fin m))
    | (none, _) =>
      dbgTrace (slowMessage p gdims) fun _ => Tensor.ofFlat (k.evalTensor params ins gdims (ins.get j).flat)

@[inherit_doc Kernel.runInPlaceArrDriver]
unsafe def Kernel.runInPlaceArrUnchecked (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {r : Rank} {s : Shape r} (j : Var k.sig.bufs (.arr s)) :
    Tensor (SmallTensor KCL s) (Fin (ins.get j).size) :=
  let m := (ins.get j).size * s.numel
  let r := CLBuffer.kfast k (precTag (CLReal.prec K)) params ins gdims 1 j.idx (unsafeCast ())
  if r.isHit then
    unsafeCast (Tensor.ofFlat (tensorOf (K := K) m r.out : Tensor KCL (Fin m)) : Tensor (SmallTensor KCL s) (Fin _))
  else unsafeCast (k.runInPlaceArrDriver (K := K) params (@CLBuffer.KFast.ins _ ⟨unsafeCast ()⟩ r) gdims j)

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

/-- Run-time body of `runNewCL`. -/
unsafe def runNewImpl (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat)
    (m : Nat) (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims m) : Tensor KCL (Fin m) :=
  k.runNewUnchecked params ins gdims m

/-- Run-time body of `runNewCoveredCL`: the output is never filled (the proof `hc` is the caller's). -/
unsafe def runNewCoveredImpl (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) (m : Nat) (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims m)
    (_ : ∀ d : Fin m, ∃ x : KCL, ((d.val : Int), x) ∈ k.outStores params (Ins.views k.sig.bufs ins) gdims 0) :
    Tensor KCL (Fin m) :=
  k.runNewUnchecked params ins gdims m true

/-- Run-time body of `runAllNewCL`. -/
unsafe def runAllNewImpl (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat)
    (ms : List Nat) (_ : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms) : Outs KCL ms :=
  k.runAllNewUnchecked params ins gdims ms

/-- Run-time body of `runInPlaceArrCL`. -/
unsafe def runInPlaceArrImpl (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs)
    (gdims : List Nat) {r : Rank} {s : Shape r} (j : Var k.sig.bufs (.arr s))
    (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims ((ins.get j).size * s.numel))
    (_ : k.InPlaceW params (Ins.views k.sig.bufs ins) gdims s.numel j.idx ((ins.get j).size * s.numel)) :
    Tensor (SmallTensor KCL s) (Fin (ins.get j).size) :=
  k.runInPlaceArrUnchecked params ins gdims j

end

end NumLean.KernelLang
