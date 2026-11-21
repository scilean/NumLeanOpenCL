module

public import NumLeanOpenCL.Kernel.Buffers
public import NumLean.Kernel.Codegen.Print
public import NumLean.Kernel.Machine.BoundLemmas

/-!
# The plan of a kernel on the device, and the decision of a launch

What the driver needs of a kernel besides the buffers of a launch is a function of the kernel alone:
`Kernel.devPlan k : DevPlan` has the issues of the code generator for a device (`Kernel.codegenIssues`), the
polynomial that bounds the integers of the kernel (`Kernel.bound`), the roles of the arguments of the generated
code (`Kernel.launchSig`), the dimensions of the device launch and the work-group. At run time it is computed
once per kernel object (`Internal/Launch.lean`).

**The decision of a launch** is `Kernel.deviceWidth`: `some w` when the launch runs the generated code with the
machine integers `w`, `none` when it runs the semantics on the host side (slow, and it says so on standard
error). It is `some w` exactly when

* the code generator has no issue with the kernel on a device (`DevPlan.issues`);
* the device can launch the grid: a kernel that is handed its position along the axes of the grid
  (`LaunchSig.deviceGrid`) is launched over a grid of at most as many axes as the device launch has
  (`LaunchSig.deviceRank`);
* `Kernel.launchWidth` gives the width `w` for the launch (`Kernel.Lemmas.launchWidth_of_deviceWidth`), which is
  sound for the semantics on machine integers (`Kernel.Lemmas.storesW_eq_stores_of_launchWidth`).

`Kernel.deviceAllIn` is the flag `all_in` of a launch (every load and store is inside its buffer, so the code
without bounds tests runs): `false` for every launch until NumLean's in-bounds test (`Kernel.inBounds`) is used
here.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

/-- **What the driver needs of a kernel**, a function of the kernel alone. -/
structure DevPlan where
  /-- The kernel the plan was made for. -/
  kernel : Kernel
  /-- What the generated code would not compute as the semantics does (`Kernel.codegenIssues`, for a device). -/
  issues : List String
  /-- The polynomial that bounds every integer of the kernel (`Kernel.bound`). -/
  bound : Option Bound.Poly
  /-- The roles of the arguments of the generated code, in order (`Kernel.launchSig`). -/
  roles : Array ArgRole
  /-- The number of dimensions of the device launch (`LaunchSig.deviceRank`). -/
  rank : Nat
  /-- The device launches the grid of the launch (`LaunchSig.deviceGrid`). -/
  grid : Bool
  /-- The work-group the device must use, by axis; empty: any (`LaunchSig.wgSize`). -/
  wg : Array Nat
  /-- The number of work items of a group. -/
  lsize : Nat
  /-- The number of scalars of an element of every output (`Ty.outWidth`). -/
  outWidths : Array Nat

/-- The plan of a kernel. -/
def Kernel.devPlan (k : Kernel) : DevPlan :=
  let sig := k.launchSig
  { kernel := k
    issues := k.codegenIssues (device := true)
    bound := k.bound
    roles := (sig.args.map (·.role)).toArray
    rank := sig.deviceRank
    grid := sig.deviceGrid
    wg := sig.wgSize.toArray
    lsize := k.lsize
    outWidths := (k.sig.outs.map Ty.outWidth).toArray }

/-- The device can launch a grid of `gdims` groups of the kernel: a kernel that reads its position along the
axes of the grid from the device is launched over at most as many axes as the device launch has. -/
def DevPlan.gridOK (p : DevPlan) (gdims : List Nat) : Bool := !p.grid || gdims.length ≤ p.rank

/-- The numbers of elements of the outputs from their numbers of scalars `ms` (rounded up). -/
def DevPlan.osizes (p : DevPlan) (ms : List Nat) : List Nat :=
  ms.zipIdx.map fun (m, j) =>
    let w := p.outWidths.getD j 1
    if w ≤ 1 then m else (m + w - 1) / w

/-- The decision of a launch from the plan and the numbers `ν` of the launch. -/
def DevPlan.width (p : DevPlan) (ν : Bound.Atom → Nat) (gdims : List Nat) : Option IntW :=
  if p.issues.isEmpty && p.gridOK gdims then p.bound.bind fun b => Bound.width b ν else none

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- **The decision of a launch on the device**: `some w` when the launch of a grid of `gdims` groups with outputs
of `ms` scalars runs the generated code with the machine integers `w`; `none` when it runs the semantics (see
the module documentation). -/
def Kernel.deviceWidth (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims ms : List Nat) :
    Option IntW :=
  k.devPlan.width
    (k.atoms params (Ins.views k.sig.bufs ins) gdims (k.devPlan.osizes ms) (Ins.emags k.sig.bufs ins)) gdims

/-- The width of a launch on the device is the width that `Kernel.launchWidth` gives for it: the generated code
runs only with machine integers that are sound for the launch. -/
theorem Kernel.Lemmas.launchWidth_of_deviceWidth (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (w : IntW) (h : k.deviceWidth params ins gdims ms = some w) :
    k.launchWidth params ins gdims (k.devPlan.osizes ms) = some w := by
  unfold Kernel.deviceWidth DevPlan.width at h
  split at h
  · exact h
  · exact absurd h (by simp)

/-- **The flag `all_in` of a launch**: every load and every store of the launch is inside its buffer, so the
generated code without bounds tests may run. `false` for every launch: NumLean's test (`Kernel.inBounds`,
`Machine/InBounds.lean`) is not used yet. This is the one place to switch it on. -/
def Kernel.deviceAllIn (k : Kernel) (_params : Env R k.sig.params) (_ins : Ins R k.sig.bufs)
    (_gdims _ms : List Nat) : Bool :=
  false

end

/-! ### The storage of the buffers of a launch

What a driver takes out of the inputs and the outputs of a launch, for any scalar: the storage of every buffer.
(They are here, generic in the storage, so that the unsafe bodies of the device launch do not take tensors
apart.) -/

section

variable {R Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- The storage of every input: of a buffer of reals or of small arrays, the storage of its tensor; of a buffer
of integers, its `IntStore`. -/
def Ins.storages : (Γ : List Ty) → Ins R Γ → List (Option Rs × Option IntStore)
  | [], _ => []
  | _ :: Γ, ins => (ins.1.data?, ins.1.store?) :: Ins.storages Γ ins.2

/-- The storage of the tensor of every output, with its number of scalars. -/
def Outs.storages : {ms : List Nat} → Outs R ms → List (Rs × Nat)
  | [], _ => []
  | m :: _, (t, ts) => (t.data, m) :: Outs.storages ts

/-- Where every declared output is stored, with its number of scalars: the storage of its tensor of `inits`, or
the position of the input buffer whose storage it is. -/
def OutDecl.places {Γ : List Ty} (ins : Ins R Γ) :
    (ds : List (OutDecl Γ)) → OutDecl.Inits R ds → List ((Rs ⊕ Nat) × Nat)
  | [], _ => []
  | .fresh m :: ds, (t, ts) => (.inl t.data, m) :: OutDecl.places ins ds ts
  | .buf v :: ds, ts => (.inr v.idx, (ins.get v).size) :: OutDecl.places ins ds ts

end

/-- Printed on standard error when a launch runs the semantics instead of the generated code: the result is
right, but it takes one device operation per scalar operation. -/
def slowMessage (p : DevPlan) (gdims : List Nat) : String :=
  let why :=
    if !p.issues.isEmpty then s!"the generated code cannot compute this kernel ({"; ".intercalate p.issues})"
    else if !p.gridOK gdims then
      s!"the launch has {gdims.length} axes and the kernel reads its position on {p.rank}"
    else if p.bound.isNone then "an integer of the kernel has no bound"
    else "an integer of this launch does not fit 64 bits"
  s!"NumLeanOpenCL: {why}: running the semantics on the device tensors, which is slow"

end NumLean.KernelLang
