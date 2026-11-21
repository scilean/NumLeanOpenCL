module

public import NumLeanOpenCL.Kernel.Buffers
public import NumLean.Kernel.Codegen.Print
public import NumLean.Kernel.Machine.BoundLemmas
public import NumLean.Kernel.Machine.InBoundsLemmas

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
* `Kernel.launchWidth` gives the width `w` for the launch (the polynomial of the kernel, computed once per
  kernel, at the numbers of the launch), or else `Kernel.launchWidthAt` does (the analysis of that one launch:
  for the kernels whose polynomial is `none`, as small arrays of integers and the integer primitives). Either is
  sound for the semantics on machine integers (`Kernel.Lemmas.storesW_eq_stores_of_deviceWidth`).

`Kernel.deviceAllIn` is the flag `all_in` of a launch (every load and store is inside its buffer, so the code
without bounds tests runs: the flag of a per-element kernel, the entry `kmain_in` of a kernel with shared
arrays, `LaunchSig.deviceEntry`): NumLean's test `Kernel.launchInBounds` with lazy guards (`lz := true`, what
the generated code evaluates) at the sizes of the outputs in elements. Its conditions are found once per kernel
(`DevPlan.conds`); a launch evaluates them. It is sound: `Kernel.Lemmas.guardedLoadsInBounds_of_deviceAllIn`,
`Kernel.Lemmas.storesInBounds_of_deviceAllIn`.

`DevPlan.covers` is the test of a launch into a fresh output (`Kernel.runNew`): `true` for an output that the
kernel stores at every position `gid` (the shape of `ElemKernel.toKernel`), so that an output of exactly one
element per work item needs no zeros before the launch.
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
  /-- The conditions on the numbers of a launch under which every load and store is inside its buffer
  (`Kernel.boundsWhen` with lazy guards); `none`: the launch keeps its bounds tests. -/
  conds : Option (List SBound.Cond)
  /-- The kernel of the device text without bounds tests, when the text has two (`LaunchSig.deviceNameIn`). -/
  entryIn : Option String
  /-- For every output: every work item stores its element of the output at its position (`Kernel.coversOut`). -/
  covers : Array Bool

/-- The statement stores to the output at the position `j` at `Expr.gid`, whatever its variables are: a store
that is not under a condition or in a loop. -/
def Stmt.storesGid {S : Sig} (j : Nat) : {Γ : List Ty} → Stmt S Γ → Bool
  | _, .store b .gid _ => b.idx == j
  | _, .seq a b => a.storesGid j || b.storesGid j
  | _, .letMut _ rest => rest.storesGid j
  | _, _ => false

/-- **Every work item of the kernel stores its element of the output `j`**: the kernel has one work item per
group and no shared array, and its one step stores to the output `j` at the position of the work item
(`Expr.gid`) outside every condition and loop. This is the shape of `ElemKernel.toKernel`. A launch of such a
kernel over `G` groups stores every scalar of an output of `G` elements (`DevPlan.fresh`). -/
def Kernel.coversOut (k : Kernel) (j : Nat) : Bool :=
  k.laxes.isEmpty && k.shared.isEmpty &&
    match k.body with
    | .step s => s.storesGid j
    | _ => false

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
    outWidths := (k.sig.outs.map Ty.outWidth).toArray
    conds := k.boundsWhen (lz := true)
    entryIn := sig.deviceNameIn
    covers := (List.range k.sig.outs.length).toArray.map k.coversOut }

/-- The kernel of the device text to launch (`LaunchSig.deviceEntry`). -/
def DevPlan.entry (p : DevPlan) (allIn : Bool) : String :=
  if allIn then p.entryIn.getD Codegen.fnName else Codegen.fnName

/-- **A fresh output needs no zeros**: the launch over `ng` groups stores every scalar of the output `j` of `m`
scalars (the kernel stores the element of every work item, `Kernel.coversOut`, and the output has exactly one
element per work item). -/
def DevPlan.fresh (p : DevPlan) (ng j m : Nat) : Bool :=
  p.covers.getD j false && m == ng * p.outWidths.getD j 1

/-- The device can launch a grid of `gdims` groups of the kernel: a kernel that reads its position along the
axes of the grid from the device is launched over at most as many axes as the device launch has. -/
def DevPlan.gridOK (p : DevPlan) (gdims : List Nat) : Bool := !p.grid || gdims.length ≤ p.rank

/-- The numbers of elements of the outputs from their numbers of scalars `ms` (rounded up). -/
def DevPlan.osizes (p : DevPlan) (ms : List Nat) : List Nat :=
  ms.zipIdx.map fun (m, j) =>
    let w := p.outWidths.getD j 1
    if w ≤ 1 then m else (m + w - 1) / w

/-- The width of a launch from the polynomial of the plan and the numbers `ν` of the launch. -/
def DevPlan.width (p : DevPlan) (ν : Bound.Atom → Nat) : Option IntW :=
  p.bound.bind fun b => Bound.width b ν

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- The code generator and the device can run the launch at all (the first two conditions of the module
documentation). -/
def DevPlan.runs (p : DevPlan) (gdims : List Nat) : Bool := p.issues.isEmpty && p.gridOK gdims

/-- **The decision of a launch on the device**: `some w` when the launch of a grid of `gdims` groups with outputs
of `ms` scalars runs the generated code with the machine integers `w`; `none` when it runs the semantics (see
the module documentation). The width is that of the polynomial of the kernel (`Kernel.launchWidth`), or else
that of the analysis of this launch (`Kernel.launchWidthAt`). -/
def Kernel.deviceWidth (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims ms : List Nat) :
    Option IntW :=
  if k.devPlan.runs gdims then
    (k.launchWidth params ins gdims (k.devPlan.osizes ms)).or
      (k.launchWidthAt params ins gdims (k.devPlan.osizes ms))
  else none

/-- The width of a launch on the device is the width that `Kernel.launchWidth` or `Kernel.launchWidthAt` gives
for it. -/
theorem Kernel.Lemmas.launchWidth_of_deviceWidth (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (w : IntW) (h : k.deviceWidth params ins gdims ms = some w) :
    k.launchWidth params ins gdims (k.devPlan.osizes ms) = some w ∨
      k.launchWidthAt params ins gdims (k.devPlan.osizes ms) = some w := by
  unfold Kernel.deviceWidth at h
  split at h
  · cases hl : k.launchWidth params ins gdims (k.devPlan.osizes ms) with
    | none => rw [hl] at h; exact Or.inr (by simpa using h)
    | some w' => rw [hl] at h; exact Or.inl (by simpa using h)
  · exact absurd h (by simp)

/-- **The generated code runs only with machine integers that are sound for the launch**: with the width of
`Kernel.deviceWidth` the stores of the launch on machine integers are the stores of the semantics. -/
theorem Kernel.Lemmas.storesW_eq_stores_of_deviceWidth (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (w : IntW) (h : k.deviceWidth params ins gdims ms = some w) :
    k.storesW w.wrap params (Ins.views k.sig.bufs ins) gdims = k.stores params (Ins.views k.sig.bufs ins) gdims := by
  rcases Kernel.Lemmas.launchWidth_of_deviceWidth k params ins gdims ms w h with h | h
  · exact Kernel.Lemmas.storesW_eq_stores_of_launchWidth k params ins gdims _ w h
  · exact Kernel.Lemmas.storesW_eq_stores_of_launchWidthAt k params ins gdims _ w h

/-- **The flag `all_in` of a launch**: every load and every store of the launch is inside its buffer, so the
generated code without bounds tests may run: NumLean's test `Kernel.launchInBounds` with lazy guards, for
outputs of `ms` scalars (`DevPlan.osizes`: their numbers of elements). -/
def Kernel.deviceAllIn (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims ms : List Nat) : Bool :=
  k.launchInBounds params ins gdims (k.devPlan.osizes ms) (lz := true)

/-- The flag is sound for the loads: when it is set, every load that code with lazy guards evaluates in the
launch is inside its buffer. -/
theorem Kernel.Lemmas.guardedLoadsInBounds_of_deviceAllIn (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (h : k.deviceAllIn params ins gdims ms = true)
    (g : Nat) (hg : g < axesSize gdims) :
    k.body.GuardedLoadsInBounds k.lsize gdims params (Ins.views k.sig.bufs ins) g () k.initState :=
  Kernel.Lemmas.guardedLoadsInBounds_of_launchInBounds k params ins gdims _ h g hg

/-- The flag is sound for the stores: when it is set, every store of the launch is inside the buffer it goes
to. -/
theorem Kernel.Lemmas.storesInBounds_of_deviceAllIn (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (h : k.deviceAllIn params ins gdims ms = true)
    (g : Nat) (hg : g < axesSize gdims) :
    k.body.StoresInBounds k.ssize (k.devPlan.osizes ms) k.lsize gdims params (Ins.views k.sig.bufs ins) g ()
        k.initState ∧
      ∀ w ∈ k.evalGroup params (Ins.views k.sig.bufs ins) gdims g,
        0 ≤ w.idx ∧ w.idx < ((k.devPlan.osizes ms).getD w.target.idx 0 : Nat) :=
  Kernel.Lemmas.storesInBounds_of_launchInBounds k params ins gdims _ true h g hg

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
    else "an integer of this launch has no bound that fits 64 bits"
  s!"NumLeanOpenCL: {why}: running the semantics on the device tensors, which is slow"

end NumLean.KernelLang
