/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Kernel.Buffers
public import NumLean.Kernel.Codegen.Print
public import NumLean.Kernel.Machine.BoundLemmas
public import NumLean.Kernel.Machine.InBoundsLemmas
public import NumLean.Kernel.Machine.CallsPreLemmas

/-!
# The plan of a kernel on the device, and the decision of a launch

What the driver needs of a kernel besides the buffers of a launch is a function of the kernel alone:
`Kernel.devPlan k : DevPlan` has the issues of the code generator for a device (`Kernel.codegenIssues`), the
polynomial that bounds the integers of the kernel (`Kernel.bound`), the roles of the arguments of the generated
code (`Kernel.launchSig`), the dimensions of the device launch and the work-group. At run time it is computed
once per kernel object (`Internal/Launch.lean`).

**The decision of a launch** is `Kernel.deviceWidth`: `some w` when the launch runs the generated code with the
machine integers `w`, `none` when it would run the semantics on the host side (slow): the program then stops with
the launch and the reason (`slowWhy`), unless `NUMLEAN_ALLOW_SEMANTICS=1` (NumLean's `runSemantics`). It is `some w` exactly when

* the code generator has no issue with the kernel on a device (`DevPlan.issues`), and the kernel calls no
  primitive with a precondition (`Kernel.hasPre`, also an issue of the plan: NumLean's `KernelOps.launch` must not
  run compiled code for such a kernel, whose text is trusted only under the precondition of its calls; `launchPre`
  with the proof of the launch obligation is not overridden here, so such a kernel runs the semantics);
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

`DevPlan.covers` is the test of a launch into a fresh output (`Kernel.runNew`): `true` for an output to which
the work item `0` of every group stores at the position of the group (`Kernel.coversOut`: the per-element
kernels, the reductions over lanes), so that an output of exactly one element per group needs no zeros before
the launch.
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
  conds : Option (List InBounds.Cond)
  /-- The kernel of the device text without bounds tests, when the text has two (`LaunchSig.deviceNameIn`). -/
  entryIn : Option String
  /-- For every output: the work item `0` of every group stores to it at the position of the group
  (`Kernel.coversOut`). -/
  covers : Array Bool
  /-- For every argument of the generated code: it is an integer by value (`I` or `int`), which the device text
  takes in the packs of `packText`. -/
  packs : Array Bool
  /-- For every argument of the generated code: it is a `real` by value (a component of a parameter), which the
  packed text takes as the pair of a value and a pointer (`packText`). -/
  reals : Array Bool
  /-- The plan as bytes for the launch on the objects of the kernel language (`DevPlan.fastDesc`, read by
  `numleanopencl_kfast_register`); empty when the kernel is not one for that launch. -/
  fast : ByteArray

/-! ### Which outputs a launch stores entirely

A launch into a fresh output (`Kernel.runNew`) needs no zeros when it stores every scalar of the output. The
driver can tell it for the kernels in which **the work item `0` of every group stores to the output at the
position of the group** (`Expr.gid`): every per-element kernel (`ElemKernel.toKernel`: its one work item stores
its element at `gid`) and the reductions over lanes (`sumLanes`, `dotLanesN`, `gemvLanesN`, …: `if v < 1 then
part[gid] := acc` with `v` the local index). `Cover.prog` finds such a store by following the integers and the
booleans of the work item `0` through the program: a value is a known number, the position of the group, a known
truth value, or unknown; a store counts when it is outside every loop and every condition that is not known to
hold. It is a sufficient test, computed once per kernel (`DevPlan.covers`). -/

namespace Cover

/-- What is known of a value of the work item `0` of a group: an integer, the position of the group, a truth
value, or nothing. -/
inductive Val where
  | int (c : Int)
  | gid
  | bool (b : Bool)
  | top
  deriving BEq

/-- The value of an expression of the work item `0` of a group (`lid`: the first parameter of the signature is
its local index, which is `0`), with `ρ` what is known of the local variables (innermost first). -/
def expr {S : Sig} (lid : Bool) : {Γ : List Ty} → {τ : Ty} → List Val → Expr S Γ τ → Val
  | _, _, ρ, .var v => ρ.getD v.idx .top
  | _, _, _, .param v => if lid && v.idx == 0 then .int 0 else .top
  | _, _, _, .gid => .gid
  -- the index of the group along the one axis of a launch is its position (`axisIndex gdims g 1 0 = g`)
  | _, _, _, .gaxis r k => if r == 1 && k == 0 then .gid else .top
  | _, _, _, .litInt n => .int n
  | _, _, _, .litBool b => .bool b
  | _, _, ρ, .ineg a =>
    match expr lid ρ a with
    | .int c => .int (-c)
    | _ => .top
  | _, _, ρ, .ibin op a b =>
    match expr lid ρ a, expr lid ρ b with
    | .int x, .int y => .int (op.eval x y)
    | _, _ => .top
  | _, _, ρ, .icmp op a b =>
    match expr lid ρ a, expr lid ρ b with
    | .int x, .int y => .bool (op.evalInt x y)
    | _, _ => .top
  | _, _, ρ, .not a =>
    match expr lid ρ a with
    | .bool b => .bool (!b)
    | _ => .top
  | _, _, ρ, .and a b =>
    match expr lid ρ a, expr lid ρ b with
    | .bool x, .bool y => .bool (x && y)
    | _, _ => .top
  | _, _, ρ, .or a b =>
    match expr lid ρ a, expr lid ρ b with
    | .bool x, .bool y => .bool (x || y)
    | _, _ => .top
  | _, _, ρ, .select c a b =>
    match expr lid ρ c with
    | .bool true => expr lid ρ a
    | .bool false => expr lid ρ b
    | _ => .top
  | _, _, _, _ => .top

/-- What is known after either of two branches: what both agree on. -/
def join (a b : List Val) : List Val := List.zipWith (fun x y => if x == y then x else .top) a b

/-- The local variables with those at the positions `js` unknown. -/
def forget (ρ : List Val) (js : List Nat) : List Val := js.foldl (fun ρ j => ρ.set j .top) ρ

/-- The positions of the variables of `Γ` beneath one more variable. -/
def lower (js : List Nat) : List Nat := js.filterMap fun j => if j == 0 then none else some (j - 1)

/-- The local variables (by position, innermost first) that a statement may assign. -/
def assigned {S : Sig} : {Γ : List Ty} → Stmt S Γ → List Nat
  | _, .skip => []
  | _, .seq a b => assigned a ++ assigned b
  | _, .assign v _ => [v.idx]
  | _, .setComp v _ _ => [v.idx]
  | _, .letMut _ rest => lower (assigned rest)
  | _, .ite _ t e => assigned t ++ assigned e
  | _, .forRange _ _ body => lower (assigned body)
  | _, .store _ _ _ => []

/-- A statement of the work item `0`: what is known of the local variables after it, and whether it stores to the
output at the position `o` of the buffers to store to, at the position of the group, outside every loop and
every condition that is not known to hold. -/
def stmt {S : Sig} (o : Nat) : {Γ : List Ty} → Stmt S Γ → List Val → List Val × Bool
  | _, .skip, ρ => (ρ, false)
  | _, .seq a b, ρ =>
    let r := stmt o a ρ
    let r' := stmt o b r.1
    (r'.1, r.2 || r'.2)
  | _, .assign v e, ρ => (ρ.set v.idx (expr true ρ e), false)
  | _, .setComp v _ _, ρ => (ρ.set v.idx .top, false)
  | _, .letMut e rest, ρ =>
    let r := stmt o rest (expr true ρ e :: ρ)
    (r.1.drop 1, r.2)
  | _, .ite c t e, ρ =>
    match expr true ρ c with
    | .bool true => stmt o t ρ
    | .bool false => stmt o e ρ
    | _ => (join (stmt o t ρ).1 (stmt o e ρ).1, false)
  | _, .forRange _ _ body, ρ => (forget ρ (lower (assigned body)), false)
  | _, .store b i _, ρ => (ρ, b.idx == o && expr true ρ i == .gid)

/-- The private variables (by position) that a program may assign. -/
def passigned {S : Sig} {shared : List Ty} : {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → List Nat
  | _, _, .skip => []
  | _, _, .seq a b => passigned a ++ passigned b
  | _, _, .step s => assigned s
  | _, _, .letMut _ rest => lower (passigned rest)
  | _, _, .forRange _ _ body => passigned body

/-- A program of the work item `0` (see `stmt`): a loop of the group counts for no store. -/
def prog {S : Sig} {shared : List Ty} (o : Nat) : {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → List Val →
    List Val × Bool
  | _, _, .skip, ρ => (ρ, false)
  | _, _, .seq a b, ρ =>
    let r := prog o a ρ
    let r' := prog o b r.1
    (r'.1, r.2 || r'.2)
  | _, _, .step s, ρ => stmt o s ρ
  | _, _, .letMut e rest, ρ =>
    let r := prog o rest (expr true ρ e :: ρ)
    (r.1.drop 1, r.2)
  | _, _, .forRange _ _ body, ρ => (forget ρ (passigned body), false)

end Cover

/-- **The work item `0` of every group of the kernel stores to the output `j` at the position of the group**
(`Cover.prog`, from the local indices `0` of that work item). A launch of such a kernel over `G` groups stores
every scalar of an output of `G` elements (`DevPlan.fresh`). -/
def Kernel.coversOut (k : Kernel) (j : Nat) : Bool :=
  (Cover.prog (k.shared.length + j) k.body (List.replicate k.groupAxes.length (.int 0))).2

/-! ### The plan as bytes

The common launches are made by the runtime from the Lean objects of the launch (`CLBuffer.kfast`,
`c/numleanopencl_launch.c`), which needs the plan of the kernel in a form it reads: `DevPlan.fastDesc`. -/

/-- The kind of a parameter for the launch on the objects: `0` an `int`, `1` a `real`, `2` a small array of
reals; `none` for the others. -/
def fastParamKind : Ty → Option UInt8
  | .int => some 0
  | .real => some 1
  | .arr _ => some 2
  | _ => none

/-- The kind and the number of scalars of an element of an input buffer for the launch on the objects: `0` a
buffer of reals, `1` a buffer of small arrays of reals; `none` for the others (and for elements of more than
`255` scalars). -/
def fastBufKind : Ty → Option (UInt8 × UInt8)
  | .real => some (0, 1)
  | .arr s => if 0 < s.numel ∧ s.numel < 256 then some (1, s.numel.toUInt8) else none
  | _ => none

/-- A role as three bytes (the first has the bit `128` when the argument is an integer by value, which goes into
a pack of the packed text); `none` when a number does not fit a byte. -/
def fastRole (r : ArgRole) (pack : Bool) : Option (List UInt8) :=
  let b (kind : UInt8) (x y : Nat) : Option (List UInt8) :=
    if x < 256 ∧ y < 256 then some [if pack then kind + 128 else kind, x.toUInt8, y.toUInt8] else none
  match r with
  | .input i => b 0 i 0
  | .output j => b 1 j 0
  | .inputSize i => b 2 i 0
  | .outputSize j => b 3 j 0
  | .inputDim i a => b 4 i a
  | .groups => b 5 0 0
  | .gridDim a => b 6 a 0
  | .param i c => b 7 i c
  | .inBounds => b 8 0 0

/-- The four little-endian bytes of a number below `2 ^ 32`. -/
def fastU32 (n : Nat) : List UInt8 :=
  [n.toUInt8, (n / 256).toUInt8, (n / 65536).toUInt8, (n / 16777216).toUInt8]

/-- **The plan of a kernel as bytes**, for the launch on the objects of the kernel language: the kinds of the
parameters, the kinds and the element widths of the buffers, the roles of the arguments, the device rank, the
flag of the device grid, the work-group, the number of work items of a group, the number of scalars of an
element of the output and whether a launch stores it entirely (`covers`). Empty (the kernel is launched by the
driver in Lean only) unless the code generator has no issue with the kernel, every parameter is an `int`, a
`real` or a small array of reals, every buffer is a buffer of reals or of small arrays, there is one output, and
the numbers fit their bytes. The format is read by `numleanopencl_kfast_register`. -/
def fastDesc (k : Kernel) (issues : List String) (roles : List (ArgRole × Bool)) (rank : Nat) (grid : Bool)
    (wg : List Nat) (covers : Bool) : ByteArray :=
  let ps := k.sig.params.map fastParamKind
  let bs := k.sig.bufs.map fastBufKind
  let rs := roles.map fun r => fastRole r.1 r.2
  let outw := (k.sig.outs.map Ty.outWidth).headD 0
  if issues.isEmpty ∧ ps.all Option.isSome ∧ bs.all Option.isSome ∧ rs.all Option.isSome ∧ k.sig.outs.length = 1 ∧
      ps.length ≤ 24 ∧ bs.length ≤ 6 ∧ rs.length ≤ 48 ∧ rank ≤ 3 ∧ wg.length ≤ 3 ∧ wg.all (· < 2 ^ 32) ∧
      k.groupSize < 2 ^ 32 ∧ 0 < outw ∧ outw < 256 then
    ByteArray.mk <| List.toArray <|
      [ps.length.toUInt8] ++ ps.filterMap id ++
      [bs.length.toUInt8] ++ (bs.filterMap id).flatMap (fun x => [x.1, x.2]) ++
      [rs.length.toUInt8] ++ (rs.filterMap id).flatten ++
      [rank.toUInt8, if grid then 1 else 0, wg.length.toUInt8] ++ wg.flatMap fastU32 ++ fastU32 k.groupSize ++
      [outw.toUInt8, if covers then 1 else 0]
  else ByteArray.empty

/-! ### The packed text

The device text that NumLean prints takes every number of a launch as an argument of its own: a per-element
kernel over one axis has about ten integers after its buffers. The cost of an enqueue on the device grows with
the number of arguments (measured on the NVIDIA OpenCL driver: about 12 ns per argument, on 2 µs), so the driver
launches a text in which **the integers by value are the components of vectors of 16** (`int16`, or `long16`
with 64-bit integers): `packText` rewrites the header of every kernel of the text and binds the names of the
arguments it took out to the components, as the first declarations of the body. Nothing else of the text
changes: the body computes with the same names and the same values.

For a launch that stores into the buffer of an input (an update in place) the text has a second form, in which
**the output is not an argument**: its name is bound to the pointer of that input (`onto`), so that the one
buffer of the launch is one argument (a second argument on the same memory costs about 0.1 µs per enqueue).

**A `real` by value is a pair** in the packed text: `T q_h, __global const T* q_d`, and the body begins with
`const T q = q_d ? q_d[0] : q_h;`. A host device scalar is passed as its value with a null pointer; a pending
one (the result of a device command, design rule 2) as its one-element buffer, read on the device: no sync. -/

/-- The component number `k < 16` of a vector of 16, as OpenCL names it. -/
def packComp (k : Nat) : String :=
  ["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "sa", "sb", "sc", "sd", "se", "sf"].getD k "s0"

/-- The header of the kernel `name` of the text `src` with its integers by value (the arguments of the types
`I` and `int`) packed in vectors of the type `vec`, every `real` by value (`T`) a value and a pointer, and with
`onto = some j` its output `w0` bound to the
pointer of the input `j` instead of being an argument; `none` when the text has no kernel of that name with a
header of the form `void name(type name, …) {` (and, for an onto, the arguments `w0` and `b<j>`). -/
def packEntry (src name vec : String) (onto : Option Nat) : Option String :=
  match src.splitOn ("void " ++ name ++ "(") with
  | [pre, rest] =>
    match rest.splitOn ") {" with
    | args :: body@(_ :: _) =>
      let as := (args.splitOn ", ").map fun a =>
        let toks := a.splitOn " "
        (" ".intercalate toks.dropLast, toks.getLastD "")
      if as.any (fun a => a.1.isEmpty || a.2.isEmpty) then none
      else
        let isInt (a : String × String) : Bool := a.1 == "I" || a.1 == "int"
        let out := Codegen.outName 0
        let isOut (a : String × String) : Bool := onto.isSome && a.2 == out
        let ints := as.filter isInt
        let outs := as.filter isOut
        let aliasOK := match onto with
          | none => true
          | some j => outs.length == 1 && as.any (fun a => a.2 == Codegen.bufName j)
        if !aliasOK then none
        else
          let isReal (a : String × String) : Bool := a.1 == "T"
          let keep := (as.filter fun a => !isInt a && !isOut a).flatMap fun a =>
            if isReal a then [s!"T {a.2}_h", s!"__global const T* {a.2}_d"] else [a.1 ++ " " ++ a.2]
          let bindReals := (as.filter isReal).map fun a =>
            s!"    const T {a.2} = {a.2}_d ? {a.2}_d[0] : {a.2}_h;\n"
          let packs := (List.range ((ints.length + 15) / 16)).map fun j => s!"const {vec} pk{j}"
          let bindOut := match onto, outs with
            | some j, [a] => s!"    {a.1} {a.2} = ({a.1}){Codegen.bufName j};\n"
            | _, _ => ""
          let binds := ints.zipIdx.map fun (a, k) => s!"    const {a.1} {a.2} = ({a.1})pk{k / 16}.{packComp (k % 16)};\n"
          some (pre ++ "void " ++ name ++ "(" ++ ", ".intercalate (keep ++ packs) ++ ") {\n" ++ bindOut ++
            String.join binds ++ String.join bindReals ++ ") {".intercalate body)
    | _ => none
  | _ => none

/-- **The device text with the integers by value packed** (see above): the kernel `kmain`, and `kmain_in` when
the text has it; with `onto = some j`, the form for the launches that store into the buffer of the input `j`.
`none` when a header is not of the expected form or does not have `nints` integers (the launch then uses the
text as NumLean printed it). -/
def packText (src : String) (w : IntW) (nints : Nat) (twoEntries : Bool) (onto : Option Nat := none) :
    Option String :=
  let vec := match w with
    | .i32 => "int16"
    | .i64 => "long16"
  let count (t : String) : Nat := (t.splitOn ("const " ++ vec ++ " pk")).length - 1
  let want := (nints + 15) / 16
  match packEntry src Codegen.fnName vec onto with
  | none => none
  | some t =>
    if !twoEntries then (if count t == want then some t else none)
    else
      match packEntry t Codegen.fnNameIn vec onto with
      | none => none
      | some t' => if count t' == 2 * want then some t' else none

/-- The issue of a kernel that calls a primitive with a precondition (`Kernel.hasPre`): a launch without the proof
of the launch obligation (`KernelOps.launch`, `launchNew`) does not run its compiled code. -/
def Kernel.preIssues (k : Kernel) : List String :=
  if k.hasPre then
    ["the kernel calls a primitive with a precondition (`Kernel.hasPre`), and the launch has no proof of " ++
      "the launch obligation (`Kernel.CallsPre`)"]
  else []

/-- The plan of a kernel. -/
def Kernel.devPlan (k : Kernel) : DevPlan :=
  let sig := k.launchSig
  let packs := sig.args.map fun a => a.ty == .int || a.ty == .cint
  { kernel := k
    issues := k.codegenIssues (device := true) ++ k.preIssues
    bound := k.bound
    roles := (sig.args.map (·.role)).toArray
    rank := sig.deviceRank
    grid := sig.deviceGrid
    wg := sig.wgSize.toArray
    lsize := k.groupSize
    outWidths := (k.sig.outs.map Ty.outWidth).toArray
    conds := k.boundsWhen (lz := true)
    entryIn := sig.deviceNameIn
    covers := (List.range k.sig.outs.length).toArray.map k.coversOut
    packs := packs.toArray
    reals := (sig.args.map fun a => a.ty == .real && match a.role with
      | .param _ _ => true
      | _ => false).toArray
    fast := fastDesc k (k.codegenIssues (device := true)) ((sig.args.map (·.role)).zip packs) sig.deviceRank
      sig.deviceGrid sig.wgSize (k.coversOut 0) }

/-- The kernel of the device text to launch (`LaunchSig.deviceEntry`). -/
def DevPlan.entry (p : DevPlan) (allIn : Bool) : String :=
  if allIn then p.entryIn.getD Codegen.fnName else Codegen.fnName

/-- **A fresh output needs no zeros**: the launch over `ng` groups stores every scalar of the output `j` of `m`
scalars (every group stores its element, `Kernel.coversOut`, and the output has exactly one element per
group). -/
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

/-- **Every buffer of integers is stored in machine integers that a device reads** (4 or 8 bytes): not
`HostInts.elems`, which no compiled code reads. A launch that has such a buffer runs the semantics. -/
def Ins.devStoresOK : (Γ : List Ty) → Ins R Γ → Bool
  | [], _ => true
  | _ :: Γ, ins => (match ins.1.store? with
      | some st => st.kind.1 == 4 || st.kind.1 == 8
      | none => true) && Ins.devStoresOK Γ ins.2

/-- **The decision of a launch on the device**: `some w` when the launch of a grid of `gdims` groups with outputs
of `ms` scalars runs the generated code with the machine integers `w`; `none` when it runs the semantics (see
the module documentation). The width is that of the polynomial of the kernel (`Kernel.launchWidth`), or else
that of the analysis of this launch (`Kernel.launchWidthAt`). -/
def Kernel.deviceWidth (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims ms : List Nat) :
    Option IntW :=
  if k.devPlan.runs gdims && Ins.devStoresOK k.sig.bufs ins then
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

/-- A launch that `Kernel.deviceWidth` runs on the generated code is of a kernel that calls no primitive with a
precondition. -/
theorem Kernel.Lemmas.hasPre_of_deviceWidth (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (w : IntW) (h : k.deviceWidth params ins gdims ms = some w) :
    k.hasPre = false := by
  unfold Kernel.deviceWidth at h
  split at h
  · rename_i hc
    cases hp : k.hasPre
    · rfl
    · simp [DevPlan.runs, Kernel.devPlan, Kernel.preIssues, hp] at hc
  · exact absurd h (by simp)

/-- **The generated code runs only with machine integers that are sound for the launch**: with the width of
`Kernel.deviceWidth` the stores of the launch on machine integers are the stores of the semantics. -/
theorem Kernel.Lemmas.storesW_eq_stores_of_deviceWidth (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (w : IntW) (h : k.deviceWidth params ins gdims ms = some w) :
    k.storesW w.wrap params (Ins.views k.sig.bufs ins) gdims = k.stores params (Ins.views k.sig.bufs ins) gdims := by
  have hpre := Kernel.Lemmas.callsPre_of_hasPre k (Kernel.Lemmas.hasPre_of_deviceWidth k params ins gdims ms w h)
    (params := params) (bufs := Ins.views k.sig.bufs ins) (gdims := gdims)
  rcases Kernel.Lemmas.launchWidth_of_deviceWidth k params ins gdims ms w h with h | h
  · exact Kernel.Lemmas.storesW_eq_stores_of_launchWidth k params ins gdims _ w h hpre
  · exact Kernel.Lemmas.storesW_eq_stores_of_launchWidthAt k params ins gdims _ w h hpre

/-- **The flag `all_in` of a launch**: every load and every store of the launch is inside its buffer, so the
generated code without bounds tests may run: NumLean's test `Kernel.launchInBounds` with lazy guards, for
outputs of `ms` scalars (`DevPlan.osizes`: their numbers of elements). Never set for a kernel that calls a
primitive with a precondition (`Kernel.hasPre`), which does not run the generated code (`Kernel.deviceWidth`). -/
def Kernel.deviceAllIn (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims ms : List Nat) : Bool :=
  !k.hasPre && k.launchInBounds params ins gdims (k.devPlan.osizes ms) (lz := true)

/-- The flag is sound for the loads: when it is set, every load that code with lazy guards evaluates in the
launch is inside its buffer. -/
theorem Kernel.Lemmas.guardedLoadsInBounds_of_deviceAllIn (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (h : k.deviceAllIn params ins gdims ms = true)
    (g : Nat) (hg : g < axesSize gdims) :
    k.body.GuardedLoadsInBounds k.groupSize gdims params (Ins.views k.sig.bufs ins) g () k.initState :=
  have ⟨hp, h⟩ := Bool.and_eq_true_iff.mp h
  Kernel.Lemmas.guardedLoadsInBounds_of_launchInBounds k params ins gdims _ h
    (Kernel.Lemmas.callsPre_of_hasPre k (by simpa using hp)) g hg

/-- The flag is sound for the stores: when it is set, every store of the launch is inside the buffer it goes
to. -/
theorem Kernel.Lemmas.storesInBounds_of_deviceAllIn (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (h : k.deviceAllIn params ins gdims ms = true)
    (g : Nat) (hg : g < axesSize gdims) :
    k.body.StoresInBounds k.sharedSizes (k.devPlan.osizes ms) k.groupSize gdims params (Ins.views k.sig.bufs ins) g ()
        k.initState ∧
      ∀ w ∈ k.evalGroup params (Ins.views k.sig.bufs ins) gdims g,
        0 ≤ w.idx ∧ w.idx < ((k.devPlan.osizes ms).getD w.target.idx 0 : Nat) :=
  have ⟨hp, h⟩ := Bool.and_eq_true_iff.mp h
  Kernel.Lemmas.storesInBounds_of_launchInBounds k params ins gdims _ true h
    (Kernel.Lemmas.callsPre_of_hasPre k (by simpa using hp)) g hg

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

/-- Where every declared output is stored, with its number of scalars: the storage of its tensor of `inits`, or
the position of the input buffer (of reals or of small arrays) whose storage it is. -/
def OutDecl.places {Γ : List Ty} (ins : Ins R Γ) :
    (ds : List (OutDecl Γ)) → OutDecl.Inits R ds → List ((Rs ⊕ Nat) × Nat)
  | [], _ => []
  | .fresh m :: ds, (t, ts) => (.inl t.data, m) :: OutDecl.places ins ds ts
  | .buf v :: ds, ts => (.inr v.idx, (ins.get v).size) :: OutDecl.places ins ds ts
  | @OutDecl.bufArr _ _ s v :: ds, ts => (.inr v.idx, (ins.get v).size * s.numel) :: OutDecl.places ins ds ts

end

/-- **What the stop of a launch without generated code names** (`runSemantics`, NumLean's
`Kernel/Run/Semantics.lean`): a kernel on the device, by its signature (kernels have no names). -/
def deviceWhat (k : Kernel) : String :=
  s!"a kernel on the OpenCL device ({k.sig.bufs.length} buffers, {k.sig.params.length} parameters, work-group " ++
    s!"{k.groupAxes})"

/-- **Why a launch runs the semantics instead of the generated code**, for the message of the stop: the conditions
of `deviceWidthOf` in its order. `wgMax` is the largest work-group of the device (`maxLocalSize`). -/
def slowWhy {R Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
    [ArrayType Rs R] (p : DevPlan) (k : Kernel) (ins : Ins R k.sig.bufs) (gdims : List Nat) (wgMax : Nat) :
    String :=
  if !p.wg.isEmpty && wgMax < p.lsize then
    s!"a work-group of {p.lsize} work items is more than the device allows ({wgMax})"
  else if !p.issues.isEmpty then s!"the generated code cannot compute this kernel ({"; ".intercalate p.issues})"
  else if !p.gridOK gdims then
    s!"the launch has {gdims.length} axes and the kernel reads its position on {p.rank}"
  else if !Ins.devStoresOK k.sig.bufs ins then
    "a buffer of integers is not stored in 4- or 8-byte machine integers (`HostInts.elems`: no compiled code " ++
      "reads it)"
  else "an integer of this launch has no bound that fits 64 bits (no machine integer width, `Kernel.launchWidth`)"

end NumLean.KernelLang
