/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import Lean
import NumLeanOpenCL

/-!
# Audit of `NumLeanOpenCL.Data.CLBuffer.*`, `NumLeanOpenCL.Data.Scalar.*`, `NumLeanOpenCL.Data.Tensor.*`, `NumLeanOpenCL.Data.Ring.*`, `NumLeanOpenCL.Data.CLTensor.*`, `NumLeanOpenCL.Data.Kernel.*` and `NumLeanOpenCL.Spec.*` (checked at build time)

`run_cmd` below fails the build unless, for every constant of those modules:

1. its dependencies outside definitions and theorems are only `propext`, `Classical.choice` and
   `Quot.sound` (`Lean.collectAxioms`);
2. no definition other than an `@[extern]` or `@[implemented_by]` one (and the `unsafe`
   implementations) uses the model: the private constructor, fields and `tag` of the structure
   (`CLBuffer`; `CLFloat32`, `CLComplex32`; all three for the tensor modules), its `casesOn`/`rec`/`noConfusion`, a `match`
   auxiliary on it or a primitive projection of it. Their logical bodies and proofs may. For
   `CLBuffer` every runnable definition must moreover be `@[extern]` or `@[implemented_by]`; the
   scalar and tensor modules also allow instances and host-data definitions through `toHost`,
   which are plain definitions that do not use the model;
3. every `unsafe` definition is the target of an `@[implemented_by]` or a helper used by one, and
   mentions none of those constants.

An unfinished proof would be a fourth dependency, so it fails the first check.

The driver of the kernel language (`NumLeanOpenCL.Kernel.*`) is audited with one difference (`trustedUnsafe`): its
`unsafe` definitions forget the element type of a buffer (`CLBuffer.toObj`, `CLBuffer.ofObj`: `unsafeCast`, which
depends on `lcProof`), so the first check applies to its other constants only: the logical definitions, the
instances `KernelOps (CL K)` and their laws. The second and the third check apply as they are. What the driver is
trusted for is stated once, in the module documentation of `NumLeanOpenCL/Kernel/Run.lean`.
-/

open Lean Elab Command

namespace OpenCLTests.Audit

def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- The modules audited under one rule set. -/
structure Target where
  /-- The audited modules: this name and its submodules. -/
  modPrefix : Name
  /-- The structures whose model must not leak into runnable code. -/
  structs : List Name
  /-- Every runnable definition must be `@[extern]` or `@[implemented_by]`. -/
  strict : Bool
  /-- A lower bound on the number of constants found, so that a wrong prefix cannot pass. -/
  minConstants : Nat
  /-- The `unsafe` definitions may use `unsafeCast`: the first check does not apply to them. -/
  trustedUnsafe : Bool := false

/-- The constants of the modules of `t`. -/
def targetConstants (env : Environment) (t : Target) : Array (Name × ConstantInfo) := Id.run do
  let mods := env.header.moduleNames
  let mut out := #[]
  for (n, ci) in env.constants.map₁ do
    if let some idx := env.getModuleIdxFor? n then
      if t.modPrefix.isPrefixOf mods[idx.toNat]! then
        out := out.push (n, ci)
  return out

/-- Compiler-generated definitions of the structures and equation lemmas etc. -/
def isAuxiliary (env : Environment) (n : Name) : Bool :=
  let user := (privateToUserName? n).getD n
  user.isInternalDetail || isAuxRecursor env n || isNoConfusion env n ||
    ["ctorIdx", "casesOn", "recOn", "noConfusion", "noConfusionType", "rec"].contains user.getString!

/-- The constants that make up the model of `s`: its private constructor and fields, and the
eliminators. -/
def isModelName (structs : List Name) (n : Name) : Bool :=
  let user := (privateToUserName? n).getD n
  structs.any fun s =>
    s == user.getPrefix &&
      ["model", "ofModel", "tag", "mk", "casesOn", "recOn", "rec", "noConfusion", "noConfusionType",
        "ctorIdx", "brecOn", "below", "binductionOn"].contains user.getString!

/-- What in `e` touches the model of one of `structs`: a constant of the model, a `match`
auxiliary on such a structure (its type mentions it), or a primitive projection of it. -/
def modelUses (env : Environment) (structs : List Name) (e : Expr) : Array String := Id.run do
  let mut out := #[]
  for c in e.getUsedConstants do
    if isModelName structs c then out := out.push s!"{c}"
    else if Meta.isMatcherCore env c then
      if let some ci := env.find? c then
        if ci.type.getUsedConstants.any structs.contains then out := out.push s!"{c} (match)"
  if (e.find? fun | .proj s _ _ => structs.contains s | _ => false).isSome then
    out := out.push "a primitive projection"
  return out

def audit (t : Target) : CommandElabM Unit := do
  let env ← getEnv
  let cs := targetConstants env t
  if cs.size < t.minConstants then
    throwError "audit: only {cs.size} constants found in {t.modPrefix}.*"
  let mut errors : Array String := #[]
  -- the `@[implemented_by]` targets, and the unsafe helpers they use (transitively)
  let mut reached : Array Name := #[]
  for (n, _) in cs do
    if let some tgt := Compiler.getImplementedBy? env n then reached := reached.push tgt
  let mut i := 0
  while h : i < reached.size do
    if let some (.defnInfo d) := env.find? reached[i] then
      for c in d.value.getUsedConstants do
        if !reached.contains c then
          if let some (.defnInfo d') := env.find? c then
            if d'.safety == .unsafe then reached := reached.push c
    i := i + 1
  for (n, ci) in cs do
    -- 1. foundations
    let isUnsafe := match ci with
      | .defnInfo d => d.safety == .unsafe
      | _ => false
    unless t.trustedUnsafe && isUnsafe do
      let axs ← liftCoreM (collectAxioms n)
      for a in axs do
        unless allowedAxioms.contains a do
          errors := errors.push s!"{n} depends on {a}, which is not one of the three standard ones"
    if let .defnInfo d := ci then
      if d.safety == .unsafe then
        -- 3. unsafe definitions are implementations or their helpers, and never use the model
        unless reached.contains n do
          errors := errors.push s!"unsafe definition {n} is neither an implemented_by target nor used by one"
        for u in modelUses env t.structs d.value do
          errors := errors.push s!"unsafe {n} mentions {u}"
      else if !isAuxiliary env n && !isModelName t.structs n then
        let runs := isExtern env n || (Compiler.getImplementedBy? env n).isSome
        -- 2. runnable definitions
        if t.strict && !runs then
          errors := errors.push s!"definition {n} is neither @[extern] nor @[implemented_by]"
        if !runs then
          for u in modelUses env t.structs d.value do
            errors := errors.push s!"definition {n} is neither @[extern] nor @[implemented_by] and uses {u}"
  unless errors.isEmpty do
    throwError "{t.modPrefix} audit failed:\n{"\n".intercalate errors.toList}"

/-- `CLBuffer` modules: every runnable definition is an extern or `implemented_by`. -/
def clBufferTarget : Target :=
  { modPrefix := `NumLeanOpenCL.Data.CLBuffer, structs := [`NumLean.CLBuffer], strict := true,
    minConstants := 30 }

/-- Device scalar modules: instances and host-data definitions through `toHost` are allowed. -/
def scalarTarget : Target :=
  { modPrefix := `NumLeanOpenCL.Data.Scalar, structs := [`NumLean.CLFloat32, `NumLean.CLComplex32, `NumLean.CLFloat64, `NumLean.CLComplex64],
    strict := false, minConstants := 30 }

/-- Tensor storage modules (`ArrayType (CLBuffer K) (CL K)`, `CLScalar`): instances are allowed;
the runnable definitions (`CLScalar.ofFn`, `ofFnBlocks`) are `@[implemented_by]` loops of externs. -/
def tensorTarget : Target :=
  { modPrefix := `NumLeanOpenCL.Data.Tensor,
    structs := [`NumLean.CLBuffer, `NumLean.CLFloat32, `NumLean.CLComplex32, `NumLean.CLFloat64, `NumLean.CLComplex64], strict := false,
    minConstants := 40 }

/-- Ring-kernel modules (`CLRingScalar`, `CLScalar.tensorScal`, …): as `tensorTarget`, the runnable
definitions are `@[implemented_by]` bodies that call the externs; no `lcProof` or `unsafeCast` (both
depend on `lcProof`, which is not one of the three allowed foundations, so the first check rejects
them). -/
def ringTarget : Target :=
  { modPrefix := `NumLeanOpenCL.Data.Ring,
    structs := [`NumLean.CLBuffer, `NumLean.CLFloat32, `NumLean.CLComplex32, `NumLean.CLFloat64, `NumLean.CLComplex64], strict := false,
    minConstants := 20 }

/-- The reduction-tree specification: pure definitions and laws, no structures. -/
def specTarget : Target :=
  { modPrefix := `NumLeanOpenCL.Spec, structs := [], strict := false, minConstants := 20 }

run_cmd audit clBufferTarget

run_cmd audit scalarTarget

run_cmd audit tensorTarget

run_cmd audit ringTarget

run_cmd audit specTarget

/-- Backend tensor functions (the device lookup maps `CLTensor.gather`, `scatterAdd`): as `ringTarget`, the runnable
definitions are `@[implemented_by]` bodies that call the externs. -/
def clTensorTarget : Target :=
  { modPrefix := `NumLeanOpenCL.Data.CLTensor,
    structs := [`NumLean.CLBuffer, `NumLean.CLFloat32, `NumLean.CLComplex32, `NumLean.CLFloat64, `NumLean.CLComplex64,
      `NumLean.CLLookupMap], strict := false,
    minConstants := 5 }

run_cmd audit clTensorTarget

/-- The kernel maps (`NumLeanOpenCL/Data/Kernel/`): as `ringTarget`: the logical bodies are NumLean's generic kernels
or admissible values, the runnable definitions `@[implemented_by]` bodies that call the externs, and the printers
(`prelude`, `cexprC`, …) are plain string functions that do not use the model. -/
def kernelTarget : Target :=
  { modPrefix := `NumLeanOpenCL.Data.Kernel,
    structs := [`NumLean.CLBuffer, `NumLean.CLFloat32, `NumLean.CLComplex32, `NumLean.CLFloat64, `NumLean.CLComplex64],
    strict := false, minConstants := 20 }

run_cmd audit kernelTarget

/-- The driver of the kernel language (`NumLeanOpenCL/Kernel/`): the logical definitions (`launchCL`, `launchNewCL`, the device
buffers of integers, `Kernel.deviceWidth`) and the instances `KernelOps (CL K)` depend on the three standard
axioms only and do not use the model; the `unsafe` definitions are the `@[implemented_by]` bodies and their
helpers, and may forget the element type of a buffer (`trustedUnsafe`). -/
def kernelDriverTarget : Target :=
  { modPrefix := `NumLeanOpenCL.Kernel,
    structs := [`NumLean.CLBuffer, `NumLean.CLFloat32, `NumLean.CLComplex32, `NumLean.CLFloat64, `NumLean.CLComplex64],
    strict := false, minConstants := 30, trustedUnsafe := true }

run_cmd audit kernelDriverTarget

/-- Runtime foundations only: externs and structures of the runtime, no model structures. -/
def runtimeTarget : Target :=
  { modPrefix := `NumLeanOpenCL.Runtime, structs := [], strict := false, minConstants := 20 }

run_cmd audit runtimeTarget

open NumLean

/-- Occurrences of `needle` in `s`. -/
def count (s needle : String) : Nat := (s.splitOn needle).length - 1

/-- Run-time part: the embedded sources, as compiled, are deterministic by construction. -/
def run : IO Unit := do
  let names ← OpenCL.programNames
  let mut errors : Array String := #[]
  -- `fill`, `layout`, `scalar`, `ring`, `reduce`, `gemv`, `gemm`, `scatter`, `kmap`, `kcmap` (a kernel map's generated
  -- prelude only adds `#define`s before the source, so the checks below hold for every printed kernel too)
  if names.size != 10 then errors := errors.push s!"programNames lists {names.size} sources, expected 10"
  for name in names do
    let src ← OpenCL.programSource name
    let pragma := "#pragma OPENCL FP_CONTRACT OFF"
    match src.splitOn pragma with
    | before :: _ :: _ =>
      if count before "__kernel" != 0 then errors := errors.push s!"{name}: a __kernel precedes FP_CONTRACT OFF"
    | _ => errors := errors.push s!"{name}: no `{pragma}`"
    for bad in ["atomic_", "atom_"] do
      if count src bad != 0 then errors := errors.push s!"{name}: contains {bad}"
    if count src "__kernel" == 0 then errors := errors.push s!"{name}: no __kernel"
  if names.size != 10 || !errors.isEmpty then
    throw (IO.userError s!"OpenCLTests.Audit:\n{"\n".intercalate errors.toList}")
  -- unknown sources and relaxed-math options are rejected
  match (← (OpenCL.programSource "nope").toBaseIO) with
  | .ok _ => throw (IO.userError "OpenCLTests.Audit: programSource accepted an unknown name")
  | .error _ => pure ()
  OpenCL.init
  for opt in ["-cl-fast-relaxed-math", "-cl-mad-enable", "-cl-unsafe-math-optimizations"] do
    match (← (OpenCL.buildProgram "fill" s!"-D X=1 {opt}").toBaseIO) with
    | .ok _ => throw (IO.userError s!"OpenCLTests.Audit: buildProgram accepted {opt}")
    | .error _ => pure ()
  IO.println s!"OpenCLTests.Audit: ok ({names.size} sources)"

end OpenCLTests.Audit
