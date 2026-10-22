import Lean
import NumLeanOpenCL

/-!
# Audit of `NumLeanOpenCL.Data.CLBuffer.*` (checked at build time)

`run_cmd` below fails the build unless, for every constant of the modules
`NumLeanOpenCL.Data.CLBuffer.*`:

1. its dependencies outside definitions and theorems are only `propext`, `Classical.choice` and
   `Quot.sound` (`Lean.collectAxioms`);
2. every runnable definition (a `def`, other than the compiler's auxiliary ones, the private
   `model`/`ofModel` and the `unsafe` implementations) is `@[extern]` or `@[implemented_by]`, and
   every `unsafe` definition is the target of an `@[implemented_by]`;
3. no `unsafe` implementation mentions `model` or `ofModel` (they appear only in logical bodies
   and proofs).

An unfinished proof would be a fourth dependency, so it fails the first check.
-/

open Lean Elab Command

namespace OpenCLTests.Audit

def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- The constants of `NumLeanOpenCL.Data.CLBuffer.*` modules. -/
def clBufferConstants (env : Environment) : Array (Name × ConstantInfo) := Id.run do
  let mods := env.header.moduleNames
  let mut out := #[]
  for (n, ci) in env.constants.map₁ do
    if let some idx := env.getModuleIdxFor? n then
      if `NumLeanOpenCL.Data.CLBuffer |>.isPrefixOf mods[idx.toNat]! then
        out := out.push (n, ci)
  return out

/-- Compiler-generated definitions of the structure `CLBuffer` and equation lemmas etc. -/
def isAuxiliary (env : Environment) (n : Name) : Bool :=
  let user := (privateToUserName? n).getD n
  user.isInternalDetail || isAuxRecursor env n || isNoConfusion env n ||
    ["ctorIdx", "casesOn", "recOn", "noConfusion", "noConfusionType", "rec"].contains user.getString!

/-- The private field and constructor of `CLBuffer`. -/
def isModelName (n : Name) : Bool :=
  let user := (privateToUserName? n).getD n
  user == `NumLean.CLBuffer.model || user == `NumLean.CLBuffer.ofModel

run_cmd do
  let env ← getEnv
  let cs := clBufferConstants env
  if cs.size < 30 then throwError "audit: only {cs.size} constants found in NumLeanOpenCL.Data.CLBuffer.*"
  let mut errors : Array String := #[]
  -- the `@[implemented_by]` targets
  let mut targets : Array Name := #[]
  for (n, _) in cs do
    if let some t := Compiler.getImplementedBy? env n then targets := targets.push t
  for (n, ci) in cs do
    -- 1. foundations
    let axs ← liftCoreM (collectAxioms n)
    for a in axs do
      unless allowedAxioms.contains a do
        errors := errors.push s!"{n} depends on {a}, which is not one of the three standard ones"
    -- 2. runnable definitions
    if let .defnInfo d := ci then
      if d.safety == .unsafe then
        unless targets.contains n do
          errors := errors.push s!"unsafe definition {n} is not an implemented_by target"
        -- 3. the implementations never touch the model
        for c in d.value.getUsedConstants do
          if isModelName c then errors := errors.push s!"unsafe {n} mentions {c}"
      else if !isAuxiliary env n && !isModelName n then
        unless isExtern env n || (Compiler.getImplementedBy? env n).isSome do
          errors := errors.push s!"definition {n} is neither @[extern] nor @[implemented_by]"
  unless errors.isEmpty do
    throwError "NumLeanOpenCL.Data.CLBuffer audit failed:\n{"\n".intercalate errors.toList}"

end OpenCLTests.Audit
