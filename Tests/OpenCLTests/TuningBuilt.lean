/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLeanOpenCL

/-!
# The device tuning is fixed when NumLeanOpenCL is built

* `OpenCL.Tuning.builtTables` is a definition whose value is made of constructors, numerals and strings only (no
  read of a file or of the environment, no parser), and it is the map of the built file (`builtText`);
* `tablesFor`: the entry of a device by its safe name, else the entry `*`, else the default tables;
* `current` is `tablesFor runDevice`, and in this run `runDevice` is the selected device (or `""` when the build
  has no entry).

That a new setting rebuilds the table and its importers: `Tests/tuning-build.sh` (Lake in subprocesses).
-/

open Lean Meta NumLean NumLean.OpenCL.Tuning

namespace OpenCLTests.TuningBuilt

/-- The constants a literal of the map may use. -/
def literalConsts : List Name :=
  [``List.cons, ``List.nil, ``Prod.mk, ``Prod, ``String, ``Tables.mk, ``Tables, ``NumLean.KernelLang.DeviceTune.mk,
    ``Bool.true, ``Bool.false, ``OfNat.ofNat, ``instOfNatNat, ``Nat]

-- `builtTables` is a definition whose value is a literal
#eval show MetaM Unit from do
  let some (.defnInfo d) := (← getEnv).find? ``builtTables | throwError "builtTables is not a definition"
  for c in d.value.getUsedConstants do
    unless literalConsts.contains c do throwError "builtTables is not a literal: it uses {c}"

-- it is the map of the built file
#guard (NumLean.KernelLang.Tuning.parseBuilt spec builtText).toOption == some builtTables

-- the lookup of a device
#guard (Tables.parse Tables.default "numlean-opencl-tuning 1\nf64 gemvLg 5\n").toOption.map (·.f64.gemvLg) == some 5

/-- The test in the program: `current` is the table of the device of the run. -/
def run : IO Unit := do
  unless current == tablesFor runDevice do throw <| IO.userError "TuningBuilt: current is not tablesFor runDevice"
  if builtTables.isEmpty then
    unless runDevice == "" && current == Tables.default do
      throw <| IO.userError "TuningBuilt: a build without entries has not the default tables"
  else
    unless runDevice == (← OpenCL.selectedDeviceName) do
      throw <| IO.userError "TuningBuilt: the device of the tuning is not the selected device"
  IO.println s!"TuningBuilt: the tables of this build are a literal ({builtTables.length} entries); the run uses the entry of {if runDevice.isEmpty then "no device (the default tables)" else runDevice}"

end OpenCLTests.TuningBuilt
