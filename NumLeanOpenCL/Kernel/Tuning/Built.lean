/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Kernel.Tuning
meta import NumLeanOpenCL.Kernel.Tuning
public meta import Lean.Elab.Term
public meta import Lean.ToExpr

/-!
# The tuning tables of the OpenCL backend in this build

The tuning of the device kernels (`Kernel/Tuning.lean`) is **a map from devices to tables, fixed when
NumLeanOpenCL is built**, and the table of a run is the entry of the device the run selects:

* `OpenCL.Tuning.builtTables`: the map, a literal (constructors and numerals) that an elaborator makes from the
  built file `<NumLeanOpenCL>/.lake/numlean-tuning/opencl.txt` (`NumLean.KernelLang.Tuning.readBuilt`). The
  `lakefile.lean` (target `numleanTuningOpenCL`) writes that file from the setting `NUMLEAN_TUNING_OPENCL`, else
  `NUMLEAN_TUNING`, at `lake build`: unset or `default`: no entry; `native`: every
  `<cache>/opencl/<device>/tuning-v1.txt` of the user's cache (`~/.cache/numlean`), keyed by the directory, which is
  the device name made safe (`Tuning.sanitize`); a directory: the same below it; a file: the entry `*` (every
  device). The library of this module (`NumLeanOpenCLTuningBuilt`) has the content of the built file as its trace,
  so a new setting rebuilds this module and everything that imports it. `OpenCL.Tuning.builtText` keeps the file.
* `OpenCL.Tuning.tablesFor device`: the entry of a device (its name made safe), else the entry `*`, else the
  default tables. A pure function of the build and the device.
* `OpenCL.Tuning.runDevice`: **the device of this run**, the `"platform / device"` string of the device the runtime
  selects (`OpenCL.selectedDeviceName`), read once when the program starts, and only when the map has an entry (with
  the default build nothing is read and OpenCL is not touched; `runDevice` is then `""`).
* **`OpenCL.Tuning.current`**: `tablesFor runDevice`.

**What the logic assumes.** `runDevice` is, for the logic, an opaque constant: the device that runs. Within a
process it has one value, and it is the device that computes: the C runtime selects the device once per process
(`select_once` in `c/numleanopencl_runtime.c`) and both `selectedDeviceName` and the creation of the context use
that selection, so the environment cannot move a run to another device after its table was chosen. Between
processes it is a device choice (`NUMLEAN_OPENCL_DEVICE`, the hardware), like the device itself, whose float
semantics are assumed to be the host's (`docs/design/overview.md`, "Limitations"). Two processes on two devices whose entries
differ compute different (lawful) bits; a proof by `native_decide` that launches device kernels is a claim about the
device of the process that elaborates it, as every run on a device is. With the default build (no entry) every
device has the default tables, and the table does not depend on the device at all.
-/

public section

namespace NumLean.OpenCL.Tuning

open Lean Elab Term NumLean.KernelLang

/-- The term of a `DeviceTune`: its constructor applied to its fields. -/
meta instance : ToExpr DeviceTune where
  toExpr t := mkAppN (mkConst ``DeviceTune.mk)
    #[toExpr t.wide, toExpr t.reduceOne, toExpr t.reducePer, toExpr t.reduceMin, toExpr t.reduceMax,
      toExpr t.gemvRows, toExpr t.gemvLgSmall, toExpr t.gemvLg, toExpr t.gemmMinGroups, toExpr t.gemmMaxTile,
      toExpr t.cxRegB, toExpr t.cxMinGroups]
  toTypeExpr := mkConst ``DeviceTune

/-- The term of the tables of the four scalars. -/
meta instance : ToExpr Tables where
  toExpr t := mkApp4 (mkConst ``Tables.mk) (toExpr t.f32) (toExpr t.f64) (toExpr t.c32) (toExpr t.c64)
  toTypeExpr := mkConst ``Tables

/-- `opencl_tuning_built_text%`: the built file of the backend `opencl`, as a string literal. -/
syntax (name := builtTextElab) "opencl_tuning_built_text%" : term

/-- `opencl_tuning_built%`: the map of the built file, from device names to tables, as a term of constructors. -/
syntax (name := builtElab) "opencl_tuning_built%" : term

/-- The elaborator of `opencl_tuning_built_text%`. -/
@[term_elab builtTextElab] meta def elabBuiltText : TermElab := fun _ _ => do
  return mkStrLit (← KernelLang.Tuning.readBuilt spec.backend)

/-- The elaborator of `opencl_tuning_built%`: every section of the built file read over the default tables; an
error when one does not parse. -/
@[term_elab builtElab] meta def elabBuilt : TermElab := fun _ _ => do
  let text ← KernelLang.Tuning.readBuilt spec.backend
  match KernelLang.Tuning.parseBuilt spec text with
  | .error e => throwError "NumLeanOpenCL: the tuning of the device kernels for this build does not parse: {e}"
  | .ok ts => return toExpr ts

/-- **The built file of the backend `opencl`** when this module was elaborated. -/
@[expose] def builtText : String := opencl_tuning_built_text%

/-- **The tables of this build, by device** (the safe name of a device, or `*` for every device): a literal. -/
@[expose, irreducible] def builtTables : List (String × Tables) := opencl_tuning_built%

/-- **The table of a device**: its entry, else the entry `*`, else the default tables. -/
@[expose] def tablesFor (device : String) : Tables :=
  match builtTables.lookup (KernelLang.Tuning.sanitize device) with
  | some t => t
  | none => (builtTables.lookup "*").getD Tables.default

/-- **The device of this run** (see the module documentation): read once when the program starts, and only when
the build has an entry; `""` otherwise. -/
initialize runDevice : String ← do
  if builtTables.isEmpty then return "" else device

/-- **The tables of this run**: the entry of the device of the run (`tablesFor runDevice`). -/
@[expose] def current : Tables := tablesFor runDevice

end NumLean.OpenCL.Tuning
