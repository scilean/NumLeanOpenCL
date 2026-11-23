module

public import NumLean.Kernel.Tuning
public import NumLean.Kernel.DeviceTune
public import NumLeanOpenCL.Runtime

/-!
# The tuning of the OpenCL backend

NumLean's kernels make their device choices by a table (`NumLean.KernelLang.DeviceTune`, NumLean's
`Kernel/DeviceTune.lean`): the work-groups of a reduction, the lanes of a row of a matrix-vector product, the tile
of a matrix product, the register-blocked complex product. This file gives the backend `opencl` its tuning in the
sense of NumLean's `Kernel/Tuning.lean`:

* `OpenCL.Tuning.Tables`: a `DeviceTune` for `Float32`, `Float64`, `Complex32` and `Complex64`; the default tables
  are `DeviceTune.f32`, `f64`, `c32`, `c64` (the constants measured on the RTX 5070 Ti).
* a text format: the header `numlean-opencl-tuning 1`, then lines `<scalar> <field> <value>` such as
  `f64 gemvLg 5` (`Tables.toText`, `Tables.parse`; a file is read over the default tables, the lines it does not
  have keep their value; `cxRegB` is `0` or `1`).
* `OpenCL.Tuning.spec`: the backend `opencl`, version `1`; `OpenCL.Tuning.device`: the `"platform / device"`
  string of the device that the runtime selects (`OpenCL.selectedDeviceName`; the same rule as `init`), so that a
  GPU and a driver that runs on the CPU have tables of their own.
* **`OpenCL.Tuning.current`: the tables of this run**, read once when the program starts: from the setting of
  NumLean (`NUMLEAN_TUNING_OPENCL`, else `NUMLEAN_TUNING`: `default`, `native` or a path). With the default setting
  OpenCL is not touched; otherwise the devices are enumerated (no context is created, so `enableProfiling` may
  still follow). The structures of the generated kernels read it (`deviceRingOps32`, … in `Kernel/Ring.lean`,
  `Kernel/Complex.lean`).

**Determinism and the laws.** As for the host: a table is fixed for a run, so the same device with the same
setting computes the same bits in every run; a table changes the groups of the reductions and the lanes of the
matrix-vector products (the order of their sums) and the tiles of the products, and every value is lawful
(NumLean proves the operations for every `DeviceTune`). For the logic `current` is an opaque constant.

The tuner is `lake exe tuneOpenCL` (`Tools/TuneOpenCL.lean`).
-/

public section

namespace NumLean.OpenCL.Tuning

open NumLean.KernelLang

/-- **The tables of the backend**: a `DeviceTune` per scalar. -/
structure Tables where
  f32 : DeviceTune := DeviceTune.f32
  f64 : DeviceTune := DeviceTune.f64
  c32 : DeviceTune := DeviceTune.c32
  c64 : DeviceTune := DeviceTune.c64
  deriving Repr, Inhabited, DecidableEq

/-- The default tables: the constants measured on the RTX 5070 Ti. -/
def Tables.default : Tables := {}

/-- The names of the scalars in a file. -/
def precs : List String := ["f32", "f64", "c32", "c64"]

/-- The table of a scalar. -/
def Tables.get? (ts : Tables) : String → Option DeviceTune
  | "f32" => some ts.f32 | "f64" => some ts.f64 | "c32" => some ts.c32 | "c64" => some ts.c64 | _ => none

/-- The tables with the table of a scalar replaced. -/
def Tables.set? (ts : Tables) (prec : String) (t : DeviceTune) : Option Tables :=
  match prec with
  | "f32" => some { ts with f32 := t } | "f64" => some { ts with f64 := t }
  | "c32" => some { ts with c32 := t } | "c64" => some { ts with c64 := t } | _ => none

/-- **A field of a `DeviceTune` in a file**: its name, its value, the table with a new value, and the largest value
a file may give (`2 ^ 62` for no bound: the lanes of a row are at most `2 ^ 10`, a work-group of `1024`). -/
structure Field where
  name : String
  get : DeviceTune → Nat
  set : DeviceTune → Nat → DeviceTune
  max : Nat := 2 ^ 62

/-- The fields of a file, in its order. `wide` is not one: it is the width of the scalar. -/
def fields : List Field :=
  [ { name := "reduceOne", get := (·.reduceOne), set := fun t v => { t with reduceOne := v } },
    { name := "reducePer", get := (·.reducePer), set := fun t v => { t with reducePer := v } },
    { name := "reduceMin", get := (·.reduceMin), set := fun t v => { t with reduceMin := v } },
    { name := "reduceMax", get := (·.reduceMax), set := fun t v => { t with reduceMax := v } },
    { name := "gemvRows", get := (·.gemvRows), set := fun t v => { t with gemvRows := v } },
    { name := "gemvLgSmall", get := (·.gemvLgSmall), set := fun t v => { t with gemvLgSmall := v }, max := 10 },
    { name := "gemvLg", get := (·.gemvLg), set := fun t v => { t with gemvLg := v }, max := 10 },
    { name := "gemmMinGroups", get := (·.gemmMinGroups), set := fun t v => { t with gemmMinGroups := v } },
    { name := "gemmMaxTile", get := (·.gemmMaxTile), set := fun t v => { t with gemmMaxTile := v } },
    { name := "cxRegB", get := fun t => if t.cxRegB then 1 else 0, set := fun t v => { t with cxRegB := v != 0 },
      max := 1 },
    { name := "cxMinGroups", get := (·.cxMinGroups), set := fun t v => { t with cxMinGroups := v } } ]

/-- The first line of a file. -/
def header : String := "numlean-opencl-tuning 1"

/-- **The tables as a tuning file**: the header, then a line per scalar and field. -/
def Tables.toText (ts : Tables) : String := Id.run do
  let mut out := header ++ "\n"
  for prec in precs do
    if let some t := ts.get? prec then
      for f in fields do
        out := out ++ s!"{prec} {f.name} {f.get t}\n"
  return out

/-- The words of a line, without empty ones. -/
def words (line : String) : List String :=
  (line.split (fun c => c == ' ' || c == '\t' || c == '\r')).toList.map (·.toString) |>.filter (· ≠ "")

/-- **A tuning file read over the tables `base`**: the lines of the file replace their fields, the others keep their
value. Empty lines and lines that start with `#` are skipped. An error names the line. -/
def Tables.parse (base : Tables) (text : String) : Except String Tables := do
  let lines := (text.splitOn "\n").map words |>.filter fun ws => !ws.isEmpty && !(ws.head!.startsWith "#")
  match lines with
  | [] => throw "an empty file (no header)"
  | hd :: rest =>
    unless " ".intercalate hd == header do
      throw s!"the first line is not `{header}`"
    let mut ts := base
    for ws in rest do
      let line := " ".intercalate ws
      match ws with
      | [prec, name, v] =>
        let some t := ts.get? prec | throw s!"unknown scalar `{prec}` in `{line}`"
        let some f := fields.find? (·.name == name) | throw s!"unknown field `{name}` in `{line}`"
        let some v := v.toNat? | throw s!"not a natural number: `{v}` in `{line}`"
        unless v ≤ f.max do throw s!"`{name}` is at most {f.max}: `{line}`"
        let some ts' := ts.set? prec (f.set t v) | throw s!"unknown scalar `{prec}`"
        ts := ts'
      | _ => throw s!"a line is a scalar, a field and a value: `{line}`"
    return ts

/-- **The tables of the device kernels as the tuning of a backend**: the backend `opencl`, the format `1`. -/
def spec : KernelLang.Tuning.Spec Tables where
  backend := "opencl"
  version := 1
  default := Tables.default
  parse := Tables.parse

/-- **The device of the backend**: the `"platform / device"` string of the device that the runtime selects
(`OpenCL.selectedDeviceName`), `none-found` when there is none. -/
def device : IO String := do
  let d ← OpenCL.selectedDeviceName
  return if d.isEmpty then "none-found" else d

/-- **The tables of this run**, read once when the program starts (the module documentation has the settings).
With the default setting nothing is read and OpenCL is not touched. For the logic an opaque constant. -/
initialize current : Tables ← do
  match ← KernelLang.Tuning.setting spec.backend with
  | .default => return Tables.default
  | _ => KernelLang.Tuning.load spec (← device)

end NumLean.OpenCL.Tuning
