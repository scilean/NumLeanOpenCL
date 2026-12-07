/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLeanOpenCL

/-!
# Runtime core tests

`init`, `deviceInfo`, the counters, and the device selection by `NUMLEAN_OPENCL_DEVICE`. The
selection is fixed per process, so it is tested in child processes: this executable run with
`--init` (see `Tests.lean`) and the variable set.
-/

open NumLean

namespace OpenCLTests.Runtime

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.Runtime: {msg}")

/-- The child process of the device-selection tests: initialise and print the device info. -/
def initChild : IO UInt32 := do
  try
    OpenCL.init
    IO.println (← OpenCL.deviceInfo)
    return 0
  catch e =>
    IO.eprintln s!"{e}"
    return 1

/-- Runs this executable as `--init` with `NUMLEAN_OPENCL_DEVICE` set to `value`. -/
def runChild (value : String) : IO IO.Process.Output := do
  IO.Process.output
    { cmd := (← IO.appPath).toString, args := #["--init"], env := #[("NUMLEAN_OPENCL_DEVICE", some value)] }

/-- The device part of a `"platform / device"` string. -/
def deviceOf (name : String) : String :=
  match name.splitOn " / " with
  | _ :: rest => " / ".intercalate rest
  | [] => name

def counterNames : Array String :=
  #["kernelLaunches", "hostSyncs", "bytesUp", "bytesDown", "scalarTransfers", "allocations"]

def field (c : OpenCL.Counters) : Nat → Nat
  | 0 => c.kernelLaunches | 1 => c.hostSyncs | 2 => c.bytesUp
  | 3 => c.bytesDown | 4 => c.scalarTransfers | _ => c.allocations

def testInit : IO Unit := do
  OpenCL.init
  OpenCL.init
  let info ← OpenCL.deviceInfo
  check (!info.isEmpty) "deviceInfo is empty"
  IO.println info

def testCounters : IO Unit := do
  OpenCL.resetCounters
  check ((← OpenCL.counters) == {}) "counters are not zero after resetCounters"
  -- every counter is its own field, and counts accumulate
  for i in [0:6] do
    OpenCL.resetCounters
    OpenCL.debugAddCounter i.toUInt32 3
    OpenCL.debugAddCounter i.toUInt32 4
    let c ← OpenCL.counters
    for j in [0:6] do
      check (field c j == if i == j then 7 else 0) s!"counter {counterNames[i]!} touched {counterNames[j]!}"
  -- a 64-bit value survives the conversion to `Nat`
  OpenCL.resetCounters
  OpenCL.debugAddCounter 2 0xFFFF_FFFF_FFFF_FFFF
  check ((← OpenCL.counters).bytesUp == 0xFFFF_FFFF_FFFF_FFFF) "64-bit counter value"
  -- differences
  OpenCL.resetCounters
  let ((), d) ← OpenCL.withCounters do
    OpenCL.debugAddCounter 0 2
    OpenCL.debugAddCounter 1 1
  check (d == { kernelLaunches := 2, hostSyncs := 1 }) "withCounters"
  check (({ bytesUp := 1 } : OpenCL.Counters) - { bytesUp := 5 } == {}) "Counters.sub truncates"
  OpenCL.debugAddCounter 3 9
  OpenCL.resetCounters
  check ((← OpenCL.counters) == {}) "resetCounters"
  match (← (OpenCL.debugAddCounter 6 1).toBaseIO) with
  | .ok _ => throw (IO.userError "OpenCLTests.Runtime: debugAddCounter accepted a bad index")
  | .error _ => pure ()

/-- Selecting the device `i` by index and by its full name gives that device. -/
def testSelection : IO Unit := do
  let names ← OpenCL.deviceNames
  check (!names.isEmpty) "no OpenCL device"
  for i in [0:names.size] do
    let want := s!"device: {deviceOf names[i]!}"
    for value in [toString i, names[i]!] do
      let out ← runChild value
      check (out.exitCode == 0) s!"NUMLEAN_OPENCL_DEVICE={value} failed: {out.stderr}"
      check ((out.stdout.splitOn "\n").contains want)
        s!"NUMLEAN_OPENCL_DEVICE={value} selected the wrong device: {out.stdout}"
  -- lower case substring of the device name
  let sub := (deviceOf names[0]!).toLower
  let out ← runChild sub
  check (out.exitCode == 0) s!"NUMLEAN_OPENCL_DEVICE={sub} failed: {out.stderr}"
  for bad in [toString names.size, "99999", "no such device"] do
    let out ← runChild bad
    check (out.exitCode != 0) s!"NUMLEAN_OPENCL_DEVICE={bad} was accepted"
    check ((out.stderr.splitOn "NUMLEAN_OPENCL_DEVICE").length > 1)
      s!"NUMLEAN_OPENCL_DEVICE={bad}: the error does not name the variable: {out.stderr}"

/-- The option sets used for each embedded source (`fill`: every size class; `scalar`, `ring`,
`reduce`, `gemv`, `scatter` and `gemm`: the real and the complex program, `gemv` and `gemm` with and without
`beta` and the complex ones also with the conjugation flags; `gemm` with the tile sizes 16, 8, 1;
`kmap`/`kcmap`: the real resp. complex template with an empty parameter list and no expression, which
compiles the helpers (the kernels themselves are built from printed preludes in the `KernelMap` group)). -/
def programOptions (name : String) : Option (Array String) :=
  match name with
  | "fill" => some ((#[1, 2, 4, 8, 16, 3, 12, 32, 128, 129, 1000] : Array Nat).map fun n => s!"-DELEM_BYTES={n}")
  | "layout" => some ((#[1, 2, 4, 8, 12, 16] : Array Nat).map fun n => s!"-DELEM_BYTES={n}")
  | "scalar" => some #["-DT=float -DR=float -DIS_COMPLEX=0", "-DT=float2 -DR=float -DIS_COMPLEX=1"]
  | "ring" => some #["-DT=float -DR=float -DIS_COMPLEX=0", "-DT=float2 -DR=float -DIS_COMPLEX=1"]
  | "reduce" => some #["-DT=float -DR=float -DIS_COMPLEX=0", "-DT=float2 -DR=float -DIS_COMPLEX=1"]
  | "gemv" => some #["-DT=float -DR=float -DIS_COMPLEX=0 -DHAS_BETA=1", "-DT=float -DR=float -DIS_COMPLEX=0 -DHAS_BETA=0",
      "-DT=float2 -DR=float -DIS_COMPLEX=1 -DHAS_BETA=1", "-DT=float2 -DR=float -DIS_COMPLEX=1 -DHAS_BETA=0 -DCONJ_A=1"]
  | "scatter" => some #["-DT=float -DR=float -DIS_COMPLEX=0", "-DT=float2 -DR=float -DIS_COMPLEX=1"]
  | "kmap" => some #["-DT=float -DR=float -DIS_COMPLEX=0 -DKPARAMS= -DKLOAD="]
  | "kcmap" => some #["-DT=float2 -DR=float -DIS_COMPLEX=1 -DKPARAMS= -DKLOAD="]
  | "gemm" => some ((#[16, 8, 1] : Array Nat).flatMap fun ts =>
      #[s!"-DT=float -DR=float -DIS_COMPLEX=0 -DHAS_BETA=1 -DTS={ts}",
        s!"-DT=float -DR=float -DIS_COMPLEX=0 -DHAS_BETA=0 -DTS={ts}",
        s!"-DT=float2 -DR=float -DIS_COMPLEX=1 -DHAS_BETA=1 -DTS={ts}",
        s!"-DT=float2 -DR=float -DIS_COMPLEX=1 -DHAS_BETA=0 -DCONJ_A=1 -DCONJ_B=1 -DTS={ts}"])
  | _ => none

def failsWith (act : IO Unit) (needle : String) (msg : String) : IO Unit := do
  match (← act.toBaseIO) with
  | .ok _ => throw (IO.userError s!"OpenCLTests.Runtime: {msg}: no error")
  | .error e =>
    check (((toString e).splitOn needle).length > 1) s!"{msg}: the error does not mention '{needle}': {e}"

def testPrograms : IO Unit := do
  let names ← OpenCL.programNames
  check (names.contains "fill") "the fill source is not embedded"
  for name in names do
    let some opts := programOptions name
      | throw (IO.userError s!"OpenCLTests.Runtime: no option sets for the embedded source {name}")
    for o in opts do
      try OpenCL.buildProgram name o
      catch e => throw (IO.userError s!"OpenCLTests.Runtime: {name} with {o}: {e}")
  -- the program cache: the same (name, options) builds once
  let o := "-DELEM_BYTES=4 -DCACHE_TEST=1"
  let b0 ← OpenCL.programBuilds
  OpenCL.buildProgram "fill" o
  let b1 ← OpenCL.programBuilds
  OpenCL.buildProgram "fill" o
  OpenCL.buildProgram "fill" o
  let b2 ← OpenCL.programBuilds
  check (b1 == b0 + 1) "first build of a new option set does not build exactly once"
  check (b2 == b1) "a cached program was built again"
  -- failures are IO errors: a missing macro (`#error` in the source), a bad option, an unknown source
  failsWith (OpenCL.buildProgram "fill" "") "ELEM_BYTES" "build without ELEM_BYTES"
  failsWith (OpenCL.buildProgram "fill" "-DELEM_BYTES=") "CL_BUILD_PROGRAM_FAILURE" "build with an empty ELEM_BYTES"
  failsWith (OpenCL.buildProgram "no_such_source" "") "no_such_source" "unknown source"

def run : IO Unit := do
  testInit
  testCounters
  testPrograms
  testSelection
  IO.println "OpenCLTests.Runtime: ok"

end OpenCLTests.Runtime
