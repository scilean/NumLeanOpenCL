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

def run : IO Unit := do
  testInit
  testCounters
  testSelection
  IO.println "OpenCLTests.Runtime: ok"

end OpenCLTests.Runtime
