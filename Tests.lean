import NumLean
import NumLeanOpenCL
import OpenCLTests.Runtime
import OpenCLTests.CLBuffer

open NumLean

/-- Runs one test group; a failure is reported and gives a non-zero exit code. -/
def runGroup (name : String) (act : IO Unit) : IO Bool := do
  try
    act
    return true
  catch e =>
    IO.eprintln s!"FAILED {name}: {e}"
    return false

def main (args : List String) : IO UInt32 := do
  -- Child process of the device-selection tests (`Tests/OpenCLTests/Runtime.lean`).
  if args == ["--init"] then return (← OpenCLTests.Runtime.initChild)
  let names ← OpenCL.deviceNames
  IO.println s!"OpenCL devices: {names}"
  if names.isEmpty then
    IO.eprintln "no OpenCL device found"
    return 1
  -- NumLean links and runs on the host.
  let x : Float32^[3] := 1
  IO.println s!"host tensor: {x}"
  let ok₁ ← runGroup "Runtime" OpenCLTests.Runtime.run
  let ok₂ ← runGroup "CLBuffer" OpenCLTests.CLBuffer.run
  return if ok₁ && ok₂ then 0 else 1
