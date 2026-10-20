import NumLean
import NumLeanOpenCL

open NumLean

def main : IO UInt32 := do
  let names ← OpenCL.deviceNames
  IO.println s!"OpenCL devices: {names}"
  if names.isEmpty then
    IO.eprintln "no OpenCL device found"
    return 1
  -- NumLean links and runs on the host.
  let x : Float32^[3] := 1
  IO.println s!"host tensor: {x}"
  return 0
