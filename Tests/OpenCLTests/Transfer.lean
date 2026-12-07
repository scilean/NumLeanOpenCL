/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer

/-!
# The transfer queue (`NUMLEAN_OPENCL_XFER=1`, opt-in)

The parent checks that it is off by default (`deviceInfo`), then runs this executable as `--xfer` with
`NUMLEAN_OPENCL_XFER=1`. The child stresses the ordering of uploads on the transfer queue against the main queue, with
large tensors (8 MB, above the threshold) so that the transfer path and pooled targets with release markers are used:
30 rounds of `Xₖ = ofHost Hₖ` (contents differ per round), `Yₖ = Xₖ + Xₖ₋₁` and `Zₖ = 2 • Yₖ` with no sync in between,
dropping the operands as it goes (so their buffers return to the pool and are reused by later uploads while earlier
kernels may still read them), then every `Zₖ` read back and compared bit for bit with the host.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)

namespace OpenCLTests.Transfer

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.Transfer: {msg}")

def n : Nat := 2 * 1024 * 1024  -- 8 MB of Float32

def hostRound (k : Nat) : Float32^[n] :=
  Tensor.ofFn fun i => Float32.ofNat ((i.val * 31 + k * 7919) % 1000) * 0.25 - 100

def xferChild : IO UInt32 := do
  try
    OpenCL.init
    check (((← OpenCL.deviceInfo).splitOn "transfer queue: on").length > 1) "the transfer queue is not on"
    let rounds := 30
    let mut prev : (CL Float32)^[n] ← inside Tensor.ofHost (hostRound 0)
    let mut outs : Array ((CL Float32)^[n]) := #[]
    for k in [1:rounds + 1] do
      let x : (CL Float32)^[n] ← inside Tensor.ofHost (hostRound k)
      let y ← inside (fun p : (CL Float32)^[n] × (CL Float32)^[n] => p.1 + p.2) (x, prev)
      let z ← inside (fun t : (CL Float32)^[n] => (2 : CL Float32) • t) y
      outs := outs.push z
      prev := x
    for k in [1:rounds + 1] do
      let zH : Float32^[n] ← inside Tensor.toHost outs[k - 1]!
      let want : Float32^[n] := (2 : Float32) • (hostRound k + hostRound (k - 1))
      check (OpenCLTests.CLBuffer.sameElems zH.data want.data) s!"round {k}: differs from the host"
    IO.println s!"transfer child: {rounds} rounds of 8 MB uploads with reuse, bit for bit"
    IO.println "transfer child: ok"
    return 0
  catch e =>
    IO.eprintln s!"{e}"
    return 1

def run : IO Unit := do
  OpenCL.init
  if (← IO.getEnv "NUMLEAN_OPENCL_XFER") != some "1" then
    check (((← OpenCL.deviceInfo).splitOn "transfer queue: off").length > 1) "the transfer queue is on by default"
  let out ← IO.Process.output
    { cmd := (← IO.appPath).toString, args := #["--xfer"], env := #[("NUMLEAN_OPENCL_XFER", some "1")] }
  check (out.exitCode == 0) s!"the transfer child failed: {out.stderr}"
  -- without OpenCL 2 (no transfer queue) the child reports that and fails: accept only its success
  check ((out.stdout.splitOn "transfer child: ok").length > 1) s!"the transfer child did not finish: {out.stdout}"
  IO.print out.stdout
  IO.println "OpenCLTests.Transfer: ok"

end OpenCLTests.Transfer
