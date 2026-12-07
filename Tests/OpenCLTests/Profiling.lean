/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.RingReduce

/-!
# Queue profiling (`OpenCL.enableProfiling`, `profilingEnabled`, `takeKernelTimes`)

Profiling must be chosen before OpenCL is initialised, so the profiling run is a child process: this
executable run with `--profile` (see `Tests.lean`). The child
1. calls `enableProfiling` (`profilingEnabled` is then true, `takeKernelTimes` is `#[]` and costs no sync);
2. runs, on `(CL Float32)^[4096]`, a `replicate`, an `Axpy.axpy` and an `inner` (through NumLean's API with the
   hand-written structure `HandWritten.tensorRingOps`, whose kernels have names, counted);
3. checks that `takeKernelTimes` names the kernels `fill`, `ring_axpy`, `reduce_dot_stage1` and `reduce_stage2`,
   that their launches add up to the `kernelLaunches` delta (4) and that every time is positive, that the take
   costs exactly one host sync, and that a second take is `#[]` and costs nothing;
4. checks that the results equal those of the same run without profiling (the host evaluation: the `Axpy.axpy`
   bit for bit, the `inner` within the bound `OpenCLTests.RingReduce.seqBound`) and that `deviceInfo` says `queue profiling: on`.

The main process (`run`, group `Profiling`) checks that after `init`, `profilingEnabled` is false,
`enableProfiling` is an IO error (the queue exists without profiling), `deviceInfo` says `queue profiling: off`,
and that with profiling off a launched kernel records nothing: `takeKernelTimes` is `#[]` with no sync, and the
counters of the launch are the usual ones. Then it runs the child and checks its exit code and output.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)

namespace OpenCLTests.Profiling

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.Profiling: {msg}")

abbrev Vec (n : Nat) := (CL Float32)^[n]

def n : Nat := 4096

def gen (i : Nat) : Float32 := (Float32.ofNat ((i * 7919) % 2001) - 1000.0) * 0.0137

def hostVec (seed : Nat) : Float32^[n] := Tensor.ofFn fun i => gen (seed + i.val)

/-- `replicate 1.5`, `Axpy.axpy 2 x y` and `inner x z`, on exclusive device operands, counted. -/
def workload : IO (Float32^[n] × Float32 × OpenCL.Counters) := do
  let y : Vec n ← inside Tensor.ofHost (hostVec 77)
  let cell ← IO.mkRef (some y)
  let ((z, d), c) ← OpenCL.withCounters do
    let a ← inside (fun (c : Float32) => (Tensor.replicate (I := Fin n) (OpenCLType.toDevice c : CL Float32))) 1.5
    -- the hand-written structure, named: the profile of its named kernels is what is checked (the instance of the
    -- library is NumLean's kernel language since `Kernel/RingInstance.lean`, whose kernels are all `kmain`)
    let r? ← cell.modifyGet fun o => (o.map fun y =>
      letI : TensorRingOps (CLBuffer Float32) CLFloat32 := HandWritten.tensorRingOps
      (Axpy.axpy (2 : CL Float32) a y, inner (CL Float32) a a), none)
    let some (z, d) := r? | throw (IO.userError "lost")
    pure (z, d)
  let zH : Float32^[n] ← inside Tensor.toHost z
  let dH : Float32 ← inside OpenCLType.toHost d
  return (zH, dH, c)

/-- The expected results on the host. -/
def expected : Float32^[n] × Float32 :=
  let x : Float32^[n] := Tensor.replicate (I := Fin n) (1.5 : Float32)
  (Axpy.axpy (2 : Float32) x (hostVec 77), inner Float32 x x)

/-- The profiling child (`tests --profile`). -/
def profileChild : IO UInt32 := do
  try
    OpenCL.enableProfiling
    OpenCL.enableProfiling
    check (← OpenCL.profilingEnabled) "profilingEnabled is false after enableProfiling"
    check ((← OpenCL.takeKernelTimes).isEmpty) "takeKernelTimes before any launch is not empty"
    check (((← OpenCL.deviceInfo).splitOn "queue profiling: on").length > 1) "deviceInfo does not say profiling is on"
    let (zH, dH, c) ← workload
    check (c.kernelLaunches == 4) s!"workload: {c.kernelLaunches} launches, expected 4 (fill, ring_axpy, 2 for inner)"
    let (times, d) ← OpenCL.withCounters OpenCL.takeKernelTimes
    check (d == { hostSyncs := 1 }) s!"takeKernelTimes counters {repr d}, expected one host sync"
    let names := times.map (·.name)
    for want in ["fill", "ring_axpy", "reduce_dot_stage1", "reduce_stage2"] do
      check (names.contains want) s!"kernel {want} missing from {names}"
    check (times.size == 4) s!"unexpected kernels {names}"
    check (times.foldl (fun s t => s + t.launches) 0 == c.kernelLaunches)
      s!"launches {times.map (·.launches)} do not add up to the counter {c.kernelLaunches}"
    for t in times do
      check (t.launches == 1) s!"{t.name}: {t.launches} launches, expected 1"
      check (t.nanos > 0) s!"{t.name}: time is zero"
    let (again, d2) ← OpenCL.withCounters OpenCL.takeKernelTimes
    check (again.isEmpty && d2 == {}) s!"second take: {again.size} entries, counters {repr d2}"
    -- the results are those of the run without profiling
    let (zE, dE) := expected
    check (zH.data.toArray.map Float32.toBits == zE.data.toArray.map Float32.toBits) "Axpy.axpy result differs from the host"
    let W := (zE.data.toArray.size).toFloat * 2.25
    check ((dH.toFloat - dE.toFloat).abs ≤ OpenCLTests.RingReduce.seqBound n W) s!"inner {dH} vs host {dE}"
    for t in times do
      IO.println s!"profiling: {t.name}: {t.launches} launch(es), {t.nanos} ns"
    IO.println "profiling child: ok"
    return 0
  catch e =>
    IO.eprintln s!"{e}"
    return 1

/-- Runs this executable as `--profile`. -/
def runChild : IO IO.Process.Output := do
  IO.Process.output { cmd := (← IO.appPath).toString, args := #["--profile"] }

def run : IO Unit := do
  OpenCL.init
  check (!(← OpenCL.profilingEnabled)) "profilingEnabled is true without enableProfiling"
  match (← OpenCL.enableProfiling.toBaseIO) with
  | .ok _ => throw (IO.userError "OpenCLTests.Profiling: enableProfiling after init succeeded")
  | .error e =>
    check (((toString e).splitOn "before OpenCL is initialised").length > 1) s!"unexpected error: {e}"
  check (!(← OpenCL.profilingEnabled)) "profilingEnabled is true after a failed enableProfiling"
  check (((← OpenCL.deviceInfo).splitOn "queue profiling: off").length > 1) "deviceInfo does not say profiling is off"
  -- profiling off: launches record nothing, take costs nothing
  let (_, c) ← OpenCL.withCounters (inside (fun (c : Float32) => (Tensor.replicate (I := Fin n) (OpenCLType.toDevice c : CL Float32)).data.size) 1.5)
  check (c.kernelLaunches == 1 && c.hostSyncs == 0) s!"launch counters with profiling off: {repr c}"
  let (times, d) ← OpenCL.withCounters OpenCL.takeKernelTimes
  check (times.isEmpty && d == {}) s!"takeKernelTimes with profiling off: {times.size} entries, {repr d}"
  -- the child process
  let out ← runChild
  check (out.exitCode == 0) s!"the profiling child failed: {out.stderr}"
  check ((out.stdout.splitOn "profiling child: ok").length > 1) s!"the profiling child did not finish: {out.stdout}"
  IO.print out.stdout
  IO.println "OpenCLTests.Profiling: ok"

end OpenCLTests.Profiling
