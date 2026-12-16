/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL

/-!
# Benchmark: axpy, dot, gemv, gemm, maxEntry, logSumExp and softmax on `(CL Float32)^[n]` against `Float32^[n]`

`lake exe openclBenchmark [--quick | --stream | --family | --host-sizes | --sol]` (`--quick` runs the smallest size of each row with few repetitions, as a
smoke run; `--stream` only the streaming row; `--host-sizes` axpy, dot (f32, f64), maxEntry, logSumExp and softmax at
`n = 16, 1000, 10^6`: the host side through NumLean's host kernels, the device side the launch overhead; the
last three at `10^6` on the host only). Both sides use NumLean's normal API on the same expression:

| row | expression | sizes |
|---|---|---|
| axpy | `Axpy.axpy a x y`, threaded on `y` (in place) | `n = 4096, 10^6, 10^7` |
| dot | `inner (CL Float32) x y`, resp. `inner Float32 x y` | `n = 4096, 10^6, 10^7` |
| gemv | `Tensor.matVecMul A x`, threaded on `x` | `A` square `m × m` with `m = 64, 1000, 3162`, i.e. `n = m² ≈ 4096, 10^6, 10^7` matrix elements |
| gemv `m`x`n` | `Tensor.matVecMul A x` for a wide `A` (rows split over work-groups) | `1 × 10^7`, `8 × 10^6`, `64 × 10^6` |
| gemm `m`x`k`x`m` | `Tensor.matMul A B` with a small output and a long `k` (split-K) | `16 × 200000 × 16` |
| stream ofHost+gemm | per repetition `Tensor.ofHost` of a fresh `m × m` matrix and `matMul A X`; also the uploads alone and the GEMMs alone (`--stream` runs only this) | `m = 2048` |
| gemm | `Tensor.matMul A Z`, threaded on `Z` | `m = 256, 1024, 2048` (`2m³` flops) |
| maxEntry | `Tensor.maxEntry x` on the device tensor (`mapMax`, one work item) and on the host (with `tensorSum` bandwidth at the same size) | `n = 4096, 10^5` |
| logSumExp | `Tensor.logSumExp x` (device: `mapMax`, `mapSum`) | `n = 4096, 10^5` |
| softmax | `Tensor.softmax x` (device: `mapMax`, `mapSum`, a map), threaded on the output | `n = 4096, 10^5` |
| axpy/dot/gemv/gemm f64 | the first four rows on `(CL Float64)^[…]` against `Float64^[…]` (devices with fp64) | as above; gemm `m = 256, 1024` |

The matrices are Householder reflections `I − 2vvᵀ`, `v_i = ±1/√m`, so the threaded vector or matrix keeps its norm
and stays finite. The scalar `a` and the scale of the data are derived from a run-time value (`runtimeOne`, as in
NumLean's `Benchmarks/TensorOpsBenchmark.lean`), so that no constant is a closed term the compiler can fold.

**Method.**
* *Timer*: `IO.monoNanosNow` (monotonic wall clock). Inputs are built on the host (`Tensor.ofFn` on `Float32^[…]`)
  and uploaded once with `Tensor.ofHost`, outside the timed regions. All times are µs per repetition.
* *CPU*: one untimed repetition, then `trials` trials of `reps` repetitions of the step on its own output (so updates are
  in place); median and minimum over the trials. The checksum is the sum of the final result in `Float`.
* *GPU wall*: one untimed repetition and readback (builds the kernels), then `trials` trials; each trial enqueues `reps`
  repetitions (the output of one is the input of the next; nothing is read back in between) and ends with the readback of
  the result (`Tensor.toHost`, resp. `OpenCLType.toHost` of the pending scalar): one blocking sync, which is part of the
  timed region. Time per repetition = (loop + readback) / `reps`; median and minimum over the trials. Each trial
  asserts through `OpenCL.withCounters` that it had exactly one host sync (the readback) and that no bytes went up.
* *GPU device*: `OpenCL.enableProfiling` is called first, so the queue profiles every kernel. Before each trial the
  event list is cleared and after it `OpenCL.takeKernelTimes` gives, per kernel name, the launches and the sum of the
  kernels' `END − START` times; the per-repetition device time is that sum divided by `reps`, and the table shows the
  breakdown of the trial with the median wall time (e.g. the zero fill `fill` against `gemm_tiled`). Their launches
  must add up to the `kernelLaunches` counter of the trial (checked). Device time is the sum of kernel execution
  times only: copies, uploads and the readback are not in it, nor is the time between kernels, so wall time minus
  device time is launch overhead, idle time and the readback. Profiling adds an event per launch, so the wall times are
  those of a profiling queue.
* *Checksums*: the sum of the final result (for dot the value of the last repetition) on each side; they must agree to
  1% (the device sums in a tree, NumLean's host dot is a sequential `Float32` fold whose error at `n = 10^7` is about
  1%, so the dot checksums differ there).
* *GFLOP/s* for gemm is `2m³ / t` from the CPU wall time, the GPU wall time and the GPU device time.

Repetitions and trials are fixed per size (CPU and GPU separately) to give trials of 50 ms or more where possible;
the CPU GEMM is one repetition (about 8 s at 1024 and a minute at 2048, so 3 resp. 1 trials).
-/

open NumLean Tensor

namespace OpenCLBenchmark

abbrev Vec (n : Nat) := (CL Float32)^[n]
abbrev Mat (m n : Nat) := (CL Float32)^[m, n]

/-- `f a`, evaluated when the action runs, with `a` passing through an `IO.Ref` (so that nothing is a closed
term and the compiler cannot move `f a` out of a timed region). -/
@[noinline] def inside {α β : Type} (f : α → β) (a : α) : IO β := do
  let r ← IO.mkRef a
  return f (← r.get)

/-! ### Data -/

/-- A float equal to `1` that the compiler cannot see. -/
def runtimeOne : IO Float := do
  let t ← IO.monoNanosNow
  return t.toUInt64.toFloat * 0.0 + 1.0

def value (i : Nat) (s : Float) : Float :=
  (((i * 17 + 13) % 1024).toUInt64.toFloat / 512.0 - 1.0) * s

def mkVec (n : Nat) (s : Float) : Float32^[n] :=
  Tensor.ofFn fun i : Fin n => (value i.val s).toFloat32

/-- `I − 2 v vᵀ` with `v_i = ±1/√m`: orthogonal, so it keeps the norm of what it multiplies. -/
def householder (m : Nat) : Float32^[m, m] :=
  let c := 2.0 / m.toUInt64.toFloat
  Tensor.ofFn fun (ij : Fin m × Fin m) =>
    let sgn : Float := if (ij.1.val + ij.2.val) % 2 == 0 then 1.0 else -1.0
    ((if ij.1 == ij.2 then 1.0 else 0.0) - c * sgn).toFloat32

def mkMat (m : Nat) (s : Float) : Float32^[m, m] :=
  Tensor.ofFn fun (ij : Fin m × Fin m) => (value (ij.1.val * m + ij.2.val) s).toFloat32

def sumVec {n : Nat} (x : Float32^[n]) : Float := Id.run do
  let mut s := 0.0
  for h : i in [0:n] do
    s := s + (x[(⟨i, h.upper⟩ : Fin n)]).toFloat
  return s

def sumMat {m : Nat} (x : Float32^[m, m]) : Float := Id.run do
  let mut s := 0.0
  for hi : i in [0:m] do
    for hj : j in [0:m] do
      s := s + (x[((⟨i, hi.upper⟩ : Fin m), (⟨j, hj.upper⟩ : Fin m))]).toFloat
  return s

/-! ### Harness -/

/-- Set when a check of the harness fails; the exit code. -/
initialize failed : IO.Ref Bool ← IO.mkRef false

def fail (msg : String) : IO Unit := do
  IO.eprintln s!"FAILED: {msg}"
  failed.set true

def microsPerRep (t0 t1 : Nat) (reps : Nat) : Float :=
  (t1 - t0).toUInt64.toFloat / 1000.0 / reps.toUInt64.toFloat

def sorted (xs : Array Float) : Array Float := xs.qsort (· < ·)
def median (xs : Array Float) : Float := (sorted xs)[xs.size / 2]!
def minimum (xs : Array Float) : Float := (sorted xs)[0]!

/-- Median and minimum over `trials` trials of `reps` repetitions of `step` on its own output (µs per repetition),
after one untimed repetition; also the final state. -/
@[inline] def timeHost {α : Type} (trials reps : Nat) (init : α) (step : α → α) : IO (Array Float × α) := do
  let mut s := step init
  let mut times : Array Float := #[]
  for _ in [0:trials] do
    let t0 ← IO.monoNanosNow
    for _ in [0:reps] do
      s := step s
    let t1 ← IO.monoNanosNow
    times := times.push (microsPerRep t0 t1 reps)
  return (times, s)

/-- One GPU trial: `reps` repetitions, then the readback (one sync), all in the timed region. -/
@[inline] def runTrial {α γ : Type} (reps : Nat) (step : α → α) (readback : α → IO γ) (s : α) :
    IO (α × Float × γ) := do
  let t0 ← IO.monoNanosNow
  let mut s := s
  for _ in [0:reps] do
    s := step s
  let r ← readback s
  let t1 ← IO.monoNanosNow
  return (s, microsPerRep t0 t1 reps, r)

structure Trial where
  wall : Float
  /-- device µs per repetition, per kernel name -/
  kernels : Array (String × Float)
  launches : Nat
  deriving Inhabited

def Trial.device (t : Trial) : Float := t.kernels.foldl (fun s k => s + k.2) 0

/-- GPU trials of `reps` repetitions each with a final readback; also the last readback value. -/
@[inline] def timeGpu {α γ : Type} (label : String) (trials reps : Nat) (init : α) (step : α → α)
    (readback : α → IO γ) : IO (Array Trial × γ) := do
  let mut s := step init
  let mut last ← readback s
  let mut out : Array Trial := #[]
  for _ in [0:trials] do
    discard OpenCL.takeKernelTimes
    let ((s', wall, r), c) ← OpenCL.withCounters (runTrial reps step readback s)
    s := s'
    last := r
    let ks ← OpenCL.takeKernelTimes
    if c.hostSyncs != 1 then fail s!"{label}: a trial had {c.hostSyncs} host syncs, expected the one readback"
    if c.bytesUp != 0 then fail s!"{label}: a trial uploaded {c.bytesUp} bytes"
    if ks.foldl (fun a k => a + k.launches) 0 != c.kernelLaunches then
      fail s!"{label}: the profiled launches do not add up to the counter ({c.kernelLaunches})"
    if c.kernelLaunches % reps != 0 then fail s!"{label}: {c.kernelLaunches} launches for {reps} repetitions"
    out := out.push
      { wall, launches := c.kernelLaunches / reps
        kernels := ks.map fun k => (k.name, k.nanos.toUInt64.toFloat / 1000.0 / reps.toUInt64.toFloat) }
  return (out, last)

def fmt (x : Float) (d : Nat := 1) : String :=
  let p := (10 : Float) ^ d.toFloat
  let s := toString (x + 0.5 / p)
  match s.splitOn "." with
  | [a, b] => if d == 0 then a else a ++ "." ++ b.take d
  | _ => s

def pad (w : Nat) (s : String) : String := s.pushn ' ' (w - s.length)

def header : IO Unit :=
  IO.println s!"{pad 22 "name"}{pad 12 "n"}{pad 8 "reps"}{pad 14 "CPU med us"}{pad 14 "CPU min us"}{pad 14 "GPU wall med"}{pad 14 "GPU wall min"}{pad 14 "GPU dev med"}{pad 10 "speedup"}checksums (cpu, gpu)"

/-- One row: the CPU times, the GPU trials, and for gemm the GFLOP/s. -/
def report (name : String) (n gpuReps : Nat) (cpu : Array Float) (gpu : Array Trial) (flops : Float)
    (cpuSum gpuSum : Float) : IO Unit := do
  let walls := gpu.map (·.wall)
  let byWall := gpu.qsort (fun a b => a.wall < b.wall)
  let med : Trial := byWall[gpu.size / 2]!
  IO.println s!"{pad 22 name}{pad 12 (toString n)}{pad 8 (toString gpuReps)}{pad 14 (fmt (median cpu))}{pad 14 (fmt (minimum cpu))}{pad 14 (fmt (median walls))}{pad 14 (fmt (minimum walls))}{pad 14 (fmt med.device)}{pad 10 (fmt (median cpu / median walls) 2 ++ "x")}{cpuSum}, {gpuSum}"
  let parts := med.kernels.map fun k => s!"{k.1} {fmt k.2}"
  IO.println s!"    device breakdown (median trial, us/rep): {", ".intercalate parts.toList}; launches/rep {med.launches}"
  if flops > 0 then
    -- flops / (us * 1000) = GFLOP/s
    IO.println s!"    GFLOP/s: CPU {fmt (flops / (median cpu * 1000.0))}, GPU wall {fmt (flops / (median walls * 1000.0))}, GPU device {fmt (flops / (med.device * 1000.0))}"

/-- A row with the host side only: one device launch at this size would hold the device too long. -/
def reportHost (name : String) (n : Nat) (cpu : Array Float) (cpuSum : Float) : IO Unit :=
  IO.println s!"{pad 22 name}{pad 12 (toString n)}{pad 8 "-"}{pad 14 (fmt (median cpu))}{pad 14 (fmt (minimum cpu))}{pad 14 "-"}{pad 14 "-"}{pad 14 "-"}{pad 10 "-"}{cpuSum}"

/-- Plain agreement check of the checksums (the two sides compute the same expression; the sums differ by rounding). -/
def checkSums (name : String) (cpuSum gpuSum : Float) (tol : Float := 1e-2) : IO Unit := do
  let d := (cpuSum - gpuSum).abs
  if !(d ≤ tol * (cpuSum.abs + gpuSum.abs) + 1e-3) then
    fail s!"{name}: checksums differ: CPU {cpuSum}, GPU {gpuSum}"

/-! ### The rows -/

structure Plan where
  cpuReps : Nat
  cpuTrials : Nat
  gpuReps : Nat
  gpuTrials : Nat

def benchAxpy (n : Nat) (p : Plan) (one : Float) : IO Unit := do
  let a : Float32 := (1e-9 * one).toFloat32
  let xH := mkVec n one
  let yH := mkVec n (2.0 * one)
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps yH (fun z => Axpy.axpy a xH z)
  let x : Vec n ← pure (Tensor.ofHost xH)
  let y : Vec n ← pure (Tensor.ofHost yH)
  let aD : CL Float32 := OpenCLType.toDevice a
  let (gpu, gres) ← timeGpu "axpy" p.gpuTrials p.gpuReps y (fun z => Axpy.axpy aD x z)
    (fun z => inside (fun (t : Vec n) => (Tensor.toHost (X := Float32) t : Float32^[n])) z)
  checkSums "axpy" (sumVec cres) (sumVec gres)
  report "axpy" n p.gpuReps cpu gpu 0 (sumVec cres) (sumVec gres)

def benchDot (n : Nat) (p : Plan) (one : Float) : IO Unit := do
  let xH := mkVec n one
  let yH := mkVec n (2.0 * one)
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps (0.0 : Float)
    (fun t => t * 0.0 + (inner Float32 xH yH).toFloat + one)
  let x : Vec n ← pure (Tensor.ofHost xH)
  let y : Vec n ← pure (Tensor.ofHost yH)
  let s0 : CL Float32 := OpenCLType.toDevice (0 : Float32)
  let (gpu, gres) ← timeGpu "dot" p.gpuTrials p.gpuReps s0 (fun _ => inner (CL Float32) x y)
    (fun s => inside (fun (s : CL Float32) => (OpenCLType.toHost s : Float32)) s)
  checkSums "dot" (cres - one) gres.toFloat
  report "dot" n p.gpuReps cpu gpu 0 (cres - one) gres.toFloat

def benchGemv (m : Nat) (p : Plan) (one : Float) : IO Unit := do
  let AH := householder m
  let xH := mkVec m one
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps xH (fun z => Tensor.matVecMul AH z)
  let A : Mat m m ← pure (Tensor.ofHost AH)
  let x : Vec m ← pure (Tensor.ofHost xH)
  let (gpu, gres) ← timeGpu "gemv" p.gpuTrials p.gpuReps x (fun z => Tensor.matVecMul A z)
    (fun z => inside (fun (t : Vec m) => (Tensor.toHost (X := Float32) t : Float32^[m])) z)
  checkSums "gemv" (sumVec cres) (sumVec gres)
  report "gemv" (m * m) p.gpuReps cpu gpu 0 (sumVec cres) (sumVec gres)

/-- `Tensor.matVecMul A x` for a wide `A` (`m` rows of `n` columns, few rows): the GEMV that splits rows over
work-groups. Not threaded (`A x` has another shape than `x`); every repetition recomputes it. -/
def benchGemvWide (m n : Nat) (p : Plan) (one : Float) : IO Unit := do
  let AH : Float32^[m, n] := Tensor.ofFn fun (ij : Fin m × Fin n) => (value (ij.1.val * n + ij.2.val) one).toFloat32
  let xH := mkVec n one
  let y0H := mkVec m 0.0
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps y0H (fun _ => Tensor.matVecMul AH xH)
  let A : Mat m n ← pure (Tensor.ofHost AH)
  let x : Vec n ← pure (Tensor.ofHost xH)
  let y0 : Vec m ← pure (Tensor.ofHost y0H)
  let (gpu, gres) ← timeGpu "gemv wide" p.gpuTrials p.gpuReps y0 (fun _ => Tensor.matVecMul A x)
    (fun z => inside (fun (t : Vec m) => (Tensor.toHost (X := Float32) t : Float32^[m])) z)
  checkSums "gemv wide" (sumVec cres) (sumVec gres)
  report s!"gemv {m}x{n}" (m * n) p.gpuReps cpu gpu 0 (sumVec cres) (sumVec gres)

/-- `Tensor.matMul A B` for a small output with a long inner dimension (`A : m × k`, `B : k × m`): split-K. Not
threaded; every repetition recomputes it. -/
def benchGemmSmallOut (m k : Nat) (p : Plan) (one : Float) : IO Unit := do
  let AH : Float32^[m, k] := Tensor.ofFn fun (ij : Fin m × Fin k) => (value (ij.1.val * k + ij.2.val) one).toFloat32
  let BH : Float32^[k, m] := Tensor.ofFn fun (ij : Fin k × Fin m) => (value (ij.1.val * m + ij.2.val + 7) one).toFloat32
  let C0H := mkMat m 0.0
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps C0H (fun _ => Tensor.matMul AH BH)
  let A : Mat m k ← pure (Tensor.ofHost AH)
  let B : Mat k m ← pure (Tensor.ofHost BH)
  let C0 : Mat m m ← pure (Tensor.ofHost C0H)
  let (gpu, gres) ← timeGpu "gemm small output" p.gpuTrials p.gpuReps C0 (fun _ => Tensor.matMul A B)
    (fun z => inside (fun (t : Mat m m) => (Tensor.toHost (X := Float32) t : Float32^[m, m])) z)
  checkSums "gemm small output" (sumMat cres) (sumMat gres)
  let mf := m.toUInt64.toFloat
  report s!"gemm {m}x{k}x{m}" m p.gpuReps cpu gpu (2.0 * mf * mf * k.toUInt64.toFloat) (sumMat cres) (sumMat gres)

/-- Streaming: `reps` times upload a fresh `m × m` host matrix (`Tensor.ofHost`, through `inside`, so that it is not
hoisted) and multiply it, `Z := matMul A Xₖ`, then one readback. With the transfer queue (`NUMLEAN_OPENCL_XFER`, on by
default) the upload of `Xₖ₊₁` overlaps with the GEMM of `Xₖ`. Prints the wall time per repetition. -/
def benchStream (m reps : Nat) (one : Float) : IO Unit := do
  let AH := householder m
  let XH := mkMat m one
  let A : Mat m m ← pure (Tensor.ofHost AH)
  let run : IO Float := do
    let mut Z : Mat m m ← inside Tensor.ofHost XH
    discard <| inside (fun (t : Mat m m) => (Tensor.toHost (X := Float32) t : Float32^[m, m])) Z
    let t0 ← IO.monoNanosNow
    for _ in [0:reps] do
      let X : Mat m m ← inside Tensor.ofHost XH
      Z := Tensor.matMul A X
    discard <| inside (fun (t : Mat m m) => (Tensor.toHost (X := Float32) t : Float32^[m, m])) Z
    let t1 ← IO.monoNanosNow
    return microsPerRep t0 t1 reps
  -- the uploads alone (no GEMM), for comparison
  let up : IO Float := do
    let t0 ← IO.monoNanosNow
    let mut last : Mat m m ← inside Tensor.ofHost XH
    for _ in [0:reps] do
      last ← inside Tensor.ofHost XH
    discard <| inside (fun (t : Mat m m) => (Tensor.toHost (X := Float32) t : Float32^[m, m])) last
    let t1 ← IO.monoNanosNow
    return microsPerRep t0 t1 reps
  let mut us : Array Float := #[]
  for _ in [0:3] do us := us.push (← up)
  IO.println s!"stream: upload alone {fmt (median us)} us per repetition"
  -- the GEMMs alone (one uploaded matrix reused)
  let gem : IO Float := do
    let X : Mat m m ← inside Tensor.ofHost XH
    let mut Z : Mat m m := X
    discard <| inside (fun (t : Mat m m) => (Tensor.toHost (X := Float32) t : Float32^[m, m])) X
    let t0 ← IO.monoNanosNow
    for _ in [0:reps] do
      Z := Tensor.matMul A X
    discard <| inside (fun (t : Mat m m) => (Tensor.toHost (X := Float32) t : Float32^[m, m])) Z
    let t1 ← IO.monoNanosNow
    return microsPerRep t0 t1 reps
  let mut gs : Array Float := #[]
  for _ in [0:3] do gs := gs.push (← gem)
  IO.println s!"stream: GEMM alone {fmt (median gs)} us per repetition"
  let mut ts : Array Float := #[]
  for _ in [0:5] do ts := ts.push (← run)
  let xfer : Bool := ((← OpenCL.deviceInfo).splitOn "transfer queue: on").length > 1
  let name := s!"stream ofHost+gemm {m}"
  IO.println s!"{pad 22 name}{pad 12 (toString (m * m))}{pad 8 (toString reps)}wall per repetition: median {fmt (median ts)} us, min {fmt (minimum ts)} us (transfer queue: {xfer})"

def benchGemm (m : Nat) (p : Plan) (one : Float) : IO Unit := do
  let AH := householder m
  let ZH := mkMat m one
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps ZH (fun z => Tensor.matMul AH z)
  let A : Mat m m ← pure (Tensor.ofHost AH)
  let Z : Mat m m ← pure (Tensor.ofHost ZH)
  let (gpu, gres) ← timeGpu "gemm" p.gpuTrials p.gpuReps Z (fun z => Tensor.matMul A z)
    (fun z => inside (fun (t : Mat m m) => (Tensor.toHost (X := Float32) t : Float32^[m, m])) z)
  checkSums "gemm" (sumMat cres) (sumMat gres)
  let mf := m.toUInt64.toFloat
  report "gemm" m p.gpuReps cpu gpu (2.0 * mf * mf * mf) (sumMat cres) (sumMat gres)

/-! ### Double precision

The same axpy, dot, gemv and gemm rows on `(CL Float64)^[…]` against NumLean's `Float64^[…]` (rows `axpy f64`, …),
when the device has double precision. Consumer GPUs run `double` arithmetic at a small fraction of the `float`
rate, so the bandwidth-bound rows are about twice the time of their `Float32` rows and gemm is bounded by the
device's fp64 throughput. -/

abbrev Vec64 (n : Nat) := (CL Float64)^[n]
abbrev Mat64 (m n : Nat) := (CL Float64)^[m, n]

def mkVec64 (n : Nat) (s : Float) : Float64^[n] := Tensor.ofFn fun i : Fin n => value i.val s

def householder64 (m : Nat) : Float64^[m, m] :=
  let c := 2.0 / m.toUInt64.toFloat
  Tensor.ofFn fun (ij : Fin m × Fin m) =>
    let sgn : Float := if (ij.1.val + ij.2.val) % 2 == 0 then 1.0 else -1.0
    (if ij.1 == ij.2 then 1.0 else 0.0) - c * sgn

def mkMat64 (m : Nat) (s : Float) : Float64^[m, m] :=
  Tensor.ofFn fun (ij : Fin m × Fin m) => value (ij.1.val * m + ij.2.val) s

def sumVec64 {n : Nat} (x : Float64^[n]) : Float := Id.run do
  let mut s := 0.0
  for h : i in [0:n] do
    s := s + x[(⟨i, h.upper⟩ : Fin n)]
  return s

def sumMat64 {m : Nat} (x : Float64^[m, m]) : Float := Id.run do
  let mut s := 0.0
  for hi : i in [0:m] do
    for hj : j in [0:m] do
      s := s + x[((⟨i, hi.upper⟩ : Fin m), (⟨j, hj.upper⟩ : Fin m))]
  return s

def benchAxpy64 (n : Nat) (p : Plan) (one : Float) : IO Unit := do
  let a : Float64 := 1e-9 * one
  let xH := mkVec64 n one
  let yH := mkVec64 n (2.0 * one)
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps yH (fun z => Axpy.axpy a xH z)
  let x : Vec64 n ← pure (Tensor.ofHost xH)
  let y : Vec64 n ← pure (Tensor.ofHost yH)
  let aD : CL Float64 := OpenCLType.toDevice a
  let (gpu, gres) ← timeGpu "axpy f64" p.gpuTrials p.gpuReps y (fun z => Axpy.axpy aD x z)
    (fun z => inside (fun (t : Vec64 n) => (Tensor.toHost (X := Float64) t : Float64^[n])) z)
  -- the two sides thread a different number of repetitions, and `a = 1e-9` is visible in `Float64` (unlike in
  -- `Float32`), so the checksums differ by about (reps difference)·a·Σx: the default relative tolerance
  checkSums "axpy f64" (sumVec64 cres) (sumVec64 gres)
  report "axpy f64" n p.gpuReps cpu gpu 0 (sumVec64 cres) (sumVec64 gres)

def benchDot64 (n : Nat) (p : Plan) (one : Float) : IO Unit := do
  let xH := mkVec64 n one
  let yH := mkVec64 n (2.0 * one)
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps (0.0 : Float) (fun t => t * 0.0 + inner Float64 xH yH + one)
  let x : Vec64 n ← pure (Tensor.ofHost xH)
  let y : Vec64 n ← pure (Tensor.ofHost yH)
  let s0 : CL Float64 := OpenCLType.toDevice (0 : Float64)
  let (gpu, gres) ← timeGpu "dot f64" p.gpuTrials p.gpuReps s0 (fun _ => inner (CL Float64) x y)
    (fun s => inside (fun (s : CL Float64) => (OpenCLType.toHost s : Float64)) s)
  checkSums "dot f64" (cres - one) gres 1e-9
  report "dot f64" n p.gpuReps cpu gpu 0 (cres - one) gres

def benchGemv64 (m : Nat) (p : Plan) (one : Float) : IO Unit := do
  let AH := householder64 m
  let xH := mkVec64 m one
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps xH (fun z => Tensor.matVecMul AH z)
  let A : Mat64 m m ← pure (Tensor.ofHost AH)
  let x : Vec64 m ← pure (Tensor.ofHost xH)
  let (gpu, gres) ← timeGpu "gemv f64" p.gpuTrials p.gpuReps x (fun z => Tensor.matVecMul A z)
    (fun z => inside (fun (t : Vec64 m) => (Tensor.toHost (X := Float64) t : Float64^[m])) z)
  checkSums "gemv f64" (sumVec64 cres) (sumVec64 gres) 1e-9
  report "gemv f64" (m * m) p.gpuReps cpu gpu 0 (sumVec64 cres) (sumVec64 gres)

def benchGemm64 (m : Nat) (p : Plan) (one : Float) : IO Unit := do
  let AH := householder64 m
  let ZH := mkMat64 m one
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps ZH (fun z => Tensor.matMul AH z)
  let A : Mat64 m m ← pure (Tensor.ofHost AH)
  let Z : Mat64 m m ← pure (Tensor.ofHost ZH)
  let (gpu, gres) ← timeGpu "gemm f64" p.gpuTrials p.gpuReps Z (fun z => Tensor.matMul A z)
    (fun z => inside (fun (t : Mat64 m m) => (Tensor.toHost (X := Float64) t : Float64^[m, m])) z)
  checkSums "gemm f64" (sumMat64 cres) (sumMat64 gres) 1e-9
  let mf := m.toUInt64.toFloat
  report "gemm f64" m p.gpuReps cpu gpu (2.0 * mf * mf * mf) (sumMat64 cres) (sumMat64 gres)

/-- The bandwidth line of a reduction row: `4 n` bytes read, over the median device time. -/
def bandwidth (name : String) (n : Nat) (gpu : Array Trial) : IO Unit := do
  let byWall := gpu.qsort (fun a b => a.wall < b.wall)
  let med : Trial := byWall[gpu.size / 2]!
  -- bytes / (us * 1000) = GB/s
  IO.println s!"    {name} bandwidth (4n bytes read): GPU device {fmt (4.0 * n.toUInt64.toFloat / (med.device * 1000.0))} GB/s, GPU wall {fmt (4.0 * n.toUInt64.toFloat / (median (gpu.map (·.wall)) * 1000.0))} GB/s"

/-- `Tensor.maxEntry` on the device against the host (size `n + 1`), and `tensorSum` at the same size for the bandwidth. -/
def benchMax (n : Nat) (p : Plan) (one : Float) (device : Bool := true) : IO Unit := do
  let xH := mkVec (n + 1) one
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps (0.0 : Float)
    (fun t => t * 0.0 + (Tensor.maxEntry xH).toFloat + one)
  unless device do
    reportHost "maxEntry" (n + 1) cpu (cres - one)
    return
  let x : Vec (n + 1) ← pure (Tensor.ofHost xH)
  let s0 : CL Float32 := OpenCLType.toDevice (0 : Float32)
  -- NumLean's `Tensor.maxEntry` on the device tensor: `mapMax`, one work item
  let (gpu, gres) ← timeGpu "maxEntry" p.gpuTrials p.gpuReps s0 (fun _ => Tensor.maxEntry x)
    (fun s => inside (fun (s : CL Float32) => (OpenCLType.toHost s : Float32)) s)
  checkSums "maxEntry" (cres - one) gres.toFloat 0
  report "maxEntry" (n + 1) p.gpuReps cpu gpu 0 (cres - one) gres.toFloat
  bandwidth "maxEntry" (n + 1) gpu
  let (gpuS, _) ← timeGpu "tensorSum" p.gpuTrials p.gpuReps s0
    (fun _ => CLScalar.tensorSum x (Layout.id h(n + 1)))
    (fun s => inside (fun (s : CL Float32) => (OpenCLType.toHost s : Float32)) s)
  bandwidth "tensorSum" (n + 1) gpuS

def benchLogSumExp (n : Nat) (p : Plan) (one : Float) (device : Bool := true) : IO Unit := do
  let xH := mkVec (n + 1) one
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps (0.0 : Float)
    (fun t => t * 0.0 + (Tensor.logSumExp xH).toFloat + one)
  unless device do
    reportHost "logSumExp" (n + 1) cpu (cres - one)
    return
  let x : Vec (n + 1) ← pure (Tensor.ofHost xH)
  let s0 : CL Float32 := OpenCLType.toDevice (0 : Float32)
  -- NumLean's `Tensor.logSumExp` on the device tensor: `mapMax`, `mapSum` of `exp (v - m)`, `log`, `+`
  let (gpu, gres) ← timeGpu "logSumExp" p.gpuTrials p.gpuReps s0 (fun _ => Tensor.logSumExp x)
    (fun s => inside (fun (s : CL Float32) => (OpenCLType.toHost s : Float32)) s)
  -- the same fold on both sides, the `exp` of the device or of the host
  checkSums "logSumExp" (cres - one) gres.toFloat 1e-3
  report "logSumExp" (n + 1) p.gpuReps cpu gpu 0 (cres - one) gres.toFloat

/-- `softmax` threaded on its own output (the entries converge to the uniform distribution; the sum stays 1). -/
def benchSoftmax (n : Nat) (p : Plan) (one : Float) (device : Bool := true) : IO Unit := do
  let xH := mkVec (n + 1) one
  let (cpu, cres) ← timeHost p.cpuTrials p.cpuReps xH (fun z => Tensor.softmax z)
  unless device do
    reportHost "softmax" (n + 1) cpu (sumVec cres)
    return
  let x : Vec (n + 1) ← pure (Tensor.ofHost xH)
  -- NumLean's `Tensor.softmax` on the device tensor: `mapMax`, `mapSum`, one map
  let (gpu, gres) ← timeGpu "softmax" p.gpuTrials p.gpuReps x (fun z => Tensor.softmax z)
    (fun z => inside (fun (t : Vec (n + 1)) => (Tensor.toHost (X := Float32) t : Float32^[n + 1])) z)
  checkSums "softmax" (sumVec cres) (sumVec gres) 5e-2
  report "softmax" (n + 1) p.gpuReps cpu gpu 0 (sumVec cres) (sumVec gres)

/-! ### Speed of light (`--sol`)

Every core operation at a size far beyond the 48 MB L2 of the test GPU (`10^8` elements, 400 MB per vector), so that it
is bound by device memory: the median device time per call (profiling events), the bytes the operation must move at
least (each input read once, each output written once), the achieved bandwidth, and its fraction of `ceiling`, the
bandwidth of a plain device-to-device copy of 400 MB (`clEnqueueCopyBuffer`, measured by
`Benchmarks/bandwidth_probe.c`; 775 GB/s on the RTX 5070 Ti against 896 GB/s on paper). GEMM is compute bound: GFLOP/s
against the FP32 peak of the mode that ran: `computeUnits · 128 · 2 · clock` with fused multiply-add
(`NUMLEAN_OPENCL_FMA=1`), half of it without (the default: `FP_CONTRACT OFF`, a separate multiply and add per term, two
instructions for two flops). NVIDIA: 128 FP32 lanes per SM; the clock is the sustained one under load (2860 MHz on the
RTX 5070 Ti, `nvidia-smi`; a register-only kernel reaches 24.7 resp. 48.1 TFLOP/s). No host reference is computed
(the test suite checks the results); the rows only time. -/

/-- One `--sol` row: device µs per call (median of the trials) and the fraction of the bandwidth ceiling. -/
def solRow (name : String) (bytes : Float) (ceiling : Float) (gpu : Array Trial) : IO Unit := do
  let dev := median (gpu.map (·.device))
  let gbs := bytes / (dev * 1000.0)
  IO.println s!"{name.pushn ' ' (34 - name.length)} {fmt dev 1} us   {fmt (bytes / 1e6) 0} MB   {fmt gbs 0} GB/s   {fmt (100.0 * gbs / ceiling) 0}% of the {fmt ceiling 0} GB/s copy"

/-- GEMM of `(m + 1) × (m + 1)` matrices (the size `m + 1` so that `0 : Fin (m + 1)` indexes the readback). -/
def solGemm (m : Nat) (peak : Float) (one : Float) : IO Unit := do
  let A : Mat (m + 1) (m + 1) ← pure (Tensor.ofHost (mkMat (m + 1) one))
  let B : Mat (m + 1) (m + 1) ← pure (Tensor.ofHost (mkMat (m + 1) (0.5 * one)))
  let C0 : Mat (m + 1) (m + 1) ← pure (Tensor.ofHost (mkMat (m + 1) 0.0))
  let (gpu, _) ← timeGpu s!"gemm {m + 1}" 5 2 C0 (fun _ => Tensor.matMul A B)
    (fun z => inside (fun (t : Mat (m + 1) (m + 1)) => (OpenCLType.toHost t[((0 : Fin (m + 1)), (0 : Fin (m + 1)))] : Float32)) z)
  let dev := median (gpu.map (·.device))
  let mf := (m + 1).toUInt64.toFloat
  let gf := 2.0 * mf * mf * mf / (dev * 1000.0)
  let name := s!"gemm {m + 1}³"
  IO.println s!"{name.pushn ' ' (34 - name.length)} {fmt dev 1} us   {fmt gf 0} GFLOP/s   {fmt (100.0 * gf / peak) 0}% of the {fmt peak 0} GFLOP/s FP32 peak of this mode"

def solMain (one : Float) (ceiling peak : Float) : IO Unit := do
  let n := 100000000
  let nf := n.toUInt64.toFloat
  let reps := 10
  let xH := mkVec n one
  let yH := mkVec n (0.5 * one)
  let x : Vec n ← pure (Tensor.ofHost xH)
  let y : Vec n ← pure (Tensor.ofHost yH)
  let a : CL Float32 := OpenCLType.toDevice (0.5 : Float32)
  let s0 : CL Float32 := OpenCLType.toDevice (0 : Float32)
  let rbScalar := fun (s : CL Float32) => inside (fun (s : CL Float32) => (OpenCLType.toHost s : Float32)) s
  let rbVec := fun (t : Vec n) => inside (fun (t : Vec n) => (OpenCLType.toHost t[(0 : Fin n)] : Float32)) t
  IO.println s!"speed of light: n = {n} Float32 (400 MB per vector), {reps} calls per trial, 7 trials"
  -- data movement: a strided copy through the slice kernel (`copySlice`), the backend's own copy
  let (g, _) ← timeGpu "copySlice" 7 reps y (fun z => (InjectiveView.set (z[0:n]&) x.asView).data) rbVec
  solRow "copy (InjectiveView.set, copySlice)" (8.0 * nf) ceiling g
  let (g, _) ← timeGpu "axpy" 7 reps y (fun z => Axpy.axpy a x z) rbVec
  solRow "axpy y := a x + y" (12.0 * nf) ceiling g
  let (g, _) ← timeGpu "scal" 7 reps y (fun z => a • z) rbVec
  solRow "scal y := a y" (8.0 * nf) ceiling g
  let (g, _) ← timeGpu "dot" 7 reps s0 (fun _ => inner (CL Float32) x y) rbScalar
  solRow "dot <x, y>" (8.0 * nf) ceiling g
  let (g, _) ← timeGpu "sum" 7 reps s0 (fun _ => CLScalar.tensorSum x (Layout.id h(n))) rbScalar
  solRow "tensorSum" (4.0 * nf) ceiling g
  -- no `maxEntry`, `mapSum`, `softmax`: one work item over 10^8 entries would hold the device for a minute
  let (g, _) ← timeGpu "map" 7 reps y (fun z => z.map fun v => v * 0.5 + 0.25) rbVec
  solRow "map v*0.5+0.25 (in place)" (8.0 * nf) ceiling g
  let (g, _) ← timeGpu "zipWith" 7 reps y (fun z => Tensor.zipWith (fun p q => p * 0.5 + q) z x) rbVec
  solRow "zipWith p*0.5+q (in place)" (12.0 * nf) ceiling g
  -- matrix-vector products: the matrix is read once
  let m := 10000
  let AH : Float32^[m, m] := Tensor.ofFn fun (ij : Fin m × Fin m) => (value (ij.1.val * m + ij.2.val) one).toFloat32
  let A : Mat m m ← pure (Tensor.ofHost AH)
  let xm : Vec m ← pure (Tensor.ofHost (mkVec m one))
  let ym : Vec m ← pure (Tensor.ofHost (mkVec m 0.0))
  let (g, _) ← timeGpu "gemv" 7 reps ym (fun _ => Tensor.matVecMul A xm)
    (fun t => inside (fun (t : Vec m) => (OpenCLType.toHost t[(0 : Fin m)] : Float32)) t)
  solRow "gemv 10⁴×10⁴ (A read once)" (4.0 * m.toUInt64.toFloat * m.toUInt64.toFloat) ceiling g
  let (g, _) ← timeGpu "vecMatMul" 7 reps ym (fun _ => Tensor.vecMatMul xm A)
    (fun t => inside (fun (t : Vec m) => (OpenCLType.toHost t[(0 : Fin m)] : Float32)) t)
  solRow "vecMatMul 10⁴×10⁴ (A read once)" (4.0 * m.toUInt64.toFloat * m.toUInt64.toFloat) ceiling g
  let A1 : Mat 1 n ← pure (Tensor.ofHost (Tensor.ofFn fun (ij : Fin 1 × Fin n) => (value ij.2.val one).toFloat32 : Float32^[1, n]))
  let y1 : Vec 1 ← pure (Tensor.ofHost (mkVec 1 0.0))
  let (g, _) ← timeGpu "gemv wide" 7 reps y1 (fun _ => Tensor.matVecMul A1 x)
    (fun t => inside (fun (t : Vec 1) => (OpenCLType.toHost t[(0 : Fin 1)] : Float32)) t)
  solRow "gemv 1×10⁸ (split rows)" (8.0 * nf) ceiling g
  -- GEMM: compute bound
  for mm in [2048, 4096, 8192] do solGemm (mm - 1) peak one
  -- sizes that are not multiples of the tiles (`gemm_rg` rather than `gemm_rc`)
  for mm in [2047, 4095] do solGemm (mm - 1) peak one

end OpenCLBenchmark

open OpenCLBenchmark in
def main (args : List String) : IO UInt32 := do
  let quick := args.contains "--quick"
  -- the queue profiles kernels: must come before anything initialises OpenCL
  OpenCL.enableProfiling
  IO.println (← OpenCL.deviceInfo)
  IO.println s!"mode: {if quick then "quick (smallest sizes)" else "full"}; times in us per repetition (median / min of the trials)"
  let one ← runtimeOne
  if args.contains "--stream" then
    -- only the streaming row (upload + GEMM per repetition), at full size
    benchStream 2048 20 one
    return 0
  header
  if args.contains "--sol" then
    -- the ceilings: the copy bandwidth measured by `Benchmarks/bandwidth_probe.c` (pass `--ceiling GBs`), and the FP32
    -- peak of the mode from the device (compute units · 128 lanes · 2 flops · sustained clock, halved without FMA)
    let info ← OpenCL.deviceInfo
    let ceiling : Float := match args.dropWhile (· != "--ceiling") with
      | _ :: v :: _ => (v.toNat?.getD 775).toUInt64.toFloat
      | _ => 775.0
    let cu := ((info.splitOn "compute units: ")[1]?.bind fun t => (t.takeWhile Char.isDigit).toNat?).getD 70
    let clockMHz : Float := match args.dropWhile (· != "--clock") with
      | _ :: v :: _ => (v.toNat?.getD 2860).toUInt64.toFloat
      | _ => 2860.0
    let fused := (← IO.getEnv "NUMLEAN_OPENCL_FMA") == some "1"
    let peak := cu.toUInt64.toFloat * 128.0 * 2.0 * clockMHz / 1000.0 / (if fused then 1.0 else 2.0)
    solMain one ceiling peak
    return 0
  if args.contains "--host-sizes" then
    -- the rows whose host side goes through `TensorRingOps` and `KernelOps` of NumLean's host scalars (axpy, dot,
    -- the kernel maps of maxEntry, logSumExp, softmax) at small, medium and large sizes, f32 and f64: the baseline of
    -- a change of the host kernels or of the classes (the device side of the same rows is the launch overhead)
    let fp64 := ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1
    for (n, p) in [(16, ⟨100000, 5, 2000, 5⟩), (1000, ⟨20000, 5, 2000, 5⟩), (1000000, ⟨20, 5, 200, 5⟩)] do
      benchAxpy n p one
      benchDot n p one
      if fp64 then
        benchAxpy64 n p one
        benchDot64 n p one
      -- the reductions of maps are one work item each on the device: at 10^6 entries the host side alone
      let device := n ≤ 100000
      benchMax (n - 1) p one device
      benchLogSumExp (n - 1) p one device
      benchSoftmax (n - 1) p one device
    return if ← failed.get then 1 else 0
  if args.contains "--family" then
    -- no larger size: `maxEntry` and the sum of `softmax` are one work item each, and a launch that holds the device
    -- for seconds can be reset by its driver (a watchdog)
    -- only the max / logSumExp / softmax rows (NumLean's functions on the maps)
    for (n, p) in [(4095, ⟨200, 7, 200, 5⟩), (99999, ⟨50, 7, 5, 3⟩)] do
      benchMax n p one
      benchLogSumExp n p one
      benchSoftmax n p one
    return 0
  let sel {α : Type} (full small : α) : α := if quick then small else full
  -- (cpu reps, cpu trials, gpu reps, gpu trials)
  for (n, p) in sel
      [(4096, ⟨20000, 7, 2000, 7⟩), (1000000, ⟨20, 7, 200, 7⟩), (10000000, ⟨3, 7, 20, 7⟩)]
      [(4096, ⟨200, 3, 20, 3⟩)] do
    benchAxpy n p one
  for (n, p) in sel
      [(4096, ⟨20000, 7, 2000, 7⟩), (1000000, ⟨20, 7, 200, 7⟩), (10000000, ⟨3, 7, 20, 7⟩)]
      [(4096, ⟨200, 3, 20, 3⟩)] do
    benchDot n p one
  for (m, p) in sel
      [(64, ⟨5000, 7, 2000, 7⟩), (1000, ⟨20, 7, 200, 7⟩), (3162, ⟨2, 7, 20, 7⟩)]
      [(64, ⟨50, 3, 20, 3⟩)] do
    benchGemv m p one
  for (m, n, p) in sel
      [(1, 10000000, ⟨3, 7, 20, 7⟩), (8, 1000000, ⟨3, 7, 20, 7⟩), (64, 1000000, ⟨1, 5, 20, 7⟩)]
      [(1, 100000, ⟨20, 3, 20, 3⟩)] do
    benchGemvWide m n p one
  benchStream (sel 2048 256) (sel 20 5) one
  for (m, k, p) in sel [(16, 200000, ⟨1, 5, 20, 7⟩)] [(16, 20000, ⟨1, 3, 5, 3⟩)] do
    benchGemmSmallOut m k p one
  for (m, p) in sel
      [(256, ⟨1, 5, 50, 7⟩), (1024, ⟨1, 3, 5, 5⟩), (2048, ⟨1, 1, 2, 5⟩)]
      [(256, ⟨1, 1, 5, 3⟩)] do
    benchGemm m p one
  for (n, p) in sel
      [(4095, ⟨200, 7, 200, 5⟩), (99999, ⟨50, 7, 5, 3⟩)]
      [(4095, ⟨200, 3, 20, 3⟩)] do
    benchMax n p one
    benchLogSumExp n p one
    benchSoftmax n p one
  if ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1 then
    for (n, p) in sel
        [(4096, ⟨20000, 7, 2000, 7⟩), (1000000, ⟨20, 7, 200, 7⟩), (10000000, ⟨3, 7, 20, 7⟩)]
        [(4096, ⟨200, 3, 20, 3⟩)] do
      benchAxpy64 n p one
      benchDot64 n p one
    for (m, p) in sel
        [(64, ⟨5000, 7, 2000, 7⟩), (1000, ⟨20, 7, 200, 7⟩), (3162, ⟨2, 7, 20, 7⟩)]
        [(64, ⟨50, 3, 20, 3⟩)] do
      benchGemv64 m p one
    -- the host GEMM takes seconds at 1024: no 2048 row
    for (m, p) in sel [(256, ⟨1, 5, 50, 7⟩), (1024, ⟨1, 1, 5, 5⟩)] [(256, ⟨1, 1, 5, 3⟩)] do
      benchGemm64 m p one
  else
    IO.println "(no double precision on this device: no f64 rows)"
  if ← failed.get then
    IO.eprintln "the benchmark's checks failed"
    return 1
  return 0
