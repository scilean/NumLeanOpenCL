/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.DeviceMaxEntry
import OpenCLTests.RingReduce
import OpenCLTests.Scalar

/-!
# NumLean's `Tensor.sumExpSub`, `Tensor.logSumExp` and `Tensor.softmax` on the device

On a device tensor these are NumLean's definitions over `mapMax`, `mapSum` and `map`, one launch each: `sumExpSub x m =
x.mapSum fun v => exp (v - m)` (one work item, in the order of the law), `logSumExp` adds `maxEntry` (`mapMax`, one
work item), `log` and `+`, and `softmax` is `mapMax`, `mapSum` and one `map exp (v - m) / s`. Every case builds a device
vector `(CL Float32)^[N]` from raw bit patterns and checks the result against:

* **the terms of the device added on the host**: the tensor `x.map fun v => exp (v - m)` of the device, read back, and
  the left fold of its entries from `0` on the host: `sumExpSub` has **the same bits** (the device's `exp` is the
  OpenCL built-in in both, and the order is the law's). For `logSumExp` the same with the scalar `log`, which runs on the
  host (the same bits; with `NUMLEAN_OPENCL_SCALAR_FN=device` only the next check);
* **NumLean's definitions** `Tensor.sumExpSub` and `Tensor.logSumExp` on `Float32^[N]`, where `exp` is the host's:
  within `2·γ(N+2)·W + (N+2)·2^-126 + 2^-20·W` for the sum (the summation bound of the dot plus 8 ulp per term for the
  `exp`), with `W = Σ exp(dᵢ)`, `dᵢ = fl(xᵢ - m)` (the same `dᵢ` on both sides). For `logSumExp` the relative error of
  the sum passes to the `log`: `|dev − seq| ≤ ρ + 2^-20·|log s| + 2^-22·|result| + 2^-126`, `ρ` the sum's bound divided
  by `W` (`s ≥ 1`), the last terms for the device `log` and the final addition.

**`Tensor.softmax`** is compared per element with `tᵢ / s` on the host, `tᵢ` the terms of the device read back and `s`
their sum as above, within `2^-22` relative (one division, correctly rounded only on some devices) plus `2^-125`
absolute, and with NumLean's `Tensor.softmax` on `Float32^[N]` within `2.1·2^-20 + 2^-22` relative (the `exp` of the
numerator and of `s`) with the relative error of the sum above added. The sum of the outputs is close to 1: `|Σ yᵢ − 1| ≤
2·2^-20 + 2^-22 + 2·γ(N + 2)`. Counters before readback: 3 launches, 0 syncs, 0 bytes up and down; for a shared `x` the
original is intact and re-checked. The readback of the output is 1 sync and `4·N` bytes down.

Where the host results are NaN (a NaN entry; a `+∞` maximum, `∞ - ∞`; all entries `-∞`), the device result must
be NaN too.

Data: `N = 1, 31, 4096, 10^5`; entries in `[-5, 5)` (a moderate spread, `W` large), in `[-1000, 1000)` (a huge spread:
almost all terms underflow to `0`), in `[-104, 0]` with the maximum first (terms down to the denormals), one entry
`-∞`, a NaN, `+∞`, and all `-∞`. `m` is the pending result of `Tensor.maxEntry` (`sumExpSub`), or a host
scalar (also a non-maximum `m`).

Counters before readback: 1 launch, 0 syncs, 0 bytes up, 0 bytes down for `sumExpSub` (with a pending or a host `m`); for
`logSumExp` one read back of the pending sum, whose scalar `log` runs on the host (none with
`NUMLEAN_OPENCL_SCALAR_FN=device`, where it is one more launch).

Determinism: the bits are the same under the local-size caps 256, 64, 7 and 1 and over 10 runs.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.DeviceMaxEntry (devVec randBits hex hostVal withAt posInf negInf)
open OpenCLTests.RingReduce (seqBound)

namespace OpenCLTests.DeviceSoftMax

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.DeviceSoftMax: {msg}")

/-- `2^-20`: 8 ulp of relative error per term for the device `exp`. -/
def expTol : Float := Float.ofScientific 95367431640625 true 20

/-- `2^-126`. -/
def tiny : Float := Float.ofScientific 1175494350822287507968736537222245677819 true 76

/-- The order-preserving integer image of the bits of a float (so that the difference is the ulp distance). -/
def ord (u : UInt32) : Int :=
  if u >>> 31 == 1 then -((u &&& 0x7fffffff).toNat : Int) else (u.toNat : Int)

/-- The distance in ulps between two non-NaN floats. -/
def ulps (a b : Float32) : Nat := (ord a.toBits - ord b.toBits).natAbs

/-- `W = Σ exp dᵢ`, `dᵢ = fl(xᵢ - m)` the float difference (the same on the host and on the device). -/
def weight (xs : Array Float32) (m : Float32) : Float :=
  xs.foldl (fun w x => w + Float.exp (x - m).toFloat) 0

/-- The entries of a host vector. -/
def entries {n : Nat} (x : Float32^[n]) : Array Float32 := Array.ofFn fun (i : Fin n) => x[i]

/-- The results `a` and `b` agree on being NaN. -/
def sameNaN (a b : Float32) : Bool := a.isNaN == b.isNaN

/-- `|a - b| ≤ tol` for non-NaN results (equal infinities pass). -/
def within (a b : Float32) (tol : Float) : Bool :=
  a == b || (a.toFloat - b.toFloat).abs ≤ tol

/-- The terms `exp (xᵢ - m)` as the device computes them, read back. -/
def devTerms {m : Nat} (xD : (CL Float32)^[m + 1]) (mD : CL Float32) : IO (Float32^[m + 1]) := do
  let t ← inside (fun p : ((CL Float32)^[m + 1]) × CL Float32 => p.1.map fun v => ROps.exp (v - p.2)) (xD, mD)
  inside (Tensor.toHost (X := Float32)) t

/-- Their sum on the host, in the order of the law. -/
def sumTerms {m : Nat} (t : Float32^[m + 1]) : Float32 := t.mapSum fun v => v

/-- One run of `sumExpSub` and its readback. -/
def runSum {m : Nat} (xD : (CL Float32)^[m + 1]) (mD : CL Float32) : IO UInt32 := do
  let r ← inside (fun p : ((CL Float32)^[m + 1]) × CL Float32 => Tensor.sumExpSub p.1 p.2) (xD, mD)
  return (← hostVal r).toBits

/-- One run of `logSumExp` and its readback. -/
def runLse {m : Nat} (xD : (CL Float32)^[m + 1]) : IO UInt32 := do
  let r ← inside Tensor.logSumExp xD
  return (← hostVal r).toBits

/-- The caps and repeats: the same bits as the first run. -/
def deterministic (label : String) (first : UInt32) (run : IO UInt32) : IO Unit := do
  for cap in [256, 64, 7, 1] do
    OpenCL.debugSetLocalSizeCap cap
    let got ← try run finally OpenCL.debugSetLocalSizeCap 0
    check (got == first) s!"{label}: local-size cap {cap} gives {hex got}, not {hex first}"
  for _ in [0:10] do
    let got ← run
    check (got == first) s!"{label}: a repeated run gives {hex got}, not {hex first}"

/-- `sumExpSub` on the bit patterns `bits` (`m + 1` of them) with the shift `mD` (`none`: the pending result of
`Tensor.maxEntry`). The ulp distance to NumLean's definition on the host (0 if NaN). -/
def sumCase (label : String) (m : Nat) (bits : Array UInt32) (shift : Option Float32 := none) : IO Nat := do
  let N := m + 1
  let xD ← devVec m bits
  let xH : Float32^[m + 1] ← inside (Tensor.toHost (X := Float32)) xD
  let mD : CL Float32 ← match shift with
    | none => inside Tensor.maxEntry xD
    | some v => inside CLFloat32.toDevice v
  let mH ← hostVal mD
  -- the counters of one call: the shift, pending or host, costs no sync and no upload
  let (r, d) ← OpenCL.withCounters
    (inside (fun p : ((CL Float32)^[m + 1]) × CL Float32 => Tensor.sumExpSub p.1 p.2) (xD, mD))
  check (d == { kernelLaunches := 1, allocations := 1 }) s!"{label}: counters {repr d}"
  let v ← hostVal r
  let terms := sumTerms (← devTerms xD mD)
  let W := weight (entries xH) mH
  check (v.toBits == terms.toBits) s!"{label}: device {v}, the device's terms added on the host {terms}"
  -- NaN propagation as on the host
  let seq : Float32 := Tensor.sumExpSub xH mH
  check (sameNaN v seq) s!"{label}: device {v}, the host's sumExpSub {seq}"
  let mut ulpSeq := 0
  if !v.isNaN then
    let tolSeq := seqBound N W + expTol * W
    check (within v seq tolSeq)
      s!"{label}: device {v}, host {seq}: |diff| {(v.toFloat - seq.toFloat).abs} > bound {tolSeq} (W = {W})"
    ulpSeq := ulps v seq
  deterministic label v.toBits (runSum xD mD)
  IO.println s!"DeviceSoftMax: sumExpSub {label}: N = {N}, m {if shift.isSome then "host" else "pending"} = {mH}, sum {v}, W = {W}, the bits of the device's terms added on the host, {ulpSeq} ulp from the host"
  return ulpSeq

/-- `logSumExp` on the bit patterns `bits` (`m + 1` of them). The ulp distance to NumLean's definition on the host. -/
def lseCase (label : String) (m : Nat) (bits : Array UInt32) : IO Nat := do
  let N := m + 1
  let xD ← devVec m bits
  let xH : Float32^[m + 1] ← inside (Tensor.toHost (X := Float32)) xD
  let (r, d) ← OpenCL.withCounters (inside Tensor.logSumExp xD)
  -- the scalar `log` of the pending sum: on the host by default (one read back), on the device with
  -- `NUMLEAN_OPENCL_SCALAR_FN=device` (no sync)
  let fnDev ← OpenCLTests.Scalar.fnOnDevice
  let reads := if fnDev then 0 else 1
  check (d.hostSyncs == reads && d.bytesUp == 0 && d.bytesDown == 4 * reads)
    s!"{label}: logSumExp counters {repr d}"
  let v ← hostVal r
  let mH : Float32 := Tensor.maxEntry xH
  let terms : Float32 := mH + ROps.log (sumTerms (← devTerms xD (← inside Tensor.maxEntry xD)))
  let W := weight (entries xH) mH
  check (sameNaN v terms) s!"{label}: device {v}, with the device's terms on the host {terms}"
  unless fnDev do
    check (v.toBits == terms.toBits) s!"{label}: device {v}, with the device's terms on the host {terms}"
  let seq : Float32 := Tensor.logSumExp xH
  check (sameNaN v seq) s!"{label}: device {v}, the host's logSumExp {seq}"
  let mut ulpSeq := 0
  if !v.isNaN then
    let rho := (seqBound N W + expTol * W) / (if W < 1 then 1 else W)
    let tol := rho * 1.05 + expTol * (Float.log W).abs + 2 * expTol / 4 * v.toFloat.abs + tiny
    check (within v seq tol)
      s!"{label}: device {v}, host {seq}: |diff| {(v.toFloat - seq.toFloat).abs} > bound {tol} (W = {W})"
    ulpSeq := ulps v seq
  deterministic label v.toBits (runLse xD)
  IO.println s!"DeviceSoftMax: logSumExp {label}: N = {N}, max {mH}, result {v}, {ulpSeq} ulp from the host"
  return ulpSeq

/-- Values in `[-5, 5)`: a moderate spread. -/
def moderateBits (seed n : Nat) : Array UInt32 :=
  (randBits seed n).map fun u => ((Float32.ofBits u) * 0.005).toBits

/-- Values in `[-104, 0]` with the maximum `0` first: the terms go down to the denormals. -/
def denormalBits (seed n : Nat) : Array UInt32 :=
  let b := (randBits seed n).map fun u => (-(Float32.ofBits u).abs * 0.104).toBits
  b.set! 0 0

/-- The summary of a group of cases, from their ulp distances to the host. -/
def summary (rows : Array Nat) : String :=
  s!"{rows.size} cases, at most {rows.foldl max 0} ulp from the host"

/-- `2^-22`: one rounding of the division, with a half ulp of slack, relative. -/
def divTol : Float := Float.ofScientific 238418579101562 true 21

/-- `γ(k) = k·u/(1 - k·u)`, `u = 2^-24`. -/
def gammaF (k : Nat) : Float :=
  let ku := k.toFloat * Float.ofScientific 59604644775390625 true 24
  if ku ≥ 1 then Float.inf else ku / (1 - ku)

/-- The outputs of `softmax` are hashed to compare runs bit for bit. -/
def hashBits (y : Array Float32) : UInt32 :=
  y.foldl (fun h v => h * 16777619 + v.toBits) 2166136261

/-- `f x` with `x` taken out of the reference, so that `x` is exclusive during `f` when nothing else holds it. -/
@[noinline] def insideOwned {α β : Type} (f : α → β) (a : α) : IO β := do
  let r ← IO.mkRef (some a)
  match ← r.modifyGet fun o => (o.map f, none) with
  | some b => pure b
  | none => throw (IO.userError "OpenCLTests.DeviceSoftMax: insideOwned")

/-- One run of `softmax` on the shared `xD` and the hash of its readback. -/
def runSoftmax {m : Nat} (xD : (CL Float32)^[m + 1]) : IO UInt32 := do
  let y ← inside Tensor.softmax xD
  let yH : Float32^[m + 1] ← inside (Tensor.toHost (X := Float32)) y
  return hashBits (entries yH)

/-- `softmax` on the bit patterns `bits` (`m + 1` of them). -/
def softmaxCase (label : String) (m : Nat) (bits : Array UInt32) : IO Unit := do
  let N := m + 1
  let xD ← devVec m bits
  let xH : Float32^[m + 1] ← inside (Tensor.toHost (X := Float32)) xD
  -- a shared `x`: a device copy, the original intact
  let (y, d) ← OpenCL.withCounters (inside Tensor.softmax xD)
  check (d.kernelLaunches == 3 && d.hostSyncs == 0 && d.bytesUp == 0 && d.bytesDown == 0) s!"{label}: softmax (shared x) counters {repr d}"
  let (yH, dr) ← OpenCL.withCounters (inside (Tensor.toHost (X := Float32)) y)
  check (dr == { hostSyncs := 1, bytesDown := 4 * N, scalarTransfers := 0 }) s!"{label}: readback counters {repr dr}"
  let xH' : Float32^[m + 1] ← inside (Tensor.toHost (X := Float32)) xD
  check (hashBits (entries xH') == hashBits (entries xH)) s!"{label}: the shared x was modified"
  -- an exclusive `x`: written in place, the same bits
  let x2 ← devVec m bits
  let (y2, d2) ← OpenCL.withCounters (insideOwned Tensor.softmax x2)
  check (d2.kernelLaunches == 3 && d2.hostSyncs == 0 && d2.bytesUp == 0 && d2.bytesDown == 0) s!"{label}: softmax (exclusive x) counters {repr d2}"
  let yH2 : Float32^[m + 1] ← inside (Tensor.toHost (X := Float32)) y2
  check (hashBits (entries yH2) == hashBits (entries yH)) s!"{label}: the in-place result differs from the copy's"
  -- against the device's terms divided on the host, and NumLean's `Tensor.softmax` on the host
  let mH : Float32 := Tensor.maxEntry xH
  let terms ← devTerms xD (← inside Tensor.maxEntry xD)
  let s := sumTerms terms
  let W := weight (entries xH) mH
  let ys := entries yH
  let sp := (entries terms).map (· / s)
  let seq := entries (Tensor.softmax xH)
  let relSeq := 2.1 * expTol + divTol + (seqBound N W + expTol * W) / (if W < 1 then 1 else W) * 1.05
  let mut mism := 0
  let mut maxUlp := 0
  let mut maxRelSeq : Float := 0
  let mut total : Float := 0
  let mut anyNaN := false
  for i in [0:N] do
    let v := ys[i]!
    let w := sp[i]!
    if v.isNaN || w.isNaN then
      anyNaN := true
      check (sameNaN v w) s!"{label}: element {i}: device {v}, the device's terms divided on the host {w}"
      check (sameNaN v seq[i]!) s!"{label}: element {i}: device {v}, the host's Tensor.softmax {seq[i]!}"
    else
      let tol := divTol * w.toFloat.abs + 2 * tiny
      check (within v w tol) s!"{label}: element {i}: device {v}, the device's terms divided on the host {w}: |diff| {(v.toFloat - w.toFloat).abs} > {tol}"
      if v.toBits != w.toBits then mism := mism + 1
      maxUlp := max maxUlp (ulps v w)
      total := total + v.toFloat
      let q := seq[i]!
      let tolSeq := relSeq * q.toFloat.abs + 2 * tiny
      check (within v q tolSeq) s!"{label}: element {i}: device {v}, host {q}: |diff| {(v.toFloat - q.toFloat).abs} > {tolSeq}"
      if q.toFloat.abs > 1e-30 then
        maxRelSeq := max maxRelSeq ((v.toFloat - q.toFloat).abs / q.toFloat.abs)
  -- the outputs sum to 1
  unless anyNaN do
    let tolOne := 2 * expTol + divTol + 2 * gammaF (N + 2)
    check ((total - 1).abs ≤ tolOne) s!"{label}: the outputs sum to {total}, not 1 (tolerance {tolOne})"
  deterministic label (hashBits ys) (runSoftmax xD)
  IO.println s!"DeviceSoftMax: softmax {label}: N = {N}, sum of outputs {total}, {mism} of {N} elements differ in bits from the device's terms divided on the host (max {maxUlp} ulp), max relative distance to the host's softmax {maxRelSeq * 1000000} ppm"

def run : IO Unit := do
  let mut sums : Array Nat := #[]
  let mut lses : Array Nat := #[]
  for N in [1, 31, 4096, 100000] do
    let sets : List (String × Array UInt32) :=
      [("moderate", moderateBits N N), ("huge spread", randBits (N + 1) N), ("denormals", denormalBits (N + 2) N)]
    for (name, b) in sets do
      sums := sums.push (← sumCase s!"{name} N={N}" (N - 1) b)
      lses := lses.push (← lseCase s!"{name} N={N}" (N - 1) b)
  -- a host shift: the maximum, and a shift below and above it
  for N in [31, 4096] do
    let b := moderateBits (N + 3) N
    for (name, s) in [("m = 5", (5 : Float32)), ("m = 0", 0), ("m = -3.5", -3.5), ("m = 40", 40)] do
      sums := sums.push (← sumCase s!"host {name} N={N}" (N - 1) b (some s))
  -- entries `-∞`, a NaN, `+∞`, all `-∞`
  for N in [1, 31, 4096] do
    let b := moderateBits (N + 4) N
    sums := sums.push (← sumCase s!"-inf first N={N}" (N - 1) (withAt b [(0, negInf)]))
    lses := lses.push (← lseCase s!"-inf first N={N}" (N - 1) (withAt b [(0, negInf)]))
  for N in [1, 31, 4096] do
    let b := moderateBits (N + 5) N
    let cases : List (String × Array UInt32) :=
      [("NaN", withAt b [(N / 2, 0x7fc00000)]), ("+inf", withAt b [(N / 2, posInf)]),
       ("all -inf", Array.replicate N negInf)]
    for (name, c) in cases do
      sums := sums.push (← sumCase s!"{name} N={N}" (N - 1) c)
      lses := lses.push (← lseCase s!"{name} N={N}" (N - 1) c)
  -- softmax
  for N in [1, 31, 4096, 100000] do
    let sets : List (String × Array UInt32) :=
      [("moderate", moderateBits N N), ("huge spread", randBits (N + 1) N), ("denormals", denormalBits (N + 2) N)]
    for (name, b) in sets do
      softmaxCase s!"{name} N={N}" (N - 1) b
  for N in [1, 31, 4096] do
    let b := moderateBits (N + 4) N
    softmaxCase s!"-inf first N={N}" (N - 1) (withAt b [(0, negInf)])
    let b := moderateBits (N + 5) N
    softmaxCase s!"NaN N={N}" (N - 1) (withAt b [(N / 2, 0x7fc00000)])
    softmaxCase s!"+inf N={N}" (N - 1) (withAt b [(N / 2, posInf)])
    softmaxCase s!"all -inf N={N}" (N - 1) (Array.replicate N negInf)
  IO.println s!"DeviceSoftMax: sumExpSub: {summary sums}"
  IO.println s!"DeviceSoftMax: logSumExp: {summary lses}"
  IO.println "OpenCLTests.DeviceSoftMax: ok"

end OpenCLTests.DeviceSoftMax
