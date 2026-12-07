/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.Scalar64

/-!
# `Tensor.maxEntry`, `logSumExp`, `softmax` on `(CL Float64)^[n + 1]`

* `maxEntry` is the host's `Tensor.maxEntry` **bit for bit** (the fold by segments is the left fold,
  `CLKernel.Lemmas.tensorMapMax_eq_foldl64`): random data, `-0`/`+0`
  mixes (the first zero of the maximum keeps its sign), `±∞`, NaN anywhere (the last NaN wins), lengths 1, 31,
  4096, 10⁶ (several numbers of segments); launches on the device only, 0 syncs; identical bits over
  repeated runs and under the local-size caps 256, 64, 7, 1.
* `logSumExp` and `softmax` against NumLean's `Tensor.logSumExp`/`Tensor.softmax` on `Float64^[…]` (sequential
  sums, host `exp`/`log`): relative difference at most `1e-12` (the tree sum and the device `exp` differ by a few
  ulps); the softmax sums to 1 within `1e-12`; NaN where the host has NaN.

Skipped on devices without double precision.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)

namespace OpenCLTests.DeviceSoftMax64

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.DeviceSoftMax64: {msg}")

def bitsEq (a b : Float64) : Bool := a.toBits == b.toBits || (a.isNaN && b.isNaN)

/-- Pseudo-random doubles in `[-scale, scale]` with low mantissa bits. -/
def rand (seed n : Nat) (scale : Float64 := 100) : Array Float64 := Id.run do
  let mut s : UInt64 := seed.toUInt64 * 6364136223846793005 + 1442695040888963407
  let mut out := #[]
  for _ in [0:n] do
    s := s * 6364136223846793005 + 1442695040888963407
    let u := (s >>> 11).toFloat / 9007199254740992.0
    out := out.push ((2 * u - 1) * scale)
  return out

def negZero : Float64 := Float.ofBits 0x8000000000000000
def nan : Float64 := Float.ofBits 0x7ff8000000000000
def inf : Float64 := Float.ofBits 0x7ff0000000000000

def withAt (a : Array Float64) (vals : List (Nat × Float64)) : Array Float64 :=
  vals.foldl (fun a (i, v) => a.set! i v) a

def maxCase (label : String) (vals : Array Float64) : IO Unit := do
  let n := vals.size - 1
  if h : vals.size = n + 1 then
    let xH : Float64^[n + 1] := Tensor.ofFn fun i => vals[i.val]'(by omega)
    let want := Tensor.maxEntry xH
    let x : (CL Float64)^[n + 1] ← inside Tensor.ofHost xH
    let (r, d) ← OpenCL.withCounters (inside (fun t : (CL Float64)^[n + 1] => Tensor.maxEntry t) x)
    check (d.hostSyncs == 0 && d.bytesUp == 0 && d.bytesDown == 0 && d.kernelLaunches ≥ 2) s!"{label}: counters {repr d}"
    let got ← inside CLFloat64.toHost r
    check (bitsEq got want) s!"{label}: device {got} ({got.toBits}), host {want} ({want.toBits})"
    for cap in [0, 256, 64, 7, 1] do
      OpenCL.debugSetLocalSizeCap cap
      let g ← try inside CLFloat64.toHost (← inside (fun t : (CL Float64)^[n + 1] => Tensor.maxEntry t) x)
        finally OpenCL.debugSetLocalSizeCap 0
      check (g.toBits == got.toBits) s!"{label}: local-size cap {cap} changes the bits"
  else check false "size"

def maxTests : IO Unit := do
  for n in [1, 31, 4096, 1000000] do
    let r := rand n n
    maxCase s!"random n={n}" r
    if n > 1 then
      maxCase s!"zeros n={n}" (withAt (Array.replicate n (-1.0)) [(n / 3, negZero), (n / 2, 0.0)])
      maxCase s!"zeros reversed n={n}" (withAt (Array.replicate n (-1.0)) [(n / 3, 0.0), (n / 2, negZero)])
      maxCase s!"+inf n={n}" (withAt r [(n / 2, inf)])
      maxCase s!"NaN n={n}" (withAt r [(0, nan), (n - 1, 5.0)])
      maxCase s!"all -inf n={n}" (Array.replicate n (-inf))
  IO.println "DeviceSoftMax64: maxEntry bit-identical to Tensor.maxEntry (random, signed zeros, ±∞, NaN; caps 256/64/7/1)"

def relClose (a b : Float64) (tol : Float64 := 1e-12) : Bool :=
  (a.isNaN && b.isNaN) || a == b || (a - b).abs ≤ tol * max a.abs b.abs

def softTests : IO Unit := do
  for n in [1, 31, 4096, 1000000] do
    let vals := rand (n + 7) n 30
    if h : vals.size = (n - 1) + 1 then
      let m := n - 1
      let xH : Float64^[m + 1] := Tensor.ofFn fun i => vals[i.val]'(by omega)
      let x : (CL Float64)^[m + 1] ← inside Tensor.ofHost xH
      -- logSumExp
      let (l, d) ← OpenCL.withCounters (inside (fun t : (CL Float64)^[m + 1] => Tensor.logSumExp t) x)
      -- the scalar `log` of the pending sum runs on the host (one read back) unless `NUMLEAN_OPENCL_SCALAR_FN=device`
      check (d.hostSyncs == (if (← OpenCLTests.Scalar.fnOnDevice) then 0 else 1)) s!"logSumExp n={n}: counters {repr d}"
      let lg ← inside CLFloat64.toHost l
      let lw := Tensor.logSumExp xH
      check (relClose lg lw) s!"logSumExp n={n}: device {lg}, host {lw}"
      -- softmax
      let x2 : (CL Float64)^[m + 1] ← inside Tensor.ofHost xH
      let (y, d) ← OpenCL.withCounters (inside (fun t : (CL Float64)^[m + 1] => Tensor.softmax t) x2)
      check (d.hostSyncs == 0) s!"softmax n={n}: counters {repr d}"
      let yH : Float64^[m + 1] ← inside Tensor.toHost y
      let yW := Tensor.softmax xH
      let mut worst : Float64 := 0
      let mut total : Float64 := 0
      for hi : i in [0:m + 1] do
        let a := yH[(⟨i, hi.upper⟩ : Fin (m + 1))]
        let b := yW[(⟨i, hi.upper⟩ : Fin (m + 1))]
        check (relClose a b) s!"softmax n={n} [{i}]: device {a}, host {b}"
        if b != 0 then worst := max worst ((a - b).abs / b.abs)
        total := total + a
      check ((total - 1).abs ≤ 1e-12) s!"softmax n={n}: sum {total}"
      IO.println s!"DeviceSoftMax64: n={n}: logSumExp device {lg} host {lw}; softmax max relative difference {worst}, sum - 1 = {total - 1}"
    else check false "size"
  -- NaN propagates
  let xH : Float64^[4] := Tensor.ofFn fun i => if i.val == 2 then nan else 1.0
  let x : (CL Float64)^[4] ← inside Tensor.ofHost xH
  let l ← inside CLFloat64.toHost (← inside (fun t : (CL Float64)^[4] => Tensor.logSumExp t) x)
  check l.isNaN s!"logSumExp with NaN: {l}"

def run : IO Unit := do
  unless ← OpenCLTests.Scalar64.deviceHasFp64 do
    IO.println "OpenCLTests.DeviceSoftMax64: skipped (the device has no double precision)"
    return
  maxTests
  softTests
  IO.println "OpenCLTests.DeviceSoftMax64: ok"

end OpenCLTests.DeviceSoftMax64
