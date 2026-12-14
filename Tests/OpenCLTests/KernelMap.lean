/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.ScalarOps
import OpenCLTests.Scalar64
import OpenCLTests.ScalarPow

/-!
# Kernel maps: NumLean's `Tensor.map`, `zipWith`, `mapMax`, `mapSum` on device tensors

Every case goes through NumLean's own API on `(CL Float32)^[n]` / `(CL Float64)^[n]` (the instances
`instTensorKernelOpsCLFloat32`, `instTensorKernelOpsCLFloat64`, checked by `#synth`: the maps and zips are launches
of NumLean's kernel language, `KernelLang.Ops.map`, `Ops.zip`; the reductions the fold of the maximum by segments, `Ops.mapMaxSeg2`, and the gather and the device's sum) and compares
with the same NumLean call on the host tensor:

* **maps of `+ - * /`, literals and parameters**: bit for bit (the device rounds these operations as the host,
  `-cl-fp32-correctly-rounded-divide-sqrt` where the device has it);
* **maps with `exp`, `sin`, `log`, `sqrt`, `cos`**: within `8·2^-23` (`Float32`) / `8·2^-52` (`Float64`) of the
  sum of the magnitudes of the terms: the device's built-ins differ from the host's libm by a few ulps (design rule 5,
  the tolerance of `ScalarOps`), and a sum of terms may cancel, so the error is relative to the terms;
* **`mapMax`**: bit for bit (the fold by segments is the left fold of `ROps.max`, `ROps.max` being associative), with
  NaN, `±∞`, `-0`;
* **`mapSum`**: within `γ(n)·Σ|terms|` of the host's sequential sum (the tree's order is not the host's);
* **complex** (`Tensor.cmap`, `czipWith`, `cmapMax`, `cmapSum` on `Complex32`, `Complex64`): maps with `*`, `+`, `star`,
  `make`, `re`, `im`, a complex and a real parameter, and zips bit for bit (the kernels use NumLean's complex
  formulas operation by operation); `cmapMax` of `cabs` (the scaled hypot) bit for bit; `cmapSum` of `|z|²` within
  the summation bound.

* **powers** `x ^ n` with a literal `n` (`MapExpr.npow`, `RealMapExpr.npow`): for `n ≤ 3` the products of the host's
  power, bit for bit at signed zeros, infinities, NaN and where they overflow or underflow; `n = 5` is the device's
  `pow`, within 16 ulp. The generated kernels and the hand-written ones (`CLKernel.HandWritten`, whose printer has its
  own case).

Parameters: a host scalar captured by the lambda, and a pending one (the result of a device `mapSum`): 0 syncs
either way. Exact counters for an exclusive input: `map`/`zipWith` 1 launch, 0 allocations (in place);
`mapMax`/`mapSum` launches on the device only (the fold by segments; the lanes of the sum with the tree at the loads,
one launch below `2 ^ 15` entries, two from there): 0 syncs, 0 bytes up or down. The program of a
printed kernel is built once: running the same map again builds nothing (`OpenCL.programBuilds`). Determinism:
identical bits over 5 runs and under the local-size caps 64, 7, 1.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)

namespace OpenCLTests.KernelMap

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.KernelMap: {msg}")

/-! The instance is the device one, not NumLean's generic per-element instance. -/

/-- info: instTensorKernelOpsCLFloat32 -/
#guard_msgs in #synth TensorKernelOps (CLBuffer Float32) (CL Float32)

/-- info: instTensorKernelOpsCLFloat64 -/
#guard_msgs in #synth TensorKernelOps (CLBuffer Float64) (CL Float64)

/-- info: instComplexTensorKernelOpsCL32 -/
#guard_msgs in #synth ComplexTensorKernelOps (CLBuffer Complex32) (CL Complex32)

/-- info: instComplexTensorKernelOpsCL64 -/
#guard_msgs in #synth ComplexTensorKernelOps (CLBuffer Complex64) (CL Complex64)

/-- A deterministic `Float32` in `[-4, 4)`. -/
def f32 (i : Nat) : Float32 := (Float32.ofNat ((i * 7919 + 13) % 4001) - 2000.0) * 0.002

def f64 (i : Nat) : Float64 := (Float.ofNat ((i * 7919 + 13) % 4001) - 2000.0) * 0.002

/-- An exclusive device input made inside the counted region's caller, then `f` on it with the counters. -/
def runCounted {α β : Type} (mk : IO α) (f : α → β) : IO (β × OpenCL.Counters) := do
  let a ← mk
  let ref ← IO.mkRef (some a)
  let (r?, d) ← OpenCL.withCounters do ref.modifyGet fun o => (o.map f, none)
  let some r := r? | throw (IO.userError "OpenCLTests.KernelMap: lost")
  return (r, d)

def bits32 (x : Float32) : UInt32 := x.toBits
def bits64 (x : Float64) : UInt64 := x.toBits

/-- The number of entries whose bits differ. -/
def mism32 (a b : Array Float32) : Nat :=
  (Array.zipWith (fun x y => if bits32 x == bits32 y then 0 else 1) a b).foldl (· + ·) 0

def mism64 (a b : Array Float64) : Nat :=
  (Array.zipWith (fun x y => if bits64 x == bits64 y then 0 else 1) a b).foldl (· + ·) 0

def toDev32 {n : Nat} (h : Float32^[n]) : IO ((CL Float32)^[n]) := inside Tensor.ofHost h
def toDev64 {n : Nat} (h : Float64^[n]) : IO ((CL Float64)^[n]) := inside Tensor.ofHost h
def back32 {n : Nat} (d : (CL Float32)^[n]) : IO (Array Float32) := do
  let h : Float32^[n] ← inside Tensor.toHost d
  return h.data.toArray
def back64 {n : Nat} (d : (CL Float64)^[n]) : IO (Array Float64) := do
  let h : Float64^[n] ← inside Tensor.toHost d
  return h.data.toArray

def one : OpenCL.Counters := { kernelLaunches := 1 }
/-- A reduction: launches on the device only (no sync, nothing up or down). The number of launches depends on the
size (the fold of the maximum by segments: three launches into fresh outputs; the complex sum: a gather and the device's sum). -/
def two (d : OpenCL.Counters) : Bool :=
  d.hostSyncs == 0 && d.bytesUp == 0 && d.bytesDown == 0 && d.scalarTransfers == 0 && d.kernelLaunches ≥ 2

/-- The sum of a real map (`Ops.mapSumByLanes`): the lanes with the tree at the loads, one launch below `2 ^ 15`
entries, then the sum of the groups; on the device only. -/
def sumCounters (n : Nat) (d : OpenCL.Counters) : Bool :=
  d.hostSyncs == 0 && d.bytesUp == 0 && d.bytesDown == 0 && d.scalarTransfers == 0 &&
    d.kernelLaunches == (if n < 2 ^ 15 then 1 else 2)

/-- `Float32`, size `n`. -/
def caseF32 (n : Nat) : IO Unit := do
  let xH : Float32^[n] := Tensor.ofFn fun i => f32 i.val
  let yH : Float32^[n] := Tensor.ofFn fun i => f32 (i.val + 101)
  let c : Float32 := 0.375
  let cD : CL Float32 := OpenCLType.toDevice c
  -- an exact map with a literal and a captured host scalar
  let (r, d) ← runCounted (toDev32 xH) fun x => x.map fun v => (v * 3 + 1) / 2 - v * cD
  check (d == one) s!"F32 map exact n={n}: counters {repr d}"
  let want := (xH.map fun v => (v * 3 + 1) / 2 - v * c).data.toArray
  let m ← back32 r
  check (mism32 m want == 0) s!"F32 map exact n={n}: {mism32 m want} entries differ"
  IO.println s!"KernelMap: Float32 map (v*3+1)/2 - v*c n={n}: 1 launch, 0 allocations, bit for bit"
  -- the same map again: the program is cached
  let b0 ← OpenCL.programBuilds
  discard <| runCounted (toDev32 xH) fun x => x.map fun v => (v * 3 + 1) / 2 - v * cD
  check ((← OpenCL.programBuilds) == b0) s!"F32 map n={n}: the kernel was built again"
  -- a zip
  let (r, d) ← runCounted (do return (← toDev32 xH, ← toDev32 yH)) fun p => Tensor.zipWith (fun a b => a * b + a) p.1 p.2
  check (d == one) s!"F32 zip n={n}: counters {repr d}"
  let want := (Tensor.zipWith (fun a b => a * b + a) xH yH).data.toArray
  let m ← back32 r
  check (mism32 m want == 0) s!"F32 zip n={n}: {mism32 m want} entries differ"
  IO.println s!"KernelMap: Float32 zipWith a*b+a n={n}: 1 launch, bit for bit"
  -- transcendental, a pending parameter (a device `mapSum`)
  let (s, d) ← runCounted (toDev32 xH) fun x => x.mapSum fun v => v * v
  check (sumCounters n d) s!"F32 mapSum n={n}: counters {repr d}"
  let sH := xH.mapSum fun v => v * v
  let sD : Float32 ← inside OpenCLType.toHost s
  let absSum := (xH.data.toArray.foldl (fun a v => a + (v * v).toFloat) 0)
  let u := (2 : Float) ^ (-24 : Int)
  let γ := n.toFloat * u / (1 - n.toFloat * u)
  check ((sD.toFloat - sH.toFloat).abs ≤ 2 * γ * absSum + 1e-30)
    s!"F32 mapSum n={n}: {sD} against the host's {sH}"
  IO.println s!"KernelMap: Float32 mapSum v*v n={n}: {if n < 2 ^ 15 then 1 else 2} launches, within γ(n)·Σ|t| ({sD} vs {sH})"
  if n > 0 then
    let (r, d) ← runCounted (toDev32 xH) fun x => x.map fun v => 2 * ROps.sin v + ROps.exp v * s
    check (d.hostSyncs == 0 && d.kernelLaunches == 1) s!"F32 map sin/exp n={n}: counters {repr d}"
    let want := (xH.map fun v => 2 * ROps.sin v + ROps.exp v * sD).data.toArray
    -- the scale of the terms (a sum can cancel: the error is relative to the terms, not to the result)
    let scale := (xH.map fun v => ROps.abs (2 * ROps.sin v) + ROps.abs (ROps.exp v * sD)).data.toArray
    let m ← back32 r
    let rel := 8 * (2 : Float) ^ (-23 : Int)
    let bad := ((Array.zipWith (fun a b => (a, b)) m want).zipWith (fun ab w =>
      (ab.1.isNaN && ab.2.isNaN) || (ab.1.toFloat - ab.2.toFloat).abs ≤ rel * w.toFloat + 1e-36) scale).filter (!·)
    check bad.isEmpty s!"F32 map sin/exp n={n}: {bad.size} entries out of tolerance"
    IO.println s!"KernelMap: Float32 map 2 sin v + exp v * s (pending s) n={n}: 1 launch, 0 syncs, {mism32 m want} entries differ in bits, within 8 ulp"
  -- `mapMax` with NaN, ±∞ and -0 in the data
  if h : 0 < n then
    let zH : Float32^[n] := Tensor.ofFn fun i =>
      if i.val % 997 == 5 then (0 : Float32) / 0 else if i.val % 1009 == 7 then -(0 : Float32)
      else if i.val % 1013 == 3 then (1 : Float32) / 0 else f32 i.val
    have hn : n - 1 + 1 = n := by omega
    let zH' : Float32^[n - 1 + 1] := hn ▸ zH
    -- without NaN: a value of the data, the first of equal ones
    let xH' : Float32^[n - 1 + 1] := hn ▸ xH
    let (mx, d) ← runCounted (toDev32 xH') fun x => x.mapMax fun v => v * v - v
    check (two d) s!"F32 mapMax v*v-v n={n}: counters {repr d}"
    let mxH : Float32 ← inside OpenCLType.toHost mx
    let wantM := xH'.mapMax fun v => v * v - v
    check (bits32 mxH == bits32 wantM) s!"F32 mapMax v*v-v n={n}: {mxH} against {wantM}"
    IO.println s!"KernelMap: Float32 mapMax v*v-v n={n}: 2 launches, bit for bit ({mxH})"
    for (lab, wantM) in [("abs (v - 0.5)", zH'.mapMax fun v => ROps.abs (v - 0.5)), ("-v", zH'.mapMax fun v => -v)] do
      let (mx, d) ← runCounted (toDev32 zH') fun x =>
        if lab == "-v" then x.mapMax fun v => -v else x.mapMax fun v => ROps.abs (v - 0.5)
      check (two d) s!"F32 mapMax {lab} n={n}: counters {repr d}"
      let mxH : Float32 ← inside OpenCLType.toHost mx
      check (bits32 mxH == bits32 wantM) s!"F32 mapMax {lab} n={n}: {mxH} against {wantM}"
      IO.println s!"KernelMap: Float32 mapMax {lab} n={n} (NaN, ±∞, -0 in the data): 2 launches, bit for bit ({mxH})"
  -- determinism: runs and local-size caps
  let run : IO (Array Float32 × Float32) := do
    let (r, _) ← runCounted (toDev32 xH) fun x => x.map fun v => 2 * ROps.sin v + ROps.exp v * cD
    let (s, _) ← runCounted (toDev32 xH) fun x => x.mapSum fun v => ROps.exp v
    return (← back32 r, ← inside OpenCLType.toHost s)
  let (b0, s0) ← run
  for _ in [0:5] do
    let (b, s) ← run
    check (mism32 b b0 == 0 && bits32 s == bits32 s0) s!"F32 n={n}: repeated runs differ"
  for cap in [64, 7, 1] do
    OpenCL.debugSetLocalSizeCap cap
    let (b, s) ← try run finally OpenCL.debugSetLocalSizeCap 0
    check (mism32 b b0 == 0 && bits32 s == bits32 s0) s!"F32 n={n}: local-size cap {cap} changes the bits"
  IO.println s!"KernelMap: Float32 n={n}: identical bits over 5 runs and under the local-size caps 64, 7, 1"

/-- `Float64`, size `n`: the same map, zip, sum and max checks (the device must have double precision). -/
def caseF64 (n : Nat) : IO Unit := do
  let xH : Float64^[n] := Tensor.ofFn fun i => f64 i.val
  let cD : CL Float64 := OpenCLType.toDevice 0.375
  let (r, d) ← runCounted (toDev64 xH) fun x => x.map fun v => (v * 3 + 1) / 2 - v * cD
  check (d == one) s!"F64 map n={n}: counters {repr d}"
  let m ← back64 r
  let want := (xH.map fun v => (v * 3 + 1) / 2 - v * 0.375).data.toArray
  check (mism64 m want == 0) s!"F64 map n={n}: {mism64 m want} entries differ"
  let (r, _) ← runCounted (toDev64 xH) fun x => x.map fun v => ROps.log (ROps.sqrt (v * v + 1)) + ROps.cos v
  let m ← back64 r
  let want := (xH.map fun v => ROps.log (ROps.sqrt (v * v + 1)) + ROps.cos v).data.toArray
  -- relative to the terms: `log … + cos v` cancels near some `v`
  let scale := (xH.map fun v => ROps.abs (ROps.log (ROps.sqrt (v * v + 1))) + ROps.abs (ROps.cos v)).data.toArray
  let rel := 8 * (2 : Float) ^ (-52 : Int)
  let bad := ((Array.zipWith (fun a b => (a, b)) m want).zipWith (fun ab w =>
    (ab.1.isNaN && ab.2.isNaN) || (ab.1 - ab.2).abs ≤ rel * w + 1e-300) scale).filter (!·)
  check bad.isEmpty s!"F64 map log/sqrt/cos n={n}: {bad.size} entries out of tolerance"
  if h : 0 < n then
    have hn : n - 1 + 1 = n := by omega
    let x' : Float64^[n - 1 + 1] := hn ▸ xH
    let (mx, d) ← runCounted (toDev64 x') fun x => x.mapMax fun v => ROps.abs v
    check (two d) s!"F64 mapMax n={n}: counters {repr d}"
    let mxH : Float64 ← inside OpenCLType.toHost mx
    check (bits64 mxH == bits64 (x'.mapMax fun v => ROps.abs v)) s!"F64 mapMax n={n}"
  IO.println s!"KernelMap: Float64 n={n}: map bit for bit, log/sqrt/cos within 8 ulp, mapMax bit for bit"

/-- `Complex32`, size `n`. -/
def caseC32 (n : Nat) : IO Unit := do
  let xH : Complex32^[n] := Tensor.ofFn fun i => ⟨f32 i.val, f32 (i.val + 7)⟩
  let yH : Complex32^[n] := Tensor.ofFn fun i => ⟨f32 (i.val + 101), f32 (i.val + 3)⟩
  let c : Complex32 := ⟨0.375, -1.25⟩
  let s : Float32 := 0.5
  let cD : CL Complex32 := OpenCLType.toDevice c
  let sD : CL Float32 := OpenCLType.toDevice s
  let bitsC (a : Array Complex32) : Array (UInt32 × UInt32) := a.map fun z => (z.re.toBits, z.im.toBits)
  let back {n : Nat} (d : (CL Complex32)^[n]) : IO (Array Complex32) := do
    let h : Complex32^[n] ← inside Tensor.toHost d
    return h.data.toArray
  let (r, d) ← runCounted (inside Tensor.ofHost xH) fun (x : (CL Complex32)^[n]) =>
    x.cmap fun z => z * cD + RCOps.make (RCOps.re z * sD) (RCOps.im z) + star z * z
  check (d == one) s!"C32 cmap n={n}: counters {repr d}"
  let want := (xH.cmap fun z => z * c + RCOps.make (RCOps.re z * s) (RCOps.im z) + star z * z).data.toArray
  check (bitsC (← back r) == bitsC want) s!"C32 cmap n={n}: differs from the host"
  let (r, d) ← runCounted (do return ((← inside Tensor.ofHost xH : (CL Complex32)^[n]),
      (← inside Tensor.ofHost yH : (CL Complex32)^[n]))) fun p => Tensor.czipWith (fun a b => a * b - a) p.1 p.2
  check (d == one) s!"C32 czipWith n={n}: counters {repr d}"
  check (bitsC (← back r) == bitsC (Tensor.czipWith (fun a b => a * b - a) xH yH).data.toArray)
    s!"C32 czipWith n={n}: differs from the host"
  let (q, d) ← runCounted (inside Tensor.ofHost xH) fun (x : (CL Complex32)^[n]) =>
    x.cmapSum fun z => RCOps.re z * RCOps.re z + RCOps.im z * RCOps.im z
  check (two d) s!"C32 cmapSum n={n}: counters {repr d}"
  let qH := xH.cmapSum fun z => RCOps.re z * RCOps.re z + RCOps.im z * RCOps.im z
  let qD : Float32 ← inside OpenCLType.toHost q
  let u := (2 : Float) ^ (-24 : Int)
  let γ := (n + 1).toFloat * u / (1 - (n + 1).toFloat * u)
  check ((qD.toFloat - qH.toFloat).abs ≤ 2 * γ * qH.toFloat.abs + 1e-30) s!"C32 cmapSum n={n}: {qD} vs {qH}"
  if h : 0 < n then
    have hn : n - 1 + 1 = n := by omega
    let x' : Complex32^[n - 1 + 1] := hn ▸ xH
    let (m, d) ← runCounted (inside Tensor.ofHost x') fun (x : (CL Complex32)^[n - 1 + 1]) =>
      x.cmapMax fun z => RCOps.cabs z
    check (two d) s!"C32 cmapMax n={n}: counters {repr d}"
    let mD : Float32 ← inside OpenCLType.toHost m
    let mH := x'.cmapMax fun z => RCOps.cabs z
    check (mD.toBits == mH.toBits) s!"C32 cmapMax cabs n={n}: {mD} vs {mH}"
  IO.println s!"KernelMap: Complex32 n={n}: cmap (params, star, make) and czipWith bit for bit in 1 launch, cmapMax cabs bit for bit, cmapSum |z|² within the bound"

/-- `Complex64`, size `n`. -/
def caseC64 (n : Nat) : IO Unit := do
  let xH : Complex64^[n] := Tensor.ofFn fun i => ⟨f64 i.val, f64 (i.val + 7)⟩
  let c : Complex64 := ⟨0.375, -1.25⟩
  let cD : CL Complex64 := OpenCLType.toDevice c
  let bitsC (a : Array Complex64) : Array (UInt64 × UInt64) := a.map fun z => (z.re.toBits, z.im.toBits)
  let (r, d) ← runCounted (inside Tensor.ofHost xH) fun (x : (CL Complex64)^[n]) =>
    x.cmap fun z => z * cD - star z / cD
  check (d == one) s!"C64 cmap n={n}: counters {repr d}"
  let h : Complex64^[n] ← inside Tensor.toHost r
  check (bitsC h.data.toArray == bitsC (xH.cmap fun z => z * c - star z / c).data.toArray)
    s!"C64 cmap n={n}: differs from the host"
  if h : 0 < n then
    have hn : n - 1 + 1 = n := by omega
    let x' : Complex64^[n - 1 + 1] := hn ▸ xH
    let (m, _) ← runCounted (inside Tensor.ofHost x') fun (x : (CL Complex64)^[n - 1 + 1]) =>
      x.cmapMax fun z => RCOps.cabs z
    let mD : Float64 ← inside OpenCLType.toHost m
    check (mD.toBits == (x'.cmapMax fun z => RCOps.cabs z).toBits) s!"C64 cmapMax cabs n={n}"
  IO.println s!"KernelMap: Complex64 n={n}: cmap (with /) and cmapMax cabs bit for bit"

/-- The hand-written map of `kmap.cl` of `f`, the tree by `compile_map`. -/
@[inline] def handMap32 {n : Nat} (f : CLFloat32 → CLFloat32) (x : (CL Float32)^[n]) {np : Nat}
    {k : MapExpr CLFloat32 1 np} {params : Fin np → CLFloat32} (hk : IsMap₁ k params f := by compile_map) :
    (CL Float32)^[n] :=
  CLKernel.HandWritten.tensorMap (e := 4) f k params hk x (Layout.id h(n)) (Layout.Lemmas.injective_id _)

/-- The hand-written map of `kcmap.cl`. -/
@[inline] def handCMap32 {n : Nat} (f : CLComplex32 → CLComplex32) (x : (CL Complex32)^[n]) {nr nc : Nat}
    {k : ComplexMapExpr CLFloat32 CLComplex32 1 nr nc} {rs : Fin nr → CLFloat32} {cs : Fin nc → CLComplex32}
    (hk : IsComplexMap₁ k rs cs f := by compile_map) : (CL Complex32)^[n] :=
  CLKernel.tensorCMap (R := Float32) (er := 4) (e := 8) f k rs cs hk x (Layout.id h(n)) (Layout.Lemmas.injective_id _)

/-- Maps with powers: special values first, then the values of `f32`. -/
def casePow (n : Nat) : IO Unit := do
  let sp := ScalarPow.specials32
  let xH : Float32^[n] := Tensor.ofFn fun i => sp.getD i.val (f32 i.val)
  let exact (label : String) (r : (CL Float32)^[n]) (d : OpenCL.Counters) (want : Float32^[n]) : IO Unit := do
    check (d == one) s!"F32 {label} n={n}: counters {repr d}"
    let bad := (Array.zipWith ScalarPow.same32 (← back32 r) want.data.toArray).filter (!·)
    check bad.isEmpty s!"F32 {label} n={n}: {bad.size} entries differ"
  for (src, m) in [("generated", true), ("hand-written", false)] do
    let (r, d) ← runCounted (toDev32 xH) fun x => if m then x.map fun v => v ^ 2 else handMap32 (fun v => v ^ 2) x
    exact s!"{src} v ^ 2" r d (xH.map fun v => v ^ 2)
    let (r, d) ← runCounted (toDev32 xH) fun x => if m then x.map fun v => v ^ 3 else handMap32 (fun v => v ^ 3) x
    exact s!"{src} v ^ 3" r d (xH.map fun v => v ^ 3)
    let (r, d) ← runCounted (toDev32 xH) fun x =>
      if m then x.map fun v => (v - 1) ^ 2 * v ^ 1 + v ^ 0 else handMap32 (fun v => (v - 1) ^ 2 * v ^ 1 + v ^ 0) x
    exact s!"{src} (v - 1) ^ 2 * v ^ 1 + v ^ 0" r d (xH.map fun v => (v - 1) ^ 2 * v ^ 1 + v ^ 0)
    let (r, d) ← runCounted (toDev32 xH) fun x => if m then x.map fun v => v ^ 5 else handMap32 (fun v => v ^ 5) x
    check (d == one) s!"F32 {src} v ^ 5 n={n}: counters {repr d}"
    let bad := (Array.zipWith (ScalarOps.acceptable 16) (xH.map fun v => v ^ 5).data.toArray (← back32 r)).filter (!·)
    check bad.isEmpty s!"F32 {src} v ^ 5 n={n}: {bad.size} entries out of tolerance"
  -- a power of the real sort of a complex map
  let zH : Complex32^[n] := Tensor.ofFn fun i => ⟨sp.getD i.val (f32 i.val), sp.getD (i.val / 2) (f32 (i.val + 7))⟩
  let want := (zH.cmap fun z => RCOps.make (RCOps.re z ^ 2) (RCOps.im z ^ 3)).data.toArray
  for (src, m) in [("generated", true), ("hand-written", false)] do
    let (r, d) ← runCounted (inside Tensor.ofHost zH) fun (x : (CL Complex32)^[n]) =>
      if m then x.cmap fun z => RCOps.make (RCOps.re z ^ 2) (RCOps.im z ^ 3)
      else handCMap32 (fun z => RCOps.make (RCOps.re z ^ 2) (RCOps.im z ^ 3)) x
    check (d == one) s!"C32 {src} re ^ 2, im ^ 3 n={n}: counters {repr d}"
    let h : Complex32^[n] ← inside Tensor.toHost r
    let bad := (Array.zipWith ScalarPow.sameC32 h.data.toArray want).filter (!·)
    check bad.isEmpty s!"C32 {src} re ^ 2, im ^ 3 n={n}: {bad.size} entries differ"
  IO.println s!"KernelMap: powers, Float32 and Complex32, n={n}: v ^ n for n ≤ 3 bit for bit \
    (NaN, ±∞, -0, over- and underflow in the data), \
    v ^ 5 within 16 ulp, re ^ 2 and im ^ 3 of a complex map bit for bit; generated and hand-written"

/-- The hand-written map of `kmap.cl` at `Float64`. -/
@[inline] def handMap64 {n : Nat} (f : CLFloat64 → CLFloat64) (x : (CL Float64)^[n]) {np : Nat}
    {k : MapExpr CLFloat64 1 np} {params : Fin np → CLFloat64} (hk : IsMap₁ k params f := by compile_map) :
    (CL Float64)^[n] :=
  CLKernel.HandWritten.tensorMap (e := 8) f k params hk x (Layout.id h(n)) (Layout.Lemmas.injective_id _)

/-- The hand-written map of `kcmap.cl` at `Complex64`. -/
@[inline] def handCMap64 {n : Nat} (f : CLComplex64 → CLComplex64) (x : (CL Complex64)^[n]) {nr nc : Nat}
    {k : ComplexMapExpr CLFloat64 CLComplex64 1 nr nc} {rs : Fin nr → CLFloat64} {cs : Fin nc → CLComplex64}
    (hk : IsComplexMap₁ k rs cs f := by compile_map) : (CL Complex64)^[n] :=
  CLKernel.tensorCMap (R := Float64) (er := 8) (e := 16) f k rs cs hk x (Layout.id h(n)) (Layout.Lemmas.injective_id _)

/-- `casePow` at `Float64` and `Complex64` (the device must have double precision). -/
def casePow64 (n : Nat) : IO Unit := do
  let sp := ScalarPow.specials64
  let xH : Float64^[n] := Tensor.ofFn fun i => sp.getD i.val (f64 i.val)
  let exact (label : String) (r : (CL Float64)^[n]) (d : OpenCL.Counters) (want : Float64^[n]) : IO Unit := do
    check (d == one) s!"F64 {label} n={n}: counters {repr d}"
    let bad := (Array.zipWith ScalarPow.same64 (← back64 r) want.data.toArray).filter (!·)
    check bad.isEmpty s!"F64 {label} n={n}: {bad.size} entries differ"
  for (src, m) in [("generated", true), ("hand-written", false)] do
    let (r, d) ← runCounted (toDev64 xH) fun x => if m then x.map fun v => v ^ 2 else handMap64 (fun v => v ^ 2) x
    exact s!"{src} v ^ 2" r d (xH.map fun v => v ^ 2)
    let (r, d) ← runCounted (toDev64 xH) fun x => if m then x.map fun v => v ^ 3 else handMap64 (fun v => v ^ 3) x
    exact s!"{src} v ^ 3" r d (xH.map fun v => v ^ 3)
    let (r, d) ← runCounted (toDev64 xH) fun x =>
      if m then x.map fun v => (v - 1) ^ 2 * v ^ 1 + v ^ 0 else handMap64 (fun v => (v - 1) ^ 2 * v ^ 1 + v ^ 0) x
    exact s!"{src} (v - 1) ^ 2 * v ^ 1 + v ^ 0" r d (xH.map fun v => (v - 1) ^ 2 * v ^ 1 + v ^ 0)
    let (r, d) ← runCounted (toDev64 xH) fun x => if m then x.map fun v => v ^ 5 else handMap64 (fun v => v ^ 5) x
    check (d == one) s!"F64 {src} v ^ 5 n={n}: counters {repr d}"
    let bad := (Array.zipWith (Scalar64.acceptable 16) (xH.map fun v => v ^ 5).data.toArray (← back64 r)).filter (!·)
    check bad.isEmpty s!"F64 {src} v ^ 5 n={n}: {bad.size} entries out of tolerance"
  -- a power of the real sort of a complex map
  let zH : Complex64^[n] := Tensor.ofFn fun i => ⟨sp.getD i.val (f64 i.val), sp.getD (i.val / 2) (f64 (i.val + 7))⟩
  let want := (zH.cmap fun z => RCOps.make (RCOps.re z ^ 2) (RCOps.im z ^ 3)).data.toArray
  for (src, m) in [("generated", true), ("hand-written", false)] do
    let (r, d) ← runCounted (inside Tensor.ofHost zH) fun (x : (CL Complex64)^[n]) =>
      if m then x.cmap fun z => RCOps.make (RCOps.re z ^ 2) (RCOps.im z ^ 3)
      else handCMap64 (fun z => RCOps.make (RCOps.re z ^ 2) (RCOps.im z ^ 3)) x
    check (d == one) s!"C64 {src} re ^ 2, im ^ 3 n={n}: counters {repr d}"
    let h : Complex64^[n] ← inside Tensor.toHost r
    let bad := (Array.zipWith ScalarPow.sameC64 h.data.toArray want).filter (!·)
    check bad.isEmpty s!"C64 {src} re ^ 2, im ^ 3 n={n}: {bad.size} entries differ"
  IO.println s!"KernelMap: powers, Float64 and Complex64, n={n}: v ^ n for n ≤ 3 bit for bit \
    (NaN, ±∞, -0, over- and underflow in the data), \
    v ^ 5 within 16 ulp, re ^ 2 and im ^ 3 of a complex map bit for bit; generated and hand-written"

def run : IO Unit := do
  for n in [1, 4096, 1000003] do casePow n
  for n in [1, 31, 4096, 1000003] do caseF32 n
  for n in [1, 4096, 100003] do casePow64 n
  for n in [1, 4096, 100003] do caseF64 n
  for n in [1, 31, 4096, 1000003] do caseC32 n
  for n in [1, 4096, 100003] do caseC64 n
  IO.println "OpenCLTests.KernelMap: ok"

end OpenCLTests.KernelMap
