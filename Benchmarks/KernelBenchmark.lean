/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLean.Kernel.Ring.TensorRingOps
import NumLeanOpenCL

/-!
# Benchmark: generated kernels against the hand-written kernels of this library

`lake exe kernelBenchmark [--quick]`: axpy, dot, sum, gemv and gemm on `(CL Float32)^[…]` and `(CL Float64)^[…]`,
each computed twice on the same device data:

* **hand-written**: NumLean's normal API on device tensors (`Axpy.axpy`, `inner`, `Tensor.sum`,
  `Tensor.matVecMul`, `Tensor.matMul`) with the hand-written structure `HandWritten.tensorRingOps` as the instance
  (a local instance in `main`: the instance of the library is the generated `deviceRingOps32`/`64` since
  2026-11-22), which runs the kernels of `opencl/ring.cl`, `reduce.cl`, `gemv.cl`, `gemm.cl`;
* **generated**: the kernels of NumLean's kernel language (`NumLean/Kernel/Lib/`, `Ops/`) through the driver of
  `NumLeanOpenCL/Kernel/` (the instance `KernelOps (CL K)`): `Ops.axpy` (the store kernel `axpyN`, in place),
  `Ops.dotByLanes` and `Ops.sumByLanes` (`dotLanesN8`, `sumLanesN8`: 256 lanes per group, then one group over the
  partial sums; one launch below `2 ^ 14` entries), the rows of `A x` by `gemvLanesN8` (one group of 256 lanes per
  row; the outputs it stores into are made by `Tensor.replicate 0`, one allocation and one fill launch, which is
  part of the time of the generated side) and the product by `Ops.gemmNewByBlocks` (one launch of the register-blocked
  `gemmRegB` with the tile for the size, the plain row-major operands read as they are, `alpha = 1` in the
  kernel, a fresh output that is not filled).

The generated gemv is launched on row-major operands directly, without the scaling by `alpha` of
`Ops.gemvNewByLanes`. See `docs/design/kernels.md`.

The element-wise maps and their reductions (`--maps`: these alone, `--complex`: the complex ones alone) have one side, the launches of NumLean's
`Tensor.map`, `zipWith` (in place), `mapMax`, `mapSum`, `softmax`: the hand-written ones were removed on 2026-12-16 (their
last numbers: `docs/performance/device.md`). A reduction is one work item in the order of its law; beside `mapSum` is
`(x.map f).sum`, the sum by lanes.

**Method.** `IO.monoNanosNow` around a trial: `reps` calls enqueued one after the other (axpy is threaded on its
output, so it runs in place; the others make a fresh result per call), then one blocking read of one element of
the last result. Time per call = trial / `reps`; the minimum over the trials is reported, in µs. `reps` is chosen
so that a trial takes about 50 ms. With the profiling queue (`OpenCL.enableProfiling`) the device time per call is
the sum of the kernels' execution times of the trial divided by `reps` (launch overhead, the time between kernels
and the read are not in it). The two sides must agree on a checksum of their last results to `1e-3` (relative):
the reductions add in different orders.
-/

open NumLean NumLean.Tensor NumLean.KernelLang

namespace KernelBenchmark

/-- `f a`, evaluated when the action runs, with `a` held by nothing else. -/
@[noinline] def inside {α β : Type} (f : α → β) (a : α) : IO β := do
  let r ← IO.mkRef (some a)
  let b ← r.modifyGet fun o => (o.map f, none)
  match b with
  | some b => return b
  | none => throw (IO.userError "kernelBenchmark: lost")

initialize failed : IO.Ref Bool ← IO.mkRef false

/-- The result of timing one side: µs per call (wall, device) and a checksum. -/
structure Timing where
  wall : Float
  device : Float
  check : Float

/-- Times `step` (which enqueues one call) with `sync` (which reads the last result and returns a checksum). -/
def timeIt (quick : Bool) (step : IO Unit) (sync : IO Float) : IO Timing := do
  -- build the kernels, and calibrate
  step
  let _ ← sync
  let t0 ← IO.monoNanosNow
  let mut n := 0
  while n < 4 || (n < 2000 && (← IO.monoNanosNow) - t0 < 20000000) do
    step
    n := n + 1
  let _ ← sync
  let per := ((← IO.monoNanosNow) - t0).toFloat / n.toFloat
  let reps := if quick then 3 else max 3 (min 2000 ((50000000.0 / per).toUInt64.toNat))
  let trials := if quick then 2 else 5
  let mut best : Timing := { wall := 1e30, device := 0, check := 0 }
  for _ in [0:trials] do
    let _ ← OpenCL.takeKernelTimes
    let t0 ← IO.monoNanosNow
    for _ in [0:reps] do step
    let c ← sync
    let t1 ← IO.monoNanosNow
    let dev := (← OpenCL.takeKernelTimes).foldl (fun acc k => acc + k.nanos) 0
    let wall := (t1 - t0).toFloat / 1000.0 / reps.toFloat
    if wall < best.wall then best := { wall := wall, device := dev.toFloat / 1000.0 / reps.toFloat, check := c }
  return best

def fmt (x : Float) : String :=
  if x ≥ 100 then toString x.round.toUInt64 else
    let s := toString ((x * 100).round / 100)
    -- keep two decimals
    match s.splitOn "." with
    | [a, b] => a ++ "." ++ (b.take 2).toString
    | _ => s

/-- One row of the table: both sides, their ratio, and the agreement of the checksums. -/
def row (name : String) (hand gen : Timing) : IO Unit := do
  let ok := (hand.check - gen.check).abs ≤ 1e-3 * (hand.check.abs + 1e-6)
  unless ok do
    failed.set true
    IO.eprintln s!"FAILED {name}: checksums {hand.check} (hand-written) and {gen.check} (generated)"
  IO.println s!"| {name} | {fmt hand.wall} | {fmt gen.wall} | {fmt (gen.wall / hand.wall)} | {fmt hand.device} | {fmt gen.device} | {fmt (gen.device / hand.device)} |"

def value (i : Nat) : Float := ((i * 17 + 13) % 1024).toUInt64.toFloat / 512.0 - 1.0

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
  [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
  [KernelOps KCL] [TensorRingOps (CLBuffer K) KCL]

/-- The element `i` of a device tensor on the host, as a `Float` (one sync). -/
def peek (toFloat : K → Float) {n : Nat} (x : KCL^[n]) (i : Nat) : Float :=
  if h : i < n then toFloat (OpenCLType.toHost x[(⟨i, h⟩ : Fin n)]) else 0

/-- `y := a x + y` by the generated store kernel, in place. -/
def genAxpy {n : Nat} (a : KCL) (x y : KCL^[n]) : KCL^[n] :=
  Ops.axpy a x (Layout.id h(n)) y (Layout.id h(n)) (Layout.Lemmas.injective_id _)

/-- The dot product by the generated lane kernels: the partial products of `reduceGroups n` groups, then their
sum (one launch for one group). -/
def genDot {n : Nat} (x y : KCL^[n]) : KCL^[1] :=
  Ops.dotByLanes (reduceGroups {} n) x (Layout.id h(n)) y (Layout.id h(n))

/-- The sum by the generated lane kernels. -/
def genSum {n : Nat} (x : KCL^[n]) : KCL^[1] :=
  Ops.sumByLanes (reduceGroups {} n) x (Layout.id h(n))

/-- The rows of `A x` for a row-major `m x m` matrix by the generated lane kernel `gemvLanesN8` (a group of 256 lanes
per row), into a filled tensor of zeros: `Ops.gemvNewByLanes` without `alpha`, by the lane kernel of the rows. -/
def genGemv {m : Nat} (A : KCL^[m * m]) (x : KCL^[m]) : KCL^[m] :=
  let amap : Layout (.prod h(m) h(m)) h(m * m) := (Layout.rowMajor h(m, m)).cast _ _
  (gemvLanesN8 (Layout.dims1 amap).length).run ((m : Int), Env.ints (Layout.ints1 amap) _)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [m] (Tensor.replicate 0)
    (Reduce.Lemmas.gemvN_independent 8 _ _ _ _ _ m m)

/-- The product of two row-major `m x m` matrices by the generated register-blocked kernel: `Ops.gemmNewByBlocks` with a
batch of one (`unitBatch`) and `alpha = one`; the operands are plain, so nothing is gathered. -/
def genGemm {m : Nat} (one : KCL) (A B : KCL^[m * m]) : KCL^[m * m] :=
  let l : Layout (.prod h(m) h(m)) h(m * m) := (Layout.rowMajor h(m, m)).cast _ _
  (Ops.gemmNewByBlocks one A l.unitBatch B l.unitBatch).reindex (by simp)

end

/-! ### The element-wise maps and their reductions -/

/-- The head of a table of operations with one side. -/
def mapsHead (title : String) : IO Unit := do
  IO.println s!"\n### {title}\n"
  IO.println "| operation | wall µs | device µs |"
  IO.println "|---|---|---|"

def mapsRow (label : String) (t : Timing) : IO Unit :=
  IO.println s!"| {label} | {fmt t.wall} | {fmt t.device} |"

/-- The maps and reductions at `Float32`; the maps are threaded on their output (in place). -/
def benchMaps32 (quick : Bool) : IO Unit := do
  mapsHead "maps and their reductions, Float32"
  for n in (if quick then [4096] else [4096, 100000, 1000000, 10000000]) do
    let xH : Float32^[n + 1] := Tensor.ofFn fun i => (value i.val).toFloat32
    let x : CLFloat32^[n + 1] := Tensor.ofHost xH
    let y : CLFloat32^[n + 1] := Tensor.ofHost (Tensor.ofFn fun i => (value (i.val + 7)).toFloat32 : Float32^[n + 1])
    let run (f : CLFloat32^[n + 1] → CLFloat32^[n + 1]) : IO Timing := do
      let r ← IO.mkRef (Tensor.ofHost xH : CLFloat32^[n + 1])
      timeIt quick (r.modify f) (do return peek Float32 (fun v => v.toFloat) (← r.get) (n / 2))
    mapsRow s!"map v·0.5+1 n={n}" (← run fun x => x.map fun v => v * 0.5 + 1.0)
    mapsRow s!"map poly n={n}" (← run fun x => x.map fun v => ((v * 0.5 - 1.0) * v + 2.0) * v / (v * v + 1.0))
    mapsRow s!"map v³·0.5+0.25 n={n}" (← run fun x => x.map fun v => v ^ 3 * 0.5 + 0.25)
    mapsRow s!"zip u·0.5+v n={n}" (← run fun x => x.zipWith (fun u v => u * 0.5 + v) y)
    -- one work item per reduction, up to a microsecond per entry: no larger rows
    if n ≤ 100000 then
      let red (f : CLFloat32^[n + 1] → CLFloat32) : IO Timing := do
        let r ← IO.mkRef (0 : CLFloat32)
        timeIt quick (do r.set (← inside f x)) (do return (← r.get).toHost.toFloat)
      mapsRow s!"maxEntry n={n}" (← red fun x => x.maxEntry)
      mapsRow s!"mapSum exp(v-c) n={n}" (← red fun x => x.mapSum fun v => ROps.exp (v - 0.25))
      mapsRow s!"(map exp(v-c)).sum n={n}" (← red fun x => (x.map fun v => ROps.exp (v - 0.25)).sum)
      mapsRow s!"softmax n={n}" (← run fun x => x.softmax)

/-- The maps and reductions at `Float64`. -/
def benchMaps64 (quick : Bool) : IO Unit := do
  mapsHead "maps and their reductions, Float64"
  for n in (if quick then [4096] else [4096, 100000, 1000000, 10000000]) do
    let xH : Float64^[n + 1] := Tensor.ofFn fun i => value i.val
    let x : CLFloat64^[n + 1] := Tensor.ofHost xH
    let y : CLFloat64^[n + 1] := Tensor.ofHost (Tensor.ofFn fun i => value (i.val + 7) : Float64^[n + 1])
    let run (f : CLFloat64^[n + 1] → CLFloat64^[n + 1]) : IO Timing := do
      let r ← IO.mkRef (Tensor.ofHost xH : CLFloat64^[n + 1])
      timeIt quick (r.modify f) (do return peek Float64 id (← r.get) (n / 2))
    mapsRow s!"map v·0.5+1 n={n}" (← run fun x => x.map fun v => v * 0.5 + 1.0)
    mapsRow s!"map poly n={n}" (← run fun x => x.map fun v => ((v * 0.5 - 1.0) * v + 2.0) * v / (v * v + 1.0))
    mapsRow s!"map v³·0.5+0.25 n={n}" (← run fun x => x.map fun v => v ^ 3 * 0.5 + 0.25)
    mapsRow s!"zip u·0.5+v n={n}" (← run fun x => x.zipWith (fun u v => u * 0.5 + v) y)
    -- one work item per reduction, up to a microsecond per entry: no larger rows
    if n ≤ 100000 then
      let red (f : CLFloat64^[n + 1] → CLFloat64) : IO Timing := do
        let r ← IO.mkRef (0 : CLFloat64)
        timeIt quick (do r.set (← inside f x)) (do return (← r.get).toHost)
      mapsRow s!"maxEntry n={n}" (← red fun x => x.maxEntry)
      mapsRow s!"mapSum exp(v-c) n={n}" (← red fun x => x.mapSum fun v => ROps.exp (v - 0.25))
      mapsRow s!"(map exp(v-c)).sum n={n}" (← red fun x => (x.map fun v => ROps.exp (v - 0.25)).sum)
      mapsRow s!"softmax n={n}" (← run fun x => x.softmax)

/-- The complex maps and reductions at `Complex32`. -/
def benchComplex32 (quick : Bool) : IO Unit := do
  mapsHead "complex maps and their reductions, Complex32"
  for n in (if quick then [4096] else [4096, 100000, 1000000, 10000000]) do
    let xH : Complex32^[n + 1] := Tensor.ofFn fun i => ⟨(value i.val).toFloat32, (value (i.val + 3)).toFloat32⟩
    let y : CLComplex32^[n + 1] :=
      Tensor.ofHost (Tensor.ofFn fun i => ⟨(value (i.val + 7)).toFloat32, (value (i.val + 5)).toFloat32⟩ : Complex32^[n + 1])
    let a : CLComplex32 := OpenCLType.toDevice (⟨0.5, -0.25⟩ : Complex32)
    let peekC (z : CLComplex32^[n + 1]) : Float := (Tensor.toHost (X := Complex32) z)[(⟨n / 2, by omega⟩ : Fin (n + 1))].re.toFloat
    let run (f : CLComplex32^[n + 1] → CLComplex32^[n + 1]) : IO Timing := do
      let r ← IO.mkRef (Tensor.ofHost xH : CLComplex32^[n + 1])
      timeIt quick (r.modify f) (do return peekC (← r.get))
    mapsRow s!"map a·z+c n={n}" (← run fun x => x.map fun z => a * z + 0.125)
    mapsRow s!"map 0.5/(z+2) n={n}" (← run fun x => x.map fun z => 0.5 / (z + 2))
    mapsRow s!"zip (u+v)·a n={n}" (← run fun x => x.zipWith (fun u v => (u + v) * a) y)
    let x : CLComplex32^[n + 1] := Tensor.ofHost xH
    -- one work item per reduction, microseconds per entry: the small row only (a queue of them at 10^5 was reset by the
    -- watchdog of an integrated GPU)
    if n ≤ 4096 then
      let red (f : CLComplex32^[n + 1] → CLFloat32) : IO Timing := do
        let r ← IO.mkRef (0 : CLFloat32)
        timeIt quick (do r.set (← inside f x)) (do return (← r.get).toHost.toFloat)
      mapsRow s!"mapMax cabs n={n}" (← red fun x => x.mapMax fun z => RCOps.cabs z)
      mapsRow s!"mapSum |z|² n={n}" (← red fun x => x.mapSum fun z => RCOps.re z * RCOps.re z + RCOps.im z * RCOps.im z)

/-- All rows at one precision. -/
def bench (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [KernelOps KCL] [TensorRingOps (CLBuffer K) KCL]
    (name : String) (ofFloat : Float → K) (toFloat : K → Float) (quick : Bool) (gemmSizes : List Nat) :
    IO Unit := do
  IO.println s!"\n### {name}\n"
  IO.println "| operation | hand-written wall µs | generated wall µs | ratio | hand-written device µs | generated device µs | ratio |"
  IO.println "|---|---|---|---|---|---|---|"
  let a : KCL := OpenCLType.toDevice (ofFloat 0.001)
  let one : KCL := OpenCLType.toDevice (ofFloat 1)
  for n in (if quick then [4096] else [4096, 1000000, 10000000]) do
    let xH : K^[n] := Tensor.ofFn fun i => ofFloat (value i.val)
    let x : KCL^[n] := Tensor.ofHost xH
    -- axpy, threaded on `y`; the two sides make different numbers of calls, so the checksum is one call from
    -- the same `y` (before 2026-11-23 it was the threaded `y`, which differed with the number of calls)
    let run (f : KCL^[n] → KCL^[n]) : IO Timing := do
      let yr ← IO.mkRef (Tensor.ofHost xH : KCL^[n])
      let t ← timeIt quick (yr.modify f) (do return peek K toFloat (← yr.get) (n / 2))
      let once ← inside f (Tensor.ofHost xH : KCL^[n])
      return { t with check := peek K toFloat once (n / 2) }
    row s!"axpy n={n}" (← run fun y => Axpy.axpy a x y) (← run fun y => genAxpy K a x y)
    -- dot and sum: a fresh result per call
    let y : KCL^[n] := Tensor.ofHost (Tensor.ofFn fun i => ofFloat (value (i.val + 7)) : K^[n])
    let run1 (f : KCL^[n] → KCL^[1]) : IO Timing := do
      let r ← IO.mkRef (Tensor.replicate 0 : KCL^[1])
      timeIt quick (do r.set (← inside f x)) (do return peek K toFloat (← r.get) 0)
    row s!"dot n={n}" (← run1 fun x => Tensor.replicate (inner KCL x y)) (← run1 fun x => genDot K x y)
    row s!"sum n={n}" (← run1 fun x => Tensor.replicate (Tensor.sum x)) (← run1 fun x => genSum K x)
  for m in (if quick then [64] else [64, 1000, 3162]) do
    let AH : K^[m * m] := Tensor.ofFn fun i => ofFloat (value i.val * 0.01)
    let A : KCL^[m * m] := Tensor.ofHost AH
    let A2 : KCL^[m, m] := A.reindex (by simp)
    let x : KCL^[m] := Tensor.ofHost (Tensor.ofFn fun i => ofFloat (value i.val) : K^[m])
    let run (f : KCL^[m] → KCL^[m]) : IO Timing := do
      let r ← IO.mkRef x
      timeIt quick (do r.set (← inside f x)) (do return peek K toFloat (← r.get) (m / 2))
    row s!"gemv {m}x{m}" (← run fun x => Tensor.matVecMul A2 x) (← run fun x => genGemv K A x)
  for m in gemmSizes do
    let AH : K^[m * m] := Tensor.ofFn fun i => ofFloat (value i.val * 0.01)
    let A : KCL^[m * m] := Tensor.ofHost AH
    let A2 : KCL^[m, m] := A.reindex (by simp)
    let run (f : KCL^[m * m] → KCL^[m * m]) : IO Timing := do
      let r ← IO.mkRef A
      timeIt quick (do r.set (← inside f A)) (do return peek K toFloat (← r.get) (m * m / 2 + m / 3))
    row s!"gemm {m}x{m}x{m}" (← run fun B => (Tensor.matMul A2 (B.reindex (J := Fin m × Fin m) (by simp))).reindex (by simp))
      (← run fun B => genGemm K one A B)
  -- what `ElemKernel.run` and `zeros` of NumLean's kernel ring pay today for their initial output
  for n in (if quick then [1000] else [1000, 100000]) do
    let t ← timeIt true (do let _ ← inside (fun (_ : Unit) => (Tensor.ofFn fun _ => 0 : KCL^[n])) ()) (pure 0)
    let t' ← timeIt true (do let _ ← inside (fun (_ : Unit) => (Tensor.replicate 0 : KCL^[n])) ()) (pure 0)
    IO.println s!"| zeros n={n}: `Tensor.ofFn fun _ => 0` against `Tensor.replicate 0` | {fmt t.wall} | {fmt t'.wall} | | | | |"

def main (args : List String) : IO UInt32 := do
  let quick := args.contains "--quick"
  OpenCL.enableProfiling
  IO.println s!"{← OpenCL.deviceInfo}"
  if args.contains "--complex" then
    benchComplex32 quick
    return if ← failed.get then 1 else 0
  -- the hand-written side: the hand-written structure, not the instance of the library (the generated kernels)
  letI : TensorRingOps (CLBuffer Float32) CLFloat32 := HandWritten.tensorRingOps
  letI : TensorRingOps (CLBuffer Float64) CLFloat64 := HandWritten.tensorRingOps
  benchMaps32 quick
  if ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1 then benchMaps64 quick
  benchComplex32 quick
  if args.contains "--maps" then return if ← failed.get then 1 else 0
  bench Float32 "Float32" (fun x => x.toFloat32) (fun x => x.toFloat) quick (if quick then [256] else [256, 1024, 2048])
  if ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1 then
    bench Float64 "Float64" (fun x => x) (fun x => x) quick (if quick then [256] else [256, 1024])
  return if ← failed.get then 1 else 0

end KernelBenchmark

def main (args : List String) : IO UInt32 := KernelBenchmark.main args
