/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL

/-!
# Benchmark: the `TensorType` of the device scalars, kernels of NumLean's language against the hand-written kernels

`lake exe copyBenchmark [--quick]`: `copySlice`, `copySliceSelf`, `swapSliceSelf` and `copyGather` through
`TensorType.*` on `(CL K)^[…]` for `K = Float32, Complex32` (and `Float64`, `Complex64` with `fp64`), each computed by
the two instances on the same device data:

* **hand-written**: `handWrittenTensorType` (`HandWritten/TensorType.lean`), the kernels of `opencl/layout.cl`;
* **language**: the instances of the library (`Kernel/Copy.lean`): `copySlice` one launch of `updN .set`
  (`cupdN .set` on pairs for complex scalars), `copySliceSelf` one launch of `copySelfN` (`ccopySelfN`),
  `swapSliceSelf` a filled buffer for one slice, `copySliceSelf`, the buffer into the other slice (a fill and three
  launches), `copyGather` one launch of `lookupK`.

The cases on `n` entries: `copySlice` from the even entries of a buffer of `2 n` into a buffer of `n`
(`strided1D 0 2`, `contiguous1D 0`); `copySliceSelf` and `swapSliceSelf` between the two halves of a buffer of
`2 n`; `copyGather` of `n` blocks of `1` entry (and `n / 16` blocks of `16`) from a source of `n` entries by a table of
pseudo-random blocks (uploaded at every call by both sides).

**Method.** As `Benchmarks/KernelBenchmark.lean`: `reps` calls enqueued one after the other (the updates threaded on
their result, so they run in place), one blocking read of one element of the last result; time per call = trial /
`reps`, the minimum over the trials, in µs; with the profiling queue the device time is the sum of the kernels'
execution times divided by `reps`. The two sides must agree on the element read back, bit for bit (for the swap,
which the two sides run a different number of times, on the exclusive or of the two entries it exchanges).
-/

open NumLean NumLean.Tensor

namespace CopyBenchmark

initialize failed : IO.Ref Bool ← IO.mkRef false

/-- `f a`, evaluated when the action runs (so that a call is not shared between the repetitions). -/
@[noinline] def inside {α β : Type} (f : α → β) (a : α) : IO β := do
  let r ← IO.mkRef a
  return f (← r.get)

/-- The result of timing one side: µs per call (wall, device) and the bits of the element read back. -/
structure Timing where
  wall : Float
  device : Float
  check : UInt64

/-- Times `step` (which enqueues one call) with `sync` (which reads one element of the last result). -/
def timeIt (quick : Bool) (step : IO Unit) (sync : IO UInt64) : IO Timing := do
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
    match s.splitOn "." with
    | [a, b] => a ++ "." ++ (b.take 2).toString
    | _ => s

/-- One row of the table: both sides, their ratio, and the agreement of the element read back. -/
def row (name : String) (hand gen : Timing) : IO Unit := do
  unless hand.check == gen.check do
    failed.set true
    IO.eprintln s!"FAILED {name}: the two sides read back different bits"
  IO.println s!"| {name} | {fmt hand.wall} | {fmt gen.wall} | {fmt (gen.wall / hand.wall)} | {fmt hand.device} | {fmt gen.device} | {fmt (gen.device / hand.device)} |"

/-- The two halves of `[0, 2 n)` are disjoint. -/
theorem disjoint_halves (n : Nat) :
    Disjoint (Layout.contiguous1D (len := n) (n := 2 * n) 0 (by omega)).range
      (Layout.contiguous1D (len := n) (n := 2 * n) n (by omega)).range := by
  apply FinHTupleMap.Lemmas.disjoint_range_of_eval_ne
  rintro ⟨i, hi⟩ ⟨j, hj⟩
  cases i with | leaf i =>
  cases j with | leaf j =>
  simp at hi hj
  simp [FinHTupleMap.Lemmas.eval_contiguous1D]
  omega

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]

/-- The bits of the element `i` of a device tensor (one sync). -/
def peek (bits : K → UInt64) {n : Nat} (x : KCL^[n]) (i : Nat) : UInt64 :=
  if h : i < n then bits (OpenCLType.toHost x[(⟨i, h⟩ : Fin n)]) else 0

/-- The four operations on `n` entries by the instance of `TensorType (CLBuffer K)` given, timed. -/
def side [tt : TensorType (CLBuffer K) (K := KCL)] (quick : Bool) (bits : K → UInt64) (gen : Nat → K) (n : Nat) :
    IO (Timing × Timing × Timing × Timing × Timing) := do
  let srcH : K^[2 * n] := Tensor.ofFn fun i => gen i.val
  let dstH : K^[n] := Tensor.ofFn fun i => gen (i.val + 3)
  let src : KCL^[2 * n] := Tensor.ofHost srcH
  -- `copySlice`: the even entries of `src` into `dst`
  let ev : Layout h(n) h(2 * n) := FinHTupleMap.strided1D 0 2 ⟨by omega, by omega⟩
  let ct : Layout h(n) h(n) := Layout.contiguous1D 0 (by omega)
  let rd ← IO.mkRef (Tensor.ofHost dstH : KCL^[n])
  let tCopy ← timeIt quick (rd.modify fun d => TensorType.copySlice (Ks := CLBuffer K) src ev d ct
      (FinHTupleMap.Lemmas.injective_contiguous1D _ _))
    (do return peek bits (← rd.get) (n / 2))
  -- `copySliceSelf`, `swapSliceSelf`: the two halves
  let lo : Layout h(n) h(2 * n) := Layout.contiguous1D 0 (by omega)
  let hi : Layout h(n) h(2 * n) := Layout.contiguous1D n (by omega)
  let hlo : lo.Injective := FinHTupleMap.Lemmas.injective_contiguous1D _ _
  let hhi : hi.Injective := FinHTupleMap.Lemmas.injective_contiguous1D _ _
  let s ← IO.mkRef (Tensor.ofHost srcH : KCL^[2 * n])
  let tSelf ← timeIt quick (s.modify fun d => TensorType.copySliceSelf (Ks := CLBuffer K) d lo hi hhi
      (disjoint_halves n))
    (do return peek bits (← s.get) (n + n / 2))
  let s ← IO.mkRef (Tensor.ofHost srcH : KCL^[2 * n])
  let tSwap ← timeIt quick (s.modify fun d => TensorType.swapSliceSelf (Ks := CLBuffer K) d lo hi hlo hhi
      (disjoint_halves n))
    -- a swap is an involution and the sides run different numbers of calls: a checksum symmetric in the halves
    (do let d ← s.get; return peek bits d (n / 2) ^^^ peek bits d (n + n / 2))
  -- `copyGather`: `n` blocks of 1, `n / 16` blocks of 16, from the first `n` entries
  let some t1 := IndexArray.ofFn? n fun (i : Fin n) => (i.val * 7919 + 13) % n
    | throw (IO.userError "copyBenchmark: table")
  let some map1 := LookupMap.mk? n t1 | throw (IO.userError "copyBenchmark: table")
  let m16 := n / 16
  let some t16 := IndexArray.ofFn? m16 fun (i : Fin m16) => (i.val * 7919 + 13) % m16
    | throw (IO.userError "copyBenchmark: table")
  let some map16 := LookupMap.mk? m16 t16 | throw (IO.userError "copyBenchmark: table")
  let src1 : KCL^[n * 1] := Tensor.ofHost (Tensor.ofFn fun i => gen i.val : K^[n * 1])
  let src16 : KCL^[m16 * 16] := Tensor.ofHost (Tensor.ofFn fun i => gen i.val : K^[m16 * 16])
  let g1 ← IO.mkRef src1
  let tG1 ← timeIt quick (do g1.set (← inside (fun x => TensorType.copyGather (Ks := CLBuffer K) (width := 1) x map1) src1))
    (do return peek bits (← g1.get) (n / 2))
  let g16 ← IO.mkRef src16
  let tG16 ← timeIt quick (do g16.set (← inside (fun x => TensorType.copyGather (Ks := CLBuffer K) (width := 16) x map16) src16))
    (do return peek bits (← g16.get) (m16 * 8))
  return (tCopy, tSelf, tSwap, tG1, tG16)

/-- The table of one scalar type. -/
def bench (label : String) (quick : Bool) (bits : K → UInt64) (gen : Nat → K)
    (inst : TensorType (CLBuffer K) (K := KCL)) (hand : TensorType (CLBuffer K) (K := KCL)) : IO Unit := do
  IO.println s!"\n### {label}\n"
  IO.println "| operation | hand-written wall µs | language wall µs | ratio | hand-written device µs | language device µs | ratio |"
  IO.println "|---|---|---|---|---|---|---|"
  for n in (if quick then [1024] else [1000, 10000, 100000, 1000000, 10000000]) do
    let (hc, hs, hw, hg1, hg16) ← side (tt := hand) quick bits gen n
    let (lc, ls, lw, lg1, lg16) ← side (tt := inst) quick bits gen n
    row s!"copySlice stride 2 n={n}" hc lc
    row s!"copySliceSelf halves n={n}" hs ls
    row s!"swapSliceSelf halves n={n}" hw lw
    row s!"copyGather w=1 m={n}" hg1 lg1
    row s!"copyGather w=16 m={n / 16}" hg16 lg16

end

def main (args : List String) : IO UInt32 := do
  let quick := args.contains "--quick"
  OpenCL.enableProfiling
  IO.println s!"{← OpenCL.deviceInfo}"
  bench (KCL := CLFloat32) "Float32" quick (fun x => x.toBits.toUInt64) (fun i => (i % 1000).toFloat32 * 0.25)
    inferInstance handWrittenTensorType
  bench (KCL := CLComplex32) "Complex32" quick (fun z => z.re.toBits.toUInt64 * 4294967296 + z.im.toBits.toUInt64)
    (fun i => ⟨(i % 1000).toFloat32 * 0.25, (i % 7).toFloat32⟩) inferInstance handWrittenTensorType
  if ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1 then
    bench (KCL := CLFloat64) "Float64" quick (fun x => x.toBits) (fun i => (i % 1000).toFloat * 0.25)
      inferInstance handWrittenTensorType
  return if ← failed.get then 1 else 0

end CopyBenchmark

def main (args : List String) : IO UInt32 := CopyBenchmark.main args
