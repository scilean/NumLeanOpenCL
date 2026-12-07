/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLean.Kernel.Ring.TensorRingOps
import NumLeanOpenCL

/-!
# Benchmark of the tensor algebra on the device: axpy, scal, dot, sum, gemv, ger, gemm

`lake exe ringBenchmark [--quick] [--only <scalar>] [--sides <names>] [--ops <names>] [--sizes <sizes>]
[--trial-ms <ms>] [--max-call-ms <ms>] [--deadline-s <s>] [--micro]`: the seven operations of `TensorRingOps`
that BLAS has, on device tensors of `CL Float32`, `CL Float64`, `CL Complex32` and `CL Complex64`, over sizes
(vectors `10^3 … 10^7`, matrices `64 … 4096`), for the implementations of `TensorRingOps (CLBuffer K) (CL K)` of
this library (the *sides*):

* `hand`: the hand-written kernels, kept as a reference for optimisation (`HandWritten.tensorRingOps`). With
  `NUMLEAN_OPENCL_FMA=1` its reductions fuse (`docs/performance/device.md` calls that run `handfma`);
* `gen`: the generated kernels, the instances of the library: `deviceRingOps32/64` (`tensorRingOpsByLanes`) for
  the real scalars, `deviceCxLanes32/64` (`Cx.tensorRingOpsLanes`, `true` for `Complex64`) for the complex ones;
* `built` (only with `--sides built`, `Float32`, the vector rows): `gen` with `tensorAxpy` launched by the
  kernel object built once (`updN.built .axpy`), to measure what the kernel object built per launch costs.

`--micro` prints the host time of the parts of one generated launch of `Ops.axpy` (the normalised axes and the
parameters, the plan, the decisions, the source and the arguments).

Every operation is the method of the class with row-major layouts, as NumLean's API calls it (`Axpy.axpy`,
`a • x`, `inner`, `Tensor.sum`, `Tensor.matVecMul`, `Tensor.outer`-like `tensorGer`, `Tensor.matMul`):

| row | call |
|---|---|
| axpy | `tensorAxpy a x id y id`, threaded on `y` (in place) |
| scal | `tensorScal a x id`, threaded on `x` (in place) |
| dot | `tensorDot x id y id`: a pending device scalar |
| sum | `tensorSum x id`: a pending device scalar |
| gemv | `tensorGemvNew false α A rowMajor x id`: a fresh `y` |
| ger | `tensorGer α x id y id A rowMajor`, threaded on `A` (in place) |
| gemm | `tensorGemmNew false false α A rowMajor B rowMajor` (a batch of one): a fresh `C` |

**Method.** `IO.monoNanosNow` around a trial: `reps` calls enqueued one after the other, then one blocking read
of one value of the last result. Time per call = trial / `reps`; the minimum over the trials is reported, in µs
(`wall`). `reps` is chosen so that a trial takes about 50 ms (`--trial-ms`); an operation whose one call takes
more than 0.3 s is timed by single calls (two above 0.3 s, one above 3 s). With the profiling queue the device time
per call (`dev`) is the sum of the execution times of the kernels of the trial divided by `reps` (launch overhead,
the time between kernels and the read are not in it).

**Time budget** (`Benchmarks/Tuning/collect.sh`): `--max-call-ms <ms>` stops a series (one scalar, side and
operation) from growing at the first size whose call the last measured size predicts longer than `<ms>` (by its time
per unit of work: entries, `n ^ 2`, `n ^ 3`); `--deadline-s <s>` cuts every row after `<s>` seconds of the process.
A cut row is printed as `SKIPPED <scalar> <op> <size> <side> <reason>` (`call-cap(…)` or `budget`) and makes no
tensors.

The output is one line per measurement, `RESULT <scalar> <op> <size> <side> <wall µs> <device µs> <checksum>`;
`Benchmarks/ring_table.py` makes the tables of `docs/performance/device.md` from it and from the output of
the cuBLAS harness (`Benchmarks/cublas/`).
-/

open NumLean NumLean.Tensor NumLean.KernelLang

namespace RingBenchmark

/-- `f a`, evaluated when the action runs, with `a` held by nothing else. -/
@[noinline] def inside {α β : Type} (f : α → β) (a : α) : IO β := do
  let r ← IO.mkRef (some a)
  let b ← r.modifyGet fun o => (o.map f, none)
  match b with
  | some b => return b
  | none => throw (IO.userError "ringBenchmark: lost")

/-- The operations and the sizes to run (`--ops`, `--sizes`): empty for all. -/
initialize opsFilter : IO.Ref (List String) ← IO.mkRef []
initialize sizesFilter : IO.Ref (List Nat) ← IO.mkRef []
/-- The length of a trial in ms (`--trial-ms`). -/
initialize trialMs : IO.Ref Nat ← IO.mkRef 50

/-- Whether the operation `op` at the size `n` is to run. -/
def wanted (op : String) (n : Nat) : IO Bool := do
  let ops ← opsFilter.get
  let ns ← sizesFilter.get
  return (ops.isEmpty || ops.contains op) && (ns.isEmpty || ns.contains n)

/-- The cap on the predicted time of one call in µs (`--max-call-ms`; `0`: none). -/
initialize maxCallUs : IO.Ref Float ← IO.mkRef 0
/-- The time this process may measure, in ns from its start (`--deadline-s`; `0`: none). -/
initialize deadlineNs : IO.Ref Nat ← IO.mkRef 0
/-- The start of the process (`IO.monoNanosNow`). -/
initialize startNs : IO.Ref Nat ← IO.mkRef 0
/-- The last time per unit of work of every series (`scalar side op`), in µs: the prediction of the next size. -/
initialize estRef : IO.Ref (List (String × Float)) ← IO.mkRef []

/-- The work of a call of `op` at the size `n`: the entries of a vector, `n ^ 2` for `gemv` and `ger`, `n ^ 3`
for `gemm`. -/
def workOf (op : String) (n : Nat) : Float :=
  if op == "gemm" then n.toFloat * n.toFloat * n.toFloat
  else if op == "gemv" || op == "ger" then n.toFloat * n.toFloat
  else n.toFloat

/-- **Whether a row runs**: it is `wanted`, and the time budget does not cut it. A row is cut when the process is
past its deadline (`budget`), or when the last measured size of its series (`scalar side op`) predicts, by the
time per unit of work, a call longer than the cap (`call-cap`); it is printed as
`SKIPPED <scalar> <op> <size> <side> <reason>`, so that the tables of a slow device have the same rows as those of
a fast one, marked. Sizes grow, so a series stops growing at its first cut by the cap. -/
def runs (scalar side op : String) (n : Nat) : IO Bool := do
  unless ← wanted op n do return false
  let skip (why : String) : IO Bool := do
    IO.println s!"SKIPPED {scalar} {op} {n} {side} {why}"
    (← IO.getStdout).flush
    return false
  let dl ← deadlineNs.get
  if dl > 0 && (← IO.monoNanosNow) - (← startNs.get) > dl then return ← skip "budget"
  let cap ← maxCallUs.get
  if cap > 0 then
    if let some e := (← estRef.get).lookup s!"{scalar} {side} {op}" then
      let p := e * workOf op n
      if p > cap then return ← skip s!"call-cap(predicted-{(p / 1000).toUInt64}ms>{(cap / 1000).toUInt64}ms)"
  return true

/-- The result of timing: µs per call (wall, device) and a checksum. -/
structure Timing where
  wall : Float
  device : Float
  check : Float

/-- Times `step` (which enqueues one call) with `sync` (which reads the last result and returns a checksum). -/
def timeIt (quick : Bool) (step : IO Unit) (sync : IO Float) : IO Timing := do
  -- build the kernels
  step
  let _ ← sync
  -- one call, synchronised: an operation that is slow is timed by single calls
  let _ ← OpenCL.takeKernelTimes
  let t0 ← IO.monoNanosNow
  step
  let c ← sync
  let one := ((← IO.monoNanosNow) - t0).toFloat / 1000.0
  let dev1 := (← OpenCL.takeKernelTimes).foldl (fun acc k => acc + k.nanos) 0
  if one > 300000.0 then
    let mut best : Timing := { wall := one, device := dev1.toFloat / 1000.0, check := c }
    if one < 3000000.0 && !quick then
      let t0 ← IO.monoNanosNow
      step
      let c ← sync
      let w := ((← IO.monoNanosNow) - t0).toFloat / 1000.0
      let d := (← OpenCL.takeKernelTimes).foldl (fun acc k => acc + k.nanos) 0
      if w < best.wall then best := { wall := w, device := d.toFloat / 1000.0, check := c }
    return best
  -- calibrate
  let t0 ← IO.monoNanosNow
  let mut n := 0
  while n < 4 || (n < 2000 && (← IO.monoNanosNow) - t0 < 20000000) do
    step
    n := n + 1
  let _ ← sync
  let per := ((← IO.monoNanosNow) - t0).toFloat / n.toFloat
  let ms ← trialMs.get
  let reps := if quick then 3 else max 3 (min (40 * ms) ((ms.toFloat * 1000000.0 / per).toUInt64.toNat))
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

def value (i : Nat) : Float := ((i * 17 + 13) % 1024).toUInt64.toFloat / 512.0 - 1.0

/-- A host scalar of the benchmark. -/
structure Scalar (K : Type) where
  name : String
  /-- The scalar with the real part `x` and, for a complex scalar, the imaginary part `y`. -/
  make : Float → Float → K
  /-- A checksum of a value. -/
  toFloat : K → Float

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps KCL] [Star KCL]

/-- The element `i` of a device tensor on the host (one sync). -/
def peek (S : Scalar K) {n : Nat} (x : KCL^[n]) (i : Nat) : Float :=
  if h : i < n then S.toFloat (OpenCLType.toHost x[(⟨i, h⟩ : Fin n)]) else 0

/-- A device vector of `n` deterministic values. -/
def vec (S : Scalar K) (n seed : Nat) (scale : Float := 1) : KCL^[n] :=
  Tensor.ofHost (Tensor.ofFn fun i => S.make (value (i.val + seed) * scale) (value (i.val * 3 + seed + 5) * scale) : K^[n])

/-- One measurement, printed. -/
def report (S : Scalar K) (op : String) (size : Nat) (side : String) (t : Timing) : IO Unit := do
  IO.println s!"RESULT {S.name} {op} {size} {side} {t.wall} {t.device} {t.check}"
  (← IO.getStdout).flush
  estRef.modify ((s!"{S.name} {side} {op}", t.wall / workOf op size) :: ·)

/-- All rows of one implementation `T` of the tensor algebra at one scalar. -/
def bench (S : Scalar K) (side : String) (T : TensorRingOps (CLBuffer K) KCL) (quick : Bool)
    (vecSizes matSizes gemmSizes : List Nat) : IO Unit := do
  let a : KCL := OpenCLType.toDevice (S.make 0.001 0.0005)
  let s1 : KCL := OpenCLType.toDevice (S.make 0.9999 0.0001)
  -- which rows run is decided before their tensors are made (a cut row allocates nothing)
  for n in vecSizes do
    let doAxpy ← runs S.name side "axpy" n
    let doScal ← runs S.name side "scal" n
    let doDot ← runs S.name side "dot" n
    let doSum ← runs S.name side "sum" n
    unless doAxpy || doScal || doDot || doSum do continue
    let x : KCL^[n] := vec S n 0
    let id := Layout.id h(n)
    let hid : id.Injective := Layout.Lemmas.injective_id _
    -- axpy and scal, threaded on the vector they update
    if doAxpy then
      let yr ← IO.mkRef (vec S n 7 : KCL^[n])
      report S "axpy" n side (← timeIt quick (yr.modify fun y => T.tensorAxpy a x id y id hid)
        (do return peek S (← yr.get) (n / 2)))
    if doScal then
      let xr ← IO.mkRef (vec S n 3 : KCL^[n])
      report S "scal" n side (← timeIt quick (xr.modify fun y => T.tensorScal s1 y id hid)
        (do return peek S (← xr.get) (n / 2)))
    -- dot and sum: a device scalar per call
    let y : KCL^[n] := vec S n 7
    let r ← IO.mkRef (OpenCLType.toDevice (S.make 0 0) : KCL)
    if doDot then report S "dot" n side (← timeIt quick (do r.set (← inside (fun x => T.tensorDot x id y id) x))
      (do return S.toFloat (OpenCLType.toHost (← r.get))))
    if doSum then report S "sum" n side (← timeIt quick (do r.set (← inside (fun x => T.tensorSum x id) x))
      (do return S.toFloat (OpenCLType.toHost (← r.get))))
  for m in matSizes do
    let doGemv ← runs S.name side "gemv" m
    let doGer ← runs S.name side "ger" m
    unless doGemv || doGer do continue
    let rows : Shape .leaf := h(m)
    let an := (rows.prod rows).numel
    let amap : Layout (rows.prod rows) h(an) := Layout.rowMajor _
    let hamap : amap.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
    let x : KCL^[m] := vec S m 1
    let y : KCL^[m] := vec S m 2
    let id := Layout.id h(m)
    if doGemv then
      let A : KCL^[an] := vec S an 0 0.01
      let r ← IO.mkRef (vec S rows.numel 0 : KCL^[rows.numel])
      report S "gemv" m side (← timeIt quick
        (do r.set (← inside (fun x => T.tensorGemvNew false s1 A amap x id) x))
        (do return peek S (← r.get) (m / 2)))
    if doGer then
      let Ar ← IO.mkRef (vec S an 0 0.01 : KCL^[an])
      let alpha : KCL := OpenCLType.toDevice (S.make 0.000001 0.0000005)
      report S "ger" m side (← timeIt quick (Ar.modify fun A => T.tensorGer alpha x id y id A amap hamap)
        (do return peek S (← Ar.get) (an / 2 + m / 3)))
  for m in gemmSizes do
    unless ← runs S.name side "gemm" m do continue
    let bs : Shape .leaf := h(1)
    let rows : Shape .leaf := h(m)
    let an := (bs.prod (rows.prod rows)).numel
    let amap : Layout (bs.prod (rows.prod rows)) h(an) := Layout.rowMajor _
    let A : KCL^[an] := vec S an 0 0.01
    let B : KCL^[an] := vec S an 11 0.01
    -- the product is kept by a reference to one entry of it only (a matrix of 4096 x 4096 per call otherwise)
    let cn := (bs.prod (rows.prod rows)).numel
    let Cr ← IO.mkRef (vec S cn 0 : KCL^[cn])
    report S "gemm" m side (← timeIt quick
      (do Cr.set (← inside (fun B => T.tensorGemmNew false false s1 A amap B amap) B))
      (do return peek S (← Cr.get) (cn / 2 + m / 3)))

end

/-- `--gemm-tiles`: the product of row-major `m x m` matrices by one launch of each tile of `Ops.gemmNewByBlocks`
(`Ops.gemmRunD`, the aligned loads when `m` is a multiple of `4`), with the exact loads where the launch allows
them (for blocks of `128` and `64` the pipelined product `gemmPipe`) and without, to choose the tile by the size
(`Ops.gemmTileD`; rows `RESULT <scalar> gemm<size>[x] <m> gen …`, `x`: the exact loads). -/
def gemmTiles {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL] [CLScalar K (CL K)]
    [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)]
    {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps (CL K) Rt] [KernelOps (CL K)] (S : Scalar K) (one : CL K) (quick : Bool) (sizes : List Nat) : IO Unit := do
  for m in sizes do
    let A : (CL K)^[m * m] := Tensor.ofHost (Tensor.ofFn fun i => S.make (value i.val * 0.01) 0 : K^[m * m])
    let B : (CL K)^[m * m] := Tensor.ofHost (Tensor.ofFn fun i => S.make (value (i.val + 11) * 0.01) 0 : K^[m * m])
    for t in [Ops.GemmTileD.t128, .t64, .t32, .t16] do
     for ex in [true, false] do
      let Cr ← IO.mkRef (A : (CL K)^[m * m])
      let run (A B : (CL K)^[m * m]) : (CL K)^[m * m] :=
        if h : m % 4 = 0 then Ops.gemmRunD t true m m m 1 (fun _ => ⟨h, h⟩) one (AnyBuf.ofTensor A) (AnyBuf.ofTensor B) _ ex
        else Ops.gemmRunD t false m m m 1 (fun h => absurd h Bool.false_ne_true) one (AnyBuf.ofTensor A)
          (AnyBuf.ofTensor B) _ ex
      if ← wanted "gemm" m then
        let tm ← timeIt quick (do Cr.set (← inside (fun B => run A B) B))
          (do
            let c ← Cr.get
            return if h : m * m / 2 < m * m then S.toFloat (OpenCLType.toHost c[(⟨m * m / 2, h⟩ : Fin (m * m))]) else 0)
        IO.println s!"RESULT {S.name} gemm{t.size}{if ex then "x" else ""} {m} gen {tm.wall} {tm.device} {tm.check}"


def f32 : Scalar Float32 := ⟨"Float32", fun x _ => x.toFloat32, fun x => x.toFloat⟩
def f64 : Scalar Float64 := ⟨"Float64", fun x _ => x, fun x => x⟩
def c32 : Scalar Complex32 := ⟨"Complex32", fun x y => ⟨x.toFloat32, y.toFloat32⟩, fun z => z.re.toFloat + 0.5 * z.im.toFloat⟩
def c64 : Scalar Complex64 := ⟨"Complex64", fun x y => ⟨x, y⟩, fun z => z.re + 0.5 * z.im⟩

/-- The sizes of a run. -/
structure Sizes where
  vecs : List Nat
  mats : List Nat
  gemm : List Nat

def sizes (quick : Bool) (gemmMax : Nat) : Sizes :=
  if quick then ⟨[1000, 100000], [64, 512], [64, 256]⟩
  else ⟨[1000, 10000, 100000, 1000000, 10000000], [64, 128, 256, 512, 1024, 2048, 4096],
    [64, 128, 256, 512, 1024, 2048, 4096].filter (· ≤ gemmMax)⟩

end RingBenchmark


/-! ### The side `built` and the parts of a launch (`--micro`) -/

section Diagnostics
open NumLean.KernelLang.Ops
variable {q : Rank} {shape : Shape q}
variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- `Ops.axpy` with the kernel object built once (`updN.built .axpy`): the same launch by definition. -/
def axpyRW {n m : Nat} (a : R) (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m]) (ymap : Layout shape h(m))
    (hymap : ymap.Injective) : R^[m] :=
  (updN .axpy (Layout.grid2 xmap ymap).dims.length).runInPlace
    (a, Env.ints (Layout.ints2 xmap ymap) _)
    (AnyBuf.ofTensor ys, (AnyBuf.ofTensor xs, ())) (Layout.grid2 xmap ymap) .here
    (Update.Lemmas.updN_independent .axpy _ a _ _ _ _ m (Layout.Lemmas.posN_ints2_y_inj xmap ymap hymap))
    (Update.Lemmas.updN_inPlace .axpy _ a _ _ _ _ m)
    (K := updN.built .axpy (Layout.grid2 xmap ymap).dims.length)

/-- `tensorRingOpsByLanes` with `tensorAxpy` launched by the kernel object built once. -/
@[instance_reducible] def built : TensorRingOps Rs R :=
  { (tensorRingOpsByLanes : TensorRingOps Rs R) with
    tensorAxpy := fun a xs xmap ys ymap h => axpyRW a xs xmap ys ymap h }


/-- A value the compiler cannot see through. -/
@[noinline] def blackBox {α : Type} (a : α) : IO α := pure a

/-- The host time of the parts of one launch of `Ops.axpy` on device tensors (rank 1, `n = 1000`, `Float32`),
µs per repetition: the driver's own functions, called without the launch. -/
unsafe def microImpl : IO Unit := do
  let n := 1000
  let x : CLFloat32^[n] := RingBenchmark.vec RingBenchmark.f32 n 0
  let y : CLFloat32^[n] := RingBenchmark.vec RingBenchmark.f32 n 1
  let a : CLFloat32 := OpenCLType.toDevice (0.5 : Float32)
  let xmap := Layout.id h(n)
  let N := 200000
  let time (name : String) (f : Nat → IO Nat) : IO Unit := do
    let t0 ← IO.monoNanosNow
    let mut acc := 0
    for i in [0:N] do acc := acc + (← f i)
    let t1 ← IO.monoNanosNow
    IO.println s!"MICRO {name}: {(t1 - t0).toFloat / N.toFloat / 1000.0} us (acc {acc})"
  time "grid+ints" fun i => do
    let m ← blackBox xmap
    let g := Layout.grid2 m m
    let e : Env CLFloat32 (updN .axpy g.dims.length).sig.params := (a, Env.ints (Layout.ints2 m m) _)
    let _ ← blackBox e.1
    return g.dims.length + i % 2 + (Env.toArgs (K := Float32) IntW.i32 _ e).length
  let g := Layout.grid2 xmap xmap
  let r := g.dims.length
  let k := updN.built .axpy r
  let params : Env CLFloat32 k.sig.params := (a, Env.ints (Layout.ints2 xmap xmap) _)
  let ins : Ins CLFloat32 k.sig.bufs := (AnyBuf.ofTensor y, (AnyBuf.ofTensor x, ()))
  time "planOf" fun i => do
    let j ← blackBox i
    let p := planOf (if j < N + 5 then k else updN.built .axpy 3)
    return p.rank
  let p := planOf k
  time "deviceWidthOf" fun _ => do
    let k' ← blackBox g.dims
    return match deviceWidthOf (K := Float32) p k params ins k' [n] with | some .i32 => 1 | _ => 0
  time "deviceAllInOf" fun _ => do
    let k' ← blackBox g.dims
    return if deviceAllInOf (K := Float32) p k params ins k' [n] then 1 else 0
  time "prepare" fun _ => do
    let w ← blackBox IntW.i32
    let x := prepare (K := Float32) p k w params ins
    return x.args.size
  time "Ins.objs" fun _ => do
    let i ← blackBox ins
    return (Ins.objs (K := Float32) k.sig.bufs i).length

/-- `--micro` (see `microImpl`). -/
@[implemented_by microImpl] def micro : IO Unit := pure ()
end Diagnostics

open RingBenchmark in
def main (args : List String) : IO UInt32 := do
  let quick := args.contains "--quick"
  let only : Option String := (args.dropWhile (· != "--only")).drop 1 |>.head?
  let sides : Option String := (args.dropWhile (· != "--sides")).drop 1 |>.head?
  let arg (name : String) : Option String := (args.dropWhile (· != name)).drop 1 |>.head?
  if let some o := arg "--ops" then RingBenchmark.opsFilter.set (o.splitOn ",")
  if let some o := arg "--sizes" then RingBenchmark.sizesFilter.set ((o.splitOn ",").filterMap String.toNat?)
  if let some o := arg "--trial-ms" then RingBenchmark.trialMs.set (o.toNat?.getD 50)
  RingBenchmark.startNs.set (← IO.monoNanosNow)
  if let some o := arg "--max-call-ms" then RingBenchmark.maxCallUs.set ((o.toNat?.getD 0).toFloat * 1000.0)
  if let some o := arg "--deadline-s" then RingBenchmark.deadlineNs.set ((o.toNat?.getD 0) * 1000000000)
  let want (scalar : String) : Bool := only.all (· == scalar)
  let side (name : String) : Bool := sides.all fun s => (s.splitOn ",").contains name
  if !args.contains "--no-profile" then OpenCL.enableProfiling
  if args.contains "--gemm-tiles" then
    let z := sizes quick 4096
    if want "Float32" then gemmTiles f32 (OpenCLType.toDevice (1 : Float32) : CLFloat32) quick z.gemm
    if want "Float64" then gemmTiles f64 (OpenCLType.toDevice (1 : Float64) : CLFloat64) quick z.gemm
    return 0
  if args.contains "--print-text" then
    -- the device texts of some kernels, as the driver launches them (`DevPlan.text`: packed integers)
    let pr (name : String) (k : Kernel) : IO Unit := do
      IO.println s!"===== {name} (Float32, 32-bit integers) ====="
      IO.println (k.devPlan.text .f32 .i32 []).1
    pr "updN .axpy 1" (updN.built .axpy 1)
    pr "gemmRegB128" Ops.gemmRegB128
    pr "gemmRegB64" Ops.gemmRegB64
    pr "gemmRegB32" Ops.gemmRegB32
    pr "gemmRegB16" Ops.gemmRegB16
    pr "gemmPipe128" Ops.gemmPipe128
    return 0
  if args.contains "--micro" then
    micro
    return 0
  IO.println s!"{← OpenCL.deviceInfo}"
  let fp64 := ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1
  let z := sizes quick 4096
  if want "Float32" then
    if side "hand" then
      bench f32 "hand" (HandWritten.tensorRingOps : TensorRingOps (CLBuffer Float32) CLFloat32) quick z.vecs z.mats z.gemm
    if side "gen" then
      bench f32 "gen" deviceRingOps32 quick z.vecs z.mats z.gemm
    if sides.isSome && side "built" then
      bench f32 "built" (built : TensorRingOps (CLBuffer Float32) CLFloat32) quick z.vecs [] []
  if want "Float64" && fp64 then
    if side "hand" then
      bench f64 "hand" (HandWritten.tensorRingOps : TensorRingOps (CLBuffer Float64) CLFloat64) quick z.vecs z.mats z.gemm
    if side "gen" then
      bench f64 "gen" deviceRingOps64 quick z.vecs z.mats z.gemm
  if want "Complex32" then
    if side "hand" then
      bench c32 "hand" (HandWritten.tensorRingOps : TensorRingOps (CLBuffer Complex32) CLComplex32) quick z.vecs z.mats z.gemm
    if side "gen" then
      bench c32 "gen" deviceCxLanes32 quick z.vecs z.mats z.gemm
  if want "Complex64" && fp64 then
    if side "hand" then
      bench c64 "hand" (HandWritten.tensorRingOps : TensorRingOps (CLBuffer Complex64) CLComplex64) quick z.vecs z.mats z.gemm
    if side "gen" then
      bench c64 "gen" deviceCxLanes64 quick z.vecs z.mats z.gemm
  return 0
