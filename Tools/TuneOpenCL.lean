/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL

/-!
# The tuner of the OpenCL backend

`lake exe tuneOpenCL [--out DIR] [--print] [--quick]`: measures the device that the runtime selects
(`NUMLEAN_OPENCL_DEVICE`, `OpenCL.Tuning.device`) and writes its tuning file (`OpenCL.Tuning.Tables`,
`NumLeanOpenCL/Kernel/Tuning.lean`) into the cache of this user (`~/.cache/numlean/opencl/<device>/tuning-v1.txt`),
below `DIR`, or prints it. A build with `NUMLEAN_TUNING=native` (or `NUMLEAN_TUNING_OPENCL=native`) then bakes it into
NumLeanOpenCL (`Kernel/Tuning/Built.lean`). `NUMLEAN_TUNE_RAW=<file>` writes every measurement.

**What is measured.** For each scalar (`Float32`, `Float64`, `Complex32`, `Complex64`; the 8-byte ones only when
the device has `fp64`) the methods of the structures of the library (`tensorRingOpsByLanes tune`,
`Cx.tensorRingOpsLanes tune`), each choice forced by a table (`DeviceTune`). With `NUMLEAN_TUNE_MAX_CALL_MS=<ms>`
(the time budget of `Benchmarks/Tuning/collect.sh`) a call longer than `<ms>` is timed once, and the `gemv` shapes
and the `gemm` sizes stop growing at the first one that the last measured one predicts longer than `<ms>` (a line
`# skipped …` in the raw measurements; the rules run over the measured shapes):

* `reduce`: `tensorDot` of `2 ^ 10 … 2 ^ 22` entries in one group and in several (`reduceOne`); from `2 ^ 16`
  entries, a group per `2 ^ 11 … 2 ^ 15` entries (`reducePer`);
* `gemv`: `tensorGemvNew` of row-major matrices, square from `64` to `4096` rows and `256 x 16384`, `16384 x 256`,
  with `2 ^ 4 … 2 ^ 8` lanes per row (`gemvRows`, `gemvLgSmall`, `gemvLg`);
* `gemm`: `tensorGemmNew` of square row-major matrices from `64` to `2048` (`Float64` to `1024`) with each tile
  (`128`, `64`, `32`, `16`; `gemmMinGroups`, `gemmMaxTile`); for the complex scalars the register-blocked
  product against the tiles (`cxRegB`, `cxMinGroups`).

Every time is the wall time per call (the host cost of a launch included: the choice between one launch and two is
part of what is measured), the best of a few trials of repeated calls ended by one read of the result.

**The rule.** For every entry, the values whose loss over the measured shapes is least: the sum of
`log (time of the chosen variant / time of the fastest)`. The default is kept unless the best other value is better
by `1 %` per measured shape on average, so noise does not move an entry (`leastLoss`). `wide` is the width of the scalar and is
not tuned.
-/

open NumLean NumLean.Tensor NumLean.KernelLang

namespace TuneOpenCL

/-- `f a`, evaluated when the action runs, with `a` held by nothing else. -/
@[noinline] def inside {α β : Type} (f : α → β) (a : α) : IO β := do
  let r ← IO.mkRef (some a)
  let b ← r.modifyGet fun o => (o.map f, none)
  match b with
  | some b => return b
  | none => throw (IO.userError "tuneOpenCL: lost")

/-- A quick run (`--quick`): fewer trials and fewer sizes. -/
initialize quickRef : IO.Ref Bool ← IO.mkRef false

/-- The cap on one call in µs (`NUMLEAN_TUNE_MAX_CALL_MS`; `0`: none): a call longer than it is timed once, and a
series of shapes stops growing at the first shape that the last measured one predicts longer than it. -/
initialize maxCallUs : IO.Ref Float ← IO.mkRef 0

/-- Whether a shape of `work` units is cut by the cap, given the fastest time per unit of the last measured shape of
its series (`none`: nothing measured yet). -/
def capped (perWork : Option Float) (work : Float) : IO Bool := do
  let cap ← maxCallUs.get
  return cap > 0 && perWork.any (· * work > cap)

/-- **The wall time of one call in µs**: `step` enqueues a call, `sync` reads its result. The kernels are built by a
first call; then repeated calls for about `20` ms per trial, the best of three trials (one call per trial for a
call of more than `50` ms). -/
def timeIt (step : IO Unit) (sync : IO Float) : IO Float := do
  step
  let _ ← sync
  let t0 ← IO.monoNanosNow
  step
  let _ ← sync
  let one := ((← IO.monoNanosNow) - t0).toFloat / 1000.0
  let quick ← quickRef.get
  let cap ← maxCallUs.get
  if cap > 0 && one > cap then return one
  if one > 50000.0 then
    let mut best := one
    for _ in [0:(if quick then 1 else 2)] do
      let t0 ← IO.monoNanosNow
      step
      let _ ← sync
      best := min best (((← IO.monoNanosNow) - t0).toFloat / 1000.0)
    return best
  let ms : Float := if quick then 8 else 20
  let reps := max 3 (min 4000 ((ms * 1000.0 / one).toUInt64.toNat))
  let mut best := 1e30
  for _ in [0:(if quick then 2 else 3)] do
    let t0 ← IO.monoNanosNow
    for _ in [0:reps] do step
    let _ ← sync
    best := min best (((← IO.monoNanosNow) - t0).toFloat / 1000.0 / reps.toFloat)
  return best

def value (i : Nat) : Float := ((i * 17 + 13) % 1024).toUInt64.toFloat / 512.0 - 1.0

/-- A host scalar: its name in a file and in messages, a value from parts, a checksum of a value. -/
structure Scalar (K : Type) where
  prec : String
  make : Float → Float → K
  toFloat : K → Float

/-- The raw measurements: `prec what shape variant µs`. -/
initialize rawRef : IO.Ref (Array String) ← IO.mkRef #[]

def raw (line : String) : IO Unit := do
  rawRef.modify (·.push line)
  IO.eprintln s!"tuneOpenCL: {line}"

/-- `log (t / best)` summed over the shapes: the loss of a choice. -/
def lossOf (pairs : List (Float × Float)) : Float :=
  pairs.foldl (fun acc (t, b) => acc + Float.log (t / b)) 0

/-- **The candidate of least loss over `shapes` measured shapes**: the default `dflt` is kept unless a candidate is
better by `1 %` per shape on average (a loss smaller by `0.01 * shapes`); among the others the least loss. On a
laptop GPU two runs of the same measurement differ by a few percent (its clock follows its temperature): a smaller
margin moved entries by noise alone. -/
def leastLoss {α : Type} (cands : List α) (loss : α → Float) (dflt : α) (shapes : Nat) : α :=
  let l0 := loss dflt
  let (b, bl) := cands.foldl (init := (dflt, l0)) fun (b, bl) c =>
    let l := loss c
    if l < bl then (c, l) else (b, bl)
  if bl < l0 - 0.01 * shapes.toFloat then b else dflt

/-- The time of a variant in a table of measurements, `1e30` when it was not measured. -/
def lookup {β : Type} [BEq β] (ms : List (Nat × β × Float)) (n : Nat) (v : β) : Float :=
  ((ms.find? fun (n', v', _) => n' == n && v' == v).map (·.2.2)).getD 1e30

/-- The fastest time at a shape. -/
def bestAt {β : Type} (ms : List (Nat × β × Float)) (n : Nat) : Float :=
  ms.foldl (fun acc (n', _, t) => if n' == n then min acc t else acc) 1e30

/-- `2 ^ 62`: a threshold no size reaches. -/
def never : Nat := 2 ^ 62

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps KCL] [Star KCL]

/-- The element `i` of a device tensor on the host (one sync). -/
def peek (S : Scalar K) {n : Nat} (x : KCL^[n]) (i : Nat) : Float :=
  if h : i < n then S.toFloat (OpenCLType.toHost x[(⟨i, h⟩ : Fin n)]) else 0

/-- A device vector of `n` deterministic values. -/
def vec (S : Scalar K) (n seed : Nat) (scale : Float := 1) : KCL^[n] :=
  Tensor.ofHost (Tensor.ofFn fun i => S.make (value (i.val + seed) * scale) (value (i.val * 3 + seed + 5) * scale) : K^[n])

/-- `tensorDot` of `n` entries by the structure of `tune`. -/
def timeDot (S : Scalar K) (mk : DeviceTune → TensorRingOps (CLBuffer K) KCL) (tune : DeviceTune) (n : Nat) :
    IO Float := do
  let T := mk tune
  let x : KCL^[n] := vec S n 0
  let y : KCL^[n] := vec S n 7
  let id := Layout.id h(n)
  let r ← IO.mkRef (OpenCLType.toDevice (S.make 0 0) : KCL)
  timeIt (do r.set (← inside (fun x => T.tensorDot x id y id) x)) (do return S.toFloat (OpenCLType.toHost (← r.get)))

/-- `tensorGemvNew` of a row-major `m x k` matrix by the structure of `tune`. -/
def timeGemv (S : Scalar K) (mk : DeviceTune → TensorRingOps (CLBuffer K) KCL) (tune : DeviceTune) (m k : Nat) :
    IO Float := do
  let T := mk tune
  let rows : Shape .leaf := h(m)
  let cols : Shape .leaf := h(k)
  let an := (rows.prod cols).numel
  let amap : Layout (rows.prod cols) h(an) := Layout.rowMajor _
  let A : KCL^[an] := vec S an 0 0.01
  let x : KCL^[k] := vec S k 1
  let s1 : KCL := OpenCLType.toDevice (S.make 0.9999 0.0001)
  let r ← IO.mkRef (vec S rows.numel 0 : KCL^[rows.numel])
  timeIt (do r.set (← inside (fun x => T.tensorGemvNew false s1 A amap x (Layout.id h(k))) x))
    (do return peek S (← r.get) (m / 2))

/-- `tensorGemmNew` of square row-major `m x m` matrices by the structure of `tune`. -/
def timeGemm (S : Scalar K) (mk : DeviceTune → TensorRingOps (CLBuffer K) KCL) (tune : DeviceTune) (m : Nat) :
    IO Float := do
  let T := mk tune
  let bs : Shape .leaf := h(1)
  let rows : Shape .leaf := h(m)
  let an := (bs.prod (rows.prod rows)).numel
  let amap : Layout (bs.prod (rows.prod rows)) h(an) := Layout.rowMajor _
  let A : KCL^[an] := vec S an 0 0.01
  let B : KCL^[an] := vec S an 11 0.01
  let s1 : KCL := OpenCLType.toDevice (S.make 0.9999 0.0001)
  let Cr ← IO.mkRef (vec S an 0 : KCL^[an])
  timeIt (do Cr.set (← inside (fun B => T.tensorGemmNew false false s1 A amap B amap) B))
    (do return peek S (← Cr.get) (an / 2 + m / 3))

/-- **The tuning of one scalar**: the table `base` (the default of the scalar) with every entry fitted to the
measurements (see the module documentation). `complex`: the complex products are tuned (`cxRegB`, `cxMinGroups`)
instead of the tiles of the real product. -/
def tuneScalar (S : Scalar K) (mk : DeviceTune → TensorRingOps (CLBuffer K) KCL) (base : DeviceTune)
    (complex : Bool) (gemmMax : Nat) : IO DeviceTune := do
  let quick ← quickRef.get
  let p := S.prec
  -- the reductions: one group or several
  let rsizes := if quick then [2 ^ 10, 2 ^ 13, 2 ^ 16, 2 ^ 19] else (List.range 13).map fun i => 2 ^ (i + 10)
  let mut red : List (Nat × Nat × Float) := []
  for n in rsizes do
    for (v, t) in [(0, { base with reduceOne := never }), (1, { base with reduceOne := 0 })] do
      let us ← timeDot S mk t n
      raw s!"{p} reduce {n} {if v == 0 then "one" else "groups"} {us}"
      red := red ++ [(n, v, us)]
  -- the threshold: one group below it
  let reduceOne := leastLoss (base.reduceOne :: never :: rsizes) (fun thr =>
      lossOf (rsizes.map fun n => (lookup red n (if n < thr then 0 else 1), bestAt red n))) base.reduceOne
      rsizes.length
  -- the entries per group, from `2 ^ 16` entries
  let psizes := rsizes.filter (2 ^ 16 ≤ ·)
  let pers := [2 ^ 11, 2 ^ 12, 2 ^ 13, 2 ^ 14, 2 ^ 15]
  let mut per : List (Nat × Nat × Float) := []
  for n in psizes do
    for q in pers do
      let us ← timeDot S mk { base with reduceOne := 0, reducePer := q } n
      raw s!"{p} reducePer {n} {q} {us}"
      per := per ++ [(n, q, us)]
  let reducePer := leastLoss pers (fun q => lossOf (psizes.map fun n => (lookup per n q, bestAt per n)))
    base.reducePer psizes.length
  -- the lanes of a row of `gemv`
  let gshapes : List (Nat × Nat) :=
    if quick then [(64, 64), (512, 512), (2048, 2048), (256, 16384), (16384, 256)]
    else [(64, 64), (128, 128), (256, 256), (512, 512), (1024, 1024), (2048, 2048), (4096, 4096), (256, 16384),
      (16384, 256)]
  let lgs := [4, 5, 6, 7, 8]
  let mut gv : List (Nat × Nat × Float) := []
  let mut gidx : List Nat := []
  let mut perWork : Option Float := none
  for i in [0:gshapes.length] do
    let (m, k) := gshapes[i]!
    let work := m.toFloat * k.toFloat
    if ← capped perWork work then
      raw s!"# skipped {p} gemv {m}x{k}: call-cap"
      continue
    let mut best := 1e30
    for lg in lgs do
      let us ← timeGemv S mk { base with gemvRows := 0, gemvLg := lg } m k
      raw s!"{p} gemv {m}x{k} {lg} {us}"
      gv := gv ++ [(i, lg, us)]
      best := min best us
    gidx := gidx ++ [i]
    perWork := some (best / work)
  let rowsOf (i : Nat) : Nat := (gshapes[i]!).1
  let gemvLoss (c : Nat × Nat × Nat) : Float :=
    lossOf (gidx.map fun i => (lookup gv i (if c.1 ≤ rowsOf i then c.2.2 else c.2.1), bestAt gv i))
  let thrs := (0 :: never :: gshapes.map (·.1)).eraseDups
  let gemvCands := thrs.flatMap fun r => lgs.flatMap fun a => lgs.map fun b => (r, a, b)
  let (gemvRows, gemvLgSmall, gemvLg) :=
    leastLoss gemvCands gemvLoss (base.gemvRows, base.gemvLgSmall, base.gemvLg) gidx.length
  -- the products: for the complex scalars the register-blocked product (variant `1`) against the tiles (`0`), for
  -- the real ones every tile; the sizes cut where the last measured size predicts a call longer than the cap
  let allM := ([64, 128, 256, 512, 1024, 2048].filter (· ≤ gemmMax)).filter fun m => !quick || m ≤ 512
  let gemmVariants : List (Nat × DeviceTune) :=
    if complex then [(0, { base with cxRegB := false }), (1, { base with cxRegB := true, cxMinGroups := 0 })]
    else [128, 64, 32, 16].map fun b => (b, { base with gemmMinGroups := 0, gemmMaxTile := b })
  let mut gm : List (Nat × Nat × Float) := []
  let mut msizes : List Nat := []
  let mut perM : Option Float := none
  for m in allM do
    let work := m.toFloat * m.toFloat * m.toFloat
    if ← capped perM work then
      raw s!"# skipped {p} {if complex then "cxgemm" else "gemm"} {m}: call-cap"
      continue
    let mut best := 1e30
    for (v, tn) in gemmVariants do
      let us ← timeGemm S mk tn m
      if complex then raw s!"{p} cxgemm {m} {if v == 0 then "tiles" else "regB"} {us}"
      else raw s!"{p} gemm {m} {v} {us}"
      gm := gm ++ [(m, v, us)]
      best := min best us
    msizes := msizes ++ [m]
    perM := some (best / work)
  let mut t := { base with reduceOne, reducePer, gemvRows, gemvLgSmall, gemvLg }
  if complex then
    let blocks64 (m : Nat) : Nat := ((m + 63) / 64) * ((m + 63) / 64)
    let cands : List (Bool × Nat) := (false, base.cxMinGroups) ::
      ((List.range 15).map fun i => (true, 2 ^ i))
    let (cxRegB, cxMinGroups) := leastLoss cands (fun (on, g) =>
        lossOf (msizes.map fun m => (lookup gm m (if on && g ≤ blocks64 m then 1 else 0), bestAt gm m)))
      (base.cxRegB, base.cxMinGroups) msizes.length
    t := { t with cxRegB, cxMinGroups }
  else
    let tiles := [128, 64, 32, 16]
    let groups (m b : Nat) : Nat := ((m + b - 1) / b) * ((m + b - 1) / b)
    let tileOf (m minG maxT : Nat) : Nat :=
      (([128, 64, 32].filter fun b => b ≤ maxT && minG ≤ groups m b).head?).getD 16
    let cands : List (Nat × Nat) := tiles.flatMap fun mx => (List.range 15).map fun i => (2 ^ i, mx)
    let (gemmMinGroups, gemmMaxTile) := leastLoss cands (fun (g, mx) =>
        lossOf (msizes.map fun m => (lookup gm m (tileOf m g mx), bestAt gm m)))
      (base.gemmMinGroups, base.gemmMaxTile) msizes.length
    t := { t with gemmMinGroups, gemmMaxTile }
  return t

end

def f32 : Scalar Float32 := ⟨"f32", fun x _ => x.toFloat32, fun x => x.toFloat⟩
def f64 : Scalar Float64 := ⟨"f64", fun x _ => x, fun x => x⟩
def c32 : Scalar Complex32 := ⟨"c32", fun x y => ⟨x.toFloat32, y.toFloat32⟩, fun z => z.re.toFloat + 0.5 * z.im.toFloat⟩
def c64 : Scalar Complex64 := ⟨"c64", fun x y => ⟨x, y⟩, fun z => z.re + 0.5 * z.im⟩

/-- **The tuning file of the selected device**: every scalar the device has, then the raw measurements
(`NUMLEAN_TUNE_RAW`). -/
def tune (_device : String) : IO String := do
  IO.eprintln s!"tuneOpenCL: {← OpenCL.deviceInfo}"
  if let some v ← IO.getEnv "NUMLEAN_TUNE_MAX_CALL_MS" then
    maxCallUs.set ((v.toNat?.getD 0).toFloat * 1000.0)
  let fp64 := ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1
  let d : OpenCL.Tuning.Tables := {}
  let mut ts := d
  ts := { ts with f32 := ← tuneScalar f32 (fun t => (tensorRingOpsByLanes t : TensorRingOps (CLBuffer Float32) CLFloat32)) d.f32 false 2048 }
  if fp64 then
    ts := { ts with f64 := ← tuneScalar f64 (fun t => (tensorRingOpsByLanes t : TensorRingOps (CLBuffer Float64) CLFloat64)) d.f64 false 1024 }
  ts := { ts with c32 := ← tuneScalar c32 (fun t => (Cx.tensorRingOpsLanes (R := CLFloat32) t : TensorRingOps (CLBuffer Complex32) CLComplex32)) d.c32 true 1024 }
  if fp64 then
    ts := { ts with c64 := ← tuneScalar c64 (fun t => (Cx.tensorRingOpsLanes (R := CLFloat64) t : TensorRingOps (CLBuffer Complex64) CLComplex64)) d.c64 true 512 }
  if let some f ← IO.getEnv "NUMLEAN_TUNE_RAW" then
    if f ≠ "" then
      IO.FS.writeFile f ("# prec what shape variant us\n" ++ "\n".intercalate (← rawRef.get).toList ++ "\n")
      IO.eprintln s!"tuneOpenCL: wrote the raw measurements to {f}"
  return ts.toText

/-- **The tuner of the OpenCL backend**: one device, the one the runtime selects. -/
def tuner : KernelLang.Tuning.Tuner where
  T := OpenCL.Tuning.Tables
  spec := OpenCL.Tuning.spec
  devices := do return [← OpenCL.Tuning.device]
  tune := tune

end TuneOpenCL

def main (args : List String) : IO UInt32 := do
  if args.contains "--quick" then TuneOpenCL.quickRef.set true
  KernelLang.Tuning.main [TuneOpenCL.tuner] ((args.filter (· != "--quick")) ++ ["opencl"])
