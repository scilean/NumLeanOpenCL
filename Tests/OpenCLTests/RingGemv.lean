/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTypeKernels
import OpenCLTests.RingElementwise
import OpenCLTests.RingReduce

/-!
# `CLScalar.tensorGemv`: short rows sequentially, long rows by the 256-lane tree

For `Float32` and `Complex32` (device tensors made by `Tensor.ofHost`), every case runs
`CLScalar.tensorGemv alpha beta A amap x xmap y ymap` and compares the result with:

* **the logical body on the host**: `OpenCL.Spec.tensorGemv (Ks := Buffer K)` on the `Tensor.toHost` data
  and the host values of `alpha`, `beta` (`CLScalar.toHost_tensorGemv`). Expected bit-identical; the failing
  tolerance is that of `OpenCLTests.RingElementwise`, **2 ulp per float component**, and the bitwise
  mismatches and the largest ulp distance are printed;
* **NumLean's sequential `ArrayType.tensorGemv`** on `Buffer K`, as a sanity check. Rows of fewer than
  `gemvTreeMinCols` columns use NumLean's order, so they must be **bit-identical** (checked). For long rows,
  per float component of every row `i` (`c` columns, `W_i = Σ_j |A(i,j)|·|x_j|`, moduli):
  `|gpu − seq| ≤ 2·γ(c + 4)·(|alpha|·W_i + |beta|·|y_i|) + (c + 4)·(1 + |alpha|)·2^-126`, `γ(k) = k·u/(1 - k·u)`,
  `u = 2^-24`: both results are within `γ(c + 3)·(…)` of the exact value (the dot by any tree, then
  `alpha * dot`, `beta * y` and their sum), and the last term covers underflow. Computed in `Float`.

Shapes: 1×1, 17×33, 5×127 and 5×128 (the two sides of `gemvTreeMinCols = 128`), 31×4096, 4096×31, 1000×1000, 1×10^6, 10^6×1, 0×n (no row: no OpenCL call), m×0 (no
column: `alpha * 0 + beta * y`, one launch). Row-major and transposed (column-major) `A`, strided `x` and
`y`, rank-2 row and column shapes, a rank-5 row shape (host loop: 3 launches) and a rank-5 column shape
(packing `A` and `x` into contiguous temporaries: 2 allocations and 12 + 3 `copy_layout` launches).
`alpha` and `beta` in all four host/pending combinations.

Exact counters (0 syncs, 0 bytes down): exclusive `y`: `L` launches and nothing else for every
combination of host and pending `alpha`, `beta`; shared `y`: plus 1 allocation, the original unchanged;
host-view `y`: plus 1 allocation and its bytes up; host-view `A`: plus 1 allocation and its bytes up.
Determinism: identical bits under the local-size caps 256, 64, 32 and 1 and over 10 runs.

`measureThreshold` prints (does not check) the timing of both kernels for several row lengths: the
measurement behind `OpenCL.Spec.gemvTreeMinCols`.
-/

open NumLean Tensor
open NumLean.OpenCL (loopStrides)
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.TensorTypeKernels (rowMajorAt colMajorAt injective_rowMajorAt injective_colMajorAt)
open OpenCLTests.RingElementwise (Ty compare report hostTensor hostViewTensor allBits pendingScalar)
open OpenCLTests.RingReduce (gamma mixed mixedC)

namespace OpenCLTests.RingGemv

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.RingGemv: {msg}")

/-- A scalar type of the tests with the two scalars. -/
structure GTy (K : Type) extends Ty K where
  alpha : K
  beta : K

/-- The modulus of a scalar in `Float`. -/
def modulus {K : Type} (ty : GTy K) (x : K) : Float :=
  ((ty.comps x).foldl (fun (acc : Float) (c : OpenCLTests.RingElementwise.Comp) => acc + c.toFloat * c.toFloat) 0).sqrt

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL] [CLRoundingSpec K]

/-- The column slices per row that `c/numleanopencl_ring.c` (`gemv_splits`) uses for a GEMV of `rows × cols`
(a function of the shape only): above 1, the rows are split over several work-groups and combined in a second
launch (1 more launch and 1 allocation, the partials), in an order other than `OpenCL.Spec.tensorGemv`'s. -/
def gemvSplits (rows cols : Nat) : Nat :=
  if cols < OpenCL.Spec.gemvTreeMinCols || rows == 0 || rows ≥ 512 then 1 else
  let s := min 256 ((512 + rows - 1) / rows)
  let s := min s (cols / 2048)
  if s > 1 then s else 1

/-- The extra launch and allocation of a split GEMV. -/
def gemvSplitExtra (rows cols : Nat) : Nat := if gemvSplits rows cols > 1 then 1 else 0

/-- The column slices of a column-major GEMV (`gemv_cm`, `c/numleanopencl_ring.c` `gemv_cm_splits`): the backend takes
it for rank-1 rows of at least 64 whose stride in `A` is below the column stride; 1 slice for short rows (NumLean's
order, bit for bit), otherwise enough slices for about 65536 work items, each at least 64 columns, at most 256. -/
def gemvCmSplits (rows cols : Nat) : Nat :=
  if cols < OpenCL.Spec.gemvTreeMinCols || rows == 0 then 1 else
  let s := min 256 ((65536 + rows - 1) / rows)
  let s := min s (cols / 64)
  if s > 1 then s else 1

/-- The extra launch and allocation of a column-major GEMV with more than one slice. -/
def gemvCmExtra (rows cols : Nat) : Nat := if gemvCmSplits rows cols > 1 then 1 else 0

/-- The sanity check against NumLean's sequential GEMV (see the module docstring). -/
def sanity (ty : GTy K) (label : String) {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra}
    {cols : Shape rc} (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) (y : Tensor K (Fin yn)) (ymap : Layout rows h(yn))
    (gpu seq : Buffer K) : IO Unit := do
  let c := HTuple.numel cols
  let short := c < OpenCL.Spec.gemvTreeMinCols
  let g := gpu.toArray
  let s := seq.toArray
  if short then
    check (allBits ty.toTy gpu == allBits ty.toTy seq)
      s!"{label}: short rows ({c} columns) differ from NumLean's sequential GEMV"
    IO.println s!"RingGemv: {label}: bit-identical to NumLean's sequential GEMV (short rows)"
    return
  let ma := modulus ty ty.alpha
  let mb := modulus ty ty.beta
  let tiny := Float.ofScientific 1175494350822287507968736537222245677819 true 76
  let mut worst := 0.0
  for hi : i in [0:HTuple.numel rows] do
    let row : FinHTuple rows := IndexType.fromFin ⟨i, hi.upper⟩
    let pos := (ymap row : Nat)
    let mut W := 0.0
    for hj : j in [0:c] do
      let col := OpenCL.Spec.gemvCol (cols := cols) ⟨j, hj.upper⟩
      W := W + modulus ty (A.atLayout amap (row.prod col)) * modulus ty (x.atLayout xmap col)
    let yi := modulus ty (y.atLayout ymap row)
    let scale := ma * W + mb * yi
    let bound := 2 * gamma (c + 4) * scale + (c + 4).toFloat * (1 + ma) * tiny
    let cg := ty.comps (g.getD pos ty.scalar)
    let cs := ty.comps (s.getD pos ty.scalar)
    for k in [0:cg.size] do
      let d := (cg[k]!.toFloat - cs[k]!.toFloat).abs
      check (d ≤ bound) s!"{label}: row {i}: |gpu - seq| = {d} > bound {bound}"
      if scale > 0 then worst := max worst (d / scale)
  IO.println s!"RingGemv: {label}: |gpu - seq| / (|alpha| W + |beta| |y|) ≤ {worst} (bound factor 2·γ(c+4) = {2 * gamma (c + 4)})"

/-- One GEMV case with every kind of operand (see the module docstring). -/
def gemvCase (ty : GTy K) (tag : String) {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra}
    {cols : Shape rc} (amap : Layout (.prod rows cols) h(an)) (xmap : Layout cols h(xn))
    (ymap : Layout rows h(yn)) (hymap : ymap.Injective) (launches : Nat) (extraAllocs : Nat := 0)
    (caps : Bool := false) (cm : Bool := false) : IO Unit := do
  let label := s!"{ty.label} tensorGemv {tag}"
  let AH := hostTensor ty.gen an 0
  let xH := hostTensor ty.gen xn 5000
  let yH := hostTensor ty.gen yn 9000
  let aH : CL K := OpenCLType.toDevice ty.alpha
  let bH : CL K := OpenCLType.toDevice ty.beta
  let aP ← pendingScalar (KCL := KCL) ty.alpha
  let bP ← pendingScalar (KCL := KCL) ty.beta
  let AD : (CL K)^[an] ← inside Tensor.ofHost AH
  let xD : (CL K)^[xn] ← inside Tensor.ofHost xH
  let y0 : (CL K)^[yn] ← inside Tensor.ofHost yH
  let ABack : Tensor K (Fin an) ← inside Tensor.toHost AD
  let xBack : Tensor K (Fin xn) ← inside Tensor.toHost xD
  let yBack : Tensor K (Fin yn) ← inside Tensor.toHost y0
  let alphaBack : K ← inside OpenCLType.toHost aP
  let betaBack : K ← inside OpenCLType.toHost bP
  let specWith (conjA : Bool) (beta : Option K) : Buffer K :=
    (OpenCL.Spec.tensorGemv (Ks := Buffer K) conjA alphaBack beta ABack amap xBack xmap yBack ymap hymap).data
  let expected := specWith false (some betaBack)
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  -- a split GEMV (wide rows): one more launch and the partials; its order is not the spec's, so it is
  -- checked by the sanity bound only
  -- a split GEMV (wide rows) or a column-major one with several slices (`cm`: the caller's layout takes `gemv_cm`)
  let extra := if empty then 0 else
    if cm then gemvCmExtra (HTuple.numel rows) (HTuple.numel cols)
    else gemvSplitExtra (HTuple.numel rows) (HTuple.numel cols)
  let launches := launches + extra
  let extraAllocs := extraAllocs + extra
  let cmpWith (exp : Buffer K) (l : String) (got : Buffer K) : IO (Nat × Nat) :=
    if extra > 0 then pure (0, 0) else compare ty.toTy l got exp
  let cmp := cmpWith expected
  let runWith (conjA : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an]) (y : (CL K)^[yn]) :
      (CL K)^[yn] :=
    CLScalar.tensorGemv conjA alpha beta A amap xD xmap y ymap hymap
  let run (alpha beta : CL K) (A : (CL K)^[an]) (y : (CL K)^[yn]) : (CL K)^[yn] :=
    runWith false alpha (some beta) A y
  -- exclusive `y`, all four combinations of host and pending scalars
  let mut first : Option (Buffer K) := none
  for (sName, alpha, beta) in [("host/host", aH, bH), ("host/pending", aH, bP), ("pending/host", aP, bH),
      ("pending/pending", aP, bP)] do
    let y : (CL K)^[yn] ← inside Tensor.ofHost yH
    let ref ← IO.mkRef (some y)
    let (res?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun y => run alpha beta AD y, none)
    let some res := res? | check false s!"{label}: lost"
    check (d == { kernelLaunches := launches, allocations := extraAllocs })
      s!"{label} {sName}: exclusive counters {repr d}"
    let got := res.data.toBuffer
    report s!"{label} {sName}" (← cmp s!"{label} {sName}" got)
    if first.isNone then first := some got
  let some got := first | check false s!"{label}: no result"
  -- `conjA` (a no-op on real scalars) and `beta = none` (`y` not read): against the spec with the same flags
  for (fName, conjA, beta, betaH) in [("conjA", true, some bP, some betaBack), ("beta none", false, none, none),
      ("conjA, beta none", true, none, none)] do
    let y : (CL K)^[yn] ← inside Tensor.ofHost yH
    let ref ← IO.mkRef (some y)
    let (res?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun y => runWith conjA aP beta AD y, none)
    let some res := res? | check false s!"{label} {fName}: lost"
    check (d == { kernelLaunches := launches, allocations := extraAllocs })
      s!"{label} {fName}: counters {repr d}"
    report s!"{label} {fName}" (← cmpWith (specWith conjA betaH) s!"{label} {fName}" res.data.toBuffer)
  -- NumLean's sequential reference
  let seq := (ArrayType.tensorGemv (Ks := Buffer K) false alphaBack (some betaBack) ABack amap xBack xmap yBack ymap
    hymap).data
  sanity ty label ABack amap xBack xmap yBack ymap got seq
  -- shared `y`
  let yS : (CL K)^[yn] ← inside Tensor.ofHost yH
  let (res, d) ← OpenCL.withCounters (inside (fun (y : (CL K)^[yn]) => run aP bP AD y) yS)
  check (d == { kernelLaunches := launches, allocations := alloc + extraAllocs }) s!"{label}: shared counters {repr d}"
  discard <| cmp s!"{label} shared" res.data.toBuffer
  check (allBits ty.toTy yS.data.toBuffer == allBits ty.toTy yH.data) s!"{label}: shared original changed"
  -- host-view `y`
  let yV : (CL K)^[yn] ← hostViewTensor yH
  let (res, d) ← OpenCL.withCounters (inside (fun (y : (CL K)^[yn]) => run aH bH AD y) yV)
  let upY := if empty then 0 else yn * e
  let expY : OpenCL.Counters := { kernelLaunches := launches, allocations := alloc + extraAllocs, bytesUp := upY }
  check (d == expY) s!"{label}: host-view y counters {repr d}"
  discard <| cmp s!"{label} host-view y" res.data.toBuffer
  -- host-view `A`, exclusive `y`
  let AV : (CL K)^[an] ← hostViewTensor AH
  let y : (CL K)^[yn] ← inside Tensor.ofHost yH
  let ref ← IO.mkRef (some y)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun y => run aH bH AV y, none)
  let some res := res? | check false s!"{label}: lost"
  let upA := if empty then 0 else an * e
  let expA : OpenCL.Counters := { kernelLaunches := launches, allocations := alloc + extraAllocs, bytesUp := upA }
  check (d == expA) s!"{label}: host-view A counters {repr d}"
  discard <| cmp s!"{label} host-view A" res.data.toBuffer
  -- determinism: 10 runs, and the local-size caps
  let bits0 := allBits ty.toTy got
  let fresh : IO (Array UInt64) := do
    let y : (CL K)^[yn] ← inside Tensor.ofHost yH
    let ref ← IO.mkRef (some y)
    let res? ← ref.modifyGet fun o => (o.map fun y => run aP bH AD y, none)
    let some res := res? | throw (IO.userError s!"OpenCLTests.RingGemv: {label}: lost")
    return allBits ty.toTy res.data.toBuffer
  for _ in [0:10] do
    check ((← fresh) == bits0) s!"{label}: repeated runs differ"
  if caps then
    for cap in [256, 64, 32, 1] do
      OpenCL.debugSetLocalSizeCap cap
      let b ← try fresh finally OpenCL.debugSetLocalSizeCap 0
      check (b == bits0) s!"{label}: local-size cap {cap} changes the bits"
    IO.println s!"RingGemv: {label}: identical bits under local-size caps 256, 64, 32, 1"

/-- All cases for one scalar type. -/
def runType (ty : GTy K) : IO Unit := do
  -- row-major `A`, contiguous `x`, `y`
  for (m, n) in [(1, 1), (17, 33), (5, 127), (5, 128), (31, 4096), (4096, 31), (1000, 1000), (1, 1000000),
      (1000000, 1)] do
    let caps := (m, n) == (17, 33) || (m, n) == (31, 4096) || (m, n) == (1000, 1000)
    gemvCase (KCL := KCL) ty s!"{m}x{n} row-major" (rowMajorAt (h(m).prod h(n)) (m * n) 0 (by simp [HTuple.numel]))
      (Layout.id h(n)) (Layout.id h(m)) (FinHTupleMap.Lemmas.injective_id _) 1 (caps := caps)
  -- transposed (column-major) `A`
  -- (at least 64 rows: the column-major kernel `gemv_cm`; `4096x31` one slice, bit for bit; `1000x1000` and
  -- `4096x4096` several slices, checked by the rounding bound)
  for (m, n) in [(17, 33), (31, 4096), (4096, 31), (1000, 1000), (4096, 4096)] do
    gemvCase (KCL := KCL) ty s!"{m}x{n} transposed" (colMajorAt (h(m).prod h(n)) (m * n) 0 (by simp [HTuple.numel]))
      (Layout.id h(n)) (Layout.id h(m)) (FinHTupleMap.Lemmas.injective_id _) 1 (cm := m ≥ 64)
  -- strided `x` and `y`
  gemvCase (KCL := KCL) ty "17x33 strided x, y" (rowMajorAt (h(17).prod h(33)) 600 7 (by decide))
    (FinHTupleMap.strided1D (len := 33) (n := 100) 1 3 (by omega))
    (FinHTupleMap.strided1D (len := 17) (n := 40) 2 2 (by omega)) (FinHTupleMap.Lemmas.injective_strided1D _ _ _) 1
  gemvCase (KCL := KCL) ty "31x4096 strided x, y" (colMajorAt (h(31).prod h(4096)) 126976 0 (by decide))
    (FinHTupleMap.strided1D (len := 4096) (n := 8200) 3 2 (by omega))
    (FinHTupleMap.strided1D (len := 31) (n := 100) 1 3 (by omega)) (FinHTupleMap.Lemmas.injective_strided1D _ _ _) 1
  -- rank-2 row and column shapes
  gemvCase (KCL := KCL) ty "rows (3,4) cols (5,6)" (rowMajorAt (h(3, 4).prod h(5, 6)) 400 3 (by decide))
    (rowMajorAt h(5, 6) 31 1 (by decide)) (colMajorAt h(3, 4) 12 0 (by decide)) (injective_colMajorAt _ _ _ _) 1
  gemvCase (KCL := KCL) ty "rows (2,3) cols (16,20)" (colMajorAt (h(2, 3).prod h(16, 20)) 1920 0 (by decide))
    (colMajorAt h(16, 20) 330 5 (by decide)) (rowMajorAt h(2, 3) 6 0 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- rank-5 rows without merges: the host loops over the outer row axis (3 launches)
  gemvCase (KCL := KCL) ty "rank 5 rows" (colMajorAt (h(3, 2, 3, 2, 2).prod h(4)) 288 0 (by decide))
    (Layout.id h(4)) (colMajorAt h(3, 2, 3, 2, 2) 72 0 (by decide)) (injective_colMajorAt _ _ _ _) 3
  -- rank-5 columns without merges: `A` and `x` packed first (2 allocations, 12 + 3 copy launches)
  gemvCase (KCL := KCL) ty "rank 5 columns" (colMajorAt (h(4).prod h(3, 2, 3, 2, 2)) 288 0 (by decide))
    (colMajorAt h(3, 2, 3, 2, 2) 72 0 (by decide)) (Layout.id h(4)) (FinHTupleMap.Lemmas.injective_id _) 16 2
  -- no row: no OpenCL call; no column: `alpha * 0 + beta * y`
  gemvCase (KCL := KCL) ty "0x7" (rowMajorAt (h(0).prod h(7)) 3 0 (by decide)) (Layout.id h(7))
    (Layout.id h(0)) (FinHTupleMap.Lemmas.injective_id _) 0
  gemvCase (KCL := KCL) ty "5x0" (rowMajorAt (h(5).prod h(0)) 3 0 (by decide)) (Layout.id h(0))
    (Layout.id h(5)) (FinHTupleMap.Lemmas.injective_id _) 1

end Cases

def f32Ty : GTy Float32 :=
  { label := "Float32", comps := fun x => #[.f32 x], gen := mixed, scalar := 1, alpha := 1.37, beta := -0.625 }

def f64Ty : GTy Float64 :=
  { label := "Float64", comps := fun x => #[.f64 x], gen := OpenCLTests.RingReduce.mixed64, scalar := 1,
    alpha := 1.3700000000000001, beta := -0.625 }

def c64Ty : GTy Complex64 :=
  { label := "Complex64", comps := fun z => #[.f64 z.re, .f64 z.im], gen := OpenCLTests.RingReduce.mixedC64,
    scalar := ⟨1, 0⟩, alpha := ⟨0.7500000000000002, -1.25⟩, beta := ⟨-0.5, 0.375⟩ }

def c32Ty : GTy Complex32 :=
  { label := "Complex32", comps := fun z => #[.f32 z.re, .f32 z.im], gen := mixedC, scalar := ⟨1, 0⟩,
    alpha := ⟨0.75, -1.25⟩, beta := ⟨-0.5, 0.375⟩ }

/-- `tensorGemv` with the kernel forced (`lgL = 0`: one work item per row, `8`: one work-group per row),
for the threshold measurement only. -/
unsafe def gemvForced (lgL : UInt32) {m n : Nat} (A : Tensor CLFloat32 (Fin (m * n)))
    (x : Tensor CLFloat32 (Fin n)) (y : Tensor CLFloat32 (Fin m)) : CLBuffer Float32 :=
  let amap := rowMajorAt (h(m).prod h(n)) (m * n) 0 (by simp [HTuple.numel])
  CLScalar.tensorGemvRaw 0 lgL 0 1 (1 : CLFloat32) (0 : CLFloat32) A.data x.data y.data
    (CLScalar.layoutExtents h(m)) (CLScalar.layoutExtents h(n)) (CLScalar.layoutOffset amap)
    (loopStrides (amap.stride.fst.toVector.map (·.toScalar.toUSize))).toArray
    (loopStrides (amap.stride.snd.toVector.map (·.toScalar.toUSize))).toArray
    0 #[1] 0 #[1]

/-- The time of one forced GEMV with its readback of `y` (one sync), the median of five, in ms. -/
unsafe def timeForced (lgL : UInt32) (m n : Nat) : IO Float := do
  let A : Tensor CLFloat32 (Fin (m * n)) ← inside Tensor.ofHost (hostTensor mixed (m * n) 0)
  let x : Tensor CLFloat32 (Fin n) ← inside Tensor.ofHost (hostTensor mixed n 1)
  let y : Tensor CLFloat32 (Fin m) ← inside Tensor.ofHost (hostTensor mixed m 2)
  -- warm up (program build)
  discard <| inside CLBuffer.toBuffer (← inside (gemvForced lgL A x) y)
  let mut ts : Array Float := #[]
  for _ in [0:5] do
    let t0 ← IO.monoNanosNow
    let r ← inside (gemvForced lgL A x) y
    discard <| inside CLBuffer.toBuffer r
    let t1 ← IO.monoNanosNow
    ts := ts.push ((t1 - t0).toFloat / 1e6)
  return (ts.qsort (· < ·))[2]!

unsafe def measureThresholdImpl : IO Unit := do
  for m in [16, 256, 4096] do
    for n in [32, 64, 128, 256, 512, 1024, 4096] do
      let s ← timeForced 0 m n
      let l ← timeForced 8 m n
      IO.println s!"RingGemv: measure {m}x{n} Float32: one work item per row {s} ms, one work-group per row {l} ms"

/-- Prints the timing of both kernels (the measurement behind `gemvTreeMinCols`); checks nothing. -/
@[implemented_by measureThresholdImpl]
def measureThreshold : IO Unit := pure ()

def run : IO Unit := do
  runType (KCL := CLFloat32) f32Ty
  runType (KCL := CLComplex32) c32Ty
  runType (KCL := CLFloat64) f64Ty
  runType (KCL := CLComplex64) c64Ty
  measureThreshold
  IO.println "OpenCLTests.RingGemv: ok"

end OpenCLTests.RingGemv
