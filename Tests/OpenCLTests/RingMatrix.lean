/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTypeKernels
import OpenCLTests.TensorTypeMatrix
import OpenCLTests.RingElementwise
import OpenCLTests.RingReduce
import OpenCLTests.RingGemv
import OpenCLTests.RingInstance

/-!
# The phase-wide matrix: all ten operations through `TensorRingOps`/`TensorScatterAddOps`

Every hand-written ring operation is called through the classes (`OpenCLTests.RingInstance.viaSum`, …: the
methods under `[TensorRingOps Ks K]` binders, instantiated at `Ks := CLBuffer K` with the hand-written structures
`HandWritten.tensorRingOps`, `HandWritten.tensorScatterAddOps` as local instances: this is the correctness matrix of
the reference kernels of `HandWritten/`) on device tensors `(CL Float32)^[…]`, `(CL Complex32)^[…]`,
for

* **sizes** `n = 0, 1, 31, 4096, 10^6` (contiguous layouts; `axpySelf` on the two halves of `2n`
  elements; `scatterAdd` into an injective and into a constant destination) and, for the matrix
  operations, `1×1×1`, `17×33×9`, `256³` (row-major and transposed operands) and `1024³`;
* **random layouts** from the builders of `OpenCLTests.TensorTypeMatrix` (fixed seed): ranks 1–6, strided
  axes with offsets, `pair`/`linearizeRowMajor`/`linearizeColMajor` flattenings shifted by `comp`, broadcast
  sources (stride-0 axes: also broadcast scatter destinations, which take the CSR path), empty shapes;
  `axpySelf` on interleaved and block self ranges; `gemv`/`ger`/`gemm` on random row, column and
  inner shapes whose operands are row- or column-major (transposed);
* **scalar arguments** that are host scalars (`toDevice`) and pending scalars (`x[0]` of a device
  tensor), `gemv`/`gemm` in all four `alpha`/`beta` combinations.

**Against the logical body.** Elementwise operations, `ger`, `gemm` and `scatterAdd`: NumLean's generic
operation on `Buffer K` (the class path at `Ks := Buffer K`, i.e. `instTensorRingOpsOfArrayType`, with the
`Tensor.toHost` data and the host values of the scalars). The kernels compute exactly that order of
operations, so the results are expected to be bit-identical; the failing tolerance is **2 ulp per float
component** (the table of `OpenCLTests.RingElementwise`), and the bitwise mismatches and the largest ulp
distance are printed. `scatterAdd` is asserted bit for bit (only `+`, same order). `sum`, `dot`, `gemv`:
`OpenCL.Spec.tensorSum`/`tensorDot`/`tensorGemv` on the host data, same tolerance.

**Sanity against NumLean's sequential results** (`instTensorRingOpsOfArrayType` on `Buffer K`) for the
three operations whose order differs from NumLean's: per component, the a-priori bound of
`OpenCLTests.RingReduce.sanity` (`|gpu − seq| ≤ 2·γ(N+2)·W + (N+2)·2^-126`, `W = Σ|xᵢ|` resp. `Σ|xᵢ||yᵢ|`)
and of `OpenCLTests.RingGemv.sanity` (short rows bit-identical, long rows `2·γ(c+4)·(|α|W + |β||y|)`),
`γ(k) = k·u/(1 − k·u)`, `u = 2^-24`; both results are within `γ(·)` of the exact value.

**Determinism and traffic.** Every case runs 10 times on fresh exclusive operands and the downloaded bits
must be identical (hard check). Every call through the class has `hostSyncs = bytesUp = bytesDown =
scalarTransfers = 0` (no sync, no per-element path); the elementwise operations and `ger` have the
launch count the layouts predict (`expectLaunches`: 1, the product of the outer extents beyond rank 4,
0 for an empty shape). `sum`, `dot`, `gemv` and `gemm` also run under the local-size caps 256, 64, 32, 1.
`tensorScal (tensorSum x) y` and `tensorScal (tensorDot x y) z` have 0 syncs and 0 bytes up before the
readback, which is exactly 1 sync.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.TensorTypeKernels (rowMajorAt colMajorAt injective_rowMajorAt injective_colMajorAt
  disjoint_contiguous1D)
open OpenCLTests.TensorTypeMatrix (Ax Ch rk shp spc injMap anyMap flatten injective_flatten
  disjoint_flatten expectLaunches Rng randAxes randChs extents)
open OpenCLTests.RingElementwise (Ty compare hostTensor allBits pendingScalar)
open OpenCLTests.RingGemv (GTy)
open OpenCLTests.RingInstance (viaSum viaAxpy viaAxpySelf viaScal viaDot viaMul viaGemv viaGer viaGemm
  viaScatter)

namespace OpenCLTests.RingMatrix

-- The matrix is that of the hand-written kernels, the reference of the generated ones (`HandWritten/`): since
-- 2026-11-22 the instances of the library are NumLean's kernel language (`Kernel/RingInstance.lean`,
-- `Kernel/Scatter.lean`, tested by `RingInstance`, `RingGenerated`, `KernelRing`, `KernelCx`, `EndToEnd*`), so the
-- hand-written structures are named here
attribute [local instance 20000] HandWritten.tensorRingOps HandWritten.tensorScatterAddOps
-- the reference on `Buffer K` is NumLean's generic loops, a definition since NumLean `f5f32124` (the host instances are
-- per scalar, and those of the real floats dispatch to compiled kernels)
attribute [local instance] instTensorRingOpsOfArrayType

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.RingMatrix: {msg}")

/-- The tally of the bitwise reports: comparisons, comparisons with a mismatching element, mismatching
elements in all, the largest ulp distance. -/
initialize tally : IO.Ref (Nat × Nat × Nat × Nat) ← IO.mkRef (0, 0, 0, 0)

/-- Prints and tallies the bitwise report of one comparison. -/
def report (label : String) (r : Nat × Nat) : IO Unit := do
  IO.println s!"RingMatrix: {label}: {r.1} bitwise mismatches, max {r.2} ulp"
  tally.modify fun (c, w, m, u) => (c + 1, if r.1 > 0 then w + 1 else w, m + r.1, max u r.2)

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL] [CLRoundingSpec K]

/-! ### Helpers -/

/-- Runs `f` on operands from `mk` (taken out of a reference, so exclusive) under the counters. -/
def exec {α β : Type} (mk : IO α) (f : α → β) : IO (β × OpenCL.Counters) := do
  let a ← mk
  let ref ← IO.mkRef (some a)
  let (r?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map f, none)
  let some r := r? | throw (IO.userError "OpenCLTests.RingMatrix: operands lost")
  return (r, d)

/-- No sync and no traffic on the host (operands are on the device), and the launch count when given.
`allowUp`: the CSR tables of a scatter into a non-injective destination are uploaded. -/
def traffic (label : String) (d : OpenCL.Counters) (launches : Option Nat := none)
    (allowUp : Bool := false) : IO Unit := do
  check (d.hostSyncs == 0 && (allowUp || d.bytesUp == 0) && d.bytesDown == 0 && d.scalarTransfers == 0)
    s!"{label}: host traffic {repr d}"
  if let some l := launches then
    check (d.kernelLaunches == l) s!"{label}: {d.kernelLaunches} launches, expected {l}"

/-- 10 runs on fresh exclusive operands: identical bits. -/
def det {α β : Type} (label : String) (mk : IO α) (f : α → β) (bits : β → IO (Array UInt64)) :
    IO Unit := do
  let mut first : Option (Array UInt64) := none
  for _ in [0:10] do
    let (r, _) ← exec mk f
    let b ← bits r
    match first with
    | none => first := some b
    | some b0 => check (b == b0) s!"{label}: repeated runs differ"

def tensorBits (ty : Ty K) {N : Nat} (t : (CL K)^[N]) : IO (Array UInt64) :=
  return allBits ty t.data.toBuffer

def scalarVal (s : CL K) : IO K := inside OpenCLType.toHost s

def scalarBits (ty : Ty K) (s : CL K) : IO (Array UInt64) := do
  return (ty.comps (← scalarVal (K := K) s)).map OpenCLTests.RingElementwise.Comp.bits

def oneBuf (x : K) : Buffer K := Buffer.ofArray #[x]

/-- The two kinds of scalar argument: a host scalar and a pending one (with the host value of both). -/
def scalars (ty : Ty K) : IO (Array (String × CL K)) := do
  let p ← pendingScalar (KCL := KCL) ty.scalar
  return #[("host", OpenCLType.toDevice ty.scalar), ("pending", p)]

/-- A matching `compare` for scalars. -/
def cmpScalar (ty : Ty K) (label : String) (got expected : K) : IO Unit := do
  report label (← compare ty label (oneBuf got) (oneBuf expected))

/-- The bits do not depend on the local size: caps 256, 64, 32, 1 against no cap. -/
def withCaps (label : String) (act : IO (Array UInt64)) : IO Unit := do
  OpenCL.debugSetLocalSizeCap 0
  let base ← act
  for cap in [256, 64, 32, 1] do
    OpenCL.debugSetLocalSizeCap cap
    let b ← try act finally OpenCL.debugSetLocalSizeCap 0
    check (b == base) s!"{label}: local-size cap {cap} changes the bits"

/-! ### One-layout and two-layout operations -/

/-- `tensorScal`. -/
def scalCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {n : Nat} (xmap : Layout shape h(n))
    (hx : xmap.Injective) (launches : Nat) : IO Unit := do
  let label := s!"{ty.label} tensorScal {tag}"
  let xH := hostTensor ty.gen n 0
  let mk : IO ((CL K)^[n]) := inside Tensor.ofHost xH
  for (nm, a) in ← scalars (KCL := KCL) ty do
    let aBack ← scalarVal (K := K) a
    let expected := (viaScal (Ks := Buffer K) aBack xH xmap hx).data
    let (res, d) ← exec mk (fun x => viaScal (Ks := CLBuffer K) a x xmap hx)
    traffic s!"{label} {nm}" d launches
    report s!"{label} {nm}" (← compare ty s!"{label} {nm}" res.data.toBuffer expected)
  let a ← pendingScalar (KCL := KCL) ty.scalar
  det label mk (fun x => viaScal (Ks := CLBuffer K) a x xmap hx) (tensorBits ty)

/-- `tensorAxpy`. -/
def axpyCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {nx m : Nat}
    (xmap : Layout shape h(nx)) (ymap : Layout shape h(m)) (hy : ymap.Injective) (launches : Nat) :
    IO Unit := do
  let label := s!"{ty.label} tensorAxpy {tag}"
  let xH := hostTensor ty.gen nx 1000
  let yH := hostTensor ty.gen m 0
  let xD : (CL K)^[nx] ← inside Tensor.ofHost xH
  let mk : IO ((CL K)^[m]) := inside Tensor.ofHost yH
  for (nm, a) in ← scalars (KCL := KCL) ty do
    let aBack ← scalarVal (K := K) a
    let expected := (viaAxpy (Ks := Buffer K) aBack xH xmap yH ymap hy).data
    let (res, d) ← exec mk (fun y => viaAxpy (Ks := CLBuffer K) a xD xmap y ymap hy)
    traffic s!"{label} {nm}" d launches
    report s!"{label} {nm}" (← compare ty s!"{label} {nm}" res.data.toBuffer expected)
  let a ← pendingScalar (KCL := KCL) ty.scalar
  det label mk (fun y => viaAxpy (Ks := CLBuffer K) a xD xmap y ymap hy) (tensorBits ty)

/-- `tensorMul`. -/
def mulCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {nx m : Nat}
    (xmap : Layout shape h(nx)) (ymap : Layout shape h(m)) (hy : ymap.Injective) (launches : Nat) :
    IO Unit := do
  let label := s!"{ty.label} tensorMul {tag}"
  let xH := hostTensor ty.gen nx 1000
  let yH := hostTensor ty.gen m 0
  let xD : (CL K)^[nx] ← inside Tensor.ofHost xH
  let mk : IO ((CL K)^[m]) := inside Tensor.ofHost yH
  let expected := (viaMul (Ks := Buffer K) xH xmap yH ymap hy).data
  let (res, d) ← exec mk (fun y => viaMul (Ks := CLBuffer K) xD xmap y ymap hy)
  traffic label d launches
  report label (← compare ty label res.data.toBuffer expected)
  det label mk (fun y => viaMul (Ks := CLBuffer K) xD xmap y ymap hy) (tensorBits ty)

/-- `tensorAxpySelf` on two layouts of one buffer (the source may broadcast). -/
def axpySelfCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {m : Nat}
    (srcMap dstMap : Layout shape h(m)) (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range)
    (launches : Nat) : IO Unit := do
  let label := s!"{ty.label} tensorAxpySelf {tag}"
  let dH := hostTensor ty.gen m 0
  let mk : IO ((CL K)^[m]) := inside Tensor.ofHost dH
  for (nm, a) in ← scalars (KCL := KCL) ty do
    let aBack ← scalarVal (K := K) a
    let expected := (viaAxpySelf (Ks := Buffer K) aBack dH srcMap dstMap hd h).data
    let (res, d) ← exec mk (fun x => viaAxpySelf (Ks := CLBuffer K) a x srcMap dstMap hd h)
    traffic s!"{label} {nm}" d launches
    report s!"{label} {nm}" (← compare ty s!"{label} {nm}" res.data.toBuffer expected)
  let a ← pendingScalar (KCL := KCL) ty.scalar
  det label mk (fun x => viaAxpySelf (Ks := CLBuffer K) a x srcMap dstMap hd h) (tensorBits ty)

/-- `tensorSum`: against the spec, the sanity bound against NumLean's sequential sum, traffic. -/
def sumCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {n : Nat} (xmap : Layout shape h(n))
    (caps : Bool := false) : IO Unit := do
  let label := s!"{ty.label} tensorSum {tag}"
  let N := shape.numel
  let xH := hostTensor ty.gen n 0
  let xD : (CL K)^[n] ← inside Tensor.ofHost xH
  let spec := OpenCL.Spec.tensorSum (Ks := Buffer K) xH xmap
  let (res, d) ← exec (pure xD) (fun x => viaSum (Ks := CLBuffer K) x xmap)
  traffic label d
  check ((d.kernelLaunches == 0) == (N == 0)) s!"{label}: launches {d.kernelLaunches} for {N} entries"
  let got ← scalarVal (K := K) res
  cmpScalar ty label got spec
  if N > 0 then
    let seq := viaSum (Ks := Buffer K) xH xmap
    OpenCLTests.RingReduce.sanity ty label N got seq
      (OpenCLTests.RingReduce.absSums ty (OpenCLTests.RingReduce.entries xH xmap))
  det label (pure xD) (fun x => viaSum (Ks := CLBuffer K) x xmap) (scalarBits ty)
  if caps then
    withCaps label do
      let (r, _) ← exec (pure xD) (fun x => viaSum (Ks := CLBuffer K) x xmap)
      scalarBits ty r

/-- `tensorDot`. -/
def dotCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {nx ny : Nat}
    (xmap : Layout shape h(nx)) (ymap : Layout shape h(ny)) (caps : Bool := false) : IO Unit := do
  let label := s!"{ty.label} tensorDot {tag}"
  let N := shape.numel
  let xH := hostTensor ty.gen nx 0
  let yH := hostTensor ty.gen ny 7777
  let xD : (CL K)^[nx] ← inside Tensor.ofHost xH
  let yD : (CL K)^[ny] ← inside Tensor.ofHost yH
  let spec := OpenCL.Spec.tensorDot (Ks := Buffer K) xH xmap yH ymap
  let (res, d) ← exec (pure (xD, yD)) (fun p => viaDot (Ks := CLBuffer K) p.1 xmap p.2 ymap)
  traffic label d
  check ((d.kernelLaunches == 0) == (N == 0)) s!"{label}: launches {d.kernelLaunches} for {N} entries"
  let got ← scalarVal (K := K) res
  cmpScalar ty label got spec
  if N > 0 then
    let seq := viaDot (Ks := Buffer K) xH xmap yH ymap
    let xe := OpenCLTests.RingReduce.entries xH xmap
    let ye := OpenCLTests.RingReduce.entries yH ymap
    let W := (xe.zip ye).foldl
      (fun acc (a, b) => acc + OpenCLTests.RingReduce.modulus ty a * OpenCLTests.RingReduce.modulus ty b) 0
    OpenCLTests.RingReduce.sanity ty label N got seq (Array.replicate (ty.comps spec).size W)
  det label (pure (xD, yD)) (fun p => viaDot (Ks := CLBuffer K) p.1 xmap p.2 ymap) (scalarBits ty)
  if caps then
    withCaps label do
      let (r, _) ← exec (pure (xD, yD)) (fun p => viaDot (Ks := CLBuffer K) p.1 xmap p.2 ymap)
      scalarBits ty r

/-- `tensorScatterAdd`, asserted bit for bit. -/
def scatterCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {n m : Nat}
    (srcMap : Layout shape h(n)) (dstMap : Layout shape h(m)) : IO Unit := do
  let label := s!"{ty.label} tensorScatterAdd {tag}"
  let sH := hostTensor ty.gen n 1000
  let dH := hostTensor ty.gen m 0
  let sD : (CL K)^[n] ← inside Tensor.ofHost sH
  let mk : IO ((CL K)^[m]) := inside Tensor.ofHost dH
  let expected := (viaScatter (Ks := Buffer K) sH srcMap dH dstMap).data
  let (res, d) ← exec mk (fun y => viaScatter (Ks := CLBuffer K) sD srcMap y dstMap)
  traffic label d (allowUp := true)
  let r ← compare ty label res.data.toBuffer expected
  report label r
  check (r.1 == 0) s!"{label}: {r.1} elements differ from the ordered spec (asserted bit for bit)"
  det label mk (fun y => viaScatter (Ks := CLBuffer K) sD srcMap y dstMap) (tensorBits ty)


/-! ### The matrix operations -/

/-- `tensorGemv`: against the spec, sanity against NumLean's sequential GEMV, all four combinations of
host and pending `alpha`, `beta`. -/
def gemvCase (ty : GTy K) (tag : String) {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra}
    {cols : Shape rc} (amap : Layout (.prod rows cols) h(an)) (xmap : Layout cols h(xn))
    (ymap : Layout rows h(yn)) (hy : ymap.Injective) (caps : Bool := false) (cm : Bool := false) : IO Unit := do
  let label := s!"{ty.label} tensorGemv {tag}"
  let AH := hostTensor ty.gen an 0
  let xH := hostTensor ty.gen xn 5000
  let yH := hostTensor ty.gen yn 9000
  let AD : (CL K)^[an] ← inside Tensor.ofHost AH
  let xD : (CL K)^[xn] ← inside Tensor.ofHost xH
  let mk : IO ((CL K)^[yn]) := inside Tensor.ofHost yH
  let aH : CL K := OpenCLType.toDevice ty.alpha
  let bH : CL K := OpenCLType.toDevice ty.beta
  let aP ← pendingScalar (KCL := KCL) ty.alpha
  let bP ← pendingScalar (KCL := KCL) ty.beta
  let mut first := true
  for (nm, al, be) in [("host/host", aH, bH), ("host/pending", aH, bP), ("pending/host", aP, bH),
      ("pending/pending", aP, bP)] do
    let alphaBack ← scalarVal (K := K) al
    let betaBack ← scalarVal (K := K) be
    let expected :=
      (OpenCL.Spec.tensorGemv (Ks := Buffer K) false alphaBack (some betaBack) AH amap xH xmap yH ymap hy).data
    let (res, d) ← exec mk (fun y => viaGemv (Ks := CLBuffer K) false al (some be) AD amap xD xmap y ymap hy)
    traffic s!"{label} {nm}" d
    let got := res.data.toBuffer
    let seq := (viaGemv (Ks := Buffer K) false alphaBack (some betaBack) AH amap xH xmap yH ymap hy).data
    -- a split GEMV (wide rows) or a column-major one with several slices (`cm`: the layout takes `gemv_cm`) does not
    -- follow the spec's order: only the sanity bound applies
    let splitOrder := if cm then OpenCLTests.RingGemv.gemvCmExtra (HTuple.numel rows) (HTuple.numel cols)
      else OpenCLTests.RingGemv.gemvSplitExtra (HTuple.numel rows) (HTuple.numel cols)
    if splitOrder > 0 then
      OpenCLTests.RingGemv.sanity ty s!"{label} {nm} (split)" AH amap xH xmap yH ymap got seq
    else
      report s!"{label} {nm}" (← compare ty.toTy s!"{label} {nm}" got expected)
      if first then
        first := false
        OpenCLTests.RingGemv.sanity ty label AH amap xH xmap yH ymap got seq
  let f := fun (y : (CL K)^[yn]) => viaGemv (Ks := CLBuffer K) false aP (some bH) AD amap xD xmap y ymap hy
  det label mk f (tensorBits ty.toTy)
  if caps then
    withCaps label do
      let (r, _) ← exec mk f
      tensorBits ty.toTy r

/-- `tensorGer`. -/
def gerCase (ty : Ty K) (tag : String) {an xn yn : Nat} {rr rc : Rank} {rows : Shape rr}
    {cols : Shape rc} (xmap : Layout rows h(xn)) (ymap : Layout cols h(yn))
    (amap : Layout (.prod rows cols) h(an)) (hamap : amap.Injective) (launches : Nat) : IO Unit := do
  let label := s!"{ty.label} tensorGer {tag}"
  let xH := hostTensor ty.gen xn 1000
  let yH := hostTensor ty.gen yn 3000
  let AH := hostTensor ty.gen an 0
  let xD : (CL K)^[xn] ← inside Tensor.ofHost xH
  let yD : (CL K)^[yn] ← inside Tensor.ofHost yH
  let mk : IO ((CL K)^[an]) := inside Tensor.ofHost AH
  for (nm, al) in ← scalars (KCL := KCL) ty do
    let alphaBack ← scalarVal (K := K) al
    let expected := (viaGer (Ks := Buffer K) alphaBack xH xmap yH ymap AH amap hamap).data
    let (res, d) ← exec mk (fun A => viaGer (Ks := CLBuffer K) al xD xmap yD ymap A amap hamap)
    traffic s!"{label} {nm}" d launches
    report s!"{label} {nm}" (← compare ty s!"{label} {nm}" res.data.toBuffer expected)
  let al ← pendingScalar (KCL := KCL) ty.scalar
  det label mk (fun A => viaGer (Ks := CLBuffer K) al xD xmap yD ymap A amap hamap) (tensorBits ty)

/-- `tensorGemm`: against NumLean's generic GEMM (its logical body), all four combinations. -/
def gemmCase (ty : GTy K) (tag : String) {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} (amap : Layout (.prod is ks) h(an)) (bmap : Layout (.prod ks js) h(bn))
    (cmap : Layout (.prod is js) h(cn)) (hc : cmap.Injective) (caps : Bool := false) : IO Unit := do
  let label := s!"{ty.label} tensorGemm {tag}"
  let AH := hostTensor ty.gen an 0
  let BH := hostTensor ty.gen bn 5000
  let CH := hostTensor ty.gen cn 9000
  let AD : (CL K)^[an] ← inside Tensor.ofHost AH
  let BD : (CL K)^[bn] ← inside Tensor.ofHost BH
  let mk : IO ((CL K)^[cn]) := inside Tensor.ofHost CH
  let aH : CL K := OpenCLType.toDevice ty.alpha
  let bH : CL K := OpenCLType.toDevice ty.beta
  let aP ← pendingScalar (KCL := KCL) ty.alpha
  let bP ← pendingScalar (KCL := KCL) ty.beta
  for (nm, al, be) in [("host/host", aH, bH), ("host/pending", aH, bP), ("pending/host", aP, bH),
      ("pending/pending", aP, bP)] do
    let alphaBack ← scalarVal (K := K) al
    let betaBack ← scalarVal (K := K) be
    let expected := (viaGemm (Ks := Buffer K) false false alphaBack (some betaBack) AH amap.unitBatch BH bmap.unitBatch CH cmap.unitBatch
      (FinHTupleMap.Lemmas.injective_unitBatch hc)).data
    let (res, d) ← exec mk (fun C => viaGemm (Ks := CLBuffer K) false false al (some be) AD amap.unitBatch BD bmap.unitBatch C cmap.unitBatch
      (FinHTupleMap.Lemmas.injective_unitBatch hc))
    traffic s!"{label} {nm}" d
    report s!"{label} {nm}" (← compare ty.toTy s!"{label} {nm}" res.data.toBuffer expected)
  let f := fun (C : (CL K)^[cn]) => viaGemm (Ks := CLBuffer K) false false aP (some bH) AD amap.unitBatch BD bmap.unitBatch C
    cmap.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hc)
  det label mk f (tensorBits ty.toTy)
  if caps then
    withCaps label do
      let (r, _) ← exec mk f
      tensorBits ty.toTy r

/-- `1024³` `Float32`/`Complex32`, row-major: a sample of entries against the fold written out on the host
(the full host GEMM takes seconds), and 10 runs. -/
def gemmLarge (ty : GTy K) : IO Unit := do
  let N := 1024
  let label := s!"{ty.label} tensorGemm 1024^3 sampled"
  let amap : Layout (h(N).prod h(N)) h(N * N) := rowMajorAt (h(N).prod h(N)) (N * N) 0 (by simp [HTuple.numel])
  have hc : amap.Injective := injective_rowMajorAt _ _ _ _
  let AH := hostTensor ty.gen (N * N) 0
  let BH := hostTensor ty.gen (N * N) 5000
  let CH := hostTensor ty.gen (N * N) 9000
  let AD : (CL K)^[(N * N)] ← inside Tensor.ofHost AH
  let BD : (CL K)^[(N * N)] ← inside Tensor.ofHost BH
  let mk : IO ((CL K)^[(N * N)]) := inside Tensor.ofHost CH
  let al : CL K := OpenCLType.toDevice ty.alpha
  let be : CL K := OpenCLType.toDevice ty.beta
  let f := fun (C : (CL K)^[(N * N)]) => viaGemm (Ks := CLBuffer K) false false al (some be) AD amap.unitBatch BD amap.unitBatch C
    amap.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hc)
  let (res, d) ← exec mk f
  traffic label d (some 1)
  let got := res.data.toBuffer.toArray
  let aArr := AH.data.toArray
  let bArr := BH.data.toArray
  let cArr := CH.data.toArray
  let mut bad := 0
  for (i, j) in [(0, 0), (0, N - 1), (N - 1, 0), (N - 1, N - 1), (17, 500), (511, 512), (1000, 3), (3, 1000),
      (255, 256), (700, 701)] do
    let mut acc : K := 0
    for k in [0:N] do
      acc := acc + aArr.getD (i * N + k) ty.scalar * bArr.getD (k * N + j) ty.scalar
    let want := ty.alpha * acc + ty.beta * cArr.getD (i * N + j) ty.scalar
    if (ty.comps (got.getD (i * N + j) ty.scalar)).map OpenCLTests.RingElementwise.Comp.bits != (ty.comps want).map OpenCLTests.RingElementwise.Comp.bits then
      bad := bad + 1
  IO.println s!"RingMatrix: {label}: 10 sampled entries, {bad} bitwise mismatches"
  check (bad == 0) s!"{label}: {bad} sampled entries differ from the host fold"
  det label mk f (tensorBits ty.toTy)

/-! ### The syncs of `tensorScal (tensorSum x) y` and `tensorScal (tensorDot x y) z` -/

def syncScalOf (ty : Ty K) (useDot : Bool) : IO Unit := do
  let label := s!"{ty.label} tensorScal ({if useDot then "tensorDot x y" else "tensorSum x"}) z"
  let n := 4096
  let idm : Layout h(n) h(n) := Layout.id h(n)
  have hid : idm.Injective := FinHTupleMap.Lemmas.injective_id _
  let xH := hostTensor ty.gen n 0
  let yH := hostTensor ty.gen n 777
  let zH := hostTensor ty.gen n 3000
  let x : (CL K)^[n] ← inside Tensor.ofHost xH
  let y : (CL K)^[n] ← inside Tensor.ofHost yH
  let z : (CL K)^[n] ← inside Tensor.ofHost zH
  let f := fun (p : (CL K)^[n] × (CL K)^[n] × (CL K)^[n]) =>
    let s : CL K := if useDot then viaDot (Ks := CLBuffer K) p.1 idm p.2.1 idm else viaSum (Ks := CLBuffer K) p.1 idm
    viaScal (Ks := CLBuffer K) s p.2.2 idm hid
  let (res, d) ← exec (pure (x, y, z)) f
  check (d.hostSyncs == 0 && d.bytesUp == 0 && d.bytesDown == 0 && d.scalarTransfers == 0)
    s!"{label}: traffic before readback {repr d}"
  check (d.kernelLaunches == 3) s!"{label}: {d.kernelLaunches} launches before readback, expected 3"
  let (back, d) ← OpenCL.withCounters (inside (fun (t : (CL K)^[n]) => Tensor.toHost (X := K) t) res)
  check (d == { hostSyncs := 1, bytesDown := n * e }) s!"{label}: readback counters {repr d}"
  let s : K := if useDot then OpenCL.Spec.tensorDot (Ks := Buffer K) xH idm yH idm
    else OpenCL.Spec.tensorSum (Ks := Buffer K) xH idm
  let expected := (viaScal (Ks := Buffer K) s zH idm hid).data
  report label (← compare ty label back.data expected)

/-! ### Random layouts -/

/-- An injective layout of the axes, flattened row- or column-major and shifted into a buffer of `n`. -/
def injFlat (g : Rng) (a : Ax) (as : List Ax) :
    IO (Option (Σ n : Nat, {f : Layout (shp a as) h(n) // f.Injective})) := do
  let cd ← randChs g (as.length + 1) false
  let col ← g.coin
  let (off, sl) := (← g.below 5, ← g.below 3)
  let nn := off + (spc a as).numel + sl
  match injMap cd 0 a as with
  | none => return none
  | some ⟨f, hf⟩ =>
    if h : off + (spc a as).numel ≤ nn then
      return some ⟨nn, flatten col off nn h f, injective_flatten col off nn h hf⟩
    else return none

/-- A layout of the axes that may broadcast (`bcast`), flattened and shifted. -/
def anyFlat (g : Rng) (a : Ax) (as : List Ax) (bcast : Bool) :
    IO (Option (Σ n : Nat, Layout (shp a as) h(n))) := do
  let cs ← randChs g (as.length + 1) bcast
  let col ← g.coin
  let (off, sl) := (← g.below 5, ← g.below 3)
  let nn := off + (spc a as).numel + sl
  match anyMap cs 0 a as with
  | none => return none
  | some f =>
    if h : off + (spc a as).numel ≤ nn then return some ⟨nn, flatten col off nn h f⟩
    else return none

/-- An injective layout of the product of two shapes (rows × columns), flattened row- or column-major
(transposed) and shifted. -/
def injFlatPair (g : Rng) (a : Ax) (as : List Ax) (b : Ax) (bs : List Ax) :
    IO (Option (Σ n : Nat, {f : Layout ((shp a as).prod (shp b bs)) h(n) // f.Injective})) := do
  let c1 ← randChs g (as.length + 1) false
  let c2 ← randChs g (bs.length + 1) false
  let col ← g.coin
  let (off, sl) := (← g.below 5, ← g.below 3)
  let nn := off + ((spc a as).prod (spc b bs)).numel + sl
  match injMap c1 0 a as, injMap c2 0 b bs with
  | some ⟨f, hf⟩, some ⟨f', hf'⟩ =>
    if h : off + ((spc a as).prod (spc b bs)).numel ≤ nn then
      return some ⟨nn, flatten col off nn h (f.pair f'),
        injective_flatten col off nn h (FinHTupleMap.Lemmas.injective_of_pair hf hf')⟩
    else return none
  | _, _ => return none

def fail {α : Type} [Inhabited α] (msg : String) : IO α := do
  check false msg
  return default

def tagOf (tag : String) (a : Ax) (as : List Ax) : String := s!"{tag} {repr (extents a as)}"

/-- A random one-layout / two-layout operation of rank `rank`. -/
def vectorRand (g : Rng) (ty : Ty K) (tag : String) (rank eMin eMax : Nat) (bcast : Bool) : IO Unit := do
  let (a, as) ← randAxes g rank eMin eMax
  let t := tagOf tag a as
  let L := expectLaunches (extents a as)
  let some ⟨_, f, hf⟩ ← injFlat g a as | fail s!"{t}: layout"
  let some ⟨_, x⟩ ← anyFlat g a as bcast | fail s!"{t}: layout"
  let some ⟨_, y⟩ ← anyFlat g a as bcast | fail s!"{t}: layout"
  scalCase (KCL := KCL) ty t f hf L
  axpyCase (KCL := KCL) ty (t ++ " x broadcast=" ++ toString bcast) x f hf L
  mulCase (KCL := KCL) ty (t ++ " x broadcast=" ++ toString bcast) x f hf L
  sumCase (KCL := KCL) ty (t ++ " broadcast=" ++ toString bcast) x
  dotCase (KCL := KCL) ty (t ++ " broadcast=" ++ toString bcast) x y
  scatterCase (KCL := KCL) ty (t ++ " injective dst") x f
  scatterCase (KCL := KCL) ty (t ++ " general dst (broadcast=" ++ toString bcast ++ ")") x y

/-- `tensorAxpySelf` on two disjoint layouts of one buffer, interleaved or as two blocks. -/
def selfRand (g : Rng) (ty : Ty K) (tag : String) (rank eMin eMax : Nat) (bcast interleaved : Bool) :
    IO Unit := do
  let (a, as) ← randAxes g rank eMin eMax
  let cs ← randChs g rank bcast
  let cd ← randChs g rank false
  let col ← g.coin
  let (off, sl) := (← g.below 5, ← g.below 3)
  let D := spc a as
  let t := tagOf tag a as ++ s!" col={col} " ++ (if interleaved then "interleaved" else "blocks")
  let L := expectLaunches (extents a as)
  let some ⟨B, hB⟩ := injMap cd 0 a as | fail s!"{t}: layout"
  let some A := (if bcast then anyMap cs 0 a as else (injMap cs 0 a as).map (·.1)) | fail s!"{t}: layout"
  let p0 := FinHTupleMap.point h(2) h(0)
  let p1 := FinHTupleMap.point h(2) h(1)
  if interleaved then
    let Dp := D.prod h(2)
    let nn := off + Dp.numel + sl
    if hn : off + Dp.numel ≤ nn then
      let hdis : Disjoint (A.pair p0).range (B.pair p1).range :=
        FinHTupleMap.Lemmas.disjoint_range_pair_right (FinHTupleMap.Lemmas.disjoint_range_point (by simp))
      axpySelfCase (KCL := KCL) ty t (flatten col off nn hn (A.pair p0)) (flatten col off nn hn (B.pair p1))
        (injective_flatten col off nn hn (FinHTupleMap.Lemmas.injective_of_pair hB (FinHTupleMap.Lemmas.injective_point h(2) h(1))))
        (disjoint_flatten col off nn hn hdis) L
    else check false s!"{t}: size"
  else
    let Dp := (h(2) : Shape .leaf).prod D
    let nn := off + Dp.numel + sl
    if hn : off + Dp.numel ≤ nn then
      let hdis : Disjoint (p0.pair A).range (p1.pair B).range :=
        FinHTupleMap.Lemmas.disjoint_range_pair_left (FinHTupleMap.Lemmas.disjoint_range_point (by simp))
      axpySelfCase (KCL := KCL) ty t (flatten col off nn hn (p0.pair A)) (flatten col off nn hn (p1.pair B))
        (injective_flatten col off nn hn (FinHTupleMap.Lemmas.injective_of_pair (FinHTupleMap.Lemmas.injective_point h(2) h(1)) hB))
        (disjoint_flatten col off nn hn hdis) L
    else check false s!"{t}: size"

/-- A random `tensorGer` (`x`, `y` may broadcast), `tensorGemv` (`x` may broadcast) and `tensorGemm`. -/
def matrixRand (g : Rng) (ty : GTy K) (tag : String) (rr rc eMin eMax cMin cMax : Nat) (bcast : Bool) :
    IO Unit := do
  let (a, as) ← randAxes g rr eMin eMax
  let (b, bs) ← randAxes g rc cMin cMax
  let (c, cs) ← randAxes g rc cMin cMax
  let t := s!"{tag} {repr (extents a as)}x{repr (extents b bs)}"
  let some ⟨_, A, hA⟩ ← injFlatPair g a as b bs | fail s!"{t}: layout"
  let some ⟨_, x⟩ ← anyFlat g a as bcast | fail s!"{t}: layout"
  let some ⟨_, y⟩ ← anyFlat g b bs bcast | fail s!"{t}: layout"
  let some ⟨_, xc⟩ ← anyFlat g b bs bcast | fail s!"{t}: layout"
  let some ⟨_, yr, hyr⟩ ← injFlat g a as | fail s!"{t}: layout"
  gerCase (KCL := KCL) ty.toTy (t ++ s!" broadcast={bcast}") x y A hA
    (expectLaunches (extents a as ++ extents b bs))
  gemvCase (KCL := KCL) ty (t ++ s!" broadcast={bcast}") A xc yr hyr
  -- gemm: (a as) × (b bs) times (b bs)' × (c cs)
  let some ⟨_, B, _⟩ ← injFlatPair g b bs c cs | fail s!"{t}: layout"
  let some ⟨_, C, hC⟩ ← injFlatPair g a as c cs | fail s!"{t}: layout"
  gemmCase (KCL := KCL) ty (t ++ s!"x{repr (extents c cs)}") A B C hC

/-! ### Fixed sizes -/

/-- The 1-D operations at `n = 0, 1, 31, 4096, 10^6`. -/
def sizesVec (ty : GTy K) : IO Unit := do
  for n in [0, 1, 31, 4096, 1000000] do
    let idn : Layout h(n) h(n) := Layout.id h(n)
    have hid : idn.Injective := FinHTupleMap.Lemmas.injective_id _
    let L := if n == 0 then 0 else 1
    let t := s!"contiguous n={n}"
    scalCase (KCL := KCL) ty.toTy t idn hid L
    axpyCase (KCL := KCL) ty.toTy t idn idn hid L
    mulCase (KCL := KCL) ty.toTy t idn idn hid L
    sumCase (KCL := KCL) ty.toTy t idn (caps := n == 4096 || n == 1000000)
    dotCase (KCL := KCL) ty.toTy t idn idn (caps := n == 4096)
    scatterCase (KCL := KCL) ty.toTy (t ++ " injective dst") idn idn
    let cst : Layout h(n) h(1) := FinHTupleMap.const h(n) h(1) h(0) (by simp)
    scatterCase (KCL := KCL) ty.toTy (t ++ " all into one") idn cst
    let lo : Layout h(n) h(2 * n) := Layout.contiguous1D (len := n) (n := 2 * n) 0 (by omega)
    let hi : Layout h(n) h(2 * n) := Layout.contiguous1D (len := n) (n := 2 * n) n (by omega)
    axpySelfCase (KCL := KCL) ty.toTy (t ++ " halves of 2n") lo hi (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
      (disjoint_contiguous1D 0 n (by omega) (by omega) (by omega)) L

/-- A row- or column-major `m × k` matrix layout. -/
def mat (col : Bool) (m k : Nat) : {f : Layout (h(m).prod h(k)) h(m * k) // f.Injective} :=
  if col then
    ⟨colMajorAt (h(m).prod h(k)) (m * k) 0 (by simp [HTuple.numel]), injective_colMajorAt _ _ _ _⟩
  else
    ⟨rowMajorAt (h(m).prod h(k)) (m * k) 0 (by simp [HTuple.numel]), injective_rowMajorAt _ _ _ _⟩

def orient (col : Bool) : String := if col then "transposed" else "row-major"

/-- `gemv`, `ger` and `gemm` at the shapes of the ring tests, row-major and transposed. -/
def sizesMat (ty : GTy K) : IO Unit := do
  for (m, c) in [(1, 1), (17, 33), (5, 127), (5, 128), (31, 4096), (4096, 31), (1000, 1000)] do
    for col in [false, true] do
      let ⟨A, _⟩ := mat col m c
      gemvCase (KCL := KCL) ty s!"{m}x{c} {orient col}" A (Layout.id h(c)) (Layout.id h(m))
        (FinHTupleMap.Lemmas.injective_id _)
        (caps := (m, c) == (17, 33) || (m, c) == (31, 4096) || (m, c) == (1000, 1000)) (cm := col && m ≥ 64)
  for (m, c) in [(1, 1), (17, 33), (1000, 1000)] do
    for col in [false, true] do
      let ⟨A, hA⟩ := mat col m c
      gerCase (KCL := KCL) ty.toTy s!"{m}x{c} {orient col}" (Layout.id h(m)) (Layout.id h(c)) A hA 1
  for (m, k, n) in [(1, 1, 1), (17, 33, 9), (256, 256, 256)] do
    let combos : List (Bool × Bool × Bool) :=
      if (m, k, n) == (17, 33, 9) then
        [(false, false, false), (true, false, false), (false, true, false), (false, false, true),
         (true, true, true), (true, false, true), (false, true, true), (true, true, false)]
      else if (m, k, n) == (256, 256, 256) then [(false, false, false), (true, true, true)]
      else [(false, false, false)]
    for (ca, cb, cc) in combos do
      let ⟨A, _⟩ := mat ca m k
      let ⟨B, _⟩ := mat cb k n
      let ⟨C, hC⟩ := mat cc m n
      gemmCase (KCL := KCL) ty s!"{m}x{k}x{n} A {orient ca}, B {orient cb}, C {orient cc}" A B C hC
        (caps := (m, k, n) == (17, 33, 9) && !ca && !cb && !cc || (m, k, n) == (256, 256, 256) && !ca)
  gemmLarge (KCL := KCL) ty

/-! ### The random layouts -/

def randomMatrix (ty : GTy K) (seed : UInt64) : IO Unit := do
  let g : Rng ← IO.mkRef seed
  let tt := ty.toTy
  -- ranks 1–4: injective and broadcast layouts, self ranges interleaved and as blocks
  for rank in [1, 2, 3, 4] do
    let eMax := if rank == 1 then 40 else if rank == 2 then 9 else if rank == 3 then 5 else 4
    for _ in [0:2] do
      vectorRand (KCL := KCL) g tt s!"rank {rank}" rank 1 eMax false
    for _ in [0:2] do
      vectorRand (KCL := KCL) g tt s!"rank {rank}" rank 1 eMax true
    let sMax := if rank == 1 then 40 else if rank == 2 then 8 else if rank == 3 then 4 else 3
    for il in [true, false] do
      for bc in [false, true] do
        selfRand (KCL := KCL) g tt s!"self rank {rank} broadcast={bc}" rank 1 sMax bc il
  -- empty shapes
  for rank in [1, 2, 3] do
    vectorRand (KCL := KCL) g tt s!"empty rank {rank}" rank 0 0 false
  selfRand (KCL := KCL) g tt "self empty" 2 0 0 false true
  -- ranks 5 and 6: the host loop
  for (rank, eMax) in [(5, 3), (6, 2)] do
    vectorRand (KCL := KCL) g tt s!"host loop rank {rank}" rank 2 eMax false
    vectorRand (KCL := KCL) g tt s!"host loop rank {rank}" rank 2 eMax true
  selfRand (KCL := KCL) g tt "self host loop rank 5" 5 2 2 false true
  selfRand (KCL := KCL) g tt "self host loop rank 6" 6 2 2 false false
  -- ger, gemv, gemm: row, column and inner shapes of rank 1–2, transposed or not
  for (rr, rc) in [(1, 1), (1, 2), (2, 1), (2, 2)] do
    for bc in [false, true] do
      for _ in [0:2] do
        matrixRand (KCL := KCL) g ty s!"matrix {rr}+{rc}" rr rc 1 4 1 4 bc
  -- long rows (the tree of `gemv`), a long inner dimension for `gemm`
  matrixRand (KCL := KCL) g ty "long rows" 1 1 1 5 120 300 false
  matrixRand (KCL := KCL) g ty "long rows" 2 1 1 4 120 200 true
  -- empty rows / columns
  matrixRand (KCL := KCL) g ty "empty" 1 1 0 0 0 0 false
  matrixRand (KCL := KCL) g ty "empty rows" 1 1 0 0 1 4 false
  matrixRand (KCL := KCL) g ty "empty columns" 1 1 1 4 0 0 false
  -- the host loop and the packing of `gemv`/`gemm`
  matrixRand (KCL := KCL) g ty "host loop 3+2" 3 2 2 2 2 2 false
  matrixRand (KCL := KCL) g ty "host loop 3+3" 3 3 2 2 2 2 true

def runType (ty : GTy K) (seed : UInt64) : IO Unit := do
  sizesVec (KCL := KCL) ty
  sizesMat (KCL := KCL) ty
  randomMatrix (KCL := KCL) ty seed
  syncScalOf (KCL := KCL) ty.toTy false
  syncScalOf (KCL := KCL) ty.toTy true
  IO.println s!"OpenCLTests.RingMatrix: {ty.label} done"

end Cases

def f32GTy : GTy Float32 :=
  { label := "Float32", comps := fun x => #[.f32 x], gen := OpenCLTests.RingReduce.mixed, scalar := 1.5,
    alpha := 1.5, beta := -0.75 }

def c32GTy : GTy Complex32 :=
  { label := "Complex32", comps := fun z => #[.f32 z.re, .f32 z.im], gen := OpenCLTests.RingReduce.mixedC,
    scalar := ⟨0.75, -1.25⟩, alpha := ⟨0.75, -1.25⟩, beta := ⟨-0.5, 0.25⟩ }

def f64GTy : GTy Float64 :=
  { label := "Float64", comps := fun x => #[.f64 x], gen := OpenCLTests.RingReduce.mixed64, scalar := 1.5,
    alpha := 1.5000000000000002, beta := -0.75 }

def c64GTy : GTy Complex64 :=
  { label := "Complex64", comps := fun z => #[.f64 z.re, .f64 z.im], gen := OpenCLTests.RingReduce.mixedC64,
    scalar := ⟨0.75, -1.25⟩, alpha := ⟨0.7500000000000002, -1.25⟩, beta := ⟨-0.5, 0.25⟩ }

def run : IO Unit := do
  let t0 ← IO.monoMsNow
  runType (KCL := CLFloat32) f32GTy 11
  runType (KCL := CLComplex32) c32GTy 12
  runType (KCL := CLFloat64) f64GTy 13
  runType (KCL := CLComplex64) c64GTy 14
  let t1 ← IO.monoMsNow
  let (c, w, m, u) ← tally.get
  IO.println s!"OpenCLTests.RingMatrix: {c} comparisons with the logical body, {w} with a bitwise mismatch \
    ({m} mismatching elements), max {u} ulp; {t1 - t0} ms"
  IO.println "OpenCLTests.RingMatrix: ok"

end OpenCLTests.RingMatrix
