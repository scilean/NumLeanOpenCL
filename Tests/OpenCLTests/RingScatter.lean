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
import OpenCLTests.RingGemv

/-!
# `CLScalar.tensorScatterAdd`: ordered scatter-add without atomics

For `Float32` and `Complex32` (device tensors made by `Tensor.ofHost`), every case runs
`CLScalar.tensorScatterAdd src srcMap dst dstMap` and compares it with NumLean's generic
`ArrayType.tensorScatterAdd` on `Buffer K` (the ordered fold, the logical body) on the `Tensor.toHost` data.
Only `+` is involved and both sides add in the same order, so the comparison is **asserted bit for bit**
(0 mismatching elements; the report is printed).

Destination layouts:
* injective, through the elementwise fast path: contiguous (`n = 0, 1, 31, 4096, 10^6`), strided, a transposed
  5×7 block, a rank-5 layout that does not merge (host loop, 3 launches);
* non-injective, through the host-built CSR: all elements into one destination (`n = 0, 1, 31, 4096, 10^6`;
  for `n = 1` the single index is trivially injective and takes the fast path),
  broadcasts (stride-0 axes: sums over the columns or over the rows of 4×6 and 1000×1000), overlapping affine
  `(i, j) ↦ i + j` on `k × k` (strides `(1, 1)`, `k = 50, 1000`), and `src` and `dst` the same tensor (scattering
  a vector into one of its own elements: `dst` is copied first, so `src` stays the original, as in the spec).

Exact counters (0 syncs, 0 bytes down): fast path `L` launches, 0 allocations, 0 bytes up; CSR path 1 launch, 3
allocations (`dests`, `starts`, `offs`), `8·(2·ndest + 1 + N)` bytes up, with `ndest` the number of distinct
destinations; a shared `dst` adds 1 allocation (the original unchanged); a host-view `dst` adds 1 allocation
and its bytes up; an empty shape: nothing. Determinism: 10 runs give identical bits. `measureCsr` prints the
time of the call (host CSR and enqueue, no sync) at `10^6`.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.TensorTypeKernels (rowMajorAt colMajorAt injective_rowMajorAt injective_colMajorAt)
open OpenCLTests.RingElementwise (Ty compare report hostTensor hostViewTensor allBits)
open OpenCLTests.RingReduce (mixed mixedC)

namespace OpenCLTests.RingScatter

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.RingScatter: {msg}")

/-- `(i, j) ↦ i + j` on `k × k`, into `2k` elements: strides `(1, 1)`, overlapping. -/
def diagonals (k : Nat) : Layout (h(k).prod h(k)) h(2 * k) where
  offset := .leaf 0
  stride := .prod (.leaf (.leaf 1)) (.leaf (.leaf 1))
  inBounds := by
    intro i hi
    cases i with | prod a b =>
    cases a with | leaf a =>
    cases b with | leaf b =>
    simp at hi
    simp [HTupleMap.eval, HTuple.dot, HTuple.dotWith]
    omega

/-- The number of distinct destinations of a layout. -/
def distinct {r : Rank} {shape : Shape r} {m : Nat} (dstMap : Layout shape h(m)) : Nat := Id.run do
  let mut seen := Array.replicate m false
  let mut cnt := 0
  for hj : j in [0:HTuple.numel shape] do
    let d := (dstMap (IndexType.fromFin (I := FinHTuple shape) ⟨j, hj.upper⟩) : Nat)
    if !seen[d]! then
      seen := seen.set! d true
      cnt := cnt + 1
  return cnt

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL] [CLRoundingSpec K]

/-- Bit for bit against the host spec, with the report. -/
def exact (ty : Ty K) (label : String) (got expected : Buffer K) : IO Unit := do
  let r ← compare ty label got expected
  report label r
  check (r.1 == 0) s!"{label}: {r.1} elements differ from NumLean's ordered spec"

/-- One scatter case with every kind of operand. `csr` says which path the C side must take. -/
def scatterCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {n m : Nat}
    (srcMap : Layout shape h(n)) (dstMap : Layout shape h(m)) (csr : Bool) (launches : Nat := 1) : IO Unit := do
  let label := s!"{ty.label} tensorScatterAdd {tag}"
  let N := HTuple.numel shape
  let srcH := hostTensor ty.gen n 0
  let dstH := hostTensor ty.gen m 7000
  let srcD : (CL K)^[n] ← inside Tensor.ofHost srcH
  let srcBack : Tensor K (Fin n) ← inside Tensor.toHost srcD
  let dstBack : Tensor K (Fin m) ← inside (fun (x : Tensor K (Fin m)) =>
    Tensor.toHost (X := K) (Tensor.ofHost (XCL := CL K) x)) dstH
  let expected := (ArrayType.tensorScatterAdd (Ks := Buffer K) srcBack srcMap dstBack dstMap).data
  let empty := N == 0
  let ndest := distinct dstMap
  let base : OpenCL.Counters := if empty then {} else if csr then
      { kernelLaunches := 1, allocations := 3, bytesUp := 8 * (2 * ndest + 1 + N) }
    else { kernelLaunches := launches }
  let run (d : (CL K)^[m]) : (CL K)^[m] := CLScalar.tensorScatterAdd srcD srcMap d dstMap
  -- exclusive `dst`
  let d0 : (CL K)^[m] ← inside Tensor.ofHost dstH
  let ref ← IO.mkRef (some d0)
  let (res?, d) ← OpenCL.withCounters do ref.modifyGet fun o => (o.map run, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == base) s!"{label}: exclusive counters {repr d} (expected {repr base})"
  let got := res.data.toBuffer
  exact ty label got expected
  -- shared `dst`
  let dS : (CL K)^[m] ← inside Tensor.ofHost dstH
  let (res, d) ← OpenCL.withCounters (inside run dS)
  let expS := { base with allocations := base.allocations + (if empty then 0 else 1) }
  check (d == expS) s!"{label}: shared counters {repr d}"
  exact ty s!"{label} shared" res.data.toBuffer expected
  check (allBits ty dS.data.toBuffer == allBits ty dstH.data) s!"{label}: shared original changed"
  -- host-view `dst`
  let dV : (CL K)^[m] ← hostViewTensor dstH
  let (res, d) ← OpenCL.withCounters (inside run dV)
  let extraA := if empty then 0 else 1
  let extraB := if empty then 0 else m * e
  let expV : OpenCL.Counters := { base with allocations := base.allocations + extraA, bytesUp := base.bytesUp + extraB }
  check (d == expV) s!"{label}: host-view counters {repr d}"
  exact ty s!"{label} host view" res.data.toBuffer expected
  -- `src` unchanged
  check (allBits ty srcD.data.toBuffer == allBits ty srcH.data) s!"{label}: src changed"
  -- determinism: 10 runs on fresh exclusive `dst`
  let bits0 := allBits ty got
  for _ in [0:10] do
    let d1 : (CL K)^[m] ← inside Tensor.ofHost dstH
    let ref ← IO.mkRef (some d1)
    let res? ← ref.modifyGet fun o => (o.map run, none)
    let some res := res? | check false s!"{label}: lost"
    check (allBits ty res.data.toBuffer == bits0) s!"{label}: repeated runs differ"

/-- `src` and `dst` the same tensor: `x[3] := x[3] + Σ x[i]` in order, with `src` the original `x`. -/
def selfCase (ty : Ty K) : IO Unit := do
  let label := s!"{ty.label} tensorScatterAdd src = dst"
  let n := 31
  let xH := hostTensor ty.gen n 0
  let srcMap := Layout.id h(n)
  let dstMap := FinHTupleMap.const h(n) h(n) h(3) (by simp [n])
  let expected := (ArrayType.tensorScatterAdd (Ks := Buffer K) xH srcMap xH dstMap).data
  let x : (CL K)^[n] ← inside Tensor.ofHost xH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (x : (CL K)^[n]) => CLScalar.tensorScatterAdd x srcMap x dstMap) x)
  check (d == { kernelLaunches := 1, allocations := 4, bytesUp := 8 * (2 * 1 + 1 + n) })
    s!"{label}: counters {repr d} (CSR and a copy of dst)"
  exact ty label res.data.toBuffer expected
  check (allBits ty x.data.toBuffer == allBits ty xH.data) s!"{label}: the original changed"

/-- All cases for one scalar type. -/
def runType (ty : Ty K) : IO Unit := do
  for n in [0, 1, 31, 4096, 1000000] do
    scatterCase (KCL := KCL) ty s!"contiguous n={n}" (Layout.id h(n)) (Layout.id h(n)) false
      (launches := if n == 0 then 0 else 1)
    scatterCase (KCL := KCL) ty s!"all into one n={n}" (Layout.id h(n))
      (FinHTupleMap.const h(n) h(5) h(2) (by simp)) (n > 1)  -- one index is injective: the fast path
  -- injective: strided, transposed, rank 5 (host loop)
  scatterCase (KCL := KCL) ty "strided" (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.strided1D (n := 45) 1 2 (by omega)) false
  scatterCase (KCL := KCL) ty "transposed 5x7" (rowMajorAt h(5, 7) 40 3 (by decide))
    (colMajorAt h(5, 7) 39 4 (by decide)) false
  scatterCase (KCL := KCL) ty "rank 5 host loop" (rowMajorAt h(3, 2, 3, 2, 2) 80 5 (by decide))
    (colMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide)) false (launches := 3)
  -- broadcast destinations: sums over the columns (`fstMap`) and over the rows (`sndMap`)
  scatterCase (KCL := KCL) ty "row sums 4x6" (rowMajorAt (h(4).prod h(6)) 30 1 (by decide))
    ((Layout.contiguous1D (len := 4) (n := 6) 1 (by omega)).comp (FinHTupleMap.fstMap h(4) h(6))) true
  scatterCase (KCL := KCL) ty "column sums 4x6" (rowMajorAt (h(4).prod h(6)) 30 1 (by decide))
    ((Layout.contiguous1D (len := 6) (n := 8) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6))) true
  scatterCase (KCL := KCL) ty "row sums 1000x1000" (rowMajorAt (h(1000).prod h(1000)) 1000000 0 (by decide))
    ((Layout.contiguous1D (len := 1000) (n := 1000) 0 (by omega)).comp (FinHTupleMap.fstMap h(1000) h(1000))) true
  scatterCase (KCL := KCL) ty "column sums 1000x1000" (colMajorAt (h(1000).prod h(1000)) 1000000 0 (by decide))
    ((Layout.contiguous1D (len := 1000) (n := 1000) 0 (by omega)).comp (FinHTupleMap.sndMap h(1000) h(1000))) true
  -- overlapping affine: `(i, j) ↦ i + j`
  scatterCase (KCL := KCL) ty "diagonals 50x50" (rowMajorAt (h(50).prod h(50)) 2500 0 (by decide))
    (diagonals 50) true
  scatterCase (KCL := KCL) ty "diagonals 1000x1000" (rowMajorAt (h(1000).prod h(1000)) 1000000 0 (by decide))
    (diagonals 1000) true
  selfCase (KCL := KCL) ty

end Cases

def f32Ty : Ty Float32 := { label := "Float32", comps := fun x => #[.f32 x], gen := mixed, scalar := 1 }

def f64Ty : Ty Float64 := OpenCLTests.RingReduce.f64Ty

def c64Ty : Ty Complex64 := OpenCLTests.RingReduce.c64Ty

def c32Ty : Ty Complex32 :=
  { label := "Complex32", comps := fun z => #[.f32 z.re, .f32 z.im], gen := mixedC, scalar := ⟨1, 0⟩ }

/-- Prints (does not check) the time of one CSR-path call at `10^6` (host CSR construction, uploads and
enqueue; no sync) and of the fast path, the median of five. -/
def measureCsr : IO Unit := do
  let n := 1000000
  let srcH : Tensor Float32 (Fin n) := hostTensor mixed n 0
  let src : Tensor CLFloat32 (Fin n) ← inside Tensor.ofHost srcH
  let time (dstMap : Layout h(n) h(n)) : IO Float := do
    let mut ts : Array Float := #[]
    for _ in [0:5] do
      let d : Tensor CLFloat32 (Fin n) ← inside Tensor.ofHost srcH
      let ref ← IO.mkRef (some d)
      let t0 ← IO.monoNanosNow
      let res? ← ref.modifyGet fun o =>
        (o.map fun d => CLScalar.tensorScatterAdd src (Layout.id h(n)) d dstMap, none)
      let t1 ← IO.monoNanosNow
      if let some res := res? then discard <| inside (fun (t : Tensor CLFloat32 (Fin n)) => t.data.toBuffer.size) res
      ts := ts.push ((t1 - t0).toFloat / 1e6)
    return (ts.qsort (· < ·))[2]!
  -- everything into element 0: the CSR path (one destination of 10^6 sources)
  let csrMap : Layout h(n) h(n) := FinHTupleMap.const h(n) h(n) h(0) (by simp [n])
  let tc ← time csrMap
  let tf ← time (Layout.id h(n))
  IO.println s!"RingScatter: measure n=10^6 Float32: CSR path call (host CSR + uploads + enqueue, no sync) {tc} ms; fast path call {tf} ms"

def run : IO Unit := do
  runType (KCL := CLFloat32) f32Ty
  runType (KCL := CLComplex32) c32Ty
  runType (KCL := CLFloat64) f64Ty
  runType (KCL := CLComplex64) c64Ty
  measureCsr
  IO.println "OpenCLTests.RingScatter: ok"

end OpenCLTests.RingScatter
