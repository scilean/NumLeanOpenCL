/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLean.Tensor.Notation
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.RingElementwise
import OpenCLTests.RingReduce
import OpenCLTests.TensorTypeKernels
import OpenCLTests.EndToEnd
import OpenCLTests.RingGemv

/-!
# End to end: `matVecMul`, `matMul`, `gather`, `scatterAdd` and slices on `(CL Float32)^[…]`, through NumLean's API

Only NumLean's own functions are applied to the device tensors: `Tensor.matVecMul A x`, `Tensor.vecMatMul x A`,
`Tensor.matMul A B`, `Tensor.gather x map` (a `LookupMap` from `LookupMap.mk?`), the scatter-add through layouts
(`TensorScatterAddOps.tensorScatterAdd`),
`Tensor.View.scatterAdd`, the views `x[2:7]&`, `A[1:5, 2:7]&`, `A[:, 3]&`, `A[2, :]&`, `View.extract`,
`InjectiveView.set`/`fill`, `View.matVecMul` and `inner (CL Float32)`. No `CLScalar.*` wrapper and no
`TensorRingOps.*` method. The reference is the same expression on `Float32^[…]` on the host (data of
`OpenCLTests.EndToEnd.gen`: mixed exponents, `-0`, subnormals), the device operands being made by `Tensor.ofHost`
of the same host tensors.

**Comparisons.**
* `gather`, `scatterAdd`, `View.scatterAdd` and the slice operations (`extract`, `set`, `fill`) are compared
  **bit for bit**; any mismatch fails. Scatter-add adds in NumLean's order in both paths, gather copies.
* `matVecMul`, `vecMatMul` and `matMul` (the instance is NumLean's kernel language since 2026-11-22: lanes and
  fused multiply-adds): **bit for bit the kernels interpreted on the host** (`KernelLang.tensorRingOpsByLanes` on
  `Buffer Float32`), and within the GEMV bound `2·γ(c+4)·W_i + (c+4)·2·2^-126` of NumLean's sequential result
  (`instTensorRingOpsOfArrayType`, `W_i = Σ|A||x|` over the `c` terms of output `i`; for `matMul` `c = k`). The
  bitwise comparison with the sequential result and the largest ulp distance are printed. (Before, the
  hand-written kernels, whose short rows and products were NumLean's order bit for bit.)
* `inner` of an extracted row: the sanity bound `OpenCLTests.RingReduce.seqBound`.

**Counters.** The exact `OpenCL.Counters` delta of each expression on exclusive device operands is asserted
(the table of `docs/design/overview.md`, "What the operations cost"), always with `hostSyncs = 0`, `bytesDown = 0` and
`scalarTransfers = 0`; the readback of the result (`Tensor.toHost`) is exactly one sync and `4·N` bytes down.
Each case is run twice on fresh operands and must give identical bits. Operands go through `inside` and the
exclusive ones come out of an `IO.Ref` (`modifyGet`), so nothing is a closed term. A failed counter assertion is
collected and reported at the end of the group, so that one run shows all of them.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.RingElementwise (ulpDist)
open OpenCLTests.RingReduce (gamma seqBound)
open OpenCLTests.EndToEnd (gen cnt pretty)
open OpenCLTests.TensorTypeKernels (rowMajorAt colMajorAt pushTable)

namespace OpenCLTests.EndToEndMatrix

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.EndToEndMatrix: {msg}")

/-- Counter assertions that failed; reported together at the end of `run`. -/
initialize failures : IO.Ref (Array String) ← IO.mkRef #[]

def expectC (tag : String) (got want : OpenCL.Counters) : IO Unit :=
  unless got == want do
    failures.modify (·.push s!"{tag}: counters {pretty got}, expected {pretty want}")

abbrev Vec (n : Nat) := (CL Float32)^[n]
abbrev Mat (m n : Nat) := (CL Float32)^[m, n]

def hostVec (n seed : Nat) : Float32^[n] := Tensor.ofFn fun i => gen (seed + i.val)

def hostMat (m n seed : Nat) : Float32^[m, n] := Tensor.ofFn fun i => gen (seed + n * i.1.val + i.2.val)

/-- The device tensor with the data of `t`. -/
def up {J : Type} {nJ : Nat} [IndexType J nJ] (t : Float32^[J]) : IO ((CL Float32)^[J]) :=
  inside Tensor.ofHost t

/-- `f a` on a fresh exclusive operand, evaluated inside the counted action. -/
def evalCounted {α β : Type} (mk : IO α) (f : α → β) : IO (β × OpenCL.Counters) := do
  let a ← mk
  let cell ← IO.mkRef (some a)
  let (r?, d) ← OpenCL.withCounters do cell.modifyGet fun o => (o.map f, none)
  let some r := r? | throw (IO.userError "OpenCLTests.EndToEndMatrix: operands lost")
  return (r, d)

def bitsOf (a : Array Float32) : Array UInt32 := a.map Float32.toBits

/-- Number of elements whose bits differ and the largest ulp distance. -/
def diff (got ref : Array Float32) : Nat × Nat := Id.run do
  let mut mism := 0
  let mut maxUlp := 0
  for i in [0:got.size] do
    if got[i]!.toBits != ref[i]!.toBits then mism := mism + 1
    maxUlp := max maxUlp (ulpDist got[i]! ref[i]!)
  return (mism, maxUlp)

/-- A tensor-valued expression: its counters, the readback (one sync, `4N` bytes down), a second run on
fresh operands with the same bits. Returns the elements. -/
def runTensor {α : Type} {J : Type} {nJ : Nat} [IndexType J nJ] (label : String) (mk : IO α)
    (f : α → (CL Float32)^[J]) (want : OpenCL.Counters) : IO (Array Float32) := do
  let once : IO (Array Float32 × OpenCL.Counters × OpenCL.Counters) := do
    let (r, d) ← evalCounted mk f
    let (back, d2) ← OpenCL.withCounters
      (inside (fun (t : (CL Float32)^[J]) => (Tensor.toHost (X := Float32) t : Float32^[J])) r)
    return (back.data.toArray, d, d2)
  let (out, d, d2) ← once
  expectC label d want
  expectC s!"{label} readback" d2 (if nJ == 0 then {} else { hostSyncs := 1, bytesDown := 4 * nJ })
  check (out.size == nJ) s!"{label}: {out.size} elements, expected {nJ}"
  let (out2, d', _) ← once
  expectC s!"{label} (second run)" d' want
  check (bitsOf out2 == bitsOf out) s!"{label}: a second run on fresh operands gives other bits"
  IO.println s!"EndToEndMatrix: {label}: {pretty d}; readback syncs={d2.hostSyncs} down={d2.bytesDown}"
  return out

/-- Bit for bit; any mismatch fails. -/
def exactEq (label : String) (got ref : Array Float32) : IO Unit := do
  check (got.size == ref.size) s!"{label}: size {got.size}, expected {ref.size}"
  let (mism, _) := diff got ref
  check (mism == 0) s!"{label}: {mism} of {got.size} elements differ from the host bitwise"
  IO.println s!"EndToEndMatrix: {label}: bit for bit equal to the host"

/-- Within `tol` ulp; the bitwise mismatches and the largest ulp are printed. -/
def ulpEq (label : String) (tol : Nat) (got ref : Array Float32) : IO Unit := do
  check (got.size == ref.size) s!"{label}: size {got.size}, expected {ref.size}"
  let (mism, maxUlp) := diff got ref
  check (maxUlp ≤ tol) s!"{label}: {mism} elements differ, max {maxUlp} ulp > {tol}"
  IO.println s!"EndToEndMatrix: {label}: {mism} bitwise mismatches, max {maxUlp} ulp"

def tiny : Float := Float.ofScientific 1175494350822287507968736537222245677819 true 76

/-- The GEMV sanity bound against NumLean's sequential result (`α = 1`, `β = 0`): per output `i`,
`|gpu − seq| ≤ 2·γ(c+4)·W_i + (c+4)·2·2^-126`. Prints the worst ratio `|gpu − seq| / W_i`. -/
def gemvBound (label : String) (c : Nat) (W : Array Float) (got seq : Array Float32) : IO Unit := do
  check (got.size == seq.size && got.size == W.size) s!"{label}: sizes differ"
  let mut worst := 0.0
  for i in [0:got.size] do
    let d := (got[i]!.toFloat - seq[i]!.toFloat).abs
    let b := 2 * gamma (c + 4) * W[i]! + (c + 4).toFloat * 2 * tiny
    check (d ≤ b) s!"{label}: output {i}: |gpu - seq| = {d} > bound {b}"
    if b > 0 then worst := max worst (d / b)
  let (mism, maxUlp) := diff got seq
  IO.println s!"EndToEndMatrix: {label}: long rows (c = {c}): worst |gpu - seq| / bound = {worst}; {mism} bitwise mismatches, max {maxUlp} ulp"

/-- `W_i = Σ_j |A_ij|·|x_j|` of `A x`. -/
def rowW (A x : Array Float32) (m n : Nat) : Array Float :=
  Array.ofFn (n := m) fun i => Id.run do
    let mut s := 0.0
    for j in [0:n] do
      s := s + (A[i.val * n + j]!).toFloat.abs * (x[j]!).toFloat.abs
    return s

/-- `W_j = Σ_i |x_i|·|A_ij|` of `x A`. -/
def colW (A x : Array Float32) (m n : Nat) : Array Float :=
  Array.ofFn (n := n) fun j => Id.run do
    let mut s := 0.0
    for i in [0:m] do
      s := s + (A[i * n + j.val]!).toFloat.abs * (x[i]!).toFloat.abs
    return s

/-! ### `matVecMul`, `vecMatMul`, `matMul` -/

/-- NumLean's `matVecMul`/`vecMatMul`/`matMul` write a fresh output (`tensorGemvNew`/`tensorGemmNew`): one launch
into a fresh output that it stores entirely (`Ops.gemvNewByLanes`, `Ops.gemmNewByBlocks`; the operands read through their
layouts, nothing gathered, nothing filled). Re-pinned 2026-11-22 (the instance is NumLean's kernel language; the
hand-written kernels split wide GEMVs and long GEMMs, `OpenCLTests.RingGemv.gemvSplitExtra`). -/
def gemvCounters (m : Nat) : OpenCL.Counters :=
  if m == 0 then {} else cnt 1 1

/-- `W_ij = Σ_k |A_ik|·|B_kj|` of `A B`. -/
def mmW (A B : Array Float32) (m k n : Nat) : Array Float :=
  Array.ofFn (n := m * n) fun e => Id.run do
    let i := e.val / n
    let j := e.val % n
    let mut s := 0.0
    for t in [0:k] do
      s := s + (A[i * k + t]!).toFloat.abs * (B[t * n + j]!).toFloat.abs
    return s

def matVecCase (m n : Nat) : IO Unit := do
  let AH := hostMat m n 0
  let xH := hostVec n 5000
  let seq := (letI : TensorRingOps (Buffer Float32) Float32 := instTensorRingOpsOfArrayType;
    Tensor.matVecMul AH xH).data.toArray
  let kref := (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes;
    Tensor.matVecMul AH xH).data.toArray
  let label := s!"matVecMul {m}x{n}"
  let got ← runTensor label (do return (← up AH, ← up xH))
    (fun (p : Mat m n × Vec n) => Tensor.matVecMul p.1 p.2) (gemvCounters m)
  exactEq s!"{label} (= the kernels interpreted on the host)" got kref
  gemvBound label n (rowW AH.data.toArray xH.data.toArray m n) got seq

def vecMatCase (m n : Nat) : IO Unit := do
  let AH := hostMat m n 0
  let xH := hostVec m 5000
  let seq := (letI : TensorRingOps (Buffer Float32) Float32 := instTensorRingOpsOfArrayType;
    Tensor.vecMatMul xH AH).data.toArray
  let kref := (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes;
    Tensor.vecMatMul xH AH).data.toArray
  let label := s!"vecMatMul {m}x{n}"
  let got ← runTensor label (do return (← up xH, ← up AH))
    (fun (p : Vec m × Mat m n) => Tensor.vecMatMul p.1 p.2) (gemvCounters n)
  exactEq s!"{label} (= the kernels interpreted on the host)" got kref
  gemvBound label m (colW AH.data.toArray xH.data.toArray m n) got seq

def matMulCase (m k n : Nat) : IO Unit := do
  let AH := hostMat m k 0
  let BH := hostMat k n 7000
  let seq := (letI : TensorRingOps (Buffer Float32) Float32 := instTensorRingOpsOfArrayType;
    Tensor.matMul AH BH).data.toArray
  let kref := (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes;
    Tensor.matMul AH BH).data.toArray
  let label := s!"matMul {m}x{k}x{n}"
  let got ← runTensor label (do return (← up AH, ← up BH))
    (fun (p : Mat m k × Mat k n) => Tensor.matMul p.1 p.2) (gemvCounters (m * n))
  exactEq s!"{label} (= the kernels interpreted on the host)" got kref
  gemvBound label k (mmW AH.data.toArray BH.data.toArray m k n) got seq

def matrices : IO Unit := do
  for (m, n) in [(1, 1), (17, 33), (5, 127), (5, 128), (31, 4096), (1000, 1000)] do
    matVecCase m n
  for (m, n) in [(1, 1), (17, 33), (127, 5), (128, 5), (4096, 31), (1000, 1000)] do
    vecMatCase m n
  for (m, k, n) in [(1, 1, 1), (17, 33, 9), (64, 300, 50), (256, 256, 256)] do
    matMulCase m k n

/-! ### `gather` and `scatterAdd` -/

/-- `Tensor.gather` of a vector of 13 elements through a `LookupMap` of `m` entries (a table of `m * 4` bytes, in
32-bit words, is uploaded per call). -/
def gatherCase (m : Nat) : IO Unit := do
  let n := 13
  let xH := hostVec n 0
  let some map := OpenCLTests.TensorTypeKernels.lookupOf? m n (pushTable ((List.range m).map fun i => (i * 7 + 3) % n))
    | throw (IO.userError "OpenCLTests.EndToEndMatrix: invalid table")
  let ref := (Tensor.gather xH map).data.toArray
  let label := s!"gather m={m}"
  let got ← runTensor label (up xH) (fun (x : Vec n) => Tensor.gather x map)
    (if m == 0 then {} else cnt 1 2 (4 * m))
  exactEq label got ref

/-- `Tensor.scatterAdd` of `n` sources through the layouts, into a destination of `m` elements. -/
def scatterCase {r : Rank} {shape : Shape r} {n m : Nat} (label : String) (srcMap : Layout shape h(n))
    (dstMap : Layout shape h(m)) (want : OpenCL.Counters) : IO Unit := do
  let srcH := hostVec n 0
  let dstH := hostVec m 7000
  let ref := (TensorScatterAddOps.tensorScatterAdd (Ks := Buffer Float32) srcH srcMap dstH dstMap).data.toArray
  let got ← runTensor label (do return (← up srcH, ← up dstH))
    (fun (p : Vec n × Vec m) => TensorScatterAddOps.tensorScatterAdd (Ks := CLBuffer Float32) p.1 srcMap p.2 dstMap) want
  exactEq label got ref

/-- A scatter-add with repeated destinations (`ndest` distinct destinations, `N` sources): one launch of NumLean's
`scatterRedN` (one work item per destination, its contributions in order; `Kernel/Scatter.lean`), nothing
allocated or uploaded. Re-pinned 2026-11-22: the hand-written kernel built a CSR on the host, 3 allocations and
`8·(2·ndest + 1 + N)` bytes up. -/
def csr (_ndest _N : Nat) : OpenCL.Counters := cnt 1 0

/-- Row sums of an `r × c` matrix (stored row-major in `r * c` elements) into `r` elements. -/
def rowSums (r c : Nat) : IO Unit :=
  scatterCase (n := r * c) (m := r) s!"scatterAdd row sums {r}x{c} (repeated destinations)"
    (rowMajorAt (h(r).prod h(c)) (r * c) 0 (by simp [HTuple.numel]))
    ((Layout.contiguous1D (len := r) (n := r) 0 (by omega)).comp (FinHTupleMap.fstMap h(r) h(c)))
    (csr r (r * c))

def scatters : IO Unit := do
  for n in [31, 4096, 1000000] do
    scatterCase (n := n) (m := n) s!"scatterAdd contiguous n={n} (fast path)" (Layout.id h(n)) (Layout.id h(n))
      (cnt 1 0)
    scatterCase (n := n) (m := 5) s!"scatterAdd all into one n={n} (repeated destinations)" (Layout.id h(n))
      (FinHTupleMap.const h(n) h(5) h(2) (by simp)) (csr 1 n)
  rowSums 64 64
  rowSums 1000 1000
  -- the fallback: a destination that does not move along two axes that the normalisation cannot merge (the
  -- middle index `j` of `(i, j, k)`), where NumLean's plan does not apply (`ScatterAdd.ok` is false): the
  -- hand-written kernel runs, the host-built CSR (3 allocations, `8·(2·ndest + 1 + N)` bytes up), exact
  let (a, b, c) := (8, 16, 8)
  scatterCase (n := a * b * c) (m := b) s!"scatterAdd middle axis {a}x{b}x{c} (fallback: the hand-written CSR)"
    (rowMajorAt ((h(a).prod h(b)).prod h(c)) (a * b * c) 0 (by simp [HTuple.numel]))
    ((Layout.contiguous1D (len := b) (n := b) 0 (by omega)).comp
      ((FinHTupleMap.sndMap h(a) h(b)).comp (FinHTupleMap.fstMap (h(a).prod h(b)) h(c))))
    (cnt 1 3 (8 * (2 * b + 1 + a * b * c)))

def gathers : IO Unit := do
  for m in [0, 7, 1000] do gatherCase m

/-! ### Views and slices -/

/-- A scalar-valued expression: counters, the readback (one sync, 4 bytes, one scalar transfer), the value. -/
def runScalar {α : Type} (label : String) (mk : IO α) (f : α → CL Float32) (want : OpenCL.Counters) :
    IO Float32 := do
  let (s, d) ← evalCounted mk f
  expectC label d want
  let (v, d1) ← OpenCL.withCounters (inside (fun (s : CL Float32) => (OpenCLType.toHost s : Float32)) s)
  expectC s!"{label} readback" d1 { hostSyncs := 1, bytesDown := 4, scalarTransfers := 1 }
  IO.println s!"EndToEndMatrix: {label}: {pretty d}; readback syncs={d1.hostSyncs} down={d1.bytesDown}"
  return v

/-- Building a slice counts nothing; `View.extract` costs `extractCost`: 2 launches and 2 allocations for a
contiguous layout, 0 launches and `1 + k` allocations for `k` elements of any other (NumLean's
per-element path); the result equals the host's bitwise. -/
def sliceCase {I J : Type} {nI nJ : Nat} [IndexType I nI] [IndexType J nJ] (label : String)
    (extractCost : OpenCL.Counters)
    (hx : Float32^[I]) (dev : (CL Float32)^[I] → (CL Float32)^[J]) (host : Float32^[I] → Float32^[J]) :
    IO Unit := do
  let got ← runTensor label (up hx) dev extractCost
  exactEq label got (host hx).data.toArray

/-- `InjectiveView.set`: one `copySlice` launch into an exclusive destination. -/
def setCase {I : Type} {nI : Nat} [IndexType I nI] (label : String) (hdst hsrc : Float32^[I])
    (op : Tensor (CL Float32) I → Tensor (CL Float32) I → Tensor (CL Float32) I)
    (hop : Float32^[I] → Float32^[I] → Float32^[I]) : IO Unit := do
  let got ← runTensor label (do return (← up hdst, ← up hsrc))
    (fun (p : Tensor (CL Float32) I × Tensor (CL Float32) I) => op p.1 p.2) (cnt 1 0)
  exactEq label got (hop hdst hsrc).data.toArray

def slices : IO Unit := do
  let v := hostVec 10 0
  let a := hostMat 6 8 500
  sliceCase "slice x[2:7]& extract" (cnt 2 2) v (fun x => (x[2:7]&).toView.extract) (fun x => (x[2:7]&).toView.extract)
  sliceCase "slice A[1:5, 2:7]& extract" (cnt 0 21) a (fun x => (x[1:5, 2:7]&).toView.extract)
    (fun x => (x[1:5, 2:7]&).toView.extract)
  sliceCase "slice A[:, 3]& extract" (cnt 0 7) a (fun x => (x[:, 3]&).toView.extract) (fun x => (x[:, 3]&).toView.extract)
  sliceCase "slice A[2, :]& extract" (cnt 2 2) a (fun x => (x[2, :]&).toView.extract) (fun x => (x[2, :]&).toView.extract)
  -- set between slices (exclusive destination: in place)
  let b := hostMat 6 8 900
  setCase "InjectiveView.set dst[1:6]& := src[2:7]&" (hostVec 10 100) v
    (fun dst src => (InjectiveView.set (dst[1:6]&) (src[2:7]&).toView).data)
    (fun dst src => (InjectiveView.set (dst[1:6]&) (src[2:7]&).toView).data)
  setCase "InjectiveView.set dst[1:4, 2:6]& := src[2:5, 1:5]&" b a
    (fun dst src => (InjectiveView.set (dst[1:4, 2:6]&) (src[2:5, 1:5]&).toView).data)
    (fun dst src => (InjectiveView.set (dst[1:4, 2:6]&) (src[2:5, 1:5]&).toView).data)
  setCase "InjectiveView.set dst[:, 3]& := src[:, 5]&" b a
    (fun dst src => (InjectiveView.set (dst[:, 3]&) (src[:, 5]&).toView).data)
    (fun dst src => (InjectiveView.set (dst[:, 3]&) (src[:, 5]&).toView).data)
  -- fill with a host scalar: `replicate` + `copySlice`
  let s : Float32 := gen 77
  let got ← runTensor "InjectiveView.fill y[1:6]& 77 (host scalar)" (up (hostVec 10 100))
    (fun (x : Vec 10) => (InjectiveView.fill (x[1:6]&) (OpenCLType.toDevice s : CL Float32)).data) (cnt 2 1)
  exactEq "InjectiveView.fill (host scalar)" got
    (InjectiveView.fill ((hostVec 10 100)[1:6]&) s).data.data.toArray
  -- fill with a pending scalar, element 3 of another device vector (one more allocation: the copy)
  let w := hostVec 10 0
  let got ← runTensor "InjectiveView.fill y[1:6]& v[3] (pending scalar)" (do return (← up (hostVec 10 100), ← up w))
    (fun (p : Vec 10 × Vec 10) => (InjectiveView.fill (p.1[1:6]&) p.2[(3 : Fin 10)]).data) (cnt 2 2)
  exactEq "InjectiveView.fill (pending scalar)" got
    (InjectiveView.fill ((hostVec 10 100)[1:6]&) w[(3 : Fin 10)]).data.data.toArray

/-- Slices feeding the algebra and views in `scatterAdd`. -/
def algebra : IO Unit := do
  -- a `matVecMul` result written into a row of another matrix
  let AH := hostMat 17 33 0
  let xH := hostVec 33 5000
  let BH := hostMat 5 17 900
  let got ← runTensor "B[2, :]& := A x (matVecMul into a row slice)"
    (do return (← up AH, ← up xH, ← up BH))
    (fun (p : Mat 17 33 × Vec 33 × Mat 5 17) =>
      (InjectiveView.set (p.2.2[2, :]&) (Tensor.matVecMul p.1 p.2.1).asView).data) (cnt 2 1)
  -- the reference: the kernels of the instance interpreted on the host (since 2026-11-22; before, NumLean's loop)
  exactEq "B[2, :]& := A x" got
    (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes;
      InjectiveView.set (BH[2, :]&) (Tensor.matVecMul AH xH).asView).data.data.toArray
  -- `matVecMul` of a submatrix view with a vector slice: short rows (5 terms), bit for bit the kernels interpreted
  -- on the host
  let A2 := hostMat 6 8 500
  let x2 := hostVec 8 11
  let got ← runTensor "View.matVecMul A[1:5, 2:7]& x[0:5]& (short rows)" (do return (← up A2, ← up x2))
    (fun (p : Mat 6 8 × Vec 8) => View.matVecMul (p.1[1:5, 2:7]&).toView (p.2[0:5]&).toView) (cnt 1 1)
  exactEq "View.matVecMul A[1:5, 2:7]& x[0:5]&" got
    (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes;
      View.matVecMul (A2[1:5, 2:7]&).toView (x2[0:5]&).toView).data.toArray
  -- the same with 270 terms per row: within the GEMV bound of NumLean's sequential result
  let A3 := hostMat 40 300 0
  let x3 := hostVec 300 3
  let got ← runTensor "View.matVecMul A[2:34, 10:280]& x[5:275]& (long rows)" (do return (← up A3, ← up x3))
    (fun (p : Mat 40 300 × Vec 300) => View.matVecMul (p.1[2:34, 10:280]&).toView (p.2[5:275]&).toView)
    (cnt 1 1)
  let subA := (A3[2:34, 10:280]&).toView.extract
  let subx := (x3[5:275]&).toView.extract
  gemvBound "View.matVecMul A[2:34, 10:280]& x[5:275]&" 270
    (rowW subA.data.toArray subx.data.toArray 32 270) got
    (letI : TensorRingOps (Buffer Float32) Float32 := instTensorRingOpsOfArrayType;
      View.matVecMul (A3[2:34, 10:280]&).toView (x3[5:275]&).toView).data.toArray
  -- a row extracted from a matrix (2 launches, 2 allocations), then `inner` with a vector: one launch of the
  -- generated reduction into its output, which is the pending scalar (`Kernel/RingInstance.lean`; before, the two
  -- launches of the hand-written one)
  let rowH := (A2[2, :]&).toView.extract
  let yH := hostVec 8 21
  let v ← runScalar "inner (A[2, :]&).extract y" (do return (← up A2, ← up yH))
    (fun (p : Mat 6 8 × Vec 8) => inner (CL Float32) (p.1[2, :]&).toView.extract p.2) (cnt 3 3)
  let seq : Float32 := inner Float32 rowH yH
  let W := (rowH.data.toArray.zip yH.data.toArray).foldl (fun acc (a, b) => acc + a.toFloat.abs * b.toFloat.abs) 0
  check ((v.toFloat - seq.toFloat).abs ≤ seqBound 8 W) s!"inner of an extracted row: {v} vs {seq}"
  IO.println s!"EndToEndMatrix: inner of an extracted row: gpu {v} seq {seq}, {ulpDist v seq} ulp"
  -- `View.scatterAdd` on vector slices (injective destination: the fast path)
  let x := hostVec 4096 0
  let y := hostVec 4096 7000
  let got ← runTensor "View.scatterAdd x[100:4000]& y[50:3950]& (fast path)" (do return (← up x, ← up y))
    (fun (p : Vec 4096 × Vec 4096) => Tensor.View.scatterAdd (p.1[100:4000]&).toView (p.2[50:3950]&).toView)
    (cnt 1 0)
  exactEq "View.scatterAdd slices" got
    (Tensor.View.scatterAdd (x[100:4000]&).toView (y[50:3950]&).toView).data.toArray
  -- row sums through views: a 64×64 source view and a broadcast destination view (repeated destinations)
  let src := hostVec 4096 0
  let dst := hostVec 64 7000
  let srcL : Layout (h(64).prod h(64)) h(4096) := rowMajorAt (h(64).prod h(64)) 4096 0 (by simp [HTuple.numel])
  let dstL : Layout (h(64).prod h(64)) h(64) :=
    (Layout.contiguous1D (len := 64) (n := 64) 0 (by omega)).comp (FinHTupleMap.fstMap h(64) h(64))
  let got ← runTensor "View.scatterAdd row sums 64x64 (mkView, repeated destinations)" (do return (← up src, ← up dst))
    (fun (p : Vec 4096 × Vec 64) =>
      Tensor.View.scatterAdd (J := Fin 64 × Fin 64) (p.1.mkView srcL) (p.2.mkView dstL))
    (csr 64 4096)
  exactEq "View.scatterAdd row sums" got
    (Tensor.View.scatterAdd (J := Fin 64 × Fin 64) (src.mkView srcL) (dst.mkView dstL)).data.toArray

def run : IO Unit := do
  matrices
  gathers
  scatters
  slices
  algebra
  let fs ← failures.get
  unless fs.isEmpty do
    for f in fs do IO.eprintln s!"EndToEndMatrix: {f}"
    throw (IO.userError s!"OpenCLTests.EndToEndMatrix: {fs.size} counter assertions failed")
  IO.println "OpenCLTests.EndToEndMatrix: ok"

end OpenCLTests.EndToEndMatrix
