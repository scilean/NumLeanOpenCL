/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLean.Tensor.Notation
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTransfer
import OpenCLTests.TensorTypeKernels

/-!
# Counter checks: slicing, `set`/`fill`, `gather`, `reshape` and `View.extract` on `(CL Float32)^[…]`

Each expression on device tensors is compared bitwise with the same expression on host tensors
(`Float32^[…]`, NaN, ±0 and subnormals included) and its counters are asserted exactly. None of them
syncs, reads back or transfers a scalar (`hostSyncs`, `bytesDown`, `scalarTransfers` are 0 in every
assertion); bytes go up only for `gather` tables.

| expression | launches | allocations | bytes up |
|---|---|---|---|
| `x[…]&` (a slice of a vector or matrix) | 0 | 0 | 0 |
| `reshape`, `reindex`, `curry`, `uncurry` | 0 | 0 | 0 |
| `InjectiveView.set` (exclusive destination) | 1 (`copySlice`) | 0 | 0 |
| `InjectiveView.set` (shared destination) | 1 | 1 (device copy) | 0 |
| `InjectiveView.fill` (a scalar) | 2 (`replicate`, `copySlice`) | 1 (the replicated source) | 0 |
| `Tensor.gather` (flat and nested) | 1 (`copyGather`) | 2 (result, table) | `m * 4` (32-bit entries) |
| `View.extract` of a contiguous layout | 2 (`replicate`, `copyRange`) | 2 (first element, result) | 0 |
| `View.extract` of `k` elements, otherwise | 0 | `1 + k` | 0 |

`View.extract` is the exception: it does not go through `TensorType`. NumLean's fixed
`implemented_by` body is `ArrayType.layoutGatherImpl`. A contiguous layout is one `copyRange` into
`replicate` of its first element. Any other is one `emptyWithCapacity` (1 allocation) and, per
element, one `ofElem` (a device scalar, 1 allocation) and one `pushElem` of that pending scalar (a
device copy, no allocation). No host traffic.
-/

open NumLean Tensor

namespace OpenCLTests.TensorTypeCounts

open OpenCLTests.CLBuffer (inside sameElems)
open OpenCLTests.TensorTransfer (f32)

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.TensorTypeCounts: {msg}")

/-- The counters must be exactly `want`; `hostSyncs`, `bytesDown` and `scalarTransfers` are 0 in
every `want` used here. -/
def expect (label : String) (d want : OpenCL.Counters) : IO Unit :=
  check (d == want) s!"{label}: counters {repr d}, expected {repr want}"

def hostVec (n seed : Nat) : Float32^[n] := Tensor.ofFn fun i => f32 (seed + i.val)
def hostMat (m n seed : Nat) : Float32^[m, n] :=
  Tensor.ofFn fun i => f32 (seed + n * i.1.val + i.2.val)

abbrev CLVec (n : Nat) := (CL Float32)^[n]
abbrev CLMat (m n : Nat) := (CL Float32)^[m, n]

/-- The device tensor with the data of `x`. -/
def toDev {I : Type} {nI : Nat} [IndexType I nI] (x : Float32^[I]) : (CL Float32)^[I] :=
  Tensor.ofHost x

/-- A device tensor and a host tensor hold the same bits. -/
def same {I : Type} {nI : Nat} [IndexType I nI] (d : (CL Float32)^[I]) (h : Float32^[I]) : Bool :=
  sameElems d.data.toBuffer h.data

/-- A slice: building the view counts nothing; `View.extract` of it equals the host's bitwise and costs
`extractCost`. -/
def sliceCase {I J : Type} {nI nJ : Nat} [IndexType I nI] [IndexType J nJ] (label : String)
    (extractCost : OpenCL.Counters)
    {V W : Type} (hx : Float32^[I]) (mkDev : (CL Float32)^[I] → V) (extDev : V → (CL Float32)^[J])
    (mkHost : Float32^[I] → W) (extHost : W → Float32^[J]) : IO Unit := do
  let dx : (CL Float32)^[I] ← inside toDev hx
  let (v, d) ← OpenCL.withCounters (inside mkDev dx)
  expect s!"{label}: building the slice" d {}
  let (e, d) ← OpenCL.withCounters (inside extDev v)
  expect s!"{label}: View.extract" d extractCost
  check (same e (extHost (mkHost hx))) s!"{label}: View.extract differs from the host"

/-- `View.extract` of a contiguous layout: `replicate` of its first element, then one `copyRange`. -/
def contiguousCost : OpenCL.Counters := { kernelLaunches := 2, allocations := 2 }

/-- `View.extract` of `k` elements of any other layout: the result, and one device scalar per element. -/
def elementwiseCost (k : Nat) : OpenCL.Counters := { allocations := 1 + k }

def slices : IO Unit := do
  let v := hostVec 10 0
  let a := hostMat 6 8 500
  sliceCase "vector x[2:7]" contiguousCost v (fun x => x[2:7]&) (fun w => w.toView.extract)
    (fun x => x[2:7]&) (fun w => w.toView.extract)
  sliceCase "vector x[:]" contiguousCost v (fun x => x[:]&) (fun w => w.toView.extract)
    (fun x => x[:]&) (fun w => w.toView.extract)
  sliceCase "matrix A[1:5, 2:7]" (elementwiseCost 20) a (fun x => x[1:5, 2:7]&) (fun w => w.toView.extract)
    (fun x => x[1:5, 2:7]&) (fun w => w.toView.extract)
  sliceCase "matrix column A[:, 3]" (elementwiseCost 6) a (fun x => x[:, 3]&) (fun w => w.toView.extract)
    (fun x => x[:, 3]&) (fun w => w.toView.extract)
  sliceCase "matrix row A[2, :]" contiguousCost a (fun x => x[2, :]&) (fun w => w.toView.extract)
    (fun x => x[2, :]&) (fun w => w.toView.extract)
  -- the transposed view, built with `mkView`
  sliceCase "matrix transpose" (elementwiseCost 48) a
    (fun x => (x.mkView ((FinHTupleMap.sndMap h(8) h(6)).prod (FinHTupleMap.fstMap h(8) h(6))) :
      View (CL Float32) (Fin 8 × Fin 6) (Fin 6 × Fin 8)))
    (fun w => w.extract)
    (fun x => (x.mkView ((FinHTupleMap.sndMap h(8) h(6)).prod (FinHTupleMap.fstMap h(8) h(6))) :
      View Float32 (Fin 8 × Fin 6) (Fin 6 × Fin 8)))
    (fun w => w.extract)

/-- `InjectiveView.set` of a slice of `src` into a slice of `dst`: the `copySlice` kernel. An exclusive
`dst` is written in place (1 launch, nothing else); a shared one is first copied on the device
(1 more allocation) and the original is unchanged. -/
def setCase {I : Type} {nI : Nat} [IndexType I nI] (label : String) (hdst hsrc : Float32^[I])
    (setDev : (CL Float32)^[I] → (CL Float32)^[I] → (CL Float32)^[I])
    (setHost : Float32^[I] → Float32^[I] → Float32^[I]) : IO Unit := do
  let expected := setHost hdst hsrc
  let src : (CL Float32)^[I] ← inside toDev hsrc
  let d0 : (CL Float32)^[I] ← inside toDev hdst
  let ref ← IO.mkRef (some d0)
  let (r?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun x => setDev x src, none)
  let some r := r? | check false s!"{label}: lost"
  expect s!"{label}: set, exclusive destination" d { kernelLaunches := 1 }
  check (same r expected) s!"{label}: set differs from the host"
  let d1 : (CL Float32)^[I] ← inside toDev hdst
  let (r, d) ← OpenCL.withCounters (inside (fun (x : (CL Float32)^[I]) => setDev x src) d1)
  expect s!"{label}: set, shared destination" d { kernelLaunches := 1, allocations := 1 }
  check (same r expected) s!"{label}: set (shared) differs from the host"
  check (same d1 hdst) s!"{label}: set changed the shared destination"

/-- `InjectiveView.fill` with a scalar: `replicate` (1 launch, 1 allocation) and `copySlice`. The scalar
is a host value or a pending device scalar. -/
def fillCase {I : Type} {nI : Nat} [IndexType I nI] (label : String) (hdst : Float32^[I])
    (hs : Float32) (dsc : CL Float32)
    (fillDev : (CL Float32)^[I] → CL Float32 → (CL Float32)^[I])
    (fillHost : Float32^[I] → Float32 → Float32^[I]) : IO Unit := do
  let expected := fillHost hdst hs
  let d0 : (CL Float32)^[I] ← inside toDev hdst
  let ref ← IO.mkRef (some d0)
  let (r?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun x => fillDev x dsc, none)
  let some r := r? | check false s!"{label}: lost"
  expect s!"{label}: fill" d { kernelLaunches := 2, allocations := 1 }
  check (same r expected) s!"{label}: fill differs from the host"

def setFill : IO Unit := do
  let y := hostVec 10 100
  let x := hostVec 10 0
  setCase "vector set" y x
    (fun dst src => (InjectiveView.set (dst[1:6]&) (src[2:7]&).toView).data)
    (fun dst src => (InjectiveView.set (dst[1:6]&) (src[2:7]&).toView).data)
  let b := hostMat 6 8 900
  let a := hostMat 6 8 500
  setCase "matrix set" b a
    (fun dst src => (InjectiveView.set (dst[1:4, 2:6]&) (src[2:5, 1:5]&).toView).data)
    (fun dst src => (InjectiveView.set (dst[1:4, 2:6]&) (src[2:5, 1:5]&).toView).data)
  setCase "column set" b a
    (fun dst src => (InjectiveView.set (dst[:, 3]&) (src[:, 5]&).toView).data)
    (fun dst src => (InjectiveView.set (dst[:, 3]&) (src[:, 5]&).toView).data)
  -- fill with a host scalar and with a pending device scalar (element 3 of a device vector)
  let s : Float32 := f32 77
  fillCase "vector fill (host scalar)" y s (OpenCLType.toDevice s)
    (fun dst c => (InjectiveView.fill (dst[1:6]&) c).data)
    (fun dst c => (InjectiveView.fill (dst[1:6]&) c).data)
  fillCase "matrix fill (host scalar)" b s (OpenCLType.toDevice s)
    (fun dst c => (InjectiveView.fill (dst[1:4, 2:6]&) c).data)
    (fun dst c => (InjectiveView.fill (dst[1:4, 2:6]&) c).data)
  let dx : CLVec 10 ← inside toDev x
  let pending : CL Float32 := dx[(3 : Fin 10)]
  fillCase "vector fill (pending scalar)" y x[(3 : Fin 10)] pending
    (fun dst c => (InjectiveView.fill (dst[1:6]&) c).data)
    (fun dst c => (InjectiveView.fill (dst[1:6]&) c).data)

/-- `Tensor.gather` through a `LookupMap`: the `copyGather` kernel and the table upload. -/
def gatherCase {X XCL : Type} {nX : Nat} {m n : Nat} [OpenCLType X XCL] [HasDefaultFlatRepr X (Buffer Float32)]
    [HasFlatRepr X (Buffer Float32) nX] [HasDefaultFlatRepr XCL (CLBuffer Float32)]
    [HasFlatRepr XCL (CLBuffer Float32) nX] (label : String) (hx : Tensor X (Fin n)) (table : List Nat) :
    IO Unit := do
  let some map := OpenCLTests.TensorTypeKernels.lookupOf? m n (OpenCLTests.TensorTypeKernels.pushTable table)
    | check false s!"{label}: invalid table"
  let expected := Tensor.gather hx map
  let dx : Tensor XCL (Fin n) ← inside Tensor.ofHost hx
  let (r, d) ← OpenCL.withCounters (inside (fun (x : Tensor XCL (Fin n)) => Tensor.gather x map) dx)
  expect s!"{label}: gather" d
    (if m * nX == 0 then {} else { kernelLaunches := 1, allocations := 2, bytesUp := m * 4 })
  check (sameElems r.data.toBuffer expected.data) s!"{label}: gather differs from the host"

def gathers : IO Unit := do
  let t := [3, 3, 9, 0, 5, 1, 7]
  gatherCase (X := Float32) (XCL := CL Float32) (m := 7) "flat gather" (hostVec 10 0) t
  gatherCase (X := Float32) (XCL := CL Float32) (m := 0) "flat gather, m = 0" (hostVec 10 0) []
  gatherCase (X := Float32) (XCL := CL Float32) (m := 1000) "flat gather, m = 1000" (hostVec 10 0)
    ((List.range 1000).map fun i => (i * 7) % 10)
  let nested : (Float32^[3])^[10] :=
    Tensor.ofFn fun i => (Tensor.ofFn fun j => f32 (3 * i.val + j.val) : Float32^[3])
  gatherCase (X := Float32^[3]) (XCL := (CL Float32)^[3]) (m := 7) "nested gather" nested t
  gatherCase (X := Float32^[3]) (XCL := (CL Float32)^[3]) (m := 0) "nested gather, m = 0" nested []

/-- A zero-copy reinterpretation: nothing counted, the same bits as the host's. -/
def zeroCopy {I : Type} {nI : Nat} [IndexType I nI] (label : String) (hx : Float32^[I])
    {J : Type} {nJ : Nat} [IndexType J nJ] (devF : (CL Float32)^[I] → (CL Float32)^[J])
    (hostF : Float32^[I] → Float32^[J]) : IO Unit := do
  let dx : (CL Float32)^[I] ← inside toDev hx
  let (r, d) ← OpenCL.withCounters (inside devF dx)
  expect s!"{label}" d {}
  check (same r (hostF hx)) s!"{label}: differs from the host"

def reshapes : IO Unit := do
  let x := hostVec 10 0
  zeroCopy "reshape h(2, 5)" x (fun t => t.reshape h(2, 5)) (fun t => t.reshape h(2, 5))
  zeroCopy "reindex" x (fun t => t.reindex (J := Fin 2 × Fin 5))
    (fun t => t.reindex (J := Fin 2 × Fin 5))
  let a := hostMat 6 8 500
  zeroCopy "reshape h(48)" a (fun t => t.reshape h(48)) (fun t => t.reshape h(48))
  -- `curry`/`uncurry` change the tensor type; compare the storage
  let dx : CLMat 2 5 ← inside toDev (hostMat 2 5 0)
  let hx := hostMat 2 5 0
  let (c, d) ← OpenCL.withCounters (inside (fun (t : CLMat 2 5) => t.curry) dx)
  expect "curry" d {}
  check (sameElems c.data.toBuffer hx.curry.data) "curry differs from the host"
  let (u, d) ← OpenCL.withCounters (inside (fun (t : Tensor (CLVec 5) (Fin 2)) => t.uncurry) c)
  expect "uncurry" d {}
  check (same u hx) "uncurry differs from the host"

def run : IO Unit := do
  slices
  setFill
  gathers
  reshapes
  IO.println "OpenCLTests.TensorTypeCounts: ok"

end OpenCLTests.TensorTypeCounts
