/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTypeKernels

/-!
# `CLScalar.tensorScal`, `tensorAxpy`, `tensorAxpySelf`, `tensorMul` and `tensorGer`: the `ring.cl` kernels

For `Float32` and `Complex32` (`CL Float32`, `CL Complex32` tensors made by `Tensor.ofHost`), every case
runs the kernel and compares the result with NumLean's generic `ArrayType.tensorScal`/`tensorAxpy`/
`tensorAxpySelf`/`tensorMul`/`tensorGer` on `Buffer K`, evaluated on the host from the `Tensor.toHost` data of the
device operands and the host value of the scalar (the refinement lemmas `CLScalar.toHost_tensorScal`, …
say that this is the logical body).

**Tolerance.** The kernels compute exactly the logical body (`a * x`, `y + a * x`, complex `*` as
`⟨a*c - b*d, a*d + b*c⟩`, one operation per statement, `FP_CONTRACT OFF`), so the results are expected
to be bit-identical to the host (design rule 5). The failing tolerance is **2 ulp per float component**
(both NaN counts as equal); the number of elements whose bits differ and the largest ulp distance are
printed for every case. The data are finite, without subnormals, and the products do not overflow.

Layouts: contiguous (`n = 0, 1, 31, 4096, 10^6`), strided, a rank-2 transposed operand (column-major
against row-major), a broadcast `x` for `tensorAxpy` (a row repeated over the rows), an empty 2-D shape
and a rank-5 shape whose layouts do not merge (host loop over the outer axis: 3 launches). The scalar
`a` is a host scalar and a pending one (element 0 of a device tensor, a device-side copy).

`tensorAxpySelf` runs on disjoint ranges of one buffer: the even and the odd elements, two columns of a
matrix, two blocks (also adjacent), two rows, two halves of `2n` elements (`n = 0, 1, 31, 4096, 10^6`),
a broadcast source and an empty shape, in both directions where both layouts are injective (the layouts
and disjointness proofs of `runSelfAll`). `tensorMul` runs on the layouts of `tensorAxpy`.

`tensorGer` (`A[amap (i,j)] := A + (alpha * x[xmap i]) * y[ymap j]`, kernel `ring_ger` over `rows ++ cols`
with three layouts) runs on 1×1, 17×33, 1000×1000, rank-2 row and column groups (`h(4,5)` × `h(3,6)`), a
column-major (transposed) `A`, strided `x` and `y`, a rank-5 shape that does not merge (3 launches) and the
empty shapes 0×5 and 4×0 (no OpenCL call); `alpha` host and pending. Counters: exclusive `A`: `L`
launches and nothing else; shared `A`: plus 1 allocation; host-view `A`: plus 1 allocation and its bytes
up; host-view `x` and `y` (exclusive `A`): plus 2 allocations and their bytes up.

Exact counters (`L` launches: 1, 3 for rank 5, 0 for an empty shape; all 0 syncs, 0 bytes down):

* exclusive output: `L` launches and nothing else, with a host or a pending `a` (the pending scalar is
  read on the device: no sync, no bytes); `tensorScal 2 x` with the literal `2` uploads 0 bytes;
* shared output: plus 1 allocation, and the original is unchanged;
* host-view output: plus 1 allocation and its bytes up; host-view `x` of `tensorAxpy`: plus 1
  allocation and its bytes up;
* empty shape: nothing at all.

Determinism: 10 runs on fresh exclusive operands give identical bits.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside debugHostView)
open OpenCLTests.TensorTypeKernels (rowMajorAt colMajorAt injective_rowMajorAt injective_colMajorAt
  injective_linearize_pair disjoint_contiguous1D disjoint_broadcast)

namespace OpenCLTests.RingElementwise

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.RingElementwise: {msg}")

/-- The failing tolerance, in ulp per float component. -/
def tolUlp : Nat := 2

/-- The bits of a float on a line where the ulp distance is the difference. -/
def ordered (x : Float32) : Int :=
  let b := x.toBits
  if b >>> 31 == 1 then -((b &&& 0x7fffffff).toNat : Int) else (b.toNat : Int)

/-- The ulp distance of two floats (0 for two NaNs, a huge number for one NaN). -/
def ulpDist (a b : Float32) : Nat :=
  if a.isNaN && b.isNaN then 0
  else if a.isNaN || b.isNaN then 1 <<< 40
  else (ordered a - ordered b).natAbs

/-- A float component of a test scalar: its IEEE bits and whether it is a binary64 (else binary32). -/
structure Comp where
  bits : UInt64
  wide : Bool
  deriving BEq, Inhabited

/-- A `Float32` component. -/
def Comp.f32 (x : Float32) : Comp := ⟨x.toBits.toUInt64, false⟩

/-- A `Float64` component. -/
def Comp.f64 (x : Float64) : Comp := ⟨x.toBits, true⟩

/-- The value in `Float` (exact for both widths). -/
def Comp.toFloat (c : Comp) : Float :=
  if c.wide then Float.ofBits c.bits else (Float32.ofBits c.bits.toUInt32).toFloat

def Comp.isNaN (c : Comp) : Bool := c.toFloat.isNaN

/-- The bits on a line where the ulp distance (in the component's own precision) is the difference. -/
def Comp.ordered (c : Comp) : Int :=
  if c.wide then
    if c.bits >>> 63 == 1 then -((c.bits &&& 0x7fffffffffffffff).toNat : Int) else (c.bits.toNat : Int)
  else OpenCLTests.RingElementwise.ordered (Float32.ofBits c.bits.toUInt32)

/-- The ulp distance of two components of the same width (0 for two NaNs, huge for one NaN). -/
def compUlp (a b : Comp) : Nat :=
  if a.isNaN && b.isNaN then 0
  else if a.isNaN || b.isNaN then 1 <<< 40
  else (a.ordered - b.ordered).natAbs

/-- A scalar type of the tests: its float components (for the comparison) and its data. -/
structure Ty (K : Type) where
  label : String
  comps : K → Array Comp
  gen : Nat → K
  scalar : K

/-- The bits of all components of all elements. -/
def allBits {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] (ty : Ty K) (b : Buffer K) : Array UInt64 :=
  b.toArray.foldl (fun acc x => acc ++ (ty.comps x).map Comp.bits) #[]

/-- Compares `got` with `expected`: fails beyond the tolerance, returns the number of elements whose
bits differ and the largest ulp distance. -/
def compare {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] (ty : Ty K) (label : String)
    (got expected : Buffer K) : IO (Nat × Nat) := do
  check (got.size == expected.size) s!"{label}: size {got.size}, expected {expected.size}"
  let g := got.toArray
  let x := expected.toArray
  let mut mism := 0
  let mut maxUlp := 0
  for (gi, xi) in g.zip x do
    let cg := ty.comps gi
    let cx := ty.comps xi
    let mut differs := false
    for j in [0:cg.size] do
      if cg[j]!.bits != cx[j]!.bits then differs := true
      maxUlp := max maxUlp (compUlp cg[j]! cx[j]!)
    if differs then mism := mism + 1
  check (maxUlp ≤ tolUlp) s!"{label}: {mism} elements differ, max {maxUlp} ulp > {tolUlp}"
  return (mism, maxUlp)

def report (label : String) (r : Nat × Nat) : IO Unit :=
  IO.println s!"RingElementwise: {label}: {r.1} bitwise mismatches, max {r.2} ulp"

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL] [CLRoundingSpec K]

/-- The host tensor of `N` elements `gen (seed + i)`. -/
def hostTensor (gen : Nat → K) (N seed : Nat) : Tensor K (Fin N) :=
  Tensor.ofFn fun i => gen (seed + i.val)

/-- A pending scalar of value `a`: element 0 of a device tensor (a device-side copy). Reading it on
the host syncs, which shows that it is pending. -/
def pendingScalar (a : K) : IO (CL K) := do
  let t : (CL K)^[1] ← inside Tensor.ofHost (Tensor.ofFn (fun _ => a) : Tensor K (Fin 1))
  let p : CL K ← inside (fun (t : (CL K)^[1]) => t[(0 : Fin 1)]) t
  let (_, d) ← OpenCL.withCounters (inside (fun (p : CL K) => (OpenCLType.toHost p : K)) p)
  check (d.hostSyncs == 1) s!"the scalar made by x[0] is not pending: {repr d}"
  return p

/-- A host-view device tensor (rule 1): the host `ByteArray` of `x` where a `CLBuffer` is expected. -/
def hostViewTensor {N : Nat} (x : Tensor K (Fin N)) : IO ((CL K)^[N]) := do
  let hv : CLBuffer K ← inside debugHostView x.data
  if h : hv.size = N then return CLScalar.tensorOfBuffer hv h
  else throw (IO.userError "OpenCLTests.RingElementwise: host view has the wrong size")

/-- `tensorScal` on one layout with every kind of operand (see the module docstring). -/
def scalCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {m : Nat}
    (map : Layout shape h(m)) (hmap : map.Injective) (launches : Nat) : IO Unit := do
  let label := s!"{ty.label} tensorScal {tag}"
  let xH := hostTensor ty.gen m 0
  let aHost : CL K := OpenCLType.toDevice ty.scalar
  let aPend ← pendingScalar (KCL := KCL) ty.scalar
  -- the reference, from the host data of the device operands
  let x0 : (CL K)^[m] ← inside Tensor.ofHost xH
  let xBack : Tensor K (Fin m) ← inside Tensor.toHost x0
  let aBack : K ← inside OpenCLType.toHost aPend
  let expected := (ArrayType.tensorScal (Ks := Buffer K) aBack xBack map hmap).data
  let alloc := if launches == 0 then 0 else 1
  for (aName, a) in [("host a", aHost), ("pending a", aPend)] do
    let x : (CL K)^[m] ← inside Tensor.ofHost xH
    let ref ← IO.mkRef (some x)
    let (res?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun x => CLScalar.tensorScal a x map hmap, none)
    let some res := res? | check false s!"{label}: lost"
    check (d == { kernelLaunches := launches }) s!"{label} {aName}: exclusive counters {repr d}"
    report s!"{label} {aName}" (← compare ty s!"{label} {aName}" res.data.toBuffer expected)
  -- shared output: copied on the device, the original intact
  let xS : (CL K)^[m] ← inside Tensor.ofHost xH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (x : (CL K)^[m]) => CLScalar.tensorScal aPend x map hmap) xS)
  check (d == { kernelLaunches := launches, allocations := alloc }) s!"{label}: shared counters {repr d}"
  discard <| compare ty s!"{label} shared" res.data.toBuffer expected
  check (allBits ty xS.data.toBuffer == allBits ty xH.data) s!"{label}: shared original changed"
  -- host-view output: uploaded
  let xV : (CL K)^[m] ← hostViewTensor xH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (x : (CL K)^[m]) => CLScalar.tensorScal aHost x map hmap) xV)
  check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if launches == 0 then 0 else m * e })
    s!"{label}: host-view counters {repr d}"
  discard <| compare ty s!"{label} host view" res.data.toBuffer expected
  -- determinism: 10 runs on fresh exclusive operands
  let mut first : Option (Array UInt64) := none
  for _ in [0:10] do
    let x : (CL K)^[m] ← inside Tensor.ofHost xH
    let ref ← IO.mkRef (some x)
    let res? ← ref.modifyGet fun o => (o.map fun x => CLScalar.tensorScal aPend x map hmap, none)
    let some res := res? | check false s!"{label}: lost"
    let b := allBits ty res.data.toBuffer
    match first with
    | none => first := some b
    | some b0 => check (b == b0) s!"{label}: repeated runs differ"

/-- `tensorAxpy` on one pair of layouts with every kind of operand. -/
def axpyCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {nx m : Nat}
    (xmap : Layout shape h(nx)) (ymap : Layout shape h(m)) (hymap : ymap.Injective) (launches : Nat) :
    IO Unit := do
  let label := s!"{ty.label} tensorAxpy {tag}"
  let xH := hostTensor ty.gen nx 1000
  let yH := hostTensor ty.gen m 0
  let aHost : CL K := OpenCLType.toDevice ty.scalar
  let aPend ← pendingScalar (KCL := KCL) ty.scalar
  let xD : (CL K)^[nx] ← inside Tensor.ofHost xH
  let y0 : (CL K)^[m] ← inside Tensor.ofHost yH
  let xBack : Tensor K (Fin nx) ← inside Tensor.toHost xD
  let yBack : Tensor K (Fin m) ← inside Tensor.toHost y0
  let aBack : K ← inside OpenCLType.toHost aPend
  let expected := (ArrayType.tensorAxpy (Ks := Buffer K) aBack xBack xmap yBack ymap hymap).data
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  for (aName, a) in [("host a", aHost), ("pending a", aPend)] do
    let y : (CL K)^[m] ← inside Tensor.ofHost yH
    let ref ← IO.mkRef (some y)
    let (res?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun y => CLScalar.tensorAxpy a xD xmap y ymap hymap, none)
    let some res := res? | check false s!"{label}: lost"
    check (d == { kernelLaunches := launches }) s!"{label} {aName}: exclusive counters {repr d}"
    report s!"{label} {aName}" (← compare ty s!"{label} {aName}" res.data.toBuffer expected)
  -- shared output
  let yS : (CL K)^[m] ← inside Tensor.ofHost yH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (y : (CL K)^[m]) => CLScalar.tensorAxpy aPend xD xmap y ymap hymap) yS)
  check (d == { kernelLaunches := launches, allocations := alloc }) s!"{label}: shared counters {repr d}"
  discard <| compare ty s!"{label} shared" res.data.toBuffer expected
  check (allBits ty yS.data.toBuffer == allBits ty yH.data) s!"{label}: shared original changed"
  -- host-view output
  let yV : (CL K)^[m] ← hostViewTensor yH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (y : (CL K)^[m]) => CLScalar.tensorAxpy aHost xD xmap y ymap hymap) yV)
  check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else m * e })
    s!"{label}: host-view y counters {repr d}"
  discard <| compare ty s!"{label} host-view y" res.data.toBuffer expected
  -- host-view `x`, exclusive `y`
  let xV : (CL K)^[nx] ← hostViewTensor xH
  let y : (CL K)^[m] ← inside Tensor.ofHost yH
  let ref ← IO.mkRef (some y)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun y => CLScalar.tensorAxpy aHost xV xmap y ymap hymap, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else nx * e })
    s!"{label}: host-view x counters {repr d}"
  discard <| compare ty s!"{label} host-view x" res.data.toBuffer expected
  -- the source is unchanged
  check (allBits ty xD.data.toBuffer == allBits ty xH.data) s!"{label}: x changed"
  -- determinism
  let mut first : Option (Array UInt64) := none
  for _ in [0:10] do
    let y : (CL K)^[m] ← inside Tensor.ofHost yH
    let ref ← IO.mkRef (some y)
    let res? ← ref.modifyGet fun o => (o.map fun y => CLScalar.tensorAxpy aPend xD xmap y ymap hymap, none)
    let some res := res? | check false s!"{label}: lost"
    let b := allBits ty res.data.toBuffer
    match first with
    | none => first := some b
    | some b0 => check (b == b0) s!"{label}: repeated runs differ"

/-- `tensorAxpySelf` for one pair of layouts of one buffer with every kind of operand. -/
def axpySelfCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {m : Nat}
    (srcMap dstMap : Layout shape h(m)) (hdst : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) (launches : Nat) : IO Unit := do
  let label := s!"{ty.label} tensorAxpySelf {tag}"
  let xH := hostTensor ty.gen m 0
  let aHost : CL K := OpenCLType.toDevice ty.scalar
  let aPend ← pendingScalar (KCL := KCL) ty.scalar
  let x0 : (CL K)^[m] ← inside Tensor.ofHost xH
  let xBack : Tensor K (Fin m) ← inside Tensor.toHost x0
  let aBack : K ← inside OpenCLType.toHost aPend
  let expected := (ArrayType.tensorAxpySelf (Ks := Buffer K) aBack xBack srcMap dstMap hdst h).data
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  for (aName, a) in [("host a", aHost), ("pending a", aPend)] do
    let x : (CL K)^[m] ← inside Tensor.ofHost xH
    let ref ← IO.mkRef (some x)
    let (res?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun x => CLScalar.tensorAxpySelf a x srcMap dstMap hdst h, none)
    let some res := res? | check false s!"{label}: lost"
    check (d == { kernelLaunches := launches }) s!"{label} {aName}: exclusive counters {repr d}"
    report s!"{label} {aName}" (← compare ty s!"{label} {aName}" res.data.toBuffer expected)
  -- shared data: copied on the device, the original intact
  let xS : (CL K)^[m] ← inside Tensor.ofHost xH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (x : (CL K)^[m]) => CLScalar.tensorAxpySelf aPend x srcMap dstMap hdst h) xS)
  check (d == { kernelLaunches := launches, allocations := alloc }) s!"{label}: shared counters {repr d}"
  discard <| compare ty s!"{label} shared" res.data.toBuffer expected
  check (allBits ty xS.data.toBuffer == allBits ty xH.data) s!"{label}: shared original changed"
  -- host-view data: uploaded
  let xV : (CL K)^[m] ← hostViewTensor xH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (x : (CL K)^[m]) => CLScalar.tensorAxpySelf aHost x srcMap dstMap hdst h) xV)
  check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else m * e })
    s!"{label}: host-view counters {repr d}"
  discard <| compare ty s!"{label} host view" res.data.toBuffer expected
  -- determinism: 10 runs on fresh exclusive operands
  let mut first : Option (Array UInt64) := none
  for _ in [0:10] do
    let x : (CL K)^[m] ← inside Tensor.ofHost xH
    let ref ← IO.mkRef (some x)
    let res? ← ref.modifyGet fun o =>
      (o.map fun x => CLScalar.tensorAxpySelf aPend x srcMap dstMap hdst h, none)
    let some res := res? | check false s!"{label}: lost"
    let b := allBits ty res.data.toBuffer
    match first with
    | none => first := some b
    | some b0 => check (b == b0) s!"{label}: repeated runs differ"

/-- `tensorAxpySelf` in both directions for two injective, disjoint layouts. -/
def axpySelfBoth (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {m : Nat}
    (map map' : Layout shape h(m)) (hmap : map.Injective) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) (launches : Nat) : IO Unit := do
  axpySelfCase (KCL := KCL) ty tag map map' hmap' h launches
  axpySelfCase (KCL := KCL) ty (tag ++ " reversed") map' map hmap h.symm launches

/-- `tensorMul` on one pair of layouts with every kind of operand. -/
def mulCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {nx m : Nat}
    (xmap : Layout shape h(nx)) (ymap : Layout shape h(m)) (hymap : ymap.Injective) (launches : Nat) :
    IO Unit := do
  let label := s!"{ty.label} tensorMul {tag}"
  let xH := hostTensor ty.gen nx 1000
  let yH := hostTensor ty.gen m 0
  let xD : (CL K)^[nx] ← inside Tensor.ofHost xH
  let y0 : (CL K)^[m] ← inside Tensor.ofHost yH
  let xBack : Tensor K (Fin nx) ← inside Tensor.toHost xD
  let yBack : Tensor K (Fin m) ← inside Tensor.toHost y0
  let expected := (ArrayType.tensorMul (Ks := Buffer K) xBack xmap yBack ymap hymap).data
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  -- exclusive output
  let y : (CL K)^[m] ← inside Tensor.ofHost yH
  let ref ← IO.mkRef (some y)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun y => CLScalar.tensorMul xD xmap y ymap hymap, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == { kernelLaunches := launches }) s!"{label}: exclusive counters {repr d}"
  report label (← compare ty label res.data.toBuffer expected)
  -- shared output
  let yS : (CL K)^[m] ← inside Tensor.ofHost yH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (y : (CL K)^[m]) => CLScalar.tensorMul xD xmap y ymap hymap) yS)
  check (d == { kernelLaunches := launches, allocations := alloc }) s!"{label}: shared counters {repr d}"
  discard <| compare ty s!"{label} shared" res.data.toBuffer expected
  check (allBits ty yS.data.toBuffer == allBits ty yH.data) s!"{label}: shared original changed"
  -- host-view output
  let yV : (CL K)^[m] ← hostViewTensor yH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (y : (CL K)^[m]) => CLScalar.tensorMul xD xmap y ymap hymap) yV)
  check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else m * e })
    s!"{label}: host-view y counters {repr d}"
  discard <| compare ty s!"{label} host-view y" res.data.toBuffer expected
  -- host-view `x`, exclusive `y`
  let xV : (CL K)^[nx] ← hostViewTensor xH
  let y : (CL K)^[m] ← inside Tensor.ofHost yH
  let ref ← IO.mkRef (some y)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun y => CLScalar.tensorMul xV xmap y ymap hymap, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else nx * e })
    s!"{label}: host-view x counters {repr d}"
  discard <| compare ty s!"{label} host-view x" res.data.toBuffer expected
  -- the source is unchanged
  check (allBits ty xD.data.toBuffer == allBits ty xH.data) s!"{label}: x changed"
  -- determinism
  let mut first : Option (Array UInt64) := none
  for _ in [0:10] do
    let y : (CL K)^[m] ← inside Tensor.ofHost yH
    let ref ← IO.mkRef (some y)
    let res? ← ref.modifyGet fun o => (o.map fun y => CLScalar.tensorMul xD xmap y ymap hymap, none)
    let some res := res? | check false s!"{label}: lost"
    let b := allBits ty res.data.toBuffer
    match first with
    | none => first := some b
    | some b0 => check (b == b0) s!"{label}: repeated runs differ"

/-- `tensorGer` on one triple of layouts with every kind of operand. -/
def gerCase (ty : Ty K) (tag : String) {rr rc : Rank} {rows : Shape rr} {cols : Shape rc} {xn yn m : Nat}
    (xmap : Layout rows h(xn)) (ymap : Layout cols h(yn)) (amap : Layout (.prod rows cols) h(m))
    (hamap : amap.Injective) (launches : Nat) : IO Unit := do
  let label := s!"{ty.label} tensorGer {tag}"
  let xH := hostTensor ty.gen xn 1000
  let yH := hostTensor ty.gen yn 3000
  let aH := hostTensor ty.gen m 0
  let alphaHost : CL K := OpenCLType.toDevice ty.scalar
  let alphaPend ← pendingScalar (KCL := KCL) ty.scalar
  let xD : (CL K)^[xn] ← inside Tensor.ofHost xH
  let yD : (CL K)^[yn] ← inside Tensor.ofHost yH
  let a0 : (CL K)^[m] ← inside Tensor.ofHost aH
  let xBack : Tensor K (Fin xn) ← inside Tensor.toHost xD
  let yBack : Tensor K (Fin yn) ← inside Tensor.toHost yD
  let aBack : Tensor K (Fin m) ← inside Tensor.toHost a0
  let alphaBack : K ← inside OpenCLType.toHost alphaPend
  let expected :=
    (ArrayType.tensorGer (Ks := Buffer K) alphaBack xBack xmap yBack ymap aBack amap hamap).data
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  for (aName, al) in [("host alpha", alphaHost), ("pending alpha", alphaPend)] do
    let A : (CL K)^[m] ← inside Tensor.ofHost aH
    let ref ← IO.mkRef (some A)
    let (res?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun A => CLScalar.tensorGer al xD xmap yD ymap A amap hamap, none)
    let some res := res? | check false s!"{label}: lost"
    check (d == { kernelLaunches := launches }) s!"{label} {aName}: exclusive counters {repr d}"
    report s!"{label} {aName}" (← compare ty s!"{label} {aName}" res.data.toBuffer expected)
  -- shared output
  let aS : (CL K)^[m] ← inside Tensor.ofHost aH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (A : (CL K)^[m]) => CLScalar.tensorGer alphaPend xD xmap yD ymap A amap hamap) aS)
  check (d == { kernelLaunches := launches, allocations := alloc }) s!"{label}: shared counters {repr d}"
  discard <| compare ty s!"{label} shared" res.data.toBuffer expected
  check (allBits ty aS.data.toBuffer == allBits ty aH.data) s!"{label}: shared original changed"
  -- host-view output
  let aV : (CL K)^[m] ← hostViewTensor aH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (A : (CL K)^[m]) => CLScalar.tensorGer alphaHost xD xmap yD ymap A amap hamap) aV)
  check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else m * e })
    s!"{label}: host-view A counters {repr d}"
  discard <| compare ty s!"{label} host-view A" res.data.toBuffer expected
  -- host-view `x` and `y`, exclusive `A`
  let xV : (CL K)^[xn] ← hostViewTensor xH
  let yV : (CL K)^[yn] ← hostViewTensor yH
  let A : (CL K)^[m] ← inside Tensor.ofHost aH
  let ref ← IO.mkRef (some A)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun A => CLScalar.tensorGer alphaHost xV xmap yV ymap A amap hamap, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == { kernelLaunches := launches, allocations := if empty then 0 else 2,
                bytesUp := if empty then 0 else (xn + yn) * e })
    s!"{label}: host-view x, y counters {repr d}"
  discard <| compare ty s!"{label} host-view x, y" res.data.toBuffer expected
  -- the sources are unchanged
  check (allBits ty xD.data.toBuffer == allBits ty xH.data && allBits ty yD.data.toBuffer == allBits ty yH.data)
    s!"{label}: x or y changed"
  -- determinism
  let mut first : Option (Array UInt64) := none
  for _ in [0:10] do
    let A : (CL K)^[m] ← inside Tensor.ofHost aH
    let ref ← IO.mkRef (some A)
    let res? ← ref.modifyGet fun o =>
      (o.map fun A => CLScalar.tensorGer alphaPend xD xmap yD ymap A amap hamap, none)
    let some res := res? | check false s!"{label}: lost"
    let b := allBits ty res.data.toBuffer
    match first with
    | none => first := some b
    | some b0 => check (b == b0) s!"{label}: repeated runs differ"

/-- All cases for one scalar type. -/
def runType (ty : Ty K) : IO Unit := do
  for n in [0, 1, 31, 4096, 1000000] do
    let L := if n == 0 then 0 else 1
    scalCase (KCL := KCL) ty s!"contiguous n={n}" (Layout.id h(n)) (FinHTupleMap.Lemmas.injective_id _) L
    axpyCase (KCL := KCL) ty s!"contiguous n={n}" (Layout.id h(n)) (Layout.id h(n))
      (FinHTupleMap.Lemmas.injective_id _) L
  -- strided: every third element from 2, into every second one from 1
  scalCase (KCL := KCL) ty "strided" (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.Lemmas.injective_strided1D _ _ _) 1
  axpyCase (KCL := KCL) ty "strided" (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.strided1D (n := 45) 1 2 (by omega)) (FinHTupleMap.Lemmas.injective_strided1D _ _ _) 1
  -- rank-2 transposed: a column-major 5×7 block against a row-major one
  scalCase (KCL := KCL) ty "transposed" (colMajorAt h(5, 7) 40 3 (by decide))
    (injective_colMajorAt _ _ _ _) 1
  axpyCase (KCL := KCL) ty "transposed" (colMajorAt h(5, 7) 40 3 (by decide))
    (rowMajorAt h(5, 7) 39 4 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- broadcast `x`: a row of 6 repeated over 4 rows
  axpyCase (KCL := KCL) ty "broadcast x"
    ((Layout.contiguous1D (len := 6) (n := 10) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6)))
    (rowMajorAt (h(4).prod h(6)) 30 1 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- an empty 2-D shape: no OpenCL call
  scalCase (KCL := KCL) ty "empty 2D" (colMajorAt h(3, 0) 2 0 (by decide)) (injective_colMajorAt _ _ _ _) 0
  axpyCase (KCL := KCL) ty "empty 2D" (rowMajorAt h(3, 0) 4 1 (by decide))
    (colMajorAt h(3, 0) 2 0 (by decide)) (injective_colMajorAt _ _ _ _) 0
  -- rank 5 without merges: the host loops over the outer axis (extent 3)
  scalCase (KCL := KCL) ty "rank 5 host loop" (colMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide))
    (injective_colMajorAt _ _ _ _) 3
  axpyCase (KCL := KCL) ty "rank 5 host loop" (rowMajorAt h(3, 2, 3, 2, 2) 80 5 (by decide))
    (colMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide)) (injective_colMajorAt _ _ _ _) 3
  -- `tensorMul` on the same layouts
  for n in [0, 1, 31, 4096, 1000000] do
    mulCase (KCL := KCL) ty s!"contiguous n={n}" (Layout.id h(n)) (Layout.id h(n))
      (FinHTupleMap.Lemmas.injective_id _) (if n == 0 then 0 else 1)
  mulCase (KCL := KCL) ty "strided" (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.strided1D (n := 45) 1 2 (by omega)) (FinHTupleMap.Lemmas.injective_strided1D _ _ _) 1
  mulCase (KCL := KCL) ty "transposed" (colMajorAt h(5, 7) 40 3 (by decide))
    (rowMajorAt h(5, 7) 39 4 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  mulCase (KCL := KCL) ty "broadcast x"
    ((Layout.contiguous1D (len := 6) (n := 10) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6)))
    (rowMajorAt (h(4).prod h(6)) 30 1 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  mulCase (KCL := KCL) ty "empty 2D" (rowMajorAt h(3, 0) 4 1 (by decide))
    (colMajorAt h(3, 0) 2 0 (by decide)) (injective_colMajorAt _ _ _ _) 0
  mulCase (KCL := KCL) ty "rank 5 host loop" (rowMajorAt h(3, 2, 3, 2, 2) 80 5 (by decide))
    (colMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide)) (injective_colMajorAt _ _ _ _) 3
  -- `tensorAxpySelf`: the two halves of `2n` elements
  for n in [0, 1, 31, 4096, 1000000] do
    axpySelfBoth (KCL := KCL) ty s!"halves n={n}"
      (Layout.contiguous1D (len := n) (n := 2 * n) 0 (by omega))
      (Layout.contiguous1D (len := n) (n := 2 * n) n (by omega))
      (FinHTupleMap.Lemmas.injective_contiguous1D _ _) (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
      (disjoint_contiguous1D 0 n (by omega) (by omega) (by omega)) (if n == 0 then 0 else 1)
  -- interleaved ranges: the even and the odd elements of 74
  axpySelfBoth (KCL := KCL) ty "interleaved"
    ((FinHTupleMap.id h(37)).pair (FinHTupleMap.point h(2) h(0))).linearizeRowMajor
    ((FinHTupleMap.id h(37)).pair (FinHTupleMap.point h(2) h(1))).linearizeRowMajor
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (FinHTupleMap.Lemmas.disjoint_range_linearize
      (FinHTupleMap.Lemmas.disjoint_range_pair_right (FinHTupleMap.Lemmas.disjoint_range_point (by simp)))) 1
  -- two columns of an 8×3 matrix
  axpySelfBoth (KCL := KCL) ty "columns"
    ((FinHTupleMap.id h(8)).pair (FinHTupleMap.point h(3) h(0))).linearizeRowMajor
    ((FinHTupleMap.id h(8)).pair (FinHTupleMap.point h(3) h(2))).linearizeRowMajor
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (FinHTupleMap.Lemmas.disjoint_range_linearize
      (FinHTupleMap.Lemmas.disjoint_range_pair_right (FinHTupleMap.Lemmas.disjoint_range_point (by simp)))) 1
  -- two blocks of 10 elements of 30, and two adjacent blocks
  axpySelfBoth (KCL := KCL) ty "blocks"
    (Layout.contiguous1D (len := 10) (n := 30) 2 (by omega))
    (Layout.contiguous1D (len := 10) (n := 30) 15 (by omega))
    (FinHTupleMap.Lemmas.injective_contiguous1D _ _) (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
    (disjoint_contiguous1D 2 15 (by omega) (by omega) (by omega)) 1
  axpySelfBoth (KCL := KCL) ty "adjacent blocks"
    (Layout.contiguous1D (len := 12) (n := 24) 0 (by omega))
    (Layout.contiguous1D (len := 12) (n := 24) 12 (by omega))
    (FinHTupleMap.Lemmas.injective_contiguous1D _ _) (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
    (disjoint_contiguous1D 0 12 (by omega) (by omega) (by omega)) 1
  -- rows 0 and 3 of a 4×6 matrix
  axpySelfBoth (KCL := KCL) ty "rows"
    ((FinHTupleMap.point h(4) h(0)).pair (FinHTupleMap.id h(6))).linearizeRowMajor ((FinHTupleMap.point h(4) h(3)).pair (FinHTupleMap.id h(6))).linearizeRowMajor
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_point _ _) (FinHTupleMap.Lemmas.injective_id _))
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_point _ _) (FinHTupleMap.Lemmas.injective_id _))
    (FinHTupleMap.Lemmas.disjoint_range_linearize
      (FinHTupleMap.Lemmas.disjoint_range_pair_left (FinHTupleMap.Lemmas.disjoint_range_point (by simp)))) 1
  -- an empty shape: no OpenCL call
  axpySelfBoth (KCL := KCL) ty "empty"
    (Layout.contiguous1D (len := 0) (n := 5) 1 (by omega))
    (Layout.contiguous1D (len := 0) (n := 5) 3 (by omega))
    (FinHTupleMap.Lemmas.injective_contiguous1D _ _) (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
    (disjoint_contiguous1D 1 3 (by omega) (by omega) (by omega)) 0
  -- a broadcast source (not injective): a row of 6 read from `[2, 8)` added to every row of `[10, 34)`
  axpySelfCase (KCL := KCL) ty "broadcast source"
    ((Layout.contiguous1D (len := 6) (n := 40) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6)))
    (rowMajorAt (h(4).prod h(6)) 40 10 (by decide)) (injective_rowMajorAt _ _ _ _) disjoint_broadcast 1
  -- `tensorGer`
  gerCase (KCL := KCL) ty "1x1" (Layout.id h(1)) (Layout.id h(1))
    (rowMajorAt (h(1).prod h(1)) 1 0 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  gerCase (KCL := KCL) ty "17x33" (Layout.id h(17)) (Layout.id h(33))
    (rowMajorAt (h(17).prod h(33)) 561 0 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  gerCase (KCL := KCL) ty "1000x1000" (Layout.id h(1000)) (Layout.id h(1000))
    (rowMajorAt (h(1000).prod h(1000)) 1000000 0 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- rank-2 row and column groups
  gerCase (KCL := KCL) ty "rank-2 groups" (rowMajorAt h(4, 5) 25 3 (by decide))
    (rowMajorAt h(3, 6) 20 2 (by decide))
    (rowMajorAt (h(4, 5).prod h(3, 6)) 400 7 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- a transposed (column-major) `A`
  gerCase (KCL := KCL) ty "transposed A" (Layout.id h(5)) (Layout.id h(7))
    (colMajorAt (h(5).prod h(7)) 40 3 (by decide)) (injective_colMajorAt _ _ _ _) 1
  -- strided `x` and `y`
  gerCase (KCL := KCL) ty "strided x, y"
    (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.strided1D (len := 15) (n := 40) 1 2 (by omega))
    (rowMajorAt (h(20).prod h(15)) 300 0 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- rank 5 that does not merge: the host loops over the outer axis (extent 3)
  gerCase (KCL := KCL) ty "rank 5 host loop" (rowMajorAt h(3, 2, 2) 12 0 (by decide))
    (rowMajorAt h(2, 2) 4 0 (by decide))
    (colMajorAt (h(3, 2, 2).prod h(2, 2)) 48 0 (by decide)) (injective_colMajorAt _ _ _ _) 3
  -- empty shapes: no OpenCL call
  gerCase (KCL := KCL) ty "empty 0x5" (Layout.id h(0)) (Layout.id h(5))
    (rowMajorAt (h(0).prod h(5)) 7 2 (by decide)) (injective_rowMajorAt _ _ _ _) 0
  gerCase (KCL := KCL) ty "empty 4x0" (Layout.id h(4)) (Layout.id h(0))
    (rowMajorAt (h(4).prod h(0)) 7 2 (by decide)) (injective_rowMajorAt _ _ _ _) 0

end Cases

/-- Finite `Float32` data without subnormals; the products with the test scalars do not overflow. -/
def f32 (i : Nat) : Float32 :=
  if i % 23 == 7 then Float32.ofBits 0x80000000 else
  (Float32.ofNat ((i * 7919) % 2001) - 1000.0) * 0.0137

def c32 (i : Nat) : Complex32 := ⟨f32 i, f32 (i + 5000) * 0.5⟩

def f32Ty : Ty Float32 := { label := "Float32", comps := fun x => #[.f32 x], gen := f32, scalar := 1.37 }

def c32Ty : Ty Complex32 :=
  { label := "Complex32", comps := fun z => #[.f32 z.re, .f32 z.im], gen := c32, scalar := ⟨0.75, -1.25⟩ }

/-- `Float64` data: the `f32` values with low mantissa bits added (beyond binary32), so that a kernel
that rounded through `float` would be caught. -/
def f64 (i : Nat) : Float64 :=
  if i % 23 == 7 then Float.ofBits 0x8000000000000000 else
  (f32 i).toFloat * (1 + (((i * 104729) % 4093).toFloat + 1) * 2.220446049250313e-16 * 1021)

def c64 (i : Nat) : Complex64 := ⟨f64 i, f64 (i + 5000) * 0.5⟩

def f64Ty : Ty Float64 :=
  { label := "Float64", comps := fun x => #[.f64 x], gen := f64, scalar := 1.3700000000000001 }

def c64Ty : Ty Complex64 :=
  { label := "Complex64", comps := fun z => #[.f64 z.re, .f64 z.im], gen := c64,
    scalar := ⟨0.7500000000000002, -1.25⟩ }

/-- `tensorScal 2 x` with the literal `2` (a host scalar): one launch, 0 bytes up. -/
def scalLiteral : IO Unit := do
  let xH : Tensor Float32 (Fin 4096) := hostTensor f32 4096 0
  let expected := (ArrayType.tensorScal (Ks := Buffer Float32) 2 xH (Layout.id h(4096))
    (FinHTupleMap.Lemmas.injective_id _)).data
  let x : Tensor CLFloat32 (Fin 4096) ← inside Tensor.ofHost xH
  let ref ← IO.mkRef (some x)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o =>
      (o.map fun x => CLScalar.tensorScal (2 : CLFloat32) x (Layout.id h(4096)) (FinHTupleMap.Lemmas.injective_id _), none)
  let some res := res? | check false "tensorScal 2 x: lost"
  check (d == { kernelLaunches := 1 }) s!"tensorScal 2 x: counters {repr d} (expected 1 launch, 0 bytes up)"
  report "Float32 tensorScal 2 x" (← compare f32Ty "tensorScal 2 x" res.data.toBuffer expected)

def run : IO Unit := do
  runType (KCL := CLFloat32) f32Ty
  runType (KCL := CLComplex32) c32Ty
  runType (KCL := CLFloat64) f64Ty
  runType (KCL := CLComplex64) c64Ty
  scalLiteral
  IO.println "OpenCLTests.RingElementwise: ok"

end OpenCLTests.RingElementwise
