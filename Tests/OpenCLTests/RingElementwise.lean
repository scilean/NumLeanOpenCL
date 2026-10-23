import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTypeKernels

/-!
# `CLScalar.tensorScal` and `CLScalar.tensorAxpy`: the `ring.cl` kernels

For `Float32` and `Complex32` (`CL Float32`, `CL Complex32` tensors made by `Tensor.ofHost`), every case
runs the kernel and compares the result with NumLean's generic `ArrayType.tensorScal`/`tensorAxpy` on
`Buffer K`, evaluated on the host from the `Tensor.toHost` data of the device operands and the host
value of the scalar (the refinement lemmas `CLScalar.toHost_tensorScal`/`toHost_tensorAxpy` say that
this is the logical body).

**Tolerance.** The kernels compute exactly the logical body (`a * x`, `y + a * x`, complex `*` as
`⟨a*c - b*d, a*d + b*c⟩`, one operation per statement, `FP_CONTRACT OFF`), so the results are expected
to be bit-identical to the host (plan rule 5). The failing tolerance is **2 ulp per float component**
(both NaN counts as equal); the number of elements whose bits differ and the largest ulp distance are
printed for every case. The data are finite, without subnormals, and the products do not overflow.

Layouts: contiguous (`n = 0, 1, 31, 4096, 10^6`), strided, a rank-2 transposed operand (column-major
against row-major), a broadcast `x` for `tensorAxpy` (a row repeated over the rows), an empty 2-D shape
and a rank-5 shape whose layouts do not merge (host loop over the outer axis: 3 launches). The scalar
`a` is a host scalar and a pending one (element 0 of a device tensor, a device-side copy).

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
open OpenCLTests.TensorTypeKernels (rowMajorAt colMajorAt injective_rowMajorAt injective_colMajorAt)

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

/-- A scalar type of the tests: its float components (for the comparison) and its data. -/
structure Ty (K : Type) where
  label : String
  comps : K → Array Float32
  gen : Nat → K
  scalar : K

/-- The bits of all components of all elements. -/
def allBits {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] (ty : Ty K) (b : Buffer K) : Array UInt32 :=
  b.toArray.foldl (fun acc x => acc ++ (ty.comps x).map Float32.toBits) #[]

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
      if cg[j]!.toBits != cx[j]!.toBits then differs := true
      maxUlp := max maxUlp (ulpDist cg[j]! cx[j]!)
    if differs then mism := mism + 1
  check (maxUlp ≤ tolUlp) s!"{label}: {mism} elements differ, max {maxUlp} ulp > {tolUlp}"
  return (mism, maxUlp)

def report (label : String) (r : Nat × Nat) : IO Unit :=
  IO.println s!"RingElementwise: {label}: {r.1} bitwise mismatches, max {r.2} ulp"

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL]

/-- The host tensor of `N` elements `gen (seed + i)`. -/
def hostTensor (gen : Nat → K) (N seed : Nat) : Tensor K (Fin N) :=
  Tensor.ofFn fun i => gen (seed + i.val)

/-- A pending scalar of value `a`: element 0 of a device tensor (a device-side copy). Reading it on
the host syncs, which shows that it is pending. -/
def pendingScalar (a : K) : IO KCL := do
  let t : Tensor KCL (Fin 1) ← inside Tensor.ofHost (Tensor.ofFn (fun _ => a) : Tensor K (Fin 1))
  let p : KCL ← inside (fun (t : Tensor KCL (Fin 1)) => t[(0 : Fin 1)]) t
  let (_, d) ← OpenCL.withCounters (inside (fun (p : KCL) => (OpenCLType.toHost p : K)) p)
  check (d.hostSyncs == 1) s!"the scalar made by x[0] is not pending: {repr d}"
  return p

/-- A host-view device tensor (rule 1): the host `ByteArray` of `x` where a `CLBuffer` is expected. -/
def hostViewTensor {N : Nat} (x : Tensor K (Fin N)) : IO (Tensor KCL (Fin N)) := do
  let hv : CLBuffer K ← inside debugHostView x.data
  if h : hv.size = N then return CLScalar.tensorOfBuffer hv h
  else throw (IO.userError "OpenCLTests.RingElementwise: host view has the wrong size")

/-- `tensorScal` on one layout with every kind of operand (see the module docstring). -/
def scalCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {m : Nat}
    (map : Layout shape h(m)) (hmap : map.Injective) (launches : Nat) : IO Unit := do
  let label := s!"{ty.label} tensorScal {tag}"
  let xH := hostTensor ty.gen m 0
  let aHost : KCL := OpenCLType.toDevice ty.scalar
  let aPend ← pendingScalar (KCL := KCL) ty.scalar
  -- the reference, from the host data of the device operands
  let x0 : Tensor KCL (Fin m) ← inside Tensor.ofHost xH
  let xBack : Tensor K (Fin m) ← inside Tensor.toHost x0
  let aBack : K ← inside OpenCLType.toHost aPend
  let expected := (ArrayType.tensorScal (Ks := Buffer K) aBack xBack map hmap).data
  let alloc := if launches == 0 then 0 else 1
  for (aName, a) in [("host a", aHost), ("pending a", aPend)] do
    let x : Tensor KCL (Fin m) ← inside Tensor.ofHost xH
    let ref ← IO.mkRef (some x)
    let (res?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun x => CLScalar.tensorScal a x map hmap, none)
    let some res := res? | check false s!"{label}: lost"
    check (d == { kernelLaunches := launches }) s!"{label} {aName}: exclusive counters {repr d}"
    report s!"{label} {aName}" (← compare ty s!"{label} {aName}" res.data.toBuffer expected)
  -- shared output: copied on the device, the original intact
  let xS : Tensor KCL (Fin m) ← inside Tensor.ofHost xH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (x : Tensor KCL (Fin m)) => CLScalar.tensorScal aPend x map hmap) xS)
  check (d == { kernelLaunches := launches, allocations := alloc }) s!"{label}: shared counters {repr d}"
  discard <| compare ty s!"{label} shared" res.data.toBuffer expected
  check (allBits ty xS.data.toBuffer == allBits ty xH.data) s!"{label}: shared original changed"
  -- host-view output: uploaded
  let xV : Tensor KCL (Fin m) ← hostViewTensor xH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (x : Tensor KCL (Fin m)) => CLScalar.tensorScal aHost x map hmap) xV)
  check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if launches == 0 then 0 else m * e })
    s!"{label}: host-view counters {repr d}"
  discard <| compare ty s!"{label} host view" res.data.toBuffer expected
  -- determinism: 10 runs on fresh exclusive operands
  let mut first : Option (Array UInt32) := none
  for _ in [0:10] do
    let x : Tensor KCL (Fin m) ← inside Tensor.ofHost xH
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
  let aHost : KCL := OpenCLType.toDevice ty.scalar
  let aPend ← pendingScalar (KCL := KCL) ty.scalar
  let xD : Tensor KCL (Fin nx) ← inside Tensor.ofHost xH
  let y0 : Tensor KCL (Fin m) ← inside Tensor.ofHost yH
  let xBack : Tensor K (Fin nx) ← inside Tensor.toHost xD
  let yBack : Tensor K (Fin m) ← inside Tensor.toHost y0
  let aBack : K ← inside OpenCLType.toHost aPend
  let expected := (ArrayType.tensorAxpy (Ks := Buffer K) aBack xBack xmap yBack ymap hymap).data
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  for (aName, a) in [("host a", aHost), ("pending a", aPend)] do
    let y : Tensor KCL (Fin m) ← inside Tensor.ofHost yH
    let ref ← IO.mkRef (some y)
    let (res?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun y => CLScalar.tensorAxpy a xD xmap y ymap hymap, none)
    let some res := res? | check false s!"{label}: lost"
    check (d == { kernelLaunches := launches }) s!"{label} {aName}: exclusive counters {repr d}"
    report s!"{label} {aName}" (← compare ty s!"{label} {aName}" res.data.toBuffer expected)
  -- shared output
  let yS : Tensor KCL (Fin m) ← inside Tensor.ofHost yH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (y : Tensor KCL (Fin m)) => CLScalar.tensorAxpy aPend xD xmap y ymap hymap) yS)
  check (d == { kernelLaunches := launches, allocations := alloc }) s!"{label}: shared counters {repr d}"
  discard <| compare ty s!"{label} shared" res.data.toBuffer expected
  check (allBits ty yS.data.toBuffer == allBits ty yH.data) s!"{label}: shared original changed"
  -- host-view output
  let yV : Tensor KCL (Fin m) ← hostViewTensor yH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (y : Tensor KCL (Fin m)) => CLScalar.tensorAxpy aHost xD xmap y ymap hymap) yV)
  check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else m * e })
    s!"{label}: host-view y counters {repr d}"
  discard <| compare ty s!"{label} host-view y" res.data.toBuffer expected
  -- host-view `x`, exclusive `y`
  let xV : Tensor KCL (Fin nx) ← hostViewTensor xH
  let y : Tensor KCL (Fin m) ← inside Tensor.ofHost yH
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
  let mut first : Option (Array UInt32) := none
  for _ in [0:10] do
    let y : Tensor KCL (Fin m) ← inside Tensor.ofHost yH
    let ref ← IO.mkRef (some y)
    let res? ← ref.modifyGet fun o => (o.map fun y => CLScalar.tensorAxpy aPend xD xmap y ymap hymap, none)
    let some res := res? | check false s!"{label}: lost"
    let b := allBits ty res.data.toBuffer
    match first with
    | none => first := some b
    | some b0 => check (b == b0) s!"{label}: repeated runs differ"

/-- All cases for one scalar type. -/
def runType (ty : Ty K) : IO Unit := do
  for n in [0, 1, 31, 4096, 1000000] do
    let L := if n == 0 then 0 else 1
    scalCase (KCL := KCL) ty s!"contiguous n={n}" (Layout.id h(n)) (FinHTupleMap.injective_id _) L
    axpyCase (KCL := KCL) ty s!"contiguous n={n}" (Layout.id h(n)) (Layout.id h(n))
      (FinHTupleMap.injective_id _) L
  -- strided: every third element from 2, into every second one from 1
  scalCase (KCL := KCL) ty "strided" (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.injective_strided1D _ _ _) 1
  axpyCase (KCL := KCL) ty "strided" (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.strided1D (n := 45) 1 2 (by omega)) (FinHTupleMap.injective_strided1D _ _ _) 1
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

end Cases

/-- Finite `Float32` data without subnormals; the products with the test scalars do not overflow. -/
def f32 (i : Nat) : Float32 :=
  if i % 23 == 7 then Float32.ofBits 0x80000000 else
  (Float32.ofNat ((i * 7919) % 2001) - 1000.0) * 0.0137

def c32 (i : Nat) : Complex32 := ⟨f32 i, f32 (i + 5000) * 0.5⟩

def f32Ty : Ty Float32 := { label := "Float32", comps := fun x => #[x], gen := f32, scalar := 1.37 }

def c32Ty : Ty Complex32 :=
  { label := "Complex32", comps := fun z => #[z.re, z.im], gen := c32, scalar := ⟨0.75, -1.25⟩ }

/-- `tensorScal 2 x` with the literal `2` (a host scalar): one launch, 0 bytes up. -/
def scalLiteral : IO Unit := do
  let xH : Tensor Float32 (Fin 4096) := hostTensor f32 4096 0
  let expected := (ArrayType.tensorScal (Ks := Buffer Float32) 2 xH (Layout.id h(4096))
    (FinHTupleMap.injective_id _)).data
  let x : Tensor CLFloat32 (Fin 4096) ← inside Tensor.ofHost xH
  let ref ← IO.mkRef (some x)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o =>
      (o.map fun x => CLScalar.tensorScal (2 : CLFloat32) x (Layout.id h(4096)) (FinHTupleMap.injective_id _), none)
  let some res := res? | check false "tensorScal 2 x: lost"
  check (d == { kernelLaunches := 1 }) s!"tensorScal 2 x: counters {repr d} (expected 1 launch, 0 bytes up)"
  report "Float32 tensorScal 2 x" (← compare f32Ty "tensorScal 2 x" res.data.toBuffer expected)

def run : IO Unit := do
  runType (KCL := CLFloat32) f32Ty
  runType (KCL := CLComplex32) c32Ty
  scalLiteral
  IO.println "OpenCLTests.RingElementwise: ok"

end OpenCLTests.RingElementwise
