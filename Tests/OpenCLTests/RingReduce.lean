/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTypeKernels
import OpenCLTests.RingElementwise

/-!
# `CLScalar.tensorSum` and `CLScalar.tensorDot`: the two-stage tree reductions

For `Float32` and `Complex32`, every case runs the reduction on device tensors (made by `Tensor.ofHost`)
and compares the pending result, read back afterwards, with:

* **the logical body evaluated on the host**: `OpenCL.Spec.tensorSum (Ks := Buffer K)` /
  `OpenCL.Spec.tensorDot (Ks := Buffer K)` on the `Tensor.toHost` data (`CLScalar.toHost_tensorSum` says
  that this is the host value of the logical body). The kernels add in exactly the order of the tree,
  so the result is expected to be bit-identical; the failing tolerance is that of
  `OpenCLTests.RingElementwise`, **2 ulp per float component**, and the bitwise mismatch and the ulp
  distance are printed;
* **NumLean's sequential reference** `ArrayType.tensorSum`/`tensorDot` on `Buffer K` (a left fold), as a
  sanity check: the tree and the fold are two orders of the same sum, each within `γ(k)·Σ|terms|` of the
  exact sum (`γ(k) = k·u/(1 - k·u)`, `u = 2^-24`, the standard a-priori bound for a sum of `N` terms by
  any tree of depth `≤ N`, as in NumLean's rounding lemmas for left folds). So per float component
  `|gpu − seq| ≤ 2·γ(N + 2)·W + (N + 2)·2^-126`, where `W = Σ|xᵢ|` (component-wise) for the sum and
  `W = Σ|xᵢ|·|yᵢ|` (moduli) for the dot (`+ 2` covers the roundings of a complex product), and the last
  term covers underflow. Computed in `Float`; the data are finite.

Data: mixed signs and magnitudes (`± (1 + k/1000) · 2^e`, `e ∈ [-10, 10]`) and some `-0`.
Layouts: contiguous `n = 0, 1, 31, 4096, 10^6`, strided, transposed (5×7 and 1000×1000), a broadcast `x`
(a row repeated over the rows), an empty 2-D shape and a rank-5 shape that does not merge (packed into a
contiguous temporary first).

Exact counters (0 syncs, 0 bytes down everywhere): 2 launches, 2 allocations, 0 bytes up; a host-view
`x` adds 1 allocation and its bytes up; the rank-5 pack adds per packed operand 1 allocation and the 3
launches of `copy_layout`; an empty shape: nothing, and the result is the host scalar `+0`.

Determinism: the bits are the same under the local-size caps 256, 64, 32 and 1 (`OpenCL.debugSetLocalSizeCap`)
as without a cap, and over 10 runs. `tensorScal (tensorSum x) y` costs 0 syncs and 0 bytes up, and reading
`y` back 1 sync. The complex dot conjugates its left operand: `star ⟨1, 2⟩ * ⟨3, 4⟩ = ⟨11, -2⟩`.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside debugHostView)
open OpenCLTests.TensorTypeKernels (rowMajorAt colMajorAt injective_rowMajorAt injective_colMajorAt)
open OpenCLTests.RingElementwise (Ty compare report hostTensor hostViewTensor allBits)

namespace OpenCLTests.RingReduce

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.RingReduce: {msg}")

/-- `γ(k) = k·u/(1 - k·u)` with `u = 2^-24` (infinite when `k·u ≥ 1`). -/
def gamma (k : Nat) : Float :=
  let ku := k.toFloat * Float.ofScientific 59604644775390625 true 24
  if ku ≥ 1 then Float.inf else ku / (1 - ku)

/-- The sanity bound `2·γ(N + 2)·W + (N + 2)·2^-126`. -/
def seqBound (N : Nat) (W : Float) : Float :=
  2 * gamma (N + 2) * W + (N + 2).toFloat * Float.ofScientific 1175494350822287507968736537222245677819 true 76

/-- The layouts' entries in the row-major order of the shape (the order of the tree). -/
def entries {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] [HasDefaultFlatRepr K (Buffer K)] {r : Rank}
    {shape : Shape r} {n : Nat} (x : Tensor K (Fin n)) (xmap : Layout shape h(n)) : Array K :=
  Array.ofFn fun j => OpenCL.Spec.entryAt x xmap j

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL] [CLRoundingSpec K]

/-- The host value of a scalar (1 sync for a pending one). -/
def hostVal (x : CL K) : IO K := inside OpenCLType.toHost x

/-- The host value of a scalar as a one-element buffer, for `compare`. -/
def hostBuf (x : CL K) : IO (Buffer K) := do
  return Buffer.ofArray #[← hostVal x]

/-- The sanity check against the sequential reference: per component `|gpu − seq| ≤ seqBound N W`. -/
def sanity (ty : Ty K) (label : String) (N : Nat) (gpu seq : K) (W : Array Float) : IO Unit := do
  let g := ty.comps gpu
  let s := ty.comps seq
  let mut worst := 0.0
  for j in [0:g.size] do
    let d := (g[j]!.toFloat - s[j]!.toFloat).abs
    let b := seqBound N W[j]!
    check (d ≤ b) s!"{label}: |gpu - seq| = {d} > bound {b} (component {j})"
    if W[j]! > 0 then worst := max worst (d / W[j]!)
  IO.println s!"RingReduce: {label}: |gpu - seq| / W ≤ {worst} (bound factor 2·γ(N+2) = {2 * gamma (N + 2)})"

/-- `Σ|xᵢ|` per component. -/
def absSums (ty : Ty K) (xs : Array K) : Array Float :=
  xs.foldl (fun (acc : Array Float) x =>
      (acc.zip (ty.comps x)).map fun (p : Float × OpenCLTests.RingElementwise.Comp) => p.1 + p.2.toFloat.abs)
    (Array.replicate (ty.comps (ty.gen 0)).size 0)

/-- The modulus of a scalar (in `Float`). -/
def modulus (ty : Ty K) (x : K) : Float :=
  ((ty.comps x).foldl (fun (acc : Float) (c : OpenCLTests.RingElementwise.Comp) => acc + c.toFloat * c.toFloat) 0).sqrt

/-- `tensorSum` on one layout (see the module docstring); `extraLaunches`/`extraAllocs` are those of the
rank-5 pack. -/
def sumCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {n : Nat} (xmap : Layout shape h(n))
    (extraLaunches extraAllocs : Nat := 0) : IO Unit := do
  let label := s!"{ty.label} tensorSum {tag}"
  let N := shape.numel
  let xH := hostTensor ty.gen n 0
  let xD : (CL K)^[n] ← inside Tensor.ofHost xH
  let xBack : Tensor K (Fin n) ← inside Tensor.toHost xD
  let spec := OpenCL.Spec.tensorSum (Ks := Buffer K) xBack xmap
  -- the kernel, with exact counters
  let (res, d) ← OpenCL.withCounters (inside (fun (x : (CL K)^[n]) => CLScalar.tensorSum x xmap) xD)
  let expectD : OpenCL.Counters :=
    if N == 0 then {} else { kernelLaunches := 2 + extraLaunches, allocations := 2 + extraAllocs }
  check (d == expectD) s!"{label}: counters {repr d}"
  let gotK ← hostVal res
  let got := Buffer.ofArray #[gotK]
  report label (← compare ty label got (Buffer.ofArray #[spec]))
  -- the sequential reference
  if N > 0 then
    let seq := ArrayType.tensorSum (Ks := Buffer K) xBack xmap
    sanity ty label N gotK seq (absSums ty (entries xBack xmap))
  -- host-view `x`
  let xV : (CL K)^[n] ← hostViewTensor xH
  let (res, d) ← OpenCL.withCounters (inside (fun (x : (CL K)^[n]) => CLScalar.tensorSum x xmap) xV)
  let expectV : OpenCL.Counters := if N == 0 then {} else
    { kernelLaunches := 2 + extraLaunches, allocations := 3 + extraAllocs, bytesUp := n * e }
  check (d == expectV) s!"{label}: host-view counters {repr d}"
  discard <| compare ty s!"{label} host view" (← hostBuf res) (Buffer.ofArray #[spec])
  -- determinism over 10 runs
  let bits0 := allBits ty got
  for _ in [0:10] do
    let res ← inside (fun (x : (CL K)^[n]) => CLScalar.tensorSum x xmap) xD
    check (allBits ty (← hostBuf res) == bits0) s!"{label}: repeated runs differ"

/-- `tensorDot` on one pair of layouts. -/
def dotCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {nx ny : Nat}
    (xmap : Layout shape h(nx)) (ymap : Layout shape h(ny)) (extraLaunches extraAllocs : Nat := 0) :
    IO Unit := do
  let label := s!"{ty.label} tensorDot {tag}"
  let N := shape.numel
  let xH := hostTensor ty.gen nx 0
  let yH := hostTensor ty.gen ny 7777
  let xD : (CL K)^[nx] ← inside Tensor.ofHost xH
  let yD : (CL K)^[ny] ← inside Tensor.ofHost yH
  let xBack : Tensor K (Fin nx) ← inside Tensor.toHost xD
  let yBack : Tensor K (Fin ny) ← inside Tensor.toHost yD
  let spec := OpenCL.Spec.tensorDot (Ks := Buffer K) xBack xmap yBack ymap
  let dot := fun (p : (CL K)^[nx] × (CL K)^[ny]) => CLScalar.tensorDot p.1 xmap p.2 ymap
  let (res, d) ← OpenCL.withCounters (inside dot (xD, yD))
  let expectD : OpenCL.Counters :=
    if N == 0 then {} else { kernelLaunches := 2 + extraLaunches, allocations := 2 + extraAllocs }
  check (d == expectD) s!"{label}: counters {repr d}"
  let gotK ← hostVal res
  let got := Buffer.ofArray #[gotK]
  report label (← compare ty label got (Buffer.ofArray #[spec]))
  if N > 0 then
    let seq := ArrayType.tensorDot (Ks := Buffer K) xBack xmap yBack ymap
    let xe := entries xBack xmap
    let ye := entries yBack ymap
    let W := (xe.zip ye).foldl (fun acc (a, b) => acc + modulus ty a * modulus ty b) 0
    sanity ty label N gotK seq (Array.replicate (ty.comps spec).size W)
  -- host-view `x`
  let xV : (CL K)^[nx] ← hostViewTensor xH
  let (res, d) ← OpenCL.withCounters (inside dot (xV, yD))
  let expectV : OpenCL.Counters := if N == 0 then {} else
    { kernelLaunches := 2 + extraLaunches, allocations := 3 + extraAllocs, bytesUp := nx * e }
  check (d == expectV) s!"{label}: host-view counters {repr d}"
  discard <| compare ty s!"{label} host view" (← hostBuf res) (Buffer.ofArray #[spec])
  let bits0 := allBits ty got
  for _ in [0:10] do
    let res ← inside dot (xD, yD)
    check (allBits ty (← hostBuf res) == bits0) s!"{label}: repeated runs differ"

/-- The bits do not depend on the local size: caps 256, 64, 32, 1 against no cap. -/
def capsCase (ty : Ty K) (tag : String) {r : Rank} {shape : Shape r} {n : Nat}
    (xmap : Layout shape h(n)) : IO Unit := do
  let label := s!"{ty.label} {tag}"
  let xD : (CL K)^[n] ← inside Tensor.ofHost (hostTensor ty.gen n 0)
  let yD : (CL K)^[n] ← inside Tensor.ofHost (hostTensor ty.gen n 7777)
  let run : IO (Array UInt64 × Array UInt64) := do
    let s ← inside (fun (x : (CL K)^[n]) => CLScalar.tensorSum x xmap) xD
    let t ← inside (fun (p : (CL K)^[n] × (CL K)^[n]) => CLScalar.tensorDot p.1 xmap p.2 xmap)
      (xD, yD)
    return (allBits ty (← hostBuf s), allBits ty (← hostBuf t))
  OpenCL.debugSetLocalSizeCap 0
  let base ← run
  for cap in [256, 64, 32, 1] do
    OpenCL.debugSetLocalSizeCap cap
    let got ← try run finally OpenCL.debugSetLocalSizeCap 0
    check (got == base) s!"{label}: local-size cap {cap} changes the bits"
  IO.println s!"RingReduce: {label}: identical bits under local-size caps 256, 64, 32, 1"

/-- `tensorScal (tensorSum x) y`: the pending sum goes into the next kernel without a sync. -/
def scalOfSum (ty : Ty K) : IO Unit := do
  let label := s!"{ty.label} tensorScal (tensorSum x) y"
  let n := 4096
  let xH := hostTensor ty.gen n 0
  let yH := hostTensor ty.gen n 3000
  let idm := Layout.id h(n)
  let hid : idm.Injective := FinHTupleMap.Lemmas.injective_id _
  let x : (CL K)^[n] ← inside Tensor.ofHost xH
  let y : (CL K)^[n] ← inside Tensor.ofHost yH
  let ref ← IO.mkRef (some (x, y))
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o =>
      (o.map fun (x, y) => CLScalar.tensorScal (CLScalar.tensorSum x idm) y idm hid, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == { kernelLaunches := 3, allocations := 2 }) s!"{label}: counters before readback {repr d}"
  let (back, d) ← OpenCL.withCounters (inside (fun (t : (CL K)^[n]) => (Tensor.toHost (X := K) t)) res)
  check (d == { hostSyncs := 1, bytesDown := n * e }) s!"{label}: readback counters {repr d}"
  let s := OpenCL.Spec.tensorSum (Ks := Buffer K) xH idm
  let expected := (ArrayType.tensorScal (Ks := Buffer K) s yH idm hid).data
  report label (← compare ty label back.data expected)

/-- All cases for one scalar type. -/
def runType (ty : Ty K) : IO Unit := do
  for n in [0, 1, 31, 4096, 1000000] do
    sumCase (KCL := KCL) ty s!"contiguous n={n}" (Layout.id h(n))
    dotCase (KCL := KCL) ty s!"contiguous n={n}" (Layout.id h(n)) (Layout.id h(n))
  sumCase (KCL := KCL) ty "strided" (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
  dotCase (KCL := KCL) ty "strided" (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.strided1D (n := 45) 1 2 (by omega))
  sumCase (KCL := KCL) ty "transposed 5x7" (colMajorAt h(5, 7) 40 3 (by decide))
  dotCase (KCL := KCL) ty "transposed 5x7" (colMajorAt h(5, 7) 40 3 (by decide))
    (rowMajorAt h(5, 7) 39 4 (by decide))
  sumCase (KCL := KCL) ty "transposed 1000x1000" (colMajorAt h(1000, 1000) 1000000 0 (by decide))
  dotCase (KCL := KCL) ty "transposed 1000x1000" (colMajorAt h(1000, 1000) 1000000 0 (by decide))
    (rowMajorAt h(1000, 1000) 1000000 0 (by decide))
  sumCase (KCL := KCL) ty "broadcast x"
    ((Layout.contiguous1D (len := 6) (n := 10) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6)))
  dotCase (KCL := KCL) ty "broadcast x"
    ((Layout.contiguous1D (len := 6) (n := 10) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6)))
    (rowMajorAt (h(4).prod h(6)) 30 1 (by decide))
  sumCase (KCL := KCL) ty "empty 2D" (colMajorAt h(3, 0) 2 0 (by decide))
  dotCase (KCL := KCL) ty "empty 2D" (rowMajorAt h(3, 0) 4 1 (by decide)) (colMajorAt h(3, 0) 2 0 (by decide))
  -- rank 5 without merges: packed first (1 allocation and 3 `copy_layout` launches per operand)
  sumCase (KCL := KCL) ty "rank 5 pack" (colMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide)) 3 1
  dotCase (KCL := KCL) ty "rank 5 pack" (rowMajorAt h(3, 2, 3, 2, 2) 80 5 (by decide))
    (colMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide)) 6 2
  capsCase (KCL := KCL) ty "caps n=1000000" (Layout.id h(1000000))
  capsCase (KCL := KCL) ty "caps transposed 5x7" (colMajorAt h(5, 7) 40 3 (by decide))
  scalOfSum (KCL := KCL) ty

end Cases

/-- Mixed signs and magnitudes `± (1 + k/1000) · 2^e`, `e ∈ [-10, 10]`, and some `-0`. -/
def mixed (i : Nat) : Float32 :=
  if i % 97 == 3 then Float32.ofBits 0x80000000 else
  let m : Float32 := 1 + Float32.ofNat ((i * 7919) % 1000) / 1000
  let ex := (i * 31) % 21
  let p : Float32 := Float32.ofBits ((127 + ex - 10).toUInt32 <<< 23)
  if (i * 13) % 5 < 2 then -(m * p) else m * p

def mixedC (i : Nat) : Complex32 := ⟨mixed i, mixed (i + 4999)⟩

def f32Ty : Ty Float32 := { label := "Float32", comps := fun x => #[.f32 x], gen := mixed, scalar := 1 }

/-- `mixed` in `Float64` with mantissa bits beyond binary32. -/
def mixed64 (i : Nat) : Float64 :=
  if i % 97 == 3 then Float.ofBits 0x8000000000000000 else
  (mixed i).toFloat * (1 + (((i * 7919) % 1000).toFloat + 1) * 9.094947017729282e-13)

def mixedC64 (i : Nat) : Complex64 := ⟨mixed64 i, mixed64 (i + 4999)⟩

def f64Ty : Ty Float64 := { label := "Float64", comps := fun x => #[.f64 x], gen := mixed64, scalar := 1 }

def c64Ty : Ty Complex64 :=
  { label := "Complex64", comps := fun z => #[.f64 z.re, .f64 z.im], gen := mixedC64, scalar := ⟨1, 0⟩ }

def c32Ty : Ty Complex32 :=
  { label := "Complex32", comps := fun z => #[.f32 z.re, .f32 z.im], gen := mixedC, scalar := ⟨1, 0⟩ }

/-- The complex dot conjugates its left operand: `star ⟨1, 2⟩ * ⟨3, 4⟩ = ⟨11, -2⟩` (not `⟨-5, 10⟩`). -/
def conjugation : IO Unit := do
  let x : Tensor CLComplex32 (Fin 1) ← inside Tensor.ofHost (Tensor.ofFn (fun _ => (⟨1, 2⟩ : Complex32)) :
    Tensor Complex32 (Fin 1))
  let y : Tensor CLComplex32 (Fin 1) ← inside Tensor.ofHost (Tensor.ofFn (fun _ => (⟨3, 4⟩ : Complex32)) :
    Tensor Complex32 (Fin 1))
  let d ← inside (fun (p : Tensor CLComplex32 (Fin 1) × Tensor CLComplex32 (Fin 1)) =>
    CLScalar.tensorDot p.1 (Layout.id h(1)) p.2 (Layout.id h(1))) (x, y)
  let z := d.toHost
  check (z.re == 11 && z.im == -2) s!"complex dot: {z.re} + {z.im} i, expected 11 - 2 i (star on the left)"

/-- The elementwise ring kernels honour the local-size cap: `tensorScal` of 1000 elements under a cap of
7 (the global size is rounded up to a multiple) gives the uncapped bits. -/
def capElementwise : IO Unit := do
  let xH : Tensor Float32 (Fin 1000) := hostTensor mixed 1000 0
  let idm := Layout.id h(1000)
  let hid : idm.Injective := FinHTupleMap.Lemmas.injective_id _
  let scal := fun (x : Tensor CLFloat32 (Fin 1000)) => CLScalar.tensorScal (1.5 : CLFloat32) x idm hid
  let x0 : Tensor CLFloat32 (Fin 1000) ← inside Tensor.ofHost xH
  let base ← inside (fun t => (Tensor.toHost (X := Float32) t).data) (← inside scal x0)
  OpenCL.debugSetLocalSizeCap 7
  let capped ← try
      let x1 : Tensor CLFloat32 (Fin 1000) ← inside Tensor.ofHost xH
      inside (fun t => (Tensor.toHost (X := Float32) t).data) (← inside scal x1)
    finally OpenCL.debugSetLocalSizeCap 0
  check (allBits f32Ty capped == allBits f32Ty base) "tensorScal under a local-size cap of 7 differs"

/-- Prints (does not check) the time of `tensorSum`/`tensorDot` of `10^6` `Float32` with the readback of
the result (one sync), the median of five, programs already built; and of the host evaluation of the
spec. -/
def measure : IO Unit := do
  let n := 1000000
  let xH : Tensor Float32 (Fin n) := hostTensor mixed n 0
  let x : Tensor CLFloat32 (Fin n) ← inside Tensor.ofHost xH
  let idm := Layout.id h(n)
  let time (act : IO Unit) : IO Float := do
    let mut ts : Array Float := #[]
    for _ in [0:5] do
      let t0 ← IO.monoNanosNow
      act
      let t1 ← IO.monoNanosNow
      ts := ts.push ((t1 - t0).toFloat / 1e6)
    return (ts.qsort (· < ·))[2]!
  let tSum ← time do
    let s ← inside (fun (x : Tensor CLFloat32 (Fin n)) => CLScalar.tensorSum x idm) x
    discard <| inside CLFloat32.toHost s
  let tDot ← time do
    let s ← inside (fun (x : Tensor CLFloat32 (Fin n)) => CLScalar.tensorDot x idm x idm) x
    discard <| inside CLFloat32.toHost s
  let tHost ← time do
    discard <| inside (fun (x : Tensor Float32 (Fin n)) => OpenCL.Spec.tensorSum (Ks := Buffer Float32) x idm) xH
  IO.println s!"RingReduce: measure n=10^6 Float32: tensorSum + readback {tSum} ms, tensorDot + readback {tDot} ms; host spec tensorSum {tHost} ms"

def run : IO Unit := do
  conjugation
  capElementwise
  runType (KCL := CLFloat32) f32Ty
  runType (KCL := CLComplex32) c32Ty
  runType (KCL := CLFloat64) f64Ty
  runType (KCL := CLComplex64) c64Ty
  measure
  IO.println "OpenCLTests.RingReduce: ok"

end OpenCLTests.RingReduce
