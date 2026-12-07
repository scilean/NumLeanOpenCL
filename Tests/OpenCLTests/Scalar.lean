/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer

/-!
# Device scalar tests

The exit criterion (`CL Float32 = CLFloat32` by `rfl`, instances found through `CL Float32`),
host round trips with all counters zero, `ofElem` of a device buffer and of a host view, the
exact counters of observing a pending scalar (never memoized), and the host-data operations
(`<`, `≤`, `==`, `toString`) on host and pending operands.

Inputs of the measured calls are read from an `IO.Ref` inside the action (`inside`), so that the
compiler can neither hoist nor share the calls.
-/

open NumLean

section ExitCriterion

example : CL Float32 = CLFloat32 := rfl
example : CL Complex32 = CLComplex32 := rfl
example : Inhabited (CL Float32) := inferInstance
example : Inhabited (CL Complex32) := inferInstance
example : OpenCLType Float32 (CL Float32) := inferInstance
example : OpenCLType Complex32 (CL Complex32) := inferInstance
example : LT (CL Float32) := inferInstance
example : LE (CL Float32) := inferInstance
example (a b : CL Float32) : Decidable (a < b) := inferInstance
example (a b : CL Float32) : Decidable (a ≤ b) := inferInstance
example : BEq (CL Float32) := inferInstance
example : ToString (CL Float32) := inferInstance
example : Repr (CL Float32) := inferInstance
example : OfNat (CL Float32) 3 := inferInstance
example : OfScientific (CL Float32) := inferInstance
example : Zero (CL Float32) := inferInstance
example : One (CL Float32) := inferInstance
example : BEq (CL Complex32) := inferInstance
example : ToString (CL Complex32) := inferInstance
example : Repr (CL Complex32) := inferInstance
example : OfNat (CL Complex32) 3 := inferInstance
example : Zero (CL Complex32) := inferInstance
example : One (CL Complex32) := inferInstance

-- the round trips by eta, through the class
example (a : CL Float32) : OpenCLType.toDevice (OpenCLType.toHost (K := Float32) a) = a := by simp
example (x : Float32) : OpenCLType.toHost (K := Float32) (OpenCLType.toDevice x : CL Float32) = x := by simp
example (a : CL Complex32) : OpenCLType.toDevice (OpenCLType.toHost (K := Complex32) a) = a := by simp

end ExitCriterion

namespace OpenCLTests.Scalar

open OpenCLTests.CLBuffer (inside debugHostView)

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.Scalar: {msg}")

/-- One 4-byte read: 1 sync, 4 bytes down, 1 scalar transfer. -/
def read4 : OpenCL.Counters := { hostSyncs := 1, bytesDown := 4, scalarTransfers := 1 }
/-- One 8-byte read. -/
def read8 : OpenCL.Counters := { hostSyncs := 1, bytesDown := 8, scalarTransfers := 1 }

/-- Where the elementary functions of the device scalars run in this process (`NumLean.scalarFnOnDevice`):
`NUMLEAN_OPENCL_SCALAR_FN=device` on the device, otherwise on the host. -/
def fnOnDevice : IO Bool := return (← IO.getEnv "NUMLEAN_OPENCL_SCALAR_FN") == some "device"

/-- The counters of an elementary function on the host (the default mode) with `n` pending operands of `eb`
bytes: one read of each, no launch, no allocation. -/
def hostFnCounters (n eb : Nat) : OpenCL.Counters :=
  { hostSyncs := n, bytesDown := n * eb, scalarTransfers := n }

/-- The `Float32` values of the round trips: normal, signed zeros, infinities, subnormals, NaN. -/
def specials : List Float32 :=
  [0, Float32.ofBits 0x80000000, 1, -1.5, 3.25, 1e-3, 1e30, Float32.ofBits 0x7f7fffff,
   Float32.ofBits 0x7f800000, Float32.ofBits 0xff800000, Float32.ofBits 1, Float32.ofBits 0x007fffff,
   Float32.ofBits 0x80000001, Float32.ofBits 0x7fc00000]

/-- Same value: the same bits, or both NaN. -/
def same (a b : Float32) : Bool := a.toBits == b.toBits || (a.isNaN && b.isNaN)

def sameC (a b : Complex32) : Bool := same a.re b.re && same a.im b.im

def complexes : List Complex32 :=
  (specials.zip (specials.reverse)).map fun (a, b) => ⟨a, b⟩

/-- Host scalars: `toDevice`, `toHost` and their composition touch no counter. -/
def hostRoundTrips : IO Unit := do
  for x in specials do
    let (s, d) ← OpenCL.withCounters (inside CLFloat32.toDevice x)
    check (d == {}) s!"toDevice {x}: counters {repr d}"
    let (y, d) ← OpenCL.withCounters (inside CLFloat32.toHost s)
    check (d == {}) s!"toHost of a host scalar {x}: counters {repr d}"
    check (same x y) s!"Float32 round trip of {x}: {y}"
    let (y, d) ← OpenCL.withCounters (inside (fun x => (CLFloat32.toDevice x).toHost) x)
    check (d == {} && same x y) s!"toHost (toDevice {x}): {y}, {repr d}"
  for z in complexes do
    let (s, d) ← OpenCL.withCounters (inside CLComplex32.toDevice z)
    check (d == {}) s!"toDevice ({z.re}, {z.im}): counters {repr d}"
    let (w, d) ← OpenCL.withCounters (inside CLComplex32.toHost s)
    check (d == {} && sameC z w) s!"Complex32 round trip of ({z.re}, {z.im}): ({w.re}, {w.im}), {repr d}"
  -- the two parts are not swapped
  let (w, _) ← OpenCL.withCounters (inside (fun (z : Complex32) => (CLComplex32.toDevice z).toHost) ⟨1, 2⟩)
  check (w.re == 1 && w.im == 2) s!"Complex32 parts: ({w.re}, {w.im})"
  -- the instance values and the eta laws
  let (d, c) ← OpenCL.withCounters (inside (fun (_ : Unit) => (default : CLFloat32).toHost) ())
  check (c == {} && same d 0) s!"default CLFloat32: {d}, {repr c}"
  let (d, c) ← OpenCL.withCounters (inside (fun (_ : Unit) => (default : CLComplex32).toHost) ())
  check (c == {} && sameC d ⟨0, 0⟩) s!"default CLComplex32: ({d.re}, {d.im}), {repr c}"

/-- Element `i` of `xs` as a scalar (the index is in range in the tests). -/
def ofElemAt (xs : CLBuffer Float32) (i : Nat) : CLFloat32 :=
  if h : i < xs.size then CLFloat32.ofElem xs i h else default

def ofElemAtC (xs : CLBuffer Complex32) (i : Nat) : CLComplex32 :=
  if h : i < xs.size then CLComplex32.ofElem xs i h else default

def elemsF (m : Nat) : Array Float32 :=
  Array.ofFn fun (i : Fin m) => Float32.ofNat i.val * 0.5 - 3.0

def elemsC (m : Nat) : Array Complex32 :=
  Array.ofFn fun (i : Fin m) => ⟨Float32.ofNat i.val * 0.5 - 3.0, 100 - Float32.ofNat i.val⟩

/-- `ofElem` of a device buffer: 1 allocation, nothing else; `toHost` of the result: exactly one
read each time, never memoized. -/
def ofElemTests : IO Unit := do
  let arr := elemsF 10
  let b : Buffer Float32 := Buffer.ofArray arr
  let xs ← inside CLBuffer.ofBuffer b
  for i in [0, 3, 9] do
    let (s, d) ← OpenCL.withCounters (inside (fun p : CLBuffer Float32 × Nat => ofElemAt p.1 p.2) (xs, i))
    check (d == { allocations := 1 }) s!"ofElem {i}: counters {repr d}"
    let (v, d) ← OpenCL.withCounters (inside CLFloat32.toHost s)
    check (d == read4) s!"toHost of ofElem {i}: counters {repr d}"
    check (same v arr[i]!) s!"ofElem {i}: {v}, expected {arr[i]!}"
    -- observing twice, in two separate actions: two syncs, the same value
    let (v', d') ← OpenCL.withCounters (inside CLFloat32.toHost s)
    check (d' == read4 && same v v') s!"second toHost of ofElem {i}: {repr d'}"
    -- the buffer is unchanged and the scalar does not alias it
    let (b', _) ← OpenCL.withCounters (inside CLBuffer.toBuffer xs)
    check (b'.toArray.map Float32.toBits == arr.map Float32.toBits) "ofElem changed its buffer"
  -- Complex32
  let arrC := elemsC 7
  let ysC ← inside CLBuffer.ofBuffer (Buffer.ofArray arrC)
  for i in [0, 2, 6] do
    let (s, d) ← OpenCL.withCounters (inside (fun p : CLBuffer Complex32 × Nat => ofElemAtC p.1 p.2) (ysC, i))
    check (d == { allocations := 1 }) s!"ofElem (complex) {i}: counters {repr d}"
    let (v, d) ← OpenCL.withCounters (inside CLComplex32.toHost s)
    check (d == read8) s!"toHost of ofElem (complex) {i}: counters {repr d}"
    check (sameC v (arrC.getD i ⟨0, 0⟩)) s!"ofElem (complex) {i}: ({v.re}, {v.im})"
    let (v', d') ← OpenCL.withCounters (inside CLComplex32.toHost s)
    check (d' == read8 && sameC v v') s!"second toHost of ofElem (complex) {i}: {repr d'}"
  -- a host view of the buffer (rule 1): a host scalar, nothing counted
  let hv : CLBuffer Float32 ← inside debugHostView b
  for i in [0, 4, 9] do
    let (s, d) ← OpenCL.withCounters (inside (fun p : CLBuffer Float32 × Nat => ofElemAt p.1 p.2) (hv, i))
    check (d == {}) s!"ofElem of a host view {i}: counters {repr d}"
    let (v, d) ← OpenCL.withCounters (inside CLFloat32.toHost s)
    check (d == {} && same v arr[i]!) s!"toHost of ofElem of a host view {i}: {v}, {repr d}"
  let hvC : CLBuffer Complex32 ← inside debugHostView (Buffer.ofArray arrC)
  for i in [0, 3, 6] do
    let (s, d) ← OpenCL.withCounters (inside (fun p : CLBuffer Complex32 × Nat => ofElemAtC p.1 p.2) (hvC, i))
    check (d == {}) s!"ofElem (complex) of a host view {i}: counters {repr d}"
    let (v, d) ← OpenCL.withCounters (inside CLComplex32.toHost s)
    check (d == {} && sameC v (arrC.getD i ⟨0, 0⟩)) s!"toHost (complex) of ofElem of a host view {i}: {repr d}"

/-- The host-data operations: no sync on host operands, one per pending operand. -/
def hostDataTests : IO Unit := do
  let arr := elemsF 10
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray arr)
  -- `arr[4] = -1.0`, `arr[8] = 1.0`
  let host (x : Float32) : CLFloat32 := CLFloat32.toDevice x
  let pend (i : Nat) : IO CLFloat32 := do
    let (s, _) ← OpenCL.withCounters (inside (fun p : CLBuffer Float32 × Nat => ofElemAt p.1 p.2) (xs, i))
    return s
  let p4 ← pend 4
  let p8 ← pend 8
  let h0 := host 0
  let h2 := host 2
  let lt (p : CLFloat32 × CLFloat32) : Bool := decide (p.1 < p.2)
  let le (p : CLFloat32 × CLFloat32) : Bool := decide (p.1 ≤ p.2)
  let beq (p : CLFloat32 × CLFloat32) : Bool := p.1 == p.2
  -- host operands: 0 syncs
  let (r, d) ← OpenCL.withCounters (inside lt (h0, h2))
  check (r && d == {}) s!"decide (0 < 2) on host scalars: {r}, {repr d}"
  let (r, d) ← OpenCL.withCounters (inside le (h2, h0))
  check (!r && d == {}) s!"decide (2 ≤ 0) on host scalars: {r}, {repr d}"
  let (r, d) ← OpenCL.withCounters (inside beq (h2, h2))
  check (r && d == {}) s!"2 == 2 on host scalars: {r}, {repr d}"
  -- one pending operand: 1 sync, on either side
  let (r, d) ← OpenCL.withCounters (inside lt (p4, h0))
  check (r && d == read4) s!"decide (pending < host): {r}, {repr d}"
  let (r, d) ← OpenCL.withCounters (inside lt (h0, p8))
  check (r && d == read4) s!"decide (host < pending): {r}, {repr d}"
  let (r, d) ← OpenCL.withCounters (inside le (p8, h0))
  check (!r && d == read4) s!"decide (pending ≤ host): {r}, {repr d}"
  let (r, d) ← OpenCL.withCounters (inside beq (p8, host 1))
  check (r && d == read4) s!"pending == host: {r}, {repr d}"
  -- two pending operands: two syncs
  let (r, d) ← OpenCL.withCounters (inside lt (p4, p8))
  check (r && d == { hostSyncs := 2, bytesDown := 8, scalarTransfers := 2 })
    s!"decide (pending < pending): {r}, {repr d}"
  -- `toString` and `repr`
  let (s, d) ← OpenCL.withCounters (inside toString h2)
  check (s == toString (2 : Float32) && d == {}) s!"toString of a host scalar: {s}, {repr d}"
  let (s, d) ← OpenCL.withCounters (inside toString p8)
  check (s == toString (1.0 : Float32) && d == read4) s!"toString of a pending scalar: {s}, {repr d}"
  let (s, d) ← OpenCL.withCounters (inside (fun x => toString (repr x)) p4)
  check (s == toString (repr (-1.0 : Float32)) && d == read4) s!"repr of a pending scalar: {s}, {repr d}"
  -- Complex32
  let arrC := elemsC 5
  let ysC ← inside CLBuffer.ofBuffer (Buffer.ofArray arrC)
  let (pc, _) ← OpenCL.withCounters (inside (fun p : CLBuffer Complex32 × Nat => ofElemAtC p.1 p.2) (ysC, 2))
  let hc := CLComplex32.toDevice (arrC.getD 2 ⟨0, 0⟩)
  let beqC (p : CLComplex32 × CLComplex32) : Bool := p.1 == p.2
  let (r, d) ← OpenCL.withCounters (inside beqC (hc, hc))
  check (r && d == {}) s!"complex == on host scalars: {r}, {repr d}"
  let (r, d) ← OpenCL.withCounters (inside beqC (pc, hc))
  check (r && d == read8) s!"complex pending == host: {r}, {repr d}"
  let z := (arrC.getD 2 ⟨0, 0⟩)
  let (s, d) ← OpenCL.withCounters (inside toString hc)
  check (s == s!"({z.re}, {z.im})" && d == {}) s!"toString of a host complex scalar: {s}"
  let (s, d) ← OpenCL.withCounters (inside toString pc)
  check (s == s!"({z.re}, {z.im})" && d == read8) s!"toString of a pending complex scalar: {s}, {repr d}"
  let (s, d) ← OpenCL.withCounters (inside (fun x => toString (repr x)) pc)
  check (d == read8 && s == s!"⟨{repr z.re}, {repr z.im}⟩") s!"repr of a pending complex scalar: {s}"

/-- Literals are host scalars: no upload, nothing counted. -/
def literalTests : IO Unit := do
  let (v, d) ← OpenCL.withCounters (inside (fun m : Nat => (@OfNat.ofNat CLFloat32 m inferInstance).toHost) 7)
  check (d == {} && same v 7) s!"OfNat literal: {v}, {repr d}"
  let (v, d) ← OpenCL.withCounters
    (inside (fun m : Nat => (OfScientific.ofScientific m true 2 : CLFloat32).toHost) 250)
  check (d == {} && same v 2.5) s!"OfScientific literal: {v}, {repr d}"
  let (v, d) ← OpenCL.withCounters (inside (fun (_ : Unit) => ((0 : CLFloat32).toHost, (1 : CLFloat32).toHost)) ())
  check (d == {} && same v.1 0 && same v.2 1) s!"Zero/One: {repr d}"
  let (v, d) ← OpenCL.withCounters
    (inside (fun m : Nat => (@OfNat.ofNat CLComplex32 m inferInstance).toHost) 5)
  check (d == {} && sameC v ⟨5, 0⟩) s!"complex OfNat literal: ({v.re}, {v.im}), {repr d}"
  let (v, d) ← OpenCL.withCounters
    (inside (fun m : Nat => (OfScientific.ofScientific m true 2 : CLComplex32).toHost) 250)
  check (d == {} && sameC v ⟨2.5, 0⟩) s!"complex OfScientific literal: ({v.re}, {v.im}), {repr d}"
  let (v, d) ← OpenCL.withCounters
    (inside (fun (_ : Unit) => ((0 : CLComplex32).toHost, (1 : CLComplex32).toHost)) ())
  check (d == {} && sameC v.1 ⟨0, 0⟩ && sameC v.2 ⟨1, 0⟩) s!"complex Zero/One: {repr d}"

/-- `replicate` from a scalar (host and pending patterns), both types, `m ∈ {0, 1, 1000}`: the
contents equal `Buffer.replicate` by element bytes; exactly 1 allocation, 1 launch, 0 bytes up and 0
syncs, and nothing for `m = 0`. The pending pattern is not synced or uploaded. -/
def replicateTests : IO Unit := do
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray #[2.5, -1.75])
  let zs ← inside CLBuffer.ofBuffer (Buffer.ofArray #[(⟨1.5, -2.25⟩ : Complex32), ⟨7, 8⟩])
  let hostF : CLFloat32 := CLFloat32.toDevice (-0.3125)
  let pendF ← inside (fun p : CLBuffer Float32 × Nat => ofElemAt p.1 p.2 + 1) (xs, 1)
  let hostC : CLComplex32 := CLComplex32.toDevice ⟨3.5, -6.125⟩
  let pendC ← inside (fun p : CLBuffer Complex32 × Nat => ofElemAtC p.1 p.2) (zs, 1)
  for m in [0, 1, 1000] do
    let want := if m == 0 then ({} : OpenCL.Counters) else { kernelLaunches := 1, allocations := 1 }
    for (label, pat) in [("host", hostF), ("pending", pendF)] do
      let (b, d) ← OpenCL.withCounters (inside (fun p : Nat × CLFloat32 => CLFloat32.replicate p.1 p.2) (m, pat))
      check (d == want) s!"replicate {label} Float32 m={m}: counters {repr d}"
      let v ← inside CLFloat32.toHost pat
      let (r, _) ← OpenCL.withCounters (inside CLBuffer.toBuffer b)
      check (r.size == m && r.toArray.all fun y => y.toBits == v.toBits)
        s!"replicate {label} Float32 m={m}: contents"
    for (label, pat) in [("host", hostC), ("pending", pendC)] do
      let (b, d) ← OpenCL.withCounters (inside (fun p : Nat × CLComplex32 => CLComplex32.replicate p.1 p.2) (m, pat))
      check (d == want) s!"replicate {label} Complex32 m={m}: counters {repr d}"
      let v ← inside CLComplex32.toHost pat
      let (r, _) ← OpenCL.withCounters (inside CLBuffer.toBuffer b)
      check (r.size == m && r.toArray.all fun y => sameC y v) s!"replicate {label} Complex32 m={m}: contents"

def run : IO Unit := do
  hostRoundTrips
  ofElemTests
  hostDataTests
  literalTests
  replicateTests
  IO.println "OpenCLTests.Scalar: ok"

end OpenCLTests.Scalar
