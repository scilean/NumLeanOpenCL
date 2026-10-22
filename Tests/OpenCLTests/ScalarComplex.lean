import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.Scalar
import OpenCLTests.ScalarOps

/-!
# `CLComplex32` arithmetic and the real–complex operations

Every operation in every host/pending combination of its operands, on normal and special parts:

* **host-host** results equal the Lean host operation bit for bit (hard check), all counters zero;
* **pending** combinations cost 1 launch and at most 1 allocation (none when an exclusive operand of
  the result's type is reused), 0 syncs, 0 bytes up. Results must be within the componentwise
  tolerance below, which fails the test; bitwise mismatches are printed (count, max ulp, first few)
  and never fail.

Tolerances (ulp per component, via `OpenCLTests.ScalarOps.acceptable`: NaN iff NaN, a zero against a
zero of the other sign accepted, exact ops bit for bit): `add`, `sub`, `neg`, `star`, `re`, `im`,
`make`, `algebraMap`, `rsmul`: 0 (one exact float operation per component); `mul`: 1 (the same four
products and two sums as the host); `inv`: 5 (one division per component, as the real `inv`);
`div` and `zpow` with a negative exponent: normwise, each component within `1e-5` of the larger
host component (the errors of the inverse's divisions are amplified by the product); `npow` and
`zpow` with a nonnegative exponent: 1.

`npow` (n = 0, 1, 2, 7) and `zpow` (−3 … 3) are compared with NumLean's `npowRec`/`zpowRec`.
-/

open NumLean

namespace OpenCLTests.ScalarComplex

open OpenCLTests.CLBuffer (inside)
open OpenCLTests.Scalar (check read4 read8 ofElemAtC)
open OpenCLTests.ScalarOps (acceptable Stats ulpDist minNormal pendingOf)

/-- NumLean has no `Inhabited Complex32` (`NUMLEAN_GAPS.md`); the tests index arrays with `[i]!`. -/
instance : Inhabited Complex32 := ⟨⟨0, 0⟩⟩

def nan : Float32 := Float32.ofBits 0x7fc00000
def inf : Float32 := Float32.ofBits 0x7f800000
def negZero : Float32 := Float32.ofBits 0x80000000

def cvals : Array Complex32 :=
  #[⟨1, 2⟩, ⟨-3.5, 0.25⟩, ⟨0, 0⟩, ⟨negZero, 0⟩, ⟨1e30, 1e30⟩, ⟨inf, 1⟩, ⟨nan, 0⟩, ⟨1, -inf⟩,
    ⟨Float32.ofBits 1, 1⟩, ⟨0.1, -0.7⟩, ⟨100, 1e-3⟩, ⟨-1, 0⟩, ⟨0, 1⟩, ⟨3, 4⟩]

def rvals : Array Float32 :=
  #[0, negZero, 1, -2.5, 0.1, 1e30, inf, -inf, nan, Float32.ofBits 1]

/-- Moderate arguments of the powers. -/
def pvals : Array Complex32 :=
  #[⟨1, 2⟩, ⟨-0.5, 0.25⟩, ⟨0, 0⟩, ⟨1.1, -0.3⟩, ⟨0, 1⟩, ⟨2, 0⟩, ⟨nan, 1⟩]

def accC (tol : Nat) (h d : Complex32) : Bool :=
  acceptable tol h.re d.re && acceptable tol h.im d.im

/-- Normwise: finite components within `1e-5` of the larger host component (or of the smallest
normal); the rest by class. -/
def accNorm (h d : Complex32) : Bool :=
  if h.re.isFinite && h.im.isFinite && d.re.isFinite && d.im.isFinite then
    let m := max h.re.abs h.im.abs
    (h.re - d.re).abs ≤ 1e-5 * m + minNormal && (h.im - d.im).abs ≤ 1e-5 * m + minNormal
  else accC 3 h d

def sameC (a b : Complex32) : Bool := a.re.toBits == b.re.toBits && a.im.toBits == b.im.toBits

structure Operands where
  vals : Array Complex32
  hosts : Array CLComplex32
  pends : Array CLComplex32

def mkOperands (vals : Array Complex32) : IO Operands := do
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray vals)
  let mut pends := #[]
  for i in [0:vals.size] do
    pends := pends.push (← inside (fun p : CLBuffer Complex32 × Nat => ofElemAtC p.1 p.2) (xs, i))
  return { vals, hosts := vals.map CLComplex32.toDevice, pends }

structure ROperands where
  vals : Array Float32
  hosts : Array CLFloat32
  pends : Array CLFloat32

def mkROperands (vals : Array Float32) : IO ROperands := do
  let mut pends := #[]
  for x in vals do pends := pends.push (← pendingOf x)
  return { vals, hosts := vals.map CLFloat32.toDevice, pends }

/-- The counters of an operation: all zero when no operand is pending, else one launch, at most
one allocation, nothing else. -/
def opCounters (tag : String) (pending : Bool) (d : OpenCL.Counters) : IO Unit :=
  if pending then
    check (d.kernelLaunches == 1 && d.allocations ≤ 1 && d.hostSyncs == 0 && d.bytesUp == 0 &&
      d.bytesDown == 0 && d.scalarTransfers == 0) s!"{tag}: counters {repr d}"
  else check (d == {}) s!"{tag}: host counters {repr d}"

/-- A complex result: its counters, then its value against the host value. -/
def complexResult (tag : String) (pending : Bool) (tol : Complex32 → Complex32 → Bool)
    (stats : Stats) (d : OpenCL.Counters) (r : CLComplex32) (expected : Complex32) : IO Stats := do
  opCounters tag pending d
  let (v, dr) ← OpenCL.withCounters (inside CLComplex32.toHost r)
  check (dr == (if pending then read8 else {})) s!"{tag}: toHost counters {repr dr}"
  if pending then
    check (tol expected v) s!"{tag}: result ({v.re}, {v.im}) outside the tolerance of ({expected.re}, {expected.im})"
    return (stats.add tag expected.re v.re).add tag expected.im v.im
  else
    check (sameC expected v) s!"{tag}: host result ({v.re}, {v.im}), expected ({expected.re}, {expected.im})"
    return stats

def realResult (tag : String) (pending : Bool) (stats : Stats) (d : OpenCL.Counters)
    (r : CLFloat32) (expected : Float32) : IO Stats := do
  opCounters tag pending d
  let (v, dr) ← OpenCL.withCounters (inside CLFloat32.toHost r)
  check (dr == (if pending then read4 else {})) s!"{tag}: toHost counters {repr dr}"
  if pending then
    check (acceptable 0 expected v) s!"{tag}: result {v.toBits}, expected {expected.toBits}"
    return stats.add tag expected v
  else
    check (v.toBits == expected.toBits) s!"{tag}: host result {v.toBits}, expected {expected.toBits}"
    return stats

def binopTests (ops : Operands) (name : String) (tol : Complex32 → Complex32 → Bool)
    (dev : CLComplex32 → CLComplex32 → CLComplex32) (host : Complex32 → Complex32 → Complex32) :
    IO Unit := do
  let mut stats : Stats := {}
  for i in [0:ops.vals.size] do
    for j in [0:ops.vals.size] do
      for (pa, pb) in [(false, false), (false, true), (true, false), (true, true)] do
        let a := if pa then ops.pends[i]! else ops.hosts[i]!
        let b := if pb then ops.pends[j]! else ops.hosts[j]!
        let tag := s!"{name} {i} {j} pending=({pa},{pb})"
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLComplex32 × CLComplex32 => dev p.1 p.2) (a, b))
        stats ← complexResult tag (pa || pb) tol stats d r (host ops.vals[i]! ops.vals[j]!)
  stats.report s!"complex {name}"

def unopTests (ops : Operands) (name : String) (tol : Complex32 → Complex32 → Bool)
    (dev : CLComplex32 → CLComplex32) (host : Complex32 → Complex32) : IO Unit := do
  let mut stats : Stats := {}
  for i in [0:ops.vals.size] do
    for pa in [false, true] do
      let a := if pa then ops.pends[i]! else ops.hosts[i]!
      let tag := s!"{name} {i} pending={pa}"
      let (r, d) ← OpenCL.withCounters (inside dev a)
      stats ← complexResult tag pa tol stats d r (host ops.vals[i]!)
  stats.report s!"complex {name}"

/-- `re`, `im`: complex to real. -/
def toRealTests (ops : Operands) (name : String) (dev : CLComplex32 → CLFloat32)
    (host : Complex32 → Float32) : IO Unit := do
  let mut stats : Stats := {}
  for i in [0:ops.vals.size] do
    for pa in [false, true] do
      let a := if pa then ops.pends[i]! else ops.hosts[i]!
      let tag := s!"{name} {i} pending={pa}"
      let (r, d) ← OpenCL.withCounters (inside dev a)
      stats ← realResult tag pa stats d r (host ops.vals[i]!)
  stats.report s!"complex {name}"

/-- `make`: real × real to complex. -/
def makeTests (rs : ROperands) : IO Unit := do
  let mut stats : Stats := {}
  for i in [0:rs.vals.size] do
    for j in [0:rs.vals.size] do
      for (pa, pb) in [(false, false), (false, true), (true, false), (true, true)] do
        let a := if pa then rs.pends[i]! else rs.hosts[i]!
        let b := if pb then rs.pends[j]! else rs.hosts[j]!
        let tag := s!"make {i} {j} pending=({pa},{pb})"
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLFloat32 × CLFloat32 => CLComplex32.make p.1 p.2) (a, b))
        stats ← complexResult tag (pa || pb) (accC 0) stats d r ⟨rs.vals[i]!, rs.vals[j]!⟩
  stats.report "complex make"

/-- `rsmul`: real × complex to complex. -/
def rsmulTests (rs : ROperands) (ops : Operands) : IO Unit := do
  let mut stats : Stats := {}
  for i in [0:rs.vals.size] do
    for j in [0:ops.vals.size] do
      for (pa, pb) in [(false, false), (false, true), (true, false), (true, true)] do
        let a := if pa then rs.pends[i]! else rs.hosts[i]!
        let b := if pb then ops.pends[j]! else ops.hosts[j]!
        let tag := s!"rsmul {i} {j} pending=({pa},{pb})"
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLFloat32 × CLComplex32 => CLComplex32.rsmul p.1 p.2) (a, b))
        stats ← complexResult tag (pa || pb) (accC 0) stats d r (rs.vals[i]! • ops.vals[j]!)
  stats.report "complex rsmul"

/-- `algebraMap`: real to complex. -/
def algebraMapTests (rs : ROperands) : IO Unit := do
  let mut stats : Stats := {}
  for i in [0:rs.vals.size] do
    for pa in [false, true] do
      let a := if pa then rs.pends[i]! else rs.hosts[i]!
      let tag := s!"algebraMap {i} pending={pa}"
      let (r, d) ← OpenCL.withCounters (inside CLComplex32.algebraMap a)
      stats ← complexResult tag pa (accC 0) stats d r ⟨rs.vals[i]!, 0⟩
  stats.report "complex algebraMap"

/-- `npow` (n = 0, 1, 2, 7) and `zpow` (−3 … 3) against `npowRec`/`zpowRec`. -/
def powTests (ps : Operands) : IO Unit := do
  let mut stats : Stats := {}
  for i in [0:ps.vals.size] do
    for pa in [false, true] do
      let a := if pa then ps.pends[i]! else ps.hosts[i]!
      for n in [0, 1, 2, 7] do
        let tag := s!"npow {i} {n} pending={pa}"
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLComplex32 × Nat => CLComplex32.npow p.2 p.1) (a, n))
        stats ← complexResult tag pa (accC 1) stats d r (npowRec ps.vals[i]! n)
      for n in [(-3 : Int), -2, -1, 0, 1, 2, 3] do
        let tag := s!"zpow {i} {n} pending={pa}"
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLComplex32 × Int => CLComplex32.zpow p.2 p.1) (a, n))
        stats ← complexResult tag pa (if n < 0 then accNorm else accC 1) stats d r (zpowRec ps.vals[i]! n)
  stats.report "complex npow/zpow"

def run : IO Unit := do
  let ops ← mkOperands cvals
  binopTests ops "add" (accC 0) (· + ·) (· + ·)
  binopTests ops "sub" (accC 0) (· - ·) (· - ·)
  binopTests ops "mul" (accC 1) (· * ·) (· * ·)
  binopTests ops "div" accNorm (· / ·) (· / ·)
  unopTests ops "neg" (accC 0) (- ·) (- ·)
  unopTests ops "inv" (accC 5) (·⁻¹) (·⁻¹)
  unopTests ops "star" (accC 0) (Star.star ·) (Star.star ·)
  toRealTests ops "re" CLComplex32.re (·.re)
  toRealTests ops "im" CLComplex32.im (·.im)
  let rs ← mkROperands rvals
  makeTests rs
  rsmulTests rs ops
  algebraMapTests rs
  powTests (← mkOperands pvals)
  IO.println "OpenCLTests.ScalarComplex: ok"

end OpenCLTests.ScalarComplex
