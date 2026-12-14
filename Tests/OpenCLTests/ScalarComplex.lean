/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.Scalar
import OpenCLTests.ScalarOps

/-!
# `CLComplex32` arithmetic, the real–complex operations and the elementary functions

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

`npow` (n = 0, 1, 2, 7, 13) and `zpow` (−3 … 3) are compared with NumLean's `^` on `Complex32` 
(`Complex32.powNat`, `zpowRec` over it); the small powers at special values, bit for bit: `ScalarPow.lean`.

**Elementary functions** (`abs arg log exp sqrt sin cos tan sinh cosh tanh` in both states on
`fvals`, `pow` in all four combinations on `powBases × powExps`; the inputs reach every branch of
NumLean's definitions, and `branchChecks` pins the branch results of the host functions). Special
components are compared by class (NaN iff NaN, `±∞` with the same sign); finite ones within the
componentwise tolerance `accFn ulp rel`: `ulp` ulp of the host part, or `rel · max |re| |im|` of the
host result (a part much smaller than the other has only that absolute bound: a 1-ulp difference of
`atan2` or of the argument of `exp` moves a part near zero by many of its own ulp). `abs` 6 ulp,
`arg` 8 ulp (the OpenCL bounds of `sqrt` and `atan2` plus 2); `log`, `exp`, `sqrt`, `sin`, `cos`,
`sinh`, `cosh` 16 ulp, `rel = 1e-6`; `tan`, `tanh` 32 ulp, `rel = 1e-6` (two built-ins per factor and
a quotient); `pow` 16 ulp, `rel = 1e-5` (the argument of its `exp` is a sum that may cancel). The
report gives the bitwise mismatches and the largest error relative to the result's size in `ε`. These tolerances
apply to the functions that use elementary functions (all but `abs` and `sqrt`) with
`NUMLEAN_OPENCL_SCALAR_FN=device` (the test group `ScalarFnDevice`); by default they run on the host and give the
bits of NumLean's `Complex32` function in both states (a pending operand is read back first: one sync, no launch).
-/

open NumLean

namespace OpenCLTests.ScalarComplex

open OpenCLTests.CLBuffer (inside)
open OpenCLTests.Scalar (check read4 read8 ofElemAtC fnOnDevice hostFnCounters)
open OpenCLTests.ScalarOps (acceptable Stats ulpDist minNormal pendingOf)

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
    (stats : Stats) (d : OpenCL.Counters) (r : CLComplex32) (expected : Complex32) (hostFn : Option Nat := none) :
    IO Stats := do
  if let some reads := hostFn then
    -- an elementary function on the host: `reads` pending operands read back, the host function's bits
    let (v, dr) ← OpenCL.withCounters (inside CLComplex32.toHost r)
    check (d == hostFnCounters reads 8 && dr == {}) s!"{tag}: host function counters {repr d} {repr dr}"
    check (sameC expected v) s!"{tag}: host function result ({v.re}, {v.im}), expected ({expected.re}, {expected.im})"
    return stats
  opCounters tag pending d
  let (v, dr) ← OpenCL.withCounters (inside CLComplex32.toHost r)
  check (dr == (if pending then read8 else {})) s!"{tag}: toHost counters {repr dr}"
  if pending then
    check (tol expected v) s!"{tag}: result ({v.re}, {v.im}) outside the tolerance of ({expected.re}, {expected.im})"
    return (stats.add tag expected.re v.re).add tag expected.im v.im
  else
    check (sameC expected v) s!"{tag}: host result ({v.re}, {v.im}), expected ({expected.re}, {expected.im})"
    return stats

def realResult (tag : String) (pending : Bool) (tol : Float32 → Float32 → Bool) (stats : Stats)
    (d : OpenCL.Counters) (r : CLFloat32) (expected : Float32) (hostFn : Option Nat := none) : IO Stats := do
  if let some reads := hostFn then
    let (v, dr) ← OpenCL.withCounters (inside CLFloat32.toHost r)
    check (d == hostFnCounters reads 8 && dr == {}) s!"{tag}: host function counters {repr d} {repr dr}"
    check (v.toBits == expected.toBits) s!"{tag}: host function result {v.toBits}, expected {expected.toBits}"
    return stats
  opCounters tag pending d
  let (v, dr) ← OpenCL.withCounters (inside CLFloat32.toHost r)
  check (dr == (if pending then read4 else {})) s!"{tag}: toHost counters {repr dr}"
  if pending then
    check (tol expected v) s!"{tag}: result {v} ({v.toBits}), expected {expected} ({expected.toBits})"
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
def toRealTests (ops : Operands) (name : String) (tol : Float32 → Float32 → Bool)
    (dev : CLComplex32 → CLFloat32) (host : Complex32 → Float32) (fn : Bool := false) : IO Unit := do
  let onDev ← fnOnDevice
  let mut stats : Stats := {}
  for i in [0:ops.vals.size] do
    for pa in [false, true] do
      let a := if pa then ops.pends[i]! else ops.hosts[i]!
      let tag := s!"{name} {i} pending={pa}"
      let (r, d) ← OpenCL.withCounters (inside dev a)
      stats ← realResult tag (pa || fn) tol stats d r (host ops.vals[i]!)
        (hostFn := if fn && !onDev then some (if pa then 1 else 0) else none)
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

/-- `npow` (n = 0, 1, 2, 7, 13) and `zpow` (−3 … 3) against NumLean's `^` on `Complex32`. -/
def powTests (ps : Operands) : IO Unit := do
  let mut stats : Stats := {}
  for i in [0:ps.vals.size] do
    for pa in [false, true] do
      let a := if pa then ps.pends[i]! else ps.hosts[i]!
      for n in [0, 1, 2, 7, 13] do
        let tag := s!"npow {i} {n} pending={pa}"
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLComplex32 × Nat => CLComplex32.npow p.2 p.1) (a, n))
        stats ← complexResult tag pa (accC 1) stats d r (ps.vals[i]! ^ n)
      for n in [(-3 : Int), -2, -1, 0, 1, 2, 3] do
        let tag := s!"zpow {i} {n} pending={pa}"
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLComplex32 × Int => CLComplex32.zpow p.2 p.1) (a, n))
        stats ← complexResult tag pa (if n < 0 then accNorm else accC 1) stats d r (ps.vals[i]! ^ n)
  stats.report "complex npow/zpow"

/-! ## The elementary functions -/

/-- Arguments of the unary functions, reaching every branch of NumLean's definitions: `abs`
(`⟨3, 4⟩`, an infinite part with a NaN, a NaN part, zero, huge, tiny and subnormal parts, a sum of
squares that would overflow or underflow unscaled), `sqrt` (negative reals with `±0` imaginary
parts, `⟨x, ±∞⟩`, `⟨±0, ±0⟩`, both signs of the real part, `-0` real part with a nonzero imaginary
part), `tan`/`tanh` (the critical part below, at and above 10, both signs, NaN), `log`/`arg` (both
sides of the branch cut with `±0` imaginary parts). -/
def fvals : Array Complex32 :=
  #[⟨3, 4⟩, ⟨-3, 4⟩, ⟨inf, nan⟩, ⟨nan, -inf⟩, ⟨nan, 1⟩, ⟨1, nan⟩, ⟨0, 0⟩, ⟨negZero, 0⟩,
    ⟨0, negZero⟩, ⟨negZero, negZero⟩, ⟨1e30, 1e30⟩, ⟨3e38, 3e38⟩, ⟨1e-30, -1e-30⟩,
    ⟨Float32.ofBits 3, Float32.ofBits 4⟩, ⟨1e20, 1⟩, ⟨-4, 0⟩, ⟨-4, negZero⟩, ⟨2, inf⟩,
    ⟨-2, -inf⟩, ⟨-1, 1⟩, ⟨1, -1⟩, ⟨negZero, 1⟩, ⟨0, -2⟩, ⟨1, 5⟩, ⟨0.5, 10⟩, ⟨0.5, 10.5⟩,
    ⟨1, -20⟩, ⟨10, 0.5⟩, ⟨10.5, 0.5⟩, ⟨-20, 1⟩, ⟨1000, 0⟩, ⟨0, 1000⟩, ⟨-1, 0⟩, ⟨-1, negZero⟩,
    ⟨-2, 0.5⟩, ⟨-2, -0.5⟩, ⟨1, 0⟩, ⟨0.5, negZero⟩, ⟨1, 2⟩, ⟨0.1, -0.7⟩, ⟨-3.5, 0.25⟩,
    ⟨100, 1e-3⟩, ⟨0, 1⟩, ⟨2.5, -1.5⟩, ⟨-0.75, -2⟩]

/-- Bases and exponents of `pow`: `z = ±0` with `w = 0` (`⟨1, 0⟩`) and with `w ≠ 0` (`⟨0, 0⟩`, also
for `re w < 0`), both sides of the branch cut, NaN. -/
def powBases : Array Complex32 :=
  #[⟨0, 0⟩, ⟨negZero, negZero⟩, ⟨1, 2⟩, ⟨-1, 0⟩, ⟨-1, negZero⟩, ⟨0.5, -0.5⟩, ⟨2, 0⟩, ⟨0, 1⟩,
    ⟨-1.5, 0.25⟩, ⟨nan, 0⟩]

def powExps : Array Complex32 :=
  #[⟨0, 0⟩, ⟨negZero, 0⟩, ⟨2, 0⟩, ⟨0.5, 0⟩, ⟨-1, 0⟩, ⟨1, 1⟩, ⟨0, 1⟩, ⟨-0.5, 2⟩, ⟨nan, 0⟩]

/-- One component of a function result: NaN iff NaN, `±∞` with the host's sign (special values by
class); otherwise within `ulp` ulp (`acceptable`, so a zero against a zero of either sign) or within
the absolute bound `floor`. -/
def accPart (ulp : Nat) (floor : Float32) (h d : Float32) : Bool :=
  if h.isNaN || d.isNaN then h.isNaN && d.isNaN
  else if h.isInf || d.isInf then h.toBits == d.toBits
  else acceptable ulp h d || (h - d).abs ≤ floor

/-- The tolerance of the elementary functions, componentwise: each part within `ulp` ulp of the
host part or within `rel · max |re| |im|` of it (the size of the host result: an error of the
argument of `exp`, `cos` or `sin` moves both parts by a multiple of the result's size, so a part
much smaller than the other one has only an absolute bound). -/
def accFn (ulp : Nat) (rel : Float32) (h d : Complex32) : Bool :=
  let m := if h.re.isFinite && h.im.isFinite then max h.re.abs h.im.abs else 0
  accPart ulp (rel * m + minNormal) h.re d.re && accPart ulp (rel * m + minNormal) h.im d.im

/-- The largest error of a pending result relative to the size of the host result (finite
components only), in units of `ε = 2⁻²³`, for the report. -/
def relErr (h d : Complex32) : Float32 :=
  if h.re.isFinite && h.im.isFinite && d.re.isFinite && d.im.isFinite then
    let m := max h.re.abs h.im.abs
    if m == 0 then 0 else max (h.re - d.re).abs (h.im - d.im).abs / m / 1.1920929e-7
  else 0

/-- `NumLean`'s branch results, checked on the host functions the kernels port (hard checks). -/
def branchChecks : IO Unit := do
  let absCases : List (Complex32 × Float32) :=
    [(⟨3, 4⟩, 5), (⟨inf, nan⟩, inf), (⟨0, 0⟩, 0), (⟨1e30, 1e30⟩, 1.4142135e30)]
  for (z, e) in absCases do
    check ((Complex32.abs z).toBits == e.toBits) s!"Complex32.abs ({z.re}, {z.im}) = {Complex32.abs z}, expected {e}"
  check (Complex32.abs ⟨nan, 1⟩).isNaN "Complex32.abs (NaN, 1) is not NaN"
  let cCases : List (String × Complex32 × Complex32) :=
    [("sqrt (-4, 0)", Complex32.sqrt ⟨-4, 0⟩, ⟨0, 2⟩), ("sqrt (-4, -0)", Complex32.sqrt ⟨-4, negZero⟩, ⟨0, -2⟩),
     ("sqrt (2, ∞)", Complex32.sqrt ⟨2, inf⟩, ⟨inf, inf⟩), ("sqrt (-2, -∞)", Complex32.sqrt ⟨-2, -inf⟩, ⟨inf, -inf⟩),
     ("sqrt (-0, -0)", Complex32.sqrt ⟨negZero, negZero⟩, ⟨0, negZero⟩),
     ("tanh (1000, 0)", Complex32.tanh ⟨1000, 0⟩, ⟨1, 0⟩), ("tan (0, 1000)", Complex32.tan ⟨0, 1000⟩, ⟨0, 1⟩),
     ("pow 0 0", Complex32.pow ⟨0, 0⟩ ⟨0, 0⟩, ⟨1, 0⟩), ("pow 0 (-1)", Complex32.pow ⟨negZero, 0⟩ ⟨-1, 0⟩, ⟨0, 0⟩)]
  for (what, v, e) in cCases do
    check (sameC v e) s!"Complex32.{what} = ({v.re}, {v.im}), expected ({e.re}, {e.im})"
  check ((Complex32.arg ⟨-1, 0⟩).toBits == (Complex32.arg ⟨-1, negZero⟩).toBits ^^^ 0x80000000)
    "Complex32.arg: the two sides of the branch cut are not ±π"

/-- A unary function in both states over `fvals`; `fn`: a function that uses elementary functions, on the host
with the bits of `host` unless `NUMLEAN_OPENCL_SCALAR_FN=device`, then on the device for a host operand too. -/
def fnTests (ops : Operands) (name : String) (tol : Complex32 → Complex32 → Bool)
    (dev : CLComplex32 → CLComplex32) (host : Complex32 → Complex32) (fn : Bool := true) : IO Unit := do
  let onDev ← fnOnDevice
  let mut stats : Stats := {}
  let mut rel : Float32 := 0
  for i in [0:ops.vals.size] do
    for pa in [false, true] do
      let a := if pa then ops.pends[i]! else ops.hosts[i]!
      let tag := s!"{name} {i} ({ops.vals[i]!.re}, {ops.vals[i]!.im}) pending={pa}"
      let (r, d) ← OpenCL.withCounters (inside dev a)
      let expected := host ops.vals[i]!
      let hostFn := if fn && !onDev then some (if pa then 1 else 0) else none
      stats ← complexResult tag (pa || fn) tol stats d r expected (hostFn := hostFn)
      if (pa || fn) && hostFn.isNone then rel := max rel (relErr expected r.toHost)
  stats.report s!"complex {name} (max error relative to the result's size {rel} ε)"

/-- A complex-to-real function (`abs`, `arg`) in both states over `fvals`. -/
def fnRealTests (ops : Operands) (name : String) (ulp : Nat) (dev : CLComplex32 → CLFloat32)
    (host : Complex32 → Float32) (fn : Bool := false) : IO Unit :=
  toRealTests ops name (accPart ulp minNormal) dev host fn

/-- `pow` in all four host/pending combinations over `powBases × powExps`. -/
def powFnTests (zs ws : Operands) (tol : Complex32 → Complex32 → Bool) : IO Unit := do
  let onDev ← fnOnDevice
  let mut stats : Stats := {}
  let mut rel : Float32 := 0
  for i in [0:zs.vals.size] do
    for j in [0:ws.vals.size] do
      for (pa, pb) in [(false, false), (false, true), (true, false), (true, true)] do
        let a := if pa then zs.pends[i]! else zs.hosts[i]!
        let b := if pb then ws.pends[j]! else ws.hosts[j]!
        let tag := s!"pow {i} {j} pending=({pa},{pb})"
        let (r, d) ← OpenCL.withCounters
          (inside (fun p : CLComplex32 × CLComplex32 => CLComplex32.pow p.1 p.2) (a, b))
        let expected := Complex32.pow zs.vals[i]! ws.vals[j]!
        -- on the host (pending operands read back), or with `NUMLEAN_OPENCL_SCALAR_FN=device` on the device
        let hostFn := if onDev then none else some ((if pa then 1 else 0) + (if pb then 1 else 0))
        stats ← complexResult tag true tol stats d r expected (hostFn := hostFn)
        if hostFn.isNone then rel := max rel (relErr expected r.toHost)
  stats.report s!"complex pow (max error relative to the result's size {rel} ε)"

def fnRun : IO Unit := do
  branchChecks
  let fs ← mkOperands fvals
  fnRealTests fs "abs" 6 CLComplex32.abs Complex32.abs
  fnRealTests fs "arg" 8 CLComplex32.arg Complex32.arg (fn := true)
  fnTests fs "log" (accFn 16 1e-6) CLComplex32.log Complex32.log
  fnTests fs "exp" (accFn 16 1e-6) CLComplex32.exp Complex32.exp
  fnTests fs "sqrt" (accFn 16 1e-6) CLComplex32.sqrt Complex32.sqrt (fn := false)
  fnTests fs "sin" (accFn 16 1e-6) CLComplex32.sin Complex32.sin
  fnTests fs "cos" (accFn 16 1e-6) CLComplex32.cos Complex32.cos
  fnTests fs "tan" (accFn 32 1e-6) CLComplex32.tan Complex32.tan
  fnTests fs "sinh" (accFn 16 1e-6) CLComplex32.sinh Complex32.sinh
  fnTests fs "cosh" (accFn 16 1e-6) CLComplex32.cosh Complex32.cosh
  fnTests fs "tanh" (accFn 32 1e-6) CLComplex32.tanh Complex32.tanh
  powFnTests (← mkOperands powBases) (← mkOperands powExps) (accFn 16 1e-5)

def run : IO Unit := do
  let ops ← mkOperands cvals
  binopTests ops "add" (accC 0) (· + ·) (· + ·)
  binopTests ops "sub" (accC 0) (· - ·) (· - ·)
  binopTests ops "mul" (accC 1) (· * ·) (· * ·)
  binopTests ops "div" accNorm (· / ·) (· / ·)
  unopTests ops "neg" (accC 0) (- ·) (- ·)
  unopTests ops "inv" (accC 5) (·⁻¹) (·⁻¹)
  unopTests ops "star" (accC 0) (Star.star ·) (Star.star ·)
  toRealTests ops "re" (acceptable 0) CLComplex32.re (·.re)
  toRealTests ops "im" (acceptable 0) CLComplex32.im (·.im)
  let rs ← mkROperands rvals
  makeTests rs
  rsmulTests rs ops
  algebraMapTests rs
  powTests (← mkOperands pvals)
  fnRun
  IO.println "OpenCLTests.ScalarComplex: ok"

end OpenCLTests.ScalarComplex
