import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.Scalar
import OpenCLTests.ScalarOps

/-!
# NumLean's scalar classes on `CLFloat32`

Instance checks (`CL Float32` is `CLFloat32`, so the instances are found through it) and run-time
tests of the instances of `Float32Algebra.lean`: casts and literals cost nothing; `nsmul`, `zsmul`,
`npow`, `zpow`, `nnqsmul`, `qsmul`, the mixed `•` and `Axpy` match the host operations, with no
launch on host scalars and one launch per operation with a pending operand (no upload, no sync);
`isNaN`, `isFinite`, `isInf`, `floorInt` and `cellIndex` sync once for a pending scalar and never
for a host one; `RCOps.re`/`make`/`im` launch nothing.
-/

open NumLean NumLean.Interfaces.Algebra

section Instances

example : RingOps (CL Float32) := inferInstance
example : FieldOps (CL Float32) := inferInstance
example : Star (CL Float32) := inferInstance
example : RNorm (CL Float32) (CL Float32) := inferInstance
example : NormedFieldOps (CL Float32) (CL Float32) := inferInstance
example : NormedAlgebraOps (CL Float32) (CL Float32) := inferInstance
example : RCOps (CL Float32) (CL Float32) := inferInstance
example : ROps (CL Float32) := inferInstance
example : Axpy (CL Float32) (CL Float32) := inferInstance
example : HSMul Float32 (CL Float32) (CL Float32) := inferInstance
example : OfScientific (CL Float32) := inferInstance
example : NatCast (CL Float32) := inferInstance

/-- `<` from `ROps` is the `<` of the Basic module, through `toHost`. -/
example (a b : CL Float32) : (@LT.lt (CL Float32) ROps.instLT a b) ↔ (a < b) := Iff.rfl
example (a b : CL Float32) : (@LE.le (CL Float32) ROps.instLE a b) ↔ (a ≤ b) := Iff.rfl

-- the literal laws of `RCOps`/`ROps`, found through `CL Float32`
example (x y : CL Float32) : RCOps.make x y = x := ROps.make_eq x y
example (x : CL Float32) : RCOps.im x = 0 := ROps.im_eq_zero x
example (x : CL Float32) : RCOps.cabs x = ROps.abs x := ROps.cabs_eq_abs x
example (x : CL Float32) : RCOps.cexp x = ROps.exp x := ROps.cexp_eq_exp x
example (x : CL Float32) : RCOps.re (RCOps.make (R := CL Float32) (K := CL Float32) x 0) = x :=
  RCOps.re_make _ _

end Instances

namespace OpenCLTests.ScalarAlgebra

open OpenCLTests.CLBuffer (inside)
open OpenCLTests.Scalar (check same read4 ofElemAt)
open OpenCLTests.ScalarOps (pendingOf acceptable)

/-- A host or a pending scalar holding `x`. -/
def operandOf (pending : Bool) (x : Float32) : IO CLFloat32 :=
  if pending then pendingOf x else pure (CLFloat32.toDevice x)

/-- One device operation `f` on one operand against the host operation: nothing on a host operand
(bit for bit), one launch and at most one allocation (none when the operand is consumed in place), no upload
and no sync on a pending one (within
`tol` ulp). -/
def unCase (label : String) (tol : Nat) (f : CLFloat32 → CLFloat32) (host : Float32 → Float32)
    (x : Float32) : IO Unit := do
  for pending in [false, true] do
    let a ← operandOf pending x
    let (r, d) ← OpenCL.withCounters (inside f a)
    let (v, dr) ← OpenCL.withCounters (inside CLFloat32.toHost r)
    let tag := s!"{label} {x.toBits} pending={pending}"
    if pending then
      -- the operand may be consumed in place (rule 4), so 0 or 1 allocations
      check (d.kernelLaunches == 1 && d.allocations ≤ 1 && d.hostSyncs == 0 && d.bytesUp == 0 &&
        d.bytesDown == 0 && d.scalarTransfers == 0) s!"{tag}: counters {repr d}"
      check (dr == read4) s!"{tag}: toHost counters {repr dr}"
      check (acceptable tol (host x) v) s!"{tag}: {v}, host {host x}"
    else
      check (d == {} && dr == {}) s!"{tag}: counters {repr d} {repr dr}"
      check (v.toBits == (host x).toBits) s!"{tag}: {v}, host {host x}"

def values : Array Float32 := #[0, 1, -1, 2.5, -3.75, 0.1, 100, 1e30, Float32.ofBits 1]

/-- Casts and literals are host scalars: no counter, the host value. -/
def castTests : IO Unit := do
  for n in [0, 1, 7, 123456789] do
    let (v, d) ← OpenCL.withCounters (inside (fun n : Nat => (Nat.cast n : CLFloat32).toHost) n)
    check (d == {} && v.toBits == (Nat.cast n : Float32).toBits) s!"Nat.cast {n}: {v}, {repr d}"
  for n in [0, 5, -5, -123456789] do
    let (v, d) ← OpenCL.withCounters (inside (fun n : Int => (Int.cast n : CLFloat32).toHost) n)
    check (d == {} && v.toBits == (Int.cast n : Float32).toBits) s!"Int.cast {n}: {v}, {repr d}"
  for q in [(0 : ℚ), 1 / 3, -22 / 7, 1234567 / 8] do
    let (v, d) ← OpenCL.withCounters (inside (fun q : ℚ => (Rat.cast q : CLFloat32).toHost) q)
    check (d == {} && v.toBits == (Rat.cast q : Float32).toBits) s!"Rat.cast {q}: {v}, {repr d}"
  for q in [(0 : ℚ≥0), 1 / 3, 22 / 7] do
    let (v, d) ← OpenCL.withCounters (inside (fun q : ℚ≥0 => (NNRat.cast q : CLFloat32).toHost) q)
    check (d == {} && v.toBits == (NNRat.cast q : Float32).toBits) s!"NNRat.cast {(q : ℚ)}: {v}, {repr d}"
  let (v, d) ← OpenCL.withCounters (inside (fun (m : Nat) =>
    ((FieldOps.toOfScientific : OfScientific CLFloat32).ofScientific m true 3).toHost) 12345)
  check (d == {} && v.toBits == (12.345 : Float32).toBits) s!"FieldOps.ofScientific: {v}, {repr d}"
  let (v, d) ← OpenCL.withCounters (inside (fun (_ : Unit) =>
    ((ROps.pi : CLFloat32).toHost, (RCOps.machinePrec (K := CLFloat32)).toHost,
      (ROps.minSubnormal : CLFloat32).toHost)) ())
  check (d == {} && v.1.toBits == (3.1415927 : Float32).toBits && v.2.1.toBits == (1.1920929e-7 : Float32).toBits &&
    v.2.2.toBits == 1) s!"pi, machinePrec, minSubnormal: {v.1} {v.2.1} {v.2.2}, {repr d}"

/-- The scalar multiples, powers and the mixed `•` with a host factor. -/
def factorTests : IO Unit := do
  for x in values do
    for n in [0, 1, 3, 10] do
      unCase s!"nsmul {n}" 0 (fun a => n • a) (fun a => n • a) x
      unCase s!"npow {n}" 18 (fun a => a ^ n) (fun a => a ^ n) x
    for n in [(0 : Int), 2, -3] do
      unCase s!"zsmul {n}" 0 (fun a => n • a) (fun a => n • a) x
      unCase s!"zpow {n}" 18 (fun a => a ^ n) (fun a => a ^ n) x
    for q in [(0 : ℚ≥0), 1 / 3, 22 / 7] do
      unCase s!"nnqsmul {(q : ℚ)}" 0 (fun a => q • a) (fun a => q • a) x
    for q in [(0 : ℚ), -1 / 3, 22 / 7] do
      unCase s!"qsmul {q}" 0 (fun a => q • a) (fun a => q • a) x
    for a in [(0 : Float32), 2.5, -0.1, Float32.ofBits 0x7fc00000] do
      unCase s!"hsmul {a.toBits}" 0 (fun y => a • y) (fun y => a * y) x

/-- `Axpy`: `a * x + y`, two operations: one launch for each with a pending operand. -/
def axpyTests : IO Unit := do
  let (a0, x0, y0) : Float32 × Float32 × Float32 := (2.5, -3.75, 0.1)
  for pa in [false, true] do
    for px in [false, true] do
      for py in [false, true] do
        let a ← operandOf pa a0
        let x ← operandOf px x0
        let y ← operandOf py y0
        let (r, d) ← OpenCL.withCounters
          (inside (fun p : CLFloat32 × CLFloat32 × CLFloat32 => Axpy.axpy p.1 p.2.1 p.2.2) (a, x, y))
        let (v, dr) ← OpenCL.withCounters (inside CLFloat32.toHost r)
        let mulPending := pa || px
        let launches := (if mulPending then 1 else 0) + (if mulPending || py then 1 else 0)
        let tag := s!"axpy pending=({pa},{px},{py})"
        check (d.kernelLaunches == launches && d.allocations ≤ launches && d.hostSyncs == 0 && d.bytesUp == 0
          && d.bytesDown == 0) s!"{tag}: counters {repr d}, expected {launches} launches"
        check (dr == (if launches == 0 then {} else read4)) s!"{tag}: toHost counters {repr dr}"
        check (v.toBits == (a0 * x0 + y0).toBits) s!"{tag}: {v}, host {a0 * x0 + y0}"

/-- Host data of a scalar: one sync for a pending scalar, none for a host one. -/
def hostDataTests : IO Unit := do
  let nan := Float32.ofBits 0x7fc00000
  let inf := Float32.ofBits 0x7f800000
  for x in [nan, inf, -inf, 2.5, -3.5, 0, 123456.7, 1e30, -1e30] do
    for pending in [false, true] do
      let a ← operandOf pending x
      let expected : OpenCL.Counters := if pending then read4 else {}
      let tag := s!"{x.toBits} pending={pending}"
      let (b, d) ← OpenCL.withCounters (inside (fun a : CLFloat32 => ROps.isNaN a) a)
      check (b == x.isNaN && d == expected) s!"isNaN {tag}: {b}, {repr d}"
      let (b, d) ← OpenCL.withCounters (inside (fun a : CLFloat32 => ROps.isFinite a) a)
      check (b == x.isFinite && d == expected) s!"isFinite {tag}: {b}, {repr d}"
      let (b, d) ← OpenCL.withCounters (inside (fun a : CLFloat32 => ROps.isInf a) a)
      check (b == x.isInf && d == expected) s!"isInf {tag}: {b}, {repr d}"
      let (i, d) ← OpenCL.withCounters (inside (fun a : CLFloat32 => ROps.floorInt a) a)
      check (i == NumLean.Float32.floorInt x && d == expected) s!"floorInt {tag}: {i}, {repr d}"
      let (c, d) ← OpenCL.withCounters (inside (fun a : CLFloat32 => (ROps.cellIndex a 10 : Fin 11).val) a)
      check (c == (NumLean.Float32.cellIndex x 10).val && d == expected) s!"cellIndex {tag}: {c}, {repr d}"

/-- `re`, `im` and `make` of a pending scalar launch nothing; the real functions through the
classes are the device ops. -/
def classTests : IO Unit := do
  let p ← pendingOf 2.5
  let q ← pendingOf (-1.5)
  let (r, d) ← OpenCL.withCounters (inside (fun a : CLFloat32 => RCOps.re a) p)
  check (d == {}) s!"RCOps.re of a pending scalar: {repr d}"
  let (r2, d) ← OpenCL.withCounters (inside (fun s : CLFloat32 × CLFloat32 => RCOps.make s.1 s.2) (p, q))
  check (d == {}) s!"RCOps.make of pending scalars: {repr d}"
  let (z, d) ← OpenCL.withCounters (inside (fun a : CLFloat32 => RCOps.im a) p)
  check (d == {}) s!"RCOps.im of a pending scalar: {repr d}"
  let (v, _) ← OpenCL.withCounters (inside CLFloat32.toHost r)
  let (v2, _) ← OpenCL.withCounters (inside CLFloat32.toHost r2)
  let (vz, dz) ← OpenCL.withCounters (inside CLFloat32.toHost z)
  check (v == 2.5 && v2 == 2.5 && vz == 0 && dz == {}) s!"re/make/im values: {v} {v2} {vz}"
  -- the class functions are the device functions: one launch each, same results
  let host := (2.5 : Float32)
  unCase "ROps.exp" 5 (fun a => ROps.exp a) Float32.exp host
  unCase "ROps.sqrt" 5 (fun a => ROps.sqrt a) Float32.sqrt host
  unCase "RCOps.csqrt" 5 (fun a => RCOps.csqrt a) Float32.sqrt host
  unCase "RCOps.cabs" 0 (fun a => RCOps.cabs a) Float32.abs (-host)
  unCase "RNorm.rnorm" 0 (fun a => RNorm.rnorm a) Float32.abs (-host)
  unCase "RCOps.carg" 0 (fun a => RCOps.carg a) (fun x => RCOps.carg (R := Float32) x) (-host)
  unCase "ROps.floor" 0 (fun a => ROps.floor a) NumLean.Float32.exactFloor host
  -- `star` is the identity: no launch
  let (s, d) ← OpenCL.withCounters (inside (fun a : CLFloat32 => star a) p)
  check (d == {}) s!"star of a pending scalar: {repr d}"
  let (vs, _) ← OpenCL.withCounters (inside CLFloat32.toHost s)
  check (vs == 2.5) s!"star: {vs}"
  unCase "RCOps.cexp" 5 (fun a => RCOps.cexp a) Float32.exp host

def run : IO Unit := do
  castTests
  factorTests
  axpyTests
  hostDataTests
  classTests
  IO.println "OpenCLTests.ScalarAlgebra: ok"

end OpenCLTests.ScalarAlgebra
