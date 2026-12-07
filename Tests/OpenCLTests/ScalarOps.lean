/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.Scalar

/-!
# `CLFloat32` arithmetic: `+ - * /` and negation

Every operation in every host/pending operand combination (a pending operand is `ofElem` of a
device buffer), on normal values, ±0, subnormals, ±∞, NaN and extreme magnitudes:

* **host-host** results equal the Lean host operation bit for bit (hard check), with all counters
  zero;
* **pending** combinations cost exactly 1 launch and 1 allocation (0 syncs, 0 bytes up), since
  their operands are shared (`inReuse` below tests the in-place reuse of exclusive ones). The
  results must be within the documented tolerance, which fails the test: NaN iff NaN, otherwise at
  most 1 ulp (`+ - *`) or 3 ulp (`/`, which OpenCL need not round correctly: 2.5 ulp), or both
  results of magnitude at most the smallest normal (a device may flush subnormals). Bitwise
  mismatches are printed (count, maximal ulp distance, the first few) and never fail the test;
* the phase's counts: chains of 10 operations on host and pending scalars, `toHost` and
  `decide (s < tol)`, and determinism of a repeated chain;
* in-place reuse (design rule 4): an exclusive pending operand (the first, else the second) is
  overwritten by the result: 0 allocations; a shared one is never written (1 allocation, and it
  reads back unchanged); results equal the non-in-place results bitwise.

Inputs of the measured calls are read from an `IO.Ref` inside the action (`inside`), so that the
compiler can neither hoist nor share the calls.
-/

open NumLean

namespace OpenCLTests.ScalarOps

open OpenCLTests.CLBuffer (inside)
open OpenCLTests.Scalar (check same read4 ofElemAt fnOnDevice hostFnCounters)

def values : Array Float32 :=
  #[0, Float32.ofBits 0x80000000, 1, -1, 0.1, -3.75, 1e-3, 123456.789, 3,
    Float32.ofBits 1, Float32.ofBits 0x007fffff, Float32.ofBits 0x00800000, Float32.ofBits 0x80000001,
    1e-30, 1e30, Float32.ofBits 0x7f7fffff, Float32.ofBits 0xff7fffff,
    Float32.ofBits 0x7f800000, Float32.ofBits 0xff800000, Float32.ofBits 0x7fc00000]

/-- The position of `x` in the total order of the finite floats and infinities (`-0` and `+0`
coincide). -/
def ordered (x : Float32) : Int :=
  let b := x.toBits
  if b >>> 31 == 1 then -Int.ofNat (b &&& 0x7fffffff).toNat else Int.ofNat b.toNat

def ulpDist (x y : Float32) : Nat := (ordered x - ordered y).natAbs

def minNormal : Float32 := Float32.ofBits 0x00800000

/-- The documented tolerance of a pending result `dev` against the host result: NaN iff NaN; for an
exact operation (`tolUlp = 0`) the same bits (so ±∞ and the signs of nonzero results agree);
otherwise at most
`tolUlp` ulp (±∞ against ±∞ is distance 0, a wrong sign is far), or both results of magnitude at
most the smallest normal. A zero against a zero of the other sign is accepted (owner, 2026-10-22:
bitwise mismatches are reported, not failed) and shows up in the mismatch report: the local device
returns `+0` for `sin (-0)`, `atan (-0)` and `round (-0)`, where the host gives `-0`. -/
def acceptable (tolUlp : Nat) (host dev : Float32) : Bool :=
  if host.isNaN || dev.isNaN then host.isNaN && dev.isNaN
  else if host == 0 && dev == 0 then true
  else if tolUlp == 0 then host.toBits == dev.toBits
  else ulpDist host dev ≤ tolUlp || (host.abs ≤ minNormal && dev.abs ≤ minNormal)

/-- Bitwise mismatches of one family of results. -/
structure Stats where
  total : Nat := 0
  mismatches : Nat := 0
  nanPayloads : Nat := 0
  maxUlp : Nat := 0
  first : Array String := #[]

def Stats.add (s : Stats) (what : String) (host dev : Float32) : Stats :=
  if host.toBits == dev.toBits then { s with total := s.total + 1 }
  else
    let isNaNs := host.isNaN && dev.isNaN
    { total := s.total + 1, mismatches := s.mismatches + 1,
      nanPayloads := s.nanPayloads + (if isNaNs then 1 else 0),
      maxUlp := if isNaNs || host.isNaN || dev.isNaN then s.maxUlp else max s.maxUlp (ulpDist host dev),
      first := if s.first.size < 3 then s.first.push s!"{what}: host {host.toBits} device {dev.toBits}" else s.first }

def Stats.report (s : Stats) (label : String) : IO Unit := do
  IO.println s!"OpenCLTests.ScalarOps: {label}: {s.total} results, {s.mismatches} bitwise mismatches \
    ({s.nanPayloads} NaN payloads), max {s.maxUlp} ulp"
  for m in s.first do IO.println s!"  mismatch {m}"

/-- The counters of one operation with a pending operand. -/
def pendingCounters : OpenCL.Counters := { kernelLaunches := 1, allocations := 1 }

structure Operands where
  vals : Array Float32
  hosts : Array CLFloat32
  pends : Array CLFloat32

def mkOperands (vals : Array Float32) : IO Operands := do
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray vals)
  let mut pends := #[]
  for i in [0:vals.size] do
    pends := pends.push (← inside (fun p : CLBuffer Float32 × Nat => ofElemAt p.1 p.2) (xs, i))
  return { vals, hosts := vals.map CLFloat32.toDevice, pends }

/-- One binary op over all value pairs and all four operand combinations. `fn`: an elementary function, on the
host with the bits of `host` (pending operands read back first) unless `NUMLEAN_OPENCL_SCALAR_FN=device`, then on
the device for host operands too. -/
def binopTests (ops : Operands) (name : String) (tolUlp : Nat)
    (dev : CLFloat32 → CLFloat32 → CLFloat32) (host : Float32 → Float32 → Float32) (fn : Bool := false) :
    IO Unit := do
  let onDev ← fnOnDevice
  let mut stats : Stats := {}
  for i in [0:ops.vals.size] do
    for j in [0:ops.vals.size] do
      let x := ops.vals[i]!
      let y := ops.vals[j]!
      let expected := host x y
      for (pa, pb) in [(false, false), (false, true), (true, false), (true, true)] do
        let a := if pa then ops.pends[i]! else ops.hosts[i]!
        let b := if pb then ops.pends[j]! else ops.hosts[j]!
        let tag := s!"{name} {x.toBits} {y.toBits} pending=({pa},{pb})"
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLFloat32 × CLFloat32 => dev p.1 p.2) (a, b))
        let (v, dr) ← OpenCL.withCounters (inside CLFloat32.toHost r)
        if fn && !onDev then
          let reads := (if pa then 1 else 0) + (if pb then 1 else 0)
          check (d == hostFnCounters reads 4 && dr == {}) s!"{tag}: host function counters {repr d} {repr dr}"
          check (v.toBits == expected.toBits) s!"{tag}: host function result {v.toBits}, expected {expected.toBits}"
        else if !pa && !pb && !fn then
          check (d == {} && dr == {}) s!"{tag}: host-host counters {repr d} {repr dr}"
          check (v.toBits == expected.toBits) s!"{tag}: host-host result {v.toBits}, expected {expected.toBits}"
        else
          check (d == pendingCounters) s!"{tag}: counters {repr d}"
          check (dr == read4) s!"{tag}: toHost counters {repr dr}"
          check (acceptable tolUlp expected v) s!"{tag}: result {v.toBits} ({v}) outside the tolerance of {expected.toBits} ({expected})"
          stats := stats.add tag expected v
  stats.report s!"{name} (pending combinations)"

/-- One unary op over all values in both operand states; `fn` as for `binopTests`. -/
def unopTests (ops : Operands) (name : String) (tolUlp : Nat)
    (dev : CLFloat32 → CLFloat32) (host : Float32 → Float32) (fn : Bool := false) : IO Unit := do
  let onDev ← fnOnDevice
  let mut stats : Stats := {}
  for i in [0:ops.vals.size] do
    let x := ops.vals[i]!
    let expected := host x
    for pa in [false, true] do
      let a := if pa then ops.pends[i]! else ops.hosts[i]!
      let tag := s!"{name} {x.toBits} pending={pa}"
      let (r, d) ← OpenCL.withCounters (inside dev a)
      let (v, dr) ← OpenCL.withCounters (inside CLFloat32.toHost r)
      if fn && !onDev then
        check (d == hostFnCounters (if pa then 1 else 0) 4 && dr == {}) s!"{tag}: host function counters {repr d} {repr dr}"
        check (v.toBits == expected.toBits) s!"{tag}: host function result {v.toBits}, expected {expected.toBits}"
      else if !pa && !fn then
        check (d == {} && dr == {}) s!"{tag}: host counters {repr d} {repr dr}"
        check (v.toBits == expected.toBits) s!"{tag}: host result {v.toBits}, expected {expected.toBits}"
      else
        check (d == pendingCounters) s!"{tag}: counters {repr d}"
        check (dr == read4) s!"{tag}: toHost counters {repr dr}"
        check (acceptable tolUlp expected v) s!"{tag}: result {v.toBits} outside the tolerance of {expected.toBits}"
        stats := stats.add tag expected v
  stats.report s!"{name} (pending)"

/-- Ten operations: add, mul, sub, div, neg, add, mul, sub, div, add. -/
@[inline] def chain10 {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [OfScientific α] (x : α) : α :=
  let x := x + 1.5
  let x := x * 2.0
  let x := x - 0.25
  let x := x / 3.0
  let x := -x
  let x := x + 0.5
  let x := x * 1.25
  let x := x - 2.0
  let x := x / 7.0
  x + 1.0

def chainCounts : IO Unit := do
  let x0 : Float32 := 3.75
  let expected := chain10 x0
  -- host scalars: nothing at all
  let (r, d) ← OpenCL.withCounters (inside (fun x => chain10 (CLFloat32.toDevice x)) x0)
  check (d == {}) s!"chain on host scalars: counters {repr d}"
  let (v, d) ← OpenCL.withCounters (inside CLFloat32.toHost r)
  check (d == {} && v.toBits == expected.toBits) s!"chain on host scalars: result {v}, expected {expected}, {repr d}"
  -- `decide (a < tol)` on host scalars
  let (b, d) ← OpenCL.withCounters (inside (fun s : CLFloat32 => decide (s < 0.5)) r)
  check (d == {} && b == decide (expected < 0.5)) s!"decide on a host scalar: {b}, {repr d}"
  -- a pending operand at the start
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray #[x0])
  let s0 ← inside (fun p : CLBuffer Float32 × Nat => ofElemAt p.1 p.2) (xs, 0)
  let (s, d) ← OpenCL.withCounters (inside chain10 s0)
  -- `s0` is shared (it is used again below), so the first operation allocates; the later ones
  -- reuse the exclusive intermediate in place
  check (d == { kernelLaunches := 10, allocations := 1 }) s!"chain with a pending operand: counters {repr d}"
  -- observing: one sync each time, no memoization
  let (v1, d1) ← OpenCL.withCounters (inside CLFloat32.toHost s)
  let (v2, d2) ← OpenCL.withCounters (inside CLFloat32.toHost s)
  check (d1 == read4 && d2 == read4) s!"toHost of the chain: {repr d1} then {repr d2}"
  check (v1.toBits == v2.toBits) "toHost of the chain changed between two reads"
  check ((v1 - expected).abs ≤ 1e-5 * expected.abs) s!"chain result {v1}, host {expected}"
  -- `decide (s < tol)` with `s` pending and `tol` a literal
  let (b, d) ← OpenCL.withCounters (inside (fun s : CLFloat32 => decide (s < 0.5)) s)
  check (d == read4 && b == decide (expected < 0.5)) s!"decide (pending < literal): {b}, {repr d}"
  let (b, d) ← OpenCL.withCounters (inside (fun s : CLFloat32 => decide (0.5 < s)) s)
  check (d == read4 && b == decide (0.5 < expected)) s!"decide (literal < pending): {b}, {repr d}"
  -- determinism: the same program twice gives the same bits and the same counters
  let (s', d') ← OpenCL.withCounters (inside chain10 s0)
  check (d' == { kernelLaunches := 10, allocations := 1 }) s!"second chain: counters {repr d'}"
  -- `s0` is still used here, hence shared above: neither chain wrote into it
  let (v0, _) ← OpenCL.withCounters (inside CLFloat32.toHost s0)
  check (v0.toBits == x0.toBits) s!"the chains changed their shared operand: {v0}"
  let (v3, d3) ← OpenCL.withCounters (inside CLFloat32.toHost s')
  check (d3 == read4 && v3.toBits == v1.toBits) s!"second chain: result {v3}, first {v1}, {repr d3}"
  IO.println s!"OpenCLTests.ScalarOps: chain of 10 ops: host {expected}, pending {v1}"

/-! ### The remaining real operations

The tolerance table (ulp). The base is the OpenCL 3.0 full-profile single-precision bound of the
built-in (`floor`/`ceil`/`round`, `fabs`, the comparisons and the constant `carg`: exact, 0, tested
bit for bit); the tolerance is the base plus 2, which covers the error of the host `libm` result
that it is compared with. `inv` is a division (base 2.5, taken as 3). The elementary functions (`exp` … `cbrt`,
`pow`, `atan2`) run on the host by default, with the bits of the host function for both operand states (a pending
operand is read back first: one sync, no launch); the table applies to them with `NUMLEAN_OPENCL_SCALAR_FN=device`
(the test group `ScalarFnDevice` runs this group again in that mode).

| op | base | tol | op | base | tol | op | base | tol |
|---|---|---|---|---|---|---|---|---|
| sqrt | 3 | 5 | sinh | 4 | 6 | acosh | 4 | 6 |
| exp, exp2 | 3 | 5 | cosh | 4 | 6 | atanh | 5 | 7 |
| log, log2, log10 | 3 | 5 | tanh | 5 | 7 | cbrt | 2 | 4 |
| sin, cos | 4 | 6 | asin, acos | 4 | 6 | inv | 3 | 5 |
| tan | 5 | 7 | atan | 5 | 7 | pow | 16 | 18 |
| asinh | 4 | 6 | atan2 | 6 | 8 | the rest | 0 | 0 |
-/

/-- Arguments inside and outside the domains of the functions. -/
def moreValues : Array Float32 :=
  #[0.5, 0.9, 1.5, 2.0, 10.0, -0.5, -2.5, 100.0, 0.7853982, 1.5707964, 3.1415927, 6.2831855,
    -1.0e-5, 12345.678, 20.0, 80.0, 0.3, -0.7,
    -- halfway cases of `round`, and the neighbours of 0.5 and of 2^23
    1.5, 2.5, -1.5, Float32.ofBits 0x3EFFFFFF, Float32.ofBits 0x4AFFFFFF, 8388608, 16777216]

def unaryValues : Array Float32 := values ++ moreValues

def binaryValues : Array Float32 :=
  #[0, Float32.ofBits 0x80000000, 1, -1, 0.5, 2, -2, 3.5, 10, -0.1, 0.9, Float32.ofBits 1, 1e30,
    Float32.ofBits 0x7f7fffff, Float32.ofBits 0x7f800000, Float32.ofBits 0xff800000,
    Float32.ofBits 0x7fc00000]

/-- `ROps.fma` on device scalars is the host's single rounding, on a case where it differs from `x * y + z`. -/
def fmaScalar : IO Unit := do
  let x : Float32 := 1 + Float32.ofBits 0x39800000   -- 1 + 2^-12
  let z : Float32 := -(1 + Float32.ofBits 0x3a000000) -- -(1 + 2^-11)
  let r : CLFloat32 := ROps.fma (OpenCLType.toDevice x) (OpenCLType.toDevice x) (OpenCLType.toDevice z)
  check (r.toHost.toBits == (Float32.fma x x z).toBits) s!"fma: {r.toHost}"
  check (r.toHost.toBits != (x * x + z).toBits) "fma: the test case does not separate fma from x * y + z"
  IO.println "OpenCLTests.ScalarOps: fma on scalars: ok"

def moreOps : IO Unit := do
  let ops ← mkOperands unaryValues
  unopTests ops "abs" 0 CLFloat32.abs Float32.abs
  unopTests ops "sqrt" 5 CLFloat32.sqrt Float32.sqrt
  unopTests ops "exp" 5 CLFloat32.exp Float32.exp (fn := true)
  unopTests ops "log" 5 CLFloat32.log Float32.log (fn := true)
  unopTests ops "sin" 6 CLFloat32.sin Float32.sin (fn := true)
  unopTests ops "cos" 6 CLFloat32.cos Float32.cos (fn := true)
  unopTests ops "tan" 7 CLFloat32.tan Float32.tan (fn := true)
  unopTests ops "sinh" 6 CLFloat32.sinh Float32.sinh (fn := true)
  unopTests ops "cosh" 6 CLFloat32.cosh Float32.cosh (fn := true)
  unopTests ops "tanh" 7 CLFloat32.tanh Float32.tanh (fn := true)
  unopTests ops "asin" 6 CLFloat32.asin Float32.asin (fn := true)
  unopTests ops "acos" 6 CLFloat32.acos Float32.acos (fn := true)
  unopTests ops "atan" 7 CLFloat32.atan Float32.atan (fn := true)
  unopTests ops "asinh" 6 CLFloat32.asinh Float32.asinh (fn := true)
  unopTests ops "acosh" 6 CLFloat32.acosh Float32.acosh (fn := true)
  unopTests ops "atanh" 7 CLFloat32.atanh Float32.atanh (fn := true)
  unopTests ops "exp2" 5 CLFloat32.exp2 Float32.exp2 (fn := true)
  unopTests ops "log2" 5 CLFloat32.log2 Float32.log2 (fn := true)
  unopTests ops "log10" 5 CLFloat32.log10 Float32.log10 (fn := true)
  unopTests ops "cbrt" 4 CLFloat32.cbrt Float32.cbrt (fn := true)
  unopTests ops "floor" 0 CLFloat32.floor NumLean.Float32.exactFloor
  unopTests ops "ceil" 0 CLFloat32.ceil NumLean.Float32.exactCeil
  unopTests ops "round" 0 CLFloat32.round NumLean.Float32.exactRound
  unopTests ops "inv" 5 CLFloat32.inv (fun x => x⁻¹)
  unopTests ops "carg" 0 CLFloat32.carg (fun x => RCOps.carg (R := Float32) x)
  let bops ← mkOperands binaryValues
  binopTests bops "pow" 18 CLFloat32.pow Float32.pow (fn := true)
  binopTests bops "atan2" 8 CLFloat32.atan2 Float32.atan2 (fn := true)
  binopTests bops "max" 0 CLFloat32.max (fun x y => ROps.max x y)
  binopTests bops "min" 0 CLFloat32.min (fun x y => ROps.min x y)
  -- the host semantics the kernels must follow: NaN-propagating max and min, `carg`
  let nan := Float32.ofBits 0x7fc00000
  check ((ROps.max (1 : Float32) nan).isNaN && (ROps.min (1 : Float32) nan).isNaN) "host max/min with a NaN second operand"
  check (RCOps.carg (R := Float32) (-2 : Float32) == 3.1415927) "host carg of a negative"

/-- How an operand is held while an operation runs. -/
inductive Mode where
  /-- A host scalar. -/
  | host
  /-- A pending scalar that the test also keeps (so it is shared) and reads back afterwards. -/
  | shared
  /-- A pending scalar whose only reference is consumed by the operation. -/
  | excl
  deriving BEq

def Mode.noExcl : Mode → Mode
  | .excl => .shared
  | m => m

/-- A pending scalar holding `x` (one allocation: `ofElem` of a device buffer). -/
def pendingOf (x : Float32) : IO CLFloat32 := do
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray #[x])
  inside (fun p : CLBuffer Float32 × Nat => ofElemAt p.1 p.2) (xs, 0)

/-- The kept handle of an operand (a placeholder for an exclusive one) and the reference that holds
the only reference of an exclusive one. -/
def operand (m : Mode) (x : Float32) : IO (CLFloat32 × IO.Ref (Option CLFloat32)) := do
  match m with
  | .host => return (CLFloat32.toDevice x, ← IO.mkRef none)
  | .shared => return (← pendingOf x, ← IO.mkRef none)
  | .excl =>
    let p ← pendingOf x
    return (default, ← IO.mkRef (some p))

/-- The operand as passed to the operation: an exclusive one is taken out of its reference, as
the in-place tests of `OpenCLTests.CLBuffer` do. -/
def fetch (m : Mode) (h : CLFloat32) (r : IO.Ref (Option CLFloat32)) : IO CLFloat32 :=
  match m with
  | .excl => r.modifyGet fun o => (o.getD default, none)
  | _ => pure h

def unchanged (label : String) (m : Mode) (h : CLFloat32) (x : Float32) : IO Unit := do
  if m == .shared then
    let (v, _) ← OpenCL.withCounters (inside CLFloat32.toHost h)
    check (v.toBits == x.toBits) s!"{label}: a shared operand changed from {x} to {v}"

/-- Runs `f` on one operand of the given mode: the result bits and the counters of the operation. -/
def runUn (label : String) (f : CLFloat32 → CLFloat32) (x : Float32) (m : Mode) :
    IO (UInt32 × OpenCL.Counters) := do
  let (h, r) ← operand m x
  let (res, d) ← OpenCL.withCounters do
    let a ← fetch m h r
    pure (f a)
  let (v, _) ← OpenCL.withCounters (inside CLFloat32.toHost res)
  unchanged label m h x
  return (v.toBits, d)

def runBin (label : String) (f : CLFloat32 → CLFloat32 → CLFloat32) (x y : Float32) (ma mb : Mode) :
    IO (UInt32 × OpenCL.Counters) := do
  let (ha, ra) ← operand ma x
  let (hb, rb) ← operand mb y
  let (res, d) ← OpenCL.withCounters do
    let a ← fetch ma ha ra
    let b ← fetch mb hb rb
    pure (f a b)
  let (v, _) ← OpenCL.withCounters (inside CLFloat32.toHost res)
  unchanged label ma ha x
  unchanged label mb hb y
  return (v.toBits, d)

/-- A unary operation: `allocs` allocations in the given mode, and the result equals the one with
the operand shared (never in place). -/
def unCase (label : String) (f : CLFloat32 → CLFloat32) (x : Float32) (m : Mode)
    (launches allocs : Nat) : IO Unit := do
  let (bits, d) ← runUn label f x m
  check (d == { kernelLaunches := launches, allocations := allocs })
    s!"{label}: counters {repr d}, expected {launches} launches and {allocs} allocations"
  let (bits', _) ← runUn label f x m.noExcl
  check (bits == bits') s!"{label}: in place result {bits}, not in place {bits'}"

def binCase (label : String) (f : CLFloat32 → CLFloat32 → CLFloat32) (x y : Float32)
    (ma mb : Mode) (allocs : Nat) : IO Unit := do
  let (bits, d) ← runBin label f x y ma mb
  check (d == { kernelLaunches := 1, allocations := allocs })
    s!"{label}: counters {repr d}, expected 1 launch and {allocs} allocations"
  let (bits', d') ← runBin label f x y ma.noExcl mb.noExcl
  check (bits == bits') s!"{label}: in place result {bits}, not in place {bits'}"
  check (d' == { kernelLaunches := 1, allocations := 1 }) s!"{label}: not in place counters {repr d'}"

/-- In-place reuse of an exclusive pending operand. -/
def inReuse : IO Unit := do
  let x : Float32 := 3.75
  let y : Float32 := -0.1
  -- a chain of 10 ops from an exclusive pending scalar: no allocation at all
  unCase "chain10 (exclusive)" (fun a => chain10 a) x .excl 10 0
  unCase "chain10 (shared)" (fun a => chain10 a) x .shared 10 1
  unCase "neg (exclusive)" (fun a => -a) x .excl 1 0
  unCase "neg (shared)" (fun a => -a) x .shared 1 1
  -- both operands the same object: it is shared with itself
  unCase "p + p (exclusive)" (fun a => a + a) x .excl 1 1
  unCase "p + p (shared)" (fun a => a + a) x .shared 1 1
  -- a host scalar is never written
  unCase "neg (host)" (fun a => -a) x .host 0 0
  for (name, f) in [("+", (· + ·)), ("-", (· - ·)), ("*", (· * ·)), ("/", (· / ·))] do
    -- `1 - p`: a host first operand with an exclusive pending second one
    binCase s!"host {name} excl" f x y .host .excl 0
    binCase s!"excl {name} host" f x y .excl .host 0
    -- the first exclusive operand is preferred
    binCase s!"excl {name} excl" f x y .excl .excl 0
    -- the second one is reused when the first is shared
    binCase s!"shared {name} excl" f x y .shared .excl 0
    binCase s!"excl {name} shared" f x y .excl .shared 0
    -- shared and host operands are never written
    binCase s!"shared {name} shared" f x y .shared .shared 1
    binCase s!"shared {name} host" f x y .shared .host 1
    binCase s!"host {name} shared" f x y .host .shared 1
  -- the in-place results equal the host results
  let (b, _) ← runBin "1 - p" (· - ·) 1 y .host .excl
  check (b == (1 - y).toBits) s!"1 - p in place: {b}"
  IO.println "OpenCLTests.ScalarOps: in-place reuse: ok"

def run : IO Unit := do
  let ops ← mkOperands values
  binopTests ops "add" 1 (· + ·) (· + ·)
  binopTests ops "sub" 1 (· - ·) (· - ·)
  binopTests ops "mul" 1 (· * ·) (· * ·)
  binopTests ops "div" 3 (· / ·) (· / ·)
  unopTests ops "neg" 0 (- ·) (- ·)
  chainCounts
  inReuse
  moreOps
  fmaScalar
  IO.println "OpenCLTests.ScalarOps: ok"

end OpenCLTests.ScalarOps
