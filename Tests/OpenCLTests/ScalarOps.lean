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
* **pending** combinations cost exactly 1 launch and 1 allocation (0 syncs, 0 bytes up). The
  results must be within the documented tolerance, which fails the test: NaN iff NaN, otherwise at
  most 1 ulp (`+ - *`) or 3 ulp (`/`, which OpenCL need not round correctly: 2.5 ulp), or both
  results of magnitude at most the smallest normal (a device may flush subnormals). Bitwise
  mismatches are printed (count, maximal ulp distance, the first few) and never fail the test;
* the phase's counts: chains of 10 operations on host and pending scalars, `toHost` and
  `decide (s < tol)`, and determinism of a repeated chain.

Inputs of the measured calls are read from an `IO.Ref` inside the action (`inside`), so that the
compiler can neither hoist nor share the calls.
-/

open NumLean

namespace OpenCLTests.ScalarOps

open OpenCLTests.CLBuffer (inside)
open OpenCLTests.Scalar (check same read4 ofElemAt)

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

/-- The documented tolerance of a pending result `dev` against the host result. -/
def acceptable (tolUlp : Nat) (host dev : Float32) : Bool :=
  if host.isNaN || dev.isNaN then host.isNaN && dev.isNaN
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
  hosts : Array CLFloat32
  pends : Array CLFloat32

def mkOperands : IO Operands := do
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray values)
  let mut pends := #[]
  for i in [0:values.size] do
    pends := pends.push (← inside (fun p : CLBuffer Float32 × Nat => ofElemAt p.1 p.2) (xs, i))
  return { hosts := values.map CLFloat32.toDevice, pends }

/-- One binary op over all value pairs and all four operand combinations. -/
def binopTests (ops : Operands) (name : String) (tolUlp : Nat)
    (dev : CLFloat32 → CLFloat32 → CLFloat32) (host : Float32 → Float32 → Float32) : IO Unit := do
  let mut stats : Stats := {}
  for i in [0:values.size] do
    for j in [0:values.size] do
      let x := values[i]!
      let y := values[j]!
      let expected := host x y
      for (pa, pb) in [(false, false), (false, true), (true, false), (true, true)] do
        let a := if pa then ops.pends[i]! else ops.hosts[i]!
        let b := if pb then ops.pends[j]! else ops.hosts[j]!
        let tag := s!"{name} {x.toBits} {y.toBits} pending=({pa},{pb})"
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLFloat32 × CLFloat32 => dev p.1 p.2) (a, b))
        let (v, dr) ← OpenCL.withCounters (inside CLFloat32.toHost r)
        if !pa && !pb then
          check (d == {} && dr == {}) s!"{tag}: host-host counters {repr d} {repr dr}"
          check (v.toBits == expected.toBits) s!"{tag}: host-host result {v.toBits}, expected {expected.toBits}"
        else
          check (d == pendingCounters) s!"{tag}: counters {repr d}"
          check (dr == read4) s!"{tag}: toHost counters {repr dr}"
          check (acceptable tolUlp expected v) s!"{tag}: result {v.toBits} ({v}) outside the tolerance of {expected.toBits} ({expected})"
          stats := stats.add tag expected v
  stats.report s!"{name} (pending combinations)"

def unopTests (ops : Operands) (name : String) (tolUlp : Nat)
    (dev : CLFloat32 → CLFloat32) (host : Float32 → Float32) : IO Unit := do
  let mut stats : Stats := {}
  for i in [0:values.size] do
    let x := values[i]!
    let expected := host x
    for pa in [false, true] do
      let a := if pa then ops.pends[i]! else ops.hosts[i]!
      let tag := s!"{name} {x.toBits} pending={pa}"
      let (r, d) ← OpenCL.withCounters (inside dev a)
      let (v, dr) ← OpenCL.withCounters (inside CLFloat32.toHost r)
      if !pa then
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
  check (d == { kernelLaunches := 10, allocations := 10 }) s!"chain with a pending operand: counters {repr d}"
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
  check (d' == { kernelLaunches := 10, allocations := 10 }) s!"second chain: counters {repr d'}"
  let (v3, d3) ← OpenCL.withCounters (inside CLFloat32.toHost s')
  check (d3 == read4 && v3.toBits == v1.toBits) s!"second chain: result {v3}, first {v1}, {repr d3}"
  IO.println s!"OpenCLTests.ScalarOps: chain of 10 ops: host {expected}, pending {v1}"

def run : IO Unit := do
  let ops ← mkOperands
  binopTests ops "add" 1 (· + ·) (· + ·)
  binopTests ops "sub" 1 (· - ·) (· - ·)
  binopTests ops "mul" 1 (· * ·) (· * ·)
  binopTests ops "div" 3 (· / ·) (· / ·)
  unopTests ops "neg" 0 (- ·) (- ·)
  chainCounts
  IO.println "OpenCLTests.ScalarOps: ok"

end OpenCLTests.ScalarOps
