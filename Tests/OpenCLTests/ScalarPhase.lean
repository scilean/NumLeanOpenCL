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
# Device scalars: determinism of a mixed program, and the counts of the scalar operations

* **Determinism (hard check).** One program mixes host and pending `CLFloat32`/`CLComplex32`
  operands: arithmetic, elementary functions, cross-type operations (`make`, `re`, `im`, `rsmul`,
  `abs`), `npow`, a fill from a pending scalar and from a host scalar, and comparisons. It runs
  twice; both runs must give identical result bits and identical counter deltas. (Host operands are
  made by `inside`: a closed term is evaluated once by the compiler, so the second run would not
  repeat its work.)
* **The counts of the scalar operations**, in one place: a chain of 10 host ops (0 launches, 0 syncs, 0 bytes up),
  `decide (a < tol)` on host scalars (0 syncs), a chain of 10 with a pending start (10 launches,
  0 syncs; `toHost` 1 sync, twice 2 syncs, no memoization), `decide (s < tol)` pending (1 sync).
  The chains are `OpenCLTests.ScalarOps.chainCounts`, which asserts exactly these numbers; the
  group below also asserts them directly on a fresh chain.

Inputs of the measured calls are read from an `IO.Ref` inside the action (`inside`), so that the
compiler can neither hoist nor share the calls.
-/

open NumLean

namespace OpenCLTests.ScalarPhase

open OpenCLTests.CLBuffer (inside)
open OpenCLTests.Scalar (check read4 ofElemAt ofElemAtC)

/-- The result of the program: the bits of every result and the booleans of the comparisons. -/
structure Result where
  bits : Array UInt32
  bools : Array Bool
  deriving BEq, Repr

/-- The mixed program: pending operands are `ofElem` of device buffers, host operands are
literals and `toDevice`. Returns the observed results (each `toHost` of a pending scalar is a sync,
which the counters of the run include). -/
def program (xs : CLBuffer Float32) (zs : CLBuffer Complex32) : IO Result := do
  let a := ofElemAt xs 1                      -- pending
  -- host operands come from `inside`: a closed term would be evaluated once by the compiler
  -- (a persistent object), and the second run would not repeat its device work
  let b ← inside CLFloat32.toDevice 0.75      -- host
  let c := ofElemAtC zs 1                     -- pending
  let d ← inside CLComplex32.toDevice ⟨0.5, -1.25⟩  -- host
  -- real arithmetic and elementary functions
  let r1 := (a + b) * a - b / (a + 3.0)
  let r2 := CLFloat32.sqrt (CLFloat32.abs r1) + CLFloat32.exp b
  let r3 := CLFloat32.pow r2 b + CLFloat32.atan2 r1 b
  let r4 := CLFloat32.npow 3 r3 - CLFloat32.sin b * CLFloat32.log (r2 + 1.0)
  -- complex arithmetic, functions and cross-type operations
  let c1 := (c * d + c) / (d + 1.0)
  let c2 := CLComplex32.sqrt (CLComplex32.exp c1)
  let c3 := CLComplex32.make r1 r2 * c2 + CLComplex32.rsmul r3 d
  let c4 := CLComplex32.npow 3 c3
  -- a fill from a pending scalar and from a host scalar
  let f1 := CLFloat32.replicate 100 r4
  let f2 := CLFloat32.replicate 10 b
  let g1 := CLComplex32.replicate 20 c4
  -- observations
  let v := #[r1, r2, r3, r4, CLComplex32.re c4, CLComplex32.im c4, CLComplex32.abs c3]
  let w := #[CLComplex32.re c3, CLComplex32.im c3]
  let bits := (v ++ w).map fun s => s.toHost.toBits
  let fb := (f1.toBuffer.toArray ++ f2.toBuffer.toArray).map Float32.toBits
  let gb := g1.toBuffer.toArray.foldl (fun acc z => acc.push z.re.toBits |>.push z.im.toBits) #[]
  let bools := #[decide (r1 < r2), decide (r2 ≤ r3), r1 == r1, decide (b < a), c3 == c4]
  return { bits := bits ++ fb ++ gb, bools }

/-- Runs the program on fresh buffers, with the counters of the whole run. -/
def runOnce : IO (Result × OpenCL.Counters) := do
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray #[0.25, 1.5, -2.0])
  let zs ← inside CLBuffer.ofBuffer (Buffer.ofArray #[(⟨1, 2⟩ : Complex32), ⟨0.5, -1.5⟩])
  OpenCL.withCounters do
    let act ← inside (fun p : CLBuffer Float32 × CLBuffer Complex32 => program p.1 p.2) (xs, zs)
    act

def determinism : IO Unit := do
  let (r1, d1) ← runOnce
  let (r2, d2) ← runOnce
  check (r1 == r2) "determinism: the two runs of the mixed program differ in their results"
  check (d1 == d2) s!"determinism: counters differ between runs: {repr d1} then {repr d2}"
  check (d1.kernelLaunches > 0 && d1.hostSyncs > 0) s!"determinism: the program is not mixed: {repr d1}"
  IO.println s!"OpenCLTests.ScalarPhase: mixed program, both runs identical ({r1.bits.size} results), \
    counters {repr d1}"

open OpenCLTests.ScalarOps (chain10)

/-- The counts of the scalar operations (`docs/design/device-scalars.md`). -/
def counts : IO Unit := do
  let x0 : Float32 := 1.75
  -- 10 ops on host scalars: nothing at all; `decide (a < tol)`: no sync
  let (r, d) ← OpenCL.withCounters (inside (fun x => chain10 (CLFloat32.toDevice x)) x0)
  check (d == {}) s!"chain of 10 host ops: counters {repr d}"
  let (b, d) ← OpenCL.withCounters (inside (fun s : CLFloat32 => decide (s < 0.5)) r)
  check (d == {} && b == decide (chain10 x0 < 0.5)) s!"decide on a host scalar: {repr d}"
  -- 10 ops from a pending start: 10 launches, no sync; toHost 1 sync, twice 2 syncs
  let buf ← inside CLBuffer.ofBuffer (Buffer.ofArray #[x0])
  let s0 ← inside (fun p : CLBuffer Float32 × Nat => ofElemAt p.1 p.2) (buf, 0)
  let (s, d) ← OpenCL.withCounters (inside chain10 s0)
  check (d.kernelLaunches == 10 && d.hostSyncs == 0 && d.bytesUp == 0)
    s!"chain of 10 with a pending start: counters {repr d}"
  let (v1, d1) ← OpenCL.withCounters (inside CLFloat32.toHost s)
  check (d1 == read4) s!"toHost of the chain: {repr d1}"
  let (v2, d2) ← OpenCL.withCounters (inside CLFloat32.toHost s)
  check (d2 == read4 && v1.toBits == v2.toBits) s!"toHost twice: {repr d2}"
  let (_, dTwice) ← OpenCL.withCounters (do
    let _ ← inside CLFloat32.toHost s
    let _ ← inside CLFloat32.toHost s
    pure ())
  check (dTwice.hostSyncs == 2) s!"observing twice: {repr dTwice}"
  -- `decide (s < tol)` with `s` pending and `tol` a literal: 1 sync
  let (_, d) ← OpenCL.withCounters (inside (fun s : CLFloat32 => decide (s < 0.5)) s)
  check (d == read4) s!"decide (pending < literal): {repr d}"
  -- the existing detailed test of the same counts
  OpenCLTests.ScalarOps.chainCounts

def run : IO Unit := do
  determinism
  counts
  IO.println "OpenCLTests.ScalarPhase: ok"

end OpenCLTests.ScalarPhase
