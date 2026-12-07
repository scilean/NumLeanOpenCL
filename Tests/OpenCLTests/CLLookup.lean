/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.Scalar64
import OpenCLTests.TensorTypeKernels

/-!
# Device-resident lookup maps: `CLLookupMap`, `CLTensor.gather`, `CLTensor.scatterAdd`

* `CLLookupMap.ofHost` uploads once (4 allocations, `8·(2m + 2d + 1)` bytes up, no sync); `toHost` reads the table
  back (1 sync) and equals the original.
* `CLTensor.gather x map` equals NumLean's `Tensor.gather` on the host data bit for bit; each call is 1 launch, 1
  allocation and **0 bytes up** (also when repeated).
* `CLTensor.scatterAdd dst map src` equals the ordered fold `dst[map i] += src[i]` on the host bit for bit (repeated
  destinations, untouched destinations); 1 launch, 0 allocations for an exclusive `dst`, 0 bytes up; a shared
  `dst` is copied first and stays intact.
* `Float32`, `Complex32`, and on devices with double precision `Float64`; `m = 0`: no OpenCL call.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)

namespace OpenCLTests.CLLookup

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.CLLookup: {msg}")

/-- A table of `m` entries below `n`, with repeats and gaps. -/
def table (m n : Nat) : Array UInt64 :=
  Array.ofFn fun (i : Fin m) => ((i.val * 7919 + (i.val * i.val) % 13) % n).toUInt64

def mkMap (m n : Nat) : IO (LookupMap m n) := do
  match OpenCLTests.TensorTypeKernels.lookupOf? m n (Buffer.ofArray (table m n)) with
  | some map => return map
  | none => throw (IO.userError "OpenCLTests.CLLookup: invalid table")

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL]

def runType (label : String) (gen : Nat → K) (m n : Nat) (_hn : 0 < n) : IO Unit := do
  let map ← mkMap m n
  let (dmap, d) ← OpenCL.withCounters (inside (fun mp : LookupMap m n => CLLookupMap.ofHost mp) map)
  if m > 0 then
    check (d.allocations == 4 && d.hostSyncs == 0 && d.kernelLaunches == 0) s!"{label}: ofHost counters {repr d}"
  else check (d == {}) s!"{label}: empty ofHost counters {repr d}"
  let (back, d) ← OpenCL.withCounters (inside (fun mp : CLLookupMap m n => mp.toHost) dmap)
  check (back.table.toList == map.table.toList) s!"{label}: toHost differs"
  if m > 0 then check (d.hostSyncs == 1) s!"{label}: toHost counters {repr d}"
  -- gather
  let xH : Tensor K (Fin n) := Tensor.ofFn fun i => gen i.val
  let x : (CL K)^[n] ← inside Tensor.ofHost xH
  let want := Tensor.gather xH map
  for r in [0:3] do
    let (g, d) ← OpenCL.withCounters (inside (fun p : (CL K)^[n] × CLLookupMap m n => CLTensor.gather p.1 p.2) (x, dmap))
    if m > 0 then
      check (d == { kernelLaunches := 1, allocations := 1 }) s!"{label}: gather counters (run {r}) {repr d}"
    let gH : Tensor K (Fin m) ← inside Tensor.toHost g
    check (OpenCLTests.CLBuffer.sameElems gH.data want.data) s!"{label}: gather differs from Tensor.gather"
  -- scatter-add: the host fold as reference
  let srcH : Tensor K (Fin m) := Tensor.ofFn fun i => gen (i.val + 1000)
  let dstH : Tensor K (Fin n) := Tensor.ofFn fun i => gen (i.val + 5000)
  let refH : Tensor K (Fin n) :=
    Fin.foldl m (fun d i => d.set (map.get i) (d[map.get i] + srcH[i])) dstH
  let src : (CL K)^[m] ← inside Tensor.ofHost srcH
  let dst : (CL K)^[n] ← inside Tensor.ofHost dstH
  let ref ← IO.mkRef (some dst)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun dst => CLTensor.scatterAdd dst dmap src, none)
  let some res := res? | check false s!"{label}: lost"
  if m > 0 then check (d == { kernelLaunches := 1 }) s!"{label}: scatterAdd counters {repr d}"
  let resH : Tensor K (Fin n) ← inside Tensor.toHost res
  check (OpenCLTests.CLBuffer.sameElems resH.data refH.data) s!"{label}: scatterAdd differs from the ordered fold"
  -- shared `dst`: copied, the original intact
  let dS : (CL K)^[n] ← inside Tensor.ofHost dstH
  let (res2, d) ← OpenCL.withCounters (inside (fun p : (CL K)^[n] × (CL K)^[m] => CLTensor.scatterAdd p.1 dmap p.2) (dS, src))
  if m > 0 then check (d == { kernelLaunches := 1, allocations := 1 }) s!"{label}: shared scatterAdd counters {repr d}"
  let r2 : Tensor K (Fin n) ← inside Tensor.toHost res2
  let o2 : Tensor K (Fin n) ← inside Tensor.toHost dS
  check (OpenCLTests.CLBuffer.sameElems r2.data refH.data && OpenCLTests.CLBuffer.sameElems o2.data dstH.data) s!"{label}: shared scatterAdd"
  IO.println s!"CLLookup: {label} m={m} n={n}: gather and scatterAdd bit-identical, 0 bytes up per call"

end Cases

def f32 (i : Nat) : Float32 := (Float32.ofNat ((i * 7919) % 2001) - 1000.0) * 0.0137
def c32 (i : Nat) : Complex32 := ⟨f32 i, f32 (i + 333)⟩
def f64 (i : Nat) : Float64 := ((((i * 7919) % 2001).toFloat - 1000.0) * 0.013700000000000001)

def run : IO Unit := do
  for (m, n) in [(0, 5), (1, 1), (1000, 300), (100000, 1000), (5000, 100000)] do
    if hn : 0 < n then
      runType (KCL := CLFloat32) "Float32" f32 m n hn
      runType (KCL := CLComplex32) "Complex32" c32 m n hn
      if ← OpenCLTests.Scalar64.deviceHasFp64 then
        runType (KCL := CLFloat64) "Float64" f64 m n hn
  IO.println "OpenCLTests.CLLookup: ok"

end OpenCLTests.CLLookup
