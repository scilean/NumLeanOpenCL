/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.RingElementwise
import OpenCLTests.RingReduce

/-!
# End to end: the vector algebra of NumLean on `(CL Float32)^[n]`, through the normal API

Only NumLean's operators are applied to the device tensors (no `CLScalar.*`, no `TensorRingOps.*`
methods, no `via*` helpers): `x + y`, `x - y`, `a • x`, `-x`, `Axpy.axpy a x y`, `inner (CL Float32) x y`,
`RNorm.rnorm x` (the plan's `‖x‖`) and the compound expressions `(inner x y) • z + w`,
`(rnorm x)⁻¹ • x`, `Axpy.axpy (inner x y) x y` and `((x + y) - z) + w`. `a` is a host scalar (the literal
`2.5`, `toDevice` of a `Float32`) or a pending one (`v[0]`, a device-side copy of one element, or a
reduction result).

**Reference.** The same expression on `Float32^[n]` (host data made with `Tensor.ofFn`, uploaded with
`Tensor.ofHost`), host scalars being the `toHost` of the device ones; `Axpy.axpy` on the host is NumLean's kernel
structure `tensorRingOpsByLanes` interpreted on host tensors, the same fused kernel as the instance of the
device (since 2026-11-22; before, the hand-written kernel and NumLean's generic loop `instTensorRingOpsOfArrayType`,
whose `a * x + y` rounds twice). Data: `±(1 + k/1000)·2^e`,
`e ∈ [-10, 10]`, some `-0`, a subnormal every few entries and some `±2^±30` factors, with the
seeds `0, 1000, …, 4000` for the five operands `x y z w v`.

**Comparisons.**
* Elementwise expressions (and the tensor part of a compound one, given the value of its device scalar,
  recomputed and read outside the counted region; the reductions are deterministic) are compared **bit for
  bit**; any mismatch fails.
* `inner x y` against NumLean's sequential `inner Float32 xH yH`: `|gpu − seq| ≤ 2·γ(N+2)·W + (N+2)·2^-126`,
  `W = Σ|xᵢ yᵢ|` (the sanity bound `OpenCLTests.RingReduce.seqBound`). The bitwise comparison
  and the ulp distance are printed, not checked.
* `rnorm x = sqrt (inner x x)` (NumLean's `Tensor.instRNorm`; the real part is the identity) against the
  host `RNorm.rnorm xH`. With `dHat` the device dot, `d` the sequential one, `rHat = sqrt_dev dHat`,
  `r = sqrt d`: `|rHat − r| ≤ |√dHat − √d| + |rHat − √dHat| + |√dHat − rHat_host| + …`. The first term is
  `|dHat − d| / (√dHat + √d) ≤ B / (rHat + r)` with `B` the dot bound above (`W = Σ xᵢ²`); the device `sqrt` is
  within 5 ulp of the host's (the tolerance of `OpenCLTests.ScalarOps`), the host one is correctly rounded (`2^-24` relative
  each). So the checked bound is `B/(rHat + r) + 7·2^-23·max(rHat, r) + 2^-148` (`rHat = r = 0` requires equality).
  Besides, `rHat` is checked within 5 ulp of the host `sqrt` of the device dot `dHat`.
* `(rnorm x)⁻¹` is checked within 3 ulp of the host `(rHat)⁻¹` (device division is within 2.5 ulp).

**Counters.** The exact `OpenCL.Counters` delta of evaluating each expression on exclusive device operands
is asserted (`hostSyncs = 0`, `bytesDown = 0`, `scalarTransfers = 0` everywhere); launches, allocations and
bytes up are the observed ones (the table of `docs/design/overview.md`, "What the operations cost"). The readback is exactly
one sync (`Tensor.toHost`: `n·4` bytes down; `OpenCLType.toHost` of a pending scalar: one sync), a pending
scalar read twice is two syncs, and each case run twice on fresh operands gives the same bits. For `n = 0`
every expression costs nothing (an empty shape launches no kernel, reductions give host scalars).
The expressions are evaluated inside the counted action, with the operands passing through an
`IO.Ref` (`modifyGet`), so nothing is a closed term and exclusive operands stay exclusive.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.RingElementwise (hostTensor allBits ulpDist)
open OpenCLTests.RingReduce (gamma seqBound f32Ty mixed)

namespace OpenCLTests.EndToEnd

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.EndToEnd: {msg}")

abbrev Vec (n : Nat) := (CL Float32)^[n]
abbrev HVec (n : Nat) := Float32^[n]

/-- The five device operands of an expression. -/
structure Ops (n : Nat) where
  x : Vec n
  y : Vec n
  z : Vec n
  w : Vec n
  v : Vec n

/-- Their host data. -/
structure HOps (n : Nat) where
  x : HVec n
  y : HVec n
  z : HVec n
  w : HVec n
  v : HVec n

/-- `mixed` with subnormals, extreme factors and (from `mixed`) `-0`. -/
def gen (i : Nat) : Float32 :=
  if i % 53 == 5 then Float32.ofBits ((i * 7919 % 8388607 + 1).toUInt32) -- a subnormal
  else if i % 61 == 7 then Float32.ofBits (0x80000000 ||| ((i * 104729 % 8388607 + 1).toUInt32)) -- negative subnormal
  else if i % 191 == 13 then mixed i * Float32.ofBits (0x4e800000) -- 2^30
  else if i % 191 == 77 then mixed i * Float32.ofBits (0x30800000) -- 2^-30
  else mixed i

def hostOps (n : Nat) : HOps n :=
  { x := hostTensor gen n 0, y := hostTensor gen n 1000, z := hostTensor gen n 2000,
    w := hostTensor gen n 3000, v := hostTensor gen n 4000 }

def deviceOps {n : Nat} (h : HOps n) : IO (Ops n) := do
  let up (t : HVec n) : IO (Vec n) := inside Tensor.ofHost t
  return { x := ← up h.x, y := ← up h.y, z := ← up h.z, w := ← up h.w, v := ← up h.v }

/-- Counters: `l` launches, `a` allocations, `up` bytes up (all syncs and bytes down zero). -/
def cnt (l a : Nat) (up : Nat := 0) : OpenCL.Counters :=
  { kernelLaunches := l, allocations := a, bytesUp := up }

/-- For `n = 0` nothing is launched or allocated. -/
def wantN (n : Nat) (c : OpenCL.Counters) : OpenCL.Counters := if n == 0 then {} else c

def pretty (c : OpenCL.Counters) : String :=
  s!"launches={c.kernelLaunches} allocs={c.allocations} up={c.bytesUp} syncs={c.hostSyncs} down={c.bytesDown} scalarTransfers={c.scalarTransfers}"

/-- Evaluates `f` on fresh exclusive operands inside the counted action. -/
def evalCounted {n : Nat} {β : Type} (h : HOps n) (f : Ops n → β) : IO (β × OpenCL.Counters) := do
  let ops ← deviceOps h
  let cell ← IO.mkRef (some ops)
  let (r?, d) ← OpenCL.withCounters do cell.modifyGet fun o => (o.map f, none)
  let some r := r? | throw (IO.userError "OpenCLTests.EndToEnd: operands lost")
  return (r, d)

/-- The expected counters of a readback of a device tensor of `n` elements. -/
def readbackWant (n : Nat) : OpenCL.Counters :=
  if n == 0 then {} else { hostSyncs := 1, bytesDown := 4 * n }

/-- A tensor-valued expression: counters, the readback (one sync) and bit-for-bit equality with `ref`,
and the same bits from a second run. -/
def tensorCase {n : Nat} (label : String) (h : HOps n) (f : Ops n → Vec n) (ref : HVec n)
    (want : OpenCL.Counters) : IO Unit := do
  let run : IO (Array UInt64 × OpenCL.Counters × OpenCL.Counters) := do
    let (r, d) ← evalCounted h f
    let (back, d2) ← OpenCL.withCounters
      (inside (fun (t : Vec n) => (Tensor.toHost (X := Float32) t : HVec n)) r)
    return (allBits f32Ty back.data, d, d2)
  let (bits, d, d2) ← run
  let tag := s!"n={n} {label}"
  check (d == want) s!"{tag}: counters {pretty d}, expected {pretty want}"
  check (d2 == readbackWant n) s!"{tag}: readback counters {pretty d2}, expected {pretty (readbackWant n)}"
  let refBits := allBits f32Ty ref.data
  check (bits.size == refBits.size) s!"{tag}: size {bits.size}, expected {refBits.size}"
  let mut mism := 0
  for i in [0:bits.size] do
    if bits[i]! != refBits[i]! then mism := mism + 1
  check (mism == 0) s!"{tag}: {mism} elements differ from the host bitwise"
  let (bits2, d', _) ← run
  check (bits2 == bits) s!"{tag}: a second run on fresh operands gives other bits"
  check (d' == want) s!"{tag}: second run counters {pretty d'}"
  IO.println s!"EndToEnd: {tag}: {pretty d}; readback syncs={d2.hostSyncs} down={d2.bytesDown}; bitwise equal to the host, run twice identical"

/-- A scalar-valued expression: counters, the readback of the (pending) result is one sync, twice are
two syncs, and the value (read outside the counted region) is the same in a second run. Returns the value
and its bits. `pendingEmpty`: the result of an empty vector is a pending scalar too (a launch made it), so its
readback is one sync. -/
def scalarCase {n : Nat} (label : String) (h : HOps n) (f : Ops n → CL Float32) (want : OpenCL.Counters)
    (pendingEmpty : Bool := false) : IO Float32 := do
  let tag := s!"n={n} {label}"
  let (s, d) ← evalCounted h f
  check (d == want) s!"{tag}: counters {pretty d}, expected {pretty want}"
  let one : OpenCL.Counters :=
    if n == 0 && !pendingEmpty then {} else { hostSyncs := 1, bytesDown := 4, scalarTransfers := 1 }
  let (v, d1) ← OpenCL.withCounters (inside (fun (s : CL Float32) => (OpenCLType.toHost s : Float32)) s)
  check (d1 == one) s!"{tag}: readback counters {pretty d1}, expected {pretty one}"
  let (_, d2) ← OpenCL.withCounters do
    discard <| inside (fun (s : CL Float32) => (OpenCLType.toHost s : Float32)) s
    discard <| inside (fun (s : CL Float32) => (OpenCLType.toHost s : Float32)) s
  check (d2.hostSyncs == 2 * one.hostSyncs && d2.kernelLaunches == 0 && d2.allocations == 0 && d2.bytesUp == 0)
    s!"{tag}: two readbacks cost {pretty d2}"
  let (s', d') ← evalCounted h f
  let v' : Float32 ← inside OpenCLType.toHost s'
  check (d' == want) s!"{tag}: second run counters {pretty d'}"
  check (v'.toBits == v.toBits) s!"{tag}: a second run on fresh operands gives other bits"
  IO.println s!"EndToEnd: {tag}: {pretty d}; readback syncs={d1.hostSyncs} down={d1.bytesDown}, twice {d2.hostSyncs} syncs"
  return v

/-- The device scalar's value, recomputed outside the counted region. -/
def valueOf {n : Nat} (h : HOps n) (f : Ops n → CL Float32) : IO Float32 := do
  let (s, _) ← evalCounted h f
  inside OpenCLType.toHost s

/-- `Σ |xᵢ|·|yᵢ|` in `Float`. -/
def absDot {n : Nat} (x y : HVec n) : Float :=
  (x.data.toArray.zip y.data.toArray).foldl (fun acc (a, b) => acc + a.toFloat.abs * b.toFloat.abs) 0

def two23 : Float := Float.ofScientific 11920928955078125 true 23 -- 2^-23

/-- The checks of `inner` against the sequential host result; prints the observed worst ratio. -/
def checkInner (n : Nat) (label : String) (W : Float) (gpu seq : Float32) : IO Float := do
  let d := (gpu.toFloat - seq.toFloat).abs
  let b := seqBound n W
  check (d ≤ b) s!"n={n} {label}: |gpu - seq| = {d} > bound {b}"
  IO.println s!"EndToEnd: n={n} {label}: gpu {gpu} seq {seq}, bitwise equal {gpu.toBits == seq.toBits}, {ulpDist gpu seq} ulp, |gpu - seq| / bound = {if b > 0 then d / b else 0}"
  return (if b > 0 then d / b else 0)

/-! ### The expressions -/

/-- The pending scalar `v[0]`. -/
def pend {n : Nat} (hn : 0 < n) (o : Ops n) : CL Float32 := o.v[(⟨0, hn⟩ : Fin n)]

/-- The elementwise cases, `n > 0` for those with a pending scalar. -/
def elementwise (n : Nat) (h : HOps n) : IO Unit := do
  let aH : Float32 := -0.75
  let tc := tensorCase (n := n) (h := h)
  tc "x + y" (fun o => o.x + o.y) (h.x + h.y) (wantN n (cnt 1 0))
  tc "x - y" (fun o => o.x - o.y) (h.x - h.y) (wantN n (cnt 1 0))
  tc "2.5 • x" (fun o => (2.5 : CL Float32) • o.x) ((2.5 : Float32) • h.x) (wantN n (cnt 1 0))
  tc "toDevice a • x" (fun o => (OpenCLType.toDevice aH : CL Float32) • o.x) (aH • h.x) (wantN n (cnt 1 0))
  tc "-x" (fun o => -o.x) (-h.x) (wantN n (cnt 1 0))
  tc "Axpy.axpy 2.5 x y" (fun o => Axpy.axpy (2.5 : CL Float32) o.x o.y) (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes; Axpy.axpy (2.5 : Float32) h.x h.y)
    (wantN n (cnt 1 0))
  tc "Axpy.axpy (toDevice a) x y" (fun o => Axpy.axpy (OpenCLType.toDevice aH : CL Float32) o.x o.y)
    (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes; Axpy.axpy aH h.x h.y) (wantN n (cnt 1 0))
  tc "((x + y) - z) + w" (fun o => ((o.x + o.y) - o.z) + o.w) (((h.x + h.y) - h.z) + h.w) (wantN n (cnt 3 0))
  if hn : 0 < n then
    let aP := h.v[(⟨0, hn⟩ : Fin n)]
    -- the pending scalar itself: one allocation (the device-side copy), no sync until it is read; of a tensor of
    -- one element its buffer object, shared: no allocation (`ofElem`)
    let vP ← scalarCase (n := n) "v[0]" h (pend hn) (cnt 0 (if n == 1 then 0 else 1))
    check (vP.toBits == aP.toBits) s!"n={n} v[0]: read {vP}, expected {aP}"
    tc "v[0] • x" (fun o => pend hn o • o.x) (aP • h.x) (cnt 1 (if n == 1 then 0 else 1))
    tc "Axpy.axpy v[0] x y" (fun o => Axpy.axpy (pend hn o) o.x o.y) (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes; Axpy.axpy aP h.x h.y)
      (cnt 1 (if n == 1 then 0 else 1))

/-- `inner` and `rnorm` and the compound expressions. Returns the worst `|gpu − seq| / bound` of `inner`. -/
def reductions (n : Nat) (h : HOps n) : IO Float := do
  let tc := tensorCase (n := n) (h := h)
  -- inner
  let dot := fun (o : Ops n) => inner (CL Float32) o.x o.y
  -- the generated reduction of the instance of the library (`Kernel/RingInstance.lean`): one launch below 2^14
  -- entries, also for an empty vector (it stores `0`), two from there (before: the hand-written two launches, none
  -- for an empty vector)
  let g ← scalarCase (n := n) "inner x y" h dot (if n < 2 ^ 14 then cnt 1 1 else cnt 2 2) (pendingEmpty := true)
  let worstInner ← checkInner n "inner x y" (absDot h.x h.y) g (inner Float32 h.x h.y)
  -- rnorm
  let nrm := fun (o : Ops n) => (RNorm.rnorm o.x : CL Float32)
  -- the generated dot of the instance (one launch below 2^14 entries, also for an empty vector), then `sqrt`
  let rHat ← scalarCase (n := n) "rnorm x" h nrm (if n < 2 ^ 14 then cnt 2 1 else cnt 3 2) (pendingEmpty := true)
  let dH ← valueOf h fun o => inner (CL Float32) o.x o.x
  let rSeq : Float32 := RNorm.rnorm h.x
  let dSeq : Float32 := inner Float32 h.x h.x
  check (ulpDist rHat (Float32.sqrt dH) ≤ 5) s!"n={n} rnorm x: {ulpDist rHat (Float32.sqrt dH)} ulp from the host sqrt of the device dot"
  let bDot := seqBound n (absDot h.x h.x)
  let rg := rHat.toFloat
  let rs := rSeq.toFloat
  let dr := (rg - rs).abs
  let bound := (if rg + rs > 0 then bDot / (rg + rs) else 0) + 7 * two23 * (max rg rs) +
    Float.ofScientific 28025969286496341 true 61 -- 2^-148
  check (dr ≤ bound) s!"n={n} rnorm x: |gpu - seq| = {dr} > bound {bound}"
  IO.println s!"EndToEnd: n={n} rnorm x: gpu {rHat} seq {rSeq}, bitwise equal {rHat.toBits == rSeq.toBits}, {ulpDist rHat rSeq} ulp, |gpu - seq| / bound = {if bound > 0 then dr / bound else 0}, {ulpDist rHat (Float32.sqrt dH)} ulp from sqrt(device dot) (dot seq {dSeq})"
  let worstRnorm := if bound > 0 then dr / bound else 0
  -- compound expressions: the scalar part is checked above (same expression), the tensor part bitwise
  -- against the host expression with the device scalar's value
  let sDot ← valueOf h dot
  tc "(inner x y) • z + w" (fun o => (inner (CL Float32) o.x o.y) • o.z + o.w) (sDot • h.z + h.w)
    (if n == 0 then cnt 1 1 else if n < 2 ^ 14 then cnt 3 1 else cnt 4 2)
  tc "Axpy.axpy (inner x y) x y" (fun o => Axpy.axpy (inner (CL Float32) o.x o.y) o.x o.y)
    (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes; Axpy.axpy sDot h.x h.y)
    (if n == 0 then cnt 1 1 else if n < 2 ^ 14 then cnt 2 1 else cnt 3 2)
  let inv := fun (o : Ops n) => (RNorm.rnorm o.x : CL Float32)⁻¹
  let sInv ← valueOf h inv
  let rInvHost : Float32 := rHat⁻¹
  check (ulpDist sInv rInvHost ≤ 3) s!"n={n} (rnorm x)⁻¹: {ulpDist sInv rInvHost} ulp from the host inverse"
  tc "(rnorm x)⁻¹ • x" (fun o => (RNorm.rnorm o.x : CL Float32)⁻¹ • o.x) (sInv • h.x)
    (if n == 0 then cnt 3 1 else if n < 2 ^ 14 then cnt 4 1 else cnt 5 2)
  return max worstInner worstRnorm

def runSize (n : Nat) : IO Float := do
  let h := hostOps n
  elementwise n h
  reductions n h

def run : IO Unit := do
  let mut worst := 0.0
  for n in [0, 1, 31, 4096, 1000000] do
    worst := max worst (← runSize n)
  IO.println s!"EndToEnd: worst reduction error / bound over all sizes: {worst}"
  IO.println "OpenCLTests.EndToEnd: ok"

end OpenCLTests.EndToEnd
