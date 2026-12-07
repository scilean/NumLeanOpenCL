/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil

/-!
# Helpers of the device tests of the library kernels (`KernelReduce`, `KernelGemm`, `KernelGemv`, `KernelBlas`, `KernelRing`)

What these tests need besides `KernelUtil.lean`: tensors moved to the device outside the counted region (`up`,
`zd`), the scalars of a device tensor (`down`), a function of device tensors run with the counters while its
arguments are held by the call alone (`counted`, `counted2`), and the assertion on the counters of launches
through the instance (`checkCounts`).
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelOpsUtil

/-- `f a b`, computed when the action runs, with `a` and `b` held by nothing else (the arguments of an unknown
function are owned, and the pair is taken apart before the call). -/
@[noinline] def inside2 {α β γ : Type} (f : α → β → γ) (a : α) (b : β) : IO γ := do
  let r ← IO.mkRef (some (a, b))
  let c ← r.modifyGet fun o =>
    match o with
    | some (a, b) => (some (f a b), none)
    | none => (none, none)
  match c with
  | some c => return c
  | none => throw (IO.userError "OpenCLTests.Kernel: lost")

/-- A function of one device tensor, run with the counters. The argument is held by the call alone. -/
def counted {α β : Type} (f : α → β) (a : α) : IO (β × OpenCL.Counters) := do
  let c0 ← OpenCL.counters
  let b ← inside f a
  return (b, (← OpenCL.counters) - c0)

/-- A function of two device tensors, run with the counters. The arguments are held by the call alone. -/
def counted2 {α β γ : Type} (f : α → β → γ) (a : α) (b : β) : IO (γ × OpenCL.Counters) := do
  let c0 ← OpenCL.counters
  let c ← inside2 f a b
  return (c, (← OpenCL.counters) - c0)

/-- The counters of `launches` launches through the instance: no sync, no upload, and (`strict`) `allocs`
allocations: `0` for launches that hold the buffers of their outputs alone and store into them, one for every
launch into a fresh output (`Kernel.runNew`: the compiled `sumPartials`, … ignore the tensor of zeros they are
given and make their output; the `…ByLanes` operations of `Ops` take none). -/
def checkCounts (strict : Bool) (tag : String) (c : OpenCL.Counters) (launches : Nat) (allocs : Nat := 0) : IO Unit :=
  check (c.kernelLaunches == launches && c.hostSyncs == 0 && c.bytesUp == 0 && (!strict || c.allocations == allocs))
    s!"{tag}: {c.kernelLaunches} launches, {c.hostSyncs} syncs, {c.bytesUp} bytes up, {c.allocations} allocations, \
      expected {launches}, 0, 0, {allocs}"

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]

/-- A host tensor of zeros. -/
def zeros (K : Type) {e : Nat} [ByteRepr K e] [NeZero e] [HasDefaultFlatRepr K (Buffer K)] [TestReal K] (n : Nat) :
    Tensor K (Fin n) :=
  vec n fun _ => TestReal.ofFloat 0

/-- A host tensor moved to the device when the action runs (so that the upload is not counted with a launch). -/
def up {n : Nat} (t : Tensor K (Fin n)) : IO (Tensor KCL (Fin n)) := inside (fun t => Tensor.ofHost t) t

/-- Zeros on the device. -/
def zd (n : Nat) : IO (Tensor KCL (Fin n)) := up (zeros K n)


/-- The scalars of a device tensor, downloaded. -/
def down {n : Nat} (t : Tensor KCL (Fin n)) : Array K := (Tensor.toHost t : Tensor K (Fin n)).data.toArray

/-- A host tensor of small integers (the arithmetic of the tests on them is exact). -/
def ivec (n a b m : Nat) (c : Float) : Tensor K (Fin n) :=
  vec n fun i => TestReal.ofFloat (Float.ofNat ((i * a + b) % m) - c)

end

end OpenCLTests.KernelOpsUtil
