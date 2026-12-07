/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer

/-!
# `setElem` and `pushElem`: writing a device scalar into a buffer

`CLFloat32` and `CLComplex32`, a host scalar and a pending one (from `ofElem` of a device buffer),
into an exclusive buffer object, a shared one and a host `ByteArray` view, with the exact counters
and the contents compared bitwise (NaN and -0 included) with `Buffer.set` and `Buffer.push`:

* exclusive `setElem`: 0 allocations, `n` bytes up for a host scalar and 0 for a pending one;
* shared `setElem`: 1 allocation, the original unchanged; a host view: 1 allocation and the upload;
* `pushElem` follows the growth policy of `push`, and writes into the capacity of
  `emptyWithCapacity` with no allocation.

No test launches a kernel or syncs: the counters are compared as a whole.
-/

open NumLean OpenCLTests.CLBuffer

namespace OpenCLTests.ScalarElem

/-- One scalar type: `K` its host type with `n` bytes, `S` the device scalar, and total versions
of the operations under test. -/
structure Kind (K S : Type) (n : Nat) [ByteRepr K n] [NeZero n] where
  label : String
  /-- Distinct values including the special ones. -/
  vals : Array K
  gen : Nat → K
  toDevice : K → S
  toHost : S → K
  ofElem : CLBuffer K → Nat → S
  setElem : CLBuffer K → Nat → S → CLBuffer K
  pushElem : CLBuffer K → S → CLBuffer K

def hostSet {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (b : Buffer K) (i : Nat) (v : K) :
    Buffer K :=
  if h : i < b.size then b.set i v h else b

/-- A pending scalar holding `v`: element 1 of a device buffer. Checked to be pending (a read syncs). -/
def pending {K S : Type} {n : Nat} [ByteRepr K n] [NeZero n] (k : Kind K S n) (v : K) : IO S := do
  let sb ← inside CLBuffer.ofBuffer (Buffer.ofArray #[k.gen 0, v, k.gen 1])
  let x ← inside (fun sb => k.ofElem sb 1) sb
  let (_, d) ← OpenCL.withCounters (inside k.toHost x)
  check (d.hostSyncs == 1) s!"{k.label}: the test scalar is not pending {repr d}"
  return x

/-- `setElem` of `x` (holding `v`; `bytes` = what a host scalar uploads: `n`, a pending one 0). -/
def setTest {K S : Type} {n : Nat} [ByteRepr K n] [NeZero n] (k : Kind K S n) (label : String)
    (x : S) (v : K) (xUp : Nat) : IO Unit := do
  for s in [1, 2, 1000] do
    let b := arr k.gen s 0
    for i in [0, s - 1, s / 2, 1 % s] do
      let tag := s!"{k.label} {label} size {s} setElem {i}"
      let expected := hostSet b i v
      -- exclusive: in place
      let r ← IO.mkRef (some (← inside CLBuffer.ofBuffer b))
      let ((), d) ← OpenCL.withCounters do
        r.modify fun o => o.map fun xs => k.setElem xs i x
      check (d == { bytesUp := xUp }) s!"{tag}: exclusive counters {repr d}"
      let some c ← r.get | lost
      check (c.size == s && sameElems c.toBuffer expected) s!"{tag}: exclusive result"
      -- shared: the original is used afterwards
      let xs ← inside CLBuffer.ofBuffer b
      let (c, d) ← OpenCL.withCounters (inside (fun xs => k.setElem xs i x) xs)
      check (d == { allocations := 1, bytesUp := xUp }) s!"{tag}: shared counters {repr d}"
      check (c.size == s && sameElems c.toBuffer expected) s!"{tag}: shared result"
      check (xs.size == s && sameElems xs.toBuffer b) s!"{tag}: shared setElem changed the original"
      -- host view
      let hv : CLBuffer K ← inside debugHostView b
      let (c, d) ← OpenCL.withCounters (inside (fun xs => k.setElem xs i x) hv)
      check (d == { allocations := 1, bytesUp := n * s + xUp }) s!"{tag}: host-view counters {repr d}"
      check (c.size == s && sameElems c.toBuffer expected) s!"{tag}: host-view result"
      check (sameElems hv.toBuffer b) s!"{tag}: host-view setElem changed the view"
  -- the scalar is unchanged by being written
  check (sameElems (Buffer.ofArray #[k.toHost x]) (Buffer.ofArray #[v])) s!"{k.label} {label}: setElem changed x"

/-- `pushElem`: onto an exclusive buffer (the growth policy), into the capacity of
`emptyWithCapacity`, onto a shared buffer and a host view. -/
def pushTest {K S : Type} {n : Nat} [ByteRepr K n] [NeZero n] (k : Kind K S n) (label : String)
    (x : S) (v : K) (xUp : Nat) : IO Unit := do
  let pushes := 100
  let tag := s!"{k.label} {label}"
  for s in [0, 5] do
    let start := arr k.gen s 0
    let r ← IO.mkRef (some (← inside CLBuffer.ofBuffer start))
    let ((), d) ← OpenCL.withCounters do
      for _ in [0:pushes] do
        r.modify fun o => o.map fun xs => k.pushElem xs x
    check (d == { allocations := predictAllocs s s pushes, bytesUp := xUp * pushes })
      s!"{tag} s={s}: push counters {repr d}"
    let some c ← r.get | lost
    check (c.size == s + pushes && sameElems c.toBuffer (hostPushes start (List.replicate pushes v)))
      s!"{tag} s={s}: pushes differ from Buffer.push"
  -- into `emptyWithCapacity`: no allocation until the capacity is used up
  let e ← inside (fun (c : Nat) => CLBuffer.emptyWithCapacity (K := K) c) pushes
  let r ← IO.mkRef (some e)
  let ((), d) ← OpenCL.withCounters do
    for _ in [0:pushes] do
      r.modify fun o => o.map fun xs => k.pushElem xs x
  check (d == { bytesUp := xUp * pushes }) s!"{tag}: pushes into the capacity counters {repr d}"
  let some c ← r.get | lost
  check (c.size == pushes && sameElems c.toBuffer (hostPushes (Buffer.ofArray #[]) (List.replicate pushes v)))
    s!"{tag}: pushes into the capacity differ"
  -- the next push grows to `2 * 100 + 1`; the 100 after it fit
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => k.pushElem xs x
  check (d == { allocations := 1, bytesUp := xUp }) s!"{tag}: overflowing push counters {repr d}"
  let ((), d) ← OpenCL.withCounters do
    for _ in [0:pushes] do
      r.modify fun o => o.map fun xs => k.pushElem xs x
  check (d == { bytesUp := xUp * pushes }) s!"{tag}: pushes after the overflow counters {repr d}"
  let some c ← r.get | lost
  check (c.size == 2 * pushes + 1 && sameElems c.toBuffer (hostPushes (Buffer.ofArray #[]) (List.replicate (2 * pushes + 1) v)))
    s!"{tag}: pushes across the overflow differ"
  -- shared: even with room, the original is not written
  let e ← inside (fun (c : Nat) => CLBuffer.emptyWithCapacity (K := K) c) 10
  let (p, d) ← OpenCL.withCounters (inside (fun xs => k.pushElem xs x) e)
  check (d == { allocations := 1, bytesUp := xUp }) s!"{tag}: shared push counters {repr d}"
  check (p.size == 1 && e.size == 0 && sameElems p.toBuffer (Buffer.ofArray #[v])) s!"{tag}: shared push"
  let xs ← inside CLBuffer.ofBuffer (arr k.gen 4 0)
  let (p, d) ← OpenCL.withCounters (inside (fun xs => k.pushElem xs x) xs)
  check (d == { allocations := 1, bytesUp := xUp }) s!"{tag}: shared push (4) counters {repr d}"
  check (xs.size == 4 && sameElems xs.toBuffer (arr k.gen 4 0)) s!"{tag}: shared push changed the original"
  check (sameElems p.toBuffer ((arr k.gen 4 0).push v)) s!"{tag}: shared push (4) result"
  -- host views
  for s in [0, 1, 6] do
    let b := arr k.gen s 0
    let hv : CLBuffer K ← inside debugHostView b
    let (p, d) ← OpenCL.withCounters (inside (fun xs => k.pushElem xs x) hv)
    check (d == { allocations := 1, bytesUp := n * s + xUp }) s!"{tag} s={s}: host-view push counters {repr d}"
    check (sameElems p.toBuffer (b.push v)) s!"{tag} s={s}: host-view push result"
    check (sameElems hv.toBuffer b) s!"{tag} s={s}: host-view push changed the view"

/-- Every special value, as a host scalar and as a pending one. -/
def kindTest {K S : Type} {n : Nat} [ByteRepr K n] [NeZero n] (k : Kind K S n) : IO Unit := do
  for v in k.vals do
    let host := k.toDevice v
    setTest k "host" host v n
    pushTest k "host" host v n
    let p ← pending k v
    setTest k "pending" p v 0
    pushTest k "pending" p v 0

def specials32 : Array Float32 :=
  #[0, Float32.ofBits 0x80000000, 1.5, -3.25, Float32.ofBits 0x7f800000, Float32.ofBits 0xff800000,
    Float32.ofBits 1, Float32.ofBits 0x7fc00000]

def float32Kind : Kind Float32 CLFloat32 4 where
  label := "CLFloat32"
  vals := specials32
  gen i := Float32.ofNat i * 0.5 - 3.0
  toDevice := CLFloat32.toDevice
  toHost := CLFloat32.toHost
  ofElem xs i := if h : i < xs.size then CLFloat32.ofElem xs i h else default
  setElem xs i x := if h : i < xs.size then CLFloat32.setElem xs i x h else xs
  pushElem := CLFloat32.pushElem

def complex32Kind : Kind Complex32 CLComplex32 8 where
  label := "CLComplex32"
  vals := (specials32.zip specials32.reverse).map fun (a, b) => (⟨a, b⟩ : Complex32)
  gen i := ⟨Float32.ofNat i * 0.5 - 3.0, Float32.ofNat i⟩
  toDevice := CLComplex32.toDevice
  toHost := CLComplex32.toHost
  ofElem xs i := if h : i < xs.size then CLComplex32.ofElem xs i h else default
  setElem xs i x := if h : i < xs.size then CLComplex32.setElem xs i x h else xs
  pushElem := CLComplex32.pushElem

def run : IO Unit := do
  kindTest float32Kind
  kindTest complex32Kind
  IO.println "OpenCLTests.ScalarElem: ok"

end OpenCLTests.ScalarElem
