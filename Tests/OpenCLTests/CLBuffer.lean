/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL

/-!
# `CLBuffer` tests

Round trips `Buffer Float32 → CLBuffer Float32 → Buffer Float32`, the exact counter deltas of
`ofBuffer`, `toBuffer` and `size`, and a host `ByteArray` passed where a device buffer is expected
(design rule 1); `uninit` and `replicate` for every element size class (1, 2, 4, 8, 16 bytes, a
padded product, and a 12-byte product for the byte loop), with the counters and the exclusive
in-place path of `replicateInto`; `push` and `pop`: in-place reuse when exclusive (allocation counts
against the growth policy), copy-on-write when shared, and host views; `append` and `extract`
against `Buffer.append` and `Array.extract` (edge cases, byte-exact data, counters, in-place
`append`, copy-on-write, host views); `swap` against `Buffer.swap` (exclusive, shared and host-view
buffers with exact counters, `i = j` without OpenCL calls); `emptyWithCapacity` with its counters,
and pushes and appends into the capacity without allocation, the overflow by the growth policy.
-/

open NumLean

namespace OpenCLTests.CLBuffer

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.CLBuffer: {msg}")

/-- Test hook (`c/numleanopencl_buffer.c`): returns its argument, so the result is a host
`ByteArray` where a device buffer is expected (rule 1). -/
@[extern "numleanopencl_debug_host_view"]
def debugHostView {K : Type} {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (b : @& Buffer K) :
    CLBuffer K :=
  CLBuffer.ofBuffer b

/-- `f a`, computed while the action runs: `a` passes through an `IO.Ref`, so the compiler can
neither compute `f a` before the action (outside `OpenCL.withCounters`) nor extract it as a closed
term. -/
@[noinline] def inside {α β : Type} (f : α → β) (a : α) : IO β := do
  let r ← IO.mkRef a
  return f (← r.get)

def floats (m : Nat) : Array Float32 :=
  Array.ofFn fun (i : Fin m) => Float32.ofNat i.val * 0.25 - 7.0

def bits (a : Array Float32) : Array UInt32 :=
  a.map Float32.toBits

/-- The little-endian bytes of `a` followed by `extra` trailing bytes. -/
def bytesWithTrailing (a : Array Float32) (extra : Nat) : ByteArray := Id.run do
  let mut bs := ByteArray.emptyWithCapacity (4 * a.size + extra)
  for x in a do
    let u := x.toBits
    for k in [0:4] do
      bs := bs.push (u >>> (8 * k).toUInt32).toUInt8
  for k in [0:extra] do
    bs := bs.push (k + 1).toUInt8
  return bs

/-- Upload, `size` and download of `b` (which holds the elements `a`), with the exact counters. -/
def roundTrip (label : String) (b : Buffer Float32) (a : Array Float32) : IO Unit := do
  let m := a.size
  let (x, dUp) ← OpenCL.withCounters (inside CLBuffer.ofBuffer b)
  check (dUp == { bytesUp := 4 * m, allocations := if m > 0 then 1 else 0 })
    s!"{label}: ofBuffer counters {repr dUp}"
  let (s, dSize) ← OpenCL.withCounters (inside CLBuffer.size x)
  check (s == m) s!"{label}: size {s}, expected {m}"
  check (dSize == {}) s!"{label}: size counters {repr dSize}"
  let (b', dDown) ← OpenCL.withCounters (inside CLBuffer.toBuffer x)
  check (dDown == { hostSyncs := if m > 0 then 1 else 0, bytesDown := 4 * m })
    s!"{label}: toBuffer counters {repr dDown}"
  check (b'.size == m) s!"{label}: toBuffer size {b'.size}, expected {m}"
  check (bits b'.toArray == bits a) s!"{label}: round trip changed the elements"
  -- a second download of the same buffer gives the same elements and syncs again
  let (b'', dDown2) ← OpenCL.withCounters (inside CLBuffer.toBuffer x)
  check (dDown2 == dDown) s!"{label}: second toBuffer counters {repr dDown2}"
  check (bits b''.toArray == bits a) s!"{label}: second download changed the elements"

/-- A host `ByteArray` where a buffer is expected: `size` and `toBuffer` agree with the host
buffer and touch no counter. -/
def hostView (label : String) (b : Buffer Float32) : IO Unit := do
  let v ← inside debugHostView b
  let (s, dSize) ← OpenCL.withCounters (inside CLBuffer.size v)
  check (s == b.size) s!"{label}: host view size {s}, expected {b.size}"
  check (dSize == {}) s!"{label}: host view size counters {repr dSize}"
  let (b', dDown) ← OpenCL.withCounters (inside CLBuffer.toBuffer v)
  check (dDown == {}) s!"{label}: host view toBuffer counters {repr dDown}"
  check (b'.size == b.size) s!"{label}: host view toBuffer size {b'.size}, expected {b.size}"
  check (bits b'.toArray == bits b.toArray) s!"{label}: host view toBuffer changed the elements"

/-- The bytes of one element as written by `ByteRepr` (padding is zero). -/
def elemBytes {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (x : K) : Array UInt8 :=
  (ByteRepr.write (ByteArray.mk (Array.replicate n 0)) 0 x (by simp [ByteArray.size])).data

/-- Same size and same element bytes. -/
def sameElems {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (a b : Buffer K) : Bool :=
  a.size == b.size && Id.run do
    let mut ok := true
    for i in [0:a.size] do
      if h : i < a.size then
        if h' : i < b.size then
          if elemBytes (a.get i h) != elemBytes (b.get i h') then ok := false
    return ok

/-- `replicate m x`: the elements, and exactly 1 allocation and 1 launch, no sync, no bytes up
(none of the first two for `m = 0`). -/
def replicateTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (x : K)
    (m : Nat) : IO Unit := do
  let (c, d) ← OpenCL.withCounters (inside (fun (p : Nat × K) => CLBuffer.replicate p.1 p.2) (m, x))
  let k := if m > 0 then 1 else 0
  check (d == { allocations := k, kernelLaunches := k })
    s!"{label} m={m}: replicate counters {repr d}"
  check (c.size == m) s!"{label} m={m}: size {c.size}"
  check (sameElems c.toBuffer (Buffer.replicate m x))
    s!"{label} m={m}: replicate differs from Buffer.replicate"

/-- `replicateInto`: on an exclusive `uninit` buffer no allocation; on a shared one and on a host
view a new buffer (1 allocation); always one launch (none for `m = 0`) and no sync. -/
def replicateIntoTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (x : K)
    (m : Nat) : IO Unit := do
  let pat : Buffer K := Buffer.replicate 1 x
  have hpat : pat.size = 1 := by simp [pat]
  let expected := Buffer.replicate m x
  let k := if m > 0 then 1 else 0
  -- exclusive: the buffer is taken out of the reference, so the call owns the only reference
  let (xs, dU) ← OpenCL.withCounters (inside (fun (m : Nat) => CLBuffer.uninit (n := n) m) m)
  check (dU == { allocations := k }) s!"{label} m={m}: uninit counters {repr dU}"
  check (xs.size == m) s!"{label} m={m}: uninit size {xs.size}"
  let r ← IO.mkRef (some xs)
  let (c?, d) ← OpenCL.withCounters do
    r.modifyGet fun o => (o.map fun xs => CLBuffer.replicateInto xs pat hpat, none)
  let some c := c? | throw (IO.userError "OpenCLTests.CLBuffer: the buffer was lost")
  check (d == { kernelLaunches := k }) s!"{label} m={m}: exclusive replicateInto counters {repr d}"
  check (sameElems c.toBuffer expected) s!"{label} m={m}: exclusive replicateInto differs"
  -- shared: a second reference to the uninit buffer exists
  let ys := CLBuffer.uninit (n := n) m
  let (c, d) ← OpenCL.withCounters (inside (fun xs => CLBuffer.replicateInto xs pat hpat) ys)
  check (d == { allocations := k, kernelLaunches := k })
    s!"{label} m={m}: shared replicateInto counters {repr d}"
  check (ys.size == m) s!"{label} m={m}: the shared buffer changed size"
  check (sameElems c.toBuffer expected) s!"{label} m={m}: shared replicateInto differs"
  -- host view of an uninitialised buffer (rule 1)
  let hv : CLBuffer (Uninitialized n) ← inside debugHostView (Buffer.uninit (n := n) m)
  let (c, d) ← OpenCL.withCounters (inside (fun xs => CLBuffer.replicateInto xs pat hpat) hv)
  check (d == { allocations := k, kernelLaunches := k })
    s!"{label} m={m}: host-view replicateInto counters {repr d}"
  check (sameElems c.toBuffer expected) s!"{label} m={m}: host-view replicateInto differs"

def replicateAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (x : K) :
    IO Unit := do
  for m in [0, 1, 1000, 1000003] do
    replicateTest label x m
  for m in [0, 1, 1000] do
    replicateIntoTest label x m

def nanF32 : Float32 := Float32.ofBits 0x7FC01234
def negZeroF32 : Float32 := Float32.ofBits 0x80000000

def runReplicate : IO Unit := do
  replicateAll "UInt8 (1)" (0xA5 : UInt8)
  replicateAll "UInt16 (2)" (0xBEEF : UInt16)
  replicateAll "Float32 (4)" (-2.5 : Float32)
  replicateAll "Float32 NaN" nanF32
  replicateAll "Float32 -0" negZeroF32
  replicateAll "Float (8)" (3.25 : Float)
  replicateAll "Float32 × Int8 (8, padded)" ((1.5 : Float32), (-7 : Int8))
  replicateAll "Complex64 (16)" (⟨1.5, -2.0⟩ : Complex64)
  replicateAll "Float32 × Float32 × Float32 (12, byte loop)" ((1.0 : Float32), (-2.0 : Float32), (3.5 : Float32))
  -- NaN and -0 keep their bits
  let c := CLBuffer.replicate 3 nanF32
  check (c.toBuffer.toArray.all (·.toBits == nanF32.toBits)) "NaN changed"
  let c := CLBuffer.replicate 3 negZeroF32
  check (c.toBuffer.toArray.all (·.toBits == 0x80000000)) "-0 changed"

/-- The allocations of `pushes` pushes onto an exclusive buffer of `count` elements and capacity
`cap` elements, by the growth policy: a push with no room allocates `2 * count + 1` elements. -/
def predictAllocs (count cap pushes : Nat) : Nat := Id.run do
  let mut count := count
  let mut cap := cap
  let mut allocs := 0
  for _ in [0:pushes] do
    if count == cap then
      allocs := allocs + 1
      cap := 2 * count + 1
    count := count + 1
  return allocs

def hostPushes {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (b : Buffer K) (xs : List K) :
    Buffer K :=
  xs.foldl (fun b x => b.push x) b

def hostPops {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (b : Buffer K) (k : Nat) : Buffer K :=
  (List.range k).foldl (fun b _ => b.pop) b

/-- `pushes` pushes onto an exclusive buffer (kept in an `IO.Ref` and updated with `modify`, so each
call owns the only reference): the elements, the allocations predicted by the growth policy, and
`n` bytes up per push, no launch and no sync. -/
def pushTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  for s in [0, 5] do
    let pushes := 1000
    let start : Buffer K := Buffer.ofArray ((Array.range s).map mk)
    let r ← IO.mkRef (some (CLBuffer.ofBuffer start))
    let ((), d) ← OpenCL.withCounters do
      for i in [0:pushes] do
        r.modify fun o => o.map fun xs => xs.push (mk (s + i))
    check (d == { allocations := predictAllocs s s pushes, bytesUp := n * pushes })
      s!"{label} s={s}: push counters {repr d}, expected {predictAllocs s s pushes} allocations"
    let some xs ← r.get | throw (IO.userError "OpenCLTests.CLBuffer: the buffer was lost")
    check (xs.size == s + pushes) s!"{label} s={s}: size {xs.size}"
    check (sameElems xs.toBuffer (hostPushes start ((List.range pushes).map fun i => mk (s + i))))
      s!"{label} s={s}: pushes differ from Buffer.push"

/-- `pop` on an exclusive buffer: no allocation, no command; pushing afterwards reuses the room. -/
def popTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  let start : Buffer K := Buffer.ofArray ((Array.range 1000).map mk)
  let r ← IO.mkRef (some (CLBuffer.ofBuffer start))
  let ((), d) ← OpenCL.withCounters do
    for _ in [0:10] do
      r.modify fun o => o.map fun xs => xs.pop
  check (d == {}) s!"{label}: exclusive pop counters {repr d}"
  let some xs ← r.get | throw (IO.userError "OpenCLTests.CLBuffer: the buffer was lost")
  check (sameElems xs.toBuffer (hostPops start 10)) s!"{label}: pops differ from Buffer.pop"
  -- the room freed by `pop` is reused by `push`
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.push (mk 7)
  check (d == { bytesUp := n }) s!"{label}: push after pop counters {repr d}"
  let some xs ← r.get | throw (IO.userError "OpenCLTests.CLBuffer: the buffer was lost")
  check (sameElems xs.toBuffer ((hostPops start 10).push (mk 7))) s!"{label}: push after pop differs"
  -- down to empty and one pop further: still empty
  let ((), d) ← OpenCL.withCounters do
    for _ in [0:995] do
      r.modify fun o => o.map fun xs => xs.pop
  check (d == {}) s!"{label}: pops to empty counters {repr d}"
  let some xs ← r.get | throw (IO.userError "OpenCLTests.CLBuffer: the buffer was lost")
  check (xs.size == 0) s!"{label}: popped to size {xs.size}"
  check (sameElems xs.toBuffer (hostPops start 1005)) s!"{label}: pops to empty differ"

/-- Copy-on-write: `push` and `pop` of a shared buffer allocate a new one and leave the original
unchanged, also when the original has room. -/
def sharedTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  -- four pushes from empty leave capacity 7: room for three more
  let r ← IO.mkRef (some (CLBuffer.ofBuffer (Buffer.ofArray (#[] : Array K))))
  for i in [0:4] do
    r.modify fun o => o.map fun xs => xs.push (mk i)
  let some xs ← r.get | throw (IO.userError "OpenCLTests.CLBuffer: the buffer was lost")
  let orig : Buffer K := Buffer.ofArray ((Array.range 4).map mk)
  let (ys, d) ← OpenCL.withCounters (inside (fun xs => xs.push (mk 40)) xs)
  check (d == { allocations := 1, bytesUp := n }) s!"{label}: shared push counters {repr d}"
  let (zs, _) ← OpenCL.withCounters (inside (fun xs => xs.push (mk 41)) xs)
  check (xs.size == 4 && sameElems xs.toBuffer orig) s!"{label}: shared push changed the original"
  check (sameElems ys.toBuffer (orig.push (mk 40))) s!"{label}: shared push result"
  check (sameElems zs.toBuffer (orig.push (mk 41))) s!"{label}: second shared push result"
  let (ps, d) ← OpenCL.withCounters (inside CLBuffer.pop xs)
  check (d == { allocations := 1 }) s!"{label}: shared pop counters {repr d}"
  check (xs.size == 4 && sameElems xs.toBuffer orig) s!"{label}: shared pop changed the original"
  check (sameElems ps.toBuffer orig.pop) s!"{label}: shared pop result"
  -- the results are independent buffers: popping the result of a shared pop leaves xs intact
  let ps' := ps.pop
  check (sameElems ps'.toBuffer orig.pop.pop) s!"{label}: pop of a pop"
  check (sameElems xs.toBuffer orig) s!"{label}: pop of a pop changed the original"
  -- a shared buffer of one element pops to an empty buffer without allocating
  let one := CLBuffer.ofBuffer (Buffer.ofArray #[mk 0])
  let (e, d) ← OpenCL.withCounters (inside CLBuffer.pop one)
  check (d == {} && e.size == 0 && one.size == 1) s!"{label}: shared pop to empty {repr d}"

/-- `push` and `pop` on a host `ByteArray` (rule 1). -/
def hostViewPushPop {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  for s in [0, 1, 6] do
    let b : Buffer K := Buffer.ofArray ((Array.range s).map mk)
    let v : CLBuffer K ← inside debugHostView b
    let (p, d) ← OpenCL.withCounters (inside (fun v => v.push (mk 99)) v)
    check (d.hostSyncs == 0 && d.kernelLaunches == 0 && d.bytesUp == n * (s + 1))
      s!"{label} s={s}: host-view push counters {repr d}"
    check (sameElems p.toBuffer (b.push (mk 99))) s!"{label} s={s}: host-view push result"
    let (q, d) ← OpenCL.withCounters (inside CLBuffer.pop v)
    check (d.hostSyncs == 0 && d.kernelLaunches == 0 && d.bytesUp == n * (s - 1))
      s!"{label} s={s}: host-view pop counters {repr d}"
    check (sameElems q.toBuffer b.pop) s!"{label} s={s}: host-view pop result"
    check (sameElems v.toBuffer b) s!"{label} s={s}: the host view changed"

def pushPopAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  pushTest label mk
  popTest label mk
  sharedTest label mk
  hostViewPushPop label mk

def runPushPop : IO Unit := do
  pushPopAll "Float32 (4)" fun i => Float32.ofNat i * 0.5 - 3.0
  pushPopAll "Float32 × Int8 (8, padded)" fun i => (Float32.ofNat i, (Int8.ofNat i))
  pushPopAll "Complex64 (16)" fun i => (⟨Float.ofNat i, 1.5⟩ : Complex64)
  pushPopAll "UInt8 (1)" fun i => i.toUInt8
  -- NaN and -0 survive a push
  let nanBits := nanF32.toBits
  let r ← IO.mkRef (some (CLBuffer.ofBuffer (Buffer.ofArray #[(1.0 : Float32)])))
  r.modify fun o => o.map fun xs => (xs.push nanF32).push negZeroF32
  let some xs ← r.get | throw (IO.userError "OpenCLTests.CLBuffer: the buffer was lost")
  check (xs.toBuffer.toArray.map Float32.toBits == #[(1.0 : Float32).toBits, nanBits, 0x80000000])
    "NaN or -0 changed by push"

def arr {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (mk : Nat → K) (size off : Nat) : Buffer K :=
  Buffer.ofArray ((Array.range size).map fun i => mk (off + i))

def lost : IO Unit := throw (IO.userError "OpenCLTests.CLBuffer: the buffer was lost")

/-- `append` on every combination of device and host-view operands: the result, no sync, and the
inputs unchanged (the operands stay in use afterwards, so `xs` is shared). -/
def appendTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  for (a, b) in [(0, 0), (0, 5), (5, 0), (1, 1), (5, 7), (1000, 1000), (3, 1)] do
    let xb := arr mk a 0
    let yb := arr mk b 100
    let expected := xb.append yb
    for hx in [false, true] do
      for hy in [false, true] do
        let xs : CLBuffer K ← if hx then inside debugHostView xb else inside CLBuffer.ofBuffer xb
        let ys : CLBuffer K ← if hy then inside debugHostView yb else inside CLBuffer.ofBuffer yb
        let tag := s!"{label} {a}+{b} hostX={hx} hostY={hy}"
        let (c, d) ← OpenCL.withCounters (inside (fun p : CLBuffer K × CLBuffer K => p.1.append p.2) (xs, ys))
        check (d.hostSyncs == 0 && d.kernelLaunches == 0) s!"{tag}: append counters {repr d}"
        if a == 0 || b == 0 then
          check (d == {}) s!"{tag}: an empty operand made OpenCL calls {repr d}"
        else
          check (d.allocations == 1) s!"{tag}: append counters {repr d}"
        check (c.size == a + b) s!"{tag}: size {c.size}"
        check (sameElems c.toBuffer expected) s!"{tag}: append differs from Buffer.append"
        check (xs.size == a && sameElems xs.toBuffer xb) s!"{tag}: append changed xs"
        check (ys.size == b && sameElems ys.toBuffer yb) s!"{tag}: append changed ys"
  -- `append xs xs`
  for a in [0, 1, 6, 1000] do
    let xb := arr mk a 0
    let xs := CLBuffer.ofBuffer xb
    let (c, d) ← OpenCL.withCounters (inside (fun xs => xs.append xs) xs)
    check (d.hostSyncs == 0 && d.kernelLaunches == 0 && d.allocations == (if a == 0 then 0 else 1))
      s!"{label}: append xs xs ({a}) counters {repr d}"
    check (sameElems c.toBuffer (xb.append xb)) s!"{label}: append xs xs ({a}) result"
    check (sameElems xs.toBuffer xb) s!"{label}: append xs xs ({a}) changed xs"

/-- `append` into an exclusive buffer with spare capacity (made by `push`) is in place. -/
def appendInPlaceTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String)
    (mk : Nat → K) : IO Unit := do
  -- five pushes from empty: capacity 7
  let r ← IO.mkRef (some (CLBuffer.ofBuffer (Buffer.ofArray (#[] : Array K))))
  for i in [0:5] do
    r.modify fun o => o.map fun xs => xs.push (mk i)
  let mut expected := arr mk 5 0
  -- a device operand fits: 0 allocations, nothing else
  let yb := arr mk 2 100
  let ys := CLBuffer.ofBuffer yb
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.append ys
  check (d == {}) s!"{label}: in-place append counters {repr d}"
  expected := expected.append yb
  let some xs ← r.get | lost
  check (xs.size == 7 && sameElems xs.toBuffer expected) s!"{label}: in-place append result"
  check (sameElems ys.toBuffer yb) s!"{label}: in-place append changed ys"
  -- the capacity is 7: one more element does not fit and allocates `max total (2 * 7 + 1)`
  let zb := arr mk 1 200
  let zs ← inside debugHostView zb
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.append zs
  check (d == { allocations := 1, bytesUp := n }) s!"{label}: overflowing append counters {repr d}"
  expected := expected.append zb
  let some xs ← r.get | lost
  check (xs.size == 8 && sameElems xs.toBuffer expected) s!"{label}: overflowing append result"
  -- the new capacity is 15: seven more fit in place, from a host view (bytes up, no allocation)
  let wb := arr mk 7 300
  let ws ← inside debugHostView wb
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.append ws
  check (d == { bytesUp := 7 * n }) s!"{label}: host-view in-place append counters {repr d}"
  expected := expected.append wb
  let some xs ← r.get | lost
  check (xs.size == 15 && sameElems xs.toBuffer expected) s!"{label}: host-view in-place append result"
  -- a shared buffer with room is not written: the append allocates and the original is unchanged
  let r2 ← IO.mkRef (some (CLBuffer.ofBuffer (Buffer.ofArray (#[] : Array K))))
  for i in [0:5] do
    r2.modify fun o => o.map fun xs => xs.push (mk i)
  let some x5 ← r2.get | lost
  let (c, d) ← OpenCL.withCounters (inside (fun xs => xs.append ys) x5)
  check (d == { allocations := 1 }) s!"{label}: shared append counters {repr d}"
  check (sameElems c.toBuffer ((arr mk 5 0).append yb)) s!"{label}: shared append result"
  check (x5.size == 5 && sameElems x5.toBuffer (arr mk 5 0)) s!"{label}: shared append changed xs"

/-- `extract` against `Array.extract`: edge cases, counters, and a host view. -/
def extractTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  let big := 2 ^ 70
  for m in [0, 1, 10, 1000] do
    let b := arr mk m 0
    let xs := CLBuffer.ofBuffer b
    let hv : CLBuffer K ← inside debugHostView b
    let cases : List (Nat × Nat) :=
      [(0, m), (0, 0), (m, m), (1, m), (m / 2, m / 2 + 3), (7, 3), (0, m + 100), (m + 1, m + 5),
       (3, 5), (0, big), (big, big + 1), (2, big)]
    for (s, e) in cases do
      let tag := s!"{label} size {m} extract {s} {e}"
      let expected := Buffer.ofArray (b.toArray.extract s e)
      for host in [false, true] do
        let src := if host then hv else xs
        let (c, d) ← OpenCL.withCounters (inside (fun p : CLBuffer K × Nat × Nat => p.1.extract p.2.1 p.2.2) (src, s, e))
        let len := min e m - s
        check (d.hostSyncs == 0 && d.kernelLaunches == 0) s!"{tag}: counters {repr d}"
        check (d.allocations == (if len == 0 then 0 else 1)) s!"{tag} host={host}: allocations {repr d}"
        check (c.size == len) s!"{tag}: size {c.size}, expected {len}"
        check (sameElems c.toBuffer expected) s!"{tag} host={host}: extract differs from Array.extract"
      check (xs.size == m && sameElems xs.toBuffer b) s!"{tag}: extract changed its source"

def copyAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  appendTest label mk
  appendInPlaceTest label mk
  extractTest label mk

/-- `Buffer.swap` when both indices are in range, else the buffer. -/
def hostSwap {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (b : Buffer K) (i j : Nat) : Buffer K :=
  if h : i < b.size ∧ j < b.size then b.swap i j h.1 h.2 else b

/-- `CLBuffer.swap` when both indices are in range, else the buffer. -/
def deviceSwap {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (xs : CLBuffer K) (i j : Nat) :
    CLBuffer K :=
  if h : i < xs.size ∧ j < xs.size then xs.swap i j h.1 h.2 else xs

/-- `swap` on an exclusive buffer object (1 allocation for the temporary, nothing else; none for
`i = j`), a shared one (2 allocations, the original unchanged) and a host view (2 allocations and
`size * n` bytes up, the view unchanged), against `Buffer.swap`. -/
def swapTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  for s in [1, 2, 1000] do
    let b := arr mk s 0
    let pairs : List (Nat × Nat) :=
      [(0, 0), (s - 1, s - 1), (s / 2, s / 2), (0, s - 1), (s - 1, 0), (0, 1 % s), (s / 3, s - 1 - s / 3)]
    for (i, j) in pairs do
      let tag := s!"{label} size {s} swap {i} {j}"
      let expected := hostSwap b i j
      let same := i == j
      -- exclusive
      -- (`inside` keeps the compiler from sharing this object with `xs` below)
      let r ← IO.mkRef (some (← inside CLBuffer.ofBuffer b))
      let ((), d) ← OpenCL.withCounters do
        r.modify fun o => o.map fun xs => deviceSwap xs i j
      check (d == { allocations := if same then 0 else 1 }) s!"{tag}: exclusive counters {repr d}"
      let some c ← r.get | lost
      check (c.size == s && sameElems c.toBuffer expected) s!"{tag}: exclusive result"
      -- shared: `xs` is used afterwards
      let xs := CLBuffer.ofBuffer b
      let (c, d) ← OpenCL.withCounters (inside (fun xs => deviceSwap xs i j) xs)
      check (d == { allocations := if same then 0 else 2 }) s!"{tag}: shared counters {repr d}"
      check (c.size == s && sameElems c.toBuffer expected) s!"{tag}: shared result"
      check (xs.size == s && sameElems xs.toBuffer b) s!"{tag}: shared swap changed the original"
      -- host view
      let v : CLBuffer K ← inside debugHostView b
      let (c, d) ← OpenCL.withCounters (inside (fun xs => deviceSwap xs i j) v)
      check (d == (if same then {} else { allocations := 2, bytesUp := n * s }))
        s!"{tag}: host-view counters {repr d}"
      check (c.size == s && sameElems c.toBuffer expected) s!"{tag}: host-view result"
      check (sameElems v.toBuffer b) s!"{tag}: host-view swap changed the view"
  -- a run of swaps on one exclusive buffer, each with the same counters; the result is a
  -- permutation computed on the host
  let b := arr mk 1000 0
  let r ← IO.mkRef (some (← inside CLBuffer.ofBuffer b))
  let steps := 200
  let ((), d) ← OpenCL.withCounters do
    for t in [0:steps] do
      r.modify fun o => o.map fun xs => deviceSwap xs (t * 7 % 1000) (t * 13 % 1000)
  let distinct := (List.range steps).filter fun t => t * 7 % 1000 != t * 13 % 1000
  check (d == { allocations := distinct.length }) s!"{label}: swap run counters {repr d}"
  let some c ← r.get | lost
  let expected := (List.range steps).foldl (fun b t => hostSwap b (t * 7 % 1000) (t * 13 % 1000)) b
  check (sameElems c.toBuffer expected) s!"{label}: swap run result"

/-- `emptyWithCapacity`: 0 and 1000 with their counters; 1000 pushes with no allocation; an
overflowing push by the growth policy `2 * size + 1`; an append that fits with no allocation (a
device operand: nothing at all; a host view: bytes up); the overflowing append; a shared buffer
with capacity is never written; a capacity that cannot be allocated gives the empty buffer. -/
def emptyCapTest {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  let hostEmpty : Buffer K := Buffer.emptyWithCapacity 0
  -- capacity 0: the empty object, no OpenCL call
  let (e0, d) ← OpenCL.withCounters (inside (fun (c : Nat) => CLBuffer.emptyWithCapacity (K := K) c) 0)
  check (d == {} && e0.size == 0) s!"{label}: emptyWithCapacity 0 counters {repr d}"
  check (e0.toBuffer.size == 0) s!"{label}: emptyWithCapacity 0 contents"
  -- capacity 1000: one allocation, nothing written
  let (e, d) ← OpenCL.withCounters (inside (fun (c : Nat) => CLBuffer.emptyWithCapacity (K := K) c) 1000)
  check (d == { allocations := 1 } && e.size == 0) s!"{label}: emptyWithCapacity 1000 counters {repr d}"
  check (e.toBuffer.size == 0) s!"{label}: emptyWithCapacity 1000 contents"
  -- 1000 pushes into it: no allocation
  let r ← IO.mkRef (some e)
  let ((), d) ← OpenCL.withCounters do
    for i in [0:1000] do
      r.modify fun o => o.map fun xs => xs.push (mk i)
  check (d == { bytesUp := n * 1000 }) s!"{label}: pushes into the capacity counters {repr d}"
  check (predictAllocs 0 1000 1000 == 0) s!"{label}: test model"
  let some xs ← r.get | lost
  let pushed := hostPushes hostEmpty ((List.range 1000).map mk)
  check (xs.size == 1000 && sameElems xs.toBuffer pushed) s!"{label}: pushes into the capacity differ"
  -- the 1001st push overflows: `2 * 1000 + 1` elements, one allocation
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.push (mk 1000)
  check (d == { allocations := 1, bytesUp := n }) s!"{label}: overflowing push counters {repr d}"
  -- the new capacity is 2001: 1000 more pushes fit, the next one allocates again
  let ((), d) ← OpenCL.withCounters do
    for i in [0:1000] do
      r.modify fun o => o.map fun xs => xs.push (mk (1001 + i))
  check (d == { bytesUp := n * 1000 }) s!"{label}: pushes after the overflow counters {repr d}"
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.push (mk 2001)
  check (d == { allocations := 1, bytesUp := n }) s!"{label}: second overflow counters {repr d}"
  check (predictAllocs 0 1000 2002 == 2) s!"{label}: test model of the growth policy"
  let some xs ← r.get | lost
  check (xs.size == 2002 && sameElems xs.toBuffer (hostPushes hostEmpty ((List.range 2002).map mk)))
    s!"{label}: pushes across the overflow differ"
  -- append: a device operand that fits is copied behind it, nothing else happens
  let (e, _) ← OpenCL.withCounters (inside (fun (c : Nat) => CLBuffer.emptyWithCapacity (K := K) c) 1000)
  let r ← IO.mkRef (some e)
  let yb := arr mk 700 0
  let ys := CLBuffer.ofBuffer yb
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.append ys
  check (d == {}) s!"{label}: append into an empty buffer with capacity counters {repr d}"
  let some xs ← r.get | lost
  check (xs.size == 700 && sameElems xs.toBuffer yb) s!"{label}: append into the capacity result"
  check (ys.size == 700 && sameElems ys.toBuffer yb) s!"{label}: append changed ys"
  -- a host view that fits: bytes up, no allocation
  let wb := arr mk 300 700
  let ws ← inside debugHostView wb
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.append ws
  check (d == { bytesUp := n * 300 }) s!"{label}: host-view append into the capacity counters {repr d}"
  let some xs ← r.get | lost
  check (xs.size == 1000 && sameElems xs.toBuffer (yb.append wb)) s!"{label}: host-view append result"
  -- one more element overflows: `max 1001 (2 * 1000 + 1)` elements
  let zb := arr mk 1 5000
  let zs := CLBuffer.ofBuffer zb
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.append zs
  check (d == { allocations := 1 }) s!"{label}: overflowing append counters {repr d}"
  let some xs ← r.get | lost
  check (xs.size == 1001 && sameElems xs.toBuffer ((yb.append wb).append zb))
    s!"{label}: overflowing append result"
  -- a first append that is larger than the capacity: the second operand is returned, no OpenCL call
  let (e, _) ← OpenCL.withCounters (inside (fun (c : Nat) => CLBuffer.emptyWithCapacity (K := K) c) 4)
  let r ← IO.mkRef (some e)
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.append ys
  check (d == {}) s!"{label}: append larger than the capacity counters {repr d}"
  let some xs ← r.get | lost
  check (xs.size == 700 && sameElems xs.toBuffer yb) s!"{label}: append larger than the capacity result"
  -- shared: never written
  let (e, _) ← OpenCL.withCounters (inside (fun (c : Nat) => CLBuffer.emptyWithCapacity (K := K) c) 10)
  let (p, d) ← OpenCL.withCounters (inside (fun xs => xs.push (mk 3)) e)
  check (d == { allocations := 1, bytesUp := n }) s!"{label}: push onto a shared empty buffer counters {repr d}"
  check (p.size == 1 && e.size == 0) s!"{label}: shared push into the capacity changed the original"
  let (p, d) ← OpenCL.withCounters (inside (fun xs => xs.append ys) e)
  check (d == {} && p.size == 700 && e.size == 0) s!"{label}: shared append counters {repr d}"
  -- an empty buffer made by `pop` has capacity too, and `append` uses it
  let r ← IO.mkRef (some (CLBuffer.ofBuffer (arr mk 5 0)))
  r.modify fun o => o.map fun xs => (((xs.pop).pop).pop).pop.pop
  let wb := arr mk 4 50
  let ws := CLBuffer.ofBuffer wb
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => xs.append ws
  check (d == {}) s!"{label}: append into a popped empty buffer counters {repr d}"
  let some xs ← r.get | lost
  check (xs.size == 4 && sameElems xs.toBuffer wb) s!"{label}: append into a popped empty buffer result"
  -- a capacity that is not a scalar, or cannot be allocated: the empty buffer, no panic
  for c in [2 ^ 70, 2 ^ 50] do
    let (e, d) ← OpenCL.withCounters (inside (fun (c : Nat) => CLBuffer.emptyWithCapacity (K := K) c) c)
    check (d == {} && e.size == 0) s!"{label}: emptyWithCapacity {c} counters {repr d}"
    let p ← inside (fun xs => xs.push (mk 1)) e
    check (p.size == 1 && sameElems p.toBuffer (Buffer.ofArray #[mk 1])) s!"{label}: push onto the capacity-less buffer"

def swapCapAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  swapTest label mk
  emptyCapTest label mk

def runCopy : IO Unit := do
  copyAll "Float32 (4)" fun i => Float32.ofNat i * 0.5 - 3.0
  copyAll "Float32 × Int8 (8, padded)" fun i => (Float32.ofNat i, (Int8.ofNat i))
  copyAll "Complex32 (8)" fun i => (⟨Float32.ofNat i, Float32.ofNat i + 0.25⟩ : Complex32)
  copyAll "UInt8 (1)" fun i => i.toUInt8
  swapCapAll "Float32 (4)" fun i => Float32.ofNat i * 0.5 - 3.0
  swapCapAll "Float32 × Int8 (8, padded)" fun i => (Float32.ofNat i, (Int8.ofNat i))
  swapCapAll "Complex64 (16)" fun i => (⟨Float.ofNat i, 1.5⟩ : Complex64)
  swapCapAll "UInt8 (1)" fun i => i.toUInt8

def run : IO Unit := do
  for m in [0, 1, 1000] do
    let a := floats m
    roundTrip s!"size {m}" (Buffer.ofArray a) a
    -- trailing bytes are not elements and are not uploaded
    roundTrip s!"size {m} + 3 bytes" (Buffer.ofByteArray (bytesWithTrailing a 3)) a
    hostView s!"size {m}" (Buffer.ofArray a)
    hostView s!"size {m} + 3 bytes" (Buffer.ofByteArray (bytesWithTrailing a 3))
  runReplicate
  runPushPop
  runCopy
  IO.println "OpenCLTests.CLBuffer: ok"

end OpenCLTests.CLBuffer
