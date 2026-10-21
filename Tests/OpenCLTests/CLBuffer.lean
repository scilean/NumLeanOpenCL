import NumLean.Data.Buffer
import NumLeanOpenCL

/-!
# `CLBuffer` tests

Round trips `Buffer Float32 → CLBuffer Float32 → Buffer Float32`, the exact counter deltas of
`ofBuffer`, `toBuffer` and `size`, and a host `ByteArray` passed where a device buffer is expected
(plan rule 1).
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

def run : IO Unit := do
  for m in [0, 1, 1000] do
    let a := floats m
    roundTrip s!"size {m}" (Buffer.ofArray a) a
    -- trailing bytes are not elements and are not uploaded
    roundTrip s!"size {m} + 3 bytes" (Buffer.ofByteArray (bytesWithTrailing a 3)) a
    hostView s!"size {m}" (Buffer.ofArray a)
    hostView s!"size {m} + 3 bytes" (Buffer.ofByteArray (bytesWithTrailing a 3))
  IO.println "OpenCLTests.CLBuffer: ok"

end OpenCLTests.CLBuffer
