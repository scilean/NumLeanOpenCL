/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.CLBuffer

/-!
# `CLBuffer` test matrix

Everything in `OpenCLTests.CLBuffer` that is element-type independent, run over every scalar
`ByteRepr` type of NumLean and the padded product `Float32 × Int8`: round trips with their
counters, `replicate`/`replicateInto`, `push`/`pop`, `append`/`extract`, `swap`, `emptyWithCapacity`, copy-on-write, in-place
reuse by the allocation counter, and host `ByteArray` arguments (design rule 1). Then the special
floating-point values (NaN with a payload, ±0, ±∞, subnormals) bit for bit through `ofBuffer`/
`toBuffer`, `replicate`, `push`, `pop`, `append` and `extract`.
-/

open NumLean OpenCLTests.CLBuffer

namespace OpenCLTests.CLBufferMatrix

/-- `toBuffer (ofBuffer b) = b` at sizes 0, 1 and 1000, with the exact counters of upload, `size`
and download, and the same results from a host `ByteArray` view of `b` (no counter moves). -/
def roundTripAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  for m in [0, 1, 1000] do
    let b := arr mk m 0
    let tag := s!"{label} size {m}"
    let (x, dUp) ← OpenCL.withCounters (inside CLBuffer.ofBuffer b)
    check (dUp == { bytesUp := n * m, allocations := if m > 0 then 1 else 0 })
      s!"{tag}: ofBuffer counters {repr dUp}"
    let (s, dSize) ← OpenCL.withCounters (inside CLBuffer.size x)
    check (s == m && dSize == {}) s!"{tag}: size {s}, counters {repr dSize}"
    let (b', dDown) ← OpenCL.withCounters (inside CLBuffer.toBuffer x)
    check (dDown == { hostSyncs := if m > 0 then 1 else 0, bytesDown := n * m })
      s!"{tag}: toBuffer counters {repr dDown}"
    check (b'.size == m && sameElems b' b) s!"{tag}: round trip changed the elements"
    let v : CLBuffer K ← inside debugHostView b
    let (s, dSize) ← OpenCL.withCounters (inside CLBuffer.size v)
    check (s == m && dSize == {}) s!"{tag}: host-view size {s}, counters {repr dSize}"
    let (b', dDown) ← OpenCL.withCounters (inside CLBuffer.toBuffer v)
    check (dDown == {} && sameElems b' b) s!"{tag}: host-view toBuffer {repr dDown}"

/-- One element type through the whole matrix. -/
def matrix {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (mk : Nat → K) :
    IO Unit := do
  roundTripAll label mk
  for m in [0, 1, 1000] do
    replicateTest label (mk 3) m
    replicateIntoTest label (mk 3) m
  pushPopAll label mk
  copyAll label mk
  swapCapAll label mk

/-- The `ByteArray` of a `Buffer`, to compare bytes: the reinterpreting view of NumLean, which is
not part of the logic. Test code only. -/
unsafe def rawBytesImpl {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (b : Buffer K) : ByteArray :=
  b.unsafeToByteArray

@[implemented_by rawBytesImpl]
opaque rawBytes {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (b : Buffer K) : ByteArray

/-- The `n` little-endian bytes of `v`. -/
def leBytes (n : Nat) (v : UInt64) : ByteArray := Id.run do
  let mut bs := ByteArray.emptyWithCapacity n
  for k in [0:n] do
    bs := bs.push (v >>> (8 * k).toUInt64).toUInt8
  return bs

def concatBytes (l : List ByteArray) : ByteArray :=
  l.foldl (fun a b => a ++ b) ByteArray.empty

def bytesEq (a b : ByteArray) : Bool := a.data == b.data

/-- The one-element buffer with the bytes `bs`, if they are exactly one element. -/
def pattern1 {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (bs : ByteArray) :
    Option { b : Buffer K // b.size = 1 } :=
  if h : (Buffer.ofByteArray bs : Buffer K).size = 1 then some ⟨_, h⟩ else none

/-- Special values by value (±0, ±∞, subnormals, a NaN): bit for bit through every operation that
moves elements. `toBits` is injective on `vals`. -/
def specialOps {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (toBits : K → UInt64)
    (vals : Array K) (expected : Array UInt64) : IO Unit := do
  let bitsOf (b : Buffer K) : Array UInt64 := b.toArray.map toBits
  let want := vals.map toBits
  check (want == expected) s!"{label}: ofBits/toBits changed the test values: {want}"
  let b : Buffer K := Buffer.ofArray vals
  -- the host buffer itself keeps the bits (otherwise this test says nothing about the device)
  check (bitsOf b == want) s!"{label}: the host Buffer changes the bits"
  let x ← inside CLBuffer.ofBuffer b
  check (bitsOf x.toBuffer == want) s!"{label}: ofBuffer/toBuffer changed the bits"
  let v : CLBuffer K ← inside debugHostView b
  check (bitsOf v.toBuffer == want) s!"{label}: host view changed the bits"
  -- replicate, each value
  for e in vals do
    let c ← inside (fun p : Nat × K => CLBuffer.replicate p.1 p.2) (1000, e)
    check (bitsOf c.toBuffer == Array.replicate 1000 (toBits e)) s!"{label}: replicate changed {toBits e}"
  -- push, one by one onto an exclusive buffer, then pop them off again
  let r ← IO.mkRef (some (CLBuffer.ofBuffer (Buffer.ofArray (#[] : Array K))))
  for e in vals do
    r.modify fun o => o.map fun xs => xs.push e
  let some pushed ← r.get | lost
  check (bitsOf pushed.toBuffer == want) s!"{label}: push changed the bits"
  for _ in vals do
    r.modify fun o => o.map fun xs => xs.pop
  let some popped ← r.get | lost
  check (popped.size == 0) s!"{label}: pop left elements"
  check (bitsOf pushed.toBuffer == want) s!"{label}: pop changed the shared original"
  -- append and extract
  let k := vals.size / 2
  let a ← inside CLBuffer.ofBuffer (Buffer.ofArray (vals.extract 0 k))
  let c ← inside CLBuffer.ofBuffer (Buffer.ofArray (vals.extract k vals.size))
  let ac ← inside (fun p : CLBuffer K × CLBuffer K => p.1.append p.2) (a, c)
  check (bitsOf ac.toBuffer == want) s!"{label}: append changed the bits"
  let ex ← inside (fun p : CLBuffer K × Nat × Nat => p.1.extract p.2.1 p.2.2) (x, 2, vals.size - 1)
  check (bitsOf ex.toBuffer == want.extract 2 (vals.size - 1)) s!"{label}: extract changed the bits"

/-- Raw element bytes, including NaN payloads, through the data movement operations. NumLean's
`Float32.ofBits`/`toBits` quiet NaNs (checked in `runSpecial`), so a NaN with a payload cannot be
made as a value: the patterns are bytes of a `Buffer`, and the results are compared as bytes
(`Buffer.unsafeToByteArray`). `patterns` has `n` bytes per element. -/
def rawOps {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (label : String) (patterns : Array UInt64) :
    IO Unit := do
  let elems : Array ByteArray := patterns.map (leBytes n)
  let raw := concatBytes elems.toList
  let m := elems.size
  let b : Buffer K := Buffer.ofByteArray raw
  check (b.size == m) s!"{label}: raw buffer size"
  let x ← inside CLBuffer.ofBuffer b
  check (bytesEq (rawBytes x.toBuffer) raw) s!"{label}: ofBuffer/toBuffer changed the bytes"
  let v : CLBuffer K ← inside debugHostView b
  check (bytesEq (rawBytes v.toBuffer) raw) s!"{label}: host view changed the bytes"
  -- fill with each pattern: `replicateInto` on an exclusive and on a host-view buffer
  for e in elems do
    let some ⟨pat, hpat⟩ := pattern1 (K := K) e | throw (IO.userError "pattern size")
    let want := concatBytes (List.replicate 1000 e)
    let c ← inside (fun xs => CLBuffer.replicateInto xs pat hpat) (CLBuffer.uninit (n := n) 1000)
    check (bytesEq (rawBytes c.toBuffer) want) s!"{label}: replicateInto changed {e.data}"
    let hv : CLBuffer (Uninitialized n) ← inside debugHostView (Buffer.uninit (n := n) 1000)
    let c ← inside (fun xs => CLBuffer.replicateInto xs pat hpat) hv
    check (bytesEq (rawBytes c.toBuffer) want) s!"{label}: replicateInto on a host view changed {e.data}"
  -- push each pattern onto an exclusive buffer, then pop them all
  let r ← IO.mkRef (some (CLBuffer.ofBuffer (Buffer.ofByteArray ByteArray.empty : Buffer K)))
  for e in elems do
    let some ⟨pat, hpat⟩ := pattern1 (K := K) e | throw (IO.userError "pattern size")
    r.modify fun o => o.map fun xs => CLBuffer.pushPattern xs pat hpat
  let some pushed ← r.get | lost
  check (bytesEq (rawBytes pushed.toBuffer) raw) s!"{label}: pushPattern changed the bytes"
  r.modify fun o => o.map fun xs => xs.pop
  let some popped ← r.get | lost
  check (popped.size == m - 1 && bytesEq (rawBytes popped.toBuffer) (raw.extract 0 ((m - 1) * n)))
    s!"{label}: pop changed the bytes"
  check (bytesEq (rawBytes pushed.toBuffer) raw) s!"{label}: pop changed the shared original"
  -- append (device and host-view operands) and extract
  let k := m / 2
  let first : Buffer K := Buffer.ofByteArray (raw.extract 0 (k * n))
  let second : Buffer K := Buffer.ofByteArray (raw.extract (k * n) raw.size)
  for hx in [false, true] do
    for hy in [false, true] do
      let a : CLBuffer K ← if hx then inside debugHostView first else inside CLBuffer.ofBuffer first
      let c : CLBuffer K ← if hy then inside debugHostView second else inside CLBuffer.ofBuffer second
      let ac ← inside (fun p : CLBuffer K × CLBuffer K => p.1.append p.2) (a, c)
      check (bytesEq (rawBytes ac.toBuffer) raw) s!"{label}: append hostX={hx} hostY={hy} changed the bytes"
  let ex ← inside (fun p : CLBuffer K × Nat × Nat => p.1.extract p.2.1 p.2.2) (x, 2, m - 1)
  check (bytesEq (rawBytes ex.toBuffer) (raw.extract (2 * n) ((m - 1) * n))) s!"{label}: extract changed the bytes"

def runSpecial : IO Unit := do
  -- NaNs are quieted by `Float32.ofBits`/`toBits` (and `Float`'s): not observable as values
  let p ← IO.rand 0x1234 0x1234
  let q32 := (Float32.ofBits (0x7FC00000 ||| p.toUInt32)).toBits
  check (q32 == 0x7FC00000) s!"NaN payloads are now kept by Float32.ofBits: {q32}; test them as values"
  let vals32 : Array Float32 := #[
    Float32.ofBits 0x7FC00000, Float32.ofBits 0x80000000, Float32.ofBits 0, Float32.ofBits 0x7F800000,
    Float32.ofBits 0xFF800000, Float32.ofBits p.toUInt32, Float32.ofBits 0x007FFFFF,
    Float32.ofBits (0x80000000 ||| p.toUInt32), Float32.ofBits 0x00000001, 1.5, -1.5]
  specialOps "Float32" (fun x => x.toBits.toUInt64) vals32
    #[0x7FC00000, 0x80000000, 0, 0x7F800000, 0xFF800000, p.toUInt64, 0x007FFFFF,
      0x80000000 ||| p.toUInt64, 1, (1.5 : Float32).toBits.toUInt64, (-1.5 : Float32).toBits.toUInt64]
  let vals64 : Array Float := #[
    Float.ofBits 0x7FF8000000000000, Float.ofBits 0x8000000000000000, Float.ofBits 0,
    Float.ofBits 0x7FF0000000000000, Float.ofBits 0xFFF0000000000000, Float.ofBits p.toUInt64,
    Float.ofBits 0x000FFFFFFFFFFFFF, Float.ofBits (0x8000000000000000 ||| p.toUInt64),
    Float.ofBits 1, 1.5, -1.5]
  specialOps "Float" Float.toBits vals64
    #[0x7FF8000000000000, 0x8000000000000000, 0, 0x7FF0000000000000, 0xFFF0000000000000, p.toUInt64,
      0x000FFFFFFFFFFFFF, 0x8000000000000000 ||| p.toUInt64, 1, (1.5 : Float).toBits, (-1.5 : Float).toBits]
  -- NaNs with payloads, signalling and negative NaNs, as raw bytes
  rawOps (K := Float32) (n := 4) "Float32 raw" #[
    0x7FC01234, 0xFFC01234, 0x7F800001, 0xFF800001, 0x7FFFFFFF, 0xFFFFFFFF, 0x7FC00000,
    0x80000000, 0, 0x7F800000, 0xFF800000, 0x00000001]
  rawOps (K := Float) (n := 8) "Float raw" #[
    0x7FF8000000001234, 0xFFF8000000001234, 0x7FF0000000000001, 0xFFF0000000000001,
    0x7FFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0x7FF8000000000000, 0x8000000000000000, 0,
    0x7FF0000000000000, 0xFFF0000000000000, 1]

def run : IO Unit := do
  matrix "UInt8" fun i => (i * 37 + 1).toUInt8
  matrix "UInt16" fun i => (i * 4099 + 1).toUInt16
  matrix "UInt32" fun i => (i * 0x9E3779B1 + 1).toUInt32
  matrix "UInt64" fun i => i.toUInt64 * 0x9E3779B97F4A7C15 + 1
  matrix "Int8" fun i => Int8.ofInt ((i : Int) * 37 - 100)
  matrix "Int16" fun i => Int16.ofInt ((i : Int) * 4099 - 20000)
  matrix "Int32" fun i => Int32.ofInt ((i : Int) * 0x9E3779B1 - 0x7000_0000)
  matrix "Int64" fun i => Int64.ofInt ((i : Int) * 0x9E3779B97F4A7C15 - 0x4000_0000_0000_0000)
  matrix "Float" fun i => Float.ofNat i * 0.37 - 100.0
  matrix "Float32" fun i => Float32.ofNat i * 0.37 - 100.0
  matrix "Complex64" fun i => (⟨Float.ofNat i * 0.37, 1.0 - Float.ofNat i⟩ : Complex64)
  matrix "Complex32" fun i => (⟨Float32.ofNat i * 0.37, 1.0 - Float32.ofNat i⟩ : Complex32)
  matrix "Float32 × Int8 (8, padded)" fun i => (Float32.ofNat i * 0.37, Int8.ofInt ((i : Int) - 500))
  runSpecial
  IO.println "OpenCLTests.CLBufferMatrix: ok"

end OpenCLTests.CLBufferMatrix
