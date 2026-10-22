module

public import NumLeanOpenCL.Data.CLBuffer.Basic
public import NumLean.Data.Buffer.Ops

/-!
# `CLBuffer`: `push` and `pop`

Both consume the buffer and reuse its memory when it is exclusive (plan rule 4).

* `pushPattern xs pattern h` appends the one element of the host buffer `pattern`.
  * `xs` exclusive and its capacity has room: the element is written at offset `size * n` by a
    non-blocking write from a staging copy (never a blocking write: that is a hidden sync),
    `n` bytes up, no allocation.
  * Otherwise a new buffer with capacity `2 * size + 1` elements is allocated (**growth policy**: a
    run of pushes on an exclusive buffer allocates once per doubling, `1, 3, 7, 15, …` elements
    from empty), the old contents are copied on the device (`clEnqueueCopyBuffer`) and the element is
    written. A host `ByteArray` (rule 1) takes a staged write instead of the copy.
* `pop xs` on an exclusive buffer decrements the element count: no device command, no allocation.
  On a shared buffer it allocates `size - 1` elements and copies them on the device, leaving the
  original intact. A `cl_mem` is never shared between two buffer objects.

The logical bodies go through `ofBuffer`/`toBuffer` and NumLean's `Buffer.push`/`Buffer.pop`.
-/

public section

namespace NumLean

namespace CLBuffer

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n]

/-- Appends the single element of the host buffer `pattern`. `xs` is consumed: if it is an
exclusive buffer object with room for one more element, the element is written in place (a
non-blocking staged write, `n` bytes up, no allocation); otherwise a buffer of `2 * size + 1`
elements is allocated and the contents are copied on the device. No sync. -/
@[extern "numleanopencl_buffer_push_pattern"]
def pushPattern {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (xs : CLBuffer K)
    (pattern : @& Buffer K) (h : pattern.size = 1) : CLBuffer K :=
  ofBuffer (xs.toBuffer.push (pattern.get 0 (by omega)))

/-- Removes the last element (an empty buffer stays empty). `xs` is consumed: an exclusive buffer
just loses an element (no device command, no allocation); a shared one is copied to a new buffer of
`size - 1` elements and stays intact. -/
@[extern "numleanopencl_buffer_pop"]
def pop {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (xs : CLBuffer K) : CLBuffer K :=
  ofBuffer xs.toBuffer.pop

@[simp] theorem size_pushPattern (xs : CLBuffer K) (pattern : Buffer K) (h : pattern.size = 1) :
    (pushPattern xs pattern h).size = xs.size + 1 := by
  simp [pushPattern]

theorem toBuffer_pushPattern (xs : CLBuffer K) (pattern : Buffer K) (h : pattern.size = 1) :
    (pushPattern xs pattern h).toBuffer = xs.toBuffer.push (pattern.get 0 (by omega)) := by
  simp [pushPattern]

/-- Run-time body of `push`: it calls only externs on `CLBuffer` values (`pushPattern`). The
one-element host pattern `Buffer.replicate 1 x` is host code on a `Buffer` and never touches
`model`. -/
unsafe def pushImpl (xs : CLBuffer K) (x : K) : CLBuffer K :=
  pushPattern xs (Buffer.replicate 1 x) (by simp)

/-- Appends `x`. At run time `pushImpl`, which calls only externs on `CLBuffer` values; in place
when `xs` is exclusive and has room (see `pushPattern`). -/
@[implemented_by pushImpl]
def push (xs : CLBuffer K) (x : K) : CLBuffer K :=
  ofBuffer (xs.toBuffer.push x)

@[simp] theorem size_push (xs : CLBuffer K) (x : K) : (push xs x).size = xs.size + 1 := by
  simp [push]

theorem toBuffer_push (xs : CLBuffer K) (x : K) : (push xs x).toBuffer = xs.toBuffer.push x := by
  simp [push]

@[simp] theorem size_pop (xs : CLBuffer K) : (pop xs).size = xs.size - 1 := by
  simp [pop]

theorem toBuffer_pop (xs : CLBuffer K) : (pop xs).toBuffer = xs.toBuffer.pop := by
  simp [pop]

end CLBuffer

end NumLean
