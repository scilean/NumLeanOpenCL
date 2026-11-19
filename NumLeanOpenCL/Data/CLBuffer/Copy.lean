module

public import NumLeanOpenCL.Data.CLBuffer.Basic
public import NumLean.Storage.BufferBuild
public import NumLean.Storage.BufferBuildLemmas

/-!
# `CLBuffer`: `append`, `extract` and `swap` by device copies

* `append xs ys` (`xs` consumed, `ys` borrowed): if `xs` is an exclusive buffer object whose
  capacity holds both (also an empty one with capacity, as made by `emptyWithCapacity`), `ys` is
  copied behind it with `clEnqueueCopyBuffer` (no allocation).
  Otherwise one allocation, with capacity `max (|xs| + |ys|) (2 * |xs| + 1)` (the growth policy of
  `push`, which is the case `|ys| = 1`), and two device copies. `append xs xs` takes the second
  path (`xs` is shared), so no copy overlaps. Empty operands make no OpenCL call. A host
  `ByteArray` operand (rule 1) is uploaded by a non-blocking staged write.
* `extract xs start stop`: as `Array.extract`. One allocation of exactly the result and one device
  copy, no sync; empty results make no OpenCL call.
* `swap xs i j` (`xs` consumed): `i = j` returns `xs` with no OpenCL call. Otherwise `xs` is made
  exclusive (an exclusive buffer object is used in place; a shared one is copied to a new buffer,
  leaving the original intact; a host `ByteArray` is uploaded to one) and the two elements are
  exchanged by three device copies through a one-element temporary. An exclusive buffer costs 1
  allocation (the temporary), 0 syncs, 0 launches and 0 bytes up.

NumLean has no `Buffer.extract` (see `NUMLEAN_GAPS.md`), so the logical body of `extract` is
`Buffer.ofFn` over `Buffer.get`.
-/

public section

namespace NumLean

namespace CLBuffer

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n]

/-- Concatenation. `xs` is consumed and reused in place when exclusive with enough capacity;
`ys` is borrowed. No sync. -/
@[extern "numleanopencl_buffer_append"]
def append {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (xs : CLBuffer K) (ys : @& CLBuffer K) :
    CLBuffer K :=
  ofBuffer (xs.toBuffer.append ys.toBuffer)

/-- The elements `start, …, min stop xs.size - 1`, as `Array.extract`: `stop` is clamped to the
size, and the result is empty when `start ≥ min stop xs.size`. One allocation and one device copy,
no sync. -/
@[extern "numleanopencl_buffer_extract"]
def extract {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (xs : @& CLBuffer K)
    (start stop : @& Nat) : CLBuffer K :=
  ofBuffer (Buffer.ofFn (min stop xs.size - start) fun i =>
    xs.toBuffer.get (start + i) (by have := i.2; have h := size_toBuffer xs; omega))

/-- Exchanges the elements `i` and `j`. `xs` is consumed: an exclusive buffer is swapped in place
(three device copies through a one-element temporary, 1 allocation); a shared buffer or a host
`ByteArray` is first copied to a new buffer, and the original is unchanged. `i = j` makes no
OpenCL call. No sync. -/
@[extern "numleanopencl_buffer_swap"]
def swap {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (xs : CLBuffer K) (i j : @& Nat)
    (hi : i < xs.size) (hj : j < xs.size) : CLBuffer K :=
  ofBuffer (xs.toBuffer.swap i j (by simpa using hi) (by simpa using hj))

@[simp] theorem size_append (xs ys : CLBuffer K) : (append xs ys).size = xs.size + ys.size := by
  simp [append]

theorem toBuffer_append (xs ys : CLBuffer K) :
    (append xs ys).toBuffer = xs.toBuffer.append ys.toBuffer := by
  simp [append]

@[simp] theorem size_extract (xs : CLBuffer K) (s e : Nat) :
    (extract xs s e).size = min e xs.size - s := by
  simp [extract]

theorem toArray_toBuffer_extract (xs : CLBuffer K) (s e : Nat) :
    (extract xs s e).toBuffer.toArray = xs.toBuffer.toArray.extract s e := by
  apply Array.ext
  · simp [extract]
  · intro i h₁ h₂
    simp [extract, Buffer.toArray_ofFn, Array.getElem_extract]

@[simp] theorem size_swap (xs : CLBuffer K) (i j : Nat) (hi : i < xs.size) (hj : j < xs.size) :
    (swap xs i j hi hj).size = xs.size := by
  simp [swap]

theorem toBuffer_swap (xs : CLBuffer K) (i j : Nat) (hi : i < xs.size) (hj : j < xs.size) :
    (swap xs i j hi hj).toBuffer = xs.toBuffer.swap i j (by simpa using hi) (by simpa using hj) := by
  simp [swap]

end CLBuffer

end NumLean
