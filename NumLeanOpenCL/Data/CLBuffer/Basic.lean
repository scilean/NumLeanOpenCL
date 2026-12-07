/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Storage.Buffer
public import NumLean.Storage.BufferLemmas
public import NumLean.Interface.Host.Internal.Buffer

/-!
# `CLBuffer K`: device buffers modelled by `Buffer K`

`CLBuffer K` is an OpenCL device buffer of elements of `K`, stored as by `ByteRepr K n`. Its
logical model is NumLean's host `Buffer K`; at run time it is an external object of the C runtime
(`c/numleanopencl_buffer.c`): a `cl_mem`, the element byte size, the element count and the
capacity. Design rule 1 (`docs/design/overview.md`) keeps this sound:

* The constructor `ofModel` and the field `model` are private. They appear only in logical bodies
  and proofs in this module. Later modules write logical bodies through `ofBuffer`/`toBuffer`.
* Every function on `CLBuffer` that runs is `@[extern]`, or `@[implemented_by]` an `unsafe`
  function that calls only externs. A single-field structure is represented by its field, so the
  value passed around is the external object (checked in the generated C when the design was fixed).
* Every extern also accepts a host `ByteArray` (a `Buffer K`) in place of the external object and
  treats it as a host-resident buffer. A leaked logical path is then slow, not a crash.

Externs take `{n : @& Nat} [inst : @& ByteRepr K n]`: the C side receives `(n, inst, x)` with `n`
and `inst` borrowed.

The operations here: `ofBuffer` (upload, no sync), `toBuffer` (download, one sync), `size` (from
the metadata, no sync), with the laws that `ofBuffer` and `toBuffer` are inverse.
-/

public section

namespace NumLean

/-- A device buffer of elements of `K`, each stored in `n` bytes as given by `ByteRepr K n`.

Logically it is the host buffer `Buffer K` (design rule 1). At run time it is an external object
(`cl_mem`, byte size per element, element count, capacity) created and consumed only by
`@[extern]` functions; the private `ofModel`/`model` are used only in logical bodies and proofs.
Every extern also accepts a host `ByteArray` in place of the external object. -/
structure CLBuffer (K : Type) {n : Nat} [ByteRepr K n] [NeZero n] where
  private ofModel ::
  private model : Buffer K

namespace CLBuffer

/-- Uploads a host buffer to the device: one allocation, `size * n` bytes up (trailing bytes of
`b` are not uploaded), no sync. Size 0 makes no OpenCL call. -/
@[extern "numleanopencl_buffer_of_buffer"]
def ofBuffer {K : Type} {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (b : @& Buffer K) :
    CLBuffer K :=
  ofModel b

/-- Downloads the buffer: a blocking read into a fresh `ByteArray` of `size * n` bytes, counted as
one host sync and the bytes down. Size 0 and a host `ByteArray` passed as the buffer (rule 1) make
no sync. -/
@[extern "numleanopencl_buffer_to_buffer"]
def toBuffer {K : Type} {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (x : @& CLBuffer K) :
    Buffer K :=
  x.model

/-- The number of elements, from the buffer's metadata: no sync, no OpenCL call. -/
@[extern "numleanopencl_buffer_size"]
def size {K : Type} {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (x : @& CLBuffer K) : Nat :=
  x.model.size

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n]

@[simp] theorem toBuffer_ofBuffer (b : Buffer K) : (ofBuffer b).toBuffer = b := by
  rfl

@[simp] theorem ofBuffer_toBuffer (x : CLBuffer K) : ofBuffer x.toBuffer = x := by
  rfl

@[simp] theorem size_ofBuffer (b : Buffer K) : (ofBuffer b).size = b.size := by
  rfl

@[simp] theorem size_toBuffer (x : CLBuffer K) : x.toBuffer.size = x.size := by
  rfl

theorem toBuffer_injective : Function.Injective (toBuffer : CLBuffer K → Buffer K) :=
  fun x y h => by rw [← ofBuffer_toBuffer x, h, ofBuffer_toBuffer]

@[ext] theorem ext {x y : CLBuffer K} (h : x.toBuffer = y.toBuffer) : x = y :=
  toBuffer_injective h

theorem ofBuffer_injective : Function.Injective (ofBuffer : Buffer K → CLBuffer K) :=
  fun a b h => by rw [← toBuffer_ofBuffer a, h, toBuffer_ofBuffer]

end CLBuffer

end NumLean
