/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.CLBuffer
public import NumLeanOpenCL.Data.Scalar

/-!
# `ArrayType (CLBuffer K) (CL K)`: device buffers as tensor storage

Design rule 3: the storage of a GPU tensor is chosen by its element type. `HasDefaultFlatRepr (CL K)
(CLBuffer K)` and `ArrayType (CLBuffer K) (CL K)` make `(CL K)^[I]` a `Tensor` stored in a device
buffer, and element access `x[i]` a device scalar made by a device-side copy (no sync).

`CLScalar K (CL K)` says that `CL K` is the device scalar of `K` and the element type of `CLBuffer K`.
It carries the four operations between a device buffer and a device scalar that are not
byte-generic (a device scalar is a host `ByteArray` or a one-element `CLBuffer K` at run time, so
they are per scalar type in C), with their laws against `Buffer`:

* `ofElem xs i`: element `i` as a pending scalar, 1 allocation, 0 syncs;
* `setElem xs i x`, `pushElem xs x`: `x` into the buffer, in place when `xs` is exclusive;
* `replicate m x`: `m` copies of `x` by the fill kernel.

The `ArrayType` instance is generic in the scalar type. Its other operations are the byte-generic
`CLBuffer` externs (`size`, `pop`, `append`, `swap`, `emptyWithCapacity`). `toArray`/`ofArray` are
the specification view: one download (1 sync) and one upload. `ofFn`/`ofFnBlocks` take a Lean
function, so they call it per element and push each device scalar: correct, but one staged write
or device copy per element. The fast path from host data is `Tensor.ofHost`.

Every law is proved from the logical bodies through `CLBuffer.toBuffer`, NumLean's `Buffer`
lemmas and `toHost_toDevice`/`toDevice_toHost`.
-/

public section

namespace NumLean

/-- `CL K` is the device scalar of `K` and the element type of `CLBuffer K`: the operations between
a device buffer and a device scalar, with their laws against `Buffer` and `OpenCLType`. At run time
a `CL K` is a host `ByteArray` of one element or a one-element `CLBuffer K`; the operations are
externs per scalar type. No laws about arithmetic. -/
class CLScalar (K : Type) {n : Nat} [ByteRepr K n] [NeZero n] (KCL : outParam Type)
    [OpenCLType K KCL] where
  /-- Element `i` as a device scalar, by a device-side copy (no sync). -/
  ofElem (xs : CLBuffer K) (i : Nat) (h : i < xs.size) : CL K
  ofElem_eq (xs : CLBuffer K) (i : Nat) (h : i < xs.size) :
    ofElem xs i h = OpenCLType.toDevice (xs.toBuffer.get i (by simpa using h))
  /-- `xs` with element `i` replaced by `x`; in place when `xs` is exclusive. -/
  setElem (xs : CLBuffer K) (i : Nat) (x : CL K) (h : i < xs.size) : CLBuffer K
  toBuffer_setElem (xs : CLBuffer K) (i : Nat) (x : CL K) (h : i < xs.size) :
    (setElem xs i x h).toBuffer = xs.toBuffer.set i (OpenCLType.toHost x) (by simpa using h)
  /-- `xs` with `x` appended; in place when `xs` is exclusive with room. -/
  pushElem (xs : CLBuffer K) (x : CL K) : CLBuffer K
  toBuffer_pushElem (xs : CLBuffer K) (x : CL K) :
    (pushElem xs x).toBuffer = xs.toBuffer.push (OpenCLType.toHost x)
  /-- `m` copies of `x`, by one fill kernel (no sync, no upload). -/
  replicate (m : Nat) (x : CL K) : CLBuffer K
  toBuffer_replicate (m : Nat) (x : CL K) :
    (replicate m x).toBuffer = Buffer.replicate m (OpenCLType.toHost x)

attribute [simp] CLScalar.toBuffer_setElem CLScalar.toBuffer_pushElem CLScalar.toBuffer_replicate

@[inline] instance : CLScalar Float32 CLFloat32 where
  ofElem := CLFloat32.ofElem
  ofElem_eq xs i h := by
    apply CLFloat32.toHost_injective
    rw [CLFloat32.toHost_ofElem]
    exact (CLFloat32.toHost_toDevice _).symm
  setElem := CLFloat32.setElem
  toBuffer_setElem := CLFloat32.toBuffer_setElem
  pushElem := CLFloat32.pushElem
  toBuffer_pushElem := CLFloat32.toBuffer_pushElem
  replicate := CLFloat32.replicate
  toBuffer_replicate := CLFloat32.toBuffer_replicate

@[inline] instance : CLScalar Complex32 CLComplex32 where
  ofElem := CLComplex32.ofElem
  ofElem_eq xs i h := by
    apply CLComplex32.toHost_injective
    rw [CLComplex32.toHost_ofElem]
    exact (CLComplex32.toHost_toDevice _).symm
  setElem := CLComplex32.setElem
  toBuffer_setElem := CLComplex32.toBuffer_setElem
  pushElem := CLComplex32.pushElem
  toBuffer_pushElem := CLComplex32.toBuffer_pushElem
  replicate := CLComplex32.replicate
  toBuffer_replicate := CLComplex32.toBuffer_replicate

@[inline] instance : CLScalar Float64 CLFloat64 where
  ofElem := CLFloat64.ofElem
  ofElem_eq xs i h := by
    apply CLFloat64.toHost_injective
    rw [CLFloat64.toHost_ofElem]
    exact (CLFloat64.toHost_toDevice _).symm
  setElem := CLFloat64.setElem
  toBuffer_setElem := CLFloat64.toBuffer_setElem
  pushElem := CLFloat64.pushElem
  toBuffer_pushElem := CLFloat64.toBuffer_pushElem
  replicate := CLFloat64.replicate
  toBuffer_replicate := CLFloat64.toBuffer_replicate

@[inline] instance : CLScalar Complex64 CLComplex64 where
  ofElem := CLComplex64.ofElem
  ofElem_eq xs i h := by
    apply CLComplex64.toHost_injective
    rw [CLComplex64.toHost_ofElem]
    exact (CLComplex64.toHost_toDevice _).symm
  setElem := CLComplex64.setElem
  toBuffer_setElem := CLComplex64.toBuffer_setElem
  pushElem := CLComplex64.pushElem
  toBuffer_pushElem := CLComplex64.toBuffer_pushElem
  replicate := CLComplex64.replicate
  toBuffer_replicate := CLComplex64.toBuffer_replicate

namespace CLScalar

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)]

@[simp] theorem size_setElem (xs : CLBuffer K) (i : Nat) (x : CL K) (h : i < xs.size) :
    (setElem xs i x h).size = xs.size := by
  rw [← CLBuffer.size_toBuffer, toBuffer_setElem]; simp

@[simp] theorem size_pushElem (xs : CLBuffer K) (x : CL K) :
    (pushElem xs x).size = xs.size + 1 := by
  rw [← CLBuffer.size_toBuffer, toBuffer_pushElem]; simp

@[simp] theorem size_replicate (m : Nat) (x : CL K) : (replicate (K := K) m x).size = m := by
  rw [← CLBuffer.size_toBuffer, toBuffer_replicate]; simp

end CLScalar

namespace CLScalar

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type} [OpenCLType K KCL]

/-- The loop of `ofFnImpl`: pushes `f i, …, f (m - 1)` onto `xs`. `xs` is threaded through, so it
stays exclusive and every push is in place. -/
@[specialize] unsafe def ofFnLoop [CLScalar K (CL K)] {m : Nat} (f : Fin m → CL K) (i : Nat)
    (xs : CLBuffer K) : CLBuffer K :=
  if h : i < m then ofFnLoop f (i + 1) (pushElem xs (f ⟨i, h⟩)) else xs

/-- Run-time body of `ofFn`: an empty buffer with room for `m` elements, then one `pushElem` per
element. Not inlined, so that `emptyWithCapacity m` is never a closed term (a persistent object is
never exclusive, and each push would copy). -/
@[noinline, specialize] unsafe def ofFnImpl [CLScalar K (CL K)] (m : Nat) (f : Fin m → CL K) :
    CLBuffer K :=
  ofFnLoop f 0 (CLBuffer.emptyWithCapacity m)

/-- The buffer of `f 0, …, f (m - 1)`. `f` is a Lean function, so it is called per element and each
device scalar is pushed in place into a buffer allocated once (`emptyWithCapacity m`): 1 allocation,
then per element one staged write of `n` bytes (a host scalar) or one device copy (a pending
scalar), and 0 syncs. Correct but slow: `m` enqueued commands for `m` elements. The fast path from
host data is `Tensor.ofHost` (one bulk upload). -/
@[implemented_by ofFnImpl]
def ofFn [CLScalar K (CL K)] (m : Nat) (f : Fin m → CL K) : CLBuffer K :=
  CLBuffer.ofBuffer (Buffer.ofFn m fun i => OpenCLType.toHost (f i))

/-- The inner loop of `ofFnBlocksImpl`: pushes `g a j` for `j = j₀, …, w - 1`. -/
@[specialize] unsafe def ofFnBlocksInner [CLScalar K (CL K)] {α : Type} {w : Nat}
    (g : α → Fin w → CL K) (a : α) (j : Nat) (xs : CLBuffer K) : CLBuffer K :=
  if h : j < w then ofFnBlocksInner g a (j + 1) (pushElem xs (g a ⟨j, h⟩)) else xs

/-- The outer loop of `ofFnBlocksImpl`: block `i` evaluates `f i` once and pushes its `w`
components. -/
@[specialize] unsafe def ofFnBlocksLoop [CLScalar K (CL K)] {α : Type} {m w : Nat} (f : Fin m → α)
    (g : α → Fin w → CL K) (i : Nat) (xs : CLBuffer K) : CLBuffer K :=
  if h : i < m then ofFnBlocksLoop f g (i + 1) (ofFnBlocksInner g (f ⟨i, h⟩) 0 xs) else xs

/-- Run-time body of `ofFnBlocks`: as `ofFnImpl`, with `f i` evaluated once per block. -/
@[noinline, specialize] unsafe def ofFnBlocksImpl [CLScalar K (CL K)] (m w : Nat) {α : Type}
    (f : Fin m → α) (g : α → Fin w → CL K) : CLBuffer K :=
  ofFnBlocksLoop f g 0 (CLBuffer.emptyWithCapacity (m * w))

/-- `m` blocks of width `w`: element `i * w + j` is `g (f i) j`. As `ofFn (m * w)` (correct but
slow: one push per element, 1 allocation, 0 syncs), but `f i` is evaluated once per block, as
`ArrayType.ofFnBlocks` requires. -/
@[implemented_by ofFnBlocksImpl]
def ofFnBlocks [CLScalar K (CL K)] (m w : Nat) {α : Type} (f : Fin m → α) (g : α → Fin w → CL K) :
    CLBuffer K :=
  ofFn (m * w) (ArrayType.flatten f g)

end CLScalar

namespace CLScalar

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)]

/-- `Array.map` commutes with `Array.swap`. -/
theorem map_swap {α β : Type} (f : α → β) (a : Array α) (i j : Nat) (hi : i < a.size)
    (hj : j < a.size) :
    (a.swap i j hi hj).map f = (a.map f).swap i j (by simpa using hi) (by simpa using hj) := by
  apply Array.ext
  · simp
  · intro k h₁ h₂
    simp only [Array.getElem_map, Array.getElem_swap]
    split <;> [rfl; split <;> rfl]

theorem toBuffer_ofFn (m : Nat) (f : Fin m → CL K) :
    (ofFn (K := K) m f).toBuffer = Buffer.ofFn m fun i => OpenCLType.toHost (f i) := by
  simp [ofFn]

theorem toArray_toBuffer_ofFn (m : Nat) (f : Fin m → CL K) :
    (ofFn (K := K) m f).toBuffer.toArray.map OpenCLType.toDevice = Array.ofFn f := by
  simp [toBuffer_ofFn, Buffer.Lemmas.toArray_ofFn, Array.map_ofFn, Function.comp_def]

theorem toArray_size_ofFnBlocks (m w : Nat) {α : Type} (f : Fin m → α) (g : α → Fin w → CL K) :
    ((ofFnBlocks (K := K) m w f g).toBuffer.toArray.map OpenCLType.toDevice).size = m * w :=
  ArrayType.toArray_size_ofFnBlocks_default
    (toArray := fun xs : CLBuffer K => xs.toBuffer.toArray.map OpenCLType.toDevice)
    (ofFn := fun m f => ofFn (K := K) m f) toArray_toBuffer_ofFn m w f g

theorem getElem_toArray_ofFnBlocks (m w : Nat) {α : Type} (f : Fin m → α) (g : α → Fin w → CL K)
    (i : Fin m) (j : Fin w) :
    ((ofFnBlocks (K := K) m w f g).toBuffer.toArray.map OpenCLType.toDevice)[i.val * w + j.val]'(by
      rw [toArray_size_ofFnBlocks]; exact Nat.mul_add_lt_mul_of_lt_of_lt_right i.2 j.2) = g (f i) j :=
  ArrayType.getElem_toArray_ofFnBlocks_default
    (toArray := fun xs : CLBuffer K => xs.toBuffer.toArray.map OpenCLType.toDevice)
    (ofFn := fun m f => ofFn (K := K) m f) toArray_toBuffer_ofFn m w f g i j

end CLScalar

/-- Device buffers store device scalars (design rule 3). `get`/`uget` are `ofElem` (a device-side
copy, 0 syncs), `set`/`uset`/`push` write a device scalar in place when the buffer is exclusive,
`pop`, `append`, `swap` and `emptyWithCapacity` are the byte-generic `CLBuffer` externs and
`replicate` is the fill kernel. `toArray` is the specification view (one sync); `ofFn` and
`ofFnBlocks` call `f` per element (correct but slow, see `CLScalar.ofFn`). -/
@[inline] instance {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] : ArrayType (CLBuffer K) (CL K) where
  toArray xs := xs.toBuffer.toArray.map OpenCLType.toDevice
  ofArray a := CLBuffer.ofBuffer (Buffer.ofArray (a.map OpenCLType.toHost))
  toArray_ofArray a := by simp [Array.map_map, Function.comp_def]
  ofArray_toArray xs := by simp [Array.map_map, Function.comp_def]
  size := CLBuffer.size
  size_eq xs := by simp
  get := CLScalar.ofElem
  get_eq xs i h := by simp [CLScalar.ofElem_eq]
  uget xs i h := CLScalar.ofElem xs i.toNat h
  uget_eq _ _ _ := rfl
  set := CLScalar.setElem
  toArray_set xs i x h := by simp [Buffer.Lemmas.toArray_set]
  uset xs i x h := CLScalar.setElem xs i.toNat x h
  uset_eq _ _ _ _ := rfl
  push := CLScalar.pushElem
  toArray_push xs x := by simp [Buffer.Lemmas.toArray_push]
  pop := CLBuffer.pop
  toArray_pop xs := by simp [CLBuffer.toBuffer_pop, Buffer.Lemmas.toArray_pop]
  append := CLBuffer.append
  toArray_append xs ys := by simp [CLBuffer.toBuffer_append, Buffer.Lemmas.toArray_append]
  swap := CLBuffer.swap
  toArray_swap xs i j hi hj := by
    simp [CLBuffer.toBuffer_swap, Buffer.Lemmas.toArray_swap, CLScalar.map_swap]
  replicate := CLScalar.replicate
  toArray_replicate m x := by simp [Buffer.Lemmas.toArray_replicate]
  copyRange := CLBuffer.copyRange
  toArray_copyRange src srcOff dst dstOff len hsrc hdst := by
    simp [CLBuffer.toBuffer_copyRange, Buffer.Lemmas.toArray_copyRange]
  emptyWithCapacity := CLBuffer.emptyWithCapacity
  toArray_emptyWithCapacity c := by
    simp [CLBuffer.toBuffer_emptyWithCapacity, Buffer.Lemmas.toArray_emptyWithCapacity]
  ofFn := CLScalar.ofFn
  toArray_ofFn := CLScalar.toArray_toBuffer_ofFn
  ofFnBlocks := CLScalar.ofFnBlocks
  toArray_ofFnBlocks_size := CLScalar.toArray_size_ofFnBlocks
  getElem_toArray_ofFnBlocks := CLScalar.getElem_toArray_ofFnBlocks

namespace CLScalar

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)]

/-- `ArrayType.size` on a device buffer is `CLBuffer.size` (no sync). -/
@[simp] theorem arraySize_eq (xs : CLBuffer K) : ArrayType.size (K := CL K) xs = xs.size := rfl

/-- `ArrayType.get` on a device buffer is the device scalar of the host element. -/
theorem arrayGet_eq (xs : CLBuffer K) (i : Nat) (h : i < ArrayType.size (K := CL K) xs) :
    ArrayType.get xs i h = OpenCLType.toDevice (xs.toBuffer.get i (by simpa using h)) :=
  ofElem_eq xs i h

end CLScalar

/-- Tensors of `CL Float32` are stored in device buffers. Per type, since the storage of
`HasDefaultFlatRepr` is an `outParam` and a generic instance could not recover `K` from `CL K`. -/
instance : HasDefaultFlatRepr CLFloat32 (CLBuffer Float32) where

/-- Tensors of `CL Complex32` are stored in device buffers. -/
instance : HasDefaultFlatRepr CLComplex32 (CLBuffer Complex32) where

/-- Tensors of `CL Float64` are stored in device buffers. -/
instance : HasDefaultFlatRepr CLFloat64 (CLBuffer Float64) where

/-- Tensors of `CL Complex64` are stored in device buffers. -/
instance : HasDefaultFlatRepr CLComplex64 (CLBuffer Complex64) where

end NumLean
