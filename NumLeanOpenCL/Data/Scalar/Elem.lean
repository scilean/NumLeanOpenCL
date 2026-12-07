/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Basic
public import NumLeanOpenCL.Data.CLBuffer.PushPop

/-!
# Writing a device scalar into a buffer

`setElem xs i x` replaces element `i` of the device buffer `xs` by the device scalar `x`, and
`pushElem xs x` appends `x`, for `CLFloat32` and `CLComplex32` (byte-generic C in
`c/numleanopencl_buffer.c`, thin wrappers in `c/numleanopencl_scalar.c`). They are the inverse of
`ofElem` and serve `ArrayType.set`, `uset` and `push` of `CLBuffer K` with elements `CL K`.

A device scalar is a host `ByteArray` or a one-element buffer object, and is placed as such:

* a host scalar is a staged non-blocking write of its bytes (`n` bytes up);
* a pending scalar is a `clEnqueueCopyBuffer` from its `cl_mem`: 0 bytes up and no sync, since
  the in-order queue orders the copy after the command that wrote the scalar.

`xs` is consumed. `setElem` writes an exclusive buffer object in place (0 allocations); a shared
one is first copied to a new buffer (1 allocation and a device copy) and stays intact; a host
`ByteArray` is uploaded to a new buffer (1 allocation). `pushElem` behaves as `pushPattern`: in
place when `xs` is exclusive with room (an empty buffer from `CLBuffer.emptyWithCapacity` counts),
otherwise the buffer grows to `2 * size + 1` elements. Neither launches a kernel or syncs.
-/

public section

namespace NumLean

namespace CLFloat32

/-- `xs` with element `i` replaced by `x`. In place when `xs` is exclusive; no kernel, no sync. -/
@[extern "numleanopencl_float32_set_elem"]
def setElem (xs : CLBuffer Float32) (i : @& Nat) (x : @& CLFloat32) (h : i < xs.size) :
    CLBuffer Float32 :=
  CLBuffer.ofBuffer (xs.toBuffer.set i x.toHost (by simpa using h))

/-- `xs` with `x` appended. In place when `xs` is exclusive with room; no kernel, no sync. -/
@[extern "numleanopencl_float32_push_elem"]
def pushElem (xs : CLBuffer Float32) (x : @& CLFloat32) : CLBuffer Float32 :=
  CLBuffer.ofBuffer (xs.toBuffer.push x.toHost)

@[simp] theorem size_setElem (xs : CLBuffer Float32) (i : Nat) (x : CLFloat32) (h : i < xs.size) :
    (setElem xs i x h).size = xs.size := by
  simp [setElem]

theorem toBuffer_setElem (xs : CLBuffer Float32) (i : Nat) (x : CLFloat32) (h : i < xs.size) :
    (setElem xs i x h).toBuffer = xs.toBuffer.set i x.toHost (by simpa using h) := by
  simp [setElem]

@[simp] theorem size_pushElem (xs : CLBuffer Float32) (x : CLFloat32) :
    (pushElem xs x).size = xs.size + 1 := by
  simp [pushElem]

theorem toBuffer_pushElem (xs : CLBuffer Float32) (x : CLFloat32) :
    (pushElem xs x).toBuffer = xs.toBuffer.push x.toHost := by
  simp [pushElem]

end CLFloat32

namespace CLComplex32

/-- `xs` with element `i` replaced by `x`. In place when `xs` is exclusive; no kernel, no sync. -/
@[extern "numleanopencl_complex32_set_elem"]
def setElem (xs : CLBuffer Complex32) (i : @& Nat) (x : @& CLComplex32) (h : i < xs.size) :
    CLBuffer Complex32 :=
  CLBuffer.ofBuffer (xs.toBuffer.set i x.toHost (by simpa using h))

/-- `xs` with `x` appended. In place when `xs` is exclusive with room; no kernel, no sync. -/
@[extern "numleanopencl_complex32_push_elem"]
def pushElem (xs : CLBuffer Complex32) (x : @& CLComplex32) : CLBuffer Complex32 :=
  CLBuffer.ofBuffer (xs.toBuffer.push x.toHost)

@[simp] theorem size_setElem (xs : CLBuffer Complex32) (i : Nat) (x : CLComplex32) (h : i < xs.size) :
    (setElem xs i x h).size = xs.size := by
  simp [setElem]

theorem toBuffer_setElem (xs : CLBuffer Complex32) (i : Nat) (x : CLComplex32) (h : i < xs.size) :
    (setElem xs i x h).toBuffer = xs.toBuffer.set i x.toHost (by simpa using h) := by
  simp [setElem]

@[simp] theorem size_pushElem (xs : CLBuffer Complex32) (x : CLComplex32) :
    (pushElem xs x).size = xs.size + 1 := by
  simp [pushElem]

theorem toBuffer_pushElem (xs : CLBuffer Complex32) (x : CLComplex32) :
    (pushElem xs x).toBuffer = xs.toBuffer.push x.toHost := by
  simp [pushElem]

end CLComplex32

end NumLean
