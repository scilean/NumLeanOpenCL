module

public import NumLeanOpenCL.Data.CLBuffer.Basic
public import NumLean.Data.Vector.TensorType
public import NumLean.Data.Tensor.LoopShape

/-!
# `CLBuffer`: layout copies on the device

`copySlice src srcMap dst dstMap` is NumLean's `Vector.copySlice` on device buffers:
`dst[dstMap i] := src[srcMap i]` for every index `i` of the shape. It runs as the byte-generic
kernel `copy_layout` of `opencl/layout.cl` (plan rules 7 and 8). The run-time body `copySliceImpl`
builds the layout descriptor on the host as NumLean's `ArrayType.copySliceImpl` does (extents and
strides from `loopShape`/`loopStrides`, the offsets as `USize`) and calls the extern
`copySliceRaw`, which normalises the layouts in C (drops extent-1 axes, merges contiguous axes, and
loops on the host over the axes beyond the kernel's maximal rank 4) and launches the kernel. Nothing
is computed per element on the host.

`src` is borrowed and `dst` consumed: an exclusive device `dst` is written in place (no
allocation); a shared one is copied on the device first (1 allocation, the original intact); a host
`ByteArray` `dst` (rule 1) is uploaded (1 allocation). A host-view `src` is uploaded to a temporary.
An empty shape makes no OpenCL call. No sync.
-/

public section

namespace NumLean

namespace CLBuffer

open Tensor

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e]

/-- The launcher behind `copySlice` (`c/numleanopencl_layout.c`): `dst[dstOff + Σ idx·dstStride] :=
src[srcOff + Σ idx·srcStride]` for every multi-index `idx` below `extents` (row-major, the last axis
fastest), with the three arrays of one length. `src` is borrowed, `dst` consumed. The C side checks
that the layouts stay in bounds (an internal panic otherwise) but trusts that the destination
layout is injective. Only `copySliceImpl` calls it; its body is never used. -/
@[extern "numleanopencl_buffer_copy_slice"]
unsafe def copySliceRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_src : @& CLBuffer K)
    (dst : CLBuffer K) (_extents : @& Array USize) (_srcOff : USize) (_srcStrides : @& Array USize)
    (_dstOff : USize) (_dstStrides : @& Array USize) : CLBuffer K :=
  dst

/-- Run-time body of `copySlice`: the layout descriptor as in NumLean's `ArrayType.copySliceImpl`
(`loopShape`/`loopStrides`, so a rank-0 shape is one axis of extent 1 and stride 0) and one call of
the extern `copySliceRaw`. -/
@[inline] unsafe def copySliceImpl {n m : Nat} {r : Rank} {shape : Shape r} (src : CLBuffer K)
    (srcMap : Layout shape h(n)) (dst : CLBuffer K) (dstMap : Layout shape h(m))
    (_hdst : dstMap.Injective) (_hsrc : src.size = n) (_hdsize : dst.size = m) : CLBuffer K :=
  let extents := loopShape (shape.toVector.map (·.toUSize))
  let srcOff := srcMap.offset.toScalar.toUSize
  let srcStrides := loopStrides (srcMap.stride.toVector.map (·.toScalar.toUSize))
  let dstOff := dstMap.offset.toScalar.toUSize
  let dstStrides := loopStrides (dstMap.stride.toVector.map (·.toScalar.toUSize))
  copySliceRaw src dst extents.toArray srcOff srcStrides.toArray dstOff dstStrides.toArray

theorem size_toArray_toBuffer_of_size {x : CLBuffer K} {m : Nat} (h : x.size = m) :
    x.toBuffer.toArray.size = m := by
  simpa using h

/-- Copies a layout of `src` into a layout of `dst`: `dst[dstMap i] := src[srcMap i]` for every
index `i` of `shape`, NumLean's `Vector.copySlice`. One launch of `opencl/layout.cl` per index of the
axes beyond rank 4 that remain after merging (one launch for every layout of rank at most 4), no
sync, no per-element host work. `dst` is consumed and written in place when exclusive. -/
@[implemented_by copySliceImpl]
def copySlice {n m : Nat} {r : Rank} {shape : Shape r} (src : CLBuffer K)
    (srcMap : Layout shape h(n)) (dst : CLBuffer K) (dstMap : Layout shape h(m))
    (hdst : dstMap.Injective) (hsrc : src.size = n) (hdsize : dst.size = m) : CLBuffer K :=
  ofBuffer (Buffer.ofArray (Vector.copySlice ⟨src.toBuffer.toArray, size_toArray_toBuffer_of_size hsrc⟩
    srcMap ⟨dst.toBuffer.toArray, size_toArray_toBuffer_of_size hdsize⟩ dstMap hdst).toArray)

@[simp] theorem size_copySlice {n m : Nat} {r : Rank} {shape : Shape r} (src : CLBuffer K)
    (srcMap : Layout shape h(n)) (dst : CLBuffer K) (dstMap : Layout shape h(m))
    (hdst : dstMap.Injective) (hsrc : src.size = n) (hdsize : dst.size = m) :
    (copySlice src srcMap dst dstMap hdst hsrc hdsize).size = dst.size := by
  simp [copySlice, hdsize]

theorem toArray_toBuffer_copySlice {n m : Nat} {r : Rank} {shape : Shape r} (src : CLBuffer K)
    (srcMap : Layout shape h(n)) (dst : CLBuffer K) (dstMap : Layout shape h(m))
    (hdst : dstMap.Injective) (hsrc : src.size = n) (hdsize : dst.size = m) :
    (copySlice src srcMap dst dstMap hdst hsrc hdsize).toBuffer.toArray =
      (Vector.copySlice ⟨src.toBuffer.toArray, size_toArray_toBuffer_of_size hsrc⟩ srcMap
        ⟨dst.toBuffer.toArray, size_toArray_toBuffer_of_size hdsize⟩ dstMap hdst).toArray := by
  simp [copySlice]

end CLBuffer

end NumLean
