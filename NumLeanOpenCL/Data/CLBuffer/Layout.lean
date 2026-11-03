module

public import NumLeanOpenCL.Data.CLBuffer.Basic
public import NumLean.Data.Vector.TensorType

/-!
# `CLBuffer`: layout copies on the device

`copySlice src srcMap dst dstMap` is NumLean's `Vector.copySlice` on device buffers:
`dst[dstMap i] := src[srcMap i]` for every index `i` of the shape. It runs as the byte-generic
kernel `copy_layout` of `opencl/layout.cl` (plan rules 7 and 8). The run-time body `copySliceImpl`
builds the layout descriptor on the host (extents and strides from `loopShape`/`loopStrides`, the
offsets as `USize`) and calls the extern
`copySliceRaw`, which normalises the layouts in C (drops extent-1 axes, merges contiguous axes, and
loops on the host over the axes beyond the kernel's maximal rank 4) and launches the kernel. Nothing
is computed per element on the host.

`src` is borrowed and `dst` consumed: an exclusive device `dst` is written in place (no
allocation); a shared one is copied on the device first (1 allocation, the original intact); a host
`ByteArray` `dst` (rule 1) is uploaded (1 allocation). A host-view `src` is uploaded to a temporary.
An empty shape makes no OpenCL call. No sync.

`copySliceSelf` and `swapSliceSelf` work inside one buffer, `data`, which is consumed: an exclusive
device buffer is written in place, a shared one is copied on the device first (original intact), a
host view is uploaded. `copySliceSelf` reuses `copy_layout` with one `cl_mem` as source and
destination, `swapSliceSelf` runs `swap_layout`. One parallel pass is enough, without a temporary
buffer: see the plan note, Settled in Phase 4 (b).
-/

public section

namespace NumLean

namespace CLBuffer

open Tensor

/-- Loop extents of one index group as the layout kernels take them. The kernels loop over the axes
`0 … r-1` of a group, which visits nothing for `r = 0`. A rank-0 group has exactly one index, so it
is presented as one axis of extent `1` (with stride `0`, see `loopStrides`). -/
def loopShape {r : Nat} (shape : Vector USize r) : Vector USize (max r 1) :=
  if h : r = 0 then ⟨#[1], by simp [h]⟩ else ⟨shape.toArray, by simp; omega⟩

/-- Strides matching `loopShape`: a rank-0 group gets the single stride `0`. -/
def loopStrides {r : Nat} (strides : Vector USize r) : Vector USize (max r 1) :=
  if h : r = 0 then ⟨#[0], by simp [h]⟩ else ⟨strides.toArray, by simp; omega⟩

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

/-- Run-time body of `copySlice`: the layout descriptor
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

/-- Run-time body of `copyRange`: `copySliceRaw` on one axis of stride 1. -/
@[inline] unsafe def copyRangeImpl (src : CLBuffer K) (srcOff : Nat) (dst : CLBuffer K)
    (dstOff len : Nat) (_hsrc : srcOff + len ≤ src.size) (_hdst : dstOff + len ≤ dst.size) :
    CLBuffer K :=
  copySliceRaw src dst #[len.toUSize] srcOff.toUSize #[1] dstOff.toUSize #[1]

/-- `dst[dstOff + k] := src[srcOff + k]` for `k < len`, NumLean's `Buffer.copyRange`: one launch of
`copy_layout`, no sync. `dst` is consumed and written in place when exclusive; `len = 0` makes no
OpenCL call. -/
@[implemented_by copyRangeImpl]
def copyRange (src : CLBuffer K) (srcOff : Nat) (dst : CLBuffer K) (dstOff len : Nat)
    (hsrc : srcOff + len ≤ src.size) (hdst : dstOff + len ≤ dst.size) : CLBuffer K :=
  ofBuffer (src.toBuffer.copyRange srcOff dst.toBuffer dstOff len (by simpa using hsrc)
    (by simpa using hdst))

@[simp] theorem toBuffer_copyRange (src : CLBuffer K) (srcOff : Nat) (dst : CLBuffer K)
    (dstOff len : Nat) (hsrc : srcOff + len ≤ src.size) (hdst : dstOff + len ≤ dst.size) :
    (copyRange src srcOff dst dstOff len hsrc hdst).toBuffer =
      src.toBuffer.copyRange srcOff dst.toBuffer dstOff len (by simpa using hsrc)
        (by simpa using hdst) := by
  simp [copyRange]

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

/-- The launcher behind `copySliceSelf` (`c/numleanopencl_layout.c`): `data[dstOff + Σ idx·dstStride] :=
data[srcOff + Σ idx·srcStride]` for every multi-index `idx` below `extents`. `data` is consumed. The C
side checks that both layouts stay in bounds (an internal panic otherwise) but trusts the proofs that
the destination layout is injective and disjoint from the source. Only `copySliceSelfImpl` calls it. -/
@[extern "numleanopencl_buffer_copy_slice_self"]
unsafe def copySliceSelfRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (data : CLBuffer K)
    (_extents : @& Array USize) (_srcOff : USize) (_srcStrides : @& Array USize)
    (_dstOff : USize) (_dstStrides : @& Array USize) : CLBuffer K :=
  data

/-- The launcher behind `swapSliceSelf`: exchanges `data[off + Σ idx·stride]` and
`data[off' + Σ idx·stride']` for every multi-index `idx` below `extents`. `data` is consumed. As for
`copySliceSelfRaw`, the C side checks bounds and trusts the proofs. -/
@[extern "numleanopencl_buffer_swap_slice_self"]
unsafe def swapSliceSelfRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (data : CLBuffer K)
    (_extents : @& Array USize) (_off : USize) (_strides : @& Array USize)
    (_off' : USize) (_strides' : @& Array USize) : CLBuffer K :=
  data

/-- Run-time body of `copySliceSelf`: the descriptor as in `copySliceImpl`, one call of
`copySliceSelfRaw`. -/
@[inline] unsafe def copySliceSelfImpl {n : Nat} {r : Rank} {shape : Shape r} (data : CLBuffer K)
    (srcMap dstMap : Layout shape h(n)) (_hdst : dstMap.Injective)
    (_h : Disjoint srcMap.range dstMap.range) (_hsize : data.size = n) : CLBuffer K :=
  let extents := loopShape (shape.toVector.map (·.toUSize))
  let srcOff := srcMap.offset.toScalar.toUSize
  let srcStrides := loopStrides (srcMap.stride.toVector.map (·.toScalar.toUSize))
  let dstOff := dstMap.offset.toScalar.toUSize
  let dstStrides := loopStrides (dstMap.stride.toVector.map (·.toScalar.toUSize))
  copySliceSelfRaw data extents.toArray srcOff srcStrides.toArray dstOff dstStrides.toArray

/-- Run-time body of `swapSliceSelf`: the descriptor as in `copySliceImpl`, one call of
`swapSliceSelfRaw`. -/
@[inline] unsafe def swapSliceSelfImpl {n : Nat} {r : Rank} {shape : Shape r} (data : CLBuffer K)
    (map map' : Layout shape h(n)) (_hmap : map.Injective) (_hmap' : map'.Injective)
    (_h : Disjoint map.range map'.range) (_hsize : data.size = n) : CLBuffer K :=
  let extents := loopShape (shape.toVector.map (·.toUSize))
  let off := map.offset.toScalar.toUSize
  let strides := loopStrides (map.stride.toVector.map (·.toScalar.toUSize))
  let off' := map'.offset.toScalar.toUSize
  let strides' := loopStrides (map'.stride.toVector.map (·.toScalar.toUSize))
  swapSliceSelfRaw data extents.toArray off strides.toArray off' strides'.toArray

/-- Copies a layout of `data` into another layout of the same buffer: `data[dstMap i] := data[srcMap i]`
for every index `i` of `shape`, NumLean's `Vector.copySliceSelf`. The ranges are disjoint, so one
parallel pass (`copy_layout` with one buffer as source and destination) reads only original data.
`data` is consumed and written in place when exclusive; no sync. -/
@[implemented_by copySliceSelfImpl]
def copySliceSelf {n : Nat} {r : Rank} {shape : Shape r} (data : CLBuffer K)
    (srcMap dstMap : Layout shape h(n)) (hdst : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) (hsize : data.size = n) : CLBuffer K :=
  ofBuffer (Buffer.ofArray (Vector.copySliceSelf ⟨data.toBuffer.toArray, size_toArray_toBuffer_of_size hsize⟩
    srcMap dstMap hdst h).toArray)

/-- Exchanges two layouts of `data`: NumLean's `Vector.swapSliceSelf`. Both layouts are injective with
disjoint ranges, so one parallel pass (`swap_layout`) suffices. `data` is consumed and written in
place when exclusive; no sync. -/
@[implemented_by swapSliceSelfImpl]
def swapSliceSelf {n : Nat} {r : Rank} {shape : Shape r} (data : CLBuffer K)
    (map map' : Layout shape h(n)) (hmap : map.Injective) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) (hsize : data.size = n) : CLBuffer K :=
  ofBuffer (Buffer.ofArray (Vector.swapSliceSelf ⟨data.toBuffer.toArray, size_toArray_toBuffer_of_size hsize⟩
    map map' hmap hmap' h).toArray)

@[simp] theorem size_copySliceSelf {n : Nat} {r : Rank} {shape : Shape r} (data : CLBuffer K)
    (srcMap dstMap : Layout shape h(n)) (hdst : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) (hsize : data.size = n) :
    (copySliceSelf data srcMap dstMap hdst h hsize).size = data.size := by
  simp [copySliceSelf, hsize]

@[simp] theorem size_swapSliceSelf {n : Nat} {r : Rank} {shape : Shape r} (data : CLBuffer K)
    (map map' : Layout shape h(n)) (hmap : map.Injective) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) (hsize : data.size = n) :
    (swapSliceSelf data map map' hmap hmap' h hsize).size = data.size := by
  simp [swapSliceSelf, hsize]

theorem toArray_toBuffer_copySliceSelf {n : Nat} {r : Rank} {shape : Shape r} (data : CLBuffer K)
    (srcMap dstMap : Layout shape h(n)) (hdst : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) (hsize : data.size = n) :
    (copySliceSelf data srcMap dstMap hdst h hsize).toBuffer.toArray =
      (Vector.copySliceSelf ⟨data.toBuffer.toArray, size_toArray_toBuffer_of_size hsize⟩ srcMap dstMap
        hdst h).toArray := by
  simp [copySliceSelf]

theorem toArray_toBuffer_swapSliceSelf {n : Nat} {r : Rank} {shape : Shape r} (data : CLBuffer K)
    (map map' : Layout shape h(n)) (hmap : map.Injective) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) (hsize : data.size = n) :
    (swapSliceSelf data map map' hmap hmap' h hsize).toBuffer.toArray =
      (Vector.swapSliceSelf ⟨data.toBuffer.toArray, size_toArray_toBuffer_of_size hsize⟩ map map'
        hmap hmap' h).toArray := by
  simp [swapSliceSelf]

end CLBuffer

end NumLean
