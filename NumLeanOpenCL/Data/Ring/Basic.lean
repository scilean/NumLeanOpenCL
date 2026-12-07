/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Tensor
public import NumLean.Interface.Host.Internal.TensorAlgebra

/-!
# The ring-kernel layer: `CLRingScalar` and the layout descriptor

`CLRingScalar K (CL K)` says that the device scalar `CL K` of `K` has a program in `opencl/ring.cl`
(`kind`: 0 = real fp32, 1 = complex fp32, the `-D` options of `scalar.cl`), and gives the data laws
of its device operations: `toHost` maps `+`, `*`, `0` and `star` of `CL K` to those of `K`. They are
the logical bodies of the device scalars (`CLFloat32.toHost_add`, …), not statements about float
arithmetic; they turn the logical body of a ring kernel on device scalars (NumLean's generic
`ArrayType.tensor*` at `Ks := CLBuffer K`) into the same expression on the host values
(`CLScalar.toVector_toHost`, and the refinement lemmas of the operation modules).

The layout descriptor of every ring kernel is built on the host exactly as for the `TensorType`
kernels (`CLBuffer.copySliceImpl`): the extents `loopShape` of the shape, and per layout
its offset and its strides `loopStrides`, as `USize` (`layoutExtents`, `layoutOffset`,
`layoutStrides`). The C side normalises them (`numleanopencl_layout_read`).
-/

public section

namespace NumLean

open Tensor
open OpenCL (loopShape loopStrides)

/-- The device scalar `CL K` of `K` has a ring program (`opencl/ring.cl`), selected by `kind`, and
`toHost` maps its `+`, `*`, `0` and `star` to those of `K` (the logical bodies of the device
operations; nothing about floating point). -/
class CLRingScalar (K : Type) {n : Nat} [ByteRepr K n] [NeZero n] (KCL : outParam Type)
    [OpenCLType K KCL] [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] where
  /-- The program of `opencl/ring.cl`: 0 is real fp32 (`-DT=float -DR=float -DIS_COMPLEX=0`), 1 is
  complex fp32 (`-DT=float2 -DR=float -DIS_COMPLEX=1`), 2 real fp64 (`double`), 3 complex fp64
  (`double2`); `NUMLEANOPENCL_RING_*` in C. -/
  kind : UInt32
  toHost_add (a b : CL K) :
    (OpenCLType.toHost (a + b) : K) = OpenCLType.toHost a + OpenCLType.toHost b
  toHost_mul (a b : CL K) :
    (OpenCLType.toHost (a * b) : K) = OpenCLType.toHost a * OpenCLType.toHost b
  toHost_zero : (OpenCLType.toHost (0 : CL K) : K) = 0
  toHost_star (a : CL K) : (OpenCLType.toHost (star a) : K) = star (OpenCLType.toHost a)

instance : CLRingScalar Float32 CLFloat32 where
  kind := 0
  toHost_add := CLFloat32.toHost_add
  toHost_mul := CLFloat32.toHost_mul
  toHost_zero := CLFloat32.toHost_zero
  toHost_star := CLFloat32.toHost_star

instance : CLRingScalar Complex32 CLComplex32 where
  kind := 1
  toHost_add := CLComplex32.toHost_add
  toHost_mul := CLComplex32.toHost_mul
  toHost_zero := CLComplex32.toHost_zero
  toHost_star := CLComplex32.toHost_star

/-- Double precision (`-DT=double -DR=double -DIS_COMPLEX=0`): needs a device with `cl_khr_fp64`. -/
instance : CLRingScalar Float64 CLFloat64 where
  kind := 2
  toHost_add := CLFloat64.toHost_add
  toHost_mul := CLFloat64.toHost_mul
  toHost_zero := CLFloat64.toHost_zero
  toHost_star := CLFloat64.toHost_star

/-- Double-precision complex (`-DT=double2 -DR=double -DIS_COMPLEX=1`): needs `cl_khr_fp64`. -/
instance : CLRingScalar Complex64 CLComplex64 where
  kind := 3
  toHost_add := CLComplex64.toHost_add
  toHost_mul := CLComplex64.toHost_mul
  toHost_zero := CLComplex64.toHost_zero
  toHost_star := CLComplex64.toHost_star

namespace CLScalar

/-- The extents of `shape` as the kernels take them: `loopShape`, so a rank-0 shape is one axis of
extent 1 (as NumLean's `ArrayType.copySliceImpl`). -/
@[inline] def layoutExtents {r : Rank} (shape : Shape r) : Array USize :=
  (loopShape (shape.toVector.map (·.toUSize))).toArray

/-- The offset of a layout, in elements. -/
@[inline] def layoutOffset {r : Rank} {shape : Shape r} {m : Nat} (map : Layout shape h(m)) : USize :=
  map.offset.toScalar.toUSize

/-- The strides of a layout, in elements, one per axis of `layoutExtents` (`loopStrides`). -/
@[inline] def layoutStrides {r : Rank} {shape : Shape r} {m : Nat} (map : Layout shape h(m)) :
    Array USize :=
  (loopStrides (map.stride.toVector.map (·.toScalar.toUSize))).toArray

/-- The dense row-major strides of the axes `exts` (the last axis fastest). -/
def rowMajorStrides (exts : Array USize) : Array USize :=
  (exts.foldr (fun ext (acc : Array USize × USize) => (acc.1.push acc.2, acc.2 * ext)) (#[], 1)).1.reverse

/-- `rowMajorStrides` of `g₁ ++ g₂ ++ g₃`, cut back into the three groups: the strides of the output
`(b, i, j)` of a dense row-major product. -/
def rowMajorStrides₃ (g₁ g₂ g₃ : Array USize) : Array USize × Array USize × Array USize :=
  let s := rowMajorStrides (g₁ ++ g₂ ++ g₃)
  (s.extract 0 g₁.size, s.extract g₁.size (g₁.size + g₂.size), s.extract (g₁.size + g₂.size) s.size)

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]

/-- The specification vector of a tensor brought to the host is the host values of the device
scalars. -/
theorem toVector_toHost {N : Nat} (x : (CL K)^[N]) :
    (Tensor.toHost (X := K) x).toVector = x.toVector.map OpenCLType.toHost := by
  ext k hk
  simp only [Tensor.Lemmas.getElem_toVector, Vector.getElem_map, Tensor.getElem_toHost]

/-- A tensor on the host is determined by the host values of its device scalars. -/
theorem toHost_eq_of_toVector {N : Nat} (x : (CL K)^[N]) (y : Tensor K (Fin N))
    (h : x.toVector.map OpenCLType.toHost = y.toVector) : Tensor.toHost (X := K) x = y :=
  Tensor.Lemmas.toVector_injective (by rw [toVector_toHost, h])

end CLScalar

end NumLean
