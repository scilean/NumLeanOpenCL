/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Basic
public import NumLeanOpenCL.Data.CLBuffer.Replicate

/-!
# Fill from a device scalar

`CLFloat32.replicate m x` and `CLComplex32.replicate m x` are `m` copies of a device scalar as a
device buffer, by one launch of `opencl/fill.cl` (design rule 2's `alpha` convention):

* a host `x` is the by-value pattern: 0 bytes up;
* a pending `x` gives its `cl_mem` as the device pattern: no sync and no upload, the in-order queue
  orders the fill after the command that wrote `x`;
* 1 allocation and 1 launch, no sync; `m = 0` is an empty buffer and no OpenCL call.

The logical body is `CLBuffer.replicate m (toHost x)`; the extern is
`numleanopencl_scalar_replicate` in `c/numleanopencl_scalar.c`.
-/

public section

namespace NumLean

namespace CLFloat32

/-- `m` copies of `x` on the device. -/
@[extern "numleanopencl_float32_replicate"]
def replicate (m : @& Nat) (x : @& CLFloat32) : CLBuffer Float32 :=
  CLBuffer.replicate m x.toHost

@[simp] theorem toBuffer_replicate (m : Nat) (x : CLFloat32) :
    (replicate m x).toBuffer = Buffer.replicate m x.toHost := by
  simp [replicate]

@[simp] theorem size_replicate (m : Nat) (x : CLFloat32) : (replicate m x).size = m := by
  simp [replicate]

end CLFloat32

namespace CLComplex32

/-- `m` copies of `x` on the device. -/
@[extern "numleanopencl_complex32_replicate"]
def replicate (m : @& Nat) (x : @& CLComplex32) : CLBuffer Complex32 :=
  CLBuffer.replicate m x.toHost

@[simp] theorem toBuffer_replicate (m : Nat) (x : CLComplex32) :
    (replicate m x).toBuffer = Buffer.replicate m x.toHost := by
  simp [replicate]

@[simp] theorem size_replicate (m : Nat) (x : CLComplex32) : (replicate m x).size = m := by
  simp [replicate]

end CLComplex32

end NumLean
