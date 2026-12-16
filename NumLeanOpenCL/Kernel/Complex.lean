/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Kernel.Internal.Pairs
public import NumLeanOpenCL.Kernel.Run
public import NumLeanOpenCL.Data.Scalar.Rounding
public import NumLean.Kernel.Complex.PairMap
public import NumLean.Kernel.Complex.TensorRingOps
public import NumLean.Kernel.Complex.TensorRingOpsLemmas
public import NumLeanOpenCL.Kernel.Ring

/-!
# Complex scalars on the device as buffers of `real[2]`

NumLean's complex kernels (`NumLean/Kernel/Complex/`) compute on the parts of a complex tensor: a tensor of `n`
complex scalars is read as the tensor of the `n` pairs `real[2]` of their parts (`Cx.toPairs`, `Cx.ofPairs`),
through the class `PairStorage R K Rs Ks`. This module gives the class for device buffers, and with it the
tensor algebra of the complex device scalars by generated kernels.

* `CLBuffer.toPairs d`, `CLBuffer.ofPairs d`: **a device buffer of complex scalars as the device buffer of their
  parts, and back, on the same `cl_mem`**: no copy, no allocation, no launch, no sync. Logically they are the
  copying specifications of the class (`Internal.copyToPairs`, `Internal.copyOfPairs` at the device storages), so
  the laws of the class hold by `rfl`.
* `instPairStorageCL32`, `instPairStorageCL64`: `PairStorage (CL R) (CL K) (CLBuffer R) (CLBuffer K)` for
  `Complex32` over `Float32` and `Complex64` over `Float64`.
* `ComplexPairArith CLFloat32 CLComplex32`, `ComplexPairArith CLFloat64 CLComplex64`: the complex device scalars
  compute on pairs, part by part, as the host scalars do (from the host instances, through `toHost`).
* `ComplexPairMapArith CLFloat32 CLComplex32`, `ComplexPairMapArith CLFloat64 CLComplex64`: the same for the
  operations that only the element-wise maps have (`-z`, `z / w`, `RCOps.cabs`). With them `compile_map` and
  `compile_ofFn` translate a function of complex device scalars (`Tensor.map`, `zipWith`, `mapSum`, `mapMax`).
* `deviceCxRingOps32`, `deviceCxRingOps64`: **`TensorRingOps (CLBuffer K) (CL K)` for the complex device scalars,
  every method launches of generated kernels** (`Cx.tensorRingOps`), with `lawful_deviceCxRingOps32`,
  `lawful_deviceCxRingOps64`: every law of `LawfulTensorRingOps` (`Cx.Lemmas.lawfulTensorRingOps`): each method
  computes NumLean's `Vector` specification, bit for bit the arithmetic of `Complex32`/`Complex64`.

They are **definitions, not instances**: the instances of the library for complex device tensors are
`deviceCxLanes32`, `deviceCxLanes64` below (`Kernel/RingInstance.lean`). The measurements are
`docs/performance/device.md`. To compute with `Cx.tensorRingOps` in a file:
`attribute [local instance] NumLean.KernelLang.deviceCxRingOps32`.

## What is trusted

The two maps are attached with `@[implemented_by]` (`toPairsImpl`, `ofPairsImpl`, `Internal/Pairs.lean`). Trusted, not
proved: that the device buffer of `n` complex scalars, read as `2 n` reals, holds what `Internal.copyToPairs`
computes (`re z₀, im z₀, re z₁, …`), and the other way round (`Internal.copyOfPairs`: `make d₀ d₁, …`, the
`⌊m / 2⌋` whole pairs of `m` reals). That rests on

* the encoding of the host scalars: an element of `K` is the bytes of its real part followed by the bytes of its
  imaginary part (`PairByteRepr R K`, proved in NumLean for `Complex32` and `Complex64`), and a device buffer
  holds the `ByteRepr` bytes of its elements (the model of `CLBuffer`);
* the device scalars: `re`, `im` and `make` of `CL K` are those of `K` on the host values (`toHost_re`,
  `toHost_im`, `toHost_make`);
* the runtime (`numleanopencl_buffer_reinterpret`, `c/numleanopencl_buffer.c`): a buffer object that is held
  by nothing else is changed in place; of a shared one a second object on the same memory is made, and the
  runtime writes neither in place while the other lives, so the rule of this library for updates in place holds
  for both (tested: `Tests/OpenCLTests/KernelCx.lean`).

On host buffers NumLean proves the same statement instead of trusting it (`Internal.bufferToPairs_eq`): there the
buffer is a quotient of its bytes that Lean can see.
-/

@[expose] public section

namespace NumLean

open NumLean.KernelLang

namespace CLBuffer

variable {R K RCL KCL : Type} {n nK : Nat} [ByteRepr R n] [NeZero n] [ByteRepr K nK] [NeZero nK]
  [OpenCLType R RCL] [OpenCLType K KCL] [FieldOps RCL] [RCOps RCL KCL] [ArrayType (CLBuffer R) RCL]
  [ArrayType (CLBuffer K) KCL]

/-- **The device buffer of the parts of a device buffer of complex scalars**: `re d₀, im d₀, re d₁, …`. At run
time the same `cl_mem` with the element type changed: no copy (see the module documentation for what is
trusted). -/
@[implemented_by toPairsImpl]
def toPairs (d : CLBuffer K) : CLBuffer R :=
  Internal.copyToPairs (R := RCL) (K := KCL) d

/-- **The device buffer of the complex scalars of a device buffer of parts**: `make d₀ d₁, make d₂ d₃, …`. At
run time the same `cl_mem` with the element type changed: no copy. -/
@[implemented_by ofPairsImpl]
def ofPairs (d : CLBuffer R) : CLBuffer K :=
  Internal.copyOfPairs (R := RCL) (K := KCL) d

end CLBuffer

namespace KernelLang

/-- The storage of `CL Complex32` read as the storage of `CL Float32`, in pairs: the same device memory. -/
instance instPairStorageCL32 : PairStorage CLFloat32 CLComplex32 (CLBuffer Float32) (CLBuffer Complex32) where
  toPairs := CLBuffer.toPairs (RCL := CLFloat32) (KCL := CLComplex32)
  ofPairs := CLBuffer.ofPairs (RCL := CLFloat32) (KCL := CLComplex32)
  toPairs_eq _ := rfl
  ofPairs_eq _ := rfl

/-- The storage of `CL Complex64` read as the storage of `CL Float64`, in pairs: the same device memory. -/
instance instPairStorageCL64 : PairStorage CLFloat64 CLComplex64 (CLBuffer Float64) (CLBuffer Complex64) where
  toPairs := CLBuffer.toPairs (RCL := CLFloat64) (KCL := CLComplex64)
  ofPairs := CLBuffer.ofPairs (RCL := CLFloat64) (KCL := CLComplex64)
  toPairs_eq _ := rfl
  ofPairs_eq _ := rfl

/-- `CL Complex32` computes on pairs of `CL Float32`: the laws of `Complex32`, through `toHost`. -/
instance : ComplexPairArith CLFloat32 CLComplex32 where
  re_zero := by apply CLFloat32.ext; simp [RCOps.re]; rfl
  im_zero := by apply CLFloat32.ext; simp [RCOps.im]; rfl
  re_add z w := by apply CLFloat32.ext; simp [RCOps.re]; rfl
  im_add z w := by apply CLFloat32.ext; simp [RCOps.im]; rfl
  re_sub z w := by apply CLFloat32.ext; simp [RCOps.re]; rfl
  im_sub z w := by apply CLFloat32.ext; simp [RCOps.im]; rfl
  re_mul z w := by apply CLFloat32.ext; simp [RCOps.re, RCOps.im]; rfl
  im_mul z w := by apply CLFloat32.ext; simp [RCOps.re, RCOps.im]; rfl
  re_star z := by apply CLFloat32.ext; simp [RCOps.re]; rfl
  im_star z := by apply CLFloat32.ext; simp [RCOps.im]; rfl
  re_smul r z := by
    apply CLFloat32.ext
    show (CLComplex32.re (CLComplex32.rsmul r z)).toHost = (r * CLComplex32.re z).toHost
    simp
    rfl
  im_smul r z := by
    apply CLFloat32.ext
    show (CLComplex32.im (CLComplex32.rsmul r z)).toHost = (r * CLComplex32.im z).toHost
    simp
    rfl

/-- `CL Complex64` computes on pairs of `CL Float64`: the laws of `Complex64`, through `toHost`. -/
instance : ComplexPairArith CLFloat64 CLComplex64 where
  re_zero := by apply CLFloat64.ext; simp [RCOps.re]; rfl
  im_zero := by apply CLFloat64.ext; simp [RCOps.im]; rfl
  re_add z w := by apply CLFloat64.ext; simp [RCOps.re]; rfl
  im_add z w := by apply CLFloat64.ext; simp [RCOps.im]; rfl
  re_sub z w := by apply CLFloat64.ext; simp [RCOps.re]; rfl
  im_sub z w := by apply CLFloat64.ext; simp [RCOps.im]; rfl
  re_mul z w := by apply CLFloat64.ext; simp [RCOps.re, RCOps.im]; rfl
  im_mul z w := by apply CLFloat64.ext; simp [RCOps.re, RCOps.im]; rfl
  re_star z := by apply CLFloat64.ext; simp [RCOps.re]; rfl
  im_star z := by apply CLFloat64.ext; simp [RCOps.im]; rfl
  re_smul r z := by
    apply CLFloat64.ext
    show (CLComplex64.re (CLComplex64.rsmul r z)).toHost = (r * CLComplex64.re z).toHost
    simp
    rfl
  im_smul r z := by
    apply CLFloat64.ext
    show (CLComplex64.im (CLComplex64.rsmul r z)).toHost = (r * CLComplex64.im z).toHost
    simp
    rfl

/-! ### The operations of the element-wise maps -/

/-- The modulus of two moduli on the device, on the host values. -/
theorem Lemmas.toHost_absAB32 (a b : CLFloat32) :
    (CMap.absAB a b).toHost = CMap.absAB a.toHost b.toHost := by
  unfold CMap.absAB CMap.hfin CMap.hmax CMap.hmin
  simp only [CLFloat32.isInf_toHost, CLFloat32.isNaN_toHost, CLFloat32.lt_iff_toHost]
  split_ifs <;> simp_all [CLFloat32.toHost_ropsSqrt, BEq.beq]

/-- The modulus of two moduli on the device, on the host values. -/
theorem Lemmas.toHost_absAB64 (a b : CLFloat64) :
    (CMap.absAB a b).toHost = CMap.absAB a.toHost b.toHost := by
  unfold CMap.absAB CMap.hfin CMap.hmax CMap.hmin
  simp only [CLFloat64.isInf_toHost, CLFloat64.isNaN_toHost, CLFloat64.lt_iff_toHost]
  split_ifs <;> simp_all [CLFloat64.toHost_ropsSqrt, BEq.beq]

/-- `CL Complex32` computes the operations of a complex map on pairs of `CL Float32`: those of `Complex32`, through
`toHost`. -/
instance : ComplexPairMapArith CLFloat32 CLComplex32 where
  re_neg z := by apply CLFloat32.ext; simp [RCOps.re]; rfl
  im_neg z := by apply CLFloat32.ext; simp [RCOps.im]; rfl
  re_div z w := by apply CLFloat32.ext; simp [RCOps.re, RCOps.im, -Float32.neg_div]; rfl
  im_div z w := by apply CLFloat32.ext; simp [RCOps.re, RCOps.im, -Float32.neg_div]; rfl
  cabs_eq z := by
    apply CLFloat32.ext
    show (CLComplex32.abs z).toHost = (CMap.absAB (ROps.abs (RCOps.re z)) (ROps.abs (RCOps.im z))).toHost
    rw [Lemmas.toHost_absAB32, CLComplex32.toHost_abs, CLFloat32.toHost_ropsAbs,
      CLFloat32.toHost_ropsAbs, show (RCOps.re z).toHost = RCOps.re z.toHost from CLComplex32.toHost_re z,
      show (RCOps.im z).toHost = RCOps.im z.toHost from CLComplex32.toHost_im z]
    exact ComplexPairMapArith.cabs_eq (R := Float32) z.toHost

/-- `CL Complex64` computes the operations of a complex map on pairs of `CL Float64`. -/
instance : ComplexPairMapArith CLFloat64 CLComplex64 where
  re_neg z := by apply CLFloat64.ext; simp [RCOps.re]; rfl
  im_neg z := by apply CLFloat64.ext; simp [RCOps.im]; rfl
  re_div z w := by apply CLFloat64.ext; simp [RCOps.re, RCOps.im, -Float.neg_div]; rfl
  im_div z w := by apply CLFloat64.ext; simp [RCOps.re, RCOps.im, -Float.neg_div]; rfl
  cabs_eq z := by
    apply CLFloat64.ext
    show (CLComplex64.abs z).toHost = (CMap.absAB (ROps.abs (RCOps.re z)) (ROps.abs (RCOps.im z))).toHost
    rw [Lemmas.toHost_absAB64, CLComplex64.toHost_abs, CLFloat64.toHost_ropsAbs,
      CLFloat64.toHost_ropsAbs, show (RCOps.re z).toHost = RCOps.re z.toHost from CLComplex64.toHost_re z,
      show (RCOps.im z).toHost = RCOps.im z.toHost from CLComplex64.toHost_im z]
    exact ComplexPairMapArith.cabs_eq (R := Float64) z.toHost

/-- **The tensor algebra of `CL Complex32` by generated kernels** (`Cx.tensorRingOps`): every method is launches
of kernels on the buffers of `real[2]` of its operands, the same device memory. Not an instance (see the module
documentation). -/
@[reducible] def deviceCxRingOps32 : TensorRingOps (CLBuffer Complex32) CLComplex32 :=
  Cx.tensorRingOps (R := CLFloat32)

/-- **The tensor algebra of `CL Complex64` by generated kernels** (`Cx.tensorRingOps`). Not an instance. -/
@[reducible] def deviceCxRingOps64 : TensorRingOps (CLBuffer Complex64) CLComplex64 :=
  Cx.tensorRingOps (R := CLFloat64)

/-- **`deviceCxRingOps32` satisfies every law of `LawfulTensorRingOps`**: each method computes NumLean's `Vector`
specification on the device scalars (which are logically the host scalars). -/
theorem lawful_deviceCxRingOps32 :
    @LawfulTensorRingOps (CLBuffer Complex32) CLComplex32 _ _ _ _ deviceCxRingOps32 :=
  Cx.Lemmas.lawfulTensorRingOps (R := CLFloat32)

/-- **`deviceCxRingOps64` satisfies every law of `LawfulTensorRingOps`.** -/
theorem lawful_deviceCxRingOps64 :
    @LawfulTensorRingOps (CLBuffer Complex64) CLComplex64 _ _ _ _ deviceCxRingOps64 :=
  Cx.Lemmas.lawfulTensorRingOps (R := CLFloat64)

/-- **The tensor algebra of `CL Complex32` by NumLean's complex kernels with lanes** (`Cx.tensorRingOpsLanes` with
the table `OpenCL.Tuning.current.c32`): parallel reductions and matrix-vector products, register-blocked matrix
products with fused sums (`fused`: four chains of fused multiply-adds per entry, `Cx.fusedDot`, within the rounding
law). The instance of the library (`Kernel/RingInstance.lean`). -/
@[reducible] def deviceCxLanes32 : TensorRingOps (CLBuffer Complex32) CLComplex32 :=
  Cx.tensorRingOpsLanes (R := CLFloat32) OpenCL.Tuning.current.c32 true

/-- **The tensor algebra of `CL Complex64` by NumLean's complex kernels with lanes** (`Cx.tensorRingOpsLanes` with
the table `OpenCL.Tuning.current.c64`; by default `DeviceTune.c64`: the reductions with more groups from fewer
entries, since one group of complex `double` products is bound by the rate of one compute unit), and the matrix
products with fused sums (`fused`). -/
@[reducible] def deviceCxLanes64 : TensorRingOps (CLBuffer Complex64) CLComplex64 :=
  Cx.tensorRingOpsLanes (R := CLFloat64) OpenCL.Tuning.current.c64 true

/-- **The rounding laws of `deviceCxLanes32`**: NumLean's `Cx.Lemmas.lawfulRoundingComplexTensorRingOpsLanes` at
the device scalars (adding a zero is exact on `CL Float32`: `addZeroExact32`). -/
theorem lawfulRounding_deviceCxLanes32 :
    @LawfulRoundingComplexTensorRingOps (CLBuffer Complex32) CLComplex32 CLFloat32 _ _ _ _ _ deviceCxLanes32 :=
  Cx.Lemmas.lawfulRoundingComplexTensorRingOpsLanes addZeroExact32 OpenCL.Tuning.current.c32 true

/-- **The rounding laws of `deviceCxLanes64`.** -/
theorem lawfulRounding_deviceCxLanes64 :
    @LawfulRoundingComplexTensorRingOps (CLBuffer Complex64) CLComplex64 CLFloat64 _ _ _ _ _ deviceCxLanes64 :=
  Cx.Lemmas.lawfulRoundingComplexTensorRingOpsLanes addZeroExact64 OpenCL.Tuning.current.c64 true

end KernelLang

end NumLean
