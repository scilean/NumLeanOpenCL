/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Unsafe.Launch
public import NumLeanOpenCL.Data.Tensor
public import NumLean.Scalar.RCOps
public import NumLean.Interface.ArrayType

/-!
# Run-time bodies: a device buffer of complex scalars read as the device buffer of their parts

Unsafe code, the `@[implemented_by]` bodies of `Kernel/Complex.lean`: `toPairsImpl` and `ofPairsImpl` are the
device buffer `d` with its element type changed, **the same `cl_mem`** (`CLBuffer.reinterpretObj`: no copy, no
allocation, no OpenCL call). What makes it the right body for the two maps of `PairStorage` is stated where it
is attached (`Kernel/Complex.lean`).
-/

public section

namespace NumLean.KernelLang

open NumLean

-- The two bodies take the binders of the definitions they are attached to (`implemented_by` compares the types).

/-- Run-time body of `CLBuffer.toPairs`: the device buffer `d` of elements of `K` as a device buffer of elements
of `R`, on the same memory. -/
unsafe def toPairsImpl {R K RCL KCL : Type} {n nK : Nat} [ByteRepr R n] [NeZero n] [ByteRepr K nK] [NeZero nK]
    [FieldOps RCL] [RCOps RCL KCL] [ArrayType (CLBuffer R) RCL] [ArrayType (CLBuffer K) KCL]
    (d : CLBuffer K) : CLBuffer R :=
  CLBuffer.ofObj R (CLBuffer.reinterpretObj d.toObj n)

/-- Run-time body of `CLBuffer.ofPairs`: the device buffer `d` of elements of `R` as a device buffer of elements
of `K`, on the same memory. -/
unsafe def ofPairsImpl {R K RCL KCL : Type} {n nK : Nat} [ByteRepr R n] [NeZero n] [ByteRepr K nK] [NeZero nK]
    [FieldOps RCL] [RCOps RCL KCL] [ArrayType (CLBuffer R) RCL] [ArrayType (CLBuffer K) KCL]
    (d : CLBuffer R) : CLBuffer K :=
  CLBuffer.ofObj K (CLBuffer.reinterpretObj d.toObj nK)

end NumLean.KernelLang
