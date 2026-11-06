module

public import NumLeanOpenCL.Data.CLTensor.SoftMax
public import NumLeanOpenCL.Data.CLTensor.SoftMax64

/-!
# `CLTensor.maxEntry`, `sumExpSub`, `logSumExp`, `softmax` on `(CL Float32)^[n + 1]` and `(CL Float64)^[n + 1]`

The user-facing names of the max and softmax family. The implementations are per type,
`CLTensor.F32.*` (`MaxEntry.lean`, `SoftMax.lean`) and `CLTensor.F64.*` (`MaxEntry64.lean`, `SoftMax64.lean`),
with their logical bodies and host-image theorems there (`CLTensor.F32.toHost_softmax`, …). The class
`CLRealTensorOps KCL` picks them by the device type, so `CLTensor.maxEntry x` elaborates from the type of `x`
alone, and each name unfolds to the per-type definition by `rfl` (`maxEntry_float32`, …).

`CLTensor.maxEntry_eq`: on both types the device max is NumLean's `Tensor.maxEntry`, bit for bit.
-/

public section

namespace NumLean

open Tensor

/-- The max and softmax family for the device type `KCL` (`CLFloat32`, `CLFloat64`). -/
class CLRealTensorOps (KCL : Type) {Ks : Type} [HasDefaultFlatRepr KCL Ks] [ArrayType Ks KCL]
    [ROps KCL] where
  /-- The maximum under `ROps.max` (NaN-propagating), as a pending device scalar. -/
  maxEntry {n : Nat} : Tensor KCL (Fin (n + 1)) → KCL
  /-- `Σ exp (x[i] - m)` in the reduction tree. -/
  sumExpSub {n : Nat} : Tensor KCL (Fin (n + 1)) → KCL → KCL
  /-- `m + log (Σ exp (x[i] - m))`, `m = maxEntry x`. -/
  logSumExp {n : Nat} : Tensor KCL (Fin (n + 1)) → KCL
  /-- `exp (x[i] - m) / s`, `m = maxEntry x`, `s = sumExpSub x m`. -/
  softmax {n : Nat} : Tensor KCL (Fin (n + 1)) → Tensor KCL (Fin (n + 1))
  /-- The device max is NumLean's sequential `Tensor.maxEntry`, exactly. -/
  maxEntry_eq {n : Nat} (x : Tensor KCL (Fin (n + 1))) : maxEntry x = Tensor.maxEntry x

instance : CLRealTensorOps CLFloat32 where
  maxEntry x := CLTensor.F32.maxEntry x
  sumExpSub x m := CLTensor.F32.sumExpSub x m
  logSumExp x := CLTensor.F32.logSumExp x
  softmax x := CLTensor.F32.softmax x
  maxEntry_eq x := CLTensor.F32.maxEntry_eq x

instance : CLRealTensorOps CLFloat64 where
  maxEntry x := CLTensor.F64.maxEntry x
  sumExpSub x m := CLTensor.F64.sumExpSub x m
  logSumExp x := CLTensor.F64.logSumExp x
  softmax x := CLTensor.F64.softmax x
  maxEntry_eq x := CLTensor.F64.maxEntry_eq x

namespace CLTensor

variable {KCL : Type} {Ks : Type} [HasDefaultFlatRepr KCL Ks] [ArrayType Ks KCL]
  [ROps KCL] [CLRealTensorOps KCL]

/-- The maximum of the entries of a nonempty device vector under `ROps.max` (NaN-propagating): equal to
`Tensor.maxEntry` (`maxEntry_eq`); 2 kernel launches and a pending device scalar, no sync. -/
@[expose] def maxEntry {n : Nat} (x : Tensor KCL (Fin (n + 1))) : KCL := CLRealTensorOps.maxEntry x

/-- `Σ exp (x[i] - m)` in the reduction tree; 2 kernel launches and a pending device scalar, no sync. -/
@[expose] def sumExpSub {n : Nat} (x : Tensor KCL (Fin (n + 1))) (m : KCL) : KCL :=
  CLRealTensorOps.sumExpSub x m

/-- Max-shifted `logsumexp` on the device; 6 kernel launches and a pending device scalar, no sync. -/
@[expose] def logSumExp {n : Nat} (x : Tensor KCL (Fin (n + 1))) : KCL := CLRealTensorOps.logSumExp x

/-- Max-shifted `softmax` on the device; 5 kernel launches, in place for an exclusive `x`, no sync. -/
@[expose] def softmax {n : Nat} (x : Tensor KCL (Fin (n + 1))) : Tensor KCL (Fin (n + 1)) :=
  CLRealTensorOps.softmax x

/-- **The device max is NumLean's `Tensor.maxEntry`**, bit for bit. -/
theorem maxEntry_eq {n : Nat} (x : Tensor KCL (Fin (n + 1))) : maxEntry x = Tensor.maxEntry x :=
  CLRealTensorOps.maxEntry_eq x

end CLTensor

namespace CLTensor

theorem maxEntry_float32 {n : Nat} (x : (CL Float32)^[n + 1]) : maxEntry x = F32.maxEntry x := rfl
theorem sumExpSub_float32 {n : Nat} (x : (CL Float32)^[n + 1]) (m : CL Float32) :
    sumExpSub x m = F32.sumExpSub x m := rfl
theorem logSumExp_float32 {n : Nat} (x : (CL Float32)^[n + 1]) : logSumExp x = F32.logSumExp x := rfl
theorem softmax_float32 {n : Nat} (x : (CL Float32)^[n + 1]) : softmax x = F32.softmax x := rfl

theorem maxEntry_float64 {n : Nat} (x : (CL Float64)^[n + 1]) : maxEntry x = F64.maxEntry x := rfl
theorem sumExpSub_float64 {n : Nat} (x : (CL Float64)^[n + 1]) (m : CL Float64) :
    sumExpSub x m = F64.sumExpSub x m := rfl
theorem logSumExp_float64 {n : Nat} (x : (CL Float64)^[n + 1]) : logSumExp x = F64.logSumExp x := rfl
theorem softmax_float64 {n : Nat} (x : (CL Float64)^[n + 1]) : softmax x = F64.softmax x := rfl

end CLTensor

end NumLean
