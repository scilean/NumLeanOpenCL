/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Tensor.ArrayType
public import NumLean.Tensor.HasFlatRepr

/-!
# `Tensor.toHost` and `Tensor.ofHost`: one bulk transfer each

`Tensor.toHost : Tensor XCL I → Tensor X I` and `Tensor.ofHost : Tensor X I → Tensor XCL I` move the
flat storage of a tensor between the host `Buffer K` and the device `CLBuffer K`, for any element
`X` stored in `Buffer K` whose device version `XCL` is stored in `CLBuffer K` with the same width
`nX` (a scalar, a nested tensor, a product). Each is a single transfer and never works per element:

* `toHost` is one `CLBuffer.toBuffer`: 1 sync and the bytes down (nothing for size 0);
* `ofHost` is one `CLBuffer.ofBuffer`: 1 allocation and the bytes up, 0 syncs.

The element type is not determined by the argument alone: `X` comes from the expected type, or is
given as `Tensor.toHost (X := Float32) x`. The laws are element-wise against `toDevice`/`toHost`:
`getComp_getElem_toHost`, `getComp_getElem_ofHost` for every width, and `getElem_toHost`, `getElem_ofHost` for
scalar elements. `OpenCLType (Tensor X I) (Tensor XCL I)` makes `CL (Float32^[n]) = (CL
Float32)^[n]`, and so on for nested and product elements.
-/

public section

namespace NumLean

namespace Tensor

section Generic

variable {X XCL I K KCL : Type} {n nX nI : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr X (Buffer K)] [HasFlatRepr X (Buffer K) nX]
  [HasDefaultFlatRepr XCL (CLBuffer K)] [HasFlatRepr XCL (CLBuffer K) nX] [IndexType I nI]

/-- The tensor on the host: one download of the whole storage (1 sync, the bytes down; nothing for
size 0). `X` is the host element type, taken from the expected type. -/
@[expose] def toHost (x : Tensor XCL I) : Tensor X I :=
  ⟨x.data.toBuffer, by
    have h := x.size_data
    rw [CLScalar.arraySize_eq] at h
    rw [← h]
    exact CLBuffer.size_toBuffer x.data⟩

/-- The tensor on the device: one upload of the whole storage (1 allocation, the bytes up, 0
syncs). `XCL` is the device element type, taken from the expected type. -/
@[expose] def ofHost (x : Tensor X I) : Tensor XCL I :=
  ⟨CLBuffer.ofBuffer x.data, by
    have h := x.size_data
    rw [CLScalar.arraySize_eq]
    rw [← h]
    exact CLBuffer.size_ofBuffer x.data⟩

@[simp] theorem data_toHost (x : Tensor XCL I) :
    (toHost (X := X) x).data = x.data.toBuffer := rfl

@[simp] theorem data_ofHost (x : Tensor X I) :
    (ofHost (XCL := XCL) x).data = CLBuffer.ofBuffer x.data := rfl

@[simp] theorem toHost_ofHost (x : Tensor X I) : toHost (X := X) (ofHost (XCL := XCL) x) = x := by
  cases x
  simp [toHost, ofHost]

@[simp] theorem ofHost_toHost (x : Tensor XCL I) :
    ofHost (XCL := XCL) (toHost (X := X) x) = x := by
  cases x
  simp [toHost, ofHost]

/-- Component `j` of element `i` on the host is the host value of the device component. -/
theorem getComp_getElem_toHost (x : Tensor XCL I) (i : I) (j : Nat) (hj : j < nX) :
    HasFlatRepr.getComp (Ks := Buffer K) (toHost (X := X) x)[i] j hj =
      OpenCLType.toHost (HasFlatRepr.getComp (Ks := CLBuffer K) x[i] j hj) := by
  simp only [Lemmas.getComp_getElem_eq_get, data_toHost]
  rw [CLScalar.arrayGet_eq]
  simp [ArrayType.get]

/-- Component `j` of element `i` on the device is the device value of the host component. -/
theorem getComp_getElem_ofHost (x : Tensor X I) (i : I) (j : Nat) (hj : j < nX) :
    HasFlatRepr.getComp (Ks := CLBuffer K) (ofHost (XCL := XCL) x)[i] j hj =
      OpenCLType.toDevice (HasFlatRepr.getComp (Ks := Buffer K) x[i] j hj) := by
  simp only [Lemmas.getComp_getElem_eq_get, data_ofHost]
  rw [CLScalar.arrayGet_eq]
  simp [ArrayType.get]

end Generic

section Scalar

variable {I K KCL : Type} {n nI : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]
  [IndexType I nI]

/-- For scalar elements, `x[i]` on the host is the host value of the device scalar `x[i]`. -/
theorem getElem_toHost (x : Tensor (CL K) I) (i : I) :
    (toHost (X := K) x)[i] = OpenCLType.toHost x[i] := by
  have e : ∀ y : Tensor K I, y[i] = HasFlatRepr.getComp (Ks := Buffer K) y[i] 0 (by omega) :=
    fun _ => rfl
  have e' : x[i] = HasFlatRepr.getComp (Ks := CLBuffer K) x[i] 0 (by omega) := rfl
  rw [e, e', getComp_getElem_toHost]

/-- For scalar elements, `x[i]` on the device is the device scalar of the host value `x[i]`. -/
theorem getElem_ofHost (x : Tensor K I) (i : I) :
    (ofHost (XCL := CL K) x)[i] = OpenCLType.toDevice x[i] := by
  have e : ∀ y : Tensor (CL K) I, y[i] = HasFlatRepr.getComp (Ks := CLBuffer K) y[i] 0 (by omega) :=
    fun _ => rfl
  have e' : x[i] = HasFlatRepr.getComp (Ks := Buffer K) x[i] 0 (by omega) := rfl
  rw [e, e', getComp_getElem_ofHost]

end Scalar

end Tensor

section Instance

/-- Tensors transfer in bulk: `toDevice` is one upload and `toHost` one download of the flat storage.
`CL (Float32^[n]) = (CL Float32)^[n]`, and likewise for nested elements (and products, once they
have an `OpenCLType`). The hypothesis `OpenCLType X XCL` only determines the device element type `XCL`
for instance search (it is an `outParam` of that class); it is not used. -/
instance {X XCL I K KCL : Type} {n nX nI : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL]
    [CLScalar K (CL K)] [OpenCLType X XCL] [HasDefaultFlatRepr X (Buffer K)]
    [HasFlatRepr X (Buffer K) nX] [HasDefaultFlatRepr XCL (CLBuffer K)]
    [HasFlatRepr XCL (CLBuffer K) nX] [IndexType I nI] :
    OpenCLType (Tensor X I) (Tensor XCL I) where
  toDevice := Tensor.ofHost
  toHost := Tensor.toHost
  toHost_toDevice := Tensor.toHost_ofHost
  toDevice_toHost := Tensor.ofHost_toHost

end Instance

end NumLean
