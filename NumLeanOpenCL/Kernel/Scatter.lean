/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Kernel.Complex
public import NumLeanOpenCL.Data.Ring.Scatter
public import NumLean.Kernel.Ops.ScatterAddLemmas
public import NumLean.Kernel.Host.Complex.ScatterAddLemmas

/-!
# The ordered scatter-add of the device scalars: NumLean's kernel language

The instances `TensorScatterAddOps (CLBuffer K) (CL K)` of the library, for the four scalars, are NumLean's
ordered scatter-add by one launch (`Ops.scatterAdd`: the store kernel `scatterRedN`, one work item per
destination, its contributions in the order of the indices) wherever its plan applies:

* `scatterAddD fb src srcMap dst dstMap`: **`Ops.scatterAdd`** when `ScatterAdd.ok` holds of the normalised
  axes of the two layouts (at most one axis along which the destination does not move, the others injective);
  else `fb`;
* the real instances (`instTensorScatterAddOpsCLFloat32`, `…64`): `scatterAddD` with the hand-written kernel
  `CLScalar.tensorScatterAdd` as `fb`: **where NumLean has no kernel** (two summed axes the normalisation cannot
  merge, overlapping destination strides such as `i + j`), the hand-written kernel runs; a recorded gap
  (`docs/design/kernels.md`);
* the complex instances (`instTensorScatterAddOpsCLComplex32`, `…64`): NumLean's `Cx.scatterAddVia`, the real
  scatter-add of the device on the real parts, then on the imaginary parts (two launches, the same memory read as
  `real[2]`).

**The laws are exact** (`LawfulTensorScatterAddOps`): both branches compute `Vector.tensorScatterAdd`, the
additions into one destination in the order of the indices (`Ops.Lemmas.toVector_scatterAdd`,
`CLScalar.toVector_tensorScatterAdd`), and the complex instances by `Cx.Lemmas.toVector_scatterAddVia`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

section Real

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] {q : Rank} {shape : Shape q}

/-- **The ordered scatter-add by NumLean's kernel where its plan applies**, else by `fb`. -/
def scatterAddD (fb : {m n : Nat} → R^[n] → Layout shape h(n) → R^[m] → Layout shape h(m) → R^[m]) {m n : Nat}
    (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m]) (dstMap : Layout shape h(m)) : R^[m] :=
  if hA : ScatterAdd.ok (Layout.axes2 srcMap dstMap) = true then Ops.scatterAdd src srcMap dst dstMap hA
  else fb src srcMap dst dstMap

/-- **`scatterAddD` is the ordered scatter-add** when `fb` is. -/
theorem Lemmas.toVector_scatterAddD
    (fb : {m n : Nat} → R^[n] → Layout shape h(n) → R^[m] → Layout shape h(m) → R^[m])
    (hfb : ∀ {m n : Nat} (s : R^[n]) (sm : Layout shape h(n)) (d : R^[m]) (dm : Layout shape h(m)),
      (fb s sm d dm).toVector = Vector.tensorScatterAdd s.toVector sm d.toVector dm)
    {m n : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m]) (dstMap : Layout shape h(m)) :
    (scatterAddD fb src srcMap dst dstMap).toVector = Vector.tensorScatterAdd src.toVector srcMap dst.toVector dstMap := by
  unfold scatterAddD
  split
  · exact Ops.Lemmas.toVector_scatterAdd _ _ _ _ _
  · exact hfb _ _ _ _

end Real

/-- The ordered scatter-add of `CL Float32`: NumLean's kernel, the hand-written kernel where it has none. -/
def scatterAddCL32 {q : Rank} {shape : Shape q} {m n : Nat} (src : CLFloat32^[n]) (srcMap : Layout shape h(n))
    (dst : CLFloat32^[m]) (dstMap : Layout shape h(m)) : CLFloat32^[m] :=
  scatterAddD (fun s sm d dm => CLScalar.tensorScatterAdd (K := Float32) s sm d dm) src srcMap dst dstMap

/-- The ordered scatter-add of `CL Float64`: NumLean's kernel, the hand-written kernel where it has none. -/
def scatterAddCL64 {q : Rank} {shape : Shape q} {m n : Nat} (src : CLFloat64^[n]) (srcMap : Layout shape h(n))
    (dst : CLFloat64^[m]) (dstMap : Layout shape h(m)) : CLFloat64^[m] :=
  scatterAddD (fun s sm d dm => CLScalar.tensorScatterAdd (K := Float64) s sm d dm) src srcMap dst dstMap

/-- **The ordered scatter-add of `CL Float32`** (see the module documentation). -/
instance (priority := high) instTensorScatterAddOpsCLFloat32 : TensorScatterAddOps (CLBuffer Float32) CLFloat32 where
  tensorScatterAdd := scatterAddCL32

/-- **The ordered scatter-add of `CL Float64`.** -/
instance (priority := high) instTensorScatterAddOpsCLFloat64 : TensorScatterAddOps (CLBuffer Float64) CLFloat64 where
  tensorScatterAdd := scatterAddCL64

/-- **The ordered scatter-add of `CL Complex32`**: the real one on the parts (`Cx.scatterAddVia`). -/
instance (priority := high) instTensorScatterAddOpsCLComplex32 :
    TensorScatterAddOps (CLBuffer Complex32) CLComplex32 where
  tensorScatterAdd src srcMap dst dstMap :=
    Cx.scatterAddVia (R := CLFloat32) (Rs := CLBuffer Float32) scatterAddCL32 src srcMap dst dstMap

/-- **The ordered scatter-add of `CL Complex64`**: the real one on the parts (`Cx.scatterAddVia`). -/
instance (priority := high) instTensorScatterAddOpsCLComplex64 :
    TensorScatterAddOps (CLBuffer Complex64) CLComplex64 where
  tensorScatterAdd src srcMap dst dstMap :=
    Cx.scatterAddVia (R := CLFloat64) (Rs := CLBuffer Float64) scatterAddCL64 src srcMap dst dstMap

/-- The scatter-add of `CL Float32` is exact. -/
instance lawfulScatterCLFloat32 : LawfulTensorScatterAddOps (CLBuffer Float32) CLFloat32 where
  toVector_tensorScatterAdd src srcMap dst dstMap :=
    Lemmas.toVector_scatterAddD _ (fun s sm d dm => CLScalar.toVector_tensorScatterAdd s sm d dm) src srcMap dst dstMap

/-- The scatter-add of `CL Float64` is exact. -/
instance lawfulScatterCLFloat64 : LawfulTensorScatterAddOps (CLBuffer Float64) CLFloat64 where
  toVector_tensorScatterAdd src srcMap dst dstMap :=
    Lemmas.toVector_scatterAddD _ (fun s sm d dm => CLScalar.toVector_tensorScatterAdd s sm d dm) src srcMap dst dstMap

/-- The scatter-add of `CL Complex32` is exact. -/
instance lawfulScatterCLComplex32 : LawfulTensorScatterAddOps (CLBuffer Complex32) CLComplex32 where
  toVector_tensorScatterAdd src srcMap dst dstMap :=
    Cx.Lemmas.toVector_scatterAddVia (R := CLFloat32) (Rs := CLBuffer Float32) scatterAddCL32
      (fun s sm d dm => Lemmas.toVector_scatterAddD _
        (fun s sm d dm => CLScalar.toVector_tensorScatterAdd s sm d dm) s sm d dm) src srcMap dst dstMap

/-- The scatter-add of `CL Complex64` is exact. -/
instance lawfulScatterCLComplex64 : LawfulTensorScatterAddOps (CLBuffer Complex64) CLComplex64 where
  toVector_tensorScatterAdd src srcMap dst dstMap :=
    Cx.Lemmas.toVector_scatterAddVia (R := CLFloat64) (Rs := CLBuffer Float64) scatterAddCL64
      (fun s sm d dm => Lemmas.toVector_scatterAddD _
        (fun s sm d dm => CLScalar.toVector_tensorScatterAdd s sm d dm) s sm d dm) src srcMap dst dstMap

end NumLean.KernelLang
