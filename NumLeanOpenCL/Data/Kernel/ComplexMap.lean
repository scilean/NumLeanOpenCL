/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Kernel.Map
public import NumLeanOpenCL.Kernel.Complex
public import NumLean.Kernel.Ops.ComplexMap
public import NumLean.Kernel.Ops.ComplexMapLemmas
public import NumLean.Interface.ComplexTensorKernel

/-!
# Complex kernel maps: NumLean's `ComplexTensorKernelOps` on device tensors

`Tensor.cmap`, `czipWith`, `cmapMax`, `cmapSum` on `(CL Complex32)^[n]` and `(CL Complex64)^[n]`
(`instComplexTensorKernelOpsCL32`, `instComplexTensorKernelOpsCL64`). **Every method is NumLean's kernel language**
on the parts of the complex entries (`PairStorage` of `Kernel/Complex.lean`: the same device memory read as reals),
launched by the instance `KernelOps (CL R)` of this library; no trusted code beyond that launch and the
reinterpretation of `PairStorage`.

* `tensorMap`, `tensorZip`: one launch in place of the kernel of the tree on pairs (`KernelLang.Ops.cmap`, `czip`);
  exactly `Vector.tensorMap f` for a complex scalar that computes on pairs (`ComplexPairMapArith`, given here for
  the device scalars from the host's: `CLKernel.Lemmas.toVector_tensorCMap32`, …);
* `tensorMapMax`: the real tree at the entries gathered into a fresh real tensor in parallel (`Ops.gatherRealMap`), then the
  left fold of `ROps.max` over it by segments (`Ops.mapMaxSeg2` of the tree `var 0`, as for the real scalars,
  `Data/Kernel/Map.lean`): exactly the fold of the law (`CLKernel.Lemmas.tensorCMapMax_eq_foldl32`, …);
* `tensorMapSum`: the gather, then the device's sum of real tensors (`TensorRingOps.tensorSum`, rounding law).

`CMapCode₁`, `CMapCode₂`: the code of a tree at a call site of `Tensor.cmap`, `czipWith` (the launch inlined there:
see `Data/Kernel/Map.lean`).

The hand-written kernels of `opencl/kcmap.cl` (the printed trees) are kept as a reference
(`HandWritten/ComplexMap.lean`).
-/

public section

namespace NumLean

open Tensor KernelLang

/-! ### The device complex scalars compute the operations of a complex map on pairs -/

/-- The modulus of two moduli on the device, on the host values. -/
theorem CLKernel.Lemmas.toHost_absAB32 (a b : CLFloat32) :
    (CMap.absAB a b).toHost = CMap.absAB a.toHost b.toHost := by
  unfold CMap.absAB CMap.hfin CMap.hmax CMap.hmin
  simp only [CLFloat32.isInf_toHost, CLFloat32.isNaN_toHost, CLFloat32.lt_iff_toHost]
  split_ifs <;> simp_all [CLFloat32.toHost_ropsSqrt, BEq.beq]

/-- The modulus of two moduli on the device, on the host values. -/
theorem CLKernel.Lemmas.toHost_absAB64 (a b : CLFloat64) :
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
    rw [CLKernel.Lemmas.toHost_absAB32, CLComplex32.toHost_abs, CLFloat32.toHost_ropsAbs,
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
    rw [CLKernel.Lemmas.toHost_absAB64, CLComplex64.toHost_abs, CLFloat64.toHost_ropsAbs,
      CLFloat64.toHost_ropsAbs, show (RCOps.re z).toHost = RCOps.re z.toHost from CLComplex64.toHost_re z,
      show (RCOps.im z).toHost = RCOps.im z.toHost from CLComplex64.toHost_im z]
    exact ComplexPairMapArith.cabs_eq (R := Float64) z.toHost

/-- **The complex element-wise maps and real map-reductions of `CL Complex32`**: launches of NumLean's kernels on
the parts of the entries (see the module documentation). -/
instance (priority := high) instComplexTensorKernelOpsCL32 :
    ComplexTensorKernelOps (CLBuffer Complex32) CLComplex32 (R := CLFloat32) where
  tensorMap _ k rparams cparams _ _ _ _ xs xmap hx := Ops.cmap k rparams cparams xs xmap hx
  tensorZip _ k rparams cparams _ _ _ _ _ xs xmap hx ys ymap := Ops.czip k rparams cparams xs xmap hx ys ymap
  tensorMapMax _ k rparams cparams _ m _ xs xmap :=
    Ops.mapMaxSeg2 (CLKernel.segLen (m + 1)) (CLKernel.segLen (m + 1)) (.var 0 : MapExpr CLFloat32 1 0) ![]
      (Ops.gatherRealMap k rparams cparams xs xmap) (Layout.id h(m + 1))
  tensorMapSum _ k rparams cparams _ _ _ _ xs xmap :=
    TensorRingOps.tensorSum (Ops.gatherRealMap k rparams cparams xs xmap) (Layout.id _)

/-- **The code of the complex map of a tree at a call site, `CL Complex32`**: the launch of the instance, inlined. -/
@[inline] instance instCMapCode₁CL32 {nrparam ncparam : Nat} (k : ComplexMapExpr CLFloat32 CLComplex32 1 nrparam ncparam) :
    CMapCode₁ (CLBuffer Complex32) k :=
  ⟨some ⟨fun _ rparams cparams _ _ _ _ xs xmap hx => Ops.cmap k rparams cparams xs xmap hx,
    fun f rparams cparams hk _ _ _ xs xmap hx => Ops.Lemmas.toVector_cmap k rparams cparams f hk xs xmap hx⟩⟩

/-- **The code of the complex zip of a tree at a call site, `CL Complex32`**. -/
@[inline] instance instCMapCode₂CL32 {nrparam ncparam : Nat} (k : ComplexMapExpr CLFloat32 CLComplex32 2 nrparam ncparam) :
    CMapCode₂ (CLBuffer Complex32) k :=
  ⟨some ⟨fun _ rparams cparams _ _ _ _ _ xs xmap hx ys ymap => Ops.czip k rparams cparams xs xmap hx ys ymap,
    fun f rparams cparams hk _ _ _ _ xs xmap hx ys ymap =>
      Ops.Lemmas.toVector_czip k rparams cparams f hk xs xmap hx ys ymap⟩⟩

/-- **The complex map of `CL Complex32` is `Vector.tensorMap f`**, in the model of the device scalars. -/
theorem CLKernel.Lemmas.toVector_tensorCMap32 {nrparam ncparam : Nat} (f : CLComplex32 → CLComplex32)
    (k : ComplexMapExpr CLFloat32 CLComplex32 1 nrparam ncparam) (rparams : Fin nrparam → CLFloat32)
    (cparams : Fin ncparam → CLComplex32) (hk : IsComplexMap₁ k rparams cparams f) {r : Rank} {n : Nat}
    {shape : Shape r} (xs : CLComplex32^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) :
    (ComplexTensorKernelOps.tensorMap (Ks := CLBuffer Complex32) f k rparams cparams hk xs xmap hx).toVector
      = Vector.tensorMap f xs.toVector xmap hx :=
  Ops.Lemmas.toVector_cmap k rparams cparams f hk xs xmap hx

/-- **The complex zip of `CL Complex32` is `Vector.tensorZip f`**. -/
theorem CLKernel.Lemmas.toVector_tensorCZip32 {nrparam ncparam : Nat} (f : CLComplex32 → CLComplex32 → CLComplex32)
    (k : ComplexMapExpr CLFloat32 CLComplex32 2 nrparam ncparam) (rparams : Fin nrparam → CLFloat32)
    (cparams : Fin ncparam → CLComplex32) (hk : IsComplexMap₂ k rparams cparams f) {r : Rank} {m n : Nat}
    {shape : Shape r} (xs : CLComplex32^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective)
    (ys : CLComplex32^[m]) (ymap : Layout shape h(m)) :
    (ComplexTensorKernelOps.tensorZip (Ks := CLBuffer Complex32) f k rparams cparams hk xs xmap hx ys ymap).toVector
      = Vector.tensorZip f xs.toVector xmap hx ys.toVector ymap :=
  Ops.Lemmas.toVector_czip k rparams cparams f hk xs xmap hx ys ymap

/-- **The maximum of `CL Complex32` is the left fold of the law of `tensorMapMax`**, exactly. -/
theorem CLKernel.Lemmas.tensorCMapMax_eq_foldl32 {nrparam ncparam : Nat} (f : CLComplex32 → CLFloat32)
    (k : RealMapExpr CLFloat32 CLComplex32 1 nrparam ncparam) (rparams : Fin nrparam → CLFloat32)
    (cparams : Fin ncparam → CLComplex32) (hk : IsRealMap₁ k rparams cparams f) {m n : Nat}
    (xs : CLComplex32^[n]) (xmap : Layout h(m + 1) h(n)) :
    ComplexTensorKernelOps.tensorMapMax (Ks := CLBuffer Complex32) f k rparams cparams hk xs xmap
      = Fin.foldl m (fun acc i => ROps.max acc (f (xs.atLayout xmap (FinHTuple.ofFin i.succ))))
          (f (xs.atLayout xmap (FinHTuple.ofFin 0))) := by
  refine (Ops.Lemmas.mapMaxSeg2_eq_foldl OpenCL.Spec.CLFloat32.rmax_assoc _ _ (.var 0 : MapExpr CLFloat32 1 0) ![]
    (fun v => v) (fun _ => rfl) _ _).trans ?_
  have e : ∀ t : Fin (m + 1), (Ops.gatherRealMap k rparams cparams xs xmap).atLayout (Layout.id h(m + 1)) (FinHTuple.ofFin t)
      = f (xs.atLayout xmap (FinHTuple.ofFin t)) := fun t =>
    (Tensor.Lemmas.atLayout_id_ofFin _ t).trans (Ops.Lemmas.getElem_gatherRealMap_eq k rparams cparams f hk xs xmap t)
  simp only [e]

/-- **The sum of `CL Complex32` is the device's sum of the gathered real entries**, whose entry `t` is `f` of the
entry of the layout at `fromFin t` (NumLean's `Ops.Lemmas.getElem_gatherRealMap_eq`). -/
theorem CLKernel.Lemmas.tensorCMapSum_eq32 {nrparam ncparam : Nat} (f : CLComplex32 → CLFloat32)
    (k : RealMapExpr CLFloat32 CLComplex32 1 nrparam ncparam) (rparams : Fin nrparam → CLFloat32)
    (cparams : Fin ncparam → CLComplex32) (hk : IsRealMap₁ k rparams cparams f) {r : Rank} {n : Nat}
    {shape : Shape r} (xs : CLComplex32^[n]) (xmap : Layout shape h(n)) :
    ComplexTensorKernelOps.tensorMapSum (Ks := CLBuffer Complex32) f k rparams cparams hk xs xmap
      = TensorRingOps.tensorSum (Ks := CLBuffer Float32) (Ops.gatherRealMap k rparams cparams xs xmap) (Layout.id _) :=
  rfl

/-- **The complex element-wise maps and real map-reductions of `CL Complex64`**: launches of NumLean's kernels on
the parts of the entries (see the module documentation). -/
instance (priority := high) instComplexTensorKernelOpsCL64 :
    ComplexTensorKernelOps (CLBuffer Complex64) CLComplex64 (R := CLFloat64) where
  tensorMap _ k rparams cparams _ _ _ _ xs xmap hx := Ops.cmap k rparams cparams xs xmap hx
  tensorZip _ k rparams cparams _ _ _ _ _ xs xmap hx ys ymap := Ops.czip k rparams cparams xs xmap hx ys ymap
  tensorMapMax _ k rparams cparams _ m _ xs xmap :=
    Ops.mapMaxSeg2 (CLKernel.segLen (m + 1)) (CLKernel.segLen (m + 1)) (.var 0 : MapExpr CLFloat64 1 0) ![]
      (Ops.gatherRealMap k rparams cparams xs xmap) (Layout.id h(m + 1))
  tensorMapSum _ k rparams cparams _ _ _ _ xs xmap :=
    TensorRingOps.tensorSum (Ops.gatherRealMap k rparams cparams xs xmap) (Layout.id _)

/-- **The code of the complex map of a tree at a call site, `CL Complex64`**: the launch of the instance, inlined. -/
@[inline] instance instCMapCode₁CL64 {nrparam ncparam : Nat} (k : ComplexMapExpr CLFloat64 CLComplex64 1 nrparam ncparam) :
    CMapCode₁ (CLBuffer Complex64) k :=
  ⟨some ⟨fun _ rparams cparams _ _ _ _ xs xmap hx => Ops.cmap k rparams cparams xs xmap hx,
    fun f rparams cparams hk _ _ _ xs xmap hx => Ops.Lemmas.toVector_cmap k rparams cparams f hk xs xmap hx⟩⟩

/-- **The code of the complex zip of a tree at a call site, `CL Complex64`**. -/
@[inline] instance instCMapCode₂CL64 {nrparam ncparam : Nat} (k : ComplexMapExpr CLFloat64 CLComplex64 2 nrparam ncparam) :
    CMapCode₂ (CLBuffer Complex64) k :=
  ⟨some ⟨fun _ rparams cparams _ _ _ _ _ xs xmap hx ys ymap => Ops.czip k rparams cparams xs xmap hx ys ymap,
    fun f rparams cparams hk _ _ _ _ xs xmap hx ys ymap =>
      Ops.Lemmas.toVector_czip k rparams cparams f hk xs xmap hx ys ymap⟩⟩

/-- **The complex map of `CL Complex64` is `Vector.tensorMap f`**, in the model of the device scalars. -/
theorem CLKernel.Lemmas.toVector_tensorCMap64 {nrparam ncparam : Nat} (f : CLComplex64 → CLComplex64)
    (k : ComplexMapExpr CLFloat64 CLComplex64 1 nrparam ncparam) (rparams : Fin nrparam → CLFloat64)
    (cparams : Fin ncparam → CLComplex64) (hk : IsComplexMap₁ k rparams cparams f) {r : Rank} {n : Nat}
    {shape : Shape r} (xs : CLComplex64^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) :
    (ComplexTensorKernelOps.tensorMap (Ks := CLBuffer Complex64) f k rparams cparams hk xs xmap hx).toVector
      = Vector.tensorMap f xs.toVector xmap hx :=
  Ops.Lemmas.toVector_cmap k rparams cparams f hk xs xmap hx

/-- **The complex zip of `CL Complex64` is `Vector.tensorZip f`**. -/
theorem CLKernel.Lemmas.toVector_tensorCZip64 {nrparam ncparam : Nat} (f : CLComplex64 → CLComplex64 → CLComplex64)
    (k : ComplexMapExpr CLFloat64 CLComplex64 2 nrparam ncparam) (rparams : Fin nrparam → CLFloat64)
    (cparams : Fin ncparam → CLComplex64) (hk : IsComplexMap₂ k rparams cparams f) {r : Rank} {m n : Nat}
    {shape : Shape r} (xs : CLComplex64^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective)
    (ys : CLComplex64^[m]) (ymap : Layout shape h(m)) :
    (ComplexTensorKernelOps.tensorZip (Ks := CLBuffer Complex64) f k rparams cparams hk xs xmap hx ys ymap).toVector
      = Vector.tensorZip f xs.toVector xmap hx ys.toVector ymap :=
  Ops.Lemmas.toVector_czip k rparams cparams f hk xs xmap hx ys ymap

/-- **The maximum of `CL Complex64` is the left fold of the law of `tensorMapMax`**, exactly. -/
theorem CLKernel.Lemmas.tensorCMapMax_eq_foldl64 {nrparam ncparam : Nat} (f : CLComplex64 → CLFloat64)
    (k : RealMapExpr CLFloat64 CLComplex64 1 nrparam ncparam) (rparams : Fin nrparam → CLFloat64)
    (cparams : Fin ncparam → CLComplex64) (hk : IsRealMap₁ k rparams cparams f) {m n : Nat}
    (xs : CLComplex64^[n]) (xmap : Layout h(m + 1) h(n)) :
    ComplexTensorKernelOps.tensorMapMax (Ks := CLBuffer Complex64) f k rparams cparams hk xs xmap
      = Fin.foldl m (fun acc i => ROps.max acc (f (xs.atLayout xmap (FinHTuple.ofFin i.succ))))
          (f (xs.atLayout xmap (FinHTuple.ofFin 0))) := by
  refine (Ops.Lemmas.mapMaxSeg2_eq_foldl OpenCL.Spec.CLFloat64.rmax_assoc _ _ (.var 0 : MapExpr CLFloat64 1 0) ![]
    (fun v => v) (fun _ => rfl) _ _).trans ?_
  have e : ∀ t : Fin (m + 1), (Ops.gatherRealMap k rparams cparams xs xmap).atLayout (Layout.id h(m + 1)) (FinHTuple.ofFin t)
      = f (xs.atLayout xmap (FinHTuple.ofFin t)) := fun t =>
    (Tensor.Lemmas.atLayout_id_ofFin _ t).trans (Ops.Lemmas.getElem_gatherRealMap_eq k rparams cparams f hk xs xmap t)
  simp only [e]

/-- **The sum of `CL Complex64` is the device's sum of the gathered real entries**, whose entry `t` is `f` of the
entry of the layout at `fromFin t` (NumLean's `Ops.Lemmas.getElem_gatherRealMap_eq`). -/
theorem CLKernel.Lemmas.tensorCMapSum_eq64 {nrparam ncparam : Nat} (f : CLComplex64 → CLFloat64)
    (k : RealMapExpr CLFloat64 CLComplex64 1 nrparam ncparam) (rparams : Fin nrparam → CLFloat64)
    (cparams : Fin ncparam → CLComplex64) (hk : IsRealMap₁ k rparams cparams f) {r : Rank} {n : Nat}
    {shape : Shape r} (xs : CLComplex64^[n]) (xmap : Layout shape h(n)) :
    ComplexTensorKernelOps.tensorMapSum (Ks := CLBuffer Complex64) f k rparams cparams hk xs xmap
      = TensorRingOps.tensorSum (Ks := CLBuffer Float64) (Ops.gatherRealMap k rparams cparams xs xmap) (Layout.id _) :=
  rfl

end NumLean
