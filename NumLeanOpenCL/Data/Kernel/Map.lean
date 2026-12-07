/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Ring
public import NumLeanOpenCL.Kernel.Run
public import NumLeanOpenCL.Kernel.RingInstance
public import NumLean.Kernel.Ops.Map
public import NumLean.Kernel.Ops.MapLemmas
public import NumLean.Kernel.Ops.MapReduce
public import NumLean.Kernel.Ops.MapReduceLemmas
public import NumLean.Kernel.Ops.MapSumLemmas
public import NumLean.Interface.TensorKernel
public import NumLeanOpenCL.Spec.MaxFloat32
public import NumLeanOpenCL.Spec.MaxFloat64

/-!
# Kernel maps: NumLean's `TensorKernelOps` on device tensors

`Tensor.map`, `zipWith`, `mapMax`, `mapSum` (and through them NumLean's `maxEntry`, `minEntry`, `sumExpSub`,
`logSumExp`, `softmax`) on `(CL K)^[n]` for `K = Float32, Float64` (`instTensorKernelOpsCLFloat32`,
`instTensorKernelOpsCLFloat64`). **Every method is NumLean's kernel language**, launched by the instance
`KernelOps (CL K)` of this library (`Kernel/Run.lean`); no trusted code of this library beyond that launch.

* `tensorMap`, `tensorZip`: one launch in place of the kernel of the tree through the layouts of any rank
  (`KernelLang.Ops.map`, `Ops.zip`); exactly `Vector.tensorMap f` (`CLKernel.Lemmas.toVector_tensorMap32`, …): the
  tree computes `f` in the model of the device scalars;
* `tensorMapMax`: **the left fold of `ROps.max` by segments, on two levels** (`KernelLang.Ops.mapMaxSeg2`): the maxima
  of the segments of `⌈∛n⌉` consecutive entries in parallel (`MapExpr.maxSegN`), the maxima of the segments of
  `⌈∛n⌉` of these, then their left fold by one work item. The
  law of `LawfulTensorKernelOps` fixes the order of the fold; folding the segments separately and then their maxima
  is that fold because `ROps.max` is associative on the device scalars (`Spec.CLFloat32.rmax_assoc`, proved from
  Lean's model of the floats, `Spec/MaxFloat32.lean`): exactly the fold of the law
  (`CLKernel.Lemmas.tensorMapMax_eq_foldl32`, …);
* `tensorMapSum`: **the device's sum of the tree at the entries of the layout** (`TensorRingOps.tensorSum` of
  `Kernel/RingInstance.lean` of the gathered tree, a parallel reduction with the rounding law of
  `LawfulRoundingTensorRingOps`), computed with the tree at the loads of the lanes (`KernelLang.Ops.mapSumByLanes`:
  no fresh tensor of the gather; the same value, NumLean's `Ops.Lemmas.mapSumByLanes_eq`):
  `CLKernel.Lemmas.tensorMapSum_eq32` (its value) and NumLean's `Ops.Lemmas.getElem_gatherMap_eq` (the entries of the
  gather are `f` of the entries). It is not NumLean's left fold, so the instance is not lawful.

`MapCode₁`, `MapCode₂` (`instMapCode₁CLFloat32`, …): **the code of a tree at a call site** of `Tensor.map`, `zipWith`:
the same launch, inlined at the call site, so that where the tree is a closed term its kernels are built once (the
table `MapExpr.mapFamTable` of a closed tree is a closed term) and the launch hands the backend the same kernel
object at every call. Through the instance of `TensorKernelOps`, which receives the tree as a value, only the
kernel of the rank of the call is built at a call (`LazyCached`).

The hand-written kernels of `opencl/kmap.cl` are kept as a reference (`HandWritten/Map.lean`).
-/

public section

namespace NumLean

open Tensor KernelLang

/-- The smallest `c` with `n ≤ c³`, searched from `c`. -/
def CLKernel.cbrtUp (n : Nat) (c : Nat) : Nat → Nat
  | 0 => c
  | fuel + 1 => if n ≤ c * c * c then c else CLKernel.cbrtUp n (c + 1) fuel

/-- The length of the segments of the fold of the maximum of `n` entries on two levels: `⌈∛n⌉`, at least `32`. -/
def CLKernel.segLen (n : Nat) : Nat := max 32 (CLKernel.cbrtUp n 1 4096)

/-- **The element-wise maps and map-reductions of `CL Float32`**: launches of NumLean's kernels (see the module
documentation). -/
instance (priority := high) instTensorKernelOpsCLFloat32 : TensorKernelOps (CLBuffer Float32) CLFloat32 where
  tensorMap _ k params _ _ _ _ xs xmap hx := Ops.map k params xs xmap hx
  tensorZip _ k params _ _ _ _ _ xs xmap hx ys ymap := Ops.zip k params xs xmap hx ys ymap
  tensorMapMax _ k params _ m _ xs xmap :=
    Ops.mapMaxSeg2 (CLKernel.segLen (m + 1)) (CLKernel.segLen (m + 1)) k params xs xmap
  tensorMapSum _ k params _ _ _ shape xs xmap := (Ops.mapSumByLanes (reduceGroups OpenCL.Tuning.current.f32 shape.numel) k params xs xmap)[(0 : Fin 1)]

/-- **The element-wise maps and map-reductions of `CL Float64`**: as for `CL Float32`. -/
instance (priority := high) instTensorKernelOpsCLFloat64 : TensorKernelOps (CLBuffer Float64) CLFloat64 where
  tensorMap _ k params _ _ _ _ xs xmap hx := Ops.map k params xs xmap hx
  tensorZip _ k params _ _ _ _ _ xs xmap hx ys ymap := Ops.zip k params xs xmap hx ys ymap
  tensorMapMax _ k params _ m _ xs xmap :=
    Ops.mapMaxSeg2 (CLKernel.segLen (m + 1)) (CLKernel.segLen (m + 1)) k params xs xmap
  tensorMapSum _ k params _ _ _ shape xs xmap := (Ops.mapSumByLanes (reduceGroups OpenCL.Tuning.current.f64 shape.numel) k params xs xmap)[(0 : Fin 1)]

/-- **The code of the map of a tree at a call site, `CL Float32`**: the launch of the instance, inlined. -/
@[inline] instance instMapCode₁CLFloat32 {nparam : Nat} (k : MapExpr CLFloat32 1 nparam) :
    MapCode₁ (CLBuffer Float32) k :=
  ⟨some ⟨fun _ params _ _ _ _ xs xmap hx => Ops.map k params xs xmap hx,
    fun f params hk _ _ _ xs xmap hx => Ops.Lemmas.toVector_map k params f hk xs xmap hx⟩⟩

/-- **The code of the zip of a tree at a call site, `CL Float32`**. -/
@[inline] instance instMapCode₂CLFloat32 {nparam : Nat} (k : MapExpr CLFloat32 2 nparam) :
    MapCode₂ (CLBuffer Float32) k :=
  ⟨some ⟨fun _ params _ _ _ _ _ xs xmap hx ys ymap => Ops.zip k params xs xmap hx ys ymap,
    fun f params hk _ _ _ _ xs xmap hx ys ymap => Ops.Lemmas.toVector_zip k params f hk xs xmap hx ys ymap⟩⟩

/-- **The code of the map of a tree at a call site, `CL Float64`**. -/
@[inline] instance instMapCode₁CLFloat64 {nparam : Nat} (k : MapExpr CLFloat64 1 nparam) :
    MapCode₁ (CLBuffer Float64) k :=
  ⟨some ⟨fun _ params _ _ _ _ xs xmap hx => Ops.map k params xs xmap hx,
    fun f params hk _ _ _ xs xmap hx => Ops.Lemmas.toVector_map k params f hk xs xmap hx⟩⟩

/-- **The code of the zip of a tree at a call site, `CL Float64`**. -/
@[inline] instance instMapCode₂CLFloat64 {nparam : Nat} (k : MapExpr CLFloat64 2 nparam) :
    MapCode₂ (CLBuffer Float64) k :=
  ⟨some ⟨fun _ params _ _ _ _ _ xs xmap hx ys ymap => Ops.zip k params xs xmap hx ys ymap,
    fun f params hk _ _ _ _ xs xmap hx ys ymap => Ops.Lemmas.toVector_zip k params f hk xs xmap hx ys ymap⟩⟩

namespace CLKernel.Lemmas

/-- **The map of `CL Float32` is `Vector.tensorMap f`**, in the model of the device scalars. -/
theorem toVector_tensorMap32 {nparam : Nat} (f : CLFloat32 → CLFloat32) (k : MapExpr CLFloat32 1 nparam)
    (params : Fin nparam → CLFloat32) (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : CLFloat32^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) :
    (TensorKernelOps.tensorMap (Ks := CLBuffer Float32) f k params hk xs xmap hx).toVector
      = Vector.tensorMap f xs.toVector xmap hx :=
  Ops.Lemmas.toVector_map k params f hk xs xmap hx

/-- **The zip of `CL Float32` is `Vector.tensorZip f`**. -/
theorem toVector_tensorZip32 {nparam : Nat} (f : CLFloat32 → CLFloat32 → CLFloat32) (k : MapExpr CLFloat32 2 nparam)
    (params : Fin nparam → CLFloat32) (hk : IsMap₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : CLFloat32^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) (ys : CLFloat32^[m])
    (ymap : Layout shape h(m)) :
    (TensorKernelOps.tensorZip (Ks := CLBuffer Float32) f k params hk xs xmap hx ys ymap).toVector
      = Vector.tensorZip f xs.toVector xmap hx ys.toVector ymap :=
  Ops.Lemmas.toVector_zip k params f hk xs xmap hx ys ymap

/-- **The maximum of `CL Float32` is the left fold of the law of `tensorMapMax`**, exactly. -/
theorem tensorMapMax_eq_foldl32 {nparam : Nat} (f : CLFloat32 → CLFloat32) (k : MapExpr CLFloat32 1 nparam)
    (params : Fin nparam → CLFloat32) (hk : IsMap₁ k params f) {m n : Nat} (xs : CLFloat32^[n])
    (xmap : Layout h(m + 1) h(n)) :
    TensorKernelOps.tensorMapMax (Ks := CLBuffer Float32) f k params hk xs xmap
      = Fin.foldl m (fun acc i => ROps.max acc (f (xs.atLayout xmap (FinHTuple.ofFin i.succ))))
          (f (xs.atLayout xmap (FinHTuple.ofFin 0))) :=
  Ops.Lemmas.mapMaxSeg2_eq_foldl OpenCL.Spec.CLFloat32.rmax_assoc _ _ k params f hk xs xmap

/-- **The sum of `CL Float32` is the device's sum of the gathered entries**, whose entry `t` is `f` of the entry of
the layout at `fromFin t` (`KernelLang.Ops.Lemmas.getElem_gatherMap_eq`). -/
theorem tensorMapSum_eq32 {nparam : Nat} (f : CLFloat32 → CLFloat32) (k : MapExpr CLFloat32 1 nparam)
    (params : Fin nparam → CLFloat32) (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : CLFloat32^[n]) (xmap : Layout shape h(n)) :
    TensorKernelOps.tensorMapSum (Ks := CLBuffer Float32) f k params hk xs xmap
      = TensorRingOps.tensorSum (Ks := CLBuffer Float32) (Ops.gatherMap k params xs xmap) (Layout.id _) :=
  congrArg (·[(0 : Fin 1)]) (Ops.Lemmas.mapSumByLanes_eq _ k params xs xmap)

/-- **The map of `CL Float64` is `Vector.tensorMap f`**. -/
theorem toVector_tensorMap64 {nparam : Nat} (f : CLFloat64 → CLFloat64) (k : MapExpr CLFloat64 1 nparam)
    (params : Fin nparam → CLFloat64) (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : CLFloat64^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) :
    (TensorKernelOps.tensorMap (Ks := CLBuffer Float64) f k params hk xs xmap hx).toVector
      = Vector.tensorMap f xs.toVector xmap hx :=
  Ops.Lemmas.toVector_map k params f hk xs xmap hx

/-- **The zip of `CL Float64` is `Vector.tensorZip f`**. -/
theorem toVector_tensorZip64 {nparam : Nat} (f : CLFloat64 → CLFloat64 → CLFloat64) (k : MapExpr CLFloat64 2 nparam)
    (params : Fin nparam → CLFloat64) (hk : IsMap₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : CLFloat64^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) (ys : CLFloat64^[m])
    (ymap : Layout shape h(m)) :
    (TensorKernelOps.tensorZip (Ks := CLBuffer Float64) f k params hk xs xmap hx ys ymap).toVector
      = Vector.tensorZip f xs.toVector xmap hx ys.toVector ymap :=
  Ops.Lemmas.toVector_zip k params f hk xs xmap hx ys ymap

/-- **The maximum of `CL Float64` is the left fold of the law of `tensorMapMax`**, exactly. -/
theorem tensorMapMax_eq_foldl64 {nparam : Nat} (f : CLFloat64 → CLFloat64) (k : MapExpr CLFloat64 1 nparam)
    (params : Fin nparam → CLFloat64) (hk : IsMap₁ k params f) {m n : Nat} (xs : CLFloat64^[n])
    (xmap : Layout h(m + 1) h(n)) :
    TensorKernelOps.tensorMapMax (Ks := CLBuffer Float64) f k params hk xs xmap
      = Fin.foldl m (fun acc i => ROps.max acc (f (xs.atLayout xmap (FinHTuple.ofFin i.succ))))
          (f (xs.atLayout xmap (FinHTuple.ofFin 0))) :=
  Ops.Lemmas.mapMaxSeg2_eq_foldl OpenCL.Spec.CLFloat64.rmax_assoc _ _ k params f hk xs xmap

/-- **The sum of `CL Float64` is the device's sum of the gathered entries.** -/
theorem tensorMapSum_eq64 {nparam : Nat} (f : CLFloat64 → CLFloat64) (k : MapExpr CLFloat64 1 nparam)
    (params : Fin nparam → CLFloat64) (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : CLFloat64^[n]) (xmap : Layout shape h(n)) :
    TensorKernelOps.tensorMapSum (Ks := CLBuffer Float64) f k params hk xs xmap
      = TensorRingOps.tensorSum (Ks := CLBuffer Float64) (Ops.gatherMap k params xs xmap) (Layout.id _) :=
  congrArg (·[(0 : Fin 1)]) (Ops.Lemmas.mapSumByLanes_eq _ k params xs xmap)

end CLKernel.Lemmas

end NumLean
