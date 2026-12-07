/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLean.Kernel.Notation.Kernel
import NumLean.Kernel.IR.EvalLemmas
import NumLean.Kernel.IR.IndexLemmas
import NumLean.Kernel.IR.KFunLemmas
import NumLean.Kernel.IR.Prog
import NumLean.Kernel.IR.Steps
import NumLean.Kernel.Lib.Prim
import NumLean.Kernel.Lib.Reduce
import NumLean.Kernel.Lib.UpdateLemmas
import NumLean.Kernel.Run.StoreKernel.RunLemmas
import NumLean.Kernel.Run.StoresLemmas
import NumLean.Kernel.Run.StoreKernelLemmas

/-!
# The example kernels of NumLean's tests, for the device tests

NumLean keeps these kernels in its tests (`Tests/Kernel/Lib/Examples/*.lean` in the NumLean repository), which
cannot be imported from here; they are copied, with their theorems, so that the device tests (`KernelBlas`,
`KernelGemv`, `KernelUpdate`, `KernelCodegen`, `KernelReduce`, `KernelGemm`) keep running the same kernels on the
device:

* `vecMat`, `outerK`, `axpyK`, `addK`, `subK`, `negK`, `scalK` (per-element kernels, `Examples/Blas.lean`) and
  `Blas.Lemmas.…_evalAt`;
* `gemv` (a row per work item, `Examples/Gemv.lean`) and `Gemv.Lemmas.evalAt_eq`;
* `gemmReg` (the register-blocked product of one matrix, `Examples/Gemm.lean`; the library's product is the
  batched `gemmRegB`): the definition only, as in NumLean;
* `dotLanes`, `dotLanes8` (the lane dot products and their halving tree, `Examples/Reduce.lean`), and the value of
  a lane, `laneDot` (formerly `Reduce.laneDot` of NumLean's `Lib/Reduce.lean`);
* the store kernels `axpyS`, `mulS`, `axpySelfS`, `gemvS` (updates in place through strided layouts,
  `Examples/Update.lean`) with their theorems in `Update.Lemmas` (independence and `InPlace`).
-/

namespace OpenCLTests.KernelExamplesLib

open NumLean NumLean.KernelLang NumLean.Tensor

/-! ## Vector and matrix kernels with one work item per entry of the result (`Examples/Blas.lean`) -/

section

/-- The vector-matrix product: the work item `gid` is the column; `K` and `J` are the extents of `A`. -/
def vecMat : ElemKernel .real := kernel% (K J : int) [x, A] =>
  let mut acc : real := 0
  for k in [0:K] do
    acc := acc + x[k] * A[k * J + gid]
  return acc

/-- The outer product `u vᵀ`, launched over the grid of its entries. -/
def outerK : ElemKernel .real := kernel% [u, v] @[i < _I, j < _J] =>
  return u[i] * v[j]

/-- `a x + y`. -/
def axpyK : ElemKernel .real := kernel% (a : real) [x, y] =>
  return a * x[gid] + y[gid]

/-- `x + y`. -/
def addK : ElemKernel .real := kernel% [x, y] => return x[gid] + y[gid]

/-- `x - y`. -/
def subK : ElemKernel .real := kernel% [x, y] => return x[gid] - y[gid]

/-- `-x`. -/
def negK : ElemKernel .real := kernel% [x] => return -x[gid]

/-- `a x`. -/
def scalK : ElemKernel .real := kernel% (a : real) [x] => return a * x[gid]

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- **What a work item of `vecMat` computes**: the fold of the `K` terms `x[k] * A[k, j]` in the order of `k`. -/
theorem Blas.Lemmas.vecMat_evalAt (K J : Nat) (x A : BufView R .real) (j : Nat) (odims : List Nat) :
    vecMat.evalAt (R := R) ((K : Int), ((J : Int), ())) (x, (A, ())) j odims
      = accSum 0 (fun k => x.read ((k : Nat) : Int) * A.read (((k * J + j : Nat)) : Int)) K := by
  simp only [vecMat, ElemKernel.evalAt, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set, Bufs.get, RBin.eval, IBin.eval,
    Expr.loadN]
  rw [Lemmas.forLoop_acc_fst, Int.sub_zero, Int.toNat_natCast]
  refine Lemmas.accSum_congr _ _ fun k _ => ?_
  simp only [Int.zero_add]
  push_cast
  rfl

/-- **What a work item of `outerK` computes**: the product of the entries at its row and its column. -/
theorem Blas.Lemmas.outerK_evalAt (u v : BufView R .real) (gid : Nat) (odims : List Nat) :
    outerK.evalAt (R := R) () (u, (v, ())) gid odims
      = u.read ((gid : Int) / ((odims[1]?.getD 1 : Nat) : Int)) * v.read ((gid : Int).tmod ((odims[1]?.getD 1 : Nat) : Int)) := by
  simp only [outerK, ElemKernel.evalAt, Body.eval, Expr.eval, Env.get, Bufs.get, RBin.eval, Expr.loadN,
    Expr.Lemmas.axisIndex_two_zero, Expr.Lemmas.axisIndex_two_one]

/-- **What a work item of `axpyK` computes.** -/
theorem Blas.Lemmas.axpyK_evalAt (a : R) (x y : BufView R .real) (i : Nat) (odims : List Nat) :
    axpyK.evalAt (R := R) (a, ()) (x, (y, ())) i odims = a * x.read (i : Int) + y.read (i : Int) := by
  simp only [axpyK, ElemKernel.evalAt, Body.eval, Expr.eval, Env.get, Bufs.get, RBin.eval, Expr.loadN]

/-- **What a work item of `addK` computes.** -/
theorem Blas.Lemmas.addK_evalAt (x y : BufView R .real) (i : Nat) (odims : List Nat) :
    addK.evalAt (R := R) () (x, (y, ())) i odims = x.read (i : Int) + y.read (i : Int) := by
  simp only [addK, ElemKernel.evalAt, Body.eval, Expr.eval, Bufs.get, RBin.eval, Expr.loadN]

/-- **What a work item of `subK` computes.** -/
theorem Blas.Lemmas.subK_evalAt (x y : BufView R .real) (i : Nat) (odims : List Nat) :
    subK.evalAt (R := R) () (x, (y, ())) i odims = x.read (i : Int) - y.read (i : Int) := by
  simp only [subK, ElemKernel.evalAt, Body.eval, Expr.eval, Bufs.get, RBin.eval, Expr.loadN]

/-- **What a work item of `negK` computes.** -/
theorem Blas.Lemmas.negK_evalAt (x : BufView R .real) (i : Nat) (odims : List Nat) :
    negK.evalAt (R := R) () (x, ()) i odims = -x.read (i : Int) := by
  simp only [negK, ElemKernel.evalAt, Body.eval, Expr.eval, Bufs.get, RUn.eval, Expr.loadN]

/-- **What a work item of `scalK` computes.** -/
theorem Blas.Lemmas.scalK_evalAt (a : R) (x : BufView R .real) (i : Nat) (odims : List Nat) :
    scalK.evalAt (R := R) (a, ()) (x, ()) i odims = a * x.read (i : Int) := by
  simp only [scalK, ElemKernel.evalAt, Body.eval, Expr.eval, Env.get, Bufs.get, RBin.eval, Expr.loadN]

end

/-! ## The matrix-vector product as a per-element kernel (`Examples/Gemv.lean`) -/

section

/-- The matrix-vector product: the work item `gid` is the row; `K` is the length of a row. -/
def gemv : ElemKernel .real := kernel% (K : int) [A, x] =>
  let mut acc : real := 0
  for k in [0:K] do
    acc := acc + A[gid * K + k] * x[k]
  return acc

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- **What a work item of `gemv` computes**: the fold of the `K` terms `A[i, k] * x[k]` in the order of `k`. -/
theorem Gemv.Lemmas.evalAt_eq (K : Nat) (A x : BufView R .real) (i : Nat) (odims : List Nat) :
    gemv.evalAt (R := R) ((K : Int), ()) (A, (x, ())) i odims
      = accSum 0 (fun k => A.read (((i * K + k : Nat)) : Int) * x.read ((k : Nat) : Int)) K := by
  simp only [gemv, ElemKernel.evalAt, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set, Bufs.get, RBin.eval, IBin.eval,
    Expr.loadN]
  rw [Lemmas.forLoop_acc_fst, Int.sub_zero, Int.toNat_natCast]
  refine Lemmas.accSum_congr _ _ fun k _ => ?_
  simp only [Int.zero_add]
  push_cast
  rfl

end

/-! ## The register-blocked matrix product of one matrix (`Examples/Gemm.lean`) -/

section

/-- **The register-blocked product.** A work-group of `wy x wx` work items computes a `bm x bn` tile of
`C`; every work item owns `tm x tn` entries, kept in a private matrix, in `gm x gn` contiguous groups of `v` rows
and `v` columns (`tm = gm v`, `tn = gn v`, `bm = wy tm`, `bn = wx tn`), and the group stages `bk = kv v` values of
`k` of the tiles of `A` and `B` in shared memory. The sizes are given by their factors, so that every division
below is exact for every choice of them; the tiles are loaded in vectors of `v`, a work item loading
`⌈vectors / group size⌉` of them and skipping those beyond the tile. Every entry is still the fold over `k` in
order, every term added by one fused multiply-add (`fma`, `Lib/Fma.lean`). -/
def gemmReg (wy wx gm gn kv : Nat) (v : Nat := 1) : Kernel :=
  let tm := gm * v
  let tn := gn * v
  let bm := wy * tm
  let bn := wx * tn
  let bk := kv * v
  kernel% (I J K : int) [A, B] -> [C] shared [As[bk * bm], Bs[bk * bn]]
      items [ty < wy, tx < wx] groups [gy, gx] =>
    let row0 := gy * ↑(bm)
    let col0 := gx * ↑(bn)
    let mut acc : real[tm, tn] := mat% _m in [0:tm], _n in [0:tn] => 0
    for t in [0 : (K + ↑(bk) - 1) / ↑(bk)] do
      -- The tile of `A`, `bm x bk`, in `bm * kv` vectors of `v` consecutive `k` of a row (the contiguous axis of
      -- `A`); their entries are stored to `As[k, row]`. A vector that is whole inside `A` and aligned (`K` a
      -- multiple of `v`) is one vector load; otherwise its entries are loaded one by one, zero outside.
      for% e in group [0:(bm * kv)] do
        let r := e / ↑(kv)
        let k0 := t * ↑(bk) + (e % ↑(kv)) * ↑(v)
        let va : real[v] := select(row0 + r < I && k0 + ↑(v - 1) < K && K % ↑(v) == 0,
          vload(A, ↑(v), (row0 + r) * (K / ↑(v)) + k0 / ↑(v)),
          vec% c in [0:v] => select(row0 + r < I && k0 + c < K, A[(row0 + r) * K + (k0 + c)], 0.0))
        for% c in [0:v] do
          As[((e % ↑(kv)) * ↑(v) + c) * ↑(bm) + r] := va[c]
      -- The tile of `B`, `bk x bn`, in `bk * (wx * gn)` vectors of `v` consecutive `j` of a row of `B`.
      for% e in group [0:(bk * (wx * gn))] do
        let kr := t * ↑(bk) + e / ↑(wx * gn)
        let j0 := col0 + (e % ↑(wx * gn)) * ↑(v)
        let vb : real[v] := select(kr < K && j0 + ↑(v - 1) < J && J % ↑(v) == 0,
          vload(B, ↑(v), kr * (J / ↑(v)) + j0 / ↑(v)),
          vec% c in [0:v] => select(kr < K && j0 + c < J, B[kr * J + (j0 + c)], 0.0))
        for% c in [0:v] do
          Bs[e * ↑(v) + c] := vb[c]
      syncgroup
      if K - t * ↑(bk) >= ↑(bk) then
        -- a full slice: the `bk` values of `k` unrolled
        for% kk in [0:bk] do
          -- the `tm` entries of `A` and the `tn` entries of `B` this work item needs for this `k`: `gm` and `gn`
          -- vectors of `v`
          let ar : real[tm] := vec% m in [0:tm] => vload(As, ↑(v), kk * ↑(wy * gm) + ty + ↑((m / v) * wy))[↑(m % v)]
          let br : real[tn] := vec% n in [0:tn] => vload(Bs, ↑(v), kk * ↑(wx * gn) + tx + ↑((n / v) * wx))[↑(n % v)]
          -- every sum takes its term, by one fused multiply-add
          acc := mat% m in [0:tm], n in [0:tn] => fma(ar[m], br[n], acc[m, n])
      else
        -- the last slice: only the `k` below `K`, in increasing order
        for kk in [0 : K - t * ↑(bk)] do
          let ar : real[tm] := vec% m in [0:tm] => As[kk * ↑(bm) + ty * ↑(v) + ↑((m / v) * (v * wy) + m % v)]
          let br : real[tn] := vec% n in [0:tn] => Bs[kk * ↑(bn) + tx * ↑(v) + ↑((n / v) * (v * wx) + n % v)]
          acc := mat% m in [0:tm], n in [0:tn] => fma(ar[m], br[n], acc[m, n])
    for% m in [0:tm] do
      for% n in [0:tn] do
        if row0 + ty * ↑(v) + ↑((m / v) * (v * wy) + m % v) < I && col0 + tx * ↑(v) + ↑((n / v) * (v * wx) + n % v) < J then
          C[(row0 + ty * ↑(v) + ↑((m / v) * (v * wy) + m % v)) * J + (col0 + tx * ↑(v) + ↑((n / v) * (v * wx) + n % v))] := acc[m, n]

derive_steps gemmReg

end

/-! ## The dot product as a fixed tree (`Examples/Reduce.lean`) -/

section

/-- The lane sums of the products `x[i] * y[i]`, each added by one fused multiply-add, and the halving tree of
every group. -/
def dotLanes (lg : Nat) : Kernel :=
  kernel% (n P : int) [x, y] -> [part] shared [buf[2 ^ lg]] items [v < 2 ^ lg] groups [g] =>
    let p := g * ↑(2 ^ lg) + v
    let mut acc : real := 0
    for j in [0 : (n - p + P - 1) / P] do
      acc := fma(x[p + j * P], y[p + j * P], acc)
    buf[v] := acc
    syncgroup
    -- the halving tree: a level adds the upper half of the first `2 s` lane sums onto the lower half. A work item
    -- keeps its sum in `acc`; a step either reads the shared array or stores to it
    for% lvl in [0:lg] do
      if v < ↑(2 ^ (lg - 1 - lvl)) then
        acc := acc + buf[v + ↑(2 ^ (lg - 1 - lvl))]
      syncgroup
      if v < ↑(2 ^ (lg - 1 - lvl)) then
        buf[v] := acc
      syncgroup
    if v < 1 then
      part[g] := acc

derive_steps dotLanes

/-- The lane dot products with `2 ^ 8` lanes per group. -/
def dotLanes8 : Kernel := dotLanes 8

end

section

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The dot product of the lane `p` of `dotLanes`: the products `x[i] * y[i]` for `i = p, p + P, …`, each added by
one fused multiply-add, from `0` (formerly NumLean's `Reduce.laneDot`). -/
def laneDot (x y : BufView R .real) (n P p : Int) : R :=
  forLoop 0 (Reduce.laneCount n P p) (fun i acc => ROps.fma (x.read (p + i * P)) (y.read (p + i * P)) acc) 0

end

/-! ## Updates in place through strided layouts (`Examples/Update.lean`) -/

section

/-- `y[yo + i ys] := a * x[xo + i xs] + y[yo + i ys]` for the work items `i`, fused. Buffers: `y`, then `x`. -/
def axpyS : StoreKernel where
  sig := { params := [.real, .int, .int, .int, .int], bufs := [.real, .real] }
  count := .ret (.litInt 1)
  -- the destination `yo + gid * ys`
  dest := .ret (.ibin .add (.param (.there (.there (.there (.there (.there .here)))))) (.ibin .mul .gid (.param (.there (.there (.there (.there (.there (.there .here)))))))))
  val := (kernel% (slot loc : int) (a : real) (xo xs yo ys : int) [y, x] => return fma(a, x[xo + gid * xs], y[loc])).body

/-- `y[yo + i ys] := y[yo + i ys] * x[xo + i xs]`. Buffers: `y`, then `x`. -/
def mulS : StoreKernel where
  sig := { params := [.int, .int, .int, .int], bufs := [.real, .real] }
  count := .ret (.litInt 1)
  -- the destination `yo + gid * ys`
  dest := .ret (.ibin .add (.param (.there (.there (.there (.there .here))))) (.ibin .mul .gid (.param (.there (.there (.there (.there (.there .here))))))))
  val := (kernel% (slot loc : int) (xo xs yo ys : int) [y, x] => return y[loc] * x[xo + gid * xs]).body

/-- `d[t + i ts] := a * d[s + i ss] + d[t + i ts]`, fused: source and destination are entries of the one buffer
`d`. -/
def axpySelfS : StoreKernel where
  sig := { params := [.real, .int, .int, .int, .int], bufs := [.real] }
  count := .ret (.litInt 1)
  -- the destination `t + gid * ts`
  dest := .ret (.ibin .add (.param (.there (.there (.there (.there (.there .here)))))) (.ibin .mul .gid (.param (.there (.there (.there (.there (.there (.there .here)))))))))
  val := (kernel% (slot loc : int) (a : real) (so ss dt ts : int) [d] => return fma(a, d[so + gid * ss], d[loc])).body

/-- **The matrix-vector product in place**: `y[yo + i ys] := alpha * (∑ₖ A[ao + i ar + k ac] * x[xo + k xs]) +
beta * y[yo + i ys]` for the rows `i`; `K` is the number of columns, the sum is a fused fold in the order of `k`
and the result one more fused multiply-add. Buffers: `y`, `A`, `x`. -/
def gemvS : StoreKernel where
  sig := { params := [.real, .real, .int, .int, .int, .int, .int, .int, .int, .int], bufs := [.real, .real, .real] }
  count := .ret (.litInt 1)
  -- the destination `yo + gid * ys`
  dest := .ret (.ibin .add (.param (.there (.there (.there (.there (.there (.there (.there (.there (.there (.there .here))))))))))) (.ibin .mul .gid (.param (.there (.there (.there (.there (.there (.there (.there (.there (.there (.there (.there .here))))))))))))))
  val := (kernel% (slot loc : int) (alpha beta : real) (K ao ar ac xo xs yo ys : int) [y, A, x] =>
    let mut acc : real := 0
    for k in [0:K] do
      acc := fma(A[ao + gid * ar + k * ac], x[xo + k * xs], acc)
    return fma(alpha, acc, beta * y[loc])).body

/-! ### The kernels, built once -/

/-- **The kernel of `axpyS`** (`StoreKernel.toKernel`), built once: the same object at every launch. -/
def axpyS.built : Kernel := axpyS.toKernel

/-- **The kernel of `mulS`** (`StoreKernel.toKernel`), built once: the same object at every launch. -/
def mulS.built : Kernel := mulS.toKernel

/-- **The kernel of `axpySelfS`** (`StoreKernel.toKernel`), built once: the same object at every launch. -/
def axpySelfS.built : Kernel := axpySelfS.toKernel

/-- **The kernel of `gemvS`** (`StoreKernel.toKernel`), built once: the same object at every launch. -/
def gemvS.built : Kernel := gemvS.toKernel

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-! ### `axpyS` -/

theorem Update.Lemmas.axpyS_countAt (a : R) (xo xs yo ys : Int) (y x : BufView R .real) (n i : Nat) :
    axpyS.countAt (R := R) (a, (xo, (xs, (yo, (ys, ()))))) (y, (x, ())) n i = 1 := by
  simp [axpyS, StoreKernel.countAt, Body.eval, Expr.eval]

theorem Update.Lemmas.axpyS_destAt (a : R) (xo xs yo ys : Int) (y x : BufView R .real) (n i s : Nat) :
    axpyS.destAt (R := R) (a, (xo, (xs, (yo, (ys, ()))))) (y, (x, ())) n i s = yo + (i : Int) * ys := by
  simp [axpyS, StoreKernel.destAt, sctx, Body.eval, Expr.eval, Env.get, IBin.eval]

/-- **What a work item of `axpyS` stores**: `a * x[xo + i xs] + y[yo + i ys]`, fused. -/
theorem Update.Lemmas.axpyS_valAt (a : R) (xo xs yo ys : Int) (y x : BufView R .real) (n i s : Nat) :
    axpyS.valAt (R := R) (a, (xo, (xs, (yo, (ys, ()))))) (y, (x, ())) n i s
      = ROps.fma a (x.read (xo + (i : Int) * xs)) (y.read (yo + (i : Int) * ys)) := by
  simp only [axpyS, StoreKernel.valAt, sctx, vctx, Env.pre, Body.eval, Expr.eval, Env.get, IBin.eval]
  rfl

/-- **`axpyS` is independent** when different work items have different destinations (an injective layout of the
destination). -/
theorem Update.Lemmas.axpyS_independent_of_inj (a : R) (xo xs yo ys : Int) (y x : BufView R .real) (n m : Nat)
    (hinj : ∀ i i' : Nat, i < n → i' < n → yo + (i : Int) * ys = yo + (i' : Int) * ys → i = i') :
    axpyS.Independent (R := R) (a, (xo, (xs, (yo, (ys, ()))))) (y, (x, ())) n m := by
  refine StoreKernel.Lemmas.independent_of_inj _ _ _ _ _ fun i s i' s' hi hs hi' hs' _ he => ?_
  rw [axpyS_countAt] at hs hs'
  rw [axpyS_destAt, axpyS_destAt] at he
  exact ⟨hinj i i' hi hi' he, by omega⟩

/-- **`axpyS` is independent** when the stride of the destination is not zero. -/
theorem Update.Lemmas.axpyS_independent (a : R) (xo xs yo ys : Int) (hys : ys ≠ 0) (y x : BufView R .real)
    (n m : Nat) : axpyS.Independent (R := R) (a, (xo, (xs, (yo, (ys, ()))))) (y, (x, ())) n m :=
  axpyS_independent_of_inj a xo xs yo ys y x n m fun _ _ _ _ h => NumLean.KernelLang.Update.Lemmas.affine_inj hys h

/-- **`axpyS` may store into the buffer `y` it reads**: a work item loads `y` only at its own destination. -/
theorem Update.Lemmas.axpyS_inPlace (a : R) (xo xs yo ys : Int) (y x : BufView R .real) (n : Grid) (m : Nat) :
    axpyS.InPlace (R := R) (a, (xo, (xs, (yo, (ys, ()))))) (y, (x, ())) n m 0 := by
  inplace_of_own axpyS

/-! ### `mulS` -/

theorem Update.Lemmas.mulS_countAt (xo xs yo ys : Int) (y x : BufView R .real) (n i : Nat) :
    mulS.countAt (R := R) (xo, (xs, (yo, (ys, ())))) (y, (x, ())) n i = 1 := by
  simp [mulS, StoreKernel.countAt, Body.eval, Expr.eval]

theorem Update.Lemmas.mulS_destAt (xo xs yo ys : Int) (y x : BufView R .real) (n i s : Nat) :
    mulS.destAt (R := R) (xo, (xs, (yo, (ys, ())))) (y, (x, ())) n i s = yo + (i : Int) * ys := by
  simp [mulS, StoreKernel.destAt, sctx, Body.eval, Expr.eval, Env.get, IBin.eval]

/-- **`mulS` may store into the buffer `y` it reads**: a work item loads `y` only at its own destination. -/
theorem Update.Lemmas.mulS_inPlace (xo xs yo ys : Int) (y x : BufView R .real) (n : Grid) (m : Nat) :
    mulS.InPlace (R := R) (xo, (xs, (yo, (ys, ())))) (y, (x, ())) n m 0 := by
  inplace_of_own mulS

/-! ### `axpySelfS` -/

theorem Update.Lemmas.axpySelfS_countAt (a : R) (so ss dt ts : Int) (d : BufView R .real) (n i : Nat) :
    axpySelfS.countAt (R := R) (a, (so, (ss, (dt, (ts, ()))))) (d, ()) n i = 1 := by
  simp [axpySelfS, StoreKernel.countAt, Body.eval, Expr.eval]

theorem Update.Lemmas.axpySelfS_destAt (a : R) (so ss dt ts : Int) (d : BufView R .real) (n i s : Nat) :
    axpySelfS.destAt (R := R) (a, (so, (ss, (dt, (ts, ()))))) (d, ()) n i s = dt + (i : Int) * ts := by
  simp [axpySelfS, StoreKernel.destAt, sctx, Body.eval, Expr.eval, Env.get, IBin.eval]

/-- **What a work item of `axpySelfS` stores**: `a * d[so + i ss] + d[dt + i ts]`, fused. -/
theorem Update.Lemmas.axpySelfS_valAt (a : R) (so ss dt ts : Int) (d : BufView R .real) (n i s : Nat) :
    axpySelfS.valAt (R := R) (a, (so, (ss, (dt, (ts, ()))))) (d, ()) n i s
      = ROps.fma a (d.read (so + (i : Int) * ss)) (d.read (dt + (i : Int) * ts)) := by
  simp only [axpySelfS, StoreKernel.valAt, sctx, vctx, Env.pre, Body.eval, Expr.eval, Env.get, IBin.eval]
  rfl

theorem Update.Lemmas.axpySelfS_independent (a : R) (so ss dt ts : Int) (hts : ts ≠ 0) (d : BufView R .real)
    (n m : Nat) : axpySelfS.Independent (R := R) (a, (so, (ss, (dt, (ts, ()))))) (d, ()) n m := by
  refine StoreKernel.Lemmas.independent_of_inj _ _ _ _ _ fun i s i' s' _ hs _ hs' _ he => ?_
  rw [axpySelfS_countAt] at hs hs'
  rw [axpySelfS_destAt, axpySelfS_destAt] at he
  exact ⟨NumLean.KernelLang.Update.Lemmas.affine_inj hts he, by omega⟩

/-- **`axpySelfS` may store into the buffer it reads** when no source is a destination: a work item loads its
own destination, and its source, which nobody stores to. -/
theorem Update.Lemmas.axpySelfS_inPlace (a : R) (so ss dt ts : Int) (d : BufView R .real) (n m : Nat)
    (hdisj : ∀ i i' : Nat, i < n → i' < n → so + (i : Int) * ss ≠ dt + (i' : Int) * ts) :
    axpySelfS.InPlace (R := R) (a, (so, (ss, (dt, (ts, ()))))) (d, ()) n m 0 := by
  refine StoreKernel.Lemmas.inPlace_of_dests _ _ _ _ _ _ fun i hi => ?_
  refine ⟨by simp [axpySelfS, Body.Loads, Expr.Loads], trivial, fun s _ => ⟨by simp [axpySelfS, Body.Loads, Expr.Loads], ?_⟩⟩
  -- the source is not a destination of the launch
  have hsrc : so + (i : Int) * ss ∉
      (axpySelfS.stores (R := R) (a, (so, (ss, (dt, (ts, ()))))) (d, ()) n).map Prod.fst := by
    intro hmem
    obtain ⟨i', s', hi', _, he⟩ := (StoreKernel.Lemmas.mem_dests _ _ _ _ _).mp hmem
    rw [axpySelfS_destAt] at he
    exact hdisj i i' hi hi' he.symm
  rw [axpySelfS_destAt]
  generalize (axpySelfS.stores (R := R) (a, (so, (ss, (dt, (ts, ()))))) (d, ()) n).map Prod.fst = D at hsrc ⊢
  simp only [axpySelfS]
  simp [Body.Loads, Expr.Loads, Prim.Lemmas.loads_call, EArgs.Loads, Expr.Lemmas.loads_loadN_one, Expr.eval,
    Var.idx, Env.get, vctx, Env.pre, IBin.eval]
  exact fun _ h => absurd h hsrc

/-! ### `gemvS` -/

theorem Update.Lemmas.gemvS_countAt (alpha beta : R) (K ao ar ac xo xs yo ys : Int) (y A x : BufView R .real)
    (n i : Nat) :
    gemvS.countAt (R := R) (alpha, (beta, (K, (ao, (ar, (ac, (xo, (xs, (yo, (ys, ())))))))))) (y, (A, (x, ()))) n i
      = 1 := by
  simp [gemvS, StoreKernel.countAt, Body.eval, Expr.eval]

theorem Update.Lemmas.gemvS_destAt (alpha beta : R) (K ao ar ac xo xs yo ys : Int) (y A x : BufView R .real)
    (n i s : Nat) :
    gemvS.destAt (R := R) (alpha, (beta, (K, (ao, (ar, (ac, (xo, (xs, (yo, (ys, ())))))))))) (y, (A, (x, ()))) n i s
      = yo + (i : Int) * ys := by
  simp [gemvS, StoreKernel.destAt, sctx, Body.eval, Expr.eval, Env.get, IBin.eval]

/-- **What a work item of `gemvS` stores**: `alpha * (the fused sum of the row) + beta * y[yo + i ys]`, by one
more fused multiply-add. -/
theorem Update.Lemmas.gemvS_valAt (alpha beta : R) (K : Nat) (ao ar ac xo xs yo ys : Int) (y A x : BufView R .real)
    (n i s : Nat) :
    gemvS.valAt (R := R) (alpha, (beta, ((K : Int), (ao, (ar, (ac, (xo, (xs, (yo, (ys, ())))))))))) (y, (A, (x, ())))
        n i s
      = ROps.fma alpha (Update.fmaSum (fun k => A.read (ao + (i : Int) * ar + (k : Int) * ac))
          (fun k => x.read (xo + (k : Int) * xs)) K) (beta * y.read (yo + (i : Int) * ys)) := by
  simp only [gemvS, StoreKernel.valAt, sctx, vctx, Env.pre, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set, IBin.eval, RBin.eval,
    ssig, Prim.Lemmas.eval_call, EArgs.eval, Expr.loadN, Bufs.get, Lib.fma]
  rw [NumLean.KernelLang.Lemmas.forLoop_fold_fst, Int.sub_zero, Int.toNat_natCast]
  exact congrArg (fun t => ROps.fma alpha t _) (NumLean.KernelLang.Update.Lemmas.forLoop_fmaSum _ _ K)

theorem Update.Lemmas.gemvS_independent (alpha beta : R) (K ao ar ac xo xs yo ys : Int) (hys : ys ≠ 0)
    (y A x : BufView R .real) (n m : Nat) :
    gemvS.Independent (R := R) (alpha, (beta, (K, (ao, (ar, (ac, (xo, (xs, (yo, (ys, ())))))))))) (y, (A, (x, ())))
      n m := by
  refine StoreKernel.Lemmas.independent_of_inj _ _ _ _ _ fun i s i' s' _ hs _ hs' _ he => ?_
  rw [gemvS_countAt] at hs hs'
  rw [gemvS_destAt, gemvS_destAt] at he
  exact ⟨NumLean.KernelLang.Update.Lemmas.affine_inj hys he, by omega⟩

/-- **`gemvS` may store into the buffer `y` it reads**: a work item loads `y` only at its own destination. -/
theorem Update.Lemmas.gemvS_inPlace (alpha beta : R) (K : Nat) (ao ar ac xo xs yo ys : Int)
    (y A x : BufView R .real) (n : Grid) (m : Nat) :
    gemvS.InPlace (R := R) (alpha, (beta, ((K : Int), (ao, (ar, (ac, (xo, (xs, (yo, (ys, ()))))))))))
      (y, (A, (x, ()))) n m 0 := by
  inplace_of_own gemvS

end

end OpenCLTests.KernelExamplesLib
