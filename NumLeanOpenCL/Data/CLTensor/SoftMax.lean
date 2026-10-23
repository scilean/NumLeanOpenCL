module

public import NumLeanOpenCL.Data.CLTensor.MaxEntry
public import NumLeanOpenCL.Spec.SumExp

/-!
# `CLTensor.sumExpSub`, `CLTensor.logSumExp` and `CLTensor.softmax`: the softmax family as kernels

`CLTensor.sumExpSub x m` on `x : (CL Float32)^[n + 1]` and a device scalar `m` runs the kernels
`rsumexp_stage1` (`opencl/rops.cl`) and `reduce_stage2` (`opencl/reduce.cl`) (`c/numleanopencl_rops.c`). Its
logical body is `OpenCL.Spec.sumExpSub x (Layout.id _) m`: the strided lane/halving tree of the dot
(`Spec.treeSum`, `L = 256` lanes, `G = 64` groups) over the terms `ROps.exp (x[i] - m)`, each formed per
element (`d = x[i] - m; t = exp d; acc = acc + t`, one float operation per statement, the OpenCL built-in
`exp`). The tree is not exact anyway (it adds), so unlike the max it needs no order-preserving variant.

The shift `m` is a scalar argument of the kernel (plan rule 2): a host scalar is passed by value, a pending
one (the result of `CLTensor.maxEntry`) is read by the kernel from its buffer. No sync, no upload.

`CLTensor.logSumExp x = m + log (sumExpSub x m)` with `m = CLTensor.maxEntry x`: the shape of NumLean's
`Rounding.logSumExp` with the tree sum. It is 6 launches before the readback: 2 for the max, 2 for the sum
and one each for the device-scalar `log` and `+` (pending in, pending out, no sync).

`CLTensor.softmax x` is `exp (x[i] - m) / s` with `m = CLTensor.maxEntry x` and `s = CLTensor.sumExpSub x m`: NumLean's
`Rounding.softmax` with the tree sum. The fused kernel `rsoftmax` computes `d = x[i] - m; e = exp d; q = e / s` per
element with `m` and `s` as scalar arguments (host by value, pending read on the device). Its run-time body calls
`maxEntry`, `sumExpSub` and `softmaxBuf` (the launcher) with `x` owned only in the last call, so that an exclusive `x`
is overwritten in place (the reductions that read it were enqueued earlier on the in-order queue): 5 launches and
4 allocations before the readback, 1 more allocation (a copy) when `x` is shared. The `/` is the OpenCL division:
correctly rounded only on devices that guarantee it, so each element may differ from the host's by the `exp` ulps
and one more ulp.

**What is exact and what is not.** `CLTensor.maxEntry` is NumLean's `Tensor.maxEntry`, bit for bit. The sum is
the tree sum, not NumLean's sequential `Rounding.sumExpSub`; over a commutative monoid the two are the same
sum (`OpenCL.Spec.sumExpSubWith_id_eq_foldl`), on floating point they differ in the rounding of the additions,
and the device `exp` differs from the host's by a few ulps (plan rule 5). Documented bounds, with `W = Σ exp
(xᵢ - m)` (all terms are nonnegative, `W ≥ 1` when the maximum is finite) and `N = n + 1` terms:
* between the tree and NumLean's sequential `Rounding.sumExpSub` on the host, the summation bound of the dot
  (any summation tree, each sum within `γ(N+2)·W` of the exact sum of its terms):
  `|tree − seq| ≤ 2·γ(N+2)·W + (N+2)·2^-126`, plus the difference of the terms, the `exp` of the device
  against that of the host, a few ulps each (the tests use `8` ulp `= 2^-20` relative, so `2^-20·W` in all);
* `logSumExp`: the relative error of the sum, divided by `W`, passes to the `log` (`log (s (1 + δ)) = log s +
  δ`), plus the `log` of the device and the rounding of the final addition (a few ulps of the result);
* `softmax`, per element: the `exp` ulps of the numerator, one rounding of the division, and the relative error of
  `s` (the bound above divided by `W`).
They are not theorems: NumLean's rounding bounds are for left folds; instantiating them for a tree is out of
scope. The tests check the bounds against NumLean's sequential definitions and report the ulp distances.

The launchers `sumExpSubRaw` and `softmaxRaw` keep `CLFloat32`/`Float32` (no `OpenCLType` binder, as the other `…Raw`
externs); the unsafe Lean body of `sumExpSubRaw` is `default`, from a borrowed `[Inhabited CLFloat32]` that the C side
ignores.
-/

public section

namespace NumLean

namespace CLTensor

open Tensor

section Raw

-- The `…Raw` extern keeps `CLFloat32`: an `OpenCLType` binder would become an extern argument.

/-- The launcher behind `sumExpSub` (`c/numleanopencl_rops.c`, kernels `rsumexp_stage1` and `reduce_stage2`):
the reduction tree over `exp (xs[off + Σ idx·stride] - m)` for the row-major multi-indices `idx` below
`extents`, as a pending device scalar. `m` and `xs` are borrowed. The C side checks that the layout stays in
bounds. Only `sumExpSubImpl` calls it; its body is never used. -/
@[extern "numleanopencl_rops_sumexpsub"]
unsafe def sumExpSubRaw {e : @& Nat} [_inst : @& ByteRepr Float32 e] [NeZero e]
    [_dflt : @& Inhabited CLFloat32] (_m : @& CLFloat32) (_xs : @& CLBuffer Float32)
    (_extents : @& Array USize) (_off : USize) (_strides : @& Array USize) : CLFloat32 :=
  default

/-- The launcher behind `softmax` (`c/numleanopencl_rops.c`, kernel `rsoftmax`): `xs[off + Σ idx·stride] :=
exp (xs[…] - m) / s` for every multi-index `idx` below `extents`. `m` and `s` are borrowed, `xs` consumed: an
exclusive device buffer is written in place (1 launch, 0 allocations), a shared one is copied on the device first.
Only `softmaxBufImpl` calls it; its body is never used. -/
@[extern "numleanopencl_rops_softmax"]
unsafe def softmaxRaw {e : @& Nat} [_inst : @& ByteRepr Float32 e] [NeZero e] (_m _s : @& CLFloat32)
    (xs : CLBuffer Float32) (_extents : @& Array USize) (_off : USize) (_strides : @& Array USize) :
    CLBuffer Float32 :=
  xs

end Raw

/-- Run-time body of `sumExpSub`: the descriptor of the identity layout and one call of `sumExpSubRaw`. -/
@[inline] unsafe def sumExpSubImpl {n : Nat} (x : (CL Float32)^[n + 1]) (m : CL Float32) : CL Float32 :=
  sumExpSubRaw m x.data (CLScalar.layoutExtents h(n + 1)) (CLScalar.layoutOffset (Layout.id h(n + 1)))
    (CLScalar.layoutStrides (Layout.id h(n + 1)))

/-- `Σ exp (x[i] - m)` over a nonempty device vector, in the fixed reduction tree of plan rule 5: logically
`OpenCL.Spec.sumExpSub` at the identity layout; at run time two kernel launches and a pending device scalar
(no sync, also for a pending `m`). -/
@[expose, implemented_by sumExpSubImpl]
def sumExpSub {n : Nat} (x : (CL Float32)^[n + 1]) (m : CL Float32) : CL Float32 :=
  OpenCL.Spec.sumExpSub x (Layout.id h(n + 1)) m

/-- Max-shifted `logsumexp` on the device: `m + log (Σ exp (x[i] - m))` with `m = CLTensor.maxEntry x`, the
shape of NumLean's `Rounding.logSumExp` with the tree sum. 6 kernel launches (the `log` and `+` are
device-scalar kernels) and a pending device scalar, no sync. -/
@[expose] def logSumExp {n : Nat} (x : (CL Float32)^[n + 1]) : CL Float32 :=
  let m := maxEntry x
  m + ROps.log (sumExpSub x m)

/-- The logical body of `softmax` for a given shift `m` and sum `s`: `exp (x[i] - m) / s` for every entry. -/
@[expose] def softmaxWith {n : Nat} (x : (CL Float32)^[n + 1]) (m s : CL Float32) : (CL Float32)^[n + 1] :=
  Tensor.ofFn fun i => ROps.exp (x[i] - m) / s

/-- Run-time body of `softmaxBuf`: the descriptor of the identity layout and one call of `softmaxRaw`. -/
@[inline] unsafe def softmaxBufImpl {n : Nat} (x : (CL Float32)^[n + 1]) (m s : CL Float32) :
    CLBuffer Float32 :=
  softmaxRaw m s x.data (CLScalar.layoutExtents h(n + 1)) (CLScalar.layoutOffset (Layout.id h(n + 1)))
    (CLScalar.layoutStrides (Layout.id h(n + 1)))

/-- The storage of `softmaxWith x m s`; at run time one launch of `rsoftmax`, in place when the storage of
`x` is exclusive (the shift `m` and the sum `s` may be pending: no sync). -/
@[implemented_by softmaxBufImpl]
def softmaxBuf {n : Nat} (x : (CL Float32)^[n + 1]) (m s : CL Float32) : CLBuffer Float32 :=
  (softmaxWith x m s).data

theorem size_softmaxBuf {n : Nat} (x : (CL Float32)^[n + 1]) (m s : CL Float32) :
    (softmaxBuf x m s).size = n + 1 :=
  CLScalar.size_data_eq _

/-- Run-time body of `softmax`: `maxEntry`, `sumExpSub` (both borrow `x`) and the launcher, which takes `x`
last, so that an exclusive `x` is overwritten in place. -/
unsafe def softmaxImpl {n : Nat} (x : (CL Float32)^[n + 1]) : (CL Float32)^[n + 1] :=
  let m := maxEntryImpl x
  let s := sumExpSubImpl x m
  CLScalar.tensorOfBuffer (softmaxBuf x m s) (size_softmaxBuf x m s)

/-- Max-shifted `softmax` on the device: `exp (x[i] - m) / s` with `m = CLTensor.maxEntry x` and `s =
CLTensor.sumExpSub x m`, the body of NumLean's `Rounding.softmax` with the tree sum. 5 kernel launches (the max 2,
the sum 2 and the fused `rsoftmax`) and a device tensor whose elements are pending (no sync); `x` is overwritten in
place when it is exclusive. -/
@[expose, implemented_by softmaxImpl]
def softmax {n : Nat} (x : (CL Float32)^[n + 1]) : (CL Float32)^[n + 1] :=
  let m := maxEntry x
  let s := sumExpSub x m
  Tensor.ofFn fun i => ROps.exp (x[i] - m) / s

/-! ### The logical bodies -/

theorem sumExpSub_def {n : Nat} (x : (CL Float32)^[n + 1]) (m : CL Float32) :
    sumExpSub x m = OpenCL.Spec.sumExpSub x (Layout.id h(n + 1)) m :=
  rfl

theorem logSumExp_def {n : Nat} (x : (CL Float32)^[n + 1]) :
    logSumExp x = maxEntry x + ROps.log (sumExpSub x (maxEntry x)) :=
  rfl

/-- **`logSumExp` is NumLean's shape with the exact max**: `m + log (Σ exp (x[i] - m))` with `m` NumLean's
sequential `Tensor.maxEntry` (`maxEntry_eq`) and the sum the tree sum. -/
theorem logSumExp_eq {n : Nat} (x : (CL Float32)^[n + 1]) :
    logSumExp x = Tensor.maxEntry x + ROps.log (sumExpSub x (Tensor.maxEntry x)) := by
  rw [logSumExp_def, maxEntry_eq]

theorem softmax_def {n : Nat} (x : (CL Float32)^[n + 1]) :
    softmax x = softmaxWith x (maxEntry x) (sumExpSub x (maxEntry x)) :=
  rfl

/-- **`softmax` is NumLean's shape with the exact max**: `exp (x[i] - m) / s` with `m` NumLean's sequential
`Tensor.maxEntry` (`maxEntry_eq`) and `s` the tree sum. -/
theorem softmax_eq {n : Nat} (x : (CL Float32)^[n + 1]) :
    softmax x = Tensor.ofFn fun i => ROps.exp (x[i] - Tensor.maxEntry x) /
      sumExpSub x (Tensor.maxEntry x) := by
  rw [softmax_def, ← maxEntry_eq]
  rfl

/-! ### On the host -/

/-- The host value of `sumExpSub` is the same tree evaluated on the host data, with the host value of
`m`. -/
theorem toHost_sumExpSub {n : Nat} (x : (CL Float32)^[n + 1]) (m : CL Float32) :
    OpenCLType.toHost (sumExpSub x m) =
      OpenCL.Spec.sumExpSub (Ks := Buffer Float32) (Tensor.toHost (X := Float32) x)
        (Layout.id h(n + 1)) (OpenCLType.toHost m : Float32) :=
  OpenCL.Spec.map_sumExpSub (OpenCLType.toHost : CL Float32 → Float32)
    (CLRingScalar.toHost_zero (K := Float32) (n := 4)) (CLRingScalar.toHost_add (K := Float32) (n := 4))
    CLFloat32.toHost_sub CLFloat32.toHost_exp x (Layout.id h(n + 1)) _ (Layout.id h(n + 1))
    (fun _ => CLScalar.atLayout_toHost x _ _) m

/-- The host value of `logSumExp` is `m + log (sumExpSub x m)` on the host, with `m` NumLean's
`Tensor.maxEntry` of the host data and the tree sum of the host data. -/
theorem toHost_logSumExp {n : Nat} (x : (CL Float32)^[n + 1]) :
    OpenCLType.toHost (logSumExp x) =
      Tensor.maxEntry (Tensor.toHost (X := Float32) x) +
        ROps.log (OpenCL.Spec.sumExpSub (Ks := Buffer Float32) (Tensor.toHost (X := Float32) x)
          (Layout.id h(n + 1)) (Tensor.maxEntry (Tensor.toHost (X := Float32) x))) := by
  have hm : CLFloat32.toHost (maxEntry x) = Tensor.maxEntry (Tensor.toHost (X := Float32) x) :=
    toHost_maxEntry x
  have hs : CLFloat32.toHost (sumExpSub x (maxEntry x)) =
      OpenCL.Spec.sumExpSub (Ks := Buffer Float32) (Tensor.toHost (X := Float32) x)
        (Layout.id h(n + 1)) (Tensor.maxEntry (Tensor.toHost (X := Float32) x)) :=
    (toHost_sumExpSub x (maxEntry x)).trans (by rw [show (OpenCLType.toHost (maxEntry x) : Float32) = _ from hm])
  change CLFloat32.toHost (maxEntry x + ROps.log (sumExpSub x (maxEntry x))) = _
  rw [CLFloat32.toHost_add, hm]
  change _ + CLFloat32.toHost (CLFloat32.log (sumExpSub x (maxEntry x))) = _
  rw [CLFloat32.toHost_log, hs]
  rfl

/-- The host image of `softmax`: `exp (x[i] - m') / s'` on the host data, with `m'` NumLean's `Tensor.maxEntry`
of the host data and `s'` the tree sum `Spec.sumExpSub` of the host data. It is NumLean's `Rounding.softmax`
of `Tensor.toHost x` except that `s'` is the tree sum, not the sequential one. -/
theorem toHost_softmax {n : Nat} (x : (CL Float32)^[n + 1]) :
    Tensor.toHost (X := Float32) (softmax x) =
      Tensor.ofFn fun i : Fin (n + 1) =>
        ROps.exp ((Tensor.toHost (X := Float32) x)[i] - Tensor.maxEntry (Tensor.toHost (X := Float32) x)) /
          OpenCL.Spec.sumExpSub (Ks := Buffer Float32) (Tensor.toHost (X := Float32) x)
            (Layout.id h(n + 1)) (Tensor.maxEntry (Tensor.toHost (X := Float32) x)) := by
  have hm : CLFloat32.toHost (maxEntry x) = Tensor.maxEntry (Tensor.toHost (X := Float32) x) :=
    toHost_maxEntry x
  have hs : CLFloat32.toHost (sumExpSub x (maxEntry x)) =
      OpenCL.Spec.sumExpSub (Ks := Buffer Float32) (Tensor.toHost (X := Float32) x)
        (Layout.id h(n + 1)) (Tensor.maxEntry (Tensor.toHost (X := Float32) x)) :=
    (toHost_sumExpSub x (maxEntry x)).trans (by rw [show (OpenCLType.toHost (maxEntry x) : Float32) = _ from hm])
  apply Tensor.ext
  intro i
  rw [Tensor.getElem_toHost, softmax_def]
  unfold softmaxWith
  simp only [Tensor.getElem_ofFn]
  change CLFloat32.toHost (ROps.exp (x[i] - maxEntry x) / sumExpSub x (maxEntry x)) = _
  rw [CLFloat32.toHost_div]
  change CLFloat32.toHost (CLFloat32.exp (x[i] - maxEntry x)) / _ = _
  rw [CLFloat32.toHost_exp, CLFloat32.toHost_sub, hm, hs, Tensor.getElem_toHost]
  rfl

end CLTensor

end NumLean

/-! ### The tree sum and NumLean's sequential `sumExpSub` -/

namespace NumLean.OpenCL.Spec

open Tensor

section Sequential

variable {R Rs : Type} [ArrayType Rs R] [HasDefaultFlatRepr R Rs]

/-- **The tree and NumLean's sequential `sumExpSub` differ only in the order of the additions**: over a
commutative monoid the tree sum at the identity layout is the left fold `Fin.foldl (n + 1) (fun s i => s +
ex (x[i] - m)) 0` of NumLean's `Rounding.sumExpSub` (with `ex = ROps.exp`). -/
theorem sumExpSubWith_id_eq_foldl [AddCommMonoid R] [Sub R] (ex : R → R) {n : Nat}
    (x : Tensor R (Fin (n + 1))) (m : R) :
    sumExpSubWith ex x (Layout.id h(n + 1)) m =
      Fin.foldl (n + 1) (fun s i => s + ex (x[i] - m)) 0 := by
  rw [← foldl_entryAt_id (fun s a => s + ex (a - m)) 0 x]
  rw [sumExpSubWith, treeSum_eq_sum]
  rw [fin_foldl_eq_foldl_ofFn _ (fun j => entryAt x (Layout.id h(n + 1)) j) (fun s a => s + ex (a - m)) 0]
  rw [foldl_add_eq_sum_map (fun a => ex (a - m)), zero_add, List.map_ofFn, List.sum_ofFn]
  rfl

end Sequential

end NumLean.OpenCL.Spec
