/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil
import OpenCLTests.KernelExamplesLib

/-!
# Updates in place through strided layouts, on the device

The device half of NumLean's `Tests/Kernel/Lib/Update.lean` and `Tests/Kernel/Lib/UpdateLayout.lean` (the
functions `axpyT`, …, `gerT`, `axpyL` and the proofs they need are copied from there, because NumLean's tests
cannot be imported).

* The store kernels `axpyS`, `scalS`, `mulS`, `axpySelfS`, `gemvS`, `gerS` (`scalS`, `gerS`:
  `NumLean/Kernel/Lib/Update.lean`; the others: NumLean's `Tests/Kernel/Lib/Examples/Update.lean`, copied to
  `KernelExamplesLib.lean`) as
  one launch of their `StoreKernel.toKernel`: into a buffer of its own (`checkLaunch`) and into their first input
  (`checkInPlace`: no allocation), also with destinations and loads outside the buffers, against the interpreter
  on host tensors, **bit for bit**, at `Float32` and `Float64`. Each must run as generated code with 32-bit
  integers.
* The instance: the same generic functions (`StoreKernel.runInPlace` with the proofs of independence and of
  `StoreKernel.InPlace`) at the host scalar and at the device scalar, bit for bit at both precisions, and at
  `Float32` against the same update written as a loop in plain Lean; the operand of an update is unchanged.
* `axpyL`: `axpyS` in place through two flat layouts of NumLean (`Layout h(len) h(n)`) with the injectivity of
  the destination layout, device against host.
* `StoreKernel.run` (not in place) of `axpyS` into another tensor, device against host.
* The counters: an update of an exclusively held buffer is 1 launch, 0 allocations, 0 bytes up, 0 syncs; of a
  buffer that is used again, 1 launch and 1 allocation, and that buffer keeps its contents.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil OpenCLTests.KernelExamplesLib

namespace OpenCLTests.KernelUpdate

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- `y[yo + i ys] := a x[xo + i xs] + y[yo + i ys]` for `i < n`, in place. -/
def axpyT {m k : Nat} (a : R) (xo xs yo ys : Int) (hys : ys ≠ 0) (n : Nat) (x : R^[k]) (y : R^[m]) : R^[m] :=
  axpyS.runInPlace (a, (xo, (xs, (yo, (ys, ()))))) (AnyBuf.ofTensor y, (AnyBuf.ofTensor x, ())) (n : Grid) .here
    (Update.Lemmas.axpyS_independent a xo xs yo ys hys _ _ n m) (Update.Lemmas.axpyS_inPlace a xo xs yo ys _ _ n m)

/-- `out[yo + i ys] := a x[xo + i xs] + y[yo + i ys]` for `i < n`, into `out` (`StoreKernel.run`). -/
def axpyOutT {m k : Nat} (a : R) (xo xs yo ys : Int) (hys : ys ≠ 0) (n : Nat) (x : R^[k]) (y out : R^[m]) : R^[m] :=
  axpyS.run (a, (xo, (xs, (yo, (ys, ()))))) (AnyBuf.ofTensor y, (AnyBuf.ofTensor x, ())) (n : Grid) out
    (Update.Lemmas.axpyS_independent a xo xs yo ys hys _ _ n m)

/-- `y[yo + i ys] := a y[yo + i ys]` for `i < n`, in place. -/
def scalT {m : Nat} (a : R) (yo ys : Int) (hys : ys ≠ 0) (n : Nat) (y : R^[m]) : R^[m] :=
  scalS.runInPlace (a, (yo, (ys, ()))) (AnyBuf.ofTensor y, ()) (n : Grid) .here
    (Update.Lemmas.scalS_independent a yo ys hys _ n m) (Update.Lemmas.scalS_inPlace a yo ys _ n m)

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R] in
/-- `mulS` is independent when the stride of the destination is not zero (copied from NumLean's test: the
library has no such theorem for `mulS`). -/
theorem mulS_independent (xo xs yo ys : Int) (hys : ys ≠ 0) (y x : BufView R .real) (n m : Nat) :
    mulS.Independent (R := R) (xo, (xs, (yo, (ys, ())))) (y, (x, ())) n m := by
  refine StoreKernel.Lemmas.independent_of_inj _ _ _ _ _ fun i s i' s' _ hs _ hs' _ he => ?_
  rw [Update.Lemmas.mulS_countAt] at hs hs'
  rw [Update.Lemmas.mulS_destAt, Update.Lemmas.mulS_destAt] at he
  exact ⟨Update.Lemmas.affine_inj hys he, by omega⟩

/-- `y[yo + i ys] := y[yo + i ys] x[xo + i xs]` for `i < n`, in place. -/
def mulT {m k : Nat} (xo xs yo ys : Int) (hys : ys ≠ 0) (n : Nat) (x : R^[k]) (y : R^[m]) : R^[m] :=
  mulS.runInPlace (xo, (xs, (yo, (ys, ())))) (AnyBuf.ofTensor y, (AnyBuf.ofTensor x, ())) (n : Grid) .here
    (mulS_independent xo xs yo ys hys _ _ n m) (Update.Lemmas.mulS_inPlace xo xs yo ys _ _ n m)

/-- `d[dt + i ts] := a d[so + i ss] + d[dt + i ts]` for `i < n`, in place: the sources are no destinations. -/
def axpySelfT {m : Nat} (a : R) (so ss dt ts : Int) (hts : ts ≠ 0) (n : Nat) (d : R^[m])
    (hdisj : ∀ i i' : Nat, i < n → i' < n → so + (i : Int) * ss ≠ dt + (i' : Int) * ts) : R^[m] :=
  axpySelfS.runInPlace (a, (so, (ss, (dt, (ts, ()))))) (AnyBuf.ofTensor d, ()) (n : Grid) .here
    (Update.Lemmas.axpySelfS_independent a so ss dt ts hts _ n m)
    (Update.Lemmas.axpySelfS_inPlace a so ss dt ts _ n m hdisj)

/-- `y[yo + i ys] := alpha (A x)[i] + beta y[yo + i ys]` for the `n` rows of a row-major `n x K` matrix, in place. -/
def gemvT {m k : Nat} (alpha beta : R) (n K : Nat) (yo ys : Int) (hys : ys ≠ 0) (A : R^[n * K]) (x : R^[k])
    (y : R^[m]) : R^[m] :=
  gemvS.runInPlace (alpha, (beta, ((K : Int), (0, ((K : Int), (1, (0, (1, (yo, (ys, ()))))))))))
    (AnyBuf.ofTensor y, (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ()))) (n : Grid) .here
    (Update.Lemmas.gemvS_independent alpha beta K 0 K 1 0 1 yo ys hys _ _ _ n m)
    (Update.Lemmas.gemvS_inPlace alpha beta K 0 K 1 0 1 yo ys _ _ _ n m)

/-- `A := alpha x yᵀ + A` for a row-major `I x J` matrix, in place. -/
def gerT {I J : Nat} (alpha : R) (x : R^[I]) (y : R^[J]) (A : R^[I * J]) : R^[I * J] :=
  gerS.runInPlace (alpha, (0, (1, (0, (1, (0, ((J : Int), (1, ()))))))))
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, (AnyBuf.ofTensor y, ()))) (Grid.ofDims [I, J]) .here
    (Update.Lemmas.gerS_independent alpha 0 1 0 1 0 J 1 _ _ _ I J (I * J)
      fun g g' _ _ h => Update.Lemmas.gerDest_rowMajor_inj J g g' h)
    (Update.Lemmas.gerS_inPlace alpha 0 1 0 1 0 J 1 _ _ _ (Grid.ofDims [I, J]) (I * J))

end

/-! ### The update through NumLean's layouts (`Tests/Kernel/Lib/UpdateLayout.lean`) -/

/-- The offset of a flat layout. -/
def loff {len m : Nat} (f : Layout h(len) h(m)) : Nat := f.offset.toScalar

/-- The stride of a flat layout. -/
def lstr {len m : Nat} (f : Layout h(len) h(m)) : Nat := f.stride.toScalar.toScalar

/-- A flat layout is an offset and a stride. -/
theorem eval_leaf {len m : Nat} (f : Layout h(len) h(m)) (i : HTuple Nat .leaf) :
    (f.eval i).toScalar = loff f + i.toScalar * lstr f := by
  obtain ⟨⟨off, str⟩, hb⟩ := f
  cases off with | leaf o =>
  cases str with | leaf s =>
  cases s with | leaf s =>
  cases i with | leaf i =>
  rfl

/-- An injective flat layout sends different work items to different positions. -/
theorem layout_inj {len m : Nat} (f : Layout h(len) h(m)) (hf : f.Injective) :
    ∀ i i' : Nat, i < len → i' < len →
      ((loff f : Nat) : Int) + (i : Int) * ((lstr f : Nat) : Int) = (loff f : Int) + (i' : Int) * (lstr f : Int) →
      i = i' := by
  intro i i' hi hi' he
  have hn : loff f + i * lstr f = loff f + i' * lstr f := by exact_mod_cast he
  have key : f.evalFin (FinHTuple.ofNatLt i hi) = f.evalFin (FinHTuple.ofNatLt i' hi') := by
    unfold FinHTupleMap.evalFin
    congr 1
    apply HTuple.Lemmas.toScalar_injective
    rw [eval_leaf, eval_leaf]
    exact hn
  have := congrArg (fun t : FinHTuple h(len) => t.val.toScalar) (hf key)
  exact this

/-- **`y := a x + y` through two flat layouts**, in place: what NumLean's `tensorAxpy` takes. -/
def axpyL {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
    [ArrayType Rs R] [KernelOps R] {len n m : Nat} (a : R) (xs : R^[n]) (xmap : Layout h(len) h(n)) (ys : R^[m])
    (ymap : Layout h(len) h(m)) (hymap : ymap.Injective) : R^[m] :=
  axpyS.runInPlace (a, ((loff xmap : Int), ((lstr xmap : Int), ((loff ymap : Int), ((lstr ymap : Int), ())))))
    (AnyBuf.ofTensor ys, (AnyBuf.ofTensor xs, ())) (len : Grid) .here
    (Update.Lemmas.axpyS_independent_of_inj a _ _ _ _ _ _ len m (layout_inj ymap hymap))
    (Update.Lemmas.axpyS_inPlace a _ _ _ _ _ _ len m)

/-! ### The launches -/

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
  [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]

/-- **The store kernels as one launch**, against the interpreter, at one precision. -/
def launches : IO Unit := do
  let a : K := TestReal.ofFloat 0.75
  let b : K := TestReal.ofFloat (-1.25)
  let y : Tensor K (Fin 40) := vec 40 (g K 1)
  let x : Tensor K (Fin 40) := vec 40 (g K 2)
  let w32 : Want := .code .i32
  -- `axpyS`: strides that leave entries untouched; a negative stride; destinations and loads outside
  for (nm, xo, xs, yo, ys, n) in [("axpyS", (7 : Int), (3 : Int), (2 : Int), (2 : Int), 10),
      ("axpyS_neg", 39, -2, 38, -3, 12), ("axpyS_out", 30, 4, -6, 5, 12)] do
    let p : Env K axpyS.toKernel.sig.params := (a, (xo, (xs, (yo, (ys, ())))))
    checkLaunch nm axpyS.toKernel p (↑y, ↑x, ()) [n] (vec 40 (g K 3)) w32
    checkInPlace nm axpyS.toKernel p (↑y, ↑x, ()) [n] .here w32
  -- an output that is longer and one that is shorter than the buffer `y` the kernel reads
  let p0 : Env K axpyS.toKernel.sig.params := (a, ((0 : Int), ((1 : Int), ((0 : Int), ((1 : Int), ())))))
  checkLaunch "axpyS_long" axpyS.toKernel p0 (↑y, ↑x, ()) [40] (vec 55 (g K 3)) w32
  checkLaunch "axpyS_short" axpyS.toKernel p0 (↑y, ↑x, ()) [40] (vec 25 (g K 3)) w32
  -- `scalS`
  for (nm, yo, ys, n) in [("scalS", (0 : Int), (1 : Int), 40), ("scalS_neg", 39, -5, 8), ("scalS_out", 35, 2, 9)] do
    let p : Env K scalS.toKernel.sig.params := (a, (yo, (ys, ())))
    checkLaunch nm scalS.toKernel p (↑y, ()) [n] (vec 40 (g K 4)) w32
    checkInPlace nm scalS.toKernel p (↑y, ()) [n] .here w32
  -- `mulS`
  for (nm, xo, xs, yo, ys, n) in [("mulS", (0 : Int), (1 : Int), (1 : Int), (3 : Int), 13), ("mulS_out", 36, 1, -2, 3, 9)] do
    let p : Env K mulS.toKernel.sig.params := (xo, (xs, (yo, (ys, ()))))
    checkLaunch nm mulS.toKernel p (↑y, ↑x, ()) [n] (vec 40 (g K 5)) w32
    checkInPlace nm mulS.toKernel p (↑y, ↑x, ()) [n] .here w32
  -- `axpySelfS`: the odd entries get `a` times the even ones; and sources outside
  for (nm, so, ss, dt, ts, n) in [("axpySelfS", (0 : Int), (2 : Int), (1 : Int), (2 : Int), 20), ("axpySelfS_out", -4, 2, 1, 2, 23)] do
    let p : Env K axpySelfS.toKernel.sig.params := (a, (so, (ss, (dt, (ts, ())))))
    checkLaunch nm axpySelfS.toKernel p (↑y, ()) [n] (vec 40 (g K 6)) w32
    checkInPlace nm axpySelfS.toKernel p (↑y, ()) [n] .here w32
  -- `gemvS`: a 5 x 7 matrix with an offset and strides, `y` strided; and a transposed reading with rows outside
  let A : Tensor K (Fin 60) := vec 60 (g K 7)
  for (nm, kk, ao, ar, ac, xo, xs, yo, ys, n) in
      [("gemvS", (7 : Int), (3 : Int), (7 : Int), (1 : Int), (2 : Int), (3 : Int), (5 : Int), (2 : Int), 5),
       ("gemvS_T", 5, 0, 1, 7, 39, -4, 37, -3, 7), ("gemvS_out", 7, 3, 9, 1, 30, 3, 33, 2, 8), ("gemvS_0", 0, 0, 7, 1, 0, 1, 0, 1, 5)] do
    let p : Env K gemvS.toKernel.sig.params := (a, (b, (kk, (ao, (ar, (ac, (xo, (xs, (yo, (ys, ()))))))))))
    checkLaunch nm gemvS.toKernel p (↑y, ↑A, ↑x, ()) [n] (vec 40 (g K 8)) w32
    checkInPlace nm gemvS.toKernel p (↑y, ↑A, ↑x, ()) [n] .here w32
  -- `gerS` over the two axes of the matrix: row-major 5 x 8; strided with an offset; out of the buffer; no
  -- columns
  for (nm, ii, jj, xo, xs, yo, ys, ao, ar, ac) in
      [("gerS", 5, 8, (0 : Int), (1 : Int), (0 : Int), (1 : Int), (0 : Int), (8 : Int), (1 : Int)),
       ("gerS_str", 5, 4, 39, -3, 1, 2, 2, 9, 2), ("gerS_out", 6, 8, 0, 9, 0, 6, 0, 8, 1),
       ("gerS_J0", 6, 0, 0, 1, 0, 1, 0, 8, 1)] do
    let p : Env K gerS.toKernel.sig.params := (a, (xo, (xs, (yo, (ys, (ao, (ar, (ac, ()))))))))
    checkLaunch nm gerS.toKernel p (↑y, ↑x, ↑(vec 40 (g K 9)), ()) [ii, jj] (vec 40 (g K 10)) w32
    checkInPlace nm gerS.toKernel p (↑y, ↑x, ↑(vec 40 (g K 9)), ()) [ii, jj] .here w32

variable [KernelOps K] [KernelOps KCL]

/-- One function of tensors at the host scalar and at the device scalar: equal bits. -/
def sameT (name : String) {m : Nat} (host : Tensor K (Fin m)) (dev : Tensor KCL (Fin m)) : IO Unit := do
  let h := host.data.toArray
  let d := (Tensor.toHost dev : Tensor K (Fin m)).data.toArray
  check (mism h d == 0) s!"{name} {TestReal.name K}: {mism h d} of {m} scalars differ ({firstDiff h d})"
  IO.println s!"Kernel: {name} {TestReal.name K} through the instance, {m} scalars: device = host, bit for bit"

/-- **The instance**: the generic functions at the host scalar and at the device scalar, at one precision. -/
def instances : IO Unit := do
  let m := 1000
  let yh : Tensor K (Fin m) := vec m (g K 11)
  let xh : Tensor K (Fin m) := vec m (g K 12)
  let yd : Tensor KCL (Fin m) := Tensor.ofHost yh
  let xd : Tensor KCL (Fin m) := Tensor.ofHost xh
  let a : K := TestReal.ofFloat 0.75
  let b : K := TestReal.ofFloat (-1.25)
  let ad : KCL := OpenCLType.toDevice a
  let bd : KCL := OpenCLType.toDevice b
  let n := 300
  sameT K "axpyT" (axpyT a 7 3 2 2 (by decide) n xh yh) (axpyT ad 7 3 2 2 (by decide) n xd yd)
  sameT K "axpyOutT (StoreKernel.run)" (axpyOutT a 7 3 2 2 (by decide) n xh yh xh)
    (axpyOutT ad 7 3 2 2 (by decide) n xd yd xd)
  sameT K "scalT" (scalT a 0 1 (by decide) m yh) (scalT ad 0 1 (by decide) m yd)
  sameT K "scalT, negative stride" (scalT a 999 (-5) (by decide) 100 yh) (scalT ad 999 (-5) (by decide) 100 yd)
  sameT K "mulT" (mulT 0 1 1 3 (by decide) n xh yh) (mulT 0 1 1 3 (by decide) n xd yd)
  let k := 500
  have hdisj : ∀ i i' : Nat, i < k → i' < k → (0 : Int) + (i : Int) * 2 ≠ 1 + (i' : Int) * 2 := by intro i i' _ _; omega
  sameT K "axpySelfT" (axpySelfT a 0 2 1 2 (by decide) k yh hdisj) (axpySelfT ad 0 2 1 2 (by decide) k yd hdisj)
  let (rI, rK) := (37, 53)
  let Ah : Tensor K (Fin (rI * rK)) := vec (rI * rK) (g K 13)
  let Ad : Tensor KCL (Fin (rI * rK)) := Tensor.ofHost Ah
  sameT K "gemvT" (gemvT a b rI rK 5 2 (by decide) Ah xh yh) (gemvT ad bd rI rK 5 2 (by decide) Ad xd yd)
  let uh : Tensor K (Fin rI) := vec rI (g K 14)
  let vh : Tensor K (Fin rK) := vec rK (g K 15)
  sameT K "gerT" (gerT a uh vh Ah) (gerT ad (Tensor.ofHost uh) (Tensor.ofHost vh) Ad)
  -- through NumLean's layouts: `x` from 7 with the stride 3, `y` from 2 with the stride 2
  let xmap : Layout h(n) h(m) := FinHTupleMap.strided1D 7 3 (by decide)
  let ymap : Layout h(n) h(m) := FinHTupleMap.strided1D 2 2 (by decide)
  have hinj : ymap.Injective := FinHTupleMap.Lemmas.injective_strided1D 2 2 (by decide)
  sameT K "axpyL (two flat layouts)" (axpyL a xh xmap yh ymap hinj) (axpyL ad xd xmap yd ymap hinj)
  -- the operands of the updates are unchanged
  let ya := (Tensor.toHost yd : Tensor K (Fin m)).data.toArray
  let xa := (Tensor.toHost xd : Tensor K (Fin m)).data.toArray
  let Aa := (Tensor.toHost Ad : Tensor K (Fin (rI * rK))).data.toArray
  check (mism ya yh.data.toArray == 0 && mism xa xh.data.toArray == 0 && mism Aa Ah.data.toArray == 0)
    s!"{TestReal.name K}: an operand of an update in place was changed"
  IO.println s!"Kernel: {TestReal.name K}: the operands of the updates in place are unchanged"

/-- **The counters** of an update in place through the instance. -/
def counts : IO Unit := do
  let m := 1000
  let n := 300
  let yh : Tensor K (Fin m) := vec m (g K 11)
  let xh : Tensor K (Fin m) := vec m (g K 12)
  let a : K := TestReal.ofFloat 0.75
  let want := (axpyT a 7 3 2 2 (by decide) n xh yh).data.toArray
  let xd ← inside (fun (t : Tensor K (Fin m)) => (Tensor.ofHost t : Tensor KCL (Fin m))) xh
  let _ ← inside (fun (t : Tensor KCL (Fin m)) => (Tensor.toHost t : Tensor K (Fin m)).data.toArray.size) xd
  -- an exclusively held `y`: one launch, nothing allocated, nothing transferred
  let yFresh ← inside (fun (t : Tensor K (Fin m)) => (Tensor.ofHost t : Tensor KCL (Fin m))) yh
  let ad : KCL := OpenCLType.toDevice a
  let c0 ← OpenCL.counters
  let d ← inside (fun (y : Tensor KCL (Fin m)) => axpyT ad 7 3 2 2 (by decide) n xd y) yFresh
  let ip := (← OpenCL.counters) - c0
  let da := (Tensor.toHost d : Tensor K (Fin m)).data.toArray
  check (mism want da == 0) s!"axpyT on an exclusive buffer {TestReal.name K}: differs ({firstDiff want da})"
  check (ip.kernelLaunches == 1 && ip.allocations == 0 && ip.bytesUp == 0 && ip.hostSyncs == 0)
    s!"axpyT on an exclusive buffer {TestReal.name K}: {ip.kernelLaunches} launches, {ip.allocations} allocations, \
      {ip.bytesUp} bytes up, {ip.hostSyncs} syncs, expected 1, 0, 0, 0"
  -- a `y` that is used again: the launch copies it on the device, and `y` keeps its contents
  let yShared : Tensor KCL (Fin m) := Tensor.ofHost yh
  let _ ← inside (fun (t : Tensor KCL (Fin m)) => (Tensor.toHost t : Tensor K (Fin m)).data.toArray.size) yShared
  let c2 ← OpenCL.counters
  let d2 ← inside (fun (y : Tensor KCL (Fin m)) => axpyT ad 7 3 2 2 (by decide) n xd y) yShared
  let sh := (← OpenCL.counters) - c2
  let da2 := (Tensor.toHost d2 : Tensor K (Fin m)).data.toArray
  check (mism want da2 == 0) s!"axpyT on a shared buffer {TestReal.name K}: differs ({firstDiff want da2})"
  check (mism (Tensor.toHost yShared : Tensor K (Fin m)).data.toArray yh.data.toArray == 0)
    s!"axpyT on a shared buffer {TestReal.name K}: the operand was changed"
  check (sh.kernelLaunches == 1 && sh.allocations == 1 && sh.bytesUp == 0 && sh.hostSyncs == 0)
    s!"axpyT on a shared buffer {TestReal.name K}: {sh.kernelLaunches} launches, {sh.allocations} allocations, \
      {sh.bytesUp} bytes up, {sh.hostSyncs} syncs, expected 1, 1, 0, 0"
  IO.println s!"Kernel: axpyT {TestReal.name K} in place through the instance: an exclusive y: {ip.kernelLaunches} \
    launch, {ip.allocations} allocations, {ip.bytesUp} bytes up, {ip.hostSyncs} syncs; a y used again: \
    {sh.kernelLaunches} launch, {sh.allocations} allocation, y unchanged"

end

def same32 (a b : Array Float32) : Bool :=
  a.size == b.size && (a.toList.zip b.toList).all fun (u, v) => u.toBits == v.toBits

/-- **The device against the same updates written as loops in plain Lean**, at `Float32` (the old test). -/
def loops : IO Unit := do
  let m := 1000
  let yh : Float32^[m] := Tensor.ofFn fun i => Float32.ofNat ((i.val * 13 + 5) % 23) * 0.25 - 2
  let xh : Float32^[m] := Tensor.ofFn fun i => Float32.ofNat ((i.val * 31 + 7) % 29) * 0.125 - 1.5
  let ya := yh.data.toArray
  let xa := xh.data.toArray
  let yd : (CL Float32)^[m] := Tensor.ofHost yh
  let xd : (CL Float32)^[m] := Tensor.ofHost xh
  let a : Float32 := 0.75
  let ad : CL Float32 := OpenCLType.toDevice a
  let dev {k : Nat} (t : (CL Float32)^[k]) : Array Float32 := (Tensor.toHost t : Float32^[k]).data.toArray
  let n := 300
  let ref := (List.range n).foldl (fun (r : Array Float32) i => r.set! (2 + i * 2) (Float32.fma a xa[7 + i * 3]! ya[2 + i * 2]!)) ya
  check (same32 (dev (axpyT ad 7 3 2 2 (by decide) n xd yd)) ref) "axpyS: the device differs from the loop"
  check (same32 (dev yd) ya) "axpyS: the operand changed"
  let ref2 := (List.range m).foldl (fun (r : Array Float32) i => r.set! i (a * ya[i]!)) ya
  check (same32 (dev (scalT ad 0 1 (by decide) m yd)) ref2) "scalS: the device differs from the loop"
  let ref3 := (List.range 100).foldl (fun (r : Array Float32) i => r.set! (999 - i * 5) (a * ya[999 - i * 5]!)) ya
  check (same32 (dev (scalT ad 999 (-5) (by decide) 100 yd)) ref3) "scalS, negative stride: the device differs from the loop"
  let ref4 := (List.range n).foldl (fun (r : Array Float32) i => r.set! (1 + i * 3) (ya[1 + i * 3]! * xa[i]!)) ya
  check (same32 (dev (mulT 0 1 1 3 (by decide) n xd yd)) ref4) "mulS: the device differs from the loop"
  let k := 500
  let ref5 := (List.range k).foldl (fun (r : Array Float32) i => r.set! (1 + i * 2) (Float32.fma a ya[i * 2]! ya[1 + i * 2]!)) ya
  have hdisj : ∀ i i' : Nat, i < k → i' < k → (0 : Int) + (i : Int) * 2 ≠ 1 + (i' : Int) * 2 := by intro i i' _ _; omega
  check (same32 (dev (axpySelfT ad 0 2 1 2 (by decide) k yd hdisj)) ref5) "axpySelfS: the device differs from the loop"
  let (rI, rK) := (37, 53)
  let Ah : Float32^[rI * rK] := Tensor.ofFn fun i => Float32.ofNat ((i.val * 31 + 3) % 29) * 0.125 - 1.5
  let Aa := Ah.data.toArray
  let Ad : (CL Float32)^[rI * rK] := Tensor.ofHost Ah
  let b : Float32 := -1.25
  let ref6 := (List.range rI).foldl (fun (r : Array Float32) i =>
    let row := (List.range rK).foldl (fun acc k => Float32.fma Aa[i * rK + k]! xa[k]! acc) 0
    r.set! (5 + i * 2) (Float32.fma a row (b * ya[5 + i * 2]!))) ya
  check (same32 (dev (gemvT ad (OpenCLType.toDevice b) rI rK 5 2 (by decide) Ad xd yd)) ref6)
    "gemvS: the device differs from the loop"
  let uh : Float32^[rI] := Tensor.ofFn fun i => Float32.ofNat ((i.val * 7 + 2) % 19) * 0.5 - 3
  let vh : Float32^[rK] := Tensor.ofFn fun i => Float32.ofNat ((i.val * 11 + 1) % 17) * 0.25 - 1
  let ua := uh.data.toArray
  let va := vh.data.toArray
  let ref7 : Array Float32 := Array.ofFn fun (p : Fin (rI * rK)) =>
    Float32.fma (a * ua[p.val / rK]!) va[p.val % rK]! Aa[p.val]!
  check (same32 (dev (gerT ad (Tensor.ofHost uh) (Tensor.ofHost vh) Ad)) ref7) "gerS: the device differs from the loop"
  IO.println "Kernel: axpyS, scalS (also a negative stride), mulS, axpySelfS, gemvS (37x53, y strided), gerS in \
    place through the instance, Float32: device = the loop in plain Lean, bit for bit; the operand unchanged"

def run : IO Unit := do
  launches Float32
  instances Float32
  counts Float32
  loops
  if ← hasFp64 then
    launches Float64
    instances Float64
    counts Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelUpdate
