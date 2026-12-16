/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil

/-!
# The example kernels on device tensors against host tensors

The device half of NumLean's `Tests/Kernel/Run/Device.lean` (the kernels of NumLean's
`Tests/Kernel/IR/Examples.lean` and the tensor functions of `Tests/Kernel/Lib/TensorFns.lean`, copied here because
NumLean's tests cannot be imported). Every example kernel runs on device tensors (the generated OpenCL, one
launch) and on host tensors (the interpreter), at `Float32` and `Float64`, twice: through `checkLaunch` (the
launch of `k.toKernel` without the proof of independence) and through the instance (`ElemKernel.run` at the host
scalar and at the device scalar):

* kernels of `+ - * /`, `sqrt`, `min`, `max`, `abs`, comparisons, integer arithmetic, loops and branches: **bit
  for bit**;
* the kernel with `exp`, `sin`, `cos`, `log` (`transc`): within `8` units of the precision, relative (the device's
  functions are not the host's);
* `sumLoop` at a value where `sumLoop_real` is exact in floats: the theorem's value `m * x[i]`;
* a generated kernel is built once: running it again builds nothing (`OpenCL.programBuilds`);
* outputs longer and shorter than the inputs, and an empty output;
* the tensor functions `axpyT`, `laplace1DT` on device tensors: 2 launches, 0 syncs, the host's bits, and the
  entries of `axpyT_getElem` and `laplace1DT_getElem`;
* the integer width of a launch (`Kernel.deviceWidth`): 32-bit, 64-bit (`divmod` with `a = -2^31`, `d = -1`;
  `farIndex` with the offset `3e9`), and none, where the semantics runs (`farIndex` with `1e30`). `counter` (an `int` counter
  in a loop) has a bound since NumLean bounds counters, and runs with 32-bit integers.
  `farIndex` with the offset `-5e18` ran with 64-bit integers in the old driver; it has no machine width now
  (the bound of `j - off` is the sum of the magnitudes, more than `2^63`), the semantics runs, and the statement
  that it is a 64-bit launch is in `runKnownFailures`.

`Float64` is skipped on a device without it.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelExamples

/-- `out[i] = a * x[i] + y[i]`. -/
def axpy : ElemKernel .real := kernel% (a : real) [x, y] =>
  return a * x[gid] + y[gid]

/-- A Horner-like loop over a window of `x` with a branch: mutable locals, a loop bound that is a parameter,
integer index arithmetic, and loads that run past the end of `x` (they give `0`). -/
def horner : ElemKernel .real := kernel% (a : real) (m : int) [x, y] =>
  let mut acc := 0.0
  for k in [0:m] do
    acc := acc * a + x[gid + k]
  if acc < 0.0 then
    acc := -acc
  else
    acc := acc + 1
  return acc + y[gid]

/-- The window size is a staging constant: `window 3` and `window 5` are different kernels. -/
def window (w : Nat) : ElemKernel .real := kernel% [x] =>
  let mut s : real := 0
  for k in [0:↑(w)] do
    s := s + x[gid + k - ↑(w / 2)]
  return s / real(↑(w))

/-- `min`, `max`, `abs`, `sqrt`, `select`, comparisons, booleans, an `int` local and a `bool` parameter. -/
def mix : ElemKernel .real := kernel% (lo hi : real) (flip : bool) [x] =>
  let mut v := min(max(x[gid], lo), hi)
  let mut j := gid * 3 - 7
  if (j > 10 && !flip) || v == lo then
    v := sqrt(abs(v)) + real(j)
  let mut far := gid >= len(x) - 5
  return select(flip || far, -v, v) * 0.5

/-- The device's `exp`, `sin`, `cos`, `log` are not the host's: compared within a tolerance. -/
def transc : ElemKernel .real := kernel% [x] =>
  return exp(sin(x[gid])) + log(1.5 + cos(x[gid]) * cos(x[gid]))

/-- `m` times `x[i]`, added in a loop. -/
def sumLoop : ElemKernel .real := kernel% (m : int) [x] =>
  let mut s : real := 0
  for _k in [0:m] do
    s := s + x[gid]
  return s

/-- The 1D second difference. -/
def laplace1D : ElemKernel .real := kernel% [u] =>
  return u[gid - 1] - 2.0 * u[gid] + u[gid + 1]

/-- Integer division and remainder by a parameter, also by `0`, `-1` and a negative divisor. -/
def divmod : ElemKernel .real := kernel% (a d : int) [x] =>
  let q := (gid - 500) / d
  let r := (gid - 500) % d
  return real(q) + real(r) * 0.001 + real(a / d) + real(a % d)

/-- Index arithmetic far outside the buffer that comes back into it: `off` may be larger than any machine
integer. -/
def farIndex : ElemKernel .real := kernel% (off : int) [x] =>
  let j := gid + off
  return x[j - off] + real((j - off) % 7) + real(j / off)

/-- An `int` counter assigned in a loop (bounded by the number of iterations times its increment). -/
def counter : ElemKernel .real := kernel% [x] =>
  let mut c := 0
  for k in [0:5] do
    c := c + k
  return x[gid] + real(c)

/-- The index of the largest of the next `m` elements: an `int` remembered from the loop variable. -/
def argmaxK : ElemKernel .real := kernel% (m : int) [x] =>
  let mut best := 0
  let mut bestVal := x[gid]
  for k in [1:m] do
    if x[gid + k] > bestVal then
      best := k
      bestVal := x[gid + k]
  return real(best)

/-- `axpy` in every model. -/
theorem axpy_evalAt {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (a : R)
    (x y : BufView R .real) (i : Nat) :
    axpy.evalAt (a, ()) (x, y, ()) i = a * x.read (i : Int) + y.read (i : Int) :=
  rfl

/-- `axpy` on elements in bounds. -/
theorem axpy_evalAt_get {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (a : R)
    (x y : BufView R .real) (i : Nat) (hx : i < x.size) (hy : i < y.size) :
    axpy.evalAt (a, ()) (x, y, ()) i = a * x.get i + y.get i := by
  rw [axpy_evalAt, BufView.Lemmas.read_natCast _ i hx, BufView.Lemmas.read_natCast _ i hy]

/-- `laplace1D` in every model, at an interior point of the view. -/
theorem laplace1D_evalAt_get {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (u : BufView R .real) (i : Nat) (h1 : 1 ≤ i) (h2 : i + 1 < u.size) :
    laplace1D.evalAt () (u, ()) i = u.get (i - 1) - litSciVal 20 true 1 * u.get i + u.get (i + 1) := by
  have e : laplace1D.evalAt () (u, ()) i =
      u.read ((i : Int) - 1) - litSciVal 20 true 1 * u.read (i : Int) + u.read ((i : Int) + 1) := rfl
  have hl : ((i : Int) - 1) = ((i - 1 : Nat) : Int) := by omega
  have hr : ((i : Int) + 1) = ((i + 1 : Nat) : Int) := by omega
  rw [e, hl, hr, BufView.Lemmas.read_natCast _ _ (by omega), BufView.Lemmas.read_natCast _ _ (by omega),
    BufView.Lemmas.read_natCast _ _ h2]

section TensorFns

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- `a * x + y`, one kernel. -/
def axpyT {n : Nat} (a : R) (x y : R^[n]) : R^[n] :=
  axpy.run (a, ()) (↑x, ↑y, ()) (Fin n)

/-- The second difference of `u` (with `0` beyond both ends), one kernel. -/
def laplace1DT {n : Nat} (u : R^[n]) : R^[n] :=
  laplace1D.run () (↑u, ()) (Fin n)

theorem axpyT_getElem {n : Nat} (a : R) (x y : R^[n]) (i : Fin n) :
    (axpyT a x y)[i] = a * x[i] + y[i] := by
  refine (ElemKernel.Lemmas.getElem_run axpy _ _ (Fin n) i).trans ?_
  refine (axpy_evalAt_get a _ _ i.val i.isLt i.isLt).trans ?_
  show a * (AnyBuf.ofTensor x).view.get i.val + (AnyBuf.ofTensor y).view.get i.val = _
  simp

theorem laplace1DT_getElem {n : Nat} (u : R^[n]) (i : Fin n) (h1 : 1 ≤ i.val) (h2 : i.val + 1 < n) :
    (laplace1DT u)[i] =
      u[(⟨i.val - 1, by omega⟩ : Fin n)] - litSciVal 20 true 1 * u[i] + u[(⟨i.val + 1, h2⟩ : Fin n)] := by
  refine (ElemKernel.Lemmas.getElem_run laplace1D _ _ (Fin n) i).trans ?_
  refine (laplace1D_evalAt_get (AnyBuf.ofTensor u).view i.val h1 h2).trans ?_
  have g (j : Nat) (hj : j < n) : (AnyBuf.ofTensor u).view.get j = u[(⟨j, hj⟩ : Fin n)] :=
    AnyBuf.Lemmas.view_ofTensor_get u ⟨j, hj⟩
  rw [g _ (by omega), g _ i.isLt, g _ h2]

end TensorFns

/-! ### The same theorems about the functions that launch on the device -/

example {n : Nat} (a : CL Float32) (x y : (CL Float32)^[n]) (i : Fin n) :
    (axpyT a x y)[i] = a * x[i] + y[i] :=
  axpyT_getElem a x y i

example {n : Nat} (u : (CL Float32)^[n]) (i : Fin n) (h1 : 1 ≤ i.val) (h2 : i.val + 1 < n) :
    (laplace1DT u)[i] =
      u[(⟨i.val - 1, by omega⟩ : Fin n)] - litSciVal 20 true 1 * u[i] + u[(⟨i.val + 1, h2⟩ : Fin n)] :=
  laplace1DT_getElem u i h1 h2

/-! The device instances are the OpenCL ones. The host floats use NumLean's host JIT (`Host.Jit.instKernelOpsHost`, found through the model,
since NumLean's `lane/jit-platform`; before it the interpreter `instKernelOpsDefault`): `ElemKernel.run` on host
tensors below runs compiled C, and the reference of every comparison stays the interpreter (`Kernel.evalTensor`). -/

/-- info: instKernelOpsCLFloat32 -/
#guard_msgs in #synth KernelOps (CL Float32)

/-- info: instKernelOpsCLFloat64 -/
#guard_msgs in #synth KernelOps (CL Float64)

/-- info: RealModelOps.toKernelOps -/
#guard_msgs in #synth KernelOps Float32
example : (inferInstance : KernelOps Float32) = Host.Jit.instKernelOpsHost := rfl

/-! ### Helpers of the tests of per-element kernels (used by the other `Kernel*.lean` modules of this group) -/

/-- The value of a host scalar as a `Float`, and the unit of its precision: for the checks within a tolerance. -/
class TestFloat (K : Type) where
  toFloat : K → Float
  eps : Float
  epsName : String

instance : TestFloat Float32 := ⟨fun x => x.toFloat, 1.2e-7, "1.2e-7"⟩
instance : TestFloat Float64 := ⟨fun x => x, 2.3e-16, "2.3e-16"⟩

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
  [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt] [SmallTensorOps KCL KCLt]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K] [KernelOps KCL]

/-- Deterministic data in `[-4, 4]`. -/
def f (K : Type) [TestReal K] (i : Nat) : K :=
  TestReal.ofFloat ((Float.ofNat ((i * 7919 + 13) % 4001) - 2000.0) * 0.002)

/-- **A per-element kernel of reals, checked twice**: the launch of `k.toKernel` over `n` work items
(`checkLaunch`, with the decision `want`), and the instance, `ElemKernel.run` on host tensors against
`ElemKernel.run` on device tensors, bit for bit. -/
def exact (name : String) (k : ElemKernel .real) (params : Env K k.sig.params) (ins : Ins K k.sig.bufs) (n : Nat)
    (want : Want := .any) : IO Unit := do
  checkLaunch name k.toKernel params ins [n] (vec n fun _ => (TestReal.ofFloat 0 : K)) want
  let host := (k.run params ins (Fin n)).data.toArray
  let devT ← inside (fun (p : Env KCL k.sig.params × Ins KCL k.sig.bufs) => k.run p.1 p.2 (Fin n))
    (Env.toDevice k.sig.params params, Ins.toDevice k.sig.bufs ins)
  let dev := (Tensor.toHost devT : Tensor K (Fin n)).data.toArray
  check (host.size == n) s!"{name} {TestReal.name K}: ElemKernel.run on the host returns {host.size} scalars, not {n}"
  check (mism host dev == 0)
    s!"{name} {TestReal.name K}: ElemKernel.run: {mism host dev} of {n} scalars differ ({firstDiff host dev})"
  IO.println s!"Kernel: {name} {TestReal.name K} n={n}: ElemKernel.run on (CL {TestReal.name K})^[{n}] bit for bit"

/-- **A per-element kernel of small arrays, checked twice**: the launch of `k.toKernel` over `n` work items (an
output of `n * s.numel` scalars), and the instance, `ElemKernel.runArr` on host tensors against
`ElemKernel.runArr` on device tensors (`Tensor (SmallTensor (CL K) s) (Fin n)`), bit for bit. -/
def exactArr {r : Rank} {s : Shape r} (name : String) (k : ElemKernel (.arr s)) (params : Env K k.sig.params)
    (ins : Ins K k.sig.bufs) (n : Nat) (want : Want := .any) : IO Unit := do
  checkLaunch name k.toKernel params ins [n] (vec (n * s.numel) fun _ => (TestReal.ofFloat 0 : K)) want
  let host := (k.runArr params ins (Fin n)).data.toArray
  let devT ← inside (fun (p : Env KCL k.sig.params × Ins KCL k.sig.bufs) => k.runArr p.1 p.2 (Fin n))
    (Env.toDevice k.sig.params params, Ins.toDevice k.sig.bufs ins)
  let dev := (Tensor.toHost devT : Tensor (SmallTensor K s) (Fin n)).data.toArray
  check (host.size == n * s.numel)
    s!"{name} {TestReal.name K}: ElemKernel.runArr on the host returns {host.size} scalars, not {n * s.numel}"
  check (mism host dev == 0)
    s!"{name} {TestReal.name K}: ElemKernel.runArr: {mism host dev} of {host.size} scalars differ ({firstDiff host dev})"
  IO.println s!"Kernel: {name} {TestReal.name K} n={n}: ElemKernel.runArr on device tensors of small arrays bit for bit"

/-- The host result and the device result of one launch of a per-element kernel (`checkLaunch` without the
comparison), as flat arrays of `n * out.outWidth` scalars: for a kernel that is compared within a tolerance, or
whose values are checked against a reference. -/
def both {out : Ty} (k : ElemKernel out) (params : Env K k.sig.params) (ins : Ins K k.sig.bufs) (n : Nat) :
    IO (Array K × Array K) := do
  let z : Tensor K (Fin (n * out.outWidth)) := vec _ fun _ => TestReal.ofFloat 0
  let host := (k.toKernel.evalTensor params ins [n] z).data.toArray
  let devT ← inside (fun (p : Ins KCL k.toKernel.sig.bufs × Tensor KCL (Fin (n * out.outWidth))) =>
      devRun k.toKernel (Env.toDevice k.sig.params params) p.1 [n] p.2)
    (Ins.toDevice k.sig.bufs ins, Tensor.ofHost z)
  return (host, (Tensor.toHost devT : Tensor K (Fin (n * out.outWidth))).data.toArray)

/-- The largest absolute value of an array of scalars. -/
def maxAbs [TestFloat K] (a : Array K) : Float := a.foldl (fun m x => max m (TestFloat.toFloat x).abs) 0

/-- **The checks**, at one precision. The old test runs fewer checks at `Float64`; here both precisions run
every check. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [TestFloat K] [KernelOps KCL] : IO Unit := do
  let n := 1000
  let c (x : Float) : K := TestReal.ofFloat x
  let x : Tensor K (Fin n) := vec n (f K)
  let y : Tensor K (Fin n) := vec n fun i => f K (i + 101)
  exact (K := K) "axpy" axpy (c 1.7, ()) (↑x, ↑y, ()) n (.code .i32)
  -- a generated kernel is built once
  let b0 ← OpenCL.programBuilds
  exact (K := K) "axpy (again)" axpy (c 0.3, ()) (↑x, ↑y, ()) n (.code .i32)
  check ((← OpenCL.programBuilds) == b0) s!"axpy {TestReal.name K} was built again"
  IO.println s!"Kernel: axpy {TestReal.name K}: run again, nothing built"
  exact (K := K) "horner m=7" horner (c 0.9, ((7 : Int), ())) (↑x, ↑y, ()) n
  exact (K := K) "horner m=0" horner (c 0.9, ((0 : Int), ())) (↑x, ↑y, ()) n
  exact (K := K) "horner m=-3" horner (c 0.9, ((-3 : Int), ())) (↑x, ↑y, ()) n
  exact (K := K) "window 3" (window 3) () (↑x, ()) n
  exact (K := K) "window 5" (window 5) () (↑x, ()) n
  exact (K := K) "mix" mix (c (-1.5), (c 2.25, (false, ()))) (↑x, ()) n
  exact (K := K) "mix flip" mix (c (-1.5), (c 2.25, (true, ()))) (↑x, ()) n
  exact (K := K) "laplace1D" laplace1D () (↑x, ()) n
  for d in [(3 : Int), -3, 1, -1, 0] do
    exact (K := K) s!"divmod d={d}" divmod ((-2147483648 : Int), (d, ())) (↑x, ()) n
  -- an output longer and shorter than the input, and an empty output
  exact (K := K) "axpy n=1300" axpy (c 1.7, ()) (↑x, ↑y, ()) 1300
  exact (K := K) "axpy n=7" axpy (c 1.7, ()) (↑x, ↑y, ()) 7
  exact (K := K) "axpy n=0" axpy (c 1.7, ()) (↑x, ↑y, ()) 0
  -- the theorem's value where floats are exact: m * x[i] with x[i] a small dyadic number
  let xd : Tensor K (Fin n) := vec n fun i => c (Float.ofNat (i % 64) * 0.25)
  exact (K := K) "sumLoop m=12" sumLoop ((12 : Int), ()) (↑xd, ()) n
  let (_, d) ← both (K := K) sumLoop ((12 : Int), ()) (↑xd, ()) n
  let ref : Array K := Array.ofFn fun (i : Fin n) => c (12 * (Float.ofNat (i.val % 64) * 0.25))
  check (mism ref d == 0) s!"sumLoop {TestReal.name K}: the device result is not m * x[i] ({firstDiff ref d})"
  IO.println s!"Kernel: sumLoop m=12 {TestReal.name K} n={n}: equal to m * x[i] (sumLoop_real)"
  -- the tensor functions (the ones the theorems of NumLean's `Tests/Kernel/Lib/TensorFns.lean` are about), on
  -- device tensors
  let a : K := c 1.7
  let xD : Tensor KCL (Fin n) := Tensor.ofHost x
  let yD : Tensor KCL (Fin n) := Tensor.ofHost y
  let c0 ← OpenCL.counters
  let rD ← inside (fun p : Tensor KCL (Fin n) × Tensor KCL (Fin n) => axpyT (OpenCLType.toDevice a) p.1 p.2) (xD, yD)
  let lD ← inside (fun r : Tensor KCL (Fin n) => laplace1DT r) rD
  let cnt := (← OpenCL.counters) - c0
  check (cnt.kernelLaunches == 2 && cnt.hostSyncs == 0)
    s!"tensor functions {TestReal.name K}: {cnt.kernelLaunches} launches and {cnt.hostSyncs} syncs, expected 2 and 0"
  let rH := axpyT a x y
  let lA := (Tensor.toHost lD : Tensor K (Fin n)).data.toArray
  let rA := (Tensor.toHost rD : Tensor K (Fin n)).data.toArray
  check (mism (laplace1DT rH).data.toArray lA == 0)
    s!"laplace1DT (axpyT a x y) {TestReal.name K}: host and device differ"
  check (mism rH.data.toArray rA == 0) s!"axpyT a x y {TestReal.name K}: host and device differ"
  -- the statements of `axpyT_getElem` and `laplace1DT_getElem`, on the downloaded device result
  let xA := x.data.toArray
  let yA := y.data.toArray
  let two : K := c 2.0
  for i in [0:n] do
    check (TestReal.bits (rA.getD i a) == TestReal.bits (a * xA.getD i a + yA.getD i a))
      s!"axpyT_getElem {TestReal.name K} fails at {i}"
  for i in [1:n - 1] do
    check (TestReal.bits (lA.getD i a) == TestReal.bits (rA.getD (i - 1) a - two * rA.getD i a + rA.getD (i + 1) a))
      s!"laplace1DT_getElem {TestReal.name K} fails at {i}"
  IO.println s!"Kernel: laplace1DT (axpyT a x y) on (CL {TestReal.name K})^[{n}]: 2 launches, 0 syncs, bit for bit, \
    and the entries are those of axpyT_getElem and laplace1DT_getElem"
  -- the integer width is chosen per launch (`Kernel.deviceWidth`); each tier agrees with the host's `Int`
  -- minInt32 / -1 = 2^31 does not fit 32 bits: the 64-bit kernel
  exact (K := K) "divmod a=-2^31 d=-1 (64-bit integers)" divmod ((-2147483648 : Int), ((-1 : Int), ())) (↑x, ()) n (.code .i64)
  exact (K := K) "divmod a=7 d=3 (32-bit integers)" divmod ((7 : Int), ((3 : Int), ())) (↑x, ()) n (.code .i32)
  -- indices beyond 2^31, then beyond 2^63
  let x16 : Tensor K (Fin 16) := vec 16 (f K)
  exact (K := K) "farIndex off=3e9 (64-bit integers)" farIndex ((3000000000 : Int), ()) (↑x, ()) n (.code .i64)
  -- the old driver ran this launch with 64-bit integers (it did not assert it); `Kernel.deviceWidth` gives no
  -- width (see `runKnownFailures`), so the semantics runs: 16 work items
  exact (K := K) "farIndex off=-5e18" farIndex ((-5000000000000000000 : Int), ()) (↑x16, ()) 16
  exact (K := K) "farIndex off=1e30 (no machine integer: the semantics runs)" farIndex ((10 ^ 30 : Int), ()) (↑x16, ()) 16
    .semantics
  -- an `int` assigned in a loop: an index remembered from the loop variable is bounded (the invariant search); a
  -- counter has a bound too (the number of iterations times its increment, `Machine/Bound.lean`): with the
  -- first analysis of NumLean it had none and the semantics ran
  exact (K := K) "counter (int counter in a loop: 32-bit integers)" counter () (↑x16, ()) 16 (.code .i32)
  exact (K := K) "argmaxK m=1000 (remembered loop index, 32-bit integers)" argmaxK ((1000 : Int), ()) (↑x, ()) n (.code .i32)
  -- transcendental functions: a tolerance
  let (h, d) ← both (K := K) transc () (↑x, ()) n
  let toF : K → Float := TestFloat.toFloat
  let eps := TestFloat.eps K
  let epsName := TestFloat.epsName K
  check (h.size == n && d.size == n) s!"transc {TestReal.name K}: sizes {h.size} and {d.size}"
  let worst := (Array.zipWith (fun a b => (toF a - toF b).abs / ((toF a).abs + 1)) h d).foldl max 0
  check (worst ≤ 8 * eps)
    s!"transc {TestReal.name K}: relative difference {worst / eps} eps, more than 8 eps (eps = {epsName})"
  IO.println s!"Kernel: transc (exp, sin, cos, log) {TestReal.name K} n={n}: within {worst / eps} eps (relative; \
    the tolerance is 8 eps, eps = {epsName}; not bit for bit: the device's functions are not the host's)"

/-- **Not what the old test states**: `farIndex` with the offset `-5e18` has integers of at most `5e18 + n`, which
fit 64 bits, and the old driver launched it with 64-bit integers. `Kernel.deviceWidth` gives no width for it. -/
def knownFailures (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps KCL] : IO Unit := do
  let x16 : Tensor K (Fin 16) := vec 16 (f K)
  exact (K := K) "farIndex off=-5e18 (64-bit integers)" farIndex ((-5000000000000000000 : Int), ()) (↑x16, ()) 16
    (.code .i64)

end

/-- The checks that fail (see `knownFailures`); not part of `run`. -/
def runKnownFailures : IO Unit := do
  knownFailures Float32
  if ← hasFp64 then knownFailures Float64

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelExamples
