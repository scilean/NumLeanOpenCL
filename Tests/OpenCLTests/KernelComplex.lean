/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelExamples
import NumLean.Kernel.Complex.Fn

/-!
# Complex scalars as `real[2]`: buffers, parameters and outputs of small arrays on the device

Complex tensors are planned as buffers of `real[2]` of the same kernels (NumLean's `NumLean/Kernel/Complex/`: the
kernel functions `cadd`, `csub`, `cmul`, `cconj`, `cscale`, `cmuladd` of `Complex/Fn.lean` and the expressions of
`Complex/Expr.lean`). This module makes sure that buffers, parameters and outputs of `real[2]` work on the
device. Every kernel runs on device tensors (the generated OpenCL) and on host tensors (the interpreter), **bit
for bit**, at `Float32` and `Float64`:

* `caxpy`: `z[i] = a * x[i] + y[i]` with a `real[2]` parameter (`cmuladd`);
* `cmulConj`: `z[i] = x[i] * conj(y[i + 1])` (`cmul`, `cconj`; the last load is outside the buffer);
* `cmix`: `z[i] = s * (x[i] + y[i]) - conj(a)` with a real and a `real[2]` parameter (`cscale`, `cadd`, `csub`);
* `cnorm2`: `|x[i]|^2`, a real output from a buffer of `real[2]`;

each through `checkLaunch` and through the instance on `Tensor (SmallTensor (CL K) h(2)) (Fin n)`
(`ElemKernel.runArr`, `ElemKernel.run`), and `caxpy`, `cmulConj` also against the formulas on the parts written in
plain Lean with the operations of the host scalar;

* `caxpyT`, the tensor function of `caxpy`, on device tensors: 1 launch, 0 syncs;
* `caxpyStore`: a kernel built from the expressions of `Complex/Expr.lean` (`Expr.cmuladd`, `Expr.cconjIf`) with an
  output of `real[2]`: the work item `i` stores `y[i] + a * conj(x[i])` at the element `i + off`; with `off = 1`
  the first element keeps its initial contents and the last store is outside and dropped;
* `caxpyFlat`: the update in place of a complex tensor through the flat storage of its parts (what `Cx.flatPairs`
  gives): `y` is a buffer of `2 n` reals that the launch reads and stores into (`checkInPlace`: no allocation),
  `x` a buffer of `real[2]`, `a` a `real[2]` parameter; the result is the one of `caxpy`.

`NumLean/Kernel/Complex/` has no store kernel and no update in place of its own, and a launch in place takes a
buffer of reals (`Kernel.runInPlace` has `j : Var k.sig.bufs .real`): `caxpyFlat` is the form such an update has
today.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil
open OpenCLTests.KernelExamples (exact exactArr both)

namespace OpenCLTests.KernelComplex

/-- `z[i] = a * x[i] + y[i]`. -/
def caxpy : ElemKernel (.vec 2) := kernel% (a : real[2]) [x : real[2], y : real[2]] : real[2] =>
  return cmuladd(y[gid], a, x[gid])

/-- `z[i] = x[i] * conj(y[i + 1])`. -/
def cmulConj : ElemKernel (.vec 2) := kernel% [x : real[2], y : real[2]] : real[2] =>
  return cmul(x[gid], cconj(y[gid + 1]))

/-- `z[i] = s * (x[i] + y[i]) - conj(a)`. -/
def cmix : ElemKernel (.vec 2) := kernel% (s : real) (a : real[2]) [x : real[2], y : real[2]] : real[2] =>
  let t := cadd(x[gid], y[gid])
  return csub(cscale(s, t), cconj(a))

/-- `|x[i]|^2`: the real part of `x[i] * conj(x[i])` (its imaginary part is added: it is zero). -/
def cnorm2 : ElemKernel .real := kernel% [x : real[2]] =>
  let p := cmul(x[gid], cconj(x[gid]))
  return p[0] + p[1]

/-- A kernel with an output of `real[2]`, built from the expressions of `Complex/Expr.lean`: the work item `i`
stores `y[i] + a * conj(x[i])` at the element `i + off`. Parameters: `a`, `off`; buffers: `x`, `y`. -/
def caxpyStore : Kernel where
  sig := { params := [.vec 2, .int], bufs := [.vec 2, .vec 2], outs := [.vec 2] }
  shared := []
  sharedSizes := []
  groupAxes := []
  body := .step (.store .here (.ibin .add .gid (.param (.there (.there .here))))
    (Expr.cmuladd (.load (.there .here) .gid) (.param (.there .here)) (Expr.cconjIf true (.load .here .gid))))

/-- The update in place of a complex tensor through the flat storage of its parts: `y[i] := a * x[i] + y[i]` with
`y` a buffer of `2 n` reals (the parts of `n` complex scalars) that is also the output. -/
def caxpyFlat : Kernel := kernel% (a : real[2]) [y, x : real[2]] -> [out] items 1 =>
  let p := x[gid]
  let yr := y[2 * gid]
  let yi := y[2 * gid + 1]
  out[2 * gid] := yr + (a[0] * p[0] - a[1] * p[1])
  out[2 * gid + 1] := yi + (a[0] * p[1] + a[1] * p[0])

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- `a * x + y` on tensors of `real[2]`, one kernel. -/
def caxpyT {n : Nat} (a : SmallTensor R h(2)) (x y : Tensor (SmallTensor R h(2)) (Fin n)) :
    Tensor (SmallTensor R h(2)) (Fin n) :=
  caxpy.runArr (a, ()) (↑x, ↑y, ()) (Fin n)

end

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps KCL] : IO Unit := do
  let n := 257
  let c (x : Float) : K := TestReal.ofFloat x
  let x : Tensor (SmallTensor K h(2)) (Fin n) := vecs n h(2) fun i j => g K 31 (2 * i + j)
  let y : Tensor (SmallTensor K h(2)) (Fin n) := vecs n h(2) fun i j => g K 77 (2 * i + j)
  let a : SmallTensor K h(2) := SmallTensor.ofFlat fun j => if j.val = 0 then c 0.7 else c (-1.3)
  let xa := x.data.toArray
  let ya := y.data.toArray
  let re (v : Array K) (i : Nat) : K := v.getD (2 * i) (c 0)
  let im (v : Array K) (i : Nat) : K := v.getD (2 * i + 1) (c 0)
  let ar : K := c 0.7
  let ai : K := c (-1.3)
  -- `z = a * x + y`: the parts in the order of `cmuladd`
  exactArr (K := K) "caxpy (real[2] parameter, buffers and output)" caxpy (a, ()) (↑x, ↑y, ()) n (.code .i32)
  let (_, d) ← both (K := K) caxpy (a, ()) (↑x, ↑y, ()) n
  let axpyRef : Array K := Array.ofFn fun (k : Fin (n * 2)) =>
    let i := k.val / 2
    if k.val % 2 == 0 then re ya i + (ar * re xa i - ai * im xa i) else im ya i + (ar * im xa i + ai * re xa i)
  check (mism axpyRef d == 0) s!"caxpy {TestReal.name K} differs from the formula on the parts ({firstDiff axpyRef d})"
  -- an output longer than the buffers: the loads outside give zero
  exactArr (K := K) "caxpy, 300 work items on 257 elements" caxpy (a, ()) (↑x, ↑y, ()) 300
  exactArr (K := K) "caxpy, no work item" caxpy (a, ()) (↑x, ↑y, ()) 0
  -- `z = x * conj(y[i + 1])`
  exactArr (K := K) "cmulConj" cmulConj () (↑x, ↑y, ()) n (.code .i32)
  let (_, d) ← both (K := K) cmulConj () (↑x, ↑y, ()) n
  let mulRef : Array K := Array.ofFn fun (k : Fin (n * 2)) =>
    let i := k.val / 2
    -- the conjugate of the element after the last one is `(0, -0)`
    let (br, bi) := if i + 1 < n then (re ya (i + 1), -im ya (i + 1)) else (c 0, -c 0)
    if k.val % 2 == 0 then re xa i * br - im xa i * bi else re xa i * bi + im xa i * br
  check (mism mulRef d == 0)
    s!"cmulConj {TestReal.name K} differs from the formula on the parts ({firstDiff mulRef d})"
  exactArr (K := K) "cmix (real and real[2] parameters)" cmix (c 0.375, (a, ())) (↑x, ↑y, ()) n (.code .i32)
  exact (K := K) "cnorm2 (real output from real[2])" cnorm2 () (↑x, ()) n (.code .i32)
  IO.println s!"Kernel: caxpy and cmulConj {TestReal.name K}: device = the formulas on the parts in plain Lean, bit \
    for bit"
  -- the tensor function on device tensors of `real[2]`
  let aD : SmallTensor KCL h(2) := (Env.toDevice (K := K) [.vec 2] (a, ())).1
  let c0 ← OpenCL.counters
  let zD ← inside (fun (p : Tensor (SmallTensor KCL h(2)) (Fin n) × Tensor (SmallTensor KCL h(2)) (Fin n)) =>
    caxpyT aD p.1 p.2) (Tensor.ofHost x, Tensor.ofHost y)
  let cnt := (← OpenCL.counters) - c0
  check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0)
    s!"caxpyT {TestReal.name K}: {cnt.kernelLaunches} launches and {cnt.hostSyncs} syncs, expected 1 and 0"
  let zA := (Tensor.toHost zD : Tensor (SmallTensor K h(2)) (Fin n)).data.toArray
  check (mism (caxpyT a x y).data.toArray zA == 0) s!"caxpyT {TestReal.name K}: host and device differ"
  check (mism axpyRef zA == 0) s!"caxpyT {TestReal.name K} differs from the formula on the parts"
  IO.println s!"Kernel: caxpyT on Tensor (SmallTensor (CL {TestReal.name K}) h(2)) (Fin {n}): 1 launch, 0 syncs, \
    device = host = the formula, bit for bit"
  -- a kernel with an output of `real[2]` that stores at `i + off`
  let init : Tensor K (Fin (n * 2)) := vec (n * 2) (g K 5)
  for off in [(0 : Int), 1, -3] do
    checkLaunch s!"caxpyStore off={off} (an output of real[2], Expr.cmuladd)" caxpyStore (a, (off, ()))
      (↑x, ↑y, ()) [n] init (.code .i32)
  -- the update in place through the flat storage of the parts
  let yFlat : Tensor K (Fin (n * 2)) := vec (n * 2) fun k => ya.getD k (c 0)
  checkLaunch "caxpyFlat" caxpyFlat (a, ()) (↑yFlat, ↑x, ()) [n] yFlat (.code .i32)
  checkInPlace "caxpyFlat" caxpyFlat (a, ()) (↑yFlat, ↑x, ()) [n] .here (.code .i32)
  let hFlat := (caxpyFlat.evalTensor (a, ()) (↑yFlat, ↑x, ()) [n] yFlat).data.toArray
  check (mism axpyRef hFlat == 0)
    s!"caxpyFlat {TestReal.name K} differs from caxpy ({firstDiff axpyRef hFlat})"
  IO.println s!"Kernel: caxpyFlat {TestReal.name K}: the update in place of the flat parts = caxpy, bit for bit"

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelComplex
