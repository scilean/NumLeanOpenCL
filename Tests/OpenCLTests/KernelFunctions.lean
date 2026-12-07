/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelExamples

/-!
# Kernel functions defined outside the library, on the device

The device half of NumLean's `Tests/Kernel/Lib/Functions.lean` (the primitives, the kernel functions, the kernels
and the theorem are copied from there): functions that the kernel language does not have, defined in user code and
called from a kernel.

* `floorP`, a primitive made by a user (its meaning is `ROps.floor`; it is not one of NumLean's library, `LibOp`,
  so no code is generated for it and a launch that calls it runs the semantics), and `traceF`, a library
  function with a static parameter: `traceFloorT` on device tensors = on host tensors = `SmallTensor.trace` +
  `floor` computed by NumLean on the host;
* `rayleigh` (a `kernel_fn` with a `let`, calling `matvec` and `dot`): device = its specification computed by
  NumLean on the host;
* `traceRayleigh` (a kernel function that calls kernel functions): the device result is exactly zero;
* `horner` (a `kernel_fn` with a mutable local and a loop): device = its specification;
* `imaxP` (an integer primitive with a range rule): device = host = `x[max(i - 5, 3)]`. The old test also
  states that the launch has 32-bit integers; `imaxP` is a user primitive, no code is generated for it, and the
  semantics runs (`runKnownFailures`).

Everything is **bit for bit**, through `checkLaunch` and through the instance (`ElemKernel.run`). The old test
runs at `Float64` only; here `Float32` runs too.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil
open OpenCLTests.KernelExamples (exact exactArr both TestFloat)

namespace OpenCLTests.KernelFunctions

/-- `floor`, as a primitive made by a user (no backend prints it). -/
def floorP : Prim [.real] .real where
  name := "floor"
  spec xs := ROps.floor xs.1

/-- The trace of an `n x n` matrix, for every `n`: the specification is NumLean's, the implementation is written
in the kernel notation (a sum that is unrolled for the `n` of the call). -/
kernel_fn traceF {n : Nat} (A : real[n, n]) : real where
  spec := SmallTensor.trace A
  impl := return sum% i in [0:n], A[i, i]
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    refine Stmt.Lemmas.eval_assign_eq ?_
    rw [Expr.Lemmas.eval_sumFin]
    unfold SmallTensor.trace
    congr 1
    funext i
    exact Expr.Lemmas.eval_matGet c ρ _ i i

/-- The Rayleigh quotient `vᵀ A v / vᵀ v`: two arguments and a local that is used once but named. -/
kernel_fn rayleigh {n : Nat} (A : real[n, n]) (v : real[n]) : real where
  spec := SmallTensor.dot v (SmallTensor.matVecMul A v) / SmallTensor.dot v v
  impl :=
    let w := matvec(A, v)
    return dot(v, w) / dot(v, v)
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    -- `matvec` is a call: its correctness theorem gives `SmallTensor.matVecMul`; `dot` is NumLean's by `vdot_eq_dot`
    simp only [Stmt.eval, KFun.correct, Expr.eval, Env.set, Env.get, Vars.vals, RBin.eval, Expr.Lemmas.vdot_eq_dot]
    rfl

/-- Horner evaluation of the polynomial with coefficients `c` (highest first) at `x`: a mutable local and a
loop over the coefficients (unrolled for the `n` of the call). -/
kernel_fn horner {n : Nat} (c : real[n]) (x : real) : real where
  spec := Fin.foldl n (fun acc i => acc * x + c[i]) 0
  impl :=
    let mut acc : real := 0
    for% i in [0:n] do
      acc := acc * x + c[i]
    return acc
  correct := by
    intro R _ Rt _ S Γ cx ρ xs d
    show ((Stmt.assign (.there d) (.var .here)).eval cx
      ((Stmt.seqOf (List.ofFn fun (i : Fin n) =>
        (Stmt.assign .here (.rbin .add (.rbin .mul (.var .here) (.var (.there xs.2.1)))
          (Expr.vecGet (.var (.there xs.1)) i.val)) : Stmt S (.real :: Γ)))).eval cx (litNatVal 0, ρ))).2 = _
    rw [Stmt.Lemmas.eval_seqOf_ofFn,
      Lemmas.Fin.foldl_fst_fixed (fun acc i => acc * ρ.get xs.2.1 + (ρ.get xs.1)[i]) _ ρ (fun a i => by
        show (a * ρ.get xs.2.1 + vcomp (ρ.get xs.1) ((i.val : Nat) : Int), ρ) = _
        rw [Expr.Lemmas.vcomp_vec])]
    rfl

/-- A function that calls other kernel functions: `trace(A) * rayleigh(A, v)`. Its proof uses their
specifications (`KFun.correct`), not their implementations. -/
kernel_fn traceRayleigh {n : Nat} (A : real[n, n]) (v : real[n]) : real where
  spec := SmallTensor.trace A * (SmallTensor.dot v (SmallTensor.matVecMul A v) / SmallTensor.dot v v)
  impl := return traceF(A) * rayleigh(A, v)
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, KFun.correct, Expr.eval, Env.set, Env.get, Vars.vals, RBin.eval]
    rfl

/-- The maximum of two integers, as a primitive of the backend (`max`), **with its range rule**: the result lies
between the maxima of the lower and of the upper bounds. The rule is what lets the integer analysis keep a launch
that uses the result on machine integers; `range_sound` is its proof. -/
def imaxP : Prim [.int, .int] .int where
  name := "imax"
  spec xs := if xs.1 < xs.2.1 then xs.2.1 else xs.1
  range rs :=
    match rs ⟨0, by decide⟩, rs ⟨1, by decide⟩ with
    | some a, some b => some ⟨max a.lo b.lo, max a.hi b.hi⟩
    | _, _ => none
  range_sound := by
    intro R _ Rt _ v rs h _
    have h0 := h ⟨0, by decide⟩
    have h1 := h ⟨1, by decide⟩
    rcases ha : rs ⟨0, by decide⟩ with _ | a <;> rcases hb : rs ⟨1, by decide⟩ with _ | b <;>
      simp only [ha, hb] at h0 h1 ⊢ <;> try exact Range.Lemmas.InR.none _ _
    have key : ∀ p q : Int, a.lo ≤ p ∧ p ≤ a.hi → b.lo ≤ q ∧ q ≤ b.hi →
        max a.lo b.lo ≤ (if p < q then q else p) ∧ (if p < q then q else p) ≤ max a.hi b.hi := by
      intro p q hp hq
      split <;> omega
    exact key _ _ h0 h1

/-- A clamped shift: `x[max(gid - 5, 3)]`. The index comes from the primitive. -/
def shiftMax : ElemKernel .real := kernel% [x] =>
  return x[imaxP(gid - 5, 3)]

/-- The trace of every matrix plus `floor(2.5 x)`. -/
def traceFloor (n : Nat) : ElemKernel .real := kernel% [A : real[n, n], x] =>
  return traceF(A[gid]) + floorP(x[gid] * 2.5)

/-- The Rayleigh quotient of every matrix with every vector. -/
def rayleighK (n : Nat) : ElemKernel .real := kernel% [A : real[n, n], v : real[n]] =>
  return rayleigh(A[gid], v[gid])

/-- A polynomial per work item, evaluated at a point per work item. -/
def hornerK (n : Nat) : ElemKernel .real := kernel% [c : real[n], x] =>
  return horner(c[gid], x[gid])

/-- A function that calls functions, called twice with the same arguments. -/
def traceRayleighK (n : Nat) : ElemKernel .real := kernel% [A : real[n, n], v : real[n]] =>
  let a := A[gid]
  return traceRayleigh(a, v[gid]) - traceF(a) * rayleigh(a, v[gid])

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R]

def traceFloorT {N n : Nat} (A : Tensor (SmallTensor R h(n, n)) (Fin N)) (x : R^[N]) : R^[N] :=
  (traceFloor n).run () (↑A, ↑x, ()) (Fin N)

/-- In every model: the kernel computes NumLean's trace and the model's `floor`. -/
theorem traceFloor_getElem {N n : Nat} (A : Tensor (SmallTensor R h(n, n)) (Fin N)) (x : R^[N]) (i : Fin N) :
    (traceFloorT A x)[i] = SmallTensor.trace A[i] + ROps.floor (x[i] * litSciVal 25 true 1) := by
  refine (ElemKernel.Lemmas.getElem_run (traceFloor n) _ _ (Fin N) i).trans ?_
  simp only [traceFloor, ElemKernel.evalAt, Body.eval, Expr.eval, Env.get, Env.set, RBin.eval, KFun.correct,
    Prim.Lemmas.eval_call, EArgs.eval, Vars.vals, Expr.loadN, Bufs.get, Ins.views]
  rw [BufView.Lemmas.read_natCast _ _ i.isLt, BufView.Lemmas.read_natCast _ _ i.isLt, AnyBuf.Lemmas.view_ofTensorArr_get,
    AnyBuf.Lemmas.view_ofTensor_get]
  rfl

end

/--
info: 'OpenCLTests.KernelFunctions.traceFloor_getElem' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms traceFloor_getElem

/-- A deterministic value in `[-1, 1]`. -/
def g1 (seed i : Nat) : Float := (Float.ofNat (((i + seed) * 7919 + 13) % 4001) - 2000.0) * 0.0005

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps KCL] : IO Unit := do
  let N := 300
  let c (x : Float) : K := TestReal.ofFloat x
  let A : Tensor (SmallTensor K h(4, 4)) (Fin N) := vecs N h(4, 4) fun i j => c (g1 3 (i * 16 + j))
  let x : Tensor K (Fin N) := vec N fun i => c (40.0 * g1 77 i)
  let V : Tensor (SmallTensor K h(4)) (Fin N) := vecs N h(4) fun i j => c (0.5 + g1 9 (i * 4 + j))
  -- a user-defined primitive (floor) and a user-defined library function (trace, for every size)
  exact (K := K) "traceFloor 4" (traceFloor 4) () (↑A, ↑x, ()) N
  let c0 ← OpenCL.counters
  let dT ← inside (fun (p : Tensor (SmallTensor KCL h(4, 4)) (Fin N) × Tensor KCL (Fin N)) => traceFloorT p.1 p.2)
    (Tensor.ofHost A, Tensor.ofHost x)
  let cnt := (← OpenCL.counters) - c0
  -- `floorP` is a primitive made by a user: no code is generated for it, and the launch runs the semantics on the
  -- device tensors (one device operation per scalar operation)
  check (!(traceFloor 4).toKernel.devPlan.issues.isEmpty && cnt.kernelLaunches > 1)
    s!"traceFloorT {TestReal.name K}: {cnt.kernelLaunches} launches: the generated code ran a user primitive"
  let d := (Tensor.toHost dT : Tensor K (Fin N)).data.toArray
  let h := (traceFloorT A x).data.toArray
  check (mism h d == 0) s!"traceFloorT {TestReal.name K}: host and device differ ({firstDiff h d})"
  -- against NumLean's own functions, computed on the host
  let r : Array K := Array.ofFn fun (i : Fin N) => SmallTensor.trace A[i] + ROps.floor (x[i] * c 2.5)
  check (mism r d == 0) s!"traceFloorT {TestReal.name K} on the device differs from trace + floor ({firstDiff r d})"
  IO.println s!"Kernel: a kernel calling a user-defined primitive (floor) and a user-defined library function \
    (trace, for every size), {TestReal.name K}: device = host = SmallTensor.trace + floor, bit for bit (the \
    semantics: a user primitive is not printed)"
  -- a function with two arguments and a `let`, against NumLean on the host
  exact (K := K) "rayleighK 4" (rayleighK 4) () (↑A, ↑V, ()) N
  let (_, dq) ← both (K := K) (rayleighK 4) () (↑A, ↑V, ()) N
  let rq : Array K := Array.ofFn fun (i : Fin N) =>
    SmallTensor.dot V[i] (SmallTensor.matVecMul A[i] V[i]) / SmallTensor.dot V[i] V[i]
  check (mism rq dq == 0)
    s!"rayleigh {TestReal.name K} on the device differs from its specification ({firstDiff rq dq})"
  IO.println s!"Kernel: rayleigh (a kernel_fn with a let, calling matvec and dot), {TestReal.name K}: device = its \
    specification computed by NumLean on the host, bit for bit"
  -- a function that calls functions: the same value computed two ways, so the difference is exactly zero
  exact (K := K) "traceRayleighK 4" (traceRayleighK 4) () (↑A, ↑V, ()) N
  let (_, dz) ← both (K := K) (traceRayleighK 4) () (↑A, ↑V, ()) N
  check (dz.size == N && dz.all fun z => TestReal.bits z == TestReal.bits (c 0))
    s!"traceRayleigh {TestReal.name K} differs from trace * rayleigh"
  IO.println s!"Kernel: a kernel function that calls kernel functions, {TestReal.name K}: device = trace * rayleigh \
    exactly"
  -- a function with a mutable local and a loop, against its specification on the host
  exact (K := K) "hornerK 4" (hornerK 4) () (↑V, ↑x, ()) N
  let (_, dh) ← both (K := K) (hornerK 4) () (↑V, ↑x, ()) N
  let rh : Array K := Array.ofFn fun (i : Fin N) => Fin.foldl 4 (fun acc k => acc * x[i] + V[i][k]) 0
  check (mism rh dh == 0) s!"horner {TestReal.name K} on the device differs from its specification ({firstDiff rh dh})"
  IO.println s!"Kernel: horner (a kernel_fn with a mutable local and a loop), {TestReal.name K}: device = its \
    specification, bit for bit"
  -- an integer primitive with a range rule. The old driver kept this launch on 32-bit machine integers;
  -- `Kernel.deviceWidth` gives no width (see `knownFailures`), so the semantics runs
  exact (K := K) "shiftMax" shiftMax () (↑x, ()) N
  let (_, ds) ← both (K := K) shiftMax () (↑x, ()) N
  let xa := x.data.toArray
  let rs : Array K := Array.ofFn fun (i : Fin N) => xa.getD (max (i.val - 5) 3) (c 0)
  check (mism rs ds == 0) s!"shiftMax {TestReal.name K} differs from x[max(i - 5, 3)] ({firstDiff rs ds})"
  IO.println s!"Kernel: an integer primitive (max) with a proved range rule, {TestReal.name K}: device = host = \
    x[max(i - 5, 3)]"

/-- `shiftMax` reads at `imaxP(gid - 5, 3)`, the result of an integer primitive with a proved range rule, and the
old driver launched it with 32-bit integers. `imaxP` is a primitive made by a user, which no backend prints
(NumLean's `LibOp` is closed): the launch runs the semantics. -/
def knownFailures (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps KCL] : IO Unit := do
  let x : Tensor K (Fin 30) := vec 30 fun i => TestReal.ofFloat (40.0 * g1 77 i)
  exact (K := K) "shiftMax (the semantics: a user primitive)" shiftMax () (↑x, ()) 30 .semantics

/-- The launch of `shiftMax` runs the semantics (see `knownFailures`). -/
def runKnownFailures : IO Unit := do
  knownFailures Float32
  if ← hasFp64 then knownFailures Float64

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelFunctions
