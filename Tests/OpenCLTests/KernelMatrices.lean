/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelExamples

/-!
# Small matrices, and finite elements with geometry, on the device

The device half of NumLean's `Tests/Kernel/IR/Matrices.lean` (the kernels and the theorems are copied from there).
Every kernel runs on device tensors (the generated OpenCL) and on host tensors (the interpreter), **bit for bit**,
through `checkLaunch` and through the instance (`ElemKernel.runArr` on tensors of `SmallTensor (CL K) h(m, n)`).
The old test runs at `Float64` only; here `Float32` runs too (with the tolerances of the value checks scaled).

* `matOps`: a tour of the matrix operations on `real[3, 3]` (product, transpose, determinant, inverse, product
  with a vector, outer product, identity, entries, rows).
* `invCheck3`, `invCheck2`: `A * inv(A) - I` is zero within rounding.
* `p1Stiffness`: the element stiffness matrices of linear triangles on a deformed mesh, against the textbook
  formula `(bᵢ bⱼ + cᵢ cⱼ) / 4A` in plain Lean, and for symmetry and zero row sums.
* `invT`, `matmulT`: the kernels `inv(A[gid])` and `matmul(A[gid], B[gid])` as functions on tensors of matrices,
  on the device against NumLean's own `SmallTensor.inv` and `SmallTensor.matMul` on the host, bit for bit (the
  statements of `invT_getElem` and `matmulT_getElem`).
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil
open OpenCLTests.KernelExamples (exact exactArr both TestFloat maxAbs)

namespace OpenCLTests.KernelMatrices

/-- A tour of the matrix operations. -/
def matOps : ElemKernel (.mat 3 3) := kernel% [A : real[3, 3], B : real[3, 3], v : real[3]] : real[3, 3] =>
  let a := A[gid]
  let b := B[gid]
  let bt := transpose(b)
  let c := matmul(a, bt)
  let ai := inv(a)
  let x := v[gid]
  let w := matvec(ai, x)
  let mut r : real[3, 3] := c * 0.5 + outer(w, x) + eye() * det(a)
  r[1, 2] := a[2, 0] + ai[0, gid % 4] + dot(a[1], b[gid % 3])
  return r

/-- `A * inv(A) - I` for 3x3 matrices. -/
def invCheck3 : ElemKernel (.mat 3 3) := kernel% [A : real[3, 3]] : real[3, 3] =>
  let a := A[gid]
  let ai := inv(a)
  let one : real[3, 3] := eye()
  return matmul(a, ai) - one

/-- `A * inv(A) - I` for 2x2 matrices. -/
def invCheck2 : ElemKernel (.mat 2 2) := kernel% [A : real[2, 2]] : real[2, 2] =>
  let a := A[gid]
  let ai := inv(a)
  let one : real[2, 2] := eye()
  return matmul(a, ai) - one

/-- The element stiffness matrices of linear triangles on a grid of `nx` nodes per row whose node coordinates are
the buffer `X`. Two triangles per cell: work item `2 * cell` is `(n00, n10, n11)`, `2 * cell + 1` is
`(n00, n11, n01)`. -/
def p1Stiffness : ElemKernel (.mat 3 3) := kernel% (nx : int) [X : real[2]] : real[3, 3] =>
  let cell := gid / 2
  let cx := cell % (nx - 1)
  let cy := cell / (nx - 1)
  let n0 := cy * nx + cx
  let n1 := select(gid % 2 == 0, n0 + 1, n0 + nx + 1)
  let n2 := select(gid % 2 == 0, n0 + nx + 1, n0 + nx)
  let p0 := X[n0]
  let e1 := X[n1] - p0
  let e2 := X[n2] - p0
  -- the Jacobian of the map from the reference triangle, and the gradients of the three shape functions
  let J : real[2, 2] := [[e1[0], e2[0]], [e1[1], e2[1]]]
  let Ji := inv(J)
  let G0 : real[3, 2] := [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]
  let G := matmul(G0, Ji)
  let Gt := transpose(G)
  let K := matmul(G, Gt)
  return K * (abs(det(J)) * 0.5)

/-- `inv(A[gid])` for matrices of any size. -/
def invK (d : Nat) : ElemKernel (.mat d d) := kernel% [A : real[d, d]] : real[d, d] =>
  return inv(A[gid])

/-- `matmul(A[gid], B[gid])`. -/
def matmulK (m k n : Nat) : ElemKernel (.mat m n) := kernel% [A : real[m, k], B : real[k, n]] : real[m, n] =>
  return matmul(A[gid], B[gid])

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R]

/-- The inverses of the matrices of `A`, one kernel. -/
def invT {n d : Nat} (A : Tensor (SmallTensor R h(d, d)) (Fin n)) : Tensor (SmallTensor R h(d, d)) (Fin n) :=
  (invK d).runArr () (↑A, ()) (Fin n)

/-- The products of the matrices of `A` and `B`, one kernel. -/
def matmulT {N m k n : Nat} (A : Tensor (SmallTensor R h(m, k)) (Fin N)) (B : Tensor (SmallTensor R h(k, n)) (Fin N)) :
    Tensor (SmallTensor R h(m, n)) (Fin N) :=
  (matmulK m k n).runArr () (↑A, ↑B, ()) (Fin N)

/-- In every model, for every size: the kernel computes NumLean's inverse of every element. -/
theorem invT_getElem {n d : Nat} (A : Tensor (SmallTensor R h(d, d)) (Fin n)) (i : Fin n) :
    (invT A)[i] = SmallTensor.inv A[i] := by
  refine (ElemKernel.Lemmas.getElem_runArr (invK d) _ _ (Fin n) i).trans ?_
  -- the call is `KFun.inv`: its correctness theorem gives the specification
  simp only [invK, ElemKernel.evalAt, Body.eval, Expr.eval, Env.get, Env.set, KFun.correct, Vars.vals,
    Expr.loadN, Bufs.get, Ins.views]
  rw [BufView.Lemmas.read_natCast _ _ i.isLt, AnyBuf.Lemmas.view_ofTensorArr_get]
  rfl

/-- In every model, for every shape: the kernel computes NumLean's matrix product of the elements. -/
theorem matmulT_getElem {N m k n : Nat} (A : Tensor (SmallTensor R h(m, k)) (Fin N))
    (B : Tensor (SmallTensor R h(k, n)) (Fin N)) (i : Fin N) :
    (matmulT A B)[i] = SmallTensor.matMul A[i] B[i] := by
  refine (ElemKernel.Lemmas.getElem_runArr (matmulK m k n) _ _ (Fin N) i).trans ?_
  simp only [matmulK, ElemKernel.evalAt, Body.eval, Expr.eval, Env.get, Env.set, KFun.correct, Vars.vals,
    Expr.loadN, Bufs.get, Ins.views]
  rw [BufView.Lemmas.read_natCast _ _ i.isLt, BufView.Lemmas.read_natCast _ _ i.isLt, AnyBuf.Lemmas.view_ofTensorArr_get,
    AnyBuf.Lemmas.view_ofTensorArr_get]
  rfl

end

/--
info: 'OpenCLTests.KernelMatrices.invT_getElem' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms invT_getElem

/-- The textbook element matrix of the triangle `p0 p1 p2`: `(bᵢ bⱼ + cᵢ cⱼ) / 4A`. -/
def p1Ref (p0 p1 p2 : Float × Float) : Array Float :=
  let b : Array Float := #[p1.2 - p2.2, p2.2 - p0.2, p0.2 - p1.2]
  let c : Array Float := #[p2.1 - p1.1, p0.1 - p2.1, p1.1 - p0.1]
  let area := ((p1.1 - p0.1) * (p2.2 - p0.2) - (p2.1 - p0.1) * (p1.2 - p0.2)).abs * 0.5
  Array.ofFn fun (ij : Fin 9) => (b[ij.val / 3]! * b[ij.val % 3]! + c[ij.val / 3]! * c[ij.val % 3]!) / (4 * area)

/-- A deterministic value in `[-1, 1]`. -/
def g1 (seed i : Nat) : Float := (Float.ofNat (((i + seed) * 7919 + 13) % 4001) - 2000.0) * 0.0005

/-- **The checks**, at one precision. `tol` is the tolerance of the value checks (`1e-12` at `Float64`, as in the
old test). -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [TestFloat K] [KernelOps KCL] (tol : Float) : IO Unit := do
  let n := 200
  let c (x : Float) : K := TestReal.ofFloat x
  let toF : K → Float := TestFloat.toFloat
  -- `m` matrices `r x cc` with deterministic entries and `diag` added on the diagonal
  let mats (m r cc seed : Nat) (diag : Float) : Tensor (SmallTensor K h(r, cc)) (Fin m) :=
    vecs m h(r, cc) fun i j => c (g1 seed (i * r * cc + j) + (if j / cc == j % cc then diag else 0))
  let A := mats n 3 3 1 3.0
  let B := mats n 3 3 50 0.0
  let v : Tensor (SmallTensor K h(3)) (Fin n) := vecs n h(3) fun i j => c (g1 9 (i * 3 + j))
  exactArr (K := K) "matOps (real[3, 3])" matOps () (↑A, ↑B, ↑v, ()) n
  exactArr (K := K) "invCheck3" invCheck3 () (↑A, ()) n
  let (h, _) ← both (K := K) invCheck3 () (↑A, ()) n
  let worst := maxAbs h
  check (worst ≤ tol) s!"{TestReal.name K}: A * inv(A) - I is {worst} for 3x3"
  let A2 := mats n 2 2 5 2.0
  exactArr (K := K) "invCheck2" invCheck2 () (↑A2, ()) n
  let (h, _) ← both (K := K) invCheck2 () (↑A2, ()) n
  let worst2 := maxAbs h
  check (worst2 ≤ tol) s!"{TestReal.name K}: A * inv(A) - I is {worst2} for 2x2"
  IO.println s!"Kernel: A * inv(A) - I {TestReal.name K}: within {worst / tol} tol (3x3) and {worst2 / tol} tol \
    (2x2), device = host bit for bit"
  -- linear triangles on a deformed mesh
  let nx := 17
  let ny := 13
  let nn := nx * ny
  let coord (i j : Nat) : K := c (Float.ofNat (if j == 0 then i % nx else i / nx) + 0.2 * g1 (j * 777) i)
  let X : Tensor (SmallTensor K h(2)) (Fin nn) := vecs nn h(2) coord
  let ntri := 2 * (nx - 1) * (ny - 1)
  let params : Env K p1Stiffness.sig.params := ((nx : Int), ())
  exactArr (K := K) "p1Stiffness" p1Stiffness params (↑X, ()) ntri
  let (hK, _) ← both (K := K) p1Stiffness params (↑X, ()) ntri
  let h := hK.map toF
  let mut worstRef : Float := 0
  let mut worstRow : Float := 0
  let mut worstSym : Float := 0
  for t in [0:ntri] do
    let cell := t / 2
    let n0 := (cell / (nx - 1)) * nx + cell % (nx - 1)
    let n1 := if t % 2 == 0 then n0 + 1 else n0 + nx + 1
    let n2 := if t % 2 == 0 then n0 + nx + 1 else n0 + nx
    let pt (i : Nat) : Float × Float := (toF (coord i 0), toF (coord i 1))
    let ref := p1Ref (pt n0) (pt n1) (pt n2)
    for e in [0:9] do
      worstRef := max worstRef (h[9 * t + e]! - ref[e]!).abs
      worstSym := max worstSym (h[9 * t + e]! - h[9 * t + (e % 3) * 3 + e / 3]!).abs
    for r in [0:3] do
      worstRow := max worstRow (h[9 * t + 3 * r]! + h[9 * t + 3 * r + 1]! + h[9 * t + 3 * r + 2]!).abs
  check (worstRef ≤ tol) s!"{TestReal.name K}: p1Stiffness differs from the textbook formula by {worstRef}"
  check (worstRow ≤ tol) s!"{TestReal.name K}: p1Stiffness: row sum {worstRow}"
  check (worstSym ≤ tol) s!"{TestReal.name K}: p1Stiffness: asymmetry {worstSym}"
  IO.println s!"Kernel: P1 stiffness of {ntri} triangles on a deformed {nx}x{ny} mesh, {TestReal.name K}: device = \
    host bit for bit, textbook formula within {worstRef / tol} tol, row sums within {worstRow / tol} tol, \
    symmetric within {worstSym / tol} tol"
  -- the kernels against NumLean's own small-tensor code, on the device: bit for bit
  let c0 ← OpenCL.counters
  let invDT ← inside (fun (a : Tensor (SmallTensor KCL h(3, 3)) (Fin n)) => invT a) (Tensor.ofHost A)
  let mulDT ← inside (fun (p : Tensor (SmallTensor KCL h(3, 3)) (Fin n) × Tensor (SmallTensor KCL h(3, 3)) (Fin n)) =>
    matmulT p.1 p.2) (Tensor.ofHost A, Tensor.ofHost B)
  let cnt := (← OpenCL.counters) - c0
  check (cnt.kernelLaunches == 2 && cnt.hostSyncs == 0)
    s!"invT, matmulT {TestReal.name K}: {cnt.kernelLaunches} launches and {cnt.hostSyncs} syncs, expected 2 and 0"
  let invD : Tensor (SmallTensor K h(3, 3)) (Fin n) := Tensor.toHost invDT
  let invN : Tensor (SmallTensor K h(3, 3)) (Fin n) := Tensor.ofFn fun i => SmallTensor.inv A[i]
  check (mism invN.data.toArray invD.data.toArray == 0)
    s!"{TestReal.name K}: inv on the device differs from SmallTensor.inv ({firstDiff invN.data.toArray invD.data.toArray})"
  let mulD : Tensor (SmallTensor K h(3, 3)) (Fin n) := Tensor.toHost mulDT
  let mulN : Tensor (SmallTensor K h(3, 3)) (Fin n) := Tensor.ofFn fun i => SmallTensor.matMul A[i] B[i]
  check (mism mulN.data.toArray mulD.data.toArray == 0)
    s!"{TestReal.name K}: matmul on the device differs from SmallTensor.matMul ({firstDiff mulN.data.toArray mulD.data.toArray})"
  let A4 := mats n 4 4 77 4.0
  let inv4D : Tensor (SmallTensor K h(4, 4)) (Fin n) :=
    Tensor.toHost (invT (Tensor.ofHost A4 : Tensor (SmallTensor KCL h(4, 4)) (Fin n)))
  let inv4N : Tensor (SmallTensor K h(4, 4)) (Fin n) := Tensor.ofFn fun i => SmallTensor.inv A4[i]
  check (mism inv4N.data.toArray inv4D.data.toArray == 0)
    s!"{TestReal.name K}: inv 4x4 on the device differs from SmallTensor.inv ({firstDiff inv4N.data.toArray inv4D.data.toArray})"
  IO.println s!"Kernel: inv (3x3, 4x4) and matmul on the device = NumLean's SmallTensor.inv and matMul on the host, \
    {TestReal.name K}, bit for bit (2 launches, 0 syncs for inv 3x3 and matmul)"

def run : IO Unit := do
  launches Float32 5e-4
  if ← hasFp64 then launches Float64 1e-12
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelMatrices
