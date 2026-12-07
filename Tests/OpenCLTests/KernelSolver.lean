/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil

/-!
# A solver made of kernels on the device: conjugate gradients for a Poisson problem

The device half of NumLean's `Tests/Kernel/Run/Solver.lean` (the kernels `laplace` and `axpy` and the solver `cg`
are copied from NumLean's tests). `-Δu = b` on a square grid with zero boundary values, solved by conjugate
gradients in which every operation is a kernel:

* the matrix-free operator `u ↦ -Δu` is the Laplacian kernel (per-element, a stencil);
* the updates `u += α p`, `r -= α Ap`, `p = r + β p` are the `axpy` kernel;
* the inner products are the dot product of the library (`Ops.dotByLanes 1`, `Ops/Reduce.lean`: the lane dot
  products of one work-group program and its halving tree; a fixed tree). The source test used a program of group kernels
  (`Groups.dotProgram`), which NumLean did not port.

`cg` is written once for every scalar `R` with `[KernelOps R]`. On host tensors it is interpreted; on device
tensors every step is a launch, and the scalars `α`, `β` are device scalars. Since each kernel computes the same
bits on the host and on the device, **the whole solve agrees bit for bit**: compared at `Float64` on a `24 x 24`
grid, 200 iterations (the sizes of the source test), where the solve also converged (the residual computed in
plain Lean, within `1e-9` relative), and at `Float32` on a `12 x 12` grid, 30 iterations.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelSolver

/-- The 5-point Laplacian on a grid of width `w` (row-major), values outside the grid are `0`; `ih2 = 1/h²`. -/
def laplace : ElemKernel .real := kernel% (w : int) (ih2 : real) [u] =>
  let ix := gid % w
  let l := select(ix > 0, u[gid - 1], 0.0)
  let r := select(ix < w - 1, u[gid + 1], 0.0)
  -- a load above the first or below the last row is out of bounds and gives 0
  return (l + r + u[gid - w] + u[gid + w] - 4.0 * u[gid]) * ih2

/-- `out[i] = a * x[i] + y[i]`. -/
def axpy : ElemKernel .real := kernel% (a : real) [x, y] =>
  return a * x[gid] + y[gid]

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The inner product of two tensors: one launch of a work-group kernel (`Ops.dotByLanes` with one group, through
the row-major layout), as a scalar. -/
def inner' {n : Nat} (x y : R^[n]) : R :=
  (Ops.dotByLanes 1 x (Layout.rowMajor h(n)) y (Layout.rowMajor h(n)))[(0 : Fin 1)]

/-- `-Δu` on a grid of width `w` with spacing `1` and zero values outside. -/
def applyA {n : Nat} (w : Nat) (u : R^[n]) : R^[n] :=
  laplace.run ((w : Int), ((-1 : R), ())) (↑u, ()) (Fin n)

/-- `a * x + y`. -/
def axpyT' {n : Nat} (a : R) (x y : R^[n]) : R^[n] :=
  axpy.run (a, ()) (↑x, ↑y, ()) (Fin n)

/-- `iters` steps of conjugate gradients for `-Δu = b` from `u = 0`: the iterate. -/
def cg {n : Nat} (w : Nat) (b : R^[n]) (iters : Nat) : R^[n] := Id.run do
  let mut u : R^[n] := Tensor.replicate 0
  let mut r := b
  let mut p := b
  let mut rr := inner' r r
  for _ in [0:iters] do
    let ap := applyA w p
    let alpha := rr / inner' p ap
    u := axpyT' alpha p u
    r := axpyT' (-alpha) ap r
    let rr' := inner' r r
    p := axpyT' (rr' / rr) p r
    rr := rr'
  return u

end

/-- `-Δu` in plain Lean. -/
def applyRef (w : Nat) (u : Array Float64) : Array Float64 :=
  Array.ofFn fun (g : Fin u.size) =>
    let at' (i : Int) : Float64 := if 0 ≤ i ∧ i.toNat < u.size then u[i.toNat]! else 0
    let i : Int := g.val
    let ix := g.val % w
    let l := if ix > 0 then at' (i - 1) else 0
    let r := if ix + 1 < w then at' (i + 1) else 0
    4 * u[g] - l - r - at' (i - w) - at' (i + w)

/-- The solve on host tensors and on device tensors: the two iterates, with the counters of the device solve. -/
def both (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [KernelOps K] [KernelOps KCL] [TestReal K] (w iters : Nat) :
    IO (Array K × Array K × Array K × OpenCL.Counters) := do
  let n := w * w
  -- a right-hand side in `[0, 2]`
  let b : Tensor K (Fin n) := vec n fun i =>
    TestReal.ofFloat (1.0 + (Float.ofNat (((i + 3) * 7919 + 13) % 4001) - 2000.0) * 0.0005)
  let uh := cg w b iters
  let bD : Tensor KCL (Fin n) := Tensor.ofHost b
  let c0 ← OpenCL.counters
  let ud ← inside (fun (t : Tensor KCL (Fin n)) => cg w t iters) bD
  let dA := (Tensor.toHost ud : Tensor K (Fin n)).data.toArray
  let cnt := (← OpenCL.counters) - c0
  return (b.data.toArray, uh.data.toArray, dA, cnt)

def run : IO Unit := do
  -- Float32: the solve on the device against the solve on the host
  let (w, iters) := (12, 30)
  let (_, hA, dA, cnt) ← both Float32 w iters
  check (mism hA dA == 0) s!"cg Float32: host and device differ in {mism hA dA} entries ({firstDiff hA dA})"
  IO.println s!"Kernel: conjugate gradients for -Δu = b on a {w}x{w} grid, Float32, {iters} iterations, every \
    operation a kernel: device tensors = host tensors, bit for bit ({cnt.kernelLaunches} launches, \
    {cnt.hostSyncs} syncs)"
  if !(← hasFp64) then
    IO.println "Kernel: Solver at Float64 skipped (the device has no double precision)"
    return
  let (w, iters) := (24, 200)
  let (bA, hA, dA, cnt) ← both Float64 w iters
  check (mism hA dA == 0) s!"cg Float64: host and device differ in {mism hA dA} entries ({firstDiff hA dA})"
  -- the solve converged: the residual in plain Lean, of the device iterate
  let au := applyRef w dA
  let res := (Array.zipWith (fun x y => (x - y) * (x - y)) au bA).foldl (· + ·) 0 |>.sqrt
  let nb := (bA.map fun x => x * x).foldl (· + ·) 0 |>.sqrt
  check (res ≤ 1e-9 * nb) s!"cg: relative residual {res / nb} after {iters} iterations"
  IO.println s!"Kernel: conjugate gradients for -Δu = b on a {w}x{w} grid, Float64, {iters} iterations, every \
    operation a kernel: device tensors = host tensors, bit for bit, relative residual {res / nb} \
    ({cnt.kernelLaunches} launches, {cnt.hostSyncs} syncs)"

end OpenCLTests.KernelSolver
