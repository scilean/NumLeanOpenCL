/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelExamples

/-!
# Small vectors, and kernels written once for every dimension, on the device

The device half of NumLean's `Tests/Kernel/IR/Vectors.lean` (the kernels are copied from there). Every kernel runs
on device tensors (the generated OpenCL) and on host tensors (the interpreter), **bit for bit**, at `Float32` and
`Float64`, through `checkLaunch` and through the instance (`ElemKernel.run`, `ElemKernel.runArr` on tensors of
`CL K` and of `SmallTensor (CL K) h(d)`):

* `vmix`: buffers of `real[3]`, a vector parameter, vector literals, broadcast, componentwise arithmetic and
  functions, `dot`, component reads and writes (also out of bounds), `select` on vectors, a vector output.
* `dotK d`, `normalizeK d`, `centroidK d`: one definition for every dimension `d`, at `d = 1, 2, 3, 4, 7` (and
  `dotK 0`); `rowDots` (the tensor function of `dotK`) on device tensors against `SmallTensor.dot` of the rows on
  the host, the statement of `rowDots_getElem`.
* `laplaceND d`: a grid kernel for every dimension, at `d = 0 … 4`: a launch with 32-bit integers, device = host
  = a plain Lean reference.
* `assembleQ1v`: the Q1 stiffness assembly with one `real[9]` row per node: device = host, and the row sums are
  zero within `1e-5`.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil
open OpenCLTests.KernelExamples (exact exactArr both f TestFloat)

namespace OpenCLTests.KernelVectors

/-- A tour of the vector operations on `real[3]`. -/
def vmix : ElemKernel (.vec 3) := kernel% (s : real) (w : real[3]) [p : real[3], q : real[3], t] : real[3] =>
  let a := p[gid]
  let b := q[gid + 1]
  let mut v := a * s + b / 2.0 - w
  -- componentwise functions and a broadcast
  v := abs(v) + 1
  let c := dot(a, b) + a[0] * b[2] - a[5]
  let mut u : real[3] := 0
  for k in [0:4] do
    u[k] := v[2 - k] * t[gid] + real(k)
  u[gid % 3] := c
  return select(c > 0.0, u + vec(1.0, 2.0, c), min(u, v) * 0.5)

/-- The dot product of the rows of two buffers of vectors, for every dimension. -/
def dotK (d : Nat) : ElemKernel .real := kernel% [x : real[d], y : real[d]] =>
  return dot(x[gid], y[gid])

/-- Rows scaled to unit length, for every dimension. -/
def normalizeK (d : Nat) : ElemKernel (.vec d) := kernel% [x : real[d]] : real[d] =>
  let v := x[gid]
  return v / sqrt(dot(v, v))

/-- The centroid of `m` consecutive points, for every dimension: a vector accumulator in a loop. -/
def centroidK (d : Nat) : ElemKernel (.vec d) := kernel% (m : int) [x : real[d]] : real[d] =>
  let mut c : real[d] := 0
  for k in [0:m] do
    c := c + x[gid + k]
  return c / real(m)

/-- The Q1 stiffness matrix as one row of 9 stencil entries per node. -/
def assembleQ1v : ElemKernel (.vec 9) := kernel% (nx ny : int) [kappa] : real[9] =>
  let ix := gid % nx
  let iy := gid / nx
  let mut row : real[9] := 0
  for s in [0:9] do
    let dx := s % 3 - 1
    let dy := s / 3 - 1
    let dist := dx * dx + dy * dy
    let entry := select(dist == 0, 4.0, select(dist == 1, -1.0, -2.0)) / 6.0
    let mut acc : real := 0
    for a in [0:2] do
      for b in [0:2] do
        let ex := ix - 1 + a
        let ey := iy - 1 + b
        let lx := 1 - a + dx
        let ly := 1 - b + dy
        if ex >= 0 && ex < nx - 1 && ey >= 0 && ey < ny - 1 && lx >= 0 && lx <= 1 && ly >= 0 && ly <= 1 then
          acc := acc + kappa[ey * (nx - 1) + ex] * entry
    row[s] := acc
  return row

/-- The Laplacian on a grid of `w` points in each of `d` dimensions (row-major), with zero values outside: **one
definition for every dimension of the grid**. The loop over the axes is staged: it is unrolled when the kernel
is built, so `stride` is updated by `d` assignments in sequence and the kernel has no loop. -/
def laplaceND (d : Nat) : ElemKernel .real := kernel% (w : int) (ih2 : real) [u] =>
  let mut acc : real := 0
  let mut stride := 1
  for% _a in [0:d] do
    let ia := (gid / stride) % w
    let lo := select(ia > 0, u[gid - stride], 0.0)
    let hi := select(ia < w - 1, u[gid + stride], 0.0)
    acc := acc + (lo + hi - 2.0 * u[gid])
    stride := stride * w
  return acc * ih2

/-! ### Theorems for every dimension -/

/-- `dotK d` in every model and every dimension: the dot product of the two elements. -/
theorem dotK_evalAt {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type}
    [SmallTensorOps R Rt] (d : Nat) (x y : BufView R (.vec d)) (i : Nat) :
    (dotK d).evalAt () (x, y, ()) i = vdot (x.read (i : Int)) (y.read (i : Int)) :=
  rfl

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The dot products of the elements of `x` and `y` (tensors of vectors), one kernel, for every dimension. -/
def rowDots {n d : Nat} (x y : Tensor (SmallTensor R h(d)) (Fin n)) : R^[n] :=
  (dotK d).run () (↑x, ↑y, ()) (Fin n)

/-- In **every** model and every dimension, entry `i` is NumLean's dot product of the two elements: also bit for
bit on the floats and on the device. -/
theorem rowDots_getElem {n d : Nat} (x y : Tensor (SmallTensor R h(d)) (Fin n)) (i : Fin n) :
    (rowDots x y)[i] = SmallTensor.dot x[i] y[i] := by
  refine (ElemKernel.Lemmas.getElem_run (dotK d) _ _ (Fin n) i).trans ?_
  refine (dotK_evalAt d (AnyBuf.ofTensorArr x).view (AnyBuf.ofTensorArr y).view i.val).trans ?_
  rw [BufView.Lemmas.read_natCast _ _ i.isLt, BufView.Lemmas.read_natCast _ _ i.isLt, AnyBuf.Lemmas.view_ofTensorArr_get,
    AnyBuf.Lemmas.view_ofTensorArr_get]
  exact Expr.Lemmas.vdot_eq_dot _ _

end

/-- The same theorem about the function that launches on the device. -/
example {n d : Nat} (x y : Tensor (SmallTensor (CL Float32) h(d)) (Fin n)) (i : Fin n) :
    (rowDots x y)[i] = SmallTensor.dot x[i] y[i] :=
  rowDots_getElem x y i

/-! ### The tests -/

section

variable {K : Type} [ROps K] [TestReal K]

/-- `laplaceND` in plain Lean, with the operations in the kernel's order. -/
def laplaceNDRef (d w : Nat) (ih2 : K) (u : Array K) : Array K :=
  let zero : K := TestReal.ofFloat 0
  let two : K := TestReal.ofFloat 2
  Array.ofFn fun (g : Fin u.size) => Id.run do
    let at' (i : Int) : K := if 0 ≤ i ∧ i.toNat < u.size then u.getD i.toNat zero else zero
    let mut acc : K := zero
    let mut stride : Nat := 1
    for _ in [0:d] do
      let ia := (g.val / stride) % w
      let lo := if ia > 0 then at' ((g.val : Int) - stride) else zero
      let hi := if ia + 1 < w then at' ((g.val : Int) + stride) else zero
      acc := acc + (lo + hi - two * u[g])
      stride := stride * w
    return acc * ih2

end

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [TestFloat K] [KernelOps KCL] : IO Unit := do
  let n := 500
  let c (x : Float) : K := TestReal.ofFloat x
  -- a buffer of `m` vectors of dimension `d`
  let vv (m d seed : Nat) : Tensor (SmallTensor K h(d)) (Fin m) := vecs m h(d) fun i j => f K (i * d + j + seed)
  let t : Tensor K (Fin n) := vec n fun i => f K (i + 7)
  let w : SmallTensor K h(3) := SmallTensor.ofFlat fun i => if i.val = 0 then c 0.25 else if i.val = 1 then c (-1.5) else c 2.0
  exactArr (K := K) "vmix (real[3])" vmix (c 0.75, (w, ())) (↑(vv n 3 0), ↑(vv n 3 1000), ↑t, ()) n
  for d in [1, 2, 3, 4, 7] do
    exact (K := K) s!"dotK d={d}" (dotK d) () (↑(vv n d 0), ↑(vv n d 500), ()) n
    exactArr (K := K) s!"normalizeK d={d}" (normalizeK d) () (↑(vv n d 3), ()) n
    exactArr (K := K) s!"centroidK d={d}" (centroidK d) ((5 : Int), ()) (↑(vv n d 11), ()) n
  exact (K := K) "dotK d=0" (dotK 0) () (↑(vv n 0 0), ↑(vv n 0 0), ()) n
  -- the tensor function of `dotK` on device tensors: the statement of `rowDots_getElem`, with NumLean's
  -- `SmallTensor.dot` computed on the host
  for d in [3, 7] do
    let x := vv n d 0
    let y := vv n d 500
    let c0 ← OpenCL.counters
    let rD ← inside (fun (p : Tensor (SmallTensor KCL h(d)) (Fin n) × Tensor (SmallTensor KCL h(d)) (Fin n)) =>
      rowDots p.1 p.2) (Tensor.ofHost x, Tensor.ofHost y)
    let cnt := (← OpenCL.counters) - c0
    check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0)
      s!"rowDots d={d} {TestReal.name K}: {cnt.kernelLaunches} launches and {cnt.hostSyncs} syncs, expected 1 and 0"
    let dev := (Tensor.toHost rD : Tensor K (Fin n)).data.toArray
    let ref : Array K := Array.ofFn fun (i : Fin n) => SmallTensor.dot x[i] y[i]
    check (mism ref dev == 0)
      s!"rowDots d={d} {TestReal.name K}: differs from SmallTensor.dot of the rows ({firstDiff ref dev})"
    IO.println s!"Kernel: rowDots d={d} on device tensors of real[{d}], {TestReal.name K}: 1 launch, 0 syncs, \
      SmallTensor.dot of the rows on the host bit for bit (rowDots_getElem)"
  -- a grid kernel for every dimension: the Laplacian on w^d points
  for ((d, w) : Nat × Nat) in [(0, 5), (1, 500), (2, 31), (3, 11), (4, 5)] do
    let m := w ^ d
    let u : Tensor K (Fin m) := vec m fun i => f K (i + 3)
    let params : Env K (laplaceND d).sig.params := ((w : Int), (c 16.0, ()))
    exact (K := K) s!"laplaceND d={d} (32-bit integers)" (laplaceND d) params (↑u, ()) m (.code .i32)
    let (_, dv) ← both (K := K) (laplaceND d) params (↑u, ()) m
    let ref := laplaceNDRef d w (c 16.0) u.data.toArray
    check (mism ref dv == 0)
      s!"laplaceND d={d} {TestReal.name K}: differs from the plain Lean reference ({firstDiff ref dv})"
  IO.println s!"Kernel: laplaceND {TestReal.name K} (one definition for every grid dimension, a staged loop over \
    the axes) at d = 0, 1, 2, 3, 4: device = host = plain Lean reference, bit for bit, 32-bit integers"
  -- the assembly with a vector output
  let nx : Nat := 33
  let ny : Nat := 21
  let ne := (nx - 1) * (ny - 1)
  let kappa : Tensor K (Fin ne) := vec ne fun e => c (0.5 + Float.ofNat ((e * 37 + 5) % 17) * 0.125)
  let params : Env K assembleQ1v.sig.params := ((nx : Int), ((ny : Int), ()))
  exactArr (K := K) "assembleQ1v" assembleQ1v params (↑kappa, ()) (nx * ny)
  let (h, _) ← both (K := K) assembleQ1v params (↑kappa, ()) (nx * ny)
  check (h.size == 9 * nx * ny) s!"assembleQ1v {TestReal.name K}: {h.size} entries"
  let mut rowWorst : Float := 0
  for node in [0:nx * ny] do
    let mut row : K := c 0
    for s in [0:9] do
      row := row + h.getD (9 * node + s) (c 0)
    rowWorst := max rowWorst (TestFloat.toFloat row).abs
  check (rowWorst ≤ 1e-5) s!"assembleQ1v {TestReal.name K}: row sum {rowWorst}"
  IO.println s!"Kernel: Q1 assembly with a real[9] row per node, {nx}x{ny} nodes, {TestReal.name K}: device = host \
    bit for bit, row sums within {rowWorst}"

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelVectors
