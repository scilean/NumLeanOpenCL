/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil

/-!
# Grid kernels on the device: a Laplace operator, a wave equation in an SDF domain, finite element assembly

The device half of NumLean's `Tests/Kernel/Run/PDE.lean` (the kernels, the references in plain Lean and the tensor
functions are copied from there). Every kernel is launched on device tensors and on host tensors and compared
**bit for bit**, at `Float32` and at `Float64`:

* `laplace` (the 5-point Laplacian, zero outside the grid): one launch against the interpreter on `64 x 48`,
  `1 x 5`, `7 x 1`; the tensor function `laplaceT` through the instances `KernelOps (CL K)` against host tensors
  and against the reference in plain Lean (`laplaceRef`, the same operations in the same order);
* `waveStep` (a leapfrog step of the wave equation in the domain `sdf < 0`): time steps on device tensors that
  never leave the device (no sync during the steps), against the same steps on host tensors; the field is zero
  outside the domain, most interior nodes moved, the field is bounded. Through the instance on `33 x 33`, 40
  steps, and launch by launch into three buffers that rotate on `129 x 129`, 200 steps (no allocation
  during the steps: every launch stores into the buffer that held the field two steps before);
* `assembleQ1` (Q1 stiffness as 9 stencil entries per node, a launch over the four axes `[ny, nx, 3, 3]`) and
  `assembleQ1m` (a `real[3, 3]` per node, a launch over `[ny, nx]`): each against the interpreter, the two
  against each other, bit for bit; against the scatter assembly in plain Lean within `1e-5` (another order of
  additions; the tolerance of the source test), symmetric, zero row sums within `1e-5`;
* `shift3` (three axes, one neighbour along each): a launch over three device dimensions, against the
  interpreter and against plain Lean;
* `fmaK`: the fused multiply-add of the device is the host's `ROps.fma` bit for bit, and differs from the product
  followed by the sum.

`ElemKernel.run` makes its initial output by `Tensor.ofFn fun _ => 0` (one device push per element on device
tensors), so the runs through the instance are on small grids; the sizes of the source test are run launch by
launch.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelPDE

/-- The 5-point Laplacian on a grid of width `w` (row-major), values outside the grid are `0`; `ih2 = 1/h²`. -/
def laplace : ElemKernel .real := kernel% (w : int) (ih2 : real) [u] =>
  let ix := gid % w
  let l := select(ix > 0, u[gid - 1], 0.0)
  let r := select(ix < w - 1, u[gid + 1], 0.0)
  -- a load above the first or below the last row is out of bounds and gives 0
  return (l + r + u[gid - w] + u[gid + w] - 4.0 * u[gid]) * ih2

/-- One leapfrog step of the wave equation on `[-1, 1]²` (`w` nodes per row, spacing `h`), in the domain
`sdf < 0`: the disk of radius 0.9 without the disk of radius 0.25 around `(0.3, -0.2)`; `u = 0` outside.
`u` is the current field, `up` the previous one, `c2dt2 = c² dt²`. -/
def waveStep : ElemKernel .real := kernel% (w : int) (h c2dt2 : real) [u, up] =>
  let ix := gid % w
  let iy := gid / w
  let x := real(ix) * h - 1.0
  let y := real(iy) * h - 1.0
  let outer := sqrt(x * x + y * y) - 0.9
  let hole := 0.25 - sqrt((x - 0.3) * (x - 0.3) + (y + 0.2) * (y + 0.2))
  let sdf := max(outer, hole)
  let l := select(ix > 0, u[gid - 1], 0.0)
  let r := select(ix < w - 1, u[gid + 1], 0.0)
  let lap := (l + r + u[gid - w] + u[gid + w] - 4.0 * u[gid]) / (h * h)
  return select(sdf < 0.0, 2.0 * u[gid] - up[gid] + c2dt2 * lap, 0.0)

/-- The stiffness matrix of bilinear elements on a grid of `ny × nx` nodes (squares, one coefficient per element:
`kappa` has the shape `[ny - 1, nx - 1]`). The launch has the shape `[ny, nx, 3, 3]`: the work item
`(iy, ix, sy, sx)` computes the entry that couples the node `(iy, ix)` with its neighbour at the offset
`(sy - 1, sx - 1)`. The element matrix of a square is `κ/6` times `4` on the diagonal, `-1` for two nodes on an
edge and `-2` for opposite nodes. An element outside the mesh reads as `κ = 0`: a load outside an axis is zero. -/
def assembleQ1 : ElemKernel .real := kernel% [kappa[_my, _mx]] @[iy < _ny, ix < _nx, sy < _ns, sx < _nt] =>
  let dx := sx - 1
  let dy := sy - 1
  let dist := dx * dx + dy * dy
  let entry := select(dist == 0, 4.0, select(dist == 1, -1.0, -2.0)) / 6.0
  let mut acc : real := 0
  for a in [0:2] do
    for b in [0:2] do
      -- the element in which the node has the local index (1 - a, 1 - b), and the neighbour's local index there
      let lx := 1 - a + dx
      let ly := 1 - b + dy
      if lx >= 0 && lx <= 1 && ly >= 0 && ly <= 1 then
        acc := acc + kappa[iy - 1 + b, ix - 1 + a] * entry
  return acc

/-- The same assembly with one work item per **node**, returning its whole stencil as a matrix `real[3, 3]`: the
launch has the shape `[ny, nx]` and the result is a tensor of small tensors, `(SmallTensor R h(3, 3))^[ny, nx]`.
Entry `[sy, sx]` couples the node with its neighbour at the offset `(sy - 1, sx - 1)`. -/
def assembleQ1m : ElemKernel (.mat 3 3) := kernel% [kappa[_my, _mx]] : real[3, 3] @[iy < _ny, ix < _nx] =>
  let mut A : real[3, 3] := 0
  for sy in [0:3] do
    for sx in [0:3] do
      let dx := sx - 1
      let dy := sy - 1
      let dist := dx * dx + dy * dy
      let entry := select(dist == 0, 4.0, select(dist == 1, -1.0, -2.0)) / 6.0
      let mut acc : real := 0
      for a in [0:2] do
        for b in [0:2] do
          let lx := 1 - a + dx
          let ly := 1 - b + dy
          if lx >= 0 && lx <= 1 && ly >= 0 && ly <= 1 then
            acc := acc + kappa[iy - 1 + b, ix - 1 + a] * entry
      A[sy, sx] := acc
  return A

/-! ### References in plain Lean -/

section

variable {R Rs : Type} [ROps R] {Rt : {r : NumLean.Tensor.Rank} → NumLean.Tensor.Shape r → Type} [NumLean.SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- Element `i` of `u`, `0` outside. -/
def getZ {n : Nat} (u : R^[n]) (i : Int) : R :=
  if h : 0 ≤ i ∧ i.toNat < n then u[(⟨i.toNat, h.2⟩ : Fin n)] else 0

/-- `laplace` in plain Lean, with the operations in the kernel's order, in any model `R`.
`laplaceT_eq_laplaceRef` (NumLean's `Tests/Kernel/Run/PDETheorems.lean`) proves that the kernel computes exactly this. -/
def laplaceRef {n : Nat} (w : Nat) (ih2 : R) (u : R^[n]) : R^[n] :=
  Tensor.ofFn fun (g : Fin n) =>
    let i : Int := g.val
    let ix := g.val % w
    let l := if 0 < ix then getZ u (i - 1) else 0.0
    let r := if ix + 1 < w then getZ u (i + 1) else 0.0
    (l + r + getZ u (i - w) + getZ u (i + w) - 4.0 * getZ u i) * ih2

/-- The Laplacian as a function on tensors: one launch of `laplace`. -/
def laplaceT [KernelOps R] {n : Nat} (w : Nat) (ih2 : R) (u : R^[n]) : R^[n] :=
  laplace.run ((w : Int), (ih2, ())) (↑u, ()) (Fin n)

end

/-- The signed distance of `waveStep` at the node `(ix, iy)`, in `Float64`. -/
def sdfRef (h : Float) (ix iy : Nat) : Float :=
  let x := ix.toFloat * h - 1.0
  let y := iy.toFloat * h - 1.0
  max (Float.sqrt (x * x + y * y) - 0.9) (0.25 - Float.sqrt ((x - 0.3) * (x - 0.3) + (y + 0.2) * (y + 0.2)))

section

variable {R Rs : Type} [ROps R] {Rt : {r : NumLean.Tensor.Rank} → NumLean.Tensor.Shape r → Type} [NumLean.SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- The local nodes of a square: `(0,0)`, `(1,0)`, `(1,1)`, `(0,1)`. -/
def loc : Nat → Nat × Nat
  | 0 => (0, 0)
  | 1 => (1, 0)
  | 2 => (1, 1)
  | _ => (0, 1)

/-- Six times the element matrix of a unit square, for the local nodes in the order of `loc`. -/
def kref (i j : Nat) : R :=
  (#[#[4, -1, -2, -1], #[-1, 4, -1, -2], #[-2, -1, 4, -1], #[-1, -2, -1, 4]].getD i #[]).getD j 0

/-- The textbook assembly: every element scatters its 4x4 matrix into the stencil rows of its 4 nodes. -/
def assembleArr {m : Nat} (nx ny : Nat) (kappa : R^[m]) : Array R := Id.run do
  let mut A : Array R := Array.replicate (9 * nx * ny) 0
  for ey in [0:ny - 1] do
    for ex in [0:nx - 1] do
      let k := getZ kappa ((ey * (nx - 1) + ex : Nat) : Int)
      for i in [0:4] do
        for j in [0:4] do
          let node := (ey + (loc i).2) * nx + (ex + (loc i).1)
          -- the stencil slot of the offset from local node `i` to local node `j`
          let s := ((loc j).2 + 1 - (loc i).2) * 3 + ((loc j).1 + 1 - (loc i).1)
          A := A.modify (9 * node + s) (· + k * (kref i j / 6.0))
  return A

/-- The scatter assembly as a tensor, in any model `R`: `kappa` over the elements `[ny - 1, nx - 1]`, the result
over `[ny, nx, 3, 3]`. Over `ℝ` the kernel `assembleQ1` computes exactly this (`assembleT_eq_assembleRef`,
NumLean's `Tests/Kernel/Run/PDETheorems.lean`); over the floats the two differ by rounding, because the additions come in another order. -/
def assembleRef (nx ny : Nat) (kappa : R^[ny - 1, nx - 1]) : R^[ny, nx, 3, 3] :=
  Tensor.ofFn fun j => (assembleArr nx ny (flatT kappa)).getD (IndexType.toFin j).val 0

/-- The assembly as a function on tensors: one launch of `assembleQ1` over `[ny, nx, 3, 3]`. -/
def assembleT [KernelOps R] (nx ny : Nat) (kappa : R^[ny - 1, nx - 1]) : R^[ny, nx, 3, 3] :=
  assembleQ1.run () (↑kappa, ()) _

/-- The assembly with a matrix per node as a function on tensors: one launch of `assembleQ1m` over `[ny, nx]`. -/
def assembleMT [KernelOps R] (nx ny : Nat) (kappa : R^[ny - 1, nx - 1]) :
    Tensor (NumLean.SmallTensor R h(3, 3)) (Fin ny × Fin nx) :=
  assembleQ1m.runArr () (↑kappa, ()) _

end

/-- A kernel over three axes that reads one neighbour along each: the launch has three device dimensions, and a
wrong index along any axis, or a wrong order of the axes, changes the result. -/
def shift3 : ElemKernel .real := kernel% [u[_mz, _my, _mx]] @[iz < _nz, iy < _ny, ix < _nx] =>
  return u[iz, iy, ix - 1] * 2.0 + u[iz - 1, iy, ix] * 3.0 + u[iz, iy + 1, ix] * 5.0

/-- The fused multiply-add primitive (`Lib/Fma.lean`): NumLean's `ROps.fma`. -/
def fmaK : ElemKernel .real := kernel% [x] => return fma(x[gid], x[gid] + 0.3, 0.7 - x[gid])

/-! ### The checks on the device -/

/-- The value of a host scalar of the tests as a `Float`. -/
def toFloat (K : Type) [TestReal K] (x : K) : Float :=
  if TestReal.name K == "Float32" then (Float32.ofBits (TestReal.bits x).toUInt32).toFloat
  else Float.ofBits (TestReal.bits x)

/-- `f a` computed when the action runs, with the counters of the computation; `a` is held by the call alone. -/
def counted {α β : Type} (f : α → β) (a : α) : IO (β × OpenCL.Counters) := do
  let c0 ← OpenCL.counters
  let b ← inside f a
  return (b, (← OpenCL.counters) - c0)

/-- `steps` leapfrog steps: `step u up s` is the next field, stored into `s`; the three tensors rotate. -/
def waveLoop {T : Type} (step : T → T → T → T) : Nat → T → T → T → T
  | 0, u, _, _ => u
  | k + 1, u, up, s => waveLoop step k (step u up s) u up

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
  [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
  [KernelOps K] [KernelOps KCL] [TestReal K]

/-- A field in `[-4, 4]`. -/
def field (n : Nat) : Tensor K (Fin n) :=
  vec n fun i => TestReal.ofFloat ((Float.ofNat ((i * 7919 + 13) % 4001) - 2000.0) * 0.002)

/-- `laplace` on a `w x hgt` grid: one launch against the interpreter; with `inst`, also `laplaceT` through the
instance on device tensors against host tensors and the reference in plain Lean. -/
def laplaceTest (w hgt : Nat) (inst : Bool) : IO Unit := do
  let name := TestReal.name K
  let n := w * hgt
  let u : Tensor K (Fin n) := field K n
  let ih2 : K := TestReal.ofFloat 64.0
  checkLaunch s!"laplace {w}x{hgt}" laplace.toKernel ((w : Int), (ih2, ())) (AnyBuf.ofTensor u, ()) [n]
    (vec n fun _ => (TestReal.ofFloat 0 : K)) (.code .i32)
  if inst then
    let host : Tensor K (Fin n) := laplaceT w ih2 u
    let d : Tensor KCL (Fin n) := laplaceT w (OpenCLType.toDevice ih2) (Tensor.ofHost u)
    let da := (Tensor.toHost d : Tensor K (Fin n)).data.toArray
    check (mism host.data.toArray da == 0)
      s!"laplace {w}x{hgt} {name}: host and device differ ({firstDiff host.data.toArray da})"
    check (mism (laplaceRef w ih2 u).data.toArray da == 0) s!"laplace {w}x{hgt} {name}: the device differs from the reference"
    IO.println s!"Kernel: laplace {w}x{hgt} {name}: laplaceT on device tensors = on host tensors = plain Lean \
      reference, bit for bit"

/-- The data of the wave equation on a `w x w` grid: the parameters `h`, `c² dt²` and a bump inside the domain. -/
def waveData (w : Nat) : Float × K × K × Tensor K (Fin (w * w)) :=
  let hf : Float := 2.0 / Float.ofNat (w - 1)
  -- c dt / h = 0.5 (stable)
  (hf, TestReal.ofFloat hf, TestReal.ofFloat (0.25 * hf * hf), vec (w * w) fun g =>
    let x := Float.ofNat (g % w) * hf - 1.0
    let y := Float.ofNat (g / w) * hf - 1.0
    let r2 := (x + 0.4) * (x + 0.4) + (y - 0.3) * (y - 0.3)
    TestReal.ofFloat (if sdfRef hf (g % w) (g / w) < 0 then Float.exp (-60.0 * r2) else 0))

/-- The boundary condition and a sanity check of a solution of the wave equation: the numbers of nodes inside
and outside the domain and the largest absolute value. -/
def waveSanity (tag : String) (w : Nat) (hf : Float) (d : Array K) : IO (Nat × Nat × Float) := do
  let mut outside := 0
  let mut inside := 0
  let mut maxAbs : Float := 0
  let mut moved := 0
  for g in [0:w * w] do
    let v := toFloat K (d.getD g (TestReal.ofFloat 0))
    maxAbs := max maxAbs v.abs
    if sdfRef hf (g % w) (g / w) < -1e-6 then
      inside := inside + 1
      if v != 0 then moved := moved + 1
    else if sdfRef hf (g % w) (g / w) > 1e-6 then
      outside := outside + 1
      check (v == 0) s!"{tag}: nonzero value {v} outside the domain at node {g}"
  check (outside > 0 && inside > 0) s!"{tag}: the domain is trivial"
  check (2 * moved > inside) s!"{tag}: only {moved} of {inside} interior nodes moved"
  check (maxAbs ≤ 1.5 && maxAbs > 0.01) s!"{tag}: max |u| = {maxAbs}"
  return (inside, outside, maxAbs)

/-- The wave equation through the instance: `ElemKernel.run` on device tensors that never leave the device,
against the same steps on host tensors. -/
def waveInstance (w steps : Nat) : IO Unit := do
  let name := TestReal.name K
  let n := w * w
  let (hf, h, c2dt2, u0) := waveData K w
  let params : Env K waveStep.sig.params := ((w : Int), (h, (c2dt2, ())))
  -- on the host
  let mut hu : Tensor K (Fin n) := u0
  let mut hp := hu
  for _ in [0:steps] do
    let next : Tensor K (Fin n) := waveStep.run params (AnyBuf.ofTensor hu, AnyBuf.ofTensor hp, ()) (Fin n)
    hp := hu
    hu := next
  -- on the device: the tensors never leave it
  let dparams : Env KCL waveStep.sig.params := Env.toDevice waveStep.sig.params params
  let mut du : Tensor KCL (Fin n) := Tensor.ofHost u0
  let mut dp := du
  let c0 ← OpenCL.counters
  for _ in [0:steps] do
    let next : Tensor KCL (Fin n) := waveStep.run dparams (AnyBuf.ofTensor du, AnyBuf.ofTensor dp, ()) (Fin n)
    dp := du
    du := next
  let cnt := (← OpenCL.counters) - c0
  check (cnt.hostSyncs == 0) s!"wave {name}: {cnt.hostSyncs} syncs during the time steps"
  check (cnt.kernelLaunches == steps) s!"wave {name}: {cnt.kernelLaunches} launches for {steps} time steps"
  let d := (Tensor.toHost du : Tensor K (Fin n)).data.toArray
  let hA := hu.data.toArray
  check (mism hA d == 0) s!"wave {w}x{w} {name}, {steps} steps: host and device differ in {mism hA d} entries ({firstDiff hA d})"
  let (inside, outside, maxAbs) ← waveSanity K s!"wave {name}" w hf d
  IO.println s!"Kernel: wave {w}x{w} {name}, {steps} steps in the SDF domain ({inside} nodes inside, {outside} \
    outside) through the instance: device tensors = host tensors, bit for bit, {cnt.kernelLaunches} launches, 0 \
    syncs, u = 0 outside, max |u| = {maxAbs}"

/-- The wave equation launch by launch: every step stores into the buffer that held the field two steps before,
so the three buffers rotate; against the same steps of the interpreter on host tensors. -/
def waveLaunches (w steps : Nat) : IO Unit := do
  let name := TestReal.name K
  let n := w * w
  let (hf, h, c2dt2, u0) := waveData K w
  let k := waveStep.toKernel
  let params : Env K k.sig.params := ((w : Int), (h, (c2dt2, ())))
  let z : Tensor K (Fin n) := vec n fun _ => TestReal.ofFloat 0
  let hu : Tensor K (Fin n) := waveLoop
    (fun u up s => k.evalTensor params (AnyBuf.ofTensor u, AnyBuf.ofTensor up, ()) [n] s) steps u0 u0 z
  let dparams : Env KCL k.sig.params := Env.toDevice k.sig.params params
  checkWidth s!"wave {name}" (.code .i32)
    (k.deviceWidth dparams ((AnyBuf.ofTensor (Tensor.ofHost u0 : Tensor KCL (Fin n))),
      (AnyBuf.ofTensor (Tensor.ofHost u0 : Tensor KCL (Fin n))), ()) [n] [n])
  -- three buffers: the field, the previous field (the same values at the start) and the one the step stores into
  let bufs : Tensor KCL (Fin n) × Tensor KCL (Fin n) × Tensor KCL (Fin n) ←
    inside (fun (t : Tensor K (Fin n) × Tensor K (Fin n) × Tensor K (Fin n)) =>
      ((Tensor.ofHost t.1 : Tensor KCL (Fin n)), (Tensor.ofHost t.2.1 : Tensor KCL (Fin n)),
        (Tensor.ofHost t.2.2 : Tensor KCL (Fin n)))) (u0, vec n (fun i => u0.data.toArray.getD i 0), z)
  let (du, cnt) ← counted (fun (b : Tensor KCL (Fin n) × Tensor KCL (Fin n) × Tensor KCL (Fin n)) =>
    match b with
    | (u, up, s) => waveLoop
      (fun u up s => devRun k dparams (AnyBuf.ofTensor u, AnyBuf.ofTensor up, ()) [n] s false) steps u up s) bufs
  check (cnt.hostSyncs == 0 && cnt.bytesUp == 0 && cnt.kernelLaunches == steps && cnt.allocations == 0)
    s!"wave {name}: {cnt.kernelLaunches} launches, {cnt.hostSyncs} syncs, {cnt.bytesUp} bytes up and \
      {cnt.allocations} allocations during {steps} time steps, expected {steps}, 0, 0, 0"
  let d := (Tensor.toHost du : Tensor K (Fin n)).data.toArray
  let hA := hu.data.toArray
  check (mism hA d == 0) s!"wave {w}x{w} {name}, {steps} steps: host and device differ in {mism hA d} entries ({firstDiff hA d})"
  let (inside, outside, maxAbs) ← waveSanity K s!"wave {name}" w hf d
  IO.println s!"Kernel: wave {w}x{w} {name}, {steps} steps in the SDF domain ({inside} nodes inside, {outside} \
    outside), launch by launch into rotating buffers: device = interpreter, bit for bit, {cnt.kernelLaunches} \
    launches, 0 syncs, 0 bytes up, {cnt.allocations} allocations, u = 0 outside, max |u| = {maxAbs}"

/-- The Q1 assembly on `nx x ny` nodes: the two kernels against the interpreter; with `inst`, the tensor functions
through the instance, against host tensors, each other, and the scatter assembly. -/
def assembleTest (nx ny : Nat) (inst : Bool) : IO Unit := do
  let name := TestReal.name K
  let kappa : Tensor K (Fin (ny - 1) × Fin (nx - 1)) := Tensor.ofFn fun e =>
    TestReal.ofFloat (0.5 + Float.ofNat (((e.1.val * (nx - 1) + e.2.val) * 37 + 5) % 17) * 0.125)
  let n := 9 * nx * ny
  let z : Tensor K (Fin n) := vec n fun _ => TestReal.ofFloat 0
  checkLaunch s!"assembleQ1 {nx}x{ny}" assembleQ1.toKernel () (AnyBuf.ofTensor kappa, ()) [ny, nx, 3, 3] z
  checkLaunch s!"assembleQ1m {nx}x{ny}" assembleQ1m.toKernel () (AnyBuf.ofTensor kappa, ()) [ny, nx] z (.code .i32)
  if inst then
    let host : K^[ny, nx, 3, 3] := assembleT nx ny kappa
    let kD : Tensor KCL (Fin (ny - 1) × Fin (nx - 1)) := Tensor.ofHost kappa
    let d : KCL^[ny, nx, 3, 3] := assembleT nx ny kD
    let A := (Tensor.toHost d : K^[ny, nx, 3, 3]).data.toArray
    check (A.size == n) s!"assembly {nx}x{ny} {name}: {A.size} entries"
    check (mism host.data.toArray A == 0) s!"assembly {nx}x{ny} {name}: host and device differ ({firstDiff host.data.toArray A})"
    -- one work item per node with a `real[3, 3]` result: the same storage, entry by entry
    let hm : Tensor (SmallTensor K h(3, 3)) (Fin ny × Fin nx) := assembleMT nx ny kappa
    let dm : Tensor (SmallTensor KCL h(3, 3)) (Fin ny × Fin nx) := assembleMT nx ny kD
    let Am := (Tensor.toHost dm : Tensor (SmallTensor K h(3, 3)) (Fin ny × Fin nx)).data.toArray
    check (mism hm.data.toArray Am == 0) s!"assembly {nx}x{ny} {name} (matrix per node): host and device differ"
    check (mism Am A == 0) s!"assembly {nx}x{ny} {name}: the matrix-per-node kernel differs from the entry-per-item kernel"
    -- against the scatter assembly (another order of additions)
    let R := (assembleRef nx ny kappa).data.toArray
    let f (a : Array K) (i : Nat) : Float := toFloat K (a.getD i (TestReal.ofFloat 0))
    let mut worst : Float := 0
    for i in [0:n] do
      worst := max worst (f A i - f R i).abs
    check (worst ≤ 1e-5) s!"assembly {nx}x{ny} {name}: differs from the scatter assembly by {worst}"
    -- zero row sums (constants are in the kernel of the operator) and symmetry
    let mut rowWorst : Float := 0
    let mut symWorst : Float := 0
    for node in [0:nx * ny] do
      let mut row : Float := 0
      for s in [0:9] do
        row := row + f A (9 * node + s)
        let jx : Int := (node % nx : Nat) + (s % 3 : Nat) - 1
        let jy : Int := (node / nx : Nat) + (s / 3 : Nat) - 1
        if 0 ≤ jx ∧ jx < nx ∧ 0 ≤ jy ∧ jy < ny then
          let other := jy.toNat * nx + jx.toNat
          symWorst := max symWorst (f A (9 * node + s) - f A (9 * other + (8 - s))).abs
        else
          check (f A (9 * node + s) == 0) s!"assembly {name}: an entry couples node {node} with a node outside the mesh"
      rowWorst := max rowWorst row.abs
    check (rowWorst ≤ 1e-5) s!"assembly {name}: row sum {rowWorst}"
    check (symWorst == 0) s!"assembly {name}: not symmetric ({symWorst})"
    IO.println s!"Kernel: Q1 assembly {nx}x{ny} nodes {name} ({(nx - 1) * (ny - 1)} elements, {n} entries) through \
      the instance: device tensors = host tensors bit for bit, = the kernel with a real[3, 3] per node (launch \
      over [ny, nx]) bit for bit, scatter assembly within {worst} (tolerance 1e-5), symmetric, row sums within \
      {rowWorst}"

/-- A kernel over the three axes `nz x ny x nx`: the launch, the instance, the reference in plain Lean. -/
def shift3Test (nz ny nx : Nat) : IO Unit := do
  let name := TestReal.name K
  let u : K^[nz, ny, nx] := Tensor.ofFn fun i =>
    TestReal.ofFloat (Float.ofNat (((i.1.val * ny + i.2.1.val) * nx + i.2.2.val) * 37 % 101) * 0.25 - 12)
  checkLaunch s!"shift3 {nz}x{ny}x{nx}" shift3.toKernel () (AnyBuf.ofTensor u, ()) [nz, ny, nx]
    (vec (nz * ny * nx) fun _ => (TestReal.ofFloat 0 : K)) (.code .i32)
  let host : K^[nz, ny, nx] := shift3.run () (AnyBuf.ofTensor u, ()) _
  let uD : KCL^[nz, ny, nx] := Tensor.ofHost u
  let d : KCL^[nz, ny, nx] := shift3.run () (AnyBuf.ofTensor uD, ()) _
  let D := (Tensor.toHost d : K^[nz, ny, nx]).data.toArray
  check (mism host.data.toArray D == 0) s!"three axes {nz}x{ny}x{nx} {name}: host and device differ ({firstDiff host.data.toArray D})"
  -- the reference, entry by entry
  let U := u.data.toArray
  let getU (z y x : Int) : K :=
    if 0 ≤ z ∧ z < nz ∧ 0 ≤ y ∧ y < ny ∧ 0 ≤ x ∧ x < nx then U.getD ((z * ny + y) * nx + x).toNat 0 else 0
  let ref : Array K := Array.ofFn fun (p : Fin (nz * ny * nx)) =>
    let (z, y, x) : Int × Int × Int := ((p.val / (ny * nx) : Nat), (p.val / nx % ny : Nat), (p.val % nx : Nat))
    getU z y (x - 1) * TestReal.ofFloat 2.0 + getU (z - 1) y x * TestReal.ofFloat 3.0
      + getU z (y + 1) x * TestReal.ofFloat 5.0
  check (mism ref D == 0) s!"three axes {nz}x{ny}x{nx} {name}: the device differs from the reference ({firstDiff ref D})"
  IO.println s!"Kernel: shift3 {nz}x{ny}x{nx} {name} (a launch over three device dimensions): ElemKernel.run on \
    device tensors = on host tensors = plain Lean reference, bit for bit"

/-- `fma` rounds once, on the host and on a device: both are the bits of `ROps.fma`, and on the inputs of the
test these differ from the product followed by the sum. -/
def fmaTest (n : Nat) : IO Unit := do
  let name := TestReal.name K
  let u : Tensor K (Fin n) := field K n
  checkLaunch "fmaK" fmaK.toKernel () (AnyBuf.ofTensor u, ()) [n] (vec n fun _ => (TestReal.ofFloat 0 : K)) (.code .i32)
    (inside := true)
  let host : Tensor K (Fin n) := fmaK.run () (AnyBuf.ofTensor u, ()) (Fin n)
  let uD : Tensor KCL (Fin n) := Tensor.ofHost u
  let d : Tensor KCL (Fin n) := fmaK.run () (AnyBuf.ofTensor uD, ()) (Fin n)
  let da := (Tensor.toHost d : Tensor K (Fin n)).data.toArray
  let c3 : K := TestReal.ofFloat 0.3
  let c7 : K := TestReal.ofFloat 0.7
  let fused : Array K := u.data.toArray.map fun x => ROps.fma x (x + c3) (c7 - x)
  let twice : Array K := u.data.toArray.map fun x => x * (x + c3) + (c7 - x)
  check (mism fused da == 0) s!"fma {name}: the device differs from ROps.fma ({firstDiff fused da})"
  check (mism fused host.data.toArray == 0) s!"fma {name}: the reference semantics differs from ROps.fma"
  check (mism twice fused != 0) s!"fma {name}: the test does not separate fma from the product followed by the sum"
  IO.println s!"Kernel: fma {name} on {n} elements: device tensors = host tensors = ROps.fma, bit for bit (two \
    roundings differ in {mism twice fused} entries)"

/-- **The checks**, at one precision. -/
def launches : IO Unit := do
  laplaceTest K 64 48 false
  laplaceTest K 12 9 true
  laplaceTest K 1 5 true
  laplaceTest K 7 1 true
  waveInstance K 33 40
  waveLaunches K 129 200
  assembleTest K 33 21 false
  assembleTest K 9 6 true
  assembleTest K 2 2 true
  shift3Test K 3 5 9
  shift3Test K 4 4 4
  shift3Test K 1 1 7
  fmaTest K 1000

end

def run : IO Unit := do
  check (shift3.toKernel.devPlan.rank == 3 && shift3.toKernel.devPlan.grid)
    "the kernel over three axes is not launched over three device dimensions"
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelPDE
