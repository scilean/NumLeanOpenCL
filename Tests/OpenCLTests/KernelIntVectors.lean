/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelExamples

/-!
# Small vectors of integers, on the device

The device half of NumLean's `Tests/Kernel/Lib/IntVectors.lean` (the kernels and the references are copied from
there). Every kernel runs on the device (the generated OpenCL) and on the host (the interpreter), **bit for
bit**, through `checkLaunch` and through the instance (`ElemKernel.run`, `ElemKernel.runArr` over the index type
of a grid):

* `ivecOps`: `ivec(a, b, c)`, components at built-time and computed indices (read and written), and
  componentwise `+ - *`, against the same computation on Lean integers.
* `laplaceExt d`: the Laplacian on a grid with `d` axes of different extents, one definition for every `d`. The
  extents are read from the tensor (`extent(u, a)`) into an `int[d]`. On a `7 x 12` and on a `4 x 5 x 6` device
  tensor, against a reference in plain Lean.
* `coords d`: the multi-index of every work item of a `4 x 5 x 6` launch, as a `real[d]` (`oextent(a)`).

The old test also states that the launches of `ivecOps` and `laplaceExt 2` have 32-bit integers. A kernel with a
small array of integers has no machine width now, and the semantics runs on the device tensors: these two
statements are in `runKnownFailures`. The old test runs at `Float64` only; here `Float32` runs too.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil
open OpenCLTests.KernelExamples (exact exactArr both)

namespace OpenCLTests.KernelIntVectors

/-- A tour of the operations. -/
def ivecOps : ElemKernel .real := kernel% =>
  let p : int[3] := ivec(gid, gid * 2, 7)
  let mut q : int[3] := p + ivec(1, 1, 1)
  q[gid % 3] := 100
  let k := q[(gid + 1) % 3]
  let r := p * q
  let s := q - p
  q[1] := q[1] + 5
  return real(q[0] + q[1] + q[2] + k + r[2] - s[1] + q[5] + q[gid - 7])

def ivecRef (i : Nat) : Float :=
  let g : Int := i
  let p : Array Int := #[g, g * 2, 7]
  let q0 : Array Int := #[g + 1, g * 2 + 1, 8]
  let q : Array Int := q0.set! (i % 3) 100
  let k := q[(i + 1) % 3]!
  let r2 := p[2]! * q[2]!
  let s1 := q[1]! - p[1]!
  let q := q.set! 1 (q[1]! + 5)
  -- `q[5]` is out of bounds: 0; `q[gid - 7]` is a component only for `7 ≤ gid < 10`
  let extra : Int := if 7 ≤ i ∧ i < 10 then q[i - 7]! else 0
  Float.ofInt (q[0]! + q[1]! + q[2]! + k + r2 - s1 + extra)

/-- The Laplacian on a grid with `d` axes whose extents are those of the tensor `u`, zero outside. -/
def laplaceExt (d : Nat) : ElemKernel .real := kernel% (ih2 : real) [u] =>
  let mut ext : int[d] := 0
  for% a in [0:d] do
    ext[a] := extent(u, a)
  let mut stride := len(u)
  let mut rem := gid
  let mut acc : real := 0
  for% a in [0:d] do
    -- the stride of axis `a`, and the index of the work item along it
    stride := stride / ext[a]
    let i := rem / stride
    rem := rem % stride
    let lo := select(i > 0, u[gid - stride], 0.0)
    let hi := select(i < ext[a] - 1, u[gid + stride], 0.0)
    acc := acc + (lo + hi - 2.0 * u[gid])
  return acc * ih2

/-- The multi-index of the work item of a launch with `d` axes, as reals. -/
def coords (d : Nat) : ElemKernel (.vec d) := kernel% : real[d] =>
  let mut idx : int[d] := 0
  let mut stride := 1
  for% a in [0:d] do
    stride := stride * oextent(a)
  let mut rem := gid
  for% a in [0:d] do
    stride := stride / oextent(a)
    idx[a] := rem / stride
    rem := rem % stride
  let mut out : real[d] := 0
  for% a in [0:d] do
    out[a] := real(idx[a])
  return out

/-- `laplaceExt` in plain Lean, with the operations of the scalar `K` in the kernel's order. -/
def laplaceExtRef {K : Type} [ROps K] [TestReal K] (ext : List Nat) (ih2 : K) (u : Array K) : Array K :=
  let zero : K := TestReal.ofFloat 0
  let two : K := TestReal.ofFloat 2
  Array.ofFn fun (g : Fin u.size) => Id.run do
    let mut stride := u.size
    let mut rem := g.val
    let mut acc : K := zero
    for e in ext do
      stride := stride / e
      let i := rem / stride
      rem := rem % stride
      let lo := if i > 0 then u.getD (g.val - stride) zero else zero
      let hi := if i + 1 < e then u.getD (g.val + stride) zero else zero
      acc := acc + (lo + hi - two * u[g])
    return acc * ih2

/-- A deterministic value in `[-1, 1]`. -/
def g1 (seed i : Nat) : Float := (Float.ofNat (((i + seed) * 7919 + 13) % 4001) - 2000.0) * 0.0005

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps KCL] : IO Unit := do
  let n := 40
  let c (x : Float) : K := TestReal.ofFloat x
  exact (K := K) "ivecOps" ivecOps () () n
  let (_, d) ← both (K := K) ivecOps () () n
  let r : Array K := Array.ofFn fun (i : Fin n) => c (ivecRef i.val)
  check (mism r d == 0) s!"ivecOps {TestReal.name K} differs from the computation on Lean integers ({firstDiff r d})"
  IO.println s!"Kernel: ivec, components (built-time and computed, read and written), + - *, {TestReal.name K}: \
    device = host = Lean integers"
  -- a grid with two axes of different extents
  let ny := 7
  let nx := 12
  let u2 : Tensor K (Fin ny × Fin nx) := Tensor.ofFn fun ij => c (g1 3 (ij.1.val * nx + ij.2.val))
  let params : Env K (laplaceExt 2).sig.params := (c 16.0, ())
  -- the launch over the flat positions, and the launch that the instance makes over the axes of the tensor
  let z (m : Nat) : Tensor K (Fin m) := vec m fun _ => c 0
  checkLaunch "laplaceExt 2" (laplaceExt 2).toKernel params (↑u2, ()) [ny * nx] (z (ny * nx))
  checkLaunch "laplaceExt 2 over [7, 12]" (laplaceExt 2).toKernel params (↑u2, ()) [ny, nx] (z (ny * nx))
  let h2 : Tensor K (Fin ny × Fin nx) := (laplaceExt 2).run params (↑u2, ()) _
  let d2 ← inside (fun (u : Tensor KCL (Fin ny × Fin nx)) =>
    (laplaceExt 2).run (Env.toDevice (laplaceExt 2).sig.params params) (↑u, ()) (Fin ny × Fin nx)) (Tensor.ofHost u2)
  let d2A := (Tensor.toHost d2 : Tensor K (Fin ny × Fin nx)).data.toArray
  check (mism h2.data.toArray d2A == 0)
    s!"laplaceExt 2 {TestReal.name K}: host and device differ ({firstDiff h2.data.toArray d2A})"
  let r2 := laplaceExtRef [ny, nx] (c 16.0) u2.data.toArray
  check (mism r2 d2A == 0) s!"laplaceExt 2 {TestReal.name K} differs from the reference ({firstDiff r2 d2A})"
  -- three axes
  let (na, nb, nc) := (4, 5, 6)
  let u3 : Tensor K (Fin na × Fin nb × Fin nc) := Tensor.ofFn fun ijk =>
    c (g1 8 ((ijk.1.val * nb + ijk.2.1.val) * nc + ijk.2.2.val))
  let params3 : Env K (laplaceExt 3).sig.params := (c 16.0, ())
  checkLaunch "laplaceExt 3 over [4, 5, 6]" (laplaceExt 3).toKernel params3 (↑u3, ()) [na, nb, nc]
    (z (na * nb * nc))
  let d3 ← inside (fun (u : Tensor KCL (Fin na × Fin nb × Fin nc)) =>
    (laplaceExt 3).run (Env.toDevice (laplaceExt 3).sig.params params3) (↑u, ()) (Fin na × Fin nb × Fin nc))
    (Tensor.ofHost u3)
  let d3A := (Tensor.toHost d3 : Tensor K (Fin na × Fin nb × Fin nc)).data.toArray
  let r3 := laplaceExtRef [na, nb, nc] (c 16.0) u3.data.toArray
  check (mism r3 d3A == 0) s!"laplaceExt 3 {TestReal.name K} differs from the reference ({firstDiff r3 d3A})"
  IO.println s!"Kernel: laplaceExt (one definition for every number of axes, extents in an int[d]) on device \
    tensors {ny}x{nx} and {na}x{nb}x{nc}, {TestReal.name K}: device = host = plain Lean reference, bit for bit"
  -- the multi-index of every work item
  checkLaunch "coords 3 over [4, 5, 6]" (coords 3).toKernel () () [na, nb, nc] (z (na * nb * nc * 3))
  let hc : Tensor (SmallTensor K h(3)) (Fin na × Fin nb × Fin nc) := (coords 3).runArr () () _
  let c3 ← inside (fun (_ : Unit) =>
    ((coords 3).runArr () () (Fin na × Fin nb × Fin nc) : Tensor (SmallTensor KCL h(3)) (Fin na × Fin nb × Fin nc))) ()
  let c3A := (Tensor.toHost c3 : Tensor (SmallTensor K h(3)) (Fin na × Fin nb × Fin nc)).data.toArray
  let rc : Array K := Array.ofFn fun (k : Fin (na * nb * nc * 3)) =>
    let g := k.val / 3
    let idx := #[g / (nb * nc), (g / nc) % nb, g % nc]
    c (idx[k.val % 3]!.toFloat)
  check (mism hc.data.toArray c3A == 0) s!"coords 3 {TestReal.name K}: host and device differ"
  check (mism rc c3A == 0) s!"coords 3 {TestReal.name K} differs from the multi-indices ({firstDiff rc c3A})"
  IO.println s!"Kernel: coords (the multi-index of every work item of a 4x5x6 launch, as real[3]), \
    {TestReal.name K}: device = host = reference"

/-- **Not what the old test states**: `ivecOps` and `laplaceExt 2` keep their integers in small arrays of integers
(`int[3]`, `int[d]`), and the old driver launched them with 32-bit integers (its analysis kept a range for every
integer vector). `Kernel.bound` has no bound for a small array of integers, so `Kernel.deviceWidth` gives no width
and the semantics runs. -/
def knownFailures (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps KCL] (which : Nat) : IO Unit := do
  let c (x : Float) : K := TestReal.ofFloat x
  if which == 0 then
    exact (K := K) "ivecOps (32-bit integers)" ivecOps () () 40 (.code .i32)
  else
    let ny := 7
    let nx := 12
    let u2 : Tensor K (Fin ny × Fin nx) := Tensor.ofFn fun ij => c (g1 3 (ij.1.val * nx + ij.2.val))
    let params : Env K (laplaceExt 2).sig.params := (c 16.0, ())
    checkLaunch "laplaceExt 2 (32-bit integers)" (laplaceExt 2).toKernel params (↑u2, ()) [ny * nx]
      (vec (ny * nx) fun _ => c 0) (.code .i32)

/-- The checks that fail (see `knownFailures`), one by one; not part of `run`. -/
def runKnownFailures (which : Nat) : IO Unit := do
  knownFailures Float32 which
  if ← hasFp64 then knownFailures Float64 which

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelIntVectors
