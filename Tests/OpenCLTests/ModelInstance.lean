/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.Scalar64

/-!
# The scalar models of the device scalars (`NumLeanOpenCL/Data/Model.lean`)

**At compile time.** `RealModelOps (CL Float32) _` and `RealModelOps (CL Float64) _` are found, and their parents
are the standalone instances of the library (`rfl`). That a search for a parent still selects the standalone
instance is checked by `Tests/OpenCLTests/RingInstance.lean`, which imports the models with `NumLeanOpenCL`.

**At run time.** One program written against `[RealModelOps R Rs]`, a few steps of the power iteration and the
Rayleigh quotient, runs on the host at `Float32` and on the device at `CL Float32` (and at `Float64` and
`CL Float64` when the device has double precision). The device sums in a tree and the host sequentially, so the
results are compared with a tolerance and not bit for bit.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)

namespace OpenCLTests.ModelInstance

example : RealModelOps (CL Float32) (CLBuffer Float32) := inferInstance
example : RealModelOps (CL Float64) (CLBuffer Float64) := inferInstance

-- the parents of the models are the standalone instances
example : (RealModelOps.toTensorRingOps : TensorRingOps (CLBuffer Float32) CLFloat32) =
    KernelLang.instTensorRingOpsCLFloat32 := rfl
example : (RealModelOps.toTensorRingOps : TensorRingOps (CLBuffer Float64) CLFloat64) =
    KernelLang.instTensorRingOpsCLFloat64 := rfl
example : (RealModelOps.toTensorKernelOps : TensorKernelOps (CLBuffer Float32) CLFloat32) =
    instTensorKernelOpsCLFloat32 := rfl
example : (RealModelOps.toTensorKernelOps : TensorKernelOps (CLBuffer Float64) CLFloat64) =
    instTensorKernelOpsCLFloat64 := rfl

section Generic

variable {R Rs : Type} [RealModelOps R Rs]

/-- `k` steps of the power iteration `x ↦ A x / ‖A x‖`, then the Rayleigh quotient `⟪x, A x⟫` of the last
iterate. Written once, for any scalar model. -/
def powerIteration {n : Nat} (A : R^[n, n]) (x : R^[n]) : Nat → R^[n] × R
  | 0 => (x, inner R x (A *ᵥ x))
  | k + 1 =>
    let y := A *ᵥ x
    powerIteration A ((RNorm.rnorm y)⁻¹ • y) k

end Generic

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"ModelInstance: {msg}")

/-- A symmetric matrix with a dominant eigenvalue, and a start vector. -/
def entry (n : Nat) (i j : Fin n) : Float :=
  (if i == j then 2.0 + i.val.toFloat / n.toFloat else 0) + 1.0 / (1.0 + (i.val.toFloat - j.val.toFloat).abs)

def start (n : Nat) (i : Fin n) : Float := 1.0 + 0.25 * Float.cos i.val.toFloat

/-- `max_i |a[i] - b[i]|` -/
def maxDiff {n : Nat} (a b : Fin n → Float) : Float :=
  (List.finRange n).foldl (fun m i => max m (a i - b i).abs) 0

def run32 (n steps : Nat) : IO Unit := do
  let A : Float32^[n, n] := Tensor.ofFn fun ij => (entry n ij.1 ij.2).toFloat32
  let x : Float32^[n] := Tensor.ofFn fun i => (start n i).toFloat32
  let (xH, lamH) := powerIteration A x steps
  let Ad : (CL Float32)^[n, n] := Tensor.ofHost A
  let xd : (CL Float32)^[n] := Tensor.ofHost x
  let (xD, lamD) ← inside (fun (p : (CL Float32)^[n, n] × (CL Float32)^[n]) => powerIteration p.1 p.2 steps) (Ad, xd)
  let xD : Float32^[n] := Tensor.toHost xD
  let lamD : Float32 := OpenCLType.toHost lamD
  let dx := maxDiff (n := n) (fun i => xH[i].toFloat) (fun i => xD[i].toFloat)
  let dl := (lamH.toFloat - lamD.toFloat).abs
  IO.println s!"ModelInstance: Float32, n={n}, {steps} steps: lambda host {lamH} device {lamD}, |dlambda| = {dl}, max |dx| = {dx}"
  check (dx ≤ 1e-4) s!"Float32: the iterates differ by {dx}"
  check (dl ≤ 1e-4 * lamH.toFloat.abs) s!"Float32: the Rayleigh quotients differ by {dl}"

def run64 (n steps : Nat) : IO Unit := do
  let A : Float64^[n, n] := Tensor.ofFn fun ij => entry n ij.1 ij.2
  let x : Float64^[n] := Tensor.ofFn fun i => start n i
  let (xH, lamH) := powerIteration A x steps
  let Ad : (CL Float64)^[n, n] := Tensor.ofHost A
  let xd : (CL Float64)^[n] := Tensor.ofHost x
  let (xD, lamD) ← inside (fun (p : (CL Float64)^[n, n] × (CL Float64)^[n]) => powerIteration p.1 p.2 steps) (Ad, xd)
  let xD : Float64^[n] := Tensor.toHost xD
  let lamD : Float64 := OpenCLType.toHost lamD
  let dx := maxDiff (n := n) (fun i => xH[i]) (fun i => xD[i])
  let dl := (lamH - lamD).abs
  IO.println s!"ModelInstance: Float64, n={n}, {steps} steps: lambda host {lamH} device {lamD}, |dlambda| = {dl}, max |dx| = {dx}"
  check (dx ≤ 1e-12) s!"Float64: the iterates differ by {dx}"
  check (dl ≤ 1e-12 * lamH.abs) s!"Float64: the Rayleigh quotients differ by {dl}"

def run : IO Unit := do
  for n in [1, 7, 64, 300] do
    run32 n 20
  if ← OpenCLTests.Scalar64.deviceHasFp64 then
    for n in [1, 7, 64, 300] do
      run64 n 20
  else
    IO.println "ModelInstance: Float64 skipped (the device has no double precision)"
  IO.println "OpenCLTests.ModelInstance: ok"

end OpenCLTests.ModelInstance
