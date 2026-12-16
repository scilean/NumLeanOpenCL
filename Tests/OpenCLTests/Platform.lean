/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer

/-!
# The platform of the device scalars: `HasPlatform (CL Float32)`, `HasPlatform (CL Float64)` are `gpu`

Checked when this module is built:

* `Platform.select (CL Float32) a b = b` and the same at `CL Float64`, by `rfl`; at `Float32` the `cpu` branch;
* instance search finds `HasPlatform (CL Float32)` and `HasPlatform (CL Float64)`, and none at the complex device
  scalars (complex code selects by its real scalar);
* `KernelOps (CL Float32)`, `KernelOps (CL Float64)` are this library's launches, not NumLean's host JIT
  (`Host.Jit.instKernelOpsHost`, priority 100), which the host floats now get.

At run time (group `Platform`): `maxSel`, generic in the scalar, takes the device kernel `Tensor.maxEntry` in its
`gpu` branch and a host loop over the entries in its `cpu` branch. At `CL Float32` it launches on the device, at
`Float32` it does not touch the device, and the two give the same bits (the maximum is the left fold on both).
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)

namespace OpenCLTests.Platform

example : Platform.select (CL Float32) (1 : Nat) 2 = 2 := rfl
example : Platform.select (CL Float64) (1 : Nat) 2 = 2 := rfl
example : Platform.select Float32 (1 : Nat) 2 = 1 := rfl

/-- info: CLFloat32.instHasPlatform -/
#guard_msgs in #synth HasPlatform (CL Float32)

/-- info: CLFloat64.instHasPlatform -/
#guard_msgs in #synth HasPlatform (CL Float64)

/-- error: failed to synthesize
  HasPlatform (CL Complex32)

Hint: Additional diagnostic information may be available using the `set_option diagnostics true` command. -/
#guard_msgs in #synth HasPlatform (CL Complex32)

/-- info: KernelLang.instKernelOpsCLFloat32 -/
#guard_msgs in #synth KernelLang.KernelOps (CL Float32)

/-- info: KernelLang.instKernelOpsCLFloat64 -/
#guard_msgs in #synth KernelLang.KernelOps (CL Float64)

-- a host scalar finds the backend through its model: it is the host's
/-- info: RealModelOps.toKernelOps -/
#guard_msgs in #synth KernelLang.KernelOps Float32
example : (inferInstance : KernelLang.KernelOps Float32) = KernelLang.Host.Jit.instKernelOpsHost := rfl

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.Platform: {msg}")

/-- The maximum of a vector, selected by the platform of the scalar: on a device the kernel map of
`Tensor.maxEntry`, on the host a loop over the entries. -/
def maxSel {R Rs : Type} [ROps R] [ArrayType Rs R] [HasDefaultFlatRepr R Rs]
    {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [KernelLang.KernelOps R] [HasPlatform R] {n : Nat} (x : R^[n + 1]) : R :=
  Platform.select R
    (cpu := Fin.foldl n (fun acc (i : Fin n) => ROps.max acc x[i.succ]) x[(0 : Fin (n + 1))])
    (gpu := Tensor.maxEntry x)

def run : IO Unit := do
  for m in [0, 30, 4096, 100000] do
    let xH : Float32^[m + 1] := Tensor.ofFn fun i => (((i.val * 7919) % 1013 : Nat).toFloat32 - 500) / 7
    let xD : (CL Float32)^[m + 1] ← inside Tensor.ofHost xH
    let (rD, dD) ← OpenCL.withCounters (inside maxSel xD)
    let (rH, dH) ← OpenCL.withCounters (inside maxSel xH)
    let vD : Float32 ← inside (fun r => (OpenCLType.toHost r : Float32)) rD
    check (dD.kernelLaunches > 0 && dD.hostSyncs == 0) s!"n={m + 1}: CL Float32 took the cpu branch ({repr dD})"
    check (dH == {}) s!"n={m + 1}: Float32 touched the device ({repr dH})"
    check (vD.toBits == rH.toBits) s!"n={m + 1}: device {vD}, host {rH}"
    IO.println s!"Platform: maxSel n={m + 1}: CL Float32 gpu branch ({dD.kernelLaunches} launches), Float32 cpu branch, same bits ({rH})"
  IO.println "OpenCLTests.Platform: ok"

end OpenCLTests.Platform
