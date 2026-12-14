/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.Runtime
import OpenCLTests.CLBuffer
import OpenCLTests.CLBufferMatrix
import OpenCLTests.Scalar
import OpenCLTests.ScalarOps
import OpenCLTests.ScalarAlgebra
import OpenCLTests.ScalarComplex
import OpenCLTests.ScalarPow
import OpenCLTests.ScalarPhase
import OpenCLTests.ScalarElem
import OpenCLTests.Scalar64
import OpenCLTests.TensorArrayType
import OpenCLTests.TensorTransfer
import OpenCLTests.TensorNested
import OpenCLTests.TensorTypeKernels
import OpenCLTests.TensorTypeInstance
import OpenCLTests.TensorTypeMatrix
import OpenCLTests.TensorTypeCounts
import OpenCLTests.TensorTypeLanguage
import OpenCLTests.ReduceSpec
import OpenCLTests.OrderedTreeSpec
import OpenCLTests.DeviceMaxEntry
import OpenCLTests.DeviceSoftMax
import OpenCLTests.DeviceSoftMax64
import OpenCLTests.CLLookup
import OpenCLTests.FMA
import OpenCLTests.Transfer
import OpenCLTests.KernelMap
import OpenCLTests.Launch
import OpenCLTests.RingElementwise
import OpenCLTests.RingReduce
import OpenCLTests.RingGemv
import OpenCLTests.RingGemm
import OpenCLTests.RingScatter
import OpenCLTests.RingInstance
import OpenCLTests.RingMatrix
import OpenCLTests.EndToEnd
import OpenCLTests.EndToEndMatrix
import OpenCLTests.Profiling
import OpenCLTests.KernelCodegen
import OpenCLTests.KernelExamples
import OpenCLTests.KernelVectors
import OpenCLTests.KernelMatrices
import OpenCLTests.KernelFunctions
import OpenCLTests.KernelUnsigned
import OpenCLTests.KernelIntVectors
import OpenCLTests.KernelComplex
import OpenCLTests.KernelWorkGroups
import OpenCLTests.KernelMultiOut
import OpenCLTests.KernelInPlace
import OpenCLTests.KernelIntBuffers
import OpenCLTests.KernelPDE
import OpenCLTests.KernelSolver
import OpenCLTests.KernelReduce
import OpenCLTests.KernelGemm
import OpenCLTests.KernelGemv
import OpenCLTests.KernelBlas
import OpenCLTests.KernelRing
import OpenCLTests.KernelUpdate
import OpenCLTests.KernelStores
import OpenCLTests.KernelOpsRank
import OpenCLTests.KernelRelations
import OpenCLTests.KernelFresh
import OpenCLTests.KernelCx
import OpenCLTests.RingGenerated
import OpenCLTests.Audit
import OpenCLTests.Forged
import OpenCLTests.TuningBuilt
import OpenCLTests.SemanticsStop
import OpenCLTests.Concurrent
import OpenCLTests.Platform
import OpenCLTests.ModelInstance

open NumLean

/-- **The groups that run the reference semantics on purpose** (a launch without generated code, which stops a
program unless `NUMLEAN_ALLOW_SEMANTICS=1`, NumLean's `Kernel/Run/Semantics.lean`): each runs in a child process
(this program with `NUMLEAN_TEST_ONLY=<group>`) with the opt-in. -/
def semanticsGroups : List String :=
  ["EndToEnd", "Forged", "ScalarFnDevice", "KernelCodegen", "KernelExamples", "KernelFunctions", "KernelIntBuffers",
    "KernelGemv", "KernelStores"]

/-- Runs one test group; a failure is reported and gives a non-zero exit code. With the environment
variable `NUMLEAN_TEST_ONLY=<group>` (e.g. `NUMLEAN_TEST_ONLY=RingMatrix lake test`) only that group
runs, for development; `NUMLEAN_TEST_ONLY=<prefix>*` (e.g. `Kernel*`) runs the groups whose name starts with the
prefix. -/
def runGroup (name : String) (act : IO Unit) : IO Bool := do
  if let some only ← IO.getEnv "NUMLEAN_TEST_ONLY" then
    let hit := if only.endsWith "*" then name.startsWith (only.dropEnd 1).toString else only == name
    if !hit then return true
  if semanticsGroups.contains name && (← IO.getEnv "NUMLEAN_TEST_SEMANTICS_CHILD").isNone then
    let app ← IO.appPath
    let env := #[("NUMLEAN_TEST_ONLY", some name), ("NUMLEAN_ALLOW_SEMANTICS", some "1"),
      ("NUMLEAN_TEST_SEMANTICS_CHILD", some "1")]
    let out ← IO.Process.output { cmd := app.toString, env := env }
    IO.print out.stdout
    IO.eprint out.stderr
    unless out.exitCode == 0 do
      IO.eprintln s!"FAILED {name}: in a child process with NUMLEAN_ALLOW_SEMANTICS=1, exit code {out.exitCode}"
      return false
    return true
  try
    act
    return true
  catch e =>
    IO.eprintln s!"FAILED {name}: {e}"
    return false

def main (args : List String) : IO UInt32 := do
  -- Child process of the device-selection tests (`Tests/OpenCLTests/Runtime.lean`).
  if args == ["--init"] then return (← OpenCLTests.Runtime.initChild)
  -- Child process of the queue-profiling test (`Tests/OpenCLTests/Profiling.lean`).
  if args == ["--profile"] then return (← OpenCLTests.Profiling.profileChild)
  -- Child process of the FMA test (`Tests/OpenCLTests/FMA.lean`).
  if args == ["--fma"] then return (← OpenCLTests.FMA.fmaChild)
  -- Child process of the transfer-queue test (`Tests/OpenCLTests/Transfer.lean`).
  if args == ["--xfer"] then return (← OpenCLTests.Transfer.xferChild)
  -- Child process of the concurrency test (`Tests/OpenCLTests/Concurrent.lean`).
  if args == ["--initrace"] then return (← OpenCLTests.Concurrent.initRaceChild)
  let names ← OpenCL.deviceNames
  IO.println s!"OpenCL devices: {names}"
  if names.isEmpty then
    IO.eprintln "no OpenCL device found"
    return 1
  -- NumLean links and runs on the host.
  let x : Float32^[3] := 1
  IO.println s!"host tensor: {x}"
  let ok₁ ← runGroup "Runtime" OpenCLTests.Runtime.run
  let ok₂ ← runGroup "CLBuffer" OpenCLTests.CLBuffer.run
  let ok₃ ← runGroup "CLBufferMatrix" OpenCLTests.CLBufferMatrix.run
  let ok₄ ← runGroup "Scalar" OpenCLTests.Scalar.run
  let ok₅ ← runGroup "ScalarOps" OpenCLTests.ScalarOps.run
  let ok₆ ← runGroup "ScalarAlgebra" OpenCLTests.ScalarAlgebra.run
  let ok₇ ← runGroup "ScalarComplex" OpenCLTests.ScalarComplex.run
  let okPow ← runGroup "ScalarPow" OpenCLTests.ScalarPow.run
  let ok₈ ← runGroup "ScalarPhase" OpenCLTests.ScalarPhase.run
  let ok₉ ← runGroup "ScalarElem" OpenCLTests.ScalarElem.run
  let ok₃₂ ← runGroup "Scalar64" OpenCLTests.Scalar64.run
  let ok₁₀ ← runGroup "TensorArrayType" OpenCLTests.TensorArrayType.run
  let ok₁₁ ← runGroup "TensorTransfer" OpenCLTests.TensorTransfer.run
  let ok₁₂ ← runGroup "TensorNested" OpenCLTests.TensorNested.run
  let ok₁₃ ← runGroup "TensorTypeKernels" OpenCLTests.TensorTypeKernels.run
  let ok₁₄ ← runGroup "TensorTypeInstance" OpenCLTests.TensorTypeInstance.run
  let ok₁₅ ← runGroup "TensorTypeMatrix" OpenCLTests.TensorTypeMatrix.run
  let ok₁₆ ← runGroup "TensorTypeCounts" OpenCLTests.TensorTypeCounts.run
  let ok₄₁ ← runGroup "TensorTypeLanguage" OpenCLTests.TensorTypeLanguage.run
  let ok₁₇ ← runGroup "ReduceSpec" OpenCLTests.ReduceSpec.run
  let ok₂₉ ← runGroup "OrderedTreeSpec" OpenCLTests.OrderedTreeSpec.run
  let ok₁₈ ← runGroup "RingElementwise" OpenCLTests.RingElementwise.run
  let ok₁₉ ← runGroup "RingReduce" OpenCLTests.RingReduce.run
  let ok₂₀ ← runGroup "RingGemv" OpenCLTests.RingGemv.run
  let ok₂₁ ← runGroup "RingGemm" OpenCLTests.RingGemm.run
  let ok₂₂ ← runGroup "RingScatter" OpenCLTests.RingScatter.run
  let ok₂₃ ← runGroup "RingInstance" OpenCLTests.RingInstance.run
  let ok₂₄ ← runGroup "RingMatrix" OpenCLTests.RingMatrix.run
  let ok₂₅ ← runGroup "EndToEnd" OpenCLTests.EndToEnd.run
  let ok₂₆ ← runGroup "EndToEndMatrix" OpenCLTests.EndToEndMatrix.run
  let ok₂₇ ← runGroup "Profiling" OpenCLTests.Profiling.run
  let ok₃₀ ← runGroup "DeviceMaxEntry" OpenCLTests.DeviceMaxEntry.run
  let ok₃₁ ← runGroup "DeviceSoftMax" OpenCLTests.DeviceSoftMax.run
  let ok₃₃ ← runGroup "DeviceSoftMax64" OpenCLTests.DeviceSoftMax64.run
  let ok₃₄ ← runGroup "CLLookup" OpenCLTests.CLLookup.run
  let ok₃₅ ← runGroup "FMA" OpenCLTests.FMA.run
  let ok₃₆ ← runGroup "Transfer" OpenCLTests.Transfer.run
  let ok₃₇ ← runGroup "KernelMap" OpenCLTests.KernelMap.run
  let ok₃₈ ← runGroup "Launch" OpenCLTests.Launch.run
  let ok₄₂ ← runGroup "Concurrent" OpenCLTests.Concurrent.run
  let ok₄₃ ← runGroup "Platform" OpenCLTests.Platform.run
  let okModel ← runGroup "ModelInstance" OpenCLTests.ModelInstance.run
  -- the kernel language on the device (`NumLeanOpenCL/Kernel/`)
  let kernelGroups : List (String × IO Unit) := [
    ("KernelCodegen", do OpenCLTests.KernelCodegen.run),
    ("KernelExamples", do OpenCLTests.KernelExamples.run; OpenCLTests.KernelExamples.runKnownFailures),
    ("KernelVectors", do OpenCLTests.KernelVectors.run),
    ("KernelMatrices", do OpenCLTests.KernelMatrices.run),
    ("KernelFunctions", do OpenCLTests.KernelFunctions.run; OpenCLTests.KernelFunctions.runKnownFailures),
    ("KernelUnsigned", do OpenCLTests.KernelUnsigned.run),
    ("KernelIntVectors", do
      OpenCLTests.KernelIntVectors.run
      OpenCLTests.KernelIntVectors.runKnownFailures 0
      OpenCLTests.KernelIntVectors.runKnownFailures 1),
    ("KernelComplex", do OpenCLTests.KernelComplex.run),
    ("KernelWorkGroups", do OpenCLTests.KernelWorkGroups.run),
    ("KernelMultiOut", do OpenCLTests.KernelMultiOut.run; OpenCLTests.KernelMultiOut.runStrict),
    ("KernelInPlace", do OpenCLTests.KernelInPlace.run; OpenCLTests.KernelInPlace.runStrict),
    ("KernelIntBuffers", do OpenCLTests.KernelIntBuffers.run; OpenCLTests.KernelIntBuffers.reportKnownFailures),
    ("KernelPDE", do OpenCLTests.KernelPDE.run),
    ("KernelSolver", do OpenCLTests.KernelSolver.run),
    ("KernelReduce", do OpenCLTests.KernelReduce.run; OpenCLTests.KernelReduce.runStrict),
    ("KernelGemm", do OpenCLTests.KernelGemm.run; OpenCLTests.KernelGemm.runStrict),
    ("KernelGemv", do OpenCLTests.KernelGemv.run),
    ("KernelBlas", do OpenCLTests.KernelBlas.run),
    ("KernelRing", do OpenCLTests.KernelRing.run),
    ("KernelUpdate", do OpenCLTests.KernelUpdate.run),
    ("KernelStores", do OpenCLTests.KernelStores.run; OpenCLTests.KernelStores.runStrict),
    ("KernelOpsRank", do OpenCLTests.KernelOpsRank.run; OpenCLTests.KernelOpsRank.runStrict),
    ("KernelRelations", do OpenCLTests.KernelRelations.run),
    ("KernelFresh", do OpenCLTests.KernelFresh.run),
    ("KernelCx", do OpenCLTests.KernelCx.run),
    ("RingGenerated", do OpenCLTests.RingGenerated.run)]
  let mut okK := true
  for (name, act) in kernelGroups do
    okK := (← runGroup name act) && okK
  let ok₂₈ ← runGroup "Audit" OpenCLTests.Audit.run
  let ok₃₉ ← runGroup "ForgedChild" OpenCLTests.Forged.child
  let ok₄₀ ← runGroup "Forged" OpenCLTests.Forged.run
  -- the scalar groups and `Forged` with `NUMLEAN_OPENCL_SCALAR_FN=device`, in a child process
  let okFnDev ← runGroup "ScalarFnDevice" OpenCLTests.Forged.runDeviceMode
  let okTune ← runGroup "TuningBuilt" OpenCLTests.TuningBuilt.run
  -- every reason of a fall-back to the semantics stops a child process without the opt-in
  let okStop ← runGroup "SemanticsStop" OpenCLTests.SemanticsStop.run
  return if okK && ok₁ && ok₂ && ok₃ && ok₄ && ok₅ && ok₆ && ok₇ && ok₈ && ok₉ && ok₁₀ && ok₁₁ && ok₁₂ && ok₁₃ && ok₁₄ && ok₁₅ && ok₁₆ && ok₁₇ && ok₁₈ && ok₁₉ && ok₂₀ && ok₂₁ && ok₂₂ && ok₂₃ && ok₂₄ && ok₂₅ && ok₂₆ && ok₂₇ && ok₂₈ && ok₂₉ && ok₃₀ && ok₃₁ && ok₃₂ && ok₃₃ && ok₃₄ && ok₃₅ && ok₃₆ && ok₃₇ && ok₃₈ && ok₃₉ && ok₄₀ && ok₄₁ && ok₄₂ && ok₄₃ && okModel && okPow && okFnDev && okTune && okStop then 0 else 1
