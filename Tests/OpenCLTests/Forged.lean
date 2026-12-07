/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelExamples
import OpenCLTests.Scalar

/-!
# The device against the inputs of NumLeanNativeFalse

The device tests of NumLeanNativeFalse (`Device/Launch.lean`, `Device/Printed.lean`, `Device/Scalar.lean`) against
which the device once computed something its theorems do not describe, now expected to agree or to be refused:

* **`device/int-buffer/elements-vs-storage`, `longer-than-storage`**: a buffer of integers is its storage
  (NumLean's `IntStore`): a storage of zeros is four zeros for the semantics too; one stored integer read at a
  million positions is zero beyond it (on the device with bounds tests, from a host buffer and from a device
  buffer, `AnyBuf.ofCLInt32`); integers that no compiled code reads (`HostInts.elems`) run the semantics.
* **`device/user-primitive`**: a primitive made by a user is not printed (`LibOp` is closed): the launch runs the
  semantics, whose value is the primitive's meaning.
* **`device/exp`, `CLFloat32/exp`, …**: the elementary functions of a device scalar give the same bits on a host
  and on a pending operand: by default the host's (`Float32.exp`, their logical body; a pending operand is read
  back), with `NUMLEAN_OPENCL_SCALAR_FN=device` the device's. A device kernel that calls them always runs the
  device's built-ins, so **by default it may differ from its semantics** (the scalar functions, the host's) in the
  last bit: the documented inconsistency (`NumLean.scalarFnOnDevice`), which a `native_decide` over such a kernel
  can exploit. The test reports how many values differ and fails only in the device mode, where the semantics is
  the device's built-in and must agree bit for bit.
* **`device/device-fn/literals`**: an elementary function of literals (`exp(0.7)`, …), which NVIDIA's OpenCL
  compiler folded when it built the kernel with other bits than the device computes at run time (20 of 48 values
  at `Float32`, 1 ulp): the printer passes such an argument through `k_opq` (a `volatile` local). In the device
  mode the launch gives the bits of its semantics (the scalar kernel); by default the differences from the host's
  functions are reported.
* **`ScalarFnDevice`** (`runDeviceMode`): the groups `Scalar*`, `DeviceSoftMax*` and `Forged` again, in a child process with
  `NUMLEAN_OPENCL_SCALAR_FN=device`.
* **`device/runtime-cannot-start`**: a program whose runtime cannot start stops (exit code not `0`) instead of
  computing on with default values: the test runs this program again with a device selector that matches no
  device (the group `ForgedChild`) and reads its exit code and its output.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.Forged

/-- `out[i] = idx[i]`, as a real. -/
def readInts : ElemKernel .real := kernel% [idx : int] =>
  return real(idx[gid])

/-- `out[i] = x[idx[i]]`. -/
def gather : ElemKernel .real := kernel% [idx : int, x] =>
  return x[idx[gid]]

/-- `out[i] = exp(x[i]) + sin(x[i]) * cos(x[i]) + log(x[i] * x[i] + 1)`. -/
def elementary : ElemKernel .real := kernel% [x] =>
  return exp(x[gid]) + sin(x[gid]) * cos(x[gid]) + log(x[gid] * x[gid] + 1)

/-- Elementary functions of literals (NumLeanNativeFalse `device/device-fn/literals`): NVIDIA's OpenCL compiler
folded such calls when it built the kernel, with other bits than the device computes at run time; the printer
puts the argument of an elementary function that reads no memory behind `k_opq` (`C.Helper.opaque`). -/
def litFns : ElemKernel .real := kernel% [x] =>
  let k := gid % 12
  let mut r : real := x[gid]
  if k == 0 then r := exp(0.7)
  if k == 1 then r := exp(-87.3)
  if k == 2 then r := log(3.3)
  if k == 3 then r := log(1.0000001)
  if k == 4 then r := sin(10.1)
  if k == 5 then r := sin(100000.0)
  if k == 6 then r := cos(1.5707963)
  if k == 7 then r := cos(33.3)
  if k == 8 then r := tanh(0.55)
  if k == 9 then r := tanh(-9.2)
  if k == 10 then r := exp(10.5) * log(7.7)
  if k == 11 then r := sin(0.3) + cos(0.3)
  return r

/-- A primitive made by a user whose meaning is `1`. -/
def fakeOne : Prim [] .real where
  name := "fakeOne"
  spec := fun _ => 1

/-- `out[i] = fakeOne()`. -/
def callFake : ElemKernel .real :=
  { sig := { params := [], bufs := [.real] }, body := .ret (.call fakeOne (fun i => i.elim0)) }

/-- Integers for the semantics alone. -/
def elemsBuf (n : Nat) : AnyBuf Float32 .int :=
  .ints (.host (.elems n fun j => if j == 0 then 7 else 0)) [n] ⟨0, 7⟩
    (fun j => by
      show (0 : Int) ≤ (if j < n then (if j == 0 then 7 else 0) else 0) ∧
        (if j < n then (if j == 0 then 7 else 0) else 0) ≤ 7
      split <;> (try split) <;> decide)
    (by decide)

/-- The floats of the operands of the elementary functions. -/
def operands (n : Nat) : Array Float32 :=
  Array.ofFn fun (i : Fin n) => Float32.ofBits (0x3e000000 + (i.val.toUInt32 * 2654435761) % 0x01800000)

/-- The integer buffers and the user primitive. -/
def runInts : IO Unit := do
  let z4 : Tensor Int32 (Fin 4) := Tensor.ofFn fun _ => 0
  checkLaunch (K := Float32) "readInts, a storage of zeros" readInts.toKernel () (AnyBuf.ofInt32 z4, ())
    [4] (Tensor.ofFn fun (_ : Fin 4) => (0 : Float32))
  let one : Tensor Int32 (Fin 1) := Tensor.ofFn fun _ => 7
  let n := 1000000
  checkLaunch (K := Float32) "readInts, one integer read a million times" readInts.toKernel ()
    (AnyBuf.ofInt32 one, ()) [n] (Tensor.ofFn fun (_ : Fin n) => (0 : Float32))
  -- a device buffer of one integer, read a million times: its length is the buffer's
  let oneD : AnyBuf (CL Float32) .int := AnyBuf.ofCLInt32 (CLBuffer.ofBuffer one.data) [1]
  check (oneD.size == 1) s!"a device buffer of one integer has the size {oneD.size}"
  let outD := devRun readInts.toKernel () (oneD, ()) [n] (Tensor.ofHost (Tensor.ofFn fun (_ : Fin n) => (0 : Float32)))
  let out := (Tensor.toHost outD : Tensor Float32 (Fin n)).data.toArray
  check (out[0]! == 7 && (out.extract 1 n).all (· == 0))
    s!"a device buffer of one integer read a million times: {out.extract 0 4}"
  IO.println "Forged: a device buffer of one integer is one integer"
  -- integers that no compiled code reads: the semantics
  checkLaunch (K := Float32) "readInts, integers for the semantics" readInts.toKernel () (elemsBuf 1000, ())
    [1000] (Tensor.ofFn fun (_ : Fin 1000) => (0 : Float32)) (want := .semantics)
  checkLaunch (K := Float32) "gather, one stored index" gather.toKernel ()
    (AnyBuf.ofInt32 one, AnyBuf.ofTensor (Tensor.ofFn fun (i : Fin 64) => (i.val.toFloat32 + 1)), ())
    [64] (Tensor.ofFn fun (_ : Fin 64) => (0 : Float32))
  -- the user primitive: not printed, the semantics runs
  check (!callFake.toKernel.devPlan.issues.isEmpty) "the kernel with a user primitive has no issue"
  checkLaunch (K := Float32) "a user primitive" callFake.toKernel ()
    (AnyBuf.ofTensor (Tensor.ofFn fun (_ : Fin 4) => (0 : Float32)), ()) [4] (Tensor.ofFn fun (_ : Fin 4) => (0 : Float32))
    (want := .semantics)

/-- The values of `dev` that differ from `sem` in their bits: in the device mode a failure, by default (the scalar
functions are the host's) the documented inconsistency, reported. -/
def compareKernel (onDev : Bool) (what : String) {K : Type} [Inhabited K] (bits : K → UInt64) (dev sem : Array K) :
    IO Unit := do
  let bad := (List.range dev.size).filter fun i => bits dev[i]! != bits sem[i]!
  if onDev then
    check bad.isEmpty s!"{what}: {bad.length} of {dev.size} values differ from the semantics (the device's built-ins)"
    IO.println s!"Forged: {what}: the bits of its semantics (NUMLEAN_OPENCL_SCALAR_FN=device)"
  else
    IO.println s!"Forged: {what}: {bad.length} of {dev.size} values differ from the semantics (the host's functions): \
      the documented inconsistency of the device's elementary functions"

/-- The elementary functions of the device scalars, on a host and on a pending operand, and in a kernel. -/
def runElementary : IO Unit := do
  let onDev ← OpenCLTests.Scalar.fnOnDevice
  let xs := operands 512
  let fs : List (String × (CLFloat32 → CLFloat32) × (Float32 → Float32)) := [("exp", CLFloat32.exp, Float32.exp),
    ("log", CLFloat32.log, Float32.log), ("sin", CLFloat32.sin, Float32.sin), ("cos", CLFloat32.cos, Float32.cos),
    ("tan", CLFloat32.tan, Float32.tan), ("sinh", CLFloat32.sinh, Float32.sinh),
    ("cosh", CLFloat32.cosh, Float32.cosh), ("tanh", CLFloat32.tanh, Float32.tanh),
    ("asin", CLFloat32.asin, Float32.asin), ("acos", CLFloat32.acos, Float32.acos),
    ("atan", CLFloat32.atan, Float32.atan)]
  for (name, f, h) in fs do
    let mut bad := 0
    let mut notHost := 0
    for x in xs do
      let host := f (CLFloat32.toDevice x)
      -- a pending operand: the result of a device operation
      let pending := f (CLFloat32.add (CLFloat32.toDevice x) (CLFloat32.toDevice 0))
      if (CLFloat32.toHost host).toBits != (CLFloat32.toHost pending).toBits then bad := bad + 1
      if (CLFloat32.toHost host).toBits != (h x).toBits then notHost := notHost + 1
    check (bad == 0) s!"CLFloat32.{name}: {bad} of {xs.size} operands give other bits on a host and on a pending operand"
    unless onDev do
      check (notHost == 0) s!"CLFloat32.{name}: {notHost} of {xs.size} operands give other bits than Float32.{name}"
  IO.println s!"Forged: the elementary functions of the device scalars are one function ({fs.length} functions, \
    {xs.size} operands, {if onDev then "the device's" else "the host's"})"
  -- a kernel that calls them: the device's built-ins
  let n := 256
  let x : Tensor Float32 (Fin n) := Tensor.ofFn fun i => xs[i.val]!
  let insD : Ins (CL Float32) [.real] := (AnyBuf.ofTensor (Tensor.ofHost x), ())
  let init : Tensor (CL Float32) (Fin n) := Tensor.ofHost (Tensor.ofFn fun (_ : Fin n) => (0 : Float32))
  let dev := (Tensor.toHost (devRun elementary.toKernel () insD [n] init) : Tensor Float32 (Fin n)).data.toArray
  let sem := (Tensor.toHost (elementary.toKernel.evalTensor () insD [n] init) : Tensor Float32 (Fin n)).data.toArray
  compareKernel onDev "a kernel with exp, sin, cos, log" (fun v : Float32 => v.toBits.toUInt64) dev sem
  -- elementary functions of literals: the device compiler must not fold them
  let m := 48
  let z32 : Tensor (CL Float32) (Fin m) := Tensor.ofHost (Tensor.ofFn fun (_ : Fin m) => (0 : Float32))
  let ins32 : Ins (CL Float32) [.real] := (AnyBuf.ofTensor z32, ())
  let dev32 := (Tensor.toHost (devRun litFns.toKernel () ins32 [m] z32) : Tensor Float32 (Fin m)).data.toArray
  let sem32 := (Tensor.toHost (litFns.toKernel.evalTensor () ins32 [m] z32) : Tensor Float32 (Fin m)).data.toArray
  compareKernel onDev "elementary functions of literals in a kernel, Float32" (fun v : Float32 => v.toBits.toUInt64)
    dev32 sem32
  if ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1 then
    let z64 : Tensor (CL Float64) (Fin m) := Tensor.ofHost (Tensor.ofFn fun (_ : Fin m) => (0 : Float64))
    let ins64 : Ins (CL Float64) [.real] := (AnyBuf.ofTensor z64, ())
    let dev64 := (Tensor.toHost (devRun litFns.toKernel () ins64 [m] z64) : Tensor Float64 (Fin m)).data.toArray
    let sem64 := (Tensor.toHost (litFns.toKernel.evalTensor () ins64 [m] z64) : Tensor Float64 (Fin m)).data.toArray
    compareKernel onDev "elementary functions of literals in a kernel, Float64" (fun v : Float64 => v.toBits) dev64
      sem64

/-- The groups `Scalar*`, `DeviceSoftMax*` and `Forged` again in a child process with `NUMLEAN_OPENCL_SCALAR_FN=device`: the
elementary functions of the device scalars on the device. Nothing in that mode itself. -/
def runDeviceMode : IO Unit := do
  if ← OpenCLTests.Scalar.fnOnDevice then return
  for only in ["Scalar*", "DeviceSoftMax*", "Forged"] do
    let out ← IO.Process.output {
      cmd := (← IO.appPath).toString
      env := #[("NUMLEAN_OPENCL_SCALAR_FN", some "device"), ("NUMLEAN_TEST_ONLY", some only)] }
    for l in out.stdout.splitOn "\n" do
      if l.startsWith "Forged:" then IO.println s!"  (device mode) {l}"
    check (out.exitCode == 0)
      s!"NUMLEAN_OPENCL_SCALAR_FN=device NUMLEAN_TEST_ONLY={only}: exit code {out.exitCode}\n{out.stderr}"
    IO.println s!"Forged: NUMLEAN_OPENCL_SCALAR_FN=device NUMLEAN_TEST_ONLY={only}: ok"

/-- The child: a copy on a runtime that cannot start. It must not print its result. -/
def child : IO Unit := do
  if (← IO.getEnv "NUMLEAN_TEST_FORGED_CHILD").isNone then return
  let x : Tensor Float32 (Fin 4) := Tensor.ofFn fun i => i.val.toFloat32 + 1
  let y : Tensor Float32 (Fin 4) := Tensor.toHost (Tensor.ofHost x : Tensor (CL Float32) (Fin 4))
  IO.println s!"computed on: {y.data.toArray}"

/-- A runtime that cannot start stops the program. -/
def runNoRuntime : IO Unit := do
  let out ← IO.Process.output {
    cmd := (← IO.appPath).toString
    env := #[("NUMLEAN_OPENCL_DEVICE", some "no-such-device-for-the-test"), ("NUMLEAN_TEST_ONLY", some "ForgedChild"),
      ("NUMLEAN_TEST_FORGED_CHILD", some "1")] }
  check (out.exitCode != 0 && (out.stdout.splitOn "computed on").length ≤ 1)
    s!"a runtime that cannot start: exit code {out.exitCode}, output {out.stdout}"
  IO.println s!"Forged: a runtime that cannot start stops the program (exit code {out.exitCode})"

/-- The tests. -/
def run : IO Unit := do
  runInts
  runElementary
  runNoRuntime

end OpenCLTests.Forged

