/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import NumLeanOpenCL.Unsafe.Launch

/-!
# The runtime from many tasks at once

`run` starts `N = 8` tasks on dedicated threads, releases them together, and has each launch device work; every
result is compared **bit for bit** with the same computation run sequentially afterwards (the device kernels are
deterministic). Each case runs twice (the second time every kernel exists):

* `maps`: seven map call sites of this module, never launched before: their first launches (program builds, the
  program cache) race; fresh inputs.
* `mapsShared`: the same maps on one shared tensor (read by every task, never written).
* `kargs`: one kernel object (`cl_kernel`, one call site) launched by every task with other sizes and another
  parameter: the map `d0`, a zip, and the text kernel `saxpy` of `CLBuffer.launchRaw` (the per-kernel launch lock).
* `ring`, `ringShared`, `gemm`: `a • x + y`, `inner`, `x - a • y`, `matMul`, `matVecMul`.
* `pending`: one pending scalar (the result of a device reduction, never read before the tasks) consumed by every
  task: as a kernel argument, through scalar kernels, and read back.
* `pendingOwn`: a pending scalar of the task, consumed in place by scalar kernels and a map.
* `inplace`, `inplaceShared`: an accumulator updated in place 20 times, from a tensor of the task or from a shared
  one (its first update copies it: Lean's rule for a shared object; the shared tensor is unchanged).
* `pool`: uploads and downloads of every size class, the large ones through the pinned staging, while another task
  empties the buffer pool in a loop (`OpenCL.trimBufferPool`).
* `cplxShared`: a complex map on a shared complex tensor.

`latencyUnderBuilds`: a task launches scalar kernels on a pending scalar while four other tasks build new programs
(kernel texts made unique per run, so no driver cache serves them); the longest launch must stay below half of the
time of one build. A launch never waits for a build of another program (`c/numleanopencl_programs.c`): before, the
builds held the lock of the program cache, and a launch waited for them (with 16 tasks building kernel maps: on
PoCL 220 ms, on an RTX 5070 Ti 150 ms; now 0.07 ms and 9 ms). The bound is checked where the driver itself does not
hold enqueues back during builds (PoCL; not the NVIDIA driver, which serialises builds and stalls enqueues during
parts of them: there it is reported).

`initRace` (in a child process, `--initrace`): `OpenCL.enableProfiling` while another task initialises OpenCL. It
either fails or profiling is on: it never returns success with the request lost.
-/

open NumLean NumLean.Tensor

namespace OpenCLTests.Concurrent

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.Concurrent: {msg}")

def f32 (i : Nat) : Float32 := (Float32.ofNat ((i * 7919 + 13) % 4001) - 2000.0) * 0.002
def hdat (n seed : Nat) : Float32^[n] := Tensor.ofFn fun i => f32 (i.val + seed)
def hmat (m n seed : Nat) : Float32^[m, n] := Tensor.ofFn fun ij => f32 (ij.1.val * 31 + ij.2.val * 17 + seed) * 0.1
def hcpx (n seed : Nat) : Complex32^[n] := Tensor.ofFn fun i => ⟨f32 (i.val + seed), f32 (i.val + seed + 7)⟩

@[noinline] def up {n : Nat} (h : Float32^[n]) : (CL Float32)^[n] := Tensor.ofHost h
@[noinline] def upM {m n : Nat} (h : Float32^[m, n]) : (CL Float32)^[m, n] := Tensor.ofHost h
@[noinline] def upC {n : Nat} (h : Complex32^[n]) : (CL Complex32)^[n] := Tensor.ofHost h

/-- Hashes of the bits (one read back each). -/
@[noinline] def hv {n : Nat} (d : (CL Float32)^[n]) : UInt64 :=
  let h : Float32^[n] := Tensor.toHost d
  h.data.toArray.foldl (fun a v => mixHash a v.toBits.toUInt64) 7
@[noinline] def hM {m n : Nat} (d : (CL Float32)^[m, n]) : UInt64 :=
  let h : Float32^[m, n] := Tensor.toHost d
  h.data.toArray.foldl (fun a v => mixHash a v.toBits.toUInt64) 7
@[noinline] def hC {n : Nat} (d : (CL Complex32)^[n]) : UInt64 :=
  let h : Complex32^[n] := Tensor.toHost d
  h.data.toArray.foldl (fun a v => mixHash (mixHash a v.re.toBits.toUInt64) v.im.toBits.toUInt64) 7
@[noinline] def hs (s : CL Float32) : UInt64 := (OpenCLType.toHost s : Float32).toBits.toUInt64
@[noinline] def hb (b : CLBuffer Float32) : UInt64 :=
  b.toBuffer.toArray.foldl (fun a v => mixHash a v.toBits.toUInt64) 7

/-! Map call sites of this module (one kernel each). -/
def d0 {n : Nat} (c : CL Float32) (x : (CL Float32)^[n]) : (CL Float32)^[n] := x.map fun v => (v * 3 + 1) / 2 - v * c
def d1 {n : Nat} (x : (CL Float32)^[n]) : (CL Float32)^[n] := x.map fun v => v * v + 0.5
def d2 {n : Nat} (x : (CL Float32)^[n]) : (CL Float32)^[n] := x.map fun v => v / (v * v + 1)
def d3 {n : Nat} (x : (CL Float32)^[n]) : (CL Float32)^[n] := x.map fun v => ROps.max v 0.25 - v * 2
def d4 {n : Nat} (x : (CL Float32)^[n]) : (CL Float32)^[n] := x.map fun v => ROps.min v (-0.25) + v * 3
def d5 {n : Nat} (x : (CL Float32)^[n]) : (CL Float32)^[n] := x.map fun v => (v + 2) * (v - 3)
def d6 {n : Nat} (x : (CL Float32)^[n]) : (CL Float32)^[n] := x.map fun v => ROps.abs v * 0.75 + 1
def d7 {n : Nat} (x : (CL Float32)^[n]) : (CL Float32)^[n] := x.map fun v => -v + v * v * v
def dz {n : Nat} (x y : (CL Float32)^[n]) : (CL Float32)^[n] := Tensor.zipWith (fun a b => a * b + a) x y
def dc {n : Nat} (c : CL Complex32) (x : (CL Complex32)^[n]) : (CL Complex32)^[n] := x.cmap fun z => z * c + star z * z

@[noinline] def maps7 {n : Nat} (x : (CL Float32)^[n]) : UInt64 :=
  mixHash (mixHash (mixHash (hv (d1 x)) (hv (d2 x))) (mixHash (hv (d3 x)) (hv (d4 x))))
    (mixHash (mixHash (hv (d5 x)) (hv (d6 x))) (hv (d7 x)))

/-! The text kernel of `CLBuffer.launchRaw`. -/

def saxpySrc : String :=
  "#pragma OPENCL FP_CONTRACT OFF
__kernel void saxpy(__global float* out, __global const float* x, float a, int n) {
    int i = (int)get_global_id(0);
    if (i < n) out[i] = a * x[i] + out[i];
}
"

def le32 (u : UInt32) : ByteArray :=
  ByteArray.mk #[u.toUInt8, (u >>> 8).toUInt8, (u >>> 16).toUInt8, (u >>> 24).toUInt8]

unsafe def saxpyImpl (a : Float32) (out : CLBuffer Float32) (x : CLBuffer Float32) (n : Nat) : CLBuffer Float32 :=
  let r := CLBuffer.launchRaw saxpySrc "" "saxpy" #[out.toObj] #[4] #[x.toObj] #[4]
    #[le32 a.toBits, le32 n.toUInt32] #[n] #[]
  CLBuffer.ofObj Float32 r[0]!

@[implemented_by saxpyImpl]
def saxpy (_a : Float32) (out : CLBuffer Float32) (_x : CLBuffer Float32) (_n : Nat) : CLBuffer Float32 := out

/-- A kernel text whose build takes a while (`count` functions, each a short loop, all called by the kernel), made
unique by `tag` (a number in the code: a driver may hash the text without its comments) so that no driver cache
has it. -/
def slowSrc (tag : Nat) (count : Nat) : String := Id.run do
  let mut s := s!"#pragma OPENCL FP_CONTRACT OFF\n__constant ulong tag = {tag}UL;\n"
  for k in [0:count] do
    s := s ++ s!"float f{k}(float x) \{ float y = x; for (int j = 0; j < 8; j++) y = y * {k + 1}.0f + sin(y + (float)j); return y; }\n"
  s := s ++ "__kernel void slow(__global float* out, int n) {\n  int i = (int)get_global_id(0);\n  float x = (float)i;\n  float r = 0.0f;\n"
  for k in [0:count] do
    s := s ++ s!"  r += f{k}(x);\n"
  s := s ++ "  if (i < n) out[i] = r + (float)(tag & 1UL);\n}\n"
  return s

unsafe def slowImpl (src : String) (out : CLBuffer Float32) (n : Nat) : CLBuffer Float32 :=
  let r := CLBuffer.launchRaw src "" "slow" #[out.toObj] #[4] #[] #[] #[le32 n.toUInt32] #[n] #[]
  CLBuffer.ofObj Float32 r[0]!

@[implemented_by slowImpl]
def slow (_src : String) (out : CLBuffer Float32) (_n : Nat) : CLBuffer Float32 := out

/-! The cases. -/

def sizes : Array Nat := #[1, 7, 64, 1000, 4096, 50000, 200000]

structure Shared where
  x : (CL Float32)^[100000]
  y : (CL Float32)^[100000]
  A : (CL Float32)^[128, 128]
  B : (CL Float32)^[128, 128]
  s : CL Float32  -- a pending scalar, never read before the tasks
  z : (CL Complex32)^[50000]

@[noinline] def work0 (test : String) (i : Nat) (S : Shared) : UInt64 :=
  let n := sizes[i % sizes.size]!
  let c : CL Float32 := OpenCLType.toDevice (f32 i)
  match test with
  | "maps" => maps7 (up (hdat 100000 i))
  | "mapsShared" => mixHash (maps7 S.x) (hv S.x)
  | "kargs" =>
    let x := up (hdat n i)
    let o := saxpy (f32 (i + 3)) (up (hdat n (i + 2))).data x.data n
    mixHash (mixHash (hv (d0 c x)) (hv (dz x (up (hdat n (i + 1)))))) (hb o)
  | "ring" =>
    let x := up (hdat 100000 i)
    let y := up (hdat 100000 (i + 1))
    mixHash (mixHash (hv ((2.5 : CL Float32) • x + y)) (hs (inner (CL Float32) x y))) (hv (c • x - y))
  | "ringShared" =>
    mixHash (mixHash (hv ((2.5 : CL Float32) • S.x + S.y)) (hs (inner (CL Float32) S.x S.y))) (hv (c • S.x - S.y))
  | "gemm" =>
    let A := upM (hmat 128 128 i)
    mixHash (hM (Tensor.matMul A S.B)) (hv (Tensor.matVecMul S.A (up (hdat 128 i))))
  | "pending" =>
    let t : CL Float32 := S.s * c + S.s
    mixHash (mixHash (hv (S.s • S.x)) (hs (S.s⁻¹ * t))) (mixHash (hv (d0 S.s S.y)) (hs S.s))
  | "pendingOwn" =>
    let s : CL Float32 := inner (CL Float32) (up (hdat 4096 i)) (up (hdat 4096 (i + 1)))
    let t : CL Float32 := (s * c + s)⁻¹
    mixHash (hv (d0 t (up (hdat 1000 i)))) (hs t)
  | "inplace" =>
    let x := up (hdat 100000 i)
    let y := Id.run do
      let mut y := up (hdat 100000 (i + 7))
      for k in [0:20] do
        y := (OpenCLType.toDevice (Float32.ofNat (k % 5) * 0.125) : CL Float32) • x + y
        y := d2 y
      return y
    hv y
  | "inplaceShared" =>
    let y := Id.run do
      let mut y := S.y
      for k in [0:20] do
        y := (OpenCLType.toDevice (Float32.ofNat (k % 5) * 0.125) : CL Float32) • S.x + y
        y := d2 y
      return y
    mixHash (hv y) (hv S.y)
  | "pool" =>
    let n2 := [1, 300, 20000, 70000, 300000, 1 <<< 20, 3 <<< 20][i % 7]!
    mixHash (hv (d1 (up (hdat n2 i)))) (hv (d5 (up (hdat (n2 / 2 + 1) (i + 1)))))
  | "cplxShared" =>
    mixHash (hC (dc (OpenCLType.toDevice ({ re := f32 i, im := f32 (i + 1) } : Complex32)) S.z)) (hC S.z)
  | _ => 0

/-- `n` tasks on dedicated threads, released together; the results in the order of the tasks. -/
def together {α : Type} (n : Nat) (act : Nat → IO α) : IO (Array α) := do
  let started ← IO.mkRef 0
  let go ← IO.mkRef false
  let mut tasks := #[]
  for i in [0:n] do
    tasks := tasks.push (← IO.asTask (prio := .dedicated) do
      started.modify (· + 1)
      while !(← go.get) do IO.sleep 0
      act i)
  while (← started.get) < n do IO.sleep 0
  go.set true
  tasks.mapM fun t => do IO.ofExcept (← IO.wait t)

def cases : List String :=
  ["maps", "mapsShared", "kargs", "ring", "ringShared", "gemm", "pending", "pendingOwn", "inplace", "inplaceShared",
   "pool", "cplxShared"]

/-- The cases in `N` tasks against a sequential run, bit for bit. -/
def bitForBit (N : Nat) : IO Unit := do
  let S ← IO.lazyPure fun _ =>
    let x := up (hdat 100000 0)
    let y := up (hdat 100000 1)
    ({ x, y, A := upM (hmat 128 128 0), B := upM (hmat 128 128 1), s := inner (CL Float32) x y,
       z := upC (hcpx 50000 0) } : Shared)
  let mut bad := #[]
  for test in cases do
    for r in [0:2] do
      let stop ← IO.mkRef false
      let trimmer ← IO.asTask (prio := .dedicated) do
        while test == "pool" && !(← stop.get) do OpenCL.trimBufferPool
      let got ← together N fun i => pure (work0 test (i + r * N) S)
      stop.set true
      discard <| IO.wait trimmer
      for i in [0:N] do
        let want ← IO.lazyPure fun _ => work0 test (i + r * N) S
        if got[i]! != want then bad := bad.push s!"{test} task {i} round {r}"
  check bad.isEmpty s!"results of concurrent tasks differ from a sequential run: {bad}"

/-- The longest launch of a scalar kernel while `builders` tasks build new programs, against one build alone. -/
def latencyUnderBuilds (builders : Nat) : IO Unit := do
  let run ← IO.monoNanosNow
  let tag (k : Nat) : Nat := (run / 1000) % 1000000000000 * 16 + k
  let nvidia := ((← OpenCL.deviceInfo).splitOn "NVIDIA").length > 1
  -- a build of about 50 ms on an RTX 5070 Ti, 100 to 300 ms on PoCL
  let depth := if nvidia then 2 else 8
  let n := 256
  -- the probe's kernels exist
  let x ← IO.lazyPure fun _ => up (hdat 1000 0)
  let y ← IO.lazyPure fun _ => up (hdat 1000 1)
  let s0 ← IO.lazyPure fun _ => inner (CL Float32) x y
  discard <| IO.lazyPure fun _ => hs (s0 * (OpenCLType.toDevice (f32 1) : CL Float32) + s0)
  -- one build alone
  let t0 ← IO.monoNanosNow
  discard <| IO.lazyPure fun _ => hb (slow (slowSrc (tag 0) depth) (up (hdat n 0)).data n)
  let one := (← IO.monoNanosNow) - t0
  -- the probe while the builders build
  let stop ← IO.mkRef false
  let probe ← IO.asTask (prio := .dedicated) do
    let mut worst := 0
    let mut k := 0
    while !(← stop.get) do
      let c : CL Float32 := OpenCLType.toDevice (f32 k)
      let a ← IO.monoNanosNow
      let s ← IO.lazyPure fun _ => s0 * c + s0
      let b ← IO.monoNanosNow
      worst := max worst (b - a)
      if k % 64 == 0 then discard <| IO.lazyPure fun _ => hs s
      k := k + 1
    return (worst, k)
  IO.sleep 50
  discard <| together builders fun i => IO.lazyPure fun _ => hb (slow (slowSrc (tag (i + 1)) depth) (up (hdat n i)).data n)
  stop.set true
  let (worst, k) ← IO.ofExcept (← IO.wait probe)
  IO.println s!"  one build {one / 1000000} ms; the longest of {k} scalar launches while {builders} tasks built: \
    {worst / 1000} µs"
  -- The NVIDIA driver serialises builds and holds enqueues back during parts of a build (measured in C: up to the
  -- time of a build with two tasks building), so the bound is a property of the library only on a driver that
  -- does not (PoCL: at most 4 ms during builds of 300 ms).
  if nvidia then
    IO.println "  (the NVIDIA driver holds enqueues back during builds: the bound is checked on other devices)"
  else if one < 20000000 then
    IO.println "  (a build took less than 20 ms on this device: the bound is not checked)"
  else
    check (worst < one / 2)
      s!"a scalar launch took {worst / 1000} µs while other tasks built programs (one build: {one / 1000} µs)"

/-- Child process (`--initrace`): `enableProfiling` while another task initialises OpenCL. -/
def initRaceChild : IO UInt32 := do
  try
    let init ← IO.asTask (prio := .dedicated) OpenCL.init
    IO.sleep 5
    let r ← OpenCL.enableProfiling.toBaseIO
    IO.ofExcept (← IO.wait init)
    match r with
    | .ok _ => check (← OpenCL.profilingEnabled) "enableProfiling returned success, and profiling is off"
    | .error e =>
      check (((toString e).splitOn "before OpenCL is initialised").length > 1) s!"unexpected error: {e}"
      check (!(← OpenCL.profilingEnabled)) "enableProfiling failed, and profiling is on"
    return 0
  catch e =>
    IO.eprintln s!"{e}"
    return 1

def run : IO Unit := do
  bitForBit 8
  latencyUnderBuilds 4
  for _ in [0:3] do
    let out ← IO.Process.output { cmd := (← IO.appPath).toString, args := #["--initrace"] }
    check (out.exitCode == 0) s!"initRace child: exit {out.exitCode}: {out.stderr}"

end OpenCLTests.Concurrent
