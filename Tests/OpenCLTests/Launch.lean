/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import NumLeanOpenCL.Unsafe.Launch
import OpenCLTests.CLBuffer

/-!
# The generic launch `CLBuffer.launchRaw`: a kernel given as source text

A `saxpy` written here as text (`out[i] = a * x[i] + out[i]`, with a by-value `float` and a by-value `int`) and a
two-output kernel on a `Float32` and a `Float64` buffer, against the host computation, bit for bit:

* an exclusive output is written in place: 1 launch, 0 allocations, 0 syncs, 0 bytes up;
* a shared output is copied first (1 allocation) and the other holder keeps its elements;
* a host `ByteArray` as output or input (design rule 1) is uploaded;
* the program is built once per text: the second launch builds nothing;
* a global size 0 makes no OpenCL call; an explicit local size gives the same bits.
-/

open NumLean
open OpenCLTests.CLBuffer (inside debugHostView)

namespace OpenCLTests.Launch

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.Launch: {msg}")

def saxpySrc : String :=
  "#pragma OPENCL FP_CONTRACT OFF
__kernel void saxpy(__global float* out, __global const float* x, float a, int n) {
    int i = (int)get_global_id(0);
    if (i < n) out[i] = a * x[i] + out[i];
}
"

def twoSrc : String :=
  "#pragma OPENCL FP_CONTRACT OFF
__kernel void two(__global float* s, __global double* d, __global const float* x, int n) {
    int i = (int)get_global_id(0);
    if (i < n) { s[i] = x[i] * 0.5f; d[i] = (double)x[i] + 1.0; }
}
"

def le32 (u : UInt32) : ByteArray :=
  ByteArray.mk #[u.toUInt8, (u >>> 8).toUInt8, (u >>> 16).toUInt8, (u >>> 24).toUInt8]

def xs (n : Nat) : Array Float32 := Array.ofFn fun (i : Fin n) => Float32.ofNat ((i.val * 37 + 5) % 101) * 0.125 - 3.0
def ys (n : Nat) : Array Float32 := Array.ofFn fun (i : Fin n) => Float32.ofNat ((i.val * 53 + 11) % 97) * 0.25 - 9.0

def a : Float32 := 1.7

/-- `saxpy` on `out` (consumed) and `x`, global size `g`, local size `l` (0: the driver's). -/
unsafe def saxpyImpl (out : CLBuffer Float32) (x : CLBuffer Float32) (n g l : Nat) : CLBuffer Float32 :=
  let r := CLBuffer.launchRaw saxpySrc "" "saxpy" #[out.toObj] #[4] #[x.toObj] #[4]
    #[le32 a.toBits, le32 n.toUInt32] #[g] (if l == 0 then #[] else #[l])
  CLBuffer.ofObj Float32 r[0]!

@[implemented_by saxpyImpl]
def saxpy (out : CLBuffer Float32) (_x : CLBuffer Float32) (_n _g _l : Nat) : CLBuffer Float32 := out

unsafe def twoImpl (s : CLBuffer Float32) (d : CLBuffer Float64) (x : CLBuffer Float32) (n : Nat) :
    CLBuffer Float32 × CLBuffer Float64 :=
  let r := CLBuffer.launchRaw twoSrc "-DNUMLEAN_FP64=1" "two" #[s.toObj, d.toObj] #[4, 8] #[x.toObj] #[4]
    #[le32 n.toUInt32] #[n] #[]
  (CLBuffer.ofObj Float32 r[0]!, CLBuffer.ofObj Float64 r[1]!)

@[implemented_by twoImpl]
def two (s : CLBuffer Float32) (d : CLBuffer Float64) (_x : CLBuffer Float32) (_n : Nat) :
    CLBuffer Float32 × CLBuffer Float64 := (s, d)

def bits (a : Array Float32) : Array UInt32 := a.map Float32.toBits

/-- `f` on a value made before the counted region and held by nothing else. -/
def counted {α β : Type} (mk : IO α) (f : α → β) : IO (β × OpenCL.Counters) := do
  let v ← mk
  let ref ← IO.mkRef (some v)
  let (r?, d) ← OpenCL.withCounters do ref.modifyGet fun o => (o.map f, none)
  let some r := r? | throw (IO.userError "OpenCLTests.Launch: lost")
  return (r, d)

def run : IO Unit := do
  let n := 1000
  let x := xs n
  let y := ys n
  let want := bits (Array.zipWith (fun xi yi => a * xi + yi) x y)
  let xD ← inside CLBuffer.ofBuffer (Buffer.ofArray x)
  -- exclusive output: in place
  let b0 ← OpenCL.programBuilds
  let (r, d) ← counted (inside CLBuffer.ofBuffer (Buffer.ofArray y)) fun o => saxpy o xD n n 0
  check (d == { kernelLaunches := 1 }) s!"exclusive output: counters {repr d}"
  check (bits r.toBuffer.toArray == want) "exclusive output: wrong elements"
  check ((← OpenCL.programBuilds) == b0 + 1) "the program was not built exactly once"
  -- shared output: copied, the other holder keeps its elements; the program is cached
  let yD ← inside CLBuffer.ofBuffer (Buffer.ofArray y)
  let (r, d) ← OpenCL.withCounters (inside (fun o => saxpy o xD n n 0) yD)
  check (d == { kernelLaunches := 1, allocations := 1 }) s!"shared output: counters {repr d}"
  check (bits r.toBuffer.toArray == want) "shared output: wrong elements"
  check (bits yD.toBuffer.toArray == bits y) "shared output: the other holder changed"
  check ((← OpenCL.programBuilds) == b0 + 1) "the program was built again"
  -- a rounded-up global size with an explicit local size: the kernel's own bound check
  let (r, _) ← counted (inside CLBuffer.ofBuffer (Buffer.ofArray y)) fun o => saxpy o xD n 1024 64
  check (bits r.toBuffer.toArray == want) "local size 64: wrong elements"
  -- host views as output and input
  let (r, d) ← OpenCL.withCounters
    (inside (fun (p : Buffer Float32 × Buffer Float32) => saxpy (debugHostView p.1) (debugHostView p.2) n n 0)
      (Buffer.ofArray y, Buffer.ofArray x))
  check (d == { kernelLaunches := 1, allocations := 2, bytesUp := 8 * n }) s!"host views: counters {repr d}"
  check (bits r.toBuffer.toArray == want) "host views: wrong elements"
  -- no work item: no OpenCL call
  let (r, d) ← counted (inside CLBuffer.ofBuffer (Buffer.ofArray y)) fun o => saxpy o xD n 0 0
  check (d == {}) s!"global size 0: counters {repr d}"
  check (bits r.toBuffer.toArray == bits y) "global size 0: the output changed"
  IO.println s!"Launch: saxpy from text n={n}: in place 1 launch, shared 1 allocation, host views, cached, bit for bit"
  -- two outputs of different element types
  if ((← OpenCL.deviceInfo).splitOn "fp64 (double precision): yes").length > 1 then
    let (r, d) ← counted (do
        return (← inside CLBuffer.ofBuffer (Buffer.ofArray y),
                ← inside CLBuffer.ofBuffer (Buffer.ofArray (Array.replicate n (0 : Float64)))))
      fun p => two p.1 p.2 xD n
    check (d == { kernelLaunches := 1 }) s!"two outputs: counters {repr d}"
    check (bits r.1.toBuffer.toArray == bits (x.map (· * 0.5))) "two outputs: wrong Float32 elements"
    check ((r.2.toBuffer.toArray.map Float.toBits) == x.map fun v => (v.toFloat + 1.0).toBits)
      "two outputs: wrong Float64 elements"
    IO.println s!"Launch: two outputs (Float32, Float64) n={n}: 1 launch, bit for bit"

end OpenCLTests.Launch
