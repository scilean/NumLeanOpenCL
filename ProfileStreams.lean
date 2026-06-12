import NumLeanOpenCL

open NumLean

def one : Float32 := 1
def two : Float32 := 2
def half : Float32 := 0.5

def mkHostInput (n salt : Nat) : Array Float32 :=
  let rec loop (i : Nat) (xs : Array Float32) :=
    if i < n then
      let v := (((i + salt) % 17) + 1) • (1 : Float32)
      loop (i + 1) (xs.push v)
    else
      xs
  loop 0 (Array.mkEmpty n)

partial def chainScalM (iters : Nat) (x : OpenCLFloat32Array) : OpenCLM OpenCLFloat32Array := do
  if iters == 0 then
    pure x
  else
    let x ← OpenCLFloat32Array.scalM half x
    chainScalM (iters - 1) x

partial def chainAxpyM (iters : Nat) (x y : OpenCLFloat32Array) : OpenCLM OpenCLFloat32Array := do
  if iters == 0 then
    pure y
  else
    let y ← OpenCLFloat32Array.axpyM one x y
    chainAxpyM (iters - 1) x y

partial def launchSpinM (rounds spinIters : Nat) (x : OpenCLFloat32Array) : OpenCLM OpenCLFloat32Array := do
  if rounds == 0 then
    pure x
  else
    let x ← OpenCLFloat32Array.spinM spinIters x
    launchSpinM (rounds - 1) spinIters x

partial def interleavedSpin
    (rounds spinIters : Nat) (streamA streamB : OpenCLStream)
    (x y : OpenCLFloat32Array) : OpenCLFloat32Array × OpenCLStream × OpenCLFloat32Array × OpenCLStream :=
  if rounds == 0 then
    (x, streamA, y, streamB)
  else
    let (x, streamA) := (OpenCLFloat32Array.spinM spinIters x).run streamA
    let (y, streamB) := (OpenCLFloat32Array.spinM spinIters y).run streamB
    interleavedSpin (rounds - 1) spinIters streamA streamB x y

def main (args : List String) : IO Unit := do
  let n := args[0]?.bind String.toNat? |>.getD 1048576
  let salt := args[1]?.bind String.toNat? |>.getD 0
  let rounds := args[2]?.bind String.toNat? |>.getD 8
  let spinIters := args[3]?.bind String.toNat? |>.getD 4096
  let _ ← NumLean.initOpenCLContext

  let streamA ← OpenCLStream.new OpenCLStream.default
  let streamB ← OpenCLStream.new OpenCLStream.default
  let streamC ← OpenCLStream.new OpenCLStream.default

  let xsHost := mkHostInput n salt
  let ysHost := mkHostInput n (salt + 5)

  -- Warm compilation and queue setup before the measured region.
  let (warmX, streamA) := (OpenCLFloat32Array.ofArrayM #[one, two]).run streamA
  let (warmY, streamB) := (OpenCLFloat32Array.ofArrayM #[two, one]).run streamB
  let (warmX, streamA) := (OpenCLFloat32Array.scalM half warmX).run streamA
  let (warmY, streamB) := (OpenCLFloat32Array.scalM half warmY).run streamB
  let (warmX, streamA) := (OpenCLFloat32Array.spinM 1 warmX).run streamA
  let (warmY, streamB) := (OpenCLFloat32Array.spinM 1 warmY).run streamB
  let (warmOut, streamC) := (OpenCLFloat32Array.axpyM one warmX warmY).run streamC
  let warmData := OpenCLM.runDefault warmOut.toArrayM
  if warmData.size != 2 then
    throw <| IO.userError s!"warmup produced unexpected size {warmData.size}"

  -- Upload real inputs before profiling so the captured timeline focuses on kernels.
  let (xs, streamA) := (OpenCLFloat32Array.ofArrayM xsHost).run streamA
  let (ys, streamB) := (OpenCLFloat32Array.ofArrayM ysHost).run streamB

  NumLean.clearOpenCLProfile
  NumLean.markOpenCLProfile "streams/profile/start"

  -- These two chains are independent. The host intentionally alternates enqueue
  -- calls across streams so the profile rows and queued timestamps interleave.
  let (xs, streamA) := (launchSpinM rounds spinIters xs).run streamA
  let (ys, streamB) := (launchSpinM rounds spinIters ys).run streamB

  -- This intentionally consumes data from streams 1 and 2 on stream 3. The
  -- runtime synchronizes the source streams before enqueueing these kernels.
  let (out, streamC) := (chainAxpyM rounds xs ys).run streamC

  let (data, streamC) := out.toArrayM.run streamC
  let _ := streamA
  let _ := streamB
  let _ := streamC
  NumLean.markOpenCLProfile s!"streams/profile/after-readback/{data.size}"

  IO.println s!"multi-stream profile workload: n={n}, salt={salt}, rounds={rounds}, spinIters={spinIters}, output_size={data.size}"
  IO.println s!"sample: out[0]={data[0]!}, out[n/2]={data[n / 2]!}, out[n-1]={data[n - 1]!}"
  IO.println (← NumLean.dumpOpenCLProfile)
