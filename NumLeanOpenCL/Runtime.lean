/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

/-!
# OpenCL runtime

The Lean side of the C runtime core (`c/numleanopencl_runtime.c`, design rules 4 and 9): setup,
device information and the operation counters.

The context, device and in-order queue are created on first use. The device is chosen by the
environment variable `NUMLEAN_OPENCL_DEVICE`: unset or empty selects the first GPU, else the first
CPU; only decimal digits is an index into `deviceNames`; anything else is a case-insensitive
substring of a `"platform / device"` string of `deviceNames` (the first match). A value that matches
no device makes `init` fail with an IO error.

**Queue profiling** is opt-in and chosen before init: `enableProfiling` makes `init` create the queue with
`CL_QUEUE_PROFILING_ENABLE`, every kernel launch then records an OpenCL event, and `takeKernelTimes` waits for
the recorded events and returns the device time per kernel name. Only kernels are timed (the sum of
`CL_PROFILING_COMMAND_END - CL_PROFILING_COMMAND_START` of their executions); copies
(`clEnqueueCopyBuffer`) and staged writes and reads are not. With profiling off nothing is recorded and
the counters are exactly the same.
-/

public section

namespace NumLean.OpenCL

/-- Loop extents of one index group as the layout kernels take them. The kernels loop over the axes
`0 … r-1` of a group, which visits nothing for `r = 0`. A rank-0 group has exactly one index, so it
is presented as one axis of extent `1` (with stride `0`, see `loopStrides`). -/
def loopShape {r : Nat} (shape : Vector USize r) : Vector USize (max r 1) :=
  if h : r = 0 then ⟨#[1], by simp [h]⟩ else ⟨shape.toArray, by simp; omega⟩

/-- Strides matching `loopShape`: a rank-0 group gets the single stride `0`. -/
def loopStrides {r : Nat} (strides : Vector USize r) : Vector USize (max r 1) :=
  if h : r = 0 then ⟨#[0], by simp [h]⟩ else ⟨strides.toArray, by simp; omega⟩

/-- `"platform / device"` for every OpenCL device of every platform. -/
@[extern "numleanopencl_device_names"]
opaque deviceNames : IO (Array String)

/-- **The `"platform / device"` string of the device that `init` selects** (the rule of `NUMLEAN_OPENCL_DEVICE`
above), found without creating a context: it may run before `enableProfiling`. Empty when there is no device or the
variable matches none. The tuning table of the backend is the one of this device (`Kernel/Tuning.lean`). -/
@[extern "numleanopencl_selected_device_name"]
opaque selectedDeviceName : IO String

/-- Creates the context and queue now, instead of on first use. Setup failures (no platform, no
device, an invalid `NUMLEAN_OPENCL_DEVICE`, context or queue creation errors) are IO errors that
carry the OpenCL error name. The result of the first attempt is kept for the whole process. -/
@[extern "numleanopencl_init"]
opaque init : IO Unit

/-- The selected platform and device, the OpenCL version, whether fp32 division and square root
are correctly rounded, whether the device has double precision (fp64), the compute units, the maximal
work-group size, the local memory size, the maximal allocation, the base address alignment, whether the
hand-written reductions use fused multiply-add (`enableFMA`), whether the transfer queue is on
(`NUMLEAN_OPENCL_XFER`), whether queue profiling is on and the profiling timer resolution, one per line. -/
@[extern "numleanopencl_device_info"]
opaque deviceInfo : IO String

/-- Asks for a profiling queue: `init` then creates the queue with `CL_QUEUE_PROFILING_ENABLE`. Must come
before OpenCL is initialised (before any other use of the backend): an IO error if it already was, without
profiling; a no-op if profiling is already on. When another task initialises OpenCL at the same time, it waits
for that initialisation and fails unless profiling is on: success always means profiling is on. -/
@[extern "numleanopencl_enable_profiling"]
opaque enableProfiling : IO Unit

/-- Whether the queue profiles kernels (after init), or profiling has been requested and the queue will
(before init). Does not initialise OpenCL. -/
@[extern "numleanopencl_profiling_enabled"]
opaque profilingEnabled : IO Bool

/-- The device time of the launches of one kernel since the last `takeKernelTimes`. -/
structure KernelTime where
  /-- The kernel's name in the OpenCL source, e.g. `ring_axpy`. -/
  name : String
  /-- The number of launches of kernels of that name (in all programs). -/
  launches : Nat
  /-- The sum of `CL_PROFILING_COMMAND_END - CL_PROFILING_COMMAND_START` of those launches, in ns. -/
  nanos : Nat
  deriving Repr

/-- With profiling on: waits for the events of the kernels launched since the previous call (one host sync,
counted, when there are any), returns the device time per kernel name in the order of first launch, releases
the events and clears the list, so a second call returns `#[]`. With profiling off: `#[]`, nothing counted.
The list grows with every launch until it is taken. -/
@[extern "numleanopencl_take_kernel_times"]
opaque takeKernelTimes : IO (Array KernelTime)

/-- Process-wide counters of the C runtime (design rule 9). -/
structure Counters where
  /-- Kernels enqueued. -/
  kernelLaunches : Nat := 0
  /-- Blocking waits for the device (reads of buffers or pending device scalars). -/
  hostSyncs : Nat := 0
  /-- Bytes written to the device. -/
  bytesUp : Nat := 0
  /-- Bytes read from the device. -/
  bytesDown : Nat := 0
  /-- Transfers of a single element between host and device. -/
  scalarTransfers : Nat := 0
  /-- Device buffers allocated. -/
  allocations : Nat := 0
  deriving Repr, BEq

/-- The field-wise difference, truncated at zero: the work done between two readings. -/
protected def Counters.sub (a b : Counters) : Counters where
  kernelLaunches := a.kernelLaunches - b.kernelLaunches
  hostSyncs := a.hostSyncs - b.hostSyncs
  bytesUp := a.bytesUp - b.bytesUp
  bytesDown := a.bytesDown - b.bytesDown
  scalarTransfers := a.scalarTransfers - b.scalarTransfers
  allocations := a.allocations - b.allocations

instance : Sub Counters := ⟨Counters.sub⟩

/-- Use fused multiply-add in the accumulations of the hand-written reductions (`NumLeanOpenCL/HandWritten/`; the
instances of the library are generated kernels and are not affected) (`tensorDot`/`inner`, `tensorGemv`, `tensorGemm`):
`fma(a, b, acc)` instead of `acc + a * b`, one rounding instead of two (about twice the GEMM throughput).
Deterministic like everything else, but the bits differ from NumLean's host results (which never fuse). Allowed by
the reductions' specification (admissible values; NumLean's rounding bounds hold with or without FMA); the
elementwise operations are unaffected. Must be called before OpenCL is initialised (an IO error afterwards, unless
FMA is already on; as `enableProfiling` under a concurrent initialisation); the environment variable
`NUMLEAN_OPENCL_FMA=1` has the same effect. -/
@[extern "numleanopencl_enable_fma"]
opaque enableFMA : IO Unit

/-- Whether the reductions use fused multiply-add (`enableFMA`, `NUMLEAN_OPENCL_FMA=1`). -/
@[extern "numleanopencl_fma_enabled"]
opaque fmaEnabled : IO Bool

/-- Frees the device buffers kept by the buffer pool. Plain device buffers are allocated in size classes and,
when released, kept for the next allocation of their class (the first use of a fresh buffer is expensive on
some drivers); the pool holds at most a sixteenth of the device memory, or `NUMLEAN_OPENCL_POOL_BYTES`. Nothing else observable depends on it. -/
@[extern "numleanopencl_trim_buffer_pool"]
opaque trimBufferPool : IO Unit

/-- The bytes held by the buffer pool (`trimBufferPool`). -/
@[extern "numleanopencl_buffer_pool_bytes"]
opaque bufferPoolBytes : IO Nat

/-- The current values of the counters. -/
@[extern "numleanopencl_counters_get"]
opaque counters : IO Counters

/-- Sets all counters to zero. -/
@[extern "numleanopencl_counters_reset"]
opaque resetCounters : IO Unit

/-- The counters accumulated while running `act`. The counters are process-wide: work that other tasks do meanwhile
is counted too, so exact counts are valid only while no other task uses the device. -/
def withCounters {α : Type} (act : IO α) : IO (α × Counters) := do
  let before ← counters
  let a ← act
  let after ← counters
  return (a, after - before)

/-- Test hook: adds `n` to the counter with the given index, in the field order of `Counters`
(0 `kernelLaunches`, …, 5 `allocations`). Fails for another index. -/
@[extern "numleanopencl_counters_debug_add"]
opaque debugAddCounter (idx : UInt32) (n : UInt64) : IO Unit

/-- The names of the embedded kernel sources (`opencl/<name>.cl`). -/
@[extern "numleanopencl_program_names"]
opaque programNames : IO (Array String)

/-- The text of the embedded source `name` exactly as it is compiled; an unknown name is an IO error. -/
@[extern "numleanopencl_program_source"]
opaque programSource (name : @& String) : IO String

/-- Builds the embedded source `name` with the `-D` macros `options`, or finds it in the program
cache. An unknown source or a build failure is an IO error with the OpenCL error name and the
build log. Debug entry point: kernel calls build their programs themselves. -/
@[extern "numleanopencl_build_program"]
opaque buildProgram (name options : @& String) : IO Unit

/-- The number of program builds since the process started (also failed ones). Not part of
`Counters`: it is not reset, because the cache lives as long as the process. -/
@[extern "numleanopencl_program_builds_get"]
opaque programBuilds : IO Nat

/-- Test knob: caps the local (work-group) size of the ring and reduction kernels at `n` (0 removes the
cap). The results must not depend on it (design rule 5); the tests run the reductions under several caps
and compare the bits. Process-wide, not reset by `resetCounters`. -/
@[extern "numleanopencl_debug_set_local_size_cap"]
opaque debugSetLocalSizeCap (n : @& Nat) : IO Unit

end NumLean.OpenCL
