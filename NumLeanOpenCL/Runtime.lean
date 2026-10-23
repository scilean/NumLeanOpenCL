module

/-!
# OpenCL runtime

The Lean side of the C runtime core (`c/numleanopencl_runtime.c`, plan rules 4 and 9): setup,
device information and the operation counters.

The context, device and in-order queue are created on first use. The device is chosen by the
environment variable `NUMLEAN_OPENCL_DEVICE`: unset or empty selects the first GPU, else the first
CPU; only decimal digits is an index into `deviceNames`; anything else is a case-insensitive
substring of a `"platform / device"` string of `deviceNames` (the first match). A value that matches
no device makes `init` fail with an IO error.
-/

public section

namespace NumLean.OpenCL

/-- `"platform / device"` for every OpenCL device of every platform. -/
@[extern "numleanopencl_device_names"]
opaque deviceNames : IO (Array String)

/-- Creates the context and queue now, instead of on first use. Setup failures (no platform, no
device, an invalid `NUMLEAN_OPENCL_DEVICE`, context or queue creation errors) are IO errors that
carry the OpenCL error name. The result of the first attempt is kept for the whole process. -/
@[extern "numleanopencl_init"]
opaque init : IO Unit

/-- The selected platform and device, the OpenCL version, whether fp32 division and square root
are correctly rounded, the maximal work-group size and the local memory size, one per line. -/
@[extern "numleanopencl_device_info"]
opaque deviceInfo : IO String

/-- Process-wide counters of the C runtime (plan rule 9). -/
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

/-- The current values of the counters. -/
@[extern "numleanopencl_counters_get"]
opaque counters : IO Counters

/-- Sets all counters to zero. -/
@[extern "numleanopencl_counters_reset"]
opaque resetCounters : IO Unit

/-- The counters accumulated while running `act`. -/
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
cap). The results must not depend on it (plan rule 5); the tests run the reductions under several caps
and compare the bits. Process-wide, not reset by `resetCounters`. -/
@[extern "numleanopencl_debug_set_local_size_cap"]
opaque debugSetLocalSizeCap (n : @& Nat) : IO Unit

end NumLean.OpenCL
