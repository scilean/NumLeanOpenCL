# The C runtime

The runtime is the native library `libNumLeanOpenCLNative`: every `c/*.c` file and the embedded `opencl/*.cl`
sources, compiled with `-O2 -ffp-contract=off` and linked with `-lOpenCL`. Its Lean side is
`NumLeanOpenCL/Runtime.lean` (namespace `NumLean.OpenCL`).

## The device and the queue

* **Initialization.** One context, device and in-order queue per process, created on first use. The result of the
  first attempt, success or failure, is kept and never retried. `OpenCL.init : IO Unit` initializes now and
  reports a failure as an IO error.
* **Device selection** (`NUMLEAN_OPENCL_DEVICE`, read once): unset or empty selects the first GPU, else the first
  CPU, else the first device; a value of decimal digits only is an index into `OpenCL.deviceNames` (strings
  `"platform / device"`); any other value selects the first device whose string contains it, ignoring case. A value
  that matches no device makes initialization fail with a message that lists the devices.
  `OpenCL.selectedDeviceName` is the selection.
* **`OpenCL.deviceInfo : IO String`** reports the platform, the device, the OpenCL version, whether `Float32`
  division and square root are correctly rounded, double precision, compute units, the maximal work-group size,
  local memory, maximal allocation, base address alignment, whether the hand-written reductions use `fma`, whether
  the transfer queue is on, whether queue profiling is on, and the timer resolution.
* **Errors.** A pure function that fails panics with the OpenCL error name and exits with code 1 (design rule 4).
  The `IO` functions report errors as IO errors.

## The program cache

* The hand-written sources are embedded (the lakefile's target `openclSources` turns `opencl/*.cl` into a C
  file of byte arrays); nothing is read from a path at run time. `OpenCL.programNames` and `OpenCL.programSource`
  list and return them.
* A program is built once per key: the source name (or the whole generated text), the build options, and an
  optional generated prelude (the `#define`s that a printed kernel adds before a source). For double precision
  the cache checks the device and puts `#pragma OPENCL EXTENSION cl_khr_fp64 : enable` first.
* The build options `-cl-fast-relaxed-math`, `-cl-mad-enable` and `-cl-unsafe-math-optimizations` are refused.
  `-cl-fp32-correctly-rounded-divide-sqrt` is added when the device supports it.
* **Threads.** Looking up a kernel that exists takes no lock, and a program is built without holding the lock of
  the cache, so a task that launches a built kernel never waits for another task's build. A `cl_kernel` shared by
  several tasks is launched under its own mutex (`clSetKernelArg` and the enqueue together). On PoCL a launch during
  builds took up to 220 ms before this design and 0.07 ms after it.

## Buffers

* **The pool** (`c/numleanopencl_pool.c`). On the RTX 5070 Ti driver the first use of a fresh buffer cost
  90–240 µs (2026-11-06), and the library allocates per operation. Plain device buffers are therefore allocated in
  size classes (requests above 1 MiB rounded to a multiple of 64 KiB, smaller ones by at most 25 %), and a released
  buffer is kept for the next request of its class. The pool holds at most a sixteenth of the device memory, or
  `NUMLEAN_OPENCL_POOL_BYTES` (bytes, suffix `K`, `M` or `G`; `0` disables it). `OpenCL.trimBufferPool` frees it,
  `OpenCL.bufferPoolBytes` reports it. The counter `allocations` counts requests, pooled or not.
* **Out of memory.** NVIDIA's driver defers allocations: `clCreateBuffer` succeeds and the first command on the
  buffer fails. So every enqueue that can be a buffer's first use frees the pool and retries once on that error,
  as a failed `clCreateBuffer` does. Requests beyond the global memory are refused at once. Reuse is safe because
  there is one in-order queue: a later owner's commands run after the earlier owner's.
* **Uploads** go to pooled buffers by non-blocking writes: small ones from a copy in host memory, large ones through
  page-locked staging buffers (at most 256 MB). The bytes are copied before the call returns, so the caller may
  free its host data; there is no sync.
* **The transfer queue** (opt-in, `NUMLEAN_OPENCL_XFER=1`): uploads of 4 MB or more run on a second queue, and the
  main queue waits for each with a barrier, so an upload overlaps the commands enqueued before it. It is off by
  default: on the RTX 5070 Ti (2026-11-06) a loop of 16 MB uploads and `2048³` matrix products gained about 2 %, and
  uploads alone got slower.

## Tasks and threads

The runtime may be used from many Lean tasks at once. `Tests/OpenCLTests/Concurrent.lean` runs every kind of
operation from eight tasks against a sequential run, bit for bit.

* Every task enqueues on the one in-order queue. A command runs after every command enqueued before it, whichever
  task enqueued it, so a buffer is never read before the write that made it, and a pooled buffer is never reused
  while its earlier owner's commands are pending. The price: a blocking read waits for all work enqueued before it,
  the other tasks' work included.
* A tensor, buffer or pending scalar shared with another task is marked multi-threaded by Lean, so it is never
  exclusive: an operation that would write it in place copies it on the device first.
* `OpenCL.enableProfiling` and `OpenCL.enableFMA` are serialised with the first initialization: when another task
  initializes at the same time, the request either reaches it or fails with an IO error.
* The counters are process-wide: an exact count is valid only while no other task uses the device.

## Syncs

One in-order queue: externs enqueue and return, and the host runs ahead of the device. Only reading data waits:

| syncs (1 each) | does not sync |
|---|---|
| `Tensor.toHost`, `CLBuffer.toBuffer`, `toArray` | arithmetic on scalars and tensors, `inner`, `rnorm`, `matVecMul`, `matMul`, `gather`, `scatterAdd`, slices, `set`, `fill` |
| `OpenCLType.toHost` of a pending scalar | `OpenCLType.toHost` of a host scalar, `Tensor.ofHost`, `toDevice`, literals |
| comparisons and `decide` on them, `isNaN`, `isFinite`, `isInf`, `floorInt`, `toString`, `repr` of a pending scalar | `x[i]` (a pending scalar) |
| an elementary function of a pending scalar (by default, `device-scalars.md`) | a pending scalar as a kernel argument |
| `OpenCL.takeKernelTimes`, when profiling recorded something | |

A sync is never remembered: reading a pending scalar twice syncs twice. Freeing a buffer with commands in flight
is safe.

## Counters and profiling

* `OpenCL.Counters` has the fields `kernelLaunches`, `hostSyncs`, `bytesUp`, `bytesDown`, `scalarTransfers`
  (transfers of one element) and `allocations`. `OpenCL.counters` reads them, `OpenCL.resetCounters` zeroes them,
  and `OpenCL.withCounters act` returns the work done by `act`.
* NumLean's operators are pure, so the compiler may evaluate a closed expression wherever it likes. To count one,
  make the operands run-time values and evaluate the expression inside the action, as the tests do (they pass
  operands through an `IO.Ref`).
* **Profiling** (opt-in, before initialization): `OpenCL.enableProfiling` makes the queue record an event per
  kernel launch; `OpenCL.takeKernelTimes` waits for them and returns, per kernel name, the launches and the summed
  execution time, and clears the list. Only kernel executions are timed, not copies. With profiling off nothing is
  recorded, and the counters are the same either way.
