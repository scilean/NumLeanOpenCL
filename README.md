# NumLeanOpenCL

OpenCL backend for [NumLean](https://github.com/scilean/NumLean): device buffers `CLBuffer K`, device scalars `CL K`, and
`Tensor (CL K) I` with deterministic, layout-aware OpenCL kernels for NumLean's tensor operations. NumLean's normal
API (`x + y`, `a • x`, `Axpy.axpy`, `inner`, `RNorm.rnorm`, `Tensor.matVecMul`, `Tensor.matMul`, `Tensor.gather`,
`Tensor.scatterAdd`, slices) runs on `(CL Float32)^[…]`, `(CL Complex32)^[…]`, `(CL Float64)^[…]` and `(CL Complex64)^[…]`
(double precision on devices with `cl_khr_fp64`), and a computation such as "sum a
vector, then scale another vector by that sum" is enqueued on the device with no host synchronization. The design
and the phases are in `ai/notes/opencl_backend_plan.md`. The earlier prototype (`OpenCLFloat32Array`, `KernelExpr`,
NanoVDB, profiler) is on branch `archive/prototype`.

Contents: [Setup](#setup) · [Design rules](#design-rules-in-short) · [API](#api) · [Kernels and per-element paths](#which-operations-are-kernels) ·
[Sync model](#the-sync-model) · [Counters and profiling](#counters-and-profiling) · [Example](#example-power-iteration) ·
[Benchmarks](#benchmarks) · [Limitations](#limitations) · [Where to read more](#where-to-read-more)

## Setup

- **OpenCL.** An OpenCL ICD with a device (`libOpenCL.so`) and the OpenCL headers (`CL/cl.h`). The native library
  `libNumLeanOpenCLNative` (`c/*.c`, built with `-O2 -ffp-contract=off`, linked with `-lOpenCL`) contains the runtime and
  the kernel sources, which are embedded at build time from `opencl/*.cl` (nothing is read from a path at run time).
- **NumLean** is a git dependency pinned to the tag `v4.35.0` of `github.com/scilean/NumLean` (private; SSH access needed for
  `lake update`). Lake builds it in `.lake/packages/NumLean`, including its native library `libNumLeanNative`. Bumping the pin is a
  deliberate, separate change. Lean code here is compiled with `-mfma -ffp-contract=off`, as NumLean requires of downstream
  packages.
- **Device selection.** The context, device and in-order queue are created on first use. The environment variable
  `NUMLEAN_OPENCL_DEVICE` chooses the device: unset or empty selects the first GPU, else the first CPU; only decimal
  digits is an index into `OpenCL.deviceNames` (strings `"platform / device"`); anything else is a case-insensitive
  substring of such a string (the first match). A value that matches no device makes `OpenCL.init` fail with an IO error
  that lists the devices.
- **Early errors.** `OpenCL.init : IO Unit` creates the context now and reports setup errors as IO errors;
  `OpenCL.deviceInfo : IO String` prints the platform, device, OpenCL version, whether fp32 division and square root
  are correctly rounded, whether the device has double precision (`fp64`), the compute units, the maximal work-group size,
  local memory, maximal allocation, base address alignment, whether queue profiling is on and its timer resolution.
- **Double precision.** `Float64`/`Complex64` arithmetic and tensor kernels need a device with `cl_khr_fp64` (NVIDIA and AMD
  GPUs, PoCL; not Intel's integrated GPUs). On a device without it the first such kernel panics with a message naming the
  device; data movement of 64-bit elements works everywhere. Consumer GPUs run `double` at a small fraction of the `float`
  rate: bandwidth-bound operations take about twice the `Float32` time, GEMM is bounded by the fp64 throughput.

```bash
lake build                                  # the library
lake test                                   # lists the OpenCL devices and runs all test groups
NUMLEAN_TEST_ONLY=EndToEnd lake test        # one group (Runtime, CLBuffer, …, Scalar64, …, RingMatrix, OrderedTreeSpec, DeviceMaxEntry, DeviceSoftMax, EndToEnd, EndToEndMatrix, Profiling, Audit)
NUMLEAN_OPENCL_DEVICE=0 lake test           # a device by index (see OpenCL.deviceNames)
lake exe powerIteration [n [iterations [interval]]]   # defaults 1024 200 20
lake exe openclBenchmark [--quick]          # the benchmark; --quick runs the smallest sizes (about 2 s)
```

## Design rules in short

The full text with the owner decisions is in `ai/notes/opencl_backend_plan.md`.

1. **Buffer model.** `CLBuffer K` is a device buffer whose logical model is NumLean's `Buffer K` (a private field that
   only logical bodies and proofs use). At run time it is an external object; every function that runs is an `@[extern]`
   or an `@[implemented_by]` loop of externs. A host `ByteArray` passed where a device buffer is expected is uploaded, so
   a leaked logical path is slow but not a crash.
2. **Dual device scalars.** A `CL K` is logically the host value. At run time it is *host* (value known, no kernel) or
   *pending* (the result of a device command). The state is a function of the data flow only; a pending scalar never
   becomes host. See [the sync model](#the-sync-model).
3. **Storage by element type.** `ArrayType (CLBuffer K) (CL K)` and `HasDefaultFlatRepr (CL K) (CLBuffer K)`: a
   `(CL Float32)^[n]` is a `Tensor` over a `CLBuffer Float32`, and `x[i]` is a device-side copy (a pending scalar).
4. **One in-order queue, pure functions, lazy init.** Externs enqueue work and return; data dependencies need no events.
   An operation writes into its argument's buffer when that is exclusive (`lean_is_exclusive`) and allocates otherwise.
   Pure-API errors (out of device memory, a failed kernel build) panic with the OpenCL error name.
5. **Determinism.** Kernels have no floating-point atomics, no dependence on work-group size or scheduling, are compiled with
   `FP_CONTRACT OFF`, and use no fast-math options. Every order of operations is a function of the tensor shapes only
   (never of the device or the work-group size), so repeated runs give identical bits. The elementwise operations and
   scatter-add have NumLean's generic definitions as logical bodies. The reductions (`tensorSum`, `tensorDot`,
   `tensorGemv`, `tensorGemm`) promise no order: their logical body is an **admissible value**, what some host kernel
   satisfying NumLean's rounding laws returns (`Data/Ring/Admissible.lean`), and the backend has the instances
   `LawfulRoundingTensorRingOps (CLBuffer K) (CL K)` (`Float32`, `Float64`) and `LawfulRoundingComplexTensorRingOps`
   (`Complex32`, `Complex64`) (`Data/Ring/Rounding.lean`). The kernels choose the order: a fixed tree (256 lanes × 64
   groups, `NumLeanOpenCL.Spec`) for sums and dots, rows split over work-groups for wide GEMVs, `k` in order for GEMM.
   Agreement with the host is checked and reported (bitwise count, max ulp), within documented tolerances.
6. **Embedded generic kernels.** One `.cl` source per kernel family, compiled per scalar type with `-D` macros (`T`, `R`,
   `IS_COMPLEX`; `NUMLEAN_FP64` for `double`, which makes the cache enable `cl_khr_fp64`) and cached per (source, options).
   Scalars are `Float32`, `Complex32`, `Float64` and `Complex64`.
7. **Byte-generic data movement.** `copySlice`, `copySliceSelf`, `swapSliceSelf` and `copyGather` move elements of any
   `ByteRepr` size (1, 2, 4, 8, 16 bytes or a byte loop); arithmetic kernels exist for `Float32` and `Complex32`.
8. **Layouts on the device.** Kernels take NumLean `Layout` data (offsets, extents, strides) as arguments: up to four axes
   after merging contiguous ones are one launch; more axes loop over the outer axes on the host (still asynchronous) or
   pack into a temporary. No layout falls back to per-element access.
9. **Counters.** The C runtime counts kernel launches, host syncs, bytes up and down, scalar transfers and allocations;
   the tests assert exact counts. See [Counters and profiling](#counters-and-profiling).
10. **Proof discipline.** The laws of the instances are proved from the logical bodies, with no law about floating-point
    arithmetic. A build-time audit (`Tests/OpenCLTests/Audit.lean`) checks that the library modules depend only on `propext`,
    `Classical.choice` and `Quot.sound` (no proof-escape markers), that runnable code does not touch the private model, and
    that every runnable definition is an extern or `implemented_by`; a run-time audit group checks every embedded kernel
    source for `FP_CONTRACT OFF` and for the absence of OpenCL atomics.

## API

All names are in namespace `NumLean` (the runtime in `NumLean.OpenCL`).

- **Device scalars.** `CL K` is the device type of a host scalar `K`: `CL Float32 = CLFloat32`, `CL Complex32 = CLComplex32`,
  `CL Float64 = CLFloat64`, `CL Complex64 = CLComplex64` (`class OpenCLType K KCL`). `OpenCLType.toDevice : K → CL K` and
  `OpenCLType.toHost : CL K → K` convert; literals, casts and the arithmetic of NumLean's classes are available: `ROps` on
  `CLFloat32`/`CLFloat64` (`+ - * /`, `⁻¹`, `sqrt`, `exp`, `max`, `abs`, …) and `RCOps`/`ComplexPairOps` on
  `CLComplex32`/`CLComplex64`.
- **Buffers.** `CLBuffer K` for every `ByteRepr K n`: `CLBuffer.ofBuffer : Buffer K → CLBuffer K` (upload),
  `CLBuffer.toBuffer` (blocking download), `size`, `uninit`, `replicate`, `push`, `pop`, `append`, `extract`, and the
  data-movement kernels above. `CLFloat32.replicate m x` fills a device buffer from a host or pending scalar.
- **Tensors.** `Tensor.ofHost : Float32^[I] → (CL Float32)^[I]` is one bulk upload and `Tensor.toHost` one blocking
  download (the fast path; the type to convert to comes from the expected type, e.g. `(Tensor.ofHost xH : (CL
  Float32)^[n])`).
  Types are written `CL K` and `(CL K)^[n]` (`Tensor (CL K) I` for other index types), never with the `outParam` `KCL` of
  `OpenCLType K KCL`; `KCL` appears only on `variable` lines, in instance headers and in the `…Raw` extern launchers (plan
  note, "Settled in the PR #2 review"). `OpenCLType (Tensor X I) (Tensor (CL X) I)` makes `CL (Float32^[n]) = (CL Float32)^[n]`.
- **NumLean's operators on `(CL Float32)^[n]`** (and the same on `(CL Complex32)^[n]`, `(CL Float64)^[n]`, `(CL Complex64)^[n]`): `x + y`, `x - y`, `-x`, `a • x`, `Axpy.axpy a x y`,
  `inner (CL Float32) x y`, `RNorm.rnorm x`, `Tensor.matVecMul A x`, `Tensor.vecMatMul x A`, `Tensor.matMul A B`,
  `Tensor.gather x map`, `Tensor.scatterAdd`, `Tensor.View.scatterAdd`, slices `x[2:7]&`, `A[1:5, 2:7]&`, `A[:, 3]&`,
  `A[2, :]&` with `InjectiveView.set`/`fill`, `reshape`, `reindex`. The scalar `a` may be a host scalar or a pending one.
- **The max and softmax family, as backend functions** (namespace `NumLean.CLTensor`, on `(CL Float32)^[n + 1]` and
  `(CL Float64)^[n + 1]`; the per-type definitions and host-image theorems are `CLTensor.F32.*` / `CLTensor.F64.*`, picked by
  the class `CLRealTensorOps`), a constant number of kernels with 0 syncs, 0 bytes up and 0 bytes down:
  - `CLTensor.maxEntry x : CL Float32` (2 launches, 2 allocations): **equal to `Tensor.maxEntry x` bit for bit**, NaN payloads
    and signed zeros included (`maxEntry_eq`, `Spec.tensorMax_eq_maxEntry_cl`: the order-preserving tree equals the sequential fold). The kernel picks the
    number of work-groups from the length (more for longer vectors, about 800 GB/s at 10⁸ elements on an RTX 5070 Ti), every
    choice being the same tree up to associativity (`Spec.maxTreeAt_eq_maxTree`), so the bits do not change.
  - `CLTensor.sumExpSub x m` (`Σ exp (x[i] - m)`, `m` host or pending; 2 launches, 2 allocations),
    `CLTensor.logSumExp x` (`m + log (sumExpSub x m)`, `m = maxEntry x`; 6 launches, 4 allocations) and `CLTensor.softmax x`
    (`exp (x[i] - m) / s`; 5 launches, 4 allocations for an exclusive `x`, 5 for a shared one): a tree sum and the device
    `exp`/`log`/`/`, so they agree with NumLean's `Rounding.*` only within the documented bounds (host-image theorems
    `toHost_sumExpSub`, `toHost_logSumExp`, `toHost_softmax`; tolerance tests).
  - **Routing.** Until NumLean has the `tensorMax` / op-code `map` hook (`NUMLEAN_GAPS.md`, "A vectorized element-wise `map`
    hook"), NumLean's generic `Tensor.maxEntry`, `Tensor.logSumExp` and `Tensor.softmax` stay per-element paths on the
    device. GPU code calls the `CLTensor.*` versions.

- **Device-resident lookup maps** (`NumLeanOpenCL/Data/CLTensor/Lookup.lean`): `CLLookupMap.ofHost map` uploads a
  NumLean `LookupMap m n` once (with its CSR by destination); `CLTensor.gather x dmap` (= `Tensor.gather x map`, 1 launch,
  1 allocation, **nothing uploaded per call**, unlike `Tensor.gather`'s `8m` bytes) and `CLTensor.scatterAdd dst dmap src`
  (the ordered fold `dst[map i] += src[i]`, deterministic per destination, no atomics; 1 launch, in place).

```lean
open NumLean Tensor

def demo (n : Nat) : IO Unit := do
  let xH : Float32^[n] := Tensor.ofFn fun i => Float32.ofNat i.val   -- build on the host
  let x : (CL Float32)^[n] := Tensor.ofHost xH                       -- 1 upload
  let y : (CL Float32)^[n] := (RNorm.rnorm x)⁻¹ • x                  -- on the device, no sync
  let s : CL Float32 := inner (CL Float32) x y                       -- a pending scalar
  let lam : Float32 := OpenCLType.toHost s                           -- 1 sync
  let back : Float32^[n] := Tensor.toHost y                          -- 1 sync
  IO.println s!"{lam} {back.data.size}"
```

## Device scalars

`CL K` is the device type of a host scalar `K`; logically a device scalar is the host value. At run time it is in one
of two states:

- **host**: the value is known on the host. Literals, casts, `toDevice` and every operation whose
  operands are all host give a host scalar: no kernel, no sync, no bytes up.
- **pending**: the result of a device command (`ofElem` of a device buffer, or any operation with a
  pending operand, which launches a one-work-item kernel). Nothing waits for it. An exclusive pending operand is
  overwritten in place by the result.

A scalar can be a kernel argument without a sync: `alpha`/`beta` of the tensor kernels are passed by value when host
(`2 • x` uploads nothing) and read from device memory when pending. Details: `ai/notes/opencl_backend_plan.md`,
"Phase 2 closing summary".

## Which operations are kernels

Counts are for operands on the device, an exclusive output (a shared output adds one allocation, a device copy; the
original is unchanged), `n > 0`; all have 0 syncs, 0 bytes down and 0 scalar transfers. They are asserted exactly by
`Tests/OpenCLTests/EndToEnd.lean` and `EndToEndMatrix.lean` (plan note, "Settled in Phase 6" (a), (b)).

| expression | launches | allocations | notes |
|---|---|---|---|
| `x + y`, `x - y`, `-x`, `a • x`, `Axpy.axpy a x y` | 1 | 0 | in place on the output (for `x + y` the left operand); `-x` and `x - y` use a host literal `-1`: 0 bytes up |
| the same with a pending `a = v[0]` | 1 | 1 | the allocation is the device-side copy `v[0]` |
| `((x + y) - z) + w` | 3 | 0 | |
| `inner (CL Float32) x y`, `tensorSum` | 2 | 2 | partial sums and the pending result; a fixed tree |
| `RNorm.rnorm x` | 3 | 2 | `sqrt` of the pending dot, in place |
| `(inner x y) • z + w` / `Axpy.axpy (inner x y) x y` | 4 / 3 | 2 / 2 | the scalar never reaches the host |
| `(RNorm.rnorm x)⁻¹ • x` | 5 | 2 | normalization on the device |
| `Tensor.matVecMul`, `vecMatMul`, `matMul` | 2 | 1 | the zero-filled output of NumLean's definition (`fill`) plus the GEMV/GEMM kernel; a wide GEMV (fewer than 512 rows of at least 4096 columns) splits rows over work-groups: 3 launches, 2 allocations; a GEMM with a small output (fewer than 64 tiles of 16×16) and a long inner dimension splits `k` (split-K): 3 launches, 2 allocations |
| `Tensor.gather x map` | 1 | 2 | the table is uploaded per call: `8m` bytes up |
| `Tensor.scatterAdd`, injective destination | 1 | 0 | |
| `Tensor.scatterAdd`, non-injective destination (row sums, all into one) | 1 | 3 | host-built CSR, `8·(2·ndest + 1 + N)` bytes up; no atomics |
| slices, `reshape`, `reindex`, `curry`, `uncurry` | 0 | 0 | views over the same storage |
| `InjectiveView.set` / `fill` | 1 / 2 | 0 / 1 | `copySlice`; `fill` first `replicate`s |
| `Tensor.replicate x` | 1 | 1 | |
| `Tensor.ofHost` / `Tensor.toHost` | 0 | 1 / 0 | one bulk transfer; `toHost` is one sync |

Element sizes, strides, transposes and broadcasts do not change these counts for up to four axes after merging; higher
ranks launch once per outer index (still asynchronous), and a GEMV/GEMM operand with several axes in a group is packed
first (extra allocations and launches, counted in the plan note).

**Per-element device paths (correct, but avoid them in loops).** They need no sync and no host traffic, but cost one
command and often one allocation per element:

| expression | cost on `(CL K)^[n]` | instead |
|---|---|---|
| `Tensor.ofFn`, `ofFn` | 1 allocation plus one staged write (host scalar) or device copy (pending scalar) per element | build the host tensor, `Tensor.ofHost` it |
| `View.extract` (NumLean's own path, not `TensorType`) | contiguous: 2 launches, 2 allocations; `k` elements otherwise: 0 launches, `1 + k` allocations | `InjectiveView.set`/`fill`, `copySlice` |
| `x[i]` / `x.set i v` in a loop, and nested `x[i]` (4 allocations per row, 2 per pair) | 1 allocation (`set` on an exclusive tensor: 0) and one command per access | slices and the kernels above |
| `Fin.foldl`/`ofFn` over `x[i]`: `Tensor.maxEntry`, `Tensor.logSumExp`, `softmax` | `O(n)` launches (999, 4001, 6999 launches on 1000 elements) | `CLTensor.maxEntry`, `CLTensor.logSumExp`, `CLTensor.softmax` (2, 6, 5 launches); NumLean's generic ones cannot route to them until the hook of `NUMLEAN_GAPS.md`, "A vectorized element-wise `map` hook", exists |
| `OpenCLType.toHost x[i]` per element | 1 allocation and **1 sync** each | one `Tensor.toHost` |
| `toArray` | one bulk download, 1 sync | only at the end of a computation |

There is no tensor-level element-wise `map`/`exp`/`abs` kernel yet; see `NUMLEAN_GAPS.md`.

## The sync model

One in-order queue. Externs enqueue and return, so the host runs ahead of the device. **Only observing a pending scalar or
reading a buffer waits**, with a blocking read that is counted and never memoized.

| syncs (1 each) | does not sync |
|---|---|
| `Tensor.toHost`, `CLBuffer.toBuffer`, `toArray` (one bulk download) | any arithmetic on scalars or tensors, `inner`, `rnorm`, `⁻¹`, `•`, `matVecMul`, `matMul`, `gather`, `scatterAdd`, slices, `set`, `fill` |
| `OpenCLType.toHost s` of a pending scalar | `OpenCLType.toHost` of a host scalar, `Tensor.ofHost`, `toDevice`, literals |
| `<`, `≤`, `==`, `if`/`decide` on them, `isNaN`, `isFinite`, `isInf`, `floorInt`, `cellIndex`, `toString`, `repr` of a pending scalar | `x[i]` (a pending scalar; reading it syncs) |
| `OpenCL.takeKernelTimes` (when profiling recorded something) | `CLFloat32.replicate m x` with a pending `x`, a pending scalar as `alpha` of a kernel |

Observing a pending scalar twice syncs twice. Freeing a buffer with commands in flight is safe.

The end-to-end tests assert this on every expression (plan note, "Settled in Phase 6" (a), (b)): the counters before
the readback are `hostSyncs = 0`, `bytesDown = 0`, `scalarTransfers = 0`, and the readback of a result is exactly one
sync (`4n` bytes down for a tensor; one sync, 4 bytes and one scalar transfer for a pending scalar; two reads, two syncs).

## Counters and profiling

**Fused multiply-add (opt-in).** `OpenCL.enableFMA : IO Unit` (before init) or `NUMLEAN_OPENCL_FMA=1` makes the
accumulations of `inner`/`tensorDot`, GEMV and GEMM use `fma(a, b, acc)`; `OpenCL.fmaEnabled` reports it. Still deterministic,
and allowed by the reductions' specification (NumLean's rounding bounds hold with or without FMA), but no longer bit-equal to
NumLean's host results; elementwise operations are unaffected. On an RTX 5070 Ti: `Float64` GEMM 188 → 656 GFLOP/s (consumer
fp64 units are FMA units), `Float32` GEMM about +11%.

**Transfer queue (opt-in, experimental).** `NUMLEAN_OPENCL_XFER=1` runs uploads of 4 MB or more on a second queue,
and the main queue waits for each with a barrier, so an upload overlaps with the commands enqueued before it (pooled target
buffers wait for a marker of their earlier owner's commands). Off by default: on an RTX 5070 Ti a streaming loop of 16 MB
uploads and 2048³ GEMMs (`lake exe openclBenchmark --stream`) gained about 2% (the host-side copy into page-locked memory
and the GEMM dominate), while uploads alone got slower.

**The buffer pool.** Plain device buffers are allocated in size classes, and a released buffer is kept for the next
allocation of its class (on some drivers the first use of a fresh buffer costs 100–250 µs, see the plan note, "Settled in
Phase 7" (f)); uploads go to such buffers by non-blocking writes, large ones through page-locked staging. The pool holds at
most a sixteenth of the device memory, or `NUMLEAN_OPENCL_POOL_BYTES` (bytes, suffix `K`/`M`/`G` allowed; `0` disables it).
Running out of device memory empties it first: an allocation or a command that fails for lack of memory frees the pool and is
retried once (drivers such as NVIDIA's report the failure at the first command that uses a buffer, not at its creation).
Requests above 1 MiB are rounded to a multiple of 64 KiB, smaller ones by at most 25%. `OpenCL.trimBufferPool : IO Unit`
frees the pool and `OpenCL.bufferPoolBytes : IO Nat` reports it. It changes no counter: `allocations` counts the buffers
requested, pooled or not.

`OpenCL.Counters` has the fields `kernelLaunches`, `hostSyncs`, `bytesUp`, `bytesDown`, `scalarTransfers` (transfers of a
single element) and `allocations` (device buffers allocated). `OpenCL.counters : IO Counters` reads them,
`OpenCL.resetCounters` zeroes them, and `OpenCL.withCounters act : IO (α × Counters)` returns the work done by `act`
(`Counters` has `Sub`, `BEq` and `Repr`).

```lean
let (r, d) ← OpenCL.withCounters (inside (fun x => (RNorm.rnorm x)⁻¹ • x) x)   -- d.kernelLaunches = 5, d.hostSyncs = 0
```

NumLean's operators are pure, so a closed expression is evaluated by the compiler wherever it likes. To count one, make
the operands runtime values and evaluate the expression inside the action, as the tests do (`inside` keeps its argument
in an `IO.Ref`; exclusive operands come out of an `IO.Ref` with `modifyGet`).

**Profiling** (opt-in, chosen before init). `OpenCL.enableProfiling : IO Unit` makes `init` create the queue with
`CL_QUEUE_PROFILING_ENABLE`; it must be called before OpenCL is initialised (an IO error otherwise, a no-op if profiling is
already on), and `OpenCL.profilingEnabled : IO Bool` says whether it is. From then on every kernel launch records an event,
and `OpenCL.takeKernelTimes : IO (Array KernelTime)` waits for them (one counted sync) and returns, per kernel name,
`{ name, launches, nanos }` summed from the events' `END − START`, clearing the list. Only kernel executions are timed:
copies, staged writes and reads are not, so device time is the sum of kernel execution times. With profiling off nothing
is recorded and the counters are exactly the same. `OpenCL.deviceInfo` shows whether profiling is on.

## Example: power iteration

`Examples/PowerIteration.lean` (`lake exe powerIteration [n [iterations [interval]]]`) runs the power method for a
symmetric matrix `H D H` (a Householder reflection and a diagonal with a known dominant eigenvalue `2.0`) on
`(CL Float32)^[n]` with NumLean's API only:

```lean
y := Tensor.matVecMul A x
λ := inner (CL Float32) x y            -- at reported iterates
x := (RNorm.rnorm y)⁻¹ • y             -- pending rnorm, pending inverse, `•` with a pending scalar
```

An iteration is 7 launches and 3 allocations and no sync; a report adds 2 launches, 2 allocations and the one `toHost`
(`n = 1024`, 200 iterations, a report every 20: `hostSyncs = 10` for 10 reported iterates, which the program checks). It
converges to the known eigenvalue and agrees with the same iteration on `Float32^[n]`; the device loop takes about
0.1–0.15 s against 0.3 s on the host. See the module documentation and the plan note, "Settled in Phase 6" (c).

## Benchmarks

`lake exe openclBenchmark [--quick]` (`Benchmarks/OpenCLBenchmark.lean`) times `Axpy.axpy`, `inner`, `Tensor.matVecMul`,
`Tensor.matMul`, `CLTensor.maxEntry`, `CLTensor.logSumExp` and `CLTensor.softmax` on `(CL Float32)^[…]` against NumLean's `Float32^[…]` (single-threaded Lean code on the host). GPU wall
time includes a final readback; device time comes from the profiling events. One full run on an Intel Core i7-1280P with
an Intel Iris Xe GPU (OpenCL 3.0 NEO), 2026-10-23, speedup = CPU / GPU wall:

| row | speedup |
|---|---|
| axpy `n = 10⁶` / `10⁷` | 12× / 5×  |
| dot `n = 10⁶` / `10⁷` | 6× / 9× |
| gemv `1000²` / `3162²` | 7× / 19× |
| gemm `256³` / `1024³` / `2048³` | 76× / 439× / 420× |
| `CLTensor.maxEntry` `n = 10⁶` / `10⁷` | 25× / 15× |
| `CLTensor.logSumExp` `n = 10⁶` / `10⁷` | 15× / 40× |
| `CLTensor.softmax` `n = 10⁶` / `10⁷` | 45× / 46× |
| axpy, dot, gemv at `n = 4096` | 0.13×, 0.02×, 0.02× (launch and readback bound; the GPU loses) |

The max tree reads at 9 GB/s at `n = 10⁷` (device time) against 48 GB/s for `tensorSum`: its contiguous chunk per lane is not
coalesced, the price of the order that makes it equal to `Tensor.maxEntry` (plan note, "Settled in the PR #2 review").

GEMM sustains about 150 GFLOP/s on the device (tile 16, no register blocking) against 0.3 GFLOP/s for NumLean's host GEMM.

**NVIDIA GeForce RTX 5070 Ti** (OpenCL 3.0 CUDA, AMD Ryzen 9 9950X3D host), 2026-11-06, after the tuning of Phase 7
(plan note, "Settled in Phase 7"); GPU wall / device µs per repetition, before → after the tuning:

| row | before (wall / device) | after (wall / device) | speedup CPU / GPU wall |
|---|---|---|---|
| axpy `n = 10⁶` / `10⁷` | 74 / 72, 1252 / 1043 | 14 / 7.4, 433 / 213 | 28× / 8× |
| dot `n = 4096` / `10⁶` / `10⁷` | 171 / 8, 360 / 11, 715 / 109 | 15 / 7, 24 / 17, 222 / 165 | 0.09× / 15× / 17× |
| gemv `1000²` / `3162²` | 85 / 23, 607 / 62 | 24 / 17, 89 / 25 | 14× / 40× |
| gemm `1024³` / `2048³` (device GFLOP/s) | 2486, 1623 | 9285, 11578 | 10600× / 19500× |
| `CLTensor.logSumExp` `n = 10⁶` / `10⁷` | 772 / 26, 1497 / 77 | 53 / 32, 135 / 75 | 84× / 324× |
| `CLTensor.softmax` `n = 10⁶` / `10⁷` | 935 / 87, 3226 / 722 | 49 / 29, 404 / 178 | 141× / 168× |
| axpy / dot f64 `n = 10⁷` | — | 783 / 431, 321 / 261 | 7× / 14× |
| gemv wide `1×10⁷` / `64×10⁶` (rows split over work-groups) | device ≈ 2000 / ≈ 3700 (one work-group per row) | 129 / 122, 597 / 534 | 29× / 40× |
| gemv f64 `3162²`, gemm f64 `1024³` | — | 228 / 168, 204 GFLOP/s (fp64 rate) | 20×, 470× |

The changes behind these: the layout index split without run-time-indexed private arrays (NVIDIA spilled them to local
memory), a register-blocked GEMM, a device-buffer pool (a fresh buffer costs 90–240 µs at first use on this driver) and
uploads through pooled buffers and page-locked staging. A host sync (blocking read) still costs about 100 µs on this
system, so tiny operations followed by a readback stay latency bound.
The method, the numbers and their caveats (one run, a host that scales its clock, the integrated GPU's clock gating on
short measurements) are in the plan note, "Settled in Phase 6" (e) and (f).

## Limitations

- **Device float semantics are taken to be the host's.** The logical model of a device scalar is
  the host `Float32`/`Complex32`, so the proofs are sound only relative to the assumption that the
  OpenCL device computes every float operation (including `/`, `sqrt` and transcendentals) exactly
  as the host CPU does. Hardware deviations are not handled yet. Kernels are built with
  `FP_CONTRACT OFF` and no fast-math options; bitwise comparisons with the host are reported by the
  tests but do not fail. See `ai/notes/opencl_backend_plan.md`, "Settled in Phase 2", (f).
- **Reductions are specified by NumLean's rounding laws, not by an order.** `tensorSum`, `tensorDot`, `inner`, `rnorm`,
  `tensorGemv` and `tensorGemm` satisfy `LawfulRoundingTensorRingOps`/`LawfulRoundingComplexTensorRingOps` (bounds valid for
  every summation order), and nothing more is provable about their values. The current kernels add GEMM terms and short
  GEMV rows in NumLean's order (bit for bit on the test devices), sums, dots and long rows in other fixed orders (within the
  bounds). There is no exact `LawfulTensorRingOps` instance (float sums are not the exact ones). `CLTensor.maxEntry` is
  still exactly `Tensor.maxEntry` (an order-preserving tree).
- **Scalar types.** `Float32`, `Complex32`, `Float64` and `Complex64` (the last two need `cl_khr_fp64`). The `CLTensor.*` max and
  softmax family is `Float32` only (a `Float64` version needs the binary64 version of `Spec/MaxFloat32.lean`). Data-movement
  kernels work for any `ByteRepr` element.
- **One device, one queue.** No streams, no multiple devices, no compiling of Lean lambdas to kernels (element-wise
  `map` over a tensor is a per-element path).
- **Scatter-add** takes affine layouts (NumLean's `TensorScatterAddOps`), not a `LookupMap`.

## Where to read more

- `ai/notes/opencl_backend_plan.md`: the brief, the design rules, and per phase the "Settled" decisions, the exact counts
  and the closing summaries. Phase 6: (a) end-to-end vector algebra, (b) matrices, gather, scatter-add and slices,
  (c) the power-iteration example, (d) queue profiling, (e)–(f) benchmark method and results, (g) the audit.
- `NUMLEAN_GAPS.md`: everything NumLean lacked or made awkward, each with a suggested API (a vectorized element-wise `map`
  hook, device-scalar-friendly binders, the zero-filled output of `matVecMul`/`matMul`, `View.extract`, ...).
- `Tests/OpenCLTests/`: one module per area, each documenting what it asserts; `Examples/`, `Benchmarks/`.
