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
- **NumLean** is, on this branch (`kernel-port`), a path dependency: a checkout of NumLean's branch `kernel-port` in the
  sibling directory `../NumLean-kp-stable`, built there (`../NumLean-kp-stable/.lake/build`; NumLean has no native
  library since its `8c116e30`); the other packages are in `.lake/packages` (it can be a link to the `.lake/packages` of a NumLean
  checkout of the same toolchain). When NumLean's branch is merged this returns to a git dependency of
  `github.com/scilean/NumLean` (private; SSH access needed for `lake update`), pinned to a tag that follows a Lean/Mathlib
  release or, between releases, to a full commit hash, which Lake builds in `.lake/packages/NumLean`. Bumping the pin is a
  deliberate, separate change. Lean code here is compiled with `-mfma -ffp-contract=off`, as NumLean requires of downstream
  packages.
- **Device selection.** The context, device and in-order queue are created on first use. The environment variable
  `NUMLEAN_OPENCL_DEVICE` chooses the device: unset or empty selects the first GPU, else the first CPU; only decimal
  digits is an index into `OpenCL.deviceNames` (strings `"platform / device"`); anything else is a case-insensitive
  substring of such a string (the first match). A value that matches no device makes `OpenCL.init` fail with an IO error
  that lists the devices.
- **Device tuning.** NumLean's generated kernels choose the groups of a reduction, the lanes of a row of `gemv` and
  the tiles of `gemm` by a table per device and scalar (`OpenCL.Tuning.current`, `NumLeanOpenCL/Kernel/Tuning.lean`;
  the default: the constants measured on an RTX 5070 Ti). **The tables are fixed when NumLeanOpenCL is built**: a
  literal map from devices to tables (`NumLeanOpenCL/Kernel/Tuning/Built.lean`), and a run uses the entry of the
  device it selects. `lake exe tuneOpenCL` measures the selected device and writes its table into
  `~/.cache/numlean/opencl/<device>/tuning-v1.txt`; `NUMLEAN_TUNING_OPENCL=native lake build` (or
  `NUMLEAN_TUNING=native`) bakes every table of that cache in, `NUMLEAN_TUNING_OPENCL=<file> lake build` one table for
  every device, `NUMLEAN_TUNING_OPENCL=<dir> lake build` the tables of `<dir>/opencl/*/`. Lake reads the setting in
  every `lake build` and rebuilds the module of the tables and its importers when it changes (a build without the
  variable goes back to the defaults); no program reads it. The device of a run is selected once per process
  (`NUMLEAN_OPENCL_DEVICE`), and the same selection is the device that runs and the device whose entry is used.
  Every table is lawful (NumLean proves the operations for every value); a table changes the order of the sums of
  the reductions and the tiles of the products. Data per device: `Benchmarks/Tuning/`.
- **Early errors.** `OpenCL.init : IO Unit` creates the context now and reports setup errors as IO errors;
  `OpenCL.deviceInfo : IO String` prints the platform, device, OpenCL version, whether fp32 division and square root
  are correctly rounded, whether the device has double precision (`fp64`), the compute units, the maximal work-group size,
  local memory, maximal allocation, base address alignment, whether queue profiling is on and its timer resolution.
- **Double precision.** `Float64`/`Complex64` arithmetic and tensor kernels need a device with `cl_khr_fp64` (NVIDIA and AMD
  GPUs, PoCL; not Intel's integrated GPUs). On a device without it the first such kernel stops the program with a message naming the
  device; data movement of 64-bit elements works everywhere. Consumer GPUs run `double` at a small fraction of the `float`
  rate: bandwidth-bound operations take about twice the `Float32` time, GEMM is bounded by the fp64 throughput.

```bash
lake build                                  # the library
lake test                                   # lists the OpenCL devices and runs all test groups
NUMLEAN_TEST_ONLY=EndToEnd lake test        # one group (Runtime, CLBuffer, …, Scalar64, …, RingMatrix, OrderedTreeSpec, KernelMap, DeviceMaxEntry, DeviceSoftMax, EndToEnd, EndToEndMatrix, Profiling, Audit; the kernel language: KernelCodegen, KernelExamples, KernelWorkGroups, KernelGemm, KernelFresh, KernelCx, …, 25 groups `Kernel*`, and RingGenerated; `NUMLEAN_TEST_ONLY='Kernel*'` runs the groups with that prefix)
NUMLEAN_OPENCL_DEVICE=0 lake test           # a device by index (see OpenCL.deviceNames)
lake exe powerIteration [n [iterations [interval]]]   # defaults 1024 200 20
lake exe openclBenchmark [--quick]          # the benchmark; --quick runs the smallest sizes (about 2 s)
lake exe kernelBenchmark [--quick]          # generated kernels against the hand-written ones (axpy, dot, sum, gemv, gemm)
lake exe ringBenchmark [--quick] [--only Float32] [--sides hand,gen]   # the tensor algebra, hand-written and generated, 4 scalars
Benchmarks/cublas/build.sh && Benchmarks/cublas/cublas_bench             # the cuBLAS reference (needs the CUDA toolkit)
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
   Pure-API errors (out of device memory, a failed kernel build, a runtime that cannot start) stop the program with the
   OpenCL error name (`lean_internal_panic`, exit code 1): a pure function has no value that its logical body describes to
   return instead.
5. **Determinism.** Kernels have no floating-point atomics, no dependence on work-group size or scheduling, are compiled with
   `FP_CONTRACT OFF`, and use no fast-math options. Every order of operations is a function of the tensor shapes only
   (never of the device or the work-group size), so repeated runs give identical bits. The elementwise operations and
   scatter-add is exact. The tensor algebra is NumLean's kernel language, whose logical body is the kernel's
   reference semantics (`Kernel.evalTensor`): the order of every sum is fixed by NumLean's kernels (lanes and a
   halving tree, `fma` where the kernel calls it), and the instances `LawfulRoundingTensorRingOps (CLBuffer K) (CL K)`
   (`Float32`, `Float64`) and `LawfulRoundingComplexTensorRingOps` (`Complex32`, `Complex64`) are NumLean's theorems
   (`Kernel/RingInstance.lean`). The hand-written reference kernels (`HandWritten/`) have admissible values
   (`Data/Ring/Admissible.lean`) and their own rounding laws (`HandWritten/Ring/Rounding.lean`).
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
- **The kernel language on the device** (`NumLeanOpenCL/Kernel/`, part of `NumLeanOpenCL`): the instances
  `KernelOps (CL Float32)` and `KernelOps (CL Float64)` of NumLean's kernel language (`NumLean/Kernel/`, namespace
  `NumLean.KernelLang`). `Kernel.run`, `runInPlace`, `runAll`, `runAllInPlace`, `runNew`, `runAllNew`,
  `runInPlaceArr`, and with them `ElemKernel.run`, `StoreKernel.run` (of any output type) and the operations of
  `NumLean/Kernel/Ops/`, on tensors of `CL K` and of `SmallTensor (CL K) s`
  are **one launch of NumLean's generated OpenCL** (`Kernel.toOpenCL`): the text is generated once per kernel,
  precision, integer width and storage of the integer buffers, and built once by the program cache; the arguments
  are bound from the roles of `Kernel.launchSig`; every output is stored into the device buffer of its tensor, in
  place when the launch holds its only reference (else a device copy first), and an update in place reads and
  stores into the one buffer: 1 launch, 0 allocations, 0 syncs. A launch into a fresh output (`Kernel.runNew`) is
  one allocation and one launch; the output is filled with zeros first (one fill on the device) only when the
  driver cannot tell that every scalar is stored (per-element kernels and the reductions over lanes need none).
  `Kernel.deviceWidth` decides per launch between 32-bit integers, 64-bit integers (both proved exact by NumLean's
  `Kernel.launchWidth` or `Kernel.launchWidthAt`) and the semantics itself on device tensors (correct, slow): **a
  launch without generated code stops the program** with a message that says why (a codegen issue, by name; too many
  axes; a work-group larger than the device allows; integers not stored as machine integers; no integer width),
  unless `NUMLEAN_ALLOW_SEMANTICS=1` is set, which runs the semantics (sound, slow; NumLean's
  `Kernel/Run/Semantics.lean`; tested by the group `SemanticsStop`); a launch that NumLean's `Kernel.launchInBounds` accepts runs the code without bounds
  tests (`Kernel.deviceAllIn`). Buffers of integers are host buffers (uploaded per launch) or stay on the device
  (`AnyBuf.ofCLInt32`, …, `AnyBuf.toDevice`, `Ins.toDevice`); give an index buffer its exact range for 32-bit
  launches (`AnyBuf.ofInt32Ranged` before `toDevice`, or `AnyBuf.ofCLInt32Ranged`).
  Logically a launch is `Kernel.evalTensor`; **what is trusted is stated once, in `NumLeanOpenCL/Kernel/Run.lean`**.
  What running the generated code found: `ai/notes/codegen_opencl_findings.md`; the generated kernels against the
  hand-written ones of this library: `ai/notes/generated_kernels_migration.md`.
- **The tensor algebra is NumLean's kernel language** (`NumLeanOpenCL/Kernel/RingInstance.lean`, `Kernel/Ring.lean`,
  `Kernel/Complex.lean`, `Kernel/Scatter.lean`): the instances `TensorRingOps (CLBuffer K) (CL K)` of the four
  scalars are `NumLean.KernelLang.deviceRingOps32`, `deviceRingOps64` (NumLean's `tensorRingOpsOfKernels`) and
  `deviceCxLanes32`, `deviceCxLanes64` (NumLean's `Cx.tensorRingOpsLanes` on device buffers read as buffers of
  `real[2]` on the same `cl_mem`), with NumLean's rounding laws (`LawfulRoundingTensorRingOps`,
  `LawfulRoundingComplexTensorRingOps`); the instances `TensorScatterAddOps` are NumLean's ordered scatter-add
  (`Ops.scatterAddRed`, exact), with the hand-written kernel only where NumLean has none. The kernels fuse (`fma`)
  and add in the order of NumLean's lanes: on floats the results are within NumLean's rounding laws, not those of
  NumLean's generic loops bit for bit. The complex matrix products are register-blocked with **fused sums**
  (`Cx.tensorRingOpsLanes … (fused := true)`: four chains of `fma` per entry, `Cx.fusedDot`), within the rounding
  law of `LawfulRoundingComplexTensorRingOps` (NumLean's `Ops.Lemmas.cgemmNewLF_error_le`, `cgemmLF_error_le`).
- **The hand-written kernels are a reference for optimisation, not an implementation** (`NumLeanOpenCL/HandWritten/`:
  `HandWritten.tensorRingOps`, `opencl/ring.cl`, `reduce.cl`, `gemv.cl`, `gemm.cl`): no instance uses them; they are
  built, tested for correctness (`RingElementwise`, `RingReduce`, `RingGemv`, `RingGemm`, …) and measured against the
  generated kernels and cuBLAS (`lake exe ringBenchmark`, `ai/notes/kernel_benchmarks.md`: the gaps are the
  optimisation backlog; `ai/notes/generated_kernels_migration.md`). `attribute [local instance 20000]
  NumLean.HandWritten.tensorRingOps` computes with them in a file.
- **Kernels given as text** (`NumLeanOpenCL/Unsafe/Launch.lean`, imported explicitly): `CLBuffer.launchRaw` builds a
  kernel from its whole source text through the program cache (once per text) and launches it on device buffers
  (outputs written in place when exclusive, inputs borrowed, scalars by value; 1 launch, 0 syncs);
  `CLBuffer.launchArgs` is the same launch with the arguments in a given order, where one buffer may be several
  arguments (the launch of the kernel language); `memoFor` keeps what a driver computes once per kernel (found by
  the address of the kernel object, or by its structure); `CLBuffer.kfast` (with `kfastRegister`, `kfastDecide`)
  makes a launch of the kernel language in C from its Lean objects, for the launches whose plan and decision the
  driver in Lean has handed to the runtime (the host cost of a generated launch is then that of a hand-written
  one). They are `unsafe` and have no logical model: the caller owns the kernel's bounds, races and result.
- **Element-wise maps and map-reductions as kernels** (NumLean's `TensorKernelOps` / `ComplexTensorKernelOps`,
  `NumLeanOpenCL/Data/Kernel/`): `x.map f`, `Tensor.zipWith f x y`, `x.mapMax f`, `x.mapSum f` on `(CL Float32)^[n]`,
  `(CL Float64)^[n]`, and `x.cmap`, `czipWith`, `cmapMax`, `cmapSum` on `(CL Complex32)^[n]`, `(CL Complex64)^[n]`. NumLean's
  `compile_map` turns `f` into a `MapExpr` (`ComplexMapExpr`), and **every method is a kernel of NumLean's language**
  (complex trees on the parts of the entries): a map or zip is **1 launch** (in place when the input is exclusive),
  exactly `Vector.tensorMap f` in the model of the device scalars (complex maps: NumLean's complex formulas operation by
  operation); `mapMax` is the fold of the maximum by segments on two levels, **exactly the host's left fold** (proved:
  `ROps.max` is associative on the device scalars, `Spec/MaxFloat32.lean`; NaN payloads and signed zeros included);
  `mapSum` is the device's sum of the tree (within NumLean's rounding bounds), with the tree evaluated where the
  lanes load the entries (`Ops.mapSumByLanes`: the same value as the device's sum of the gathered tree, without the
  gather); `cmapSum` is a gather of the real tree and the device's sum; 0 syncs. Captured scalars
  are kernel parameters. NumLean's own `Tensor.maxEntry`, `sumExpSub`, `logSumExp` and `softmax` are built on these
  and so run on the device as they are. The hand-written kernels of `opencl/kmap.cl`, `kcmap.cl` are a reference
  (`HandWritten/Map.lean`, `HandWritten/ComplexMap.lean`).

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

**Elementary functions of a scalar** (`exp`, `log`, `sin`, `cos`, `tan`, the hyperbolic and inverse functions, `exp2`,
`log2`, `log10`, `cbrt`, `pow`, `atan2`, `npow`/`zpow` of `CLFloat32`/`CLFloat64`; `exp`, `log`, the trigonometric and
hyperbolic functions, `pow` and `arg` of `CLComplex32`/`CLComplex64`) have the host's function as their logical body
(`(CLFloat32.exp a).toHost = Float32.exp a.toHost`). Where they run is chosen once per process by the environment
variable `NUMLEAN_OPENCL_SCALAR_FN`, read at run time (`NumLean.scalarFnOnDevice`, `Data/Scalar/Basic.lean`). The
default is sound for the scalars; **`device` is an explicitly unsound opt-in**: the scalar results then differ from the
CPU's, and from their logical bodies, in the last bit on some arguments.

| `NUMLEAN_OPENCL_SCALAR_FN` | where | host operand | pending operand | bits |
|---|---|---|---|---|
| unset (default), or anything but `device` | the host's C library | no OpenCL call (`exp` and read back: 37 ns) | read back first: 1 sync, no launch | the host's, the logical body |
| `device` (unsound) | the device's OpenCL built-in | 1 launch, a pending result (`exp` and read back: 10 µs) | 1 launch, no sync | the device's, those of a kernel; not the logical body |

Either way the result does not depend on where the operand lives (one function per process and machine). A device
kernel that calls an elementary function (`x.map fun v => ROps.exp v`, `softmax`, the `exp`/`log`/… primitives of a
kernel) always runs on the device with the device's built-ins: a tensor map never moves to the host. No standard fixes
the last bit of these functions, and a device's differs from the host's C library on some arguments, so **by default a
scalar `ROps.exp x` and the same `exp` in a kernel may differ in the last bit** (in the device mode the scalar matches
the kernel and differs from its logical body instead). This is a known unsoundness, see Limitations.

## Which operations are kernels

Counts are for operands on the device, an exclusive output (a shared output adds one allocation, a device copy; the
original is unchanged), `n > 0`; all have 0 syncs, 0 bytes down and 0 scalar transfers. They are asserted exactly by
`Tests/OpenCLTests/EndToEnd.lean` and `EndToEndMatrix.lean` (plan note, "Settled in Phase 6" (a), (b)).

| expression | launches | allocations | notes |
|---|---|---|---|
| `x + y`, `x - y`, `-x`, `a • x`, `Axpy.axpy a x y` | 1 | 0 | in place on the output (for `x + y` the left operand); `-x` and `x - y` use a host literal `-1`: 0 bytes up |
| the same with a pending `a = v[0]` | 1 | 1 | the allocation is the device-side copy `v[0]` |
| `((x + y) - z) + w` | 3 | 0 | |
| `inner (CL Float32) x y`, `tensorSum` | 1 (2 from `2^14` entries) | 1 (2) | NumLean's lanes into a fresh output, which is the pending result |
| `RNorm.rnorm x` | 2 | 1 | `sqrt` of the pending dot, in place |
| `(inner x y) • z + w` / `Axpy.axpy (inner x y) x y` | 3 / 2 | 1 / 1 | the scalar never reaches the host: a pending `real` parameter of a generated kernel is read on the device |
| `(RNorm.rnorm x)⁻¹ • x` | 4 | 1 | normalization on the device |
| `Tensor.matVecMul`, `vecMatMul`, `matMul` | 1 | 1 | one launch into a fresh output that it stores entirely (`Ops.gemvNewByLanes`, `Ops.gemmNew`: operands read through their layouts, nothing gathered or filled) |
| `TensorRingOps.tensorGemm` with a batch | 2 | 1 | the fresh product of the whole batch (one launch of `gemmRegB`), then its update into `C` |
| `x.map f`, `Tensor.zipWith f x y` (and `cmap`, `czipWith`) | 1 | 0 | the kernel of `f`'s tree, in place |
| `x.mapMax f` (and `cmapMax`, `cmapSum`) | 3–6 | 2–3 | the segments (or the gather) and the pending result |
| `x.mapSum f` | 1–2 | 1–2 | the lanes with the tree at the loads (one group below `2 ^ 15` entries), then the sum of the groups |
| `Tensor.maxEntry`, `sumExpSub` / `logSumExp` / `softmax` | 2 / 2 / 6 / 6 | 2 / 2 / 4 / 4 | NumLean's definitions on the kernel maps |
| `Tensor.gather x map` | 1 | 2 | the table is uploaded per call: `8m` bytes up |
| `Tensor.scatterAdd`, injective or not (row sums, all into one) | 1 | 0 | NumLean's `scatterRedN`: one work item per destination, its contributions in order; no atomics (where NumLean's plan does not apply, the hand-written kernel: a host-built CSR, 3 allocations) |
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
| `Fin.foldl` over `x[i]`, `Tensor.ofFn fun i => f x[i]` | `O(n)` launches | `x.map f`, `x.mapSum f`, `x.mapMax f` (one or two kernels) |
| `OpenCLType.toHost x[i]` per element | 1 allocation and **1 sync** each | one `Tensor.toHost` |
| `toArray` | one bulk download, 1 sync | only at the end of a computation |

Element-wise code is `x.map f` (and the other kernel maps above), not `Tensor.ofFn fun i => f x[i]`.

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

## Tasks and threads

The runtime may be used from many Lean tasks at once (`Tests/OpenCLTests/Concurrent.lean` runs every kind of
operation from eight tasks against a sequential run, bit for bit; ThreadSanitizer finds no race on the runtime's
state).

* **One in-order queue.** Every task enqueues on the same queue, which is what makes it safe: a command of a later
  operation runs after every command enqueued before it, whichever task enqueued it, so a buffer is never read before
  the write that made it, and a pooled buffer is never reused while its earlier owner's commands are pending. The
  price: a blocking read (`toHost`, observing a pending scalar) waits for **all** work enqueued before it, also the
  other tasks' work.
* **Shared objects.** A tensor, a `CLBuffer` or a pending scalar shared with another task is marked multi-threaded by
  Lean, so it is never exclusive: an operation that would write it in place copies it first (on the device), and
  the other holders keep their values. A buffer of one task alone is still updated in place.
* **Kernels and programs.** The lookup of a kernel that exists takes no lock (`c/numleanopencl_programs.c`); a program
  is built once, without holding the lock of the cache, so a task that launches a built kernel never waits for
  another task's build (on PoCL a launch during builds took up to 220 ms before, 0.07 ms now; the NVIDIA driver
  itself holds enqueues back during parts of a build). A `cl_kernel` shared by several tasks is launched under its own
  mutex (`clSetKernelArg` and the enqueue together).
* **Requests before init.** `OpenCL.enableProfiling` and `OpenCL.enableFMA` are serialised with the first
  initialisation: when another task initialises OpenCL at the same time, the request either reaches it or fails with
  an IO error; it never returns success while being ignored.
* **Counters are process-wide.** `OpenCL.counters`, `withCounters`, `programBuilds` and `takeKernelTimes` count the
  work of every task: a check of exact counts is valid only while no other task uses the device.

## Counters and profiling

**Fused multiply-add (opt-in, hand-written kernels only).** `OpenCL.enableFMA : IO Unit` (before init) or
`NUMLEAN_OPENCL_FMA=1` makes the accumulations of the hand-written reductions, GEMV and GEMM (`NumLeanOpenCL/HandWritten/`,
`c/numleanopencl_ring.c`) use `fma(a, b, acc)`; `OpenCL.fmaEnabled` reports it. No instance of the library uses those
kernels (the instances are NumLean's generated kernels, whose `fma`s are in the kernels themselves), so the variable
changes no result of the instances; it changes the bits of `HandWritten.tensorRingOps`, within the rounding bounds. On an
RTX 5070 Ti the hand-written `Float64` GEMM went from 188 to 656 GFLOP/s (consumer fp64 units are FMA units), `Float32`
about +11%.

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
(`Counters` has `Sub`, `BEq` and `Repr`). The counters are process-wide: under concurrency `withCounters` also counts
the other tasks' work.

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

**The current measurements are in `ai/notes/kernel_benchmarks.md`** (`lake exe ringBenchmark`): the instances of
the library (NumLean's kernel language) against the hand-written reference kernels and cuBLAS, four scalars, with
the gaps that remain and their diagnoses. The history below is of the hand-written kernels, which were the
instances until 2026-11-22.

`lake exe openclBenchmark [--quick]` (`Benchmarks/OpenCLBenchmark.lean`) times `Axpy.axpy`, `inner`, `Tensor.matVecMul`,
`Tensor.matMul`, `Tensor.maxEntry`, `Tensor.logSumExp` and `Tensor.softmax` on `(CL Float32)^[…]` against NumLean's `Float32^[…]`
(single-threaded Lean code on the host); `--family` runs only the last three. GPU wall
time includes a final readback; device time comes from the profiling events. One full run on an Intel Core i7-1280P with
an Intel Iris Xe GPU (OpenCL 3.0 NEO), 2026-10-23, speedup = CPU / GPU wall:

| row | speedup |
|---|---|
| axpy `n = 10⁶` / `10⁷` | 12× / 5×  |
| dot `n = 10⁶` / `10⁷` | 6× / 9× |
| gemv `1000²` / `3162²` | 7× / 19× |
| gemm `256³` / `1024³` / `2048³` | 76× / 439× / 420× |
| `CLTensor.maxEntry` `n = 10⁶` / `10⁷` (retired in Phase 10) | 25× / 15× |
| `CLTensor.logSumExp` `n = 10⁶` / `10⁷` (retired) | 15× / 40× |
| `CLTensor.softmax` `n = 10⁶` / `10⁷` (retired) | 45× / 46× |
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
| `CLTensor.logSumExp` `n = 10⁶` / `10⁷` (retired in Phase 10) | 772 / 26, 1497 / 77 | 53 / 32, 135 / 75 | 84× / 324× |
| `CLTensor.softmax` `n = 10⁶` / `10⁷` (retired) | 935 / 87, 3226 / 722 | 49 / 29, 404 / 178 | 141× / 168× |
| axpy / dot f64 `n = 10⁷` | — | 783 / 431, 321 / 261 | 7× / 14× |
| gemv wide `1×10⁷` / `64×10⁶` (rows split over work-groups) | device ≈ 2000 / ≈ 3700 (one work-group per row) | 129 / 122, 597 / 534 | 29× / 40× |
| gemv f64 `3162²`, gemm f64 `1024³` | — | 228 / 168, 204 GFLOP/s (fp64 rate) | 20×, 470× |

**Phase 10** (2026-11-19, same machine, load about 2.5 from another user's process on another core; device µs, median):
the backend's `CLTensor` family against NumLean's own functions on the kernel maps, before the former was retired —
`maxEntry` `10⁶` / `10⁷`: 16.3 / 23.9 against 16.5 / 24.1; `logSumExp`: 39.8 / 66.5 against 40.2 / 66.1; `softmax`: 46.4 /
172.8 against 52.4 / 212.2 (NumLean's algorithm makes three passes over memory, `NUMLEAN_GAPS.md`).

The changes behind these: the layout index split without run-time-indexed private arrays (NVIDIA spilled them to local
memory), a register-blocked GEMM, a device-buffer pool (a fresh buffer costs 90–240 µs at first use on this driver) and
uploads through pooled buffers and page-locked staging. A host sync (blocking read) still costs about 100 µs on this
system, so tiny operations followed by a readback stay latency bound.
`Float32` GEMM after Phase 11 (device TFLOP/s, exact / with `OpenCL.enableFMA`): `2048³` 18.6 / 31.5, `4096³` 19.8 / 32.9
(`gemm_rc`, unit-stride aligned operands; cuBLAS SGEMM in strict FP32: 35.7), `2047³` 17.4 / 25.9 and `4095³` 18.3 / 26.8
(`gemm_rg`, any shape and strides; before it 13.0 / 14.8 and 13.1 / 15.1). Same bits as NumLean's sequential fold.
The method, the numbers and their caveats (one run, a host that scales its clock, the integrated GPU's clock gating on
short measurements) are in the plan note, "Settled in Phase 6" (e) and (f).

## Limitations

- **The device's elementary functions are a known unsoundness.** The semantics of a device kernel is NumLean's
  reference at the scalar `CL K`, whose `exp`, `log`, `sin`, `cos`, `pow`, … are the host's functions (the logical bodies
  of the scalar functions), but a device kernel computes them with the OpenCL built-ins, which differ from the host's C
  library in the last bit on some arguments (an NVIDIA GPU and PoCL: `Tests/OpenCLTests/Forged.lean` counts 54 of 256
  values of `exp(x) + sin(x) * cos(x) + log(x * x + 1)`, 20 of 48 elementary functions of literals at `Float32`). A
  `native_decide` that compares such a kernel with its semantics can prove `False` (NumLeanNativeFalse `device/exp`,
  `device/log`, `device/sin`, `device/cos`). With `NUMLEAN_OPENCL_SCALAR_FN=device` the scalar functions are wrong in the
  same way instead of the kernels' being inconsistent with them (`CLFloat32/exp`, …). Accepted (owner, 2026-11-23: an
  inconsistency, documented, rather than non-determinism or tensor maps on the host); correctly rounded `exp`/`log`
  shared by host and device would close it.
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
  bounds). There is no exact `LawfulTensorRingOps` instance (float sums are not the exact ones). The kernel map `mapMax`
  (and so `Tensor.maxEntry`) is exactly the host's left fold (the fold by segments, `ROps.max` being associative).
- **Kernel maps are not lawful.** There is no `LawfulTensorKernelOps` / `LawfulComplexTensorKernelOps` instance: the
  sums add in the device's order. The maps, zips and maxima are exactly the laws in the model of the device scalars
  (`CLKernel.Lemmas.toVector_tensorMap32`, `tensorMapMax_eq_foldl32`, …); except for the device's `exp`, `sin`, `log`, …,
  which are the host's functions in the model and the device's built-ins at run time (the first limitation).
- **Scalar types.** `Float32`, `Complex32`, `Float64` and `Complex64` (the last two need `cl_khr_fp64`), for the algebra and
  the kernel maps alike. Data-movement kernels work for any `ByteRepr` element.
- **One device, one queue.** No streams, no multiple devices. Lean lambdas become kernels only through NumLean's
  `compile_map` (the operations of `MapExpr`: no element index, array reads or branches in a map).
- **Scatter-add** takes affine layouts (NumLean's `TensorScatterAddOps`), not a `LookupMap`.

## Where to read more

- `ai/notes/opencl_backend_plan.md`: the brief, the design rules, and per phase the "Settled" decisions, the exact counts
  and the closing summaries. Phase 6: (a) end-to-end vector algebra, (b) matrices, gather, scatter-add and slices,
  (c) the power-iteration example, (d) queue profiling, (e)–(f) benchmark method and results, (g) the audit.
- `NUMLEAN_GAPS.md`: what NumLean still lacks or makes awkward, each with a suggested API (the passes of `softmax`,
  device-scalar-friendly binders, `View.extract`, a device-resident `LookupMap`, ...), and the gaps NumLean has closed.
- `ai/notes/codegen_opencl_findings.md`, `ai/notes/generated_kernels_migration.md`, `ai/notes/kernel_benchmarks.md`: the
  kernel language on the device, the state of the replacement of the hand-written kernels, and the timings (hand-written,
  generated, cuBLAS) with the requests to NumLean.
- `Tests/OpenCLTests/`: one module per area, each documenting what it asserts; `Examples/`, `Benchmarks/`.
