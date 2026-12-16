# Design overview

NumLeanOpenCL runs NumLean's tensors on an OpenCL device. This document states the rules the library is built on,
how its parts fit together, and its limitations. The other documents of `docs/design/` go into one area each:

- `device-scalars.md`: the device scalars `CL K`, host and pending, and the elementary functions.
- `kernels.md`: the driver of NumLean's kernel language on the device, which runs every instance of the library.
- `runtime.md`: the C runtime: the device, the program cache, buffers and the pool, transfers, threads, counters.
- `tuning.md`: the tuning tables of the device kernels, fixed when the library is built.
- `hand-written.md`: the hand-written OpenCL kernels, kept as a reference for the generated ones.

## Terms

- A **host scalar** is a value of `Float32`, `Float64`, `Complex32` or `Complex64`. Its **device scalar** is
  `CL K` (`CLFloat32`, `CLFloat64`, `CLComplex32`, `CLComplex64`), given by the class `OpenCLType K KCL`.
- A **device buffer** `CLBuffer K` is a buffer of elements of `K` in device memory.
- A **device tensor** is a tensor of device scalars, `(CL K)^[n]` or `Tensor (CL K) I`. Its storage is a
  `CLBuffer K`.
- The **logical model** of a run-time object is the Lean value that the theorems talk about. The model of a
  `CLBuffer K` is NumLean's host `Buffer K`; the model of a device scalar is its host value.
- A **sync** is a blocking read: the host waits for the device.

## Design rules

The rules are numbered; comments in the sources refer to them as "design rule N".

1. **A device buffer is logically a host buffer.** `CLBuffer K` is a structure with one private field, the model
   `Buffer K`. Lean represents a structure with one field as that field, so at run time the value is the external
   object of the C runtime (a `cl_mem` with its sizes). The model and the constructor appear only in logical
   bodies and proofs. Every function on `CLBuffer` that runs is an `@[extern]`, or `@[implemented_by]` an
   implementation that calls only externs. Every extern also accepts a host `ByteArray` where it expects a device
   buffer and uploads it: a logical body that leaks into compiled code is slow, not a crash.
2. **A device scalar is a host value or a pending device result.** Logically it is its host value. At run time it
   is either *host* (the value is known on the host) or *pending* (a one-element device buffer that a command
   writes). Which state a scalar is in depends only on the data flow, never on timing: a pending scalar never
   becomes host, and the runtime never polls the device. A kernel argument that is a device scalar is passed by
   value when it is host and read from device memory when it is pending, so a reduction followed by a scaling with
   its result never goes through the host. See `device-scalars.md`.
3. **The storage of a device tensor is chosen by its element type.** `ArrayType (CLBuffer K) (CL K)` and
   `HasDefaultFlatRepr (CL K) (CLBuffer K)`: a `(CL K)^[n]` is a `Tensor` over a `CLBuffer K`, and `x[i]` is a
   device-side copy of one element, a pending scalar. No change to NumLean is needed for this.
4. **One in-order queue, pure functions, lazy initialization.** One process-wide context and in-order command
   queue, created on first use. Externs enqueue commands and return; data dependencies need no events, because
   the queue runs commands in order. An operation writes into its argument's buffer when it holds the only
   reference to it, and allocates otherwise. A pure function that fails (no device memory, a kernel that does not
   build, a runtime that does not start) panics with the OpenCL error name: it has no value to return that its
   logical body describes.
5. **Kernels are deterministic.** No floating-point atomics, no dependence on the work-group size or on
   scheduling, `#pragma OPENCL FP_CONTRACT OFF` in every source, no relaxed-math build options. The order of the
   floating-point operations of a kernel is a function of the tensor shapes and of the build (the tuning table of
   the device, `tuning.md`), so repeated runs give the same bits. The operations whose result depends on an order
   (sums, dot products, matrix products) promise NumLean's rounding laws, which hold for every order; the others
   compute their logical body exactly in the model.
6. **Kernel sources are embedded and generic in the scalar.** The hand-written sources `opencl/*.cl` are compiled
   into the native library at build time and never read from a path at run time. One source per kernel family is
   built per scalar with `-D` options (`T`, `R`, `IS_COMPLEX`; `NUMLEAN_FP64` for double precision). The generated
   kernels are text that NumLean's code generator prints. The program cache builds each program once per process.
7. **Data movement is byte-generic.** The hand-written copy kernels move elements of any `ByteRepr` size.
8. **Layouts are honoured on the device.** Kernels take NumLean's layout data (offset, extents, strides) as
   arguments. No layout falls back to a per-element path.
9. **No per-element host traffic on the algebra paths.** The C runtime counts launches, syncs, bytes moved,
   single-element transfers and allocations, and the tests assert the exact counts of the operations.
10. **No axioms, no `sorry`.** The laws of the instances are proved from the logical bodies. The audit
    (`Tests/OpenCLTests/Audit.lean`) checks that the audited modules depend only on `propext`, `Classical.choice`
    and `Quot.sound`, that code that runs does not touch the private models, and that every definition that runs
    is an extern or has an `@[implemented_by]` body. The audited modules are `NumLeanOpenCL.Runtime`,
    `Data.*`, `Spec.*` and `Kernel.*`; `HandWritten.*` and `Unsafe.*` are not audited.

## How the parts fit together

- **The runtime** (`NumLeanOpenCL/Runtime.lean`, `c/numleanopencl_runtime.c`): the device, the queue, the
  counters, profiling. See `runtime.md`.
- **Device buffers** (`NumLeanOpenCL/Data/CLBuffer/`): `CLBuffer K` and its externs (upload, download, size,
  `push`, `pop`, `append`, `extract`, the copies).
- **Device scalars** (`NumLeanOpenCL/Data/Scalar/`): `CL K`, NumLean's scalar classes on them, and their rounding
  laws (`Data/Scalar/Rounding.lean`), which are the host scalar's.
- **Device tensors** (`NumLeanOpenCL/Data/Tensor/`): the storage instances of rule 3, and `Tensor.ofHost`,
  `Tensor.toHost`, the bulk transfers.
- **The kernel language on the device** (`NumLeanOpenCL/Kernel/`): the instances `KernelOps (CL Float32)` and
  `KernelOps (CL Float64)` of NumLean's kernel language, and through them **every instance of the tensor
  interfaces** of the four device scalars: `TensorRingOps` (`Kernel/RingInstance.lean`), `TensorScatterAddOps`
  (`Kernel/Scatter.lean`), `TensorType` (`Kernel/Copy.lean`). The element-wise
  maps (`Tensor.map`, `zipWith`, `mapSum`, `mapMax`) are launches of NumLean's own and need no instance. See
  `kernels.md`.
- **The hand-written kernels** (`NumLeanOpenCL/HandWritten/`, `NumLeanOpenCL/Data/Ring/`, `opencl/`, the C
  wrappers in `c/`): a reference for the generated kernels, measured against them, and the fall-back of the
  scatter-add where NumLean has no kernel. See `hand-written.md`.
- **Specifications** (`NumLeanOpenCL/Spec/`): the orders in which the hand-written reductions add, and the
  associativity of `ROps.max` on `Float32` and `Float64`, which makes the device maximum the left fold.
- **Lookup maps on the device** (`NumLeanOpenCL/Data/CLTensor/Lookup.lean`): `CLLookupMap`, a NumLean
  `LookupMap` uploaded once, for gathers and scatter-adds that upload nothing per call.
- **Launches of kernel text** (`NumLeanOpenCL/Unsafe/Launch.lean`): `unsafe` launches of a kernel given as source
  text, with no logical model. The driver of the kernel language uses them from its `Internal/` modules; the module
  is outside the audit, and a caller takes over the soundness argument for what it launches.

## What the operations cost

The counts below are for operands on the device, an output that the operation holds the only reference to, and
`n > 0`. None of these operations syncs or downloads anything. The last column names the test group in
`Tests/OpenCLTests/` that asserts the counts exactly; when this table and a test disagree, the test is right.

| expression | launches | allocations | asserted in |
|---|---|---|---|
| `x + y`, `x - y`, `-x`, `a • x`, `Axpy.axpy a x y` (host `a`) | 1 | 0 | `EndToEnd` |
| `inner (CL Float32) x y` | 1 (2 from `2^14` entries) | 1 (2) | `EndToEnd` |
| `RNorm.rnorm x` | 2 (3 from `2^14` entries) | 1 (2) | `EndToEnd` |
| `(RNorm.rnorm x)⁻¹ • x` | 4 | 1 | `EndToEnd` |
| `Tensor.matVecMul`, `Tensor.vecMatMul`, `Tensor.matMul` | 1 | 1 | `EndToEndMatrix` |
| `TensorRingOps.tensorGemm` (one matrix, not a batch) | 2 | 1 | `RingInstance` |
| `x.map f`, `Tensor.zipWith f x y` | 1 | 0 | `KernelMap` |
| `x.mapSum f` (one work item) | 1 | 1 | `KernelMap` |
| `x.mapMax f` (one work item) | 1, and those of `f x[0]` on device scalars | not asserted | `KernelMap` |
| `Tensor.softmax x` | 3 | not asserted | `DeviceSoftMax` |
| `Tensor.gather x map` (`m` entries) | 1 | 2, and `4m` bytes up | `EndToEndMatrix`, `TensorTypeCounts` |
| `CLTensor.gather x dmap` (a `CLLookupMap`) | 1 | 1, nothing up | `CLLookup` |
| `Tensor.scatterAdd` where NumLean's kernel applies | 1 | 0 | `EndToEndMatrix` |
| `InjectiveView.set` / `fill` | 1 / 2 | 0 / 1 | `EndToEndMatrix`, `TensorTypeCounts` |
| `Tensor.replicate x` | 1 | 1 | `TensorArrayType` |
| `Tensor.ofHost` / `Tensor.toHost` | 0 / 0 | 1 / 0 | `TensorTransfer` |

**`mapSum`, `mapMax`, and so `Tensor.maxEntry`, `logSumExp` and `softmax`, are one work item over all entries**, in the
order of their laws: about 0.5 µs per entry on an integrated GPU, half a second at `10^6` entries, and a launch of seconds
may be reset by the watchdog of the driver (`docs/performance/device.md`, 2026-12-16). A long sum is
`(x.map f).sum`, which adds by lanes; the maximum has no parallel form yet. `x.mapMax f` computes its start `f x[0]` with
operations of device scalars, outside the kernel; with `exp` or `log` in `f` that is a sync (`device-scalars.md`).
`Tensor.logSumExp` syncs once by default: it takes the scalar `log` of a
pending sum, which runs on the host (`device-scalars.md`). Slices, `reshape` and `reindex` are views over the same
storage and launch nothing.

Element sizes, strides, transposes and broadcasts do not change these counts. Per-element access works but costs
a command, and often an allocation, per element:

| expression | cost on `(CL K)^[n]` | instead |
|---|---|---|
| `Tensor.ofFn` | an allocation, then one staged write (host scalar) or device copy (pending scalar) per element | build the host tensor and upload it with `Tensor.ofHost` |
| `x[i]`, `x.set i v` in a loop | an allocation and a command per access | slices and the kernels |
| `Fin.foldl` over `x[i]`, `Tensor.ofFn fun i => f x[i]` | `O(n)` launches | `x.map f`, `(x.map f).sum` |
| `OpenCLType.toHost x[i]` per element | an allocation and a sync per element | one `Tensor.toHost` |

## Limitations

- **The device's elementary functions are a known unsoundness.** In the logic, `exp`, `log`, `sin`, … of a device
  scalar are the host's functions. A device kernel computes them with the OpenCL built-ins, which differ from the
  host's C library in the last bit on some arguments. A `native_decide` that compares such a kernel with its
  semantics can prove `False` (NumLeanNativeFalse, `device/exp` and others). This inconsistency was accepted
  (2026-11-23) over the alternatives: non-deterministic scalars, or element-wise maps that run on the host.
  Correctly rounded `exp` and `log` shared by the host and the device would remove it. See `device-scalars.md`.
- **The device is assumed to compute every other floating-point operation as the host does**: `+ - * /`, `sqrt`
  and `fma` correctly rounded, nothing contracted. Kernels are built with `FP_CONTRACT OFF` and without
  relaxed-math options. A device that rounds `/` or `sqrt` differently is not refused; the tests print bitwise
  comparisons with the host but do not fail on them.
- **Sums are specified by NumLean's rounding laws, not by an order.** `tensorSum`, `tensorDot`, `inner`, `rnorm`,
  `tensorGemv` and `tensorGemm` satisfy bounds that hold for every order of the additions, and
  nothing more is provable about their values. There is no `LawfulTensorRingOps` instance on the device. Maps, zips,
  `x.mapSum f` and `x.mapMax f` are exact: the host's left folds in the model of the device scalars (with the exception
  of the elementary functions above).
- **The reductions of maps are sequential** (above, the costs).
- **One device and one command queue per process.** No streams, no multiple devices. (An opt-in second queue
  carries large uploads only, `runtime.md`.)
- **Lean functions become kernels only through NumLean's kernel language** (`compile_map` for element-wise maps,
  `Tensor.ofFnK`, the kernels of `NumLean/Kernel/`).
