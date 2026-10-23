# NumLeanOpenCL

OpenCL backend for [NumLean](https://github.com/scilean/NumLean): device buffers `CLBuffer K`, device scalars `CL K`, and
`Tensor (CL K) I` with OpenCL kernels for NumLean's tensor operations. Work in progress. The design
and the phases are in `ai/notes/opencl_backend_plan.md`. The earlier prototype
(`OpenCLFloat32Array`, `KernelExpr`, NanoVDB, profiler) is on branch `archive/prototype`.

## Requirements

- NumLean is a git dependency pinned to a commit of `github.com/scilean/NumLean` (private; SSH
  access needed for `lake update`). Lake builds it in `.lake/packages/NumLean`, including its
  native library `libNumLeanNative`.
- An OpenCL ICD with a device (`libOpenCL.so`), and OpenCL headers.

## Build and test

```bash
lake build
lake test        # lists the OpenCL devices and runs the tests
```

## Device scalars

`CL K` is the device type of a host scalar `K` (`CL Float32 = CLFloat32`, `CL Complex32 = CLComplex32`);
`toDevice`/`toHost` convert, and logically a device scalar is the host value. At run time it is in one
of two states:

- **host**: the value is known on the host. Literals, casts, `toDevice` and every operation whose
  operands are all host give a host scalar: no kernel, no sync, no bytes up.
- **pending**: the result of a device command (`ofElem` of a device buffer, or any operation with a
  pending operand, which launches a one-work-item kernel). Nothing waits for it.

Only observing a pending scalar syncs: `toHost`, comparisons, `==`, `isNaN`, `toString`, ... each cost
one blocking read, counted, and never memoized (observing twice syncs twice). A scalar can be a kernel
argument without a sync: `CLFloat32.replicate m x` fills a device buffer from a host or a pending `x`.
The C runtime counts kernel launches, syncs, bytes up and down and allocations
(`OpenCL.withCounters`); the tests assert exact counts. Details: `ai/notes/opencl_backend_plan.md`,
"Phase 2 closing summary".

## GPU tensors

`(CL Float32)^[n]` (and `(CL Complex32)^[n]`, nested tensors) is a `Tensor` over `CLBuffer`, with
`ArrayType (CLBuffer K) (CL K)`.

- `Tensor.ofHost` and `Tensor.toHost` are one bulk transfer each (one upload, resp. one blocking
  download): the fast path. `OpenCLType (Float32^[n]) ((CL Float32)^[n])` uses them.
- `x[i]` gives a device scalar (a device-side copy of one element) without a sync; reading it syncs.
- `ofFn`/`Tensor.ofFn` call `f` per element and copy each scalar into the buffer: correct but slow.
  Build the host tensor and `ofHost` it instead.
- Data movement runs as kernels (`instTensorTypeCLBuffer`): `copySlice`, `copySliceSelf`,
  `swapSliceSelf` and `copyGather` (hence `set`/`fill` on views and `gather`) are one launch each for
  any element size, with no sync and no per-element transfer. Slices, `reshape` and `reindex` are views
  and touch no device memory. The `gather` table is uploaded per call.
- `View.extract` (NumLean's own path) and `ofFn` are still per-element device paths: no sync or host
  traffic, but one allocation and one device copy per element.
- The ring operations run as kernels: `instTensorRingOpsCLBuffer` and `instTensorScatterAddOpsCLBuffer`
  make `tensorSum`, `tensorAxpy`, `tensorAxpySelf`, `tensorScal`, `tensorDot`, `tensorMul`, `tensorGemv`,
  `tensorGer`, `tensorGemm` and `tensorScatterAdd` on `(CL Float32)^[I]` and `(CL Complex32)^[I]` one or two
  launches each (so `+`, `•` and `Axpy.axpy` too), layout-aware (offsets, strides, transposes, broadcasts) and in
  place when the output is exclusive.
  - **Scalar arguments are dual device scalars.** `alpha`/`beta` are passed by value when host (`tensorScal 2 x`
    uploads nothing) and read from device memory when pending, so `tensorScal (tensorSum x) y` has no sync before
    the final readback. `tensorSum`/`tensorDot` return a pending scalar.
  - **Reductions use a fixed tree** (256 lanes × 64 groups, then halving), defined once in
    `NumLeanOpenCL.Spec` and independent of the work-group size, so repeated runs give identical bits. The sums
    are therefore not NumLean's sequential order; they agree within the tolerances in the plan note (GEMM, GER,
    the elementwise operations, scatter-add and short GEMV rows have NumLean's order and match it bit for bit on
    the test device). `tensorScatterAdd` uses no atomics (host-built CSR for non-injective destinations).
  - Still per-element device paths: `ofFn`/`Tensor.ofFn` and `View.extract`.
  - There is no `LawfulTensorRingOps` instance: float sums are not the exact ones. The wrappers have host-image
    laws instead (`CLScalar.toHost_*`). Details: "Phase 5 closing summary" in the plan note.

## Limitations

- **Device float semantics are taken to be the host's.** The logical model of a device scalar is
  the host `Float32`/`Complex32`, so the proofs are sound only relative to the assumption that the
  OpenCL device computes every float operation (including `/`, `sqrt` and transcendentals) exactly
  as the host CPU does. Hardware deviations are not handled yet. Kernels are built with
  `FP_CONTRACT OFF` and no fast-math options; bitwise comparisons with the host are reported by the
  tests but do not fail. See `ai/notes/opencl_backend_plan.md`, "Settled in Phase 2", (f).
