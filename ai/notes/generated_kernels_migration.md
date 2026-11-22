# Generated kernels in place of the hand-written ones

> **Names (NumLean `24e9661f`, kernel clean-up 2a to 2c).** The text below records the state when it was written
> and keeps the names of then. The public operations of `NumLean.KernelLang.Ops` are now: `axpyD` → `axpy`,
> `scalD` → `scal`, `mulD` → `mul`, `axpySelfD` → `axpySelf`, `sumD`/`dotD` → `sumByLanes`/`dotByLanes`,
> `sumC`/`dotC` → `sumByChunks`/`dotByChunks`, `gemvNewD`/`gemvD` → `gemvNewByLanes`/`gemvByLanes`,
> `gemvNewM`/`gemvM` → `gemvNewByChunks`/`gemvByChunks`, `gerDE`/`gerD`/`gerR` → `gerByEntry`/`gerByRows`/
> `gerGathered`, `gemmNewD`/`gemmD` → `gemmNew`/`gemm`. The reference forms are `…Ref` (`axpyR` → `axpyRef`,
> `sumR` → `sumRef`, `dotR` → `dotRef`, `gemvRows`/`gemvNewR`/`gemvR` → `gemvRowsRef`/`gemvNewRef`/`gemvRef`,
> `gemmNewR`/`gemmR` → `gemmNewRef`/`gemmRef`, …). Deleted: the host chain of the product (`gemmReg`,
> `gemmRegStd`, `gemmNewFast`, `gemmNewLoop`, `gemmPart`, `gemmLoopWorth`, the former `gemmNew`; the device
> product is `gemmRegB`), the contiguous dot reductions (`dotLanes`, `dotPartials`, `dotT`, `sumT`, …) and
> `gemmTile`; `tensorRingOpsOfKernelsW w` is `tensorRingOpsOfKernels w`.

The hand-written OpenCL kernels of this library (`opencl/*.cl`, launched by `c/numleanopencl_*.c`) and the kernels
of NumLean's kernel language (`NumLean/Kernel/Lib/`, `Ops/`, `Ring/`, `Complex/`) that compute the same
operations through the driver `NumLeanOpenCL/Kernel/`.

## The rule (owner, 2026-11-22): hand-written kernels are a reference for optimisation, not an implementation

Every device instance of the library is NumLean's kernel language, **regardless of parity**:

| interface | instances | structure | law |
|---|---|---|---|
| `TensorRingOps`, `CL Float32`/`CL Float64` | `instTensorRingOpsCLFloat32/64` (`Kernel/RingInstance.lean`) | `deviceRingOps32/64` (`tensorRingOpsOfKernels(W)`) | `LawfulRoundingTensorRingOps` (NumLean's `Lemmas.lawfulRoundingTensorRingOps`) |
| `TensorRingOps`, `CL Complex32`/`CL Complex64` | `instTensorRingOpsCLComplex32/64` | `deviceCxLanes32/64` (`Cx.tensorRingOpsLanes`, `Kernel/Complex.lean`) | `LawfulRoundingComplexTensorRingOps` (NumLean's `Cx.Lemmas.lawfulRoundingComplexTensorRingOpsLanes`, with `LawfulRoundingRCOps (CL K)` of `Data/Scalar/Rounding.lean`) |
| `TensorScatterAddOps`, four scalars | `instTensorScatterAddOps{CLFloat32,…}` (`Kernel/Scatter.lean`) | `Ops.scatterAddRed` (one work item per destination) where `ScatterAdd.ok` holds; complex by `Cx.scatterAddVia` on the parts | exact (`LawfulTensorScatterAddOps`) |

What has **no kernel in NumLean** stays on its present implementation, a recorded gap (the backlog of NumLean,
not of this library):

* the scatter-add where `ScatterAdd.ok` fails (two summed axes the normalisation cannot merge, overlapping
  destination strides): the hand-written `CLScalar.tensorScatterAdd` (exact, the same law);
* `TensorKernelOps` (`Data/Kernel/Map.lean`: the trees printed by this library into `kmap.cl`), the complex maps
  (`kcmap.cl`), `TensorType` (`layout.cl`), the device scalars (`scalar.cl`), the lookup maps: NumLean has
  `MapExpr.elemKernel` and `copyN` for parts of these (open: `ai/notes/kernel_benchmarks.md`, backlog).

**The hand-written families stay, built and tested for correctness, as the reference the generated kernels are
measured against**: `NumLeanOpenCL/HandWritten/` (`HandWritten.tensorRingOps`, its rounding laws
`HandWritten.lawfulRoundingFloat32`, …; `HandWritten.tensorScatterAddOps`), the `.cl` sources and their C
wrappers. They are no instance; they are used by `Benchmarks/RingBenchmark.lean` (side `hand`) and by the tests of
the kernels as such (`RingElementwise`, `RingReduce`, `RingGemv`, `RingGemm`, `RingScatter`, `FMA`, `Profiling`).
The gaps between the two sides (`ai/notes/kernel_benchmarks.md`) are the optimisation backlog of the generated
kernels.

## State (2026-11-22, third pass, archived: before the switch; NumLean `557b5448`)

**The generated tensor algebra of the real scalars is one launch per method and at parity with the hand-written
kernels for axpy, scal, dot, sum, gemv, ger (`Float64`) and gemm (`Float64` from 512)**; the measurements per
size are in `ai/notes/kernel_benchmarks.md` (2026-11-22), the NumLean side in NumLean's
`ai/notes/kernel_device_parity.md`.

**The instance of the library for `CL Float32` and `CL Float64`** is now `instTensorRingOpsCLFloat32/64`
(`NumLeanOpenCL/Kernel/RingInstance.lean`): the hand-written kernels with **`tensorSum` and `tensorDot` by the
generated reductions** (one launch below 2^14 entries: half the time of the hand-written two launches; parity
above), with `lawfulRoundingCLFloat32/64` (the reductions' fields from `lawfulRounding_deviceRingOps32/64`, the
others from the hand-written law). The complex scalars keep `instTensorRingOpsCLBuffer`.

What stays hand-written, and why:

| methods | why |
|---|---|
| axpy, axpySelf, scal, mul | at parity (0.92–1.04x), but the hand-written kernels add in NumLean's generic order bit for bit and the generated ones fuse (`fma`): the switch changes the bits of every elementwise result that the tests pin against NumLean's generic loop; on floats only the rounding law is promised, so it is a decision for the owner, not a measurement |
| gemv | at parity; for rows below 128 terms the hand-written kernel is NumLean's order bit for bit (pinned by `EndToEndMatrix`), the generated lanes are not |
| ger | `Float32` 1.08–1.10x at 2048 (the per-entry kernel `gerS` divides by `J`) |
| gemm | `Float32`: 1.3–1.7x of the fused kernel at 64–128 (the fill of the fresh output: `Kernel.runNew` does not carry the coverage proof), 1.08–1.27x from 1024 (27.9 against 29.8 TFLOP/s); `Float64`: parity from 512, 1.08–1.65x below |
| everything complex | `Cx.tensorRingOps` is serial in the reductions and gathers in gemv, ger, gemm; NumLean's `Cx.tensorRingOpsLanes` is not yet the device structure |

**No hand-written family is deleted**: every family serves the complex scalars too (`reduce.cl` included).

## State (2026-11-21, second pass, archived; NumLean `b4fe5204`)

**The generated tensor algebra exists on the device for the four scalars, tested and lawful; no hand-written
family was removed**, because no operation is at parity with its hand-written kernel at every size
(`ai/notes/kernel_benchmarks.md`: the table per operation and size, against cuBLAS too, the causes and the
requests to NumLean).

| | generated side on the device | law | tests | instance of the library |
|---|---|---|---|---|
| `Float32`, `Float64` | `NumLean.KernelLang.deviceRingOps32/64 : TensorRingOps (CLBuffer K) (CL K)` = `tensorRingOpsOfKernels` over `KernelOps (CL K)` (`NumLeanOpenCL/Kernel/Ring.lean`) | `lawfulRounding_deviceRingOps32/64 : LawfulRoundingTensorRingOps`, from NumLean's `Lemmas.lawfulRoundingTensorRingOps` with `LawfulRoundingROps (CL K)` (`Data/Scalar/Rounding.lean`) and `addZeroExact32/64` | `KernelRing` (every method, device = interpreted kernels bit for bit, every launch without bounds tests), `RingGenerated` (NumLean's API with the generated structure as the instance, within rounding of the host; the launches per method) | hand-written (`instTensorRingOpsCLBuffer`) |
| `Complex32`, `Complex64` | `deviceCxRingOps32/64` = `Cx.tensorRingOps` on device buffers read as `real[2]` on the same `cl_mem` (`instPairStorageCL32/64`, `NumLeanOpenCL/Kernel/Complex.lean`) | `lawful_deviceCxRingOps32/64 : LawfulTensorRingOps` (`Cx.lawfulTensorRingOps`, with `ComplexPairArith (CL R) (CL K)`) | `KernelCx` (every method, the conjugation flags, `beta` none/some, layouts: device = interpreted kernels = NumLean's host instance, bit for bit; the storage; the counters) | hand-written |

To compute with the generated kernels in a file: `attribute [local instance] NumLean.KernelLang.deviceRingOps32`
(and `…64`, `deviceCxRingOps32`, `deviceCxRingOps64`). To make them the instances of the library: declare them
as instances in `Kernel/Ring.lean` and `Kernel/Complex.lean` (they are found after the generic one and before
nothing else once `Data/Ring/Instances.lean` is gone) and delete the families of the table below; the rounding
instances become `lawfulRounding_deviceRingOps32/64`.

### Per family: what stays, and why (measured: `kernel_benchmarks.md`)

| family (`opencl/`, C wrapper, Lean) | operations | generated counterpart | stays because |
|---|---|---|---|
| `ring.cl`, `numleanopencl_ring.c`, `Data/Ring/Elementwise.lean` | axpy, axpySelf, scal, mul, ger (4 scalars) | `Ops.axpyR`, `axpySelfR`, `scalR`, `mulR`, `gerR`; complex `caxpyR`, … | one launch each, the same device time, but 11–12.5 µs per call against 7.4–7.7 µs up to 10^6 entries (host cost of a generated launch: requests R1, R2); `gerR` is 3 launches (gathers of `x`, `y`: R4): 33 against 8 µs |
| `reduce.cl`, `Data/Ring/Reduce.lean` | sum, dot | `Ops.sumR`, `dotR` (lanes); complex `csumR`, `cdotR` (serial) | real: 2 launches, a fill and 3 allocations against 2 launches: 35–39 against 14–15 µs (R3); complex: one work item folds the vector: 0.24–2.7 s at 10^7 against 0.1–0.4 ms (R7) |
| `gemv.cl`, `Data/Ring/Gemv.lean` | gemv | `Ops.gemvNewR`, `gemvR`; complex `cgemvR` | 3 launches and a fill against 1: 39 against 8.7 µs up to 1024 (R3, R4, R5); complex: a serial dot per row, 8–27x from 512 |
| `gemm.cl`, `numleanopencl_gemm.c`, `Data/Ring/Gemm.lean` | gemm | `Ops.gemmNew`, `gemmR` (`gemmRegStd`, `gemmBatch`); complex `cgemmR` | 4 launches and a fill against 1, and one tile for every size: Float32 5.4x at 64, 2.1x at 256, 1.5x of the fused hand-written kernel at 4096; Float64 16x at 64, 6.7x at 256, 1.05–1.12x of the fused kernel from 1024 (R4, R5, R6); complex 4.4–5.4x (Complex32) |
| `scatter.cl`, `Data/Ring/Scatter.lean` | `TensorScatterAddOps.tensorScatterAdd` (ordered scatter-add through two layouts, repeated destinations allowed) | none: `Ops.scatterAddR` is `C[cmap t] := β C[cmap t] + P[t]` for an **injective** `cmap` and a row-major `P`; a store kernel needs different destinations (`Kernel.Independent`) | no generated counterpart of the method; `scatterK`/`scatterAddK` run on the device (`KernelOpsRank`, and inside `gemvR`, `gemmR`) |
| `kmap.cl`, `kcmap.cl`, `numleanopencl_kmap.c`, `Data/Kernel/` | `TensorKernelOps`, `ComplexTensorKernelOps` (maps and map-reductions of a `MapExpr`) | none (`MapExpr.toKernel` is not in NumLean) | no generated counterpart |
| `layout.cl`, `fill.cl`, `scalar.cl`, `lookup` | `TensorType`, fills, the device scalars, the lookup maps | data movement and scalars, not kernels of the language (`gatherK`, `sliceK`, `placeS` exist for reals) | not in the scope of the kernel language |

### What changed on the driver in this pass

* `KernelOps (CL K)` implements the new fields: `runNew`, `runAllNew` (one allocation; zeros by one fill on the
  device only when `DevPlan.fresh` cannot tell that every scalar is stored: per-element kernels and the
  reductions over lanes need none), `runInPlaceArr` (the one buffer of small arrays).
* `Kernel.deviceAllIn` is NumLean's `Kernel.launchInBounds` (lazy guards) with the conditions kept in the plan;
  every launch of `Ops/` through `tensorRingOpsOfKernels` runs the code without bounds tests (asserted in
  `KernelRing`); the entry of a kernel with shared arrays is `kmain_in` (`LaunchSig.deviceEntry`).
* `Kernel.deviceWidth` falls back to `Kernel.launchWidthAt`; the decisions of a launch are kept per kernel and
  numbers of the launch (2.4 µs per launch saved).
* Index buffers with their exact range on the device: `AnyBuf.ofCLInt32Ranged`, `ofCLInt64Ranged`, and
  `AnyBuf.toDevice` of `AnyBuf.ofInt32Ranged`.
* Complex device buffers as `real[2]` buffers on the same `cl_mem` (`CLBuffer.toPairs`, `ofPairs`; the runtime
  counts the buffer objects on one memory, `numleanopencl_buffer_reinterpret`).

The sections below are the first pass, kept as they were written: the list, and its timing (before `runNew`, the
built kernel objects, `all_in` and the memo of the decisions; the numbers of the hand-written side are the same
kernels as now).

## The list of the first pass (2026-11-21, NumLean `ccd6ee49`)

| Family (`opencl/`) | Hand-written kernels | Generated kernel (NumLean) | Operation on tensors | Ran on the device |
|---|---|---|---|---|
| `ring.cl` | `ring_axpy` | `axpyN r` (`Lib/UpdateN.lean`), store kernel, in place | `Ops.axpyR` | yes: `KernelOpsRank`, `KernelUpdate` (`axpyS`), `KernelRing` |
| | `ring_scal` | `scatterOpK .scal r` (`Lib/ScatterOpN.lean`); `scalS` | `Ops.scalR`, `Ops.scalAll` | yes: `KernelOpsRank`, `KernelUpdate`, `KernelRing` |
| | `ring_mul` | `mulK r` (`scatterOp2N .mul`); `mulS` | `Ops.mulR` | yes: `KernelOpsRank`, `KernelUpdate`, `KernelRing` |
| | `ring_axpy_self` | `scatterOpK .axpy` on a slice (`axpySelfS`) | `Ops.axpySelfR` | yes: `KernelOpsRank`, `KernelUpdate` (not through `KernelRing`: it needs a proof of disjoint layouts) |
| | `ring_ger` | `gerK r` (`Lib/GerN.lean`); `gerS` | `Ops.gerR` | yes: `KernelOpsRank`, `KernelUpdate`, `KernelRing` |
| `reduce.cl` | `reduce_sum_stage1`, `reduce_stage2` | `sumLanesN8 r`, then `sumLanes8` over the partial sums (`Lib/ReduceN.lean`, `Reduce.lean`) | `Ops.sumR` | yes: `KernelReduce`, `KernelRing` |
| | `reduce_dot_stage1`, `reduce_stage2` | `dotLanesN8 r` (fused), then `sumLanes8` | `Ops.dotR` | yes: `KernelReduce`, `KernelGemv`, `KernelRing`, `KernelSolver` |
| `gemv.cl` | `gemv_short`, `gemv_long`, `gemv_split_*`, `gemv_cm*` | `gemvLanesN8 r` (one group of 256 lanes per row), `gatherK` for `x`, `scalS`, `scatterK`/`scatterAddK` for `y` | `Ops.gemvNewR`, `Ops.gemvR` | yes: `KernelGemv`, `KernelRing` |
| `gemm.cl` | `gemm_tiled`, `gemm_splitk_*` (and the register-blocked kernels of `c/numleanopencl_gemm.c`) | `gemmRegStd` = `gemmReg 16 16 2 2 4 4` (no batch), `gemmBatch` (batches), `gatherK` for the operands, `scalS`, scatter into `C` | `Ops.gemmNew`, `Ops.gemmR` | yes: `KernelGemm`, `KernelRing` (`gemmTiled` too: `KernelGemm`, `KernelWorkGroups`) |
| `scatter.cl` | `scatter_injective` | `scatterAddK r`, `scatterK r` (`Lib/ScatterN.lean`), through affine layouts | `Ops.scatterAddR`, `Ops.scatterR` | yes: `KernelOpsRank` |
| | `scatter_csr` (non-injective destination, CSR by destination) | none: a store kernel needs different destinations (`Kernel.Independent`). The transposed relations of `NumLean/Kernel/Scatter/Relation.lean` (a gather per destination) are the form in the kernel language | (per-element kernels over `Rel`) | the relations: `KernelRelations` |
| `kmap.cl` | `kmap`, `kzip`, `kmax_stage*`, `ksum_stage*` | **none yet**: NumLean has no `MapExpr.toKernel` (planned: a `MapExpr` as an `ElemKernel`; `mapSum`/`mapMax` then need lane kernels with the map inside) | `TensorKernelOps` | no |
| `kcmap.cl` | the complex maps | none yet (`ComplexMapExpr` on `real[2]`) | `ComplexTensorKernelOps` | no; `real[2]` buffers themselves: `KernelComplex` |
| `layout.cl` | `copy_layout`, `swap_layout`, `gather_blocks` | `gatherK r` (`Layout.gather`), `sliceK`/`placeS` (`sliceT`, `placeT`) for reals; nothing for other element types | `TensorType` | `Layout.gather`, `sliceT`, `placeT` inside `KernelGemm`, `KernelGemv` |
| `fill.cl`, `scalar.cl` | `fill`, the device scalars | not kernels of the language (data movement and the scalars `CL K` themselves) | | |

Complex scalars (`Complex32`, `Complex64`) have hand-written kernels in every family; the generated side has the
per-element functions on `real[2]` (`NumLean/Kernel/Complex/`), tested in `KernelComplex`, and no complex `Ops`
yet.

## First timing: generated against hand-written

`lake exe kernelBenchmark` (`Benchmarks/KernelBenchmark.lean`, which documents the method), NVIDIA RTX 5070 Ti,
the minimum over 5 trials, µs per call. "wall": the calls of a trial enqueued one after the other and one
blocking read at the end. "device": the sum of the execution times of the kernels (profiling queue). The
generated side: `Ops.axpyR` (in place), `Ops.dotR`, `Ops.sumR` (two launches and two `Tensor.replicate 0` each),
the rows of `A x` by `gemvLanesN8` and the product by `gemmRegStd`, each into a `Tensor.replicate 0`, on row-major
operands (without the gathers of `Ops.gemvNewR`/`Ops.gemmNew`, see below). The flag `all_in` is not set: the
generated code runs with its bounds tests.

### Float32

| operation | hand-written wall µs | generated wall µs | ratio | hand-written device µs | generated device µs | ratio |
|---|---|---|---|---|---|---|
| axpy n=4096 | 7.56 | 12.51 | 1.66 | 3.64 | 3.75 | 1.03 |
| dot n=4096 | 23.28 | 38.94 | 1.67 | 11.39 | 12.74 | 1.12 |
| sum n=4096 | 23.18 | 37.17 | 1.60 | 11.27 | 11.95 | 1.06 |
| axpy n=1000000 | 8.30 | 12.82 | 1.54 | 7.33 | 7.80 | 1.06 |
| dot n=1000000 | 23.25 | 36.87 | 1.59 | 15.55 | 15.27 | 0.98 |
| sum n=1000000 | 22.96 | 35.23 | 1.53 | 15.04 | 14.39 | 0.96 |
| axpy n=10000000 | 150 | 150 | 1.00 | 149 | 149 | 1.00 |
| dot n=10000000 | 108 | 113 | 1.04 | 105 | 107 | 1.01 |
| sum n=10000000 | 31.01 | 40.02 | 1.29 | 29.13 | 34.39 | 1.18 |
| gemv 64x64 | 8.41 | 19.01 | 2.26 | 5.83 | 7.32 | 1.25 |
| gemv 1000x1000 | 8.67 | 19.69 | 2.27 | 7.64 | 11.51 | 1.51 |
| gemv 3162x3162 | 22.66 | 22.80 | 1.01 | 21.79 | 21.22 | 0.97 |
| gemm 256x256x256 | 22.93 | 40.74 | 1.78 | 21.75 | 39.18 | 1.80 |
| gemm 1024x1024x1024 | 133 | 129 | 0.97 | 132 | 128 | 0.97 |
| gemm 2048x2048x2048 | 960 | 733 | 0.76 | 959 | 730 | 0.76 |
| zeros n=1000: `Tensor.ofFn fun _ => 0` against `Tensor.replicate 0` | 9547 | 7.74 | | | | |
| zeros n=100000: `Tensor.ofFn fun _ => 0` against `Tensor.replicate 0` | 757053 | 8.02 | | | | |

### Float64

| operation | hand-written wall µs | generated wall µs | ratio | hand-written device µs | generated device µs | ratio |
|---|---|---|---|---|---|---|
| axpy n=4096 | 7.60 | 12.93 | 1.70 | 3.73 | 3.73 | 1.00 |
| dot n=4096 | 24.56 | 40.14 | 1.63 | 11.76 | 13.09 | 1.11 |
| sum n=4096 | 24.15 | 38.74 | 1.60 | 11.53 | 13.01 | 1.13 |
| axpy n=1000000 | 10.54 | 12.93 | 1.23 | 9.46 | 10.47 | 1.11 |
| dot n=1000000 | 24.53 | 38.32 | 1.56 | 17.95 | 18.76 | 1.04 |
| sum n=1000000 | 24.18 | 36.80 | 1.52 | 16.49 | 15.92 | 0.97 |
| axpy n=10000000 | 303 | 303 | 1.00 | 302 | 302 | 1.00 |
| dot n=10000000 | 202 | 207 | 1.02 | 200 | 201 | 1.01 |
| sum n=10000000 | 108 | 111 | 1.04 | 106 | 105 | 1.00 |
| gemv 64x64 | 9.06 | 19.86 | 2.19 | 8.06 | 7.39 | 0.92 |
| gemv 1000x1000 | 13.32 | 19.57 | 1.47 | 12.51 | 12.92 | 1.03 |
| gemv 3162x3162 | 102 | 103 | 1.01 | 101 | 101 | 1.00 |
| gemm 256x256x256 | 115 | 762 | 6.61 | 114 | 760 | 6.66 |
| gemm 1024x1024x1024 | 6447 | 3026 | 0.47 | 6445 | 3023 | 0.47 |
| zeros n=1000: `Tensor.ofFn fun _ => 0` against `Tensor.replicate 0` | 6961 | 7.55 | | | | |
| zeros n=100000: `Tensor.ofFn fun _ => 0` against `Tensor.replicate 0` | 729967 | 8.36 | | | | |

Reading:

* **The generated kernels run as fast as the hand-written ones on the device** where the work is bandwidth:
  axpy, dot, sum and gemv are within a few percent at `n = 10^6` and above (device ratio 0.96 to 1.18), with the
  bounds tests in.
* **gemm**: `gemmRegStd` is faster than this library's kernel at 2048 (`Float32`: 0.76) and at 1024 in `Float64`
  (0.47), equal at 1024 in `Float32`, and slower at 256 (1.8 in `Float32`, 6.7 in `Float64`): its blocks are
  128 x 128, so a 256 x 256 output is 4 work-groups; the hand-written side chooses the tile by the shape.
* **Per launch the generated side costs about 5 µs more on the host** (axpy: 12.5 against 7.6 µs): the walk of the
  kernel object for the memo (`StoreKernel.toKernel` builds a kernel per launch), the arguments by role, the
  polynomial of the integer width. dot, sum and gemv pay it twice or more, and one allocation and one fill launch
  for every `Tensor.replicate 0` they store into (dot: 2 launches and 2 fills against 2 launches).
* **`Tensor.ofFn fun _ => 0` on device tensors costs about 8 µs per element** (0.75 s for 10^5): what
  `ElemKernel.run`, `Layout.gather` and `zeros` of `tensorRingOpsOfKernels` do today.

## What the replacement needed first (first pass), and its state now

State now: 1 done in NumLean (`runFlat` is `runNew`; `zeros` is one fill; but see R3); 2 done for the gathers, the
slices and the complex operations, **not for `Ops.axpyR`, `scalR`, `mulR`, `axpySelfR`, `gerR`, `scalAll`,
`scatterR`, `scatterAddR`** (R1); 3 done here; 4 done here (`runNew`), **not used by the reductions through
layouts and the products** (R3); 5 open (R6); 6 done here; 7: the complex operations exist
(`Cx.tensorRingOps`), the rest is open; 8 done (`ofInt32Ranged`).

1. **NumLean: no element-by-element initial output** (`codegen_opencl_findings.md`, N1). `ElemKernel.runFlat` and
   `zeros` must use `Tensor.replicate 0`, and then a launch without initial contents for kernels that store every
   element. Until then `tensorRingOpsOfKernels` is correct on the device (`KernelRing`) and unusable beyond a few
   thousand elements: every gather of an operand and every fresh output is built by device pushes.
2. **NumLean: a constant `Kernel` per table entry** (N2), so that a launch finds its plan by address (the walk of
   the kernel is most of the 5 µs).
3. **The flag `all_in`** (`Kernel.deviceAllIn`, `NumLeanOpenCL/Kernel/Plan.lean`: `false` now). NumLean's
   `Kernel.launchInBounds` is in the checkout, its soundness theorems are not; when they are, `deviceAllIn` is
   that test with the conditions kept in the plan. Both copies of the code are already compared on the device
   (`checkLaunch … (inside := true)`).
4. **A launch into an uninitialised output** on the device (`CLBuffer.uninit`) for the fresh products, in place of
   `Tensor.replicate 0`: the hand-written `tensorGemvNew`/`tensorGemmNew` do not fill.
5. **Small matrices in gemm**: a choice of the work-group shape by the size of the output (as
   `c/numleanopencl_gemm.c` does), or `gemmTiled`/`gemmBatch` below a threshold.
6. **The laws**: this library's `TensorRingOps (CLBuffer K) (CL K)` has `LawfulRoundingTensorRingOps`; the
   kernel side has it for `tensorRingOpsOfKernels` in NumLean (`Kernel/Ring/`), to be instantiated at `CL K`.
7. **Missing kernels**: the kernel maps (`MapExpr.toKernel`), the complex operations, the non-injective
   scatter-add (`scatter_csr`), data movement of other element types, pending device scalars as parameters (a
   `real` parameter of a generated kernel is passed by value: a pending scalar costs one sync).
8. **Integer width of index buffers** (N3): a plain `Int32` buffer makes a launch 64-bit.
