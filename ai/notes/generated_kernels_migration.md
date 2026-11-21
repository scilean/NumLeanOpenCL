# Generated kernels in place of the hand-written ones: the list (2026-11-21)

The hand-written OpenCL kernels of this library (`opencl/*.cl`, launched by `c/numleanopencl_*.c`) and the kernels
of NumLean's kernel language (`NumLean/Kernel/Lib/`, `Ops/`; checkout `ccd6ee49`) that compute the same
operations, now that the driver `NumLeanOpenCL/Kernel/` launches generated code. **This is a list and a first
measurement, not the replacement**: the replacement is the next task and depends on the points of the last
section.

"Ran on the device": the test group of `Tests/OpenCLTests/` in which the generated kernel is compared with the
interpreter on host tensors, bit for bit, at `Float32` and `Float64`, on the NVIDIA RTX 5070 Ti. All of them pass.

## The list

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

## What the replacement needs first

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
