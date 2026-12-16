# The hand-written kernels

Before the kernels of NumLean's language ran on the device, the library had its own OpenCL kernels, written by hand
(`opencl/*.cl`, launched by `c/numleanopencl_*.c`). **They are a reference for optimisation, not an
implementation** (decision of 2026-11-22, `kernels.md`): no instance uses them, except the scatter-add where
NumLean has no kernel. They are built, tested for correctness, and measured against the generated kernels and
cuBLAS. The gaps between the two are the backlog of the generated kernels (`docs/performance/device.md`).

## Where they are

| family | source | Lean |
|---|---|---|
| tensor algebra: axpy, scal, mul, ger; sum and dot; gemv; gemm | `ring.cl`, `reduce.cl`, `gemv.cl`, `gemm.cl` | `HandWritten.tensorRingOps` (`HandWritten/Ring/`), on the launchers of `Data/Ring/` |
| scatter-add | `scatter.cl` | `CLScalar.tensorScatterAdd` (`Data/Ring/Scatter.lean`) |
| copies and gathers (`TensorType`) | `layout.cl` | `handWrittenTensorType` (`HandWritten/TensorType.lean`) |
| fill, device scalars | `fill.cl`, `scalar.cl` | `Data/Scalar/`, `Data/CLBuffer/` (these are in use: they are not kernels of the language) |

To compute with them in a file: `attribute [local instance 20000] NumLean.HandWritten.tensorRingOps` (and the
same for the others). The test groups `RingElementwise`, `RingReduce`, `RingGemv`, `RingGemm`, `RingScatter`,
`FMA` and `Profiling` test them; `lake exe ringBenchmark --sides hand` measures them.

## Laws

* The element-wise kernels, the scatter-add and the copies compute NumLean's generic definitions in their order,
  bit for bit.
* **The reductions promise admissible values** (`Data/Ring/Admissible.lean`; decision of 2026-11-06). The logical
  body of a sum, dot, gemv or gemm is an unspecified value that some lawful host implementation could return,
  where lawful means NumLean's rounding laws, which hold for every order of the additions, with or without `fma`.
  So the kernels may choose any order, also one that depends on the device. The rounding laws of
  `HandWritten.tensorRingOps` follow (`HandWritten/Ring/Rounding.lean`). Rejected: a subtype-returning `opaque`,
  which needs `lcProof` or `unsafeCast` in the implementation, which the audit forbids.
* `NumLeanOpenCL/Spec/` states the orders the kernels use (`Spec/Reduce.lean`: lanes and a halving tree whose
  constants are literals, never queried from the device; `Spec/Gemv.lean`), which the tests compare against.

## Decisions of the kernels

* **Layouts without run-time indexed arrays.** Splitting an index over arrays indexed at run time made NVIDIA place
  them in per-thread memory and the one-element kernels instruction-bound; the split is unrolled on vector
  components, in 32-bit division where the numbers fit.
* **Matrix products.** `gemm_tiled` is the reference. `gemm_reg` (register-blocked), `gemm_rc` (`Float32`, unit
  stride and aligned operands, `float4` loads) and `gemm_rg` (any shape and strides) compute every entry in the same
  order, so they give the bits of `gemm_tiled`. `gemm_rg` pads outside the matrices with `-0` in `A` and `+0` in
  `B`, so a padded product is `-0` and adds nothing, also under `fma`; padding with `+0` is not exact under `fma`.
  The tile is chosen by the shape (speed only). Small outputs with a long inner dimension are split along it
  (`gemm_splitk_*`), and wide matrix-vector products along the rows (`gemv_split_*`, `gemv_cm*`), both by functions
  of the shape only.
* **`fma` is opt-in** (`OpenCL.enableFMA` before initialization, or `NUMLEAN_OPENCL_FMA=1`): the accumulations of
  the hand-written reductions, gemv and gemm use `fma`; the element-wise kernels do not. It changes no result of
  the instances (the generated kernels have their own `fma`s).
* **The maps and their reductions** (`kmap.cl`, `kcmap.cl`) were removed on 2026-12-16 with NumLean's `MapExpr`, whose
  trees they were printed from. Their last numbers are in `docs/performance/device.md`.
* **The maximum** was an order-preserving tree (`Spec/OrderedTree.lean`): `ROps.max` is a selection, associative
  with identity `-∞` on `Float32` and `Float64` (`Spec/MaxFloat32.lean`, `MaxFloat64.lean`, proved from Lean's IEEE
  model), so the tree equals the left fold, NaN and signed zeros included. The proofs stay: they are what a parallel maximum
  needs. A variant that staged loads through local
  memory was slower (2026-11-06): occupancy, not coalescing, was the limit.

Not done: `cp.async` through inline PTX (it works in NVIDIA's OpenCL compiler) to drop the register staging of the
matrix product; it would be an NVIDIA-only build option. The tools for this work outside the Lean build are in
`Benchmarks/gemm/`.
