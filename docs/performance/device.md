# The tensor algebra on the device: generated kernels, hand-written kernels, cuBLAS (2026-11-22 to 2026-11-24)

A record of measurements, by date. Each section states the state of the code it measured; since 2026-11-22 the
instances of the library are the generated kernels (`docs/design/kernels.md`), and the hand-written ones are the
reference. The raw lines of the runs are in `docs/performance/results/`.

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

Timings of axpy, scal, dot, sum, gemv, ger and gemm on device tensors of `CL Float32`, `CL Float64`,
`CL Complex32` and `CL Complex64`, for

* **hand-written**: the instance `TensorRingOps (CLBuffer K) (CL K)` of this library (`opencl/ring.cl`,
  `reduce.cl`, `gemv.cl`, `gemm.cl` through `c/numleanopencl_ring.c`, `…_gemm.c`), in its default mode and with
  fused multiply-add in the reductions (`NUMLEAN_OPENCL_FMA=1`: dot, gemv, gemm);
* **generated**: NumLean's kernels through the driver of this library: `NumLean.KernelLang.deviceRingOps32/64`
  (`tensorRingOpsOfKernels`, `NumLeanOpenCL/Kernel/Ring.lean`) for the real scalars and
  `deviceCxRingOps32/64` (`Cx.tensorRingOps`, `NumLeanOpenCL/Kernel/Complex.lean`) for the complex ones. The
  real kernels fuse (`fma`); the complex kernels fuse nothing and add in the order of NumLean's specification;
* **cuBLAS** 13.1.1 (CUDA 13.0, `CUBLAS_PEDANTIC_MATH`), data resident on the device.

Device: NVIDIA GeForce RTX 5070 Ti, OpenCL 3.0 CUDA, driver 580.196.07; host AMD Ryzen 9 9950X3D.

## The fourth pass (2026-11-24, NumLean `914bfce7`, NumLeanOpenCL `kernel-port`)

What changed in NumLean:

* **The register-blocked complex product `cgemmRegB`** (`Kernel/Complex/Lib/GemmRegB.lean`: `16 x 16` work items of
  `4 x 4` entries, tiles of `8` of `k` in shared memory), proved like the real `gemmRegB` (every entry is `alpha`
  times NumLean's left fold `Cx.Tile.entry`: `Cx.RegB.Lemmas.store_mem`, `covers`, `independent`). The unfused
  instance takes it from `64` blocks of `64 x 64` (`Cx.regBPick`), except for `Complex64` (`wide`, where it measured
  2–8 % slower than the tiles).
* **The complex products with fused sums** (`Cx.fusedDot`: four chains of `fma`, `re·re`, `im·im`, `re·im`,
  `im·re`, then one subtraction and one addition; `cgemmRegBF` with `1 x 1`, `2 x 2` or `4 x 4` entries per work
  item chosen by the shape, `Cx.fusedTile`). They are not NumLean's left fold, so they promise only the rounding law:
  `Ops.Lemmas.cgemmNewLF_error_le`, `cgemmLF_error_le` (the fields of `LawfulRoundingComplexTensorRingOps`, from
  `Cx.Internal.fusedDot_error_le`: `‖fusedDot a b n - Σ a_k b_k‖ ≤ √2·γ(n+1)·Σ‖a_k‖‖b_k‖ + cdotAbsErr n`).
  `deviceCxLanes32` and `deviceCxLanes64` are `Cx.tensorRingOpsLanes … (fused := true)`.
* **The sum of a map with the tree at the loads** (`Ops.mapSumByLanes`): `x.mapSum f` without the gather into a
  fresh tensor, the same value (`Ops.Lemmas.mapSumByLanes_eq`), so `tensorMapSum_eq32/64` keep their statements.

What changed here: the guarded launches of the C driver (fill, the layout copies, the lookups) round their global
size up to a multiple of `64` (`numleanopencl_round_global`). With the exact count the driver picked work-groups of
the largest small divisor: the fill of `10^7 + 1 = 11 · 909091` entries took 458 µs against 28 µs for `10^7`.

### Complex matrix products (device µs, `n³`; hand-written and cuBLAS from `docs/performance/results/2026-11-24/`)

| `n` | `Complex32` third pass | fourth pass (fused) | hand-written / with `fma` | cuBLAS |
|---|---|---|---|---|
| 64 | 6.4 | 6.3 | 5.9 / 9.2 | 8.6 |
| 128 | 8.1 | 9.5 | 8.2 / 9.2 | 8.7 |
| 256 | 26.1 | 20.1 | 21.9 / 22.8 | 14.8 |
| 512 | 149 | 73.1 | 129 / 129 | 69.7 |
| 1024 | 1040 | 401 | 545 / 420 | 439 |
| 2048 | 8437 | 2954 | 4121 / 3212 | 3631 |
| 4096 | 72620 | 23928 | 31849 / 27579 | 29237 |

| `n` | `Complex64` third pass | fourth pass (fused) | hand-written / with `fma` | cuBLAS |
|---|---|---|---|---|
| 64 | 32.0 | 18.0 | 31.8 / 17.1 | 60.5 |
| 128 | 60.6 | 34.1 | 60.7 / 30.9 | 114 |
| 256 | 442 | 212 | 442 / 193 | 227 |
| 512 | 3264 | 1399 | 3264 / 1394 | 1418 |
| 1024 | 25587 | 10882 | 25586 / 10866 | 12502 |
| 2048 | 203811 | 86487 | 203872 / 86415 | 97974 |

The unfused register-blocked `Complex32` product (the instance without `fused`): `512³` 92, `1024³` 534, `2048³`
3924, `4096³` 31839 µs (parity with the unfused hand-written kernel).

### Map-reductions (device µs, `Float32` `exp (v - c)` and `Complex32`; generated / hand-written)

| operation | `4097` | `10^6 + 1` | `10^7 + 1` |
|---|---|---|---|
| `mapSum` third pass | 12.2 | 24.2 | 626 |
| `mapSum` fourth pass | 5.0 / 7.8 | 9.7 / 12.2 | 21.4 / 27.8 |
| `mapSum` `Float64` fourth pass | 20.1 / 9.5 | 65.1 / 67.0 | 475 / 522 |
| `maxEntry` | 25.0 / 7.9 | 32.3 / 11.2 | 74.6 / 27.3 |
| `cmapMax cabs` (third pass: 721 at `10^7 + 1`) | 32.1 / 8.9 | 48.0 / 22.9 | 270 / 123 |
| `cmapSum |z|²` (third pass: 631 at `10^7 + 1`) | 12.1 / 7.9 | 22.3 / 13.1 | 214 / 103 |

### The gaps after the fourth pass

| operation | gap | what is open |
|---|---|---|
| complex gemm | `Complex32` 0.57–0.95x of the fused hand-written kernel from `512³`, 1.05x of cuBLAS at `512³`; `Complex64` 1.00–1.10x | `Complex32` `256³` 1.35x of cuBLAS (one group per `16 x 16` block: too few groups for a tile of `4 x 4`) |
| `maxEntry`, `mapMax` | 2.7–3.2x | the fold by segments walks consecutive entries per work item (uncoalesced). A coalesced fold that is still the left fold needs the block of a group staged in shared memory and the segments folded there; a tie-break that is commutative does not exist (`max (+0) (-0)` keeps the first), so a tree of the maximum is not the left fold |
| `cmapMax`, `cmapSum` | 2.1–2.2x at `10^7 + 1` | the gather of the real tree into a fresh tensor; the lanes with the tree at the loads need the complex tree as an update by a statement |
| complex axpy, scal, gemv | 1.1–1.4x below `10^6` | the host cost of a complex launch (seven arguments against four): not changed in this pass |

## The third pass (2026-11-24, NumLean `b1251a1e`, NumLeanOpenCL `kernel-port`)

What changed in NumLean (each kernel proved as before: every entry is the value of the specification, floats
included, so `LawfulRoundingTensorRingOps` and `LawfulRoundingComplexTensorRingOps` keep their proofs unchanged):

* **The pipelined product `gemmPipe`** (`Kernel/Lib/Gemm/Pipe.lean`): two pairs of shared tiles, the next tile
  staged while the terms of the current one are added, one barrier per tile; `Ops.gemmRunD` takes it for the
  blocks of `128` and `64` (`gemmPipe128`, `gemmPipe64`), replacing `gemmRegB128x`/`gemmRegB64x`. `Float32`
  `4096³` 4.87 → 4.66 ms, `512³` 25.2 → 21.3 µs (cuBLAS 21.9).
* **The lanes of a row of `gemv` by the shape** (`Ops.gemvLanesD rows wide`: `2^6` lanes from `512` rows, `2^5` for
  8-byte scalars, else `2^8`), real and complex: `Float64` `1024²` 14.5 → 8.3 µs, `2048²` 31.0 → 21.0;
  `Complex64` `1024²` 47.3 → 35.0, `512²` 19.4 → 12.9.
* **One group of a reduction up to `2^15` entries** (`reduceGroups (one := 2^15)`), `2^12` for `Complex64`
  (`Cx.reduceOne true`, `deviceCxLanes64`): `Complex64` dot `10^4` 24.8 → 17.2 µs.

Not changed: the host text stays at 64-bit integers (the 32-bit text measured 1.14x slower on the host table). No
tuning read from the environment: the constants are functions of the size and the width of the scalar, and their
values measured on this device are recorded in `docs/performance/results/2026-11-24/tuning_rtx5070ti.json`.

### The gaps after the third pass (generated against the fused hand-written kernel)

| operation | gap | what is open |
|---|---|---|
| gemm `Float32` | `1024³`–`4096³` 1.00–1.10x (cuBLAS 1.03–1.14x); `512³` 0.65x | the next tile in registers before the terms (2–3 % in the lab) |
| gemv `Float64` | 0.79–0.92x | — (ahead) |
| complex dot `Complex64` `10^4` | 1.16x (17.2 against 14.8 µs) | fused products |
| complex gemm `Complex32` from `1024²` | 2.5–2.6x | a register-blocked complex tile: written and measured in the lab (`1024³` 573 µs, `2048³` 4124 µs: parity with the unfused hand-written kernel), proof not written |
| complex gemm `Complex64` | 2.36x of the fused kernel (1.00x of the unfused one) | fused products with two accumulators per part (the bound of the class holds for them, NumLean's `docs/performance/device.md`); a new specification and its proof |
| complex gemv | `Complex32` 1.1–1.4x (host cost), `Complex64` 1.2–1.7x | fused products; the host cost of a complex launch |
| complex axpy, scal | 1.2x below `10^6` | the host cost of a complex launch (the enqueue of seven arguments against four) |

### Tables (2026-11-24, one run of each column; raw lines in `docs/performance/results/2026-11-24/`)


#### Float32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.57 | 7.46 | 7.42 | 2.05 | 0.98 | 0.99 | 3.64 | 3.62 | 3.70 | 3.69 |
| axpy | 10000 | 7.58 | 7.56 | 7.66 | 2.05 | 1.01 | 1.01 | 3.69 | 3.74 | 3.70 | 3.69 |
| axpy | 100000 | 7.51 | 7.56 | 7.64 | 2.05 | 1.02 | 1.01 | 3.69 | 3.73 | 3.76 | 3.73 |
| axpy | 1000000 | 8.35 | 8.36 | 8.31 | 8.19 | 0.99 | 0.99 | 1.02 | 1.01 | 7.28 | 7.68 |
| axpy | 10000000 | 150 | 150 | 149 | 149 | 1.00 | 1.00 | 1.00 | 1.00 | 149 | 149 |
| scal | 1000 | 7.25 | 7.19 | 7.19 | 2.05 | 0.99 | 1.00 | 3.51 | 3.51 | 3.69 | 3.68 |
| scal | 10000 | 7.30 | 7.21 | 7.35 | 2.05 | 1.01 | 1.02 | 3.52 | 3.59 | 3.72 | 3.70 |
| scal | 100000 | 7.25 | 7.20 | 7.38 | 2.05 | 1.02 | 1.02 | 3.51 | 3.60 | 3.73 | 3.76 |
| scal | 1000000 | 8.28 | 8.29 | 7.28 | 8.19 | 0.88 | 0.88 | 1.01 | 0.89 | 7.53 | 6.48 |
| scal | 10000000 | 48.15 | 49.21 | 49.53 | 51.17 | 1.03 | 1.01 | 0.96 | 0.97 | 47.32 | 48.61 |
| dot | 1000 | 14.94 | 14.79 | 7.91 | 4.10 | 0.53 | 0.53 | 3.60 | 1.93 | 7.92 | 4.73 |
| dot | 10000 | 15.01 | 14.80 | 7.94 | 4.10 | 0.53 | 0.54 | 3.61 | 1.93 | 7.89 | 6.09 |
| dot | 100000 | 14.96 | 14.77 | 15.46 | 6.15 | 1.03 | 1.05 | 2.40 | 2.51 | 9.54 | 8.59 |
| dot | 1000000 | 14.78 | 14.70 | 15.36 | 8.20 | 1.04 | 1.04 | 1.79 | 1.87 | 12.41 | 10.22 |
| dot | 10000000 | 104 | 104 | 103 | 98.36 | 0.99 | 0.99 | 1.06 | 1.04 | 103 | 102 |
| sum | 1000 | 14.75 | 14.56 | 7.73 | 6.14 | 0.52 | 0.53 | 2.37 | 1.26 | 7.83 | 4.45 |
| sum | 10000 | 14.66 | 14.53 | 7.70 | 6.15 | 0.53 | 0.53 | 2.36 | 1.25 | 7.80 | 5.87 |
| sum | 100000 | 14.63 | 14.48 | 15.15 | 6.15 | 1.04 | 1.05 | 2.36 | 2.46 | 9.48 | 8.32 |
| sum | 1000000 | 14.49 | 14.36 | 15.09 | 6.15 | 1.04 | 1.05 | 2.34 | 2.45 | 11.98 | 9.64 |
| sum | 10000000 | 27.06 | 27.13 | 22.54 | 18.44 | 0.83 | 0.83 | 1.47 | 1.22 | 25.54 | 21.73 |
| gemv | 64 | 8.92 | 9.04 | 8.47 | 2.62 | 0.95 | 0.94 | 3.45 | 3.24 | 5.85 | 3.76 |
| gemv | 128 | 8.59 | 8.52 | 8.50 | 2.63 | 0.99 | 1.00 | 3.24 | 3.24 | 4.58 | 3.81 |
| gemv | 256 | 8.54 | 8.58 | 8.57 | 4.09 | 1.00 | 1.00 | 2.10 | 2.09 | 5.05 | 4.43 |
| gemv | 512 | 8.49 | 8.57 | 8.46 | 4.10 | 1.00 | 0.99 | 2.09 | 2.07 | 5.91 | 4.68 |
| gemv | 1024 | 8.34 | 8.34 | 8.47 | 4.10 | 1.02 | 1.02 | 2.03 | 2.07 | 7.46 | 5.81 |
| gemv | 2048 | 14.41 | 14.41 | 10.47 | 22.54 | 0.73 | 0.73 | 0.64 | 0.46 | 13.63 | 9.67 |
| gemv | 4096 | 83.82 | 83.52 | 82.99 | 82.93 | 0.99 | 0.99 | 1.01 | 1.00 | 82.95 | 82.07 |
| ger | 64 | 7.94 | 7.98 | 8.14 | 2.05 | 1.02 | 1.02 | 3.89 | 3.97 | 3.71 | 3.74 |
| ger | 128 | 7.97 | 7.97 | 7.94 | 2.05 | 1.00 | 1.00 | 3.89 | 3.87 | 3.72 | 3.73 |
| ger | 256 | 7.93 | 7.93 | 7.81 | 2.05 | 0.99 | 0.99 | 3.87 | 3.81 | 3.85 | 3.72 |
| ger | 512 | 7.90 | 7.92 | 7.79 | 4.10 | 0.99 | 0.98 | 1.93 | 1.90 | 5.82 | 5.03 |
| ger | 1024 | 10.47 | 10.45 | 8.31 | 6.14 | 0.79 | 0.79 | 1.70 | 1.35 | 9.58 | 7.60 |
| ger | 2048 | 30.85 | 30.96 | 20.79 | 14.34 | 0.67 | 0.67 | 2.16 | 1.45 | 29.99 | 19.98 |
| ger | 4096 | 189 | 189 | 187 | 175 | 0.99 | 0.99 | 1.08 | 1.07 | 188 | 186 |
| gemm | 64 | 10.38 | 9.19 | 7.93 | 6.15 | 0.76 | 0.86 | 1.50 | 1.29 | 9.45 | 5.80 |
| gemm | 128 | 14.47 | 11.39 | 7.93 | 6.15 | 0.55 | 0.70 | 1.85 | 1.29 | 13.42 | 6.82 |
| gemm | 256 | 24.94 | 18.94 | 10.91 | 8.19 | 0.44 | 0.58 | 2.31 | 1.33 | 23.80 | 10.03 |
| gemm | 512 | 45.18 | 33.05 | 21.34 | 21.86 | 0.47 | 0.65 | 1.51 | 0.98 | 44.27 | 20.44 |
| gemm | 1024 | 142 | 82.62 | 90.62 | 88.30 | 0.64 | 1.10 | 0.94 | 1.03 | 140 | 89.69 |
| gemm | 2048 | 961 | 593 | 592 | 543 | 0.62 | 1.00 | 1.09 | 1.09 | 960 | 591 |
| gemm | 4096 | 7418 | 4602 | 4656 | 4096 | 0.63 | 1.01 | 1.12 | 1.14 | 7416 | 4654 |

#### Float64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.57 | 7.56 | 7.50 | 2.05 | 0.99 | 0.99 | 3.69 | 3.66 | 3.77 | 3.73 |
| axpy | 10000 | 7.56 | 7.59 | 7.68 | 2.05 | 1.02 | 1.01 | 3.71 | 3.75 | 3.77 | 3.75 |
| axpy | 100000 | 7.53 | 7.62 | 7.60 | 2.05 | 1.01 | 1.00 | 3.71 | 3.71 | 4.39 | 3.97 |
| axpy | 1000000 | 10.89 | 10.92 | 10.48 | 10.21 | 0.96 | 0.96 | 1.07 | 1.03 | 9.73 | 9.75 |
| axpy | 10000000 | 303 | 303 | 303 | 304 | 1.00 | 1.00 | 1.00 | 1.00 | 302 | 302 |
| scal | 1000 | 7.29 | 7.28 | 7.28 | 2.05 | 1.00 | 1.00 | 3.55 | 3.55 | 3.77 | 3.74 |
| scal | 10000 | 7.29 | 7.28 | 7.39 | 2.05 | 1.01 | 1.01 | 3.55 | 3.60 | 3.78 | 3.76 |
| scal | 100000 | 7.25 | 7.27 | 7.30 | 2.05 | 1.01 | 1.00 | 3.54 | 3.56 | 3.85 | 3.81 |
| scal | 1000000 | 10.39 | 10.40 | 10.39 | 8.19 | 1.00 | 1.00 | 1.27 | 1.27 | 9.54 | 9.54 |
| scal | 10000000 | 208 | 208 | 208 | 208 | 1.00 | 1.00 | 1.00 | 1.00 | 208 | 207 |
| dot | 1000 | 14.97 | 14.94 | 7.94 | 4.10 | 0.53 | 0.53 | 3.64 | 1.94 | 8.52 | 5.74 |
| dot | 10000 | 14.97 | 14.93 | 8.26 | 4.10 | 0.55 | 0.55 | 3.64 | 2.01 | 8.56 | 7.77 |
| dot | 100000 | 15.07 | 14.83 | 15.47 | 10.24 | 1.03 | 1.04 | 1.45 | 1.51 | 9.74 | 10.18 |
| dot | 1000000 | 16.64 | 14.69 | 15.23 | 14.31 | 0.92 | 1.04 | 1.03 | 1.06 | 15.02 | 12.97 |
| dot | 10000000 | 199 | 199 | 197 | 195 | 0.99 | 0.99 | 1.02 | 1.01 | 197 | 196 |
| sum | 1000 | 14.67 | 14.73 | 7.72 | 8.20 | 0.53 | 0.52 | 1.80 | 0.94 | 8.25 | 5.72 |
| sum | 10000 | 14.64 | 14.75 | 8.27 | 8.20 | 0.56 | 0.56 | 1.80 | 1.01 | 8.28 | 7.79 |
| sum | 100000 | 14.70 | 14.63 | 15.18 | 8.20 | 1.03 | 1.04 | 1.79 | 1.85 | 9.72 | 10.08 |
| sum | 1000000 | 14.36 | 14.15 | 14.18 | 12.29 | 0.99 | 1.00 | 1.15 | 1.15 | 12.91 | 11.56 |
| sum | 10000000 | 104 | 104 | 105 | 102 | 1.01 | 1.01 | 1.02 | 1.02 | 103 | 104 |
| gemv | 64 | 9.03 | 9.06 | 8.45 | 16.38 | 0.94 | 0.93 | 0.55 | 0.52 | 8.02 | 4.50 |
| gemv | 128 | 8.60 | 8.63 | 8.54 | 4.09 | 0.99 | 0.99 | 2.11 | 2.08 | 5.37 | 5.30 |
| gemv | 256 | 8.54 | 8.64 | 8.49 | 4.10 | 0.99 | 0.98 | 2.11 | 2.07 | 5.81 | 5.96 |
| gemv | 512 | 8.32 | 8.57 | 8.45 | 4.10 | 1.02 | 0.99 | 2.09 | 2.06 | 7.44 | 5.84 |
| gemv | 1024 | 14.10 | 10.53 | 8.34 | 10.72 | 0.59 | 0.79 | 0.98 | 0.78 | 13.30 | 7.65 |
| gemv | 2048 | 35.84 | 22.69 | 20.97 | 24.58 | 0.59 | 0.92 | 0.92 | 0.85 | 34.95 | 20.24 |
| gemv | 4096 | 164 | 162 | 163 | 163 | 0.99 | 1.00 | 0.99 | 1.00 | 163 | 162 |
| ger | 64 | 7.97 | 8.01 | 8.23 | 2.85 | 1.03 | 1.03 | 2.81 | 2.89 | 3.82 | 3.77 |
| ger | 128 | 7.93 | 7.94 | 8.00 | 4.05 | 1.01 | 1.01 | 1.96 | 1.98 | 3.89 | 3.76 |
| ger | 256 | 7.92 | 7.98 | 7.84 | 4.09 | 0.99 | 0.98 | 1.95 | 1.91 | 4.69 | 3.88 |
| ger | 512 | 7.91 | 7.93 | 7.86 | 4.10 | 0.99 | 0.99 | 1.94 | 1.92 | 6.41 | 5.86 |
| ger | 1024 | 14.44 | 14.42 | 10.54 | 8.19 | 0.73 | 0.73 | 1.76 | 1.29 | 13.64 | 9.82 |
| ger | 2048 | 44.26 | 45.56 | 30.97 | 24.57 | 0.70 | 0.68 | 1.85 | 1.26 | 43.42 | 30.19 |
| ger | 4096 | 349 | 349 | 349 | 351 | 1.00 | 1.00 | 0.99 | 0.99 | 348 | 348 |
| gemm | 64 | 12.42 | 9.20 | 8.25 | 18.42 | 0.66 | 0.90 | 0.50 | 0.45 | 11.32 | 7.56 |
| gemm | 128 | 20.69 | 12.48 | 12.39 | 32.76 | 0.60 | 0.99 | 0.38 | 0.38 | 19.50 | 11.59 |
| gemm | 256 | 117 | 59.65 | 59.67 | 59.76 | 0.51 | 1.00 | 1.00 | 1.00 | 116 | 58.75 |
| gemm | 512 | 824 | 384 | 384 | 422 | 0.47 | 1.00 | 0.91 | 0.91 | 822 | 383 |
| gemm | 1024 | 6416 | 2762 | 2763 | 3333 | 0.43 | 1.00 | 0.83 | 0.83 | 6413 | 2762 |
| gemm | 2048 | 51011 | 21887 | 21676 | 24980 | 0.42 | 0.99 | 0.88 | 0.87 | 51002 | 21669 |
| gemm | 4096 | 408145 | 175419 | 172447 | 195987 | 0.42 | 0.98 | 0.90 | 0.88 | 407350 | 172439 |

#### Complex32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.69 | 7.65 | 7.96 | 2.05 | 1.03 | 1.04 | 3.73 | 3.88 | 3.76 | 3.72 |
| axpy | 10000 | 7.63 | 7.64 | 8.98 | 2.05 | 1.18 | 1.18 | 3.73 | 4.38 | 3.74 | 3.73 |
| axpy | 100000 | 7.62 | 7.61 | 9.03 | 2.05 | 1.19 | 1.19 | 3.71 | 4.40 | 3.93 | 3.91 |
| axpy | 1000000 | 10.58 | 10.56 | 10.47 | 8.20 | 0.99 | 0.99 | 1.29 | 1.28 | 9.41 | 9.65 |
| axpy | 10000000 | 303 | 304 | 303 | 303 | 1.00 | 1.00 | 1.00 | 1.00 | 302 | 303 |
| scal | 1000 | 7.32 | 7.29 | 8.73 | 2.05 | 1.19 | 1.20 | 3.56 | 4.26 | 3.75 | 3.67 |
| scal | 10000 | 7.33 | 7.31 | 9.01 | 2.05 | 1.23 | 1.23 | 3.57 | 4.40 | 3.78 | 3.71 |
| scal | 100000 | 7.29 | 7.25 | 9.02 | 2.05 | 1.24 | 1.24 | 3.54 | 4.40 | 3.80 | 3.80 |
| scal | 1000000 | 10.07 | 10.40 | 10.41 | 8.19 | 1.03 | 1.00 | 1.27 | 1.27 | 9.39 | 9.69 |
| scal | 10000000 | 208 | 208 | 208 | 208 | 1.00 | 1.00 | 1.00 | 1.00 | 208 | 208 |
| dot | 1000 | 15.05 | 15.03 | 9.81 | 4.10 | 0.65 | 0.65 | 3.67 | 2.39 | 7.89 | 5.01 |
| dot | 10000 | 15.13 | 15.02 | 9.85 | 4.10 | 0.65 | 0.66 | 3.66 | 2.40 | 7.96 | 7.31 |
| dot | 100000 | 15.08 | 14.87 | 17.23 | 6.15 | 1.14 | 1.16 | 2.42 | 2.80 | 9.62 | 9.31 |
| dot | 1000000 | 14.80 | 14.56 | 16.31 | 10.24 | 1.10 | 1.12 | 1.42 | 1.59 | 12.90 | 12.53 |
| dot | 10000000 | 197 | 197 | 197 | 193 | 1.00 | 1.00 | 1.02 | 1.02 | 196 | 196 |
| sum | 1000 | 14.87 | 14.76 | 8.86 | 6.16 | 0.60 | 0.60 | 2.40 | 1.44 | 7.87 | 4.84 |
| sum | 10000 | 14.82 | 14.71 | 8.90 | 6.18 | 0.60 | 0.60 | 2.38 | 1.44 | 7.90 | 6.15 |
| sum | 100000 | 14.62 | 14.63 | 16.19 | 8.19 | 1.11 | 1.11 | 1.79 | 1.98 | 9.53 | 8.85 |
| sum | 1000000 | 14.61 | 13.86 | 15.06 | 10.24 | 1.03 | 1.09 | 1.35 | 1.47 | 12.14 | 10.34 |
| sum | 10000000 | 103 | 103 | 103 | 101 | 1.00 | 1.00 | 1.02 | 1.01 | 102 | 102 |
| gemv | 64 | 9.09 | 9.12 | 11.48 | 2.70 | 1.26 | 1.26 | 3.38 | 4.25 | 7.31 | 3.89 |
| gemv | 128 | 8.60 | 8.68 | 11.79 | 2.72 | 1.37 | 1.36 | 3.20 | 4.34 | 4.88 | 4.20 |
| gemv | 256 | 8.64 | 8.70 | 11.72 | 2.69 | 1.36 | 1.35 | 3.23 | 4.35 | 5.27 | 4.83 |
| gemv | 512 | 8.73 | 8.56 | 11.80 | 5.07 | 1.35 | 1.38 | 1.69 | 2.33 | 6.05 | 5.71 |
| gemv | 1024 | 8.54 | 8.47 | 11.82 | 6.15 | 1.38 | 1.39 | 1.38 | 1.92 | 7.57 | 7.84 |
| gemv | 2048 | 17.29 | 16.80 | 18.79 | 42.99 | 1.09 | 1.12 | 0.39 | 0.44 | 16.50 | 18.07 |
| gemv | 4096 | 162 | 162 | 162 | 167 | 1.00 | 1.00 | 0.97 | 0.98 | 161 | 161 |
| ger | 64 | 8.02 | 8.04 | 7.84 | 2.05 | 0.98 | 0.98 | 3.92 | 3.83 | 3.76 | 3.81 |
| ger | 128 | 7.96 | 8.05 | 8.30 | 2.05 | 1.04 | 1.03 | 3.93 | 4.05 | 3.80 | 3.75 |
| ger | 256 | 8.01 | 8.03 | 7.93 | 2.05 | 0.99 | 0.99 | 3.92 | 3.87 | 4.02 | 3.85 |
| ger | 512 | 8.13 | 8.02 | 8.00 | 4.10 | 0.98 | 1.00 | 1.96 | 1.95 | 5.88 | 5.80 |
| ger | 1024 | 10.96 | 10.90 | 10.42 | 8.19 | 0.95 | 0.96 | 1.33 | 1.27 | 10.05 | 9.70 |
| ger | 2048 | 33.14 | 33.14 | 28.79 | 24.52 | 0.87 | 0.87 | 1.35 | 1.17 | 32.27 | 28.09 |
| ger | 4096 | 349 | 349 | 349 | 351 | 1.00 | 1.00 | 0.99 | 0.99 | 348 | 348 |
| gemm | 64 | 9.22 | 9.23 | 8.07 | 8.55 | 0.88 | 0.87 | 1.08 | 0.94 | 5.89 | 6.45 |
| gemm | 128 | 9.25 | 9.22 | 8.94 | 8.73 | 0.97 | 0.97 | 1.06 | 1.02 | 8.20 | 8.14 |
| gemm | 256 | 23.12 | 22.77 | 26.74 | 14.85 | 1.16 | 1.17 | 1.53 | 1.80 | 21.93 | 26.09 |
| gemm | 512 | 130 | 129 | 149 | 69.67 | 1.15 | 1.16 | 1.85 | 2.14 | 129 | 149 |
| gemm | 1024 | 546 | 420 | 1041 | 439 | 1.91 | 2.48 | 0.96 | 2.37 | 545 | 1040 |
| gemm | 2048 | 4123 | 3212 | 8441 | 3631 | 2.05 | 2.63 | 0.88 | 2.32 | 4121 | 8437 |
| gemm | 4096 | 31856 | 27579 | 72626 | 29237 | 2.28 | 2.63 | 0.94 | 2.48 | 31849 | 72620 |

#### Complex64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.64 | 7.51 | 7.92 | 2.05 | 1.04 | 1.05 | 3.66 | 3.86 | 3.85 | 3.95 |
| axpy | 10000 | 7.29 | 7.62 | 9.11 | 2.05 | 1.25 | 1.19 | 3.72 | 4.44 | 3.94 | 3.82 |
| axpy | 100000 | 7.58 | 7.55 | 9.03 | 4.10 | 1.19 | 1.20 | 1.84 | 2.20 | 6.36 | 6.87 |
| axpy | 1000000 | 31.51 | 31.30 | 30.99 | 22.54 | 0.98 | 0.99 | 1.39 | 1.38 | 30.29 | 30.07 |
| axpy | 10000000 | 608 | 608 | 607 | 606 | 1.00 | 1.00 | 1.00 | 1.00 | 607 | 606 |
| scal | 1000 | 7.31 | 7.30 | 8.85 | 2.05 | 1.21 | 1.21 | 3.56 | 4.32 | 3.80 | 3.90 |
| scal | 10000 | 7.33 | 7.32 | 9.07 | 2.05 | 1.24 | 1.24 | 3.57 | 4.43 | 3.81 | 3.75 |
| scal | 100000 | 7.36 | 7.22 | 9.08 | 4.10 | 1.23 | 1.26 | 1.76 | 2.22 | 5.90 | 5.85 |
| scal | 1000000 | 24.72 | 24.07 | 24.71 | 16.38 | 1.00 | 1.03 | 1.47 | 1.51 | 23.96 | 23.90 |
| scal | 10000000 | 417 | 417 | 417 | 414 | 1.00 | 1.00 | 1.01 | 1.01 | 416 | 416 |
| dot | 1000 | 14.14 | 14.99 | 9.86 | 6.14 | 0.70 | 0.66 | 2.44 | 1.60 | 9.66 | 7.98 |
| dot | 10000 | 14.21 | 14.77 | 17.18 | 8.19 | 1.21 | 1.16 | 1.80 | 2.10 | 9.76 | 11.32 |
| dot | 100000 | 14.90 | 14.85 | 17.05 | 10.24 | 1.14 | 1.15 | 1.45 | 1.67 | 11.59 | 12.25 |
| dot | 1000000 | 39.13 | 21.42 | 41.93 | 20.50 | 1.07 | 1.96 | 1.05 | 2.05 | 37.57 | 41.00 |
| dot | 10000000 | 410 | 387 | 397 | 384 | 0.97 | 1.03 | 1.01 | 1.03 | 408 | 396 |
| sum | 1000 | 13.92 | 14.74 | 7.90 | 8.20 | 0.57 | 0.54 | 1.80 | 0.96 | 9.20 | 5.98 |
| sum | 10000 | 13.96 | 14.67 | 15.28 | 8.20 | 1.10 | 1.04 | 1.79 | 1.86 | 9.25 | 11.05 |
| sum | 100000 | 14.81 | 14.68 | 16.19 | 10.24 | 1.09 | 1.10 | 1.43 | 1.58 | 9.96 | 11.43 |
| sum | 1000000 | 16.64 | 16.63 | 19.62 | 16.38 | 1.18 | 1.18 | 1.01 | 1.20 | 15.22 | 18.77 |
| sum | 10000000 | 199 | 199 | 201 | 196 | 1.01 | 1.01 | 1.02 | 1.03 | 197 | 200 |
| gemv | 64 | 18.84 | 12.70 | 11.81 | 4.10 | 0.63 | 0.93 | 3.10 | 2.88 | 17.88 | 5.75 |
| gemv | 128 | 8.66 | 8.69 | 11.83 | 4.10 | 1.37 | 1.36 | 2.12 | 2.89 | 5.85 | 6.61 |
| gemv | 256 | 8.44 | 8.62 | 11.86 | 6.14 | 1.41 | 1.38 | 1.40 | 1.93 | 7.43 | 9.99 |
| gemv | 512 | 14.42 | 10.43 | 12.85 | 18.34 | 0.89 | 1.23 | 0.57 | 0.70 | 13.64 | 12.14 |
| gemv | 1024 | 37.09 | 20.78 | 34.95 | 16.39 | 0.94 | 1.68 | 1.27 | 2.13 | 36.16 | 34.12 |
| gemv | 2048 | 122 | 86.13 | 129 | 86.81 | 1.06 | 1.50 | 0.99 | 1.49 | 121 | 128 |
| gemv | 4096 | 446 | 323 | 448 | 321 | 1.00 | 1.39 | 1.01 | 1.39 | 445 | 447 |
| ger | 64 | 7.97 | 8.07 | 8.65 | 4.10 | 1.09 | 1.07 | 1.97 | 2.11 | 4.47 | 3.83 |
| ger | 128 | 8.03 | 8.05 | 8.37 | 4.10 | 1.04 | 1.04 | 1.96 | 2.04 | 4.86 | 4.54 |
| ger | 256 | 7.94 | 7.94 | 7.99 | 4.10 | 1.01 | 1.01 | 1.94 | 1.95 | 6.89 | 6.81 |
| ger | 512 | 16.43 | 16.42 | 16.43 | 6.15 | 1.00 | 1.00 | 2.67 | 2.67 | 15.67 | 16.00 |
| ger | 1024 | 50.35 | 51.42 | 50.07 | 16.38 | 0.99 | 0.97 | 3.14 | 3.06 | 49.49 | 49.15 |
| ger | 2048 | 182 | 183 | 181 | 176 | 1.00 | 0.99 | 1.04 | 1.03 | 181 | 180 |
| ger | 4096 | 703 | 703 | 701 | 704 | 1.00 | 1.00 | 1.00 | 1.00 | 702 | 700 |
| gemm | 64 | 32.91 | 17.08 | 32.88 | 60.47 | 1.00 | 1.92 | 0.28 | 0.54 | 31.79 | 32.02 |
| gemm | 128 | 61.59 | 30.86 | 61.51 | 114 | 1.00 | 1.99 | 0.27 | 0.54 | 60.66 | 60.64 |
| gemm | 256 | 443 | 193 | 442 | 227 | 1.00 | 2.29 | 0.85 | 1.95 | 442 | 442 |
| gemm | 512 | 3266 | 1394 | 3266 | 1418 | 1.00 | 2.34 | 0.98 | 2.30 | 3264 | 3264 |
| gemm | 1024 | 25592 | 10866 | 25594 | 12502 | 1.00 | 2.36 | 0.87 | 2.05 | 25586 | 25587 |
| gemm | 2048 | 203880 | 86415 | 203824 | 97974 | 1.00 | 2.36 | 0.88 | 2.08 | 203872 | 203811 |
| gemm | 4096 | 1626090 | 689879 | 1627047 | 780826 | 1.00 | 2.36 | 0.88 | 2.08 | 1625554 | 1625200 |

## The second pass (2026-11-23, NumLean `4a10e94a`, NumLeanOpenCL `dev-ring`)

The baseline was measured again first (NumLean `6414330c`, `docs/performance/results/2026-11-23/ring_baseline.txt`):
it agreed with the tables below within the noise. Then, in NumLean (its `docs/performance/device.md`,
"2026-11-23"):

* **gemm**: the exact loads of `gemmRegB` (vector loads without a condition, `K / bk` tiles, for launches whose
  tiles are inside the matrices: every size that is a multiple of the block); `Float32` `4096³` 4.94 → 4.87 ms,
  `1024³` 100 → 97–113 µs (the device clock varies between runs; `--gemm-tiles`: 98 against 100–102 without
  the exact loads). `64 x 128` tiles are not faster than `128²` without the pipeline of `gemm_rc`; the pipeline
  (prefetch in registers, two shared buffers) is not done.
* **ger**: `gerS` on a launch over the two axes of the matrix (no division per entry): `Float32` `2048²` 35.0 →
  20.8 µs (hand-written 30.9, cuBLAS 14.4), `Float64` `2048²` 37.1 → 30.9.
* **complex sum/dot**: one launch below `2 ^ 14` entries, the fresh pair read as the complex scalar: 43–46 → 8–10 µs
  up to `10^4`, 15–17 µs from `10^5` (two launches). `Complex64` `dot` `10^4` is 24.8 µs: one group of `double`
  complex products is bound by the `double` rate of one compute unit (open: more groups for the 8-byte complex
  scalars).
* **complex ger**: `cgerS`, one launch over the entries, equal to `cgerR` in every model: 36 → 7.6–8.3 µs up to
  `512²`, `Complex32` `2048²` 139 → 28.8 (hand-written 33.3).
* **complex gemm**: plain operands read as they are, the fresh product not filled: one launch; `Complex32` `64²`
  35.5 → 7.9 µs, `128²` 35.6 → 10.4; from `512²` the tile is not register-blocked: 1.9–2.3x of the hand-written
  kernel (open). `Complex64` products are at the unfused hand-written kernel; fusing needs the complex rounding
  law re-proved for a fused product (open).
* **codegen** (NumLeanNativeFalse): the device compiler no longer folds elementary functions of constants (`k_opq`),
  the host text keeps IEEE semantics under `-ffast-math` (clang pragmas); the host's copy without bounds tests
  computes indices at `ptrdiff_t` (a device keeps the wrap: plain signed `int` made the `128²` gemm tile 12 %
  slower at `1024³`).

The `kernelBenchmark` line "FAILED: checksums" of `axpy` was the benchmark's: the two sides make different
numbers of threaded calls; the checksum is now one call from the same `y`.

### The gaps after the second pass (generated against the fused hand-written kernel, from `10^3` / `128²`)

| operation | gap | what is open |
|---|---|---|
| gemm `Float32` | `1024³` 1.17x in the full run (97–113 µs across runs against 83: the device clock varies; the tile alone 98 µs), `2048³`–`4096³` 1.05x (cuBLAS 1.10–1.18x) | the pipeline of `gemm_rc`: next tile in registers, two shared buffers, one barrier per tile |
| gemv `Float64` `1024²`–`2048²` | 1.36x | the halving tree has two barriers per level and 256 lanes per row; fewer lanes per row / one barrier per level |
| dot, sum `Float32` `10^5`–`10^6` | 0.96–0.99x | — (parity) |
| complex dot `Complex64` `10^4` | 1.67x | more groups for 8-byte complex scalars (`reduceGroups` by the scalar) |
| complex gemm `Complex32` from `512²` | 1.9–2.6x | a register-blocked complex tile |
| complex gemm `Complex64` | 2.3x of the fused kernel (1.0x of the unfused one) | fused complex products with the rounding law re-proved |
| complex gemv | 1.3–2.3x | as the real gemv; fused products |
| complex axpy, scal | 1.1–1.25x below `10^6` | the host cost of `cupdK` |


### Tables (2026-11-23; hand-written and cuBLAS columns from the baseline run of the same day)

#### Float32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.66 | 7.14 | 7.05 | 2.05 | 0.92 | 0.99 | 3.48 | 3.44 | 3.73 | 3.65 |
| axpy | 10000 | 7.18 | 7.40 | 7.21 | 2.05 | 1.00 | 0.97 | 3.61 | 3.52 | 3.73 | 3.66 |
| axpy | 100000 | 7.62 | 7.53 | 7.17 | 2.05 | 0.94 | 0.95 | 3.67 | 3.50 | 3.81 | 3.74 |
| axpy | 1000000 | 8.34 | 8.35 | 8.30 | 8.25 | 1.00 | 0.99 | 1.01 | 1.01 | 7.26 | 7.58 |
| axpy | 10000000 | 150 | 150 | 150 | 151 | 1.00 | 1.00 | 1.00 | 0.99 | 149 | 149 |
| scal | 1000 | 7.44 | 6.91 | 6.86 | 2.05 | 0.92 | 0.99 | 3.37 | 3.35 | 3.73 | 3.71 |
| scal | 10000 | 7.39 | 7.21 | 6.95 | 2.05 | 0.94 | 0.96 | 3.52 | 3.39 | 3.73 | 3.65 |
| scal | 100000 | 7.34 | 7.21 | 6.92 | 2.05 | 0.94 | 0.96 | 3.52 | 3.38 | 3.76 | 3.73 |
| scal | 1000000 | 8.28 | 8.28 | 7.17 | 6.15 | 0.87 | 0.87 | 1.35 | 1.17 | 7.51 | 6.36 |
| scal | 10000000 | 48.52 | 48.47 | 49.17 | 51.80 | 1.01 | 1.01 | 0.94 | 0.95 | 47.60 | 48.24 |
| dot | 1000 | 15.11 | 13.98 | 7.61 | 4.10 | 0.50 | 0.54 | 3.41 | 1.86 | 7.88 | 4.66 |
| dot | 10000 | 14.07 | 14.79 | 7.53 | 4.16 | 0.54 | 0.51 | 3.55 | 1.81 | 7.95 | 6.05 |
| dot | 100000 | 15.08 | 14.71 | 14.57 | 6.14 | 0.97 | 0.99 | 2.40 | 2.37 | 9.56 | 8.53 |
| dot | 1000000 | 14.86 | 14.61 | 14.45 | 7.54 | 0.97 | 0.99 | 1.94 | 1.92 | 12.49 | 10.15 |
| dot | 10000000 | 104 | 104 | 103 | 100 | 0.98 | 0.99 | 1.04 | 1.02 | 103 | 102 |
| sum | 1000 | 13.87 | 13.79 | 7.27 | 4.10 | 0.52 | 0.53 | 3.36 | 1.77 | 8.03 | 4.47 |
| sum | 10000 | 13.86 | 14.56 | 7.24 | 4.10 | 0.52 | 0.50 | 3.55 | 1.77 | 8.00 | 5.87 |
| sum | 100000 | 14.80 | 14.49 | 14.18 | 6.21 | 0.96 | 0.98 | 2.33 | 2.28 | 9.51 | 8.42 |
| sum | 1000000 | 14.68 | 14.35 | 14.06 | 6.20 | 0.96 | 0.98 | 2.31 | 2.27 | 12.08 | 9.49 |
| sum | 10000000 | 27.08 | 27.12 | 22.54 | 18.63 | 0.83 | 0.83 | 1.46 | 1.21 | 25.57 | 21.73 |
| gemv | 64 | 9.13 | 8.93 | 7.91 | 2.63 | 0.87 | 0.89 | 3.40 | 3.01 | 5.90 | 3.78 |
| gemv | 128 | 8.64 | 8.45 | 7.88 | 2.65 | 0.91 | 0.93 | 3.19 | 2.98 | 4.60 | 3.86 |
| gemv | 256 | 8.76 | 8.56 | 7.91 | 2.71 | 0.90 | 0.92 | 3.16 | 2.92 | 5.06 | 4.41 |
| gemv | 512 | 8.74 | 8.48 | 7.92 | 4.09 | 0.91 | 0.93 | 2.07 | 1.94 | 5.89 | 5.91 |
| gemv | 1024 | 8.68 | 8.35 | 7.93 | 4.11 | 0.91 | 0.95 | 2.03 | 1.93 | 7.62 | 6.66 |
| gemv | 2048 | 14.38 | 14.42 | 12.38 | 22.75 | 0.86 | 0.86 | 0.63 | 0.54 | 13.62 | 11.61 |
| gemv | 4096 | 84.03 | 83.56 | 82.37 | 83.64 | 0.98 | 0.99 | 1.00 | 0.98 | 83.19 | 81.49 |
| ger | 64 | 8.09 | 7.94 | 7.72 | 2.05 | 0.95 | 0.97 | 3.87 | 3.76 | 3.75 | 3.73 |
| ger | 128 | 8.07 | 7.95 | 7.81 | 2.05 | 0.97 | 0.98 | 3.88 | 3.81 | 3.75 | 3.80 |
| ger | 256 | 8.05 | 7.94 | 7.38 | 2.05 | 0.92 | 0.93 | 3.87 | 3.60 | 3.90 | 3.75 |
| ger | 512 | 8.08 | 7.93 | 7.60 | 4.10 | 0.94 | 0.96 | 1.93 | 1.85 | 5.81 | 5.05 |
| ger | 1024 | 10.47 | 10.46 | 8.30 | 6.16 | 0.79 | 0.79 | 1.70 | 1.35 | 9.57 | 7.59 |
| ger | 2048 | 30.93 | 30.90 | 20.80 | 14.40 | 0.67 | 0.67 | 2.15 | 1.44 | 30.08 | 20.10 |
| ger | 4096 | 189 | 189 | 186 | 178 | 0.98 | 0.98 | 1.06 | 1.05 | 189 | 185 |
| gemm | 64 | 10.39 | 9.18 | 7.50 | 6.15 | 0.72 | 0.82 | 1.49 | 1.22 | 9.34 | 5.73 |
| gemm | 128 | 14.53 | 12.47 | 7.48 | 6.21 | 0.51 | 0.60 | 2.01 | 1.21 | 13.50 | 6.30 |
| gemm | 256 | 24.78 | 19.00 | 10.97 | 6.15 | 0.44 | 0.58 | 3.09 | 1.78 | 23.70 | 10.13 |
| gemm | 512 | 45.18 | 33.06 | 25.15 | 20.71 | 0.56 | 0.76 | 1.60 | 1.21 | 44.02 | 24.32 |
| gemm | 1024 | 142 | 83.05 | 111 | 84.42 | 0.78 | 1.34 | 0.98 | 1.32 | 140 | 110 |
| gemm | 2048 | 944 | 593 | 620 | 561 | 0.66 | 1.05 | 1.06 | 1.10 | 943 | 619 |
| gemm | 4096 | 7379 | 4604 | 4867 | 4129 | 0.66 | 1.06 | 1.12 | 1.18 | 7375 | 4863 |

#### Float64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.83 | 7.50 | 7.17 | 2.05 | 0.92 | 0.96 | 3.66 | 3.50 | 3.82 | 3.72 |
| axpy | 10000 | 7.77 | 7.65 | 7.32 | 2.05 | 0.94 | 0.96 | 3.73 | 3.57 | 3.80 | 3.72 |
| axpy | 100000 | 7.73 | 7.53 | 7.25 | 2.05 | 0.94 | 0.96 | 3.67 | 3.54 | 4.54 | 4.02 |
| axpy | 1000000 | 10.96 | 10.85 | 10.51 | 8.25 | 0.96 | 0.97 | 1.32 | 1.27 | 9.81 | 9.62 |
| axpy | 10000000 | 303 | 304 | 303 | 311 | 1.00 | 1.00 | 0.98 | 0.98 | 302 | 302 |
| scal | 1000 | 7.34 | 7.15 | 6.96 | 2.05 | 0.95 | 0.97 | 3.49 | 3.40 | 3.99 | 3.74 |
| scal | 10000 | 7.48 | 7.32 | 7.15 | 2.05 | 0.96 | 0.98 | 3.57 | 3.49 | 3.79 | 3.73 |
| scal | 100000 | 7.45 | 7.28 | 7.03 | 2.05 | 0.94 | 0.96 | 3.55 | 3.43 | 3.84 | 3.84 |
| scal | 1000000 | 10.40 | 10.42 | 10.43 | 8.20 | 1.00 | 1.00 | 1.27 | 1.27 | 9.66 | 9.70 |
| scal | 10000000 | 208 | 208 | 208 | 212 | 1.00 | 1.00 | 0.98 | 0.98 | 207 | 208 |
| dot | 1000 | 14.96 | 15.06 | 7.64 | 4.22 | 0.51 | 0.51 | 3.57 | 1.81 | 8.50 | 5.60 |
| dot | 10000 | 15.17 | 15.03 | 8.33 | 4.14 | 0.55 | 0.55 | 3.63 | 2.01 | 8.67 | 7.79 |
| dot | 100000 | 15.12 | 14.92 | 14.58 | 8.26 | 0.96 | 0.98 | 1.81 | 1.77 | 9.75 | 10.25 |
| dot | 1000000 | 16.65 | 14.69 | 14.57 | 12.44 | 0.88 | 0.99 | 1.18 | 1.17 | 15.03 | 12.66 |
| dot | 10000000 | 199 | 199 | 197 | 199 | 0.99 | 0.99 | 1.00 | 0.99 | 197 | 196 |
| sum | 1000 | 14.07 | 14.79 | 7.31 | 8.26 | 0.52 | 0.49 | 1.79 | 0.88 | 8.43 | 5.74 |
| sum | 10000 | 14.91 | 14.69 | 8.31 | 8.26 | 0.56 | 0.57 | 1.78 | 1.01 | 8.27 | 7.78 |
| sum | 100000 | 14.89 | 14.65 | 14.36 | 8.26 | 0.96 | 0.98 | 1.77 | 1.74 | 9.75 | 10.16 |
| sum | 1000000 | 14.21 | 14.22 | 14.16 | 12.36 | 1.00 | 1.00 | 1.15 | 1.15 | 12.77 | 11.56 |
| sum | 10000000 | 104 | 104 | 105 | 104 | 1.01 | 1.01 | 1.01 | 1.01 | 103 | 104 |
| gemv | 64 | 9.07 | 9.03 | 7.90 | 16.53 | 0.87 | 0.87 | 0.55 | 0.48 | 8.06 | 4.16 |
| gemv | 128 | 8.67 | 8.56 | 7.95 | 4.09 | 0.92 | 0.93 | 2.09 | 1.94 | 5.40 | 5.41 |
| gemv | 256 | 8.75 | 8.55 | 7.95 | 4.10 | 0.91 | 0.93 | 2.09 | 1.94 | 5.84 | 5.98 |
| gemv | 512 | 8.54 | 8.49 | 8.59 | 4.11 | 1.01 | 1.01 | 2.07 | 2.09 | 7.53 | 7.82 |
| gemv | 1024 | 14.12 | 10.55 | 14.49 | 11.21 | 1.03 | 1.37 | 0.94 | 1.29 | 13.32 | 13.82 |
| gemv | 2048 | 36.28 | 22.70 | 30.96 | 24.86 | 0.85 | 1.36 | 0.91 | 1.25 | 35.38 | 30.04 |
| gemv | 4096 | 165 | 162 | 164 | 166 | 0.99 | 1.01 | 0.98 | 0.99 | 164 | 163 |
| ger | 64 | 8.07 | 7.91 | 7.75 | 2.27 | 0.96 | 0.98 | 3.49 | 3.41 | 3.80 | 3.70 |
| ger | 128 | 8.07 | 7.92 | 7.64 | 2.06 | 0.95 | 0.96 | 3.85 | 3.72 | 3.91 | 3.74 |
| ger | 256 | 8.08 | 7.89 | 7.46 | 2.05 | 0.92 | 0.95 | 3.85 | 3.64 | 4.75 | 3.87 |
| ger | 512 | 8.06 | 7.88 | 7.48 | 4.11 | 0.93 | 0.95 | 1.92 | 1.82 | 6.47 | 5.83 |
| ger | 1024 | 14.44 | 14.42 | 10.55 | 8.26 | 0.73 | 0.73 | 1.75 | 1.28 | 13.63 | 9.76 |
| ger | 2048 | 44.82 | 45.25 | 30.91 | 24.87 | 0.69 | 0.68 | 1.82 | 1.24 | 43.97 | 30.00 |
| ger | 4096 | 349 | 349 | 349 | 357 | 1.00 | 1.00 | 0.98 | 0.98 | 348 | 348 |
| gemm | 64 | 12.45 | 9.16 | 8.31 | 16.53 | 0.67 | 0.91 | 0.55 | 0.50 | 11.50 | 7.54 |
| gemm | 128 | 22.68 | 13.61 | 12.49 | 28.97 | 0.55 | 0.92 | 0.47 | 0.43 | 21.64 | 11.76 |
| gemm | 256 | 127 | 57.60 | 59.27 | 55.84 | 0.47 | 1.03 | 1.03 | 1.06 | 126 | 58.31 |
| gemm | 512 | 832 | 377 | 383 | 425 | 0.46 | 1.02 | 0.89 | 0.90 | 831 | 382 |
| gemm | 1024 | 6416 | 2762 | 2776 | 3384 | 0.43 | 1.01 | 0.82 | 0.82 | 6413 | 2774 |
| gemm | 2048 | 51003 | 21885 | 21676 | 25322 | 0.42 | 0.99 | 0.86 | 0.86 | 50995 | 21666 |
| gemm | 4096 | 408310 | 175385 | 172447 | 200292 | 0.42 | 0.98 | 0.88 | 0.86 | 407508 | 172425 |

#### Complex32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.88 | 7.33 | 8.27 | 2.05 | 1.05 | 1.13 | 3.58 | 4.04 | 3.74 | 3.73 |
| axpy | 10000 | 7.91 | 7.68 | 8.78 | 2.05 | 1.11 | 1.14 | 3.75 | 4.28 | 3.77 | 3.71 |
| axpy | 100000 | 7.84 | 7.67 | 8.61 | 2.05 | 1.10 | 1.12 | 3.73 | 4.19 | 3.96 | 3.97 |
| axpy | 1000000 | 10.66 | 10.58 | 10.49 | 8.25 | 0.98 | 0.99 | 1.28 | 1.27 | 9.60 | 9.65 |
| axpy | 10000000 | 304 | 303 | 303 | 308 | 1.00 | 1.00 | 0.98 | 0.98 | 303 | 302 |
| scal | 1000 | 7.51 | 7.35 | 7.97 | 2.04 | 1.06 | 1.08 | 3.60 | 3.90 | 3.72 | 3.71 |
| scal | 10000 | 7.56 | 7.38 | 8.67 | 2.05 | 1.15 | 1.17 | 3.60 | 4.23 | 3.78 | 3.69 |
| scal | 100000 | 7.49 | 7.34 | 8.75 | 2.05 | 1.17 | 1.19 | 3.58 | 4.27 | 3.80 | 3.81 |
| scal | 1000000 | 10.38 | 10.39 | 10.38 | 8.25 | 1.00 | 1.00 | 1.26 | 1.26 | 9.66 | 9.62 |
| scal | 10000000 | 208 | 208 | 208 | 212 | 1.00 | 1.00 | 0.98 | 0.98 | 207 | 208 |
| dot | 1000 | 15.31 | 15.09 | 9.45 | 4.10 | 0.62 | 0.63 | 3.68 | 2.30 | 7.95 | 5.10 |
| dot | 10000 | 15.41 | 15.09 | 9.50 | 4.10 | 0.62 | 0.63 | 3.68 | 2.31 | 8.07 | 7.44 |
| dot | 100000 | 15.31 | 14.97 | 16.56 | 6.15 | 1.08 | 1.11 | 2.43 | 2.69 | 9.65 | 9.34 |
| dot | 1000000 | 15.04 | 14.56 | 16.41 | 8.28 | 1.09 | 1.13 | 1.76 | 1.98 | 12.95 | 12.65 |
| dot | 10000000 | 197 | 197 | 197 | 196 | 1.00 | 1.00 | 1.00 | 1.00 | 196 | 196 |
| sum | 1000 | 15.14 | 14.88 | 8.08 | 6.15 | 0.53 | 0.54 | 2.42 | 1.31 | 7.86 | 4.82 |
| sum | 10000 | 15.10 | 14.91 | 8.07 | 6.16 | 0.53 | 0.54 | 2.42 | 1.31 | 7.88 | 6.25 |
| sum | 100000 | 15.11 | 14.75 | 15.23 | 8.19 | 1.01 | 1.03 | 1.80 | 1.86 | 9.58 | 8.95 |
| sum | 1000000 | 14.85 | 13.98 | 15.10 | 10.34 | 1.02 | 1.08 | 1.35 | 1.46 | 12.31 | 10.43 |
| sum | 10000000 | 103 | 103 | 103 | 103 | 1.00 | 1.00 | 1.00 | 0.99 | 102 | 102 |
| gemv | 64 | 9.61 | 9.14 | 11.74 | 2.64 | 1.22 | 1.28 | 3.47 | 4.45 | 7.40 | 3.87 |
| gemv | 128 | 9.33 | 8.74 | 11.71 | 2.62 | 1.26 | 1.34 | 3.34 | 4.47 | 4.83 | 4.28 |
| gemv | 256 | 9.32 | 8.62 | 11.74 | 2.63 | 1.26 | 1.36 | 3.28 | 4.46 | 5.23 | 4.83 |
| gemv | 512 | 8.91 | 8.52 | 11.60 | 5.06 | 1.30 | 1.36 | 1.68 | 2.29 | 6.07 | 5.89 |
| gemv | 1024 | 8.79 | 8.47 | 11.78 | 6.15 | 1.34 | 1.39 | 1.38 | 1.92 | 7.79 | 8.01 |
| gemv | 2048 | 17.28 | 17.64 | 16.52 | 43.33 | 0.96 | 0.94 | 0.41 | 0.38 | 16.47 | 15.83 |
| gemv | 4096 | 162 | 162 | 162 | 168 | 1.00 | 1.00 | 0.97 | 0.96 | 161 | 161 |
| ger | 64 | 8.66 | 8.04 | 7.88 | 2.05 | 0.91 | 0.98 | 3.92 | 3.84 | 3.82 | 3.73 |
| ger | 128 | 8.62 | 7.98 | 7.87 | 2.05 | 0.91 | 0.99 | 3.89 | 3.84 | 3.88 | 3.74 |
| ger | 256 | 8.19 | 7.95 | 7.63 | 2.06 | 0.93 | 0.96 | 3.86 | 3.71 | 4.02 | 3.84 |
| ger | 512 | 8.19 | 7.96 | 7.61 | 4.10 | 0.93 | 0.96 | 1.94 | 1.86 | 5.90 | 5.79 |
| ger | 1024 | 10.92 | 10.91 | 10.44 | 8.25 | 0.96 | 0.96 | 1.32 | 1.27 | 10.03 | 9.81 |
| ger | 2048 | 33.26 | 33.04 | 28.82 | 24.35 | 0.87 | 0.87 | 1.36 | 1.18 | 32.37 | 28.28 |
| ger | 4096 | 349 | 349 | 349 | 357 | 1.00 | 1.00 | 0.98 | 0.98 | 348 | 348 |
| gemm | 64 | 9.43 | 9.27 | 7.91 | 8.57 | 0.84 | 0.85 | 1.08 | 0.92 | 5.89 | 6.39 |
| gemm | 128 | 9.40 | 9.20 | 10.40 | 8.73 | 1.11 | 1.13 | 1.05 | 1.19 | 8.21 | 9.58 |
| gemm | 256 | 23.14 | 22.77 | 26.75 | 14.89 | 1.16 | 1.17 | 1.53 | 1.80 | 21.94 | 26.18 |
| gemm | 512 | 130 | 130 | 154 | 64.03 | 1.19 | 1.19 | 2.02 | 2.41 | 129 | 153 |
| gemm | 1024 | 549 | 420 | 1044 | 452 | 1.90 | 2.48 | 0.93 | 2.31 | 548 | 1043 |
| gemm | 2048 | 4126 | 3208 | 8445 | 3666 | 2.05 | 2.63 | 0.88 | 2.30 | 4124 | 8441 |
| gemm | 4096 | 31882 | 27615 | 72773 | 29436 | 2.28 | 2.64 | 0.94 | 2.47 | 31874 | 72753 |

#### Complex64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.91 | 7.53 | 8.23 | 2.05 | 1.04 | 1.09 | 3.67 | 4.01 | 3.94 | 3.83 |
| axpy | 10000 | 8.28 | 7.58 | 8.81 | 2.05 | 1.06 | 1.16 | 3.69 | 4.29 | 4.05 | 3.81 |
| axpy | 100000 | 7.82 | 7.47 | 8.81 | 4.10 | 1.13 | 1.18 | 1.82 | 2.15 | 6.46 | 6.66 |
| axpy | 1000000 | 31.52 | 31.38 | 31.11 | 20.77 | 0.99 | 0.99 | 1.51 | 1.50 | 30.30 | 30.39 |
| axpy | 10000000 | 608 | 608 | 607 | 617 | 1.00 | 1.00 | 0.99 | 0.98 | 607 | 606 |
| scal | 1000 | 7.57 | 7.26 | 8.17 | 2.05 | 1.08 | 1.13 | 3.54 | 3.99 | 3.85 | 3.77 |
| scal | 10000 | 7.97 | 7.27 | 9.06 | 2.05 | 1.14 | 1.25 | 3.54 | 4.42 | 3.87 | 3.81 |
| scal | 100000 | 7.53 | 7.21 | 8.55 | 4.10 | 1.14 | 1.18 | 1.76 | 2.08 | 5.94 | 5.87 |
| scal | 1000000 | 24.71 | 24.09 | 24.71 | 14.46 | 1.00 | 1.03 | 1.67 | 1.71 | 23.94 | 23.88 |
| scal | 10000000 | 417 | 417 | 417 | 423 | 1.00 | 1.00 | 0.99 | 0.99 | 416 | 416 |
| dot | 1000 | 15.83 | 14.85 | 9.64 | 6.35 | 0.61 | 0.65 | 2.34 | 1.52 | 9.86 | 8.02 |
| dot | 10000 | 16.25 | 14.87 | 24.82 | 7.40 | 1.53 | 1.67 | 2.01 | 3.36 | 9.98 | 24.28 |
| dot | 100000 | 15.27 | 14.76 | 16.43 | 10.31 | 1.08 | 1.11 | 1.43 | 1.59 | 11.59 | 12.08 |
| dot | 1000000 | 39.13 | 21.47 | 41.95 | 18.74 | 1.07 | 1.95 | 1.15 | 2.24 | 37.55 | 41.01 |
| dot | 10000000 | 411 | 387 | 397 | 397 | 0.97 | 1.03 | 0.97 | 1.00 | 409 | 396 |
| sum | 1000 | 15.10 | 14.54 | 8.02 | 8.26 | 0.53 | 0.55 | 1.76 | 0.97 | 9.21 | 5.93 |
| sum | 10000 | 15.86 | 14.62 | 10.43 | 8.26 | 0.66 | 0.71 | 1.77 | 1.26 | 9.32 | 9.91 |
| sum | 100000 | 15.20 | 14.56 | 15.82 | 8.26 | 1.04 | 1.09 | 1.76 | 1.92 | 10.02 | 11.42 |
| sum | 1000000 | 16.62 | 16.63 | 19.60 | 14.47 | 1.18 | 1.18 | 1.15 | 1.35 | 15.21 | 18.74 |
| sum | 10000000 | 199 | 199 | 201 | 199 | 1.01 | 1.01 | 1.00 | 1.01 | 197 | 200 |
| gemv | 64 | 18.88 | 12.62 | 11.95 | 4.10 | 0.63 | 0.95 | 3.08 | 2.91 | 17.93 | 5.68 |
| gemv | 128 | 8.99 | 8.77 | 11.88 | 4.10 | 1.32 | 1.36 | 2.14 | 2.90 | 5.92 | 6.58 |
| gemv | 256 | 8.79 | 8.67 | 11.98 | 6.14 | 1.36 | 1.38 | 1.41 | 1.95 | 7.71 | 10.07 |
| gemv | 512 | 14.41 | 10.42 | 19.43 | 16.52 | 1.35 | 1.87 | 0.63 | 1.18 | 13.63 | 18.59 |
| gemv | 1024 | 37.10 | 20.81 | 47.26 | 16.56 | 1.27 | 2.27 | 1.26 | 2.85 | 36.24 | 46.35 |
| gemv | 2048 | 119 | 86.33 | 142 | 87.32 | 1.19 | 1.64 | 0.99 | 1.62 | 118 | 141 |
| gemv | 4096 | 446 | 322 | 487 | 328 | 1.09 | 1.51 | 0.98 | 1.48 | 445 | 486 |
| ger | 64 | 8.15 | 8.06 | 8.25 | 4.10 | 1.01 | 1.02 | 1.97 | 2.01 | 4.53 | 3.87 |
| ger | 128 | 8.10 | 8.04 | 7.94 | 4.10 | 0.98 | 0.99 | 1.96 | 1.94 | 4.92 | 4.62 |
| ger | 256 | 8.06 | 7.92 | 7.74 | 4.10 | 0.96 | 0.98 | 1.93 | 1.89 | 7.01 | 6.65 |
| ger | 512 | 16.42 | 16.42 | 16.42 | 6.14 | 1.00 | 1.00 | 2.67 | 2.67 | 15.67 | 15.70 |
| ger | 1024 | 51.57 | 51.49 | 49.46 | 16.49 | 0.96 | 0.96 | 3.12 | 3.00 | 50.66 | 48.53 |
| ger | 2048 | 183 | 184 | 182 | 178 | 1.00 | 0.99 | 1.03 | 1.02 | 182 | 181 |
| ger | 4096 | 700 | 703 | 705 | 717 | 1.01 | 1.00 | 0.98 | 0.98 | 699 | 704 |
| gemm | 64 | 32.93 | 16.70 | 32.88 | 55.75 | 1.00 | 1.97 | 0.30 | 0.59 | 31.85 | 32.03 |
| gemm | 128 | 61.59 | 30.83 | 61.54 | 108 | 1.00 | 2.00 | 0.29 | 0.57 | 60.41 | 60.66 |
| gemm | 256 | 443 | 193 | 442 | 215 | 1.00 | 2.29 | 0.90 | 2.06 | 442 | 441 |
| gemm | 512 | 3267 | 1400 | 3281 | 1448 | 1.00 | 2.34 | 0.97 | 2.27 | 3265 | 3279 |
| gemm | 1024 | 25590 | 10917 | 25588 | 12629 | 1.00 | 2.34 | 0.86 | 2.03 | 25584 | 25581 |
| gemm | 2048 | 222394 | 86874 | 203844 | 101868 | 0.92 | 2.35 | 0.85 | 2.00 | 222357 | 203816 |
| gemm | 4096 | 1625746 | 689544 | 1626732 | 816467 | 1.00 | 2.36 | 0.84 | 1.99 | 1625237 | 1625956 |

Raw lines: `docs/performance/results/2026-11-23/` (`ring.txt`: the generated side of this pass with the hand-written
side of the baseline; `ring_baseline.txt`: both sides at NumLean `6414330c`; `ring_fma.txt`: the hand-written
kernels with `NUMLEAN_OPENCL_FMA=1`).

## Since the switch (2026-11-22, NumLeanOpenCL `48d9f09`, NumLean `a75bfca7`)

Every instance of the library is now NumLean's kernel language, whatever the speed (the owner's rule:
`docs/design/kernels.md`); the hand-written kernels are the reference for optimisation
(`NumLeanOpenCL/HandWritten/`, side `hand` of the benchmark). The column **generated** is the instance of the
library: `deviceRingOps32/64` for the real scalars and, new, `deviceCxLanes32/64` (`Cx.tensorRingOpsLanes`) for the
complex ones. What changed against the run below: the fresh product of `gemmNewD` is never filled
(`Kernel.runNewCovered`), and the complex side is the lanes structure (before: `Cx.tensorRingOps`, serial
reductions). Raw lines: `docs/performance/results/2026-11-22b/` (`ring.txt`, the `Float32` rows re-run alone because a
build on the host disturbed the first run; `ring_fma.txt`; `cublas.txt` is the cuBLAS run of the morning, unchanged).

### Tables


#### Float32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.53 | 7.22 | 7.54 | 2.05 | 1.00 | 1.04 | 3.52 | 3.68 | 3.62 | 3.40 |
| axpy | 10000 | 7.50 | 7.28 | 7.55 | 2.05 | 1.01 | 1.04 | 3.55 | 3.68 | 2.40 | 2.52 |
| axpy | 100000 | 7.46 | 7.50 | 7.73 | 2.05 | 1.04 | 1.03 | 3.66 | 3.77 | 3.19 | 3.36 |
| axpy | 1000000 | 8.37 | 8.35 | 8.35 | 8.25 | 1.00 | 1.00 | 1.01 | 1.01 | 7.33 | 7.85 |
| axpy | 10000000 | 153 | 151 | 153 | 151 | 1.00 | 1.01 | 1.00 | 1.01 | 151 | 152 |
| scal | 1000 | 7.20 | 7.01 | 7.24 | 2.05 | 1.01 | 1.03 | 3.42 | 3.53 | 2.60 | 2.91 |
| scal | 10000 | 7.31 | 7.29 | 7.39 | 2.05 | 1.01 | 1.01 | 3.56 | 3.61 | 3.43 | 3.48 |
| scal | 100000 | 7.27 | 7.35 | 7.36 | 2.05 | 1.01 | 1.00 | 3.59 | 3.59 | 3.21 | 3.12 |
| scal | 1000000 | 7.23 | 7.17 | 7.21 | 6.15 | 1.00 | 1.01 | 1.17 | 1.17 | 6.28 | 6.33 |
| scal | 10000000 | 50.35 | 49.95 | 47.19 | 51.80 | 0.94 | 0.94 | 0.96 | 0.91 | 49.42 | 46.59 |
| dot | 1000 | 15.06 | 14.19 | 8.04 | 4.10 | 0.53 | 0.57 | 3.46 | 1.96 | 7.20 | 4.01 |
| dot | 10000 | 15.05 | 14.16 | 8.13 | 4.16 | 0.54 | 0.57 | 3.40 | 1.95 | 7.76 | 5.65 |
| dot | 100000 | 15.03 | 15.02 | 15.60 | 6.14 | 1.04 | 1.04 | 2.45 | 2.54 | 9.41 | 7.93 |
| dot | 1000000 | 14.93 | 13.98 | 15.61 | 7.54 | 1.05 | 1.12 | 1.85 | 2.07 | 11.95 | 9.92 |
| dot | 10000000 | 106 | 106 | 104 | 100 | 0.98 | 0.98 | 1.06 | 1.03 | 104 | 103 |
| sum | 1000 | 14.85 | 13.98 | 7.73 | 4.10 | 0.52 | 0.55 | 3.41 | 1.88 | 7.29 | 4.01 |
| sum | 10000 | 14.67 | 14.00 | 7.80 | 4.10 | 0.53 | 0.56 | 3.41 | 1.90 | 7.46 | 5.87 |
| sum | 100000 | 14.72 | 14.68 | 15.21 | 6.21 | 1.03 | 1.04 | 2.36 | 2.45 | 7.67 | 7.63 |
| sum | 1000000 | 14.71 | 13.80 | 15.12 | 6.20 | 1.03 | 1.10 | 2.23 | 2.44 | 11.50 | 8.10 |
| sum | 10000000 | 27.47 | 27.24 | 22.81 | 18.63 | 0.83 | 0.84 | 1.46 | 1.22 | 25.94 | 21.96 |
| gemv | 64 | 9.05 | 9.08 | 8.42 | 2.63 | 0.93 | 0.93 | 3.46 | 3.20 | 5.47 | 3.46 |
| gemv | 128 | 8.63 | 8.45 | 8.49 | 2.65 | 0.98 | 1.01 | 3.19 | 3.21 | 4.14 | 3.51 |
| gemv | 256 | 8.71 | 8.47 | 8.50 | 2.71 | 0.98 | 1.00 | 3.13 | 3.14 | 4.67 | 4.16 |
| gemv | 512 | 8.70 | 8.51 | 8.40 | 4.09 | 0.97 | 0.99 | 2.08 | 2.05 | 6.33 | 5.37 |
| gemv | 1024 | 8.53 | 8.34 | 8.53 | 4.11 | 1.00 | 1.02 | 2.03 | 2.07 | 7.63 | 6.35 |
| gemv | 2048 | 12.80 | 13.02 | 10.67 | 22.75 | 0.83 | 0.82 | 0.57 | 0.47 | 11.94 | 9.97 |
| gemv | 4096 | 84.78 | 84.44 | 83.46 | 83.64 | 0.98 | 0.99 | 1.01 | 1.00 | 83.90 | 82.50 |
| ger | 64 | 7.76 | 7.99 | 7.83 | 2.05 | 1.01 | 0.98 | 3.89 | 3.82 | 3.70 | 3.33 |
| ger | 128 | 7.94 | 7.99 | 7.90 | 2.05 | 0.99 | 0.99 | 3.90 | 3.85 | 3.04 | 3.76 |
| ger | 256 | 7.95 | 7.97 | 7.75 | 2.05 | 0.97 | 0.97 | 3.89 | 3.78 | 3.37 | 3.54 |
| ger | 512 | 8.03 | 7.92 | 7.75 | 4.10 | 0.97 | 0.98 | 1.93 | 1.89 | 4.64 | 5.42 |
| ger | 1024 | 10.47 | 10.43 | 9.70 | 6.16 | 0.93 | 0.93 | 1.69 | 1.57 | 9.57 | 8.99 |
| ger | 2048 | 29.10 | 29.04 | 32.24 | 14.40 | 1.11 | 1.11 | 2.02 | 2.24 | 28.23 | 31.55 |
| ger | 4096 | 192 | 191 | 193 | 178 | 1.00 | 1.01 | 1.07 | 1.09 | 192 | 192 |
| gemm | 64 | 9.95 | 9.26 | 8.28 | 6.15 | 0.83 | 0.89 | 1.51 | 1.35 | 8.92 | 5.65 |
| gemm | 128 | 14.49 | 11.73 | 8.24 | 6.21 | 0.57 | 0.70 | 1.89 | 1.33 | 13.49 | 6.29 |
| gemm | 256 | 23.31 | 17.93 | 10.61 | 6.15 | 0.46 | 0.59 | 2.92 | 1.72 | 22.20 | 9.76 |
| gemm | 512 | 41.64 | 31.09 | 24.94 | 20.71 | 0.60 | 0.80 | 1.50 | 1.20 | 40.46 | 24.10 |
| gemm | 1024 | 135 | 79.11 | 95.33 | 84.42 | 0.71 | 1.21 | 0.94 | 1.13 | 134 | 94.39 |
| gemm | 2048 | 990 | 600 | 639 | 561 | 0.65 | 1.06 | 1.07 | 1.14 | 989 | 638 |
| gemm | 4096 | 7430 | 4649 | 4936 | 4129 | 0.66 | 1.06 | 1.13 | 1.20 | 7427 | 4922 |

#### Float64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 30.28 | 7.67 | 7.59 | 2.05 | 0.25 | 0.99 | 3.74 | 3.70 | 9.43 | 3.26 |
| axpy | 10000 | 31.61 | 7.27 | 7.94 | 2.05 | 0.25 | 1.09 | 3.55 | 3.87 | 10.51 | 3.83 |
| axpy | 100000 | 9.78 | 7.46 | 7.60 | 2.05 | 0.78 | 1.02 | 3.64 | 3.70 | 4.89 | 3.94 |
| axpy | 1000000 | 11.00 | 10.63 | 10.48 | 8.25 | 0.95 | 0.99 | 1.29 | 1.27 | 9.90 | 9.61 |
| axpy | 10000000 | 309 | 308 | 307 | 311 | 0.99 | 1.00 | 0.99 | 0.99 | 307 | 305 |
| scal | 1000 | 29.32 | 7.23 | 7.33 | 2.05 | 0.25 | 1.01 | 3.53 | 3.58 | 14.41 | 3.90 |
| scal | 10000 | 28.39 | 7.37 | 7.76 | 2.05 | 0.27 | 1.05 | 3.59 | 3.78 | 13.39 | 3.88 |
| scal | 100000 | 19.94 | 7.29 | 7.33 | 2.05 | 0.37 | 1.01 | 3.55 | 3.57 | 9.02 | 3.94 |
| scal | 1000000 | 14.45 | 9.21 | 9.32 | 8.20 | 0.65 | 1.01 | 1.12 | 1.14 | 9.34 | 8.49 |
| scal | 10000000 | 212 | 212 | 212 | 212 | 1.00 | 1.00 | 1.00 | 1.00 | 211 | 211 |
| dot | 1000 | 58.21 | 14.94 | 7.99 | 4.22 | 0.14 | 0.53 | 3.54 | 1.89 | 38.74 | 5.46 |
| dot | 10000 | 69.07 | 14.19 | 8.48 | 4.14 | 0.12 | 0.60 | 3.42 | 2.05 | 43.45 | 7.33 |
| dot | 100000 | 39.29 | 14.91 | 15.29 | 8.26 | 0.39 | 1.03 | 1.81 | 1.85 | 16.94 | 10.05 |
| dot | 1000000 | 18.68 | 14.66 | 16.11 | 12.44 | 0.86 | 1.10 | 1.18 | 1.30 | 14.77 | 12.90 |
| dot | 10000000 | 204 | 201 | 201 | 199 | 0.98 | 1.00 | 1.01 | 1.01 | 201 | 200 |
| sum | 1000 | 50.81 | 13.94 | 7.70 | 8.26 | 0.15 | 0.55 | 1.69 | 0.93 | 33.30 | 4.78 |
| sum | 10000 | 68.13 | 13.90 | 7.75 | 8.26 | 0.11 | 0.56 | 1.68 | 0.94 | 40.29 | 6.70 |
| sum | 100000 | 18.08 | 14.66 | 15.02 | 8.26 | 0.83 | 1.02 | 1.78 | 1.82 | 10.76 | 9.81 |
| sum | 1000000 | 18.42 | 13.90 | 14.68 | 12.36 | 0.80 | 1.06 | 1.13 | 1.19 | 13.37 | 11.34 |
| sum | 10000000 | 108 | 106 | 106 | 104 | 0.99 | 1.00 | 1.02 | 1.03 | 106 | 105 |
| gemv | 64 | 23.05 | 9.04 | 8.99 | 16.53 | 0.39 | 0.99 | 0.55 | 0.54 | 14.18 | 4.28 |
| gemv | 128 | 11.13 | 8.49 | 9.69 | 4.09 | 0.87 | 1.14 | 2.07 | 2.37 | 5.68 | 5.04 |
| gemv | 256 | 11.42 | 8.46 | 9.21 | 4.10 | 0.81 | 1.09 | 2.06 | 2.25 | 5.69 | 5.87 |
| gemv | 512 | 11.30 | 8.53 | 8.84 | 4.11 | 0.78 | 1.04 | 2.08 | 2.15 | 8.30 | 7.76 |
| gemv | 1024 | 12.69 | 10.51 | 12.87 | 11.21 | 1.01 | 1.23 | 0.94 | 1.15 | 11.64 | 11.97 |
| gemv | 2048 | 34.22 | 20.96 | 29.10 | 24.86 | 0.85 | 1.39 | 0.84 | 1.17 | 33.00 | 28.40 |
| gemv | 4096 | 167 | 164 | 167 | 166 | 1.00 | 1.01 | 0.99 | 1.01 | 166 | 166 |
| ger | 64 | 10.29 | 7.98 | 7.91 | 2.27 | 0.77 | 0.99 | 3.51 | 3.48 | 4.34 | 3.94 |
| ger | 128 | 13.78 | 7.96 | 7.72 | 2.06 | 0.56 | 0.97 | 3.88 | 3.76 | 6.30 | 3.90 |
| ger | 256 | 10.44 | 7.98 | 8.05 | 2.05 | 0.77 | 1.01 | 3.89 | 3.93 | 5.13 | 3.92 |
| ger | 512 | 10.38 | 8.01 | 8.08 | 4.11 | 0.78 | 1.01 | 1.95 | 1.97 | 6.70 | 5.93 |
| ger | 1024 | 20.70 | 13.09 | 10.61 | 8.26 | 0.51 | 0.81 | 1.58 | 1.28 | 14.01 | 9.89 |
| ger | 2048 | 42.62 | 42.86 | 35.69 | 24.87 | 0.84 | 0.83 | 1.72 | 1.43 | 41.50 | 34.93 |
| ger | 4096 | 357 | 356 | 356 | 357 | 1.00 | 1.00 | 1.00 | 1.00 | 355 | 355 |
| gemm | 64 | 12.61 | 9.27 | 8.80 | 16.53 | 0.70 | 0.95 | 0.56 | 0.53 | 11.35 | 7.70 |
| gemm | 128 | 22.30 | 12.53 | 12.31 | 28.97 | 0.55 | 0.98 | 0.43 | 0.42 | 19.64 | 11.49 |
| gemm | 256 | 116 | 54.28 | 54.11 | 55.84 | 0.46 | 1.00 | 0.97 | 0.97 | 115 | 53.15 |
| gemm | 512 | 835 | 364 | 365 | 425 | 0.44 | 1.00 | 0.86 | 0.86 | 831 | 364 |
| gemm | 1024 | 6569 | 2803 | 2806 | 3384 | 0.43 | 1.00 | 0.83 | 0.83 | 6516 | 2803 |
| gemm | 2048 | 51721 | 22291 | 22045 | 25322 | 0.43 | 0.99 | 0.88 | 0.87 | 51673 | 22033 |
| gemm | 4096 | 418924 | 178081 | 175786 | 200292 | 0.42 | 0.99 | 0.89 | 0.88 | 418624 | 175756 |

#### Complex32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.77 | 7.56 | 8.90 | 2.05 | 1.14 | 1.18 | 3.69 | 4.34 | 3.13 | 3.78 |
| axpy | 10000 | 8.06 | 7.74 | 9.05 | 2.05 | 1.12 | 1.17 | 3.77 | 4.41 | 3.97 | 3.54 |
| axpy | 100000 | 7.48 | 7.55 | 9.32 | 2.05 | 1.25 | 1.23 | 3.68 | 4.54 | 3.92 | 4.00 |
| axpy | 1000000 | 10.64 | 10.56 | 10.58 | 8.25 | 0.99 | 1.00 | 1.28 | 1.28 | 9.45 | 9.94 |
| axpy | 10000000 | 308 | 309 | 309 | 308 | 1.00 | 1.00 | 1.00 | 1.00 | 307 | 308 |
| scal | 1000 | 7.63 | 7.28 | 8.93 | 2.04 | 1.17 | 1.23 | 3.57 | 4.37 | 3.90 | 3.75 |
| scal | 10000 | 7.57 | 7.36 | 9.07 | 2.05 | 1.20 | 1.23 | 3.59 | 4.42 | 3.92 | 3.52 |
| scal | 100000 | 7.23 | 7.31 | 9.22 | 2.05 | 1.28 | 1.26 | 3.57 | 4.50 | 3.76 | 3.89 |
| scal | 1000000 | 11.44 | 9.90 | 9.82 | 8.25 | 0.86 | 0.99 | 1.20 | 1.19 | 9.53 | 8.92 |
| scal | 10000000 | 212 | 212 | 212 | 212 | 1.00 | 1.00 | 1.00 | 1.00 | 211 | 211 |
| dot | 1000 | 15.61 | 15.05 | 45.08 | 4.10 | 2.89 | 2.99 | 3.67 | 11.00 | 7.92 | 10.72 |
| dot | 10000 | 15.75 | 15.07 | 45.81 | 4.10 | 2.91 | 3.04 | 3.67 | 11.17 | 8.21 | 14.16 |
| dot | 100000 | 15.40 | 14.98 | 46.54 | 6.15 | 3.02 | 3.11 | 2.44 | 7.57 | 9.86 | 12.44 |
| dot | 1000000 | 16.03 | 14.90 | 45.32 | 8.28 | 2.83 | 3.04 | 1.80 | 5.47 | 12.84 | 14.41 |
| dot | 10000000 | 200 | 200 | 213 | 196 | 1.06 | 1.06 | 1.02 | 1.09 | 199 | 202 |
| sum | 1000 | 15.30 | 14.76 | 44.52 | 6.15 | 2.91 | 3.02 | 2.40 | 7.24 | 8.19 | 12.00 |
| sum | 10000 | 15.05 | 14.70 | 45.02 | 6.16 | 2.99 | 3.06 | 2.39 | 7.31 | 7.94 | 13.76 |
| sum | 100000 | 15.11 | 14.71 | 45.16 | 8.19 | 2.99 | 3.07 | 1.79 | 5.51 | 9.68 | 12.28 |
| sum | 1000000 | 14.81 | 14.57 | 45.05 | 10.34 | 3.04 | 3.09 | 1.41 | 4.36 | 11.79 | 14.84 |
| sum | 10000000 | 105 | 105 | 127 | 103 | 1.21 | 1.21 | 1.02 | 1.23 | 104 | 114 |
| gemv | 64 | 9.46 | 9.06 | 11.95 | 2.64 | 1.26 | 1.32 | 3.43 | 4.53 | 7.40 | 3.77 |
| gemv | 128 | 9.31 | 8.43 | 12.09 | 2.62 | 1.30 | 1.43 | 3.22 | 4.62 | 4.67 | 4.35 |
| gemv | 256 | 12.54 | 8.37 | 15.62 | 2.63 | 1.25 | 1.87 | 3.18 | 5.94 | 4.67 | 4.61 |
| gemv | 512 | 9.54 | 8.50 | 15.15 | 5.06 | 1.59 | 1.78 | 1.68 | 2.99 | 6.09 | 5.16 |
| gemv | 1024 | 12.15 | 8.44 | 12.50 | 6.15 | 1.03 | 1.48 | 1.37 | 2.03 | 8.22 | 7.82 |
| gemv | 2048 | 16.68 | 16.62 | 18.28 | 43.33 | 1.10 | 1.10 | 0.38 | 0.42 | 15.85 | 17.53 |
| gemv | 4096 | 165 | 164 | 172 | 168 | 1.04 | 1.05 | 0.98 | 1.02 | 164 | 171 |
| ger | 64 | 8.41 | 7.91 | 37.77 | 2.05 | 4.49 | 4.78 | 3.86 | 18.42 | 3.40 | 15.77 |
| ger | 128 | 8.09 | 7.92 | 36.50 | 2.05 | 4.51 | 4.61 | 3.86 | 17.81 | 3.97 | 15.47 |
| ger | 256 | 8.12 | 7.94 | 35.70 | 2.06 | 4.40 | 4.50 | 3.86 | 17.36 | 4.04 | 15.93 |
| ger | 512 | 8.87 | 7.99 | 35.29 | 4.10 | 3.98 | 4.42 | 1.95 | 8.62 | 5.93 | 17.74 |
| ger | 1024 | 10.87 | 10.52 | 37.59 | 8.25 | 3.46 | 3.57 | 1.28 | 4.56 | 9.75 | 27.72 |
| ger | 2048 | 32.57 | 32.83 | 152 | 24.35 | 4.67 | 4.64 | 1.35 | 6.25 | 31.64 | 150 |
| ger | 4096 | 356 | 355 | 689 | 357 | 1.94 | 1.94 | 1.00 | 1.93 | 355 | 684 |
| gemm | 64 | 10.39 | 9.22 | 37.76 | 8.57 | 3.63 | 4.10 | 1.08 | 4.41 | 6.17 | 17.75 |
| gemm | 128 | 10.55 | 9.23 | 37.10 | 8.73 | 3.52 | 4.02 | 1.06 | 4.25 | 8.34 | 19.03 |
| gemm | 256 | 22.27 | 21.14 | 38.17 | 14.89 | 1.71 | 1.81 | 1.42 | 2.56 | 21.15 | 34.68 |
| gemm | 512 | 127 | 123 | 161 | 64.03 | 1.27 | 1.32 | 1.91 | 2.52 | 125 | 157 |
| gemm | 1024 | 534 | 405 | 1098 | 452 | 2.05 | 2.71 | 0.90 | 2.43 | 532 | 1092 |
| gemm | 2048 | 4176 | 3240 | 8647 | 3666 | 2.07 | 2.67 | 0.88 | 2.36 | 4168 | 8523 |
| gemm | 4096 | 32488 | 27947 | 75081 | 29436 | 2.31 | 2.69 | 0.95 | 2.55 | 32459 | 74592 |

#### Complex64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.94 | 7.64 | 8.07 | 2.05 | 1.02 | 1.06 | 3.72 | 3.93 | 4.17 | 3.59 |
| axpy | 10000 | 7.95 | 7.67 | 9.20 | 2.05 | 1.16 | 1.20 | 3.73 | 4.48 | 3.83 | 3.84 |
| axpy | 100000 | 7.57 | 7.54 | 8.53 | 4.10 | 1.13 | 1.13 | 1.84 | 2.08 | 6.12 | 6.20 |
| axpy | 1000000 | 29.25 | 29.25 | 29.15 | 20.77 | 1.00 | 1.00 | 1.41 | 1.40 | 28.28 | 28.53 |
| axpy | 10000000 | 616 | 619 | 615 | 617 | 1.00 | 0.99 | 1.00 | 1.00 | 614 | 613 |
| scal | 1000 | 7.49 | 7.25 | 8.84 | 2.05 | 1.18 | 1.22 | 3.54 | 4.31 | 3.58 | 3.67 |
| scal | 10000 | 7.62 | 7.19 | 9.16 | 2.05 | 1.20 | 1.27 | 3.50 | 4.47 | 3.87 | 3.44 |
| scal | 100000 | 7.55 | 7.28 | 8.38 | 4.10 | 1.11 | 1.15 | 1.78 | 2.04 | 6.08 | 6.58 |
| scal | 1000000 | 22.93 | 22.89 | 22.93 | 14.46 | 1.00 | 1.00 | 1.58 | 1.59 | 22.13 | 22.11 |
| scal | 10000000 | 424 | 424 | 427 | 423 | 1.01 | 1.01 | 1.00 | 1.01 | 423 | 426 |
| dot | 1000 | 16.17 | 14.91 | 43.69 | 6.35 | 2.70 | 2.93 | 2.35 | 6.88 | 8.99 | 14.97 |
| dot | 10000 | 15.75 | 15.05 | 43.42 | 7.40 | 2.76 | 2.88 | 2.04 | 5.87 | 9.59 | 29.34 |
| dot | 100000 | 15.30 | 14.90 | 43.84 | 10.31 | 2.87 | 2.94 | 1.45 | 4.25 | 11.37 | 14.16 |
| dot | 1000000 | 35.54 | 20.80 | 50.03 | 18.74 | 1.41 | 2.40 | 1.11 | 2.67 | 33.88 | 39.97 |
| dot | 10000000 | 412 | 394 | 415 | 397 | 1.01 | 1.05 | 0.99 | 1.05 | 410 | 405 |
| sum | 1000 | 14.71 | 14.69 | 42.62 | 8.26 | 2.90 | 2.90 | 1.78 | 5.16 | 8.61 | 14.27 |
| sum | 10000 | 14.78 | 14.72 | 42.78 | 8.26 | 2.89 | 2.91 | 1.78 | 5.18 | 8.65 | 16.92 |
| sum | 100000 | 15.23 | 14.74 | 42.76 | 8.26 | 2.81 | 2.90 | 1.79 | 5.18 | 10.27 | 14.80 |
| sum | 1000000 | 15.35 | 15.29 | 43.12 | 14.47 | 2.81 | 2.82 | 1.06 | 2.98 | 13.75 | 19.45 |
| sum | 10000000 | 202 | 202 | 216 | 199 | 1.07 | 1.07 | 1.02 | 1.09 | 200 | 206 |
| gemv | 64 | 19.01 | 12.67 | 12.11 | 4.10 | 0.64 | 0.96 | 3.09 | 2.95 | 18.05 | 5.68 |
| gemv | 128 | 9.12 | 8.97 | 12.04 | 4.10 | 1.32 | 1.34 | 2.19 | 2.94 | 5.24 | 6.03 |
| gemv | 256 | 9.14 | 8.48 | 12.04 | 6.14 | 1.32 | 1.42 | 1.38 | 1.96 | 7.62 | 9.88 |
| gemv | 512 | 12.82 | 9.41 | 18.43 | 16.52 | 1.44 | 1.96 | 0.57 | 1.12 | 11.97 | 17.67 |
| gemv | 1024 | 33.66 | 19.73 | 43.60 | 16.56 | 1.30 | 2.21 | 1.19 | 2.63 | 32.71 | 42.94 |
| gemv | 2048 | 115 | 87.28 | 133 | 87.32 | 1.16 | 1.53 | 1.00 | 1.53 | 114 | 132 |
| gemv | 4096 | 425 | 328 | 462 | 328 | 1.09 | 1.41 | 1.00 | 1.41 | 423 | 460 |
| ger | 64 | 8.39 | 8.38 | 36.02 | 4.10 | 4.30 | 4.30 | 2.04 | 8.78 | 4.18 | 14.46 |
| ger | 128 | 8.49 | 7.97 | 36.18 | 4.10 | 4.26 | 4.54 | 1.95 | 8.83 | 4.55 | 15.74 |
| ger | 256 | 8.23 | 7.96 | 35.87 | 4.10 | 4.36 | 4.50 | 1.94 | 8.76 | 6.59 | 18.49 |
| ger | 512 | 14.68 | 14.70 | 35.42 | 6.14 | 2.41 | 2.41 | 2.39 | 5.76 | 13.85 | 28.13 |
| ger | 1024 | 47.83 | 48.06 | 70.96 | 16.49 | 1.48 | 1.48 | 2.91 | 4.30 | 46.92 | 68.08 |
| ger | 2048 | 181 | 182 | 413 | 178 | 2.28 | 2.27 | 1.02 | 2.32 | 180 | 409 |
| ger | 4096 | 711 | 713 | 2178 | 717 | 3.06 | 3.05 | 0.99 | 3.04 | 709 | 1620 |
| gemm | 64 | 33.26 | 17.10 | 44.95 | 55.75 | 1.35 | 2.63 | 0.31 | 0.81 | 32.30 | 41.93 |
| gemm | 128 | 62.30 | 31.10 | 73.62 | 108 | 1.18 | 2.37 | 0.29 | 0.68 | 60.97 | 70.66 |
| gemm | 256 | 449 | 197 | 460 | 215 | 1.02 | 2.34 | 0.91 | 2.14 | 447 | 457 |
| gemm | 512 | 3297 | 1413 | 3316 | 1448 | 1.01 | 2.35 | 0.98 | 2.29 | 3292 | 3311 |
| gemm | 1024 | 25940 | 11106 | 25982 | 12629 | 1.00 | 2.34 | 0.88 | 2.06 | 25882 | 25969 |
| gemm | 2048 | 207484 | 89448 | 207878 | 101868 | 1.00 | 2.32 | 0.88 | 2.04 | 207453 | 207860 |
| gemm | 4096 | 1659251 | 716511 | 1662360 | 816467 | 1.00 | 2.32 | 0.88 | 2.04 | 1658325 | 1660767 |


### The gaps: the optimisation backlog (generated against the fused hand-written kernel, `≤ 1.05x` is parity)

Real scalars, from `10^3` entries and `128²` up, are at parity except:

| operation | gap | diagnosis | the fix (NumLean, after the clean-up of `Kernel/`) |
|---|---|---|---|
| gemm `Float32` ≥ 1024 | 1.21x at 1024, 1.06x at 2048–4096 (27.9 against 29.6 TFLOP/s at 4096³) | at 1024 the tile `128 x 128` leaves 64 groups for 70 compute units, against 128 groups of `gemm_rc`'s `64 x 128` (8 x 8 per work item, 128 work items, double-buffered tiles in shared memory, the next tile prefetched in registers); at 2048–4096 the single-buffered tile loads and the condition of the aligned loads (`select(inside, vload, 0)`, kept in the copy without bounds tests) | a `64 x 128` tile (`gemmRegB 8 16 2 2 2 4 true`: the existing proofs are generic in the tile) chosen from 1024 to 2048; in the `all_in` text the plain vector load where the launch numbers prove every vector inside (`Kernel.launchInBounds` decides `row0 + r < I`, `k0 + 3 < K` when `I`, `J`, `K` are multiples of the block: a variant `gemmRegB … (exact := true)` taken then, as the old printer of NumLeanKernel did); double buffering is a further step |
| ger `Float32` 2048 | 1.11x (device 31.6 against 28.2 µs) | `gerS` divides by `J` per entry (`gid / J`, `gid % J`): one integer division per work item, on a bandwidth-bound kernel | a two-axis grid (`gaxis 2 0`, `gaxis 2 1`: the device grid gives the row and the column, no division; `deviceGrid`) |
| dot, sum `Float32` 10^5–10^6 | 1.04–1.12x of the fused kernel (15.6 against 14.0–15.0 µs) | two launches from `2^14` entries (lanes, then the tree), as the hand-written ones; the wall time is the host cost of the second launch | the second stage inside the first (the last group to finish adds the partials: needs an atomic counter, which the kernel language does not have) or one launch with more work per lane up to `10^6` |
| gemv `Float64` 1024–2048 | 1.23–1.39x of the fused kernel (1.0x of the unfused one) | the fused hand-written gemv splits rows over work-groups for wide matrices; the generated one is a group of 256 lanes per row | the row split for wide matrices (`gemvLanesAN8` with several groups per row and a second stage) |
| gemm `Float64` | parity (0.95–1.00x) from 64 | | |

Complex scalars (`Cx.tensorRingOpsLanes`):

| operation | gap | diagnosis | the fix |
|---|---|---|---|
| dot, sum | 2.8–3.1x up to 10^6 (43–46 against 15 µs) | three launches and five allocations per call (`csumL`, `cdotL`: lanes into partials, the tree, then the pair read as a complex scalar), where the real reductions are one launch below `2^14` entries | the one-launch form of `Ops.sumD`/`dotD` for pairs (`reduceGroups`, one group below `2^14`), the result the fresh pair itself (`ofElem` of the buffer of one element) |
| ger | 4.0–4.8x up to 2048, 1.9–3.1x at 4096 | four launches: both vectors gathered, `gerK` with the division of the work item, an update | the complex `gerS` on a two-axis grid, the vectors through their layouts (as `Ops.gerDE` for reals) |
| gemm `Complex32` | 3.6–4.1x at 64–128 (37 µs: four launches, two gathers and a fill), 2.3–2.7x from 1024 | `cgemmTiled16`: the operands gathered even when plain, the fresh output filled (`Kernel.runNew`), one entry per work item, unfused complex products | plain operands passed as they are (`operandD` for pairs); `Kernel.runNewCovered` with `Cx.Tile.Lemmas.store_mem`; a register-blocked complex tile (`gemmRegB` with `real[2]` accumulators) |
| gemm `Complex64` | 2.3x of the fused hand-written kernel, 1.0x of the unfused one, 2.0–2.3x of cuBLAS | the complex products are not fused (`Cx.mul` then `Cx.add`: the order of NumLean's specification) and one entry per work item | fused complex multiply-adds need the rounding law of `LawfulRoundingComplexTensorRingOps` re-proved for `fma` (the law is in norm form; a fused real dot of `2K` terms has a larger depth than the stated bound); register blocking as above |
| gemv | 1.3–2.2x (`Complex64` 1024: 43.6 against 19.7 µs) | lanes of complex scalars without fused multiply-adds, one group per row | as for the real gemv: rows split over groups for wide matrices; fused products with the law above |
| axpy, scal | 1.1–1.3x below 10^6 (8.9 against 7.5 µs) | the host cost of `cupdK` (the pairs of the operands, the normalised axes per call) | the direct launch on the operands (`Host/Direct.lean` does it for the host) |

**Against cuBLAS** (the instance): at `10^7` entries and `4096²` the vector operations, gemv and ger are at cuBLAS
(0.90–1.09x; the complex ger 1.9–3.0x); gemm `Float32` 1.13–1.20x from 1024, `Float64` 0.83–0.89x from 512 (faster
than cuBLAS's pedantic double), `Complex32` 2.4–2.6x, `Complex64` 2.0–2.3x. Small calls cost an OpenCL enqueue
(7.2–8 µs for one launch against cuBLAS's 2 µs).

The scatter-add: one launch of `scatterRedN` for every layout NumLean's plan serves (repeated destinations
included: before, the hand-written host-built CSR, 3 allocations and `8 (2 ndest + 1 + N)` bytes up per call); the
fallback (two summed axes that the normalisation cannot merge, overlapping destination strides) is the
hand-written kernel, exact, tested (`EndToEndMatrix`, "middle axis … fallback"). NumLean's fix: a second loop in
`scatterRedN` for a second summed axis.

## The element-wise maps as kernels of the language (2026-11-22, branch `maps`)

`Tensor.map`, `Tensor.zipWith` on `(CL K)^[n]` are now NumLean's `Ops.map`, `Ops.zip` (the kernel `MapExpr.mapN` of
the tree through the layouts, by `KernelOps (CL K)`); the hand-written `kmap`, `kzip` are kept in
`HandWritten/Map.lean` as the reference. `lake exe kernelBenchmark --quick` (RTX 5070 Ti), in place, µs per call:

| operation | hand-written wall | generated wall | hand-written device | generated device |
|---|---:|---:|---:|---:|
| `Float32` map `v·0.5+1`, n = 4096 | 15.0 | 29.2 | 3.33 | 3.39 |
| `Float32` map, a polynomial with a division, n = 4096 | 15.5 | 42.1 | 3.56 | 3.71 |
| `Float32` zip `u·0.5+v`, n = 4096 | 14.9 | 38.4 | 3.68 | 3.81 |
| `Float32` map `v·0.5+1`, n = 10^6 | 10.0 | 22.9 | 8.26 | 8.00 |
| `Float64` map `v·0.5+1`, n = 4096 | 14.9 | 27.9 | 3.63 | 3.95 |
| `Float64` zip, n = 4096 | 14.8 | 38.3 | 4.33 | 3.80 |

The device time is the same; the wall time is 2 to 2.7 times the hand-written kernel's, and grows with the size of
the tree: the cost is on the host, in the generic launch of the driver (`launchCL`; the hand-written map is one
`extern` call with the printed prelude as its cache key). Not investigated further here: whether the launch of
the map misses the C launch on the objects (`kfast`) or prints the text again (the kernel object of a call site
is built once, `MapExpr.mapFamCached`). The reductions `mapMax`, `mapSum` still run the trees of `kmap.cl`.

## The data movement (`TensorType`) as kernels of the language (2026-11-22, branch `copies`)

`TensorType (CLBuffer K)` of `CL Float32`, `CL Float64`, `CL Complex32`, `CL Complex64` is now made of kernels of
NumLean's language (`Kernel/Copy.lean`, exact laws, no trusted code of its own): `copySlice` one launch of
`updN .set` (`cupdN .set` on the pairs of complex scalars), `copySliceSelf` one launch of `copySelfN`
(`ccopySelfN`), `swapSliceSelf` a filled row-major buffer for one slice, `copySliceSelf`, the buffer into the other
slice (a fill and three launches, one allocation: the in-place rule of a launch does not allow one kernel that
exchanges, a work item would load the destination of another store), `copyGather` one launch of `lookupK` (the
table uploaded as 32-bit words, half the bytes of before). The hand-written instance is
`HandWritten/TensorType.lean` (`handWrittenTensorType`, not an instance). `lake exe copyBenchmark` (RTX 5070 Ti),
µs per call (copySlice from the even entries of `2n` into `n`, the self operations between the halves of `2n`,
gathers of `m` random blocks):

| operation | hand-written wall | language wall | hand-written device | language device |
|---|---:|---:|---:|---:|
| `Float32` copySlice stride 2, n = 10^3 | 8.2 | 7.8 | 5.4 | 3.7 |
| `Float32` copySliceSelf, n = 10^3 | 8.2 | 13.6 | 6.5 | 3.7 |
| `Float32` swapSliceSelf, n = 10^3 | 9.3 | 36.9 | 7.1 | 14.9 |
| `Float32` copyGather w = 1, m = 10^3 | 18.5 | 18.6 | 3.0 | 3.9 |
| `Complex32` copySliceSelf, n = 10^4 | 8.0 | 13.5 | 3.8 | 4.6 |
| `Complex32` swapSliceSelf, n = 10^4 | 7.8 | 41.1 | 3.8 | 19.1 |
| `Float32` copySlice stride 2, n = 10^7 | 150 | 150 | 149 | 149 |
| `Float32` copySliceSelf, n = 10^7 | 103 | 104 | 101 | 103 |
| `Float32` swapSliceSelf, n = 10^7 | 209 | 360 | 208 | 356 |
| `Float32` copyGather w = 1, m = 10^7 | 24487 | 7059 | 258 | 227 |
| `Float32` copyGather w = 16, m = 6.25·10^5 | 337 | 365 | 149 | 151 |
| `Complex32` swapSliceSelf, n = 10^7 | 420 | 720 | 419 | 717 |

The device time of `copySlice`, `copySliceSelf` and `copyGather` is that of the hand-written kernels at every size
(both are bound by the memory); the wall time of a small `copySliceSelf` is 5 µs more (the generic launch of the
driver, as for the maps). `swapSliceSelf` is 1.7 times the hand-written one at 10^7 (three passes and a fill
against one pass) and about 30 µs more at small sizes (four launches and an allocation). `copyGather`'s wall time
is 2 to 4 times lower at 10^6–10^7 (the table: 4 bytes per entry, uploaded from the 32-bit storage of the lookup
map without a conversion). The rows are from one run. At 10^6–10^7 entries repeated runs moved single rows by up to
a factor 2 on **both** sides, with no other process on the GPU (e.g. `Float32` copySlice at 10^7: language 150 µs,
then 321 µs; `Float64` copySliceSelf at 10^7: hand-written 208, 293, 437 µs in three runs); not investigated.

## The map-reductions and the complex maps as kernels of the language (2026-11-23, branch `cmaps`)

`lake exe kernelBenchmark --maps`, RTX 5070 Ti, best of 5. The instances `TensorKernelOps (CLBuffer K) (CL K)` and
`ComplexTensorKernelOps (CLBuffer K) (CL K)` (`Data/Kernel/Map.lean`, `ComplexMap.lean`) are NumLean's kernels for
every method; the hand-written kernels (`HandWritten/Map.lean`, `HandWritten/ComplexMap.lean`, `opencl/kmap.cl`,
`kcmap.cl`) are the reference (`letI` of their structures). µs per call, wall and device.

**Real maps** (in place, `Float32`): device time equal at every size; wall `13.8` against `9.9` µs at `4096`, equal at
`10^7` (the launch path of a call: the kernel object of a call site is built once, `MapCode₁` of the call site).

**`maxEntry`** (the fold by segments on two levels, `Ops.mapMaxSeg2`, exact because `ROps.max` is associative on
the device scalars, `Spec/MaxFloat32.lean`):

| n | 4097 | 10^6 | 10^7 |
|---|---|---|---|
| Float32 hand / generated | 13.9 / 48.8 | 13.9 / 48.8 | 28.9 / 79.4 |
| Float64 hand / generated | 14.1 / 58.9 | 19.4 / 58.6 | 110 / 306 |

(One work item for the whole fold, `Ops.mapMaxR`: 23 ms at `10^6`, 416 ms at `10^7`; one level of segments of
`√n`: 88 µs and 250 µs.) The work item of a segment walks consecutive entries, so the loads of a group are not
coalesced; an interleaved order would need commutativity, which `ROps.max` does not have (`±0`).

**`mapSum` of `exp (v - c)`** (the gather `Ops.gmap` and the device's sum by lanes):

| n | 4097 | 10^6 | 10^7 |
|---|---|---|---|
| Float32 hand / generated | 14.6 / 27.8 | 14.5 / 35.1 | 29.0 / 629 |
| Float64 hand / generated | 14.7 / 27.6 | 67.8 / 79.9 | 523 / 1067 |

**Complex32** (wall; device time of the maps equal):

| operation | 4097 | 10^6 | 10^7 |
|---|---|---|---|
| `cmap a·z + c` | 27.6 / 30.3 | 38.8 / 38.8 | 230 / 230 |
| `cmap z / (z·z + 1)` | 35.8 / 35.8 | 35.3 / 34.9 | 230 / 230 |
| `czip (u + v)·a` | 32.2 / 31.5 | 39.1 / 25.8 | 333 / 334 |
| `cmapMax cabs` (gather + fold by segments) | 14.1 / 103 | 24.4 / 115 | 125 / 731 |
| `cmapSum |z|²` (gather + sum) | 13.9 / 41.1 | 14.6 / 48.7 | 103 / 631 |

The generated complex maps are NumLean's formulas operation by operation (bit for bit with the host,
`OpenCLTests.KernelMap`). The benchmark applies each map to its own output as many times as its calibration
decides, so the maps are contractions to a fixed point (the two sides end on different iterates of the same
sequence); the quotient row is now `0.5 / (z + 2)` (the table above was measured with `z / (z·z + 1)`, which
converges too slowly for the checksums to agree at `10^7`). Open: a lane sum with the tree at its loads (no gather) for
`mapSum`, `cmapSum`.

## How to reproduce

```
lake exe ringBenchmark > ring.txt
NUMLEAN_OPENCL_FMA=1 lake exe ringBenchmark --sides hand | sed 's/ hand / handfma /' > ring_fma.txt
Benchmarks/cublas/build.sh && Benchmarks/cublas/cublas_bench > cublas.txt
python3 Benchmarks/ring_table.py ring.txt ring_fma.txt cublas.txt
lake exe ringBenchmark --gemm-tiles      # the matrix product by each tile of NumLean's Ops.gemmNewD
```

The raw lines of the run below are in `docs/performance/results/2026-11-22/` (those of the archived run of 2026-11-21 in
`docs/performance/results/`). `lake exe ringBenchmark --micro` prints the host
time of the parts of one generated launch (the breakdown of the section on causes).

**Method** (both programs): a trial is `reps` calls enqueued one after the other and then one blocking read of
one value (cuBLAS: `cudaDeviceSynchronize`); time per call = trial / `reps`; the minimum over 5 trials; `reps`
such that a trial takes about 50 ms; an operation whose call takes more than 0.3 s is timed by single calls.
Every call is the method of `TensorRingOps` with row-major layouts, as NumLean's API calls it: axpy, scal and
ger update their tensor in place (the benchmark threads it); dot and sum return a pending device scalar (cuBLAS:
the result stays on the device, `CUBLAS_POINTER_MODE_DEVICE`); gemv and gemm make a fresh output
(`tensorGemvNew`, `tensorGemmNew`; cuBLAS: `beta = 0` into an existing output). "device" is the sum of the
execution times of the kernels of a call (profiling queue). cuBLAS has no plain sum: the row is `asum`.
Matrices are square; sizes are the length of a vector and the order of a matrix. All times in µs per call.

## Archive: tables of 2026-11-22, before the switch (the instance was the hand-written kernels)

### Float32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.59 | 8.74 | 7.60 | 2.05 | 1.00 | 0.87 | 4.26 | 3.71 | 2.82 | 3.40 |
| axpy | 10000 | 7.18 | 7.47 | 7.45 | 2.05 | 1.04 | 1.00 | 3.64 | 3.63 | 2.71 | 3.70 |
| axpy | 100000 | 7.57 | 7.49 | 7.25 | 2.05 | 0.96 | 0.97 | 3.65 | 3.54 | 3.29 | 3.40 |
| axpy | 1000000 | 8.36 | 8.30 | 7.99 | 8.25 | 0.96 | 0.96 | 1.01 | 0.97 | 7.40 | 7.22 |
| axpy | 10000000 | 153 | 153 | 154 | 151 | 1.01 | 1.00 | 1.01 | 1.02 | 151 | 153 |
| scal | 1000 | 7.30 | 7.26 | 7.42 | 2.05 | 1.02 | 1.02 | 3.54 | 3.62 | 2.78 | 3.38 |
| scal | 10000 | 6.97 | 7.33 | 7.13 | 2.05 | 1.02 | 0.97 | 3.58 | 3.48 | 2.90 | 2.89 |
| scal | 100000 | 7.31 | 7.25 | 7.04 | 2.05 | 0.96 | 0.97 | 3.54 | 3.43 | 3.76 | 3.44 |
| scal | 1000000 | 7.25 | 7.06 | 7.31 | 6.15 | 1.01 | 1.03 | 1.15 | 1.19 | 6.28 | 6.26 |
| scal | 10000000 | 50.64 | 50.34 | 46.76 | 51.80 | 0.92 | 0.93 | 0.97 | 0.90 | 50.07 | 46.16 |
| dot | 1000 | 14.21 | 14.80 | 8.24 | 4.10 | 0.58 | 0.56 | 3.61 | 2.01 | 7.73 | 4.22 |
| dot | 10000 | 14.25 | 14.79 | 7.70 | 4.16 | 0.54 | 0.52 | 3.55 | 1.85 | 7.72 | 6.06 |
| dot | 100000 | 15.04 | 14.84 | 14.84 | 6.14 | 0.99 | 1.00 | 2.42 | 2.42 | 9.35 | 9.18 |
| dot | 1000000 | 14.98 | 14.66 | 14.84 | 7.54 | 0.99 | 1.01 | 1.94 | 1.97 | 12.02 | 10.12 |
| dot | 10000000 | 106 | 106 | 105 | 100 | 1.00 | 1.00 | 1.05 | 1.05 | 104 | 104 |
| sum | 1000 | 13.96 | 14.58 | 7.89 | 4.10 | 0.57 | 0.54 | 3.55 | 1.92 | 7.67 | 3.98 |
| sum | 10000 | 14.00 | 14.65 | 7.43 | 4.10 | 0.53 | 0.51 | 3.57 | 1.81 | 8.06 | 6.04 |
| sum | 100000 | 13.90 | 14.65 | 14.59 | 6.21 | 1.05 | 1.00 | 2.36 | 2.35 | 9.31 | 9.53 |
| sum | 1000000 | 14.67 | 14.38 | 14.51 | 6.20 | 0.99 | 1.01 | 2.32 | 2.34 | 11.40 | 9.56 |
| sum | 10000000 | 27.82 | 27.23 | 23.16 | 18.63 | 0.83 | 0.85 | 1.46 | 1.24 | 26.29 | 22.25 |
| gemv | 64 | 9.06 | 8.94 | 8.44 | 2.63 | 0.93 | 0.94 | 3.40 | 3.21 | 5.24 | 3.47 |
| gemv | 128 | 8.61 | 8.51 | 8.52 | 2.65 | 0.99 | 1.00 | 3.21 | 3.22 | 4.22 | 3.90 |
| gemv | 256 | 8.59 | 8.36 | 8.51 | 2.71 | 0.99 | 1.02 | 3.09 | 3.14 | 4.44 | 4.14 |
| gemv | 512 | 8.52 | 8.55 | 8.56 | 4.09 | 1.00 | 1.00 | 2.09 | 2.09 | 5.33 | 5.24 |
| gemv | 1024 | 8.53 | 8.35 | 8.50 | 4.11 | 1.00 | 1.02 | 2.03 | 2.07 | 7.47 | 6.23 |
| gemv | 2048 | 12.66 | 13.02 | 10.66 | 22.75 | 0.84 | 0.82 | 0.57 | 0.47 | 11.79 | 9.97 |
| gemv | 4096 | 85.01 | 84.82 | 84.27 | 83.64 | 0.99 | 0.99 | 1.01 | 1.01 | 84.00 | 83.29 |
| ger | 64 | 8.04 | 7.91 | 7.84 | 2.05 | 0.98 | 0.99 | 3.86 | 3.82 | 3.24 | 3.50 |
| ger | 128 | 8.01 | 7.87 | 7.84 | 2.05 | 0.98 | 1.00 | 3.84 | 3.82 | 3.57 | 3.40 |
| ger | 256 | 7.97 | 7.80 | 7.82 | 2.05 | 0.98 | 1.00 | 3.81 | 3.81 | 3.81 | 3.35 |
| ger | 512 | 8.05 | 7.87 | 7.82 | 4.10 | 0.97 | 0.99 | 1.92 | 1.91 | 5.72 | 5.02 |
| ger | 1024 | 10.48 | 10.48 | 9.24 | 6.16 | 0.88 | 0.88 | 1.70 | 1.50 | 9.60 | 8.59 |
| ger | 2048 | 29.16 | 29.08 | 31.44 | 14.40 | 1.08 | 1.08 | 2.02 | 2.18 | 28.30 | 30.69 |
| ger | 4096 | 194 | 191 | 195 | 178 | 1.01 | 1.02 | 1.08 | 1.10 | 193 | 195 |
| gemm | 64 | 11.66 | 9.21 | 15.44 | 6.15 | 1.32 | 1.68 | 1.50 | 2.51 | 10.24 | 7.90 |
| gemm | 128 | 14.49 | 11.69 | 15.40 | 6.21 | 1.06 | 1.32 | 1.88 | 2.48 | 13.45 | 10.08 |
| gemm | 256 | 23.65 | 17.71 | 15.85 | 6.15 | 0.67 | 0.90 | 2.88 | 2.58 | 22.48 | 13.43 |
| gemm | 512 | 41.60 | 31.10 | 29.48 | 20.71 | 0.71 | 0.95 | 1.50 | 1.42 | 40.33 | 27.97 |
| gemm | 1024 | 138 | 79.05 | 101 | 84.42 | 0.73 | 1.27 | 0.94 | 1.19 | 137 | 98.94 |
| gemm | 2048 | 968 | 599 | 649 | 561 | 0.67 | 1.08 | 1.07 | 1.16 | 966 | 647 |
| gemm | 4096 | 7459 | 4612 | 5073 | 4129 | 0.68 | 1.10 | 1.12 | 1.23 | 7454 | 5050 |

### Float64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.48 | 7.48 | 7.59 | 2.05 | 1.02 | 1.01 | 3.65 | 3.70 | 2.86 | 3.39 |
| axpy | 10000 | 7.88 | 7.51 | 7.74 | 2.05 | 0.98 | 1.03 | 3.66 | 3.77 | 3.75 | 3.01 |
| axpy | 100000 | 7.43 | 7.50 | 7.69 | 2.05 | 1.03 | 1.02 | 3.66 | 3.75 | 4.26 | 3.90 |
| axpy | 1000000 | 10.67 | 10.64 | 10.54 | 8.25 | 0.99 | 0.99 | 1.29 | 1.28 | 9.55 | 9.93 |
| axpy | 10000000 | 313 | 308 | 309 | 311 | 0.99 | 1.00 | 0.99 | 0.99 | 312 | 308 |
| scal | 1000 | 7.48 | 7.37 | 7.24 | 2.05 | 0.97 | 0.98 | 3.60 | 3.53 | 2.58 | 2.71 |
| scal | 10000 | 7.37 | 7.34 | 7.49 | 2.05 | 1.02 | 1.02 | 3.58 | 3.65 | 2.63 | 2.98 |
| scal | 100000 | 7.07 | 7.25 | 7.71 | 2.05 | 1.09 | 1.06 | 3.53 | 3.76 | 3.87 | 3.33 |
| scal | 1000000 | 10.30 | 9.52 | 9.17 | 8.20 | 0.89 | 0.96 | 1.16 | 1.12 | 9.64 | 8.36 |
| scal | 10000000 | 215 | 212 | 212 | 212 | 0.98 | 1.00 | 1.00 | 1.00 | 214 | 211 |
| dot | 1000 | 15.09 | 15.02 | 7.67 | 4.22 | 0.51 | 0.51 | 3.56 | 1.82 | 8.01 | 5.41 |
| dot | 10000 | 14.61 | 14.81 | 8.16 | 4.14 | 0.56 | 0.55 | 3.57 | 1.97 | 8.00 | 7.05 |
| dot | 100000 | 14.44 | 14.80 | 15.74 | 8.26 | 1.09 | 1.06 | 1.79 | 1.91 | 9.44 | 10.46 |
| dot | 1000000 | 15.84 | 14.70 | 14.72 | 12.44 | 0.93 | 1.00 | 1.18 | 1.18 | 13.59 | 12.46 |
| dot | 10000000 | 202 | 203 | 199 | 199 | 0.99 | 0.98 | 1.02 | 1.00 | 200 | 198 |
| sum | 1000 | 14.89 | 14.71 | 7.38 | 8.26 | 0.50 | 0.50 | 1.78 | 0.89 | 8.04 | 4.71 |
| sum | 10000 | 14.27 | 14.51 | 7.79 | 8.26 | 0.55 | 0.54 | 1.76 | 0.94 | 8.01 | 6.70 |
| sum | 100000 | 14.27 | 14.52 | 15.83 | 8.26 | 1.11 | 1.09 | 1.76 | 1.92 | 9.49 | 10.42 |
| sum | 1000000 | 14.06 | 14.34 | 14.51 | 12.36 | 1.03 | 1.01 | 1.16 | 1.17 | 11.76 | 11.26 |
| sum | 10000000 | 107 | 106 | 106 | 104 | 0.99 | 1.00 | 1.02 | 1.02 | 106 | 105 |
| gemv | 64 | 9.32 | 8.99 | 8.61 | 16.53 | 0.92 | 0.96 | 0.54 | 0.52 | 8.11 | 4.21 |
| gemv | 128 | 8.99 | 8.48 | 8.59 | 4.09 | 0.96 | 1.01 | 2.07 | 2.10 | 4.81 | 4.91 |
| gemv | 256 | 9.01 | 8.46 | 8.53 | 4.10 | 0.95 | 1.01 | 2.06 | 2.08 | 4.99 | 5.32 |
| gemv | 512 | 11.65 | 8.37 | 8.44 | 4.11 | 0.72 | 1.01 | 2.04 | 2.06 | 7.33 | 7.57 |
| gemv | 1024 | 12.64 | 10.47 | 12.86 | 11.21 | 1.02 | 1.23 | 0.93 | 1.15 | 11.71 | 12.06 |
| gemv | 2048 | 33.35 | 20.97 | 28.97 | 24.86 | 0.87 | 1.38 | 0.84 | 1.17 | 32.46 | 28.10 |
| gemv | 4096 | 168 | 165 | 166 | 166 | 0.99 | 1.01 | 0.99 | 1.00 | 167 | 165 |
| ger | 64 | 8.23 | 8.01 | 7.97 | 2.27 | 0.97 | 1.00 | 3.53 | 3.51 | 3.22 | 3.85 |
| ger | 128 | 8.20 | 7.89 | 7.97 | 2.06 | 0.97 | 1.01 | 3.84 | 3.88 | 3.61 | 3.84 |
| ger | 256 | 8.33 | 7.89 | 7.82 | 2.05 | 0.94 | 0.99 | 3.85 | 3.82 | 4.48 | 3.81 |
| ger | 512 | 11.21 | 8.00 | 7.86 | 4.11 | 0.70 | 0.98 | 1.95 | 1.91 | 6.03 | 4.71 |
| ger | 1024 | 13.20 | 13.14 | 10.55 | 8.26 | 0.80 | 0.80 | 1.59 | 1.28 | 12.30 | 9.82 |
| ger | 2048 | 43.01 | 43.03 | 35.52 | 24.87 | 0.83 | 0.83 | 1.73 | 1.43 | 42.13 | 34.79 |
| ger | 4096 | 366 | 356 | 356 | 357 | 0.97 | 1.00 | 1.00 | 1.00 | 364 | 355 |
| gemm | 64 | 12.55 | 9.15 | 15.12 | 16.53 | 1.20 | 1.65 | 0.55 | 0.91 | 11.39 | 11.04 |
| gemm | 128 | 20.86 | 12.58 | 16.09 | 28.97 | 0.77 | 1.28 | 0.43 | 0.56 | 19.61 | 14.69 |
| gemm | 256 | 116 | 54.20 | 58.39 | 55.84 | 0.50 | 1.08 | 0.97 | 1.05 | 115 | 56.89 |
| gemm | 512 | 852 | 365 | 371 | 425 | 0.44 | 1.02 | 0.86 | 0.87 | 850 | 370 |
| gemm | 1024 | 6494 | 2802 | 2833 | 3384 | 0.44 | 1.01 | 0.83 | 0.84 | 6482 | 2830 |
| gemm | 2048 | 52201 | 22184 | 21997 | 25322 | 0.42 | 0.99 | 0.88 | 0.87 | 52191 | 21989 |
| gemm | 4096 | 422139 | 180109 | 178914 | 200292 | 0.42 | 0.99 | 0.90 | 0.89 | 421911 | 178883 |

### Complex32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.35 | 7.54 | 8.06 | 2.05 | 1.10 | 1.07 | 3.68 | 3.93 | 3.68 | 2.86 |
| axpy | 10000 | 7.37 | 7.66 | 9.18 | 2.05 | 1.25 | 1.20 | 3.73 | 4.48 | 3.74 | 3.13 |
| axpy | 100000 | 7.65 | 8.22 | 8.78 | 2.05 | 1.15 | 1.07 | 4.00 | 4.27 | 3.84 | 3.91 |
| axpy | 1000000 | 10.57 | 10.62 | 10.52 | 8.25 | 1.00 | 0.99 | 1.29 | 1.27 | 9.49 | 9.86 |
| axpy | 10000000 | 308 | 308 | 311 | 308 | 1.01 | 1.01 | 1.00 | 1.01 | 307 | 311 |
| scal | 1000 | 6.98 | 7.35 | 8.93 | 2.04 | 1.28 | 1.21 | 3.60 | 4.37 | 2.83 | 3.72 |
| scal | 10000 | 7.28 | 7.32 | 9.19 | 2.05 | 1.26 | 1.26 | 3.57 | 4.48 | 2.66 | 3.49 |
| scal | 100000 | 7.38 | 7.31 | 9.10 | 2.05 | 1.23 | 1.25 | 3.56 | 4.44 | 3.58 | 3.44 |
| scal | 1000000 | 9.02 | 9.25 | 9.11 | 8.25 | 1.01 | 0.98 | 1.12 | 1.10 | 8.19 | 8.32 |
| scal | 10000000 | 212 | 212 | 212 | 212 | 1.00 | 1.00 | 1.00 | 1.00 | 211 | 212 |
| dot | 1000 | 14.32 | 14.98 | 62.12 | 4.10 | 4.34 | 4.15 | 3.65 | 15.15 | 7.75 | 51.03 |
| dot | 10000 | 14.43 | 14.91 | 407 | 4.10 | 28.23 | 27.31 | 3.63 | 99.26 | 7.87 | 396 |
| dot | 100000 | 15.06 | 14.98 | 3816 | 6.15 | 253.38 | 254.69 | 2.44 | 620.64 | 9.15 | 3804 |
| dot | 1000000 | 14.99 | 14.64 | 48050 | 8.28 | 3206.21 | 3281.33 | 1.77 | 5804.55 | 12.58 | 47787 |
| dot | 10000000 | 199 | 200 | 790920 | 196 | 3970.12 | 3959.48 | 1.02 | 4031.76 | 198 | 790855 |
| sum | 1000 | 14.03 | 14.77 | 43.45 | 6.15 | 3.10 | 2.94 | 2.40 | 7.07 | 7.76 | 22.00 |
| sum | 10000 | 14.07 | 14.70 | 137 | 6.16 | 9.71 | 9.29 | 2.39 | 22.19 | 7.81 | 126 |
| sum | 100000 | 14.83 | 14.39 | 1182 | 8.19 | 79.76 | 82.19 | 1.76 | 144.31 | 7.98 | 1171 |
| sum | 1000000 | 14.13 | 14.37 | 11683 | 10.34 | 826.74 | 812.92 | 1.39 | 1129.42 | 11.38 | 11650 |
| sum | 10000000 | 105 | 105 | 240752 | 103 | 2284.88 | 2286.80 | 1.02 | 2332.39 | 104 | 240721 |
| gemv | 64 | 9.24 | 9.99 | 26.22 | 2.64 | 2.84 | 2.63 | 3.78 | 9.94 | 7.01 | 14.93 |
| gemv | 128 | 8.80 | 10.11 | 34.48 | 2.62 | 3.92 | 3.41 | 3.86 | 13.17 | 4.41 | 22.56 |
| gemv | 256 | 8.86 | 10.29 | 60.13 | 2.63 | 6.78 | 5.85 | 3.91 | 22.86 | 4.60 | 58.49 |
| gemv | 512 | 8.94 | 8.86 | 111 | 5.06 | 12.47 | 12.58 | 1.75 | 22.01 | 5.87 | 110 |
| gemv | 1024 | 8.88 | 9.08 | 211 | 6.15 | 23.78 | 23.28 | 1.48 | 34.37 | 7.83 | 209 |
| gemv | 2048 | 16.72 | 16.61 | 452 | 43.33 | 27.05 | 27.22 | 0.38 | 10.44 | 15.93 | 450 |
| gemv | 4096 | 166 | 165 | 1115 | 168 | 6.70 | 6.76 | 0.98 | 6.63 | 165 | 1113 |
| ger | 64 | 8.15 | 7.87 | 34.72 | 2.05 | 4.26 | 4.41 | 3.84 | 16.94 | 3.33 | 14.56 |
| ger | 128 | 8.13 | 9.76 | 34.57 | 2.05 | 4.25 | 3.54 | 4.76 | 16.86 | 3.48 | 14.56 |
| ger | 256 | 8.10 | 9.83 | 33.57 | 2.06 | 4.14 | 3.42 | 4.78 | 16.33 | 3.76 | 13.33 |
| ger | 512 | 8.06 | 7.98 | 34.75 | 4.10 | 4.31 | 4.36 | 1.95 | 8.48 | 4.77 | 16.73 |
| ger | 1024 | 10.55 | 10.52 | 33.36 | 8.25 | 3.16 | 3.17 | 1.28 | 4.05 | 9.64 | 26.97 |
| ger | 2048 | 33.69 | 32.81 | 148 | 24.35 | 4.38 | 4.50 | 1.35 | 6.06 | 32.80 | 146 |
| ger | 4096 | 355 | 356 | 698 | 357 | 1.97 | 1.96 | 1.00 | 1.95 | 353 | 693 |
| gemm | 64 | 9.32 | 9.32 | 28.19 | 8.57 | 3.02 | 3.03 | 1.09 | 3.29 | 5.31 | 15.00 |
| gemm | 128 | 9.32 | 9.41 | 28.32 | 8.73 | 3.04 | 3.01 | 1.08 | 3.25 | 7.67 | 16.56 |
| gemm | 256 | 22.10 | 20.95 | 41.17 | 14.89 | 1.86 | 1.97 | 1.41 | 2.77 | 21.00 | 38.86 |
| gemm | 512 | 128 | 122 | 273 | 64.03 | 2.12 | 2.23 | 1.91 | 4.26 | 127 | 270 |
| gemm | 1024 | 531 | 404 | 2365 | 452 | 4.45 | 5.86 | 0.89 | 5.23 | 530 | 2360 |
| gemm | 2048 | 4146 | 3255 | 19352 | 3666 | 4.67 | 5.95 | 0.89 | 5.28 | 4143 | 19278 |
| gemm | 4096 | 32815 | 28073 | 176421 | 29436 | 5.38 | 6.28 | 0.95 | 5.99 | 32793 | 175944 |

### Complex64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.65 | 7.51 | 7.94 | 2.05 | 1.04 | 1.06 | 3.66 | 3.87 | 3.53 | 3.84 |
| axpy | 10000 | 7.68 | 7.70 | 8.28 | 2.05 | 1.08 | 1.08 | 3.75 | 4.03 | 3.72 | 3.88 |
| axpy | 100000 | 7.77 | 8.49 | 9.02 | 4.10 | 1.16 | 1.06 | 2.07 | 2.20 | 5.80 | 6.16 |
| axpy | 1000000 | 29.89 | 29.24 | 29.43 | 20.77 | 0.98 | 1.01 | 1.41 | 1.42 | 28.82 | 28.59 |
| axpy | 10000000 | 619 | 618 | 618 | 617 | 1.00 | 1.00 | 1.00 | 1.00 | 618 | 616 |
| scal | 1000 | 7.31 | 7.38 | 8.74 | 2.05 | 1.19 | 1.18 | 3.60 | 4.26 | 3.59 | 3.70 |
| scal | 10000 | 7.46 | 7.34 | 8.62 | 2.05 | 1.15 | 1.17 | 3.58 | 4.20 | 3.86 | 3.37 |
| scal | 100000 | 7.45 | 8.12 | 9.27 | 4.10 | 1.24 | 1.14 | 1.98 | 2.26 | 5.76 | 5.05 |
| scal | 1000000 | 23.53 | 22.91 | 23.29 | 14.46 | 0.99 | 1.02 | 1.58 | 1.61 | 22.80 | 22.47 |
| scal | 10000000 | 432 | 428 | 425 | 423 | 0.98 | 0.99 | 1.01 | 1.01 | 431 | 423 |
| dot | 1000 | 14.41 | 14.96 | 244 | 6.35 | 16.93 | 16.32 | 2.35 | 38.42 | 8.95 | 233 |
| dot | 10000 | 15.22 | 14.79 | 2221 | 7.40 | 145.94 | 150.23 | 2.00 | 300.38 | 8.55 | 2208 |
| dot | 100000 | 15.13 | 16.61 | 23723 | 10.31 | 1567.59 | 1428.27 | 1.61 | 2301.77 | 11.14 | 23681 |
| dot | 1000000 | 36.18 | 20.85 | 275761 | 18.74 | 7621.77 | 13224.66 | 1.11 | 14712.48 | 34.53 | 275057 |
| dot | 10000000 | 427 | 392 | 2743053 | 397 | 6426.63 | 7003.21 | 0.99 | 6916.89 | 425 | 2742018 |
| sum | 1000 | 14.08 | 14.93 | 78.54 | 8.26 | 5.58 | 5.26 | 1.81 | 9.50 | 8.56 | 68.41 |
| sum | 10000 | 14.25 | 14.67 | 602 | 8.26 | 42.27 | 41.07 | 1.78 | 72.91 | 8.53 | 592 |
| sum | 100000 | 15.04 | 16.41 | 5831 | 8.26 | 387.60 | 355.34 | 1.99 | 706.32 | 9.76 | 5803 |
| sum | 1000000 | 15.22 | 16.52 | 66635 | 14.47 | 4378.20 | 4033.08 | 1.14 | 4604.33 | 13.67 | 66053 |
| sum | 10000000 | 203 | 203 | 737447 | 199 | 3636.68 | 3637.83 | 1.02 | 3706.36 | 201 | 736993 |
| gemv | 64 | 19.15 | 12.96 | 27.36 | 4.10 | 1.43 | 2.11 | 3.16 | 6.67 | 18.12 | 24.37 |
| gemv | 128 | 8.77 | 10.40 | 43.65 | 4.10 | 4.98 | 4.20 | 2.54 | 10.65 | 5.85 | 41.78 |
| gemv | 256 | 8.72 | 10.45 | 122 | 6.14 | 13.99 | 11.68 | 1.70 | 19.86 | 7.27 | 120 |
| gemv | 512 | 13.29 | 10.40 | 235 | 16.52 | 17.68 | 22.60 | 0.63 | 14.23 | 12.33 | 232 |
| gemv | 1024 | 34.48 | 19.31 | 469 | 16.56 | 13.60 | 24.28 | 1.17 | 28.32 | 33.55 | 467 |
| gemv | 2048 | 117 | 90.49 | 1029 | 87.32 | 8.82 | 11.37 | 1.04 | 11.78 | 116 | 1026 |
| gemv | 4096 | 424 | 332 | 2989 | 328 | 7.04 | 9.00 | 1.01 | 9.11 | 423 | 2420 |
| ger | 64 | 8.18 | 8.29 | 34.96 | 4.10 | 4.27 | 4.22 | 2.02 | 8.52 | 4.01 | 14.62 |
| ger | 128 | 8.24 | 10.14 | 34.75 | 4.10 | 4.22 | 3.43 | 2.47 | 8.48 | 4.26 | 15.47 |
| ger | 256 | 8.14 | 8.27 | 33.13 | 4.10 | 4.07 | 4.01 | 2.02 | 8.09 | 6.67 | 17.66 |
| ger | 512 | 14.78 | 14.76 | 32.99 | 6.14 | 2.23 | 2.24 | 2.40 | 5.37 | 13.98 | 27.41 |
| ger | 1024 | 49.24 | 48.77 | 71.80 | 16.49 | 1.46 | 1.47 | 2.96 | 4.35 | 48.32 | 69.30 |
| ger | 2048 | 184 | 181 | 415 | 178 | 2.26 | 2.29 | 1.02 | 2.33 | 182 | 412 |
| ger | 4096 | 733 | 742 | 2177 | 717 | 2.97 | 2.93 | 1.03 | 3.04 | 732 | 1618 |
| gemm | 64 | 34.01 | 17.02 | 40.96 | 55.75 | 1.20 | 2.41 | 0.31 | 0.73 | 32.74 | 39.31 |
| gemm | 128 | 64.04 | 31.13 | 68.41 | 108 | 1.07 | 2.20 | 0.29 | 0.64 | 62.78 | 66.61 |
| gemm | 256 | 455 | 197 | 450 | 215 | 0.99 | 2.29 | 0.92 | 2.10 | 454 | 447 |
| gemm | 512 | 3297 | 1435 | 3302 | 1448 | 1.00 | 2.30 | 0.99 | 2.28 | 3292 | 3295 |
| gemm | 1024 | 26363 | 10983 | 26027 | 12629 | 0.99 | 2.37 | 0.87 | 2.06 | 26290 | 25995 |
| gemm | 2048 | 209271 | 88470 | 208929 | 101868 | 1.00 | 2.36 | 0.87 | 2.05 | 209244 | 208903 |
| gemm | 4096 | 1688084 | 709221 | 1672027 | 816467 | 0.99 | 2.36 | 0.87 | 2.05 | 1685791 | 1670376 |


## Archive: verdict per operation (2026-11-22, before the switch)

Generated = NumLean `b8697d89` and later (`tensorRingOpsOfKernels`, now one launch per method; the NumLean side is
`docs/performance/device.md` there) through this driver with the launch in C (`kfast`). "Parity" is
≤ 1.05x of the hand-written kernel at every size; the run-to-run noise of a small call is about 3 %, and
repeated runs of the 10^5 reductions in `Float64` gave 1.02–1.03x where this run has 1.09–1.11x.

### Float32, Float64

| operation | launches gen / hand | generated against hand-written | verdict |
|---|---|---|---|
| axpy | 1 / 1 | 0.96–1.04x (`Float32`), 0.98–1.03x (`Float64`) | at parity; **hand-written kept as the instance**: the hand-written elementwise kernels add in NumLean's generic order, bit for bit (pinned by the tests against the host), the generated ones fuse: switching changes the bits of every elementwise result, which the owner decides |
| scal | 1 / 1 | 0.92–1.02x; `Float64` 1.09x at 10^5 in this run (1.00x repeated) | at parity; kept, as axpy |
| dot | 1 / 2 below 2^14 entries, 2 / 2 above | 0.51–0.58x up to 10^4, 0.93–1.01x above (`Float64` 10^5: 1.09x here, 1.02x repeated after `reduceGroups` ≥ 64) | **replaced**: the instance of `Float32` and `Float64` takes the generated reductions (`Kernel/RingInstance.lean`) |
| sum | as dot | 0.50–0.57x up to 10^4, 0.83–1.05x above (`Float64` 10^5: 1.11x here, 1.03x repeated) | **replaced**, as dot |
| gemv | 1 / 1 | 0.84–1.00x (`Float32`), 0.72–1.02x of the unfused, 1.23–1.38x of the fused hand-written at 1024–2048 (`Float64`) | at parity with the default hand-written kernel; kept: lane order against NumLean's order for rows below 128 (pinned bit for bit by `EndToEndMatrix`) |
| ger | 1 / 1 | 0.88–1.01x, 1.08x at 2048 (`Float32`, 1.10x of device time: the per-entry kernel divides by `J`); 0.70–0.97x (`Float64`) | `Float64` at parity, `Float32` not at 2048; kept |
| gemm, `Float32` | 1 + fill / 1 | 1.68x of the fused hand-written at 64, 1.32x at 128 (the fill and the host cost of two launches: 15.4 µs, of which 9.3 on the device), 0.90x at 256, 0.95x at 512, 1.27x at 1024, 1.08–1.10x at 2048–4096 (the aligned `gemmRegB` 128x128: 27.9 TFLOP/s against 29.8 of `gemm_rc`) | not at parity; kept |
| gemm, `Float64` | 1 + fill / 1 | 1.65x at 64, 1.28x at 128, 1.08x at 256, 0.99–1.02x from 512 of the fused hand-written kernel (0.42–0.44x of the unfused default) | at parity from 512; kept (small sizes) |

No hand-written **family** is deleted: the families serve the four scalars, and the complex side has no
generated counterpart at parity (below). What switched is the instance of the two real scalars for the
reductions; `opencl/reduce.cl` stays for `Complex32`/`Complex64`.

### Complex32, Complex64

Unchanged (`Cx.tensorRingOps`): the reductions are serial (`dot` 4–6 500x), gemv and ger gather (3–27x), gemm is one
work item per entry in `Complex32` (4.5–6x from 1024) and 1.0x of the unfused hand-written kernel in `Complex64`
(2.3x of the fused one). NumLean's `Cx.tensorRingOpsLanes` (lane reductions, one-launch gemv) is not yet the
device structure here: open.

### Against cuBLAS

* Large sizes (10^7, 4096): generated and hand-written are both at cuBLAS for axpy, scal, dot, gemv, ger
  (0.99–1.02x), sum 1.24x (`Float32`, against `asum`).
* **gemm**: `Float32` 1.23x of cuBLAS at 4096 (5073 against 4129 µs; the fused hand-written kernel 1.12x),
  `Float64` **0.84–0.90x of cuBLAS** from 512 (the generated 16x16 tiles; 179 against 200 ms at 4096).
* Small calls: a generated call now costs what a hand-written one costs (7.2–7.7 µs for one launch; the reductions
  below 10^4 entries 7.4–8.2 µs, one launch), 3.5–3.8x a cuBLAS call (2.05 µs): the cost of an OpenCL enqueue on this
  driver.

## Causes of the remaining gaps, and what was done (2026-11-22)

* **Host cost of a launch** (deliverable of this pass): the predecessor's `kfast` (`c/numleanopencl_launch.c`)
  makes a decided launch from the Lean objects in C (plan per kernel object, decision per numbers of the launch,
  integers packed in vectors of 16): one generated launch is 7.2–7.6 µs against 7.0–7.6 hand-written (it was 11–12.5).
  `kfast` also serves a fresh output it cannot show covered (gemm) by filling it, as the Lean driver does.
* **The result of a reduction**: `ofElem` of a buffer of one element shares that buffer (no allocation, no device
  copy): 2 µs of each `tensorSum`/`tensorDot`.
* **The gemm fill**: `Kernel.runNew` does not carry the proof that the launch stores every entry, and `Cover`
  only recognises one store per group. With it gemm at 64 would be one launch (request to NumLean: a `KernelOps`
  launch with the coverage proof).
* **The gemm text**: see NumLean's `docs/performance/device.md` (the element-by-element fallback of the
  tile loads cost a third; `gemmRegB … al := true`).

## Archive: the run of 2026-11-21 (before one launch per method)

### Tables

#### Float32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.63 | 7.36 | 12.46 | 2.05 | 1.63 | 1.69 | 3.59 | 6.08 | 3.65 | 3.70 |
| axpy | 10000 | 7.66 | 7.69 | 12.61 | 2.03 | 1.65 | 1.64 | 3.79 | 6.22 | 3.64 | 3.73 |
| axpy | 100000 | 7.58 | 7.76 | 12.18 | 2.05 | 1.61 | 1.57 | 3.78 | 5.94 | 3.78 | 3.76 |
| axpy | 1000000 | 8.29 | 8.28 | 12.49 | 8.19 | 1.51 | 1.51 | 1.01 | 1.53 | 7.28 | 7.78 |
| axpy | 10000000 | 150 | 150 | 150 | 148 | 1.00 | 1.00 | 1.01 | 1.01 | 149 | 149 |
| scal | 1000 | 7.38 | 7.05 | 11.16 | 2.05 | 1.51 | 1.58 | 3.44 | 5.44 | 3.65 | 3.65 |
| scal | 10000 | 7.40 | 7.39 | 11.27 | 2.05 | 1.52 | 1.52 | 3.61 | 5.50 | 3.65 | 3.65 |
| scal | 100000 | 7.36 | 7.35 | 10.91 | 2.05 | 1.48 | 1.49 | 3.58 | 5.32 | 3.75 | 3.68 |
| scal | 1000000 | 7.30 | 7.18 | 11.22 | 6.15 | 1.54 | 1.56 | 1.17 | 1.82 | 6.34 | 7.53 |
| scal | 10000000 | 47.69 | 47.65 | 45.54 | 51.18 | 0.96 | 0.96 | 0.93 | 0.89 | 46.75 | 44.67 |
| dot | 1000 | 14.95 | 14.39 | 38.91 | 4.10 | 2.60 | 2.70 | 3.51 | 9.49 | 7.62 | 11.56 |
| dot | 10000 | 15.09 | 15.20 | 37.90 | 4.10 | 2.51 | 2.49 | 3.71 | 9.24 | 7.61 | 12.97 |
| dot | 100000 | 15.00 | 15.05 | 37.87 | 6.02 | 2.53 | 2.52 | 2.50 | 6.29 | 9.32 | 14.60 |
| dot | 1000000 | 15.06 | 14.83 | 37.18 | 7.00 | 2.47 | 2.51 | 2.12 | 5.31 | 11.96 | 14.94 |
| dot | 10000000 | 104 | 104 | 112 | 98.32 | 1.08 | 1.08 | 1.05 | 1.14 | 102 | 106 |
| sum | 1000 | 13.80 | 14.37 | 37.52 | 4.10 | 2.72 | 2.61 | 3.51 | 9.15 | 7.51 | 11.30 |
| sum | 10000 | 14.79 | 14.80 | 36.41 | 4.10 | 2.46 | 2.46 | 3.61 | 8.88 | 7.57 | 13.06 |
| sum | 100000 | 14.75 | 14.71 | 36.39 | 6.15 | 2.47 | 2.47 | 2.39 | 5.92 | 9.07 | 13.50 |
| sum | 1000000 | 14.73 | 14.41 | 35.60 | 6.15 | 2.42 | 2.47 | 2.34 | 5.79 | 11.47 | 13.49 |
| sum | 10000000 | 26.97 | 27.00 | 38.11 | 18.44 | 1.41 | 1.41 | 1.46 | 2.07 | 25.49 | 32.44 |
| gemv | 64 | 9.09 | 8.69 | 39.38 | 2.59 | 4.33 | 4.53 | 3.36 | 15.23 | 5.81 | 14.63 |
| gemv | 128 | 8.65 | 8.62 | 39.12 | 2.57 | 4.52 | 4.54 | 3.35 | 15.21 | 4.14 | 14.68 |
| gemv | 256 | 8.71 | 8.74 | 38.65 | 2.59 | 4.44 | 4.42 | 3.37 | 14.89 | 4.61 | 14.68 |
| gemv | 512 | 8.67 | 8.74 | 38.95 | 4.09 | 4.49 | 4.45 | 2.14 | 9.53 | 5.85 | 16.60 |
| gemv | 1024 | 8.59 | 8.32 | 38.95 | 4.10 | 4.53 | 4.68 | 2.03 | 9.50 | 7.51 | 17.20 |
| gemv | 2048 | 12.57 | 12.91 | 39.09 | 10.24 | 3.11 | 3.03 | 1.26 | 3.82 | 11.71 | 21.04 |
| gemv | 4096 | 83.23 | 83.00 | 94.76 | 82.51 | 1.14 | 1.14 | 1.01 | 1.15 | 82.33 | 91.70 |
| ger | 64 | 8.07 | 7.66 | 32.51 | 2.05 | 4.03 | 4.24 | 3.74 | 15.86 | 3.75 | 10.94 |
| ger | 128 | 8.04 | 8.01 | 31.93 | 2.05 | 3.97 | 3.99 | 3.91 | 15.58 | 3.76 | 11.00 |
| ger | 256 | 8.06 | 7.99 | 32.70 | 2.05 | 4.06 | 4.09 | 3.90 | 15.95 | 3.76 | 10.99 |
| ger | 512 | 8.12 | 7.93 | 32.90 | 4.10 | 4.05 | 4.15 | 1.93 | 8.02 | 5.70 | 12.72 |
| ger | 1024 | 10.36 | 10.36 | 31.95 | 6.14 | 3.08 | 3.08 | 1.69 | 5.20 | 9.50 | 16.79 |
| ger | 2048 | 28.76 | 28.79 | 32.62 | 14.33 | 1.13 | 1.13 | 2.01 | 2.28 | 27.93 | 30.25 |
| ger | 4096 | 188 | 188 | 188 | 170 | 1.00 | 1.00 | 1.11 | 1.11 | 187 | 185 |
| gemm | 64 | 9.28 | 9.18 | 48.77 | 6.15 | 5.25 | 5.31 | 1.49 | 7.93 | 8.28 | 25.26 |
| gemm | 128 | 14.39 | 11.35 | 49.40 | 6.15 | 3.43 | 4.35 | 1.85 | 8.03 | 13.50 | 32.05 |
| gemm | 256 | 22.86 | 17.61 | 49.57 | 6.15 | 2.17 | 2.82 | 2.86 | 8.06 | 21.69 | 44.49 |
| gemm | 512 | 41.21 | 30.83 | 80.12 | 20.55 | 1.94 | 2.60 | 1.50 | 3.90 | 40.04 | 76.81 |
| gemm | 1024 | 133 | 78.15 | 147 | 82.16 | 1.10 | 1.88 | 0.95 | 1.78 | 132 | 143 |
| gemm | 2048 | 953 | 593 | 778 | 555 | 0.82 | 1.31 | 1.07 | 1.40 | 952 | 774 |
| gemm | 4096 | 7339 | 4605 | 6988 | 4096 | 0.95 | 1.52 | 1.12 | 1.71 | 7335 | 6982 |

#### Float64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.29 | 7.65 | 12.43 | 2.05 | 1.71 | 1.62 | 3.73 | 6.07 | 3.75 | 3.81 |
| axpy | 10000 | 7.30 | 8.02 | 12.57 | 2.05 | 1.72 | 1.57 | 3.92 | 6.13 | 3.74 | 3.84 |
| axpy | 100000 | 7.33 | 8.03 | 12.36 | 2.05 | 1.69 | 1.54 | 3.92 | 6.03 | 4.18 | 3.94 |
| axpy | 1000000 | 11.31 | 10.52 | 12.64 | 8.20 | 1.12 | 1.20 | 1.28 | 1.54 | 9.76 | 10.08 |
| axpy | 10000000 | 303 | 303 | 303 | 303 | 1.00 | 1.00 | 1.00 | 1.00 | 302 | 302 |
| scal | 1000 | 7.06 | 7.29 | 11.04 | 2.05 | 1.56 | 1.51 | 3.56 | 5.38 | 3.66 | 3.73 |
| scal | 10000 | 7.14 | 7.35 | 11.14 | 2.05 | 1.56 | 1.52 | 3.59 | 5.44 | 3.70 | 3.68 |
| scal | 100000 | 7.03 | 7.64 | 11.13 | 2.05 | 1.58 | 1.46 | 3.73 | 5.43 | 3.79 | 3.80 |
| scal | 1000000 | 10.34 | 9.15 | 11.26 | 8.19 | 1.09 | 1.23 | 1.12 | 1.37 | 9.13 | 9.85 |
| scal | 10000000 | 208 | 208 | 208 | 208 | 1.00 | 1.00 | 1.00 | 1.00 | 207 | 207 |
| dot | 1000 | 14.12 | 14.26 | 38.91 | 4.10 | 2.75 | 2.73 | 3.48 | 9.49 | 8.05 | 13.01 |
| dot | 10000 | 14.40 | 15.05 | 38.37 | 4.10 | 2.67 | 2.55 | 3.67 | 9.35 | 8.18 | 15.25 |
| dot | 100000 | 14.49 | 15.66 | 38.20 | 8.20 | 2.64 | 2.44 | 1.91 | 4.66 | 9.64 | 15.90 |
| dot | 1000000 | 14.93 | 14.70 | 36.18 | 12.29 | 2.42 | 2.46 | 1.20 | 2.94 | 13.22 | 16.62 |
| dot | 10000000 | 198 | 198 | 206 | 196 | 1.04 | 1.04 | 1.01 | 1.05 | 197 | 199 |
| sum | 1000 | 13.88 | 14.64 | 37.08 | 8.20 | 2.67 | 2.53 | 1.79 | 4.52 | 7.91 | 12.69 |
| sum | 10000 | 14.02 | 14.83 | 36.75 | 8.20 | 2.62 | 2.48 | 1.81 | 4.48 | 7.94 | 14.79 |
| sum | 100000 | 14.88 | 14.64 | 36.67 | 8.20 | 2.47 | 2.51 | 1.79 | 4.47 | 9.50 | 15.48 |
| sum | 1000000 | 13.89 | 14.48 | 34.84 | 12.28 | 2.51 | 2.41 | 1.18 | 2.84 | 11.61 | 15.68 |
| sum | 10000000 | 105 | 104 | 112 | 102 | 1.06 | 1.07 | 1.02 | 1.09 | 104 | 106 |
| gemv | 64 | 11.83 | 8.76 | 39.79 | 16.38 | 3.36 | 4.54 | 0.53 | 2.43 | 8.64 | 14.92 |
| gemv | 128 | 11.88 | 8.60 | 39.48 | 4.09 | 3.32 | 4.59 | 2.10 | 9.65 | 5.05 | 15.31 |
| gemv | 256 | 11.67 | 8.62 | 39.26 | 4.10 | 3.36 | 4.56 | 2.10 | 9.59 | 5.68 | 16.83 |
| gemv | 512 | 11.67 | 8.61 | 39.13 | 4.10 | 3.35 | 4.55 | 2.10 | 9.55 | 7.93 | 19.01 |
| gemv | 1024 | 12.44 | 10.41 | 39.06 | 10.25 | 3.14 | 3.75 | 1.02 | 3.81 | 11.60 | 22.71 |
| gemv | 2048 | 32.91 | 20.74 | 37.75 | 24.57 | 1.15 | 1.82 | 0.84 | 1.54 | 32.05 | 34.31 |
| gemv | 4096 | 163 | 162 | 173 | 163 | 1.06 | 1.07 | 0.99 | 1.06 | 162 | 171 |
| ger | 64 | 11.50 | 7.64 | 32.75 | 2.05 | 2.85 | 4.29 | 3.73 | 15.98 | 3.85 | 10.95 |
| ger | 128 | 11.45 | 7.91 | 33.41 | 2.05 | 2.92 | 4.22 | 3.86 | 16.30 | 3.82 | 10.96 |
| ger | 256 | 11.11 | 7.96 | 33.02 | 2.05 | 2.97 | 4.15 | 3.88 | 16.11 | 4.38 | 11.23 |
| ger | 512 | 11.65 | 7.95 | 32.08 | 4.10 | 2.75 | 4.04 | 1.94 | 7.83 | 6.05 | 13.21 |
| ger | 1024 | 13.02 | 13.02 | 32.06 | 8.19 | 2.46 | 2.46 | 1.59 | 3.91 | 12.16 | 17.46 |
| ger | 2048 | 42.34 | 42.44 | 39.03 | 24.57 | 0.92 | 0.92 | 1.73 | 1.59 | 41.47 | 36.75 |
| ger | 4096 | 349 | 349 | 356 | 351 | 1.02 | 1.02 | 0.99 | 1.01 | 348 | 354 |
| gemm | 64 | 12.43 | 9.18 | 206 | 16.38 | 16.55 | 22.41 | 0.56 | 12.56 | 11.40 | 202 |
| gemm | 128 | 20.69 | 12.46 | 395 | 28.69 | 19.08 | 31.67 | 0.43 | 13.76 | 19.52 | 391 |
| gemm | 256 | 115 | 53.64 | 770 | 55.28 | 6.70 | 14.35 | 0.97 | 13.92 | 114 | 766 |
| gemm | 512 | 821 | 359 | 1510 | 420 | 1.84 | 4.20 | 0.86 | 3.59 | 820 | 1506 |
| gemm | 1024 | 6398 | 2762 | 3028 | 3335 | 0.47 | 1.10 | 0.83 | 0.91 | 6395 | 3023 |
| gemm | 2048 | 50850 | 21888 | 24579 | 24985 | 0.48 | 1.12 | 0.88 | 0.98 | 50842 | 24426 |
| gemm | 4096 | 405862 | 175238 | 183601 | 195725 | 0.45 | 1.05 | 0.90 | 0.94 | 405538 | 182836 |

#### Complex32

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.86 | 7.47 | 10.37 | 2.05 | 1.32 | 1.39 | 3.65 | 5.06 | 3.80 | 3.71 |
| axpy | 10000 | 8.00 | 7.72 | 10.54 | 2.05 | 1.32 | 1.36 | 3.77 | 5.14 | 3.82 | 3.70 |
| axpy | 100000 | 7.97 | 7.89 | 10.55 | 2.05 | 1.32 | 1.34 | 3.85 | 5.14 | 3.87 | 3.83 |
| axpy | 1000000 | 10.48 | 10.49 | 10.63 | 8.19 | 1.01 | 1.01 | 1.28 | 1.30 | 9.33 | 9.65 |
| axpy | 10000000 | 303 | 303 | 303 | 303 | 1.00 | 1.00 | 1.00 | 1.00 | 302 | 302 |
| scal | 1000 | 7.65 | 7.38 | 10.61 | 2.04 | 1.39 | 1.44 | 3.61 | 5.19 | 3.75 | 3.68 |
| scal | 10000 | 7.57 | 7.38 | 10.52 | 2.05 | 1.39 | 1.43 | 3.60 | 5.13 | 3.75 | 3.69 |
| scal | 100000 | 7.59 | 7.44 | 10.62 | 2.05 | 1.40 | 1.43 | 3.63 | 5.18 | 3.85 | 3.86 |
| scal | 1000000 | 9.32 | 9.65 | 10.71 | 8.19 | 1.15 | 1.11 | 1.18 | 1.31 | 8.59 | 9.60 |
| scal | 10000000 | 208 | 208 | 208 | 208 | 1.00 | 1.00 | 1.00 | 1.00 | 207 | 207 |
| dot | 1000 | 15.61 | 14.56 | 61.69 | 4.10 | 3.95 | 4.24 | 3.55 | 15.03 | 7.83 | 51.13 |
| dot | 10000 | 15.65 | 15.15 | 400 | 4.10 | 25.59 | 26.42 | 3.70 | 97.68 | 7.85 | 390 |
| dot | 100000 | 15.52 | 15.14 | 3818 | 6.15 | 245.93 | 252.17 | 2.46 | 620.86 | 9.54 | 3806 |
| dot | 1000000 | 15.47 | 14.72 | 37709 | 8.20 | 2437.05 | 2561.57 | 1.80 | 4599.63 | 12.88 | 37695 |
| dot | 10000000 | 197 | 196 | 765260 | 193 | 3888.91 | 3902.59 | 1.02 | 3970.53 | 195 | 765216 |
| sum | 1000 | 15.36 | 14.39 | 45.55 | 6.15 | 2.97 | 3.16 | 2.34 | 7.41 | 7.77 | 22.59 |
| sum | 10000 | 15.30 | 15.05 | 135 | 6.15 | 8.84 | 8.99 | 2.45 | 21.99 | 7.76 | 125 |
| sum | 100000 | 15.24 | 14.30 | 1173 | 8.19 | 76.96 | 82.03 | 1.75 | 143.26 | 9.29 | 1163 |
| sum | 1000000 | 14.27 | 14.00 | 11550 | 10.24 | 809.21 | 825.00 | 1.37 | 1128.34 | 11.59 | 11539 |
| sum | 10000000 | 103 | 103 | 237158 | 101 | 2295.88 | 2302.44 | 1.02 | 2348.23 | 102 | 237140 |
| gemv | 64 | 9.29 | 8.90 | 30.35 | 2.67 | 3.27 | 3.41 | 3.33 | 11.36 | 7.39 | 15.22 |
| gemv | 128 | 11.58 | 8.82 | 30.40 | 2.66 | 2.62 | 3.45 | 3.31 | 11.42 | 4.55 | 22.60 |
| gemv | 256 | 11.54 | 8.88 | 59.49 | 2.65 | 5.16 | 6.70 | 3.35 | 22.42 | 4.82 | 57.24 |
| gemv | 512 | 9.07 | 8.82 | 108 | 5.08 | 11.96 | 12.30 | 1.74 | 21.35 | 5.90 | 106 |
| gemv | 1024 | 8.88 | 8.69 | 209 | 6.14 | 23.53 | 24.07 | 1.41 | 34.03 | 7.79 | 207 |
| gemv | 2048 | 16.45 | 16.45 | 447 | 34.81 | 27.17 | 27.17 | 0.47 | 12.84 | 15.69 | 444 |
| gemv | 4096 | 162 | 162 | 1374 | 165 | 8.49 | 8.49 | 0.98 | 8.31 | 161 | 1074 |
| ger | 64 | 8.30 | 7.88 | 40.45 | 2.05 | 4.87 | 5.13 | 3.84 | 19.73 | 3.81 | 14.58 |
| ger | 128 | 7.92 | 8.22 | 40.29 | 2.05 | 5.09 | 4.90 | 4.01 | 19.65 | 3.87 | 14.60 |
| ger | 256 | 7.82 | 8.07 | 40.52 | 2.05 | 5.18 | 5.02 | 3.94 | 19.76 | 3.90 | 14.76 |
| ger | 512 | 8.24 | 8.12 | 39.65 | 4.10 | 4.81 | 4.88 | 1.98 | 9.68 | 5.85 | 18.20 |
| ger | 1024 | 10.43 | 10.43 | 39.95 | 8.19 | 3.83 | 3.83 | 1.27 | 4.88 | 9.55 | 26.70 |
| ger | 2048 | 31.69 | 31.88 | 138 | 24.38 | 4.35 | 4.32 | 1.31 | 5.65 | 30.82 | 135 |
| ger | 4096 | 349 | 349 | 968 | 351 | 2.77 | 2.77 | 0.99 | 2.76 | 348 | 677 |
| gemm | 64 | 11.94 | 9.20 | 31.84 | 8.49 | 2.67 | 3.46 | 1.08 | 3.75 | 5.88 | 15.05 |
| gemm | 128 | 9.49 | 9.21 | 31.81 | 8.67 | 3.35 | 3.46 | 1.06 | 3.67 | 8.04 | 17.92 |
| gemm | 256 | 21.21 | 20.81 | 39.64 | 14.84 | 1.87 | 1.91 | 1.40 | 2.67 | 20.01 | 37.17 |
| gemm | 512 | 123 | 121 | 271 | 63.61 | 2.20 | 2.24 | 1.90 | 4.26 | 122 | 268 |
| gemm | 1024 | 524 | 398 | 2308 | 449 | 4.41 | 5.80 | 0.89 | 5.14 | 522 | 2301 |
| gemm | 2048 | 4099 | 3207 | 19173 | 3639 | 4.68 | 5.98 | 0.88 | 5.27 | 4096 | 19030 |
| gemm | 4096 | 31450 | 27630 | 169527 | 29273 | 5.39 | 6.14 | 0.94 | 5.79 | 31149 | 168671 |

#### Complex64

| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| axpy | 1000 | 7.69 | 7.37 | 10.68 | 2.05 | 1.39 | 1.45 | 3.59 | 5.21 | 3.82 | 3.83 |
| axpy | 10000 | 7.74 | 7.60 | 10.49 | 2.05 | 1.35 | 1.38 | 3.71 | 5.12 | 3.82 | 3.81 |
| axpy | 100000 | 7.63 | 7.59 | 10.81 | 4.10 | 1.42 | 1.42 | 1.85 | 2.64 | 6.03 | 6.10 |
| axpy | 1000000 | 28.83 | 28.86 | 28.80 | 20.47 | 1.00 | 1.00 | 1.41 | 1.41 | 27.91 | 27.99 |
| axpy | 10000000 | 608 | 608 | 607 | 606 | 1.00 | 1.00 | 1.00 | 1.00 | 607 | 606 |
| scal | 1000 | 7.45 | 7.00 | 10.73 | 2.05 | 1.44 | 1.53 | 3.41 | 5.23 | 3.82 | 3.81 |
| scal | 10000 | 7.44 | 7.28 | 10.52 | 2.05 | 1.41 | 1.45 | 3.55 | 5.13 | 3.81 | 3.81 |
| scal | 100000 | 7.34 | 7.29 | 10.86 | 4.10 | 1.48 | 1.49 | 1.78 | 2.65 | 5.86 | 5.85 |
| scal | 1000000 | 22.64 | 22.67 | 22.70 | 14.34 | 1.00 | 1.00 | 1.58 | 1.58 | 21.81 | 21.91 |
| scal | 10000000 | 417 | 417 | 417 | 414 | 1.00 | 1.00 | 1.01 | 1.01 | 416 | 416 |
| dot | 1000 | 15.21 | 14.20 | 242 | 6.15 | 15.89 | 17.02 | 2.31 | 39.34 | 9.29 | 231 |
| dot | 10000 | 15.21 | 14.89 | 2203 | 7.35 | 144.85 | 147.94 | 2.03 | 299.65 | 9.39 | 2192 |
| dot | 100000 | 15.09 | 14.81 | 21761 | 10.24 | 1441.94 | 1469.67 | 1.45 | 2125.35 | 11.17 | 21740 |
| dot | 1000000 | 35.09 | 20.60 | 229390 | 18.84 | 6537.01 | 11135.06 | 1.09 | 12177.17 | 33.53 | 229062 |
| dot | 10000000 | 407 | 386 | 2666103 | 385 | 6553.32 | 6905.54 | 1.00 | 6916.03 | 405 | 2665312 |
| sum | 1000 | 14.92 | 13.95 | 77.89 | 8.20 | 5.22 | 5.58 | 1.70 | 9.50 | 8.42 | 67.78 |
| sum | 10000 | 14.92 | 14.67 | 596 | 8.20 | 39.93 | 40.62 | 1.79 | 72.69 | 8.47 | 586 |
| sum | 100000 | 14.87 | 14.60 | 5780 | 8.20 | 388.81 | 396.00 | 1.78 | 705.17 | 9.72 | 5768 |
| sum | 1000000 | 15.00 | 15.05 | 57720 | 14.34 | 3846.93 | 3835.40 | 1.05 | 4025.06 | 13.52 | 57595 |
| sum | 10000000 | 199 | 199 | 721095 | 195 | 3627.15 | 3628.00 | 1.02 | 3689.08 | 197 | 720635 |
| gemv | 64 | 18.77 | 12.92 | 31.54 | 4.10 | 1.68 | 2.44 | 3.16 | 7.70 | 17.88 | 24.47 |
| gemv | 128 | 9.27 | 8.52 | 43.18 | 4.10 | 4.66 | 5.07 | 2.08 | 10.53 | 5.88 | 40.90 |
| gemv | 256 | 8.90 | 8.67 | 121 | 6.14 | 13.60 | 13.96 | 1.41 | 19.69 | 7.53 | 119 |
| gemv | 512 | 12.84 | 9.14 | 233 | 16.39 | 18.17 | 25.53 | 0.56 | 14.23 | 11.95 | 231 |
| gemv | 1024 | 33.11 | 19.06 | 464 | 16.39 | 14.01 | 24.32 | 1.16 | 28.28 | 32.21 | 461 |
| gemv | 2048 | 113 | 85.18 | 1017 | 86.03 | 9.01 | 11.94 | 0.99 | 11.82 | 112 | 1014 |
| gemv | 4096 | 418 | 322 | 2958 | 321 | 7.08 | 9.20 | 1.00 | 9.22 | 417 | 2393 |
| ger | 64 | 8.78 | 7.73 | 41.08 | 4.10 | 4.68 | 5.31 | 1.89 | 10.02 | 4.45 | 15.25 |
| ger | 128 | 8.36 | 8.01 | 41.40 | 4.10 | 4.95 | 5.17 | 1.96 | 10.11 | 4.53 | 15.29 |
| ger | 256 | 8.21 | 7.96 | 39.77 | 4.10 | 4.84 | 5.00 | 1.94 | 9.71 | 6.73 | 18.08 |
| ger | 512 | 14.55 | 14.60 | 39.81 | 6.14 | 2.74 | 2.73 | 2.38 | 6.48 | 13.75 | 28.05 |
| ger | 1024 | 47.43 | 47.58 | 70.11 | 16.38 | 1.48 | 1.47 | 2.91 | 4.28 | 46.52 | 67.27 |
| ger | 2048 | 178 | 179 | 408 | 175 | 2.28 | 2.27 | 1.02 | 2.32 | 178 | 405 |
| ger | 4096 | 700 | 703 | 2171 | 704 | 3.10 | 3.09 | 1.00 | 3.08 | 699 | 1614 |
| gemm | 64 | 32.91 | 16.72 | 39.70 | 55.28 | 1.21 | 2.37 | 0.30 | 0.72 | 31.72 | 37.25 |
| gemm | 128 | 61.58 | 30.82 | 67.37 | 107 | 1.09 | 2.19 | 0.29 | 0.63 | 60.35 | 65.07 |
| gemm | 256 | 442 | 195 | 448 | 213 | 1.01 | 2.30 | 0.91 | 2.10 | 441 | 445 |
| gemm | 512 | 3267 | 1400 | 3277 | 1418 | 1.00 | 2.34 | 0.99 | 2.31 | 3265 | 3274 |
| gemm | 1024 | 25519 | 10921 | 25693 | 12504 | 1.01 | 2.35 | 0.87 | 2.05 | 25514 | 25684 |
| gemm | 2048 | 203047 | 86781 | 203794 | 97911 | 1.00 | 2.35 | 0.89 | 2.08 | 203035 | 203782 |
| gemm | 4096 | 1624031 | 688878 | 1624673 | 781653 | 1.00 | 2.36 | 0.88 | 2.08 | 1623434 | 1623159 |


### Verdict per operation

"Parity" means within the run-to-run noise of this benchmark (about 2 %; 0.2 µs on the small calls).

### Float32, Float64 (`tensorRingOpsOfKernels`)

| operation | generated against hand-written | verdict |
|---|---|---|
| axpy | 1.5–1.7x slower up to 10^6 in Float32 and up to 10^5 in Float64 (12.5 against 7.5 µs: +5 µs of host work per call, the device times are equal), parity at 10^7 | **hand-written kept** |
| scal | 1.5x slower up to 10^5 (11.1 against 7.4 µs), parity at 10^7 | **hand-written kept** |
| dot | 2.4–2.8x slower up to 10^6 (36–39 against 14–15 µs: 3 launches and a copy against 2 launches), 1.04–1.08x at 10^7 | **hand-written kept** |
| sum | 2.4–2.7x slower up to 10^6 (35–37 against 14–15 µs), 1.41x at 10^7 in Float32 (38 against 27 µs), 1.06x in Float64 | **hand-written kept** |
| gemv | 3.1–4.7x slower up to 2048 in Float32 (39 against 8.7 µs: 4 launches against 1; Float64 3.1–3.4x up to 1024), 1.06–1.14x at 4096 | **hand-written kept** |
| ger | 4.0–4.2x slower up to 512 (33 against 8 µs: 3 launches against 1), 1.12x at 2048, parity at 4096 (Float32) | **hand-written kept** |
| gemm, Float32 | 5.3x slower at 64, 2.2x at 256, 1.1x at 1024, 0.82x at 2048 against the unfused hand-written kernel; against the hand-written kernel **with FMA** (the like-for-like comparison: the generated kernel fuses) 1.9x at 1024, 1.3x at 2048, 1.5x at 4096 | **hand-written kept** |
| gemm, Float64 | 16x slower at 64 (205 against 12 µs), 6.7x at 256, 1.8x at 512; from 1024 0.47x of the unfused hand-written kernel and 1.05–1.12x of the fused one | **hand-written kept** |

No operation is at parity at every size, so by the rule of the task (no regression per operation and size) **no
hand-written family is replaced**. The generated structures are complete, tested and lawful
(`deviceRingOps32/64`, `lawfulRounding_deviceRingOps32/64`), and a program switches to them with one line
(`attribute [local instance] NumLean.KernelLang.deviceRingOps32`).

### Complex32, Complex64 (`Cx.tensorRingOps`)

| operation | generated against hand-written | verdict |
|---|---|---|
| axpy, scal | 1.3–1.5x slower up to 10^5 (10.4–10.7 against 7.5–7.9 µs), parity where the device time dominates | hand-written kept |
| dot | **serial**: 62 µs at 10^3, 3.8 ms at 10^5, 0.77 s at 10^7 in Complex32 (3900x); Complex64: 0.24 ms at 10^3, 2.7 s at 10^7 (6500x) | hand-written kept |
| sum | **serial**: 46 µs at 10^3, 1.2 ms at 10^5, 0.24 s at 10^7 in Complex32 (2300x); Complex64: 0.72 s at 10^7 | hand-written kept |
| gemv | 3.4x at 64 (3 launches against 1), then a serial dot product per row: 12x at 512, 27x at 2048, 8.5x at 4096 (Complex32) | hand-written kept |
| ger | 5x slower up to 256 (4 launches against 1), 2.8–4.4x at 2048–4096 | hand-written kept |
| gemm | Complex32: 2.7x at 64, 4.4–5.4x from 1024 (one work item per entry, no blocking); Complex64: 1.0–1.2x of the unfused hand-written kernel at every size, 2.3x of the fused one | hand-written kept |

### Against cuBLAS

* **At the largest sizes (10^7 entries, order 4096) the hand-written kernels are cuBLAS** for axpy, scal, dot,
  gemv and ger: 0.93–1.06x in the four scalars (the complex gemv in Complex64 needs FMA for it: 1.30x without),
  except ger in Float32 (1.11x) and the sum in Float32 (1.46x of `asum`: 27 against 18 µs). The generated real
  kernels are 1.00–1.15x of cuBLAS there (sum in Float32: 2.07x), the generated complex reductions and products
  2.8x to 6 900x.
* **gemm**: the hand-written kernel with FMA is 1.13x of cuBLAS at 4096 in Float32 (4605 against 4096 µs) and
  **faster than cuBLAS in Float64** (175 ms against 196 ms at 4096, 0.90x; 0.83x at 1024) and in Complex64 (0.88x).
  The generated `gemmRegStd` is 1.7x of cuBLAS at 4096 in Float32 (6958 µs) and 0.94x in Float64 (183.5 ms).
  Without FMA the hand-written kernel needs twice the time in Float64 (two operations per term where the fused
  kernel has one).
* **Small sizes are the cost of a launch**: a cuBLAS call of a small operation costs 2.05 µs (4.1 µs for dot:
  two kernels), a hand-written call 7.4–7.7 µs (of which 3.7 µs is the shortest device time the NVIDIA OpenCL
  driver reports for a kernel, and about 4 µs is the enqueue on the host), a generated call 11–12.5 µs for one
  launch. OpenCL on this driver is 3.6x of cuBLAS for a small call, whatever the kernel.

### Causes of the gaps of the generated side

Measured with `lake exe ringBenchmark --micro` (200 000 repetitions on the host) and with the counters. The
numbers are for `Ops.axpyR` at rank 1, `n = 1000`, Float32, before and after what this driver now does.

| part of one generated launch | µs | where | state |
|---|---|---|---|
| a new `Kernel` object per launch (`StoreKernel.runInPlace` builds `toKernel`), found by the structural memo of the driver | 2.7 | NumLean: `Ops.axpyR`, `scalR`, `mulR`, `axpySelfR`, `gerR`, `scalAll`, `scatterR`, `scatterAddR` do not use the tables `X.built r` | open (request R1); measured by the side `built` of the benchmark: 12.4 → 10.6 µs |
| the decisions of the launch: `Kernel.deviceWidth` (the polynomial, 0.76 µs) and `Kernel.deviceAllIn` (the conditions, 1.6 µs) | 2.4 | this driver | **fixed**: kept per kernel and numbers of the launch (`decisionOf`): 14.5 → 12.4 µs |
| the normalised axes and the integer parameters (`axpyGrid`, `axpyInts`, `Env.ints`, `Env.toArgs`): `axpyInts` computes `Axes.normOf` again for every parameter | 0.85 | NumLean (`Ops/Axpy.lean`) | open (request R2) |
| the source text and the arguments of the launch (`prepare`) | 0.28 | this driver | |
| binding the arguments by role, the arrays of the launch, about 13 kernel arguments against 6 | about 1.5 | this driver | open: bind in C (see below) |

What is left after R1 and R2 would be about 9.5 µs against 7.6 µs for a single launch.

The launches of a call (the counters of one call of a method of `deviceRingOps32` on row-major operands, pinned
in `Tests/OpenCLTests/RingGenerated.lean`):

| method | launches of generated code | fills | allocations | hand-written |
|---|---|---|---|---|
| `tensorAxpy`, `tensorMul` | 1 | 0 | 0 | 1 launch |
| `tensorScal` | 1 | 0 | 1 (the placeholder operand that `Ops.scalR` builds by `Tensor.ofFn` at every call) | 1 launch |
| `tensorSum` | 2 (`sumLanesN8`, `sumLanes8`) | 1 (`zeros G`) | 3 (`zeros G`, the output of the second launch, the pending scalar) | 2 launches |
| `tensorDot` | 2 | 1 | 3 | 2 launches |
| `tensorGemvNew` | 3 (gather of `x`, `gemvLanesN8`, `scalAll`) | 1 (`zeros`) | 2 | 1 launch |
| `tensorGer` | 3 (gathers of `x` and `y`, `gerK`) | 0 | 2 | 1 launch |
| `tensorGemmNew` | 4 (gathers of `A` and `B`, `gemmRegStd`, `scalAll`) | 1 (`zeros`) | 3 | 1 launch |

So dot and sum are 3 launches and a device copy against 2 launches, gemv 4 against 1, gemm 5 against 1, each with
the host cost of a launch. The device time of a small call is 3.7 µs per launch. (The second launch of sum and
dot stores into a fresh output without a fill: the driver sees that the reduction over lanes stores the entry of
every group, `DevPlan.fresh`.)

**gemm in Float64 at small sizes** (205 µs at 64, 393 µs at 128, 764 µs at 256 on the device, where the Float32
times are 25, 32 and 44 µs): `gemmRegStd` is `gemmReg 16 16 2 2 4 4`, blocks of 128 x 128 with 16 x 16 work items
of 8 x 8 entries, for every size and scalar. Why `double` costs 8 to 17 times `float` in this kernel at small
sizes was not isolated here (the kernel is 0.47x of the unfused hand-written one from 1024 on, so it is not the
arithmetic). The hand-written side chooses the tile by the shape and the scalar (`c/numleanopencl_gemm.c`).

### Requests to NumLean (each measured above)

* **R1. Launch the kernels of `Ops/` by their built objects.** `Ops.axpyR`, `scalR`, `mulR`, `axpySelfR`, `gerR`,
  `scalAll`, `scatterR`, `scatterAddR` call `(X r).runInPlace …`/`.run …`; the tables `axpyN.built`,
  `scatterOpK.built`, `mulK.built`, `gerK.built`, `scalS.built`, `scatterK.built`, `scatterAddK.built` exist and
  only `Layout.gather`, `sliceT`, `placeT` and the complex operations use theirs. Write
  `(X r).runInPlaceWith (X.built r) rfl …` (definitionally the same). 2.7 µs per launch.
* **R2. Normalise the axes once per call.** `axpyInts xmap ymap` is `fun j => (… Axes.strides (axpyAxes xmap ymap) 0 …).getD j 0`
  and `Env.ints` calls it once per parameter; `(axpyGrid xmap ymap).dims.length` is computed again for the rank.
  Build the list of integers once. 0.85 µs per call at rank 1.
* **R3. Launch into fresh outputs where every entry is stored, and say so to the backend.**
  `tensorRingOpsOfKernels` builds `zeros _` for `sumR`, `dotR`, `gemvR`, `gemvNewR`, `gemmR`, `gemmNew`
  (an allocation and a fill launch each on a device; `zeros 1` is not even read by the compiled `sumPartials`),
  and `sumPartialsR`, `dotPartialsR`, `gemvRows`, `gemmNewFast`, `gemmPart` launch with `.run … zero`. Use
  `Kernel.runNew` there (as `sumPartialsNew` does). And give `KernelOps` a launch that carries the proof that the
  launch stores every location (the hypothesis of `Kernel.Lemmas.run_eq_runNew_of_covers`), so that a backend
  may leave the output uninitialised: today this driver can tell it only for per-element kernels
  (`DevPlan.fresh`) and fills the output of every other `runNew` (one fill launch: 3.7 µs on the device and the
  host cost of a launch).
* **R4. No gather of a contiguous operand.** `gemvRows` gathers `x`, `gerR` gathers `x` and `y`, `gemmNewFast`
  gathers `A` and `B` through their layouts, also when the layout is the identity: an allocation, a launch and a
  copy of the operand each (at 4096 x 4096 two copies of 64 MB before the product). Test the layout (offset 0,
  row-major strides, the size of the storage) and pass the tensor, or read the operand through layout parameters
  in the kernel (as `gemvLanesN8` reads `A`).
* **R5. `alpha` in the kernel.** `gemvNewR` and `gemmNewFast` scale the result by a second launch (`scalAll`): one
  more launch and one more pass over the output. Take `alpha` as a parameter of the lane kernel and of `gemmReg`.
* **R6. The tile of `gemmReg` by the problem and the scalar.** `gemmRegStd` is one shape for every size. Float32,
  device: 25 µs at 64 against 8.3; 44 against 21.7 at 256; 77 against 40 at 512. Float64: 202 against 11.4 at 64,
  764 against 114 at 256, 1506 against 820 at 512. At 4096 in Float32 it is 1.5x of the fused hand-written kernel
  (6958 against 4605 µs) and 1.7x of cuBLAS. The hand-written kernels to match are in `opencl/gemm.cl`
  (`gemm_tiled`, the register-blocked kernels printed by `c/numleanopencl_gemm.c`), with their choice of tile.
* **R7. Complex reductions in parallel** (next section).
* **R8. No placeholder operand in `Ops.scalR`.** `scalR` passes `(Tensor.ofFn (fun _ => 0) : R^[1])` to
  `scatterOp .scal`, which does not read it: on a device one allocation and one element pushed per call. Launch a
  kernel without the operand (as `scalS` is for one axis), or pass an empty tensor that is a constant
  (`Ops.cscalR` passes `Tensor.replicate 0`, a constant made once per process).

### The complex scalars: the serial reductions and the launch counts

Counters of one call on row-major operands (`Tests/OpenCLTests/KernelCx.lean` prints them):

| method | launches | allocations | what they are |
|---|---|---|---|
| `tensorAxpy`, `tensorScal`, `tensorMul` | 1 | 0 | `cupdN` in place on the flat real buffer (the same `cl_mem`, no copy) |
| `tensorSum` | 3 | 5 | gather, `csumK` (one work item), and the result read back as a `K` |
| `tensorDot` | 4 | 6 | two gathers, `cdotK` (one work item), the result read back |
| `tensorGemvNew` | 3 | 3 | two gathers, `cgemvK` (a work item per row) |
| `tensorGemv` | 4 | 3 | and the scatter into `y` |
| `tensorGer` | 4 | 3 | two gathers, `couterK`, the update of `A` |
| `tensorGemmNew` | 3 | 3 | two gathers, `cgemmK` (a work item per entry) |
| `tensorGemm` | 4 | 3 | and the scatter into `C` |

**The cost of the serial `cdotR` and `csumR`.** One work item folds the whole vector, so the time is linear in
`n` at the speed of one GPU thread: Complex32 dot 38–77 ns per entry (3.8 ms at 10^5, 0.77 s at
10^7) and Complex64 dot 0.23–0.27 µs per entry (2.7 s at 10^7); sum 12–24 ns (Complex32) and 58–72 ns
(Complex64) per entry. The hand-written reduction takes 15 µs up to 10^6 and 0.2–0.4 ms at 10^7: the generated
side is 4 times slower at 10^3 and 2 300 to 6 500 times slower at 10^7. `cgemvK` has the same loop per row
(27x at 2048), and `cgemmK` per entry, without blocking (5.4x at 4096 in Complex32). Besides, `cdotR` and
`csumR` return a `K`: the result is made from the one-element output by two device reads of its parts (`re`,
`im` of `Cx.ofPair`), not synchronised, but two more commands.

**Proposal** (for NumLean; this driver launches whatever the kernels are):

1. *Reductions over lanes for `real[2]`*: `csumLanesN8`, `cdotLanesN8` as `sumLanesN8`/`dotLanesN8` with a
   shared array of `real[2]` (the generator already has shared arrays, barriers and `real[2]` values; the halving
   tree is the same program on pairs). The result is not NumLean's sequential fold bit for bit, so
   `Cx.lawfulTensorRingOps` (`LawfulTensorRingOps`: equal to the `Vector` specification) cannot hold for them: the
   law to prove is `LawfulRoundingComplexTensorRingOps`, as `LawfulRoundingTensorRingOps` is proved for the real
   lanes (`Ring/Internal/RoundingReduce.lean`), and the device instance takes the lane reductions while the
   host instance keeps the sequential ones (two structures, as `Ops/Reduce.lean` and `Ops/ReduceChunk.lean` are
   for the reals).
2. `cgemvK` by lanes per row (`gemvLanesN8` on pairs) and `cgemmK` register-blocked (`gemmReg` on pairs), under
   the same rounding law.
3. Until then: the gathers of contiguous operands (R4) and a result that stays a one-element tensor.

The complex updates in place (`caxpyR`, `cscalR`, `cmulR`) are already one launch on the one buffer; their
remaining gap is the host cost of a generated launch (R1 does not apply: they use `cupdN.built`; R2 does).

## The maps and their reductions as launches (2026-12-16, NumLean d19a3fe3, Intel Iris Xe)

`Tensor.map`, `zipWith`, `mapSum`, `mapMax` are one launch of the kernel of `compile_map`; `mapSum` and `mapMax` are **one
work item** in the order of their laws, where they were trees and segments. `Float32`; "before" is the commit 9a5d610
(NumLean's `MapExpr` kernels), both sides in one sitting. An integrated GPU that also draws the desktop, load average 8
to 13 of 20 cores: the ratios of the reductions are safe, single rows of the maps move by a third.

**The reductions** (`openclBenchmark --family`, device µs per call, median; one run per side, 5 calls per trial at `10^6` and one
at `10^7` after, 200 and 20 before):

| operation | before, 4096 | after, 4096 | before, 10^6 | after, 10^6 | before, 10^7 | after, 10^7 |
|---|---:|---:|---:|---:|---:|---:|
| `maxEntry` | 123 | 1 722 | 402 | 523 324 | 3 460 | 5 655 064 |
| `logSumExp` | 173 | 4 112 | 476 | 1 400 187 | 4 784 | 16 438 429 |
| `softmax` | 86 | 4 100 | 689 | 1 419 502 | 6 602 | 17 275 961 |

**`softmax` costs 1.4 s at `10^6` entries, where it cost 0.7 ms** (about 2000 times), 48 times more at 4096. Per entry the one
work item takes 0.5 µs for the maximum and 0.9 µs for the sum of exponentials. `(x.map f).sum` in place of
`x.mapSum f`, `f v = exp (v - c)`: 50 against 52 809 µs at `10^5`. In these runs `logSumExp` now has the value of the host's fold.

A launch of seconds is also a hazard: with other programs drawing on the GPU the driver (i915) reset the context of the
benchmark, with either version ("GPU HANG" in the kernel log, `CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST` or
`CL_OUT_OF_RESOURCES` in the program), and once in a queue of reductions of `10^5` complex entries, 0.2 s each. The
benchmarks stop at `10^5` (complex: 4096) since.

**The maps** (`kernelBenchmark --maps`, in place, wall / device µs per call, the better of two runs per side):

| operation | before, generated | before, hand-written | after |
|---|---:|---:|---:|
| `v·0.5+1`, n = 4096 | 85 / 9.7 | 50 / 12.6 | 45 / 7.3 |
| a polynomial with a division, n = 4096 | 142 / 14.0 | 55 / 15.6 | 46 / 8.6 |
| `zip u·0.5+v`, n = 4096 | 78 / 12.3 | 45 / 18.1 | 41 / 8.6 |
| `v·0.5+1`, n = 10^7 | 1718 / 1487 | 1661 / 1548 | 1333 / 1236 |
| a polynomial with a division, n = 10^7 | 2349 / 2190 | 2170 / 2050 | 1838 / 1712 |
| `zip u·0.5+v`, n = 10^7 | 2914 / 2804 | 2799 / 2708 | 3026 / 2939 |

A map is no slower than before, and at 4096 entries its wall time is down to that of the hand-written kernel (one launch
through `launchOperands` in place of the launch of a tree). The second run after the change was cut short by such a reset,
after the rows above.

**`Complex32`** (the maps: four runs of one sitting at load 6 to 8, two per side, "after" with NumLean 1183feef by
`kernelBenchmark --complex`; wall / device µs per call, the better run per side):

| operation | before, generated | before, hand-written | after |
|---|---:|---:|---:|
| `a·z+c`, n = 4096 | 90 / 8.4 | 113 / 7.5 | 44 / 6.6 |
| `0.5/(z+2)`, n = 4096 | 82 / 11.0 | 94 / 11.2 | 60 / 7.5 |
| `zip (u+v)·a`, n = 4096 | 72 / 11.2 | 66 / 10.1 | 46 / 6.7 |
| `a·z+c`, n = 10^7 | 3976 / 2673 | 3234 / 2331 | 3193 / 2351 |
| `0.5/(z+2)`, n = 10^7 | 4003 / 2656 | 4004 / 2656 | 3409 / 2425 |
| `zip (u+v)·a`, n = 10^7 | 5668 / 3929 | 6512 / 4282 | 4955 / 3588 |
| `mapMax cabs`, n = 4096 | 272 / 55 | 41 / 20 | 7 198 / 7 134 |
| `mapSum \|z\|²`, n = 4096 | 153 / 48 | 52 / 21 | 1 492 / 1 471 |
| `mapMax cabs`, n = 10^6, after: 10^5 | 1056 / 851 | 490 / 454 | 225 688 / 225 536 |
| `mapSum \|z\|²`, n = 10^6, after: 10^5 | 494 / 361 | 192 / 159 | 43 646 / 43 574 |

The last two rows compare **ten times fewer entries after** than before; their "after" is one run of the earlier sitting.
The complex reductions lose as much as the real ones: 2.3 µs per entry for the maximum of absolute values, 0.4 µs for
the sum of squares. The complex maps are no slower.
