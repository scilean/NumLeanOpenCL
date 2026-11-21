# The tensor algebra on the device: generated kernels, hand-written kernels, cuBLAS (2026-11-21)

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

## How to reproduce

```
lake exe ringBenchmark > ring.txt
NUMLEAN_OPENCL_FMA=1 lake exe ringBenchmark --sides hand | sed 's/ hand / handfma /' > ring_fma.txt
Benchmarks/cublas/build.sh && Benchmarks/cublas/cublas_bench > cublas.txt
python3 Benchmarks/ring_table.py ring.txt ring_fma.txt cublas.txt
```

The raw lines of the run below are in `Benchmarks/results/`. `lake exe ringBenchmark --micro` prints the host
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

## Tables

### Float32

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

### Float64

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

### Complex32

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

### Complex64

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


## Verdict per operation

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

## Against cuBLAS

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

## Causes of the gaps of the generated side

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

## Requests to NumLean (each measured above)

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

## The complex scalars: the serial reductions and the launch counts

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
