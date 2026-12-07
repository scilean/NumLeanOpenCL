# The hand-written kernels: measurements, 2026-10-23 to 2026-11-19

Measurements of the hand-written kernels (`docs/design/hand-written.md`) while they were the instances of the
library, until 2026-11-22. They are kept as the record of what the hand-written reference reaches; the measurements
of the generated kernels against them are `device.md`. `lake exe openclBenchmark` (`Benchmarks/OpenCLBenchmark.lean`)
times operations on `(CL Float32)^[…]` against NumLean's `Float32^[…]` on the host (single-threaded Lean loops at
the time). GPU wall time includes a final readback; device time comes from the profiling events. Every table is
one run.

## Intel Iris Xe (Intel Core i7-1280P, OpenCL 3.0 NEO), 2026-10-23

Speedup = host time / GPU wall time.

| row | speedup |
|---|---|
| axpy `n = 10⁶` / `10⁷` | 12× / 5× |
| dot `n = 10⁶` / `10⁷` | 6× / 9× |
| gemv `1000²` / `3162²` | 7× / 19× |
| gemm `256³` / `1024³` / `2048³` | 76× / 439× / 420× |
| maxEntry `n = 10⁶` / `10⁷` (the library's own kernel, removed 2026-11-19) | 25× / 15× |
| logSumExp `n = 10⁶` / `10⁷` (removed) | 15× / 40× |
| softmax `n = 10⁶` / `10⁷` (removed) | 45× / 46× |
| axpy, dot, gemv at `n = 4096` | 0.13×, 0.02×, 0.02× (launch and readback bound) |

GEMM sustained about 150 GFLOP/s on the device (tile 16, no register blocking).

## NVIDIA GeForce RTX 5070 Ti (OpenCL 3.0 CUDA, host AMD Ryzen 9 9950X3D), 2026-11-06

GPU wall / device µs per repetition, before → after the tuning of the runtime and kernels for this GPU (the unrolled
layout split, the register-blocked GEMM, the buffer pool, staged uploads):

| row | before (wall / device) | after (wall / device) | speedup host / GPU wall |
|---|---|---|---|
| axpy `n = 10⁶` / `10⁷` | 74 / 72, 1252 / 1043 | 14 / 7.4, 433 / 213 | 28× / 8× |
| dot `n = 4096` / `10⁶` / `10⁷` | 171 / 8, 360 / 11, 715 / 109 | 15 / 7, 24 / 17, 222 / 165 | 0.09× / 15× / 17× |
| gemv `1000²` / `3162²` | 85 / 23, 607 / 62 | 24 / 17, 89 / 25 | 14× / 40× |
| gemm `1024³` / `2048³` (device GFLOP/s) | 2486, 1623 | 9285, 11578 | 10600× / 19500× |
| logSumExp `n = 10⁶` / `10⁷` (removed) | 772 / 26, 1497 / 77 | 53 / 32, 135 / 75 | 84× / 324× |
| softmax `n = 10⁶` / `10⁷` (removed) | 935 / 87, 3226 / 722 | 49 / 29, 404 / 178 | 141× / 168× |
| axpy / dot `Float64` `n = 10⁷` | — | 783 / 431, 321 / 261 | 7× / 14× |
| gemv wide `1×10⁷` / `64×10⁶` | device ≈ 2000 / ≈ 3700 | 129 / 122, 597 / 534 | 29× / 40× |
| gemv `Float64` `3162²`, gemm `Float64` `1024³` | — | 228 / 168, 204 GFLOP/s | 20×, 470× |

A host sync (a blocking read) cost about 100 µs on this system, so tiny operations followed by a readback stay
latency bound. The first use of a fresh device buffer cost 90–240 µs, hence the buffer pool.

## NVIDIA GeForce RTX 5070 Ti, 2026-11-19: the ceilings and the matrix product

Ceilings (70 compute units, sustained 2860 MHz under load): device copy 775 GB/s (`Benchmarks/bandwidth_probe.c`,
400 MB; read-only streams reach about 830 GB/s); `Float32` 24.7 TFLOP/s with a separate multiply and add and
48.1 TFLOP/s fused (`Benchmarks/gemm/peak.cl`). `lake exe openclBenchmark --sol` measures at `10⁸` `Float32`
entries, past the 48 MB L2 cache.

* The sum tree with a group count that grows with the length: `tensorSum` at 95 % of the copy bandwidth, the sum
  of a map at 99 %; 64 groups had left the device latency bound.
* `vecMatMul` (column-major gemv): 208 → 815 GB/s at `10⁴ × 10⁴`.
* `Float32` GEMM, device TFLOP/s, exact / with `fma`: `2048³` 18.6 / 31.5, `4096³` 19.8 / 32.9 (`gemm_rc`, aligned
  unit-stride operands); `2047³` 17.4 / 25.9 and `4095³` 18.3 / 26.8 (`gemm_rg`, any shape; 13.0 / 14.8 and 13.1 /
  15.1 before it). cuBLAS SGEMM in strict FP32 on the same card: 35.7 TFLOP/s at `4096³`. Same bits as NumLean's
  sequential fold.
* A profile of `gemm_rc` with `fma` at `4096³` (Nsight Compute): issue slots busy 79 %, fused multiply-adds 87 % of
  the instructions, so about 69 % of the fused peak, as measured; neither the tile shape nor a register cap moved
  it.

## NVIDIA GeForce RTX 5070 Ti, 2026-11-19: the library's maximum and softmax against NumLean's

Device µs, median, a load of about 2.5 from another process on the machine. The library's kernels against NumLean's
functions on the kernel maps, before the former were removed: `maxEntry` `10⁶` / `10⁷` 16.3 / 23.9 against 16.5 /
24.1; `logSumExp` 39.8 / 66.5 against 40.2 / 66.1; `softmax` 46.4 / 172.8 against 52.4 / 212.2.
