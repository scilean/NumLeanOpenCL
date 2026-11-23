# Findings: PoCL on the Ryzen 9 9950X3D (a CPU as an OpenCL device, 32 compute units)

Collected 2026-11-23 with NumLeanOpenCL `5088965` (NumLean `247b9bed`) by
`NUMLEAN_OPENCL_DEVICE="Portable Computing" CUDA_HOME=<none> Benchmarks/Tuning/collect.sh`; the tuner and
`info.md` print the device: `Portable Computing Language / cpu-skylake-avx512-AMD Ryzen 9 9950X3D 16-Core
Processor` (PoCL compiles for `skylake-avx512` on this Zen 5). The same machine as the RTX 5070 Ti run (that GPU was
idle; the `nvidia-smi` line of `info.md` is printed by `collect.sh` whatever the device and says nothing about this
run). cuBLAS was not measured on purpose (`CUDA_HOME` pointed nowhere): it would have measured the RTX. The load
average at the end, 32, is PoCL itself, which runs a kernel on all 32 hardware threads; the machine was otherwise
idle. The collection took about two hours, most of it `gemm` at `2048` and `4096` (the hand-written complex
product takes 4-14 s a call). This run is what made `collect.sh` take a time budget (README, "The time budget");
it is a complete run, made before the budget existed: with the default budget a run on this device would cut the
largest products (the `Complex32`/`Complex64` generated `gemm` at `4096`, predicted 13 s a call) and mark them.

The default tables were measured on the RTX 5070 Ti, a device of another kind, so this is the first run where the
tuner moves many entries.

## What tuning changes, per operation

| scalar | op | sizes | tuned / gen | entries (default -> tuned) |
|---|---|---|---:|---|
| `Float64` | gemm | `512 ... 4096` | **0.47-0.68** (`1024`: 69.9 -> 33.0 ms) | `gemmMinGroups` `4096` -> `32`, `gemmMaxTile` `32` -> `64`: tiles of `64` (the default: `16` below `4096` groups of `32`) |
| `Float32` | gemm | `1024 ... 4096` | 0.90-0.95 (`2048`: 222 -> 200 ms) | `gemmMinGroups` `64` -> `32`, `gemmMaxTile` `128` -> `64` |
| `Complex32` | gemm | `512 ... 4096` | **0.62-0.69** (`1024`: 221 -> 143 ms) | `cxRegB` `1` -> `0`: tiles, not the register-blocked product (the tuner: 1.2-4.1 times faster at every size) |
| `Complex64` | dot, sum | `10^4` | **0.39-0.43** (95 -> 37-41 us) | `reduceOne` `4096` -> `65536`: one group (32 us) instead of two launches (95 us) |
| all | gemv | `64 ... 4096` rows | 0.81-0.95 | `gemvLg`, `gemvLgSmall` `5`-`8` -> `4`-`5`: 16-32 lanes per row instead of 64-256 |
| `Float64`, `Complex64` | dot, sum | `10^6`, `10^7` | 0.87-0.94 in some rows | `reducePer` |

`axpy`, `scal`, `ger` (no entry) move by 0.97-1.05, except `ger` at `4096` (`Complex32` 1.12, `Complex64` 1.07,
`Float64` 0.93): the noise of this device at long calls.

Where the tuned table is slower:

* `Float32` dot at `10^4`, `10^5` (1.13, 1.19) and sum at `10^6` (1.15): `reduceOne` `131072` puts `10^5` in one
  group. The tuner's grid of powers of two measured one group faster at `65536` (80 against 95 us) and slower at
  `131072` (136 against 94); the crossing is near `85000`, and the threshold of least loss on the grid is
  `131072`, which costs 1.19 at `10^5`. A finer grid near the crossing (or the midpoint of the two grid points)
  would fix it.
* `Complex32` gemm at `256`: 1.19 (2135 -> 2550 us), though the tuner measured tiles 2.3 times faster than the
  register-blocked product there. Noise of a device that shares the machine with its own host thread.

## Against the hand-written kernels

* **Every call costs at least 30-45 us on PoCL** (RTX 5070 Ti: 7-9 us): the vector operations are flat from `10^3`
  to `10^5` entries. The hand-written `dot` and `sum` cost 94 us at every size up to `10^5` (two launches with many
  groups); the generated ones 32 us (0.34 of the hand-written).
* **Kernel problems** (`summary.md`): the generated **complex `gemm`** is 2.3-2.6 times the hand-written one for
  `Complex32` and 3.4-3.7 times for `Complex64` at every size from `64` to `4096`, with the tuned table (`Complex64`
  4096: 13.5 s against 4.0 s). The tuned entries do not reach `Complex64` (its default already runs tiles); the
  complex tile is slow on a CPU, the register-blocked one slower. The real `gemm` is 1.8-2.5 times the hand-written
  one at `64 ... 256`, level from `1024` (`Float32`) and 1.1-1.2 behind (`Float64`). `gemv` at `64` rows: 1.8-1.9
  times (55-62 against 31-32 us).

## For the tuner

* The thresholds are chosen on a grid of powers of two; where one choice wins below the crossing and the other
  above, the benchmark sizes between grid points can lose up to the ratio at the neighbouring grid point (above).
* A CPU device makes the default tables (from a GPU with 70 compute units) far from right for `gemm`; the tuner
  finds that, and it is the main gain here.
