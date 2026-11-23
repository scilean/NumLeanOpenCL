# Findings: NVIDIA GeForce RTX 5070 Ti (desktop, 70 compute units, Blackwell)

Collected 2026-11-23 with NumLeanOpenCL `5088965` (NumLean `247b9bed`), host Ryzen 9 9950X3D, idle desktop (load
average under 1.2), driver 580.196.07, `NUMLEAN_OPENCL_DEVICE="RTX 5070"` (the tuner and `info.md` print the
device: `NVIDIA CUDA / NVIDIA GeForce RTX 5070 Ti`). cuBLAS was measured (CUDA 13.0). The `power:` field of
`info.md` is empty: a desktop has no `/sys/class/power_supply/A*`.

**This is the device the default tables were measured on** (`DeviceTune.f32` ..., `NumLeanOpenCL/Kernel/Tuning.lean`),
so this run checks the tuner against them rather than tuning a new device.

## The tuner reproduces the defaults; what it changed is noise

The tuner kept every `gemm` entry and the register-blocked complex product (`gemmMinGroups`, `gemmMaxTile`,
`cxRegB`, `cxMinGroups` all equal to the default) and changed eight reduction and `gemv` entries:

| scalar | entry | default | tuned | effect in the benchmark (`tuned / gen`) |
|---|---|---:|---:|---|
| `f32` | `reducePer` | 8192 | 4096 | `dot`, `sum` 0.97-1.00 |
| `f64` | `reduceOne` | 32768 | 16384 | none at the benchmark sizes (`10^3`, `10^4`: one group either way) |
| `f64` | `reducePer` | 8192 | 16384 | `dot`, `sum` 0.98-1.00 |
| `c32` | `gemvRows`, `gemvLg` | 512, 6 | 1024, 5 | `gemv` 0.98-1.00, `2048` rows 0.94 |
| `c64` | `reducePer` | 8192 | 32768 | `sum` `10^6` 0.90, `dot` `10^6` 0.94, `dot` `10^7` **1.06** |
| `c64` | `gemvRows`, `gemvLgSmall` | 512, 8 | 4096, 6 | `gemv` `512` rows **1.14** (12.6 -> 14.4 us), `1024` 1.05, `2048` 0.97 |

The geometric mean of `tuned / gen` is 0.98-1.01 for every scalar and operation except `Float32 scal` (1.05: one
row, `n = 1000`, 7.3 -> 8.9 us, an operation that reads no entry of the table: noise). No change is outside the
noise in a direction that holds across sizes, so the defaults should stay as they are.

Why the tuner moved entries at all:

* **The wall times are quantized in steps of about 2.05 us** (the tuner's `tune-raw.txt`, `ringBenchmark` and the
  cuBLAS harness alike: 2.05, 4.10, 6.15, 8.19, 10.25 us ...; the clock of the wait for the device, not of the
  kernels). Below about 20 us most variants tie exactly, and one step at one shape decides.
* `f32 reducePer` moved on one outlier: at `2^22` entries every value measured 14.35 us except `8192` (the
  default), 15.98. With seven shapes that one sample is more than the `1 %` per shape margin. Measuring each shape
  twice and keeping the better time (the RTX 2070 Max-Q findings suggest the same) would have kept the default.
* `c64 gemv`: the tuner measured `2^6` lanes at `512 x 512` as fast as `2^5` (12.3 us) and `2^8` slower (18.5),
  yet the benchmark ran the tuned table slower at 512 rows (14.4 against 12.6). The tuner's `gemvRows` threshold
  and the benchmark's split between the two `gemv` paths disagree there; small either way.
* `c64 gemv` with `2^7` lanes per row takes 42-43 us at every square size up to `1024` (other lane counts: 6-35
  us): a slow variant of the complex kernel, never chosen, worth a look.

## Against the hand-written kernels and cuBLAS

* Real `gemm`: the generated kernels are 1.6-2.3 times faster than the hand-written ones everywhere and level with
  cuBLAS for `Float32` (1.01-1.13 from `512` on; 1.28-1.35 below, the cost of a launch), and **faster than cuBLAS
  for `Float64`** (0.83-0.92 from `512` on; 0.38-0.45 at `64`/`128`, where cuBLAS takes 18-33 us). The same for the
  complex products: `Complex64` 0.87-0.99 of cuBLAS, `Complex32` 0.81-0.91 from `1024` on.
* Calls under 10 us: every vector operation is 7-9 us against 2.05 us for cuBLAS (3.5-4.4 times): the host cost of
  a launch through OpenCL (and the 2.05 us quantum), not the kernels; from `10^6` entries on all three are equal.
  `dot`, `sum` at `10^5`-`10^6`: about 15 us against 6-14 (two launches).
* The complex `axpy`, `scal`, `gemv` below `10^5` entries are 1.15-1.4 times the hand-written kernels (9 against
  7.6 us; `gemv` 11.8 against 8.6): the cost of the complex launch, as on the RTX 2070 Max-Q.
* **Kernel problems** (`summary.md`): one row, `Complex64 ger` at `1024`: 53 us against 16 for cuBLAS (3.3x; the
  hand-written kernel is the same 53 us); `512`: 16.4 against 6.1 (2.7x). At `4096` all three are equal (memory).
  `Complex64 gemv` from `1024` rows: 1.4-2.3 times cuBLAS.

## For the tuner

* Measure each shape twice, interleaved, and keep the better time per variant: the 2.05 us quantum makes ties and
  single-step outliers common.
* `ringBenchmark` could add a size between `10^6` and `10^7` (where `reducePer` matters), as the RTX 2070 Max-Q
  findings say.
