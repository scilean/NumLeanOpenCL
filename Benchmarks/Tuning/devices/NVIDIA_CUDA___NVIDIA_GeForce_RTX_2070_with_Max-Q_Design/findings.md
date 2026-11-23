# Findings: NVIDIA GeForce RTX 2070 with Max-Q Design (laptop, 36 compute units, Turing)

Collected 2026-11-23 with NumLeanOpenCL `771a0fb` (NumLean `5811f327`), host i7-9750H, mains power. Two full runs of
`collect.sh` were made: one with the first rule of the tuner (a margin of `0.1 %` in total; kept outside the
repository) and this one (`1 %` per measured shape). The default tables are the constants measured on the RTX 5070 Ti
(70 compute units).

## The defaults of the RTX 5070 Ti transfer well

Most entries the tuner changed move the benchmark by less than the noise of this device. The operations that read no
entry of the table (`axpy`, `scal`, `ger`) move by `0.95–1.07` between the default and the tuned run: that is the
noise floor of a laptop GPU whose clock follows its temperature (the same call measured `14.3` and `10.2` ms in two
runs of the tuner a few minutes apart). Rows within it are not findings.

## What the tuning gains (in both runs)

| scalar | op | size | default µs | tuned µs | entry |
|---|---|---|---:|---:|---|
| `Float32` | gemm | `128` | 16.1 | 11.4 | `gemmMinGroups` `64` → `8`: tiles of `32`/`64` where the default keeps `16` |
| `Float32` | gemm | `256` | 32.6 | 22.1 | the same |
| `Float64` | gemm | `1024` | 10839 | 9641 | `gemmMinGroups` `4096` → `512`, `gemmMaxTile` `32` → `128`: tiles of `32` from `512` groups (the default: `16` below `4096` groups of `32`) |
| `Float64` | gemm | `4096` | 593257 | 574385 | the same (3 %) |

With 36 compute units a launch is full with fewer groups than on the RTX 5070 Ti, so larger tiles pay earlier: the
thresholds in groups are the device parameter, as the rules of `DeviceTune` assumed.

`reducePer` `8192` → `2048` (more groups for the same entries) is 3–4 % faster for `Float32` dot at `2–4 · 10^6`
entries in the measurements of the tuner (`tune-raw.txt`), a range between the sizes of the benchmark (`10^6`,
`10^7`, where the number of groups is the same or capped at `1024` either way).

## Entries that are noise

The lanes of `gemv` (`gemvLgSmall`, `gemvLg`, `gemvRows`) changed in both runs, but the benchmark rows are within
`±4 %` (the first run `0.93–0.96` below `512` rows, this one `0.99–1.04`). The complex entries (`c64 gemvRows`,
`c64 reducePer`, `c32 cxMinGroups`) differ between the two runs of the tuner. `Float64` gemm at `64`: `1.77` here,
`1.18` in the first run, with the same tile under both tables (`16`): the device clock at the start of a process,
not the table.

## The generated kernels against the hand-written ones

No row is flagged: the generated kernels are as fast as the hand-written ones or faster at every call of more than
`50` µs (real gemm `0.4–0.6×` of the hand-written time). Below that, the complex `gemv` of `Complex32` at
`128–512` rows takes `22` µs against `12` (two launches and the host cost of a complex launch), the gap the RTX
5070 Ti data also shows (`ai/notes/kernel_benchmarks.md`).

## For the tuner

* A margin per measured shape was needed: with `0.1 %` in total, noise alone moved `reducePer` and `cxMinGroups`.
  The remaining noise (entries that differ between runs) suggests measuring each shape twice, interleaved, and
  taking the better of the two runs per variant.
* The benchmark sizes do not sample the range where `reducePer` matters (`2–8 · 10^6`): `ringBenchmark` could add
  `3 · 10^6`.
* cuBLAS was not measured (no CUDA toolkit on this machine).
