# Tuning data: the OpenCL tuner on many devices

NumLean's kernels make their device choices by a table (`DeviceTune`, NumLean's `Kernel/DeviceTune.lean`): the
work-groups of a reduction, the lanes of a row of a matrix-vector product, the tile of a real matrix product, the
register-blocked complex product. The default table holds the constants measured on an RTX 5070 Ti. The backend
`opencl` reads a table per device (`NumLeanOpenCL/Kernel/Tuning.lean`); `lake exe tuneOpenCL` measures the device
and writes its file; a build with `NUMLEAN_TUNING=native` (or `NUMLEAN_TUNING_OPENCL=native`) bakes it in (the tables
are fixed when NumLeanOpenCL is built, `NumLeanOpenCL/Kernel/Tuning/Built.lean`). This
folder collects, per device, the table, the measurements of the tuner and the benchmark of the tensor algebra with
the default and the tuned tables, against the hand-written kernels of this library (and cuBLAS where its harness
builds), so that

1. the **tuner** can be judged and improved on data from many devices, and
2. the **kernels** can be judged on many devices: where the generated kernels are far from the hand-written ones
   or from cuBLAS whatever the table, and what a kernel would need as a parameter so that a table can fit it.

The same for the host (CPUs) is NumLean's `Benchmarks/Tuning/`.

## Contributing a device

On an idle machine, on mains power, from the root of the repository:

```sh
Benchmarks/Tuning/collect.sh            # about 40 minutes; NUMLEAN_OPENCL_DEVICE=<substring> for another device
```

It writes `Benchmarks/Tuning/devices/<platform / device>/` (the name is the device as the tuner finds it). Commit
that folder. Nothing is written into your cache (`~/.cache/numlean`); to use the table yourself copy `tuning-v1.txt`
to `~/.cache/numlean/opencl/<the same name>/tuning-v1.txt` and build with `NUMLEAN_TUNING_OPENCL=native`, or build
with `NUMLEAN_TUNING_OPENCL` set to the file.

`--quick` makes a short run to try the script (fewer sizes and trials): not data to commit. cuBLAS is measured
when `Benchmarks/cublas/build.sh` builds (a CUDA toolkit with cuBLAS).

**Laptops** (a GPU with a variable clock: Max-Q, dynamic boost): run on mains power, and close what draws on the
GPU (a browser, a compositor that renders on the discrete GPU). `info.md` records the clocks and the power limit
`nvidia-smi` reports and the load of the host.

## The files of a device

| file | what |
|---|---|
| `info.md` | the device as the runtime reports it (compute units, local memory, fp64, …), `nvidia-smi`, host, commits, load |
| `tuning-v1.txt` | the table the tuner wrote |
| `tune-raw.txt` | every measurement of the tuner: `prec what shape variant µs` |
| `table-default.txt` | `ringBenchmark --sides gen,hand` with the default tables: the generated kernels (`gen`) and the hand-written ones (`hand`) |
| `table-tuned.txt` | `ringBenchmark --sides gen` with the tuned tables (written as `tuned`) |
| `table-cublas.txt` | `Benchmarks/cublas/cublas_bench`, when it builds |
| `summary.md` | `compare.py`: the sections below |

The lines of the tables are `RESULT <scalar> <op> <size> <side> <wall µs> <device µs> <checksum>`
(`Benchmarks/RingBenchmark.lean` says what is measured).

## Reading `summary.md`

* **The tuned table against the default one**: the entries the tuner changed.
* **Per scalar**: every operation and size, the wall time of the generated kernels with the default table (`gen`),
  with the tuned one (`tuned`) and of the hand-written kernels (`hand`); `tuned / gen` below `1` is what the tuning
  gained, `tuned / hand` is the gap that remains.
* **What the tuning did**: the geometric mean of `tuned / gen` per scalar and operation.
* **Kernel problems**: rows where the tuned generated kernels are more than 1.5 times the faster of the
  hand-written kernels and cuBLAS at calls of more than 50 µs: what no table fixes.

## The tuner (`Tools/TuneOpenCL.lean`)

For each scalar the device has (`Float64`, `Complex64` only with `fp64`), the methods of the library's structures
(`tensorRingOpsOfKernels tune`, `Cx.tensorRingOpsLanes tune`) with each choice forced by a table:

| entry | measured | rule |
|---|---|---|
| `reduceOne` | `tensorDot` of `2^10 … 2^22` entries, one group and several | the threshold of least loss |
| `reducePer` | `tensorDot` from `2^16` entries, a group per `2^11 … 2^15` entries | the value of least loss |
| `gemvRows`, `gemvLgSmall`, `gemvLg` | `tensorGemvNew`, square `64 … 4096` and `256 x 16384`, `16384 x 256`, `2^4 … 2^8` lanes per row | the threshold and the two numbers of lanes of least loss |
| `gemmMinGroups`, `gemmMaxTile` | `tensorGemmNew`, square `64 … 2048` (`Float64` `… 1024`), each tile `128`, `64`, `32`, `16` | the rule (the largest tile up to `gemmMaxTile` with at least `gemmMinGroups` groups) of least loss |
| `cxRegB`, `cxMinGroups` | the complex `tensorGemmNew`, square `64 … 1024` (`Complex64` `… 512`), register-blocked and tiles | of least loss |

The loss of a choice is the sum over the measured shapes of `log (time chosen / time of the fastest)`; the default is
kept unless another value is better by `1 %` per measured shape on average (with `0.1 %` in total, the first run on
the RTX 2070 Max-Q moved `reducePer` by noise at the benchmark sizes). The times are wall times per call (the host
cost of a launch is part
of the choice between one launch and two). `reduceMin`, `reduceMax` are not measured (they keep the default).

**Every table is lawful**: NumLean proves the operations for every `DeviceTune`. A table changes the order of the
sums of the reductions and the matrix-vector products (the bits, within the rounding bounds), fixed for a run as a
compiler flag is; `OpenCL.Tuning.current` is read once when a program starts.
