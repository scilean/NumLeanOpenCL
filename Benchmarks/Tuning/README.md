# Tuning data: the OpenCL tuner on many devices

NumLean's kernels make their device choices by a table (`DeviceTune`, NumLean's `Kernel/Ops/DeviceTune.lean`): the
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
Benchmarks/Tuning/collect.sh            # at most 15 minutes; NUMLEAN_OPENCL_DEVICE=<substring> for another device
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

## The time budget

A collection takes at most its budget, builds included: 900 s by default, `--budget=SECONDS` or
`NUMLEAN_COLLECT_BUDGET=SECONDS` (a full run on PoCL, a CPU as the device, took two hours before the budget). On a
fast GPU nothing is cut; on a slow device the largest sizes are, and the tables say which:

* **A cap on one call** (`NUMLEAN_COLLECT_MAX_CALL_MS`, default the budget / 150: 6 s for 900 s). A series (scalar,
  side, operation) stops growing at the first size whose call the last measured size predicts longer than the cap,
  by its time per unit of work (entries; `n ^ 2`; `n ^ 3`) (`ringBenchmark --max-call-ms`); a cut row makes no
  tensors. The tuner gets a quarter of the cap (`NUMLEAN_TUNE_MAX_CALL_MS`): a call above it is timed once, its
  `gemv` shapes and `gemm` sizes stop the same way, and the rules run over the measured shapes.
* **Fewer repetitions for slow calls**: a call of more than 0.3 s is timed by two single calls, of more than 3 s by
  one.
* **A share per operation**: after the builds and the tuner, each of the 7 operations gets an equal share of what is
  left (a fifteenth of the budget is kept for cuBLAS when it runs), two thirds for the pass with the default tables
  (two sides) and the rest for the tuned one (`ringBenchmark --deadline-s`); at least 5 s per operation. cuBLAS runs
  only when the device is an NVIDIA one (it measures the NVIDIA GPU whatever the device), under `timeout` with what
  is left (the rows it printed are kept).

A row that is cut is the line `SKIPPED <scalar> <op> <size> <side> <reason>` (`call-cap(predicted-…ms>…ms)` or
`budget`); `summary.md` shows it as `cut` and lists every cut row in its last section, so the tables of all devices
have the same rows. `info.md` records the budget, the cap, the time taken and the number of rows cut. The data of
the devices collected before the budget (2026-11-23) are complete runs.

## The files of a device

| file | what |
|---|---|
| `info.md` | the device as the runtime reports it (compute units, local memory, fp64, …), `nvidia-smi`, host, commits, load |
| `tuning-v1.txt` | the table the tuner wrote |
| `tune-raw.txt` | every measurement of the tuner: `prec what shape variant µs` |
| `table-default.txt` | `ringBenchmark --sides gen,hand` with the default tables: the generated kernels (`gen`) and the hand-written ones (`hand`); `SKIPPED` lines for the rows the budget cut |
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
