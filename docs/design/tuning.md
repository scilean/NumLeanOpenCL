# Tuning of the device kernels

NumLean's kernels make their device choices by a table, `NumLean.KernelLang.DeviceTune` (NumLean's
`Kernel/Ops/DeviceTune.lean`): the work-groups of a reduction, the lanes of a row of a matrix-vector product, the
tile of a matrix product, and whether a complex product is register-blocked. This library gives the backend
`opencl` its tables (`NumLeanOpenCL/Kernel/Tuning.lean`, `Kernel/Tuning/Built.lean`) in the format of NumLean's
`Kernel/TuningFiles.lean`.

## Decisions

* **The tables are fixed when NumLeanOpenCL is built.** They are a literal map from devices to tables, written into
  `Kernel/Tuning/Built.lean` by an elaborator from the file `.lake/numlean-tuning/opencl.txt`, which the lakefile
  (target `numleanTuningOpenCL`) writes from the setting. A run uses the entry of the device it selects. No program
  reads the setting. The reason is NumLean's: a table read when a program starts allows a proof of `False` by
  `native_decide` from two modules elaborated under two settings.
* **The table of a run is a function of the build and of the device.** The C runtime selects the device once per
  process, and the same selection is the device that runs and the device whose entry is used. Two processes on two
  devices may compute different bits; a `native_decide` that launches device kernels is a claim about the device of
  the process that elaborates it, as every run on a device is.
* **Every table is lawful.** NumLean proves the operations for every `DeviceTune`, so a table changes the order of
  the sums and the tiles of the products (the last bits, within the rounding bounds), never more.
* **The default tables** are the constants measured on an NVIDIA RTX 5070 Ti. With the default build the table
  does not depend on the device, and OpenCL is not touched to choose it.

## The setting

Lake reads `NUMLEAN_TUNING_OPENCL`, else `NUMLEAN_TUNING`, at every `lake build`, also when NumLeanOpenCL is built
as a dependency:

| value | tables |
|---|---|
| unset, empty or `default` | the default tables for every device |
| `native` | every `<cache>/opencl/<device>/tuning-v1.txt` of the user's cache (`$XDG_CACHE_HOME/numlean`, else `~/.cache/numlean`), keyed by the directory name |
| a directory `<dir>` | the same below `<dir>/opencl/` |
| a file | that table for every device |

A new setting rebuilds the module of the tables and everything that imports it; a build without the variable goes
back to the defaults. A setting that names no existing file is an error of the build. `Tests/tuning-build.sh`
checks this with `lake build --no-build`.

## The tuner

`lake exe tuneOpenCL [--out DIR] [--print] [--quick]` (`Tools/TuneOpenCL.lean`) measures the device that
`NUMLEAN_OPENCL_DEVICE` selects and writes `~/.cache/numlean/opencl/<device>/tuning-v1.txt`. For each scalar the
device has, it forces each choice of the table and times the methods of the tensor algebra (dot products,
matrix-vector and matrix products) over a range of shapes. Its module docstring lists what is measured. The rule:
for every entry, the value whose loss over the measured shapes is least, where the loss of a value is the sum of
`log (time with the value / time of the fastest)`. The default is kept unless another value is better by 1 % per
measured shape on average, so noise does not move an entry. Times are wall times per call, because the host cost of
a launch is part of the choice between one launch and two.

The tables and measurements of several devices, and the script that collects them, are in `Benchmarks/Tuning/`
(its `README.md` says how to contribute a device).
