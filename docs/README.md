# NumLeanOpenCL: building and running

NumLeanOpenCL is the OpenCL backend of NumLean: device buffers `CLBuffer K`, device scalars `CL K`, and device
tensors `(CL K)^[n]`, on which NumLean's tensor operations run as OpenCL kernels of NumLean's kernel language. The
short introduction is the root `README.md`; this file has the details of building and running, and a list of the
other documents.

## Example

```lean
import NumLeanOpenCL

open NumLean Tensor

def demo (n : Nat) : IO Unit := do
  let xH : Float32^[n] := Tensor.ofFn fun i => Float32.ofNat i.val   -- on the host
  let x : (CL Float32)^[n] := Tensor.ofHost xH                       -- 1 upload
  let y : (CL Float32)^[n] := (RNorm.rnorm x)⁻¹ • x                  -- on the device, no sync
  let s : CL Float32 := inner (CL Float32) x y                       -- a pending scalar
  let lam : Float32 := OpenCLType.toHost s                           -- 1 sync
  let back : Float32^[n] := Tensor.toHost y                          -- 1 sync
  IO.println s!"{lam} {back.data.size}"
```

`Examples/PowerIteration.lean` is a longer example: the power method for a symmetric matrix with a known dominant
eigenvalue on `(CL Float32)^[n]`, written with NumLean's API only (`lake exe powerIteration [n [iterations
[interval]]]`, defaults 1024, 200, 20). It checks that its iteration makes no sync except at the reported iterates.

## Requirements

- An OpenCL ICD with a device (`libOpenCL.so`) and the OpenCL headers (`CL/cl.h`). On a machine without a GPU,
  PoCL (`pocl-opencl-icd`) makes the CPU a device; the CI runs the tests on it.
- `Float64` and `Complex64` kernels need a device with double precision (`cl_khr_fp64`: NVIDIA and AMD GPUs, PoCL;
  not Intel's integrated GPUs). Data movement of 64-bit elements works on every device.
- NumLean, a git dependency pinned to a commit in `lakefile.lean`. Bumping the pin is a separate change.

## Build and test

```sh
lake exe cache get
lake build                                  # the library
lake test                                   # lists the OpenCL devices and runs every test group
NUMLEAN_TEST_ONLY=EndToEnd lake test        # one group; NUMLEAN_TEST_ONLY='Kernel*' runs the groups with that prefix
NUMLEAN_OPENCL_DEVICE=0 lake test           # another device (an index into OpenCL.deviceNames)
Tests/tuning-build.sh                       # after lake build: the tuning setting rebuilds what it must
```

The test groups are the modules of `Tests/OpenCLTests/`; `Tests.lean` lists them. Each module documents what it
asserts.

## Using NumLeanOpenCL from another Lake project

Lean code that specialises NumLean's generic code is compiled with `-mfma -ffp-contract=off` (NumLean's
`docs/README.md` says why), so add the flags to your package:

```lean
-- lakefile.lean
require NumLeanOpenCL from git "https://github.com/scilean/NumLeanOpenCL" @ "<commit>"

package «my_pkg» where
  moreLeancArgs := #["-mfma", "-ffp-contract=off"]
```

An executable links the native library of the runtime, `libNumLeanOpenCLNative`. Lake builds it in the
dependency's `.lake/build/lib`; link it with `-L` that directory, `-lNumLeanOpenCLNative` and an `-rpath` to it
(this is what NumLeanPerf's lakefile does, `depLinkArgs`; this lakefile has no helper for it).
The executables of this repository use `moreLinkLibs := #[libNumLeanOpenCLNative]`. The modules with externs are
precompiled, so `#eval` of device code works in the editor.

## Environment variables

| variable | read | effect |
|---|---|---|
| `NUMLEAN_OPENCL_DEVICE` | once per process | the device: unset, the first GPU, else the first CPU; digits, an index into `OpenCL.deviceNames`; otherwise a case-insensitive substring of `"platform / device"` |
| `NUMLEAN_TUNING_OPENCL`, else `NUMLEAN_TUNING` | by `lake build` | the tuning tables of the build: `default`, `native`, a directory or a file (`docs/design/tuning.md`) |
| `NUMLEAN_ALLOW_SEMANTICS=1` | at run time | a launch without compiled code runs the reference semantics instead of stopping the program (sound, slow) |
| `NUMLEAN_OPENCL_SCALAR_FN=device` | once per process | the elementary functions of a device scalar run on the device; an unsound opt-in (`docs/design/device-scalars.md`) |
| `NUMLEAN_OPENCL_POOL_BYTES` | once per process | the size of the buffer pool (suffix `K`, `M`, `G`; `0` disables it) |
| `NUMLEAN_OPENCL_XFER=1` | once per process | large uploads on a second queue (experimental) |
| `NUMLEAN_OPENCL_FMA=1` | once per process | `fma` in the hand-written reductions; changes no result of the instances |
| `NUMLEAN_TEST_ONLY` | by `lake test` | the test groups to run |

## Tuning

The device kernels choose their work-groups, lanes and tiles by a table per device. The tables are fixed when
NumLeanOpenCL is built; the default ones were measured on an NVIDIA RTX 5070 Ti. To tune for the selected device:

```sh
lake exe tuneOpenCL                       # writes ~/.cache/numlean/opencl/<device>/tuning-v1.txt
NUMLEAN_TUNING_OPENCL=native lake build   # bakes every table of that cache in
```

A table changes the order of the sums (the last bits, within NumLean's rounding bounds), never more. See
`docs/design/tuning.md`; tables and measurements of several devices are in `Benchmarks/Tuning/`.

## Benchmarks

```sh
lake exe ringBenchmark [--quick] [--only Float32] [--sides hand,gen]   # the tensor algebra, generated and hand-written
lake exe kernelBenchmark [--quick]          # generated kernels against the hand-written ones
lake exe copyBenchmark [--quick]            # the device TensorType, generated against hand-written
lake exe openclBenchmark [--quick]          # device against host; --family, --stream, --sol
Benchmarks/cublas/build.sh && Benchmarks/cublas/cublas_bench             # cuBLAS (needs the CUDA toolkit)
```

The results are in `docs/performance/`. Measure on an idle machine on mains power.

## Documentation

- [`AGENTS.md`](../AGENTS.md): a brief description, the conventions, and where to read.
- [`docs/STRUCTURE.md`](STRUCTURE.md): the folders of the repository.
- [`docs/design/overview.md`](design/overview.md): the design rules, how the parts fit together, what the
  operations cost, the limitations.
- [`docs/design/device-scalars.md`](design/device-scalars.md), [`kernels.md`](design/kernels.md),
  [`runtime.md`](design/runtime.md), [`tuning.md`](design/tuning.md),
  [`hand-written.md`](design/hand-written.md): one area each, with decisions, rejected alternatives and open items.
- [`docs/TRUSTED.md`](TRUSTED.md): the trusted run-time code.
- [`docs/performance/`](performance/): measurements.
