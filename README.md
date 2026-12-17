# NumLeanOpenCL

NumLeanOpenCL is the OpenCL backend of [NumLean](https://github.com/scilean/NumLean), a Lean 4 library of
multi-dimensional numerical arrays. It runs NumLean's tensor code on a GPU: a tensor of device scalars,
`(CL Float32)^[n]`, has its data in device memory, and NumLean's ordinary operations on it (`x + y`, `a • x`,
`inner`, `Tensor.matMul`, `x.map f`, slicing, …) run as OpenCL kernels. The kernels are those of NumLean's kernel
language, so the theorems NumLean proves about its operations hold for the device tensors too.

## Features

- Device scalars `CL Float32`, `CL Float64`, `CL Complex32`, `CL Complex64`. A device scalar computed on the device
  stays there until the program reads it, so a chain such as "sum a vector, then scale another vector by the sum"
  runs without waiting for the device.
- `CL Float32` and `CL Float64` are NumLean scalar models (`RealModelOps`), so a program written once against
  `[RealModelOps R Rs]` runs on the device as it runs on the host.
- The tensor algebra of NumLean (vector operations, matrix-vector and matrix products, scatter-add, element-wise maps
  and their reductions, slices and gathers) on device tensors, as kernels of NumLean's kernel language compiled to
  OpenCL C.
- Deterministic results: the same build on the same device computes the same bits in every run. No kernel uses
  floating-point atomics, and nothing depends on the work-group size or on scheduling.
- Tuning per device: a tuner measures the device and records which kernel parameters are fastest on it.
- Counters of kernel launches, host synchronizations, transfers and allocations, and opt-in profiling of the kernels.

## References

- [User manual](https://scilean.github.io/manual/Part-I___-Arrays-_LPAR_NumLean_RPAR_/Generic-Code/): code generic in the scalar runs on the device
- [Reference documentation](https://scilean.github.io/reference/NumLeanOpenCL.html)
- [Announcement blog post](https://scilean.github.io/blog/001)
- [Performance comparisons](https://scilean.github.io/benchmarks/blas/)
- Related projects: [NumLean](https://github.com/scilean/NumLean) (whose kernel language generates the kernels), [NumLeanAD](https://github.com/scilean/NumLeanAD), [SciLean](https://github.com/scilean/SciLean)

## Requirements

- An OpenCL device and its driver (an OpenCL ICD, `libOpenCL.so`), and the OpenCL headers (`CL/cl.h`).
  `Float64` and `Complex64` need a device with double precision (`cl_khr_fp64`). PoCL makes the CPU an OpenCL
  device, which is enough for the tests.
- A system C compiler (`cc`) for the C runtime of the library.
- Binaries need an x86-64 CPU with FMA3, as NumLean's do.

## Usage

The easiest way to start is to fork the [example project](https://github.com/scilean/SciLeanExample). To use the library in
a package of your own, add the dependency and NumLean's compiler flags:

```lean
-- lakefile.lean
require NumLeanOpenCL from git "https://github.com/scilean/NumLeanOpenCL" @ "v4.37.0-rc2"

package «my_pkg» where
  moreLeancArgs := #["-mfma", "-ffp-contract=off"]
```

An executable also links the native library of the runtime (`docs/README.md`). To build the library on its own:

```sh
git clone https://github.com/scilean/NumLeanOpenCL
cd NumLeanOpenCL
lake exe cache get
lake build
lake test              # runs every test group on the selected device
```

`NUMLEAN_OPENCL_DEVICE` selects the device (by default the first GPU); `lake exe tuneOpenCL` tunes the kernels to it:

```sh
lake exe tuneOpenCL                       # writes ~/.cache/numlean/opencl/<device>/tuning-v1.txt
NUMLEAN_TUNING_OPENCL=native lake build   # rebuilds the library with that table
```

## More information

This README is short on purpose: nobody reads them anyway. The rest is in `docs/`, starting with `docs/README.md`;
your AI already knows, because `AGENTS.md` points there.

## License

Copyright 2026 NumLeanOpenCL contributors. Licensed under the Apache License, Version 2.0; see `LICENSE`.
