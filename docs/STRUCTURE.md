# The folders of NumLeanOpenCL

Written by hand, one line per folder. Each module starts with a docstring that says what it holds.

- `NumLeanOpenCL/Runtime.lean`: the Lean side of the C runtime (device, queue, counters, profiling, program cache).
- `NumLeanOpenCL/Data/CLBuffer/`: `CLBuffer K` and its externs: transfers, `push`, `pop`, `append`, `extract`,
  copies and gathers by layout.
- `NumLeanOpenCL/Data/Scalar/`: the device scalars `CL K`, NumLean's scalar classes on them, their rounding laws.
- `NumLeanOpenCL/Data/Tensor/`: device tensors: the storage instances, `Tensor.ofHost`, `Tensor.toHost`.
- `NumLeanOpenCL/Data/Ring/`: the launchers of the hand-written ring kernels and the admissible values of the
  reductions.
- `NumLeanOpenCL/Data/Kernel/`: `TensorKernelOps` and `ComplexTensorKernelOps` by NumLean's kernel language.
- `NumLeanOpenCL/Data/Model.lean`: `RealModelOps` for `CL Float32` and `CL Float64`, so that code generic in the
  scalar model runs on the device.
- `NumLeanOpenCL/Data/CLTensor/`: `CLLookupMap`, lookup maps resident on the device.
- `NumLeanOpenCL/Kernel/`: the driver of NumLean's kernel language (`KernelOps (CL K)`), the instances of the
  tensor algebra, scatter-add and `TensorType`, the tuning tables. `Internal/`: the run-time bodies.
- `NumLeanOpenCL/HandWritten/`: the hand-written kernels as structures that are not instances: the reference.
- `NumLeanOpenCL/Spec/`: the orders of the hand-written reductions; `ROps.max` is associative.
- `NumLeanOpenCL/Unsafe/`: launches of a kernel given as text.
- `c/`: the C runtime. `opencl/`: the hand-written OpenCL sources, embedded into the runtime.
- `Tests/OpenCLTests/`: one test group per module; `Tests.lean` runs them; `Tests/tuning-build.sh`.
- `Examples/`: the power iteration.
- `Benchmarks/`: the benchmark executables; `Benchmarks/Tuning/`: the tuning data of several devices and the script
  that collects it; `Benchmarks/gemm/`: tools for the matrix product outside Lean; `Benchmarks/cublas/`: the cuBLAS
  reference.
- `Tools/`: the tuner `tuneOpenCL`.
- `docs/`: the documentation.
