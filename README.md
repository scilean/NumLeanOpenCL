# NumLeanOpenCL

OpenCL backend for [NumLean](../NumLean): device buffers `CLBuffer K`, device scalars `CL K`, and
`Tensor (CL K) I` with OpenCL kernels for NumLean's tensor operations. Work in progress. The design
and the phases are in `ai/notes/opencl_backend_plan.md`. The earlier prototype
(`OpenCLFloat32Array`, `KernelExpr`, NanoVDB, profiler) is on branch `archive/prototype`.

## Requirements

- NumLean checked out next to this repository (`../NumLean`, a path dependency) and built
  (`lake build` there, plus its native library `lake build libNumLeanNative`).
- An OpenCL ICD with a device (`libOpenCL.so`), and OpenCL headers.

## Build and test

```bash
lake build
lake test        # lists the OpenCL devices and runs the tests
```
