# NumLeanOpenCL

OpenCL backend for [NumLean](https://github.com/scilean/NumLean): device buffers `CLBuffer K`, device scalars `CL K`, and
`Tensor (CL K) I` with OpenCL kernels for NumLean's tensor operations. Work in progress. The design
and the phases are in `ai/notes/opencl_backend_plan.md`. The earlier prototype
(`OpenCLFloat32Array`, `KernelExpr`, NanoVDB, profiler) is on branch `archive/prototype`.

## Requirements

- NumLean is a git dependency pinned to a commit of `github.com/scilean/NumLean` (private; SSH
  access needed for `lake update`). Lake builds it in `.lake/packages/NumLean`, including its
  native library `libNumLeanNative`.
- An OpenCL ICD with a device (`libOpenCL.so`), and OpenCL headers.

## Build and test

```bash
lake build
lake test        # lists the OpenCL devices and runs the tests
```
