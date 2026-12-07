# GEMM kernel lab

Standalone tools for tuning `opencl/gemm.cl` outside the Lean build (`docs/design/hand-written.md`; measurements in `docs/performance/hand-written.md`).

* `harness.c` — builds `opencl/gemm.cl` plus an optional candidate source with given `-D` options, runs `gemm_tiled`
  (reference) and a candidate kernel on row-major `N³`, reports the median device time and checks the bits.
  `gcc -O2 -o harness harness.c -lOpenCL`;
  `./harness opencl/gemm.cl - 4096 gemm_rc 8 16 128 64 "-DBM=128 -DBN=64 -DBK=16 -DTM=8 -DTN=8 -DRC=1" [fma]`
  (local sizes `BN/TN`, `BM/TM`). `VERBOSE=1` prints the build log (`ptxas` registers, spills); `PTX=file` saves the
  program binary (PTX on NVIDIA; strip the NUL bytes before `ptxas`: `tr -d '\000'`).
* `cuload.c` — runs that PTX through the CUDA driver API, so that Nsight Compute (`ncu`, CUDA only) can profile the
  same machine code. Replace OpenCL's global work offsets first:
  `sed -E 's/mov\.b32(\s+%r[0-9]+), %envreg[0-9]+;/mov.b32\1, 0;/'`.
  `gcc -O2 -I/usr/local/cuda/include -o cuload cuload.c -L/usr/local/cuda/lib64 -lcuda`;
  `./cuload k.ptx gemm_rc 4096 8 16 128 64 [reps]`.
* `peak.c`, `peak.cl` — the FP32 ceilings: 16 independent chains per work item, separate multiply and add against
  `fma` (24.7 resp. 48.1 TFLOP/s on the RTX 5070 Ti at 2.86 GHz, 2026-11-19). `gcc -O2 -o peak peak.c -lOpenCL; ./peak peak.cl`.
* Nsight Compute runs for a normal user on this machine (`/usr/local/cuda/bin/ncu --set full -o rep ./cuload …`). The PTX of
  `gemm_rg` (`-DRG=1`) has the same signature; shapes that are not multiples of the tile need a rounded-up grid.
  cuBLAS SGEMM as the reference (pedantic math, no TF32): 35.7 TFLOP/s at 4096³ on the RTX 5070 Ti (2026-11-19).
