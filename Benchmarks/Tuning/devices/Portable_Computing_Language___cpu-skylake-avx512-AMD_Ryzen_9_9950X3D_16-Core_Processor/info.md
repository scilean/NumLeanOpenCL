# Portable_Computing_Language___cpu-skylake-avx512-AMD_Ryzen_9_9950X3D_16-Core_Processor

* Collected 2026-11-23 12:16 UTC by `Benchmarks/Tuning/collect.sh `, NumLeanOpenCL commit `5088965`; NumLean `247b9bed`.
* The device, as the runtime reports it:

```
platform: Portable Computing Language
device: cpu-skylake-avx512-AMD Ryzen 9 9950X3D 16-Core Processor
version: OpenCL 3.0 PoCL HSTR: cpu-x86_64-pc-linux-gnu-skylake-avx512
fp32 correctly rounded divide/sqrt: yes
fp64 (double precision): yes
compute units: 32
max work-group size: 4096
local memory: 1048576 bytes
max allocation: 34359738368 bytes
base address alignment: 1024 bits
fma in reductions: off
transfer queue: off
queue profiling: on
profiling timer resolution: 1 ns
```

* nvidia-smi: NVIDIA GeForce RTX 5070 Ti, 580.196.07, 16303 MiB, 3090 MHz, 14001 MHz, 300.00 W, P8.
* Host: AMD Ryzen 9 9950X3D 16-Core Processor; OS Linux 7.0.0-43-generic; power: .
* cuBLAS: not measured (no CUDA toolkit: Benchmarks/cublas/build.sh).
* The tuner took 57 s.
* Load average (1, 5, 15 min) at the start: 1.16 1.04 1.41; at the end: 32.11 31.89 31.65.
