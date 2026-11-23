# NVIDIA_CUDA___NVIDIA_GeForce_RTX_2070_with_Max-Q_Design

* Collected 2026-11-23 05:18 UTC by `Benchmarks/Tuning/collect.sh `, NumLeanOpenCL commit `771a0fb`; NumLean `5811f327`.
* The device, as the runtime reports it:

```
platform: NVIDIA CUDA
device: NVIDIA GeForce RTX 2070 with Max-Q Design
version: OpenCL 3.0 CUDA
fp32 correctly rounded divide/sqrt: yes
fp64 (double precision): yes
compute units: 36
max work-group size: 1024
local memory: 49152 bytes
max allocation: 2090434560 bytes
base address alignment: 4096 bits
fma in reductions: off
transfer queue: off
queue profiling: on
profiling timer resolution: 1000 ns
```

* nvidia-smi: NVIDIA GeForce RTX 2070 with Max-Q Design, 535.247.01, 8192 MiB, 2100 MHz, 6001 MHz, [N/A], P0.
* Host: Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz; OS Linux 5.19.0-40-generic; power: mains.
* cuBLAS: not measured (no CUDA toolkit: Benchmarks/cublas/build.sh).
* The tuner took 75 s.
* Load average (1, 5, 15 min) at the start: 2.71 2.90 2.90; at the end: 2.21 2.39 2.60.
