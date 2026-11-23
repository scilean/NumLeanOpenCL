# NVIDIA_CUDA___NVIDIA_GeForce_RTX_5070_Ti

* Collected 2026-11-23 10:39 UTC by `Benchmarks/Tuning/collect.sh `, NumLeanOpenCL commit `5088965`; NumLean `247b9bed`.
* The device, as the runtime reports it:

```
platform: NVIDIA CUDA
device: NVIDIA GeForce RTX 5070 Ti
version: OpenCL 3.0 CUDA
fp32 correctly rounded divide/sqrt: yes
fp64 (double precision): yes
compute units: 70
max work-group size: 1024
local memory: 49152 bytes
max allocation: 4143513600 bytes
base address alignment: 4096 bits
fma in reductions: off
transfer queue: off
queue profiling: on
profiling timer resolution: 1000 ns
```

* nvidia-smi: NVIDIA GeForce RTX 5070 Ti, 580.196.07, 16303 MiB, 3090 MHz, 14001 MHz, 300.00 W, P1.
* Host: AMD Ryzen 9 9950X3D 16-Core Processor; OS Linux 7.0.0-43-generic; power: .
* cuBLAS: measured.
* The tuner took 35 s.
* Load average (1, 5, 15 min) at the start: 0.74 1.14 2.22; at the end: 1.00 1.02 1.42.
