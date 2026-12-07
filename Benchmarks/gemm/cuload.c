/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Runs an OpenCL-generated PTX GEMM kernel (gemm_rc / gemm_reg signature) through the CUDA driver API, so that Nsight
// Compute can profile it. usage: cuload <ptx> <kernel> <N> <wx> <wy> <bm> <bn> [reps]
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#define CK(x) do { CUresult r_ = (x); if (r_) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, s); exit(1); } } while (0)
int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  char* ptx = malloc(n + 1); fread(ptx, 1, n, f); ptx[n] = 0; fclose(f);
  unsigned long long N = atoll(argv[3]); unsigned wx = atoi(argv[4]), wy = atoi(argv[5]), bm = atoi(argv[6]), bn = atoi(argv[7]);
  int reps = argc > 8 ? atoi(argv[8]) : 5;
  CK(cuInit(0)); CUdevice d; CK(cuDeviceGet(&d, 0)); CUcontext c; CK(cuCtxCreate(&c, NULL, 0, d));
  CUmodule m; CK(cuModuleLoadData(&m, ptx)); CUfunction k; CK(cuModuleGetFunction(&k, m, argv[2]));
  size_t n2 = N * N; float* h = malloc(n2 * 4);
  CUdeviceptr A, B, C, dummy;
  CK(cuMemAlloc(&A, n2 * 4)); CK(cuMemAlloc(&B, n2 * 4)); CK(cuMemAlloc(&C, n2 * 4)); CK(cuMemAlloc(&dummy, 16));
  for (size_t i = 0; i < n2; i++) h[i] = (float)((int)((i * 17 + 13) % 1024) - 512) / 512.0f; CK(cuMemcpyHtoD(A, h, n2 * 4));
  for (size_t i = 0; i < n2; i++) h[i] = (float)((int)((i * 31 + 7) % 1024) - 512) / 1024.0f; CK(cuMemcpyHtoD(B, h, n2 * 4));
  CK(cuMemsetD32(C, 0, n2)); fprintf(stderr, "A=%llx B=%llx C=%llx dummy=%llx\n", (unsigned long long)A, (unsigned long long)B, (unsigned long long)C, (unsigned long long)dummy);
  unsigned long long z = 0, one = 1; float alpha = 1.25f, beta = 0.5f; int nodev = 0;
  void* p[24] = {&A, &z, &N, &one, &B, &z, &N, &one, &C, &z, &N, &one, &N, &N, &N, &z, &z, &z, &alpha, &dummy, &nodev, &beta, &dummy, &nodev};
  CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0);
  for (int r = 0; r < reps; r++) {
    cuEventRecord(e0, 0);
    CK(cuLaunchKernel(k, N / bn, N / bm, 1, wx, wy, 1, 0, 0, p, NULL));
    cuEventRecord(e1, 0); CK(cuEventSynchronize(e1));
    float ms; cuEventElapsedTime(&ms, e0, e1);
    printf("%s N=%llu: %.1f us, %.0f GFLOP/s\n", argv[2], N, ms * 1e3, 2.0 * N * N * N / (ms * 1e6));
  }
  return 0;
}
