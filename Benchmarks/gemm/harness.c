/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// GEMM kernel harness: builds opencl/gemm.cl + a candidate source with the given options, runs gemm_tiled (reference)
// and a candidate kernel on row-major N x N x N, checks the bits and reports device time and GFLOP/s.
// usage: harness <gemm.cl> <cand.cl|-> <N> <kernel> <wx> <wy> <bm> <bn> "<extra -D options>" [fma]
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static char* slurp(const char* p) { if (!strcmp(p, "-")) return strdup(""); FILE* f = fopen(p, "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); char* b = malloc(n + 1); fread(b, 1, n, f); b[n] = 0; fclose(f); return b; }
#define CK(x) do { cl_int e_ = (x); if (e_) { fprintf(stderr, "%s:%d err %d\n", __FILE__, __LINE__, e_); exit(1); } } while (0)
int main(int argc, char** argv) {
  const char* src1 = slurp(argv[1]); const char* src2 = slurp(argv[2]);
  size_t N = atol(argv[3]); const char* kname = argv[4];
  size_t wx = atol(argv[5]), wy = atol(argv[6]), bm = atol(argv[7]), bn = atol(argv[8]);
  const char* extra = argv[9]; int fma = argc > 10;
  cl_platform_id p[4]; cl_uint np; clGetPlatformIDs(4, p, &np);
  cl_device_id d; cl_uint pi = 0; while (pi < np && clGetDeviceIDs(p[pi], CL_DEVICE_TYPE_GPU, 1, &d, NULL) != CL_SUCCESS) pi++;
  if (pi == np) { fprintf(stderr, "no GPU\n"); return 1; }
  cl_int e; cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
  cl_command_queue q = clCreateCommandQueueWithProperties(c, d, (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &e);
  char opts[1024];
  snprintf(opts, sizeof opts, "-cl-fp32-correctly-rounded-divide-sqrt -DT=float -DR=float -DIS_COMPLEX=0 -DHAS_BETA=1 -DTS=16 %s %s", fma ? "-DUSE_FMA=1" : "", extra);
  const char* texts[2] = {src1, src2};
  cl_program pr = clCreateProgramWithSource(c, 2, texts, NULL, &e); CK(e);
  if (getenv("VERBOSE")) strcat(opts, " -cl-nv-verbose");
  int bad = clBuildProgram(pr, 1, &d, opts, NULL, NULL);
  if (getenv("VERBOSE")) { size_t l; clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, 0, NULL, &l); char* lg = malloc(l); clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, l, lg, NULL); fprintf(stderr, "%s\n", lg); }
  if (getenv("PTX")) { size_t sz; clGetProgramInfo(pr, CL_PROGRAM_BINARY_SIZES, sizeof sz, &sz, NULL); unsigned char* bin = malloc(sz); clGetProgramInfo(pr, CL_PROGRAM_BINARIES, sizeof bin, &bin, NULL); FILE* f = fopen(getenv("PTX"), "wb"); fwrite(bin, 1, sz, f); fclose(f); }
  if (bad) { size_t l; clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, 0, NULL, &l); char* lg = malloc(l); clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, l, lg, NULL); fprintf(stderr, "%s\n", lg); return 1; }
  size_t n2 = N * N;
  float* h = malloc(n2 * 4);
  for (size_t i = 0; i < n2; i++) h[i] = (float)((int)((i * 17 + 13) % 1024) - 512) / 512.0f;
  cl_mem A = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n2 * 4, h, &e);
  for (size_t i = 0; i < n2; i++) h[i] = (float)((int)((i * 31 + 7) % 1024) - 512) / 1024.0f;
  cl_mem B = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n2 * 4, h, &e);
  for (size_t i = 0; i < n2; i++) h[i] = 0.25f;
  cl_mem C1 = clCreateBuffer(c, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, n2 * 4, h, &e);
  cl_mem C2 = clCreateBuffer(c, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, n2 * 4, h, &e);
  cl_mem dummy = clCreateBuffer(c, CL_MEM_READ_WRITE, 16, NULL, &e);
  cl_ulong z = 0, one = 1, NN = N; float alpha = 1.25f, beta = 0.5f; int nodev = 0;
  for (int which = 0; which < 2; which++) {
    cl_kernel k = clCreateKernel(pr, which == 0 ? "gemm_tiled" : kname, &e); CK(e);
    cl_mem Cm = which == 0 ? C1 : C2;
    void* args[24][2] = {{&A, 0}};
    int a = 0;
    #define ARG(x) CK(clSetKernelArg(k, a++, sizeof(x), &(x)))
    ARG(A); ARG(z); ARG(NN); ARG(one); ARG(B); ARG(z); ARG(NN); ARG(one); ARG(Cm); ARG(z); ARG(NN); ARG(one);
    ARG(NN); ARG(NN); ARG(NN); ARG(z); ARG(z); ARG(z); ARG(alpha); ARG(dummy); ARG(nodev); ARG(beta); ARG(dummy); ARG(nodev);
    size_t local[3], global[3];
    if (which == 0) { local[0] = local[1] = 16; global[0] = global[1] = (N + 15) / 16 * 16; }
    else { local[0] = wx; local[1] = wy; global[0] = (N + bn - 1) / bn * wx; global[1] = (N + bm - 1) / bm * wy; }
    local[2] = global[2] = 1;
    int reps = which == 0 ? 1 : 7;
    double best = 1e30; double times[16];
    for (int r = 0; r < reps; r++) {
      if (which == 1 && r > 0) CK(clEnqueueWriteBuffer(q, C2, 1, 0, n2 * 4, h, 0, NULL, NULL));
      cl_event ev; CK(clEnqueueNDRangeKernel(q, k, 3, NULL, global, local, 0, NULL, &ev)); CK(clWaitForEvents(1, &ev));
      cl_ulong t0, t1; clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, NULL); clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &t1, NULL);
      times[r] = (t1 - t0) / 1e3; if (times[r] < best) best = times[r];
    }
    if (which == 1) {
      // median
      for (int i = 0; i < reps; i++) for (int j = i + 1; j < reps; j++) if (times[j] < times[i]) { double t = times[i]; times[i] = times[j]; times[j] = t; }
      double med = times[reps / 2];
      double gf = 2.0 * N * N * N / (med * 1e3);
      printf("%s N=%zu %s: median %.1f us (min %.1f), %.0f GFLOP/s\n", kname, N, extra, med, best, gf);
    }
  }
  float* r1 = malloc(n2 * 4); float* r2 = malloc(n2 * 4);
  // the candidate ran 7 times on fresh C: compare its last result with gemm_tiled (one run on fresh C)
  CK(clEnqueueReadBuffer(q, C1, 1, 0, n2 * 4, r1, 0, NULL, NULL)); CK(clEnqueueReadBuffer(q, C2, 1, 0, n2 * 4, r2, 0, NULL, NULL));
  size_t mism = 0; for (size_t i = 0; i < n2; i++) if (memcmp(&r1[i], &r2[i], 4)) mism++;
  printf("  bits vs gemm_tiled: %zu of %zu entries differ\n", mism, n2);
  return 0;
}
