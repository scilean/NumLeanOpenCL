/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
static char* slurp(const char* p) { FILE* f = fopen(p, "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); char* b = malloc(n + 1); fread(b, 1, n, f); b[n] = 0; fclose(f); return b; }
int main(int argc, char** argv) {
  cl_platform_id p[4]; cl_uint np; clGetPlatformIDs(4, p, &np); cl_device_id d; cl_uint pi = 0; while (pi < np && clGetDeviceIDs(p[pi], CL_DEVICE_TYPE_GPU, 1, &d, NULL) != CL_SUCCESS) pi++;
  cl_int e; cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
  cl_command_queue q = clCreateCommandQueueWithProperties(c, d, (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &e);
  const char* src = slurp(argv[1]);
  for (int fused = 0; fused < 2; fused++) {
    cl_program pr = clCreateProgramWithSource(c, 1, &src, NULL, &e);
    clBuildProgram(pr, 1, &d, fused ? "-DFUSED" : "", NULL, NULL);
    cl_kernel k = clCreateKernel(pr, "peak", &e);
    size_t n = 70 * 2048 * 8; cl_mem o = clCreateBuffer(c, CL_MEM_WRITE_ONLY, n * 4, NULL, &e);
    float a = 0.999f, b = 0.001f; int iters = 4096;
    clSetKernelArg(k, 0, sizeof o, &o); clSetKernelArg(k, 1, 4, &a); clSetKernelArg(k, 2, 4, &b); clSetKernelArg(k, 3, 4, &iters);
    size_t loc = 256; double best = 1e30;
    for (int r = 0; r < 5; r++) {
      cl_event ev; clEnqueueNDRangeKernel(q, k, 1, NULL, &n, &loc, 0, NULL, &ev); clWaitForEvents(1, &ev);
      cl_ulong t0, t1; clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, NULL); clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &t1, NULL);
      double t = (t1 - t0) / 1e9; if (t < best) best = t;
    }
    double flops = 2.0 * 16 * iters * (double)n;
    printf("%s: %.0f GFLOP/s\n", fused ? "fused fma (1 instr / 2 flops)" : "mul then add (2 instr / 2 flops)", flops / best / 1e9);
  }
  return 0;
}
