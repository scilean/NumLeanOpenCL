/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
int main(void) {
  cl_platform_id p[4]; cl_uint np; clGetPlatformIDs(4, p, &np);
  cl_device_id d; clGetDeviceIDs(p[0], CL_DEVICE_TYPE_GPU, 1, &d, NULL);
  cl_int e; cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
  cl_command_queue q = clCreateCommandQueueWithProperties(c, d, (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &e);
  size_t n = 400u << 20;
  cl_mem a = clCreateBuffer(c, CL_MEM_READ_WRITE, n, NULL, &e), b = clCreateBuffer(c, CL_MEM_READ_WRITE, n, NULL, &e);
  char z = 0; clEnqueueFillBuffer(q, a, &z, 1, 0, n, 0, NULL, NULL); clEnqueueFillBuffer(q, b, &z, 1, 0, n, 0, NULL, NULL); clFinish(q);
  for (int r = 0; r < 7; r++) {
    cl_event ev; clEnqueueCopyBuffer(q, a, b, 0, 0, n, 0, NULL, &ev); clWaitForEvents(1, &ev);
    cl_ulong t0, t1; clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, NULL); clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &t1, NULL);
    printf("copy %zu MB: %.1f us, %.0f GB/s (read+write)\n", n >> 20, (t1 - t0) / 1e3, 2.0 * n / (t1 - t0));
  }
  return 0;
}
