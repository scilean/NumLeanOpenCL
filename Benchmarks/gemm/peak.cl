/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
#pragma OPENCL FP_CONTRACT OFF
// 16 independent accumulators per work item, ITERS steps each: `acc = acc * a + b` as a separate multiply and add
// (2 flops, 2 instructions), or fused (`fma`, 2 flops, 1 instruction).
__kernel void peak(__global float* out, float a, float b, int iters) {
    float acc[16];
    for (int i = 0; i < 16; i++) acc[i] = (float)(get_global_id(0) + i);
    for (int t = 0; t < iters; t++) {
#pragma unroll
        for (int i = 0; i < 16; i++) {
#ifdef FUSED
            acc[i] = fma(acc[i], a, b);
#else
            float p = acc[i] * a;
            acc[i] = p + b;
#endif
        }
    }
    float s = 0;
    for (int i = 0; i < 16; i++) s += acc[i];
    out[get_global_id(0)] = s;
}
