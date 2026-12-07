/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// cuBLAS reference timings for `docs/performance/device.md`: axpy, scal, dot, sum (asum), gemv, ger, gemm in the
// four precisions (S, D, C, Z), with the data resident on the device and a synchronised timing.
//
//   ./build.sh && ./cublas_bench [--quick] > cublas.txt
//
// Method (the method of `Benchmarks/RingBenchmark.lean`): a trial is `reps` calls enqueued one after the other,
// then one `cudaDeviceSynchronize`; time per call = trial / reps; the minimum over 5 trials, in µs. `reps` is
// chosen so that a trial takes about 50 ms. The scalar results (dot, asum) stay on the device
// (`CUBLAS_POINTER_MODE_DEVICE`), as the pending device scalars of NumLeanOpenCL do, so no call synchronises.
// Matrices are square, column-major (the layout of cuBLAS; the products of square dense matrices cost the same in
// either layout). The complex dot is the conjugated one (`dotc`), the complex ger is `geru`.
//
// "sum" is `asum` (the sum of absolute values; for a complex vector `|re| + |im|`): cuBLAS has no plain sum; it
// reads the same memory and reduces it, which is what the row compares.
//
// Output: one line per measurement, `RESULT <scalar> <op> <size> cublas <wall µs> 0 <checksum>`.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CK(x)                                                                              \
    do {                                                                                   \
        int r_ = (int)(x);                                                                 \
        if (r_) {                                                                          \
            fprintf(stderr, "%s:%d: error %d\n", __FILE__, __LINE__, r_);                  \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static double value(size_t i) { return (double)((i * 17 + 13) % 1024) / 512.0 - 1.0; }

typedef void (*step_fn)(void* ctx);

// The time of one call of `step`, µs: the minimum over the trials.
static double time_it(int quick, step_fn step, void* ctx) {
    step(ctx);
    CK(cudaDeviceSynchronize());
    double t0 = now_us();
    step(ctx);
    CK(cudaDeviceSynchronize());
    double one = now_us() - t0;
    if (one > 300000.0) {
        t0 = now_us();
        step(ctx);
        CK(cudaDeviceSynchronize());
        double two = now_us() - t0;
        return two < one ? two : one;
    }
    t0 = now_us();
    int n = 0;
    while (n < 4 || (n < 2000 && now_us() - t0 < 20000.0)) {
        step(ctx);
        n++;
    }
    CK(cudaDeviceSynchronize());
    double per = (now_us() - t0) / n;
    int reps = quick ? 3 : (int)(50000.0 / per);
    if (reps < 3) reps = 3;
    if (reps > 2000) reps = 2000;
    int trials = quick ? 2 : 5;
    double best = 1e30;
    for (int t = 0; t < trials; t++) {
        t0 = now_us();
        for (int r = 0; r < reps; r++) step(ctx);
        CK(cudaDeviceSynchronize());
        double w = (now_us() - t0) / reps;
        if (w < best) best = w;
    }
    return best;
}

typedef struct {
    cublasHandle_t h;
    int kind;  // 0 S, 1 D, 2 C, 3 Z
    int n;     // vector length, or the order of the matrices
    void *x, *y, *A, *B, *C, *res;
} ctx_t;

static const char* names[4] = {"Float32", "Float64", "Complex32", "Complex64"};
static size_t elem_bytes(int kind) { return (size_t[]){4, 8, 8, 16}[kind]; }

// Device memory of `count` elements with deterministic values (the parts of a complex scalar from two seeds).
static void* dev_vec(int kind, size_t count, size_t seed, double scale) {
    size_t eb = elem_bytes(kind), reals = (kind >= 2 ? 2 : 1) * count;
    void* host = malloc(eb * count);
    for (size_t i = 0; i < reals; i++) {
        size_t e = kind >= 2 ? i / 2 : i;
        double v = (kind >= 2 && (i & 1) ? value(e * 3 + seed + 5) : value(e + seed)) * scale;
        if (kind == 0 || kind == 2) ((float*)host)[i] = (float)v;
        else ((double*)host)[i] = v;
    }
    void* dev;
    CK(cudaMalloc(&dev, eb * count));
    CK(cudaMemcpy(dev, host, eb * count, cudaMemcpyHostToDevice));
    free(host);
    return dev;
}

static const float sa = 0.001f, s1 = 0.9999f, sg = 0.000001f, szero = 0.0f;
static const double da = 0.001, d1 = 0.9999, dg = 0.000001, dzero = 0.0;
static const cuComplex ca = {0.001f, 0.0005f}, c1 = {0.9999f, 0.0001f}, cg = {0.000001f, 0.0000005f}, czero = {0, 0};
static const cuDoubleComplex za = {0.001, 0.0005}, z1 = {0.9999, 0.0001}, zg = {0.000001, 0.0000005}, zzero = {0, 0};
// the scalars of `axpy`, `scal`, … are read from host memory, the results of `dot` and `asum` written to the device
#define HOSTP(c) CK(cublasSetPointerMode((c)->h, CUBLAS_POINTER_MODE_HOST))
#define DEVP(c) CK(cublasSetPointerMode((c)->h, CUBLAS_POINTER_MODE_DEVICE))

static void do_axpy(void* p) {
    ctx_t* c = p;
    switch (c->kind) {
    case 0: CK(cublasSaxpy(c->h, c->n, &sa, c->x, 1, c->y, 1)); break;
    case 1: CK(cublasDaxpy(c->h, c->n, &da, c->x, 1, c->y, 1)); break;
    case 2: CK(cublasCaxpy(c->h, c->n, &ca, c->x, 1, c->y, 1)); break;
    default: CK(cublasZaxpy(c->h, c->n, &za, c->x, 1, c->y, 1)); break;
    }
}
static void do_scal(void* p) {
    ctx_t* c = p;
    switch (c->kind) {
    case 0: CK(cublasSscal(c->h, c->n, &s1, c->y, 1)); break;
    case 1: CK(cublasDscal(c->h, c->n, &d1, c->y, 1)); break;
    case 2: CK(cublasCscal(c->h, c->n, &c1, c->y, 1)); break;
    default: CK(cublasZscal(c->h, c->n, &z1, c->y, 1)); break;
    }
}
static void do_dot(void* p) {
    ctx_t* c = p;
    switch (c->kind) {
    case 0: CK(cublasSdot(c->h, c->n, c->x, 1, c->y, 1, c->res)); break;
    case 1: CK(cublasDdot(c->h, c->n, c->x, 1, c->y, 1, c->res)); break;
    case 2: CK(cublasCdotc(c->h, c->n, c->x, 1, c->y, 1, c->res)); break;
    default: CK(cublasZdotc(c->h, c->n, c->x, 1, c->y, 1, c->res)); break;
    }
}
static void do_sum(void* p) {
    ctx_t* c = p;
    switch (c->kind) {
    case 0: CK(cublasSasum(c->h, c->n, c->x, 1, c->res)); break;
    case 1: CK(cublasDasum(c->h, c->n, c->x, 1, c->res)); break;
    case 2: CK(cublasScasum(c->h, c->n, c->x, 1, c->res)); break;
    default: CK(cublasDzasum(c->h, c->n, c->x, 1, c->res)); break;
    }
}
static void do_gemv(void* p) {
    ctx_t* c = p;
    int n = c->n;
    switch (c->kind) {
    case 0: CK(cublasSgemv(c->h, CUBLAS_OP_N, n, n, &s1, c->A, n, c->x, 1, &szero, c->y, 1)); break;
    case 1: CK(cublasDgemv(c->h, CUBLAS_OP_N, n, n, &d1, c->A, n, c->x, 1, &dzero, c->y, 1)); break;
    case 2: CK(cublasCgemv(c->h, CUBLAS_OP_N, n, n, &c1, c->A, n, c->x, 1, &czero, c->y, 1)); break;
    default: CK(cublasZgemv(c->h, CUBLAS_OP_N, n, n, &z1, c->A, n, c->x, 1, &zzero, c->y, 1)); break;
    }
}
static void do_ger(void* p) {
    ctx_t* c = p;
    int n = c->n;
    switch (c->kind) {
    case 0: CK(cublasSger(c->h, n, n, &sg, c->x, 1, c->y, 1, c->A, n)); break;
    case 1: CK(cublasDger(c->h, n, n, &dg, c->x, 1, c->y, 1, c->A, n)); break;
    case 2: CK(cublasCgeru(c->h, n, n, &cg, c->x, 1, c->y, 1, c->A, n)); break;
    default: CK(cublasZgeru(c->h, n, n, &zg, c->x, 1, c->y, 1, c->A, n)); break;
    }
}
static void do_gemm(void* p) {
    ctx_t* c = p;
    int n = c->n;
    switch (c->kind) {
    case 0: CK(cublasSgemm(c->h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &s1, c->A, n, c->B, n, &szero, c->C, n)); break;
    case 1: CK(cublasDgemm(c->h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &d1, c->A, n, c->B, n, &dzero, c->C, n)); break;
    case 2: CK(cublasCgemm(c->h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &c1, c->A, n, c->B, n, &czero, c->C, n)); break;
    default: CK(cublasZgemm(c->h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &z1, c->A, n, c->B, n, &zzero, c->C, n)); break;
    }
}

// One real of device memory, as a checksum.
static double peek(int kind, void* dev, size_t i) {
    double out = 0;
    if (kind == 0 || kind == 2) {
        float f;
        CK(cudaMemcpy(&f, (char*)dev + i * 4, 4, cudaMemcpyDeviceToHost));
        out = f;
    } else {
        CK(cudaMemcpy(&out, (char*)dev + i * 8, 8, cudaMemcpyDeviceToHost));
    }
    return out;
}

static void report(int kind, const char* op, int size, double us, double check) {
    printf("RESULT %s %s %d cublas %f 0 %g\n", names[kind], op, size, us, check);
    fflush(stdout);
}

int main(int argc, char** argv) {
    int quick = argc > 1 && !strcmp(argv[1], "--quick");
    cublasHandle_t h;
    CK(cublasCreate(&h));
    // the IEEE result of every operation: no TF32 or mixed precision in the products
    CK(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
    int vecs_full[] = {1000, 10000, 100000, 1000000, 10000000}, vecs_quick[] = {1000, 100000};
    int mats_full[] = {64, 128, 256, 512, 1024, 2048, 4096}, mats_quick[] = {64, 512};
    int* vecs = quick ? vecs_quick : vecs_full;
    int nv = quick ? 2 : 5;
    int* mats = quick ? mats_quick : mats_full;
    int nm = quick ? 2 : 7;
    char version[64] = "";
    int v = 0;
    cublasGetVersion(h, &v);
    snprintf(version, sizeof version, "%d", v);
    fprintf(stderr, "cuBLAS version %s\n", version);
    double us;
    for (int kind = 0; kind < 4; kind++) {
        for (int i = 0; i < nv; i++) {
            int n = vecs[i];
            ctx_t c = {h, kind, n, dev_vec(kind, n, 0, 1), dev_vec(kind, n, 7, 1), 0, 0, 0, 0};
            CK(cudaMalloc(&c.res, 16));
            HOSTP(&c);
            us = time_it(quick, do_axpy, &c);
            report(kind, "axpy", n, us, peek(kind, c.y, n / 2));
            us = time_it(quick, do_scal, &c);
            report(kind, "scal", n, us, peek(kind, c.y, n / 2));
            DEVP(&c);
            us = time_it(quick, do_dot, &c);
            report(kind, "dot", n, us, peek(kind, c.res, 0));
            us = time_it(quick, do_sum, &c);
            report(kind, "sum", n, us, peek(kind, c.res, 0));
            HOSTP(&c);
            cudaFree(c.x);
            cudaFree(c.y);
            cudaFree(c.res);
        }
        for (int i = 0; i < nm; i++) {
            int n = mats[i];
            size_t nn = (size_t)n * n;
            ctx_t c = {h, kind, n, dev_vec(kind, n, 1, 1), dev_vec(kind, n, 2, 1), dev_vec(kind, nn, 0, 0.01),
                       dev_vec(kind, nn, 11, 0.01), dev_vec(kind, nn, 3, 0.01), 0};
            HOSTP(&c);
            us = time_it(quick, do_gemv, &c);
            report(kind, "gemv", n, us, peek(kind, c.y, n / 2));
            us = time_it(quick, do_ger, &c);
            report(kind, "ger", n, us, peek(kind, c.A, nn / 2));
            us = time_it(quick, do_gemm, &c);
            report(kind, "gemm", n, us, peek(kind, c.C, nn / 2));
            cudaFree(c.x);
            cudaFree(c.y);
            cudaFree(c.A);
            cudaFree(c.B);
            cudaFree(c.C);
        }
    }
    cublasDestroy(h);
    return 0;
}
