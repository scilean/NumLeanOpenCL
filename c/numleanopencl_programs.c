// The program cache (plan rule 6): programs are built from the embedded sources once per
// (source, options), kernels are created once per program, and launches are serialised per kernel.
// The scalar kernels (`opencl/scalar.cl`, `numleanopencl_scalar.c`) are built and launched through it, and may write
// their result into an operand's buffer (also the complex program, `T = float2`).
#include "numleanopencl.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct program_entry {
    char* key;  // "<source>\n<options>"
    cl_program program;
    struct program_entry* next;
} program_entry;

struct numleanopencl_kernel {
    cl_kernel kernel;
    char* key;  // "<program key>\n<kernel name>"
    pthread_mutex_t launch_mutex;
    struct numleanopencl_kernel* next;
};

static pthread_mutex_t g_cache_mutex = PTHREAD_MUTEX_INITIALIZER;
static program_entry* g_programs = NULL;
static numleanopencl_kernel* g_kernels = NULL;
static _Atomic uint64_t g_builds = 0;

uint64_t numleanopencl_program_builds(void) {
    return atomic_load_explicit(&g_builds, memory_order_relaxed);
}

static const numleanopencl_source* find_source(const char* name) {
    for (size_t i = 0; i < numleanopencl_sources_count; i++)
        if (strcmp(numleanopencl_sources[i].name, name) == 0) return &numleanopencl_sources[i];
    return NULL;
}

static char* concat3(const char* a, char sep, const char* b) {
    size_t la = strlen(a), lb = strlen(b);
    char* r = malloc(la + 1 + lb + 1);
    if (!r) lean_internal_panic_out_of_memory();
    memcpy(r, a, la);
    r[la] = sep;
    memcpy(r + la + 1, b, lb + 1);
    return r;
}

static void set_err_cl(char* err, size_t errlen, const char* what, cl_int e) {
    snprintf(err, errlen, "NumLeanOpenCL: %s failed: %s (%d)", what, numleanopencl_error_name(e), (int)e);
}

// Caller holds `g_cache_mutex`.
static cl_program build_program_locked(const numleanopencl_runtime* rt, const numleanopencl_source* src,
                                       const char* options, char* err, size_t errlen) {
    const char* base = rt->fp32_correct_div_sqrt ? "-cl-fp32-correctly-rounded-divide-sqrt " : "";
    size_t n = strlen(base) + strlen(options) + 1;
    char* full = malloc(n);
    if (!full) lean_internal_panic_out_of_memory();
    snprintf(full, n, "%s%s", base, options);
    atomic_fetch_add_explicit(&g_builds, 1, memory_order_relaxed);
    cl_int e;
    const char* text = src->source;
    size_t len = src->size;
    cl_program p = clCreateProgramWithSource(rt->context, 1, &text, &len, &e);
    if (e != CL_SUCCESS) {
        free(full);
        set_err_cl(err, errlen, "clCreateProgramWithSource", e);
        return NULL;
    }
    e = clBuildProgram(p, 1, &rt->device, full, NULL, NULL);
    if (e != CL_SUCCESS) {
        size_t loglen = 0;
        clGetProgramBuildInfo(p, rt->device, CL_PROGRAM_BUILD_LOG, 0, NULL, &loglen);
        char* log = calloc(loglen + 1, 1);
        if (log) clGetProgramBuildInfo(p, rt->device, CL_PROGRAM_BUILD_LOG, loglen, log, NULL);
        snprintf(err, errlen, "NumLeanOpenCL: building program %s with options \"%s\" failed: %s (%d)\nbuild log:\n%s",
                 src->name, full, numleanopencl_error_name(e), (int)e, log ? log : "");
        free(log);
        free(full);
        clReleaseProgram(p);
        return NULL;
    }
    free(full);
    return p;
}

static program_entry* get_program_locked(const char* source, const char* options, char* err, size_t errlen) {
    const numleanopencl_runtime* rt = numleanopencl_rt();
    if (!rt) {
        snprintf(err, errlen, "%s", numleanopencl_init_message());
        return NULL;
    }
    const numleanopencl_source* src = find_source(source);
    if (!src) {
        snprintf(err, errlen, "NumLeanOpenCL: no embedded kernel source named \"%s\"", source);
        return NULL;
    }
    char* key = concat3(source, '\n', options);
    for (program_entry* p = g_programs; p; p = p->next)
        if (strcmp(p->key, key) == 0) {
            free(key);
            return p;
        }
    cl_program prog = build_program_locked(rt, src, options, err, errlen);
    if (!prog) {
        free(key);
        return NULL;
    }
    program_entry* e = malloc(sizeof *e);
    if (!e) lean_internal_panic_out_of_memory();
    e->key = key;
    e->program = prog;
    e->next = g_programs;
    g_programs = e;
    return e;
}

cl_program numleanopencl_get_program(const char* source, const char* options, char* err, size_t errlen) {
    pthread_mutex_lock(&g_cache_mutex);
    program_entry* e = get_program_locked(source, options, err, errlen);
    pthread_mutex_unlock(&g_cache_mutex);
    return e ? e->program : NULL;
}

numleanopencl_kernel* numleanopencl_get_kernel(const char* source, const char* options,
                                               const char* kernel_name, char* err, size_t errlen) {
    pthread_mutex_lock(&g_cache_mutex);
    program_entry* pe = get_program_locked(source, options, err, errlen);
    numleanopencl_kernel* result = NULL;
    if (pe) {
        char* key = concat3(pe->key, '\n', kernel_name);
        for (numleanopencl_kernel* k = g_kernels; k; k = k->next)
            if (strcmp(k->key, key) == 0) {
                result = k;
                break;
            }
        if (result) {
            free(key);
        } else {
            cl_int e;
            cl_kernel ck = clCreateKernel(pe->program, kernel_name, &e);
            if (e != CL_SUCCESS) {
                char what[256];
                snprintf(what, sizeof what, "clCreateKernel(%s, %s)", source, kernel_name);
                set_err_cl(err, errlen, what, e);
                free(key);
            } else {
                result = malloc(sizeof *result);
                if (!result) lean_internal_panic_out_of_memory();
                result->kernel = ck;
                result->key = key;
                pthread_mutex_init(&result->launch_mutex, NULL);
                result->next = g_kernels;
                g_kernels = result;
            }
        }
    }
    pthread_mutex_unlock(&g_cache_mutex);
    return result;
}

cl_int numleanopencl_launch(numleanopencl_kernel* k, cl_uint nargs, const numleanopencl_arg* args,
                            cl_uint work_dim, const size_t* global, const size_t* local) {
    cl_int e = CL_SUCCESS;
    pthread_mutex_lock(&k->launch_mutex);
    for (cl_uint i = 0; i < nargs && e == CL_SUCCESS; i++)
        e = clSetKernelArg(k->kernel, i, args[i].size, args[i].value);
    if (e == CL_SUCCESS)
        e = clEnqueueNDRangeKernel(numleanopencl_queue(), k->kernel, work_dim, NULL, global, local, 0, NULL, NULL);
    pthread_mutex_unlock(&k->launch_mutex);
    if (e == CL_SUCCESS) numleanopencl_count_kernel_launch();
    return e;
}

size_t numleanopencl_local_size(numleanopencl_kernel* k, size_t want) {
    const numleanopencl_runtime* rt = numleanopencl_rt();
    size_t lsz = want;
    if (rt && rt->max_work_group_size < lsz) lsz = rt->max_work_group_size;
    size_t kmax = 0;
    if (clGetKernelWorkGroupInfo(k->kernel, rt ? rt->device : NULL, CL_KERNEL_WORK_GROUP_SIZE, sizeof kmax, &kmax,
                                 NULL) == CL_SUCCESS &&
        kmax > 0 && kmax < lsz)
        lsz = kmax;
    size_t cap = numleanopencl_local_size_cap();
    if (cap > 0 && cap < lsz) lsz = cap;
    return lsz > 0 ? lsz : 1;
}
