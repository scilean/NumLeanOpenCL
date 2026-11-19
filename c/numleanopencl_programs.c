// The program cache (plan rule 6): programs are built from the embedded sources once per
// (source, options), kernels are created once per program, and launches are serialised per kernel. A program may
// also have a generated *prelude* (the kernel maps, `numleanopencl_kmap.c`: the printed expression and its parameter
// list as `#define`s) compiled before the embedded source; it is part of the key, so each printed kernel is built
// once per process (the key is the printed text, never an expression value).
// The scalar kernels (`opencl/scalar.cl`, `numleanopencl_scalar.c`) are built and launched through it, and may write
// their result into an operand's buffer (also the complex program, `T = float2`).
#include "numleanopencl.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct program_entry {
    char* key;  // "<source>\n<options>" or, with a prelude, "<source>\n<options>\n<prelude>"
    cl_program program;
    struct program_entry* next;
} program_entry;

struct numleanopencl_kernel {
    cl_kernel kernel;
    char* key;   // "<program key>\n<kernel name>"
    char* name;  // the kernel name, for the profiling list (kernels live as long as the process)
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
                                       const char* prelude, const char* options, char* err, size_t errlen) {
    const char* base = rt->fp32_correct_div_sqrt ? "-cl-fp32-correctly-rounded-divide-sqrt " : "";
    size_t n = strlen(base) + strlen(options) + 1;
    char* full = malloc(n);
    if (!full) lean_internal_panic_out_of_memory();
    snprintf(full, n, "%s%s", base, options);
    atomic_fetch_add_explicit(&g_builds, 1, memory_order_relaxed);
    cl_int e;
    // Double precision (`-DNUMLEAN_FP64`): the device must have it, and the extension pragma goes before
    // the embedded source (one place for every kernel family).
    int fp64 = strstr(options, "-DNUMLEAN_FP64") != NULL;
    if (fp64 && !rt->fp64) {
        free(full);
        snprintf(err, errlen,
                 "NumLeanOpenCL: building program %s for Float64/Complex64 failed: the device \"%s\" has no double "
                 "precision (cl_khr_fp64); choose another device with NUMLEAN_OPENCL_DEVICE",
                 src->name, rt->device_name);
        return NULL;
    }
    static const char fp64_prelude[] = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n";
    // the texts: the fp64 pragma (double precision), the generated prelude (if any), the embedded source
    const char* texts[3];
    size_t lens[3];
    cl_uint nt = 0;
    if (fp64) texts[nt] = fp64_prelude, lens[nt++] = sizeof fp64_prelude - 1;
    if (prelude) texts[nt] = prelude, lens[nt++] = strlen(prelude);
    texts[nt] = src->source, lens[nt++] = src->size;
    cl_program p = clCreateProgramWithSource(rt->context, nt, texts, lens, &e);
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

static program_entry* get_program_locked(const char* source, const char* prelude, const char* options, char* err,
                                         size_t errlen) {
    const numleanopencl_runtime* rt = numleanopencl_rt();
    if (!rt) {
        snprintf(err, errlen, "%s", numleanopencl_init_message());
        return NULL;
    }
    // Plan rule 5: no relaxed floating-point flag ever reaches the compiler (the only flag the cache adds itself is
    // `-cl-fp32-correctly-rounded-divide-sqrt`; `options` are `-D` macros).
    static const char* const forbidden[] = {"-cl-fast-relaxed-math", "-cl-mad-enable",
                                            "-cl-unsafe-math-optimizations", "-cl-finite-math-only",
                                            "-cl-no-signed-zeros"};
    for (size_t i = 0; i < sizeof forbidden / sizeof *forbidden; i++)
        if (strstr(options, forbidden[i])) {
            snprintf(err, errlen, "NumLeanOpenCL: build option %s is not allowed (deterministic kernels)", forbidden[i]);
            return NULL;
        }
    // `source == NULL`: the program is the prelude alone, a whole generated text (`numleanopencl_get_kernel_text`).
    static const numleanopencl_source generated = {"<generated>", "", 0};
    if (!source) source = generated.name;
    const numleanopencl_source* src = source == generated.name ? &generated : find_source(source);
    if (!src) {
        snprintf(err, errlen, "NumLeanOpenCL: no embedded kernel source named \"%s\"", source);
        return NULL;
    }
    char* key = concat3(source, '\n', options);
    if (prelude) {
        char* k2 = concat3(key, '\n', prelude);
        free(key);
        key = k2;
    }
    for (program_entry* p = g_programs; p; p = p->next)
        if (strcmp(p->key, key) == 0) {
            free(key);
            return p;
        }
    cl_program prog = build_program_locked(rt, src, prelude, options, err, errlen);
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
    program_entry* e = get_program_locked(source, NULL, options, err, errlen);
    pthread_mutex_unlock(&g_cache_mutex);
    return e ? e->program : NULL;
}

numleanopencl_kernel* numleanopencl_get_kernel(const char* source, const char* options,
                                               const char* kernel_name, char* err, size_t errlen) {
    return numleanopencl_get_kernel_prelude(source, NULL, options, kernel_name, err, errlen);
}

numleanopencl_kernel* numleanopencl_get_kernel_text(const char* text, const char* options, const char* kernel_name,
                                                    char* err, size_t errlen) {
    return numleanopencl_get_kernel_prelude(NULL, text, options, kernel_name, err, errlen);
}

numleanopencl_kernel* numleanopencl_get_kernel_prelude(const char* source, const char* prelude, const char* options,
                                                       const char* kernel_name, char* err, size_t errlen) {
    pthread_mutex_lock(&g_cache_mutex);
    program_entry* pe = get_program_locked(source, prelude, options, err, errlen);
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
                snprintf(what, sizeof what, "clCreateKernel(%s, %s)", source ? source : "<generated>", kernel_name);
                set_err_cl(err, errlen, what, e);
                free(key);
            } else {
                result = malloc(sizeof *result);
                if (!result) lean_internal_panic_out_of_memory();
                result->kernel = ck;
                result->key = key;
                result->name = strdup(kernel_name);
                if (!result->name) lean_internal_panic_out_of_memory();
                pthread_mutex_init(&result->launch_mutex, NULL);
                result->next = g_kernels;
                g_kernels = result;
            }
        }
    }
    pthread_mutex_unlock(&g_cache_mutex);
    return result;
}

// ---------------------------------------------------------------------------------------------
// Queue profiling: the events of the launches since the last `takeKernelTimes`
// ---------------------------------------------------------------------------------------------

typedef struct {
    const char* name;  // `numleanopencl_kernel.name`
    cl_event event;
} prof_event;

static pthread_mutex_t g_prof_mutex = PTHREAD_MUTEX_INITIALIZER;
static prof_event* g_prof = NULL;
static size_t g_prof_n = 0, g_prof_cap = 0;

static void prof_record(const char* name, cl_event ev) {
    pthread_mutex_lock(&g_prof_mutex);
    if (g_prof_n == g_prof_cap) {
        size_t cap = g_prof_cap ? 2 * g_prof_cap : 256;
        prof_event* np = realloc(g_prof, cap * sizeof *np);
        if (!np) lean_internal_panic_out_of_memory();
        g_prof = np;
        g_prof_cap = cap;
    }
    g_prof[g_prof_n].name = name;
    g_prof[g_prof_n].event = ev;
    g_prof_n++;
    pthread_mutex_unlock(&g_prof_mutex);
}

cl_int numleanopencl_launch(numleanopencl_kernel* k, cl_uint nargs, const numleanopencl_arg* args,
                            cl_uint work_dim, const size_t* global, const size_t* local) {
    cl_int e = CL_SUCCESS;
    cl_command_queue queue = numleanopencl_queue();
    const numleanopencl_runtime* rt = numleanopencl_rt();
    int prof = rt && rt->profiling;
    cl_event ev = NULL;
    pthread_mutex_lock(&k->launch_mutex);
    for (cl_uint i = 0; i < nargs && e == CL_SUCCESS; i++)
        e = clSetKernelArg(k->kernel, i, args[i].size, args[i].value);
    if (e == CL_SUCCESS)
        NUMLEANOPENCL_ENQUEUE(e, clEnqueueNDRangeKernel(queue, k->kernel, work_dim, NULL, global, local, 0, NULL,
                                                        prof ? &ev : NULL));
    pthread_mutex_unlock(&k->launch_mutex);
    if (e == CL_SUCCESS) {
        numleanopencl_count_kernel_launch();
        if (prof && ev) prof_record(k->name, ev);
    }
    return e;
}

typedef struct {
    const char* name;
    uint64_t launches;
    uint64_t nanos;
} prof_sum;

// `NumLean.OpenCL.takeKernelTimes : IO (Array KernelTime)`: waits for the recorded events (one host
// sync when there are any), sums `END - START` per kernel name in the order of first launch,
// releases the events and clears the list. Empty (and no sync) when profiling is off.
LEAN_EXPORT lean_obj_res numleanopencl_take_kernel_times(lean_obj_arg world) {
    (void)world;
    pthread_mutex_lock(&g_prof_mutex);
    prof_event* list = g_prof;
    size_t n = g_prof_n;
    g_prof = NULL;
    g_prof_n = 0;
    g_prof_cap = 0;
    pthread_mutex_unlock(&g_prof_mutex);
    lean_object* arr = lean_mk_empty_array();
    if (n == 0) {
        free(list);
        return lean_io_result_mk_ok(arr);
    }
    numleanopencl_count_host_sync();
    cl_event* evs = malloc(n * sizeof *evs);
    prof_sum* sums = calloc(n, sizeof *sums);
    if (!evs || !sums) lean_internal_panic_out_of_memory();
    for (size_t i = 0; i < n; i++) evs[i] = list[i].event;
    cl_int err = clWaitForEvents((cl_uint)n, evs);
    size_t ns = 0;
    for (size_t i = 0; i < n && err == CL_SUCCESS; i++) {
        cl_ulong t0 = 0, t1 = 0;
        err = clGetEventProfilingInfo(evs[i], CL_PROFILING_COMMAND_START, sizeof t0, &t0, NULL);
        if (err == CL_SUCCESS) err = clGetEventProfilingInfo(evs[i], CL_PROFILING_COMMAND_END, sizeof t1, &t1, NULL);
        if (err != CL_SUCCESS) break;
        size_t j = 0;
        while (j < ns && strcmp(sums[j].name, list[i].name) != 0) j++;
        if (j == ns) {
            sums[ns].name = list[i].name;
            ns++;
        }
        sums[j].launches++;
        sums[j].nanos += (uint64_t)(t1 - t0);
    }
    for (size_t i = 0; i < n; i++) clReleaseEvent(evs[i]);
    free(evs);
    free(list);
    if (err != CL_SUCCESS) {
        free(sums);
        lean_dec(arr);
        return numleanopencl_io_error_cl("waiting for the profiling events", err);
    }
    for (size_t j = 0; j < ns; j++) {
        lean_object* kt = lean_alloc_ctor(0, 3, 0);
        lean_ctor_set(kt, 0, lean_mk_string(sums[j].name));
        lean_ctor_set(kt, 1, lean_uint64_to_nat(sums[j].launches));
        lean_ctor_set(kt, 2, lean_uint64_to_nat(sums[j].nanos));
        arr = lean_array_push(arr, kt);
    }
    free(sums);
    return lean_io_result_mk_ok(arr);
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
