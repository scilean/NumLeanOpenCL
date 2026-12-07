/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// The program cache (design rule 6): programs are built from the embedded sources once per
// (source, options), kernels are created once per program, and launches are serialised per kernel. A program may
// also have a generated *prelude* (the kernel maps, `numleanopencl_kmap.c`: the printed expression and its parameter
// list as `#define`s) compiled before the embedded source; it is part of the key, so each printed kernel is built
// once per process (the key is the printed text, never an expression value).
// The scalar kernels (`opencl/scalar.cl`, `numleanopencl_scalar.c`) are built and launched through it, and may write
// their result into an operand's buffer (also the complex program, `T = float2`).
//
// Concurrency. Every launch looks its kernel up here, from any task, so the lookup of a kernel that exists takes no
// lock: the kernels are in a hash table of `_Atomic` bucket heads, an entry is filled in before it is published with
// a release store and is never changed or freed after, and a reader walks a bucket from an acquire load (comparing
// the hash, then the strings). Creating a kernel and building a program take `g_cache_mutex`, but never across the
// OpenCL calls: a program being built has an entry in the `building` state, inserted under the mutex; the task that
// inserted it builds it with the mutex released, and publishes it (or removes the entry when the build fails:
// failures are not cached) and wakes the tasks waiting for the same program (`g_cache_cond`). So a build of one
// program delays only the tasks that need that program, never a launch of another kernel. A kernel is created with
// the mutex released too; when two tasks create the same kernel at once, the second one releases its copy and takes
// the published one. The per-kernel `launch_mutex` serialises `clSetKernelArg` + `clEnqueueNDRangeKernel` on a
// shared `cl_kernel` (`numleanopencl_launch`).
#include "numleanopencl.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The key of a program: the source name (an embedded source, or `<generated>` for a whole generated text), the
// options and the prelude (or none). Of a kernel: that and the kernel name.
typedef struct program_entry {
    uint64_t hash;
    const char* source;  // `numleanopencl_source.name` (static)
    char* options;
    char* prelude;  // NULL: none
    int ready;      // 0: being built by the task that inserted the entry (only read and written under the mutex)
    cl_program program;
    struct program_entry* next;
} program_entry;

struct numleanopencl_kernel {
    cl_kernel kernel;
    uint64_t hash;
    const char* source;
    char* options;
    char* prelude;
    char* name;  // the kernel name, also for the profiling list (kernels live as long as the process)
    pthread_mutex_t launch_mutex;
    struct numleanopencl_kernel* next;  // set before the entry is published, never changed after
};

#define PROGRAM_BUCKETS 1024
#define KERNEL_BUCKETS 4096

static pthread_mutex_t g_cache_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cache_cond = PTHREAD_COND_INITIALIZER;  // a build finished (published or removed)
static program_entry* g_programs[PROGRAM_BUCKETS];               // under `g_cache_mutex`
static numleanopencl_kernel* _Atomic g_kernels[KERNEL_BUCKETS];  // read without a lock, written under the mutex
static _Atomic uint64_t g_builds = 0;

uint64_t numleanopencl_program_builds(void) {
    return atomic_load_explicit(&g_builds, memory_order_relaxed);
}

static const numleanopencl_source* find_source(const char* name) {
    for (size_t i = 0; i < numleanopencl_sources_count; i++)
        if (strcmp(numleanopencl_sources[i].name, name) == 0) return &numleanopencl_sources[i];
    return NULL;
}

// A 64-bit hash of a string, eight bytes at a time (the preludes are kilobytes long and hashed on every launch).
static uint64_t hash_str(uint64_t h, const char* s) {
    size_t n = strlen(s);
    const uint64_t m = 0x9E3779B97F4A7C15ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, s + i, 8);
        h = (h ^ w) * m;
        h ^= h >> 29;
    }
    uint64_t w = 0;
    memcpy(&w, s + i, n - i);
    h = (h ^ w ^ ((uint64_t)n << 56)) * m;
    h ^= h >> 32;
    return h;
}

static uint64_t hash_program(const char* source, const char* options, const char* prelude) {
    uint64_t h = hash_str(0x243F6A8885A308D3ull, source);
    h = hash_str(h, options);
    return prelude ? hash_str(h, prelude) : (h ^ 0x5bd1e995u) * 0x9E3779B97F4A7C15ull;
}

static int same_prelude(const char* a, const char* b) {
    return a == NULL ? b == NULL : (b != NULL && strcmp(a, b) == 0);
}

static char* dup_str(const char* s) {
    if (!s) return NULL;
    char* r = strdup(s);
    if (!r) lean_internal_panic_out_of_memory();
    return r;
}

static void set_err_cl(char* err, size_t errlen, const char* what, cl_int e) {
    snprintf(err, errlen, "NumLeanOpenCL: %s failed: %s (%d)", what, numleanopencl_error_name(e), (int)e);
}

// Called without `g_cache_mutex`.
static cl_program build_program(const numleanopencl_runtime* rt, const numleanopencl_source* src,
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

// Caller holds `g_cache_mutex`.
static program_entry** find_program_locked(uint64_t h, const char* source, const char* options, const char* prelude) {
    for (program_entry** pp = &g_programs[h % PROGRAM_BUCKETS]; *pp; pp = &(*pp)->next) {
        program_entry* p = *pp;
        if (p->hash == h && strcmp(p->source, source) == 0 && strcmp(p->options, options) == 0 &&
            same_prelude(p->prelude, prelude))
            return pp;
    }
    return NULL;
}

// The source of a program (`source == NULL`: the prelude alone, a whole generated text,
// `numleanopencl_get_kernel_text`).
static const numleanopencl_source generated = {"<generated>", "", 0};

static const numleanopencl_source* resolve_source(const char* source) {
    return source ? find_source(source) : &generated;
}

// The built program, or NULL with a message in `err`. Takes `g_cache_mutex` only around the table operations.
static program_entry* get_program(const char* source, const char* prelude, const char* options, char* err,
                                  size_t errlen) {
    const numleanopencl_runtime* rt = numleanopencl_rt();
    if (!rt) {
        snprintf(err, errlen, "%s", numleanopencl_init_message());
        return NULL;
    }
    // Design rule 5: no relaxed floating-point flag ever reaches the compiler (the only flag the cache adds itself is
    // `-cl-fp32-correctly-rounded-divide-sqrt`; `options` are `-D` macros).
    static const char* const forbidden[] = {"-cl-fast-relaxed-math", "-cl-mad-enable",
                                            "-cl-unsafe-math-optimizations", "-cl-finite-math-only",
                                            "-cl-no-signed-zeros"};
    for (size_t i = 0; i < sizeof forbidden / sizeof *forbidden; i++)
        if (strstr(options, forbidden[i])) {
            snprintf(err, errlen, "NumLeanOpenCL: build option %s is not allowed (deterministic kernels)", forbidden[i]);
            return NULL;
        }
    const numleanopencl_source* src = resolve_source(source);
    if (!src) {
        snprintf(err, errlen, "NumLeanOpenCL: no embedded kernel source named \"%s\"", source);
        return NULL;
    }
    uint64_t h = hash_program(src->name, options, prelude);
    pthread_mutex_lock(&g_cache_mutex);
    program_entry** pp;
    while ((pp = find_program_locked(h, src->name, options, prelude)) != NULL) {
        if ((*pp)->ready) {
            program_entry* p = *pp;
            pthread_mutex_unlock(&g_cache_mutex);
            return p;
        }
        // another task builds it: wait for its result (the entry is published or removed)
        pthread_cond_wait(&g_cache_cond, &g_cache_mutex);
    }
    program_entry* p = malloc(sizeof *p);
    if (!p) lean_internal_panic_out_of_memory();
    p->hash = h;
    p->source = src->name;
    p->options = dup_str(options);
    p->prelude = dup_str(prelude);
    p->ready = 0;
    p->program = NULL;
    p->next = g_programs[h % PROGRAM_BUCKETS];
    g_programs[h % PROGRAM_BUCKETS] = p;
    pthread_mutex_unlock(&g_cache_mutex);
    cl_program prog = build_program(rt, src, prelude, options, err, errlen);
    pthread_mutex_lock(&g_cache_mutex);
    if (prog) {
        p->program = prog;
        p->ready = 1;
    } else {
        pp = find_program_locked(h, src->name, options, prelude);  // the entry is still there (only its builder removes it)
        *pp = p->next;
    }
    pthread_cond_broadcast(&g_cache_cond);
    pthread_mutex_unlock(&g_cache_mutex);
    if (!prog) {
        free(p->options);
        free(p->prelude);
        free(p);
        return NULL;
    }
    return p;
}

cl_program numleanopencl_get_program(const char* source, const char* options, char* err, size_t errlen) {
    program_entry* e = get_program(source, NULL, options, err, errlen);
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

// The published kernel of the key, or NULL. No lock: the bucket head is loaded with acquire, and an entry is
// immutable once published.
static numleanopencl_kernel* find_kernel(uint64_t h, const char* source, const char* options, const char* prelude,
                                         const char* kernel_name) {
    for (numleanopencl_kernel* k = atomic_load_explicit(&g_kernels[h % KERNEL_BUCKETS], memory_order_acquire); k;
         k = k->next)
        if (k->hash == h && strcmp(k->name, kernel_name) == 0 && strcmp(k->options, options) == 0 &&
            strcmp(k->source, source) == 0 && same_prelude(k->prelude, prelude))
            return k;
    return NULL;
}

numleanopencl_kernel* numleanopencl_get_kernel_prelude(const char* source, const char* prelude, const char* options,
                                                       const char* kernel_name, char* err, size_t errlen) {
    // The hot path: the kernel exists (no lock).
    const char* sname = source ? source : generated.name;
    uint64_t h = hash_str(hash_program(sname, options, prelude), kernel_name);
    numleanopencl_kernel* k = find_kernel(h, sname, options, prelude, kernel_name);
    if (k) return k;
    // First use: the program (built once, without the lock), then the kernel.
    program_entry* pe = get_program(source, prelude, options, err, errlen);
    if (!pe) return NULL;
    cl_int e;
    cl_kernel ck = clCreateKernel(pe->program, kernel_name, &e);
    if (e != CL_SUCCESS) {
        char what[256];
        snprintf(what, sizeof what, "clCreateKernel(%s, %s)", sname, kernel_name);
        set_err_cl(err, errlen, what, e);
        return NULL;
    }
    pthread_mutex_lock(&g_cache_mutex);
    k = find_kernel(h, pe->source, options, prelude, kernel_name);
    if (!k) {
        k = malloc(sizeof *k);
        if (!k) lean_internal_panic_out_of_memory();
        k->kernel = ck;
        k->hash = h;
        k->source = pe->source;
        k->options = pe->options;  // the program's copies live as long as the process
        k->prelude = pe->prelude;
        k->name = dup_str(kernel_name);
        pthread_mutex_init(&k->launch_mutex, NULL);
        k->next = atomic_load_explicit(&g_kernels[h % KERNEL_BUCKETS], memory_order_relaxed);
        atomic_store_explicit(&g_kernels[h % KERNEL_BUCKETS], k, memory_order_release);
        ck = NULL;
    }
    pthread_mutex_unlock(&g_cache_mutex);
    if (ck) clReleaseKernel(ck);  // another task published the kernel first
    return k;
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
