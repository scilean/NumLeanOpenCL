/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
// Runtime core of the OpenCL backend (design rules 4 and 9): the process-wide context, device and
// in-order queue created lazily, device selection, error names and panics, the counters, and the
// IO entry points `init`, `deviceInfo`, `deviceNames`, `counters`, `resetCounters`. The counters
// are also bumped by the device scalar externs and scalar kernels (`numleanopencl_scalar.c`, real and complex; an in-place result allocates nothing).
#define _GNU_SOURCE
#include "numleanopencl.h"

#include <ctype.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <CL/cl_ext.h>

// ---------------------------------------------------------------------------------------------
// Error names
// ---------------------------------------------------------------------------------------------

const char* numleanopencl_error_name(cl_int err) {
#define E(x) case x: return #x;
    switch (err) {
    E(CL_SUCCESS)
    E(CL_DEVICE_NOT_FOUND)
    E(CL_DEVICE_NOT_AVAILABLE)
    E(CL_COMPILER_NOT_AVAILABLE)
    E(CL_MEM_OBJECT_ALLOCATION_FAILURE)
    E(CL_OUT_OF_RESOURCES)
    E(CL_OUT_OF_HOST_MEMORY)
    E(CL_PROFILING_INFO_NOT_AVAILABLE)
    E(CL_MEM_COPY_OVERLAP)
    E(CL_IMAGE_FORMAT_MISMATCH)
    E(CL_IMAGE_FORMAT_NOT_SUPPORTED)
    E(CL_BUILD_PROGRAM_FAILURE)
    E(CL_MAP_FAILURE)
    E(CL_MISALIGNED_SUB_BUFFER_OFFSET)
    E(CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST)
    E(CL_COMPILE_PROGRAM_FAILURE)
    E(CL_LINKER_NOT_AVAILABLE)
    E(CL_LINK_PROGRAM_FAILURE)
    E(CL_DEVICE_PARTITION_FAILED)
    E(CL_KERNEL_ARG_INFO_NOT_AVAILABLE)
    E(CL_INVALID_VALUE)
    E(CL_INVALID_DEVICE_TYPE)
    E(CL_INVALID_PLATFORM)
    E(CL_INVALID_DEVICE)
    E(CL_INVALID_CONTEXT)
    E(CL_INVALID_QUEUE_PROPERTIES)
    E(CL_INVALID_COMMAND_QUEUE)
    E(CL_INVALID_HOST_PTR)
    E(CL_INVALID_MEM_OBJECT)
    E(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR)
    E(CL_INVALID_IMAGE_SIZE)
    E(CL_INVALID_SAMPLER)
    E(CL_INVALID_BINARY)
    E(CL_INVALID_BUILD_OPTIONS)
    E(CL_INVALID_PROGRAM)
    E(CL_INVALID_PROGRAM_EXECUTABLE)
    E(CL_INVALID_KERNEL_NAME)
    E(CL_INVALID_KERNEL_DEFINITION)
    E(CL_INVALID_KERNEL)
    E(CL_INVALID_ARG_INDEX)
    E(CL_INVALID_ARG_VALUE)
    E(CL_INVALID_ARG_SIZE)
    E(CL_INVALID_KERNEL_ARGS)
    E(CL_INVALID_WORK_DIMENSION)
    E(CL_INVALID_WORK_GROUP_SIZE)
    E(CL_INVALID_WORK_ITEM_SIZE)
    E(CL_INVALID_GLOBAL_OFFSET)
    E(CL_INVALID_EVENT_WAIT_LIST)
    E(CL_INVALID_EVENT)
    E(CL_INVALID_OPERATION)
    E(CL_INVALID_GL_OBJECT)
    E(CL_INVALID_BUFFER_SIZE)
    E(CL_INVALID_MIP_LEVEL)
    E(CL_INVALID_GLOBAL_WORK_SIZE)
    E(CL_INVALID_PROPERTY)
    E(CL_INVALID_IMAGE_DESCRIPTOR)
    E(CL_INVALID_COMPILER_OPTIONS)
    E(CL_INVALID_LINKER_OPTIONS)
    E(CL_INVALID_DEVICE_PARTITION_COUNT)
    E(CL_INVALID_PIPE_SIZE)
    E(CL_INVALID_DEVICE_QUEUE)
    E(CL_INVALID_SPEC_ID)
    E(CL_MAX_SIZE_RESTRICTION_EXCEEDED)
    // Extensions: Khronos ICD loader and the GL sharing extension.
    case -1000: return "CL_INVALID_GL_SHAREGROUP_REFERENCE_KHR";
    case -1001: return "CL_PLATFORM_NOT_FOUND_KHR";
    default: return "CL_UNKNOWN_ERROR";
    }
#undef E
}

// A pure entry point that fails stops the program: it has no value to return that its logical body describes
// (a default value would compute on with other values than the semantics: NumLeanNativeFalse
// `device/runtime-cannot-start`). `lean_internal_panic` prints the message and exits with code 1, whatever
// `LEAN_ABORT_ON_PANIC` says. The IO entry points report errors as IO errors instead.
lean_object* numleanopencl_panic_msg(lean_object* dflt, const char* msg) {
    lean_dec(dflt);
    lean_internal_panic(msg);
}

lean_object* numleanopencl_panic_cl(lean_object* dflt, const char* what, cl_int err) {
    char buf[512];
    snprintf(buf, sizeof buf, "NumLeanOpenCL: %s failed: %s (%d)", what, numleanopencl_error_name(err), (int)err);
    return numleanopencl_panic_msg(dflt, buf);
}

lean_object* numleanopencl_panic_init(lean_object* dflt) {
    return numleanopencl_panic_msg(dflt, numleanopencl_init_message());
}

lean_obj_res numleanopencl_io_error_msg(const char* msg) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

lean_obj_res numleanopencl_io_error_cl(const char* what, cl_int err) {
    char buf[512];
    snprintf(buf, sizeof buf, "NumLeanOpenCL: %s failed: %s (%d)", what, numleanopencl_error_name(err), (int)err);
    return numleanopencl_io_error_msg(buf);
}

lean_obj_res numleanopencl_io_error_init(void) {
    return numleanopencl_io_error_msg(numleanopencl_init_message());
}

// ---------------------------------------------------------------------------------------------
// Counters
// ---------------------------------------------------------------------------------------------

_Atomic uint64_t numleanopencl_counters[NUMLEANOPENCL_COUNT_N];

// `NumLean.OpenCL.counters : IO Counters`: the structure has one `Nat` field per counter, in the
// order of `numleanopencl_counter`.
LEAN_EXPORT lean_obj_res numleanopencl_counters_get(lean_obj_arg world) {
    (void)world;
    lean_object* s = lean_alloc_ctor(0, NUMLEANOPENCL_COUNT_N, 0);
    for (int i = 0; i < NUMLEANOPENCL_COUNT_N; i++) {
        uint64_t v = atomic_load_explicit(&numleanopencl_counters[i], memory_order_relaxed);
        lean_ctor_set(s, i, lean_uint64_to_nat(v));
    }
    return lean_io_result_mk_ok(s);
}

LEAN_EXPORT lean_obj_res numleanopencl_counters_reset(lean_obj_arg world) {
    (void)world;
    for (int i = 0; i < NUMLEANOPENCL_COUNT_N; i++)
        atomic_store_explicit(&numleanopencl_counters[i], 0, memory_order_relaxed);
    return lean_io_result_mk_ok(lean_box(0));
}

// Test hook: `NumLean.OpenCL.debugAddCounter idx n`.
LEAN_EXPORT lean_obj_res numleanopencl_counters_debug_add(uint32_t idx, uint64_t n, lean_obj_arg world) {
    (void)world;
    if (idx >= NUMLEANOPENCL_COUNT_N) return numleanopencl_io_error_msg("debugAddCounter: no such counter");
    numleanopencl_count((numleanopencl_counter)idx, n);
    return lean_io_result_mk_ok(lean_box(0));
}

// ---------------------------------------------------------------------------------------------
// Local-size cap (test knob)
// ---------------------------------------------------------------------------------------------

static _Atomic size_t g_local_size_cap = 0;

size_t numleanopencl_local_size_cap(void) {
    return atomic_load_explicit(&g_local_size_cap, memory_order_relaxed);
}

// `NumLean.OpenCL.debugSetLocalSizeCap (n : @& Nat) : IO Unit`: 0 removes the cap. A `Nat` that is not
// a scalar is an IO error.
LEAN_EXPORT lean_obj_res numleanopencl_debug_set_local_size_cap(b_lean_obj_arg n, lean_obj_arg world) {
    (void)world;
    if (!lean_is_scalar(n)) return numleanopencl_io_error_msg("debugSetLocalSizeCap: the cap is too large");
    atomic_store_explicit(&g_local_size_cap, lean_unbox(n), memory_order_relaxed);
    return lean_io_result_mk_ok(lean_box(0));
}

// ---------------------------------------------------------------------------------------------
// Device enumeration and selection
// ---------------------------------------------------------------------------------------------

#define MAX_PLATFORMS 16
#define MAX_DEVICES 64

typedef struct {
    cl_platform_id platform;
    cl_device_id device;
    cl_device_type type;
    char platform_name[256];
    char device_name[256];
} device_entry;

// Every device of every platform, in the order of `OpenCL.deviceNames`. Returns the OpenCL error
// of `clGetPlatformIDs` (the count is then 0); a platform without devices is skipped.
static cl_int enumerate_devices(device_entry* out, size_t* count) {
    *count = 0;
    cl_platform_id platforms[MAX_PLATFORMS];
    cl_uint nplatforms = 0;
    cl_int err = clGetPlatformIDs(MAX_PLATFORMS, platforms, &nplatforms);
    if (err != CL_SUCCESS) return err;
    for (cl_uint i = 0; i < nplatforms && i < MAX_PLATFORMS; i++) {
        char pname[256] = {0};
        clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME, sizeof pname, pname, NULL);
        cl_device_id devices[MAX_DEVICES];
        cl_uint ndevices = 0;
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, MAX_DEVICES, devices, &ndevices) != CL_SUCCESS) continue;
        for (cl_uint j = 0; j < ndevices && j < MAX_DEVICES && *count < MAX_DEVICES; j++) {
            device_entry* e = &out[(*count)++];
            e->platform = platforms[i];
            e->device = devices[j];
            e->type = 0;
            clGetDeviceInfo(devices[j], CL_DEVICE_TYPE, sizeof e->type, &e->type, NULL);
            memcpy(e->platform_name, pname, sizeof pname);
            e->device_name[0] = 0;
            clGetDeviceInfo(devices[j], CL_DEVICE_NAME, sizeof e->device_name, e->device_name, NULL);
            e->device_name[sizeof e->device_name - 1] = 0;
        }
    }
    return CL_SUCCESS;
}

static void entry_label(const device_entry* e, char* buf, size_t n) {
    snprintf(buf, n, "%s / %s", e->platform_name, e->device_name);
}

// `NumLean.OpenCL.deviceNames : IO (Array String)`: "platform / device" for every OpenCL device.
LEAN_EXPORT lean_obj_res numleanopencl_device_names(lean_obj_arg world) {
    (void)world;
    lean_object* names = lean_mk_empty_array();
    device_entry entries[MAX_DEVICES];
    size_t n = 0;
    if (enumerate_devices(entries, &n) != CL_SUCCESS) return lean_io_result_mk_ok(names);
    for (size_t i = 0; i < n; i++) {
        char line[600];
        entry_label(&entries[i], line, sizeof line);
        names = lean_array_push(names, lean_mk_string(line));
    }
    return lean_io_result_mk_ok(names);
}

static int contains_ci(const char* hay, const char* needle) {
    size_t nl = strlen(needle);
    if (nl == 0) return 1;
    for (; *hay; hay++) {
        size_t k = 0;
        while (k < nl && hay[k] && tolower((unsigned char)hay[k]) == tolower((unsigned char)needle[k])) k++;
        if (k == nl) return 1;
    }
    return 0;
}

static int all_digits(const char* s) {
    if (!*s) return 0;
    for (; *s; s++)
        if (!isdigit((unsigned char)*s)) return 0;
    return 1;
}

// The syntax of `NUMLEAN_OPENCL_DEVICE`: unset or empty = default (the first GPU, else the first
// CPU, else the first device); only decimal digits = an index into `deviceNames`; anything else =
// the first device whose "platform / device" string contains it, ignoring case.
// Returns the index, or -1 with `msg` set.
static long select_device(const device_entry* es, size_t n, char* msg, size_t msglen) {
    const char* env = getenv("NUMLEAN_OPENCL_DEVICE");
    if (n == 0) {
        snprintf(msg, msglen, "NumLeanOpenCL: no OpenCL device found");
        return -1;
    }
    if (!env || !*env) {
        static const cl_device_type kinds[] = {CL_DEVICE_TYPE_GPU, CL_DEVICE_TYPE_CPU};
        for (size_t k = 0; k < sizeof kinds / sizeof kinds[0]; k++)
            for (size_t i = 0; i < n; i++)
                if (es[i].type & kinds[k]) return (long)i;
        return 0;
    }
    if (all_digits(env)) {
        char* end;
        unsigned long idx = strtoul(env, &end, 10);
        if (idx < n) return (long)idx;
    } else {
        for (size_t i = 0; i < n; i++) {
            char label[600];
            entry_label(&es[i], label, sizeof label);
            if (contains_ci(label, env)) return (long)i;
        }
    }
    size_t off = (size_t)snprintf(msg, msglen, "NumLeanOpenCL: NUMLEAN_OPENCL_DEVICE=\"%s\" matches no device; available:", env);
    for (size_t i = 0; i < n && off < msglen; i++) {
        char label[600];
        entry_label(&es[i], label, sizeof label);
        off += (size_t)snprintf(msg + off, msglen - off, " [%zu] %s;", i, label);
    }
    return -1;
}

// **The selection of the device, once per process**: the enumeration and the rule of `NUMLEAN_OPENCL_DEVICE`
// (`select_device`) run once, and both the tuning of the device (`selectedDeviceName`, read by
// `NumLeanOpenCL/Kernel/Tuning/Built.lean`) and `init` use that result: the device whose tuning entry a run uses is
// the device it runs on, whatever happens to the environment later in the process.
static device_entry g_sel_entries[MAX_DEVICES];
static size_t g_sel_n = 0;
static long g_sel_idx = -1;
static cl_int g_sel_err = CL_SUCCESS;
static char g_sel_msg[2048] = "";
static pthread_once_t g_sel_once = PTHREAD_ONCE_INIT;

static void select_once(void) {
    g_sel_err = enumerate_devices(g_sel_entries, &g_sel_n);
    if (g_sel_err == CL_SUCCESS) g_sel_idx = select_device(g_sel_entries, g_sel_n, g_sel_msg, sizeof g_sel_msg);
}

// `NumLean.OpenCL.selectedDeviceName : IO String`: "platform / device" of the device that `init` selects (the
// selection of the process, `select_once`), without creating a context or a queue, so that it can run before
// `enableProfiling`; "" when there is no device or the variable matches none.
LEAN_EXPORT lean_obj_res numleanopencl_selected_device_name(lean_obj_arg world) {
    (void)world;
    char line[600] = "";
    pthread_once(&g_sel_once, select_once);
    if (g_sel_err == CL_SUCCESS && g_sel_idx >= 0) entry_label(&g_sel_entries[g_sel_idx], line, sizeof line);
    return lean_io_result_mk_ok(lean_mk_string(line));
}

// ---------------------------------------------------------------------------------------------
// Lazy initialisation
// ---------------------------------------------------------------------------------------------

static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static int g_init_ok = 0;
static char g_init_msg[2048] = "";
static numleanopencl_runtime g_rt;
// Queue profiling is chosen before init (`OpenCL.enableProfiling`); `g_init_done` is set when the
// first initialisation attempt has finished (successful or not).
static _Atomic int g_prof_requested = 0;
static _Atomic int g_fma_requested = 0;
static _Atomic int g_init_done = 0;
// The requests (`enableProfiling`, `enableFMA`) and the start of the initialisation are serialised by
// `g_request_mutex`: the initialisation reads the requests under it and sets `g_init_started`, so a request either
// reaches the initialisation or sees that it has started (and then waits for it and reports what it chose). Without
// it, a request racing a first initialisation in another task could be lost while it returned success. The mutex is
// never held across OpenCL calls.
static pthread_mutex_t g_request_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_init_started = 0;
static int g_req_prof = 0, g_req_fma = 0;  // the requests as the initialisation read them

static int init_fail_cl(const char* what, cl_int err) {
    snprintf(g_init_msg, sizeof g_init_msg, "NumLeanOpenCL: %s failed: %s (%d)", what, numleanopencl_error_name(err), (int)err);
    return 0;
}

static void query_capabilities(numleanopencl_runtime* rt) {
    cl_device_id d = rt->device;
    clGetPlatformInfo(rt->platform, CL_PLATFORM_NAME, sizeof rt->platform_name, rt->platform_name, NULL);
    clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof rt->device_name, rt->device_name, NULL);
    clGetDeviceInfo(d, CL_DEVICE_VERSION, sizeof rt->version, rt->version, NULL);
    rt->version_major = 1;
    rt->version_minor = 0;
    sscanf(rt->version, "OpenCL %u.%u", &rt->version_major, &rt->version_minor);
    rt->single_fp_config = 0;
    clGetDeviceInfo(d, CL_DEVICE_SINGLE_FP_CONFIG, sizeof rt->single_fp_config, &rt->single_fp_config, NULL);
    rt->fp32_correct_div_sqrt = (rt->single_fp_config & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) != 0;
    // Double precision: a non-zero CL_DEVICE_DOUBLE_FP_CONFIG (OpenCL 1.2+ and 3.0 with __opencl_c_fp64;
    // the extension string as a fallback for drivers that leave the query at 0).
    rt->double_fp_config = 0;
    clGetDeviceInfo(d, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof rt->double_fp_config, &rt->double_fp_config, NULL);
    rt->fp64 = rt->double_fp_config != 0;
    if (!rt->fp64) {
        size_t extlen = 0;
        if (clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, 0, NULL, &extlen) == CL_SUCCESS && extlen > 0) {
            char* ext = malloc(extlen + 1);
            if (ext && clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, extlen, ext, NULL) == CL_SUCCESS) {
                ext[extlen] = 0;
                rt->fp64 = strstr(ext, "cl_khr_fp64") != NULL;
            }
            free(ext);
        }
    }
    cl_device_type type = 0;
    clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof type, &type, NULL);
    rt->is_gpu = (type & CL_DEVICE_TYPE_GPU) != 0;
    char vendor[256] = "";
    clGetDeviceInfo(d, CL_DEVICE_VENDOR, sizeof vendor, vendor, NULL);
    rt->is_nvidia = strstr(vendor, "NVIDIA") != NULL || strstr(rt->platform_name, "NVIDIA") != NULL;
    rt->compute_units = 1;
    clGetDeviceInfo(d, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof rt->compute_units, &rt->compute_units, NULL);
    clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof rt->max_work_group_size, &rt->max_work_group_size, NULL);
    clGetDeviceInfo(d, CL_DEVICE_LOCAL_MEM_SIZE, sizeof rt->local_mem_size, &rt->local_mem_size, NULL);
    clGetDeviceInfo(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof rt->max_mem_alloc_size, &rt->max_mem_alloc_size, NULL);
    clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof rt->global_mem_size, &rt->global_mem_size, NULL);
    clGetDeviceInfo(d, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof rt->mem_base_addr_align, &rt->mem_base_addr_align, NULL);
    rt->profiling_timer_resolution = 0;
    clGetDeviceInfo(d, CL_DEVICE_PROFILING_TIMER_RESOLUTION, sizeof rt->profiling_timer_resolution,
                    &rt->profiling_timer_resolution, NULL);
}

static int do_init(void) {
    // the selection of the process (`select_once`): the device of the tuning entry is the device of the run
    pthread_once(&g_sel_once, select_once);
    if (g_sel_err != CL_SUCCESS) return init_fail_cl("clGetPlatformIDs", g_sel_err);
    if (g_sel_idx < 0) {
        snprintf(g_init_msg, sizeof g_init_msg, "%s", g_sel_msg);
        return 0;
    }
    const device_entry* entries = g_sel_entries;
    long idx = g_sel_idx;
    cl_int err;
    numleanopencl_runtime* rt = &g_rt;
    memset(rt, 0, sizeof *rt);
    rt->platform = entries[idx].platform;
    rt->device = entries[idx].device;
    rt->profiling = g_req_prof;
    const char* fma_env = getenv("NUMLEAN_OPENCL_FMA");
    rt->fma = g_req_fma || (fma_env && strcmp(fma_env, "1") == 0);
    query_capabilities(rt);
    cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)rt->platform, 0};
    rt->context = clCreateContext(props, 1, &rt->device, NULL, NULL, &err);
    if (err != CL_SUCCESS) return init_fail_cl("clCreateContext", err);
    if (rt->version_major >= 2) {
        const cl_queue_properties qprops[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
        rt->queue = clCreateCommandQueueWithProperties(rt->context, rt->device, rt->profiling ? qprops : NULL, &err);
        if (err != CL_SUCCESS) {
            clReleaseContext(rt->context);
            return init_fail_cl("clCreateCommandQueueWithProperties", err);
        }
        // Opt-in (`NUMLEAN_OPENCL_XFER=1`): on the RTX 5070 Ti the overlap gained about 2% on a streaming upload+GEMM
        // loop (the host-side copy and the GEMM dominate) while uploads alone got slower.
        const char* xfer_env = getenv("NUMLEAN_OPENCL_XFER");
        if (xfer_env && strcmp(xfer_env, "1") == 0) {
            cl_int e2;
            rt->xfer_queue = clCreateCommandQueueWithProperties(rt->context, rt->device, NULL, &e2);
            if (e2 != CL_SUCCESS) rt->xfer_queue = NULL;
        }
    } else {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        rt->queue = clCreateCommandQueue(rt->context, rt->device, rt->profiling ? CL_QUEUE_PROFILING_ENABLE : 0, &err);
#pragma GCC diagnostic pop
        if (err != CL_SUCCESS) {
            clReleaseContext(rt->context);
            return init_fail_cl("clCreateCommandQueue", err);
        }
    }
    return 1;
}

static void init_once(void) {
    pthread_mutex_lock(&g_request_mutex);
    g_init_started = 1;
    g_req_prof = atomic_load_explicit(&g_prof_requested, memory_order_relaxed);
    g_req_fma = atomic_load_explicit(&g_fma_requested, memory_order_relaxed);
    pthread_mutex_unlock(&g_request_mutex);
    g_init_ok = do_init();
    atomic_store_explicit(&g_init_done, 1, memory_order_release);
}

int numleanopencl_ensure_init(void) {
    pthread_once(&g_once, init_once);
    return g_init_ok;
}

const numleanopencl_runtime* numleanopencl_rt(void) {
    return numleanopencl_ensure_init() ? &g_rt : NULL;
}

const char* numleanopencl_init_message(void) {
    return g_init_msg;
}

cl_context numleanopencl_context(void) {
    return numleanopencl_ensure_init() ? g_rt.context : NULL;
}

cl_command_queue numleanopencl_queue(void) {
    return numleanopencl_ensure_init() ? g_rt.queue : NULL;
}

// `NumLean.OpenCL.init : IO Unit`.
LEAN_EXPORT lean_obj_res numleanopencl_init(lean_obj_arg world) {
    (void)world;
    if (!numleanopencl_ensure_init()) return numleanopencl_io_error_init();
    return lean_io_result_mk_ok(lean_box(0));
}

// A request made before the initialisation (`enableProfiling`, `enableFMA`): recorded under `g_request_mutex` if the
// initialisation has not started; otherwise it waits for the initialisation to finish, and the caller reads what it
// chose from `g_rt`. Returns 0 when the request was recorded, 1 when the initialisation had started.
static int request_before_init(_Atomic int* flag) {
    pthread_mutex_lock(&g_request_mutex);
    int started = g_init_started;
    if (!started) atomic_store_explicit(flag, 1, memory_order_relaxed);
    pthread_mutex_unlock(&g_request_mutex);
    if (started) numleanopencl_ensure_init();  // waits for a concurrent first initialisation to finish
    return started;
}

// `NumLean.OpenCL.enableProfiling : IO Unit`: the queue is created with CL_QUEUE_PROFILING_ENABLE at
// init, so this must come first. A no-op when profiling is already on; an IO error when OpenCL was
// already initialised without profiling (or failed to initialise), also when another task initialised it at the
// same time (the request either reaches the initialisation or fails: it is never lost). Call it before any other
// use.
LEAN_EXPORT lean_obj_res numleanopencl_enable_profiling(lean_obj_arg world) {
    (void)world;
    if (!request_before_init(&g_prof_requested)) return lean_io_result_mk_ok(lean_box(0));
    if (!g_init_ok) return numleanopencl_io_error_init();
    if (g_rt.profiling) return lean_io_result_mk_ok(lean_box(0));
    return numleanopencl_io_error_msg(
        "NumLeanOpenCL: enableProfiling must be called before OpenCL is initialised (the queue was created without profiling)");
}

// `NumLean.OpenCL.enableFMA : IO Unit`: the reductions' accumulations use fused multiply-add (`-DUSE_FMA=1`).
// Before init only (an IO error afterwards unless it is already on), as `enableProfiling`.
LEAN_EXPORT lean_obj_res numleanopencl_enable_fma(lean_obj_arg world) {
    (void)world;
    if (!request_before_init(&g_fma_requested)) return lean_io_result_mk_ok(lean_box(0));
    if (!g_init_ok) return numleanopencl_io_error_init();
    if (g_rt.fma) return lean_io_result_mk_ok(lean_box(0));
    return numleanopencl_io_error_msg("NumLeanOpenCL: enableFMA must be called before OpenCL is initialised");
}

// `NumLean.OpenCL.fmaEnabled : IO Bool`: as `profilingEnabled`, for FMA (also `NUMLEAN_OPENCL_FMA=1`).
LEAN_EXPORT lean_obj_res numleanopencl_fma_enabled(lean_obj_arg world) {
    (void)world;
    int on;
    if (atomic_load_explicit(&g_init_done, memory_order_acquire)) on = g_init_ok && g_rt.fma;
    else {
        const char* fma_env = getenv("NUMLEAN_OPENCL_FMA");
        on = atomic_load_explicit(&g_fma_requested, memory_order_acquire) || (fma_env && strcmp(fma_env, "1") == 0);
    }
    return lean_io_result_mk_ok(lean_box(on ? 1 : 0));
}

// `NumLean.OpenCL.profilingEnabled : IO Bool`: the queue profiles (after init), or profiling has been
// requested and the queue will (before init). Does not initialise OpenCL.
LEAN_EXPORT lean_obj_res numleanopencl_profiling_enabled(lean_obj_arg world) {
    (void)world;
    int on = atomic_load_explicit(&g_init_done, memory_order_acquire)
                 ? (g_init_ok && g_rt.profiling)
                 : atomic_load_explicit(&g_prof_requested, memory_order_acquire);
    return lean_io_result_mk_ok(lean_box(on ? 1 : 0));
}

// `NumLean.OpenCL.deviceInfo : IO String`.
LEAN_EXPORT lean_obj_res numleanopencl_device_info(lean_obj_arg world) {
    (void)world;
    const numleanopencl_runtime* rt = numleanopencl_rt();
    if (!rt) return numleanopencl_io_error_init();
    char buf[2048];
    snprintf(buf, sizeof buf,
             "platform: %s\n"
             "device: %s\n"
             "version: %s\n"
             "fp32 correctly rounded divide/sqrt: %s\n"
             "fp64 (double precision): %s\n"
             "compute units: %u\n"
             "max work-group size: %zu\n"
             "local memory: %llu bytes\n"
             "max allocation: %llu bytes\n"
             "base address alignment: %u bits\n"
             "fma in reductions: %s\n"
             "transfer queue: %s\n"
             "queue profiling: %s\n"
             "profiling timer resolution: %zu ns",
             rt->platform_name, rt->device_name, rt->version,
             rt->fp32_correct_div_sqrt ? "yes" : "no",
             rt->fp64 ? "yes" : "no",
             (unsigned)rt->compute_units,
             rt->max_work_group_size,
             (unsigned long long)rt->local_mem_size,
             (unsigned long long)rt->max_mem_alloc_size,
             (unsigned)rt->mem_base_addr_align,
             rt->fma ? "on" : "off",
             rt->xfer_queue ? "on" : "off",
             rt->profiling ? "on" : "off",
             rt->profiling_timer_resolution);
    return lean_io_result_mk_ok(lean_mk_string(buf));
}

// ---------------------------------------------------------------------------------------------
// Debug entry points for the embedded sources and the program cache
// ---------------------------------------------------------------------------------------------

// `NumLean.OpenCL.programNames : IO (Array String)`: the embedded kernel sources.
LEAN_EXPORT lean_obj_res numleanopencl_program_names(lean_obj_arg world) {
    (void)world;
    lean_object* names = lean_mk_empty_array();
    for (size_t i = 0; i < numleanopencl_sources_count; i++)
        names = lean_array_push(names, lean_mk_string(numleanopencl_sources[i].name));
    return lean_io_result_mk_ok(names);
}

// `NumLean.OpenCL.programSource (name : @& String) : IO String`: the embedded text of that source.
LEAN_EXPORT lean_obj_res numleanopencl_program_source(b_lean_obj_arg name, lean_obj_arg world) {
    (void)world;
    const char* n = lean_string_cstr(name);
    for (size_t i = 0; i < numleanopencl_sources_count; i++)
        if (strcmp(numleanopencl_sources[i].name, n) == 0)
            return lean_io_result_mk_ok(lean_mk_string(numleanopencl_sources[i].source));
    char err[512];
    snprintf(err, sizeof err, "NumLeanOpenCL: no embedded kernel source named \"%s\"", n);
    return numleanopencl_io_error_msg(err);
}

// `NumLean.OpenCL.buildProgram (name options : @& String) : IO Unit`.
LEAN_EXPORT lean_obj_res numleanopencl_build_program(b_lean_obj_arg name, b_lean_obj_arg options, lean_obj_arg world) {
    (void)world;
    char err[4096];
    if (!numleanopencl_get_program(lean_string_cstr(name), lean_string_cstr(options), err, sizeof err))
        return numleanopencl_io_error_msg(err);
    return lean_io_result_mk_ok(lean_box(0));
}

// `NumLean.OpenCL.programBuilds : IO Nat`.
LEAN_EXPORT lean_obj_res numleanopencl_program_builds_get(lean_obj_arg world) {
    (void)world;
    return lean_io_result_mk_ok(lean_uint64_to_nat(numleanopencl_program_builds()));
}
