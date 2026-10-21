// Internal header of the NumLeanOpenCL C runtime (not part of any public API).
//
// Lake traces only the `.c` files of `libNumLeanOpenCLNative`: touch every `.c` file that includes
// this header whenever it changes.
#ifndef NUMLEANOPENCL_H
#define NUMLEANOPENCL_H

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#include <CL/cl.h>
#include <lean/lean.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------------------------
// Context, device and queue (plan rule 4): one process-wide instance, created on first use.
// ---------------------------------------------------------------------------------------------

typedef struct {
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;  // the one in-order queue
    char platform_name[256];
    char device_name[256];
    char version[128];       // CL_DEVICE_VERSION, e.g. "OpenCL 3.0 NEO"
    cl_uint version_major, version_minor;
    // Capabilities, queried once.
    cl_device_fp_config single_fp_config;  // CL_DEVICE_SINGLE_FP_CONFIG
    int fp32_correct_div_sqrt;             // CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT is set
    size_t max_work_group_size;
    cl_ulong local_mem_size;
    cl_ulong max_mem_alloc_size;
    cl_uint mem_base_addr_align;           // CL_DEVICE_MEM_BASE_ADDR_ALIGN, in bits
} numleanopencl_runtime;

// Runs the initialisation once (`pthread_once`) and returns 1 on success, 0 on failure. The
// status is stored: later calls return it without retrying.
int numleanopencl_ensure_init(void);
// The runtime after a successful `numleanopencl_ensure_init`, otherwise NULL.
const numleanopencl_runtime* numleanopencl_rt(void);
// The stored init failure message (empty on success or before init).
const char* numleanopencl_init_message(void);

// Shortcuts for pure entry points; NULL / 0 when init failed (panic with `numleanopencl_panic_init`).
cl_context numleanopencl_context(void);
cl_command_queue numleanopencl_queue(void);

// ---------------------------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------------------------

// The name of an OpenCL error code (OpenCL 1.2–3.0 and the common extensions), e.g.
// "CL_OUT_OF_RESOURCES"; "CL_UNKNOWN_ERROR" for an unknown code.
const char* numleanopencl_error_name(cl_int err);

// Pure entry points panic and return `dflt` (a valid value of the result type, consumed here).
// The message is "NumLeanOpenCL: <what> failed: <error name> (<code>)".
lean_object* numleanopencl_panic_cl(lean_object* dflt, const char* what, cl_int err);
lean_object* numleanopencl_panic_msg(lean_object* dflt, const char* msg);
// Panics with the stored init failure message.
lean_object* numleanopencl_panic_init(lean_object* dflt);

// IO entry points return errors as `IO.userError`.
lean_obj_res numleanopencl_io_error_msg(const char* msg);
lean_obj_res numleanopencl_io_error_cl(const char* what, cl_int err);
lean_obj_res numleanopencl_io_error_init(void);

// ---------------------------------------------------------------------------------------------
// Embedded kernel sources and the program cache (plan rule 6).
// ---------------------------------------------------------------------------------------------

// `opencl/<name>.cl`, embedded by the `openclSources` target of the lakefile into the generated
// `numleanopencl_sources.c`. `source` is NUL-terminated, `size` excludes the NUL. The table ends
// with an entry whose name is NULL.
typedef struct {
    const char* name;
    const char* source;
    size_t size;
} numleanopencl_source;

extern const numleanopencl_source numleanopencl_sources[];
extern const size_t numleanopencl_sources_count;

typedef struct numleanopencl_kernel numleanopencl_kernel;

// The number of program builds so far (also failed ones): the test of the cache.
uint64_t numleanopencl_program_builds(void);

// Builds the program `source` (an embedded source name) with the caller's `options` (the `-D`
// macros, space separated) once per (source, options) for the process context, and returns it
// (a `cl_program`, owned by the cache). The build options are
// "-cl-fp32-correctly-rounded-divide-sqrt" when the device supports it, followed by `options`;
// never `-cl-fast-relaxed-math` or `-cl-mad-enable`. On failure returns NULL and writes a message
// with the OpenCL error name and the build log to `err` (failures are not cached).
cl_program numleanopencl_get_program(const char* source, const char* options, char* err, size_t errlen);

// The kernel `kernel_name` of that program, created once and cached. NULL with a message in `err`
// on failure. Panic or IO-error with `err` through `numleanopencl_panic_msg` /
// `numleanopencl_io_error_msg`.
numleanopencl_kernel* numleanopencl_get_kernel(const char* source, const char* options,
                                               const char* kernel_name, char* err, size_t errlen);

// A kernel argument as for `clSetKernelArg`: a by-value scalar `{sizeof x, &x}`, a buffer
// `{sizeof(cl_mem), &mem}` (`&mem` may point to NULL), or local memory `{bytes, NULL}`.
typedef struct {
    size_t size;
    const void* value;
} numleanopencl_arg;

// The one way to launch: under the kernel's mutex (`clSetKernelArg` is not thread-safe on a
// shared `cl_kernel`) sets all arguments and enqueues an NDRange on the queue, and counts one
// kernel launch if the enqueue succeeded. `local` may be NULL. Returns the OpenCL error code of
// the first failing call.
cl_int numleanopencl_launch(numleanopencl_kernel* k, cl_uint nargs, const numleanopencl_arg* args,
                            cl_uint work_dim, const size_t* global, const size_t* local);

// ---------------------------------------------------------------------------------------------
// Counters (plan rule 9). Process-wide, atomic, relaxed.
// ---------------------------------------------------------------------------------------------

// The order is the field order of `NumLean.OpenCL.Counters`.
typedef enum {
    NUMLEANOPENCL_COUNT_KERNEL_LAUNCHES = 0,
    NUMLEANOPENCL_COUNT_HOST_SYNCS,
    NUMLEANOPENCL_COUNT_BYTES_UP,
    NUMLEANOPENCL_COUNT_BYTES_DOWN,
    NUMLEANOPENCL_COUNT_SCALAR_TRANSFERS,
    NUMLEANOPENCL_COUNT_ALLOCATIONS,
    NUMLEANOPENCL_COUNT_N
} numleanopencl_counter;

extern _Atomic uint64_t numleanopencl_counters[NUMLEANOPENCL_COUNT_N];

static inline void numleanopencl_count(numleanopencl_counter c, uint64_t n) {
    atomic_fetch_add_explicit(&numleanopencl_counters[c], n, memory_order_relaxed);
}
static inline void numleanopencl_count_kernel_launch(void) { numleanopencl_count(NUMLEANOPENCL_COUNT_KERNEL_LAUNCHES, 1); }
static inline void numleanopencl_count_host_sync(void) { numleanopencl_count(NUMLEANOPENCL_COUNT_HOST_SYNCS, 1); }
static inline void numleanopencl_count_bytes_up(uint64_t n) { numleanopencl_count(NUMLEANOPENCL_COUNT_BYTES_UP, n); }
static inline void numleanopencl_count_bytes_down(uint64_t n) { numleanopencl_count(NUMLEANOPENCL_COUNT_BYTES_DOWN, n); }
static inline void numleanopencl_count_scalar_transfer(void) { numleanopencl_count(NUMLEANOPENCL_COUNT_SCALAR_TRANSFERS, 1); }
static inline void numleanopencl_count_allocation(void) { numleanopencl_count(NUMLEANOPENCL_COUNT_ALLOCATIONS, 1); }

#ifdef __cplusplus
}
#endif

#endif  // NUMLEANOPENCL_H
