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
