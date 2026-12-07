/*
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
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
// Context, device and queue (design rule 4): one process-wide instance, created on first use.
// ---------------------------------------------------------------------------------------------

typedef struct {
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;  // the one in-order queue of all commands
    // The transfer queue (opt-in, `NUMLEAN_OPENCL_XFER=1`; NULL when off, with OpenCL < 2, or when creation failed):
    // large uploads run there, and the main queue waits for each with a barrier, so that they overlap with the
    // commands enqueued before them (`numleanopencl_upload_xfer`); pooled targets wait for their release marker.
    cl_command_queue xfer_queue;
    char platform_name[256];
    char device_name[256];
    char version[128];       // CL_DEVICE_VERSION, e.g. "OpenCL 3.0 NEO"
    cl_uint version_major, version_minor;
    // Capabilities, queried once.
    cl_device_fp_config single_fp_config;  // CL_DEVICE_SINGLE_FP_CONFIG
    int fp32_correct_div_sqrt;             // CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT is set
    cl_device_fp_config double_fp_config;  // CL_DEVICE_DOUBLE_FP_CONFIG (0: no double precision)
    int fp64;                              // the device supports `double` (cl_khr_fp64 / __opencl_c_fp64)
    // Fused multiply-add in the accumulations of the reductions (dot, GEMV, GEMM): `OpenCL.enableFMA` before init
    // or `NUMLEAN_OPENCL_FMA=1`. Their programs are built with `-DUSE_FMA=1` (`numleanopencl_ring_options`).
    int fma;
    int is_nvidia, is_gpu;                 // vendor / device type hints for tuning (never for results)
    cl_uint compute_units;                 // CL_DEVICE_MAX_COMPUTE_UNITS
    size_t max_work_group_size;
    cl_ulong local_mem_size;
    cl_ulong max_mem_alloc_size;
    cl_ulong global_mem_size;              // CL_DEVICE_GLOBAL_MEM_SIZE
    cl_uint mem_base_addr_align;           // CL_DEVICE_MEM_BASE_ADDR_ALIGN, in bits
    // Queue profiling (`OpenCL.enableProfiling`, chosen before init): the queue was created with
    // CL_QUEUE_PROFILING_ENABLE and every launch records an event (`numleanopencl_launch`).
    int profiling;
    size_t profiling_timer_resolution;     // CL_DEVICE_PROFILING_TIMER_RESOLUTION, in ns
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

// Pure entry points that fail stop the program (`lean_internal_panic`: the message, exit code 1); `dflt` is
// consumed and never returned.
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
// Embedded kernel sources and the program cache (design rule 6).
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
// `numleanopencl_get_kernel` of the program built from the generated `prelude` followed by the embedded `source`
// (the kernel maps); the prelude text is part of the cache key.
numleanopencl_kernel* numleanopencl_get_kernel_prelude(const char* source, const char* prelude, const char* options,
                                                       const char* kernel_name, char* err, size_t errlen);

// The kernel `kernel_name` of the program whose whole source is `text` (a kernel generated outside this library,
// `c/numleanopencl_launch.c`): built once per (text, options), cached like the embedded programs. The same build
// options and the same forbidden flags apply; `-DNUMLEAN_FP64` in `options` enables double precision.
numleanopencl_kernel* numleanopencl_get_kernel_text(const char* text, const char* options, const char* kernel_name,
                                                    char* err, size_t errlen);

// A kernel argument as for `clSetKernelArg`: a by-value scalar `{sizeof x, &x}`, a buffer
// `{sizeof(cl_mem), &mem}` (`&mem` may point to NULL), or local memory `{bytes, NULL}`.
typedef struct {
    size_t size;
    const void* value;
} numleanopencl_arg;

// The one way to launch: under the kernel's mutex (`clSetKernelArg` is not thread-safe on a
// shared `cl_kernel`) sets all arguments and enqueues an NDRange on the queue, and counts one
// kernel launch if the enqueue succeeded. With profiling on (`numleanopencl_runtime.profiling`) the
// enqueue returns an event, which is appended with the kernel name to a global list under its own
// mutex; `OpenCL.takeKernelTimes` (`numleanopencl_take_kernel_times`) waits for the events, sums
// END - START per kernel name, releases them and clears the list. With profiling off there are
// no events and nothing else changes. Copies and writes are not timed. `local` may be NULL. Returns the OpenCL error code of
// the first failing call.
// The global size of a one-dimensional launch whose kernel returns at once beyond its count of work items (a guard
// `if (i >= count) return;`), rounded up to a multiple of 64: with no local size the driver picks one that divides
// the global size, and a count with a large prime factor (`10^7 + 1 = 11 * 909091`) gets work-groups of 11 items
// (measured on the NVIDIA driver: a fill of `10^7 + 1` floats took 458 µs, of `10^7` 28 µs).
static inline size_t numleanopencl_round_global(size_t count) { return (count + 63) / 64 * 64; }

cl_int numleanopencl_launch(numleanopencl_kernel* k, cl_uint nargs, const numleanopencl_arg* args,
                            cl_uint work_dim, const size_t* global, const size_t* local);

// The local size for a launch of `k` that wants `want` work items per work-group: `min(want, the
// device's maximal work-group size, the kernel's CL_KERNEL_WORK_GROUP_SIZE, the test cap)`, at least 1.
// Kernels that use it must not depend on the local size for their result (design rule 5).
size_t numleanopencl_local_size(numleanopencl_kernel* k, size_t want);

// The test knob `OpenCL.debugSetLocalSizeCap` (`c/numleanopencl_runtime.c`): 0 means no cap. The ring
// and reduction kernels honour it.
size_t numleanopencl_local_size_cap(void);

// ---------------------------------------------------------------------------------------------
// Buffers (design rule 1): `CLBuffer K` at run time.
// ---------------------------------------------------------------------------------------------

// The payload of the buffer external object. An empty buffer made without room has `mem == NULL`
// and `capacity == 0` (`clCreateBuffer` rejects size 0), so size-0 operations make no OpenCL call
// and do not initialise OpenCL. An empty buffer may also have capacity (`emptyWithCapacity`, or a
// buffer popped to empty): `mem != NULL`, `count == 0`, and `push`/`append` fill it in place when
// it is exclusive. In every case `count * elem_bytes <= capacity`, and `mem` holds `capacity`
// bytes.
typedef struct {
    cl_mem mem;
    size_t elem_bytes;  // `n` of `ByteRepr K n`
    size_t count;       // number of elements
    size_t capacity;    // bytes allocated in `mem` (room for `push`/`append`)
    // NULL, or the number of buffer objects that hold `mem` (`numleanopencl_buffer_reinterpret` of a shared
    // object makes a second object on the same memory). The memory is released by the last of them, and an
    // object is written in place only when it is the only one (`numleanopencl_buffer_exclusive`).
    _Atomic(_Atomic uint32_t*) holders;
} numleanopencl_buffer;

// Whether the buffer object `x` (not a host `ByteArray`) may be written in place: the Lean object is exclusive
// and no other buffer object holds its memory.
int numleanopencl_buffer_exclusive(b_lean_obj_arg x);

// The uniform view of a `CLBuffer K` argument, which is either the external object or (rule 1)
// a host `ByteArray` (`Buffer K`): a leaked logical path, `default`, a host device scalar.
typedef struct {
    int is_host;          // the argument is a host `ByteArray`
    size_t elem_bytes;
    size_t count;         // host: byte size / elem_bytes (trailing bytes are not elements)
    const uint8_t* host;  // host: the bytes; NULL otherwise
    cl_mem mem;           // device: the buffer's memory (NULL when empty); host: NULL until
                          // `numleanopencl_view_device_mem`
    cl_mem temp;          // host: the temporary upload, released by `numleanopencl_view_release`
} numleanopencl_view;

// The element byte size `n` from the (borrowed) boxed `Nat` argument of an extern.
size_t numleanopencl_elem_bytes(b_lean_obj_arg n);

// The one place that tells a host `ByteArray` (`lean_is_sarray`) from the buffer external object
// (`lean_is_external`). `n` and `x` are borrowed. Anything else is an internal panic.
void numleanopencl_view_of(b_lean_obj_arg n, b_lean_obj_arg x, numleanopencl_view* v);

// The device memory of a view: the buffer's own `cl_mem`, or for a host view a temporary device
// buffer with the `count * elem_bytes` element bytes (counted as an allocation and as bytes up,
// no sync). NULL with `CL_SUCCESS` when the view is empty. Release with `numleanopencl_view_release`.
cl_int numleanopencl_view_device_mem(numleanopencl_view* v, cl_mem* out);
// Releases the temporary of a host view (safe with pending commands that use it).
void numleanopencl_view_release(numleanopencl_view* v);

// `clCreateBuffer` in the process context (init must have succeeded); counts one allocation on
// success, returns NULL with `*err` set on failure. `bytes > 0`. A plain read-write buffer
// (`CL_MEM_READ_WRITE`, no host pointer) comes from the pool when one of its size class is there (it may
// be larger than `bytes`); it is counted as an allocation either way.
cl_mem numleanopencl_alloc(size_t bytes, cl_mem_flags flags, void* host_ptr, cl_int* err);

// The device-buffer pool (`c/numleanopencl_pool.c`): `numleanopencl_alloc` takes plain read-write buffers
// from it, and every `cl_mem` of the library is released with `numleanopencl_release_mem`, which pools such
// buffers (within a budget) and frees the others.
size_t numleanopencl_pool_class(size_t bytes);
cl_mem numleanopencl_pool_take(size_t class_size);
void numleanopencl_release_mem(cl_mem m);
void numleanopencl_pool_drain(void);
// Frees the pooled buffers and staging blocks; 1 if there was any (then a failed command may be retried).
int numleanopencl_pool_relieve(void);

// Out of device memory. Drivers that defer allocations (NVIDIA: `clCreateBuffer` succeeds for any size up to
// the global memory) report it when a command first uses a buffer, not at `clCreateBuffer`.
#define NUMLEANOPENCL_IS_OOM(e) ((e) == CL_MEM_OBJECT_ALLOCATION_FAILURE || (e) == CL_OUT_OF_RESOURCES)

// `e = call`, and when that failed for lack of device memory while the pool held buffers: free the pool and
// run `call` once more. Every enqueue that can be the first use of a buffer goes through it, so the memory
// kept by the pool is always given back before an operation fails for lack of memory.
#define NUMLEANOPENCL_ENQUEUE(e, call)                                                  \
    do {                                                                               \
        (e) = (call);                                                                  \
        if (NUMLEANOPENCL_IS_OOM(e) && numleanopencl_pool_relieve()) (e) = (call);     \
    } while (0)
// A non-blocking upload of `len` host bytes to the start of `dst` through a page-locked staging block (copied
// before the call returns). `CL_OUT_OF_RESOURCES` when no block is available (the caller takes another path).
// Counts nothing.
cl_int numleanopencl_upload_pinned(cl_mem dst, const void* src, size_t len);
// The same on the transfer queue, followed by a barrier on the main queue that waits for the write: the upload
// overlaps with the commands enqueued before it, and every later command comes after it. The write waits for `after`
// (NULL: nothing), which must cover every earlier command that uses `dst`: a fresh buffer needs nothing, a pooled one
// its release marker (`numleanopencl_pool_take_ordered`). `CL_OUT_OF_RESOURCES` without a transfer queue or a
// staging block.
cl_int numleanopencl_upload_xfer(cl_mem dst, cl_event after, const void* src, size_t len);
// A pooled buffer of the class with its release marker (NULL for small buffers; the caller releases it), for a
// write on the transfer queue that must wait for the earlier owner's commands. NULL when the class is empty.
cl_mem numleanopencl_pool_take_ordered(size_t class_size, cl_event* mark);

// A new buffer external object owning `mem` (which may be NULL only when `capacity == 0`).
lean_obj_res numleanopencl_buffer_box(cl_mem mem, size_t elem_bytes, size_t count, size_t capacity);

// Fill (`opencl/fill.cl`): writes `count` elements of `elem_bytes` bytes into `dst` (a whole
// `cl_mem`), all equal to the pattern. A host pattern (`host_pattern` non-NULL, `elem_bytes` bytes)
// is a kernel argument by value (0 bytes up) if `elem_bytes <= NUMLEANOPENCL_MAX_BY_VALUE_BYTES`;
// a longer one is uploaded to a temporary buffer (1 allocation, `elem_bytes` bytes up). With
// `host_pattern == NULL` the pattern is element 0 of `dev_pattern`. One kernel launch, no sync.
// Returns the OpenCL error code; `count > 0`.
#define NUMLEANOPENCL_MAX_BY_VALUE_BYTES 128
cl_int numleanopencl_fill(cl_mem dst, size_t elem_bytes, size_t count, const void* host_pattern,
                          cl_mem dev_pattern, char* err, size_t errlen);

// A non-blocking write of `len` host bytes to `mem` at `offset` (never a blocking write: in the
// in-order queue that waits for every earlier command, a hidden sync). The bytes are copied to a
// staging block first, which is freed by an event callback when the command completes, so `src`
// need not outlive the call. Counts `len` bytes up. If the callback cannot be set, waits for the
// write (one counted host sync) and frees the block.
cl_int numleanopencl_write_staged(cl_mem mem, size_t offset, const void* src, size_t len);

// Writes a device scalar into a buffer, byte-generic in the element size `eb` (the scalar wrappers
// in `numleanopencl_scalar.c` give the sizes). The scalar `x` is borrowed: a host `ByteArray` of `eb`
// bytes (a staged non-blocking write, `eb` bytes up) or a one-element buffer object (a device
// copy: 0 bytes up, no sync). Neither launches a kernel or syncs. `xs` is owned.
// * `push_elem`: as `pushPattern`: in place when `xs` is an exclusive buffer object with room
//   (also an empty one with capacity), else a new buffer of `2 * size + 1` elements.
// * `set_elem`: element `i` (a borrowed `Nat` below the size) is replaced: in place when `xs` is an
//   exclusive buffer object, else a copy of `xs` is allocated first (the original is intact).
lean_obj_res numleanopencl_buffer_push_elem(lean_obj_arg xs, b_lean_obj_arg x, size_t eb);
lean_obj_res numleanopencl_buffer_set_elem(lean_obj_arg xs, b_lean_obj_arg i, b_lean_obj_arg x, size_t eb);

// `xs` (owned, viewed as `v`, with at least one element) as a buffer object that may be written in
// place. With `may_reuse` and `xs` an exclusive buffer object: `xs` itself. Otherwise a new buffer
// with the same elements (a buffer object: a device copy, 1 allocation; a host view: an upload, 1
// allocation and `count * n` bytes up), and `xs` is released; the original is intact. No sync. On
// failure returns NULL with `*err` and `*what` (the failing call) set, and `xs` is still owned by
// the caller. Init must have succeeded.
lean_obj_res numleanopencl_buffer_unshare(lean_obj_arg xs, const numleanopencl_view* v, int may_reuse,
                                          cl_int* err, const char** what);
// The device memory of a buffer object (not a host view).
cl_mem numleanopencl_buffer_mem(b_lean_obj_arg x);

// ---------------------------------------------------------------------------------------------
// Layouts (design rule 8; `c/numleanopencl_layout.c`, kernels in `opencl/layout.cl`).
// ---------------------------------------------------------------------------------------------

// The maximal rank of a layout kernel; higher ranks loop on the host over the outer axes. Must
// equal MAX_RANK in `opencl/layout.cl`.
#define NUMLEANOPENCL_MAX_RANK 4
// The number of layouts that one descriptor walks together (a source and a destination; `tensorGer`: x, y and A).
#define NUMLEANOPENCL_MAX_LAYOUTS 3
// After dropping the axes of extent 1 of a shape with a non-zero element count that fits a
// `size_t`, at most 63 axes remain (each has extent at least 2).
#define NUMLEANOPENCL_LAYOUT_AXES 64

// `nlayouts` affine layouts over one shape: element `idx` (a multi-index below `ext`, row-major) of
// layout `l` is the element `off[l] + Σ idx[d] * str[l][d]` of its buffer.
typedef struct {
    size_t nlayouts;
    size_t rank;
    size_t total;  // Π ext: the number of indices
    size_t ext[NUMLEANOPENCL_LAYOUT_AXES];
    size_t off[NUMLEANOPENCL_MAX_LAYOUTS];
    size_t str[NUMLEANOPENCL_MAX_LAYOUTS][NUMLEANOPENCL_LAYOUT_AXES];
} numleanopencl_layout;

// Reads a layout descriptor from Lean (`extents` and each `strides[l]` borrowed `Array USize` of
// one length, `offs[l]` the offsets) and normalises it: drops the axes of extent 1, then merges
// adjacent axes `d, d+1` when every layout has `str[d] = str[d+1] * ext[d+1]` (the merged axis has
// extent `ext[d] * ext[d+1]` and the strides of `d+1`). The set of (index, offset) pairs is
// unchanged and so is their row-major order. A zero extent gives `total = 0` and rank 0. An
// internal panic if the arrays disagree in length or the element count overflows.
void numleanopencl_layout_read(numleanopencl_layout* L, b_lean_obj_arg extents, size_t nlayouts,
                               const size_t* offs, b_lean_obj_arg const* strides);

// Whether every element of layout `l` is below `count` (no overflow). Always true for `total = 0`.
int numleanopencl_layout_in_bounds(const numleanopencl_layout* L, size_t l, size_t count);

// A sufficient test that layout `l` of the normalised `L` is injective (`c/numleanopencl_scatter.c`): no
// stride-0 axis, and with the axes sorted by increasing stride `s_k`, `s_{k+1} > Σ_{j≤k} (e_j - 1)·s_j` (so
// every axis jumps past everything the smaller axes reach). Overflow counts as not injective.
int numleanopencl_layout_injective(const numleanopencl_layout* L, size_t l);

// The number of kernel launches for `L`: 0 for `total = 0`, otherwise the product of the extents
// of the axes beyond the last `NUMLEANOPENCL_MAX_RANK`.
size_t numleanopencl_layout_launches(const numleanopencl_layout* L);

// `dst[L(1)] := src[L(0)]` for a two-layout descriptor with `total > 0`: launches `copy_layout` of
// `opencl/layout.cl` (program `-DELEM_BYTES=eb`) once per index of the outer axes (all
// asynchronous, global size the inner element count, local size NULL). `src` and `dst` may be the
// same `cl_mem` when the two layouts are disjoint. Returns the OpenCL error code; a build failure is
// `CL_BUILD_PROGRAM_FAILURE` with the message in `err`.
cl_int numleanopencl_layout_copy(const numleanopencl_layout* L, size_t eb, cl_mem src, cl_mem dst,
                                 char* err, size_t errlen);

// Exchanges `data[L(0)]` and `data[L(1)]` for a two-layout descriptor with `total > 0` whose layouts
// are injective with disjoint ranges: launches `swap_layout` of `opencl/layout.cl` like
// `numleanopencl_layout_copy`, one pass, no temporary. Returns the OpenCL error code.
cl_int numleanopencl_layout_swap(const numleanopencl_layout* L, size_t eb, cl_mem data, char* err,
                                 size_t errlen);

// ---------------------------------------------------------------------------------------------
// Ring kernels (`c/numleanopencl_ring.c`, kernels in `opencl/ring.cl`; Lean side
// `NumLeanOpenCL/Data/Ring/`).
// ---------------------------------------------------------------------------------------------

// The scalar kinds of the ring program: the values of `CLRingScalar.kind` in Lean.
#define NUMLEANOPENCL_RING_FLOAT32 0u
#define NUMLEANOPENCL_RING_COMPLEX32 1u
#define NUMLEANOPENCL_RING_FLOAT64 2u
#define NUMLEANOPENCL_RING_COMPLEX64 3u
// The program options of the four scalar types (`scalar.cl`, `ring.cl`, `reduce.cl`, `gemv.cl`, `gemm.cl`,
// `scatter.cl`, `kmap.cl`, `kcmap.cl`). The macro `NUMLEAN_FP64` makes the program cache check that the device has
// double precision and put `#pragma OPENCL EXTENSION cl_khr_fp64 : enable` before the source.
#define NUMLEANOPENCL_F32_OPTIONS "-DT=float -DR=float -DIS_COMPLEX=0"
#define NUMLEANOPENCL_C32_OPTIONS "-DT=float2 -DR=float -DIS_COMPLEX=1"
#define NUMLEANOPENCL_F64_OPTIONS "-DT=double -DR=double -DIS_COMPLEX=0 -DNUMLEAN_FP64=1"
#define NUMLEANOPENCL_C64_OPTIONS "-DT=double2 -DR=double -DIS_COMPLEX=1 -DNUMLEAN_FP64=1"
// The reduction tree (`opencl/reduce.cl`): `log₂` of the lanes per group and of the groups. Must equal
// `NumLean.OpenCL.Spec.reduceLog2Lanes` / `reduceLog2Groups` and LOG2_LANES / LOG2_GROUPS in reduce.cl.
#define NUMLEANOPENCL_REDUCE_LOG2_LANES 8
#define NUMLEANOPENCL_REDUCE_LOG2_GROUPS 6
// The sum tree's groups grow with the length (`numleanopencl_reduce_groups`): at most 2^10 (`MAX_SUM_GROUPS` of the
// kernels), doubled while a lane has more than 32 terms. Must equal `Spec.reduceMaxLog2Groups`, `reduceLaneTerms`.
#define NUMLEANOPENCL_REDUCE_MAX_LOG2_GROUPS 10
#define NUMLEANOPENCL_REDUCE_LANE_TERMS 32
// The groups of the sum tree for `total` terms (`c/numleanopencl_ring.c`; `NumLean.OpenCL.Spec.reduceLog2GroupsFor`).
size_t numleanopencl_reduce_groups(size_t total);
// The largest tile size of `opencl/gemm.cl` (`c/numleanopencl_gemm.c`): `TS×TS` work-groups, `TS` halved
// until the device, the kernel and the test cap allow it. The result does not depend on `TS`.
#define NUMLEANOPENCL_GEMM_TS 16
// The most by-value arguments after the layout arguments of a ring kernel.
#define NUMLEANOPENCL_RING_MAX_EXTRA 48
// The order-preserving max tree (`opencl/kmap.cl`, `kcmap.cl`: `kmax_stage1/2`, `c/numleanopencl_kmap.c`): `log₂` of the lanes per
// group and of the groups. Must equal `NumLean.OpenCL.Spec.maxLog2Lanes` / `maxLog2Groups` and
// LOG2_LANES in kmap.cl and kcmap.cl.
#define NUMLEANOPENCL_ROPS_LOG2_LANES 8
#define NUMLEANOPENCL_ROPS_LOG2_GROUPS 6

// Layout `l` of `L` (more than `MAX_RANK` axes) copied into a new contiguous buffer `*out` of `L->total`
// elements of `eb` bytes in row-major order (`copy_layout`, `numleanopencl_layout_launches` launches, 1
// allocation): exact data movement, so a reduction over the copy reads the same values in the same order.
// The `copy_layout` program must be built already. Returns the OpenCL error code (`err` for a build
// failure).
cl_int numleanopencl_reduce_pack(const numleanopencl_layout* L, size_t l, size_t eb, cl_mem src, cl_mem* out,
                                 char* err, size_t errlen);

// The program options of `ring.cl` for the scalar kind (those of `scalar.cl`), and its element size in
// `*eb`. An unknown kind is an internal panic.
const char* numleanopencl_ring_options(uint32_t kind, size_t* eb);

// The products of `numleanopencl_gemm.c` and `numleanopencl_ring.c` (also called by the `New` forms).
lean_obj_res numleanopencl_ring_fresh_output(size_t eb, size_t count);
LEAN_EXPORT lean_obj_res numleanopencl_ring_gemm(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind, uint8_t conj_a,
                                                 uint8_t conj_b, uint8_t has_beta, b_lean_obj_arg alpha,
                                                 b_lean_obj_arg beta, b_lean_obj_arg a, b_lean_obj_arg b,
                                                 lean_obj_arg c, b_lean_obj_arg bs_ext, b_lean_obj_arg is_ext,
                                                 b_lean_obj_arg js_ext, b_lean_obj_arg ks_ext, size_t a_off,
                                                 b_lean_obj_arg a_bs, b_lean_obj_arg a_is, b_lean_obj_arg a_ks,
                                                 size_t b_off, b_lean_obj_arg b_bs, b_lean_obj_arg b_ks,
                                                 b_lean_obj_arg b_js, size_t c_off, b_lean_obj_arg c_bs,
                                                 b_lean_obj_arg c_is, b_lean_obj_arg c_js);
LEAN_EXPORT lean_obj_res numleanopencl_ring_gemv(b_lean_obj_arg n, b_lean_obj_arg inst, uint32_t kind, uint32_t lgl,
                                                 uint8_t conj_a, uint8_t has_beta,
                                                 b_lean_obj_arg alpha, b_lean_obj_arg beta, b_lean_obj_arg a,
                                                 b_lean_obj_arg x, lean_obj_arg y, b_lean_obj_arg row_extents,
                                                 b_lean_obj_arg col_extents, size_t a_off, b_lean_obj_arg a_row_strides,
                                                 b_lean_obj_arg a_col_strides, size_t x_off, b_lean_obj_arg x_strides,
                                                 size_t y_off, b_lean_obj_arg y_strides);

// Launches the ring kernel `k` once per index of the outer axes of the descriptor `L` (`total > 0`;
// all asynchronous, global size the inner element count, local size NULL unless capped), with the arguments
// `(mems[0], off_0, …, mems[nl-1], off_{nl-1}, inner, rank, ext, str_0, …, str_{nl-1}, extra…)`:
// layout `l` walks the buffer `mems[l]` (offsets and `inner` as `ulong`, `rank` as `uint`, extents and
// strides as `ulong4`, unused axes extent 1 and stride 0), then `n_extra <=
// NUMLEANOPENCL_RING_MAX_EXTRA` by-value arguments (e.g. the scalar triple of
// `numleanopencl_scalar_set_args`). With the test cap `numleanopencl_local_size_cap` set, the local size
// is `numleanopencl_local_size(k, cap)` and the global size is rounded up to a multiple of it (the
// kernels skip the work items beyond `total`). Returns the OpenCL error code.
cl_int numleanopencl_ring_launch(const numleanopencl_layout* L, numleanopencl_kernel* k, const cl_mem* mems,
                                 const numleanopencl_arg* extra, cl_uint n_extra);

// ---------------------------------------------------------------------------------------------
// Device scalars (`NumLeanOpenCL/Data/Scalar/Basic.lean`): `CLFloat32`, `CLComplex32` at run time.
// ---------------------------------------------------------------------------------------------

// A device scalar is a `lean_object*` in one of two states (`docs/design/device-scalars.md`):
// * host: a `ByteArray` of the `elem_bytes` bytes of the value (the `ByteRepr` encoding);
// * pending: the buffer external object with `elem_bytes` per element and count 1.
// The helpers are byte-generic in the element size, shared by `CLFloat32` (4) and `CLComplex32`
// (8). Scalars are little-endian in the bytes, as `ByteRepr` writes them on the host.

// A new host scalar holding the `eb` bytes at `bytes`. No OpenCL call, nothing counted.
lean_obj_res numleanopencl_scalar_host(const void* bytes, size_t eb);

// Whether the (borrowed) scalar is in the host state (`lean_is_sarray`).
uint8_t numleanopencl_scalar_is_host(b_lean_obj_arg x);
uint8_t numleanopencl_scalar_fn_on_device(b_lean_obj_arg unit);

// Copies the `eb` bytes of the (borrowed) scalar to `out`. Host: a copy, nothing counted.
// Pending: a blocking `clEnqueueReadBuffer`, counted as 1 host sync, `eb` bytes down and 1 scalar
// transfer; never memoized. Anything else is an internal panic. On an OpenCL error it panics and
// zeroes `out`.
void numleanopencl_scalar_read(b_lean_obj_arg x, size_t eb, void* out);

// Element `i` of the (borrowed) buffer `xs` as a scalar. A device buffer: one allocation of `eb`
// bytes and one `clEnqueueCopyBuffer`, no launch, no sync: a pending scalar. A host view (rule 1):
// a host scalar with that element's bytes, no OpenCL call. `i` must be below the size (internal
// panic otherwise).
lean_obj_res numleanopencl_scalar_of_elem(b_lean_obj_arg xs, b_lean_obj_arg i, size_t eb);

// The three kernel arguments of a scalar operand (design rule 2: `(T val, __global const T* buf, int
// on_device)`), set by `numleanopencl_scalar_set_args`. The state must outlive the launch.
typedef struct {
    cl_mem mem;
    cl_int on_device;
} numleanopencl_scalar_arg;

// The one place that sets a scalar kernel argument triple: `out[0..2]` for the (borrowed) scalar
// `x` of element size `eb` (at most 16). A host scalar gives `(its bytes by value, NULL, 0)`, 0
// bytes up; a pending scalar gives `(zeros, its cl_mem, 1)`. Anything else is an internal panic.
// Every kernel with a scalar argument uses it; `st` and `x` must stay alive until the launch.
void numleanopencl_scalar_set_args(b_lean_obj_arg x, size_t eb, numleanopencl_scalar_arg* st,
                                   numleanopencl_arg out[3]);

// The general scalar op (all kernels of `opencl/scalar.cl` take `(int op, __global OUT* out, operand
// triples…, extra arguments…)`): the kernel `kernel` of the program `options`, the result of
// element size `eb_out`, the owned operands `a` (element size `eb_a`) and `b` (`NULL` for none;
// `eb_b`), and `n_extra <= 4` extra by-value arguments after the operands (`extra` points to
// descriptors that must stay alive during the call). The in-place rule applies to an exclusive
// operand whose element size is `eb_out`. Operands of different element sizes are fine.
lean_obj_res numleanopencl_scalar_apply(const char* options, const char* kernel, size_t eb_out, int op,
                                        lean_obj_arg a, size_t eb_a, lean_obj_arg b, size_t eb_b,
                                        const numleanopencl_arg* extra, cl_uint n_extra);
// A scalar op with a pending result (`opencl/scalar.cl`, program options `options`): builds the
// program through the cache, allocates a one-element result buffer (1 allocation), launches
// `scalar_unop` / `scalar_binop` with global size 1 and returns the pending scalar: one launch, no
// sync, 0 bytes up. The operands are owned and released after the enqueue (safe with pending
// commands). An exclusive pending operand of the result's element size (the first, else the
// second) is reused: the kernel writes the result into its `cl_mem` and that object is returned,
// with no allocation; host scalars, shared and persistent objects are never written. Errors panic
// and return a host scalar of zero bytes.
lean_obj_res numleanopencl_scalar_unop(size_t eb, const char* options, int op, lean_obj_arg a);
lean_obj_res numleanopencl_scalar_binop(size_t eb, const char* options, int op, lean_obj_arg a,
                                        lean_obj_arg b);

// `m` copies of the (borrowed) scalar `x` of element size `eb` as a device buffer (`opencl/fill.cl`):
// 1 allocation and 1 launch, no sync. A host `x` is the by-value pattern (0 bytes up); a pending `x`
// is the device pattern (its `cl_mem`; no sync, no upload). `m = 0`: an empty buffer object, no
// OpenCL call.
lean_obj_res numleanopencl_scalar_replicate(b_lean_obj_arg m, b_lean_obj_arg x, size_t eb);

// ---------------------------------------------------------------------------------------------
// Counters (design rule 9). Process-wide, atomic, relaxed.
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
