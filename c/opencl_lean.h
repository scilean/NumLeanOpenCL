#ifndef NUMLEANOPENCL_OPENCL_LEAN_H
#define NUMLEANOPENCL_OPENCL_LEAN_H

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif

#include <CL/cl.h>
#include <lean/lean.h>

#ifndef NUMLEAN_OPENCL_SYNC_CROSS_STREAM_OPS
#define NUMLEAN_OPENCL_SYNC_CROSS_STREAM_OPS 1
#endif

typedef struct {
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    char platform_name[256];
    char device_name[256];
    char driver_version[256];
    size_t stream_id;
    int initialized;
} NumLeanOpenCLContext;

extern NumLeanOpenCLContext g_numleanopencl_ctx;

typedef struct {
    NumLeanOpenCLContext* ctx;
} NumLeanOpenCLContextHandle;

typedef struct {
    NumLeanOpenCLContext* owner;
    cl_mem buffer;
    cl_event ready_event;
    size_t size;
    size_t capacity;
} NumLeanOpenCLFloat32Array;

typedef struct {
    int is_host;
    char label[64];
    char stream[32];
    size_t work_items;
    size_t bytes;
    cl_event event;
    double host_start_us;
    double host_end_us;
} NumLeanOpenCLProfileEvent;

lean_obj_res numlean_opencl_init(void);
lean_obj_res numlean_opencl_context_default(b_lean_obj_arg unit);
lean_obj_res numlean_opencl_context_new_stream(b_lean_obj_arg ctx);
NumLeanOpenCLContext* numlean_opencl_context_from_handle(size_t handle);
lean_obj_res numlean_opencl_profile_start(void);
lean_obj_res numlean_opencl_profile_stop(void);
lean_obj_res numlean_opencl_profile_clear(void);
lean_obj_res numlean_opencl_profile_mark(b_lean_obj_arg label);
lean_obj_res numlean_opencl_profile_dump(void);
void numlean_opencl_profile_record(const char* label, const char* stream, size_t work_items, size_t bytes, cl_event event);
double numlean_opencl_profile_now_us(void);
void numlean_opencl_profile_record_host(const char* label, double start_us, double end_us);
lean_obj_res numlean_opencl_float32opencl_of_float32(float x);

lean_obj_res numlean_opencl_float32array_mk(lean_obj_arg data);
lean_obj_res numlean_opencl_float32array_data(b_lean_obj_arg xs);
lean_obj_res numlean_opencl_float32array_to_array(b_lean_obj_arg xs);
lean_obj_res numlean_opencl_float32array_empty_with_capacity(b_lean_obj_arg capacity);
lean_obj_res numlean_opencl_float32array_push(lean_obj_arg xs, float x);
lean_obj_res numlean_opencl_float32array_size(b_lean_obj_arg xs);
size_t numlean_opencl_float32array_usize(b_lean_obj_arg xs);
float numlean_opencl_float32array_get(b_lean_obj_arg xs, b_lean_obj_arg i);
float numlean_opencl_float32array_get_bang(b_lean_obj_arg xs, b_lean_obj_arg i);
uint8_t numlean_opencl_float32array_beq(lean_obj_arg a, lean_obj_arg b);
lean_obj_res numlean_opencl_float32array_add(lean_obj_arg a, lean_obj_arg b);

lean_obj_res numlean_opencl_float32arrayopencl_mk(lean_obj_arg data);
lean_obj_res numlean_opencl_float32arrayopencl_of_array(lean_obj_arg data);
lean_obj_res numlean_opencl_float32arrayopencl_data(b_lean_obj_arg xs);
lean_obj_res numlean_opencl_float32arrayopencl_to_array(b_lean_obj_arg xs);
lean_obj_res numlean_opencl_float32arrayopencl_slice(b_lean_obj_arg xs, b_lean_obj_arg start, b_lean_obj_arg stop);
lean_obj_res numlean_opencl_float32arrayopencl_empty_with_capacity(b_lean_obj_arg capacity);
lean_obj_res numlean_opencl_float32arrayopencl_push(lean_obj_arg xs, float x);
lean_obj_res numlean_opencl_float32arrayopencl_size(b_lean_obj_arg xs);
size_t numlean_opencl_float32arrayopencl_usize(b_lean_obj_arg xs);
float numlean_opencl_float32arrayopencl_get(b_lean_obj_arg xs, b_lean_obj_arg i);
float numlean_opencl_float32arrayopencl_get_bang(b_lean_obj_arg xs, b_lean_obj_arg i);
uint8_t numlean_opencl_float32arrayopencl_beq(lean_obj_arg a, lean_obj_arg b);
lean_obj_res numlean_opencl_float32arrayopencl_add(lean_obj_arg a, lean_obj_arg b);
lean_obj_res numlean_opencl_float32arrayopencl_sum(lean_obj_arg xs);
lean_obj_res numlean_opencl_float32arrayopencl_copy(lean_obj_arg x);
lean_obj_res numlean_opencl_float32arrayopencl_scal(float alpha, lean_obj_arg x);
lean_obj_res numlean_opencl_float32arrayopencl_map_unsafe(lean_obj_arg x, b_lean_obj_arg expr);
lean_obj_res numlean_opencl_float32arrayopencl_map_in_context_unsafe(lean_obj_arg x, b_lean_obj_arg ctx, b_lean_obj_arg expr);
lean_obj_res numlean_opencl_float32arrayopencl_axpy(float alpha, lean_obj_arg x, lean_obj_arg y);
lean_obj_res numlean_opencl_float32arrayopencl_swap(lean_obj_arg x, lean_obj_arg y);
lean_obj_res numlean_opencl_float32arrayopencl_rot(float c, float s, lean_obj_arg x, lean_obj_arg y);
lean_obj_res numlean_opencl_float32arrayopencl_dot(lean_obj_arg x, lean_obj_arg y);
lean_obj_res numlean_opencl_float32arrayopencl_asum(lean_obj_arg x);
lean_obj_res numlean_opencl_float32arrayopencl_nrm2(lean_obj_arg x);

lean_obj_res numlean_opencl_float32arrayopencl_mk_m(lean_obj_arg data, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_of_array_m(lean_obj_arg data, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_to_array_m(b_lean_obj_arg xs, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_slice_m(b_lean_obj_arg xs, b_lean_obj_arg start, b_lean_obj_arg stop, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_empty_with_capacity_m(b_lean_obj_arg capacity, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_push_m(lean_obj_arg xs, float x, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_get_m(b_lean_obj_arg xs, b_lean_obj_arg i, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_get_bang_m(b_lean_obj_arg xs, b_lean_obj_arg i, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_beq_m(lean_obj_arg a, lean_obj_arg b, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_add_m(lean_obj_arg a, lean_obj_arg b, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_set(lean_obj_arg xs, b_lean_obj_arg i, float x);
lean_obj_res numlean_opencl_float32arrayopencl_pop(lean_obj_arg xs);
lean_obj_res numlean_opencl_float32arrayopencl_replicate(b_lean_obj_arg n, float x);
lean_obj_res numlean_opencl_float32arrayopencl_swap_at(lean_obj_arg xs, b_lean_obj_arg i, b_lean_obj_arg j);
lean_obj_res numlean_opencl_float32arrayopencl_append(lean_obj_arg xs, lean_obj_arg ys);
lean_obj_res numlean_opencl_float32arrayopencl_sum_m(lean_obj_arg xs, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_copy_m(lean_obj_arg x, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_scal_m(float alpha, lean_obj_arg x, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_map_unsafe_m(lean_obj_arg x, b_lean_obj_arg expr, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_map_in_context_unsafe_m(lean_obj_arg x, b_lean_obj_arg arrays, b_lean_obj_arg expr, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_axpy_m(float alpha, lean_obj_arg x, lean_obj_arg y, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_swap_m(lean_obj_arg x, lean_obj_arg y, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_rot_m(float c, float s, lean_obj_arg x, lean_obj_arg y, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_dot_m(lean_obj_arg x, lean_obj_arg y, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_asum_m(lean_obj_arg x, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_nrm2_m(lean_obj_arg x, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32opencl_of_float32_m(float x, lean_obj_arg ctx);
lean_obj_res numlean_opencl_float32arrayopencl_spin_m(b_lean_obj_arg iters, lean_obj_arg x, lean_obj_arg ctx);

#endif
