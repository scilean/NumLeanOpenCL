#include "opencl_lean.h"

#include <stdlib.h>

typedef struct {
    NumLeanOpenCLContext* owner;
    cl_mem buffer;
    cl_event ready_event;
    size_t size;
    size_t capacity;
} NumLeanOpenCLFloat32Vector;

static lean_external_class* g_float32vector_class = NULL;

static void float32vector_finalize(void* ptr) {
    NumLeanOpenCLFloat32Vector* xs = (NumLeanOpenCLFloat32Vector*)ptr;
    if (!xs) return;
    if (xs->buffer) clReleaseMemObject(xs->buffer);
    if (xs->ready_event) clReleaseEvent(xs->ready_event);
    free(xs);
}

static void float32vector_foreach(void* ptr, b_lean_obj_arg fn) {
    (void)ptr;
    (void)fn;
}

static void ensure_float32vector_class(void) {
    if (!g_float32vector_class) {
        g_float32vector_class = lean_register_external_class(float32vector_finalize, float32vector_foreach);
    }
}

static void ensure_opencl_initialized(void) {
    if (!g_numleanopencl_ctx.initialized) {
        lean_object* r = numlean_opencl_init();
        if (lean_io_result_is_error(r)) {
            lean_dec(r);
            lean_internal_panic("OpenCL initialization failed");
        }
        lean_dec(r);
    }
}

static NumLeanOpenCLContext* current_context(void) {
    return &g_numleanopencl_ctx;
}

static NumLeanOpenCLFloat32Vector* alloc_vector(size_t size, size_t capacity) {
    ensure_opencl_initialized();
    ensure_float32vector_class();

    NumLeanOpenCLFloat32Vector* xs = (NumLeanOpenCLFloat32Vector*)malloc(sizeof(NumLeanOpenCLFloat32Vector));
    if (!xs) lean_internal_panic_out_of_memory();
    xs->owner = current_context();
    xs->buffer = NULL;
    xs->ready_event = NULL;
    xs->size = size;
    xs->capacity = capacity;

    if (capacity > 0) {
        cl_int err;
        xs->buffer = clCreateBuffer(xs->owner->context, CL_MEM_READ_WRITE, capacity * sizeof(float), NULL, &err);
        if (err != CL_SUCCESS) {
            free(xs);
            lean_internal_panic("clCreateBuffer failed for OpenCL Float32Vector");
        }
    }
    return xs;
}

static lean_object* box_vector(NumLeanOpenCLFloat32Vector* xs) {
    return lean_alloc_external(g_float32vector_class, xs);
}

static lean_object* vector_mk_from_array(lean_obj_arg array) {
    return array;
}

static lean_object* vector_array(b_lean_obj_arg vec) {
    return (lean_object*)vec;
}

static NumLeanOpenCLFloat32Vector* as_external(b_lean_obj_arg obj, const char* label) {
    if (!lean_is_external((lean_object*)obj)) lean_internal_panic(label);
    NumLeanOpenCLFloat32Vector* xs = (NumLeanOpenCLFloat32Vector*)lean_get_external_data(obj);
    if (!xs || xs->owner != current_context()) lean_internal_panic("OpenCL Float32Vector belongs to a different context");
    return xs;
}

static NumLeanOpenCLFloat32Vector* clone_vector(NumLeanOpenCLFloat32Vector* src) {
    NumLeanOpenCLFloat32Vector* dst = alloc_vector(src->size, src->capacity);
    if (src->size > 0) {
        cl_int err = clEnqueueCopyBuffer(current_context()->queue, src->buffer, dst->buffer,
            0, 0, src->size * sizeof(float), 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            float32vector_finalize(dst);
            lean_internal_panic("clEnqueueCopyBuffer failed while cloning OpenCL Float32Vector");
        }
    }
    return dst;
}

static NumLeanOpenCLFloat32Vector* exclusive_or_clone(lean_obj_arg* obj_io) {
    NumLeanOpenCLFloat32Vector* xs = as_external(*obj_io, "expected external OpenCL Float32Vector");
    if (!lean_is_exclusive(*obj_io)) {
        NumLeanOpenCLFloat32Vector* cloned = clone_vector(xs);
        lean_dec(*obj_io);
        *obj_io = box_vector(cloned);
        return cloned;
    }
    return xs;
}

lean_obj_res numlean_opencl_float32vector_fromFloat32Vector(b_lean_obj_arg n_obj, b_lean_obj_arg vec) {
    (void)n_obj;
    ensure_opencl_initialized();
    lean_object* array = vector_array(vec);
    size_t n = lean_is_sarray(array) ? lean_sarray_size(array) / sizeof(float) : lean_array_size(array);
    NumLeanOpenCLFloat32Vector* xs = alloc_vector(n, n);
    if (n > 0) {
        const float* src = NULL;
        float* tmp = NULL;
        if (lean_is_sarray(array)) {
            src = (const float*)lean_sarray_cptr(array);
        } else {
            tmp = (float*)malloc(n * sizeof(float));
            if (!tmp) lean_internal_panic_out_of_memory();
            for (size_t i = 0; i < n; i++) {
                tmp[i] = lean_unbox_float32(lean_array_get_core(array, i));
            }
            src = tmp;
        }
        cl_int err = clEnqueueWriteBuffer(current_context()->queue, xs->buffer, CL_TRUE,
            0, n * sizeof(float), src, 0, NULL, NULL);
        free(tmp);
        if (err != CL_SUCCESS) {
            float32vector_finalize(xs);
            lean_internal_panic("clEnqueueWriteBuffer failed for OpenCL Float32Vector.fromFloat32Vector");
        }
    }
    return box_vector(xs);
}

lean_obj_res numlean_opencl_float32vector_toFloat32Vector(b_lean_obj_arg n_obj, b_lean_obj_arg obj) {
    (void)n_obj;
    if (!lean_is_external((lean_object*)obj)) {
        lean_inc((lean_object*)obj);
        return (lean_object*)obj;
    }

    NumLeanOpenCLFloat32Vector* xs = as_external(obj, "expected external OpenCL Float32Vector");
    lean_object* array = lean_alloc_sarray(1, xs->size * sizeof(float), xs->size * sizeof(float));
    if (xs->size > 0) {
        cl_int err = clEnqueueReadBuffer(current_context()->queue, xs->buffer, CL_TRUE,
            0, xs->size * sizeof(float), lean_sarray_cptr(array), 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            lean_dec(array);
            lean_internal_panic("clEnqueueReadBuffer failed for OpenCL Float32Vector.toFloat32Vector");
        }
    }
    return vector_mk_from_array(array);
}

lean_obj_res numlean_opencl_float32vector_emptyWithCapacity(b_lean_obj_arg capacity_obj) {
    ensure_opencl_initialized();
    size_t capacity = lean_usize_of_nat(capacity_obj);
    return box_vector(alloc_vector(0, capacity));
}

float numlean_opencl_float32vector_getHost(b_lean_obj_arg n_obj, b_lean_obj_arg obj, b_lean_obj_arg i_obj) {
    (void)n_obj;
    size_t i = lean_usize_of_nat(i_obj);
    if (!lean_is_external((lean_object*)obj)) {
        lean_object* array = vector_array(obj);
        return lean_unbox_float32(lean_array_get_core(array, i));
    }
    NumLeanOpenCLFloat32Vector* xs = as_external(obj, "expected external OpenCL Float32Vector");
    float value = 0.0f;
    cl_int err = clEnqueueReadBuffer(current_context()->queue, xs->buffer, CL_TRUE,
        i * sizeof(float), sizeof(float), &value, 0, NULL, NULL);
    if (err != CL_SUCCESS) lean_internal_panic("clEnqueueReadBuffer failed for OpenCL Float32Vector.getHost");
    return value;
}

lean_obj_res numlean_opencl_float32vector_get(b_lean_obj_arg n_obj, b_lean_obj_arg obj, b_lean_obj_arg i_obj) {
    (void)n_obj;
    size_t i = lean_usize_of_nat(i_obj);
    if (!lean_is_external((lean_object*)obj)) {
        lean_object* array = lean_alloc_array(0, 1);
        lean_object* value = lean_array_get_core(obj, i);
        lean_inc(value);
        array = lean_array_push(array, value);
        lean_object* one = lean_unsigned_to_nat(1);
        lean_object* out = numlean_opencl_float32vector_fromFloat32Vector(one, vector_mk_from_array(array));
        lean_dec(one);
        return out;
    }
    NumLeanOpenCLFloat32Vector* xs = as_external(obj, "expected external OpenCL Float32Vector");
    NumLeanOpenCLFloat32Vector* out = alloc_vector(1, 1);
    cl_int err = clEnqueueCopyBuffer(current_context()->queue, xs->buffer, out->buffer,
        i * sizeof(float), 0, sizeof(float), 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        float32vector_finalize(out);
        lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.get");
    }
    return box_vector(out);
}

lean_obj_res numlean_opencl_float32vector_setHost(b_lean_obj_arg n_obj, lean_obj_arg obj, b_lean_obj_arg i_obj, float x) {
    (void)n_obj;
    size_t i = lean_usize_of_nat(i_obj);
    if (!lean_is_external(obj)) {
        lean_object* array = vector_array(obj);
        lean_inc(array);
        array = lean_array_uset(array, i, lean_box_float32(x));
        lean_dec(obj);
        return numlean_opencl_float32vector_fromFloat32Vector(n_obj, vector_mk_from_array(array));
    }

    NumLeanOpenCLFloat32Vector* xs = exclusive_or_clone(&obj);
    cl_int err = clEnqueueWriteBuffer(current_context()->queue, xs->buffer, CL_TRUE,
        i * sizeof(float), sizeof(float), &x, 0, NULL, NULL);
    if (err != CL_SUCCESS) lean_internal_panic("clEnqueueWriteBuffer failed for OpenCL Float32Vector.setHost");
    return obj;
}

lean_obj_res numlean_opencl_float32vector_set(b_lean_obj_arg n_obj, lean_obj_arg obj, b_lean_obj_arg i_obj, lean_obj_arg x_obj) {
    (void)n_obj;
    size_t i = lean_usize_of_nat(i_obj);
    if (!lean_is_external(obj)) obj = numlean_opencl_float32vector_fromFloat32Vector(n_obj, obj);
    if (!lean_is_external(x_obj)) x_obj = numlean_opencl_float32vector_fromFloat32Vector(lean_unsigned_to_nat(1), x_obj);
    NumLeanOpenCLFloat32Vector* xs = exclusive_or_clone(&obj);
    NumLeanOpenCLFloat32Vector* x = as_external(x_obj, "expected external OpenCL Float32 scalar");
    cl_int err = clEnqueueCopyBuffer(current_context()->queue, x->buffer, xs->buffer,
        0, i * sizeof(float), sizeof(float), 0, NULL, NULL);
    lean_dec(x_obj);
    if (err != CL_SUCCESS) lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.set");
    return obj;
}

lean_obj_res numlean_opencl_float32vector_pop(b_lean_obj_arg n_obj, lean_obj_arg obj) {
    (void)n_obj;
    if (!lean_is_external(obj)) {
        lean_object* array = vector_array(obj);
        size_t n = lean_array_size(array);
        lean_object* out = lean_alloc_array(0, n == 0 ? 0 : n - 1);
        for (size_t i = 0; i + 1 < n; i++) {
            lean_object* x = lean_array_get_core(array, i);
            lean_inc(x);
            out = lean_array_push(out, x);
        }
        lean_dec(obj);
        return numlean_opencl_float32vector_fromFloat32Vector(n_obj, vector_mk_from_array(out));
    }

    NumLeanOpenCLFloat32Vector* xs = as_external(obj, "expected external OpenCL Float32Vector");
    if (lean_is_exclusive(obj)) {
        if (xs->size > 0) xs->size -= 1;
        return obj;
    }

    NumLeanOpenCLFloat32Vector* out = alloc_vector(xs->size - 1, xs->size - 1);
    if (out->size > 0) {
        cl_int err = clEnqueueCopyBuffer(current_context()->queue, xs->buffer, out->buffer,
            0, 0, out->size * sizeof(float), 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            float32vector_finalize(out);
            lean_dec(obj);
            lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.pop");
        }
    }
    lean_dec(obj);
    return box_vector(out);
}

lean_obj_res numlean_opencl_float32vector_replicate(b_lean_obj_arg n_obj, lean_obj_arg x_obj) {
    size_t n = lean_usize_of_nat(n_obj);
    if (!lean_is_external(x_obj)) x_obj = numlean_opencl_float32vector_fromFloat32Vector(lean_unsigned_to_nat(1), x_obj);
    NumLeanOpenCLFloat32Vector* x = as_external(x_obj, "expected external OpenCL Float32 scalar");
    NumLeanOpenCLFloat32Vector* out = alloc_vector(n, n);
    for (size_t i = 0; i < n; i++) {
        cl_int err = clEnqueueCopyBuffer(current_context()->queue, x->buffer, out->buffer,
            0, i * sizeof(float), sizeof(float), 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            float32vector_finalize(out);
            lean_dec(x_obj);
            lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.replicate");
        }
    }
    lean_dec(x_obj);
    return box_vector(out);
}

lean_obj_res numlean_opencl_float32vector_swap(b_lean_obj_arg n_obj, lean_obj_arg obj, b_lean_obj_arg i_obj, b_lean_obj_arg j_obj) {
    (void)n_obj;
    size_t i = lean_usize_of_nat(i_obj);
    size_t j = lean_usize_of_nat(j_obj);
    if (i == j) return obj;
    if (!lean_is_external(obj)) obj = numlean_opencl_float32vector_fromFloat32Vector(n_obj, obj);

    NumLeanOpenCLFloat32Vector* xs = exclusive_or_clone(&obj);
    cl_int err;
    cl_mem tmp = clCreateBuffer(current_context()->context, CL_MEM_READ_WRITE, sizeof(float), NULL, &err);
    if (err != CL_SUCCESS) lean_internal_panic("clCreateBuffer failed for OpenCL Float32Vector.swap temporary");

    err = clEnqueueCopyBuffer(current_context()->queue, xs->buffer, tmp,
        i * sizeof(float), 0, sizeof(float), 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        clReleaseMemObject(tmp);
        lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.swap first copy");
    }

    err = clEnqueueCopyBuffer(current_context()->queue, xs->buffer, xs->buffer,
        j * sizeof(float), i * sizeof(float), sizeof(float), 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        clReleaseMemObject(tmp);
        lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.swap second copy");
    }

    err = clEnqueueCopyBuffer(current_context()->queue, tmp, xs->buffer,
        0, j * sizeof(float), sizeof(float), 0, NULL, NULL);
    clReleaseMemObject(tmp);
    if (err != CL_SUCCESS) lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.swap third copy");
    return obj;
}

lean_obj_res numlean_opencl_float32vector_push(b_lean_obj_arg n_obj, lean_obj_arg obj, lean_obj_arg x_obj) {
    if (!lean_is_external(obj)) obj = numlean_opencl_float32vector_fromFloat32Vector(n_obj, obj);
    if (!lean_is_external(x_obj)) x_obj = numlean_opencl_float32vector_fromFloat32Vector(lean_unsigned_to_nat(1), x_obj);
    NumLeanOpenCLFloat32Vector* x = as_external(x_obj, "expected external OpenCL Float32 scalar");

    if (lean_is_exclusive(obj)) {
        NumLeanOpenCLFloat32Vector* xs = as_external(obj, "expected external OpenCL Float32Vector");
        if (xs->capacity > xs->size) {
            cl_int err = clEnqueueCopyBuffer(current_context()->queue, x->buffer, xs->buffer,
                0, xs->size * sizeof(float), sizeof(float), 0, NULL, NULL);
            if (err != CL_SUCCESS) {
                lean_dec(x_obj);
                lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.push in-place");
            }
            xs->size += 1;
            lean_dec(x_obj);
            return obj;
        }
    }

    NumLeanOpenCLFloat32Vector* xs = as_external(obj, "expected external OpenCL Float32Vector");
    size_t new_capacity = xs->capacity == 0 ? 1 : xs->capacity * 2;
    if (new_capacity < xs->size + 1) new_capacity = xs->size + 1;
    NumLeanOpenCLFloat32Vector* out = alloc_vector(xs->size + 1, new_capacity);
    if (xs->size > 0) {
        cl_int err = clEnqueueCopyBuffer(current_context()->queue, xs->buffer, out->buffer,
            0, 0, xs->size * sizeof(float), 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            float32vector_finalize(out);
            lean_dec(obj);
            lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.push");
        }
    }
    cl_int err = clEnqueueCopyBuffer(current_context()->queue, x->buffer, out->buffer,
        0, xs->size * sizeof(float), sizeof(float), 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        float32vector_finalize(out);
        lean_dec(obj);
        lean_dec(x_obj);
        lean_internal_panic("clEnqueueWriteBuffer failed for OpenCL Float32Vector.push");
    }
    lean_dec(obj);
    lean_dec(x_obj);
    return box_vector(out);
}

lean_obj_res numlean_opencl_float32vector_append(b_lean_obj_arg m_obj, b_lean_obj_arg n_obj, lean_obj_arg x_obj, lean_obj_arg y_obj) {
    if (!lean_is_external(x_obj)) x_obj = numlean_opencl_float32vector_fromFloat32Vector(m_obj, x_obj);
    if (!lean_is_external(y_obj)) y_obj = numlean_opencl_float32vector_fromFloat32Vector(n_obj, y_obj);
    NumLeanOpenCLFloat32Vector* x = as_external(x_obj, "expected external OpenCL Float32Vector");
    NumLeanOpenCLFloat32Vector* y = as_external(y_obj, "expected external OpenCL Float32Vector");

    if (lean_is_exclusive(x_obj) && x->capacity >= x->size + y->size) {
        if (y->size > 0) {
            cl_int err = clEnqueueCopyBuffer(current_context()->queue, y->buffer, x->buffer,
                0, x->size * sizeof(float), y->size * sizeof(float), 0, NULL, NULL);
            if (err != CL_SUCCESS) {
                lean_dec(y_obj);
                lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.append in-place");
            }
        }
        x->size += y->size;
        lean_dec(y_obj);
        return x_obj;
    }

    size_t new_size = x->size + y->size;
    size_t new_capacity = x->capacity == 0 ? new_size : x->capacity;
    while (new_capacity < new_size) new_capacity *= 2;
    NumLeanOpenCLFloat32Vector* out = alloc_vector(new_size, new_capacity);
    if (x->size > 0) {
        cl_int err = clEnqueueCopyBuffer(current_context()->queue, x->buffer, out->buffer,
            0, 0, x->size * sizeof(float), 0, NULL, NULL);
        if (err != CL_SUCCESS) lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.append left");
    }
    if (y->size > 0) {
        cl_int err = clEnqueueCopyBuffer(current_context()->queue, y->buffer, out->buffer,
            0, x->size * sizeof(float), y->size * sizeof(float), 0, NULL, NULL);
        if (err != CL_SUCCESS) lean_internal_panic("clEnqueueCopyBuffer failed for OpenCL Float32Vector.append right");
    }
    lean_dec(x_obj);
    lean_dec(y_obj);
    return box_vector(out);
}
