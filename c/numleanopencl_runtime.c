// Skeleton of the OpenCL runtime (plan Phase 1 replaces it): device enumeration only.
#include <stdio.h>
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <lean/lean.h>

// `NumLean.OpenCL.deviceNames : IO (Array String)`: "platform / device" for every OpenCL device.
LEAN_EXPORT lean_obj_res numleanopencl_device_names(lean_obj_arg world) {
    (void)world;
    lean_object* names = lean_mk_empty_array();
    cl_platform_id platforms[16];
    cl_uint nplatforms = 0;
    if (clGetPlatformIDs(16, platforms, &nplatforms) != CL_SUCCESS) {
        return lean_io_result_mk_ok(names);
    }
    for (cl_uint i = 0; i < nplatforms && i < 16; i++) {
        char pname[256] = {0};
        clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME, sizeof pname, pname, NULL);
        cl_device_id devices[16];
        cl_uint ndevices = 0;
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 16, devices, &ndevices) != CL_SUCCESS) continue;
        for (cl_uint j = 0; j < ndevices && j < 16; j++) {
            char dname[256] = {0};
            char line[600];
            clGetDeviceInfo(devices[j], CL_DEVICE_NAME, sizeof dname, dname, NULL);
            snprintf(line, sizeof line, "%s / %s", pname, dname);
            names = lean_array_push(names, lean_mk_string(line));
        }
    }
    return lean_io_result_mk_ok(names);
}
