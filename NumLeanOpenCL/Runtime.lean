module

/-!
# OpenCL runtime (skeleton)

Placeholder for the runtime of `ai/notes/opencl_backend_plan.md` Phase 1: only device enumeration,
to check that the C library and `libOpenCL` link.
-/

public section

namespace NumLean.OpenCL

/-- `"platform / device"` for every OpenCL device of every platform. -/
@[extern "numleanopencl_device_names"]
opaque deviceNames : IO (Array String)

end NumLean.OpenCL
