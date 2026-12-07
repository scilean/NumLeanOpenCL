/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Kernel.Scalar
public import NumLeanOpenCL.Unsafe.Launch
public import NumLean.Kernel.Run.Buffers
public import NumLean.Kernel.Machine.IntRange

/-!
# Run-time bodies of the handles of device buffers of integers

Unsafe code: a device buffer as the handle `DevInts c` of the integers `c` it holds (the handle is the buffer
object with its type forgotten), the bodies of `CLBuffer.devInts32`, `devInts64`, `devIntsU32`, `devIntsU64`
that `Kernel/Buffers.lean` attaches with `@[implemented_by]`. **The assumption** of each: the device buffer `b`
holds the integers `b.toBuffer` (what its logical body is), which is what `CLBuffer` means.
-/

public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

/-- Run-time body of `CLBuffer.devInts32`: the buffer object. Sound: `b` holds `b.toBuffer`. -/
unsafe def _root_.NumLean.CLBuffer.devInts32Impl (b : CLBuffer Int32) : DevInts (.i32 b.toBuffer) := unsafeCast b.toObj

/-- Run-time body of `CLBuffer.devInts64`: the buffer object. Sound: `b` holds `b.toBuffer`. -/
unsafe def _root_.NumLean.CLBuffer.devInts64Impl (b : CLBuffer Int64) : DevInts (.i64 b.toBuffer) := unsafeCast b.toObj

/-- Run-time body of `CLBuffer.devIntsU32`: the buffer object. Sound: `b` holds `b.toBuffer`. -/
unsafe def _root_.NumLean.CLBuffer.devIntsU32Impl (b : CLBuffer UInt32) : DevInts (.u32 b.toBuffer) := unsafeCast b.toObj

/-- Run-time body of `CLBuffer.devIntsU64`: the buffer object. Sound: `b` holds `b.toBuffer`. -/
unsafe def _root_.NumLean.CLBuffer.devIntsU64Impl (b : CLBuffer UInt64) : DevInts (.u64 b.toBuffer) := unsafeCast b.toObj

end NumLean.KernelLang
