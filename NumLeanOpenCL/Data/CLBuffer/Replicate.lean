/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.CLBuffer.Basic
public import NumLean.Storage.Buffer.Build
public import NumLean.Storage.Buffer.BuildLemmas

/-!
# `CLBuffer`: `uninit` and `replicate` on the device

* `uninit m` allocates `m * n` bytes of device memory without writing them (1 allocation, no
  kernel; no `cl_mem` for `m = 0`). It is for kernels that write every element.
* `replicateInto xs pattern h` fills `xs` with the one element of `pattern` by one launch of
  `opencl/fill.cl`. When `xs` is exclusive the kernel writes into its `cl_mem` (no allocation);
  otherwise (shared, or a host `ByteArray` by rule 1) a new buffer is allocated first.
* `replicate m x` is `replicateInto (uninit m)` of the one-element host buffer of `x`: 1 allocation,
  1 launch, no sync.

The host pattern is a kernel argument by value (0 bytes up) when an element has at most
`NUMLEANOPENCL_MAX_BY_VALUE_BYTES` = 128 bytes (`c/numleanopencl.h`); a larger element is uploaded to
a temporary buffer first (1 allocation, `n` bytes up), still with one launch and no sync.

The logical bodies go through `ofBuffer` and NumLean's `Buffer.uninit` / `Buffer.replicate`.
-/

public section

namespace NumLean

namespace CLBuffer

variable {K : Type} {n : Nat} [ByteRepr K n] [NeZero n]

/-- `m` uninitialised elements on the device: one allocation of `m * n` bytes which are not written
(logically zeros, which no operation can tell apart), no kernel and no `cl_mem` for `m = 0`. -/
@[extern "numleanopencl_buffer_uninit"]
def uninit {n : @& Nat} [inst : @& ByteRepr (Uninitialized n) n] [NeZero n] (m : @& Nat) :
    CLBuffer (Uninitialized n) :=
  ofBuffer (Buffer.uninit m)

/-- Fills `xs` with the single element of the host buffer `pattern`. `xs` is consumed: if it is
exclusive, the fill kernel writes into its memory (no allocation) and the result is the same
object; otherwise a new buffer is allocated and `xs` released. One kernel launch (none for size 0),
no sync, and 0 bytes up when an element has at most 128 bytes (otherwise `n` bytes). -/
@[extern "numleanopencl_buffer_replicate_into"]
def replicateInto {n : @& Nat} [inst : @& ByteRepr K n] [NeZero n] (xs : CLBuffer (Uninitialized n))
    (pattern : @& Buffer K) (h : pattern.size = 1) : CLBuffer K :=
  ofBuffer (Buffer.replicate xs.size (pattern.get 0 (by omega)))

@[simp] theorem size_uninit (m : Nat) : (uninit m : CLBuffer (Uninitialized n)).size = m := by
  simp [uninit]

@[simp] theorem size_replicateInto (xs : CLBuffer (Uninitialized n)) (pattern : Buffer K)
    (h : pattern.size = 1) : (replicateInto xs pattern h).size = xs.size := by
  simp [replicateInto]

theorem toBuffer_replicateInto (xs : CLBuffer (Uninitialized n)) (pattern : Buffer K)
    (h : pattern.size = 1) :
    (replicateInto xs pattern h).toBuffer = Buffer.replicate xs.size (pattern.get 0 (by omega)) := by
  simp [replicateInto]

/-- Run-time body of `replicate`: it calls only externs on `CLBuffer` values (`uninit`,
`replicateInto`). The one-element host pattern `Buffer.replicate 1 x` is host code on a `Buffer` and
never touches `model`. -/
unsafe def replicateImpl (m : Nat) (x : K) : CLBuffer K :=
  replicateInto (uninit m) (Buffer.replicate 1 x) (by simp)

/-- `m` copies of `x` on the device: one allocation, one fill launch, no sync, no bytes up for
elements up to 128 bytes. At run time `replicateImpl`, which calls only externs on `CLBuffer`
values. -/
@[implemented_by replicateImpl]
def replicate (m : Nat) (x : K) : CLBuffer K :=
  ofBuffer (Buffer.replicate m x)

@[simp] theorem toBuffer_replicate (m : Nat) (x : K) :
    (replicate m x).toBuffer = Buffer.replicate m x := by
  simp [replicate]

@[simp] theorem size_replicate (m : Nat) (x : K) : (replicate m x).size = m := by
  simp [replicate]

end CLBuffer

end NumLean
