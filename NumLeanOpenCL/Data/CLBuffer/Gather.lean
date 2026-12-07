/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.CLBuffer.Layout
public import NumLean.Interface.Spec.TensorType
public import NumLean.Interface.Spec.TensorTypeLemmas
public import NumLean.Tensor.Lookup

/-!
# `CLBuffer`: block gather on the device

`copyGather src srcMap` is NumLean's `Vector.copyGather` on a device buffer: `m` blocks of `width`
consecutive elements, block `b` being block `srcMap.table[b]` of `src`. It runs as the byte-generic
kernel `gather_blocks` of `opencl/layout.cl` (design rules 7 and 8): one work item per result element.

At run time the table of a `LookupMap` is an `IndexArray` (32-bit words, 64-bit words or `Nat`s), so
`copyGather` passes the extern its entries as 64-bit words (`IndexArray.toBuffer64Wrapping`). The table
lives on the host: each call uploads it to a temporary device buffer (1 allocation, `m * 8` bytes up,
no write command, no sync), which is released after the launch. The result is 1 allocation of
`m * width` elements. An empty result (`m = 0` or `width = 0`) makes no OpenCL call. A host-view `src`
gets a temporary upload.
-/

public section

namespace NumLean

namespace CLBuffer

open Tensor

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e]

/-- The launcher behind `copyGather`: the table as a `Buffer UInt64` (`c/numleanopencl_layout.c`). Only
`copyGatherImpl` calls it. -/
@[extern "numleanopencl_buffer_copy_gather"]
unsafe def copyGatherRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] {_m _n' _width : @& Nat}
    (src : @& CLBuffer K) (_table : @& Buffer UInt64) : CLBuffer K :=
  src

/-- Run-time body of `copyGather`: the table of the map as 64-bit words (`IndexArray.toBuffer64Wrapping`: no copy
when it is stored in 64-bit words, else one conversion on the host). -/
unsafe def copyGatherImpl {e : Nat} [ByteRepr K e] [NeZero e] {m n' width : Nat}
    (src : CLBuffer K) (srcMap : LookupMap m n') (_hsrc : src.size = n' * width) : CLBuffer K :=
  copyGatherRaw (e := e) (_m := m) (_n' := n') (_width := width) src srcMap.table.toBuffer64Wrapping

/-- Gathers blocks: the result is `m` blocks of `width` elements, block `b` being block
`srcMap.table[b]` of `src`, NumLean's `Vector.copyGather`. One launch of `gather_blocks` plus the
per-call upload of the table, no sync. -/
@[implemented_by copyGatherImpl]
def copyGather {e : Nat} [ByteRepr K e] [NeZero e] {m n' width : Nat}
    (src : CLBuffer K) (srcMap : LookupMap m n') (hsrc : src.size = n' * width) :
    CLBuffer K :=
  ofBuffer (Buffer.ofArray (Vector.copyGather ⟨src.toBuffer.toArray, size_toArray_toBuffer_of_size hsrc⟩
    srcMap).toArray)

@[simp] theorem size_copyGather {m n' width : Nat} (src : CLBuffer K) (srcMap : LookupMap m n')
    (hsrc : src.size = n' * width) : (copyGather src srcMap hsrc).size = m * width := by
  simp [copyGather]

theorem toArray_toBuffer_copyGather {m n' width : Nat} (src : CLBuffer K) (srcMap : LookupMap m n')
    (hsrc : src.size = n' * width) :
    (copyGather src srcMap hsrc).toBuffer.toArray =
      (Vector.copyGather ⟨src.toBuffer.toArray, size_toArray_toBuffer_of_size hsrc⟩ srcMap).toArray := by
  simp [copyGather]

end CLBuffer

end NumLean
