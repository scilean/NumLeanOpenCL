/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Kernel.Internal.Buffers
public import NumLean.Kernel.Machine.IntRange

/-!
# The inputs of a launch on the device

`Ins (CL K) Γ` (`NumLean/Kernel/Run/Buffers.lean`) are the inputs of a launch on device tensors: a buffer of
reals or of small arrays of reals is a tensor of `CL K` or of `SmallTensor (CL K) s` (its storage is a device
buffer `CLBuffer K`), and a buffer of integers is

* a host buffer (`AnyBuf.ofInt32`, …), which every launch uploads, or
* a device buffer that stays on the device: `AnyBuf.ofCLInt32`, `ofCLInt64`, `ofCLUInt32`, `ofCLUInt64` of a
  `CLBuffer`, or `AnyBuf.toDevice` of a host input.

`AnyBuf.toDevice` and `Ins.toDevice` move host inputs to the device (one upload per buffer).

**The range of an index buffer.** The integer analysis of a launch works with the range that a buffer of
integers carries. `AnyBuf.ofCLInt32` and `AnyBuf.ofCLInt64` give the range of the storage type (a launch that
reads such a buffer computes with 64-bit integers, or runs the semantics). For 32-bit launches attach the exact
range where the buffer is made: on the host before the upload (`(AnyBuf.ofInt32Ranged x).toDevice`: `toDevice`
keeps the range), or for a buffer that is already on the device `AnyBuf.ofCLInt32Ranged`,
`AnyBuf.ofCLInt64Ranged`, which download the contents once (one sync, when the buffer is made, not at a launch)
and find the least and the greatest element; a range known by proof is attached with `AnyBuf.withRange` (nothing
is read).

**A device buffer of integers is its contents and a handle typed by them** (`IntStore.dev`, NumLean's
`Run/Buffers.lean`): the contents are computed only when the semantics reads them (a `Thunk`: one download), the
width, signedness and number of the integers are known at once, and the handle has the type `DevInts c` of the
integers `c` it holds. The only functions that make such a handle are `CLBuffer.devInts32`, `devInts64`,
`devIntsU32`, `devIntsU64` (opaque, `@[implemented_by]` the buffer object): **the trusted assumption** is that a
`CLBuffer` `b` holds `b.toBuffer`. So a buffer of integers on the device holds what the semantics reads, and has
the length the semantics reads, by construction: no value says otherwise.

Proof obligations kept here: `IntStore.Lemmas.get_toDevice`, `kind_toDevice`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

/-- **The handle of a device buffer of 32-bit integers** for the integers it holds. Logically unspecified (the
type has no other value); at run time the buffer object. Trusted: `b` holds `b.toBuffer`. -/
@[implemented_by _root_.NumLean.CLBuffer.devInts32Impl]
opaque _root_.NumLean.CLBuffer.devInts32 (b : CLBuffer Int32) : DevInts (.i32 b.toBuffer)

/-- The handle of a device buffer of 64-bit integers (see `CLBuffer.devInts32`). -/
@[implemented_by _root_.NumLean.CLBuffer.devInts64Impl]
opaque _root_.NumLean.CLBuffer.devInts64 (b : CLBuffer Int64) : DevInts (.i64 b.toBuffer)

/-- The handle of a device buffer of unsigned 32-bit integers (see `CLBuffer.devInts32`). -/
@[implemented_by _root_.NumLean.CLBuffer.devIntsU32Impl]
opaque _root_.NumLean.CLBuffer.devIntsU32 (b : CLBuffer UInt32) : DevInts (.u32 b.toBuffer)

/-- The handle of a device buffer of unsigned 64-bit integers (see `CLBuffer.devInts32`). -/
@[implemented_by _root_.NumLean.CLBuffer.devIntsU64Impl]
opaque _root_.NumLean.CLBuffer.devIntsU64 (b : CLBuffer UInt64) : DevInts (.u64 b.toBuffer)

/-- The storage of the integers of a device buffer of 32-bit integers (no download). -/
def IntStore.ofCL32 (b : CLBuffer Int32) : IntStore :=
  .dev (Thunk.mk fun _ => .i32 b.toBuffer) (4, true) b.size rfl (CLBuffer.size_toBuffer b) b.devInts32

/-- The storage of the integers of a device buffer of 64-bit integers (no download). -/
def IntStore.ofCL64 (b : CLBuffer Int64) : IntStore :=
  .dev (Thunk.mk fun _ => .i64 b.toBuffer) (8, true) b.size rfl (CLBuffer.size_toBuffer b) b.devInts64

/-- The storage of the integers of a device buffer of unsigned 32-bit integers (no download). -/
def IntStore.ofCLU32 (b : CLBuffer UInt32) : IntStore :=
  .dev (Thunk.mk fun _ => .u32 b.toBuffer) (4, false) b.size rfl (CLBuffer.size_toBuffer b) b.devIntsU32

/-- The storage of the integers of a device buffer of unsigned 64-bit integers (no download). -/
def IntStore.ofCLU64 (b : CLBuffer UInt64) : IntStore :=
  .dev (Thunk.mk fun _ => .u64 b.toBuffer) (8, false) b.size rfl (CLBuffer.size_toBuffer b) b.devIntsU64

/-- **The storage of a buffer of integers on the device**: a host buffer is uploaded once (one allocation, the
bytes up, no sync) and the launches that take it upload nothing; integers that no compiled code reads
(`HostInts.elems`) and a device buffer stay. The integers are the same (`IntStore.Lemmas.get_toDevice`). -/
def IntStore.toDevice : IntStore → IntStore
  | .host (.i32 b) => .dev (Thunk.mk fun _ => .i32 b) (4, true) b.size rfl rfl
      ((CLBuffer.toBuffer_ofBuffer b) ▸ (CLBuffer.ofBuffer b).devInts32)
  | .host (.i64 b) => .dev (Thunk.mk fun _ => .i64 b) (8, true) b.size rfl rfl
      ((CLBuffer.toBuffer_ofBuffer b) ▸ (CLBuffer.ofBuffer b).devInts64)
  | .host (.u32 b) => .dev (Thunk.mk fun _ => .u32 b) (4, false) b.size rfl rfl
      ((CLBuffer.toBuffer_ofBuffer b) ▸ (CLBuffer.ofBuffer b).devIntsU32)
  | .host (.u64 b) => .dev (Thunk.mk fun _ => .u64 b) (8, false) b.size rfl rfl
      ((CLBuffer.toBuffer_ofBuffer b) ▸ (CLBuffer.ofBuffer b).devIntsU64)
  | st => st

/-- Moving a storage to the device keeps its integers. (Proof obligation of `AnyBuf.toDevice`.) -/
theorem IntStore.Lemmas.get_toDevice (st : IntStore) (j : Nat) : st.toDevice.get j = st.get j := by
  rcases st with c | _ <;> try rfl
  rcases c <;> rfl

/-- Moving a storage to the device keeps its kind. (Proof obligation of `AnyBuf.toDevice`.) -/
theorem IntStore.Lemmas.kind_toDevice (st : IntStore) : st.toDevice.kind = st.kind := by
  rcases st with c | _ <;> try rfl
  rcases c <;> rfl

section

variable {R Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- A device buffer of 32-bit integers as a buffer of integers: it stays on the device (no upload per launch).
`dims` are the extents of its axes. -/
def AnyBuf.ofCLInt32 (b : CLBuffer Int32) (dims : List Nat) : AnyBuf R .int :=
  .ints (IntStore.ofCL32 b) dims ⟨-2147483648, 2147483647⟩ (IntStore.Lemmas.get_i32_mem b.toBuffer)
    (by constructor <;> decide)

/-- A device buffer of 64-bit integers as a buffer of integers: it stays on the device. -/
def AnyBuf.ofCLInt64 (b : CLBuffer Int64) (dims : List Nat) : AnyBuf R .int :=
  .ints (IntStore.ofCL64 b) dims ⟨-9223372036854775808, 9223372036854775807⟩
    (IntStore.Lemmas.get_i64_mem b.toBuffer) (by constructor <;> decide)

/-- **A device buffer of 32-bit integers as a buffer of integers with the exact range of its elements** (and
zero): it stays on the device, and the range is found by one pass over its contents, downloaded once when the
buffer is made (one sync; no upload and no sync at a launch). A launch that reads indices from it computes with
32-bit integers when the indices and the sizes allow it. -/
def AnyBuf.ofCLInt32Ranged (b : CLBuffer Int32) (dims : List Nat) : AnyBuf R .int :=
  AnyBuf.ofRanged (IntStore.ofCL32 b) dims

/-- **A device buffer of 64-bit integers as a buffer of integers with the exact range of its elements** (and
zero), as `AnyBuf.ofCLInt32Ranged`: with elements below `2 ^ 31` in magnitude, a launch that reads them may
compute with 32-bit integers. -/
def AnyBuf.ofCLInt64Ranged (b : CLBuffer Int64) (dims : List Nat) : AnyBuf R .int :=
  AnyBuf.ofRanged (IntStore.ofCL64 b) dims

/-- A device buffer of unsigned 32-bit integers as a buffer of `u32`: it stays on the device. -/
def AnyBuf.ofCLUInt32 (b : CLBuffer UInt32) (dims : List Nat) : AnyBuf R (.uint false) :=
  .u32s (IntStore.ofCLU32 b) dims rfl

/-- A device buffer of unsigned 64-bit integers as a buffer of `u64`: it stays on the device. -/
def AnyBuf.ofCLUInt64 (b : CLBuffer UInt64) (dims : List Nat) : AnyBuf R (.uint true) :=
  .u64s (IntStore.ofCLU64 b) dims rfl

end

section

variable {K KCL : Type} {n : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL] [CLScalar K (CL K)]
  {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt] [SmallTensorOps KCL KCLt]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]

/-- **A host input on the device**: a tensor of reals or of small arrays is uploaded (`Tensor.ofHost`: one
allocation, the bytes up, no sync), and so is the storage of a buffer of integers (`IntStore.toDevice`), which
then stays on the device. The elements, the extents and the proved range of a buffer of integers are kept. -/
def AnyBuf.toDevice : {τ : Ty} → AnyBuf K τ → AnyBuf KCL τ
  | _, .scalar d x => .scalar d (Tensor.ofHost x)
  | _, .array d x => .array d (Tensor.ofHost x)
  | _, .ints st d r h z => .ints st.toDevice d r (fun j => IntStore.Lemmas.get_toDevice st j ▸ h j) z
  | _, .u32s st d h => .u32s st.toDevice d ((IntStore.Lemmas.kind_toDevice st).trans h)
  | _, .u64s st d h => .u64s st.toDevice d ((IntStore.Lemmas.kind_toDevice st).trans h)

/-- **Host inputs on the device**, buffer by buffer (`AnyBuf.toDevice`). -/
def Ins.toDevice : (Γ : List Ty) → Ins K Γ → Ins KCL Γ
  | [], _ => ()
  | _ :: Γ, (b, rest) => (b.toDevice, Ins.toDevice Γ rest)

end

end NumLean.KernelLang
