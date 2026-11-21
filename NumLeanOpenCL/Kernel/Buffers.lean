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

**Logically** a device buffer of integers is its contents: `IntStore.toDevice` is the identity and
`AnyBuf.ofCLInt32 b` has the storage `IntStore.i32 b.toBuffer`. At run time the storage is the device buffer
(`IntStore.dev`; the bodies are in `Internal/Buffers.lean`), with the same width and signedness, so
`Ins.istore` and the integer analysis of a launch see the same buffer either way.

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

/-- The storage of a buffer of integers on the device: a host buffer is uploaded once (one allocation, the bytes
up, no sync) and the launches that take it upload nothing. Logically the same storage. -/
@[implemented_by IntStore.toDeviceImpl]
def IntStore.toDevice (st : IntStore) : IntStore := st

section

variable {R Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- A device buffer of 32-bit integers as a buffer of integers: it stays on the device (no upload per launch).
`dims` are the extents of its axes. -/
@[implemented_by AnyBuf.ofCLInt32Impl]
def AnyBuf.ofCLInt32 (b : CLBuffer Int32) (dims : List Nat) : AnyBuf R .int :=
  .ints b.size dims (fun j => (b.toBuffer.toArray.getD j 0).toInt) (.i32 b.toBuffer) ⟨-2147483648, 2147483647⟩
    (fun j => by
      have h1 := Int32.le_toInt (b.toBuffer.toArray.getD j 0)
      have h2 := Int32.toInt_lt (b.toBuffer.toArray.getD j 0)
      constructor <;> dsimp only <;> omega)
    (by constructor <;> decide)

/-- A device buffer of 64-bit integers as a buffer of integers: it stays on the device. -/
@[implemented_by AnyBuf.ofCLInt64Impl]
def AnyBuf.ofCLInt64 (b : CLBuffer Int64) (dims : List Nat) : AnyBuf R .int :=
  .ints b.size dims (fun j => (b.toBuffer.toArray.getD j 0).toInt) (.i64 b.toBuffer)
    ⟨-9223372036854775808, 9223372036854775807⟩
    (fun j => by
      have h1 := Int64.le_toInt (b.toBuffer.toArray.getD j 0)
      have h2 := Int64.toInt_lt (b.toBuffer.toArray.getD j 0)
      constructor <;> dsimp only <;> omega)
    (by constructor <;> decide)

/-- **A device buffer of 32-bit integers as a buffer of integers with the exact range of its elements** (and
zero): it stays on the device, and the range is found by one pass over its contents, downloaded once when the
buffer is made (one sync; no upload and no sync at a launch). A launch that reads indices from it computes with
32-bit integers when the indices and the sizes allow it. -/
@[implemented_by AnyBuf.ofCLInt32RangedImpl]
def AnyBuf.ofCLInt32Ranged (b : CLBuffer Int32) (dims : List Nat) : AnyBuf R .int :=
  let a := b.toBuffer.toArray
  let r := Bound.rangeOf a.size fun j _ => (a.getD j 0).toInt
  .ints b.size dims (fun j => (a.getD j 0).toInt) (.i32 b.toBuffer) r.1
    (fun j => by
      by_cases h : j < a.size
      · exact r.2.2.2 j h
      · have h0 : a.getD j 0 = 0 := by simp [Array.getD, h]
        have h1 : (0 : Int32).toInt = 0 := by decide
        rw [h0, h1]
        exact ⟨r.2.1, r.2.2.1⟩)
    ⟨r.2.1, r.2.2.1⟩

/-- **A device buffer of 64-bit integers as a buffer of integers with the exact range of its elements** (and
zero), as `AnyBuf.ofCLInt32Ranged`: with elements below `2 ^ 31` in magnitude, a launch that reads them may
compute with 32-bit integers. -/
@[implemented_by AnyBuf.ofCLInt64RangedImpl]
def AnyBuf.ofCLInt64Ranged (b : CLBuffer Int64) (dims : List Nat) : AnyBuf R .int :=
  let a := b.toBuffer.toArray
  let r := Bound.rangeOf a.size fun j _ => (a.getD j 0).toInt
  .ints b.size dims (fun j => (a.getD j 0).toInt) (.i64 b.toBuffer) r.1
    (fun j => by
      by_cases h : j < a.size
      · exact r.2.2.2 j h
      · have h0 : a.getD j 0 = 0 := by simp [Array.getD, h]
        have h1 : (0 : Int64).toInt = 0 := by decide
        rw [h0, h1]
        exact ⟨r.2.1, r.2.2.1⟩)
    ⟨r.2.1, r.2.2.1⟩

/-- A device buffer of unsigned 32-bit integers as a buffer of `u32`: it stays on the device. -/
@[implemented_by AnyBuf.ofCLUInt32Impl]
def AnyBuf.ofCLUInt32 (b : CLBuffer UInt32) (dims : List Nat) : AnyBuf R (.uint false) :=
  .u32s b.size dims (fun j => b.toBuffer.toArray.getD j 0) (.u32 b.toBuffer)

/-- A device buffer of unsigned 64-bit integers as a buffer of `u64`: it stays on the device. -/
@[implemented_by AnyBuf.ofCLUInt64Impl]
def AnyBuf.ofCLUInt64 (b : CLBuffer UInt64) (dims : List Nat) : AnyBuf R (.uint true) :=
  .u64s b.size dims (fun j => b.toBuffer.toArray.getD j 0) (.u64 b.toBuffer)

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
  | _, .ints m d g st r h z => .ints m d g st.toDevice r h z
  | _, .u32s m d g st => .u32s m d g st.toDevice
  | _, .u64s m d g st => .u64s m d g st.toDevice

/-- **Host inputs on the device**, buffer by buffer (`AnyBuf.toDevice`). -/
def Ins.toDevice : (Γ : List Ty) → Ins K Γ → Ins KCL Γ
  | [], _ => ()
  | _ :: Γ, (b, rest) => (b.toDevice, Ins.toDevice Γ rest)

end

end NumLean.KernelLang
