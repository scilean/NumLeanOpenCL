module

public import NumLeanOpenCL.Kernel.Scalar
public import NumLeanOpenCL.Unsafe.Launch
public import NumLean.Kernel.Run.Buffers
public import NumLean.Kernel.Machine.IntRange

/-!
# Run-time bodies of the device buffers of integers

Unsafe code: a device buffer as the handle of an `IntStore.dev` (`devStore`; the handle is the buffer object with
its type forgotten), and the bodies of `IntStore.toDevice`, `AnyBuf.ofCLInt32`, `ofCLInt64`, `ofCLInt32Ranged`, `ofCLInt64Ranged`,
`ofCLUInt32`, `ofCLUInt64` that `Kernel/Buffers.lean` attaches with `@[implemented_by]`. A body differs from its logical
definition in the storage alone: the device buffer itself instead of its contents on the host. The width and the
signedness of the storage, the number of elements and the elements are the same, and the elements are read from
the device only if the semantics runs (one download, kept).
-/

public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

/-- A device buffer of `bytes`-wide integers as the storage of a buffer of integers. -/
unsafe def devStore {X : Type} {n : Nat} [ByteRepr X n] [NeZero n] (bytes : Nat) (signed : Bool)
    (b : CLBuffer X) : IntStore :=
  .dev bytes signed (unsafeCast b.toObj)

/-- Run-time body of `IntStore.toDevice`: a host buffer is uploaded (one allocation, the bytes up, no sync), a
device buffer stays. -/
unsafe def IntStore.toDeviceImpl : IntStore → IntStore
  | .i32 b => devStore 4 true (CLBuffer.ofBuffer b)
  | .i64 b => devStore 8 true (CLBuffer.ofBuffer b)
  | .u32 b => devStore 4 false (CLBuffer.ofBuffer b)
  | .u64 b => devStore 8 false (CLBuffer.ofBuffer b)
  | st => st

variable {R Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- Run-time body of `AnyBuf.ofCLInt32`: the buffer stays on the device. -/
unsafe def AnyBuf.ofCLInt32Impl (b : CLBuffer Int32) (dims : List Nat) : AnyBuf R .int :=
  let a : Thunk (Array Int32) := Thunk.mk fun _ => b.toBuffer.toArray
  .ints b.size dims (fun j => (a.get.getD j 0).toInt) (devStore 4 true b) ⟨-2147483648, 2147483647⟩
    (fun j => by
      have h1 := Int32.le_toInt (a.get.getD j 0)
      have h2 := Int32.toInt_lt (a.get.getD j 0)
      constructor <;> dsimp only <;> omega)
    (by constructor <;> decide)

/-- Run-time body of `AnyBuf.ofCLInt64`: the buffer stays on the device. -/
unsafe def AnyBuf.ofCLInt64Impl (b : CLBuffer Int64) (dims : List Nat) : AnyBuf R .int :=
  let a : Thunk (Array Int64) := Thunk.mk fun _ => b.toBuffer.toArray
  .ints b.size dims (fun j => (a.get.getD j 0).toInt) (devStore 8 true b)
    ⟨-9223372036854775808, 9223372036854775807⟩
    (fun j => by
      have h1 := Int64.le_toInt (a.get.getD j 0)
      have h2 := Int64.toInt_lt (a.get.getD j 0)
      constructor <;> dsimp only <;> omega)
    (by constructor <;> decide)

/-- Run-time body of `AnyBuf.ofCLInt32Ranged`: the buffer stays on the device; its contents are downloaded once,
here, for the range (and kept for the semantics). -/
unsafe def AnyBuf.ofCLInt32RangedImpl (b : CLBuffer Int32) (dims : List Nat) : AnyBuf R .int :=
  let a := b.toBuffer.toArray
  let r := Bound.rangeOf a.size fun j _ => (a.getD j 0).toInt
  .ints b.size dims (fun j => (a.getD j 0).toInt) (devStore 4 true b) r.1
    (fun j => by
      by_cases h : j < a.size
      · exact r.2.2.2 j h
      · have h0 : a.getD j 0 = 0 := by simp [Array.getD, h]
        have h1 : (0 : Int32).toInt = 0 := by decide
        rw [h0, h1]
        exact ⟨r.2.1, r.2.2.1⟩)
    ⟨r.2.1, r.2.2.1⟩

/-- Run-time body of `AnyBuf.ofCLInt64Ranged`. -/
unsafe def AnyBuf.ofCLInt64RangedImpl (b : CLBuffer Int64) (dims : List Nat) : AnyBuf R .int :=
  let a := b.toBuffer.toArray
  let r := Bound.rangeOf a.size fun j _ => (a.getD j 0).toInt
  .ints b.size dims (fun j => (a.getD j 0).toInt) (devStore 8 true b) r.1
    (fun j => by
      by_cases h : j < a.size
      · exact r.2.2.2 j h
      · have h0 : a.getD j 0 = 0 := by simp [Array.getD, h]
        have h1 : (0 : Int64).toInt = 0 := by decide
        rw [h0, h1]
        exact ⟨r.2.1, r.2.2.1⟩)
    ⟨r.2.1, r.2.2.1⟩

/-- Run-time body of `AnyBuf.ofCLUInt32`: the buffer stays on the device. -/
unsafe def AnyBuf.ofCLUInt32Impl (b : CLBuffer UInt32) (dims : List Nat) : AnyBuf R (.uint false) :=
  let a : Thunk (Array UInt32) := Thunk.mk fun _ => b.toBuffer.toArray
  .u32s b.size dims (fun j => a.get.getD j 0) (devStore 4 false b)

/-- Run-time body of `AnyBuf.ofCLUInt64`: the buffer stays on the device. -/
unsafe def AnyBuf.ofCLUInt64Impl (b : CLBuffer UInt64) (dims : List Nat) : AnyBuf R (.uint true) :=
  let a : Thunk (Array UInt64) := Thunk.mk fun _ => b.toBuffer.toArray
  .u64s b.size dims (fun j => a.get.getD j 0) (devStore 8 false b)

end NumLean.KernelLang
