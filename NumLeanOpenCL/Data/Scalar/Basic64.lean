/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Basic
public import NumLean.Scalar.Float64
public import NumLean.Scalar.Complex64
public import NumLean.Interface.Host.Float
public import NumLean.Interface.Host.Internal.Complex64.RealAction

/-!
# Double-precision device scalars: `CLFloat64` and `CLComplex64`

The 64-bit counterparts of `CLFloat32` and `CLComplex32` (`Scalar/Basic.lean`), with the same two
run-time states (a host `ByteArray` of 8 or 16 bytes, or a pending one-element device buffer), the
same design rule 1 discipline and the same externs (`c/numleanopencl_scalar.c`). `CL Float64` reduces
to `CLFloat64` and `CL Complex64` to `CLComplex64`.

Arithmetic on pending 64-bit scalars and the tensor kernels at these types need a device with
double precision (`cl_khr_fp64`); on a device without it the first fp64 kernel panics with a message
that says so (`OpenCL.deviceInfo` reports the capability). Data movement (`ofElem`, transfers,
copies, `replicate`) is byte-generic and works on any device.
-/

public section

namespace NumLean

/-- A double-precision scalar on the device. Logically the host `Float64`; at run time a host
`ByteArray` or a one-element device buffer (see the module doc). The field `tag` exists only to
keep the structure boxed: a structure with the single field `Float64` would be an unboxed
`double`, not an object. -/
structure CLFloat64 where
  private ofModel ::
  private model : Float64
  private tag : Unit

/-- A double-precision complex scalar on the device. Logically the host `Complex64`; at run time as
`CLFloat64`, with 16 bytes. The field `tag` exists only to keep the structure boxed. -/
structure CLComplex64 where
  private ofModel ::
  private model : Complex64
  private tag : Unit

namespace CLFloat64

/-- A host scalar holding `x`: 8 bytes, no OpenCL call, nothing counted. -/
@[extern "numleanopencl_float64_to_device"]
def toDevice (x : Float64) : CLFloat64 :=
  ⟨x, ()⟩

/-- The value. Host scalar: decodes the bytes, nothing counted. Pending scalar: a blocking read,
counted as 1 host sync, 8 bytes down and 1 scalar transfer, never memoized. -/
@[extern "numleanopencl_float64_to_host"]
def toHost (x : @& CLFloat64) : Float64 :=
  x.model

/-- The scalar is a host value; the instance gives `Inhabited` without a device call. -/
instance : Inhabited CLFloat64 := ⟨toDevice 0⟩

@[simp] theorem toHost_toDevice (x : Float64) : (toDevice x).toHost = x := by
  rfl

@[simp] theorem toDevice_toHost (y : CLFloat64) : toDevice y.toHost = y := by
  rfl

theorem toHost_injective : Function.Injective toHost :=
  fun a b h => by rw [← toDevice_toHost a, h, toDevice_toHost]

@[ext] theorem ext {a b : CLFloat64} (h : a.toHost = b.toHost) : a = b :=
  toHost_injective h

theorem toDevice_injective : Function.Injective toDevice :=
  fun a b h => by rw [← toHost_toDevice a, h, toHost_toDevice]

/-- Element `i` of a device buffer, as a pending scalar: one allocation of one element and one
`clEnqueueCopyBuffer`, no launch, no sync; of a device buffer of one element, that buffer object itself (shared,
no OpenCL call). On a host view of the buffer
(rule 1) it is a host scalar with that element's bytes and no OpenCL call. -/
@[extern "numleanopencl_float64_of_elem"]
def ofElem (xs : @& CLBuffer Float64) (i : @& Nat) (h : i < xs.size) : CLFloat64 :=
  toDevice (xs.toBuffer.get i (by simpa using h))

theorem toHost_ofElem (xs : CLBuffer Float64) (i : Nat) (h : i < xs.size) :
    (ofElem xs i h).toHost = xs.toBuffer.get i (by simpa using h) := by
  simp [ofElem]

end CLFloat64

namespace CLComplex64

/-- A host scalar holding `z`: 16 bytes, no OpenCL call, nothing counted. -/
@[extern "numleanopencl_complex64_to_device"]
def toDevice (z : @& Complex64) : CLComplex64 :=
  ⟨z, ()⟩

/-- The value. Host scalar: decodes the bytes, nothing counted. Pending scalar: a blocking read,
counted as 1 host sync, 16 bytes down and 1 scalar transfer, never memoized. -/
@[extern "numleanopencl_complex64_to_host"]
def toHost (x : @& CLComplex64) : Complex64 :=
  x.model

/-- The scalar is a host value; the instance gives `Inhabited` without a device call. -/
instance : Inhabited CLComplex64 := ⟨toDevice ⟨0, 0⟩⟩

@[simp] theorem toHost_toDevice (z : Complex64) : (toDevice z).toHost = z := by
  rfl

@[simp] theorem toDevice_toHost (y : CLComplex64) : toDevice y.toHost = y := by
  rfl

theorem toHost_injective : Function.Injective toHost :=
  fun a b h => by rw [← toDevice_toHost a, h, toDevice_toHost]

@[ext] theorem ext {a b : CLComplex64} (h : a.toHost = b.toHost) : a = b :=
  toHost_injective h

theorem toDevice_injective : Function.Injective toDevice :=
  fun a b h => by rw [← toHost_toDevice a, h, toHost_toDevice]

/-- Element `i` of a device buffer, as a pending scalar: one allocation of one element and one
`clEnqueueCopyBuffer`, no launch, no sync; of a device buffer of one element, that buffer object itself (shared,
no OpenCL call). On a host view of the buffer (rule 1) it is a host
scalar with that element's bytes and no OpenCL call. -/
@[extern "numleanopencl_complex64_of_elem"]
def ofElem (xs : @& CLBuffer Complex64) (i : @& Nat) (h : i < xs.size) : CLComplex64 :=
  toDevice (xs.toBuffer.get i (by simpa using h))

theorem toHost_ofElem (xs : CLBuffer Complex64) (i : Nat) (h : i < xs.size) :
    (ofElem xs i h).toHost = xs.toBuffer.get i (by simpa using h) := by
  simp [ofElem]

end CLComplex64

instance : OpenCLType Float64 CLFloat64 where
  toDevice := CLFloat64.toDevice
  toHost := CLFloat64.toHost
  toHost_toDevice := CLFloat64.toHost_toDevice
  toDevice_toHost := CLFloat64.toDevice_toHost

instance : OpenCLType Complex64 CLComplex64 where
  toDevice := CLComplex64.toDevice
  toHost := CLComplex64.toHost
  toHost_toDevice := CLComplex64.toHost_toDevice
  toDevice_toHost := CLComplex64.toDevice_toHost

/-! ### Host-data operations

Plain definitions through `toHost`: they never touch the model, and sync once per pending operand
(none for host scalars). -/

namespace CLFloat64

instance : LT CLFloat64 := ⟨fun a b => a.toHost < b.toHost⟩

instance : LE CLFloat64 := ⟨fun a b => a.toHost ≤ b.toHost⟩

instance (a b : CLFloat64) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a.toHost < b.toHost))

instance (a b : CLFloat64) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.toHost ≤ b.toHost))

instance : BEq CLFloat64 := ⟨fun a b => a.toHost == b.toHost⟩

instance : ToString CLFloat64 := ⟨fun a => toString a.toHost⟩

instance : Repr CLFloat64 := ⟨fun a p => reprPrec a.toHost p⟩

/-! ### Literals

Host scalars: no upload, so literals in loops cost no device traffic. -/

instance (n : Nat) : OfNat CLFloat64 n := ⟨toDevice (OfNat.ofNat n)⟩

instance : OfScientific CLFloat64 :=
  ⟨fun m s e => toDevice (OfScientific.ofScientific m s e)⟩

instance : Zero CLFloat64 := ⟨toDevice 0⟩

instance : One CLFloat64 := ⟨toDevice 1⟩

/-- **A device scalar runs on the device**: `Platform.select CLFloat64 cpu gpu = gpu`, so code generic in the scalar that
selects by platform takes its device branch at `CL Float64`. None at the complex device scalars: complex code selects
by its real scalar (NumLean's `Scalar/Platform.lean`). -/
instance : HasPlatform CLFloat64 := ⟨.gpu⟩

@[simp] theorem toHost_ofNat (n : Nat) : (OfNat.ofNat n : CLFloat64).toHost = OfNat.ofNat n := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_ofScientific (m : Nat) (s : Bool) (e : Nat) :
    (OfScientific.ofScientific m s e : CLFloat64).toHost = OfScientific.ofScientific m s e := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_zero : (0 : CLFloat64).toHost = 0 := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_one : (1 : CLFloat64).toHost = 1 := by
  show (toDevice _).toHost = _
  simp

end CLFloat64

namespace CLComplex64

instance : BEq CLComplex64 := ⟨fun a b => a.toHost == b.toHost⟩

/-- Printed as the host value, through `Complex64`'s `ToString` (one sync for a pending scalar). -/
instance : ToString CLComplex64 := ⟨fun a => toString a.toHost⟩

/-- Printed as the host value, through `Complex64`'s `Repr` (one sync for a pending scalar). -/
instance : Repr CLComplex64 := ⟨fun a p => reprPrec a.toHost p⟩

/-- `n` as `Nat.cast n`: NumLean has no `OfNat Complex64 n` for all `n`, only `NatCast`. -/
instance (n : Nat) : OfNat CLComplex64 n := ⟨toDevice (Nat.cast n)⟩

instance : OfScientific CLComplex64 :=
  ⟨fun m s e => toDevice (OfScientific.ofScientific m s e)⟩

instance : Zero CLComplex64 := ⟨toDevice 0⟩

instance : One CLComplex64 := ⟨toDevice 1⟩

@[simp] theorem toHost_ofNat (n : Nat) : (OfNat.ofNat n : CLComplex64).toHost = Nat.cast n := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_ofScientific (m : Nat) (s : Bool) (e : Nat) :
    (OfScientific.ofScientific m s e : CLComplex64).toHost = OfScientific.ofScientific m s e := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_zero : (0 : CLComplex64).toHost = 0 := by
  show (toDevice _).toHost = _
  simp
  rfl

@[simp] theorem toHost_one : (1 : CLComplex64).toHost = 1 := by
  show (toDevice _).toHost = _
  simp
  rfl

end CLComplex64

end NumLean
