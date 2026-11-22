module

public import NumLeanOpenCL.Data.CLBuffer.Basic
public import NumLean.Scalar.Float32
public import NumLean.Scalar.Complex32

/-!
# Device scalars: `OpenCLType`, `CL`, `CLFloat32` and `CLComplex32`

`OpenCLType K KCL` gives the device type `KCL` of a host type `K`, with `toDevice`/`toHost` and
the laws that they are inverse. `CL K` is the type-level gadget `abbrev CL K := KCL`, so `CL
Float32` reduces to `CLFloat32` and instance search sees `CLFloat32`.

`CLFloat32` and `CLComplex32` are structures around the host scalar: logically a device scalar is
the host value (`toDevice (toHost a) = a` is eta). At run time a device scalar is a `lean_object*`
in one of two states (plan rule 2, "Settled in Phase 2" in the plan note):

* **host**: a `ByteArray` of the `ByteRepr` bytes of the value (4 or 8 bytes). Literals,
  `toDevice` and (later) every operation on host operands give one: no upload, no kernel.
* **pending**: the one-element `CLBuffer` external object that a device command writes (`ofElem`
  here, kernel results later).

Plan rule 1 applies as for `CLBuffer`: the constructor `ofModel` and the fields `model` and `tag`
are private and appear only in the logical bodies of externs and in proofs. Every function that
runs is `@[extern]` (the C is `c/numleanopencl_scalar.c`) or a plain definition through `toHost`
(host data: comparisons, `BEq`, `ToString`, `Repr`, which sync when an operand is pending).

* `toDevice`: makes a host scalar; no OpenCL call, nothing counted.
* `toHost`: host scalar → decode the bytes, nothing counted. Pending → a blocking read, counted as
  1 host sync, the bytes down and 1 scalar transfer; never memoized, so observing a pending scalar
  twice syncs twice.
* `ofElem`: element `i` of a device buffer as a pending scalar: one allocation and one device
  copy, no launch, no sync (a buffer of one element: the buffer object itself, shared). On a host view of a buffer (rule 1) it is a host scalar.
-/

public section

namespace NumLean

/-- The device type `KCL` of the host type `K`, with the transfers and the laws that they are
inverse. The laws are the only ones: nothing about arithmetic. -/
class OpenCLType (K : Type) (KCL : outParam Type) where
  /-- Host value to device value. -/
  toDevice : K → KCL
  /-- Device value to host value. -/
  toHost : KCL → K
  toHost_toDevice : ∀ x, toHost (toDevice x) = x
  toDevice_toHost : ∀ y, toDevice (toHost y) = y

attribute [simp] OpenCLType.toHost_toDevice OpenCLType.toDevice_toHost

/-- The device version of `K`: `CL Float32` is `CLFloat32`, by `rfl`. -/
abbrev CL (K : Type) {KCL : Type} [OpenCLType K KCL] : Type := KCL

/-- A single-precision scalar on the device. Logically the host `Float32`; at run time a host
`ByteArray` or a one-element device buffer (see the module doc). The field `tag` exists only to
keep the structure boxed: a structure with the single field `Float32` would be an unboxed
`float`, not an object. -/
structure CLFloat32 where
  private ofModel ::
  private model : Float32
  private tag : Unit

/-- A single-precision complex scalar on the device. Logically the host `Complex32`; at run time as
`CLFloat32`, with 8 bytes. The field `tag` exists only to keep the structure boxed. -/
structure CLComplex32 where
  private ofModel ::
  private model : Complex32
  private tag : Unit

namespace CLFloat32

/-- A host scalar holding `x`: 4 bytes, no OpenCL call, nothing counted. -/
@[extern "numleanopencl_float32_to_device"]
def toDevice (x : Float32) : CLFloat32 :=
  ⟨x, ()⟩

/-- The value. Host scalar: decodes the bytes, nothing counted. Pending scalar: a blocking read,
counted as 1 host sync, 4 bytes down and 1 scalar transfer, never memoized. -/
@[extern "numleanopencl_float32_to_host"]
def toHost (x : @& CLFloat32) : Float32 :=
  x.model

/-- The scalar is a host value; the instance gives `Inhabited` without a device call. -/
instance : Inhabited CLFloat32 := ⟨toDevice 0⟩

@[simp] theorem toHost_toDevice (x : Float32) : (toDevice x).toHost = x := by
  rfl

@[simp] theorem toDevice_toHost (y : CLFloat32) : toDevice y.toHost = y := by
  rfl

theorem toHost_injective : Function.Injective toHost :=
  fun a b h => by rw [← toDevice_toHost a, h, toDevice_toHost]

@[ext] theorem ext {a b : CLFloat32} (h : a.toHost = b.toHost) : a = b :=
  toHost_injective h

theorem toDevice_injective : Function.Injective toDevice :=
  fun a b h => by rw [← toHost_toDevice a, h, toHost_toDevice]

/-- Element `i` of a device buffer, as a pending scalar: one allocation of one element and one
`clEnqueueCopyBuffer`, no launch, no sync; of a device buffer of one element, that buffer object itself (shared,
no OpenCL call). On a host view of the buffer
(rule 1) it is a host scalar with that element's bytes and no OpenCL call. -/
@[extern "numleanopencl_float32_of_elem"]
def ofElem (xs : @& CLBuffer Float32) (i : @& Nat) (h : i < xs.size) : CLFloat32 :=
  toDevice (xs.toBuffer.get i (by simpa using h))

theorem toHost_ofElem (xs : CLBuffer Float32) (i : Nat) (h : i < xs.size) :
    (ofElem xs i h).toHost = xs.toBuffer.get i (by simpa using h) := by
  simp [ofElem]

end CLFloat32

namespace CLComplex32

/-- A host scalar holding `z`: 8 bytes, no OpenCL call, nothing counted. -/
@[extern "numleanopencl_complex32_to_device"]
def toDevice (z : @& Complex32) : CLComplex32 :=
  ⟨z, ()⟩

/-- The value. Host scalar: decodes the bytes, nothing counted. Pending scalar: a blocking read,
counted as 1 host sync, 8 bytes down and 1 scalar transfer, never memoized. -/
@[extern "numleanopencl_complex32_to_host"]
def toHost (x : @& CLComplex32) : Complex32 :=
  x.model

/-- The scalar is a host value; the instance gives `Inhabited` without a device call. -/
instance : Inhabited CLComplex32 := ⟨toDevice ⟨0, 0⟩⟩

@[simp] theorem toHost_toDevice (z : Complex32) : (toDevice z).toHost = z := by
  rfl

@[simp] theorem toDevice_toHost (y : CLComplex32) : toDevice y.toHost = y := by
  rfl

theorem toHost_injective : Function.Injective toHost :=
  fun a b h => by rw [← toDevice_toHost a, h, toDevice_toHost]

@[ext] theorem ext {a b : CLComplex32} (h : a.toHost = b.toHost) : a = b :=
  toHost_injective h

theorem toDevice_injective : Function.Injective toDevice :=
  fun a b h => by rw [← toHost_toDevice a, h, toHost_toDevice]

/-- Element `i` of a device buffer, as a pending scalar: one allocation of one element and one
`clEnqueueCopyBuffer`, no launch, no sync; of a device buffer of one element, that buffer object itself (shared,
no OpenCL call). On a host view of the buffer (rule 1) it is a host
scalar with that element's bytes and no OpenCL call. -/
@[extern "numleanopencl_complex32_of_elem"]
def ofElem (xs : @& CLBuffer Complex32) (i : @& Nat) (h : i < xs.size) : CLComplex32 :=
  toDevice (xs.toBuffer.get i (by simpa using h))

theorem toHost_ofElem (xs : CLBuffer Complex32) (i : Nat) (h : i < xs.size) :
    (ofElem xs i h).toHost = xs.toBuffer.get i (by simpa using h) := by
  simp [ofElem]

end CLComplex32

instance : OpenCLType Float32 CLFloat32 where
  toDevice := CLFloat32.toDevice
  toHost := CLFloat32.toHost
  toHost_toDevice := CLFloat32.toHost_toDevice
  toDevice_toHost := CLFloat32.toDevice_toHost

instance : OpenCLType Complex32 CLComplex32 where
  toDevice := CLComplex32.toDevice
  toHost := CLComplex32.toHost
  toHost_toDevice := CLComplex32.toHost_toDevice
  toDevice_toHost := CLComplex32.toDevice_toHost

/-! ### Host-data operations

Plain definitions through `toHost`: they never touch the model, and sync once per pending operand
(none for host scalars). -/

namespace CLFloat32

instance : LT CLFloat32 := ⟨fun a b => a.toHost < b.toHost⟩

instance : LE CLFloat32 := ⟨fun a b => a.toHost ≤ b.toHost⟩

instance (a b : CLFloat32) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a.toHost < b.toHost))

instance (a b : CLFloat32) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.toHost ≤ b.toHost))

instance : BEq CLFloat32 := ⟨fun a b => a.toHost == b.toHost⟩

instance : ToString CLFloat32 := ⟨fun a => toString a.toHost⟩

instance : Repr CLFloat32 := ⟨fun a p => reprPrec a.toHost p⟩

/-! ### Literals

Host scalars: no upload, so literals in loops cost no device traffic. -/

instance (n : Nat) : OfNat CLFloat32 n := ⟨toDevice (OfNat.ofNat n)⟩

instance : OfScientific CLFloat32 :=
  ⟨fun m s e => toDevice (OfScientific.ofScientific m s e)⟩

instance : Zero CLFloat32 := ⟨toDevice 0⟩

instance : One CLFloat32 := ⟨toDevice 1⟩

@[simp] theorem toHost_ofNat (n : Nat) : (OfNat.ofNat n : CLFloat32).toHost = OfNat.ofNat n := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_ofScientific (m : Nat) (s : Bool) (e : Nat) :
    (OfScientific.ofScientific m s e : CLFloat32).toHost = OfScientific.ofScientific m s e := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_zero : (0 : CLFloat32).toHost = 0 := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_one : (1 : CLFloat32).toHost = 1 := by
  show (toDevice _).toHost = _
  simp

end CLFloat32

namespace CLComplex32

instance : BEq CLComplex32 := ⟨fun a b => a.toHost == b.toHost⟩

/-- Printed as the host value, through `Complex32`'s `ToString` (one sync for a pending scalar). -/
instance : ToString CLComplex32 := ⟨fun a => toString a.toHost⟩

/-- Printed as the host value, through `Complex32`'s `Repr` (one sync for a pending scalar). -/
instance : Repr CLComplex32 := ⟨fun a p => reprPrec a.toHost p⟩

/-- `n` as `Nat.cast n`: NumLean has no `OfNat Complex32 n` for all `n`, only `NatCast`. -/
instance (n : Nat) : OfNat CLComplex32 n := ⟨toDevice (Nat.cast n)⟩

instance : OfScientific CLComplex32 :=
  ⟨fun m s e => toDevice (OfScientific.ofScientific m s e)⟩

instance : Zero CLComplex32 := ⟨toDevice 0⟩

instance : One CLComplex32 := ⟨toDevice 1⟩

@[simp] theorem toHost_ofNat (n : Nat) : (OfNat.ofNat n : CLComplex32).toHost = Nat.cast n := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_ofScientific (m : Nat) (s : Bool) (e : Nat) :
    (OfScientific.ofScientific m s e : CLComplex32).toHost = OfScientific.ofScientific m s e := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_zero : (0 : CLComplex32).toHost = 0 := by
  show (toDevice _).toHost = _
  simp
  rfl

@[simp] theorem toHost_one : (1 : CLComplex32).toHost = 1 := by
  show (toDevice _).toHost = _
  simp
  rfl

end CLComplex32

/-- **The elementary functions that a device computes with its own library** (the OpenCL built-ins `exp`,
`log`, …). No standard fixes their last bit, and a device's differs from the host's C library on some arguments
(NumLeanNativeFalse `CLFloat32/exp`, …: on an NVIDIA GPU and on PoCL). So the device scalars do not claim the host's
functions: their logical model is the device's own function, an opaque constant per scalar type
(`CLFloat32.devFn`, `CLFloat64.devFn`) with no law, and every evaluation of it runs on the device. -/
inductive CLFn where
  | exp | log | sin | cos | tan | sinh | cosh | tanh | asin | acos | atan | asinh | acosh | atanh
  | exp2 | log2 | log10 | cbrt
  deriving DecidableEq, Repr

/-- The op code of the scalar kernel `scalar_unop` (`SCALAR_OP_*` of `opencl/scalar.cl`). -/
def CLFn.op : CLFn → UInt32
  | .exp => 7 | .log => 8 | .sin => 9 | .cos => 10 | .tan => 11 | .sinh => 12 | .cosh => 13 | .tanh => 14
  | .asin => 15 | .acos => 16 | .atan => 17 | .asinh => 18 | .acosh => 19 | .atanh => 20 | .exp2 => 21
  | .log2 => 22 | .log10 => 23 | .cbrt => 24

/-- The binary elementary functions of a device (`pow`, `atan2`), as `CLFn`. -/
inductive CLFn₂ where
  | pow | atan2
  deriving DecidableEq, Repr

/-- The op code of the scalar kernel `scalar_binop`. -/
def CLFn₂.op : CLFn₂ → UInt32
  | .pow => 30 | .atan2 => 31

/-- The complex elementary functions that a device computes with its own library: NumLean's formulas ported to
OpenCL, with the device's real built-ins (`CLFn`) in the place of the host's. As for `CLFn`, the logical model of
a complex device scalar is the device's own function (`CLComplex32.devFn`, `CLComplex64.devFn`), not the host's. -/
inductive CLCFn where
  | log | exp | sin | cos | tan | sinh | cosh | tanh
  deriving DecidableEq, Repr

/-- The op code of the complex scalar kernel `scalar_unop` (`SCALAR_OP_*` of the complex program). -/
def CLCFn.op : CLCFn → UInt32
  | .exp => 7 | .log => 8 | .sin => 10 | .cos => 11 | .tan => 12 | .sinh => 13 | .cosh => 14 | .tanh => 15

end NumLean
