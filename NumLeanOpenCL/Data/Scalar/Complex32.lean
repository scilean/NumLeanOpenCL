/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Float32

/-!
# `CLComplex32`: arithmetic and the real–complex operations with the dual dispatch

The pattern of `CLFloat32` (`Scalar/Float32.lean`): each operation is a `def` whose logical body is
the host `Complex32` operation on `toHost`, `@[implemented_by]` an `unsafe` implementation that
runs the body when every operand is a host scalar and otherwise calls a scalar kernel of
`opencl/scalar.cl` compiled with `-DT=float2 -DR=float -DIS_COMPLEX=1` (`.x` is `re`, `.y` is
`im`): a pending result, one launch, at most one allocation (none when an exclusive pending operand
of the same type is reused in place), no sync, no upload. The kernels follow NumLean's definitions
operation by operation (`Mul`: `⟨a*c - b*d, a*d + b*c⟩`; `Inv`: `d = a*a + b*b; ⟨a/d, -b/d⟩`;
`Div`: `z * w⁻¹`; `Complex32.powNat`: `1`, `z`, `z * z`, `z * z * z` for `n ≤ 3`, above `npowBinRec`: `acc = 1; x = z;
per bit, LSB first: if set, acc = acc * x; x = x * x`).

Operations: `add sub mul div neg inv star`; `make` (two real scalars), `re`, `im`; the real action
`rsmul`; `algebraMap`; `npow` and `zpow`. The op codes `Op.*` must equal the `SCALAR_OP_*` of the
complex program.
-/

public section

namespace NumLean

namespace CLComplex32

-- The op codes of the complex program of `opencl/scalar.cl` (`SCALAR_OP_*`).
namespace Op

/-- `SCALAR_OP_ADD`. -/
def add : UInt32 := 0
/-- `SCALAR_OP_SUB`. -/
def sub : UInt32 := 1
/-- `SCALAR_OP_MUL`. -/
def mul : UInt32 := 2
/-- `SCALAR_OP_DIV`. -/
def div : UInt32 := 3
/-- `SCALAR_OP_NEG`. -/
def neg : UInt32 := 4
/-- `SCALAR_OP_INV`. -/
def inv : UInt32 := 5
/-- `SCALAR_OP_STAR`. -/
def star : UInt32 := 6
/-- `SCALAR_OP_RE` (complex to real). -/
def re : UInt32 := 0
/-- `SCALAR_OP_IM` (complex to real). -/
def im : UInt32 := 1

end Op

/-- Run-time query: the scalar is in the host state. Not visible to the logic. -/
@[extern "numleanopencl_scalar_is_host"]
unsafe opaque isHost (x : @& CLComplex32) : Bool

/-- Kernel `scalar_unop` (neg, inv, star): a pending result. -/
@[extern "numleanopencl_c32_unop"]
unsafe opaque devUnop (op : UInt32) (a : CLComplex32) : CLComplex32

/-- Kernel `scalar_binop` (add, sub, mul, div): a pending result. -/
@[extern "numleanopencl_c32_binop"]
unsafe opaque devBinop (op : UInt32) (a b : CLComplex32) : CLComplex32

/-- Kernel `scalar_c2r` (re, im): a pending real scalar. -/
@[extern "numleanopencl_c32_to_real"]
unsafe opaque devToReal (op : UInt32) (a : CLComplex32) : CLFloat32

/-- Kernel `scalar_rr2c`: `make`. -/
@[extern "numleanopencl_c32_make"]
unsafe opaque devMake (a b : CLFloat32) : CLComplex32

/-- Kernel `scalar_r2c`: `algebraMap`. -/
@[extern "numleanopencl_c32_of_real"]
unsafe opaque devOfReal (r : CLFloat32) : CLComplex32

/-- Kernel `scalar_rc2c`: the real action. -/
@[extern "numleanopencl_c32_rsmul"]
unsafe opaque devRsmul (r : CLFloat32) (z : CLComplex32) : CLComplex32

/-- Kernel `scalar_cpow`: `Complex32.powNat z n` (a count that is not a scalar `Nat` panics). -/
@[extern "numleanopencl_c32_npow"]
unsafe opaque devNpow (n : @& Nat) (z : CLComplex32) : CLComplex32

/-- Kernel `scalar_cpow` with the inverse for a negative exponent: `zpowRec` over `Complex32.powNat`. -/
@[extern "numleanopencl_c32_zpow"]
unsafe opaque devZpow (n : @& Int) (z : CLComplex32) : CLComplex32

@[inline] unsafe def binopImpl (op : UInt32) (f : Complex32 → Complex32 → Complex32)
    (a b : CLComplex32) : CLComplex32 :=
  if isHost a && isHost b then toDevice (f (toHost a) (toHost b)) else devBinop op a b

@[inline] unsafe def unopImpl (op : UInt32) (f : Complex32 → Complex32) (a : CLComplex32) :
    CLComplex32 :=
  if isHost a then toDevice (f (toHost a)) else devUnop op a

unsafe def addImpl (a b : CLComplex32) : CLComplex32 := binopImpl Op.add (· + ·) a b
unsafe def subImpl (a b : CLComplex32) : CLComplex32 := binopImpl Op.sub (· - ·) a b
unsafe def mulImpl (a b : CLComplex32) : CLComplex32 := binopImpl Op.mul (· * ·) a b
unsafe def divImpl (a b : CLComplex32) : CLComplex32 := binopImpl Op.div (· / ·) a b
unsafe def negImpl (a : CLComplex32) : CLComplex32 := unopImpl Op.neg (- ·) a
unsafe def invImpl (a : CLComplex32) : CLComplex32 := unopImpl Op.inv (·⁻¹) a
unsafe def starImpl (a : CLComplex32) : CLComplex32 := unopImpl Op.star (Star.star ·) a

/-- `a + b`. -/
@[implemented_by addImpl] def add (a b : CLComplex32) : CLComplex32 :=
  toDevice (toHost a + toHost b)

/-- `a - b`. -/
@[implemented_by subImpl] def sub (a b : CLComplex32) : CLComplex32 :=
  toDevice (toHost a - toHost b)

/-- `a * b`. -/
@[implemented_by mulImpl] def mul (a b : CLComplex32) : CLComplex32 :=
  toDevice (toHost a * toHost b)

/-- `a / b = a * b⁻¹`. -/
@[implemented_by divImpl] def div (a b : CLComplex32) : CLComplex32 :=
  toDevice (toHost a / toHost b)

/-- `-a`. -/
@[implemented_by negImpl] def neg (a : CLComplex32) : CLComplex32 :=
  toDevice (-toHost a)

/-- `a⁻¹`. -/
@[implemented_by invImpl] def inv (a : CLComplex32) : CLComplex32 :=
  toDevice (toHost a)⁻¹

/-- The complex conjugate. -/
@[implemented_by starImpl] def star (a : CLComplex32) : CLComplex32 :=
  toDevice (Star.star (toHost a))

unsafe def makeImpl (a b : CLFloat32) : CLComplex32 :=
  if CLFloat32.isHost a && CLFloat32.isHost b then
    toDevice ⟨CLFloat32.toHost a, CLFloat32.toHost b⟩
  else devMake a b

/-- `⟨a, b⟩` from two real scalars. -/
@[implemented_by makeImpl] def make (a b : CLFloat32) : CLComplex32 :=
  toDevice ⟨a.toHost, b.toHost⟩

unsafe def reImpl (z : CLComplex32) : CLFloat32 :=
  if isHost z then CLFloat32.toDevice (toHost z).re else devToReal Op.re z

/-- The real part. -/
@[implemented_by reImpl] def re (z : CLComplex32) : CLFloat32 :=
  CLFloat32.toDevice (toHost z).re

unsafe def imImpl (z : CLComplex32) : CLFloat32 :=
  if isHost z then CLFloat32.toDevice (toHost z).im else devToReal Op.im z

/-- The imaginary part. -/
@[implemented_by imImpl] def im (z : CLComplex32) : CLFloat32 :=
  CLFloat32.toDevice (toHost z).im

unsafe def rsmulImpl (r : CLFloat32) (z : CLComplex32) : CLComplex32 :=
  if CLFloat32.isHost r && isHost z then toDevice (CLFloat32.toHost r • toHost z)
  else devRsmul r z

/-- The real action `r • z = ⟨r * re z, r * im z⟩`. -/
@[implemented_by rsmulImpl] def rsmul (r : CLFloat32) (z : CLComplex32) : CLComplex32 :=
  toDevice (r.toHost • toHost z)

unsafe def algebraMapImpl (r : CLFloat32) : CLComplex32 :=
  if CLFloat32.isHost r then toDevice ⟨CLFloat32.toHost r, 0⟩ else devOfReal r

/-- The real scalar as a complex one, `⟨r, 0⟩`. -/
@[implemented_by algebraMapImpl] def algebraMap (r : CLFloat32) : CLComplex32 :=
  toDevice ⟨r.toHost, 0⟩

unsafe def npowImpl (n : Nat) (z : CLComplex32) : CLComplex32 :=
  if isHost z then toDevice (toHost z ^ n) else devNpow n z

/-- `z ^ n` as NumLean's `Complex32.powNat`: products for `n ≤ 3`, repeated squaring (`npowBinRec`) above. -/
@[implemented_by npowImpl] def npow (n : Nat) (z : CLComplex32) : CLComplex32 :=
  toDevice (toHost z ^ n)

unsafe def zpowImpl (n : Int) (z : CLComplex32) : CLComplex32 :=
  if isHost z then toDevice (toHost z ^ n) else devZpow n z

/-- `z ^ n` for an integer `n` as NumLean's: `zpowRec` over `Complex32.powNat`. -/
@[implemented_by zpowImpl] def zpow (n : Int) (z : CLComplex32) : CLComplex32 :=
  toDevice (toHost z ^ n)

instance : Add CLComplex32 := ⟨add⟩
instance : Sub CLComplex32 := ⟨sub⟩
instance : Mul CLComplex32 := ⟨mul⟩
instance : Div CLComplex32 := ⟨div⟩
instance : Neg CLComplex32 := ⟨neg⟩
instance : Inv CLComplex32 := ⟨inv⟩
instance : Star CLComplex32 := ⟨star⟩

@[simp] theorem toHost_add (a b : CLComplex32) : (a + b).toHost = a.toHost + b.toHost := by
  simp [HAdd.hAdd, Add.add, add]

@[simp] theorem toHost_sub (a b : CLComplex32) : (a - b).toHost = a.toHost - b.toHost := by
  simp [HSub.hSub, Sub.sub, sub]

@[simp] theorem toHost_mul (a b : CLComplex32) : (a * b).toHost = a.toHost * b.toHost := by
  simp [HMul.hMul, Mul.mul, mul]

@[simp] theorem toHost_div (a b : CLComplex32) : (a / b).toHost = a.toHost / b.toHost := by
  simp [HDiv.hDiv, Div.div, div]

@[simp] theorem toHost_neg (a : CLComplex32) : (-a).toHost = -a.toHost := by
  simp [Neg.neg, neg]

@[simp] theorem toHost_inv (a : CLComplex32) : (a⁻¹).toHost = (a.toHost)⁻¹ := by
  simp [Inv.inv, inv]

@[simp] theorem toHost_star (a : CLComplex32) : (Star.star a).toHost = Star.star a.toHost := by
  simp [Star.star, CLComplex32.star]

@[simp] theorem toHost_make (a b : CLFloat32) : (make a b).toHost = ⟨a.toHost, b.toHost⟩ := by
  simp [make]

@[simp] theorem toHost_re (z : CLComplex32) : (re z).toHost = z.toHost.re := by
  simp [re]

@[simp] theorem toHost_im (z : CLComplex32) : (im z).toHost = z.toHost.im := by
  simp [im]

@[simp] theorem toHost_rsmul (r : CLFloat32) (z : CLComplex32) :
    (rsmul r z).toHost = r.toHost • z.toHost := by
  simp [rsmul]

@[simp] theorem toHost_algebraMap (r : CLFloat32) :
    (algebraMap r).toHost = ⟨r.toHost, 0⟩ := by
  simp [algebraMap]

@[simp] theorem toHost_npow (n : Nat) (z : CLComplex32) : (npow n z).toHost = z.toHost ^ n := by
  simp [npow]

@[simp] theorem toHost_zpow (n : Int) (z : CLComplex32) : (zpow n z).toHost = z.toHost ^ n := by
  simp [zpow]

end CLComplex32

end NumLean
