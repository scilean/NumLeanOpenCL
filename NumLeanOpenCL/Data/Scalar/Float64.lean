/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Basic64

/-!
# `CLFloat64`: `+ - * /` and negation with the dual dispatch

Every operation is a `def` whose logical body is the host operation on `toHost`, e.g.
`toDevice (toHost a + toHost b)`, and which is `@[implemented_by]` an `unsafe` implementation
(`docs/design/device-scalars.md`, "Operations"):

* all operands host (`isHost`): the implementation runs the logical body itself, i.e. Lean's
  compiled host operation: a host scalar, no kernel, no sync, nothing counted;
* otherwise one scalar kernel (`opencl/scalar.cl`, one work item): a pending result, with one
  launch and one allocation, no sync and no bytes up. A host operand is a kernel argument by value;
  a pending one is read from its buffer.

The dispatch is run-time only and invisible to the logic: the laws are about `toHost`. The op codes
`Op.*` must equal the `SCALAR_OP_*` constants of `opencl/scalar.cl`.

**The elementary functions** (`exp`, `log`, the trigonometric and hyperbolic functions and their inverses,
`exp2`, `log2`, `log10`, `cbrt`, `pow`, `atan2`) have the host's function as their logical body,
`toDevice (Float.exp (toHost a))`, and run on the **host** by default (`fnImpl`): a pending operand is read back first
(one sync) and the result is a host scalar with the bits of `Float.exp`. With `NUMLEAN_OPENCL_SCALAR_FN=device` they
run on the device instead (one launch, a pending result, no sync), with the bits of the device's built-in, which may
differ from the logical body in the last bit (`scalarFnOnDevice`, `Data/Scalar/Basic.lean`). Either way the result
does not depend on where the operand lives. A device kernel that calls them (`Tensor.map`, …) always runs the
device's built-ins, whose bits may differ from these: a documented inconsistency (`scalarFnOnDevice`).
-/

public section

namespace NumLean

namespace CLFloat64

-- The op codes of `opencl/scalar.cl` (`SCALAR_OP_*`).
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

/-- `SCALAR_OP_ABS`. -/
def abs : UInt32 := 5

/-- `SCALAR_OP_SQRT`. -/
def sqrt : UInt32 := 6

/-- `SCALAR_OP_EXP`. -/
def exp : UInt32 := 7

/-- `SCALAR_OP_LOG`. -/
def log : UInt32 := 8

/-- `SCALAR_OP_SIN`. -/
def sin : UInt32 := 9

/-- `SCALAR_OP_COS`. -/
def cos : UInt32 := 10

/-- `SCALAR_OP_TAN`. -/
def tan : UInt32 := 11

/-- `SCALAR_OP_SINH`. -/
def sinh : UInt32 := 12

/-- `SCALAR_OP_COSH`. -/
def cosh : UInt32 := 13

/-- `SCALAR_OP_TANH`. -/
def tanh : UInt32 := 14

/-- `SCALAR_OP_ASIN`. -/
def asin : UInt32 := 15

/-- `SCALAR_OP_ACOS`. -/
def acos : UInt32 := 16

/-- `SCALAR_OP_ATAN`. -/
def atan : UInt32 := 17

/-- `SCALAR_OP_ASINH`. -/
def asinh : UInt32 := 18

/-- `SCALAR_OP_ACOSH`. -/
def acosh : UInt32 := 19

/-- `SCALAR_OP_ATANH`. -/
def atanh : UInt32 := 20

/-- `SCALAR_OP_EXP2`. -/
def exp2 : UInt32 := 21

/-- `SCALAR_OP_LOG2`. -/
def log2 : UInt32 := 22

/-- `SCALAR_OP_LOG10`. -/
def log10 : UInt32 := 23

/-- `SCALAR_OP_CBRT`. -/
def cbrt : UInt32 := 24

/-- `SCALAR_OP_FLOOR`. -/
def floor : UInt32 := 25

/-- `SCALAR_OP_CEIL`. -/
def ceil : UInt32 := 26

/-- `SCALAR_OP_ROUND`. -/
def round : UInt32 := 27

/-- `SCALAR_OP_INV`. -/
def inv : UInt32 := 28

/-- `SCALAR_OP_CARG`. -/
def carg : UInt32 := 29

/-- `SCALAR_OP_POW`. -/
def pow : UInt32 := 30

/-- `SCALAR_OP_ATAN2`. -/
def atan2 : UInt32 := 31

/-- `SCALAR_OP_MAX`. -/
def max : UInt32 := 32

/-- `SCALAR_OP_MIN`. -/
def min : UInt32 := 33

end Op

/-- Run-time query: the scalar is in the host state (a `ByteArray`), not a pending device result.
Not visible to the logic. -/
@[extern "numleanopencl_scalar_is_host"]
unsafe opaque isHost (x : @& CLFloat64) : Bool

/-- The scalar kernel `scalar_unop` on one operand (owned): a pending result, one launch, one
allocation, no sync. -/
@[extern "numleanopencl_f64_unop"]
unsafe opaque devUnop (op : UInt32) (a : CLFloat64) : CLFloat64

/-- The scalar kernel `scalar_binop` on two operands (owned): a pending result, one launch, one
allocation, no sync. -/
@[extern "numleanopencl_f64_binop"]
unsafe opaque devBinop (op : UInt32) (a b : CLFloat64) : CLFloat64

/-- Binary operation: on the host if both operands are host scalars, else a kernel. -/
@[inline] unsafe def binopImpl (op : UInt32) (f : Float64 → Float64 → Float64) (a b : CLFloat64) :
    CLFloat64 :=
  if isHost a && isHost b then toDevice (f (toHost a) (toHost b)) else devBinop op a b

/-- Unary operation: on the host if the operand is a host scalar, else a kernel. -/
@[inline] unsafe def unopImpl (op : UInt32) (f : Float64 → Float64) (a : CLFloat64) : CLFloat64 :=
  if isHost a then toDevice (f (toHost a)) else devUnop op a

/-- Run-time body of an elementary function (`exp`, `log`, …, the op code `op`), whose logical body is the host's
function `f` of the value, `toDevice (f (toHost a))`:

* by default, that body: `f` (the host's C library) on the host value, a host scalar; a pending operand is read
  back first (one blocking read). No launch.
* with `NUMLEAN_OPENCL_SCALAR_FN=device` (`scalarFnOnDevice`): one launch of the scalar kernel, for a host operand
  too (a pending result, no sync), with the device's built-in. Trusted in this mode, and known to differ from the
  logical body in the last bit on some operands (`scalarFnOnDevice`). -/
@[inline] unsafe def fnImpl (op : UInt32) (f : Float64 → Float64) (a : CLFloat64) : CLFloat64 :=
  if scalarFnOnDevice () then devUnop op a else toDevice (f (toHost a))

/-- Run-time body of a binary elementary function (`pow`, `atan2`): as `fnImpl`. -/
@[inline] unsafe def fn₂Impl (op : UInt32) (f : Float64 → Float64 → Float64) (a b : CLFloat64) : CLFloat64 :=
  if scalarFnOnDevice () then devBinop op a b else toDevice (f (toHost a) (toHost b))

unsafe def addImpl (a b : CLFloat64) : CLFloat64 := binopImpl Op.add (· + ·) a b
unsafe def subImpl (a b : CLFloat64) : CLFloat64 := binopImpl Op.sub (· - ·) a b
unsafe def mulImpl (a b : CLFloat64) : CLFloat64 := binopImpl Op.mul (· * ·) a b
unsafe def divImpl (a b : CLFloat64) : CLFloat64 := binopImpl Op.div (· / ·) a b
unsafe def negImpl (a : CLFloat64) : CLFloat64 := unopImpl Op.neg (- ·) a

/-- `a + b`. -/
@[implemented_by addImpl] def add (a b : CLFloat64) : CLFloat64 :=
  toDevice (toHost a + toHost b)

/-- `a - b`. -/
@[implemented_by subImpl] def sub (a b : CLFloat64) : CLFloat64 :=
  toDevice (toHost a - toHost b)

/-- `a * b`. -/
@[implemented_by mulImpl] def mul (a b : CLFloat64) : CLFloat64 :=
  toDevice (toHost a * toHost b)

/-- `a / b`. -/
@[implemented_by divImpl] def div (a b : CLFloat64) : CLFloat64 :=
  toDevice (toHost a / toHost b)

/-- `-a`. -/
@[implemented_by negImpl] def neg (a : CLFloat64) : CLFloat64 :=
  toDevice (-toHost a)

instance : Add CLFloat64 := ⟨add⟩
instance : Sub CLFloat64 := ⟨sub⟩
instance : Mul CLFloat64 := ⟨mul⟩
instance : Div CLFloat64 := ⟨div⟩
instance : Neg CLFloat64 := ⟨neg⟩

@[simp] theorem toHost_add (a b : CLFloat64) : (a + b).toHost = a.toHost + b.toHost := by
  simp [HAdd.hAdd, Add.add, add]

@[simp] theorem toHost_sub (a b : CLFloat64) : (a - b).toHost = a.toHost - b.toHost := by
  simp [HSub.hSub, Sub.sub, sub]

@[simp] theorem toHost_mul (a b : CLFloat64) : (a * b).toHost = a.toHost * b.toHost := by
  simp [HMul.hMul, Mul.mul, mul]

@[simp] theorem toHost_div (a b : CLFloat64) : (a / b).toHost = a.toHost / b.toHost := by
  simp [HDiv.hDiv, Div.div, div]

@[simp] theorem toHost_neg (a : CLFloat64) : (-a).toHost = -a.toHost := by
  simp [Neg.neg, neg]

/-! ### The remaining real operations

The functions of `ROps Float64`/`RCOps Float64 Float64`, whose logical body is the host function those instances
use. The exact ones (`abs`, `sqrt`, `floor`, `ceil`, `round`, `inv`, `carg`, `max`, `min`: correctly rounded or
exact on the host and on the device) have the dispatch of `+`: on a pending operand the device evaluates the OpenCL
built-in of the same name (no sync). The elementary functions run by `fnImpl` (on the host unless
`NUMLEAN_OPENCL_SCALAR_FN=device`). -/

unsafe def absImpl (a : CLFloat64) : CLFloat64 := unopImpl Op.abs Float.abs a

/-- |a|. -/
@[implemented_by absImpl] def abs (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.abs (toHost a))

@[simp] theorem toHost_abs (a : CLFloat64) : (abs a).toHost = Float.abs a.toHost := by
  simp [abs]

unsafe def sqrtImpl (a : CLFloat64) : CLFloat64 := unopImpl Op.sqrt Float.sqrt a

/-- `√a`. -/
@[implemented_by sqrtImpl] def sqrt (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.sqrt (toHost a))

@[simp] theorem toHost_sqrt (a : CLFloat64) : (sqrt a).toHost = Float.sqrt a.toHost := by
  simp [sqrt]

unsafe def expImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.exp Float.exp a

/-- `exp a`. -/
@[implemented_by expImpl] def exp (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.exp (toHost a))

@[simp] theorem toHost_exp (a : CLFloat64) : (exp a).toHost = Float.exp a.toHost := by
  simp [exp]

unsafe def logImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.log Float.log a

/-- `log a`. -/
@[implemented_by logImpl] def log (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.log (toHost a))

@[simp] theorem toHost_log (a : CLFloat64) : (log a).toHost = Float.log a.toHost := by
  simp [log]

unsafe def sinImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.sin Float.sin a

/-- `sin a`. -/
@[implemented_by sinImpl] def sin (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.sin (toHost a))

@[simp] theorem toHost_sin (a : CLFloat64) : (sin a).toHost = Float.sin a.toHost := by
  simp [sin]

unsafe def cosImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.cos Float.cos a

/-- `cos a`. -/
@[implemented_by cosImpl] def cos (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.cos (toHost a))

@[simp] theorem toHost_cos (a : CLFloat64) : (cos a).toHost = Float.cos a.toHost := by
  simp [cos]

unsafe def tanImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.tan Float.tan a

/-- `tan a`. -/
@[implemented_by tanImpl] def tan (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.tan (toHost a))

@[simp] theorem toHost_tan (a : CLFloat64) : (tan a).toHost = Float.tan a.toHost := by
  simp [tan]

unsafe def sinhImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.sinh Float.sinh a

/-- `sinh a`. -/
@[implemented_by sinhImpl] def sinh (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.sinh (toHost a))

@[simp] theorem toHost_sinh (a : CLFloat64) : (sinh a).toHost = Float.sinh a.toHost := by
  simp [sinh]

unsafe def coshImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.cosh Float.cosh a

/-- `cosh a`. -/
@[implemented_by coshImpl] def cosh (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.cosh (toHost a))

@[simp] theorem toHost_cosh (a : CLFloat64) : (cosh a).toHost = Float.cosh a.toHost := by
  simp [cosh]

unsafe def tanhImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.tanh Float.tanh a

/-- `tanh a`. -/
@[implemented_by tanhImpl] def tanh (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.tanh (toHost a))

@[simp] theorem toHost_tanh (a : CLFloat64) : (tanh a).toHost = Float.tanh a.toHost := by
  simp [tanh]

unsafe def asinImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.asin Float.asin a

/-- `asin a`. -/
@[implemented_by asinImpl] def asin (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.asin (toHost a))

@[simp] theorem toHost_asin (a : CLFloat64) : (asin a).toHost = Float.asin a.toHost := by
  simp [asin]

unsafe def acosImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.acos Float.acos a

/-- `acos a`. -/
@[implemented_by acosImpl] def acos (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.acos (toHost a))

@[simp] theorem toHost_acos (a : CLFloat64) : (acos a).toHost = Float.acos a.toHost := by
  simp [acos]

unsafe def atanImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.atan Float.atan a

/-- `atan a`. -/
@[implemented_by atanImpl] def atan (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.atan (toHost a))

@[simp] theorem toHost_atan (a : CLFloat64) : (atan a).toHost = Float.atan a.toHost := by
  simp [atan]

unsafe def asinhImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.asinh Float.asinh a

/-- `asinh a`. -/
@[implemented_by asinhImpl] def asinh (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.asinh (toHost a))

@[simp] theorem toHost_asinh (a : CLFloat64) : (asinh a).toHost = Float.asinh a.toHost := by
  simp [asinh]

unsafe def acoshImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.acosh Float.acosh a

/-- `acosh a`. -/
@[implemented_by acoshImpl] def acosh (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.acosh (toHost a))

@[simp] theorem toHost_acosh (a : CLFloat64) : (acosh a).toHost = Float.acosh a.toHost := by
  simp [acosh]

unsafe def atanhImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.atanh Float.atanh a

/-- `atanh a`. -/
@[implemented_by atanhImpl] def atanh (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.atanh (toHost a))

@[simp] theorem toHost_atanh (a : CLFloat64) : (atanh a).toHost = Float.atanh a.toHost := by
  simp [atanh]

unsafe def exp2Impl (a : CLFloat64) : CLFloat64 := fnImpl Op.exp2 Float.exp2 a

/-- `2 ^ a`. -/
@[implemented_by exp2Impl] def exp2 (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.exp2 (toHost a))

@[simp] theorem toHost_exp2 (a : CLFloat64) : (exp2 a).toHost = Float.exp2 a.toHost := by
  simp [exp2]

unsafe def log2Impl (a : CLFloat64) : CLFloat64 := fnImpl Op.log2 Float.log2 a

/-- `log₂ a`. -/
@[implemented_by log2Impl] def log2 (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.log2 (toHost a))

@[simp] theorem toHost_log2 (a : CLFloat64) : (log2 a).toHost = Float.log2 a.toHost := by
  simp [log2]

unsafe def log10Impl (a : CLFloat64) : CLFloat64 := fnImpl Op.log10 Float.log10 a

/-- `log₁₀ a`. -/
@[implemented_by log10Impl] def log10 (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.log10 (toHost a))

@[simp] theorem toHost_log10 (a : CLFloat64) : (log10 a).toHost = Float.log10 a.toHost := by
  simp [log10]

unsafe def cbrtImpl (a : CLFloat64) : CLFloat64 := fnImpl Op.cbrt Float.cbrt a

/-- `∛a`. -/
@[implemented_by cbrtImpl] def cbrt (a : CLFloat64) : CLFloat64 :=
  toDevice (Float.cbrt (toHost a))

@[simp] theorem toHost_cbrt (a : CLFloat64) : (cbrt a).toHost = Float.cbrt a.toHost := by
  simp [cbrt]

unsafe def floorImpl (a : CLFloat64) : CLFloat64 := unopImpl Op.floor NumLean.Float64.exactFloor a

/-- `⌊a⌋` as a float (exact; OpenCL `floor`). -/
@[implemented_by floorImpl] def floor (a : CLFloat64) : CLFloat64 :=
  toDevice (NumLean.Float64.exactFloor (toHost a))

@[simp] theorem toHost_floor (a : CLFloat64) : (floor a).toHost = NumLean.Float64.exactFloor a.toHost := by
  simp [floor]

unsafe def ceilImpl (a : CLFloat64) : CLFloat64 := unopImpl Op.ceil NumLean.Float64.exactCeil a

/-- `⌈a⌉` as a float (exact; OpenCL `ceil`). -/
@[implemented_by ceilImpl] def ceil (a : CLFloat64) : CLFloat64 :=
  toDevice (NumLean.Float64.exactCeil (toHost a))

@[simp] theorem toHost_ceil (a : CLFloat64) : (ceil a).toHost = NumLean.Float64.exactCeil a.toHost := by
  simp [ceil]

unsafe def roundImpl (a : CLFloat64) : CLFloat64 := unopImpl Op.round NumLean.Float64.exactRound a

/-- the nearest integer, halves away from zero (exact; OpenCL `round`). -/
@[implemented_by roundImpl] def round (a : CLFloat64) : CLFloat64 :=
  toDevice (NumLean.Float64.exactRound (toHost a))

@[simp] theorem toHost_round (a : CLFloat64) : (round a).toHost = NumLean.Float64.exactRound a.toHost := by
  simp [round]

unsafe def invImpl (a : CLFloat64) : CLFloat64 := unopImpl Op.inv (fun x : Float64 => x⁻¹) a

/-- `a⁻¹ = 1 / a`. -/
@[implemented_by invImpl] def inv (a : CLFloat64) : CLFloat64 :=
  toDevice ((fun x : Float64 => x⁻¹) (toHost a))

@[simp] theorem toHost_inv (a : CLFloat64) : (inv a).toHost = a.toHost⁻¹ := by
  simp [inv]

unsafe def cargImpl (a : CLFloat64) : CLFloat64 := unopImpl Op.carg (fun x : Float64 => RCOps.carg (R := Float64) x) a

/-- `RCOps.carg` of a real: `π` (bits `0x400921FB54442D18`) on negatives, `0` otherwise, NaN propagates. -/
@[implemented_by cargImpl] def carg (a : CLFloat64) : CLFloat64 :=
  toDevice ((fun x : Float64 => RCOps.carg (R := Float64) x) (toHost a))

@[simp] theorem toHost_carg (a : CLFloat64) : (carg a).toHost = RCOps.carg (R := Float64) a.toHost := by
  simp [carg]

unsafe def powImpl (a b : CLFloat64) : CLFloat64 := fn₂Impl Op.pow Float.pow a b

/-- `a ^ b`. -/
@[implemented_by powImpl] def pow (a b : CLFloat64) : CLFloat64 :=
  toDevice (Float.pow (toHost a) (toHost b))

@[simp] theorem toHost_pow (a b : CLFloat64) : (pow a b).toHost = Float.pow a.toHost b.toHost := by
  simp [pow]

unsafe def atan2Impl (a b : CLFloat64) : CLFloat64 := fn₂Impl Op.atan2 Float.atan2 a b

/-- `atan2 a b` (`a` is `y`, `b` is `x`). -/
@[implemented_by atan2Impl] def atan2 (a b : CLFloat64) : CLFloat64 :=
  toDevice (Float.atan2 (toHost a) (toHost b))

@[simp] theorem toHost_atan2 (a b : CLFloat64) : (atan2 a b).toHost = Float.atan2 a.toHost b.toHost := by
  simp [atan2]

unsafe def maxImpl (a b : CLFloat64) : CLFloat64 := binopImpl Op.max (fun x y : Float64 => ROps.max x y) a b

/-- NaN-propagating `ROps.max` (not `fmax`: `max 1 NaN = NaN`). -/
@[implemented_by maxImpl] def max (a b : CLFloat64) : CLFloat64 :=
  toDevice ((fun x y : Float64 => ROps.max x y) (toHost a) (toHost b))

@[simp] theorem toHost_max (a b : CLFloat64) : (max a b).toHost = ROps.max a.toHost b.toHost := by
  simp [max]

unsafe def minImpl (a b : CLFloat64) : CLFloat64 := binopImpl Op.min (fun x y : Float64 => ROps.min x y) a b

/-- NaN-propagating `ROps.min` (not `fmin`). -/
@[implemented_by minImpl] def min (a b : CLFloat64) : CLFloat64 :=
  toDevice ((fun x y : Float64 => ROps.min x y) (toHost a) (toHost b))

@[simp] theorem toHost_min (a b : CLFloat64) : (min a b).toHost = ROps.min a.toHost b.toHost := by
  simp [min]

instance : Inv CLFloat64 := ⟨inv⟩

end CLFloat64

end NumLean
