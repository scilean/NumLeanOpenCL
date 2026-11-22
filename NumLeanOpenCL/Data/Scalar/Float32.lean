module

public import NumLeanOpenCL.Data.Scalar.Basic

/-!
# `CLFloat32`: `+ - * /` and negation with the dual dispatch

Every operation is a `def` whose logical body is the host operation on `toHost`, e.g.
`toDevice (toHost a + toHost b)`, and which is `@[implemented_by]` an `unsafe` implementation
(plan note, "Settled in Phase 2", (c)):

* all operands host (`isHost`): the implementation runs the logical body itself, i.e. Lean's
  compiled host operation: a host scalar, no kernel, no sync, nothing counted;
* otherwise one scalar kernel (`opencl/scalar.cl`, one work item): a pending result, with one
  launch and one allocation, no sync and no bytes up. A host operand is a kernel argument by value;
  a pending one is read from its buffer.

The dispatch is run-time only and invisible to the logic: the laws are about `toHost`. The op codes
`Op.*` must equal the `SCALAR_OP_*` constants of `opencl/scalar.cl`.

**The elementary functions are the device's** (`exp`, `log`, the trigonometric and hyperbolic functions and their
inverses, `exp2`, `log2`, `log10`, `cbrt`, `pow`, `atan2`): their last bit is not fixed by any standard, and a
device's differs from the host's C library (NumLeanNativeFalse `CLFloat32/exp`, …). Their logical body is the
device's own function, the opaque constant `devFn f` (`devFn₂ f`), not the host's, and they run on the device for
host operands too (`devUnop`: one launch, a pending result), so that the constant is one function. Nothing is
claimed of `devFn` beyond that it is a function; NumLean's error bounds of the elementary functions are a
hypothesis (`ElementaryFnAccuracy`), for the device scalars as for the host's.
-/

public section

namespace NumLean

namespace CLFloat32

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
unsafe opaque isHost (x : @& CLFloat32) : Bool

/-- The scalar kernel `scalar_unop` on one operand (owned): a pending result, one launch, one
allocation, no sync. -/
@[extern "numleanopencl_f32_unop"]
unsafe opaque devUnop (op : UInt32) (a : CLFloat32) : CLFloat32

/-- The scalar kernel `scalar_binop` on two operands (owned): a pending result, one launch, one
allocation, no sync. -/
@[extern "numleanopencl_f32_binop"]
unsafe opaque devBinop (op : UInt32) (a b : CLFloat32) : CLFloat32

/-- Binary operation: on the host if both operands are host scalars, else a kernel. -/
@[inline] unsafe def binopImpl (op : UInt32) (f : Float32 → Float32 → Float32) (a b : CLFloat32) :
    CLFloat32 :=
  if isHost a && isHost b then toDevice (f (toHost a) (toHost b)) else devBinop op a b

/-- Unary operation: on the host if the operand is a host scalar, else a kernel. -/
@[inline] unsafe def unopImpl (op : UInt32) (f : Float32 → Float32) (a : CLFloat32) : CLFloat32 :=
  if isHost a then toDevice (f (toHost a)) else devUnop op a

/-- Run-time body of `devFn`: the device computes `f x` (one launch and one sync). -/
unsafe def devFnImpl (f : CLFn) (x : Float32) : Float32 := toHost (devUnop f.op (toDevice x))

/-- **The device's elementary function `f`** (`CLFn`), as a function of floats: logically an opaque constant with
no law (a device's last bit is its own), at run time the device's built-in (`devFnImpl`). Every evaluation of it,
of a host operand too, runs on the device: the constant is one function. -/
@[implemented_by devFnImpl] opaque devFn (f : CLFn) (x : Float32) : Float32

/-- Run-time body of `devFn₂`: the device computes `f x y` (one launch and one sync). -/
unsafe def devFn₂Impl (f : CLFn₂) (x y : Float32) : Float32 := toHost (devBinop f.op (toDevice x) (toDevice y))

/-- **The device's binary elementary function `f`** (`pow`, `atan2`): as `devFn`. -/
@[implemented_by devFn₂Impl] opaque devFn₂ (f : CLFn₂) (x y : Float32) : Float32

/-- Run-time body of `devApply`: one launch of the scalar kernel, for a host operand too (a pending result). -/
unsafe def devApplyImpl (f : CLFn) (a : CLFloat32) : CLFloat32 := devUnop f.op a

/-- **The device's elementary function `f` on a device scalar** (`exp`, `log`, …): logically `devFn f` of the
value, at run time one launch on the device (`devApplyImpl`: a pending result, no sync), whether the operand is
host or pending. -/
@[implemented_by devApplyImpl] def devApply (f : CLFn) (a : CLFloat32) : CLFloat32 :=
  toDevice (devFn f (toHost a))

/-- Run-time body of `devApply₂`: one launch of the scalar kernel (a pending result). -/
unsafe def devApply₂Impl (f : CLFn₂) (a b : CLFloat32) : CLFloat32 := devBinop f.op a b

/-- **The device's binary elementary function `f` on device scalars** (`pow`, `atan2`): as `devApply`. -/
@[implemented_by devApply₂Impl] def devApply₂ (f : CLFn₂) (a b : CLFloat32) : CLFloat32 :=
  toDevice (devFn₂ f (toHost a) (toHost b))

unsafe def addImpl (a b : CLFloat32) : CLFloat32 := binopImpl Op.add (· + ·) a b
unsafe def subImpl (a b : CLFloat32) : CLFloat32 := binopImpl Op.sub (· - ·) a b
unsafe def mulImpl (a b : CLFloat32) : CLFloat32 := binopImpl Op.mul (· * ·) a b
unsafe def divImpl (a b : CLFloat32) : CLFloat32 := binopImpl Op.div (· / ·) a b
unsafe def negImpl (a : CLFloat32) : CLFloat32 := unopImpl Op.neg (- ·) a

/-- `a + b`. -/
@[implemented_by addImpl] def add (a b : CLFloat32) : CLFloat32 :=
  toDevice (toHost a + toHost b)

/-- `a - b`. -/
@[implemented_by subImpl] def sub (a b : CLFloat32) : CLFloat32 :=
  toDevice (toHost a - toHost b)

/-- `a * b`. -/
@[implemented_by mulImpl] def mul (a b : CLFloat32) : CLFloat32 :=
  toDevice (toHost a * toHost b)

/-- `a / b`. -/
@[implemented_by divImpl] def div (a b : CLFloat32) : CLFloat32 :=
  toDevice (toHost a / toHost b)

/-- `-a`. -/
@[implemented_by negImpl] def neg (a : CLFloat32) : CLFloat32 :=
  toDevice (-toHost a)

instance : Add CLFloat32 := ⟨add⟩
instance : Sub CLFloat32 := ⟨sub⟩
instance : Mul CLFloat32 := ⟨mul⟩
instance : Div CLFloat32 := ⟨div⟩
instance : Neg CLFloat32 := ⟨neg⟩

@[simp] theorem toHost_add (a b : CLFloat32) : (a + b).toHost = a.toHost + b.toHost := by
  simp [HAdd.hAdd, Add.add, add]

@[simp] theorem toHost_sub (a b : CLFloat32) : (a - b).toHost = a.toHost - b.toHost := by
  simp [HSub.hSub, Sub.sub, sub]

@[simp] theorem toHost_mul (a b : CLFloat32) : (a * b).toHost = a.toHost * b.toHost := by
  simp [HMul.hMul, Mul.mul, mul]

@[simp] theorem toHost_div (a b : CLFloat32) : (a / b).toHost = a.toHost / b.toHost := by
  simp [HDiv.hDiv, Div.div, div]

@[simp] theorem toHost_neg (a : CLFloat32) : (-a).toHost = -a.toHost := by
  simp [Neg.neg, neg]

/-! ### The remaining real operations

The same dispatch for the functions of `ROps Float32`/`RCOps Float32 Float32`: the logical body is
the host function those instances use; on a pending operand the device evaluates the OpenCL
built-in of the same name (no sync). Device accuracy is the OpenCL one (plan note, "Settled in
Phase 2", (f), (k)). -/

unsafe def absImpl (a : CLFloat32) : CLFloat32 := unopImpl Op.abs Float32.abs a

/-- |a|. -/
@[implemented_by absImpl] def abs (a : CLFloat32) : CLFloat32 :=
  toDevice (Float32.abs (toHost a))

@[simp] theorem toHost_abs (a : CLFloat32) : (abs a).toHost = Float32.abs a.toHost := by
  simp [abs]

unsafe def sqrtImpl (a : CLFloat32) : CLFloat32 := unopImpl Op.sqrt Float32.sqrt a

/-- `√a`. -/
@[implemented_by sqrtImpl] def sqrt (a : CLFloat32) : CLFloat32 :=
  toDevice (Float32.sqrt (toHost a))

@[simp] theorem toHost_sqrt (a : CLFloat32) : (sqrt a).toHost = Float32.sqrt a.toHost := by
  simp [sqrt]

/-- `exp a`. -/
def exp (a : CLFloat32) : CLFloat32 := devApply .exp a

@[simp] theorem toHost_exp (a : CLFloat32) : (exp a).toHost = devFn .exp a.toHost := by
  simp [exp, devApply]

/-- `log a`. -/
def log (a : CLFloat32) : CLFloat32 := devApply .log a

@[simp] theorem toHost_log (a : CLFloat32) : (log a).toHost = devFn .log a.toHost := by
  simp [log, devApply]

/-- `sin a`. -/
def sin (a : CLFloat32) : CLFloat32 := devApply .sin a

@[simp] theorem toHost_sin (a : CLFloat32) : (sin a).toHost = devFn .sin a.toHost := by
  simp [sin, devApply]

/-- `cos a`. -/
def cos (a : CLFloat32) : CLFloat32 := devApply .cos a

@[simp] theorem toHost_cos (a : CLFloat32) : (cos a).toHost = devFn .cos a.toHost := by
  simp [cos, devApply]

/-- `tan a`. -/
def tan (a : CLFloat32) : CLFloat32 := devApply .tan a

@[simp] theorem toHost_tan (a : CLFloat32) : (tan a).toHost = devFn .tan a.toHost := by
  simp [tan, devApply]

/-- `sinh a`. -/
def sinh (a : CLFloat32) : CLFloat32 := devApply .sinh a

@[simp] theorem toHost_sinh (a : CLFloat32) : (sinh a).toHost = devFn .sinh a.toHost := by
  simp [sinh, devApply]

/-- `cosh a`. -/
def cosh (a : CLFloat32) : CLFloat32 := devApply .cosh a

@[simp] theorem toHost_cosh (a : CLFloat32) : (cosh a).toHost = devFn .cosh a.toHost := by
  simp [cosh, devApply]

/-- `tanh a`. -/
def tanh (a : CLFloat32) : CLFloat32 := devApply .tanh a

@[simp] theorem toHost_tanh (a : CLFloat32) : (tanh a).toHost = devFn .tanh a.toHost := by
  simp [tanh, devApply]

/-- `asin a`. -/
def asin (a : CLFloat32) : CLFloat32 := devApply .asin a

@[simp] theorem toHost_asin (a : CLFloat32) : (asin a).toHost = devFn .asin a.toHost := by
  simp [asin, devApply]

/-- `acos a`. -/
def acos (a : CLFloat32) : CLFloat32 := devApply .acos a

@[simp] theorem toHost_acos (a : CLFloat32) : (acos a).toHost = devFn .acos a.toHost := by
  simp [acos, devApply]

/-- `atan a`. -/
def atan (a : CLFloat32) : CLFloat32 := devApply .atan a

@[simp] theorem toHost_atan (a : CLFloat32) : (atan a).toHost = devFn .atan a.toHost := by
  simp [atan, devApply]

/-- `asinh a`. -/
def asinh (a : CLFloat32) : CLFloat32 := devApply .asinh a

@[simp] theorem toHost_asinh (a : CLFloat32) : (asinh a).toHost = devFn .asinh a.toHost := by
  simp [asinh, devApply]

/-- `acosh a`. -/
def acosh (a : CLFloat32) : CLFloat32 := devApply .acosh a

@[simp] theorem toHost_acosh (a : CLFloat32) : (acosh a).toHost = devFn .acosh a.toHost := by
  simp [acosh, devApply]

/-- `atanh a`. -/
def atanh (a : CLFloat32) : CLFloat32 := devApply .atanh a

@[simp] theorem toHost_atanh (a : CLFloat32) : (atanh a).toHost = devFn .atanh a.toHost := by
  simp [atanh, devApply]

/-- `2 ^ a`. -/
def exp2 (a : CLFloat32) : CLFloat32 := devApply .exp2 a

@[simp] theorem toHost_exp2 (a : CLFloat32) : (exp2 a).toHost = devFn .exp2 a.toHost := by
  simp [exp2, devApply]

/-- `log₂ a`. -/
def log2 (a : CLFloat32) : CLFloat32 := devApply .log2 a

@[simp] theorem toHost_log2 (a : CLFloat32) : (log2 a).toHost = devFn .log2 a.toHost := by
  simp [log2, devApply]

/-- `log₁₀ a`. -/
def log10 (a : CLFloat32) : CLFloat32 := devApply .log10 a

@[simp] theorem toHost_log10 (a : CLFloat32) : (log10 a).toHost = devFn .log10 a.toHost := by
  simp [log10, devApply]

/-- `∛a`. -/
def cbrt (a : CLFloat32) : CLFloat32 := devApply .cbrt a

@[simp] theorem toHost_cbrt (a : CLFloat32) : (cbrt a).toHost = devFn .cbrt a.toHost := by
  simp [cbrt, devApply]

unsafe def floorImpl (a : CLFloat32) : CLFloat32 := unopImpl Op.floor NumLean.Float32.exactFloor a

/-- `⌊a⌋` as a float (exact; OpenCL `floor`). -/
@[implemented_by floorImpl] def floor (a : CLFloat32) : CLFloat32 :=
  toDevice (NumLean.Float32.exactFloor (toHost a))

@[simp] theorem toHost_floor (a : CLFloat32) : (floor a).toHost = NumLean.Float32.exactFloor a.toHost := by
  simp [floor]

unsafe def ceilImpl (a : CLFloat32) : CLFloat32 := unopImpl Op.ceil NumLean.Float32.exactCeil a

/-- `⌈a⌉` as a float (exact; OpenCL `ceil`). -/
@[implemented_by ceilImpl] def ceil (a : CLFloat32) : CLFloat32 :=
  toDevice (NumLean.Float32.exactCeil (toHost a))

@[simp] theorem toHost_ceil (a : CLFloat32) : (ceil a).toHost = NumLean.Float32.exactCeil a.toHost := by
  simp [ceil]

unsafe def roundImpl (a : CLFloat32) : CLFloat32 := unopImpl Op.round NumLean.Float32.exactRound a

/-- the nearest integer, halves away from zero (exact; OpenCL `round`). -/
@[implemented_by roundImpl] def round (a : CLFloat32) : CLFloat32 :=
  toDevice (NumLean.Float32.exactRound (toHost a))

@[simp] theorem toHost_round (a : CLFloat32) : (round a).toHost = NumLean.Float32.exactRound a.toHost := by
  simp [round]

unsafe def invImpl (a : CLFloat32) : CLFloat32 := unopImpl Op.inv (fun x : Float32 => x⁻¹) a

/-- `a⁻¹ = 1 / a`. -/
@[implemented_by invImpl] def inv (a : CLFloat32) : CLFloat32 :=
  toDevice ((fun x : Float32 => x⁻¹) (toHost a))

@[simp] theorem toHost_inv (a : CLFloat32) : (inv a).toHost = a.toHost⁻¹ := by
  simp [inv]

unsafe def cargImpl (a : CLFloat32) : CLFloat32 := unopImpl Op.carg (fun x : Float32 => RCOps.carg (R := Float32) x) a

/-- `RCOps.carg` of a real: `π` (bits `0x40490FDB`) on negatives, `0` otherwise, NaN propagates. -/
@[implemented_by cargImpl] def carg (a : CLFloat32) : CLFloat32 :=
  toDevice ((fun x : Float32 => RCOps.carg (R := Float32) x) (toHost a))

@[simp] theorem toHost_carg (a : CLFloat32) : (carg a).toHost = RCOps.carg (R := Float32) a.toHost := by
  simp [carg]

/-- `a ^ b`. -/
def pow (a b : CLFloat32) : CLFloat32 := devApply₂ .pow a b

@[simp] theorem toHost_pow (a b : CLFloat32) : (pow a b).toHost = devFn₂ .pow a.toHost b.toHost := by
  simp [pow, devApply₂]

/-- `atan2 a b` (`a` is `y`, `b` is `x`). -/
def atan2 (a b : CLFloat32) : CLFloat32 := devApply₂ .atan2 a b

@[simp] theorem toHost_atan2 (a b : CLFloat32) : (atan2 a b).toHost = devFn₂ .atan2 a.toHost b.toHost := by
  simp [atan2, devApply₂]

unsafe def maxImpl (a b : CLFloat32) : CLFloat32 := binopImpl Op.max (fun x y : Float32 => ROps.max x y) a b

/-- NaN-propagating `ROps.max` (not `fmax`: `max 1 NaN = NaN`). -/
@[implemented_by maxImpl] def max (a b : CLFloat32) : CLFloat32 :=
  toDevice ((fun x y : Float32 => ROps.max x y) (toHost a) (toHost b))

@[simp] theorem toHost_max (a b : CLFloat32) : (max a b).toHost = ROps.max a.toHost b.toHost := by
  simp [max]

unsafe def minImpl (a b : CLFloat32) : CLFloat32 := binopImpl Op.min (fun x y : Float32 => ROps.min x y) a b

/-- NaN-propagating `ROps.min` (not `fmin`). -/
@[implemented_by minImpl] def min (a b : CLFloat32) : CLFloat32 :=
  toDevice ((fun x y : Float32 => ROps.min x y) (toHost a) (toHost b))

@[simp] theorem toHost_min (a b : CLFloat32) : (min a b).toHost = ROps.min a.toHost b.toHost := by
  simp [min]

instance : Inv CLFloat32 := ⟨inv⟩

end CLFloat32

end NumLean
