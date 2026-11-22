module

public import NumLeanOpenCL.Data.Scalar.Complex32

/-!
# `CLComplex32`: the elementary functions with the dual dispatch

NumLean's `Complex32.abs`, `arg`, `log`, `exp`, `sqrt`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`
and `pow` (`NumLean/Data/Scalars/Complex32/Algebra.lean`) on device scalars, with the pattern of
`Scalar/Complex32.lean`: each is a `def` whose logical body is the host function on `toHost`,
`@[implemented_by]` an `unsafe` implementation that runs the body when every operand is a host
scalar and otherwise calls a kernel of the complex program of `opencl/scalar.cl` (one launch, a
pending result, no sync; evaluated on the device, owner 2026-10-22). `abs` and `arg` go through the
complex-to-real kernel `scalar_c2r`, the unary functions through `scalar_unop`, `pow` through
`scalar_binop`.

The kernels are a branch-by-branch port of NumLean's definitions (the `isInf`/`isNaN` cases and the
scaled hypot of `abs`, the branches of `tan`/`tanh`, the zero tests of `pow`, the left-to-right association of the
Lean terms) with the OpenCL built-ins in place of the host functions. **The functions that use the device's
elementary functions are the device's**: `log`, `exp`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `pow` and
`arg` have the logical bodies `devFn`, `devPow`, `devArg` (opaque constants with no law, run on the device for host
operands too), not NumLean's host functions, whose last bits are the host C library's (see `CLFn`,
`Data/Scalar/Basic.lean`). `abs` and `sqrt` use only correctly rounded operations, and are NumLean's. The op codes
`Op.*` must equal the `SCALAR_OP_*` of the complex program.
-/

public section

namespace NumLean

namespace CLComplex32

namespace Op

/-- `SCALAR_OP_EXP`. -/
def exp : UInt32 := 7
/-- `SCALAR_OP_LOG`. -/
def log : UInt32 := 8
/-- `SCALAR_OP_SQRT`. -/
def sqrt : UInt32 := 9
/-- `SCALAR_OP_SIN`. -/
def sin : UInt32 := 10
/-- `SCALAR_OP_COS`. -/
def cos : UInt32 := 11
/-- `SCALAR_OP_TAN`. -/
def tan : UInt32 := 12
/-- `SCALAR_OP_SINH`. -/
def sinh : UInt32 := 13
/-- `SCALAR_OP_COSH`. -/
def cosh : UInt32 := 14
/-- `SCALAR_OP_TANH`. -/
def tanh : UInt32 := 15
/-- `SCALAR_OP_POW`. -/
def pow : UInt32 := 16
/-- `SCALAR_OP_ABS` (complex to real). -/
def abs : UInt32 := 2
/-- `SCALAR_OP_ARG` (complex to real). -/
def arg : UInt32 := 3

end Op

@[inline] unsafe def toRealImpl (op : UInt32) (f : Complex32 → Float32) (z : CLComplex32) :
    CLFloat32 :=
  if isHost z then CLFloat32.toDevice (f (toHost z)) else devToReal op z

/-- Run-time body of `devFn`: the device computes `f z` (one launch and one sync). -/
unsafe def devFnImpl (f : CLCFn) (z : Complex32) : Complex32 := toHost (devUnop f.op (toDevice z))

/-- **The device's complex elementary function `f`** (`CLCFn`): logically an opaque constant with no law (the
device's formula with the device's built-ins), at run time the device (`devFnImpl`), for host operands too. -/
@[implemented_by devFnImpl] opaque devFn (f : CLCFn) (z : Complex32) : Complex32

/-- Run-time body of `devPow`: the device computes `z ^ w` (one launch and one sync). -/
unsafe def devPowImpl (z w : Complex32) : Complex32 := toHost (devBinop Op.pow (toDevice z) (toDevice w))

/-- **The device's complex power**: as `devFn`. -/
@[implemented_by devPowImpl] opaque devPow (z w : Complex32) : Complex32

/-- Run-time body of `devArg`: the device computes the argument (one launch and one sync). -/
unsafe def devArgImpl (z : Complex32) : Float32 := CLFloat32.toHost (devToReal Op.arg (toDevice z))

/-- **The device's argument of a complex number** (its `atan2`): as `devFn`. -/
@[implemented_by devArgImpl] opaque devArg (z : Complex32) : Float32

/-- Run-time body of `devApply`: one launch of the scalar kernel, for a host operand too (a pending result). -/
unsafe def devApplyImpl (f : CLCFn) (z : CLComplex32) : CLComplex32 := devUnop f.op z

/-- **The device's complex elementary function `f` on a device scalar**: logically `devFn f` of the value, at run
time one launch on the device (`devApplyImpl`: a pending result, no sync), whether the operand is host or pending. -/
@[implemented_by devApplyImpl] def devApply (f : CLCFn) (z : CLComplex32) : CLComplex32 :=
  toDevice (devFn f z.toHost)

unsafe def absImpl (z : CLComplex32) : CLFloat32 := toRealImpl Op.abs Complex32.abs z
unsafe def argImpl (z : CLComplex32) : CLFloat32 := devToReal Op.arg z
unsafe def sqrtImpl (z : CLComplex32) : CLComplex32 := unopImpl Op.sqrt Complex32.sqrt z
unsafe def powImpl (z w : CLComplex32) : CLComplex32 := devBinop Op.pow z w

/-- The modulus (NumLean's scaled hypot), a real scalar. -/
@[implemented_by absImpl] def abs (z : CLComplex32) : CLFloat32 :=
  CLFloat32.toDevice (Complex32.abs z.toHost)

/-- The principal argument `atan2 im re`, a real scalar. -/
@[implemented_by argImpl] def arg (z : CLComplex32) : CLFloat32 :=
  CLFloat32.toDevice (devArg z.toHost)

/-- The principal logarithm. -/
def log (z : CLComplex32) : CLComplex32 := devApply .log z

/-- The exponential. -/
def exp (z : CLComplex32) : CLComplex32 := devApply .exp z

/-- The principal square root (Kahan). -/
@[implemented_by sqrtImpl] def sqrt (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.sqrt z.toHost)

/-- The sine. -/
def sin (z : CLComplex32) : CLComplex32 := devApply .sin z

/-- The cosine. -/
def cos (z : CLComplex32) : CLComplex32 := devApply .cos z

/-- The tangent. -/
def tan (z : CLComplex32) : CLComplex32 := devApply .tan z

/-- The hyperbolic sine. -/
def sinh (z : CLComplex32) : CLComplex32 := devApply .sinh z

/-- The hyperbolic cosine. -/
def cosh (z : CLComplex32) : CLComplex32 := devApply .cosh z

/-- The hyperbolic tangent. -/
def tanh (z : CLComplex32) : CLComplex32 := devApply .tanh z

/-- `z ^ w = exp (w * log z)`, with `0 ^ w = if w = 0 then 1 else 0`. -/
@[implemented_by powImpl] def pow (z w : CLComplex32) : CLComplex32 :=
  toDevice (devPow z.toHost w.toHost)

@[simp] theorem toHost_abs (z : CLComplex32) : (abs z).toHost = Complex32.abs z.toHost := by
  simp [abs]

@[simp] theorem toHost_arg (z : CLComplex32) : (arg z).toHost = devArg z.toHost := by
  simp [arg]

@[simp] theorem toHost_log (z : CLComplex32) : (log z).toHost = devFn .log z.toHost := by
  simp [log, devApply]

@[simp] theorem toHost_exp (z : CLComplex32) : (exp z).toHost = devFn .exp z.toHost := by
  simp [exp, devApply]

@[simp] theorem toHost_sqrt (z : CLComplex32) : (sqrt z).toHost = Complex32.sqrt z.toHost := by
  simp [sqrt]

@[simp] theorem toHost_sin (z : CLComplex32) : (sin z).toHost = devFn .sin z.toHost := by
  simp [sin, devApply]

@[simp] theorem toHost_cos (z : CLComplex32) : (cos z).toHost = devFn .cos z.toHost := by
  simp [cos, devApply]

@[simp] theorem toHost_tan (z : CLComplex32) : (tan z).toHost = devFn .tan z.toHost := by
  simp [tan, devApply]

@[simp] theorem toHost_sinh (z : CLComplex32) : (sinh z).toHost = devFn .sinh z.toHost := by
  simp [sinh, devApply]

@[simp] theorem toHost_cosh (z : CLComplex32) : (cosh z).toHost = devFn .cosh z.toHost := by
  simp [cosh, devApply]

@[simp] theorem toHost_tanh (z : CLComplex32) : (tanh z).toHost = devFn .tanh z.toHost := by
  simp [tanh, devApply]

@[simp] theorem toHost_pow (z w : CLComplex32) :
    (pow z w).toHost = devPow z.toHost w.toHost := by
  simp [pow]

end CLComplex32

end NumLean
