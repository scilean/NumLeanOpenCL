/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Complex32

/-!
# `CLComplex32`: the elementary functions with the dual dispatch

NumLean's `Complex32.abs`, `arg`, `log`, `exp`, `sqrt`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`
and `pow` (`NumLean/Data/Scalars/Complex32/Algebra.lean`) on device scalars, with the pattern of
`Scalar/Complex32.lean`: each is a `def` whose logical body is the host function on `toHost`,
`@[implemented_by]` an `unsafe` implementation which, when it computes on the device, calls a kernel of the complex
program of `opencl/scalar.cl` (one launch, a pending result, no sync): `abs` and `arg` through the complex-to-real
kernel `scalar_c2r`, the unary functions through `scalar_unop`, `pow` through `scalar_binop`.

The kernels are a branch-by-branch port of NumLean's definitions (the `isInf`/`isNaN` cases and the
scaled hypot of `abs`, the branches of `tan`/`tanh`, the zero tests of `pow`, the left-to-right association of the
Lean terms) with the OpenCL built-ins in place of the host functions. `abs` and `sqrt` use only correctly rounded
operations and have the dispatch of `+`. **The functions that use elementary functions** (`log`, `exp`, `sin`,
`cos`, `tan`, `sinh`, `cosh`, `tanh`, `pow`, `arg`) run by `fnImpl`: on the host with NumLean's `Complex32` functions,
their logical bodies, unless `NUMLEAN_OPENCL_SCALAR_FN=device`, in which case they run on the device with the
device's built-ins (`scalarFnOnDevice`, `Data/Scalar/Basic.lean`: there the last bits may differ from the logical
bodies). The op codes `Op.*` must equal the `SCALAR_OP_*` of the complex program.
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

/-- Run-time body of a complex elementary function (op code `op`), whose logical body is NumLean's host function
`f` of the value: by default `f` on the host (a pending operand is read back first, one blocking read); with
`NUMLEAN_OPENCL_SCALAR_FN=device` (`scalarFnOnDevice`) one launch of the scalar kernel, for a host operand too (a
pending result), whose bits may differ from the logical body in the last bit (trusted, known to be wrong in this
mode). -/
@[inline] unsafe def fnImpl (op : UInt32) (f : Complex32 → Complex32) (z : CLComplex32) : CLComplex32 :=
  if scalarFnOnDevice () then devUnop op z else toDevice (f (toHost z))

unsafe def absImpl (z : CLComplex32) : CLFloat32 := toRealImpl Op.abs Complex32.abs z
unsafe def argImpl (z : CLComplex32) : CLFloat32 :=
  if scalarFnOnDevice () then devToReal Op.arg z else CLFloat32.toDevice (Complex32.arg (toHost z))
unsafe def logImpl (z : CLComplex32) : CLComplex32 := fnImpl Op.log Complex32.log z
unsafe def expImpl (z : CLComplex32) : CLComplex32 := fnImpl Op.exp Complex32.exp z
unsafe def sqrtImpl (z : CLComplex32) : CLComplex32 := unopImpl Op.sqrt Complex32.sqrt z
unsafe def sinImpl (z : CLComplex32) : CLComplex32 := fnImpl Op.sin Complex32.sin z
unsafe def cosImpl (z : CLComplex32) : CLComplex32 := fnImpl Op.cos Complex32.cos z
unsafe def tanImpl (z : CLComplex32) : CLComplex32 := fnImpl Op.tan Complex32.tan z
unsafe def sinhImpl (z : CLComplex32) : CLComplex32 := fnImpl Op.sinh Complex32.sinh z
unsafe def coshImpl (z : CLComplex32) : CLComplex32 := fnImpl Op.cosh Complex32.cosh z
unsafe def tanhImpl (z : CLComplex32) : CLComplex32 := fnImpl Op.tanh Complex32.tanh z
unsafe def powImpl (z w : CLComplex32) : CLComplex32 :=
  if scalarFnOnDevice () then devBinop Op.pow z w else toDevice (Complex32.pow (toHost z) (toHost w))

/-- The modulus (NumLean's scaled hypot), a real scalar. -/
@[implemented_by absImpl] def abs (z : CLComplex32) : CLFloat32 :=
  CLFloat32.toDevice (Complex32.abs z.toHost)

/-- The principal argument `atan2 im re`, a real scalar. -/
@[implemented_by argImpl] def arg (z : CLComplex32) : CLFloat32 :=
  CLFloat32.toDevice (Complex32.arg z.toHost)

/-- The principal logarithm. -/
@[implemented_by logImpl] def log (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.log z.toHost)

/-- The exponential. -/
@[implemented_by expImpl] def exp (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.exp z.toHost)

/-- The principal square root (Kahan). -/
@[implemented_by sqrtImpl] def sqrt (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.sqrt z.toHost)

/-- The sine. -/
@[implemented_by sinImpl] def sin (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.sin z.toHost)

/-- The cosine. -/
@[implemented_by cosImpl] def cos (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.cos z.toHost)

/-- The tangent. -/
@[implemented_by tanImpl] def tan (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.tan z.toHost)

/-- The hyperbolic sine. -/
@[implemented_by sinhImpl] def sinh (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.sinh z.toHost)

/-- The hyperbolic cosine. -/
@[implemented_by coshImpl] def cosh (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.cosh z.toHost)

/-- The hyperbolic tangent. -/
@[implemented_by tanhImpl] def tanh (z : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.tanh z.toHost)

/-- `z ^ w = exp (w * log z)`, with `0 ^ w = if w = 0 then 1 else 0`. -/
@[implemented_by powImpl] def pow (z w : CLComplex32) : CLComplex32 :=
  toDevice (Complex32.pow z.toHost w.toHost)

@[simp] theorem toHost_abs (z : CLComplex32) : (abs z).toHost = Complex32.abs z.toHost := by
  simp [abs]

@[simp] theorem toHost_arg (z : CLComplex32) : (arg z).toHost = Complex32.arg z.toHost := by
  simp [arg]

@[simp] theorem toHost_log (z : CLComplex32) : (log z).toHost = Complex32.log z.toHost := by
  simp [log]

@[simp] theorem toHost_exp (z : CLComplex32) : (exp z).toHost = Complex32.exp z.toHost := by
  simp [exp]

@[simp] theorem toHost_sqrt (z : CLComplex32) : (sqrt z).toHost = Complex32.sqrt z.toHost := by
  simp [sqrt]

@[simp] theorem toHost_sin (z : CLComplex32) : (sin z).toHost = Complex32.sin z.toHost := by
  simp [sin]

@[simp] theorem toHost_cos (z : CLComplex32) : (cos z).toHost = Complex32.cos z.toHost := by
  simp [cos]

@[simp] theorem toHost_tan (z : CLComplex32) : (tan z).toHost = Complex32.tan z.toHost := by
  simp [tan]

@[simp] theorem toHost_sinh (z : CLComplex32) : (sinh z).toHost = Complex32.sinh z.toHost := by
  simp [sinh]

@[simp] theorem toHost_cosh (z : CLComplex32) : (cosh z).toHost = Complex32.cosh z.toHost := by
  simp [cosh]

@[simp] theorem toHost_tanh (z : CLComplex32) : (tanh z).toHost = Complex32.tanh z.toHost := by
  simp [tanh]

@[simp] theorem toHost_pow (z w : CLComplex32) :
    (pow z w).toHost = Complex32.pow z.toHost w.toHost := by
  simp [pow]

end CLComplex32

end NumLean
