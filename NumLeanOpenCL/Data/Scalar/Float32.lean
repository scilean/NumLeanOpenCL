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

end CLFloat32

end NumLean
