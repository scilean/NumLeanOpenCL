/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Float32

/-!
# NumLean's scalar classes on `CLFloat32`

The instances the tensor algebra needs (`docs/design/device-scalars.md`): casts, `AddGroupOps`,
`GroupOps`, `FieldOps` (so `RingOps`), `Star`, `RNorm`, `RCOps CLFloat32 CLFloat32`, `ROps CLFloat32`, `Axpy` and the mixed `SMul Float32
CLFloat32`. They follow NumLean's instances for `Float32` (`NumLean/Data/Scalars/Float32/Algebra.lean`),
with the device ops of the earlier modules. No laws beyond the literal ones that `RCOps`/`ROps`
carry with default proofs (`by intros; rfl`); where a proof needs an op's body, which another module
does not see, it is `ext; simp` with the `toHost_*` lemmas.

* Casts and literals are host scalars: `toDevice` of the host cast, no counter.
* `nsmul`, `zsmul`, `nnqsmul`, `qsmul` and the mixed `•` have the logical body
  `toDevice (op … (toHost x))` and run as `mul` with the host scalar passed by value: a
  pending `x` costs one launch and no upload, a host `x` no launch.
* `npow`, `zpow` have the cases of NumLean's `Float32.powNat` and `Float32.powInt`: `1`, `x`, `x * x`, `x * x * x` for an
  exponent `0 ≤ n ≤ 3` (device products for a pending `x`: at most two launches, no sync), and above and for a
  negative exponent `pow` with the exponent as a float (`pow x (toDevice n.toFloat32)`): the host's `pow` unless
  `NUMLEAN_OPENCL_SCALAR_FN=device` (`Data/Scalar/Basic.lean`).
* `floorInt`, `cellIndex`, `isNaN`, `isFinite`, `isInf` are host data through `toHost`: they sync
  only for a pending scalar.
-/

public section

namespace NumLean


namespace CLFloat32

/-! ### Casts -/

instance : NatCast CLFloat32 := ⟨fun n => toDevice (Nat.cast n)⟩
instance : IntCast CLFloat32 := ⟨fun n => toDevice (Int.cast n)⟩
instance : NNRatCast CLFloat32 := ⟨fun q => toDevice (NNRat.cast q)⟩
instance : RatCast CLFloat32 := ⟨fun q => toDevice (Rat.cast q)⟩

@[simp] theorem toHost_natCast (n : Nat) : (Nat.cast n : CLFloat32).toHost = Nat.cast n := by
  show (toDevice _).toHost = _
  simp
@[simp] theorem toHost_intCast (n : Int) : (Int.cast n : CLFloat32).toHost = Int.cast n := by
  show (toDevice _).toHost = _
  simp
@[simp] theorem toHost_nnratCast (q : ℚ≥0) : (NNRat.cast q : CLFloat32).toHost = NNRat.cast q := by
  show (toDevice _).toHost = _
  simp
@[simp] theorem toHost_ratCast (q : ℚ) : (Rat.cast q : CLFloat32).toHost = Rat.cast q := by
  show (toDevice _).toHost = _
  simp

/-! ### Scalar multiples and powers with a host factor

The host scalar is passed to the kernel by value (rule 2). -/

/-- `n • x` with the host factor `n.toFloat32`: `mul` with the host scalar first. -/
def nsmulImpl (n : Nat) (x : CLFloat32) : CLFloat32 := mul (toDevice n.toFloat32) x

/-- `n • x`. -/
@[implemented_by nsmulImpl] def nsmul (n : Nat) (x : CLFloat32) : CLFloat32 :=
  toDevice (n • toHost x)

def zsmulImpl (n : Int) (x : CLFloat32) : CLFloat32 := mul (toDevice n.toFloat32) x

/-- `n • x` for an integer `n`. -/
@[implemented_by zsmulImpl] def zsmul (n : Int) (x : CLFloat32) : CLFloat32 :=
  toDevice (n • toHost x)

def nnqsmulImpl (q : ℚ≥0) (x : CLFloat32) : CLFloat32 := mul (toDevice (NNRat.cast q)) x

/-- `q • x` for `q : ℚ≥0`. -/
@[implemented_by nnqsmulImpl] def nnqsmul (q : ℚ≥0) (x : CLFloat32) : CLFloat32 :=
  toDevice ((NNRat.cast q : Float32) * toHost x)

def qsmulImpl (q : ℚ) (x : CLFloat32) : CLFloat32 := mul (toDevice (Rat.cast q)) x

/-- `q • x` for `q : ℚ`. -/
@[implemented_by qsmulImpl] def qsmul (q : ℚ) (x : CLFloat32) : CLFloat32 :=
  toDevice ((Rat.cast q : Float32) * toHost x)

/-- `x ^ n`, with the cases of NumLean's `Float32.powNat`: products for `n ≤ 3`, `pow` with the exponent `n.toFloat32`
above. -/
def npow (n : Nat) (x : CLFloat32) : CLFloat32 :=
  match n with
  | 0 => 1
  | 1 => x
  | 2 => x * x
  | 3 => x * x * x
  | n => pow x (toDevice n.toFloat32)

/-- `x ^ n` for an integer `n`, with the cases of NumLean's `Float32.powInt`: `npow` for `n ≥ 0`, `pow` with the
exponent `n.toFloat32` for `n < 0`. -/
def zpow (n : Int) (x : CLFloat32) : CLFloat32 :=
  match n with
  | .ofNat n => npow n x
  | .negSucc _ => pow x (toDevice n.toFloat32)

/-- The real action of a host `Float32` on a device scalar: `toDevice (a * toHost x)`, run as `mul`
with the host scalar `a` first. -/
def hsmulImpl (a : Float32) (x : CLFloat32) : CLFloat32 := mul (toDevice a) x

@[implemented_by hsmulImpl] def hsmul (a : Float32) (x : CLFloat32) : CLFloat32 :=
  toDevice (a * toHost x)

@[simp] theorem toHost_nsmul (n : Nat) (x : CLFloat32) : (nsmul n x).toHost = n • x.toHost := by
  simp [nsmul]
@[simp] theorem toHost_zsmul (n : Int) (x : CLFloat32) : (zsmul n x).toHost = n • x.toHost := by
  simp [zsmul]
@[simp] theorem toHost_nnqsmul (q : ℚ≥0) (x : CLFloat32) :
    (nnqsmul q x).toHost = (NNRat.cast q : Float32) * x.toHost := by
  simp [nnqsmul]
@[simp] theorem toHost_qsmul (q : ℚ) (x : CLFloat32) :
    (qsmul q x).toHost = (Rat.cast q : Float32) * x.toHost := by
  simp [qsmul]
@[simp] theorem toHost_npow (n : Nat) (x : CLFloat32) : (npow n x).toHost = x.toHost ^ n := by
  match n with
  | 0 => exact toHost_one
  | 1 => rfl
  | 2 => exact toHost_mul x x
  | 3 => exact (toHost_mul (x * x) x).trans (congrArg (· * x.toHost) (toHost_mul x x))
  | n + 4 =>
    simp only [npow, toHost_pow, toHost_toDevice]
    rfl
@[simp] theorem toHost_zpow (n : Int) (x : CLFloat32) : (zpow n x).toHost = x.toHost ^ n := by
  match n with
  | .ofNat n => exact toHost_npow n x
  | .negSucc n =>
    simp only [zpow, toHost_pow, toHost_toDevice]
    rfl
@[simp] theorem toHost_hsmul (a : Float32) (x : CLFloat32) :
    (hsmul a x).toHost = a * x.toHost := by
  simp [hsmul]

instance : SMul Float32 CLFloat32 := ⟨hsmul⟩

@[simp] theorem toHost_smul_host (a : Float32) (x : CLFloat32) :
    (a • x).toHost = a * x.toHost := toHost_hsmul a x

instance : NatPow CLFloat32 := ⟨fun x n => npow n x⟩
instance : Pow CLFloat32 Int := ⟨fun x n => zpow n x⟩

instance : AddGroupOps CLFloat32 where
  nsmul := nsmul
  zsmul := zsmul

instance : GroupOps CLFloat32 where
  npow := npow
  zpow := zpow

instance : FieldOps CLFloat32 where
  nnqsmul := nnqsmul
  qsmul := qsmul
  ofScientific m s e := toDevice (OfScientific.ofScientific m s e)

instance : Star CLFloat32 where
  star x := x

/-- `star` is the identity on both sides. -/
@[simp] theorem toHost_star (a : CLFloat32) : (Star.star a).toHost = Star.star a.toHost := rfl

instance : RNorm CLFloat32 CLFloat32 where
  rnormSq x := x ^ 2
  rnorm := abs

instance : RCOps CLFloat32 CLFloat32 where
  le x y := x ≤ y
  lt x y := x < y
  decLe := inferInstance
  decLt := inferInstance
  smul x y := x * y
  algebraMap x := x
  make re _ := re
  re x := x
  im _ := 0
  I := 0
  cexp := CLFloat32.exp
  csin := CLFloat32.sin
  ccos := CLFloat32.cos
  cpow := CLFloat32.pow
  clog := CLFloat32.log
  csqrt := CLFloat32.sqrt
  ctan := CLFloat32.tan
  csinh := CLFloat32.sinh
  ccosh := CLFloat32.cosh
  ctanh := CLFloat32.tanh
  cabs := CLFloat32.abs
  carg := CLFloat32.carg

/-- `⌊x⌋` as an integer: host data, syncs only for a pending scalar. -/
def floorInt (x : CLFloat32) : Int := NumLean.Float32.floorInt (toHost x)

/-- The clamped cell index: host data, syncs only for a pending scalar. -/
def cellIndex (x : CLFloat32) (n : Nat) : Fin (n + 1) := ROps.cellIndex (toHost x) n

/-- Classification: host data, syncs only for a pending scalar. -/
def isNaN (x : CLFloat32) : Bool := Float32.isNaN (toHost x)
def isFinite (x : CLFloat32) : Bool := Float32.isFinite (toHost x)
def isInf (x : CLFloat32) : Bool := Float32.isInf (toHost x)

/-- Fused multiply-add of scalars, `x * y + z` rounded once: computed on the host with `Float32.fma` and stored
again (syncs only for pending operands). A scalar is one value, so nothing is gained by a launch; fused
arithmetic on tensors is done by the kernels. -/
def fma (x y z : CLFloat32) : CLFloat32 := toDevice (Float32.fma (toHost x) (toHost y) (toHost z))

@[simp] theorem toHost_fma (x y z : CLFloat32) :
    (fma x y z).toHost = Float32.fma x.toHost y.toHost z.toHost := by
  simp [fma]

instance : ROps CLFloat32 where
  exp := CLFloat32.exp
  sin := CLFloat32.sin
  cos := CLFloat32.cos
  pow := CLFloat32.pow
  log := CLFloat32.log
  sqrt := CLFloat32.sqrt
  fma := CLFloat32.fma
  floor := CLFloat32.floor
  ceil := CLFloat32.ceil
  round := CLFloat32.round
  floorInt := CLFloat32.floorInt
  cellIndex := CLFloat32.cellIndex
  minSubnormal := toDevice (Float32.ofBits 1)
  acos := CLFloat32.acos
  asin := CLFloat32.asin
  atan := CLFloat32.atan
  atan2 := CLFloat32.atan2
  pi := toDevice 3.1415927
  tan := CLFloat32.tan
  sinh := CLFloat32.sinh
  cosh := CLFloat32.cosh
  tanh := CLFloat32.tanh
  asinh := CLFloat32.asinh
  acosh := CLFloat32.acosh
  atanh := CLFloat32.atanh
  exp2 := CLFloat32.exp2
  log2 := CLFloat32.log2
  log10 := CLFloat32.log10
  cbrt := CLFloat32.cbrt
  abs := CLFloat32.abs
  max := CLFloat32.max
  min := CLFloat32.min
  isNaN := CLFloat32.isNaN
  isFinite := CLFloat32.isFinite
  isInf := CLFloat32.isInf
  machinePrec := toDevice 1.1920929e-7

/-- Finiteness is the host value's (no sync in the logic; at run time `isFinite` reads the value). -/
theorem isFinite_toHost (x : CLFloat32) : ROps.IsFinite x ↔ ROps.IsFinite x.toHost := Iff.rfl

/-- `floorInt`, `cellIndex` and `isNaN` are the host value's. -/
theorem floorInt_toHost (x : CLFloat32) : ROps.floorInt x = ROps.floorInt x.toHost := by
  show CLFloat32.floorInt x = NumLean.Float32.floorInt x.toHost
  unfold CLFloat32.floorInt
  rfl

theorem cellIndex_toHost (x : CLFloat32) (n : Nat) : ROps.cellIndex x n = ROps.cellIndex x.toHost n := by
  show CLFloat32.cellIndex x n = _
  unfold CLFloat32.cellIndex
  rfl

theorem isNaN_toHost (x : CLFloat32) : ROps.isNaN x = ROps.isNaN x.toHost := by
  show CLFloat32.isNaN x = _
  unfold CLFloat32.isNaN
  rfl

theorem isInf_toHost (x : CLFloat32) : ROps.isInf x = ROps.isInf x.toHost := by
  show CLFloat32.isInf x = _
  unfold CLFloat32.isInf
  rfl

/-- The order is the host values'. -/
theorem le_iff_toHost (a b : CLFloat32) : a ≤ b ↔ a.toHost ≤ b.toHost := Iff.rfl

theorem lt_iff_toHost (a b : CLFloat32) : a < b ↔ a.toHost < b.toHost := Iff.rfl

/-- `π` is the host type's. -/
theorem toHost_pi : (ROps.pi : CLFloat32).toHost = (ROps.pi : Float32) := by
  show (toDevice _).toHost = _
  rw [toHost_toDevice]
  rfl

/-- The operations of `ROps` through `toHost`. -/
theorem toHost_ropsSqrt (a : CLFloat32) : (ROps.sqrt a).toHost = ROps.sqrt a.toHost := toHost_sqrt a

theorem toHost_ropsFma (a b c : CLFloat32) : (ROps.fma a b c).toHost = ROps.fma a.toHost b.toHost c.toHost :=
  toHost_fma a b c

theorem toHost_ropsAbs (a : CLFloat32) : (ROps.abs a).toHost = ROps.abs a.toHost := toHost_abs a

theorem toHost_ropsMax (a b : CLFloat32) : (ROps.max a b).toHost = ROps.max a.toHost b.toHost := toHost_max a b

theorem toHost_ropsMin (a b : CLFloat32) : (ROps.min a b).toHost = ROps.min a.toHost b.toHost := toHost_min a b

theorem toHost_ropsFloor (a : CLFloat32) : (ROps.floor a).toHost = ROps.floor a.toHost := toHost_floor a

theorem toHost_ropsCeil (a : CLFloat32) : (ROps.ceil a).toHost = ROps.ceil a.toHost := toHost_ceil a

theorem toHost_ropsRound (a : CLFloat32) : (ROps.round a).toHost = ROps.round a.toHost := toHost_round a

theorem star_eq (a : CLFloat32) : star a = a := rfl

/-- The machine precision is the host type's. -/
theorem toHost_machinePrec : (ROps.machinePrec : CLFloat32).toHost = (ROps.machinePrec : Float32) := by
  show (toDevice _).toHost = _
  rw [toHost_toDevice]
  rfl

/-- The smallest subnormal is the host type's. -/
theorem toHost_minSubnormal : (ROps.minSubnormal : CLFloat32).toHost = (ROps.minSubnormal : Float32) := by
  show (toDevice _).toHost = _
  rw [toHost_toDevice]
  rfl

/-- `a * x + y`: two device ops (no fused kernel for scalars). -/
instance : Axpy CLFloat32 CLFloat32 := Axpy.ofSMulAdd CLFloat32 CLFloat32

end CLFloat32

end NumLean
