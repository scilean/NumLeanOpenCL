/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Float64

/-!
# NumLean's scalar classes on `CLFloat64`

The instances the tensor algebra needs (`docs/design/device-scalars.md`): casts, `AddGroupOps`,
`GroupOps`, `FieldOps` (so `RingOps`), `Star`, `RNorm`, `RCOps CLFloat64 CLFloat64`, `ROps CLFloat64`, `Axpy` and the mixed `SMul Float64
CLFloat64`. They follow NumLean's instances for `Float64` (`NumLean/Data/Scalars/Float64/Algebra.lean`),
with the device ops of the earlier modules. No laws beyond the literal ones that `RCOps`/`ROps`
carry with default proofs (`by intros; rfl`); where a proof needs an op's body, which another module
does not see, it is `ext; simp` with the `toHost_*` lemmas.

* Casts and literals are host scalars: `toDevice` of the host cast, no counter.
* `nsmul`, `zsmul`, `nnqsmul`, `qsmul` and the mixed `•` have the logical body
  `toDevice (op … (toHost x))` and run as `mul` with the host scalar passed by value: a
  pending `x` costs one launch and no upload, a host `x` no launch.
* `npow`, `zpow` have the cases of NumLean's `Float64.powNat` and `Float64.powInt`: `1`, `x`, `x * x`, `x * x * x` for an
  exponent `0 ≤ n ≤ 3` (device products for a pending `x`: at most two launches, no sync), and above and for a
  negative exponent `pow` with the exponent as a float (`pow x (toDevice n.toFloat)`): the host's `pow` unless
  `NUMLEAN_OPENCL_SCALAR_FN=device` (`Data/Scalar/Basic.lean`).
* `floorInt`, `cellIndex`, `isNaN`, `isFinite`, `isInf` are host data through `toHost`: they sync
  only for a pending scalar.
-/

public section

namespace NumLean


namespace CLFloat64

/-! ### Casts -/

instance : NatCast CLFloat64 := ⟨fun n => toDevice (Nat.cast n)⟩
instance : IntCast CLFloat64 := ⟨fun n => toDevice (Int.cast n)⟩
instance : NNRatCast CLFloat64 := ⟨fun q => toDevice (NNRat.cast q)⟩
instance : RatCast CLFloat64 := ⟨fun q => toDevice (Rat.cast q)⟩

@[simp] theorem toHost_natCast (n : Nat) : (Nat.cast n : CLFloat64).toHost = Nat.cast n := by
  show (toDevice _).toHost = _
  simp
@[simp] theorem toHost_intCast (n : Int) : (Int.cast n : CLFloat64).toHost = Int.cast n := by
  show (toDevice _).toHost = _
  simp
@[simp] theorem toHost_nnratCast (q : ℚ≥0) : (NNRat.cast q : CLFloat64).toHost = NNRat.cast q := by
  show (toDevice _).toHost = _
  simp
@[simp] theorem toHost_ratCast (q : ℚ) : (Rat.cast q : CLFloat64).toHost = Rat.cast q := by
  show (toDevice _).toHost = _
  simp

/-! ### Scalar multiples and powers with a host factor

The host scalar is passed to the kernel by value (rule 2). -/

/-- `n • x` with the host factor `n.toFloat`: `mul` with the host scalar first. -/
def nsmulImpl (n : Nat) (x : CLFloat64) : CLFloat64 := mul (toDevice n.toFloat) x

/-- `n • x`. -/
@[implemented_by nsmulImpl] def nsmul (n : Nat) (x : CLFloat64) : CLFloat64 :=
  toDevice (n • toHost x)

def zsmulImpl (n : Int) (x : CLFloat64) : CLFloat64 := mul (toDevice n.toFloat) x

/-- `n • x` for an integer `n`. -/
@[implemented_by zsmulImpl] def zsmul (n : Int) (x : CLFloat64) : CLFloat64 :=
  toDevice (n • toHost x)

def nnqsmulImpl (q : ℚ≥0) (x : CLFloat64) : CLFloat64 := mul (toDevice (NNRat.cast q)) x

/-- `q • x` for `q : ℚ≥0`. -/
@[implemented_by nnqsmulImpl] def nnqsmul (q : ℚ≥0) (x : CLFloat64) : CLFloat64 :=
  toDevice ((NNRat.cast q : Float64) * toHost x)

def qsmulImpl (q : ℚ) (x : CLFloat64) : CLFloat64 := mul (toDevice (Rat.cast q)) x

/-- `q • x` for `q : ℚ`. -/
@[implemented_by qsmulImpl] def qsmul (q : ℚ) (x : CLFloat64) : CLFloat64 :=
  toDevice ((Rat.cast q : Float64) * toHost x)

/-- `x ^ n`, with the cases of NumLean's `Float64.powNat`: products for `n ≤ 3`, `pow` with the exponent `n.toFloat`
above. -/
def npow (n : Nat) (x : CLFloat64) : CLFloat64 :=
  match n with
  | 0 => 1
  | 1 => x
  | 2 => x * x
  | 3 => x * x * x
  | n => pow x (toDevice n.toFloat)

/-- `x ^ n` for an integer `n`, with the cases of NumLean's `Float64.powInt`: `npow` for `n ≥ 0`, `pow` with the
exponent `n.toFloat` for `n < 0`. -/
def zpow (n : Int) (x : CLFloat64) : CLFloat64 :=
  match n with
  | .ofNat n => npow n x
  | .negSucc _ => pow x (toDevice n.toFloat)

/-- The real action of a host `Float64` on a device scalar: `toDevice (a * toHost x)`, run as `mul`
with the host scalar `a` first. -/
def hsmulImpl (a : Float64) (x : CLFloat64) : CLFloat64 := mul (toDevice a) x

@[implemented_by hsmulImpl] def hsmul (a : Float64) (x : CLFloat64) : CLFloat64 :=
  toDevice (a * toHost x)

@[simp] theorem toHost_nsmul (n : Nat) (x : CLFloat64) : (nsmul n x).toHost = n • x.toHost := by
  simp [nsmul]
@[simp] theorem toHost_zsmul (n : Int) (x : CLFloat64) : (zsmul n x).toHost = n • x.toHost := by
  simp [zsmul]
@[simp] theorem toHost_nnqsmul (q : ℚ≥0) (x : CLFloat64) :
    (nnqsmul q x).toHost = (NNRat.cast q : Float64) * x.toHost := by
  simp [nnqsmul]
@[simp] theorem toHost_qsmul (q : ℚ) (x : CLFloat64) :
    (qsmul q x).toHost = (Rat.cast q : Float64) * x.toHost := by
  simp [qsmul]
@[simp] theorem toHost_npow (n : Nat) (x : CLFloat64) : (npow n x).toHost = x.toHost ^ n := by
  match n with
  | 0 => exact toHost_one
  | 1 => rfl
  | 2 => exact toHost_mul x x
  | 3 => exact (toHost_mul (x * x) x).trans (congrArg (· * x.toHost) (toHost_mul x x))
  | n + 4 =>
    simp only [npow, toHost_pow, toHost_toDevice]
    rfl
@[simp] theorem toHost_zpow (n : Int) (x : CLFloat64) : (zpow n x).toHost = x.toHost ^ n := by
  match n with
  | .ofNat n => exact toHost_npow n x
  | .negSucc n =>
    simp only [zpow, toHost_pow, toHost_toDevice]
    rfl
@[simp] theorem toHost_hsmul (a : Float64) (x : CLFloat64) :
    (hsmul a x).toHost = a * x.toHost := by
  simp [hsmul]

instance : SMul Float64 CLFloat64 := ⟨hsmul⟩

@[simp] theorem toHost_smul_host (a : Float64) (x : CLFloat64) :
    (a • x).toHost = a * x.toHost := toHost_hsmul a x

instance : NatPow CLFloat64 := ⟨fun x n => npow n x⟩
instance : Pow CLFloat64 Int := ⟨fun x n => zpow n x⟩

instance : AddGroupOps CLFloat64 where
  nsmul := nsmul
  zsmul := zsmul

instance : GroupOps CLFloat64 where
  npow := npow
  zpow := zpow

instance : FieldOps CLFloat64 where
  nnqsmul := nnqsmul
  qsmul := qsmul
  ofScientific m s e := toDevice (OfScientific.ofScientific m s e)

instance : Star CLFloat64 where
  star x := x

/-- `star` is the identity on both sides. -/
@[simp] theorem toHost_star (a : CLFloat64) : (Star.star a).toHost = Star.star a.toHost := rfl

instance : RNorm CLFloat64 CLFloat64 where
  rnormSq x := x ^ 2
  rnorm := abs

instance : RCOps CLFloat64 CLFloat64 where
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
  cexp := CLFloat64.exp
  csin := CLFloat64.sin
  ccos := CLFloat64.cos
  cpow := CLFloat64.pow
  clog := CLFloat64.log
  csqrt := CLFloat64.sqrt
  ctan := CLFloat64.tan
  csinh := CLFloat64.sinh
  ccosh := CLFloat64.cosh
  ctanh := CLFloat64.tanh
  cabs := CLFloat64.abs
  carg := CLFloat64.carg

/-- `⌊x⌋` as an integer: host data, syncs only for a pending scalar. -/
def floorInt (x : CLFloat64) : Int := NumLean.Float64.floorInt (toHost x)

/-- The clamped cell index: host data, syncs only for a pending scalar. -/
def cellIndex (x : CLFloat64) (n : Nat) : Fin (n + 1) := ROps.cellIndex (toHost x) n

/-- Classification: host data, syncs only for a pending scalar. -/
def isNaN (x : CLFloat64) : Bool := Float.isNaN (toHost x)
def isFinite (x : CLFloat64) : Bool := Float.isFinite (toHost x)
def isInf (x : CLFloat64) : Bool := Float.isInf (toHost x)

/-- Fused multiply-add of scalars, `x * y + z` rounded once: computed on the host with `Float.fma` and stored
again (syncs only for pending operands). A scalar is one value, so nothing is gained by a launch; fused
arithmetic on tensors is done by the kernels. -/
def fma (x y z : CLFloat64) : CLFloat64 := toDevice (Float.fma (toHost x) (toHost y) (toHost z))

@[simp] theorem toHost_fma (x y z : CLFloat64) :
    (fma x y z).toHost = Float.fma x.toHost y.toHost z.toHost := by
  simp [fma]

instance : ROps CLFloat64 where
  exp := CLFloat64.exp
  sin := CLFloat64.sin
  cos := CLFloat64.cos
  pow := CLFloat64.pow
  log := CLFloat64.log
  sqrt := CLFloat64.sqrt
  fma := CLFloat64.fma
  floor := CLFloat64.floor
  ceil := CLFloat64.ceil
  round := CLFloat64.round
  floorInt := CLFloat64.floorInt
  cellIndex := CLFloat64.cellIndex
  minSubnormal := toDevice (Float.ofBits 1)
  acos := CLFloat64.acos
  asin := CLFloat64.asin
  atan := CLFloat64.atan
  atan2 := CLFloat64.atan2
  pi := toDevice 3.141592653589793
  tan := CLFloat64.tan
  sinh := CLFloat64.sinh
  cosh := CLFloat64.cosh
  tanh := CLFloat64.tanh
  asinh := CLFloat64.asinh
  acosh := CLFloat64.acosh
  atanh := CLFloat64.atanh
  exp2 := CLFloat64.exp2
  log2 := CLFloat64.log2
  log10 := CLFloat64.log10
  cbrt := CLFloat64.cbrt
  abs := CLFloat64.abs
  max := CLFloat64.max
  min := CLFloat64.min
  isNaN := CLFloat64.isNaN
  isFinite := CLFloat64.isFinite
  isInf := CLFloat64.isInf
  machinePrec := toDevice 2.220446049250313e-16

/-- Finiteness is the host value's (no sync in the logic; at run time `isFinite` reads the value). -/
theorem isFinite_toHost (x : CLFloat64) : ROps.IsFinite x ↔ ROps.IsFinite x.toHost := Iff.rfl

/-- `floorInt`, `cellIndex` and `isNaN` are the host value's. -/
theorem floorInt_toHost (x : CLFloat64) : ROps.floorInt x = ROps.floorInt x.toHost := by
  show CLFloat64.floorInt x = NumLean.Float64.floorInt x.toHost
  unfold CLFloat64.floorInt
  rfl

theorem cellIndex_toHost (x : CLFloat64) (n : Nat) : ROps.cellIndex x n = ROps.cellIndex x.toHost n := by
  show CLFloat64.cellIndex x n = _
  unfold CLFloat64.cellIndex
  rfl

theorem isNaN_toHost (x : CLFloat64) : ROps.isNaN x = ROps.isNaN x.toHost := by
  show CLFloat64.isNaN x = _
  unfold CLFloat64.isNaN
  rfl

theorem isInf_toHost (x : CLFloat64) : ROps.isInf x = ROps.isInf x.toHost := by
  show CLFloat64.isInf x = _
  unfold CLFloat64.isInf
  rfl

/-- The order is the host values'. -/
theorem le_iff_toHost (a b : CLFloat64) : a ≤ b ↔ a.toHost ≤ b.toHost := Iff.rfl

theorem lt_iff_toHost (a b : CLFloat64) : a < b ↔ a.toHost < b.toHost := Iff.rfl

/-- `π` is the host type's. -/
theorem toHost_pi : (ROps.pi : CLFloat64).toHost = (ROps.pi : Float64) := by
  show (toDevice _).toHost = _
  rw [toHost_toDevice]
  rfl

/-- The operations of `ROps` through `toHost`. -/
theorem toHost_ropsSqrt (a : CLFloat64) : (ROps.sqrt a).toHost = ROps.sqrt a.toHost := toHost_sqrt a

theorem toHost_ropsFma (a b c : CLFloat64) : (ROps.fma a b c).toHost = ROps.fma a.toHost b.toHost c.toHost :=
  toHost_fma a b c

theorem toHost_ropsAbs (a : CLFloat64) : (ROps.abs a).toHost = ROps.abs a.toHost := toHost_abs a

theorem toHost_ropsMax (a b : CLFloat64) : (ROps.max a b).toHost = ROps.max a.toHost b.toHost := toHost_max a b

theorem toHost_ropsMin (a b : CLFloat64) : (ROps.min a b).toHost = ROps.min a.toHost b.toHost := toHost_min a b

theorem toHost_ropsFloor (a : CLFloat64) : (ROps.floor a).toHost = ROps.floor a.toHost := toHost_floor a

theorem toHost_ropsCeil (a : CLFloat64) : (ROps.ceil a).toHost = ROps.ceil a.toHost := toHost_ceil a

theorem toHost_ropsRound (a : CLFloat64) : (ROps.round a).toHost = ROps.round a.toHost := toHost_round a

theorem star_eq (a : CLFloat64) : star a = a := rfl

/-- The machine precision is the host type's. -/
theorem toHost_machinePrec : (ROps.machinePrec : CLFloat64).toHost = (ROps.machinePrec : Float64) := by
  show (toDevice _).toHost = _
  rw [toHost_toDevice]
  rfl

/-- The smallest subnormal is the host type's. -/
theorem toHost_minSubnormal : (ROps.minSubnormal : CLFloat64).toHost = (ROps.minSubnormal : Float64) := by
  show (toDevice _).toHost = _
  rw [toHost_toDevice]
  rfl

/-- `a * x + y`: two device ops (no fused kernel for scalars). -/
instance : Axpy CLFloat64 CLFloat64 := Axpy.ofSMulAdd CLFloat64 CLFloat64

end CLFloat64

end NumLean
