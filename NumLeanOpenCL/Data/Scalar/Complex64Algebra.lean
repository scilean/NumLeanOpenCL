/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Float64Algebra
public import NumLeanOpenCL.Data.Scalar.Complex64
public import NumLeanOpenCL.Data.Scalar.Complex64Functions

/-!
# NumLean's scalar classes on `CLComplex64`

The instances the tensor algebra needs for complex tensors (`docs/design/device-scalars.md`):
casts, `AddGroupOps`, `GroupOps`, `FieldOps` (so `RingOps`), `RNorm CLComplex64 CLFloat64`,
`RCOps CLFloat64 CLComplex64`,
`ComplexPairOps`, `Axpy` (complex and real) and the mixed `SMul Float64` / `SMul Complex64`. They
follow NumLean's instances for `Complex64` (`NumLean/Data/Scalars/Complex64/Algebra.lean`) with
the device operations of the earlier modules. No laws beyond the literal ones that `RCOps` and
`ComplexPairOps` carry; their proofs are `ext; simp` with the `toHost_*` lemmas, since the bodies
of the device operations are not visible here.

* Casts and literals are host scalars (`toDevice` of the host cast).
* `nsmul`/`zsmul` run as the real `rsmul` with the host factor `n.toFloat`; `nnqsmul`/`qsmul` as
  the complex `mul` with the host `(q : Complex64)`; the mixed `•` take the host scalar by value.
  A pending operand costs one launch, no upload and no sync.
* `le`/`lt` are host data through `toHost`: one sync per pending operand.
-/

public section

namespace NumLean


namespace CLComplex64

/-! ### Casts -/

instance : NatCast CLComplex64 := ⟨fun n => toDevice (Nat.cast n)⟩
instance : IntCast CLComplex64 := ⟨fun n => toDevice (Int.cast n)⟩
instance : NNRatCast CLComplex64 := ⟨fun q => toDevice (NNRat.cast q)⟩
instance : RatCast CLComplex64 := ⟨fun q => toDevice (Rat.cast q)⟩

@[simp] theorem toHost_natCast (n : Nat) : (Nat.cast n : CLComplex64).toHost = Nat.cast n := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_intCast (n : Int) : (Int.cast n : CLComplex64).toHost = Int.cast n := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_nnratCast (q : ℚ≥0) :
    (NNRat.cast q : CLComplex64).toHost = NNRat.cast q := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_ratCast (q : ℚ) : (Rat.cast q : CLComplex64).toHost = Rat.cast q := by
  show (toDevice _).toHost = _
  simp

/-! ### Scalar multiples with a host factor -/

/-- `n • z` with the host factor `n.toFloat`: the real action, as `⟨n • re, n • im⟩`. -/
def nsmulImpl (n : Nat) (z : CLComplex64) : CLComplex64 :=
  rsmul (CLFloat64.toDevice n.toFloat) z

/-- `n • z`. -/
@[implemented_by nsmulImpl] def nsmul (n : Nat) (z : CLComplex64) : CLComplex64 :=
  toDevice (n • toHost z)

def zsmulImpl (n : Int) (z : CLComplex64) : CLComplex64 :=
  rsmul (CLFloat64.toDevice n.toFloat) z

/-- `n • z` for an integer `n`. -/
@[implemented_by zsmulImpl] def zsmul (n : Int) (z : CLComplex64) : CLComplex64 :=
  toDevice (n • toHost z)

def nnqsmulImpl (q : ℚ≥0) (z : CLComplex64) : CLComplex64 := mul (toDevice (NNRat.cast q)) z

/-- `q • z` for `q : ℚ≥0`: the complex product with the host `(q : Complex64)`. -/
@[implemented_by nnqsmulImpl] def nnqsmul (q : ℚ≥0) (z : CLComplex64) : CLComplex64 :=
  toDevice ((NNRat.cast q : Complex64) * toHost z)

def qsmulImpl (q : ℚ) (z : CLComplex64) : CLComplex64 := mul (toDevice (Rat.cast q)) z

/-- `q • z` for `q : ℚ`. -/
@[implemented_by qsmulImpl] def qsmul (q : ℚ) (z : CLComplex64) : CLComplex64 :=
  toDevice ((Rat.cast q : Complex64) * toHost z)

/-- The real action of a host `Float64`: `rsmul` with the host scalar by value. -/
def hsmulImpl (a : Float64) (z : CLComplex64) : CLComplex64 := rsmul (CLFloat64.toDevice a) z

@[implemented_by hsmulImpl] def hsmul (a : Float64) (z : CLComplex64) : CLComplex64 :=
  toDevice (a • toHost z)

/-- The action of a host `Complex64`: the complex `mul` with the host scalar first. -/
def csmulImpl (a : Complex64) (z : CLComplex64) : CLComplex64 := mul (toDevice a) z

@[implemented_by csmulImpl] def csmul (a : Complex64) (z : CLComplex64) : CLComplex64 :=
  toDevice (a * toHost z)

@[simp] theorem toHost_nsmul (n : Nat) (z : CLComplex64) : (nsmul n z).toHost = n • z.toHost := by
  simp [nsmul]
@[simp] theorem toHost_zsmul (n : Int) (z : CLComplex64) : (zsmul n z).toHost = n • z.toHost := by
  simp [zsmul]
@[simp] theorem toHost_nnqsmul (q : ℚ≥0) (z : CLComplex64) :
    (nnqsmul q z).toHost = (NNRat.cast q : Complex64) * z.toHost := by
  simp [nnqsmul]
@[simp] theorem toHost_qsmul (q : ℚ) (z : CLComplex64) :
    (qsmul q z).toHost = (Rat.cast q : Complex64) * z.toHost := by
  simp [qsmul]
@[simp] theorem toHost_hsmul (a : Float64) (z : CLComplex64) :
    (hsmul a z).toHost = a • z.toHost := by
  simp [hsmul]
@[simp] theorem toHost_csmul (a : Complex64) (z : CLComplex64) :
    (csmul a z).toHost = a * z.toHost := by
  simp [csmul]

instance : SMul Float64 CLComplex64 := ⟨hsmul⟩
instance : SMul Complex64 CLComplex64 := ⟨csmul⟩

instance : AddGroupOps CLComplex64 where
  nsmul := nsmul
  zsmul := zsmul

instance : GroupOps CLComplex64 where
  npow := npow
  zpow := zpow

instance : FieldOps CLComplex64 where
  nnqsmul := nnqsmul
  qsmul := qsmul
  ofScientific m s e := toDevice (OfScientific.ofScientific m s e)

instance : RNorm CLComplex64 CLFloat64 where
  rnormSq z := z.re ^ 2 + z.im ^ 2
  rnorm := abs

/-! ### `RCOps CLFloat64 CLComplex64` -/

/-- NumLean's `le` on `Complex64`: the real parts compare, the imaginary parts are equal. -/
def leHost (x y : Complex64) : Prop := x.re ≤ y.re ∧ x.im == y.im

/-- NumLean's `lt` on `Complex64`. -/
def ltHost (x y : Complex64) : Prop := x.re < y.re ∧ x.im == y.im

instance (x y : Complex64) : Decidable (leHost x y) :=
  inferInstanceAs (Decidable (x.re ≤ y.re ∧ x.im == y.im))

instance (x y : Complex64) : Decidable (ltHost x y) :=
  inferInstanceAs (Decidable (x.re < y.re ∧ x.im == y.im))

instance : RCOps CLFloat64 CLComplex64 where
  le x y := leHost (toHost x) (toHost y)
  lt x y := ltHost (toHost x) (toHost y)
  decLe x y := inferInstanceAs (Decidable (leHost (toHost x) (toHost y)))
  decLt x y := inferInstanceAs (Decidable (ltHost (toHost x) (toHost y)))
  smul r z := rsmul r z
  algebraMap r := algebraMap r
  make a b := make a b
  re z := re z
  im z := im z
  I := toDevice ⟨0, 1⟩
  cexp := exp
  csin := sin
  ccos := cos
  cpow := pow
  clog := log
  csqrt := sqrt
  ctan := tan
  csinh := sinh
  ccosh := cosh
  ctanh := tanh
  cabs := abs
  carg := arg
  re_make := by intros; apply CLFloat64.ext; simp
  make_re_im := by intros; apply CLComplex64.ext; simp

instance : ComplexPairOps CLFloat64 CLComplex64 where
  im_make := by intros; apply CLFloat64.ext; simp [RCOps.im, RCOps.make]

/-- `a * x + y`: two device operations. -/
instance : Axpy CLComplex64 CLComplex64 := Axpy.ofSMulAdd CLComplex64 CLComplex64

/-- The real `axpy` on the components: `rsmul a x + y`, which is `⟨a * x.re + y.re, a * x.im + y.im⟩`
(two device operations). -/
instance : Axpy CLFloat64 CLComplex64 where
  axpy a x y := rsmul a x + y

end CLComplex64

end NumLean
