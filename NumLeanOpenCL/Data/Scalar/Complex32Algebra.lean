module

public import NumLeanOpenCL.Data.Scalar.Float32Algebra
public import NumLeanOpenCL.Data.Scalar.Complex32
public import NumLeanOpenCL.Data.Scalar.Complex32Functions

/-!
# NumLean's scalar classes on `CLComplex32`

The instances the tensor algebra needs for complex tensors (plan note, "Settled in Phase 2", (b)):
casts, `AddGroupOps`, `GroupOps`, `FieldOps` (so `RingOps`), `RNorm CLComplex32 CLFloat32`,
`RCOps CLFloat32 CLComplex32` (so `NormedFieldOps`, `NormedAlgebraOps CLFloat32 CLComplex32`),
`ComplexPairOps`, `Axpy` (complex and real) and the mixed `SMul Float32` / `SMul Complex32`. They
follow NumLean's instances for `Complex32` (`NumLean/Data/Scalars/Complex32/Algebra.lean`) with
the device operations of the earlier modules. No laws beyond the literal ones that `RCOps` and
`ComplexPairOps` carry; their proofs are `ext; simp` with the `toHost_*` lemmas, since the bodies
of the device operations are not visible here.

* Casts and literals are host scalars (`toDevice` of the host cast).
* `nsmul`/`zsmul` run as the real `rsmul` with the host factor `n.toFloat32`; `nnqsmul`/`qsmul` as
  the complex `mul` with the host `(q : Complex32)`; the mixed `•` take the host scalar by value.
  A pending operand costs one launch, no upload and no sync.
* `le`/`lt` are host data through `toHost`: one sync per pending operand.
-/

public section

namespace NumLean

open NumLean.Interfaces.Algebra

namespace CLComplex32

/-! ### Casts -/

instance : NatCast CLComplex32 := ⟨fun n => toDevice (Nat.cast n)⟩
instance : IntCast CLComplex32 := ⟨fun n => toDevice (Int.cast n)⟩
instance : NNRatCast CLComplex32 := ⟨fun q => toDevice (NNRat.cast q)⟩
instance : RatCast CLComplex32 := ⟨fun q => toDevice (Rat.cast q)⟩

@[simp] theorem toHost_natCast (n : Nat) : (Nat.cast n : CLComplex32).toHost = Nat.cast n := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_intCast (n : Int) : (Int.cast n : CLComplex32).toHost = Int.cast n := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_nnratCast (q : ℚ≥0) :
    (NNRat.cast q : CLComplex32).toHost = NNRat.cast q := by
  show (toDevice _).toHost = _
  simp

@[simp] theorem toHost_ratCast (q : ℚ) : (Rat.cast q : CLComplex32).toHost = Rat.cast q := by
  show (toDevice _).toHost = _
  simp

/-! ### Scalar multiples with a host factor -/

/-- `n • z` with the host factor `n.toFloat32`: the real action, as `⟨n • re, n • im⟩`. -/
def nsmulImpl (n : Nat) (z : CLComplex32) : CLComplex32 :=
  rsmul (CLFloat32.toDevice n.toFloat32) z

/-- `n • z`. -/
@[implemented_by nsmulImpl] def nsmul (n : Nat) (z : CLComplex32) : CLComplex32 :=
  toDevice (n • toHost z)

def zsmulImpl (n : Int) (z : CLComplex32) : CLComplex32 :=
  rsmul (CLFloat32.toDevice n.toFloat32) z

/-- `n • z` for an integer `n`. -/
@[implemented_by zsmulImpl] def zsmul (n : Int) (z : CLComplex32) : CLComplex32 :=
  toDevice (n • toHost z)

def nnqsmulImpl (q : ℚ≥0) (z : CLComplex32) : CLComplex32 := mul (toDevice (NNRat.cast q)) z

/-- `q • z` for `q : ℚ≥0`: the complex product with the host `(q : Complex32)`. -/
@[implemented_by nnqsmulImpl] def nnqsmul (q : ℚ≥0) (z : CLComplex32) : CLComplex32 :=
  toDevice ((NNRat.cast q : Complex32) * toHost z)

def qsmulImpl (q : ℚ) (z : CLComplex32) : CLComplex32 := mul (toDevice (Rat.cast q)) z

/-- `q • z` for `q : ℚ`. -/
@[implemented_by qsmulImpl] def qsmul (q : ℚ) (z : CLComplex32) : CLComplex32 :=
  toDevice ((Rat.cast q : Complex32) * toHost z)

/-- The real action of a host `Float32`: `rsmul` with the host scalar by value. -/
def hsmulImpl (a : Float32) (z : CLComplex32) : CLComplex32 := rsmul (CLFloat32.toDevice a) z

@[implemented_by hsmulImpl] def hsmul (a : Float32) (z : CLComplex32) : CLComplex32 :=
  toDevice (a • toHost z)

/-- The action of a host `Complex32`: the complex `mul` with the host scalar first. -/
def csmulImpl (a : Complex32) (z : CLComplex32) : CLComplex32 := mul (toDevice a) z

@[implemented_by csmulImpl] def csmul (a : Complex32) (z : CLComplex32) : CLComplex32 :=
  toDevice (a * toHost z)

-- `Complex32`'s operations on structures, by definition.
private theorem smul_nat_def (n : Nat) (z : Complex32) : n • z = ⟨n • z.re, n • z.im⟩ := rfl
private theorem smul_int_def (n : Int) (z : Complex32) : n • z = ⟨n • z.re, n • z.im⟩ := rfl
private theorem smul_real_def (r : Float32) (z : Complex32) : r • z = ⟨r * z.re, r * z.im⟩ := rfl

@[simp] theorem toHost_nsmul (n : Nat) (z : CLComplex32) : (nsmul n z).toHost = n • z.toHost := by
  simp [nsmul]
@[simp] theorem toHost_zsmul (n : Int) (z : CLComplex32) : (zsmul n z).toHost = n • z.toHost := by
  simp [zsmul]
@[simp] theorem toHost_nnqsmul (q : ℚ≥0) (z : CLComplex32) :
    (nnqsmul q z).toHost = (NNRat.cast q : Complex32) * z.toHost := by
  simp [nnqsmul]
@[simp] theorem toHost_qsmul (q : ℚ) (z : CLComplex32) :
    (qsmul q z).toHost = (Rat.cast q : Complex32) * z.toHost := by
  simp [qsmul]
@[simp] theorem toHost_hsmul (a : Float32) (z : CLComplex32) :
    (hsmul a z).toHost = a • z.toHost := by
  simp [hsmul]
@[simp] theorem toHost_csmul (a : Complex32) (z : CLComplex32) :
    (csmul a z).toHost = a * z.toHost := by
  simp [csmul]

instance : SMul Float32 CLComplex32 := ⟨hsmul⟩
instance : SMul Complex32 CLComplex32 := ⟨csmul⟩

instance : AddGroupOps CLComplex32 where
  nsmul := nsmul
  zsmul := zsmul

instance : GroupOps CLComplex32 where
  npow := npow
  zpow := zpow

instance : FieldOps CLComplex32 where
  nnqsmul := nnqsmul
  qsmul := qsmul
  ofScientific m s e := toDevice (OfScientific.ofScientific m s e)

instance : RNorm CLComplex32 CLFloat32 where
  rnorm := abs

/-! ### `RCOps CLFloat32 CLComplex32` -/

/-- NumLean's `le` on `Complex32`: the real parts compare, the imaginary parts are equal. -/
def leHost (x y : Complex32) : Prop := x.re ≤ y.re ∧ x.im == y.im

/-- NumLean's `lt` on `Complex32`. -/
def ltHost (x y : Complex32) : Prop := x.re < y.re ∧ x.im == y.im

instance (x y : Complex32) : Decidable (leHost x y) :=
  inferInstanceAs (Decidable (x.re ≤ y.re ∧ x.im == y.im))

instance (x y : Complex32) : Decidable (ltHost x y) :=
  inferInstanceAs (Decidable (x.re < y.re ∧ x.im == y.im))

-- `Complex32`'s operations on structures, by definition (the host side of the laws below).
private theorem add_def (x y : Complex32) : x + y = ⟨x.re + y.re, x.im + y.im⟩ := rfl
private theorem sub_def (x y : Complex32) : x - y = ⟨x.re - y.re, x.im - y.im⟩ := rfl
private theorem neg_def (x : Complex32) : -x = ⟨-x.re, -x.im⟩ := rfl
private theorem star_def (x : Complex32) : Star.star x = ⟨x.re, -x.im⟩ := rfl
private theorem zero_def : (0 : Complex32) = ⟨0, 0⟩ := rfl

instance : RCOps CLFloat32 CLComplex32 where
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
  machinePrec := CLFloat32.toDevice 1.1920929e-7
  clog := log
  csqrt := sqrt
  ctan := tan
  csinh := sinh
  ccosh := cosh
  ctanh := tanh
  cabs := abs
  carg := arg
  smul_eq_make := by
    intros; apply CLComplex32.ext; show (rsmul _ _).toHost = _; simp [smul_real_def]
  re_make := by intros; apply CLFloat32.ext; simp
  make_re_im := by intros; apply CLComplex32.ext; simp
  algebraMap_eq_make := by intros; apply CLComplex32.ext; simp
  star_eq_make := by intros; apply CLComplex32.ext; simp [star_def]
  re_zero := by apply CLFloat32.ext; simp [zero_def]
  re_add := by intros; apply CLFloat32.ext; simp [add_def]
  re_sub := by intros; apply CLFloat32.ext; simp [sub_def]
  re_neg := by intros; apply CLFloat32.ext; simp [neg_def]
  re_star := by intros; apply CLFloat32.ext; simp [star_def]
  im_zero := by apply CLFloat32.ext; simp [zero_def]
  im_add := by intros; apply CLFloat32.ext; simp [add_def]
  im_sub := by intros; apply CLFloat32.ext; simp [sub_def]

instance : ComplexPairOps CLFloat32 CLComplex32 where
  im_make := by intros; apply CLFloat32.ext; simp [RCOps.im, RCOps.make]
  im_neg := by intros; apply CLFloat32.ext; simp [RCOps.im, neg_def]
  im_star := by intros; apply CLFloat32.ext; simp [RCOps.im, star_def]

/-- `a * x + y`: two device operations. -/
instance : Axpy CLComplex32 CLComplex32 where
  axpy a x y := a * x + y

/-- The real `axpy` on the components: `rsmul a x + y`, which is `⟨a * x.re + y.re, a * x.im + y.im⟩`
(two device operations). -/
instance : Axpy CLFloat32 CLComplex32 where
  axpy a x y := rsmul a x + y

end CLComplex32

end NumLean
