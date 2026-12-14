/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Scalar.Float32Algebra
public import NumLeanOpenCL.Data.Scalar.Float64Algebra
public import NumLeanOpenCL.Data.Scalar.Complex32Algebra
public import NumLeanOpenCL.Data.Scalar.Complex64Algebra
public import NumLean.Rounding.Instances

/-!
# The rounding laws of the device scalars

A device scalar is logically its host value, so every law of the host scalar holds for it, read through
`toHost`:

* `ToReal CLFloat32`, `ToReal CLFloat64`: `toReal x = toReal x.toHost` (`toReal_def`);
* `unitRoundoff_eq`, `underflowBound_eq`: the constants of the standard model are the host type's;
* **`LawfulRoundingROps CLFloat32`, `LawfulRoundingROps CLFloat64`**: the standard model of floating-point
  arithmetic for the device scalars, every field the field of the host scalar (`Float32`, `Float64`:
  `NumLean/Rounding/Instances.lean`). What a theorem of NumLean asks of a real scalar (the rounding laws of the
  tensor algebra by kernels, `NumLeanOpenCL/Kernel/Ring.lean`) is asked of `CL K` through this instance;
* `CLComplex32.toComplex_toHost`, `isFinite_toHost` (and for `CLComplex64`): the complex value and finiteness of
  a complex device scalar are the host value's;
* **`LawfulRoundingRCOps CLComplex32`, `LawfulRoundingRCOps CLComplex64`**: the rounding laws of the complex
  device scalars, every field the field of the host scalar.

These are statements about the logical bodies of the device operations (`toHost_add`, …): the trust that the
device computes them is where the operations are declared (`Data/Scalar/Float32.lean`).
-/

public section

namespace NumLean

namespace CLFloat32

/-! ### `ToReal`: the host value's -/

noncomputable instance : ToReal CLFloat32 where
  toReal x := toReal (toHost x)
  ofReal r := toDevice (ToReal.ofReal r)
  toReal_ofReal hs r := by
    have hs' : Function.Surjective (toReal : Float32 → ℝ) := fun r => by
      obtain ⟨x, hx⟩ := hs r
      exact ⟨toHost x, hx⟩
    show toReal (toHost (toDevice _)) = r
    rw [toHost_toDevice, ToReal.toReal_ofReal hs']
  ofReal_toReal hi x := by
    have hi' : Function.Injective (toReal : Float32 → ℝ) := fun a b h => by
      apply toDevice_injective
      apply hi
      show toReal (toHost (toDevice a)) = toReal (toHost (toDevice b))
      rw [toHost_toDevice, toHost_toDevice, h]
    show toDevice (ToReal.ofReal (toReal (toHost x))) = x
    rw [ToReal.ofReal_toReal hi', toDevice_toHost]

theorem toReal_def (x : CLFloat32) : toReal x = toReal x.toHost := rfl

theorem unitRoundoff_eq : unitRoundoff CLFloat32 = unitRoundoff Float32 := by
  unfold unitRoundoff
  rw [toReal_def, toHost_machinePrec]

theorem underflowBound_eq : underflowBound CLFloat32 = underflowBound Float32 := by
  unfold underflowBound
  rw [toReal_def, toHost_minSubnormal]

/-! ### The standard model -/

/-- The standard model of floating-point arithmetic for the device scalar: every field is the field of the host
scalar, through `toHost`. -/
instance : LawfulRoundingROps CLFloat32 where
  isRoundingModel :=
    { u_nonneg := by rw [unitRoundoff_eq]; exact (LawfulRoundingROps.isRoundingModel (R := Float32)).u_nonneg
      η_nonneg := by rw [underflowBound_eq]; exact (LawfulRoundingROps.isRoundingModel (R := Float32)).η_nonneg
      isFinite_add := fun {a b} h => by
        rw [isFinite_toHost, toHost_add] at h
        rw [isFinite_toHost a, isFinite_toHost b]
        exact (LawfulRoundingROps.isRoundingModel (R := Float32)).isFinite_add h
      isFinite_sub := fun {a b} h => by
        rw [isFinite_toHost, toHost_sub] at h
        rw [isFinite_toHost a, isFinite_toHost b]
        exact (LawfulRoundingROps.isRoundingModel (R := Float32)).isFinite_sub h
      isFinite_mul := fun {a b} h => by
        rw [isFinite_toHost, toHost_mul] at h
        rw [isFinite_toHost a, isFinite_toHost b]
        exact (LawfulRoundingROps.isRoundingModel (R := Float32)).isFinite_mul h
      add_error_le := fun {a b} h => by
        rw [isFinite_toHost, toHost_add] at h
        rw [unitRoundoff_eq, toReal_def, toReal_def a, toReal_def b, toHost_add]
        exact (LawfulRoundingROps.isRoundingModel (R := Float32)).add_error_le h
      sub_error_le := fun {a b} h => by
        rw [isFinite_toHost, toHost_sub] at h
        rw [unitRoundoff_eq, toReal_def, toReal_def a, toReal_def b, toHost_sub]
        exact (LawfulRoundingROps.isRoundingModel (R := Float32)).sub_error_le h
      mul_error_le := fun {a b} h => by
        rw [isFinite_toHost, toHost_mul] at h
        rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toReal_def a, toReal_def b, toHost_mul]
        exact (LawfulRoundingROps.isRoundingModel (R := Float32)).mul_error_le h
      div_error_le := fun {a b} ha hb h => by
        rw [isFinite_toHost] at ha hb
        rw [isFinite_toHost, toHost_div] at h
        rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toReal_def a, toReal_def b, toHost_div]
        exact (LawfulRoundingROps.isRoundingModel (R := Float32)).div_error_le ha hb h
      toReal_zero := by
        rw [toReal_def, toHost_zero]
        exact (LawfulRoundingROps.isRoundingModel (R := Float32)).toReal_zero
      toReal_zero_add := fun {a} h => by
        rw [isFinite_toHost, toHost_add, toHost_zero] at h
        rw [toReal_def, toReal_def a, toHost_add, toHost_zero]
        exact (LawfulRoundingROps.isRoundingModel (R := Float32)).toReal_zero_add h }
  isFinite_sqrt := fun {a} h => by
    rw [isFinite_toHost, toHost_ropsSqrt] at h
    rw [isFinite_toHost]
    exact LawfulRoundingROps.isFinite_sqrt h
  sqrt_error_le := fun {a} h => by
    rw [isFinite_toHost, toHost_ropsSqrt] at h
    rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toReal_def a, toHost_ropsSqrt]
    exact LawfulRoundingROps.sqrt_error_le h
  isFinite_fma := fun {a b c} h => by
    rw [isFinite_toHost, toHost_ropsFma] at h
    rw [isFinite_toHost a, isFinite_toHost b, isFinite_toHost c]
    exact LawfulRoundingROps.isFinite_fma h
  fma_error_le := fun {a b c} h => by
    rw [isFinite_toHost, toHost_ropsFma] at h
    rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toReal_def a, toReal_def b, toReal_def c, toHost_ropsFma]
    exact LawfulRoundingROps.fma_error_le h
  npow_two x := by
    apply CLFloat32.ext
    exact ((toHost_npow 2 x).trans (LawfulRoundingROps.npow_two x.toHost)).trans (toHost_mul x x).symm
  npow_three x := by
    apply CLFloat32.ext
    refine ((toHost_npow 3 x).trans (LawfulRoundingROps.npow_three x.toHost)).trans ?_
    rw [toHost_mul, toHost_mul]
  toReal_one := by
    rw [toReal_def, toHost_one]
    exact LawfulRoundingROps.toReal_one
  isFinite_neg := fun {a} => by
    rw [isFinite_toHost, isFinite_toHost a, toHost_neg]
    exact LawfulRoundingROps.isFinite_neg
  toReal_neg := fun {a} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def a, toHost_neg]
    exact LawfulRoundingROps.toReal_neg h
  star_eq := star_eq
  isFinite_abs := fun {a} => by
    rw [isFinite_toHost, isFinite_toHost a, toHost_ropsAbs]
    exact LawfulRoundingROps.isFinite_abs
  toReal_abs := fun {a} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def a, toHost_ropsAbs]
    exact LawfulRoundingROps.toReal_abs h
  le_iff_toReal_le := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [le_iff_toHost, toReal_def a, toReal_def b]
    exact LawfulRoundingROps.le_iff_toReal_le ha hb
  lt_iff_toReal_lt := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [lt_iff_toHost, toReal_def a, toReal_def b]
    exact LawfulRoundingROps.lt_iff_toReal_lt ha hb
  isFinite_max := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [isFinite_toHost, toHost_ropsMax]
    exact LawfulRoundingROps.isFinite_max ha hb
  toReal_max := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [toReal_def, toReal_def a, toReal_def b, toHost_ropsMax]
    exact LawfulRoundingROps.toReal_max ha hb
  isFinite_min := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [isFinite_toHost, toHost_ropsMin]
    exact LawfulRoundingROps.isFinite_min ha hb
  toReal_min := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [toReal_def, toReal_def a, toReal_def b, toHost_ropsMin]
    exact LawfulRoundingROps.toReal_min ha hb
  isFinite_floor := fun {x} => by
    rw [isFinite_toHost, isFinite_toHost x, toHost_ropsFloor]
    exact LawfulRoundingROps.isFinite_floor
  toReal_floor := fun {x} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def x, toHost_ropsFloor]
    exact LawfulRoundingROps.toReal_floor h
  isFinite_ceil := fun {x} => by
    rw [isFinite_toHost, isFinite_toHost x, toHost_ropsCeil]
    exact LawfulRoundingROps.isFinite_ceil
  toReal_ceil := fun {x} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def x, toHost_ropsCeil]
    exact LawfulRoundingROps.toReal_ceil h
  isFinite_round := fun {x} => by
    rw [isFinite_toHost, isFinite_toHost x, toHost_ropsRound]
    exact LawfulRoundingROps.isFinite_round
  toReal_round := fun {x} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def x, toHost_ropsRound]
    exact LawfulRoundingROps.toReal_round h
  toReal_sub_floor := fun {x} h h0 => by
    rw [isFinite_toHost] at h
    rw [toReal_def] at h0
    rw [toReal_def, toReal_def x, toHost_sub, toHost_ropsFloor]
    exact LawfulRoundingROps.toReal_sub_floor h h0
  floorInt_eq := fun {x} h => by
    rw [isFinite_toHost] at h
    rw [floorInt_toHost, toReal_def]
    exact LawfulRoundingROps.floorInt_eq h
  cellIndex_eq := fun {x n} h => by
    rw [isFinite_toHost] at h
    rw [cellIndex_toHost, toReal_def]
    exact LawfulRoundingROps.cellIndex_eq h
  cellIndex_of_isNaN := fun {x n} h => by
    rw [isNaN_toHost] at h
    rw [cellIndex_toHost]
    exact LawfulRoundingROps.cellIndex_of_isNaN h
  ofScientific_error_le := fun {m s e} h => by
    rw [isFinite_toHost, toHost_ofScientific] at h
    rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toHost_ofScientific]
    exact LawfulRoundingROps.ofScientific_error_le h
  natCast_error_le := fun {n} h => by
    rw [isFinite_toHost, toHost_natCast] at h
    rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toHost_natCast]
    exact LawfulRoundingROps.natCast_error_le h
  isFinite_pi := by
    rw [isFinite_toHost, toHost_pi]
    exact LawfulRoundingROps.isFinite_pi
  pi_error_le := by
    rw [unitRoundoff_eq, toReal_def, toHost_pi]
    exact LawfulRoundingROps.pi_error_le

end CLFloat32

namespace CLFloat64

/-! ### `ToReal`: the host value's -/

noncomputable instance : ToReal CLFloat64 where
  toReal x := toReal (toHost x)
  ofReal r := toDevice (ToReal.ofReal r)
  toReal_ofReal hs r := by
    have hs' : Function.Surjective (toReal : Float64 → ℝ) := fun r => by
      obtain ⟨x, hx⟩ := hs r
      exact ⟨toHost x, hx⟩
    show toReal (toHost (toDevice _)) = r
    rw [toHost_toDevice, ToReal.toReal_ofReal hs']
  ofReal_toReal hi x := by
    have hi' : Function.Injective (toReal : Float64 → ℝ) := fun a b h => by
      apply toDevice_injective
      apply hi
      show toReal (toHost (toDevice a)) = toReal (toHost (toDevice b))
      rw [toHost_toDevice, toHost_toDevice, h]
    show toDevice (ToReal.ofReal (toReal (toHost x))) = x
    rw [ToReal.ofReal_toReal hi', toDevice_toHost]

theorem toReal_def (x : CLFloat64) : toReal x = toReal x.toHost := rfl

theorem unitRoundoff_eq : unitRoundoff CLFloat64 = unitRoundoff Float64 := by
  unfold unitRoundoff
  rw [toReal_def, toHost_machinePrec]

theorem underflowBound_eq : underflowBound CLFloat64 = underflowBound Float64 := by
  unfold underflowBound
  rw [toReal_def, toHost_minSubnormal]

/-! ### The standard model -/

/-- The standard model of floating-point arithmetic for the device scalar: every field is the field of the host
scalar, through `toHost`. -/
instance : LawfulRoundingROps CLFloat64 where
  isRoundingModel :=
    { u_nonneg := by rw [unitRoundoff_eq]; exact (LawfulRoundingROps.isRoundingModel (R := Float64)).u_nonneg
      η_nonneg := by rw [underflowBound_eq]; exact (LawfulRoundingROps.isRoundingModel (R := Float64)).η_nonneg
      isFinite_add := fun {a b} h => by
        rw [isFinite_toHost, toHost_add] at h
        rw [isFinite_toHost a, isFinite_toHost b]
        exact (LawfulRoundingROps.isRoundingModel (R := Float64)).isFinite_add h
      isFinite_sub := fun {a b} h => by
        rw [isFinite_toHost, toHost_sub] at h
        rw [isFinite_toHost a, isFinite_toHost b]
        exact (LawfulRoundingROps.isRoundingModel (R := Float64)).isFinite_sub h
      isFinite_mul := fun {a b} h => by
        rw [isFinite_toHost, toHost_mul] at h
        rw [isFinite_toHost a, isFinite_toHost b]
        exact (LawfulRoundingROps.isRoundingModel (R := Float64)).isFinite_mul h
      add_error_le := fun {a b} h => by
        rw [isFinite_toHost, toHost_add] at h
        rw [unitRoundoff_eq, toReal_def, toReal_def a, toReal_def b, toHost_add]
        exact (LawfulRoundingROps.isRoundingModel (R := Float64)).add_error_le h
      sub_error_le := fun {a b} h => by
        rw [isFinite_toHost, toHost_sub] at h
        rw [unitRoundoff_eq, toReal_def, toReal_def a, toReal_def b, toHost_sub]
        exact (LawfulRoundingROps.isRoundingModel (R := Float64)).sub_error_le h
      mul_error_le := fun {a b} h => by
        rw [isFinite_toHost, toHost_mul] at h
        rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toReal_def a, toReal_def b, toHost_mul]
        exact (LawfulRoundingROps.isRoundingModel (R := Float64)).mul_error_le h
      div_error_le := fun {a b} ha hb h => by
        rw [isFinite_toHost] at ha hb
        rw [isFinite_toHost, toHost_div] at h
        rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toReal_def a, toReal_def b, toHost_div]
        exact (LawfulRoundingROps.isRoundingModel (R := Float64)).div_error_le ha hb h
      toReal_zero := by
        rw [toReal_def, toHost_zero]
        exact (LawfulRoundingROps.isRoundingModel (R := Float64)).toReal_zero
      toReal_zero_add := fun {a} h => by
        rw [isFinite_toHost, toHost_add, toHost_zero] at h
        rw [toReal_def, toReal_def a, toHost_add, toHost_zero]
        exact (LawfulRoundingROps.isRoundingModel (R := Float64)).toReal_zero_add h }
  isFinite_sqrt := fun {a} h => by
    rw [isFinite_toHost, toHost_ropsSqrt] at h
    rw [isFinite_toHost]
    exact LawfulRoundingROps.isFinite_sqrt h
  sqrt_error_le := fun {a} h => by
    rw [isFinite_toHost, toHost_ropsSqrt] at h
    rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toReal_def a, toHost_ropsSqrt]
    exact LawfulRoundingROps.sqrt_error_le h
  isFinite_fma := fun {a b c} h => by
    rw [isFinite_toHost, toHost_ropsFma] at h
    rw [isFinite_toHost a, isFinite_toHost b, isFinite_toHost c]
    exact LawfulRoundingROps.isFinite_fma h
  fma_error_le := fun {a b c} h => by
    rw [isFinite_toHost, toHost_ropsFma] at h
    rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toReal_def a, toReal_def b, toReal_def c, toHost_ropsFma]
    exact LawfulRoundingROps.fma_error_le h
  npow_two x := by
    apply CLFloat64.ext
    exact ((toHost_npow 2 x).trans (LawfulRoundingROps.npow_two x.toHost)).trans (toHost_mul x x).symm
  npow_three x := by
    apply CLFloat64.ext
    refine ((toHost_npow 3 x).trans (LawfulRoundingROps.npow_three x.toHost)).trans ?_
    rw [toHost_mul, toHost_mul]
  toReal_one := by
    rw [toReal_def, toHost_one]
    exact LawfulRoundingROps.toReal_one
  isFinite_neg := fun {a} => by
    rw [isFinite_toHost, isFinite_toHost a, toHost_neg]
    exact LawfulRoundingROps.isFinite_neg
  toReal_neg := fun {a} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def a, toHost_neg]
    exact LawfulRoundingROps.toReal_neg h
  star_eq := star_eq
  isFinite_abs := fun {a} => by
    rw [isFinite_toHost, isFinite_toHost a, toHost_ropsAbs]
    exact LawfulRoundingROps.isFinite_abs
  toReal_abs := fun {a} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def a, toHost_ropsAbs]
    exact LawfulRoundingROps.toReal_abs h
  le_iff_toReal_le := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [le_iff_toHost, toReal_def a, toReal_def b]
    exact LawfulRoundingROps.le_iff_toReal_le ha hb
  lt_iff_toReal_lt := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [lt_iff_toHost, toReal_def a, toReal_def b]
    exact LawfulRoundingROps.lt_iff_toReal_lt ha hb
  isFinite_max := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [isFinite_toHost, toHost_ropsMax]
    exact LawfulRoundingROps.isFinite_max ha hb
  toReal_max := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [toReal_def, toReal_def a, toReal_def b, toHost_ropsMax]
    exact LawfulRoundingROps.toReal_max ha hb
  isFinite_min := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [isFinite_toHost, toHost_ropsMin]
    exact LawfulRoundingROps.isFinite_min ha hb
  toReal_min := fun {a b} ha hb => by
    rw [isFinite_toHost] at ha hb
    rw [toReal_def, toReal_def a, toReal_def b, toHost_ropsMin]
    exact LawfulRoundingROps.toReal_min ha hb
  isFinite_floor := fun {x} => by
    rw [isFinite_toHost, isFinite_toHost x, toHost_ropsFloor]
    exact LawfulRoundingROps.isFinite_floor
  toReal_floor := fun {x} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def x, toHost_ropsFloor]
    exact LawfulRoundingROps.toReal_floor h
  isFinite_ceil := fun {x} => by
    rw [isFinite_toHost, isFinite_toHost x, toHost_ropsCeil]
    exact LawfulRoundingROps.isFinite_ceil
  toReal_ceil := fun {x} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def x, toHost_ropsCeil]
    exact LawfulRoundingROps.toReal_ceil h
  isFinite_round := fun {x} => by
    rw [isFinite_toHost, isFinite_toHost x, toHost_ropsRound]
    exact LawfulRoundingROps.isFinite_round
  toReal_round := fun {x} h => by
    rw [isFinite_toHost] at h
    rw [toReal_def, toReal_def x, toHost_ropsRound]
    exact LawfulRoundingROps.toReal_round h
  toReal_sub_floor := fun {x} h h0 => by
    rw [isFinite_toHost] at h
    rw [toReal_def] at h0
    rw [toReal_def, toReal_def x, toHost_sub, toHost_ropsFloor]
    exact LawfulRoundingROps.toReal_sub_floor h h0
  floorInt_eq := fun {x} h => by
    rw [isFinite_toHost] at h
    rw [floorInt_toHost, toReal_def]
    exact LawfulRoundingROps.floorInt_eq h
  cellIndex_eq := fun {x n} h => by
    rw [isFinite_toHost] at h
    rw [cellIndex_toHost, toReal_def]
    exact LawfulRoundingROps.cellIndex_eq h
  cellIndex_of_isNaN := fun {x n} h => by
    rw [isNaN_toHost] at h
    rw [cellIndex_toHost]
    exact LawfulRoundingROps.cellIndex_of_isNaN h
  ofScientific_error_le := fun {m s e} h => by
    rw [isFinite_toHost, toHost_ofScientific] at h
    rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toHost_ofScientific]
    exact LawfulRoundingROps.ofScientific_error_le h
  natCast_error_le := fun {n} h => by
    rw [isFinite_toHost, toHost_natCast] at h
    rw [unitRoundoff_eq, underflowBound_eq, toReal_def, toHost_natCast]
    exact LawfulRoundingROps.natCast_error_le h
  isFinite_pi := by
    rw [isFinite_toHost, toHost_pi]
    exact LawfulRoundingROps.isFinite_pi
  pi_error_le := by
    rw [unitRoundoff_eq, toReal_def, toHost_pi]
    exact LawfulRoundingROps.pi_error_le

end CLFloat64

namespace CLComplex32

theorem toComplex_toHost (z : CLComplex32) : RCOps.toComplex z = RCOps.toComplex z.toHost := by
  show (⟨toReal (re z), toReal (im z)⟩ : ℂ) = ⟨toReal z.toHost.re, toReal z.toHost.im⟩
  rw [CLFloat32.toReal_def, CLFloat32.toReal_def, toHost_re, toHost_im]

theorem isFinite_toHost (z : CLComplex32) : RCOps.IsFinite z ↔ RCOps.IsFinite z.toHost := by
  show ROps.IsFinite (re z) ∧ ROps.IsFinite (im z) ↔ ROps.IsFinite z.toHost.re ∧ ROps.IsFinite z.toHost.im
  rw [CLFloat32.isFinite_toHost, CLFloat32.isFinite_toHost, toHost_re, toHost_im]

/-- The real part of a complex device scalar, on the host. -/
theorem re_toHost (z : CLComplex32) : (RCOps.re z : CLFloat32).toHost = RCOps.re z.toHost := toHost_re z
/-- The imaginary part of a complex device scalar, on the host. -/
theorem im_toHost (z : CLComplex32) : (RCOps.im z : CLFloat32).toHost = RCOps.im z.toHost := toHost_im z

/-- **The rounding laws of the complex device scalar**: every field the field of `Complex32`, through `toHost`
(what NumLean's `Cx.Lemmas.lawfulRoundingComplexTensorRingOpsLanes` asks of the complex scalar). -/
instance : LawfulRoundingRCOps (R := CLFloat32) CLComplex32 where
  re_zero := by apply CLFloat32.ext; simp [RCOps.re]; rfl
  im_zero := by apply CLFloat32.ext; simp [RCOps.im]; rfl
  re_add z w := by apply CLFloat32.ext; simp [RCOps.re]; rfl
  im_add z w := by apply CLFloat32.ext; simp [RCOps.im]; rfl
  re_star z := by apply CLFloat32.ext; simp [RCOps.re]; rfl
  im_star z := by apply CLFloat32.ext; simp [RCOps.im]; rfl
  npow_two z := by
    apply CLComplex32.ext
    exact ((toHost_npow 2 z).trans (LawfulRoundingRCOps.npow_two (R := Float32) z.toHost)).trans (toHost_mul z z).symm
  npow_three z := by
    apply CLComplex32.ext
    refine ((toHost_npow 3 z).trans (LawfulRoundingRCOps.npow_three (R := Float32) z.toHost)).trans ?_
    rw [toHost_mul, toHost_mul]
  isFinite_of_isFinite_re_mul z w h := by
    rw [isFinite_toHost z, isFinite_toHost w]
    rw [CLFloat32.isFinite_toHost, re_toHost, toHost_mul] at h
    exact LawfulRoundingRCOps.isFinite_of_isFinite_re_mul (R := Float32) _ _ h
  isFinite_of_isFinite_im_mul z w h := by
    rw [isFinite_toHost z, isFinite_toHost w]
    rw [CLFloat32.isFinite_toHost, im_toHost, toHost_mul] at h
    exact LawfulRoundingRCOps.isFinite_of_isFinite_im_mul (R := Float32) _ _ h
  re_mul_error_le z w := by
    have h := LawfulRoundingRCOps.re_mul_error_le (R := Float32) z.toHost w.toHost
    dsimp only at h ⊢
    simp only [CLFloat32.toReal_def, CLFloat32.isFinite_toHost, re_toHost, im_toHost, toHost_mul,
      CLFloat32.unitRoundoff_eq, CLFloat32.underflowBound_eq]
    exact h
  im_mul_error_le z w := by
    have h := LawfulRoundingRCOps.im_mul_error_le (R := Float32) z.toHost w.toHost
    dsimp only at h ⊢
    simp only [CLFloat32.toReal_def, CLFloat32.isFinite_toHost, re_toHost, im_toHost, toHost_mul,
      CLFloat32.unitRoundoff_eq, CLFloat32.underflowBound_eq]
    exact h

end CLComplex32

namespace CLComplex64

theorem toComplex_toHost (z : CLComplex64) : RCOps.toComplex z = RCOps.toComplex z.toHost := by
  show (⟨toReal (re z), toReal (im z)⟩ : ℂ) = ⟨toReal z.toHost.re, toReal z.toHost.im⟩
  rw [CLFloat64.toReal_def, CLFloat64.toReal_def, toHost_re, toHost_im]

theorem isFinite_toHost (z : CLComplex64) : RCOps.IsFinite z ↔ RCOps.IsFinite z.toHost := by
  show ROps.IsFinite (re z) ∧ ROps.IsFinite (im z) ↔ ROps.IsFinite z.toHost.re ∧ ROps.IsFinite z.toHost.im
  rw [CLFloat64.isFinite_toHost, CLFloat64.isFinite_toHost, toHost_re, toHost_im]

/-- The real part of a complex device scalar, on the host. -/
theorem re_toHost (z : CLComplex64) : (RCOps.re z : CLFloat64).toHost = RCOps.re z.toHost := toHost_re z
/-- The imaginary part of a complex device scalar, on the host. -/
theorem im_toHost (z : CLComplex64) : (RCOps.im z : CLFloat64).toHost = RCOps.im z.toHost := toHost_im z

/-- **The rounding laws of the complex device scalar**: every field the field of `Complex64`, through `toHost`
(what NumLean's `Cx.Lemmas.lawfulRoundingComplexTensorRingOpsLanes` asks of the complex scalar). -/
instance : LawfulRoundingRCOps (R := CLFloat64) CLComplex64 where
  re_zero := by apply CLFloat64.ext; simp [RCOps.re]; rfl
  im_zero := by apply CLFloat64.ext; simp [RCOps.im]; rfl
  re_add z w := by apply CLFloat64.ext; simp [RCOps.re]; rfl
  im_add z w := by apply CLFloat64.ext; simp [RCOps.im]; rfl
  re_star z := by apply CLFloat64.ext; simp [RCOps.re]; rfl
  im_star z := by apply CLFloat64.ext; simp [RCOps.im]; rfl
  npow_two z := by
    apply CLComplex64.ext
    exact ((toHost_npow 2 z).trans (LawfulRoundingRCOps.npow_two (R := Float64) z.toHost)).trans (toHost_mul z z).symm
  npow_three z := by
    apply CLComplex64.ext
    refine ((toHost_npow 3 z).trans (LawfulRoundingRCOps.npow_three (R := Float64) z.toHost)).trans ?_
    rw [toHost_mul, toHost_mul]
  isFinite_of_isFinite_re_mul z w h := by
    rw [isFinite_toHost z, isFinite_toHost w]
    rw [CLFloat64.isFinite_toHost, re_toHost, toHost_mul] at h
    exact LawfulRoundingRCOps.isFinite_of_isFinite_re_mul (R := Float64) _ _ h
  isFinite_of_isFinite_im_mul z w h := by
    rw [isFinite_toHost z, isFinite_toHost w]
    rw [CLFloat64.isFinite_toHost, im_toHost, toHost_mul] at h
    exact LawfulRoundingRCOps.isFinite_of_isFinite_im_mul (R := Float64) _ _ h
  re_mul_error_le z w := by
    have h := LawfulRoundingRCOps.re_mul_error_le (R := Float64) z.toHost w.toHost
    dsimp only at h ⊢
    simp only [CLFloat64.toReal_def, CLFloat64.isFinite_toHost, re_toHost, im_toHost, toHost_mul,
      CLFloat64.unitRoundoff_eq, CLFloat64.underflowBound_eq]
    exact h
  im_mul_error_le z w := by
    have h := LawfulRoundingRCOps.im_mul_error_le (R := Float64) z.toHost w.toHost
    dsimp only at h ⊢
    simp only [CLFloat64.toReal_def, CLFloat64.isFinite_toHost, re_toHost, im_toHost, toHost_mul,
      CLFloat64.unitRoundoff_eq, CLFloat64.underflowBound_eq]
    exact h

end CLComplex64

end NumLean
