/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.Scalar
import OpenCLTests.ScalarOps
import OpenCLTests.ScalarComplex
import OpenCLTests.Scalar64

/-!
# The powers of the device scalars, bit for bit against the host

`x ^ n` and `x ^ k` (`n : Nat`, `k : Int`) on the four device scalars, for a host and for a pending operand, against
NumLean's powers of the host scalars (`Float32.powNat`, `Float32.powInt`, `Complex32.powNat`, …). For an exponent
`0 ≤ n ≤ 3` these are products, `1`, `x`, `x * x`, `x * x * x`, and the laws `npow_two`, `npow_three` of the rounding
instances (`Data/Scalar/Rounding.lean`) say so of the device scalars: the kernels have to compute the same products,
with no multiplication by `1` first, which at a complex scalar changes signed zeros and non-finite components. The
operands are signed zeros, infinities, NaN, subnormals and values whose square or cube overflows or underflows; at
the complex scalars every pair of such components.

* **Comparison**: the same bits, signed zeros included, or NaN on both sides (the payload is not compared).
  Exception: a negative exponent at `Complex32` divides, which a device may round differently
  (`docs/design/device-scalars.md`): each component within the normwise tolerance of `ScalarComplex.accNorm`, the
  bitwise mismatches printed.
* **Counters**: a real pending operand costs `n - 1` launches for `1 ≤ n ≤ 3` and none for `n = 0`, with no sync; above
  `3` and below `0` the power is `pow`, an elementary function (the host's, one sync, or with
  `NUMLEAN_OPENCL_SCALAR_FN=device` one launch, whose bits are not compared). A complex pending operand costs one
  launch whatever the exponent.
* **Double precision**: on a device without it the cases that launch a kernel are left out at `Float64` and
  `Complex64`; the host operands and the pending ones that launch nothing are still tested.
* **`‖x‖₂²`** (`RNorm.rnormSq`): `x ^ 2`, and `re ^ 2 + im ^ 2` at a complex scalar, bit for bit, with no sync: one launch, and five
  at a complex scalar (the two parts, two squares, the sum).
-/

open NumLean
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.Scalar (fnOnDevice hostFnCounters)

namespace OpenCLTests.ScalarPow

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.ScalarPow: {msg}")

/-- The same bits (the sign of a zero included), or NaN on both sides. -/
def same32 (a b : Float32) : Bool := a.toBits == b.toBits || (a.isNaN && b.isNaN)
def same64 (a b : Float64) : Bool := a.toBits == b.toBits || (a.isNaN && b.isNaN)
def sameC32 (a b : Complex32) : Bool := same32 a.re b.re && same32 a.im b.im
def sameC64 (a b : Complex64) : Bool := same64 a.re b.re && same64 a.im b.im

/-- Signed zeros, infinities, NaN, the smallest subnormals, values whose square is subnormal (`1e-20`) or whose
square or cube underflows or overflows, the largest finite value, and ordinary values. -/
def specials32 : Array Float32 :=
  #[0, Float32.ofBits 0x80000000, Float32.ofBits 0x7f800000, Float32.ofBits 0xff800000, Float32.ofBits 0x7fc00000,
    Float32.ofBits 1, Float32.ofBits 0x80000001, 1e-20, -1e-13, 1e13, -2e19, Float32.ofBits 0x7f7fffff, 1, -1, 1.1,
    -3.75, 0.1]

def specials64 : Array Float64 :=
  #[0, Float.ofBits 0x8000000000000000, Float.ofBits 0x7ff0000000000000, Float.ofBits 0xfff0000000000000,
    Float.ofBits 0x7ff8000000000000, Float.ofBits 1, Float.ofBits 0x8000000000000001, 1e-160, -1e-105, 1e105, -2e154,
    Float.ofBits 0x7fefffffffffffff, 1, -1, 1.1, -3.75, 0.1]

/-- Every pair of components. -/
def pairs {α β : Type} (mk : α → α → β) (xs : Array α) : Array β :=
  xs.flatMap fun a => xs.map fun b => mk a b

/-- One power of one operand, host and pending: the counters of the operation and the value. `launches` is the cost of
a pending operand; nothing is launched, uploaded or read for a host one. With `launch := false` (a device that cannot
build the kernel) a pending operand that costs a launch is left out. -/
def powCase {D K : Type} (tag : String) (launches : Nat) (same : K → K → Bool) (show_ : K → String)
    (toHost : D → K) (host pending : D) (f : D → D) (want : K) (launch : Bool := true) : IO Unit := do
  for (state, a) in [("host", host), ("pending", pending)] do
    if state == "pending" && launches > 0 && !launch then continue
    let (r, d) ← OpenCL.withCounters (inside f a)
    let l := if state == "host" then 0 else launches
    check (d.kernelLaunches == l && d.allocations ≤ l && d.hostSyncs == 0 && d.bytesUp == 0 && d.bytesDown == 0 &&
      d.scalarTransfers == 0) s!"{tag} {state}: counters {repr d}, expected {l} launches"
    let v ← inside toHost r
    check (same v want) s!"{tag} {state}: {show_ v}, host {show_ want}"

/-- A power that is `pow` (an exponent above `3` or below `0`) on a pending real operand: the host's function with its
bits after one sync, or with `NUMLEAN_OPENCL_SCALAR_FN=device` one launch. -/
def fnCase {D K : Type} (tag : String) (bytes : Nat) (same : K → K → Bool) (show_ : K → String) (toHost : D → K)
    (pending : D) (f : D → D) (want : K) : IO Unit := do
  let (r, d) ← OpenCL.withCounters (inside f pending)
  if ← fnOnDevice then
    check (d.kernelLaunches == 1 && d.hostSyncs == 0) s!"{tag} pending, on the device: counters {repr d}"
  else
    check (d == hostFnCounters 1 bytes) s!"{tag} pending: counters {repr d}"
    let v ← inside toHost r
    check (same v want) s!"{tag} pending: {show_ v}, host {show_ want}"

def real32 : IO Unit := do
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray specials32)
  for i in [0:specials32.size] do
    let x := specials32[i]!
    let pend : IO CLFloat32 :=
      inside (fun p : CLBuffer Float32 × Nat => if h : p.2 < p.1.size then CLFloat32.ofElem p.1 p.2 h else 0) (xs, i)
    let go (tag : String) (launches : Nat) (f : CLFloat32 → CLFloat32) (want : Float32) : IO Unit := do
      powCase s!"Float32 {tag} at {x.toBits}" launches same32 toString CLFloat32.toHost (.toDevice x) (← pend) f want
    for n in [0, 1, 2, 3] do
      go s!"x ^ {n}" (n - 1) (· ^ n) (x ^ n)
      go s!"x ^ ({n} : Int)" (n - 1) (· ^ (n : Int)) (x ^ (n : Int))
    go "x ^ 2 = x * x" 1 (· ^ 2) (x * x)
    go "x ^ 3 = x * x * x" 2 (· ^ 3) (x * x * x)
    go "‖x‖₂²" 1 (fun a => ‖a‖₂²) ‖x‖₂²
    for n in [4, 5, 10] do
      fnCase s!"Float32 x ^ {n} at {x.toBits}" 4 same32 toString CLFloat32.toHost (← pend) (· ^ n) (x ^ n)
    for n in [(-1 : Int), -2, 7] do
      fnCase s!"Float32 x ^ ({n}) at {x.toBits}" 4 same32 toString CLFloat32.toHost (← pend) (· ^ n) (x ^ n)
  IO.println s!"ScalarPow: Float32: x ^ n for n ≤ 3 and ‖x‖₂² at {specials32.size} special values, bit for bit"

/-- What a device without double precision leaves out. -/
def noFp64 : String := " (host operands, and pending ones without a launch: the device has no double precision)"

/-- `fp64`: the device has double precision. -/
def real64 (fp64 : Bool) : IO Unit := do
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray specials64)
  for i in [0:specials64.size] do
    let x := specials64[i]!
    let pend : IO CLFloat64 := inside (fun p : CLBuffer Float64 × Nat => Scalar64.pendingAt p.1 p.2) (xs, i)
    let go (tag : String) (launches : Nat) (f : CLFloat64 → CLFloat64) (want : Float64) : IO Unit := do
      powCase s!"Float64 {tag} at {x.toBits}" launches same64 toString CLFloat64.toHost (.toDevice x) (← pend) f want fp64
    for n in [0, 1, 2, 3] do
      go s!"x ^ {n}" (n - 1) (· ^ n) (x ^ n)
      go s!"x ^ ({n} : Int)" (n - 1) (· ^ (n : Int)) (x ^ (n : Int))
    go "x ^ 2 = x * x" 1 (· ^ 2) (x * x)
    go "x ^ 3 = x * x * x" 2 (· ^ 3) (x * x * x)
    go "‖x‖₂²" 1 (fun a => ‖a‖₂²) ‖x‖₂²
    if !fp64 && (← fnOnDevice) then continue
    for n in [4, 5, 10] do
      fnCase s!"Float64 x ^ {n} at {x.toBits}" 8 same64 toString CLFloat64.toHost (← pend) (· ^ n) (x ^ n)
    for n in [(-1 : Int), -2, 7] do
      fnCase s!"Float64 x ^ ({n}) at {x.toBits}" 8 same64 toString CLFloat64.toHost (← pend) (· ^ n) (x ^ n)
  IO.println s!"ScalarPow: Float64: x ^ n for n ≤ 3 and ‖x‖₂² at {specials64.size} special values, bit for bit{if fp64 then "" else noFp64}"

def complex32 : IO Unit := do
  let zs := pairs (fun a b => (⟨a, b⟩ : Complex32)) specials32
  let buf ← inside CLBuffer.ofBuffer (Buffer.ofArray zs)
  let mut differ := 0
  for i in [0:zs.size] do
    let z := zs[i]!
    let pend : IO CLComplex32 := inside (fun p : CLBuffer Complex32 × Nat => Scalar.ofElemAtC p.1 p.2) (buf, i)
    let disp (w : Complex32) := s!"({w.re}, {w.im})"
    let go (tag : String) (f : CLComplex32 → CLComplex32) (want : Complex32) : IO Unit := do
      powCase s!"Complex32 {tag} at {disp z}" 1 sameC32 disp CLComplex32.toHost (.toDevice z) (← pend) f want
    for n in [0, 1, 2, 3, 4, 7] do
      go s!"z ^ {n}" (· ^ n) (z ^ n)
      go s!"z ^ ({n} : Int)" (· ^ (n : Int)) (z ^ (n : Int))
    go "z ^ 2 = z * z" (· ^ 2) (z * z)
    go "z ^ 3 = z * z * z" (· ^ 3) (z * z * z)
    for n in [(-1 : Int), -2, -3] do
      let want := z ^ n
      let v ← inside CLComplex32.toHost (← inside (· ^ n) (← pend))
      check (ScalarComplex.accNorm want v) s!"Complex32 z ^ ({n}) at {disp z}: {disp v}, host {disp want}"
      unless sameC32 v want do differ := differ + 1
    let (r, d) ← OpenCL.withCounters (inside (fun a : CLComplex32 => ‖a‖₂²) (← pend))
    check (d.kernelLaunches == 5 && d.hostSyncs == 0 && d.bytesUp == 0) s!"Complex32 ‖z‖₂² at {disp z}: counters {repr d}"
    let v ← inside CLFloat32.toHost r
    check (same32 v ‖z‖₂²) s!"Complex32 ‖z‖₂² at {disp z}: {v}, host {(‖z‖₂² : Float32)}"
  IO.println s!"ScalarPow: Complex32: z ^ n for n ≤ 4, n = 7 and ‖z‖₂² at {zs.size} pairs of special values, bit for \
    bit; negative exponents: {differ} of {3 * zs.size} values differ in bits"

/-- `fp64`: the device has double precision. -/
def complex64 (fp64 : Bool) : IO Unit := do
  let zs := pairs (fun a b => (⟨a, b⟩ : Complex64)) specials64
  let buf ← inside CLBuffer.ofBuffer (Buffer.ofArray zs)
  for i in [0:zs.size] do
    let z := zs[i]!
    let pend : IO CLComplex64 := inside (fun p : CLBuffer Complex64 × Nat => Scalar64.pendingAtC p.1 p.2) (buf, i)
    let disp (w : Complex64) := s!"({w.re}, {w.im})"
    let go (tag : String) (f : CLComplex64 → CLComplex64) (want : Complex64) : IO Unit := do
      powCase s!"Complex64 {tag} at {disp z}" 1 sameC64 disp CLComplex64.toHost (.toDevice z) (← pend) f want fp64
    for n in [0, 1, 2, 3, 4, 7] do
      go s!"z ^ {n}" (· ^ n) (z ^ n)
    for n in [(-3 : Int), -2, -1, 0, 1, 2, 3] do
      go s!"z ^ ({n} : Int)" (· ^ n) (z ^ n)
    go "z ^ 2 = z * z" (· ^ 2) (z * z)
    go "z ^ 3 = z * z * z" (· ^ 3) (z * z * z)
    let (r, d) ← OpenCL.withCounters (inside (fun a : CLComplex64 => ‖a‖₂²)
      (← if fp64 then pend else pure (.toDevice z)))
    check (d.kernelLaunches == (if fp64 then 5 else 0) && d.hostSyncs == 0 && d.bytesUp == 0) s!"Complex64 ‖z‖₂² at {disp z}: counters {repr d}"
    let v ← inside CLFloat64.toHost r
    check (same64 v ‖z‖₂²) s!"Complex64 ‖z‖₂² at {disp z}: {v}, host {(‖z‖₂² : Float64)}"
  IO.println s!"ScalarPow: Complex64: z ^ n for n ≤ 4, n = 7, z ^ k for -3 ≤ k < 0 and ‖z‖₂² at {zs.size} pairs of \
    special values, bit for bit{if fp64 then "" else noFp64}"

def run : IO Unit := do
  real32
  complex32
  let fp64 ← Scalar64.deviceHasFp64
  real64 fp64
  complex64 fp64
  IO.println "OpenCLTests.ScalarPow: ok"

end OpenCLTests.ScalarPow
