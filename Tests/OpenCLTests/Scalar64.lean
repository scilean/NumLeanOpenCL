/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.Scalar

/-!
# Double precision: `CLFloat64`, `CLComplex64` and `(CL Float64)^[n]`, `(CL Complex64)^[n]`

The 64-bit scalars and tensors on a device with `cl_khr_fp64` (the group is skipped, with a message, on
a device without it):

* **transfers**: `toDevice`/`toHost` of host scalars touch no counter; a pending scalar (`ofElem`) reads
  back with 1 sync, 8 (16) bytes down and 1 scalar transfer, bit for bit;
* **precision**: `(1 + 2⁻⁴⁰) - 1` on pending scalars is `2⁻⁴⁰` (zero if the device computed in `float`);
* **real operations** in every host/pending combination over normal values, ±0, subnormals, ±∞ and NaN:
  host-host results equal Lean's `Float` operations bit for bit with all counters zero; a pending
  combination is 1 launch and 1 allocation, 0 syncs and 0 bytes up. `+ - * /`, `sqrt` and the exact ones
  (`neg abs floor ceil round inv max min carg`) must give the host's bits (OpenCL rounds the basic
  `double` operations correctly; NaN iff NaN, and a zero of either sign for a zero); the elementary
  functions must be within 16 ulp (the OpenCL `double` bounds are at most 16 ulp, for `pow`), and the
  bitwise mismatches are printed;
* **complex operations**: arithmetic, `star`, `inv`, the elementary functions (with points on both sides
  of `Complex64.tan`/`tanh`'s cutoff `|y| > 20`, which differs from `Complex32`'s 10), `re`, `im`, `make`,
  `algebraMap`, `rsmul`, `npow`, `zpow`, against NumLean's `Complex64`: the algebraic ones bit for bit,
  the functions within 16 ulp per component;
* **tensors**: `Tensor.ofHost`/`toHost` round trips (one upload, one sync, `8n` / `16n` bytes),
  `x + y`, `a • x`, `Axpy.axpy`, `Tensor.matVecMul` and `Tensor.matMul` bit-identical to NumLean on
  `Float64^[…]` / `Complex64^[…]` (the reference of `Axpy.axpy`, `matVecMul` and `matMul` is NumLean's kernel
  structure `tensorRingOpsByLanes OpenCL.Tuning.current.f64` interpreted on host tensors: the instance of the device is that
  structure since 2026-11-22, whose kernels fuse and add by lanes; before, the hand-written kernels and NumLean's
  generic loop `instTensorRingOpsOfArrayType` as the reference), and `inner`, `RNorm.rnorm`
  within the fixed tree's tolerance, all with 0 syncs before the readback.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.Scalar (fnOnDevice hostFnCounters)

namespace OpenCLTests.Scalar64

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.Scalar64: {msg}")

/-- The position of `x` in the order of the finite doubles and infinities (`-0` and `+0` coincide). -/
def ordered (x : Float64) : Int :=
  let b := x.toBits
  if b >>> 63 == 1 then -Int.ofNat (b &&& 0x7fffffffffffffff).toNat else Int.ofNat b.toNat

def ulpDist (x y : Float64) : Nat := (ordered x - ordered y).natAbs

/-- `tolUlp = 0`: the same bits (NaN iff NaN, zeros of either sign agree); otherwise at most `tolUlp` ulp,
or both at most the smallest normal in magnitude (a device may flush subnormals in a library function). -/
def acceptable (tolUlp : Nat) (host dev : Float64) : Bool :=
  if host.isNaN || dev.isNaN then host.isNaN && dev.isNaN
  else if host == 0 && dev == 0 then true
  else if tolUlp == 0 then host.toBits == dev.toBits
  else
    let minNormal := Float.ofBits 0x0010000000000000
    ulpDist host dev ≤ tolUlp || (host.abs ≤ minNormal && dev.abs ≤ minNormal)

structure Stats where
  total : Nat := 0
  mismatches : Nat := 0
  maxUlp : Nat := 0
  first : Array String := #[]

def Stats.add (s : Stats) (what : String) (host dev : Float64) : Stats :=
  if host.toBits == dev.toBits || (host.isNaN && dev.isNaN) then { s with total := s.total + 1 }
  else
    { total := s.total + 1, mismatches := s.mismatches + 1,
      maxUlp := if host.isNaN || dev.isNaN then s.maxUlp else max s.maxUlp (ulpDist host dev),
      first := if s.first.size < 3 then s.first.push s!"{what}: host {host} device {dev}" else s.first }

def Stats.report (s : Stats) (label : String) : IO Unit := do
  IO.println s!"Scalar64: {label}: {s.total} results, {s.mismatches} bitwise mismatches, max {s.maxUlp} ulp"
  for m in s.first do IO.println s!"  mismatch {m}"

def values : Array Float64 :=
  #[0, Float.ofBits 0x8000000000000000, 1, -1, 0.1, -3.75, 1e-3, 123456.789, 3, 1.0000000000001,
    Float.ofBits 1, Float.ofBits 0x000fffffffffffff, Float.ofBits 0x0010000000000000, Float.ofBits 0x8000000000000001,
    1e-300, 1e300, Float.ofBits 0x7fefffffffffffff, Float.ofBits 0x7ff0000000000000,
    Float.ofBits 0xfff0000000000000, Float.ofBits 0x7ff8000000000000, 0.7071067811865476, 2.5, -0.5, 700.5]

/-- Element `i` of a device buffer as a pending scalar. -/
def pendingAt (xs : CLBuffer Float64) (i : Nat) : CLFloat64 :=
  if h : i < xs.size then CLFloat64.ofElem xs i h else 0

def pendingAtC (xs : CLBuffer Complex64) (i : Nat) : CLComplex64 :=
  if h : i < xs.size then CLComplex64.ofElem xs i h else 0

/-- One scalar kernel: 1 launch, no sync, no bytes; 1 allocation, or 0 when an exclusive pending operand
is overwritten in place (design rule 4). -/
def pendingOk (d : OpenCL.Counters) : Bool :=
  d.kernelLaunches == 1 && d.hostSyncs == 0 && d.bytesUp == 0 && d.bytesDown == 0 && d.allocations ≤ 1

def transfers : IO Unit := do
  let (v, d) ← OpenCL.withCounters (inside (fun x : Float64 => CLFloat64.toHost (CLFloat64.toDevice x)) 0.1)
  check (d == {} && v.toBits == (0.1 : Float64).toBits) s!"host round trip {v} {repr d}"
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray values)
  for i in [0:values.size] do
    let p ← inside (fun xs => pendingAt xs i) xs
    let (v, d) ← OpenCL.withCounters (inside CLFloat64.toHost p)
    check (d == { hostSyncs := 1, bytesDown := 8, scalarTransfers := 1 }) s!"pending read counters {repr d}"
    check (v.toBits == values[i]!.toBits) s!"pending read {i}: {v.toBits} != {values[i]!.toBits}"
  let z : Complex64 := ⟨0.1, -2.5⟩
  let zs ← inside CLBuffer.ofBuffer (Buffer.ofArray #[z])
  let pz ← inside (fun zs => pendingAtC zs 0) zs
  let (w, d) ← OpenCL.withCounters (inside CLComplex64.toHost pz)
  check (d == { hostSyncs := 1, bytesDown := 16, scalarTransfers := 1 }) s!"pending complex read counters {repr d}"
  check (w.re.toBits == z.re.toBits && w.im.toBits == z.im.toBits) "pending complex read"

def precision : IO Unit := do
  let tiny : Float64 := Float.ofBits 0x3d70000000000000  -- 2⁻⁴⁰
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray #[1 + tiny, (1 : Float64)])
  let a ← inside (fun xs => pendingAt xs 0) xs
  let b ← inside (fun xs => pendingAt xs 1) xs
  let r ← inside (fun p : CLFloat64 × CLFloat64 => p.1 - p.2) (a, b)
  let v ← inside CLFloat64.toHost r
  check (v.toBits == tiny.toBits) s!"(1 + 2⁻⁴⁰) - 1 on the device is {v}, expected 2⁻⁴⁰: not double precision"
  IO.println s!"Scalar64: (1 + 2⁻⁴⁰) - 1 on the device = 2^{Float.log2 v} (double precision)"

def binop (xs : CLBuffer Float64) (name : String) (tol : Nat) (dev : CLFloat64 → CLFloat64 → CLFloat64)
    (host : Float64 → Float64 → Float64) (fn : Bool := false) : IO Unit := do
  let onDev ← fnOnDevice
  let mut st : Stats := {}
  for i in [0:values.size] do
    for j in [0:values.size] do
      let x := values[i]!
      let y := values[j]!
      let want := host x y
      for (pa, pb) in [(false, false), (false, true), (true, false), (true, true)] do
        let a ← if pa then inside (fun xs => pendingAt xs i) xs else pure (CLFloat64.toDevice x)
        let b ← if pb then inside (fun xs => pendingAt xs j) xs else pure (CLFloat64.toDevice y)
        let (r, d) ← OpenCL.withCounters (inside (fun p : CLFloat64 × CLFloat64 => dev p.1 p.2) (a, b))
        let v ← inside CLFloat64.toHost r
        let tag := s!"{name} {x} {y} pending=({pa},{pb})"
        if fn && !onDev then
          -- an elementary function on the host: pending operands read back, the host function's bits
          let reads := (if pa then 1 else 0) + (if pb then 1 else 0)
          check (d == hostFnCounters reads 8) s!"{tag}: host function counters {repr d}"
          check (v.toBits == want.toBits || (v.isNaN && want.isNaN)) s!"{tag}: host function {v} != {want}"
        else if !pa && !pb && !fn then
          check (d == {}) s!"{tag}: host-host counters {repr d}"
          check (v.toBits == want.toBits || (v.isNaN && want.isNaN)) s!"{tag}: host-host {v} != {want}"
        else
          check (pendingOk d) s!"{tag}: counters {repr d}"
          check (acceptable tol want v) s!"{tag}: device {v}, host {want} (tolerance {tol} ulp)"
          st := st.add tag want v
  st.report name

def unop (xs : CLBuffer Float64) (name : String) (tol : Nat) (dev : CLFloat64 → CLFloat64)
    (host : Float64 → Float64) (fn : Bool := false) : IO Unit := do
  let onDev ← fnOnDevice
  let mut st : Stats := {}
  for i in [0:values.size] do
    let x := values[i]!
    let want := host x
    let (r, d) ← OpenCL.withCounters (inside dev (CLFloat64.toDevice x))
    let v ← inside CLFloat64.toHost r
    if fn && onDev then
      -- `NUMLEAN_OPENCL_SCALAR_FN=device`: on the device for a host operand too
      check (pendingOk d) s!"{name} {x} host counters {repr d}"
      check (acceptable tol want v) s!"{name} {x} host: device {v}, host {want} (tolerance {tol} ulp)"
    else
      check (d == {} && (v.toBits == want.toBits || (v.isNaN && want.isNaN))) s!"{name} {x} host: {v} {repr d}"
    let p ← inside (fun xs => pendingAt xs i) xs
    let (r, d) ← OpenCL.withCounters (inside dev p)
    let v ← inside CLFloat64.toHost r
    if fn && !onDev then
      check (d == hostFnCounters 1 8) s!"{name} {x} pending, host function counters {repr d}"
      check (v.toBits == want.toBits || (v.isNaN && want.isNaN)) s!"{name} {x} pending, host function: {v} != {want}"
    else
      check (pendingOk d) s!"{name} {x} pending counters {repr d}"
      check (acceptable tol want v) s!"{name} {x}: device {v}, host {want} (tolerance {tol} ulp)"
      st := st.add s!"{name} {x}" want v
  st.report name

def realOps : IO Unit := do
  let xs ← inside CLBuffer.ofBuffer (Buffer.ofArray values)
  binop xs "add" 0 (· + ·) (· + ·)
  binop xs "sub" 0 (· - ·) (· - ·)
  binop xs "mul" 0 (· * ·) (· * ·)
  binop xs "div" 0 (· / ·) (· / ·)
  binop xs "max" 0 CLFloat64.max (fun x y => ROps.max x y)
  binop xs "min" 0 CLFloat64.min (fun x y => ROps.min x y)
  binop xs "pow" 16 CLFloat64.pow Float.pow (fn := true)
  binop xs "atan2" 16 CLFloat64.atan2 Float.atan2 (fn := true)
  unop xs "neg" 0 (- ·) (- ·)
  unop xs "abs" 0 CLFloat64.abs Float.abs
  unop xs "sqrt" 0 CLFloat64.sqrt Float.sqrt
  unop xs "inv" 0 CLFloat64.inv (fun x => x⁻¹)
  unop xs "floor" 0 CLFloat64.floor NumLean.Float64.exactFloor
  unop xs "ceil" 0 CLFloat64.ceil NumLean.Float64.exactCeil
  unop xs "round" 0 CLFloat64.round NumLean.Float64.exactRound
  unop xs "carg" 0 CLFloat64.carg (fun x => RCOps.carg (R := Float64) x)
  unop xs "exp" 16 CLFloat64.exp Float.exp (fn := true)
  unop xs "log" 16 CLFloat64.log Float.log (fn := true)
  unop xs "sin" 16 CLFloat64.sin Float.sin (fn := true)
  unop xs "cos" 16 CLFloat64.cos Float.cos (fn := true)
  unop xs "tan" 16 CLFloat64.tan Float.tan (fn := true)
  unop xs "sinh" 16 CLFloat64.sinh Float.sinh (fn := true)
  unop xs "cosh" 16 CLFloat64.cosh Float.cosh (fn := true)
  unop xs "tanh" 16 CLFloat64.tanh Float.tanh (fn := true)
  unop xs "asin" 16 CLFloat64.asin Float.asin (fn := true)
  unop xs "acos" 16 CLFloat64.acos Float.acos (fn := true)
  unop xs "atan" 16 CLFloat64.atan Float.atan (fn := true)
  unop xs "asinh" 16 CLFloat64.asinh Float.asinh (fn := true)
  unop xs "acosh" 16 CLFloat64.acosh Float.acosh (fn := true)
  unop xs "atanh" 16 CLFloat64.atanh Float.atanh (fn := true)
  unop xs "exp2" 16 CLFloat64.exp2 Float.exp2 (fn := true)
  unop xs "log2" 16 CLFloat64.log2 Float.log2 (fn := true)
  unop xs "log10" 16 CLFloat64.log10 Float.log10 (fn := true)
  unop xs "cbrt" 16 CLFloat64.cbrt Float.cbrt (fn := true)

def complexes : Array Complex64 :=
  #[⟨0, 0⟩, ⟨1, 0⟩, ⟨0, 1⟩, ⟨-1.5, 2.25⟩, ⟨0.1, -0.7⟩, ⟨3, 4⟩, ⟨-2, -0.5⟩, ⟨1e-200, 1e-200⟩,
    -- both sides of the tan/tanh cutoff of `Complex64` (`|y| > 20`; `Complex32` switches at 10)
    ⟨0.3, 15⟩, ⟨15, 0.3⟩, ⟨0.3, -25⟩, ⟨-25, 0.3⟩, ⟨1.0000000000001, 0.9999999999999⟩]

/-- Per component within `tol` ulp; with `tol = 0` the same bits. `tol ≥ 1000` means a normwise check
instead: `|got - want| ≤ 2⁻⁴⁰·|want|` per component (for `pow = exp (w · log z)`, whose small component
loses relative accuracy near the branch cut). -/
def accC (tol : Nat) (want got : Complex64) : Bool :=
  if tol ≥ 1000 then
    let m := (want.re * want.re + want.im * want.im).sqrt
    let ok (a b : Float64) := (a.isNaN && b.isNaN) || a == b || (a - b).abs ≤ 9.094947017729282e-13 * m
    ok want.re got.re && ok want.im got.im
  else acceptable tol want.re got.re && acceptable tol want.im got.im

def cunop (zs : CLBuffer Complex64) (name : String) (tol : Nat) (dev : CLComplex64 → CLComplex64)
    (host : Complex64 → Complex64) (fn : Bool := false) : IO Unit := do
  let onDev ← fnOnDevice
  let mut st : Stats := {}
  for i in [0:complexes.size] do
    let z := complexes[i]!
    let want := host z
    let p ← inside (fun zs => pendingAtC zs i) zs
    let (r, d) ← OpenCL.withCounters (inside dev p)
    let v ← inside CLComplex64.toHost r
    if fn && !onDev then
      -- a function of elementary functions on the host: the pending operand read back, the host function's bits
      check (d == hostFnCounters 1 16) s!"{name} pending, host function counters {repr d}"
      check ((v.re.toBits == want.re.toBits || (v.re.isNaN && want.re.isNaN)) &&
        (v.im.toBits == want.im.toBits || (v.im.isNaN && want.im.isNaN)))
        s!"{name} ⟨{z.re}, {z.im}⟩ pending, host function: ⟨{v.re}, {v.im}⟩, host ⟨{want.re}, {want.im}⟩"
    else
      check (pendingOk d) s!"{name} pending counters {repr d}"
      check (accC tol want v) s!"{name} ⟨{z.re}, {z.im}⟩: device ⟨{v.re}, {v.im}⟩, host ⟨{want.re}, {want.im}⟩"
      st := (st.add s!"{name} re" want.re v.re).add s!"{name} im" want.im v.im
    -- host operand: the host function itself, or with `NUMLEAN_OPENCL_SCALAR_FN=device` the device's function
    let hv ← inside CLComplex64.toHost (← inside dev (CLComplex64.toDevice z))
    if fn && onDev then
      check (accC tol want hv) s!"{name} host operand on the device: ⟨{hv.re}, {hv.im}⟩, host ⟨{want.re}, {want.im}⟩"
    else
      check (hv.re.toBits == want.re.toBits || (hv.re.isNaN && want.re.isNaN)) s!"{name} host path"
  st.report s!"complex {name}"

def cbinop (zs : CLBuffer Complex64) (name : String) (tol : Nat) (dev : CLComplex64 → CLComplex64 → CLComplex64)
    (host : Complex64 → Complex64 → Complex64) (fn : Bool := false) : IO Unit := do
  let onDev ← fnOnDevice
  let mut st : Stats := {}
  for i in [0:complexes.size] do
    for j in [0:complexes.size] do
      let want := host complexes[i]! complexes[j]!
      let a ← inside (fun zs => pendingAtC zs i) zs
      let (r, d) ← OpenCL.withCounters (inside (fun p : CLComplex64 × CLComplex64 => dev p.1 p.2)
        (a, CLComplex64.toDevice complexes[j]!))
      let v ← inside CLComplex64.toHost r
      if fn && !onDev then
        check (d == hostFnCounters 1 16) s!"{name} {i} {j} host function counters {repr d}"
        check ((v.re.toBits == want.re.toBits || (v.re.isNaN && want.re.isNaN)) &&
          (v.im.toBits == want.im.toBits || (v.im.isNaN && want.im.isNaN)))
          s!"{name} {i} {j} host function: ⟨{v.re}, {v.im}⟩, host ⟨{want.re}, {want.im}⟩"
      else
        check (pendingOk d) s!"{name} pending counters {repr d}"
        check (accC tol want v) s!"{name} {i} {j}: device ⟨{v.re}, {v.im}⟩, host ⟨{want.re}, {want.im}⟩"
        st := (st.add s!"{name} re" want.re v.re).add s!"{name} im" want.im v.im
  st.report s!"complex {name}"

def complexOps : IO Unit := do
  let zs ← inside CLBuffer.ofBuffer (Buffer.ofArray complexes)
  cbinop zs "add" 0 (· + ·) (· + ·)
  cbinop zs "sub" 0 (· - ·) (· - ·)
  cbinop zs "mul" 0 (· * ·) (· * ·)
  cbinop zs "div" 0 (· / ·) (· / ·)
  cbinop zs "pow" 1000 CLComplex64.pow Complex64.pow (fn := true)
  cunop zs "neg" 0 (- ·) (- ·)
  cunop zs "inv" 0 (·⁻¹) (·⁻¹)
  cunop zs "star" 0 Star.star Star.star
  cunop zs "npow 13" 0 (CLComplex64.npow 13) (· ^ (13 : Nat))
  cunop zs "zpow -3" 0 (CLComplex64.zpow (-3)) (· ^ (-3 : Int))
  cunop zs "exp" 16 CLComplex64.exp Complex64.exp (fn := true)
  cunop zs "log" 16 CLComplex64.log Complex64.log (fn := true)
  cunop zs "sqrt" 16 CLComplex64.sqrt Complex64.sqrt
  cunop zs "sin" 16 CLComplex64.sin Complex64.sin (fn := true)
  cunop zs "cos" 16 CLComplex64.cos Complex64.cos (fn := true)
  cunop zs "tan" 16 CLComplex64.tan Complex64.tan (fn := true)
  cunop zs "sinh" 16 CLComplex64.sinh Complex64.sinh (fn := true)
  cunop zs "cosh" 16 CLComplex64.cosh Complex64.cosh (fn := true)
  cunop zs "tanh" 16 CLComplex64.tanh Complex64.tanh (fn := true)
  -- complex to real and back
  for i in [0:complexes.size] do
    let z := complexes[i]!
    let p ← inside (fun zs => pendingAtC zs i) zs
    let re ← inside CLFloat64.toHost (← inside CLComplex64.re p)
    let im ← inside CLFloat64.toHost (← inside CLComplex64.im p)
    check (re.toBits == z.re.toBits && im.toBits == z.im.toBits) s!"re/im {i}"
    let ab ← inside CLFloat64.toHost (← inside CLComplex64.abs p)
    check (acceptable 16 (Complex64.abs z) ab) s!"abs {i}: {ab} vs {Complex64.abs z}"
    let ar ← inside CLFloat64.toHost (← inside CLComplex64.arg p)
    check (acceptable 16 (Complex64.arg z) ar) s!"arg {i}: {ar} vs {Complex64.arg z}"
    let reP ← inside CLComplex64.re p
    let imP ← inside CLComplex64.im p
    let mk ← inside CLComplex64.toHost (← inside (fun q : CLFloat64 × CLFloat64 => CLComplex64.make q.1 q.2) (reP, imP))
    check (mk.re.toBits == z.re.toBits && mk.im.toBits == z.im.toBits) s!"make {i}"
    let am ← inside CLComplex64.toHost (← inside CLComplex64.algebraMap reP)
    check (am.re.toBits == z.re.toBits && am.im == 0) s!"algebraMap {i}"
    let rs ← inside CLComplex64.toHost (← inside (fun q : CLFloat64 × CLComplex64 => CLComplex64.rsmul q.1 q.2) (imP, p))
    let want : Complex64 := z.im • z
    check (rs.re.toBits == want.re.toBits && rs.im.toBits == want.im.toBits) s!"rsmul {i}"
  IO.println "Scalar64: complex re, im, abs, arg, make, algebraMap, rsmul: ok"

/-- Bit equality of two host tensors' storage. -/
def sameData {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] (a b : Buffer K) : Bool :=
  OpenCLTests.CLBuffer.sameElems a b

def f64Data (n seed : Nat) : Float64^[n] :=
  Tensor.ofFn fun i => ((((i.val + seed) * 7919) % 2001).toFloat - 1000.0) * 0.013700000000000001

def c64Data (n seed : Nat) : Complex64^[n] :=
  Tensor.ofFn fun i => ⟨(f64Data n seed)[i], (f64Data n (seed + 17))[i] * 0.5⟩

def tensors : IO Unit := do
  let n := 1000
  let xH := f64Data n 0
  let yH := f64Data n 1
  -- round trip
  let (x, d) ← OpenCL.withCounters (inside (fun t => (Tensor.ofHost t : (CL Float64)^[n])) xH)
  check (d == { allocations := 1, bytesUp := 8 * n }) s!"ofHost counters {repr d}"
  let (back, d) ← OpenCL.withCounters (inside (fun t => (Tensor.toHost t : Float64^[n])) x)
  check (d == { hostSyncs := 1, bytesDown := 8 * n }) s!"toHost counters {repr d}"
  check (sameData back.data xH.data) "round trip"
  let y : (CL Float64)^[n] ← inside Tensor.ofHost yH
  let expect (label : String) (got : (CL Float64)^[n]) (want : Float64^[n]) : IO Unit := do
    let g : Float64^[n] ← inside Tensor.toHost got
    check (sameData g.data want.data) s!"{label}: not bit-identical to NumLean on Float64^[n]"
  let (s, d) ← OpenCL.withCounters (inside (fun p : (CL Float64)^[n] × (CL Float64)^[n] => p.1 + p.2) (x, y))
  check (d.hostSyncs == 0 && d.bytesDown == 0) s!"x + y counters {repr d}"
  expect "x + y" s (xH + yH)
  expect "a • x" (← inside (fun t : (CL Float64)^[n] => (2.5000000000000004 : CLFloat64) • t) x)
    ((2.5000000000000004 : Float64) • xH)
  expect "axpy" (← inside (fun p : (CL Float64)^[n] × (CL Float64)^[n] => Axpy.axpy (3.1 : CLFloat64) p.1 p.2) (x, y))
    (letI : TensorRingOps (Buffer Float64) Float64 := KernelLang.tensorRingOpsByLanes OpenCL.Tuning.current.f64; Axpy.axpy (3.1 : Float64) xH yH)
  -- inner and rnorm: the fixed tree, within a loose relative tolerance of the sequential host result
  let ip ← inside (fun p : (CL Float64)^[n] × (CL Float64)^[n] => inner (CL Float64) p.1 p.2) (x, y)
  let iv ← inside CLFloat64.toHost ip
  let iw := inner Float64 xH yH
  check ((iv - iw).abs ≤ 1e-12 * (iw.abs + 1)) s!"inner: device {iv}, host {iw}"
  let rp ← inside (fun t : (CL Float64)^[n] => RNorm.rnorm t) x
  let rv ← inside CLFloat64.toHost rp
  let rw := RNorm.rnorm xH
  check ((rv - rw).abs ≤ 1e-12 * rw) s!"rnorm: device {rv}, host {rw}"
  IO.println s!"Scalar64: inner device {iv} host {iw} ({ulpDist iv iw} ulp); rnorm device {rv} host {rw} ({ulpDist rv rw} ulp)"
  -- matrices: matVecMul and matMul, the kernels of the instance interpreted on the host
  let m := 37
  let k := 53
  let AH : Float64^[m, k] := Tensor.ofFn fun (i, j) => (f64Data (m * k) 3)[(⟨i.val * k + j.val, by omega⟩ : Fin (m * k))]
  let vH : Float64^[k] := f64Data k 5
  let A : (CL Float64)^[m, k] ← inside Tensor.ofHost AH
  let v : (CL Float64)^[k] ← inside Tensor.ofHost vH
  let mv ← inside (fun p : (CL Float64)^[m, k] × (CL Float64)^[k] => Tensor.matVecMul p.1 p.2) (A, v)
  let mvH : Float64^[m] ← inside Tensor.toHost mv
  check (sameData mvH.data (letI : TensorRingOps (Buffer Float64) Float64 := KernelLang.tensorRingOpsByLanes OpenCL.Tuning.current.f64; Tensor.matVecMul AH vH).data) "matVecMul: not bit-identical"
  let BH : Float64^[k, m] := Tensor.ofFn fun (i, j) => (f64Data (m * k) 9)[(⟨i.val * m + j.val, by omega⟩ : Fin (m * k))]
  let B : (CL Float64)^[k, m] ← inside Tensor.ofHost BH
  let mm ← inside (fun p : (CL Float64)^[m, k] × (CL Float64)^[k, m] => Tensor.matMul p.1 p.2) (A, B)
  let mmH : Float64^[m, m] ← inside Tensor.toHost mm
  check (sameData mmH.data (letI : TensorRingOps (Buffer Float64) Float64 := KernelLang.tensorRingOpsByLanes OpenCL.Tuning.current.f64; Tensor.matMul AH BH).data) "matMul: not bit-identical"
  -- complex tensors
  let zH := c64Data n 0
  let wH := c64Data n 2
  let z : (CL Complex64)^[n] ← inside Tensor.ofHost zH
  let w : (CL Complex64)^[n] ← inside Tensor.ofHost wH
  let (zb, d) ← OpenCL.withCounters (inside (fun t => (Tensor.toHost t : Complex64^[n])) z)
  check (d == { hostSyncs := 1, bytesDown := 16 * n } && sameData zb.data zH.data) s!"complex round trip {repr d}"
  let zs ← inside (fun p : (CL Complex64)^[n] × (CL Complex64)^[n] => p.1 + p.2) (z, w)
  let zsH : Complex64^[n] ← inside Tensor.toHost zs
  check (sameData zsH.data (zH + wH).data) "complex x + y"
  let za ← inside (fun p : (CL Complex64)^[n] × (CL Complex64)^[n] =>
    Axpy.axpy (CLComplex64.toDevice ⟨0.5, -1.25⟩) p.1 p.2) (z, w)
  let zaH : Complex64^[n] ← inside Tensor.toHost za
  check (sameData zaH.data (Axpy.axpy (⟨0.5, -1.25⟩ : Complex64) zH wH).data) "complex axpy"
  IO.println "Scalar64: tensors (round trips, x + y, a • x, axpy, matVecMul, matMul, complex): ok"

/-- Whether the selected device has double precision (`OpenCL.deviceInfo`). -/
def deviceHasFp64 : IO Bool := do
  let info ← OpenCL.deviceInfo
  return (info.splitOn "fp64 (double precision): yes").length > 1

def run : IO Unit := do
  unless ← deviceHasFp64 do
    IO.println "OpenCLTests.Scalar64: skipped (the device has no double precision)"
    return
  transfers
  precision
  realOps
  complexOps
  tensors
  IO.println "OpenCLTests.Scalar64: ok"

end OpenCLTests.Scalar64
