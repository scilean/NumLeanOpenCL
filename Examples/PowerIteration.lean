/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL

/-!
# Power iteration on `(CL Float32)^[n]`, with one sync per reported iterate

`lake exe powerIteration [n [iterations [interval]]]` (defaults `1024 200 20`) runs the power method
`x ← A x / ‖A x‖` for a symmetric `n × n` matrix with a known dominant eigenvalue, on the GPU, with
NumLean's normal API only:

```
y := Tensor.matVecMul A x                       -- (CL Float32)^[n]
λ := inner (CL Float32) x y                     -- Rayleigh quotient of x: xᵀ A x, since ‖x‖ = 1
x := (RNorm.rnorm y)⁻¹ • y                      -- normalisation
```

**The matrix.** `A = H D H` with the Householder reflection `H = I − 2vvᵀ` (`‖v‖ = 1`) and the diagonal `D`:
the eigenvalues of `A` are the entries of `D`, `2.0` (dominant, eigenvector `H e₀`), then `1.8` and entries in
`[-1, 1]`. The ratio of the two largest is `0.9`, so the iterate converges like `0.9ᵏ` and the Rayleigh quotient
like `0.81ᵏ`. `A = D − 2 v wᵀ − 2 w vᵀ + 4 (vᵀw) v vᵀ` with `w = D v` is formed in `O(n²)` on the host (in
`Float`, rounded to `Float32` entry by entry, symmetric by construction), `A` and the start vector are uploaded
once with `Tensor.ofHost` (one bulk transfer each). `Tensor.ofFn` on device tensors would be the per-element
path and is never used.

**The sync model.** A device scalar is either known on the host or *pending*: the result of a device command.
`inner (CL Float32) x y` returns a pending scalar (two kernels, no wait). `RNorm.rnorm y = sqrt (re ⟪y, y⟫)`
is a pending dot followed by one-work-item kernels for `re` (the identity) and `sqrt`; `⁻¹` is one more such
kernel; `s • y` passes the pending `s` to the scaling kernel as a kernel argument, so nothing waits for it. The
whole step `y ↦ ‖y‖⁻¹ y` therefore stays on the device and enqueues commands: the host runs ahead of the device,
only limited by what it enqueues. The one thing that waits is *observing* a pending scalar: `OpenCLType.toHost`
is a blocking read of four bytes (one sync, counted, never memoised). The loop reads the Rayleigh quotient once
every `interval` iterations (and at the last one): `hostSyncs` of the counted loop is exactly the number of
reported iterates, and the program exits with code 1 otherwise. `y` is exclusive at its last use and the pending
scalars are consumed in place, so an iteration allocates only the output of `matVecMul`, the two partial-sum
buffers of the dot and nothing else (the numbers are printed).

**Checks.** The final `λ` is compared with the known eigenvalue `2.0` (absolute tolerance `2·10⁻⁴`, which covers the rounding of `A` to `Float32` and
the `Float32` Rayleigh quotient) and with the same iteration on `Float32^[n]` on the host (absolute
tolerance `10⁻⁴`: the device sums in a tree and NumLean's host sums sequentially, so the two are not
bit-identical). The eigenvector error `min ‖x ∓ u‖∞` is printed.
-/

open NumLean Tensor

namespace PowerIteration

abbrev Vec (n : Nat) := (CL Float32)^[n]
abbrev Mat (m n : Nat) := (CL Float32)^[m, n]

/-- The eigenvalues: `2.0`, `1.8` and then entries in `[-1, 1]`. -/
def diagEntry (k : Nat) : Float :=
  if k == 0 then 2.0 else if k == 1 then 1.8 else (((k * 37) % 201).toFloat - 100.0) / 100.0

/-- The problem: `A = H D H`, the start vector and the dominant eigenvector `u = H e₀`. -/
structure Problem (n : Nat) where
  A : Float32^[n, n]
  x0 : Float32^[n]
  u : Array Float

def mkProblem (n : Nat) : Problem n :=
  let raw : Array Float := Array.ofFn (n := n) fun i => 1.0 + 0.5 * Float.sin (0.7 * i.val.toFloat)
  let nv := (raw.foldl (fun s a => s + a * a) 0).sqrt
  let v : Array Float := raw.map (· / nv)
  let w : Array Float := Array.ofFn (n := n) fun i => diagEntry i.val * v[i.val]!
  let s := (Array.range n).foldl (fun acc i => acc + v[i]! * w[i]!) 0
  let entry (i j : Nat) : Float32 :=
    let (i, j) := if i ≤ j then (i, j) else (j, i)
    (((if i == j then diagEntry i else 0) - 2 * v[i]! * w[j]! - 2 * w[i]! * v[j]! + 4 * s * v[i]! * v[j]!).toFloat32)
  let x0raw : Array Float := Array.ofFn (n := n) fun i => 1.0 + 0.3 * Float.cos (i.val.toFloat)
  let nx := (x0raw.foldl (fun s a => s + a * a) 0).sqrt
  { A := Tensor.ofFn fun ij => entry ij.1.val ij.2.val
    x0 := Tensor.ofFn fun i => (x0raw[i.val]! / nx).toFloat32
    u := Array.ofFn (n := n) fun i => (if i.val == 0 then 1.0 else 0.0) - 2 * v[i.val]! * v[0]! }

/-- One step on the device: `y = A x`, the Rayleigh quotient `xᵀ y` (only when `report`), `y / ‖y‖`. No sync. -/
def stepDevice {n : Nat} (A : Mat n n) (x : Vec n) (report : Bool) : Vec n × Option (CL Float32) :=
  let y : Vec n := Tensor.matVecMul A x
  let lam : Option (CL Float32) := if report then some (inner (CL Float32) x y) else none
  let nrm : CL Float32 := RNorm.rnorm y
  (nrm⁻¹ • y, lam)

/-- The same step on the host. -/
def stepHost {n : Nat} (A : Float32^[n, n]) (x : Float32^[n]) : Float32^[n] × Float32 :=
  let y : Float32^[n] := Tensor.matVecMul A x
  let lam : Float32 := inner Float32 x y
  let nrm : Float32 := RNorm.rnorm y
  (nrm⁻¹ • y, lam)

/-- `f a`, evaluated when the action runs: `a` passes through an `IO.Ref`, so that the compiler cannot move the pure
`f a` out of an enclosing `OpenCL.withCounters` (it would otherwise float it before the action). The loop below
needs no such trick: its state changes every iteration. -/
@[noinline] def inside {α β : Type} (f : α → β) (a : α) : IO β := do
  let r ← IO.mkRef a
  return f (← r.get)

def pretty (c : OpenCL.Counters) : String :=
  s!"launches={c.kernelLaunches} allocations={c.allocations} hostSyncs={c.hostSyncs} bytesUp={c.bytesUp} bytesDown={c.bytesDown} scalarTransfers={c.scalarTransfers}"

def isReport (iters every k : Nat) : Bool := k % every == 0 || k == iters

def run (n iters every : Nat) : IO UInt32 := do
  let p := mkProblem n
  let lamTrue : Float32 := 2.0
  IO.println s!"power iteration: n = {n}, {iters} iterations, a report every {every}; dominant eigenvalue {lamTrue}, second {diagEntry 1}"
  -- one upload of each
  let A : Mat n n ← pure (Tensor.ofHost p.A)
  let x0 : Vec n ← pure (Tensor.ofHost p.x0)
  -- one iteration of each kind, counted (also builds the kernels before the timed loop)
  let (r1, dPlain) ← OpenCL.withCounters (inside (fun x => (stepDevice A x false).1) x0)
  let (r2, dRep) ← OpenCL.withCounters (inside (fun x => (stepDevice A x true).1) x0)
  -- wait for both, so that the timed loop does not include them
  for r in [r1, r2] do
    let m ← inside (fun (t : Vec n) => (Tensor.toHost (X := Float32) t : Float32^[n]).data.size) r
    if m != n then throw (IO.userError "unexpected size")
  IO.println s!"one iteration without a report: {pretty dPlain}"
  IO.println s!"one iteration with a report (+ inner): {pretty dRep}"
  -- the counted loop
  let nReports := (List.range iters).foldl (fun c k => if isReport iters every (k + 1) then c + 1 else c) 0
  let t0 ← IO.monoMsNow
  let ((xF, lams), d) ← OpenCL.withCounters do
    let mut x := x0
    let mut lams : Array Float32 := #[]
    for k in [1:iters + 1] do
      let rep := isReport iters every k
      let (x', lam?) := stepDevice A x rep
      x := x'
      if let some lam := lam? then
        let l : Float32 := OpenCLType.toHost lam   -- the only sync of the loop
        IO.println s!"  iterate {k}: lambda = {l}   error {(l - lamTrue).toFloat.abs}"
        lams := lams.push l
    pure (x, lams)
  let t1 ← IO.monoMsNow
  IO.println s!"loop counters: {pretty d}"
  IO.println s!"reported iterates: {nReports}, hostSyncs: {d.hostSyncs}"
  IO.println s!"device loop (including the last sync): {t1 - t0} ms"
  -- the same iteration on the host
  let h0 ← IO.monoMsNow
  let mut xh := p.x0
  let mut lamHost : Float32 := 0
  for _ in [1:iters + 1] do
    let (x', l) := stepHost p.A xh
    xh := x'
    lamHost := l
  let h1 ← IO.monoMsNow
  IO.println s!"host loop (Float32^[n]): {h1 - h0} ms"
  -- the checks
  let lamDev := lams.back!
  let errTrue := (lamDev - lamTrue).toFloat.abs
  let errHost := (lamDev - lamHost).toFloat.abs
  let back : Float32^[n] := Tensor.toHost xF
  let xs := back.data.toArray.map (·.toFloat)
  let errVec (sgn : Float) : Float :=
    (Array.range n).foldl (fun m i => max m (xs[i]! - sgn * p.u[i]!).abs) 0
  IO.println s!"final lambda (device) {lamDev}, host {lamHost}, known {lamTrue}"
  IO.println s!"|device - known| = {errTrue} (tolerance 2e-4), |device - host| = {errHost} (tolerance 1e-4), eigenvector error {min (errVec 1) (errVec (-1))}"
  let mut ok := true
  if d.hostSyncs != nReports then
    IO.eprintln s!"FAILED: {d.hostSyncs} syncs for {nReports} reported iterates"
    ok := false
  if errTrue > 2e-4 then
    IO.eprintln "FAILED: the device eigenvalue is outside the tolerance of the known one"
    ok := false
  if errHost > 1e-4 then
    IO.eprintln "FAILED: the device eigenvalue is outside the tolerance of the host iteration"
    ok := false
  return if ok then 0 else 1

end PowerIteration

def main (args : List String) : IO UInt32 := do
  let arg (i : Nat) (default : Nat) : Nat := (args[i]? >>= String.toNat?).getD default
  let n := arg 0 1024
  let iters := arg 1 200
  let every := arg 2 20
  if n < 2 || iters == 0 || every == 0 then
    IO.eprintln "usage: powerIteration [n (>= 2) [iterations (>= 1) [interval (>= 1)]]]"
    return 2
  PowerIteration.run n iters every
