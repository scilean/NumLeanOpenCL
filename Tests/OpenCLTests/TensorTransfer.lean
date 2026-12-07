/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer

/-!
# `Tensor.toHost` and `Tensor.ofHost`: bulk transfers

`CL (Float32^[n]) = (CL Float32)^[n]` and the nested and complex versions hold by `rfl`, the
instance `OpenCLType (Float32^[n]) _` is found, and round trips at `n = 0, 1, 4096, 10^6` (scalars)
and `n = 0, 1, 100` (nested `((Float32^[3])^[n]`) have the exact counters of one transfer each:

* `ofHost`: 1 allocation and the bytes up (nothing for size 0), 0 syncs;
* `toHost`: 1 sync and the bytes down (nothing for size 0), 0 uploads;
* `x[i]` on the device tensor: a device scalar, 1 allocation, 0 syncs.

Contents are compared bitwise (NaN and -0 included).
-/

open NumLean

section Checks

example (n : Nat) : CL (Float32^[n]) = (CL Float32)^[n] := rfl
example (n : Nat) : CL (Complex32^[n]) = (CL Complex32)^[n] := rfl
example (n : Nat) : CL ((Float32^[3])^[n]) = ((CL Float32)^[3])^[n] := rfl
example (n : Nat) : OpenCLType (Float32^[n]) ((CL Float32)^[n]) := inferInstance
example (n : Nat) : OpenCLType (Complex32^[n]) ((CL Complex32)^[n]) := inferInstance
example (n : Nat) : OpenCLType ((Float32^[3])^[n]) (((CL Float32)^[3])^[n]) := inferInstance

#synth OpenCLType (Float32^[5]) _
#synth OpenCLType (Complex32^[5]) _
#synth OpenCLType ((Float32^[3])^[5]) _

-- the round trips through the class
example (n : Nat) (x : Float32^[n]) :
    OpenCLType.toHost (OpenCLType.toDevice x : (CL Float32)^[n]) = x := by simp
example (n : Nat) (y : (CL Float32)^[n]) :
    OpenCLType.toDevice (OpenCLType.toHost (K := Float32^[n]) y) = y := by simp

end Checks

namespace OpenCLTests.TensorTransfer

open OpenCLTests.CLBuffer (inside sameElems)

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.TensorTransfer: {msg}")

/-- One upload and one download of `hx`, with the exact counters, and the round trip through the
class `OpenCLType`. -/
def transfer {X XCL I K KCL : Type} {n nX nI : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL]
    [CLScalar K KCL] [OpenCLType X XCL] [HasDefaultFlatRepr X (Buffer K)]
    [HasFlatRepr X (Buffer K) nX] [HasDefaultFlatRepr XCL (CLBuffer K)]
    [HasFlatRepr XCL (CLBuffer K) nX] [IndexType I nI] (label : String) (hx : Tensor X I) :
    IO Unit := do
  let bytes := n * (nI * nX)
  let k := if bytes == 0 then 0 else 1
  let (dx, d) ← OpenCL.withCounters (inside (fun (x : Tensor X I) => (Tensor.ofHost x : Tensor XCL I)) hx)
  check (d == { allocations := k, bytesUp := bytes }) s!"{label}: ofHost counters {repr d}"
  let (hy, d) ← OpenCL.withCounters (inside (fun (x : Tensor XCL I) => (Tensor.toHost x : Tensor X I)) dx)
  check (d == { hostSyncs := k, bytesDown := bytes }) s!"{label}: toHost counters {repr d}"
  check (sameElems hy.data hx.data) s!"{label}: the round trip changed the data"
  -- two reads are two syncs
  let (_, d) ← OpenCL.withCounters (do
    let a ← inside (fun (x : Tensor XCL I) => (Tensor.toHost x : Tensor X I)) dx
    let b ← inside (fun (x : Tensor XCL I) => (Tensor.toHost x : Tensor X I)) dx
    pure (a, b))
  check (d == { hostSyncs := 2 * k, bytesDown := 2 * bytes }) s!"{label}: two toHost counters {repr d}"
  -- the same through the class
  let (dz, d) ← OpenCL.withCounters (inside (fun (x : Tensor X I) =>
    (OpenCLType.toDevice x : Tensor XCL I)) hx)
  check (d == { allocations := k, bytesUp := bytes }) s!"{label}: toDevice counters {repr d}"
  let (hz, d) ← OpenCL.withCounters (inside (fun (x : Tensor XCL I) =>
    (OpenCLType.toHost x : Tensor X I)) dz)
  check (d == { hostSyncs := k, bytesDown := bytes }) s!"{label}: class toHost counters {repr d}"
  check (sameElems hz.data hx.data) s!"{label}: the class round trip changed the data"

/-- Scalar elements: `x[i]` of the device tensor is a device scalar (1 allocation, 0 syncs) whose
host value is `x[i]` of the host tensor. -/
def indexing {K KCL : Type} {n : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL]
    [CLScalar K KCL] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    (label : String) (m : Nat) (hx : Tensor K (Fin m)) : IO Unit := do
  let dx : (CL K)^[m] ← inside (fun (x : Tensor K (Fin m)) => Tensor.ofHost x) hx
  for i in [0, m / 2, m - 1] do
    if hi : i < m then
      let fi : Fin m := ⟨i, hi⟩
      let (e, d) ← OpenCL.withCounters (inside (fun (x : (CL K)^[m]) => x[fi]) dx)
      -- one device copy; of a tensor of one element the pending scalar is its buffer object, shared: nothing
      -- (`ofElem`, since the reductions of the generated kernels return their one-element output that way)
      check (d == { allocations := if m == 1 then 0 else 1 }) s!"{label} n={m}: x[{i}] counters {repr d}"
      let (eh, d) ← OpenCL.withCounters (inside OpenCLType.toHost e)
      check (d.hostSyncs == 1) s!"{label} n={m}: x[{i}] is not pending {repr d}"
      check (sameElems (Buffer.ofArray #[eh]) (Buffer.ofArray #[hx[fi]])) s!"{label} n={m}: x[{i}] differs"
      -- element-wise laws: `(toHost x)[i] = toHost x[i]` and `(ofHost x)[i] = toDevice x[i]`
      let hb : Tensor K (Fin m) ← inside (fun (x : (CL K)^[m]) => Tensor.toHost x) dx
      check (sameElems (Buffer.ofArray #[hb[fi]]) (Buffer.ofArray #[eh])) s!"{label} n={m}: getElem_toHost at {i}"
      let (e2, d) ← OpenCL.withCounters (inside (fun (x : Tensor K (Fin m)) =>
        (OpenCLType.toDevice x[fi] : CL K)) hx)
      check (d.hostSyncs == 0) s!"{label} n={m}: toDevice x[{i}] syncs {repr d}"
      let e2h ← inside OpenCLType.toHost e2
      check (sameElems (Buffer.ofArray #[e2h]) (Buffer.ofArray #[eh])) s!"{label} n={m}: getElem_ofHost at {i}"

def f32 (i : Nat) : Float32 :=
  if i % 7 == 3 then Float32.ofBits 0x80000000 else if i % 11 == 5 then Float32.ofBits 0x7fc00000
  else if i % 13 == 2 then Float32.ofBits 0x7f800000 else if i % 13 == 9 then Float32.ofBits 0xff800000
  else if i % 17 == 4 then Float32.ofBits 0x00000001 else if i % 17 == 12 then Float32.ofBits 0x807fffff
  else if i % 19 == 6 then Float32.ofBits 0x7fc01234
  else Float32.ofNat i * 0.25 - 7.0

def c32 (i : Nat) : Complex32 := ⟨f32 i, -(Float32.ofNat i) * 0.125⟩

def run : IO Unit := do
  for m in [0, 1, 4096, 1000000] do
    let hx : Float32^[m] := Tensor.ofFn fun i => f32 i.val
    transfer (X := Float32) (XCL := CL Float32) s!"Float32 n={m}" hx
    indexing "Float32" m hx
    let hc : Complex32^[m] := Tensor.ofFn fun i => c32 i.val
    transfer (X := Complex32) (XCL := CL Complex32) s!"Complex32 n={m}" hc
    indexing "Complex32" m hc
  for m in [0, 1, 100] do
    let hn : (Float32^[3])^[m] := Tensor.ofFn fun i =>
      (Tensor.ofFn fun j => f32 (3 * i.val + j.val) : Float32^[3])
    transfer (X := Float32^[3]) (XCL := (CL Float32)^[3]) s!"(Float32^[3])^[{m}]" hn
  IO.println "OpenCLTests.TensorTransfer: ok"

end OpenCLTests.TensorTransfer
