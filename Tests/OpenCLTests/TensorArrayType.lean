/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer

/-!
# GPU tensors: `ArrayType (CLBuffer K) (CL K)` and the flat representation

Instance checks through `CL Float32` and `CL Complex32` (the storage, the flat representation,
`GetElem` and `Inhabited` of `(CL K)^[n]`), and a smoke run against the host tensor:

* `Tensor.ofFn` of host scalars: 1 allocation (`emptyWithCapacity`), `n` bytes up per element,
  nothing else; of pending scalars: one device copy per element, 0 bytes up;
* `x[i]`: a pending scalar, 1 allocation, 0 syncs;
* `x.set i v` on an exclusive tensor: in place, 0 allocations;
* `ArrayType.ofFnBlocks`: element `i * w + j` is `g (f i) j`.

Contents are compared bitwise with the host `Tensor` (`Buffer` storage).

Then every `ArrayType` operation, generically on `CLBuffer K` and on `Buffer K` (the operations are
written once over an arbitrary storage, as the `trace` of NumLean's `Tests/ArrayType.lean`), with
host and pending scalars, on exclusive storage (taken out of an `IO.Ref`), shared storage and a host
`ByteArray` view, with exact counter deltas:

* `get`/`uget`: a pending scalar (1 allocation, 0 syncs, 0 launches), read back with 1 sync; on a host
  view a host scalar and no counter moves;
* `set`/`uset`: exclusive 0 allocations (`n` bytes up for a host scalar, 0 for a pending one),
  shared 1 allocation and the original unchanged, host view 1 allocation and the upload;
* `push`, `pop`, `append`, `swap`, `replicate` (1 allocation, 1 launch, 0 bytes up), `emptyWithCapacity`,
  `ofArray`, `toArray`, `size`, `ofFn`, and `ofFnBlocks` (`f` once per block: as many launches as
  blocks when `f` is a device op on a pending scalar);
* `Tensor.replicate`, and `x.set i p` with a pending `p`, on `(CL K)^[n]`.
-/

open NumLean

section Instances

example : CLScalar Float32 (CL Float32) := inferInstance
example : CLScalar Complex32 (CL Complex32) := inferInstance
-- the device scalar is found from `K` alone (an `outParam`)
example : (inferInstance : CLScalar Float32 _) = (inferInstance : CLScalar Float32 CLFloat32) := rfl

example : ArrayType (CLBuffer Float32) (CL Float32) := inferInstance
example : HasDefaultFlatRepr (CL Float32) (CLBuffer Float32) := inferInstance
example : HasFlatRepr (CL Float32) (CLBuffer Float32) 1 := inferInstance
example (n : Nat) : GetElem ((CL Float32)^[n]) (Fin n) (CL Float32) (fun _ _ => True) := inferInstance
example (n : Nat) : Inhabited ((CL Float32)^[n]) := inferInstance

example : ArrayType (CLBuffer Complex32) (CL Complex32) := inferInstance
example : HasDefaultFlatRepr (CL Complex32) (CLBuffer Complex32) := inferInstance
example : HasFlatRepr (CL Complex32) (CLBuffer Complex32) 1 := inferInstance
example (n : Nat) : GetElem ((CL Complex32)^[n]) (Fin n) (CL Complex32) (fun _ _ => True) :=
  inferInstance
example (n : Nat) : Inhabited ((CL Complex32)^[n]) := inferInstance

#synth ArrayType (CLBuffer Float32) (CL Float32)
#synth HasDefaultFlatRepr (CL Float32) (CLBuffer Float32)
#synth HasFlatRepr (CL Float32) (CLBuffer Float32) 1
#synth ArrayType (CLBuffer Complex32) (CL Complex32)
#synth HasDefaultFlatRepr (CL Complex32) (CLBuffer Complex32)
#synth HasFlatRepr (CL Complex32) (CLBuffer Complex32) 1

-- the storage of `(CL Float32)^[n]` is the device buffer
example (n : Nat) (x : (CL Float32)^[n]) : CLBuffer Float32 := x.data

-- `x[i]` is the device scalar of the host element, through the transfer law
example (xs : CLBuffer Float32) (i : Nat) (h : i < ArrayType.size (K := CL Float32) xs) :
    ArrayType.get xs i h = CLFloat32.toDevice (xs.toBuffer.get i (by simpa using h)) :=
  CLScalar.arrayGet_eq xs i h

end Instances

namespace OpenCLTests.TensorArrayType

open OpenCLTests.CLBuffer (inside sameElems lost arr predictAllocs hostPushes debugHostView)

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.TensorArrayType: {msg}")

/-- The smoke run for one scalar type: `host i` are the host elements, `v` the value written by
`set`. -/
def smoke {K KCL : Type} {n : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL] [CLScalar K KCL]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]
    (label : String) (host : Nat → K) (v : K) (m : Nat) : IO Unit := do
  let tag := s!"{label} n={m}"
  let hx : K^[m] := Tensor.ofFn fun i => host i.val
  -- `Tensor.ofFn` of host scalars: one allocation, then one staged write per element
  let (x, d) ← OpenCL.withCounters
    (inside (fun (k : Nat) => (Tensor.ofFn fun i => OpenCLType.toDevice (host (i.val + k)) :
      (CL K)^[m])) 0)
  check (d == { allocations := if m == 0 then 0 else 1, bytesUp := n * m })
    s!"{tag}: ofFn of host scalars counters {repr d}"
  check (sameElems x.data.toBuffer hx.data) s!"{tag}: ofFn of host scalars differs from the host"
  -- `Tensor.ofFn` of pending scalars: a device copy per element, nothing up
  let src ← inside CLBuffer.ofBuffer hx.data
  let ps : Array (CL K) := (Array.range m).filterMap fun i =>
    if h : i < src.size then some (CLScalar.ofElem src i h) else none
  let ps ← inside id ps
  let (y, d) ← OpenCL.withCounters
    (inside (fun (ps : Array (CL K)) => (Tensor.ofFn fun i =>
      ps.getD i.val (OpenCLType.toDevice v) : (CL K)^[m])) ps)
  check (d == { allocations := if m == 0 then 0 else 1 })
    s!"{tag}: ofFn of pending scalars counters {repr d}"
  check (sameElems y.data.toBuffer hx.data) s!"{tag}: ofFn of pending scalars differs from the host"
  for i in [0, m / 2, m - 1] do
    if hi : i < m then
      let fi : Fin m := ⟨i, hi⟩
      -- `x[i]` is a pending scalar: one device copy, no sync; of a tensor of one element its buffer object,
      -- shared: no allocation, no copy (`ofElem`)
      let (e, d) ← OpenCL.withCounters (inside (fun (x : (CL K)^[m]) => x[fi]) x)
      check (d == { allocations := if m == 1 then 0 else 1 }) s!"{tag}: x[{i}] counters {repr d}"
      let (eh, d) ← OpenCL.withCounters (inside OpenCLType.toHost e)
      check (d.hostSyncs == 1) s!"{tag}: x[{i}] is not pending {repr d}"
      check (sameElems (Buffer.ofArray #[eh]) (Buffer.ofArray #[hx[fi]])) s!"{tag}: x[{i}] differs"
      -- `set` on an exclusive tensor: in place, `n` bytes up for a host scalar
      let r ← IO.mkRef (some (← inside (fun (k : Nat) => (Tensor.ofFn fun j =>
        OpenCLType.toDevice (host (j.val + k)) : (CL K)^[m])) 0))
      let ((), d) ← OpenCL.withCounters do
        r.modify fun o => o.map fun x => x.set fi (OpenCLType.toDevice v)
      check (d == { bytesUp := n }) s!"{tag}: set {i} counters {repr d}"
      let some z ← r.get | lost
      check (sameElems z.data.toBuffer (hx.set fi v).data) s!"{tag}: set {i} differs from the host"
  -- `x` is unchanged by the reads
  check (sameElems x.data.toBuffer hx.data) s!"{tag}: the reads changed x"

/-- `ArrayType.ofFnBlocks`: element `i * w + j` is `g (f i) j`. -/
def blocks {K KCL : Type} {n : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL] [CLScalar K KCL]
    (label : String) (host : Nat → K) : IO Unit := do
  for (m, w) in [(0, 3), (3, 0), (1, 1), (5, 3), (100, 7)] do
    let b ← inside (fun (k : Nat) => (ArrayType.ofFnBlocks (Ks := CLBuffer K) m w
      (fun i => i.val + k) fun a j => OpenCLType.toDevice (host (a * w + j.val)))) 0
    let expected : Buffer K := Buffer.ofFn (m * w) fun k => host k.val
    check (sameElems b.toBuffer expected) s!"{label} ofFnBlocks {m}×{w} differs"

/-! ### Every `ArrayType` operation, generically -/

section Generic

variable {Ks E : Type} [ArrayType Ks E]

def gget (xs : Ks) (i : Nat) (d : E) : E :=
  if h : i < ArrayType.size xs then ArrayType.get xs i h else d

def guget (xs : Ks) (i : Nat) (d : E) : E :=
  if h : i.toUSize.toNat < ArrayType.size xs then ArrayType.uget xs i.toUSize h else d

def gset (xs : Ks) (i : Nat) (x : E) : Ks :=
  if h : i < ArrayType.size xs then ArrayType.set xs i x h else xs

def guset (xs : Ks) (i : Nat) (x : E) : Ks :=
  if h : i.toUSize.toNat < ArrayType.size xs then ArrayType.uset xs i.toUSize x h else xs

def gswap (xs : Ks) (i j : Nat) : Ks :=
  if h : i < ArrayType.size xs ∧ j < ArrayType.size xs then ArrayType.swap xs i j h.1 h.2 else xs

end Generic

section Ops

variable {K KCL : Type} {n : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL] [CLScalar K KCL]

/-- One read of a pending scalar: 1 sync, `n` bytes down, 1 scalar transfer. -/
def readCost (n : Nat) : OpenCL.Counters := { hostSyncs := 1, bytesDown := n, scalarTransfers := 1 }

def sameK (a b : K) : Bool := sameElems (Buffer.ofArray #[a]) (Buffer.ofArray #[b])

/-- A pending scalar holding `v`: element 1 of a device buffer (checked: reading it syncs). -/
def pend (host : Nat → K) (v : K) : IO (CL K) := do
  let sb ← inside CLBuffer.ofBuffer (Buffer.ofArray #[host 0, v, host 1])
  let x ← inside (fun (sb : CLBuffer K) =>
    gget (Ks := CLBuffer K) (E := CL K) sb 1 (OpenCLType.toDevice v)) sb
  let (xh, d) ← OpenCL.withCounters (inside OpenCLType.toHost x)
  check (d == readCost n && sameK xh v) s!"the test scalar is not pending {repr d}"
  return x

/-- `get` and `uget`: a pending scalar (1 allocation), read back with 1 sync; on a host view a host
scalar and nothing counted. -/
def getTest (label : String) (host : Nat → K) : IO Unit := do
  let dflt : CL K := OpenCLType.toDevice (host 0)
  for s in [1, 2, 1000] do
    let b : Buffer K := arr host s 0
    for i in [0, s / 2, s - 1] do
      let want := gget (Ks := Buffer K) (E := K) b i (host 0)
      for useU in [false, true] do
        let tag := s!"{label} size {s} {if useU then "uget" else "get"} {i}"
        let get := fun (xs : CLBuffer K) =>
          if useU then guget (Ks := CLBuffer K) (E := CL K) xs i dflt else gget xs i dflt
        let xs ← inside CLBuffer.ofBuffer b
        let (e, d) ← OpenCL.withCounters (inside get xs)
        -- one device copy; of a buffer of one element its buffer object, shared: nothing (`ofElem`)
        check (d == { allocations := if s == 1 then 0 else 1 }) s!"{tag}: counters {repr d}"
        let (eh, d) ← OpenCL.withCounters (inside OpenCLType.toHost e)
        check (d == readCost n) s!"{tag}: reading the result {repr d}"
        check (sameK eh want) s!"{tag}: differs from Buffer"
        check (sameElems xs.toBuffer b) s!"{tag}: the read changed xs"
        let hv : CLBuffer K ← inside debugHostView b
        let (e, d) ← OpenCL.withCounters (inside get hv)
        check (d == {}) s!"{tag}: host-view counters {repr d}"
        let (eh, d) ← OpenCL.withCounters (inside OpenCLType.toHost e)
        check (d == {} && sameK eh want) s!"{tag}: host-view result {repr d}"

/-- `set` and `uset` of `x` (holding `v`; `xUp` bytes up if `x` is a host scalar, else 0). -/
def setTest (label : String) (host : Nat → K) (x : CL K) (v : K) (xUp : Nat) : IO Unit := do
  for s in [1, 2, 1000] do
    let b : Buffer K := arr host s 0
    for i in [0, s / 2, s - 1] do
      let want := gset (Ks := Buffer K) (E := K) b i v
      for useU in [false, true] do
        let tag := s!"{label} size {s} {if useU then "uset" else "set"} {i}"
        let set := fun (xs : CLBuffer K) =>
          if useU then guset (Ks := CLBuffer K) (E := CL K) xs i x else gset xs i x
        let r ← IO.mkRef (some (← inside CLBuffer.ofBuffer b))
        let ((), d) ← OpenCL.withCounters do
          r.modify fun o => o.map set
        check (d == { bytesUp := xUp }) s!"{tag}: exclusive counters {repr d}"
        let some c ← r.get | lost
        check (sameElems c.toBuffer want) s!"{tag}: exclusive differs from Buffer"
        let xs ← inside CLBuffer.ofBuffer b
        let (c, d) ← OpenCL.withCounters (inside set xs)
        check (d == { allocations := 1, bytesUp := xUp }) s!"{tag}: shared counters {repr d}"
        check (sameElems c.toBuffer want) s!"{tag}: shared differs from Buffer"
        check (sameElems xs.toBuffer b) s!"{tag}: shared set changed the original"
        let hv : CLBuffer K ← inside debugHostView b
        let (c, d) ← OpenCL.withCounters (inside set hv)
        check (d == { allocations := 1, bytesUp := n * s + xUp }) s!"{tag}: host-view counters {repr d}"
        check (sameElems c.toBuffer want && sameElems hv.toBuffer b) s!"{tag}: host-view result"

/-- `push` of `x` (holding `v`): the growth policy on exclusive storage, shared, host view. -/
def pushTest (label : String) (host : Nat → K) (x : CL K) (v : K) (xUp : Nat) : IO Unit := do
  let start : Buffer K := arr host 5 0
  let r ← IO.mkRef (some (← inside CLBuffer.ofBuffer start))
  let ((), d) ← OpenCL.withCounters do
    for _ in [0:20] do
      r.modify fun o => o.map fun xs => ArrayType.push xs x
  check (d == { allocations := predictAllocs 5 5 20, bytesUp := xUp * 20 })
    s!"{label}: exclusive push counters {repr d}"
  let some c ← r.get | lost
  check (sameElems c.toBuffer (hostPushes start (List.replicate 20 v))) s!"{label}: pushes differ from Buffer"
  let xs ← inside CLBuffer.ofBuffer start
  let (c, d) ← OpenCL.withCounters (inside (fun (xs : CLBuffer K) => ArrayType.push xs x) xs)
  check (d == { allocations := 1, bytesUp := xUp }) s!"{label}: shared push counters {repr d}"
  check (sameElems c.toBuffer (start.push v) && sameElems xs.toBuffer start) s!"{label}: shared push"
  for s in [0, 1, 6] do
    let b : Buffer K := arr host s 0
    let hv : CLBuffer K ← inside debugHostView b
    let (c, d) ← OpenCL.withCounters (inside (fun (xs : CLBuffer K) => ArrayType.push xs x) hv)
    check (d == { allocations := 1, bytesUp := n * s + xUp }) s!"{label} s={s}: host-view push counters {repr d}"
    check (sameElems c.toBuffer (b.push v) && sameElems hv.toBuffer b) s!"{label} s={s}: host-view push"

/-- `replicate m x`: 1 allocation, 1 launch, no bytes up, for a host and a pending `x`. -/
def replicateTest (label : String) (x : CL K) (v : K) : IO Unit := do
  for m in [0, 1, 1000] do
    let k := if m == 0 then 0 else 1
    let (c, d) ← OpenCL.withCounters
      (inside (fun (p : Nat × CL K) => ArrayType.replicate (Ks := CLBuffer K) p.1 p.2) (m, x))
    check (d == { allocations := k, kernelLaunches := k }) s!"{label} m={m}: replicate counters {repr d}"
    check (sameElems c.toBuffer (ArrayType.replicate (Ks := Buffer K) m v)) s!"{label} m={m}: replicate differs"

/-- The operations that take no scalar: `pop`, `append`, `swap`, `size`, `emptyWithCapacity`,
`ofArray`, `toArray`. -/
def structureTest (label : String) (host : Nat → K) : IO Unit := do
  -- pop: exclusive in place, shared a copy, host view an upload
  for s in [2, 6, 1000] do
    let b : Buffer K := arr host s 0
    let want := ArrayType.pop (Ks := Buffer K) b
    let r ← IO.mkRef (some (← inside CLBuffer.ofBuffer b))
    let ((), d) ← OpenCL.withCounters do
      r.modify fun o => o.map fun xs => ArrayType.pop (K := CL K) xs
    check (d == {}) s!"{label} size {s}: exclusive pop counters {repr d}"
    let some c ← r.get | lost
    check (sameElems c.toBuffer want) s!"{label} size {s}: exclusive pop differs"
    let xs ← inside CLBuffer.ofBuffer b
    let (c, d) ← OpenCL.withCounters (inside (fun (xs : CLBuffer K) => ArrayType.pop (K := CL K) xs) xs)
    check (d == { allocations := 1 }) s!"{label} size {s}: shared pop counters {repr d}"
    check (sameElems c.toBuffer want && sameElems xs.toBuffer b) s!"{label} size {s}: shared pop"
    let hv : CLBuffer K ← inside debugHostView b
    let (c, d) ← OpenCL.withCounters (inside (fun (xs : CLBuffer K) => ArrayType.pop (K := CL K) xs) hv)
    check (d == { allocations := 1, bytesUp := n * (s - 1) }) s!"{label} size {s}: host-view pop counters {repr d}"
    check (sameElems c.toBuffer want && sameElems hv.toBuffer b) s!"{label} size {s}: host-view pop"
  -- append: shared operands, empty operands, a host view, and an empty buffer with capacity
  for (a, b) in [(0, 0), (0, 5), (5, 0), (5, 7), (1000, 1000)] do
    let xb : Buffer K := arr host a 0
    let yb : Buffer K := arr host b 100
    let want := ArrayType.append (Ks := Buffer K) xb yb
    let empty := a == 0 || b == 0
    for hx in [false, true] do
      for hy in [false, true] do
        let xs : CLBuffer K ← if hx then inside debugHostView xb else inside CLBuffer.ofBuffer xb
        let ys : CLBuffer K ← if hy then inside debugHostView yb else inside CLBuffer.ofBuffer yb
        let tag := s!"{label} append {a}+{b} hostX={hx} hostY={hy}"
        let (c, d) ← OpenCL.withCounters
          (inside (fun (p : CLBuffer K × CLBuffer K) => ArrayType.append (K := CL K) p.1 p.2) (xs, ys))
        let up := (if hx then n * a else 0) + (if hy then n * b else 0)
        check (d == (if empty then {} else { allocations := 1, bytesUp := up })) s!"{tag}: counters {repr d}"
        check (sameElems c.toBuffer want) s!"{tag}: differs from Buffer"
        check (sameElems xs.toBuffer xb && sameElems ys.toBuffer yb) s!"{tag}: operands changed"
  let e ← inside (fun (c : Nat) => ArrayType.emptyWithCapacity (Ks := CLBuffer K) (K := CL K) c) 1000
  let r ← IO.mkRef (some e)
  let yb : Buffer K := arr host 700 0
  let ys ← inside CLBuffer.ofBuffer yb
  let ((), d) ← OpenCL.withCounters do
    r.modify fun o => o.map fun xs => ArrayType.append (K := CL K) xs ys
  check (d == {}) s!"{label}: append into emptyWithCapacity counters {repr d}"
  let some c ← r.get | lost
  check (sameElems c.toBuffer yb) s!"{label}: append into emptyWithCapacity differs"
  -- swap: i = j, exclusive, shared, host view
  for s in [2, 1000] do
    let b : Buffer K := arr host s 0
    for (i, j) in [(0, s - 1), (s / 2, s / 2), (s - 1, 1)] do
      let tag := s!"{label} size {s} swap {i} {j}"
      let want := gswap (Ks := Buffer K) (E := K) b i j
      let same := i == j
      let r ← IO.mkRef (some (← inside CLBuffer.ofBuffer b))
      let ((), d) ← OpenCL.withCounters do
        r.modify fun o => o.map fun xs => gswap (E := CL K) xs i j
      check (d == { allocations := if same then 0 else 1 }) s!"{tag}: exclusive counters {repr d}"
      let some c ← r.get | lost
      check (sameElems c.toBuffer want) s!"{tag}: exclusive differs"
      let xs ← inside CLBuffer.ofBuffer b
      let (c, d) ← OpenCL.withCounters (inside (fun (xs : CLBuffer K) => gswap (E := CL K) xs i j) xs)
      check (d == { allocations := if same then 0 else 2 }) s!"{tag}: shared counters {repr d}"
      check (sameElems c.toBuffer want && sameElems xs.toBuffer b) s!"{tag}: shared swap"
      let hv : CLBuffer K ← inside debugHostView b
      let (c, d) ← OpenCL.withCounters (inside (fun (xs : CLBuffer K) => gswap (E := CL K) xs i j) hv)
      check (d == (if same then {} else { allocations := 2, bytesUp := n * s })) s!"{tag}: host-view counters {repr d}"
      check (sameElems c.toBuffer want && sameElems hv.toBuffer b) s!"{tag}: host-view swap"
  -- size, emptyWithCapacity, ofArray, toArray
  for m in [0, 1, 1000] do
    let k := if m == 0 then 0 else 1
    let b : Buffer K := arr host m 0
    let arrE : Array (CL K) := b.toArray.map OpenCLType.toDevice
    let (xs, d) ← OpenCL.withCounters
      (inside (fun (a : Array (CL K)) => ArrayType.ofArray (Ks := CLBuffer K) a) arrE)
    check (d == { allocations := k, bytesUp := n * m }) s!"{label} m={m}: ofArray counters {repr d}"
    check (sameElems xs.toBuffer b) s!"{label} m={m}: ofArray differs"
    let (sz, d) ← OpenCL.withCounters (inside (fun (xs : CLBuffer K) => ArrayType.size (K := CL K) xs) xs)
    check (sz == m && d == {}) s!"{label} m={m}: size {sz} {repr d}"
    let (a, d) ← OpenCL.withCounters (inside (fun (xs : CLBuffer K) => ArrayType.toArray (K := CL K) xs) xs)
    check (d == { hostSyncs := k, bytesDown := n * m }) s!"{label} m={m}: toArray counters {repr d}"
    check (sameElems (Buffer.ofArray (a.map OpenCLType.toHost)) b) s!"{label} m={m}: toArray differs"
    let hv : CLBuffer K ← inside debugHostView b
    let (a, d) ← OpenCL.withCounters (inside (fun (xs : CLBuffer K) => ArrayType.toArray (K := CL K) xs) hv)
    check (d == {} && sameElems (Buffer.ofArray (a.map OpenCLType.toHost)) b) s!"{label} m={m}: host-view toArray {repr d}"
    let (e, d) ← OpenCL.withCounters
      (inside (fun (c : Nat) => ArrayType.emptyWithCapacity (Ks := CLBuffer K) (K := CL K) c) m)
    check (d == { allocations := k } && e.size == 0) s!"{label} m={m}: emptyWithCapacity counters {repr d}"

/-- `ofFn` with host scalars (1 allocation, `n` bytes up per element) and pending ones (1 allocation,
one device copy per element, 0 bytes up), at most 1000 elements: it is the slow path. -/
def ofFnTest (label : String) (host : Nat → K) : IO Unit := do
  for m in [0, 1, 100, 1000] do
    let k := if m == 0 then 0 else 1
    let b : Buffer K := arr host m 0
    let (c, d) ← OpenCL.withCounters (inside (fun (z : Nat) =>
      ArrayType.ofFn (Ks := CLBuffer K) m fun i => (OpenCLType.toDevice (host (i.val + z)) : CL K)) 0)
    check (d == { allocations := k, bytesUp := n * m }) s!"{label} m={m}: ofFn of host scalars {repr d}"
    check (sameElems c.toBuffer b) s!"{label} m={m}: ofFn of host scalars differs"
    let src ← inside CLBuffer.ofBuffer b
    let dflt : CL K := OpenCLType.toDevice (host 0)
    let ps : Array (CL K) := (Array.range m).map fun i => gget (Ks := CLBuffer K) (E := CL K) src i dflt
    let ps ← inside id ps
    let (c, d) ← OpenCL.withCounters (inside (fun (ps : Array (CL K)) =>
      ArrayType.ofFn (Ks := CLBuffer K) m fun i => ps.getD i.val dflt) ps)
    check (d == { allocations := k }) s!"{label} m={m}: ofFn of pending scalars {repr d}"
    check (sameElems c.toBuffer b) s!"{label} m={m}: ofFn of pending scalars differs"

/-- `ofFnBlocks` evaluates `f` once per block: with `f i` a device op on a pending scalar, one
launch (and one allocation) per block, not per element. -/
def ofFnBlocksTest [Neg (CL K)] (label : String) (host : Nat → K) : IO Unit := do
  let dflt : CL K := OpenCLType.toDevice (host 0)
  for (m, w) in [(1, 1), (5, 3), (100, 7)] do
    let src ← inside CLBuffer.ofBuffer (arr host m 0)
    let ps : Array (CL K) := (Array.range m).map fun i => gget (Ks := CLBuffer K) (E := CL K) src i dflt
    let ps ← inside id ps
    let (c, d) ← OpenCL.withCounters (inside (fun (ps : Array (CL K)) =>
      ArrayType.ofFnBlocks (Ks := CLBuffer K) m w (fun i => -(ps.getD i.val dflt)) fun a _ => a) ps)
    check (d == { allocations := 1 + m, kernelLaunches := m })
      s!"{label} {m}×{w}: ofFnBlocks counters {repr d}"
    let want : Buffer K := Buffer.ofFn (m * w) fun k =>
      OpenCLType.toHost (-(OpenCLType.toDevice (host (k.val / w)) : CL K))
    check (sameElems c.toBuffer want) s!"{label} {m}×{w}: ofFnBlocks differs"
    -- with host scalars `f` is a host op: no launch
    let (c, d) ← OpenCL.withCounters (inside (fun (z : Nat) =>
      ArrayType.ofFnBlocks (Ks := CLBuffer K) m w (fun i => -(OpenCLType.toDevice (host (i.val + z)) : CL K))
        fun a _ => a) 0)
    check (d == { allocations := 1, bytesUp := n * m * w }) s!"{label} {m}×{w}: host ofFnBlocks counters {repr d}"
    check (sameElems c.toBuffer want) s!"{label} {m}×{w}: host ofFnBlocks differs"

/-- On `(CL K)^[m]`: `Tensor.replicate` (1 allocation, 1 launch) and `x.set i p` with a pending `p`. -/
def tensorTest [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]
    (label : String) (host : Nat → K) (p : CL K) (v : K) (m : Nat) : IO Unit := do
  let tag := s!"{label} n={m}"
  let k := if m == 0 then 0 else 1
  let (y, d) ← OpenCL.withCounters (inside (fun (q : CL K) => (Tensor.replicate q : (CL K)^[m])) p)
  check (d == { allocations := k, kernelLaunches := k }) s!"{tag}: Tensor.replicate counters {repr d}"
  check (sameElems y.data.toBuffer (Tensor.replicate v : K^[m]).data) s!"{tag}: Tensor.replicate differs"
  let (y, d) ← OpenCL.withCounters
    (inside (fun (q : K) => (Tensor.replicate (OpenCLType.toDevice q : CL K) : (CL K)^[m])) v)
  check (d == { allocations := k, kernelLaunches := k }) s!"{tag}: Tensor.replicate of a host scalar {repr d}"
  check (sameElems y.data.toBuffer (Tensor.replicate v : K^[m]).data) s!"{tag}: Tensor.replicate (host) differs"
  let hx : K^[m] := Tensor.ofFn fun i => host i.val
  for i in [0, m / 2, m - 1] do
    if hi : i < m then
      let fi : Fin m := ⟨i, hi⟩
      let r ← IO.mkRef (some (← inside (fun (z : Nat) => (Tensor.ofFn fun j =>
        OpenCLType.toDevice (host (j.val + z)) : (CL K)^[m])) 0))
      let ((), d) ← OpenCL.withCounters do
        r.modify fun o => o.map fun x => x.set fi p
      check (d == {}) s!"{tag}: set {i} with a pending scalar {repr d}"
      let some z ← r.get | lost
      check (sameElems z.data.toBuffer (hx.set fi v).data) s!"{tag}: set {i} with a pending scalar differs"

/-- Everything for one scalar type: `vals` are special values (NaN, ±0, …) written as host and as
pending scalars. -/
def opsAll [Neg (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]
    (label : String) (host : Nat → K) (vals : Array K) : IO Unit := do
  getTest label host
  structureTest label host
  ofFnTest label host
  ofFnBlocksTest label host
  for v in vals do
    let hostX : CL K := OpenCLType.toDevice v
    let pendX : CL K ← pend host v
    for (kind, x, up) in [("host", hostX, n), ("pending", pendX, 0)] do
      let tag := s!"{label} {kind} x"
      setTest tag host x v up
      pushTest tag host x v up
      replicateTest tag x v
    for m in [0, 1, 1000] do
      tensorTest label host pendX v m

end Ops

def f32 (i : Nat) : Float32 := Float32.ofNat i * 0.25 - 7.0

def c32 (i : Nat) : Complex32 := ⟨Float32.ofNat i * 0.5 - 3.0, -(Float32.ofNat i) * 0.125⟩

def run : IO Unit := do
  for m in [0, 1, 2, 1000] do
    smoke "Float32" f32 (0.0 / 0.0) m
    smoke "Complex32" c32 ⟨-0.0, 1.0 / 0.0⟩ m
  blocks "Float32" f32
  blocks "Complex32" c32
  opsAll (K := Float32) (KCL := CL Float32) "Float32" f32
    #[0.0 / 0.0, Float32.ofBits 0x80000000, Float32.ofBits 0x7f800000, 1.5]
  opsAll (K := Complex32) (KCL := CL Complex32) "Complex32" c32
    #[⟨0.0 / 0.0, 1.0⟩, ⟨Float32.ofBits 0x80000000, Float32.ofBits 0x7f800000⟩, ⟨1.5, -2.5⟩]
  IO.println "OpenCLTests.TensorArrayType: ok"

end OpenCLTests.TensorArrayType
