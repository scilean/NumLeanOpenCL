import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTransfer

/-!
# Nested and product elements: `((CL Float32)^[3])^[n]` and `Tensor (CL Float32 × CL Float32) (Fin n)`

Both go through NumLean's generic instances: `HasFlatRepr (Tensor X I) Ks` (`instHasFlatReprTensor`) and
`HasFlatRepr (X × Y) Ks`, with `ArrayType (CLBuffer Float32) (CL Float32)` underneath. NumLean has no
generic `HasDefaultFlatRepr (X × Y) Ks` (it is declared per type, as in NumLean's own
`Tests/Gather.lean`; see `NUMLEAN_GAPS.md`), so this module declares the two it needs.

Checked: the instances (`#synth`), the bulk transfers `Tensor.ofHost`/`Tensor.toHost` (one transfer
each way, bitwise, exact counters) at `n = 0, 1, 1000`, `x[i]` (0 syncs; the allocations are recorded
in the counters), `Tensor.ofFn` and `set` against the host tensor.
-/

open NumLean

/-- Pair elements (`nX = 2`) on the device. NumLean has no generic instance. -/
instance : HasDefaultFlatRepr (CL Float32 × CL Float32) (CLBuffer Float32) where

/-- Pair elements (`nX = 2`) on the host. -/
instance : HasDefaultFlatRepr (Float32 × Float32) (Buffer Float32) where

section Checks

#synth HasFlatRepr ((CL Float32)^[3]) (CLBuffer Float32) _
#synth HasFlatRepr (CL Float32 × CL Float32) (CLBuffer Float32) _
#synth HasFlatRepr (Float32 × Float32) (Buffer Float32) _
#synth OpenCLType ((Float32^[3])^[5]) _
#synth HasDefaultFlatRepr ((CL Float32)^[3]) _

example : HasFlatRepr ((CL Float32)^[3]) (CLBuffer Float32) (3 * 1) := inferInstance
example : HasFlatRepr (CL Float32 × CL Float32) (CLBuffer Float32) (1 + 1) := inferInstance
example (n : Nat) : OpenCLType ((Float32^[3])^[n]) (((CL Float32)^[3])^[n]) := inferInstance
example (n : Nat) : GetElem (((CL Float32)^[3])^[n]) (Fin n) ((CL Float32)^[3]) (fun _ _ => True) :=
  inferInstance
example (n : Nat) :
    GetElem ((CL Float32 × CL Float32)^[n]) (Fin n) (CL Float32 × CL Float32) (fun _ _ => True) :=
  inferInstance

-- the storage of both is the one flat device buffer
example (n : Nat) (x : ((CL Float32)^[3])^[n]) : CLBuffer Float32 := x.data
example (n : Nat) (x : Tensor (CL Float32 × CL Float32) (Fin n)) : CLBuffer Float32 := x.data

end Checks

namespace OpenCLTests.TensorNested

open OpenCLTests.CLBuffer (inside sameElems lost)
open OpenCLTests.TensorTransfer (f32 transfer)

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.TensorNested: {msg}")

abbrev Row := Float32^[3]
abbrev CLRow := (CL Float32)^[3]
abbrev Pair := Float32 × Float32
abbrev CLPair := CL Float32 × CL Float32

def hostRow (i : Nat) : Row := Tensor.ofFn fun j => f32 (3 * i + j.val)
def devRow (i : Nat) : CLRow := Tensor.ofFn fun j => OpenCLType.toDevice (f32 (3 * i + j.val))
def hostPair (i : Nat) : Pair := (f32 (2 * i), f32 (2 * i + 1))
def devPair (i : Nat) : CLPair :=
  (OpenCLType.toDevice (f32 (2 * i)), OpenCLType.toDevice (f32 (2 * i + 1)))

def sameRow (a b : Row) : Bool := sameElems a.data b.data
def samePair (a b : Pair) : Bool :=
  sameElems (Buffer.ofArray #[a.1, a.2]) (Buffer.ofArray #[b.1, b.2])

/-- One upload and one download of a product tensor (no `OpenCLType` for products, so the types are
given), bitwise, with the counters of one transfer each way. -/
def pairTransfer (m : Nat) (hx : Tensor Pair (Fin m)) : IO Unit := do
  let bytes := 4 * (m * 2)
  let k := if bytes == 0 then 0 else 1
  let tag := s!"pairs n={m}"
  let (dx, d) ← OpenCL.withCounters
    (inside (fun (x : Tensor Pair (Fin m)) => (Tensor.ofHost x : Tensor CLPair (Fin m))) hx)
  check (d == { allocations := k, bytesUp := bytes }) s!"{tag}: ofHost counters {repr d}"
  let (hy, d) ← OpenCL.withCounters
    (inside (fun (x : Tensor CLPair (Fin m)) => (Tensor.toHost x : Tensor Pair (Fin m))) dx)
  check (d == { hostSyncs := k, bytesDown := bytes }) s!"{tag}: toHost counters {repr d}"
  check (sameElems hy.data hx.data) s!"{tag}: the round trip changed the data"

/-- `x[i]` on the nested tensor: a device row, 0 syncs, 0 launches; its `toHost` is the host row. -/
def nestedIndexing (m : Nat) : IO Unit := do
  let hx : (Float32^[3])^[m] := Tensor.ofFn fun i => hostRow i.val
  let dx : ((CL Float32)^[3])^[m] ← inside (fun (x : (Float32^[3])^[m]) => Tensor.ofHost x) hx
  for i in [0, m / 2, m - 1] do
    if hi : i < m then
      let fi : Fin m := ⟨i, hi⟩
      let (e, d) ← OpenCL.withCounters (inside (fun (x : ((CL Float32)^[3])^[m]) => x[fi]) dx)
      -- one `emptyWithCapacity 3`, one pending scalar (`uget`) per component, copied in by `pushElem`
      check (d == { allocations := 4 }) s!"nested n={m}: x[{i}] counters {repr d}"
      let (eh, d) ← OpenCL.withCounters (inside (fun (e : CLRow) => (Tensor.toHost e : Row)) e)
      check (d == { hostSyncs := 1, bytesDown := 12 }) s!"nested n={m}: x[{i}] toHost counters {repr d}"
      check (sameRow eh hx[fi]) s!"nested n={m}: x[{i}] differs from the host row"
      check (sameRow (Tensor.toHost (X := Float32) e) hx[fi]) s!"nested n={m}: x[{i}] toHost"

/-- `x[i]` on the product tensor: a pair of pending device scalars, 0 syncs. -/
def pairIndexing (m : Nat) (hx : Tensor Pair (Fin m)) : IO Unit := do
  let dx : Tensor CLPair (Fin m) ← inside (fun (x : Tensor Pair (Fin m)) =>
    (Tensor.ofHost x : Tensor CLPair (Fin m))) hx
  for i in [0, m / 2, m - 1] do
    if hi : i < m then
      let fi : Fin m := ⟨i, hi⟩
      let (e, d) ← OpenCL.withCounters (inside (fun (x : Tensor CLPair (Fin m)) => x[fi]) dx)
      check (d == { allocations := 2 }) s!"pairs n={m}: x[{i}] counters {repr d}"
      let (eh, d) ← OpenCL.withCounters (inside (fun (e : CLPair) =>
        (OpenCLType.toHost e.1, OpenCLType.toHost e.2)) e)
      check (d == { hostSyncs := 2, bytesDown := 8, scalarTransfers := 2 })
        s!"pairs n={m}: x[{i}] read-back counters {repr d}"
      check (samePair eh hx[fi]) s!"pairs n={m}: x[{i}] differs from the host pair"

/-- `Tensor.ofFn` and `set` on the nested tensor, against the host. -/
def nestedBuild (m : Nat) : IO Unit := do
  let hx : (Float32^[3])^[m] := Tensor.ofFn fun i => hostRow i.val
  -- `ofFn` of host rows: the storage once, then per block a row (its storage) and one `ofElem`
  -- per component
  let (dx, d) ← OpenCL.withCounters (inside (fun (z : Nat) =>
    (Tensor.ofFn fun i => devRow (i.val + z) : ((CL Float32)^[3])^[m])) 0)
  check (d == { allocations := if m == 0 then 0 else 1 + 4 * m, bytesUp := 12 * m })
    s!"nested n={m}: ofFn counters {repr d}"
  check (sameElems (Tensor.toHost (X := Float32^[3]) dx).data hx.data) s!"nested n={m}: ofFn differs"
  for i in [0, m / 2, m - 1] do
    if hi : i < m then
      let fi : Fin m := ⟨i, hi⟩
      let row : CLRow := devRow (i + 1000)
      let r ← IO.mkRef (some (← inside (fun (z : Nat) =>
        (Tensor.ofFn fun j => devRow (j.val + z) : ((CL Float32)^[3])^[m])) 0))
      let ((), d) ← OpenCL.withCounters do
        r.modify fun o => o.map fun x => x.set fi row
      -- in place: one pending component per element of the row, written without allocation
      check (d.hostSyncs == 0 && d.kernelLaunches == 0 && d.bytesUp == 0)
        s!"nested n={m}: set {i} counters {repr d}"
      let some z ← r.get | lost
      let want := hx.set fi (hostRow (i + 1000))
      check (sameElems (Tensor.toHost (X := Float32^[3]) z).data want.data) s!"nested n={m}: set {i} differs"

/-- `Tensor.ofFn` and `set` on the product tensor, against the host. -/
def pairBuild (m : Nat) (hx : Tensor Pair (Fin m)) : IO Unit := do
  let (dx, d) ← OpenCL.withCounters (inside (fun (z : Nat) =>
    (Tensor.ofFn fun i => devPair (i.val + z) : Tensor CLPair (Fin m))) 0)
  check (d.hostSyncs == 0 && d.kernelLaunches == 0 && d.bytesUp == 8 * m)
    s!"pairs n={m}: ofFn counters {repr d}"
  check (sameElems (Tensor.toHost (X := Pair) dx).data hx.data) s!"pairs n={m}: ofFn differs"
  for i in [0, m / 2, m - 1] do
    if hi : i < m then
      let fi : Fin m := ⟨i, hi⟩
      let r ← IO.mkRef (some (← inside (fun (z : Nat) =>
        (Tensor.ofFn fun j => devPair (j.val + z) : Tensor CLPair (Fin m))) 0))
      let ((), d) ← OpenCL.withCounters do
        r.modify fun o => o.map fun x => x.set fi (devPair (i + 1000))
      check (d == { bytesUp := 8 }) s!"pairs n={m}: set {i} counters {repr d}"
      let some z ← r.get | lost
      let want := hx.set fi (hostPair (i + 1000))
      check (sameElems (Tensor.toHost (X := Pair) z).data want.data) s!"pairs n={m}: set {i} differs"

def run : IO Unit := do
  for m in [0, 1, 1000] do
    let hn : (Float32^[3])^[m] := Tensor.ofFn fun i => hostRow i.val
    transfer (X := Float32^[3]) (XCL := (CL Float32)^[3]) s!"nested n={m}" hn
    nestedIndexing m
    nestedBuild m
    let hp : Tensor Pair (Fin m) := Tensor.ofFn fun i => hostPair i.val
    pairTransfer m hp
    pairIndexing m hp
    pairBuild m hp
  IO.println "OpenCLTests.TensorNested: ok"

end OpenCLTests.TensorNested
