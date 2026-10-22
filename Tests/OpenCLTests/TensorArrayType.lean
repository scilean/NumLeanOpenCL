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

open OpenCLTests.CLBuffer (inside sameElems lost)

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.TensorArrayType: {msg}")

/-- The smoke run for one scalar type: `host i` are the host elements, `v` the value written by
`set`. -/
def smoke {K KCL : Type} {n : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL] [CLScalar K KCL]
    [HasDefaultFlatRepr KCL (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]
    (label : String) (host : Nat → K) (v : K) (m : Nat) : IO Unit := do
  let tag := s!"{label} n={m}"
  let hx : K^[m] := Tensor.ofFn fun i => host i.val
  -- `Tensor.ofFn` of host scalars: one allocation, then one staged write per element
  let (x, d) ← OpenCL.withCounters
    (inside (fun (k : Nat) => (Tensor.ofFn fun i => OpenCLType.toDevice (host (i.val + k)) :
      KCL^[m])) 0)
  check (d == { allocations := if m == 0 then 0 else 1, bytesUp := n * m })
    s!"{tag}: ofFn of host scalars counters {repr d}"
  check (sameElems x.data.toBuffer hx.data) s!"{tag}: ofFn of host scalars differs from the host"
  -- `Tensor.ofFn` of pending scalars: a device copy per element, nothing up
  let src ← inside CLBuffer.ofBuffer hx.data
  let ps : Array KCL := (Array.range m).filterMap fun i =>
    if h : i < src.size then some (CLScalar.ofElem src i h) else none
  let ps ← inside id ps
  let (y, d) ← OpenCL.withCounters
    (inside (fun (ps : Array KCL) => (Tensor.ofFn fun i =>
      ps.getD i.val (OpenCLType.toDevice v) : KCL^[m])) ps)
  check (d == { allocations := if m == 0 then 0 else 1 })
    s!"{tag}: ofFn of pending scalars counters {repr d}"
  check (sameElems y.data.toBuffer hx.data) s!"{tag}: ofFn of pending scalars differs from the host"
  for i in [0, m / 2, m - 1] do
    if hi : i < m then
      let fi : Fin m := ⟨i, hi⟩
      -- `x[i]` is a pending scalar: one device copy, no sync
      let (e, d) ← OpenCL.withCounters (inside (fun (x : KCL^[m]) => x[fi]) x)
      check (d == { allocations := 1 }) s!"{tag}: x[{i}] counters {repr d}"
      let (eh, d) ← OpenCL.withCounters (inside OpenCLType.toHost e)
      check (d.hostSyncs == 1) s!"{tag}: x[{i}] is not pending {repr d}"
      check (sameElems (Buffer.ofArray #[eh]) (Buffer.ofArray #[hx[fi]])) s!"{tag}: x[{i}] differs"
      -- `set` on an exclusive tensor: in place, `n` bytes up for a host scalar
      let r ← IO.mkRef (some (← inside (fun (k : Nat) => (Tensor.ofFn fun j =>
        OpenCLType.toDevice (host (j.val + k)) : KCL^[m])) 0))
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

def f32 (i : Nat) : Float32 := Float32.ofNat i * 0.25 - 7.0

def c32 (i : Nat) : Complex32 := ⟨Float32.ofNat i * 0.5 - 3.0, -(Float32.ofNat i) * 0.125⟩

def run : IO Unit := do
  for m in [0, 1, 2, 1000] do
    smoke "Float32" f32 (0.0 / 0.0) m
    smoke "Complex32" c32 ⟨-0.0, 1.0 / 0.0⟩ m
  blocks "Float32" f32
  blocks "Complex32" c32
  IO.println "OpenCLTests.TensorArrayType: ok"

end OpenCLTests.TensorArrayType
