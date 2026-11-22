import Lean
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTransfer
import OpenCLTests.TensorTypeKernels

/-!
# `instTensorTypeCLBuffer`: selection and the tensor-level operations

* Selection (checked when this module is built): `TensorType (CLBuffer Float32)` and
  `TensorType (CLBuffer Complex32)` resolve to `NumLean.instTensorTypeCLBuffer`, not to NumLean's
  generic `instTensorType`. The check looks at the head constant of the instance found, since the
  two instances are definitionally close (the wrappers unfold to the generic definitions), so an
  `rfl` against `inferInstance` would not tell them apart.
* The four operations through `TensorType.*` on `(CL Float32)^[n]` and `(CL Complex32)^[n]` (made by
  `Tensor.ofHost`), against the same calls on `Float32^[n]`/`Complex32^[n]`, bit for bit, with the
  counters of the kernel path.
-/

open Lean Elab Command Meta

/-- The head constant of the instance found for the type `stx`. -/
def instanceHead (stx : Term) : TermElabM Name := do
  let ty ← Term.elabType stx
  Term.synthesizeSyntheticMVarsNoPostponing
  match (← trySynthInstance (← instantiateMVars ty)) with
  | .some inst => return (← instantiateMVars inst).getAppFn.constName!
  | _ => throwError "no instance for {stx}"

/-- Fails the build unless `ty` (a `TensorType` goal) is found as `instTensorTypeCLBuffer`. -/
def checkSelected (ty : Term) : CommandElabM Unit := liftTermElabM do
  let head ← instanceHead ty
  unless head == ``NumLean.instTensorTypeCLBuffer do
    throwError "{ty} resolves to {head}, not NumLean.instTensorTypeCLBuffer"

run_cmd checkSelected (← `(NumLean.TensorType (NumLean.CLBuffer Float32)))
run_cmd checkSelected (← `(NumLean.TensorType (NumLean.CLBuffer NumLean.Complex32)))

-- Control: the head constant tells the instances apart (`Buffer Float32` uses NumLean's named host instance
-- `instTensorTypeBufferFloat32`, `Interface/Host/FloatTensorType.lean`, since NumLean `be9f361a`; before, the one
-- of its `RealModelOps`).
run_cmd liftTermElabM do
  let head ← instanceHead (← `(NumLean.TensorType (NumLean.Buffer Float32)))
  if head == ``NumLean.instTensorTypeCLBuffer then throwError "the check cannot tell the instances apart"
  if head != ``NumLean.instTensorTypeBufferFloat32 then throwError "unexpected generic instance {head}"

#synth NumLean.TensorType (NumLean.CLBuffer Float32)
#synth NumLean.TensorType (NumLean.CLBuffer NumLean.Complex32)

namespace OpenCLTests.TensorTypeInstance

open NumLean Tensor
open OpenCLTests.CLBuffer (inside sameElems)
open OpenCLTests.TensorTypeKernels (rowMajorAt colMajorAt injective_rowMajorAt injective_colMajorAt
  injective_linearize_pair pushTable)

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.TensorTypeInstance: {msg}")

section Ops

variable {K KCL : Type} {n : Nat} [ByteRepr K n] [NeZero n] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]

/-- The host tensor of `N` elements `gen (seed + i)`. -/
def hostTensor (gen : Nat → K) (N seed : Nat) : Tensor K (Fin N) :=
  Tensor.ofFn fun i => gen (seed + i.val)

/-- `TensorType.copySlice` with an exclusive device `dst`: `launches` launches and nothing else. A
shared `dst` adds one allocation (the original is unchanged). -/
def copySliceCase (label : String) (gen : Nat → K) {r : Rank} {shape : Shape r} {ns m : Nat}
    (srcMap : Layout shape h(ns)) (dstMap : Layout shape h(m)) (hinj : dstMap.Injective) : IO Unit := do
  let srcH := hostTensor gen ns 1000
  let dstH := hostTensor gen m 0
  let expected := (TensorType.copySlice (Ks := Buffer K) srcH srcMap dstH dstMap hinj).data
  let srcD : (CL K)^[ns] ← inside Tensor.ofHost srcH
  let dstD : (CL K)^[m] ← inside Tensor.ofHost dstH
  let ref ← IO.mkRef (some dstD)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o =>
      (o.map fun x => TensorType.copySlice (Ks := CLBuffer K) srcD srcMap x dstMap hinj, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == { kernelLaunches := 1 }) s!"{label}: copySlice exclusive counters {repr d}"
  check (sameElems res.data.toBuffer expected) s!"{label}: copySlice differs from the host"
  -- shared
  let dstS : (CL K)^[m] ← inside Tensor.ofHost dstH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (x : (CL K)^[m]) => TensorType.copySlice (Ks := CLBuffer K) srcD srcMap x dstMap hinj) dstS)
  check (d == { kernelLaunches := 1, allocations := 1 }) s!"{label}: copySlice shared counters {repr d}"
  check (sameElems res.data.toBuffer expected) s!"{label}: copySlice shared differs from the host"
  check (sameElems dstS.data.toBuffer dstH.data) s!"{label}: copySlice changed the shared original"

/-- `copySliceSelf` and `swapSliceSelf` through `TensorType.*`: exclusive `data`, 1 launch. -/
def selfCase (label : String) (gen : Nat → K) {r : Rank} {shape : Shape r} {m : Nat}
    (map map' : Layout shape h(m)) (hmap : map.Injective) (hmap' : map'.Injective)
    (h : Disjoint map.range map'.range) : IO Unit := do
  let dataH := hostTensor gen m 0
  let expC := (TensorType.copySliceSelf (Ks := Buffer K) dataH map map' hmap' h).data
  let expS := (TensorType.swapSliceSelf (Ks := Buffer K) dataH map map' hmap hmap' h).data
  let d1 : (CL K)^[m] ← inside Tensor.ofHost dataH
  let ref ← IO.mkRef (some d1)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o =>
      (o.map fun x => TensorType.copySliceSelf (Ks := CLBuffer K) x map map' hmap' h, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == { kernelLaunches := 1 }) s!"{label}: copySliceSelf counters {repr d}"
  check (sameElems res.data.toBuffer expC) s!"{label}: copySliceSelf differs from the host"
  let d2 : (CL K)^[m] ← inside Tensor.ofHost dataH
  let ref ← IO.mkRef (some d2)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o =>
      (o.map fun x => TensorType.swapSliceSelf (Ks := CLBuffer K) x map map' hmap hmap' h, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == { kernelLaunches := 1 }) s!"{label}: swapSliceSelf counters {repr d}"
  check (sameElems res.data.toBuffer expS) s!"{label}: swapSliceSelf differs from the host"

/-- `TensorType.copyGather`: 1 launch, 2 allocations (result and table), `m * 8` bytes up. -/
def gatherCase (label : String) (gen : Nat → K) (m n' width : Nat) (table : List Nat) : IO Unit := do
  let some map := OpenCLTests.TensorTypeKernels.lookupOf? m n' (pushTable table) | check false s!"{label}: invalid table"
  let srcH := hostTensor gen (n' * width) 1000
  let expected := (TensorType.copyGather (Ks := Buffer K) (width := width) srcH map).data
  let srcD : (CL K)^[(n' * width)] ← inside Tensor.ofHost srcH
  let (res, d) ← OpenCL.withCounters
    (inside (fun (x : (CL K)^[(n' * width)]) =>
      TensorType.copyGather (Ks := CLBuffer K) (width := width) x map) srcD)
  check (d == { kernelLaunches := 1, allocations := 2, bytesUp := m * 8 }) s!"{label}: copyGather counters {repr d}"
  check (sameElems res.data.toBuffer expected) s!"{label}: copyGather differs from the host"

def tensorOps (label : String) (gen : Nat → K) : IO Unit := do
  let t := fun (s : String) => s!"{label} {s}"
  copySliceCase (KCL := KCL) (t "copySlice 5x7") gen (colMajorAt h(5, 7) 40 3 (by decide))
    (rowMajorAt h(5, 7) 39 4 (by decide)) (injective_rowMajorAt _ _ _ _)
  copySliceCase (KCL := KCL) (t "copySlice 300x300") gen (colMajorAt h(300, 300) 90000 0 (by decide))
    (rowMajorAt h(300, 300) 90000 0 (by decide)) (injective_rowMajorAt _ _ _ _)
  selfCase (KCL := KCL) (t "interleaved") gen
    ((FinHTupleMap.id h(37)).pair (FinHTupleMap.point h(2) h(0))).linearizeRowMajor
    ((FinHTupleMap.id h(37)).pair (FinHTupleMap.point h(2) h(1))).linearizeRowMajor
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (injective_linearize_pair (FinHTupleMap.Lemmas.injective_id _) (FinHTupleMap.Lemmas.injective_point _ _))
    (FinHTupleMap.Lemmas.disjoint_range_linearize
      (FinHTupleMap.Lemmas.disjoint_range_pair_right (FinHTupleMap.Lemmas.disjoint_range_point (by simp))))
  gatherCase (KCL := KCL) (t "gather w=3") gen 7 6 3 [5, 5, 0, 3, 3, 1, 0]
  gatherCase (KCL := KCL) (t "gather w=16") gen 6 5 16 [4, 0, 2, 2, 1, 4]

end Ops

def f32 (i : Nat) : Float32 := OpenCLTests.TensorTransfer.f32 i
def c32 (i : Nat) : Complex32 := OpenCLTests.TensorTransfer.c32 i

def run : IO Unit := do
  tensorOps (KCL := CLFloat32) "Float32" f32
  tensorOps (KCL := CLComplex32) "Complex32" c32
  IO.println "OpenCLTests.TensorTypeInstance: ok"

end OpenCLTests.TensorTypeInstance
