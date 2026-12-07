/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelOpsUtil
import NumLean.Kernel.Ring.TensorRingOps

/-!
# NumLean's API on device tensors with the generated kernels as the tensor algebra

`NumLean.KernelLang.deviceRingOps32` and `deviceRingOps64` (`NumLeanOpenCL/Kernel/Ring.lean`) are
`TensorRingOps (CLBuffer K) (CL K)` by generated kernels, and the instances of the library
(`Kernel/RingInstance.lean`). Here NumLean's API (`Axpy.axpy`, `inner`, `Tensor.sum`, `Tensor.matVecMul`,
`Tensor.matMul`) is elaborated **with the generated structure as the instance** (the functions below take the
instance as an argument, and `run` passes `deviceRingOps32`/`deviceRingOps64`), and its results on device tensors
are compared with the results of the same API on host tensors (NumLean's host instance):

* **within rounding**: the generated kernels fuse (`a * x + y` is one `fma`) and reorder sums (lanes and a
  halving tree), so the values are not those of the host bit for bit; they are within a few units of the
  rounding bound of the operation (the tolerance is stated at each check);
* the operands are not changed, and a call makes no sync.

The bits of these methods are tested against the interpreted kernels in `KernelRing`; the rounding laws are
`NumLean.KernelLang.lawfulRounding_deviceRingOps32`/`…64`.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil OpenCLTests.KernelOpsUtil

namespace OpenCLTests.RingGenerated

/-- A host scalar as a `Float`, for tolerances. -/
class ToF (K : Type) where
  toF : K → Float
  eps : Float

instance : ToF Float32 := ⟨fun x => x.toFloat, 1.1920929e-7⟩
instance : ToF Float64 := ⟨fun x => x, 2.220446049250313e-16⟩

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [ROps K] [ROps KCL] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K] [ToF K]
  [TensorRingOps (Buffer K) K] [TensorRingOps (CLBuffer K) KCL]

/-- The largest `|d - h| / (|h| + scale)` over two arrays, in units of `eps`. -/
def worst (h d : Array K) (scale : Float) : Float :=
  if h.size != d.size then 1e30
  else (Array.zipWith (fun a b => (ToF.toF a - ToF.toF b).abs / ((ToF.toF a).abs + scale)) h d).foldl max 0 / ToF.eps K

/-- The API on device tensors against the API on host tensors, with the instance `TensorRingOps (CLBuffer K) KCL`
of the context. -/
def api (label : String) : IO Unit := do
  let name := TestReal.name K
  let n := 5000
  let x : K^[n] := vec n (g K 31)
  let y : K^[n] := vec n (g K 32)
  let a : K := TestReal.ofFloat 0.731
  let xd : KCL^[n] ← up x
  let yd : KCL^[n] ← up y
  let ad : KCL := OpenCLType.toDevice a
  let c0 ← OpenCL.counters
  -- axpy: one fused multiply-add per entry against a product and a sum: 2 ulps of the larger operand
  let wA := worst K (Axpy.axpy a x y).data.toArray (down (Axpy.axpy ad xd yd)) 4
  check (wA ≤ 4) s!"RingGenerated {name}: Axpy.axpy differs from the host by {wA} eps (tolerance 4)"
  -- the reductions: the sum of `n` terms in another order: `n` eps of the sum of the absolute values
  let dotH := ToF.toF (inner K x y)
  let dotD := ToF.toF (OpenCLType.toHost (inner KCL xd yd) : K)
  let wD := (dotH - dotD).abs / (4.0 * n.toFloat) / ToF.eps K
  check (wD ≤ n.toFloat) s!"RingGenerated {name}: inner differs from the host by {wD} eps of the bound"
  let sumH := ToF.toF (Tensor.sum x)
  let sumD := ToF.toF (OpenCLType.toHost (Tensor.sum xd) : K)
  let wS := (sumH - sumD).abs / (2.0 * n.toFloat) / ToF.eps K
  check (wS ≤ n.toFloat) s!"RingGenerated {name}: Tensor.sum differs from the host by {wS} eps of the bound"
  -- matrix times vector and matrix times matrix
  let m := 37
  let k := 29
  let l := 23
  let A : K^[m, k] := Tensor.ofFn fun i => g K 33 (i.1.val * k + i.2.val)
  let B : K^[k, l] := Tensor.ofFn fun i => g K 34 (i.1.val * l + i.2.val)
  let v : K^[k] := vec k (g K 35)
  let Ad : KCL^[m, k] := Tensor.ofHost A
  let Bd : KCL^[k, l] := Tensor.ofHost B
  let vd : KCL^[k] ← up v
  let mvH := (Tensor.matVecMul A v).data.toArray
  let mvD := (Tensor.toHost (Tensor.matVecMul Ad vd) : K^[m]).data.toArray
  let wV := worst K mvH mvD (4.0 * k.toFloat)
  check (wV ≤ 4 * k.toFloat) s!"RingGenerated {name}: Tensor.matVecMul differs from the host by {wV} eps"
  let mmH := (Tensor.matMul A B).data.toArray
  let mmD := (Tensor.toHost (Tensor.matMul Ad Bd) : K^[m, l]).data.toArray
  let wM := worst K mmH mmD (4.0 * k.toFloat)
  check (wM ≤ 4 * k.toFloat) s!"RingGenerated {name}: Tensor.matMul differs from the host by {wM} eps"
  let cnt := (← OpenCL.counters) - c0
  -- the syncs are the reads of the results above: 2 scalars, 3 tensors
  check (cnt.hostSyncs == 5) s!"RingGenerated {name}: {cnt.hostSyncs} syncs, expected 5 (the reads of the results)"
  check (mism x.data.toArray (down xd) == 0 && mism y.data.toArray (down yd) == 0)
    s!"RingGenerated {name}: an operand changed"
  IO.println s!"RingGenerated {name}: NumLean's API with {label} as the instance, against the host: \
    Axpy.axpy within {wA} eps, inner within {wD} eps (of n eps |x|.|y|), Tensor.sum within {wS} eps, \
    Tensor.matVecMul within {wV} eps, Tensor.matMul within {wM} eps; {cnt.kernelLaunches} launches, no sync \
    besides the reads"

end

/-- The number of launches of generated code that `act` makes. -/
def generated (act : IO Unit) : IO Nat := do
  let g0 ← generatedLaunches
  act
  return (← generatedLaunches) - g0

/-- **The launches of one call of every method of `deviceRingOps32`** on row-major operands (the updated tensor
held by the call alone): the launches of generated code, the other launches (fills of the tensors of zeros that
`tensorRingOpsByLanes` makes), the allocations. Printed (they are what `docs/performance/device.md`
reports) and pinned: a change of NumLean's operations or of the driver that changes them shows here. -/
def launchCounts : IO Unit := do
  let T : TensorRingOps (CLBuffer Float32) CLFloat32 := deviceRingOps32
  let n := 1000
  let m := 40
  let id := Layout.id h(n)
  let hid : id.Injective := Layout.Lemmas.injective_id _
  let x : CLFloat32^[n] ← up (vec n (g Float32 41))
  let a : CLFloat32 := OpenCLType.toDevice (0.5 : Float32)
  let rows : Shape .leaf := h(m)
  let an := (rows.prod rows).numel
  let amap : Layout (rows.prod rows) h(an) := Layout.rowMajor _
  let hamap : amap.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  let A : CLFloat32^[an] ← up (vec an (g Float32 42))
  let v : CLFloat32^[m] ← up (vec m (g Float32 43))
  let idm := Layout.id h(m)
  let bs : Shape .leaf := h(1)
  let bn := (bs.prod (rows.prod rows)).numel
  let bmap : Layout (bs.prod (rows.prod rows)) h(bn) := Layout.rowMajor _
  let B : CLFloat32^[bn] ← up (vec bn (g Float32 44))
  let one {α β : Type} (what : String) (f : α → β) (arg : IO α) (gen fills allocs : Nat) : IO (Bool × String) := do
    let t ← arg
    let g0 ← generatedLaunches
    let (_, c) ← counted f t
    let gl := (← generatedLaunches) - g0
    let ok := gl == gen && c.kernelLaunches == gen + fills && c.allocations == allocs && c.hostSyncs == 0
    unless ok do
      IO.eprintln s!"RingGenerated: {what}: {gl} launches of generated code, {c.kernelLaunches - gl} other \
        launches, {c.allocations} allocations, {c.hostSyncs} syncs, expected {gen}, {fills}, {allocs}, 0"
    return (ok, s!"{what} {gl} + {c.kernelLaunches - gl} launches, {c.allocations} allocations")
  let lines : List (Bool × String) := [
    ← one "tensorAxpy" (fun (y : CLFloat32^[n]) => T.tensorAxpy a x id y id hid) (up (vec n (g Float32 45))) 1 0 0,
    -- `Ops.scal`: the kernel with the one buffer (NumLean `899ad3ea`; before, the former `Ops.scalR` built a placeholder
    -- operand of one entry at every call: one allocation)
    ← one "tensorScal" (fun (y : CLFloat32^[n]) => T.tensorScal a y id hid) (up (vec n (g Float32 45))) 1 0 0,
    ← one "tensorMul" (fun (y : CLFloat32^[n]) => T.tensorMul x id y id hid) (up (vec n (g Float32 45))) 1 0 0,
    -- sum and dot of `n < 2 ^ 15` entries: one group, so one launch into a fresh output (`Ops.sumByLanes`, `dotByLanes`,
    -- NumLean `6d6642f5`; before, two launches and a fill of the partial sums), and the pending scalar of the
    -- result, which is that output itself (`ofElem` of a buffer of one element shares it)
    ← one "tensorSum" (fun (y : CLFloat32^[n]) => T.tensorSum y id) (up (vec n (g Float32 45))) 1 0 1,
    ← one "tensorDot" (fun (y : CLFloat32^[n]) => T.tensorDot x id y id) (up (vec n (g Float32 45))) 1 0 1,
    -- `Ops.gemvNewByLanes`: one launch into a fresh output that it stores entirely, `A` and `x` through their layouts,
    -- `alpha` in the kernel (NumLean `f208e43f`; before, a gather of `x`, the rows into a filled tensor of zeros
    -- and a scaling)
    ← one "tensorGemvNew" (fun (y : CLFloat32^[m]) => T.tensorGemvNew false a A amap y idm) (up (vec m (g Float32 46))) 1 0 1,
    -- `Ops.gerByEntry`: one launch in place, the vectors read through their layouts (NumLean `4df66ebd`; before, two
    -- gathers and the update)
    ← one "tensorGer" (fun (y : CLFloat32^[an]) => T.tensorGer a v idm v idm y amap hamap) (up (vec an (g Float32 47))) 1 0 0,
    -- `Ops.gemmNewByBlocks`: one launch of `gemmRegB` for the batch, the plain operands read as they are, `alpha` in the
    -- kernel (NumLean `kp-device`; before, two gathers, the product and a scaling); its fresh output is never
    -- filled: the launch carries NumLean's proof that it stores every entry (`Kernel.runNewCovered`,
    -- `Gemm.Lemmas.regB_covers`, 2026-11-22; before, one fill)
    ← one "tensorGemmNew" (fun (y : CLFloat32^[bn]) => T.tensorGemmNew false false a B bmap y bmap)
      (up (vec bn (g Float32 48))) 1 0 1]
  IO.println s!"RingGenerated: one call of a method of deviceRingOps32 (launches of generated code + fills): \
    {"; ".intercalate (lines.map (·.2))}"
  check (lines.all (·.1)) "RingGenerated: the launches of a method are not the expected ones (see above)"

def run : IO Unit := do
  launchCounts
  -- with the generated structure as the instance, the API launches generated code
  let n32 ← generated (@api Float32 _ _ _ _ _ _ _ _ _ _ _ _ _ deviceRingOps32 "the generated kernels")
  check (n32 > 0) "RingGenerated: the API with deviceRingOps32 launched no generated code"
  -- with the hand-written structure it launches none: the same checks pass
  let w32 ← generated (@api Float32 _ _ _ _ _ _ _ _ _ _ _ _ _ HandWritten.tensorRingOps "the hand-written kernels")
  check (w32 == 0) s!"RingGenerated: the API with the hand-written structure launched {w32} generated kernels"
  -- with the instance of the library (`Kernel/RingInstance.lean`: since 2026-11-22 the generated structure itself;
  -- before, the hand-written kernels with the generated reductions, 2 launches) it launches what the generated
  -- structure launches
  let h32 ← generated (api Float32 "the instance of the library")
  check (h32 == n32) s!"RingGenerated: the API with the instance of the library launched {h32} generated kernels, expected {n32}"
  if ← hasFp64 then
    let n64 ← generated (@api Float64 _ _ _ _ _ _ _ _ _ _ _ _ _ deviceRingOps64 "the generated kernels")
    check (n64 > 0) "RingGenerated: the API with deviceRingOps64 launched no generated code"
  else IO.println "RingGenerated: Float64 skipped (the device has no double precision)"
  IO.println s!"RingGenerated: the API launches generated code with deviceRingOps32 as the instance ({n32} \
    launches), none with the hand-written structure, the same with the instance of the library"

end OpenCLTests.RingGenerated
