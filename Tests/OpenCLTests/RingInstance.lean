/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import Lean
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTypeKernels
import OpenCLTests.RingElementwise
import OpenCLTests.TensorTypeInstance

/-!
# The instances `TensorRingOps (CLBuffer K) (CL K)`: selection and the class path

* **Selection** (checked when this module is built): `TensorRingOps` at the four device scalars resolves to the
  instances of NumLean's kernel language (`NumLean.KernelLang.instTensorRingOpsCLFloat32`, …,
  `Kernel/RingInstance.lean`), not to NumLean's low-priority generic `instTensorRingOpsOfArrayType`, which also
  applies to `CLBuffer K`; `TensorScatterAddOps` to `NumLean.KernelLang.instTensorScatterAddOpsCLFloat32`, …
  (`Kernel/Scatter.lean`). The check looks
  at the head constant of the instance found; a control shows that `Buffer Float32` resolves to other instances.
* **The class path** (run time, group `RingInstance`). Each method is called through the class, under
  `[TensorRingOps Ks K]` binders (NumLean's methods do not elaborate directly at a concrete storage), on
  `(CL K)^[4096]` and on 17×33 (×9) matrices for `gemv`, `ger` and `gemm`, for the four scalars. Each result is
  bit-identical to the structure the instance is (`deviceRingOps32/64`, `deviceCxLanes32/64`) on the same fresh
  operands, and the counters of both are pinned exactly (`wantReal`, `wantComplex`; before 2026-11-22 the
  instance was the hand-written kernels and the reference their wrappers `CLScalar.*`, whose own tests are the
  groups `RingElementwise`, `RingReduce`, `RingGemv`, `RingGemm`); 0 syncs, 0 bytes down and 0 scalar transfers
  everywhere: no per-element path.
* **Smoke**: NumLean's `x + y`, `x - y`, `a • x` and `Axpy.axpy` on `(CL Float32)^[n]` go through the class
  and are one launch, 0 allocations (exclusive operand) and 0 syncs each; the results equal the host
  evaluation bitwise (`Axpy.axpy`: NumLean's kernel structure `tensorRingOpsByLanes` interpreted on host
  tensors, the same fused kernel; re-pinned 2026-11-22 from the generic loop, whose `a * x + y` rounds twice).
-/

open Lean Elab Command Meta

-- `instanceHead` (the head constant of the instance found for a type) is that of `OpenCLTests.TensorTypeInstance`.

/-- Fails the build unless `ty` is found as the constant `want`. -/
def checkSelectedAs (ty : Term) (want : Name) : CommandElabM Unit := liftTermElabM do
  let head ← instanceHead ty
  unless head == want do
    throwError "{ty} resolves to {head}, not {want}"

-- the library's instances: NumLean's kernel language (`Kernel/RingInstance.lean`, since 2026-11-22: before, the
-- hand-written `instTensorRingOpsCLBuffer`, now `HandWritten.tensorRingOps`, a reference that is no instance)
run_cmd checkSelectedAs (← `(NumLean.TensorRingOps (NumLean.CLBuffer Float32) NumLean.CLFloat32)) (``NumLean.KernelLang.instTensorRingOpsCLFloat32)
run_cmd checkSelectedAs (← `(NumLean.TensorRingOps (NumLean.CLBuffer NumLean.Complex32) NumLean.CLComplex32)) (``NumLean.KernelLang.instTensorRingOpsCLComplex32)
run_cmd checkSelectedAs (← `(NumLean.TensorRingOps (NumLean.CLBuffer NumLean.Float64) NumLean.CLFloat64)) (``NumLean.KernelLang.instTensorRingOpsCLFloat64)
run_cmd checkSelectedAs (← `(NumLean.TensorRingOps (NumLean.CLBuffer NumLean.Complex64) NumLean.CLComplex64)) (``NumLean.KernelLang.instTensorRingOpsCLComplex64)
run_cmd checkSelectedAs (← `(NumLean.TensorScatterAddOps (NumLean.CLBuffer Float32) NumLean.CLFloat32)) (``NumLean.KernelLang.instTensorScatterAddOpsCLFloat32)
run_cmd checkSelectedAs (← `(NumLean.TensorScatterAddOps (NumLean.CLBuffer NumLean.Complex32) NumLean.CLComplex32)) (``NumLean.KernelLang.instTensorScatterAddOpsCLComplex32)
run_cmd checkSelectedAs (← `(NumLean.TensorScatterAddOps (NumLean.CLBuffer NumLean.Float64) NumLean.CLFloat64)) (``NumLean.KernelLang.instTensorScatterAddOpsCLFloat64)
run_cmd checkSelectedAs (← `(NumLean.TensorScatterAddOps (NumLean.CLBuffer NumLean.Complex64) NumLean.CLComplex64)) (``NumLean.KernelLang.instTensorScatterAddOpsCLComplex64)

-- Controls: `Buffer Float32` uses other instances (so the head constant tells them apart).
run_cmd liftTermElabM do
  let h ← instanceHead (← `(NumLean.TensorRingOps (NumLean.Buffer Float32) Float32))
  if h == ``NumLean.KernelLang.instTensorRingOpsCLFloat32 then throwError "the check cannot tell the instances apart"
  -- NumLean's instance for `Float32` on host buffers is the dispatch of the compiled kernels since its instance
  -- switch (NumLean `4da3d31d`); before, it was `RealModelOps.toTensorRingOps`
  if h != ``NumLean.KernelLang.Host.tensorRingOpsAuto32 then throwError "unexpected generic instance {h}"
  let h ← instanceHead (← `(NumLean.TensorScatterAddOps (NumLean.Buffer Float32) Float32))
  if h == ``NumLean.KernelLang.instTensorScatterAddOpsCLFloat32 then throwError "the check cannot tell the instances apart"
  -- NumLean's instance for `Float32` on host buffers is the named compiled scatter-add since NumLean `be9f361a`;
  -- before, the generic `instTensorScatterAddOpsOfArrayType`
  if h != ``NumLean.instTensorScatterAddOpsBufferFloat32 then throwError "unexpected generic instance {h}"

#synth NumLean.TensorRingOps (NumLean.CLBuffer Float32) NumLean.CLFloat32
#synth NumLean.TensorRingOps (NumLean.CLBuffer NumLean.Complex32) NumLean.CLComplex32
#synth NumLean.TensorScatterAddOps (NumLean.CLBuffer Float32) NumLean.CLFloat32
#synth NumLean.TensorScatterAddOps (NumLean.CLBuffer NumLean.Complex32) NumLean.CLComplex32
#synth NumLean.TensorRingOps (NumLean.Buffer Float32) Float32

-- NumLean's rounding laws hold on device tensors (NumLean's theorems: `Kernel/RingInstance.lean`)
#synth NumLean.LawfulRoundingTensorRingOps (NumLean.CLBuffer Float32) NumLean.CLFloat32
#synth NumLean.LawfulRoundingTensorRingOps (NumLean.CLBuffer NumLean.Float64) NumLean.CLFloat64
#synth NumLean.LawfulRoundingComplexTensorRingOps (NumLean.CLBuffer NumLean.Complex32) NumLean.CLComplex32
#synth NumLean.LawfulRoundingComplexTensorRingOps (NumLean.CLBuffer NumLean.Complex64) NumLean.CLComplex64

open NumLean in
/-- NumLean's generic dot-product bound, used at device vectors. -/
example {N : Nat} (xs ys : (CL Float32)^[N]) :=
  LawfulRoundingTensorRingOps.tensorDot_id_error_le (Ks := CLBuffer Float32) xs ys

namespace OpenCLTests.RingInstance

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.TensorTypeKernels (rowMajorAt injective_rowMajorAt disjoint_contiguous1D)
open OpenCLTests.RingElementwise (Ty allBits hostTensor)

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.RingInstance: {msg}")

/-! ### The methods through the classes, under class binders -/

section ViaClass

variable {Ks K : Type} [RingOps K] [Star K] [ArrayType Ks K] [HasDefaultFlatRepr K Ks]

def viaSum [T : TensorRingOps Ks K] {n : Nat} {r : Rank} {shape : Shape r} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) : K :=
  TensorRingOps.tensorSum (Ks := Ks) xs xmap

def viaAxpy [T : TensorRingOps Ks K] {m n : Nat} {r : Rank} {shape : Shape r} (a : K) (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (h : ymap.Injective) :
    Tensor K (Fin m) :=
  TensorRingOps.tensorAxpy (Ks := Ks) a xs xmap ys ymap h

def viaAxpySelf [T : TensorRingOps Ks K] {n : Nat} {r : Rank} {shape : Shape r} (a : K)
    (data : Tensor K (Fin n)) (srcMap dstMap : Layout shape h(n)) (hd : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) : Tensor K (Fin n) :=
  TensorRingOps.tensorAxpySelf (Ks := Ks) a data srcMap dstMap hd h

def viaScal [T : TensorRingOps Ks K] {n : Nat} {r : Rank} {shape : Shape r} (a : K) (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (h : xmap.Injective) : Tensor K (Fin n) :=
  TensorRingOps.tensorScal (Ks := Ks) a xs xmap h

def viaDot [T : TensorRingOps Ks K] {m n : Nat} {r : Rank} {shape : Shape r} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) : K :=
  TensorRingOps.tensorDot (Ks := Ks) xs xmap ys ymap

def viaMul [T : TensorRingOps Ks K] {m n : Nat} {r : Rank} {shape : Shape r} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (h : ymap.Injective) :
    Tensor K (Fin m) :=
  TensorRingOps.tensorMul (Ks := Ks) xs xmap ys ymap h

def viaGemv [T : TensorRingOps Ks K] {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    (conjA : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) (y : Tensor K (Fin yn)) (ymap : Layout rows h(yn))
    (h : ymap.Injective) : Tensor K (Fin yn) :=
  TensorRingOps.tensorGemv (Ks := Ks) conjA alpha beta A amap x xmap y ymap h

def viaGemvNew [T : TensorRingOps Ks K] {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    (conjA : Bool) (alpha : K) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) : Tensor K (Fin rows.numel) :=
  TensorRingOps.tensorGemvNew (Ks := Ks) conjA alpha A amap x xmap

def viaGer [T : TensorRingOps Ks K] {an xn yn : Nat} {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}
    (alpha : K) (x : Tensor K (Fin xn)) (xmap : Layout rows h(xn)) (y : Tensor K (Fin yn))
    (ymap : Layout cols h(yn)) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (h : amap.Injective) : Tensor K (Fin an) :=
  TensorRingOps.tensorGer (Ks := Ks) alpha x xmap y ymap A amap h

def viaGemm [T : TensorRingOps Ks K] {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri}
    {js : Shape rj} {ks : Shape rk} (conjA conjB : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (C : Tensor K (Fin cn))
    (cmap : Layout (.prod bs (.prod is js)) h(cn)) (h : cmap.Injective) : Tensor K (Fin cn) :=
  TensorRingOps.tensorGemm (Ks := Ks) conjA conjB alpha beta A amap B bmap C cmap h

def viaGemmNew [T : TensorRingOps Ks K] {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri}
    {js : Shape rj} {ks : Shape rk} (conjA conjB : Bool) (alpha : K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) : Tensor K (Fin (bs.prod (is.prod js)).numel) :=
  TensorRingOps.tensorGemmNew (Ks := Ks) conjA conjB alpha A amap B bmap

end ViaClass

section ViaScatterClass

variable {Ks K : Type} [Add K] [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [TS : TensorScatterAddOps Ks K]

def viaScatter {m n : Nat} {r : Rank} {shape : Shape r} (src : Tensor K (Fin n))
    (srcMap : Layout shape h(n)) (dst : Tensor K (Fin m)) (dstMap : Layout shape h(m)) :
    Tensor K (Fin m) :=
  TensorScatterAddOps.tensorScatterAdd (Ks := Ks) src srcMap dst dstMap

end ViaScatterClass

/-! ### Cases -/

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL] [CLRoundingSpec K]

/-- The counter assertions that failed; reported together at the end of `run`. -/
initialize counterFailures : IO.Ref (Array String) ← IO.mkRef #[]

/-- Runs `viaClass` and `viaWrapper` (the structure the instance should be, or the hand-written scatter-add) on
fresh operands made by `mk` (consumed, so exclusive): the bits of the results must be equal and both runs must
have the counters `want`. -/
def both {α β : Type} (label : String) (mk : IO α) (viaClass viaWrapper : α → β)
    (bits : β → IO (Array UInt64)) (want : OpenCL.Counters) (want2 : Option OpenCL.Counters := none) :
    IO Unit := do
  let run (f : α → β) : IO (Array UInt64 × OpenCL.Counters) := do
    let a ← mk
    let ref ← IO.mkRef (some a)
    let (r?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map f, none)
    let some r := r? | throw (IO.userError s!"OpenCLTests.RingInstance: {label}: lost")
    return (← bits r, d)
  -- a first call of each, not counted: constants of the code (a placeholder operand) are uploaded once
  let _ ← run viaClass
  let _ ← run viaWrapper
  let (b1, d1) ← run viaClass
  let (b2, d2) ← run viaWrapper
  -- the counters are collected (`counterFailures`) so that one run shows every mismatch
  unless d1 == want do
    counterFailures.modify (·.push s!"{label}: class counters {repr d1}, expected {repr want}")
  unless d2 == want2.getD want do
    counterFailures.modify (·.push s!"{label}: structure counters {repr d2}, expected {repr (want2.getD want)}")
  check (b1 == b2) s!"{label}: the class result differs from the structure's"
  IO.println s!"RingInstance: {label}: class = structure bitwise, counters {repr d1}"

def tensorBits (ty : Ty K) {N : Nat} (t : (CL K)^[N]) : IO (Array UInt64) :=
  return allBits ty t.data.toBuffer

def scalarBits (ty : Ty K) (s : CL K) : IO (Array UInt64) := do
  let v : K ← inside OpenCLType.toHost s
  return (ty.comps v).map OpenCLTests.RingElementwise.Comp.bits

def dev {N : Nat} (ty : Ty K) (seed : Nat) : IO ((CL K)^[N]) :=
  inside Tensor.ofHost (hostTensor ty.gen N seed)

/-- The counters of one call of each method of the instance (row-major operands of the sizes below; the scatter-add
is the hand-written instance, which is not replaced yet). -/
structure Want where
  sum : OpenCL.Counters
  vec : OpenCL.Counters := { kernelLaunches := 1 }
  scal : OpenCL.Counters := { kernelLaunches := 1 }
  axpySelf : OpenCL.Counters := { kernelLaunches := 1 }
  gemv : OpenCL.Counters
  gemvNew : OpenCL.Counters
  ger : OpenCL.Counters
  gemm : OpenCL.Counters
  gemmNew : OpenCL.Counters
  /-- The instance (the hand-written kernel it is compared with: one launch). -/
  scatter : OpenCL.Counters := { kernelLaunches := 1 }

/-- All ten methods for one scalar type: the instance found at the scalar (`inst`) is the structure `S` of NumLean's
kernels, bit for bit, with the counters `w`. -/
def runType [inst : TensorRingOps (CLBuffer K) (CL K)] [sinst : TensorScatterAddOps (CLBuffer K) (CL K)] (ty : Ty K) (S : TensorRingOps (CLBuffer K) (CL K)) (w : Want) :
    IO Unit := do
  let lab := fun (s : String) => s!"{ty.label} {s}"
  let a : CL K := OpenCLType.toDevice ty.scalar
  let b : CL K := OpenCLType.toDevice ty.scalar
  let id4096 : Layout h(4096) h(4096) := Layout.id h(4096)
  let inj4096 : id4096.Injective := FinHTupleMap.Lemmas.injective_id _
  let one : OpenCL.Counters := { kernelLaunches := 1 }
  -- vectors
  both (lab "tensorSum") (dev (KCL := KCL) (N := 4096) ty 0)
    (fun x => viaSum (Ks := CLBuffer K) (T := inst) x id4096) (fun x => viaSum (T := S) x id4096)
    (scalarBits ty) w.sum
  both (lab "tensorAxpy") (do return (← dev (KCL := KCL) (N := 4096) ty 0, ← dev (KCL := KCL) (N := 4096) ty 77))
    (fun p => viaAxpy (Ks := CLBuffer K) (T := inst) a p.1 id4096 p.2 id4096 inj4096)
    (fun p => viaAxpy (T := S) a p.1 id4096 p.2 id4096 inj4096) (tensorBits ty) w.vec
  both (lab "tensorScal") (dev (KCL := KCL) (N := 4096) ty 0)
    (fun x => viaScal (Ks := CLBuffer K) (T := inst) a x id4096 inj4096) (fun x => viaScal (T := S) a x id4096 inj4096)
    (tensorBits ty) w.scal
  both (lab "tensorDot") (do return (← dev (KCL := KCL) (N := 4096) ty 0, ← dev (KCL := KCL) (N := 4096) ty 77))
    (fun p => viaDot (Ks := CLBuffer K) (T := inst) p.1 id4096 p.2 id4096)
    (fun p => viaDot (T := S) p.1 id4096 p.2 id4096) (scalarBits ty) w.sum
  both (lab "tensorMul") (do return (← dev (KCL := KCL) (N := 4096) ty 0, ← dev (KCL := KCL) (N := 4096) ty 77))
    (fun p => viaMul (Ks := CLBuffer K) (T := inst) p.1 id4096 p.2 id4096 inj4096)
    (fun p => viaMul (T := S) p.1 id4096 p.2 id4096 inj4096) (tensorBits ty) w.vec
  -- the two halves of 8192 elements
  let lo : Layout h(4096) h(8192) := Layout.contiguous1D (len := 4096) (n := 8192) 0 (by omega)
  let hi : Layout h(4096) h(8192) := Layout.contiguous1D (len := 4096) (n := 8192) 4096 (by omega)
  let hhi : hi.Injective := FinHTupleMap.Lemmas.injective_contiguous1D _ _
  let hdis : Disjoint lo.range hi.range := disjoint_contiguous1D 0 4096 (by omega) (by omega) (by omega)
  both (lab "tensorAxpySelf") (dev (KCL := KCL) (N := 8192) ty 0)
    (fun d => viaAxpySelf (Ks := CLBuffer K) (T := inst) a d lo hi hhi hdis)
    (fun d => viaAxpySelf (T := S) a d lo hi hhi hdis) (tensorBits ty) w.axpySelf
  -- scatter-add into an injective destination: the instance (NumLean's `scatterRedN`, `Kernel/Scatter.lean`)
  -- against the hand-written kernel, the exact result both
  both (lab "tensorScatterAdd") (do return (← dev (KCL := KCL) (N := 4096) ty 0, ← dev (KCL := KCL) (N := 4096) ty 77))
    (fun p => viaScatter (Ks := CLBuffer K) (TS := sinst) p.1 id4096 p.2 id4096)
    (fun p => CLScalar.tensorScatterAdd p.1 id4096 p.2 id4096) (tensorBits ty) w.scatter (some one)
  -- matrices: A is 17×33, x has 33 entries, y 17
  let r17 : Layout h(17) h(17) := Layout.id h(17)
  let c33 : Layout h(33) h(33) := Layout.id h(33)
  let c9 : Layout h(9) h(9) := Layout.id h(9)
  let a1733 : Layout (h(17).prod h(33)) h(561) := rowMajorAt (h(17).prod h(33)) 561 0 (by decide)
  let ha1733 : a1733.Injective := injective_rowMajorAt _ _ _ _
  both (lab "tensorGemv") (do return (← dev (KCL := KCL) (N := 561) ty 0, ← dev (KCL := KCL) (N := 33) ty 5,
      ← dev (KCL := KCL) (N := 17) ty 9))
    (fun p => viaGemv (Ks := CLBuffer K) (T := inst) false a (some b) p.1 a1733 p.2.1 c33 p.2.2 r17
      (FinHTupleMap.Lemmas.injective_id _))
    (fun p => viaGemv (T := S) false a (some b) p.1 a1733 p.2.1 c33 p.2.2 r17 (FinHTupleMap.Lemmas.injective_id _))
    (tensorBits ty) w.gemv
  both (lab "tensorGemvNew") (do return (← dev (KCL := KCL) (N := 561) ty 0, ← dev (KCL := KCL) (N := 33) ty 5))
    (fun p => viaGemvNew (Ks := CLBuffer K) (T := inst) true a p.1 a1733 p.2 c33)
    (fun p => viaGemvNew (T := S) true a p.1 a1733 p.2 c33) (tensorBits ty) w.gemvNew
  both (lab "tensorGer") (do return (← dev (KCL := KCL) (N := 17) ty 5, ← dev (KCL := KCL) (N := 33) ty 9,
      ← dev (KCL := KCL) (N := 561) ty 0))
    (fun p => viaGer (Ks := CLBuffer K) (T := inst) a p.1 r17 p.2.1 c33 p.2.2 a1733 ha1733)
    (fun p => viaGer (T := S) a p.1 r17 p.2.1 c33 p.2.2 a1733 ha1733) (tensorBits ty) w.ger
  -- gemm 17×33×9
  let b339 : Layout (h(33).prod h(9)) h(297) := rowMajorAt (h(33).prod h(9)) 297 0 (by decide)
  let c179 : Layout (h(17).prod h(9)) h(153) := rowMajorAt (h(17).prod h(9)) 153 0 (by decide)
  let hc179 : c179.Injective := injective_rowMajorAt _ _ _ _
  have _ := c9
  -- unbatched calls: the rank-0 batch (`FinHTupleMap.unitBatch`)
  both (lab "tensorGemm") (do return (← dev (KCL := KCL) (N := 561) ty 0, ← dev (KCL := KCL) (N := 297) ty 5,
      ← dev (KCL := KCL) (N := 153) ty 9))
    (fun p => viaGemm (Ks := CLBuffer K) (T := inst) false false a (some b) p.1 a1733.unitBatch p.2.1 b339.unitBatch p.2.2
      c179.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hc179))
    (fun p => viaGemm (T := S) false false a (some b) p.1 a1733.unitBatch p.2.1 b339.unitBatch p.2.2
      c179.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hc179)) (tensorBits ty) w.gemm
  both (lab "tensorGemmNew") (do return (← dev (KCL := KCL) (N := 561) ty 0, ← dev (KCL := KCL) (N := 297) ty 5))
    (fun p => viaGemmNew (Ks := CLBuffer K) (T := inst) true false a p.1 a1733.unitBatch p.2 b339.unitBatch)
    (fun p => viaGemmNew (T := S) true false a p.1 a1733.unitBatch p.2 b339.unitBatch) (tensorBits ty) w.gemmNew

end Cases

/-! ### Smoke: NumLean's operators on `(CL Float32)^[n]` -/

abbrev CLVec (n : Nat) := (CL Float32)^[n]

def f32 (i : Nat) : Float32 := (Float32.ofNat ((i * 7919) % 2001) - 1000.0) * 0.0137

def smoke : IO Unit := do
  let n := 4096
  let xH : Float32^[n] := Tensor.ofFn fun i => f32 i.val
  let yH : Float32^[n] := Tensor.ofFn fun i => f32 (i.val + 77)
  let mk (h : Float32^[n]) : IO (CLVec n) := inside Tensor.ofHost h
  let same (d : CLVec n) (h : Float32^[n]) : IO Bool := do
    let back : Float32^[n] ← inside Tensor.toHost d
    return allBits OpenCLTests.RingElementwise.f32Ty back.data == allBits OpenCLTests.RingElementwise.f32Ty h.data
  let one : OpenCL.Counters := { kernelLaunches := 1 }
  let run (label : String) (f : CLVec n × CLVec n → CLVec n) (expected : Float32^[n]) : IO Unit := do
    let p1 ← mk xH
    let p2 ← mk yH
    let p := (p1, p2)
    let ref ← IO.mkRef (some p)
    let (r?, d) ← OpenCL.withCounters do ref.modifyGet fun o => (o.map f, none)
    let some r := r? | check false s!"{label}: lost"
    check (d == one) s!"{label}: counters {repr d}"
    check (← same r expected) s!"{label}: differs from the host"
    IO.println s!"RingInstance: {label}: 1 launch, 0 allocations, 0 syncs, equals the host"
  run "x + y" (fun p => p.1 + p.2) (xH + yH)
  run "x - y" (fun p => p.1 - p.2) (xH - yH)
  run "(2 : CL Float32) • x" (fun p => (2 : CLFloat32) • p.1) ((2 : Float32) • xH)
  -- the reference is NumLean's kernel structure interpreted on the host (the same kernels, fused: `fma(a, x, y)`),
  -- not the generic loop `a * x + y`: the instance of the device is the kernel structure since 2026-11-22
  run "Axpy.axpy a x y" (fun p => Axpy.axpy (3 : CLFloat32) p.1 p.2) (letI : TensorRingOps (Buffer Float32) Float32 := KernelLang.tensorRingOpsByLanes OpenCL.Tuning.current.f32; Axpy.axpy (3 : Float32) xH yH)

/-- The counters of the real structures (`deviceRingOps32/64`): one launch per method below `2 ^ 14` entries, a
fresh output of one entry for the reductions; `gemv` and `gemm` with `beta` are the fresh product and its update
into `y`/`C` (two launches); the fresh products store every entry (no fill). -/
def wantReal : Want :=
  { sum := { kernelLaunches := 1, allocations := 1 }
    gemv := { kernelLaunches := 2, allocations := 1 }
    gemvNew := { kernelLaunches := 1, allocations := 1 }
    ger := { kernelLaunches := 1 }
    gemm := { kernelLaunches := 2, allocations := 1 }
    gemmNew := { kernelLaunches := 1, allocations := 1 } }

/-- The counters of the complex structures (`deviceCxLanes32/64`, NumLean's `Cx.tensorRingOpsLanes`): the
reductions are one launch below `2 ^ 15` entries into a fresh pair read as the complex scalar, `gemv` is the
product and its update, `ger` is one launch over the entries of the matrix, the matrix products read plain
operands as they are and store every entry of the fresh product (no fill), and `gemm` with `beta` is the fresh
product and its update into `C` (2026-11-23; before: three launches and five allocations per reduction, four
launches per `ger`, the operands of the products gathered and the fresh product filled). -/
def wantComplex : Want :=
  { sum := { kernelLaunches := 1, allocations := 1 }
    axpySelf := { kernelLaunches := 2, allocations := 1 }
    gemv := { kernelLaunches := 2, allocations := 1 }
    gemvNew := { kernelLaunches := 1, allocations := 1 }
    ger := { kernelLaunches := 1 }
    gemm := { kernelLaunches := 2, allocations := 1 }
    gemmNew := { kernelLaunches := 1, allocations := 1 }
    scatter := { kernelLaunches := 2 } }

/-- The counters of `deviceCxLanes64` (`Cx.tensorRingOpsLanes true`): as `wantComplex`, but the reductions of the
`4096` entries of the test are two launches (lanes, then the tree) into two fresh outputs: for `Complex64` one
group is one launch only below `2 ^ 12` entries (`DeviceTune.c64`; one group of complex `double` products is bound
by the rate of one compute unit). -/
def wantComplex64 : Want :=
  { wantComplex with sum := { kernelLaunches := 2, allocations := 2 } }

def run : IO Unit := do
  runType (KCL := CLFloat32) OpenCLTests.RingElementwise.f32Ty KernelLang.deviceRingOps32 wantReal
  runType (KCL := CLComplex32) OpenCLTests.RingElementwise.c32Ty KernelLang.deviceCxLanes32 wantComplex
  runType (KCL := CLFloat64) OpenCLTests.RingElementwise.f64Ty KernelLang.deviceRingOps64 wantReal
  runType (KCL := CLComplex64) OpenCLTests.RingElementwise.c64Ty KernelLang.deviceCxLanes64 wantComplex64
  let fs ← counterFailures.get
  check fs.isEmpty s!"counters:\n{"\n".intercalate fs.toList}"
  smoke
  IO.println "OpenCLTests.RingInstance: ok"

end OpenCLTests.RingInstance
