import Lean
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTypeKernels
import OpenCLTests.RingElementwise
import OpenCLTests.TensorTypeInstance

/-!
# `instTensorRingOpsCLBuffer` and `instTensorScatterAddOpsCLBuffer`: selection and the class path

* **Selection** (checked when this module is built): `TensorRingOps` and `TensorScatterAddOps` at
  `(CLBuffer Float32) CLFloat32` and `(CLBuffer Complex32) CLComplex32` resolve to
  `NumLean.instTensorRingOpsCLBuffer`, resp. `NumLean.instTensorScatterAddOpsCLBuffer`, not to NumLean's
  low-priority generic `instTensorRingOpsOfArrayType`/`instTensorScatterAddOpsOfArrayType`, which also apply
  to `CLBuffer K`. The check looks at the head constant of the instance found (the two are definitionally
  close, so `rfl` would not tell them apart); a control shows that `Buffer Float32` resolves to the generic
  instances.
* **The class path** (run time, group `RingInstance`). Each of the ten methods is called through the class,
  under `[TensorRingOps Ks K]`/`[TensorScatterAddOps Ks K]` binders (NumLean's methods do not elaborate
  directly at a concrete storage), on `(CL Float32)^[4096]` and `(CL Complex32)^[4096]` and on 17×33
  (×9) matrices for `gemv`, `ger` and `gemm`. Each result is bit-identical to the wrapper `CLScalar.*` on
  the same fresh operands, and the counters of the class path are those of the wrapper (asserted exactly):
  1 launch and nothing else for `axpy`, `axpySelf`, `scal`, `mul`, `gemv`, `ger`, `gemm` and
  `scatterAdd` (injective destination); 2 launches and 2 allocations for `sum` and `dot`; 0 syncs, 0 bytes
  down and 0 scalar transfers everywhere: no per-element path.
* **Smoke**: NumLean's `x + y`, `x - y`, `a • x` and `Axpy.axpy` on `(CL Float32)^[n]` go through the class
  and are one launch, 0 allocations (exclusive operand) and 0 syncs each; the results equal the host
  evaluation bitwise (`Axpy.axpy`: NumLean's generic loop `instTensorRingOpsOfArrayType`, named, as the
  reference: NumLean's default `TensorRingOps` of `Buffer Float32` is the size dispatch `Host.tensorRingOpsAuto32` since NumLean `4da3d31d` (fused compiled kernels from a threshold on, whose bits depend on the size class: on floats NumLean promises the rounding law only)). The end-to-end API is Phase 6.
-/

open Lean Elab Command Meta

-- `instanceHead` (the head constant of the instance found for a type) is that of `OpenCLTests.TensorTypeInstance`.

/-- Fails the build unless `ty` is found as the constant `want`. -/
def checkSelectedAs (ty : Term) (want : Name) : CommandElabM Unit := liftTermElabM do
  let head ← instanceHead ty
  unless head == want do
    throwError "{ty} resolves to {head}, not {want}"

-- the library's instance of a real scalar: the hand-written kernels with the reductions by generated kernels
-- (`Kernel/RingInstance.lean`, 2026-11-22; before, `instTensorRingOpsCLBuffer`)
run_cmd checkSelectedAs (← `(NumLean.TensorRingOps (NumLean.CLBuffer Float32) NumLean.CLFloat32)) (``NumLean.KernelLang.instTensorRingOpsCLFloat32)
run_cmd checkSelectedAs (← `(NumLean.TensorRingOps (NumLean.CLBuffer NumLean.Complex32) NumLean.CLComplex32)) (``NumLean.instTensorRingOpsCLBuffer)
run_cmd checkSelectedAs (← `(NumLean.TensorScatterAddOps (NumLean.CLBuffer Float32) NumLean.CLFloat32)) (``NumLean.instTensorScatterAddOpsCLBuffer)
run_cmd checkSelectedAs (← `(NumLean.TensorScatterAddOps (NumLean.CLBuffer NumLean.Complex32) NumLean.CLComplex32)) (``NumLean.instTensorScatterAddOpsCLBuffer)
-- the library's instance of a real scalar: the hand-written kernels with the reductions by generated kernels
-- (`Kernel/RingInstance.lean`, 2026-11-22; before, `instTensorRingOpsCLBuffer`)
run_cmd checkSelectedAs (← `(NumLean.TensorRingOps (NumLean.CLBuffer NumLean.Float64) NumLean.CLFloat64)) (``NumLean.KernelLang.instTensorRingOpsCLFloat64)
run_cmd checkSelectedAs (← `(NumLean.TensorRingOps (NumLean.CLBuffer NumLean.Complex64) NumLean.CLComplex64)) (``NumLean.instTensorRingOpsCLBuffer)
run_cmd checkSelectedAs (← `(NumLean.TensorScatterAddOps (NumLean.CLBuffer NumLean.Float64) NumLean.CLFloat64)) (``NumLean.instTensorScatterAddOpsCLBuffer)
run_cmd checkSelectedAs (← `(NumLean.TensorScatterAddOps (NumLean.CLBuffer NumLean.Complex64) NumLean.CLComplex64)) (``NumLean.instTensorScatterAddOpsCLBuffer)

-- Controls: `Buffer Float32` uses other instances (so the head constant tells them apart).
run_cmd liftTermElabM do
  let h ← instanceHead (← `(NumLean.TensorRingOps (NumLean.Buffer Float32) Float32))
  if h == ``NumLean.instTensorRingOpsCLBuffer then throwError "the check cannot tell the instances apart"
  -- NumLean's instance for `Float32` on host buffers is the dispatch of the compiled kernels since its instance
  -- switch (NumLean `4da3d31d`); before, it was `RealModelOps.toTensorRingOps`
  if h != ``NumLean.KernelLang.Host.tensorRingOpsAuto32 then throwError "unexpected generic instance {h}"
  let h ← instanceHead (← `(NumLean.TensorScatterAddOps (NumLean.Buffer Float32) Float32))
  if h == ``NumLean.instTensorScatterAddOpsCLBuffer then throwError "the check cannot tell the instances apart"
  -- NumLean's instance for `Float32` on host buffers is the named compiled scatter-add since NumLean `be9f361a`;
  -- before, the generic `instTensorScatterAddOpsOfArrayType`
  if h != ``NumLean.instTensorScatterAddOpsBufferFloat32 then throwError "unexpected generic instance {h}"

#synth NumLean.TensorRingOps (NumLean.CLBuffer Float32) NumLean.CLFloat32
#synth NumLean.TensorRingOps (NumLean.CLBuffer NumLean.Complex32) NumLean.CLComplex32
#synth NumLean.TensorScatterAddOps (NumLean.CLBuffer Float32) NumLean.CLFloat32
#synth NumLean.TensorScatterAddOps (NumLean.CLBuffer NumLean.Complex32) NumLean.CLComplex32
#synth NumLean.TensorRingOps (NumLean.Buffer Float32) Float32

-- NumLean's rounding laws hold on device tensors (any summation order: `Data/Ring/Rounding.lean`)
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

def viaSum [TensorRingOps Ks K] {n : Nat} {r : Rank} {shape : Shape r} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) : K :=
  TensorRingOps.tensorSum (Ks := Ks) xs xmap

def viaAxpy [TensorRingOps Ks K] {m n : Nat} {r : Rank} {shape : Shape r} (a : K) (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (h : ymap.Injective) :
    Tensor K (Fin m) :=
  TensorRingOps.tensorAxpy (Ks := Ks) a xs xmap ys ymap h

def viaAxpySelf [TensorRingOps Ks K] {n : Nat} {r : Rank} {shape : Shape r} (a : K)
    (data : Tensor K (Fin n)) (srcMap dstMap : Layout shape h(n)) (hd : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) : Tensor K (Fin n) :=
  TensorRingOps.tensorAxpySelf (Ks := Ks) a data srcMap dstMap hd h

def viaScal [TensorRingOps Ks K] {n : Nat} {r : Rank} {shape : Shape r} (a : K) (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (h : xmap.Injective) : Tensor K (Fin n) :=
  TensorRingOps.tensorScal (Ks := Ks) a xs xmap h

def viaDot [TensorRingOps Ks K] {m n : Nat} {r : Rank} {shape : Shape r} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) : K :=
  TensorRingOps.tensorDot (Ks := Ks) xs xmap ys ymap

def viaMul [TensorRingOps Ks K] {m n : Nat} {r : Rank} {shape : Shape r} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (h : ymap.Injective) :
    Tensor K (Fin m) :=
  TensorRingOps.tensorMul (Ks := Ks) xs xmap ys ymap h

def viaGemv [TensorRingOps Ks K] {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    (conjA : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) (y : Tensor K (Fin yn)) (ymap : Layout rows h(yn))
    (h : ymap.Injective) : Tensor K (Fin yn) :=
  TensorRingOps.tensorGemv (Ks := Ks) conjA alpha beta A amap x xmap y ymap h

def viaGemvNew [TensorRingOps Ks K] {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    (conjA : Bool) (alpha : K) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) : Tensor K (Fin rows.numel) :=
  TensorRingOps.tensorGemvNew (Ks := Ks) conjA alpha A amap x xmap

def viaGer [TensorRingOps Ks K] {an xn yn : Nat} {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}
    (alpha : K) (x : Tensor K (Fin xn)) (xmap : Layout rows h(xn)) (y : Tensor K (Fin yn))
    (ymap : Layout cols h(yn)) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (h : amap.Injective) : Tensor K (Fin an) :=
  TensorRingOps.tensorGer (Ks := Ks) alpha x xmap y ymap A amap h

def viaGemm [TensorRingOps Ks K] {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri}
    {js : Shape rj} {ks : Shape rk} (conjA conjB : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (C : Tensor K (Fin cn))
    (cmap : Layout (.prod bs (.prod is js)) h(cn)) (h : cmap.Injective) : Tensor K (Fin cn) :=
  TensorRingOps.tensorGemm (Ks := Ks) conjA conjB alpha beta A amap B bmap C cmap h

def viaGemmNew [TensorRingOps Ks K] {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri}
    {js : Shape rj} {ks : Shape rk} (conjA conjB : Bool) (alpha : K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) : Tensor K (Fin (bs.prod (is.prod js)).numel) :=
  TensorRingOps.tensorGemmNew (Ks := Ks) conjA conjB alpha A amap B bmap

end ViaClass

section ViaScatterClass

variable {Ks K : Type} [Add K] [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [TensorScatterAddOps Ks K]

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

/-- Runs `viaClass` and `viaWrapper` on fresh operands made by `mk` (consumed, so exclusive): the bits
of the results must be equal and both runs must have the counters `want`. -/
def both {α β : Type} (label : String) (mk : IO α) (viaClass viaWrapper : α → β)
    (bits : β → IO (Array UInt64)) (want : OpenCL.Counters) : IO Unit := do
  let run (f : α → β) : IO (Array UInt64 × OpenCL.Counters) := do
    let a ← mk
    let ref ← IO.mkRef (some a)
    let (r?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map f, none)
    let some r := r? | throw (IO.userError s!"OpenCLTests.RingInstance: {label}: lost")
    return (← bits r, d)
  let (b1, d1) ← run viaClass
  let (b2, d2) ← run viaWrapper
  check (d1 == want) s!"{label}: class counters {repr d1}, expected {repr want}"
  check (d2 == want) s!"{label}: wrapper counters {repr d2}, expected {repr want}"
  check (b1 == b2) s!"{label}: the class result differs from the wrapper's"
  IO.println s!"RingInstance: {label}: class = wrapper bitwise, counters {repr d1}"

def tensorBits (ty : Ty K) {N : Nat} (t : (CL K)^[N]) : IO (Array UInt64) :=
  return allBits ty t.data.toBuffer

def scalarBits (ty : Ty K) (s : CL K) : IO (Array UInt64) := do
  let v : K ← inside OpenCLType.toHost s
  return (ty.comps v).map OpenCLTests.RingElementwise.Comp.bits

def dev {N : Nat} (ty : Ty K) (seed : Nat) : IO ((CL K)^[N]) :=
  inside Tensor.ofHost (hostTensor ty.gen N seed)

/-- All ten methods for one scalar type. -/
def runType (ty : Ty K) : IO Unit := do
  let lab := fun (s : String) => s!"{ty.label} {s}"
  let a : CL K := OpenCLType.toDevice ty.scalar
  let b : CL K := OpenCLType.toDevice ty.scalar
  let id4096 : Layout h(4096) h(4096) := Layout.id h(4096)
  let inj4096 : id4096.Injective := FinHTupleMap.Lemmas.injective_id _
  let one : OpenCL.Counters := { kernelLaunches := 1 }
  let two : OpenCL.Counters := { kernelLaunches := 2, allocations := 2 }
  -- vectors
  both (lab "tensorSum") (dev (KCL := KCL) (N := 4096) ty 0)
    (fun x => viaSum (Ks := CLBuffer K) x id4096) (fun x => CLScalar.tensorSum x id4096)
    (scalarBits ty) two
  both (lab "tensorAxpy") (do return (← dev (KCL := KCL) (N := 4096) ty 0, ← dev (KCL := KCL) (N := 4096) ty 77))
    (fun p => viaAxpy (Ks := CLBuffer K) a p.1 id4096 p.2 id4096 inj4096)
    (fun p => CLScalar.tensorAxpy a p.1 id4096 p.2 id4096 inj4096) (tensorBits ty) one
  both (lab "tensorScal") (dev (KCL := KCL) (N := 4096) ty 0)
    (fun x => viaScal (Ks := CLBuffer K) a x id4096 inj4096) (fun x => CLScalar.tensorScal a x id4096 inj4096)
    (tensorBits ty) one
  both (lab "tensorDot") (do return (← dev (KCL := KCL) (N := 4096) ty 0, ← dev (KCL := KCL) (N := 4096) ty 77))
    (fun p => viaDot (Ks := CLBuffer K) p.1 id4096 p.2 id4096)
    (fun p => CLScalar.tensorDot p.1 id4096 p.2 id4096) (scalarBits ty) two
  both (lab "tensorMul") (do return (← dev (KCL := KCL) (N := 4096) ty 0, ← dev (KCL := KCL) (N := 4096) ty 77))
    (fun p => viaMul (Ks := CLBuffer K) p.1 id4096 p.2 id4096 inj4096)
    (fun p => CLScalar.tensorMul p.1 id4096 p.2 id4096 inj4096) (tensorBits ty) one
  -- the two halves of 8192 elements
  let lo : Layout h(4096) h(8192) := Layout.contiguous1D (len := 4096) (n := 8192) 0 (by omega)
  let hi : Layout h(4096) h(8192) := Layout.contiguous1D (len := 4096) (n := 8192) 4096 (by omega)
  let hhi : hi.Injective := FinHTupleMap.Lemmas.injective_contiguous1D _ _
  let hdis : Disjoint lo.range hi.range := disjoint_contiguous1D 0 4096 (by omega) (by omega) (by omega)
  both (lab "tensorAxpySelf") (dev (KCL := KCL) (N := 8192) ty 0)
    (fun d => viaAxpySelf (Ks := CLBuffer K) a d lo hi hhi hdis)
    (fun d => CLScalar.tensorAxpySelf a d lo hi hhi hdis) (tensorBits ty) one
  -- scatter-add into an injective destination: the elementwise path
  both (lab "tensorScatterAdd") (do return (← dev (KCL := KCL) (N := 4096) ty 0, ← dev (KCL := KCL) (N := 4096) ty 77))
    (fun p => viaScatter (Ks := CLBuffer K) p.1 id4096 p.2 id4096)
    (fun p => CLScalar.tensorScatterAdd p.1 id4096 p.2 id4096) (tensorBits ty) one
  -- matrices: A is 17×33, x has 33 entries, y 17
  let r17 : Layout h(17) h(17) := Layout.id h(17)
  let c33 : Layout h(33) h(33) := Layout.id h(33)
  let c9 : Layout h(9) h(9) := Layout.id h(9)
  let a1733 : Layout (h(17).prod h(33)) h(561) := rowMajorAt (h(17).prod h(33)) 561 0 (by decide)
  let ha1733 : a1733.Injective := injective_rowMajorAt _ _ _ _
  both (lab "tensorGemv") (do return (← dev (KCL := KCL) (N := 561) ty 0, ← dev (KCL := KCL) (N := 33) ty 5,
      ← dev (KCL := KCL) (N := 17) ty 9))
    (fun p => viaGemv (Ks := CLBuffer K) false a (some b) p.1 a1733 p.2.1 c33 p.2.2 r17
      (FinHTupleMap.Lemmas.injective_id _))
    (fun p => CLScalar.tensorGemv false a (some b) p.1 a1733 p.2.1 c33 p.2.2 r17 (FinHTupleMap.Lemmas.injective_id _))
    (tensorBits ty) one
  both (lab "tensorGemvNew") (do return (← dev (KCL := KCL) (N := 561) ty 0, ← dev (KCL := KCL) (N := 33) ty 5))
    (fun p => viaGemvNew (Ks := CLBuffer K) true a p.1 a1733 p.2 c33)
    (fun p => CLScalar.tensorGemvNew true a p.1 a1733 p.2 c33) (tensorBits ty)
    { kernelLaunches := 1, allocations := 1 }
  both (lab "tensorGer") (do return (← dev (KCL := KCL) (N := 17) ty 5, ← dev (KCL := KCL) (N := 33) ty 9,
      ← dev (KCL := KCL) (N := 561) ty 0))
    (fun p => viaGer (Ks := CLBuffer K) a p.1 r17 p.2.1 c33 p.2.2 a1733 ha1733)
    (fun p => CLScalar.tensorGer a p.1 r17 p.2.1 c33 p.2.2 a1733 ha1733) (tensorBits ty) one
  -- gemm 17×33×9
  let b339 : Layout (h(33).prod h(9)) h(297) := rowMajorAt (h(33).prod h(9)) 297 0 (by decide)
  let c179 : Layout (h(17).prod h(9)) h(153) := rowMajorAt (h(17).prod h(9)) 153 0 (by decide)
  let hc179 : c179.Injective := injective_rowMajorAt _ _ _ _
  have _ := c9
  -- unbatched calls: the rank-0 batch (`FinHTupleMap.unitBatch`)
  both (lab "tensorGemm") (do return (← dev (KCL := KCL) (N := 561) ty 0, ← dev (KCL := KCL) (N := 297) ty 5,
      ← dev (KCL := KCL) (N := 153) ty 9))
    (fun p => viaGemm (Ks := CLBuffer K) false false a (some b) p.1 a1733.unitBatch p.2.1 b339.unitBatch p.2.2
      c179.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hc179))
    (fun p => CLScalar.tensorGemm false false a (some b) p.1 a1733.unitBatch p.2.1 b339.unitBatch p.2.2
      c179.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hc179)) (tensorBits ty) one
  both (lab "tensorGemmNew") (do return (← dev (KCL := KCL) (N := 561) ty 0, ← dev (KCL := KCL) (N := 297) ty 5))
    (fun p => viaGemmNew (Ks := CLBuffer K) true false a p.1 a1733.unitBatch p.2 b339.unitBatch)
    (fun p => CLScalar.tensorGemmNew true false a p.1 a1733.unitBatch p.2 b339.unitBatch) (tensorBits ty)
    { kernelLaunches := 1, allocations := 1 }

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
  run "Axpy.axpy a x y" (fun p => Axpy.axpy (3 : CLFloat32) p.1 p.2) (letI : TensorRingOps (Buffer Float32) Float32 := instTensorRingOpsOfArrayType; Axpy.axpy (3 : Float32) xH yH)

def run : IO Unit := do
  runType (KCL := CLFloat32) OpenCLTests.RingElementwise.f32Ty
  runType (KCL := CLComplex32) OpenCLTests.RingElementwise.c32Ty
  runType (KCL := CLFloat64) OpenCLTests.RingElementwise.f64Ty
  runType (KCL := CLComplex64) OpenCLTests.RingElementwise.c64Ty
  smoke
  IO.println "OpenCLTests.RingInstance: ok"

end OpenCLTests.RingInstance
