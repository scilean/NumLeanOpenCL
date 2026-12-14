/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.HandWritten.Map
public import NumLean.Interface.ComplexTensorKernel
public import NumLean.Interface.MapExpr.Complex
public import NumLean.Interface.Host.Internal.TensorKernel

/-!
# The hand-written complex kernel maps (a reference)

The complex counterpart of `Map.lean`: `Tensor.cmap`, `czipWith`, `cmapMax`, `cmapSum` on `(CL Complex32)^[n]` and
`(CL Complex64)^[n]` run as one kernel (two stages for the reductions, which are real-valued: the maximum modulus,
the squared Frobenius norm) printed from NumLean's two-sorted tree into the prelude of `opencl/kcmap.cl`.

* **The printer** (`cexprC`/`rexprC`) is this backend's own: OpenCL C has no complex types, and C99's complex `*`
  and `/` would not be componentwise on OpenCL's `float2`/`double2` anyway. Complex operations are the functions
  of `kcmap.cl` (`c_add`, `c_sub`, `c_mul`, `c_div`, `c_neg`, `c_conj`, `c_make`, `c_abs`), which are the device
  scalars' formulas (`scalar.cl`), i.e. NumLean's `Complex32`/`Complex64` ones; `re`/`im` are the components
  `.x`/`.y`; the real operations are those of `Map.lean`. Real parameters are `p{i}`, complex ones `q{i}`, both
  kernel arguments (design rule 2); literals are exact hexadecimal constants of the host values.
* **The logical bodies** are NumLean's generic `ArrayType` kernels on the device storage for
  `map`, `zip`, `mapMax`; `mapSum` is an admissible value over the real host storage (`CLRoundingSpec.SumOK` of the
  mapped entries, `tensorCMapSum_admissible`).

**Not an instance** (`CLKernel.handWrittenComplexTensorKernelOps`, a structure): the instances of complex device
tensors run NumLean's kernel language (`Data/Kernel/ComplexMap.lean`); this is kept as the reference of the
benchmarks. The `unsafe` run-time bodies are trusted.
-/

public section

namespace NumLean

namespace CLKernel

open Tensor
open CLScalar (layoutExtents layoutOffset layoutStrides)

/-- A complex host scalar type `K` whose kernel maps this backend prints: the OpenCL spelling of a host literal. Its
real scalar `R` comes from NumLean's `RealScalarOf K R` (an `outParam`), which every declaration below takes first, so
instance search never has to find `R` from `CL R`. -/
class CLComplexKernelScalar (K : Type) where
  /-- The literal `z` as an exact OpenCL constant of the vector type `T`. -/
  cLit : K → String

instance : CLComplexKernelScalar Complex32 :=
  ⟨fun z => s!"((T)({Float32.toCHexLiteral z.re}, {Float32.toCHexLiteral z.im}))"⟩
instance : CLComplexKernelScalar Complex64 :=
  ⟨fun z => s!"((T)({Float64.toCHexLiteral z.re}, {Float64.toCHexLiteral z.im}))"⟩

section Print

variable {R K RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLKernelScalar R]
  [CLComplexKernelScalar K] {nvar nrparam ncparam : Nat}

mutual
/-- The complex sort of the tree as an OpenCL expression of type `T` (see the module doc). -/
def cexprC : ComplexMapExpr RCL KCL nvar nrparam ncparam → String
  | .var i => s!"v{i}"
  | .param i => s!"q{i}"
  | .lit c => CLComplexKernelScalar.cLit (OpenCLType.toHost c : K)
  | .add a b => s!"c_add({cexprC a}, {cexprC b})"
  | .sub a b => s!"c_sub({cexprC a}, {cexprC b})"
  | .mul a b => s!"c_mul({cexprC a}, {cexprC b})"
  | .div a b => s!"c_div({cexprC a}, {cexprC b})"
  | .neg a => s!"c_neg({cexprC a})"
  | .conj a => s!"c_conj({cexprC a})"
  | .make a b => s!"c_make({rexprC a}, {rexprC b})"

/-- The real sort of the tree as an OpenCL expression of type `R`. -/
def rexprC : RealMapExpr RCL KCL nvar nrparam ncparam → String
  | .param i => s!"p{i}"
  | .lit c => CLKernelScalar.cLit (OpenCLType.toHost c : R)
  | .add a b => s!"({rexprC a} + {rexprC b})"
  | .sub a b => s!"({rexprC a} - {rexprC b})"
  | .mul a b => s!"({rexprC a} * {rexprC b})"
  | .div a b => s!"({rexprC a} / {rexprC b})"
  | .neg a => s!"(-{rexprC a})"
  | .abs a => s!"fabs({rexprC a})"
  | .sqrt a => s!"sqrt({rexprC a})"
  | .exp a => s!"exp({rexprC a})"
  | .log a => s!"log({rexprC a})"
  | .sin a => s!"sin({rexprC a})"
  | .cos a => s!"cos({rexprC a})"
  | .min a b => s!"k_min({rexprC a}, {rexprC b})"
  | .max a b => s!"k_max({rexprC a}, {rexprC b})"
  | .npow n a => npowC n (rexprC a)
  | .re a => s!"({cexprC a}).x"
  | .im a => s!"({cexprC a}).y"
  | .cabs a => s!"c_abs({cexprC a})"
end

/-- The parameter declarations and loads of the prelude: real `p{i}` (type `R`), then complex `q{i}` (type `T`). -/
def cparamsPrelude (nrparam ncparam : Nat) : String :=
  let rs := List.range nrparam
  let cs := List.range ncparam
  let decls := String.join (rs.map fun i => s!", R p{i}_val, __global const R* p{i}_buf, int p{i}_dev") ++
    String.join (cs.map fun i => s!", T q{i}_val, __global const T* q{i}_buf, int q{i}_dev")
  let loads := String.join (rs.map fun i => s!"R p{i} = p{i}_dev ? p{i}_buf[0] : p{i}_val; ") ++
    String.join (cs.map fun i => s!"T q{i} = q{i}_dev ? q{i}_buf[0] : q{i}_val; ")
  s!"#define KPARAMS {decls}\n#define KLOAD {loads}\n"

/-- The prelude of a complex-valued map (`KF1`/`KF2` over `nvar` inputs). -/
def cprelude (k : ComplexMapExpr RCL KCL nvar nrparam ncparam) : String :=
  let args := String.intercalate ", " ((List.range nvar).map fun i => s!"v{i}")
  cparamsPrelude nrparam ncparam ++ s!"#define KF{nvar}({args}) " ++ cexprC (R := R) (K := K) k ++ "\n"

/-- The prelude of a real-valued reduction over complex entries (`KR1`). -/
def rprelude (k : RealMapExpr RCL KCL 1 nrparam ncparam) : String :=
  cparamsPrelude nrparam ncparam ++ "#define KR1(v0) " ++ rexprC (R := R) (K := K) k ++ "\n"

end Print

section Raw

variable {K : Type} {RCL KCL : Type}

@[extern "numleanopencl_kcmap_map"]
unsafe def cmapRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_prelude : @& String)
    (_rparams : @& Array RCL) (_cparams : @& Array KCL) (xs : CLBuffer K) (_extents : @& Array USize)
    (_off : USize) (_strides : @& Array USize) : CLBuffer K :=
  xs

@[extern "numleanopencl_kcmap_zip"]
unsafe def czipRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_prelude : @& String)
    (_rparams : @& Array RCL) (_cparams : @& Array KCL) (xs : CLBuffer K) (_extents : @& Array USize)
    (_xOff : USize) (_xStrides : @& Array USize) (_ys : @& CLBuffer K) (_yOff : USize)
    (_yStrides : @& Array USize) : CLBuffer K :=
  xs

@[extern "numleanopencl_kcmap_max"]
unsafe def cmapMaxRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (dflt : @& RCL) (_prelude : @& String)
    (_rparams : @& Array RCL) (_cparams : @& Array KCL) (_xs : @& CLBuffer K) (_extents : @& Array USize)
    (_off : USize) (_strides : @& Array USize) : RCL :=
  dflt

@[extern "numleanopencl_kcmap_sum"]
unsafe def cmapSumRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (dflt : @& RCL) (_prelude : @& String)
    (_rparams : @& Array RCL) (_cparams : @& Array KCL) (_xs : @& CLBuffer K) (_extents : @& Array USize)
    (_off : USize) (_strides : @& Array USize) : RCL :=
  dflt

end Raw

-- Every declaration below takes the same binders explicitly (`implemented_by` compares the types). `R`, `K` are the
-- host scalars, `CL R`, `CL K` the device ones.

/-! ### `tensorMap`, `tensorZip` -/

@[inline] unsafe def tensorCMapBufImpl {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL K) (k : ComplexMapExpr (CL R) (CL K) 1 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (_hk : IsComplexMap₁ k rparams cparams f)
    {r : Rank} {n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (_hxmap : xmap.Injective) :
    CLBuffer K :=
  cmapRaw (e := e) (cprelude (R := R) (K := K) k) (Array.ofFn rparams) (Array.ofFn cparams) xs.data
    (layoutExtents shape) (layoutOffset xmap) (layoutStrides xmap)

@[implemented_by tensorCMapBufImpl]
def tensorCMapBuf {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL K) (k : ComplexMapExpr (CL R) (CL K) 1 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (hk : IsComplexMap₁ k rparams cparams f)
    {r : Rank} {n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) :
    CLBuffer K :=
  (ArrayType.tensorMap f xs xmap hxmap).data

def tensorCMapImpl {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL K) (k : ComplexMapExpr (CL R) (CL K) 1 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (hk : IsComplexMap₁ k rparams cparams f)
    {r : Rank} {n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) :
    (CL K)^[n] :=
  CLScalar.tensorOfBuffer (tensorCMapBuf (R := R) (er := er) (e := e) f k rparams cparams hk xs xmap hxmap)
    (CLScalar.size_data_eq _)

/-- `xs[xmap i] := f xs[xmap i]` on a complex device tensor: logically NumLean's `ArrayType.tensorMap`; at run time
the printed tree as one kernel (in place when `xs` is exclusive). -/
@[expose, implemented_by tensorCMapImpl]
def tensorCMap {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL K) (k : ComplexMapExpr (CL R) (CL K) 1 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (hk : IsComplexMap₁ k rparams cparams f)
    {r : Rank} {n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) :
    (CL K)^[n] :=
  ArrayType.tensorMap f xs xmap hxmap

@[inline] unsafe def tensorCZipBufImpl {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL K → CL K) (k : ComplexMapExpr (CL R) (CL K) 2 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (_hk : IsComplexMap₂ k rparams cparams f)
    {r : Rank} {m n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (_hxmap : xmap.Injective)
    (ys : (CL K)^[m]) (ymap : Layout shape h(m)) : CLBuffer K :=
  czipRaw (e := e) (cprelude (R := R) (K := K) k) (Array.ofFn rparams) (Array.ofFn cparams) xs.data
    (layoutExtents shape) (layoutOffset xmap) (layoutStrides xmap) ys.data (layoutOffset ymap) (layoutStrides ymap)

@[implemented_by tensorCZipBufImpl]
def tensorCZipBuf {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL K → CL K) (k : ComplexMapExpr (CL R) (CL K) 2 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (hk : IsComplexMap₂ k rparams cparams f)
    {r : Rank} {m n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective)
    (ys : (CL K)^[m]) (ymap : Layout shape h(m)) : CLBuffer K :=
  (ArrayType.tensorZip f xs xmap hxmap ys ymap).data

def tensorCZipImpl {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL K → CL K) (k : ComplexMapExpr (CL R) (CL K) 2 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (hk : IsComplexMap₂ k rparams cparams f)
    {r : Rank} {m n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective)
    (ys : (CL K)^[m]) (ymap : Layout shape h(m)) : (CL K)^[n] :=
  CLScalar.tensorOfBuffer (tensorCZipBuf (R := R) (er := er) (e := e) f k rparams cparams hk xs xmap hxmap ys ymap)
    (CLScalar.size_data_eq _)

/-- `xs[xmap i] := f xs[xmap i] ys[ymap i]` on complex device tensors: logically NumLean's `ArrayType.tensorZip`; at
run time one kernel. -/
@[expose, implemented_by tensorCZipImpl]
def tensorCZip {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL K → CL K) (k : ComplexMapExpr (CL R) (CL K) 2 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (hk : IsComplexMap₂ k rparams cparams f)
    {r : Rank} {m n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective)
    (ys : (CL K)^[m]) (ymap : Layout shape h(m)) : (CL K)^[n] :=
  ArrayType.tensorZip f xs xmap hxmap ys ymap

/-! ### `tensorMapMax`, `tensorMapSum`: real-valued -/

@[inline] unsafe def tensorCMapMaxImpl {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL R) (k : RealMapExpr (CL R) (CL K) 1 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (_hk : IsRealMap₁ k rparams cparams f)
    {m n : Nat} (xs : (CL K)^[n]) (xmap : Layout h(m + 1) h(n)) : CL R :=
  cmapMaxRaw (e := e) (OpenCLType.toDevice (default : R)) (rprelude (R := R) (K := K) k) (Array.ofFn rparams)
    (Array.ofFn cparams) xs.data (layoutExtents h(m + 1)) (layoutOffset xmap) (layoutStrides xmap)

/-- The maximum of the real-valued `f` over the `m + 1` entries of the layout: logically NumLean's
`ArrayType.tensorMapMax` (the left fold of `ROps.max`); at run time the order-preserving max tree, that fold. -/
@[expose, implemented_by tensorCMapMaxImpl]
def tensorCMapMax {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL R) (k : RealMapExpr (CL R) (CL K) 1 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (hk : IsRealMap₁ k rparams cparams f)
    {m n : Nat} (xs : (CL K)^[n]) (xmap : Layout h(m + 1) h(n)) : CL R :=
  ArrayType.tensorMapMax f xs xmap

/-- The logical value of `tensorCMapSum`: what some lawful host kernel of the real scalar returns for the sum over
`xmap` of the mapped (real) entries, moved to the device. -/
noncomputable def tensorCMapSumSpec {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    (f : CL K → CL R) {r : Rank} {n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) :
    CL R :=
  OpenCLType.toDevice (Classical.choose (CLRoundingSpec.sumOK_exists
    (Tensor.toHost (X := R) (Tensor.ofVector (xs.toVector.map f) : (CL R)^[n])) xmap))

@[inline] unsafe def tensorCMapSumImpl {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL R) (k : RealMapExpr (CL R) (CL K) 1 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (_hk : IsRealMap₁ k rparams cparams f)
    {r : Rank} {n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL R :=
  cmapSumRaw (e := e) (OpenCLType.toDevice (default : R)) (rprelude (R := R) (K := K) k) (Array.ofFn rparams)
    (Array.ofFn cparams) xs.data (layoutExtents shape) (layoutOffset xmap) (layoutStrides xmap)

/-- The sum of the real-valued `f` over the entries of the layout, in an unspecified order: logically an admissible
value (`tensorCMapSum_admissible`); at run time the sum tree of `tensorSum` (two launches, no sync). -/
@[expose, implemented_by tensorCMapSumImpl]
def tensorCMapSum {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL R) (k : RealMapExpr (CL R) (CL K) 1 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (hk : IsRealMap₁ k rparams cparams f)
    {r : Rank} {n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL R :=
  tensorCMapSumSpec (R := R) (er := er) (e := e) f xs xmap

theorem tensorCMapSum_admissible {R K : Type} [RealScalarOf K R] [CLComplexKernelScalar K] {er e : Nat} [ByteRepr R er] [NeZero er] [ByteRepr K e]
    [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL] [CLScalar K (CL K)] [CLScalar R (CL R)]
    [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)]
    [RCOps (CL R) (CL K)] [CLKernelScalar R] [Inhabited R] [RingOps R] [Star R]
    [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R]
    {nrparam ncparam : Nat} (f : CL K → CL R) (k : RealMapExpr (CL R) (CL K) 1 nrparam ncparam)
    (rparams : Fin nrparam → CL R) (cparams : Fin ncparam → CL K) (hk : IsRealMap₁ k rparams cparams f)
    {r : Rank} {n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) :
    CLRoundingSpec.SumOK (Tensor.toHost (X := R) (Tensor.ofVector (xs.toVector.map f) : (CL R)^[n])) xmap
      (OpenCLType.toHost (tensorCMapSum (R := R) (er := er) (e := e) f k rparams cparams hk xs xmap)) := by
  rw [tensorCMapSum, tensorCMapSumSpec, OpenCLType.toHost_toDevice]
  exact Classical.choose_spec (CLRoundingSpec.sumOK_exists _ _)

end CLKernel

/-- **The hand-written complex maps and reductions** of device tensors of complex scalars: kernels printed from the
two-sorted tree. Not an instance: the reference of the benchmarks. -/
@[reducible] def CLKernel.handWrittenComplexTensorKernelOps {R K : Type} [RealScalarOf K R] [CLKernel.CLComplexKernelScalar K] {er e : Nat}
    [ByteRepr R er] [NeZero er] [ByteRepr K e] [NeZero e] {RCL KCL : Type} [OpenCLType R RCL] [OpenCLType K KCL]
    [CLScalar K (CL K)] [CLScalar R (CL R)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]
    [HasDefaultFlatRepr (CL R) (CLBuffer R)] [ROps (CL R)] [RCOps (CL R) (CL K)] [CLKernel.CLKernelScalar R]
    [Inhabited R] [RingOps R] [Star R] [HasDefaultFlatRepr R (Buffer R)] [CLRoundingSpec R] :
    ComplexTensorKernelOps (CLBuffer K) (CL K) (R := CL R) where
  tensorMap := CLKernel.tensorCMap (R := R) (er := er) (e := e)
  tensorZip := CLKernel.tensorCZip (R := R) (er := er) (e := e)
  tensorMapMax := CLKernel.tensorCMapMax (R := R) (er := er) (e := e)
  tensorMapSum := CLKernel.tensorCMapSum (R := R) (er := er) (e := e)

end NumLean
