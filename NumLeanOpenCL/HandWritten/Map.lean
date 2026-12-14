/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Ring
public import NumLeanOpenCL.Kernel.Run
public import NumLean.Interface.TensorKernel
public import NumLean.Interface.Host.Internal.TensorKernel
public import NumLean.Scalar.Float32
public import NumLean.Scalar.Float64

/-!
# The hand-written kernel maps (a reference)

The element-wise maps and map-reductions of device tensors as the hand-written kernels of `opencl/kmap.cl`
(`c/numleanopencl_kmap.c`) with the tree printed into them: `CLKernel.exprC` prints a `MapExpr` as an OpenCL C
expression (this backend's own printer: NumLean has no C printer of trees), `CLKernel.prelude` the `#define`s that
`kmap.cl` is compiled with.

* `CLKernel.HandWritten.tensorMap`, `tensorZip`: the kernels `kmap`, `kzip`; logically NumLean's generic
  `ArrayType.tensorMap` (`tensorZip`);
* `CLKernel.HandWritten.tensorMapMax`: the order-preserving max tree `kmax_stage1/2`; logically the left fold
  `ArrayType.tensorMapMax` (trusted: an equality of `ROps.max` trees that the logic does not prove);
* `CLKernel.HandWritten.tensorMapSum`: the sum tree `ksum_stage1/2`; logically an admissible value
  (`tensorMapSum_admissible`);
* `CLKernel.HandWritten.tensorKernelOps32`, `tensorKernelOps64`: these as a structure.

**Not instances**: the instances `TensorKernelOps (CLBuffer K) (CL K)` run NumLean's kernel language
(`Data/Kernel/Map.lean`); these are kept as the reference of the benchmarks (`Benchmarks/KernelBenchmark.lean`). The
`unsafe` run-time bodies are trusted (their docstrings).
-/

public section

namespace NumLean

namespace CLKernel

open Tensor
open CLScalar (layoutExtents layoutOffset layoutStrides)

/-- A real device scalar type whose kernel maps this backend prints: the C spelling of a host literal. -/
class CLKernelScalar (K : Type) where
  /-- The literal `x` as an exact C/OpenCL constant of the device type. -/
  cLit : K → String

instance : CLKernelScalar Float32 := ⟨Float32.toCHexLiteral⟩
instance : CLKernelScalar Float64 := ⟨Float64.toCHexLiteral⟩

/-- **The power `a ^ n`** of a real expression `a`, as NumLean's `Float32.powNat` and `Float64.powNat` compute it: `1`,
`a`, `k_sq(a)` (`a * a`), `k_cube(a)` (`a * a * a`) for `n ≤ 3`, OpenCL's `pow` above. The functions `k_sq`, `k_cube`
of `opencl/kmap.cl` and `opencl/kcmap.cl` evaluate `a` once; `R` is the real type of the program. -/
def npowC (n : Nat) (a : String) : String :=
  match n with
  | 0 => "((R)1)"
  | 1 => a
  | 2 => s!"k_sq({a})"
  | 3 => s!"k_cube({a})"
  | n => s!"pow({a}, (R){n})"

/-- **The tree as an OpenCL C expression** (the printer of the hand-written kernels): fully parenthesised, over the
names `v0, v1, …` (inputs) and `p0, p1, …` (parameters); OpenCL's overloaded `fabs`, `sqrt`, `exp`, `log`, `sin`,
`cos`, and `k_min`/`k_max` of `opencl/kmap.cl` (NumLean's NaN-propagating `ROps.min`/`ROps.max`); a power by `npowC`;
a literal is printed from its host value as an exact hexadecimal constant. -/
def exprC {K KCL : Type} [OpenCLType K KCL] [CLKernelScalar K] {nvar nparam : Nat} :
    MapExpr KCL nvar nparam → String
  | .var i => s!"v{i}"
  | .param i => s!"p{i}"
  | .lit c => CLKernelScalar.cLit (OpenCLType.toHost c : K)
  | .add a b => s!"({exprC (K := K) a} + {exprC (K := K) b})"
  | .sub a b => s!"({exprC (K := K) a} - {exprC (K := K) b})"
  | .mul a b => s!"({exprC (K := K) a} * {exprC (K := K) b})"
  | .div a b => s!"({exprC (K := K) a} / {exprC (K := K) b})"
  | .neg a => s!"(-{exprC (K := K) a})"
  | .abs a => s!"fabs({exprC (K := K) a})"
  | .sqrt a => s!"sqrt({exprC (K := K) a})"
  | .exp a => s!"exp({exprC (K := K) a})"
  | .log a => s!"log({exprC (K := K) a})"
  | .sin a => s!"sin({exprC (K := K) a})"
  | .cos a => s!"cos({exprC (K := K) a})"
  | .min a b => s!"k_min({exprC (K := K) a}, {exprC (K := K) b})"
  | .max a b => s!"k_max({exprC (K := K) a}, {exprC (K := K) b})"
  | .npow n a => npowC n (exprC (K := K) a)

/-- The generated prelude of `opencl/kmap.cl` for the tree `k` of `nvar` inputs (1 or 2) and `nparam`
parameters: `KPARAMS`, `KLOAD` and `KF1`/`KF2`. -/
def prelude {K KCL : Type} [OpenCLType K KCL] [CLKernelScalar K] {nvar nparam : Nat}
    (k : MapExpr KCL nvar nparam) : String :=
  let ps := List.range nparam
  let decls := String.join (ps.map fun i => s!", T p{i}_val, __global const T* p{i}_buf, int p{i}_dev")
  let loads := String.join (ps.map fun i => s!"T p{i} = p{i}_dev ? p{i}_buf[0] : p{i}_val; ")
  let args := String.intercalate ", " ((List.range nvar).map fun i => s!"v{i}")
  s!"#define KPARAMS {decls}\n#define KLOAD {loads}\n#define KF{nvar}({args}) " ++
    exprC (K := K) k ++ "\n"

end CLKernel

namespace CLKernel.HandWritten

open Tensor
open CLScalar (layoutExtents layoutOffset layoutStrides)
open CLKernel (CLKernelScalar prelude)

section Raw

-- The `…Raw` externs keep `KCL`: an `OpenCLType` binder would become an extern argument.
variable {K : Type} {KCL : Type}

/-- `xs[off + Σ idx·stride] := KF1(xs[…])` (`c/numleanopencl_kmap.c`, kernel `kmap`); `xs` consumed. -/
@[extern "numleanopencl_kmap_map"]
unsafe def mapRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_prelude : @& String)
    (_params : @& Array KCL) (xs : CLBuffer K) (_extents : @& Array USize) (_off : USize)
    (_strides : @& Array USize) : CLBuffer K :=
  xs

/-- `xs[xOff + Σ idx·xStride] := KF2(xs[…], ys[yOff + Σ idx·yStride])` (kernel `kzip`); `xs` consumed. -/
@[extern "numleanopencl_kmap_zip"]
unsafe def zipRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_prelude : @& String)
    (_params : @& Array KCL) (xs : CLBuffer K) (_extents : @& Array USize) (_xOff : USize)
    (_xStrides : @& Array USize) (_ys : @& CLBuffer K) (_yOff : USize) (_yStrides : @& Array USize) :
    CLBuffer K :=
  xs

end Raw

-- Every declaration below takes the same binders explicitly (`implemented_by` compares the types).

/-! ### `tensorMap` -/

/-- Run-time body of `tensorMapBuf`: one call of `mapRaw` with the printed tree. -/
@[inline] unsafe def tensorMapBufImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : MapExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (_hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (_hxmap : xmap.Injective) : CLBuffer K :=
  mapRaw (e := e) (prelude (K := K) k) (Array.ofFn params) xs.data (layoutExtents shape) (layoutOffset xmap)
    (layoutStrides xmap)

/-- The storage of `tensorMap …`: logically NumLean's generic `ArrayType.tensorMap`; at run time one kernel. -/
@[implemented_by tensorMapBufImpl]
def tensorMapBuf {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : MapExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) : CLBuffer K :=
  (ArrayType.tensorMap f xs xmap hxmap).data

/-- Run-time body of `tensorMap`. -/
def tensorMapImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : MapExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) : (CL K)^[n] :=
  CLScalar.tensorOfBuffer (tensorMapBuf (e := e) f k params hk xs xmap hxmap) (CLScalar.size_data_eq _)

/-- `xs[xmap i] := f xs[xmap i]` on a device tensor: logically NumLean's `ArrayType.tensorMap`; at run time the
printed tree `k` as one kernel (in place when `xs` is exclusive). -/
@[expose, implemented_by tensorMapImpl]
def tensorMap {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : MapExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) : (CL K)^[n] :=
  ArrayType.tensorMap f xs xmap hxmap

/-! ### `tensorZip` -/

/-- Run-time body of `tensorZipBuf`. -/
@[inline] unsafe def tensorZipBufImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K → CL K) (k : MapExpr (CL K) 2 nparam)
    (params : Fin nparam → CL K) (_hk : IsMap₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (_hxmap : xmap.Injective) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : CLBuffer K :=
  zipRaw (e := e) (prelude (K := K) k) (Array.ofFn params) xs.data (layoutExtents shape) (layoutOffset xmap)
    (layoutStrides xmap) ys.data (layoutOffset ymap) (layoutStrides ymap)

@[implemented_by tensorZipBufImpl]
def tensorZipBuf {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K → CL K) (k : MapExpr (CL K) 2 nparam)
    (params : Fin nparam → CL K) (hk : IsMap₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : CLBuffer K :=
  (ArrayType.tensorZip f xs xmap hxmap ys ymap).data

def tensorZipImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K → CL K) (k : MapExpr (CL K) 2 nparam)
    (params : Fin nparam → CL K) (hk : IsMap₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : (CL K)^[n] :=
  CLScalar.tensorOfBuffer (tensorZipBuf (e := e) f k params hk xs xmap hxmap ys ymap) (CLScalar.size_data_eq _)

/-- `xs[xmap i] := f xs[xmap i] ys[ymap i]` on device tensors: logically NumLean's `ArrayType.tensorZip`; at run
time one kernel. -/
@[expose, implemented_by tensorZipImpl]
def tensorZip {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K → CL K) (k : MapExpr (CL K) 2 nparam)
    (params : Fin nparam → CL K) (hk : IsMap₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : (CL K)^[n] :=
  ArrayType.tensorZip f xs xmap hxmap ys ymap


/-! ### The reductions: the hand-written trees of `kmap.cl` -/

section RawRed

-- The `…Raw` externs keep `KCL`: an `OpenCLType` binder would become an extern argument.
variable {K : Type} {KCL : Type}

/-- The order-preserving max tree of `KF1` over the layout (kernels `kmax_stage1/2`), a pending scalar. `dflt` only
gives this unsafe body a value. -/
@[extern "numleanopencl_kmap_max"]
unsafe def mapMaxRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (dflt : @& KCL) (_prelude : @& String)
    (_params : @& Array KCL) (_xs : @& CLBuffer K) (_extents : @& Array USize) (_off : USize)
    (_strides : @& Array USize) : KCL :=
  dflt

/-- The sum tree of `KF1` over the layout (kernels `ksum_stage1/2`), a pending scalar. -/
@[extern "numleanopencl_kmap_sum"]
unsafe def mapSumRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (dflt : @& KCL) (_prelude : @& String)
    (_params : @& Array KCL) (_xs : @& CLBuffer K) (_extents : @& Array USize) (_off : USize)
    (_strides : @& Array USize) : KCL :=
  dflt

end RawRed

-- Every declaration below takes the same binders explicitly (`implemented_by` compares the types).

/-! ### `tensorMapMax` -/

/-- Run-time body of `tensorMapMax`: the order-preserving max tree. -/
@[inline] unsafe def tensorMapMaxImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : MapExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (_hk : IsMap₁ k params f) {m n : Nat} (xs : (CL K)^[n])
    (xmap : Layout h(m + 1) h(n)) : CL K :=
  mapMaxRaw (e := e) (OpenCLType.toDevice (default : K)) (prelude (K := K) k) (Array.ofFn params) xs.data
    (layoutExtents h(m + 1)) (layoutOffset xmap) (layoutStrides xmap)

/-- The maximum of `f` over the `m + 1` entries of the layout: logically NumLean's `ArrayType.tensorMapMax` (the
left fold of `ROps.max` from the first entry); at run time the order-preserving tree of `maxEntry`, which is that
fold for every group count (`ROps.max` is associative with identity `-∞`, `Spec/MaxFloat32.lean`). -/
@[expose, implemented_by tensorMapMaxImpl]
def tensorMapMax {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : MapExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsMap₁ k params f) {m n : Nat} (xs : (CL K)^[n])
    (xmap : Layout h(m + 1) h(n)) : CL K :=
  ArrayType.tensorMapMax f xs xmap

/-! ### `tensorMapSum`: an admissible value -/

/-- The logical value of `tensorMapSum`: what some lawful host kernel returns for the sum over `xmap` of the
mapped entries (`CLRoundingSpec.SumOK`), moved to the device. -/
noncomputable def tensorMapSumSpec {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    (f : CL K → CL K) {r : Rank} {n : Nat} {shape : Shape r} (xs : (CL K)^[n]) (xmap : Layout shape h(n)) :
    CL K :=
  OpenCLType.toDevice (Classical.choose (CLRoundingSpec.sumOK_exists
    (Tensor.toHost (X := K) (Tensor.ofVector (xs.toVector.map f) : (CL K)^[n])) xmap))

/-- Run-time body of `tensorMapSum`: the sum tree. -/
@[inline] unsafe def tensorMapSumImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : MapExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (_hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL K :=
  mapSumRaw (e := e) (OpenCLType.toDevice (default : K)) (prelude (K := K) k) (Array.ofFn params) xs.data
    (layoutExtents shape) (layoutOffset xmap) (layoutStrides xmap)

/-- The sum of `f` over the entries of the layout on a device tensor, in an unspecified order: logically an
admissible value (`tensorMapSum_admissible`); at run time the sum tree of `tensorSum` (two launches, no sync). -/
@[expose, implemented_by tensorMapSumImpl]
def tensorMapSum {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : MapExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL K :=
  tensorMapSumSpec f xs xmap

/-- `tensorMapSum` brought to the host is what some lawful host kernel returns for the sum of the mapped
entries. -/
theorem tensorMapSum_admissible {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : MapExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) :
    CLRoundingSpec.SumOK (Tensor.toHost (X := K) (Tensor.ofVector (xs.toVector.map f) : (CL K)^[n])) xmap
      (OpenCLType.toHost (tensorMapSum (e := e) f k params hk xs xmap)) := by
  rw [tensorMapSum, tensorMapSumSpec, OpenCLType.toHost_toDevice]
  exact Classical.choose_spec (CLRoundingSpec.sumOK_exists _ _)


/-- **The hand-written maps and reductions of `CL Float32`** as a structure (not an instance): the reference of the
benchmarks. -/
@[reducible] def tensorKernelOps32 : TensorKernelOps (CLBuffer Float32) CLFloat32 where
  tensorMap := tensorMap (e := 4)
  tensorZip := tensorZip (e := 4)
  tensorMapMax := tensorMapMax (e := 4)
  tensorMapSum := tensorMapSum (e := 4)

/-- **The hand-written maps and reductions of `CL Float64`** (not an instance). -/
@[reducible] def tensorKernelOps64 : TensorKernelOps (CLBuffer Float64) CLFloat64 where
  tensorMap := tensorMap (e := 8)
  tensorZip := tensorZip (e := 8)
  tensorMapMax := tensorMapMax (e := 8)
  tensorMapSum := tensorMapSum (e := 8)

end CLKernel.HandWritten

end NumLean
