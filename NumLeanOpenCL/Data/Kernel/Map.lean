module

public import NumLeanOpenCL.Data.Ring
public import NumLean.Interface.TensorKernel
public import NumLean.Interface.Host.Internal.TensorKernel
public import NumLean.Kernel.CExpr
public import NumLean.Scalar.Internal.Float32.CNames
public import NumLean.Scalar.Internal.Float64.CNames

/-!
# Kernel maps: NumLean's `TensorKernelOps` on device tensors (plan Phase 10, s4)

`Tensor.map`, `zipWith`, `mapMax`, `mapSum` (and through them NumLean's `maxEntry`, `minEntry`, `sumExpSub`,
`logSumExp`, `softmax`) on `(CL K)^[n]` for `K = Float32, Float64` run as **one kernel** (two stages for the
reductions). NumLean's `compile_kernel` gives each method the function `f` and a `KernelExpr` `k` with the proof
that `k` computes `f`; this instance prints `k` and ignores `f` at run time:

* `prelude k` is the text compiled before `opencl/kmap.cl` (`c/numleanopencl_kmap.c`): `KF1(v0)`/`KF2(v0, v1)` is
  `k.toCExpr` with this backend's names (`clKernelNames`: OpenCL's overloaded `fabs`, `sqrt`, `exp`, `log`, `sin`,
  `cos`, the device built-ins the scalar kernels use, and `k_min`/`k_max`, NumLean's NaN-propagating `ROps.min`/
  `ROps.max`, not C's `fmin`/`fmax`), literals as exact hexadecimal constants of the host value
  (`Float32.toCHexLiteral`, `Float64.toCHexLiteral`); `KPARAMS`/`KLOAD` declare and read the parameters, one
  dual-scalar triple each (plan rule 2: a pending parameter is read on the device, no sync). The program cache
  keys on the prelude's text: a kernel is built once per process.
* The **logical bodies** (owner, Phase 10 Q1): `map`, `zip` and `mapMax` are NumLean's generic `ArrayType`
  kernels on the device storage (the per-element model of rule 1, under the float-semantics limitation of
  Phase 2 (f)); `mapMax`'s order-preserving tree (`kmax_stage1/2`, the tree of `maxEntry`, Phase 9 (a)) is that
  left fold for every group count. `mapSum` is an **admissible value** in the sense of Phase 8: what some lawful
  host kernel returns for the sum of the mapped entries (`tensorMapSum_admissible`); the kernel adds in the tree
  of `tensorSum`.
* There is **no `LawfulTensorKernelOps` instance**: the device `exp`, `sin`, … are not the host's (NumLean's
  `Interface/TensorKernel.lean`, the decision Q1 of Phase 10).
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

/-- This backend's names for `KernelExpr.toCExpr`: OpenCL's overloaded built-ins and the `k_min`/`k_max` of
`opencl/kmap.cl`; a literal is printed from its host value (`toHost` of a literal is a host scalar: no sync). -/
def clKernelNames {K KCL : Type} [OpenCLType K KCL] [CLKernelScalar K] : KernelCNames KCL where
  lit c := CLKernelScalar.cLit (OpenCLType.toHost c : K)
  abs := "fabs"
  sqrt := "sqrt"
  exp := "exp"
  log := "log"
  sin := "sin"
  cos := "cos"
  min := "k_min"
  max := "k_max"

/-- The generated prelude of `opencl/kmap.cl` for the tree `k` of `nvar` inputs (1 or 2) and `nparam`
parameters: `KPARAMS`, `KLOAD` and `KF1`/`KF2`. -/
def prelude {K KCL : Type} [OpenCLType K KCL] [CLKernelScalar K] {nvar nparam : Nat}
    (k : KernelExpr KCL nvar nparam) : String :=
  let ps := List.range nparam
  let decls := String.join (ps.map fun i => s!", T p{i}_val, __global const T* p{i}_buf, int p{i}_dev")
  let loads := String.join (ps.map fun i => s!"T p{i} = p{i}_dev ? p{i}_buf[0] : p{i}_val; ")
  let args := String.intercalate ", " ((List.range nvar).map fun i => s!"v{i}")
  s!"#define KPARAMS {decls}\n#define KLOAD {loads}\n#define KF{nvar}({args}) " ++
    k.toCExpr (clKernelNames (K := K)) ++ "\n"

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

end Raw

-- Every declaration below takes the same binders explicitly (`implemented_by` compares the types).

/-! ### `tensorMap` -/

/-- Run-time body of `tensorMapBuf`: one call of `mapRaw` with the printed tree. -/
@[inline] unsafe def tensorMapBufImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : KernelExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (_hk : IsKernel₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (_hxmap : xmap.Injective) : CLBuffer K :=
  mapRaw (e := e) (prelude (K := K) k) (Array.ofFn params) xs.data (layoutExtents shape) (layoutOffset xmap)
    (layoutStrides xmap)

/-- The storage of `tensorMap …`: logically NumLean's generic `ArrayType.tensorMap`; at run time one kernel. -/
@[implemented_by tensorMapBufImpl]
def tensorMapBuf {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : KernelExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsKernel₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) : CLBuffer K :=
  (ArrayType.tensorMap f xs xmap hxmap).data

/-- Run-time body of `tensorMap`. -/
def tensorMapImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : KernelExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsKernel₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) : (CL K)^[n] :=
  CLScalar.tensorOfBuffer (tensorMapBuf (e := e) f k params hk xs xmap hxmap) (CLScalar.size_data_eq _)

/-- `xs[xmap i] := f xs[xmap i]` on a device tensor: logically NumLean's `ArrayType.tensorMap`; at run time the
printed tree `k` as one kernel (in place when `xs` is exclusive). -/
@[expose, implemented_by tensorMapImpl]
def tensorMap {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : KernelExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsKernel₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) : (CL K)^[n] :=
  ArrayType.tensorMap f xs xmap hxmap

/-! ### `tensorZip` -/

/-- Run-time body of `tensorZipBuf`. -/
@[inline] unsafe def tensorZipBufImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K → CL K) (k : KernelExpr (CL K) 2 nparam)
    (params : Fin nparam → CL K) (_hk : IsKernel₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (_hxmap : xmap.Injective) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : CLBuffer K :=
  zipRaw (e := e) (prelude (K := K) k) (Array.ofFn params) xs.data (layoutExtents shape) (layoutOffset xmap)
    (layoutStrides xmap) ys.data (layoutOffset ymap) (layoutStrides ymap)

@[implemented_by tensorZipBufImpl]
def tensorZipBuf {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K → CL K) (k : KernelExpr (CL K) 2 nparam)
    (params : Fin nparam → CL K) (hk : IsKernel₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : CLBuffer K :=
  (ArrayType.tensorZip f xs xmap hxmap ys ymap).data

def tensorZipImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K → CL K) (k : KernelExpr (CL K) 2 nparam)
    (params : Fin nparam → CL K) (hk : IsKernel₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : (CL K)^[n] :=
  CLScalar.tensorOfBuffer (tensorZipBuf (e := e) f k params hk xs xmap hxmap ys ymap) (CLScalar.size_data_eq _)

/-- `xs[xmap i] := f xs[xmap i] ys[ymap i]` on device tensors: logically NumLean's `ArrayType.tensorZip`; at run
time one kernel. -/
@[expose, implemented_by tensorZipImpl]
def tensorZip {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K → CL K) (k : KernelExpr (CL K) 2 nparam)
    (params : Fin nparam → CL K) (hk : IsKernel₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : (CL K)^[n] :=
  ArrayType.tensorZip f xs xmap hxmap ys ymap

/-! ### `tensorMapMax` -/

/-- Run-time body of `tensorMapMax`: the order-preserving max tree. -/
@[inline] unsafe def tensorMapMaxImpl {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : KernelExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (_hk : IsKernel₁ k params f) {m n : Nat} (xs : (CL K)^[n])
    (xmap : Layout h(m + 1) h(n)) : CL K :=
  mapMaxRaw (e := e) (OpenCLType.toDevice (default : K)) (prelude (K := K) k) (Array.ofFn params) xs.data
    (layoutExtents h(m + 1)) (layoutOffset xmap) (layoutStrides xmap)

/-- The maximum of `f` over the `m + 1` entries of the layout: logically NumLean's `ArrayType.tensorMapMax` (the
left fold of `ROps.max` from the first entry); at run time the order-preserving tree of `maxEntry`, which is that
fold for every group count (`ROps.max` is associative with identity `-∞`, Phase 9 (a)). -/
@[expose, implemented_by tensorMapMaxImpl]
def tensorMapMax {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : KernelExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsKernel₁ k params f) {m n : Nat} (xs : (CL K)^[n])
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
    {nparam : Nat} (f : CL K → CL K) (k : KernelExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (_hk : IsKernel₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL K :=
  mapSumRaw (e := e) (OpenCLType.toDevice (default : K)) (prelude (K := K) k) (Array.ofFn params) xs.data
    (layoutExtents shape) (layoutOffset xmap) (layoutStrides xmap)

/-- The sum of `f` over the entries of the layout on a device tensor, in an unspecified order: logically an
admissible value (`tensorMapSum_admissible`); at run time the sum tree of `tensorSum` (two launches, no sync). -/
@[expose, implemented_by tensorMapSumImpl]
def tensorMapSum {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : KernelExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsKernel₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL K :=
  tensorMapSumSpec f xs xmap

/-- `tensorMapSum` brought to the host is what some lawful host kernel returns for the sum of the mapped
entries. -/
theorem tensorMapSum_admissible {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
    [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)] [CLKernelScalar K]
    [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]
    {nparam : Nat} (f : CL K → CL K) (k : KernelExpr (CL K) 1 nparam)
    (params : Fin nparam → CL K) (hk : IsKernel₁ k params f) {r : Rank} {n : Nat} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) :
    CLRoundingSpec.SumOK (Tensor.toHost (X := K) (Tensor.ofVector (xs.toVector.map f) : (CL K)^[n])) xmap
      (OpenCLType.toHost (tensorMapSum (e := e) f k params hk xs xmap)) := by
  rw [tensorMapSum, tensorMapSumSpec, OpenCLType.toHost_toDevice]
  exact Classical.choose_spec (CLRoundingSpec.sumOK_exists _ _)

end CLKernel

/-- The element-wise maps and map-reductions of NumLean on device tensors of real scalars run as kernels printed
from their `KernelExpr` (`CLKernel`); there is no lawful instance (the device's elementary functions are not the
host's). -/
instance instTensorKernelOpsCLBuffer {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type}
    [OpenCLType K KCL] [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [ROps (CL K)]
    [CLKernel.CLKernelScalar K] [Inhabited K] [RingOps K] [Star K] [HasDefaultFlatRepr K (Buffer K)]
    [CLRoundingSpec K] :
    TensorKernelOps (CLBuffer K) (CL K) where
  tensorMap := CLKernel.tensorMap (e := e)
  tensorZip := CLKernel.tensorZip (e := e)
  tensorMapMax := CLKernel.tensorMapMax (e := e)
  tensorMapSum := CLKernel.tensorMapSum (e := e)

end NumLean
