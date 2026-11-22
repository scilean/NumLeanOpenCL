module

public import NumLeanOpenCL.Data.Ring
public import NumLeanOpenCL.Kernel.Run
public import NumLean.Kernel.Ops.Map
public import NumLean.Interface.TensorKernel
public import NumLean.Interface.Host.Internal.TensorKernel
public import NumLean.Interface.MapExpr.C
public import NumLean.Scalar.Float32
public import NumLean.Scalar.Float64

/-!
# Kernel maps: NumLean's `TensorKernelOps` on device tensors (plan Phase 10, s4)

`Tensor.map`, `zipWith`, `mapMax`, `mapSum` (and through them NumLean's `maxEntry`, `minEntry`, `sumExpSub`,
`logSumExp`, `softmax`) on `(CL K)^[n]` for `K = Float32, Float64` (`instTensorKernelOpsCLFloat32`,
`instTensorKernelOpsCLFloat64`):

* **`tensorMap`, `tensorZip` are NumLean's kernel language**: one launch in place of the kernel of the tree through
  the layouts of any rank (`KernelLang.Ops.map`, `Ops.zip`: `MapExpr.mapN` over the normalised axes), by the
  instance `KernelOps (CL K)` of this library (`Kernel/Run.lean`). Logically each is the kernel's semantics, which
  is `Vector.tensorMap f` exactly (`KernelLang.Ops.Lemmas.toVector_map`, `toVector_zip`: the tree computes `f` in
  the model of the device scalars); no trusted code of this library beyond the launch of `KernelOps`. The kernel
  object of a call site is built once (`MapExpr.mapFamCached`), so its text is printed once per process. The
  hand-written kernels `kmap`, `kzip` are kept as a reference (`HandWritten/Map.lean`).
* **The reductions** run the hand-written trees of `opencl/kmap.cl` (`c/numleanopencl_kmap.c`) with the tree printed
  into them: `prelude k` is the text compiled before `opencl/kmap.cl`: `KF1(v0)` is `k.toCExpr` with this backend's
  names (`clKernelNames`: OpenCL's overloaded `fabs`, `sqrt`, `exp`, `log`, `sin`, `cos`, and `k_min`/`k_max`,
  NumLean's NaN-propagating `ROps.min`/`ROps.max`), literals as exact hexadecimal constants of the host value;
  `KPARAMS`/`KLOAD` declare and read the parameters (plan rule 2: a pending parameter is read on the device, no
  sync). `mapMax` is logically NumLean's left fold (`ArrayType.tensorMapMax`); its order-preserving tree
  (`kmax_stage1/2`, the tree of `maxEntry`, Phase 9 (a)) is that left fold for every group count, which is trusted
  (an equality of `ROps.max` trees that the logic cannot prove over the opaque floats). `mapSum` is an **admissible
  value** in the sense of Phase 8 (`tensorMapSum_admissible`). A kernel of the language for these two would need
  that tree as a theorem (the max) or a reduction whose order meets the admissibility of this backend (the sum).
* There is **no `LawfulTensorKernelOps` instance**: the reductions are not NumLean's left folds bit for bit.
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

/-- This backend's names for `MapExpr.toCExpr`: OpenCL's overloaded built-ins and the `k_min`/`k_max` of
`opencl/kmap.cl`; a literal is printed from its host value (`toHost` of a literal is a host scalar: no sync). -/
def clKernelNames {K KCL : Type} [OpenCLType K KCL] [CLKernelScalar K] : MapCNames KCL where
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
    (k : MapExpr KCL nvar nparam) : String :=
  let ps := List.range nparam
  let decls := String.join (ps.map fun i => s!", T p{i}_val, __global const T* p{i}_buf, int p{i}_dev")
  let loads := String.join (ps.map fun i => s!"T p{i} = p{i}_dev ? p{i}_buf[0] : p{i}_val; ")
  let args := String.intercalate ", " ((List.range nvar).map fun i => s!"v{i}")
  s!"#define KPARAMS {decls}\n#define KLOAD {loads}\n#define KF{nvar}({args}) " ++
    k.toCExpr (clKernelNames (K := K)) ++ "\n"

section Raw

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

end Raw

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
fold for every group count (`ROps.max` is associative with identity `-∞`, Phase 9 (a)). -/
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

end CLKernel

/-- **The element-wise maps of `CL Float32`**: `tensorMap` and `tensorZip` are **NumLean's kernel language**, one
launch in place of the kernel of the tree through the layouts (`KernelLang.Ops.map`, `Ops.zip`, by the instance
`KernelOps CLFloat32`); the reductions run the hand-written trees of `opencl/kmap.cl` (`CLKernel.tensorMapMax`,
`tensorMapSum`). -/
instance (priority := high) instTensorKernelOpsCLFloat32 : TensorKernelOps (CLBuffer Float32) CLFloat32 where
  tensorMap _ k params _ _ _ _ xs xmap hx := KernelLang.Ops.map k params xs xmap hx
  tensorZip _ k params _ _ _ _ _ xs xmap hx ys ymap := KernelLang.Ops.zip k params xs xmap hx ys ymap
  tensorMapMax := CLKernel.tensorMapMax (e := 4)
  tensorMapSum := CLKernel.tensorMapSum (e := 4)

/-- **The element-wise maps of `CL Float64`**: as for `CL Float32` (`instTensorKernelOpsCLFloat32`). -/
instance (priority := high) instTensorKernelOpsCLFloat64 : TensorKernelOps (CLBuffer Float64) CLFloat64 where
  tensorMap _ k params _ _ _ _ xs xmap hx := KernelLang.Ops.map k params xs xmap hx
  tensorZip _ k params _ _ _ _ _ xs xmap hx ys ymap := KernelLang.Ops.zip k params xs xmap hx ys ymap
  tensorMapMax := CLKernel.tensorMapMax (e := 8)
  tensorMapSum := CLKernel.tensorMapSum (e := 8)

end NumLean
