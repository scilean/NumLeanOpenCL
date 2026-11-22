module

public import NumLeanOpenCL.Data.Kernel.Map

/-!
# The hand-written kernel maps (a reference)

`CLKernel.HandWritten.tensorMap`, `tensorZip`: the element-wise map and zip of device tensors as the hand-written
kernels `kmap`, `kzip` of `opencl/kmap.cl` with the tree printed into them (`CLKernel.prelude`,
`MapExpr.toCExpr`). **Not an instance**: the instances `TensorKernelOps (CLBuffer K) (CL K)` run NumLean's kernel
language (`Data/Kernel/Map.lean`); these are kept as the reference of the benchmark
(`Benchmarks/KernelBenchmark.lean`). Logically each is NumLean's generic `ArrayType.tensorMap` (`tensorZip`); the
`unsafe` run-time bodies are trusted (their docstrings).
-/

public section

namespace NumLean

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


end CLKernel.HandWritten

end NumLean
