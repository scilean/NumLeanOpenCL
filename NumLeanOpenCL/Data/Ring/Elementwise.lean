module

public import NumLeanOpenCL.Data.Ring.Basic

/-!
# `tensorScal`, `tensorAxpy`, `tensorAxpySelf` and `tensorMul` as layout-aware kernels

`CLScalar.tensorScal a xs xmap`, `CLScalar.tensorAxpy a xs xmap ys ymap`, `CLScalar.tensorAxpySelf a
data srcMap dstMap` and `CLScalar.tensorMul xs xmap ys ymap` on `Tensor KCL (Fin _)` run the kernels
`ring_scal`, `ring_axpy`, `ring_axpy_self` and `ring_mul` of `opencl/ring.cl`
(`c/numleanopencl_ring.c`), for every `CLRingScalar` (`CLFloat32`, `CLComplex32`). Their logical
bodies are NumLean's generic `ArrayType.tensorScal`/`tensorAxpy`/`tensorAxpySelf`/`tensorMul` at
`Ks := CLBuffer K`: `a * x`, `y + a * x`, `data[dst] + a * data[src]` and `y * x` at every index of
the shape, in the order of the `Vector.tensor*` definitions, which is what the kernels compute.
`tensorAxpySelf` is one pass over one buffer: the destination layout is injective and disjoint from
the source layout, so no work item reads an element another one writes (the argument of Phase 4's
`copySliceSelf`).

Every operation has three layers (the pattern of the phase, plan note "Settled in Phase 5", (b)):

1. the launcher `…Raw`, an `@[extern] unsafe def` with the element size and `ByteRepr` borrowed
   (`{e : @& Nat} [_inst : @& ByteRepr K e]`), the scalar kind, the scalar borrowed (`@& KCL`), the
   buffers, and the layout descriptor (`CLScalar.layoutExtents`, `layoutOffset`, `layoutStrides`);
2. a safe buffer-level definition `…Buf` whose logical body is the `data` of the generic operation,
   `@[implemented_by]` an unsafe implementation that builds the descriptor and calls the launcher;
   its size lemma `size_…Buf` is `CLScalar.size_data_eq`;
3. the wrapper on tensors, `@[expose, implemented_by …Impl]` with the generic operation as its body,
   where `…Impl` rebuilds the tensor from `…Buf` with `CLScalar.tensorOfBuffer` and the real size
   proof (no `lcProof`, no `unsafeCast`).

The scalar is dual (plan rule 2): a host scalar is a kernel argument by value (0 bytes up, so
`tensorScal 2 x` uploads nothing), a pending scalar is read by the kernel from its buffer (no sync).
The output is consumed: an exclusive device buffer is written in place (1 launch, 0 allocations), a
shared one is copied on the device first (1 allocation, the original intact), a host view is
uploaded. A host-view `xs` of `tensorAxpy` is uploaded to a temporary. An empty shape makes no
OpenCL call. More than 4 axes after merging loop on the host (one asynchronous launch per outer
index), as for the layout kernels.

The refinement lemmas `toVector_tensorScal`, `toVector_tensorAxpy`, `toVector_tensorAxpySelf`,
`toVector_tensorMul` state that the host values of the result are NumLean's `Vector.tensor*` of the
host values, and `toHost_tensorScal`, … that `Tensor.toHost` of the result is NumLean's generic
operation on `Buffer K` with the host data (what the tests compare against). They use only the data
laws of `CLRingScalar`.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor Interfaces.Algebra

section Raw

variable {K : Type} {KCL : Type}

/-- The launcher behind `tensorScal` (`c/numleanopencl_ring.c`, kernel `ring_scal`): `xs[off +
Σ idx·stride] := a * xs[…]` for every multi-index `idx` below `extents`. `a` is borrowed, `xs`
consumed. The C side checks that the layout stays in bounds (an internal panic otherwise) and trusts
that it is injective. Only `tensorScalBufImpl` calls it; its body is never used. -/
@[extern "numleanopencl_ring_scal"]
unsafe def tensorScalRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind : UInt32)
    (_a : @& KCL) (xs : CLBuffer K) (_extents : @& Array USize) (_off : USize)
    (_strides : @& Array USize) : CLBuffer K :=
  xs

/-- The launcher behind `tensorAxpy` (kernel `ring_axpy`): `ys[yOff + Σ idx·yStride] := ys[…] + a *
xs[xOff + Σ idx·xStride]` for every multi-index `idx` below `extents`. `a` and `xs` are borrowed, `ys`
consumed. Bounds are checked in C; the `ys` layout is trusted to be injective. Only
`tensorAxpyBufImpl` calls it. -/
@[extern "numleanopencl_ring_axpy"]
unsafe def tensorAxpyRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind : UInt32)
    (_a : @& KCL) (_xs : @& CLBuffer K) (ys : CLBuffer K) (_extents : @& Array USize) (_xOff : USize)
    (_xStrides : @& Array USize) (_yOff : USize) (_yStrides : @& Array USize) : CLBuffer K :=
  ys

/-- The launcher behind `tensorAxpySelf` (kernel `ring_axpy_self`): `data[dstOff + Σ idx·dstStride] :=
data[…] + a * data[srcOff + Σ idx·srcStride]` for every multi-index `idx` below `extents`. `a` is
borrowed, `data` consumed. Bounds are checked in C; the destination layout is trusted to be injective
and disjoint from the source layout. Only `tensorAxpySelfBufImpl` calls it. -/
@[extern "numleanopencl_ring_axpy_self"]
unsafe def tensorAxpySelfRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind : UInt32)
    (_a : @& KCL) (data : CLBuffer K) (_extents : @& Array USize) (_srcOff : USize)
    (_srcStrides : @& Array USize) (_dstOff : USize) (_dstStrides : @& Array USize) : CLBuffer K :=
  data

/-- The launcher behind `tensorMul` (kernel `ring_mul`): `ys[yOff + Σ idx·yStride] := ys[…] *
xs[xOff + Σ idx·xStride]` for every multi-index `idx` below `extents`. `xs` is borrowed, `ys`
consumed. Bounds are checked in C; the `ys` layout is trusted to be injective. Only
`tensorMulBufImpl` calls it. -/
@[extern "numleanopencl_ring_mul"]
unsafe def tensorMulRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind : UInt32)
    (_xs : @& CLBuffer K) (ys : CLBuffer K) (_extents : @& Array USize) (_xOff : USize)
    (_xStrides : @& Array USize) (_yOff : USize) (_yStrides : @& Array USize) : CLBuffer K :=
  ys

end Raw

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K KCL] [HasDefaultFlatRepr KCL (CLBuffer K)]

-- Every declaration below takes the ring instances `[RingOps K] [Star K] [RingOps KCL] [Star KCL]
-- [CLRingScalar K KCL]` explicitly: a run-time body and its `implemented_by` target must have the
-- same binders, and section variables used only in a body are not included.

/-! ### `tensorScal` -/

/-- Run-time body of `tensorScalBuf`: the descriptor and one call of `tensorScalRaw`. -/
@[inline] unsafe def tensorScalBufImpl {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (_hxmap : xmap.Injective) : CLBuffer K :=
  tensorScalRaw (CLRingScalar.kind (K := K) (n := e) (KCL := KCL)) a xs.data (layoutExtents shape)
    (layoutOffset xmap) (layoutStrides xmap)

/-- The storage of `tensorScal a xs xmap hxmap`; at run time one launch of `ring_scal` (per index of
the outer axes beyond rank 4 after merging), in place when the storage of `xs` is exclusive. -/
@[implemented_by tensorScalBufImpl]
def tensorScalBuf {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL) (xs : Tensor KCL (Fin n))
    (xmap : Layout shape h(n)) (hxmap : xmap.Injective) : CLBuffer K :=
  (ArrayType.tensorScal a xs xmap hxmap).data

theorem size_tensorScalBuf {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) :
    (tensorScalBuf a xs xmap hxmap).size = n :=
  size_data_eq _

/-- Run-time body of `tensorScal`: `tensorScalBuf` with its size proof. -/
def tensorScalImpl {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL) (xs : Tensor KCL (Fin n))
    (xmap : Layout shape h(n)) (hxmap : xmap.Injective) : Tensor KCL (Fin n) :=
  tensorOfBuffer (tensorScalBuf a xs xmap hxmap) (size_tensorScalBuf a xs xmap hxmap)

/-- `xs[xmap i] := a * xs[xmap i]` on a device tensor. Logically NumLean's generic
`ArrayType.tensorScal` at `Ks := CLBuffer K`; at run time the kernel `ring_scal` (a host `a` by
value, a pending `a` read on the device, no sync), in place when `xs` is exclusive. -/
@[expose, implemented_by tensorScalImpl]
def tensorScal {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL) (xs : Tensor KCL (Fin n))
    (xmap : Layout shape h(n)) (hxmap : xmap.Injective) : Tensor KCL (Fin n) :=
  ArrayType.tensorScal a xs xmap hxmap

/-! ### `tensorAxpy` -/

/-- Run-time body of `tensorAxpyBuf`: the descriptor of both layouts and one call of
`tensorAxpyRaw`. -/
@[inline] unsafe def tensorAxpyBufImpl {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (_hymap : ymap.Injective) : CLBuffer K :=
  tensorAxpyRaw (CLRingScalar.kind (K := K) (n := e) (KCL := KCL)) a xs.data ys.data (layoutExtents shape)
    (layoutOffset xmap) (layoutStrides xmap) (layoutOffset ymap) (layoutStrides ymap)

/-- The storage of `tensorAxpy a xs xmap ys ymap hymap`; at run time one launch of `ring_axpy` (per
index of the outer axes), in place when the storage of `ys` is exclusive. -/
@[implemented_by tensorAxpyBufImpl]
def tensorAxpyBuf {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL) (xs : Tensor KCL (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m)) (ymap : Layout shape h(m))
    (hymap : ymap.Injective) : CLBuffer K :=
  (ArrayType.tensorAxpy a xs xmap ys ymap hymap).data

theorem size_tensorAxpyBuf {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    (tensorAxpyBuf a xs xmap ys ymap hymap).size = m :=
  size_data_eq _

/-- Run-time body of `tensorAxpy`: `tensorAxpyBuf` with its size proof. -/
def tensorAxpyImpl {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL) (xs : Tensor KCL (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m)) (ymap : Layout shape h(m))
    (hymap : ymap.Injective) : Tensor KCL (Fin m) :=
  tensorOfBuffer (tensorAxpyBuf a xs xmap ys ymap hymap) (size_tensorAxpyBuf a xs xmap ys ymap hymap)

/-- `ys[ymap i] := ys[ymap i] + a * xs[xmap i]` on device tensors. Logically NumLean's generic
`ArrayType.tensorAxpy` at `Ks := CLBuffer K`; at run time the kernel `ring_axpy`, in place when `ys`
is exclusive. -/
@[expose, implemented_by tensorAxpyImpl]
def tensorAxpy {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL) (xs : Tensor KCL (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m)) (ymap : Layout shape h(m))
    (hymap : ymap.Injective) : Tensor KCL (Fin m) :=
  ArrayType.tensorAxpy a xs xmap ys ymap hymap

/-! ### `tensorAxpySelf` -/

/-- Run-time body of `tensorAxpySelfBuf`: the descriptor of both layouts and one call of
`tensorAxpySelfRaw`. -/
@[inline] unsafe def tensorAxpySelfBufImpl {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (data : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dstMap : Layout shape h(n))
    (_hdst : dstMap.Injective) (_h : Disjoint srcMap.range dstMap.range) : CLBuffer K :=
  tensorAxpySelfRaw (CLRingScalar.kind (K := K) (n := e) (KCL := KCL)) a data.data (layoutExtents shape)
    (layoutOffset srcMap) (layoutStrides srcMap) (layoutOffset dstMap) (layoutStrides dstMap)

/-- The storage of `tensorAxpySelf a data srcMap dstMap hdst h`; at run time one launch of
`ring_axpy_self` (per index of the outer axes), in place when the storage of `data` is exclusive. -/
@[implemented_by tensorAxpySelfBufImpl]
def tensorAxpySelfBuf {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (data : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dstMap : Layout shape h(n))
    (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) : CLBuffer K :=
  (ArrayType.tensorAxpySelf a data srcMap dstMap hdst h).data

theorem size_tensorAxpySelfBuf {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (data : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dstMap : Layout shape h(n))
    (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    (tensorAxpySelfBuf a data srcMap dstMap hdst h).size = n :=
  size_data_eq _

/-- Run-time body of `tensorAxpySelf`: `tensorAxpySelfBuf` with its size proof. -/
def tensorAxpySelfImpl {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (data : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dstMap : Layout shape h(n))
    (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) : Tensor KCL (Fin n) :=
  tensorOfBuffer (tensorAxpySelfBuf a data srcMap dstMap hdst h)
    (size_tensorAxpySelfBuf a data srcMap dstMap hdst h)

/-- `data[dstMap i] := data[dstMap i] + a * data[srcMap i]` on a device tensor. Logically NumLean's
generic `ArrayType.tensorAxpySelf` at `Ks := CLBuffer K`; at run time the kernel `ring_axpy_self`, in
place when `data` is exclusive. -/
@[expose, implemented_by tensorAxpySelfImpl]
def tensorAxpySelf {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (data : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dstMap : Layout shape h(n))
    (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) : Tensor KCL (Fin n) :=
  ArrayType.tensorAxpySelf a data srcMap dstMap hdst h

/-! ### `tensorMul` -/

/-- Run-time body of `tensorMulBuf`: the descriptor of both layouts and one call of `tensorMulRaw`. -/
@[inline] unsafe def tensorMulBufImpl {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (_hymap : ymap.Injective) : CLBuffer K :=
  tensorMulRaw (CLRingScalar.kind (K := K) (n := e) (KCL := KCL)) xs.data ys.data (layoutExtents shape)
    (layoutOffset xmap) (layoutStrides xmap) (layoutOffset ymap) (layoutStrides ymap)

/-- The storage of `tensorMul xs xmap ys ymap hymap`; at run time one launch of `ring_mul` (per index
of the outer axes), in place when the storage of `ys` is exclusive. -/
@[implemented_by tensorMulBufImpl]
def tensorMulBuf {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) : CLBuffer K :=
  (ArrayType.tensorMul xs xmap ys ymap hymap).data

theorem size_tensorMulBuf {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    (tensorMulBuf xs xmap ys ymap hymap).size = m :=
  size_data_eq _

/-- Run-time body of `tensorMul`: `tensorMulBuf` with its size proof. -/
def tensorMulImpl {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) : Tensor KCL (Fin m) :=
  tensorOfBuffer (tensorMulBuf xs xmap ys ymap hymap) (size_tensorMulBuf xs xmap ys ymap hymap)

/-- `ys[ymap i] := ys[ymap i] * xs[xmap i]` on device tensors (this operand order). Logically
NumLean's generic `ArrayType.tensorMul` at `Ks := CLBuffer K`; at run time the kernel `ring_mul`, in
place when `ys` is exclusive. -/
@[expose, implemented_by tensorMulImpl]
def tensorMul {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) : Tensor KCL (Fin m) :=
  ArrayType.tensorMul xs xmap ys ymap hymap

/-! ### Refinement -/

/-- The host values of `tensorScal` are NumLean's `Vector.tensorScal` of the host values. -/
theorem toVector_tensorScal {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) :
    (tensorScal a xs xmap hxmap).toVector.map (OpenCLType.toHost : KCL → K) =
      Vector.tensorScal (OpenCLType.toHost a : K) (xs.toVector.map OpenCLType.toHost) xmap
        hxmap := by
  rw [tensorScal, ArrayType.toVector_tensorScal]
  ext k hk
  simp only [Vector.getElem_map, Vector.getElem_tensorScal]
  split <;> simp [CLRingScalar.toHost_mul]

/-- The host values of `tensorAxpy` are NumLean's `Vector.tensorAxpy` of the host values. -/
theorem toVector_tensorAxpy {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    (tensorAxpy a xs xmap ys ymap hymap).toVector.map (OpenCLType.toHost : KCL → K) =
      Vector.tensorAxpy (OpenCLType.toHost a : K) (xs.toVector.map OpenCLType.toHost) xmap
        (ys.toVector.map OpenCLType.toHost) ymap hymap := by
  rw [tensorAxpy, ArrayType.toVector_tensorAxpy]
  ext k hk
  simp only [Vector.getElem_map, Vector.getElem_tensorAxpy]
  split <;> simp [CLRingScalar.toHost_add, CLRingScalar.toHost_mul]

/-- The host values of `tensorAxpySelf` are NumLean's `Vector.tensorAxpySelf` of the host values. -/
theorem toVector_tensorAxpySelf {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (data : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dstMap : Layout shape h(n))
    (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    (tensorAxpySelf a data srcMap dstMap hdst h).toVector.map (OpenCLType.toHost : KCL → K) =
      Vector.tensorAxpySelf (OpenCLType.toHost a : K) (data.toVector.map OpenCLType.toHost) srcMap
        dstMap hdst h := by
  rw [tensorAxpySelf, ArrayType.toVector_tensorAxpySelf]
  ext k hk
  simp only [Vector.getElem_map, Vector.getElem_tensorAxpySelf]
  split <;> simp [CLRingScalar.toHost_add, CLRingScalar.toHost_mul]

/-- The host values of `tensorMul` are NumLean's `Vector.tensorMul` of the host values. -/
theorem toVector_tensorMul {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    (tensorMul xs xmap ys ymap hymap).toVector.map (OpenCLType.toHost : KCL → K) =
      Vector.tensorMul (xs.toVector.map OpenCLType.toHost) xmap (ys.toVector.map OpenCLType.toHost)
        ymap hymap := by
  rw [tensorMul, ArrayType.toVector_tensorMul]
  ext k hk
  simp only [Vector.getElem_map, Vector.getElem_tensorMul]
  split <;> simp [CLRingScalar.toHost_mul]

variable [HasDefaultFlatRepr K (Buffer K)]

/-- `tensorScal` on the device, brought to the host, is NumLean's generic `tensorScal` on `Buffer K`
with the host data. -/
theorem toHost_tensorScal {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (hxmap : xmap.Injective) :
    Tensor.toHost (X := K) (tensorScal a xs xmap hxmap) =
      ArrayType.tensorScal (Ks := Buffer K) (OpenCLType.toHost a) (Tensor.toHost (X := K) xs) xmap
        hxmap := by
  apply toHost_eq_of_toVector
  rw [toVector_tensorScal, ArrayType.toVector_tensorScal, toVector_toHost]

/-- `tensorAxpy` on the device, brought to the host, is NumLean's generic `tensorAxpy` on `Buffer K`
with the host data. -/
theorem toHost_tensorAxpy {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    Tensor.toHost (X := K) (tensorAxpy a xs xmap ys ymap hymap) =
      ArrayType.tensorAxpy (Ks := Buffer K) (OpenCLType.toHost a) (Tensor.toHost (X := K) xs) xmap
        (Tensor.toHost (X := K) ys) ymap hymap := by
  apply toHost_eq_of_toVector
  rw [toVector_tensorAxpy, ArrayType.toVector_tensorAxpy, toVector_toHost, toVector_toHost]

/-- `tensorAxpySelf` on the device, brought to the host, is NumLean's generic `tensorAxpySelf` on
`Buffer K` with the host data. -/
theorem toHost_tensorAxpySelf {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL] (a : KCL)
    (data : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dstMap : Layout shape h(n))
    (hdst : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    Tensor.toHost (X := K) (tensorAxpySelf a data srcMap dstMap hdst h) =
      ArrayType.tensorAxpySelf (Ks := Buffer K) (OpenCLType.toHost a) (Tensor.toHost (X := K) data)
        srcMap dstMap hdst h := by
  apply toHost_eq_of_toVector
  rw [toVector_tensorAxpySelf, ArrayType.toVector_tensorAxpySelf, toVector_toHost]

/-- `tensorMul` on the device, brought to the host, is NumLean's generic `tensorMul` on `Buffer K`
with the host data. -/
theorem toHost_tensorMul {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (xs : Tensor KCL (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor KCL (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    Tensor.toHost (X := K) (tensorMul xs xmap ys ymap hymap) =
      ArrayType.tensorMul (Ks := Buffer K) (Tensor.toHost (X := K) xs) xmap
        (Tensor.toHost (X := K) ys) ymap hymap := by
  apply toHost_eq_of_toVector
  rw [toVector_tensorMul, ArrayType.toVector_tensorMul, toVector_toHost, toVector_toHost]

end CLScalar

end NumLean
