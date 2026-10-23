module

public import NumLeanOpenCL.Data.Ring.Basic
public import NumLean.Data.ArrayType.TensorScatter

/-!
# `tensorScatterAdd` without atomics

`CLScalar.tensorScatterAdd src srcMap dst dstMap` on `Tensor KCL (Fin _)` runs the kernels of
`opencl/scatter.cl` (`c/numleanopencl_scatter.c`). Its logical body is NumLean's generic
`ArrayType.tensorScatterAdd` at `Ks := CLBuffer K`, the ordered fold `Vector.tensorScatterAdd`
(`toVector_tensorScatterAdd`): `dst[dstMap i] := dst[dstMap i] + src[srcMap i]` for `i` in the row-major order
of the shape, with `dstMap` possibly non-injective (repeated destinations add repeatedly, in that order).

NumLean's `TensorScatterAddOps` takes affine layouts, not a `LookupMap`, so the inverse map is built from the
destination layout (plan note, "Settled in Phase 5" (h)). At run time:

* a destination that passes the sufficient injectivity test of the C side (no stride-0 axis, each stride
  beyond the reach of the smaller ones) is one elementwise launch: one add per destination;
* otherwise the CSR by destination is built on the host in the row-major order of the logical index (a
  counting sort, stable), uploaded (three arrays), and one work item per touched destination adds its
  sources in that order, starting from the destination's value.

Both compute exactly the ordered fold, so the results are bit for bit those of the spec. `src` is borrowed,
`dst` consumed (in place when exclusive and not `src`). An empty shape: no OpenCL call. No atomics.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor Interfaces.Algebra

section Raw

variable {K : Type}

/-- The launcher behind `tensorScatterAdd` (`c/numleanopencl_scatter.c`): `dst[dstOff + Σ i·dstStride] :=
dst[…] + src[srcOff + Σ i·srcStride]` for every multi-index `i` below `extents`, in row-major order. `src` is
borrowed, `dst` consumed. Only `tensorScatterAddBufImpl` calls it. -/
@[extern "numleanopencl_ring_scatter_add"]
unsafe def tensorScatterAddRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind : UInt32)
    (_src : @& CLBuffer K) (dst : CLBuffer K) (_extents : @& Array USize) (_srcOff : USize)
    (_srcStrides : @& Array USize) (_dstOff : USize) (_dstStrides : @& Array USize) : CLBuffer K :=
  dst

end Raw

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K KCL] [HasDefaultFlatRepr KCL (CLBuffer K)]

-- As in `Elementwise.lean`, every declaration takes the ring instances explicitly.

/-- Run-time body of `tensorScatterAddBuf`: the descriptor and one call of `tensorScatterAddRaw`. -/
@[inline] unsafe def tensorScatterAddBufImpl {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (src : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor KCL (Fin m))
    (dstMap : Layout shape h(m)) : CLBuffer K :=
  tensorScatterAddRaw (CLRingScalar.kind (K := K) (n := e) (KCL := KCL)) src.data dst.data
    (layoutExtents shape) (layoutOffset srcMap) (layoutStrides srcMap) (layoutOffset dstMap)
    (layoutStrides dstMap)

/-- The storage of `tensorScatterAdd …`; at run time one kernel launch (plus the CSR upload for a
non-injective destination), in place when the storage of `dst` is exclusive. -/
@[implemented_by tensorScatterAddBufImpl]
def tensorScatterAddBuf {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (src : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor KCL (Fin m))
    (dstMap : Layout shape h(m)) : CLBuffer K :=
  (ArrayType.tensorScatterAdd src srcMap dst dstMap).data

theorem size_tensorScatterAddBuf {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (src : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor KCL (Fin m))
    (dstMap : Layout shape h(m)) : (tensorScatterAddBuf src srcMap dst dstMap).size = m :=
  size_data_eq _

/-- Run-time body of `tensorScatterAdd`: `tensorScatterAddBuf` with its size proof. -/
def tensorScatterAddImpl {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (src : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor KCL (Fin m))
    (dstMap : Layout shape h(m)) : Tensor KCL (Fin m) :=
  tensorOfBuffer (tensorScatterAddBuf src srcMap dst dstMap) (size_tensorScatterAddBuf src srcMap dst dstMap)

/-- Ordered scatter-add on device tensors: `dst[dstMap i] := dst[dstMap i] + src[srcMap i]` for `i` in
row-major order, `dstMap` possibly non-injective. Logically NumLean's generic `ArrayType.tensorScatterAdd`
at `Ks := CLBuffer K`; at run time without atomics (an elementwise launch or the host-built CSR), no sync, in
place when `dst` is exclusive. -/
@[expose, implemented_by tensorScatterAddImpl]
def tensorScatterAdd {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (src : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor KCL (Fin m))
    (dstMap : Layout shape h(m)) : Tensor KCL (Fin m) :=
  ArrayType.tensorScatterAdd src srcMap dst dstMap

/-- The logical body of `tensorScatterAdd` is NumLean's ordered fold on the specification vectors. -/
theorem toVector_tensorScatterAdd {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]
    (src : Tensor KCL (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor KCL (Fin m))
    (dstMap : Layout shape h(m)) :
    (tensorScatterAdd src srcMap dst dstMap).toVector =
      Vector.tensorScatterAdd src.toVector srcMap dst.toVector dstMap :=
  ArrayType.toVector_tensorScatterAdd src srcMap dst dstMap

end CLScalar

end NumLean
