/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Ring.Admissible
public import NumLeanOpenCL.Spec.Reduce

/-!
# `tensorSum` and `tensorDot` as tree reductions

`CLScalar.tensorSum xs xmap` and `CLScalar.tensorDot xs xmap ys ymap` (sesquilinear, `star` on the left)
on `(CL K)^[_]` run the kernels of `opencl/reduce.cl` (`c/numleanopencl_ring.c`).

**Logical bodies: an admissible value, no fixed order.** The body is `toDevice` of `Classical.choose` of
"an admissible host result exists" (`CLRoundingSpec.sumOK_exists`, `Data/Ring/Admissible.lean`): a value
that some lawful host kernel returns on the host data. The only provable fact is `tensorSum_admissible` /
`tensorDot_admissible`, from which `Data/Ring/Rounding.lean` derives NumLean's rounding laws. So the
kernels may add in any order, also one that depends on the device. They currently use the fixed tree
`OpenCL.Spec.tensorSum`/`tensorDot` (`L = 256` lanes, `G = 64` groups, lane sums in index order from `0`,
then halving trees), the same bits for every work-group size; the tests check them against that tree.

The result is a **pending** device scalar (design rule 2): 2 launches (stage 1 over `G` work-groups, stage 2
in one), 2 allocations (the `G` partials, released after the enqueue, and the one-element result), 0
syncs, 0 bytes up. It can be passed on to another kernel (`tensorScal (tensorSum x) y`) without a sync.
An empty shape gives the host scalar `+0` with no OpenCL call. A host-view operand is uploaded to a
temporary; a layout with more than 4 axes after merging is first packed into a contiguous temporary
(exact data movement: 1 allocation and the launches of `copy_layout`, per operand).

The launchers `tensorSumRaw`, `tensorDotRaw` return `KCL` (they have no `OpenCLType` binder: it would become an extern
argument); their unsafe Lean body is `default`, from a borrowed `[Inhabited KCL]` that the C
side ignores (the run-time bodies supply `⟨0⟩`).
-/

public section

namespace NumLean

namespace CLScalar

open Tensor

section Raw

-- The `…Raw` externs keep `KCL`: an `OpenCLType` binder would become an extern argument.
variable {K : Type} {KCL : Type}

/-- The launcher behind `tensorSum` (`c/numleanopencl_ring.c`, kernels `reduce_sum_stage1` and
`reduce_stage2`): the reduction tree over `xs[off + Σ idx·stride]` for the row-major multi-indices `idx`
below `extents`, as a pending device scalar. `xs` is borrowed. The C side checks that the layout stays in
bounds. Only `tensorSumImpl` calls it; its body is never used. -/
@[extern "numleanopencl_ring_sum"]
unsafe def tensorSumRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] [_dflt : @& Inhabited KCL]
    (_kind : UInt32) (_xs : @& CLBuffer K) (_extents : @& Array USize) (_off : USize)
    (_strides : @& Array USize) : KCL :=
  default

/-- The launcher behind `tensorDot` (kernels `reduce_dot_stage1` and `reduce_stage2`): the reduction tree
over `star xs[xOff + Σ idx·xStride] * ys[yOff + Σ idx·yStride]`, as a pending device scalar. `xs` and `ys`
are borrowed. Only `tensorDotImpl` calls it. -/
@[extern "numleanopencl_ring_dot"]
unsafe def tensorDotRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] [_dflt : @& Inhabited KCL]
    (_kind : UInt32) (_xs _ys : @& CLBuffer K) (_extents : @& Array USize) (_xOff : USize)
    (_xStrides : @& Array USize) (_yOff : USize) (_yStrides : @& Array USize) : KCL :=
  default

end Raw

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)] [HasDefaultFlatRepr K (Buffer K)]

-- As in `Elementwise.lean`, every declaration takes the ring instances explicitly (a run-time body and
-- its `implemented_by` target must have the same binders).

/-- Run-time body of `tensorSum`: the descriptor and one call of `tensorSumRaw`. -/
@[inline] unsafe def tensorSumImpl {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL K :=
  have : Inhabited (CL K) := ⟨0⟩
  tensorSumRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K)) xs.data (layoutExtents shape)
    (layoutOffset xmap) (layoutStrides xmap)

/-- The sum of the entries of `xs` selected by `xmap`, in an unspecified order: logically an admissible
value (`tensorSum_admissible`); at run time two kernel launches and a pending device scalar (no sync). -/
@[expose, implemented_by tensorSumImpl]
def tensorSum {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL K :=
  OpenCLType.toDevice (Classical.choose (CLRoundingSpec.sumOK_exists (Tensor.toHost (X := K) xs) xmap))

/-- Run-time body of `tensorDot`: the descriptor of both layouts and one call of `tensorDotRaw`. -/
@[inline] unsafe def tensorDotImpl {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : CL K :=
  have : Inhabited (CL K) := ⟨0⟩
  tensorDotRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K)) xs.data ys.data (layoutExtents shape)
    (layoutOffset xmap) (layoutStrides xmap) (layoutOffset ymap) (layoutStrides ymap)

/-- The sesquilinear dot product `∑ star xs[xmap i] * ys[ymap i]` in an unspecified order: logically an
admissible value (`tensorDot_admissible`); at run time two kernel launches and a pending device scalar (no
sync). -/
@[expose, implemented_by tensorDotImpl]
def tensorDot {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : CL K :=
  OpenCLType.toDevice (Classical.choose
    (CLRoundingSpec.dotOK_exists (Tensor.toHost (X := K) xs) xmap (Tensor.toHost (X := K) ys) ymap))

/-! ### What is known: admissibility -/

/-- The host value of `tensorSum` is what some lawful host kernel returns on the host data. -/
theorem tensorSum_admissible {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) :
    CLRoundingSpec.SumOK (Tensor.toHost (X := K) xs) xmap (OpenCLType.toHost (tensorSum xs xmap)) := by
  rw [tensorSum, OpenCLType.toHost_toDevice]
  exact Classical.choose_spec (CLRoundingSpec.sumOK_exists _ _)

/-- The host value of `tensorDot` is what some lawful host kernel returns on the host data. -/
theorem tensorDot_admissible {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [CLRoundingSpec K]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) :
    CLRoundingSpec.DotOK (Tensor.toHost (X := K) xs) xmap (Tensor.toHost (X := K) ys) ymap
      (OpenCLType.toHost (tensorDot xs xmap ys ymap)) := by
  rw [tensorDot, OpenCLType.toHost_toDevice]
  exact Classical.choose_spec (CLRoundingSpec.dotOK_exists _ _ _ _)

/-- An entry of a tensor brought to the host is the host value of the device entry. -/
theorem atLayout_toHost {n : Nat} {r : Rank} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (i : FinHTuple shape) :
    (Tensor.toHost (X := K) xs).atLayout xmap i = OpenCLType.toHost (xs.atLayout xmap i) := by
  rw [Lemmas.atLayout_eq_getElem_toVector, Lemmas.atLayout_eq_getElem_toVector, toVector_toHost, Vector.getElem_map]

end CLScalar

end NumLean
