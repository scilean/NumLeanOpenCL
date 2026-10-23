module

public import NumLeanOpenCL.Data.Ring.Basic
public import NumLeanOpenCL.Spec.Reduce

/-!
# `tensorSum` and `tensorDot` as two-stage tree reductions

`CLScalar.tensorSum xs xmap` and `CLScalar.tensorDot xs xmap ys ymap` (sesquilinear, `star` on the left)
on `(CL K)^[_]` run the kernels of `opencl/reduce.cl` (`c/numleanopencl_ring.c`). Their logical
bodies are the fixed reduction tree of plan rule 5, `OpenCL.Spec.tensorSum`/`OpenCL.Spec.tensorDot` at
`Ks := CLBuffer K` (`tensorSum_eq`, `tensorDot_eq`): `L = 256` lanes per group, `G = 64` groups, the lane
sums in index order from `0`, then the halving trees over the lanes of a group and over the groups. The
kernels compute exactly this order for every work-group size (the virtual lanes of a work item run in
loops), so the bits do not depend on the device's work-group size.

The result is a **pending** device scalar (plan rule 2): 2 launches (stage 1 over `G` work-groups, stage 2
in one), 2 allocations (the `G` partials, released after the enqueue, and the one-element result), 0
syncs, 0 bytes up. It can be passed on to another kernel (`tensorScal (tensorSum x) y`) without a sync.
An empty shape gives the host scalar `+0` (the value of the tree on no terms) with no OpenCL call. A
host-view operand is uploaded to a temporary; a layout with more than 4 axes after merging is first
packed into a contiguous temporary (exact data movement: 1 allocation and the launches of
`copy_layout`, per operand).

The launchers `tensorSumRaw`, `tensorDotRaw` return `KCL` (they have no `OpenCLType` binder, see "Settled in the PR
#2 review" in the plan note); their unsafe Lean body is `default`, from a borrowed `[Inhabited KCL]` that the C
side ignores (the run-time bodies supply `⟨0⟩`).
`toHost_tensorSum`/`toHost_tensorDot`: the host value of the result is the same tree evaluated on the
host data (`OpenCL.Spec.tensorSum (Ks := Buffer K)` of `Tensor.toHost`), from the data laws of
`CLRingScalar` and `OpenCL.Spec.map_tensorSum`/`map_tensorDot`.
-/

public section

namespace NumLean

namespace CLScalar

open Tensor Interfaces.Algebra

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
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]

-- As in `Elementwise.lean`, every declaration takes the ring instances explicitly (a run-time body and
-- its `implemented_by` target must have the same binders).

/-- Run-time body of `tensorSum`: the descriptor and one call of `tensorSumRaw`. -/
@[inline] unsafe def tensorSumImpl {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL K :=
  have : Inhabited (CL K) := ⟨0⟩
  tensorSumRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K)) xs.data (layoutExtents shape)
    (layoutOffset xmap) (layoutStrides xmap)

/-- The sum of the entries of `xs` selected by `xmap`, in the fixed reduction tree of plan rule 5:
logically `OpenCL.Spec.tensorSum` at `Ks := CLBuffer K`; at run time two kernel launches and a pending
device scalar (no sync). -/
@[expose, implemented_by tensorSumImpl]
def tensorSum {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) : CL K :=
  OpenCL.Spec.tensorSum xs xmap

/-- Run-time body of `tensorDot`: the descriptor of both layouts and one call of `tensorDotRaw`. -/
@[inline] unsafe def tensorDotImpl {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : CL K :=
  have : Inhabited (CL K) := ⟨0⟩
  tensorDotRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K)) xs.data ys.data (layoutExtents shape)
    (layoutOffset xmap) (layoutStrides xmap) (layoutOffset ymap) (layoutStrides ymap)

/-- The sesquilinear dot product `∑ star xs[xmap i] * ys[ymap i]` in the fixed reduction tree: logically
`OpenCL.Spec.tensorDot` at `Ks := CLBuffer K`; at run time two kernel launches and a pending device
scalar (no sync). -/
@[expose, implemented_by tensorDotImpl]
def tensorDot {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) : CL K :=
  OpenCL.Spec.tensorDot xs xmap ys ymap

/-! ### The logical bodies -/

theorem tensorSum_eq {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) :
    tensorSum xs xmap = OpenCL.Spec.tensorSum xs xmap := rfl

theorem tensorDot_eq {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) :
    tensorDot xs xmap ys ymap = OpenCL.Spec.tensorDot xs xmap ys ymap := rfl

/-! ### On the host -/

/-- An entry of a tensor brought to the host is the host value of the device entry. -/
theorem atLayout_toHost [HasDefaultFlatRepr K (Buffer K)] {n : Nat} {r : Rank} {shape : Shape r}
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (i : FinHTuple shape) :
    (Tensor.toHost (X := K) xs).atLayout xmap i = OpenCLType.toHost (xs.atLayout xmap i) := by
  rw [atLayout_eq_getElem_toVector, atLayout_eq_getElem_toVector, toVector_toHost, Vector.getElem_map]

/-- The host value of `tensorSum` is the same tree evaluated on the host data. -/
theorem toHost_tensorSum [HasDefaultFlatRepr K (Buffer K)] {n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) :
    (OpenCLType.toHost (tensorSum xs xmap) : K) =
      OpenCL.Spec.tensorSum (Ks := Buffer K) (Tensor.toHost (X := K) xs) xmap :=
  OpenCL.Spec.map_tensorSum (OpenCLType.toHost : CL K → K) (CLRingScalar.toHost_zero (K := K) (n := e))
    (CLRingScalar.toHost_add (K := K) (n := e)) xs xmap _ xmap fun _ => atLayout_toHost xs xmap _

/-- The host value of `tensorDot` is the same tree evaluated on the host data. -/
theorem toHost_tensorDot [HasDefaultFlatRepr K (Buffer K)] {m n : Nat} {r : Rank} {shape : Shape r}
    [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    (xs : (CL K)^[n]) (xmap : Layout shape h(n)) (ys : (CL K)^[m])
    (ymap : Layout shape h(m)) :
    (OpenCLType.toHost (tensorDot xs xmap ys ymap) : K) =
      OpenCL.Spec.tensorDot (Ks := Buffer K) (Tensor.toHost (X := K) xs) xmap
        (Tensor.toHost (X := K) ys) ymap :=
  OpenCL.Spec.map_tensorDot (OpenCLType.toHost : CL K → K) (CLRingScalar.toHost_zero (K := K) (n := e))
    (CLRingScalar.toHost_add (K := K) (n := e)) (CLRingScalar.toHost_mul (K := K) (n := e))
    (CLRingScalar.toHost_star (K := K) (n := e)) xs xmap ys ymap _ xmap _ ymap
    (fun _ => atLayout_toHost xs xmap _) (fun _ => atLayout_toHost ys ymap _)

end CLScalar

end NumLean
