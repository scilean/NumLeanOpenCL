module

public import NumLeanOpenCL.Data.Ring.Reduce
public import NumLeanOpenCL.Spec.MaxFloat64

/-!
# `CLTensor.maxEntry`: the max of a device vector as a two-stage tree reduction

`CLTensor.maxEntry x` on `x : (CL Float64)^[n + 1]` runs the kernels of `opencl/rops.cl`
(`c/numleanopencl_rops.c`). Its logical body is the order-preserving tree of
`NumLeanOpenCL/Spec/OrderedTree.lean`, `OpenCL.Spec.tensorMaxWith ROps.max negInf` at the identity layout:
`L = 256` lanes per group and `G = 64` groups, each lane folding a contiguous chunk of `⌈N / (L·G)⌉`
entries from `-∞` in increasing index, then the adjacent-pair trees over the lanes of a group and over
the groups. The kernels evaluate the same kind of tree with a group count `G` chosen from `N` (64 to 16384,
about 16 entries per lane: shorter chunks read faster), `OpenCL.Spec.maxTreeAt`, which equals the logical body
bit for bit for every `G` (`OpenCL.Spec.CLFloat64.maxTreeAt_eq_maxTree`), and for every work-group size.

Because `ROps.max` on `Float64` is a selection that is associative with the identity `-∞`
(`OpenCL.Spec.Float64.rmax_assoc`, `rmax_negInf_left/right`), the tree **equals** NumLean's sequential
`Tensor.maxEntry`, bit for bit (`maxEntry_eq`, `toHost_maxEntry`): the last NaN, else the first
occurrence of the maximum (a zero maximum keeps the sign of its first occurrence).

The result is a **pending** device scalar (plan rule 2): 2 launches (stage 1 over `G` work-groups, stage
2 in one), 2 allocations (the `G` partials, released after the enqueue, and the one-element result), 0
syncs, 0 bytes up. NumLean's generic `Tensor.maxEntry` on the same device vector is the per-element path
(`n` launches and allocations); until NumLean has a `tensorMax` hook (`NUMLEAN_GAPS.md`), GPU code calls
`CLTensor.maxEntry`.

The launcher `maxEntryRaw` keeps `CLFloat64` (no `OpenCLType` binder, as the other `…Raw` externs);
its unsafe Lean body is `default`, from a borrowed `[Inhabited CLFloat64]` that the C side ignores.
-/

public section

namespace NumLean

namespace CLTensor.F64

open Tensor

section Raw

-- The `…Raw` extern keeps `CLFloat64`: an `OpenCLType` binder would become an extern argument.

/-- The launcher behind `maxEntry` (`c/numleanopencl_rops.c`, kernels `rmax_stage1` and `rmax_stage2`):
the order-preserving max tree over `xs[off + Σ idx·stride]` for the row-major multi-indices `idx` below
`extents`, as a pending device scalar. `xs` is borrowed. The C side checks that the layout stays in
bounds. Only `maxEntryImpl` calls it; its body is never used. -/
@[extern "numleanopencl_rops_max"]
unsafe def maxEntryRaw {e : @& Nat} [_inst : @& ByteRepr Float64 e] [NeZero e]
    [_dflt : @& Inhabited CLFloat64] (_xs : @& CLBuffer Float64) (_extents : @& Array USize)
    (_off : USize) (_strides : @& Array USize) : CLFloat64 :=
  default

end Raw

/-- Run-time body of `maxEntry`: the descriptor of the identity layout and one call of `maxEntryRaw`. -/
@[inline] unsafe def maxEntryImpl {n : Nat} (x : (CL Float64)^[n + 1]) : CL Float64 :=
  maxEntryRaw x.data (CLScalar.layoutExtents h(n + 1)) (CLScalar.layoutOffset (Layout.id h(n + 1)))
    (CLScalar.layoutStrides (Layout.id h(n + 1)))

/-- The maximum of the entries of a nonempty device vector under `ROps.max` (NaN-propagating): logically
the order-preserving tree `OpenCL.Spec.tensorMaxWith ROps.max negInf` at `Ks := CLBuffer Float64`, which
equals `Tensor.maxEntry` (`maxEntry_eq`); at run time two kernel launches and a pending device scalar
(no sync). -/
@[expose, implemented_by maxEntryImpl]
def maxEntry {n : Nat} (x : (CL Float64)^[n + 1]) : CL Float64 :=
  OpenCL.Spec.tensorMaxWith ROps.max OpenCL.Spec.CLFloat64.negInf x (Layout.id h(n + 1))

/-! ### The logical body -/

theorem maxEntry_def {n : Nat} (x : (CL Float64)^[n + 1]) :
    maxEntry x = OpenCL.Spec.tensorMaxWith ROps.max OpenCL.Spec.CLFloat64.negInf x (Layout.id h(n + 1)) :=
  rfl

/-- **The device max is NumLean's `Tensor.maxEntry`**, exactly: the tree and the sequential fold agree
because `ROps.max` is associative with the identity `-∞`. -/
theorem maxEntry_eq {n : Nat} (x : (CL Float64)^[n + 1]) : maxEntry x = Tensor.maxEntry x :=
  OpenCL.Spec.tensorMax_eq_maxEntry_cl64 x

/-- The host value of the device max is NumLean's `Tensor.maxEntry` of the host data. -/
theorem toHost_maxEntry {n : Nat} (x : (CL Float64)^[n + 1]) :
    OpenCLType.toHost (maxEntry x) = Tensor.maxEntry (Tensor.toHost (X := Float64) x) := by
  rw [maxEntry_def, ← OpenCL.Spec.tensorMax_eq_maxEntry64]
  exact OpenCL.Spec.map_tensorMaxWith (OpenCLType.toHost : CL Float64 → Float64)
    OpenCL.Spec.CLFloat64.negInf_toHost OpenCL.Spec.CLFloat64.rmax_toHost x _ _ _
    fun _ => (CLScalar.atLayout_toHost x _ _)

end CLTensor.F64

end NumLean
