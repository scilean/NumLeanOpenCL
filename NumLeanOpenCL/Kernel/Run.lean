/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Kernel.Internal.Launch

/-!
# Kernels on OpenCL device tensors: the instances `KernelOps (CL Float32)` and `KernelOps (CL Float64)`

The two launches of the kernel language, `KernelOps.launch` and `KernelOps.launchNew`
(`NumLean/Kernel/Run/Launch.lean`), and with them the definitions over them (`Kernel.run`, `Kernel.runInPlace`,
`Kernel.runInPlaceArr`, `Kernel.runAll`, `Kernel.runAllInPlace`, `Kernel.runNew`, `Kernel.runNewCovered`,
`Kernel.runAllNew`), `ElemKernel.run`, `StoreKernel.run` and every function built on them, on tensors of `CL K`
(buffers of reals) and of `SmallTensor (CL K) s` (buffers of small arrays), for `K = Float32` and `K = Float64`.
Two definitions are attached to run-time bodies: `launchCL` and `launchNewCL`.

* **Logically** a launch is the reference of the kernel language (`Kernel.evalAll`) at the scalar `CL K`, so the
  laws of `KernelOps` hold by `rfl` and every theorem about `Kernel.run` holds for device tensors.
* **At run time** it is one launch of the generated code (`Kernel.toOpenCL`): the text is generated once per
  kernel object, precision, integer width and storage of the integer buffers, and built once per text by the
  program cache; the arguments are bound from the roles of `Kernel.launchSig`; the device grid is what
  `LaunchSig` asks for (`DevPlan.launch`); every output is stored into the device buffer of its tensor: one
  launch, no allocation when the launch holds the only reference to that buffer (a shared buffer is copied on
  the device first, and the other holders keep their contents), no sync. An update in place
  (`OutDecl.buf`: `Kernel.runInPlace`; `OutDecl.bufArr` for a buffer of small arrays: `Kernel.runInPlaceArr`)
  reads and stores into the one buffer. A launch into fresh outputs (`KernelOps.launchNew`: `Kernel.runNew`,
  `Kernel.runAllNew`) is one allocation per output and one launch (`covered = true`, as `Kernel.runNewCovered`:
  never initialised, the caller proved `Kernel.Covers`): otherwise an output is not initialised when the
  work item `0` of every group stores to it at the position of the group and the output has one element per
  group (`DevPlan.fresh`, `Kernel.coversOut`: every per-element kernel, the reductions over lanes), and is filled
  with zeros by one fill on the device otherwise.
* **The bounds tests** (`Kernel.deviceAllIn`): a launch that NumLean's test `Kernel.launchInBounds` accepts
  runs the code without bounds tests (the flag `all_in`, or the entry `kmain_in` of a kernel with shared
  arrays: `LaunchSig.deviceEntry`).
* **The decision** (`Kernel.deviceWidth`, `Kernel/Plan.lean`): the generated code runs with 32-bit or 64-bit
  integers when `Kernel.launchWidth`, or else `Kernel.launchWidthAt`, proves them exact for the launch; otherwise, or when the code generator
  cannot compile the kernel for a device, the reference itself runs on the device tensors (correct and slow) through
  NumLean's `runSemantics`: the program stops with the launch and the reason (`slowWhy`) unless
  `NUMLEAN_ALLOW_SEMANTICS=1`; logically `runSemantics` is the reference, so nothing is trusted about it here.
* The proofs of independence and of the update in place are erased arguments: a launch checks nothing.
* **One output** (`[.fresh m]`, `[.buf j]`, `[.bufArr j]`, `launchNew … [m]`: every launch of the definitions of
  one output) takes a path of its own, which tries the launch by the runtime (`CLBuffer.kfast`) first.

## What is trusted

**This is the one statement of the trusted base of the driver.** The bodies of `Internal/Launch.lean`
(`launchImpl`, `launchNewImpl`) are attached with `@[implemented_by]` to `launchCL` and `launchNewCL`, so the
following is trusted, not proved: that one launch of the text of `Kernel.toOpenCL k` on the device, with the
arguments bound as `DevPlan.launch` binds them and the integers that `Kernel.deviceWidth` chose, stores what
`Kernel.evalAll` computes at the scalar `CL K`. That rests on

* NumLean's code generator (`NumLean/Kernel/Codegen/`: the lowering and the OpenCL dialect), which states its own
  trusted base in `Codegen/Lower.lean`, the soundness of the integer width (proved:
  `Kernel.Lemmas.storesW_eq_stores_of_deviceWidth`) and of the flag `all_in` (proved:
  `Kernel.Lemmas.guardedLoadsInBounds_of_deviceAllIn`, `storesInBounds_of_deviceAllIn`);
* the caller's proof of `Kernel.Covers` with `covered = true` (`KernelOps.launchNew`, as `Kernel.runNewCovered`:
  proved in NumLean, erased): that the launch stores every scalar of its fresh outputs, which are then never
  filled;
* the test of a fresh output (`DevPlan.fresh`, `Kernel.coversOut`, `Cover.prog` in `Kernel/Plan.lean`: not
  proved): that a kernel in which the analysis finds a store of the work item `0` at the position of the group
  stores every scalar of an output with one element per group, so that the uninitialised memory is never read
  back;
* the memo of the decisions of a launch (`decisionOf`, `Internal/Launch.lean`): `Kernel.deviceWidth` and
  `Kernel.deviceAllIn` are kept per kernel and numbers of the launch (`launchNums`: the grid, the sizes, the
  extents, the `int` parameters, the ranges and the kinds of storage of the buffers of integers), which is
  everything they read;
* the handles of device buffers of integers (`CLBuffer.devInts32`, …, `Kernel/Buffers.lean`): that a `CLBuffer`
  `b` holds `b.toBuffer`. A buffer of integers is its storage (NumLean's `IntStore`): its elements and length are
  those of the storage, and a device handle has the type `DevInts c` of the integers `c` it holds, so no input
  says it has other elements or another length than what the device reads; a storage that no compiled code reads
  (`HostInts.elems`) runs the semantics (`Ins.devStoresOK`);
* the device's elementary functions (`exp`, `log`, …: OpenCL built-ins) being the host's: **known to be false**.
  The semantics evaluates them with `ROps (CL K)`, the scalar functions, whose logical bodies are the host's C
  library (`Data/Scalar/Float32.lean`), while a generated kernel calls the device's built-ins, which differ in the
  last bit on some arguments. A `native_decide` over a device kernel with an elementary function can prove `False`;
  accepted and documented (`NumLean.scalarFnOnDevice`, `Data/Scalar/Basic.lean`; `docs/design/overview.md`, "Limitations"). **The
  device compiler does not evaluate them when it builds a kernel**: NVIDIA's compiler folded `exp(0.7f)` (and other
  calls on literals) with other bits than the device computes at run time (NumLeanNativeFalse
  `device/device-fn/literals`), so the printer passes an argument that reads no memory through `k_opq` (a `volatile`
  local, `C.Helper.opaque`); trusted: that no device compiler folds through a `volatile` (tested with
  `NUMLEAN_OPENCL_SCALAR_FN=device`, where the semantics is the device's built-in: `Tests/OpenCLTests/Forged.lean`,
  48 calls on literals at both precisions);
* the binding of the arguments and the device grid (`DevPlan.launch`), the runtime (`CLBuffer.launchArgs`,
  `c/numleanopencl_launch.c`) and the memo of the plan and of the text by kernel object (`memoFor`);
* the packed text (`packText`, `Kernel/Plan.lean`): a rewrite of the header of the text that NumLean prints, in
  which the integers by value are the components of vectors of 16 bound to their names as the first declarations
  of the body, every `real` by value is a value and a pointer (`const T q = q_d ? q_d[0] : q_h`: a pending device
  scalar is read on the device from its one-element buffer, design rule 2, a host one is its value with a null
  pointer), and, for a launch that stores into the buffer of an input, the output is that input's pointer (not
  proved; a header of another form is launched as printed, and a pending `real` is then read back: one sync);
* the launch on the objects (`CLBuffer.kfast`, `kfastRegister`, `kfastDecide`; `numleanopencl_kfast*` in
  `c/numleanopencl_launch.c`): a second implementation, in C, of the binding of `DevPlan.launch` for the launches
  whose plan (`DevPlan.fast`, `fastDesc`) and decision (made by the driver in Lean for the same numbers of the
  launch) the runtime has, reading the parameters and the inputs as the compiled code represents them (checked at
  every node; anything else is a miss, which runs the driver in Lean);
* the OpenCL compiler and device: `+ - * /`, `sqrt` and `fma` correctly rounded and nothing contracted
  (`FP_CONTRACT OFF`, no relaxed-math option), as for the device scalars `CL K` themselves (the elementary
  functions: above);
* the caller's proofs (`Kernel.IndependentAll`, `Kernel.InPlaceAll`): without them the result of a device launch would
  depend on the order of the work items.

It is tested, bit for bit against the interpreter on host tensors, by `Tests/OpenCLTests/Kernel*.lean`. The
modules of `NumLeanOpenCL/Kernel/` are audited (`Tests/OpenCLTests/Audit.lean`): the logical definitions and the
instances depend on the three standard axioms only, and every `unsafe` definition is the body of an
`@[implemented_by]` or a helper of one.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

-- Every definition takes the same binders explicitly, in the order of its body (`implemented_by` compares the
-- types).

/-- **`KernelOps.launch` on device tensors**: logically the reference for every output, each starting as declared
(`OutDecl.outs`: its tensor of `inits`, or the storage of an input buffer of reals or of small arrays); at run
time one launch that stores every output into its buffer: the buffer of its tensor of `inits`, or the buffer of
the input (an update in place, which a work item may also read).

Trusted (the module documentation): that this launch stores what `Kernel.evalAll` computes, given the erased
proofs `Kernel.IndependentAll` (the result does not depend on the order of the work items) and `Kernel.InPlaceAll`
(a store into an input buffer never changes what another work item loads from it). -/
@[implemented_by launchImpl]
def launchCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
    [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat)
    (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits KCL ds)
    (_ : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (_ : k.InPlaceAll params ins gdims ds) : Outs KCL (OutDecl.sizes ins ds) :=
  k.evalAll params ins gdims (OutDecl.outs ins ds inits)

/-- **`KernelOps.launchNew` on device tensors**: logically the reference from tensors of zeros; at run time one
allocation per output and one launch. An output is filled with zeros first (one fill on the device) unless
`covered` (the caller proved `Kernel.Covers`) or the driver tells that the launch stores every scalar of it
(`DevPlan.fresh`).

Trusted (the module documentation): that this launch stores what `Kernel.evalAll` computes, given the erased
proofs `Kernel.IndependentAll` and, with `covered`, `Kernel.Covers` (the uninitialised memory of an output is
never read back); without `covered`, the test `DevPlan.fresh`. -/
@[implemented_by launchNewImpl]
def launchNewCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
    [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat) (ms : List Nat)
    (covered : Bool) (_ : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (_ : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms) : Outs KCL ms :=
  k.evalAll params ins gdims (Outs.zeros ms)

/-- **Kernels on device tensors of `CL Float32`** (see the module documentation). -/
instance instKernelOpsCLFloat32 : KernelOps CLFloat32 where
  launch := launchCL (K := Float32)
  launch_eq _ _ _ _ _ _ _ _ := rfl
  launchNew := launchNewCL (K := Float32)
  launchNew_eq _ _ _ _ _ _ _ _ := rfl

/-- **Kernels on device tensors of `CL Float64`** (see the module documentation). -/
instance instKernelOpsCLFloat64 : KernelOps CLFloat64 where
  launch := launchCL (K := Float64)
  launch_eq _ _ _ _ _ _ _ _ := rfl
  launchNew := launchNewCL (K := Float64)
  launchNew_eq _ _ _ _ _ _ _ _ := rfl

end NumLean.KernelLang
