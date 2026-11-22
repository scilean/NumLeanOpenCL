module

public import NumLeanOpenCL.Kernel.Internal.Launch

/-!
# Kernels on OpenCL device tensors: the instances `KernelOps (CL Float32)` and `KernelOps (CL Float64)`

`Kernel.run`, `Kernel.runInPlace`, `Kernel.runAll`, `Kernel.runAllInPlace`, `Kernel.runNew`, `Kernel.runAllNew`
and `Kernel.runInPlaceArr` of the kernel language
(`NumLean/Kernel/Run/Tensor.lean`), and with them `ElemKernel.run`, `StoreKernel.run` and every function built on
them, on tensors of `CL K` (buffers of reals) and of `SmallTensor (CL K) s` (buffers of small arrays), for
`K = Float32` and `K = Float64`.

* **Logically** a launch is the reference of the kernel language (`Kernel.evalTensor`, `Kernel.evalAll`) at the
  scalar `CL K`, so the laws of `KernelOps` hold by `rfl` and every theorem about `Kernel.run` holds for device
  tensors.
* **At run time** it is one launch of the generated code (`Kernel.toOpenCL`): the text is generated once per
  kernel object, precision, integer width and storage of the integer buffers, and built once per text by the
  program cache; the arguments are bound from the roles of `Kernel.launchSig`; the device grid is what
  `LaunchSig` asks for (`DevPlan.launch`); every output is stored into the device buffer of its tensor: one
  launch, no allocation when the launch holds the only reference to that buffer (a shared buffer is copied on
  the device first, and the other holders keep their contents), no sync. An update in place
  (`Kernel.runInPlace`, `OutDecl.buf`, `Kernel.runInPlaceArr` for a buffer of small arrays) reads and stores
  into the one buffer. A launch into a fresh output (`Kernel.runNew`, `Kernel.runAllNew`) is one allocation and
  one launch (`Kernel.runNewCovered`: never initialised, the caller proved that the launch stores every scalar):
  the output is not initialised when the work item `0` of every group stores to it at the position
  of the group and the output has one element per group (`DevPlan.fresh`, `Kernel.coversOut`: every
  per-element kernel, the reductions over lanes), and is filled with zeros by one fill on the device otherwise.
* **The bounds tests** (`Kernel.deviceAllIn`): a launch that NumLean's test `Kernel.launchInBounds` accepts
  runs the code without bounds tests (the flag `all_in`, or the entry `kmain_in` of a kernel with shared
  arrays: `LaunchSig.deviceEntry`).
* **The decision** (`Kernel.deviceWidth`, `Kernel/Plan.lean`): the generated code runs with 32-bit or 64-bit
  integers when `Kernel.launchWidth`, or else `Kernel.launchWidthAt`, proves them exact for the launch; otherwise, or when the code generator
  cannot compile the kernel for a device, the reference itself runs on the device tensors (correct and slow, with
  a message on standard error).
* The proofs of independence and of the update in place are erased arguments: a launch checks nothing.

## What is trusted

**This is the one statement of the trusted base of the driver.** The bodies of `Internal/Launch.lean` are
attached with `@[implemented_by]`, so the following is trusted, not proved: that one launch of the text of
`Kernel.toOpenCL k` on the device, with the arguments bound as `DevPlan.launch` binds them and the integers that
`Kernel.deviceWidth` chose, stores what `Kernel.evalTensor` (`Kernel.evalAll`) computes at the scalar `CL K`.
That rests on

* NumLean's code generator (`NumLean/Kernel/Codegen/`: the lowering and the OpenCL dialect), which states its own
  trusted base in `Codegen/Lower.lean`, the soundness of the integer width (proved:
  `Kernel.Lemmas.storesW_eq_stores_of_deviceWidth`) and of the flag `all_in` (proved:
  `Kernel.Lemmas.guardedLoadsInBounds_of_deviceAllIn`, `storesInBounds_of_deviceAllIn`);
* the caller's proof of `Kernel.runNewCovered` (proved in NumLean, erased): that the launch stores every scalar of
  its fresh output, which is then never filled;
* the test of a fresh output (`DevPlan.fresh`, `Kernel.coversOut`, `Cover.prog` in `Kernel/Plan.lean`: not
  proved): that a kernel in which the analysis finds a store of the work item `0` at the position of the group
  stores every scalar of an output with one element per group, so that the uninitialised memory is never read
  back;
* the memo of the decisions of a launch (`decisionOf`, `Internal/Launch.lean`): `Kernel.deviceWidth` and
  `Kernel.deviceAllIn` are kept per kernel and numbers of the launch (`launchNums`: the grid, the sizes, the
  extents, the `int` parameters, the ranges of the buffers of integers), which is everything they read;
* the binding of the arguments and the device grid (`DevPlan.launch`), the runtime (`CLBuffer.launchArgs`,
  `c/numleanopencl_launch.c`) and the memo of the plan and of the text by kernel object (`memoFor`);
* the packed text (`packText`, `Kernel/Plan.lean`): a rewrite of the header of the text that NumLean prints, in
  which the integers by value are the components of vectors of 16 bound to their names as the first declarations
  of the body, every `real` by value is a value and a pointer (`const T q = q_d ? q_d[0] : q_h`: a pending device
  scalar is read on the device from its one-element buffer, plan rule 2, a host one is its value with a null
  pointer), and, for a launch that stores into the buffer of an input, the output is that input's pointer (not
  proved; a header of another form is launched as printed, and a pending `real` is then read back: one sync);
* the launch on the objects (`CLBuffer.kfast`, `kfastRegister`, `kfastDecide`; `numleanopencl_kfast*` in
  `c/numleanopencl_launch.c`): a second implementation, in C, of the binding of `DevPlan.launch` for the launches
  whose plan (`DevPlan.fast`, `fastDesc`) and decision (made by the driver in Lean for the same numbers of the
  launch) the runtime has, reading the parameters and the inputs as the compiled code represents them (checked at
  every node; anything else is a miss, which runs the driver in Lean);
* the OpenCL compiler and device: `+ - * /`, `sqrt` and `fma` correctly rounded and nothing contracted
  (`FP_CONTRACT OFF`, no relaxed-math option), as for the device scalars `CL K` themselves; the device's `exp`,
  `log`, `sin`, `cos`, `pow` are not the host's, the limitation of the device scalars of this library
  (`ai/notes/opencl_backend_plan.md`, Phase 2 (f));
* the caller's proofs (`Kernel.Independent`, `Kernel.InPlace`): without them the result of a device launch would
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

/-- `Kernel.run` on device tensors: logically the reference, at run time one launch that stores into the buffer
of `init`. -/
@[implemented_by runImpl]
def runCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
    [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat) {m : Nat}
    (init : Tensor KCL (Fin m)) (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims m) :
    Tensor KCL (Fin m) :=
  k.evalTensor params ins gdims init

/-- `Kernel.runInPlace` on device tensors: logically the reference from the contents of the input `j`, at run
time one launch that reads and stores into the buffer of that input. -/
@[implemented_by runInPlaceImpl]
def runInPlaceCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
    [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat)
    (j : Var k.sig.bufs .real) (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims (ins.get j).size)
    (_ : k.InPlace params (Ins.views k.sig.bufs ins) gdims j.idx (ins.get j).size) :
    Tensor KCL (Fin (ins.get j).size) :=
  k.evalTensor params ins gdims (ins.get j).tensor

/-- `Kernel.runAll` on device tensors: logically the reference for every output, at run time one launch that
stores into the buffers of `inits`. -/
@[implemented_by runAllImpl]
def runAllCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
    [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat)
    {ms : List Nat} (inits : Outs KCL ms) (_ : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms) :
    Outs KCL ms :=
  k.evalAll params ins gdims inits

/-- `Kernel.runAllInPlace` on device tensors: logically the reference for every output, at run time one launch
that stores every output as declared: into the buffer of its tensor of `inits`, or into the buffer of an
input. -/
@[implemented_by runAllInPlaceImpl]
def runAllInPlaceCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
    [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat)
    (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits KCL ds)
    (_ : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (_ : k.InPlaceAll params ins gdims ds) : Outs KCL (OutDecl.sizes ins ds) :=
  k.evalAll params ins gdims (OutDecl.outs ins ds inits)

/-- `Kernel.runNew` on device tensors: logically the reference from the tensor of zeros, at run time one
allocation and one launch; the output is filled with zeros first (one fill on the device) only when the driver
cannot tell that the launch stores every scalar (`DevPlan.fresh`). -/
@[implemented_by runNewImpl]
def runNewCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
    [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat) (m : Nat)
    (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims m) : Tensor KCL (Fin m) :=
  k.evalTensor params ins gdims (Tensor.replicate 0)

/-- `Kernel.runNewCovered` on device tensors: logically the reference from the tensor of zeros, at run time one
allocation and one launch, the output never filled: the caller proved that the launch stores every scalar. -/
@[implemented_by runNewCoveredImpl]
def runNewCoveredCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat) (m : Nat)
    (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims m)
    (_ : ∀ d : Fin m, ∃ x : KCL, ((d.val : Int), x) ∈ k.outStores params (Ins.views k.sig.bufs ins) gdims 0) :
    Tensor KCL (Fin m) :=
  k.evalTensor params ins gdims (Tensor.replicate 0)

/-- `Kernel.runAllNew` on device tensors: logically the reference from tensors of zeros, at run time one
allocation per output and one launch (zeros as for `runNewCL`). -/
@[implemented_by runAllNewImpl]
def runAllNewCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
    [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt] [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat) (ms : List Nat)
    (_ : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms) : Outs KCL ms :=
  k.evalAll params ins gdims (Outs.zeros ms)

/-- `Kernel.runInPlaceArr` on device tensors: logically the reference from the flat storage of the input `j` of
small arrays, read as small arrays again; at run time one launch that reads and stores into the buffer of that
input. -/
@[implemented_by runInPlaceArrImpl]
def runInPlaceArrCL {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps KCL] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps KCL Rt]
    [HasDefaultFlatRepr KCL (CLBuffer K)]
    (k : Kernel) (params : Env KCL k.sig.params) (ins : Ins KCL k.sig.bufs) (gdims : List Nat)
    {r : Rank} {s : Shape r} (j : Var k.sig.bufs (.arr s))
    (_ : k.Independent params (Ins.views k.sig.bufs ins) gdims ((ins.get j).size * s.numel))
    (_ : k.InPlaceW params (Ins.views k.sig.bufs ins) gdims s.numel j.idx ((ins.get j).size * s.numel)) :
    Tensor (SmallTensor KCL s) (Fin (ins.get j).size) :=
  Tensor.ofFlat (k.evalTensor params ins gdims (ins.get j).flat)

/-- **Kernels on device tensors of `CL Float32`** (see the module documentation). -/
instance instKernelOpsCLFloat32 : KernelOps CLFloat32 where
  run := runCL (K := Float32)
  run_eq _ _ _ _ _ _ _ := rfl
  runInPlace := runInPlaceCL (K := Float32)
  runInPlace_eq _ _ _ _ _ _ _ := rfl
  runAll := runAllCL (K := Float32)
  runAll_eq _ _ _ _ _ _ _ := rfl
  runAllInPlace := runAllInPlaceCL (K := Float32)
  runAllInPlace_eq _ _ _ _ _ _ _ _ := rfl
  runInPlaceArr k params ins gdims _ _ j h hs := ⟨runInPlaceArrCL (K := Float32) k params ins gdims j h hs, rfl⟩
  runNew k params ins gdims m h := ⟨runNewCL (K := Float32) k params ins gdims m h, rfl⟩
  runNewCovered k params ins gdims m h hc := ⟨runNewCoveredCL (K := Float32) k params ins gdims m h hc, rfl⟩
  runAllNew k params ins gdims ms h := ⟨runAllNewCL (K := Float32) k params ins gdims ms h, rfl⟩

/-- **Kernels on device tensors of `CL Float64`** (see the module documentation). -/
instance instKernelOpsCLFloat64 : KernelOps CLFloat64 where
  run := runCL (K := Float64)
  run_eq _ _ _ _ _ _ _ := rfl
  runInPlace := runInPlaceCL (K := Float64)
  runInPlace_eq _ _ _ _ _ _ _ := rfl
  runAll := runAllCL (K := Float64)
  runAll_eq _ _ _ _ _ _ _ := rfl
  runAllInPlace := runAllInPlaceCL (K := Float64)
  runAllInPlace_eq _ _ _ _ _ _ _ _ := rfl
  runInPlaceArr k params ins gdims _ _ j h hs := ⟨runInPlaceArrCL (K := Float64) k params ins gdims j h hs, rfl⟩
  runNew k params ins gdims m h := ⟨runNewCL (K := Float64) k params ins gdims m h, rfl⟩
  runNewCovered k params ins gdims m h hc := ⟨runNewCoveredCL (K := Float64) k params ins gdims m h hc, rfl⟩
  runAllNew k params ins gdims ms h := ⟨runAllNewCL (K := Float64) k params ins gdims ms h, rfl⟩

end NumLean.KernelLang
