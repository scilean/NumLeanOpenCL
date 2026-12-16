# The kernel language on the device: decisions and open items

NumLean has a kernel language (`NumLean/Kernel/`, namespace `NumLean.KernelLang`): kernels are Lean values with a
reference semantics, and a code generator prints them as C for the host or as OpenCL C for a device. A backend
runs them by an instance of `KernelOps`. This library is the OpenCL backend: `KernelOps (CL Float32)` and
`KernelOps (CL Float64)` (`NumLeanOpenCL/Kernel/Run.lean`), here called **the driver**. What a launch does is the
module docstring of `Kernel/Run.lean`; what it trusts is its section "What is trusted". This document holds the
decisions behind the driver, with the alternatives that were rejected, and what is open.

Measurements: `docs/performance/device.md`.

## Every instance is the kernel language

**Decision (2026-11-22): every device instance of the library is NumLean's kernel language, whether or not it
matches the speed of the hand-written kernels.** The instances, for the four scalars:

| interface | where | structure |
|---|---|---|
| `TensorRingOps` | `Kernel/RingInstance.lean` | NumLean's lane kernels for the reals (`deviceRingOps32`, `deviceRingOps64`); `Cx.tensorRingOpsLanes` with fused complex products for the complex scalars (`deviceCxLanes32`, `deviceCxLanes64`) |
| `TensorScatterAddOps` | `Kernel/Scatter.lean` | NumLean's ordered scatter-add, one work item per destination; the complex ones on the real and imaginary parts |
| `TensorType` | `Kernel/Copy.lean` | NumLean's copies and gathers |

The element-wise maps and their reductions are no interface since 2026-12-16 (NumLean d19a3fe3): `Tensor.map`,
`zipWith`, `mapSum`, `mapMax` are one launch by `KernelOps (CL K)` of the kernel that `compile_map` translates.

The reasons: the generated kernels carry NumLean's proofs (each is the value of its specification in every model,
floats included, so the rounding laws are NumLean's theorems at `CL K`), and a gap in speed is a defect of a
kernel of NumLean, to be fixed there for every backend. The hand-written kernels stay as the reference that the
generated ones are measured against (`hand-written.md`).

**One exception, a recorded gap.** Where NumLean's scatter-add has no kernel (two summed axes that the
normalisation cannot merge, overlapping destination strides such as `i + j`), the real instances run the
hand-written scatter-add, which is exact and satisfies the same law. NumLean's fix: a second loop in its scatter
kernel for a second summed axis.

**The laws.** On floats only the rounding laws are promised (`LawfulRoundingTensorRingOps`,
`LawfulRoundingComplexTensorRingOps`): the kernels fuse (`fma`) and add in the order of NumLean's lanes, not in
the order of NumLean's generic loops. The scatter-add and the copies are exact. The maps are exact in the model
of the device scalars, `mapMax` and `mapSum` are the left folds.

**Retired (2026-11-19): the library's own maximum and softmax kernels.** With the kernel maps on the device,
NumLean's own `Tensor.maxEntry`, `logSumExp` and `softmax` run on the device as written. The library's versions
were measured against them first (RTX 5070 Ti, 2026-11-19): equal within noise except `softmax`, where NumLean's
algorithm makes three passes over memory (46 against 52 µs at `10⁶`, 173 against 212 µs at `10⁷`, device time).
The duplicates were removed; the extra passes of `softmax` are a request to NumLean. The proofs that justify the
device maximum stayed (`Spec/OrderedTree.lean`, `Spec/MaxFloat32.lean`, `Spec/MaxFloat64.lean`).

## A launch

* **The plan of a kernel** (`Kernel.devPlan`, `Kernel/Plan.lean`) is a function of the kernel alone: the issues of
  the code generator for a device, the polynomial that bounds its integers, the roles of the arguments, the
  dimensions of the device grid. It is computed once per kernel object.
* **The decision** (`Kernel.deviceWidth`): the generated code runs with 32-bit or 64-bit integers when NumLean's
  analysis proves that width exact for the launch. Otherwise the reference semantics would run on the device
  tensors, correct and many times slower: **the program stops instead**, with the launch and the reason, unless
  `NUMLEAN_ALLOW_SEMANTICS=1` is set. A kernel that calls a primitive with a precondition (`Kernel.hasPre`) has
  no compiled code on the device and takes the same path.
* **Bounds tests** (`Kernel.deviceAllIn`): a launch that NumLean's `Kernel.launchInBounds` accepts runs the code
  without bounds tests (the flag `all_in`, or the entry `kmain_in` of a kernel with shared arrays).
* **Outputs.** An output is stored in place when the launch holds the only reference to its buffer; a shared
  buffer is copied on the device first. A launch into a fresh output (`Kernel.runNew`) allocates and does not fill
  when the caller proved that the launch stores every scalar (`Kernel.runNewCovered`), or when the driver can tell
  it (the work item `0` of every group stores at the position of its group: per-element kernels and the
  reductions over lanes); otherwise it fills the output with zeros first.
* **Complex scalars** are computed on their parts: a device buffer of `n` complex scalars is read as a buffer of
  `2 n` reals on the same `cl_mem`, with no copy (`Kernel/Complex.lean`; trusted, see its docstring).
* **Buffers of integers** (index tables) are host buffers, uploaded per launch, or device buffers
  (`AnyBuf.ofCLInt32Ranged`, `AnyBuf.toDevice`). A buffer carries its range: an `Int32` buffer without a checked
  range makes the launch use 64-bit integers.

## The host cost of a launch

A launch of a hand-written kernel costs about 7.5 µs on the host (RTX 5070 Ti, 2026-11-21). The first generated
launches cost 5 µs more, almost all of it finding what the driver already knows about a kernel. The decisions:

* **The memo of a kernel: by its address, else by its structure** (`memoFor`, `c/numleanopencl_launch.c`).
  NumLean built a fresh `Kernel` object at every launch of some operations, so a memo by address alone never hit;
  the structural key (a hash and a comparison of the object graph) finds them. A constant kernel object is still
  the fast case.
* **The decisions of a launch are kept per kernel and launch numbers** (the grid, sizes, extents, integer
  parameters, ranges and storages of the integer buffers: everything the decision reads). 2.4 µs per launch.
* **A launch in C** (`CLBuffer.kfast`): for the launches whose plan and decision the Lean driver has handed to the
  runtime, the runtime binds the arguments itself, so the host cost of a generated launch is that of a
  hand-written one. It is a second implementation of the binding and is trusted (`Kernel/Run.lean`).
* **The packed text** (`packText`, `Kernel/Plan.lean`): the driver rewrites the header of the printed kernel so
  that integers by value are vectors of 16 and a `real` by value can also be a pending device scalar read on the
  device. It rewrites the header only, never the body.

## Rejected alternatives

* **Working around a fault of a device compiler by rewriting the generated body in the driver.** That would be a
  second code generator. Faults of the generated text are fixed in NumLean's code generator. Example: PoCL 5.0
  miscompiled a kernel with barriers in two regions under one run-time condition (the copies with and without
  bounds tests), giving zeros; NumLean now prints two kernels, `kmain` and `kmain_in`.
* **Tensor maps with elementary functions on the host**, to make them agree with the scalar functions: rejected
  (2026-11-23) in favour of the documented inconsistency (`device-scalars.md`).
* **A tuning table read when a program starts**: rejected, see `tuning.md`.

## Open

The gaps measured on 2026-11-24 (RTX 5070 Ti; `docs/performance/device.md`, the fourth pass), generated against
the hand-written kernels:

| operation | gap | what is open |
|---|---|---|
| complex gemm | `Complex32` `256³`: 1.35x of cuBLAS | one group per `16 x 16` block: too few groups for a tile of `4 x 4` |
| `mapSum`, `mapMax`, `maxEntry`, `logSumExp`, `softmax` (2026-12-16, Iris Xe) | 1300–2900x of the version before, at `10^6` entries | one work item in the order of the law. The maximum has a parallel form with the same bits (a tree that keeps the order of its operands, `Spec/OrderedTree.lean`); the sum needs a rounding law in place of the fold. Both are NumLean's: `KernelOps` gives a backend no choice of the kernel |
| complex axpy, scal, gemv | 1.1–1.4x below `10^6` entries | the host cost of a complex launch (seven arguments against four) |

Other open items:

* **The integer width of index buffers.** NumLean's bound of a load from a buffer of `Int32` is the magnitude of
  the storage range, `2^31`, which does not fit the 32-bit test, so a plain `AnyBuf.ofInt32` buffer makes a launch
  64-bit. The supported form is a buffer with its range (`AnyBuf.ofInt32Ranged`, `AnyBuf.ofCLInt32Ranged`); the
  32-bit statement for the plain buffer is printed as a known failure by the test group `KernelIntBuffers`. The
  fix proposed to NumLean: bound such a load by its signed range.
* **The scatter-add with two summed axes** (above).
* **Correctly rounded elementary functions** shared by the host and the device (`device-scalars.md`).
