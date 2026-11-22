# The generated OpenCL on a device: findings

> **Names (NumLean `24e9661f`, kernel clean-up 2a to 2c).** The text below records the state when it was written
> and keeps the names of then. The public operations of `NumLean.KernelLang.Ops` are now: `axpyD` → `axpy`,
> `scalD` → `scal`, `mulD` → `mul`, `axpySelfD` → `axpySelf`, `sumD`/`dotD` → `sumByLanes`/`dotByLanes`,
> `sumC`/`dotC` → `sumByChunks`/`dotByChunks`, `gemvNewD`/`gemvD` → `gemvNewByLanes`/`gemvByLanes`,
> `gemvNewM`/`gemvM` → `gemvNewByChunks`/`gemvByChunks`, `gerDE`/`gerD`/`gerR` → `gerByEntry`/`gerByRows`/
> `gerGathered`, `gemmNewD`/`gemmD` → `gemmNew`/`gemm`. The reference forms are `…Ref` (`axpyR` → `axpyRef`,
> `sumR` → `sumRef`, `dotR` → `dotRef`, `gemvRows`/`gemvNewR`/`gemvR` → `gemvRowsRef`/`gemvNewRef`/`gemvRef`,
> `gemmNewR`/`gemmR` → `gemmNewRef`/`gemmRef`, …). Deleted: the host chain of the product (`gemmReg`,
> `gemmRegStd`, `gemmNewFast`, `gemmNewLoop`, `gemmPart`, `gemmLoopWorth`, the former `gemmNew`; the device
> product is `gemmRegB`), the contiguous dot reductions (`dotLanes`, `dotPartials`, `dotT`, `sumT`, …) and
> `gemmTile`; `tensorRingOpsOfKernelsW w` is `tensorRingOpsOfKernels w`.

What running NumLean's generated OpenCL (`NumLean/Kernel/Codegen/`) through the driver of this project
(`NumLeanOpenCL/Kernel/`) found: faults of the generated text, and what else in NumLean stands in the way of
running kernels on a device. NumLean is not patched from here; each entry has the kernel, the symptom, and the
fix proposed.

Devices: NVIDIA GeForce RTX 5070 Ti (OpenCL 3.0 CUDA 13.0.100, driver 580.196.07), the device of the tests; and
PoCL 5.0 on the CPU (`NUMLEAN_OPENCL_DEVICE=0`, LLVM 16), as a second OpenCL compiler.

## Second pass (2026-11-21, NumLean `b4fe5204`): the state of the findings, and the new ones

| # | What | State |
|---|---|---|
| F1 | barriers under the `all_in` branch (PoCL) | **fixed in NumLean** (two kernels `kmain`/`kmain_in`); the driver launches `LaunchSig.deviceEntry`. PoCL: see "PoCL, second pass" below |
| N1 | the initial output built element by element | **fixed in NumLean** (`runFlat` is `Kernel.runNew`, `zeros` is one fill) and here (`runNewCL`: one allocation, no fill where the driver can tell that every scalar is stored). Remaining: G3 |
| N2 | a kernel object per launch | fixed for `Layout.gather`, `sliceT`, `placeT` and the complex operations (`X.built`); **open for the real `Ops`** (G1) |
| N3 | launches without a machine integer width | counters, `int[d]`, the integer primitives and `farIndex -5e18` now run generated code (`Kernel.launchWidthAt`; the old assertions run in the suite and pass: `KernelExamples`, `KernelFunctions`, `KernelIntVectors`). A plain `AnyBuf.ofInt32` buffer still gives a 64-bit launch, by design: the supported form is the buffer with its range (`AnyBuf.ofInt32Ranged`, `AnyBuf.ofCLInt32Ranged` here); the old statement is printed as a known failure by `KernelIntBuffers` |
| N4 | no update in place on `real[2]` buffers | **fixed in NumLean** (`Kernel.runInPlaceArr`, `StoreKernelT`) and here (`runInPlaceArrCL`: the one buffer) |
| N5 | modules outside the umbrella | unchanged (`Kernel/Ring/`, `Kernel/Complex/`, `Codegen/`, `Machine/` are built on demand into the checkout) |

**No fault of the generated text was found on the RTX in the second pass either**: 26 test groups (`Kernel*`,
`RingGenerated`), with the complex kernels on `real[2]` buffers, the fresh outputs, the entries `kmain_in` of
every lane kernel and product (every launch of `Ops/` runs without bounds tests), bit for bit against the
interpreter.

New findings, all about the cost of the launches that NumLean's operations make on a device (measured in
`ai/notes/kernel_benchmarks.md`, where each is a request R1–R7 with its numbers):

| # | Where | What | Cost on the RTX |
|---|---|---|---|
| G1 | `Ops.axpyR`, `scalR`, `mulR`, `axpySelfR`, `gerR`, `scalAll`, `scatterR`, `scatterAddR` | launch `(X r).runInPlace`/`.run`, which builds `toKernel` per call, although `X.built r` exists | 2.7 µs per launch (the structural memo of the driver) |
| G2 | `Ops/Axpy.lean` (`axpyInts`), and the other `…Ints` | the normalised axes are computed again for every integer parameter | 0.85 µs per call at rank 1 |
| G3 | `tensorRingOpsOfKernels`, `sumPartialsR`, `dotPartialsR`, `gemvRows`, `gemmNewFast`, `gemmPart` | tensors of zeros built by the caller (`zeros _`, also `zeros 1`, which the compiled `sumPartials` ignores) and launches with `.run … zero` where every entry is stored; `KernelOps` has no launch that tells the backend that the launch stores every location | per tensor of zeros one allocation and one fill launch (3.7 µs on the device and the host cost of a launch) |
| G4 | `gemvRows`, `gerR`, `gemmNewFast`, the complex products | an operand with a contiguous layout is gathered (copied) | an allocation, a launch and a copy per operand |
| G5 | `gemvNewR`, `gemmNewFast` | `alpha` applied by a second launch (`scalAll`) | a launch and a pass over the output |
| G6 | `gemmRegStd` | one work-group shape for every size and scalar | Float64: 202 µs at 64³ against 11; Float32: 2.1x at 256³ |
| G7 | `Cx.tensorRingOps`: `cdotR`, `csumR`, `cgemvK`, `cgemmK` | one work item folds a whole vector (row, entry) | dot: 0.77 s (Complex32) and 2.7 s (Complex64) at 10^7 entries against 0.2–0.4 ms |

A fault of the first runs of this pass, in the test commands and not in the code: the output of `lake test` was
filtered with a pattern that also removed the lines `FAILED …` (which the runtime prints after an unfinished
line), so four failing checks were not seen until the suite was run without a filter. They were statements of
the first pass that the newer NumLean made false, and are updated: `counter` now has a bound and runs
generated code with 32-bit integers (`KernelExamples`); the text of a kernel with shared arrays has two kernels
and 4 barriers, not 3 (`KernelWorkGroups`); `sumPartials`, `dotPartials`, `sumT`, `dotT` are compiled as
launches into fresh outputs, so each makes one allocation (`KernelReduce`, `KernelGemv`: the counters are
asserted with the allocation).

### PoCL, second pass

`NUMLEAN_OPENCL_DEVICE=0 NUMLEAN_TEST_ONLY='Kernel*' lake test` (PoCL 5.0, the CPU): **the 25 groups `Kernel*`
pass**, with the same 1985 bit-for-bit checks as on the RTX: the kernels of `Lib/Reduce*.lean` (zeros and a
wrong value in the first pass: F1), `gemvLanesN8`, the conjugate-gradient solver, the lane reductions through
`tensorRingOpsOfKernels`, the complex kernels on `real[2]` buffers, the fresh outputs. F1 is gone with the two
kernels `kmain`/`kmain_in`. The one line printed is the known failure of `KernelIntBuffers` (a plain
`AnyBuf.ofInt32` buffer gives a 64-bit launch), as on the RTX.

## First pass (2026-11-21, NumLean `ccd6ee49`)

### Summary of the first pass

| # | Where | What | Device | State |
|---|---|---|---|---|
| F1 | `Kernel.lowerSpmd` (the two copies under `all_in`) | a kernel with barriers gives zeros in the bounds-tested copy | PoCL only | open; the RTX is right |
| N1 | `ElemKernel.runFlat`, `zeros` of `Kernel/Ring/TensorRingOps.lean` | the initial output is `Tensor.ofFn fun _ => 0`: one device push per element | any device storage | open; blocks the replacement of the hand-written kernels |
| N2 | `StoreKernel.toKernel`, `ElemKernel.toKernel` at every launch | a fresh `Kernel` object per launch: a cache by object address never hits | driver | worked around in the driver (`memoFor` by structure) |
| N3 | `Machine/Bound.lean` | launches that the old driver ran as generated code now run the semantics, or with 64-bit integers | any | open; their generated code is not tested on a device |
| N4 | `Kernel/Complex/`, `StoreKernel`, `kernel% … -> [outs]` | no store kernel and no update in place on `real[2]` buffers | any | open (for the complex scalars) |
| N5 | NumLean's library target | `NumLean/Kernel/Complex/`, `Kernel/Ring/` are not in the umbrella and had no `.olean` | build | built by `lake` into the read-only checkout's build directory |
| D1, D2 | this driver | an allocation per launch into a buffer of its own; a panic at `Float64` for an output that is not returned | RTX | found by the tests, fixed |

**No fault of the generated text was found on the RTX.** Every launch of generated code in the 23 test groups
`Kernel*` of `Tests/OpenCLTests/` (about 2 000 printed checks: per-element kernels, store kernels, work-group
kernels with shared arrays and barriers, small arrays, integer and `u32` buffers, 32-bit and 64-bit integers,
grids of 1 to 3 device dimensions, both copies of the code under `all_in`) agrees with the interpreter bit for
bit at `Float32` and `Float64`, and no NaN payload differs. The kernels with `exp`, `log`, `sin`, `cos` are
compared within a tolerance (the device's functions are not the host's).

## F1. Barriers under the `all_in` branch (PoCL)

* **Kernel**: `sumLanes 2` (`NumLean/Kernel/Lib/Reduce.lean`), launch of `Tests/OpenCLTests/KernelCodegen.lean`
  (`n = 37`, `P = 12`, 3 groups of 4 work items). Any kernel with a shared array behaves the same.
* **Symptom**: on PoCL the three outputs are `0` with `all_in = 0`; with `all_in = 1` they are right
  (`211, 222, 270`). On the RTX both are right.
* **Text**: `kmain` is

  ```c
  __local T s0[4] __attribute__((aligned(128)));
  for (I z = lid; z < (I)4; z += 4) { s0[z] = (T)0; }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (all_in != 0) {
      … s0[v0] = v2; barrier(CLK_LOCAL_MEM_FENCE); … barrier(…); …   // the copy without tests
  } else {
      … if (((I)0 <= v0) && (v0 < (I)4)) { s0[v0] = v2; } barrier(CLK_LOCAL_MEM_FENCE); … // the copy with tests
  }
  ```

  Experiments (the text changed by hand and launched with `CLBuffer.launchArgs`): the copy with tests **alone**
  (the `if (all_in != 0) { … } else` removed) is right on PoCL; with both copies it is wrong whichever branch it
  is in (the condition negated and the branches swapped: still zeros for the tested copy); removing
  `reqd_work_group_size`, the alignment attribute or the `min` around `get_local_id` changes nothing.
* **Reading**: the text is valid OpenCL C (`all_in` is the same for every work item, so all work items of a group
  meet the same barriers). PoCL 5.0 miscompiles two regions with barriers under one run-time condition. It is a
  portability fault of the *shape* of the text, not of its meaning.
* **Proposed fix in `Codegen/Lower.lean`**: for a kernel with barriers (a shared array) do not put the two copies
  under `Codegen.underFlag` in one function: lower two kernels, `kmain` (tests) and `kmain_in` (no tests), with
  the same arguments, and let the driver choose the name by the flag (`LaunchSig` gets the second name; the
  argument `all_in` can stay for the per-element kernels, where there is no barrier). The driver side is one
  line (`DevPlan.launch` passes the name).
* **Driver**: no workaround (a rewrite of the text in the driver would be a second code generator). The tests
  run on the RTX.

## N1. The initial output of a per-element launch is built element by element

* **Where**: `ElemKernel.runFlat` (`NumLean/Kernel/Run/ElemKernel.lean`) launches `k.toKernel.run … (Tensor.ofFn
  fun _ => 0) …`; `zeros` of `NumLean/Kernel/Ring/TensorRingOps.lean` is `Tensor.ofFn fun _ => 0`; so every
  `ElemKernel.run`, `Layout.gather`, `sliceT`, `gemmBatch.run`, and every method of `tensorRingOpsOfKernels` that
  needs an output or partial sums.
* **Symptom**: on device tensors `Tensor.ofFn` is one device push per element (`ArrayType.ofFn` of this library:
  a function into device scalars cannot be uploaded as a block): measured 8.3 µs per element on the RTX,
  **0.83 s for 100 000 zeros**, against 8 µs for `Tensor.replicate 0` (one allocation, one fill launch) at any
  size (`lake exe kernelBenchmark`, the rows `zeros`). The results are right; the launches are unusable beyond a
  few thousand elements.
* **Proposed fix in NumLean**: `Tensor.replicate 0` in `runFlat` and in `zeros` (one fill), and then the launch
  without initial contents that the plan of the port lists as owed (`Kernel.Covers`: a per-element kernel stores
  every element, so the output can start uninitialised: `CLBuffer.uninit` here, no fill at all).
* **Driver**: nothing to do here: the tensor is built before the driver sees it. The tests of this project keep
  `n ≤ 2000` where they go through `ElemKernel.run`, and use `Kernel.run` with an uploaded `init` elsewhere.

## N2. A kernel object per launch

* **Where**: `StoreKernel.run`/`runInPlace` and `ElemKernel.runFlat` call `KernelOps.run k.toKernel …`. The
  tables of `Lib/` (`axpyN.cached`, `gatherK.cached`, `scatterK.cached`, …) keep the `StoreKernel` or the
  `ElemKernel`; `toKernel` then builds a new `Kernel` at every launch. Only the families that are `Kernel`s
  (`sumLanesN8`, `dotLanesN8`, `gemvLanesN8`, `gemmRegStd`) are the same object at every launch.
* **Symptom**: a driver that keeps its plan (the polynomial of `Kernel.bound`, the source text) by the address of
  the kernel object computes them again at every launch: measured 55 µs per launch of `Ops.axpyR` on the host
  side, against 3 µs for the hand-written `ring_axpy`.
* **Driver (done)**: `memoFor` (`c/numleanopencl_launch.c`) finds a key by its address and else by its
  structure (a hash and a comparison of the whole object graph: constructors, closures by code and captured
  values, arrays, strings, numbers). A launch of `Ops.axpyR` then costs 5 µs more than the hand-written one (the
  walk of the kernel, the arguments by role, the evaluation of the polynomial).
* **Proposed fix in NumLean**: keep the `Kernel` in the tables (`axpyN.cachedKernel r := (axpyN r).toKernel`
  built once, and `StoreKernel.run` of a table entry launching it), or make `toKernel` of a constant a constant
  (`@[csimp]` as for the tables). Then the address is enough and the walk goes away.

## N3. Launches that no longer get a machine integer width

The one analysis (`Kernel.bound`, `Machine/Bound.lean`) bounds magnitudes without signs and has no interval
analysis per launch behind it (the old driver had both). Launches that the old tests assert as generated code:

| Kernel (test) | Old | Now | Why |
|---|---|---|---|
| `spmv`, `p1Mesh` with plain `AnyBuf.ofInt32` buffers (`KernelIntBuffers`) | i32 | **i64** | the magnitude of the `Int32` storage range is `2^31`, and `Bound.width` asks `< 2^31` |
| `shiftMax` (the integer primitive `imaxP`, `KernelFunctions`) | i32 | semantics | the range rule of a primitive is asked without the ranges of its arguments (`f.range fun _ => none`) |
| `ivecOps`, `laplaceExt d`, `coords d` (`int[d]`, `KernelIntVectors`) | i32 | semantics | a small array of integers has no bound (documented in `Bound.lean`) |
| `zooInt` (`KernelCodegen`: `i % 0`, a counter) | n/a | semantics | a counter has no bound |
| `farIndex` with the offset `-5e18` (`KernelExamples`) | i64 | semantics | `j - off` is bounded by the sum of the magnitudes, above `2^63` |
| `spmv` with `Int64` index buffers, not narrowed | semantics | semantics | the storage range does not fit; `AnyBuf.withRange` gives i32 |

The results are right in every case (the semantics runs on the device tensors). The consequences: (1) **the
generated OpenCL of `int[d]` values, of integer primitives and of `zooInt` has not run on a device** (the host C of
the same lowering is checked by NumLean's `HostCheck`); (2) a kernel that reads a plain `Int32` index buffer
computes with 64-bit integers on the device unless the buffer carries a checked range (`AnyBuf.ofInt32In?`).
The old assertions are kept as `runKnownFailures` in `KernelExamples`, `KernelFunctions`, `KernelIntVectors`,
`KernelIntBuffers` (not run by the suite). Proposed in NumLean: bound a load from a buffer of integers by its
signed range (`[-2^31, 2^31 - 1]` fits 32 bits); give the range rule of a primitive the bounds of its arguments;
bounds for `int[d]` component by component.

## N4. Complex scalars as `real[2]`: what is missing for updates in place

`KernelComplex` runs per-element kernels over buffers, parameters and outputs of `real[2]`
(`NumLean/Kernel/Complex/Fn.lean`: `cmuladd`, `cmul`, `cconj`, `cscale`, `cadd`, `csub`) on the device, bit for bit
at both precisions, also through `ElemKernel.runArr` on `Tensor (SmallTensor (CL K) h(2)) (Fin n)`. But:
`StoreKernel.val` is a real, `Kernel.runInPlace` and `OutDecl.buf` take a `Var bufs .real`, and the outputs of
`kernel% … -> [outs]` are reals, where kernel functions cannot be called. So an update in place of a complex
tensor has to be written on the flat buffer of `2 n` reals with the parts written out (`caxpyFlat` in the test),
or as raw IR with a `real[2]` output (`caxpyStore`). The driver itself has no such limit (an output of small
arrays is a buffer of scalars).

## N5. Modules outside NumLean's umbrella

`NumLean/Kernel/Complex/`, `NumLean/Kernel/Ring/TensorRingOps.lean` (and the folders `Codegen/`, `Machine/` that
this driver imports) are not imported by `NumLean.lean`. Those that had no `.olean` in the checkout
(`Kernel/Complex/`) were compiled by `lake build` of this project into `../NumLean-kp-stable/.lake/build`; no
source file there was touched. The native objects of the kernel modules were compiled there too, for linking the
test executable.

## D1, D2. Faults of this driver that the tests found (fixed)

* **D1**: a launch that stores into a buffer of its own (`Kernel.run`, `runAll`) made one allocation: the array
  of output slots, which held the buffer, was still alive during `CLBuffer.launchArgs` (its size was read after
  the launch), so the runtime saw a shared buffer and copied it. Fix: the buffers of a launch are one array that
  is built from values dead after it and passed on (`Prep.launch`, `DevPlan.launch`); `checkLaunch` and the
  instance tests assert 0 allocations.
* **D2**: a launch that returns fewer outputs than the kernel has (`Kernel.run` of a two-output kernel) panicked
  at `Float64` (`buffer element size mismatch`): the empty buffer bound to the missing output was declared with
  the element size of a real. Fix: its own element size.

## PoCL (information)

With `NUMLEAN_OPENCL_DEVICE=0` the groups without lane kernels pass (per-element and store kernels, relations,
`gemmTiled`, `gemmReg`, the launches of `KernelWorkGroups`, `KernelPDE`). The kernels of `Lib/Reduce*.lean` fail
(F1): zeros from `gemvLanesN8` and `tensorSum`, a wrong non-zero value from `sumLanes8` at `n = 700`, NaN in the
conjugate-gradient solver that uses `dotT`. Only the first case was reduced (F1); the others were not
investigated.
