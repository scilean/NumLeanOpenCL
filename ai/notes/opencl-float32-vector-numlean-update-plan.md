# OpenCLFloat32Vector NumLean Interface Plan

## Goals

Bring the OpenCL-backed Float32 vector API in line with the updated NumLean interfaces.

Implementation order:

1. Clean up stale API surface from the old NumLean version.
2. Add a length-indexed `OpenCLFloat32Vector` family.
3. Implement `VectorType` first.
4. Implement `TensorType` next, with a correctness-first reference implementation.
5. Design and implement `TensorRingOps` only after the tensor movement interface is settled.

## Current State

- `OpenCLFloat32Array` is the raw runtime buffer type.
- It stores `data : Array Float32` as the Lean specification model.
- New NumLean interfaces expect storage families of shape `Ks : Nat -> Type`.
- `VectorType` requires exact length tracking through `Vector Float32 n`.
- Existing `ArrayType.lean` and `BLASOps.lean` target old NumLean interfaces and are stale.
- `NumLeanOpenCL/Data/Float32Array.lean` currently exports only `Basic`, so stale modules are not in the active build.

## API Cleanup

- Keep `OpenCLFloat32Array` as the low-level, possibly unindexed runtime buffer.
- Add `OpenCLFloat32Vector n` as the typed public storage family for NumLean interfaces.
- Do not reuse old truncating behavior from BLAS-like raw array functions in typed interfaces.
- Keep unsafe string-kernel entry points on the raw array API.
- Add new files for new interfaces:
  - `VectorType.lean`
  - `TensorType.lean`
  - later `TensorRingOps.lean`
- Eventually delete or rewrite stale files:
  - `ArrayType.lean`
  - `BLASOps.lean`

## VectorType Phase

Define:

```lean
structure OpenCLFloat32Vector (n : Nat) where
  data : OpenCLFloat32Array
  h_size : data.size = n
```

Implementation strategy:

- Use `OpenCLFloat32Array` for runtime storage.
- Use `Vector Float32 n` as the exact Lean specification model.
- Implement `toVector` from `data.toArray` plus `h_size`.
- Implement `fromVector` through `OpenCLFloat32Array.ofArray`.
- Implement `VectorType` operations in terms of `Vector` first.
- Prove laws against the canonical `Vector` behavior.
- Only use OpenCL operations directly when their semantics exactly match the required fixed-length semantics.

Required methods:

- `toVector`
- `fromVector`
- `left_inv`
- `right_inv`
- `emptyWithCapacity`
- `get`
- `set`
- `pop`
- `replicate`
- `swap`
- `push`
- `append`

## Correction: No Vector Round-Trips For Implementations

The initial reference-instance idea is not acceptable for the OpenCL backend: implementing operations by converting `OpenCLFloat32Vector` to `Vector` and back defeats the purpose of having a GPU-resident type.

`toVector` is only the NumLean specification projection used in laws. Interface methods must operate on `OpenCLFloat32Array` storage directly and rely on extern runtime implementations for GPU work.

For `VectorType`, this means methods call raw OpenCL-backed primitives such as:

- `OpenCLFloat32Array.set`
- `OpenCLFloat32Array.pop`
- `OpenCLFloat32Array.replicate`
- `OpenCLFloat32Array.swapAt`
- `OpenCLFloat32Array.push`
- `OpenCLFloat32Array.append`

The Lean fallback definitions describe the specification, while the C externs perform device-buffer operations.

## TensorType Phase

Target:

```lean
instance : TensorType OpenCLFloat32Vector where
  ...
```

Required methods:

- `copySlice`
- `copySliceSelf`
- `swapSliceSelf`

Do not implement `TensorType` by converting through `Vector`.

First real implementation must define GPU/runtime primitives for:

- `copySlice`
- `copySliceSelf`
- `swapSliceSelf`

The Lean definitions should remain specification models, but the exported interface methods must call OpenCL-backed raw-array/tensor-layout operations.

## Tensor Runtime Design

After the lawful `TensorType` instance exists, evaluate optimized OpenCL kernels for:

- `copySlice`
- `copySliceSelf`
- `swapSliceSelf`

Open questions:

- How much of arbitrary `Layout shape h(n)` can be compiled to OpenCL efficiently?
- Should optimized kernels be limited to contiguous or strided layouts?
- Should unsupported layouts fall back to the lawful Vector reference implementation?
- Should layout codegen reuse `KernelExpr` or have a dedicated tensor-layout codegen path?

## TensorRingOps Phase

Target:

```lean
instance : TensorRingOps OpenCLFloat32Vector Float32 where
  ...
```

Required methods:

- `tensorSum`
- `tensorAxpy`
- `tensorAxpySelf`
- `tensorScal`
- `tensorDot`
- `tensorMul`
- `tensorGemv`
- `tensorGer`
- `tensorGemm`

Recommended order:

1. Implement lawful reference operations via `Vector` semantics.
2. Add optimized OpenCL implementations incrementally.
3. Prioritize `tensorScal`, `tensorAxpy`, `tensorDot`, `tensorSum`, then matrix operations.

Reasoning:

- Existing raw array BLAS-like functions use unindexed/truncating semantics.
- `TensorRingOps` is layout-aware and proof-sensitive.
- Correctness and clean interface boundaries should come before optimization.

## Verification

- Build after each phase with `lake build`.
- Add Lean-level examples or tests for `VectorType` laws and basic operations.
- Run `lake test` after each completed interface phase.
