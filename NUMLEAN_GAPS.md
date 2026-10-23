# What NumLean lacks or makes awkward

Everything this backend had to work around, each with a suggested NumLean API. The workaround is
local and keeps the logical bodies of the `CLBuffer` operations in terms of NumLean's definitions.

## `Buffer.extract`

**Missing.** NumLean's `Buffer` has `push`, `pop` and `append` (`NumLean/Data/Buffer/Ops.lean`) but
no sub-range operation, so `Array.extract`'s buffer analogue has to be written as a loop over
`Buffer.get`.

**Local workaround.** The logical body of `NumLean.CLBuffer.extract`
(`NumLeanOpenCL/Data/CLBuffer/Copy.lean`) is
`Buffer.ofFn (min stop xs.size - start) fun i => xs.toBuffer.get (start + i) _`, and its law
`toArray_toBuffer_extract` is proved from `Buffer.toArray_ofFn`. The device implementation is one
`clEnqueueCopyBuffer`.

**Suggested API.**

```lean
/-- The elements `start, …, min stop xs.size - 1`: `Array.extract` on buffers. -/
def Buffer.extract (xs : Buffer K) (start stop : Nat) : Buffer K

@[simp] theorem Buffer.size_extract (xs : Buffer K) (s e : Nat) :
    (xs.extract s e).size = min e xs.size - s
theorem Buffer.toArray_extract (xs : Buffer K) (s e : Nat) :
    (xs.extract s e).toArray = xs.toArray.extract s e
```

implemented by a byte copy of `ByteArray.extract (start * n) (min stop size * n)` (no per-element
decoding), with the same logical definition through the representing bytes as `push`/`pop`. With it
the `CLBuffer.extract` body becomes `ofBuffer (xs.toBuffer.extract start stop)` and the law is
`Buffer.toArray_extract`.

## `ToString`, `Repr` and `Inhabited` for `Complex32`

**Missing.** NumLean's `Complex32` (`NumLean/Data/Scalars/Complex32/`) has `BEq`, `Zero`, `One`,
`NatCast` and `OfScientific`, but no `ToString`, `Repr` or `Inhabited` instance, and no `OfNat
Complex32 n` for `n ≥ 2` (only through `NatCast`, when Mathlib's `instOfNat` applies).

**Local workaround.** `CLComplex32` (`NumLeanOpenCL/Data/Scalar/Basic.lean`) defines its own
`ToString` (`"(re, im)"`) and `Repr` (`⟨re, im⟩`) by formatting the two parts of `toHost`, and
`OfNat CLComplex32 n` as `toDevice (Nat.cast n)`. `Inhabited CLComplex32` is the host scalar `0`.
The tests write `getD` instead of `[i]!` on `Array Complex32`, or declare a test-local
`Inhabited Complex32`.

**Suggested API.**

```lean
instance : Inhabited Complex32 := ⟨⟨0, 0⟩⟩
instance : ToString Complex32 := ⟨fun z => s!"({z.re}, {z.im})"⟩
instance : Repr Complex32 where
  reprPrec z _ := "⟨" ++ repr z.re ++ ", " ++ repr z.im ++ "⟩"
```

## `HasDefaultFlatRepr (X × Y) Ks`

**Missing.** NumLean has the generic `HasFlatRepr (X × Y) Ks (nX + nY)` (`Interfaces/HasFlatRepr/Prod.lean`)
and the generic `HasDefaultFlatRepr (Tensor X I) Ks`, but no `HasDefaultFlatRepr (X × Y) Ks`. A
`Tensor (X × Y) I` therefore does not elaborate until a default storage is declared for that pair
type; NumLean's own `Tests/Gather.lean` declares `instance : HasDefaultFlatRepr (Float × Float) (Buffer
Float) where` locally.

**Local workaround.** `Tests/OpenCLTests/TensorNested.lean` declares the two it needs,
`HasDefaultFlatRepr (CL Float32 × CL Float32) (CLBuffer Float32)` and `HasDefaultFlatRepr (Float32 ×
Float32) (Buffer Float32)`. They are not part of the library: a library instance per pair type would
overlap with whatever NumLean decides.

**Suggested API.** A generic instance that takes the storage of the components when both agree:

```lean
instance [HasDefaultFlatRepr X Ks] [HasDefaultFlatRepr Y Ks] : HasDefaultFlatRepr (X × Y) Ks where
```

(`Ks` is an `outParam`, so the two components must resolve to the same storage; the instance is then
the pair of the two defaults). With it, `(CL Float32 × CL Float32)^[n]` and `(Float32 × Float32)^[n]`
need no local declaration.

## A device-resident `LookupMap` table

**Awkward.** `Tensor.LookupMap m n` is its host `table : USizeArray` with no identity a device backend can
key on, so `CLBuffer.copyGather` uploads the table on every call (1 allocation, `m * 8` bytes up, no sync;
about a quarter to a half of the call on the measured sizes, `ai/notes/opencl_backend_plan.md`, Settled
in Phase 4 (c)). Repeated gathers with one map (a permutation applied to many tensors, `Bucketed` source
maps) pay that every time.

**Local workaround.** None needed for correctness; the per-call upload is the contract. A cache keyed
on the array's address would need invalidation rules the backend cannot enforce.

**Suggested API.** A way for `LookupMap` to carry an optional backend-specific payload that the backend
fills on first use, for example a `LookupMap` field `cache : Option Dynamic` or a class
`TableCache Ks` with `prepare : USizeArray → TablePrep` used by `TensorType.copyGather`.

## `View.extract` bypasses `TensorType`

**Awkward.** `Tensor.View.extract` is `implemented_by` `extractImpl`, which calls
`ArrayType.layoutGatherImpl` (`NumLean/Data/ArrayType/Impl/TensorType.lean`): an `ofFnBlocks` of
`ArrayType.uget` reads. That is the right thing for a host `Buffer` (a `USize`-stride loop), but it never
reaches `TensorType`, so a backend with a faster `copySlice` cannot improve it. On `CLBuffer K` it is
`CLScalar.ofFnBlocks`: one allocation for the result and, per element, one `ofElem` (a pending device
scalar: 1 allocation) and one `pushElem` (a device copy). Extracting a view of `k` elements costs `1 + k`
allocations and `k` enqueued copies, with no sync and no host traffic
(`ai/notes/opencl_backend_plan.md`, Settled in Phase 4 (f); asserted in
`Tests/OpenCLTests/TensorTypeCounts.lean`). One `copySlice` would be one launch and one allocation.

**Local workaround.** None: the body is a fixed `implemented_by` in NumLean. Code that needs a slice
on the device uses `InjectiveView.set`/`fill` (which go through `TensorType.copySlice`) or `copySlice`
directly.

**Suggested API.** Route the run-time body of `View.extract` through `TensorType`, either with a new
field

```lean
class TensorType (Ks : Type) ... where
  /-- All elements of the layout `map` on `src`, in row-major order of its source shape. -/
  layoutGather {n m : Nat} {r : Rank} {shape : Shape r}
    (src : Tensor K (Fin n)) (map : Layout shape h(n)) : Tensor K (Fin m)
  toVector_layoutGather ...
```

(with the generic instance using `layoutGatherImpl` and a kernel backend one launch), or by writing
`extract` as `copySlice` of the view into a fresh uninitialised destination of `nJ * nX` elements with
the identity layout, so that every backend's `copySlice` is used.

## `TensorRingOps` has no lawful instance for floating point

**Awkward.** `LawfulTensorRingOps` states exact-arithmetic laws (sums equal the `Finset` sum, `tensorDot` is
sesquilinear, ...). On `Float32`/`Complex32` they are false, and a kernel reduction must use a fixed tree that is
not the sequential left fold of the generic `ArrayType` definition, so the backend has no `Lawful` instance
(`ai/notes/opencl_backend_plan.md`, Phase 5 closing summary). Generic code that needs `[LawfulTensorRingOps]`
cannot be used on `CLBuffer`.

**Local workaround.** The wrappers carry host-image laws (`CLScalar.toHost_tensorSum`, ...) and the tree is
proved equal to the sum over an `AddCommMonoid` (`treeReduce_eq_sum`).

**Suggested API.** A reduction-order parameter in the spec, e.g. a class `ReductionOrder Ks` with a fold-like
`reduce : (Fin n → K) → K` that `tensorSum`/`tensorDot`/`tensorGemv` are specified by, and `Lawful…` stated
for an exact `K` only through `reduce = ∑`.

## The class methods do not elaborate at a concrete storage without binders

**Awkward.** `TensorRingOps.tensorAxpy (Ks := CLBuffer Float32) …` and the other methods, written at a concrete
storage, do not elaborate reliably without the instance binders `[RingOps K] [Star K] …` being in scope; tests
call them through helper functions with class binders (`OpenCLTests.RingInstance.via*`) to force the instance.

**Local workaround.** Call through `[TensorRingOps Ks K]` binders (the `via*` helpers).

**Suggested API.** Make the storage and scalar arguments of the `TensorRingOps` methods explicit-or-named so
that `TensorRingOps.tensorAxpy (Ks := Ks) (K := K)` elaborates, or export one `Ks`-explicit abbreviation per
method.

## `tensorScatterAdd` is layout-based, not `LookupMap`-based

**Awkward.** `TensorScatterAddOps.tensorScatterAdd` takes affine layouts `srcMap`, `dstMap` and the destination
may be non-injective. A scatter-add through an arbitrary index table (`LookupMap`, as `copyGather` has) is
missing, and the backend cannot build a CSR from a table.

**Local workaround.** The CSR by destination is built on the host from the destination layout; a table-based
scatter would need the table API below.

**Suggested API.** `TensorScatterAddOps.tensorScatterAddTable` with a `LookupMap` destination table, specified
by the same ordered fold as `Vector.tensorScatterAdd`.
