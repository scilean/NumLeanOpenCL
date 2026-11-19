# What NumLean lacks or makes awkward

Everything this backend had to work around, each with a suggested NumLean API. The workaround is
local and keeps the logical bodies of the `CLBuffer` operations in terms of NumLean's definitions.

Checked against NumLean `132b211` (plan note, Phase 10). Closed by NumLean since `v4.35.0` and removed here: `Buffer.extract`
(O1), `ToString`/`Repr` of `Complex32` (O2), the generic `HasDefaultFlatRepr (X × Y) Ks` (O3), the class methods at a
concrete storage (they elaborate now, e.g. `TensorRingOps.tensorAxpy (Ks := CLBuffer Float32) …`), the element-wise `map`
hook (O9: `TensorKernelOps`/`ComplexTensorKernelOps`, implemented here as kernels printed from the `KernelExpr`), the zero
fill of `matVecMul`/`matMul` (O11: `tensorGemvNew`/`tensorGemmNew`), `Tensor.head` and `Tensor.asView` (O12a/b), and the
operators' exclusivity contract and the pure evaluation of tensor expressions (documented in NumLean's `Tensor.instAdd`, …
and `ArrayType` docstrings).

## `Tensor.softmax` makes three passes over memory

**Awkward.** NumLean's `softmax` (`NumLean/Algorithms/LogSumExp.lean`) is `m := maxEntry x; e := x.map (exp (· - m));
s := e.mapSum id; e.map (· / s)`: `exp` once per entry, which is what a host wants, but three reads and two writes of
the vector after the maximum. On the device (the kernel maps, `Data/Kernel/Map.lean`) that is 6 launches and about `6n`
elements of traffic, where a two-pass form `s := x.mapSum (exp (· - m)); x.map (exp (· - m) / s)` is 5 launches and
`4n`: the GPU recomputes `exp` much more cheaply than it reads memory. Measured on the RTX 5070 Ti (device time,
`openclBenchmark --family`, 2026-11-19): 212 µs against 173 µs for the former backend kernel `CLTensor.softmax` (the
two-pass form) at `10^7`, 52 against 46 µs at `10^6`; `maxEntry` and `logSumExp` are equal.

**Local workaround.** None (owner, Phase 10 Q3: the backend's own `CLTensor` softmax family was retired, NumLean's
functions are used). Code that needs the fastest device softmax writes the two-pass form with `mapSum` and `map`.

**Suggested API.** Either the two-pass form in NumLean (one extra `exp` per entry on the host), or a choice the storage
makes: a `TensorKernelOps` method or a flag (`recomputeIsCheap : Bool`) that `softmax` reads to pick the form. The
results differ only in rounding (the two forms divide the same rounded `exp` values; the sum is formed from the
same terms), so the specification `getElem_softmax` is unchanged.


## A device-resident `LookupMap` table

**Awkward.** `Tensor.LookupMap m n` is its host `table : Buffer UInt64` with no identity a device backend can
key on, so `CLBuffer.copyGather` uploads the table on every call (1 allocation, `m * 8` bytes up, no sync;
about a quarter to a half of the call on the measured sizes, `ai/notes/opencl_backend_plan.md`, Settled
in Phase 4 (c)). Repeated gathers with one map (a permutation applied to many tensors, `Bucketed` source
maps) pay that every time. Through the normal API (`Tensor.gather x map`, Phase 6 (b)) a gather of `m`
elements is 1 launch, 2 allocations and `8m` bytes up per call (8000 bytes for `m = 1000`).

**Local workaround.** None needed for correctness; the per-call upload is the contract. A cache keyed
on the array's address would need invalidation rules the backend cannot enforce. **Done here as a backend type:**
`CLLookupMap m n` (`Data/CLTensor/Lookup.lean`), logically a `LookupMap`, uploaded once with `CLLookupMap.ofHost`;
`CLTensor.gather` uses it without uploading. NumLean's own `Tensor.gather` still takes a host `LookupMap`.

**Suggested API.** A way for `LookupMap` to carry an optional backend-specific payload that the backend
fills on first use, for example a `LookupMap` field `cache : Option Dynamic` or a class
`TableCache Ks` with `prepare : Buffer UInt64 → TablePrep` used by `TensorType.copyGather`.

## `View.extract` bypasses `TensorType`

**Awkward.** `Tensor.View.extract` (`NumLean/Tensor/View.lean`) is `implemented_by` `extractImpl`, which calls
`ArrayType.layoutGatherImpl` (`NumLean/Interface/Host/Internal/StridedTensorType.lean`), so it never reaches `TensorType` and a
backend with a faster `copySlice` cannot improve it. A contiguous layout is one `ArrayType.copyRange` into `replicate`
of its first element: on `CLBuffer K` 2 launches and 2 allocations where one `copySlice` would be 1 launch and 1
allocation. Any other layout is `gatherStrided`: `emptyWithCapacity` and, per element, one `uget` (`ofElem`, a pending
device scalar: 1 allocation) and one `push` (a device copy). Extracting a view of `k` elements costs `1 + k` allocations
and `k` enqueued copies, with no sync and no host traffic (asserted in `Tests/OpenCLTests/TensorTypeCounts.lean`). It
shows up as soon as a slice feeds the algebra: `inner (CL Float32) (A[2, :]&).toView.extract y` on an 8-element row is
4 launches and 4 allocations (`Tests/OpenCLTests/EndToEndMatrix.lean`).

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

## `TensorRingOps` has no exact lawful instance for floating point

**Awkward.** `LawfulTensorRingOps` states exact-arithmetic laws (sums equal the `Finset` sum, `tensorDot` is
sesquilinear, ...). On `Float32`/`Complex32` they are false, and a kernel reduction must use a fixed tree that is
not the sequential left fold of the generic `ArrayType` definition, so the backend has no `Lawful` instance
(`ai/notes/opencl_backend_plan.md`, Phase 5 closing summary). Generic code that needs `[LawfulTensorRingOps]`
cannot be used on `CLBuffer`.

**Local workaround.** The reductions' logical bodies are admissible values (Phase 8), and the tree specification is
proved equal to the sum over an `AddCommMonoid` (`treeReduce_eq_sum`).

**NumLean side.** `LawfulRoundingTensorRingOps` and `LawfulRoundingComplexTensorRingOps`
(`NumLean/Rounding/Interface.lean`, `ComplexInterface.lean`) state a-priori bounds valid for every summation order. **Done here:** the backend has
both instances (`Data/Ring/Rounding.lean`), with the reductions' logical bodies as admissible values (any order;
`Data/Ring/Admissible.lean`). Generic code stated with rounding bounds runs on `CLBuffer`.

**Suggested API (later).** A NumLean class stating that a reduction's result is *some* reassociation of its terms
(every permutation and parenthesization, zero padding allowed), with a generic proof that it implies the rounding
classes. Backends would prove only membership in that set; the device's `CLRoundingSpec.Lawful` would become it.

## `tensorScatterAdd` is layout-based, not `LookupMap`-based

**Awkward.** `TensorScatterAddOps.tensorScatterAdd` takes affine layouts `srcMap`, `dstMap` and the destination
may be non-injective. A scatter-add through an arbitrary index table (`LookupMap`, as `copyGather` has) is
missing, and the backend cannot build a CSR from a table.

**Local workaround.** The CSR by destination is built on the host from the destination layout (a non-injective
destination costs 1 launch, 3 allocations and `8·(2·ndest + 1 + N)` bytes up per call, also through
`Tensor.scatterAdd`/`Tensor.View.scatterAdd`, Phase 6 (b)); a table-based scatter would need the table API below.

**Suggested API.** `TensorScatterAddOps.tensorScatterAddTable` with a `LookupMap` destination table, specified
by the same ordered fold as `Vector.tensorScatterAdd`. **Done here as a backend function:** `CLTensor.scatterAdd dst
map src` with a `CLLookupMap` (its CSR by destination is built once by `ofHost`).

## Definitions that read a device scalar on the host

A device scalar is *pending* after a device command and reading it (`toHost`, a comparison, `isNaN`, ...) is a
blocking sync (`ai/notes/opencl_backend_plan.md`, Phase 2 closing summary). The operations of `ROps` are
device operations, except those whose result type is not the scalar. These are the definitions that put such a
read on the path of ordinary tensor code:

* **`ROps.cellIndex : R → (n : Nat) → Fin (n + 1)`** and **`ROps.floorInt : R → Int`**
  (`NumLean/Scalar/ROps.lean`) return a `Nat`/`Int`, so a pending argument syncs.
  `Tensor.linearInterp f s` (`NumLean/Algorithms/LinearInterp.lean`) is `let k := ROps.cellIndex s n; f[k] +
  (s - floor s) * (f[clamp (k + 1)] - f[k])`: on `(CL Float32)^[100]` it is 3 launches and no sync when `s` is a host
  scalar, and 5 launches, 3 allocations, **1 sync, 1 scalar transfer** when `s` is pending (the result of a
  reduction, say), because the index must reach the host before `f[k]` can be addressed.
* **Comparisons and predicates.** `instDecidableLE`/`instDecidableLT` (`ROps.instLE`/`instLT`, `@[macro_inline]`),
  the `Decidable (ROps.IsFinite x)` instance and `ROps.isNaN`/`isFinite`/`isInf : R → Bool`. Any `if a < b then
  … else …`, `decide (a ≤ b)` or `a == b` on pending scalars is one sync per evaluation (measured:
  `if p < 1 then …` with a pending `p` is 1 sync, 1 scalar transfer, 4 bytes down, 0 launches). Generic numerical
  code is full of them (clamping, sign tests, convergence tests), and each costs a round trip.
* **`Tensor.maxEntry`, `Tensor.sumExpSub`, `logSumExp`, `softmax`.** These do *not* sync: they are kernel maps, and
  the shift `m` stays a pending scalar passed to the kernel as a parameter (plan rule 2).
* **Index and `Nat`/`Float` parameters.** `x[i]`, `Tensor.get` and `Tensor.ofFn` take a `Fin n` (or a function on
  `Fin n`), integer powers (`npow`, `NatPow`) take a host `Nat` exponent, and the literals and casts take host
  values. A
  data-dependent index (a pending scalar used as `k`) has no device form, which is the same problem as
  `cellIndex`.

**Local workaround.** None: the bodies are NumLean's. Code that must stay on the device avoids these (the
power-iteration example uses only `matVecMul`, `inner`, `rnorm`, `⁻¹` and `•`: 0 syncs between reports).

**Suggested API.** Branch-free scalar operations in `ROps`, exact like `max`/`min`
(`LawfulRoundingROps.max_exact` style laws), so that the usual idioms have a device formulation:

```lean
class ROps (R : Type u) ... where
  ...
  /-- `if a < b then x else y`, without leaving the scalar type (C `select`/`a < b ? x : y`). NaN in `a` or `b`
  selects `y`, like the `Decidable` instance. -/
  selectLT : R → R → R → R → R
  /-- `max lo (min hi x)`; NaN passes through. -/
  clamp : R → R → R → R
  /-- The clamped floor of `s` as a scalar in `[0, n]` (`cellIndex` without the `Fin`). -/
  cellScalar : R → (n : Nat) → R
  /-- `1` if `x` is NaN (resp. non-finite), else `0`: the masks behind `isNaN`/`isFinite`. -/
  nanMask : R → R
  finiteMask : R → R

/-- Read `f[k]` for a scalar index `k`, clamped to the range: a gather of one element on the device (`TensorType`). -/
def Tensor.getAtScalar (f : Tensor R (Fin (n + 1))) (k : R) : R
```

with `Tensor.linearInterp` rewritten on `cellScalar`, `getAtScalar` and `selectLT`, which has no sync on any
backend (its law `toReal (cellScalar s n) = max 0 (min ⌊toReal s⌋ n)` is `cellIndex_exact`). Alternatively (or
besides) binders that take the scalar in either form, `class ScalarArg (R) (A : Type)` with the host and the
pending case, so that a definition can state which of its parameters it reads on the host.

## Findings of the Phase 6 end-to-end tests, example and benchmarks

Smaller points, each with a local workaround or none needed (details in `ai/notes/opencl_backend_plan.md`,
Settled in Phase 6 (a)–(e)):

* **`inner K x y` takes the scalar type explicitly** (`inner (CL Float32) x y`, `inner Float32 x y`), by NumLean's
  design; nothing to fix, but it is the one place where the end-to-end code names the device scalar type.
* **`Tensor.View.scatterAdd` takes both views over the same index type `J`**, so a scatter into a broadcast
  destination needs `Tensor.mkView` with an explicit layout and an explicit `(J := …)`; there is no row-sum or
  `scatterAddReduce` helper. Suggested: `View.scatterAdd (src : View K J (Fin n)) (dst : View K J' (Fin m))` with
  `J'` any index type related by a `Layout`, or the helpers `Tensor.sumAxis`/`scatterAddAxis` built on it.
* **The host `Float32` paths are naive, which makes host references slow and inexact for large `n`.** NumLean's
  `inner Float32 x y` is a sequential left fold in `Float32`: at `n = 10^7` its result differs from the pairwise
  tree sum of the device by 0.95% (`Benchmarks/OpenCLBenchmark.lean`, dot checksums), and the host
  `Tensor.matMul` runs at about 0.3 GFLOP/s (1024³ in 6.5–7.4 s, 2048³ in 50–68 s), 440–580× slower than the GPU
  kernel. Suggested: a pairwise or blocked reduction in the `Buffer Float32`/`Buffer Float` instance of
  `TensorRingOps.tensorSum`/`tensorDot`, and a blocked (or native) GEMM there, behind the same `TensorRingOps`
  interface; the rounding bounds of `NumLean/Rounding/Tensor.lean` hold for any summation tree, so the lawful
  statements need not change.
