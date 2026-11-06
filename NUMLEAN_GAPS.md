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

## `ToString` and `Repr` for `Complex32`

**Missing.** NumLean's `Complex32` (`NumLean/Data/Scalars/Complex32/`) has `BEq`, `Zero`, `One`,
`Inhabited`, `NatCast` and `OfScientific`, but no `ToString` or `Repr` instance, and no `OfNat
Complex32 n` for `n ≥ 2` (only through `NatCast`, when Mathlib's `instOfNat` applies).

**Local workaround.** `CLComplex32` (`NumLeanOpenCL/Data/Scalar/Basic.lean`) defines its own
`ToString` (`"(re, im)"`) and `Repr` (`⟨re, im⟩`) by formatting the two parts of `toHost`, and
`OfNat CLComplex32 n` as `toDevice (Nat.cast n)`.

**Suggested API.**

```lean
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

**Awkward.** `Tensor.View.extract` is `implemented_by` `extractImpl`, which calls
`ArrayType.layoutGatherImpl` (`NumLean/Data/ArrayType/StridedTensorType.lean`), so it never reaches `TensorType` and a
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

**Local workaround.** The wrappers carry host-image laws (`CLScalar.toHost_tensorSum`, ...) and the tree is
proved equal to the sum over an `AddCommMonoid` (`treeReduce_eq_sum`).

**NumLean side.** `LawfulRoundingTensorRingOps` and `LawfulRoundingComplexTensorRingOps`
(`NumLean/Interfaces/Rounding/`) state a-priori bounds valid for every summation order. **Done here:** the backend has
both instances (`Data/Ring/Rounding.lean`), with the reductions' logical bodies as admissible values (any order;
`Data/Ring/Admissible.lean`). Generic code stated with rounding bounds runs on `CLBuffer`.

**Suggested API (later).** A NumLean class stating that a reduction's result is *some* reassociation of its terms
(every permutation and parenthesization, zero padding allowed), with a generic proof that it implies the rounding
classes. Backends would prove only membership in that set; the device's `CLRoundingSpec.Lawful` would become it.

## The class methods do not elaborate at a concrete storage without binders

**Awkward.** `TensorRingOps.tensorAxpy (Ks := CLBuffer Float32) …` and the other methods, written at a concrete
storage, do not elaborate reliably without the instance binders `[RingOps K] [Star K] …` being in scope; tests
call them through helper functions with class binders (`OpenCLTests.RingInstance.via*`) to force the instance.

**Local workaround.** Call through `[TensorRingOps Ks K]` binders (the `via*` helpers). The normal API
(`x + y`, `Axpy.axpy`, `Tensor.matVecMul`, ...) elaborates on `(CL Float32)^[…]` without them, and the
Phase 6 end-to-end tests use nothing else; the helpers are only needed to test the class methods directly.

**Suggested API.** Make the storage and scalar arguments of the `TensorRingOps` methods explicit-or-named so
that `TensorRingOps.tensorAxpy (Ks := Ks) (K := K)` elaborates, or export one `Ks`-explicit abbreviation per
method.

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

## A vectorized element-wise `map` hook

**Missing.** NumLean has no tensor-level `map`: element-wise functions are written with `Tensor.ofFn fun i =>
f x[i]` (or a `Fin.foldl` over `x[i]`), which is the generic per-element path of `ArrayType`. On a host `Buffer`
that is a tight loop; on `CLBuffer K` every `x[i]` is a device-side copy (`ofElem`: an allocation), every scalar
operation is a one-work-item kernel, and `Tensor.ofFn` pushes the results one by one. Measured on
`(CL Float32)^[1000]` data uploaded with `Tensor.ofHost`, with `OpenCL.withCounters` around one call (a throwaway
probe on 2026-10-23, not kept in the repository; no sync, no host traffic, but this many commands and buffers):

| NumLean definition | launches | allocations |
|---|---|---|
| `Tensor.maxEntry x` (`NumLean/Data/Tensor/MaxEntry.lean`, a `Fin.foldl` of `ROps.max`) | 999 | 1000 |
| `Tensor.logSumExp x` (`NumLean/Algorithms/LogSumExp.lean`: `maxEntry`, then `sumExpSub` = `Fin.foldl` of `s + exp (x[i] - m)`) | 4001 | 2000 |
| `Tensor.softmax x` (`maxEntry`, `sumExpSub`, then `Tensor.ofFn fun i => exp (x[i] - m) / s`) | 6999 | 3001 |

Each is `O(n)` launches where one or two kernels would do. The same holds for every user function of the form
`Tensor.ofFn fun i => f x[i]`. The README lists `ofFn` as a per-element path to avoid, but NumLean offers no
vectorized alternative, so `exp`, `abs`, `max`, `sqrt` over a tensor have none.

**Local workaround.** The logical bodies stay NumLean's. The backend ships the three measured above as kernels:
`CLTensor.maxEntry` (2 launches, equal to `Tensor.maxEntry` bit for bit), `CLTensor.logSumExp` (6 launches) and
`CLTensor.softmax` (5 launches), on `(CL Float32)^[n + 1]` (`NumLeanOpenCL/Data/CLTensor/`). GPU code calls these. The hook
below is still needed for NumLean's own `Tensor.maxEntry`, `Tensor.logSumExp` and `Tensor.softmax` to route to them, and
for every other `Tensor.ofFn fun i => f x[i]`, which has no kernel. Otherwise applications build the host tensor and upload
it, or use the operations that are kernels (`+`, `•`, `Axpy.axpy`, `inner`, GEMV/GEMM, `mul`).

**Suggested API.** A storage-level class with op codes, routed like `TensorType`, so that a backend implements
it as one kernel and a generic instance as a loop:

```lean
/-- The unary and binary scalar functions with a kernel: `ROps` (exp, log, sqrt, abs, sin, cos, floor, ...). -/
inductive ElemUnop | neg | abs | sqrt | exp | log | sin | cos | floor | ceil | round | inv
inductive ElemBinop | add | sub | mul | div | max | min | pow | atan2

def ElemUnop.eval {R} [ROps R] : ElemUnop → R → R        -- the scalar function of the op code
def ElemBinop.eval {R} [ROps R] : ElemBinop → R → R → R

/-- No laws, like `TensorRingOps`: `ys[ymap i] := op xs[xmap i]` for every index of the shape. -/
class TensorMapOps (Ks : Type) {K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [ROps K] where
  tensorMap {n m : Nat} {r : Rank} {shape : Shape r} (op : ElemUnop)
    (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (h : ymap.Injective) : Tensor K (Fin m)
  tensorMap₂ {n n' m : Nat} {r : Rank} {shape : Shape r} (op : ElemBinop)
    (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) (zs : Tensor K (Fin n')) (zmap : Layout shape h(n'))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (h : ymap.Injective) : Tensor K (Fin m)

class LawfulTensorMapOps ... : Prop where   -- the body, as `toVector_tensorAxpy` is for `TensorRingOps`
  toVector_tensorMap : (tensorMap op xs xmap ys ymap h).toVector = Layout.map ymap ys.toVector fun i _ => op.eval xs[xmap i]

/-- The user-facing maps, with the generic instance on any `ArrayType`. -/
def Tensor.mapOp [TensorMapOps Ks K] (op : ElemUnop) (x : Tensor K I) : Tensor K I
def Tensor.zipOp [TensorMapOps Ks K] (op : ElemBinop) (x y : Tensor K I) : Tensor K I
```

and reductions next to `tensorSum`: `TensorRingOps.tensorMax : Tensor K (Fin n) → Layout → K` (NaN-propagating like
`ROps.max`), so that `maxEntry`, `sumExp`, `logSumExp` and `softmax` become `tensorMax`, `tensorSum ∘ mapOp .exp`
and `zipOp .div`, each a constant number of kernels. A closure-taking `Tensor.map (f : K → K)` cannot be a kernel
(arbitrary Lean code), which is why the hook is a closed set of op codes.

`tensorMax` can be exact: the backend's max tree is order-preserving (adjacent pairs over contiguous chunks, padded with `-∞`),
and `ROps.max` on `Float32` is associative with identity `-∞`, so the tree equals the sequential `Tensor.maxEntry` bit for bit
(NaN payloads and signed zeros included; `Spec.tensorMax_eq_maxEntry`). A `tensorMax` method could therefore carry a `Lawful`
law (`tensorMax xs xmap = Fin.foldl _ (fun m i => ROps.max m xs[xmap i]) …`), unlike `tensorSum`, whose tree differs from the
sequential fold.

## Definitions that read a device scalar on the host

A device scalar is *pending* after a device command and reading it (`toHost`, a comparison, `isNaN`, ...) is a
blocking sync (`ai/notes/opencl_backend_plan.md`, Phase 2 closing summary). The operations of `ROps` are
device operations, except those whose result type is not the scalar. These are the definitions that put such a
read on the path of ordinary tensor code:

* **`ROps.cellIndex : R → (n : Nat) → Fin (n + 1)`** and **`ROps.floorInt : R → Int`**
  (`NumLean/Interfaces/Algebra/RCLike/Basic.lean`) return a `Nat`/`Int`, so a pending argument syncs.
  `Tensor.linearInterp f s` (`NumLean/Algorithms/LinearInterp.lean`) is `let k := ROps.cellIndex s n; f[k] +
  (s - floor s) * (f[clamp (k + 1)] - f[k])`: on `(CL Float32)^[100]` it is 3 launches and no sync when `s` is a host
  scalar, and 5 launches, 3 allocations, **1 sync, 1 scalar transfer** when `s` is pending (the result of a
  reduction, say), because the index must reach the host before `f[k]` can be addressed.
* **Comparisons and predicates.** `instDecidableLE`/`instDecidableLT` (`ROps.instLE`/`instLT`, `@[macro_inline]`),
  the `Decidable (ROps.IsFinite x)` instance and `ROps.isNaN`/`isFinite`/`isInf : R → Bool`. Any `if a < b then
  … else …`, `decide (a ≤ b)` or `a == b` on pending scalars is one sync per evaluation (measured:
  `if p < 1 then …` with a pending `p` is 1 sync, 1 scalar transfer, 4 bytes down, 0 launches). Generic numerical
  code is full of them (clamping, sign tests, convergence tests), and each costs a round trip.
* **`Tensor.maxEntry`, `Tensor.sumExpSub`, `logSumExp`, `softmax`.** These do *not* sync (the shift `m` stays a
  pending scalar and is passed on as an argument), but they are written as per-element loops, see the entry above;
  the shift is the one data-dependent scalar and it is handled well by `ROps.max`, which is a device operation.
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

## `matVecMul`/`matMul` allocate and fill a zero output

**Awkward.** `Tensor.matVecMul`, `vecMatMul` and `matMul` (`NumLean/Data/Tensor/Algebra/VMul.lean`) call
`tensorGemv (1 : R) 0 … (Tensor.replicate 0)`, resp. `tensorGemm 1 0 … (Tensor.replicate 0)`, and
`View.matVecMul`/`matMul` (`NumLean/Data/Tensor/View.lean`) do the same: an output that is created, filled with
zeros and then overwritten by `alpha * acc + 0 * 0`. On the device that is one extra `fill` launch and one
allocation per call, on top of the GEMV/GEMM launch: `Tensor.matVecMul`, `vecMatMul` and `matMul` are 2 launches
and 1 allocation where 1 launch and 1 allocation would do (Phase 6 (b); in the power iteration it is 1 of the 7
launches of an iteration). The fill is cheap (3–4 µs for the GEMVs of the benchmark, 4.5 µs against 257 µs for
GEMM 256, 171 µs against 113 ms for GEMM 2048, `ai/notes/opencl_backend_plan.md`, Settled in Phase 6 (e)), so it
matters for small and medium sizes and for chains of calls, where it is an extra launch per product.

**Local workaround.** None: the class methods take `y`/`C` as an input whose old value `beta` may scale, so the
backend cannot know that `beta = 0` ignores it (and must not: `0 * NaN = NaN`, and `1 * acc + 0 * 0` is `+0`
where `acc = -0`, while `alpha * acc` would keep the `-0`).

**Suggested API.** Methods that create the output, with an explicit contract that the old value is not read,
and an uninitialised array to build it from:

```lean
class ArrayType ... where
  uninit : (n : Nat) → Ks          -- elements unspecified; only `size` is a law (NumLean has `Buffer.uninit`
                                   -- for `Uninitialized k`; there is no class-level one)

class TensorRingOps ... where
  /-- `ys[ymap i] := alpha * (A x)[i]`, a fresh output; the result for `-0` is `alpha * acc` (documented: it
  differs from `tensorGemv alpha 0 … 0` only in the sign of a zero result). -/
  tensorGemvNew {an xn m : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc} (alpha : K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) : Tensor K (Fin (HTuple.numel rows))
  tensorGemmNew ... (alpha : K) (A) (amap) (B) (bmap) : Tensor K (Fin (HTuple.numel is * HTuple.numel js))
```

with the generic body `tensorGemv alpha 0 … (Tensor.replicate 0)` (so a host backend changes nothing, apart from
the zero sign above, which the lawful statement should then fix as `alpha * dot`), and `matVecMul`/`matMul` using
the `New` methods.

## Findings of the Phase 6 end-to-end tests, example and benchmarks

Smaller points, each with a local workaround or none needed (details in `ai/notes/opencl_backend_plan.md`,
Settled in Phase 6 (a)–(e)):

* **`x[i]` needs a proof that `i < n`**, so generic code over a runtime `n` threads `0 < n` through
  (`x[0]'hn`, or `x[(⟨0, hn⟩ : Fin n)]`; plain `x[0]` fails with "failed to prove index is valid"). Every
  pending-scalar read of an element (`x[0]`, the `v[0]` of the tests) has this shape. Suggested:
  `def Tensor.head (x : Tensor X (Fin (n + 1))) : X` (and `last`) for the common case.
* **`inner K x y` takes the scalar type explicitly** (`inner (CL Float32) x y`, `inner Float32 x y`), by NumLean's
  design; nothing to fix, but it is the one place where the end-to-end code names the device scalar type.
* **`.toView.toView` for `InjectiveView.set`.** `InjectiveView.set dst (Tensor.toView t)` fails to elaborate when
  the target type still has metavariables: the `Coe` from `BijectiveView` to `View` does not fire, and
  `t.toView.toView` is needed. Suggested: a `Tensor.asView : Tensor X I → View X I I` (or a `CoeOut` instance
  chain that unifies).
* **`Tensor.View.scatterAdd` takes both views over the same index type `J`**, so a scatter into a broadcast
  destination needs `Tensor.mkView` with an explicit layout and an explicit `(J := …)`; there is no row-sum or
  `scatterAddReduce` helper. Suggested: `View.scatterAdd (src : View K J (Fin n)) (dst : View K J' (Fin m))` with
  `J'` any index type related by a `Layout`, or the helpers `Tensor.sumAxis`/`scatterAddAxis` built on it.
* **The exclusivity contract of the operators is implicit.** `x + y` is `tensorAxpy 1 y x` (the *left* operand is
  the output, in place when exclusive), `x - y` is `tensorAxpy (-1) y x`, `-x` is `(-1) • x`, `a • x` and
  `Axpy.axpy a x y` update `x`, resp. `y`. The reason is written in a comment of `Tensor.instAdd` only. The
  allocation counts of expressions on device tensors depend on it (`x + y` with a shared `x` allocates; the
  normalization `(rnorm y)⁻¹ • y` is in place only because `y` is exclusive at its last use). Suggested: state
  the contract in the docstrings of `instAdd`, `instSub`, `instSMul`, `instAxpy` (and keep it as a law of the
  evaluation order, not a property of the backend).
* **Tensor operators are pure, so a closed expression on device tensors is evaluated by the compiler wherever it
  likes.** `OpenCL.withCounters (pure (x + y))` computes `x + y` before the action, outside the counted region, and a
  constant tensor expression becomes a closed term evaluated at initialisation. This is general for backends with
  side effects (counters, queue profiling) and not a NumLean defect, but it should be documented next to
  `ArrayType` (the tests route operands through `IO.Ref`, `inside`, to defeat it).
* **The host `Float32` paths are naive, which makes host references slow and inexact for large `n`.** NumLean's
  `inner Float32 x y` is a sequential left fold in `Float32`: at `n = 10^7` its result differs from the pairwise
  tree sum of the device by 0.95% (`Benchmarks/OpenCLBenchmark.lean`, dot checksums), and the host
  `Tensor.matMul` runs at about 0.3 GFLOP/s (1024³ in 6.5–7.4 s, 2048³ in 50–68 s), 440–580× slower than the GPU
  kernel. Suggested: a pairwise or blocked reduction in the `Buffer Float32`/`Buffer Float` instance of
  `TensorRingOps.tensorSum`/`tensorDot`, and a blocked (or native) GEMM there, behind the same `TensorRingOps`
  interface; the rounding bounds of `Tensor/Algebra/Rounding.lean` hold for any summation tree, so the lawful
  statements need not change.
