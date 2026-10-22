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
