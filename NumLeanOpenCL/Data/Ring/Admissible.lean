/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Ring.Basic
public import NumLean.Rounding.Internal.Host
public import NumLean.Rounding.Internal.ComplexHost
public import NumLean.Rounding.Instances

/-!
# Admissible results of the reductions: any order, as NumLean's rounding laws allow

The reductions on device tensors (`tensorSum`, `tensorDot`, `tensorGemv`, `tensorGemm` and the fresh-output
`tensorGemvNew`, `tensorGemmNew`) do not promise one
order of the floating-point operations. Their logical bodies (`Data/Ring/Reduce.lean`, `Gemv.lean`,
`Gemm.lean`) are an *unspecified admissible value*: `Classical.choose` of the statement that one exists, so
the only provable fact about the result is that it is admissible, and the kernels are free to pick any
order, also one that depends on the device.

**Admissible** means: a value that some lawful host kernel could return. `CLRoundingSpec K` gives the
predicate `Lawful` on host implementations `TensorRingOps (Buffer K) K`, here NumLean's rounding laws
(`LawfulRoundingTensorRingOps` for `Float32`/`Float64`, `LawfulRoundingComplexTensorRingOps` for
`Complex32`/`Complex64`), which hold for every summation order with or without FMA. A result `s` of
`tensorSum xs xmap` is admissible when `s = inst.tensorSum xs xmap` for some `inst` with `Lawful inst`
(`SumOK`), and likewise for the others. One exists: NumLean's generic `ArrayType` kernel, lawful by
NumLean's generic proofs. `Data/Ring/Rounding.lean` turns admissibility into the instances
`LawfulRoundingTensorRingOps (CLBuffer K) (CL K)` / `LawfulRoundingComplexTensorRingOps`.

A stronger `Lawful` (e.g. an exact class "the result is some reassociation of the terms", which would
imply the rounding laws) changes nothing here but the instances below.
-/

@[expose] public section

namespace NumLean

open Tensor

/-- The host implementations whose results a device reduction may return: `Lawful inst` for
`inst : TensorRingOps (Buffer K) K`, with NumLean's generic kernel among them. -/
class CLRoundingSpec (K : Type) {e : Nat} [ByteRepr K e] [NeZero e] [RingOps K] [Star K]
    [HasDefaultFlatRepr K (Buffer K)] where
  /-- The laws an admissible host implementation satisfies. -/
  Lawful : TensorRingOps (Buffer K) K → Prop
  /-- NumLean's generic kernel is lawful (so admissible results exist). -/
  generic_lawful : Lawful instTensorRingOpsOfArrayType

namespace CLRoundingSpec

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] [RingOps K] [Star K]
  [HasDefaultFlatRepr K (Buffer K)] [CLRoundingSpec K]

/-- `s` is what some lawful host kernel returns for `tensorSum xs xmap`. -/
def SumOK {r : Rank} {n : Nat} {shape : Shape r} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (s : K) : Prop :=
  ∃ inst : TensorRingOps (Buffer K) K, Lawful inst ∧ s = inst.tensorSum xs xmap

/-- `s` is what some lawful host kernel returns for `tensorDot xs xmap ys ymap`. -/
def DotOK {r : Rank} {m n : Nat} {shape : Shape r} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (s : K) : Prop :=
  ∃ inst : TensorRingOps (Buffer K) K, Lawful inst ∧ s = inst.tensorDot xs xmap ys ymap

/-- `out` is what some lawful host kernel returns for `tensorGemv …`. -/
def GemvOK {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc} (conjA : Bool) (alpha : K)
    (beta : Option K) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an)) (x : Tensor K (Fin xn))
    (xmap : Layout cols h(xn)) (y : Tensor K (Fin yn)) (ymap : Layout rows h(yn))
    (hymap : ymap.Injective) (out : Tensor K (Fin yn)) : Prop :=
  ∃ inst : TensorRingOps (Buffer K) K, Lawful inst ∧
    out = inst.tensorGemv conjA alpha beta A amap x xmap y ymap hymap

/-- `out` is what some lawful host kernel returns for `tensorGemm …`. -/
def GemmOK {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} (conjA conjB : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (C : Tensor K (Fin cn))
    (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hcmap : cmap.Injective) (out : Tensor K (Fin cn)) : Prop :=
  ∃ inst : TensorRingOps (Buffer K) K, Lawful inst ∧
    out = inst.tensorGemm conjA conjB alpha beta A amap B bmap C cmap hcmap

/-- `out` is what some lawful host kernel returns for `tensorGemvNew …`. -/
def GemvNewOK {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc} (conjA : Bool) (alpha : K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an)) (x : Tensor K (Fin xn))
    (xmap : Layout cols h(xn)) (out : Tensor K (Fin rows.numel)) : Prop :=
  ∃ inst : TensorRingOps (Buffer K) K, Lawful inst ∧
    out = inst.tensorGemvNew conjA alpha A amap x xmap

/-- `out` is what some lawful host kernel returns for `tensorGemmNew …`. -/
def GemmNewOK {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} (conjA conjB : Bool) (alpha : K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (out : Tensor K (Fin (bs.prod (is.prod js)).numel)) : Prop :=
  ∃ inst : TensorRingOps (Buffer K) K, Lawful inst ∧
    out = inst.tensorGemmNew conjA conjB alpha A amap B bmap

theorem sumOK_exists {r : Rank} {n : Nat} {shape : Shape r} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) : ∃ s, SumOK xs xmap s :=
  ⟨_, _, generic_lawful, rfl⟩

theorem dotOK_exists {r : Rank} {m n : Nat} {shape : Shape r} (xs : Tensor K (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) :
    ∃ s, DotOK xs xmap ys ymap s :=
  ⟨_, _, generic_lawful, rfl⟩

theorem gemvOK_exists {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    (conjA : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn))
    (y : Tensor K (Fin yn)) (ymap : Layout rows h(yn)) (hymap : ymap.Injective) :
    ∃ out, GemvOK conjA alpha beta A amap x xmap y ymap hymap out :=
  ⟨_, _, generic_lawful, rfl⟩

theorem gemmOK_exists {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} (conjA conjB : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (C : Tensor K (Fin cn))
    (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hcmap : cmap.Injective) :
    ∃ out, GemmOK conjA conjB alpha beta A amap B bmap C cmap hcmap out :=
  ⟨_, _, generic_lawful, rfl⟩

theorem gemvNewOK_exists {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    (conjA : Bool) (alpha : K) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) :
    ∃ out, GemvNewOK conjA alpha A amap x xmap out :=
  ⟨_, _, generic_lawful, rfl⟩

theorem gemmNewOK_exists {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} (conjA conjB : Bool) (alpha : K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
    ∃ out, GemmNewOK conjA conjB alpha A amap B bmap out :=
  ⟨_, _, generic_lawful, rfl⟩

end CLRoundingSpec

/-! ### The four scalar types: NumLean's rounding laws -/

instance : CLRoundingSpec Float32 where
  Lawful inst := @LawfulRoundingTensorRingOps (Buffer Float32) Float32 _ _ _ _ inst
  generic_lawful := ArrayType.lawfulRoundingTensorRingOps

instance : CLRoundingSpec Float64 where
  Lawful inst := @LawfulRoundingTensorRingOps (Buffer Float64) Float64 _ _ _ _ inst
  generic_lawful := ArrayType.lawfulRoundingTensorRingOps

instance : CLRoundingSpec Complex32 where
  Lawful inst := @LawfulRoundingComplexTensorRingOps (Buffer Complex32) Complex32 Float32 _ _ _ _ _ inst
  generic_lawful := ArrayType.lawfulRoundingComplexTensorRingOps

instance : CLRoundingSpec Complex64 where
  Lawful inst := @LawfulRoundingComplexTensorRingOps (Buffer Complex64) Complex64 Float64 _ _ _ _ _ inst
  generic_lawful := ArrayType.lawfulRoundingComplexTensorRingOps

end NumLean
