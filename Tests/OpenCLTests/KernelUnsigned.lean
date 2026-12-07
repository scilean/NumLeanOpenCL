/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelExamples

/-!
# Unsigned integers with modular arithmetic, on the device

The device half of NumLean's `Tests/Kernel/Lib/Unsigned.lean` (the kernels, the references and the theorem are
copied from there). Every kernel runs on the device (the generated OpenCL) and on the host (the interpreter),
**bit for bit**, through `checkLaunch` and through the instance (`ElemKernel.run`), and the device result is
compared with the same computation on Lean's `UInt32` and `UInt64`:

* `wangHash`: a 32-bit integer hash of the work item index and a seed (a `u32` parameter), as a uniform real in
  `[0, 1)`; its mean is near `1/2`.
* `xorshift`: a 64-bit generator step with multiplications and shifts that overflow by design.
* `edges`: the operations that C leaves undefined (division and remainder by zero, shifts by the width or more)
  agree with Lean's.
* `scramble`: an index computed with unsigned arithmetic and converted back to `int`; the integer analysis knows
  the range of the conversion and the launch has 64-bit machine integers.

The old test runs at `Float64` only; here `Float32` runs too (the references convert the integers to the scalar
as the kernel does, to nearest).
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil
open OpenCLTests.KernelExamples (exact both TestFloat)

namespace OpenCLTests.KernelUnsigned

/-- Wang's 32-bit hash of `gid ^ seed`, scaled to `[0, 1)`. -/
def wangHash : ElemKernel .real := kernel% (seed : u32) =>
  let mut h : u32 := u32(gid) ^^^ seed
  h := (h ^^^ 61) ^^^ (h >>> 16)
  h := h * 9
  h := h ^^^ (h >>> 4)
  h := h * 668265261
  h := h ^^^ (h >>> 15)
  return ureal(h) * 2.3283064365386963e-10

/-- The same hash on Lean's `UInt32`. -/
def wangRef (seed : UInt32) (i : Nat) : UInt32 :=
  let h : UInt32 := UInt32.ofNat i ^^^ seed
  let h : UInt32 := (h ^^^ 61) ^^^ (h >>> (16 : UInt32))
  let h : UInt32 := h * 9
  let h : UInt32 := h ^^^ (h >>> (4 : UInt32))
  let h : UInt32 := h * 668265261
  h ^^^ (h >>> (15 : UInt32))

/-- One step of a 64-bit generator seeded by the index; the high half as a real. -/
def xorshift : ElemKernel .real := kernel% =>
  let mut s : u64 := u64(gid) * 6364136223846793005 + 1442695040888963407
  s := s ^^^ (s >>> 12)
  s := s ^^^ (s <<< 25)
  s := s ^^^ (s >>> 27)
  s := s * 2685821657736338717
  return ureal(narrow(s >>> 32))

def xorshiftRef (i : Nat) : UInt32 :=
  let s : UInt64 := UInt64.ofNat i * 6364136223846793005 + 1442695040888963407
  let s : UInt64 := s ^^^ (s >>> (12 : UInt64))
  let s : UInt64 := s ^^^ (s <<< (25 : UInt64))
  let s : UInt64 := s ^^^ (s >>> (27 : UInt64))
  let s : UInt64 := s * 2685821657736338717
  (s >>> (32 : UInt64)).toUInt32

/-- What C leaves undefined: `/ 0`, `% 0`, a shift by 37 (= 5 modulo 32), and comparisons. -/
def edges : ElemKernel .real := kernel% =>
  let a : u32 := u32(gid) * 2654435761 + 12345
  let z : u32 := a &&& 0
  let q := a / z
  let r := a % z
  let s := a <<< 37
  let t := a >>> 32
  let c : u32 := select(a < 2147483648, 1, 2)
  return ureal(q) + ureal(r) * 2.0 + ureal(s) * 3.0 + ureal(t) * 5.0 + ureal(c)

/-- `edges` on Lean's `UInt32`, with the real operations of the scalar `K` in the kernel's order. -/
def edgesRef {K : Type} [ROps K] [TestReal K] (i : Nat) : K :=
  let a : UInt32 := UInt32.ofNat i * 2654435761 + 12345
  let z : UInt32 := a &&& 0
  let c : UInt32 := if a < 2147483648 then 1 else 2
  let r (u : UInt32) : K := TestReal.ofFloat u.toNat.toFloat
  let l (x : Float) : K := TestReal.ofFloat x
  r (a / z) + r (a % z) * l 2.0 + r (a <<< (37 : UInt32)) * l 3.0 + r (a >>> (32 : UInt32)) * l 5.0 + r c

/-- A scrambled read: the index is computed with unsigned arithmetic. -/
def scramble : ElemKernel .real := kernel% [x] =>
  let k : u32 := (u32(gid) * 2654435761) % u32(len(x))
  return x[int(k)]

/-- In every model: the hash kernel is the reference hash as a real times `2^-32`. -/
theorem wangHash_evalAt {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type}
    [SmallTensorOps R Rt] (seed : UInt32) (i : Nat) (h : i < 4294967296) :
    wangHash.evalAt (R := R) (seed, ()) () i
      = litNatVal (wangRef seed i).toNat * litSciVal 23283064365386963 true 26 := by
  have e : UInt32.ofNat (((i : Nat) : Int) % 4294967296).toNat = UInt32.ofNat i := by
    congr 1
    omega
  simp only [wangHash, ElemKernel.evalAt, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set, RBin.eval, Prim.Lemmas.eval_call,
    EArgs.eval, Lib.uxor, Lib.ushr, Lib.umul, Lib.u32, Lib.ureal, ubin, Expr.ulit, e]
  rfl

/-- A deterministic value in `[-1, 1]`. -/
def g1 (seed i : Nat) : Float := (Float.ofNat (((i + seed) * 7919 + 13) % 4001) - 2000.0) * 0.0005

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [TestFloat K] [KernelOps KCL] : IO Unit := do
  let n := 5000
  let c (x : Float) : K := TestReal.ofFloat x
  let seed : UInt32 := 0x9E3779B9
  exact (K := K) "wangHash" wangHash (seed, ()) () n
  let (_, d) ← both (K := K) wangHash (seed, ()) () n
  let r : Array K := Array.ofFn fun (i : Fin n) => c (wangRef seed i.val).toNat.toFloat * c 2.3283064365386963e-10
  check (mism r d == 0) s!"wangHash {TestReal.name K} differs from the hash on UInt32 ({firstDiff r d})"
  let mean := (d.map TestFloat.toFloat).foldl (· + ·) 0 / n.toFloat
  check ((mean - 0.5).abs < 0.02) s!"wangHash {TestReal.name K}: mean {mean}"
  exact (K := K) "xorshift" xorshift () () n
  let (_, d) ← both (K := K) xorshift () () n
  let r : Array K := Array.ofFn fun (i : Fin n) => c (xorshiftRef i.val).toNat.toFloat
  check (mism r d == 0) s!"xorshift {TestReal.name K} differs from the generator on UInt64 ({firstDiff r d})"
  exact (K := K) "edges" edges () () n
  let (_, d) ← both (K := K) edges () () n
  let r : Array K := Array.ofFn fun (i : Fin n) => edgesRef i.val
  check (mism r d == 0) s!"edges {TestReal.name K} differs from Lean's unsigned operations ({firstDiff r d})"
  IO.println s!"Kernel: a 32-bit hash (mean {mean}), a 64-bit generator, and division by zero and wide shifts, \
    {TestReal.name K}: device = host = Lean's UInt32 and UInt64, bit for bit"
  -- an index from unsigned arithmetic: the conversion to `int` has the range [0, 2^32), so 64-bit integers
  let x : Tensor K (Fin n) := vec n fun i => c (g1 5 i)
  exact (K := K) "scramble (64-bit integers)" scramble () (↑x, ()) n (.code .i64)
  let (_, d) ← both (K := K) scramble () (↑x, ()) n
  let xa := x.data.toArray
  let r : Array K := Array.ofFn fun (i : Fin n) =>
    xa.getD ((UInt32.ofNat i.val * 2654435761) % UInt32.ofNat n).toNat (c 0)
  check (mism r d == 0) s!"scramble {TestReal.name K} differs from the plain Lean reference ({firstDiff r d})"
  IO.println s!"Kernel: an index computed in u32 and converted to int, {TestReal.name K}: a 64-bit launch, device \
    = host = reference"

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelUnsigned
