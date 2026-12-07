/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil
import OpenCLTests.KernelExamplesLib

/-!
# The generated OpenCL of every construct, on the device against the interpreter

The device half of NumLean's `Tests/Kernel/Codegen/HostCheck.lean`: the same launches (the kernels of NumLean's
`Tests/Kernel/Codegen/Kernels.lean`, copied here because NumLean's tests cannot be imported, the kernels `axpyK`,
`axpyS`, `gemmReg`, `outerK` of NumLean's `Tests/Kernel/Lib/Examples/`, copied to `KernelExamplesLib.lean`, and
kernels of `NumLean/Kernel/Lib/`), each run by the driver on the device and by the interpreter on the host, **bit for bit**,
at `Float32` and `Float64`:

* per-element kernels inside their buffers and with work items, loads and stores beyond them;
* a store kernel into a buffer of its own and in place;
* work-group kernels: `sumLanes` (a halving tree in shared memory), `gemmReg`, `gemmTiled`, a shared array of
  vectors, a program with a loop of the group;
* the real and the integer operations (divisors `0` and `-1`), small arrays as parameters, buffers and outputs;
* buffers of integers stored in 32 and in 64 bits, a buffer of `u32`, unsigned integers of both widths, small
  arrays of integers, a `bool` parameter;
* the position on the axes of a launch: handed over by the device (two axes), with a missing axis, and computed
  from the position of the group by divisions.

A kernel with `exp`, `log`, `sin`, `cos` is compared within a tolerance: the device's functions are not the
host's (`zooReal`).
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil OpenCLTests.KernelExamplesLib

namespace OpenCLTests.KernelCodegen

/-- Real operations on two loads that are outside their buffers for some work items. -/
def zooReal : ElemKernel .real := kernel% (a : real) (m : int) [x, y] =>
  let u := x[gid - 1]
  let v := y[gid + m]
  let mut acc := min(u, v) + max(u, a) * 0.1
  acc := acc + sqrt(abs(u)) + exp(v * 0.25) - log(abs(a) + 1.5) + sin(u) * cos(v)
  if u < v && !(a == u) || v <= 0.0 then
    acc := -acc / 3.0
  return select(u != v, acc, real(gid) + 0.001)

/-- Integer operations; `d` is `0` or `-1` in some launches. -/
def zooInt : ElemKernel .real := kernel% (m d : int) [x] =>
  let i := gid - 3
  let q := i / d + i % d
  let r := (i * m) / 7 + (i * m) % 7 - (0 - i) / 2 + i / (-1) + i % 0
  let s := min(i, d) * 2 + max(i * i, m)
  let mut c := 0
  for k in [i : i + 3] do
    c := c + k * k
  return real(q) + real(r) * 0.5 + real(s) * 0.25 + real(c) + x[q]

/-- Small arrays. -/
def zooVec : ElemKernel (.vec 3) := kernel% (s : real[3]) (j : int) [p : real[3]] : real[3] =>
  let mut v := p[gid] * 2.0 + s
  v[j] := dot(v, s)
  let w := sqrt(abs(v)) - s
  v[gid % 3] := v[(gid + 1) % 3] + w[2]
  return v

/-- `y = A x` for `A` in CSR form: row `gid` has the entries `rowptr[gid] … rowptr[gid + 1] - 1`. -/
def spmv : ElemKernel .real := kernel% [rowptr : int, col : int, val, x] =>
  let mut acc : real := 0
  for k in [rowptr[gid] : rowptr[gid + 1]] do
    acc := acc + val[k] * x[col[k]]
  return acc

/-- A table of unsigned integers: every entry mixed with the index. -/
def hashed : ElemKernel .real := kernel% [t : u32] =>
  let h := (t[gid] ^^^ u32(gid)) * 2654435761
  return ureal(h >>> 8)

/-- The stiffness matrix of every triangle of a mesh: `tri[t, a]` is node `a` of triangle `t`. -/
def meshK : ElemKernel (.mat 3 3) := kernel% [X : real[2], tri[_nt, _three] : int] : real[3, 3] =>
  let p0 := X[tri[gid, 0]]
  let p1 := X[tri[gid, 1]]
  let p2 := X[tri[gid, 2]]
  let J : real[2, 2] := [[p1[0] - p0[0], p2[0] - p0[0]], [p1[1] - p0[1], p2[1] - p0[1]]]
  let Ji := inv(J)
  let G : real[3, 2] := [[0.0 - Ji[0, 0] - Ji[1, 0], 0.0 - Ji[0, 1] - Ji[1, 1]], [Ji[0, 0], Ji[0, 1]],
    [Ji[1, 0], Ji[1, 1]]]
  return (abs(det(J)) * 0.5) * matmul(G, transpose(G))

/-- Small arrays of integers (`Lib/IVec.lean`): components set and read at literal and at computed indices, also
outside the array. -/
def ivecOps : ElemKernel .real := kernel% =>
  let p : int[3] := ivec(gid, gid * 2, 7)
  let mut q : int[3] := p + ivec(1, 1, 1)
  q[gid % 3] := 100
  let k := q[(gid + 1) % 3]
  let r := p * q
  let s := q - p
  q[1] := q[1] + 5
  return real(q[0] + q[1] + q[2] + k + r[2] - s[1] + q[5] + q[gid - 7])

/-- Unsigned arithmetic with a `u32` parameter (`Lib/UInt.lean`). -/
def wangHash : ElemKernel .real := kernel% (seed : u32) =>
  let mut h : u32 := u32(gid) ^^^ seed
  h := (h ^^^ 61) ^^^ (h >>> 16)
  h := h * 9
  h := h ^^^ (h >>> 4)
  h := h * 668265261
  h := h ^^^ (h >>> 15)
  return ureal(h) * 2.3283064365386963e-10

/-- 64-bit unsigned arithmetic. -/
def xorshift : ElemKernel .real := kernel% =>
  let mut s : u64 := u64(gid) * 6364136223846793005 + 1442695040888963407
  s := s ^^^ (s >>> 12)
  s := s ^^^ (s <<< 25)
  s := s ^^^ (s >>> 27)
  s := s * 2685821657736338717
  return ureal(narrow(s >>> 32))

/-- What C leaves undefined on unsigned integers: `/ 0`, `% 0`, a shift by 37, and comparisons. -/
def edges : ElemKernel .real := kernel% =>
  let a : u32 := u32(gid) * 2654435761 + 12345
  let z : u32 := a &&& 0
  let q := a / z
  let r := a % z
  let s := a <<< 37
  let t := a >>> 32
  let c : u32 := select(a < 2147483648, 1, 2)
  return ureal(q) + ureal(r) * 2.0 + ureal(s) * 3.0 + ureal(t) * 5.0 + ureal(c)

/-- A read at an index computed with unsigned arithmetic. -/
def scramble : ElemKernel .real := kernel% [x] =>
  let k : u32 := (u32(gid) * 2654435761) % u32(len(x))
  return x[int(k)]

/-- A `bool` parameter, a `bool` local, `min`/`max` clamps. -/
def mix : ElemKernel .real := kernel% (lo hi : real) (flip : bool) [x] =>
  let mut v := min(max(x[gid], lo), hi)
  let mut j := gid * 3 - 7
  if (j > 10 && !flip) || v == lo then
    v := sqrt(abs(v)) + real(j)
  let mut far := gid >= len(x) - 5
  return select(flip || far, -v, v) * 0.5

/-- The position read on three axes and on two: neither can be the counters of the loops. -/
def mixedAxes : ElemKernel .real where
  sig := { params := [], bufs := [.real] }
  body := .ret (.rbin .add
    (.toReal (.ibin .add (.ibin .mul (.gaxis 3 1) (.litInt 100))
      (.ibin .add (.ibin .mul (.gaxis 3 0) (.litInt 10000)) (.ibin .add (.gaxis 3 2) (.ibin .mul (.gaxis 2 1) (.odim 2))))))
    (.load .here (.ibin .add (.gaxis 2 0) .gid)))

/-- A work-group of 2 x 3 work items: every work item stores its entry of `x` to the shared array, then, in a
loop of the group, adds the entry of its neighbour (cyclically) to a private sum and to a private vector. -/
def twoSteps : Kernel :=
  kernel% (rounds gxn : int) [x] -> [out] shared [buf[6]] items [ty < 2, tx < 3] groups [gy, gx] =>
    let base := (gy * gxn + gx) * 6
    let mut acc : real := 0
    let mut hist : real[2] := vec(0.0, 0.0)
    buf[lid] := x[base + lid]
    syncgroup
    for t in [0:rounds] do
      acc := acc + buf[(lid + t) % 6]
      hist[t % 2] := hist[t % 2] + acc * real(ty * 3 + tx + 1)
      syncgroup
    out[base + lid] := acc + hist[0] - hist[1]

/-- A shared array of vectors, with a store and a load outside it: the work item `lid` stores the vector
`(x[3 gid + lid], x[3 gid + lid] + 1)` at `lid - 1` (the first one outside, dropped), and after the step stores
the dot product of the entries `lid` and `lid + 1` (the last one outside, zero) to the output. -/
def sharedVecs : Kernel where
  sig := { params := [], bufs := [.real], outs := [.real] }
  shared := [.vec 2]
  sharedSizes := [3]
  groupAxes := [3]
  body :=
    .seq
      (.step (.store .here (.ibin .sub (.param .here) (.litInt 1))
        (.vofFn (s := h(2)) fun c =>
          .rbin .add (.load (.there .here) (.ibin .add (.ibin .mul .gid (.litInt 3)) (.param .here)))
            (.toReal (.litInt (c.val : Int))))))
      (.step (.store (.there .here) (.ibin .add (.ibin .mul .gid (.litInt 3)) (.param .here))
        (.dot (.load .here (.param .here)) (.load .here (.ibin .add (.param .here) (.litInt 1))))))

/-- `zooReal` without the transcendental functions: the part of it that a device computes as the host does. -/
def zooRealExact : ElemKernel .real := kernel% (a : real) (m : int) [x, y] =>
  let u := x[gid - 1]
  let v := y[gid + m]
  let mut acc := min(u, v) + max(u, a) * 0.1
  acc := acc + sqrt(abs(u)) - abs(a) * 1.5
  if u < v && !(a == u) || v <= 0.0 then
    acc := -acc / 3.0
  return select(u != v, acc, real(gid) + 0.001)

/-- **The launches of the check**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] : IO Unit := do
  let z (n : Nat) : Tensor K (Fin n) := vec n fun _ => TestReal.ofFloat 0
  let a : K := TestReal.ofFloat 0.7
  -- `axpyK`: a per-element kernel; inside, and with work items and loads beyond the buffers
  checkLaunch "axpyK" axpyK.toKernel (a, ()) (↑(vec 9 (g K 1)), ↑(vec 9 (g K 2)), ()) [9] (z 9) (.code .i32) (inside := true)
  checkLaunch "axpyK_out" axpyK.toKernel (a, ()) (↑(vec 9 (g K 1)), ↑(vec 7 (g K 2)), ()) [12] (vec 10 (g K 3))
  -- `axpyS`: a store kernel, into a separate buffer and in place; with destinations outside
  let y : Tensor K (Fin 13) := vec 13 (g K 4)
  let sp : Env K axpyS.toKernel.sig.params := (a, ((1 : Int), ((2 : Int), ((0 : Int), ((3 : Int), ())))))
  checkLaunch "axpyS" axpyS.toKernel sp (↑y, ↑(vec 12 (g K 5)), ()) [4] y (inside := true)
  checkInPlace "axpyS" axpyS.toKernel sp (↑y, ↑(vec 12 (g K 5)), ()) [4] .here
  checkLaunch "axpyS_out" axpyS.toKernel sp (↑y, ↑(vec 12 (g K 5)), ()) [7] y
  -- `sumLanes`: a reduction with a halving tree in shared memory
  checkLaunch "sumLanes" (sumLanes 2) ((37 : Int), ((12 : Int), ())) (↑(vec 37 (g K 6)), ()) [3] (z 3) (inside := true)
  checkLaunch "sumLanes0" (sumLanes 0) ((10 : Int), ((2 : Int), ())) (↑(vec 10 (g K 6)), ()) [2] (z 2) (inside := true)
  -- `gemmReg`: vector loads (`K` even) and scalar loads (`K` odd), a partial last slice, groups of two items
  let gemm (name : String) (k : Kernel) (hp : k.sig.params = [.int, .int, .int]) (hb : k.sig.bufs = [.real, .real])
      (bm bn I J KK : Nat) : IO Unit :=
    checkLaunch name k (hp ▸ ((I : Int), ((J : Int), ((KK : Int), ()))))
      (hb ▸ (↑(vec (I * KK) (g K 7)), ↑(vec (KK * J) (g K 8)), ())) [(I + bm - 1) / bm, (J + bn - 1) / bn]
      (z (I * J)) (inside := true)
  gemm "gemmReg_a" (gemmReg 1 2 1 1 2 2) rfl rfl 2 4 5 6 7
  gemm "gemmReg_b" (gemmReg 1 2 1 1 2 2) rfl rfl 2 4 4 8 8
  gemm "gemmReg_c" (gemmReg 2 2 1 2 1 1) rfl rfl 2 4 3 5 4
  gemm "gemmTiled" (gemmTiled 2) rfl rfl 2 2 3 5 4
  -- the real operations, with loads outside, a NaN and a negative zero
  let xr : Tensor K (Fin 8) := vec 8 fun i =>
    if i == 3 then TestReal.ofFloat (0.0 / 0.0) else if i == 5 then TestReal.ofFloat (-0.0) else g K 9 i
  checkLaunch "zooRealExact" zooRealExact.toKernel (a, ((2 : Int), ())) (↑xr, ↑(vec 8 (g K 10)), ()) [8] (z 8)
  -- the integer operations: divisors 2, -3, 0, -1
  for (mm, d) in [((5 : Int), (2 : Int)), (-4, -3), (3, 0), (7, -1)] do
    checkLaunch s!"zooInt_{mm.natAbs}" zooInt.toKernel (mm, (d, ())) (↑(vec 6 (g K 11)), ()) [9] (z 9)
  -- small arrays: a component set at a parameter that is inside, outside, negative
  let s3 : SmallTensor K h(3) := SmallTensor.ofFlat fun c => g K 12 c.val
  let pv : Tensor (SmallTensor K h(3)) (Fin 5) := vecs 5 h(3) fun i c => g K 13 (3 * i + c)
  for j in [(1 : Int), 5, -1] do
    checkLaunch s!"zooVec_{j.natAbs}" zooVec.toKernel (s3, (j, ())) (AnyBuf.ofTensorArr pv, ()) [5] (z 15) (inside := true)
  checkLaunch "zooVec_out" zooVec.toKernel (s3, ((0 : Int), ())) (AnyBuf.ofTensorArr pv, ()) [6] (z 16)
  -- buffers of integers, stored in 32 and in 64 bits
  let rowptr : Array Nat := #[0, 2, 3, 3, 6, 7]
  let col : Array Nat := #[0, 3, 1, 0, 2, 4, 4]
  let rp32 : Tensor Int32 (Fin 6) := Tensor.ofFn fun i => Int32.ofNat rowptr[i.val]!
  let cl32 : Tensor Int32 (Fin 7) := Tensor.ofFn fun i => Int32.ofNat col[i.val]!
  let rp64 : Tensor Int64 (Fin 6) := Tensor.ofFn fun i => Int64.ofNat rowptr[i.val]!
  let cl64 : Tensor Int64 (Fin 7) := Tensor.ofFn fun i => Int64.ofNat col[i.val]!
  checkLaunch "spmv32" spmv.toKernel () (AnyBuf.ofInt32 rp32, AnyBuf.ofInt32 cl32, ↑(vec 7 (g K 14)), ↑(vec 5 (g K 15)), ())
    [5] (z 5) (inside := true)
  checkLaunch "spmv64" spmv.toKernel () (AnyBuf.ofInt64 rp64, AnyBuf.ofInt32 cl32, ↑(vec 7 (g K 14)), ↑(vec 5 (g K 15)), ())
    [5] (z 5) (inside := true)
  checkLaunch "spmv64b" spmv.toKernel () (AnyBuf.ofInt32 rp32, AnyBuf.ofInt64 cl64, ↑(vec 7 (g K 14)), ↑(vec 5 (g K 15)), ())
    [5] (z 5) (inside := true)
  -- a buffer of `u32` and the unsigned primitives
  let tu : Tensor UInt32 (Fin 11) := Tensor.ofFn fun i => UInt32.ofNat (i.val * i.val * 7919 + 12345)
  checkLaunch "hashed" hashed.toKernel () (AnyBuf.ofUInt32 tu, ()) [11] (z 11) (inside := true)
  -- small arrays of integers; unsigned integers and a `bool` as parameters and locals
  checkLaunch "ivecOps" ivecOps.toKernel () () [12] (z 12) (inside := true)
  checkLaunch "wangHash" wangHash.toKernel ((2463534242 : UInt32), ()) () [10] (z 10) (inside := true)
  checkLaunch "xorshift" xorshift.toKernel () () [10] (z 10) (inside := true)
  checkLaunch "edges" edges.toKernel () () [10] (z 10) (inside := true)
  checkLaunch "scramble" scramble.toKernel () (↑(vec 9 (g K 21)), ()) [14] (z 14) (inside := true)
  for flip in [true, false] do
    checkLaunch s!"mix_{flip}" mix.toKernel ((TestReal.ofFloat (-0.5) : K), ((TestReal.ofFloat 0.8 : K), (flip, ())))
      (↑(vec 12 (g K 22)), ()) [12] (z 12) (inside := true)
  -- a buffer and an output of small arrays, a buffer of integers with two axes, `inv`, `det`, `matmul`
  let nodes : Tensor (SmallTensor K h(2)) (Fin 4) := vecs 4 h(2) fun i c =>
    TestReal.ofFloat (if c == 0 then Float.ofNat (i % 2) else Float.ofNat (i / 2)) + TestReal.ofFloat 0.1 * g K 16 (2 * i + c)
  let tri : Tensor Int32 (Fin 2 × Fin 3) := Tensor.ofFn fun ta => Int32.ofNat (#[0, 1, 3, 0, 3, 2][3 * ta.1.val + ta.2.val]!)
  checkLaunch "meshK" meshK.toKernel () (AnyBuf.ofTensorArr nodes, AnyBuf.ofInt32 tri, ()) [2] (z 18) (inside := true)
  -- the position on the axes of the launch: the device's grid, a missing axis, and by divisions
  checkLaunch "outerK" outerK.toKernel () (↑(vec 3 (g K 17)), ↑(vec 4 (g K 18)), ()) [3, 4] (z 12) (inside := true)
  checkLaunch "outerK_1" outerK.toKernel () (↑(vec 5 (g K 17)), ↑(vec 1 (g K 18)), ()) [5] (z 5) (inside := true)
  checkLaunch "mixedAxes" mixedAxes.toKernel () (↑(vec 31 (g K 19)), ()) [2, 3, 4] (z 24) (inside := true)
  -- a shared array of vectors, with a store and a load outside it
  checkLaunch "sharedVecs" sharedVecs () (↑(vec 6 (g K 23)), ()) [2] (z 6)
  -- a work-group program with a loop of the group
  for rounds in [(3 : Int), 0] do
    checkLaunch s!"twoSteps_{rounds}" twoSteps (rounds, ((2 : Int), ())) (↑(vec 24 (g K 20)), ()) [2, 2] (z 24) (inside := true)

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelCodegen
