/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil

/-!
# The operations through NumLean's layouts of any rank, on the device

The device half of NumLean's `Tests/Kernel/Ops/UpdateRank.lean`, `GerRank.lean` and `OpsRank.lean` (the old
`Scatter/UpdateRank.lean`, `GerRank.lean`, `OpsRank.lean`, `ScatterRank.lean`). The operations are the library's
(`NumLean/Kernel/Ops/Update.lean`, `Ger.lean`), over the library kernels `updN`
(`.axpy`, `.mul`, `.set`, `.xpby`), `scalN`, `gerN`, `gatherN` (`NumLean/Kernel/Lib/`); nothing but the theorem
`halves_disjoint` is copied.

For shapes of ranks 1 to 5 and the row-major, the column-major and (rank 1) strided layouts, at `Float32` and
`Float64`:

* **the instance**: `Ops.axpy`, `scal`, `mul`, `axpySelf`, `gerGathered`, `gerByEntry`, `scatterSet`, `scatterXpby`,
  `scatterOp` (`axpy`, `mul`, `set`, `xpby`) at the host scalar on host tensors and at the device scalar on device
  tensors, **bit for bit**, on rounded data;
* on data on which the arithmetic is exact (small integers), the device also against NumLean's `tensorAxpy`,
  `tensorScal`, `tensorMul`, `tensorAxpySelf`, `tensorGer` on the host, bit for bit (what the old tests compared);
* **the launches**: the kernels of `axpy`, `mul`, `scal`, `scatterOp`, `scatterSet`, `scatterXpby` and `gerGathered`
  with the parameters and the normalised grid the operations give them, as one launch against the interpreter
  (`checkLaunch`, and `checkInPlace` for the updates: no allocation), each asserted to be generated code with
  32-bit integers;
* the counters of the operations in place on an exclusively held destination: 1 launch, 0 allocations, 0 bytes
  up, 0 syncs.

The old `Scatter/ScatterRank.lean` had no device run (it only opened the namespaces); `scatterSet` and
`scatterXpby` are run here like the other operations.
-/

open NumLean NumLean.KernelLang NumLean.KernelLang.Ops NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelOpsRank

/-- The two halves of a buffer, as contiguous layouts, do not meet (copied from NumLean's
`Tests/Kernel/Ops/OpsRank.lean`). -/
theorem halves_disjoint (len : Nat) :
    Disjoint (Layout.contiguous1D (len := len) (n := 2 * len) 0 (by omega)).range
      (Layout.contiguous1D (len := len) (n := 2 * len) len (by omega)).range := by
  rw [Set.disjoint_left]
  rintro _ ⟨i, rfl⟩ ⟨j, hj⟩
  have h := congrArg HTuple.toScalar hj
  have hi : i.val.toScalar < len := by simpa using i.isLt
  have hj' : j.val.toScalar < len := by simpa using j.isLt
  simp only [FinHTupleMap.Lemmas.eval_contiguous1D] at h
  simp at h
  omega

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
  [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]
  [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]

/-- Rounded data. -/
def rnd (n seed : Nat) : Tensor K (Fin n) := vec n (g K seed)

/-- Small integers: every product and sum of the tests on them is exact. -/
def exact (n a b m : Nat) (c : Float) : Tensor K (Fin n) :=
  vec n fun i => TestReal.ofFloat (Float.ofNat ((i * a + b) % m) - c)

variable {K}

/-- A host tensor on the device. -/
def up {n : Nat} (t : Tensor K (Fin n)) : Tensor KCL (Fin n) := Tensor.ofHost t

/-- The scalars of a device tensor. -/
def down {n : Nat} (t : Tensor KCL (Fin n)) : Array K := (Tensor.toHost t : Tensor K (Fin n)).data.toArray

/-- A function of tensors at the host scalar and at the device scalar: equal bits. -/
def same (tag : String) {m : Nat} (host : Tensor K (Fin m)) (dev : Tensor KCL (Fin m)) : IO Unit :=
  let h := host.data.toArray
  let d := down dev
  check (mism h d == 0) s!"{tag} {TestReal.name K}: the device differs from the host in {mism h d} of {m} scalars ({firstDiff h d})"

/-- The device and the host against NumLean's operation on the host: equal bits. -/
def same3 (tag : String) {m : Nat} (host : Tensor K (Fin m)) (dev : Tensor KCL (Fin m)) (nl : Tensor K (Fin m)) :
    IO Unit := do
  let n := nl.data.toArray
  check (mism n host.data.toArray == 0) s!"{tag} {TestReal.name K}: the semantics on the host differs from NumLean's operation"
  check (mism n (down dev) == 0)
    s!"{tag} {TestReal.name K}: the device differs from NumLean's operation ({firstDiff n (down dev)})"

variable (K)

/-- The operations with one or two layouts of a shape into `N` entries: `axpy`, `scal`, `mul`, `scatterSet`,
`scatterXpby`, `scatterOp`. -/
def testLayouts {q : Rank} {shape : Shape q} {N : Nat} (xmap ymap : Layout shape h(N)) (hy : ymap.Injective)
    (name : String) : IO Unit := do
  let w32 : Want := .code .i32
  let xr : Tensor K (Fin N) := rnd K N 1
  let yr : Tensor K (Fin N) := rnd K N 2
  let pr : Tensor K (Fin shape.numel) := rnd K shape.numel 3
  let xe : Tensor K (Fin N) := exact K N 7 3 13 6
  let ye : Tensor K (Fin N) := exact K N 5 1 11 5
  let a : K := TestReal.ofFloat 0.7310
  let ad : KCL := OpenCLType.toDevice a
  let two : K := TestReal.ofFloat 2
  let twoD : KCL := OpenCLType.toDevice two
  -- `axpy`
  same s!"axpy {name}" (axpy a xr xmap yr ymap hy) (axpy ad (up xr) xmap (up yr) ymap hy)
  same3 s!"axpy {name}, exact data" (axpy two xe xmap ye ymap hy) (axpy twoD (up xe) xmap (up ye) ymap hy)
    (TensorRingOps.tensorAxpy two xe xmap ye ymap hy)
  -- `scal`
  same s!"scal {name}" (scal a yr ymap hy) (scal ad (up yr) ymap hy)
  same3 s!"scal {name}, exact data" (scal two ye ymap hy) (scal twoD (up ye) ymap hy)
    (TensorRingOps.tensorScal two ye ymap hy)
  -- `mul`
  same s!"mul {name}" (mul xr xmap yr ymap hy) (mul (up xr) xmap (up yr) ymap hy)
  same3 s!"mul {name}, exact data" (mul xe xmap ye ymap hy) (mul (up xe) xmap (up ye) ymap hy)
    (TensorRingOps.tensorMul xe xmap ye ymap hy)
  -- a row-major tensor into the destination layout: `scatterSet`, `scatterXpby`, `scatterOpt`, `scatterOp`
  same s!"scatterSet {name}" (scatterSet pr yr ymap hy) (scatterSet (up pr) (up yr) ymap hy)
  same s!"scatterXpby {name}" (scatterXpby a pr yr ymap hy) (scatterXpby ad (up pr) (up yr) ymap hy)
  same s!"scatterOpt none {name}" (scatterOpt none pr yr ymap hy) (scatterOpt none (up pr) (up yr) ymap hy)
  same s!"scatterOpt some {name}" (scatterOpt (some a) pr yr ymap hy) (scatterOpt (some ad) (up pr) (up yr) ymap hy)
  for op in [Update.Op.axpy, .mul, .set, .xpby] do
    same s!"scatterOp {repr op} {name}" (scatterOp op a pr yr ymap hy) (scatterOp op ad (up pr) (up yr) ymap hy)
  IO.println s!"Kernel: {name} {TestReal.name K}: axpy, scal, mul, scatterSet, scatterXpby, scatterOpt, scatterOp \
    (axpy, mul, set, xpby) through the instance: device = host, bit for bit; on exact data = NumLean's tensorAxpy, \
    tensorScal, tensorMul"
  -- the kernels of these operations as one launch, with the parameters and the grid the operations give them
  let r2 := (Layout.grid2 xmap ymap).dims.length
  checkLaunch s!"updN .axpy {r2} {name}" (updN .axpy r2).toKernel (a, Env.ints (Layout.ints2 xmap ymap) _)
    (AnyBuf.ofTensor yr, (AnyBuf.ofTensor xr, ())) (Layout.grid2 xmap ymap).dims (rnd K N 4) w32
  checkInPlace s!"updN .axpy {r2} {name}" (updN .axpy r2).toKernel (a, Env.ints (Layout.ints2 xmap ymap) _)
    (AnyBuf.ofTensor yr, (AnyBuf.ofTensor xr, ())) (Layout.grid2 xmap ymap).dims .here w32
  checkInPlace s!"updN .mul {r2} {name}" (updN .mul r2).toKernel (a, Env.ints (Layout.ints2 xmap ymap) _)
    (AnyBuf.ofTensor yr, (AnyBuf.ofTensor xr, ())) (Layout.grid2 xmap ymap).dims .here w32
  let r1 := (Layout.grid1 ymap).dims.length
  for op in [Update.Op.axpy, .mul] do
    checkInPlace s!"updN {repr op} {r1} rowMajor {name}" (updN op r1 true).toKernel
      (a, Env.ints (Layout.ints0 ymap) _) (AnyBuf.ofTensor yr, (AnyBuf.ofTensor pr, ())) (Layout.grid1 ymap).dims .here
      w32
  checkInPlace s!"scalN {r1} {name}" (scalN r1).toKernel (a, Env.ints (Layout.ints0 ymap) _)
    (AnyBuf.ofTensor yr, ()) (Layout.grid1 ymap).dims .here w32
  -- `updN .set` does not read its real parameter
  checkLaunch s!"updN .set {r1} rowMajor {name}" (updN .set r1 true).toKernel (a, Env.ints (Layout.ints0 ymap) _)
    (AnyBuf.ofTensor yr, (AnyBuf.ofTensor pr, ())) (Layout.grid1 ymap).dims yr w32
  checkInPlace s!"updN .xpby {r1} rowMajor {name}" (updN .xpby r1 true).toKernel (a, Env.ints (Layout.ints0 ymap) _)
    (AnyBuf.ofTensor yr, (AnyBuf.ofTensor pr, ())) (Layout.grid1 ymap).dims .here w32

/-- The operations over a shape, for the row-major and the column-major layouts of `x` and of `y`. -/
def testShape {q : Rank} (shape : Shape q) (name : String) : IO Unit := do
  let N := shape.numel
  let row : Layout shape h(N) := Layout.rowMajor shape
  let col : Layout shape h(N) := Layout.colMajor shape
  have hrow : row.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap shape
  have hcol : col.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap shape).1
  testLayouts K row row hrow s!"{name} row/row"
  testLayouts K col row hrow s!"{name} col/row"
  testLayouts K row col hcol s!"{name} row/col"
  testLayouts K col col hcol s!"{name} col/col"

/-- Strided flat layouts: `len` entries of `x` from `xo` with the stride `xs` into the entries of `y` from `yo`
with the stride `ys`; the other entries of `y` are untouched. -/
def testStrided (len n : Nat) (xo xs yo ys : Nat) (hx : xo + len * xs ≤ n ∧ xs ≠ 0) (hy : yo + len * ys ≤ n ∧ ys ≠ 0) :
    IO Unit :=
  testLayouts K (FinHTupleMap.strided1D (len := len) (n := n) xo xs hx) (FinHTupleMap.strided1D yo ys hy)
    (FinHTupleMap.Lemmas.injective_strided1D yo ys hy) s!"h({len}) strided {xo}+{xs}i/{yo}+{ys}i in {n}"

/-- `axpySelf`: the second half of a tensor gets `a` times the first half, through two contiguous layouts of one
buffer. -/
def testSelf (len : Nat) : IO Unit := do
  let n := 2 * len
  let src : Layout h(len) h(n) := Layout.contiguous1D 0 (by omega)
  let dst : Layout h(len) h(n) := Layout.contiguous1D len (by omega)
  have hd : dst.Injective := FinHTupleMap.Lemmas.injective_contiguous1D len (by omega)
  let dr : Tensor K (Fin n) := rnd K n 5
  let de : Tensor K (Fin n) := exact K n 7 3 13 6
  let a : K := TestReal.ofFloat 0.7310
  let m2 : K := TestReal.ofFloat (-2)
  have hdisj := halves_disjoint len
  same s!"axpySelf ({len})" (axpySelf a dr src dst hd hdisj)
    (axpySelf (OpenCLType.toDevice a : KCL) (up dr) src dst hd hdisj)
  same3 s!"axpySelf ({len}), exact data" (axpySelf m2 de src dst hd hdisj)
    (axpySelf (OpenCLType.toDevice m2 : KCL) (up de) src dst hd hdisj)
    (TensorRingOps.tensorAxpySelf m2 de src dst hd (halves_disjoint len))
  IO.println s!"Kernel: axpySelf ({len}) {TestReal.name K} through the instance (one update in place, nothing \
    gathered): device = host, bit for bit; on exact data = NumLean's tensorAxpySelf"

/-- `gerGathered` and `gerByEntry` for two shapes, with the row-major and the column-major layouts. -/
def testGer {rr rc : Rank} (rows : Shape rr) (cols : Shape rc) (name : String) : IO Unit := do
  let xn := rows.numel
  let yn := cols.numel
  let an := (rows.prod cols).numel
  let xr : Tensor K (Fin xn) := rnd K xn 6
  let yr : Tensor K (Fin yn) := rnd K yn 7
  let Ar : Tensor K (Fin an) := rnd K an 8
  let xe : Tensor K (Fin xn) := exact K xn 7 3 13 6
  let ye : Tensor K (Fin yn) := exact K yn 5 1 11 5
  let Ae : Tensor K (Fin an) := exact K an 3 2 7 3
  let alpha : K := TestReal.ofFloat 0.731
  let two : K := TestReal.ofFloat 2
  let one (xmap : Layout rows h(xn)) (ymap : Layout cols h(yn)) (amap : Layout (rows.prod cols) h(an))
      (ha : amap.Injective) (lname : String) : IO Unit := do
    same s!"gerGathered {name}, {lname}" (gerGathered alpha xr xmap yr ymap Ar amap ha)
      (gerGathered (OpenCLType.toDevice alpha : KCL) (up xr) xmap (up yr) ymap (up Ar) amap ha)
    same3 s!"gerGathered {name}, {lname}, exact data" (gerGathered two xe xmap ye ymap Ae amap ha)
      (gerGathered (OpenCLType.toDevice two : KCL) (up xe) xmap (up ye) ymap (up Ae) amap ha)
      (TensorRingOps.tensorGer two xe xmap ye ymap Ae amap ha)
    -- `gerByEntry`: a work item per entry of a matrix (`gerGathered` otherwise)
    same s!"gerByEntry {name}, {lname}" (gerByEntry alpha xr xmap yr ymap Ar amap ha)
      (gerByEntry (OpenCLType.toDevice alpha : KCL) (up xr) xmap (up yr) ymap (up Ar) amap ha)
    same3 s!"gerByEntry {name}, {lname}, exact data" (gerByEntry two xe xmap ye ymap Ae amap ha)
      (gerByEntry (OpenCLType.toDevice two : KCL) (up xe) xmap (up ye) ymap (up Ae) amap ha)
      (TensorRingOps.tensorGer two xe xmap ye ymap Ae amap ha)
    IO.println s!"Kernel: gerGathered {name}, {lname} {TestReal.name K} through the instance (two gathers and an update in \
      place) and gerByEntry: device = host, bit for bit; on exact data = NumLean's tensorGer"
    -- the kernel of the update as one launch, on the gathered vectors
    let r := (Layout.grid1 amap).dims.length
    checkLaunch s!"gerN {r} {name}, {lname}" (gerN r).toKernel (alpha, Env.ints (gerInts amap) _)
      (AnyBuf.ofTensor Ar, (AnyBuf.ofTensor (Layout.gather xr xmap), (AnyBuf.ofTensor (Layout.gather yr ymap), ())))
      (Layout.grid1 amap).dims (rnd K an 9) (.code .i32)
    checkInPlace s!"gerN {r} {name}, {lname}" (gerN r).toKernel (alpha, Env.ints (gerInts amap) _)
      (AnyBuf.ofTensor Ar, (AnyBuf.ofTensor (Layout.gather xr xmap), (AnyBuf.ofTensor (Layout.gather yr ymap), ())))
      (Layout.grid1 amap).dims .here (.code .i32)
  one (Layout.rowMajor _) (Layout.rowMajor _) (Layout.rowMajor _) (FinHTupleMap.Lemmas.injective_rowMajorMap _) "row"
  one (Layout.colMajor _) (Layout.rowMajor _) (Layout.colMajor _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1
    "x and A column-major"
  one (Layout.colMajor _) (Layout.colMajor _) (Layout.rowMajor _) (FinHTupleMap.Lemmas.injective_rowMajorMap _)
    "x and y column-major"

/-- **The counters** of the operations on a destination that the call holds alone. With `strict`, also for
`scatterSet`, which is `StoreKernel.run` into its destination (see `runStrict`). -/
def counts (strict : Bool) : IO Unit := do
  let shape : Shape _ := h(5, 3, 4)
  let N := shape.numel
  let row : Layout shape h(N) := Layout.rowMajor shape
  let col : Layout shape h(N) := Layout.colMajor shape
  have hcol : col.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap shape).1
  let xr : Tensor K (Fin N) := rnd K N 1
  let yr : Tensor K (Fin N) := rnd K N 2
  let a : K := TestReal.ofFloat 0.7310
  let ad : KCL := OpenCLType.toDevice a
  let xd ← inside (fun (t : Tensor K (Fin N)) => (up t : Tensor KCL (Fin N))) xr
  let _ ← inside (fun (t : Tensor KCL (Fin N)) => (down t : Array K).size) xd
  let one (tag : String) (inPlace : Bool) (f : Tensor K (Fin N) → Tensor K (Fin N))
      (fd : Tensor KCL (Fin N) → Tensor KCL (Fin N)) : IO Unit := do
    let yd ← inside (fun (t : Tensor K (Fin N)) => (up t : Tensor KCL (Fin N))) yr
    let c0 ← OpenCL.counters
    let d ← inside fd yd
    let c := (← OpenCL.counters) - c0
    same tag (f yr) d
    check (c.kernelLaunches == 1 && c.hostSyncs == 0 && c.bytesUp == 0 && (!(inPlace || strict) || c.allocations == 0))
      s!"{tag} {TestReal.name K} on an exclusive destination: {c.kernelLaunches} launches, {c.allocations} \
        allocations, {c.bytesUp} bytes up, {c.hostSyncs} syncs, expected 1, 0, 0, 0"
    IO.println s!"Kernel: {tag} {TestReal.name K} on an exclusive destination: {c.kernelLaunches} launch, \
      {c.allocations} allocations, {c.bytesUp} bytes up, {c.hostSyncs} syncs"
  if !strict then
    one "axpy h(5, 3, 4) row/col" true (fun y => axpy a xr row y col hcol) (fun y => axpy ad xd row y col hcol)
    one "mul h(5, 3, 4) row/col" true (fun y => mul xr row y col hcol) (fun y => mul xd row y col hcol)
    one "scatterXpby h(5, 3, 4) col" true (fun y => scatterXpby a xr y col hcol) (fun y => scatterXpby ad xd y col hcol)
    one "scatterOp axpy h(5, 3, 4) col" true (fun y => scatterOp .axpy a xr y col hcol)
      (fun y => scatterOp .axpy ad xd y col hcol)
  one "scatterSet h(5, 3, 4) col" false (fun y => scatterSet xr y col hcol) (fun y => scatterSet xd y col hcol)

/-- Everything at one precision. -/
def all : IO Unit := do
  testShape K h(7) "h(7)"
  testShape K h(3, 5) "h(3, 5)"
  testShape K h(2, 3, 4) "h(2, 3, 4)"
  testShape K h(2, 3, 2, 2) "h(2, 3, 2, 2)"
  testShape K h(17, 9, 11) "h(17, 9, 11)"
  testShape K h(2, 1, 3, 1, 4) "h(2, 1, 3, 1, 4)"
  testShape K h(1, 1) "h(1, 1)"
  testShape K h(3, 2, 2, 3, 2) "h(3, 2, 2, 3, 2)"
  testStrided K 30 100 7 3 2 2 (by decide) (by decide)
  testStrided K 25 100 0 1 4 3 (by decide) (by decide)
  testSelf K 1
  testSelf K 37
  testGer K h(5) h(7) "5 x 7"
  testGer K h(1) h(1) "1 x 1"
  testGer K h(37) h(53) "37 x 53"
  testGer K h(3, 4) h(5) "(3, 4) x 5"
  testGer K h(2, 3) h(2, 2, 3) "(2, 3) x (2, 2, 3)"
  counts K false

end

def run : IO Unit := do
  all Float32
  if ← hasFp64 then all Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

/-- **The allocations of `scatterSet`**: it is `StoreKernel.run` into its destination, and a launch that stores into
the buffer of an `init` it holds alone allocates nothing. (The first driver made one allocation here.) -/
def runStrict : IO Unit := do
  counts Float32 true
  if ← hasFp64 then counts Float64 true

end OpenCLTests.KernelOpsRank
