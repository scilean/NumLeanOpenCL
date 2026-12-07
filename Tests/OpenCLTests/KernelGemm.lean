/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelOpsUtil
import OpenCLTests.KernelExamplesLib

/-!
# The matrix products of the kernel library, on the device

The device half of NumLean's `Tests/Kernel/Ops/GemmRank.lean` and `Tests/Kernel/Lib/GemmTheorems.lean`. The
kernels are library kernels (`NumLean/Kernel/Lib/Gemm/Tiled.lean`: `gemmTiled`; `Lib/Gemm/RegB.lean`: `gemmRegB`;
`Lib/Gemm/Entry.lean`: `gemmBatch`; `Ops/GemmBlocks.lean`: the device driver `gemmNewByBlocks`, `gemmByBlocks`;
`Ops/Gemm.lean`: the plain product `gemmNew`) and the register-blocked product of one matrix `gemmReg` (NumLean's
`Tests/Kernel/Lib/Examples/Gemm.lean`, copied to `KernelExamplesLib.lean`; `gemmRegStd` is its shape of blocks of
`128 x 128`). At `Float32` and `Float64`, **bit for bit**:

* one launch of `gemmTiled`, `gemmReg` (several shapes of the work-group and vector widths), `gemmRegStd` and
  `gemmBatch` on device tensors against the interpreter on host tensors: tile-aligned and not, `K` odd (scalar
  loads) and a multiple of the vector width (vector loads), a full and a partial last slice of `k`, batches;
* the instance: `gemmTiledT`, `gemmRegBT` (`Kernel.run` with the proof of independence; `gemmRegB` with
  `al = false`, one product, `alpha = 1`, for the shapes of `gemmReg` above) on device tensors against the value
  the theorems state, `Gemm.entry` (the fused fold over `k`) evaluated in plain Lean, and for small sizes against
  the same functions on host tensors; 1 launch, 0 syncs;
* the instance: `gemmNew` for the four groups of axes (ranks 1 and 2), with the row-major and the column-major
  layouts of the operands (the transposed layouts), `gemmNewByBlocks` (one launch of `gemmRegB`, with the tiles of a
  4-byte and, `wide`, of an 8-byte scalar) and `gemmByBlocks` (into a destination layout, with and without `beta`): the
  device against the host for the small shapes, and for all shapes with small integers (the arithmetic is exact)
  against NumLean's `tensorGemmNew` and `tensorGemm`; with rounding data on every shape `gemmNewByBlocks` (both tilings)
  on the device against `gemmNew` on the device, and `gemmNew` with row-major operands against `alpha` times
  `Gemm.entry` in plain Lean;
* the pipelined product (`gemmPipe`, the launches of `gemmNewByBlocks` with the exact loads and blocks of `128` or `64`):
  against the register-blocked product and the fused fold over `k` in plain Lean, with even and odd numbers of
  tiles of `k`.

The initial output of `Layout.gather` is made by `Tensor.ofFn` (`ElemKernel.run`), which on device tensors is one
push per element: the largest shape of the source test (`3 x 128 x 128`) is kept, and takes most of the time of
this module.
-/

open NumLean NumLean.KernelLang NumLean.KernelLang.Ops NumLean.Tensor
open OpenCLTests.KernelUtil OpenCLTests.KernelOpsUtil OpenCLTests.KernelExamplesLib

namespace OpenCLTests.KernelGemm

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The register-blocked product on flat row-major tensors: one launch of `gemmRegB` (one product, the loads of
`al = false`, `alpha = 1`) over the grid that covers the product, into `zero`. (NumLean's former test function
`gemmRegT` launched the kernel of one matrix, `gemmReg`, which has no proof of independence any more; `gemmRegB`
is that kernel for a batch, with `alpha` in the kernel.) -/
def gemmRegBT (wy wx gm gn kv v : Nat) (hv : 0 < v) (hkv : 0 < kv) (I J K : Nat) {an bn : Nat} (A : R^[an])
    (B : R^[bn]) (zero : R^[I * J]) : R^[I * J] :=
  let GY := (I + wy * (gm * v) - 1) / (wy * (gm * v))
  (gemmRegB wy wx gm gn kv v false).run ((I : Int), ((J : Int), ((K : Int), ((GY : Int), ((1 : R), ())))))
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor B, ())) [GY, (J + wx * (gn * v) - 1) / (wx * (gn * v))] zero
    (Gemm.Lemmas.regB_independent wy wx gm gn kv v false false hv hkv I J K GY 1 _ _
      (fun h => absurd h Bool.false_ne_true) (fun h => absurd h Bool.false_ne_true) _ _ _)

/-- The tiled product on flat row-major tensors: one launch of `gemmTiled` over the grid that covers the product,
into `zero` (NumLean's test function `gemmTiledT`, with flat operands). -/
def gemmTiledT (ts : Nat) (I J K : Nat) {an bn : Nat} (A : R^[an]) (B : R^[bn]) (zero : R^[I * J]) : R^[I * J] :=
  (gemmTiled ts).run ((I : Int), ((J : Int), ((K : Int), ()))) (AnyBuf.ofTensor A, (AnyBuf.ofTensor B, ()))
    [(I + ts - 1) / ts, (J + ts - 1) / ts] zero (Gemm.Lemmas.tiled_independent ts I J K _ _ _ _ _)

end

/-- The tiled product with tiles of `16` (a kernel of a family is bound once). -/
def gemmTiled16 : Kernel := gemmTiled 16

def gemmTiled3 : Kernel := gemmTiled 3

def gemmRegKA : Kernel := gemmReg 1 2 1 1 2 2

def gemmRegKB : Kernel := gemmReg 2 2 1 2 1 1

def gemmRegKC : Kernel := gemmReg 4 4 2 1 2 4

/-- The register-blocked product of one matrix with blocks of `128 x 128`, `8 x 8` entries per work item, steps of
`16` in `k`, vectors of `4` (NumLean's former `Ops.gemmRegStd`; the shape of `Ops.gemmRegB128`). -/
def gemmRegStd : Kernel := gemmReg 16 16 2 2 4 4

section

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)] [CLReal K]
  [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt] [SmallTensorOps KCL KCLt]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]
  [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]

/-- One launch of the kernels, device against the interpreter on the host. -/
def lanes (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] : IO Unit := do
  let gemm (name : String) (k : Kernel) (hp : k.sig.params = [.int, .int, .int]) (hb : k.sig.bufs = [.real, .real])
      (bm bn I J KK : Nat) : IO Unit :=
    checkLaunch s!"{name} {I}x{KK} by {KK}x{J}" k (hp ▸ ((I : Int), ((J : Int), ((KK : Int), ()))))
      (hb ▸ (↑(vec (I * KK) (g K 21)), ↑(vec (KK * J) (g K 22)), ())) [(I + bm - 1) / bm, (J + bn - 1) / bn]
      (zeros K (I * J)) (.code .i32)
  -- the tiled product: tile-aligned and not, `K` below, at and above a tile
  gemm "gemmTiled3" gemmTiled3 rfl rfl 3 3 5 7 4
  gemm "gemmTiled3" gemmTiled3 rfl rfl 3 3 6 9 3
  gemm "gemmTiled3" gemmTiled3 rfl rfl 3 3 1 1 1
  gemm "gemmTiled16" gemmTiled16 rfl rfl 16 16 16 32 16
  gemm "gemmTiled16" gemmTiled16 rfl rfl 16 16 17 5 21
  -- the register-blocked product: vector loads (`K`, `J` multiples of `v`) and scalar loads, full and partial
  -- slices of `k`
  gemm "gemmReg 1 2 1 1 2 2" gemmRegKA rfl rfl 2 4 5 6 7
  gemm "gemmReg 1 2 1 1 2 2" gemmRegKA rfl rfl 2 4 4 8 8
  gemm "gemmReg 2 2 1 2 1 1" gemmRegKB rfl rfl 2 4 3 5 4
  gemm "gemmReg 4 4 2 1 2 4" gemmRegKC rfl rfl 32 16 33 18 9
  gemm "gemmReg 4 4 2 1 2 4" gemmRegKC rfl rfl 32 16 32 32 16
  gemm "gemmReg 4 4 2 1 2 4" gemmRegKC rfl rfl 32 16 7 12 20
  gemm "gemmRegStd" gemmRegStd rfl rfl 128 128 3 5 4
  gemm "gemmRegStd" gemmRegStd rfl rfl 128 128 9 12 17
  gemm "gemmRegStd" gemmRegStd rfl rfl 128 128 8 8 32
  gemm "gemmRegStd" gemmRegStd rfl rfl 128 128 130 7 5
  -- the batched product: one work item per entry
  let alpha : K := TestReal.ofFloat 0.731
  let batch (nb I J KK : Nat) : IO Unit :=
    checkLaunch s!"gemmBatch {nb} x {I}x{KK} by {KK}x{J}" gemmBatch.toKernel
      ((I : Int), ((J : Int), ((KK : Int), (alpha, ())))) (↑(vec (nb * I * KK) (g K 23)), ↑(vec (nb * KK * J) (g K 24)), ())
      [nb * I * J] (zeros K (nb * I * J)) (.code .i32)
  batch 1 3 5 4
  batch 2 3 5 4
  batch 4 6 5 3
  batch 3 17 9 11
  batch 2 1 1 7

/-- The entries the theorems state for a product of row-major matrices: the fused fold over `k`, in plain Lean. -/
def entries (I J KK : Nat) (A B : Array K) : Array K :=
  let aV : BufView K .real := { size := A.size, get := fun j => A.getD j 0 }
  let bV : BufView K .real := { size := B.size, get := fun j => B.getD j 0 }
  Array.ofFn fun (p : Fin (I * J)) => Gemm.entry aV bV J KK (p.val / J) (p.val % J) KK

/-- `gemmRegBT` and `gemmTiledT` through the instance: the device against the fused fold over `k` and (for `host`)
against the host. -/
def products (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] (I J KK : Nat) (host : Bool) (strict : Bool := false) : IO Unit := do
  let tag := s!"Gemm {TestReal.name K} {I}x{KK} by {KK}x{J}"
  let ah : Tensor K (Fin (I * KK)) := vec (I * KK) (g K 25)
  let bh : Tensor K (Fin (KK * J)) := vec (KK * J) (g K 26)
  let want := entries I J KK ah.data.toArray bh.data.toArray
  let ad : Tensor KCL (Fin (I * KK)) ← up ah
  let bd : Tensor KCL (Fin (KK * J)) ← up bh
  let one (name : String) (fD : Tensor KCL (Fin (I * J)) → Tensor KCL (Fin (I * J)))
      (fH : Tensor K (Fin (I * J)) → Tensor K (Fin (I * J))) : IO Unit := do
    let (cD, c) ← counted fD (← zd (I * J))
    checkCounts strict s!"{tag}: {name}" c 1
    let got := down cD
    check (mism want got == 0)
      s!"{tag}: {name}: device differs from the fold over k: {mism want got} of {I * J} ({firstDiff want got})"
    if host then
      let cH := (fH (zeros K (I * J))).data.toArray
      check (mism cH got == 0) s!"{tag}: {name}: device differs from host: {mism cH got} of {I * J} ({firstDiff cH got})"
  one "gemmRegB 16 16 2 2 4 4" (gemmRegBT 16 16 2 2 4 4 (by decide) (by decide) I J KK ad bd)
    (gemmRegBT 16 16 2 2 4 4 (by decide) (by decide) I J KK ah bh)
  one "gemmRegB 4 4 2 1 2 4" (gemmRegBT 4 4 2 1 2 4 (by decide) (by decide) I J KK ad bd)
    (gemmRegBT 4 4 2 1 2 4 (by decide) (by decide) I J KK ah bh)
  one "gemmRegB 2 2 1 2 1 1" (gemmRegBT 2 2 1 2 1 1 (by decide) (by decide) I J KK ad bd)
    (gemmRegBT 2 2 1 2 1 1 (by decide) (by decide) I J KK ah bh)
  one "gemmTiled 16" (gemmTiledT 16 I J KK ad bd) (gemmTiledT 16 I J KK ah bh)
  one "gemmTiled 3" (gemmTiledT 3 I J KK ad bd) (gemmTiledT 3 I J KK ah bh)
  IO.println (s!"Kernel: {tag}: gemmRegBT (3 shapes of the work-group), gemmTiledT (tiles of 16 and 3) through the \
    instance: device = the fused fold over k" ++ (if host then " = host" else "") ++ ", bit for bit; 1 launch, 0 syncs" ++
    (if strict then ", 0 allocations" else ""))

/-- `gemmNew`, `gemmNewByBlocks` (both tilings), `gemmByBlocks` for the four groups of axes, with the row-major and the
column-major layouts of the operands. `host`: also against the same functions on host tensors (the interpreter). -/
def testShapes (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K]
    {rb ri rj rk : Rank} (bs : Shape rb) (is : Shape ri) (js : Shape rj) (ks : Shape rk)
    (name : String) (host : Bool) : IO Unit := do
  let tag := s!"GemmRank {TestReal.name K} {name}"
  let an := (bs.prod (is.prod ks)).numel
  let bn := (bs.prod (ks.prod js)).numel
  let cn := (bs.prod (is.prod js)).numel
  let Ar : Tensor K (Fin an) := vec an (g K 27)
  let Br : Tensor K (Fin bn) := vec bn (g K 28)
  let Ae : Tensor K (Fin an) := ivec an 7 3 13 6
  let Be : Tensor K (Fin bn) := ivec bn 5 1 11 5
  let Ce : Tensor K (Fin cn) := ivec cn 3 2 7 3
  let Ard : Tensor KCL (Fin an) ← up Ar
  let Brd : Tensor KCL (Fin bn) ← up Br
  let Aed : Tensor KCL (Fin an) ← up Ae
  let Bed : Tensor KCL (Fin bn) ← up Be
  let one (amap : Layout (bs.prod (is.prod ks)) h(an)) (bmap : Layout (bs.prod (ks.prod js)) h(bn))
      (lname : String) (plain : Bool) : IO Unit := do
    let alpha : K := TestReal.ofFloat 0.731
    let alphaD : KCL := OpenCLType.toDevice alpha
    -- rounding data: the three routes on the device give the same bits, and the bits of the host
    let c0 ← OpenCL.counters
    let dev := down (gemmNew alphaD Ard amap Brd bmap)
    let c := (← OpenCL.counters) - c0
    check (c.kernelLaunches == 3)
      s!"{tag}, {lname}: gemmNew: {c.kernelLaunches} launches, expected 3 (two gathers and the product)"
    let devF := down (gemmNewByBlocks alphaD Ard amap Brd bmap)
    check (mism dev devF == 0)
      s!"{tag}, {lname}: gemmNewByBlocks on the device differs from gemmNew on the device ({firstDiff dev devF})"
    let devW := down (gemmNewByBlocks alphaD Ard amap Brd bmap (tune := DeviceTune.f64))
    check (mism dev devW == 0)
      s!"{tag}, {lname}: gemmNewByBlocks (wide) on the device differs from gemmNew on the device ({firstDiff dev devW})"
    if plain then
      -- row-major operands: `alpha` times the fused fold over `k` of every batch element, in plain Lean
      let (nb, I, J, KK) := (bs.numel, is.numel, js.numel, ks.numel)
      let want : Array K := (List.range nb).foldl (init := #[]) fun acc b =>
        acc ++ (entries I J KK (Ar.data.toArray.extract (b * (I * KK)) ((b + 1) * (I * KK)))
          (Br.data.toArray.extract (b * (KK * J)) ((b + 1) * (KK * J)))).map (alpha * ·)
      check (mism want dev == 0)
        s!"{tag}, {lname}: gemmNew on the device differs from alpha times the fold over k: {mism want dev} of {cn} \
          ({firstDiff want dev})"
    if host then
      let hostA := (gemmNew alpha Ar amap Br bmap).data.toArray
      check (mism hostA dev == 0)
        s!"{tag}, {lname}: gemmNew: device differs from host: {mism hostA dev} of {cn} ({firstDiff hostA dev})"
    -- small integers: NumLean's `tensorGemmNew`
    let alpha : K := TestReal.ofFloat 2
    let alphaD : KCL := OpenCLType.toDevice alpha
    let nl : Tensor K (Fin cn) := TensorRingOps.tensorGemmNew false false alpha Ae amap Be bmap
    let dev := down (gemmNew alphaD Aed amap Bed bmap)
    check (mism nl.data.toArray dev == 0)
      s!"{tag}, {lname}: gemmNew on the device differs from NumLean's tensorGemmNew ({firstDiff nl.data.toArray dev})"
    let devF := down (gemmNewByBlocks alphaD Aed amap Bed bmap)
    check (mism nl.data.toArray devF == 0)
      s!"{tag}, {lname}: gemmNewByBlocks on the device differs from NumLean's tensorGemmNew ({firstDiff nl.data.toArray devF})"
    if host then
      let hostA := (gemmNew alpha Ae amap Be bmap).data.toArray
      check (mism hostA nl.data.toArray == 0) s!"{tag}, {lname}: gemmNew on the host differs from NumLean's tensorGemmNew"
  -- into a destination: `gemmByBlocks` with the row-major and the column-major layout of `C`, with and without `beta`
  let dest (cmap : Layout (bs.prod (is.prod js)) h(cn)) (hc : cmap.Injective) (beta : Option K)
      (lname : String) : IO Unit := do
    let amap : Layout (bs.prod (is.prod ks)) h(an) := Layout.colMajor _
    let bmap : Layout (bs.prod (ks.prod js)) h(bn) := Layout.rowMajor _
    let alpha : K := TestReal.ofFloat 2
    let alphaD : KCL := OpenCLType.toDevice alpha
    let betaD : Option KCL := beta.map OpenCLType.toDevice
    let nl : Tensor K (Fin cn) := TensorRingOps.tensorGemm false false alpha beta Ae amap Be bmap Ce cmap hc
    let dev := down (gemmByBlocks alphaD betaD Aed amap Bed bmap (← up Ce) cmap hc)
    check (mism nl.data.toArray dev == 0)
      s!"{tag}, {lname}: gemmByBlocks on the device differs from NumLean's tensorGemm ({firstDiff nl.data.toArray dev})"
    if host then
      let hostA := (gemmByBlocks alpha beta Ae amap Be bmap Ce cmap hc).data.toArray
      check (mism hostA dev == 0) s!"{tag}, {lname}: gemmByBlocks: device differs from host ({firstDiff hostA dev})"
  dest (Layout.rowMajor _) (FinHTupleMap.Lemmas.injective_rowMajorMap _) none "C row-major, no beta"
  dest (Layout.colMajor _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1 none "C column-major, no beta"
  dest (Layout.rowMajor _) (FinHTupleMap.Lemmas.injective_rowMajorMap _) (some (TestReal.ofFloat 3)) "C row-major, beta"
  dest (Layout.colMajor _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1 (some (TestReal.ofFloat (-2)))
    "C column-major, beta"
  one (Layout.rowMajor _) (Layout.rowMajor _) "row/row" true
  one (Layout.colMajor _) (Layout.rowMajor _) "col/row" false
  one (Layout.rowMajor _) (Layout.colMajor _) "row/col" false
  one (Layout.colMajor _) (Layout.colMajor _) "col/col" false
  IO.println (s!"Kernel: {tag}: gemmNew, gemmNewByBlocks (both tilings) on the device agree bit for bit" ++
    (if host then " and = host" else "") ++ ", and = alpha times the fused fold over k in plain Lean (row-major \
    operands); on exact data gemmNew, gemmNewByBlocks = NumLean's tensorGemmNew and gemmByBlocks \
    (row- and column-major destination, with and without beta) = NumLean's tensorGemm; operands row/row, col/row, \
    row/col, col/col")

/-- **The pipelined product** (`gemmPipe`): `gemmNewByBlocks` of `nb` row-major products of `I x K` and `K x J` whose numbers
are those of the exact loads (the tile of `gemmTileD` is `128` or `64`, `I`, `J`, `K` multiples of the block and of
the depth of a tile), on the device against the register-blocked product of the tiles of an 8-byte scalar
(`wide := true`) and against `alpha` times the fused fold over `k` in plain Lean, bit for bit; one launch. -/
def pipelined (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] (nb I J KK : Nat) : IO Unit := do
  let tag := s!"GemmPipe {TestReal.name K} {nb} x ({I} x {KK}) ({KK} x {J})"
  let bs : Shape .leaf := h(nb)
  let is : Shape .leaf := h(I)
  let js : Shape .leaf := h(J)
  let ks : Shape .leaf := h(KK)
  let an := (bs.prod (is.prod ks)).numel
  let bn := (bs.prod (ks.prod js)).numel
  let Ar : Tensor K (Fin an) := vec an (g K 27)
  let Br : Tensor K (Fin bn) := vec bn (g K 28)
  let Ard : Tensor KCL (Fin an) ← up Ar
  let Brd : Tensor KCL (Fin bn) ← up Br
  let amap : Layout (bs.prod (is.prod ks)) h(an) := Layout.rowMajor _
  let bmap : Layout (bs.prod (ks.prod js)) h(bn) := Layout.rowMajor _
  let alpha : K := TestReal.ofFloat 0.731
  let alphaD : KCL := OpenCLType.toDevice alpha
  let c0 ← OpenCL.counters
  let dev := down (gemmNewByBlocks alphaD Ard amap Brd bmap)
  let c := (← OpenCL.counters) - c0
  check (c.kernelLaunches == 1) s!"{tag}: gemmNewByBlocks: {c.kernelLaunches} launches, expected 1"
  let devW := down (gemmNewByBlocks alphaD Ard amap Brd bmap (tune := DeviceTune.f64))
  check (mism dev devW == 0)
    s!"{tag}: the pipelined product differs from the tiles of an 8-byte scalar ({firstDiff dev devW})"
  let want : Array K := (List.range nb).foldl (init := #[]) fun acc b =>
    acc ++ (entries I J KK (Ar.data.toArray.extract (b * (I * KK)) ((b + 1) * (I * KK)))
      (Br.data.toArray.extract (b * (KK * J)) ((b + 1) * (KK * J)))).map (alpha * ·)
  check (mism want dev == 0)
    s!"{tag}: the pipelined product differs from alpha times the fold over k: {mism want dev} ({firstDiff want dev})"
  IO.println s!"Kernel: {tag}: the pipelined product (1 launch) = the register-blocked one = the fused fold over k, bit for bit"

/-- **The checks**, at one precision. -/
def launches (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
    [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
    [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
    [TestReal K] [KernelOps K] [KernelOps KCL] [TensorRingOps (Buffer K) K] : IO Unit := do
  lanes K
  products K 3 5 4 true
  products K 9 12 17 true
  products K 150 131 37 false
  products K 128 128 128 false
  products K 64 140 16 false
  products K 129 257 33 false
  testShapes K h(1) h(3) h(5) h(4) "1 x (3 x 4) (4 x 5)" true
  testShapes K h(2) h(3) h(5) h(4) "2 x (3 x 4) (4 x 5)" true
  testShapes K h(2, 2) h(2, 3) h(5) h(2, 2) "(2, 2) x ((2, 3) x (2, 2)) ((2, 2) x 5)" true
  testShapes K h(2) h(4) h(3, 2) h(1, 3) "2 x (4 x (1, 3)) ((1, 3) x (3, 2))" true
  testShapes K h(3) h(17) h(9) h(11) "3 x (17 x 11) (11 x 9)" false
  testShapes K h(1) h(150) h(131) h(37) "1 x (150 x 37) (37 x 131)" false
  testShapes K h(3) h(128) h(128) h(128) "3 x (128 x 128) (128 x 128)" false
  testShapes K h(1, 1) h(5, 30) h(141) h(3, 7) "(1, 1) x ((5, 30) x (3, 7)) ((3, 7) x 141)" false
  -- the pipelined product (`gemmPipe`, the exact launches): blocks of `128` (64 groups) with an even and an odd
  -- number of tiles of `8`, blocks of `64` with one, two and three tiles of `16`
  pipelined K 64 128 128 16
  pipelined K 64 128 128 24
  pipelined K 16 128 128 16
  pipelined K 16 128 128 32
  pipelined K 16 128 128 48

end

/-- **The allocations** (see `KernelReduce.runStrict`): a launch through `Kernel.run` whose output buffer is held
by the launch alone allocates nothing. -/
def runStrict : IO Unit := do
  products Float32 9 12 17 true (strict := true)

def run : IO Unit := do
  launches Float32
  if ← hasFp64 then launches Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelGemm
