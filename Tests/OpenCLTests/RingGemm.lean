/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.TensorTypeKernels
import OpenCLTests.RingElementwise
import OpenCLTests.RingReduce
import OpenCLTests.RingGemv

/-!
# `CLScalar.tensorGemm`: the tiled kernel against NumLean's GEMM

For `Float32` and `Complex32` (device tensors made by `Tensor.ofHost`), every case runs
`CLScalar.tensorGemm alpha beta A amap B bmap C cmap` and compares the result with its logical body,
NumLean's generic `ArrayType.tensorGemm` on `Buffer K`, evaluated on the host from the `Tensor.toHost` data
and the host values of `alpha` and `beta`. One case instead compares a fixed deterministic sample of 64
entries with the fold of the spec written out on the host (`acc = 0; acc = acc + A[i, k] * B[k, j]` for `k` in
order, then `alpha * acc + beta * C[i, j]`), which checks the order independently of NumLean's code. The kernel
adds in exactly that order, so the results are expected to be bit-identical; the failing tolerance is that
of `OpenCLTests.RingElementwise`, **2 ulp per float component**, and the bitwise mismatches and the largest
ulp distance are printed.

Shapes (`I×K×J`): `1×1×1`, `17×33×9`, `256³`, `1024³` (full host comparison: the host GEMM is fast
enough, the times are printed), `64×300×50` compared on a sample against the hand-written fold, `5×0×7` (no `k`: `alpha * 0 + beta * C`),
`0×4×7` (no output: no OpenCL call). Row-major operands, transposed (column-major) `A`, `B` and `C`, and
multi-axis groups that do not merge (the pack paths): `is = (2,3)` with a column-major `C` (packs `A` and
`C`: 2 allocations, 4 launches) and `ks = (4,5)` with a column-major `A` (packs `A` and `B`: 2 allocations,
3 launches). `alpha` and `beta` in all four host/pending combinations.

Exact counters (0 syncs, 0 bytes down): exclusive `C`: 1 launch and nothing else (plus the pack copies
above); shared `C`: plus 1 allocation, the original unchanged; host-view `C` / `A`: plus 1 allocation and its
bytes up. Determinism: identical bits under the local-size caps 256, 64, 32 and 1 (tile sizes 16, 8, 4, 1)
and over 10 runs. `measureGemm` prints the GFLOP/s at `1024³` with a final sync, and the host time.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.TensorTypeKernels (rowMajorAt colMajorAt injective_rowMajorAt injective_colMajorAt)
open OpenCLTests.RingElementwise (Ty Comp compUlp compare report hostTensor hostViewTensor allBits pendingScalar ulpDist tolUlp)
open OpenCLTests.RingReduce (mixed mixedC)
open OpenCLTests.RingGemv (GTy)

namespace OpenCLTests.RingGemm

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.RingGemm: {msg}")

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL] [CLRoundingSpec K]

/-- The host value of entry `(i, j)` by the fold of the spec. -/
def specEntry {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    (alpha beta : K) (A : Tensor K (Fin an)) (amap : Layout (.prod is ks) h(an))
    (B : Tensor K (Fin bn)) (bmap : Layout (.prod ks js) h(bn))
    (C : Tensor K (Fin cn)) (cmap : Layout (.prod is js) h(cn)) (i : FinHTuple is) (j : FinHTuple js) : K :=
  Id.run do
    let mut acc : K := 0
    for hk : k in [0:HTuple.numel ks] do
      let kk : FinHTuple ks := IndexType.fromFin ⟨k, hk.upper⟩
      acc := acc + A.atLayout amap (i.prod kk) * B.atLayout bmap (kk.prod j)
    return alpha * acc + beta * C.atLayout cmap (i.prod j)

/-- The sample comparison at `1024³`: 64 entries `(i, j)` against `specEntry`. -/
def compareSample (ty : GTy K) (label : String) {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri}
    {js : Shape rj} {ks : Shape rk} (alpha beta : K) (A : Tensor K (Fin an)) (amap : Layout (.prod is ks) h(an))
    (B : Tensor K (Fin bn)) (bmap : Layout (.prod ks js) h(bn))
    (C : Tensor K (Fin cn)) (cmap : Layout (.prod is js) h(cn)) (got : Buffer K) : IO (Nat × Nat) := do
  let I := HTuple.numel is
  let J := HTuple.numel js
  let g := got.toArray
  let mut mism := 0
  let mut maxUlp := 0
  for t in [0:64] do
    if hi : (t * 7919 + 3) % I < I then
    if hj : (t * 104729 + 11) % J < J then
      let i : FinHTuple is := IndexType.fromFin ⟨(t * 7919 + 3) % I, hi⟩
      let j : FinHTuple js := IndexType.fromFin ⟨(t * 104729 + 11) % J, hj⟩
      let want := ty.comps (specEntry alpha beta A amap B bmap C cmap i j)
      let have_ := ty.comps (g.getD (cmap (i.prod j) : Nat) ty.scalar)
      let mut differs := false
      for c in [0:want.size] do
        if want[c]!.bits != have_[c]!.bits then differs := true
        maxUlp := max maxUlp (compUlp want[c]! have_[c]!)
      if differs then mism := mism + 1
  check (maxUlp ≤ tolUlp) s!"{label}: {mism} sampled entries differ, max {maxUlp} ulp > {tolUlp}"
  return (mism, maxUlp)

/-- One GEMM case with every kind of operand (see the module docstring). -/
def gemmCase (ty : GTy K) (tag : String) {an bn cn : Nat} {ri rj rk : Rank} {is : Shape ri} {js : Shape rj}
    {ks : Shape rk} (amap : Layout (.prod is ks) h(an)) (bmap : Layout (.prod ks js) h(bn))
    (cmap : Layout (.prod is js) h(cn)) (hcmap : cmap.Injective) (launches : Nat) (extraAllocs : Nat := 0)
    (sample : Bool := false) (caps : Bool := false) (noneSaves : Nat := 0) : IO Unit := do
  let label := s!"{ty.label} tensorGemm {tag}"
  let AH := hostTensor ty.gen an 0
  let BH := hostTensor ty.gen bn 5000
  let CH := hostTensor ty.gen cn 9000
  let aH : CL K := OpenCLType.toDevice ty.alpha
  let bH : CL K := OpenCLType.toDevice ty.beta
  let aP ← pendingScalar (KCL := KCL) ty.alpha
  let bP ← pendingScalar (KCL := KCL) ty.beta
  let AD : (CL K)^[an] ← inside Tensor.ofHost AH
  let BD : (CL K)^[bn] ← inside Tensor.ofHost BH
  let C0 : (CL K)^[cn] ← inside Tensor.ofHost CH
  let ABack : Tensor K (Fin an) ← inside Tensor.toHost AD
  let BBack : Tensor K (Fin bn) ← inside Tensor.toHost BD
  let CBack : Tensor K (Fin cn) ← inside Tensor.toHost C0
  let alphaBack : K ← inside OpenCLType.toHost aP
  let betaBack : K ← inside OpenCLType.toHost bP
  let t0 ← IO.monoMsNow
  let expected? : Option (Buffer K) := if sample then none else
    some (ArrayType.tensorGemm (Ks := Buffer K) false false alphaBack (some betaBack) ABack amap.unitBatch BBack
      bmap.unitBatch CBack cmap.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hcmap)).data
  if let some ex := expected? then discard <| inside (fun (b : Buffer K) => b.size) ex
  let t1 ← IO.monoMsNow
  if !sample then IO.println s!"RingGemm: {label}: host ArrayType.tensorGemm on Buffer K took {t1 - t0} ms"
  let cmp (l : String) (got : Buffer K) : IO (Nat × Nat) :=
    match expected? with
    | some ex => compare ty.toTy l got ex
    | none => compareSample ty l alphaBack betaBack ABack amap BBack bmap CBack cmap got
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  -- an unbatched call: the rank-0 batch (`FinHTupleMap.unitBatch`)
  let runWith (conjA conjB : Bool) (alpha : CL K) (beta : Option (CL K)) (A : (CL K)^[an]) (C : (CL K)^[cn]) :
      (CL K)^[cn] :=
    CLScalar.tensorGemm conjA conjB alpha beta A amap.unitBatch BD bmap.unitBatch C cmap.unitBatch
      (FinHTupleMap.Lemmas.injective_unitBatch hcmap)
  let run (alpha beta : CL K) (A : (CL K)^[an]) (C : (CL K)^[cn]) : (CL K)^[cn] :=
    runWith false false alpha (some beta) A C
  -- exclusive `C`, all four combinations of host and pending scalars
  let mut first : Option (Buffer K) := none
  for (sName, alpha, beta) in [("host/host", aH, bH), ("host/pending", aH, bP), ("pending/host", aP, bH),
      ("pending/pending", aP, bP)] do
    let C : (CL K)^[cn] ← inside Tensor.ofHost CH
    let ref ← IO.mkRef (some C)
    let (res?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun C => run alpha beta AD C, none)
    let some res := res? | check false s!"{label}: lost"
    check (d == { kernelLaunches := launches, allocations := extraAllocs })
      s!"{label} {sName}: exclusive counters {repr d}"
    let got := res.data.toBuffer
    report s!"{label} {sName}" (← cmp s!"{label} {sName}" got)
    if first.isNone then first := some got
  let some got := first | check false s!"{label}: no result"
  -- the conjugation flags (no-ops on real scalars) and `beta = none` (`C` not read, so a packed `C` is not
  -- copied in: `noneSaves` launches fewer), against NumLean's GEMM with the same flags
  if !sample then
    for (fName, cA, cB, beta, betaH) in [("conjA", true, false, some bP, some betaBack),
        ("conjB", false, true, some bH, some betaBack), ("beta none", false, false, none, none),
        ("conjA conjB beta none", true, true, none, none)] do
      let exp := (ArrayType.tensorGemm (Ks := Buffer K) cA cB alphaBack betaH ABack amap.unitBatch BBack
        bmap.unitBatch CBack cmap.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hcmap)).data
      let C : (CL K)^[cn] ← inside Tensor.ofHost CH
      let ref ← IO.mkRef (some C)
      let (res?, d) ← OpenCL.withCounters do
        ref.modifyGet fun o => (o.map fun C => runWith cA cB aP beta AD C, none)
      let some res := res? | check false s!"{label} {fName}: lost"
      let l := if beta.isNone && !empty then launches - noneSaves else launches
      check (d == { kernelLaunches := l, allocations := extraAllocs }) s!"{label} {fName}: counters {repr d}"
      report s!"{label} {fName}" (← compare ty.toTy s!"{label} {fName}" res.data.toBuffer exp)
  -- shared `C`
  let CS : (CL K)^[cn] ← inside Tensor.ofHost CH
  let (res, d) ← OpenCL.withCounters (inside (fun (C : (CL K)^[cn]) => run aP bP AD C) CS)
  let expS : OpenCL.Counters := { kernelLaunches := launches, allocations := alloc + extraAllocs }
  check (d == expS) s!"{label}: shared counters {repr d}"
  discard <| cmp s!"{label} shared" res.data.toBuffer
  check (allBits ty.toTy CS.data.toBuffer == allBits ty.toTy CH.data) s!"{label}: shared original changed"
  -- host-view `C`
  let CV : (CL K)^[cn] ← hostViewTensor CH
  let (res, d) ← OpenCL.withCounters (inside (fun (C : (CL K)^[cn]) => run aH bH AD C) CV)
  let upC := if empty then 0 else cn * e
  let expC : OpenCL.Counters := { kernelLaunches := launches, allocations := alloc + extraAllocs, bytesUp := upC }
  check (d == expC) s!"{label}: host-view C counters {repr d}"
  discard <| cmp s!"{label} host-view C" res.data.toBuffer
  -- host-view `A`, exclusive `C`
  let AV : (CL K)^[an] ← hostViewTensor AH
  let C : (CL K)^[cn] ← inside Tensor.ofHost CH
  let ref ← IO.mkRef (some C)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun C => run aH bH AV C, none)
  let some res := res? | check false s!"{label}: lost"
  -- an empty `A` (`K = 0`) is not uploaded
  let upA := if empty then 0 else an * e
  let allocA := if empty || an == 0 then 0 else 1
  let expA : OpenCL.Counters := { kernelLaunches := launches, allocations := allocA + extraAllocs, bytesUp := upA }
  check (d == expA) s!"{label}: host-view A counters {repr d}"
  discard <| cmp s!"{label} host-view A" res.data.toBuffer
  -- determinism: 10 runs, and the local-size caps (tile sizes)
  let bits0 := allBits ty.toTy got
  let fresh : IO (Array UInt64) := do
    let C : (CL K)^[cn] ← inside Tensor.ofHost CH
    let ref ← IO.mkRef (some C)
    let res? ← ref.modifyGet fun o => (o.map fun C => run aP bH AD C, none)
    let some res := res? | throw (IO.userError s!"OpenCLTests.RingGemm: {label}: lost")
    return allBits ty.toTy res.data.toBuffer
  for _ in [0:10] do
    check ((← fresh) == bits0) s!"{label}: repeated runs differ"
  if caps then
    for cap in [256, 64, 32, 1] do
      OpenCL.debugSetLocalSizeCap cap
      let b ← try fresh finally OpenCL.debugSetLocalSizeCap 0
      check (b == bits0) s!"{label}: local-size cap {cap} changes the bits"
    IO.println s!"RingGemm: {label}: identical bits under local-size caps 256, 64, 32, 1 (tile sizes 16, 8, 4, 1)"

/-- Row-major `A : I×K`, `B : K×J`, `C : I×J`. -/
def rowMajorCase (ty : GTy K) (I Kn J : Nat) (launches : Nat) (sample caps : Bool := false) : IO Unit :=
  gemmCase (KCL := KCL) ty s!"{I}x{Kn}x{J} row-major"
    (rowMajorAt (h(I).prod h(Kn)) (I * Kn) 0 (by simp [HTuple.numel]))
    (rowMajorAt (h(Kn).prod h(J)) (Kn * J) 0 (by simp [HTuple.numel]))
    (rowMajorAt (h(I).prod h(J)) (I * J) 0 (by simp [HTuple.numel])) (injective_rowMajorAt _ _ _ _) launches
    (sample := sample) (caps := caps)

/-- Transposed (column-major) `A`, `B` and `C`. -/
def transposedCase (ty : GTy K) (I Kn J : Nat) : IO Unit :=
  gemmCase (KCL := KCL) ty s!"{I}x{Kn}x{J} transposed A, B, C"
    (colMajorAt (h(I).prod h(Kn)) (I * Kn) 0 (by simp [HTuple.numel]))
    (colMajorAt (h(Kn).prod h(J)) (Kn * J) 0 (by simp [HTuple.numel]))
    (colMajorAt (h(I).prod h(J)) (I * J) 0 (by simp [HTuple.numel])) (injective_colMajorAt _ _ _ _) 1

/-- The `k` slices that `c/numleanopencl_gemm.c` (`gemm_splitk`) uses for an `I × J` output with `K` terms (a function
of the shape only): above 1, a split-K GEMM (one more launch and one allocation, the partials) in another order than
NumLean's, checked by the rounding bound. -/
def gemmSplits (I J Kn : Nat) : Nat :=
  let tiles := ((I + 15) / 16) * ((J + 15) / 16)
  if tiles == 0 || tiles ≥ 64 then 1 else
  let s := min 64 ((256 + tiles - 1) / tiles)
  let s := min s (Kn / 1024)
  if s > 1 then s else 1

/-- A split-K GEMM (row-major `A : I×K`, `B : K×J`, `C : I×J`): exact counters (2 launches, the partials), every
entry within the rounding bound `2·γ(K+4)·(|alpha|·Σₖ|A B| + |beta|·|C|)` of NumLean's sequential GEMM, identical
bits over repeated runs and under the local-size caps. -/
def splitKCase (ty : GTy K) (I Kn J : Nat) : IO Unit := do
  let label := s!"{ty.label} tensorGemm {I}x{Kn}x{J} split-K"
  have : Inhabited K := ⟨ty.scalar⟩
  check (gemmSplits I J Kn > 1) s!"{label}: not a split-K shape"
  let amap := rowMajorAt (h(I).prod h(Kn)) (I * Kn) 0 (by simp [HTuple.numel])
  let bmap := rowMajorAt (h(Kn).prod h(J)) (Kn * J) 0 (by simp [HTuple.numel])
  let cmap := rowMajorAt (h(I).prod h(J)) (I * J) 0 (by simp [HTuple.numel])
  let hc : cmap.Injective := injective_rowMajorAt _ _ _ _
  let AH := hostTensor ty.gen (I * Kn) 0
  let BH := hostTensor ty.gen (Kn * J) 5000
  let CH := hostTensor ty.gen (I * J) 9000
  let AD : (CL K)^[I * Kn] ← inside Tensor.ofHost AH
  let BD : (CL K)^[Kn * J] ← inside Tensor.ofHost BH
  let aP ← pendingScalar (KCL := KCL) ty.alpha
  let bH : CL K := OpenCLType.toDevice ty.beta
  let run (C : (CL K)^[I * J]) : (CL K)^[I * J] :=
    CLScalar.tensorGemm false false aP (some bH) AD amap.unitBatch BD bmap.unitBatch C cmap.unitBatch
      (FinHTupleMap.Lemmas.injective_unitBatch hc)
  let fresh : IO (Buffer K × OpenCL.Counters) := do
    let C : (CL K)^[I * J] ← inside Tensor.ofHost CH
    let ref ← IO.mkRef (some C)
    let (res?, d) ← OpenCL.withCounters do ref.modifyGet fun o => (o.map run, none)
    let some res := res? | throw (IO.userError s!"OpenCLTests.RingGemm: {label}: lost")
    return (res.data.toBuffer, d)
  let (got, d) ← fresh
  check (d == { kernelLaunches := 2, allocations := 1 }) s!"{label}: counters {repr d}"
  let seq := (ArrayType.tensorGemm (Ks := Buffer K) false false ty.alpha (some ty.beta) AH amap.unitBatch BH
    bmap.unitBatch CH cmap.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hc)).data
  let g := got.toArray
  let q := seq.toArray
  let a := AH.data.toArray
  let b := BH.data.toArray
  let c := CH.data.toArray
  let ma := OpenCLTests.RingGemv.modulus ty ty.alpha
  let mb := OpenCLTests.RingGemv.modulus ty ty.beta
  let tiny := Float.ofScientific 1175494350822287507968736537222245677819 true 76
  let mut worst := 0.0
  for i in [0:I] do
    for j in [0:J] do
      let mut W := 0.0
      for k in [0:Kn] do
        W := W + OpenCLTests.RingGemv.modulus ty a[i * Kn + k]! * OpenCLTests.RingGemv.modulus ty b[k * J + j]!
      let scale := ma * W + mb * OpenCLTests.RingGemv.modulus ty c[i * J + j]!
      let bound := 2 * OpenCLTests.RingReduce.gamma (Kn + 4) * scale + (Kn + 4).toFloat * (1 + ma) * tiny
      let cg := ty.comps g[i * J + j]!
      let cs := ty.comps q[i * J + j]!
      for t in [0:cg.size] do
        let dlt := (cg[t]!.toFloat - cs[t]!.toFloat).abs
        check (dlt ≤ bound) s!"{label}: ({i}, {j}): |gpu - seq| = {dlt} > {bound}"
        if scale > 0 then worst := max worst (dlt / scale)
  for _ in [0:5] do
    check (allBits ty.toTy (← fresh).1 == allBits ty.toTy got) s!"{label}: repeated runs differ"
  for cap in [256, 64, 32, 1] do
    OpenCL.debugSetLocalSizeCap cap
    let b2 ← try fresh finally OpenCL.debugSetLocalSizeCap 0
    check (allBits ty.toTy b2.1 == allBits ty.toTy got) s!"{label}: local-size cap {cap} changes the bits"
  IO.println s!"RingGemm: {label} ({gemmSplits I J Kn} slices): |gpu - seq| / scale ≤ {worst}, identical bits over runs and caps"

/-- A batched GEMM against NumLean's batched `ArrayType.tensorGemm` (the same fold per entry, so bit for bit), with
the given flags, all on pending `alpha` and host `beta`, exclusive `C`:
* `rowMajor = true`: `A[b] : I×K`, `C[b] : I×J` row-major over `(b, i, ·)`, and `B[b]` row-major or, with
  `sharedB`, one `K×J` matrix shared by the batch (batch stride `0`, `FinHTupleMap.sndMap`). The batch merges to
  one axis: **one launch** (grid dimension 2).
* `rowMajor = false`: the batch is `(2, 3)` and `A` is column-major over all of `(b₁, b₂, i, k)`, so the batch
  does not merge: the host loops over its 6 indices, **6 launches**, no packing (each matrix group is one axis). -/
def batchedCase (ty : GTy K) (rowMajor sharedB : Bool) (I Kn J : Nat) (conjA conjB : Bool) (withBeta : Bool) :
    IO Unit := do
  let nb := 6
  let label := s!"{ty.label} tensorGemm batch {if rowMajor then "6" else "(2,3)"} {I}x{Kn}x{J}" ++
    s!"{if sharedB then " shared B" else ""} conj {conjA} {conjB}{if withBeta then "" else " beta none"}"
  let bs := h(2, 3)
  have hnb : HTuple.numel bs = nb := by decide
  let amap : Layout (bs.prod (h(I).prod h(Kn))) h(nb * (I * Kn)) :=
    if rowMajor then rowMajorAt _ _ 0 (by simp [HTuple.numel, hnb])
    else colMajorAt _ _ 0 (by simp [HTuple.numel, hnb])
  let bmap : Layout (bs.prod (h(Kn).prod h(J))) h(nb * (Kn * J)) :=
    if sharedB then
      (rowMajorAt (h(Kn).prod h(J)) (nb * (Kn * J)) 0 (by simp [HTuple.numel]; omega)).comp
        (FinHTupleMap.sndMap bs (h(Kn).prod h(J)))
    else rowMajorAt _ _ 0 (by simp [HTuple.numel, hnb])
  let cmap : Layout (bs.prod (h(I).prod h(J))) h(nb * (I * J)) := rowMajorAt _ _ 0 (by simp [HTuple.numel, hnb])
  let hc : cmap.Injective := injective_rowMajorAt _ _ _ _
  let AH := hostTensor ty.gen (nb * (I * Kn)) 0
  let BH := hostTensor ty.gen (nb * (Kn * J)) 5000
  let CH := hostTensor ty.gen (nb * (I * J)) 9000
  let AD : (CL K)^[nb * (I * Kn)] ← inside Tensor.ofHost AH
  let BD : (CL K)^[nb * (Kn * J)] ← inside Tensor.ofHost BH
  let aP ← pendingScalar (KCL := KCL) ty.alpha
  let bH : CL K := OpenCLType.toDevice ty.beta
  let alphaBack : K ← inside OpenCLType.toHost aP
  let beta : Option (CL K) := if withBeta then some bH else none
  let betaH : Option K := if withBeta then some ty.beta else none
  let exp := (ArrayType.tensorGemm (Ks := Buffer K) conjA conjB alphaBack betaH AH amap BH bmap CH cmap hc).data
  let C : (CL K)^[nb * (I * J)] ← inside Tensor.ofHost CH
  let ref ← IO.mkRef (some C)
  let (res?, d) ← OpenCL.withCounters do
    ref.modifyGet fun o => (o.map fun C => CLScalar.tensorGemm conjA conjB aP beta AD amap BD bmap C cmap hc, none)
  let some res := res? | check false s!"{label}: lost"
  check (d == { kernelLaunches := if rowMajor then 1 else nb }) s!"{label}: counters {repr d}"
  report label (← compare ty.toTy label res.data.toBuffer exp)

/-- `tensorGemmNew` (a fresh dense row-major output over `(b, i, j)`, not filled) on a row-major batch of 6,
against NumLean's `ArrayType.tensorGemmNew`: 1 launch, 1 allocation, bit for bit. -/
def gemmNewCase (ty : GTy K) (I Kn J : Nat) (conjA conjB : Bool) : IO Unit := do
  let label := s!"{ty.label} tensorGemmNew batch 6 {I}x{Kn}x{J} conj {conjA} {conjB}"
  let amap : Layout (h(6).prod (h(I).prod h(Kn))) h(6 * (I * Kn)) := rowMajorAt _ _ 0 (by simp [HTuple.numel])
  let bmap : Layout (h(6).prod (h(Kn).prod h(J))) h(6 * (Kn * J)) := rowMajorAt _ _ 0 (by simp [HTuple.numel])
  let AH := hostTensor ty.gen (6 * (I * Kn)) 0
  let BH := hostTensor ty.gen (6 * (Kn * J)) 5000
  let AD : (CL K)^[6 * (I * Kn)] ← inside Tensor.ofHost AH
  let BD : (CL K)^[6 * (Kn * J)] ← inside Tensor.ofHost BH
  let aP ← pendingScalar (KCL := KCL) ty.alpha
  let alphaBack : K ← inside OpenCLType.toHost aP
  let exp := (ArrayType.tensorGemmNew (Ks := Buffer K) conjA conjB alphaBack AH amap BH bmap).data
  let (res, d) ← OpenCL.withCounters (inside (fun (A : (CL K)^[6 * (I * Kn)]) =>
    CLScalar.tensorGemmNew conjA conjB aP A amap BD bmap) AD)
  check (d == { kernelLaunches := 1, allocations := 1 }) s!"{label}: counters {repr d}"
  report label (← compare ty.toTy label res.data.toBuffer exp)

/-- All cases for one scalar type. -/
def runType (ty : GTy K) : IO Unit := do
  rowMajorCase (KCL := KCL) ty 1 1 1 1
  rowMajorCase (KCL := KCL) ty 17 33 9 1 (caps := true)
  rowMajorCase (KCL := KCL) ty 256 256 256 1 (caps := true)
  rowMajorCase (KCL := KCL) ty 1024 1024 1024 1
  -- `gemm_rc`'s alignment condition (its float4 reads, `c/numleanopencl_gemm.c`): `A` at offset 1 falls back to
  -- `gemm_reg`, `A` and `B` at offset 4 take `gemm_rc`; the same bits either way
  gemmCase (KCL := KCL) ty "1024x1024x1024 row-major, A at offset 1"
    (rowMajorAt (h(1024).prod h(1024)) (1024 * 1024 + 1) 1 (by simp [HTuple.numel]))
    (rowMajorAt (h(1024).prod h(1024)) (1024 * 1024) 0 (by simp [HTuple.numel]))
    (rowMajorAt (h(1024).prod h(1024)) (1024 * 1024) 0 (by simp [HTuple.numel])) (injective_rowMajorAt _ _ _ _) 1
  gemmCase (KCL := KCL) ty "1024x1024x1024 row-major, A and B at offset 4"
    (rowMajorAt (h(1024).prod h(1024)) (1024 * 1024 + 4) 4 (by simp [HTuple.numel]))
    (rowMajorAt (h(1024).prod h(1024)) (1024 * 1024 + 4) 4 (by simp [HTuple.numel]))
    (rowMajorAt (h(1024).prod h(1024)) (1024 * 1024) 0 (by simp [HTuple.numel])) (injective_rowMajorAt _ _ _ _) 1
  -- `gemm_rg` (`Float32` on GPUs) on shapes that are not multiples of its tiles, `K` not a multiple of 16 (its zero
  -- padding), with each of its three tiles, transposed operands (its `i`-fast and `k`-fast loads) and a batch
  rowMajorCase (KCL := KCL) ty 300 1001 517 1
  rowMajorCase (KCL := KCL) ty 70 37 333 1
  transposedCase (KCL := KCL) ty 200 99 263
  batchedCase (KCL := KCL) ty true false 130 70 129 false false true
  -- the sampled check of the fold order (independent of `ArrayType.tensorGemm`)
  rowMajorCase (KCL := KCL) ty 64 300 50 1 (sample := true)
  rowMajorCase (KCL := KCL) ty 5 0 7 1
  rowMajorCase (KCL := KCL) ty 0 4 7 0
  transposedCase (KCL := KCL) ty 17 33 9
  -- the batch: grid dimension 2 (row-major, a shared `B`) and the host loop (a batch that does not merge)
  for (cA, cB, wb) in [(false, false, true), (true, false, true), (false, true, false), (true, true, false)] do
    batchedCase (KCL := KCL) ty true false 17 33 9 cA cB wb
  batchedCase (KCL := KCL) ty true true 17 33 9 false false true
  batchedCase (KCL := KCL) ty true false 64 64 64 true false true
  batchedCase (KCL := KCL) ty false false 17 33 9 false true true
  batchedCase (KCL := KCL) ty false true 5 7 3 true true false
  gemmNewCase (KCL := KCL) ty 17 33 9 false false
  gemmNewCase (KCL := KCL) ty 64 64 64 true true
  transposedCase (KCL := KCL) ty 256 256 256
  -- transposed `A` only
  gemmCase (KCL := KCL) ty "17x33x9 transposed A"
    (colMajorAt (h(17).prod h(33)) 600 5 (by decide)) (rowMajorAt (h(33).prod h(9)) 297 0 (by decide))
    (rowMajorAt (h(17).prod h(9)) 153 0 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- `is = (2,3)` with a column-major `C`: the `is` group does not merge, `A` and `C` are packed
  gemmCase (KCL := KCL) ty "is (2,3) pack A, C"
    (rowMajorAt (h(2, 3).prod h(10)) 60 0 (by decide)) (rowMajorAt (h(10).prod h(7)) 70 0 (by decide))
    (colMajorAt (h(2, 3).prod h(7)) 42 0 (by decide)) (injective_colMajorAt _ _ _ _) 4 2 (caps := true)
    (noneSaves := 1)
  -- `ks = (4,5)` with a column-major `A`: the `ks` group does not merge, `A` and `B` are packed
  gemmCase (KCL := KCL) ty "ks (4,5) pack A, B"
    (colMajorAt (h(6).prod h(4, 5)) 120 0 (by decide)) (rowMajorAt (h(4, 5).prod h(7)) 140 0 (by decide))
    (rowMajorAt (h(6).prod h(7)) 42 0 (by decide)) (injective_rowMajorAt _ _ _ _) 3 2
  -- split-K: small outputs with a long `k`
  splitKCase (KCL := KCL) ty 8 200000 8
  splitKCase (KCL := KCL) ty 40 30000 24

end Cases

def f32Ty : GTy Float32 :=
  { label := "Float32", comps := fun x => #[.f32 x], gen := mixed, scalar := 1, alpha := 1.37, beta := -0.625 }

def f64Ty : GTy Float64 :=
  { label := "Float64", comps := fun x => #[.f64 x], gen := OpenCLTests.RingReduce.mixed64, scalar := 1,
    alpha := 1.3700000000000001, beta := -0.625 }

def c64Ty : GTy Complex64 :=
  { label := "Complex64", comps := fun z => #[.f64 z.re, .f64 z.im], gen := OpenCLTests.RingReduce.mixedC64,
    scalar := ⟨1, 0⟩, alpha := ⟨0.7500000000000002, -1.25⟩, beta := ⟨-0.5, 0.375⟩ }

def c32Ty : GTy Complex32 :=
  { label := "Complex32", comps := fun z => #[.f32 z.re, .f32 z.im], gen := mixedC, scalar := ⟨1, 0⟩,
    alpha := ⟨0.75, -1.25⟩, beta := ⟨-0.5, 0.375⟩ }

/-- Prints (does not check) the device time of `1024³` with a final sync (reading one element of `C`), the
median of five on fresh exclusive `C`, as GFLOP/s, and the host time of `ArrayType.tensorGemm` at `256³`. -/
def measureGemm : IO Unit := do
  let n := 1024
  let AH : Tensor Float32 (Fin (n * n)) := hostTensor mixed (n * n) 0
  let BH : Tensor Float32 (Fin (n * n)) := hostTensor mixed (n * n) 1
  let CH : Tensor Float32 (Fin (n * n)) := hostTensor mixed (n * n) 2
  let m := rowMajorAt (h(n).prod h(n)) (n * n) 0 (by simp [HTuple.numel])
  let hm : m.Injective := injective_rowMajorAt _ _ _ _
  let A : Tensor CLFloat32 (Fin (n * n)) ← inside Tensor.ofHost AH
  let B : Tensor CLFloat32 (Fin (n * n)) ← inside Tensor.ofHost BH
  let read (C : Tensor CLFloat32 (Fin (n * n))) : IO Unit := do
    let x ← inside (fun (C : Tensor CLFloat32 (Fin (n * n))) => C[(0 : Fin (n * n))]) C
    discard <| inside CLFloat32.toHost x
  let mut ts : Array Float := #[]
  for r in [0:6] do
    let C : Tensor CLFloat32 (Fin (n * n)) ← inside Tensor.ofHost CH
    read C  -- the upload is done before the timing
    let ref ← IO.mkRef (some C)
    let t0 ← IO.monoNanosNow
    let res? ← ref.modifyGet fun o =>
      (o.map fun C => CLScalar.tensorGemm false false (1.25 : CLFloat32) (some (0.5 : CLFloat32)) A m.unitBatch B
        m.unitBatch C m.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hm), none)
    let some res := res? | check false "measure: lost"
    read res
    let t1 ← IO.monoNanosNow
    if r > 0 then ts := ts.push ((t1 - t0).toFloat / 1e6)  -- the first run builds the program
  let t := (ts.qsort (· < ·))[2]!
  let gflops := 2 * (n * n * n).toFloat / (t * 1e6)
  IO.println s!"RingGemm: measure 1024³ Float32: {t} ms with a final sync, {gflops} GFLOP/s"
  -- the host GEMM at 256³
  let k := 256
  let AH2 : Tensor Float32 (Fin (k * k)) := hostTensor mixed (k * k) 0
  let mk := rowMajorAt (h(k).prod h(k)) (k * k) 0 (by simp [HTuple.numel])
  let t2 ← IO.monoNanosNow
  let r ← inside (fun (X : Tensor Float32 (Fin (k * k))) =>
    (ArrayType.tensorGemm (Ks := Buffer Float32) false false 1.25 (some 0.5) X mk.unitBatch X mk.unitBatch X
      mk.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch (injective_rowMajorAt _ _ _ _))).data.size) AH2
  let t3 ← IO.monoNanosNow
  IO.println s!"RingGemm: measure host ArrayType.tensorGemm 256³ Float32: {(t3 - t2).toFloat / 1e6} ms ({r} entries)"

def run : IO Unit := do
  runType (KCL := CLFloat32) f32Ty
  runType (KCL := CLComplex32) c32Ty
  runType (KCL := CLFloat64) f64Ty
  runType (KCL := CLComplex64) c64Ty
  measureGemm
  IO.println "OpenCLTests.RingGemm: ok"

end OpenCLTests.RingGemm
