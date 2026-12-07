/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelOpsUtil
import NumLean.Kernel.Complex.TensorRingOps

/-!
# Complex scalars on the device by generated kernels: `deviceCxRingOps32`, `deviceCxRingOps64`

`NumLean.KernelLang.deviceCxRingOps32 : TensorRingOps (CLBuffer Complex32) CLComplex32` (and `…64`) is NumLean's
`Cx.tensorRingOps` on device buffers: a device buffer of complex scalars is read as the device buffer of their
parts on the same `cl_mem` (`instPairStorageCL32`, `CLBuffer.toPairs`), and every method is launches of the
generated complex kernels through the instances `KernelOps (CL Float32)`, `KernelOps (CL Float64)`.

**Every method, bit for bit**, on small sizes, through row-major and column-major layouts, with every value of
the conjugation flags and with `beta = none` and `beta = some β`:

* against `Cx.tensorRingOps` on host buffers, where the kernels are interpreted (the reference of the driver);
* against **NumLean's host instance** `TensorRingOps (Buffer K) K` (for `Complex64` the native kernels, for
  `Complex32` the generic ones): the generated kernels do the operations of NumLean's specification in its
  order and fuse nothing.

`tensorAxpySelf` is not run (it takes a proof that two layouts into one buffer are disjoint).

**The storage** (`pairs`): `Cx.toPairs` and `Cx.ofPairs` of a device tensor make no allocation, no launch and no
sync, and give the parts and the scalars of the host; an update in place of a complex tensor that the call holds
alone allocates nothing (`tensorAxpy`, `tensorScal`, `tensorMul`: one launch, the buffer of `y`; the placeholder
operand of `Ops.cscal` is a constant, made once per process); when the buffer is held
elsewhere it is copied once and the other holder keeps its contents: also for a buffer that was reinterpreted
while it was shared (two buffer objects on one `cl_mem`).

The counters of one call of every method are printed (`launch counts`): they are what
`docs/performance/device.md` reports.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil (check hasFp64 inside inside2)
open OpenCLTests.KernelOpsUtil (counted counted2)

namespace OpenCLTests.KernelCx

/-- A complex host scalar of the tests: its name, the bits of its parts, and its values from two `Float`s. -/
class TestCx (K : Type) where
  name : String
  bits : K → UInt64 × UInt64
  make : Float → Float → K

instance : TestCx Complex32 := ⟨"Complex32", fun z => (z.re.toBits.toUInt64, z.im.toBits.toUInt64),
  fun x y => ⟨x.toFloat32, y.toFloat32⟩⟩
instance : TestCx Complex64 := ⟨"Complex64", fun z => (z.re.toBits, z.im.toBits), fun x y => ⟨x, y⟩⟩

/-- The number of positions where two arrays of complex scalars differ in their bits. -/
def mism {K : Type} [TestCx K] (a b : Array K) : Nat :=
  if a.size != b.size then a.size + b.size + 1
  else (Array.zipWith (fun x y => if TestCx.bits x == TestCx.bits y then 0 else 1) a b).foldl (· + ·) 0

/-- Deterministic data: the parts in `[-2, 2]`. -/
def gz (K : Type) [TestCx K] (seed i : Nat) : K :=
  let f (j : Nat) : Float := (Float.ofNat (((j + seed) * 7919 + 13) % 4001) - 2000.0) * 0.001
  TestCx.make (f (2 * i)) (f (2 * i + 1 + seed))

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K] [RingOps KCL]
  [Star KCL] [TestCx K]

/-- A host tensor of complex scalars. -/
def vec (n seed : Nat) : Tensor K (Fin n) := Tensor.ofFn fun i => gz K seed i.val

variable {K}

/-- A host tensor on the device, when the action runs. -/
def up {n : Nat} (t : Tensor K (Fin n)) : IO (Tensor KCL (Fin n)) := inside (fun t => Tensor.ofHost t) t

/-- The scalars of a device tensor, downloaded. -/
def down {n : Nat} (t : Tensor KCL (Fin n)) : Array K := (Tensor.toHost t : Tensor K (Fin n)).data.toArray

/-- One comparison: the device against the interpreted kernels and against NumLean's host instance. -/
def cmp (tag what : String) (kernels host dev : Array K) : IO Unit := do
  check (mism kernels dev == 0)
    s!"{tag}: {what}: the device differs from the interpreted kernels: {mism kernels dev} of {dev.size}"
  check (mism host dev == 0)
    s!"{tag}: {what}: the device differs from NumLean's host instance: {mism host dev} of {dev.size}"

/-- The counters of one call, as text. -/
def counts (c : OpenCL.Counters) : String :=
  s!"{c.kernelLaunches} launches, {c.allocations} allocations, {c.hostSyncs} syncs"

variable (K)

/-- `tensorSum`, `tensorDot`, `tensorAxpy`, `tensorScal`, `tensorMul` over a shape. `TK`: the generated kernels
on host buffers (interpreted); `TH`: NumLean's host instance; `TD`: the generated kernels on the device. -/
def vectors (TK TH : TensorRingOps (Buffer K) K) (TD : TensorRingOps (CLBuffer K) KCL) {q : Rank}
    (shape : Shape q) (name : String) (report : Bool) : IO Unit := do
  let tag := s!"Cx {TestCx.name K} {name}"
  let N := shape.numel
  let row : Layout shape h(N) := Layout.rowMajor shape
  let col : Layout shape h(N) := Layout.colMajor shape
  let hrow : row.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  let hcol : col.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap _).1
  let x : Tensor K (Fin N) := vec K N 51
  let y : Tensor K (Fin N) := vec K N 52
  let a : K := TestCx.make 0.731 (-0.417)
  let xd : Tensor KCL (Fin N) ← up x
  let yd : Tensor KCL (Fin N) ← up y
  let ad : KCL := OpenCLType.toDevice a
  let one (xmap ymap : Layout shape h(N)) (hy : ymap.Injective) (lname : String) : IO Unit := do
    cmp tag s!"tensorSum, {lname}" #[TK.tensorSum x xmap] #[TH.tensorSum x xmap]
      #[OpenCLType.toHost (TD.tensorSum xd xmap)]
    cmp tag s!"tensorDot, {lname}" #[TK.tensorDot x xmap y ymap] #[TH.tensorDot x xmap y ymap]
      #[OpenCLType.toHost (TD.tensorDot xd xmap yd ymap)]
    cmp tag s!"tensorAxpy, {lname}" (TK.tensorAxpy a x xmap y ymap hy).data.toArray
      (TH.tensorAxpy a x xmap y ymap hy).data.toArray (down (TD.tensorAxpy ad xd xmap yd ymap hy))
    cmp tag s!"tensorScal, {lname}" (TK.tensorScal a y ymap hy).data.toArray (TH.tensorScal a y ymap hy).data.toArray
      (down (TD.tensorScal ad yd ymap hy))
    cmp tag s!"tensorMul, {lname}" (TK.tensorMul x xmap y ymap hy).data.toArray
      (TH.tensorMul x xmap y ymap hy).data.toArray (down (TD.tensorMul xd xmap yd ymap hy))
  one row row hrow "row/row"
  one col row hrow "col/row"
  one row col hcol "row/col"
  if report then
    -- the counters of one call of every method, with the operands on the device and the updated tensor held
    -- by the call alone
    let (_, cS) ← counted (fun (t : Tensor KCL (Fin N)) => (OpenCLType.toHost (TD.tensorSum t row) : K)) (← up x)
    let (_, cD) ← counted (fun (t : Tensor KCL (Fin N)) => (OpenCLType.toHost (TD.tensorDot t row yd row) : K)) (← up x)
    let (rA, cA) ← counted (fun (t : Tensor KCL (Fin N)) => TD.tensorAxpy ad xd row t row hrow) (← up y)
    let (rC, cC) ← counted (fun (t : Tensor KCL (Fin N)) => TD.tensorScal ad t row hrow) (← up y)
    let (rM, cM) ← counted (fun (t : Tensor KCL (Fin N)) => TD.tensorMul xd row t row hrow) (← up y)
    check (mism (TK.tensorAxpy a x row y row hrow).data.toArray (down rA) == 0) s!"{tag}: tensorAxpy in place differs"
    check (mism (TK.tensorScal a y row hrow).data.toArray (down rC) == 0) s!"{tag}: tensorScal in place differs"
    check (mism (TK.tensorMul x row y row hrow).data.toArray (down rM) == 0) s!"{tag}: tensorMul in place differs"
    for (what, c, allocs) in [("tensorAxpy", cA, 0), ("tensorScal", cC, 0), ("tensorMul", cM, 0)] do
      check (c.kernelLaunches == 1 && c.allocations == allocs && c.hostSyncs == 0)
        s!"{tag}: {what} of a tensor held by the call alone: {counts c}, expected 1 launch, {allocs} \
          allocations, 0 syncs"
    -- the operand `x` is unchanged (it was read through a second buffer object on its memory)
    check (mism x.data.toArray (down xd) == 0) s!"{tag}: an operand changed"
    IO.println s!"Kernel: {tag}: counters of one call (including the read of the result of sum and dot): \
      tensorSum {counts cS}; tensorDot {counts cD}; tensorAxpy {counts cA}; tensorScal {counts cC}; \
      tensorMul {counts cM}"
  IO.println s!"Kernel: {tag}: tensorSum, tensorDot, tensorAxpy, tensorScal, tensorMul: device = interpreted \
    kernels = NumLean's host instance, bit for bit (row- and column-major layouts)"

/-- `tensorGemv` (both values of `conjA`, with and without `beta`), `tensorGemvNew`, `tensorGer`. -/
def matVec (TK TH : TensorRingOps (Buffer K) K) (TD : TensorRingOps (CLBuffer K) KCL) {rr rc : Rank}
    (rows : Shape rr) (cols : Shape rc) (name : String) (report : Bool) : IO Unit := do
  let tag := s!"Cx {TestCx.name K} {name}"
  let xn := cols.numel
  let yn := rows.numel
  let an := (rows.prod cols).numel
  let A : Tensor K (Fin an) := vec K an 53
  let x : Tensor K (Fin xn) := vec K xn 54
  let y : Tensor K (Fin yn) := vec K yn 55
  let a : K := TestCx.make 0.731 (-0.417)
  let Ad : Tensor KCL (Fin an) ← up A
  let xd : Tensor KCL (Fin xn) ← up x
  let yd : Tensor KCL (Fin yn) ← up y
  let ad : KCL := OpenCLType.toDevice a
  let one (amap : Layout (rows.prod cols) h(an)) (hA : amap.Injective) (xmap : Layout cols h(xn))
      (ymap : Layout rows h(yn)) (hy : ymap.Injective) (beta : Option K) (lname : String) : IO Unit := do
    let betaD : Option KCL := beta.map OpenCLType.toDevice
    for conjA in [false, true] do
      let w := s!"{lname}, conjA={conjA}"
      cmp tag s!"tensorGemv, {w}" (TK.tensorGemv conjA a beta A amap x xmap y ymap hy).data.toArray
        (TH.tensorGemv conjA a beta A amap x xmap y ymap hy).data.toArray
        (down (TD.tensorGemv conjA ad betaD Ad amap xd xmap yd ymap hy))
      cmp tag s!"tensorGemvNew, {w}" (TK.tensorGemvNew conjA a A amap x xmap).data.toArray
        (TH.tensorGemvNew conjA a A amap x xmap).data.toArray (down (TD.tensorGemvNew conjA ad Ad amap xd xmap))
    cmp tag s!"tensorGer, {lname}" (TK.tensorGer a y ymap x xmap A amap hA).data.toArray
      (TH.tensorGer a y ymap x xmap A amap hA).data.toArray (down (TD.tensorGer ad yd ymap xd xmap Ad amap hA))
  let rowA : Layout (rows.prod cols) h(an) := Layout.rowMajor _
  let hrowA : rowA.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  let rowX : Layout cols h(xn) := Layout.rowMajor _
  let rowY : Layout rows h(yn) := Layout.rowMajor _
  let hrowY : rowY.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  one rowA hrowA rowX rowY hrowY none "row-major, no beta"
  one rowA hrowA rowX rowY hrowY (some (TestCx.make 1.5 0.25)) "row-major, beta"
  one (Layout.colMajor _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1 (Layout.colMajor _) (Layout.colMajor _)
    (FinHTupleMap.Lemmas.bijective_colMajorMap _).1 (some (TestCx.make 3 (-1))) "column-major, beta"
  if report then
    let (_, cN) ← counted (fun (t : Tensor KCL (Fin xn)) => TD.tensorGemvNew false ad Ad rowA t rowX) (← up x)
    let (_, cG) ← counted (fun (t : Tensor KCL (Fin yn)) => TD.tensorGemv false ad none Ad rowA xd rowX t rowY hrowY)
      (← up y)
    let (_, cB) ← counted (fun (t : Tensor KCL (Fin yn)) =>
      TD.tensorGemv true ad (some ad) Ad rowA xd rowX t rowY hrowY) (← up y)
    let (_, cR) ← counted (fun (t : Tensor KCL (Fin an)) => TD.tensorGer ad yd rowY xd rowX t rowA hrowA) (← up A)
    for (what, c) in [("tensorGemvNew", cN), ("tensorGemv", cG), ("tensorGemv with beta", cB), ("tensorGer", cR)] do
      check (c.hostSyncs == 0 && c.bytesUp == 0) s!"{tag}: {what}: {counts c}, {c.bytesUp} bytes up, expected no sync"
    IO.println s!"Kernel: {tag}: counters of one call: tensorGemvNew {counts cN}; tensorGemv (no beta) \
      {counts cG}; tensorGemv (beta) {counts cB}; tensorGer {counts cR}"
  IO.println s!"Kernel: {tag}: tensorGemv (conjA, beta none/some), tensorGemvNew (conjA), tensorGer: device = \
    interpreted kernels = NumLean's host instance, bit for bit (row- and column-major layouts)"

/-- `tensorGemm` (every value of the conjugation flags, with and without `beta`), `tensorGemmNew`. -/
def matMat (TK TH : TensorRingOps (Buffer K) K) (TD : TensorRingOps (CLBuffer K) KCL) {rb ri rj rk : Rank}
    (bs : Shape rb) (is : Shape ri) (js : Shape rj) (ks : Shape rk) (name : String) (report : Bool) : IO Unit := do
  let tag := s!"Cx {TestCx.name K} {name}"
  let an := (bs.prod (is.prod ks)).numel
  let bn := (bs.prod (ks.prod js)).numel
  let cn := (bs.prod (is.prod js)).numel
  let A : Tensor K (Fin an) := vec K an 56
  let B : Tensor K (Fin bn) := vec K bn 57
  let C : Tensor K (Fin cn) := vec K cn 58
  let a : K := TestCx.make 0.731 (-0.417)
  let Ad : Tensor KCL (Fin an) ← up A
  let Bd : Tensor KCL (Fin bn) ← up B
  let Cd : Tensor KCL (Fin cn) ← up C
  let ad : KCL := OpenCLType.toDevice a
  let one (amap : Layout (bs.prod (is.prod ks)) h(an)) (bmap : Layout (bs.prod (ks.prod js)) h(bn))
      (cmap : Layout (bs.prod (is.prod js)) h(cn)) (hc : cmap.Injective) (beta : Option K) (lname : String) :
      IO Unit := do
    let betaD : Option KCL := beta.map OpenCLType.toDevice
    for (conjA, conjB) in [(false, false), (true, false), (false, true), (true, true)] do
      let w := s!"{lname}, conjA={conjA}, conjB={conjB}"
      cmp tag s!"tensorGemm, {w}" (TK.tensorGemm conjA conjB a beta A amap B bmap C cmap hc).data.toArray
        (TH.tensorGemm conjA conjB a beta A amap B bmap C cmap hc).data.toArray
        (down (TD.tensorGemm conjA conjB ad betaD Ad amap Bd bmap Cd cmap hc))
      cmp tag s!"tensorGemmNew, {w}" (TK.tensorGemmNew conjA conjB a A amap B bmap).data.toArray
        (TH.tensorGemmNew conjA conjB a A amap B bmap).data.toArray
        (down (TD.tensorGemmNew conjA conjB ad Ad amap Bd bmap))
  let rowC : Layout (bs.prod (is.prod js)) h(cn) := Layout.rowMajor _
  let hrowC : rowC.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  one (Layout.rowMajor _) (Layout.rowMajor _) rowC hrowC none "row-major, no beta"
  one (Layout.rowMajor _) (Layout.rowMajor _) rowC hrowC (some (TestCx.make 1.5 0.25)) "row-major, beta"
  one (Layout.colMajor _) (Layout.rowMajor _) (Layout.colMajor _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1
    (some (TestCx.make (-2) 0.5)) "A and C column-major, beta"
  if report then
    let (_, cN) ← counted (fun (t : Tensor KCL (Fin bn)) =>
      TD.tensorGemmNew false false ad Ad (Layout.rowMajor _) t (Layout.rowMajor _)) (← up B)
    let (_, cG) ← counted (fun (t : Tensor KCL (Fin cn)) =>
      TD.tensorGemm false false ad none Ad (Layout.rowMajor _) Bd (Layout.rowMajor _) t rowC hrowC) (← up C)
    let (_, cB) ← counted (fun (t : Tensor KCL (Fin cn)) =>
      TD.tensorGemm true true ad (some ad) Ad (Layout.rowMajor _) Bd (Layout.rowMajor _) t rowC hrowC) (← up C)
    for (what, c) in [("tensorGemmNew", cN), ("tensorGemm", cG), ("tensorGemm with beta", cB)] do
      check (c.hostSyncs == 0 && c.bytesUp == 0) s!"{tag}: {what}: {counts c}, {c.bytesUp} bytes up, expected no sync"
    IO.println s!"Kernel: {tag}: counters of one call: tensorGemmNew {counts cN}; tensorGemm (no beta) \
      {counts cG}; tensorGemm (beta) {counts cB}"
  IO.println s!"Kernel: {tag}: tensorGemm (conjA, conjB, beta none/some), tensorGemmNew: device = interpreted \
    kernels = NumLean's host instance, bit for bit (row- and column-major layouts)"

end

/-- **The storage**: a device buffer of complex scalars read as the device buffer of its parts, on the same
memory, for `Complex32`. -/
def pairs32 : IO Unit := do
  let n := 300
  let z : Tensor Complex32 (Fin n) := vec Complex32 n 61
  let zd : Tensor CLComplex32 (Fin n) ← up z
  -- the parts of a tensor that is held elsewhere: a second buffer object on the same memory
  let (p, c1) ← counted (fun (_ : Unit) => (Cx.toPairs zd : Tensor (SmallTensor CLFloat32 h(2)) (Fin n))) ()
  check (c1.kernelLaunches == 0 && c1.allocations == 0 && c1.hostSyncs == 0 && c1.bytesUp == 0)
    s!"Cx.toPairs of a shared device tensor: {counts c1}, {c1.bytesUp} bytes up, expected nothing"
  let parts : Array Float32 := (Tensor.toHost p : Tensor (SmallTensor Float32 h(2)) (Fin n)).data.toArray
  let want : Array Float32 := z.data.toArray.flatMap fun w => #[w.re, w.im]
  check (parts.size == 2 * n && (Array.zipWith (fun a b => a.toBits == b.toBits) parts want).all id)
    "Cx.toPairs of a device tensor does not hold the parts of the host tensor"
  -- back: the complex tensor of the parts (held by the call alone: the same object)
  let (z2, c2) ← counted (fun (t : Tensor (SmallTensor CLFloat32 h(2)) (Fin n)) =>
    (Cx.ofPairs t : Tensor CLComplex32 (Fin n))) p
  check (c2.kernelLaunches == 0 && c2.allocations == 0 && c2.hostSyncs == 0 && c2.bytesUp == 0)
    s!"Cx.ofPairs of a device tensor: {counts c2}, {c2.bytesUp} bytes up, expected nothing"
  check (mism z.data.toArray (down z2) == 0) "Cx.ofPairs (Cx.toPairs z) is not z on the device"
  -- two buffer objects on one memory: an update in place of one of them copies it, the other keeps its contents
  let T : TensorRingOps (CLBuffer Complex32) CLComplex32 := deviceCxRingOps32
  let id := Layout.id h(n)
  let hid : id.Injective := Layout.Lemmas.injective_id _
  let a : CLComplex32 := OpenCLType.toDevice (TestCx.make 0.5 0.25 : Complex32)
  -- (the first `tensorScal` of the process makes the placeholder operand of `Ops.cscal`, a constant: warm up)
  let _ ← counted (fun (t : Tensor CLComplex32 (Fin n)) => T.tensorScal a t id hid) (← up z)
  let (s, c3) ← counted (fun (t : Tensor CLComplex32 (Fin n)) => T.tensorScal a t id hid) z2
  check (c3.kernelLaunches == 1 && c3.allocations == 1 && c3.hostSyncs == 0)
    s!"tensorScal of a tensor whose memory another buffer object holds: {counts c3}, expected 1 launch, 1 \
      allocation (the copy), 0 syncs"
  check (mism z.data.toArray (down zd) == 0)
    "an update in place of a reinterpreted buffer changed the tensor it was made from"
  let host : TensorRingOps (Buffer Complex32) Complex32 := inferInstance
  check (mism (host.tensorScal (TestCx.make 0.5 0.25) z id hid).data.toArray (down s) == 0)
    "tensorScal of a reinterpreted buffer differs from the host"
  IO.println "Kernel: Cx storage: Cx.toPairs / Cx.ofPairs of a device tensor: the same cl_mem (0 allocations, 0 \
    launches, 0 syncs), the parts and the scalars of the host; an update of a buffer whose memory another buffer \
    object holds copies it once, and the other keeps its contents"

/-- The checks at `Complex32`. -/
def run32 : IO Unit := do
  let TK : TensorRingOps (Buffer Complex32) Complex32 := Cx.tensorRingOps (R := Float32)
  let TH : TensorRingOps (Buffer Complex32) Complex32 := inferInstance
  let TD : TensorRingOps (CLBuffer Complex32) CLComplex32 := deviceCxRingOps32
  vectors Complex32 TK TH TD h(300) "h(300)" true
  vectors Complex32 TK TH TD h(4, 5) "h(4, 5)" false
  vectors Complex32 TK TH TD h(2, 3, 4) "h(2, 3, 4)" false
  matVec Complex32 TK TH TD h(5) h(7) "5 x 7" true
  matVec Complex32 TK TH TD h(3, 4) h(5, 2) "(3, 4) x (5, 2)" false
  matMat Complex32 TK TH TD h(1) h(3) h(5) h(4) "1 x (3 x 4) (4 x 5)" true
  matMat Complex32 TK TH TD h(2) h(3) h(5) h(4) "2 x (3 x 4) (4 x 5)" false
  matMat Complex32 TK TH TD h(2, 2) h(2, 3) h(5) h(2, 2) "(2, 2) x ((2, 3) x (2, 2)) ((2, 2) x 5)" false

/-- The checks at `Complex64`. -/
def run64 : IO Unit := do
  let TK : TensorRingOps (Buffer Complex64) Complex64 := Cx.tensorRingOps (R := Float64)
  let TH : TensorRingOps (Buffer Complex64) Complex64 := inferInstance
  let TD : TensorRingOps (CLBuffer Complex64) CLComplex64 := deviceCxRingOps64
  vectors Complex64 TK TH TD h(300) "h(300)" true
  vectors Complex64 TK TH TD h(4, 5) "h(4, 5)" false
  vectors Complex64 TK TH TD h(2, 3, 4) "h(2, 3, 4)" false
  matVec Complex64 TK TH TD h(5) h(7) "5 x 7" true
  matVec Complex64 TK TH TD h(3, 4) h(5, 2) "(3, 4) x (5, 2)" false
  matMat Complex64 TK TH TD h(1) h(3) h(5) h(4) "1 x (3 x 4) (4 x 5)" true
  matMat Complex64 TK TH TD h(2) h(3) h(5) h(4) "2 x (3 x 4) (4 x 5)" false
  matMat Complex64 TK TH TD h(2, 2) h(2, 3) h(5) h(2, 2) "(2, 2) x ((2, 3) x (2, 2)) ((2, 2) x 5)" false

def run : IO Unit := do
  pairs32
  run32
  if ← hasFp64 then run64
  else IO.println "Kernel: Complex64 skipped (the device has no double precision)"

end OpenCLTests.KernelCx
