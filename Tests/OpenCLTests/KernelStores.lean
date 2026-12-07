/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil

/-!
# Store kernels: work items that write to computed locations, on the device

The device half of NumLean's `Tests/Kernel/Run/Stores.lean` (`reverse`, its proof of independence and `reverseT`
are copied from there, because NumLean's tests cannot be imported), with what the old device test compared.

* `reverse` (`out[n - 1 - gid] := x[gid]`, the destination is a formula): one launch against the interpreter on
  host tensors, **bit for bit**, at `Float32` and `Float64`: into an output of the length of the input, into a
  longer and into a shorter one (stores outside the output are dropped), and with more work items than entries
  (loads outside the input, negative destinations).
* `scatterIdx` (`out[idx[gid]] := 2 x[gid] + gid`, the destination is read from a buffer of integers): a
  permutation scatter of `n` work items into `m > n` locations with initial contents, with the index stored in
  32 and in 64 bits, with indices outside the output (negative, and beyond its end), with loads outside `x`; and
  at the size of the old test (90000 into 100003) against a loop in plain Lean.
* `csrFill` (several stores per work item: the row `gid` fills the slots `rowptr[gid] … rowptr[gid + 1] - 1` of
  the value array of a CSR matrix): rows of 0, 3 or 5 entries, 7 locations outside the rows keep their contents;
  against the interpreter and against a loop in plain Lean.
* The instance: `reverseT` (`StoreKernel.run` with its proof of independence) at the host scalar and at the device
  scalar, also with the input tensor as the initial contents (the input is unchanged).
* The counters, where the output of a launch comes from: an exclusively held `init` and the index on the device:
  1 launch, 0 allocations, 0 bytes up, 0 syncs; an `init` that is used again: 1 allocation, and `init` keeps its
  contents; the index as a host buffer: uploaded by the launch (1 allocation, its bytes up).

Not ported (not in NumLean): `StoreKernel.scatter` and `StoreKernel.rows` with the certified index structures
`InjIdx` and `RowPtr` and their checkers. `scatterIdx` and `csrFill` are the same launches written as plain store
kernels; they are launched without a proof of independence (`Kernel.runUnchecked`, through the harness), which is
what the certificates gave.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelStores

/-! ### The kernels -/

/-- `out[n - 1 - gid] := x[gid]` over `n = len(x)` work items: the destination is a formula. -/
def reverse : StoreKernel where
  sig := { params := [], bufs := [.real] }
  count := .ret (.litInt 1)
  dest := .ret (.ibin .sub (.ibin .sub (.len .here) (.litInt 1)) .gid)
  val := (kernel% (slot loc : int) [x] => return x[gid]).body

/-- `out[idx[gid]] := 2 x[gid] + gid`: the destination is read from a buffer of integers. -/
def scatterIdx : StoreKernel where
  sig := { params := [], bufs := [.int, .real] }
  count := .ret (.litInt 1)
  dest := .ret (.load .here .gid)
  val := (kernel% (slot loc : int) [idx : int, x] => return 2.0 * x[gid] + real(gid)).body

/-- The value array of a CSR matrix, row by row: the row `gid` has the slots `rowptr[gid] … rowptr[gid + 1] - 1`,
and the entry in the slot `slot` (at the position `loc` of the value array) is a formula of the column there. -/
def csrFill : StoreKernel where
  sig := { params := [.real], bufs := [.int, .int, .real] }
  count := .ret (.ibin .sub (.load .here (.ibin .add .gid (.litInt 1))) (.load .here .gid))
  dest := .ret (.ibin .add (.load .here .gid) (.param .here))
  val := (kernel% (slot loc : int) (scale : real) [rowptr : int, col : int, w] =>
    let c := col[loc]
    return select(c == gid, 2.5 * w[gid], scale * (w[gid] + w[c]) + real(slot))).body

section

variable {R Rs : Type} [ROps R] {Rt : {r : NumLean.Tensor.Rank} → NumLean.Tensor.Shape r → Type}
  [NumLean.SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- The reversal is independent in every launch: the destination `len - 1 - gid` determines `gid`. -/
theorem reverse_independent {n : Nat} (x : R^[n]) (m : Nat) :
    reverse.Independent () (Ins.views reverse.sig.bufs ((↑x, ()) : Ins R [.real])) n m := by
  apply StoreKernel.Lemmas.independent_of_inj
  intro i s i' s' _ hs _ hs' _ e
  have hc : ∀ j, reverse.countAt () (Ins.views reverse.sig.bufs ((↑x, ()) : Ins R [.real])) n j = 1 := fun _ => rfl
  have hd : ∀ j t, reverse.destAt () (Ins.views reverse.sig.bufs ((↑x, ()) : Ins R [.real])) n j t
      = (n : Int) - 1 - (j : Int) := fun _ _ => rfl
  rw [hc] at hs hs'
  rw [hd, hd] at e
  omega

/-- The reversal as a function on tensors, in every model (host, reals, device). -/
def reverseT [KernelOps R] {n : Nat} (x : R^[n]) (init : R^[n]) : R^[n] :=
  reverse.run () ((↑x, ()) : Ins R [.real]) n init (reverse_independent x n)

end

/-! ### The data -/

/-- The index of the permutation scatter: `n` different locations of `m` (for `m` prime to 7919). -/
def permIdx (n m : Nat) : Tensor Int32 (Fin n) := Tensor.ofFn fun i => Int32.ofNat ((i.val * 7919 + 4242) % m)

/-- The rows of the CSR test: 0, 3 or 5 columns. -/
def csrRows (rowsN : Nat) : Array (Array Nat) := Array.ofFn fun (i : Fin rowsN) =>
  if i.val % 11 == 5 then #[]
  else #[(i.val + rowsN - 1) % rowsN, i.val, (i.val + 1) % rowsN] ++
    (if i.val % 7 == 0 then #[(i.val * 37 + 11) % rowsN, (i.val * 5 + 3) % rowsN] else #[])

/-- The row pointer of the rows: the first row starts at 3. -/
def csrRowPtr (rows : Array (Array Nat)) : Array Int32 :=
  (rows.foldl (fun (acc : Array Nat) r => acc.push (acc.back! + r.size)) #[3]).map fun (k : Nat) => Int32.ofNat k

/-- The columns: 3 locations before the first row and 4 after the last, which no row owns. -/
def csrCols (rows : Array (Array Nat)) : Array Int32 :=
  (Array.replicate 3 (0 : Int32)) ++ (rows.flatMap fun r => r.map fun cc => Int32.ofNat cc) ++ Array.replicate 4 (0 : Int32)

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
  [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]

/-! ### Plain Lean references -/

def scatterRef (idx : Array Int32) (x init : Array K) : Array K := Id.run do
  let z : K := TestReal.ofFloat 0
  let mut out := init
  for i in [0:idx.size] do
    out := out.setIfInBounds idx[i]!.toInt.toNat (TestReal.ofFloat 2.0 * x.getD i z + TestReal.ofFloat (Float.ofNat i))
  return out

def csrRef (rowptr col : Array Int32) (w init : Array K) (scale : K) : Array K := Id.run do
  let z : K := TestReal.ofFloat 0
  let mut out := init
  for i in [0:rowptr.size - 1] do
    let lo := rowptr[i]!.toInt.toNat
    for s in [0:rowptr[i + 1]!.toInt.toNat - lo] do
      let c := col[lo + s]!.toInt.toNat
      out := out.setIfInBounds (lo + s)
        (if c == i then TestReal.ofFloat 2.5 * w.getD i z else scale * (w.getD i z + w.getD c z) + TestReal.ofFloat (Float.ofNat s))
  return out

/-! ### The launches -/

/-- A host tensor of 32-bit integers as a buffer of integers with the checked range `[lo, hi]`
(`AnyBuf.ofInt32In?`): the integer analysis of a launch works with that range. -/
def ranged {n : Nat} (t : Tensor Int32 (Fin n)) (lo hi : Int) : IO (AnyBuf K .int) :=
  match AnyBuf.ofInt32In? (R := K) t lo hi with
  | some b => pure b
  | none => throw (IO.userError s!"OpenCLTests.KernelStores: an integer is outside [{lo}, {hi}]")

/-- **The store kernels as one launch**, against the interpreter, at one precision. -/
def launches : IO Unit := do
  let w32 : Want := .code .i32
  -- `reverse`: the output as long as the input, longer, shorter; more work items than entries
  let x : Tensor K (Fin 50) := vec 50 (g K 1)
  checkLaunch "reverse" reverse.toKernel () (↑x, ()) [50] (vec 50 (g K 2)) w32
  checkLaunch "reverse_long" reverse.toKernel () (↑x, ()) [50] (vec 70 (g K 2)) w32
  checkLaunch "reverse_short" reverse.toKernel () (↑x, ()) [50] (vec 30 (g K 2)) w32
  checkLaunch "reverse_items" reverse.toKernel () (↑x, ()) [64] (vec 50 (g K 2)) w32
  checkLaunch "reverse_few" reverse.toKernel () (↑x, ()) [20] (vec 50 (g K 2)) w32
  -- `scatterIdx`: a permutation scatter, `n` work items into `m > n` locations with initial contents
  let (n, m) := (900, 1003)
  let idx32 : Tensor Int32 (Fin n) := permIdx n m
  let idx64 : Tensor Int64 (Fin n) := Tensor.ofFn fun i => Int64.ofNat ((i.val * 7919 + 4242) % m)
  let xs : Tensor K (Fin n) := vec n (g K 3)
  let init : Tensor K (Fin m) := vec m fun i => TestReal.ofFloat 100.0 + g K 55 i
  -- the index with its checked range `[0, m - 1]`: 32-bit integers; with the range of its storage type: 64-bit
  -- integers; stored in 64 bits with no narrower range: the semantics
  let idxR ← ranged K idx32 0 (m - 1)
  checkLaunch "scatterIdx" scatterIdx.toKernel () (idxR, ↑xs, ()) [n] init w32
  checkLaunch "scatterIdx_norange" scatterIdx.toKernel () (AnyBuf.ofInt32 idx32, ↑xs, ()) [n] init (.code .i64)
  checkLaunch "scatterIdx_i64buf" scatterIdx.toKernel () (AnyBuf.ofInt64 idx64, ↑xs, ()) [n] init
  -- indices outside the output: negative ones, and ones beyond its end; an output shorter than the index names
  let idxOut : Tensor Int32 (Fin n) := Tensor.ofFn fun i =>
    if i.val % 13 == 4 then Int32.ofInt (-1 - (i.val : Int)) else if i.val % 17 == 3 then Int32.ofNat (m + i.val)
    else Int32.ofNat ((i.val * 7919 + 4242) % m)
  let idxOutR ← ranged K idxOut (-(n : Int)) (m + n)
  checkLaunch "scatterIdx_outside" scatterIdx.toKernel () (idxOutR, ↑xs, ()) [n] init w32
  checkLaunch "scatterIdx_short" scatterIdx.toKernel () (idxR, ↑xs, ()) [n] (vec 500 (g K 4)) w32
  -- loads outside `x` (it has fewer entries than there are work items)
  checkLaunch "scatterIdx_loads" scatterIdx.toKernel () (idxR, ↑(vec 700 (g K 3)), ()) [n] init w32
  -- `csrFill`: several stores per work item
  let rowsN := 300
  let rows := csrRows rowsN
  let nnz := rows.foldl (fun s r => s + r.size) 0
  let mv := nnz + 7
  let rowptrA := csrRowPtr rows
  let colA := csrCols rows
  let rowptr : Tensor Int32 (Fin (rowsN + 1)) := Tensor.ofFn fun i => rowptrA[i.val]!
  let col : Tensor Int32 (Fin mv) := Tensor.ofFn fun i => colA[i.val]!
  let w : Tensor K (Fin rowsN) := vec rowsN (g K 21)
  let initV : Tensor K (Fin mv) := vec mv fun i => TestReal.ofFloat (-7.0 - Float.ofNat i)
  let scale : K := TestReal.ofFloat 0.375
  let rp ← ranged K rowptr 0 mv
  let cl ← ranged K col 0 (rowsN - 1)
  checkLaunch "csrFill" csrFill.toKernel (scale, ()) (rp, cl, ↑w, ()) [rowsN] initV w32
  checkLaunch "csrFill_norange" csrFill.toKernel (scale, ()) (AnyBuf.ofInt32 rowptr, AnyBuf.ofInt32 col, ↑w, ()) [rowsN] initV
  -- a shorter value array (the last rows store outside), and more work items than rows (pointers read outside)
  checkLaunch "csrFill_short" csrFill.toKernel (scale, ()) (rp, cl, ↑w, ())
    [rowsN] (vec (mv - 200) (g K 5)) w32
  checkLaunch "csrFill_items" csrFill.toKernel (scale, ()) (rp, cl, ↑w, ())
    [rowsN + 9] initV w32

/-- **The launches of the old test, at its sizes**, against the interpreter and against loops in plain Lean. -/
def large : IO Unit := do
  let w32 : Want := .code .i32
  let (n, m) := (90000, 100003)
  let idxT : Tensor Int32 (Fin n) := permIdx n m
  let x : Tensor K (Fin n) := vec n (g K 3)
  let init : Tensor K (Fin m) := vec m fun i => TestReal.ofFloat 100.0 + g K 55 i
  let ref := scatterRef K idxT.data.toArray x.data.toArray init.data.toArray
  let host := (scatterIdx.toKernel.evalTensor () ((AnyBuf.ofInt32 idxT, ↑x, ()) : Ins K [.int, .real]) [n] init).data.toArray
  check (mism host ref == 0) s!"scatterIdx {TestReal.name K}: the interpreter differs from the plain Lean loop"
  let untouched := (Array.zipWith (fun a b => if TestReal.bits a == TestReal.bits b then 1 else 0) ref init.data.toArray).foldl (· + ·) 0
  check (untouched == m - n) s!"scatterIdx: {untouched} locations kept their initial value, expected {m - n}"
  checkLaunch "scatterIdx_large" scatterIdx.toKernel () (← ranged K idxT 0 (m - 1), ↑x, ()) [n] init w32
  IO.println s!"Kernel: scatterIdx {TestReal.name K}: {n} work items into {m} locations, {m - n} keep their \
    initial value: device = interpreter = plain Lean loop, bit for bit"
  let rowsN := 3000
  let rows := csrRows rowsN
  let nnz := rows.foldl (fun s r => s + r.size) 0
  let mv := nnz + 7
  let rowptrA := csrRowPtr rows
  let colA := csrCols rows
  let rowptr : Tensor Int32 (Fin (rowsN + 1)) := Tensor.ofFn fun i => rowptrA[i.val]!
  let col : Tensor Int32 (Fin mv) := Tensor.ofFn fun i => colA[i.val]!
  let w : Tensor K (Fin rowsN) := vec rowsN (g K 21)
  let initV : Tensor K (Fin mv) := vec mv fun i => TestReal.ofFloat (-7.0 - Float.ofNat i)
  let scale : K := TestReal.ofFloat 0.375
  let refV := csrRef K rowptrA colA w.data.toArray initV.data.toArray scale
  let hostV := (csrFill.toKernel.evalTensor (scale, ())
    ((AnyBuf.ofInt32 rowptr, AnyBuf.ofInt32 col, ↑w, ()) : Ins K [.int, .int, .real]) [rowsN] initV).data.toArray
  check (mism hostV refV == 0) s!"csrFill {TestReal.name K}: the interpreter differs from the plain Lean loop"
  let keptV := (Array.zipWith (fun a b => if TestReal.bits a == TestReal.bits b then 1 else 0) refV initV.data.toArray).foldl (· + ·) 0
  check (keptV == 7) s!"csrFill: {keptV} locations kept their initial value, expected 7"
  checkLaunch "csrFill_large" csrFill.toKernel (scale, ()) (← ranged K rowptr 0 mv, ← ranged K col 0 (rowsN - 1), ↑w, ())
    [rowsN] initV w32
  IO.println s!"Kernel: csrFill {TestReal.name K}: {rowsN} rows of 0, 3 or 5 entries, {nnz} entries, 7 locations \
    outside the rows keep their initial value: device = interpreter = plain Lean loop, bit for bit"

/-- **Where the output of a launch comes from**: the counters of the scatter. With `strict`, a launch that holds
the buffer of `init` alone must allocate nothing (what `NumLeanOpenCL/Kernel/Run.lean` documents; see
`runStrict`). -/
def counts (strict : Bool) : IO Unit := do
  let (n, m) := (900, 1003)
  let idxT : Tensor Int32 (Fin n) := permIdx n m
  let x : Tensor K (Fin n) := vec n (g K 3)
  let init : Tensor K (Fin m) := vec m fun i => TestReal.ofFloat 100.0 + g K 55 i
  let k := scatterIdx.toKernel
  let want := (k.evalTensor () ((AnyBuf.ofInt32 idxT, ↑x, ()) : Ins K [.int, .real]) [n] init).data.toArray
  let arr (t : Tensor KCL (Fin m)) : Array K := (Tensor.toHost t : Tensor K (Fin m)).data.toArray
  let up (t : Tensor K (Fin m)) : IO (Tensor KCL (Fin m)) := inside (fun t => (Tensor.ofHost t : Tensor KCL (Fin m))) t
  -- the index and `x` on the device before the launches
  let insD ← inside (fun (i : Ins K [.int, .real]) => (Ins.toDevice [.int, .real] i : Ins KCL [.int, .real]))
    (← ranged K idxT 0 (m - 1), ↑x, ())
  -- an exclusively held `init`, the index on the device
  let i1 ← up init
  let c0 ← OpenCL.counters
  let d1 ← inside (fun (i : Tensor KCL (Fin m)) => devRun k () insD [n] i) i1
  let ex := (← OpenCL.counters) - c0
  check (mism want (arr d1) == 0) s!"scatterIdx {TestReal.name K}, an exclusive init: differs ({firstDiff want (arr d1)})"
  check (ex.kernelLaunches == 1 && (!strict || ex.allocations == 0) && ex.bytesUp == 0 && ex.hostSyncs == 0)
    s!"scatterIdx {TestReal.name K}, an exclusive init and the index on the device: {ex.kernelLaunches} launches, \
      {ex.allocations} allocations, {ex.bytesUp} bytes up, {ex.hostSyncs} syncs, expected 1, 0, 0, 0"
  -- `init` used again after the launch: the launch copies it on the device, and `init` is unchanged
  let i2 : Tensor KCL (Fin m) := Tensor.ofHost init
  let _ ← inside (fun (t : Tensor KCL (Fin m)) => (arr t).size) i2
  let c2 ← OpenCL.counters
  let d2 ← inside (fun (i : Tensor KCL (Fin m)) => devRun k () insD [n] i) i2
  let sh := (← OpenCL.counters) - c2
  check (mism want (arr d2) == 0) s!"scatterIdx {TestReal.name K}, a shared init: differs ({firstDiff want (arr d2)})"
  check (mism (arr i2) init.data.toArray == 0) s!"scatterIdx {TestReal.name K}, a shared init: init was changed"
  check (sh.kernelLaunches == 1 && sh.allocations == 1 && sh.bytesUp == 0 && sh.hostSyncs == 0)
    s!"scatterIdx {TestReal.name K}, a shared init: {sh.kernelLaunches} launches, {sh.allocations} allocations, \
      {sh.bytesUp} bytes up, {sh.hostSyncs} syncs, expected 1, 1, 0, 0"
  -- the index as a host buffer: uploaded by the launch
  let i3 ← up init
  let xD ← inside (fun (t : Tensor K (Fin n)) => (Tensor.ofHost t : Tensor KCL (Fin n))) x
  let some idxH := (AnyBuf.ofInt32In? idxT 0 (m - 1) : Option (AnyBuf KCL .int))
    | throw (IO.userError "OpenCLTests.KernelStores: an index is outside the output")
  let insH : Ins KCL [.int, .real] := (idxH, ↑xD, ())
  let c4 ← OpenCL.counters
  let d3 ← inside (fun (i : Tensor KCL (Fin m)) => devRun k () insH [n] i) i3
  let hi := (← OpenCL.counters) - c4
  check (mism want (arr d3) == 0) s!"scatterIdx {TestReal.name K}, a host index: differs ({firstDiff want (arr d3)})"
  check (hi.kernelLaunches == 1 && hi.allocations == ex.allocations + 1 && hi.bytesUp == 4 * n && hi.hostSyncs == 0)
    s!"scatterIdx {TestReal.name K}, a host index: {hi.kernelLaunches} launches, {hi.allocations} allocations, \
      {hi.bytesUp} bytes up, {hi.hostSyncs} syncs, expected 1, {ex.allocations + 1} (one more than with the index \
      on the device), {4 * n}, 0"
  IO.println s!"Kernel: scatterIdx {TestReal.name K}: the launch stores into the buffer of init. An exclusive init, \
    the index on the device: {ex.kernelLaunches} launch, {ex.allocations} allocations, {ex.bytesUp} bytes up. init \
    used again: {sh.kernelLaunches} launch, {sh.allocations} allocation, init unchanged. The index as a host \
    buffer: {hi.allocations} allocation, {hi.bytesUp} bytes up"

variable [KernelOps K] [KernelOps KCL]

/-- **The instance**: `reverseT` at the host scalar and at the device scalar. `strict` as in `counts`. -/
def instances (strict : Bool) : IO Unit := do
  let nr := 5000
  let xr : Tensor K (Fin nr) := vec nr (g K 9)
  let init : Tensor K (Fin nr) := vec nr (g K 10)
  let refR := xr.data.toArray.reverse
  let arr (t : Tensor KCL (Fin nr)) : Array K := (Tensor.toHost t : Tensor K (Fin nr)).data.toArray
  check (mism (reverseT xr init).data.toArray refR == 0) s!"reverse {TestReal.name K}: the host differs from the reversed array"
  let xrD : Tensor KCL (Fin nr) := Tensor.ofHost xr
  let d0 : Tensor KCL (Fin nr) := reverseT xrD (Tensor.ofHost init)
  check (mism (arr d0) refR == 0) s!"reverse {TestReal.name K}: the device differs from the reversed array ({firstDiff refR (arr d0)})"
  -- the input tensor is also the initial contents
  let dr : Tensor KCL (Fin nr) := reverseT xrD xrD
  check (mism (reverseT xr xr).data.toArray refR == 0) s!"reverse {TestReal.name K} with init = input: the host differs"
  check (mism (arr dr) refR == 0)
    s!"reverse {TestReal.name K} with init = input: the device differs from the reversed array ({firstDiff refR (arr dr)})"
  check (mism (arr xrD) xr.data.toArray == 0) s!"reverse {TestReal.name K} with init = input: the input was changed"
  -- an exclusively held init: one launch, no allocation
  let iD ← inside (fun (t : Tensor K (Fin nr)) => (Tensor.ofHost t : Tensor KCL (Fin nr))) init
  let c0 ← OpenCL.counters
  let d1 ← inside (fun (i : Tensor KCL (Fin nr)) => reverseT xrD i) iD
  let ex := (← OpenCL.counters) - c0
  check (mism (arr d1) refR == 0) s!"reverse {TestReal.name K}, an exclusive init: the device differs"
  check (ex.kernelLaunches == 1 && (!strict || ex.allocations == 0) && ex.bytesUp == 0 && ex.hostSyncs == 0)
    s!"reverse {TestReal.name K}, an exclusive init: {ex.kernelLaunches} launches, {ex.allocations} allocations, \
      {ex.bytesUp} bytes up, {ex.hostSyncs} syncs, expected 1, 0, 0, 0"
  IO.println s!"Kernel: reverseT {TestReal.name K} through the instance (StoreKernel.run with its proof, {nr} \
    entries), also with the input tensor as init: device = host = the reversed array, the input unchanged; an \
    exclusive init: {ex.kernelLaunches} launch, {ex.allocations} allocations"

end

def run : IO Unit := do
  launches Float32
  large Float32
  counts Float32 false
  instances Float32 false
  if ← hasFp64 then
    launches Float64
    large Float64
    counts Float64 false
    instances Float64 false
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

/-- **The allocations**: a launch that stores into the buffer of an `init` it holds alone (`Kernel.runUnchecked`,
and `StoreKernel.run` through the instance) allocates nothing (`NumLeanOpenCL/Kernel/Run.lean`). The checks of
`counts` and `instances` with the allocations asserted. (The first driver made one allocation here: it kept a
second reference to the buffer across the launch.) -/
def runStrict : IO Unit := do
  counts Float32 true
  instances Float32 true
  if ← hasFp64 then
    counts Float64 true
    instances Float64 true

end OpenCLTests.KernelStores
