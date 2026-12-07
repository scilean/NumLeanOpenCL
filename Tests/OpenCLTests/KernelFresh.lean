/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelOpsUtil
import OpenCLTests.KernelExamples
import OpenCLTests.KernelComplex
import OpenCLTests.KernelMultiOut
import NumLean.Kernel.Lib.Reduce.Run
import NumLean.Kernel.Run.ElemKernel

/-!
# Launches into fresh outputs and in place on buffers of small arrays, on the device

The launches into fresh outputs and in place of a buffer of small arrays, definitions over the two fields of
`KernelOps` (`launch`, `launchNew`) that a backend implements on its own storage, at `CL Float32` and
`CL Float64`:

* **`Kernel.runNew`** (`launchNewCL … [m] false`): the launch into a fresh output, logically from the tensor of zeros. Against
  the interpreter from `Tensor.replicate 0` on host tensors, bit for bit, with the counters: one allocation (the
  output), no sync, no upload, and
  * **no fill** for a per-element kernel over an output of one element per work item (`DevPlan.fresh`:
    `axpy` of reals, `caxpy` of `real[2]`), through `checkNew` and through `ElemKernel.run`/`runArr` of the
    instance (whose compiled code is `Kernel.runNew`);
  * **no fill** for a reduction over lanes, whose work item `0` stores the entry of its group (`sumLanes8`,
    through `checkNew` and through `sumPartialsNew` of the instance);
  * **one fill** on the device (one fill launch, not a push per element) where the driver cannot tell that every
    scalar is stored: an output that is longer than the grid (the entries beyond the grid must read `0`), a
    kernel whose store is displaced (`caxpyStore` with `off = 1`: the first element is never stored), a
    work-group kernel that stores at positions it computes (`pair`);
* **`Kernel.runAllNew`** (`launchNewCL … ms false`): `pair` into two fresh outputs, one of them shorter than the grid and
  one longer;
* **`Kernel.runInPlaceArr`** (`launchCL … [.bufArr j]`): `caxpyStore` with `off = 0` stores `y[i] + a conj(x[i])` into
  the buffer `y` of `real[2]` that it reads: one launch, no allocation when the launch holds the buffer alone;
  one allocation when the buffer is held elsewhere, and the other holder keeps its contents.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil OpenCLTests.KernelOpsUtil

namespace OpenCLTests.KernelFresh

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
  [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)]
  [KernelOps K] [KernelOps KCL] [TestReal K]

/-- `Kernel.runNew` and `Kernel.runAllNew` against the interpreter, with the allocations and the fills. -/
def fresh : IO Unit := do
  let name := TestReal.name K
  let c (x : Float) : K := TestReal.ofFloat x
  let n := 1000
  let x : Tensor K (Fin n) := vec n (g K 11)
  let y : Tensor K (Fin n) := vec n (g K 12)
  let axpy := OpenCLTests.KernelExamples.axpy
  -- a per-element kernel over an output of one element per work item: no fill
  checkNew (K := K) "axpy" axpy.toKernel (c 1.7, ()) (AnyBuf.ofTensor x, AnyBuf.ofTensor y, ()) [n] n 0 (.code .i32)
  checkNew (K := K) "axpy 2D grid" axpy.toKernel (c 1.7, ()) (AnyBuf.ofTensor x, AnyBuf.ofTensor y, ()) [25, 40] n 0 (.code .i32)
  -- an output that is longer than the grid: the entries beyond the grid are zeros, so the output is filled
  checkNew (K := K) "axpy, output longer than the grid" axpy.toKernel (c 1.7, ()) (AnyBuf.ofTensor x, AnyBuf.ofTensor y, ()) [n] (n + 37) 1 (.code .i32)
  -- an output that is shorter than the grid: stores outside are dropped; not one element per work item: filled
  checkNew (K := K) "axpy, output shorter than the grid" axpy.toKernel (c 1.7, ()) (AnyBuf.ofTensor x, AnyBuf.ofTensor y, ()) [n] (n - 37) 1 (.code .i32)
  -- small arrays: `real[2]` per work item
  let xs : Tensor (SmallTensor K h(2)) (Fin n) := vecs n h(2) fun i k => g K 13 (2 * i + k)
  let ys : Tensor (SmallTensor K h(2)) (Fin n) := vecs n h(2) fun i k => g K 14 (2 * i + k)
  let a : SmallTensor K h(2) := SmallTensor.ofFlat fun k => c (if k.val == 0 then 0.75 else -1.25)
  let caxpy := OpenCLTests.KernelComplex.caxpy
  checkNew (K := K) "caxpy (real[2])" caxpy.toKernel (a, ()) (AnyBuf.ofTensorArr xs, AnyBuf.ofTensorArr ys, ()) [n] (n * 2) 0 (.code .i32)
  -- a displaced store: the first element is never stored and must be zero
  let store := OpenCLTests.KernelComplex.caxpyStore
  checkNew (K := K) "caxpyStore off=1" store (a, ((1 : Int), ())) (AnyBuf.ofTensorArr xs, AnyBuf.ofTensorArr ys, ()) [n] (n * 2) 1 (.code .i32)
  checkNew (K := K) "caxpyStore off=0" store (a, ((0 : Int), ())) (AnyBuf.ofTensorArr xs, AnyBuf.ofTensorArr ys, ()) [n] (n * 2) 1 (.code .i32)
  -- a reduction over lanes: the work item `0` of every group stores the entry of the group, no fill; with an
  -- output that is longer than the grid the entries beyond the groups are zeros: filled
  let G := 3
  checkNew (K := K) "sumLanes8" sumLanes8 ((n : Int), (((G * 2 ^ 8 : Nat) : Int), ())) (AnyBuf.ofTensor x, ()) [G] G 0 (.code .i32)
  checkNew (K := K) "sumLanes8, a longer output" sumLanes8 ((n : Int), (((G * 2 ^ 8 : Nat) : Int), ()))
    (AnyBuf.ofTensor x, ()) [G] (G + 2) 1 (.code .i32)
  -- every output of one launch, into fresh outputs
  let pair := OpenCLTests.KernelMultiOut.pair
  let x20 : Tensor K (Fin 20) := vec 20 (g K 15)
  checkAllNew (K := K) "pair" pair () (AnyBuf.ofTensor x20, ()) [5] [20, 13] 2 (.code .i32)
  checkAllNew (K := K) "pair, a longer output" pair () (AnyBuf.ofTensor x20, ()) [5] [31, 20] 2 (.code .i32)
  -- through the instance, with the proofs of NumLean: `ElemKernel.run` and `runArr` are compiled as
  -- `Kernel.runNew`, and `sumPartialsNew` is one
  let xD : Tensor KCL (Fin n) ← up x
  let yD : Tensor KCL (Fin n) ← up y
  let host := (axpy.run (c 1.7, ()) (AnyBuf.ofTensor x, AnyBuf.ofTensor y, ()) (Fin n)).data.toArray
  let (dev, cnt) ← counted (fun (p : Tensor KCL (Fin n) × Tensor KCL (Fin n)) =>
    axpy.run (OpenCLType.toDevice (c 1.7), ()) (AnyBuf.ofTensor p.1, AnyBuf.ofTensor p.2, ()) (Fin n)) (xD, yD)
  check (mism host (down dev) == 0) s!"axpy {name}: ElemKernel.run on device tensors differs from host tensors"
  check (cnt.kernelLaunches == 1 && cnt.allocations == 1 && cnt.hostSyncs == 0 && cnt.bytesUp == 0)
    s!"axpy {name}: ElemKernel.run: {cnt.kernelLaunches} launches, {cnt.allocations} allocations, {cnt.hostSyncs} \
      syncs, {cnt.bytesUp} bytes up, expected 1, 1, 0, 0"
  let xD : Tensor KCL (Fin n) ← up x
  let hostS := (sumPartialsNew G x).data.toArray
  let (devS, cntS) ← counted (fun (t : Tensor KCL (Fin n)) => sumPartialsNew G t) xD
  check (mism hostS (down devS) == 0) s!"sumPartialsNew {name}: device tensors differ from host tensors"
  check (cntS.kernelLaunches == 1 && cntS.allocations == 1 && cntS.hostSyncs == 0 && cntS.bytesUp == 0)
    s!"sumPartialsNew {name}: {cntS.kernelLaunches} launches, {cntS.allocations} allocations, {cntS.hostSyncs} \
      syncs, {cntS.bytesUp} bytes up, expected 1 (no fill), 1, 0, 0"
  IO.println s!"Kernel: fresh outputs {name}: ElemKernel.run through the instance: 1 launch, 1 allocation, no fill, \
    no sync; sumPartialsNew (Kernel.runNew of a reduction over lanes): 1 launch, 1 allocation, no fill, no sync; \
    device = host, bit for bit"

/-- `Kernel.runInPlaceArr`: the update of a buffer of `real[2]` in place. -/
def inPlaceArr : IO Unit := do
  let name := TestReal.name K
  let c (x : Float) : K := TestReal.ofFloat x
  let n := 257
  let xs : Tensor (SmallTensor K h(2)) (Fin n) := vecs n h(2) fun i k => g K 21 (2 * i + k)
  let ys : Tensor (SmallTensor K h(2)) (Fin n) := vecs n h(2) fun i k => g K 22 (2 * i + k)
  let a : SmallTensor K h(2) := SmallTensor.ofFlat fun k => c (if k.val == 0 then 0.75 else -1.25)
  let store := OpenCLTests.KernelComplex.caxpyStore
  let j : Var store.sig.bufs (.vec 2) := .there .here
  checkInPlaceArr (K := K) "caxpyStore off=0" store (a, ((0 : Int), ())) (AnyBuf.ofTensorArr xs, AnyBuf.ofTensorArr ys, ()) [n] j (.code .i32)
  -- a shorter grid: the elements beyond it keep their contents
  checkInPlaceArr (K := K) "caxpyStore, shorter grid" store (a, ((0 : Int), ())) (AnyBuf.ofTensorArr xs, AnyBuf.ofTensorArr ys, ()) [n - 100] j (.code .i32)
  -- the buffer held elsewhere: one allocation, and the other holder keeps its contents
  let params : Env K store.sig.params := (a, ((0 : Int), ()))
  let paramsD : Env KCL store.sig.params := Env.toDevice store.sig.params params
  let host := (store.evalTensor params (AnyBuf.ofTensorArr xs, AnyBuf.ofTensorArr ys, ()) [n] (AnyBuf.ofTensorArr ys).flat).data.toArray
  let xsD : Tensor (SmallTensor KCL h(2)) (Fin n) := Tensor.ofHost xs
  let ysD : Tensor (SmallTensor KCL h(2)) (Fin n) ← inside (fun t => Tensor.ofHost t) ys
  let c0 ← OpenCL.counters
  let devB ← inside (fun (_ : Unit) =>
    (devRunInPlaceArr store paramsD (AnyBuf.ofTensorArr xsD, AnyBuf.ofTensorArr ysD, ()) [n] j).data) ()
  let cnt := (← OpenCL.counters) - c0
  check (mism host devB.toBuffer.toArray == 0)
    s!"caxpyStore {name}: in place on a shared buffer differs from the interpreter"
  check (cnt.kernelLaunches == 1 && cnt.hostSyncs == 0 && cnt.allocations == 1)
    s!"caxpyStore {name}: in place on a buffer held elsewhere: {cnt.kernelLaunches} launches, {cnt.hostSyncs} \
      syncs, {cnt.allocations} allocations, expected 1, 0, 1"
  check (mism ys.data.toArray (Tensor.toHost ysD : Tensor (SmallTensor K h(2)) (Fin n)).data.toArray == 0)
    s!"caxpyStore {name}: the other holder of the buffer lost its contents"
  IO.println s!"Kernel: caxpyStore {name}: Kernel.runInPlaceArr on a buffer of real[2]: bit for bit; held by the \
    launch alone: 1 launch, 0 allocations; held elsewhere: 1 allocation, and the other holder keeps its contents"

end

def run : IO Unit := do
  fresh Float32
  inPlaceArr Float32
  if ← hasFp64 then
    fresh Float64
    inPlaceArr Float64
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelFresh
