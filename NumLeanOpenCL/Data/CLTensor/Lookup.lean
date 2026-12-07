/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Ring.Basic
public import NumLeanOpenCL.Data.CLBuffer.Gather
public import NumLean.Tensor.IndirectLemmas

/-!
# Device-resident lookup maps: `CLLookupMap`, `CLTensor.gather`, `CLTensor.scatterAdd`

NumLean's `LookupMap m n` lives on the host, so every `Tensor.gather x map` on a device tensor uploads the table
(`8m` bytes, an allocation) and a scatter through a table does not exist. `CLLookupMap m n` is a lookup map
resident on the device: logically a `LookupMap m n` (`toHost`), at run time the table and its CSR by destination
in device memory, uploaded once by `ofHost` (4 allocations, `8·(2m + 2·d + 1)` bytes up for `d` touched
destinations, no sync; `c/numleanopencl_lookup.c`).

* `CLTensor.gather x map : (CL K)^[m]` is NumLean's `Tensor.gather x map.toHost` (`getElem_gather`); at run time
  one launch of `gather_blocks` with the resident table: 1 allocation, nothing up, no sync.
* `CLTensor.scatterAdd dst map src : (CL K)^[n]` is the ordered fold `dst[map i] := dst[map i] + src[i]`,
  `i = 0, 1, …, m - 1` (`scatterAdd_def`); at run time one launch of `scatter_csr` (one work item per touched
  destination, which adds its sources in increasing `i` from `dst[j]`: exactly the fold's order, no atomics), in
  place when `dst` is exclusive, nothing up, no sync.

Design rule 1 applies: the constructor and the fields of `CLLookupMap` are private and used only by the logical
bodies of the externs.
-/

public section

namespace NumLean

open Tensor

/-- A lookup map resident on the device. Logically the host `LookupMap m n`; at run time an external object
holding the table and its CSR by destination in device memory. The field `tag` keeps the structure boxed. -/
structure CLLookupMap (m n : Nat) where
  private ofModel ::
  private model : LookupMap m n
  private tag : Unit

namespace CLLookupMap

/-- `ofHost` with the entries of the table as 64-bit words, which the runtime uploads (`c/numleanopencl_lookup.c`;
`map` is not read there). -/
@[extern "numleanopencl_lookup_of_host"]
def ofHostWords {m n : @& Nat} (map : @& LookupMap m n) (_table : @& Buffer UInt64) : CLLookupMap m n :=
  ⟨map, ()⟩

/-- Run-time body of `ofHost`: the table of the map as 64-bit words (`IndexArray.toBuffer64Wrapping`: no copy when
it is stored in 64-bit words). -/
unsafe def ofHostImpl {m n : Nat} (map : LookupMap m n) : CLLookupMap m n :=
  ofHostWords map map.table.toBuffer64Wrapping

/-- Upload a lookup map once (the table and its CSR by destination): 4 allocations, no sync. -/
@[implemented_by ofHostImpl]
def ofHost {m n : Nat} (map : LookupMap m n) : CLLookupMap m n := ⟨map, ()⟩

/-- The map on the host: the table read back (1 sync, `8m` bytes down), as an `IndexArray` of 64-bit words (the
runtime builds the object of `IndexArray.Storage.u64`, which is the object of the map: its other field is a
proof). -/
@[extern "numleanopencl_lookup_to_host"]
def toHost {m n : @& Nat} (map : @& CLLookupMap m n) : LookupMap m n := map.model

@[simp] theorem toHost_ofHost {m n : Nat} (map : LookupMap m n) : (ofHost map).toHost = map := by rfl

@[simp] theorem ofHost_toHost {m n : Nat} (map : CLLookupMap m n) : ofHost map.toHost = map := by rfl

end CLLookupMap

namespace CLBuffer

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e]

/-- `copyGather` with a device-resident map: no upload. -/
@[extern "numleanopencl_lookup_copy_gather"]
def copyGatherDev {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] {m n' width : @& Nat}
    (src : @& CLBuffer K) (map : @& CLLookupMap m n') (hsrc : src.size = n' * width) : CLBuffer K :=
  copyGather src map.toHost hsrc

@[simp] theorem size_copyGatherDev {m n' width : Nat} (src : CLBuffer K) (map : CLLookupMap m n')
    (hsrc : src.size = n' * width) : (copyGatherDev src map hsrc).size = m * width := by
  simp [copyGatherDev]

end CLBuffer

namespace CLTensor

section Raw

variable {K : Type}

/-- The launcher behind `scatterAdd` (`c/numleanopencl_lookup.c`, kernel `scatter_csr`). Only
`scatterAddBufImpl` calls it; its body is never used. -/
@[extern "numleanopencl_lookup_scatter_add"]
unsafe def scatterAddRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (_kind : UInt32) {m n : @& Nat}
    (_map : @& CLLookupMap m n) (_src : @& CLBuffer K) (dst : CLBuffer K) : CLBuffer K :=
  dst

end Raw

variable {K : Type} {e : Nat} [ByteRepr K e] [NeZero e] {KCL : Type} [OpenCLType K KCL]
  [CLScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]

/-- Run-time body of `gather`: `copyGatherDev` on the storage. -/
def gatherImpl {m n : Nat} (x : (CL K)^[n]) (map : CLLookupMap m n) : (CL K)^[m] :=
  CLScalar.tensorOfBuffer (CLBuffer.copyGatherDev (width := 1) x.data map
    (by rw [CLScalar.size_data_eq, Nat.mul_one]))
    (by rw [CLBuffer.size_copyGatherDev, Nat.mul_one])

/-- `Tensor.gather` through a device-resident map: logically NumLean's `Tensor.gather x map.toHost`; at run time
1 launch, 1 allocation, nothing up, no sync. -/
@[expose, implemented_by gatherImpl]
def gather {m n : Nat} (x : (CL K)^[n]) (map : CLLookupMap m n) : (CL K)^[m] :=
  Tensor.gather x map.toHost

theorem gather_def {m n : Nat} (x : (CL K)^[n]) (map : CLLookupMap m n) :
    gather x map = Tensor.gather x map.toHost := rfl

@[simp] theorem getElem_gather {m n : Nat} (x : (CL K)^[n]) (map : CLLookupMap m n) (i : Fin m) :
    (gather x map)[i] = x[map.toHost.get i] :=
  Tensor.Lemmas.getElem_gather x map.toHost i

/-- The logical value of `scatterAdd`: the ordered fold `dst[map i] := dst[map i] + src[i]`, `i = 0, …, m - 1`. -/
@[expose] def scatterAddSpec [Add (CL K)] {m n : Nat} (dst : (CL K)^[n]) (map : CLLookupMap m n)
    (src : (CL K)^[m]) : (CL K)^[n] :=
  Fin.foldl m (fun d i => d.set (map.toHost.get i) (d[map.toHost.get i] + src[i])) dst

/-- Run-time body of `scatterAddBuf`: one call of `scatterAddRaw`. -/
@[inline] unsafe def scatterAddBufImpl [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)]
    [CLRingScalar K (CL K)] {m n : Nat} (dst : (CL K)^[n]) (map : CLLookupMap m n) (src : (CL K)^[m]) :
    CLBuffer K :=
  scatterAddRaw (CLRingScalar.kind (K := K) (n := e) (KCL := CL K)) map src.data dst.data

/-- The storage of `scatterAdd`; at run time one launch of `scatter_csr`, in place when `dst` is exclusive. -/
@[implemented_by scatterAddBufImpl]
def scatterAddBuf [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] {m n : Nat}
    (dst : (CL K)^[n]) (map : CLLookupMap m n) (src : (CL K)^[m]) : CLBuffer K :=
  (scatterAddSpec dst map src).data

theorem size_scatterAddBuf [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]
    {m n : Nat} (dst : (CL K)^[n]) (map : CLLookupMap m n) (src : (CL K)^[m]) :
    (scatterAddBuf dst map src).size = n :=
  CLScalar.size_data_eq _

/-- Run-time body of `scatterAdd`: `scatterAddBuf` with its size proof. -/
def scatterAddImpl [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] {m n : Nat}
    (dst : (CL K)^[n]) (map : CLLookupMap m n) (src : (CL K)^[m]) : (CL K)^[n] :=
  CLScalar.tensorOfBuffer (scatterAddBuf dst map src) (size_scatterAddBuf dst map src)

/-- Scatter-add through a device-resident map: `dst[map i] := dst[map i] + src[i]` for `i = 0, 1, …, m - 1` in
order (`scatterAdd_def`); at run time 1 launch, in place when `dst` is exclusive, nothing up, no sync. -/
@[expose, implemented_by scatterAddImpl]
def scatterAdd [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] {m n : Nat}
    (dst : (CL K)^[n]) (map : CLLookupMap m n) (src : (CL K)^[m]) : (CL K)^[n] :=
  scatterAddSpec dst map src

theorem scatterAdd_def [RingOps K] [Star K] [RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] {m n : Nat}
    (dst : (CL K)^[n]) (map : CLLookupMap m n) (src : (CL K)^[m]) :
    scatterAdd dst map src =
      Fin.foldl m (fun d i => d.set (map.toHost.get i) (d[map.toHost.get i] + src[i])) dst := rfl

end CLTensor

end NumLean
