import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer

/-!
# `TensorType` kernels: `CLBuffer.copySlice`

`CLBuffer.copySlice` (the layout copy kernel `opencl/layout.cl`) on `Float32` and `UInt8`, with
layouts built from NumLean's combinators: contiguous, strided, a rank-2 transposed source, a strided
submatrix (`pair`, `linearize`), broadcast sources along either axis (`sndMap`/`fstMap`), a rank-0
layout, empty shapes, and rank-5 and rank-6 layouts, merging (row-major on both sides: one launch)
and not merging (a row-major source against a column-major destination: the host loops over the
axes beyond rank 4, one launch per outer index).

Every result is compared element by element (the bytes of each element) with NumLean's host
`TensorType.copySlice` on `Buffer K`. Every case runs with an exclusive, a shared and a host-view
destination and with a host-view source, and the counters are exact:

* exclusive device `dst`: `L` launches, nothing else;
* shared `dst`: `L` launches, 1 allocation (a device copy; the original is unchanged);
* host-view `dst`: `L` launches, 1 allocation, `m * n` bytes up;
* host-view `src`: `L` launches, 1 allocation, `ns * n` bytes up;

where `L` is the number of launches the case predicts (1 up to rank 4 after merging) and every row
is all zeros when the shape has no index.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside debugHostView sameElems)

namespace OpenCLTests.TensorTypeKernels

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.TensorTypeKernels: {msg}")

/-- `() ↦ off` on the rank-0 shape. -/
def at0 (n off : Nat) (h : off < n := by omega) : Layout h() h(n) :=
  FinHTupleMap.const h() h(n) h(off) (by simpa using h)

theorem injective_rank0 {n : Nat} (f : Layout h() h(n)) : f.Injective := by
  intro ⟨.unit, _⟩ ⟨.unit, _⟩ _
  rfl

/-- `i ↦ off + rowMajor i`: a row-major block of `shape` at offset `off` in a buffer of `n`. -/
abbrev rowMajorAt {r : Rank} (shape : Shape r) (n off : Nat) (h : off + shape.numel ≤ n) :
    Layout shape h(n) :=
  (Layout.contiguous1D off h).comp (Layout.rowMajor shape)

theorem injective_rowMajorAt {r : Rank} (shape : Shape r) (n off : Nat)
    (h : off + shape.numel ≤ n) : (rowMajorAt shape n off h).Injective :=
  FinHTupleMap.injective_comp _ _ (FinHTupleMap.injective_contiguous1D _ _)
    (FinHTupleMap.injective_rowMajorMap _)

/-- `i ↦ off + colMajor i`. -/
abbrev colMajorAt {r : Rank} (shape : Shape r) (n off : Nat) (h : off + shape.numel ≤ n) :
    Layout shape h(n) :=
  (Layout.contiguous1D off h).comp (Layout.colMajor shape)

theorem injective_colMajorAt {r : Rank} (shape : Shape r) (n off : Nat)
    (h : off + shape.numel ≤ n) : (colMajorAt shape n off h).Injective :=
  FinHTupleMap.injective_comp _ _ (FinHTupleMap.injective_contiguous1D _ _)
    (FinHTupleMap.bijective_colMajorMap _).1

/-- The host reference: NumLean's `TensorType.copySlice` on `Buffer K`. -/
def hostCopySlice {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    {ns m : Nat} {r : Rank} {shape : Shape r} (src : Buffer K) (srcMap : Layout shape h(ns))
    (dst : Buffer K) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) (hs : src.size = ns)
    (hd : dst.size = m) : Buffer K :=
  (TensorType.copySlice (Ks := Buffer K) (⟨src, by rw [Nat.mul_one]; exact hs⟩ : Tensor K (Fin ns)) srcMap
    (⟨dst, by rw [Nat.mul_one]; exact hd⟩ : Tensor K (Fin m)) dstMap hdst).data

/-- The data of the tests: `gen` at `seed + i`. -/
def mkBuffer {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (gen : Nat → K) (size seed : Nat) :
    Buffer K :=
  Buffer.ofArray (Array.ofFn fun (i : Fin size) => gen (seed + i.val))

/-- Runs one layout pair with every kind of operand (see the module docstring). -/
def runLayouts {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (tag : String) (gen : Nat → K) {ns m : Nat} {r : Rank} {shape : Shape r}
    (srcMap : Layout shape h(ns)) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective)
    (launches : Nat) : IO Unit := do
  let lost : IO Unit := check false s!"{tag}: buffer lost"
  let srcB := mkBuffer gen ns 1000
  let dstB := mkBuffer gen m 0
  if hs : srcB.size = ns then
  if hd : dstB.size = m then
  let expected := hostCopySlice srcB srcMap dstB dstMap hdst hs hd
  let empty := launches == 0
  let alloc := if empty then 0 else 1
  -- device operands
  let src ← inside CLBuffer.ofBuffer srcB
  if hs' : src.size = ns then
  -- exclusive `dst`: taken out of the reference, so the call owns the only reference
  let d0 ← inside CLBuffer.ofBuffer dstB
  if hd0 : d0.size = m then
    let ref ← IO.mkRef (some (⟨d0, hd0⟩ : {x : CLBuffer K // x.size = m}))
    let (c?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun x => CLBuffer.copySlice src srcMap x.1 dstMap hdst hs' x.2, none)
    let some c := c? | lost
    check (d == { kernelLaunches := launches }) s!"{tag}: exclusive dst counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: exclusive dst result differs from the host"
  else lost
  -- shared `dst`: the original is used afterwards
  let d1 ← inside CLBuffer.ofBuffer dstB
  if hd1 : d1.size = m then
    let (c, d) ← OpenCL.withCounters
      (inside (fun (x : {x : CLBuffer K // x.size = m}) =>
        CLBuffer.copySlice src srcMap x.1 dstMap hdst hs' x.2) ⟨d1, hd1⟩)
    check (d == { kernelLaunches := launches, allocations := alloc }) s!"{tag}: shared dst counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: shared dst result differs from the host"
    check (sameElems d1.toBuffer dstB) s!"{tag}: shared dst changed the original"
  else lost
  -- host-view `dst` (rule 1)
  let hv : CLBuffer K ← inside debugHostView dstB
  if hhv : hv.size = m then
    let (c, d) ← OpenCL.withCounters
      (inside (fun (x : {x : CLBuffer K // x.size = m}) =>
        CLBuffer.copySlice src srcMap x.1 dstMap hdst hs' x.2) ⟨hv, hhv⟩)
    check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else m * n })
      s!"{tag}: host-view dst counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: host-view dst result differs from the host"
    check (sameElems hv.toBuffer dstB) s!"{tag}: host-view dst changed the view"
  else lost
  -- host-view `src`, exclusive device `dst`
  let hsv : CLBuffer K ← inside debugHostView srcB
  let d2 ← inside CLBuffer.ofBuffer dstB
  if hsv' : hsv.size = ns then
  if hd2 : d2.size = m then
    let ref ← IO.mkRef (some (⟨d2, hd2⟩ : {x : CLBuffer K // x.size = m}))
    let (c?, d) ← OpenCL.withCounters do
      ref.modifyGet fun o => (o.map fun x => CLBuffer.copySlice hsv srcMap x.1 dstMap hdst hsv' x.2, none)
    let some c := c? | lost
    check (d == { kernelLaunches := launches, allocations := alloc, bytesUp := if empty then 0 else ns * n })
      s!"{tag}: host-view src counters {repr d}"
    check (c.size == m && sameElems c.toBuffer expected) s!"{tag}: host-view src result differs from the host"
  else lost
  else lost
  -- the source is unchanged
  check (sameElems src.toBuffer srcB) s!"{tag}: copySlice changed the source"
  else lost
  else lost
  else lost

/-- All layout cases for one element type. -/
def runAll {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] [HasDefaultFlatRepr K (Buffer K)]
    (label : String) (gen : Nat → K) : IO Unit := do
  let t := fun (s : String) => s!"{label} {s}"
  -- contiguous: 37 elements from offset 5 of 50 to offset 11 of 60
  runLayouts (t "contiguous") gen (Layout.contiguous1D (n := 50) (len := 37) 5 (by omega))
    (Layout.contiguous1D (n := 60) 11 (by omega)) (FinHTupleMap.injective_contiguous1D _ _) 1
  -- strided: every third element from 2 into every second one from 1
  runLayouts (t "strided") gen (FinHTupleMap.strided1D (len := 20) (n := 70) 2 3 (by omega))
    (FinHTupleMap.strided1D (n := 45) 1 2 (by omega)) (FinHTupleMap.injective_strided1D _ _ _) 1
  -- rank-2 transposed source: a column-major 5×7 block read into a row-major one
  runLayouts (t "transposed") gen (colMajorAt h(5, 7) 40 3 (by decide))
    (rowMajorAt h(5, 7) 39 4 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- strided submatrix (`pair`, `linearize`): rows 1, 3, 5, 7 and columns 3..7 of a 10×9 matrix,
  -- into a column-major block
  runLayouts (t "submatrix") gen
    ((FinHTupleMap.strided1D (len := 4) (n := 10) 1 2 (by omega)).pair
      (Layout.contiguous1D (len := 5) (n := 9) 3 (by omega))).linearize
    (colMajorAt h(4, 5) 25 2 (by decide)) (injective_colMajorAt _ _ _ _) 1
  -- broadcast sources: a row of 6 repeated over 4 rows (`sndMap`), a column of 4 over 6 columns
  -- (`fstMap`, strided)
  runLayouts (t "broadcast row") gen
    ((Layout.contiguous1D (len := 6) (n := 10) 2 (by omega)).comp (FinHTupleMap.sndMap h(4) h(6)))
    (rowMajorAt (h(4).prod h(6)) 30 1 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  runLayouts (t "broadcast column") gen
    ((FinHTupleMap.strided1D (len := 4) (n := 12) 0 3 (by omega)).comp
      (FinHTupleMap.fstMap h(4) h(6)))
    (colMajorAt (h(4).prod h(6)) 24 0 (by decide)) (injective_colMajorAt _ _ _ _) 1
  -- rank 0: one element
  runLayouts (t "rank 0") gen (at0 7 4) (at0 9 2) (injective_rank0 _) 1
  -- empty shapes: no OpenCL call
  runLayouts (t "empty 1D") gen (Layout.contiguous1D (len := 0) (n := 5) 2 (by omega))
    (Layout.contiguous1D (n := 3) 1 (by omega)) (FinHTupleMap.injective_contiguous1D _ _) 0
  runLayouts (t "empty 2D") gen (rowMajorAt h(3, 0) 4 1 (by decide))
    (colMajorAt h(3, 0) 2 0 (by decide)) (injective_colMajorAt _ _ _ _) 0
  -- rank 5, row-major on both sides: merges to one axis, one launch
  runLayouts (t "rank 5 merged") gen (rowMajorAt h(3, 2, 3, 2, 2) 80 5 (by decide))
    (rowMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide)) (injective_rowMajorAt _ _ _ _) 1
  -- rank 5, row-major against column-major: no axis merges, the host loops over the outer axis
  -- (extent 3)
  runLayouts (t "rank 5 host loop") gen (rowMajorAt h(3, 2, 3, 2, 2) 80 5 (by decide))
    (colMajorAt h(3, 2, 3, 2, 2) 75 1 (by decide)) (injective_colMajorAt _ _ _ _) 3
  -- rank 6: two outer axes (extents 2 and 3), six launches
  runLayouts (t "rank 6 host loop") gen (rowMajorAt h(2, 3, 2, 2, 3, 2) 144 0 (by decide))
    (colMajorAt h(2, 3, 2, 2, 3, 2) 150 6 (by decide)) (injective_colMajorAt _ _ _ _) 6

/-- `Float32` data with the special values: ±0, ±∞, NaN, subnormals. -/
def genFloat32 (i : Nat) : Float32 :=
  match i % 11 with
  | 0 => -0.0
  | 1 => Float32.ofBits 0x7F800000
  | 2 => Float32.ofBits 0xFF800000
  | 3 => Float32.ofBits 0x7FC00000
  | 4 => Float32.ofBits 0x00000001
  | _ => Float32.ofNat i * 0.25 - 7.0

def genUInt8 (i : Nat) : UInt8 := (i * 37 + 11).toUInt8

def run : IO Unit := do
  runAll "Float32" genFloat32
  runAll "UInt8" genUInt8
  IO.println "OpenCLTests.TensorTypeKernels: ok"

end OpenCLTests.TensorTypeKernels
