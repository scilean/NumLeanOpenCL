/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import OpenCLTests.KernelUtil

/-!
# Gathers through a relation with its transpose, on the device

The device half of NumLean's `Tests/Kernel/Relation/Relations.lean`, `RelationTheorems.lean` (`runPair`),
`TableTheorems.lean` (`runTablePair`) and `GridTheorems.lean` (`runGridPair`). The kernels and the references in
plain Lean are copied from there (NumLean's tests cannot be imported), with the specification side of the grid
shift on two axes (`shiftPt`, which NumLean moved from the library into that test); the relations themselves
(`Rel.shiftFlat`, `Table.transpose`, `Table.check`, the buffers of a table) are the library's
(`NumLean/Kernel/Relation.lean`).

Every kernel is per-element; an adjoint is a gather over the backward enumeration of the relation its primal reads
through. At `Float32` and at `Float64`:

* **the grid** (no index array): `varLap`, `varLapAdjU`, `varLapAdjKappa` (with `shiftIdx`) and the same three
  with multi-index loads, on grids of 37 x 29, 2 x 2 and 2 x 9 nodes: one launch against the interpreter
  (`checkLaunch`, generated code with 32-bit integers), and `ElemKernel.run` through the instance on device
  tensors against host tensors, **bit for bit**; the two forms of a kernel give the same bits on the device;
* **the table** (an unstructured P1 mesh): `p1Apply` (a gather over the transpose of the connectivity, rows of
  varying length), `p1ApplyR` (the transpose as one input `back : rel[3]`), `p1AdjKappa`: the same comparisons,
  with the buffers of integers as host buffers (uploaded by the launch), moved to the device once
  (`AnyBuf.toDevice`), and as device buffers (`AnyBuf.ofCLInt32`); with the ranges of the index buffers the launch
  has 32-bit integers; the counters of a launch with its integers on the device (nothing uploaded) and on the
  host;
* **the pairs** `shiftMul`/`shiftMulAdj`, `gridMul`/`gridMulAdj` (6 offsets) and `tableMul`/`tableMulAdj`
  (`back : rel[s]` with `s` a Lean variable, a seventh of the table nothing): the device against the host and
  against the specification side (`shiftPt`, loops over the table), bit for bit.

At `Float64` also what the old test compared on the device results: the mirrors in plain Lean bit for bit, the
textbook and scatter-add loops within rounding, and the transpose identities `⟨J v, w⟩ = ⟨v, Jᵀ w⟩`.
-/

open NumLean NumLean.KernelLang NumLean.Tensor
open OpenCLTests.KernelUtil

namespace OpenCLTests.KernelRelations

/-! ### The grid shift with two axes on points (copied from NumLean's `Tests/Kernel/Relation/Relations.lean`) -/

/-- One axis: the index `i + off` of an axis with `m` points, or nothing outside. -/
def shift1 (m : Nat) (off : Int) (i : Nat) : Option (Fin m) :=
  if h : 0 ≤ (i : Int) + off ∧ (i : Int) + off < m then some ⟨((i : Int) + off).toNat, by omega⟩ else none

/-- Two axes: the point `(iy + dy, ix + dx)` of the grid `my x mx`, or nothing outside. -/
def shiftPt (my mx : Nat) (dy dx : Int) (iy ix : Nat) : Option (Fin my × Fin mx) :=
  (shift1 my dy iy).bind fun jy => (shift1 mx dx ix).map fun jx => (jy, jx)

/-! ### The grid kernels -/

/-- `y = ∇·(κ∇u)`: nodes `[ny, nx]`, cells `[my, mx] = [ny - 1, nx - 1]`. -/
def varLap : ElemKernel .real := kernel% [kappa[my, mx], u[ny, nx]] =>
  let mut acc : real := 0
  for sy in [0:2] do
    for sx in [0:2] do
      -- forward enumerations: the cell of the slot, and the neighbours along it
      let c := shiftIdx(gid, nx, my, mx, sy - 1, sx - 1)
      let jx := shiftIdx(gid, nx, ny, nx, 0, 2 * sx - 1)
      let jy := shiftIdx(gid, nx, ny, nx, 2 * sy - 1, 0)
      acc := acc + kappa[c] * (0.5 * (u[jx] + u[jy] - 2.0 * u[gid]))
  return acc

/-- The adjoint of `u ↦ varLap κ u`: `ū j = ∑ i, w i ∂(y i)/∂(u j)`, as a gather. The node `j` is read as an
x-neighbour by `ix = j - (0, 2 sx - 1)` and as a y-neighbour by `iy = j - (2 sy - 1, 0)` (backward enumerations),
each through the slot `(sy, sx)`, with the weight `½ κ[cell of that slot of the reader]`; and by itself. -/
def varLapAdjU : ElemKernel .real := kernel% [kappa[my, mx], w[ny, nx]] =>
  let mut acc : real := 0
  for sy in [0:2] do
    for sx in [0:2] do
      let ix := shiftIdx(gid, nx, ny, nx, 0, 1 - 2 * sx)
      let iy := shiftIdx(gid, nx, ny, nx, 1 - 2 * sy, 0)
      let cx := shiftIdx(ix, nx, my, mx, sy - 1, sx - 1)
      let cy := shiftIdx(iy, nx, my, mx, sy - 1, sx - 1)
      let c := shiftIdx(gid, nx, my, mx, sy - 1, sx - 1)
      acc := acc + (0.5 * (kappa[cx] * w[ix] + kappa[cy] * w[iy]) - kappa[c] * w[gid])
  return acc

/-- The adjoint of `κ ↦ varLap κ u`: `κ̄ c = ∑ i, w i ∂(y i)/∂(κ c)`, a launch over the cells. The cell `c` is read
through the slot `(sy, sx)` by the node `i = c - (sy - 1, sx - 1)` (backward enumeration). -/
def varLapAdjKappa : ElemKernel .real := kernel% [w[ny, nx], u] @[_cy < _my, _cx < mx] =>
  let mut acc : real := 0
  for sy in [0:2] do
    for sx in [0:2] do
      let i := shiftIdx(gid, mx, ny, nx, 1 - sy, 1 - sx)
      let jx := shiftIdx(i, nx, ny, nx, 0, 2 * sx - 1)
      let jy := shiftIdx(i, nx, ny, nx, 2 * sy - 1, 0)
      acc := acc + w[i] * (0.5 * (u[jx] + u[jy] - 2.0 * u[i]))
  return acc

/-! ### The same three kernels with multi-index loads

On a grid the kernel side of the relation needs no function at all: with the indices of the work item, the forward
enumeration is `(iy + dy, ix + dx)`, the backward one `(jy - dy, jx - dx)`, and a multi-index load is zero outside
an axis. These kernels do the floating-point operations of the three above in the same order (bit for bit, for
finite inputs), without the division and the remainder of `shiftIdx`. -/

def varLapM : ElemKernel .real := kernel% [kappa[_my, _mx], u[_ny, _nx]] @[iy < _oy, ix < _ox] =>
  let mut acc : real := 0
  for sy in [0:2] do
    for sx in [0:2] do
      acc := acc + kappa[iy + sy - 1, ix + sx - 1]
        * (0.5 * (u[iy, ix + 2 * sx - 1] + u[iy + 2 * sy - 1, ix] - 2.0 * u[iy, ix]))
  return acc

def varLapAdjUM : ElemKernel .real := kernel% [kappa[_my, _mx], w[_ny, _nx]] @[iy < _oy, ix < _ox] =>
  let mut acc : real := 0
  for sy in [0:2] do
    for sx in [0:2] do
      -- the readers of this node: `(iy, rx)` as its x-neighbour, `(ry, ix)` as its y-neighbour
      let rx := ix - (2 * sx - 1)
      let ry := iy - (2 * sy - 1)
      acc := acc + (0.5 * (kappa[iy + sy - 1, rx + sx - 1] * w[iy, rx] + kappa[ry + sy - 1, ix + sx - 1] * w[ry, ix])
        - kappa[iy + sy - 1, ix + sx - 1] * w[iy, ix])
  return acc

def varLapAdjKappaM : ElemKernel .real := kernel% [w[_ny, _nx], u[_ny2, _nx2]] @[cy < _my, cx < _mx] =>
  let mut acc : real := 0
  for sy in [0:2] do
    for sx in [0:2] do
      -- the node that reads this cell through the slot `(sy, sx)`
      let iy := cy + 1 - sy
      let ix := cx + 1 - sx
      acc := acc + w[iy, ix] * (0.5 * (u[iy, ix + 2 * sx - 1] + u[iy + 2 * sy - 1, ix] - 2.0 * u[iy, ix]))
  return acc

/-! ### The unstructured mesh -/

/-- The action of the P1 stiffness matrix with one coefficient per triangle, `y = A(κ) u`, one work item per
**node**: a gather over the backward enumeration of the connectivity `tri` (the items `ptr[gid] … ptr[gid + 1] - 1`
of the node; an item `p = 3 e + a` says that the node is the local node `a` of the triangle `e`). The number of
slots varies with the node. Every work item computes the element matrices of the triangles around its node. -/
def p1Apply : ElemKernel .real :=
  kernel% [X : real[2], tri[_nt, _three] : int, ptr : int, items : int, kappa, u] =>
    let mut acc : real := 0
    for q in [ptr[gid] : ptr[gid + 1]] do
      let p := items[q]
      let e := p / 3
      let a := p % 3
      let p0 := X[tri[e, 0]]
      let p1 := X[tri[e, 1]]
      let p2 := X[tri[e, 2]]
      let J : real[2, 2] := [[p1[0] - p0[0], p2[0] - p0[0]], [p1[1] - p0[1], p2[1] - p0[1]]]
      let Ji := inv(J)
      let G : real[3, 2] := [[0.0 - Ji[0, 0] - Ji[1, 0], 0.0 - Ji[0, 1] - Ji[1, 1]], [Ji[0, 0], Ji[0, 1]],
        [Ji[1, 0], Ji[1, 1]]]
      let K : real[3, 3] := (abs(det(J)) * 0.5) * matmul(G, transpose(G))
      let ue : real[3] := vec(u[tri[e, 0]], u[tri[e, 1]], u[tri[e, 2]])
      let r := matvec(K, ue)
      acc := acc + kappa[e] * r[a]
    return acc

/-- `p1Apply` with the transpose of the connectivity as **one input**, `back : rel[3]`, and the loop over the row
of the node: the same kernel (the notation expands to the loop of `p1Apply`). -/
def p1ApplyR : ElemKernel .real :=
  kernel% [X : real[2], tri[_nt, _three] : int, back : rel[3], kappa, u] =>
    let mut acc : real := 0
    for (e, a) in back[gid] do
      let p0 := X[tri[e, 0]]
      let p1 := X[tri[e, 1]]
      let p2 := X[tri[e, 2]]
      let J : real[2, 2] := [[p1[0] - p0[0], p2[0] - p0[0]], [p1[1] - p0[1], p2[1] - p0[1]]]
      let Ji := inv(J)
      let G : real[3, 2] := [[0.0 - Ji[0, 0] - Ji[1, 0], 0.0 - Ji[0, 1] - Ji[1, 1]], [Ji[0, 0], Ji[0, 1]],
        [Ji[1, 0], Ji[1, 1]]]
      let K : real[3, 3] := (abs(det(J)) * 0.5) * matmul(G, transpose(G))
      let ue : real[3] := vec(u[tri[e, 0]], u[tri[e, 1]], u[tri[e, 2]])
      let r := matvec(K, ue)
      acc := acc + kappa[e] * r[a]
    return acc

/-- The adjoint of `κ ↦ A(κ) u`: `κ̄ e = ∑ a, w[tri[e, a]] (K_e u_e)[a]`, one work item per **triangle**: a gather
over the forward enumeration of the connectivity (three slots). -/
def p1AdjKappa : ElemKernel .real := kernel% [X : real[2], tri[_nt, _three] : int, w, u] =>
  let p0 := X[tri[gid, 0]]
  let p1 := X[tri[gid, 1]]
  let p2 := X[tri[gid, 2]]
  let J : real[2, 2] := [[p1[0] - p0[0], p2[0] - p0[0]], [p1[1] - p0[1], p2[1] - p0[1]]]
  let Ji := inv(J)
  let G : real[3, 2] := [[0.0 - Ji[0, 0] - Ji[1, 0], 0.0 - Ji[0, 1] - Ji[1, 1]], [Ji[0, 0], Ji[0, 1]],
    [Ji[1, 0], Ji[1, 1]]]
  let K : real[3, 3] := (abs(det(J)) * 0.5) * matmul(G, transpose(G))
  let ue : real[3] := vec(u[tri[gid, 0]], u[tri[gid, 1]], u[tri[gid, 2]])
  let we : real[3] := vec(w[tri[gid, 0]], w[tri[gid, 1]], w[tri[gid, 2]])
  return dot(we, matvec(K, ue))

/-! ### The pairs -/

/-- `y[i] = a[i] * u[i + (dy, dx)]`: a launch over the grid of `a`; the grid of `u` has its own extents. -/
def shiftMul : ElemKernel .real := kernel% (dy dx : int) [a, u] =>
  return a[gid] * u[shiftIdx(gid, oextent(1), extent(u, 0), extent(u, 1), dy, dx)]

/-- The adjoint of `u ↦ shiftMul a u`: a launch over the grid of `u`, a gather over the backward enumeration. -/
def shiftMulAdj : ElemKernel .real := kernel% (dy dx : int) [a, w] =>
  let i := shiftIdx(gid, oextent(1), extent(a, 0), extent(a, 1), -dy, -dx)
  return a[i] * w[i]

/-- `y[i] = ∑ k < s, a[i, k] * u[conn[i, k]]`: a launch over the rows of the table; `a` and `conn` are read at
the row-major position `i * s + k`. A load of `u` outside its extent is zero: an entry of `conn` outside `[0, n)`
is nothing. -/
def tableMul (s : Nat) : ElemKernel .real := kernel% [conn : int, a, u] =>
  let mut acc : real := 0
  for k in [0:↑(s)] do
    acc := acc + a[gid * ↑(s) + k] * u[conn[gid * ↑(s) + k]]
  return acc

/-- The adjoint of `u ↦ tableMul s a u`: a launch over the sources, a gather over the rows of the transpose
`back` (an item `p = e * s + k` of the row of `j` says that slot `k` of the row `e` of the table reads `j`; the
weight of that pair is `a[p]`). -/
def tableMulAdj (s : Nat) : ElemKernel .real := kernel% [back : rel[s], a, w] =>
  let mut acc : real := 0
  for p@(e, _k) in back[gid] do
    acc := acc + a[p] * w[e]
  return acc

/-- `y[i] = a[i] * u[i + (dy, dx)]` where the neighbour is a point of the grid of `u`. -/
def gridMul : ElemKernel .real := kernel% (dy dx : int) [a, u[my, mx]] @[iy < _ny, ix < _nx] =>
  let mut acc : real := 0
  for (jy, jx) in grid[my, mx](iy + dy, ix + dx) do
    acc := a[gid] * u[jy * mx + jx]
  return acc

/-- The adjoint of `u ↦ gridMul a u`: a launch over the grid of `u`, the same loop backwards. -/
def gridMulAdj : ElemKernel .real := kernel% (dy dx : int) [a[ny, nx], w] @[jy < _my, jx < _mx] =>
  let mut acc : real := 0
  for (iy, ix) in grid[ny, nx](jy - dy, jx - dx) do
    acc := a[iy * nx + ix] * w[iy * nx + ix]
  return acc

/-! ### References in plain Lean -/

def getA (a : Array Float) (i : Int) : Float := if 0 ≤ i ∧ i.toNat < a.size then a[i.toNat]! else 0

/-- `varLap` with the operations in the kernel's order. -/
def varLapMirror (ny nx : Nat) (kappa u : Array Float) : Array Float :=
  let my : Int := (ny - 1 : Nat)
  let mx : Int := (nx - 1 : Nat)
  Array.ofFn fun (g : Fin (ny * nx)) => Id.run do
    let mut acc : Float := 0
    for sy in [0:2] do
      for sx in [0:2] do
        let c := Rel.shiftFlat g.val nx my mx ((sy : Int) - 1) ((sx : Int) - 1)
        let jx := Rel.shiftFlat g.val nx ny nx 0 (2 * (sx : Int) - 1)
        let jy := Rel.shiftFlat g.val nx ny nx (2 * (sy : Int) - 1) 0
        acc := acc + getA kappa c * (0.5 * (getA u jx + getA u jy - 2.0 * getA u g.val))
    return acc

def varLapAdjUMirror (ny nx : Nat) (kappa w : Array Float) : Array Float :=
  let my : Int := (ny - 1 : Nat)
  let mx : Int := (nx - 1 : Nat)
  Array.ofFn fun (g : Fin (ny * nx)) => Id.run do
    let mut acc : Float := 0
    for sy in [0:2] do
      for sx in [0:2] do
        let ix := Rel.shiftFlat g.val nx ny nx 0 (1 - 2 * (sx : Int))
        let iy := Rel.shiftFlat g.val nx ny nx (1 - 2 * (sy : Int)) 0
        let cx := Rel.shiftFlat ix nx my mx ((sy : Int) - 1) ((sx : Int) - 1)
        let cy := Rel.shiftFlat iy nx my mx ((sy : Int) - 1) ((sx : Int) - 1)
        let c := Rel.shiftFlat g.val nx my mx ((sy : Int) - 1) ((sx : Int) - 1)
        acc := acc + (0.5 * (getA kappa cx * getA w ix + getA kappa cy * getA w iy) - getA kappa c * getA w g.val)
    return acc

def varLapAdjKappaMirror (ny nx : Nat) (w u : Array Float) : Array Float :=
  let mx : Int := (nx - 1 : Nat)
  Array.ofFn fun (g : Fin ((ny - 1) * (nx - 1))) => Id.run do
    let mut acc : Float := 0
    for sy in [0:2] do
      for sx in [0:2] do
        let i := Rel.shiftFlat g.val mx ny nx (1 - (sy : Int)) (1 - (sx : Int))
        let jx := Rel.shiftFlat i nx ny nx 0 (2 * (sx : Int) - 1)
        let jy := Rel.shiftFlat i nx ny nx (2 * (sy : Int) - 1) 0
        acc := acc + getA w i * (0.5 * (getA u jx + getA u jy - 2.0 * getA u i))
    return acc

/-- The four faces of a node: the offset of the neighbour, and the offsets of the two cells of the face (a cell
`(cy, cx)` has the nodes `(cy, cx) … (cy + 1, cx + 1)`). -/
def faces : Array ((Int × Int) × (Int × Int) × (Int × Int)) :=
  #[((0, 1), (-1, 0), (0, 0)), ((0, -1), (-1, -1), (0, -1)), ((1, 0), (0, -1), (0, 0)), ((-1, 0), (-1, -1), (-1, 0))]

/-- The position of `(y, x)` in a grid `ny x nx`, or `none` outside. -/
def pos (ny nx : Nat) (y x : Int) : Option Nat :=
  if 0 ≤ y ∧ y < ny ∧ 0 ≤ x ∧ x < nx then some (y.toNat * nx + x.toNat) else none

/-- The textbook loops, written face by face without the relation. The triples `(i, j, c)`: the node `i`, its
neighbour `j` across a face, and a cell `c` of that face; each stands for the term `½ κ[c] (u[j] - u[i])` of
`y[i]`. -/
def terms (ny nx : Nat) : Array (Nat × Nat × Nat) := Id.run do
  let mut out := #[]
  for iy in [0:ny] do
    for ix in [0:nx] do
      for ((dy, dx), c1, c2) in faces do
        if let some j := pos ny nx (iy + dy) (ix + dx) then
          for (cy, cx) in [c1, c2] do
            if let some c := pos (ny - 1) (nx - 1) (iy + cy) (ix + cx) then
              out := out.push (iy * nx + ix, j, c)
  return out

/-- The forward operator, term by term. -/
def varLapText (ny nx : Nat) (kappa u : Array Float) : Array Float := Id.run do
  let mut y : Array Float := Array.replicate (ny * nx) 0
  for (i, j, c) in terms ny nx do
    y := y.modify i (· + 0.5 * kappa[c]! * (u[j]! - u[i]!))
  return y

/-- The adjoint with respect to `u` as reverse mode writes it: a **scatter-add** into the neighbours. -/
def adjUScatter (ny nx : Nat) (kappa w : Array Float) : Array Float := Id.run do
  let mut ub : Array Float := Array.replicate (ny * nx) 0
  for (i, j, c) in terms ny nx do
    ub := ub.modify j (· + 0.5 * kappa[c]! * w[i]!)
    ub := ub.modify i (· - 0.5 * kappa[c]! * w[i]!)
  return ub

/-- The adjoint with respect to `κ` as reverse mode writes it: a scatter-add into the cells. -/
def adjKappaScatter (ny nx : Nat) (w u : Array Float) : Array Float := Id.run do
  let mut kb : Array Float := Array.replicate ((ny - 1) * (nx - 1)) 0
  for (i, j, c) in terms ny nx do
    kb := kb.modify c (· + 0.5 * (u[j]! - u[i]!) * w[i]!)
  return kb

def maxDiff (a b : Array Float) : Float :=
  if a.size != b.size then 1e300 else (Array.zipWith (fun x y => (x - y).abs) a b).foldl max 0

def dotA (a b : Array Float) : Float := (Array.zipWith (· * ·) a b).foldl (· + ·) 0

/-- A float in scientific notation with three digits. -/
def sci (x : Float) : String :=
  if x == 0 then "0" else
    let e := (Float.log10 x.abs).floor
    let m := (x / Float.pow 10 e * 100).round / 100
    s!"{(toString m).take 4}e{e.toInt64}"


/-! ### The launches as functions of tensors, in every model -/

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

def shiftMulT [KernelOps R] {ny nx my mx : Nat} (dy dx : Int) (a : R^[ny, nx]) (u : R^[my, mx]) : R^[ny, nx] :=
  shiftMul.run (dy, (dx, ())) (↑a, ↑u, ()) _

def shiftMulAdjT [KernelOps R] {ny nx : Nat} (my mx : Nat) (dy dx : Int) (a w : R^[ny, nx]) : R^[my, mx] :=
  shiftMulAdj.run (dy, (dx, ())) (↑a, ↑w, ()) _

def gridMulT [KernelOps R] {ny nx my mx : Nat} (dy dx : Int) (a : R^[ny, nx]) (u : R^[my, mx]) : R^[ny, nx] :=
  gridMul.run (dy, (dx, ())) (↑a, ↑u, ()) _

def gridMulAdjT [KernelOps R] {ny nx : Nat} (my mx : Nat) (dy dx : Int) (a w : R^[ny, nx]) : R^[my, mx] :=
  gridMulAdj.run (dy, (dx, ())) (↑a, ↑w, ()) _

/-- The launch of `tableMul` over the `m` rows: the weights are a tensor `m x s`, the connectivity any buffer of
integers (`m * s` entries, row-major). -/
def tableMulT [KernelOps R] {m s n : Nat} (connB : AnyBuf R .int) (a : R^[m, s]) (u : R^[n]) : R^[m] :=
  (tableMul s).run () (connB, ↑a, ↑u, ()) (Fin m)

/-- The launch of `tableMulAdj` over the `n` sources: the transpose is the two buffers of `back : rel[s]`, the
pointer first. -/
def tableMulAdjT [KernelOps R] {m s : Nat} (n : Nat) (ptrB itemsB : AnyBuf R .int) (a : R^[m, s]) (w : R^[m]) :
    R^[n] :=
  (tableMulAdj s).run () (ptrB, itemsB, ↑a, ↑w, ()) (Fin n)

/-- The entry at an optional index: zero for nothing. -/
def optGet {I : Type} {nI : Nat} [IndexType I nI] (u : Tensor R I) : Option I → R
  | some j => u[j]
  | none => 0

end

/-! ### The device against the host -/

/-- The device results of the grid test, with its data. -/
structure GridOut (K : Type) where
  (kappa u w v dk y a b jv jk : Array K)

/-- The device results of the mesh test, with its data. -/
structure MeshOut (K : Type) where
  (kappa u w dk y b ydk yw : Array K)

/-- The device results of a pair: per offset the forward and the adjoint result; and `u`, `w`. -/
structure PairOut (K : Type) where
  (u w : Array K)
  (res : Array (Array K × Array K))

section

variable (K : Type) {KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K (CL K)]
  [CLReal K] [ROps K] [ROps KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
  [SmallTensorOps KCL KCLt] [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [TestReal K]
  [KernelOps K] [KernelOps KCL]

/-- Deterministic data in `[-1, 1]` (the values of the old test at `Float64`). -/
def g1 (seed i : Nat) : K :=
  TestReal.ofFloat ((Float.ofNat (((i + seed) * 7919 + 13) % 4001) - 2000.0) * 0.0005)

variable {K}

/-- A host tensor over any index type on the device. -/
def upI {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI] [TensorIndexType I nI q sh]
    (x : Tensor K I) : Tensor KCL I := Tensor.ofHost x

/-- The scalars of a device tensor over any index type. -/
def downI {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI] [TensorIndexType I nI q sh]
    (x : Tensor KCL I) : Array K := (Tensor.toHost x : Tensor K I).data.toArray

/-- Two arrays of scalars have the same bits. -/
def sameA (tag : String) (want got : Array K) : IO Unit :=
  check (mism want got == 0) s!"{tag} {TestReal.name K}: {mism want got} of {want.size} scalars differ ({firstDiff want got})"

variable (K)

/-- **The grid**: nodes `ny x nx`, cells `(ny - 1) x (nx - 1)`. -/
def gridTest (ny nx : Nat) : IO (GridOut K) := do
  let (my, mx) := (ny - 1, nx - 1)
  let field (seed : Nat) : Tensor K (Fin ny × Fin nx) := Tensor.ofFn fun ij => g1 K seed (ij.1.val * nx + ij.2.val)
  let cells (seed : Nat) (base : Float) : Tensor K (Fin my × Fin mx) :=
    Tensor.ofFn fun ij => TestReal.ofFloat base + g1 K seed (ij.1.val * mx + ij.2.val)
  let u := field 3
  let w := field 11
  let v := field 29
  let kappa := cells 5 1.5
  let dk := cells 17 0
  let z (n : Nat) : Tensor K (Fin n) := vec n fun _ => TestReal.ofFloat 0
  let w32 : Want := .code .i32
  let nm := s!"{ny}x{nx}"
  -- one launch of each kernel against the interpreter
  checkLaunch s!"varLap {nm}" varLap.toKernel () (↑kappa, ↑u, ()) [ny, nx] (z (ny * nx)) w32
  checkLaunch s!"varLapAdjU {nm}" varLapAdjU.toKernel () (↑kappa, ↑w, ()) [ny, nx] (z (ny * nx)) w32
  checkLaunch s!"varLapAdjKappa {nm}" varLapAdjKappa.toKernel () (↑w, ↑u, ()) [my, mx] (z (my * mx)) w32
  checkLaunch s!"varLapM {nm}" varLapM.toKernel () (↑kappa, ↑u, ()) [ny, nx] (z (ny * nx)) w32
  checkLaunch s!"varLapAdjUM {nm}" varLapAdjUM.toKernel () (↑kappa, ↑w, ()) [ny, nx] (z (ny * nx)) w32
  checkLaunch s!"varLapAdjKappaM {nm}" varLapAdjKappaM.toKernel () (↑w, ↑u, ()) [my, mx] (z (my * mx)) w32
  -- the instance: `ElemKernel.run` over the index types, on host tensors and on device tensors
  let kD : Tensor KCL (Fin my × Fin mx) := upI kappa
  let dkD : Tensor KCL (Fin my × Fin mx) := upI dk
  let uD : Tensor KCL (Fin ny × Fin nx) := upI u
  let wD : Tensor KCL (Fin ny × Fin nx) := upI w
  let vD : Tensor KCL (Fin ny × Fin nx) := upI v
  let yH : Tensor K (Fin ny × Fin nx) := varLap.run () (↑kappa, ↑u, ()) _
  let yD : Tensor KCL (Fin ny × Fin nx) := varLap.run () (↑kD, ↑uD, ()) _
  let y : Array K := downI yD
  sameA s!"varLap {nm}: host and device" yH.data.toArray y
  let aH : Tensor K (Fin ny × Fin nx) := varLapAdjU.run () (↑kappa, ↑w, ()) _
  let aD : Tensor KCL (Fin ny × Fin nx) := varLapAdjU.run () (↑kD, ↑wD, ()) _
  let a : Array K := downI aD
  sameA s!"varLapAdjU {nm}: host and device" aH.data.toArray a
  let bH : Tensor K (Fin my × Fin mx) := varLapAdjKappa.run () (↑w, ↑u, ()) _
  let bD : Tensor KCL (Fin my × Fin mx) := varLapAdjKappa.run () (↑wD, ↑uD, ()) _
  let b : Array K := downI bD
  sameA s!"varLapAdjKappa {nm}: host and device" bH.data.toArray b
  -- the kernels with multi-index loads compute the same bits, on the device
  let yM : Tensor KCL (Fin ny × Fin nx) := varLapM.run () (↑kD, ↑uD, ()) _
  let aM : Tensor KCL (Fin ny × Fin nx) := varLapAdjUM.run () (↑kD, ↑wD, ()) _
  let bM : Tensor KCL (Fin my × Fin mx) := varLapAdjKappaM.run () (↑wD, ↑uD, ()) _
  sameA s!"varLapM {nm}: the form with multi-index loads" y (downI yM)
  sameA s!"varLapAdjUM {nm}: the form with multi-index loads" a (downI aM)
  sameA s!"varLapAdjKappaM {nm}: the form with multi-index loads" b (downI bM)
  -- for the transpose identities
  let jv : Tensor KCL (Fin ny × Fin nx) := varLap.run () (↑kD, ↑vD, ()) _
  let jk : Tensor KCL (Fin ny × Fin nx) := varLap.run () (↑dkD, ↑uD, ()) _
  IO.println s!"Kernel: grid {nm} (cells {my}x{mx}) {TestReal.name K}: varLap, varLapAdjU, varLapAdjKappa through \
    the instance (ElemKernel.run): device = host = the form with multi-index loads on the device, bit for bit"
  return { kappa := kappa.data.toArray, u := u.data.toArray, w := w.data.toArray, v := v.data.toArray,
           dk := dk.data.toArray, y, a, b, jv := downI jv, jk := downI jk }

/-- The coordinate `c` of the node `i` of the mesh: a perturbed grid of `nx` nodes per row. -/
def coord (nx i c : Nat) : Float :=
  Float.ofNat (if c == 0 then i % nx else i / nx) +
    0.2 * ((Float.ofNat (((i + c * 777) * 7919 + 13) % 4001) - 2000.0) * 0.0005)

/-- The nodes of the triangle `t`: each cell of the grid is cut along a diagonal that depends on the cell. -/
def nodes (nx t : Nat) : Array Nat :=
  let cell := t / 2
  let n0 := (cell / (nx - 1)) * nx + cell % (nx - 1)
  if cell % 2 == 0 then (if t % 2 == 0 then #[n0, n0 + 1, n0 + nx + 1] else #[n0, n0 + nx + 1, n0 + nx])
  else (if t % 2 == 0 then #[n0, n0 + 1, n0 + nx] else #[n0 + 1, n0 + nx + 1, n0 + nx])

/-- **The unstructured mesh**: `nx x ny` nodes. -/
def meshTest (nx ny : Nat) : IO (MeshOut K) := do
  let nn := nx * ny
  let X : Tensor (SmallTensor K h(2)) (Fin nn) := vecs nn h(2) fun i c => TestReal.ofFloat (coord nx i c)
  let nt := 2 * (nx - 1) * (ny - 1)
  let conn : Array Int32 := (Array.range nt).flatMap fun t => (nodes nx t).map Int32.ofNat
  -- the transpose is built once, and checked once: after this no launch checks anything
  let T := Table.transpose nt 3 nn conn
  check T.check "the transpose of the connectivity fails the check"
  let nnz := T.items.size
  check (nnz == 3 * nt) s!"{nnz} items for {nt} triangles"
  let tri : Tensor Int32 (Fin nt × Fin 3) := Tensor.ofFn fun ta => conn[ta.1.val * 3 + ta.2.val]!
  let ptr : Tensor Int32 (Fin (nn + 1)) := Tensor.ofFn fun i => T.ptr[i.val]!
  let items : Tensor Int32 (Fin nnz) := Tensor.ofFn fun i => T.items[i.val]!
  let kappa : Tensor K (Fin nt) := vec nt fun i => TestReal.ofFloat 1.5 + g1 K 5 i
  let dk : Tensor K (Fin nt) := vec nt (g1 K 17)
  let u : Tensor K (Fin nn) := vec nn (g1 K 3)
  let w : Tensor K (Fin nn) := vec nn (g1 K 11)
  let z (n : Nat) : Tensor K (Fin n) := vec n fun _ => TestReal.ofFloat 0
  let w32 : Want := .code .i32
  -- the index buffers with the range of their storage type, and with their ranges (checked once, where the data
  -- is made): `items < 3 nt`, `ptr ≤ nnz`, `tri < nn`; then the launch fits 32-bit integers
  let some triR := AnyBuf.ofInt32In? (R := K) tri 0 (nn - 1) | throw (IO.userError "tri is out of range")
  let some ptrR := AnyBuf.ofInt32In? (R := K) ptr 0 nnz | throw (IO.userError "ptr is out of range")
  let some itemsR := AnyBuf.ofInt32In? (R := K) items 0 (3 * nt - 1) | throw (IO.userError "items is out of range")
  let some connB := T.connBuf? (R := K) | throw (IO.userError "the connectivity is out of range")
  let some ptrB := T.ptrBuf? (R := K) | throw (IO.userError "the pointer is out of range")
  let some itemsB := T.itemsBuf? (R := K) | throw (IO.userError "the items are out of range")
  let hostIns : Ins K p1Apply.sig.bufs :=
    (AnyBuf.ofTensorArr X, AnyBuf.ofInt32 tri, AnyBuf.ofInt32 ptr, AnyBuf.ofInt32 items, ↑kappa, ↑u, ())
  let rangedIns : Ins K p1Apply.sig.bufs := (AnyBuf.ofTensorArr X, triR, ptrR, itemsR, ↑kappa, ↑u, ())
  let relIns : Ins K p1ApplyR.sig.bufs := (AnyBuf.ofTensorArr X, connB, ptrB, itemsB, ↑kappa, ↑u, ())
  let adjIns : Ins K p1AdjKappa.sig.bufs := (AnyBuf.ofTensorArr X, AnyBuf.ofInt32 tri, ↑w, ↑u, ())
  -- one launch of each kernel against the interpreter
  checkLaunch "p1Apply (storage ranges)" p1Apply.toKernel () hostIns [nn] (z nn) (.code .i64)
  checkLaunch "p1Apply (checked ranges)" p1Apply.toKernel () rangedIns [nn] (z nn) w32
  checkLaunch "p1ApplyR (back : rel[3])" p1ApplyR.toKernel () relIns [nn] (z nn) w32
  checkLaunch "p1AdjKappa (storage ranges)" p1AdjKappa.toKernel () adjIns [nt] (z nt) (.code .i64)
  checkLaunch "p1AdjKappa (checked ranges)" p1AdjKappa.toKernel () (AnyBuf.ofTensorArr X, triR, ↑w, ↑u, ()) [nt]
    (z nt) w32
  -- the instance on device tensors. The buffers of integers: host buffers (uploaded by every launch) …
  let XD : Tensor (SmallTensor KCL h(2)) (Fin nn) := Tensor.ofHost X
  let kD : Tensor KCL (Fin nt) := upI kappa
  let dkD : Tensor KCL (Fin nt) := upI dk
  let uD : Tensor KCL (Fin nn) := upI u
  let wD : Tensor KCL (Fin nn) := upI w
  let yH : Tensor K (Fin nn) := p1Apply.run () hostIns (Fin nn)
  let applyD (k : Tensor KCL (Fin nt)) (v : Tensor KCL (Fin nn)) : Array K :=
    downI (p1Apply.run () (AnyBuf.ofTensorArr XD, AnyBuf.ofInt32 tri, AnyBuf.ofInt32 ptr, AnyBuf.ofInt32 items, ↑k, ↑v, ())
      (Fin nn) : Tensor KCL (Fin nn))
  let y := applyD kD uD
  sameA "p1Apply, host buffers of integers: host and device" yH.data.toArray y
  -- … host buffers with their checked ranges, moved to the device once (`AnyBuf.toDevice`) …
  let triD : AnyBuf KCL .int := triR.toDevice
  let ptrD : AnyBuf KCL .int := ptrR.toDevice
  let itemsD : AnyBuf KCL .int := itemsR.toDevice
  let yR : Tensor KCL (Fin nn) := p1Apply.run () (AnyBuf.ofTensorArr XD, triD, ptrD, itemsD, ↑kD, ↑uD, ()) (Fin nn)
  sameA "p1Apply, the integers on the device with their ranges" yH.data.toArray (downI yR)
  -- … and device buffers (`AnyBuf.ofCLInt32`: the range of the storage type)
  let triC : AnyBuf KCL .int := AnyBuf.ofCLInt32 (CLBuffer.ofBuffer tri.data) [nt, 3]
  let ptrC : AnyBuf KCL .int := AnyBuf.ofCLInt32 (CLBuffer.ofBuffer ptr.data) [nn + 1]
  let itemsC : AnyBuf KCL .int := AnyBuf.ofCLInt32 (CLBuffer.ofBuffer items.data) [nnz]
  let yC : Tensor KCL (Fin nn) := p1Apply.run () (AnyBuf.ofTensorArr XD, triC, ptrC, itemsC, ↑kD, ↑uD, ()) (Fin nn)
  sameA "p1Apply, device buffers of integers (AnyBuf.ofCLInt32)" yH.data.toArray (downI yC)
  -- the transpose as one input `back : rel[3]`, the buffers of the table on the device
  let relD : Ins KCL p1ApplyR.sig.bufs :=
    (AnyBuf.ofTensorArr XD, connB.toDevice, ptrB.toDevice, itemsB.toDevice, ↑kD, ↑uD, ())
  let yRel : Tensor KCL (Fin nn) := p1ApplyR.run () relD (Fin nn)
  sameA "p1ApplyR (the relation as one input) against p1Apply" y (downI yRel)
  let bH : Tensor K (Fin nt) := p1AdjKappa.run () adjIns (Fin nt)
  let bD : Tensor KCL (Fin nt) := p1AdjKappa.run () (AnyBuf.ofTensorArr XD, triD, ↑wD, ↑uD, ()) (Fin nt)
  let b : Array K := downI bD
  sameA "p1AdjKappa: host and device" bH.data.toArray b
  IO.println s!"Kernel: P1 mesh ({nt} triangles, {nn} nodes, {nnz} items of the transpose) {TestReal.name K}: \
    p1Apply through the instance with host buffers of integers, with the integers on the device \
    (AnyBuf.toDevice) and with device buffers (AnyBuf.ofCLInt32), p1ApplyR (back : rel[3]), p1AdjKappa: device = \
    host, bit for bit"
  -- the counters of one launch: the integers on the device, and as host buffers
  let k := p1ApplyR.toKernel
  let zD ← inside (fun (t : Tensor K (Fin nn)) => (Tensor.ofHost t : Tensor KCL (Fin nn))) (z nn)
  let zD2 ← inside (fun (t : Tensor K (Fin nn)) => (Tensor.ofHost t : Tensor KCL (Fin nn))) (z nn)
  let _ ← inside (fun (t : Tensor KCL (Fin nn)) => (downI t : Array K).size) yRel
  let c0 ← OpenCL.counters
  let d1 ← inside (fun (i : Tensor KCL (Fin nn)) => devRun k () relD [nn] i) zD
  let onDev := (← OpenCL.counters) - c0
  sameA "p1ApplyR, one launch with the integers on the device" y (downI d1)
  check (onDev.kernelLaunches == 1 && onDev.bytesUp == 0 && onDev.hostSyncs == 0)
    s!"p1ApplyR {TestReal.name K}, the integers on the device: {onDev.kernelLaunches} launches, {onDev.bytesUp} \
      bytes up, {onDev.hostSyncs} syncs, expected 1, 0, 0"
  let some connK := T.connBuf? (R := KCL) | throw (IO.userError "the connectivity is out of range")
  let some ptrK := T.ptrBuf? (R := KCL) | throw (IO.userError "the pointer is out of range")
  let some itemsK := T.itemsBuf? (R := KCL) | throw (IO.userError "the items are out of range")
  let relH : Ins KCL p1ApplyR.sig.bufs := (AnyBuf.ofTensorArr XD, connK, ptrK, itemsK, ↑kD, ↑uD, ())
  let c2 ← OpenCL.counters
  let d2 ← inside (fun (i : Tensor KCL (Fin nn)) => devRun k () relH [nn] i) zD2
  let onHost := (← OpenCL.counters) - c2
  sameA "p1ApplyR, one launch with host buffers of integers" y (downI d2)
  let ibytes := 4 * (3 * nt + (nn + 1) + nnz)
  check (onHost.kernelLaunches == 1 && onHost.bytesUp == ibytes && onHost.hostSyncs == 0
      && onHost.allocations == onDev.allocations + 3)
    s!"p1ApplyR {TestReal.name K}, host buffers of integers: {onHost.kernelLaunches} launches, {onHost.bytesUp} \
      bytes up, {onHost.allocations} allocations, {onHost.hostSyncs} syncs, expected 1, {ibytes}, \
      {onDev.allocations + 3}, 0"
  IO.println s!"Kernel: p1ApplyR {TestReal.name K}, one launch: the integers on the device: {onDev.kernelLaunches} \
    launch, {onDev.bytesUp} bytes up, {onDev.allocations} allocations; as host buffers: {onHost.bytesUp} bytes up, \
    {onHost.allocations} allocations"
  return { kappa := kappa.data.toArray, u := u.data.toArray, w := w.data.toArray, dk := dk.data.toArray, y, b,
           ydk := applyD dkD uD, yw := applyD kD wD }

/-- The offsets of the pairs. -/
def offsets : List (Int × Int) := [(0, 0), (1, -2), (-3, 4), (0, 5), (-12, 1), (2, 2)]

/-- **A pair on a grid**: `fwd` over the nodes `ny x nx` reads sources `my x mx`, `adj` is its adjoint; the
device against the host and against the specification side (`shiftPt`), bit for bit. Where the shifted
point is outside the grid of the sources, `shiftMul` multiplies by the zero it loads (`timesZero`: the result has
the sign of `-0` for a negative weight) and `gridMul` adds nothing. -/
def pairTest (name : String) (timesZero : Bool)
    (lf : Int → Int → {ny nx my mx : Nat} → Tensor K (Fin ny × Fin nx) → Tensor K (Fin my × Fin mx) → IO Unit)
    (la : Int → Int → {ny nx : Nat} → (my mx : Nat) → Tensor K (Fin ny × Fin nx) → Tensor K (Fin ny × Fin nx) → IO Unit)
    (fwd : {R Rs : Type} → [ROps R] → {Rt : {r : Rank} → Shape r → Type} → [SmallTensorOps R Rt] →
      [HasDefaultFlatRepr R Rs] → [ArrayType Rs R] → [KernelOps R] → {ny nx my mx : Nat} → Int → Int → R^[ny, nx] →
      R^[my, mx] → R^[ny, nx])
    (adj : {R Rs : Type} → [ROps R] → {Rt : {r : Rank} → Shape r → Type} → [SmallTensorOps R Rt] →
      [HasDefaultFlatRepr R Rs] → [ArrayType Rs R] → [KernelOps R] → {ny nx : Nat} → (my mx : Nat) → Int → Int →
      R^[ny, nx] → R^[ny, nx] → R^[my, mx]) : IO (PairOut K) := do
  let (ny, nx, my, mx) := (13, 9, 11, 14)
  let a : Tensor K (Fin ny × Fin nx) := Tensor.ofFn fun ij => g1 K 3 (ij.1.val * nx + ij.2.val)
  let w : Tensor K (Fin ny × Fin nx) := Tensor.ofFn fun ij => g1 K 11 (ij.1.val * nx + ij.2.val)
  let u : Tensor K (Fin my × Fin mx) := Tensor.ofFn fun ij => g1 K 29 (ij.1.val * mx + ij.2.val)
  let aD : Tensor KCL (Fin ny × Fin nx) := upI a
  let wD : Tensor KCL (Fin ny × Fin nx) := upI w
  let uD : Tensor KCL (Fin my × Fin mx) := upI u
  let mut res : Array (Array K × Array K) := #[]
  for (dy, dx) in offsets do
    -- one launch of each kernel against the interpreter
    lf dy dx a u
    la dy dx my mx a w
    -- the instance, and the specification side
    let yH : Tensor K (Fin ny × Fin nx) := fwd dy dx a u
    let yD : Tensor KCL (Fin ny × Fin nx) := fwd dy dx aD uD
    let y : Array K := downI yD
    let yS : Tensor K (Fin ny × Fin nx) := Tensor.ofFn fun i =>
      match shiftPt my mx dy dx i.1.val i.2.val with
      | some j => a[i] * u[j]
      | none => if timesZero then a[i] * 0 else 0
    sameA s!"{name} ({dy}, {dx}): host and device" yH.data.toArray y
    sameA s!"{name} ({dy}, {dx}): the device and the specification" yS.data.toArray y
    let bH : Tensor K (Fin my × Fin mx) := adj my mx dy dx a w
    let bD : Tensor KCL (Fin my × Fin mx) := adj my mx dy dx aD wD
    let b : Array K := downI bD
    let bS : Tensor K (Fin my × Fin mx) := Tensor.ofFn fun j =>
      match shiftPt ny nx (-dy) (-dx) j.1.val j.2.val with
      | some i => a[i] * w[i]
      | none => 0
    sameA s!"{name}Adj ({dy}, {dx}): host and device" bH.data.toArray b
    sameA s!"{name}Adj ({dy}, {dx}): the device and the specification" bS.data.toArray b
    res := res.push (y, b)
  IO.println s!"Kernel: {name} / {name}Adj {TestReal.name K} ({ny}x{nx} from {my}x{mx}, {offsets.length} offsets) \
    through the instance: device = host = the specification side (shiftPt), bit for bit"
  return { u := u.data.toArray, w := w.data.toArray, res }

/-- **The pair of a table**: `m` rows of `s` slots into `n` sources, a seventh of its entries nothing, its
transpose built and checked once; the device against the host and against loops over the table, bit for bit. -/
def tablePair : IO (PairOut K) := do
  let (m, s, n) := (57, 5, 23)
  let conn : Array Int32 := Array.ofFn fun (p : Fin (m * s)) =>
    if p.val % 7 == 3 then -1 else Int32.ofNat ((p.val * 7919 + 13) % 4001 % n)
  let T := Table.transpose m s n conn
  check T.check "the transpose of the table fails the check"
  let some connH := T.connBuf? (R := K) | throw (IO.userError "the table is out of range")
  let some ptrH := T.ptrBuf? (R := K) | throw (IO.userError "the pointer is out of range")
  let some itemsH := T.itemsBuf? (R := K) | throw (IO.userError "the items are out of range")
  let a : Tensor K (Fin m × Fin s) := Tensor.ofFn fun ik => g1 K 3 (ik.1.val * s + ik.2.val)
  let u : Tensor K (Fin n) := vec n (g1 K 29)
  let w : Tensor K (Fin m) := vec m (g1 K 11)
  let (aA, uA, wA) := (a.data.toArray, u.data.toArray, w.data.toArray)
  let zero : K := TestReal.ofFloat 0
  let z (n : Nat) : Tensor K (Fin n) := vec n fun _ => zero
  -- one launch of each kernel against the interpreter: 32-bit launches
  checkLaunch s!"tableMul {s}" (tableMul s).toKernel () (connH, ↑a, ↑u, ()) [m] (z m) (.code .i32)
  checkLaunch s!"tableMulAdj {s}" (tableMulAdj s).toKernel () (ptrH, itemsH, ↑a, ↑w, ()) [n] (z n) (.code .i32)
  -- the instance, with the buffers of the table on the device
  let aD : Tensor KCL (Fin m × Fin s) := upI a
  let uD : Tensor KCL (Fin n) := upI u
  let wD : Tensor KCL (Fin m) := upI w
  let yH : Tensor K (Fin m) := tableMulT connH a u
  let yD : Tensor KCL (Fin m) := tableMulT connH.toDevice aD uD
  let y : Array K := downI yD
  let yS : Array K := Array.ofFn fun (i : Fin m) => (List.range s).foldl (fun acc k =>
    let c := conn[i.val * s + k]!.toInt
    acc + aA.getD (i.val * s + k) zero * (if 0 ≤ c ∧ c < n then uA.getD c.toNat zero else zero)) zero
  sameA "tableMul: host and device" yH.data.toArray y
  sameA "tableMul: the device and the specification" yS y
  let bH : Tensor K (Fin n) := tableMulAdjT n ptrH itemsH a w
  let bD : Tensor KCL (Fin n) := tableMulAdjT n ptrH.toDevice itemsH.toDevice aD wD
  let b : Array K := downI bD
  let bS : Array K := Array.ofFn fun (j : Fin n) =>
    (List.range (T.ptr[j.val + 1]!.toInt - T.ptr[j.val]!.toInt).toNat).foldl (fun acc k' =>
      let p := T.items[T.ptr[j.val]!.toInt.toNat + k']!.toInt.toNat
      acc + aA.getD p zero * wA.getD (p / s) zero) zero
  sameA "tableMulAdj: host and device" bH.data.toArray b
  sameA "tableMulAdj: the device and the specification" bS b
  -- the table as a device buffer with the range of its storage type (`AnyBuf.ofCLInt32`)
  let connT : Tensor Int32 (Fin (m * s)) := Tensor.ofFn fun p => conn[p.val]!
  let connC : AnyBuf KCL .int := AnyBuf.ofCLInt32 (CLBuffer.ofBuffer connT.data) [m, s]
  let yC : Tensor KCL (Fin m) := tableMulT connC aD uD
  sameA "tableMul, the table as a device buffer (AnyBuf.ofCLInt32)" yH.data.toArray (downI yC)
  IO.println s!"Kernel: tableMul / tableMulAdj {TestReal.name K} ({m} rows of {s} slots into {n} sources, \
    {T.items.size} items, 'back : rel[s]' with s a Lean variable) through the instance, the buffers of the table on \
    the device: device = host = the specification side, bit for bit"
  return { u := uA, w := wA, res := #[(y, b)] }

/-- Everything at one precision. -/
def all : IO (Array (Nat × Nat × GridOut K) × MeshOut K × PairOut K × PairOut K × PairOut K) := do
  let mut grids := #[]
  for (ny, nx) in [(37, 29), (2, 2), (2, 9)] do
    grids := grids.push (ny, nx, ← gridTest K ny nx)
  let mesh ← meshTest K 9 7
  let z (n : Nat) : Tensor K (Fin n) := vec n fun _ => TestReal.ofFloat 0
  let p1 ← pairTest K "shiftMul" true
    (fun dy dx {ny nx _ _} a u => checkLaunch s!"shiftMul ({dy}, {dx})" shiftMul.toKernel (dy, (dx, ())) (↑a, ↑u, ())
      [ny, nx] (z (ny * nx)) (.code .i32))
    (fun dy dx {_ _} my mx a w => checkLaunch s!"shiftMulAdj ({dy}, {dx})" shiftMulAdj.toKernel (dy, (dx, ()))
      (↑a, ↑w, ()) [my, mx] (z (my * mx)) (.code .i32))
    shiftMulT shiftMulAdjT
  let p2 ← pairTest K "gridMul" false
    (fun dy dx {ny nx _ _} a u => checkLaunch s!"gridMul ({dy}, {dx})" gridMul.toKernel (dy, (dx, ())) (↑a, ↑u, ())
      [ny, nx] (z (ny * nx)) (.code .i32))
    (fun dy dx {_ _} my mx a w => checkLaunch s!"gridMulAdj ({dy}, {dx})" gridMulAdj.toKernel (dy, (dx, ()))
      (↑a, ↑w, ()) [my, mx] (z (my * mx)) (.code .i32))
    gridMulT gridMulAdjT
  let p3 ← tablePair K
  return (grids, mesh, p1, p2, p3)

end

/-! ### The device results at `Float64` against the references in plain Lean -/

/-- The grid: the mirrors bit for bit, the textbook and scatter-add loops within rounding, the transpose
identities. -/
def gridRefs (ny nx : Nat) (o : GridOut Float64) : IO Unit := do
  sameA s!"varLap {ny}x{nx}: the device and its mirror" (varLapMirror ny nx o.kappa o.u) o.y
  sameA s!"varLapAdjU {ny}x{nx}: the device and its mirror" (varLapAdjUMirror ny nx o.kappa o.w) o.a
  sameA s!"varLapAdjKappa {ny}x{nx}: the device and its mirror" (varLapAdjKappaMirror ny nx o.w o.u) o.b
  let e1 := maxDiff o.y (varLapText ny nx o.kappa o.u)
  check (e1 ≤ 1e-13) s!"varLap {ny}x{nx} differs from the textbook loop by {e1}"
  let e2 := maxDiff o.a (adjUScatter ny nx o.kappa o.w)
  check (e2 ≤ 1e-13) s!"varLapAdjU {ny}x{nx} differs from the scatter-add loop by {e2}"
  let e3 := maxDiff o.b (adjKappaScatter ny nx o.w o.u)
  check (e3 ≤ 1e-13) s!"varLapAdjKappa {ny}x{nx} differs from the scatter-add loop by {e3}"
  let lhsU := dotA o.jv o.w
  let rhsU := dotA o.v o.a
  let dU := (lhsU - rhsU).abs / (lhsU.abs + 1e-300)
  check (dU ≤ 1e-12) s!"varLap {ny}x{nx}: ⟨J_u v, w⟩ = {lhsU}, ⟨v, J_uᵀ w⟩ = {rhsU}"
  let lhsK := dotA o.jk o.w
  let rhsK := dotA o.dk o.b
  let dK := (lhsK - rhsK).abs / (lhsK.abs + 1e-300)
  check (dK ≤ 1e-12) s!"varLap {ny}x{nx}: ⟨J_κ δκ, w⟩ = {lhsK}, ⟨δκ, J_κᵀ w⟩ = {rhsK}"
  IO.println s!"Kernel: grid {ny}x{nx} Float64, the device results: = the mirrors in plain Lean, bit for bit; \
    textbook/scatter-add loops within {sci e1}, {sci e2}, {sci e3}; <J_u v, w> = {lhsU} vs <v, J_u^T w> = {rhsU} (rel. {sci dU}); \
    <J_k dk, w> = {lhsK} vs <dk, J_k^T w> = {rhsK} (rel. {sci dK})"

/-- The mesh: the textbook loops over the triangles (`K = (b_i b_j + c_i c_j) / 4A`, scattered into the nodes)
within rounding, the transpose identity in `κ` and the symmetry in `u`. -/
def meshRefs (nx ny : Nat) (o : MeshOut Float64) : IO Unit := do
  let nn := nx * ny
  let nt := 2 * (nx - 1) * (ny - 1)
  let mut yRef : Array Float := Array.replicate nn 0
  let mut bRef : Array Float := Array.replicate nt 0
  for t in [0:nt] do
    let ns := nodes nx t
    let p (a : Nat) : Float × Float := (coord nx ns[a]! 0, coord nx ns[a]! 1)
    let bb := #[(p 1).2 - (p 2).2, (p 2).2 - (p 0).2, (p 0).2 - (p 1).2]
    let cc := #[(p 2).1 - (p 1).1, (p 0).1 - (p 2).1, (p 1).1 - (p 0).1]
    let area := (((p 1).1 - (p 0).1) * ((p 2).2 - (p 0).2) - ((p 2).1 - (p 0).1) * ((p 1).2 - (p 0).2)).abs / 2
    for a in [0:3] do
      let mut r : Float := 0
      for c in [0:3] do
        r := r + (bb[a]! * bb[c]! + cc[a]! * cc[c]!) / (4 * area) * o.u[ns[c]!]!
      yRef := yRef.modify ns[a]! (· + o.kappa[t]! * r)
      bRef := bRef.modify t (· + o.w[ns[a]!]! * r)
  let e1 := maxDiff o.y yRef
  let e2 := maxDiff o.b bRef
  check (e1 ≤ 1e-12) s!"p1Apply differs from the scatter assembly by {e1}"
  check (e2 ≤ 1e-12) s!"p1AdjKappa differs from the textbook loop by {e2}"
  let lhsK := dotA o.ydk o.w
  let rhsK := dotA o.dk o.b
  let dK := (lhsK - rhsK).abs / (lhsK.abs + 1e-300)
  check (dK ≤ 1e-12) s!"p1: ⟨J_κ δκ, w⟩ = {lhsK}, ⟨δκ, J_κᵀ w⟩ = {rhsK}"
  let lhsU := dotA o.y o.w
  let rhsU := dotA o.u o.yw
  let dU := (lhsU - rhsU).abs / (lhsU.abs + 1e-300)
  check (dU ≤ 1e-12) s!"p1: ⟨A u, w⟩ = {lhsU}, ⟨u, A w⟩ = {rhsU}"
  IO.println s!"Kernel: P1 mesh Float64, the device results: scatter assembly within {sci e1}, {sci e2}; <J_k dk, w> = \
    {lhsK} vs <dk, J_k^T w> = {rhsK} (rel. {sci dK}); <A u, w> vs <u, A w> rel. {sci dU}"

/-- The adjoint identity of a pair on the device results, within rounding. -/
def pairRefs (name : String) (nonzero : Bool) (o : PairOut Float64) : IO Unit := do
  let mut worst : Float := 0
  for (y, b) in o.res do
    let (lhs, rhs) := (dotA y o.w, dotA o.u b)
    let d := (lhs - rhs).abs
    worst := max worst d
    check ((!nonzero || lhs.abs ≥ 1e-3) && d ≤ 1e-13) s!"{name}: the adjoint identity fails: {lhs} vs {rhs}"
  IO.println s!"Kernel: {name} Float64, the device results: the adjoint identity <A u, w> = <u, A^T w> within {sci worst}"

/-- The checker of a transpose rejects wrong transposes: an item moved to another row, an item twice, an item
missing; and a range that does not hold is not accepted (host only, as in the old test). -/
def checkers : IO Unit := do
  let (nx, ny) := (9, 7)
  let nn := nx * ny
  let nt := 2 * (nx - 1) * (ny - 1)
  let conn : Array Int32 := (Array.range nt).flatMap fun t => (nodes nx t).map Int32.ofNat
  let T := Table.transpose nt 3 nn conn
  let nnz := T.items.size
  let swapped := { T with items := (T.items.set! 0 T.items[nnz - 1]!).set! (nnz - 1) T.items[0]! }
  let twice := { T with items := T.items.set! 1 T.items[0]! }
  let short := { T with ptr := T.ptr.set! nn (T.ptr[nn]! - 1) }
  check (T.check && !swapped.check && !twice.check && !short.check) "the checker accepts a wrong transpose"
  let items : Tensor Int32 (Fin nnz) := Tensor.ofFn fun i => T.items[i.val]!
  check ((AnyBuf.ofInt32In? (R := Float32) items 0 (3 * nt - 2)).isNone) "a range that does not hold is accepted"
  IO.println "Kernel: Table.check rejects three corrupted transposes; AnyBuf.ofInt32In? rejects a range that does not hold"

def run : IO Unit := do
  checkers
  let _ ← all Float32
  if ← hasFp64 then
    let (grids, mesh, p1, p2, p3) ← all Float64
    for (ny, nx, o) in grids do gridRefs ny nx o
    meshRefs 9 7 mesh
    pairRefs "shiftMul / shiftMulAdj" false p1
    pairRefs "gridMul / gridMulAdj" false p2
    pairRefs "tableMul / tableMulAdj" true p3
  else IO.println "Kernel: Float64 skipped (the device has no double precision)"

end OpenCLTests.KernelRelations
