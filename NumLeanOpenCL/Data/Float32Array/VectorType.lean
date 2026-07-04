import NumLean.Interfaces.VectorType.Basic
import NumLeanOpenCL.Data.Float32Array.Basic

namespace NumLean

/-- Length-indexed OpenCL-backed Float32 vector for NumLean interfaces. -/
structure OpenCLFloat32Vector (n : Nat) where
  data : OpenCLFloat32Array
  h_size : data.size = n

namespace OpenCLFloat32Vector

attribute [ext] OpenCLFloat32Vector

def toVector {n : Nat} (xs : OpenCLFloat32Vector n) : Vector Float32 n :=
  Vector.mk xs.data.data (by change xs.data.size = n; exact xs.h_size)

def fromVector {n : Nat} (xs : Vector Float32 n) : OpenCLFloat32Vector n :=
  { data := OpenCLFloat32Array.ofArray xs.toArray
    h_size := by simp [OpenCLFloat32Array.ofArray, OpenCLFloat32Array.size, Vector.size_toArray] }

def emptyWithCapacity (c : Nat) : OpenCLFloat32Vector 0 where
  data := OpenCLFloat32Array.emptyWithCapacity c
  h_size := by simp [OpenCLFloat32Array.emptyWithCapacity, OpenCLFloat32Array.size]

def get {n : Nat} (xs : OpenCLFloat32Vector n) (i : Nat) (h : i < n) : Float32 :=
  xs.data.get i (by rw [xs.h_size]; exact h)

def set {n : Nat} (xs : OpenCLFloat32Vector n) (i : Nat) (x : Float32) (h : i < n) :
    OpenCLFloat32Vector n where
  data := xs.data.set i x (by rw [xs.h_size]; exact h)
  h_size := by simpa [OpenCLFloat32Array.set, OpenCLFloat32Array.size] using xs.h_size

def pop {n : Nat} (xs : OpenCLFloat32Vector (n + 1)) : OpenCLFloat32Vector n where
  data := xs.data.pop
  h_size := by
    have h := congrArg Nat.pred xs.h_size
    simpa [OpenCLFloat32Array.pop, OpenCLFloat32Array.size, Nat.pred_eq_sub_one] using h

def replicate (n : Nat) (x : Float32) : OpenCLFloat32Vector n where
  data := OpenCLFloat32Array.replicate n x
  h_size := by simp [OpenCLFloat32Array.replicate, OpenCLFloat32Array.size]

def swap {n : Nat} (xs : OpenCLFloat32Vector n) (i j : Nat) (hi : i < n) (hj : j < n) :
    OpenCLFloat32Vector n where
  data := xs.data.swapAt i j (by rw [xs.h_size]; exact hi) (by rw [xs.h_size]; exact hj)
  h_size := by simpa [OpenCLFloat32Array.swapAt, OpenCLFloat32Array.set, OpenCLFloat32Array.size] using xs.h_size

def push {n : Nat} (xs : OpenCLFloat32Vector n) (x : Float32) : OpenCLFloat32Vector (n + 1) where
  data := xs.data.push x
  h_size := by simpa [OpenCLFloat32Array.push, OpenCLFloat32Array.size] using xs.h_size

def append {m n : Nat} (xs : OpenCLFloat32Vector m) (ys : OpenCLFloat32Vector n) :
    OpenCLFloat32Vector (m + n) where
  data := xs.data.append ys.data
  h_size := by
    have hx : xs.data.data.size = m := by simpa [OpenCLFloat32Array.size] using xs.h_size
    have hy : ys.data.data.size = n := by simpa [OpenCLFloat32Array.size] using ys.h_size
    simp [OpenCLFloat32Array.append, OpenCLFloat32Array.size, hx, hy]

@[simp]
theorem fromVector_toVector {n : Nat} (xs : OpenCLFloat32Vector n) :
    fromVector (toVector xs) = xs := by
  cases xs with
  | mk data h_size =>
    cases h_size
    simp [toVector, fromVector, OpenCLFloat32Array.ofArray]

@[simp]
theorem toVector_fromVector {n : Nat} (xs : Vector Float32 n) :
    toVector (fromVector xs) = xs := by
  cases xs
  rfl

instance : VectorType OpenCLFloat32Vector Float32 where
  toVector := toVector
  fromVector := fromVector
  left_inv := fromVector_toVector
  right_inv := toVector_fromVector
  emptyWithCapacity := emptyWithCapacity
  get := get
  get_spec := by
    intros
    rfl
  set := set
  set_spec := by
    intro n xs i a h
    cases xs with
    | mk data h_size =>
      cases data
      cases h_size
      rfl
  pop := pop
  pop_spec := by
    intro n xs
    cases xs with
    | mk data h_size =>
      cases data
      rfl
  replicate := replicate
  replicate_spec := by
    intro n a
    rfl
  swap := swap
  swap_spec := by
    intro n xs i j hi hj
    cases xs with
    | mk data h_size =>
      cases data
      cases h_size
      rfl
  push := push
  push_spec := by
    intro n xs a
    cases xs with
    | mk data h_size =>
      cases data
      cases h_size
      rfl
  append := append
  append_spec := by
    intro m n xs ys
    cases xs with
    | mk xdata xsize =>
    cases ys with
    | mk ydata ysize =>
      cases xdata
      cases ydata
      cases xsize
      cases ysize
      rfl

end OpenCLFloat32Vector

end NumLean
