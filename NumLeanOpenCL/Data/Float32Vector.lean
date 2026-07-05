module

public import NumLean.Data.Scalars.Float32.VectorType
public import NumLean.Data.Scalars.Float32.Float32Vector

@[expose] public section

namespace NumLean

/-- Experimental OpenCL-backed Float32 vector with a `Vector` specification field. -/
structure OpenCLFloat32Vector' (n : Nat) where
  data : Vector Float32 n

instance {n : Nat} : Nonempty (OpenCLFloat32Vector' n) :=
  ⟨⟨Vector.replicate n 0⟩⟩

instance {n : Nat} : Nonempty (Float32Vector n) :=
  ⟨Float32Vector.ofVector (Vector.replicate n 0)⟩

/-- Device-resident scalar for the experimental vector backend. -/
abbrev OpenCLFloat32' := OpenCLFloat32Vector' 1

namespace OpenCLFloat32Vector'

attribute [ext] OpenCLFloat32Vector'

@[extern "numlean_opencl_float32vector_fromFloat32Vector"]
def fromFloat32Vector {n : Nat} (xs : Float32Vector n) : OpenCLFloat32Vector' n :=
  ⟨Float32Vector.toVector xs⟩

@[extern "numlean_opencl_float32vector_toFloat32Vector"]
def toFloat32Vector {n : Nat} (xs : @& OpenCLFloat32Vector' n) : Float32Vector n :=
  Float32Vector.ofVector xs.data

def fromHostVector {n : Nat} (xs : Vector Float32 n) : OpenCLFloat32Vector' n :=
  fromFloat32Vector (Float32Vector.ofVector xs)

def toHostVector {n : Nat} (xs : OpenCLFloat32Vector' n) : Vector Float32 n :=
  let ys := toFloat32Vector xs
  Vector.ofFn fun i : Fin n => ys[i]

attribute [implemented_by fromHostVector] OpenCLFloat32Vector'.mk
attribute [implemented_by toHostVector] OpenCLFloat32Vector'.data

def ofFloat32 (x : Float32) : OpenCLFloat32' :=
  fromHostVector #v[x]

def toFloat32 (x : OpenCLFloat32') : Float32 :=
  (toHostVector x)[0]

@[extern "numlean_opencl_float32vector_emptyWithCapacity"]
def emptyWithCapacity (c : @& Nat) : OpenCLFloat32Vector' 0 :=
  fromHostVector (Vector.emptyWithCapacity c)

@[extern "numlean_opencl_float32vector_getHost"]
def getHost {n : Nat} (xs : @& OpenCLFloat32Vector' n) (i : @& Nat) (h : i < n) : Float32 :=
  (toHostVector xs)[i]'h

@[extern "numlean_opencl_float32vector_get"]
def get {n : Nat} (xs : @& OpenCLFloat32Vector' n) (i : @& Nat) (h : i < n) : OpenCLFloat32' :=
  ofFloat32 ((toHostVector xs)[i]'h)

@[extern "numlean_opencl_float32vector_setHost"]
def setHost {n : Nat} (xs : OpenCLFloat32Vector' n) (i : @& Nat) (x : Float32) (h : i < n) :
    OpenCLFloat32Vector' n :=
  fromHostVector ((toHostVector xs).set i x h)

@[extern "numlean_opencl_float32vector_set"]
def set {n : Nat} (xs : OpenCLFloat32Vector' n) (i : @& Nat) (x : OpenCLFloat32') (h : i < n) :
    OpenCLFloat32Vector' n :=
  setHost xs i (toFloat32 x) h

@[extern "numlean_opencl_float32vector_pop"]
def pop {n : Nat} (xs : OpenCLFloat32Vector' (n + 1)) : OpenCLFloat32Vector' n :=
  fromHostVector (toHostVector xs).pop

@[extern "numlean_opencl_float32vector_replicate"]
def replicate (n : @& Nat) (x : OpenCLFloat32') : OpenCLFloat32Vector' n :=
  fromHostVector (Vector.replicate n (toFloat32 x))

@[extern "numlean_opencl_float32vector_swap"]
def swap {n : Nat} (xs : OpenCLFloat32Vector' n) (i j : @& Nat)
    (hi : i < n) (hj : j < n) : OpenCLFloat32Vector' n :=
  fromHostVector (((toHostVector xs).set i ((toHostVector xs)[j]'hj) hi).set j ((toHostVector xs)[i]'hi) hj)

@[extern "numlean_opencl_float32vector_push"]
def push {n : Nat} (xs : OpenCLFloat32Vector' n) (x : OpenCLFloat32') : OpenCLFloat32Vector' (n + 1) :=
  fromHostVector ((toHostVector xs).push (toFloat32 x))

@[extern "numlean_opencl_float32vector_append"]
def append {m n : Nat} (xs : OpenCLFloat32Vector' m) (ys : OpenCLFloat32Vector' n) :
    OpenCLFloat32Vector' (m + n) :=
  fromHostVector ((toHostVector xs).append (toHostVector ys))

def toVector {n : Nat} (xs : OpenCLFloat32Vector' n) : Vector OpenCLFloat32' n :=
  Vector.ofFn fun i : Fin n => ofFloat32 xs.data[i]

def fromVector {n : Nat} (xs : Vector OpenCLFloat32' n) : OpenCLFloat32Vector' n :=
  ⟨Vector.ofFn fun i : Fin n => toFloat32 xs[i]⟩

@[simp]
theorem toHostVector_fromHostVector {n : Nat} (xs : Vector Float32 n) :
    toHostVector (fromHostVector xs) = xs := by
  ext i h
  simp [toHostVector, fromHostVector, toFloat32Vector, fromFloat32Vector]
  change (Float32Vector.ofVector xs)[i]'h = xs[i]'h
  rw [← Float32Vector.getElem_toVector (Float32Vector.ofVector xs) i h,
    Float32Vector.toVector_ofVector]

@[simp]
theorem fromHostVector_toHostVector {n : Nat} (xs : OpenCLFloat32Vector' n) :
    fromHostVector (toHostVector xs) = xs := by
  cases xs with
  | mk data =>
    simp [fromHostVector, fromFloat32Vector]
    ext i h
    simp [toHostVector, toFloat32Vector]
    change (Float32Vector.ofVector data)[i]'h = data[i]'h
    rw [← Float32Vector.getElem_toVector (Float32Vector.ofVector data) i h,
      Float32Vector.toVector_ofVector]

@[simp]
theorem toFloat32_ofFloat32 (x : Float32) : toFloat32 (ofFloat32 x) = x := by
  simp [toFloat32, ofFloat32, toHostVector_fromHostVector]

@[simp]
theorem ofFloat32_toFloat32 (x : OpenCLFloat32') : ofFloat32 (toFloat32 x) = x := by
  sorry

@[simp]
theorem toDeviceVector_fromDeviceVector {n : Nat} (xs : Vector OpenCLFloat32' n) :
    toVector (fromVector xs) = xs := by
  sorry

@[simp]
theorem fromDeviceVector_toDeviceVector {n : Nat} (xs : OpenCLFloat32Vector' n) :
    fromVector (toVector xs) = xs := by
  sorry

instance : VectorType OpenCLFloat32Vector' OpenCLFloat32' where
  toVector := toVector
  fromVector := fromVector
  left_inv := fromDeviceVector_toDeviceVector
  right_inv := toDeviceVector_fromDeviceVector
  emptyWithCapacity := emptyWithCapacity
  get := get
  get_spec := by
    sorry
  set := set
  set_spec := by
    sorry
  pop := pop
  pop_spec := by
    sorry
  replicate := replicate
  replicate_spec := by
    sorry
  swap := swap
  swap_spec := by
    sorry
  push := push
  push_spec := by
    sorry
  append := append
  append_spec := by
    sorry

end OpenCLFloat32Vector'

end NumLean
