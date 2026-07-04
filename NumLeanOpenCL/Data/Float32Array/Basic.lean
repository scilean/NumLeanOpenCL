import NumLeanOpenCL.OpenCL.Basic

namespace NumLean

/--
OpenCL-backed float32 device array.

The field is the specification model. The runtime representation is provided by
the externs below and stores a `cl_mem` buffer plus CPU-side metadata.
-/
structure OpenCLFloat32Array where
  data : Array Float32

attribute [extern "numlean_opencl_float32arrayopencl_mk"] OpenCLFloat32Array.mk
attribute [extern "numlean_opencl_float32arrayopencl_data"] OpenCLFloat32Array.data

namespace OpenCLFloat32Array

attribute [ext] OpenCLFloat32Array

/-- Allocate an OpenCL float32 buffer with capacity for at least `c` elements. -/
@[extern "numlean_opencl_float32arrayopencl_empty_with_capacity"]
def emptyWithCapacity (c : @& Nat) : OpenCLFloat32Array :=
  { data := Array.mkEmpty c }

@[extern "numlean_opencl_float32arrayopencl_empty_with_capacity_m"]
def emptyWithCapacityMImpl (c : @& Nat) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (emptyWithCapacity c, ctx)

def emptyWithCapacityM (c : @& Nat) : OpenCLM OpenCLFloat32Array :=
  fun ctx => emptyWithCapacityMImpl c ctx

def empty : OpenCLFloat32Array :=
  emptyWithCapacity 0

def emptyM : OpenCLM OpenCLFloat32Array :=
  emptyWithCapacityM 0

@[extern "numlean_opencl_float32arrayopencl_of_array"]
def ofArray (xs : Array Float32) : OpenCLFloat32Array :=
  ⟨xs⟩

@[extern "numlean_opencl_float32arrayopencl_of_array_m"]
def ofArrayMImpl (xs : Array Float32) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (ofArray xs, ctx)

def ofArrayM (xs : Array Float32) : OpenCLM OpenCLFloat32Array :=
  fun ctx => ofArrayMImpl xs ctx

instance : Inhabited OpenCLFloat32Array where
  default := empty

instance : EmptyCollection OpenCLFloat32Array where
  emptyCollection := OpenCLFloat32Array.empty

@[extern "numlean_opencl_float32arrayopencl_push"]
def push : OpenCLFloat32Array -> Float32 -> OpenCLFloat32Array
  | ⟨xs⟩, x => ⟨xs.push x⟩

@[extern "numlean_opencl_float32arrayopencl_push_m"]
def pushMImpl (xs : OpenCLFloat32Array) (x : Float32) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (push xs x, ctx)

def pushM (xs : OpenCLFloat32Array) (x : Float32) : OpenCLM OpenCLFloat32Array :=
  fun ctx => pushMImpl xs x ctx

@[extern "numlean_opencl_float32arrayopencl_size", tagged_return]
def size : (@& OpenCLFloat32Array) -> Nat
  | ⟨xs⟩ => xs.size

@[extern "numlean_opencl_float32arrayopencl_usize"]
def usize (xs : @& OpenCLFloat32Array) : USize :=
  xs.size.toUSize

@[inline]
def isEmpty (xs : OpenCLFloat32Array) : Bool :=
  xs.size == 0

/-- Read the OpenCL buffer back as a host `Array Float32`. -/
@[extern "numlean_opencl_float32arrayopencl_to_array"]
def toArray (xs : @& OpenCLFloat32Array) : Array Float32 := xs.data

@[extern "numlean_opencl_float32arrayopencl_to_array_m"]
def toArrayMImpl (xs : @& OpenCLFloat32Array) (ctx : OpenCLStream) : Array Float32 × OpenCLStream :=
  (toArray xs, ctx)

def toArrayM (xs : @& OpenCLFloat32Array) : OpenCLM (Array Float32) :=
  fun ctx => toArrayMImpl xs ctx

/--
Copy the half-open range `[start, stop)` into a new OpenCL array.

The extern implementation enqueues a non-blocking `clEnqueueCopyBuffer` when the
input is OpenCL-backed. Indices are clamped to the source size; if `stop < start`,
the result is empty.
-/
@[extern "numlean_opencl_float32arrayopencl_slice"]
def slice (xs : @& OpenCLFloat32Array) (start stop : @& Nat) : OpenCLFloat32Array :=
  ⟨xs.data.extract start stop⟩

@[extern "numlean_opencl_float32arrayopencl_slice_m"]
def sliceMImpl (xs : @& OpenCLFloat32Array) (start stop : @& Nat) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (slice xs start stop, ctx)

def sliceM (xs : @& OpenCLFloat32Array) (start stop : @& Nat) : OpenCLM OpenCLFloat32Array :=
  fun ctx => sliceMImpl xs start stop ctx

@[extern "numlean_opencl_float32arrayopencl_get"]
def get : (xs : @& OpenCLFloat32Array) -> (i : @& Nat) -> (h : i < xs.size := by get_elem_tactic) -> Float32
  | xs, i, h => xs.toArray[i]'(by simpa [OpenCLFloat32Array.size, OpenCLFloat32Array.toArray] using h)

@[extern "numlean_opencl_float32arrayopencl_get_m"]
def getMImpl (xs : @& OpenCLFloat32Array) (i : @& Nat) (ctx : OpenCLStream) : Float32 × OpenCLStream :=
  (xs.toArray[i]!, ctx)

def getM (xs : @& OpenCLFloat32Array) (i : @& Nat) (_h : i < xs.size := by get_elem_tactic) : OpenCLM Float32 :=
  fun ctx => getMImpl xs i ctx

@[extern "numlean_opencl_float32arrayopencl_get_bang"]
def get! : (xs : @& OpenCLFloat32Array) -> (i : @& Nat) -> Float32
  | xs, i => xs.toArray[i]!

@[extern "numlean_opencl_float32arrayopencl_get_bang_m"]
def get!MImpl (xs : @& OpenCLFloat32Array) (i : @& Nat) (ctx : OpenCLStream) : Float32 × OpenCLStream :=
  (get! xs i, ctx)

def get!M (xs : @& OpenCLFloat32Array) (i : @& Nat) : OpenCLM Float32 :=
  fun ctx => get!MImpl xs i ctx

instance : GetElem OpenCLFloat32Array Nat Float32 (fun xs i => i < xs.size) where
  getElem xs i h := xs.get i h

@[extern "numlean_opencl_float32arrayopencl_beq"]
def beq : OpenCLFloat32Array -> OpenCLFloat32Array -> Bool
  | ⟨a⟩, ⟨b⟩ => a == b

@[extern "numlean_opencl_float32arrayopencl_beq_m"]
def beqMImpl (a b : OpenCLFloat32Array) (ctx : OpenCLStream) : Bool × OpenCLStream :=
  (beq a b, ctx)

def beqM (a b : OpenCLFloat32Array) : OpenCLM Bool :=
  fun ctx => beqMImpl a b ctx

instance : BEq OpenCLFloat32Array where
  beq := OpenCLFloat32Array.beq

@[extern "numlean_opencl_float32arrayopencl_set"]
def set : (xs : OpenCLFloat32Array) -> (i : @& Nat) -> Float32 -> (h : i < xs.size := by get_elem_tactic) -> OpenCLFloat32Array
  | ⟨xs⟩, i, x, h => ⟨xs.set i x (by simpa [OpenCLFloat32Array.size] using h)⟩

@[extern "numlean_opencl_float32arrayopencl_pop"]
def pop : OpenCLFloat32Array -> OpenCLFloat32Array
  | ⟨xs⟩ => ⟨xs.pop⟩

@[extern "numlean_opencl_float32arrayopencl_replicate"]
def replicate (n : @& Nat) (x : Float32) : OpenCLFloat32Array :=
  ⟨Array.replicate n x⟩

@[extern "numlean_opencl_float32arrayopencl_swap_at"]
def swapAt : (xs : OpenCLFloat32Array) -> (i j : @& Nat) ->
    (hi : i < xs.size := by get_elem_tactic) -> (hj : j < xs.size := by get_elem_tactic) ->
    OpenCLFloat32Array
  | xs, i, j, hi, hj =>
    let xi := xs.get i hi
    let xj := xs.get j hj
    (xs.set i xj hi).set j xi (by simpa [OpenCLFloat32Array.set, OpenCLFloat32Array.size] using hj)

@[extern "numlean_opencl_float32arrayopencl_append"]
def append : OpenCLFloat32Array -> OpenCLFloat32Array -> OpenCLFloat32Array
  | ⟨xs⟩, ⟨ys⟩ => ⟨xs.append ys⟩

private partial def addSpecLoop (a b : Array Float32) (i stop : Nat) : Array Float32 :=
  if i < stop then
    addSpecLoop (a.set! i (a[i]! + b[i]!)) b (i + 1) stop
  else
    a

/--
Add `b` into `a` and return an array with `a.size` elements.

Only indices `< min a.size b.size` are modified. The extern implementation mutates
the first OpenCL buffer when possible and returns the first argument.
-/
@[extern "numlean_opencl_float32arrayopencl_add"]
def add : OpenCLFloat32Array -> OpenCLFloat32Array -> OpenCLFloat32Array
  | ⟨a⟩, ⟨b⟩ => ⟨addSpecLoop a b 0 (Nat.min a.size b.size)⟩

@[extern "numlean_opencl_float32arrayopencl_add_m"]
def addMImpl (a b : OpenCLFloat32Array) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (add a b, ctx)

def addM (a b : OpenCLFloat32Array) : OpenCLM OpenCLFloat32Array :=
  fun ctx => addMImpl a b ctx

instance : Add OpenCLFloat32Array where
  add := OpenCLFloat32Array.add

@[extern "numlean_opencl_float32arrayopencl_copy"]
def copy : OpenCLFloat32Array -> OpenCLFloat32Array
  | ⟨x⟩ => ⟨x⟩

@[extern "numlean_opencl_float32arrayopencl_copy_m"]
def copyMImpl (x : OpenCLFloat32Array) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (copy x, ctx)

def copyM (x : OpenCLFloat32Array) : OpenCLM OpenCLFloat32Array :=
  fun ctx => copyMImpl x ctx

@[extern "numlean_opencl_float32arrayopencl_scal"]
def scal : Float32 -> OpenCLFloat32Array -> OpenCLFloat32Array
  | alpha, ⟨x⟩ => ⟨x.map (alpha * ·)⟩

@[extern "numlean_opencl_float32arrayopencl_scal_m"]
def scalMImpl (alpha : Float32) (x : OpenCLFloat32Array) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (scal alpha x, ctx)

def scalM (alpha : Float32) (x : OpenCLFloat32Array) : OpenCLM OpenCLFloat32Array :=
  fun ctx => scalMImpl alpha x ctx

@[extern "numlean_opencl_float32arrayopencl_spin_m"]
def spinMImpl (iters : @& Nat) (x : OpenCLFloat32Array) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (x, ctx)

/-- Deliberately compute-heavy profiling kernel. Mutates `x` in place. -/
def spinM (iters : @& Nat) (x : OpenCLFloat32Array) : OpenCLM OpenCLFloat32Array :=
  fun ctx => spinMImpl iters x ctx

/--
Unsafe elementwise map using a raw OpenCL expression string.

The string is inserted into a kernel as the expression assigned back to the input
buffer. The variables available to the expression are `x : float` and
`gid : size_t`. The extern implementation mutates the array in-place when it is
exclusive and clones first when it is shared.

This is unsafe because malformed or malicious strings are passed to the OpenCL
compiler without validation.
-/
@[extern "numlean_opencl_float32arrayopencl_map_unsafe"]
unsafe def mapUnsafe : OpenCLFloat32Array -> String -> OpenCLFloat32Array
  | xs, _ => xs

@[extern "numlean_opencl_float32arrayopencl_map_unsafe_m"]
unsafe def mapUnsafeMImpl (xs : OpenCLFloat32Array) (expr : @& String) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (mapUnsafe xs expr, ctx)

unsafe def mapUnsafeM (xs : OpenCLFloat32Array) (expr : @& String) : OpenCLM OpenCLFloat32Array :=
  fun ctx => mapUnsafeMImpl xs expr ctx

/--
Unsafe elementwise map with additional OpenCL array context.

The string is inserted into a kernel as the expression assigned back to the input
buffer. The variables available to the expression are:

- `x : float`, the current value of the mutated array
- `gid : size_t`, the element index
- `ctx0`, `ctx1`, ... as `__global const float*` context arrays
- `ctx0_size`, `ctx1_size`, ... as `ulong` context sizes

The extern implementation mutates the first array in-place when exclusive and
clones first when shared. This is unsafe because the expression string is passed
to the OpenCL compiler without validation.
-/
@[extern "numlean_opencl_float32arrayopencl_map_in_context_unsafe"]
unsafe def mapInContextUnsafe : OpenCLFloat32Array -> Array OpenCLFloat32Array -> String -> OpenCLFloat32Array
  | xs, _, _ => xs

@[extern "numlean_opencl_float32arrayopencl_map_in_context_unsafe_m"]
unsafe def mapInContextUnsafeMImpl (xs : OpenCLFloat32Array) (arrays : Array OpenCLFloat32Array) (expr : @& String) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (mapInContextUnsafe xs arrays expr, ctx)

unsafe def mapInContextUnsafeM (xs : OpenCLFloat32Array) (arrays : Array OpenCLFloat32Array) (expr : @& String) : OpenCLM OpenCLFloat32Array :=
  fun ctx => mapInContextUnsafeMImpl xs arrays expr ctx

private partial def axpySpecLoop (alpha : Float32) (x y : Array Float32) (i stop : Nat) : Array Float32 :=
  if i < stop then
    axpySpecLoop alpha x (y.set! i (y[i]! + alpha * x[i]!)) (i + 1) stop
  else
    y

@[extern "numlean_opencl_float32arrayopencl_axpy"]
def axpy : Float32 -> OpenCLFloat32Array -> OpenCLFloat32Array -> OpenCLFloat32Array
  | alpha, ⟨x⟩, ⟨y⟩ => ⟨axpySpecLoop alpha x y 0 (Nat.min x.size y.size)⟩

@[extern "numlean_opencl_float32arrayopencl_axpy_m"]
def axpyMImpl (alpha : Float32) (x y : OpenCLFloat32Array) (ctx : OpenCLStream) : OpenCLFloat32Array × OpenCLStream :=
  (axpy alpha x y, ctx)

def axpyM (alpha : Float32) (x y : OpenCLFloat32Array) : OpenCLM OpenCLFloat32Array :=
  fun ctx => axpyMImpl alpha x y ctx

@[extern "numlean_opencl_float32arrayopencl_swap"]
def swap : OpenCLFloat32Array -> OpenCLFloat32Array -> OpenCLFloat32Array × OpenCLFloat32Array
  | ⟨x⟩, ⟨y⟩ => (⟨y⟩, ⟨x⟩)

@[extern "numlean_opencl_float32arrayopencl_swap_m"]
def swapMImpl (x y : OpenCLFloat32Array) (ctx : OpenCLStream) : (OpenCLFloat32Array × OpenCLFloat32Array) × OpenCLStream :=
  (swap x y, ctx)

def swapM (x y : OpenCLFloat32Array) : OpenCLM (OpenCLFloat32Array × OpenCLFloat32Array) :=
  fun ctx => swapMImpl x y ctx

private partial def rotSpecLoop (c s : Float32) (x y : Array Float32) (i stop : Nat) : Array Float32 × Array Float32 :=
  if i < stop then
    let xi := x[i]!
    let yi := y[i]!
    rotSpecLoop c s (x.set! i (c * xi + s * yi)) (y.set! i (c * yi - s * xi)) (i + 1) stop
  else
    (x, y)

@[extern "numlean_opencl_float32arrayopencl_rot"]
def rot : Float32 -> Float32 -> OpenCLFloat32Array -> OpenCLFloat32Array -> OpenCLFloat32Array × OpenCLFloat32Array
  | c, s, ⟨x⟩, ⟨y⟩ =>
    let (x', y') := rotSpecLoop c s x y 0 (Nat.min x.size y.size)
    (⟨x'⟩, ⟨y'⟩)

@[extern "numlean_opencl_float32arrayopencl_rot_m"]
def rotMImpl (c s : Float32) (x y : OpenCLFloat32Array) (ctx : OpenCLStream) : (OpenCLFloat32Array × OpenCLFloat32Array) × OpenCLStream :=
  (rot c s x y, ctx)

def rotM (c s : Float32) (x y : OpenCLFloat32Array) : OpenCLM (OpenCLFloat32Array × OpenCLFloat32Array) :=
  fun ctx => rotMImpl c s x y ctx

end OpenCLFloat32Array

/-- GPU-resident scalar float32, represented as a size-one OpenCL array. -/
structure OpenCLFloat32 where
  data : OpenCLFloat32Array
  h_size : data.size = 1

namespace OpenCLFloat32

private def ofFloat32Spec (x : Float32) : OpenCLFloat32Array :=
  OpenCLFloat32Array.ofArray #[x]

axiom ofFloat32Spec_size (x : Float32) : (ofFloat32Spec x).size = 1

/-- Create a GPU-resident scalar as a size-one OpenCL array. -/
@[extern "numlean_opencl_float32opencl_of_float32"]
def ofFloat32 (x : Float32) : OpenCLFloat32 :=
  ⟨ofFloat32Spec x, ofFloat32Spec_size x⟩

@[extern "numlean_opencl_float32opencl_of_float32_m"]
def ofFloat32MImpl (x : Float32) (ctx : OpenCLStream) : OpenCLFloat32 × OpenCLStream :=
  (ofFloat32 x, ctx)

def ofFloat32M (x : Float32) : OpenCLM OpenCLFloat32 :=
  fun ctx => ofFloat32MImpl x ctx

end OpenCLFloat32

namespace OpenCLFloat32Array

axiom size_slice_one (xs : OpenCLFloat32Array) (i : Nat) (h : i < xs.size) :
  (xs.slice i (i + 1)).size = 1

/--
Return element `i` as a GPU-resident scalar without blocking for a host read.

The returned `OpenCLFloat32` is represented by a size-one OpenCL array. Runtime
implementation uses `slice i (i + 1)`, which enqueues a device-to-device copy and
returns immediately.
-/
def getDevice (xs : @& OpenCLFloat32Array) (i : @& Nat) (h : i < xs.size := by get_elem_tactic) : OpenCLFloat32 :=
  ⟨xs.slice i (i + 1), size_slice_one xs i h⟩

private def sumSpec (xs : OpenCLFloat32Array) : OpenCLFloat32Array :=
  ⟨#[xs.toArray.foldl (· + ·) (0 : Float32)]⟩

axiom sumSpec_size (xs : OpenCLFloat32Array) : (sumSpec xs).size = 1

/--
Sum the array on the GPU and return a GPU scalar.

The extern implementation only enqueues work and returns a `OpenCLFloat32`; it
does not block until the scalar is read with `OpenCLFloat32.get`/`.data`.
-/
@[extern "numlean_opencl_float32arrayopencl_sum"]
def sum (xs : OpenCLFloat32Array) : OpenCLFloat32 :=
  ⟨sumSpec xs, sumSpec_size xs⟩

@[extern "numlean_opencl_float32arrayopencl_sum_m"]
def sumMImpl (xs : OpenCLFloat32Array) (ctx : OpenCLStream) : OpenCLFloat32 × OpenCLStream :=
  (sum xs, ctx)

def sumM (xs : OpenCLFloat32Array) : OpenCLM OpenCLFloat32 :=
  fun ctx => sumMImpl xs ctx

private partial def dotSpecLoop (x y : Array Float32) (i stop : Nat) (acc : Float32) : Float32 :=
  if i < stop then
    dotSpecLoop x y (i + 1) stop (acc + x[i]! * y[i]!)
  else
    acc

@[extern "numlean_opencl_float32arrayopencl_dot"]
def dot (x y : OpenCLFloat32Array) : OpenCLFloat32 :=
  OpenCLFloat32.ofFloat32 <| dotSpecLoop x.toArray y.toArray 0 (Nat.min x.size y.size) (0 : Float32)

@[extern "numlean_opencl_float32arrayopencl_dot_m"]
def dotMImpl (x y : OpenCLFloat32Array) (ctx : OpenCLStream) : OpenCLFloat32 × OpenCLStream :=
  (dot x y, ctx)

def dotM (x y : OpenCLFloat32Array) : OpenCLM OpenCLFloat32 :=
  fun ctx => dotMImpl x y ctx

@[extern "numlean_opencl_float32arrayopencl_asum"]
def asum (x : OpenCLFloat32Array) : OpenCLFloat32 :=
  OpenCLFloat32.ofFloat32 <| x.toArray.foldl (fun acc v => acc + if v < (0 : Float32) then -v else v) (0 : Float32)

@[extern "numlean_opencl_float32arrayopencl_asum_m"]
def asumMImpl (x : OpenCLFloat32Array) (ctx : OpenCLStream) : OpenCLFloat32 × OpenCLStream :=
  (asum x, ctx)

def asumM (x : OpenCLFloat32Array) : OpenCLM OpenCLFloat32 :=
  fun ctx => asumMImpl x ctx

@[extern "numlean_opencl_float32arrayopencl_nrm2"]
def nrm2 (x : OpenCLFloat32Array) : OpenCLFloat32 :=
  OpenCLFloat32.ofFloat32 <| Float.toFloat32 <| Float.sqrt <| x.toArray.foldl (fun acc v => acc + v.toFloat * v.toFloat) 0.0

@[extern "numlean_opencl_float32arrayopencl_nrm2_m"]
def nrm2MImpl (x : OpenCLFloat32Array) (ctx : OpenCLStream) : OpenCLFloat32 × OpenCLStream :=
  (nrm2 x, ctx)

def nrm2M (x : OpenCLFloat32Array) : OpenCLM OpenCLFloat32 :=
  fun ctx => nrm2MImpl x ctx

end OpenCLFloat32Array

namespace OpenCLFloat32

/-- Read a GPU-resident scalar back to the host. This is the synchronization point. -/
@[inline]
def get (x : @& OpenCLFloat32) : Float32 :=
  OpenCLFloat32Array.get! x.data 0

@[inline]
def getM (x : @& OpenCLFloat32) : OpenCLM Float32 :=
  OpenCLFloat32Array.get!M x.data 0

end OpenCLFloat32

end NumLean
