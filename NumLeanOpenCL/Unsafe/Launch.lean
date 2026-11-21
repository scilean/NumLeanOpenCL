module

public import NumLeanOpenCL.Data.CLBuffer.Basic

/-!
# The generic launch: a kernel given as source text

`CLBuffer.launchRaw` builds a kernel from its **whole source text** through the program cache (once per text and
options, `c/numleanopencl_programs.c`) and launches it once on device buffers (`c/numleanopencl_launch.c`). It is
the entry point for kernels generated outside this library (a kernel language that prints OpenCL C); the kernels
of this library keep their own entry points.

Everything here is `unsafe`: this library knows nothing about the kernel, so it gives the call **no logical
model**. The caller wraps it (an `@[implemented_by]` with its own logical body, or `IO`) and owns the kernel's
bounds, its races and its result.

This module is **outside the audited modules** (`Tests/OpenCLTests/Audit.lean` checks `NumLeanOpenCL.Data.*` and
`NumLeanOpenCL.Spec.*`): whoever calls it takes over the soundness argument for what it launches. In this library
that is the driver of the kernel language, `NumLeanOpenCL/Kernel/` (its trusted base is stated in `Kernel/Run.lean`).

* `CLBufferObj` is the run-time object of some `CLBuffer K` with the element type forgotten, so that buffers of
  different element types go into one array (`CLBuffer.toObj`, `CLBuffer.ofObj`: the identity at run time).
* The kernel's arguments are, in order: the outputs (`__global T*`), the inputs (`__global const T*`), then one
  by-value argument per `ByteArray` of `scalars` (its size is the argument's size; little-endian values).
* An output is consumed: written in place when it is an exclusive buffer object, copied on the device first when
  it is shared, uploaded when it is a host `ByteArray` (plan rule 1). Inputs are borrowed. One launch, no sync.
* `CLBuffer.launchArgs` is the same launch with the arguments in an order the caller gives, where one buffer may
  be several arguments (a kernel that reads the buffer it stores to). `memoFor` keeps what a driver computes once
  per kernel object.
* The build options are the cache's (`-cl-fp32-correctly-rounded-divide-sqrt` when the device has it, never a
  relaxed floating-point flag) followed by `options`; `-DNUMLEAN_FP64` in `options` enables `double`.
-/

public section

namespace NumLean

universe u v

/-- Implementation detail of `CLBufferObj`. -/
opaque CLBufferObjPointed : NonemptyType

/-- The run-time object of some `CLBuffer K` with the element type forgotten: an argument of `CLBuffer.launchRaw`.
Made and read only by `CLBuffer.toObj` and `CLBuffer.ofObj`. -/
def CLBufferObj : Type := CLBufferObjPointed.type

instance : Nonempty CLBufferObj := CLBufferObjPointed.property

/-- Only for `xs[i]!` and `opaque` declarations: never a buffer. -/
unsafe instance : Inhabited CLBufferObj := ⟨unsafeCast ()⟩

namespace CLBuffer

/-- `x` with its element type forgotten (the identity at run time). -/
unsafe def toObj {K : Type} {n : Nat} [ByteRepr K n] [NeZero n] (x : CLBuffer K) : CLBufferObj :=
  unsafeCast x

/-- `x` as a buffer of `K`: the caller knows that the object holds elements of `K` (the identity at run time). -/
unsafe def ofObj (K : Type) {n : Nat} [ByteRepr K n] [NeZero n] (x : CLBufferObj) : CLBuffer K :=
  unsafeCast x

/-- `launchRaw source options kernel outs outElemBytes ins inElemBytes scalars global loc`: one launch of the kernel
`kernel` of the program with the source text `source` and the build options `options`: the outputs after the
launch (no sync). `outElemBytes` and `inElemBytes` give the element byte size of each buffer; `global` has 1 to 3
sizes, `loc` is empty (the driver chooses the local size) or has as many, each
dividing its global size. A global size 0 makes no OpenCL call. A failure (build error with the log, OpenCL error)
is a panic that returns the outputs as they are. -/
@[extern "numleanopencl_launch_raw"]
unsafe def launchRaw (_source _options _kernel : @& String) (outs : Array CLBufferObj)
    (_outElemBytes : @& Array Nat) (_ins : @& Array CLBufferObj) (_inElemBytes : @& Array Nat)
    (_scalars : @& Array ByteArray) (_global _loc : @& Array Nat) : Array CLBufferObj :=
  outs

/-- `launchArgs source options kernel bufs elemBytes written scalars order global loc`: one launch as `launchRaw`,
with **the kernel's arguments in the order `order`**: one number per argument, `2 * i` for the buffer `bufs[i]` and
`2 * i + 1` for the by-value scalar `scalars[i]`. A buffer may be several arguments (a kernel that reads a buffer
through one argument and stores into it through another: an update in place). A buffer with `written[i]` is
owned as an output of `launchRaw` (written in place when it is an exclusive buffer object, copied on the device
first when it is shared, uploaded when it is a host `ByteArray`); the others are borrowed. The result is `bufs`
after the launch, with the written buffers replaced by the buffers that were written. The kernel of a source text
is found by the address of the `String` first, so a caller that keeps the text of a kernel pays no comparison of
texts. `unchecked`: the caller states that the code of this launch has no bounds tests; such launches are counted
(`uncheckedLaunches`), and nothing else depends on it. -/
@[extern "numleanopencl_launch_args"]
unsafe def launchArgs (_source _options _kernel : @& String) (bufs : Array CLBufferObj)
    (_elemBytes : @& Array Nat) (_written : @& Array Bool) (_scalars : @& Array ByteArray) (_order : @& Array Nat)
    (_global _loc : @& Array Nat) (_unchecked : Bool := false) : Array CLBufferObj :=
  bufs

/-- `reinterpretObj x newElemBytes`: **the same device memory read as elements of `newElemBytes` bytes**
(`count * elemBytes / newElemBytes` whole elements), without a copy and without an OpenCL call. `x` is owned: an
exclusive buffer object is changed in place and returned; for a shared one a second buffer object on the same
memory is returned, and the runtime counts the objects that hold the memory, so that neither is written in place
while the other lives (a write copies it on the device first, as for any shared buffer); a host `ByteArray` is
returned as it is. The caller knows that the bytes of an element of the one type are the bytes of the elements of
the other in order (a complex scalar and its two parts). -/
@[extern "numleanopencl_buffer_reinterpret"]
unsafe def reinterpretObj (x : CLBufferObj) (_newElemBytes : @& Nat) : CLBufferObj :=
  x

end CLBuffer

/-- The number of launches of `CLBuffer.launchArgs` that the caller declared to run code without bounds tests,
since the process started: a test reads it to see which code a launch of the kernel language ran. -/
@[extern "numleanopencl_unchecked_launches_get"]
opaque uncheckedLaunches : IO Nat

/-- The number of launches of `CLBuffer.launchArgs` since the process started (the launches of generated
kernels: the fills and the hand-written kernels of this library are not among them). -/
@[extern "numleanopencl_args_launches_get"]
opaque generatedLaunches : IO Nat

/-- The largest work-group of the device (`CL_DEVICE_MAX_WORK_GROUP_SIZE`; `0` when OpenCL cannot be initialised).
A constant of the process: the device is chosen once. -/
@[extern "numleanopencl_max_local_size"]
unsafe def maxLocalSize (_ : Unit) : Nat := 0

/-- `memoFor key tag make` is `make ()`, **computed once per `key` and tag** while the entry stays in a table
of the runtime (`c/numleanopencl_launch.c`; a slot is overwritten on a collision). The entry is found by the
address of the object `key` (the table holds a reference to it, so the address is never another object's), or
else by the structure of `key`: a hash and then a comparison of the whole object graphs (constructors with their
scalars, closures by their code and captured values, arrays, strings, numbers). So a key that is built again for
every call is found too, at the cost of one walk of it. A key that is too large to walk, or that contains an
object without contents to compare (a thunk, a task, a reference, an external object), is found by its address
only. It is a memo of a pure function: `make` must depend on the value of `key` and on `tag` only. What a driver
computes once per kernel (the analysis of its integers, its source text) goes through it. -/
@[extern "numleanopencl_memo"]
unsafe def memoFor {α : Type u} {β : Type v} (_key : @& α) (_tag : UInt64) (make : Unit → β) : β :=
  make ()

end NumLean
