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
`NumLeanOpenCL.Spec.*`) and is not imported by `NumLeanOpenCL`: a library that wants it imports
`NumLeanOpenCL.Unsafe.Launch` and takes over the soundness argument for what it launches.

* `CLBufferObj` is the run-time object of some `CLBuffer K` with the element type forgotten, so that buffers of
  different element types go into one array (`CLBuffer.toObj`, `CLBuffer.ofObj`: the identity at run time).
* The kernel's arguments are, in order: the outputs (`__global T*`), the inputs (`__global const T*`), then one
  by-value argument per `ByteArray` of `scalars` (its size is the argument's size; little-endian values).
* An output is consumed: written in place when it is an exclusive buffer object, copied on the device first when
  it is shared, uploaded when it is a host `ByteArray` (plan rule 1). Inputs are borrowed. One launch, no sync.
* The build options are the cache's (`-cl-fp32-correctly-rounded-divide-sqrt` when the device has it, never a
  relaxed floating-point flag) followed by `options`; `-DNUMLEAN_FP64` in `options` enables `double`.
-/

public section

namespace NumLean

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

end CLBuffer

end NumLean
