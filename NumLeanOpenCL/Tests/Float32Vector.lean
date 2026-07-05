module

public import NumLeanOpenCL.Data.Float32Vector
public meta import NumLeanOpenCL.Data.Float32Vector

@[expose] public section

namespace NumLeanOpenCL.Tests.Float32Vector

open NumLean

def one : Float32 := 1
def two : Float32 := 2
def three : Float32 := 3
def four : Float32 := 4
def ten : Float32 := 10

def fail (msg : String) : IO α :=
  throw <| IO.userError msg

def assertEq (label : String) (actual expected : UInt32) : IO Unit :=
  unless actual == expected do
    fail s!"{label}: got {actual}, expected {expected}"

def assertF32Bits (label : String) (actual expected : Float32) : IO Unit :=
  assertEq label actual.toBits expected.toBits

def assertVectorBits {n : Nat} (label : String) (actual : OpenCLFloat32Vector' n) (expected : Array Float32) : IO Unit := do
  let data := (OpenCLFloat32Vector'.toHostVector actual).toArray
  unless data.size == expected.size do
    fail s!"{label}: size got {data.size}, expected {expected.size}"
  for h : i in [0:data.size] do
    assertF32Bits s!"{label}[{i}]" data[i] expected[i]!

def run : IO Unit := do
  let empty := OpenCLFloat32Vector'.emptyWithCapacity 4
  assertVectorBits "emptyWithCapacity" empty #[]

  assertF32Bits "device scalar roundtrip" (OpenCLFloat32Vector'.toFloat32 (OpenCLFloat32Vector'.ofFloat32 three)) three

  let xs : OpenCLFloat32Vector' 2 :=
    OpenCLFloat32Vector'.fromHostVector (Vector.mk #[one, two] (by decide) : Vector Float32 2)
  assertVectorBits "vector from/to" xs #[one, two]
  assertF32Bits "host get" (OpenCLFloat32Vector'.getHost xs 0 (by decide)) one
  assertF32Bits "device get" (OpenCLFloat32Vector'.getHost (OpenCLFloat32Vector'.get xs 1 (by decide)) 0 (by decide)) two

  let hostSet : OpenCLFloat32Vector' 2 := OpenCLFloat32Vector'.setHost xs 0 three (by decide)
  assertVectorBits "host set" hostSet #[three, two]
  assertVectorBits "set leaves source" xs #[one, two]

  let ys : OpenCLFloat32Vector' 2 := OpenCLFloat32Vector'.set xs 1 (OpenCLFloat32Vector'.ofFloat32 three) (by decide)
  assertVectorBits "device set" ys #[one, three]

  let zs : OpenCLFloat32Vector' 3 := OpenCLFloat32Vector'.push ys (OpenCLFloat32Vector'.ofFloat32 four)
  assertVectorBits "push" zs #[one, three, four]
  assertVectorBits "pop" (OpenCLFloat32Vector'.pop zs) #[one, three]
  assertVectorBits "replicate" (OpenCLFloat32Vector'.replicate 3 (OpenCLFloat32Vector'.ofFloat32 two)) #[two, two, two]
  assertVectorBits "swap" (OpenCLFloat32Vector'.swap zs 0 2 (by decide) (by decide)) #[four, three, one]
  assertVectorBits "append" (OpenCLFloat32Vector'.append ys (OpenCLFloat32Vector'.replicate 2 (OpenCLFloat32Vector'.ofFloat32 ten))) #[one, three, ten, ten]

  let grown : OpenCLFloat32Vector' 4 :=
    empty
    |> (fun v => OpenCLFloat32Vector'.push v (OpenCLFloat32Vector'.ofFloat32 one))
    |> (fun v => OpenCLFloat32Vector'.push v (OpenCLFloat32Vector'.ofFloat32 two))
    |> (fun v => OpenCLFloat32Vector'.push v (OpenCLFloat32Vector'.ofFloat32 three))
    |> (fun v => OpenCLFloat32Vector'.push v (OpenCLFloat32Vector'.ofFloat32 four))
  assertVectorBits "push within capacity" grown #[one, two, three, four]


end NumLeanOpenCL.Tests.Float32Vector
