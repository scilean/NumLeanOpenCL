import NumLeanOpenCL
import NumLeanOpenCL.Data.Float32Array.Map
import NumLeanOpenCL.Tests.Float32Vector

open NumLean

def zero : Float32 := 0
def one : Float32 := 1
def two : Float32 := 2
def three : Float32 := 3
def four : Float32 := 4
def five : Float32 := 5
def six : Float32 := 6
def ten : Float32 := 10
def twenty : Float32 := 20
def negOne : Float32 := -1
def negTwo : Float32 := -2
def negThree : Float32 := -3
def twelve : Float32 := 12
def fourteen : Float32 := 14
def twentyFour : Float32 := 24

def mkOpenCL (xs : Array Float32) : OpenCLFloat32Array :=
  OpenCLFloat32Array.ofArray xs

def fail (msg : String) : IO α :=
  throw <| IO.userError msg

def assertEq (label : String) (actual expected : UInt32) : IO Unit :=
  unless actual == expected do
    fail s!"{label}: got {actual}, expected {expected}"

def assertNatEq (label : String) (actual expected : Nat) : IO Unit :=
  unless actual == expected do
    fail s!"{label}: got {actual}, expected {expected}"

def assertOptionNatEq (label : String) (actual expected : Option Nat) : IO Unit :=
  unless actual == expected do
    fail s!"{label}: got {actual}, expected {expected}"

def assertF32Bits (label : String) (actual expected : Float32) : IO Unit :=
  assertEq label actual.toBits expected.toBits

def assertArrayBits (label : String) (actual : OpenCLFloat32Array) (expected : Array Float32) : IO Unit := do
  let data := actual.toArray
  unless data.size == expected.size do
    fail s!"{label}: size got {data.size}, expected {expected.size}"
  for h : i in [0:data.size] do
    assertF32Bits s!"{label}[{i}]" data[i] expected[i]!

def assertScalarBits (label : String) (actual : OpenCLFloat32) (expected : Float32) : IO Unit :=
  assertF32Bits label actual.get expected

def assertNear (label : String) (actual expected tol : Float) : IO Unit := do
  let d := actual - expected
  let abs := if d < 0.0 then -d else d
  unless abs <= tol do
    fail s!"{label}: got {actual}, expected {expected}, tolerance {tol}"

def testBlas1 : IO Unit := do
  let x := mkOpenCL #[one, two, negThree]
  assertArrayBits "copy" x.copy #[one, two, negThree]
  assertArrayBits "slice middle" (x.slice 1 3) #[two, negThree]
  assertScalarBits "getDevice" (x.getDevice 2) negThree
  assertArrayBits "scal" (x.copy.scal two) #[two, four, (-6 : Float32)]
  assertArrayBits "mapUnsafe" (unsafe x.copy.mapUnsafe "x * 2.0f + (float)gid") #[two, five, (-4 : Float32)]
  assertArrayBits "mapInContextUnsafe"
    (unsafe (mkOpenCL #[one, two, three]).mapInContextUnsafe #[mkOpenCL #[ten, twenty]] "x + (gid < ctx0_size ? ctx0[gid] : 0.0f)")
    #[(11 : Float32), (22 : Float32), three]

  let ax := mkOpenCL #[one, two, three]
  let ay := mkOpenCL #[ten, twenty]
  assertArrayBits "axpy capped" (OpenCLFloat32Array.axpy two ax ay) #[twelve, twentyFour]

  let addA := mkOpenCL #[one, two, three]
  let addB := mkOpenCL #[ten]
  assertArrayBits "add capped" (addA + addB) #[(11 : Float32), two, three]

  assertScalarBits "sum" (mkOpenCL #[one, two, three] |>.sum) six
  assertScalarBits "dot capped" (OpenCLFloat32Array.dot (mkOpenCL #[one, two, three]) (mkOpenCL #[four, five])) fourteen
  assertScalarBits "asum" (OpenCLFloat32Array.asum (mkOpenCL #[negOne, two, negThree])) six
  assertNear "nrm2" (OpenCLFloat32Array.nrm2 (mkOpenCL #[three, four])).get.toFloat 5.0 0.0001

  let (sx, sy) := OpenCLFloat32Array.swap (mkOpenCL #[one, two]) (mkOpenCL #[three, four, five])
  assertArrayBits "swap x" sx #[three, four]
  assertArrayBits "swap y" sy #[one, two, five]

  let (rx, ry) := OpenCLFloat32Array.rot zero one (mkOpenCL #[one, two]) (mkOpenCL #[three, four])
  assertArrayBits "rot x" rx #[three, four]
  assertArrayBits "rot y" ry #[negOne, negTwo]

  unless (mkOpenCL #[one, two]) == (mkOpenCL #[one, two]) do
    fail "beq equal failed"
  if (mkOpenCL #[one, two]) == (mkOpenCL #[one, three]) then
    fail "beq unequal failed"

def testKernelDSL : IO Unit := do
  let expr : Float32KernelExpr := .x * .lit two + .gid
  let input := #[one, two, negThree]
  let expected := expr.mapArraySpec #[] input
  assertArrayBits "dsl mapExpr" (mkOpenCL input |>.mapExpr expr) expected

  let ctxExpr : Float32KernelExpr :=
    .x + .ifInBounds 0 .gid (.ctx 0 .gid) (.lit zero)
  let ctx := #[#[ten, twenty]]
  let input := #[one, two, three]
  let expected := ctxExpr.mapArraySpec ctx input
  assertArrayBits "dsl mapInContextExpr" (mkOpenCL input |>.mapInContextExpr #[mkOpenCL #[ten, twenty]] ctxExpr) expected

  let source := ctxExpr.toOpenCL
  unless source.contains "ctx0" && source.contains "ctx0_size" do
    fail s!"dsl source missing context references: {source}"

def map1 (xs : OpenCLFloat32Array) : OpenCLFloat32Array :=
  xs.mapFinIdx fun i x _ => x + i • (1 : Float32)

def map2 (xs : OpenCLFloat32Array) : OpenCLFloat32Array :=
  xs.mapFinIdx fun i x _ => x - i • (1 : Float32)

def map3 (xs : OpenCLFloat32Array) : OpenCLFloat32Array :=
  xs.mapFinIdx fun i x _ => x * (i • (1 : Float32)) + x

def map4 (xs : OpenCLFloat32Array) : OpenCLFloat32Array :=
  xs.mapFinIdx fun i x _ =>
    let leftIdx := if i < 1 then xs.size - 1 else i - 1
    let rightIdx := if i + 1 < xs.size then i + 1 else 0
    xs.toArray[leftIdx]?.getD (0 : Float32) - (2 • (1 : Float32)) * x + xs.toArray[rightIdx]?.getD (0 : Float32)

def testMapFinIdx : IO Unit := do
  let xs := mkOpenCL #[one, two, three]
  assertArrayBits "mapFinIdx index"
    (map1 xs)
    #[one, three, five]

  assertArrayBits "mapFinIdx subtraction"
    (map2 xs)
    #[one, one, one]

  assertArrayBits "mapFinIdx fused multiply-add shape"
    (map3 xs)
    #[one, four, (9 : Float32)]

  let ys := mkOpenCL #[one, two, four, ten]
  assertArrayBits "mapFinIdx laplacian wrap"
    (map4 ys)
    #[10, 1, 4, -15]

partial def iterateScal (n : Nat) (x : OpenCLFloat32Array) : OpenCLFloat32Array :=
  if n == 0 then x else iterateScal (n - 1) (x.scal two)

partial def iterateAxpy (n : Nat) (x y : OpenCLFloat32Array) : OpenCLFloat32Array :=
  if n == 0 then y else iterateAxpy (n - 1) x (OpenCLFloat32Array.axpy one x y)

def testExecutionModel : IO Unit := do
  let base := mkOpenCL #[one, two, three]
  let alias' := base
  let scaled := base.scal two
  assertArrayBits "cow alias unchanged after scal" alias' #[one, two, three]
  assertArrayBits "cow scaled" scaled #[two, four, six]

  let copied := alias'.copy
  let copiedScaled := copied.scal ten
  assertArrayBits "copy source unchanged" alias' #[one, two, three]
  assertArrayBits "copy target independent" copiedScaled #[ten, twenty, (30 : Float32)]

  let ordered := iterateAxpy 64 (mkOpenCL #[one]) (mkOpenCL #[zero])
  assertArrayBits "queue ordered axpy chain" ordered #[(64 : Float32)]

  let pow := iterateScal 10 (mkOpenCL #[one])
  assertArrayBits "queue ordered scal chain" pow #[(1024 : Float32)]

  let shared := mkOpenCL #[one, two]
  let first := shared + mkOpenCL #[one, one]
  let second := shared + mkOpenCL #[two, two]
  assertArrayBits "shared original remains" shared #[one, two]
  assertArrayBits "shared add first" first #[two, three]
  assertArrayBits "shared add second" second #[three, four]

  let mapShared := mkOpenCL #[one, two]
  let mapAlias := mapShared
  let mapped := unsafe mapShared.mapUnsafe "x + 1.0f"
  assertArrayBits "mapUnsafe cow alias unchanged" mapAlias #[one, two]
  assertArrayBits "mapUnsafe mapped" mapped #[two, three]

  let contextShared := mkOpenCL #[one, two]
  let contextAlias := contextShared
  let contextMapped := unsafe contextShared.mapInContextUnsafe #[mkOpenCL #[three, four]] "x + ctx0[gid]"
  assertArrayBits "mapInContextUnsafe cow alias unchanged" contextAlias #[one, two]
  assertArrayBits "mapInContextUnsafe mapped" contextMapped #[four, six]

def testOpenCLMResult : OpenCLM (Array Float32 × Float32 × Array Float32) := do
  let x ← OpenCLFloat32Array.ofArrayM #[one, two]
  let y ← OpenCLFloat32Array.ofArrayM #[ten, twenty]
  let z ← OpenCLFloat32Array.addM x y
  let zData ← z.toArrayM
  let s ← z.sumM
  let sData ← s.getM
  let mapped ← z.mapExprM (.x + .lit one)
  let mappedData ← mapped.toArrayM
  pure (zData, sData, mappedData)

def testOpenCLM : IO Unit := do
  let (result, _) := testOpenCLMResult.run OpenCLStream.default
  let (zData, sData, mappedData) := result
  unless zData.size == 2 do
    fail s!"OpenCLM add size got {zData.size}, expected 2"
  assertF32Bits "OpenCLM add[0]" zData[0]! (11 : Float32)
  assertF32Bits "OpenCLM add[1]" zData[1]! (22 : Float32)
  assertF32Bits "OpenCLM sum" sData (33 : Float32)
  assertF32Bits "OpenCLM mapExpr[0]" mappedData[0]! (12 : Float32)
  assertF32Bits "OpenCLM mapExpr[1]" mappedData[1]! (23 : Float32)

def testNanoVDB : IO Unit := do
  assertNatEq "axisToIndex identity" (nanovdbAxisToIndex 5 3) 5
  assertNatEq "axisToIndex wraps negative" (nanovdbAxisToIndex (-1) 3) 7
  assertNatEq "leaf offset forward" (nanovdbLeafCoordToOffset ⟨1, 2, 3⟩) 83
  assertNatEq "leaf offset wraps" (nanovdbLeafCoordToOffset ⟨-1, -1, -1⟩) 511
  assertNatEq "internal offset child" (nanovdbNodeCoordToOffset ⟨17, 31, 31⟩ 5 4) 1057
  assertNatEq "internal offset mixed" (nanovdbNodeCoordToOffset ⟨5, 10, 20⟩ 5 4) 1
  assertOptionNatEq "value byte offset" (nanovdbValueByteOffset 3 4) (some 12)
  assertOptionNatEq "value byte offset zero" (nanovdbValueByteOffset 3 0) none
  assertOptionNatEq "leaf byte size float raw" (nanovdbGridTypeByteSize 1) (some 4)
  assertOptionNatEq "leaf byte size unsupported raw" (nanovdbGridTypeByteSize 8) none
  assertOptionNatEq "leaf value byte offset raw" (nanovdbLeafValueByteOffsetAtRaw 1 2 3 26) (some (nanovdbLeafCoordToOffset ⟨1, 2, 3⟩ * 1))
  assertOptionNatEq "leaf value byte offset raw unsupported" (nanovdbLeafValueByteOffsetAtRaw 1 2 3 8) none
  assertOptionNatEq "value size from semantic" (nanovdbGridTypeValueByteSize .vec4d) (some 32)
  assertOptionNatEq "value size semantic unsupported" (nanovdbGridTypeValueByteSize .mask) none
  assertOptionNatEq "leaf value byte offset semantic" (nanovdbLeafValueByteOffsetAtType 1 2 3 .half) (some (nanovdbLeafCoordToOffset ⟨1, 2, 3⟩ * 2))
  assertOptionNatEq "leaf value byte offset semantic unsupported" (nanovdbLeafValueByteOffsetForType ⟨1, 2, 3⟩ .boolean) none
  match nanovdbLeafValueByteOffsetAndSize ⟨-1, -1, -1⟩ .vec3u16 with
  | some (offset, valueSize) =>
      assertOptionNatEq "leaf value tuple semantic size" (some valueSize) (some 6)
      assertOptionNatEq "leaf value tuple semantic offset" (some offset) (some (nanovdbLeafCoordToOffset ⟨-1, -1, -1⟩ * 6))
  | none =>
      fail "leaf value tuple semantic unsupported"

def testCrossStreamSync : IO Unit := do
  let base := OpenCLStream.default
  let streamA ← OpenCLStream.new base
  let streamB ← OpenCLStream.new base
  let streamC ← OpenCLStream.new base

  let (x, _) := (do
    let x ← OpenCLFloat32Array.ofArrayM #[one, two]
    OpenCLFloat32Array.scalM two x).run streamA
  let (y, _) := (do
    let y ← OpenCLFloat32Array.ofArrayM #[ten, twenty]
    OpenCLFloat32Array.scalM two y).run streamB
  let (result, _) := (do
    let z ← OpenCLFloat32Array.addM x y
    z.toArrayM).run streamC

  unless result.size == 2 do
    fail s!"cross-stream add size got {result.size}, expected 2"
  assertF32Bits "cross-stream add[0]" result[0]! (22 : Float32)
  assertF32Bits "cross-stream add[1]" result[1]! (44 : Float32)

def main : IO Unit := do
  let _ ← NumLean.initOpenCLContext
  testBlas1
  testKernelDSL
  testMapFinIdx
  testExecutionModel
  testOpenCLM
  testCrossStreamSync
  NumLeanOpenCL.Tests.Float32Vector.run
  testNanoVDB
  IO.println "NumLeanOpenCL runtime tests passed"
