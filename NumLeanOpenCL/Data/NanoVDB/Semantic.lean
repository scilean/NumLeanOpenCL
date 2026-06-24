import NumLeanOpenCL.Data.NanoVDB.Basic

namespace NumLean

/-!
Semantic helpers for NanoVDB headers.

`Basic` keeps the ABI-accurate binary representation. This file layers
descriptive, human-readable types on top of those raw definitions.
-/

/-- 64-bit float fields are represented as Lean `Float` in semantic views. -/
abbrev NanoVDBFloat : Type := Float

structure NanoVDBVec3 where
  x : NanoVDBFloat
  y : NanoVDBFloat
  z : NanoVDBFloat

structure NanoVDBAffineTransform where
  matrix : Vector NanoVDBFloat 9
  invMatrix : Vector NanoVDBFloat 9
  translation : NanoVDBVec3
  taper : NanoVDBFloat

def nanovdbVecFromRawF64 {n : Nat} (raw : Vector NanoVDBF64Bits n) : Vector NanoVDBFloat n :=
  Vector.ofFn (fun i => Float.ofBits (raw.get i))

def nanovdbVec3FromRawF64 (raw : Vector NanoVDBF64Bits 3) : NanoVDBVec3 :=
  {
    x := Float.ofBits (raw.get ⟨0, by decide⟩)
    y := Float.ofBits (raw.get ⟨1, by decide⟩)
    z := Float.ofBits (raw.get ⟨2, by decide⟩)
  }

/--
Human-readable affine map representation.

The binary layout stores both Float and Double variants; semantically we expose
only one representation and interpret the stored Double values here.
-/
def nanovdbAffineTransformFromRaw (raw : NanoVDBMap) : NanoVDBAffineTransform :=
  {
    matrix := nanovdbVecFromRawF64 raw.mMatD
    invMatrix := nanovdbVecFromRawF64 raw.mInvMatD
    translation := nanovdbVec3FromRawF64 raw.mVecD
    taper := Float.ofBits raw.mTaperD
  }

inductive NanoVDBGridType where
  | unknown
  | float
  | double
  | int16
  | int32
  | int64
  | vec3f
  | vec3d
  | mask
  | half
  | uint32
  | boolean
  | rgba8
  | fp4
  | fp8
  | fp16
  | fpn
  | vec4f
  | vec4d
  | index
  | onIndex
  | pointIndex
  | vec3u8
  | vec3u16
  | uint8
  | other (value : Nat)
  deriving Repr, DecidableEq

def nanovdbGridTypeFromRaw (raw : NanoVDBU32) : NanoVDBGridType :=
  match raw.toNat with
  | 0 => .unknown
  | 1 => .float
  | 2 => .double
  | 3 => .int16
  | 4 => .int32
  | 5 => .int64
  | 6 => .vec3f
  | 7 => .vec3d
  | 8 => .mask
  | 9 => .half
  | 10 => .uint32
  | 11 => .boolean
  | 12 => .rgba8
  | 13 => .fp4
  | 14 => .fp8
  | 15 => .fp16
  | 16 => .fpn
  | 17 => .vec4f
  | 18 => .vec4d
  | 19 => .index
  | 20 => .onIndex
  | 23 => .pointIndex
  | 24 => .vec3u8
  | 25 => .vec3u16
  | 26 => .uint8
  | n => .other n

/-- Byte size for a semantic grid type, if stored directly in leaf value slots. -/
def nanovdbGridTypeValueByteSize (gridType : NanoVDBGridType) : Option Nat :=
  match gridType with
  | .float => some 4
  | .double => some 8
  | .int16 => some 2
  | .int32 => some 4
  | .int64 => some 8
  | .vec3f => some 12
  | .vec3d => some 24
  | .half => some 2
  | .uint32 => some 4
  | .rgba8 => some 4
  | .fp16 => some 2
  | .vec4f => some 16
  | .vec4d => some 32
  | .vec3u8 => some 3
  | .vec3u16 => some 6
  | .uint8 => some 1
  | _ => none

/-- Coordinate-level leaf value byte offset for a semantic grid type. -/
def nanovdbLeafValueByteOffsetForType (coord : NanoVDBCoord) (gridType : NanoVDBGridType) : Option Nat :=
  do
    let valueSize <- nanovdbGridTypeValueByteSize gridType
    nanovdbLeafValueByteOffset coord valueSize

/-- Convenience helper using raw `(i,j,k)` coordinates. -/
def nanovdbLeafValueByteOffsetAtType (i j k : Int) (gridType : NanoVDBGridType) : Option Nat :=
  nanovdbLeafValueByteOffsetForType ⟨i, j, k⟩ gridType

/-- Return both byte offset and element size for downstream decoding helpers. -/
def nanovdbLeafValueByteOffsetAndSize (coord : NanoVDBCoord) (gridType : NanoVDBGridType) : Option (Nat × Nat) := do
  let valueSize <- nanovdbGridTypeValueByteSize gridType
  let valueOffset <- nanovdbLeafValueByteOffset coord valueSize
  pure (valueOffset, valueSize)

inductive NanoVDBGridClass where
  | unknown
  | levelSet
  | fogVolume
  | staggered
  | pointIndex
  | pointData
  | topology
  | voxelVolume
  | indexGrid
  | tensorGrid
  | other (value : Nat)
  deriving Repr, DecidableEq

def nanovdbGridClassFromRaw (raw : NanoVDBU32) : NanoVDBGridClass :=
  match raw.toNat with
  | 0 => .unknown
  | 1 => .levelSet
  | 2 => .fogVolume
  | 3 => .staggered
  | 4 => .pointIndex
  | 5 => .pointData
  | 6 => .topology
  | 7 => .voxelVolume
  | 8 => .indexGrid
  | 9 => .tensorGrid
  | n => .other n

inductive NanoVDBGridDataFlag where
  | hasLongGridName
  | hasBBox
  | hasMinMax
  | hasAverage
  | hasStdDeviation
  | isBreadthFirst
  deriving Repr, DecidableEq

def nanovdbGridDataFlags (raw : NanoVDBU32) : List NanoVDBGridDataFlag :=
  let bits := raw.toNat
  (if Nat.testBit bits 0 then [NanoVDBGridDataFlag.hasLongGridName] else []) ++
  (if Nat.testBit bits 1 then [NanoVDBGridDataFlag.hasBBox] else []) ++
  (if Nat.testBit bits 2 then [NanoVDBGridDataFlag.hasMinMax] else []) ++
  (if Nat.testBit bits 3 then [NanoVDBGridDataFlag.hasAverage] else []) ++
  (if Nat.testBit bits 4 then [NanoVDBGridDataFlag.hasStdDeviation] else []) ++
  (if Nat.testBit bits 5 then [NanoVDBGridDataFlag.isBreadthFirst] else [])

inductive NanoVDBGridBlindDataClass where
  | unknown
  | indexArray
  | attributeArray
  | gridName
  | channelArray
  | other (value : Nat)
  deriving Repr, DecidableEq

def nanovdbGridBlindDataClassFromRaw (raw : NanoVDBU32) : NanoVDBGridBlindDataClass :=
  match raw.toNat with
  | 0 => .unknown
  | 1 => .indexArray
  | 2 => .attributeArray
  | 3 => .gridName
  | 4 => .channelArray
  | n => .other n

inductive NanoVDBGridBlindDataSemantic where
  | unknown
  | pointPosition
  | pointColor
  | pointNormal
  | pointRadius
  | pointVelocity
  | pointId
  | worldCoords
  | gridCoords
  | voxelCoords
  | levelSet
  | fogVolume
  | staggered
  | other (value : Nat)
  deriving Repr, DecidableEq

def nanovdbGridBlindDataSemanticFromRaw (raw : NanoVDBU32) : NanoVDBGridBlindDataSemantic :=
  match raw.toNat with
  | 0 => .unknown
  | 1 => .pointPosition
  | 2 => .pointColor
  | 3 => .pointNormal
  | 4 => .pointRadius
  | 5 => .pointVelocity
  | 6 => .pointId
  | 7 => .worldCoords
  | 8 => .gridCoords
  | 9 => .voxelCoords
  | 10 => .levelSet
  | 11 => .fogVolume
  | 12 => .staggered
  | n => .other n

structure NanoVDBGridBlindMetadata where
  dataOffset : NanoVDBI64
  valueCount : NanoVDBU64
  valueSize : NanoVDBU32
  semantic : NanoVDBGridBlindDataSemantic
  dataClass : NanoVDBGridBlindDataClass
  dataType : NanoVDBGridType
  name : Vector NanoVDBU8 256

def nanovdbGridBlindMetadataFromRaw (raw : NanoVDBGridBlindMetaData) : NanoVDBGridBlindMetadata :=
  {
    dataOffset := raw.mDataOffset
    valueCount := raw.mValueCount
    valueSize := raw.mValueSize
    semantic := nanovdbGridBlindDataSemanticFromRaw raw.mSemantic
    dataClass := nanovdbGridBlindDataClassFromRaw raw.mDataClass
    dataType := nanovdbGridTypeFromRaw raw.mDataType
    name := raw.mName
  }

def nanovdbGridTypeIsInteger (gridType : NanoVDBGridType) : Bool :=
  match gridType with
  | .int16 | .int32 | .int64 | .uint32 | .uint8 => true
  | _ => false

def nanovdbGridTypeIsIndex (gridType : NanoVDBGridType) : Bool :=
  match gridType with
  | .index | .onIndex => true
  | _ => false

def nanovdbGridTypeIsFloatingPoint (gridType : NanoVDBGridType) : Bool :=
  match gridType with
  | .float | .double | .half | .fp4 | .fp8 | .fp16 | .fpn => true
  | _ => false

def nanovdbGridTypeIsFloatingPointVector (gridType : NanoVDBGridType) : Bool :=
  match gridType with
  | .vec3f | .vec3d | .vec4f | .vec4d => true
  | _ => false

def nanovdbGridDataValidCombo (gridType : NanoVDBGridType) (gridClass : NanoVDBGridClass) : Bool :=
  match gridClass with
  | .levelSet | .fogVolume => nanovdbGridTypeIsFloatingPoint gridType
  | .staggered => nanovdbGridTypeIsFloatingPointVector gridType
  | .pointIndex | .pointData => gridType == .pointIndex || gridType == .uint32
  | .topology => gridType == .mask
  | .indexGrid => nanovdbGridTypeIsIndex gridType
  | .voxelVolume =>
      gridType == .rgba8 || gridType == .float || gridType == .double ||
      gridType == .vec3f || gridType == .vec3d || gridType == .uint32 || gridType == .uint8
  | .unknown | .tensorGrid => true
  | .other _ => true

def nanovdbGridBlindMetadataIsValid (metaData : NanoVDBGridBlindMetadata) : Bool :=
  match metaData.dataClass with
  | .indexArray =>
      (metaData.semantic == .unknown || metaData.semantic == .pointId) && nanovdbGridTypeIsInteger metaData.dataType
  | .attributeArray =>
      if metaData.semantic == .pointPosition || metaData.semantic == .worldCoords then
        metaData.dataType == .vec3f || metaData.dataType == .vec3d
      else if metaData.semantic == .gridCoords then
        metaData.dataType == .vec3f
      else if metaData.semantic == .voxelCoords then
        metaData.dataType == .vec3f || metaData.dataType == .vec3u16 || metaData.dataType == .vec3u8
      else
        metaData.semantic != .pointId
  | .gridName =>
      metaData.semantic == .unknown && metaData.dataType == .unknown
  | .channelArray | .unknown | .other _ =>
      true

end NumLean
