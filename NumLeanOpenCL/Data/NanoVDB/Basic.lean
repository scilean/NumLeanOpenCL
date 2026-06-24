import NumLean

namespace NumLean

/-!
Lean specification of the NanoVDB serialized `Grid` header layout extracted from
`NanoVDB.h`.

This file intentionally models only the fixed-layout metadata portions of the
format (the in-memory layout constraints that every parser/reader relies on).
It does not attempt to implement value decoding or a full runtime binding.
-/

/-- NanoVDB uses a strict 32-byte alignment for serialized buffers. -/
def nanovdbDataAlignment : Nat := 32

/-- Magic values used by NanoVDB grids and files. -/
def nanovdbMagicNumb : UInt64 := 0x304244566f6e614e
def nanovdbMagicGrid : UInt64 := 0x314244566f6e614e
def nanovdbMagicFile : UInt64 := 0x324244566f6e614e
def nanovdbMagicMask : UInt64 := 0x00FFFFFFFFFFFFFF
def nanovdbMagicTagModulus : Nat := 2 ^ 56

/-- Strip version/serial number bits from a magic word and keep only the tag bytes. -/
def nanovdbMagicTag (magic : UInt64) : Nat := magic.toNat % nanovdbMagicTagModulus

def nanovdbMagicTagNumb : Nat := nanovdbMagicTag nanovdbMagicNumb
def nanovdbMagicTagGrid : Nat := nanovdbMagicTag nanovdbMagicGrid
def nanovdbMagicTagFile : Nat := nanovdbMagicTag nanovdbMagicFile

/-- ABI major/minor/patch used by this snapshot of NanoVDB. -/
def nanovdbMajorVersion : Nat := 32
def nanovdbMinorVersion : Nat := 9
def nanovdbPatchVersion : Nat := 1

/--
Top-level serialized grid layout:

```
[GridData: 672B][TreeData: 64B]---[RootData][Root Tiles...]---[Upper Internal Nodes]
---[Lower Internal Nodes]---[Leaf Nodes]---[GridBlindMetaData blocks]---[Blind data...]
```

`[` and `]` imply strict adjacency, `---` implies optional padding.
-/
def nanovdbGridDataSize : Nat := 672
def nanovdbTreeDataSize : Nat := 64
def nanovdbGridBlindMetaDataSize : Nat := 288

/-- Named constants in the fixed headers. -/
def nanovdbGridDataMaxNameSize : Nat := 256
def nanovdbGridBlindMetaDataMaxNameSize : Nat := 256
def nanovdbGridDataReserved : Nat := 16

/-- Offsets and sizes of `GridData` fields in bytes (C++ comments in NanoVDB.h). -/
def nanovdbGridDataFieldInfo : List (String × Nat × Nat) :=
  [
    ("mMagic",                0,   8),
    ("mChecksum",             8,   8),
    ("mVersion",             16,   4),
    ("mFlags",               20,   4),
    ("mGridIndex",           24,   4),
    ("mGridCount",           28,   4),
    ("mGridSize",            32,   8),
    ("mGridName",            40, 256),
    ("mMap",                296, 264),
    ("mWorldBBox",           560,  48),
    ("mVoxelSize",           608,  24),
    ("mGridClass",           632,   4),
    ("mGridType",            636,   4),
    ("mBlindMetadataOffset",  640,   8),
    ("mBlindMetadataCount",   648,   4),
    ("mData0",               652,   4),
    ("mData1",               656,   8),
    ("mData2",               664,   8)
  ]

def nanovdbGridDataFieldByteSum : Nat :=
  nanovdbGridDataFieldInfo.foldl (fun acc (_,_,size) => acc + size) 0

theorem nanovdbGridDataFieldByteSum_eq : nanovdbGridDataFieldByteSum = nanovdbGridDataSize := by
  decide

def nanovdbMapByteSum : Nat :=
  9 * 4 + 9 * 4 + 3 * 4 + 4 + 9 * 8 + 9 * 8 + 3 * 8 + 8

theorem nanovdbMapByteSum_eq : nanovdbMapByteSum = 264 := by
  decide

/-- Minimal exact-size aliases used by the data model. -/
abbrev NanoVDBU8 : Type := UInt8
abbrev NanoVDBU16 : Type := UInt16
abbrev NanoVDBU32 : Type := UInt32
abbrev NanoVDBU64 : Type := UInt64
abbrev NanoVDBI64 : Type := Int64
abbrev NanoVDBF32Bits : Type := UInt32
abbrev NanoVDBF64Bits : Type := UInt64


/-- Bit-compacted NanoVDB version (`11+11+10` bits). -/
structure NanoVDBVersion where
  mData : NanoVDBU32

/-- Decode packed version from `mData` (`major<<21 | minor<<10 | patch`). -/
def nanovdbVersionMajor (v : NanoVDBVersion) : Nat := (v.mData.toNat / (2 ^ 21)) % (2 ^ 11)
def nanovdbVersionMinor (v : NanoVDBVersion) : Nat := (v.mData.toNat / (2 ^ 10)) % (2 ^ 11)
def nanovdbVersionPatch (v : NanoVDBVersion) : Nat := v.mData.toNat % (2 ^ 10)

/-- ABI compatibility only checks the major component in NanoVDB. -/
def nanovdbVersionIsCompatible (v : NanoVDBVersion) : Bool :=
  nanovdbVersionMajor v == nanovdbMajorVersion

/-- CRC payload represented as two 32-bit words (`mCRC32[0]`, `mCRC32[1]`). -/
structure NanoVDBChecksum where
  mCRC32_0 : NanoVDBU32
  mCRC32_1 : NanoVDBU32

/--
Affine transform (`Map`) serialized as raw values.
This matches `Map` in `NanoVDB.h`, which is intentionally 264 bytes and
*not* 32-byte aligned on its own.
-/
structure NanoVDBMap where
  mMatF      : Vector NanoVDBF32Bits 9
  mInvMatF   : Vector NanoVDBF32Bits 9
  mVecF      : Vector NanoVDBF32Bits 3
  mTaperF    : NanoVDBF32Bits
  mMatD      : Vector NanoVDBF64Bits 9
  mInvMatD   : Vector NanoVDBF64Bits 9
  mVecD      : Vector NanoVDBF64Bits 3
  mTaperD    : NanoVDBF64Bits

structure NanoVDBVec3d where
  x : Float
  y : Float
  z : Float

structure NanoVDBVec3dBBox where
  min : NanoVDBVec3d
  max : NanoVDBVec3d

structure NanoVDBCoord where
  x : Int
  y : Int
  z : Int

def nanovdbAxisToIndex (axis : Int) (bitWidth : Nat) : Nat :=
  let axisRange : Nat := 2 ^ bitWidth
  let axisRangeI : Int := axisRange
  let masked : Int := axis % axisRangeI
  if masked < 0 then (masked + axisRangeI).toNat else masked.toNat

def nanovdbNodeCoordToOffset (coord : NanoVDBCoord) (nodeLog2 childLog2 : Nat) : Nat :=
  let xIdx : Nat := nanovdbAxisToIndex coord.x nodeLog2
  let yIdx : Nat := nanovdbAxisToIndex coord.y nodeLog2
  let zIdx : Nat := nanovdbAxisToIndex coord.z nodeLog2
  let childStride : Nat := 1 <<< childLog2
  let xChild : Nat := xIdx / childStride
  let yChild : Nat := yIdx / childStride
  let zChild : Nat := zIdx / childStride
  let nodeStrideY : Nat := 1 <<< nodeLog2
  let nodeStrideX : Nat := 1 <<< (2 * nodeLog2)
  xChild * nodeStrideX + yChild * nodeStrideY + zChild

def nanovdbLeafCoordToOffset (coord : NanoVDBCoord) : Nat :=
  nanovdbNodeCoordToOffset coord 3 0

def nanovdbValueByteOffset (valueIndex : Nat) (valueSize : Nat) : Option Nat :=
  if valueSize = 0 then none else some (valueIndex * valueSize)

def nanovdbLeafValueByteOffset (coord : NanoVDBCoord) (valueSize : Nat) : Option Nat :=
  nanovdbValueByteOffset (nanovdbLeafCoordToOffset coord) valueSize

/--
Blind metadata entries are fixed at 288 bytes each, with a 256-byte name
field and value metadata.
-/
structure NanoVDBGridBlindMetaData where
  mDataOffset : NanoVDBI64
  mValueCount : NanoVDBU64
  mValueSize  : NanoVDBU32
  mSemantic   : NanoVDBU32
  mDataClass  : NanoVDBU32
  mDataType   : NanoVDBU32
  mName       : Vector NanoVDBU8 256

/--
Exactly mirrors `GridData` field order. This is the primary entry point when
reading a serialized NanoVDB buffer.
-/
structure NanoVDBGridData where
  mMagic                : NanoVDBU64
  mChecksum             : NanoVDBChecksum
  mVersion              : NanoVDBVersion
  mFlags                : NanoVDBU32
  mGridIndex            : NanoVDBU32
  mGridCount            : NanoVDBU32
  mGridSize             : NanoVDBU64
  mGridName             : Vector NanoVDBU8 256
  mMap                  : NanoVDBMap
  mWorldBBox            : NanoVDBVec3dBBox
  mVoxelSize            : NanoVDBVec3d
  mGridClass            : NanoVDBU32
  mGridType             : NanoVDBU32
  mBlindMetadataOffset  : NanoVDBI64
  mBlindMetadataCount   : NanoVDBU32
  mData0                : NanoVDBU32
  mData1                : NanoVDBU64
  mData2                : NanoVDBU64

/-- Compatibility check for grid magic fields used in serialized NanoVDB headers. -/
def nanovdbGridDataHasCompatibleMagic (gridData : NanoVDBGridData) : Bool :=
  let magicTag := nanovdbMagicTag gridData.mMagic
  let data2Tag := nanovdbMagicTag gridData.mData2
  (magicTag == nanovdbMagicTagGrid) ||
    (magicTag == nanovdbMagicTagNumb && data2Tag == nanovdbMagicTagGrid) ||
    (magicTag == nanovdbMagicTagNumb)
/--
`TreeData` always follows `GridData` directly and is 64 bytes.
`mNodeOffset[4]` are offsets from `TreeData::this` to first leaf/lower/upper/root
nodes. If a level has zero nodes, that level offset is usually repeated in the
next entry.
-/
structure NanoVDBTreeData where
  mNodeOffset : Vector NanoVDBI64 4
  mNodeCount  : Vector NanoVDBU32 3
  mTileCount  : Vector NanoVDBU32 3
  mVoxelCount : NanoVDBU64

/--
Offset helper functions for `TreeData` fields (byte offsets from the start of
`TreeData`):

* `nodeOffset(level)` for 0..3 (leaf, lower, upper, root): `8 * level`
* `nodeCount(level)` for 0..2 (leaf, lower, upper): `32 + 4 * level`
* `tileCount(level)` for 0..2 (lower, upper, root): `44 + 4 * level`
-/
def nanovdbTreeDataNodeOffsetOffset (level : Nat) : Nat := 8 * level
def nanovdbTreeDataNodeCountOffset (level : Nat) : Nat := 32 + 4 * level
def nanovdbTreeDataTileCountOffset (level : Nat) : Nat := 44 + 4 * level

/-- Accessors for the fixed-width TreeData arrays by explicit level index. -/
def nanovdbTreeDataLeafNodeOffset (treeData : NanoVDBTreeData) : Int64 := treeData.mNodeOffset.get ⟨0, by decide⟩
def nanovdbTreeDataLowerNodeOffset (treeData : NanoVDBTreeData) : Int64 := treeData.mNodeOffset.get ⟨1, by decide⟩
def nanovdbTreeDataUpperNodeOffset (treeData : NanoVDBTreeData) : Int64 := treeData.mNodeOffset.get ⟨2, by decide⟩
def nanovdbTreeDataRootOffset (treeData : NanoVDBTreeData) : Int64 := treeData.mNodeOffset.get ⟨3, by decide⟩

def nanovdbTreeDataLeafNodeCount (treeData : NanoVDBTreeData) : Nat :=
  (treeData.mNodeCount.get (⟨0, by decide⟩ : Fin 3)).toNat
def nanovdbTreeDataLowerNodeCount (treeData : NanoVDBTreeData) : Nat :=
  (treeData.mNodeCount.get (⟨1, by decide⟩ : Fin 3)).toNat
def nanovdbTreeDataUpperNodeCount (treeData : NanoVDBTreeData) : Nat :=
  (treeData.mNodeCount.get (⟨2, by decide⟩ : Fin 3)).toNat

def nanovdbTreeDataLowerTileCount (treeData : NanoVDBTreeData) : Nat :=
  (treeData.mTileCount.get (⟨0, by decide⟩ : Fin 3)).toNat
def nanovdbTreeDataUpperTileCount (treeData : NanoVDBTreeData) : Nat :=
  (treeData.mTileCount.get (⟨1, by decide⟩ : Fin 3)).toNat
def nanovdbTreeDataRootTileCount (treeData : NanoVDBTreeData) : Nat :=
  (treeData.mTileCount.get (⟨2, by decide⟩ : Fin 3)).toNat

/-- Map a tree offset from `TreeData` bytes to a grid-local byte offset if non-negative. -/
def nanovdbOffsetAsNat (value : NanoVDBI64) : Option Nat :=
  let valueI : Int := value.toInt
  if _h : 0 ≤ valueI then
    some valueI.toNat
  else
    none

/--
Root and node dimensions for the default NanoVDB tree depth supported by this
header snapshot:

* root child nodes are 32^3
* lower internal nodes are 16^3
* leaf nodes are 8^3
-/
def nanovdbUpperInternalDim : Nat := 5
def nanovdbLowerInternalDim : Nat := 4
def nanovdbLeafDim : Nat := 3

/-- Canonical constants for node counts at each level. -/
def nanovdbUpperNodeVoxelCount : Nat := 32 ^ 3
def nanovdbLowerNodeVoxelCount : Nat := 16 ^ 3
def nanovdbLeafVoxelCount : Nat := 8 ^ 3

/--
Convenience layout bundle tying together the fixed metadata headers.
The body payload (root, internal nodes, leaf nodes, blind metadata and blind
data) is variable sized and encoded using the offsets inside `GridData` /
`TreeData`.
-/
structure NanoVDBSerializedLayout where
  gridData : NanoVDBGridData
  treeData : NanoVDBTreeData

namespace NanoVDBSerializedLayout

/-- Base offsets (byte offsets from the start of the serialized grid buffer). -/
def gridDataOffset (_ : NanoVDBSerializedLayout) : Nat := 0
def treeDataOffset (_ : NanoVDBSerializedLayout) : Nat := nanovdbGridDataSize

/-- The `TreeData` section is always fixed-length and directly follows `GridData`. -/
def isTreeDataContiguous (_ : NanoVDBSerializedLayout) : Bool := true

def nodeOffset (layout : NanoVDBSerializedLayout) (level : Fin 4) : Option Nat :=
  (nanovdbOffsetAsNat (layout.treeData.mNodeOffset.get level)).map fun o => treeDataOffset layout + o

def rootOffset (layout : NanoVDBSerializedLayout) : Option Nat :=
  nodeOffset layout (⟨3, by decide⟩ : Fin 4)

/-- `mBlindMetadataOffset` is the byte offset (from grid start) to blind metadata blocks. -/
def blindMetadataOffset (layout : NanoVDBSerializedLayout) : Nat :=
  layout.gridData.mBlindMetadataOffset.toInt.toNat

def blindMetadataCount (layout : NanoVDBSerializedLayout) : Nat :=
  layout.gridData.mBlindMetadataCount.toNat

def isLayoutConsistent (layout : NanoVDBSerializedLayout) : Bool :=
  let rootNext := layout.treeData.mNodeOffset.get (⟨3, by decide⟩ : Fin 4)
  let rootTileCount := (layout.treeData.mTileCount.get (⟨2, by decide⟩ : Fin 3)).toNat
  let activeVoxels := layout.treeData.mVoxelCount
  (rootNext.toInt ≥ 0) &&
    (rootTileCount +
        (layout.treeData.mNodeCount.get (⟨2, by decide⟩ : Fin 3)).toNat +
        layout.treeData.mVoxelCount.toNat != 0) &&
    activeVoxels.toNat <= layout.gridData.mGridSize.toNat

end NanoVDBSerializedLayout

end NumLean
