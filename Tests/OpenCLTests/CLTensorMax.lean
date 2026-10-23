import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.CLBufferMatrix

/-!
# `CLTensor.maxEntry`: the order-preserving max tree on the device

Every case builds a device vector `(CL Float32)^[m + 1]` from **raw bit patterns** (the bytes of a
`Buffer Float32` uploaded by `CLBuffer.ofBuffer`, so NaN payloads reach the device unchanged) and checks,
with 0 mismatches allowed (max is exact and the spec is an equality, `CLTensor.maxEntry_eq`):

* the bits (`toBits`) of the result read back against NumLean's host `Tensor.maxEntry` of the same data
  (`Tensor.toHost`), as `CLTensor.toHost_maxEntry` states;
* the **raw** bits of the result (copied on the device into a buffer by `CLFloat32.replicate` and read as
  bytes) against the raw bits of the entry that the sequential `ROps.max` fold selects: the last NaN, else
  the first occurrence of the maximum. Lean's `Float32.toBits` canonicalizes NaNs, so only the raw bytes
  show the payload;
* the same bits under the local-size caps 256, 64, 7 and 1 and over 10 repeated runs.

Data: random values for `m + 1 = 1, 2, 31, 4096, 10^6, 10^7`; the maximum at the first, the last and a
middle index; `+0` and `-0` ties in both orders (also across lanes and groups); several NaNs with distinct
payloads and signs (the last one must win); `+∞`, `-∞`, and an all-`-∞` vector.

Exact counters for one call: 2 launches, 2 allocations, 0 syncs, 0 bytes up or down; the readback is 1
sync, 4 bytes down and 1 scalar transfer. NumLean's generic `Tensor.maxEntry` on the device vector (the
per-element path) is measured at `n = 1000` for contrast, and the timings of `CLTensor.maxEntry` and
`CLScalar.tensorSum` at `10^6` and `10^7` are printed (the bandwidth of the contiguous chunks).
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.CLBufferMatrix (rawBytes)

namespace OpenCLTests.CLTensorMax

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.CLTensorMax: {msg}")

def hex (u : UInt32) : String := "0x" ++ String.ofList (Nat.toDigits 16 u.toNat)

/-- The little-endian bytes of the bit patterns. -/
def patternBytes (bits : Array UInt32) : ByteArray := Id.run do
  let mut bs := ByteArray.emptyWithCapacity (4 * bits.size)
  for u in bits do
    bs := bs.push u.toUInt8 |>.push (u >>> 8).toUInt8 |>.push (u >>> 16).toUInt8 |>.push (u >>> 24).toUInt8
  return bs

/-- The device vector of the raw bit patterns `bits` (`m + 1` of them). -/
def devVec (m : Nat) (bits : Array UInt32) : IO ((CL Float32)^[m + 1]) := do
  let b : Buffer Float32 := Buffer.ofByteArray (patternBytes bits)
  let cb ← inside CLBuffer.ofBuffer b
  if h : cb.size = m + 1 then return CLScalar.tensorOfBuffer cb h
  else throw (IO.userError s!"OpenCLTests.CLTensorMax: {bits.size} patterns for {m + 1} entries")

/-- The raw bits of a device scalar: copied on the device into a one-element buffer, read as bytes. -/
def rawBits (r : CL Float32) : IO UInt32 := do
  let b ← inside (fun r => CLFloat32.replicate 1 r) r
  let bs := rawBytes b.toBuffer
  return bs[0]!.toUInt32 ||| (bs[1]!.toUInt32 <<< 8) ||| (bs[2]!.toUInt32 <<< 16) ||| (bs[3]!.toUInt32 <<< 24)

/-- The raw bits of the entry that the sequential fold of `ROps.max` selects: the last NaN, else the
first occurrence of the maximum (`<` on the values, so `+0` and `-0` tie). -/
def expectedRaw (bits : Array UInt32) : UInt32 := Id.run do
  let mut cur := bits[0]!
  for u in bits[1:] do
    let a := Float32.ofBits cur
    let b := Float32.ofBits u
    if b.isNaN then cur := u else if a < b then cur := u
  return cur

/-- The host value of a scalar (1 sync for a pending one). -/
def hostVal (r : CL Float32) : IO Float32 := inside (fun r => (OpenCLType.toHost r : Float32)) r

/-- One call of `CLTensor.maxEntry` and its readback (raw bits too). -/
def runOnce {m : Nat} (xD : (CL Float32)^[m + 1]) : IO (UInt32 × UInt32) := do
  let r ← inside CLTensor.maxEntry xD
  return ((← hostVal r).toBits, ← rawBits r)

/-- The checks of the module docstring on the bit patterns `bits` (`m + 1` of them). -/
def case (label : String) (m : Nat) (bits : Array UInt32) : IO Unit := do
  let xD ← devVec m bits
  let xH : Float32^[m + 1] ← inside (Tensor.toHost (X := Float32)) xD
  let ref := Tensor.maxEntry xH
  let refRaw := expectedRaw bits
  -- one call, exact counters
  let (r, d) ← OpenCL.withCounters (inside CLTensor.maxEntry xD)
  check (d == { kernelLaunches := 2, allocations := 2 }) s!"{label}: counters {repr d}"
  let (v, d2) ← OpenCL.withCounters (hostVal r)
  check (d2 == { hostSyncs := 1, bytesDown := 4, scalarTransfers := 1 }) s!"{label}: readback counters {repr d2}"
  check (v.toBits == ref.toBits)
    s!"{label}: device {hex v.toBits}, host Tensor.maxEntry {hex ref.toBits}"
  let raw ← rawBits r
  check (raw == refRaw) s!"{label}: raw device bits {hex raw}, expected {hex refRaw}"
  -- local-size caps and repeated runs
  for cap in [256, 64, 7, 1] do
    OpenCL.debugSetLocalSizeCap cap
    let got ← try runOnce xD finally OpenCL.debugSetLocalSizeCap 0
    check (got == (v.toBits, raw)) s!"{label}: local-size cap {cap} gives {hex got.1}/{hex got.2}"
  for _ in [0:10] do
    let got ← runOnce xD
    check (got == (v.toBits, raw)) s!"{label}: a repeated run gives {hex got.1}/{hex got.2}"
  IO.println s!"CLTensorMax: {label}: {m + 1} entries, max {Float32.ofBits raw} (raw {hex raw}), bit-identical to Tensor.maxEntry under caps 256, 64, 7, 1 and 10 runs"

/-- Pseudo-random values in `[-1000, 1000)` with three decimals (a 32-bit LCG). -/
def randBits (seed n : Nat) : Array UInt32 := Id.run do
  let mut s : UInt32 := seed.toUInt32 * 2654435761 + 1
  let mut out := Array.emptyWithCapacity n
  for _ in [0:n] do
    s := s * 1664525 + 1013904223
    let v : Float32 := (Float32.ofNat ((s >>> 8).toNat % 2000000) - 1000000) * 0.001
    out := out.push v.toBits
  return out

def bitsOf (x : Float32) : UInt32 := x.toBits

def posZero : UInt32 := 0x00000000
def negZero : UInt32 := 0x80000000
def posInf : UInt32 := 0x7f800000
def negInf : UInt32 := 0xff800000

/-- Raw bits with `vals` set at the given positions. -/
def withAt (bits : Array UInt32) (vals : List (Nat × UInt32)) : Array UInt32 :=
  vals.foldl (fun b (i, u) => b.set! i u) bits

/-- Negative values only, so that a zero is the maximum. -/
def negBits (seed n : Nat) : Array UInt32 :=
  (randBits seed n).map fun u => (-((Float32.ofBits u).abs + 1)).toBits

/-- The timing of `f` (with its readback), the best of 5 runs after a warm-up. -/
def timeIt (f : IO Unit) : IO Nat := do
  f
  let mut best := 1000000000
  for _ in [0:5] do
    let t0 ← IO.monoNanosNow
    f
    let t1 ← IO.monoNanosNow
    best := min best (t1 - t0)
  return best

def run : IO Unit := do
  -- random data
  for N in [1, 2, 31, 4096, 1000000, 10000000] do
    case s!"random N={N}" (N - 1) (randBits N N)
  -- the maximum at the first, the last and a middle index
  for N in [31, 4096, 1000000] do
    let b := randBits (N + 1) N
    case s!"max first N={N}" (N - 1) (withAt b [(0, bitsOf 5000)])
    case s!"max last N={N}" (N - 1) (withAt b [(N - 1, bitsOf 5000)])
    case s!"max middle N={N}" (N - 1) (withAt b [(N / 2 + 1, bitsOf 5000)])
    case s!"max twice N={N}" (N - 1) (withAt b [(N / 3, bitsOf 5000), (2 * N / 3, bitsOf 5000)])
  -- `+0/-0` ties in both orders, within a lane and across lanes and groups
  for N in [2, 31, 4096, 1000000] do
    let b := negBits (N + 2) N
    let pairs : List (Nat × Nat) :=
      [(0, 1), (0, N - 1), (N / 2, N / 2 + 1), (N / 3, 2 * N / 3)].filter fun (i, j) => i < j && j < N
    for (i, j) in pairs do
      case s!"-0 then +0 at {i}, {j} N={N}" (N - 1) (withAt b [(i, negZero), (j, posZero)])
      case s!"+0 then -0 at {i}, {j} N={N}" (N - 1) (withAt b [(i, posZero), (j, negZero)])
  -- NaNs with distinct payloads and signs: the last one wins
  for N in [3, 31, 4096, 1000000, 10000000] do
    let b := randBits (N + 3) N
    let nans : List (Nat × UInt32) :=
      [(0, 0x7fc00011), (N / 3, 0xffc00022), (N / 2, 0x7fc12345), (N - 1 - N / 5, 0xffd00044)]
    case s!"NaNs N={N}" (N - 1) (withAt b (nans.filter (·.1 < N)))
    case s!"NaN then max N={N}" (N - 1) (withAt b [(1, 0x7fc00055), (N - 1, bitsOf 5000)])
  -- infinities
  for N in [1, 31, 4096, 1000000] do
    let b := randBits (N + 4) N
    case s!"+inf N={N}" (N - 1) (withAt b [(N / 2, posInf), (N - 1, negInf)])
    case s!"-inf first N={N}" (N - 1) (withAt b [(0, negInf)])
    case s!"all -inf N={N}" (N - 1) (Array.replicate N negInf)
    case s!"+inf and NaN N={N}" (N - 1) (withAt b [(0, posInf), (N - 1, 0x7fc00066)])
  -- NumLean's generic `Tensor.maxEntry` on the device: the per-element path, for contrast
  let xD ← devVec 999 (randBits 7 1000)
  let (g, dg) ← OpenCL.withCounters (inside (fun x : (CL Float32)^[1000] => Tensor.maxEntry x) xD)
  let gv ← hostVal g
  let (k, dk) ← OpenCL.withCounters (inside CLTensor.maxEntry xD)
  let kv ← hostVal k
  check (gv.toBits == kv.toBits) s!"generic {gv}, CLTensor {kv}"
  let tg ← timeIt do discard <| hostVal (← inside (fun x : (CL Float32)^[1000] => Tensor.maxEntry x) xD)
  let tk ← timeIt do discard <| hostVal (← inside CLTensor.maxEntry xD)
  IO.println s!"CLTensorMax: n = 1000: generic Tensor.maxEntry {repr dg}, {tg / 1000} µs; CLTensor.maxEntry {repr dk}, {tk / 1000} µs"
  -- bandwidth: `CLTensor.maxEntry` against `CLScalar.tensorSum` (strided lanes) on the same data
  for N in [1000000, 10000000] do
    let xD ← devVec (N - 1) (randBits 11 N)
    let tm ← timeIt do discard <| hostVal (← inside CLTensor.maxEntry xD)
    let ts ← timeIt do
      discard <| hostVal (← inside (fun x : (CL Float32)^[N - 1 + 1] => CLScalar.tensorSum x (Layout.id _)) xD)
    IO.println s!"CLTensorMax: N = {N}: CLTensor.maxEntry {tm / 1000} µs ({(4 * N).toFloat / tm.toFloat} GB/s), tensorSum {ts / 1000} µs ({(4 * N).toFloat / ts.toFloat} GB/s), both with the 4-byte readback"
  IO.println "OpenCLTests.CLTensorMax: ok"

end OpenCLTests.CLTensorMax
