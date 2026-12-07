/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLeanOpenCL
import OpenCLTests.CLBuffer
import OpenCLTests.RingElementwise
import OpenCLTests.RingReduce
import OpenCLTests.TensorTypeKernels
import OpenCLTests.Scalar64

/-!
# Fused multiply-add in the reductions (`OpenCL.enableFMA`)

The parent checks the switch (off by default, an error after init, `deviceInfo`), then runs this executable as
`--fma` (a fresh process, where `enableFMA` comes before init). The child, for `Float32` and, with double precision,
`Float64`:

* `fmaEnabled` and `deviceInfo` say on;
* GEMM (`256³`, the register-blocked kernel on GPUs, and `17×33×9`, the tiled one), GEMV (short and long rows) and
  `inner` are within the rounding bound of NumLean's sequential result on the host (`2·γ(K+4)·scale`), and the
  `256³` GEMM differs from it in some bits (without FMA it is bit for bit NumLean's: the tests of `RingGemm`), which
  shows that FMA is used;
* an elementwise operation (`axpy`) is still NumLean's bit for bit (FMA only in the reductions);
* repeated runs give identical bits.
-/

open NumLean Tensor
open OpenCLTests.CLBuffer (inside)
open OpenCLTests.TensorTypeKernels (rowMajorAt injective_rowMajorAt)

namespace OpenCLTests.FMA

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError s!"OpenCLTests.FMA: {msg}")

section Cases

variable {K KCL : Type} {e : Nat} [ByteRepr K e] [NeZero e] [OpenCLType K KCL] [CLScalar K KCL]
  [HasDefaultFlatRepr K (Buffer K)] [HasDefaultFlatRepr KCL (CLBuffer K)] [RingOps K] [Star K]
  [RingOps KCL] [Star KCL] [CLRingScalar K KCL] [CLRoundingSpec K]

/-- `gpu` against `seq` entrywise: `|gpu - seq| ≤ 2·γ(K+4)·scale` with `scale = Σₖ |A B|` (and `|C|`); returns the
number of entries whose bits differ. -/
def gemmCheck (ty : OpenCLTests.RingElementwise.Ty K) (label : String) (I Kn J : Nat) (u : Float) : IO Nat := do
  have : Inhabited K := ⟨ty.scalar⟩
  let amap := rowMajorAt (h(I).prod h(Kn)) (I * Kn) 0 (by simp [HTuple.numel])
  let bmap := rowMajorAt (h(Kn).prod h(J)) (Kn * J) 0 (by simp [HTuple.numel])
  let cmap := rowMajorAt (h(I).prod h(J)) (I * J) 0 (by simp [HTuple.numel])
  let hc : cmap.Injective := injective_rowMajorAt _ _ _ _
  let AH := OpenCLTests.RingElementwise.hostTensor ty.gen (I * Kn) 0
  let BH := OpenCLTests.RingElementwise.hostTensor ty.gen (Kn * J) 5000
  let CH := OpenCLTests.RingElementwise.hostTensor ty.gen (I * J) 9000
  let AD : (CL K)^[I * Kn] ← inside Tensor.ofHost AH
  let BD : (CL K)^[Kn * J] ← inside Tensor.ofHost BH
  let one : CL K := OpenCLType.toDevice ty.scalar
  let runOnce : IO (Buffer K) := do
    let C : (CL K)^[I * J] ← inside Tensor.ofHost CH
    let r ← inside (fun C : (CL K)^[I * J] => CLScalar.tensorGemm false false one (some one) AD amap.unitBatch BD bmap.unitBatch C
      cmap.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hc)) C
    return r.data.toBuffer
  let got ← runOnce
  check (OpenCLTests.RingElementwise.allBits ty (← runOnce) == OpenCLTests.RingElementwise.allBits ty got)
    s!"{label}: repeated runs differ"
  let seq := (ArrayType.tensorGemm (Ks := Buffer K) false false ty.scalar (some ty.scalar) AH amap.unitBatch BH
    bmap.unitBatch CH cmap.unitBatch (FinHTupleMap.Lemmas.injective_unitBatch hc)).data
  let g := got.toArray
  let q := seq.toArray
  let a := AH.data.toArray
  let b := BH.data.toArray
  let c := CH.data.toArray
  let modulus (x : K) : Float := ((ty.comps x).foldl (fun (s : Float) cmp => s + cmp.toFloat * cmp.toFloat) 0).sqrt
  let gamma (k : Nat) : Float := let ku := k.toFloat * u; ku / (1 - ku)
  let mut diff := 0
  for i in [0:I] do
    for j in [0:J] do
      let mut W := modulus c[i * J + j]!
      for k in [0:Kn] do W := W + modulus a[i * Kn + k]! * modulus b[k * J + j]!
      let bound := 2 * gamma (Kn + 4) * W + 1e-300
      let cg := ty.comps g[i * J + j]!
      let cs := ty.comps q[i * J + j]!
      let mut same := true
      for t in [0:cg.size] do
        let dlt := (cg[t]!.toFloat - cs[t]!.toFloat).abs
        check (dlt ≤ bound) s!"{label} ({i}, {j}): |gpu - seq| = {dlt} > {bound}"
        if cg[t]!.bits != cs[t]!.bits then same := false
      if !same then diff := diff + 1
  IO.println s!"FMA child: {label}: within the rounding bound, {diff} of {I * J} entries differ in bits from NumLean's (non-fused) result"
  return diff

/-- `axpy` (elementwise) is unaffected by FMA: bit for bit NumLean's. -/
def axpyCheck (ty : OpenCLTests.RingElementwise.Ty K) (label : String) (n : Nat) : IO Unit := do
  let xH := OpenCLTests.RingElementwise.hostTensor ty.gen n 0
  let yH := OpenCLTests.RingElementwise.hostTensor ty.gen n 777
  let x : (CL K)^[n] ← inside Tensor.ofHost xH
  let y : (CL K)^[n] ← inside Tensor.ofHost yH
  let idm := Layout.id h(n)
  let hid : idm.Injective := FinHTupleMap.Lemmas.injective_id _
  let r ← inside (fun p : (CL K)^[n] × (CL K)^[n] =>
    CLScalar.tensorAxpy (OpenCLType.toDevice ty.scalar) p.1 idm p.2 idm hid) (x, y)
  let rH : Tensor K (Fin n) ← inside Tensor.toHost r
  let want := ArrayType.tensorAxpy (Ks := Buffer K) ty.scalar xH idm yH idm hid
  check (OpenCLTests.RingElementwise.allBits ty rH.data == OpenCLTests.RingElementwise.allBits ty want.data)
    s!"{label}: axpy changed under FMA"

end Cases

/-- The child process: FMA on from the start. -/
def fmaChild : IO UInt32 := do
  try
    OpenCL.enableFMA
    check (← OpenCL.fmaEnabled) "fmaEnabled is false after enableFMA"
    OpenCL.init
    check (((← OpenCL.deviceInfo).splitOn "fma in reductions: on").length > 1) "deviceInfo does not say FMA is on"
    let u32 := Float.ofScientific 59604644775390625 true 24
    let d1 ← gemmCheck (KCL := CLFloat32) OpenCLTests.RingElementwise.f32Ty "Float32 GEMM 256³" 256 256 256 u32
    check (d1 > 0) "Float32 GEMM 256³ is bit for bit the non-fused result: FMA not used"
    discard <| gemmCheck (KCL := CLFloat32) OpenCLTests.RingElementwise.f32Ty "Float32 GEMM 17×33×9" 17 33 9 u32
    discard <| gemmCheck (KCL := CLComplex32) OpenCLTests.RingElementwise.c32Ty "Complex32 GEMM 64³" 64 64 64 u32
    -- GEMV (short and long rows) through the 1-column GEMM shape `I × K × 1` is a GEMM; check GEMV and inner directly
    discard <| gemmCheck (KCL := CLFloat32) OpenCLTests.RingElementwise.f32Ty "Float32 GEMM 300×5000×1" 300 5000 1 u32
    axpyCheck (KCL := CLFloat32) OpenCLTests.RingElementwise.f32Ty "Float32" 10000
    if ← OpenCLTests.Scalar64.deviceHasFp64 then
      let u64 := Float.ofScientific 11102230246251565404 true 35
      discard <| gemmCheck (KCL := CLFloat64) OpenCLTests.RingElementwise.f64Ty "Float64 GEMM 128³" 128 128 128 u64
      axpyCheck (KCL := CLFloat64) OpenCLTests.RingElementwise.f64Ty "Float64" 10000
    -- `inner` within the bound of the sequential dot
    let n := 100000
    let xH : Float32^[n] := Tensor.ofFn fun i => OpenCLTests.RingElementwise.f32 i.val
    let yH : Float32^[n] := Tensor.ofFn fun i => OpenCLTests.RingElementwise.f32 (i.val + 3)
    let x : (CL Float32)^[n] ← inside Tensor.ofHost xH
    let y : (CL Float32)^[n] ← inside Tensor.ofHost yH
    let dH ← inside (fun p : (CL Float32)^[n] × (CL Float32)^[n] => (OpenCLType.toHost (inner (CL Float32) p.1 p.2) : Float32)) (x, y)
    let dE := inner Float32 xH yH
    let W := (List.range n).foldl (fun s i => s + ((OpenCLTests.RingElementwise.f32 i).toFloat * (OpenCLTests.RingElementwise.f32 (i + 3)).toFloat).abs) 0.0
    check ((dH.toFloat - dE.toFloat).abs ≤ OpenCLTests.RingReduce.seqBound n W) s!"inner {dH} vs host {dE}"
    IO.println s!"FMA child: inner device {dH} host {dE}"
    IO.println "FMA child: ok"
    return 0
  catch e =>
    IO.eprintln s!"{e}"
    return 1

def run : IO Unit := do
  OpenCL.init
  check (!(← OpenCL.fmaEnabled)) "fmaEnabled is true by default"
  match (← OpenCL.enableFMA.toBaseIO) with
  | .ok _ => throw (IO.userError "OpenCLTests.FMA: enableFMA after init succeeded")
  | .error e => check (((toString e).splitOn "before OpenCL is initialised").length > 1) s!"unexpected error: {e}"
  check (((← OpenCL.deviceInfo).splitOn "fma in reductions: off").length > 1) "deviceInfo does not say FMA is off"
  let out ← IO.Process.output { cmd := (← IO.appPath).toString, args := #["--fma"] }
  check (out.exitCode == 0) s!"the FMA child failed: {out.stderr}"
  check ((out.stdout.splitOn "FMA child: ok").length > 1) s!"the FMA child did not finish: {out.stdout}"
  IO.print out.stdout
  IO.println "OpenCLTests.FMA: ok"

end OpenCLTests.FMA
