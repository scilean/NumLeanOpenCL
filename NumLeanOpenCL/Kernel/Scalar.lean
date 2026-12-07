/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLeanOpenCL.Data.Tensor
public import NumLeanOpenCL.Data.Scalar
public import NumLean.Kernel.Run.Launch
public import NumLean.Kernel.Codegen.C
public import NumLean.Kernel.Machine.Int
public import NumLean.SmallTensor.Scalars

/-!
# Device scalars of the kernel language

What the kernel language (`NumLean/Kernel/`, namespace `NumLean.KernelLang`) needs of a device scalar before any
launch:

* `CLReal K`: a host scalar `K` (`Float32`, `Float64`) whose device type `CL K` is the `real` of a generated
  kernel: the precision of the generated text, the build options, the bytes of a by-value kernel argument;
* the instances `SmallTensorOps (CL Float32)` and `SmallTensorOps (CL Float64)`: a small tensor of device scalars
  is an `Array` of its components in row-major order (`SmallTensor.packedOps`). It is the value of a small-array
  parameter and what the semantics computes with when a launch falls back to it; a *buffer* of small arrays is a
  device buffer of scalars (`Tensor (SmallTensor (CL K) s) I` has the storage `CLBuffer K`);
* `Env.toDevice`: host parameters as device parameters; `Env.toArgs`: the by-value kernel arguments of device
  parameters (a pending `real` is read back: one sync).

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean NumLean.Tensor

/-- A real scalar that kernels are generated for. -/
class CLReal (K : Type) where
  /-- The precision of the generated text. -/
  prec : Prec
  /-- The bytes of an element. -/
  elemBytes : Nat
  /-- The little-endian bytes of a value: a by-value kernel argument. -/
  bytes : K → ByteArray
  /-- The build options of a generated kernel at this precision. -/
  options : String

/-- The little-endian bytes of a 32-bit value. -/
def le32 (u : UInt32) : ByteArray :=
  ByteArray.mk #[u.toUInt8, (u >>> 8).toUInt8, (u >>> 16).toUInt8, (u >>> 24).toUInt8]

/-- The little-endian bytes of a 64-bit value. -/
def le64 (u : UInt64) : ByteArray :=
  le32 u.toUInt32 ++ le32 (u >>> 32).toUInt32

/-- An integer that fits the width `w`, as a kernel argument. -/
def leInt (w : IntW) (x : Int) : ByteArray :=
  match w with
  | .i32 => le32 (Int32.ofInt x).toUInt32
  | .i64 => le64 (Int64.ofInt x).toUInt64

instance : CLReal Float32 := ⟨.f32, 4, fun x => le32 x.toBits, ""⟩
instance : CLReal Float64 := ⟨.f64, 8, fun x => le64 x.toBits, "-DNUMLEAN_FP64=1"⟩

/-- Small tensors of `CL Float32`: an `Array` of the components. -/
instance instSmallTensorOpsCLFloat32 :
    SmallTensorOps CLFloat32 (fun s => SmallTensor.Packed (Array CLFloat32) s.numel) :=
  SmallTensor.packedOps (Array CLFloat32)

/-- Small tensors of `CL Float64`: an `Array` of the components. -/
instance instSmallTensorOpsCLFloat64 :
    SmallTensorOps CLFloat64 (fun s => SmallTensor.Packed (Array CLFloat64) s.numel) :=
  SmallTensor.packedOps (Array CLFloat64)

section

variable {K KCL : Type} [OpenCLType K KCL] {Kt KCLt : {r : Rank} → Shape r → Type} [SmallTensorOps K Kt]
  [SmallTensorOps KCL KCLt]

/-- Host parameters as device parameters (host scalars: nothing is uploaded). -/
def Env.toDevice : (Γ : List Ty) → Env K Γ → Env KCL Γ
  | [], _ => ()
  | .real :: Γ, ρ => ((OpenCLType.toDevice (ρ.1 : K) : KCL), Env.toDevice Γ ρ.2)
  | .int :: Γ, ρ => ((ρ.1 : Int), Env.toDevice Γ ρ.2)
  | .bool :: Γ, ρ => ((ρ.1 : Bool), Env.toDevice Γ ρ.2)
  | .uint false :: Γ, ρ => ((ρ.1 : UInt32), Env.toDevice Γ ρ.2)
  | .uint true :: Γ, ρ => ((ρ.1 : UInt64), Env.toDevice Γ ρ.2)
  | .iarr s :: Γ, ρ => ((ρ.1 : SmallTensor Int s), Env.toDevice Γ ρ.2)
  | .arr s :: Γ, ρ =>
    ((SmallTensor.ofFlat fun k => (OpenCLType.toDevice ((ρ.1 : SmallTensor K s).getFlat k) : KCL) :
      SmallTensor KCL s), Env.toDevice Γ ρ.2)

/-- **The by-value kernel arguments of device parameters**, parameter by parameter, each as its machine values in
the order of `Codegen.paramArgs`, with the integers at the width `w`. A `real` is passed by value: a pending
device scalar is read back (one sync). -/
def Env.toArgs [CLReal K] (w : IntW) : (Γ : List Ty) → Env KCL Γ → List (Array ByteArray)
  | [], _ => []
  | .real :: Γ, ρ => #[CLReal.bytes (OpenCLType.toHost (ρ.1 : KCL) : K)] :: Env.toArgs w Γ ρ.2
  | .int :: Γ, ρ => #[leInt w (ρ.1 : Int)] :: Env.toArgs w Γ ρ.2
  | .bool :: Γ, ρ => #[le32 (if (ρ.1 : Bool) then 1 else 0)] :: Env.toArgs w Γ ρ.2
  | .uint false :: Γ, ρ => #[le32 (ρ.1 : UInt32)] :: Env.toArgs w Γ ρ.2
  | .uint true :: Γ, ρ => #[le64 (ρ.1 : UInt64)] :: Env.toArgs w Γ ρ.2
  | .iarr s :: Γ, ρ =>
    (Array.ofFn fun (k : Fin s.numel) => leInt w ((ρ.1 : SmallTensor Int s).getFlat k)) :: Env.toArgs w Γ ρ.2
  | .arr s :: Γ, ρ =>
    (Array.ofFn fun (k : Fin s.numel) => CLReal.bytes (OpenCLType.toHost ((ρ.1 : SmallTensor KCL s).getFlat k) : K))
      :: Env.toArgs w Γ ρ.2

end

end NumLean.KernelLang
