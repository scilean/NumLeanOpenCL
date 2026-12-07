/-
Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
/-!
# A launch without generated code stops the program, unless `NUMLEAN_ALLOW_SEMANTICS=1`

A launch of a kernel on the device that cannot run generated code (`deviceWidthOf`, `slowWhy`) runs NumLean's
`runSemantics`: it stops the program with the launch and the reason, unless `NUMLEAN_ALLOW_SEMANTICS=1`. The test
groups that run such launches on purpose (`semanticsGroups` in `Tests.lean`) run in a child process with the opt-in:
that they pass there is the test of the opt-in (the semantics computes what they check). This group runs each of
them in a child process **without** the opt-in and checks that the child stops (a non-zero exit code) with the
message of its reason:

* `Forged`: a buffer of integers given as elements (`HostInts.elems`), which no compiled code reads;
* `KernelCodegen`: a launch whose integers have no bound that fits 64 bits;
* `KernelFunctions`: a kernel that calls a primitive made by a user (`floor`), which the code generator does not print;
* `EndToEnd`: the host reference by the interpreter as a backend (NumLean's default `KernelOps`) over `10 ^ 6` work
  items.

Not exercised by a group of this library: a grid with more axes than the kernel reads and a work-group larger than
the device allows (the reasons `slowWhy` gives first and third).
-/

namespace OpenCLTests.SemanticsStop

/-- The groups that run the semantics on purpose, and a part of the message of the first launch that stops each. -/
def cases : List (String × String) :=
  [("Forged", "a buffer of integers is not stored in 4- or 8-byte machine integers"),
   ("KernelCodegen", "an integer of this launch has no bound that fits 64 bits"),
   ("KernelFunctions", "the generated code cannot compute this kernel (a call of the primitive `floor`"),
   ("EndToEnd", "more than 65536 (`semanticsSmall`)")]

/-- Whether `sub` occurs in `s`. -/
def has (s sub : String) : Bool := (s.splitOn sub).length > 1

/-- **The test.** -/
def run : IO Unit := do
  let app ← IO.appPath
  for (g, why) in cases do
    let env := #[("NUMLEAN_TEST_ONLY", some g), ("NUMLEAN_TEST_SEMANTICS_CHILD", some "1"),
      ("NUMLEAN_ALLOW_SEMANTICS", none)]
    let o ← IO.Process.output { cmd := app.toString, env := env }
    unless o.exitCode == 1 do
      throw <| IO.userError s!"SemanticsStop: {g} without the opt-in exits with {o.exitCode}, not 1"
    unless has o.stderr "has no compiled code for this launch" && has o.stderr why &&
        has o.stderr "NUMLEAN_ALLOW_SEMANTICS=1" do
      throw <| IO.userError s!"SemanticsStop: {g}: the message does not give the reason `{why}`:\n{o.stderr}"
  IO.println s!"SemanticsStop: {cases.length} groups that run the semantics stop without the opt-in, with the reason"

end OpenCLTests.SemanticsStop
