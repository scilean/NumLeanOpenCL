# NumLeanOpenCL

The OpenCL backend of NumLean. Device buffers `CLBuffer K`, device scalars `CL K` (host or pending), and device
tensors `(CL K)^[n]`, on which NumLean's tensor interfaces run as NumLean's kernel language compiled to OpenCL C,
through this library's driver (`KernelOps (CL Float32)`, `KernelOps (CL Float64)`). The hand-written kernels in
`opencl/` are a reference for the generated ones, not an implementation.

## Where to read

- `docs/STRUCTURE.md`: the folders (hand-written).
- `docs/design/overview.md`: the ten design rules (comments cite them as "design rule N"), how the parts fit, what
  the operations cost, the limitations. Then one document per area in `docs/design/`: `device-scalars.md`,
  `kernels.md` (the driver, decisions, open items), `runtime.md`, `tuning.md`, `hand-written.md`.
- `docs/TRUSTED.md`: the trusted run-time code; the one statement of the driver is the docstring of
  `NumLeanOpenCL/Kernel/Run.lean`.
- `docs/README.md`: building, testing, environment variables, benchmarks.
- `docs/performance/`: measurements, each with its date and device.
- NumLean's documents, in `.lake/packages/NumLean/docs/`: the kernel language (`design/kernels.md`), its skills
  (`skills/`).

## Conventions

- Every function on `CLBuffer` or a device scalar that runs is an `@[extern]` or has an `@[implemented_by]` body;
  the private models appear only in logical bodies and proofs. `Tests/OpenCLTests/Audit.lean` checks it.
- New device code is NumLean's kernel language through the driver, not a new hand-written kernel. A gap is fixed
  in NumLean; until then it is recorded (outside this repository) with its measurement.
- Write the device scalar as `CL K` and `(CL K)^[n]`; the `outParam` `KCL` of `OpenCLType K KCL` appears only on
  `variable` lines, instance headers and extern launchers.
- Never change the NumLean pin in `lakefile.lean` as a side effect: a bump is its own change.
- A test of counts evaluates the expression inside the counted action, with operands from an `IO.Ref`.
- Builds: `lake build`, `lake test` (`NUMLEAN_TEST_ONLY=<group>` for one group). The modules with externs are
  precompiled, so `#eval` runs device code.
