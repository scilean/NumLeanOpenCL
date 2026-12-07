# Trusted run-time code

What NumLeanOpenCL trusts beyond the kernel of Lean and beyond what NumLean trusts. The assumption of each group is
stated in the docstring named below; this file says in one sentence what is trusted and where to read. It is a map
of existing statements, not an audit: there is no generated list of trusted sites as in NumLean.

## The driver of the kernel language

* **Trusted:** one launch of the text that NumLean's code generator prints for a kernel, with the arguments bound as
  the driver binds them, stores what the kernel's reference semantics computes at the scalar `CL K`.
* **Read:** the section "What is trusted" of `NumLeanOpenCL/Kernel/Run.lean`: the code generator, the test of a
  fresh output, the memo of the decisions, the handles of integer buffers, the packed text, the launch in C
  (`CLBuffer.kfast`), the OpenCL compiler and device. `NumLeanOpenCL/Kernel/Complex.lean`, "What is trusted": a
  buffer of complex scalars read as the buffer of their parts on the same memory.
* **Pinned by:** `Tests/OpenCLTests/Kernel*.lean` (launches against the interpreter, bit for bit), `KernelCx`.

## Device buffers and device scalars

* **Trusted:** every extern on `CLBuffer K` and on the device scalars computes its logical body, whose model is
  the host buffer or the host scalar (design rules 1 and 2, `docs/design/overview.md`).
* **Read:** the module docstrings of `NumLeanOpenCL/Data/CLBuffer/Basic.lean` and `Data/Scalar/Basic.lean`.
* **Pinned by:** the audit `Tests/OpenCLTests/Audit.lean` (the private models are not used by code that runs; every
  definition that runs is an extern or has an `@[implemented_by]` body), and the groups `CLBuffer`, `Scalar*`,
  `Tensor*`.

## The device's floating-point arithmetic

* **Trusted:** the device computes `+ - * /`, `sqrt` and `fma` as the host does, correctly rounded, nothing
  contracted. **Known to be false for the elementary functions** (`exp`, `log`, `sin`, …): a device kernel calls
  the device's built-ins, which differ from the host's C library in the last bit on some arguments, while the
  semantics uses the host's. Also trusted: that no device compiler folds a call through a `volatile`.
* **Read:** `docs/design/device-scalars.md`; the docstring of `NumLean.scalarFnOnDevice`
  (`Data/Scalar/Basic.lean`).
* **Pinned by:** `Tests/OpenCLTests/Forged.lean`; the counterexamples are in NumLeanNativeFalse (`device/*`).

## The tuning tables

* **Trusted:** the device of a run, read once per process, is the device that computes (`OpenCL.Tuning.runDevice`
  is an opaque constant in the logic).
* **Read:** `NumLeanOpenCL/Kernel/Tuning/Built.lean`, "What the logic assumes".
* **Pinned by:** `Tests/OpenCLTests/TuningBuilt.lean`, `Tests/tuning-build.sh`.

## Not covered

* **The hand-written kernels** (`NumLeanOpenCL/HandWritten/`, the launchers of `Data/Ring/`, `opencl/*.cl`): their
  logical bodies are NumLean's generic definitions or admissible values. The launchers of `Data/Ring/` are audited,
  the modules of `HandWritten/` are not. The scatter-add instance uses the hand-written kernel where NumLean has
  none.
* **Launches of kernel text** (`NumLeanOpenCL/Unsafe/Launch.lean`): `unsafe`, with no logical model; the caller
  owns the soundness argument. Not audited.
* **Concurrency** of the runtime: `docs/design/runtime.md`, "Tasks and threads"; pinned by
  `Tests/OpenCLTests/Concurrent.lean`.
