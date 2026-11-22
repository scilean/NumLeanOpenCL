# OpenCL backend for NumLean: `CLBuffer K`, device scalars `CL K`, GPU `Tensor (CL K) I` (2026-10-20)

Owner decisions of 2026-10-20 (Tomáš). This note is the brief for every step; read it fully before
touching code, together with NumLean's `NumLean/Interfaces/README.md` and `ai/notes/storage_plan.md`
(in `.lake/packages/NumLean`), whose storage design this backend plugs into.
Never `lake update`, never `lake clean`, never build Mathlib (it is cached). NumLean is a git
dependency pinned to a commit of `github.com/scilean/NumLean` (`lakefile.lean`,
`lake-manifest.json`): never change the pin from a step (bumping it is the owner's decision). If NumLean lacks something, stop with a
decision question that names the missing API, or record it in `NUMLEAN_GAPS.md` when there is a
clean local workaround.

**Precondition.** Run this plan only after NumLean's storage plan (`ai/notes/storage_plan.md`, the
storage switch phase: `ArrayType`, `Buffer K`, `Tensor` on unsized storage, `TensorType` /
`TensorRingOps` / `TensorScatterAddOps` stated on `K^[n]`) is merged into NumLean `master`. The
names in this note follow that plan. Where the merged code differs, the merged code wins: record
the difference under "Settled" in the phase, and adapt the step.

## Goal

`Tensor X I` running on an OpenCL device through NumLean's normal API: `x + y`, `a • x`,
`Axpy.axpy`, `inner`, `matVecMul`, `matMul`, gather/scatter and slicing on `(CL Float32)^[n]`,
with fresh, layout-aware OpenCL kernels for the core operations. A computation such as "sum a
vector, then scale another vector by that sum" is enqueued on the device with **no host
synchronization**.

Out of scope (later plans): a `Device` monad or explicit streams/queues (the prototype's `OpenCLM`
experiments), compiling Lean lambdas to kernels (the prototype's `KernelExpr`: GPU `map`/`zipWith`),
element-wise transcendental math on tensors, multiple devices, zero-copy host-mapped buffers on
unified-memory devices, profiling UI, NanoVDB, memoizing a synced device scalar as a host value
(rule 2; a later optimization once measurements show it matters), host residency of `CLBuffer`
(buffers are device-only, transfers explicit), and **64-bit scalars** (`Float`, `Complex64`:
owner, 2026-10-20, skip for now; keep the kernel sources generic in the scalar so they can be
added later).

## Starting point (prepared by hand, 2026-10-20)

- The prototype (`OpenCLFloat32Array`, `OpenCLFloat32Vector`, `KernelExpr`, NanoVDB, profiler,
  `OpenCLM` streams, old notes) is on branch `archive/prototype`. Look at it for inspiration (the C
  context setup, the external-class finalizer, the error-name table, the queue profiling events),
  not for API: the new design below is different.
- `master` is a skeleton that builds and passes `lake test`:
  - `lean-toolchain` is NumLean's (v4.34.1).
  - `lakefile.lean`: `require NumLean from git` `github.com/scilean/NumLean` at a pinned commit (since 2026-10-21; was the path `../NumLean`); the target `libNumLeanOpenCLNative`
    builds every `c/*.c` (`-O2 -ffp-contract=off`, linked with `-lOpenCL`).
  - `lean_lib NumLeanOpenCL.Runtime` is precompiled with `moreLinkLibs := #[libNumLeanOpenCLNative]`,
    so `#eval` of its externs works under `lake lean`/the editor (checked). Add every module that
    declares externs as such a precompiled `lean_lib`.
  - `@[test_driver] lean_exe tests` (root `Tests.lean`) links `libNumLeanOpenCLNative` and
    NumLean's `libNumLeanNative` (`numLeanNativeLinkArgs`).
  - `c/numleanopencl_runtime.c` + `NumLeanOpenCL/Runtime.lean`: only `OpenCL.deviceNames`. Phase 1
    replaced them (state after Phase 1, 2026-10-21: the runtime core, the program cache with
    kernel sources embedded by the Lake target `openclSources`, `opencl/fill.cl`, and `CLBuffer K`
    with `ofBuffer`, `toBuffer`, `size`, `uninit`, `replicate`, `push`, `pop`, `append`, `extract`
    in `NumLeanOpenCL/Data/CLBuffer/`; test modules in `Tests/OpenCLTests/`; see "Phase 1 closing
    summary"). State after Phase 2 (2026-10-23): the device scalars `CLFloat32`/`CLComplex32` with
    `OpenCLType`, `CL`, the scalar kernel `opencl/scalar.cl`, NumLean's scalar classes on both and
    `replicate` from a scalar, in `NumLeanOpenCL/Data/Scalar/` (see "Phase 2 closing summary").
    State after Phase 3 (2026-10-23): GPU tensors `(CL K)^[I]` build, index and transfer:
    `ArrayType (CLBuffer K) (CL K)`, the class `CLScalar`, `Tensor.ofHost`/`toHost` and
    `OpenCLType (Tensor X I) (Tensor XCL I)` in `NumLeanOpenCL/Data/Tensor/` (see "Phase 3 closing
    summary"). State after Phase 4 (2026-10-23): the data-movement kernels `opencl/layout.cl`
    (`copy_layout`, `swap_layout`, `gather_blocks`), `CLBuffer.copySlice`/`copySliceSelf`/`swapSliceSelf`/
    `copyGather` and `instTensorTypeCLBuffer`, so slicing, `set`, `fill` and `gather` on `(CL K)^[I]`
    run as kernels (see "Phase 4 closing summary"). State after Phase 5 (2026-10-23): the nine
    `TensorRingOps` operations and `tensorScatterAdd` run as kernels on `(CL K)^[I]` for `Float32` and
    `Complex32` (`opencl/ring.cl`, `reduce.cl`, `gemv.cl`, `gemm.cl`, `scatter.cl`;
    `NumLeanOpenCL/Data/Ring/`, `NumLeanOpenCL/Spec/`), selected by `instTensorRingOpsCLBuffer` and
    `instTensorScatterAddOpsCLBuffer`, so the tensor algebra (`+`, `•`, `Axpy.axpy`, ...) is one launch per
    call (see "Phase 5 closing summary"). `ofFn` and `View.extract` are still per-element paths.
    State after Phase 6 (2026-10-23): the backend is finished and documented: end-to-end tests of the vector
    algebra, matrices, gather, scatter-add and slices through NumLean's normal API (groups `EndToEnd`,
    `EndToEndMatrix`), the executables `powerIteration` and `openclBenchmark`, opt-in queue profiling
    (`enableProfiling`, `takeKernelTimes`), `programSource` with the run-time `Audit` group, `README.md` and
    `NUMLEAN_GAPS.md` (see "Phase 6 closing summary").
    PR #2 review round 1 (2026-10-23): readable `CL K` types and max/softmax-family reductions as kernels
    (see "Review of PR #2").
  - `lake-manifest.json` lists NumLean's packages (inherited). `.lake/packages` is a hard-linked
    copy of NumLean's, so Mathlib is prebuilt.
- Modules use the module system (`module`, `public import`, `public section`) like NumLean.
- Local device: Intel Iris Xe (OpenCL 3.0 NEO). fp32 with denormals, INF/NaN, round to nearest;
  **no fp64**. Division and sqrt are not correctly rounded (`CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT`
  unsupported). Unified host memory. Max work-group size 512, 64 KB local memory.

## Design rules (fixed)

1. **`CLBuffer K` is a device buffer whose logical model is NumLean's `Buffer K`.** The type is
   `structure CLBuffer (K : Type) [ByteRepr K n] [NeZero n] where private ofModel :: private model : Buffer K`.
   Logically it is the host buffer. At run time it is an external object (a `cl_mem`, its byte
   size and element count) created and consumed only by `@[extern]` functions. This relies on
   Lean representing a single-field structure as its field (no box), so that the value passed
   around is the external object. Rules that keep this sound:
   - `model`/`ofModel` are private and appear only in logical bodies and proofs, never in code
     that runs. Every function on `CLBuffer` that runs is `@[extern]`, or `@[implemented_by]` an
     `unsafe` function that calls only externs.
   - Every extern also accepts a host `ByteArray` in place of the external object, and treats it
     as a host-resident buffer that it uploads. This makes a leaked logical path slow but not a
     crash.
   - `attribute [extern] S.mk/S.data` is **not** used: code generation ignores it (NumLean storage
     probe, 2026-10-19).
   Phase 1 verifies the representation from the generated C before anything is built on it.
2. **Device scalars are one-element buffers. `CL K` is a type-level gadget.** `class OpenCLType
   (K : Type) (KCL : outParam Type)` gives the device type, with `toDevice : K → KCL` and
   `toHost : KCL → K`, and laws that they are inverse. `abbrev CL (K : Type) [OpenCLType K KCL] := KCL`,
   so `CL Float32` reduces to `CLFloat32` and instance search sees `CLFloat32`. The device scalars
   are `CLFloat32` and `CLComplex32` (64-bit scalars are out of scope), each a structure
   `{ buf : CLBuffer K, size_buf : buf.size = 1 }`. That is again a single relevant field, so at
   run time it is the buffer object. **Superseded (owner, 2026-10-22): the representation is
   `structure CLFloat32 where private ofModel :: private model : Float32; private tag : Unit`; see
   "Settled in Phase 2".** `OpenCLType (Tensor X I) (Tensor (CL X) I)` makes
   `CL (Float32^[n])` the GPU tensor.
   **Device scalars are dual (owner, 2026-10-20): a known host value or a pending device result.**
   Logically there is one value (the model); at run time a device scalar is in one of two states:
   - **host**: the value is known on the host. Literals (`OfNat`, `OfScientific`), `toDevice`, and
     every operation whose operands are all host give a host scalar. Preferred representation: the
     host `ByteArray` of one element that rule 1 already makes every extern accept in place of the
     external object (no new external class, no upload). If the Phase 1 probe shows that this is
     awkward, use a tagged external object `{host value | cl_mem}` instead and record why.
   - **pending**: the value is the one-element `cl_mem` that a kernel writes. Every kernel result
     (reductions, `x[i]` from a device buffer, a scalar op with a pending operand) is pending.
   Dispatch, in the C runtime (one helper per op family, not per call site):
   - Arithmetic: all operands host → compute on the host in C (compiled with `-ffp-contract=off`,
     as the native library is) and return a host scalar: no kernel, no sync. Otherwise enqueue the
     scalar kernel and return a pending scalar.
   - Observing (`toHost`, `decide` on a comparison, `toString`, `Repr`): host → no sync; pending →
     one blocking read, counted.
   - A scalar argument of a tensor kernel (`alpha`, `beta`): host → passed by value as a kernel
     argument (no upload); pending → read from device memory by the kernel. Every such kernel takes
     `(T alpha_val, __global const T* alpha_buf, int alpha_on_device)`; the branch is uniform over
     the work items. One C helper sets the three arguments from a device scalar. So a reduction
     followed by `scal` with its result never goes through the host, and `scal 2 x` uploads nothing.
   **Determinism:** the state is a function of the data flow only. A pending scalar never becomes
   host: no memoization after a sync, and the runtime never polls event status. The same program
   therefore always takes the same host/device path, and rule 5 holds even where host and device
   rounding differ (division, sqrt). Observing a pending scalar twice syncs twice.
3. **The storage of a GPU tensor is chosen by its element type.** `HasDefaultFlatRepr (CL K)
   (CLBuffer K)` and `ArrayType (CLBuffer K) (CL K)`: element access `x[i]` returns a device
   scalar by a device-side copy (no sync). No NumLean change is needed.
4. **Execution model: pure functions, one in-order queue, lazy init.** One process-wide context
   and in-order command queue. It is initialized on first use (`pthread_once`). The device is
   chosen by the env var `NUMLEAN_OPENCL_DEVICE` (index or a name substring), defaulting to the
   first GPU and then to the first CPU. Externs enqueue work and return at once. With one in-order
   queue, data dependencies need no events. Only a function that returns host data (`toHost`,
   `toBuffer`, `decide` on a device comparison, `toString`) of a buffer or a *pending* device
   scalar waits, with a blocking read; on host scalars these never sync (rule 2). Freeing a
   buffer (`clReleaseMemObject` in the finalizer) is safe with pending commands. In-place reuse:
   when the argument is `lean_is_exclusive`, write into its `cl_mem`, otherwise allocate. A
   pure-API error (out of device memory, kernel build failure) panics with the OpenCL error name.
   `OpenCL.init : IO Unit` and `OpenCL.deviceInfo : IO String` report setup errors early as IO
   errors.
5. **Kernels are deterministic. Rounding need not match the host, but it must match the logical
   body.** A kernel's result is a function of its inputs and the device only: it does not depend
   on scheduling, work-group size or timing. No floating-point atomics. Kernels compile with
   `#pragma OPENCL FP_CONTRACT OFF`, without `-cl-fast-relaxed-math`/`-cl-mad-enable`, and with
   `-cl-fp32-correctly-rounded-divide-sqrt` when the device supports it.
   The logical body of every GPU operation is a Lean definition that the kernel computes in
   exactly that order of operations:
   - Element-wise ops and GEMM/GEMV-style accumulation in index order reuse NumLean's generic
     definitions where their order is GPU-friendly.
   - Reductions (`tensorSum`, `tensorDot`, row dots) get a **fixed reduction tree** defined in Lean
     (e.g. `OpenCL.Spec.treeSum`). It may reassociate and permute freely, but its constants (lanes,
     chunk size) are literals in the logic. They are never queried from the device: a device with
     smaller work-groups emulates the lanes by loops in the same order.
   For `+ - *` on fp32 this should make GPU results equal bit for bit to the host evaluation of
   the logical body. That is a **goal, not a hard requirement** (owner, 2026-10-20): OpenCL drivers
   differ and are buggy from machine to machine. **Hard** requirements are determinism (repeated
   runs give identical bits) and agreement with the host evaluation within a documented tolerance.
   The bitwise comparison is still run and reported (number of mismatching elements, max ulp
   distance). A mismatch is investigated briefly: if it is our kernel's order of operations, fix
   it; if it is the driver, record it in this note and move on. Division, sqrt and transcendentals
   may differ from the host by ulps. That is documented, like libm on the host. NumLean proves
   nothing about float arithmetic, and neither does this package.
   **Float-semantics limitation (owner, 2026-10-22): the device is assumed to compute exactly as
   the host; see "Settled in Phase 2", (f).**
6. **Kernel sources are embedded and generic in the scalar.** `.cl` sources live in `opencl/` and
   are embedded into the C library at build time (a generated header of string literals; never
   read from a path at run time). One source per kernel family is compiled per scalar type with
   `-D` macros (`T`, `IS_COMPLEX`, the real type). Programs are compiled once per process and
   context and cached. Only 32-bit scalars for now; the `-D` scheme must not rule out adding
   fp64 (`cl_khr_fp64`) later.
7. **Data movement is byte-generic.** `TensorType` kernels (`copySlice`, `copySliceSelf`,
   `swapSliceSelf`, `copyGather`) move elements of any `ByteRepr K n` size (n = 1, 2, 4, 8, 16 or a
   general byte loop). Arithmetic kernels exist for `Float32` and `Complex32`.
8. **Layouts are honoured on the device.** Kernels take NumLean `Layout` data (offset, per-dimension
   sizes and strides from `loopShape`/`loopStrides`) as kernel arguments, up to a fixed maximal rank
   after merging contiguous dimensions. Higher rank: loop over the outer dimensions on the host,
   which is still asynchronous. No layout falls back to per-element device access.
9. **No per-element host traffic on the algebra paths.** The C runtime keeps counters (kernel
   launches, host syncs, bytes up/down, device-scalar element transfers), exposed as `IO` functions
   `OpenCL.counters`/`OpenCL.resetCounters`. Tests assert exact sync counts. For example,
   `let s := tensorSum x; tensorScal s y` followed by nothing is 0 syncs, and reading the result
   back is 1. Generic NumLean fallbacks on `CLBuffer` (the low-priority `ArrayType` instances doing
   per-element `get`/`set`) are correct but must never be selected on the algebra paths: test it
   with the counters and with `#synth` checks that resolve to the OpenCL instances.
10. **No axioms, no `sorry`.** Laws of the OpenCL instances are proved from the logical bodies.
    These are defined through `model`/`Buffer`/NumLean's generic definitions, so most laws are
    NumLean's laws transported. Lean code follows NumLean's conventions (`XOps` without laws,
    `Lawful*` with laws; no lawful float arithmetic instances).

## Phase 1: Runtime core, the representation, `CLBuffer K` [done]

- C runtime (`c/`): context and queue with lazy init and device selection (rule 4), the error-name
  table, the program cache with the embedded sources (rule 6), the buffer external class (finalizer
  releases the `cl_mem`), the counters (rule 9), `OpenCL.init`/`OpenCL.deviceInfo`. The
  `opencl/` → C embedding is a Lake target or a committed script plus its committed output.
  Pick whichever builds reliably from a clean checkout and record the choice. **Done:** Lake target
  `openclSources`, nothing committed.
- **Representation probe first** (rule 1). In a scratch file: a single-field structure over
  `Buffer K` with extern constructors. Compile with `lake env lean -c` and read the C. Check that
  the structure is passed as the bare object, that a projection compiles to the identity and that
  the extern receives the external object unchanged. Also check what `Inhabited`/`default` and
  `match` on the structure compile to, and that `CLFloat32 := { buf : CLBuffer Float32, size_buf }`
  is the bare object too. Check that an extern can tell a host `ByteArray` from the external
  object (the dual scalar of rule 2) and that a `ByteArray` returned by an extern for a host scalar
  flows through Lean code unchanged. If any of this fails, **stop for a decision**. Do not work around it with
  `unsafeCast` or `opaque` types without laws.
- `NumLeanOpenCL/Data/CLBuffer/` (names may be adjusted): `CLBuffer K` for every `ByteRepr K n`
  with `NeZero n`, and the operations:
  - `ofBuffer`: upload (`clCreateBuffer` with `CL_MEM_COPY_HOST_PTR`, see "Settled"; no blocking write).
  - `toBuffer`: download, blocking, counts one sync.
  - `size` from the external object's metadata, no sync.
  - `replicate` on the device: a fill kernel from a host value, and from a device scalar once
    Phase 2 exists.
  - `append` and `extract` (`clEnqueueCopyBuffer`), `push` and `pop`.
  - `uninit`, for kernels that write every element.
  Each has a logical body through `model`. Laws: `toBuffer_ofBuffer`, `ofBuffer_toBuffer`,
  `size_*`, `toBuffer_*` against the `Buffer` operations.
- Tests (`Tests/OpenCLTests/CLBuffer.lean` and `CLBufferMatrix.lean`, compiled into the test executable): round trips for every scalar
  `ByteRepr` type and a padded product (`Float32 × Int8`). Also: copy-on-write of a shared buffer
  (the original unchanged after an in-place op on an alias), in-place reuse when exclusive (checked
  through a debug counter of allocations), NaN and ±0 preserved, and a host `ByteArray` passed
  where a device buffer is expected (rule 1) giving the right result.

### Settled in Phase 1

#### Representation probe (2026-10-21)

Lean v4.34.1, probe in `/tmp/clprobe/Probe.lean` (outside the repository), compiled with
`lake env lean --stdin -c Probe.c < Probe.lean` (a file outside the root is refused by `-c` on a
path). The probe has `structure CLB (K) {n} [ByteRepr K n] [NeZero n] where private ofModel :: private model : Buffer K`,
`@[extern]` `ofBuffer (b : @& Buffer K)`, `toBuffer (x : @& CLB K)`, `size (x : @& CLB K)`,
`Inhabited`, generic and `Float32` projections/matches/constructors, `CLF`, a chain of externs and an
extern returning a host `ByteArray`. **All checks hold; no decision needed.**

1. **Structure = bare object.** Projection `x.model`, `match x with | ⟨b⟩ => b` and the constructor
   `⟨b⟩` each compile to (generic and `Float32` versions alike)
   ```c
   lean_inc(v_x_46_);
   return v_x_46_;
   ```
2. **`CLF`** (`buf : CLB Float32`, `size_buf : buf.size = 1`): the projection `clfBuf` and the
   constructor `clfMk` (proof argument erased) are also `lean_inc; return`. A device scalar is the
   bare buffer object.
3. **Extern C signature.** `K` and `NeZero` are erased. An extern with a `CLB K` argument is called
   `f(n, inst, x)`:
   ```c
   lean_object* cl_of_buffer(lean_object* n, lean_object* inst, lean_object* b);
   lean_object* cl_size(lean_object* n, lean_object* inst, lean_object* x);
   ```
   `n` is a boxed `Nat` (the element byte size, a scalar `lean_box`), `inst` is the `ByteRepr`
   instance object (a constructor object; for a closed type a static persistent object). With the
   default convention (`n`, `inst` are implicit/instance arguments, not `@&`) both are **owned**:
   the generated `_boxed` wrapper does `lean_dec` only of the `@&` argument, so the C function must
   consume `n` and `inst` itself (`lean_dec(n); lean_dec(inst)`, a no-op for persistent objects).
   They can be **borrowed**: `{n : @& Nat} [inst : @& ByteRepr K n]` makes the wrapper emit
   `lean_dec(x); lean_dec_ref(inst); lean_dec(n);` after the call, and the C side then does not
   touch them. **Runtime convention: declare `{n : @& Nat} [inst : @& ByteRepr K n]` on every
   extern, so the C side never decs `n`/`inst`; buffer arguments are `@&` unless the extern
   consumes them (in-place ops), owned results are returned.** Wrappers call
   `cl_f(n, inst, x)` in this order; the C side reads the element size from `lean_unbox(n)`.
4. **`default`.** `instance : Inhabited (CLB K) := ⟨⟨default⟩⟩` compiles to a static empty
   `ByteArray`, so `default : CLB K` is a **host** buffer:
   ```c
   v___x_34_ = lean_unsigned_to_nat(0u);
   v___x_35_ = lean_mk_empty_byte_array(v___x_34_);   // cached by lean_obj_once
   ```
   Every extern that takes a `CLB K` must therefore accept a host `ByteArray` (`lean_is_sarray`)
   as well as the external object (this is also how `Buffer K` values are passed without upload).
5. **Chaining and host results.** `CLB.size (CLB.ofBuffer b)` compiles to
   `x = cl_of_buffer(4, inst, b); r = cl_size(4, inst, x); lean_dec(x);` – the result of one extern
   reaches the next unchanged (here `n = 4` and `inst` is a static closed object). An extern
   returning `ByteArray` (host scalar: `cl_host_scalar(float) : ByteArray`) is passed through
   `passThrough` as `return cl_host_scalar(x)` and stored in an `Array` by a plain
   `lean_array_push`, with no coercion or copy.
6. **Telling host from device in C.** A `ByteArray` is `lean_is_sarray(o)`, the buffer object is
   `lean_is_external(o)` (the external class of the buffer); these are the two cases every extern
   dispatches on (rule 2 dual scalars use the same test).

#### Runtime core (2026-10-21)

`c/numleanopencl_runtime.c`, internal header `c/numleanopencl.h` (Lake traces only the `.c` files:
touch the including `.c` files when the header changes), Lean side `NumLeanOpenCL/Runtime.lean`.

- **Init.** One process-wide context, device and in-order queue (no profiling) created on first
  use under `pthread_once`. The result of the first attempt, success or failure, is kept: the
  message is stored (`numleanopencl_init_message`) and never retried. Pure entry points use
  `numleanopencl_rt()`/`numleanopencl_context()`/`numleanopencl_queue()` (NULL on failure) and
  `numleanopencl_panic_init(dflt)`; IO entry points return `numleanopencl_io_error_init()`.
  `OpenCL.init` and `OpenCL.deviceInfo` are IO and report the failure as an `IO.userError`.
- **Device selection**, env var `NUMLEAN_OPENCL_DEVICE`, read at init: unset or empty = the first
  GPU, else the first CPU, else the first device; only decimal digits = an index into
  `OpenCL.deviceNames` (so "0" is always an index); anything else = the first device whose
  `"platform / device"` string contains the value, ignoring case. No match or index out of range
  fails `init` with a message that names the variable and lists the devices. `deviceNames` and
  the selection use the same enumeration (all platforms in order, `CL_DEVICE_TYPE_ALL`).
- **Capabilities** are queried once into `numleanopencl_runtime`: `CL_DEVICE_SINGLE_FP_CONFIG` and
  the flag `fp32_correct_div_sqrt` (`CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT`), max work-group size,
  local memory size, max allocation, `CL_DEVICE_MEM_BASE_ADDR_ALIGN` (bits), the version string
  and its major/minor. The queue is created with `clCreateCommandQueueWithProperties` for
  OpenCL >= 2.0 and with `clCreateCommandQueue` otherwise.
- **Errors.** `numleanopencl_error_name(cl_int)` covers the OpenCL 1.2-3.0 codes and the ICD
  extensions -1000/-1001 (`CL_UNKNOWN_ERROR` otherwise). Pure externs panic through
  `numleanopencl_panic_cl(dflt, "clEnqueue... ", err)` = `lean_panic_fn(dflt, msg)` with
  `"NumLeanOpenCL: <what> failed: <name> (<code>)"`: it prints the message and returns `dflt`, which
  must be a valid value of the result type (consumed by the helper); with `LEAN_ABORT_ON_PANIC` set it
  aborts. `numleanopencl_panic_msg` takes a plain message.
- **Counters (rule 9)**, process-wide `_Atomic uint64_t`, relaxed: `kernelLaunches`, `hostSyncs`,
  `bytesUp`, `bytesDown`, `scalarTransfers`, `allocations`. C helpers
  `numleanopencl_count_kernel_launch/host_sync/bytes_up/bytes_down/scalar_transfer/allocation`.
  Lean: `OpenCL.Counters` (these fields, `Nat`, default 0, `Repr`, `BEq`, `Sub` truncating),
  `OpenCL.counters`, `OpenCL.resetCounters`, `OpenCL.withCounters act` (the difference around an
  action) and the test hook `OpenCL.debugAddCounter idx n`. Counting rules for later steps: `toBuffer`
  and reads of a pending scalar count one `hostSyncs` and `bytesDown`; uploads count `bytesUp`;
  `allocations` counts each new `cl_mem` (the test for in-place reuse).
- **Tests.** The test modules are the library `OpenCLTests` (lakefile; `srcDir := "Tests"`, files `Tests/OpenCLTests/*.lean`, modules `OpenCLTests.*`), not
  `Tests/`: NumLean defines `lean_lib Tests`/`Tests.*`, and `import Tests.X` resolves into the
  NumLean package. `Tests.lean` imports them and calls them from `main`; a failing group gives
  exit code 1. The device selection is fixed per process, so `Tests/OpenCLTests/Runtime.lean` tests it in
  child processes (`tests --init` with the variable set); run `tests` only through `lake exe`/`lake
  test` (they set the library path).

#### Embedded kernel sources, program cache, fill kernel (2026-10-21)

- **Embedding: a Lake target, no committed output.** `target openclSources` in `lakefile.lean`
  reads `opencl/*.cl` (`inputDir`, text hashing) and writes `.lake/build/c/numleanopencl_sources.c`:
  one NUL-terminated `static const char[]` of hex bytes per source (no escaping, no string length
  limit) and the table `numleanopencl_sources[]` (name = file stem, `source`, `size`, a `{0,0,0}`
  end entry) with `numleanopencl_sources_count`. `libNumLeanOpenCLNative` compiles it with the same
  flags as `c/*.c` and links it. Reason: it builds from a clean checkout with no extra tool (no
  script or Python), and nothing generated is committed to go stale. Checked: editing a `.cl` file
  regenerates the file, recompiles it and relinks the library (decoded the generated bytes against
  `opencl/fill.cl` before and after an edit); a change to `c/numleanopencl.h` also recompiles it
  (the header is added to the trace of that object, since the generated file includes it). A new
  `.cl` file is found at the next build, because the target lists the directory.
- **Program cache** (`c/numleanopencl_programs.c`, declared in `c/numleanopencl.h`).
  `numleanopencl_get_program(source, options, err, errlen)` builds once per (source name, caller
  options) and caches the `cl_program` under a global mutex; `numleanopencl_get_kernel(...,
  kernel_name, err, errlen)` caches the `cl_kernel` of that program. Build options are
  `-cl-fp32-correctly-rounded-divide-sqrt ` if `fp32_correct_div_sqrt`, then the caller's options
  (the `-D` macros); never `-cl-fast-relaxed-math`/`-cl-mad-enable`. The key does not name the
  device (one device per process). A failure returns NULL with the message
  "... failed: <error name> (<code>)" plus the build log in `err`; the caller panics
  (`numleanopencl_panic_msg(dflt, err)`) or returns an IO error. Failures are not cached.
  `numleanopencl_launch(kernel, nargs, args, work_dim, global, local)` sets the arguments and
  enqueues under the kernel's own mutex (`clSetKernelArg` is not thread-safe on a shared
  `cl_kernel`) and counts one kernel launch on success; arguments are `{size, ptr}` pairs as for
  `clSetKernelArg`. Every kernel launch of the backend goes through it.
  Debug entry points: `OpenCL.programNames`, `OpenCL.buildProgram name options` (IO error with the
  log), `OpenCL.programBuilds` (cumulative, separate from `Counters`, not reset).
- **`opencl/fill.cl`.** `FP_CONTRACT OFF`, no atomics. `fill(dst, count, value, value_buf,
  on_device)`: work item `i` writes element `i` (`i >= count` returns), so the result is
  independent of the work-group size and the launch uses global size `count` with local size NULL.
  The pattern is `value` or `value_buf[0]` by the uniform flag (rule 2's convention).
  **Element size is the macro `-DELEM_BYTES=n`**, not a kernel argument: the typed stores of 1, 2,
  4, 8 and 16 bytes (`uchar`, `ushort`, `uint`, `ulong`, `uint4`) need a compile-time type, and a
  constant lets the byte loop of other sizes unroll. The price is one program per distinct element
  size, compiled once and cached; sizes other than 1, 2, 4, 8, 16 use a `struct { uchar b[n]; }`
  pattern (a by-value struct argument of exactly `n` bytes) and a byte loop. A missing `ELEM_BYTES` is
  an `#error`. For `value_buf` the buffer is read as `elem_t`, so it must be aligned to the type (a
  whole `cl_mem` is); with `on_device == 0` the caller passes any buffer or NULL.
  Checked with a scratch C program (outside the repository) over the sizes 1, 2, 3, 4, 8, 12, 16, 32,
  both pattern sources and local sizes NULL/32/64 with a count of 1007: all elements correct. The
  Lean test only builds the programs (the buffer class comes in a later step).
- Tests: `OpenCLTests.Runtime` builds every embedded source with every option set in
  `programOptions` (a new source without an entry fails the test), checks that building the same
  (name, options) three times builds once, and that a missing macro, an empty macro value and an
  unknown source are IO errors that name the problem.

#### `CLBuffer K`: external class, `ofBuffer`, `toBuffer`, `size` (2026-10-21)

`c/numleanopencl_buffer.c` (declarations in `c/numleanopencl.h`), Lean side
`NumLeanOpenCL/Data/CLBuffer/Basic.lean` (aggregator `NumLeanOpenCL/Data/CLBuffer.lean`).

- **External object.** One external class, registered on first use (`pthread_once`). The payload
  is `numleanopencl_buffer { cl_mem mem; size_t elem_bytes; size_t count; size_t capacity; }`
  (capacity in bytes, `count * elem_bytes <= capacity`, room for later `push`/`append`). An empty
  buffer has `mem == NULL`, capacity 0: `clCreateBuffer` rejects size 0, so size-0 operations make
  no OpenCL call and do not initialise OpenCL. The finalizer calls `clReleaseMemObject` when `mem`
  is non-NULL (safe with pending commands) and frees the payload; `foreach` is a no-op (the payload
  holds no Lean objects).
- **Views (rule 1).** `numleanopencl_view_of(n, x, &v)` is the only place that tests
  `lean_is_sarray` / `lean_is_external` (and the class); anything else is an internal panic, and
  an element size different from `n` too. A host `ByteArray` has count = byte size / n (trailing
  bytes are not elements). `numleanopencl_view_device_mem` gives the device memory; for a host view
  it uploads a temporary (counted as one allocation and the bytes up, no sync), released by
  `numleanopencl_view_release` (safe with pending commands). `numleanopencl_alloc` is the
  `clCreateBuffer` that counts allocations; `numleanopencl_buffer_box` makes the object.
- **Uploads use `CL_MEM_COPY_HOST_PTR`**, not `clEnqueueWriteBuffer`: the bytes are copied while
  `clCreateBuffer` runs, outside the queue, so no Lean memory is read after the extern returns and
  there is no blocking write (which in the in-order queue would wait for all earlier commands: a
  hidden sync). A non-blocking write would need a staging copy kept alive until it completes.
- **Counts.** `ofBuffer`: 0 syncs, `size * n` bytes up (trailing bytes not uploaded), 1
  allocation; size 0: nothing (an empty object, no init). `toBuffer`: a blocking
  `clEnqueueReadBuffer` into a fresh `ByteArray` of `size * n` bytes, 1 sync and the bytes down;
  **size 0: no sync, no bytes, no OpenCL call**; a host `ByteArray` is returned as it is (no sync,
  no copy). `size`: from the metadata (or byte size / n of a host view), nothing counted, no init.
- **Failures.** `ofBuffer` panics (init failure or `clCreateBuffer` error) and returns `b` itself:
  the host view, which is the same logical value. `toBuffer` panics on a read error and returns a
  zeroed array of the right size.
- **Lean.** `structure CLBuffer (K) {n} [ByteRepr K n] [NeZero n] where private ofModel :: private
  model : Buffer K`. `ofBuffer`, `toBuffer`, `size` are `@[extern]` with the binders
  `{n : @& Nat} [inst : @& ByteRepr K n] [NeZero n]` and `@&` buffer arguments. Laws (`@[simp]`
  except the injectivity ones): `toBuffer_ofBuffer`, `ofBuffer_toBuffer`, `size_ofBuffer`,
  `size_toBuffer`, `toBuffer_injective`, `ofBuffer_injective`, `@[ext] ext`. Under the module
  system the extern bodies are not exposed, so the laws are proved `by rfl` (the term `rfl` on an
  exported `@[simp]` theorem is rejected as "not a definitional equality"). No `Inhabited`
  instance (not needed yet; it would come from an extern such as `CLBuffer.empty`).
- **Lakefile.** `lean_lib NumLeanOpenCL.Data.CLBuffer` (globs `.andSubmodules`, precompiled,
  `moreLinkLibs := #[libNumLeanOpenCLNative]`). Precompiling a module that imports NumLean makes
  Lake build `NumLean:shared` (`libNumLean_NumLean.so`, for `--load-dynlib`), and through it the
  shared libs of every library NumLean imports. Checked: it only **links** (the build log shows
  `Built NumLean:shared (180ms)` and no compile job): all NumLean `.c.o.export` objects and the
  dependency shared libs (`libmathlib_Mathlib.so`, Batteries, Aesop, Qq, ...) already exist in
  `.lake/packages`. `#eval (CLBuffer.ofBuffer b).toBuffer.toArray` and `.size` work under
  `lake lean` on a scratch file outside the repository.
- **Generated C** (`.lake/build/ir/NumLeanOpenCL/Data/CLBuffer/Basic.c`): the module has only the
  `_boxed` wrappers, e.g.
  ```c
  v_res_11_ = numleanopencl_buffer_of_buffer(v_n_7_, v_inst_8_, v_b_10_);
  lean_dec(v_b_10_); lean_dec_ref(v_inst_8_); lean_dec(v_n_7_);
  ```
  and no code for `model`/`ofModel` or the logical bodies. Callers (`.lake/build/ir/OpenCLTests/
  CLBuffer.c`) call `numleanopencl_buffer_of_buffer/to_buffer/size(n, inst, x)` directly.
- **Tests** (`Tests/OpenCLTests/CLBuffer.lean`, module `OpenCLTests.CLBuffer`): `Float32` round
  trips at sizes 0, 1, 1000, also with 3 trailing bytes, compared bitwise through `toArray`; the
  exact counter deltas of `ofBuffer`, `size` and `toBuffer` (twice); and `debugHostView` (the
  test-side extern `numleanopencl_debug_host_view`, which returns its `ByteArray`): `size` and
  `toBuffer` agree with the host buffer and change no counter. The pure calls are made through
  `inside f a` (`a` read back from an `IO.Ref` inside the action), so the compiler cannot evaluate
  them outside `OpenCL.withCounters` or extract them as closed terms.

#### `uninit` and `replicate` (2026-10-21)

`NumLeanOpenCL/Data/CLBuffer/Replicate.lean` (in the precompiled `NumLeanOpenCL.Data.CLBuffer`
lib), C in `c/numleanopencl_buffer.c`, helper `numleanopencl_fill` in `c/numleanopencl.h`.

- `uninit (m : @& Nat) : CLBuffer (Uninitialized n)`: one allocation of `m * n` bytes, not written,
  no kernel; `m = 0` gives an empty buffer object (no `cl_mem`, no OpenCL call).
- `replicateInto (xs : CLBuffer (Uninitialized n)) (pattern : @& Buffer K) (h : pattern.size = 1)
  : CLBuffer K`. **In-place rule:** `xs` is owned; if it is an exclusive buffer object
  (`lean_is_exclusive`) the fill kernel writes into its `cl_mem` and the same object is returned
  (0 allocations); a shared `xs`, or a host `ByteArray` view (rule 1), is released and a new buffer
  allocated (1 allocation), the shared original unchanged. Size 0: no kernel, no allocation. Always
  one launch and no sync. C signature `(n, inst, xs, pattern)`; the proof `h` and the types are
  erased.
- `replicate m x` is `@[implemented_by replicateImpl]`, `replicateInto (uninit m) (Buffer.replicate
  1 x) _`. Generated C (checked): the one-element pattern is built by `Buffer`'s host loop
  (`ofUFn.loop`) and the only calls on `CLBuffer` values are `numleanopencl_buffer_uninit` and
  `numleanopencl_buffer_replicate_into`. Cost: 1 allocation, 1 launch, 0 syncs, 0 bytes up.
- **By-value pattern limit: `NUMLEANOPENCL_MAX_BY_VALUE_BYTES` = 128 bytes.** Up to that, the host
  pattern is a kernel argument (a struct of `ELEM_BYTES` bytes for sizes without a typed path). A
  larger element is uploaded to a temporary buffer (1 allocation, `n` bytes up, released after the
  launch) and read on the device; the kernel's `value` argument is then a one-byte placeholder,
  because a kernel with a larger by-value argument does not build ("Kernel inputs exceed total
  register size" for 1000 bytes on the Intel device). `MAX_BY_VALUE_BYTES` in `opencl/fill.cl` must
  equal it. Verified by a scratch C program for 128, 129, 200, 1000 bytes and both pattern sources
  (the Lean tests have no element larger than 16 bytes; the Runtime test builds programs for 128,
  129 and 1000). Device patterns (`value_buf`) of general sizes are copied byte by byte from where
  they are, with no private copy.
- Laws: `size_uninit`, `size_replicateInto`, `toBuffer_replicateInto`, `size_replicate`,
  `toBuffer_replicate : (replicate m x).toBuffer = Buffer.replicate m x`, all `simp`.
- Tests (`OpenCLTests.CLBuffer`): `replicate` and `replicateInto` for `UInt8`, `UInt16`, `Float32`,
  `Float`, `Float32 × Int8` (8, padded), `Complex64` (16) and `Float32 × Float32 × Float32` (12:
  byte loop), at m = 0, 1, 1000, 1000003 (`replicateInto`: up to 1000), compared with
  `Buffer.replicate` by element bytes; counters `replicate` = 1 allocation + 1 launch (0 at m = 0),
  `uninit` = 1 allocation, exclusive `replicateInto` = 0 allocations (the buffer is taken out of an
  `IO.Ref` with `modifyGet`, so the call owns the only reference), shared and host-view
  `replicateInto` = 1 allocation. The tests construct the NaN with `Float32.ofBits 0x7FC01234`, but
  Lean's `ofBits` already quiets it to `0x7FC00000`: the NaN and -0 checks compare with the host
  bits.

#### `push` and `pop` (2026-10-21)

`NumLeanOpenCL/Data/CLBuffer/PushPop.lean`, C in `c/numleanopencl_buffer.c`
(`numleanopencl_buffer_push_pattern`, `numleanopencl_buffer_pop`, `numleanopencl_write_staged`).

- **Growth policy: capacity `2 * size + 1` elements** when a push has no room (`(size + 1) * n >
  capacity` bytes). From empty, the capacities are 1, 3, 7, 15, …: 1000 pushes allocate 10 times.
  A buffer made by `ofBuffer`, `uninit`, `replicate` or a shared `pop` has capacity = size, so its
  first push allocates. The test predicts the allocation count with the same rule (`predictAllocs`);
  changing the factor makes it fail.
- **`pushPattern`** (`xs` owned): exclusive buffer object with room: staged non-blocking write of the
  `n` bytes at offset `size * n`, the count is bumped in place, the same object is returned: 0
  allocations, `n` bytes up, no launch, no sync. Otherwise (full, shared, empty, host view): 1
  allocation of the grown capacity, a device `clEnqueueCopyBuffer` of the old contents (a host view
  gets a staged write instead, `size * n` bytes up) and the staged element write. The old `cl_mem` is
  released with `xs`, which is safe with pending commands. On failure it panics and returns `xs`.
- **Staged write** (`numleanopencl_write_staged`): the bytes are copied to a malloc'd block,
  `clEnqueueWriteBuffer` with `CL_FALSE`, and the block is freed by an event callback
  (`CL_COMPLETE`), so no blocking write and no hidden sync. A pending block is freed once its
  command completes, so a long run of pushes with no sync holds one small block per push until the
  driver submits and finishes the commands (no `clFlush` is issued). If the callback cannot be set,
  it waits for the event (counted as a host sync) and frees the block.
- **`pop`** (`xs` owned): empty: returned as is; exclusive: the count is decremented, no device
  command, no allocation (the room is reused by a later `push`, which the tests check); shared: a
  new buffer of `size - 1` elements and a device copy, the original intact (a `cl_mem` is never
  shared by two objects), size 1 gives an empty object without allocating; host view: the first
  `size - 1` elements are uploaded (1 allocation, bytes up).
- Laws (`simp`/short): `size_pushPattern`, `toBuffer_pushPattern`, `size_push`, `toBuffer_push`,
  `size_pop`, `toBuffer_pop`. `pushPattern` and `pop` are `@[extern]`, `push` is `@[implemented_by
  pushImpl]` (calls only `pushPattern`).
- Tests (`OpenCLTests.CLBuffer`, for `Float32`, `Float32 × Int8`, `Complex64`, `UInt8`): 1000 pushes
  onto an exclusive buffer starting from 0 and 5 elements (exact allocations, `n * pushes` bytes up,
  no launch, no sync, contents against `Buffer.push`); exclusive `pop`: 0 of everything, push after
  pop 0 allocations; copy-on-write of a shared buffer with spare room (original unchanged, 1
  allocation per shared push/pop); host views; NaN and -0 through push. Exclusivity in the tests: the
  buffer lives in an `IO.Ref` updated by `modify` (take + set), so each call owns the only reference.

#### `append` and `extract` (2026-10-21)

`NumLeanOpenCL/Data/CLBuffer/Copy.lean`, C in `c/numleanopencl_buffer.c`
(`numleanopencl_buffer_append`, `numleanopencl_buffer_extract`). Both are `@[extern]`.

- **`append (xs : CLBuffer K) (ys : @& CLBuffer K)`** (`xs` owned):
  - `ys` empty: returns `xs`; `xs` empty: returns `ys` itself (the object is shared, so it is never
    mutated in place; a later in-place op on the result copies while `ys` lives). No OpenCL call.
  - `xs` an exclusive buffer object, `xs != ys`, and `(|xs| + |ys|) * n <= capacity`: `ys` is copied
    behind `xs` with `clEnqueueCopyBuffer` (a host-view `ys`: a staged write, `|ys| * n` bytes up),
    the count is bumped, the same object is returned: 0 allocations.
  - Otherwise 1 allocation of `max(|xs| + |ys|, 2 * |xs| + 1)` elements (the growth policy of
    `push`: a push is the case `|ys| = 1`), then one copy per operand (host views: staged writes).
    `append xs xs` takes this path because `xs` is shared (and the code also checks the pointers),
    and no copy ever has the same source and destination `cl_mem`, so no copy overlaps.
- **`extract (xs : @& CLBuffer K) (start stop : @& Nat)`**: as `Array.extract` (`stop` clamped,
  empty when `start >= min stop size`; a `Nat` that is not a scalar counts as larger than any size).
  Empty result: an empty object, no OpenCL call. Otherwise 1 allocation of exactly the result and
  one device copy (a host-view source: one allocation that uploads the range), 0 syncs, 0 launches.
  It never returns `xs` itself, also for the full range.
- Laws: `size_append`, `toBuffer_append`, `size_extract`, `toArray_toBuffer_extract` (from
  `Buffer.toArray_ofFn` and `Array.getElem_extract`). The logical body of `extract` is
  `Buffer.ofFn` over `Buffer.get`, because NumLean has no `Buffer.extract`: recorded with a suggested
  API in `NUMLEAN_GAPS.md`.
- Tests (`OpenCLTests.CLBuffer`, for `Float32`, `Float32 × Int8`, `Complex32`, `UInt8`): `append` on
  sizes (0,0), (0,5), (5,0), (1,1), (5,7), (1000,1000), (3,1) with every device/host-view
  combination of operands (result against `Buffer.append`, 0 syncs, 1 allocation and nothing for an
  empty operand, both inputs unchanged), `append xs xs`, in-place `append` into a buffer with spare
  capacity made by `push` (0 allocations, then an overflowing append: 1 allocation, then the
  capacity `2 * 7 + 1` is used in place, also from a host view), a shared buffer with spare room
  (original unchanged); `extract` for sizes 0, 1, 10, 1000 and the edge cases `start >= stop`,
  `stop > size`, `start > size`, `2^70` bounds, from a device buffer and a host view, against
  `Array.extract`. Disabling the in-place condition in C makes the in-place test fail.

#### Phase 1 closing summary (2026-10-21)

**API as built** (namespace `NumLean`, modules `NumLeanOpenCL.Data.CLBuffer.{Basic, Replicate,
PushPop, Copy}`, all precompiled in the lib `NumLeanOpenCL.Data.CLBuffer`; runtime in
`NumLeanOpenCL.Runtime`, namespace `NumLean.OpenCL`):

| name | kind | notes |
|---|---|---|
| `CLBuffer K` (`ofModel`/`model` private) | structure | external object at run time |
| `ofBuffer`, `toBuffer`, `size` | `@[extern]` | `toBuffer_ofBuffer`, `ofBuffer_toBuffer`, `size_*`, injectivity, `ext` |
| `uninit`, `replicateInto` | `@[extern]` | `size_uninit`, `size_replicateInto`, `toBuffer_replicateInto` |
| `replicate` | `@[implemented_by replicateImpl]` | `size_replicate`, `toBuffer_replicate` |
| `pushPattern`, `pop` | `@[extern]` | `size_pushPattern`, `toBuffer_pushPattern`, `size_pop`, `toBuffer_pop` |
| `push` | `@[implemented_by pushImpl]` | `size_push`, `toBuffer_push` |
| `append`, `extract` | `@[extern]` | `size_append`, `toBuffer_append`, `size_extract`, `toArray_toBuffer_extract` |
| `OpenCL.init`, `deviceInfo`, `deviceNames`, `counters`, `resetCounters`, `withCounters`, `programNames`, `buildProgram`, `programBuilds`, `debugAddCounter` | `@[extern]`/IO | runtime core |

No `Inhabited` instance; `default : CLBuffer K` does not exist. Phase 2 `fill` from a device scalar
needs no new kernel (`value_buf`/`on_device` of `opencl/fill.cl`). The external-object layout
(`{cl_mem, elem_bytes, count, capacity}`), views, uploads and failures are in "`CLBuffer K`:
external class" above.

**What each operation counts** (`OpenCL.Counters`; "alloc" = `allocations`, "up" = `bytesUp`; none
of them launches a kernel or syncs except where stated; an empty operand or result makes no
OpenCL call and counts nothing):

| operation | counted |
|---|---|
| `ofBuffer b` | 1 alloc, `size * n` up |
| `toBuffer x` | 1 sync, `size * n` down (nothing for size 0 or a host view) |
| `size x` | nothing |
| `uninit m` | 1 alloc |
| `replicate m x` | 1 alloc, 1 launch (pattern by value, 0 up, up to 128 bytes) |
| `replicateInto xs`, `xs` exclusive | 1 launch (0 alloc); shared or host view: + 1 alloc |
| `push`/`pushPattern`, exclusive with room | `n` up (staged non-blocking write), 0 alloc |
| `push`, no room / shared / host view | 1 alloc (capacity `2 * size + 1`), `n` up (+ `size * n` up for a host view) |
| `pop`, exclusive | nothing; shared: 1 alloc; host view: 1 alloc, `(size - 1) * n` up |
| `append xs ys`, in place | nothing (host-view `ys`: `|ys| * n` up) |
| `append`, otherwise | 1 alloc (capacity `max(total, 2 * |xs| + 1)`); host-view operands: their bytes up |
| `extract` | 1 alloc (exactly the result), one copy; host view: + bytes up |

**Embedding choice:** Lake target `openclSources`, nothing committed (see "Embedded kernel sources").

**Findings worth keeping.**
- `Float32.ofBits`/`toBits` (and `Float`'s) quiet NaNs: a NaN with a payload cannot be built or
  observed as a value (`ofBits 0x7FC01234` reads back as `0x7FC00000`, also at run time). The
  tests therefore check NaN payloads as bytes (`Buffer.unsafeToByteArray` on the downloaded
  buffer; patterns `0x7FC01234`, `0xFFC01234`, signalling NaNs, `0x7FFFFFFF`, `0xFFFFFFFF` for
  `Float32`, the same for `Float`) and the other special values (±0, ±∞, subnormals, the canonical
  NaN) as values. The device operations are byte-generic and never interpret floats, so the
  guarantee is by construction.
- Test modules cannot be under `Tests.*` (NumLean's `Tests` libraries capture the prefix): they are
  `Tests/OpenCLTests/{Runtime, CLBuffer, CLBufferMatrix, Audit}.lean`, modules `OpenCLTests.*`.
- `lake test` takes about 20 s (the 1000003-element `replicate` and the matrix over 13 types).

**Test matrix.** `OpenCLTests.CLBufferMatrix.matrix` runs for `UInt8/16/32/64`, `Int8/16/32/64`,
`Float`, `Float32`, `Complex64`, `Complex32` and `Float32 × Int8` (8 bytes, padded): the round trip
at sizes 0, 1, 1000 with exact counters, `replicate`/`replicateInto` (exclusive, shared, host view),
`push`/`pop` (allocations against the growth policy, copy-on-write, host views), `append`/`extract`
(edge cases, in place, copy-on-write, both sides as host views). Every Phase 1 operation is
also run on a host `ByteArray` in place of the buffer (`debugHostView`, no `unsafeCast`).

**Audit** (`Tests/OpenCLTests/Audit.lean`, a `run_cmd` that fails `lake build tests`): over all
`NumLeanOpenCL.Data.CLBuffer.*` constants, (1) only `propext`, `Classical.choice`, `Quot.sound`
(`collectAxioms`); (2) every non-auxiliary `def` is `@[extern]` or `@[implemented_by]`, and every
`unsafe` def (`replicateImpl`, `pushImpl`) is an `implemented_by` target; (3) no unsafe
implementation mentions `model`/`ofModel`. Checked by mutation: a plain `def` and an unfinished
proof in `Copy.lean` make the build fail. Also by grep: `ofModel`/`model` occur only in `Basic.lean` (the
structure, and the bodies of `ofBuffer`, `toBuffer`, `size`) and in two docstrings; the generated C
of the four modules contains neither. No proof escapes and no heartbeat overrides in the repository (grep).

**Exit criterion: met.** Probe and generated-C findings recorded (above); `lake build` and `lake
test` green without new warnings; the audit finds no runnable `CLBuffer` definition without
`@[extern]`/`@[implemented_by]`.

Exit criterion: the probe result and the generated-C findings are recorded here. `lake build` and
`lake test` are green with no `sorry`/axioms. Every `CLBuffer` function that runs is an extern or
`implemented_by` (reviewer: grep the module for definitions without either).

## Phase 2: Device scalars and the `CL` gadget [done]

- `OpenCLType` and `abbrev CL` (rule 2). Device scalars `CLFloat32` and `CLComplex32` as one-element
  buffers. Instances `OpenCLType Float32 CLFloat32` etc., and
  `OpenCLType (Tensor X I) (Tensor (CL X) I)` (the tensor half lands in Phase 3, once the flat
  repr exists).
- The NumLean scalar operation classes on the device scalars, as far as the tensor algebra needs
  them: at least the classes required by `TensorRingOps`, the `Tensor` algebra instances
  (`Zero`, `One`, `Add`, `SMul`, `Neg`, `Axpy`, `Inner`, `RNorm`, the normed ops) and `RCOps`.
  Read NumLean's `Data/Tensor/Algebra/*.lean` binders to get the exact list, and record it here.
  Every operation follows the dual dispatch of rule 2: all operands host → computed on the host,
  host result; otherwise a scalar kernel (one work item; one program with an op code per scalar
  type is fine), pending result. Every operation that returns host data (`Bool`, `Nat`, decidable
  comparisons, `ToString`, `Repr`) syncs and is counted when an operand is pending, and never
  syncs on host operands. Literals (`OfNat`, `OfScientific`) are host scalars: no upload, so
  literals in loops cost no device traffic.
  - Logical bodies: `toDevice (op (toHost a) (toHost b))`, the same for both paths; the dispatch
    is run-time only (`implemented_by`/extern) and invisible to the logic.
  - Laws: only the data laws NumLean asks of every scalar (none about arithmetic).
- Mixed host/device scalars: `HSMul Float32 (CL Float32) (CL Float32)` and host scalars as kernel
  arguments where a kernel takes `alpha` (both variants: a host value as a kernel argument, and a
  device scalar read from its buffer).
- Tests: scalar ops vs host within a tolerance, with the bitwise comparison for `+ - *` and
  negation reported (rule 5), for all four host/pending operand combinations of every binary op
  (a pending operand made by an explicit device op, e.g. `x[0]` of a device buffer). Counts:
  - a chain of 10 ops on host scalars: 0 kernel launches, 0 syncs, 0 bytes up; `decide (a < tol)`
    on host scalars: 0 syncs;
  - a chain of 10 ops with one pending operand at the start: 10 launches, 0 syncs, and `toHost`
    at the end: 1 sync; observing it twice: 2 syncs (no memoization);
  - `decide (s < tol)` with `s` pending and `tol` a literal: 1 sync;
  - determinism: the same program run twice gives the same bits and the same counters.

Exit criterion: `CL Float32` reduces to `CLFloat32` (`example : CL Float32 = CLFloat32 := rfl` and
an instance found through `CL Float32`). The scalar classes needed by the tensor algebra are listed
here and instantiated. Tests are green.

Status: all items above are done except the tensor half of `OpenCLType`, which stays in Phase 3. As
built (see "Settled in Phase 2"): the representation of (a) replaces the one-element buffer;
logical bodies are the host `Float32`/`Complex32` ops, transcendentals included, under the
float-semantics limitation (f); the only laws are the literal laws of `RCOps`/`ROps`, proved by
`simp` with the `toHost_*` lemmas. The `alpha` convention is covered by host scalars as kernel
arguments (`rsmul`, `nsmul`, `•`, ...) and by `replicate` from a host or a pending scalar; a pending
`alpha` read by a tensor kernel is Phase 5's, with the C helper `numleanopencl_scalar_set_args`.

### Settled in Phase 2

#### (a) Representation (owner, 2026-10-22; supersedes rule 2's `{ buf, size_buf }`)

```lean
structure CLFloat32 where
  private ofModel :: private model : Float32
  private tag : Unit
```

and `CLComplex32` the same around `NumLean.Complex32`. Logically it is the host scalar; `toDevice`
and `toHost` are `ofModel x ()` and `model`. The `tag` field only keeps the structure boxed: a
structure with the single field `Float32` would be an unboxed `float`. At run time it is a
`lean_object*` in one of two states: a host `ByteArray` of the `ByteRepr` bytes (4 or 8 bytes; the
host state) or the one-element `CLBuffer` external object (pending).

Probe (2026-10-22, scratch file outside the repository, module system, `lake env lean --stdin -c`):

1. **The structure is `lean_object*` in every signature**: `l_useBoth(lean_object*)`,
   `l_q(lean_object*)`, `p_to_host(lean_object*)`, `p_to_device(float)` returns `lean_object*`.
2. **Externs.** `@[extern "p_to_device"] def toDevice (x : Float32) : CLFloat32` is
   `lean_object* p_to_device(float);` and `@[extern "p_to_host"] def toHost (x : @& CLFloat32) :
   Float32` is `float p_to_host(lean_object*);` (borrowed: the `_boxed` wrapper does the
   `lean_dec_ref`). `toHost (a) + 1` compiles to
   `v = p_to_host(a); w = lean_float32_add(v, one); p_to_device(...)`.
3. **`Complex32` is a boxed constructor object with a scalar area of 8 bytes.**
   `c.re` is `lean_ctor_get_float32(c, 0)`, `c.im` is `lean_ctor_get_float32(c, 4)`, and
   `⟨a, b⟩` is `o = lean_alloc_ctor(0, 0, 8); lean_ctor_set_float32(o, 0, a);
   lean_ctor_set_float32(o, 4, b);`. So the C side reads and builds a `Complex32` as two floats at
   byte offsets 0 and 4 of the scalar area, no object fields.
4. **Run-time-only queries.** `@[extern "p_is_host"] unsafe opaque isHost (x : @& CLFloat32) :
   Bool` compiles to the plain call `uint8_t p_is_host(lean_object*)`; the implementation behind it
   is `lean_is_sarray`.
5. **Persistent closed terms.** `instance : Inhabited CLFloat32 := ⟨toDevice 0⟩` and the literal
   `toDevice 1` compile to `lean_obj_once(&..._closed__1, &..._once, _init_...)` around
   `p_to_device(lean_float32_once(...))`. Such objects are persistent, never `lean_is_exclusive`,
   so they are never reused in place.
6. **Round trip by eta.** `example (a : CLFloat32) : toDevice (toHost a) = a := rfl` holds (structure
   and unit eta; checked in a module where the definitions are visible, as the scratch file is).

#### (b) Scalar classes the tensor algebra needs (NumLean @ 5c09e15)

- `Interfaces/TensorAlgebra.lean`: `TensorRingOps Ks K` takes `[RingOps K] [Star K]`.
- `Data/Tensor/Algebra/Ops.lean`: `Zero` and `One` on tensors take `[Zero K]` and `[One K]`;
  `Add`, `Sub`, `SMul K`, `Axpy K`/ℕ/ℤ, `Neg` (`(-1 : K) • x`), `AddMonoidOps` and `AddGroupOps` take
  `[RingOps K] [Star K] [TensorRingOps Ks K]`; `RNorm (Tensor X I) R` (`ROps.sqrt (RCOps.re ⟪x, x⟫)`)
  and `NormedAdd{Monoid,Group}Ops R` take `[ROps R] [RCOps R K]`.
- `Data/Tensor/Algebra/VMul.lean`: `Inner`/`dot`, `vecMatMul`, `matVecMul` and `matMul` take
  `[RingOps R] [Star R] [TensorRingOps Rs R]`.
- `Interfaces/RealModel.lean`: `RealModelOps` adds `Axpy R R`.

Hence for `CL Float32 = CLFloat32`: `ROps CLFloat32` with all its parents (`FieldOps`, so
`RingOps`/`GroupOps`/casts/`OfScientific`; `RCOps CLFloat32 CLFloat32`, so `NormedFieldOps`/`RNorm`,
`NormedAlgebraOps`, `Star`, `BEq`), `Axpy CLFloat32 CLFloat32`, `OfNat`, `Inhabited`, `ToString`,
`Repr`, `LT`/`LE` with decidability, and the mixed `SMul Float32 CLFloat32`.
For `CL Complex32 = CLComplex32`: `RCOps CLFloat32 CLComplex32` (so `FieldOps CLComplex32`,
`RNorm CLComplex32 CLFloat32`, `NormedAlgebraOps CLFloat32 CLComplex32`, `Star`, `BEq`),
`ComplexPairOps`, `Axpy CLComplex32 CLComplex32`, `Axpy CLFloat32 CLComplex32`,
`SMul Float32 CLComplex32`, `SMul Complex32 CLComplex32`, the literals, `Inhabited`, `ToString`,
`Repr`.
Not in Phase 2: `ToReal`, the `Lawful*` and `LawfulRounding*` classes, storage (Phase 3), and
scalar `Inner Float32 Complex32`, which the tensor algebra does not use.

#### (c) Dispatch design

Each operation is a `def` whose logical body is the host op on `toHost`, e.g.
`toDevice (toHost a + toHost b)`, and which is `@[implemented_by]` an `unsafe` implementation.
- **All operands host** (run-time query `isHost`): the implementation runs the logical body itself,
  i.e. Lean's compiled host op, which is NumLean's host semantics and emits one operation per C
  statement, so it is not contracted. This refines rule 2's "compute on the host in C": NumLean
  defines the `Complex32` functions in Lean, so a C copy could drift from the logic.
- **Otherwise**: one C helper per op family launches the scalar kernel (`opencl/scalar.cl`, one
  work item, an op code, compiled per scalar type with `-DT`, `-DR`, `-DIS_COMPLEX`) and returns a
  pending one-element buffer. Operands are owned, so an exclusive pending operand can be reused in
  place (rule 4). Every scalar kernel argument uses rule 2's triple
  `(T val, __global const T* buf, int on_device)`, set by one C helper: host gives by value with 0
  bytes up, pending gives the buffer.
- **Ops that return host data** (comparisons, `BEq`, `isNaN`, `floorInt`, `ToString`, `Repr`) are
  plain definitions through `toHost`: one sync per pending operand, none for host operands.
- Literals and casts are `toDevice` of the host value: no upload.
- **Costs.** An op with a pending operand: 1 launch, 1 allocation (0 when an exclusive pending
  operand is reused), 0 syncs, 0 bytes up. `toHost` of a pending scalar: 1 sync, n bytes down, 1
  scalarTransfer, no memoization.

#### (d) Module layout

`NumLeanOpenCL/Data/Scalar/{Basic, Float32, Float32Algebra, Complex32, Complex32Functions,
Complex32Algebra, Replicate}.lean`, aggregator `NumLeanOpenCL/Data/Scalar.lean`, precompiled lib
`NumLeanOpenCL.Data.Scalar`, C `c/numleanopencl_scalar.c`, kernel `opencl/scalar.cl`.

#### (e) Audit rule for the scalar modules

A definition that is neither `@[extern]` nor `@[implemented_by]` must not use `model`, `ofModel`,
`tag` or the structures' `casesOn`/`rec`/match auxiliaries. Instances, and host-data definitions
through `toHost`, are allowed. `unsafe` definitions are `implemented_by` targets or helpers used by
them, and never use those constants. Under the module system extern bodies are not visible to other
modules, so laws there are proved by `simp` with the `toHost_*` lemmas instead of `rfl`.

#### (f) Limitation: device float semantics = host float semantics (owner, 2026-10-22)

The device's float semantics are taken to be the host's. The logical bodies are the host
`Float32`/`Complex32` ops, including `/`, `sqrt` and the transcendentals (`exp`, `log`, `sin`,
`pow`, `cbrt`, `cexp`, `clog`, `carg`, ...), which are evaluated on the device (no sync) with the
host function as logical body; there are no new opaque `devExp`-style functions. The proofs are
sound only relative to the assumption that the OpenCL device computes every float operation exactly
as the host CPU does; hardware deviations are a later plan. No device is refused for lacking
`CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT`, and `-cl-fp32-correctly-rounded-divide-sqrt` is passed only
when the device reports it (the program cache already behaves this way). `FP_CONTRACT OFF` stays,
with no fast-math options. Bitwise host comparisons are printed and never fail, for every op.

#### (g) Step s2 findings: `NumLeanOpenCL/Data/Scalar/Basic.lean` (2026-10-22)

- Done as specified in (a)-(e): `OpenCLType`, `abbrev CL`, `CLFloat32`/`CLComplex32` with the private
  `model`/`tag`, the externs of `c/numleanopencl_scalar.c` (byte-generic helpers
  `numleanopencl_scalar_{host,is_host,read,of_elem}` in `c/numleanopencl.h`), `Inhabited` from the
  `toDevice 0` extern, `OpenCLType` instances (round trips `by rfl`), `ext`/injectivity, `ofElem`
  with `toHost_ofElem`, host-data ops through `toHost`, host-scalar literals. Lake library
  `NumLeanOpenCL.Data.Scalar`, aggregator `NumLeanOpenCL/Data/Scalar.lean`.
- Generated C (`.lake/build/ir/.../Scalar/Basic.c`): `float numleanopencl_float32_to_host(lean_object*)`,
  `lean_object* numleanopencl_float32_to_device(float)`, `ofElem` takes `(lean_object*, lean_object*)`
  (the proof argument is erased), `CLComplex32.toDevice` takes the borrowed `Complex32` object.
- NumLean has no `ToString`/`Repr`/`Inhabited Complex32` and no general `OfNat Complex32 n`
  (`NUMLEAN_GAPS.md`); `OfNat CLComplex32 n` is `toDevice (Nat.cast n)`.
- Audit (`Tests/OpenCLTests/Audit.lean`) now covers `NumLeanOpenCL.Data.Scalar.*` with the rules of
  (e): axioms; a definition that is neither extern nor `implemented_by` uses none of `model`,
  `ofModel`, `tag`, the structure's `casesOn`/`rec`/..., a `match` auxiliary on it or a primitive
  projection of it; `unsafe` definitions are `implemented_by` targets or helpers they use (closure
  over `unsafe` definitions) and mention none of those. `CLBuffer` keeps the strict rule that every
  runnable definition is an extern or `implemented_by`.
- **Mutation check (done, reverted):** adding to `Scalar/Basic.lean` plain definitions
  `def badModel (x : CLFloat32) := x.model`, one using `x.tag`, one with `⟨x, ()⟩` (`ofModel`), one
  with `CLFloat32.casesOn`, one with `match x with | ⟨a, _⟩ => a`, and an `unsafe def` projecting
  `CLComplex32.model` made `lake build tests` fail in `OpenCLTests.Audit`, naming each of the six
  (the first version of the audit missed the four plain ones because it skipped every definition in
  the structure's namespace; fixed by skipping only the model names themselves).
- Tests (`Tests/OpenCLTests/Scalar.lean`): exit-criterion `example`s, host round trips (normal
  values, ±0, ±∞, subnormals, NaN, complex parts) with zero counters, `ofElem` of a device buffer
  (1 allocation; `toHost`: 1 sync, 4 or 8 bytes down, 1 scalar transfer; twice in two actions: 2
  syncs), `ofElem` of a host view (nothing counted), `<`/`≤`/`==`/`toString`/`repr` with 0 syncs on
  host operands and one per pending operand, literals without device traffic.

#### (h) Step s3 findings: scalar kernel and `+ - * /`, negation on `CLFloat32` (2026-10-22)

- `opencl/scalar.cl` (`T`, `R`, `IS_COMPLEX` required; real only so far): `scalar_unop` and
  `scalar_binop`, one work item, operands as the rule-2 triple, all read before `out[0]` is
  written, no `restrict`. Op codes `SCALAR_OP_*` equal `CLFloat32.Op.*`. The real program options
  are `-DT=float -DR=float -DIS_COMPLEX=0` (also built by `Tests/OpenCLTests/Runtime.lean`).
- C: `numleanopencl_scalar_set_args` is the one helper that sets a scalar's three kernel arguments
  (host: bytes by value, `NULL`, 0; pending: zeros, its `cl_mem`, 1); `numleanopencl_scalar_{un,bin}op`
  build the program through the cache, allocate the one-element result (1 allocation), launch with
  global size 1, and release the owned operands. No in-place reuse of an exclusive pending operand
  yet. Lean: `NumLeanOpenCL/Data/Scalar/Float32.lean`, each op `@[implemented_by]` an `unsafe`
  implementation that tests `isHost` and either runs the logical body or calls `devUnop`/`devBinop`.
  The instances point to the `*Impl` functions in the generated C.
- Test results on the Iris Xe (no correctly rounded divide/sqrt): host-host is bit-identical to the
  host op with all counters zero; every pending combination costs 1 launch + 1 allocation, 0 syncs,
  0 bytes up. Over 20 values (±0, subnormals, ±∞, NaN, extremes): `+ - *` and negation are
  bit-identical to the host in all 1200/1200/1200/20 pending results; `/` has 75 of 1200 bitwise
  mismatches, at most 1 ulp (the device result is one ulp smaller in magnitude, e.g. `1 / -3.75`).
  Tolerances that fail a test: NaN iff NaN, 1 ulp for `+ - *`, 3 ulp for `/`, or both of magnitude
  at most the smallest normal. A chain of 10 ops: 0 launches on host scalars; with a pending start 10
  launches, 10 allocations, 0 syncs, 0 bytes up; `toHost` 1 sync each time (2 for two reads);
  `decide (s < 0.5)` on a pending `s` 1 sync; the chain run twice gives the same bits and counters.

#### (i) Step s4: in-place reuse of an exclusive pending operand (2026-10-22)

- **Rule (rule 4 applied to the scalar kernels).** `numleanopencl_scalar_unop/binop` consume their
  operands. If the first operand, else the second, is a buffer object (never a host `ByteArray`)
  of the result's element size with one element and `lean_is_exclusive`, the kernel writes the
  result into that operand's `cl_mem` and that object is returned: 0 allocations. The same `cl_mem`
  is passed as `out` and as that operand's buffer; this is legal because `scalar.cl` reads every
  operand before it writes `out[0]` and has no `restrict`. A shared operand, a host scalar and a
  persistent object (reference count 0) are never written; then the result is a new buffer (1
  allocation). The other operand is released after the enqueue. Lean is unchanged.
- **Counts (tests in `OpenCLTests.ScalarOps`, `inReuse`).** A chain of 10 ops from an exclusive
  pending scalar: 10 launches, 0 allocations; from a shared one: 10 launches, 1 allocation (the
  first op). `-p`: 0 allocations exclusive, 1 shared. `host ∘ excl`, `excl ∘ host`, `excl ∘ excl`
  (first preferred), `shared ∘ excl` and `excl ∘ shared` (the exclusive one reused): 0
  allocations; `shared ∘ shared`, `shared ∘ host`, `host ∘ shared`, and `p + p` (one object used
  twice is shared with itself): 1 allocation. Shared originals read back unchanged, and every
  in-place result equals the non-in-place one bitwise. Note that the test helper `inside` keeps a
  reference in its `IO.Ref`, so an argument passed through it is shared; exclusive operands are
  taken out of a ref with `modifyGet`.
- **Mutation check (done, reverted).** Removing `lean_is_exclusive` from `can_reuse` made the
  ScalarOps group fail on its first pending binary case (0 allocations on a shared operand).

#### (j) Step s5: `replicate` from a device scalar (2026-10-22)

`CLFloat32.replicate (m : @& Nat) (x : @& CLFloat32) : CLBuffer Float32` and `CLComplex32.replicate`
(`NumLeanOpenCL/Data/Scalar/Replicate.lean`) are externs with the logical body
`CLBuffer.replicate m x.toHost`; laws `toBuffer_replicate`, `size_replicate`. One byte-generic C
function `numleanopencl_scalar_replicate(m, x, eb)` allocates `m * eb` bytes and calls
`numleanopencl_fill` once. A host `x` (a `ByteArray`) is the by-value pattern: 0 bytes up. A pending
`x` passes its `cl_mem` as `dev_pattern`: no sync, no upload; the in-order queue orders the fill
after the command that wrote `x`, and `x` is only borrowed. `m = 0`: an empty buffer object and no
OpenCL call. Counters (tested for both types, host and pending patterns, `m ∈ {0, 1, 1000}`): 1
allocation and 1 launch, 0 syncs, 0 bytes up; nothing for `m = 0`.

#### (k) Step s6: the remaining real device ops on `CLFloat32` (2026-10-22)

- Ops, each a dispatching `def` (logical body: the host function on `toHost`; `implemented_by` an
  `unsafe` implementation; kernel op code in `opencl/scalar.cl` = `CLFloat32.Op.*`; simp lemma
  `toHost_<op>`): unary `abs` (`Float32.abs`), `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `sinh`,
  `cosh`, `tanh`, `asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh`, `exp2`, `log2`, `log10`,
  `cbrt` (OpenCL built-ins of the same name), `floor`/`ceil`/`round` (bodies
  `NumLean.Float32.exactFloor/Ceil/Round`; OpenCL `floor`/`ceil`/`round`, halves away from zero),
  `inv` (`x⁻¹ = 1 / x`), `carg` (`RCOps.carg (R := Float32)`: `x < 0 ? 3.1415927f : isnan x ? x : 0`);
  binary `pow`, `atan2` (`y` first), `max`/`min` (`ROps.max`/`ROps.min`: NaN-propagating
  expressions, not `fmax`/`fmin`). All run on the device without a sync (owner, 2026-10-22); `Inv
  CLFloat32` is the instance. Counters are those of `add`.
- **Tolerance table** (documented in `Tests/OpenCLTests/ScalarOps.lean`; failing a test): the
  OpenCL 3.0 full-profile single-precision ulp bound plus 2 (the host `libm` result itself is not
  exact): sqrt 5; exp, exp2, log, log2, log10 5; sin, cos 6; tan 7; sinh, cosh 6; tanh 7; asin,
  acos 6; atan 7; asinh, acosh 6; atanh 7; cbrt 4; inv 5; pow 18; atan2 8; exact ops (`abs`, `floor`,
  `ceil`, `round`, `carg`, `max`, `min`, `neg`) 0, i.e. the same bits. NaN must be NaN on both
  sides, ±∞ must agree (ulp rule), both results of magnitude at most the smallest normal are
  accepted, and a zero against a zero of the other sign is accepted and reported.
- **Observed on the Iris Xe** (45 arguments per unary op: ±0, subnormals, ±∞, NaN, extremes,
  out-of-domain, π multiples, halfway cases of `round`; 17×17 pairs for binary ops; pending results
  only; host-host results are bit-identical, a hard check). Bitwise mismatches / max ulp: sqrt 2/1,
  exp 7/1, log 3/1, sin 9/1, cos 6/1, tan 15/2, sinh 4/1, cosh 4/2, tanh 10/1, asin 3/1, acos 2/1,
  atan 10/1, asinh 5/1, acosh 2/1, atanh 1/1, exp2 11/1, log2 1/1, log10 3/1, inv 2/1, pow
  63 of 867 /2, atan2 336 of 867 /2 (e.g. `atan2 0 (-0)` is `0x40490FDA`, one ulp below the host's
  `π`); no mismatch for abs, cbrt, floor, ceil, carg, max, min; no NaN payload mismatch. No result
  is outside its tolerance. **Sign of zero:** the device returns `+0` for `sin (-0)`, `atan (-0)`
  and `round (-0)` where the host (and the OpenCL specification) gives `-0`; recorded here and
  printed by the tests, not worked around (owner: driver issues are out of scope, bitwise
  mismatches never fail).

#### (l) Step s7: NumLean's scalar classes on `CLFloat32` (2026-10-22)

`NumLeanOpenCL/Data/Scalar/Float32Algebra.lean`, following NumLean's `Float32` instances:
- Instantiated: `NatCast`, `IntCast`, `NNRatCast`, `RatCast` (host scalars: `toDevice` of the host
  cast, no counter), `AddGroupOps` (so `AddMonoidOps`, `Sub`, `Neg`), `GroupOps` (so `MonoidOps`,
  `Div`, `Inv`), `NatPow`/`Pow Int`, `FieldOps` (so `RingOps`, `SemiringOps`), `Star` (identity),
  `RNorm CLFloat32 CLFloat32` (`abs`), `RCOps CLFloat32 CLFloat32` (so `NormedFieldOps`,
  `NormedRingOps`, `NormedAlgebraOps` with `smul := (· * ·)`, `algebraMap := id`), `ROps CLFloat32`,
  `Axpy CLFloat32 CLFloat32` (`a * x + y`: two device ops) and the mixed `SMul Float32 CLFloat32`.
  All found through `CL Float32`. `LT`/`LE` of `ROps.instLT/instLE` are the Basic instances
  (`Iff.rfl`).
- `nsmul`, `zsmul`, `nnqsmul`, `qsmul`, the mixed `•` have the logical body `toDevice (op … (toHost x))`
  and are `implemented_by` `mul (toDevice factor) x`; `npow`, `zpow` are `pow x (toDevice n.toFloat32)`.
  The host factor is a kernel argument by value: a pending `x` costs 1 launch, 0 bytes up, 0 syncs.
- `floorInt`, `cellIndex`, `isNaN`, `isFinite`, `isInf` are host data through `toHost` (1 sync for a
  pending scalar, none for a host one). `RCOps.re`/`make`/`im`, `star` launch nothing.
- Laws: only the literal ones of `RCOps`/`ROps` (default `rfl`), plus `im_add`/`im_sub`
  (`ext; simp; rfl`, using the new `toHost_zero`/`toHost_one`/`toHost_ofNat`/`toHost_ofScientific`
  of `Scalar/Basic.lean`) and simp lemmas `toHost_natCast`…`toHost_hsmul`. No `Lawful*` instances.
- Tests: `Tests/OpenCLTests/ScalarAlgebra.lean` (instance `example`s, casts, factors, `Axpy`, host
  data, class functions). A unary op on a pending operand passed through the test helper `inside`
  may consume it in place, so the tests accept 0 or 1 allocations there.

#### (m) Step s8: `CLComplex32` arithmetic on the device (2026-10-22)

- **Kernels** (`opencl/scalar.cl`, program `-DT=float2 -DR=float -DIS_COMPLEX=1`; `.x` is `re`, `.y`
  is `im`): `scalar_unop` (neg, inv, star), `scalar_binop` (add, sub, mul, div), and the cross-type
  `scalar_c2r` (re, im), `scalar_rr2c` (make), `scalar_r2c` (algebraMap), `scalar_rc2c` (real
  action), `scalar_cpow` (`npowRec`: `acc = 1; n times acc = acc * z`, a `ulong` count and a flag for
  the inverse of `zpow` on `negSucc`). The operations follow NumLean's `Complex32` definitions one
  float operation at a time (`Mul`: `⟨a*c - b*d, a*d + b*c⟩`; `Inv`: `d = a*a + b*b; ⟨a/d, -b/d⟩`;
  `Div`: the inverse, then the product). Op codes `SCALAR_OP_*` = `CLComplex32.Op.*`. The Runtime
  test builds both programs.
- **C.** `numleanopencl_scalar_apply` generalises `numleanopencl_scalar_unop/binop`: any kernel of
  the program, a result element size and operand element sizes of their own, extra by-value
  arguments. The in-place rule reuses an exclusive operand **of the result's element size** only
  (so `rsmul` may reuse its complex operand, `re`/`make`/`algebraMap` never reuse). Externs
  `numleanopencl_c32_{unop,binop,to_real,make,of_real,rsmul,npow,zpow}`; `npow`/`zpow` take the
  exponent borrowed and panic (returning a host zero) when it is not a scalar `Nat`/`Int`.
- **Lean** (`Scalar/Complex32.lean`): dispatching defs `add sub mul div neg inv star make re im
  rsmul algebraMap npow zpow` (logical bodies the host `Complex32` ops on `toHost`; host path when
  every operand is host), instances `Add Sub Mul Div Neg Inv Star`, `@[simp] toHost_*` lemmas.
- **Observed on the Iris Xe** (`Tests/OpenCLTests/ScalarComplex.lean`: 14 complex and 10 real values,
  all host/pending combinations; host-host bit-identical with zero counters; pending 1 launch, at most
  1 allocation, 0 syncs, 0 bytes up). Tolerances (ulp per component): add, sub, neg, star, re, im,
  make, algebraMap, rsmul 0; mul 1; inv 5; npow and nonnegative zpow 1; div and negative zpow
  normwise (each component within `1e-5` of the larger host component). No bitwise mismatch for
  add, sub, mul, neg, star, re, im, make, rsmul, algebraMap; inv 2 of 28 (1 ulp); div 57 of 1176
  (the inverse's division rounds differently and the product amplifies it where components cancel,
  hence the normwise bound); npow/zpow 3 of 154 (1 ulp, all negative exponents).

#### (n) Step s9: the complex elementary functions on the device (2026-10-22)

- **Kernels** (complex program of `opencl/scalar.cl`): static functions `c_abs`, `c_arg`, `c_log`,
  `c_exp`, `c_sqrt`, `c_sin`, `c_cos`, `c_tan`, `c_sinh`, `c_cosh`, `c_tanh`, `c_pow`, one per
  NumLean definition (`NumLean/Data/Scalars/Complex32/Algebra.lean`), branch by branch: the
  `isInf`/`isNaN` cases and the scaled hypot of `abs`, the `isInf y` and `x == 0 && y == 0` cases and
  the `signBit x` split of `sqrt` (`t = sqrt (|x| * 0.5 + abs z * 0.5)`, as the code, not the
  docstring's `(|x| + abs z) / 2`), the `|y| > 10` / `|x| > 10` branches of `tan`/`tanh`
  (`((4 * sx) * cx) * exp (-2 * |y|)`), the zero tests of `pow`. `signBit` is
  `as_uint(x) >> 31 == 1`, `copySign t s` is `signBit s ? -fabs(t) : fabs(t)` (not the built-in
  `copysign`), `Float32.inf` is `INFINITY`, the host `Float32` functions are the OpenCL built-ins of
  the same name (assumption (f)), `FP_CONTRACT OFF`. Op codes: `scalar_unop` exp 7, log 8, sqrt 9,
  sin 10, cos 11, tan 12, sinh 13, cosh 14, tanh 15; `scalar_binop` pow 16; `scalar_c2r` abs 2,
  arg 3. No C change: the existing externs `numleanopencl_c32_{unop,binop,to_real}` take the new op
  codes.
- **Lean** (`NumLeanOpenCL/Data/Scalar/Complex32Functions.lean`): dispatching defs
  `CLComplex32.abs arg : CLComplex32 → CLFloat32`, `log exp sqrt sin cos tan sinh cosh tanh`,
  `pow : CLComplex32 → CLComplex32 → CLComplex32`, logical bodies the host `Complex32` functions on
  `toHost` (e.g. `abs z = CLFloat32.toDevice (Complex32.abs z.toHost)`), `@[simp] toHost_*` lemmas.
  Evaluated on the device without sync; counters as for the other ops (1 launch, at most 1
  allocation; `abs`/`arg` never reuse in place, the result type differs).
- **Tolerances** (`Tests/OpenCLTests/ScalarComplex.lean`, failing the test): special components by
  class (NaN iff NaN, `±∞` with the same sign); finite components within `ulp` ulp of the host part
  or within `rel · max |re| |im|` of the host result: `abs` 6 ulp, `arg` 8 ulp; `log`, `exp`, `sqrt`,
  `sin`, `cos`, `sinh`, `cosh` 16 ulp / `rel = 1e-6`; `tan`, `tanh` 32 ulp / `1e-6`; `pow` 16 ulp /
  `1e-5`. The size-relative bound is needed because a part near zero inherits the absolute error of
  the other: e.g. `(-1) ^ 2 = exp ⟨0, 2 · atan2 0 (-1)⟩`, and the device's `atan2 0 (-1)` is 1 ulp
  below the host's π (see (k)), so the imaginary part `sin (2π')` differs by ~10⁹ of its own ulp.
- **Observed on the Iris Xe** (45 arguments in both states; `pow` on 10 × 9 pairs in all four
  combinations; host-host bit-identical with zero counters, a hard check). Bitwise mismatches (of
  45 real or 90 complex components) / max ulp / max error relative to the result's size: abs 0;
  arg 21 / 2; log 21 / 2 / 1.0 ε; exp 17 / 3 / 1.8 ε; sqrt 12 / 2 / 0.9 ε; sin 21 / 2 / 1.0 ε; cos
  19 / 2 / 1.1 ε; tan 22 / 2 / 1.0 ε; sinh 19 / 2 / 1.0 ε; cosh 20 / 1 / 0.9 ε; tanh 28 / 3 /
  1.5 ε; pow 156 of 540 / (huge only on parts near zero, as above) / 5.2 ε. No result outside its
  tolerance. `abs ⟨3, 4⟩` is exactly 5 on the device too. Some mismatches are only the sign of a
  zero, from the device's `sin (-0) = +0` ((k)): e.g. `exp ⟨0, -0⟩` has imaginary part `+0` on the
  device and `-0` on the host; `sinh`, `cosh`, `tanh` likewise.
- `branchChecks` pins the branch results of the host functions (`abs ⟨3, 4⟩ = 5`, `abs ⟨∞, NaN⟩ = ∞`,
  `abs ⟨NaN, 1⟩` NaN, `sqrt ⟨-4, ±0⟩ = ⟨0, ±2⟩`, `sqrt ⟨x, ±∞⟩ = ⟨∞, ±∞⟩`, `tanh ⟨1000, 0⟩ = ⟨1, 0⟩`,
  `pow 0 0 = 1`, `pow (-0) (-1) = 0`, `arg ⟨-1, ±0⟩ = ±π`). Mutation check, done once and reverted:
  `c_copy_sign` without the sign made the group fail at `sqrt ⟨-4, -0⟩`. A changed `tan` threshold
  (`> 9`) is not detectable at `|y| = 10`: both branches agree there to working precision.

#### (o) Step s10: NumLean's scalar classes on `CLComplex32` (2026-10-22)

`NumLeanOpenCL/Data/Scalar/Complex32Algebra.lean`, following NumLean's `Complex32` instances:
- Instantiated: `NatCast`, `IntCast`, `NNRatCast`, `RatCast` (host scalars; `OfNat`/`OfScientific`/
  `Zero`/`One` are from `Scalar/Basic.lean`), `AddGroupOps`, `GroupOps` (`npow`/`zpow` of s8),
  `FieldOps` (so `RingOps`), `RNorm CLComplex32 CLFloat32` (`abs`), `RCOps CLFloat32 CLComplex32`
  (so `NormedFieldOps`, `NormedAlgebraOps CLFloat32 CLComplex32` with `rsmul` and `algebraMap`),
  `ComplexPairOps`, `Axpy CLComplex32 CLComplex32` (`a * x + y`), `Axpy CLFloat32 CLComplex32`
  (`rsmul a x + y`) and the mixed `SMul Float32 CLComplex32`, `SMul Complex32 CLComplex32`. All are
  found through `CL`.
- `nsmul`/`zsmul`/`hsmul` run as the real `rsmul` with the host factor, `nnqsmul`/`qsmul`/`csmul` as
  the complex `mul` with the host scalar first; logical bodies `toDevice (op … (toHost z))`.
  `le`/`lt` are `leHost`/`ltHost` (NumLean's definitions) through `toHost`: one sync per pending
  operand. `I := toDevice ⟨0, 1⟩`, `machinePrec := toDevice 1.1920929e-7`.
- Laws: the literal ones of `RCOps` and `ComplexPairOps`, proved by `apply CLComplex32.ext`/`CLFloat32.ext`
  and `simp` with the `toHost_*` lemmas and `rfl` lemmas for `Complex32`'s `+ - neg star 0`. No other
  laws, no `Lawful*` instances.
- Tests (`ScalarAlgebra.lean`): instance `example`s and literal laws through `CL`; casts and
  literals 0 counters; nsmul, zsmul, nnqsmul, qsmul, both mixed smuls, npow, zpow and both `Axpy`
  match the host (0 launches on host scalars, one launch per operation with a pending operand, 0
  bytes up, 0 syncs); `le`/`lt` cost one sync (8 bytes down) per pending operand and none on host
  operands.

#### Phase 2 closing summary (2026-10-23)

**API as built** (namespace `NumLean`, modules `NumLeanOpenCL.Data.Scalar.*`, precompiled in the lib
`NumLeanOpenCL.Data.Scalar`; C in `c/numleanopencl_scalar.c`, kernels in `opencl/scalar.cl`):

| module | contents |
|---|---|
| `Scalar/Basic` | `class OpenCLType K KCL`, `abbrev CL`; `structure CLFloat32`/`CLComplex32` (private `ofModel`, `model`, `tag`); externs `toDevice`, `toHost`, `ofElem` (both types); `Inhabited`, `OpenCLType` instances, `ext`, injectivity, `toHost_*`; host-data instances `LT LE Decidable BEq ToString Repr`; literals `OfNat OfScientific Zero One` |
| `Scalar/Float32` | `isHost`, `devUnop`, `devBinop` (externs); dispatching defs (`@[implemented_by *Impl]`) `add sub mul div neg inv abs sqrt exp log sin cos tan sinh cosh tanh asin acos atan asinh acosh atanh exp2 log2 log10 cbrt floor ceil round carg pow atan2 max min`; `Add Sub Mul Div Neg Inv`; `toHost_*` |
| `Scalar/Float32Algebra` | casts, `AddGroupOps GroupOps FieldOps Star RNorm RCOps ROps`, `NatPow`, `Pow Int`, `Axpy`, `SMul Float32` |
| `Scalar/Complex32` | `devUnop devBinop devToReal devMake devOfReal devRsmul devNpow devZpow`; dispatching defs `add sub mul div neg inv star make re im rsmul algebraMap npow zpow`; `Add Sub Mul Div Neg Inv Star` |
| `Scalar/Complex32Functions` | `abs arg log exp sqrt sin cos tan sinh cosh tanh pow` (dispatching) |
| `Scalar/Complex32Algebra` | casts, `AddGroupOps GroupOps FieldOps RNorm RCOps ComplexPairOps`, both `Axpy`, `SMul Float32`, `SMul Complex32` |
| `Scalar/Replicate` | `CLFloat32.replicate`, `CLComplex32.replicate` (externs; `toBuffer_replicate`, `size_replicate`) |

Runtime (the C side): `numleanopencl_scalar_{host,is_host,read,of_elem,set_args,apply,unop,binop,replicate}`;
the kernel `scalar.cl` is built per scalar type (`-DT=float -DR=float -DIS_COMPLEX=0`, `-DT=float2
-DR=float -DIS_COMPLEX=1`).

**What each operation counts** (`OpenCL.Counters`; "alloc" = `allocations`; none of them uploads):

| operation | counted |
|---|---|
| op, all operands host (arithmetic, functions, casts, `npow`, `rsmul`, ...) | nothing: the host op runs |
| op with a pending operand | 1 launch, 1 alloc, 0 syncs |
| the same, with an exclusive pending operand of the result's size (the first, else the second) | 1 launch, 0 alloc: the result overwrites it in place (a shared, host or persistent operand is never written) |
| `abs`, `arg`, `re`, `im` of a complex; `make`, `algebraMap` | 1 launch, 1 alloc (the result's element size differs: never in place) |
| host factor of `nsmul zsmul nnqsmul qsmul •`, `npow`, `zpow` | a kernel argument by value: the cost of the op above |
| `toHost` of a host scalar | nothing |
| `toHost` of a pending scalar | 1 sync, 4 or 8 bytes down, 1 scalar transfer; never memoized |
| `<`, `≤`, `==`, `isNaN`, `isFinite`, `isInf`, `floorInt`, `cellIndex`, `toString`, `repr` | nothing on host operands; one `toHost` per pending operand |
| literals, casts, `toDevice`, `Inhabited` | nothing (host scalars) |
| `ofElem xs i` | device buffer: 1 alloc and one copy, 0 syncs, 0 launches; host view: nothing |
| `replicate m x` | 1 alloc, 1 launch, 0 syncs, 0 bytes up for a host or a pending `x`; nothing for `m = 0` |

**Classes from "Settled in Phase 2", (b), instantiated** (all found through `CL Float32` and `CL
Complex32`; `example`s in `Tests/OpenCLTests/ScalarAlgebra.lean` and `Scalar.lean`):
- `CLFloat32`, `Scalar/Float32Algebra.lean`: `ROps` with its parents `FieldOps` (so `RingOps`,
  `GroupOps`, casts, `OfScientific`), `RCOps CLFloat32 CLFloat32` (so `NormedFieldOps`, `RNorm`,
  `NormedAlgebraOps`), `Star`, `BEq` (`Basic`), `Axpy CLFloat32 CLFloat32`, `OfNat`, `Inhabited`,
  `ToString`, `Repr`, `LT`/`LE` with decidability (`Basic`), `SMul Float32 CLFloat32`.
- `CLComplex32`, `Scalar/Complex32Algebra.lean`: `RCOps CLFloat32 CLComplex32` (so `FieldOps`,
  `RNorm CLComplex32 CLFloat32`, `NormedAlgebraOps CLFloat32 CLComplex32`, `Star`), `BEq` (`Basic`),
  `ComplexPairOps`, `Axpy CLComplex32 CLComplex32`, `Axpy CLFloat32 CLComplex32`, `SMul Float32
  CLComplex32`, `SMul Complex32 CLComplex32`, literals, `Inhabited`, `ToString`, `Repr` (`Basic`).
- Not done, as planned: `ToReal`, `Lawful*`, `LawfulRounding*`, storage (Phase 3), `Inner Float32 Complex32`.

**Tolerances** (the tests fail outside them; the tables are in the test modules, (h), (k), (m), (n)):
real `+ - *` and negation 0 ulp (bit for bit), `/` 3 ulp; the elementary functions the OpenCL 3.0
single-precision ulp bound plus 2 (sqrt, exp*, log* 5; sin, cos, sinh, cosh, asin, acos, asinh, acosh 6;
tan, tanh, atan, atanh 7; cbrt 4; inv 5; pow 18; atan2 8); exact ops (`abs floor ceil round carg max min`)
0. Complex: `add sub neg star re im make rsmul algebraMap` 0; `mul`, `npow` 1; `inv` 5; `div` and negative
`zpow` normwise 1e-5; functions: abs 6, arg 8, log exp sqrt sin cos sinh cosh 16 ulp or 1e-6 of the
result's size, tan tanh 32, pow 16 / 1e-5.

**Bitwise report on the local Intel Iris Xe** (no correctly rounded divide/sqrt; mismatches are printed
and never fail): bit-identical to the host for real `+ - *`, negation, `abs`, `cbrt`, `floor`, `ceil`,
`carg`, `max`, `min`, and complex add, sub, mul, neg, star, re, im, make, rsmul, algebraMap, abs. Differ by
at most 1 ulp: `/` (75 of 1200), sqrt, exp, log, sin, cos, sinh, tanh, asin, acos, atan, asinh, acosh,
atanh, exp2, log2, log10, inv; at most 2 ulp: tan, cosh, pow (63 of 867), atan2 (336 of 867). Complex:
inv 2 of 28 (1 ulp), div 57 of 1176, npow/zpow 3 of 154 (1 ulp); functions at most 3 ulp componentwise
(exp, tanh), pow up to 5.2 ε of the result's size. The device returns `+0` for `sin(-0)`, `atan(-0)` and
`round(-0)`. No result is outside its tolerance.

**Findings worth keeping.**
- A host `ByteArray` is the host state of a scalar and the buffer object the pending one, so
  `toDevice`/literals/host ops never reach OpenCL, and the two states meet only in the C helpers.
- Closed terms in a test: a call whose operands are all closed (`replicate 10 (toDevice 0.75)`) is
  evaluated once by the compiler and the object is persistent, so a second run does not repeat its
  device work and its counters differ. Test inputs come through `inside`.
- `inside` keeps its argument in an `IO.Ref`, so it is shared and never reused in place; exclusive
  operands are taken out of a ref with `modifyGet` (`inReuse`).
- NumLean has no `ToString`/`Repr`/`Inhabited Complex32` and no general `OfNat Complex32 n`
  (`NUMLEAN_GAPS.md`).
- Under the module system, laws of externs are proved by `simp` with the `toHost_*` lemmas, not `rfl`.
- Test counts: `lake test` runs the groups Runtime, CLBuffer, CLBufferMatrix, Scalar, ScalarOps,
  ScalarAlgebra, ScalarComplex, ScalarPhase (and the Audit at build time).

**Determinism and the phase's counts** (`Tests/OpenCLTests/ScalarPhase.lean`): a program mixing host
and pending `CLFloat32`/`CLComplex32` (arithmetic, elementary functions, `make`/`re`/`im`/`rsmul`/`abs`,
`npow`, `replicate` from a pending and a host scalar, comparisons) runs twice; the result bits and the
counter deltas (34 launches, 20 syncs, 0 bytes up, 20 allocations) are identical, a hard check. The
group "counts" asserts: chain of 10 host ops 0 launches/syncs/bytes up; `decide (a < tol)` on a host
scalar 0 syncs; chain of 10 from a pending start 10 launches and 0 syncs; `toHost` 1 sync, twice 2;
`decide (s < tol)` on a pending `s` 1 sync; and calls `ScalarOps.chainCounts`.

**Audit** (`Tests/OpenCLTests/Audit.lean`): over `NumLeanOpenCL.Data.Scalar.*`, only the assumptions
`propext`, `Classical.choice` and `Quot.sound` are used; no definition that is neither `@[extern]` nor
`@[implemented_by]` uses `model`, `ofModel`, `tag`, `casesOn`/`rec`/..., a `match` on the structures or a
projection of them; every `unsafe` def is an `implemented_by` target or its helper. It passes (the build
of `tests` runs it). By grep, `model` and `ofModel` occur in `Scalar/*.lean` only in the structure
declarations and the logical bodies of the externs `toHost`/`toDevice` (`Basic.lean`), and in docstrings;
the proof-escape grep of the scalar modules and tests is empty, and there are no heartbeat overrides.

**Exit criterion: met.** `example : CL Float32 = CLFloat32 := rfl` and `example : CL Complex32 =
CLComplex32 := rfl` are in `Tests/OpenCLTests/Scalar.lean` (section `ExitCriterion`, with
`inferInstance` for `Inhabited`, `OpenCLType`, `LT`, `LE`, `Decidable`, `BEq`, `ToString`, `Repr`,
`OfNat`, `OfScientific`, `Zero`, `One` through `CL Float32`/`CL Complex32`); the class instances through
`CL` (`ROps`, `RCOps`, `ComplexPairOps`, `Axpy`, `SMul`, ...) are in `Tests/OpenCLTests/ScalarAlgebra.lean`.
The scalar classes needed by the tensor algebra are listed above and instantiated; `lake build
NumLeanOpenCL tests` and `lake test` are green without new warnings.

## Phase 3: GPU tensors: `ArrayType`, flat representation, transfers [done]

- `ArrayType (CLBuffer K) (CL K)` (rule 3). `get`/`uget` enqueue a device-side copy of one
  element into a new device scalar, and `set`/`uset` copy a device scalar into the buffer (in place
  when exclusive). `push`, `pop`, `append`, `swap` and `replicate` are device copies and fills.
  `ofFn`/`ofFnBlocks` call `f` per element, since `f` is a Lean function, and copy each device
  scalar. That is correct but slow, and documented as such; `ofHost` is the fast path. All
  `ArrayType` laws are proved from the logical bodies.
- Available from Phase 2: `CLFloat32.ofElem`/`CLComplex32.ofElem` (device-side copy of one element
  into a scalar, 1 allocation, 0 syncs) for `get`/`uget`, `replicate` from a scalar for
  `ArrayType.replicate`, and `toDevice`/`toHost` (host scalars, no upload) for element transfers.
- `HasDefaultFlatRepr (CL K) (CLBuffer K)` and `HasFlatRepr (CL K) (CLBuffer K) 1` (check whether
  NumLean's generic scalar instance already covers it). Settled: `HasFlatRepr … 1` is NumLean's generic
  instance; `HasDefaultFlatRepr` is per type (`CLFloat32`, `CLComplex32`), see (c).
- `Tensor.toHost : (CL X)^[I] → X^[I]` and `Tensor.ofHost` as one bulk transfer each (not through
  per-element `ArrayType` operations). Laws against `toDevice`/`toHost` element-wise. Complete
  `OpenCLType (Tensor X I) (Tensor (CL X) I)`.
- Nested and product elements (`(CL Float32 × CL Float32)^[n]`, `((CL Float32)^[3])^[n]`) go
  through NumLean's generic `HasFlatRepr` instances. Check that they build and round trip. Settled:
  they do, but NumLean @5c09e15 has no `HasDefaultFlatRepr` for products, so the tests declare the
  pair defaults themselves and the gap is in `NUMLEAN_GAPS.md`; products have no `OpenCLType`, see (f).
- Tests: transfers at `n = 0, 1, 4096, 10^6`; `x[i]` returns a device scalar with 0 syncs; `#synth`
  checks of the instances at `(CL Float32)^[n]`.

Exit criterion: GPU tensors build, index and transfer. All laws are proved. Tests are green.

### Settled in Phase 3

#### (a) `CLBuffer.swap`, `CLBuffer.emptyWithCapacity` and the capacity of an empty buffer

Both are byte-generic externs (`NumLeanOpenCL/Data/CLBuffer/Copy.lean`, `PushPop.lean`; C in
`c/numleanopencl_buffer.c`) for `ArrayType.swap` and `ArrayType.emptyWithCapacity`.

- **`swap xs i j`** (`xs` owned, `i`, `j` borrowed). `i = j`: `xs` itself, no OpenCL call. Otherwise
  `xs` is made exclusive first and then the two elements are exchanged by three
  `clEnqueueCopyBuffer` (`tmp ← xs[i]`, `xs[i] ← xs[j]`, `xs[j] ← tmp`) through a one-element
  temporary, which is released right after the enqueue (safe with pending commands). The three
  ranges are distinct elements, so no copy overlaps. Costs, always with 0 syncs, 0 launches:

  | `xs` | allocations | bytes up | notes |
  |---|---|---|---|
  | `i = j` | 0 | 0 | no OpenCL call |
  | exclusive buffer object | 1 (the temporary) | 0 | in place |
  | shared buffer object | 2 (a copy of `size` elements, the temporary) | 0 | the original is intact |
  | host `ByteArray` (rule 1) | 2 (the upload, the temporary) | `size * n` | the view is unchanged |

- **`emptyWithCapacity c`**. `c = 0`: the empty object (no `cl_mem`, 0 allocations, no OpenCL
  call). Otherwise one allocation of `c * n` bytes with count 0, nothing written, no sync. The
  capacity is only a hint: a `c` that is not a scalar, a size overflow, a failed init or a failed
  `clCreateBuffer` give the empty object without capacity, with no panic and no counter moving.
- **In-place rule for the capacity of an empty buffer.** An empty buffer object may have capacity
  (`mem != NULL`, `count = 0`): `emptyWithCapacity` makes one, and an exclusive `pop` down to empty has always left
  one. An *exclusive* such object counts as a buffer with room. `pushPattern` writes into it (the
  existing room test `(count + 1) * n <= capacity`; 0 allocations, `n` bytes up). `append xs ys` with
  `xs` empty and exclusive, `xs != ys` and `|ys| * n <= capacity` copies `ys` into it (a device
  operand: a device copy, 0 allocations, 0 bytes up; a host view: a staged write, `|ys| * n` bytes up)
  instead of returning `ys`. When it does not fit, a shared empty buffer or an empty buffer without
  capacity, `append` keeps the Phase 1 behaviour and returns `ys` (0 allocations), so every Phase 1
  test is unchanged. A push that overflows follows the growth policy `2 * size + 1`:
  `emptyWithCapacity 1000` takes 1000 pushes with no allocation, the 1001st allocates a capacity of
  2001, the 2002nd allocates again (`predictAllocs 0 1000 2002 = 2` in the tests).
- Tests: `swapTest` and `emptyCapTest` (`Tests/OpenCLTests/CLBuffer.lean`), run on 4 element types
  there and on the whole type matrix (`CLBufferMatrix.lean`), with the counters above as exact
  deltas. Note for test writers: two `CLBuffer.ofBuffer b` of the same `b` in one `do` block are
  merged by the compiler (common subexpression), so the "exclusive" one must be made by `inside`.

#### (b) `setElem` and `pushElem`: a device scalar into a buffer

`CLFloat32.setElem xs i x h`, `CLFloat32.pushElem xs x` and the same for `CLComplex32`
(`NumLeanOpenCL/Data/Scalar/Elem.lean`) for `ArrayType.set`, `uset` and `push` of `CLBuffer K`. The C is
byte-generic (`numleanopencl_buffer_set_elem`, `numleanopencl_buffer_push_elem` in
`c/numleanopencl_buffer.c`, declared in `numleanopencl.h`), with thin per-type wrappers in
`c/numleanopencl_scalar.c`. `xs` is owned, `x` borrowed. A device scalar is a host `ByteArray` or a
one-element buffer object, and is placed like a one-element view (`place_elem`): a host scalar is a
staged non-blocking write of `n` bytes; a pending one is a `clEnqueueCopyBuffer` from its `cl_mem`
(0 bytes up, no sync: the in-order queue orders it after the command that wrote the scalar). Neither
function launches a kernel or syncs. `pushPattern` and `pushElem` share one body (`push_view`) whose
element source is a view, so both write into an exclusive buffer with room, including the empty
objects with capacity from `emptyWithCapacity`; `append`'s empty-`xs` shortcut is not used (it would
return the scalar itself and drop the capacity).

| call | allocations | bytes up |
|---|---|---|
| `setElem`, exclusive `xs`, host `x` | 0 | `n` |
| `setElem`, exclusive `xs`, pending `x` | 0 | 0 |
| `setElem`, shared `xs` (original intact) | 1 (a device copy of `size` elements) | as above |
| `setElem`, host-view `xs` | 1 (the upload) | `size * n`, plus `n` for a host `x` |
| `pushElem`, exclusive with room (also an empty buffer with capacity) | 0 | `n` (host `x`), 0 (pending) |
| `pushElem`, exclusive without room | 1, capacity `2 * size + 1` | as above |
| `pushElem`, shared `xs` | 1 (capacity `2 * size + 1`, original intact) | as above |
| `pushElem`, host-view `xs` | 1 | `size * n`, plus `n` for a host `x` |

All with 0 syncs and 0 launches. Tests: `Tests/OpenCLTests/ScalarElem.lean` (both types, every special
value including NaN and -0, host and pending `x`, exclusive, shared and host-view `xs`), exact counter
deltas, contents compared bitwise with `Buffer.set` and `Buffer.push`.

#### (c) `CLScalar`, `ArrayType (CLBuffer K) (CL K)` and `HasDefaultFlatRepr`

Module `NumLeanOpenCL/Data/Tensor/ArrayType.lean` (aggregator `NumLeanOpenCL/Data/Tensor.lean`,
imported by `NumLeanOpenCL.lean`). It declares no externs, so it is in the default `NumLeanOpenCL`
lib and not a precompiled one; the lakefile is unchanged.

- **`class CLScalar (K) {n} [ByteRepr K n] [NeZero n] (KCL : outParam Type) [OpenCLType K KCL]`**
  makes the `ArrayType` instance generic in the scalar type. Its fields are the four operations
  between a buffer and a device scalar that are per scalar type in C (a device scalar is a host
  `ByteArray` or a one-element `CLBuffer K`): `ofElem`, `setElem`, `pushElem`, `replicate`, with
  the laws `ofElem_eq` (`= toDevice (xs.toBuffer.get i _)`), `toBuffer_setElem`,
  `toBuffer_pushElem`, `toBuffer_replicate` (against `Buffer.set`/`push`/`replicate` of `toHost x`).
  `CLScalar Float32 ?KCL` resolves to `CLFloat32` (the instance argument depending on the outParam
  is no obstacle). `@[inline]` instances for `Float32`/`CLFloat32` and `Complex32`/`CLComplex32`
  are the Phase 2 and s2 externs; `ofElem_eq` is proved through `toHost_ofElem` and injectivity,
  since extern bodies are not visible across modules.
- **`CLScalar.ofFn m f`**, logical body `ofBuffer (Buffer.ofFn m (toHost ∘ f))`, is
  `@[implemented_by ofFnImpl]`: `emptyWithCapacity m`, then `pushElem` of `f 0, …, f (m - 1)` in
  order on the threaded (exclusive) buffer. `ofFnImpl` is `@[noinline, specialize]`: not inlined, so
  that `emptyWithCapacity m` never becomes a closed term at a call site with a literal `m` (a
  persistent object is never exclusive, and every push would copy). Costs: 1 allocation (0 for
  `m = 0`), then per element a staged write of `n` bytes (host scalar) or a device copy (pending
  scalar), 0 syncs, 0 launches; tested exactly. Correct but slow (`m` enqueued commands); the
  docstring names `Tensor.ofHost` as the fast path. **`CLScalar.ofFnBlocks m w f g`**, logical body
  `ofFn (m * w) (ArrayType.flatten f g)`, runs `ofFnBlocksImpl`, which evaluates `f i` once per block
  and pushes `g (f i) j`.
- **`instance [OpenCLType K KCL] [CLScalar K KCL] : ArrayType (CLBuffer K) KCL`** (`@[inline]`):
  `toArray xs = xs.toBuffer.toArray.map toDevice` (one sync, specification only), `ofArray a =
  ofBuffer (Buffer.ofArray (a.map toHost))`, `size = CLBuffer.size`, `get = ofElem`, `uget` through
  `i.toNat`, `set = setElem`, `uset` through `i.toNat`, `push = pushElem`, `pop`, `append`, `swap`,
  `emptyWithCapacity` the byte-generic `CLBuffer` externs, `replicate = CLScalar.replicate`, `ofFn`
  and `ofFnBlocks` as above. Every law is proved from the logical bodies (`toBuffer_*`,
  `Buffer.toArray_*`, `Array.map_*`, `toHost_toDevice`/`toDevice_toHost`; `Array.map` over `swap` by
  a local lemma `CLScalar.map_swap`). The `ofFnBlocks` laws are `toArray_size_ofFnBlocks_default`
  and `getElem_toArray_ofFnBlocks_default`, stated as separate theorems
  (`CLScalar.toArray_size_ofFnBlocks`, `CLScalar.getElem_toArray_ofFnBlocks`): the instance body is
  exposed under the module system and cannot unfold the non-exposed `CLScalar.ofFnBlocks`, a theorem
  can. For the transfer laws: `CLScalar.arraySize_eq` (`ArrayType.size xs = xs.size`, `rfl`) and
  `CLScalar.arrayGet_eq` (`ArrayType.get xs i h = toDevice (xs.toBuffer.get i _)`).
- **`HasDefaultFlatRepr CLFloat32 (CLBuffer Float32)`** and the same for `CLComplex32`: per type,
  because the storage is an `outParam` of `HasDefaultFlatRepr` and a generic instance could not
  recover `K` from `KCL`. **`HasFlatRepr (CL K) (CLBuffer K) 1` is NumLean's generic scalar instance**
  (`#synth` gives `HasFlatRepr.instOfNatNat`); no instance is added.
- **Generated C** (scratch `/tmp/clts3/Probe.lean`, outside the repository, `lake env lean --stdin
  -c`): `x[i]` on `(CL Float32)^[n]` compiles to the single call
  `numleanopencl_float32_of_elem(x, i)` (and `numleanopencl_complex32_of_elem` for `CL Complex32`):
  the tensor is the buffer object, the instances are inlined, no `toBuffer`/`toArray` on the path.
  `x.set i v` is the single call `numleanopencl_float32_set_elem(x, i, v)`. `Tensor.ofFn f` is
  `numleanopencl_buffer_empty_with_capacity(4, inst, m)` and a loop whose body per element is
  `lean_apply_1(f, i)` and `numleanopencl_float32_push_elem(xs, x)`; when `f` is known (here
  `fun i => toDevice (k + i)`) the specialization inlines it to `numleanopencl_float32_to_device` and
  the push. No other extern per element.
- **NumLean's generic instances now apply to `CLBuffer`.** With `ArrayType (CLBuffer K) (CL K)` and
  `HasDefaultFlatRepr`, `TensorType (CLBuffer Float32)` resolves to NumLean's generic `instTensorType`
  (default priority) and `TensorRingOps`/`TensorScatterAddOps` on `CLBuffer Float32`/`Complex32`
  to the low-priority `instTensorRingOpsOfArrayType`/`instTensorScatterAddOpsOfArrayType`, so `x + y`
  and `a • x` on `(CL Float32)^[n]` already elaborate. They work element by element through
  `get`/`set`/`ofFn` (one device copy or scalar kernel per element): correct but slow, and not to
  be selected on the algebra paths (rule 9). Phases 4 and 5 replace them by kernel instances.
- NumLean @ 5c09e15 has no `HasDefaultFlatRepr` for products (`(CL Float32 × CL Float32)^[n]` does
  not elaborate yet; only `HasFlatRepr` of `X × Y`): for the step on nested and product elements.
- Tests: `Tests/OpenCLTests/TensorArrayType.lean` (`#synth`/`example` checks through `CL Float32`
  and `CL Complex32`; the smoke run at `n = 0, 1, 2, 1000`: `Tensor.ofFn` of host and of pending
  scalars, `x[i]` pending with 1 allocation and 0 syncs, `set` in place on an exclusive tensor with
  `n` bytes up, all bitwise against the host `Tensor`; `ofFnBlocks` contents). The audit
  (`Tests/OpenCLTests/Audit.lean`) has a non-strict target for `NumLeanOpenCL.Data.Tensor` with the
  structures `CLBuffer`, `CLFloat32`, `CLComplex32`.

#### (d) `ArrayType (CLBuffer K) (CL K)`: the observed counts

`Tests/OpenCLTests/TensorArrayType.lean`, for `CLFloat32` and `CLComplex32`. Every operation is written
once over an arbitrary storage (`gget`, `gset`, `ArrayType.push`, ...) and run on `CLBuffer K` and on
`Buffer K`; contents are compared bitwise (NaN, -0, infinity as host and as pending scalars). Pending
scalars come from `ofElem` of a device buffer. Exclusive storage is taken out of an `IO.Ref`; shared
storage is used again afterwards; a host view is `debugHostView`. All rows have 0 syncs and 0 launches
unless stated; `n` is the element size, `s` the size, `xUp` is `n` for a host scalar and 0 for a pending
one.

| operation | allocations | bytes up | other |
|---|---|---|---|
| `get`/`uget`, device buffer | 1 | 0 | reading the result: 1 sync, `n` down, 1 scalar transfer |
| `get`/`uget`, host view | 0 | 0 | a host scalar: reading it counts nothing |
| `set`/`uset`, exclusive | 0 | `xUp` | in place |
| `set`/`uset`, shared | 1 | `xUp` | the original is unchanged |
| `set`/`uset`, host view | 1 | `s * n + xUp` | |
| `push`, exclusive | by the growth policy `2 * size + 1` | `xUp` per push | |
| `push`, shared / host view | 1 | `xUp` / `s * n + xUp` | |
| `pop`, exclusive / shared / host view | 0 / 1 / 1 | 0 / 0 / `(s - 1) * n` | |
| `append` with an empty operand | 0 | 0 | returns the other operand |
| `append`, both non-empty | 1 | `n` times the length of each host-view operand | |
| `append` of 700 elements into `emptyWithCapacity 1000` | 0 | 0 | in place |
| `swap`, `i = j` / exclusive / shared / host view | 0 / 1 / 2 / 2 | 0 / 0 / 0 / `s * n` | |
| `replicate m x`, host or pending `x` | 1 | 0 | 1 launch (0 and no allocation for `m = 0`) |
| `emptyWithCapacity m` | 1 (0 for `m = 0`) | 0 | |
| `ofArray` of `m` elements | 1 (0 for `m = 0`) | `m * n` | |
| `toArray` | 0 | 0 | 1 sync and `m * n` down (nothing on a host view and for `m = 0`) |
| `size` | 0 | 0 | |
| `ofFn m f`, host scalars | 1 | `m * n` | one staged write per element |
| `ofFn m f`, pending scalars | 1 | 0 | one device copy per element |
| `ofFnBlocks m w f g`, `f i` a device op on a pending scalar | `1 + m` | 0 | `m` launches (one per block, not `m * w`) |
| `ofFnBlocks`, `f i` a host op on host scalars | 1 | `m * w * n` | no launch |
| `Tensor.replicate x`, host or pending `x` | 1 | 0 | 1 launch |
| `x.set i p` with a pending `p` on `(CL K)^[m]`, exclusive | 0 | 0 | |
| `x[i]` on `(CL K)^[m]` | 1 | 0 | 0 syncs, pending (reading it: 1 sync) |

The `ofFnBlocks` row is the check that `f` is evaluated once per block (it was verified to fail with
`m * w` launches). `ofFn` and `ofFnBlocks` are tested up to 1000 elements only, since they enqueue one
command per element (the fast path from host data is `Tensor.ofHost`). The full test run takes about
40 seconds.

#### (e) `Tensor.toHost`, `Tensor.ofHost` and `OpenCLType (Tensor X I) (Tensor XCL I)`

Module `NumLeanOpenCL/Data/Tensor/Transfer.lean` (in the aggregator `Data/Tensor.lean`; no externs).

- **`Tensor.toHost (x : Tensor XCL I) : Tensor X I := ⟨x.data.toBuffer, _⟩`** and
  **`Tensor.ofHost (x : Tensor X I) : Tensor XCL I := ⟨CLBuffer.ofBuffer x.data, _⟩`**, generic in the
  element, with the binders `[ByteRepr K n] [NeZero n] [OpenCLType K KCL] [CLScalar K KCL]`,
  `[HasDefaultFlatRepr X (Buffer K)] [HasFlatRepr X (Buffer K) nX]`,
  `[HasDefaultFlatRepr XCL (CLBuffer K)] [HasFlatRepr XCL (CLBuffer K) nX]`, `[IndexType I nI]`. They
  cover scalar, nested (`(Float32^[3])^[n]`) and, once `HasDefaultFlatRepr` exists for products,
  product elements. `X` (for `toHost`) or `XCL` (for `ofHost`) is not determined by the argument: it
  comes from the expected type or from `(X := …)`/`(XCL := …)`; this is documented on the definitions.
  Both are `@[expose]`, so that the `data` laws are `rfl`.
- **Cost: one transfer each.** `toHost`: 1 sync and the bytes down (nothing for size 0), no per-element
  work; `ofHost`: 1 allocation and the bytes up (nothing for size 0), 0 syncs. The tests assert these
  counters exactly at `n = 0, 1, 4096, 10^6` for `Float32^[n]` and `Complex32^[n]`, and at `n = 0, 1,
  100` for `(Float32^[3])^[n]`.
  Observed (s6, whole-record equality, so every other counter is 0): `ofHost` = 1 allocation and
  `n * eb` bytes up; `toHost` = 1 sync and `n * eb` bytes down; two `toHost` = 2 syncs and twice the
  bytes; all nothing at `n = 0`; 0 launches and 0 scalar transfers throughout. Data include ±0,
  ±∞, subnormals, NaN with payloads. `x[i]` after `ofHost` is 1 allocation, 0 syncs, and its `toHost`
  1 sync; `getElem_toHost`/`getElem_ofHost` are checked at the first, middle and last index.
- **Laws:** `data_toHost`, `data_ofHost` (`rfl`), `toHost_ofHost`, `ofHost_toHost` (simp),
  `getComp_toHost : (toHost x).getComp i j hj = OpenCLType.toHost (x.getComp i j hj)`,
  `getComp_ofHost`, and for scalar elements `getElem_toHost : (toHost x)[i] = OpenCLType.toHost
  x[i]`, `getElem_ofHost : (ofHost x)[i] = OpenCLType.toDevice x[i]` (from `CLScalar.arrayGet_eq`;
  `x[i]` is `getComp x i 0` by `rfl` for the scalar `HasFlatRepr` instance).
- **`instance [OpenCLType X XCL] … : OpenCLType (Tensor X I) (Tensor XCL I)`** with `toDevice :=
  ofHost`, `toHost := toHost`. The hypothesis `OpenCLType X XCL` is only there so that instance
  search can determine `XCL` (an `outParam` of `OpenCLType`, but an input of `HasDefaultFlatRepr
  XCL _`); without it Lean reports "cannot find synthesization order". It is a real, unused
  argument (it has to be written in the signature; a section `variable` is not included). The
  instance therefore also covers nested tensors, recursively, and `CL (Float32^[n]) = (CL
  Float32)^[n]`, `CL (Complex32^[n]) = (CL Complex32)^[n]`, `CL ((Float32^[3])^[n]) = ((CL
  Float32)^[3])^[n]` hold by `rfl` (checked in `Tests/OpenCLTests/TensorTransfer.lean` with the
  `#synth` lines).
- **Generated C** (scratch `/tmp/clts5/Probe.lean`, outside the repository, `lake env lean --stdin
  -c`): `Tensor.toHost x` on `(CL Float32)^[n]` (and on `((CL Float32)^[3])^[n]`) is the single call
  `numleanopencl_buffer_to_buffer(n, inst, x)`, and `Tensor.ofHost` (and `OpenCLType.toDevice` at
  `Complex32^[n]`) the single call `numleanopencl_buffer_of_buffer(n, inst, x)`; nothing else is
  emitted for the transfer.

#### (f) Nested and product elements

`Tests/OpenCLTests/TensorNested.lean`. Both go through NumLean's generic instances with no
instance added to the library: `HasFlatRepr (Tensor X I) Ks (nI * nX)` (`Tensor.instHasFlatReprTensor`,
with `Tensor.instHasDefaultFlatReprTensor`) and `HasFlatRepr (X × Y) Ks (nX + nY)`
(`HasFlatRepr.instProdHAddNat`), over `ArrayType (CLBuffer Float32) (CL Float32)`. `#synth` resolves
`HasFlatRepr ((CL Float32)^[3]) (CLBuffer Float32) _`, `HasFlatRepr (CL Float32 × CL Float32) (CLBuffer
Float32) _` and `OpenCLType ((Float32^[3])^[n]) _` to them. NumLean @5c09e15 has no generic
`HasDefaultFlatRepr (X × Y) Ks`, so the test module declares `HasDefaultFlatRepr (CL Float32 × CL
Float32) (CLBuffer Float32)` and the host `HasDefaultFlatRepr (Float32 × Float32) (Buffer Float32)`
itself, like NumLean's `Tests/Gather.lean`; the gap and a generic instance are in `NUMLEAN_GAPS.md`.
Products have no `OpenCLType`, so `Tensor.ofHost`/`toHost` are called with the types given.

Observed counts (all with 0 syncs and 0 launches unless stated), at `n = 0, 1, 1000`, bitwise against
the host tensor:

| operation | allocations | bytes up | other |
|---|---|---|---|
| `Tensor.ofHost`, rows `((CL Float32)^[3])^[n]` | 1 (0 for `n = 0`) | `12 n` | one `ofBuffer` |
| `Tensor.toHost`, rows | 0 | 0 | 1 sync, `12 n` down (none for `n = 0`) |
| `Tensor.ofHost` / `toHost`, pairs | as above | `8 n` | as above, `8 n` down |
| `x[i]` on rows | 4 | 0 | 1 `emptyWithCapacity 3`, 3 pending scalars from `uget`, copied in by `pushElem`; `toHost` of the row: 1 sync, 12 down, equals the host row |
| `x[i]` on pairs | 2 | 0 | two pending scalars; reading them back: 2 syncs, 8 down, 2 scalar transfers |
| `Tensor.ofFn` of host rows (`ofFnBlocks`) | `1 + 4 n` (0 for `n = 0`) | `12 n` | per block the row is built once (1 allocation, 12 up) and each component is read by `ofElem` (1 allocation) |
| `Tensor.ofFn` of host pairs | not asserted | `8 n` | 0 syncs, 0 launches |
| `x.set i row`, exclusive, rows | not asserted | 0 | `writeBlock`/`uset`: one pending component read from the row per element, written in place; 0 syncs, 0 launches |
| `x.set i pair`, exclusive, pairs | 0 | 8 | host components, in place |

So an index into a nested GPU tensor costs a handful of allocations and copies and no sync, and
`ofFn`/`set` on nested tensors are per-element paths (correct but slow, like every `ArrayType.ofFn`);
`ofHost`/`toHost` are the fast path.

#### Phase 3 closing summary (2026-10-23)

**API as built** (namespace `NumLean`; modules `NumLeanOpenCL.Data.Tensor.*` have no externs, the new
externs are in the CLBuffer and Scalar libraries):

| module | contents |
|---|---|
| `CLBuffer/Copy` (C in `c/numleanopencl_buffer.c`) | extern `CLBuffer.swap` (3 device copies through a one-element temporary; `i = j` is a no-op) |
| `CLBuffer/PushPop` (same C file) | extern `CLBuffer.emptyWithCapacity`; an exclusive empty buffer with capacity is used in place by `push` and `append` |
| `Scalar/Elem` | externs `CLFloat32.setElem`/`pushElem`, `CLComplex32.setElem`/`pushElem` (device scalar into a buffer: host scalar a staged write, pending scalar a `clEnqueueCopyBuffer`); laws `size_*`, `toBuffer_*` |
| `Tensor/ArrayType` | `class CLScalar K KCL` (`ofElem setElem pushElem replicate` + laws), instances for `Float32` and `Complex32`; `CLScalar.ofFn`/`ofFnBlocks` (`implemented_by` a per-element push loop); `instance ArrayType (CLBuffer K) KCL` with all laws; `HasDefaultFlatRepr` for `CLFloat32`/`CLComplex32` (`HasFlatRepr … 1` is NumLean's generic instance) |
| `Tensor/Transfer` | `Tensor.toHost`, `Tensor.ofHost` (one bulk transfer each), laws `data_*`, `toHost_ofHost`, `ofHost_toHost`, `getComp_*`, `getElem_*`; `OpenCLType (Tensor X I) (Tensor XCL I)` (needs `[OpenCLType X XCL]`) |

**What each operation counts** (`OpenCL.Counters`; tests in `TensorArrayType`, `TensorTransfer`,
`TensorNested`, `ScalarElem`, `CLBuffer`):

| operation | counted |
|---|---|
| `Tensor.ofHost` (n elements of `eb` bytes) | 1 alloc, `n*eb` up, 0 syncs, 0 launches (nothing at `n = 0`) |
| `Tensor.toHost` | 1 sync, `n*eb` down, 0 scalar transfers (nothing at `n = 0`); two calls: 2 syncs |
| `x[i]` / `uget` | 1 alloc, 0 syncs (pending scalar; reading it back: 1 sync) |
| `x[i]` on nested rows / pairs | 4 / 2 allocs, 0 syncs |
| `set`/`uset`, exclusive | 0 allocs; `eb` up for a host scalar, 0 for a pending one |
| `set`, shared / host view | 1 alloc (copy; original intact) / 1 alloc plus the upload |
| `push` | in place with room (0 allocs), else growth `2*size+1`; exclusive empty with capacity: 0 allocs |
| `swap` | exclusive 1 alloc (the temporary), 0 syncs, 0 up; shared 2 allocs; host view 2 allocs plus upload |
| `replicate` | 1 alloc, 1 launch, 0 up, host or pending `x` |
| `Tensor.ofFn` | 1 alloc plus one `pushElem` per element (host: `eb` up each; pending: 0 up); `ofFnBlocks`: `m` launches, `1 + m` allocs for pending blocks |

**Generated C** (scratch files, `lake env lean --stdin -c`): `x[i]` is the single call
`numleanopencl_float32_of_elem` (complex32 likewise); `x.set i v` the single `…_set_elem`;
`Tensor.toHost`/`ofHost` the single `numleanopencl_buffer_to_buffer`/`of_buffer`, also for nested
tensors and `OpenCLType.toDevice`. The `ofFn` loop is `empty_with_capacity` once and one `push_elem`
per element; `CLScalar.ofFn` is `@[noinline]` so that `emptyWithCapacity m` does not become a
persistent closed term (never exclusive).

**Findings worth keeping:**
- NumLean's generic `instTensorType` and the low-priority `TensorRingOps`/`TensorScatterAddOps`
  instances already resolve on `CLBuffer`, so `x + y` on `(CL Float32)^[n]` compiles but runs element
  by element until Phases 4 and 5.
- `OpenCLType (Tensor X I) (Tensor XCL I)` needs the extra `[OpenCLType X XCL]` argument, else
  instance search reports "cannot find synthesization order". Products have no `OpenCLType` yet.
- NumLean @5c09e15 has no `HasDefaultFlatRepr (X × Y) Ks`: the tests declare it for the pair of
  `Float32` (see `NUMLEAN_GAPS.md`).
- Under the module system extern bodies are invisible across modules: laws of extern-backed
  operations are proved through `toHost_*` lemmas and injectivity; the `ofFnBlocks` laws are separate
  theorems from NumLean's `*_default` lemmas.
- `ofFn`/`ofFnBlocks`/`set` on nested tensors are per-element paths: correct but slow.

**Exit-criterion check:** GPU tensors build (`#synth` and `rfl` checks at `(CL Float32)^[n]`,
`(CL Complex32)^[n]`, nested), index (`x[i]` is a device scalar with 0 syncs) and transfer (bulk, at
`n = 0, 1, 4096, 10^6`, exact counters, bitwise including NaN payloads, ±0, ±∞, subnormals). All laws
are proved (a grep of the repository finds no unfinished-proof markers, extra postulates, `native`
evaluation or heartbeat overrides; the
audit covers `NumLeanOpenCL.Data.Tensor` with `tensorTarget`). `lake build NumLeanOpenCL tests` and
`lake test` are green without new warnings.

## Phase 4: `TensorType` kernels (data movement) [done]

- OpenCL kernels for `copySlice`, `copySliceSelf`, `swapSliceSelf` and `copyGather`. They are
  byte-generic (rule 7) and layout-aware (rule 8). The `LookupMap` table of `copyGather` lives on
  the host (`USizeArray`): upload it per call (one write, no sync), and record whether caching it
  would matter. `copySliceSelf`/`swapSliceSelf` handle overlapping ranges exactly as NumLean's
  logical definition does. Read the spec's order and reproduce it, using a temporary buffer where
  overlap requires it.
- `instance : TensorType (CLBuffer K)` at default priority. Logical bodies are NumLean's generic
  definitions, so the laws are NumLean's. Since Phase 3, NumLean's generic `instTensorType` (also at
  default priority) already resolves on `CLBuffer`; the kernel instance, declared later at the same
  priority, is tried first, and a `#synth` test must show that it is the one selected (as for
  Phase 5).
- Tests against the host `Buffer` instance, bit for bit (data movement is exact): random layouts
  (offsets, strides, rank 1–4, transposes, broadcasts where allowed), overlapping self copies,
  `n = 0`, element sizes 1, 2, 4, 8, 16 and the 8-byte padded product. Also: slicing, `gather`,
  `View.extract` and `Reshape` on `(CL Float32)^[…]` produce 0 syncs and no per-element transfers
  (counters).

Exit criterion: all four operations run as kernels for every element size, laws proved, tests and
counter checks green.

### Settled in Phase 4

#### (a) The layout copy kernel and `CLBuffer.copySlice` (2026-10-23)

`opencl/layout.cl`, `c/numleanopencl_layout.c` (declarations in `c/numleanopencl.h`), Lean side
`NumLeanOpenCL/Data/CLBuffer/Layout.lean` (in the precompiled `NumLeanOpenCL.Data.CLBuffer` lib, so the
strict audit covers it).

- **Kernel** `copy_layout(src, src_off, dst, dst_off, total, rank, ext, src_str, dst_str)`:
  `FP_CONTRACT OFF`, the `ELEM_BYTES` scheme of `fill.cl` (typed `uchar/ushort/uint/ulong/uint4` for 1,
  2, 4, 8, 16 bytes, a byte loop otherwise, `#error` without the macro). Work item `g < total` splits `g`
  row-major over the `rank ≤ MAX_RANK = 4` extents (last axis fastest; the axes `rank-1 … 1` by `%` and
  `/`, the outermost index is the remainder, so a rank-1 layout does no division) and copies element
  `src_off + Σ idx·src_str` to `dst_off + Σ idx·dst_str`, all in `ulong` (offsets and strides in
  elements). One work item moves one element; global size `total`, local size NULL, so the result does
  not depend on the work-group size. No `restrict` (s2 passes one buffer as both). The typed paths index
  the buffers as `elem_t*`: a whole `cl_mem` is aligned, and element offsets are multiples of the size.
- **Argument passing**: everything by value, nothing uploaded: the offsets and `total` as `ulong`,
  `rank` as `uint`, extents and the two stride vectors as `ulong4` (unused axes: extent 1, stride 0).
- **Normalisation** (`numleanopencl_layout_read`, shared by every layout kernel: a descriptor of up to
  `NUMLEANOPENCL_MAX_LAYOUTS = 2` layouts over one shape). From the Lean `Array USize`s: the element count
  first (a zero extent: `total = 0`, no axes; an overflow is an internal panic); then the extent-1 axes
  are dropped and, outermost first, axis `d+1` is merged into the previous kept axis `d` when **every**
  layout has `str[d] = str[d+1] * ext[d+1]` (merged extent `ext[d]·ext[d+1]`, strides those of `d+1`).
  This keeps the set of (index, offset) pairs and their row-major order. After dropping, every axis has
  extent ≥ 2, so at most 63 axes remain (fixed arrays of 64). Broadcast axes (stride 0) merge only with
  each other. `numleanopencl_layout_in_bounds` checks that each layout's largest element `off +
  Σ (ext-1)·str` is below its buffer's count (no overflow); the extern panics (internal) otherwise. The
  destination is trusted to be injective (the Lean caller has the proof).
- **Host loop** (`numleanopencl_layout_copy`): with more than `MAX_RANK` axes after merging, the outer
  `rank - 4` axes are an odometer on the host and each outer index is one launch of the inner 4 axes with
  the offsets advanced; all launches are asynchronous (no sync). Launch count
  (`numleanopencl_layout_launches`): 0 for `total = 0`, else the product of the outer extents. Measured:
  a rank-5 row-major source against a column-major destination of shape `(3,2,3,2,2)` merges nothing
  and takes 3 launches; rank 6 `(2,3,2,2,3,2)` 6 launches; the same rank-5 shape row-major on both sides
  merges to one axis, 1 launch.
- **Extern** `numleanopencl_buffer_copy_slice(n, inst, src, dst, extents, srcOff, srcStrides, dstOff,
  dstStrides)` (`src` borrowed, `dst` owned; `USize` offsets are `size_t`, the arrays borrowed). Total 0:
  `dst` itself, no OpenCL call (also no init). Otherwise the program is built first, then the
  destination is made writable by the new helper `numleanopencl_buffer_unshare` (in
  `c/numleanopencl_buffer.c`; `swap` and `setElem` now use it too, with unchanged counts): an exclusive
  buffer object other than `src` in place; a shared one (also `src == dst`) a device copy; a host
  `ByteArray` an upload. A host-view `src` is uploaded to a temporary released after the launches.
  Failures panic like the other externs and return `dst` (or its copy).
- **Counts** (exact in `Tests/OpenCLTests/TensorTypeKernels.lean`; `L` launches as above, all 0 syncs):

  | `copySlice` | launches | allocations | bytes up |
  |---|---|---|---|
  | exclusive device `dst`, device `src` | `L` | 0 | 0 |
  | shared `dst` (original intact) | `L` | 1 | 0 |
  | host-view `dst` | `L` | 1 | `m * n` |
  | host-view `src`, exclusive `dst` | `L` | 1 (temporary) | `ns * n` |
  | empty shape, any operands | 0 | 0 | 0 |

- **Lean.** `CLBuffer.copySlice {r} {shape : Shape r} (src) (srcMap : Layout shape h(n)) (dst) (dstMap :
  Layout shape h(m)) (hdst : dstMap.Injective) (hsrc : src.size = n) (hdsize : dst.size = m)` for every
  `ByteRepr K e`, `NeZero e` (the element size is `e` in this module, since `n` is the source size). Its
  logical body is `ofBuffer (Buffer.ofArray (Vector.copySlice ⟨src.toBuffer.toArray, _⟩ srcMap
  ⟨dst.toBuffer.toArray, _⟩ dstMap hdst).toArray)`; it is `@[implemented_by copySliceImpl]`, which builds
  the descriptor as NumLean's `ArrayType.copySliceImpl` does (`loopShape`/`loopStrides` of
  `shape.toVector`, `stride.toVector`, `offset.toScalar` as `USize`; rank 0 is one axis of extent 1,
  stride 0) and calls the `@[extern] unsafe def copySliceRaw` (binders `{e : @& Nat} [_inst : @&
  ByteRepr K e]`, body `dst`; an `unsafe def` because there is no `Inhabited (CLBuffer K)` for an
  `opaque`). Laws `size_copySlice` (`= dst.size`, simp) and `toArray_toBuffer_copySlice` (`=
  (Vector.copySlice …).toArray`), both `simp [copySlice]`.
- **Generated C** (scratch `/tmp/clts4p1/Probe.lean`, outside the repository, `lake env lean --stdin
  -c`): `CLBuffer.copySlice` on `CLBuffer Float32` with a concrete transposed 5×7 layout, and with the
  layouts as arguments, compiles to the descriptor (the extents of a concrete shape are a persistent
  closed term; the strides are `HTuple.toVector`, an `Array.mapMUnsafe` over the rank entries and
  `loopStrides`; the offsets `lean_usize_of_nat`) and then the single call
  `numleanopencl_buffer_copy_slice(4, inst, src, dst, extents, srcOff, srcStrides, dstOff, dstStrides)`.
  No `toBuffer`, no per-element loop, no `lean_apply`: the host work is O(rank) per call.
- **Tests** (`OpenCLTests.TensorTypeKernels`, `Float32` with ±0, ±∞, NaN, a subnormal, and `UInt8`):
  contiguous, strided, rank-2 transposed (column-major source), a strided submatrix (`pair`,
  `linearize`), broadcast sources along either axis (`sndMap`, `fstMap`), rank 0, empty 1-D and 2-D
  shapes, rank 5 merged, rank 5 and rank 6 host loops, each against NumLean's host
  `TensorType.copySlice` on `Buffer K` element by element (bytes) and with the counters of the table for
  all four operand kinds; shared and host-view originals and the source are checked unchanged. The
  `Runtime` test builds `layout` for `ELEM_BYTES` 1, 2, 4, 8, 12, 16. Mutation checks (done, reverted):
  launching only the first outer index fails "rank 5 host loop" (1 launch instead of 3); disabling the
  merge fails "rank 5 merged" (3 launches instead of 1); dropping the outermost source stride in the
  kernel fails "contiguous" on the data.

#### (b) `CLBuffer.copySliceSelf` and `swapSliceSelf`: one parallel pass, no temporary (2026-10-23)

Kernels `copy_layout` (with one `cl_mem` as source and destination) and the new `swap_layout(data, off,
off2, total, rank, ext, str, str2)` in `opencl/layout.cl`, the shared index split `layout_offsets`;
C `numleanopencl_buffer_copy_slice_self` / `numleanopencl_buffer_swap_slice_self` in
`c/numleanopencl_layout.c` (both layouts normalised together by `numleanopencl_layout_read`, the host loop
above `MAX_RANK` as for `copySlice`, a common `layout_launch`); Lean `CLBuffer.copySliceSelf` (`data`,
`srcMap dstMap`, `hdst`, `h : Disjoint srcMap.range dstMap.range`, `hsize`) and `CLBuffer.swapSliceSelf`
(`data`, `map map'`, `hmap`, `hmap'`, `h`, `hsize`), `@[implemented_by]` the unsafe `copySliceSelfImpl` /
`swapSliceSelfImpl`, which call the `@[extern] unsafe def` `copySliceSelfRaw` / `swapSliceSelfRaw`.
Logical bodies `ofBuffer (Buffer.ofArray (Vector.copySliceSelf …).toArray)` and `… Vector.swapSliceSelf …`;
laws `size_copySliceSelf`, `size_swapSliceSelf`, `toArray_toBuffer_copySliceSelf`,
`toArray_toBuffer_swapSliceSelf` (all `simp [def]`).

- **Why no temporary buffer.** NumLean's spec reads only the *original* data:
  `Vector.copySliceSelf data srcMap dstMap hdst h = Layout.map₂ dstMap srcMap data fun _ _ src => src`, and
  `Vector.swapSliceSelf data map map' … = let data' := Layout.map₂ map' map data (fun _ _ y => y);
  Layout.map₂ map map' data' (fun i _ _ => data[map' i])`, whose second step reads `data` (not `data'`) at
  `map' i`. Their simp lemmas `getElem_copySliceSelf` and `getElem_swapSliceSelf` give the result at every
  flat index `j`: for `copySliceSelf`, `data[srcMap (dstMap⁻¹ j)]` if `j ∈ dstMap.rangeNat`, else `data[j]`; for
  `swapSliceSelf`, `data[map' (map⁻¹ j)]` if `j ∈ map.rangeNat`, else `data[map (map'⁻¹ j)]` if
  `j ∈ map'.rangeNat`, else `data[j]`. So an index `i` of the shape writes, and only writes, to the flat
  indices `dstMap i` (copy) or `map i` and `map' i` (swap), and every value written is an original `data`
  value. The hypotheses make these writes collision free and invisible to the reads: `dstMap` injective means
  two work items never write the same element; `Disjoint srcMap.range dstMap.range` means no element
  that one work item reads (`srcMap i'`) is written by any work item (`dstMap i`). For the swap, `map`
  and `map'` are injective with disjoint ranges, so the `2·total` elements `map i`, `map' i` are all
  different: the elements a work item reads and writes are touched by no other work item. A source layout
  may be non-injective (a broadcast): only reads repeat. Hence one pass in any order of the work items,
  each reading its elements from the original data, equals the spec: no element is read after being
  written, and no copy of `data` is needed. `swap_layout` reads both elements before writing either, which
  is what a single work item needs. The result does not depend on the work-group size or the schedule.
- **Ownership** (`data` is owned, no second buffer): an exclusive device buffer is written in place (1
  launch, 0 allocations, 0 syncs, for rank at most 4 after merging); a shared one is copied on the device
  first (`numleanopencl_buffer_unshare`, 1 allocation, the original intact); a host-view `data` is uploaded
  (1 allocation, `m * n` bytes up). An empty shape (a zero extent) makes no OpenCL call and returns `data`.
  Both layouts must stay below the element count (internal panic otherwise); injectivity and disjointness
  are trusted from the Lean proofs.
- **Tests** (`OpenCLTests.TensorTypeKernels`, `runSelfAll` on `Float32` with ±0, ±∞, NaN, a subnormal and
  `UInt8`): interleaved ranges (the even and odd elements of a buffer, `(id.pair (point h(2) c)).linearize`,
  disjoint by `disjoint_range_pair_right`, `disjoint_range_point`, `disjoint_range_linearize`; also columns
  0 and 2 of an 8×3 matrix, stride 3), two blocks, adjacent blocks, rows 0 and 3 of a 4×6 matrix
  (`disjoint_range_pair_left`), an empty shape and a broadcast source row for `copySliceSelf`. Each case
  runs `copySliceSelf`, `swapSliceSelf` and the reversed `copySliceSelf` against the host
  `TensorType.copySliceSelf`/`swapSliceSelf` on `Buffer K`, bit for bit, with exact counters for exclusive,
  shared and host-view `data` (1 launch; plus 1 allocation; plus 1 allocation and `m * n` bytes up; empty:
  all zeros). Mutation check (done, reverted): dropping the second write of `swap_layout` fails
  "Float32 interleaved swap".

#### (c) `CLBuffer.copyGather`: the table is uploaded per call (2026-10-23)

`gather_blocks(src, dst, table, width, total)` in `opencl/layout.cl` (`FP_CONTRACT OFF`, the `ELEM_BYTES`
scheme of `copy_layout`): work item `g < total = m·width` copies element `table[g / width]·width + g %
width` of `src` to `dst[g]` (the table is `ulong`, one launch, global size `total`, local size NULL).
Only `src` is read and every work item writes its own element, so repeated and out-of-order entries are
fine and the result does not depend on the schedule. C: `numleanopencl_buffer_copy_gather` in
`c/numleanopencl_layout.c`. Lean: `NumLeanOpenCL/Data/CLBuffer/Gather.lean` (imported by the aggregator),
`CLBuffer.copyGather {m n' width} (src) (srcMap : LookupMap m n') (hsrc : src.size = n' * width)`, logical
body `ofBuffer (Buffer.ofArray (Vector.copyGather ⟨src.toBuffer.toArray, _⟩ srcMap).toArray)`, laws
`size_copyGather` (`= m * width`, simp) and `toArray_toBuffer_copyGather`.

- **How a `LookupMap` is passed.** `copyGather` is a direct `@[extern "numleanopencl_buffer_copy_gather"]`
  (no `implemented_by`). Generated C (scratch `/tmp/s3/Probe.lean`, `lake env lean --stdin -c`): the call is
  `numleanopencl_buffer_copy_gather(e, inst, m, n', width, src, map)`, all seven arguments borrowed (the
  binders `{e m n' width : @& Nat}`, `[_inst : @& ByteRepr K e]`, `src`, `srcMap` carry `@&`); the proofs
  are erased and the `LookupMap` structure, having one relevant field, is **its `table : USizeArray`**
  (from `LookupMap.mk?` the `some` payload `lean_ctor_get`s straight into the call, no copy, no unpacking).
  `m` and `n'` arrive as boxed `Nat`s.
- **Table representation.** A `USizeArray` is a packed `lean_sarray` of `size_t` or, per NumLean's
  `c/scalar_arrays.c` (all its accessors test `lean_is_sarray`), a boxed `Array USize`. A packed table of
  8-byte entries is uploaded straight from its memory; a boxed one (and any table on a platform where
  `size_t` is not 8 bytes) is first packed into a temporary host array of `ulong`. Both are tested (the
  boxed table is `unsafeCast` of an `Array USize` in the test).
- **Counts** (exact in the tests): the result is 1 allocation of `m·width` elements; the table is 1
  allocation made with `CL_MEM_COPY_HOST_PTR` (copied while `clCreateBuffer` runs: no write command, no sync),
  `m·8` bytes up, released right after the launch (safe with the pending launch); 1 launch; 0 syncs. A
  host-view `src` adds 1 allocation and its bytes up. `m·width = 0` (`m = 0` or `width = 0`): the empty
  buffer object, no OpenCL call, all counters 0. Checks in C: `m` against the table size and `n'·width`
  against the source size (internal panic if they differ). The entries are trusted to be below `n'`
  (`LookupMap.table_bound`), as the destinations of s1/s2 are trusted injective.
- **Does caching the table matter?** Measured by `measureGather` in the test (printed, never failing;
  Intel Iris Xe Graphics, Intel OpenCL, three `lake test` runs, 2026-10-23): median of five timed calls,
  each ended by a sync that reads one element back (an `extract` of one element then `toBuffer`), program
  already built. Gather of 10^6 one-element `Float32` blocks (table 8 MB): 10.7–12.8 ms against 5.0–6.7 ms
  for an `ofBuffer` upload of the same 8 MB (as `Buffer UInt64`) with the same sync, so the upload is about
  half of the call. Gather of 10^5 blocks of 16 (table 0.8 MB, source 1.6·10^6 elements): 4.4–5.2 ms against
  1.1–1.3 ms, about a quarter. So the upload is a real but not dominant cost, and the kernel plus
  allocation stays the larger part. **Conclusion:** caching would save at most the 25–50% above, and only for
  a table that is gathered with repeatedly (permutations, `Bucketed` source maps); it needs a stable
  identity for the table (a `USizeArray` has none, and the `LookupMap` is a plain value passed by the
  caller), so a cache would be a hidden global keyed by address or content with invalidation questions. Not
  done: per-call upload is the contract (one allocation, no sync). If a later phase gathers repeatedly with
  one map, the clean fix is a device-resident table type in the API (`NUMLEAN_GAPS.md`: a `LookupMap` that
  carries a device copy), not a cache.
- **Tests** (`OpenCLTests.TensorTypeKernels`, `runGatherAll` on `Float32` and `UInt8`): `m = 0`, `width = 0`,
  both zero; permutation (`width` 1), a single block; repeated and out-of-order entries at width 3 and 16;
  all blocks equal to the last source block; pseudo-random tables of 5000 blocks of 3 and 300 blocks of 16;
  `USizeArray.iota`, `USizeArray.replicate`, `push`-built (all packed) and boxed tables; each against the host
  `TensorType.copyGather` on `Buffer K` bit for bit, with a device and a host-view source and the counters
  above. Mutation check (done, reverted): a wrong component index in the kernel fails "Float32 gather
  repeated w=3". A `push` loop copies the table on every push (`lean_usize_array_push` allocates), so the
  test tables of 10^6 entries are built with `USizeArray.mk` of an `Array`.

#### (d) `instance instTensorTypeCLBuffer : TensorType (CLBuffer K)` (2026-10-23)

*Superseded (2026-11-22, branch `copies`): the instances of the device scalars are kernels of NumLean's language
(`Kernel/Copy.lean`); this one is the reference `handWrittenTensorType` in `HandWritten/TensorType.lean`.*

`NumLeanOpenCL/Data/Tensor/TensorType.lean` (imported by `Data/Tensor.lean`, covered by the `tensorTarget`
audit), no externs of its own. Binders `{K n} [ByteRepr K n] [NeZero n] {KCL} [OpenCLType K KCL] [CLScalar K
KCL] [HasDefaultFlatRepr KCL (CLBuffer K)]`; the instance is `TensorType (CLBuffer K) (K := KCL)`.

- **Wrappers.** `CLScalar.copySlice`, `copySliceSelf`, `swapSliceSelf`, `copyGather` on `Tensor KCL (Fin _)`.
  The logical body of each is NumLean's generic `ArrayType.copySlice`, … at `Ks := CLBuffer K`; each is
  `@[expose, implemented_by …Impl]` (`expose`, so that the instance laws can unfold it across the module
  boundary). `…Impl` are ordinary (safe) definitions: the `CLBuffer` operation of s1–s3 on `.data`, then
  `CLScalar.tensorOfBuffer`, which rebuilds the tensor from the result buffer and a real size proof
  (`CLBuffer.size_copySlice`, … and `CLScalar.size_data_eq`, from `CLScalar.arraySize_eq`); no `lcProof`,
  nothing is trusted about sizes.
- **Laws.** The instance's laws are `Tensor.toVector_ofVector _` (the three layout operations) and
  `ArrayType.toVector_copyGather`, as in NumLean's generic instance; no new lemma, nothing about floats.
- **Selection.** NumLean's `NumLean.instTensorType` (all `ArrayType Ks K`) also resolves on `CLBuffer K`; the
  instance here is declared later at the same priority and is tried first. `Tests/OpenCLTests/TensorTypeInstance.lean`
  synthesises `TensorType (CLBuffer Float32)` and `TensorType (CLBuffer Complex32)` in `run_cmd` at build time and
  fails the build unless the head constant of the instance found is `NumLean.instTensorTypeCLBuffer`, with a
  control that `TensorType (Buffer Float32)` resolves to `NumLean.instTensorType` (so the check can tell them
  apart). It deliberately does not use `rfl` against `inferInstance`: the wrappers unfold to the generic
  definitions, so the two instances are definitionally close and `rfl` would pass for either. `#synth` output
  is also printed.
- **Generated C** (scratch `/tmp/s3/Probe4.lean`, `lake env lean --stdin -c`): `TensorType.copySlice (Ks :=
  CLBuffer Float32)` on `(CL Float32)^[40]` compiles to `CLScalar.copySliceImpl` specialised at the call: the
  descriptor (`HTuple.toVector` of shape and strides, an `Array.mapMUnsafe` to `USize` over the rank entries,
  `loopShape`/`loopStrides`, the offsets `lean_usize_of_nat`) and one call
  `numleanopencl_buffer_copy_slice(n, inst, src, dst, extents, srcOff, srcStrides, dstOff, dstStrides)`.
  `tensorOfBuffer` compiles to `lean_inc` of the result (the proof is erased). `TensorType.copyGather` at
  `(CL Float32)^[7 * 3]` is one call `numleanopencl_buffer_copy_gather(n, inst, m, n', width, src, map)`.
  No `of_elem`, `push_elem` or per-element loop (the only loops are over the rank entries), and the `Tensor`
  and `LookupMap` structures are their storage and table at run time.
- **Tests** (`OpenCLTests.TensorTypeInstance`, `Float32` and `Complex32`, run as group "TensorTypeInstance"):
  `TensorType.copySlice (Ks := CLBuffer K)` of a column-major block into a row-major one (5×7, 300×300),
  `copySliceSelf` and `swapSliceSelf` of interleaved ranges, `copyGather` at widths 3 and 16, each against the
  same call on `Buffer K` (`Tensor.ofHost` data, bit for bit), with counters: exclusive `copySlice` is 1
  launch and nothing else, also at 300×300 (no cost per element); shared `dst` adds 1 allocation and keeps the
  original; `copySliceSelf`/`swapSliceSelf` 1 launch; `copyGather` 1 launch, 2 allocations, `m * 8` bytes up;
  0 syncs throughout.

#### (e) The random-layout matrix (2026-10-23)

`Tests/OpenCLTests/TensorTypeMatrix.lean` (group "TensorTypeMatrix"; it reuses the runners of
`OpenCLTests.TensorTypeKernels`, so every call is checked with exact counters for every operand kind).

- **Element types:** `UInt8` (1), `UInt16` (2), `Float32` (4), `Float` (8), `Complex64` (16), `Float32 × Int8`
  (8, padded) and `Float32 × Float32 × Float32` (12, the byte loop). The float data include ±0, ±∞, NaN and a
  subnormal. The host `HasDefaultFlatRepr` of the two products is declared in the module (named instances, so
  they do not clash with `TensorNested`'s).
- **Layouts** (fixed seed per type, a 64-bit LCG): axes `(e, N = 1 + 2e + pad)`; per layout and axis
  `strided1D o inc` with `o ≤ 1`, `inc ≤ 2`, combined by `pair`, flattened by `linearize` or `colLinearize`
  (transposed order) and shifted by `comp` with `contiguous1D` into a larger buffer. Broadcast sources (only
  `copySlice` sources and the source of `copySliceSelf`): an axis ignored through `const … |>.prod (rest.comp
  sndMap)`, or all later axes through `(axis.comp fstMap).prod (const …)`. Self ranges: interleaved (`A.pair
  (point h(2) h(0))` against `B.pair (point h(2) h(1))`) and blocks (the point first), with
  `disjoint_range_point`, `disjoint_range_pair_right/left`, `disjoint_range_linearize`,
  `disjoint_range_comp_of_injective`. The builders return `Option` of the layout (with its injectivity proof),
  the bounds being decided at run time.
- **Matrix per type:** `copySlice` 28 layouts (ranks 1–4: 3 plain + 2 broadcast each; 3 empty shapes; `n = 0`;
  ranks 5 and 6, plain and broadcast); 20 self layout pairs (ranks 1–4 × interleaved/blocks × plain/broadcast,
  an empty shape, `n = 0`, ranks 5 and 6), each running `copySliceSelf`, and for injective pairs also
  `swapSliceSelf` and the reversed `copySliceSelf`; 7 gathers (widths 1, 3, 16 and random with random tables,
  `m = 0`, `width = 0`, `n = 0`). Every result equals the host `TensorType` on `Buffer K` element by element
  (`sameElems`, padding not compared); every case is also run twice on fresh exclusive operands and the
  downloaded bytes, padding included, are identical (determinism).
- **Launch counts.** With `N ≥ 1 + 2e` and `inc ≤ 2`, no two axes of extent ≥ 2 merge for any flattened
  injective layout here, so the expected count is independent of the C code: 0 for an empty shape, else 1,
  unless more than 4 axes of extent ≥ 2 remain, then the product of the outer extents. Observed (and
  asserted): every rank 1–4 case 1 launch; the host loop: `copySlice` rank 5 (extents 2–3) 2 or 3 launches,
  rank 6 (extents 2) 4 launches, self rank 5 (+ point) 2, self rank 6 (+ point) 4. The other counters are those
  of (a)–(c): exclusive 0 allocations, shared + 1, host views + 1 and their bytes up; gather 2 allocations and
  `m · 8` bytes up (+ 1 and the source bytes for a host-view source); always 0 syncs.
- The group takes about 10 s of the 55 s of `lake test`. Mutation checks (done, reverted): a 16-byte typed path
  that moves only 8 bytes (`uint2`) fails "Complex64 copySlice rank 1"; a byte loop that skips the last byte
  fails "Float32 × Float32 × Float32 (12) copySlice rank 1". Neither is caught by the earlier groups, which use
  only 1- and 4-byte elements.

#### (f) Counter checks on `(CL Float32)^[…]`, and `View.extract` (2026-10-23)

`Tests/OpenCLTests/TensorTypeCounts.lean` (group "TensorTypeCounts"): each expression on device
tensors is compared bitwise with the same expression on `Float32^[…]` (data with ±0, ±∞, NaN, a
subnormal) and its counters are exact equalities. In every row `hostSyncs`, `bytesDown` and
`scalarTransfers` are 0; bytes go up only for `gather` tables.

| expression | launches | allocations | bytes up |
|---|---|---|---|
| slices `x[2:7]&`, `x[:]&`, `A[1:5, 2:7]&`, `A[:, 3]&`, `A[2, :]&`, a `mkView` transpose (building the view) | 0 | 0 | 0 |
| `reshape`, `reindex`, `curry`, `uncurry` | 0 | 0 | 0 |
| `InjectiveView.set`, exclusive destination (vector, submatrix, column) | 1 (`copySlice`) | 0 | 0 |
| `InjectiveView.set`, shared destination (original unchanged) | 1 | 1 | 0 |
| `InjectiveView.fill`, host scalar or pending device scalar | 2 (`replicate`, `copySlice`) | 1 (the replicated source) | 0 |
| `Tensor.gather` flat (`m` = 7, 1000) and nested `((CL Float32)^[3])^[10]` | 1 | 2 (result, table) | `m * 8` |
| `Tensor.gather` with `m = 0` | 0 | 0 | 0 |
| `View.extract` of `k` elements | 0 | `1 + k` | 0 |

Slices are views (`View`/`InjectiveView`, a layout over the owning tensor), so building one touches
nothing; `reshape`/`reindex`/`curry`/`uncurry` rebuild the tensor around the same storage. `set` and
`fill` go through `TensorType.copySlice` on the flat storage (`Tensor.flat`/`ofFlat` are
reinterpretations), hence the kernel path of (d); `fill` first builds its source with
`Tensor.replicate`, i.e. the `replicate` fill kernel.

**`View.extract` does not use `TensorType`.** NumLean's `View.extract` is `implemented_by`
`extractImpl`, which calls `ArrayType.layoutGatherImpl` (`NumLean/Data/ArrayType/Impl/TensorType.lean`):
one `ArrayType.ofFnBlocks` whose elements are `ArrayType.uget` reads of the source. On `CLBuffer` that is
`CLScalar.ofFnBlocks` (`ofFnBlocksImpl`): `emptyWithCapacity (m * w)` (1 allocation) and, per element,
`ArrayType.uget` = `CLScalar.ofElem` (a pending device scalar, 1 allocation, a device-side copy) and
`pushElem` of that scalar (a device copy into the buffer, no allocation, in place because the buffer is
exclusive). Observed and asserted: extracting a view of `k` elements has 0 launches, **`1 + k`
allocations**, 0 syncs, 0 bytes up and down, 0 scalar transfers (`k` = 5, 10, 20, 6, 8 and 48 in the
test: vector slices, a submatrix, a column, a row and a transposed `mkView`). So it is correct and has no
host traffic or sync, but it costs `k` allocations and `k` enqueued copies where one `copySlice` into a
fresh uninitialised buffer would be one launch and one allocation. It is not a kernel path, and no
`CLBuffer`-side change can fix it because the body is `unsafe` and fixed in NumLean (it also bypasses the
`instTensorTypeCLBuffer` of (d)). Left as is: `View.extract` is a convenience for reading a slice and the
data-movement operations (`set`, `fill`, `gather`, `copySlice`) do not use it. The suggested NumLean
change (route its run-time body through `TensorType`) is in `NUMLEAN_GAPS.md`, "`View.extract` bypasses
`TensorType`".

#### Phase 4 closing summary (2026-10-23)

**API as built** (namespace `NumLean`; C in `c/numleanopencl_layout.c`, kernels in `opencl/layout.cl`):

| module | declaration | extern / kernel | laws |
|---|---|---|---|
| `CLBuffer/Layout` | `CLBuffer.copySlice` (`implemented_by copySliceImpl` → `copySliceRaw`) | `numleanopencl_buffer_copy_slice`, kernel `copy_layout` | `size_copySlice`, `toArray_toBuffer_copySlice` |
| `CLBuffer/Layout` | `CLBuffer.copySliceSelf` (`…Impl` → `copySliceSelfRaw`) | `numleanopencl_buffer_copy_slice_self`, `copy_layout` with one buffer | `size_copySliceSelf`, `toArray_toBuffer_copySliceSelf` |
| `CLBuffer/Layout` | `CLBuffer.swapSliceSelf` (`…Impl` → `swapSliceSelfRaw`) | `numleanopencl_buffer_swap_slice_self`, kernel `swap_layout` | `size_swapSliceSelf`, `toArray_toBuffer_swapSliceSelf` |
| `CLBuffer/Gather` | `CLBuffer.copyGather` (direct extern) | `numleanopencl_buffer_copy_gather`, kernel `gather_blocks` | `size_copyGather`, `toArray_toBuffer_copyGather` |
| `Tensor/TensorType` | `CLScalar.copySlice`/`copySliceSelf`/`swapSliceSelf`/`copyGather` (`expose`, `implemented_by` safe `…Impl`), `instTensorTypeCLBuffer : TensorType (CLBuffer K)` | none (calls the `CLBuffer` operations) | NumLean's own (`Tensor.toVector_ofVector`, `ArrayType.toVector_copyGather`) |

Logical bodies are NumLean's `Vector.copySlice`, `copySliceSelf`, `swapSliceSelf`, `copyGather` on the
model arrays (the tensor-level wrappers: the generic `ArrayType` definitions), so no law is new at the
tensor level and none concerns floating point.

**What each operation counts** (`OpenCL.Counters`; `L` = launches, 1 for at most 4 axes after merging, else
the product of the outer extents; 0 syncs, 0 bytes down and 0 scalar transfers everywhere):

| operation | launches | allocations | bytes up |
|---|---|---|---|
| `copySlice`, exclusive device `dst` and `src` | `L` | 0 | 0 |
| `copySlice`, shared `dst` (original intact) | `L` | 1 | 0 |
| `copySlice`, host-view `dst` | `L` | 1 | `m·n` |
| `copySlice`, host-view `src` | `L` | 1 (temporary) | `ns·n` |
| `copySliceSelf`/`swapSliceSelf`, exclusive `data` | `L` | 0 | 0 |
| same, shared / host-view `data` | `L` | 1 / 1 | 0 / `m·n` |
| `copyGather`, device `src` | 1 | 2 (result, table) | `m·8` |
| `copyGather`, host-view `src` | 1 | 3 | `m·8` + source bytes |
| any operation with an empty shape (`n = 0`, a zero extent, `m = 0`, `width = 0`) | 0 | 0 | 0 |
| rank above `MAX_RANK` after merging (host loop) | product of the outer extents (rank 5: 2–3, rank 6: 4–6 in the tests), all asynchronous | as above | as above |
| slices, `reshape`, `reindex`, `curry`, `uncurry` (views) | 0 | 0 | 0 |
| `InjectiveView.set` / `fill` | 1 / 2 (`replicate` + `copySlice`) | 0 (shared: 1) / 1 | 0 |
| `View.extract` of `k` elements | 0 | `1 + k` | 0 |

**Kernel design.** One work item moves one element (global size = element count, local size NULL, so
nothing depends on the work-group size or the schedule). `opencl/layout.cl` is compiled with
`FP_CONTRACT OFF` and a `-D ELEM_BYTES=e` per element size (typed `uchar/ushort/uint/ulong/uint4` paths for
1, 2, 4, 8, 16 bytes, a byte loop for other sizes such as 12, `#error` without the macro): the kernels are
byte-generic and never interpret the scalar. `MAX_RANK = 4`: extents and strides are `ulong4` by value,
unused axes have extent 1 and stride 0; `layout_offsets` splits the work-item index row-major (the
outermost index is the remainder, so rank 1 divides nothing). The host normalises the descriptor
(`numleanopencl_layout_read`): drop extent-1 axes, then merge axis `d+1` into `d` when every layout has
`str[d] = str[d+1]·ext[d+1]` (the merge rule); more than 4 axes left means the host odometer over the
outer axes, one asynchronous launch per outer index. Bounds of each layout are checked in C; injectivity
and disjointness are trusted from the Lean proofs. The destination is made writable by
`numleanopencl_buffer_unshare` (exclusive: in place, shared: device copy, host view: upload).

**Overlap argument.** NumLean's spec of `copySliceSelf`/`swapSliceSelf` reads only the original data and
writes only at `dstMap i` (resp. `map i`, `map' i`); with an injective destination and disjoint ranges no
work item reads an element another one writes, so one parallel pass equals the spec and no temporary
buffer is needed (Settled (b)). `swap_layout` reads both elements before writing either.

**Table caching conclusion.** The `LookupMap` table is uploaded per call (`CL_MEM_COPY_HOST_PTR`, no write
command, no sync). On Intel Iris Xe the upload is about half of a gather of 10^6 one-element blocks and
about a quarter for 10^5 blocks of 16. A `USizeArray` has no identity to key a cache on, so no cache; if a
caller gathers repeatedly with one map, the clean fix is a device-resident table type (`NUMLEAN_GAPS.md`).

**Generated C** (scratch files, `lake env lean --stdin -c`): `CLBuffer.copySlice` and
`TensorType.copySlice (Ks := CLBuffer Float32)` compile to O(rank) descriptor building (`mapMUnsafe` over
the rank entries, `loopShape`/`loopStrides`) and one `numleanopencl_buffer_copy_slice` call; `copyGather` is
one call with the `LookupMap` passed as its `table : USizeArray` (proofs erased, no copy). No `of_elem`,
`push_elem` or per-element loop on these paths.

**Findings worth keeping:**
- `instTensorTypeCLBuffer` and NumLean's `instTensorType` are both at default priority; the later one wins.
  The build-time check in `Tests/OpenCLTests/TensorTypeInstance.lean` compares the head constant of the
  synthesised instance (not `rfl`, which passes for either since the wrappers unfold to the generic
  definitions), with a control on `Buffer Float32`.
- The tests that caught real kernel bugs are the element-size matrix: a 16-byte path moving 8 bytes and a
  byte loop skipping the last byte passed every 1- and 4-byte test.
- `USizeArray.push` copies the whole table, so large test tables are built from an `Array`.
- **`View.extract` gap:** it is `implemented_by` NumLean's `extractImpl` → `ArrayType.layoutGatherImpl`, not
  `TensorType`; on `CLBuffer` it costs `1 + k` allocations and `k` enqueued copies (no sync, no host
  traffic) instead of one launch. No `CLBuffer`-side fix; `NUMLEAN_GAPS.md`, "`View.extract` bypasses
  `TensorType`". `ofFn` and `Tensor.ofFn` stay per-element paths (Phase 3).
- **For Phase 5 to reuse:** the layout normalisation (`numleanopencl_layout_read`: drop extent-1 axes, merge
  contiguous axes, host loop above `MAX_RANK`), the shared launcher `layout_launch`, the `ulong4` extents/strides
  passing and `layout_offsets` in `layout.cl`, and `numleanopencl_buffer_unshare` (exclusive: in place, shared:
  device copy, host view: upload) for every operation that writes an operand. The selection check for an
  instance is the build-time `run_cmd` of `TensorTypeInstance.lean` (head constant of the synthesised
  instance, plus a control on `Buffer`); copy it for `TensorRingOps`/`TensorScatterAddOps`. Exact-counter
  equalities and run-twice determinism comparisons are the test pattern of `TensorTypeKernels`/`TensorTypeMatrix`.
- **Doc slip (fixed in phase-5/s14):** the module doc of `NumLeanOpenCL/Data/Tensor/TensorType.lean` names
  `OpenCLTests.TensorTypeKernels` as the selection test; it is `OpenCLTests.TensorTypeInstance`. Fix it with
  the next change to that file.

**Exit-criterion check:** all four operations (`copySlice`, `copySliceSelf`, `swapSliceSelf`,
`copyGather`) run as kernels for the element sizes 1, 2, 4, 8, 16 and the padded 8-byte and 12-byte
products (matrix of `TensorTypeMatrix`, bit for bit against the host `Buffer` instance, with overlapping
self copies, `n = 0`, ranks 1–6, broadcasts and transposes); their laws are proved (the grep of the
repository finds no unfinished-proof markers, extra postulates, `native` evaluation or heartbeat
overrides; the audit covers `NumLeanOpenCL.Data.CLBuffer` and `NumLeanOpenCL.Data.Tensor`); the counter
checks of `TensorTypeCounts` show 0 syncs and no per-element transfers for slicing, `gather`, `Reshape`
and `View.extract`. `lake build NumLeanOpenCL tests` and `lake test` are green without new warnings.

## Phase 5: `TensorRingOps` and `TensorScatterAddOps` kernels [done]

- Kernels for `tensorSum`, `tensorAxpy`, `tensorAxpySelf`, `tensorScal`, `tensorDot` (sesquilinear,
  `star` on the left as in NumLean), `tensorMul`, `tensorGemv`, `tensorGer` and `tensorGemm`.
  They are layout-aware (rule 8), and scalar arguments are dual device scalars: by value when
  host, read from device memory when pending (rule 2). Test both for every kernel with a scalar
  argument; `tensorScal 2 x` uploads 0 bytes. They exist for `Float32` and `Complex32`.
  - GEMM is tiled, using local memory. Each output accumulates over `k` in index order, so its
    logical body is NumLean's generic one, unless that one's `alpha`/`beta` order cannot be
    matched; then define a GPU spec.
  - Reductions use the fixed tree of rule 5, defined once in Lean and used as the logical body of
    `tensorSum`, `tensorDot` and the row dots of `tensorGemv` where it applies. *As built:* `treeReduce 8 6`
    in `NumLeanOpenCL/Spec/Reduce.lean` (see (a)); GEMV rows below `gemvTreeMinCols = 128` columns are the
    sequential fold, equal to NumLean's GEMV (see (e)); GEMM's logical body is NumLean's generic one (see (g)).
  - Use the in-place variants when the output argument is exclusive.
- `tensorScatterAdd`: deterministic in source order per destination, bit for bit equal to the
  ordered NumLean spec. Build the inverse map (CSR by destination, stable in source order) on the
  host from the `LookupMap` table, upload it, then one work item per destination. No atomics.
  *As built:* the merged `TensorScatterAddOps.tensorScatterAdd` takes affine layouts, not a `LookupMap`,
  so the CSR is built from the destination layout, with an elementwise fast path when it is provably
  injective (see (h)).
- `instance : TensorRingOps (CLBuffer K) (CL K)` and `TensorScatterAddOps` at default priority,
  so they win over NumLean's low-priority generic `ArrayType` instances (`#synth` tests).
- Tests: every operation against the host evaluation of its logical body within a documented
  tolerance, with the bitwise comparison reported (rule 5), for fp32 and Complex32, across layouts and sizes (`n = 0, 1, 31, 4096, 10^6`; GEMM `1×1`, `17×33×9`,
  `256³`, `1024³`, transposed operands). Determinism: 10 repeated runs give identical bits (hard
  requirement). As a sanity check, the difference to NumLean's sequential host `Float32` results is within a
  documented relative tolerance. Sync counts: `tensorScal (tensorSum x) y` is 0 syncs before
  readback.

Exit criterion: all nine ring operations and scatter-add run as kernels, laws proved, tests and
determinism checks green, the reduction tree recorded here.

### Settled in Phase 5

#### (a) The reduction tree (2026-10-23)

`NumLeanOpenCL/Spec/Reduce.lean`, namespace `NumLean.OpenCL.Spec`, no externs, imported by
`NumLeanOpenCL.lean`. It is the one Lean definition of the fixed tree of rule 5, and the logical body of
every reduction kernel of this phase. Tests: `OpenCLTests.ReduceSpec` (`#guard`s at build time, group
`ReduceSpec` at run time); the audit target `specTarget` covers `NumLeanOpenCL.Spec`.

- **Definitions** (`K` with `[Add K] [Zero K]`; names as in the file):
  - `laneCount P N p = (N + P - 1 - p) / P`, the number of indices `p, p + P, …` below `N`
    (`lane_lt`: `k < laneCount P N p → p + k * P < N`).
  - `laneSum P N p f`, `f : Fin N → K`: `((0 + f p) + f (p + P)) + …` over the indices `p + k * P < N`
    in increasing `k` (a `Nat.fold` over `k < laneCount P N p`, so a loop at run time).
  - `halvingTree k v`, `v : Fin (2^k) → K`: `halvingTree 0 v = v 0`,
    `halvingTree (k + 1) v = halvingTree k (fun i => v i + v (i + 2^k))`: exactly the kernel loop
    `for s = L/2 … 1: buf[i] = buf[i] + buf[i + s]` (`halvingTree_zero`, `halvingTree_succ` are `rfl`).
  - `lanes lgL lgG = 2^lgL * 2^lgG` (`P`), `groupSum lgL lgG N f g = halvingTree lgL (fun l =>
    laneSum P N (g * L + l) f)` with `L = 2^lgL`, and `treeReduce lgL lgG N f = halvingTree lgG
    (groupSum lgL lgG N f)`.
  - Constants, literals, never queried from the device: `reduceLog2Lanes := 8` (`L = 256`),
    `reduceLog2Groups := 6` (`G = 64`), so `P = 16384`; `treeSum N f := treeReduce reduceLog2Lanes
    reduceLog2Groups N f`.
  - Tensor level, generic in `[ArrayType Ks K] [HasDefaultFlatRepr K Ks]`: `entryAt xs xmap j =
    xs.atLayout xmap (IndexType.fromFin j)` for `j : Fin (HTuple.numel shape)` (row-major order of the
    shape, last axis fastest: `FinHTuple`'s `fromFin` is `(FinHTuple.equivFin shape).symm`),
    `Spec.tensorSum xs xmap = treeSum shape.numel (entryAt xs xmap)` and `Spec.tensorDot xs xmap ys
    ymap = treeSum shape.numel (fun j => star (entryAt xs xmap j) * entryAt ys ymap j)`. Used as
    `OpenCL.Spec.tensorSum (Ks := …)`.
- **Laws proved** (no laws about floats): `laneSum_def`, `laneSum_of_le` (`N ≤ p < P` gives `0`),
  `treeReduce_def`, `groupSum_def`, `treeSum_def`; `laneSum_one` and `treeReduce_zero_zero`: with one lane and
  one group the tree is `Fin.foldl N (fun acc i => acc + f i) 0` (the sequential left fold from `0`);
  `map_laneSum`, `map_halvingTree`, `map_treeReduce`, `map_treeSum` for `φ` with `φ 0 = 0` and `φ (a + b) =
  φ a + φ b`; `map_tensorSum` and `map_tensorDot` (`φ` also multiplicative and `star`-preserving; the
  relation between the two tensors is stated on the entries, `entryAt xs' xmap' j = φ (entryAt xs xmap j)`,
  a statement about `Tensor` element maps can be built on it later).
  **Proved in phase-5/s12** (see (k)): `entryAt` in order `j = 0, 1, …` is the enumeration `NumLean.entries
  (0...shape)` that `ArrayType.tensorSum_eq_foldl` folds over (`entries_zeroRange_map_ofEntry`,
  `foldl_entries_zeroRange` in `Spec/Reduce.lean`; NumLean has only the unordered
  `FinHTuple.sum_map_entries_ofEntry`). The kernels do not depend on it.
- **The tree is a permutation and reassociation of the sum** (rule 5; `NumLeanOpenCL/Spec/ReduceSum.lean`,
  phase-5/s2). Over an `AddCommMonoid` (whose `Add`/`Zero` are the ones the spec uses):
  `treeReduce_eq_sum : treeReduce lgL lgG N f = ∑ i, f i` for all `lgL lgG N`, and `treeSum_eq_sum`. The
  proof is in three parts: `halvingTree_eq_sum` (`= ∑ i : Fin (2^k), v i`, induction on `k` with
  `Fin.sum_univ_add`), `laneSum_eq_sum` (lane `p < P` is `∑` over the `i < N` with `i % P = p`, by the
  bijection `k ↦ p + k * P`), `sum_groups_lanes` (the pairs `(g, l)` are the lanes `g * L + l` of
  `Fin (L * G)`, `finProdFinEquiv`) and `sum_laneSum_eq_sum` (the lanes partition `Fin N` by `i % P`,
  `Finset.sum_fiberwise`). Tensor level: `Spec.tensorSum_eq_sum`/`Spec.tensorDot_eq_sum` (the sum over
  `FinHTuple shape` of `xs.atLayout xmap i`, resp. `star (xs.atLayout xmap i) * ys.atLayout ymap i`), and
  `Spec.tensorSum_eq_vector_tensorSum : Spec.tensorSum xs xmap = Vector.tensorSum xs.toVector xmap`,
  `Spec.tensorDot_eq_vector_tensorDot` (via `Vector.tensorSum_eq_foldl`, `FinHTuple.sum_map_entries_zeroRange`
  and `(FinHTuple.equivFin shape).symm.sum_comp`). So over an exact scalar the kernels' tree and
  NumLean's sequential reference are equal; on floats they differ only by the order of the additions
  (and the `0`s), which is what the tolerance of the tests measures. Examples at `ℕ`/`ℤ` in
  `OpenCLTests.ReduceSpec`; the audit covers the module (`NumLeanOpenCL.Spec` prefix).
- **Kernel mapping.** Stage 1 runs `G` work-groups. Lane `p = g * L + l` is work item `l` of group `g`
  and reads the elements `p, p + P, p + 2P, …` of the flat (row-major) work index, so that adjacent items
  read adjacent elements (coalesced; through the layout, the flat index is split into the tuple as in
  the layout kernels). A device whose work-group size `S` is smaller than `L` runs the lanes
  `l, l + S, …` of the group in a loop in each work item (virtual lanes): a lane sum is a function
  of `p` only. The `L` lane sums are written to local memory and added by the halving loop
  (`s = L/2 … 1`, a barrier between steps; the step only reads `buf[i + s]` for `i < s`, so how the indices
  `i` are shared between work items does not matter). Item 0 writes the group sum to a partial buffer of
  `G` elements. Stage 2 is one work-group that loads the `G` partials and runs the same halving loop;
  the result is a pending one-element buffer (the device scalar of `tensorSum`/`tensorDot`; no sync).
  For `tensorDot` the term is `star x * y`, formed per element before the add (for `Complex32`, with the
  `+`, `*` and `star` of `Complex32`).
- **Why it is deterministic.** The value is a function of `(N, f)` only: which work item adds what is fixed
  by `p` and by the literal constants. There are no atomics, no cross-group communication within a
  launch (the two stages are two launches, ordered by the in-order queue), and no dependence on the
  work-group size, the number of compute units or the scheduling. The only device-dependent part is the
  rounding of `+` and `*` themselves (rule 5, float-semantics limitation).
- **Empty lanes contribute `0`**, and every non-empty lane starts from `0 + f p`. This is part of the
  specification: `0 + (-0) = +0`, so `treeSum 1 (fun _ => -0.0) = +0` and `treeReduce 0 0 0 _ = +0`
  (`#guard`s). No partial sum of the tree is ever `-0` (a sum starting from `+0` cannot be `-0` in
  round-to-nearest), and `x + 0 = x` for every other `x`, so a kernel may skip empty lanes and empty
  groups without changing any bit; the logical body keeps the `0`s.
- **Order is observable.** `Float32` `[2^24, 1, 1, 1]`: the sequential fold gives `2^24`, the tree with
  4 lanes (`treeReduce 2 0 4`, also `treeSum 4`) gives `(2^24 + 1) + (1 + 1) = 2^24 + 2`
  (`#guard`s; `tensorSum` on the host `Float32^[4]` too).
- **Host evaluation** (the test `ReduceSpec`, compiled, `lake test`, this machine, 2026-10-23):
  `OpenCL.Spec.tensorSum (Ks := Buffer Float32)` on `Float32^[n]` with the identity layout takes 12–14 ms
  for `n ≤ 4096` (the fixed cost: the 16384 lane loops of the 64 groups) and 195 ms for `n = 10^6`;
  `treeSum` alone on a plain function takes 41 ms at `10^6`, so about 150 ns per element is the layout
  path (`fromFin` of `FinHTuple` and `atLayout`). That is acceptable for tests, which compare the
  kernels with the logical body at `10^6`; the exact-integer check of the test (`i % 7`, every partial sum
  exact) agrees at all sizes. If the layout path matters later, add a proved fast form (`@[csimp]`) of
  `entryAt` for the `leaf` shape, not an `implemented_by`.

#### (b) The ring-kernel layer: `tensorScal` and `tensorAxpy` (2026-10-23)

`opencl/ring.cl`, `c/numleanopencl_ring.c` (declarations in `c/numleanopencl.h`), Lean
`NumLeanOpenCL/Data/Ring/Basic.lean`, `NumLeanOpenCL/Data/Ring/Elementwise.lean`, aggregator
`NumLeanOpenCL/Data/Ring.lean` (imported by `NumLeanOpenCL.lean`). This is the pattern for every ring
operation of the phase.

- **The lib.** The Ring modules are in the default lib `NumLeanOpenCL`, **not** a precompiled
  `lean_lib NumLeanOpenCL.Data.Ring`. Tried first (globs `.andSubmodules`, `precompileModules := true`,
  `moreLinkLibs := #[libNumLeanOpenCLNative]`): Lake reports a build cycle. A precompiled module needs the
  shared libs of the libs of its imports; `NumLeanOpenCL.Data.Tensor.*` belongs to the default lib
  `NumLeanOpenCL`, whose shared lib contains the root `NumLeanOpenCL`, which imports `Data.Ring`. Making
  the tensor modules a precompiled lib of their own would break the cycle but restructures Phase 3–4
  code; not done. Consequence: `#eval` of a ring operation in the editor cannot call the externs (as for
  the tensor modules); compiled executables (the tests) link them normally.
- **Kernels** (`ring.cl`, `FP_CONTRACT OFF`, no atomics). Compiled per scalar type with the options of
  `scalar.cl` (`-DT=float -DR=float -DIS_COMPLEX=0`, `-DT=float2 -DR=float -DIS_COMPLEX=1`; a missing macro
  is an `#error`). Scalar helpers follow NumLean one float operation per statement: `s_add` componentwise,
  `s_mul` complex `⟨a*c - b*d, a*d + b*c⟩` (`ac`, `bd`, `re = ac - bd`, `ad`, `bc`, `im = ad + bc`), `s_star`
  `⟨re, -im⟩` (identity for real). `scalar_arg(val, buf, on_device)` is the rule-2 reader. `layout_offsets`
  is a copy of `layout.cl`'s (the sources are embedded separately). **Argument order** of every ring
  kernel: per operand layout `(buffer, offset)`, then `total, rank, ext`, then one stride vector per
  layout, then the extra by-value arguments (here the scalar triple): `ring_scal(data, off, total, rank,
  ext, str, a_val, a_buf, a_on_device)` writes `a * x`; `ring_axpy(x, xoff, y, yoff, total, rank, ext, xstr,
  ystr, a_val, a_buf, a_on_device)` writes `y + a * x` (exactly `Vector.tensorScal`/`Vector.tensorAxpy`).
  One work item per element of the shape, global size `total`, local size NULL.
- **C.** `numleanopencl_ring_options(kind, &eb)` (kind 0 = `NUMLEANOPENCL_RING_FLOAT32`, 4 bytes; 1 =
  `NUMLEANOPENCL_RING_COMPLEX32`, 8 bytes; the element size of the buffers is checked against it) and the
  generic launcher `numleanopencl_ring_launch(L, kernel, mems, extra, n_extra)`: the argument order above
  for a 1- or 2-layout descriptor, and the host odometer over the axes beyond `MAX_RANK` (as Phase 4's
  `layout_launch`, which stays private to `layout.c`). The externs `numleanopencl_ring_scal(n, inst, kind, a,
  xs, extents, off, strides)` and `numleanopencl_ring_axpy(n, inst, kind, a, xs, ys, extents, xOff, xStrides,
  yOff, yStrides)`: `numleanopencl_layout_read` (1 or 2 layouts), `numleanopencl_layout_in_bounds` (internal
  panic), an empty shape returns the output with no OpenCL call (no init), the kernel is built before any
  allocation, the output goes through `numleanopencl_buffer_unshare` (exclusive: in place; shared, also `xs ==
  ys`: device copy; host view: upload), a host-view `xs` is uploaded to a temporary released after the
  launches, and the scalar through `numleanopencl_scalar_set_args` (host: by value, 0 bytes up; pending: its
  `cl_mem`, no sync).
- **Lean, `CLRingScalar`.** `class CLRingScalar (K) [ByteRepr K n] [NeZero n] (KCL : outParam Type)
  [OpenCLType K KCL] [RingOps K] [Star K] [RingOps KCL] [Star KCL]` with `kind : UInt32` and the data laws
  `toHost_add`, `toHost_mul`, `toHost_zero`, `toHost_star` (the logical bodies of the device scalar ops, not
  float laws). Instances `Float32`/`CLFloat32` (kind 0) and `Complex32`/`CLComplex32` (kind 1);
  `CLFloat32.toHost_star` was added (`rfl`). Descriptor helpers `CLScalar.layoutExtents shape`
  (`loopShape`), `layoutOffset map`, `layoutStrides map` (`loopStrides`), as Phase 4's `copySliceImpl`.
  `CLScalar.toVector_toHost : (Tensor.toHost x).toVector = x.toVector.map OpenCLType.toHost`.
- **The Raw/Buf/wrapper pattern** (per operation `op`):
  1. `@[extern] unsafe def CLScalar.opRaw {e : @& Nat} [_inst : @& ByteRepr K e] [NeZero e] (kind : UInt32)
     (a : @& KCL) … (descriptor arrays @&, offsets USize)`, declared with no other instance binders (they
     would become extern arguments);
  2. `@[implemented_by opBufImpl] def CLScalar.opBuf … : CLBuffer K := (ArrayType.op …).data`, with
     `opBufImpl` the unsafe descriptor building and Raw call, and `size_opBuf : … .size = m :=
     size_data_eq _`;
  3. `def opImpl := tensorOfBuffer (opBuf …) (size_opBuf …)` and `@[expose, implemented_by opImpl] def
     CLScalar.op … := ArrayType.op …` (the generic body at `Ks := CLBuffer K`).
  No `lcProof`, no `unsafeCast`. The ring instances `[RingOps K] [Star K] [RingOps KCL] [Star KCL]
  [CLRingScalar K KCL]` are written on every declaration: section variables used only in a body (the
  `kind`, the generic op) are not included, and a def and its `implemented_by` target must have the same
  binders. `CLRingScalar.kind` needs `(n := e)`: `ByteRepr`'s size is not an out-param.
- **Refinement lemmas.** `CLScalar.toVector_tensorScal`/`toVector_tensorAxpy`: the host values of the
  result are `Vector.tensorScal`/`tensorAxpy` of the host values (`getElem_tensorScal`/`getElem_tensorAxpy`
  and the data laws); `CLScalar.toHost_tensorScal`/`toHost_tensorAxpy`: `Tensor.toHost` of the result is
  NumLean's `ArrayType.tensorScal`/`tensorAxpy` on `Buffer K` with the host data (what the tests compare).
- **Audit.** `ringTarget` (`NumLeanOpenCL.Data.Ring`, structures `CLBuffer`, `CLFloat32`, `CLComplex32`,
  non-strict like `tensorTarget`); `lcProof`/`unsafeCast` would fail its foundations check.
- **Counts** (exact in `Tests/OpenCLTests/RingElementwise.lean`, Float32 and Complex32; `L` = 1, 3 for the
  rank-5 shape without merges, 0 for an empty shape; always 0 syncs, 0 bytes down, 0 scalar transfers):

  | case | launches | allocations | bytes up |
  |---|---|---|---|
  | exclusive output, host `a` | `L` | 0 | 0 |
  | exclusive output, pending `a` (`x[0]` of a device tensor) | `L` | 0 | 0 |
  | `tensorScal 2 x` (literal, host scalar), 4096 elements | 1 | 0 | 0 |
  | shared output (original unchanged) | `L` | 1 | 0 |
  | host-view output | `L` | 1 | `m·e` |
  | host-view `x` of `tensorAxpy`, exclusive `y` | `L` | 1 | `nx·e` |
  | empty shape | 0 | 0 | 0 |

- **Results** (Intel Iris Xe, `lake test`, 2026-10-23): all 77 reported comparisons (contiguous `n = 0, 1,
  31, 4096, 10^6`, strided, transposed, broadcast `x`, empty 2-D, rank 5 host loop; host and pending `a`;
  both types; plus `tensorScal 2 x`) are **bit-identical** to NumLean's host evaluation (0 mismatches, max 0
  ulp); the failing tolerance is 2 ulp per component. 10 runs on fresh exclusive operands give identical
  bits in every case.
- **Generated C** (scratch `/tmp/ring_probe/Probe.lean`, outside the repository, `lake env lean --stdin -c`):
  `CLScalar.tensorAxpy a x (Layout.id h(n)) y (Layout.id h(n)) _` on `(CL Float32)^[n]` compiles to
  `tensorAxpyImpl` specialised at the call: the descriptor (`HTuple.toVector` of shape and strides, an
  `Array.mapMUnsafe` to `USize` over the rank entries, `loopShape`/`loopStrides`, `lean_usize_of_nat` of the
  offsets), the kind as the constant `0`, and one call `numleanopencl_ring_axpy(e, inst, 0, a, xs, ys, …)` with
  `ys` owned (no `lean_inc`, so an exclusive tensor stays exclusive) and `a`, `xs` borrowed; with general
  layouts the same. `CLScalar.tensorScal (2 : CLComplex32) x …` is one `numleanopencl_ring_scal(8, inst, 1, two,
  …)` where `two` is a closed term `numleanopencl_complex32_to_device(2)` (a host scalar). No per-element loop,
  no `lean_apply`, no `of_elem`/`push_elem`; `tensorOfBuffer` and the size proofs are erased.

#### (c) `tensorAxpySelf` and `tensorMul` (2026-10-23)

The pattern of (b), two more operations in `opencl/ring.cl`, `c/numleanopencl_ring.c`,
`NumLeanOpenCL/Data/Ring/Elementwise.lean` (`CLScalar.tensorAxpySelf`, `CLScalar.tensorMul`, each with `…Raw`,
`…Buf`, `…Impl` and the refinement lemmas `toVector_*`, `toHost_*`) and `Tests/OpenCLTests/RingElementwise.lean`.

- **`ring_axpy_self(src, soff, dst, doff, total, rank, ext, sstr, dstr, a_val, a_buf, a_on_device)`** writes
  `dst[di] = s_add(dst[di], s_mul(a, src[si]))`, i.e. `Vector.tensorAxpySelf = Layout.map₂ dstMap srcMap data
  (fun _ x y => x + a * y)` at every index. `numleanopencl_ring_axpy_self(n, inst, kind, a, data, extents, srcOff,
  srcStrides, dstOff, dstStrides)` passes the one `cl_mem` of the (unshared) `data` as both buffer arguments. One
  pass is legal for the reason of Phase 4 (b): `dstMap` is injective and `Disjoint srcMap.range dstMap.range`, so no
  work item reads an element another one writes; the source layout may repeat (a broadcast). Both layouts are
  checked to stay in the buffer (internal panic). The Lean proofs `hdst`, `h` are trusted at run time.
- **`ring_mul(x, xoff, y, yoff, total, rank, ext, xstr, ystr)`** writes `y[yi] = s_mul(y[yi], x[xi])`, the operand
  order of `Vector.tensorMul` (`ys[i] * xs[i]`; the complex product does not commute bitwise).
  `numleanopencl_ring_mul(n, inst, kind, xs, ys, extents, xOff, xStrides, yOff, yStrides)` is `ring_axpy`'s extern
  without the scalar: `xs` borrowed (a host view is uploaded to a temporary), `ys` owned and unshared with
  `may_reuse = (xs != ys)`.
- **Counts** (exact in the tests, Float32 and Complex32; `L` launches: 1, 3 for the rank-5 shape without merges, 0
  for an empty shape; always 0 syncs, 0 bytes down, 0 scalar transfers):

  | case | launches | allocations | bytes up |
  |---|---|---|---|
  | `tensorAxpySelf`, exclusive `data`, host or pending `a` | `L` | 0 | 0 |
  | `tensorAxpySelf`, shared `data` (original unchanged) | `L` | 1 | 0 |
  | `tensorAxpySelf`, host-view `data` | `L` | 1 | `m·e` |
  | `tensorMul`, exclusive `ys` | `L` | 0 | 0 |
  | `tensorMul`, shared `ys` | `L` | 1 | 0 |
  | `tensorMul`, host-view `ys` | `L` | 1 | `m·e` |
  | `tensorMul`, host-view `xs`, exclusive `ys` | `L` | 1 | `nx·e` |
  | empty shape | 0 | 0 | 0 |

- **Test layouts.** `tensorAxpySelf`: the two halves of `2n` elements (`n = 0, 1, 31, 4096, 10^6`), the even and the
  odd elements of 74, two columns of an 8×3 matrix, two blocks and two adjacent blocks, two rows of a 4×6 matrix,
  an empty shape (all in both directions, with the layouts and disjointness proofs of Phase 4's `runSelfAll`), and
  a broadcast source (a row of 6 added to every row of a 4×6 block). `tensorMul`: the layouts of `tensorAxpy`
  (contiguous `n = 0, 1, 31, 4096, 10^6`, strided, transposed, broadcast `x`, empty 2-D, rank 5 host loop).
- **Results** (Intel Iris Xe, `lake test`, 2026-10-23): all 189 reported comparisons of `RingElementwise` (the 77 of
  (b), plus 92 `tensorAxpySelf` and 20 `tensorMul`) are **bit-identical** to NumLean's host evaluation on
  `Buffer K` (0 mismatches, max 0 ulp; failing tolerance 2 ulp per component). 10 runs on fresh exclusive operands
  give identical bits in every case.

#### (d) `tensorSum` and `tensorDot`: the two-stage tree reductions (2026-10-23)

`opencl/reduce.cl`, the externs in `c/numleanopencl_ring.c`, Lean `NumLeanOpenCL/Data/Ring/Reduce.lean`,
tests `Tests/OpenCLTests/RingReduce.lean` (group `RingReduce`). Logical bodies: `OpenCL.Spec.tensorSum` /
`OpenCL.Spec.tensorDot` of (a) at `Ks := CLBuffer K` (`CLScalar.tensorSum_eq`, `tensorDot_eq`, `rfl`).

- **Kernel mapping of the tree** (`L = 256`, `G = 64`, `P = 16384`; literals `LOG2_LANES 8`, `LOG2_GROUPS 6`
  in `reduce.cl` and `NUMLEANOPENCL_REDUCE_LOG2_*` in the header, equal to `reduceLog2Lanes`/`reduceLog2Groups`):
  - stage 1, `reduce_sum_stage1(x, xoff, total, rank, ext, xstr, partials)` and
    `reduce_dot_stage1(x, xoff, y, yoff, total, rank, ext, xstr, ystr, partials)` (the ring argument order of (b)
    plus the partials), `G` work-groups: virtual lane `v` of group `g` is lane `p = g·L + v` and computes
    `acc = 0; acc = acc + f(i)` for `i = p, p + P, …` below `total` (`laneSum`), `f(i) = x[xmap i]` or
    `star x[xmap i] * y[ymap i]` (complex: `s_star` then `s_mul`, one float operation per statement), `i` the
    row-major index of the shape split by `layout_offsets` (at most `MAX_RANK` axes). The `L` lane values go to
    `__local T buf[L]`; `halving_tree`: `for s = L/2 … 1: buf[v] = buf[v] + buf[v + s]` for `v < s`, a barrier
    before each level (and after the last), gives the group sum (`groupSum`), written by work item 0 to
    `partials[g]`;
  - stage 2, `reduce_stage2(partials, out)`, one work-group: the same `halving_tree` over the `G` partials
    (`treeReduce`), `out[0] = buf[0]`;
  - **independent of the work-group size**: the local size is `numleanopencl_local_size(k, want)` = `min(want,
    CL_DEVICE_MAX_WORK_GROUP_SIZE, CL_KERNEL_WORK_GROUP_SIZE, the test cap)` with `want = L` (stage 1) or `G`
    (stage 2); a work item takes the virtual lanes `v = lid, lid + lsz, …` in every loop (lane sums and each
    level of the halving tree), so what is added to what depends only on lane numbers. Every work item runs the
    same number of barriers. No atomics; the two stages are two launches of the in-order queue.
- **Test knob** `OpenCL.debugSetLocalSizeCap (n : @& Nat) : IO Unit` (`numleanopencl_debug_set_local_size_cap`,
  0 = no cap, process-wide). The reductions honour it through `numleanopencl_local_size`; the elementwise ring
  launcher too: with a cap set it passes an explicit local size `numleanopencl_local_size(k, cap)` and rounds the
  global size up to a multiple (the kernels skip `g >= total`); without one the local size stays NULL.
- **Externs** `numleanopencl_ring_sum(n, inst, dflt, kind, xs, extents, off, strides)` and
  `numleanopencl_ring_dot(n, inst, dflt, kind, xs, ys, extents, xOff, xStrides, yOff, yStrides)` (all borrowed),
  sharing `reduce_run`: the result is a **pending** scalar (a one-element buffer object). `N = 0`: the host scalar
  `+0` (the spec value: every lane is `0` and `0 + 0 = +0`), no OpenCL call. Every program is built before
  any allocation. A host-view operand is uploaded to a temporary. More than `MAX_RANK` axes after merging: each
  operand is first packed into a contiguous row-major temporary with `numleanopencl_layout_copy` (exact data
  movement; the reduction then runs on rank 1, stride 1). The partials (`G` elements) and packs are released
  right after the enqueue.
- **Lean.** `CLScalar.tensorSumRaw`/`tensorDotRaw` are `@[extern] unsafe def`s returning `KCL` with a borrowed
  `[_dflt : @& Inhabited KCL]` and the body `default`; `tensorSumImpl`/`tensorDotImpl` supply `⟨0⟩`. Generated C
  (scratch `/tmp/ring_probe/Probe5.lean`, `lake env lean --stdin -c`): the instance is a single-field structure,
  so it is passed as its value, a closed term `numleanopencl_float32_to_device(0)` (resp. complex) built once
  (`lean_obj_once`); the C side ignores it. `CLScalar.tensorSum x (Layout.id h(n))` on `(CL Float32)^[n]` is the
  descriptor building and one `numleanopencl_ring_sum(4, inst, zero, 0, x, extents, off, strides)`;
  `tensorScal (tensorSum x) y` is that call followed by the `tensorScalImpl` call with the pending result as
  the borrowed `a` (released afterwards): no sync between them, no per-element loop. The wrappers are
  `@[expose, implemented_by]` (so `tensorSum_eq := rfl` across modules). Refinement: `CLScalar.atLayout_toHost`,
  `toHost_tensorSum` / `toHost_tensorDot` (the host value is `OpenCL.Spec.tensorSum (Ks := Buffer K)` /
  `tensorDot` of the `Tensor.toHost` data, from `OpenCL.Spec.map_tensorSum`/`map_tensorDot` and the data laws).
  The class fields of `CLRingScalar` take `(n := e)` (the element size is not determined by their types).
- **Counts** (exact in the tests; 0 syncs, 0 bytes down everywhere):

  | case | launches | allocations | bytes up |
  |---|---|---|---|
  | `tensorSum`/`tensorDot`, device operands | 2 | 2 (partials, result) | 0 |
  | host-view `x` | 2 | 3 | `n·e` |
  | rank-5 layouts that do not merge (`(3,2,3,2,2)`): sum, one pack | 2 + 3 | 3 | 0 |
  | same, dot, two packs | 2 + 6 | 4 | 0 |
  | empty shape (result `+0`, host scalar) | 0 | 0 | 0 |
  | `tensorScal (tensorSum x) y`, `y` exclusive, before readback | 3 | 2 | 0 |
  | reading `y` back (`Tensor.toHost`) | 0 | 0 | 0 (1 sync, `n·e` bytes down) |

- **Observations** (Intel Iris Xe, `lake test`, 2026-10-23). Data: mixed signs and magnitudes `± (1 +
  k/1000)·2^e`, `e ∈ [-10, 10]`, some `-0`. All 46 comparisons with the host evaluation of the spec (`Float32`
  and `Complex32`; contiguous `n = 0, 1, 31, 4096, 10^6`, strided, transposed 5×7 and 1000×1000, broadcast
  `x`, empty 2-D, rank-5 pack; plus `tensorScal (tensorSum x) y`) are **bit-identical** (0 mismatches, max 0
  ulp; failing tolerance 2 ulp per component). The bits are identical under the local-size caps 256, 64, 32 and
  1 (at `n = 10^6` and on the transposed 5×7 layout) and over 10 runs; `tensorScal` under a cap of 7 (global size
  rounded up) equals the uncapped result. Sanity check against NumLean's sequential `ArrayType.tensorSum`/
  `tensorDot` on `Buffer K`: tolerance per component `|gpu − seq| ≤ 2·γ(N+2)·W + (N+2)·2^-126` (`γ(k) =
  ku/(1-ku)`, `u = 2^-24`; `W = Σ|xᵢ|` component-wise for the sum, `Σ|xᵢ||yᵢ|` for the dot): observed
  `|gpu − seq|/W ≤ 4·10^-5` (sum, `10^6`), `≤ 1.5·10^-4` (complex dot, `10^6`), 0 for `n ≤ 31`, against bound
  factors `0.127` at `10^6`. The complex dot conjugates the left operand (`star ⟨1,2⟩ * ⟨3,4⟩ = ⟨11,-2⟩`).
  **Timing** at `10^6` `Float32` (median of five, programs built): `tensorSum` + readback 1.9 ms, `tensorDot` +
  readback 2.2 ms; the host evaluation of `OpenCL.Spec.tensorSum (Ks := Buffer Float32)` through the generic
  test closure 1370 ms (195 ms in the specialised path of (a)).

#### (e) `tensorGemv`: a GPU spec, short rows sequential, long rows by the tree (2026-10-23)

Spec `NumLeanOpenCL/Spec/Gemv.lean` (imported by the root), kernels `opencl/gemv.cl`, the extern in
`c/numleanopencl_ring.c`, Lean `NumLeanOpenCL/Data/Ring/Gemv.lean`, tests `Tests/OpenCLTests/RingGemv.lean`
(group `RingGemv`).

- **The GPU spec** (this settles "the row dots of `tensorGemv` where it applies"). `OpenCL.Spec.tensorGemv alpha
  beta A amap x xmap y ymap hymap := ofVector (Layout.map ymap y.toVector fun i yi => alpha * gemvRowDot A amap x
  xmap i + beta * yi)`, generic in the storage, with `gemvRowDot … i := treeReduce (gemvLog2Lanes c) 0 c (fun j =>
  A.atLayout amap (i.prod (gemvCol j)) * x.atLayout xmap (gemvCol j))`, `c = cols.numel`, `gemvCol j =
  IndexType.fromFin j` (row-major, the element order of `entryAt`). `gemvLog2Lanes c := if c < gemvTreeMinCols
  then 0 else reduceLog2Lanes`: one lane is the sequential fold from `0` (`gemvRowDot_of_lt`, via
  `treeReduce_zero_zero`), NumLean's order (the law against `Vector.tensorGemv` comes in s12); otherwise one
  group of 256 lanes and the halving tree (no second stage). Laws: `gemvLog2Lanes_of_lt`, `gemvLog2Lanes_of_le`,
  `gemvRowDot_of_lt`, `toVector_tensorGemv`.
- **The threshold `gemvTreeMinCols = 128`** (a literal, never queried). Measured with `measureThreshold`
  (printed by the test; Intel Iris Xe, `Float32`, median of five, each call with the readback of `y`, ms;
  "item" = one work item per row, "group" = one work-group per row):

  | rows × cols | 32 | 64 | 128 | 256 | 512 | 1024 | 4096 |
  |---|---|---|---|---|---|---|---|
  | 16, item / group | 0.44 / 0.39 | 0.51 / 0.38 | 0.68 / 0.38 | 0.94 / 0.39 | 1.54 / 0.40 | 2.72 / 0.42 | 6.53 / 0.22 |
  | 256, item / group | 0.21 / 0.21 | 0.28 / 0.28 | 0.34 / 0.28 | 0.46 / 0.21 | 0.48 / 0.18 | 0.76 / 0.17 | 2.46 / 0.26 |
  | 4096, item / group | 0.23 / 0.38 | 0.26 / 0.31 | 0.45 / 0.36 | 0.70 / 0.41 | 1.53 / 0.63 | 5.05 / 1.26 | 39.1 / 4.91 |

  With many rows the per-row work item wins up to 64 columns and loses from 128; with few rows the group wins
  from 32 on, where both are dominated by the fixed cost. 128 is the crossover of the many-row case (the 256
  suggested by the plan is on the safe side of it but leaves 128–255 columns 1.5–2× slower). The tests run
  5×127 (sequential) and 5×128 (tree).
- **Kernels** (`gemv.cl`, the options of `ring.cl`): arguments `(A, aoff, y, yoff, rtotal, rrank, rext, arstr, ystr,
  x, xoff, ctotal, crank, cext, acstr, xstr, alpha triple, beta triple)`: the row descriptor `(A rows, y)` then the
  column descriptor `(A columns, x)`, the element `(i, j)` of `A` at `aoff + Σ i·arstr + Σ j·acstr`.
  `gemv_short`: one work item per row, `acc = 0; acc = acc + A(i,j) * x(j)` in order, global size the rows
  (local NULL, or the test cap with the global size rounded up). `gemv_long`: one work-group per row, the
  virtual lanes `v = lid, lid + lsz, …` of `reduce.cl` (`acc_v` over `j = v, v + 256, …` from `0`), the halving
  tree in local memory, work item 0 writes. Both write `y(i) = alpha * acc + beta * y(i)` (`s_mul`, `s_mul`,
  `s_add`), `alpha`/`beta` dual (rule 2).
- **Extern** `numleanopencl_ring_gemv(n, inst, kind, lgL, alpha, beta, A, x, y, rowExtents, colExtents, aOff,
  aRowStrides, aColStrides, xOff, xStrides, yOff, yStrides)` (18 arguments; `y` owned, the rest borrowed). `lgL`
  is `gemvLog2Lanes c` from Lean (0 or 8, checked), so the kernel path and the logical body cannot disagree.
  The row descriptor and the column descriptor are each normalised by `numleanopencl_layout_read` (the
  column offsets of `A` relative to the row offset). Bounds: `y`'s layout; `A`'s largest offset (row maximum +
  column maximum) and `x`'s, only when there is a column. No row: `y`, no OpenCL call. No column: still one
  launch writing `alpha * 0 + beta * y`. More than 4 row axes: one launch per index of the outer row axes
  (rows are independent). More than 4 column axes: `A` is copied into a row-major `[rows, cols]` temporary and
  `x` into a contiguous one (`numleanopencl_layout_copy`, exact; 2 allocations), then the columns are one axis.
  `y` through `numleanopencl_buffer_unshare` (in place when exclusive and not `A`/`x`); host-view `A`/`x`
  uploaded to temporaries.
- **Lean.** `CLScalar.tensorGemvRaw` (`@[extern] unsafe`), `tensorGemvBuf` (`(OpenCL.Spec.tensorGemv …).data`,
  `implemented_by tensorGemvBufImpl`, which splits `amap`'s strides with `amap.stride.fst`/`.snd` as NumLean's
  `ArrayType.tensorGemvImpl`), `size_tensorGemvBuf`, `tensorGemvImpl`, the wrapper `CLScalar.tensorGemv`
  (`@[expose, implemented_by]`, body `OpenCL.Spec.tensorGemv` at `Ks := CLBuffer K`), `tensorGemv_eq` (`rfl`),
  `toHost_gemvRowDot` and `toHost_tensorGemv` (on the host, the same spec on the host data; from
  `map_treeReduce` and the data laws).
- **Counts** (exact in the tests; 0 syncs, 0 bytes down; the same for all four host/pending combinations of
  `alpha` and `beta`):

  | case | launches | allocations | bytes up |
  |---|---|---|---|
  | exclusive `y` | 1 | 0 | 0 |
  | shared `y` (original unchanged) | 1 | 1 | 0 |
  | host-view `y` / host-view `A` | 1 | 1 | `yn·e` / `an·e` |
  | rank-5 rows `(3,2,3,2,2)` without merges (host loop) | 3 | 0 | 0 |
  | rank-5 columns without merges, `A` 4×(3,2,3,2,2) column-major: pack | 1 + 12 + 3 | 2 | 0 |
  | no row (`0×7`) | 0 | 0 | 0 |
  | no column (`5×0`) | 1 | 0 | 0 |

- **Observations** (Intel Iris Xe, `lake test`, 2026-10-23; data `± (1 + k/1000)·2^e`, `e ∈ [-10, 10]`, some
  `-0`; `alpha = 1.37`, `beta = -0.625`, complex `⟨0.75, -1.25⟩`, `⟨-0.5, 0.375⟩`). All 168 comparisons with the
  host evaluation of `OpenCL.Spec.tensorGemv (Ks := Buffer K)` (21 shapes/layouts × 4 scalar combinations × 2
  types: 1×1, 17×33, 5×127, 5×128, 31×4096, 4096×31, 1000×1000, 1×10^6, 10^6×1, row-major and transposed `A`,
  strided `x`/`y`, rank-2 rows and columns, rank-5 rows and columns, 0×7, 5×0) are **bit-identical** (0
  mismatches, max 0 ulp; failing tolerance 2 ulp per component). Short rows are bit-identical to NumLean's
  sequential `ArrayType.tensorGemv` (checked). Long rows within `|gpu − seq| ≤ 2·γ(c+4)·(|α|·W_i + |β|·|y_i|) +
  (c+4)·(1+|α|)·2^-126` per component (`W_i = Σ_j |A(i,j)||x_j|`, moduli): observed relative differences ≤
  `6·10^-6` (31×4096), `≤ 5.2·10^-4` (`Float32` 1×10^6, bound factor 0.127), `≤ 10^-6` (1000×1000). Identical
  bits under the local-size caps 256, 64, 32, 1 (17×33, 31×4096, 1000×1000, both paths) and over 10 runs.

#### (f) `tensorGer`: three layouts over `rows ++ cols` (2026-10-23)

`ring_ger` in `opencl/ring.cl`, `numleanopencl_ring_ger` in `c/numleanopencl_ring.c`, `CLScalar.tensorGer` in
`NumLeanOpenCL/Data/Ring/Elementwise.lean` (`tensorGerRaw`/`Buf`/`Impl`, `size_tensorGerBuf`, `toVector_tensorGer`,
`toHost_tensorGer`; the logical body is `ArrayType.tensorGer` at `Ks := CLBuffer K`), tests in
`Tests/OpenCLTests/RingElementwise.lean` (`gerCase`).

- **Kernel.** `ring_ger(x, xoff, y, yoff, A, aoff, total, rank, ext, xstr, ystr, astr, alpha triple)`: one work
  item per element of the concatenated shape, `A[ai] = s_add(A[ai], s_mul(s_mul(alpha, x[xi]), y[yi]))`, i.e.
  `(alpha * x) * y` added to `A`, as in `Vector.tensorGer` (`Aij + alpha * x * y` parses `(alpha * x) * y`).
  `layout_offsets3` is the three-layout version of `layout_offsets`.
- **Descriptor** (built in Lean, `tensorGerBufImpl`): extents `layoutExtents rows ++ layoutExtents cols`; strides
  of `x`: `layoutStrides xmap` then zeros for the column axes; of `y`: zeros for the row axes then
  `layoutStrides ymap`; of `A`: the row strides of `amap.stride.fst` then the column strides of `amap.stride.snd`
  (as `tensorGemv`). The broadcast axes have stride 0, so they merge only with each other: the rule of
  `numleanopencl_layout_read` (`str[l][d] = str[l][d+1] * ext[d+1]` for every layout; `0 = 0 * e` holds, `0 = s * e`
  with `s != 0` does not) needed no change. A 17×33 row-major `A` stays rank 2 (1 launch).
- **`NUMLEANOPENCL_MAX_LAYOUTS` is 3** (`c/numleanopencl.h`); the layout struct grows by one offset and one
  stride row. **Build fix:** Lake did not trace `numleanopencl.h` for the `.c` objects (only for the embedded
  sources), so after the struct changed the objects of unchanged `.c` files stayed stale and the runtime
  mixed two struct layouts (the symptom was wrong results in `tensorScal`/`tensorSum`, not a crash). The
  `libNumLeanOpenCLNative` target in `lakefile.lean` now mixes the header's trace into every object.
- **C.** `numleanopencl_ring_ger(n, inst, kind, alpha, xs, ys, a, extents, xOff, xStrides, yOff, yStrides, aOff,
  aStrides)`: `a` owned, the rest borrowed. Three layouts through `numleanopencl_layout_read`; each layout's
  bounds are checked (internal panic); an empty shape (a zero extent in `rows` or `cols`) returns `a` with no
  OpenCL call; `a` goes through `numleanopencl_buffer_unshare` with `may_reuse = (xs != a && ys != a)`;
  host-view `xs`/`ys` are uploaded to temporaries released after the launches; `alpha` by
  `numleanopencl_scalar_set_args`. More than 4 axes after merging loop on the host
  (`numleanopencl_ring_launch`, shared with the other kernels).
- **Counts** (exact in the tests, Float32 and Complex32; `L` = 1, 3 for the rank-5 shape, 0 for an empty shape;
  always 0 syncs, 0 bytes down, 0 scalar transfers):

  | case | launches | allocations | bytes up |
  |---|---|---|---|
  | exclusive `A`, host or pending `alpha` | `L` | 0 | 0 |
  | shared `A` (original unchanged) | `L` | 1 | 0 |
  | host-view `A` | `L` | 1 | `m·e` |
  | host-view `x` and `y`, exclusive `A` | `L` | 2 | `(xn + yn)·e` |
  | empty shape | 0 | 0 | 0 |

- **Test shapes.** 1×1, 17×33, 1000×1000, rank-2 row and column groups (`h(4,5)` × `h(3,6)`), a column-major
  (transposed) `A`, strided `x` and `y`, a rank-5 shape with a column-major `A` (3 launches) and the empty shapes
  0×5 and 4×0; `alpha` host and pending.
- **Results** (Intel Iris Xe, `lake test`, 2026-10-23): all 36 reported `tensorGer` comparisons (9 cases × 2 alphas ×
  2 types) are **bit-identical** to `ArrayType.tensorGer` on `Buffer K` (0 mismatches, max 0 ulp; failing tolerance
  2 ulp per component); 10 runs on fresh exclusive operands give identical bits in every case. The Phase 4
  layout tests (`TensorTypeKernels`, `TensorTypeMatrix`, `TensorTypeCounts`) and all Phase 5 tests pass with
  `MAX_LAYOUTS = 3`.

#### (g) `tensorGemm`: the tiled local-memory kernel (2026-10-23)

`opencl/gemm.cl`, `c/numleanopencl_gemm.c` (`NUMLEANOPENCL_GEMM_TS` in the header), Lean
`NumLeanOpenCL/Data/Ring/Gemm.lean`, tests `Tests/OpenCLTests/RingGemm.lean` (group `RingGemm`).

- **No GPU spec.** Every output is `alpha * acc + beta * C[cmap (i, j)]` with `acc = 0; acc = acc + A[i, k] *
  B[k, j]` for `k = 0 … K-1` in index order: exactly `Vector.tensorGemm`, so the logical body of
  `CLScalar.tensorGemm` is NumLean's generic `ArrayType.tensorGemm` at `Ks := CLBuffer K`
  (`CLScalar.toVector_tensorGemm`, from `ArrayType.toVector_tensorGemm`).
- **Kernel** `gemm_tiled(A, aoff, a_i, a_k, B, boff, b_k, b_j, C, coff, c_i, c_j, I, J, K, alpha triple, beta
  triple)`, options of `ring.cl` plus `-DTS=<tile>`: `TS×TS` work-groups (dimension 0 `j`, dimension 1 `i`), one
  accumulator per work item. Per `k` tile it loads the `TS×TS` tiles of `A` and `B` into local memory
  (out-of-range positions load `0`), a barrier, then adds `A[i,k]*B[k,j]` only for the `k` of the tile below
  `K`, in increasing order, a barrier. Out-of-range positions are never added (`acc + 0·0` would turn `-0`
  into `+0`, `∞·0` is NaN), so the result does not depend on `TS`. Work items outside the output do not write.
  No register blocking: the GPU path already beats the CPU path by ~90× at `1024³` (below), so it is left to
  the Phase 6 benchmarks if GEMM performance matters there.
- **Tile size from the device.** `TS` is the largest power of two `≤ 16` with `TS² ≤ min(device max work-group
  size, test cap)` and `TS² ≤ CL_KERNEL_WORK_GROUP_SIZE` of the program built with it (halved otherwise); one
  cached program per `TS`. The test cap of (d) therefore selects the tile size: caps 256, 64, 32, 1 give
  `TS` = 16, 8, 4, 1.
- **Layouts.** Three axis groups, each normalised jointly by `numleanopencl_layout_read`: `is` (A, C), `js`
  (B, C), `ks` (A, B), offsets kept separately; the kernel takes one strided axis per group (0 axes: stride
  0), so transposed operands are just strides. A group that keeps more than one axis packs its operands
  into contiguous row-major temporaries with `numleanopencl_layout_copy` (data movement only): `A → [I, K]`,
  `B → [K, J]` (1 allocation and the copy launches each); `C → [I, J]` (1 allocation, copied in before and back
  after the kernel). An operand is packed if any of its groups is multi-axis (and `A`, `B` only when `K > 0`).
  The copy descriptors are not re-normalised: their launches are 1 up to 4 axes, else the product of the outer
  extents.
- **Extern** `numleanopencl_ring_gemm(n, inst, kind, alpha, beta, A, B, C, isExt, jsExt, ksExt, aOff, aIs, aKs,
  bOff, bKs, bJs, cOff, cIs, cJs)` (`C` owned, the rest borrowed; the strides of each operand split into its
  two groups with `stride.fst`/`.snd`, as NumLean's `ArrayType.tensorGemmImpl`). No output (`I·J = 0`): `C`, no
  OpenCL call. `K = 0`: one launch writing `alpha * 0 + beta * C`. Bounds of `C` always, of `A` and `B` when `K >
  0`. `C` through `numleanopencl_buffer_unshare` (in place when exclusive and not `A`/`B`); host-view `A`/`B`
  uploaded (nothing for an empty `A`). `alpha`, `beta` dual.
- **Counts** (exact in the tests; 0 syncs, 0 bytes down; all four host/pending combinations of `alpha`, `beta`):

  | case | launches | allocations | bytes up |
  |---|---|---|---|
  | exclusive `C` (row-major or transposed operands) | 1 | 0 | 0 |
  | shared `C` (original unchanged) | 1 | 1 | 0 |
  | host-view `C` / host-view `A` | 1 | 1 | `cn·e` / `an·e` |
  | host-view `A` with `K = 0` (empty `A`) | 1 | 0 | 0 |
  | `is = (2,3)`, column-major `C`: pack `A` and `C` | 1 + 1 + 2 (copy `A`, copy `C` in and back) | 2 | 0 |
  | `ks = (4,5)`, column-major `A`: pack `A` and `B` | 1 + 2 | 2 | 0 |
  | `5×0×7` (`K = 0`) | 1 | 0 | 0 |
  | `0×4×7` (no output) | 0 | 0 | 0 |

- **Observations** (Intel Iris Xe, `lake test`, 2026-10-23; data `± (1 + k/1000)·2^e`, `e ∈ [-10, 10]`, some
  `-0`; `alpha = 1.37`, `beta = -0.625`, complex `⟨0.75, -1.25⟩`, `⟨-0.5, 0.375⟩`). All 96 comparisons (12
  shapes/layouts × 4 scalar combinations × 2 types: `1×1×1`, `17×33×9`, `256³`, `1024³`, `5×0×7`, `0×4×7`,
  transposed `A`/`B`/`C` at `17×33×9` and `256³`, transposed `A`, the two pack paths, and `64×300×50` against a
  64-entry sample of the fold written out on the host) are **bit-identical** to NumLean's `ArrayType.tensorGemm`
  on `Buffer K` (0 mismatches, max 0 ulp; failing tolerance 2 ulp per component). The full host comparison is
  used at `1024³` too: the host GEMM takes 7.65 s (`Float32`) and 9.7 s (`Complex32`), 35 ms / 56 ms at `256³`.
  Identical bits under the caps 256, 64, 32, 1 (tile sizes 16, 8, 4, 1; at `17×33×9`, `256³` and the `is` pack
  path) and over 10 runs.
- **Performance indication for Phase 6:** `1024³` `Float32`, row-major, `TS = 16`, median of five on fresh
  exclusive `C` with a final sync (reading one element): **86.9 ms, 24.7 GFLOP/s**; the host
  `ArrayType.tensorGemm` takes 7.65 s at `1024³` (≈ 0.28 GFLOP/s), so the GPU path beats the CPU path by ~90×.

#### (h) `tensorScatterAdd`: ordered scatter-add without atomics (2026-10-23)

`opencl/scatter.cl`, `c/numleanopencl_scatter.c` (`numleanopencl_layout_injective` declared in the header),
Lean `NumLeanOpenCL/Data/Ring/Scatter.lean`, tests `Tests/OpenCLTests/RingScatter.lean` (group `RingScatter`).

- **Merged-code difference (NumLean @ 5c09e15).** The phase text says to build the inverse map "from the
  `LookupMap` table". NumLean's `TensorScatterAddOps.tensorScatterAdd` takes **affine layouts** instead:
  `srcMap : Layout shape h(n)` and `dstMap : Layout shape h(m)`, the latter possibly non-injective (stride-0 axes,
  overlapping strides), and no `LookupMap`. So the inverse map is built on the host from the destination
  *layout*. Logical body: NumLean's generic `ArrayType.tensorScatterAdd` at `Ks := CLBuffer K`, the ordered
  fold `Vector.tensorScatterAdd`: `dst[dstMap i] := dst[dstMap i] + src[srcMap i]` for `i` in the row-major
  order of the shape, `src` read from the original (`CLScalar.toVector_tensorScatterAdd`).
- **Injectivity test** (`numleanopencl_layout_injective`, on the destination layout of the descriptor `(src,
  dst)` normalised by `numleanopencl_layout_read`): sufficient, not necessary. No axis with stride 0 (every kept
  axis has extent ≥ 2), and with the axes sorted by increasing stride `s_1 ≤ s_2 ≤ …`,
  `s_{k+1} > Σ_{j≤k} (e_j − 1)·s_j` (each axis jumps past everything the smaller axes reach; overflow counts as
  not injective). Rank 0 (one index) passes. Contiguous, strided, transposed and rank-5 row/column-major
  layouts pass; broadcasts (stride 0) and `(i, j) ↦ i + j` (strides `(1, 1)`) do not.
- **Fast path** (injective): `scatter_injective(src, soff, dst, doff, total, rank, ext, sstr, dstr)` through
  `numleanopencl_ring_launch` (the ring argument order, the host loop beyond `MAX_RANK`, the local-size cap):
  one work item per index, `dst[d] = dst[d] + src[s]`. Nothing uploaded.
- **CSR path** (otherwise), built on the host with no OpenCL call: an odometer over the normalised descriptor
  gives the source and destination offsets of every index in row-major order; a counting sort by destination
  (counts over the `m` destination elements, then cursors) gives, stably in that order:
  `dests[w]` the touched destinations in increasing order (`ndest` of them), `starts[w] … starts[w+1]` the range
  of destination `w` (`ndest + 1` entries), `offs[t]` the source element offsets (`total` entries), all `ulong`.
  O(total + m) host work and memory. The three arrays are uploaded with `CL_MEM_COPY_HOST_PTR` (no write command,
  no sync), released after the launch. `scatter_csr(src, dst, dests, starts, offs, ndest)`: work item `w` does `acc
  = dst[dests[w]]; for t in its range: acc = acc + src[offs[t]]; dst[dests[w]] = acc`, exactly the ordered fold
  restricted to that destination. Every destination is written by one work item. No atomics.
- **Ownership.** `src` borrowed, `dst` consumed through `numleanopencl_buffer_unshare`: in place when exclusive
  and not `src`; when `src` and `dst` are the same object (`tensorScatterAdd x … x …`), `dst` is copied first so
  that `src` stays the original, as in the spec. Host-view `src` uploaded to a temporary. An empty shape: `dst`,
  no OpenCL call. Bounds of both layouts checked (internal panic).
- **Counts** (exact in the tests; 0 syncs, 0 bytes down):

  | case | launches | allocations | bytes up |
  |---|---|---|---|
  | fast path, exclusive `dst` | `L` (1; rank 5 without merges: 3) | 0 | 0 |
  | CSR path, exclusive `dst` | 1 | 3 (`dests`, `starts`, `offs`) | `8·(2·ndest + 1 + N)` |
  | shared `dst` (original unchanged) | as above | + 1 | as above |
  | host-view `dst` | as above | + 1 | + `m·e` |
  | `src` and `dst` the same tensor (31 elements into one) | 1 | 3 + 1 (copy of `dst`) | `8·(2 + 1 + 31)` |
  | empty shape | 0 | 0 | 0 |

- **Observations** (Intel Iris Xe, `lake test`, 2026-10-23; data `± (1 + k/1000)·2^e`, some `-0`). All 116
  comparisons (`Float32`, `Complex32`; exclusive, shared and host-view `dst`; contiguous and all-into-one at `n = 0,
  1, 31, 4096, 10^6` (all-into-one at `n = 1` is one index, the fast path), strided, transposed 5×7, rank 5,
  row and column sums of 4×6 and 1000×1000, diagonals `(i, j) ↦ i + j` of 50×50 and 1000×1000, `src = dst`) are
  **asserted bit for bit** equal to NumLean's ordered `ArrayType.tensorScatterAdd` on `Buffer K` (0 mismatches).
  10 runs give identical bits. **Host CSR time at `10^6`** (all into one destination, `m = 10^6`): the call takes
  36–38 ms without a sync, of which the host construction (offsets, counting sort) is 20–25 ms and the uploads
  (16 MB) and enqueue about 6 ms (measured with temporary timers in C, removed); the fast path call is 0.13 ms. A
  single destination of 10^6 sources is one work item adding sequentially (the spec's order), which is the
  worst case for the device.

#### (i) The instances `TensorRingOps (CLBuffer K) KCL` and `TensorScatterAddOps (CLBuffer K) KCL` (2026-10-23)

`NumLeanOpenCL/Data/Ring/Instances.lean` (imported by the aggregator `Data/Ring.lean`), tests in
`Tests/OpenCLTests/RingInstance.lean` (group `RingInstance`).

- **Instances.** `NumLean.instTensorRingOpsCLBuffer` (the nine fields are `CLScalar.tensorSum`, `tensorAxpy`,
  `tensorAxpySelf`, `tensorScal`, `tensorDot`, `tensorMul`, `tensorGemv`, `tensorGer`, `tensorGemm`) and
  `NumLean.instTensorScatterAddOpsCLBuffer` (`CLScalar.tensorScatterAdd`), both at default priority with the
  binders of `instTensorTypeCLBuffer` plus `[RingOps K] [Star K] [RingOps KCL] [Star KCL] [CLRingScalar K KCL]`. They
  win over NumLean's low-priority `instTensorRingOpsOfArrayType`/`instTensorScatterAddOpsOfArrayType`. No
  `LawfulTensorRingOps` instance (floating-point sums are not the exact ones); the laws are the wrappers'
  refinement lemmas.
- **Selection** (build-time `run_cmd`s, head constant of the instance found, as `TensorTypeInstance`): both classes
  at `(CLBuffer Float32) CLFloat32` and `(CLBuffer Complex32) CLComplex32` resolve to the new instances; the control
  `Buffer Float32` resolves to the generic ones (checked by name, so the check can tell them apart). The `#synth`
  output is printed. `instanceHead` is shared from `OpenCLTests.TensorTypeInstance` (a second definition of it in
  the root namespace clashes at import).
- **Class path.** Each method is called through the class, under `[TensorRingOps Ks K]`/`[TensorScatterAddOps Ks K]`
  binders (`viaSum`, …), because the methods do not elaborate directly at a concrete storage. For both scalar types
  the result is bit-identical to the wrapper on the same fresh operands, and the counters are exactly those of
  the wrapper (0 syncs, 0 bytes up and down, 0 scalar transfers in all rows):

  | method (4096-vectors; 17×33 matrices; 17×33×9 gemm) | launches | allocations |
  |---|---|---|
  | `tensorAxpy`, `tensorScal`, `tensorMul`, `tensorAxpySelf` (halves of 8192) | 1 | 0 |
  | `tensorGemv`, `tensorGer`, `tensorGemm` | 1 | 0 |
  | `tensorScatterAdd` (injective destination) | 1 | 0 |
  | `tensorSum`, `tensorDot` | 2 | 2 |

- **Smoke** (`(CL Float32)^[4096]`, exclusive operand): NumLean's `x + y`, `x - y`, `(2 : CLFloat32) • x` and `Axpy.axpy 3 x y`
  are each 1 launch, 0 allocations, 0 syncs, and equal the host evaluation bitwise (`instAdd` is `tensorAxpy 1 y x`
  with the operands swapped so that the left operand is mutated).
- **Generated C** (scratch `/tmp/ring_probe2/Probe.lean`, outside the repository, `lake env lean --stdin -c`): the four
  functions `TensorRingOps.tensorAxpy`, `tensorSum`, `tensorGemm` and `TensorScatterAddOps.tensorScatterAdd` at
  `Ks := CLBuffer Float32` on `(CL Float32)^[…]` compile to the wrapper `…Impl` specialised at the call (the class
  dictionary is gone: no `lean_apply`, 0 in the whole file) with the descriptor building (extents, offsets and
  strides as `USize` arrays, an `Array.mapMUnsafe` over the rank entries) and exactly one extern call each:
  `numleanopencl_ring_axpy`, `numleanopencl_ring_sum`, `numleanopencl_ring_gemm`, `numleanopencl_ring_scatter_add`. No
  per-element loop, no `ugetImpl`/`of_elem`/`push_elem` on the data.

#### (j) Host-image laws (2026-10-23)

`NumLeanOpenCL/Data/Ring/Laws.lean` (imported by the aggregator). From the data laws of `CLRingScalar` (`toHost_add`,
`toHost_mul`, `toHost_zero`, `toHost_star`) the host image of each device operation is NumLean's generic
operation on the host images. With `h = Tensor.toHost (X := K)`, all generic in `K`/`KCL` with
`[HasDefaultFlatRepr K (Buffer K)]`, stated at `Ks := Buffer K`, nothing about floating point:

| theorem | statement |
|---|---|
| `CLScalar.toHost_tensorScal` | `h (tensorScal a xs xmap hx) = ArrayType.tensorScal (toHost a) (h xs) xmap hx` |
| `CLScalar.toHost_tensorAxpy` | `… = ArrayType.tensorAxpy (toHost a) (h xs) xmap (h ys) ymap hy` |
| `CLScalar.toHost_tensorAxpySelf` | `… = ArrayType.tensorAxpySelf (toHost a) (h d) srcMap dstMap hd hdisj` |
| `CLScalar.toHost_tensorMul` | `… = ArrayType.tensorMul (h xs) xmap (h ys) ymap hy` |
| `CLScalar.toHost_tensorGer` | `… = ArrayType.tensorGer (toHost alpha) (h x) xmap (h y) ymap (h A) amap hamap` |
| `CLScalar.toHost_tensorScatterAdd` | `… = ArrayType.tensorScatterAdd (h src) srcMap (h dst) dstMap` |

The first five were proved with the operations in `Data/Ring/Elementwise.lean` (through `toVector_*`, which use
`Vector.getElem_tensor*` and the data laws); `toHost_tensorScatterAdd` is new. `tensorSum`/`tensorDot`
(`toHost_tensorSum`/`toHost_tensorDot` in `Reduce.lean`), `tensorGemv` (`toHost_tensorGemv`) and `tensorGemm`
(`toVector_tensorGemm`) have theirs next to the operation. Helper lemmas in `Laws.lean`:
`Tensor.Layout.map_vector_map` and `map₂_vector_map` (`Layout.map`/`Layout.map₂` commute with an elementwise map `φ`
when the update does: `φ (f i x) = g i (φ x)`; `map₂` needs the injective, disjoint layouts of the operation);
`Vector.map_tensorScatterAddAt` and `Vector.map_tensorScatterAdd` (the ordered scatter fold, read per destination
through NumLean's `get_tensorScatterAdd`, commutes with a map preserving `+`; an induction over the fold list).
`example`s at `Float32` (`CLFloat32`) and `Complex32` (`CLComplex32`) instantiate the six statements above (one `example` for
each type, 12 in all). The build-time audit (`ringTarget`) covers the module: only `propext`, `Classical.choice`, `Quot.sound`.

#### (k) Host-image laws for the reductions, GEMV and GEMM; short-row GEMV is NumLean's GEMV (2026-10-23)

`NumLeanOpenCL/Data/Ring/LawsReduce.lean` (imported by the `Data/Ring.lean` aggregator) and a new section of
`NumLeanOpenCL/Spec/Reduce.lean`. Everything is about the logical bodies; nothing about floats.

| law | where | statement |
|---|---|---|
| `CLScalar.toHost_tensorSum` | `Ring/Reduce.lean` (s5) | `toHost (tensorSum xs xmap) = OpenCL.Spec.tensorSum (Ks := Buffer K) (Tensor.toHost xs) xmap` (from `map_tensorSum`, i.e. `map_treeReduce`, and `CLRingScalar.toHost_zero`/`toHost_add`) |
| `CLScalar.toHost_tensorDot` | `Ring/Reduce.lean` (s5) | the same for `tensorDot` (`map_tensorDot`, with `toHost_mul` and `toHost_star`) |
| `CLScalar.toHost_tensorGemv` | `Ring/Gemv.lean` (s6) | `Tensor.toHost (tensorGemv …) = OpenCL.Spec.tensorGemv (Ks := Buffer K) (toHost alpha) (toHost beta) …` (via `toHost_gemvRowDot`, `map_treeReduce`) |
| `CLScalar.toHost_tensorGemm` | `Ring/LawsReduce.lean` | `Tensor.toHost (tensorGemm …) = ArrayType.tensorGemm (Ks := Buffer K) (toHost alpha) (toHost beta) …` |
| `Vector.map_tensorGemm` | `Ring/LawsReduce.lean` | `Vector.tensorGemm` commutes with any `φ` preserving `0`, `+`, `*` (`Fold.fold` → `List.foldl` by `LawfulFold.fold_eq_foldl`, then `Vector.map_list_foldl`; per output through `Layout.map_vector_map` of (j)) |
| `OpenCL.Spec.tensorGemv_eq_of_lt` | `Ring/LawsReduce.lean` | `cols.numel < gemvTreeMinCols → OpenCL.Spec.tensorGemv … = ArrayType.tensorGemv …`, in every storage (`gemvRowDot_eq_fold_of_lt`: one lane is `treeReduce_zero_zero`, and the order lemma below) |
| `OpenCL.Spec.entries_zeroRange_map_val`, `entries_zeroRange_map_ofEntry` | `Spec/Reduce.lean` | `(NumLean.entries (0...ns)).map ofEntry = List.ofFn (FinHTuple.equivFin ns).symm`: NumLean's range enumeration is the row-major `fromFin` order (induction on the profile: `rcoNativeEntries_zero_nat_map_val` for a leaf, `List.ofFn_mul` and `finProdFinEquiv` for a product) |
| `OpenCL.Spec.foldl_entries_zeroRange`, `fin_foldl_eq_foldl_ofFn` | `Spec/Reduce.lean` | `Fin.foldl ns.numel (fun acc j => g acc (fromFin j)) z = (entries (0...ns)).foldl (fun acc a => g acc (ofEntry a)) z` |

**Short-row GEMV is bitwise NumLean's GEMV on an IEEE device.** By `tensorGemv_eq_of_lt` (with
`CLScalar.tensorGemv_eq`) the logical body of the device GEMV for rows of fewer than 128 columns is NumLean's
`ArrayType.tensorGemv` on device scalars, and by `toHost_tensorGemv` its host image is the same GEMV on
`Buffer K`; the kernel `gemv_short` performs exactly these operations, so with the float-semantics assumption
of Settled in Phase 2 (f) the bits are NumLean's (which the `RingGemv` tests also observe). `example`s at
`Float32`/`CLFloat32` and `Complex32`/`CLComplex32` instantiate `toHost_tensorSum`, `toHost_tensorDot`,
`toHost_tensorGemv`, `toHost_tensorGemm` and `tensorGemv_eq_of_lt` (on `Buffer Float32` with 17 columns, on
`Buffer Complex32` with columns `(3, 5)`, and on `CLBuffer Float32` through `CLScalar.tensorGemv_eq`). The audit
(`ringTarget`, `specTarget`) passes: only `propext`, `Classical.choice`, `Quot.sound`.

#### (l) The phase-wide test matrix through the instances (2026-10-23)

`Tests/OpenCLTests/RingMatrix.lean` (group `RingMatrix`). All ten operations are called through
`TensorRingOps`/`TensorScatterAddOps` (`OpenCLTests.RingInstance.viaSum`, …, under class binders, instantiated at
`Ks := CLBuffer K`, so the instances of (i) are the ones used; a per-element path would show as a wrong launch
count), for `Float32` and `Complex32`. For development, `NUMLEAN_TEST_ONLY=RingMatrix lake test` runs one group
(`runGroup` in `Tests.lean`).

- **Sizes.** `n = 0, 1, 31, 4096, 10^6` for `scal`, `axpy`, `mul`, `sum`, `dot`, `scatterAdd` (into an injective and into
  a constant destination, i.e. the fast and the CSR path) and `axpySelf` (the two halves of `2n`). `gemv`: 1×1,
  17×33, 5×127, 5×128, 31×4096, 4096×31, 1000×1000, each row-major and transposed. `ger`: 1×1, 17×33, 1000×1000, both
  orientations. `gemm`: 1×1×1, 17×33×9 in all 8 row/column-major combinations of `A`, `B`, `C`, 256³ (all row-major,
  all transposed), and 1024³ row-major, **sampled**: 10 entries (corners and interior) against the fold
  `alpha·(Σₖ aᵢₖ bₖⱼ) + beta·cᵢⱼ` written out on the host (the full host GEMM takes seconds), plus 10 runs.
- **Random layouts** (builders of `TensorTypeMatrix`, fixed seeds 11 and 12): per rank 1–4 two injective and two
  broadcast `vectorRand` cases (each runs `scal`, `axpy`, `mul`, `sum`, `dot` and two `scatterAdd`s: injective and
  general destination, the latter broadcasting when asked, which takes the CSR path), `selfRand` (`axpySelf` on
  interleaved ranges and blocks, source broadcasting or not), empty shapes (ranks 1–3 and a self pair), ranks 5 and 6
  (host loop), and `matrixRand` (`ger`, `gemv` and `gemm` on random row, column and inner shapes of rank 1–2 whose
  operands are flattened row- or column-major: transposed, offsets, strides 1–2, `x`/`y` broadcast), long rows (120–300
  columns, the tree of `gemv`), empty rows or columns, and the host loop and packing (3+2 and 3+3 axes).
- **Scalars.** Host (`toDevice`) and pending (`x[0]` of a device tensor) for `scal`, `axpy`, `axpySelf`, `ger`;
  all four host/pending combinations of `alpha`, `beta` for `gemv` and `gemm`. The reference uses the host value of
  each scalar.
- **Against the logical body.** `scal`, `axpy`, `axpySelf`, `mul`, `ger`, `gemm`, `scatterAdd`: NumLean's generic
  operation on `Buffer K` (the class path at `Ks := Buffer K`); `sum`, `dot`, `gemv`: `OpenCL.Spec.*` on the host data.
  Failing tolerance 2 ulp per component; `scatterAdd` asserted bit for bit. **Observed on the Iris Xe: 1288
  comparisons, 0 with a bitwise mismatch, max 0 ulp** (all kernels are bit-identical to the host evaluation).
- **Sanity against NumLean's sequential results** (`instTensorRingOpsOfArrayType` on `Buffer K`) for `sum`, `dot`,
  `gemv`: the a-priori bounds of (d) and (e) (`2·γ(N+2)·W`, `2·γ(c+4)(|α|W + |β||y|)`; short GEMV rows bit-identical);
  all pass. `gemm` and the elementwise operations have NumLean's order, so their reference is the sequential one.
- **Determinism** (hard): every case runs 10 times on fresh exclusive operands with identical downloaded bits;
  `sum`, `dot`, `gemv` and `gemm` also under the local-size caps 256, 64, 32, 1 (identical bits).
- **Traffic.** Every call through the class has 0 syncs, 0 bytes down, 0 scalar transfers, and (operands on the
  device, exclusive output) 0 bytes up except the CSR tables of a scatter into a non-injective destination;
  `scal`, `axpy`, `axpySelf`, `mul`, `ger` have exactly the launches the layouts predict (`expectLaunches`: 1; the
  product of the outer extents beyond rank 4; 0 for an empty shape); `sum`/`dot` launch iff the shape is non-empty.
  `tensorScal (tensorSum x) y` and `tensorScal (tensorDot x y) z`: 3 launches, 0 syncs, 0 bytes up or down before
  the readback, which is exactly 1 sync and `n·e` bytes down.
- **Run time** (local device, `lake test`): the group takes about 60–95 s (the host references dominate: the
  1000×1000 and 10^6 spec evaluations, 256³ host GEMMs), the whole suite a few minutes more.

#### Phase 5 closing summary (2026-10-23)

**API as built** (namespace `NumLean`, `CLScalar.*` for the wrappers; C in `c/numleanopencl_ring.c`,
`_gemm.c`, `_scatter.c`; each wrapper is `@[expose, implemented_by]` a safe `…Impl` over a `…Buf` over an
`@[extern] unsafe …Raw`):

| module | wrapper | extern / kernel | logical body | laws |
|---|---|---|---|---|
| `Ring/Basic` | class `CLRingScalar K KCL` (dual scalar arguments) | none | none | data laws `toHost_add`, `toHost_star`, … |
| `Ring/Elementwise` | `tensorScal`, `tensorAxpy` | `numleanopencl_ring_scal`/`_axpy`; `ring_scal`, `ring_axpy` | `ArrayType.*` | `toHost_*`, `toVector_*`, `size_*Buf` |
| `Ring/Elementwise` | `tensorAxpySelf`, `tensorMul` | `…_axpy_self`/`_mul`; `ring_axpy_self`, `ring_mul` | `ArrayType.*` | same |
| `Ring/Elementwise` | `tensorGer` | `…_ger`; `ring_ger` (3 layouts) | `ArrayType.tensorGer` | same |
| `Ring/Reduce` | `tensorSum`, `tensorDot` | `…_sum`/`_dot`; `reduce_sum_stage1`, `reduce_dot_stage1`, `reduce_stage2` | `OpenCL.Spec.tensorSum`/`tensorDot` | `toHost_tensorSum`/`tensorDot` |
| `Ring/Gemv` | `tensorGemv` | `…_gemv`; `gemv_short`, `gemv_long` | `OpenCL.Spec.tensorGemv` | `toHost_tensorGemv`, `Spec.tensorGemv_eq_of_lt` |
| `Ring/Gemm` | `tensorGemm` | `…_gemm`; `gemm_tiled` | `ArrayType.tensorGemm` | `toVector_tensorGemm`, `toHost_tensorGemm` |
| `Ring/Scatter` | `tensorScatterAdd` | `…_scatter_add`; `scatter_injective`, `scatter_csr` | `ArrayType.tensorScatterAdd` | `toVector_tensorScatterAdd`, `toHost_tensorScatterAdd` |
| `Ring/Instances` | `instTensorRingOpsCLBuffer`, `instTensorScatterAddOpsCLBuffer` | none | the wrappers | no `LawfulTensorRingOps` instance |
| `Spec/Reduce`, `ReduceSum`, `Gemv` | `treeReduce`, `treeSum`, `Spec.tensorSum`/`tensorDot`/`tensorGemv` | none | | tree laws, `treeReduce_eq_sum`, order lemmas ((a), (k)) |
| `Ring/Laws`, `LawsReduce` | | | | host-image laws and examples ((j), (k)) |

**What each operation counts** (exact in the tests; operands on the device; all 0 syncs, 0 bytes down, 0 scalar
transfers; `L` = launches, 1 for at most 4 axes after merging, else the product of the outer extents; an empty
output shape costs nothing):

| operation | launches | allocations | bytes up |
|---|---|---|---|
| `scal`, `axpy`, `axpySelf`, `mul`, `ger`, exclusive output | `L` | 0 | 0 |
| same, shared output (original intact) / host-view output | `L` | 1 / 1 | 0 / output bytes |
| same, host-view `x`/`y` | `L` | +1 each | their bytes |
| `sum`, `dot` | 2 | 2 (partials, result) | 0 |
| `gemv`, exclusive `y` | 1 | 0 | 0 |
| `gemm`, exclusive `C` | 1 | 0 | 0 |
| `gemm`/`gemv` with a packed operand (a group with several axes) | + the copy's launches | +1 per packed operand | 0 |
| `scatterAdd`, injective destination (fast path) | `L` | 0 | 0 |
| `scatterAdd`, CSR path | 1 | 3 | `8·(2·ndest + 1 + N)` |

A pending scalar argument adds nothing; a host scalar argument is passed by value, so `tensorScal 2 x` uploads 0
bytes. `tensorScal (tensorSum x) y` is 3 launches, 2 allocations, 0 syncs and 0 bytes up before the readback.

**Kernel design.**
- *Elementwise* (`ring.cl`): one work item per element, global size = element count, offsets from
  `layout_offsets`/`layout_offsets3` over the normalised descriptor of Phase 4; no dependence on the local size.
- *Reductions*: the two-stage tree with virtual lanes (below), 64 groups of 256 lanes plus one stage-2 group.
- *GEMV* (`gemv.cl`): rows of fewer than `gemvTreeMinCols = 128` columns run one work item per row with the
  sequential fold (`gemv_short`, bit-identical to NumLean's GEMV); longer rows run one work-group per row with
  the tree (`gemv_long`). Lean passes `gemvLog2Lanes c` so the kernel cannot disagree with the logical body.
- *GEMM* (`gemm.cl`): `TS×TS` work-groups (`TS` the largest power of two ≤ 16 the device allows), one
  accumulator per work item, tiles of `A` and `B` in local memory, `k` added in increasing order only below `K`
  (so the bits do not depend on `TS`); written as `alpha*acc + beta*C`. Operands are packed with
  `numleanopencl_layout_copy` when a group keeps several axes; `C` is copied back.
- *Scatter-add* (`scatter.cl`): if the destination layout is provably injective (a sufficient test on the
  sorted strides) one elementwise launch; else a host-built CSR by destination (counting sort, stable in source
  order; arrays `dests`, `starts`, `offs`), uploaded per call, then one work item per touched destination
  running `acc = dst[d]; acc = acc + src[off]` in order. No atomics.
- Common: `FP_CONTRACT OFF`, no fast-math, no atomics; outputs through `numleanopencl_buffer_unshare`.

**The reduction tree (exit criterion; full definition in (a)).** `lanes P = L·G` with `L = 2^reduceLog2Lanes =
256` and `G = 2^reduceLog2Groups = 64`, so `P = 16384`. Lane `p = g·L + l` sums `0 + f p + f (p+P) + …` in
increasing order (`laneSum`); a group is `halvingTree 8` of its lanes (`buf[i] = buf[i] + buf[i+s]`,
`s = 128 … 1`); the result is `halvingTree 6` of the 64 group sums: `treeReduce 8 6 N f`. Kernel mapping: stage 1
= `G` work-groups, work item `l` runs the virtual lanes `l, l+S, …`; stage 2 = one group over the partials.
It is proved to be a permutation and reassociation of the sum (`treeReduce_eq_sum`), reduces to the
sequential fold with one lane and one group (`treeReduce_zero_zero`), and the GEMV long rows use the same tree
over `c` columns.

**Tolerances (failing tests).** 2 ulp per component against the logical body for every operation (`scatterAdd`
bit for bit). Sanity against NumLean's sequential host results: `sum`/`dot`: `|gpu − seq| ≤ 2·γ(N+2)·W +
(N+2)·2^-126`; `gemv` long rows: `2·γ(c+4)·(|α|W_i + |β||y_i|) + (c+4)(1+|α|)2^-126`; short GEMV rows,
`axpy`, `scal`, `mul`, `ger`, `axpySelf`, `gemm` and `scatterAdd` are NumLean's order, so they are bit-identical.
Observed worst relative differences: 4·10⁻⁵ (sum 10⁶), 1.5·10⁻⁴ (complex dot 10⁶), 5.2·10⁻⁴ (GEMV 1×10⁶), each
at about 0.127 of the bound.

**Bitwise report on the Iris Xe.** Phase matrix (`RingMatrix`): 1288 comparisons with the logical body, 0 with a
bitwise mismatch, max 0 ulp. Per-step reports: 189 (elementwise), 46 (reductions), 168 (GEMV), 36 (GER), 96
(GEMM), 116 (scatter): all bit-identical. Determinism: 10 runs identical everywhere; `sum`, `dot`, `gemv`,
`gemm` also identical under local-size caps 256, 64, 32, 1.

**Timings.** `Float32`: `tensorSum` + readback at 10⁶ 1.9 ms, `tensorDot` 2.2 ms; GEMM at 1024³ 86.9 ms,
**24.7 GFLOP/s** (tile 16, no register blocking) against 7.65 s (0.28 GFLOP/s) for the host GEMM, about 90×;
scatter CSR host construction at 10⁶ into one destination 20–25 ms (36–38 ms per call), the injective fast
path 0.13 ms. The GEMV threshold measurement is in (e).

**Findings.**
- **`LookupMap` vs `Layout`.** The phase text planned the inverse map from a `LookupMap` table; NumLean's
  `TensorScatterAddOps.tensorScatterAdd` takes affine layouts, and the destination layout may be non-injective.
  The CSR is built from the destination layout, and the fast path needs only an injectivity test (h).
- **No lawful float instance.** `LawfulTensorRingOps` would need the exact-sum laws, which float rounding
  and the tree order break, so no such instance is declared; the wrappers carry host-image laws
  (`toHost_*`) and order lemmas instead, and nothing states a law about floating-point arithmetic.
- A lake detail: the header `numleanopencl.h` must be in the trace of every native object (`lakefile.lean`),
  or changing `MAX_LAYOUTS` leaves stale objects.
- Elementwise and reduction wrappers take the class path with the dictionary erased; the generated C is one
  extern call (i).

**Exit-criterion check.** All nine ring operations and `tensorScatterAdd` run as kernels (counters of
`RingMatrix`/`RingInstance` show 1 or 2 launches, no per-element path); the reduction tree is recorded above and
in (a); the laws are proved (the grep of `NumLeanOpenCL`, `Tests` and `Tests.lean` for the forbidden proof-escape
patterns finds nothing; the build-time audit covers `NumLeanOpenCL.Data.CLBuffer`,
`.Scalar`, `.Tensor`, `NumLeanOpenCL.Data.Ring` and `NumLeanOpenCL.Spec` and finds only `propext`,
`Classical.choice`, `Quot.sound`); determinism checks and tests are green; `lake build NumLeanOpenCL tests` and
`lake test` pass without new warnings.

**Carried to Phase 6.**
- Benchmarks: GEMM at 1024³ `Float32` is 24.7 GFLOP/s with tile 16 and no register blocking, about 90× the
  host GEMM (measured in (g)); record it again with the Phase 6 method, and note register blocking as the
  known next optimisation if the numbers are wanted higher. The scatter CSR path costs 36–38 ms per call at
  10⁶ into one destination (host construction dominates); the injective fast path is 0.13 ms.
- End-to-end checks can rely on `instTensorRingOpsCLBuffer`/`instTensorScatterAddOpsCLBuffer` (class path
  verified in `RingInstance`/`RingMatrix`); `NUMLEAN_TEST_ONLY=<group> lake test` runs one test group.
- `README.md` and `NUMLEAN_GAPS.md` must keep: no `LawfulTensorRingOps` instance (float sums are not exact),
  scatter-add from layouts instead of a `LookupMap`, and which operations pack operands or loop on the host
  (more than 4 axes after merging; counts in the table above).
- `ofFn` and `View.extract` are still per-element paths.

## Phase 6: End to end, benchmarks, documentation [done]

- The NumLean tensor algebra on GPU tensors, through the normal API only: `x + y`, `x - y`,
  `a • x`, `-x`, `Axpy.axpy`, `inner (CL Float32) x y`, `‖x‖` (`rnorm`), `matVecMul`, `matMul`,
  `gather`, `scatterAdd`, slices. Check each result against the same expression on
  `Float32^[n]` (tolerance for reductions, exact otherwise), and check its sync count. Example
  program `Examples/PowerIteration.lean`: power iteration on `(CL Float32)^[n]` with the
  normalization through device scalars, one sync per reported iterate.
- Benchmarks (`Benchmarks/`, compiled executable): axpy, dot, gemv and gemm on `(CL Float32)^[n]`
  against NumLean's `Float32^[n]`. Sizes: `n = 4096, 10^6, 10^7`; GEMM `256, 1024, 2048`. Device
  time comes from queue profiling events; wall time includes a final readback. Record the numbers
  here, with date, machine, method and GEMM GFLOP/s. There is no hard threshold, but GEMM at 1024
  must beat the CPU path. If it does not, record why.
- `README.md`: setup (OpenCL ICD, `NUMLEAN_OPENCL_DEVICE`), the design rules in
  short, the API (`CL`, `CLBuffer`, `toHost`/`ofHost`), which operations run as kernels and
  which fall back to per-element device access (and should be avoided), the sync model and the
  counters.
- `NUMLEAN_GAPS.md`: everything NumLean lacked or made awkward (e.g. a vectorized element-wise
  `map` hook, device-scalar-friendly binders), each with a suggested API.
- Audit: no axioms, no `sorry`. Every `CLBuffer`/device-scalar function that runs is an extern or
  `implemented_by`. No floating-point atomics in `opencl/`. `FP_CONTRACT OFF` in every source.

Exit criterion: the end-to-end tests, example and benchmarks build and run, numbers and gaps
recorded, README written.

### Settled in Phase 6

#### (a) End-to-end vector algebra (2026-10-23)

`Tests/OpenCLTests/EndToEnd.lean` (group `EndToEnd`; `NUMLEAN_TEST_ONLY=EndToEnd lake test` runs it in about 20 s).
Only NumLean's operators are applied to `(CL Float32)^[n]`: no `CLScalar.*`, no `TensorRingOps.*`, no `via*`. Five
device operands `x y z w v` (seeds 0, 1000, …, 4000) are uploaded from `Float32^[n]` made with `Tensor.ofFn`;
data are `±(1 + k/1000)·2^e` (`e ∈ [-10, 10]`), `-0`, a subnormal every few entries and some `±2^±30`. Sizes
`n = 0, 1, 31, 4096, 10^6`. Each expression is evaluated inside the counted action on exclusive operands (taken
out of an `IO.Ref` with `modifyGet`), then read back; every case is run twice on fresh operands.

**Tolerances.** Elementwise expressions, and the tensor part of the compound ones (host expression evaluated with
the value of the device scalar, recomputed and read outside the counted region): bit for bit, any mismatch
fails (0 mismatches everywhere, subnormals included: the Iris Xe keeps denormals). `inner`: `|gpu − seq| ≤
2·γ(N+2)·W + (N+2)·2^-126`, `W = Σ|xᵢyᵢ|`, against NumLean's sequential `inner Float32 xH yH`. `rnorm`: with `d̂`
the device dot, `d` the sequential one, `r̂ = sqrt_dev d̂`, `r = sqrt d`: `|r̂ − r| ≤ |√d̂ − √d| + (device sqrt:
5 ulp of Phase 2) + (host sqrt: 2^-24 relative)`, and `|√d̂ − √d| = |d̂ − d|/(√d̂ + √d) ≤ B/(r̂ + r)` with `B` the
dot bound (`W = Σxᵢ²`). Checked bound: `B/(r̂ + r) + 7·2^-23·max(r̂, r) + 2^-148` (equality when `r̂ = r = 0`),
plus `r̂` within 5 ulp of the host `sqrt` of the device dot. `(rnorm x)⁻¹` is checked within 3 ulp of the host
`(r̂)⁻¹` (division is not correctly rounded on the device, 2.5 ulp by the OpenCL spec). Bitwise comparison and ulp
distance of the reductions are printed, not checked.

**Observed table** (Iris Xe; operands on the device and exclusive; all rows have 0 syncs, 0 bytes down, 0 scalar
transfers and 0 bytes up before the readback; for `n = 0` every row is all zero, also the readback):

| expression | launches | allocations | readback (tensor) | tolerance | observed |
|---|---|---|---|---|---|
| `x + y`, `x - y` | 1 | 0 | 1 sync, `4n` down | bitwise | 0 mismatches |
| `a • x`, `a` a literal or `toDevice` | 1 | 0 | 1 sync | bitwise | 0 |
| `-x` (`-1` is a host scalar) | 1 | 0 | 1 sync | bitwise | 0 |
| `Axpy.axpy a x y`, host `a` | 1 | 0 | 1 sync | bitwise | 0 |
| `v[0] • x`, `Axpy.axpy v[0] x y` (pending `a`) | 1 | 1 | 1 sync | bitwise | 0 |
| `v[0]` alone | 0 | 1 | read: 1 sync, 4 bytes, 1 scalar transfer; twice 2 syncs | exact | exact |
| `((x + y) - z) + w` | 3 | 0 | 1 sync | bitwise | 0 |
| `inner (CL Float32) x y` | 2 | 2 | read: 1 sync, 4 bytes, 1 scalar transfer; twice 2 syncs | `2γ(N+2)W + (N+2)2^-126` | worst ratio 0.0159 (n=31); 4.2·10⁻⁴ (n=4096); 7.5·10⁻⁵ (n=10⁶, 110 ulp: cancelling signs) |
| `RNorm.rnorm x` | 3 | 2 | same as `inner` | bound above | n=10⁶: 12 ulp, ratio 1.3·10⁻⁵; 0 ulp from the host `sqrt` of the device dot everywhere |
| `(inner x y) • z + w` | 4 | 2 | 1 sync | bitwise given the scalar | 0 |
| `Axpy.axpy (inner x y) x y` | 3 | 2 | 1 sync | bitwise given the scalar | 0 |
| `(rnorm x)⁻¹ • x` | 5 | 2 | 1 sync | bitwise given the scalar; `inv` ≤ 3 ulp | 0 mismatches |

Why these counts. `x + y` is NumLean's `tensorAxpy 1 y x` (the left operand is the exclusive output), `x - y` and
`-x` use the host literal `-1` (no bytes up). A pending `a = v[0]` costs one allocation (the device-side copy of
the element) and no launch of its own; passing it to the kernel needs no sync. `inner` is the two-stage tree (2
launches, partials + result). `rnorm` is `sqrt (re (inner x x))`: `re` is the identity on `CL Float32`, the
`sqrt` of the pending dot reuses the exclusive scalar in place (1 launch, no allocation). `(rnorm x)⁻¹ • x`: dot 2,
`sqrt` 1, `inv` 1 (in place), `tensorScal` 1 (`x` is exclusive at its last use, so in place), 2 allocations: the
whole normalization stays on the device. The readback `Tensor.toHost` is one sync with `4n` bytes down; reading
a pending scalar is one sync, 4 bytes and one scalar transfer, never memoized (twice: 2 syncs).

**Notes for the gaps step (NumLean API awkward on device scalars).**
- `x[i]`/`Tensor.get` needs a proof that the index is in range, so generic code over a runtime `n` needs `0 < n`
  threaded through (`x[0]'hn` or `⟨0, hn⟩`); plain `x[0]` on `Tensor _ (Fin n)` with a non-literal `n` fails.
- `RNorm.rnorm x` elaborates without a result-type ascription (`R` is an `outParam` of `RNorm`; the tests ascribe it
  only for readability; checked while writing `NUMLEAN_GAPS.md`); `inner (CL Float32) x y` takes the scalar type as an explicit
  argument, by NumLean's signature.
- Operators on tensors cannot be tested as closed terms (`x + y` with `x y` known at compile time is evaluated
  at initialisation, outside `OpenCL.withCounters`): the tests route operands through `IO.Ref`/`inside`.
- The result of `x + y` etc. depends on which operand is exclusive (the left one is the output): an expression
  like `x + x` or `x - y` where `x` is also used later allocates; the counts above assume last-use exclusivity.

#### (b) End-to-end matrices, gather, scatter-add and slices (2026-10-23)

`Tests/OpenCLTests/EndToEndMatrix.lean` (group `EndToEndMatrix`; `NUMLEAN_TEST_ONLY=EndToEndMatrix lake test`, about
20 s). Only NumLean's functions are applied to the device tensors: `Tensor.matVecMul`, `Tensor.vecMatMul`,
`Tensor.matMul`, `Tensor.gather` (with a `LookupMap.mk?`), `Tensor.scatterAdd`, `Tensor.View.scatterAdd`, the
slices `x[2:7]&`, `A[1:5, 2:7]&`, `A[:, 3]&`, `A[2, :]&`, `View.extract`, `InjectiveView.set`/`fill`,
`View.matVecMul` and `inner (CL Float32)`. The reference is the same expression on `Float32^[…]` on the host
(data of `OpenCLTests.EndToEnd.gen`: mixed exponents, `-0`, subnormals, a few `±2^±30`). Every row has 0 syncs,
0 bytes down and 0 scalar transfers before the readback; the readback (`Tensor.toHost`) is 1 sync and `4N` bytes
down; each case is run twice on fresh operands with identical bits. Counter assertions are collected and
reported together at the end of the group.

**Tolerances.** `gather`, `scatterAdd`, `View.scatterAdd` and the slice operations: bit for bit, any mismatch
fails (0 mismatches everywhere). `matVecMul`/`vecMatMul` with fewer than `gemvTreeMinCols = 128` terms per output:
bit for bit NumLean's host result (asserted). Longer rows: `|gpu − seq| ≤ 2·γ(c+4)·W_i + (c+4)·2·2^-126`
(`α = 1`, `β = 0`, `W_i = Σ|A||x|`) against the sequential host result; the bitwise comparison is printed.
`matMul`: within 2 ulp, the bitwise comparison printed (0 mismatches, as expected: the kernel adds `k` in
NumLean's order).

**Observed table** (Iris Xe; operands on the device and exclusive):

| expression | launches | allocations | bytes up | observed |
|---|---|---|---|---|
| `Tensor.matVecMul A x`, 1×1, 17×33, 5×127 (short) | 2 | 1 | 0 | bit for bit |
| same, 5×128, 31×4096, 1000×1000 (tree) | 2 | 1 | 0 | worst error/bound 0.018, 4.1·10⁻⁴, 0.012 (5 / 22 / 776 elements differ bitwise, up to 3 / 128 / 18 ulp: sums of mixed-sign terms with ±2^±30 factors) |
| `Tensor.vecMatMul x A`, 1×1, 17×33, 127×5 (short) | 2 | 1 | 0 | bit for bit |
| same, 128×5, 4096×31, 1000×1000 (tree) | 2 | 1 | 0 | ratio 0.0085, 7.7·10⁻⁴, 0.0029 (up to 2 / 5 / 221 ulp) |
| `Tensor.matMul A B`, 1×1×1, 17×33×9, 64×300×50, 256³ | 2 | 1 | 0 | 0 bitwise mismatches, 0 ulp |
| `Tensor.gather x map`, `m = 0` | 0 | 0 | 0 | bit for bit |
| `Tensor.gather x map`, `m = 7, 1000` | 1 | 2 | `8m` | bit for bit |
| `Tensor.scatterAdd`, contiguous, `n = 31, 4096, 10^6` (fast path) | 1 | 0 | 0 | bit for bit |
| `Tensor.scatterAdd`, all into one destination, `n = 31, 4096, 10^6` (CSR) | 1 | 3 | `8(2·1 + 1 + n)` | bit for bit |
| `Tensor.scatterAdd`, row sums 64×64, 1000×1000 (CSR) | 1 | 3 | `8(2r + 1 + rc)` | bit for bit |
| `Tensor.View.scatterAdd x[100:4000]& y[50:3950]&` | 1 | 0 | 0 | bit for bit |
| `Tensor.View.scatterAdd` row sums through `mkView` views, 64×64 | 1 | 3 | 33800 | bit for bit |
| slices `x[2:7]&`, `A[1:5, 2:7]&`, `A[:, 3]&`, `A[2, :]&` then `View.extract` of `k` = 5, 20, 6, 8 | 0 | `1 + k` | 0 | bit for bit |
| `InjectiveView.set` of slices (vector, submatrix, column), exclusive destination | 1 | 0 | 0 | bit for bit |
| `InjectiveView.fill` with a host scalar | 2 | 1 | 0 | bit for bit |
| `InjectiveView.fill` with a pending scalar `v[3]` (the `v[3]` copy is inside) | 2 | 2 | 0 | bit for bit |
| `B[2, :]& := A x` (`InjectiveView.set` of a `matVecMul` result into a row slice) | 3 | 1 | 0 | bit for bit |
| `View.matVecMul A[1:5, 2:7]& x[0:5]&` (5 terms) | 2 | 1 | 0 | bit for bit |
| `View.matVecMul A[2:34, 10:280]& x[5:275]&` (270 terms) | 2 | 1 | 0 | ratio 0.0093, 23 bitwise mismatches, up to 8 ulp |
| `inner (CL Float32) (A[2, :]&).toView.extract y` (8 elements) | 2 | 11 (`1 + 8` for the extract, 2 for `inner`) | 0 | 1 ulp from the sequential result, inside the Phase 5 bound |

The readback of the `inner` result is 1 sync, 4 bytes down and 1 scalar transfer.

**Why these counts.**
- `matVecMul`, `vecMatMul`, `matMul` are NumLean's `tensorGemv`/`tensorGemm` with `alpha = 1`, `beta = 0` on a
  fresh `Tensor.replicate 0` output: one `replicate` fill launch and one allocation, then the GEMV/GEMM launch on
  the exclusive output (no further allocation). `vecMatMul` reads `A` through a column-major layout, so it is the
  same kernel (the long-row threshold is on the contraction length, `m`).
- Slice views are layouts, not data, so building them costs nothing; a submatrix `View.matVecMul` passes the
  view's layout straight to the kernel (no packing, no copy of `A`).
- `View.extract` is the per-element path of Phase 4 (f): `1 + k` allocations and no launch; `set`/`fill` are
  `copySlice` launches.
- `gather` uploads its table per call (`m·8` bytes up) and allocates the table and the result; `scatterAdd` is
  Phase 5 (h) unchanged through the NumLean functions.

**Notes for the gaps step (NumLean API awkward on the device).**
- `matVecMul`/`vecMatMul`/`matMul` always create a zero-filled output (`Tensor.replicate 0`), costing an extra
  launch and allocation on the device where `beta = 0` would allow an uninitialised output; the
  `beta = 0` case is not distinguished by the `TensorRingOps` methods (the logical body is `alpha * dot + beta * y`),
  so the backend does not skip the fill (a
  `tensorGemvNoAcc`/`beta = 0` flavour of the class methods, or an `uninit` output, would remove it).
- `View.scatterAdd` takes `View K J (Fin n)` with the same `J` for source and destination, so a broadcast
  destination needs `mkView` with an explicit layout and an explicit `(J := …)`; there is no row-sum helper.
- `InjectiveView.set dst (Tensor.toView t)` needs `t.toView.toView` (BijectiveView to View) when the target type
  has metavariables; the coercion does not fire.
- `View.extract` is a per-element path on every non-host backend (Phase 4 (f)); slices that feed the algebra
  (`inner` of a row) pay `1 + k` allocations.

#### (c) Power iteration example (2026-10-23)

`Examples/PowerIteration.lean`, the root of `lean_exe powerIteration` in `lakefile.lean` (root `Examples.PowerIteration`,
`moreLinkLibs := #[libNumLeanOpenCLNative]`, `moreLinkArgs := numLeanNativeLinkArgs`, like `tests`). The module prefix
`Examples` collides with no package in `.lake/packages` (Mathlib has `Counterexamples`, a different name), so no distinct
prefix is needed. `lake exe powerIteration [n [iterations [interval]]]`, defaults `1024 200 20`; running the built binary
takes about 1.7 s (`lake exe` itself spends about 15 s checking the build graph).

**Algorithm.** `A = H D H`, `H = I − 2vvᵀ` (`‖v‖ = 1`, `v_i ∝ 1 + 0.5 sin(0.7 i)`), `D` with `2.0`, `1.8` and entries in
`[-1, 1]` (`((37k) mod 201 − 100)/100`), so the eigenvalues are `D`'s entries (dominant `2.0`, ratio `0.9`, eigenvector
`H e₀`). `A = D − 2vwᵀ − 2wvᵀ + 4(vᵀw)vvᵀ`, `w = Dv`, is formed in `O(n²)` on the host in `Float` and rounded entry by
entry (symmetric by construction). `A` and the start vector are uploaded once with `Tensor.ofHost`. Each step, with
NumLean's normal API on `(CL Float32)^[…]`:

```
y := Tensor.matVecMul A x
λ := inner (CL Float32) x y            -- only at a reported iterate; xᵀ A x with ‖x‖ = 1
x := (RNorm.rnorm y)⁻¹ • y             -- pending rnorm, pending inverse, `•` with a pending scalar
```

**Counters** (n = 1024, exact, measured on one iteration of each kind and equal to the totals of the loop):

| step | launches | allocations | syncs |
|---|---|---|---|
| iteration without a report | 7 (fill of the zero output, GEMV, 2 for the dot inside `rnorm`, `sqrt`, `⁻¹`, `•`) | 3 (GEMV output; partials and result of the dot) | 0 |
| report (`inner x y`, `toHost`) | + 2 | + 2 | + 1 (4 bytes down, 1 scalar transfer) |
| the loop of 200 iterations, 10 reports | 1420 = 200·7 + 10·2 | 620 = 200·3 + 10·2 | 10 |

`hostSyncs` of the counted loop equals the number of reported iterates (checked, exit code 1 otherwise); bytes up 0,
bytes down 40 (ten 4-byte reads), 10 scalar transfers. The normalization (`rnorm`, `⁻¹`, `•`) costs no sync because the
scalars stay pending and `•` takes the pending scalar as a kernel argument; `y` is exclusive at its last use, so `•` and
the scalar kernels work in place.

**Convergence** (Iris Xe, `n = 1024`): `λ` at iterate 20: 1.979712 (error 2.0·10⁻²), 40: 1.999667 (3.3·10⁻⁴), 60:
1.999995 (5·10⁻⁶), from 80 on 2.000000 (error below the printed precision), the Rayleigh quotient converging like
`0.81ᵏ`. Final: device 2.000000, host `Float32^[n]` iteration 2.000001, known 2.0; eigenvector error `min ‖x ∓ u‖∞` 0.000000
(printed to six places). Stated tolerances (checked): `|device − known| ≤ 2·10⁻⁴`, `|device − host| ≤ 10⁻⁴` (the device
sums in a tree, NumLean's host sequentially).

**Run time** (n = 1024, 200 iterations, Iris Xe): the device loop 118–152 ms including the 10 syncs and the first-use
kernel build (about 0.6–0.75 ms per iteration), the host loop on `Float32^[n]` 297–336 ms. One pitfall found on the way:
the one-iteration counter probe has to go through an `IO.Ref` (`inside`), as in the tests, otherwise the compiler floats
the pure `stepDevice A x0 false` out of `OpenCL.withCounters` and the probe reports 0 launches; the loop itself is not
affected because its state changes every iteration.

#### (d) Queue profiling (2026-10-23)

Opt-in, chosen before init, so that the Phase 6 benchmarks can take device time from OpenCL profiling events.

**API** (`NumLeanOpenCL/Runtime.lean`, namespace `NumLean.OpenCL`):
- `enableProfiling : IO Unit` (`numleanopencl_enable_profiling`): sets a process-wide flag that `init` reads when it creates
  the queue. An IO error ("enableProfiling must be called before OpenCL is initialised …") if OpenCL was already
  initialised without profiling (or failed to initialise); a no-op if profiling is already on. Call it before any other use
  of the backend (nothing is locked against a concurrent first use).
- `profilingEnabled : IO Bool`: the queue profiles (after init), or profiling was requested and the queue will (before
  init). It does not initialise OpenCL.
- `structure KernelTime where name : String; launches : Nat; nanos : Nat` (`Repr`) and `takeKernelTimes : IO (Array KernelTime)`.
- `deviceInfo` has two more lines: `queue profiling: on|off` and `profiling timer resolution: N ns`
  (`CL_DEVICE_PROFILING_TIMER_RESOLUTION`; the runtime struct stores `profiling` and `profiling_timer_resolution`).

**C.** `init` creates the queue with `{CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}`
(`clCreateCommandQueueWithProperties`, OpenCL ≥ 2.0) or the flag (`clCreateCommandQueue`). Every launch goes through
`numleanopencl_launch`, so the profiling hook is there: with profiling on, `clEnqueueNDRangeKernel` gets an event and
`(kernel name, event)` is appended to a global list under its own mutex (the name is kept in `numleanopencl_kernel`).
With profiling off no event is requested and nothing else changes: the launch, allocation and sync counts of every earlier
exact-counter test are unchanged. `takeKernelTimes` swaps the list out under the mutex; if it was non-empty it counts
**one host sync**, `clWaitForEvents` on all of them, sums `CL_PROFILING_COMMAND_END − CL_PROFILING_COMMAND_START` per kernel
name (the same name in different programs is summed; order of first launch), releases the events and returns the array. A
second take is `#[]` and costs nothing. The list grows with every launch until it is taken (a profiling run takes it
periodically).

**What is timed.** Only kernel executions: `device time = Σ nanos` over the kernels. Copies (`clEnqueueCopyBuffer`), staged
host writes and reads (`clEnqueueWriteBuffer`/`ReadBuffer`) and buffer creation have no event and are not timed, so a
transfer-bound step shows less device time than wall time; launch overhead and the time between kernels are not included
either. Times are device clock ticks converted to ns, with the resolution of `profiling timer resolution`.

**Test** (`Tests/OpenCLTests/Profiling.lean`, group `Profiling`; `tests --profile` is the child, dispatched in `Tests.lean`
before the groups, like `--init`). The child calls `enableProfiling` (twice: a no-op), runs a `replicate`, an `Axpy.axpy` and
an `inner` on `(CL Float32)^[4096]` through NumLean's API, and checks: `takeKernelTimes` names `fill`, `ring_axpy`,
`reduce_dot_stage1`, `reduce_stage2` (one launch each), the launches add up to the 4 of the `kernelLaunches` delta, every
time is positive (observed on the Iris Xe: 11, 19, 31 and 21 µs), the take is exactly one host sync, a second take is `#[]`
with no counters, and the results equal the host evaluation (`Axpy.axpy` bit for bit, `inner` within the Phase 5 bound). The
main process checks that after `init` `profilingEnabled` is false, `enableProfiling` is an IO error, `deviceInfo` says
`queue profiling: off`, a launch with profiling off records nothing (`takeKernelTimes` is `#[]`, no sync), and runs the child.

#### (e) Benchmark method (2026-10-23)

`Benchmarks/OpenCLBenchmark.lean`, `lean_exe openclBenchmark` in `lakefile.lean` (root `Benchmarks.OpenCLBenchmark`, link
settings of `tests`). NumLean's own benchmark executables also have `Benchmarks.*` roots, but NumLean's lakefile has no
`lean_lib` for that prefix (they are executables), so the module path resolves into this package and no distinct prefix is
needed. `lake exe openclBenchmark [--quick]`; `main` calls `OpenCL.enableProfiling` first and exits 1 if one of the harness
checks below fails. `--quick` runs the smallest size of each row (about 2 s); the full run takes about 3 minutes.

**Rows**, NumLean's normal API on both sides (`(CL Float32)^[…]` against `Float32^[…]`):

| row | expression | sizes | threaded on |
|---|---|---|---|
| axpy | `Axpy.axpy a x y` | `n = 4096, 10^6, 10^7` | `y` (exclusive, in place) |
| dot | `inner (CL Float32) x y` / `inner Float32 x y` | `n = 4096, 10^6, 10^7` | none (a pending scalar; the host side threads `t*0 + dot + 1`) |
| gemv | `Tensor.matVecMul A x` | `A` square `m × m`, `m = 64, 1000, 3162` | `x` |
| gemm | `Tensor.matMul A Z` | `m = 256, 1024, 2048` | `Z` |

**Interpretation of `n` for gemv:** `n` is the number of matrix elements, so `A` is square, `m = 64, 1000, 3162`, i.e.
`n = m² = 4096, 10^6, 9 998 244`. `A` is the Householder reflection `I − 2vvᵀ`, `v_i = ±1/√m` (as in NumLean's
`TensorOpsBenchmark`), so the threaded vector/matrix keeps its norm. Constants come from a run-time `1.0`
(`runtimeOne`), the step functions depend on the threaded state, and every GPU readback goes through `inside` (an `IO.Ref`),
so nothing is a closed term or moved out of the timed region.

**Method.**
- *Timer*: `IO.monoNanosNow`; all times are µs per repetition. Inputs are built on the host and uploaded once with
  `Tensor.ofHost`, outside the timed regions.
- *CPU*: one untimed repetition, then `trials` trials of `reps` repetitions (the output of one is the input of the next);
  median and minimum over the trials. CPU repetitions/trials: axpy and dot 20000/7, 20/7, 3/7; gemv 5000/7, 20/7, 2/7; gemm
  1/5 at 256, 1/3 at 1024, 1/1 at 2048.
- *GPU wall*: one untimed repetition and readback (builds the kernels, first touch), then 7 trials (5 for gemm 1024 and 2048;
  3 in `--quick`) of `reps` repetitions (axpy, dot, gemv: 2000, 200, 20; gemm 50, 5, 2) enqueued back to back and ended by the
  readback of the result (`Tensor.toHost`, resp. `OpenCLType.toHost` of the pending scalar), which is part of the timed region
  and the only sync. Time = (loop + readback)/`reps`. Each trial is run inside `OpenCL.withCounters` and asserts `hostSyncs = 1`
  and `bytesUp = 0`, so the loop has no hidden sync or upload.
- *GPU device*: before a trial `takeKernelTimes` clears the event list, after it `takeKernelTimes` returns the launches and
  the summed `END − START` per kernel name; per repetition = sum/`reps`. The table shows the breakdown of the median-wall
  trial, and the launches of the profile must equal the `kernelLaunches` counter of the trial (checked), which must be a
  multiple of `reps`. Device time is the sum of kernel execution times only: copies, uploads and the readback are not in it,
  nor is the time between kernels; the wall time is therefore at least the device time plus launch overhead plus the
  readback. Profiling adds an event per launch (timer resolution 52 ns on this device), so the wall times are those of a
  profiling queue.
- *GFLOP/s* of gemm: `2m³/t` from the CPU wall, the GPU wall and the GPU device time. *Speedup* = CPU median / GPU wall median.
- *Checksums*: sum of the final result on both sides, must agree to 1%. For dot at `n = 10^7` they differ by 0.95%: NumLean's
  host dot is a sequential `Float32` fold whose rounding error is that large, the device tree is more accurate.

**Numbers** (2026-10-23, Intel Core i7-1280P host, Intel Iris Xe Graphics via OpenCL 3.0 NEO, `lake exe openclBenchmark`,
one full run; µs per repetition, median over the trials):

| row | n | CPU | GPU wall | GPU device | speedup | device breakdown |
|---|---|---|---|---|---|---|
| axpy | 4096 | 5.2 | 38.8 | 10.3 | 0.13× | `ring_axpy` 10.3 |
| axpy | 10⁶ | 1322 | 93.5 | 67.4 | 14.1× | `ring_axpy` 67.4 |
| axpy | 10⁷ | 12303 | 2288 | 1742 | 5.4× | `ring_axpy` 1742 |
| dot | 4096 | 5.6 | 290 | 55.5 | 0.02× | `reduce_dot_stage1` 31.3, `reduce_stage2` 24.1 |
| dot | 10⁶ | 1444 | 611 | 505 | 2.4× | stage1 483, stage2 22.3 |
| dot | 10⁷ | 14477 | 1691 | 1612 | 8.6× | stage1 1605, stage2 6.3 |
| gemv | 64² | 4.7 | 180 | 55.7 | 0.03× | `fill` 3.1, `gemv_short` 52.6 |
| gemv | 1000² | 1374 | 167.5 | 108 | 8.2× | `fill` 3.2, `gemv_long` 105.0 |
| gemv | 3162² | 13934 | 665 | 616 | 21× | `fill` 3.0, `gemv_long` 612.9 |
| gemm | 256 | 26349 | 307 | 261 | 86× | `fill` 4.5, `gemm_tiled` 256.7 |
| gemm | 1024 | 7 418 413 | 14850 | 14043 | 500× | `fill` 40.9, `gemm_tiled` 14002 |
| gemm | 2048 | 68 348 104 | 118337 | 113513 | 578× | `fill` 171.5, `gemm_tiled` 113342 |

GEMM GFLOP/s: 256: CPU 1.3, GPU wall 109, GPU device 128.5; 1024: CPU 0.3, wall 144.6, device 152.9; 2048: CPU 0.3, wall
145.2, device 151.3. GEMM at 1024 beats the CPU path by 500×. Small sizes are launch-bound: at `n = 4096` the GPU is 8–50×
slower than the CPU because of the fixed cost of a launch plus the readback (axpy: 10 µs of kernel in 39 µs of wall time;
dot has two launches and two allocations per call). The zero fill of `matVecMul`/`matMul` is negligible (3–4 µs for gemv, up to 170 µs for gemm 2048: 0.04–1.7% of
the GEMM).

**Observation on GEMM speed.** The sustained 150 GFLOP/s here is about six times the 24.7 GFLOP/s recorded in Phase 5 (g).
The same kernel in `--quick` mode (256³, 5 repetitions, 3 trials, cold) gives 22–27 GFLOP/s, against 128 GFLOP/s in the full
run (50 repetitions after warm-up), so the integrated GPU is clearly clock-gated for the first few hundred milliseconds of
load: a short measurement sees a low clock. The Phase 5 figure was a short single measurement; the numbers above are after
warm-up and are the sustained ones. They are one run on one machine; the variance between runs was not measured.

#### (f) Benchmark results (2026-10-23)

**Machine.** CPU: 12th Gen Intel(R) Core(TM) i7-1280P (20 logical CPUs, max 4.8 GHz; the benchmark's CPU side is single-threaded
Lean code). OpenCL: platform `Intel(R) OpenCL Graphics`, device `Intel(R) Iris(R) Xe Graphics`, `OpenCL 3.0 NEO`, max work-group
size 512, 64 KiB local memory, queue profiling on, timer resolution 52 ns (all from `OpenCL.deviceInfo`; it does not print a
driver version, the installed ICD package is `intel-opencl-icd 23.43.27642.40-1ubuntu3`). OS: Linux 7.0.0-38-generic. Lean
toolchain: `leanprover/lean4:v4.34.1`.

**Method.** As in (e): `lake exe openclBenchmark` (full mode, one run, exit 0, all harness checks passed: one sync and no upload
per GPU trial, profiled launches = `kernelLaunches`, checksums within 1%). Times in µs per repetition, median over the trials.
Speedup = CPU median / GPU wall median; GPU wall includes the final readback, GPU device is the summed kernel `END − START`.
This run is a second full run, made for this section; the table in (e) is the first. The two agree within run-to-run noise
(10–20% on the CPU rows and small GPU rows), except the CPU GEMM at 1024 and 2048 (7.4 s / 68 s in (e), 6.5 s / 49.8 s here),
which are single or three-trial measurements on a host that was also scaling its clock.

| row | n | CPU | GPU wall | GPU device | speedup | device breakdown |
|---|---|---|---|---|---|---|
| axpy | 4096 | 4.9 | 37.2 | 5.4 | 0.13× | `ring_axpy` 5.4 |
| axpy | 10⁶ | 1173 | 94.6 | 66.2 | 12.4× | `ring_axpy` 66.2 |
| axpy | 10⁷ | 11090 | 2104 | 1715 | 5.3× | `ring_axpy` 1715 |
| dot | 4096 | 5.2 | 276.5 | 46.7 | 0.02× | stage1 27.2, stage2 19.6 |
| dot | 10⁶ | 1422 | 256.4 | 102.6 | 5.6× | stage1 97.8, stage2 4.8 |
| dot | 10⁷ | 13676 | 1563 | 1492 | 8.7× | stage1 1485.7, stage2 6.3 |
| gemv (64²) | 4096 | 4.4 | 183.9 | 46.9 | 0.02× | `fill` 2.6, `gemv_short` 44.3 |
| gemv (1000²) | 10⁶ | 1272 | 172.2 | 104.9 | 7.4× | `fill` 3.2, `gemv_long` 101.6 |
| gemv (3162²) | 9 998 244 | 13182 | 695.0 | 645.7 | 19.0× | `fill` 3.2, `gemv_long` 642.5 |
| gemm | 256 | 23496 | 309.5 | 261.5 | 75.9× | `fill` 5.2, `gemm_tiled` 256.3 |
| gemm | 1024 | 6 545 117 | 14899 | 14040 | 439× | `fill` 41.1, `gemm_tiled` 13999 |
| gemm | 2048 | 49 777 988 | 118592 | 113338 | 420× | `fill` 171.7, `gemm_tiled` 113166 |

**GEMM GFLOP/s** (`2m³/t`): 256: CPU 1.4, GPU wall 108.4, GPU device 128.3; 1024: CPU 0.3, wall 144.1, device 153.0; 2048:
CPU 0.3, wall 144.9, device 151.6.

**GEMM at 1024 beats the CPU path**: 14.9 ms against 6.5 s, 439× (500× in the run of (e)), above the roughly 90× expected from
Phase 5 (g), because the host GEMM is a naive triple loop at 0.3 GFLOP/s. The sustained 153 GFLOP/s of the tiled kernel (tile
16, no register blocking) is about 6× the 24.7 GFLOP/s of Phase 5 (g); the explanation is the clock gating of the integrated
GPU under a short measurement described in (e). The known next optimization is register blocking (each work-item computing a
small output block, so each local-memory load is reused several times); it was not tried in this step.

**Where the GPU loses.** Only at `n = 4096` (all of axpy, dot, gemv: 0.13×, 0.02×, 0.02×). There the kernel itself is 5–47 µs
and the wall time is dominated by fixed costs: one launch and one readback sync (~30 µs for axpy), and for dot and gemv the extra
launches and allocations (dot: two launches plus the partial-sum buffer; gemv: `fill` plus the kernel) and the sync that reads
the result back, 180–280 µs in total. These costs do not depend on `n`: by `n = 10⁶` the GPU is ahead on every row (axpy 12×,
dot 5.6×, gemv 7.4×) and at 10⁷ axpy is bound by memory bandwidth (12 bytes per element, 1.7 ms ≈ 70 GB/s). dot is the slowest
per element of the three vector rows because the deterministic tree reduction is two launches; its device time is almost all
stage 1.

No harness bugs were found while running; `Benchmarks/OpenCLBenchmark.lean` is unchanged.

#### (g) Audit (2026-10-23)

**Automatic, at build time** (`Tests/OpenCLTests/Audit.lean`, `run_cmd`): for the modules `NumLeanOpenCL.Data.CLBuffer`,
`.Data.Scalar`, `.Data.Tensor`, `.Data.Ring`, `.Spec` and, new, `.Runtime` (foundations only: `structs := []`, non-strict,
`minConstants := 20`), the dependencies outside definitions and theorems are only `propext`, `Classical.choice`, `Quot.sound`
(so no extra postulates and no proof-escape markers), and runnable code does not touch the private model. These prefixes
cover every module of `NumLeanOpenCL/` (the top-level `Data/*.lean` files are under the four `Data.*` prefixes, `Spec/*` under
`Spec`, `Runtime.lean` is the new target). The extern/`implemented_by` rule is `strict` for `CLBuffer`; the scalar, tensor and ring
modules additionally require the runnable definitions to be `@[implemented_by]` loops of externs.

**Automatic, at run time** (group `Audit`, `OpenCLTests.Audit.run`, run by `Tests.lean`): `OpenCL.programSource name`
(`@[extern "numleanopencl_program_source"]`, C: lookup in the embedded `numleanopencl_sources` table, IO error for an unknown
name) returns the text exactly as it is compiled. For every name of `OpenCL.programNames` (which must list 8 sources) the group
checks that the source contains `#pragma OPENCL FP_CONTRACT OFF` before its first `__kernel`, contains at least one `__kernel`,
and contains no OpenCL atomic built-in (`atomic_`, `atom_`; stricter than the plan's ban on floating-point atomics, and true
today). It also checks that `programSource` rejects an unknown name and that `buildProgram` rejects `-cl-fast-relaxed-math`,
`-cl-mad-enable`, `-cl-unsafe-math-optimizations`. Checked by mutation: replacing the pragma line of `opencl/ring.cl` by a comment
made the group fail with "ring: no `#pragma OPENCL FP_CONTRACT OFF`" (an added `atomic_add` fails the same way); reverted.

**Build options.** Read in `c/numleanopencl_programs.c`: the only flag the program cache adds itself is
`-cl-fp32-correctly-rounded-divide-sqrt` (when the device has it); every other option is a `-D` macro of the caller. As a guard,
`get_program_locked` now rejects an options string containing `-cl-fast-relaxed-math`, `-cl-mad-enable`,
`-cl-unsafe-math-optimizations`, `-cl-finite-math-only` or `-cl-no-signed-zeros`.

**Grep** over `NumLeanOpenCL/`, `Tests/`, `Tests.lean`, `Examples/`, `Benchmarks/` for proof-escape markers, extra postulates,
the native-evaluation tactic and heartbeat overrides: no hits (the only mentions are `Lean.collectAxioms` and the allowed
foundations in `Tests/OpenCLTests/Audit.lean`). `opencl/` mentions atomics only in comments ("No atomics").

#### Phase 6 closing summary (2026-10-23)

**API added.**
- Runtime (`NumLeanOpenCL/Runtime.lean`): `OpenCL.enableProfiling`, `profilingEnabled`, `structure KernelTime`, `takeKernelTimes`
  (and the profiling lines of `deviceInfo`), see (d); `OpenCL.programSource` (the embedded text of a kernel source as
  compiled), see (g). C: the program cache rejects relaxed-math options.
- Executables (`lakefile.lean`): `lean_exe powerIteration` (`Examples/PowerIteration.lean`), `lean_exe openclBenchmark`
  (`Benchmarks/OpenCLBenchmark.lean`, `--quick`).
- Test groups (`Tests.lean`): `EndToEnd`, `EndToEndMatrix`, `Profiling` (with the child process `tests --profile`), `Audit`
  (run-time part; the build-time part is in the same module).
- Documents: `README.md` (user documentation), `NUMLEAN_GAPS.md` (what NumLean lacked, with suggested APIs).

**End-to-end counts** (NumLean's normal API on `(CL Float32)^[…]`, exclusive operands; condensed from (a), (b)). Before the
readback every row has 0 syncs, 0 bytes down, 0 scalar transfers; the readback is 1 sync (`4n` bytes for a tensor; a pending
scalar read is 1 sync, 4 bytes, 1 scalar transfer, never memoized).

| expression | launches | allocations | result vs host |
|---|---|---|---|
| `x + y`, `x - y`, `a • x`, `-x`, `Axpy.axpy a x y` (host `a`) | 1 | 0 | bit for bit |
| the same with a pending scalar `v[0]` | 1 | 1 | bit for bit |
| `inner`, `rnorm` | 2, 3 | 2 | within the Phase 5 bound (sqrt: bound + 5 ulp) |
| `(inner x y) • z + w`, `(rnorm x)⁻¹ • x` | 4, 5 | 2 | bit for bit given the scalar |
| `matVecMul`, `vecMatMul`, `matMul` | 2 (zero fill + kernel) | 1 | bit for bit below 128 terms, else within the GEMV bound; matMul 0 ulp |
| `gather` (m > 0), `scatterAdd` fast path / CSR | 1, 1 | 2, 0 / 3 | bit for bit |
| slices: `set` / `fill`, `View.extract` of `k` elements | 1 / 2, 0 | 0 / 1, `1 + k` | bit for bit |

Every case was also run twice on fresh operands with identical bits.

**The example.** `lake exe powerIteration` (n = 1024, 200 iterations, report every 20): 10 syncs for 10 reported iterates, 7
launches and 3 allocations per iteration (a report adds 2 and 2 and the one sync), loop totals 1420 launches, 620
allocations, 40 bytes down, bytes up 0; converges to 2.000000 (host 2.000001); device loop 114 ms against 206 ms on the host
in the rerun for this summary (118–152 ms against 297–336 ms in (c)). The normalization stays on the device.

**Benchmarks** (Iris Xe, i7-1280P, full table and machine in (f), method in (e)): GEMM at 1024 beats the CPU path: 14.9 ms
against 6.5 s (439×; 500× in the run of (e)), 153 GFLOP/s from device time (144 from wall), about 6× the 24.7 GFLOP/s of
Phase 5 (g); GEMM 2048 is 152 GFLOP/s. Speedups at 10⁶ / 10⁷: axpy 12× / 5.3×, dot 5.6× / 8.7×, gemv 7.4× / 19×. The GPU loses
only at `n = 4096` (launch and readback bound: 0.13×, 0.02×, 0.02×). Register blocking is the known next GEMM optimization.

**Audit** ((g)): the library modules depend only on `propext`, `Classical.choice`, `Quot.sound` (build time, now including
`NumLeanOpenCL.Runtime`); all 8 embedded sources have `FP_CONTRACT OFF` before the first kernel and no OpenCL atomic (run time,
checked by mutation); the program cache rejects relaxed-math flags; the grep found no forbidden proof-escape patterns and no
heartbeat overrides.

**Findings worth keeping.**
- Reductions are not NumLean's order, so there is no `LawfulTensorRingOps` instance; the host `Float32` dot is a sequential
  fold with 0.95% error at 10⁷, the device tree is more accurate.
- A short GPU measurement sees a low clock: the same GEMM is 22–27 GFLOP/s cold (also in the `--quick` rerun of this
  step: 27.0) and 128–153 after warm-up. Quote warm figures only with their method.
- Pure tensor expressions with closed operands are evaluated by the compiler outside `OpenCL.withCounters`; counter probes
  and timed regions must route operands through `IO.Ref` (`inside`).
- `matVecMul`/`matMul` pay a zero-fill launch and allocation; `maxEntry`, `softmax`, `logSumExp`, branches on device scalars and
  `View.extract` are per-element paths. All with suggested APIs in `NUMLEAN_GAPS.md`.

**Verification of this step.** `lake build NumLeanOpenCL tests powerIteration openclBenchmark`: no errors or warnings;
`lake test`: exit 0, no FAILED; `lake exe powerIteration`: exit 0; `lake exe openclBenchmark --quick`: exit 0.

**Exit-criterion check.** The end-to-end tests ((a), (b)), the example ((c)) and the benchmarks ((e), (f)) build and run;
the numbers are recorded ((f), above) and the gaps are recorded (`NUMLEAN_GAPS.md`); `README.md` is written and its numbers
(GEMM 76× / 439× / 420×, 7 launches per power-iteration step, the test group list including `Audit`) agree with this note; the
audit items are automatic ((g)). Phase 6 is done.

## Review of PR #2 (2026-10-23): readable types, reductions as kernels

The owner's review of PR #2 (comment-491), round 1. Two changes before merge, plus a list of out-of-scope notes.

### (a) Style rule: write `CL K`, never the outParam `KCL`

Signatures, theorem statements, binders and docstrings (and the README) write the device scalar as `CL K`:
- `(x : (CL K)^[n])` when the index type is `Fin n`, otherwise `Tensor (CL K) I`;
- `(a : CL K)` for a device scalar;
- instance binders `[RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)] [HasDefaultFlatRepr (CL K) (CLBuffer K)]`.

`{KCL : Type} [OpenCLType K KCL]` stays only on the `variable` lines that elaboration needs, plus the declarations of
`OpenCLType`, `CL` and the class `CLRingScalar` themselves. `CL K` is the reducible `abbrev CL K := KCL`.

Expected exceptions (to be confirmed and listed by the rename steps): the `@[extern] unsafe def ...Raw` launchers take no
`OpenCLType` binder, because every instance binder would become an extern argument; they keep `KCL`-free types only where
that is possible. Every other place where `CL K` does not elaborate (instance search on the abbrev, outParam
unification) is listed in the section "Settled in the PR #2 review" with the reason, not silently left as `KCL`.

### (b) Max and the softmax family as kernels

Today `Tensor.maxEntry`, `Rounding.logSumExp` and `Rounding.softmax` on `(CL Float32)^[n+1]` are per-element paths
(`maxEntry`: 999 launches and 1000 allocations for `n = 1000`). The backend adds, each a constant number of kernels:
- `CLTensor.maxEntry`: a two-stage max reduction that equals NumLean's sequential `Tensor.maxEntry` exactly;
- `CLTensor.sumExpSub`: `Σ exp (x[i] - m)` with a pending `m`;
- `CLTensor.logSumExp`: `m + log (sumExpSub x m)` with `m = CLTensor.maxEntry x`, as in NumLean's `Rounding.logSumExp`;
- `CLTensor.softmax`: a fused `exp (x[i] - m) / s` kernel.

They are on `(CL Float32)^[n + 1]` only: `Complex32` has no `ROps`. The kernel sources stay generic in `T`.
`maxEntry` has spec theorems against NumLean's definition (exact). `sumExpSub`, `logSumExp` and `softmax` cannot be bit for
bit (tree order, device `exp`); they get documented bounds and tolerance-style tests like the dot. `sumExpSub` may use the
existing `treeReduce` lane/halving tree with `f i = exp (x[i] - m)`, because it is not exact anyway.
Tests assert the counters: launches, allocations, and 0 syncs before readback. Benchmark rows at `n = 10^6, 10^7`.
NumLean's generic `maxEntry`/`softmax` still cannot route to these functions; the `tensorMax` / op-code `map` hook stays in
`NUMLEAN_GAPS.md`, and the README says that until the hook exists GPU code calls the `CLTensor.*` versions.

**Why the max tree must preserve order.**
- NumLean's `ROps.max x y = if y.isNaN then y else if x < y then y else x` selects the last NaN, or else the first index of
  the maximum. `+0` and `-0` compare equal, so `x < y` is false and the earlier one stays.
- As a selection, `ROps.max` on `Float32` is associative, and `-∞` is a two-sided identity for it, bit for bit.
  `max (-∞) x0 = x0` covers NaN and `-∞` too. So folding from `-∞` equals NumLean's `maxEntry`, which folds from `x[0]`.
- The selection is not commutative: the NaN payload and the sign of zero depend on the order. So the dot's tree must NOT be
  reused for max. Its strided lanes (`laneSum`: indices `p, p + P, …`) and its `halvingTree` (`buf[i] ⊕ buf[i + s]`,
  `s = L/2 … 1`) interleave the order. With 4 lanes they compute `(v0 ⊕ v2) ⊕ (v1 ⊕ v3)`.
- The max kernel uses its own order-preserving tree. Lanes, and in stage 2 the group partials, cover contiguous index
  ranges in increasing order. Each lane folds its range left to right. The combining loop pairs neighbours,
  `buf[2·s·i] ⊕ buf[2·s·i + s]` for `s = 1, 2, 4, …`, giving `(v0 ⊕ v1) ⊕ (v2 ⊕ v3)`. Empty lanes and padding hold `-∞`.
- The kernel step may choose another layout for memory coalescing, for example contiguous tiles per work-group folded left to
  right with an in-tile neighbour tree. It must keep the invariant that the left operand always covers lower indices, and it
  records its choice under "Settled in the PR #2 review".
- Proof plan:
  (i) a generic lemma about any operation `op` that is associative with a two-sided identity `e`: the order-preserving
  two-stage tree equals `Fin.foldl` from `e`. This is pure Lean, with no float laws.
  (ii) `ROps.max` on `Float32` is associative with identity `-∞`, proved from NumLean's IEEE model `x.toModel.unpack`
  (`Float32/Rounding.lean`) if its `<` and `isNaN` are modelled. If they are not, it is stated as an explicit hypothesis of
  the spec theorem and the reason is recorded under "Settled in the PR #2 review".
  (iii) Together these give `CLTensor.maxEntry x = Tensor.maxEntry (toHost x)`, bit for bit.
- Any remaining case where the device can differ (e.g. a device that canonicalizes NaN payloads in loads or comparisons) is
  recorded under "Settled in the PR #2 review", together with how the tests check it.

### (c) Out of scope (owner notes, later work)

- GEMM register blocking or local-memory tiling beyond the current tile 16.
- The zero fill of `matVecMul`/`matMul` (a separate NumLean API question).
- An opt-in flag for devices without correctly rounded `/` and `sqrt`.

### (d) Checklist of this round

- [x] this review section
- [x] `CL K` rename: runtime/scalar/buffer modules
- [x] `CL K` rename: tensor/layout modules
- [x] `CL K` rename: ring/reduction/GEMM modules
- [x] `CL K` rename: tests, benchmarks, examples, docstrings and README
- [x] the exception list of (a) recorded under "Settled in the PR #2 review"
- [x] the order-preserving max kernel and `CLTensor.maxEntry` with its spec theorem against `Tensor.maxEntry`
- [x] the `sumExpSub` kernel, `CLTensor.sumExpSub` and `CLTensor.logSumExp`
- [x] the fused softmax kernel and `CLTensor.softmax`
- [x] tests: exact max (NaN payloads, ±0, -∞), tolerance tests for sumExpSub/logSumExp/softmax, and counters
- [x] benchmark rows at `n = 10^6, 10^7`
- [x] README and `NUMLEAN_GAPS.md` (the `CLTensor.*` note and the `CL K` style)
- [x] the audit/`programSource` update for the new kernel sources
- [x] the round's closing summary

### Settled in the PR #2 review

- `Data/Scalar/Basic.lean`, `Data/Tensor/ArrayType.lean`, `TensorType.lean`, `Transfer.lean`: `CL K` elaborates everywhere
  (signatures, statements, instance binders `[CLScalar K (CL K)]`, `[HasDefaultFlatRepr (CL K) (CLBuffer K)]`, the fields of
  `CLScalar`, `TensorType (CLBuffer K) (K := CL K)`), no exception. `KCL` stays on the `variable` lines, in the instance
  headers `{KCL : Type} [OpenCLType K KCL]`, in the declarations of `OpenCLType`, `CL`, `CLScalar` (outParam) and in their
  docstrings. `(CL K)^[n]` needs `NumLean.Data.Tensor.Notation`, now imported by `TensorType.lean`; without it `^[` parses as
  `Nat.iterate`.

- `Data/Ring/{Basic,Elementwise,Reduce,Gemv,Gemm,Scatter,Instances,Laws,LawsReduce}.lean`: `CL K` and `(CL K)^[n]` elaborate
  everywhere, including the ring binders `[RingOps (CL K)] [Star (CL K)] [CLRingScalar K (CL K)]`, the `…Impl` bodies and
  their `implemented_by` wrappers (same binders), and the named argument `CLRingScalar.kind (KCL := CL K)`. Exceptions, each
  with a comment in the source, all inside `section Raw`:
  - the `@[extern] unsafe def …Raw` launchers `tensorScalRaw`, `tensorAxpyRaw`, `tensorAxpySelfRaw`, `tensorGerRaw`
    (`Elementwise.lean`), `tensorGemvRaw` (`Gemv.lean`), `tensorGemmRaw` (`Gemm.lean`) keep `{KCL : Type}` and `@& KCL` for
    the scalar arguments, and `tensorSumRaw`, `tensorDotRaw` (`Reduce.lean`) keep `KCL` for the result and the borrowed
    `[_dflt : @& Inhabited KCL]`: an `OpenCLType` binder would become an extern argument. `tensorScatterAddRaw` has no `KCL`.
  The generated C of `CLScalar.tensorAxpy` at `(CL Float32)^[n]` is unchanged in shape: `tensorAxpyImpl` specialized, one
  call of `numleanopencl_ring_axpy` (checked with `lake env lean -c` on a scratch file outside the repository).

- `Tests/OpenCLTests/*`, `Examples/`, `Benchmarks/`, `README.md`: `CL K` and `(CL K)^[n]` everywhere in statements, binders
  and local types. `Examples/` and `Benchmarks/` have no `KCL`. The README's only `KCL` is the declaration `class OpenCLType
  K KCL`.

### Final exception list: every remaining `KCL` (outside `.lake`)

`grep -rn KCL NumLeanOpenCL Tests Examples Benchmarks README.md` lists only:

- `variable {K KCL : Type} … [OpenCLType K KCL] [CLScalar K KCL] …` lines (and their continuation lines with
  `[HasDefaultFlatRepr KCL (CLBuffer K)]`, `[RingOps KCL] [Star KCL] [CLRingScalar K KCL]`) in the library and test modules:
  `KCL` is needed there for elaboration.
- Instance and test-function headers `{K KCL : Type} … [OpenCLType K KCL] [CLScalar K KCL]` (e.g. `TensorTransfer.lean`
  `transfer`/`indexing`, `TensorArrayType.lean` `smoke`/`blocks`).
- Named arguments `(KCL := KCL)` in the tests (the variable's name; `KCL` is an outParam), and `CLRingScalar.kind (KCL := CL K)`.
- The declarations of `OpenCLType`, `CL` and `CLScalar`/`CLRingScalar` (outParam) and their docstrings.
- The `@[extern] unsafe def …Raw` launchers listed above.

### The order-preserving tree of the max kernel (`Spec/OrderedTree.lean`)

`NumLean.OpenCL.Spec.orderedTree op e lgL lgG N f` is the logical body of the max kernel. It is generic in `op : K → K → K`
and in `e : K`, the value of an empty lane. For `CLTensor.maxEntry`, `op` is `ROps.max` and `e` is `-∞`.
- **Contiguous lanes.** There are `P = L·G` lanes, with `L = 2^lgL` and `G = 2^lgG`, and the chunk size is
  `C = chunkSize P N = (N + P - 1) / P = ⌈N / P⌉`. Lane `q` folds `[q·C, min((q+1)·C, N))` left to right from `e`:
  `chunkFold op e C N f q = Fin.foldl (chunkCount C N q) (fun acc k => op acc (f (q·C + k))) e`, where
  `chunkCount C N q = min C (N - q·C)`. An empty chunk gives `e`.
- **Adjacent-pair tree.** `pairTree op (k+1) v = pairTree op k (fun i => op (v (2i)) (v (2i+1)))` and
  `pairTree op 0 v = v 0`. It is the kernel loop `for s = 1, 2, …: buf[2sv] = op(buf[2sv], buf[2sv+s])`, and the left
  operand always covers the lower indices.
- `orderedGroup op e lgL lgG N f g = pairTree op lgL (fun l => chunkFold … (g·L + l))` is stage 1 of a work-group.
  `orderedTree = pairTree op lgG (orderedGroup …)` is stage 2 over the group values.
- **Constants.** `maxLog2Lanes = 8` and `maxLog2Groups = 6` (`L = 256`, `G = 64`, `P = 16384`) are the same literals as
  `reduceLog2Lanes`/`reduceLog2Groups`, so the max kernel can use the dot's launch geometry. `maxTree op e N f` is
  `orderedTree` with these constants.
- **Bandwidth caveat.** With contiguous lanes, adjacent work items read addresses `C` elements apart, so stage 1 is not
  coalesced. Each work item still reads its chunk sequentially through the cache. If r7 measures this as too slow and
  picks the coalesced variant (contiguous tiles per work-group through local memory), the definitions here must be
  changed to that variant's exact order, which must also preserve order.
- **Theorems.** They assume `op` associative and `e` a two-sided identity, passed as explicit hypotheses with no float
  laws.
  - `orderedTree_eq_foldl : orderedTree op e lgL lgG N f = Fin.foldl N (fun acc i => op acc (f i)) e`.
  - `orderedTree_succ_eq_foldl : orderedTree op e lgL lgG (n+1) f = Fin.foldl n (fun m i => op m (f i.succ)) (f 0)`,
    which has the shape of `Tensor.maxEntry`.
  - `maxTree_eq_foldl` is the same with the kernel's constants.
  - The proof works with `l.foldl op e` on lists, which is a monoid product. It uses `foldl_append_eq` and
    `foldl_flatten_eq`, and `foldl_ofFn_pad` (trailing `e`s are ignored). `pairTree_eq_foldl` and `chunkFold_eq_foldl`
    show that a lane is its chunk padded by `e` up to `C` terms, using `padded e f`. `foldl_ofFn_mul` regroups
    `Fin (m·n)` into `m` blocks of `n`, which is used twice: groups × lanes, then lanes × chunk.
- **Tensor level.** `tensorMaxWith op e xs xmap = maxTree op e (numel shape) (entryAt xs xmap)` uses the row-major
  `entryAt` of `Spec/Reduce.lean`. It comes with `tensorMaxWith_eq_foldl`, and with map lemmas `map_chunkFold`,
  `map_pairTree`, `map_orderedTree`, `map_maxTree` and `map_tensorMaxWith` for `φ` with `φ (op a b) = op' (φ a) (φ b)` and
  `φ e = e'`. The map lemmas need no associativity.
- **Tests.** `Tests/OpenCLTests/OrderedTreeSpec.lean` is the test group `OrderedTreeSpec`. Its `#guard`s pin the shape on
  a free term algebra: `(l0 ⊕ l1) ⊕ (l2 ⊕ l3)`, `e` in front of every lane, and empty lanes. With string `++`, which is
  associative but not commutative, they check that the tree equals the fold for `N = 1, 31, P + 3`, and for all
  `N < 40` with `lgL, lgG < 3`. A column-major tensor case is included. At run time the group checks `P + 3` strings,
  and `max` on `Nat` up to `N = 10^6` (about 40 ms on the host).

### `ROps.max` on `Float32` is associative with identity `-∞` (`Spec/MaxFloat32.lean`)

The full proof through the IEEE model went through, with no extra hypothesis and no fallback.
- **Selection semantics.** `ROps.max x y = if y.isNaN then y else if x < y then y else x` returns one of its operands. The
  result is the last NaN or, if there is none, the first occurrence of the maximum. `+0` and `-0` compare equal, so a zero
  maximum has the sign of its first occurrence. `-∞` loses to everything except itself.
- **Lemmas.**
  - `Float32.rmax_assoc` is associativity for all `a b c : Float32`, including NaN, `±∞` and `±0`.
  - `Float32.rmax_negInf_left` and `Float32.rmax_negInf_right` hold with `Float32.negInf := Float32.ofBits 0xff800000`.
    NumLean has no name for `-∞`; core has `Float32.inf`, and `-Float32.inf` has the same bits.
  - All three are in namespace `NumLean.OpenCL.Spec`, as are their `CLFloat32` versions `CLFloat32.rmax_assoc` and
    `CLFloat32.rmax_negInf_left/right`. Those use `CLFloat32.negInf := toDevice Float32.negInf` and go through
    `CLFloat32.ext` and `toHost_max`.
- **Proof.**
  - Core's `Float32` is `ofModel :: toModel : Float32.Model`, and both `isNaN` and `<` are defined on `toModel.unpack`.
  - On canonical non-NaN unpacked floats, `<` is the order of the extended reals: `lt_iff_extReal_lt`, with
    `extReal : UnpackedFloat → EReal`. Finite pairs use NumLean's `UnpackedFloat.lt_iff_toReal_lt`, and infinities are
    `⊤`/`⊥`. So `<` is transitive and negatively transitive.
  - A left-biased selection is associative under those two properties (`sel_assoc`). The NaN cases are the `isNaN`
    branches, since `<` with a NaN on either side is false (`not_lt_of_isNaN_left/right`).
  - The left identity needs a bit fact. A non-NaN `a` with `¬(-∞ < a)` unpacks to `-∞`, and the only such bit pattern is
    `0xff800000` (`bits_eq_of_unpack_eq_negInfinity`, by `omega` on the extracted fields). Equality then follows from
    `Float32.toBits_injective`.
- **Spec.**
  - `tensorMaxWith_id_eq_maxEntry` is generic: for any `ROps R` whose `max` is associative with a two-sided identity `e`,
    `tensorMaxWith ROps.max e x (Layout.id h(n+1)) = Tensor.maxEntry x`. It goes via `tensorMaxWith_eq_foldl` and
    `Fin.foldl_succ`, which is the content of `orderedTree_succ_eq_foldl`, with the row-major reindexing done by
    `foldl_entryAt_id`.
  - Instances: `tensorMax_eq_maxEntry` on host `Float32^[n+1]` (`Buffer Float32`) and `tensorMax_eq_maxEntry_cl` on
    `(CL Float32)^[n+1]`. The right-hand side of the latter is NumLean's generic `Tensor.maxEntry`, the per-element device
    path.
- **NaN payloads are not observable from Lean (core 4.34).** The model has one NaN, and `Float32.toBits` canonicalizes
  every NaN, whatever its payload or sign, to `0x7fc00000`. This covers `ofBits 0x7fc00001`, `ofBits 0xffc00001` and
  `0/0`. So the theorems hold bit for bit as far as Lean can see. At run time both the kernel and `maxEntry` select the
  same operand position: the case split of `rmax_assoc` picks the same operand on both sides. The raw payload of the
  device result is therefore that of the last NaN, but Lean only ever sees the canonical NaN.
- **Order matters.** The selection is not commutative: `max (+0) (-0) = +0` and `max (-0) (+0) = -0`. Of two NaNs the right
  one wins, though that is invisible after `toBits`. So the strided pattern of `treeReduce`, `(v0 ⊕ v2) ⊕ (v1 ⊕ v3)`, gives
  other bits. On `[-1, -0, +0, -1]` it computes `max (max -1 +0) (max -0 -1) = max +0 -0 = +0`, while `maxEntry` (first
  occurrence) gives `-0`. A `#guard` pins this.
- **Device `max`.** It must be the select `isnan(b) ? b : (a < b ? b : a)` of `opencl/scalar.cl` (`SCALAR_OP_MAX`), not
  `fmax`. `fmax` returns the non-NaN operand, and its choice between `±0` is unspecified.
- **Tests** (`Tests/OpenCLTests/OrderedTreeSpec.lean`). The `#guard`s compare `toBits` of `tensorMaxWith ROps.max negInf`
  with `Tensor.maxEntry` and with the expected value on these inputs:
  - `+0/-0` ties, where the zero maximum is first `-0` or first `+0`;
  - NaNs from the payloads `1` and `2` plus `±∞`;
  - all `-∞`, a single `-∞`, and a single NaN;
  - a vector of `P + 3` entries with a `-0` maximum before a `+0`, with and without NaNs.

  They also pin `negInf.toBits = 0xff800000`, the NaN canonicalization, and the non-commutativity on signed zeros. The run
  group repeats the `P + 3` comparison at run time.

### The max kernel and `CLTensor.maxEntry` (`opencl/rops.cl`, `c/numleanopencl_rops.c`, `Data/CLTensor/MaxEntry.lean`)

- **Kernel mapping** (`opencl/rops.cl`). It is compiled only with `-DT=float -DR=float -DIS_COMPLEX=0` and is generic in
  `T`; `IS_COMPLEX=1` is an `#error`. `#pragma OPENCL FP_CONTRACT OFF` comes before the first kernel, and there are no
  atomics. `s_max(a, b) = isnan(b) ? b : (a < b ? b : a)`, the same select as `SCALAR_OP_MAX`.
  - `rmax_stage1(x, xoff, total, rank, ext, xstr, partials)` runs on `G = 64` work-groups. Virtual lane `v` of group `g`
    is lane `q = g·256 + v`. It folds `[q·C, min((q+1)·C, total))` with `C = (total + P - 1) / P` and `P = 16384`, from
    `-INFINITY` in increasing index (`chunkFold`). The adjacent-pair tree `buf[2sv] = s_max(buf[2sv], buf[2sv+s])` for
    `s = 1 … 128`, with a barrier per level, gives `orderedGroup`.
  - `rmax_stage2(partials, out)` runs the same pair tree over the 64 partials (`orderedTree`).
  - The literals `LOG2_LANES 8` and `LOG2_GROUPS 6` equal `maxLog2Lanes`/`maxLog2Groups` and
    `NUMLEANOPENCL_ROPS_LOG2_*` in `c/numleanopencl.h`.
  - Virtual lanes `v = lid, lid + lsz, …` at every level make the result independent of the work-group size.
    `layout_offsets` is the copy from `reduce.cl`.
- **C** (`numleanopencl_rops_max(n, inst, dflt, xs, extents, off, strides)`). It follows `reduce_run`: both programs are
  built before any allocation, a host view is uploaded to a temporary, and a layout with more than `MAX_RANK` axes is
  packed first. For the pack, `reduce_pack` of `numleanopencl_ring.c` is now the shared `numleanopencl_reduce_pack`,
  declared in the header. The partials are released after the enqueue, and the result is a pending one-element buffer.
  `total = 0`, which Lean never passes, gives a host `-∞`.
- **Lean** (namespace `NumLean.CLTensor`, module `NumLeanOpenCL.Data.CLTensor.MaxEntry`, aggregated by
  `NumLeanOpenCL.Data.CLTensor`).
  - `@[extern "numleanopencl_rops_max"] unsafe def maxEntryRaw` keeps `CLFloat32` and the borrowed
    `[Inhabited CLFloat32]`, like the other `…Raw` launchers.
  - `maxEntryImpl` passes the descriptor of `Layout.id h(n+1)`.
  - `@[expose, implemented_by maxEntryImpl] def maxEntry (x : (CL Float32)^[n + 1]) : CL Float32 :=
    Spec.tensorMaxWith ROps.max CLFloat32.negInf x (Layout.id _)`.
  - Theorems: `maxEntry_def`; `maxEntry_eq : maxEntry x = Tensor.maxEntry x` (from `tensorMax_eq_maxEntry_cl`); and
    `toHost_maxEntry : OpenCLType.toHost (maxEntry x) = Tensor.maxEntry (Tensor.toHost x)` (from `map_tensorMaxWith` with
    `toHost`, `CLScalar.atLayout_toHost` and the host `tensorMax_eq_maxEntry`).
  - The audit has a new target, the `NumLeanOpenCL.Data.CLTensor` prefix, and expects 9 sources. `Tests/OpenCLTests/Runtime.lean`
    builds `rops` with its one option set.
- **Generated C** (`lake env lean -c` on a scratch `devMax (x : (CL Float32)^[1000]) := CLTensor.maxEntry x` in
  `/tmp`). `devMax` builds the extents and strides of the one-axis descriptor: two `Array.mapMUnsafe` loops over the
  rank, not over the elements, then `loopStrides`. It then makes one call of `numleanopencl_rops_max`. There is no
  per-element loop, and `devMaxN` (generic `n`) has the same shape.
- **Counts** (asserted). One call is 2 launches and 2 allocations (partials and result), with 0 syncs, 0 bytes up and 0
  bytes down. The readback is 1 sync, 4 bytes down and 1 scalar transfer. For contrast, NumLean's generic
  `Tensor.maxEntry` on the same `(CL Float32)^[1000]` takes 999 launches and 1000 allocations and about 165 ms, against
  about 0.3 ms for `CLTensor.maxEntry`. Both times include the readback.
- **Results** (`Tests/OpenCLTests/CLTensorMax.lean`, group `CLTensorMax`, 77 cases). Inputs are raw bit patterns uploaded
  as bytes. There are 0 mismatches against host `Tensor.maxEntry` (`toBits`, through `Tensor.toHost`) in every case,
  under the local-size caps 256, 64, 7 and 1, and over 10 repeated runs. The cases are:
  - random data for `N = 1, 2, 31, 4096, 10^6, 10^7`;
  - the maximum first, last, in the middle, and twice;
  - `±0` ties in both orders, within a lane and across lanes and groups; the first zero wins;
  - NaNs with distinct payloads and signs;
  - `±∞` and all `-∞`.

  The **raw** device bits, copied on the device by `CLFloat32.replicate` and read as bytes, equal the raw bits of the entry
  that the sequential fold selects. So the Iris Xe keeps NaN payloads and signs through loads, the select and stores, and
  the last NaN wins, e.g. `0xffd00044`. No device difference was found.
- **Bandwidth.** The contiguous chunks cost bandwidth. Best of 5 runs, with the readback:

  | N | `CLTensor.maxEntry` | `CLScalar.tensorSum` (strided, coalesced lanes) |
  |---|---|---|
  | `10^6` | 0.5–0.7 ms | 0.25–0.4 ms |
  | `10^7` | 4.9–8.9 ms (4.5–8 GB/s) | 1.0–1.9 ms (21–39 GB/s) |

  The ranges are over several runs; the timings are noisy and the full suite runs slower. A variant with the same fold
  order, which loaded the `L × TILE` block of the group's chunks through local memory (TILE 16 or 32, padded rows,
  coalesced 64-byte rows), was **not faster** (5.3–6.8 ms at `10^7`). It was dropped, and the kernel is the literal
  `chunkFold`.

  Coalesced loads alone do not close the gap. A faster order-preserving variant would need another spec, for example a
  work-group that walks its contiguous range in rounds of `L` adjacent entries, combines each round with the pair tree,
  and folds the rounds left to right. That changes `orderedTree` and is later work (the benchmark step).

(Later steps add their findings here.)

### The `sumExpSub` kernel, `CLTensor.sumExpSub` and `CLTensor.logSumExp` (`Spec/SumExp.lean`, `Data/CLTensor/SoftMax.lean`)

- **Spec** (`NumLeanOpenCL/Spec/SumExp.lean`, a new module, because `Spec/Reduce.lean` stays free of `ROps`).
  `Spec.sumExpSubWith ex xs xmap m := treeSum (numel shape) (fun j => ex (entryAt xs xmap j - m))`, and
  `Spec.sumExpSub := sumExpSubWith ROps.exp`. It is the dot's strided lane/halving tree (`L = 256`, `G = 64`) with the term
  formed per element. Theorems:
  - `map_sumExpSubWith` and `map_sumExpSub` (from `map_treeSum`; `φ` preserves `0`, `+`, `-` and takes `exp` to `exp`);
  - `sumExpSubWith_eq_sum`: over an `AddCommMonoid` the tree is `∑ i : FinHTuple shape, ex (x i - m)` (an instance of
    `treeSum_eq_sum`);
  - `sumExpSubWith_id_eq_foldl` (in `SoftMax.lean`, namespace `OpenCL.Spec`): over an `AddCommMonoid` the tree at the identity
    layout is `Fin.foldl (n + 1) (fun s i => s + ex (x[i] - m)) 0`, the shape of NumLean's `Rounding.sumExpSub`. So the tree
    and NumLean's sequential definition differ only in the order of the additions.
- **Kernel** (`opencl/rops.cl`, same program as the max, options `-DT=float -DR=float -DIS_COMPLEX=0`).
  `rsumexp_stage1(x, xoff, total, rank, ext, xstr, partials, m_val, m_buf, m_on_device)`: lane `p = g·256 + v` runs
  `acc = 0; d = x[xmap i] - m; t = exp(d); acc = acc + t` for `i = p, p + P, …` (one float operation per statement, the
  OpenCL built-in `exp`, as `SCALAR_OP_EXP`), then the halving tree. `m` is the rule-2 triple `m_on_device ? m_buf[0] :
  m_val`, read once per work item. Stage 2 is `reduce_stage2` of `reduce.cl` itself (the same options, so no copy): the
  extern gets its kernel from the program `reduce`.
- **C** (`numleanopencl_rops_sumexpsub(n, inst, dflt, m, xs, extents, off, strides)`). `numleanopencl_rops_max` and it now
  share one static `rops_run` (kernel names, program of stage 2, lane and group counts, optional scalar `m`). `m` is set with
  `numleanopencl_scalar_set_args` after the 7 layout arguments: a host scalar by value (0 bytes up), a pending one as its
  `cl_mem` (no sync). `total = 0` (not reachable from Lean) gives a host `+0`, the value of the tree on no terms.
- **Lean** (module `NumLeanOpenCL.Data.CLTensor.SoftMax`, namespace `NumLean.CLTensor`).
  - `sumExpSubRaw` (extern, keeps `CLFloat32` and `[Inhabited CLFloat32]`), `sumExpSubImpl`, and
    `@[expose, implemented_by sumExpSubImpl] def sumExpSub (x : (CL Float32)^[n + 1]) (m : CL Float32) : CL Float32 :=
    Spec.sumExpSub x (Layout.id _) m`.
  - `@[expose] def logSumExp x := let m := maxEntry x; m + ROps.log (sumExpSub x m)`: NumLean's `Rounding.logSumExp` with the
    tree sum. The `log` and `+` are the device-scalar kernels, pending in, pending out, no sync.
  - Theorems: `sumExpSub_def`, `logSumExp_def`, `logSumExp_eq : logSumExp x = Tensor.maxEntry x + ROps.log (sumExpSub x
    (Tensor.maxEntry x))`, `toHost_sumExpSub` (the host value is `Spec.sumExpSub` on `Tensor.toHost x` with `toHost m`) and
    `toHost_logSumExp`.
- **Documented bound** (module doc of `SoftMax.lean`; a documented bound, not a theorem: NumLean's rounding bounds are for left
  folds, and instantiating them for a tree is out of scope). With `W = Σ exp(dᵢ)`, `dᵢ = fl(xᵢ - m)` (the same `dᵢ` on the host
  and on the device, since `-` is correctly rounded) and `N` terms:
  - the device `exp` differs from the host's by a few ulps per term (rule 5): the tests allow 8 ulp, `2^-20·W` in all;
  - between the tree on the device and the same tree on the host (`Spec.sumExpSub`): only the `exp` ulps,
    `|dev − spec| ≤ 2^-20·W·1.01 + (N+2)·2^-126`;
  - between the tree and NumLean's sequential `Rounding.sumExpSub`: the Phase 5 summation bound with this `W`,
    `|tree − seq| ≤ 2·γ(N+2)·W + (N+2)·2^-126`, plus the `exp` ulps times `W`;
  - `logSumExp`: the sum's bound divided by `max W 1` passes to the `log` (`s ≥ 1` when the maximum is finite: its term is
    `exp 0`), plus `2^-20·|log W|` for the device `log` and `2^-22·|result|` for the final addition.
- **Tests** (`Tests/OpenCLTests/CLTensorSoftMax.lean`, group `CLTensorSoftMax`, imported by `Tests.lean`). 32 `sumExpSub` and
  24 `logSumExp` cases. Data: entries in `[-5, 5)`, in `[-1000, 1000)` (almost all terms underflow), in `[-104, 0]` with the
  maximum first (terms down to the denormals); `N = 1, 31, 4096, 10^6`; one entry `-∞`; a NaN; `+∞` (`∞ - ∞ = NaN`); all `-∞`
  (`-∞ - -∞ = NaN`); host shifts `5, 0, -3.5, 40` for `N = 31, 4096`. For each case: NaN agreement with the spec on the host
  and with NumLean's sequential definition (for `N ≤ 10^6`); the bounds above against both (failing); the bits against the
  spec on the host (reported, not failing); determinism under the local-size caps 256, 64, 7, 1 and over 10 runs.
- **Results** (Iris Xe, this run). Against the spec on the host: `sumExpSub` 6 of 32 cases differ in bits, `logSumExp` 1 of 24,
  always by 1 ulp (the device `exp`); NaN cases agree. Against NumLean's sequential definitions the tree is the more accurate
  one: for `N = 10^6` and entries in `[-5, 5)`, `sumExpSub` is 19706 ulp from the host's sequential float32 fold (relative
  `2.3·10⁻³`, the fold's error; `W = 95488.263`, the device sum `95488.266`), and `logSumExp` 846 ulp; at `N ≤ 4096` the distance
  is at most 26 ulp.
- **Counters**, before readback, asserted: `sumExpSub` 2 launches, 2 allocations (the partials and the result), with a pending
  or a host `m`; `logSumExp` 6 launches (max 2, sum 2, `log`, `+`) and **4 allocations**: the max (2), the sum (2), and the
  device-scalar `log` and `+` write into an exclusive pending operand (0 allocations each, Phase 2 (i)). 0 syncs, 0 bytes up,
  0 bytes down everywhere.

### The fused softmax kernel and `CLTensor.softmax` (`opencl/rops.cl`, `c/numleanopencl_rops.c`, `Data/CLTensor/SoftMax.lean`)

- **Kernel** (`opencl/rops.cl`). `rsoftmax(x, xoff, y, yoff, total, rank, ext, xstr, ystr, m_val, m_buf, m_on_device, s_val, s_buf,
  s_on_device)`: one work item per element of the shape (global size `total`, local size NULL), `d = x[xmap i] - m; e = exp(d); q =
  e / s; y[ymap i] = q`, one float operation per statement; `m` and `s` are rule-2 triples (a pending one is read on the device, no
  sync). `x` and `y` are the same buffer with the same layout when the input is exclusive: each work item reads and writes only
  its own element, no `restrict`. The `/` is the OpenCL division: correctly rounded only on devices that guarantee it (the
  opt-in flag for devices without is out of scope, (c)), so an element may differ from the host's by the `exp` ulps and one more
  ulp.
- **C** (`numleanopencl_rops_softmax(n, inst, m, s, xs, extents, off, strides)`). Modelled on `numleanopencl_ring_axpy_self`: the
  program is built first, `numleanopencl_buffer_unshare` gives an exclusive `xs` itself (0 allocations) and a copy of a shared one
  (1 allocation, the original intact), the `cl_mem` is passed twice, `m` and `s` go through `numleanopencl_scalar_set_args`, and
  `numleanopencl_ring_launch` launches (one launch for at most `MAX_RANK` axes). In place is safe because the reductions that read
  `xs` were enqueued earlier on the in-order queue.
- **Lean** (`NumLeanOpenCL.Data.CLTensor.SoftMax`). `softmaxRaw` (extern, owned `xs`, borrowed `m`, `s`); the logical body
  `softmaxWith x m s := Tensor.ofFn fun i => ROps.exp (x[i] - m) / s`; the `…Buf` pair `softmaxBuf` (`implemented_by softmaxBufImpl`,
  with `size_softmaxBuf`); and
  `@[expose, implemented_by softmaxImpl] def softmax (x : (CL Float32)^[n + 1]) := let m := maxEntry x; let s := sumExpSub x m;
  Tensor.ofFn fun i => ROps.exp (x[i] - m) / s`. `softmaxImpl` calls `maxEntryImpl`, `sumExpSubImpl` and `softmaxBuf` (then
  `tensorOfBuffer` with the size proof), `x` owned only in the last.
- **Theorems**: `softmax_def`, `softmax_eq` (the body with `Tensor.maxEntry`, via `maxEntry_eq`), and `toHost_softmax`:
  `Tensor.toHost (softmax x) = Tensor.ofFn fun i => ROps.exp ((toHost x)[i] - m') / s'` with `m' = Tensor.maxEntry (toHost x)` and `s' =
  Spec.sumExpSub (toHost x) (Layout.id _) m'`. It is NumLean's `Rounding.softmax (toHost x)` except that `s'` is the tree sum.
- **Generated C** (`.lake/build/ir/…/CLTensor/SoftMax.c`, `softmaxImpl`; `lake env lean --root=/tmp/scratch_r9 -c` on a scratch file
  gives a call of `softmaxImpl`, which is not inlined). Three extern calls in a row, `numleanopencl_rops_max`,
  `numleanopencl_rops_sumexpsub` and `numleanopencl_rops_softmax`, no per-element loop. The layout descriptor (extents, offset,
  strides) is built once and shared by the three. `x` is never `lean_inc`'d: it is passed borrowed to the first two and owned to the
  last, and only `m` and `s` are `lean_dec_ref`'d afterwards. So an exclusive `x` is still exclusive in the last call.
- **Tests** (group `CLTensorSoftMax`): 15 softmax cases (`N = 1, 31, 4096, 10^6` with three data sets, then `-∞` first, a NaN, `+∞`
  and all `-∞` for `N = 1, 31, 4096`). Per element: NaN agreement with the spec on the host and with `Rounding.softmax`; the spec
  within `2.1·2^-20 + 2^-22` relative (+ `2^-125`); `Rounding.softmax` (for `N ≤ 10^6`) within the same plus the relative error of its
  sequential sum, `(2γ(N+2)W + (N+2)2^-126 + 2^-20 W) / max W 1`; the outputs sum to 1 within `2·2^-20 + 2^-22 + 2γ(⌈N/P⌉ + 16)`;
  determinism under the caps 256, 64, 7, 1 and over 10 runs.
- **Counters**, asserted, before readback: an exclusive `x` 5 launches, **4 allocations** (max 2, sum 2, `rsoftmax` in place); a shared
  `x` 5 launches, **5 allocations**, the original intact (re-read) and the same bits as the in-place result. 0 syncs, 0 bytes up, 0
  bytes down. The readback of the result is 1 sync, `4·N` bytes down.
- **Results** (Iris Xe). Against the spec on the host most elements differ by 1–4 ulp (the `exp` ulps of the numerator, of the device
  `s`, and the division): `N = 4096` moderate 2199 of 4096 elements, max 3 ulp; `N = 10^6` moderate 685550 of 10^6, max 4 ulp; the sum
  of the outputs is 1.000000. Against NumLean's sequential `Rounding.softmax` the largest relative distance is `1.6·10⁻³` at `N = 10^6`
  (the sequential float32 sum's error, as for `sumExpSub`) and below 10⁻⁶ at `N ≤ 4096`.

- **Benchmark rows for `maxEntry`, `logSumExp`, `softmax` (r10).** `Benchmarks/OpenCLBenchmark.lean` has the rows `maxEntry`, `logSumExp`
  and `softmax` on `(CL Float32)^[n]` against `Tensor.maxEntry`, `Rounding.logSumExp`, `Rounding.softmax` on `Float32^[n]`, with the
  method of (e) (warm-up, median of 7 trials, final readback in the wall time, device time from the profiling events, operands through
  `IO.Ref`). Sizes `n = 4096, 10^6, 10^7` (`--quick`: 4096 only). `maxEntry` and `logSumExp` are scalar rows like the dot (the CPU state
  is a `Float`), `softmax` is threaded on its output (entries converge to uniform, the sum stays 1). A `bandwidth` line (`4n` bytes over
  the median device and wall time) is printed for `maxEntry` and for `tensorSum` at the same `n`. Checksum tolerances: `maxEntry` exact,
  `logSumExp` `10⁻³`, `softmax` (sum of the output) `5·10⁻²`: the host sum is a sequential `Float32` fold. All harness checks passed
  (1 sync, 0 bytes up per trial, profiled launches = counter); `--quick` and the full run exit 0.

  Machine: Intel Core i7-1280P host, Intel Iris Xe Graphics (OpenCL 3.0 NEO, no correctly rounded fp32 divide/sqrt). Times in µs per call,
  one full run (2026-10-23):

  | row | n | CPU med | GPU wall med | GPU device med | speedup (CPU / GPU wall) | launches |
  |---|---|---|---|---|---|---|
  | maxEntry | 10^6 | 6381.8 | 252.0 | 170.0 | 25.3× | 2 |
  | maxEntry | 10^7 | 65048.6 | 4336.6 | 4264.5 | 15.0× | 2 |
  | logSumExp | 10^6 | 16294.2 | 1111.3 | 264.5 | 14.7× | 6 |
  | logSumExp | 10^7 | 159149.6 | 3969.7 | 3836.9 | 40.1× | 6 |
  | softmax | 10^6 | 25789.0 | 569.5 | 318.4 | 45.3× | 5 |
  | softmax | 10^7 | 247335.0 | 5339.8 | 4719.8 | 46.3× | 5 |

  Bandwidth of the reads (GB/s, `4n` bytes / time): `maxEntry` 23.5 (device) / 15.9 (wall) at 10^6 and 9.4 / 9.2 at 10^7;
  `tensorSum` 69.9 / 13.1 at 10^6 and 47.5 / 43.2 at 10^7. So the contiguous-chunk max tree reads about 5× slower than the strided dot
  tree at 10^7, as found in r7 (`rmax_stage1` is 4255 of 4264 µs): the contiguous chunk per lane is not coalesced. It is still 15× faster
  than the host fold and a constant number of kernels. Closing the gap needs a different order-preserving tree (and a new spec), see r7.
  In `logSumExp` and `softmax`, `rmax_stage1` is 75–85% of the device time at 10^7 (3175 of 3837, 3156 of 4720 µs).

  Caveats: one run on one shared-memory iGPU, so the wall medians at 10^6 are noisy (`logSumExp` 10^6: median 1111 µs, min 613 µs; its
  device time is 264 µs, so the rest is launch overhead of 6 launches plus the readback); the CPU side is a single thread of NumLean's
  `Float32` code; the CPU `logSumExp`/`softmax` use NumLean's sequential sums, the GPU ones a tree and the device `exp`, so the values
  differ within the tolerances above (the `logSumExp` checksums at 10^7 are 16.2928 and 16.2786).

### Closing summary of the PR #2 review (round 1)

**Style.** `CL K` / `(CL K)^[n]` / `Tensor (CL K) I` replace `KCL` in every signature, statement, binder and docstring of the library,
tests, benchmark and README (r2–r4). `CL K` elaborated everywhere; `(CL K)^[n]` needs `NumLean.Data.Tensor.Notation`. Remaining `KCL`
(the exception list, "Final exception list" above): `variable` lines and their continuation binders, instance and test-function
headers `{KCL : Type} [OpenCLType K KCL]`, the `(KCL := …)` named arguments, the declarations of `OpenCLType`, `CL`, `CLScalar`,
`CLRingScalar` with their docstrings, the README's `class OpenCLType K KCL`, and the `@[extern] unsafe def …Raw` launchers (an
`OpenCLType` binder would become an extern argument).

**API added** (namespace `NumLean.CLTensor`, on `(CL Float32)^[n + 1]`, files `NumLeanOpenCL/Data/CLTensor/{MaxEntry,SoftMax}.lean`,
specs `NumLeanOpenCL/Spec/{OrderedTree,MaxFloat32,SumExp}.lean`, kernels `opencl/rops.cl`, C `c/numleanopencl_rops.c`):
`maxEntry` (exact: `maxEntry_eq`, equal to `Tensor.maxEntry` bit for bit, via the proved order-preserving tree and the proved
associativity and `-∞` identity of `Float32` `ROps.max`), `sumExpSub`, `logSumExp`, `softmax` (host-image theorems `toHost_*`,
documented bounds, tolerance tests).

**Counts** (operands on the device, exclusive `x`; 0 syncs, 0 bytes up/down, asserted): `maxEntry` 2 launches / 2 allocations,
`sumExpSub` 2 / 2, `logSumExp` 6 / 4, `softmax` 5 / 4 (5 / 5 for a shared `x`). NumLean's generic versions: 999 / 4001 / 6999 launches
on 1000 elements.

**Tests.** `OrderedTreeSpec` (`#guard`s and a run-time group: tree shape, tree = fold, signed zeros, NaN canonicalization),
`CLTensorMax` (77 cases, 0 bit mismatches under local-size caps 256/64/7/1 and 10 repeats, raw device NaN bits), `CLTensorSoftMax`
(`sumExpSub` 32, `logSumExp` 24, `softmax` 15 cases: NaN agreement, tolerances against the spec on the host and against
`Rounding.*`, determinism, counters), and the audit (9 sources). `lake build NumLeanOpenCL tests` has no new warnings and `lake test`
exits 0 with no FAILED.

**Benchmarks** (Intel Iris Xe, speedup CPU / GPU wall): `maxEntry` 25× / 15×, `logSumExp` 15× / 40×, `softmax` 45× / 46× at
`n = 10^6` / `10^7`. The max tree reads 9.4 GB/s at 10^7 against 47.5 GB/s for `tensorSum`.

**Documentation.** README: the API entry with counts, exactness and the routing statement (generic `maxEntry`/`logSumExp`/`softmax`
stay per-element until the `tensorMax` / op-code `map` hook exists; GPU code calls `CLTensor.*`), the changed per-element row, the
new test groups and benchmark rows, the style note. `NUMLEAN_GAPS.md`: the hook entry is kept; it now names `CLTensor.*` as the local
workaround and notes that the order-preserving tree makes a `tensorMax` hook exact, so it could carry a `Lawful` law.

**Left for later** (out of scope, from (c), plus what the work found): GEMM register blocking / local-memory tiling beyond tile 16;
the zero fill of `matVecMul`/`matMul` (a NumLean API question); an opt-in flag for devices without correctly rounded `/` and `sqrt`;
a faster order-preserving max tree (coalesced loads; the spec would change with it); a theorem instantiating NumLean's rounding bounds
for the tree sum of `sumExpSub`; the NumLean hook itself.

## Phase 7: double precision and tuning for NVIDIA GPUs (2026-11-06) [done]

The backend was developed on an Intel Iris Xe, which has no `double`. This phase adds `Float64`/`Complex64` and tunes the
kernels and the runtime on an NVIDIA GeForce RTX 5070 Ti (OpenCL 3.0 CUDA, 70 compute units, 16 GB, fp64 at 1/64 of the
fp32 rate), keeping every design rule: same counters, no hidden syncs, deterministic kernels whose bits do not depend on the
device's work-group sizes, logical bodies unchanged.

### Settled in Phase 7

**(a) The 64-bit scalars.** `CLFloat64` and `CLComplex64` (`Data/Scalar/Basic64.lean`, `Float64.lean`, `Float64Algebra.lean`,
`Complex64.lean`, `Complex64Functions.lean`, `Complex64Algebra.lean`, `Elem64.lean`, `Replicate64.lean`) are the 32-bit modules
with the types, the host functions (`Float.*` for core's `Float64 = Float`, `NumLean.Float64.exact*`), the literals (`π`
`3.141592653589793`, `machinePrec` `2.220446049250313e-16`) and the externs (`numleanopencl_{float64,complex64,f64,c64}_*`)
replaced; 8 and 16 bytes. Instances `OpenCLType Float64 CLFloat64`, `OpenCLType Complex64 CLComplex64`, `CLScalar`,
`HasDefaultFlatRepr`, and `CLRingScalar` with `kind` 2 (`double`) and 3 (`double2`), so `CL Float64 = CLFloat64` and every
`TensorRingOps`/`TensorScatterAddOps` kernel runs on `(CL Float64)^[…]` and `(CL Complex64)^[…]`. The tensor kernels needed no
change (they are generic in `T`/`R`); `scalar.cl` has two precision-dependent constants: `PI_R` (`RCOps.carg`) and
`TAN_CUTOFF` (`Complex64.tan`/`tanh` switch to the asymptotic branch at `|y| > 20`, `Complex32` at 10), and the sign bit
reads 64 bits.

**(b) Enabling `double`.** The four program option strings are `NUMLEANOPENCL_{F32,C32,F64,C64}_OPTIONS` in the header; the
double ones carry `-DNUMLEAN_FP64=1`, on which the program cache (one place) checks the device's `CL_DEVICE_DOUBLE_FP_CONFIG`
(or `cl_khr_fp64` in the extensions) and passes `#pragma OPENCL EXTENSION cl_khr_fp64 : enable` as a first source string.
Without double precision the build fails with a message that names the device and `NUMLEAN_OPENCL_DEVICE`; data movement of
64-bit elements is byte-generic and works on any device. `OpenCL.deviceInfo` reports `fp64 (double precision)` and the compute
units. The `Float64` gemm keeps `gemm_tiled` (on consumer GPUs both kernels sit at the fp64 throughput, about 300 GFLOP/s here).

**(c) Tests.** The ring tests' `Ty` record takes `Comp` components (bits and width) instead of `Float32`, and every ring group
(`RingElementwise`, `RingReduce`, `RingGemv`, `RingGemm`, `RingScatter`, `RingInstance`, `RingMatrix`) also runs `Float64` and
`Complex64` with data that has mantissa bits beyond binary32. The same checks hold: NumLean's order bit for bit (elementwise,
GEMM, short GEMV, scatter), the tree within the bounds (the bounds keep `u = 2⁻²⁴`, so they are loose for `double`), identical
bits under the local-size caps, exact counters. The new group `Scalar64` covers transfers, `(1 + 2⁻⁴⁰) - 1` on pending
scalars, every real op in all host/pending combinations (basic ops and the exact ones bit for bit; the library functions within
16 ulp, 2 observed), the complex ops (algebraic ones bit for bit; functions within 16 ulp, 2 observed; `pow` normwise), both
sides of the tan cutoff, and NumLean's operators on `(CL Float64)^[…]`/`(CL Complex64)^[…]` (bit-identical to the host except
`inner`/`rnorm`, the tree). It skips on devices without fp64. The pending-scalar ops of the 64-bit modules first called the
32-bit externs (a generation slip); the element-size check in `numleanopencl_view_of` caught it, and its panic message now
gives both sizes.

**(d) The layout split.** Every kernel split the index with `ulong e[4], sa[4], sb[4]` arrays indexed at run time: NVIDIA
places them in per-thread local memory (`__local_depot`, 96 bytes stored per work item even for rank 1), which made the
one-element-per-work-item kernels instruction-bound at about 17 G elements/s (axpy 10⁷ at 200 GB/s, `float` and `double` the
same time). The split (`LAYOUT_SPLIT`, `layout_offsets`, `layout_offsets3`, in every `.cl` that has them) is now unrolled on
the vector components, in 32-bit division when the index and the extent fit; the arithmetic and the offsets are the same.
Kernels that loop over the split (`reduce_*_stage1`, `rmax_stage1`, `rsumexp_stage1`, `gemv_short`, `gemv_long`) test
`rank <= 1` once, outside the loop, and use the affine offset there; inlining the split into those loops had halved their
bandwidth. The terms and their order are unchanged.

**(e) Register-blocked GEMM.** `gemm_reg` (`opencl/gemm.cl`, under `#ifdef BM`) gives each work item `TM × TN` outputs with
register accumulators and stages `BK` slices of `A` and `B` in local memory; every output is still `acc = 0; acc = acc +
A[i,k] * B[k,j]` for increasing `k`, a separate multiply and add, out-of-range `k` never added, so its bits equal
`gemm_tiled`'s (checked against the host in the tests at `1024³`). The host (`gemm_reg_kernel`) uses it on GPUs, without the
test cap, for `Float32` (`128×128` tile, `8×8` per work item, `BK = 16`, or `64×64`/`4×4`) and `Complex32` (`64×128`, `4×8`)
when the tile gives at least half as many work-groups as compute units, else `gemm_tiled`; a configuration that does not build
or cannot run its work-group is remembered and skipped. Measured (device): `Float32` `2048³` 1.6 → 12 TFLOP/s in the harness
(about 8 TFLOP/s in the benchmark's short trials), `Complex32` `1024³` 9 → 16 TFLOP/s. FP contraction is off, so the ceiling
is half the FMA peak.

**(f) The buffer pool.** On this driver the first use of a fresh `clCreateBuffer` costs 90–240 µs (3 µs for a kernel on an
existing buffer), and the library allocates per operation. `c/numleanopencl_pool.c`: plain read-write buffers are allocated in
size classes (quarter-octave steps, at most 25% larger) and every `cl_mem` of the library is released with
`numleanopencl_release_mem`, which keeps such buffers for the next request of their class (at most a sixteenth of the device
memory or `NUMLEAN_OPENCL_POOL_BYTES`, 64 per class; classes above 1 MiB are multiples of 64 KiB). Out of memory gives the pool
back: NVIDIA defers allocations (`clCreateBuffer` succeeds; the first command on the buffer fails with
`CL_MEM_OBJECT_ALLOCATION_FAILURE`), so besides a failed `clCreateBuffer`, every enqueue that can be a buffer's first use goes
through `NUMLEANOPENCL_ENQUEUE`, which on that error (or `CL_OUT_OF_RESOURCES`) frees the pool and retries once. Checked by a
stress run against the native library: with 4.3 GB pooled, 13 live 1 GB buffers fit, as many as with the pool disabled (a first
version drained only on a failed `clCreateBuffer`, which never happens on this driver). It is safe because there is one in-order queue:
a later owner's commands run after the earlier owner's, and new buffer contents are unspecified anyway. `allocations` counts
requests, pooled or not, so every count of the tests is unchanged. `OpenCL.trimBufferPool` frees the pool,
`OpenCL.bufferPoolBytes` reports it.

**(g) Uploads.** A `CL_MEM_COPY_HOST_PTR` buffer is a fresh buffer and copies from pageable memory (4–5 GB/s here). Uploads
(`numleanopencl_alloc` with `CL_MEM_COPY_HOST_PTR`: `Tensor.ofHost`, host views, gather tables, scatter CSR, fill patterns) now
take a pooled buffer and a non-blocking write: up to 64 KB from a malloc'ed copy (the staged write of Phase 1; about 8 µs
against 270–380 µs), beyond that from page-locked staging (blocks made with `CL_MEM_ALLOC_HOST_PTR` and mapped once on a side
queue, so the blocking map waits for nothing on the main queue; the write's source is the block's host pointer and an event
callback returns the block; 12–16 GB/s). At most 256 MB of staging; without a free block the old path is taken. The bytes are
copied before the call returns, there is no sync, and the counters are as before. Downloads already run at about 15 GB/s from
pageable memory and are unchanged.

**(h) NVIDIA allocation semantics.** NVIDIA's `clCreateBuffer` succeeds for any size (the allocation is deferred), so the
`emptyWithCapacity 2^50` test failed there. `numleanopencl_alloc` rejects requests beyond the global memory
(`CL_INVALID_BUFFER_SIZE`), and `emptyWithCapacity` ignores a hint beyond `CL_DEVICE_MAX_MEM_ALLOC_SIZE`.

**(i) What did not help, or is not ours.** Spin-waiting on an event instead of a blocking read does not shorten the round trip
of a sync (100–140 µs on this system, the driver's); downloads through pinned memory are not faster; a four-way load-ahead in
the reduction loop gains about 2%. The fixed reduction tree (`256 × 64` lanes) reaches about 830 GB/s at `5·10⁷` elements, close
to the DRAM bandwidth; it was not changed (it is the spec).

### Closing summary of Phase 7

Benchmark (`lake exe openclBenchmark`, RTX 5070 Ti, device µs per repetition before → after; wall µs in parentheses where the
change is mostly latency): axpy `10⁶` 72 → 7.5 (wall 74 → 14), `10⁷` 1043 → 210; dot `4096` wall 171 → 14, `10⁶` wall 360 → 24;
gemv `10⁶` wall 85 → 25; gemm `1024³` 864 → 257, `2048³` 10586 → 2107; logSumExp `10⁶` wall 771 → 52; softmax `10⁶` wall
935 → 54, `10⁷` 722 → 187 (wall 3225 → 403); maxEntry unchanged on device (its loop got the rank-1 path, see (d)). The power
iteration example runs its 200 iterations of `n = 1024` in 15 ms against 70 ms for the host loop. New `f64` rows: axpy,
dot, gemv and gemm on `(CL Float64)^[…]`. `lake test` passes on the RTX 5070 Ti and on PoCL's CPU device (also `Scalar64`).

**Left for later.** `CLTensor.maxEntry`/`sumExpSub`/`logSumExp`/`softmax` are still `Float32` only: a `Float64` version needs
`Spec/MaxFloat32.lean`'s proofs at binary64 (the IEEE model is generic, the bit lemmas are not), `rops.cl` with `T = double`, and
the tests' bit patterns. The tolerance bounds of the ring tests could take the unit roundoff from the type (they use `2⁻²⁴`).
`gemm_reg` is tuned on one NVIDIA GPU; other GPUs fall back to `gemm_tiled` only when it does not build or run.


## Phase 8: reductions specified by NumLean's rounding laws, not by an order (2026-11-06) [done]

Owner decision: the order of the floating-point operations need only be fixed for given tensor shapes; it need not be
NumLean's sequential order, nor one fixed in Lean. Following that, the reductions promise only what NumLean's
order-agnostic rounding classes state.

### Settled in Phase 8

**(a) Admissible values.** `Data/Ring/Admissible.lean`: `CLRoundingSpec K` gives a predicate `Lawful` on host implementations
`TensorRingOps (Buffer K) K` (NumLean's `LawfulRoundingTensorRingOps` for `Float32`/`Float64`,
`LawfulRoundingComplexTensorRingOps` for `Complex32`/`Complex64`) with NumLean's generic kernel lawful
(`ArrayType.lawfulRounding…`). A value is admissible (`SumOK`, `DotOK`, `GemvOK`, `GemmOK`) when some lawful host kernel
returns it. The logical bodies of `CLScalar.tensorSum`, `tensorDot`, `tensorGemv`, `tensorGemm` are `toDevice`/`Tensor.ofHost` of
`Classical.choose` of "an admissible host result exists"; the only facts are `tensorSum_admissible`, …; the kernels stay the
`implemented_by` targets. (A subtype-returning `opaque` would need `lcProof`/`unsafeCast` in the implementation, which the audit
forbids; `implemented_by` accepts the `Classical.choose` body, and `Classical.choice` is an allowed axiom.) The definitions are
`@[expose]` so that other modules can unfold the predicates.

**(b) The instances.** `Data/Ring/Rounding.lean`: `ToReal` on `CLFloat32`/`CLFloat64` (the host value's), the transfer theorems
`CLScalar.lawfulRoundingTensorRingOps` / `lawfulRoundingComplexTensorRingOps` (one proof for every real / complex `K`, from the
agreement of `toReal`/`toComplex`, `IsFinite`, `unitRoundoff`, `underflowBound` with the host type), and the four instances. The
reduction fields come from admissibility, the elementwise fields from NumLean's generic proof through the refinement lemmas
`toHost_tensorScal`, …. Removed: the exact host-image laws of the reductions (`toHost_tensorSum`, `toHost_tensorDot`,
`toHost_tensorGemv`, `toHost_gemvRowDot`, `toHost_tensorGemm`, `toVector_tensorGemm`, `tensorSum_eq`, …). Kept: the facts about
`OpenCL.Spec` (the order the unsplit kernels use, which the tests compare against) and `Vector.map_tensorGemm`. The audit now also
checks the `CLFloat64`/`CLComplex64` models (missed in Phase 7).

**(c) Wide GEMV.** `gemv_split_partial` / `gemv_split_final` (`opencl/gemv.cl`): with fewer than 512 rows of long columns, each
row is split into `splits = min(256, ⌈512 / rows⌉, cols / 2048)` slices (`gemv_splits`, a function of the shape only), one
work-group per (row, slice) with `gemv_long`'s lane tree, then one work item per row adds its partials in slice order and applies
`alpha`/`beta`. 2 launches and 1 allocation (the partials) instead of 1 launch. Measured (RTX 5070 Ti, device): `1 × 10⁷` 1979 →
122 µs, `64 × 10⁶` ≈ 3700 → 534 µs; more work-groups did not help (the slow sequential final stage grows, the partial stage is at
the memory limit counting the reused `x`). Tests: `OpenCLTests.RingGemv.gemvSplits` mirrors the rule; split cases are checked by
the rounding sanity bound and the exact counters (+1 launch, +1 allocation), unsplit ones against `OpenCL.Spec.tensorGemv` as before.

**Left for later.** The exact "some reassociation" class in NumLean (it would imply the rounding classes, and `Lawful` would become
it); `CLTensor.maxEntry` with a coalesced tree (its exactness theorem would become a spec of the same kind); split-K GEMM for small
outputs with a long `k`.

## Phase 9: owner's list of 2026-11-06 (max tree, Float64 softmax family, lookup tables, split-K, FMA, transfer overlap)

### Settled in Phase 9

**(a) A faster exact max.** `ROps.max` is associative with identity `-∞` (proved), so every *order-preserving* tree (contiguous
chunks combined left to right) is the sequential fold. The max kernel now picks its group count from the length (a power of two,
64 to 16384, about 16 elements per lane, `rmax_groups`), and stage 2 folds the partials in contiguous runs before the pair tree;
`OpenCL.Spec.maxTreeAt` is that tree and `maxTreeAt_eq_maxTree` (`CLFloat32`, `CLFloat64`) shows it equals the logical body for
every group count. Bits unchanged (`CLTensorMax`: 77 cases under the caps). RTX 5070 Ti, stage 1 at 10⁸ elements: 409 → 843 GB/s
(16384 groups); at 10⁷ (L2): 1414 → ~2000 GB/s. A staged variant (coalesced loads through local memory, same 64 groups) was
slower (2.0 ms vs 1.0 ms at 10⁸): occupancy, not coalescing, was the limit.

**(b) The family on `Float64`.** `Spec/MaxFloat64.lean` (the `binary64` proofs: associativity and identity of `ROps.max`, the
only bit pattern of `-∞`; the precision-independent lemmas are reused), `CLTensor/MaxEntry64.lean`, `SoftMax64.lean` (generated from
the `Float32` files), `rops.cl`/`numleanopencl_rops.c` dispatch on the element size. The per-type definitions are `CLTensor.F32.*`
and `CLTensor.F64.*`; `CLTensor.maxEntry`, `sumExpSub`, `logSumExp`, `softmax`, `maxEntry_eq` are the class `CLRealTensorOps KCL`
(`CLTensor/Real.lean`), chosen by the device type (`maxEntry_float32 : maxEntry x = F32.maxEntry x := rfl`, …). NumLean defines
these functions only over real scalars, so there are no complex versions. Test group `CLTensor64`: max bit for bit against
`Tensor.maxEntry` (random, signed zeros, ±∞, NaN; caps), `logSumExp`/`softmax` within `1e-12` of NumLean's host versions.

**(c) Device-resident lookup maps.** `LookupMap` has no identity a backend could key a cache on (its run-time value is the host
table, which Lean may mutate in place when exclusive), so the resident form is a type: `CLLookupMap m n`
(`Data/CLTensor/Lookup.lean`, `c/numleanopencl_lookup.c`), logically a `LookupMap m n` (`toHost`), at run time an external
object with the table and the CSR by destination (a stable sort of `(table[i], i)`), uploaded by `ofHost` (4 allocations,
`8·(2m + 2d + 1)` bytes up). `CLTensor.gather x dmap` is `Tensor.gather x dmap.toHost` (`getElem_gather`) on `gather_blocks`
with the resident table: 1 launch, 1 allocation, 0 bytes up. `CLTensor.scatterAdd dst dmap src` is the ordered fold
`dst[map i] += src[i]` (`scatterAdd_def`) on `scatter_csr`: one work item per touched destination adds its sources in increasing
`i`, the fold's order. Test group `CLLookup`: both bit for bit against the host (`Float32`, `Complex32`, `Float64`, repeated and
untouched destinations, `m = 0`), counters with 0 bytes up per call. The audit checks the `CLLookupMap` model.

**(d) Split-K GEMM.** `gemm_splitk_partial` / `gemm_splitk_final` (`opencl/gemm.cl`): an output of fewer than 64 tiles of 16×16
with `K ≥ 2048` cuts `k` into `S = min(64, ⌈256 / tiles⌉, K / 1024)` slices (`gemm_splitk`, a function of the shape only): stage 1
is `gemm_tiled` over one slice (grid dimension 2), each slice's terms in increasing `k` from `0`, into a partials buffer; stage 2
adds each output's partials in slice order and applies `alpha`/`beta`. 2 launches and 1 allocation instead of 1 launch; tile
sizes (the test caps) do not change the bits. RTX 5070 Ti, `16 × 200000 · 200000 × 16`: 7518 → 174 µs (43×). Tests:
`RingGemm.splitKCase` (`8×200000×8`, `40×30000×24`, all four scalar types): the rounding bound against NumLean's sequential
GEMM, exact counters, identical bits over runs and caps. Benchmark row `gemm 16x200000x16`.

**(e) Opt-in FMA.** `OpenCL.enableFMA` (before init, as `enableProfiling`) or `NUMLEAN_OPENCL_FMA=1` adds `-DUSE_FMA=1` to the
options of the ring programs (`numleanopencl_ring_options`); `s_muladd(acc, p, q)` in `reduce.cl`, `gemv.cl`, `gemm.cl` is then
`fma(p, q, acc)` (complex: two nested `fma`s per component), otherwise `s_add(acc, s_mul(p, q))` (unchanged code and bits). Only
the reductions' accumulations use it: their logical bodies are admissible values and NumLean's rounding bounds hold with or without
FMA; elementwise kernels keep NumLean's bodies. `FP_CONTRACT OFF` stays (no implicit contraction anywhere). `deviceInfo` reports
it. Test group `FMA` (a child process with FMA on): GEMM (`256³` register-blocked, `17×33×9` tiled, complex, `Float64`), a
one-column GEMM and `inner` within the rounding bound of NumLean's sequential results, most GEMM entries differing in bits (so FMA
is used), `axpy` still bit for bit, repeated runs identical. RTX 5070 Ti: `Float64` GEMM `1024³` 188 → 656 GFLOP/s, `Float32`
GEMM `2048³` 7.9 → 8.8 TFLOP/s (the register-blocked kernel is bound by local-memory loads). The benchmark's `axpy f64` checksum
check used a too tight tolerance (the two sides thread different repetition counts); fixed.

**(f) Overlapping transfers with compute: implemented, opt-in.** A second queue (`xfer_queue`, `NUMLEAN_OPENCL_XFER=1`): uploads of
4 MB or more (`numleanopencl_alloc` with `CL_MEM_COPY_HOST_PTR`) write from page-locked staging on it, and the main queue gets a
barrier waiting for the write, so the upload overlaps with the commands enqueued before it and every later command follows it. A
pooled target may still be read by its earlier owner's commands on the main queue, so large buffers get a marker of the main queue
when they are released to the pool (`marks`), and a transfer write into a pooled buffer waits for that marker only
(`numleanopencl_pool_take_ordered`); main-queue reuse drops the marker (in order anyway). The main queue is flushed before each
transfer write (a driver may hold unflushed commands back). Measurements on the RTX 5070 Ti: a C harness overlaps a 16 MB
pinned write with a kernel on another queue (max instead of sum, e.g. 8.2 ms instead of 15 ms); but the library-level streaming
loop (`openclBenchmark --stream`: per repetition a fresh 16 MB `Tensor.ofHost` and a 2048³ GEMM, ≈ 2.2–2.4 ms of GEMM, ≈ 1 ms of host
copy into staging, ≈ 0.55 ms of DMA) gained only about 2% (median ≈ 2790 against ≈ 2850 µs over six runs each, within noise), and
uploads alone got slower (≈ 1.29 against ≈ 0.98 ms per 16 MB: the flush, barrier and marker per upload). So it is off by default.
Test group `Transfer`: the default is off; a child process with it on runs 30 rounds of 8 MB uploads, additions and scalings
with buffers returning to the pool and reused, then compares everything with the host bit for bit.

## Phase 10: port to NumLean `master` (`132b211`), device kernel maps (2026-11-19) [done]

Owner decisions of 2026-11-19 (Tomáš):

1. **Bump NumLean from `v4.35.0` (`68922ed`, 2026-11-02) to `master` (`132b211`)**, 491 commits. The pin is
   lifted by this decision only; steps do not change it again.
2. **A principled port, not shims.** Where NumLean's new API replaces a local workaround, the workaround goes; where
   NumLean's redesign changes what the backend should be, the backend is redesigned. Unclear choices go to the owner
   as decision questions.
3. **The device `TensorKernelOps` and `ComplexTensorKernelOps` instances are part of this phase** (NumLean's gap O9),
   not a later one: `RealModelOps` now extends `TensorKernelOps`, and without a device instance NumLean's generic
   low-priority instance runs one launch per entry (rule 9 forbids that on the algebra paths).
4. **Plan first**, then the steps in order on the branch `numlean/bump-master`.

Base: branch `numlean/bump-master` (from `main` `e70f0e3`), whose only change so far is the `require` at `@ "master"`
and the manifest at `132b211`. Never `lake clean`, never build Mathlib (cached). Rules 1–10 of this note hold.
GPU tests run on the RTX 5070 Ti; the pocl CPU device is a second check of determinism.

### What changed in NumLean (sources to read)

All in `.lake/packages/NumLean`:

- **Layout** (`ai/notes/cleanup_c5_layout_plan.md`, `## Downstream imports`): `NumLean/<Topic>/` in three tiers;
  every `NumLean.Data.*`/`NumLean.Interfaces.*` module moved. The rows naming NumLeanOpenCL give its 25 broken
  imports, e.g. `Data.Buffer{,.InPlace,.Ops}` → `Storage.Buffer*`/`Storage.BufferBuild*`/`Storage.BufferOps*`,
  `Data.Vector.TensorType{,.CopyGather}` → `Interface.Spec.TensorType{,Lemmas}`, `Interfaces.{TensorAlgebra,
  TensorScatter}` → `Interface.*`, `Data.ArrayType.{TensorType,TensorAlgebra,TensorScatter}` →
  `Interface.Host.Internal.*`, `Data.ArrayType.{,Complex}TensorRounding` → `Rounding.Internal.{Host,ComplexHost}`,
  `Data.Scalars.*` → `Scalar.*` (and `Rounding.Instances` for `*.TensorRounding`), `Data.Tensor.*` → `Tensor.*`.
- **Names** (`ai/notes/cleanup_c5_names_plan.md`, `## Downstream renames`): the qualifier `Interfaces.Algebra.` is
  dropped (17 lines here, listed under `#### Phase 2: the downstream lines`), `get_tensor*` → `getElem_tensor*`, the
  global lexicographic `<`/`≤` on products removed (search by hand: a use still type-checks with Mathlib's
  componentwise order). The dedup and removal plans list further removals (`cleanup_c5_dedup_plan.md`,
  `cleanup_c5_removal_plan.md`).
- **GEMM** (`ai/notes/gemm_batch_conj_plan.md`, `## Downstream notes`, NumLeanOpenCL item): `tensorGemm`/`tensorGemv`
  take a batch layout, `conjA`/`conjB` and `beta : Option K` (`none`: `C` is not read); new fields `tensorGemmNew`,
  `tensorGemvNew` (fresh dense row-major output, `alpha * acc`); the rounding classes gained
  `tensorGemmNew_error_le`/`tensorGemvNew_error_le` and restated the old ones.
- **Kernel maps** (`ai/notes/kernel_map_plan.md`; `NumLean/Interface/TensorKernel.lean`,
  `ComplexTensorKernel.lean`, `NumLean/Kernel/{Expr,CExpr,ComplexExpr,ComplexCExpr}.lean`): `tensorMap`,
  `tensorZip`, `tensorMapMax`, `tensorMapSum` take `f` with a `KernelExpr` `k`, parameters and `IsKernel` proof
  (from `compile_kernel`); a device instance prints `k` and ignores `f`. `Tensor.maxEntry`, `minEntry`,
  `sumExpSub`, `logSumExp`, `softmax` are written with these maps now.
- **Closed gaps of `NUMLEAN_GAPS.md`** (`ai/notes/small_api_batch_plan.md`, `## Downstream cleanup`): O1
  `Buffer.extract`, O2 `ToString`/`Repr` of `Complex32`, O3 `HasDefaultFlatRepr (X × Y)`, O11 (no zero fill: the
  `New` products), O12a/b (`.asView`, `x.head`), the exclusivity and hoisting entries (now documented in NumLean).

### Steps

- **s1. Imports and names.** Apply the layout and names tables; fix by hand what a table marks "removed" and the
  product orders. Exit: every module compiles except those that depend on s2–s4 API changes, which get the
  smallest faithful change or are listed.
- **s2. Storage API (O1, O2, O3, O12).** `CLBuffer.extract`'s logical body becomes `Buffer.extract` with the law
  `Buffer.toArray_extract`; `CLComplex32`'s `ToString`/`Repr` format through `Complex32`'s; the local
  `HasDefaultFlatRepr` product instances in tests go; `.asView`, `x.head` in the end-to-end tests. Check `Buffer`'s
  other renames used by `Data/CLBuffer/*` against `Storage/Buffer*.lean`.
- **s3. GEMM and GEMV, new signature.** `opencl/gemm.cl`, `gemv.cl`: the batch is one more grid dimension (and an
  outer loop for the split-K and split-GEMV paths), `conjA`/`conjB` are applied in the operand load as `-D` free
  uniform flags (no per-element branch), `beta = none` does not read `C`; `tensorGemmNew`/`tensorGemvNew` allocate
  the dense output and drop the fill. `Spec/` (`OpenCL.Spec.tensorGemv`/`tensorGemm`), `Data/Ring/Admissible.lean`
  (`GemvOK`, `GemmOK` with the new arguments, and the `New` forms), `Data/Ring/Rounding.lean` (the restated and new
  `*_error_le` fields). Tests `RingGemm`, `RingGemv`, `RingMatrix`, `RingInstance`, `FMA` with batches > 1, each
  conjugation flag on `Complex32`/`Complex64`, `none`, and the `New` forms; counters: `matMul` has no fill launch.
- **s4. Device `TensorKernelOps` (real).** A printer from `KernelExpr` to OpenCL C with this backend's
  `KernelCNames` (`exp`, `sin`, …, `fmin`/`fmax` replaced by the NaN-propagating `ROps.max`/`min` of `rops.cl`);
  the C runtime compiles each printed kernel once per process and caches it by the printed source string (never by a
  tree value: `KernelExpr` has no lawful `BEq`). Kernels: `map` and `zip` layout-aware, in place when the first
  operand is exclusive (rule 4); `mapMax` the order-preserving tree of Phase 9 (a) with `f` applied at the load;
  `mapSum` the `tensorSum` tree with `f` at the load. Parameters are kernel arguments, a pending device scalar
  parameter is read on the device (rule 2). Logical bodies: see question Q1. Tests: one launch per call
  (counters), bits equal to the host for `+ - * /` maps, `exp`/`sin`/… within the documented tolerance, `mapMax`
  bit for bit, `softmax` at `n = 1000` is 4 launches; `#synth` resolves to the device instance.
- **s5. Device `ComplexTensorKernelOps`.** Its own printer of the two-sorted tree (`ComplexKernelExpr`,
  `RealKernelExpr`) to `float2`/`double2` with componentwise spelled-out `*`, `/`, `cabs` (not
  `ComplexKernelExpr.toCExpr`, whose C99 complex operators are not componentwise on vector types); real parameters
  `p{i}` and complex `q{i}` as arguments. Same tests as s4 on `Complex32`/`Complex64`.
- **s6. Redesign of the real-tensor family (question Q3).** With s4, NumLean's own `Tensor.maxEntry`, `logSumExp`,
  `softmax` run as device kernels; the class `CLRealTensorOps` and `CLTensor.{F32,F64}.{maxEntry,sumExpSub,
  logSumExp,softmax}` (`Data/CLTensor/`, Phase 9 (b)) duplicate them. Measure both on the benchmark's sizes, then
  retire the duplicates; the exactness theorem of the max tree (`maxTreeAt_eq_maxTree`) moves to the `mapMax`
  kernel.
- **s7. Documentation and checks.** `NUMLEAN_GAPS.md`: remove the closed entries (O1, O2, O3, O9 "A vectorized
  element-wise `map` hook", O11, the exclusivity and hoisting entries), restate what remains against the new
  layout; `README.md`; this note's `### Settled in Phase 10` and closing summary; `lake build` and `lake test` on
  both devices; the audit (`Audit` group) extended to the kernel-map externs; the benchmark (`openclBenchmark`)
  rows for `softmax`, `logSumExp`, a `map` and a `mapSum` against the host.

### Owner answers (2026-11-19)

- **Q1. Yes.** No `LawfulTensorKernelOps`/`LawfulComplexTensorKernelOps` instance on the device. Logical bodies:
  `map`, `zip` the host instance's (the model of rule 1, under the float-semantics limitation of Phase 2 (f));
  `mapMax` the left fold (exact for the order-preserving tree, as Phase 9 (a)); `mapSum` an admissible value in the
  sense of Phase 8 (`SumOK` of the mapped entries).
- **Q2. Tags at toolchain releases, commit hashes in between.** Stable pins are NumLean tags that follow Lean core and
  Mathlib releases; between them a library may move to a NumLean commit, pinned by its full hash in the `require`
  (here `132b2114785870be9d2aab0072a1225452663e71`), never a branch name. The next toolchain tag replaces the hash.
- **Q3. Yes.** Retire `CLRealTensorOps` and the `CLTensor` softmax family in favour of NumLean's functions on the
  device kernels (s6), after measuring that nothing is lost.

### Settled in Phase 10

**(a) Imports and names (s1).** The module moves of NumLean's layout tables and the names tables applied as written; the
only proof that needed more than a rename is `Spec/MaxFloat32.tensorMaxWith_id_eq_maxEntry`: `Tensor.maxEntry` is now
`mapMax` of the identity, so the closing `rfl` goes through `Tensor.maxEntry_eq_foldl` (the kernel law).

**(b) Storage API (s2).** `CLBuffer.extract`'s logical body is `Buffer.extract` (law `Buffer.toArray_extract`); `CLComplex32`/
`CLComplex64` print through `Complex32`/`Complex64`; the local product-storage instances of the tests are gone (NumLean's
generic `HasDefaultFlatRepr (X × Y) Ks`); `.asView` in the end-to-end tests.

**(c) GEMM and GEMV (s3).** `conjA`/`conjB` (complex kinds only) and `beta = none` are build options (`-DCONJ_A=1`,
`-DCONJ_B=1`, `-DHAS_BETA=0|1`): no per-entry branch and, for `none`, no read of `C`/`y` in the kernel at all (a packed `C`
is then not copied in). The batch is grid dimension 2 of `gemm_tiled`/`gemm_reg` when it merges to one axis and nothing is
packed and split-K is not used (one launch); otherwise the host loops over the batch indices with shifted offsets (no
sync, the temporaries allocated once). `tensorGemmNew`/`tensorGemvNew`: the extern allocates the output (not filled) and
runs the product with `beta = none` into the dense row-major layout computed in Lean (`rowMajorStrides`). Admissibility
(`GemvOK`, `GemmOK`, `GemvNewOK`, `GemmNewOK`), the rounding transfers (four fields, real and complex: `toReal`/`toComplex`
rewritten as functions under `Option.map`), `OpenCL.Spec.tensorGemv` (with `starIf` and `gemvOut`) and `Vector.map_tensorGemm`
(a map commuting with `star`) restated. `matMul`/`matVecMul` are one launch fewer (O11 closed).

**(d) Kernel maps (s4, s5).** The program cache takes a generated *prelude* (`numleanopencl_get_kernel_prelude`, the text in
the key). The Lean side prints `KF1`/`KF2`/`KR1`, `KPARAMS`, `KLOAD` (`Data/Kernel/Map.lean`, `ComplexMap.lean`); real names:
OpenCL's overloaded built-ins and `k_min`/`k_max` (NaN-propagating, `ROps.min`/`max`); complex: `c_add`, `c_mul`, `c_div`,
`c_conj`, `c_make`, `c_abs` of `kcmap.cl`, the device scalars' formulas (not `ComplexKernelExpr.toCExpr`). Literals are
exact hexadecimal constants of the host value. Kernels: `kmap`/`kzip` through `numleanopencl_ring_launch` (in place; `x` is
copied when it is `y`), `kmax_stage1/2` the order-preserving tree of Phase 9 (a), `ksum_stage1/2` the tree of `tensorSum`.
Logical bodies (Q1): NumLean's generic `ArrayType` kernels for map, zip, mapMax; mapSum an admissible value
(`tensorMapSum_admissible`, `tensorCMapSum_admissible`). No lawful instance. The binders take NumLean's `RealScalarOf K R`
(`R` an `outParam`) first: without it instance search had to solve `CL R = CLFloat64` and timed out for `Complex64`. Up to 16 parameters per
kernel (`NUMLEANOPENCL_RING_MAX_EXTRA` 48). The audit covers `NumLeanOpenCL.Data.Kernel`.

**(e) The `CLTensor` softmax family retired (s6, Q3).** Measured first (device µs, RTX 5070 Ti, `openclBenchmark --family`):
`maxEntry` 16.3/23.9 against 16.5/24.1 (`10⁶`/`10⁷`), `logSumExp` 39.8/66.5 against 40.2/66.1, `softmax` 46.4/172.8 against
52.4/212.2. The owner chose to retire all of it and record the softmax difference as a NumLean gap (NumLean's softmax
computes `exp` once and makes three passes over memory). Kept: `Spec/OrderedTree`, `MaxFloat32`/`64` (the justification of
`mapMax`) and `Spec/SumExp` (the order of the device `sumExpSub`). The tests became `DeviceMaxEntry`, `DeviceSoftMax`,
`DeviceSoftMax64` (same data and tolerances; `softmax` 6 launches).

**(f) Test tolerances of transcendental maps** are relative to the sum of the magnitudes of the terms, not to the result: a
sum like `log √(v² + 1) + cos v` cancels, and two entries of `Float64` failed a result-relative 8-ulp bound on pocl.

### Phase 10 closing summary (2026-11-19)

NumLeanOpenCL builds against NumLean `132b211` (pinned by its hash) and implements its new interfaces: the batched,
conjugating GEMM/GEMV with `beta = none` and the fresh-output products, and `TensorKernelOps`/`ComplexTensorKernelOps` as
kernels printed from NumLean's kernel expressions, so that NumLean's own element-wise code, `maxEntry`, `logSumExp` and
`softmax` run on the device as written. The workarounds for gaps NumLean closed are gone (O1, O2, O3, O9, O11, O12), and
`NUMLEAN_GAPS.md` lists what remains, now including the passes of `softmax`. `lake test` passes on the RTX 5070 Ti and on the
pocl CPU device (new groups: `KernelMap`; changed: `RingGemm`, `RingGemv`, `RingInstance`, `RingMatrix`, `EndToEndMatrix`,
`Runtime`, `Audit`, the three `Device*` groups).

## Phase 11: speed of light of the core functions (2026-11-19) [done]

Ceilings on the RTX 5070 Ti (70 SMs, sustained 2860 MHz under load): device copy 775 GB/s (`Benchmarks/bandwidth_probe.c`,
400 MB; read-only streams reach about 830 GB/s), FP32 24.7 TFLOP/s with a separate multiply and add (the default,
`FP_CONTRACT OFF`) and 48.1 TFLOP/s fused (register-only probe kernels). `lake exe openclBenchmark --sol` measures at 10^8
`Float32` (past the 48 MB L2) against them.

1. **`vecMatMul` (column-major GEMV)**: `gemv_cm` / `gemv_cm_partial` (`opencl/gemv.cl`), one work item per (row, slice),
   adjacent rows adjacent, when the row stride is smaller than the column stride: 208 -> 815 GB/s at 10^4 x 10^4.
2. **The sum tree's group count** grows with the length (`Spec.reduceLog2GroupsFor`, `numleanopencl_reduce_groups`):
   64 groups, doubled while a lane has more than 32 terms, at most 1024. 64 groups leave the device latency bound (a
   sweep 64..1024: 209, 399, 722, 637, 771 GB/s). `tensorSum` 95%, `mapSum` 99% of the copy; softmax at 10^7 212 -> 140 us.
   The bits follow `Spec.treeSum`, which takes the same function of the length.
3. **GEMM**: `gemm_rc` (`opencl/gemm.cl`), for `Float32` with unit stride along `k` of A and `j` of B, dimensions
   multiples of the tile and 32-bit offsets: `vload4` global loads, the next tile prefetched into registers (two local
   buffers, one barrier per tile), float4 local reads. Same order of additions, the bits of `gemm_tiled`. 13.1 -> 15.3
   TFLOP/s exact (60% of 24.7-25.6), 14.6 -> 19.2 with FMA at a 128 x 256 tile (37-40% of 48-51). Tried and not kept:
   float4 local reads alone (no gain), `#pragma unroll` of the reduction loops, BK = 8 or 32, 4 x 8 thread tiles. With the
   global loads removed the inner loop reaches 18.7 / 23.4 TFLOP/s, so the remaining gap is the inner loop's local-memory
   reads and instruction issue; closing it would need warp-level tiling or tensor-core-free cuBLAS-style register
   tiling, not attempted.
4. **GEMM, float4 types** (`Benchmarks/gemm/`, the tuning tools): the PTX of step 3 showed `vload4` from a `float` local
   array split into four scalar `ld.shared` (alignment unknown), and the global ones too. Local tiles declared `float4`,
   global reads through `float4*` (the host requires A's and B's offsets, row strides and batch strides to be multiples
   of 4; offset-1 and offset-4 cases at 1024³ in `RingGemm`), work-groups of 128 (127-128 registers, several resident
   per SM): 128 x 64, BK = 16 exact, 64 x 128, BK = 8 with FMA. 19.2-19.7 TFLOP/s exact (78-80% of 24.7), 31-33 with FMA
   (65-69% of 48). The SASS of a tile is clean (1024 FMUL + 1024 FADD + 64 LDS.128 exact); with the global loads removed
   the loop reaches 20.6 / 36.1, so what remains is stalls (next: `ncu` through `Benchmarks/gemm/cuload.c`).
5. **GEMM of any shape: `gemm_rg`** (`opencl/gemm.cl`). Nsight Compute now runs for a normal user
   (`RmProfilingAdminOnly: 0`; `ncu` 2025.3 from CUDA 13.0, on the PTX through the CUDA driver as in step 4). Profile of
   `gemm_rc` with FMA at 4096³ (clocks locked at 2.29 GHz by `ncu`): 164 registers, 3 work-groups of 128 per SM (3 warps per
   scheduler), issue slots busy 79%, FFMA 87% of the instructions (512 of 589 per k-tile and warp); stalls per issued
   instruction: short scoreboard (local reads) 0.45, dispatch 0.30, long scoreboard 0.16, barrier 0.16. So 0.79 · 0.87 = 69%
   of the fused peak, as measured; neither tile shape (128 x 64, 64 x 128, 128 x 128, BK 8/16) nor a register cap
   (`-cl-nv-maxrregcount` 96/128) moves it (31-33 fused, 19.5-20 exact). cuBLAS SGEMM (pedantic FP32, no TF32) on the same
   card: 35.7 TFLOP/s at 4096³ and 4095³, 32.4 at 2048³: `gemm_rc` fused is at 91% of it.
   The larger gap was elsewhere: shapes that are not multiples of the tile, unaligned rows and transposed operands ran
   `gemm_reg` at 13-15 TFLOP/s (4095³: 13.6 exact, 15.2 fused, against cuBLAS 35.8). `gemm_rg` is `gemm_rc`'s pipeline
   with scalar loads through a per-work-item pointer (any strides; each operand's loads along its contiguous axis), no
   bounds checks inside the output and `K`, zero padding outside: `A` pads `-0`, `B` `+0`, so a padded product is `-0` and
   `x + (-0) = x`, `fma(-0, +0, x) = x` for every `x`. Padding with `+0` is not exact under FMA: a fused accumulator can
   round to `-0` (a tiny negative product), and `fma(+0, +0, -0) = +0` (checked with products of about `-1e-50` at
   `K = 1001`: every output `-0`, as on the host, with `-0` padding, every one `+0` with `+0` padding). 32-bit indices (the
   host checks the buffer sizes; a base index is formed only for a valid element, else all loads of that work item are
   masked). Tile by shape (speed only): the first of 128 x 128, 64 x 128, 64 x 64 (BK = 16) with at least half the compute
   units of work-groups, else 64 x 64; it replaces `gemm_reg` for `Float32` (1.3-2.5x its best tile from 200² to 4095²).
   Through the Lean API (`openclBenchmark --sol`, new rows): 2047³ 13.0 -> 17.4 TFLOP/s exact, 14.8 -> 25.9 fused; 4095³
   13.1 -> 18.3, 15.1 -> 26.8. Aligned shapes keep `gemm_rc` (ahead by 3-15%: float4 loads). Its profile: 127 registers,
   FFMA 76% of the instructions (scalar loads and their addressing), issue 79%. Not done: `cp.async` (inline PTX works in
   NVIDIA's OpenCL compiler, zero fill included, checked with a probe kernel) to drop the register staging and the local
   stores; it would be an NVIDIA-only build option.

## Phase 12: the generic launch for generated kernels (2026-11-19) [done]

The kernel language prototype (a separate project, NumLeanKernel: a typed IR with a model-polymorphic `eval` and
printers per backend) needs one entry point that this library did not have: launch a kernel whose **whole source is
text made by the caller**.

1. `numleanopencl_get_kernel_text` (`c/numleanopencl_programs.c`): the program cache with the text as the program
   (`source == NULL` in `get_program_locked`: the prelude alone). Same key rule (the text and the options), same
   build options, same forbidden flags, `-DNUMLEAN_FP64` for `double`.
2. `numleanopencl_launch_raw` (`c/numleanopencl_launch.c`): outputs (owned: in place when exclusive, a device copy
   when shared, an upload for a host view), inputs (borrowed), scalars (one by-value argument per `ByteArray`), 1 to
   3 global sizes and optional local sizes. One launch, no sync; a global size 0 makes no OpenCL call.
3. `NumLeanOpenCL/Unsafe/Launch.lean`: `CLBufferObj` (a buffer with its element type forgotten),
   `CLBuffer.toObj`/`ofObj`, `CLBuffer.launchRaw`, all `unsafe`. The module is **outside the audited prefixes**
   and not imported by `NumLeanOpenCL`: the audit's rule (every runnable definition on `CLBuffer` has a logical
   model) cannot hold for a kernel this library has never seen, so the importing library takes over that
   argument. The precompiled library `NumLeanOpenCL.Unsafe` makes it usable from `#eval`.
4. `Tests/OpenCLTests/Launch.lean`: a `saxpy` and a two-output (`Float32`, `Float64`) kernel from text against the
   host, bit for bit, with the counters (in place, shared, host views, cached build, global size 0), on NVIDIA and
   PoCL.
