# Device scalars

A device scalar `CL K` is the device type of a host scalar `K`: `CL Float32 = CLFloat32`, `CL Float64 = CLFloat64`,
`CL Complex32 = CLComplex32`, `CL Complex64 = CLComplex64`. The class `OpenCLType K KCL` gives it, with
`OpenCLType.toDevice : K → CL K` and `OpenCLType.toHost : CL K → K`, which are inverse. `CL K` is a reducible
`abbrev`, so instance search sees `CLFloat32`. The sources are `NumLeanOpenCL/Data/Scalar/` and
`c/numleanopencl_scalar.c`.

## Representation

```lean
structure CLFloat32 where
  private ofModel :: private model : Float32
  private tag : Unit
```

and the same around `Float64`, `Complex32` and `Complex64`. Logically a device scalar is its host value, and
`toDevice (toHost a) = a` holds by eta. The field `tag` keeps the structure boxed: a structure whose one field is a
`Float32` would be an unboxed `float` at run time. At run time a device scalar is a `lean_object*` in one of two
states:

* **host**: a `ByteArray` of the bytes of the value. Literals, casts, `toDevice`, and every operation whose operands
  are all host give a host scalar: no kernel, no upload, no sync.
* **pending**: the one-element device buffer that a device command writes: `x[i]` of a device tensor, a
  reduction, or an operation with a pending operand. Nothing waits for it.

Code generic in the scalar that selects by platform takes its device branch at `CL Float32` and `CL Float64`
(`HasPlatform`, `gpu`). The complex device scalars have no platform of their own: complex code selects by its real
scalar.

**Decision: the state is a function of the data flow only.** A pending scalar never becomes host: there is no memo
after a sync, and the runtime never polls the status of a command. So a program always takes the same path, and
reading a pending scalar twice syncs twice. Keeping the value of a synced scalar was left for later, should a
measurement show that it matters.

## Operations

* **All operands host**: the operation runs on the host as Lean's compiled code of the logical body, so it computes
  exactly the host's value. A copy of the operations in C was rejected: NumLean defines the complex functions in
  Lean, and a C copy could drift from them.
* **A pending operand**: one launch of the scalar kernel (`opencl/scalar.cl`, one work item), whose result is a
  pending scalar. An operand that the operation holds the only reference to is overwritten in place.
* **Operations that return host data** (comparisons, `decide` on them, `==`, `isNaN`, `isFinite`, `floorInt`,
  `toString`, `repr`): through `toHost`, so one sync per pending operand and none for a host one.
* **A device scalar as an argument of a tensor kernel** (`alpha`, `beta`): a host scalar is passed by value, a
  pending one as its one-element buffer, read by the kernel on the device. So `2 • x` uploads nothing, and a scaling
  by the result of a reduction never waits for the device.

## Powers

`x ^ n` has the cases of the host's power (NumLean's `Float32.powNat`, `Complex32.powNat`, …): `1`, `x`, `x * x`,
`x * x * x` for `n ≤ 3`. So `npow_two` and `npow_three` of the rounding laws hold, and a pending real operand costs
`n - 1` launches and no sync. Above `3`, and for a negative exponent, a real power is `pow`, an elementary function
(below), and a complex one repeated squaring. A complex power is always one launch, of the kernel `scalar_cpow`, which
multiplies by no `1`: `(1, 0) * z` differs from `z` at signed zeros and non-finite components.
`Tests/OpenCLTests/ScalarPow.lean` compares the bits with the host's at such operands. `‖x‖₂²` is `x ^ 2`, and
`re ^ 2 + im ^ 2` at a complex scalar.

## Elementary functions

The elementary functions of a device scalar (`exp`, `log`, the trigonometric and hyperbolic functions and their
inverses, `exp2`, `log2`, `log10`, `cbrt`, `pow`, `atan2` of the real ones; `exp`, `log`, the trigonometric and
hyperbolic functions, `pow` and `arg` of the complex ones) have the host's function as their logical body. No
standard fixes the last bit of these functions, and a device's built-ins differ from the host's C library on some
arguments. Where they run is chosen once per process by `NUMLEAN_OPENCL_SCALAR_FN` (`NumLean.scalarFnOnDevice`,
`Data/Scalar/Basic.lean`):

| `NUMLEAN_OPENCL_SCALAR_FN` | where | host operand | pending operand | bits |
|---|---|---|---|---|
| unset, or anything but `device` | the host's C library | no OpenCL call | read back first: 1 sync | the logical body's |
| `device` | the device's OpenCL built-in | 1 launch, a pending result | 1 launch, no sync | the device's, not the logical body's |

Either way the result does not depend on whether the operand is host or pending. `device` is an explicitly unsound
opt-in: a theorem about the logical body is false of what runs on some arguments.

A device kernel that calls an elementary function (`x.map fun v => ROps.exp v`, `softmax`, the `exp`, `log`, …
primitives of the kernel language) always runs the device's built-in. Its semantics is the kernel language's
reference at `CL K`, whose `ROps.exp` is the scalar function, the host's. So by default a scalar `ROps.exp x` and the
same `exp` inside a kernel may differ in the last bit, and a `native_decide` that compares such a kernel with its
semantics can prove `False`. **Decision (2026-11-23): this inconsistency is accepted and documented**, against the
alternatives: non-deterministic scalar functions, or element-wise maps that move to the host. Correctly rounded
`exp` and `log` shared by the host and the device would close it.

The device compiler does not evaluate elementary functions when it builds a kernel: NVIDIA's compiler folded calls
on literals with other bits than the device computes at run time, so the code generator passes such an argument
through a `volatile` local (`k_opq`). Trusted: that no device compiler folds through a `volatile`.
`Tests/OpenCLTests/Forged.lean` tests it with `NUMLEAN_OPENCL_SCALAR_FN=device`.

## Floating-point semantics

The logical model of a device scalar is the host scalar, so the proofs are sound relative to the assumption that the
device computes every floating-point operation (`+ - * /`, `sqrt`, `fma`) exactly as the host does. Kernels are
built with `FP_CONTRACT OFF` and without relaxed-math options, and with `-cl-fp32-correctly-rounded-divide-sqrt`
when the device supports it. A device without correctly rounded `/` and `sqrt` is not refused (Intel's integrated
GPUs are such devices); the tests print the bitwise comparison with the host and do not fail on it. An opt-in flag
for such devices is open.

## Double precision

`CLFloat64` and `CLComplex64` (`Data/Scalar/Basic64.lean`, `Float64*.lean`, `Complex64*.lean`) are the 32-bit
modules with the types and constants replaced. The kernels are the same sources built with `double` and
`-DNUMLEAN_FP64=1`, on which the program cache enables `cl_khr_fp64`. On a device without double precision the build
of the first such kernel stops the program with a message that names the device; data movement of 64-bit elements
is byte-generic and works on every device.
