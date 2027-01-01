# Triton

This chapter asks whether Triton can compile the `square_samples` kernel from [The Kernel Language](kernel-language.md)
for a given GPU, chooses compiler options and separates the three things a machine may or may not be able to do with the
kernel: lower it, compile it and execute it. It assumes The Kernel Language, and its GPU program selects the compiler
with the binding from [Using Kernels in Programs](using-kernels-in-programs.md#compiling-the-call).

`ryft-triton` translates a verified kernel into Triton IR (TTIR) and passes it to the Triton compiler that is linked
into Ryft's native XLA archive. That compiler produces NVIDIA PTX or an AMD code object (HSACO) in your process, without
Python, JAX or a GPU. Each phase has its own requirements:

| Phase       | What happens                            | What it needs                                      |
|-------------|-----------------------------------------|----------------------------------------------------|
| Lowering    | Ryft builds a TTIR module               | The `triton` feature on any host                   |
| Compilation | Triton emits PTX or HSACO               | A native archive that contains the compiler        |
| Execution   | CUDA or HIP launches the kernel         | A supported GPU and the matching PJRT plugin       |

On Linux, enabling `triton` together with `cuda-13`, `cuda-12` or `rocm-10` selects a GPU archive that contains the
compiler. The ROCm archive compiles only for AMD. With the default archive selection, omitting those plugin features or
building on macOS links the CPU archive, which has no Triton compiler. The first program below ran on an Apple silicon
Mac and therefore reaches the end of lowering and no further. The second program needs a GPU and ran on a DGX Spark.

## Example

The program builds a report for one set of options, checks admission of `square_samples` for two CUDA targets and tries
a kernel that Triton cannot compile. The `cuda` feature enables PTX artifacts and the CUDA launcher. This dependency
entry selects neither CUDA plugin, so the program runs on any host that builds the XLA CPU archive.

```toml
{{#include ../../generated/triton-admission.toml}}
```

```rust
{{#include ../../examples/triton/admission.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/triton/admission.rs:kernel}}

{{#include ../../examples/triton/admission.rs:main}}
```

Look for the three diagnostics after the settings. On the CPU archive the `12.1` request reaches the compiler
availability check. The `7.5` request fails on the target. The last line lists the supported parameter types. Notice
that `F64`, used in `square_doubles`, is missing.

```text
{{#include ../../examples/triton/admission_output.txt}}
```

## How Admission Works

_Admission_ checks, before anything is compiled, that a compiler can implement a verified kernel for a target with the
given options and schedule.
[`KernelCompiler::admit`](../api/ryft_kernels/compilation/trait.KernelCompiler.html#tymethod.admit) answers that
question without producing an artifact. Compilation performs the same checks again before calling the native compiler.

### Options and the Report

[`Options`](../api/ryft_triton/kernels/struct.Options.html) holds Triton's own settings. `with_warp_count(8)` requests
eight warps per program instead of the default four, and accepts only one, two, four or eight. The pipeline depth is a
[`KernelSchedule`](../api/ryft_kernels/compilation/struct.KernelSchedule.html) setting, shared by all compilers. Triton
accepts one to eight stages and uses two when none is requested.

The report lists how Triton would treat each request. Both requests are `Applied`. The `layout` and `element_type`
entries describe the `f32` input and output buffers, which Triton passes as one global pointer each.

Add `.with_buffering_depth(2.try_into()?)` to the schedule and run the program again. The report gains the line
`buffering_depth: Rejected { requested: "2", reason: "Triton has no buffering-depth override" }`, and admission for
`12.1` now fails with "invalid Triton configuration: Triton supports at most eight pipeline stages and no
buffering-depth override". A report never fails. It records what the compiler would ignore or reject, and admission
refuses the rejected buffering depth. Remove `.with_buffering_depth(2.try_into()?)` to see the compiler availability
check again.

### Pipeline Stages per Loop

A [bounded loop](kernel-language.md#prefetching-tiles-in-a-bounded-loop) can override the kernel default. For
example, `#[pipeline(stages = 3)]` on `while i < count` requests three stages if `i` starts at zero, advances by one
and `count` stays fixed. The runtime count can be zero or exceed the bound. The bound still limits execution.

Ryft lowers loops with [proven bounds](../api/ryft_kernels/compilation/struct.VerifiedKernel.html#method.loop_bounds)
to `scf.for` even without a hint. Only an explicit hint sets `tt.num_stages` on the loop. This can make additional
loads eligible for pipelining, even when the count matches the kernel default. The report marks the hint as
`Applied` and gives its source location. Triton decides which loads to move. A loop with a changing limit keeps
its predicate in `scf.while` and reports any hint as `Ignored`.

### Targets

[`Target`](../api/ryft_triton/kernels/enum.Target.html) names a CUDA compute capability or an AMD processor. Triton
admits CUDA `8.0`, `9.0`, `10.0`, `10.3`, `11.0`, `12.0` and `12.1`, and AMD `gfx90a` and `gfx942`. Compute capability
`11.0` requires CUDA 13. The `7.5` line shows that a real GPU can still be rejected because Ryft has not qualified
its target. The [`ryft-triton`
README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md#supported-contract) records which
targets have been tested on hardware.

For matrix products that can use architecture-specific instructions, the compiler adds the accelerated feature
suffix automatically. For example, requesting `10.3` for a 128 × 128 `BF16` product yields PTX targeting `sm_103a`.
The device must match that exact compute capability.

### Supported Operations

The last line comes from `square_doubles`, which squares `F64` samples. The kernel is valid, and the host interpreter
could run it, but Triton admits only static, unsharded, dense row-major device arrays of `F16`, `BF16`, `F32`, `I32`,
`I64` or `U32` as parameters. Admission names the contract it cannot implement, so you can tell that the data type is
the problem and not the target. The README lists the
[array operations](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md#array-operations) and
[windows and copies](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md#windows-and-copies)
that Triton admits. When an instruction in the body is the problem, the error also gives its location in your source.

### Lowering, Compilation and Execution

Admission runs its checks in a fixed order. It validates the target, checks the parameters, lowers the body to TTIR,
checks that the `cuda` feature can hold the artifact and finally asks the linked archive whether it contains a Triton
compiler for the target. The `12.1` line therefore says more than it seems. Triton accepted the target, the parameters
and every instruction of `square_samples`, and the program got as far as a TTIR module. Only the last check failed,
because the CPU archive has no Triton compiler.

[`Compiler::new`](../api/ryft_triton/kernels/compiler/struct.Compiler.html#method.new) reads the versions of the linked
compiler once and opens no GPU. With a CUDA archive it can run `ptxas --version` for that purpose. The same program on
Linux with `triton` and `cuda-13` would reach the native compiler. The CUDA 13 archive compiles for NVIDIA targets, and
with the `rocm` feature also for AMD targets, without either GPU. Compiling PTX establishes that the code generator
accepts the kernel. It does not establish that the kernel runs or computes the right values, which only execution on the
device shows.

## Running on a GPU

The second program compiles the kernel for the first CUDA device and runs it there. It needs Linux, a
[supported CUDA device](#targets), the CUDA 13 archive and the CUDA 13 PJRT plugin, which `triton,cuda-13` selects.
For this guide it ran on a DGX Spark with one NVIDIA GB10 (compute capability 12.1), the CUDA 13 PJRT plugin and the
CUDA 13.4 runtime libraries. It printed `parameter: f32[5]` twice, once for the samples and once for the squares, and
then `squares: [4.0, 1.0, 9.0, 16.0, 25.0]`.

```toml
{{#include ../../generated/triton-run.toml}}
```

```rust
{{#include ../../examples/triton/run.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/triton/run.rs:main}}
```

The program compiles twice, once explicitly and once through the session, so that each phase is visible.
`kernel.compile` returns a [`CompiledKernel`](../api/ryft_triton/kernels/struct.CompiledKernel.html) that owns the PTX
and the parameter types in launch order. It touches no device. A
[`KernelCompilerBinding`](../api/ryft_xla/kernels/staging/struct.KernelCompilerBinding.html) then pairs the same
compiler, target, options and schedule with
[`TritonCustomCallAdapter`](../api/ryft_triton/xla/struct.TritonCustomCallAdapter.html), which embeds the PTX in an XLA
custom call. Selecting the binding for the session makes every kernel call on device arrays use Triton. Calling
`square_samples(&input)` on the placed samples compiles the kernel and launches it on the GPU, and `copy_to_host` waits
for the result. In the run on the DGX Spark, the result of the program that XLA executed was the Triton kernel's custom
call, so the squares that the assertion compares with the interpreter came from the GPU.

The program contains no `unsafe` code. For kernels compiled through a binding, Ryft supplies the CUDA launcher and knows
the buffer ABI that it generated. An executable restored from bytes or a hand-written custom call is different. It
requires you to install the CUDA runtime provider yourself, an `unsafe` step whose obligations the [`ryft-triton`
README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md#loading-a-compiled-kernel) describes.

### Reloading a Compiled Kernel

Save the bytes from `compiler.configuration_key(&target, &options, &schedule)?` beside the
[serialized XLA bundle](tuning-and-ahead-of-time-bundles.md#saving-and-loading-a-bundle). In a new session, use
[`Compiler::from_configuration`][restore] with those bytes and rebuild the binding with the same target, options and
schedule. The restored compiler can check compatibility and serve cache hits. A miss that needs new code requires a
live compiler.

The [CUDA adapter tests][tests] reload a tiled sum and an `F16` matrix product, then run each twice on the same
inputs. One dot product adds 1 to 2,048. An `F16` result would round down to 2,048, so checking for 2,049 also
checks `F32` accumulation. Try the [execution tests][execution] on a supported GPU. They also check that a binding
for a different architecture fails before launch.

For AMD, enable `triton,rocm-10`, select `Platform::Rocm` and use `Target::Rocm` for the device architecture. The ROCm
XLA adapter accepts only `F32` buffers. Its reload test therefore uses a masked vector sum. Compiling the HSACO for
`gfx90a` or `gfx942` on a host checks the artifact. Execution of the reload test on AMD hardware remains unverified.

## Further Examples

- The [`ryft-triton` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md) compiles a
  kernel for AMD targets without a GPU, saves a compiler configuration and loads a compiled kernel on another machine.
- [CUDA](cuda.md) compiles the same kernel with cuTile and runs a precompiled cubin.
- [Mosaic GPU](mosaic-gpu.md) compiles it for supported NVIDIA GPUs through the CUDA plugin.
- [Tuning and Ahead-of-Time Bundles](tuning-and-ahead-of-time-bundles.md) compares schedules with cuTile and saves a
  compiled kernel for later use. Triton schedules are passed to the binding in the same way.

[execution]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md#gpu-execution
[restore]: ../api/ryft_triton/kernels/compiler/struct.Compiler.html#method.from_configuration
[tests]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/src/xla.rs
