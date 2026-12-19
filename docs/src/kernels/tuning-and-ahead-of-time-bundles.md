# Tuning and Ahead-of-Time Bundles

A kernel definition fixes what a kernel computes. A
[`KernelSchedule`](../api/ryft_kernels/compilation/struct.KernelSchedule.html) gives the kernel compiler hints about how
to run it, such as a number of pipeline stages, a bound on persistent workers or a limit on scratch memory. _Tuning_
compiles the same verified kernel once per schedule, times completed runs on the device and keeps the fastest
schedule. An _ahead-of-time bundle_ then stores the compiled kernel, so that a later process can load and run it
without a kernel compiler.

This chapter compares schedules for the `square_samples` kernel from [The Kernel Language](kernel-language.md) with
cuTile, measures them on an NVIDIA GPU, saves the best one as a bundle, runs the bundle and rejects a binding that does
not match it. It assumes [Using Kernels in Programs](using-kernels-in-programs.md) and [CUDA](cuda.md), which
introduces cuTile. The first program runs on a host without a GPU or the CUDA toolkit, and it compares what the compiler
reports about each schedule, not timings. The second program needs an NVIDIA GPU and the toolkit. This guide ran it
once on a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, with `tileiras` 13.3. The first program
uses this dependency entry:

```toml
{{#include ../../generated/kernels-schedules.toml}}
```

## Example

The program asks cuTile what it would do with four schedules, then checks whether cuTile can run on the devices of a
session on the host:

```rust
{{#include ../../examples/kernels/schedules.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/schedules.rs:main}}
```

```text
{{#include ../../examples/kernels/schedules_output.txt}}
```

## How Ryft Chooses and Packages a Schedule

### Legal Schedules

[`KernelCompiler::report`](../api/ryft_kernels/compilation/trait.KernelCompiler.html#method.report) describes how the
compiler would treat the definition, its target, its options and a schedule, without compiling anything. The program
prints only the settings of the three schedule hints. The default schedule requests no hint, so it has no entries.
None of these lines is a measurement. The program compiles and times nothing, so the report says which schedules could
run differently, not which one is faster.

- `Ignored("2")` means that cuTile accepts the request for two pipeline stages and compiles the same code as without
  it. Timing this schedule would measure the default schedule again.
- `Applied("2")` means that cuTile honors the bound of two persistent workers. The grid of `square_samples` has three
  points, so two workers share them, and this schedule can run differently from the default one.
- `Rejected` means that cuTile cannot honor a scratch memory limit. A schedule with a rejected setting is not legal for
  this compiler.

A schedule is legal when no setting is rejected or unreported.
[`KernelCompilerReport::tuning_key`](../api/ryft_kernels/compilation/struct.KernelCompilerReport.html#method.tuning_key)
returns no key for any other schedule, and tuning keeps only the first of several legal schedules with the same key,
so the ignored stage count would not cost a second measurement. That key also needs a code generation key from the
compiler, and cuTile computes it with `tileiras`. On the Mac where this guide was written, without `tileiras`, both the
key and a `KernelCompilerBinding` for cuTile fail with an `Unavailable` error that names the missing `tileiras` path,
so the program stops at the report. If a hint is mandatory for your kernel,
[`require_applied`](../api/ryft_kernels/compilation/struct.KernelCompilerReport.html#method.require_applied) turns an
ignored or rejected setting into an error.

### The Target and the Devices

The last two lines check the target against the session's devices. `KernelExecutionFacts::from_target` collects what
the session knows about its platform, plugin and devices, and
[`admit_execution`](../api/ryft_xla/kernels/staging/trait.KernelTarget.html#tymethod.admit_execution) decides whether
the target can run there. The CPU platform fails the first check. Tuning admits the target against these facts before
it compiles a candidate, and a bundle records them for the check when it is loaded.

### Measuring With Synchronized Timing

The following program completes the task on a GPU. It needs Linux with an NVIDIA GPU that cuTile supports, the CUDA 13
PJRT plugin, and `tileiras` from CUDA 13.3 or newer with its matching `ptxas` and `libnvvm` at `RYFT_CUTILE_TILEIRAS`.
It writes `square_samples.kernel` in the working directory. Its dependency entry adds the `cuda-13` feature:

```toml
{{#include ../../generated/kernels-bundle.toml}}
```

```rust
{{#include ../../examples/kernels/bundle.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/bundle.rs:main}}
```

[`SessionKernelTuningRunner::new`](../api/ryft_xla/kernels/tuning/struct.SessionKernelTuningRunner.html#method.new)
admits the target against the session's devices and records a fingerprint of the request. It covers the kernel, each
candidate's compiler configuration, the adapter, the devices, the
[`KernelTuningBudget`](../api/ryft_xla/kernels/tuning/struct.KernelTuningBudget.html) and the bytes
`five-samples-v1`, which name the workload. The budget allows two candidates, one warmup and five timed calls each, and
60 seconds in total. [`tune`](../api/ryft_xla/kernels/tuning/struct.SessionKernelTuningRunner.html#method.tune)
compiles each candidate, runs it on inputs of zeros and keeps the wall time of each timed call.

A device call returns to the host as soon as the work is submitted, before the device has finished it. A clock read at
that point measures only the submission. _Synchronized timing_ waits for the submitted work to complete before it reads
the clock. The tuner starts each clock before submission and stops it after completion, then ranks the candidates by
their upper median, breaking ties in candidate order. The end of the program shows the difference on a single call, as
the time after `execute_async` returns and the time after `block_until_ready`. Timings depend on the device, the
driver and the load on the machine, so the program writes them to standard error and checks only the squares.

One run on the GB10 printed a median of 455.202µs for the default schedule and 448.642µs for the schedule with two
persistent workers, chose the second one, and printed `submitted after 1.256469ms, completed after 2.025992ms` for the
single call. The two medians differ by about 1.5 % on an input of five samples, which does not show that either
schedule is faster.

[`KernelTuner::for_session`](../api/ryft_xla/kernels/tuning/struct.KernelTuner.html#method.for_session) creates a
tuner that stores results in the session's disk cache when the session has one.
[`KernelTuner::load`](../api/ryft_xla/kernels/tuning/struct.KernelTuner.html#method.load) returns a stored result for
an identical request, so a later process can skip the measurement.

### Saving and Loading a Bundle

[`Session::compile_kernel`](../api/ryft_xla/sessions/struct.Session.html#method.compile_kernel) compiles the kernel with
the best schedule into a [`CompiledKernel`](../api/ryft_xla/kernels/compilation/struct.CompiledKernel.html). It holds
the verified definition, the StableHLO module, a compilation report, compatibility metadata and the serialized XLA
executable. [`serialize`](../api/ryft_xla/kernels/compilation/struct.CompiledKernel.html#method.serialize) writes all
of it with a SHA-256 checksum, and
[`deserialize`](../api/ryft_xla/kernels/compilation/struct.CompiledKernel.html#method.deserialize) checks the checksum
and verifies the definition again. The checksum detects corruption, not a malicious producer, so load bundles only from
sources you trust.

A kernel compiled in the same session brings its own launcher, but a bundle read from bytes has none. The second
session installs the CUDA kernel runtime with
[`runtime_provider`](../api/ryft_cuda/xla/fn.runtime_provider.html), which is `unsafe` because neither XLA nor the CUDA
driver can check that native code matches its declared parameters and stays within its buffers. The `SAFETY` comment
states why this program meets the conditions of that function.

[`Session::load_kernel`](../api/ryft_xla/sessions/struct.Session.html#method.load_kernel) never runs the compiler. It
first compares the configuration of the binding that you pass with the configuration stored in the bundle, then
compares the facts of the live devices with the stored ones. Only then does XLA restore the executable and check its
devices and signature. The program loads the bundle with the binding that compiled it and checks the squares against
the interpreter. It then passes a binding with a different cluster size, which fails the first comparison with the
message `compiler binding configuration mismatch`. On the GB10, the program printed
`squares = [4.0, 1.0, 9.0, 16.0, 25.0]` and then `invalid compiled kernel: compiler binding configuration mismatch`.
According to the source, a bundle loaded on a GPU with a different compute capability, or on another platform, fails
the second comparison with `live execution compatibility mismatch`, which this guide has not run. Recompile the kernel
for that device instead.

## Further Examples

- [Choosing a Schedule](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#choosing-a-schedule)
  in the kernel README compares the keys of two schedules with Mosaic GPU, which compiles without a GPU.
- [Selecting a Warmed Program](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#selecting-a-warmed-program)
  chooses among several implementations of the same calculation at run time.
- The [CUDA](cuda.md) chapter saves a cuTile artifact without XLA and launches it on a GPU.
