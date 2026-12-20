# Tuning and Ahead-of-Time Bundles

A kernel definition fixes what a kernel computes. A
[`KernelSchedule`](../api/ryft_kernels/compilation/struct.KernelSchedule.html) gives the kernel compiler hints about how
to run it, such as a number of pipeline stages, a bound on persistent workers or a limit on scratch memory. _Tuning_
compiles the same verified kernel once per schedule, times completed runs on the device and keeps the fastest
schedule. An _ahead-of-time bundle_ then stores the compiled kernel, so that a later process can load and run it
without a kernel compiler.

This chapter compares schedules for the `square_samples` kernel from [The Kernel Language](kernel-language.md) with
cuTile. It assumes [Using Kernels in Programs](using-kernels-in-programs.md) and [CUDA](cuda.md), which introduces
cuTile. The first program compares compiler reports on a host without a GPU or the CUDA toolkit. The second needs an
NVIDIA GPU. It measures two schedules, saves the winning kernel and its configuration, then reloads them and checks all
five squares. A later process can skip the measurements and run the same bundle without the toolkit.

Use the following dependency entry for the first program.

```toml
{{#include ../../generated/kernels-schedules.toml}}
```

## Example

The program asks cuTile how it would handle four schedules, then checks whether cuTile can run on the host session's
devices.

```rust
{{#include ../../examples/kernels/schedules.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/schedules.rs:main}}
```

Check which hint cuTile applies, which it ignores and which it rejects. The final line explains why the CPU session
cannot execute even the default schedule.

```text
{{#include ../../examples/kernels/schedules_output.txt}}
```

## How Ryft Chooses and Packages a Schedule

### Legal Schedules

[`KernelCompiler::report`](../api/ryft_kernels/compilation/trait.KernelCompiler.html#method.report) describes how the
compiler would treat the definition, its target, its options and a schedule, without compiling anything. The program
prints only the settings of the three schedule hints. The default schedule requests no hint, so it has no entries. The
report tells you which schedules could run differently. Measuring their speed requires running the kernel.

- `Ignored("2")` means that cuTile accepts the request for two pipeline stages and compiles the same code as without
  it. Timing this schedule would measure the default schedule again.
- `Applied("2")` means that cuTile honors the bound of two persistent workers. The grid of `square_samples` has three
  points, so two workers share them, and this schedule can run differently from the default one.
- `Rejected` means that cuTile cannot honor a scratch memory limit. A schedule with a rejected setting is not legal for
  this compiler.

The report alone cannot prove that a schedule will compile. Use
[`require_applied`](../api/ryft_kernels/compilation/struct.KernelCompilerReport.html#method.require_applied) if a
particular hint is mandatory. It turns an ignored or rejected setting into an error.

To compare schedules, Ryft uses
[`KernelCompilerReport::tuning_key`](../api/ryft_kernels/compilation/struct.KernelCompilerReport.html#method.tuning_key)
to combine the report with the compiler's code generation key. A rejected or unreported setting prevents Ryft from
identifying equivalent schedules. The tuner keeps those requests separate. Of several schedules with the same key it
keeps only the first, so requesting two ignored stages would cost no additional measurement. Listing exactly the same
schedule twice is an error.

Computing cuTile's code generation key reads the installed `tileiras`, `ptxas` and `libnvvm` files without starting a
compiler process. Without the toolkit, that query and construction of a live `KernelCompilerBinding` fail with an
`Unavailable` error naming the missing file. That is why the first program stops at reporting settings and checking the
platform.

### The Target and the Devices

The last two lines check the target against the session's devices. `KernelExecutionFacts::from_target` collects what
the session knows about its platform, plugin and devices, and
[`admit_execution`](../api/ryft_xla/kernels/staging/trait.KernelTarget.html#tymethod.admit_execution) decides whether
the target can run there. The CPU platform fails the first check. Tuning admits the target against these facts before
it compiles a candidate, and a bundle records them for the check when it is loaded.

### Measuring With Synchronized Timing

To tune on Linux, use a supported NVIDIA GPU and the CUDA 13 PJRT plugin. Set `RYFT_CUTILE_TILEIRAS` to the path of
`tileiras` from CUDA 13.3 or newer, with matching `ptxas` and `libnvvm`, as in [The Toolchain](cuda.md#the-toolchain).
The dependency entry adds the `cuda-13` feature.

```toml
{{#include ../../generated/kernels-bundle.toml}}
```

In a project directory that only you control, use `cargo run`. The program writes `square_samples.kernel` and
`square_samples.config` there, replacing any earlier pair. It then loads native code from those files. Use only files
from your own trusted build.

```rust
{{#include ../../examples/kernels/bundle.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/bundle.rs:main}}
```

[`SessionKernelTuningRunner::new`](../api/ryft_xla/kernels/tuning/struct.SessionKernelTuningRunner.html#method.new)
admits the target against the session's devices and records a fingerprint of the request. It covers the kernel, each
candidate's compiler configuration, the adapter, the devices, the
[`KernelTuningBudget`](../api/ryft_xla/kernels/tuning/struct.KernelTuningBudget.html) and the bytes `five-samples-v1`,
which name the workload. The budget allows two candidates, one warmup and five timed calls each. Ryft checks the
60-second budget between steps, including preparation. A call already in progress can take it past that limit.

[`tune`](../api/ryft_xla/kernels/tuning/struct.SessionKernelTuningRunner.html#method.tune) compiles each candidate and
runs it on five zeros. The later correctness check uses the five actual samples. If the values affect the work a kernel
does, use
[`with_seed_inputs`](../api/ryft_xla/kernels/tuning/struct.SessionKernelTuningRunner.html#method.with_seed_inputs) to
supply representative inputs. Give the generator an identity that changes with the data distribution and random seed so
you can reuse measurements for the same workload.

To time the loaded kernel, first wait for the input transfer with `input.block_until_ready()`. Start the clock just
before `execute_async`. Its return tells you how long submission took, but the device may still be working. Read the
same clock again after `execution.block_until_ready()` to include the wait for completion. Copy the output back to the
host only after this second reading.

The tuner also measures wall time from submission through completion. It ranks the candidates by their upper median,
breaking ties in candidate order. With five timed calls, sort the durations and compare the third value for each
schedule.

An earlier version of this program ran on a DGX Spark with one NVIDIA GB10, CUDA 13.4 runtime libraries and `tileiras`
13.3. The tuner measured medians of 455.202µs for the default schedule and 448.642µs for two persistent workers, so it
chose the latter. A difference of about 1.5% on five samples in one run is too small to establish a general advantage.
Repeat the comparison on your own device and workload.

The single call after loading printed `submitted after 1.256469ms, completed after 2.025992ms`. That earlier version
started the clock before checking that the input was ready, so the interval may include part of the transfer.

[`KernelTuner::for_session`](../api/ryft_xla/kernels/tuning/struct.KernelTuner.html#method.for_session) creates a
tuner that stores results in the session's disk cache when the session has one.
[`KernelTuner::load`](../api/ryft_xla/kernels/tuning/struct.KernelTuner.html#method.load) returns a stored result for
an identical request, so a later process can skip the measurement.

### Saving and Loading a Bundle

[`Session::compile_kernel`](../api/ryft_xla/sessions/struct.Session.html#method.compile_kernel) compiles the kernel with
the best schedule into a [`CompiledKernel`](../api/ryft_xla/kernels/compilation/struct.CompiledKernel.html). It holds
the verified definition, the StableHLO module, a compilation report, compatibility metadata and the serialized XLA
executable. [`serialize`](../api/ryft_xla/kernels/compilation/struct.CompiledKernel.html#method.serialize) writes all of
it with a SHA-256 checksum, and
[`deserialize`](../api/ryft_xla/kernels/compilation/struct.CompiledKernel.html#method.deserialize) checks the checksum
and verifies the definition again. The checksum detects corruption. It cannot authenticate the producer.

Save two files because the receiving process must reconstruct the compiler binding that the bundle expects. Before
compilation, the program calls
[`configuration_key`](../api/ryft_kernels/compilation/trait.KernelCompilerConfiguration.html#tymethod.configuration_key)
with the live target, default cuTile options and winning schedule. It saves the resulting bytes in
`square_samples.config` alongside the XLA bundle in `square_samples.kernel`. The key records the compiler settings and
the digests of the tools and Ryft's lowering, leaving out machine paths.

To try the receiving side, start a new process with `cargo run -- --load-trusted` in the same project directory. Expect
`squares = [4.0, 1.0, 9.0, 16.0, 25.0]`. This path skips tuning, kernel compilation and the final test that deliberately
changes the compiler options.

On another machine, use a compatible GPU and the same CUDA runtime and PJRT plugin. The executable looks for the plugin
at the path that the build script recorded, which can differ across machines. Copy the project sources, lockfile and
both trusted files to a directory you control. Run `cargo run -- --load-trusted` there to build the Rust program with
the same Ryft revision and features and the local plugin path. Loading the saved kernel requires no CUDA toolkit.

The receiving process takes the schedule from the bundle's compiler report and the target from its own GPU. The cuTile
constructor
[`from_configuration`](../api/ryft_cuda/kernels/cutile/compiler/struct.Compiler.html#method.from_configuration) checks
the saved key against Ryft's current lowering. The restored compiler can reproduce the key for the recorded
configuration without reading the toolkit. It cannot admit or compile a new kernel. To recreate the binding, pass that
compiler, the target, the original options, the schedule and the same cuTile adapter to `KernelCompilerBinding::new`. If
you change the example to use custom options, supply them on both sides.

A bundle read from bytes has no launcher. The receiving session installs the CUDA kernel runtime with
[`runtime_provider`](../api/ryft_cuda/xla/fn.runtime_provider.html), which is `unsafe` because neither XLA nor the CUDA
driver can check that native code matches its declared parameters and stays within its buffers. The `SAFETY` comment
explains why this program meets those obligations.

[`Session::load_kernel`](../api/ryft_xla/sessions/struct.Session.html#method.load_kernel) first compares the binding
with the configuration stored in the bundle, then compares the live execution facts with the stored ones. Only then does
XLA restore the executable and check its devices and signature. A different target may already prevent reconstruction of
the binding. If the binding matches but the execution facts differ, loading fails with
`live execution compatibility mismatch`. Recompile for the new device.

The default run also tries a live binding with a different cluster size. Expect
`invalid compiled kernel: compiler binding configuration mismatch` after the squares. The [GB10
run](../reference/platform-support.md#evidence) checked both the squares and this diagnostic using the original live
binding for the successful load. It did not test rebuilding the binding from disk or running in a fresh process.

## Further Examples

- [Choosing a Schedule](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#choosing-a-schedule)
  in the kernel README compares the keys of two schedules with Mosaic GPU, which compiles without a GPU.
- [Selecting a Warmed Program](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#selecting-a-warmed-program)
  chooses among several implementations of the same calculation at run time.
- The [CUDA](cuda.md) chapter saves a cuTile artifact without XLA and launches it on a GPU.
