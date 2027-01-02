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
[Choosing a Tile Size](#choosing-a-tile-size) shows how to compare different definitions when the tile
size changes the kernel itself.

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

For example, a Mosaic GPU kernel that copies a scalar has no rows to reduce. Requesting four partial sums with
`Options::with_row_reduction` leaves its code generation key unchanged. A new scratch limit still changes the tuning
key even if the copy fits both budgets. Keep the limit fixed when comparing [loop schedules][loop-schedules]. When
comparing [arithmetic policies][arithmetic] for attention, check the output and gradients against your reference
before timing each choice. A change in rounding can reach the pullback through the saved output.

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

The [Triton adapter tests](triton.md#reloading-a-compiled-kernel) exercise the receiving side in a new session with a
compiler restored from its configuration. Both compilers require the original configuration key for deployment.
Two schedules that share a timing trial can still need different bindings when loading their bundles.

## Choosing a Tile Size

How many terms should a matrix product add to each output per iteration? A larger tile takes fewer iterations,
but the assembler may run out of shared memory for bulk copies. The
[tile size example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/tile_sizes.rs)
tries five depths on one GPU. Run it from the Ryft checkout with the [CUDA tools](cuda.md#the-toolchain) and
the CUDA 13 PJRT plugin.

```sh
export RYFT_CUTILE_TILEIRAS=/path/to/tileiras
cargo run --release -p ryft --no-default-features --features cutile,cuda-13 \
    --example kernels_tile_sizes
```

Each program owns a 128 by 64 output tile. With `product::definition::<32>`, each iteration loads a 128 by 32 tile from
the left matrix and a 32 by 64 tile from the right. The update `total += left_tile.dot::<f32>(right_tile)` lets the
tensor cores [accumulate the products](cuda.md#summing-matrix-products) directly. Doubling the depth to 64 halves the
number of iterations from 14 to 7 without changing the output tile.

Three observations from attention kernels on one NVIDIA B200 suggest which sizes to try first.

- **Keep one running sum per loop.** Computing the key and value gradients in separate kernels was faster even though
  they read the same inputs.
- **Make the side the program owns the long one.** The forward kernel owned 128 queries and visited 64 keys at a time.
  The key gradient kernel reversed the roles, owning 128 keys and visiting 32 queries at a time. Each iteration spread
  its fixed cost over more results.
- **Grow the input tiles as long as the assembler keeps the bulk loads.** Increasing the tile size one step too far cost
  the gradient kernels both bulk loads and fast tensor core instructions. Some took three to six times as long.

Use these observations to choose candidates. The best size can change with the device, the kernel or the compiler.

With Mosaic GPU, [`native_regions`](../api/ryft_mosaic/kernels/gpu/struct.Compiler.html#method.native_regions) builds
the candidates for several depths and each matrix instruction family. Pass its result to the search described below.

### Filtering and Measuring the Candidates

The example multiplies two `BF16` matrices of shapes `[1024, 448]` and `[448, 1024]`. All five depths share the same
input and output types, so the binder from `product::specialize::<4>` supplies one contract for the search. Depths 4,
16, 32 and 64 divide 448 evenly. At depth 128 the fourth iteration has only 64 terms left. Zero padding keeps the result
correct, but the [compiler report](cuda.md#options-and-the-report) shows that the inputs lose their partition views. The
example requires all three views, including the output, and uses
[`KernelRegion::unsupported`](../api/ryft_xla/kernels/selection/struct.KernelRegion.html#method.unsupported) to record
the reason for skipping depth 128 before compilation. The reason is part of the cache key, so the example prints the
source location separately. Moving a loop to another source line preserves the measurements. On a cache hit, the
tuner returns the current compiler reports so diagnostics point to the new location.

[`KernelTuner::prepare_contract`](../api/ryft_xla/kernels/tuning/struct.KernelTuner.html#method.prepare_contract) checks
the remaining kernels against an ordinary XLA product on the same inputs. The entries vary by row and column so that
loading the wrong tile can change the result. Small integers keep every partial sum exact in `F32`. The tuner measures
the reference and each matching kernel, with 10 warmups and 101 timed calls apiece. The lowest median wins. The 95th
percentile breaks ties, followed by declaration order.

### Reading the Results

XLA can win the search, but only cuTile produces `tileiras` remarks. After timing, the example recompiles the fastest
qualifying cuTile kernel and a slower one with `with_remarks(true)`. A partition view lets the assembler use the Tensor
Memory Accelerator (TMA). Check the remarks to see whether it did and which instructions computed the products.

In one run of the release build on a DGX Spark with an NVIDIA GB10, depth 32 won with a median of 611µs. The median for
depth 4 was 1,644µs. For depth 32, `tileiras` 13.3 reported two TMA loads and a tensor core product. At depth 4 the
product was too small for the tensor cores, so the assembler used fused multiply-add instructions. That kernel also ran
112 iterations instead of 14.

Two fresh searches both selected depth 16. Depth 4 was slowest in all three runs. The times include submission and the
wait for completion, so repeat the search on your workload before drawing conclusions from small differences. Use the
remarks to investigate the timings. Their wording can change between toolkits.

Set `RYFT_COMPILATION_CACHE_DIR` to a private directory to reuse the measurements. Run the same command twice and look
for `cache hit: true` on the second run. The example still asks for remarks because the cache does not store them. Use
a fresh directory to measure again after changing the driver or other settings outside Ryft.

## Further Examples

- [Choosing a Schedule](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#choosing-a-schedule)
  in the kernel README compares the keys of two schedules with Mosaic GPU, which compiles without a GPU.
- [Selecting a Warmed Program](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#selecting-a-warmed-program)
  chooses among several implementations of the same calculation at run time.
- The [CUDA](cuda.md) chapter saves a cuTile artifact without XLA and launches it on a GPU.

[arithmetic]: mosaic-gpu.md#choosing-the-arithmetic-for-attention
[loop-schedules]: mosaic-gpu.md#choosing-a-loop-schedule
