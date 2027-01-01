<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-wordmark.svg"
    alt="ryft-xla" width="338">
</p>

---

<p align="center">
  Device Arrays and Just-In-Time Compilation with XLA
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-xla"><img
    src="https://img.shields.io/crates/v/ryft-xla.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-xla"><img
    src="https://docs.rs/ryft-xla/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-xla` runs [Ryft array operations][ryft-core] on CPUs and accelerators through [XLA](https://openxla.org/xla). A
session manages the devices and the arrays placed on them. You can run operations one at a time or give XLA a whole
function to optimize and reuse.

This document covers the following topics:

- Run the [signal example](#example) and see [when the dispatcher reuses compiled code](#what-gets-reused).
- [Use an accelerator](#running-on-an-accelerator) or [cache executables](#reusing-compilations-across-processes).
- [Define a derivative for a kernel](#kernel-rules) or browse [more examples](#further-examples).

For a step-by-step introduction, read [Sessions and Platforms][guide-sessions-and-platforms] in the [Ryft guide][guide].

## Example

What happens to the energy of a sampled signal when you append a zero? Can you reuse the same compiled code for the
longer signal? We will run the [energy function][core-example] from `ryft-core` on two signals with three samples each,
then append a zero to the second signal and run it again.

The only dependency is [`ryft`][ryft]. Its default `xla` feature exposes `ryft::xla`. The first build may download the
[native XLA library][xla-sys-example], which includes the CPU plugin.

```rust
use ryft::xla::{CompilationOptions, Error, PlacementOptions, Platform, Session, jit};
use ryft::{Array, ArrayType, Mul, ProgramError, Reduce};

/// For a signal x, the energy is E(x) = ∑ᵢ xᵢ² = ‖x‖₂².
fn energy<A: Mul + Reduce>(samples: A) -> Result<A, ProgramError> {
    samples.mul(&samples)?.sum(&[0])
}

fn main() -> Result<(), Error> {
    let session = Session::builder().platform(Platform::Cpu).build()?;

    // Use one CPU device. The first call to `execute` supplies the shape for compilation.
    let options = CompilationOptions::new(session.mesh([])?);
    let compiled = jit::<_, ArrayType, ArrayType, _>(|(), samples| Ok(energy(samples)?), &session, options);

    let signals = [
        // The first two signals share a specialization for three samples.
        (Array::vector(vec![-2.0f32, 0.0, 3.0])?, 13.0),
        (Array::vector(vec![1.0f32, 2.0, 2.0])?, 9.0),
        // Adding a zero preserves the energy but requires a specialization for four samples.
        (Array::vector(vec![1.0f32, 2.0, 2.0, 0.0])?, 9.0),
    ];
    for (samples, expected) in signals {
        let input = session.place(samples, PlacementOptions::default())?;
        let output = compiled.execute((), input)?;

        // Reading the scalar on the host waits for the device to finish computing it.
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![expected]);
    }

    let statistics = compiled.statistics();
    assert_eq!(statistics.dispatch_misses, 2);
    assert_eq!(statistics.dispatch_hits, 1);
    Ok(())
}
```

The array returned by `session.place` also supports eager arithmetic. For example,
before passing `input` to `compiled.execute`, you can compute `let residuals = 3.0f32 - &input;` and then
`let loss = (&residuals * &residuals).mean(&[0])?;`. The scalar follows the input's element type and device placement.
These expressions also work inside the closure passed to `jit`.

The second and third signals both have energy 9, yet they need different versions of `energy`. Each call to
`compiled.execute` asks the _dispatcher_ returned by [`jit`][dispatcher] to select a version for the input type, called
a _specialization_. The first two signals share one because both contain three `F32` samples. Appending zero changes the
shape, so the dispatcher prepares another specialization for four samples.

In `jit::<_, ArrayType, ArrayType, _>`, Rust infers the first type argument from `|(), samples|`. Passing `()` means
there are no static parameters. The next two arguments tell Rust which tracers to pass to the closure and how to return
its results. The input vector and output scalar each count as one array, so both use `ArrayType`. For a pair of input
arrays, use `(ArrayType, ArrayType)` for the input.

## How a Session Runs a Function

### Placing an Array

`Array::vector` creates a host array. [`session.place`][placement] turns it into a [`ryft::xla::Array`][arrays]
belonging to the [session][sessions]. With the defaults here, Ryft uploads the samples to the first device this process
can use. The array is free to move if a computation needs it on another device.

A _mesh_ identifies the devices a computation can use. `session.mesh([])?` gives this function one device with no named
axes. `CompilationOptions::new` sets that mesh for the function, leaving the session's default mesh unset. Across
multiple devices, _sharding_ describes which slice or replica of a logical array each device holds. Ryft tracks the
whole array and uses [PJRT buffers][pjrt-example] for its local shards.

### From a Rust Function to an Executable

Calling `energy(input)` directly on a device array submits the multiplication and reduction as separate programs. The
session caches these small programs. With `jit`, Ryft traces both operations into one [program][core-programs] so XLA
can optimize them together. The compiled code and the input data meet at execution time:

```text
          Prepare each specialization                       Supply data on every call

              `energy` + input type                          `ryft::Array` on the host
                        │                                                │
                        ▼                                                ▼
                Trace a `Program`                                 `session.place`
                        │                                                │
                        ▼                                                ▼
               Lower to StableHLO                               `ryft::xla::Array`
                        │                                                │
                        ▼                                                │
          Find or compile an executable                                  │
                        │                                                │
                        └───────────────────────┬────────────────────────┘
                                                ▼
                                       Run the executable
                                                │
                                                ▼
                                       `ryft::xla::Array`
```

[Lowering][lowering] translates the recorded operations into [StableHLO](https://openxla.org/stablehlo/spec) using
[`ryft-mlir`][mlir-example]. For partitioned computations, Ryft can also express sharding constraints with
[Shardy](https://openxla.org/shardy). The session checks its compilation cache and asks PJRT to compile the program when
it needs a new executable.

`compiled.execute` returns a device array while work may still be pending. Pass it directly to the next device
computation to keep the result there. Here [`copy_to_host`][host] waits for the data and returns a `ryft::Array` so that
Rust can check the scalar. To wait for work already submitted to the session without copying its results, use
`session.synchronize()?`.

If you already have a compiled [`ExecutableFunction`][dispatcher], use its `execute_async` method to track a single
call. You get a handle even if the call has no outputs or Ryft fails to reconstruct them after submission. Await the
handle with `.r#await()?` before reusing storage borrowed by the call. It waits for all input producers and devices and
reports a completion failure before any output error. Taking the outputs early or dropping the handle leaves submitted
work running.

### What Gets Reused?

The dispatcher considers static values, input structure and types, and relevant placement information. In this example
only the shape affects reuse. Changing every sample in the second signal still gives a cache hit.

| Samples           | Input shape | Sum of squares | Dispatcher action         |
|-------------------|-------------|---------------:|---------------------------|
| `[-2, 0, 3]`      | `[3]`       |             13 | Miss. Prepare version A.  |
| `[1, 2, 2]`       | `[3]`       |              9 | Hit. Reuse version A.     |
| `[1, 2, 2, 0]`    | `[4]`       |              9 | Miss. Prepare version B.  |

A hit skips tracing and lowering. A miss means this dispatcher needs to prepare a specialization. Even then, the session
may already have a compatible executable from another compilation. That is why the two misses in `compiled.statistics()`
count [dispatch decisions][cache-keys] separately from compiler runs.

Try adding `(Array::vector(vec![4.0f32, 5.0, 0.0])?, 41.0)` to `signals` and changing the expected hit count to two.
Keeping the dispatcher outside the loop lets it reuse version A even after running version B.

### Composing Functions

`compiled.execute((), input)` runs a specialization on concrete arrays. Inside a larger function you can use
`compiled.call((), samples)` to record a call with the surrounding computation. Ryft can then batch or differentiate
through the call, and the enclosing program can compile the transformed calculation as a whole.

## Running on an Accelerator

Enable the PJRT plugin's [Cargo feature on `ryft`][ryft-manifest] and select its [platform][platforms] on the session
builder. For example, enable `cuda-13` and replace `Platform::Cpu` with `Platform::Cuda`. The features `cuda-12`,
`cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal`, and `mps` forward to `ryft-pjrt`. Check the [plugin and runtime
requirements][xla-sys-dependencies] before building.

`Session::new()?` uses `Platform::Auto`. It tries enabled accelerators and falls back to the CPU when none provides a
usable device. Check `session.target()?.platform_name()` to see which platform it chose. Select a specific platform when
initialization errors should be visible.

On CUDA, a print or assertion callback that reads non-empty device data requires the CUDA 12.8 driver entry point
[`cuMemcpyBatchAsync`](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__MEM.html). Its source
access order lets the [callback][devices] finish reading borrowed inputs before it returns, even if stream
synchronization later fails. Without that entry point the callback reports `Unavailable`.

### Native Kernels

The `cuda-12` and `cuda-13` features of `ryft` include the [CUDA][cuda-xla] launcher, and `rocm-10` includes the
[ROCm][rocm-xla] launcher. Select a Triton or cuTile compiler with `Session::builder().kernel_compiler(binding)` or
`CompilationOptions::with_kernel_compiler_binding`. Ryft supplies the launcher automatically for locally compiled
`#[kernel]` calls. The private launcher comes from the live compiler binding and does not survive serialization.

For [Mosaic GPU][mosaic], use the same compiler selection methods with `MosaicGpuCustomCallAdapter`. The CUDA PJRT
plugin handles the resulting call. For a hand-scheduled [PTX kernel][ptx], assemble the program into a CUDA artifact
and use `CudaKernelCustomCallAdapter` with an explicit runtime provider.

For handwritten native calls, custom lowering rules or executables restored from bytes, add
`ryft::cuda::xla::runtime_provider()` or `ryft::rocm::xla::runtime_provider()` through
[`RuntimeExtensions::with_provider`][runtimes]. An explicit provider takes precedence over the compiler's launcher.

Both providers are unsafe to install. The caller must control every program submitted through the provider, including
restored executables and programs submitted through session clones. Check each kernel's calling convention, buffer
bounds, alignment, aliasing, and ordering. Keep resources alive until the device finishes. Exclude graph capture in
shared contexts during launch and module cleanup, including session teardown.

On a mesh that spans processes, each process submits the same program and launches kernels on its own devices. XLA
collectives can move data between devices. A [Mosaic peer kernel][mosaic-peers] can also access outputs of another
process directly when the devices have a direct connection and support multicast memory. The execution fence reports
completion and failures only for local devices.

### Reusing Compilations Across Processes

Sessions cache programs in memory by default. To reuse work after a restart, pass a `ryft::DiskCache` to
`Session::builder().disk_cache(cache)` or call `disk_cache_from_env()` with `RYFT_COMPILATION_CACHE_DIR` set. Ryft first
looks up the compiled Triton or cuTile kernel while lowering a managed call. It then looks up the complete XLA
executable. A change to the surrounding program can reuse the same kernel. The default disk cache stores XLA executables
that took at least one second to compile. Use `cache.with_write_thresholds(std::time::Duration::ZERO, 0)` to include
fast compilations. Kernel artifacts use the separate 64 MiB auxiliary entry limit.

On Unix, Ryft creates a private key at `~/.ryft/cache.key` outside the cache. It authenticates each native entry with
HMAC-SHA-256 over its purpose, compilation key, and contents. Older unsigned entries, modified records, and entries from
a different key cause a cache miss. If private key storage is unavailable, Ryft can still compile locally. Keep the key
private and use a cache directory you control. Authentication does not encrypt code, limit the resources needed to read
files, or cover tuning and profiling records. A peer cannot provide an executable to a private launcher.

To reuse entries on other machines, call `cache.with_remote_directory(directory)` or set
`RYFT_COMPILATION_CACHE_REMOTE_DIR` to a location such as `s3://bucket/compilations`, which needs the `s3` feature of
`ryft`. Ryft looks for an entry in the local directory first and then in the remote one. Give all machines the same key
with `cache.with_key_file(path)` or `RYFT_COMPILATION_CACHE_KEY_FILE`, because an entry from a different key is a miss.
The [compilation cache guide][sharing-entries] describes the key file, the S3 permissions and the handling of failures.

## Kernel Rules

Calling a [portable kernel][kernel-example] with XLA tracers stages its native computation. Ryft can add a batch axis to
the call. It can also differentiate a pure kernel with separate inputs and outputs. Forward mode computes the primal and
tangent arrays in one call if a single kernel supports the body. Otherwise, and inside a `shard_map`, it runs the
original kernel and then a derived kernel for the tangents. Linearization and reverse mode always run the original
kernel and then derived kernels for the tangents or cotangents. These recompute the intermediate values that they need,
so only the inputs are saved. Ryft verifies them during staging. If several grid points or batch items read the same
element of a differentiated input, then reverse mode adds up their cotangents. This can take several kernels. It fails
if a kernel cannot avoid storing separate contributions to one window of an input that need more memory than all arrays
that the derivative takes and returns.

See [`VerifiedKernel::jvp` and `VerifiedKernel::pullback`][kernel-differentiation] for the supported operations and for
kernels that accumulate an output over the steps of a sequential grid axis. Aliased inputs and native peer calls require
an explicit rule. So does a call whose verification staging defers because its grid is dynamic or exceeds the default
budget. Wrap the call in a [projected composite][composites] to supply one. Reverse mode does not support a call in a
`scan` inside `rematerialize`. Rematerialize the body of the `scan` instead. The native computation still needs a
[kernel compiler binding](#native-kernels) for the target XLA device. Use
[`KernelCompilerBinding::with_kernel`][kernel-assignments] to give each kernel of a derived pullback its own compiler.

Run `cargo run -p ryft --example kernels_rules` from a Ryft checkout with the default `xla` feature and
[native libraries][xla-sys-example]. It runs on the host without a GPU and prints the transformed programs.

The [example][example] defines a scalar kernel called `square` and a helper called `square_jvp`. For an input `x` and
a direction `dx`, the helper returns both the value `x²` and the directional derivative `2 × x × dx`. This excerpt
registers the helper as the Jacobian-vector product (JVP) rule for a call to the kernel.

```rust
use ryft::xla::{ArrayTracer, trace_with_context};
use ryft::{ArrayType, DataType, composite};

let function = composite(|x: ArrayTracer| square(&x)).with_jvp(|x, dx| square_jvp(&x, dx));
let program = trace_with_context(|_, x| function.call(x), ArrayType::scalar(DataType::F32))?;
println!("{}", program.into_flat_program().jvp()?);
```

Look for two inputs in the printed program, the original input `x` and the direction `dx`. At `x = 3`, the value is 9
and the slope is 6. For `dx = 2`, the tangent is therefore 12. The example checks both outputs on the host.

### Choosing a Rule

Ryft can transpose a linear tangent calculation to obtain a reverse rule. To specify a vector-Jacobian product (VJP)
directly, supply a forward and a backward function. The forward function returns the output and any values the backward
function needs, called _residuals_. Here the only residual is `x`. The backward function multiplies the incoming
cotangent by `2 × x`. A VJP alone supports reverse mode only.

This complete program uses the default `xla` feature. It compares the forward rule's value on an XLA CPU device with the
result of interpreting the kernel on the host, then checks the gradient for an output cotangent of 1.

```rust
use ryft::xla::{ArrayTracer, PlacementOptions, Platform, Session};
use ryft::{Array, composite, differentiate_in_parent_at, kernel};

#[kernel]
fn square(
    #[input(data_type = F32, rank = 0)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    output.store(input.load() * input.load());
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Save x as the residual for the backward rule. Both rules use ordinary array operations.
    let function = composite(|x: ArrayTracer| square(&x)).with_vjp(|x| Ok((&x * &x, x)), |x, dy| Ok(2.0f32 * x * dy));

    // Run the kernel on the host and place the same input on the CPU device.
    let samples = Array::scalar(3.0f32)?;
    let expected = square(&samples)?;
    let session = Session::builder().platform(Platform::Cpu).build()?;
    let input = session.place(samples, PlacementOptions::default())?;

    // Differentiate in the enclosing XLA context, which knows how to represent the kernel call.
    let (value, gradient) = differentiate_in_parent_at(input).value_and_gradient(|x| function.call(x))?;
    assert_eq!(value.copy_to_host()?, expected);
    assert_eq!(gradient.copy_to_host()?, Array::scalar(6.0f32)?);

    Ok(())
}
```

Only the host interpreter runs `square` here. The XLA CPU device evaluates both rules using ordinary array operations.
Computing `&x * &x` in the forward rule keeps the primal value available to reverse mode without a kernel compiler. If
you call `square(&x)` inside the forward rule, reverse mode runs the kernel call as soon as it knows `x`. On this CPU
device that fails because no kernel compiler is selected for the session. Inside a traced function the call is recorded
in the program instead.

To see why the backward rule needs `x`, change the input to `-3.0f32` and the expected gradient to `-6.0f32`. The square
stays at 9 even though the gradient changes sign.

Use `with_batching` to override batching. A rule receives the inputs, their batch axes and the batch extent. It returns
outputs and their axes. For example, a batch of scalar squares can be computed by one array multiplication. The
`kernels_rules` example batches this composite over three samples and prints the program.

```rust
let function = composite(|x: ArrayTracer| square(&x))
    .with_batching(|x, axis, _| Ok((&x * &x, axis)));
```

Each rule sees the input structure you choose for the composite. A tuple or a derived structure can group inputs,
mutable state and prefetched indices. Keep every tangent or cotangent slot, even for integer inputs. Use arguments and
constants from the rule's own trace. Capturing a tracer from an enclosing trace is invalid.

### Tracing a Rule Immediately

Composites retain their rules and specialize them on demand. If a rule borrows local state or you need its program
attached to a kernel instruction, trace it inside the call's context. For example, this JVP can borrow `calls`.

```rust
use std::cell::Cell;

use ryft::ParameterProjection;
use ryft::xla::KernelStagingContext;

let calls = Cell::new(0);
let program = trace_with_context(
    |context, x| {
        let (definition, x, finish) = square::prepare(&x)?;
        let jvp = context.trace_projected_jvp(&x, |x, dx| {
            calls.set(calls.get() + 1);
            Ok((&x * &x, 2.0f32 * &x * dx))
        })?;
        let outputs = context.stage_kernel_with_jvp(&definition, &jvp, &[x.into_value()])?;
        finish(outputs.project_parameters::<ArrayType>()?)
    },
    ArrayType::scalar(DataType::F32),
)?;

assert_eq!(calls.get(), 1);
```

For reverse mode, `context.trace_projected_vjp` takes the inputs, the number of primal outputs and the two functions.
Pass its programs to `context.stage_kernel_with_vjp`. Use `context.stage_kernel_with_rules` for an existing native or
lifted rule source. Retain the registration to reuse cached specializations.

For a [definition without a callable][kernel-definition], import [`ryft::kernels::KernelCallContext`][kernel-calls] and
call `context.call_kernel(&definition, &inputs)`. For projected arrays, use `context.call_projected_kernel`. Both
methods accept portable kernels and compiler-specific definitions. A kernel with no inputs needs an explicit context, as
in `context.call_projected_kernel(&one::definition()?, &[])`. To construct constants for a rule with no inputs, use the
fresh context supplied by `context.trace_projected` and attach the program explicitly.

Use `context.trace_projected` and `context.stage_kernel_with_fallback` to differentiate a pure computation that you
guarantee is equivalent to the kernel. A placed signature preserves variation across manual axes. Ryft can retrace a
program matching the unplaced declaration on compatible placed inputs. It checks signatures and rejects references and
observable effects such as ordered assertions. The fallback supplies derivatives. A failure to compile the native kernel
still fails the call.

### Compiling and Tuning

Verify that the selected compiler supports the kernel, including any operations in nested branches. An unsupported
operation can identify the failing instruction and its source, including enclosing inline calls. Target or schedule
checks can fail before the compiler has selected an instruction. During compilation or tuning,
`KernelCallError::Compiler` keeps the [compiler error][diagnostics] as its source. You can downcast the source to the
compiler's concrete `KernelCompilationError` to inspect the request and missing capability.

XLA uses the portable `KernelEffects` classification to decide when a custom call needs an ordering token. Confined
reference accesses need no token. An ordered assertion in the body or a window mapping requires one. The CUDA adapter's
assertion setting must match the kernel. The ROCm adapter rejects ordered assertions.

`KernelCompilerBinding::report` returns a `KernelCompilerReport` describing which settings the compiler will apply.
`KernelCompilerBinding::admit` checks the live target and compiler without emitting a custom call. After standalone
compilation, `compiled.report().compiler_report()` retains the decisions for inspection after reload.

To compare candidates for one definition, obtain a report with `binding.report(&definition)?` and pass it to
`binding.code_generation_key(&report)?`. The binding checks the requested schedule and the compiler and custom call
adapter configurations without verifying the kernel again. Pass the returned key to `report.tuning_key(key)` to obtain
the complete `KernelTuningKey` when available. Use `KernelCompilerBinding::configuration` for artifact compatibility
checks. It retains the full compiler and custom call adapter configurations.

During region selection, the binding verifies each portable call once and reuses the same report for diagnostics and
code generation. `KernelCandidateReport::compiler_reports` retains the decisions in call order, including the report for
a call that fails admission. Compilation verifies the staged body again.

Both tuners can skip a trial when two requests for the same kernel have equal tuning keys. In a region this must hold
for every corresponding call. Different scratch limits produce distinct keys. A rejected or unreported setting yields no
key, so the tuner checks each such request independently. Measuring overlap or instruction throughput requires a device
trace.

`KernelExecutionFacts::execution_key` identifies the runtime, plugin and device capabilities in mesh order. When a
program embeds kernels, `program.invocation().kernel_execution_key()` returns a reference to the `KernelExecutionKey`
recorded during lowering. It returns `None` for ordinary programs. Loading a stored executable and replacing a running
program's executable both require a matching execution key.

For a single process, use [`SessionKernelTuningRunner`][tuning] to time a finite set of schedules for a verified kernel.
The runner keeps the first equivalent schedule. `KernelTuningBudget` limits the candidates, warmups, samples and elapsed
time. Use `with_seed_inputs` to replace the default zeros with representative data. Give that workload its own identity
so a cached measurement for different inputs cannot win. Measure execution separately from transfers and readback.

### Selecting an Implementation

Run `cargo run -p ryft --example kernels_selection` from the workspace. The [CPU example][selection-example] uses
`binder.contract(...)` to give three ways of doubling a vector the same `KernelContract`. Both kernels produce
`[-6, 0, 4]` for `[-3, 0, 2]` in the host interpreter. Why does the tuner choose ordinary XLA addition? The report shows
that the session lacks a compiler binding for either kernel. Every subsequent submission reuses the executable for the
addition.

For a device search, pass `session.kernel_environment(&mesh)?` to `binder.contract(...)`. The ordinary computation and
all alternatives share this `KernelEnvironment`. It pairs the supplied mesh with a `KernelExecutionKey` that identifies
the runtime and device capabilities in mesh order. The tuner checks both against the session before qualification. Each
native kernel's compiler target implements `KernelTarget` to check whether the devices and plugin support it.

Use [`KernelRegion::new`][selection] for the ordinary computation and for each alternative that combines several
operations or kernel calls. Use `KernelRegion::kernel` for a single portable definition. Pass each alternative's
compiler binding through its `CompilationOptions`. To compare schedules for the same kernel, supply a separate region
and binding for each schedule. The ordinary computation wins ties, followed by the alternatives in declaration order.

A region can keep intermediate values private. Declare every public state change as an output-to-input pair. Supply
concrete seeds for every case that must be correct, including inactive rows, routing choices and rejected writes. Use
`KernelSelectionOptions::with_expected` for an independent check of the reference. The tuner checks updated state bit
for bit and compares other results using the contract's numerical policy. It rejects custom policies before measurement.
Passing this finite check is evidence for the supplied cases only. The search never retries a failed submission.

Call `KernelTuner::prepare_contract` once for the entire search. Qualification copies every output to the host. Timing
excludes these readbacks. It measures submission through completion on resident read-only inputs and includes a fresh
upload of every mutable input. One cooperative deadline covers admission, preparation and timing. Set the combined
compilation and artifact budgets, the per-executable scratch and tail limits, and the intended call count for short
deployments. The report records all measured samples and the reason for each exclusion. It distinguishes reuse of
measurements from executable reuse through the session compilation cache.

Share one tuner per device. The `environment` argument to `KernelSelectionOptions::new` supplements the execution key.
Use it to identify the workload and any driver or runtime settings the session cannot infer. The tuning key includes the
ordered lowerings, compiler configurations and reports, so changing a binding can require new measurements under the
same contract. The key also covers seed contents, reference version, execution environment, aliases, precision, bounds
and timing policy. Reuse still stages and admits the candidates and rechecks the ordinary and selected results. Use
`with_refresh(true)` to measure again. Store artifacts only in a trusted cache.

The coordinator supports one device and uncaptured, fixed-membership execution. Successful preparation replaces the
catalog with a new generation for that contract. Use `catalog.select(&contract, request)?` to select a warmed program
without compilation or tuning. An outstanding submission keeps its executable until dependent work finishes. An
execution error ends the search without retrying a write. A numerical mismatch excludes that alternative.

### Uploading Inputs for a Prepared Kernel

For fresh host arrays, pass `PreparedKernel::submit_host` to `selected.submit`. These lines come from the `main` of
the [CPU example][selection-example], which defines the catalog, contract, input and expected output. Each request asks
for generation 1 and one active work item.

```rust
let selected = catalog.select(&contract, KernelRequest::new(1, 1))?;
let outputs = selected.submit(vec![input.clone()], PreparedKernel::submit_host)?.r#await()?;
assert_eq!(outputs[0].as_array().unwrap().copy_to_host()?, expected);
```

Ryft queues the independent uploads for one call before waiting for them. Each input keeps its own buffer. Execution
starts only after every upload succeeds. If an upload fails, Ryft waits for all submitted transfers and reports the
first error in input order.

If several calls use the same read-only inputs, upload them once. Keep the selection and submit the device arrays
directly to its program. Cloning these handles reuses the buffers without another host transfer.

```rust
let selected = catalog.select(&contract, KernelRequest::new(1, 1))?;
let program = selected.program();
let resident = program.upload(&[input])?;
for _ in 0..2 {
    let outputs = program.submit(resident.clone()).r#await()?;
    assert_eq!(outputs[0].as_array().unwrap().copy_to_host()?, expected);
}
```

The uploaded arrays carry the program's device placement. Passing them back through `selected.submit` can fail its type
check when the contract describes unplaced host inputs.

## Further Examples

- The [compilation guide][compilation] explains when to use `stage` to compose functions or `compile` to prepare one
  known signature in advance. The [dispatcher tests][dispatcher] show how to report the reason for a miss.
- The [multilayer perceptron][mlp] runs the same training loop with built-in and XLA arrays.
- The [mixed precision example][mixed-precision] traces a projection with a custom reverse rule. It uses `FP8`
  operands only for the weight gradient and keeps the input gradient in `BF16`.
- The [cuTile example][cutile-example] stages a kernel for a CUDA device, installs its runtime and checks the result
  against the host interpreter.

[arrays]: https://docs.rs/crate/ryft-xla/latest/source/src/arrays/mod.rs
[cache-keys]: https://docs.rs/crate/ryft-xla/latest/source/src/compilation/keys.rs
[compilation]: https://docs.rs/crate/ryft-xla/latest/source/src/compilation/mod.rs
[core-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md#example
[core-programs]: https://docs.rs/crate/ryft-core/latest/source/src/programs/mod.rs
[cuda-xla]: https://docs.rs/crate/ryft-cuda/latest/source/src/xla/mod.rs
[cutile-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/cutile.rs
[devices]: https://docs.rs/crate/ryft-xla/latest/source/src/devices.rs
[diagnostics]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#diagnosing-a-compiler-rejection
[dispatcher]: https://docs.rs/crate/ryft-xla/latest/source/src/compilation/functions.rs
[example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/rules.rs
[guide]: https://platanios.ai/ryft/
[guide-sessions-and-platforms]: https://platanios.ai/ryft/xla/sessions-and-platforms.html
[host]: https://docs.rs/crate/ryft-xla/latest/source/src/arrays/host.rs
[kernel-assignments]: https://docs.rs/crate/ryft-xla/latest/source/src/kernels/staging.rs
[kernel-definition]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#choosing-what-to-specialize
[kernel-differentiation]: https://docs.rs/crate/ryft-kernels/latest/source/src/differentiation.rs
[kernel-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#example
[composites]: https://docs.rs/crate/ryft-core/latest/source/src/operations/composites/projections.rs
[kernel-calls]: https://docs.rs/crate/ryft-kernels/latest/source/src/authoring/mod.rs
[lowering]: https://docs.rs/crate/ryft-xla/latest/source/src/lowering/
[mixed-precision]: https://docs.rs/crate/ryft/latest/source/examples/models/mixed_precision.rs
[mlir-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/README.md#example
[mlp]: https://docs.rs/crate/ryft/latest/source/examples/models/mlp.rs
[mosaic]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md
[mosaic-peers]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md#exchanging-data-between-devices
[pjrt-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md#example
[placement]: https://docs.rs/crate/ryft-xla/latest/source/src/arrays/placement.rs
[platforms]: https://docs.rs/crate/ryft-xla/latest/source/src/sessions/platforms.rs
[ptx]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#ptx-kernels
[rocm-xla]: https://docs.rs/crate/ryft-rocm/latest/source/src/xla.rs
[runtimes]: https://docs.rs/crate/ryft-xla/latest/source/src/sessions/runtimes.rs
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[ryft-manifest]: https://docs.rs/crate/ryft/latest/source/Cargo.toml.orig
[selection]: https://docs.rs/crate/ryft-xla/latest/source/src/kernels/selection.rs
[selection-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/selection.rs
[sessions]: https://docs.rs/crate/ryft-xla/latest/source/src/sessions/mod.rs
[sharing-entries]: https://platanios.ai/ryft/compilation/compilation-cache.html#sharing-entries-between-machines
[tuning]: https://docs.rs/crate/ryft-xla/latest/source/src/kernels/tuning.rs
[xla-sys-dependencies]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#dependencies
[xla-sys-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#example

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
