<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-wordmark.svg"
      alt="ryft-xla" width="338">
  </picture>
</h1>

`ryft-xla` runs [Ryft array operations][ryft-core] on CPUs and accelerators through [XLA](https://openxla.org/xla).
A session manages the devices and the arrays placed on them. You can run operations one at a time or give XLA
a whole function to optimize and reuse.

## Example

A sensor sends a stream of short recordings. We'll use the [same energy function][core-example] as in `ryft-core` to sum
the squares of each recording. The first two recordings have three samples each. The third adds a silent sample to the
second. Does that change the energy? Can all three use the same compiled code?

The only dependency is [`ryft`][ryft]. Its default `xla` feature exposes `ryft::xla`. The first build may download the
[native XLA library][xla-sys-example], which includes the CPU plugin.

```rust
use ryft::xla::{CompilationOptions, Error, PlacementOptions, Platform, Session, jit};
use ryft::{Array, ArrayType, Mul, ProgramError, Reduce, ReductionKind};

/// For a signal x, the energy is E(x) = ∑ᵢ xᵢ² = ‖x‖₂².
fn energy<A: Mul + Reduce>(samples: A) -> Result<A, ProgramError> {
    samples.mul(&samples)?.reduce(&[0], ReductionKind::Sum)
}

fn main() -> Result<(), Error> {
    let session = Session::builder().platform(Platform::Cpu).build()?;

    // Use one CPU device. The first call to `execute` supplies the shape for compilation.
    let options = CompilationOptions::new(session.mesh([])?);
    let compiled = jit::<_, ArrayType, ArrayType, _>(|(), samples| Ok(energy(samples)?), &session, options);

    let signals = [
        // The first two recordings share a specialization for three samples.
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

[`jit`][dispatcher] sets up just-in-time compilation and returns a _dispatcher_. On each call to `compiled.execute`,
it selects a version of `energy` for the input, called a _specialization_. The second recording changes every sample
while keeping the input type, so it reuses the first version. Appending zero leaves the energy unchanged but changes
the shape. That requires another specialization here.

The two `ArrayType` arguments tell `jit` that the function takes one array and returns one array. The input is a
vector and the output is a scalar. Both count as a single array. For a pair of input arrays, the input type would be
`(ArrayType, ArrayType)`. Rust needs these structures to determine which tracers to pass to the closure and how to
return its results. It infers the static argument type from `|(), samples|`. Passing `()` means there are no static
parameters.

## How a Session Runs a Function

### Placing an Array

`Array::vector` creates a host array. [`session.place`][placement] turns it into a [`ryft::xla::Array`][arrays]
belonging to the [session][sessions]. With the defaults here, Ryft uploads the samples to the first device this process
can use. The array is free to move if a computation needs it on another device.

A _mesh_ identifies the devices a computation can use. `session.mesh([])?` gives this function one device with no
named axes. `CompilationOptions::new` sets that mesh for the function, leaving the session's default mesh unset. Across
multiple devices, _sharding_ describes which slice or replica of a logical array each device holds. Ryft tracks the
whole array and uses [PJRT buffers][pjrt-example] for its local shards.

### From a Rust Function to an Executable

Calling `energy(input)` directly on a device array submits the multiplication and reduction as separate programs.
The session caches these small programs. With `jit`, Ryft traces both operations into one [program][core-programs]
so XLA can optimize them together. The compiled code and the input data meet at execution time:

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

[Lowering][lowering] translates the recorded operations into [StableHLO](https://openxla.org/stablehlo/spec)
using [`ryft-mlir`][mlir-example]. For partitioned computations, Ryft can also express sharding constraints with
[Shardy](https://openxla.org/shardy). The session checks its compilation cache and asks PJRT to compile the program
when it needs a new executable.

`compiled.execute` returns a device array while work may still be pending. Pass it directly to the next device
computation to keep the result there. Here [`copy_to_host`][host] waits for the data and returns a `ryft::Array`
so that Rust can check the scalar. To wait for work already submitted to the session without copying its results,
use `session.synchronize()?`.

For a single call of a compiled [`ExecutableFunction`][dispatcher], `execute_async` returns a handle even if the call
has no outputs or Ryft fails to reconstruct them after submission. Await the handle with `.r#await()?` before reusing
storage borrowed by the call. It waits for all input producers and devices and reports a completion failure before any
output error. Taking the outputs early or dropping the handle leaves submitted work running.

### What Gets Reused?

The first type argument of `jit` describes static parameters. Here `()` means there are none. The two `ArrayType`
arguments describe the input and output, each a single array. The dispatcher considers static values, the structure and
types of the inputs, and relevant placement information. With the data type and placement fixed in this example, only
the shape changes which specialization runs.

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
`cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal`, and `mps` forward to `ryft-pjrt`.
Check the [plugin and runtime requirements][xla-sys-dependencies] before building.

`Session::new()?` uses `Platform::Auto`. It tries enabled accelerators and falls back to the CPU when none provides a
usable device. Check `session.target()?.platform_name()` to see which platform it chose. Select a specific platform when
initialization errors should be visible.

On CUDA, a print or assertion callback that reads non-empty device data requires the CUDA 12.8 driver entry point
[`cuMemcpyBatchAsync`](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__MEM.html). Its source
access order lets the [callback][devices] finish reading borrowed inputs before it returns, even if stream
synchronization later fails. Without that entry point the callback reports `Unavailable`.

### Native Kernels

The session starts without a platform kernel runtime. For a custom kernel that needs one, enable the platform crate's
`xla` feature and add its `xla::runtime_provider()` through [`RuntimeExtensions::with_provider`][runtimes]. The
[CUDA][cuda-xla] and [ROCm][rocm-xla] providers are unsafe to install. The caller must control every program submitted
through the provider, including restored executables and programs submitted through session clones. Check each kernel's
calling convention, buffer bounds, alignment, aliasing, and ordering. Keep resources alive until the device finishes.
Exclude graph capture in shared contexts during launch and module cleanup, including session teardown.

## Kernel Rules

Calling a [portable kernel][kernel-example] with XLA tracers stages its native computation. Ryft can add a batch axis
to that call. Differentiation requires an explicit rule. Use the generated `call_with` function to supply one for a
particular call without changing the kernel or its behavior in an ordinary forward pass.

The directional derivative of `x²` in direction `dx` is `2 × x × dx`. In the [kernel rules example][example], `square`
is a scalar kernel. The following lines trace a call to it and print the program that computes both the value and the
derivative.

```rust
use ryft::xla::{ArrayTracer, KernelRules, trace_with_context};
use ryft::{ArrayType, DataType};

let rule = KernelRules::new().jvp(|x: ArrayTracer, dx| {
    Ok((x.clone() * x.clone(), (x.clone() + x) * dx))
});
let program = trace_with_context(|_, x| square::call_with(&rule, &x), ArrayType::scalar(DataType::F32))?;
println!("{}", program.into_flat_program().jvp()?);
```

Run the full example with `cargo run -p ryft --example kernel_rules` from a Ryft checkout. It needs the default `xla`
feature and [native libraries][xla-sys-example]. Tracing and printing the program require no GPU. The printed program
multiplies `x` by itself for the primal value and multiplies `x + x` by `dx` for the tangent. With `x = 3` and `dx = 2`,
those two results would be 9 and 12.

### Choosing a Rule

Start with [`KernelRules::new()`][kernel-rules] to use the first argument's tracing context. Choose one of the following
functions and pass its result to `call_with`. Borrow it with `&rule` to reuse it.

- `stage()` stages the native call with ordinary batching and no derivative.
- `jvp(rule)` supplies a Jacobian-vector product. The rule receives inputs and tangents and returns outputs and their
  tangents. Ryft can transpose a linear tangent calculation to obtain a reverse rule.
- `vjp(forward, backward)` supplies a vector-Jacobian product for reverse mode. The forward rule returns the outputs and
  any intermediate values needed later, called _residuals_. The backward rule receives those residuals and the output
  cotangents and returns one cotangent per input. For `square` you can save `x` as the only residual. A VJP alone
  supports reverse mode only.
- `fallback(function)` differentiates a pure computation you guarantee is equivalent to the kernel. Ryft traces it with
  the call's placed inputs, preserving variation across manual axes. Ryft checks the signature and rejects observable
  effects such as ordered assertions. The fallback cannot use references. An ordinary forward pass still calls the
  kernel.
- `batching(rule)` overrides how the kernel handles a batch. The rule receives inputs, their axes and the batch extent.
  A shared input has a replicated axis. Return the batched outputs together with their axes. Ryft checks these when the
  transform first requests the rule for that signature.
- `custom(source)` accepts a custom rule source. Use a `CustomRuleRegistration` to combine a derivative and a batching
  rule for one call. Retain the registration to reuse cached specializations.

### Matching the Kernel Signature

Pass the arguments to `call_with` in the same order as for a normal call. The rule receives inputs and `inout` values in
declaration order followed by prefetched scalars. One value arrives directly as an `ArrayTracer`, several as a tuple and
none as `()`. Return outputs and `inout` values in declaration order. Keep every tangent or cotangent slot, including
those for inputs with a zero differential space. Use the rule arguments and constants created in its own trace.
Capturing a tracer from another trace is invalid.

For a kernel with no inputs, stage the primal inside `trace_with_context` using
`one::call_with(KernelRules::in_context(context).stage())`. The explicit context belongs to that call. A JVP, fallback
or VJP forward callback would receive only `()` arguments, so it cannot recover a tracer in its own context to construct
results. Supply a separately traced program to `stage_kernel_with_jvp`, `stage_kernel_with_fallback` or
`stage_kernel_with_vjp` in this case.

For a [definition without a callable][kernel-definition], use the [staging functions][kernel-staging] directly. For
example, `stage_kernel_with_fallback` accepts a program that matches the complete placed signature of the call. If you
supply a program matching the unplaced kernel declaration, Ryft stages it again on the placed inputs. Use the placed
signature directly for inputs that vary across manual axes.

### Compiling and Tuning

Verify that the selected compiler supports the kernel, including any operations in nested branches. An unsupported
operation can identify the failing instruction and its source, including enclosing inline calls. Target or schedule
checks can fail before the compiler has selected an instruction. During compilation or tuning,
`KernelCallError::Compiler` keeps the [compiler error][diagnostics] as its source. You can downcast the
source to the adapter's concrete `KernelCompilationError` to inspect the request and missing capability.

For a single process, use [`SessionKernelTuningRunner`][tuning] to time a finite set of schedules for a verified kernel.
`KernelTuningBudget` limits the candidates, warmups, samples and elapsed time. Use `with_seed_inputs` to replace the
default zeros with representative data. Give that workload its own identity so a cached measurement for different inputs
cannot win. The [schedule comparison][schedules] shows how to measure execution separately from transfers and readback.

## Further Examples

- The [compilation guide][compilation] explains when to use `stage` to compose functions or `compile` to prepare one
  known signature in advance. The [dispatcher tests][dispatcher] show how to report the reason for a miss.
- The [multilayer perceptron][mlp] runs the same training loop with built-in and XLA arrays.
- The [cuTile example][cutile-example] stages a kernel for a CUDA device, installs its runtime and checks the result
  against the host interpreter.

[arrays]: https://docs.rs/crate/ryft-xla/latest/source/src/arrays/mod.rs
[cache-keys]: https://docs.rs/crate/ryft-xla/latest/source/src/compilation/keys.rs
[compilation]: https://docs.rs/crate/ryft-xla/latest/source/src/compilation/mod.rs
[core-example]: https://crates.io/crates/ryft-core#example
[core-programs]: https://docs.rs/crate/ryft-core/latest/source/src/programs/mod.rs
[cuda-xla]: https://docs.rs/crate/ryft-cuda/latest/source/src/xla/mod.rs
[cutile-example]: https://docs.rs/crate/ryft/latest/source/examples/cutile_kernel.rs
[devices]: https://docs.rs/crate/ryft-xla/latest/source/src/devices.rs
[diagnostics]: https://crates.io/crates/ryft-kernels#diagnosing-a-compiler-rejection
[dispatcher]: https://docs.rs/crate/ryft-xla/latest/source/src/compilation/functions.rs
[example]: https://docs.rs/crate/ryft/latest/source/examples/kernel_rules.rs
[host]: https://docs.rs/crate/ryft-xla/latest/source/src/arrays/host.rs
[kernel-definition]: https://crates.io/crates/ryft-macros#choosing-what-to-specialize
[kernel-example]: https://crates.io/crates/ryft-kernels#example
[kernel-rules]: https://docs.rs/crate/ryft-xla/latest/source/src/kernels/rules.rs
[kernel-staging]: https://docs.rs/crate/ryft-xla/latest/source/src/kernels/staging.rs
[lowering]: https://docs.rs/crate/ryft-xla/latest/source/src/lowering/
[mlir-example]: https://crates.io/crates/ryft-mlir#example
[mlp]: https://docs.rs/crate/ryft/latest/source/examples/mlp.rs
[pjrt-example]: https://crates.io/crates/ryft-pjrt#example
[placement]: https://docs.rs/crate/ryft-xla/latest/source/src/arrays/placement.rs
[platforms]: https://docs.rs/crate/ryft-xla/latest/source/src/sessions/platforms.rs
[rocm-xla]: https://docs.rs/crate/ryft-rocm/latest/source/src/xla.rs
[runtimes]: https://docs.rs/crate/ryft-xla/latest/source/src/sessions/runtimes.rs
[ryft]: https://crates.io/crates/ryft
[ryft-core]: https://crates.io/crates/ryft-core
[ryft-manifest]: https://docs.rs/crate/ryft/latest/source/Cargo.toml.orig
[schedules]: https://crates.io/crates/ryft-kernels#comparing-schedules
[sessions]: https://docs.rs/crate/ryft-xla/latest/source/src/sessions/mod.rs
[tuning]: https://docs.rs/crate/ryft-xla/latest/source/src/kernels/tuning.rs
[xla-sys-dependencies]: https://crates.io/crates/ryft-xla-sys#dependencies
[xla-sys-example]: https://crates.io/crates/ryft-xla-sys#example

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
