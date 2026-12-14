<h1 align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft.svg"
    alt="Ryft" width="288">
</h1>

<p align="center">
  A Rust Framework for Tracing, Automatic Differentiation, and Just-In-Time Compilation
</p>

Ryft is a Rust framework for numerical computing and machine learning inspired by
[JAX](https://docs.jax.dev/en/latest/). Write a function using array operations. Ryft can run it directly,
trace it into a reusable program, compute its derivatives, or apply it to a batch of inputs.

**These transformations compose.** Given a loss function for a single input, you can compute a gradient for each
item in a batch and compile the whole computation for a CPU or accelerator with [XLA](https://openxla.org/xla).

## Example

The energy of a recording is the sum of its squared samples. Here we define `energy` for one recording, use its
gradient to see how each sample affects the result, and compile a version that processes many recordings in one call.

Run `cargo add ryft` in a Rust project, put the following in `src/main.rs`, and run `cargo run`. The default `xla`
feature includes CPU support. The first build may [download native libraries][xla-sys-example].

```rust
use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, BatchAxis, Mul, ProgramError, Reduce, ReductionKind, batch, differentiate_at, trace};

/// Computes the energy of one recording.
fn energy<A: Mul + Reduce>(samples: A) -> Result<A, ProgramError> {
    samples.mul(&samples)?.reduce(&[0], ReductionKind::Sum)
}

fn main() -> Result<(), Error> {
    let first = [-2.0f32, 0.0, 3.0];
    let second = [1.0f32, 2.0, 2.0];
    let samples = Array::vector(first.to_vec())?;
    assert_eq!(energy(samples.clone())?, Array::scalar(13.0f32)?);

    // Trace once, then replay the program on different samples.
    let (_, program) = trace(energy, samples.clone())?;
    let next = Array::vector(second.to_vec())?;
    assert_eq!(program.interpret(next)?, Array::scalar(9.0f32)?);

    // Differentiate with respect to every sample in the first recording.
    let gradient = differentiate_at(samples).gradient(energy)?;
    assert_eq!(gradient.elements::<f32>()?, vec![-4.0, 0.0, 6.0]);

    // Compile a version that computes one energy per row.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);
    let rows = BatchAxis::new(0);
    let energies = jit::<_, ArrayType, ArrayType, _>(
        |(), recordings| Ok(batch(energy, recordings, rows, rows, None)?),
        &session,
        options,
    );

    let recordings = Array::matrix(2, 3, [first, second].concat())?;
    let input = session.place(recordings, PlacementOptions::default())?;
    let output = energies.execute((), input)?;
    assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![13.0, 9.0]);

    Ok(())
}
```

The bounds `Mul + Reduce` let `energy` work with both arrays and _tracers_. On an array, the multiplication and sum
run immediately. During [`trace`][core-example], Ryft passes a tracer that records the operations for a given input
shape and element type. That's why a program traced with the first recording also works on the second.

`batch` applies `energy` to each row of the matrix. Because we call `batch` inside `jit`, Ryft traces the entire
batched computation on the first call to `execute` and XLA compiles it as one program. A new batch with the same
shape and element type on the same device can [reuse the compiled code][xla-example].

## Crates

Start with `ryft` for the array operations, transformations, and XLA integration shown above. You can also use
the individual crates directly.

### Programs and Transformations

- [<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg"
    alt="" width="20" height="20" align="absmiddle"> `ryft`](#feature-flags)
  re-exports the core APIs and macros, with XLA enabled by default.
- [<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-core.svg"
    alt="" width="20" height="20" align="absmiddle"> `ryft-core`][ryft-core]
  provides CPU arrays, tracing, automatic differentiation, and batching.
- [<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-macros.svg"
    alt="" width="20" height="20" align="absmiddle"> `ryft-macros`][ryft-macros]
  generates Rust code for parameter traversal, operation dispatch, and kernels.
- [<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-kernels.svg"
    alt="" width="20" height="20" align="absmiddle"> `ryft-kernels`][ryft-kernels]
  verifies portable kernels and provides a reference interpreter and a compiler interface.

### Compilation and Execution

- [<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla.svg"
    alt="" width="20" height="20" align="absmiddle"> `ryft-xla`][ryft-xla]
  compiles traced programs with XLA and manages arrays on CPUs and accelerators.
- [<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mlir.svg"
    alt="" width="20" height="20" align="absmiddle"> `ryft-mlir`][ryft-mlir]
  lets you build and transform MLIR programs in dialects such as StableHLO.
- [<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-pjrt.svg"
    alt="" width="20" height="20" align="absmiddle"> `ryft-pjrt`][ryft-pjrt]
  uses device plugins to compile programs, manage buffers, and run executables.
- [<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-sys.svg"
    alt="" width="20" height="20" align="absmiddle"> `ryft-xla-sys`][ryft-xla-sys]
  provides the native libraries and C API bindings for MLIR and PJRT.

## Feature Flags

The [`ryft` crate][lib] always exposes `ryft::core`, `ryft::macros`, and `ryft::kernels`. It also re-exports
the core APIs and macros at the crate root. If you only need the built-in arrays and transformations, set
`default-features = false` to skip building XLA. The [core example][core-example] runs `energy` this way.

- **`xla`** is enabled by default. It adds [`ryft::xla`][ryft-xla] for placement and compilation,
  [`ryft::mlir`][ryft-mlir] for building and transforming compiler programs, and [`ryft::pjrt`][ryft-pjrt]
  for device access and execution.
- **`cuda-12`, `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal` and `mps`** enable XLA and request the corresponding
  device plugins. Check the [platform requirements][xla-sys-dependencies] and
  [device selection rules][xla-accelerators].

## Extending Ryft

- **Define a model.** Derive [`Parameterized`][macros-parameters] on a Rust struct that holds the model's weights
  and biases. When you differentiate a loss with respect to the model, each gradient appears in the field of the
  corresponding parameter.
- **Add an operation.** Start with a [composition of existing operations][core-composites]. To control how an
  operation translates to compiler instructions, supply an XLA [`LoweringRule`][xla-lowering-rules].
- **Write a kernel.** Use [`#[kernel]`][kernel-example] to describe how a program reads and writes tiles.
  Share arithmetic with a [Rust helper][kernel-helpers] or use [`#[kernel(inline)]`][kernel-inline]. You can
  [specialize the grid][kernel-grid] or use a [bounded loop][kernel-loop] when an input determines how long to run.
  Run the verified kernel on the host or compile it with a [`KernelCompiler`][kernels-compiler] adapter.

## Further Examples

- The [XLA example][xla-example] adds a silent sample to a recording. The energy stays the same, but the new
  input shape requires a separate compilation.
- The [kernel example][kernel-example] squares five samples in tiles of two and handles the last sample with a mask.
- The [MLIR example][mlir-example] builds a StableHLO function that squares three samples. The
  [PJRT example][pjrt-example] compiles that function and checks the result on the CPU.

## Why "Ryft"?

The name comes from **Rust + Lift**. Tracing “lifts” a computation into a program that Ryft can transform for automatic
differentiation and just-in-time compilation. That suggested **`rift`**. Since the name was already taken, I chose
**`ryft`**. The short spelling also reflects the project's goal of fast, efficient execution.

[core-composites]: https://docs.rs/crate/ryft-core/latest/source/src/operations/composites/
[core-example]: https://crates.io/crates/ryft-core#example
[kernel-example]: https://crates.io/crates/ryft-kernels#example
[kernel-grid]: https://crates.io/crates/ryft-kernels#specializing-a-grid
[kernel-helpers]: https://crates.io/crates/ryft-macros#calling-a-rust-helper
[kernel-inline]: https://crates.io/crates/ryft-macros#writing-an-inline-helper
[kernel-loop]: https://crates.io/crates/ryft-macros#combining-a-generic-helper-with-a-runtime-loop
[kernels-compiler]: https://docs.rs/crate/ryft-kernels/latest/source/src/compilation.rs
[lib]: https://docs.rs/crate/ryft/latest/source/src/lib.rs
[macros-parameters]: https://crates.io/crates/ryft-macros#parameters
[mlir-example]: https://crates.io/crates/ryft-mlir#example
[pjrt-example]: https://crates.io/crates/ryft-pjrt#example
[ryft-core]: https://crates.io/crates/ryft-core
[ryft-kernels]: https://crates.io/crates/ryft-kernels
[ryft-macros]: https://crates.io/crates/ryft-macros
[ryft-mlir]: https://crates.io/crates/ryft-mlir
[ryft-pjrt]: https://crates.io/crates/ryft-pjrt
[ryft-xla]: https://crates.io/crates/ryft-xla
[ryft-xla-sys]: https://crates.io/crates/ryft-xla-sys
[xla-accelerators]: https://crates.io/crates/ryft-xla#running-on-an-accelerator
[xla-example]: https://crates.io/crates/ryft-xla#example
[xla-lowering-rules]: https://docs.rs/crate/ryft-xla/latest/source/src/lowering/rules.rs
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

#### Acknowledgements

<sup>
Thanks to <a href="https://runs-on.com/">RunsOn</a> for providing our GitHub Actions runners infrastructure.
</sup>
