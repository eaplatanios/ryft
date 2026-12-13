<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-core-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-core-wordmark.svg"
      alt="ryft-core" width="388">
  </picture>
</h1>

`ryft-core` lets you write a numerical function in Rust and change how it runs. You can evaluate it on arrays, record
its operations as a reusable program, compute its derivatives, or apply it to a batch of inputs. The same function works
with the built-in CPU arrays and with device arrays from [`ryft-xla`](../ryft-xla).

## Example

The energy of a signal is the sum of the squares of its samples. Given a recording, which sample has the greatest effect
on its energy? Given a whole collection, how can you compute one energy per recording? We'll use the same `energy`
function for both questions.

The only dependency is [`ryft`](../ryft). Set `default-features = false` in its Cargo dependency entry to run the
example with the built-in arrays and skip building XLA.

```rust
use ryft::{Array, BatchAxis, Mul, ProgramError, Reduce, ReductionKind, batch, differentiate_at, trace};

/// For a signal x, the energy is E(x) = ∑ᵢ xᵢ² = ‖x‖₂².
fn energy<A: Mul + Reduce>(samples: A) -> Result<A, ProgramError> {
    samples.mul(&samples)?.reduce(&[0], ReductionKind::Sum)
}

fn main() -> Result<(), ProgramError> {
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;

    // Record the map x ↦ E(x) for any vector of three f32 samples.
    let (_, program) = trace(energy, samples.clone())?;

    // E(x) = (−2)² + 0² + 3² = 13.
    // Each sample contributes ∂E/∂xᵢ = 2xᵢ, so ∇E(x) = 2x = [−4, 0, 6].
    let (value, gradient) = differentiate_at(samples).value_and_gradient(energy)?;
    assert_eq!(value.elements::<f32>()?, vec![13.0]);
    assert_eq!(gradient.elements::<f32>()?, vec![-4.0, 0.0, 6.0]);

    // Replay the program on a second signal y, where E(y) = 1² + 2² + 2² = 9.
    let next = Array::vector(vec![1.0f32, 2.0, 2.0])?;
    assert_eq!(program.interpret(next.clone())?, energy(next)?);

    let recordings = Array::matrix(2, 3, vec![-2.0f32, 0.0, 3.0, 1.0, 2.0, 2.0])?;

    // Batching over rows gives one energy per recording, [E(x), E(y)] = [13, 9].
    let energies = batch(energy, recordings.clone(), BatchAxis::new(0), BatchAxis::new(0), None)?;
    assert_eq!(energies.elements::<f32>()?, vec![13.0, 9.0]);

    // A direct call sums down each column i, giving xᵢ² + yᵢ² at each sample position.
    assert_eq!(energy(recordings)?.elements::<f32>()?, vec![5.0, 4.0, 13.0]);

    Ok(())
}
```

The bounds `Mul + Reduce` name the two [capabilities](src/operations/mod.rs) that `energy` needs. The input and result
share a Rust type `A` even when their shapes differ. For instance, summing the squares of three samples takes a vector
to a scalar. Both are [`Array`](src/arrays/arrays.rs) values when you call `energy` directly.

## How Program Transformations Work

### Recording and Replaying a Calculation

Calling `energy(next)` computes the answer immediately. [`trace(energy, samples.clone())`](src/tracing.rs)
runs the same Rust function once with a _tracer_ representing a vector of three 32-bit floats. A tracer is a
[value](src/programs/values.rs) that passes operations to the context handling the transformation. Here the context
records the operations. Only the type of `samples` matters, so the numbers `[-2, 0, 3]` stay out of the recorded
program.

| Step               | Shape | With `samples` | With `next` |
|--------------------|-------|----------------|-------------|
| Input              | `[3]` | `[-2, 0, 3]`   | `[1, 2, 2]` |
| Square each sample | `[3]` | `[4, 0, 9]`    | `[1, 4, 4]` |
| Sum along axis 0   | `[]`  | `13`           | `9`         |

`trace` returns the inferred output type and a [`Program`](src/programs/mod.rs). Each instruction records an operation
and the values it reads and produces. Both inputs of the multiplication refer to the same program input. The reduction
reads the product and returns a scalar. [`program.interpret(next)`](src/interpretation.rs) replays those instructions
with new data. Ordinary Rust code in `energy` runs during tracing, so a Rust print statement there would run once when
recording and stay silent during replay.

### Following the Same Operations Backward

[`differentiate_at(samples)`](src/differentiation/mod.rs) selects the values to vary. `value_and_gradient` computes the
energy and the rate of change with respect to each sample. Ryft uses the operations' derivative rules to build a linear
program that describes how small input changes affect the output. Reverse mode works backward through that program,
starting with a weight of 1 on the scalar energy:

1. The [sum](src/operations/reductions.rs) gives each square a weight of 1.
2. In a [product](src/operations/arithmetic.rs), each input gets the other input's value times that weight.
   The same sample `x` appears twice, so its two contributions add up to `2x`.

For `[-2, 0, 3]` the gradient is `[-4, 0, 6]`. The last sample has the largest effect. Increasing it by `0.01` raises
the energy by about `0.06`. Increasing the first sample toward zero lowers the energy.

### Which Axis Does the Sum Reduce?

The two rows of `recordings` are the signals from the table. Calling `energy(recordings)` directly sums along
axis 0 of the matrix, combining corresponding samples from _different_ recordings. That gives three numbers,
`[4 + 1, 0 + 4, 9 + 4]`.

[`batch`](src/batching.rs) maps `energy` over the rows. The first `BatchAxis::new(0)` marks axis 0 as the batch axis,
and `None` lets Ryft infer that there are two recordings. Inside `energy`, each row is a vector. Ryft's batching rule
therefore translates axis 0 of the sum to axis 1 of the matrix. The second `BatchAxis::new(0)` stacks the two scalar
results into `[13, 9]`.

The same distinction matters for training. Batching a gradient calculation gives one gradient per example.
Differentiating the mean loss gives a single gradient for the shared model parameters. With
[`Parameterized`](src/parameters.rs), that gradient can have the same nested Rust structure as the model.

## Further Examples

- The [XLA example](../ryft-xla/README.md#example) compiles `energy` for a device and shows which recordings
  can share the compiled code.
- The [custom derivative examples](src/operations/composites/mod.rs) use `composite` to give a function its
  own derivative rule while keeping the original calculation.
- The [multilayer perceptron](../ryft/examples/mlp.rs) differentiates a model while keeping training data fixed,
  then uses the gradients to update its parameters.

#### License

<sup>
Licensed under either <a href="../../LICENSE-APACHE">Apache License, Version 2.0</a>
or <a href="../../LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
