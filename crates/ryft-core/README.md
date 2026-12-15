<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-core-wordmark.svg"
    alt="ryft-core" width="388">
</p>

---

<p align="center">
  Arrays, Tracing, and Composable Program Transformations
</p>

---

`ryft-core` lets you write a numerical function in Rust and change how it runs. You can evaluate it on arrays, record
its operations as a reusable program, compute its derivatives, or apply it to a batch of inputs. The same function works
with the built-in CPU arrays and with device arrays from [`ryft-xla`][ryft-xla].

## Example

The energy of a signal is the sum of the squares of its samples. Given a recording, which sample has the greatest effect
on its energy? Given a whole collection, how can you compute one energy per recording? We'll use the same `energy`
function for both questions.

The only dependency is [`ryft`][ryft]. Set `default-features = false` in its Cargo dependency entry to run the example
with the built-in arrays and skip building XLA.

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

The bounds `Mul + Reduce` name the two [capabilities][operations] that `energy` needs. The input and result share a Rust
type `A` even when their shapes differ. For instance, summing the squares of three samples takes a vector to a scalar.
Both are [`Array`][array] values when you call `energy` directly.

## Architecture

Ryft separates the operations a function requests from how those operations run. In Rust, a function's trait bounds
specify which operations it needs. The values passed to the function determine how Ryft interprets them. This design
draws on [JAX](https://docs.jax.dev/en/latest/). The [Autodidax tutorial](https://docs.jax.dev/en/latest/autodidax.html)
shows how to build composable transformations by giving the same primitive operations different interpretations, and
formed most of the inspiration behind building Ryft in the first place. In fact, large part of my goal when I started
building Ryft was to better understand how JAX works and what a strongly typed variant of that design could look like.

### Values and Operations

A [`Value`][values] can be a concrete array or a _tracer_ that represents a value during a transformation. Both can
implement the same capabilities. For example, `Mul` lets a function request a product. An [`Operation`][operation]
describes that calculation independently of any particular inputs. It defines how to infer output types from input types
and declares any effects. Each operation also supplies rules for the transformations it supports, such as the product
rule for differentiation.

A [`Domain`][contexts] specifies which types, values, constants and operations can appear together. For example, the
[array intermediate representation][arrays] lets arrays, dimensions and references flow through the same program.
For dynamic shapes, a program can take an array's length as a separate input.

### How Transformations Compose

A built-in array can multiply its elements directly. A tracer passes the operation and its inputs to a
[`Context`][contexts]. Applying an operation in a context is called _binding_. The context can compute the result,
record an instruction, or apply a transformation rule and pass the resulting operations to its parent.

```text
                             Operation and inputs
                                       │
                                       ▼
                                `Context::bind`  ◄──────────────────────────────────┐
                                       │                                            │
            ┌──────────────────────────┴──────────────────────────┐                 │
            ▼                          ▼                          ▼                 │
     Eager evaluation               Staging                Transformation           │
            │                          │                          │                 │
            ▼                          ▼                          ▼                 │
     Compute results         Record an instruction     Rewrite for the parent       │
                                                                  │                 │
                                                                  └─────────────────┘
```

Nesting contexts lets transformations compose. For example, a batching rule can turn a sum over a vector into one sum
per row of a matrix. An eager parent computes those sums immediately. A tracing parent records the matrix operation.
The batching rule is the same in both cases.

### Programs and Backends

Tracing produces an immutable, typed [`Program`][programs]. Its instructions connect operation inputs to earlier
results, program inputs or constants. Nested regions hold computations such as loop bodies. At the boundary,
[`Parameterized`][parameters] connects individual program values to the fields of Rust structs and tuples.
This lets Ryft differentiate a model and return its gradients in a struct with the same fields.

You can replay a program in another context with [`Program::interpret_in_context`][interpretation] or transform the
program itself. For example, [`Program::batched`][array-batching] rewrites a recorded array program to handle a batch
without calling the original Rust function again.

For [just-in-time compilation][compilation], `ryft-core` manages input signatures, specialization and executable reuse.
Each backend implements [`CompilationDomain`][compilation-domains] to lower the program, compile it and run the
executable. In [`ryft-xla`][ryft-xla], the [`Session`][xla-compilation-domains] provides that implementation.

## How Ryft Transforms the Energy Function

### Recording and Replaying a Calculation

[`trace(energy, samples.clone())`][tracing] runs `energy` once with a tracer representing a vector of three 32-bit
floats. Only the type of `samples` matters. The numbers `[-2, 0, 3]` stay out of the recorded program, so the same
instructions work for `next`.

| Step               | Shape | With `samples` | With `next` |
|--------------------|-------|----------------|-------------|
| Input              | `[3]` | `[-2, 0, 3]`   | `[1, 2, 2]` |
| Square each sample | `[3]` | `[4, 0, 9]`    | `[1, 4, 4]` |
| Sum along axis 0   | `[]`  | `13`           | `9`         |

`trace` returns the inferred output type and the program. Both inputs of the multiplication refer to the same program
input, and the sum reads the product. [`program.interpret(next)`][interpretation] replays those instructions with new
data. Ordinary Rust code runs during tracing, so a Rust print statement in `energy` would run once during recording
and stay silent during replay.

### Following the Same Operations Backward

[`differentiate_at(samples)`][differentiation] selects the values to vary. `value_and_gradient` computes the energy and
the rate of change with respect to each sample. Ryft uses the operations' derivative rules to build a linear program
that describes how small input changes affect the output. Reverse mode works backward through that program, starting
with a weight of 1 on the scalar energy.

1. The [sum][reductions] gives each square a weight of 1.
2. In a [product][arithmetic], each input gets the other input's value times that weight.
   The same sample `x` appears twice, so its two contributions add up to `2x`.

For `[-2, 0, 3]` the gradient is `[-4, 0, 6]`. The last sample has the largest effect. Increasing it by `0.01` raises
the energy by about `0.06`. Increasing the first sample toward zero lowers the energy.

### Which Axis Does the Sum Reduce?

The two rows of `recordings` are the signals from the table. Calling `energy(recordings)` directly sums along
axis 0 of the matrix, combining corresponding samples from _different_ recordings. That gives three numbers,
`[4 + 1, 0 + 4, 9 + 4]`.

[`batch`][batching] maps `energy` over the rows. The first `BatchAxis::new(0)` marks axis 0 as the batch axis, and
`None` lets Ryft infer that there are two recordings. Inside `energy`, each row is a vector. Ryft's batching rule
therefore translates axis 0 of the sum to axis 1 of the matrix. The second `BatchAxis::new(0)` stacks the two scalar
results into `[13, 9]`.

### Tracing a Batched Function

To see the two contexts at work, insert these lines before the final assertion in `main`. The outer `trace` records the
operations that the inner `batch` produces.

```rust
let (_, batched) = trace(
    |x| Ok(batch(energy, x, BatchAxis::new(0), BatchAxis::new(0), None)?),
    recordings.clone(),
)?;
println!("{batched}");
assert_eq!(batched.interpret(recordings.clone())?, energies);
```

The printed program names each value with a number. The input `%0` is the entire matrix of recordings.

```text
lambda %0:f32[2, 3] .
let %1:f32[2, 3] = mul %0 %0
    %2:f32[2] = reduce [kind=sum, axes=[1]] %1
in (%2)
```

The program contains one multiplication and one reduction for the whole batch. The `axes=[1]` in the recorded
instruction is the result of the batching rule. Replaying the program now computes both energies directly.

The order of transformations matters. In training, batching a gradient calculation gives one gradient per example.
Differentiating the mean of the batched losses gives one gradient for the shared model parameters.

## Further Examples

- The [XLA example][xla-example] compiles `energy` for a device and shows which recordings can share the compiled code.
- The [custom derivative examples][composites] use `composite` to give a function its own derivative rule while keeping
  the original calculation. Annotate the primal input with the tracer type to select the builder. For example,
  `composite(|x: ArrayTracer| square(&x))` lets the primal and its rules work with projected XLA arrays while
  keeping the native kernel in the enclosing operation family. See the [XLA kernel rules][kernel-rules].
- The [layer example][layer] differentiates `y = wx + b` with respect to the weight and bias while holding the
  input fixed. The gradient has the same fields as the layer.

[arithmetic]: https://docs.rs/crate/ryft-core/latest/source/src/operations/arithmetic.rs
[array]: https://docs.rs/crate/ryft-core/latest/source/src/arrays/arrays.rs
[array-batching]: https://docs.rs/crate/ryft-core/latest/source/src/arrays/batching.rs
[arrays]: https://docs.rs/crate/ryft-core/latest/source/src/arrays/mod.rs
[batching]: https://docs.rs/crate/ryft-core/latest/source/src/batching.rs
[compilation]: https://docs.rs/crate/ryft-core/latest/source/src/compilation/mod.rs
[compilation-domains]: https://docs.rs/crate/ryft-core/latest/source/src/compilation/domains.rs
[composites]: https://docs.rs/crate/ryft-core/latest/source/src/operations/composites/mod.rs
[contexts]: https://docs.rs/crate/ryft-core/latest/source/src/contexts.rs
[differentiation]: https://docs.rs/crate/ryft-core/latest/source/src/differentiation/mod.rs
[interpretation]: https://docs.rs/crate/ryft-core/latest/source/src/interpretation.rs
[kernel-rules]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#kernel-rules
[layer]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#parameters
[operation]: https://docs.rs/crate/ryft-core/latest/source/src/programs/operations.rs
[operations]: https://docs.rs/crate/ryft-core/latest/source/src/operations/mod.rs
[parameters]: https://docs.rs/crate/ryft-core/latest/source/src/parameters.rs
[programs]: https://docs.rs/crate/ryft-core/latest/source/src/programs/mod.rs
[reductions]: https://docs.rs/crate/ryft-core/latest/source/src/operations/reductions.rs
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[ryft-xla]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md
[tracing]: https://docs.rs/crate/ryft-core/latest/source/src/tracing.rs
[values]: https://docs.rs/crate/ryft-core/latest/source/src/programs/values.rs
[xla-compilation-domains]: https://docs.rs/crate/ryft-xla/latest/source/src/compilation/domains.rs
[xla-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#example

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
