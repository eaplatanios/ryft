<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers-wordmark.svg"
    alt="ryft-optimizers" width="577">
</p>

---

<p align="center">
  Composable Gradient-Based Optimizers for Ryft
</p>

---

`ryft-optimizers` turns gradients into updates for parameterized structures in [`ryft-core`][ryft-core]. You can use a
ready-made optimizer such as `AdamW` or chain transformations to clip gradients, accumulate momentum and apply a
learning rate schedule. The same update runs eagerly on host arrays or inside a compiled training step.

The design takes inspiration from [Optax](https://optax.readthedocs.io/en/latest/). The optimizer defines the update
rule and you keep the state. Choose `Sgd` for a simple descent step, `Adam` for adaptive scaling or `Lbfgs` for
limited-memory quasi-Newton updates. Use `Masked` to apply a rule to selected parameters, `Partition` to train groups
with different rules and `MultiSteps` to accumulate gradients across batches. See [schedules][schedules] for learning
rate curves and [wrappers][wrappers] for update control.

## Example

Start with the vector `[0, 1]` and minimize the sum of `(x − 3)²` over its elements. The loss reaches zero at `[3, 3]`.
Use `Adam` with a constant learning rate of `0.1`.

Ryft includes `ryft::optimizers` by default. This example uses only host arrays, so you can skip XLA and checkpointing.
Run `cargo add ryft --no-default-features --features optimizers` in a Cargo project, put the following code in
`src/main.rs` and run `cargo run`.

```rust
use ryft::optimizers::{Adam, Optimizer, UpdateArguments, apply_updates};
use ryft::{Array, Reduce, differentiate_at};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let optimizer = Adam::new(0.1);
    let mut parameters = Array::vector(vec![0.0f32, 1.0])?;
    let mut state = optimizer.initialize(&parameters)?;

    for _ in 0..200 {
        let (_, gradients) = differentiate_at(parameters.clone()).value_and_gradient(|parameters| {
            let residuals = parameters - 3.0f32;
            (&residuals * &residuals).sum(&[0])
        })?;

        let (updates, next_state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new())?;
        parameters = apply_updates(parameters, updates)?;
        state = next_state;
    }

    println!("{:?}", parameters.elements::<f32>()?);
    Ok(())
}
```

The program prints two values close to `3`. To see how they get there, change `0..200` to `0..1`. The first gradient is
`[-6, -4]`, yet both parameters increase by about `0.1`. On the first step, Adam's rescaling divides each gradient by
approximately its own magnitude. The learning rate then sets the size of the change.

`update` returns both the signed changes and `next_state`. Pass the changes to `apply_updates`, which adds them to the
parameters. Pass `next_state` to the next call to `update` so Adam can use its running estimates of the gradients and
their squares, along with the step counts. Initializing the state inside the loop would discard that history on every
iteration.

## Combining Update Rules

The [composition example][composition] starts with a weight of `2` and a bias of `1`. It averages two batches of
gradients before clipping their global norm. Only the weight decays. Both parameters receive the learning rate.

Run `cargo run -p ryft --no-default-features --features optimizers --example optimizers_composition` from the Ryft
repository. The first batch leaves both values unchanged. The second moves them to `1.6` and `0.6`. Wrapping the whole
chain in `MultiSteps` advances both schedules once per pair of batches. If the bias stops learning, check that the
mask selects just the decay term and that the learning rate applies to both parameters.

[schedules]: https://docs.rs/ryft-optimizers/latest/ryft_optimizers/schedules/
[wrappers]: https://docs.rs/ryft-optimizers/latest/ryft_optimizers/wrappers/
[composition]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/optimizers/composition.rs
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md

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
