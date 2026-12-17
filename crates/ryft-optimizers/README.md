<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers-wordmark.svg"
    alt="ryft-optimizers" width="577">
</p>

---

<p align="center">
  Composable Gradient-Based Optimizers
</p>

---

> [!WARNING]
> Ryft is under active development. APIs and module or crate boundaries may change.

`ryft-optimizers` turns gradients into updates for [`ryft-core`][ryft-core] parameter structures. You can use a
ready-made optimizer such as `AdamW` or chain transformations to clip gradients, accumulate momentum and apply a
learning rate schedule. The same update runs eagerly on host arrays or inside a compiled training step.

The design takes inspiration from [Optax](https://optax.readthedocs.io/en/latest/). The optimizer defines the update
rule and the caller keeps the state. Each step takes the gradients, the previous state and the current parameters. It
returns the changes to apply to those parameters and the state to use on the next step.

## Example

Start with the vector `[0, 1]` and minimize the sum of `(x - 3)²` over its elements. The loss reaches zero at `[3, 3]`.
Disable weight decay so that `AdamW` will not pull the parameters toward zero as they approach the target.

Ryft includes `ryft::optimizers` by default. This example uses only host arrays, so you can skip XLA and checkpointing.
Run `cargo add ryft --no-default-features --features optimizers` in a Cargo project, put the following code in
`src/main.rs` and run `cargo run`.

```rust
use ryft::optimizers::{AdamW, Optimizer, UpdateArguments, apply_updates};
use ryft::{Array, FillLike, Mul, Reduce, ReductionKind, Sub, differentiate_at};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let optimizer = AdamW::new(0.1).with_weight_decay(0.0)?;
    let mut parameters = Array::vector(vec![0.0f32, 1.0])?;
    let mut state = optimizer.initialize(&parameters)?;

    for _ in 0..200 {
        let (_, gradients) = differentiate_at(parameters.clone()).value_and_gradient(|parameters| {
            let residuals = Sub::sub(&parameters, &parameters.fill_like(3.0f32)?)?;
            Mul::mul(&residuals, &residuals)?.reduce(&[0], ReductionKind::Sum)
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
parameters. Pass `next_state` to the next call to `update` so AdamW can use its running estimates of the gradients and
their squares, along with the step counts. Initializing the state inside the loop would discard that history on every
iteration.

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
