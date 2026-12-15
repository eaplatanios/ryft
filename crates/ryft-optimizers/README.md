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
> `ryft` is currently a work in progress and is evolving very actively. APIs and module or crate boundaries may change.

`ryft-optimizers` provides gradient-based optimizers for [`ryft-core`][ryft-core] parameter structures. Its design is
inspired by [Optax](https://optax.readthedocs.io/en/latest/).

An optimizer takes gradients, the current state, and the parameters and returns updates and the next state.
You can use a ready-made optimizer such as `AdamW` or chain transformations to clip gradients, accumulate momentum,
and apply a learning rate schedule. The same update runs eagerly on host arrays or inside a compiled training step.

## Example

Use `AdamW` with weight decay disabled to minimize the sum of `(x - 3)²` over the elements of a vector. For this host
example, run `cargo add ryft --no-default-features` and `cargo add ryft-optimizers`, then put the following in
`src/main.rs` and run `cargo run`.

```rust
use ryft::{Array, FillLike, Mul, Reduce, ReductionKind, Sub, differentiate_at};
use ryft_optimizers::{AdamW, Optimizer, UpdateArguments, apply_updates};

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

Both elements approach `3`. The optimizer keeps the moment estimates and step count in `state`. Each call to
`update` returns a new state for the next iteration, and `apply_updates` adds the updates to the parameters.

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
