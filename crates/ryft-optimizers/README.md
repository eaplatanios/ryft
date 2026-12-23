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

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-optimizers"><img
    src="https://img.shields.io/crates/v/ryft-optimizers.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-optimizers"><img
    src="https://docs.rs/ryft-optimizers/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-optimizers` turns gradients into updates for parameterized structures in [`ryft-core`][ryft-core]. You can use
a ready-made optimizer such as `AdamW` or chain transformations to clip gradients, accumulate momentum and apply a
learning rate schedule. The same update runs eagerly on host arrays or inside a compiled optimization step.

The design takes inspiration from [Optax](https://optax.readthedocs.io/en/latest/). The optimizer defines the update
rule and you keep the state. Choose `Sgd` for a simple descent step, `Adam` for adaptive scaling or `Lbfgs` for
limited-memory quasi-Newton updates. Use `Masked` to apply a rule to selected parameters, `Partition` to give different
groups their own rules and `MultiSteps` to accumulate gradients across batches. See [schedules][schedules] for learning
rate curves and [combinators][combinators] for selecting parameters and controlling when updates take effect.

For a step-by-step introduction, read [Optimizers][guide-optimizers] in the [Ryft guide][guide].

## Example

Start at `[0, 1]` and minimize the sum of `(x − 3)²` over both elements. The objective is zero at `[3, 3]`. Use `AdamW`
with a constant learning rate of `0.1`. Its default weight decay would also shrink both values toward zero, so
`with_weight_decay(0.0)` turns it off.

The `optimizers` feature of `ryft` exposes this crate as `ryft::optimizers`. This example uses only host arrays, so you
can skip XLA. Run `cargo add ryft --no-default-features --features optimizers` in a Cargo project, put the following
code in `src/main.rs` and run `cargo run`.

```rust
use ryft::optimizers::{AdamW, Optimizable, Optimizer};
use ryft::{Array, Reduce, differentiate_at};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let optimizer = AdamW::new(0.1).with_weight_decay(0.0)?;
    let mut parameters = Array::vector(vec![0.0f32, 1.0])?;
    let mut state = optimizer.initialize(&parameters)?;

    for _ in 0..200 {
        let (_, gradients) = differentiate_at(parameters.clone()).value_and_gradient(|parameters| {
            let residuals = parameters - 3.0f32;
            (&residuals * &residuals).sum(&[0])
        })?;

        let (update, next_state) = optimizer.update(&parameters, gradients, state)?;
        parameters = parameters.apply_update(update)?;
        state = next_state;
    }

    for value in parameters.elements::<f32>()? {
        assert!((value - 3.0).abs() < 1e-3, "{value} is not within 0.001 of 3");
    }

    Ok(())
}
```

The program checks that both values end within `0.001` of `3`. The optimizer holds only its configuration. On each step,
`optimizer.update` borrows the parameters, consumes the old state and returns `(update, next_state)`. The `update` holds
a signed change for each parameter. Import `Optimizable` to call `parameters.apply_update(update)` when you want to add
those changes. Assigning `next_state` to `state` carries AdamW's history into the next step. Initializing the state
inside the loop would discard that history on every iteration.

## How AdamW Chooses an Update

The [`AdamW` implementation][adamw] chains three transformations. [`ScaleByAdam`][scale-by-adam] rescales each gradient
element, `AddDecayedWeights` adds the weight decay, which is zero here, and `ScaleBySchedule` multiplies by the negative
learning rate. For each element with gradient `g`, `ScaleByAdam` keeps two running averages that start at zero, `m` for
the gradient and `v` for its square. At step `t`, counting from 1, it corrects both averages for their zero start and
divides one by the square root of the other. The default decay rates are `β₁ = 0.9` and `β₂ = 0.999`, and `ε = 1e-8`
keeps the denominator positive.

```text
m = β₁ · m + (1 − β₁) · g          m̂ = m / (1 − β₁ᵗ)
v = β₂ · v + (1 − β₂) · g²         v̂ = v / (1 − β₂ᵗ)
update = −0.1 · m̂ / (√v̂ + ε)
```

### The First Step

Change `0..200` to `0..1` to stop after one step.

| Initial value | Gradient `2(x − 3)` | First update, rounded | Next value, rounded |
|---:|---:|---:|---:|
| 0 | −6 | +0.1 | 0.1 |
| 1 | −4 | +0.1 | 1.1 |

The gradients have different sizes, so why do the values move by almost the same amount? After one step, `m = 0.1 · g`
is `[−0.6, −0.4]` and `v = 0.001 · g²` is `[0.036, 0.016]`. The corrections divide by `1 − 0.9` and `1 − 0.999`, which
recovers the gradient and its square. Dividing `m̂ = g` by `√v̂ = |g|` gives `−1` for both values, apart from `ε`. The
optimizer multiplies by the negative learning rate, and `parameters.apply_update(update)` adds the resulting `+0.1`. On
its first step, Adam moves every value by the learning rate, unless the gradient is close to `ε` in size.

### What the Second Step Remembers

The state that the first call returns is an `AdamWState`. Its `adam()` part holds `m = [−0.6, −0.4]`,
`v = [0.036, 0.016]` and a step count of `1`. Its `learning_rate()` part holds the count that selects the next learning
rate. At the new values `[0.1, 1.1]`, the gradients are `[−5.8, −3.8]`, and the second call blends them into the stored
averages.

| Value | Gradient | `m` | `v` | `m̂` | `√v̂` | Update, rounded |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | −5.8 | −1.12 | 0.069604 | −5.8947 | 5.9008 | +0.09990 |
| 1.1 | −3.8 | −0.74 | 0.030424 | −3.8947 | 3.9012 | +0.09983 |

With a count of `2`, the corrections divide by `1 − 0.9² = 0.19` and `1 − 0.999² = 0.001999`. The corrected averages
now combine both gradients. `m̂` gives the newer, smaller gradient more weight than `v̂` gives its square, so `|m̂|` is
slightly smaller than `√v̂` and each update falls just below `0.1`. A fresh state would have no history, and the second
step would move both values by `0.1` again.

## Combining Update Rules

The [composition example][composition] starts with a weight of `2` and a bias of `1`. It averages two batches of
gradients before clipping their global norm. Only the weight decays. Both parameters receive the learning rate.

Run `cargo run -p ryft --no-default-features --features optimizers --example optimizers_composition` from the Ryft
repository. The first batch leaves both values unchanged. The second moves them to `1.6` and `0.6`. Wrapping the whole
chain in `MultiSteps` advances both schedules once per pair of batches. If the bias stays fixed after the second batch,
check that the mask selects just the decay term and that the learning rate applies to both parameters.

## Further Examples

- To change the learning rate over time, pass a [schedule][schedules] to `AdamW::new` in place of `0.1`. For example,
  `AdamW::new(CosineDecaySchedule::new(0.1, 200)?.with_final_value(0.01)?)` starts at `0.1` and holds `0.01` after 200
  updates. The count in the `learning_rate()` part of the state selects the learning rate for each step.
- To adjust the rate manually, start with [`AdamW::new(AdjustableSchedule::new(1e-3)?)`][adjustable]. Change the rate
  with `state = state.with_learning_rate(Array::scalar(5e-4f32)?)?;` between updates. The new rate persists and the
  moments carry over. For a custom chain, pass the same schedule to [`ScaleBySchedule::learning_rate`][scaling] and
  call `with_value` on its state.
- To resume an optimization run, save the parameters and the optimizer state together, as [saving and loading named
  values][checkpoints-named-values] in `ryft-checkpoints` describes. The state is a parameterized structure, so the
  checkpoint stores each running average and step count under its own path.
- The [Inkling 2 training binary][training] in the Ryft repository trains a text decoder with AdamW and
  `with_weight_decay(0.0)`. Its first step compiles the whole training step with XLA.

[adamw]: https://docs.rs/crate/ryft-optimizers/latest/source/src/optimizers/adam.rs
[adjustable]:
  https://docs.rs/ryft-optimizers/latest/ryft_optimizers/optimizers/#changing-the-learning-rate-between-steps
[checkpoints-named-values]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md#saving-and-loading-named-values
[guide]: https://platanios.ai/ryft/
[guide-optimizers]: https://platanios.ai/ryft/training/optimizers.html
[scale-by-adam]: https://docs.rs/crate/ryft-optimizers/latest/source/src/transformations/adam.rs
[scaling]: https://docs.rs/ryft-optimizers/latest/ryft_optimizers/transformations/scaling/
[schedules]: https://docs.rs/ryft-optimizers/latest/ryft_optimizers/schedules/
[combinators]: https://docs.rs/ryft-optimizers/latest/ryft_optimizers/combinators/
[composition]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/optimizers/composition.rs
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[training]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/src/bin/inkling_2_training.rs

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
