# Random Numbers

To reproduce a random draw, keep its starting state. Ryft represents that state as an ordinary `u64` array, and a draw
returns the advanced state along with its samples. This chapter splits one state into independent states, reproduces a
draw, shows what happens when two layers reuse a state and builds a dropout mask. It assumes that you have read
[Quickstart](../getting-started/quickstart.md).

## Example

The program is the same on both backends, except that the XLA version copies the state and the activations to a device
and copies each result back to the host to print it. Pick the backend you want to run.

<div class="tabs" data-tabs-key="backend">

### Reference

```toml
{{#include ../../generated/random-reference.toml}}
```

```rust
{{#include ../../examples/random/reference.rs:imports}}

{{#include ../../examples/random/reference.rs:main}}
```

### XLA

```toml
{{#include ../../generated/random-xla.toml}}
```

```rust
{{#include ../../examples/random/xla.rs:imports}}

{{#include ../../examples/random/xla.rs:main}}
```

</div>

In both programs, `again` reproduces `first`, and the counter at the end of each `next state` advances by two. Compare
the two layers on the `reused key` and `split keys` lines.

```text
{{#include ../../examples/random/output.txt}}
```

Both programs printed these numbers on the CPU. The exact dropout mask depends on the implementation. Another backend
may draw a different mask even with the same state, shape and rate.

## How Random State Works

### A State Is a Key and a Counter

[`RandomAlgorithm::ThreeFry`](../api/ryft/enum.RandomAlgorithm.html) selects the ThreeFry-2x32 generator, whose state
type is `u64[2]` and holds a key followed by a counter. `Philox` selects the Philox-4x32 generator, whose `u64[3]` state
holds a key followed by a 128-bit counter. Each function of [`Random`](../api/ryft/trait.Random.html) reads the
algorithm from the type of the state it is called on.

The generator turns the key and the counter into bits, and every draw advances the counter by the number of times it ran
the generator. Each run of ThreeFry-2x32 produces two 32-bit words. The first uniform draw needs three 32-bit words, one
per `F32` sample, so it advances the counter from 0 to 2, and the second draw advances it to 4.

### Splitting a State

[`split_rng_key`](../api/ryft/trait.Random.html#tymethod.split_rng_key) draws one new key per requested state and pairs
each key with a zero counter, which is why the samples key prints as `[5723167036595107001, 0]`. It also returns the
parent state with its counter advanced, here to 3 after three 64-bit keys. Split once for each part of a program that
needs its own random numbers, and pass each part its own state.

### Drawing and Reproducing Samples

[`random_uniform`](../api/ryft/trait.Random.html#tymethod.random_uniform) returns the advanced state and samples in
$[0,1)$ of the requested type. The program passes the state that the first draw returns to the second draw. The third
draw starts from the original samples key with its counter at zero, reproducing the first sample exactly. To replay a
draw, keep the starting state and repeat the same call with the same shape and data type.
[`random_normal`](../api/ryft/trait.Random.html#tymethod.random_normal) and
[`random_categorical`](../api/ryft/trait.Random.html#method.random_categorical) follow the same pattern.

## Reusing a State by Mistake

The program initializes two layers from `layers_key` and discards the state that each draw returns. Both draws start
from the same key and counter, so both layers receive the same initial weights, `[0.5521919, 1.7816848]`. Their weights
can diverge during training if they receive different updates. Reusing a state for dropout with the same shape and rate
repeats the mask at every step.

The API makes the advanced state a return value, so reuse shows up in the code as a discarded state (`let (_, ...)`)
followed by another draw from the same value. Ryft does not track which states a program has used, and every draw
borrows its state, so the compiler cannot reject the second draw either. Unless you mean to repeat its numbers, use
every state for exactly one draw or one split. Two habits keep to that rule:

- Pass the state that a draw returns to the next draw, as the two uniform draws do.
- Split a fresh state once per consumer, as the fixed version does with `state.split_rng_key(2)`. It splits the advanced
  state that the first split returned. Splitting `layers_key` instead would start from the same key and counter as the
  two draws before it.

## Building a Dropout Mask

For a drop rate $0 \le p < 1$, [`dropout`](../api/ryft/trait.Dropout.html#method.dropout) keeps each element with
probability $1 - p$ and scales kept elements by $1 / (1 - p)$. With $p = 0.5$, each 1 in the example becomes either 0 or
2. The expected value stays 1. At $p = 1$, Ryft returns all zeros.

Pass the advanced state to draw a fresh mask. Two fresh draws can still coincide. For example, with just one element and
$p = 0.5$, there are only two possible masks. Repeating the same state, shape and rate on the same implementation
reproduces the mask, which lets differentiation apply that mask to the derivatives.

Without a state, the backends that Ryft provides draw the mask from a fixed state, so the program's two calls apply the
same mask, as they would at every training step. The API also allows a backend to replace a dropout without a state by a
fused kernel that draws its own mask. Pass a state whenever each call needs a fresh mask.
[`dropout_with_broadcast_axes`](../api/ryft/trait.Dropout.html#tymethod.dropout_with_broadcast_axes) shares one mask
element along chosen axes, for example across a sequence.

## Further Examples

- [Quickstart](../getting-started/quickstart.md) splits a state and draws initial weights for a linear model.
- The rustdoc of the [random module](../api/ryft/operations/random/index.html) defines each distribution, including how
  many bits it uses for each data type.
