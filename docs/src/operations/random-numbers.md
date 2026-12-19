# Random Numbers

Ryft has no hidden random number generator. A _random state_ is an ordinary `u64` array, the same state always produces
the same numbers, and every draw returns a new state together with its samples. This chapter splits one state into
independent states, draws from them twice, reproduces a draw, shows what goes wrong when a program draws from the same
state twice by mistake, and builds a dropout mask. It assumes that you have read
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

Both programs print the same lines:

```text
{{#include ../../examples/random/output.txt}}
```

The two backends draw bit for bit the same numbers in this program, on the CPU. For dropout, the API specifies only the
distribution of the mask, so another backend may draw a different mask from the same state.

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

[`random_uniform`](../api/ryft/trait.Random.html#tymethod.random_uniform) returns a pair of the advanced state and
samples in $[0, 1)$ of the requested type. The program passes the state that the first draw returns to the second draw,
so the second sample differs from the first. The third draw uses the samples key again on purpose. It starts from the
same key and counter and reproduces the first sample exactly. To reproduce a run, keep the state and start from it
again.
[`random_normal`](../api/ryft/trait.Random.html#tymethod.random_normal) and
[`random_categorical`](../api/ryft/trait.Random.html#method.random_categorical) follow the same pattern.

## Reusing a State by Mistake

The program initializes two layers from `layers_key` and discards the state that each draw returns. Both draws start
from the same key and counter, so both layers receive the same weights, `[0.5521919, 1.7816848]`. Nothing fails. A model
initialized this way trains with identical layers, and dropout masks drawn this way repeat at every step.

The API makes the advanced state a return value, so reuse shows up in the code as a discarded state (`let (_, ...)`)
followed by another draw from the same value. Ryft does not track which states a program has used, and every draw
borrows its state, so the compiler cannot reject the second draw either. Unless you mean to repeat its numbers, use
every state for exactly one draw or one split. Two habits keep to that rule:

- Pass the state that a draw returns to the next draw, as the two uniform draws do.
- Split a fresh state once per consumer, as the fixed version does with `state.split_rng_key(2)`. It splits the
  advanced state that the first split returned. Splitting `layers_key` instead would start from the same key and
  counter as the two draws before it.

## Building a Dropout Mask

[`dropout`](../api/ryft/trait.Dropout.html#method.dropout) keeps each element with probability $1 - p$ and scales the
kept elements by $1 / (1 - p)$, so that the expected value of every element is unchanged. With $p = 0.5$ every element
of the matrix of ones becomes 0 or 2. Called with a state, it returns the advanced state, and the next call with that
state draws a different mask. The same state always draws the same mask, which is what lets differentiation apply the
same mask to the derivatives.

Without a state, the backends that Ryft provides draw the mask from a fixed state, so the program's two calls apply the
same mask, as they would at every training step. The API also allows a backend to replace a dropout without a state by a
fused kernel that draws its own mask. Pass a state whenever each call needs a fresh mask.
[`dropout_with_broadcast_axes`](../api/ryft/trait.Dropout.html#tymethod.dropout_with_broadcast_axes) shares one mask
element along chosen axes, for example across a sequence.

## Further Examples

- [Quickstart](../getting-started/quickstart.md) splits a state and draws initial weights for a linear model.
- The rustdoc of the [random module](../api/ryft/operations/random/index.html) defines each distribution, including how
  many bits it uses for each data type.
