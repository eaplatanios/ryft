# Random Numbers

To draw a fresh sample, pass the state that the previous draw returned. To reproduce the previous sample, clone its
starting state before the draw. Each draw consumes its [`RandomState`](../api/ryft/struct.RandomState.html), so Rust
catches a second use of the same state.

This chapter shows how to draw two vectors of samples, replay the first draw, give two layers independent initial
weights and draw a new dropout mask at each step. It assumes that you have read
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

In both programs, `again` reproduces `first`, and each uniform draw advances the counter in `next state` by two. Compare
the weights on the `cloned state` and `split states` lines.

```text
{{#include ../../examples/random/output.txt}}
```

Both programs printed these numbers on the CPU. The exact dropout mask depends on the implementation. Another backend
may draw a different mask even with the same state, shape and rate.

## How Random State Works

### A State Is a Key and a Counter

[`RandomState::from_seed`](../api/ryft/struct.RandomState.html#method.from_seed) uses the seed as the key and starts the
counter at zero. [`RandomAlgorithm::ThreeFry`](../api/ryft/enum.RandomAlgorithm.html) selects the ThreeFry-2x32
generator, whose `u64[2]` array holds the key followed by the counter. The example prints this array, `[42, 0]`, by
borrowing it with `state.value()`. `Philox` selects the Philox-4x32 generator, whose `u64[3]` array holds the key
followed by a 128-bit counter. Ryft can tell which generator to use from the type of the array.

The generator turns the key and the counter into bits, and every draw advances the counter by the number of times it ran
the generator. Each run of ThreeFry-2x32 produces two 32-bit words. The first uniform draw needs three 32-bit words, one
per `F32` sample, so it advances the counter from 0 to 2, and the second draw advances it to 4.

### Splitting a State

[`split`](../api/ryft/struct.RandomState.html#method.split) consumes a state and returns the advanced parent state and
an array of fresh states. Rust infers how many states to create from the pattern `[samples, layers, dropout]`. If you
only know the count at runtime, [`split_rng_key(count)`](../api/ryft/struct.RandomState.html#method.split_rng_key)
returns the advanced parent and a `Vec` of fresh states.

Each fresh state starts with a new key and a zero counter, which is why `samples` prints as `[5723167036595107001, 0]`.
ThreeFry generates one 64-bit key per run, so the parent advances to `[42, 3]`. The program saves that parent for
another split.

If a layer needs the same key regardless of the order in which you initialize the layers, reserve a separate state for
[`fold_in_rng_key`](../api/ryft/struct.RandomState.html#method.fold_in_rng_key). A call such as
`parent.clone().fold_in_rng_key(layer_id)?` consumes the clone and returns a single state. Use a distinct ID for each
layer. Avoid drawing or splitting from this parent too. For ThreeFry, folding in 1 gives the same state as the second
child of a split from the same parent.

### Drawing and Reproducing Samples

[`random_uniform`](../api/ryft/struct.RandomState.html#method.random_uniform) returns the advanced state and samples in
$[0,1)$ of the requested type. The first draw consumes `samples` and returns `next`. The second consumes `next` and
binds its own advanced state to the same name.
[`random_normal`](../api/ryft/struct.RandomState.html#method.random_normal) and
[`random_categorical`](../api/ryft/struct.RandomState.html#method.random_categorical) follow the same pattern.

The program saves `replay = samples.clone()` before the first draw. Cloning preserves both the key and the counter, so
the third draw starts at counter 0 again. Repeating the same call with the same shape and data type reproduces all three
elements of `first`.

## Reusing a State by Mistake

Remove `.clone()` from `layers.clone().random_normal(&weights_type)?` and run the program again. Rust reports a use of
the moved value `layers` on the next line. Even though the first call discards its advanced state with `_`, the call
still consumes `layers`. The same rule applies to a split.

Restore the clone. Both layers get the weights `[0.5521919, 1.7816848]` because they start from the same key and
counter. Their weights can diverge during training if they receive different updates. Recreating a state from the same
seed at each step can also repeat samples. Rust checks ownership of a state, but two separately created states can hold
the same numbers.

For independent initializations, split the advanced parent into `[left, right]` and give each layer its own state. This
is what the program does on the `split states` line. For successive draws in one sequence, pass the advanced state to
the next draw, as the two uniform draws do.

## Building a Dropout Mask

For a drop rate $0 \le p < 1$, [`dropout`](../api/ryft/trait.Dropout.html#method.dropout) keeps each element with
probability $1 - p$ and scales kept elements by $1 / (1 - p)$. With $p = 0.5$, each 1 in the example becomes either 0 or
2. The expected value stays 1. At $p = 1$, Ryft returns all zeros.

Pass `Some(dropout)` to supply a state. The first result is the array of activations after dropout and the second,
`next`, is the optional advanced state. Pass `next` directly to the next call for a fresh draw. Two draws can still
coincide. For example, with just one element and $p = 0.5$, there are only two possible masks.

Without a state, the backends that Ryft provides draw the mask from a fixed state, so the program's two calls apply the
same mask, as they would at every training step. The API also allows a backend to replace a dropout without a state by a
fused kernel that draws its own mask. Pass a state whenever each call needs a fresh mask.
[`dropout_with_broadcast_axes`](../api/ryft/trait.Dropout.html#tymethod.dropout_with_broadcast_axes) shares one mask
element along chosen axes, for example across a sequence.

## Transforming a Function That Draws Samples

A `RandomState<P>` is a [parameterized structure](../concepts/parameter-structures.md) with one leaf of type `P`. The
XLA example passes the whole state to `session.place`, which replaces the host array with a device array. Pass the state
as a dynamic input to a [compiled training step](../compilation/just-in-time-compilation.md) and return the advanced
state with the updated model. Seeding the generator inside the step would restart the sequence on every call.

When [batching](../batching/batching.md) a function that applies dropout, replicating the state gives every example the
same mask. For independent draws, split one state per example and stack the arrays that `into_value()` returns. Wrap the
result with `RandomState::new` and map over the new axis. Each example then draws from its own state and returns its own
advanced state. Mapping over states requires a statically known batch size.

When [differentiating](../differentiation/differentiation.md) the same function, Ryft uses the mask from the forward
computation for the derivatives. For the matrix of ones above, a dropped element gets a derivative of 0 and a kept
element gets a derivative of 2. Computing the derivative does not advance the state a second time.

## Further Examples

- [Quickstart](../getting-started/quickstart.md) splits a state and draws initial weights for a linear model.
- [Checkpointing](../training/checkpointing.md) saves a state so that a resumed run draws the same targets as an
  uninterrupted run.
- The rustdoc of the [random module](../api/ryft/operations/random/index.html) defines each distribution, including how
  many bits it uses for each data type.
