# Parameter Structures

A model is a Rust struct with arrays in its fields, and its gradient has to come back in the same shape so that you can
tell which number belongs to which weight. This chapter lists the arrays of the [XOR model](../training/xor.md) by path,
finds the four gradient arrays in the gradient that Ryft returns, and then changes some of the arrays while leaving the
others alone. It assumes you have read the XOR tutorial, because the program reuses its layers, its loss and its initial
model.

## Example

The only dependency is `ryft`, without XLA:

```toml
{{#include ../../generated/parameters-xor-paths.toml}}
```

The program includes the XOR model unchanged. Only the imports and `main` are new.

```rust
{{#include ../../examples/parameters/paths.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/parameters/paths.rs:main}}
```

`cargo run` prints the four arrays of the model with their types, and then the largest magnitude in each gradient array:

```text
{{#include ../../examples/parameters/paths_output.txt}}
```

## How a Structure Is Traversed

### Leaves and Paths

`#[derive(Parameterized)]` on `Linear<P: Parameter>` and `Mlp<P: Parameter>` makes each struct a _parameterized
structure_, a value that implements [`Parameterized<P>`](../api/ryft/trait.Parameterized.html) and holds values of type
`P` somewhere in its fields. Those values are its _leaves_. A leaf is indivisible. An `Array` is one leaf, no matter how
many elements it holds, so `Mlp<Array>` has four leaves and not 17 numbers. The program prints the type of each leaf
through the `Typed` trait, which gives its data type and shape.

Ryft visits the leaves in a fixed order, which is the order in which the fields are declared, depth first. Each leaf has
a [`ParameterPath`](../api/ryft/struct.ParameterPath.html) from the root of the structure to that leaf. `$` stands for
the whole model and each `.name` selects a field, so `$.hidden.bias` is the field `bias` of the field `hidden`. Other
containers add their own segments. An element of a `Vec` or of a Rust array adds `[0]`, a tuple position adds `.0`, a
map entry adds the `Debug` text of its key in brackets and an enum adds the name of its variant in snake case.

The derive accepts a struct or an enum with exactly one type parameter bounded by `Parameter`, and that structure must
own its leaves. Every field whose type mentions `P` is traversed, and any other field is carried along unchanged. Use
`#[derive(Parameter)]` on a type of your own to make it a single leaf, as the [macros
README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#parameters) does for a quantized
coefficient.

### The Gradient Has the Structure of the Model

[`differentiate_at`](../api/ryft/fn.differentiate_at.html) takes the model apart into its four leaves, differentiates
the loss with respect to each of them, and puts every gradient array back at the path of the array it belongs to. The
gradient is therefore another `Mlp<Array>`, and the assertion checks that its paths are those of the model. The four
gradient arrays are `gradients.hidden.weights`, `gradients.hidden.bias`, `gradients.output.weights` and
`gradients.output.bias`, with the same types as the arrays of the model.

Follow the output bias into its gradient. Its largest magnitude is exactly zero, which the program asserts. The loss is
the mean of the four squared errors $e_i$, so its derivative with respect to the output bias $b$ is

$$ \frac{\partial L}{\partial b} = \frac{2}{4} \sum_{i=1}^{4} e_i . $$

The initial biases are zero and $\tanh$ is odd, so the prediction for an input $-x$ is the negation of the prediction
for $x$. The four inputs come in two such pairs, so the predictions sum to zero, and the targets sum to zero as well.
The errors therefore sum to zero and so does this gradient, which is why the first update in the [XOR
tutorial](../training/xor.md#the-first-adam-update) leaves the output bias where it is.

### Mapping Leaves to Other Types

[`try_map_parameters`](../api/ryft/trait.Parameterized.html#method.try_map_parameters) calls a function on every leaf
and builds the same structure from the results. The function here turns an array into an `f32`, so the result is an
`Mlp<f32>` and `magnitudes.output.bias` is a plain number. The leaf type changes and the structure does not, because
`#[derive(Parameterized)]` defines `Mlp<P>` for every leaf type `P`. Use
[`map_parameters`](../api/ryft/trait.Parameterized.html#method.map_parameters) when the function cannot fail.

Underneath, mapping takes the _parameter structure_ of the value, which
[`parameter_structure`](../api/ryft/trait.Parameterized.html#method.parameter_structure) returns. It is the same
structure with each leaf replaced by a [`Placeholder`](../api/ryft/struct.Placeholder.html), here an `Mlp<Placeholder>`.
[`from_parameters`](../api/ryft/trait.Parameterized.html#method.from_parameters) fills a parameter structure with leaves
in traversal order. Too few or too many leaves return a [`ParameterError`](../api/ryft/enum.ParameterError.html) instead
of a structure.

## Updating Some Leaves

Training changes the leaves and keeps the structure. The next program computes one step of gradient descent with a
learning rate of 0.5 and builds two models from it. Every leaf of the first model takes the step, and only the output
layer of the second one does. Which model do you expect to have the lower loss after one step?

<details>
<summary>Complete Reference Program for Updating Selected Leaves</summary>

```toml
{{#include ../../generated/parameters-xor-update.toml}}
```

```rust
{{#include ../../examples/parameters/update.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/parameters/update.rs:main}}
```

</details>

```text
{{#include ../../examples/parameters/update_output.txt}}
```

### Arithmetic on Every Leaf

`Mlp` itself has no `-` or `*`, because the derive only traverses and rebuilds the structure. Wrapping it in a
[`Parameterwise`](../api/ryft/struct.Parameterwise.html) selects arithmetic on every leaf. Subtracting two wrapped
structures subtracts the arrays at the same paths, and multiplying by a single array, here the learning rate, applies
that array to every leaf. The single array must be on the right of the operator, because the orphan rules of Rust do not
allow Ryft to define `learning_rate * structure`. `into_inner` returns the plain `Mlp`.

The operators of `Parameterwise` panic when the two structures have different paths, just as an array operator panics on
a shape mismatch, which [Errors and Operators](errors-and-operators.md) explains. The functions
[`map`](../api/ryft/struct.Parameterwise.html#method.map) and
[`zip_map`](../api/ryft/struct.Parameterwise.html#method.zip_map) of `Parameterwise` apply a fallible function of your
own to every leaf, and `zip_map` returns an error instead of panicking when the paths differ.

### Selecting Leaves by Path

[`filter_parameters`](../api/ryft/trait.Parameterized.html#method.filter_parameters) calls a predicate with the path and
the value of every leaf. The result is an `Mlp<Option<Array>>` that holds `Some` for the leaves under `$.output` and
`None` for the two leaves of the hidden layer.
[`replace_parameters`](../api/ryft/trait.Parameterized.html#method.replace_parameters) takes such a structure and
replaces each leaf of the original model for which it holds `Some`, so `partial` has the stepped output layer and the
original hidden layer. The assertion checks the hidden weights.

The step on every leaf lowers the loss from 1.3196 to 1.0025 and the step on the output layer alone lowers it to 1.0360.
Try updating only the hidden layer. Change the prefix to `"$.hidden"`, compare `partial.output.weights` with
`model.output.weights` in the assertion and change the last print label to `hidden layer`. The loss becomes 1.1618.

[`partition_parameters`](../api/ryft/trait.Parameterized.html#method.partition_parameters) splits a structure into both
halves at once, and [`combine_parameters`](../api/ryft/trait.Parameterized.html#method.combine_parameters) joins them
again.

## Where to Go Next

- [Optimizers](../training/optimizers.md) applies update rules such as Adam to a whole parameterized structure.
- [Writing Backend-Independent Code](writing-backend-independent-code.md) explains the bounds that a generic function
  over a parameterized structure needs.
- The API reference for [`Parameterized`](../api/ryft/trait.Parameterized.html) lists the supported containers and the
  exact errors of each function.
