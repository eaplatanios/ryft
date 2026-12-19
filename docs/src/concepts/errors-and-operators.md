# Errors and Operators

Ryft offers each arithmetic operation in two forms. The fallible form, such as `x.add(&y)`, returns a `Result`. The
operator form, such as `x + y`, returns the sum itself and is what makes a forward pass read like the formula it
computes. Both forms run the same operation, so they differ only when the operation is invalid. This chapter adds two
vectors whose shapes do not agree, in both forms, on built-in arrays, in a traced function and in a differentiated
function, and shows where each error surfaces. It assumes you have seen the [XOR tutorial](../training/xor.md), whose
model uses both forms.

## Example

The only dependency is `ryft`, without XLA:

```toml
{{#include ../../generated/errors-fallible-forms.toml}}
```

```rust
{{#include ../../examples/errors/fallible.rs:imports}}

{{#include ../../examples/errors/fallible.rs:main}}
```

`cargo run` prints the error of each attempt:

```text
{{#include ../../examples/errors/fallible_output.txt}}
```

A vector of extent 2 and a vector of extent 3 cannot be broadcast to a common shape, so every attempt fails, and the
first assertion shows that the two forms agree when the shapes do. The fallible form is a function of a capability
trait, here [`Add`](../api/ryft/trait.Add.html), which the program imports. Its error is a
[`ProgramError`](../api/ryft/enum.ProgramError.html), and an invalid shape is its `Type` variant.

## Where an Invalid Operator Fails

### On an Array

An operator has to return an array, so it has nowhere to put an error. On a built-in `Array`, an invalid operator panics
with the message that the fallible form would have returned. This program is the first step of the example with `+` in
place of `add`:

```toml
{{#include ../../generated/errors-operator-panic.toml}}
```

```rust
{{#include ../../examples/errors/operator.rs:imports}}

{{#include ../../examples/errors/operator.rs:main}}
```

It exits with code 101, and its panic message is ``failed to broadcast shape `[3]` to shape `[2]` ``. The location that
the message names is in the arithmetic module of `ryft-core`, not on the line of your program that applied `+`. Run the
program again with `RUST_BACKTRACE=1`, and the backtrace lists your `main` a few frames below the panic.

### In a Traced Function

[`trace`](../api/ryft/fn.trace.html) calls the closure with a _tracer_ for each input, a value that stands in for an
input of a known type and records the operations applied to it, as in [Backends and
Contexts](backends-and-contexts.md#traced-execution). The record is a _program_ that Ryft can run or transform later.
The operators of this tracer do not panic. When an operation fails, the operator records the error with the trace and
returns a _poisoned_ tracer, a tracer that stands for that error instead of a value. Its state is
[`TracerState::Poison`](../api/ryft/enum.TracerState.html#variant.Poison), and it keeps the type of the left input,
which is why the closure prints `<poison:f32[2]>`. Later operators on a poisoned tracer return poisoned tracers too, so
the rest of the closure runs, and `trace` returns the error that poisoned the trace once the closure finishes.

The message differs from the eager one because a tracer has no elements to compute with. It infers the type of the sum
from the types of its inputs, and that inference rejects the two shapes. Both messages describe the same mismatch.

### In a Differentiated Function

[`differentiate_at`](../api/ryft/fn.differentiate_at.html) also calls the closure with tracers, but of a different kind,
and their operators panic like the operators of `Array`. The example uses the fallible form inside the closure, so `?`
returns the error from the closure and `gradient` returns it as a
[`DifferentiationError`](../api/ryft/enum.DifferentiationError.html), which prints the same message as the
`ProgramError` it holds. Replace the closure with `|x, y| (x + y).reduce(&[0], ReductionKind::Sum)`, and the program
prints the first three lines and then panics with `` `add` input types are not broadcast-compatible ``.

Use the fallible form wherever the shapes come from data the program does not control and the error should reach the
caller. Operators are fine where the shapes are known to agree, as in the XOR model.

## Ownership and Clones

The two forms also take their inputs differently, and that explains the clones in the XOR program.

| Call | Inputs | On invalid inputs |
|---|---|---|
| `x.add(&y)` | Borrows both. | Returns the error. |
| `&x + &y`, `x + y` on an `Array` | Owned or borrowed, on either side. | Panics. |
| `a + b` with `A: ArrayOperations` | Takes both by value. | Depends on the type of `a`. |

The fallible form borrows both inputs and leaves them usable, so the example calls `x.add(&y)` and still passes `x` and
`y` to `trace` afterwards. An `Array` implements each arithmetic operator for owned and borrowed inputs alike, as the
first assertion shows with `&x + &x`. The operator in the second program takes `x` and `y` by value, so neither is
usable after the sum.

Generic code sees only the bounds it names, as [Writing Backend-Independent Code](writing-backend-independent-code.md)
explains. The XOR model is written for any `A: ArrayOperations`, and
[`ArrayOperations`](../api/ryft/trait.ArrayOperations.html) requires `std::ops::Add<Output = Self>`, an operator that
takes both inputs by value. So `Linear::forward` writes `+ self.bias.clone()` to keep the bias in the model, and `loss`
clones `errors` to multiply it by itself. Cloning an `Array` shares its elements instead of copying them.
`differentiate_at` and `with_captures` also take their inputs by value, which is why the training loop clones the model
and the data on every step.

`Linear::forward` combines both forms. `dot` has no operator, so it is called in its fallible form with `?`, and the
bias is added with `+`.

## Where to Go Next

- [Transforms and Programs](transforms-and-programs.md) reads the program that `trace` returns when tracing succeeds.
- [Writing Backend-Independent Code](writing-backend-independent-code.md) explains the bounds of generic functions such
  as `Linear::forward`.
- The [arithmetic operations](../api/ryft/operations/arithmetic/index.html) document which operators each value
  implements and how scalars on either side are converted.
