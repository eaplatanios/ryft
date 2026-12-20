# Writing Backend-Independent Code

A model that is written for built-in arrays should not need a second copy for XLA. This page writes the forward pass,
the loss and one training step of the XOR network once and runs all three on both backends. It assumes you have worked
through [Training a Network on XOR](../training/xor.md) and [Backends and Contexts](backends-and-contexts.md).

You will see why the forward pass needs only one bound, `A: ArrayOperations`, and why a generic function that calls a
transform such as `differentiate_at` needs several more.

## Example

The model and the data come unchanged from the XOR tutorial. The training step is a generic function, and `main` calls
it 300 times with plain gradient descent at a learning rate of 0.1. Pick the backend you want to run. Each choice has
its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`. Setting `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/backend-independent-reference.toml}}
```

```rust
{{#include ../../examples/backend_independent/reference.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/backend_independent/step.rs:step}}

{{#include ../../examples/backend_independent/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/backend-independent-xla.toml}}
```

```rust
{{#include ../../examples/backend_independent/xla.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/backend_independent/step.rs:step}}

{{#include ../../examples/backend_independent/xla.rs:main}}
```

`Linear`, `Mlp`, `loss`, `xor_problem` and `train_step` are the same as in the reference program. Only `main` differs.
It places the model, the data and the learning rate on a device, passes the session as the context and copies results to
the host before printing them.

</div>

### What You Should See

`cargo run` prints the same lines on both backends:

```text
{{#include ../../examples/backend_independent/output.txt}}
```

The initial predictions come from the generic forward pass before any update. The program requires every final
prediction to be within 0.1 of its target. A displayed loss of `0.0000` can still be positive.

## How the Generic Code Works

### The Forward Pass Behind `A: ArrayOperations`

This excerpt from the XOR model is the whole forward pass:

```rust
{{#include ../../examples/xor/model.rs:forward}}
```

[`ArrayOperations`](../api/ryft/trait.ArrayOperations.html) bundles the array capabilities, such as arithmetic, `dot`,
`tanh` and the reductions. The built-in `Array`, `ryft::xla::Array` and the tracers that transforms pass in all
implement it. The forward pass never names a backend. Each operation runs in the context of its inputs, as [Backends and
Contexts](backends-and-contexts.md) describes, so the same source computes on the host for built-in arrays and on a
device for XLA arrays. `loss` uses the same bound.

`Mlp<P>` is generic in the same way. `xor_problem` builds an `Mlp<Array>`, and in the XLA program `session.place` turns
it into an `Mlp<ryft::xla::Array>` in one call, because `Mlp` derives `Parameterized`.

### A Transform Calls Your Function with Tracers

Inside `train_step`, `value_and_gradient` does not call the closure with values of type `A`. It calls it with
`LinearizationTracer<C>` values, which compute the primal result in the context `C` and record the linear part of each
operation for reverse mode. `loss(&model, &inputs, &targets)` therefore runs at that tracer type, and the bound
`A: ArrayOperations` on `loss` has to hold for the tracer too. A generic function cannot know that from `A` alone, so
`train_step` states it in the bound `LinearizationTracer<C>: ArrayOperations`.

Remove that bound from the program and it no longer compiles. The compiler reports 135 errors, such as
``the trait bound `ArrayIrType: From<<C as Domain>::Type>` is not satisfied``, and traces them to the bound
`A: ArrayOperations` of `loss`. Nothing else promises that the tracer has the capabilities that `loss` uses.

### Why the Training Step Needs More Bounds

The natural first attempt reuses the bound of the forward pass:

```rust
{{#include ../../examples/backend_independent/unbounded.rs:step}}
```

It does not compile. The compiler reports unsatisfied trait bounds of the differentiation call, such as ``the trait
bound `<A as Typed>::Type: DifferentiableType` is not satisfied``. Some concern the type of `A` and others the context
of `A`, and the order in which they are listed can change from one build to the next. `A: ArrayOperations` promises that
`A` can compute array operations. `value_and_gradient` also needs to know that the context it runs in can differentiate
in reverse mode, and a generic function has to state that promise for the compiler to check it at every call.

The working `train_step` takes the context as a parameter `C`, passes it to
[`in_context`](../api/ryft/struct.DifferentiationBuilder.html#method.in_context) and states what the call requires:

| Bound | What it promises |
|---|---|
| `A: ArrayOperations<Type = C::Type>` | `A` computes array operations and has the same types as the context. |
| `C: Context<Value = A>` | `C` is a context whose values are `A`. |
| `ReverseModeDifferentiate<...>` and `Zero<A>` on `C` | The context supports what `value_and_gradient` requires. |
| `LinearizationTracer<C>: ArrayOperations` | `loss` can run on the tracers that the transform passes in. |
| The bound on `PartialEvaluationContext<C>` | Repeats a requirement of `ReverseModeDifferentiate`. |

The third row is the bound that `value_and_gradient` places on its context.
[`ReverseModeDifferentiate`](../api/ryft/trait.ReverseModeDifferentiate.html) says that the context can linearize the
function and transpose the result. The operation providers between its angle brackets let the gradient create a
reference for an active input that is itself a reference, freeze that reference into a value afterwards and create the
scalar 1 that starts reverse mode. [`Zero`](../api/ryft/trait.Zero.html) creates the zero cotangents. The last row
repeats a `where` clause of `ReverseModeDifferentiate`, which Rust does not imply for the users of the trait.

Two contexts satisfy these bounds in the example. The reference program passes
`EagerContext::<Array, ArrayOperation<Array>>::new()`, and the XLA program passes the session viewed as a context over
arrays. Neither `train_step` nor `loss` changes between them.

### Naming the Bound Once

The [MLP example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/models/mlp.rs) needs the same bound
on two functions, `train` and `run`. It names the third row once as a trait, `TrainingDomain<A>`, with a blanket
implementation for every context that satisfies it. Both functions then bound
`C: Context<Value = A> + TrainingDomain<A>` and repeat only the tracer bound and the restated `where` clause, because a
trait cannot imply them for its users. The example runs that loop on four value representations, built-in arrays and XLA
arrays as here and the array IR values of each backend, which [Arrays and Array IR
Values](arrays-and-array-ir-values.md) introduces.

When only an application needs to train, there is a simpler choice. Keep the model and the loss generic and call
`differentiate_at` from `main`, where the value type is concrete, as the [XOR tutorial](../training/xor.md) does. A
concrete call site needs no bounds at all.

## Where to Go Next

- [Arrays and Array IR Values](arrays-and-array-ir-values.md) runs a computation on values that can also be dimensions
  and references, which is the other half of the MLP example.
- [Transforms and Programs](transforms-and-programs.md) shows what the tracers record.
- [Training a Network on XOR](../training/xor.md) trains the same model with Adam instead of plain gradient descent.

The API reference for [`DifferentiationBuilder`](../api/ryft/struct.DifferentiationBuilder.html) lists the bounds of
every terminal function, including `value_and_gradient`.
