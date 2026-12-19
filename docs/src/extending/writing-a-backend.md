# Writing a Backend

A _backend_ carries out array operations. Ryft includes the reference backend of the built-in `Array` and the XLA
backend, and you can add your own in a separate crate. This chapter builds one for signals of `F32` samples in host
memory. Multiplying the samples and summing them is enough to run the `energy` function from the
[Introduction](../index.md) unchanged.

It assumes you have read [Architecture and Extensibility](architecture-and-extensibility.md), which explains where a
backend sits among the crates. By the end, the same generic function will run on `Array` and on the new backend, a
traced program will replay through the new backend, and you will have seen how Ryft rejects an operation that the
backend does not provide, once when the program runs and once when it compiles.

## Example

The program needs only `ryft` with its default features disabled.

```toml
{{#include ../../generated/backend-signal.toml}}
```

```rust
{{#include ../../examples/backend/signal.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/backend/signal.rs:value}}

{{#include ../../examples/backend/signal.rs:operations}}

{{#include ../../examples/backend/signal.rs:context}}

{{#include ../../examples/backend/signal.rs:main}}
```

In the output of `cargo run`, compare the scalar `f32[]` after summing over axis 0 with the vector `f32[3]` after
summing over no axes.

```text
{{#include ../../examples/backend/signal_output.txt}}
```

Both backends compute an energy of 13 for the samples $(-2, 0, 3)$. `energy` asks the new backend for two operations, a
multiplication and a sum. The next sum preserves the three samples. The backend then refuses to compute a maximum, and
the program checks the kind of error.

The three parts of the backend answer different questions.

| Part | In the program | What it decides |
|---|---|---|
| Value | `Signal` | What flows through a function, and its type |
| Operation family | `SignalOperation` | Which operations the backend accepts |
| Context | `SignalContext` | What applying one of those operations does |

## How the Backend Works

### The Value

`Signal` holds its samples, their type and the context it belongs to. The type is an
[`ArrayType`](../api/ryft/struct.ArrayType.html), `f32[3]` for three samples, and the scalar energy has type `f32[]`.
Reusing `ArrayType` lets the backend reuse Ryft's operations together with their type rules. If you introduce a new
type, Rust's orphan rule prevents you from implementing Ryft's `Operation` trait directly for
`MulOperation<YourType>`, since Ryft owns both the trait and `MulOperation`. You can define a local operation for the
new type.

Among other traits, [`Value`](../api/ryft/trait.Value.html) requires `Typed`, `Display` for diagnostics, and
`Parameter`, which marks `Signal` as something a parameterized structure can hold. Two associated types in the
`Value` implementation tell Ryft how to use a signal.

- `Dispatch = ValueDomainDispatch` says that `Signal` does not implement capabilities such as `Mul` and `Reduce`
  itself. Ryft implements them for it, and each one binds an operation in the value's context. The built-in `Array`
  makes the other choice, `ValueDirectDispatch`, and implements each capability as a direct computation.
- `Domain = SignalContext` names that context, and `domain` returns the context that created the signal.

### The Operation Family

An _operation family_ is an enum with one variant per operation that the backend accepts. `#[derive(Operation)]`
makes the enum behave like whichever operation it holds, so `SignalOperation` reports the name and the type rules of
`MulOperation` or `ReduceOperation`. The derive also generates a `From` conversion for each variant.

The variants let `SignalContext` accept the operations that the `Mul` and `Reduce` capabilities bind. Multiplication
has another requirement. Before binding `MulOperation`, `Mul` checks whether its inputs vary over the same manual axes
of a device mesh. Inside [`shard_map`](../sharding/manual-parallelism-with-shard-map.md) it can request a
`ParallelVaryOperation` to align them. For an input without a mesh it can first request a `BroadcastOperation` to give
that input a replicated sharding.

The `NamedAxes` implementation binds no mesh or batch axes, and `Signal` never varies over a mesh axis. The two
`OperationProvider` implementations satisfy the trait bounds that `Mul` requires even though neither request arises in
`energy`. Each returns an explicit error if called. With these implementations in place, `Signal` meets the
`Mul + Reduce` bounds of `energy`.

### The Context

A _context_ decides what applying an operation means. `SignalContext` implements
[`Domain`](../api/ryft/trait.Domain.html), which names the value, constant and operation types of the backend, and
[`Context`](../api/ryft/trait.Context.html), which adds the behavior. The example uses four parts of that contract.

- `bind` applies one operation to its inputs. It is the only place where the backend computes anything.
- `lift` turns a constant stored in a program into a value. A signal is its own constant, so `lift` returns it.
- `is_eager` returns `true`, because `bind` computes results immediately.
- `provenance` and the two `invoke_with_provenance_*` functions label instructions that a context records in a
  program. This context records none, so they do nothing.

Follow the samples $(-2, 0, 3)$ through `energy(samples)`. `samples.mul(&samples)` reaches `bind` with a
`MulOperation` and two inputs of type `f32[3]`. `infer_output_types` applies the type rule of multiplication, which
accepts the inputs and returns `f32[3]`, and the match computes $(4, 0, 9)$. `sum(&[0])` reaches `bind` with a
`ReduceOperation` over axis 0, the type rule returns `f32[]`, and the match computes 13. Each successful bind
increments the shared count, which is why the program prints 2.

### Checking a Backend Against Its Type Rules

Now sum the original samples over no axes. No dimension disappears, so the type rule returns `f32[3]` and the backend
must preserve all three samples. A backend that always sums the whole vector would store just `[1.0]` under that type.
Type inference checks the inputs and predicts the output type. Only the backend knows how many samples it actually
stored.

Calling `samples.sum(&[])` would return the input without reaching the backend. The program therefore passes a
`ReduceOperation` directly to `context.bind`. The count reaches 3. The assertions compare the output type with the input
type, the inferred element count with the stored length and the samples with the original values.

The last two checks show the difference between a valid operation and one the backend implements. Multiplying the
signal by its scalar energy would broadcast the scalar over the three samples. Ryft can infer the output type, but
`bind` only multiplies inputs with identical types. Likewise, `samples.max(&[0])` compiles because the family accepts
`ReduceOperation`, but `bind` implements only sums. Both calls return `ProgramError::UnsupportedOperation` and the count
stays at 3.

## Replaying a Program

The derived operation family also lets Ryft record a function as a program over signals. Keep everything above
`main` and replace `main` with this excerpt.

```rust
{{#include ../../examples/backend/replay.rs:main}}
```

Compare the count immediately after tracing with the count after replay on the second signal.

```text
{{#include ../../examples/backend/replay_output.txt}}
```

[`trace`](../api/ryft/fn.trace.html) calls `energy` with symbolic values. The tracing context records each operation in
a _program_, so the count in `SignalContext` stays at 0. The program holds the multiplication and the sum, with the
types that their type rules computed. `interpret_in_context` replays that program through `SignalContext`, binding each
instruction in turn. The count reaches 2, and the energy of $(1, 2, 2)$ is 9, the same as on `Array`.

## A Missing Capability

The backend has no hyperbolic tangent. Keep everything above `main` again and replace `main` with this excerpt.
`squashed_energy` moves the samples into the range from −1 to 1 before computing the energy.

```rust
{{#include ../../examples/backend/missing.rs:main}}
```

The program no longer compiles. The compiler reports one error, `E0277`, which says that the trait bound
`SignalOperation: From<TanhOperation<ArrayType>>` is not satisfied. Its notes add that this bound is required for
`Signal` to implement `ryft::Tanh<ArrayType>`, and that `squashed_energy` requires `Tanh`. Ryft implements `Tanh` for
`Signal` only when its operation family accepts `TanhOperation`. Import `ryft::TanhOperation`, add the variant
`Tanh(TanhOperation<ArrayType>)` to `SignalOperation` and add a match arm before the catch-all arm of `bind`. For
`SignalOperation::Tanh(_)`, use `inputs[0].samples.iter().map(|x| x.tanh()).collect()` as the arm's expression. The
squashed energy of $(-2, 0, 3)$ is `1.9194832`, which is $\tanh(-2)^2 + \tanh(0)^2 + \tanh(3)^2$.

The rejections in this chapter differ in when they happen. A capability whose operation the family lacks is
missing at compile time, so a generic function that needs it does not compile for the backend. An operation the
family accepts but `bind` does not implement for some inputs, such as a maximum, fails when it runs, with an error
the caller can handle.

## Limits of a Minimal Backend

This backend runs functions eagerly and replays programs. It does not differentiate them. Calling
`differentiate_at(samples).gradient(energy)` on a signal does not compile. The first errors say that
`SignalOperation` implements neither `DifferentiableOperation` nor `From<ZeroLikeOperation<ArrayType>>`. Adding
`#[ryft(dispatch(partial_evaluation, differentiation, transposition))]` and a `ZeroLikeOperation` variant to the family
is not enough either, because the rules that differentiation applies bind further operations. The compiler then asks
for `From<TransposeOperation>` and `From<ReshardOperation>`. A backend that supports a transform must accept every
operation that the rules of that transform bind.
[Customizing Operation Transforms](../operations/customizing-operation-transforms.md) covers those rules.

## Further Examples

- The [reference backend](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/src/arrays/arrays.rs)
  implements `Value` for `Array` with direct capability implementations. Its operation family
  [`ArrayOperation`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/src/arrays/operations.rs)
  lists every operation the reference backend accepts and the transforms it dispatches.
- The [XLA session](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/sessions/mod.rs) is a context
  in a separate crate, like `SignalContext`. For an operation that needs a device, its `bind` builds a program with
  that single operation, compiles it through the session's cache and runs it.
- The API reference for [`Context`](../api/ryft/trait.Context.html), [`Value`](../api/ryft/trait.Value.html) and
  [`#[derive(Operation)]`](../api/ryft/derive.Operation.html) states the contracts this chapter relies on.
