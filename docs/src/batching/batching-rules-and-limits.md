# Batching Rules and Limits

Every operation that can appear inside [`batch`](../api/ryft/fn.batch.html) has a _batching rule_, which decides how the
operation acts on a whole batch and where the batch axis of its result lies. For most operations the rule is not
visible, because the batched function computes the same values as a loop over the batch items. Control flow is
different. A branch or a loop that depends on the data can take a different path for each batch item, and the rule has
to decide what runs.

This chapter batches a function whose condition and loop decide differently for each batch item and checks it against
ordinary Rust. It then batches a recorded program with two output axes policies, and reproduces an effect and an axis
that `batch` rejects. It assumes that you have read [Batching](batching.md) and
[Control Flow](../operations/control-flow.md), which introduces `condition` and `r#while`.

## Example

The function makes each value positive with a condition, then halves it until it is at most 1 and counts the halvings.
Pick the backend you want to run. Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`, and `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/batching-control-flow.toml}}
```

```rust
{{#include ../../examples/batching/control_flow.rs:imports}}

{{#include ../../examples/batching/control_flow.rs:expected}}

{{#include ../../examples/batching/control_flow.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/batching-control-flow-xla.toml}}
```

The program creates a session, which connects it to the devices that XLA can run on, copies the values to a device and
copies the results back before reading them. The batched function is unchanged.

```rust
{{#include ../../examples/batching/control_flow_xla.rs:imports}}
{{#include ../../examples/batching/control_flow.rs:imports}}

{{#include ../../examples/batching/control_flow.rs:expected}}

{{#include ../../examples/batching/control_flow_xla.rs:main}}
```

</div>

### What You Should See

`cargo run` prints the same lines on both backends.

```text
{{#include ../../examples/batching/control_flow_output.txt}}
```

The value −6 becomes 6 and then halves three times to 0.75. The value 0.5 needs no halving, and 20 needs five. The
program compares each batch item with `expected`, which computes the same result with `f32` arithmetic in a Rust loop.
Multiplying by 0.5 is exact in `F32`, so the comparison needs no tolerance. The last line is the error of the second
call to `batch`, which [Rejected Effects](#rejected-effects) explains.

## How Control Flow Is Batched

### A Condition with a Predicate per Batch Item

`value.less_than(&value.zero_like()?)?` gives one Boolean per batch item, true only for −6. The batching rule of
[`condition`](../api/ryft/trait.Condition.html#tymethod.condition) depends on the batch axis of its predicate:

| Predicate | What the batched condition does |
|---|---|
| Replicated, the same for every batch item | One condition runs the selected branch on the whole batch. |
| Mapped, one Boolean per batch item | Both branches run on the whole batch, and each item keeps its own result. |

Here the predicate is mapped, so both branches run on all four values, and only −6 takes the negated result. A branch
that is expensive, or that fails on inputs it was not written for, therefore runs on every batch item as well.

### A Loop with a Predicate per Batch Item

The loop condition `value > 1` is also mapped. A batched [`r#while`](../api/ryft/fn.while.html) runs while the predicate
of any batch item holds, and an item whose predicate is false keeps its state. The loop therefore runs five iterations,
the number that 20 needs, and the other items stop changing as soon as they reach a value of at most 1. Their step
counts, 3, 0 and 2, show that their state was not updated after that.

A loop whose predicate reads only replicated values stays one ordinary loop, which every batch item leaves together. The
next section batches such a loop.

## Changing the Output Axes Policy

`batch` takes the output axes from its caller. A recorded program can also be batched directly, without calling the Rust
function again, by [`Program::batched`](../api/ryft/struct.Program.html#method.batched). It takes a
[`ProgramBatchingOutputAxesPolicy`](../api/ryft/enum.ProgramBatchingOutputAxesPolicy.html) instead of output axes.
`Natural` keeps the axis that the batching rules produce, so an output that does not depend on any mapped input stays
replicated. `AlignAllTo` moves every output to one axis and broadcasts replicated outputs. `AlignEachTo` asks for an
axis per output.

The following program traces a loop that doubles a value as many times as a counter says. It batches the program over
three values that share one counter, once with each policy, and runs both batched programs. It uses the reference
backend and the same dependency entries as the [reference example](#reference):

```toml
{{#include ../../generated/batching-output-axes-policy.toml}}
```

```rust
{{#include ../../examples/batching/policy.rs:imports}}

{{#include ../../examples/batching/policy.rs:main}}
```

```text
{{#include ../../examples/batching/policy_output.txt}}
```

`into_flat_program` turns the tuple input and output of the traced program into flat lists, the form that `batched`
accepts. `batched` then takes the number of batch items, three, the sharding of the new batch axis, which is
`ShardingDimension::Replicated` because the axis is not split across devices, a batch axis for each input and the
policy. `into_parts` separates the batched program from the output axes that it reports.

The loop condition reads only the counter, which is replicated, so the batched program keeps one loop that runs twice
for all three values. Under `Natural` the final counter stays replicated, a rank-0 `f32[]` that holds 0. Under
`AlignAllTo(Axis(0))` it becomes `f32[3]`, the same 0 for each batch item. The doubled values are `[4, 8, 12]` under
both policies, because they are mapped either way.

Choose `Natural` when the consumer of the batched program can handle replicated outputs, because it avoids a broadcast.
Choose an aligned policy when the consumer needs every output to have a batch axis in a known place. The value-level
`batch` function makes the same choice through its output axes.

The output axes policy is the only batching policy that a caller chooses. How a batch is represented, for example
whether its number of batch items is a fixed number or a dimension value inside a program, is decided by the batching
policy of the value type, which [`BatchableType::Policy`](../api/ryft/trait.BatchableType.html#associatedtype.Policy)
names. Arrays use [`ArrayBatchingPolicy`](../api/ryft/struct.ArrayBatchingPolicy.html) and array IR values use
[`ArrayIrBatchingPolicy`](../api/ryft/struct.ArrayIrBatchingPolicy.html). Neither `batch` nor `Program::batched` takes
that policy as an argument, because it fixes the form of the batches that the batching rule of every operation receives,
so a value can only be batched the way the rules for its type are written.

## Rejected Effects

The second call to `batch` in the example prints the value in the branch that negates it. An _effect_ is an operation
whose result is observable outside the values it returns, such as printing. Under a mapped predicate both branches run
on every batch item, so the print would fire for items that did not take that branch. Ryft rejects the condition
instead, and `batch` returns `BatchingError::UnsupportedOperation` with the message on the last line of the output.

To print each value, print it after the condition, where it no longer depends on the branch. Replacing the closure body
with the condition followed by `.print("absolute")` runs, and the print shows the whole batch at once:
`absolute: [6.0, 0.5, 3.0, 20.0]`.

## Rejected Axes

`batch` checks every batch axis against the rank of its input. Change the input axis of the first call from
`BatchAxis::new(0)` to `BatchAxis::new(1)`, and the program fails with `BatchingError::BatchAxisOutOfBounds`, which
names `Axis(1)` and the type of the values, a vector of four `F32` values. A vector has only axis 0. Use
`BatchAxis::new(-1)` to address the last axis of an input whatever its rank.

`batch` also rejects inputs whose mapped leaves disagree on the number of batch items, as the
[Quickstart](../getting-started/quickstart.md) shows, and a replicated output that the function computes as mapped, as
[Batching](batching.md#replicating-the-weights) shows. The rustdoc of [`batch`](../api/ryft/fn.batch.html) and of
[`BatchingError`](../api/ryft/enum.BatchingError.html) lists the remaining cases. Every batch item must have the same
shape, for example, so a function whose output extent depends on the data of a batch item cannot be batched.

## Further Examples

- [Control Flow](../operations/control-flow.md) differentiates the same constructs and compares `condition` with
  `select` and `scan`.
- [Customizing Operation Transforms](../operations/customizing-operation-transforms.md) writes the batching rule of a
  new operation.
- The API reference for [`ProgramBatchingOutputAxesPolicy`](../api/ryft/enum.ProgramBatchingOutputAxesPolicy.html)
  defines each policy, and [`WhileOptions`](../api/ryft/struct.WhileOptions.html) the options of a loop.
