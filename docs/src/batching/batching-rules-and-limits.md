# Batching Rules and Limits

Every operation that can appear inside [`batch`](../api/ryft/fn.batch.html) has a _batching rule_, which decides how the
operation acts on a whole batch and where the batch axis of its result lies. For most operations the rule is not
visible, because the batched function computes the same values as a loop over the batch items. Control flow is
different. A branch or a loop that depends on the data can take a different path for each batch item, and the rule has
to decide what runs.

This chapter batches a function whose condition and loop take different paths for different batch items and checks it
against ordinary Rust. It then compares three ways to choose the output axes of a batched program and explains how to
fix an unsupported effect and an invalid axis. It assumes that you have read [Batching](batching.md) and [Control
Flow](../operations/control-flow.md), which introduces `condition` and `r#while`.

## Example

The function takes the absolute value of each input, then halves it until it is at most 1 and counts the halvings. Pick
the backend you want to run. Each choice has its own dependency entries and a complete program for `src/main.rs`.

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

Run `cargo run` and compare the step counts for the four values. The last line of standard output is an expected error.
Look for `condition` and the restriction on branches with effects.

```text
{{#include ../../examples/batching/control_flow_output.txt}}
```

The value −6 becomes 6 and then halves three times to 0.75. The value 0.5 needs no halving, and 20 needs five. The
program compares each batch item with `expected`, which computes the same result with `f32` arithmetic in a Rust loop.
Each halving here is exact in `F32`, so the comparison needs no tolerance. The third call to `batch` prints all four
absolute values to standard error. [Rejected Effects](#rejected-effects) explains why that call succeeds.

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

[`Program::batched`](../api/ryft/struct.Program.html#method.batched) batches a recorded program without calling the Rust
function again. Its [`ProgramBatchingOutputAxesPolicy`](../api/ryft/enum.ProgramBatchingOutputAxesPolicy.html) controls
which outputs must have a batch axis and where it goes.

The following program traces a loop that doubles a value as many times as a counter says. It batches the program over
three values that share one counter and runs it with each policy. It uses the reference backend and the same
dependencies as the [reference example](#reference).

```toml
{{#include ../../generated/batching-output-axes-policy.toml}}
```

```rust
{{#include ../../examples/batching/policy.rs:imports}}

{{#include ../../examples/batching/policy.rs:main}}
```

Check which policies give the counter a batch axis. The first line under each policy shows the counter and the second
shows the values after two doublings.

```text
{{#include ../../examples/batching/policy_output.txt}}
```

`into_flat_program` turns the tuple input and output of the traced program into flat lists, the form that `batched`
accepts. `batched` then takes the number of batch items, three, the sharding of the new batch axis, which is
`ShardingDimension::Replicated` because the axis is not split across devices, a batch axis for each input and the
policy. `into_parts` separates the batched program from the output axes that it reports.

The loop condition reads only the counter, which is replicated, so the batched program keeps one loop that runs twice
for all three values. The values `[4, 8, 12]` are mapped under every policy. The counter shows where the policies
differ.

- `Natural` keeps the axes produced by the batching rules. The final counter stays a rank-0 `f32[]` holding 0.
- `AlignAllTo(Axis(0))` moves each mapped axis to the front and broadcasts replicated outputs. The counter becomes a
  vector of type `f32[3]` holding `[0, 0, 0]`.
- `AlignEachTo` takes one entry per output. A mapped entry forces the requested axis. A replicated entry keeps the
  natural axis, so asking for two replicated entries leaves the counter replicated and the three values mapped.

Use `Natural` when the next operation can accept the axes the rules produce. This avoids broadcasting the counter. A
rule can produce a mapped output even if every batch item has the same value. For example, a
[`Composite`](../api/ryft/struct.Composite.html) with no batching rule or declared output axes maps every output at axis
0, even a constant.

Use `AlignAllTo` when the next operation needs one common axis and `AlignEachTo` when only some outputs need a
particular axis. The value-level `batch` function treats a replicated output request more strictly. It [rejects a mapped
result](batching.md#replicating-the-weights) even when all its values are equal.

The value type determines how a batch is represented, including whether its size is a fixed number or a dimension value
inside a program. [`BatchableType::Policy`](../api/ryft/trait.BatchableType.html#associatedtype.Policy) names that
policy. Arrays use [`ArrayBatchingPolicy`](../api/ryft/struct.ArrayBatchingPolicy.html) and array IR values use
[`ArrayIrBatchingPolicy`](../api/ryft/struct.ArrayIrBatchingPolicy.html). Neither `batch` nor `Program::batched` takes
that policy as an argument. Each rule expects batches in the form its value type specifies.

## Rejected Effects

The second call to `batch` tries to print the negated value in the branch for negative inputs. Printing is an _effect_
because it is observable outside the values the operation returns. Under a mapped predicate both branches run on every
batch item, so the print would fire even for positive inputs. Ryft rejects the condition with
`BatchingError::UnsupportedOperation`. The example uses `expect_err` to check for a failure and prints the diagnostic.

The third call moves `absolute.print("absolute")` after the condition, where the branch has already selected each
result. The print sees the whole batch at once and writes `absolute: [6.0, 0.5, 3.0, 20.0]` to standard error. The call
now uses `?` to propagate any unexpected failure and checks that printing returned the values unchanged.

## Rejected Axes

In the [first example](#example), change the input axis of the first call to `batch` from `BatchAxis::new(0)` to
`BatchAxis::new(1)`. Leave the output axis unchanged. The program fails with `BatchingError::BatchAxisOutOfBounds`. Look
for `Axis(1)` and the input type, a vector of four `F32` values.

A vector has only axis 0. Change the input axis back to `BatchAxis::new(0)`, or try `BatchAxis::new(-1)` to address the
last axis. Both give the original step counts.

A rank-0 input has no axis to map. Use `BatchAxis::replicated()` to share a scalar across the batch. If every input is
replicated, Ryft cannot infer the batch size. Supply the size in the last argument to `batch` or the call fails with
`BatchingError::EmptyBatch`.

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
