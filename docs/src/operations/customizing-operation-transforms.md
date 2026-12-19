# Customizing Operation Transforms

[Adding a New Operation](adding-a-new-operation.md) defined `hypotenuse`, which computes $h=\sqrt{a^2+b^2}$ without
overflowing, and ended with a forward mode call that did not compile because `hypotenuse` had no rule for it. This page
adds four rules to the same operation, one for each transform that a family can select: forward mode differentiation,
transposition, partial evaluation and batching. It checks every transformed result against `composed_hypotenuse`, the
composition of built-in operations from that page, including a derivative with a structural zero. It assumes that you
have read that page, [Differentiation](../differentiation/differentiation.md) and [Batching](../batching/batching.md).

## Example

The program has the dependency entries of [Adding a New Operation](adding-a-new-operation.md) and reuses its
`HypotenuseOperation` and `composed_hypotenuse` unchanged. It begins with these imports:

```rust
{{#include ../../examples/custom_operations/rules.rs:imports}}
{{#include ../../examples/custom_operations/hypotenuse.rs:imports}}
{{#include ../../examples/custom_operations/transforms.rs:imports}}
```

Its family selects all four transforms and contains the built-in operations that the rules of its members record:

```rust
{{#include ../../examples/custom_operations/rules.rs:family}}
```

The four rules follow in the sections below. `main` runs each transform on `hypotenuse` and on the composition, and
compares the two with `assert_close`:

```rust
{{#include ../../examples/custom_operations/transforms.rs:close}}
```

```rust
{{#include ../../examples/custom_operations/transforms.rs:main}}
```

The program prints:

```text
{{#include ../../examples/custom_operations/transforms_output.txt}}
```

Every assertion passes, so each transformed `hypotenuse` agrees with the transformed composition up to rounding.

## How the Rules Work

### The Family Lists What the Rules Record

`#[ryft(dispatch(partial_evaluation, batching, differentiation, transposition))]` makes `ExtendedOperation` forward each
transform to the operation of its active variant. Each member must therefore have each rule, and the rules of the
built-in members record further operations. The forward mode rule of a reduction needs division and comparison, for
example, and the transposition of a broadcast is a sum reduction. The family has to contain each operation that some
rule records, and the compiler names a missing one as a missing conversion, such as ``the trait bound
`ExtendedOperation<ryft::Array>: From<ConcatenateOperation<ArrayType>>` is not satisfied``. The variants of this family
were found by adding what those messages named until the program compiled.

Copy the family as it stands and add your operation as the last variant. Each of the 23 built-in variants was confirmed
necessary: removing any one of them makes the program fail to compile. The notes of each such error name a rule that
needs the variant, and the variants fall into these groups:

| Variants | Needed by |
|---|---|
| `Add`, `Mul`, `Div` | the forward mode rule of `hypotenuse`, and the rules of reductions and products |
| `Broadcast`, `Transpose` | the batching rule of `hypotenuse` and batching in general |
| `Constant`, `Zero`, `ZeroLike` | the constants, zero residuals and zero cotangents that the rules create |
| `Reduce`, `Reshape`, `ConvertElementType`, `Reshard` | the transposition of `broadcast` |
| `Compare`, `Exp`, `Sub`, `Concatenate` | the forward mode rule of reductions |
| `Slice`, `Pad`, `UpdateSlice`, `Select`, `One` | the transpositions of `slice` and `pad` |
| `Neg` | the transposition of `sub` and the forward mode rule of `div` |
| `BroadcastLike` | the rules of `convert_element_type`, which align the shapes of derivatives |

The composition needs no `Sqrt` variant, because the program evaluates it on reference arrays in Ryft's own family.

Two collectives are requested only for manual mesh axes. The capabilities of binary operations request `parallel_vary`
to align the variation of their inputs, and the transposition of a broadcast requests `parallel_reduce` to sum
cotangents across devices. The family has no manual mesh axes, so it implements
[`OperationProvider`](../api/ryft/trait.OperationProvider.html) for both requests with an error instead of holding them.
Reverse mode also asks the family which inputs are references through
[`ReferenceAccessOperation`](../api/ryft/trait.ReferenceAccessOperation.html), and this family has none.

### Forward Mode

Forward mode computes the derivative of a function along one direction of its inputs, called the _tangent_. For
$h=\sqrt{a^2+b^2}$ and input tangents $\dot{a}$ and $\dot{b}$, the output tangent is

$$ \dot{h} = \frac{a \dot{a} + b \dot{b}}{h}. $$

[`DifferentiableOperation`](../api/ryft/trait.DifferentiableOperation.html) carries this rule:

```rust
{{#include ../../examples/custom_operations/rules.rs:jvp}}
```

Each input is a [`DifferentiationDual`](../api/ryft/struct.DifferentiationDual.html), a primal value with its tangent.
The rule computes the output by binding `hypotenuse` itself in the context of the primal values. It then computes the
tangent with the `Mul`, `Add` and `Div` capabilities, which is why the family contains those operations.
[`primal_to_tangent`](../api/ryft/struct.DifferentiationContext.html#method.primal_to_tangent) brings a primal value
into the context where the tangent is computed. For the direction $(1,1)$ the program prints $(a+b)/h$, 1.4 and
1.3076923, the values of the composition.

### Structural Zeros

A tangent that is known to be zero is a _structural zero_, `MaybeZero::Zero`, which holds only the type of the tangent.
[Custom Derivatives](../differentiation/custom-derivatives.md#structural-zeros) explains where they come from.
[`MaybeZero`](../api/ryft/enum.MaybeZero.html) lets a rule skip the work that a zero would make. When the program
differentiates with respect to `left` only and passes `right` as a capture, the tangent of `right` is a structural zero.
The rule skips it, so the tangent is $a\dot{a}/h$ without a multiplication by zero, and the program prints $3/5=0.6$ and
$5/13\approx0.3846$. When every input tangent is a structural zero, the rule computes nothing and returns a structural
zero of the output type, which it gets from
[`DifferentiableType::tangent`](../api/ryft/trait.DifferentiableType.html#tymethod.tangent).

### Reverse Mode and Transposition

Reverse mode computes the forward mode rule as a program, keeps its linear part and _transposes_ it, which runs it
backward from output cotangents to input cotangents. The linear part of the `hypotenuse` rule multiplies the tangents by
$a$ and $b$, adds them and divides by $h$, and those built-in operations have transposition rules. `hypotenuse` itself
is not linear, so it never appears in that part, and reverse mode never asks it for a transposition rule. The program
prints the gradients $a/h$ and $b/h$, which equal those of the composition.

The family still needs a [`TransposableOperation`](../api/ryft/trait.TransposableOperation.html) implementation from
each member, because it selects transposition. The rule of `hypotenuse` rejects the request:

```rust
{{#include ../../examples/custom_operations/rules.rs:transpose}}
```

[`Program::transpose`](../api/ryft/struct.Program.html#method.transpose) on a program that applies `hypotenuse` directly
returns this error, and the program prints `` error: `hypotenuse` is not linear in any input ``.

### Partial Evaluation

_Partial evaluation_ computes the part of a program whose inputs are known and keeps the rest as a residual program.
Differentiation needs it as well, because a differentiation context accepts only a family with partial evaluation rules.
[`PartiallyEvaluatableOperation`](../api/ryft/trait.PartiallyEvaluatableOperation.html) has a default that computes the
operation when all its inputs are known and keeps it in the residual program otherwise, and that default is right for
`hypotenuse`:

```rust
{{#include ../../examples/custom_operations/rules.rs:partial_evaluation}}
```

The program traces the length of a vector with three components and calls
[`Program::partially_evaluate`](../api/ryft/struct.Program.html#method.partially_evaluate) with the first two components
known as [`PartialValue::Known`](../api/ryft/enum.PartialValue.html) and the third unknown. The first `hypotenuse` is
computed at once, and the residual program in the output keeps only the second. In that program, `%0` is the unknown
third component and `%1` is the known length of the first two, $[5,13]$. Interpreting the evaluation with the depths
$[84,0]$ gives $\sqrt{5^2+84^2}\approx84.1487$ and 13, as the composition does.

### Batching

A batched input carries a _batch axis_, the axis whose index selects a batch item. Every input of a batching rule is an
[`ArrayBatch`](../api/ryft/struct.ArrayBatch.html), a value with its batch axis or a value that is replicated across
every batch item. [`BatchableOperation`](../api/ryft/trait.BatchableOperation.html) carries the rule:

```rust
{{#include ../../examples/custom_operations/rules.rs:batching}}
```

`hypotenuse` is elementwise, so it computes every batch item at once when its inputs agree on the batch axis. When no
input has a batch axis, the rule computes the output once and marks it replicated. Otherwise it takes the axis of the
first batched input, and `match_axis` moves the batch axis of each input to that position and broadcasts a replicated
input to the batch size, which is why the rule needs the `Broadcast` and `Transpose` capabilities. The program batches
the rows of $[[3,5],[6,10]]$ against the shared `right` $[4,12]$ and prints 5, 13, $\sqrt{52}\approx7.2111$ and
$\sqrt{244}\approx15.6205$, the values of the batched composition. `rows.domain()` is the eager context of the reference
arrays, which batches the composition for that comparison.

## Further Examples

- [Adding a New Operation](adding-a-new-operation.md) defines `hypotenuse`, its type rule and its interpretation, and
  shows the error that a missing rule produces.
- [Custom Derivatives](../differentiation/custom-derivatives.md) attaches rules to a composition instead of a new
  operation, which needs no operation family.
- [Batching Rules and Limits](../batching/batching-rules-and-limits.md) describes how the built-in batching rules treat
  batch axes.
- The API documentation of [`DifferentiableOperation`](../api/ryft/trait.DifferentiableOperation.html),
  [`TransposableOperation`](../api/ryft/trait.TransposableOperation.html),
  [`PartiallyEvaluatableOperation`](../api/ryft/trait.PartiallyEvaluatableOperation.html) and
  [`BatchableOperation`](../api/ryft/trait.BatchableOperation.html) states the contract of each rule.
