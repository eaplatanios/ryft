# Customizing Operation Transforms

[Adding a New Operation](adding-a-new-operation.md) used Rust's `hypot` to compute $h=\sqrt{a^2+b^2}$ even when squaring
$a$ would overflow. Asking Ryft for the directional derivative of that operation failed at compile time. To fix it, tell
Ryft how to differentiate `hypotenuse` and how to evaluate it when only some inputs are known.

The example also adds transposition and batching rules. It compares the results with `composed_hypotenuse`, the
composition of built-in operations from the previous chapter, on inputs where that composition is accurate. This chapter
assumes you have read that chapter, [Differentiation](../differentiation/differentiation.md) and
[Batching](../batching/batching.md).

## Example

Start with the complete program or follow the excerpts below. The program reuses `HypotenuseOperation`, its
implementations and the two functions `hypotenuse` and `composed_hypotenuse` from [Adding a New
Operation](adding-a-new-operation.md).

<details>
<summary>Complete Reference Program with All Four Rules</summary>

```toml
{{#include ../../generated/operations-hypotenuse-rules.toml}}
```

```rust
{{#include ../../examples/custom_operations/rules.rs:imports}}
{{#include ../../examples/custom_operations/hypotenuse.rs:imports}}
{{#include ../../examples/custom_operations/transforms.rs:imports}}

{{#include ../../examples/custom_operations/hypotenuse.rs:operation}}

{{#include ../../examples/custom_operations/composition.rs:composed}}

{{#include ../../examples/custom_operations/rules.rs:family}}

{{#include ../../examples/custom_operations/rules.rs:jvp}}

{{#include ../../examples/custom_operations/rules.rs:transpose}}

{{#include ../../examples/custom_operations/rules.rs:partial_evaluation}}

{{#include ../../examples/custom_operations/rules.rs:batching}}

{{#include ../../examples/custom_operations/transforms.rs:close}}

{{#include ../../examples/custom_operations/transforms.rs:main}}
```

</details>

The new family and its rules need these imports.

```rust
{{#include ../../examples/custom_operations/rules.rs:imports}}
{{#include ../../examples/custom_operations/hypotenuse.rs:imports}}
{{#include ../../examples/custom_operations/transforms.rs:imports}}
```

The family selects all four transforms and contains the built-in operations that the rules of its members record.

```rust
{{#include ../../examples/custom_operations/rules.rs:family}}
```

The four rules appear under [How the Rules Work](#how-the-rules-work). The `main` function compares each transformed
result with the corresponding result for the composition. The helper `assert_close` checks the shapes and compares each
pair of elements up to rounding.

```rust
{{#include ../../examples/custom_operations/transforms.rs:close}}
```

```rust
{{#include ../../examples/custom_operations/transforms.rs:main}}
```

The first three lines show the derivatives. Why does reverse mode succeed when transposing `hypotenuse` directly gives
an error on the next line? Look for the operations that act on the tangents in the [forward mode rule](#forward-mode).

```text
{{#include ../../examples/custom_operations/transforms_output.txt}}
```

## How the Rules Work

### The Family Lists What the Rules Record

`#[ryft(dispatch(partial_evaluation, batching, differentiation, transposition))]` makes `ExtendedOperation` forward each
transform to the operation of its active variant. Each member must therefore have each rule, and the rules of the
built-in members record further operations. The forward mode rule of a reduction needs division and comparison, for
example, and the transposition of a broadcast is a sum reduction. The family has to contain each operation that some
rule records, and the compiler names a missing one as a missing conversion, such as
``the trait bound `ExtendedOperation<ryft::Array>: From<ConcatenateOperation<ArrayType>>` is not satisfied``. The
variants of this family were found by adding what those messages named until the program compiled.

When adapting this example, start with the same built-in variants and replace the final variant with your operation.
This program needs all 23 built-in variants. Removing any one of them makes the program fail to compile. The notes in
the compiler error name a rule that needs the missing variant.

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

Forward mode computes the derivative of a function along a direction given by the input _tangents_. For
$h=\sqrt{a^2+b^2}$ with $h>0$ and input tangents $\dot{a}$ and $\dot{b}$, the output tangent is

$$ \dot{h} = \frac{a \dot{a} + b \dot{b}}{h}. $$

At $(0,0)$ there is no derivative. For example, varying $a$ alone gives $|a|$, whose left and right slopes at zero
differ. With ordinary tangent values the rule below divides zero by zero there and produces NaN.

[`DifferentiableOperation`](../api/ryft/trait.DifferentiableOperation.html) implements the formula for non-zero lengths.

```rust
{{#include ../../examples/custom_operations/rules.rs:jvp}}
```

Each input is a [`DifferentiationDual`](../api/ryft/struct.DifferentiationDual.html), a primal value with its tangent.
The rule computes the output by binding `hypotenuse` itself in the context of the primal values. It then computes the
tangent with the `Mul`, `Add` and `Div` capabilities, which is why the family contains those operations.
[`primal_to_tangent`](../api/ryft/struct.DifferentiationContext.html#method.primal_to_tangent) brings a primal value
into the context where the tangent is computed. For the direction $(1,1)$ the program prints $(a+b)/h$, 1.4 and
1.3076923, the values of the composition.

A finite primal does not guarantee a finite tangent. Suppose $a=b=\dot{a}=\dot{b}=10^{20}$ in `F32`. Both the length and
the exact tangent are about $1.414\times10^{20}$, but each product in the numerator is $10^{40}$ and overflows. For
inputs of this scale, compute $(a/h)\dot{a}+(b/h)\dot{b}$ to keep those intermediate values in range.

### Structural Zeros

A tangent known to be zero is a _structural zero_, `MaybeZero::Zero`, which holds only the type of the tangent. [Custom
Derivatives](../differentiation/custom-derivatives.md#structural-zeros) explains where these zeros come from.

When the program differentiates with respect to `left` alone, it passes `right` as a capture. The tangent of `right` is
a structural zero. Matching on [`MaybeZero`](../api/ryft/enum.MaybeZero.html) lets the rule skip the product $b\dot{b}$
and the addition. The remaining term $a\dot{a}/h$ gives $3/5=0.6$ and $5/13\approx0.3846$.

Even when both tangents are structural zeros, Ryft still computes the primal length. The rule needs no tangent
arithmetic in that case. It returns a structural zero whose type comes from
[`DifferentiableType::tangent`](../api/ryft/trait.DifferentiableType.html#tymethod.tangent) on the primal output type.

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

When no input has a batch axis, the rule computes the output once and marks it replicated. Otherwise it chooses the axis
of the first mapped input.
[`ArrayBatch::common_batch_size`](../api/ryft/struct.ArrayBatch.html#method.common_batch_size) checks that the mapped
inputs have the same number of items. This rule requires that number to be known statically.

`match_axis` moves each mapped axis to the chosen position and broadcasts a replicated input to the batch size. These
two cases explain the `Transpose` and `Broadcast` bounds. Here the rule pairs each row of $[[3,5],[6,10]]$ with the
shared `right` $[4,12]$. The result contains 5, 13, $\sqrt{52}\approx7.2111$ and $\sqrt{244}\approx15.6205$. The program
checks those lengths by batching the composition in `rows.domain()`, the eager context of the reference arrays.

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
