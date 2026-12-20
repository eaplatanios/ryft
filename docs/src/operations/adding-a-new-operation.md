# Adding a New Operation

What would it take to compute $h=\sqrt{a^2+b^2}$ when $h$ fits in an `F32` but $a^2$ does not? Start with a composition
of built-in operations, then define a new operation called `hypotenuse` that can call Rust's `hypot` directly. Check its
type rule, run it eagerly and replay a program that calls it twice. The last example shows what happens when you try to
differentiate it.

This chapter assumes you have read [Built-In Operations](built-in-operations.md) and [Transforms and
Programs](../concepts/transforms-and-programs.md). [Customizing Operation
Transforms](customizing-operation-transforms.md) adds transform rules to the same operation.

## Start from a Composition

`composed_hypotenuse` computes the length of the hypotenuse of a right triangle with sides $a$ and $b$. It multiplies,
adds and takes a square root with the capabilities `Mul`, `Add` and `Sqrt`. Ryft already has rules for tracing,
differentiating and batching these operations. The program evaluates the composition on three triangles and
differentiates it in forward mode on the first two. The only dependency is `ryft`, and `default-features = false` runs
the example without XLA.

```toml
{{#include ../../generated/operations-hypotenuse-composition.toml}}
```

```rust
{{#include ../../examples/custom_operations/composition.rs:imports}}

{{#include ../../examples/custom_operations/composition.rs:composed}}

{{#include ../../examples/custom_operations/composition.rs:main}}
```

Compare the third element of `composed` with the length that Rust computes for the same triangle.

```text
{{#include ../../examples/custom_operations/composition_output.txt}}
```

The composition is exact for the first two triangles, $(3,4,5)$ and $(5,12,13)$. It overflows on the third, because
$a^2=10^{40}$ exceeds the largest `F32`, about $3.4\times10^{38}$, and the square root of infinity is infinity.
`f32::hypot` avoids the overflow of the intermediate squares and returns $\sqrt{2}\times10^{20}$. The tangent along the
direction $(1,1)$ is $(a+b)/h$, which is $7/5=1.4$ for the first triangle and $17/13\approx1.3077$ for the second.

Keep the composition whenever it is accurate and fast enough. If only its derivative needs to change, a _composite_ can
attach a custom derivative to the same calculation, as [Custom Derivatives](../differentiation/custom-derivatives.md)
shows. A new operation lets you change how Ryft computes the length itself. You will need to define how each backend and
transform you want to use handles the new operation.

## Example

The program below defines `hypotenuse` as a new operation and runs it on the same three triangles. It uses the same
dependency entries as the composition.

```rust
{{#include ../../examples/custom_operations/hypotenuse.rs:imports}}
{{#include ../../examples/custom_operations/primitive.rs:imports}}

{{#include ../../examples/custom_operations/hypotenuse.rs:operation}}

{{#include ../../examples/custom_operations/primitive.rs:family}}

{{#include ../../examples/custom_operations/primitive.rs:main}}
```

The program rejects two inputs with different shapes. On the valid inputs, check the third element of `eager` and count
the `hypotenuse` instructions in the trace.

```text
{{#include ../../examples/custom_operations/primitive_output.txt}}
```

The interpreter calls `f32::hypot`, so the third length is finite, $\sqrt{2}\times10^{20}$. The trace includes two calls
to the same operation.

## How a New Operation Works

### The Operation and Its Type Rule

An _operation_ describes one step of a program independently of its input values. `HypotenuseOperation` has no fields.
An operation with attributes, such as the axes of a reduction, stores them in fields. Its `Eq` and `Hash`
implementations account for the attributes, so programs can distinguish two reductions over different axes.

[`Operation`](../api/ryft/trait.Operation.html) has three required items. `Type` is the type that describes the inputs
and outputs, here `ArrayType`. The `name` function supplies the name that programs print.
[`infer_output_types`](../api/ryft/trait.Operation.html#tymethod.infer_output_types) receives one type per input and
returns one type per output or a [`TypeError`](../api/ryft/enum.TypeError.html) that names the problem.

The type rule for `hypotenuse` requires two identical array types with elements of type `F32` or `F64`. It returns the
same array type. Two `f32[3]` inputs give `output type = f32[3]`. Pairing `f32[3]` with `f32[2]` fails because the
shapes differ. Even `f32[1]` would fail here. If you want to broadcast a singleton dimension, use the [built-in
broadcasting functions](built-in-operations.md#broadcasting) before binding `hypotenuse`.

The other functions of `Operation` have defaults that suit an operation without effects or _regions_, the nested
programs that operations such as `condition` and `r#while` carry. Their documentation lists the contracts that an
operation with either must keep. The type rule receives the interfaces of the regions as its second argument, which
`hypotenuse` ignores.

### Interpretation

[`InterpretableOperation`](../api/ryft/trait.InterpretableOperation.html) gives the operation its meaning on concrete
values. [`interpret`](../api/ryft/trait.InterpretableOperation.html#tymethod.interpret) receives the input arrays and
returns the output arrays. The implementation here applies to every context whose values are host arrays. It calls the
type rule again, so that interpretation never reads the elements of inputs that the rule rejects, and then applies
`f32::hypot` or `f64::hypot` to each pair of elements. The driver argument lets an operation with regions interpret
them, and `hypotenuse` has none.

### The Operation Family

A _context_ decides what applying an operation means. An eager context computes it at once, and a tracing context
records it in a program. A context's _operation family_ is the type that represents all operations its programs can
contain. To extend the set of operations available on host arrays, this example defines a new family as an enum,
`ExtendedOperation`.

[`#[derive(Operation)]`](../api/ryft/derive.Operation.html) implements `Operation` and `InterpretableOperation` for the
enum by delegating to the operation of the active variant. It also implements `From` for each operation that a variant
holds. The `Constant` variant holds the array constants that programs record. `ExtendedContext` is the eager context of
this family.

A built-in operation such as [`AddOperation`](../api/ryft/struct.AddOperation.html) comes with a _capability_, here
[`Add`](../api/ryft/trait.Add.html), whose `add` function applies the operation in the context of its input.
`bind_hypotenuse` plays that role for `hypotenuse`. It calls [`bind`](../api/ryft/trait.Context.html#tymethod.bind) on
the context of `left`, whichever context that is, and its bound only requires that the family of that context converts
from `HypotenuseOperation`. The second argument of `bind` holds the regions of an operation, and `hypotenuse` passes
none.

### Eager Execution, Tracing and Replay

The program first binds `HypotenuseOperation` in `ExtendedContext` directly, which interprets it at once. It then traces
the length of a vector with three components, $\sqrt{a^2+b^2+c^2}$, as two calls to `bind_hypotenuse`.
[`TracingContext::trace`](../api/ryft/struct.TracingContext.html#method.trace) passes _tracers_, values that stand for
the inputs, to the closure. Each `bind_hypotenuse` call records an instruction, and the printed program shows both.
[`Program::interpret`](../api/ryft/struct.Program.html#method.interpret) replays the program on concrete arrays with the
same `interpret` implementation, and returns 13 for $(3,4,12)$ and 85 for $(5,12,84)$.

### Transforms Need Rules

The `ExtendedOperation` above selects no transforms. The next chapter uses
`#[ryft(dispatch(partial_evaluation, batching, differentiation, transposition))]` to select four transforms and expands
the enum to include the operations their rules need. The derive forwards each request to the operation of the active
variant. What happens when one operation has no rule?

The complete program below uses the [expanded
family](customizing-operation-transforms.md#the-family-lists-what-the-rules-record) but omits the rules for
`hypotenuse`. Its `main` function asks for the same directional derivative that worked for the composition.

```rust
{{#include ../../examples/custom_operations/missing_rule.rs:main}}
```

<details>
<summary>Complete Reference Program with Missing Rules</summary>

```toml
{{#include ../../generated/operations-hypotenuse-missing-rule.toml}}
```

```rust
{{#include ../../examples/custom_operations/missing_rule.rs:imports}}
{{#include ../../examples/custom_operations/rules.rs:imports}}
{{#include ../../examples/custom_operations/hypotenuse.rs:imports}}

{{#include ../../examples/custom_operations/hypotenuse.rs:operation}}

{{#include ../../examples/custom_operations/rules.rs:family}}

{{#include ../../examples/custom_operations/missing_rule.rs:main}}
```

</details>

The compiler reports
``the trait bound `HypotenuseOperation: DifferentiableOperation<EagerContext<Array, _>>` is not satisfied`` at the `jvp`
call. The family itself compiles because the derive requires the implementations only where a transform uses them.

To make the call compile, add **both** the [forward mode rule](customizing-operation-transforms.md#forward-mode) and the
[partial evaluation rule](customizing-operation-transforms.md#partial-evaluation).
[`DifferentiableOperation`](../api/ryft/trait.DifferentiableOperation.html) supplies the derivative. Binding
`hypotenuse` in a differentiation context also requires the family to support partial evaluation. The default partial
evaluation rule is enough here. With both rules the tangent is `[1.4, 1.3076923]`.

This example uses the reference backend. A compiled backend also needs a lowering for every operation in its programs,
which [Lowering Rules and Runtime Extensions](../extending/lowering-rules-and-runtime-extensions.md) covers.

## Further Examples

- [Customizing Operation Transforms](customizing-operation-transforms.md) adds the forward mode, transposition, partial
  evaluation and batching rules to `hypotenuse` and checks each against the composition.
- [Custom Derivatives](../differentiation/custom-derivatives.md) replaces the derivative of a composition without
  defining a new operation.
- [Built-In Operations](built-in-operations.md) lists the operation families that a composition can use.
- The [`Operation`](../api/ryft/trait.Operation.html) documentation states the full contract, including effects, regions
  and the attributes of `#[derive(Operation)]`.
