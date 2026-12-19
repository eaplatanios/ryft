# Adding a New Operation

Most new calculations need no operation of their own. This page writes $h=\sqrt{a^2+b^2}$, the length of the hypotenuse
of a right triangle with sides $a$ and $b$, first as a composition of built-in operations and then as a new operation
named `hypotenuse` that your own crate defines. It checks the type rule of the operation on a valid and an invalid
input, runs the operation eagerly, records it in a program and replays that program, and shows what fails when a
transform has no rule for the operation. It assumes that you have read [Built-In Operations](built-in-operations.md) and
[Transforms and Programs](../concepts/transforms-and-programs.md). [Customizing Operation
Transforms](customizing-operation-transforms.md) then adds the transform rules to the same operation.

## Start from a Composition

`composed_hypotenuse` multiplies, adds and takes a square root with the capabilities `Mul`, `Add` and `Sqrt`. Every
transform already has rules for those operations, so the composition can be traced, differentiated and batched without
new code. The program below evaluates it on three triangles and differentiates it in forward mode on the first two. The
only dependency is `ryft`, and `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/operations-hypotenuse-composition.toml}}
```

```rust
{{#include ../../examples/custom_operations/composition.rs:imports}}

{{#include ../../examples/custom_operations/composition.rs:composed}}

{{#include ../../examples/custom_operations/composition.rs:main}}
```

The program prints:

```text
{{#include ../../examples/custom_operations/composition_output.txt}}
```

The composition is exact for the first two triangles, $(3,4,5)$ and $(5,12,13)$. It overflows on the third, because
$a^2=10^{40}$ exceeds the largest `F32`, about $3.4\times10^{38}$, and the square root of infinity is infinity.
`f32::hypot` avoids the overflow of the intermediate squares and returns $\sqrt{2}\times10^{20}$. The tangent along the
direction $(1,1)$ is $(a+b)/h$, which is $7/5=1.4$ for the first triangle and $17/13\approx1.3077$ for the second.

Keep the composition whenever it is accurate and fast enough. If only its derivative is wrong or unstable, a
_composite_, a function that carries its own transform rules, replaces the derivative and keeps the composition, as
[Custom Derivatives](../differentiation/custom-derivatives.md) shows. A new operation is worth its cost when the
calculation itself needs a different implementation, as the overflow here does. Every transform and every backend then
needs a rule for the operation.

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

The program prints:

```text
{{#include ../../examples/custom_operations/primitive_output.txt}}
```

The eager result for the third triangle is $\sqrt{2}\times10^{20}$ rather than infinity, because the interpretation of
the operation uses `f32::hypot`.

## How a New Operation Works

### The Operation and Its Type Rule

An _operation_ describes one step of a program without its inputs. `HypotenuseOperation` has no fields. An operation
with attributes, such as the axes of a reduction, keeps them in fields, and its `Eq` and `Hash` implementations compare
them, so two instances with different attributes are different operations.

[`Operation`](../api/ryft/trait.Operation.html) has three required items. `Type` is the type of the inputs and outputs,
here `ArrayType`, the data type and shape of an array. `name` is the name that programs print.
[`infer_output_types`](../api/ryft/trait.Operation.html#tymethod.infer_output_types) is the type rule. It receives one
type per input and returns one type per output, or a [`TypeError`](../api/ryft/enum.TypeError.html) that names the
problem. The rule of `hypotenuse` takes two inputs of the same floating-point type and returns that type. For two
`f32[3]` inputs the program prints `output type = f32[3]`, and for `f32[3]` and `f32[2]` it prints the error that the
rule returns. The rule does not broadcast. A caller that needs broadcasting can broadcast the inputs with the built-in
operations first.

The other methods of `Operation` have defaults that suit an operation without effects or _regions_, the nested
programs that operations such as `condition` and `r#while` carry. Their documentation lists the contracts that an
operation with either must keep. The type rule receives the interfaces of the regions as its second argument, which
`hypotenuse` ignores.

### Interpretation

[`InterpretableOperation`](../api/ryft/trait.InterpretableOperation.html) gives the operation its meaning on concrete
values. [`interpret`](../api/ryft/trait.InterpretableOperation.html#tymethod.interpret) receives the input arrays and
returns the output arrays. The implementation here applies to every context whose values are reference arrays. It calls
the type rule again, so that interpretation never reads the elements of inputs that the rule rejects, and then applies
`f32::hypot` or `f64::hypot` to each pair of elements. The driver argument lets an operation with regions interpret
them, and `hypotenuse` has none.

### The Operation Family

A _context_ decides what applying an operation means. An eager context computes it at once, and a tracing context
records it in a program. Each context has an _operation family_, the enum of every operation that its programs can
contain. The family of the reference arrays is fixed by Ryft, so the program defines its own, `ExtendedOperation`, with
[`#[derive(Operation)]`](../api/ryft/derive.Operation.html). The derive implements `Operation` and
`InterpretableOperation` for the enum by delegating to the operation of the active variant, and `From` for each
operation that a variant holds. The `Constant` variant holds the array constants that programs record. `ExtendedContext`
is the eager context of this family.

A built-in operation such as [`AddOperation`](../api/ryft/struct.AddOperation.html) comes with a _capability_, here
[`Add`](../api/ryft/trait.Add.html), whose `add` method applies the operation in the context of its input.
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

A _transform_ such as differentiation or batching asks each operation for a rule. `ExtendedOperation` selects no
transforms, so the family has no transform rules. A family selects transforms with an attribute such as
`#[ryft(dispatch(partial_evaluation, batching, differentiation, transposition))]`, and the derive then forwards each
request to the operation of the active variant. Each operation of the family must then have the rule. [Customizing
Operation Transforms](customizing-operation-transforms.md) builds such a family. With that family and with no rules for
`hypotenuse`, the following forward mode call does not compile:

```rust
{{#include ../../examples/custom_operations/missing_rule.rs:main}}
```

The compiler reports ``the trait bound `HypotenuseOperation: DifferentiableOperation<EagerContext<Array, _>>` is not
satisfied`` at the `jvp` call and notes that the family needs this implementation of
[`DifferentiableOperation`](../api/ryft/trait.DifferentiableOperation.html) from `HypotenuseOperation`. The family
itself compiles, because the derive places the bound on the member operations only where a transform uses them. The
remedy is the forward mode rule that the next page adds, or the composition, which needs no rule.

This page runs `hypotenuse` only on reference arrays. A compiled backend also needs a lowering for every operation of
its programs, which [Lowering Rules and Runtime Extensions](../extending/lowering-rules-and-runtime-extensions.md)
covers.

## Further Examples

- [Customizing Operation Transforms](customizing-operation-transforms.md) adds the forward mode, transposition, partial
  evaluation and batching rules to `hypotenuse` and checks each against the composition.
- [Custom Derivatives](../differentiation/custom-derivatives.md) replaces the derivative of a composition without
  defining a new operation.
- [Built-In Operations](built-in-operations.md) lists the operation families that a composition can use.
- The [`Operation`](../api/ryft/trait.Operation.html) documentation states the full contract, including effects, regions
  and the attributes of `#[derive(Operation)]`.
