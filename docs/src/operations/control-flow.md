# Control Flow

A Rust `if` or `while` decides with a Rust `bool`. When Ryft differentiates, batches or compiles a function, it runs the
function with _tracers_, stand-ins for arrays that record each operation into a _program_ instead of holding values, so
the function cannot read a Boolean from an array and branch on it in Rust. The control flow operations make that
decision in Ryft instead. This chapter compares `condition` and `select` on a piecewise function, then runs a `while`
loop and a `scan`, differentiates and batches each one, and reproduces the case that Ryft rejects. It assumes that you
have read [Differentiation](../differentiation/differentiation.md) and [Batching](../batching/batching.md).

## Branches

The function in this example is the square root above 1, continued below 1 by its tangent line:

$$
f(x) = \begin{cases} \sqrt{x} & x > 1 \\ (x + 1) / 2 & x \le 1 \end{cases}
\qquad
f'(x) = \begin{cases} 1 / (2 \sqrt{x}) & x > 1 \\ 1 / 2 & x \le 1 \end{cases}
$$

The program computes it in three ways and evaluates it at $x = -4$, where $f(x) = -1.5$ and $f'(x) = 0.5$, and at
$x = 4$, where $f(x) = 2$ and $f'(x) = 0.25$. Pick the backend you want to run.

<div class="tabs" data-tabs-key="backend">

### Reference

```toml
{{#include ../../generated/control-flow-branches-reference.toml}}
```

```rust
{{#include ../../examples/control_flow/branches_reference.rs:imports}}

{{#include ../../examples/control_flow/branches.rs:functions}}

{{#include ../../examples/control_flow/branches_reference.rs:main}}
```

### XLA

```toml
{{#include ../../generated/control-flow-branches-xla.toml}}
```

The functions are the same as in the reference program. The `main` function copies each input to a device and copies
each result back to the host to print it.

```rust
{{#include ../../examples/control_flow/branches_xla.rs:imports}}

{{#include ../../examples/control_flow/branches.rs:functions}}

{{#include ../../examples/control_flow/branches_xla.rs:main}}
```

</div>

Both programs print:

```text
{{#include ../../examples/control_flow/branches_output.txt}}
```

### One Branch with `condition`

[`condition`](../api/ryft/trait.Condition.html#tymethod.condition) is called on a predicate, a rank-0 Boolean array,
with one function per branch and the inputs that both functions receive. Ryft traces both functions, and both must
return the same structure of array types. When the call runs, only the branch that the predicate selects runs.
Differentiation follows the same branch, so the gradient at $-4$ is the slope of the line and the gradient at $4$ is
$1 / (2 \sqrt{4})$.

A branch whose output does not depend on its input currently breaks this gradient. If the false branch returns
`x.zero_like()` instead of the tangent line, the eager gradient on the reference backend fails with a `MalformedProgram`
error which says that linearization produced a known tangent output. This page has not checked the XLA backend for
it.

The branch functions receive tracers, so `extended_sqrt` names two bounds. `V: ArrayOperations + Condition` lets the
function compare and branch on its input, and the bound on `Tracer<NestedTracingContext<V::Domain>>` lets the branches
use array operations on the tracers they receive.

### Every Element with `select`

[`select`](../api/ryft/trait.Select.html) chooses element by element from two arrays that already exist. To compute
`extended_sqrt_select`, Ryft takes the square root of every element, including $-4$, and the tangent line of every
element, and keeps one of the two results for each element. The values are right. The gradient of the first element is
NaN, although that element took the tangent line.

Reverse mode sends each element's cotangent into the branch that `select` chose and a zero cotangent into the other
branch. The other branch still multiplies its zero by its own derivative, and the derivative of $\sqrt{x}$ at $-4$ is
NaN, so the product is NaN. `extended_sqrt_guarded` replaces every element at or below 1 with 1 before it takes the
square root, which keeps that unused derivative finite, and the gradient becomes $[0.5, 0.25]$. Guard the input of any
operation that is undefined where `select` does not use its result.

### Batching a Condition

`batch` maps `extended_sqrt` over both elements, so the predicate has one value per batch item. A single branch can no
longer serve every item. Ryft then evaluates both branches for every item and selects each item's result, as `select`
does. In this program the values and the gradients stay correct, but a branch that is expensive, or undefined for inputs
that it does not handle, now runs on those inputs as well. [Batching Rules and
Limits](../batching/batching-rules-and-limits.md) covers the batching rules of control flow.

## Loops

[`r#while`](../api/ryft/fn.while.html) repeats a body while a condition holds, and the number of iterations can depend
on the data. [`scan`](../api/ryft/fn.scan.html) runs its body once for each slice of an input along its first axis, so
its number of iterations is known from the shape. The `while` keyword is reserved in Rust, so the function is called
`r#while`.

The first loop computes $\sqrt{a}$ with Newton's method, which replaces an estimate $y$ with $(y + a / y) / 2$ until
$|y^2 - a| < 10^{-5}$. The second loop grows a balance of 100 by the rates $0.1$, $0.2$ and $-0.1$ in turn.

<div class="tabs" data-tabs-key="backend">

### Reference

```toml
{{#include ../../generated/control-flow-loops-reference.toml}}
```

```rust
{{#include ../../examples/control_flow/loops_reference.rs:imports}}

{{#include ../../examples/control_flow/loops.rs:newton}}

{{#include ../../examples/control_flow/loops.rs:compound}}

{{#include ../../examples/control_flow/loops_reference.rs:main}}
```

### XLA

```toml
{{#include ../../generated/control-flow-loops-xla.toml}}
```

The `newton_sqrt` and `compound` functions are the same as in the reference program. The `main` function places the
inputs on a device and compiles the gradient with `jit` where the reference program traces it.

```rust
{{#include ../../examples/control_flow/loops_xla.rs:imports}}

{{#include ../../examples/control_flow/loops.rs:newton}}

{{#include ../../examples/control_flow/loops.rs:compound}}

{{#include ../../examples/control_flow/loops_xla.rs:main}}
```

</div>

Both programs print:

```text
{{#include ../../examples/control_flow/loops_output.txt}}
```

### A Loop That Stops on a Condition

The state of the Newton loop is the pair `(a, y)`, and both functions receive it as tracers. Ryft traces the condition
and the body once, not once per iteration, and the loop then runs until the condition returns false. The result
$1.4142157$ is within $3 \cdot 10^{-6}$ of $\sqrt{2} \approx 1.4142136$.

When the loop runs eagerly, differentiation follows the iterations that actually ran, on both backends. The gradient
$0.35356596$ is the derivative of the final estimate, which is close to $1 / (2 \sqrt{2}) \approx 0.35355$.

Batching the loop over $[1, 2, 9]$ gives every batch item its own predicate. The loop runs while any item has not
converged, and an item that has converged keeps its state. The input 1 starts at its own square root and keeps it.

### Reverse Mode in a Traced Loop

The reference program traces the gradient with [`trace`](../api/ryft/fn.trace.html), and the XLA program compiles it
with `jit`. Both fail with the error on the fourth line of the output, and the programs print only its first clause. The
full message goes on to say that reverse mode through a traced `while` loop is not supported, that eager differentiation
runs the loop on concrete values, and that a loop built with `with_iteration_bound` stages a scan that reverse mode can
handle.

Reverse mode has to run the loop backward, which needs values from every iteration. In a traced program, the number of
iterations is not known until the program runs, so Ryft cannot decide how many values to store. An iteration bound fixes
that number. The option [`with_iteration_bound`](../api/ryft/struct.WhileOptions.html#method.with_iteration_bound)
limits the loop to at most 20 iterations, and both the traced and the compiled gradients then succeed. The bound is part
of the loop's definition. A loop that reaches it stops even if its condition still holds, so choose a bound that the
inputs you expect never reach.

### A Loop over Slices with `scan`

The scan's body receives the iteration index, the carried balance and one rate, and returns the next balance twice, once
to carry into the next iteration and once to stack into the output. The balances are $[110, 132, 118.8]$, and the last
one is also the final balance.

The final balance is $b = 100 \, (1 + r_1)(1 + r_2)(1 + r_3)$, so its derivative with respect to one rate is the product
of 100 and the other two factors:

$$
\frac{\partial b}{\partial r} =
[100 \cdot 1.2 \cdot 0.9, \; 100 \cdot 1.1 \cdot 0.9, \; 100 \cdot 1.1 \cdot 1.2] = [108, 99, 132] .
$$

The number of iterations of a scan is known when it is traced, so reverse mode also works in a traced scan. The
reference program checks that the traced gradient equals the eager one.

## Choosing a Construct

| Operation | Decides with | What runs |
|---|---|---|
| `condition` | one Boolean | the selected branch, or both branches under batching |
| `select` | one Boolean per element | nothing, because both inputs exist already |
| `r#while` | one Boolean per iteration | the body, until the condition is false |
| `scan` | the extent of the first axis | the body, once per slice |

Reverse mode works through all four in an eager call. In a traced program, `r#while` also needs an iteration bound.
`select` needs guarded inputs wherever an unused branch is undefined, eager or traced.

## Further Examples

- The rustdoc of the [control flow module](../api/ryft/operations/control_flow/index.html) lists the transformation
  rules of each operation, including partial evaluation and how each one lowers to StableHLO.
- [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) explains the `jit` dispatcher that the XLA
  program uses.
- [`ScanOptions`](../api/ryft/struct.ScanOptions.html) reverses the visit order of a scan or unrolls its body.
