# Control Flow

How do you take the square root only when an array value exceeds 1? A Rust `if` needs a Rust `bool`. A Ryft function may
receive a _tracer_, a value that stands for an array during differentiation, batching or compilation. The tracer can
carry a Boolean array through a computation even when Rust cannot read the Boolean.

Compare `condition` and `select` on a piecewise function, then use `r#while` to estimate a square root and `scan` to
grow a balance. You will see how batching changes which branches run and why a loop may need an iteration bound for
reverse mode. This chapter assumes you have read [Differentiation](../differentiation/differentiation.md) and
[Batching](../batching/batching.md).

## Branches

The function in this example is the square root above 1, continued below 1 by its tangent line:

$$
\begin{aligned}
f(x) &= \begin{cases} \sqrt{x} & x > 1 \\ (x + 1) / 2 & x \le 1 \end{cases} \\
f'(x) &= \begin{cases} 1 / (2 \sqrt{x}) & x > 1 \\ 1 / 2 & x \le 1 \end{cases}
\end{aligned}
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

Compare the gradients at $-4$. Both programs compute the right value with all three functions, but only the unguarded
`select` gives a NaN gradient.

```text
{{#include ../../examples/control_flow/branches_output.txt}}
```

### One Branch with `condition`

[`condition`](../api/ryft/trait.Condition.html#tymethod.condition) is called on a predicate, a rank-0 Boolean array,
with one function per branch and the inputs that both functions receive. Ryft traces both functions, and both must
return the same structure of array types. When the call runs, only the branch that the predicate selects runs.
Differentiation follows the same branch, so the gradient at $-4$ is the slope of the line and the gradient at $4$ is
$1 / (2 \sqrt{4})$.

Try making the false branch constant. In `extended_sqrt`, replace `|x| tangent_line(&x)` with
`|x| ryft::ZeroLike::zero_like(&x)`. At $-4$ the value and the derivative are now both zero, on both backends. Change
the expected gradient in the **last** assertion, for the batched condition, to `vec![0.0, 0.25]`. Leave the guarded
`select` assertion unchanged because that function still uses the tangent line. Restore `|x| tangent_line(&x)` and the
original assertion for the comparisons below.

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

The program batches both the scalar function and its gradient. The predicate has one value per item, so Ryft evaluates
both branches across the batch and selects each item's output. The result for $-4$ includes the derivative of the
tangent line, $0.5$. With a single predicate shared by every item, Ryft runs one branch on the whole batch.

Why does a mapped `condition` give the expected gradient when the unguarded `select` gives NaN? In the program above,
`batch` maps the already defined scalar gradient, which chooses the derivative of the selected branch. You can also
differentiate a batched condition. In that order, Ryft [stops gradients](../api/ryft/struct.ConditionOperation.html)
through the inputs of the inactive branch for each item. A plain `select` receives two already computed arrays and has
no branches to protect.

The inactive branch still computes its primal values. It can waste work or fail on inputs that never select it.
[Batching Rules and Limits](../batching/batching-rules-and-limits.md) shows why Ryft rejects effects such as printing in
these branches.

## Loops

[`r#while`](../api/ryft/fn.while.html) repeats a body while a condition holds, and the number of iterations can depend
on the data. [`scan`](../api/ryft/fn.scan.html) runs its body once for each slice of an input along its first axis, so
its number of iterations is known from the shape. The `while` keyword is reserved in Rust, so the function is called
`r#while`.

The first loop estimates $\sqrt{a}$ for an `F32` scalar between 1 and 100. Newton's method starts at $y = a$ and
replaces $y$ with $(y + a / y) / 2$. Stop when $|y^2 - a| \le 10^{-5}a$ or after 20 updates. The program checks the
residual $|y^2 - a|$ after the loop. The second loop grows a balance of 100 by the rates $0.1$, $0.2$ and $-0.1$ in
turn.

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

The XLA program uses the same `newton_sqrt` and `compound` functions. It places the inputs on a device and compiles the
bounded Newton gradient with `jit`.

```rust
{{#include ../../examples/control_flow/loops_xla.rs:imports}}

{{#include ../../examples/control_flow/loops.rs:newton}}

{{#include ../../examples/control_flow/loops.rs:compound}}

{{#include ../../examples/control_flow/loops_xla.rs:main}}
```

</div>

Look for three estimates in `batched roots`. Both programs then try tracing the gradient without an iteration bound,
print the expected error and retry with the bound restored.

```text
{{#include ../../examples/control_flow/loops_output.txt}}
```

### A Loop That Stops on a Condition

The state is the pair `(a, y)`. Ryft traces the condition and the body once, passing both values as tracers. At
execution time the loop tests the condition before each update and respects the iteration bound. For $a = 2$, the
estimate after three steps is $1.4142157$, within $3 \cdot 10^{-6}$ of $\sqrt{2} \approx 1.4142136$.

Why scale the tolerance by $a$? With an absolute tolerance of $10^{-5}$, the estimate for 73 on the reference backend
settles at `8.544004`. Another update produces the same `F32` value, yet the squared estimate still misses 73 by about
$1.53 \cdot 10^{-5}$. Without a bound the loop would run forever. The scaled tolerance allows an error of $0.00073$
here.

Batching over $[1, 2, 73]$ gives each item its own predicate. The first item starts at its root. The second stops
changing after three updates and the last after six. An item that converges keeps its estimate while the other items
continue. A single item that never converges would keep the whole batch running until the bound.

Try changing `with_iteration_bound(20)` to `with_iteration_bound(5)`. The first two estimates still pass. The estimate
for 73 is about 8.55323, so the residual is about 0.158 and the check for the last item fails. Restore the bound of 20
to finish the example.

In eager execution, differentiation follows the iterations that actually ran. The gradient $0.35356596$ is the
derivative of the final estimate at $a = 2$. It is close to $1 / (2 \sqrt{2}) \approx 0.35355$.

### Reverse Mode in a Traced Loop

The reference program calls [`trace`](../api/ryft/fn.trace.html) on a gradient with `WhileOptions::new()`, which removes
the bound. The XLA dispatcher tries to trace the same gradient on its first call. Both attempts fail during tracing. The
fourth line of the output identifies the state element that prevents transposition.

Each Newton step uses the previous estimate to compute the next one. Its derivative depends on that estimate, so
reverse mode needs the earlier estimates in reverse order. With no bound, Ryft cannot determine how much storage to
reserve for them. [`with_iteration_bound`](../api/ryft/struct.WhileOptions.html#method.with_iteration_bound) lets Ryft
stage the backward pass as a scan. With the bound restored, the reference program interprets the traced gradient and XLA
compiles and executes it. Both give `0.35357` to five decimal places.

A sum works differently. Suppose a loop adds `weight[i] * x` to a running total and stops when `i` reaches an input
count. Every term receives the same cotangent of the total. To compute the cotangent of `x`, Ryft can visit the
weights in forward order and add `weight[i] * cotangent` at each step. This works even when the count is unknown at
trace time. The loop must be pure, its condition must be a single Boolean independent of the tangents, and each
changing tangent needed by the result must pass its cotangent through unchanged. For a masked sum, write
`total + select(mask, term, zero)` so the addition is explicit.

### A Loop over Slices with `scan`

The scan's body receives the iteration index, the carried balance and one rate, and returns the next balance twice, once
to carry into the next iteration and once to stack into the output. The balances are $[110, 132, 118.8]$, and the last
one is also the final balance.

The final balance is $b = 100 \, (1 + r_1)(1 + r_2)(1 + r_3)$, so its derivative with respect to one rate is the product
of 100 and the other two factors:

$$
\begin{aligned}
\frac{\partial b}{\partial r}
&= 100 \cdot [1.2 \cdot 0.9, 1.1 \cdot 0.9, 1.1 \cdot 1.2] \\
&= [108, 99, 132] .
\end{aligned}
$$

The number of iterations of a scan is known when it is traced, so reverse mode also works in a traced scan.
The reference program checks that the traced gradient equals the eager one.

## Choosing a Construct

| Operation | Decides With | What Runs |
|---|---|---|
| `condition` | one Boolean | one branch for a shared predicate, both for a mapped predicate |
| `select` | one Boolean per element | nothing, because both inputs exist already |
| `r#while` | one Boolean per iteration | the body until the condition is false or the bound is reached |
| `scan` | the extent of the first axis | the body, once per slice |

Reverse mode works through all four in an eager call. In a traced program, give `r#while` an iteration bound unless its
tangents accumulate [sums](#reverse-mode-in-a-traced-loop). `select` needs guarded inputs wherever an unused branch is
undefined, eager or traced.

## Further Examples

- The rustdoc of the [control flow module](../api/ryft/operations/control_flow/index.html) lists the transformation
  rules of each operation, including partial evaluation and how each one lowers to StableHLO.
- [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) explains the `jit` dispatcher that the XLA
  program uses.
- [`ScanOptions`](../api/ryft/struct.ScanOptions.html) reverses the visit order of a scan or unrolls its body.
