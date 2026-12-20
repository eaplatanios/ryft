# Transforms and Programs

A _transform_ takes a Rust function and runs it so that it computes something other than its ordinary result.
[`trace`](../api/ryft/fn.trace.html) records the function as a program, `differentiate_at` computes derivatives and
`batch` maps the function over a batch. This page records the `energy` function from the [Introduction](../index.md),
reads the recorded program line by line, replays it on new data and compares the result with an eager call. It then
stacks forward mode differentiation under `trace` and finds the input that the second transform adds to the program.

It assumes you have read [Backends and Contexts](backends-and-contexts.md), which traces the same function to show
where each operation runs and how a program is replayed on each backend. This page stays with the reference backend.

## Example

The only dependency is `ryft`, and `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/programs-trace-and-interpret.toml}}
```

```rust
{{#include ../../examples/programs/trace.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/programs/trace.rs:main}}
```

Look for the two occurrences of `f32[3]` in the program. The same trace accepts different samples and returns 9, but the
last call supplies four samples. The error names both the supplied type, `f32[4]`, and the required type, `f32[3]`.

```text
{{#include ../../examples/programs/trace_output.txt}}
```

## Reading a Program

`trace(energy, samples.clone())` calls `energy` once with a _tracer_, a value that stands in for an input of a known
type and records each operation applied to it. The result is a _program_, an immutable and typed record of those
operations. `trace` returns the type of the output, `f32[]`, together with the program. Only the type of `samples`,
`f32[3]`, enters the program. Its elements $(-2, 0, 3)$ appear nowhere.

The printed program has three parts:

| Part | Printed text | Meaning |
|---|---|---|
| Inputs | `lambda %0:f32[3] .` | One input named `%0`, a vector of three `F32` values. |
| Instructions | `let %1:f32[3] = mul %0 %0` | The product of `%0` with itself, a new value `%1` of type `f32[3]`. |
| | `%2:f32[] = reduce [kind=sum, axes=[0]] %1` | The sum of `%1` over axis 0, a rank-0 value `%2`. |
| Outputs | `in (%2)` | The program returns `%2`. |

Each instruction names its result and its type, then the operation, its settings in square brackets and its inputs. The
instructions follow `energy` exactly. `samples.mul(&samples)` became `mul %0 %0`, with the same value in both positions,
and `.sum(&[0])` became a `reduce` with `kind=sum` over axis 0. Values are numbered in the order in which the program
defines them, inputs first.

Only operations reach the program. Rust code that does not apply an operation to a tracer, such as a `match` on a
setting or a loop with a fixed count, runs once while `trace` calls the function and leaves only the operations it
chose. A Rust `if` can therefore depend on the shape of an input, which tracing knows, but not on its elements, which it
does not know.

## Replaying a Program

[`Program::interpret`](../api/ryft/struct.Program.html#method.interpret) runs the instructions in order on a new input,
eagerly, on the host. For the signal $(1, 2, 2)$ it computes $1 + 4 + 4 = 9$, and the program checks that the replayed
result equals the eager call `energy(next)` exactly. Both run the same two operations on the same data.

A program is specialized to the types it was traced with. The last call passes a vector of four samples, and `interpret`
returns an error instead of a result. The last line of the output shows its message, which names both the type it
received, `f32[4]`, and the type the program declares, `f32[3]`.

To process signals of a different length, trace the function again with an input of that type. A compiled function does
this for you and keeps one specialization per input type, as
[Just-In-Time Compilation](../compilation/just-in-time-compilation.md) shows.

## Composing a Second Transform

Transforms stack. To record forward mode differentiation of `energy`, call `differentiate_at(...).jvp(...)` inside the
function that `trace` records. A _Jacobian-Vector Product_ (JVP) gives the derivative in one direction, the _tangent_.
Here the tangent $(0, 0, 1)$ changes only the last sample. Look for the two products that contribute to the derivative
of the energy.

<details>
<summary>Complete Reference Program for Tracing a JVP</summary>

```toml
{{#include ../../generated/programs-trace-jvp.toml}}
```

```rust
{{#include ../../examples/programs/jvp.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/programs/jvp.rs:main}}
```

</details>

```text
{{#include ../../examples/programs/jvp_output.txt}}
```

The program now has two inputs. `%0` is still the samples, and `%1` is new. It is the tangent, which `trace` received as
the second leaf of its input pair and which the differentiation transform needs to propagate a direction. The program
also has two outputs, the energy `%6` and its derivative `%7`.

| Value | Instruction | Role |
|---|---|---|
| `%2` | `mul %0 %0` | The squares of the samples, as in the first program. |
| `%3`, `%4` | `mul %0 %1` | One term of the product rule for each factor of `samples.mul(&samples)`. |
| `%5` | `add %3 %4` | The derivative of the squares, $2 x_i t_i$ for each sample. |
| `%6` | `reduce [kind=sum, axes=[0]] %2` | The energy. |
| `%7` | `reduce [kind=sum, axes=[0]] %5` | The derivative of the energy, $\sum_i 2 x_i t_i$. |

Here $x$ is the vector of samples and $t$ the tangent. For the signal $(1, 2, 2)$ and the tangent $(0, 0, 1)$, the
derivative is $2 \cdot 2 \cdot 1 = 4$, and the replay agrees exactly with eager forward mode differentiation.

`energy` itself did not change. Inside `jvp`, each operation that `energy` applies goes to the differentiation
transform, which applies the operation's derivative rule and passes the resulting operations to its parent
[context](backends-and-contexts.md#how-a-context-decides-what-an-operation-does), the object that decides what applying
an operation means. Here that parent is the tracing context of `trace`, which records them. The rule of `mul`
contributes one product per factor, and the transform records both products rather than combining them, so the product
rule appears as two multiplications and an addition.

The order of the transforms decides what is recorded. Here `trace` is the outermost transform, so it records everything
that the transforms inside it produce. The section
[Tracing a Batched Function](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md#tracing-a-batched-function)
of the `ryft-core` README puts `batch` inside `trace` in the same way. The program it records takes the whole batch as
one input and holds one multiplication and one sum for all the signals.

## Where to Go Next

- [Backends and Contexts](backends-and-contexts.md) replays a program traced from XLA arrays, where `interpret` is not
  enough and `interpret_in_context` names the context.
- [Batching](../batching/batching.md) stacks differentiation inside `batch` to compute one gradient per example.
- [Differentiation](../differentiation/differentiation.md) introduces `jvp` together with the other derivatives.
- The API reference for [`trace`](../api/ryft/fn.trace.html) and [`Program`](../api/ryft/struct.Program.html) lists the
  other ways to inspect, simplify and replay a program.
