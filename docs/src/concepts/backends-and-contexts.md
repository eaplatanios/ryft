# Backends and Contexts

The same call to `samples.mul(&samples)` can square three numbers right away, record a multiplication in a program or
contribute to a derivative. This page shows what decides between those outcomes and how to make that choice yourself
when Ryft cannot make it from the inputs.

It assumes you have run the [Introduction](../index.md). You will run the `energy` function from that page eagerly and
traced on one backend, watch a transform find out where to run from its input, and name that place explicitly, including
for an array that is created from no input at all.

## Example

A _backend_ is the implementation that carries out the array operations. Both programs below compute the energy of the
samples $(-2, 0, 3)$, record the function as a program and create an array of zeros. They compute the gradient once with
a context inferred from the samples and once with an explicit context. Each backend has its own dependency entries and a
complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The built-in `Array` lives in host memory. Setting `default-features = false` on `ryft` runs the example without XLA.

```toml
{{#include ../../generated/contexts-reference.toml}}
```

```rust
{{#include ../../examples/contexts/reference.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/contexts/reference.rs:main}}
```

### XLA

The `xla` feature of `ryft` adds the XLA backend. The first build downloads a native library of about 160 MB unless a
copy is already cached, and it needs no GPU.

```toml
{{#include ../../generated/contexts-xla.toml}}
```

```rust
{{#include ../../examples/contexts/xla.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/contexts/xla.rs:main}}
```

The XLA program differs in three places. It copies the samples to a device, it copies every result back before printing
it and it replays the program with `interpret_in_context` instead of `interpret`. [Choosing the Context of a
Replay](#choosing-the-context-of-a-replay) explains the last difference.

</div>

### What You Should See

`cargo run` prints the same lines on both backends:

```text
{{#include ../../examples/contexts/output.txt}}
```

The energy is $4 + 0 + 9 = 13$ whether the function runs eagerly or the recorded program replays it. The gradient
$(-4, 0, 6)$ is $2x$, and it is the same whether Ryft finds the context or the program names it.

## How a Context Decides What an Operation Does

A _context_ is the object that decides what applying an operation means. An eager context computes the result
immediately, a tracing context records an instruction and a transform context, such as the one behind
`differentiate_at`, applies the operation's rule and passes the rewritten work to its parent context. Every value knows
its context, and the program above never chooses one except where it says so.

A [`Domain`](../api/ryft/trait.Domain.html) specifies which types, values and operations a program can contain. A
[`Context`](../api/ryft/trait.Context.html) gives those operations behavior. Compare the first two calls of `energy`.
Both use the same multiplication and sum, but on the second call the tracing context records two instructions. You can
then choose the context that runs those instructions.

### Eager Execution

`energy(samples.clone())` passes an array, so each operation runs in the array's eager context. On the reference
backend, `mul` squares the three samples on the host before `sum` starts. On XLA, the session compiles a small program
for each operation the first time it sees that operation with those input types, reuses it afterwards and runs it on the
device. The result of each operation is an array on the device, which is why the XLA program calls `copy_to_host` before
printing.

### Traced Execution

[`trace`](../api/ryft/fn.trace.html) calls `energy` once with a _tracer_, a value that stands in for an input of a known
type and records each operation applied to it. The result is a _program_, an immutable and typed record of those
operations, which the output above prints from `lambda` to `in (%2)`. The numbers $(-2, 0, 3)$ appear nowhere, because
a tracer carries only the type of the samples. The same program describes every vector of three `F32` values, and both
backends record it identically. [Transforms and Programs](transforms-and-programs.md#reading-a-program) reads it line by
line.

You do not need to pass a context to `trace`. It infers the domain from the input, creates a tracing context and calls
your Rust function with a tracer. Rust code in the function runs during tracing, even though replay is when the recorded
operations act on the samples.

### Choosing the Context of a Replay

A program holds no context of its own, so replaying it means choosing one.
[`Program::interpret`](../api/ryft/struct.Program.html#method.interpret) creates the eager context that belongs to the
program's own value type. For the reference program that value type is `Array`, so the replay computes on the host.

The program traced from XLA arrays is a program over `ArrayConstant`, the representation that XLA uses for the constants
of a recorded program, and it does not record the session. `interpret` would replay it in an eager context over those
constants, which neither accepts device arrays nor executes XLA operations. To see this, replace the
`interpret_in_context` call in the XLA program with `program.interpret(samples.clone())`. The program no longer
compiles. Among many unsatisfied bounds, the compiler reports ``expected `ArrayConstant`, found `Array` `` for the
input. The remedy is the original line.
[`interpret_in_context`](../api/ryft/struct.Program.html#method.interpret_in_context) names the context that executes
the replay, here the session viewed as a context over arrays.

## Where a Transform Finds Its Context

[`differentiate_at(samples)`](../api/ryft/fn.differentiate_at.html) has no context argument. Its terminal functions,
such as `gradient`, recover the context from the first leaf of the input through
[`Value::domain`](../api/ryft/trait.Value.html#tymethod.domain), which returns the context of a value. The leaf
determines what happens to each operation:

| First input leaf | Context recovered from it | Each operation |
|---|---|---|
| Built-in `Array` | `EagerContext<Array, ArrayOperation<Array>>` | Computes on the host. |
| `ryft::xla::Array` | `ProjectedContext<Session, ArrayType>` | Compiles and runs on the session's devices. |
| Tracer inside `trace` | The tracing context of that trace | Becomes an instruction of the program. |
| Value inside another transform | The context of that transform | Goes through that transform's rule first. |

The last two rows are how transforms compose. The [ryft-core
README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md#tracing-a-batched-function) traces a
batched function, and the batching transform finds the tracing context in its tracer input.

The context travels with the values. An XLA array carries the session that created it, so the gradient of placed samples
runs on the same devices without any setting outside the call.

## Naming the Context

[`in_context`](../api/ryft/struct.DifferentiationBuilder.html#method.in_context) selects the context of a
differentiation explicitly, and `context.differentiate_at(samples)` is the equivalent form on the context itself. In
both programs, the explicit call reproduces the gradient of the inferred call.

- On the reference backend, `EagerContext` holds no state, so a new one is interchangeable with the one recovered from
  the samples.
- On XLA, the session works with array IR values, which can also be dimensions and references.
  [`ProjectedContext::new(session.clone())`](../api/ryft/struct.ProjectedContext.html) presents it as a context over
  arrays, which is the type that the samples recover. [Arrays and Array IR Values](arrays-and-array-ir-values.md)
  compares the two representations.

Name the context when generic code must state bounds on it, as [Writing Backend-Independent
Code](writing-backend-independent-code.md) does, when a program has no context of its own, or when there is no input to
recover one from.

### Creating Arrays Without Inputs

`context.zero(&ArrayType::new_static(DataType::F32, [3]))` creates three zeros from a type alone. No input array exists,
so only the context can say where the result lives. The [`Zero`](../api/ryft/trait.Zero.html) capability of an eager
context creates the array on the host, and that of the XLA context creates it on the session's device, which
`copy_to_host` then reads back.

### Empty Inputs

A transform over an input with no leaves has nothing to recover a context from. [`batch`](../api/ryft/fn.batch.html)
called with `Vec::<Array>::new()` as its input and an explicit batch size of 2 fails with `encountered an empty batch`.
Calling the same transform on a context, [`context.batch(...)`](../api/ryft/trait.Batch.html#method.batch) with the same
arguments, succeeds and returns an empty `Vec`, because the context is named and the batch size is explicit.

Naming a context does not help differentiation in that situation. Both `differentiate_at(Vec::<Array>::new())` and the
same call with `.in_context(&context)` fail with `differentiation requires an input with at least one leaf value`. A
function without inputs to differentiate with respect to has no direction in which to perturb it, so keep at least one
array in the active input and pass the rest as captures.

## Where to Go Next

- [Writing Backend-Independent Code](writing-backend-independent-code.md) moves the forward pass of the XOR model behind
  a generic bound and shows why a generic training step must name its context.
- [Transforms and Programs](transforms-and-programs.md) reads traced programs in more detail and composes a second
  transform.
- [Arrays and Array IR Values](arrays-and-array-ir-values.md) repeats a computation with values that also carry
  dimensions and references.

The API reference for [`Context`](../api/ryft/trait.Context.html) defines the binding protocol that every context
implements, and [`DifferentiationError`](../api/ryft/enum.DifferentiationError.html) and
[`BatchingError`](../api/ryft/enum.BatchingError.html) list the errors above.
