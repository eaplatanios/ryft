# Staging and Ahead-of-Time Compilation

[Just-In-Time Compilation](just-in-time-compilation.md) lets the dispatcher of `jit` decide when to trace, lower and
compile a function. Here you will trace a function and read the resulting program, then lower and compile it in one call
before any input array exists. You will execute it, wait for the whole call to complete and see a `jit` dispatcher reuse
the executable that you compiled ahead of time. This chapter assumes that you have read the previous one. It applies to
the XLA backend only.

## Example

The only dependency is `ryft` with its `xla` feature:

```toml
{{#include ../../generated/staging-lifecycle.toml}}
```

The program uses the `energy` function of the [Introduction](../index.md), which sums the squares of the samples of
a signal:

```rust
{{#include ../../examples/staging/lifecycle.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/staging/lifecycle.rs:main}}
```

`cargo run` prints the staged program, the number of XLA compilations after each step and the results:

```text
{{#include ../../examples/staging/lifecycle_output.txt}}
```

## How the Entry Points Divide the Work

Follow the four phases of [What Happens on a Miss](just-in-time-compilation.md#what-happens-on-a-miss) through the
example. Tracing turns the Rust function into a program. Lowering translates it to StableHLO. A compilation request asks
the session for an executable, which it first looks for in its cache. Execution runs that executable on arrays. Choose
where to do each part by choosing the entry point.

| Call | Tracing | Lowering | Compilation request | Execution |
|---|---|---|---|---|
| `StagedFunction::stage` and `stage` | yes | | | |
| `session.compile_staged_function` | | yes | yes | |
| `CompiledFunction::compile` and `compile` | yes | yes | yes | |
| `ExecutableFunction::execute` and `execute_async` | | | | yes |
| `jit` dispatcher `execute`, on a miss | yes | yes | yes | yes |
| `jit` dispatcher `execute`, on a hit | | | | yes |

`stage` and `compile` take the input types explicitly, so they produce exactly one version of the function. A `jit`
dispatcher reads the input types from the arrays of each call and keeps one version per specialization.

### Staging a Program

[`StagedFunction::stage`](../api/ryft_xla/compilation/functions/struct.StagedFunction.html#method.stage) traces the
function for one input type, here `f32[3]`, and returns a _staged function_. Its closure receives three arguments,
the constants and tracers of explicit captures and then the input tracers. This program has no captures, so it passes
`Vec::new()` and ignores the first two arguments. The free function
[`stage`](../api/ryft_xla/compilation/functions/fn.stage.html) is shorter for a closure that cannot fail and has no
captures, but `energy` returns a `Result`.

[`source_program()`](../api/ryft_xla/compilation/functions/struct.StagedFunction.html#method.source_program) returns
the traced program. In the output, `lambda %0:f32[3]` declares the input and `mul %0 %0` squares it into `%1`. The
`reduce` instruction sums `%1` into the scalar `%2`, and `in (%2)` returns that scalar. These are the two operations
that `energy` applies, with the shapes that the input type fixed. Staging compiled nothing, so the count of XLA
compilations is still 0.

A staged function is useful without an executable. Its
[`call`](../api/ryft_xla/compilation/functions/struct.StagedFunction.html#method.call) function uses it inside a
larger function, which then compiles the two together. [Exporting Functions](exporting-functions.md) also starts from a
staged function.

### Compiling Ahead of Time

[`session.compile_staged_function`](../api/ryft_xla/sessions/struct.Session.html#method.compile_staged_function)
lowers the staged program with the options that `stage` retained and compiles it. The count of XLA compilations
rises to 1 before the program creates any input array. This is the point of compiling ahead of time: a server or a
training job can pay for compilation at startup, or fail there, instead of on its first request.
[`CompiledFunction::compile`](../api/ryft_xla/compilation/functions/struct.CompiledFunction.html#method.compile)
stages and compiles in one call.

The compiled function reports the signature it was compiled for, `f32[3] -> f32[]`. It keeps its staged program, so
it can still be called inside other functions and transformed. Its
[`executable()`](../api/ryft_xla/compilation/functions/struct.CompiledFunction.html#method.executable) returns an
`ExecutableFunction`, a handle that keeps only what execution needs.

### Execution and Completion

[`execute_async`](../api/ryft_xla/compilation/functions/struct.ExecutableFunction.html#method.execute_async) submits the
call and returns an [`Execution`](../api/ryft/struct.Execution.html) while the device may still be computing. It can
still wait for transfers of bounded dynamic arrays. If the function reads a `DataType::Zero` input whose buffer Ryft
omitted from the executable, Ryft waits for its producer before submission. There is no buffer through which PJRT could
enforce that dependency.

`execution.r#await()` waits for every device in the call and for the producers of the inputs the executable reads. It
reports any failure before returning the outputs. To check the work that produced an unused input, call
`block_until_ready()` on that array directly. The `r#` prefix is needed because `await` is a Rust keyword. Dropping an
`Execution` does not cancel the call.

`execute` returns the output arrays without such a handle, and their values may still be pending. Use
`execute_async` when you need to know that the whole call completed (e.g., before reusing storage that the call
borrowed, or for a function without outputs). In both cases `copy_to_host` waits for the value it reads.

### Calling with Another Shape

The executable was compiled for `f32[3]`, and an ahead of time compiled function has no dispatcher to compile another
version. Executing it with four samples returns an error before anything runs, as the `four samples:` line of the
output shows. The runtime input type `f32[4]` does not refine the declared type `f32[3]`, which means that it is not
one of the types that the declared type admits.

To accept several shapes, compile one function per shape, use `jit`, or pad the inputs to one shape as
[Dynamic Shapes and Padding](dynamic-shapes-and-padding.md#bucketing-input-extents) explains.

### One Cache for Every Entry Point

The last part of the program wraps `energy` in a `jit` dispatcher and calls it with three samples. The dispatcher
counts one miss and one compilation request, because it has never seen this function. The count of XLA compilations
stays at 1, which the program asserts. The session compiled through its compilation cache, and the dispatcher's
lowering for the same input type and device found the executable that `compile_staged_function` had stored there.
Reuse depends on the lowered program and the compilation options, not on which entry point or which Rust closure
produced them, as [Reuse in One Process](compilation-cache.md#reuse-in-one-process) explains.

To check this, change the dispatcher's input to `vec![1.0f32, 2.0, 2.0, 0.0]`. Its lowering is now for `f32[4]`, XLA
compiles a second executable and the assertion fails with `left: 2` and `right: 1`. Remove the last zero to reuse the
executable for three samples again.

## Choosing an Entry Point

- Use `jit` when inputs arrive at run time and their types may change. The dispatcher compiles on demand and retains
  the versions it compiled.
- Use `compile`, or `stage` followed by `compile_staged_function`, when you know the input types in advance and want
  compilation to happen, or fail, at a point you choose.
- Use `stage` alone when the function is only called inside other functions or exported, so that no executable is
  built for it.

## Further Examples

- [Just-In-Time Compilation](just-in-time-compilation.md) explains the specialization key and the statistics of a
  dispatcher.
- [Compilation Cache](compilation-cache.md) keeps executables across processes.
- [Exporting Functions](exporting-functions.md) serializes a staged function.
- [Entry Points and Function Handles](../api/ryft_xla/compilation/index.html#entry-points-and-function-handles) in
  the API reference summarizes the handles and their execution functions.
