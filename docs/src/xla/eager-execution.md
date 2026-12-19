# Eager Execution

An XLA array dispatches each operation as your program reaches it. You can train a model this way, as the [XOR
tutorial](../training/xor.md) does, without tracing or compiling a function yourself. The session compiles individual
operations such as multiplication and summation for the device.

This chapter measures what that costs. You will call the same function eagerly and as a compiled function, count the
programs that each mode compiles and reuses, and separate the cost of the first call from the cost of every later one.
It assumes you have read [Sessions and Platforms](sessions-and-platforms.md). The guide on [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md) covers compiled functions in depth.

## Example

The program uses the `energy` function of the [Introduction](../index.md), the sum of the squared samples of a signal.
It needs `ryft` with its `xla` feature:

```toml
{{#include ../../generated/eager-dispatch.toml}}
```

```rust
{{#include ../../examples/eager/dispatch.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/eager/dispatch.rs:main}}
```

It prints the following counts, which are the same on every run:

```text
{{#include ../../examples/eager/dispatch_output.txt}}
```

The timings go to standard error, because they differ from run to run. The section on
[timing](#first-calls-and-later-calls) explains how to read them.

## How Eager Dispatch Works

### One Program per Operation

`energy` applies two operations, a multiplication and a sum. When an XLA array reaches an operation, the session builds
a _program_ (a list of operations over typed values) that holds only that operation, compiles it for the devices of the
inputs, and runs it. The first eager call therefore compiles two programs, which is the first line of the output.

The sum can consume the output of the multiplication while that array is still pending. The host can also receive the
result of the sum before its value is ready. The program calls
[`session.synchronize()`](../api/ryft_xla/sessions/struct.Session.html#method.synchronize) to wait for the work already
registered with this session, including transfers.

### The Eager Dispatch Cache

Compiling on every call would make eager code unusable, so the session keeps an _eager dispatch cache_ in front of its
compilation cache. Its key is the operation with its attributes, the types and shardings of its inputs, and the mesh
that the operation is lowered for. A hit runs the cached program directly, without building or lowering anything. After
100 calls, the two programs were compiled once and found 198 times, two per call after the first.

The 512-sample signal has another input type, so both of its operations miss the cache and compile again, and the counts
rise to 4 misses and 4 compilations. Each new signal length in this example costs another pair of programs.
[`Session::eager_dispatch_statistics`](../api/ryft_xla/sessions/struct.Session.html#method.eager_dispatch_statistics)
returns the counts, and a miss count that keeps growing in a loop is the sign of that problem.

Operations that need no device computation never reach either cache. The session decides arithmetic on dimensions on the
host, for example. The eager dispatch cache keeps up to 4,096 programs by default, which
[`SessionBuilder::eager_dispatch_cache_capacity`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.eager_dispatch_cache_capacity)
changes. It evicts the least recently used program when it is full.

### One Program per Compiled Function

`jit` traces the whole function once, and XLA compiles both operations into a single program. The dispatcher of the
compiled function has its own cache, which its first call missed and its other 99 calls hit. The `session, at the end`
line shows that the compiled calls did not touch the eager dispatch cache, and that the session compiled 5 programs in
total, 4 eager ones and the compiled function.

A compiled program also lets XLA optimize across operations. For the same function on three samples, the optimized
program that [Configuration Flags](configuration-flags.md) prints computes the multiplication and the sum in one fused
loop. Both modes return the same energy here, $1024 \times 0.5^2 = 256$.

## First Calls and Later Calls

The program prints the first call separately because it includes compilation. It averages the remaining 99 calls. Each
pair of times measures two intervals on the host.

- **Dispatch** runs from the start of the call until it returns. This can include device work that finishes before the
  host regains control.
- **Host wait** measures how much longer the host spends in `session.synchronize()`. This includes the cost of
  synchronization itself. A short wait can mean the device finished most of the work during dispatch.

Add the two times to estimate how long the host waited for a complete call. Neither interval isolates device execution
time. The program waits for the initial upload before timing eager calls and for the shorter signal before timing
compiled calls. It stops the clock before dropping the output. Only the final correctness check copies results to the
host.

In one debug run on the CPU on macOS arm64, the first eager dispatch took 23.5 ms and the first compiled dispatch took
9.7 ms. For the next 99 calls, eager dispatch averaged 39.9 µs and the remaining host wait averaged 1.9 µs. The
corresponding times for the compiled function were 31.5 µs and 3.6 µs. The longer wait still gave a shorter total of
35.1 µs per compiled call versus 41.8 µs per eager call.

These measurements used 1,024 `F32` samples while other programs were building. Measure your own step in a release
build, excluding warmup, before choosing a mode for speed.

## Choosing a Mode

Eager execution suits exploration, debugging and code that runs a few times. Compile a function when it runs many times
with the same input types, such as a training step. A compiled call dispatches one program instead of one per operation,
and compiling gives XLA the whole function to optimize. A generic function such as `energy` runs in both modes, so you
can check it eagerly before you compile it.

How many misses would you expect if the shape changed on every call? In the compiled loop, replace `for _ in 0..100`
with `for length in [1024, 512, 1024, 512]`. Start the loop body with
`let samples = Array::vector(vec![0.5f32; length])?;` and
`let samples = session.place(samples, PlacementOptions::default())?;`. Change the label to
`"compiled, after 4 calls: {} misses, {} hits"`. Compare the counts only, since the new uploads can overlap the timed
calls.

The dispatcher misses twice and hits twice. Both versions fit in its cache. Run again with `[1024, 1025, 1026, 1027]`.
Now each shape is new, so all four calls miss. If this happens in your application, pad the inputs to a few shapes, or
let a compiled function do it with
[`CompilationOptions::with_input_extent_bucketing`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_input_extent_bucketing).

## Further Examples

- [Training a Network on XOR](../training/xor.md) runs a whole training loop eagerly on XLA arrays.
- [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) compiles the same training step and explains
  how the dispatcher of a compiled function selects its programs.
- [Debugging](debugging.md) prints values from inside a compiled function and checks conditions on the device.
- The API reference for [`Session::clear_cache`](../api/ryft_xla/sessions/struct.Session.html#method.clear_cache)
  describes how to empty both caches of a session.
