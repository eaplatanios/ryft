# Eager Execution

An XLA array runs each operation as soon as your program applies it. Nothing has to be traced or compiled by hand, so
code that works on reference arrays works on XLA arrays too, and the [XOR tutorial](../training/xor.md) trains its model
this way. Under the surface, every operation is still a compiled XLA program.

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

Each call returns as soon as its work is queued on the device. The program calls `session.synchronize()` to wait for
that work, which is why it can report the time the device took to complete it separately from the time the call took to
return.

### The Eager Dispatch Cache

Compiling on every call would make eager code unusable, so the session keeps an _eager dispatch cache_ in front of its
compilation cache. Its key is the operation with its attributes, the types and shardings of its inputs, and the mesh
that the operation is lowered for. A hit runs the cached program directly, without building or lowering anything. After
100 calls, the two programs were compiled once and found 198 times, two per call after the first.

The 512-sample signal has another input type, so both of its operations miss the cache and compile again, and the counts
rise to 4 misses and 4 compilations. A function that sees many shapes compiles a pair of programs for each of them.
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

On the first call, a mode pays for compilation. On later calls, it pays only for dispatch and for the device work. The
program prints the first call and the mean of the 99 later calls, each as the time to return (dispatch) plus the time
the device took after that (completion). It never copies a result to the host inside the timed calls, so the transfer
back is not part of either number.

One run on an Apple M5 Max, on the CPU platform, with a debug build and a vector of 1,024 `F32` samples, printed the
following, with dispatch first and completion second. The setup line covers creating the session and placing the
samples. Other programs were building on the machine at the time.

```text
setup: 4.8ms
eager: first call 40.6ms + 65.0µs, later calls 77.4µs + 39.2µs
compiled: first call 21.1ms + 76.1µs, later calls 107.0µs + 130.1µs
```

The first calls differ in a way that held in every run. The first eager call compiled two programs, and the first
compiled call compiled one after tracing and lowering the function. In eight runs, the first eager call took between 35
and 48 ms and the first compiled call between 14 and 23 ms, apart from one run whose first eager call took 180 ms.

The later calls do not show a reliable difference for this function. The compiled function dispatches one program per
call and the eager function two, but with only two small operations, the noise of a busy machine was larger than that
difference, and in some runs the compiled calls were the slower ones. Each eager operation pays for its own dispatch, so
a larger step makes more eager dispatches per call, but this guide measured neither a larger step nor a release build.
Measure your own step, with warm-up calls excluded, before you choose a mode for speed.

## Choosing a Mode

Eager execution suits exploration, debugging and code that runs a few times. Compile a function when it runs many times
with the same input types, such as a training step. A compiled call dispatches one program instead of one per operation,
and compiling gives XLA the whole function to optimize. A generic function such as `energy` runs in both modes, so you
can check it eagerly before you compile it.

When input shapes change on every call, neither mode reuses its programs, and both keep compiling. Pad the inputs to a
few shapes, or let a compiled function do it with
[`CompilationOptions::with_input_extent_bucketing`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_input_extent_bucketing).

## Further Examples

- [Training a Network on XOR](../training/xor.md) runs a whole training loop eagerly on XLA arrays.
- [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) compiles the same training step and explains
  how the dispatcher of a compiled function selects its programs.
- [Debugging](debugging.md) prints values from inside a compiled function and checks conditions on the device.
- The API reference for [`Session::clear_cache`](../api/ryft_xla/sessions/struct.Session.html#method.clear_cache)
  describes how to empty both caches of a session.
