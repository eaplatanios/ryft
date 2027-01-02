<p class="guide-logo"><img src="theme/logos/ryft.svg" alt="Ryft" width="288" height="119"></p>

# Introduction

Ryft is a Rust framework for numerical computing and machine learning. You write an ordinary generic Rust function.
Ryft can run it on arrays, differentiate it, apply it across a batch, and compile it for a CPU or an accelerator.
No Python runtime is involved.

This page runs one function in two ways. The Reference backend computes each operation on the host as the function
executes. The XLA backend compiles the whole function for a device and reuses the executable for a second input.

## One Function

The energy of a sampled signal is the sum of its squared samples. For a signal $x$ with samples $x_i$,

$$ E(x) = \sum_i x_i^2 \qquad\text{and}\qquad \frac{\partial E}{\partial x_i} = 2 x_i . $$

For the samples $(-2, 0, 3)$ the energy is $4 + 0 + 9 = 13$ and the gradient is $(-4, 0, 6)$. Both programs check the
energy. The Reference program also checks the gradient. The XLA program changes the samples to $(1, 2, 2)$ and checks
both the new energy and whether the second call reused the executable.

The function is the same in both programs. The following excerpt is the whole definition:

```rust
{{#include ../examples/introduction/energy.rs:energy}}
```

The bounds `Mul + Reduce` name the two array operations the body uses. Any type that provides them can be passed in.
A built-in array is one such type. A value that records operations for a compiler is another.

## Two Ways to Run It

A _backend_ is the implementation that carries out the array operations. [Installation](getting-started/installation.md)
shows how to create a project. Choose a backend below and use its `[dependencies.ryft]` section in `Cargo.toml` and its
complete program in `src/main.rs`. Replace both when switching backends.

<div class="tabs" data-tabs-key="backend">

### Reference

The built-in `Array` lives in host memory and executes every operation as soon as the function reaches it. This path
needs no native library.

```toml
{{#include ../generated/energy-eager.toml}}
```

```rust
{{#include ../examples/introduction/eager.rs:imports}}

{{#include ../examples/introduction/energy.rs:energy}}

{{#include ../examples/introduction/eager.rs:main}}
```

`cargo run` prints the energy and the gradient:

```text
{{#include ../examples/introduction/eager_output.txt}}
```

`differentiate_at(samples).gradient(energy)` did not need a second version of `energy`. Ryft called the same function
with a value that tracks derivatives, which is possible because `energy` only asks for `Mul` and `Reduce`.

### XLA

The XLA backend compiles the function for a device. The `xla` feature of `ryft` adds it. The first build downloads
a native library of about 160 MB unless a copy is already cached, and it needs no GPU.

```toml
{{#include ../generated/energy-compiled.toml}}
```

```rust
{{#include ../examples/introduction/compiled.rs:imports}}

{{#include ../examples/introduction/energy.rs:energy}}

{{#include ../examples/introduction/compiled.rs:main}}
```

`cargo run` prints one energy per signal and the number of misses and hits in the dispatcher's cache:

```text
{{#include ../examples/introduction/compiled_output.txt}}
```

Three things differ from the eager call:

- `session.place` uploads a host array to a device that the session manages.
- `compiled.execute` returns a device array while work may still be pending.
- `copy_to_host` waits for the result and brings it back so that Rust can print it.

The dispatcher looks up an executable by input type. On the first call it has none for `f32[3]`, so it requests a
compilation. On the second call the energy changes to $1 + 4 + 4 = 9$, but the type is still `f32[3]`. The dispatcher
finds the executable and runs it again.

Try appending `0.0` to the second vector and changing the expected counts in the last assertion from `(1, 1)` to
`(2, 0)`. The energy stays at 9. The type changes to `f32[4]`, so the dispatcher misses a second time. The session has
its own cache, so a miss can sometimes reuse work from another dispatcher.

</div>

## Where to Go Next

Start with [Installation](getting-started/installation.md) to set up a project for either backend. Then choose a task.

- **Train and resume a model.** In [Quickstart](getting-started/quickstart.md), differentiate and batch one loss
  function. Follow one weight through its first Adam update in [Training a Network on XOR](training/xor.md). Use
  [Parameter Structures](concepts/parameter-structures.md) to find the weight in the gradient and
  [Optimizers](training/optimizers.md) to see what the next update remembers.
  [Datasets](training/datasets.md) turns examples into batches. [Checkpointing](training/checkpointing.md) and
  [A Complete Training Loop](training/complete-training-loop.md) show how to save the state and verify the first
  update after a restart.
- **Prepare text for training.** [Tokenizing Text and Conversations](training/sequences.md) shows how to turn a prompt
  and its completion into tokens and mark which predictions count toward the loss.
- **Understand how Ryft transforms a function.** Follow `energy` into [Backends and
  Contexts](concepts/backends-and-contexts.md). In [Transforms and Programs](concepts/transforms-and-programs.md), find
  the multiplication and sum in the trace and see which instructions differentiation adds. [Arrays and Array IR
  Values](concepts/arrays-and-array-ir-values.md) explains what a program can carry. [Just-In-Time
  Compilation](compilation/just-in-time-compilation.md) shows which work the next call can reuse.
- **Write a kernel.** Use [The Kernel Language](kernels/kernel-language.md) to describe one block of an array, then
  [run and differentiate the program](kernels/using-kernels-in-programs.md) on the host. To see how a GPU overlaps
  matrix products and data transfers, follow the
  [attention schedule](kernels/mosaic-gpu.md#scheduling-attention-and-its-pullback)
  or [write PTX in Rust](kernels/cuda.md#writing-ptx-in-rust). In [FlashAttention-4](kernels/flash-attention-4.md),
  compare the PTX that two GPU schedules generate for the same attention formulas.
- [Sessions and Platforms](xla/sessions-and-platforms.md) shows which platform and devices a session selected and how
  to ask for a specific one.

The API reference for [`differentiate_at`](api/ryft/fn.differentiate_at.html) lists the other derivatives you can
request from the same starting point.
