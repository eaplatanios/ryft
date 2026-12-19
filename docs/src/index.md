<p class="guide-logo"><img src="theme/logos/ryft.svg" alt="Ryft" width="288" height="119"></p>

# Introduction

Ryft is a Rust framework for numerical computing and machine learning. You write an ordinary generic Rust function.
Ryft can run it on arrays, differentiate it, apply it across a batch, and compile it for a CPU or an accelerator.
No Python runtime is involved.

This page runs one function in two ways. An eager call computes the result on the host as the function executes.
A compiled call hands the same function to XLA, which prepares code once and reuses it for later inputs of the same
shape. By the end, you will have seen both results agree, and you can choose where to go next.

## One Function

The energy of a sampled signal is the sum of its squared samples. For a signal $x$ with samples $x_i$,

$$ E(x) = \sum_i x_i^2 \qquad\text{and}\qquad \frac{\partial E}{\partial x_i} = 2 x_i . $$

For the samples $(-2, 0, 3)$ the energy is $4 + 0 + 9 = 13$ and the gradient is $(-4, 0, 6)$. Both programs below
check these numbers.

The function is the same in both programs. The following excerpt is the whole definition:

```rust
{{#include ../examples/introduction/energy.rs:energy}}
```

The bounds `Mul + Reduce` name the two array operations the body uses. Any type that provides them can be passed in.
A built-in array is one such type. A value that records operations for a compiler is another.

## Two Ways to Run It

Pick the backend you want to try first. A _backend_ is the implementation that carries out the array operations.
Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The built-in `Array` lives in host memory and executes every operation as soon as the function reaches it. This path
needs no native library. Add the following to `Cargo.toml` in an empty project:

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

`cargo run` prints one energy per signal and then how often the dispatcher compiled:

```text
{{#include ../examples/introduction/compiled_output.txt}}
```

Three things differ from the eager call:

- `session.place` uploads a host array to a device that the session manages.
- `compiled.execute` returns a device array while work may still be pending.
- `copy_to_host` waits for the result and brings it back so that Rust can print it.

The second signal has different samples and the same shape, so the compiled code is reused. A signal with four
samples would need a second compilation.

</div>

## Where to Go Next

- [Installation](getting-started/installation.md) sets up a project for either backend and explains what the XLA
  backend downloads.
- [Quickstart](getting-started/quickstart.md) creates arrays, draws random weights and handles an error, and then
  differentiates, batches and compiles one loss function.
- [Training a Network on XOR](training/xor.md) trains a two-layer network with gradient descent on built-in arrays,
  follows one weight through its first update, and then moves the same loop to XLA.
- [The Kernel Language](kernels/kernel-language.md) writes a computation for one block of an array and checks on the
  host how Ryft applies it across the whole array.
- [Sessions and Platforms](xla/sessions-and-platforms.md) shows which platform and devices a session selected and how
  to ask for a specific one.

The API reference for [`differentiate_at`](api/ryft/fn.differentiate_at.html) lists the other derivatives you can
request from the same starting point.
