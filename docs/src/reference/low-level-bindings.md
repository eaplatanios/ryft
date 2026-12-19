# Low-Level Bindings

The XLA backend of Ryft rests on two sets of bindings. `ryft::mlir` builds programs in
[MLIR](https://mlir.llvm.org/docs/LangRef/), and `ryft::pjrt` compiles and runs them through
[PJRT](https://openxla.org/xla/pjrt), the runtime interface of XLA. `ryft::xla` uses both for every compiled function,
and you can call them yourself when you need a program that Ryft does not trace or want to see what the backend does
on your behalf.

This page follows one matrix product through both layers. A StableHLO function multiplies a $2 \times 3$ matrix by a
$3 \times 2$ matrix, the CPU plugin compiles and runs it, and the program checks the four entries on the host. Along the
way it lists which object must stay alive for which call. You need to know Rust lifetimes and matrix multiplication, but
not MLIR or PJRT. To let Ryft lower the program and manage compilation and execution for you, see [Sessions and
Platforms](../xla/sessions-and-platforms.md).

## Example

The only dependency is `ryft` with its `xla` feature, which also exposes `ryft::mlir` and `ryft::pjrt`. The first build
downloads a native library of about 160 MB unless a copy is already cached. The program runs on the CPU.

```toml
{{#include ../../generated/low-level-bindings-stable-hlo-matmul.toml}}
```

```rust
{{#include ../../examples/low_level_bindings/stable_hlo_matmul.rs:imports}}

{{#include ../../examples/low_level_bindings/stable_hlo_matmul.rs:main}}
```

`cargo run` prints the module and the product in row-major order. Look for `contracting_dims = [1] x [0]` on the
`stablehlo.dot_general` line. Those dimensions tell you which entries contribute to the first result, 58.

```text
{{#include ../../examples/low_level_bindings/stable_hlo_matmul_output.txt}}
```

The assertions check the shape of the output buffer and all four entries. The first entry is the dot product of the
first row of the left matrix and the first column of the right matrix, $1 \cdot 7 + 2 \cdot 9 + 3 \cdot 11 = 58$.

The program above is the one this guide checks, and the rest of the page refers to it. The
[`mlir_stable_hlo_matmul`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/mlir/stable_hlo_matmul.rs)
example target of `ryft` builds the same module and checks the same four entries without printing them. It does not
call `plugin.initialize()` and keeps the module and the context until the end of `main`. In a checkout of the
repository, run it with `cargo run -p ryft --example mlir_stable_hlo_matmul`.

## How the Product Reaches the Host

### Building the Function

An _MLIR context_ owns the types, attributes and locations of a program, and MLIR creates each of them once per
context. It is unrelated to the contexts of Ryft's backends. `location`, `f32_type`, the three tensor types, the
block and the module are handles that borrow `context`, so the compiler rejects any use of them after the context is
gone. `unknown_location()` lets the program build operations without a source file and line.

The types record only shapes and element types. `lhs_type` prints as `tensor<2x3xf32>`, the type of the left matrix.
The entries arrive later, as buffers.

The step that starts with “Build `main`” moves ownership several times. `context.block` creates a block whose two
arguments stand for the matrices that a caller will pass, and the printer names them `%arg0` and `%arg1`.
`stable_hlo::dot_general` returns a detached operation that the program owns. `append_operation` moves it into the
block and returns a reference to the inserted operation, so `product.result(0)?` is the value `%0` in the printed
module. `block.try_into()?` moves the block into a region, `func::func` takes that region, and the module body takes
the function. After that step, the module owns everything that the program built.

The dimension numbers say which dimensions `dot_general` sums over. Contracting dimension 1 of the left matrix with
dimension 0 of the right matrix computes

$$ (AB)_{ij} = \sum_{k=0}^{2} A_{ik} B_{kj} , $$

where $A$ is the left matrix, $B$ the right matrix and $i$ and $j$ index the rows and columns of the $2 \times 2$
result. For the first entry, multiply the first row of $A$ by the first column of $B$ and sum the products,
$1 \cdot 7 + 2 \cdot 9 + 3 \cdot 11 = 58$. Both lists of batch dimensions are empty, which is why the printed operation
shows only `contracting_dims = [1] x [0]`.

### Serializing the Module

`module.verify()?` checks the operation types and the structure of the module and returns `false` if MLIR rejects
them. `bytecode()` writes the module into a new `Vec<u8>`, and `Program::Mlir` owns those bytes. Nothing in PJRT
refers back to MLIR, so the program drops the module and the context before it compiles anything.

The module borrows the context, so swapping the two `drop` calls produces this compiler error.

```text
error[E0505]: cannot move out of `context` because it is borrowed
```

### Compiling for the CPU

A PJRT _plugin_ implements the runtime for one platform. `load_cpu_plugin` returns a handle to the CPU plugin, which
the native library links into the program, so it needs no file at run time. `plugin.initialize()?` reports a failed
initialization as an error. Without it, the plugin initializes on first use and panics if that fails.

The _client_ that `plugin.client` creates manages devices, compilation and memory. It does not borrow the plugin. With
`drop(plugin)` right after the client is created, the program prints the same product.

`client.compile` turns the program into a _loaded executable_ for the devices of this client. One replica and one
partition put the whole computation on one device, and `device_ordinal: -1` leaves the choice of that device to the
compiler. `executable.addressable_devices()?` lists the devices that this process can issue work to, and each
`Device` it returns borrows the executable.

### Uploading the Matrices

`client.buffer` copies host bytes into a new device buffer. Its arguments describe the bytes, which are the six
entries of a matrix in row-major order and native byte order, followed by the element type, the shape `[2, 3]` that
matches `tensor<2x3xf32>`, the byte strides, the device and the device layout. `None` for the strides and the layout
selects a dense row-major layout. Passing a device places the buffer in that device's default memory.

The program passes the bytes as a `&[u8]`, and with that type PJRT finishes reading them before `client.buffer`
returns. An `Arc<[u8]>` would instead keep the bytes alive until the transfer completes. The returned buffer belongs
to the client, and its contents may still be in transit when the call returns.

### Launching the Execution

`ExecutionInput::from` wraps each buffer in an `Arc` and leaves donation disabled, so the executable must leave both
inputs unchanged. `ExecutionDeviceInputs` holds the inputs for one device in the order of the arguments of `main`, and
`execute` takes one such list per addressable device. The remaining arguments of `execute` provide output callbacks, a
launch identifier, an execution context, a call location, incarnation identifiers, a single device to run on and
custom options, and this program uses none of them.

`execute` takes ownership of the `device_inputs` vector. Each entry borrows a slice of `inputs` for the call. With
`drop(inputs)` right after the call, the program prints the same product. A small CPU program has usually finished by
the time `execute` returns, so that run does not show what happens when an input is released while a device still reads
it. The example keeps its inputs until the end of `main`.

`execute` returns an `Execution`, which pairs the output buffers with a fence for the whole launch. Dispatch is
asynchronous. `execution.block_until_ready()?` waits until every device finishes and returns the first error of the
launch. The outputs have two levels, one entry per device and one buffer per result of `main`, so the two `let else`
statements check that there is exactly one of each.

### Reading the Product

`product.dimensions()?` reports `[2, 2]`, the shape of the result of `main`. `copy_to_host(None)` starts a copy into a
new host vector and returns an event that owns that vector. `r#await()` blocks until the copy finishes and returns
the 16 bytes. If you drop the event before that, Ryft keeps the vector alive until PJRT has finished writing into it.
`as_chunks::<4>` splits the bytes into the four `F32` entries.

## What Must Outlive Each Call

The table lists each object of the example, what it borrows and the last call that needs it. The borrow checker enforces
every row whose object borrows another. For the host bytes and the copy event, the guarantee comes from the
documentation of [`Client::buffer`](../api/ryft_pjrt/clients/struct.Client.html#method.buffer) and
[`Event`](../api/ryft_pjrt/events/struct.Event.html).

| Object | Created by | Borrows | Needed until |
|---|---|---|---|
| `context` | `Context::new()` | Nothing | Every MLIR object built from it is dropped |
| `module`, types, `block` | `context` | `context` | `bytecode()` returns |
| `program` | `Program::Mlir` | Nothing | `client.compile` returns |
| `plugin` | `load_cpu_plugin()` | Nothing | `plugin.client` returns |
| `client` | `plugin.client` | Nothing | Its executables and buffers are dropped |
| `executable` | `client.compile` | `client` | Its devices are dropped and `execute` returns |
| Host bytes as `&[u8]` | The caller | Nothing | `client.buffer` returns |
| `inputs` | `ExecutionInput::from` | `client` | `execute` returns, as far as Rust requires |
| Output buffers | `execute` | `client` | `copy_to_host` returns, as far as Rust requires |
| Copy event | `copy_to_host` | Nothing | Nothing, because Ryft keeps the destination alive |

For the input and output buffers, the table states only what the types require. The example keeps both until it has
read the product, and the runs on this page do not establish that releasing a buffer earlier is safe while a device
still uses it.

The `client` row shapes how to write a helper that returns a loaded executable. If the helper creates a local client,
the executable would outlive it. Returning `client.compile(&program, &options)` then produces a compiler error.

```text
error[E0515]: cannot return value referencing local variable `client`
```

Create the client in the caller and pass `&client` to the helper, so that the client lives at least as long as
everything compiled with it. `ryft::xla` solves the same problem with a session, which holds the client together with
its compilation cache.

## Further Examples

- The [MLIR README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/README.md) builds a function that
  squares three samples, runs the canonicalizer and shows how a pass removes an unused product.
- The [PJRT README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md) runs that function and
  distinguishes the readiness of one buffer, the completion of a launch and the copy event.
- The [native library README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md) traces
  both bindings into the static library and explains how plugins for accelerators are found.
- The [`dot_general` tests][dot-tests] build a batched matrix product and inspect its batch and contracting dimensions.

[dot-tests]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/src/dialects/stable_hlo/operations/linear_algebra.rs
