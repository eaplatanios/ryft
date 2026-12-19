# Buffers and Data Transfers

An XLA array is a handle to memory on a device. Each device holds its part of the array in a _buffer_, and moving data
between the host and the devices is work that runs alongside your program. This chapter places arrays on the devices of
a session, runs a compiled step twice, and then waits for the result in three different ways. It applies to the XLA
backend only, because a built-in `Array` always lives in host memory.

It assumes you have read [Sessions and Platforms](../xla/sessions-and-platforms.md), which shows how a session selects
its platform and devices. By the end, you can tell which device an array lives on and why, see how many arrays a
session keeps alive, and recognize each place where the host waits for a device.

## Example

The only dependency is `ryft` with its `xla` feature. The first build downloads a native library of about 160 MB unless
a copy is already cached. No accelerator feature is enabled, so the program runs on the CPU, whose plugin provides four
devices:

```toml
{{#include ../../generated/arrays-transfers.toml}}
```

```rust
{{#include ../../examples/arrays/transfers.rs:imports}}

{{#include ../../examples/arrays/transfers.rs:main}}
```

`cargo run` prints the following:

```text
{{#include ../../examples/arrays/transfers_output.txt}}
```

The first line names the selected platform. With an accelerator feature enabled on a host that has that accelerator,
it names that platform instead, and the device lines change with it. The program copies an array to device 1 when the
session has several devices, and to device 0 when it has one, so every array then lives on that one device. On a DGX
Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, it printed `platform = cuda`, placed every array on
device 0 and reported `bytes by device = {0: 40}`. The output below is the CPU run.

## How Arrays Reach a Device

### Placing a Structure

`session.place` takes a _parameterized structure_, a value whose arrays Ryft can visit, such as the tuple
`(weights, scale)` or a model struct with `#[derive(Parameterized)]`. It uploads every host array in the structure in
one call and returns the same structure with each `Array` replaced by an XLA array. The arrays in a structure are its
_leaves_. [`PlacementOptions`](../api/ryft_xla/arrays/placement/struct.PlacementOptions.html) can give the whole
structure one target or give each branch its own.

The upload usually returns before the transfer completes, so the program can keep issuing operations on the returned
arrays. The waits at the end of this chapter cover these transfers as well.

### Uploading Bytes

[`Array::from_host_buffer`](../api/ryft_xla/arrays/struct.Array.html#method.from_host_buffer) uploads one array from
its bytes in row-major order. It takes the `ArrayType` separately, along with an optional mesh and sharding, so you do
not need to build a host `Array` first. That is useful when the bytes already exist, for example after reading a file.
The program uploads the same three values as `weights` and asserts that both arrays read back equal. With `None` for
the mesh and the sharding, the upload lands where `session.place` put `weights`, on device 0.

| | `session.place` | `Array::from_host_buffer` |
|---|---|---|
| Input | A structure of host arrays, XLA arrays or traced values | One array, as a type and its bytes |
| Target | Default device, or per leaf through `PlacementOptions` | Default device, or a mesh and a sharding |
| Also | Moves XLA arrays and donates them on request | Only uploads |

### Committed and Uncommitted Arrays

Neither upload named a device, so Ryft chose device 0 for them, and the output shows them as uncommitted. An array is
_committed_ to its devices when you chose them, as `PlacementOptions::to(target)` does for `moved`. The distinction
decides where an eager operation runs when its inputs live on different devices. `&moved * &scale` multiplies an array
committed to device 1 by an uncommitted scale on device 0. The scale follows the committed input, the multiplication
runs on device 1, and its result is committed there too.

Two arrays committed to different devices do not move. An eager operation on them fails, and the remedy is to place one
of them explicitly. A compiled function runs on the devices it was compiled for and rejects a public input that is
committed elsewhere. [`Array::is_committed`](../api/ryft_xla/arrays/struct.Array.html#method.is_committed) gives the
complete rules. This guide did not run either failure.

## How Long Arrays Live

### Live Array Statistics

A session counts the arrays that it creates.
[`array_statistics`](../api/ryft_xla/sessions/struct.Session.html#method.array_statistics) reports how many are still
alive, and a session built with `live_array_tracking(true)` can also total their bytes on each device through
[`live_array_bytes_by_device`](../api/ryft_xla/sessions/struct.Session.html#method.live_array_bytes_by_device).

After the placements and the multiplication, five arrays are alive. Device 0 holds `weights` and `uploaded`, 12 bytes
each, and the 4 bytes of `scale`, which makes 28. Device 1 holds `moved` and `product`, 12 bytes each. A clone of an
array shares its buffers and counts once, so cloning costs no device memory. Dropping the last handle of an array
releases its buffers, which is why two arrays and 16 bytes remain after the `drop`. The count of live arrays is the
first thing to check when device memory grows from one step of a loop to the next.

### Running a Compiled Step Twice

`jit` compiles the step on its first call and reuses the compiled code on the second, as the output reports. Each call
moves `state` into `execute` and returns the next state. `with_donation_flags(true)` allows XLA to reuse the buffer of
the input for the output, because the program will not read the input again. XLA may also decline, and the host cannot
see which it did, so donation does not change any line of the output. After two steps, two arrays and 16 bytes are
alive, the same as before the loop.

Rust ownership keeps donation safe. Once `state` moves into `execute`, the program cannot read the old value. A clone
taken before the call could still read it, so Ryft passes an input that has another clone without donating it, as
[`ExecutionArguments`](../api/ryft_xla/execution/struct.ExecutionArguments.html#method.from_arrays_with_donation)
describes.
[`with_donation_flags`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_donation_flags)
takes one flag per array of the input, here a single `true`. To see the effect of a clone, add
`let backup = weights.clone();` before the loop. The clone keeps the original buffer alive, so the last line then
reports three live arrays and 28 bytes on device 0, and `backup` still holds `[0.5, -1.0, 2.0]`.

## Where the Host Waits

`execute` can return before the device finishes the step, so the arrays it returns may still be waiting for their
values. The program then waits in three ways, each a _host synchronization_ that blocks the calling thread:

| Call | Waits for | Copies to the host |
|---|---|---|
| `state.block_until_ready()` | This array and the execution that produced it | Nothing |
| `session.synchronize()` | All work the session had submitted when the call started | Nothing |
| `state.copy_to_host()` | This array | The elements, as a host `Array` |

Use [`block_until_ready`](../api/ryft_xla/arrays/struct.Array.html#method.block_until_ready) to measure how long a
step takes on the device without paying for a copy, and
[`synchronize`](../api/ryft_xla/sessions/struct.Session.html#method.synchronize) before the process exits so that no
submitted work is left running. Each of the three calls also returns the errors of the work it waited for.

[`copy_to_host`](../api/ryft_xla/arrays/struct.Array.html#method.copy_to_host) is the one that a training loop most
often triggers by accident. Printing a loss on every step copies it, so the host waits for every step to finish before
it can submit the next one. [Training a Network on XOR](../training/xor.md#what-changes-with-xla) prints only every
fiftieth loss.

## Further Examples

- [Sessions and Platforms](../xla/sessions-and-platforms.md) selects the platform and gives a session a default
  device, which changes where an upload without a target lands.
- The [transfers](../api/ryft_xla/arrays/transfers/index.html#strategies) module of the API reference describes how
  Ryft moves an array between devices, shardings and memories.
- [`Session::place`](../api/ryft_xla/sessions/struct.Session.html#method.place) documents donation and aliasing for
  placement itself, which can reuse the buffers of an array that moves to another sharding.
