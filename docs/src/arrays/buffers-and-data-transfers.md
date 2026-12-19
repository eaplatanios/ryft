# Buffers and Data Transfers

An XLA array holds a handle to each local _buffer_, the device memory that stores part or all of the array. Placing an
array can return while the transfer is still running. Which device did Ryft choose, how long does the storage stay in
use, and when must the host wait?

Run a step twice and watch the live array count change as you place, clone and drop arrays. This example assumes you
have read [Sessions and Platforms](../xla/sessions-and-platforms.md). It uses XLA because the built-in `Array` always
lives in host memory.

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

Run `cargo run` and follow `scale` and `product`. On the CPU, `scale` starts on device 0 but `product` lands on device
1. After the two steps, only `scale` and the final state remain.

```text
{{#include ../../examples/arrays/transfers_output.txt}}
```

Check the first line to see which platform the session selected. With an accelerator feature enabled, a plugin that
fails to load can still leave you on the CPU. The program copies an array to the second device when one is available and
uses the first device otherwise. On a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, it printed
`platform = cuda`, placed every array on device 0 and reported `bytes by device = {0: 40}` after placement.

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

[`Array::from_host_buffer`](../api/ryft_xla/arrays/struct.Array.html#method.from_host_buffer) uploads one array from its
bytes in row-major order. It takes the `ArrayType` separately, along with an optional mesh and sharding, so you do not
need to build a host `Array` first. That is useful when the bytes already exist, for example after reading a file. The
program uploads the same three values as `weights` and asserts that both arrays read back equal. With `None` for the
mesh and the sharding, the upload lands where `session.place` put `weights`, on device 0.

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
each, and the 4 bytes of `scale`, which makes 28. Device 1 holds `moved` and `product`, 12 bytes each. A clone shares
the buffers of the original and counts once. Dropping the last handles to `uploaded`, `moved` and `product` leaves two
live arrays and 16 bytes on device 0.

The byte count measures payloads. Two arrays can share a buffer, which Ryft counts once. In the single-device run,
`moved` and `weights` share storage, which explains why the total is 40 bytes instead of 52. Work in flight may still
hold buffers after the last array handle drops, and an allocator may reserve more memory. See [GPU
Memory](../xla/gpu-memory.md) for how to compare these measurements.

### Running a Compiled Step Twice

The first call to the dispatcher returned by `jit` misses its cache and the second hits it. The dispatcher reuses the
same specialization because the input type stays the same. A miss may still find compiled code in the session cache, as
[Just-In-Time Compilation](../compilation/just-in-time-compilation.md) shows.

Each call moves `state` into `execute` and returns the next state. `with_donation_flags(true)` lets XLA reuse the input
buffer for the output. After two steps, two arrays and 16 bytes are alive, the same as before the loop. That count would
also hold if XLA allocated a new buffer and released the old one.

Rust ownership keeps donation safe. Once `state` moves into `execute`, the program cannot read the old value. A clone
taken before the call could still read it, so Ryft passes an input that has another clone without donating it, as
[`ExecutionArguments`](../api/ryft_xla/execution/struct.ExecutionArguments.html#method.from_arrays_with_donation)
describes.
[`with_donation_flags`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_donation_flags)
takes one flag per input array, here a single `true`.

Try adding `let backup = state.clone();` immediately after `let mut state = weights;` and before the loop. The clone
keeps the original buffer alive, so the final report then shows three live arrays and 28 bytes on device 0. Add
`println!("{}", backup.copy_to_host()?);` after that report to check that the original values are still `[0.5, -1.0,
2.0]`.

## Where the Host Waits

`execute` can return before the device finishes the step, so the arrays it returns may still be waiting for their
values. The program then waits in three ways, each a _host synchronization_ that blocks the calling thread:

| Call | Waits for | Copies to the host |
|---|---|---|
| `state.block_until_ready()` | This array and the execution that produced it | Nothing |
| `session.synchronize()` | All work the session had submitted when the call started | Nothing |
| `state.copy_to_host()` | This array | The elements, as a host `Array` |

For an end-to-end timing, drain earlier work with
[`synchronize`](../api/ryft_xla/sessions/struct.Session.html#method.synchronize) before starting the clock. Call
[`block_until_ready`](../api/ryft_xla/arrays/struct.Array.html#method.block_until_ready) on the result before stopping
the clock. The interval includes dispatch and waiting for the device, with no copy back to the host. Each of the three
calls also reports errors from the work it waited for.

With an XLA array named `loss`, `println!("{loss}")` prints only its type, for example `array(type=f32[])`. To print the
value, use `println!("{}", loss.copy_to_host()?);`. The call to
[`copy_to_host`](../api/ryft_xla/arrays/struct.Array.html#method.copy_to_host) makes the host wait for the loss before
it can submit more work. [Training a Network on XOR](../training/xor.md#what-changes-with-xla) limits that wait by
reading the loss only every 50 steps.

## Further Examples

- [Sessions and Platforms](../xla/sessions-and-platforms.md) selects the platform and gives a session a default device,
  which changes where an upload without a target lands.
- The [transfers](../api/ryft_xla/arrays/transfers/index.html#strategies) module of the API reference describes how Ryft
  moves an array between devices, shardings and memories.
- [`Session::place`](../api/ryft_xla/sessions/struct.Session.html#method.place) documents donation and aliasing for
  placement itself, which can reuse the buffers of an array that moves to another sharding.
