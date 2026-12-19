# GPU Memory

Device memory is held by arrays, by the temporaries of running programs and by the allocator of each device, which
keeps a pool that it hands buffers out of. This chapter measures what the arrays of a session hold, shows what a
readback leaves on the device and configures the allocator of a GPU client, including whether it reserves its memory up
front. It applies to the XLA backend only and assumes [Sessions and Platforms](sessions-and-platforms.md).

The first program runs on the CPU plugin, which reports no allocator statistics, so it measures arrays instead. The
second program configures the allocator on CUDA and reads its statistics. This guide ran the second one on a DGX Spark
with one NVIDIA GB10 and the CUDA 13.4 runtime libraries.

## Example

The first program needs `ryft` with its `xla` feature:

```toml
{{#include ../../generated/memory-readback.toml}}
```

```rust
{{#include ../../examples/memory/readback.rs:imports}}

{{#include ../../examples/memory/readback.rs:print_live_arrays}}

{{#include ../../examples/memory/readback.rs:main}}
```

On a host whose session uses the CPU plugin, `cargo run` prints:

```text
{{#include ../../examples/memory/readback_output.txt}}
```

## How Device Memory Is Accounted

### Allocator Statistics

[`Session::device_memory_statistics`](../api/ryft_xla/sessions/struct.Session.html#method.device_memory_statistics)
asks the allocator of every device that the session can address. A device reports `None` when its plugin or its
allocator provides no statistics, which is the case for all four devices of the CPU plugin. A device whose allocator
provides them reports a [`MemoryStatistics`](../api/ryft_pjrt/memories/struct.MemoryStatistics.html), whose
`bytes_in_use` counts the bytes in use and whose `pool_bytes` counts the bytes that the allocator holds. Its rustdoc
says that `pool_bytes` can be higher when the allocator keeps a pool, as the best-fit allocator of XLA does. According
to the rustdoc of `device_memory_statistics`, the statistics cover everything on the device, including temporaries and
the arrays of other sessions on the same client, so they tell you whether device memory grows, not which arrays hold
it.

### Live Arrays

[`Session::array_statistics`](../api/ryft_xla/sessions/struct.Session.html#method.array_statistics) counts the arrays
that the session created and that are still alive. An array and its clones share one storage and count once. The count
is always available, and a count that keeps growing over the steps of a loop points to arrays that the loop retains.

A session built with
[`live_array_tracking(true)`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.live_array_tracking) also
describes each live array, so
[`live_array_bytes_by_device`](../api/ryft_xla/sessions/struct.Session.html#method.live_array_bytes_by_device) can total
their bytes per device. The 256 samples of `F32` hold 1024 bytes on device 0. These are the bytes of the array
payloads, so they are a lower bound on what the arrays cost, because an allocator can round buffers up. On a plugin
without allocator statistics, such as the CPU plugin, they are the measurement you have.

### What Survives a Readback

[`copy_to_host`](../api/ryft_xla/arrays/struct.Array.html#method.copy_to_host) waits for the computation that produced
the array, copies its value into a host array and leaves the device array as it was. The output shows the same live
array and the same 1024 bytes after the readback as before it. Reading a value back to print it or check it therefore
frees no device memory.

After `drop(samples)`, the session counts no live arrays and no bytes held by them. The host copy stays usable. Dropping
the last handle ends the lifetime of a logical array. A device buffer can stay in use longer if another array shares it
or a pending computation still needs it. Even after the last use, the allocator can keep the memory in its pool.

In a loop, keep only the arrays that the next step needs, and drop or overwrite the others. To let a compiled function
reuse the buffers of its inputs for its outputs, donate the inputs with
[`with_donation_flags`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_donation_flags).
A donation is skipped when the array has another handle.

To see a clone at work, add `let copy = samples.clone();` before the comment above `drop(samples)`. The last line then
still reports one live array and 1024 bytes. After the last call to `print_live_arrays`, add
`assert_eq!(copy.copy_to_host()?, host);` to check that the clone still holds the original samples.

## Configuring a GPU Allocator

The second program creates a CUDA session whose best-fit allocator grows on demand up to half of the memory of each GPU,
places 64 MiB of samples, reads them back and drops them, and prints the allocator statistics of the first GPU after
each step. It needs `ryft` with its `cuda-13` feature:

```toml
{{#include ../../generated/memory-cuda.toml}}
```

```rust
{{#include ../../examples/memory/cuda.rs:imports}}

{{#include ../../examples/memory/cuda.rs:main}}
```

It needs Linux with an NVIDIA GPU and the CUDA 13 PJRT plugin. On the DGX Spark, `cargo run` printed:

```text
start: in use = 0, held = Some(0)
start: peak in use = Some(0)
placed: in use = 67108864, held = Some(67108864)
placed: peak in use = Some(67108864)
read back: in use = 67108864, held = Some(67108864)
read back: peak in use = Some(67108864)
dropped: in use = 0, held = Some(67108864)
dropped: peak in use = Some(67108864)
```

That run used a fraction of 0.5 in one process, which is the only configuration this guide has run. The rest of this
section describes the other configurations from the source.

### Allocators and Preallocation

[`GpuMemoryAllocator`](../api/ryft_pjrt/clients/enum.GpuMemoryAllocator.html) has three variants:

| Allocator | Behavior |
|---|---|
| `BFC { memory_fraction, preallocate }` | A best-fit allocator with coalescing that reuses freed memory. With `preallocate`, it reserves `memory_fraction` of the GPU memory when the first operation runs. Without it, it grows on demand up to that fraction. |
| `CudaAsync { memory_fraction_to_preallocate }` | A pool on top of `cudaMallocAsync` that grows when it needs to, optionally after preallocating a fraction. It is available on CUDA only. |
| `Platform` | Allocates exactly what each buffer needs and frees it afterward. It is slow and meant for debugging out-of-memory errors. |

The two fields of `BFC` correspond to the `XLA_PYTHON_CLIENT_MEM_FRACTION` and `XLA_PYTHON_CLIENT_PREALLOCATE`
environment variables of JAX. Ryft does not read those variables, so set the fields in code.

Without client options, a CUDA session uses `BFC` with a fraction of 0.75 and no preallocation, so the memory that the
allocator holds stays close to what has been used. The source explains why. The client lives until the process exits,
so a reservation would last as long, and on GPUs that share their memory with the host it would also take that memory
from the rest of the system. The other hardware runs of this guide on the DGX Spark used this default, and XLA logged
that the allocator would use up to 91.27 GiB without reserving it up front. A ROCm session uses the defaults of
[`GpuClientOptions`](../api/ryft_pjrt/clients/struct.GpuClientOptions.html), whose allocator preallocates 0.75 of the
memory. A preallocating allocator holds its fraction even when the process needs less, and the
rustdoc of `BFC` notes that a lower fraction leaves memory for other processes that share the GPU.

[`SessionBuilder::client_options`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.client_options) replaces
those defaults entirely. A `GpuClientOptions` built from `..Default::default()` with no `allocator` of its own
therefore gets the preallocating default of `GpuMemoryAllocator`, 0.75 of the memory, which is why the program sets the
allocator explicitly. Client options also need an explicit platform, because `Platform::Auto` selects among platforms
that take different options. Sessions that ask for equal options share one client, and sessions that ask for different
ones create another client with its own allocator, so decide on one configuration per process.

### Reading the Statistics

The program resets the peaks with
[`clear_device_memory_statistics`](../api/ryft_xla/sessions/struct.Session.html#method.clear_device_memory_statistics),
so that `peak_bytes_in_use` covers only the steps that follow. The reset applies to the devices themselves and affects
every session on the same client. The program prints the statistics after each step. On the GB10, the placement raised
the bytes in use, the pool bytes and the peak from 0 to 67108864, which is exactly the 64 MiB payload. The readback
changed none of them, as the first program showed for the live array bytes. After the `drop`, the bytes in use fell to
0 while the allocator still held 67108864 bytes. The rustdoc of `GpuMemoryAllocator` says that `Platform` is the only
allocator that returns freed memory to the GPU instead of reusing it, and the `BFC` run agrees with it. Dropping the
array lowered the bytes in use but not the pool bytes. This guide has not run `CudaAsync` or `Platform`, a preallocating
`BFC`, or several processes that share one GPU.

## Further Examples

- [`MemoryAnalysis`](../api/ryft_xla/compilation/analysis/struct.MemoryAnalysis.html) estimates the input, output and
  temporary bytes of a compiled program before it runs.
- [`Session::live_arrays`](../api/ryft_xla/sessions/struct.Session.html#method.live_arrays) describes the type and
  placement of each live array, which helps find the arrays behind a growing count.
- [Donating the Model and the State](../compilation/just-in-time-compilation.md#donating-the-model-and-the-state) lets a
  compiled training step reuse the buffers of its inputs.
