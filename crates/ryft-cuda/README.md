<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-cuda-wordmark.svg"
    alt="ryft-cuda" width="400">
</p>

---

<p align="center">
  CUDA Kernel Loading, Compilation, and Execution Support for Ryft
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-cuda"><img
    src="https://img.shields.io/crates/v/ryft-cuda.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-cuda"><img
    src="https://docs.rs/ryft-cuda/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-cuda` lets you run a CUDA kernel on a stream your application already owns. The kernel can come from any compiler
that supplies the code, signature and launch dimensions. You can package these together as a `CudaKernelArtifact` on a
host without CUDA. To launch it, supply the CUDA context, stream and device allocations. Execution requires a CUDA 12.0
or newer driver on 64-bit Linux or Windows.

- [Launch a kernel](#introduction) from cubin, fatbin or PTX bytes with typed arguments on an existing stream.
- [Record a CUDA graph](#direct-cuda-graphs) to replay a fixed sequence of launches with the same bindings.
- [Gather and multiply](#two-gpu-collectives) `BF16` shards on two local devices with `collectives`.
- Pack [MXFP8](#fused-mxfp8-quantization) and [NVFP4](#fused-nvfp4-quantization) inputs for forward and backward
  matrix products with `xla`.
- [Compile a portable kernel](#cutile-compilation) into a cubin and its argument bindings with `cutile`.
- [Schedule a kernel by hand](#ptx-kernels) from Rust, down to warps, barriers and tensor cores, with `ptx`.
- [Embed an artifact in XLA](#xla-integration) with `xla` to run it as part of a Ryft program.

For a step-by-step introduction, read [CUDA][guide-cuda] in the [Ryft guide][guide].

## Introduction

Suppose you want to launch `add_one`, a PTX kernel that adds one to an unsigned integer and writes the result to device
memory. First package the kernel so the launcher knows where to find the entry point, which arguments to expect and how
many threads to start.

Run `cargo add ryft --no-default-features --features cuda` in a Rust project to use the launcher through `ryft::cuda`.
You can run this example without a GPU, the CUDA toolkit, PJRT or XLA. It prints the entry point and the arguments that
a launch must supply, in order.

```rust
use ryft::cuda::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions,
    CudaKernelParameterType, CudaScalarType, Error,
};

fn main() -> Result<(), Error> {
    let ptx = br#"
        .version 8.0
        .target sm_80
        .address_size 64

        .visible .entry add_one(.param .u64 output, .param .u32 input) {
            .reg .u64 address;
            .reg .u32 value;
            ld.param.u64 address, [output];
            ld.param.u32 value, [input];
            add.u32 value, value, 1;
            st.global.u32 [address], value;
            ret;
        }
    "#;

    let abi = CudaKernelAbi::new(
        "example.add_one",
        1,
        [CudaKernelParameterType::DevicePointer, CudaKernelParameterType::Scalar(CudaScalarType::U32)],
    )?;

    let artifact = CudaKernelArtifact::new(
        CudaArtifactFormat::Ptx,
        ptx.to_vec(),
        "add_one",
        "compute_80",
        CudaKernelLaunchDimensions::from_1d(1, 1)?,
        abi,
    )?;

    println!("Kernel: {}", artifact.symbol());
    for (index, parameter) in artifact.abi().parameters().iter().enumerate() {
        println!("Argument {index}: {parameter}");
    }

    Ok(())
}
```

```text
Kernel: add_one
Argument 0: device_pointer
Argument 1: u32
```

The first parameter of `add_one` holds an address. The second holds the number to increment. `CudaKernelAbi` records
that order as a device pointer followed by a `U32` scalar. The name `example.add_one` and version `1` identify the
producer's ABI schema. The launcher looks up the kernel by its PTX symbol `add_one`.

`CudaKernelLaunchDimensions::from_1d(1, 1)` requests one block with one thread. Every thread would write to the same
address, so one thread is enough. For other kernels, choose the grid, block and dynamic shared memory requirements when
you package the cubin, fatbin or PTX bytes with their entry point, target architecture and ABI. You can change the
dimensions later with `with_launch_dimensions` without copying or rehashing the image.

### Launching on an Existing Stream

The [crate documentation][lib] shows how to enqueue a kernel with this signature, wait for it and shut down the
launcher. With `add_one` and an input of `41u32`, the output allocation should contain `42u32` after the wait.

1. Create a `CudaKernelLauncher` with the required `CudaVersion` (e.g., `CudaVersion::CUDA_12_0` or
   `CudaVersion::new(13, 0)?`). The launcher loads the driver dynamically and reuses cached modules and functions across
   launches. It opts into larger per-block dynamic shared memory only when the kernel's combined static and dynamic
   shared memory exceeds the device's default per-block limit.
2. Borrow an existing non-default stream and device allocation with `CudaStream` and `CudaDevicePointer`. Build a
   `CudaKernelLaunch` with the stream and the arguments in ABI order. Use `From` conversions for device pointers and
   typed `CudaScalarValue` arguments. Pass the artifact and frame to the launcher's unsafe `launch` function.
3. Synchronize through the framework that owns the stream before accessing results or releasing allocations. Call
   `clear_context`, `clear_current_context` or `clear` before retiring a context, or `shutdown` before destroying all
   context owners.

### Execution and Ownership

Artifact construction checks the declared metadata. For cubins, Ryft checks the CUDA ELF64 header and requires both
header tables and every file-backed segment and section to fit inside the image. For fatbins, Ryft checks the fatbinary
header and payload size. The producer must still vouch for the code and its actual signature.

The device must meet the target's compute capability requirements. See [NVIDIA's compatibility guide][compatibility].

- Ordinary cubins require the same major version and at least the recorded minor version.
- Ordinary PTX supports forward just-in-time compilation on devices with at least the recorded compute capability.
- Fatbins follow the target architecture declared on their `CudaKernelArtifact`.
- Architecture-specific accelerated targets (suffix `a`) require an exact match. Family targets (suffix `f`) require the
  same major version and at least the recorded minor version. CUDA handles other restricted targets.

The [legacy PTX targets][targets] `sm_101`, `sm_101a` and `sm_101f` refer to `sm_110`, `sm_110a` and `sm_110f`,
respectively. The PTX comparison also recognizes Thor devices that report compute capability 10.1.

Framework integrations must provide an accurate ABI, valid memory extents, access permissions and aliasing, and correct
stream ordering. Keep allocations and external resources alive until GPU completion. This includes a launch that returns
`Error::Submission`, since the driver may have enqueued the kernel before reporting a failure. Retrying it could repeat
its writes. Supported arguments are non-null device pointers, the scalar types in `CudaScalarType` and tensor maps.
Default streams, optional null pointers, other by-value aggregates, cooperative launches, and clusters configured at
launch are outside this API.

Kernels that move tiles with the Tensor Memory Accelerator can take a tensor map by value. Describe the array and its
tiles with `CudaTensorMapLayout` and encode the map with `CudaKernelLauncher::encode_tensor_map` while the context of
the launch is current. The map borrows the array.

A kernel that runs in clusters must fix their shape with the PTX directive `.reqnctapercluster`. Declare the same shape
with `CudaKernelArtifact::with_cluster` to reject a mismatched image or an indivisible grid before anything is enqueued.
Use `CudaKernelLauncher::resources` to compare the registers, spills and shared memory of a loaded kernel with what its
compiler planned for.

### Preparing and Reusing a Launcher

To reduce first-launch latency when you have a launch frame, call `unsafe { launcher.prepare(&artifact, &launch) }?`
once during initialization. It warms the module cache, validates the arguments and uploads the private graph for
eligible shifted inputs. If you only have the artifact and stream, `preload` warms the module cache alone. Neither
function runs kernels or copies device data. Upload is ordered on the stream, so you can launch immediately or
synchronize once to finish setup before timing. Later launches on that stream can use different arguments. Keep the
allocations live through any pending upload, even on error.

Preloading, preparation and launch reject a capturing stream before changing the cache. Exclude capture on other streams
in the context during module loading and unloading, including cleanup from a destructor. Keep modules owned by the
launcher out of caller-owned graphs. These requirements apply across host threads.

The launcher caches modules by context, device, image, symbol and dynamic shared memory size. It limits the number of
modules and total image bytes per context and device. An optional trailing NUL in PTX affects neither cache identity nor
the byte budget. At capacity, the launcher can evict idle modules. A capacity error means it could not make space before
enqueue.

The launcher records a stream event even when CUDA reports a launch error. Once all of a module's stream events
complete, it becomes eligible for eviction. If recording fails, the module stays until explicit cleanup through
`clear_context`, `clear_current_context`, `clear`, `shutdown`, or drop.

Cold module loading and function lookup can synchronize inside the driver. Explicit cleanup can wait for device work and
returns failures to its caller. If destroying a private graph or unloading a module fails, the launcher leaves the
remaining module storage for context teardown. Call `Error::take_cleanup_errors()` after teardown to inspect destructor
failures.

### Direct CUDA Graphs

Use [`CudaKernelGraph::capture`][capture] to repeat a sequence of launches on one explicit stream. In the example, one
kernel gathers values and a second adds them to a running total. Replaying the graph twice lets the second update see
the total written by the first.

Take exclusive control of the stream for capture. Both launch frames must use device memory from its current context.
Managed, peer and host-mapped memory are unsupported. Each kernel must satisfy the ordinary launcher's image, ABI,
memory access and ordering contracts.

Capture prepares private modules and argument storage, records the commands, checks the node count, instantiates the
graph, uploads it and waits on the stream. When a cuTile map needs [input snapshots](#overlapping-inputs-and-outputs),
the graph reserves temporary storage once and records each copy immediately before its kernel. Each replay sees the
latest values, including writes by earlier kernels in the graph. Each supplied launch counts once toward
`kernel_count()`, even if the graph contains several sections and copies for it. The original artifacts and launch
frames can then be released. Clearing the ordinary module cache leaves the graph intact. The XLA provider continues to
use the ordinary launcher and cannot replay this graph.

Each `unsafe { graph.launch() }?` checks the context, stream and allocation identities before enqueuing work. Update
metadata or weights at the same addresses in stream order. The caller must validate the contents, including indirect
indices. Wait with `graph.synchronize()?` before reading results on the host. Capture a replacement graph for new
addresses or changed by-value arguments. Keep both generations alive until the old graph finishes its work.

Call `graph.shutdown()?` with the owning context current before releasing the stream or any allocations. This waits for
pending work, destroys the executable and source graph, releases temporary storage and unloads the modules. A failed
wait leaves that work outstanding and disables replay. Retry the wait or shutdown without resubmitting the commands. A
failed release leaves reclamation to the context owner. If rollback, shutdown or drop cannot confirm completion or
destroy the graph, retain the affected resources through context teardown. Check `Error::take_cleanup_errors()` for
failures during drop.

### Two-GPU Collectives

Run `cargo add ryft --no-default-features --features cuda` to use `ryft::cuda::collectives` for a single-process
all-gather and matrix product. If you depend on `ryft-cuda` directly, enable `collectives` on its own or through either
`cutile` or `xla`.

The provider requires 64-bit Linux and loads CUDA 13, cuBLAS 13 and NCCL 2.10.3 or newer in the 2.x series on first use.
Each GPU needs compute capability 8.0 or newer and peer access to the other. The provider retains both primary contexts
and owns the streams, communication handles and buffers. Run outside other NCCL groups and stream capture. Do not reset
either device while the provider is live.

Each rank supplies a square `BF16` row shard of A and a square `BF16` column shard of B. Both GPUs gather the rows in
device-list order and compute their column shard of A × B in `F32`. With `Overlapped`, each GPU multiplies its own tile
while the gather runs. Only the remote tile depends on the receive event. `Serial` waits for the gather before either
product.

```rust,no_run
use ryft::bf16;
use ryft::cuda::collectives::{CudaAllGatherMatmul, CudaCollectiveSchedule};
use ryft::kernels::KernelPending;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = vec![bf16::ONE; 128 * 128];
    let b = vec![bf16::from_f32(2.0); 128 * 128];
    let mut provider = CudaAllGatherMatmul::new([0, 1], 128)?;
    let inputs = provider.upload([&a, &b], [&b, &a])?;
    provider.submit(inputs, CudaCollectiveSchedule::Overlapped)?.r#await()?;

    let (gathered, product) = provider.download(inputs, 0)?;
    assert_eq!(gathered.len(), 256 * 128);
    assert_eq!(product[0], 256.0);
    provider.shutdown()?;
    Ok(())
}
```

Here `upload([&a, &b], [&b, &a])` gives rank 0 a left shard of ones and a right shard of twos. Rank 1 gets the reverse.
Gathering the left shards stacks 128 rows of ones above 128 rows of twos. Each rank multiplies that `[256, 128]` matrix
by its own `[128, 128]` right shard. The first entry on rank 0 is the sum of 128 products of 1 and 2, or 256. Change the
rank in `download` to 1 and the first entry becomes 128.

One upload can serve repeated submissions. Awaiting publishes both results together. Canceling or dropping the
submission waits and discards both results. A new upload invalidates earlier generations. If completion cannot be
confirmed, discard the provider. It retains the affected resources until process exit. The 30-second progress limit
covers polling after enqueue. It cannot interrupt a vendor call.

### Peer Access in cuTile Kernels

Use the peer launcher when your own cuTile kernel needs data from another GPU. It uses the CUDA driver directly and
requires 64-bit Linux, CUDA 13, NVLink peer access between every pair, virtual memory support and matching compute
capability 10.0 or 10.3. Check the fabric before calling the unsafe constructor and supply only trusted code.

With `cutile`, a `#[kernel]` can read the previous GPU's input with `#[input(peer = local)]` or write a complete result
on the next GPU with `#[output(peer, ...)]`. The group defaults to two devices. Use `#[input(peer = local, ranks = 4)]`
to form a ring in the launcher's device order. Rank zero reads rank three's immutable input and writes rank one's
output. Every output has one writer and becomes available after all kernels finish.

On a pair, add `chunk_elements` to each peer input you want to stage for repeated reads. In this example, each chunk
holds 4,096 elements.

`#[input(peer = left, chunk_elements = 4096, block = [16, 4096], index = [row, 0])]` assigns one producer per row. A
consumer checks the 16 flags for its complete window once. It uses the local copy only if all 16 are ready. Otherwise,
it reads the immutable peer input immediately. For a window that spans parts of several rows, each contiguous run must
contain whole chunks. The consumer checks only the flags for those runs. When staging multiple inputs, it uses copies
only if every required chunk of every input is ready. Each GPU needs an extra copy of each staged input and one
four-byte flag per chunk. Each copy tile and the combined set of flags checked by a consumer must fit in 64 KiB.

#### Gathering Shards

Use `#[input(gather = left)]` to read both shards in rank order. For a larger group, pass the number of GPUs explicitly,
for example `#[input(gather = left, ranks = 4)]`. The leading extent of the result is the shard's leading extent times
the number of GPUs. Each shard must occupy a multiple of 16 bytes. The launcher uploads the local input into its
position in the gathered array. Each submission copies the missing shards before their first use. After completion,
`download` returns the gathered array before the declared outputs on each GPU. Groups of three through eight GPUs
support one such gather without any other peer bindings.

For one unchunked gather, use `Options::with_per_shard_launches(true)` to overlap computation with communication.
`PeerKernel::programs_per_shard()` checks that the parallel grid partitions into equal ranges in rank order and that
each declared gather window stays inside its range's shard. Each GPU starts with its local range while a second stream
copies missing shards. The launcher submits one copy per GPU per round. Each GPU starts with the next rank in
device-list order and wraps around, so each round reads from every source once. Each remaining launch waits only for its
own transfer and can run during the next copy. The gathered array keeps its original rank order.

Use `submit_with_schedule(inputs, CudaCollectiveSchedule::Serial)` to compare the same kernel with all copies issued
first on each GPU. Compilation rejects per-shard launches if it cannot prove that the ranges are independent.

On two GPUs, add `chunk_elements` to a gathered input to copy data while the kernel runs. For instance, you can use
`#[input(gather = left, chunk_elements = 4096, block = [16, 4096], index = [row, 0])]`. Each shard must contain complete
windows. Each chunk in the combined array needs a four-byte flag. The local half starts ready. If a remote window is
late, the same elements are available in the peer's immutable half.

#### Summing Inputs and Replicating Outputs

To read an elementwise sum on two to eight GPUs, use `#[input(sum = counts, ranks = 4)]` with an `I32` or `U32` input
named `counts`. Each load adds the corresponding values across the group modulo 2³². Each GPU receives only its declared
outputs. Use complete, aligned tiles with power-of-two extents. Keep the default partition loads for the summed input.
It must be the only peer binding and requires a common NVSwitch fabric with hardware multicast. The launcher finishes
all local uploads before any GPU reads the multicast mapping.

On the same hardware, use `#[output(multicast, ranks = 4, data_type = U32, shape = [8, 16])]` to give each GPU eight
rows to write. Each store updates those rows on every GPU. After all four GPUs finish, `download` returns the complete
`[32, 16]` array in rank order in that output's slot. Other declared outputs stay local. Each rank must initialize its
entire shard using stores to complete, aligned tiles with power-of-two extents. Only dense `I32` and `U32` shards
occupying a multiple of 16 bytes are supported. The multicast output must be the only peer binding. A kernel cannot read
the output or alias its storage with an input. The launcher keeps each local mapping for readback and uses it only after
all writing grids have completed.

#### Running the Peer Kernel

Pass the local input types to the kernel's `definition` function. Compile the resulting `PeerKernel` with
`Compiler::compile_peer` for the default options or `Compiler::compile_peer_with_options` to supply the same cuTile
settings for all ranks. Use `collectives::CudaPeerKernel` to upload the local arrays, submit work and download results.

Await completion before reading any rank's outputs. Keep all primary contexts free of resets and stream capture until
shutdown. Canceling or dropping a submission drains all ranks and discards their results. If completion is unknown,
discard the session. The launcher retains its allocations and mappings until process exit in that case.

### XLA Integration

Enable `cuda-12` or `cuda-13` on `ryft` to select the corresponding CUDA PJRT plugin. Either feature enables `cuda` and
`xla`, even with default features disabled. To build the adapter without selecting a plugin, enable `cuda` and `xla`
directly.

For ordinary `#[kernel]` calls, the cuTile and Triton compiler bindings supply the CUDA launcher automatically. The
[cuTile example][example] selects the compiler for one compilation. Use `Session::builder().kernel_compiler(binding)` to
select it for the entire session.

Use `ryft::cuda::xla::CudaKernelCustomCallAdapter` to describe an existing artifact as an XLA custom call. For trusted
raw calls and executables restored from bytes, install the handler through `RuntimeExtensions` using
`unsafe { ryft::cuda::xla::runtime_provider() }` or `runtime_provider_with_cache_limits`.

To pass an array as a tensor map, bind the argument with `CudaKernelParameterBinding::TensorMap`. One array can supply
several arguments, for example a tensor map and its address. The adapter documentation lists the supported layouts and
the limits of a call.

For direct execution of an extracted artifact, pass `KernelCustomCall::operation()` to
`CudaKernelCustomCallAdapter::from_custom_call`. Its semantic digest identifies the inputs that a subdivided map reads.
A raw call lacks that identity, so extraction of a map requiring snapshots accepts only two arrays with an unambiguous
destination.

The installer must vouch for the actual code, declared ABI, buffer accesses and CUDA capture requirements of every
program submitted through the session, including hand-built calls and restored executables. Sharing the provider or its
initialized extension grants the recipient the same capability and obligations.

The handler validates and caches each call site's metadata, image and digest at FFI instantiation when PJRT exposes
staged GPU custom calls. Otherwise it validates them on each invocation. Each execution keeps its launcher alive through
completion. The session waits on its execution fences before teardown. Inspect `Error::take_cleanup_errors()` for
destructor failures.

### Fused MXFP8 Quantization

The forward projection `X Wᵀ` needs groups of 32 consecutive values along each row of `X` and `W`. Its gradients need
groups along the columns. Simply transposing the row codes would keep the scales of the original row blocks. On
`sm_100a`, [`Mxfp8Quantizer`][mxfp8] reads each matrix once and computes both encodings independently from the original
values. Each block stores 32 E4M3 elements and one E8M0 scale. The quantizer also packs both orientations of the output
cotangent for the two gradient products.

Compile the [CUDA source][mxfp8-source] (also available as `Mxfp8Quantizer::SOURCE`) without flushing subnormal values.
Enable the `cuda` and `xla` features of `ryft` and use the trusted runtime provider above.

```sh
nvcc -std=c++17 --ptx -arch=sm_100a --ftz=false mxfp8.cu -o mxfp8.ptx
```

```rust
use ryft::cuda::xla::Mxfp8Quantizer;
use ryft::xla::Session;
use ryft::{
    ArrayType, BlockScaleFormat, BlockScaleRule, BlockScaledDotConfiguration, DataType, DotDimensionNumbers,
    ProjectedContext, block_scaled_dot,
};

let ptx = std::fs::read("mxfp8.ptx")?;
let dimensions = DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]);
let format = BlockScaleFormat::mxfp8().with_scale_rule(BlockScaleRule::RoundUp);
let options = BlockScaledDotConfiguration::new(dimensions, format)
    .with_accumulation_type(DataType::BF16)
    .with_quantizer(Mxfp8Quantizer::new(ptx));
let projection = block_scaled_dot::<ProjectedContext<Session, ArrayType>>(options)?;
assert!(projection.configuration().quantized_backward());
```

The default `BlockScaleFormat::mxfp8()` uses the Open Compute Project rule. For example, a block maximum of `1.875`
gives scale `2^-8` and a scaled maximum of `480`, which clips to `448`. The example uses `RoundUp` to double the scale
of just those blocks that would clip. The same maximum then gives scale `2^-7` and code value `240`. Both rules round
elements to nearest, breaking ties toward the even code.

The kernel takes an unpartitioned contiguous `bf16` or `f32` matrix of shape `[1, rows, columns]` with both dimensions
positive multiples of 32. For quantized backward products without a Hadamard transform, the projection can pass `bf16`
matrices directly. The kernel widens each value to `f32` as it reads it, avoiding a full-size copy. Both encodings are
live together, so peak memory still depends on the projection shape and the compiler's buffer reuse. Unsupported shapes,
placements and stochastic rounding use the portable operations. Recompile the PTX when updating the source to include
all three entry points.

Both encodings keep the elements in input order. For a `bf16` matrix with dimensions divisible by 128, the kernel
packs 128 × 128 tiles and writes the scales in the order cuBLASLt reads them. A column-blocked product can then
read the elements and scales directly.

A product that accumulates in `f32`, like each quantized backward product, contracts the packed inputs with cuBLASLt
directly. The product writes its result at the final data type, so a `bf16` cotangent needs no full-size `f32`
intermediate. For `[1, M, K] × [1, N, K] → [1, M, N]`, use positive extents with `K` a multiple of 128 and `N` a
multiple of 8 for `bf16` or 4 for `f32`. When all three extents are multiples of 128, a forward product that requests
`bf16` accumulation and output also uses cuBLASLt. It accumulates in `f32` and writes `bf16`. Other products use
`ScaledDot` with the same packed inputs. The session loads `libcublasLt` when it first executes such a product.
The handler makes the same checks as for the [NVFP4 products](#fused-nvfp4-quantization).

### Fused NVFP4 Quantization

On `sm_100a`, [`Nvfp4Quantizer`][nvfp4] computes block scales, draws ThreeFry samples for stochastic rounding and packs
pairs of elements in one launch after reducing the global maximum. Compile the [CUDA source][nvfp4-source] (also
available as `Nvfp4Quantizer::SOURCE`) without fast math and preserve subnormal values. Enable the `cuda` and `xla`
features of `ryft` and use the resulting PTX with the trusted runtime provider above. Recompile the image when updating
the source so it includes every entry point.

```sh
nvcc -std=c++17 --ptx -arch=sm_100a --ftz=false nvfp4.cu -o nvfp4.ptx
```

```rust
use ryft::cuda::xla::Nvfp4Quantizer;
use ryft::xla::Session;
use ryft::{ArrayType, BlockScaledDotConfiguration, DataType, DotDimensionNumbers, ProjectedContext, block_scaled_dot};

let ptx = std::fs::read("nvfp4.ptx")?;
let dimensions = DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]);
let options = BlockScaledDotConfiguration::nvfp4_training(dimensions)
    .with_accumulation_type(DataType::BF16)
    .with_quantizer(Nvfp4Quantizer::new(ptx));
let projection = block_scaled_dot::<ProjectedContext<Session, ArrayType>>(options)?;
assert!(projection.configuration().stochastic_gradient_rounding());
```

The `bf16` result gives the pullback a `bf16` output cotangent. The quantizer reads each `bf16` activation matrix
twice when differentiating this projection. The first pass reduces the maxima of the original rows and the
Hadamard-transformed columns together. The second recomputes the transform in registers and packs both matrices,
with the contracting dimension last for each product. The pullback retains only the packed transformed activations
and their scales. The same two passes prepare the output cotangent, with a separate rounding draw for each orientation.

The default recipe reproduces the codes, scales and sequential draws of the portable implementation. To round the output
cotangent faster, select [`Nvfp4Recipe::Native`][nvfp4] with `Nvfp4Quantizer::with_recipe`. The stochastic conversion
instruction of `sm_100a` rounds four elements with one ThreeFry word. The packer multiplies by the reciprocal of the
product of the block and global scales. If the reciprocal overflows, dividing by that product keeps small quotients
and signed zeros. Stochastic codes can differ across recipes. Within a recipe, equal states replay the same codes.
Record the recipe with the run and keep it when restarting from a checkpoint.

The native recipe also contracts the packed inputs with cuBLASLt directly. Each product scales and converts its result
in the same call, so it needs no full-size `f32` intermediate. For `[1, M, K] × [1, N, K] → [1, M, N]`, use positive
extents with `K` a multiple of 64 and `N` a multiple of 8 for `bf16` or 4 for `f32`. Other shapes use `ScaledDot` with
the same packed inputs. The paired packer stores block scales in the order the product reads for activations and
cotangents whose dimensions are multiples of 128. The session loads `libcublasLt` when it first executes such a
product. The handler checks that the stream belongs to the current CUDA context, that matrices and scale tiles start
at multiples of 16 bytes and that the global scale factors are aligned for `f32`. Exclude graph capture as for the
packing kernels.

[`Nvfp4Recipe::TransformerEngine`][nvfp4] reproduces the codes, block scales and global scales that Transformer Engine
2.22 produces for a finite `bf16` activation together with its Hadamard transform, with the kernels of the same CUDA
source and without loading the library. It multiplies each element by the reciprocal of the rounded product of its
decoded block scale and the global scale, where the portable recipe divides by both, and it rounds the transformed
matrix to `bf16`. A first kernel reads each tile of 128 × 128 elements once through a tensor map and writes the maxima
of the tile and of its transform. The second packs both orientations with tensor core products of the transform, using
512 threads and most of the shared memory of a multiprocessor. The recipe contracts with cuBLASLt like the native
recipe. It requires whole matrices whose dimensions are multiples of 128 and returns an error otherwise. For stochastic
rounding, the two words of the state supply the seed and offset of the library's Philox generator, as for the
Transformer Engine quantizer, and each block of 16 elements reads one Philox output at the position where the library
draws it. The recipe also packs weights in square tiles of 16 × 16 elements with the library's tile arithmetic, one
block scale per tile and the same codes in both orientations. It rounds `f32` weights to `bf16` first and declares that
precision, like the [Transformer Engine quantizer](#nvfp4-quantization-with-transformer-engine), so a projection that
uses the recipe makes no library call. Blocks along the rows or columns of a matrix without its transform keep the
nearest codes of the other recipes.

The local weight encoder writes both orientations of each square tile and keeps a single scale per tile. With
`parallel_block_scaled_dot`, devices agree on the global maximum before packing their local tiles. They gather
just one orientation and transpose it locally for the input gradient.

Use finite inputs and positive finite global scales. The kernels accept whole device matrices whose dimensions are
multiples of 16. Replicated matrices retain their mesh. Packed outputs vary along the manual axes of the matrix and
the global scale. `BlockScaledDot::call` first aligns its inputs over all varying manual axes, including those of the
key. When calling a quantizer directly, a key varying on an additional axis would introduce variation in deterministic
scales. The portable recipe then falls back to separate operations. The native recipe returns an error when the fused
packer cannot honor its stochastic rounding.

For repeatable gradients across recompilations, keep the device order, sharding, inputs and rounding keys fixed. Set the
following XLA flags before initializing PJRT. The first two request deterministic GPU operations. The third preserves
intermediate rounding through `bf16`. The last disables command buffers for the CUDA runtime provider. These settings do
not guarantee bitwise agreement across GPU or compiler versions.

```sh
export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_exclude_nondeterministic_ops=true \
--xla_allow_excess_precision=false --xla_gpu_enable_command_buffer="
```

### NVFP4 Quantization with Transformer Engine

With the `transformer-engine` feature, [`TransformerEngineQuantizer`][transformer-engine] quantizes with the NVFP4
kernels of NVIDIA [Transformer Engine][transformer-engine-library] 2.22 and contracts with cuBLASLt. The feature
compiles a C++ exception guard, links no library and requires `panic = "unwind"`. A session loads
`libtransformer_engine.so`, which the Python package of Transformer Engine installs, from the path of its runtime
provider when a program first requires it. NVRTC must be on the library search path.

```rust
use ryft::cuda::xla::{TransformerEngineQuantizer, runtime_provider, transformer_engine_runtime_provider};
use ryft::xla::{RuntimeExtensions, Session};
use ryft::{BlockScaledDotConfiguration, DataType, DotDimensionNumbers};

// SAFETY: The caller trusts this library and controls every submitted program.
let engine = unsafe { transformer_engine_runtime_provider("/opt/te/libtransformer_engine.so") };

// SAFETY: The caller submits no kernel images and excludes graph capture.
let cuda = unsafe { runtime_provider() };
let extensions = RuntimeExtensions::new().with_provider(engine)?.with_provider(cuda)?;
let session = Session::builder().client(client).runtime_extensions(extensions).build()?;

let dimensions = DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]);
let options = BlockScaledDotConfiguration::nvfp4_training(dimensions)
    .with_accumulation_type(DataType::BF16)
    .with_quantizer(TransformerEngineQuantizer::new());
```

Transformer Engine rounds `f32` weights to `bf16` before determining the current maximum, including before a maximum
across devices. Both orientations use this maximum. A caller-supplied scale remains unchanged. The quantizer declares
this precision, so the product returns an error if `with_rhs_precision` selects another one. The library accepts whole
device matrices whose dimensions are multiples of 128. With `parallel_block_scaled_dot`, each local weight shard must
satisfy that requirement. Otherwise gather the weights before the product.

The codes and block scales are those of the library and can differ from the portable and native recipes of
`Nvfp4Quantizer`, and `Nvfp4Recipe::TransformerEngine` reproduces them for activations, gradients and weights. For
stochastic rounding, the two words of the state supply the seed and offset of the library's Philox generator. When
calling the quantizer directly, the state may vary only on manual axes on which the matrix varies. Equal states replay
equal codes within this recipe. The quantizer returns an error when the library cannot serve a request. Removing
`with_quantizer` returns the projection to the portable implementation, and building without the feature removes the
bridge.

## cuTile Compilation

Use `ryft::cuda::kernels::cutile` to turn a verified `ryft::kernels` definition into a cubin and its argument bindings.
By default, Ryft lowers the kernel to Tile IR bytecode with NVIDIA's [`cutile-ir`][cutile-ir] crate and invokes the CUDA
toolkit's `tileiras` assembler. You can also [bind a complete PTX entry point](#binding-a-ptx-implementation) to the
same kernel and compile it with `ptxas`. Both paths use the same artifacts and launcher. The cuTile module checks which
kernels it can compile, isolates the tools and records the result in a manifest. It needs no Python, cuTile Python
distribution, XLA, PJRT or MLIR.

Run `cargo add ryft --features cutile` to compile new kernels and restore existing ones. This feature also enables
`cuda` and `xla`, including `ryft::cuda::xla::CuTileCustomCallAdapter` for embedding cuTile artifacts in XLA programs.
Building the crate, validating manifests, and loading or launching precompiled kernels require no toolkit. To compile a
new cubin, use a [compatible assembler installation](#installation-and-identity) on Linux or 64-bit Windows. For
standalone compilation without XLA, use `cargo add ryft-cuda --features cutile` and import `ryft_cuda::kernels::cutile`.

For example, compile a kernel that squares four samples. Set `RYFT_CUTILE_TILEIRAS` to the assembler's path. This
example targets compute capability 12.1 and needs no GPU to compile.

```rust
use ryft::cuda::CudaKernelParameterBinding;
use ryft::cuda::kernels::cutile::{Compiler, Options, Target};
use ryft::kernels::KernelSchedule;
use ryft::{ArrayType, DataType, kernel};

#[kernel]
fn square(
    #[input(data_type = F32, rank = 1)] samples: &ryft::Array,
    #[output(data_type = F32, shape = [samples.shape()[0]])] squares: &mut ryft::Array,
) {
    let values = samples.load();
    squares.store(values * values);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples = ArrayType::new_static(DataType::F32, [4]);
    let definition = square::definition(&samples)?;
    let kernel = definition.verify()?;
    let compiled = kernel.compile(
        &Compiler::from_env(),
        &Target::new(12, 1)?,
        &Options::default(),
        &KernelSchedule::default(),
    )?;
    assert_eq!(compiled.artifact().target_architecture(), "sm_121");
    assert_eq!(
        compiled.arguments(),
        &[
            CudaKernelParameterBinding::Array(0),
            4i32.into(),
            1i32.into(),
            CudaKernelParameterBinding::Array(1),
            4i32.into(),
            1i32.into(),
        ],
    );
    Ok(())
}
```

The two `Array` entries tell the caller where to supply the input and output device pointers. Each pointer is followed
by the array length and element stride. Changing the vector length to eight changes both lengths to eight and leaves
both strides at one.

The lowering follows the pass order of the cuTile Python frontend 1.5.0 because `tileiras` can generate different
machine code even for modules that differ only in what it later removes or merges. In the December 13, 2026 DGX Spark
comparison, 80 of 84 fixtures produced identical code and constant sections with both frontends. The other four were
floating-point minimum and maximum reductions. Propagating NaNs in the reduction itself saved 128 bytes of machine code
in each case. Both implementations passed the same device checks for all four reductions.

### Installation and Identity

Use CUDA 13.3 or newer for local kernels and CUDA 13.5 or newer for peer kernels. Install the toolkit or the matching
`nvidia-cuda-tileiras`, `nvidia-cuda-nvcc` and `nvidia-nvvm` wheels in one Python environment. The assembler looks for
`ptxas` beside it and NVVM in the same installation. On Windows, the toolkit provides `bin\tileiras.exe`,
`bin\ptxas.exe` and `nvvm\bin\x64\nvvm64_40_0.dll`. The wheels place the DLL in `nvidia\cu13\bin\x86_64`. On Linux the
library is in `nvvm/lib64` or `lib`.

Pass the path to `tileiras` to `Compiler::new` to select an installation. For automatic discovery, use
`Compiler::from_env`. It checks `RYFT_CUTILE_TILEIRAS` first and `CUTILE_TILEIRAS_PATH` second. The first override wins
even if the file is missing. If neither is set, the compiler searches active Python and Conda environments, then
`CUDA_TOOLKIT_PATH`, `CUDA_HOME` and `CUDA_PATH` (set by the Windows installer), then the default toolkit directory and
finally `PATH`.

#### Reusing a Compiler Configuration

Admission and compilation read the versions that `tileiras` and `ptxas` report, reject older installations, and record
the observed versions in the manifest together with the SHA-256 digest of `libnvvm`, which reports no version. The
relocatable configuration key includes the schema, the lowering digest, the SHA-256 digests of the installed `tileiras`,
`ptxas`, and `libnvvm` files computed without starting compiler subprocesses, the target, the optimization and launch
hint options, and the scratch bound. The key omits host file paths. Keep the installation stable while a `Compiler` or
any clone is in use. Subsequent probes compare the installed files with the metadata recorded when hashing them.
Compilation checks again before returning the artifact. These checks can detect replacements but cannot make updates
atomic. Construct a new `Compiler` after an update.

`lowering_sha256()` hashes the Rust lowering sources, Tile IR contract, shared kernel analyses and block geometry. It
ignores comments and whitespace between Rust tokens in both the lowering and the shared analyses. The compiler records
this digest in every configuration key. A change to the digest invalidates cuTile manifests and ahead-of-time bindings
and causes a cache miss for schedule measurements. An explicit PTX binding has its own digest covering the source,
symbol, target, logical kernel, peer bindings, launch dimensions and tensor map arguments.

To recreate a binding without an installed compiler, pass the saved configuration key or the key from a restored
manifest's `CompiledKernel::configuration_key()` to `Compiler::from_configuration`. Both configuration and manifest
restoration require an exact match with the current lowering digest.

The configuration key records the persistent worker bound, shard policy and Tile IR options. Pipeline depth, buffering
hints, process deadlines and cancellation leave the key unchanged. When [choosing a schedule][schedules], use the
compiler report and code generation key to skip equivalent candidates. Each tool runs with a search path restricted to
its own directory and a private temporary directory. Local kernels use Tile IR version `13.3` and peer kernels use
version `13.5`.

#### Choosing a Target

The compiler admits Ampere (i.e., `sm_80`, `sm_86`, `sm_87`, and `sm_88`), Ada (i.e., `sm_89`), Hopper (i.e., `sm_90`),
and Blackwell (i.e., `sm_100`, `sm_103`, `sm_110`, `sm_120`, and `sm_121`) targets, validating all target-specific Tile
IR dialect requirements before `tileiras` runs. XLA execution requires a CUDA 12.0 or newer PJRT platform with a
compatible FFI extension. When the compiler binding has device information, it requires an exact match on every
participating device. A caller embedding a cubin directly must arrange that check if needed. The general launcher
applies the [ordinary cubin compatibility rules](#execution-and-ownership).

### Artifact and ABI

The entry function has the `cutile_python_v2` calling convention of the kernels that the cuTile Python frontend exports.
Physical arguments are a pointer followed by every signed `i32` shape component and then every signed `i32` element
stride. Static shapes and strides remain in this ABI, and the function states what the static values imply. Constant
values inside the generated body do not become runtime arguments. A logical rank-0 array uses a physical one-element
array with shape `[1]` and stride `[1]` because a partition view requires a positive rank. The lowering loads and stores
this element and reshapes private scalar values.

An array argument index refers to the canonical kernel parameter order. The execution integration maps read-only
parameters to inputs and writable parameters to results, retaining its ordinary input liveness and alias policy.
Zero-sized external arrays are rejected before compilation because the shared runtime does not admit null CUDA pointers.
A grid with a zero extent over non-empty arrays remains a valid no-op.

#### Overlapping Inputs and Outputs

Within a block, the Tile IR lowering treats all parameters as potentially aliased and uses tokens to order loads after
the last store, atomic update or acquire. A staged producer uses system release after copying its chunk. The consumer
uses system acquire before reading it. Tokens alone provide no ordering between blocks.

A store through the Tensor Memory Accelerator bypasses the first level cache, and `tileiras` 13.3 does not invalidate
that cache before a later load. The lowering therefore disables the accelerator for each store whose parameter a later
load can read, including a load in the next iteration of a loop or sequential grid axis. Other stores keep it.

The threads of a block share the elements of a tile. If a kernel loads a tile through element pointers and stores to the
same elements again, one thread can overwrite an element before another thread has loaded it. The block needs a barrier
in between, which `tileiras` 13.3 omits for some tile shapes (e.g., 8x8, 16x4 and 32x2) in two cases:

- The kernel moves the loaded elements to other positions (e.g., with a transpose).
- The tile has fewer elements than the 128 threads of the block, and the kernel combines the loaded elements with row
  or column reductions, with a scan or with a matrix product that depends on them (e.g., to normalize a tile in place).

For every parameter that it can store to, the lowering therefore loads such a tile through a view that starts at the
tile. On a DGX Spark, this made transposes no slower and in-place updates with row sums 1.4 to 2.6 times slower for
tiles of 4x4, 8x8 and 16x4 elements. Tiles of at least 128 elements avoid that cost. Other updates, reductions and
matrix products keep element pointers.

When the compiler splits a whole-array map across blocks, the direct launcher and graph capture compare the device
address ranges of the output and each input. Read-only inputs may overlap freely. Disjoint buffers and exact in-place
updates require no extra device work. XLA already manages functional buffers and their declared aliases.

For example, if the output starts one element into the input, another block could overwrite a value before it is read.
Ryft normally copies the full input to temporary storage and launches the kernel against that copy. For large maps with
one read-only input and one write-only output of equal element width, Ryft can instead process four contiguous sections
on the same stream. A right shift starts at the end and a left shift starts at the beginning, so each section leaves the
remaining inputs intact. Sections reuse one temporary buffer. When the shift is at least one section wide, each section
can read its input directly.

For shorter shifts in device memory owned by the current context, the launcher can submit all four copies and kernels in
one CUDA graph launch. It creates the graph on first use and updates the nodes for each new set of arguments, including
a change in shift direction. The graph belongs to the kernel and stream until its completion event retires. The launcher
retains both graphs when alternating between two synchronized streams. Additional streams and module eviction can retire
idle graphs. Device buffers only need to outlive their own asynchronous work.

The graph allocates temporary storage before the first copy and frees it after the last kernel. CUDA can reuse the
backing memory across stream waits without changing the application's memory pool settings. The separate [CUDA graph
memory pool][graph-memory] can retain memory after graph destruction. If the required graph operations are unavailable
or a launch needs more storage than the graph provides, the launcher issues the ordered copies and kernels directly.

Temporary copies require stream-ordered allocation. Keep conflicting submissions off the stream until the launcher has
enqueued all copies and sections. Use the artifact from `CompiledKernel` so the runtime has the array bounds. A raw
cubin and flattened ABI alone lack that information. Use a single virtual mapping of any shared storage because distinct
device addresses can conceal physical aliases. For explicit grids, the caller still controls the partition and must
order conflicting accesses across blocks.

#### Tuning the Launch

Dense row-major storage has no internal element aliases. Every Tile IR program assumes that its arrays start at
multiples of 16 bytes, because the assembler only copies tiles in bulk from and to aligned arrays. Buffers from XLA and
CUDA allocations qualify. Direct launches and command buffers return an error for any other pointer, so copy a subview
that starts at an arbitrary element to an aligned allocation first.

CUDA Tile uses launch block dimensions `(1,1,1)`. The assembler chooses the physical thread allocation, optionally
guided by `Options::with_worker_warps` and `Options::with_occupancy`. Use `Options::with_remarks(true)` to keep its
optimization remarks, and read them with `CompiledKernel::remarks` to learn which tiles it copies in bulk and which
instructions compute the matrix products.

Use `Options::with_static_shapes(true)` to encode the verified dimensions directly in tensor views. The physical
argument list stays the same. Use `Options::with_cluster_size(Some(2))` to request two cooperating thread blocks per
logical tile block on compute capability 9.0 or newer. Check the assembler's choice before relying on a particular
resource allocation.

For an explicit non-empty grid without staged transfers, `KernelSchedule::with_persistent_workers` caps the number of
blocks in each launch. Each block visits its original logical programs in cyclic order. For example, four workers
processing six programs visit `[0, 4]`, `[1, 5]`, `[2]` and `[3]`. Per-shard launches add a final signed `i32` argument
that gives the first logical program index in the shard. Check `compiled.artifact().launch_dimensions().grid()` for the
actual block count.

Use `#[kernel(extension = TileIntrinsic)]` with `fma(left, right, addend)` for a single rounded `F32` operation or
`mma(left, right, accumulator)` for `F16` or `BF16` matrices with native `F32` accumulation. The helpers live in
`ryft::cuda::kernels::cutile`. The compiler checks the types and effects of custom `CuTileExtension` implementations
before emitting the same instructions.

For matrix products, `#[unroll(2)]` on a reduction loop exposes two consecutive tile products per iteration and keeps
their additions in order. An odd number of tiles leaves a final iteration with just one product. Try
`Options::with_occupancy(Some(2))` to request two resident blocks per multiprocessor. If copying an output tile competes
with the inputs for shared memory, `Options::with_tma_stores(false)` disables the Tensor Memory Accelerator for ordinary
partition stores. Loads and publication flags are unaffected. A kernel that adds to an output in every step can avoid
the loads with `accumulate`, or keep the sum in a local value and store it once.

CUDA limits each thread to 512 KiB of local memory, which holds the values that do not fit in registers. `tileiras` 13.3
exceeds this limit without an error for some large tiles (e.g., for `x.load() + sums.broadcast([128, 128], [0])` with
the row sums of a second 128x128 tile). CUDA rejects every launch of such a kernel, so Ryft returns an error with the
required size when it first loads the kernel. Use smaller tiles, load one of the arrays with
`Options::with_pointer_loads`, or request `Options::with_worker_warps(Some(8))`. On a DGX Spark,
each of them reduced the local memory of these kernels to less than 16 KiB.

With `grid(row = grouped(rows, 2), column = columns)`, consecutive blocks can reuse the right tile across two rows. For
a kernel whose first two parameters are the left and right matrices, `Options::with_pointer_loads([1])` asks cuTile to
load the right matrix through element pointers. The left tile remains eligible for a partition load. This gives the
assembler a choice of copy instructions that can overlap with independent products. Measure each combination on the
target device. The compiler can choose a different occupancy, and larger groups can increase register pressure.

#### Binding a PTX Implementation

The `cutile::blackwell` module helps build explicit PTX implementations. `Warps::compute` supports warp matrix
instructions on `sm_100`, `sm_120` and `sm_121` with `F16` or `BF16` inputs and `F32` accumulation. `Warps::MATRIX` uses
a separate issuer and copy warp for `sm_100a` tensor-memory pipelines. `Ring` manages shared tile offsets and completion
barriers. Choose the layout, operand precision, synchronization and schedule for the target device.

To use a hand-written kernel, build a `CudaKernelArtifact` with `CudaArtifactFormat::Ptx`, the bytes from
`include_bytes!("kernel.ptx")`, the entry symbol, target, launch dimensions and the ABI derived by `PtxKernel::abi`. A
per-shard entry can request tensor maps for read-only `F16`, `BF16` or `F32` matrices. Create one map per transfer with
`PtxTensorMap::new(parameter, [rows, columns])`. The launcher supplies the map pointers in declaration order immediately
before the shard offset.

Before calling unsafe `PtxKernel::bind` for local execution or `PtxKernel::bind_peer` for a peer definition, check the
implementation against the entire kernel definition. A matching signature alone cannot establish that the implementation
respects the declared ABI, memory accesses, alignment, synchronization and numerical semantics for every admitted input.
If the entry assumes aligned pointers, declare the alignment with `CudaKernelArtifact::with_pointer_alignment` before
binding, so that launches check it. If the launcher must copy an overlapping input, its temporary storage supports
alignments up to 256 bytes.

Pass the binding to `Options::with_ptx`. Keep Tile IR as a separate candidate for qualification and tuning in case the
device lacks the required instructions or another schedule performs better. To restore the native artifact, pass the
same binding to `from_manifest_with_ptx`.

#### Restoring an Artifact

Manifest restoration derives logical parameter types from the supplied verified kernel. It reconstructs the physical
ABI, admission and emitted Tile IR or PTX, then checks the semantic identity, source digest, producer metadata, launch
dimensions, shared memory size, cubin size and digest, and ELF architecture against the manifest and image. The manifest
is specific to Ryft's cuTile compiler. Native execution still requires a trusted producer.

### Compiler Process

Ryft runs `tileiras` or `ptxas` in a fresh temporary directory inside a Unix process group or a Windows Job Object.
Cancellation, timeout or excess diagnostic output terminates the compiler and its descendants. Ryft stops any remaining
descendants on compiler exit. The deadline includes installation probes and output validation. Blocking system calls,
lowering and cleanup can delay error reporting. Tool errors retain partial stdout and stderr. A failed invocation
publishes no artifact. Manifest validation is portable.

### Portable Subset

Admission checks the verified kernel and its operation and target capability contracts before starting the compiler.
An [unsupported operation][diagnostics] can identify the failing instruction and its source, including calls to inline
helpers. Parameters require non-empty, unsharded, static dense device arrays. An empty launch grid is valid.
Intermediate values may carry local manual sharding. Default `f32` dot precision permits TensorFloat-32 on GPU under
the core contract. An addition or subtraction can fuse with an elementwise floating-point product when no other live
operation uses that product. A fused result rounds once, so an intermediate product can avoid overflow or loss of
precision.

In a loop, `total += left.dot::<f32>(right)` can use the previous total as the matrix accumulator. This lets the
assembler keep the sum in tensor memory across iterations and can change rounding. A product with another live use or an
intervening conversion keeps its own accumulator. Scaling the total before the addition also keeps the product separate.

The compiler accepts tiles with up to four axes and 1,048,576 elements after padding. When the grid has no axes, the
compiler splits eligible maps larger than 4,096 padded elements into blocks of at most 1,024 elements. It fills the
contiguous dimensions first and masks the last partial block along each axis. All parameters must be whole arrays of the
same shape. The body must end with its only write. It may contain direct reads, negation, absolute value, addition,
subtraction, multiplication, bitwise operations, shifts and leading zero counts. Transformed references, constants in
the program and operations that mix elements keep the original partition. Large unsplit tiles can exceed the compiler
timeout.

For example, the bitwise complement of a `[1024, 1024]` array of `i64` values compiles as 1,024 blocks, each processing
one row. The kernel still takes full arrays. An explicit grid gives the caller control of the partition.

| Area       | Operations and limits                                                                                   |
|------------|---------------------------------------------------------------------------------------------------------|
| Values     | Boolean, `I8`/`U8`, `I16`/`U16`, `I32`/`U32`, `I64`/`U64`.                                              |
| Floats     | `F8E4M3FN`/`F8E5M2` on `sm_90`+, `F16`/`BF16`, `F32`/`F64`.                                             |
| Arithmetic | Add, subtract, saturating subtract, multiply, total integer/float divide/remainder, negate, abs, sign.  |
| Math       | Pow, sqrt, rsqrt, sin, cos, tan, tanh, atan2, exp, expm1, log, ln1p, log-add-exp, logistic, clamp.      |
| Rounding   | Floor, ceil, and round to the nearest integer with ties to even or away from zero.                      |
| Logic      | Bitwise/logical not, and, or, xor, min/max, comparisons, and select.                                    |
| Bits       | Integer left, logical right and arithmetic right shifts, and leading zero counts.                       |
| Shape      | Power-of-two and unit axis reshape, ordered/permuted broadcast, transpose, numeric/saturating casts.    |
| Blocks     | Slices, including strided ones, and concatenations with up to 16 aligned blocks per axis.               |
| Reduction  | Sum, product, minimum, maximum, any, all, `F32` `argmax`/`argmin` with `I32` indices, inclusive scans.  |
| Dot        | Batched and transposed 1D/2D/3D dots with default `F32` and `FP8`/`F16`/`BF16`/`TF32`/`F64` algorithms. |
| References | Read, write, swap, add/atomic add update with `bf16` on `sm_90`+, tile load/store, and masked accesses. |
| Control    | Static grids, bounded loops with scalar predicates, and conditionals over arrays/dimensions/references. |

`argmax` supports any non-empty axis whose indices fit in `I32`. It returns the index of the first NaN when one is
present, otherwise the lowest index of a maximum. Positive and negative zero tie and padding never participates.
`argmin` follows the same rules for a minimum.
Inclusive scans work in both directions. Floating-point sum scans use negative zero as the identity so a leading
negative zero keeps its sign, including at the end of a reverse scan. Floating-point minimum and maximum scans and
reductions over one or more axes propagate NaNs and return a canonical quiet NaN. An empty list of reduction axes
preserves the input unchanged. The [paged attention example][decoder] uses `BF16` inputs and requests `F32` accumulation
explicitly for both matrix products.

Shift amounts are unsigned. An amount of at least the bit width returns zero, or copies of the sign bit for an
arithmetic right shift.

Tile IR extracts blocks with a power-of-two extent that start at a multiple of that extent. A slice of such a range
takes one block. Other slices and concatenations join smaller blocks, and the compiler rejects an axis that needs more
than 16 of them. For example, a slice of 16 elements that starts at index 1 joins 16 blocks of one element, and a slice
of 17 elements from there is rejected.

Dynamic reference indexing selects a position relative to the current view, including after a unit-stride slice. A
negative index adds the axis extent once, then the index is clamped to the view's bounds. For example, choosing row `-1`
of an `inout` cache of shape `[3, 6]` selects the last row. Two width-four tile stores write six elements of that row.
The second store skips its last two lanes. A transformed view's `window_mask()` reflects the valid part of the original
window.

Overlapping tile writes can use `atomic_accumulate`. Each valid element receives a device-scoped atomic addition,
ordered with the program's other atomic additions. This supports `I32`, `U32`, `I64`, `U64`, `F16`, `F32` and `F64`, and
`BF16` on `sm_90` or newer. For `F32`, cuTile uses compare-and-swap to preserve subnormal operands and results. Large
tiles use groups of at most 512 elements. Within a group, only elements whose comparisons failed retry.

Use `reduce_sum` when an `F32` read-write parameter receives only reductions, the order of additions is immaterial and
subnormals may flush to zero. cuTile uses a native view reduction for complete, aligned partition tiles and masked
pointer additions for other windows. Both operations skip elements outside the window.

The compiler promotes statically shaped, unaliased private scratch in the entry region to local tiles. It accepts whole
reads and writes of dense row-major `F16`, `BF16` and `F32` device arrays without sharding, with alignment up to 16
bytes and the same tile limits as other arrays. A copy from an in-bounds read-only parameter window can select static
indices or unit-stride slices. The compiler applies the selections with the original strides at issue and publishes the
snapshot at the matching wait. It masks padding and makes no guarantee of hardware overlap. It declines promotion for
scratch views, nested uses or effects beyond structured reference state. It rejects explicit scratch byte budgets
because the compiler cannot certify its physical allocation.

For `while index < limit` with a scalar `U32` index that starts at zero and increases by one, a loop-invariant `U32`
limit lets cuTile use the smaller of the limit and the iteration bound as the native loop end. The index stays below the
bound in the body, which can prove that a tile load needs no runtime check.

Tile coordinates use checked scalar dimension conversion. The compiler can prove the bounds from the element type, a
constant or the range of a loop counter. It also accepts `step * stride + offset` with constant `i64` coefficients when
the product and sum both fit at each end of the range. The proof accounts for an optional upper clamp after the
arithmetic. The compiler rejects unproved conversions and standalone assertions because native code cannot reliably
propagate failure. With `Options::with_clamped_indices(true)`, it limits an unproved coordinate to its valid range
instead of rejecting it. An invalid coordinate then selects a different tile without an error. XLA preserves ordered
assertion tokens even for proved conversions. These tokens do not consume CUDA kernel arguments.

Barriers, target extensions, and block-scaled dots remain outside this subset.

#### Device Verification

On December 13, 2026, the DGX Spark (`sm_121`) ran the cuTile suite with `tileiras` 13.3.36 and the CUDA 13 PJRT plugin.
Device readback matched the host oracles, including the `FP8` overflow conversions, special values of `Pow`, `Logistic`,
`I32` to Boolean conversion and atomic `F32` parallel sum. The three `F32` dot probes retained the `FP32` product at
every position. The suite also covered partial tiles, read-write aliases, repeated inputs, a local manual shard map and
execution after reloading a serialized program. Other admitted targets still need device qualification.

The physical ABI and indexing follow NVIDIA's [compilation and export documentation][export],
[CUDA Tile launch contract][launch], and [cuTile data model][data].

## PTX Kernels

Write CUDA kernels in Rust, at the level of PTX instructions. The `ptx` feature generates PTX and does not load PTX
files. To launch a PTX file, see the [introduction](#introduction).

With cuTile, a kernel says what to compute and the compiler chooses the schedule. Use `ryft::cuda::kernels::ptx` when
you need to choose it yourself, for example to overlap copies, matrix products and scalar work in different warps of a
block. An ordinary Rust closure records values, branches, loops and barriers. Ryft checks the complete program and
prints PTX in the recorded order. The two modules share the artifacts and the launcher but not the kernel definitions.
Prefer cuTile unless you have measured that its schedule limits your kernel.

Run `cargo add ryft --no-default-features --features ptx` to use `cuda` without XLA. The targets are `sm_100a`, which
includes the B200, and `sm_121`, the GPU of a DGX Spark. Both multiply matrices in registers, but only the first one
has tensor memory. Printing the PTX of a kernel needs no GPU and no toolkit. The following kernel squares 32 samples
in the threads of one warp.

```rust
use ryft::cuda::kernels::ptx::{Error, KernelSignature, Program, SpecialRegister, Target, WarpLayout};

fn main() -> Result<(), Error> {
    let mut signature = KernelSignature::new("square");
    let samples = signature.pointer::<f32>("samples", 4);
    let squares = signature.pointer::<f32>("squares", 4);

    let program = Program::trace(&signature, &WarpLayout::uniform(1), |k| {
        let thread = k.special(SpecialRegister::ThreadIndex);
        let sample = k.parameter(samples).offset(thread).load();
        k.parameter(squares).offset(thread).store(sample * sample);
        Ok(())
    })?;

    let ptx = program.verify(Target::Sm100a)?.emit(None)?;
    println!("{}", ptx.text());
    Ok(())
}
```

To launch a kernel, pass the verified program and its grid to `Assembler::assemble`. It runs `ptxas` (tested with CUDA
13.2 and 13.4) and returns an `AssembledKernel`. Its `artifact()` is a `CudaKernelArtifact` whose arguments follow the
order of the signature. Set `RYFT_PTXAS` to select the binary. The caller creates the CUDA context, the stream and the
device memory, passes them in a `CudaKernelLaunch` and calls the unsafe functions `CudaKernelLauncher::launch` and
`shutdown`, as the [Gram matrix example][ptx-example] does. [`ptx::Device`][ptx-device] can own the context, stream and
allocations for you. The example introduces roles, transaction barriers and tensor memory. The API reference explains
how to [inspect and tune][ptx-tuning] a kernel and lists the [limits][ptx-limits] of the module and what it does not
check.

The [FlashAttention-4 tour][flash-attention-4] supplies three verified portable kernels to
[`ptx::attention`][ptx-schedules]. `Workload::lower` checks the definitions against the selected schedule. Inspect
`LoweredPass::programs` before calling `assemble` to build those same programs. `Kernels::run` runs one pass.
For repeated measurements, use `Kernels::prepare` and capture the graph once. Execution requires trusted assembler
output and exclusive use of the stream. The tour derives the gradients by default. Add `-- --compare` to compare
the emitted PTX with explicit gradients on either target. The `ptx` feature of `ryft` includes this support.
With `ryft-cuda` alone, also enable `kernels`.

From a Ryft checkout, inspect the handwritten PTX control with the following command. Set `FORMULAS=derived`
to use the tour's pullbacks. The [benchmark guide][attention-benchmark] covers shared inputs, padding on B200,
the two GPU schedules and how to measure a graph replay.

```sh
cargo bench --locked -p ryft-cuda --features ptx,kernels --bench flash_attention_4
```

The schedules adapt FlashAttention-4 4.0.0b45. See the
[BSD 3-Clause license][attention-license] and [changes to the original kernels][attention-changes].

[attention-license]: https://docs.rs/crate/ryft-cuda/latest/source/src/kernels/ptx/attention/LICENSE-FLASH-ATTENTION-4
[attention-changes]:
  https://docs.rs/crate/ryft-cuda/latest/source/src/kernels/ptx/attention/DIFFERENCES-FLASH-ATTENTION-4.md

## Verification

Run the following checks from a Ryft checkout. Portable unit tests exercise the real driver adapter through function
pointer stubs, the bootstrap resolver, artifact validation, the layout of every scalar argument, and cache concurrency
and cleanup failures.

```sh
cargo test -p ryft-cuda --lib
cargo test -p ryft-cuda --features cutile --lib
cargo test -p ryft-cuda --features cutile,xla --lib xla::
cargo test -p ryft-cuda --features ptx,kernels --lib kernels::ptx::
cargo test -p ryft-cuda --features cutile,xla --doc
cargo test -p ryft-cuda --features ptx,kernels --doc
cargo clippy -p ryft-cuda --all-targets --features cutile,xla --no-deps -- -D warnings
cargo clippy -p ryft-cuda --all-targets --features ptx,kernels --no-deps -- -D warnings
cargo +nightly fmt -p ryft-cuda --check
```

To test discovery, assembly and manifest restoration with an installed toolkit on Linux or Windows, run this test. It
targets `sm_100` and `sm_121`, checks that a matrix product uses bulk copies and the tensor cores, and requires no GPU.

```sh
cargo test -p ryft-cuda --features cutile --lib test_compiler_compile_installed_toolchain -- --ignored
```

On Linux, the ordinary unit suite also exercises real CUDA execution when a CUDA 12.0 or newer driver and an Ampere or
newer NVIDIA GPU (i.e., compute capability 8.0+) are available. Missing prerequisites skip those cases with a message.
Unexpected driver errors and incorrect results fail. The cubin case additionally needs `nvcc` and skips if its default
path `/usr/local/cuda/bin/nvcc` is absent. An invalid explicit `CUDA_NVCC` override fails the cubin test. PTX cases do
not require the toolkit. These tests verify output and completion, larger shared memory launches, cache reuse, context
cleanup, and preservation of graph capture when a launch is rejected.

Select the real driver cases and show their prerequisite messages with the following command.

```sh
timeout 600 cargo test -p ryft-cuda --lib _gpu -- --nocapture
```

To compare ordinary launches, a captured gather followed by an ordinary update, and a two-kernel graph on Linux, set
`RYFT_CUTILE_TILEIRAS` to the path of the compatible Tile IR assembler. This opt-in test changes the selected rows,
weights and device addresses, checks the state after each timed replay, and exercises graph cleanup with work
outstanding.

```sh
timeout 600 cargo test --locked -p ryft-cuda --features cutile --lib \
  graphs::tests::test_cuda_kernel_graph_launch_gpu -- --exact --ignored --nocapture --test-threads=1
```

With the same assembler, the following test compares rounding, log-add-exp, shifts, leading zero counts, `argmin`,
slices and concatenations with the host interpreter.

```sh
timeout 600 cargo test --locked -p ryft-cuda --features cutile --lib \
  kernels::cutile::lowering::tests::test_lowering_array_gpu -- --exact --ignored --nocapture
```

The next test repeatedly stores tiles and loads them again through element pointers and narrower tiles. It compares the
results with exact sums.

```sh
timeout 600 cargo test --locked -p ryft-cuda --features cutile --lib \
  kernels::cutile::lowering::tests::test_lowering_stored_tiles_gpu -- --exact --ignored --nocapture
```

The last test updates tiles of an output in place through element pointers, with transposes and with column sums, and
compares the results with the host interpreter.

```sh
timeout 600 cargo test --locked -p ryft-cuda --features cutile --lib \
  kernels::cutile::lowering::tests::test_lowering_rearranged_windows_gpu -- --exact --ignored --nocapture
```

Two [graphs](#direct-cuda-graphs) that snapshot the same overlapping inputs can replay at different speeds because each
capture reserves its own scratch storage. To compare builds, capture fresh pairs in both orders across several
processes. Vary replay order independently, warm up each graph and give each capture's median equal weight. Use pairs
from the same build to gauge placement effects. Measure ordinary launches with and without live graphs separately, since
a graph can keep the application's memory pool warm across stream waits.

On the CUDA 13 DGX Spark, select the plugin before running XLA and cuTile execution tests. Set `CUDA_NVCC` to the pinned
compiler for the real driver cubin test above.

```sh
RYFT_TEST_EXECUTION_PLATFORM=cuda-13 \
  cargo test -p ryft-cuda --features cutile,cuda-13 --lib xla::
RYFT_TEST_EXECUTION_PLATFORM=cuda-13 RYFT_PJRT_RUN_CUTILE_KERNELS=1 \
  RYFT_CUTILE_TILEIRAS="$HOME/venvs/ryft-cutile/lib/python3.12/site-packages/nvidia/cu13/bin/tileiras" \
  cargo test -p ryft-cuda --features cutile,cuda-13 --lib kernels::cutile::xla:: -- --test-threads=1
```

[guide]: https://platanios.ai/ryft/
[guide-cuda]: https://platanios.ai/ryft/kernels/cuda.html
[lib]: https://docs.rs/crate/ryft-cuda/latest/source/src/lib.rs
[mxfp8]: https://docs.rs/crate/ryft-cuda/latest/source/src/xla/mxfp8.rs
[mxfp8-source]: https://docs.rs/crate/ryft-cuda/latest/source/src/xla/mxfp8.cu
[attention-benchmark]: https://platanios.ai/ryft/kernels/flash-attention-4.html
[flash-attention-4]: https://docs.rs/crate/ryft/latest/source/examples/kernels/flash_attention_4.rs
[ptx-device]: https://docs.rs/ryft-cuda/latest/ryft_cuda/kernels/ptx/struct.Device.html
[ptx-schedules]: https://docs.rs/ryft-cuda/latest/ryft_cuda/kernels/ptx/attention/index.html
[ptx-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/ptx_matrix_product.rs
[ptx-limits]: https://docs.rs/ryft-cuda/latest/ryft_cuda/kernels/ptx/index.html#limits
[ptx-tuning]: https://docs.rs/ryft-cuda/latest/ryft_cuda/kernels/ptx/index.html#inspection-and-tuning
[nvfp4]: https://docs.rs/crate/ryft-cuda/latest/source/src/xla/nvfp4.rs
[nvfp4-source]: https://docs.rs/crate/ryft-cuda/latest/source/src/xla/nvfp4.cu
[transformer-engine]: https://docs.rs/crate/ryft-cuda/latest/source/src/xla/transformer_engine.rs
[transformer-engine-library]: https://github.com/NVIDIA/TransformerEngine
[capture]: https://docs.rs/ryft-cuda/latest/ryft_cuda/struct.CudaKernelGraph.html#method.capture
[compatibility]: https://docs.nvidia.com/cuda/archive/13.0.0/blackwell-compatibility-guide/index.html
[cutile-ir]: https://crates.io/crates/cutile-ir
[data]: https://docs.nvidia.com/cuda/cutile-python/data.html
[decoder]: https://docs.rs/crate/ryft/latest/source/examples/kernels/paged_decode/kernels.rs
[diagnostics]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#diagnosing-a-compiler-rejection
[export]: https://docs.nvidia.com/cuda/cutile-python/compilation.html
[example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/cutile.rs
[graph-memory]:
  https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#physical-memory-footprint
[launch]: https://github.com/NVIDIA/cuda-tile
[schedules]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#choosing-a-schedule
[targets]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#ptx-module-directives-target

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
