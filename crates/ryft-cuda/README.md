# **Ryft CUDA:** CUDA Kernel Loading & Execution

This crate provides Rust APIs for loading CUDA cubin and PTX artifacts and launching kernels through the CUDA Driver
API. It represents kernel signatures and launch dimensions explicitly, packs typed arguments, and caches loaded modules
by CUDA context, device, image, symbol, and dynamic shared-memory size. Artifacts can come from any producer that
supplies the compiled code and its corresponding metadata.

By default, `ryft-cuda` has no PJRT, XLA, or CUDA toolkit build dependency. Kernel execution requires a CUDA
12.0-or-newer driver. You can construct artifacts on a host without CUDA. Frameworks supply the CUDA contexts,
streams, and device allocations. The optional `xla` feature adds `ryft_cuda::xla`, which adapts PJRT clients and XLA
FFI execution contexts and buffers to the launcher. `CudaKernelCustomCallAdapter` builds XLA custom calls from CUDA
artifacts, and `ryft_cuda::xla::runtime_provider` supplies the CUDA kernel runtime of Ryft sessions. Sessions opt in
by adding the provider to their `RuntimeExtensions`. Its installer must vouch for the actual code, declared ABI,
buffer accesses, and CUDA capture requirements of every program submitted through a session using that provider,
including hand-built calls and restored executables. Sharing the provider or its initialized extension grants the
recipient the same capability and obligations. The `cuda-12` and `cuda-13` features include `xla` and select the
corresponding PJRT plugin.

## Introduction

The following is an example for how you can describe a small PTX kernel that adds one to an unsigned integer and writes
it to a device pointer. It packages the kernel with its argument signature and launch dimensions, ready for execution:

```rust
use ryft_cuda::{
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
        CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0)?,
        abi,
    )?;
    println!("Kernel: {}", artifact.symbol());
    Ok(())
}
```

At a high level, a typical workflow for working with `ryft-cuda` looks as follows:

1. **Describe a Kernel:** Construct a `CudaKernelArtifact` from cubin or PTX bytes, the entrypoint symbol, target
   architecture, argument ABI, and grid, block, and dynamic shared-memory requirements. Use `with_launch_dimensions`
   to change those dimensions without copying or rehashing the compiled image.
2. **Create a Launcher:** Create a `CudaKernelLauncher` for the required `CudaVersion`. The launcher loads the driver
   dynamically and reuses cached modules and functions across launches. It opts into larger per-block dynamic shared
   memory only when a kernel's combined static and dynamic shared-memory size exceeds the device's default per-block
   limit.
3. **Supply Arguments & Launch:** Borrow an existing non-default stream and device allocations using `CudaStream` and
   `CudaDevicePointer`, then build a `CudaKernelLaunch` with device pointers and typed `CudaScalarValue` arguments.
   Call the launcher's unsafe `launch` function with the artifact and arguments.
4. **Wait & Clean Up:** Synchronize through the framework that owns the stream before accessing results or releasing
   allocations. Call `clear_context` before retiring a context, or `shutdown` before destroying all context owners.
   The [crate documentation](src/lib.rs) includes an integration example showing enqueue, synchronization, and shutdown.

### Execution & Ownership

Artifact construction validates the declared metadata. For cubins, it checks the CUDA ELF64 header and requires both
header tables and every file-backed segment and section to fit inside the image. The producer must still vouch for
the executable code and its actual kernel signature. Ordinary cubins support the same major and a greater or equal
minor compute capability. Ordinary PTX targets support forward Just-In-Time (JIT) compilation. Restricted architecture and
family targets are delegated to CUDA. Refer to [NVIDIA's official compatibility documentation](
https://docs.nvidia.com/cuda/archive/13.0.0/blackwell-compatibility-guide/index.html) for more information.

Framework integrations must provide an accurate ABI, valid memory extents, access permissions and aliasing, and correct
stream ordering. A successful launch means work was enqueued and allocations and external resources must remain valid
until GPU completion. Supported arguments are non-null device pointers and the scalar types in `CudaScalarType`. Default
streams, optional null pointers, by-value aggregates, cooperative launches, and runtime cluster configuration are not
supported.

A launch rejects a capturing stream before changing the cache. Callers must exclude capture on other streams in the
context during module loading and unloading, including cleanup from a destructor. Captured graphs must release all
references to modules before the launcher retires them. These requirements apply across host threads.

The launcher bounds the number and total image bytes of the modules it owns per context and device. Launches may
retire idle modules when their partition reaches a limit. A capacity error means the launcher could not make
space before enqueue. The launcher records a stream event even when CUDA reports a launch error. Once its stream
events complete, the module is eligible for eviction. A failed event record keeps the module until explicit cleanup
through `clear_context`, `clear`, shutdown, or drop. Cold module loading and function lookup can synchronize inside
the driver. Explicit cleanup can wait for device work and returns cleanup failures to its caller. An unload error leaves the
amount of memory released unknown, and context destruction releases any remaining module storage. Call
`Error::take_cleanup_errors()` after teardown to inspect destructor failures.

Sessions enable the built-in XLA handler by installing `unsafe { ryft_cuda::xla::runtime_provider() }` in
`RuntimeExtensions`. The session waits on its execution fences before dropping its CUDA runtime, and destructor
cleanup errors are recorded for `Error::take_cleanup_errors()`.

The XLA handler validates and caches each call site's metadata, image, and digest at FFI instantiation when the PJRT
plugin exposes staged GPU custom calls, falling back to stateless per-invocation verification otherwise.

## Optional cuTile Compiler

`ryft_cuda::kernels::cutile` lowers verified portable `ryft_kernels` definitions to Tile IR bytecode and compiles it
with `tileiras`, the Tile IR assembler of the CUDA toolkit. The lowering is written in Rust on NVIDIA's
[`cutile-ir`][cutile-ir] crate, so neither Python nor the cuTile Python distribution is involved. This optional
module owns the lowering, compiler admission, tool isolation, and the adapter-authored manifest. It reuses this
crate's producer-neutral artifacts and launcher without depending on XLA, PJRT, or MLIR.

Enable `cutile` for the target, the lowering, compiled output, and manifest decoder. Enable `cutile-compiler` where
ahead-of-time compilation runs. It includes `cutile` and adds the compiler and its process dependencies. Both
features are disabled by default, preserving the existing lightweight CUDA APIs. No tool is needed for manifest
validation, CUDA loading, invocation, or executable reload. With the `xla` feature,
`ryft_cuda::xla::CuTileCustomCallAdapter` builds XLA custom calls for cuTile artifacts through the shared CUDA adapter.

The lowering emits the operations that the cuTile Python frontend 1.5.0 emits for the same kernel, in the same order
and after the same passes, because `tileiras` generates different machine code for modules that differ only in what
it later removes or merges. For the 84 kernels of the lowering tests, the December 9, 2026 comparison on the DGX
Spark found the code sections of the cubins byte-identical to the ones compiled through that frontend.

### Installation and identity

Select an explicit `tileiras` executable of version 13.3.36 whose installation holds `ptxas` 13.3.73 beside it and
`libnvvm` in its `lib` or `nvvm/lib64` directory (e.g., the `bin/tileiras` of the `nvidia-cuda-tileiras==13.3.36`,
`nvidia-cuda-nvcc==13.3.73`, and `nvidia-nvvm==13.3.73` wheels installed into one environment). `tileiras` finds both
companions from its own location. Admission and compilation read the versions that `tileiras` and `ptxas` report and
reject any other, and the manifest records them together with the SHA-256 digest of `libnvvm`, which reports no
version. The configuration key includes the schema, the digest of the Rust lowering sources, the pinned tool versions,
the absolute `tileiras` path, the target, and the scratch bound. Ignored pipeline-stage and buffering-depth hints,
process deadlines, and cancellation do not change the key. Building the key starts no process. Every tool runs with
an environment that holds only a search path with its own directory and a private temporary directory, the bytecode
has version `13.3`, and compilation files stay in an isolated directory.

The adapter admits `sm_100`, `sm_103`, `sm_110`, `sm_120`, and `sm_121` for offline compilation.
The pinned assembler also produced cubins for a copy kernel on `sm_80`, `sm_86`, `sm_87`, `sm_88`, `sm_89`, and
`sm_90`. XLA execution requires the DGX Spark's `sm_121` target, an exact compute capability match on every
participating device, and the pinned CUDA PJRT platform and FFI ABI.

### Artifact and ABI

The entry function has the `cutile_python_v2` calling convention of the kernels that the cuTile Python frontend
exports. Physical arguments are a pointer followed by every signed I32 shape component and then every signed I32
element stride. Static shapes and strides remain in this ABI, and the function states what the static values imply.
Constant values inside the generated body do not become runtime arguments. A logical rank-0 array uses a physical
one-element array with shape `[1]` and stride `[1]` because a partition view requires a positive rank. The lowering
loads and stores this element and reshapes private scalar values.

An array argument index refers to the canonical kernel parameter order. The execution integration maps read-only
parameters to inputs and writable parameters to results, retaining its ordinary input liveness and alias policy.
Zero-sized external arrays are rejected before compilation because the shared runtime does not admit null CUDA
pointers. An empty logical grid over nonempty arrays remains a valid no-op.
All parameters may alias one another, so repeated read-only inputs remain legal, and the lowering orders every load
after the last store with Tile IR tokens. Dense row-major storage has no internal element aliases. The lowering
assumes one-byte address alignment and uses launch block dimensions `(1,1,1)` as required by CUDA Tile's launch
convention. The compiler chooses the physical thread allocation.

`CompiledKernel::from_manifest` derives logical parameter types from the supplied verified kernel. It reconstructs
its physical ABI, admission and emitted bytecode, then checks the semantic identity, bytecode digest, producer
metadata, launch grid, cubin size and digest, and ELF architecture against the manifest and image. The manifest is
specific to Ryft's adapter. Its integrity checks require a trusted producer for native execution.

### Compiler process

Compilation runs `tileiras` in a fresh temporary directory and Unix process group. A caller-owned atomic cancellation
signal, a wall-clock deadline, and bounded diagnostic capture terminate the whole compiler group. Partial stdout and
stderr remain in errors. A failed invocation publishes no artifact and cannot poison an independent compilation.
Manifest validation is portable. The compiler process implementation requires Unix.

### Portable subset

Admission checks the verified kernel and its operation contracts before starting the compiler. Parameters require
unsharded static dense device arrays. Intermediate values may carry local manual sharding. Default F32 dot precision
permits TensorFloat-32 on GPU under the core contract.

| Area       | Operations and limits                                                                               |
|------------|-----------------------------------------------------------------------------------------------------|
| Values     | Boolean, I32/U32, I64/U64, F16/BF16, F32/F64.                                                       |
| Arithmetic | Add, subtract, multiply, negate, floating division, exponential, min/max, comparisons, and select.   |
| Shape      | Reshape, broadcast, transpose, and supported numeric and bit conversions, subject to tile limits.   |
| Reduction  | Sum, minimum, and maximum. The reduced axes and the input element type determine admission.          |
| Dot        | Rank-2 matrix multiplication with supported input and accumulator types.                             |
| References | Read, write, swap, non-atomic add-update, tile load, masked load/store/swap, and window masks.       |
| Control    | Static grids, bounded loops with scalar predicates, and conditional regions.                        |

Dynamic tile stores, window masks with reference transforms, explicit scratch, asynchronous copy, barriers, atomic
updates, target extensions, and block-scaled dots are outside this subset. A scratch-byte schedule bound is rejected
because the compiler cannot certify its physical scratch allocation. Standalone `Assert` is unsupported. A dimension
conversion that may fail requires a separately qualified failure path before later instructions can use its result.
Ordered assertion tokens belong to the XLA execution contract and do not consume CUDA kernel arguments.

The November 17, 2026 DGX Spark run covered partial vector tiles, scalar reduction, partial matrix multiplication,
independent batches, read-write aliases, repeated inputs, and execution inside a local manual shard map. Its
persistence tests reloaded serialized kernels in a fresh session. The expanded suite checks mixed numeric conversions,
NaN propagation and narrow accumulation. Its 23 experimental cases compiled to `sm_121` cubins with the pinned
toolchain. Device readback is still pending for those cases,
including the three F32 precision probes. Each additional architecture needs its own device qualification.

The physical ABI and indexing follow NVIDIA's [compilation and export documentation][export],
[CUDA Tile launch contract][launch], and [cuTile data model][data].

[export]: https://docs.nvidia.com/cuda/cutile-python/compilation.html
[cutile-ir]: https://crates.io/crates/cutile-ir
[launch]: https://github.com/NVIDIA/cuda-tile
[data]: https://docs.nvidia.com/cuda/cutile-python/data.html

## Verification

Portable unit tests exercise the real driver adapter through function-pointer stubs, the bootstrap resolver, artifact
validation, the layout of every scalar argument, and cache concurrency and cleanup failures.

```sh
cargo test -p ryft-cuda --lib
cargo test -p ryft-cuda --features cutile-compiler --lib kernels::cutile
cargo test -p ryft-cuda --features cutile-compiler,xla --lib xla::
cargo test -p ryft-cuda --features cutile-compiler,xla --doc
cargo clippy -p ryft-cuda --all-targets --features cutile-compiler,xla --no-deps -- -D warnings
cargo +nightly fmt -p ryft-cuda --check
```

On Linux, the ordinary unit suite also exercises real CUDA execution when a CUDA 12-or-newer driver and an
Ampere-or-newer NVIDIA GPU (compute capability 8.0+) are available. Missing prerequisites skip those cases with a
message. Unexpected driver errors and incorrect results fail. The cubin case additionally needs `nvcc` and skips if
its default path `/usr/local/cuda/bin/nvcc` is absent. An invalid explicit `CUDA_NVCC` override fails the cubin
test. PTX cases do not require the toolkit. These tests verify output/completion, larger shared-memory launches,
cache reuse, context cleanup, and preservation of graph capture when a launch is rejected.

Select the real-driver cases and show their prerequisite messages with the following command.

```sh
timeout 600 cargo test -p ryft-cuda --lib _gpu -- --nocapture
```

On the CUDA 13 DGX Spark, select the plugin before running XLA and cuTile execution tests. Set `CUDA_NVCC` to
the pinned compiler for the real-driver cubin test above.

```sh
RYFT_TEST_EXECUTION_PLATFORM=cuda-13 \
  cargo test -p ryft-cuda --features cutile-compiler,cuda-13 --lib xla::
RYFT_PJRT_RUN_CUTILE_KERNELS=1 \
  RYFT_CUTILE_TILEIRAS="$HOME/venvs/ryft-cutile/lib/python3.12/site-packages/nvidia/cu13/bin/tileiras" \
  cargo test -p ryft-experimental --features cutile,cuda-13 --lib kernels::cutile:: -- --test-threads=1
```

#### License

<sup>
Licensed under either <a href="../../LICENSE-APACHE">Apache License, Version 2.0</a>
or <a href="../../LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
