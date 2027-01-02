# CUDA

This chapter compiles the `square_samples` kernel from [The Kernel Language](kernel-language.md) for an NVIDIA GPU with
_cuTile_, Ryft's compiler from a verified kernel to a CUDA binary (a _cubin_). It then loads that cubin on a machine
without the compiler, runs it and compares the result with the host interpreter. It assumes you have read The Kernel
Language and know what a verified definition is.

If you need to decide which warps load the tiles and when they wait for each other, skip to [Writing PTX in
Rust](#writing-ptx-in-rust). There you will trace a kernel that computes a Gram matrix and inspect the instructions of
two schedules for attention. You can do both on a host without CUDA.

The three cuTile programs have different prerequisites. For this guide, the first ran on an Apple silicon Mac and the
other two ran on a DGX Spark with one NVIDIA GB10 (compute capability 12.1).

| Program                        | What it needs                                           | Checked for this guide |
|--------------------------------|---------------------------------------------------------|------------------------|
| Inspect the target and options | Any host that builds the XLA CPU archive                | Ran on a Mac           |
| Compile to a cubin             | `tileiras` from CUDA 13.3 or newer, no GPU              | Ran on a DGX Spark     |
| Restore and run                | A GPU of compute capability 12.1 and the CUDA 13 plugin | Ran on a DGX Spark     |

The `cutile` feature of `ryft` enables `cuda` and `xla`. Building with it, restoring a compiled kernel and launching it
require no CUDA toolkit. Only compiling a new kernel does.

## Example

The first program asks the compiler what it would do with `square_samples` for one GPU architecture. Nothing in it needs
a GPU or the CUDA toolkit, so it runs anywhere the XLA CPU archive builds.

```toml
{{#include ../../generated/cuda-cutile-report.toml}}
```

```rust
{{#include ../../examples/cuda/report.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/cuda/report.rs:main}}
```

It prints:

```text
{{#include ../../examples/cuda/report_output.txt}}
```

## How cuTile Compilation Works

cuTile compiles in two steps. Ryft first _lowers_ the verified kernel, that is, it translates the kernel body into [Tile
IR](https://docs.nvidia.com/cuda/tile-ir/13.3/index.html) bytecode with NVIDIA's `cutile-ir` crate. The CUDA toolkit's
`tileiras` assembler then turns that bytecode into a cubin for one architecture. The first step runs in your process on
any host. The second starts `tileiras` as a separate process. Python and the cuTile Python package are not involved.

### The Target

[`Target`](../api/ryft_cuda/kernels/cutile/struct.Target.html) names an exact compute capability. `Target::new(12, 1)`
selects `sm_121`, the GPU of the DGX Spark. The compiler admits Ampere (`8.0`, `8.6`, `8.7`, `8.8`), Ada (`8.9`), Hopper
(`9.0`) and Blackwell (`10.0`, `10.3`, `11.0`, `12.0`, `12.1`). Any other pair, such as the Turing `7.5` in the last
line of the output, fails before a kernel is involved.

The target matters again when the cubin runs. An ordinary cubin runs on a device with the same major version and at
least the recorded minor version, so a cubin for `sm_121` needs a compute capability 12.1 device. The [`ryft-cuda`
README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#execution-and-ownership) lists the
rules for PTX, fatbins and architecture-specific targets.

### Options and the Report

[`Options`](../api/ryft_cuda/kernels/cutile/struct.Options.html) holds the code generation settings.
`with_cluster_size(Some(2))` asks for two cooperating thread blocks per tile block. The other settings keep their
defaults, which the report also lists: optimization level 3 and no line information.

[`KernelCompiler::report`](../api/ryft_kernels/compilation/trait.KernelCompiler.html#method.report) answers, for one
verified kernel, target, set of options and schedule, how the compiler would treat each request. It starts no tool. The
`layout` and `element_type` entries describe the two buffers of `square_samples`, the `f32` input and the `f32` output,
both dense and row-major. `Applied("2")` means that the compiler will use the requested cluster size.

The `partition` entries tell how the kernel accesses each buffer. A _partition view_ divides an array into complete
tiles, and the assembler can copy such a tile in bulk. If one access does not qualify, the compiler computes a pointer
for each element instead. The results are the same, but the copy can be much slower. Here both entries are `Emulated`,
because the last tile of five samples is incomplete. Each entry names the first such access, its line in the program and
the reason. With `8` samples, both entries would be `Applied`. Call `report.require_applied("partition[0]")?` to stop
your program if a change to the kernel makes it lose the partition view of its first buffer.

Change the target to `Target::new(8, 0)?` and run the program again. The first line becomes `target: sm_80`, and
the cluster size is now `Rejected` with the reason "cooperative CTAs require compute capability 9.0 or newer". The
`partition` entries disappear because the compiler cannot lower the kernel with that setting. A report does not admit or
compile the kernel. Admission and compilation check the whole body, the target and the toolchain.

A running cuTile kernel cannot report an invalid index. Compilation therefore rejects a kernel whose index needs a check
at runtime, such as a tile load without padding at an index read from an array. If you know that all indices are valid,
`with_clamped_indices(true)` compiles the kernel and limits each such index to its valid range. An invalid index then
selects the wrong tile without an error, so check your indices with the interpreter first. The report lists each limited
index as `Emulated`.

### Summing Matrix Products

Suppose each program reads a scalar `U32` count from a table and visits at most four tiles. Load `count` once before the
loop, start `index` at `0u32` and add `1u32` on each iteration. With `#[bound(4)]` on `while index < count`, cuTile uses
`min(count, 4)` as the loop end. A count of zero skips the body. Even if the count exceeds four, `index` stays below
four in the body, so a load from a view of four complete tiles needs no runtime check. Changing the count inside the
loop or taking a step other than one keeps the general loop that evaluates the condition on each active iteration.

For an update such as `total += left.dot::<f32>(right)`, the matrix multiply can use the previous total as its
accumulator. This lets the assembler keep the sum in tensor memory. The product then has no separate rounding step, so
the result can differ from the interpreter. Using the product elsewhere or scaling the total first keeps the product
separate. Check the assembler remarks to see which instructions the target uses.

### Checking Compiled Kernels

Run the kernel on the target GPU and compare every output with
[`KernelDefinition::interpret`](../api/ryft_kernels/calls/struct.KernelDefinition.html#method.interpret) on the same
inputs. For example, on an NVIDIA B200 a kernel that accumulated two independent sums of matrix products compiled
without an error. The first output was correct, but columns 256 through 511 of the second were close to the sum of both
expected outputs. Telling `tileiras` that each buffer starts on a 16-byte boundary avoided this error. Ryft supplies
that information for every array. Repeat the check when you change the kernel, compiler or GPU.

Try zero, one and several iterations. Choose inputs that make the sums easy to tell apart. For example, let each dot
product have 16 terms. If every term is 1 on the first iteration and 2 on the second, the first sum is 48 everywhere.
For the second sum, use −1 in the first 256 columns and −2 in the remaining columns on both iterations. Expect −32 and
−64 in the two halves. These integers are exact in both `BF16` and `F32`, even when the assembler fuses the products and
additions. Also try representative inputs with the rounding tolerance your application allows.

When [choosing a tile size](tuning-and-ahead-of-time-bundles.md#choosing-a-tile-size),
[`KernelTuner::prepare_contract`](../api/ryft_xla/kernels/tuning/struct.KernelTuner.html#method.prepare_contract) runs
an ordinary XLA implementation as the reference. Supply a complete set of inputs, called a _seed_, for each case you
want to check. The tuner rejects a candidate before timing it if any output differs from the reference beyond the
contract's tolerance on any seed.

To check the reference itself, call
[`with_expected`](../api/ryft_xla/kernels/selection/struct.KernelSelectionOptions.html#method.with_expected) on
`KernelSelectionOptions`. Pass one vector of host arrays per seed, in output order. For two seeds and two sums, pass
`vec![vec![first_a, second_a], vec![first_b, second_b]]` with the answers from the interpreter or an independent
calculation. If the reference fails this check, the search stops. A cache hit checks the reference and the winner again.
Use `with_refresh(true)` to repeat the full search.

### The Toolchain

The second program compiles the kernel and saves the result. It needs `tileiras` from CUDA 13.3 or newer, with the
`ptxas` beside it and `libnvvm` from the same installation, on Linux or 64-bit Windows. It needs no GPU. Set
`RYFT_CUTILE_TILEIRAS` to the path of `tileiras` before running it. For this guide it ran on the DGX Spark with
`tileiras` 13.3 from the `nvidia-cuda-tileiras` wheel.

```toml
{{#include ../../generated/cuda-cutile-compile.toml}}
```

```rust
{{#include ../../examples/cuda/compile.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/cuda/compile.rs:main}}
```

[`Compiler::from_env`](../api/ryft_cuda/kernels/cutile/compiler/struct.Compiler.html#method.from_env) only chooses a
path and starts no process. It checks `RYFT_CUTILE_TILEIRAS` first and `CUTILE_TILEIRAS_PATH` second, and the first one
that is set wins even if the file is missing. Otherwise it searches the active Python and Conda environments, then
`CUDA_TOOLKIT_PATH`, `CUDA_HOME` and `CUDA_PATH`, then the default toolkit directory and finally `PATH`. Use
`Compiler::new` with a path to select an installation yourself.

`kernel.compile` lowers the kernel, then reads the versions that `tileiras` and `ptxas` report and rejects older
installations, and only then runs the assembler. On the Mac where this guide was written, with no toolkit installed,
discovery fell back to the default toolkit directory, and the program stopped with `KernelCompilationError::Unavailable`
and the message `` `/usr/local/cuda/bin/tileiras`: No such file or directory (os error 2) ``. Because lowering comes
first, that error also tells you that cuTile accepted the kernel for `sm_121`. A kernel that cuTile cannot lower fails
with an `Unsupported` error that names the instruction instead, whether or not the toolkit is installed.

A successful compilation returns a [`CompiledKernel`](../api/ryft_cuda/kernels/cutile/struct.CompiledKernel.html). Its
artifact holds the cubin, the `sm_121` target and the launch grid. `arguments()` lists what the launcher must pass, in
order. Each array contributes its device pointer followed by its shape extents and element strides as signed 32-bit
integers, which is the calling convention of kernels exported by cuTile Python. On the DGX Spark the program printed
`architecture: sm_121`, `grid: [3, 1, 1]`, one block for each grid point of `square_samples`, and these arguments:
`Array(0)`, `Scalar(I32(5))` and `Scalar(I32(1))` for the samples, then the same for the squares with `Array(1)`.

The compiled code assumes that every array starts at a multiple of 16 bytes. The assembler needs that guarantee to copy
whole tiles with the Tensor Memory Accelerator (TMA), the hardware unit that moves tiles in bulk. Buffers from XLA and
ordinary CUDA allocations always qualify. If you launch the artifact yourself with a pointer into the middle of an
allocation, the launcher returns an error for a misaligned address. Copy such a subview to its own allocation first.

To learn what the assembler did with each tile, compile with `Options::new().with_remarks(true)` and print
[`CompiledKernel::remarks`](../api/ryft_cuda/kernels/cutile/struct.CompiledKernel.html#method.remarks). For a product of
two 32 by 32 matrices, `tileiras` 13.3 prints entries like this one:

```text
remark[passed]: Load operation successfully optimized to use TMA
  --> loc(unknown)
   |
   = name: RemarkMemoryLoadOptimized
   = note: Instruction = TMA Load instruction
   = note: Shape = [32, 32]
```

Other entries name the instruction that computes each matrix product and, if it does not run on the tensor cores, the
reason. The remarks do not change the compiled code or its configuration key. The manifest does not store them, so a
restored kernel has none.

The manifest records the versions of `tileiras` and `ptxas`, the SHA-256 digest of `libnvvm` and a _configuration key_.
The key identifies the lowering, the digests of the three installed files, the target and the code generation options,
and leaves out host paths, so two machines with identical installations produce the same key. The [`ryft-cuda`
README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#installation-and-identity) explains how
the key invalidates saved manifests when the toolkit or Ryft's lowering changes.

## Loading and Running a Precompiled Kernel

The third program restores and launches the kernel without invoking a compiler. It needs Linux, a GPU of compute
capability 12.1 and the CUDA 13 PJRT plugin, which the `cuda-13` feature selects. Run it manually. The guide checker
creates a separate directory for each program, so the files from the compilation step would be missing.

After the second program succeeds, keep `square_samples.json` and `square_samples.cubin` together. Replace the
dependency entry and `src/main.rs` with the versions below. Use `cargo run` in the directory containing the two files.
On another machine, copy both files from your trusted build into the new project directory first. The guide run used the
same directory on the DGX Spark with the CUDA 13 PJRT plugin and the CUDA 13.4 runtime libraries.

```toml
{{#include ../../generated/cuda-cutile-restore.toml}}
```

```rust
{{#include ../../examples/cuda/restore.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/cuda/restore.rs:main}}
```

The assertion compares all five squares with `[4, 1, 9, 16, 25]` from the interpreter. It held on the DGX Spark, and the
program printed `squares: [4.0, 1.0, 9.0, 16.0, 25.0]`.

### Restoring From the Manifest

[`CompiledKernel::from_manifest`](../api/ryft_cuda/kernels/cutile/struct.CompiledKernel.html#method.from_manifest) takes
the verified kernel, the manifest and the cubin. It lowers the kernel again with the target, options and schedule
recorded in the manifest and checks that the result matches. It compares the semantic identity of the kernel, the digest
of the Tile IR, the launch dimensions, the shared memory size, the size and digest of the cubin and the architecture in
its ELF header. Restoring therefore fails if the kernel, the Ryft lowering or the bytes changed since compilation. It
runs no tool.

These checks establish that the files belong together and to this kernel. They cannot establish that the cubin came from
a trustworthy producer, because a digest detects corruption but authenticates no one.

### The Unsafe Boundary

[`CuTileBinding`](../api/ryft_cuda/kernels/cutile/execution/struct.CuTileBinding.html) loads the cubin with the CUDA
driver and launches it on device buffers that it borrows from XLA. Ryft cannot inspect the native code, so
`CuTileBinding::new` is `unsafe`. Check each assumption in the program's `SAFETY` comment before adapting the example.

- The image implements the verified kernel, including its argument order and alignment. You compiled the cubin from this
  definition with the preceding program. `from_manifest` checked it against the same definition.
- Every access stays in bounds and every output element is written. The verifier proved both for this definition.
- The CUDA PJRT client uses the device's primary context, and nothing resets that context or captures its streams while
  the binding exists. This program runs nothing else on the device.
- The program moves the input into the binding. No other code deletes, donates or mutates the buffer or changes its
  external reference count while the binding holds it.

`new` checks what it can before loading the cubin. It requires a dense, unsharded input on one CUDA device and compares
the cubin's architecture with the device's compute capability. `submit` launches the kernel on a private stream and
`r#await` waits for it. The output retains its own storage, so you can release the binding before copying the squares to
the host. Calling `shutdown` returns cleanup errors directly. If you let the binding drop, the destructor records any
failures for [`Error::take_cleanup_errors`](../api/ryft_cuda/errors/enum.Error.html#method.take_cleanup_errors).

`CuTileBinding` runs one standalone kernel between XLA programs. To use a cuTile kernel inside a traced program, bind
the compiler to the compilation with `KernelCompilerBinding` and `CuTileCustomCallAdapter`, as
[Compiling the Call](using-kernels-in-programs.md#compiling-the-call) in Using Kernels in Programs does. To embed an
artifact from another producer in an XLA program, see the
[XLA integration](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#xla-integration) of
`ryft-cuda`, whose `runtime_provider` carries the same kind of obligation for every program the session runs.

## Choosing a Block Quantizer for XLA

For a [block-scaled product](../operations/low-precision-arithmetic.md#block-scaling) on `sm_100a`, enable
`cuda` and `xla` on `ryft`. Compile the quantizer's `SOURCE` with
`nvcc -std=c++17 --ptx -arch=sm_100a --ftz=false`, pass the PTX bytes to its constructor and select it with
`BlockScaledDotConfiguration::with_quantizer`. The [CUDA runtime provider][runtime-provider] requires trusted
images and excludes graph capture.

- [`Mxfp8Quantizer`][mxfp8] encodes a matrix twice, in blocks of 32 along rows and along columns. Both encodings
  keep the original element order. For a contiguous, unpartitioned `BF16` matrix of shape `[1, M, K]` with `M`
  and `K` divisible by 128, the packer writes the scales in the order cuBLASLt reads them. For example, contracting
  `[1, 256, 512]` with `[1, 128, 512]` along the last axis of both inputs can use cuBLASLt even when the forward
  product requests `BF16` accumulation and output. It accumulates in `F32` and writes `BF16`.
- With `Nvfp4Quantizer`, choose a [`Nvfp4Recipe`][nvfp4-recipe] before training and save that choice with your
  checkpoint. The default `Portable` recipe follows the portable rounding rule. `Native` uses a stochastic conversion
  instruction, so replaying the same random state across recipes can give different codes.
- To match Transformer Engine 2.22 on finite inputs using Ryft's own CUDA kernels, select
  `Nvfp4Recipe::TransformerEngine`. Packing an activation with its Hadamard transform requires a whole `BF16`
  matrix with both dimensions divisible by 128. For square weight tiles, use replicated `BF16` or `F32` weights
  with both dimensions divisible by 16. The packer rounds them to `BF16` first. For stochastic rounding, the state
  supplies a Philox seed and offset. Only the separate `TransformerEngineQuantizer` needs the
  [`transformer-engine` feature](../reference/crates.md) and the NVIDIA library.

[runtime-provider]: ../api/ryft_cuda/xla/fn.runtime_provider.html
[mxfp8]: ../api/ryft_cuda/xla/struct.Mxfp8Quantizer.html
[nvfp4-recipe]: ../api/ryft_cuda/xla/enum.Nvfp4Recipe.html

## Writing PTX in Rust

PTX is the text form of a GPU program. Use `ryft::cuda::kernels::ptx` to generate it when you want to schedule
instructions yourself. If you already have PTX for a portable definition, see [Choosing a Compiler for One
Kernel](using-kernels-in-programs.md#choosing-a-compiler-for-one-kernel) for how to bind it to a cuTile call.

The [PTX example in the `ryft-cuda` README][ptx-square] squares 32 samples. One warp runs the kernel, so each of its 32
threads can use its index to load a sample and store the square. Try printing the PTX before you launch anything. Add
`ryft` with `cargo add ryft --no-default-features --features ptx` in a new Rust project, copy the example into
`src/main.rs` and run `cargo run`. This uses neither XLA nor the CUDA toolkit.

Follow the thread index through the program. `KernelSignature` declares two pointers to `f32` with four-byte alignment.
`WarpLayout::uniform(1)` gives all threads of the warp the same work. The closure passed to
[`Program::trace`](../api/ryft_cuda/kernels/ptx/struct.Program.html#method.trace) runs once on the host. Reading
`SpecialRegister::ThreadIndex` records a device instruction. The returned value stands for a register, so adding that
offset to either pointer records address arithmetic for the GPU. A Rust `for` loop repeats the recording. Use
`KernelBuilder::repeat` for a loop that runs on the GPU.

`verify(Target::Sm100a)` checks the recorded program for a B200. Calling `emit(None)` on the result gives you the PTX.
Find the read of `%tid.x` in the text, then follow the load, multiply and store. To map an instruction back to the Rust
call that recorded it, pass the line number to `Ptx::origin`. The kernel uses only the thread index within a block, so
launch just one block with two distinct buffers of at least 32 elements each. With two blocks, both would write the same
squares. Verification cannot tell how large the buffers are or detect every race.

### Overlapping Copies and Matrix Products

The [Gram matrix example][ptx-gram] adds the lower triangle of `XᵀX` to a matrix `G`. Run the following command from the
root of a Ryft checkout. Without a GPU it prints the launch requirements and exits. On a B200 with a CUDA 13 driver and
`ptxas` it also checks a matrix with incomplete tiles and times a larger one. Set `RYFT_PTXAS` to the path of the
assembler if you have several toolkits.

```sh
cargo run --locked --release -p ryft --no-default-features --features ptx \
  --example kernels_ptx_matrix_product
```

Look for two blocks per cluster and 192 threads per block. A _cluster_ groups blocks that can access each other's shared
memory. Here the pair computes a tile of 256 rows and 512 columns of `G`. Both blocks need the same right operand, so
each loads half of it and uses `load_multicast` to send each panel of its half to both blocks at once.

To account for the 192 threads, find the six warps in the `WarpLayout` in `program()`. One loads chunks of 32 samples
into shared memory. Another issues matrix products that accumulate in tensor memory, storage that the B200 dedicates to
the tensor cores. Four warps move the results to `G`. A _transaction barrier_ lets the matrix warp wait for the bytes of
a chunk to arrive. A second barrier tells the loading warp when both blocks have finished reading that slot and it can
reuse the storage. If you change the number of chunks, check that the roles still wait and signal in the same order for
every chunk. The [verifier](../api/ryft_cuda/kernels/ptx/index.html#limits) can catch a missing participant at a named
barrier, but it cannot prove that all roles will finish.

### Describing the Tiles and Launching the Kernel

The copy hardware needs a _tensor map_ that describes the array in device memory and the tiles to copy. Follow
`Shape::samples_map` for the small test case. The 1,000 rows of `X` each hold 777 `BF16` features. In
[`CudaTensorMapLayout`](../api/ryft_cuda/launches/struct.CudaTensorMapLayout.html), the contiguous dimension comes
first, so the dimensions are `[777, 1000]` and the tile is `[64, 32]`. Strides count bytes. Padding each row to 784
elements gives a stride of 1,568 bytes, a multiple of 16. Leave room for padding in outputs too. Stores and additions
can write up to the next 16-byte boundary of the innermost dimension.

In `Problem::run`, `Assembler::from_env().assemble` runs `ptxas` and returns an `AssembledKernel`. Its `artifact()`
already records the cluster shape from `WarpLayout::with_blocks_per_cluster`. The grid counts blocks, so its first
dimension must be even here. For a kernel from another compiler, use `CudaKernelArtifact::with_cluster` to declare the
shape fixed in the image by `.reqnctapercluster`. The launcher checks the loaded function against that declaration.

With the launch context current, `CudaKernelLauncher::encode_tensor_map` combines each layout with a device pointer.
Pass the maps by value in signature order. Check the element type, tile extents and shared memory permutation against
the kernel yourself. For an XLA call, use `CudaKernelParameterBinding::TensorMap` so the runtime can encode the map with
the address of the current execution's buffer.

[`ptx::Device`][ptx-device] owns the context, stream and allocations. The launcher borrows them. Its `launch` call
is unsafe. Keep those resources alive until GPU completion, including after a submission error, and call `shutdown`
after synchronization. To investigate register pressure, compare the request in `VerifiedProgram::resources` with
`AssembledKernel::usage` and the register count that the driver reports through
[`CudaKernelLauncher::resources`](../api/ryft_cuda/launchers/struct.CudaKernelLauncher.html#method.resources).

### Comparing Two Schedules for Attention

The [single-file FlashAttention-4 tour][flash-attention-4] starts with four query rows on the CPU. Follow query 4
as it visits key 4 and then keys 0 through 3. The program checks the output, log normalizers and three gradients
against an independent `f64` calculation. Each relative error must be below 0.02.

Use `--compare` to check whether the explicit and derived gradients produce identical PTX for the row statistics
and backward kernels. The following command also writes the derived PTX with Rust source locations for all three
sequence lengths to `ptx-spark/`. These checks work without CUDA.

```sh
TARGET=sm_121 PTX=ptx-spark \
  cargo run --locked --release -p ryft --no-default-features --features ptx \
  --example kernels_flash_attention_4 -- --compare
```

Repeat with `TARGET=sm_100a PTX=ptx-b200` and compare the forward passes. The DGX Spark (`sm_121`) uses `RegisterMatrix`
to keep products in the registers of a warp. Look for `mma.sync` there and `tcgen05` on B200, which uses tensor
memory. On a matching GPU with `ptxas`, the tour warms up the graph for the shortest sequence and reports the host
time of one synchronized replay. To compare the three formula choices on shared input files, run
[`flash_attention_4`](flash-attention-4.md#measure-a-pass-on-shared-inputs) from a checkout.

Automatic differentiation supplies the gradient of one tile and the pullback of the final division.
[`Elementwise`](../api/ryft_cuda/kernels/ptx/struct.Elementwise.html) extracts elementwise formulas from
verified portable definitions. The example hands its forward, row statistics and backward definitions to
[`attention::Workload::lower`](../api/ryft_cuda/kernels/ptx/attention/struct.Workload.html#method.lower).
Both schedules can use the same formulas while choosing their own warps, copies and barriers. A mismatch reports
the stage, target and reason. Inspect the programs with `LoweredPass::programs` before assembling them. The `ptx`
feature of `ryft` includes this support. If you depend directly on `ryft-cuda`, enable both `ptx` and `kernels`.

## Further Examples

To compare the interpreter and cuTile on a different kernel, run the following command from the root of a Ryft checkout
with the CUDA 13 plugin prerequisites and `RYFT_CUTILE_TILEIRAS` set as above. This is a manual step because the Cargo
target requires only `cutile` to build, while execution also needs the plugin feature. The example computes `2 * x + y`
for eight pairs and checks every element on the GPU against the host result.

```sh
cargo run --locked -p ryft --features cutile,cuda-13 --example kernels_cutile
```

- The [`ryft-cuda` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md) packages a PTX
  kernel as a `CudaKernelArtifact` on any host and explains the launcher, CUDA graphs and the cuTile portable subset.
- The [cuTile example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/cutile.rs) shows how
  to stage the kernel call in an XLA program.
- [Triton](triton.md) and [Mosaic GPU](mosaic-gpu.md) compile the same kernel with the other two GPU compilers.
- [Tuning and Ahead-of-Time Bundles](tuning-and-ahead-of-time-bundles.md) measures cuTile schedules and saves the
  compiled kernel as a bundle that a later process loads through XLA.

[ptx-square]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#ptx-kernels
[ptx-gram]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/ptx_matrix_product.rs
[ptx-device]: ../api/ryft_cuda/kernels/ptx/struct.Device.html
[flash-attention-4]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/flash_attention_4.rs
