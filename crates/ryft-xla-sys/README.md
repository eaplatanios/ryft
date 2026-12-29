<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-sys-wordmark.svg"
    alt="ryft-xla-sys" width="460">
</p>

---

<p align="center">
  Native Libraries and Rust Bindings for XLA, MLIR, and PJRT
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-xla-sys"><img
    src="https://img.shields.io/crates/v/ryft-xla-sys.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-xla-sys"><img
    src="https://docs.rs/ryft-xla-sys/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-xla-sys` connects Rust to the native [XLA](https://openxla.org/xla) compiler and runtime. It provides the C API
bindings, links a static library containing [MLIR](https://mlir.llvm.org/) and the CPU
[PJRT](https://openxla.org/xla/pjrt) plugin, and locates any accelerator plugins your program needs at runtime.

Use [`ryft-mlir`][ryft-mlir] to build an MLIR module and [`ryft-pjrt`][ryft-pjrt] to compile and run it. These wrappers
manage the lifetimes of native objects. For a Rust function written with Ryft array operations, [`ryft-xla`][ryft-xla]
handles both steps.

This document covers the following topics:

- [Check that MLIR and PJRT are available](#example) and see [how the build works](#how-the-build-works).
- Find [supported platforms](#precompiled-artifacts-and-supported-platforms) and [driver requirements](#dependencies).
- Inspect the [archive contents](#native-archive-contract) or follow the [OpenXLA upgrade steps](#contribution).

For a step-by-step introduction, read [Low-Level Bindings][guide-low-level-bindings] in the [Ryft guide][guide].

## Example

Before you [build a function in StableHLO][mlir-example] and [run it on the CPU][pjrt-example], you can check that your
program has access to both parts of the toolchain. This example asks MLIR to load the StableHLO dialect and PJRT to
create a CPU client. Both calls reach the same static library.

The only dependency is [`ryft`][ryft]. Its default `xla` feature brings in `ryft-xla-sys`. On a [supported
platform](#precompiled-artifacts-and-supported-platforms), the first build downloads the native archive unless it is
already cached. You do not need a GPU or a separate installation of XLA.

```rust
use ryft::mlir::{Context, DialectHandle};
use ryft::pjrt::{ClientOptions, load_cpu_plugin};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let context = Context::new();
    let dialect = context.load_dialect(DialectHandle::stable_hlo()?)?;
    println!("MLIR dialect = {}", dialect.namespace()?);

    let plugin = load_cpu_plugin()?;
    plugin.initialize()?;
    let client = plugin.client(ClientOptions::default())?;
    println!("PJRT platform = {}", client.platform_name()?);
    Ok(())
}
```

Run `cargo run -vv` with `RYFT_XLA_SYS_ARCHIVE` and `DOCS_RS` unset. Cargo prints the build decisions, then the program
prints the dialect namespace and the client's platform.

```text
MLIR dialect = stablehlo
PJRT platform = cpu
```

## How the Build Works

### From the Build to a Running Program

Look for the `cargo::rustc-link-search=native=` line from `ryft-xla-sys` that points to the extracted archive.
On a Mac with Apple Silicon, the path ends like this, with the source revisions and checksum abbreviated:

```text
…/ryft/xla/extracted/ryft-xla-sys-macos-arm64-cpu-…/lib
```

The `lib` directory contains `libryft-xla-sys.a`. The directive
`cargo::rustc-link-lib=static:+whole-archive=ryft-xla-sys` tells the linker to retain even the objects whose only job is
to register a compiler, including the CPU compiler.

On Apple Silicon, the build script also asks Clang for its runtime directory and links `libclang_rt.osx.a`.
XNNPACK's Arm SME kernels use routines from that library. Rust disables Clang's default libraries when linking.

Cargo links Zstandard through `zstd-sys`, which also supplies it to crates such as Parquet. The static archive
contains references to Zstandard but omits its implementation. This keeps the whole-archive link from pulling
in a second copy. Bazel tools and standalone PJRT plugins still link Zstandard through Bazel.

If Cargo reports `Fresh`, it has reused the build script's output. Run the following command and find the
`build-script-executed` message for `ryft-xla-sys`. Its `linked_paths` and `linked_libs` fields give the same search
paths and libraries.

```sh
cargo build --message-format=json
```

At runtime the two calls reach that library in different ways:

- **MLIR Calls Named Functions:** [`Context::new`][mlir-context] calls `mlirContextCreate` through the [Rust
  bindings][bindings]. The [StableHLO wrapper][mlir-stablehlo] gets a handle to the dialect. Once the context loads it,
  `dialect.namespace()` returns the prefix in `stablehlo.multiply`.
- **PJRT Calls through a Table of Functions:** [`load_cpu_plugin`][pjrt-plugins] calls `GetPjrtApi` in the linked
  library. [`ryft-pjrt`][pjrt-lib] uses the returned table to initialize the plugin, create the client, and ask for its
  platform name. An accelerator plugin supplies its own table through the same entry point in a separate shared library.

The executable includes the CPU plugin. To use an accelerator on another machine, you also need the accelerator plugin's
shared library and its dependencies there. The build script records each accelerator plugin's path in a
`RYFT_PJRT_PLUGIN_*` variable. The corresponding [path function][lib] reads that variable at compile time, but the
loader opens the library only when the program requests the plugin. Provide the files at the expected paths or call
`ryft::pjrt::load_plugin` with an explicit path to a trusted library.

### Choosing the Library and Plugins

The [build script][build] reads the Cargo target and the enabled [`ryft-xla-sys` features][manifest]. It chooses one
static library for the program and resolves each requested plugin independently. For example, these builds target Linux
on x86-64.

| Features                    | Static library variant | Additional PJRT plugins |
|-----------------------------|------------------------|-------------------------|
| Defaults                    | `cpu`                  | None                    |
| `cuda-13`                   | `cpu`                  | CUDA 13                 |
| `triton`                    | `cpu`                  | None                    |
| `triton`, `cuda-13`         | `cuda-13`              | CUDA 13                 |
| `triton`, `rocm-10`         | `rocm-10`              | ROCm 10                 |

With `cuda-13` alone, the static library is still the `cpu` variant. The CUDA plugin supplies the runtime for GPU
execution. To [compile Triton kernels](#native-triton-compiler) in the host process, you need a compiler in the static
library. On Linux, enabling `triton` with a GPU feature selects an archive with that compiler. If you enable several GPU
features, the build script chooses the first enabled variant in the order CUDA 13, CUDA 12, then ROCm 10. A CUDA archive
can compile for both NVIDIA and AMD GPUs.

### Finding the Files

For each artifact the build script tries these sources in order:

1. **An Explicit Path:** Set `RYFT_XLA_SYS_ARCHIVE` for the static library or a [plugin variable](#dependencies) for a
   shared library. Ryft accepts a release archive or a prepared directory. A plugin variable can also point to a wheel
   or directly to a shared library. Use absolute paths and verify these inputs yourself. The script skips checksum
   verification for overrides.
2. **An Extracted Copy:** Ryft looks under `ryft/xla/extracted` in the user cache directory, falling back to
   `OUT_DIR/cache/extracted` if no user cache directory is available. The static library's cache key includes the
   target, XLA and JAX revisions, and the published checksum when available. Plugin keys include the artifact name, XLA
   revision, and available checksum. A cache hit checks for the expected files. Extracting an override archive replaces
   the entry for that configuration, so the path alone does not prove where a file came from.
3. **A Verified Download:** Ryft checks the SHA-256 of a cached download or fetches a fresh copy
   and verifies it before extraction. The static library and the CUDA and ROCm plugins come from
   [Ryft releases](https://github.com/eaplatanios/ryft/releases) under `ryft-xla-sys-<XLA_COMMIT>-<XLA_BUILD>`.
   Other plugins come from the wheels listed in `build.rs`.
4. **A Source Build:** If the download is unavailable or fails, the script tries Bazel on supported configurations. It
   copies the native build inputs into Cargo's output directory and builds `//:ryft-xla-sys-archive` for the library or
   `//:pjrt-gpu-plugin` for a CUDA or ROCm plugin. This can take hours and requires network access,
   [Bazel][bazel-version], and the platform toolchain. If you expected a prebuilt archive, check the warning immediately
   before the Bazel invocation for the missing target or download error.

A variable that is set always wins. Once `RYFT_XLA_SYS_ARCHIVE` or a plugin variable is set, the build script never
falls back to the cache, a download or Bazel, even if the path does not exist. A `.tar.gz` or `.whl` path that cannot be
opened stops the build script with an error. The script uses any other path as given, so a missing static library
directory fails when Cargo links the program and a missing plugin fails only when the program loads that plugin.

Only the targets in the [precompiled artifacts table](#precompiled-artifacts-and-supported-platforms) have published
archives. On any other target, such as macOS on `x86_64`, Windows on `aarch64` or Linux on `aarch64` with `triton` and
`rocm-10`, the build script skips the download and goes straight to a source build with Bazel, which takes hours. Bazel
can build a CUDA or ROCm plugin only on Linux, so requesting one on another operating system fails.

The build script has no switch that forces a source build when a published archive exists. To link a native library that
you built yourself, point `RYFT_XLA_SYS_ARCHIVE` at the archive or the plugin variable at the plugin library that Bazel
produces. The [native workflow][build-workflow] shows the Bazel invocation that builds the published archives.

For an offline build, including one using `cargo vendor`, prepare the native files separately from the Rust
dependencies. Set an override for the static library and for each requested plugin before invoking Cargo. A prepared
static library directory must have the same layout as the extracted cache entry, including the renamed library in
`lib/`. Pointing `RYFT_XLA_SYS_ARCHIVE` at the original `.tar.gz` lets the build script handle that rename.

### Keeping the Bindings and Library in Sync

The source revisions in [`MODULE.bazel`][bazel-module] determine which headers and native objects belong together. The
[Rust constants][lib] expose these revisions to downstream crates. For example, [`ryft-xla`][xla-cache-keys] includes
the XLA and JAX revisions in the compiler identity it uses to check whether a compiled program can be reused.

The crate also supplies the [Protobuf messages][protos] used to describe programs, devices, and compilation options, and
the [native bindings][distributed] for coordinating multiple processes. The [PJRT distributed runtime][pjrt-distributed]
wraps the service and client handles in Rust.

## Dependencies

### Precompiled Artifacts and Supported Platforms

| Cargo target OS and architecture | Static library variants       | Precompiled PJRT plugins                          |
|----------------------------------|-------------------------------|---------------------------------------------------|
| Linux `x86_64`                   | CPU, CUDA 12 and 13, ROCm 10  | CUDA 12 and 13, ROCm 10, Google TPU, AWS Neuron   |
| Linux `aarch64`                  | CPU, CUDA 12 and 13           | CUDA 12 and 13                                    |
| macOS `aarch64`                  | CPU                           | Apple Metal, MPS                                  |
| Windows `x86_64`                 | CPU                           | None beyond the built-in CPU plugin               |

Release filenames use `amd64` for `x86_64` and `arm64` for `aarch64`. For example, enabling `cuda-13` alone on Linux
AArch64 uses `ryft-xla-sys-linux-arm64-cpu.tar.gz` and `pjrt-plugin-linux-arm64-cuda-13.tar.gz`.

| Feature     | Plugin override           | Distribution                                      |
|-------------|---------------------------|---------------------------------------------------|
| `cuda-12`   | `PJRT_PLUGIN_CUDA_12_LIB` | Ryft CUDA 12 plugin                               |
| `cuda-13`   | `PJRT_PLUGIN_CUDA_13_LIB` | Ryft CUDA 13 plugin                               |
| `rocm-10`   | `PJRT_PLUGIN_ROCM_10_LIB` | Ryft ROCm 10 plugin                               |
| `tpu`       | `PJRT_PLUGIN_TPU_LIB`     | Google's `libtpu` wheel                           |
| `neuron`    | `PJRT_PLUGIN_NEURON_LIB`  | Amazon's `libneuronxla` wheel                     |
| `metal`     | `PJRT_PLUGIN_METAL_LIB`   | Apple's `jax-metal` wheel                         |
| `mps`       | `PJRT_PLUGIN_MPS_LIB`     | `jax-mps` wheel                                   |

The TPU, Neuron, and [Metal](https://pypi.org/project/jax-metal/) plugins are closed source. The open-source
[`jax-mps`](https://pypi.org/project/jax-mps/) plugin uses its own CMake build. All four require precompiled files. For
`mps`, keep the `mlx.metallib` shader library next to the plugin at runtime. Ryft extracts both files from the wheel.

### NVIDIA GPUs

Install a compatible NVIDIA driver and the runtime libraries for the selected CUDA version. The plugin depends on
libraries outside its archive, including the CUDA runtime, cuBLAS, cuDNN, cuFFT, CUPTI, cuSOLVER, cuSPARSE, NCCL,
nvJitLink, NVPTX Compiler, NVRTC, and NVSHMEM. The [Bazel configuration][bazelrc] pins the build inputs.

| Feature   | CUDA   | cuDNN  | NCCL   | NVSHMEM | Lowest configured compute capability |
|-----------|--------|--------|--------|---------|--------------------------------------|
| `cuda-12` | 12.9.1 | 9.8.0  | 2.30.7 | 3.2.5   | 6.0                                  |
| `cuda-13` | 13.4.1 | 9.12.0 | 2.30.7 | 3.3.20  | 7.5                                  |

On Ubuntu 24.04 x86-64, follow NVIDIA's [CUDA installation
guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) to enable its package repository. Select
the toolkit and [cuDNN packages](https://docs.nvidia.com/deeplearning/cudnn/installation/latest/linux.html) for your
plugin, together with a `libnccl2` build for the same CUDA major version.

- For `cuda-12`, use `cuda-toolkit-12-9`, `libcudnn9-cuda-12`, and `libcudnn9-dev-cuda-12`.
- For `cuda-13`, use `cuda-toolkit-13-4`, `libcudnn9-cuda-13`, and `libcudnn9-dev-cuda-13`.

If the CUDA 13 loader requires NVSHMEM 3 and the system supplies a different major version, install the matching library
in an isolated directory and add it to the loader's search path.

```sh
python3 -m pip install --target "$PWD/nvshmem3" --no-deps nvidia-nvshmem-cu13==3.3.20
export LD_LIBRARY_PATH="$PWD/nvshmem3/nvidia/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The native build jobs check compilation and linking. To verify device execution on an NVIDIA GPU, run the [PJRT
example][pjrt-example] with the [CUDA plugin][pjrt-plugins-example] and check the values copied back to the host.

### AMD GPUs

Install a compatible AMD GPU driver. The ROCm plugin also requires runtime libraries. For Linux x86-64, download and
verify AMD's TheRock 10.2.0 multiarch distribution before unpacking it.

```sh
wget https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-multiarch-10.2.0.tar.gz &&
sha256sum --check <<'SHA256' &&
6ac0b54de1a410b9727c37607c4c2cb6b4795c3db0a9b01393bccc8d8d01e87b  therock-dist-linux-multiarch-10.2.0.tar.gz
SHA256
mkdir -p rocm-10.2.0 &&
tar -xzf therock-dist-linux-multiarch-10.2.0.tar.gz -C rocm-10.2.0 &&
export LD_LIBRARY_PATH="$PWD/rocm-10.2.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

### AWS Neuron

On an Inferentia or Trainium instance, install the [Neuron driver and runtime][neuron] alongside the plugin. On Ubuntu
the packages are `aws-neuronx-dkms`, `aws-neuronx-runtime-lib`, `aws-neuronx-collectives`, and `aws-neuronx-tools`.

## Native Archive Contract

The [archive][bazel-build] contains one static library under `lib/`, public C and C++ headers under `include/`, Protobuf
sources and descriptors under `proto/`, and MLIR TableGen inputs under `td/`. The packager normalizes member order,
timestamps, ownership, and permissions for reproducibility. The [archive tests][archive-tests] reject missing or
duplicate canonical paths and incidental libraries. On macOS, every object in the library must declare its platform
version, including the objects that embed XLA's LLVM bitcode.

Run [`tests/symbol_contract_test.py`][symbol-tests] with `--archive` and the exact source roots specified by
`--jax-root`, `--xla-root`, `--llvm-root`, `--ryft-xla-sys-root`, and `--ryft-mlir-root`. The checker compares the
pinned sources with Ryft's wrappers and derives the required symbols in memory before checking the archive. It excludes
TPU. Neither the Cargo package nor the native archive ships a generated Pallas inventory or symbol list. CI runs the
combined check once per CPU platform and tests the checker with `python -m unittest tests/symbol_contract_test.py`.

### Mosaic GPU Contract

The portable archive exposes the Mosaic GPU dialect C API and the `mosaic_gpu-serde` pass. Programs cross the compiler
boundary as MLIR bytecode. The [Rust constants][mosaic-gpu] specify serde version 9, `MosaicGpuKernelProto` resource
version 6, and the `mosaic_gpu_v2` XLA FFI target. The private wheel functions `MosaicGpuCompile`, `MosaicGpuUnload`,
and `MosaicGpuClearKernelCache` are outside the supported ABI.

Only the Linux CUDA PJRT plugin links JAX's Mosaic GPU runtime, passes, target support, and custom call registration.
JAX's always-link targets retain the registration. CI checks that each Linux CUDA plugin retains `mosaic_gpu_v2` and
exports only `GetPjrtApi`. CPU, ROCm, macOS, and Windows builds stay free of this CUDA dependency. The symbol checker
rejects CPU archives defining the private `MosaicGpu*` runtime ABI, CUDA driver entry points such as `cuLaunchKernel`,
or cuTile symbols. The compiler and runtime check architecture support when a program requests it.

### Native Triton Compiler

The [C API][triton-compiler] and [Rust bindings][triton] expose XLA's pinned Triton pipeline. A CUDA archive can produce
PTX and HSACO. A ROCm archive can produce HSACO. A CPU archive reports compilation unavailable through the same API.
Compilation runs in process without creating a GPU context. AMD compilation uses embedded device bitcode and works
without an AMD device or a ROCm installation.

CUDA architectures use the canonical `major.minor` spelling. Append `a` when Triton can select architecture-specific
instructions that LLVM needs to lower. The compiler accepts `9.0a`, `10.0a`, `10.3a`, `12.0a` and `12.1a` on both CUDA
archives, and `11.0a` on CUDA 13. It rejects targets that XLA would downgrade for the archive's PTX version.

The caller holds an exclusive guard on the MLIR context while the compiler borrows the module and lowers a clone.
Initialize output fields to zero. Release the owned artifact, entry name, and bounded diagnostics with
`RYFT_XLA_Triton_Compile_Args_Destroy` after either success or failure. Native aborts propagate to the host process.
Version queries return source revisions, compiler availability, and CUDA toolchain versions for cache compatibility. The
revision strings have process lifetime. Release the owned assembler version with `RYFT_XLA_Triton_Versions_Destroy`.

## Contribution

An OpenXLA upgrade affects every crate that builds, loads, or calls the native library. Keep the source pins, release
assets, and Rust bindings in sync.

### Pin the Sources

1. Update `XLA_COMMIT` and `XLA_SHA256` together in [`MODULE.bazel`][bazel-module]. Check `build.rs` for references to
   the previous revision. Change `JAX_COMMIT` and `JAX_SHA256` only when the new XLA revision requires it. Check the
   [Mosaic GPU contract](#mosaic-gpu-contract) when either pin changes.
2. Set `TRITON_COMMIT` to the revision in OpenXLA's `third_party/triton/workspace.bzl`. Bazel verifies the pin when
   generating the revision header for the native version query.
3. Match the pinned OpenXLA toolchain, dependency initialization, [`.bazelversion`][bazel-version], and
   [`.bazelrc`][bazelrc]. Bazel applies overrides from the root module only. Fetch upstream patches at the selected
   revision and verify their integrity hashes. Keep local changes in [`patches/`][patches] and refresh
   `MODULE.bazel.lock`. Riegeli uses Zstandard's static-only API, so keep the Bazel `zstd` headers at the version
   bundled by the workspace's `zstd-sys` dependency.
4. Keep sandboxing enabled so undeclared copies of generated headers cannot shadow declared inputs. Keep the MLIR C API
   dependencies in one target family. Mixing ordinary targets with their `Objects` variants can introduce duplicate
   definitions when Cargo links the entire static library.

Ryft uses unreduced mesh axes to represent partial results on different devices. The
[Shardy patch](patches/xla-shardy-unreduced-axes.patch) pins a revision that accepts these axes at function boundaries
and preserves the reduction operator when importing named shardings. Check `ryft-xla` placement and reduction tests
before changing this pin. A successful native build alone cannot detect an importer that aborts on a partially reduced
input.

### Build and Publish

The [native workflow][build-workflow] **publishes release assets by default**. Before dispatching either mode, check for
an active run on the same branch. A second dispatch in the same mode cancels the first.

#### Verify Existing Archives

For a Rust-only change, set `branch` to the pushed branch name and run the following command. It reads the XLA pin from
that branch and tests Rust consumers against the published `ryft-xla-sys-*` archives. It skips the native build and
publication.

```sh
gh workflow run build_ryft_xla_sys.yaml --repo eaplatanios/ryft --ref "$branch" -f verify_published_only=true
```

The CPU jobs run the PJRT library tests. The GPU jobs test the Triton compiler in the archive. These checks leave the
standalone PJRT plugin archives and execution on GPU hardware untested.

#### Publish New Archives

For each target the workflow builds `ryft-xla-sys-<os>-<arch>-<device>.tar.gz`. For each GPU target it also builds
`pjrt-plugin-<os>-<arch>-<device>.tar.gz` with the same Bazel configuration.

1. Set `XLA_BUILD` in [`MODULE.bazel`][bazel-module] to `1` for a new `XLA_COMMIT`, and increment it to rebuild
   a published commit with different contents. Commit and push the build inputs to a branch. Create and push the
   `ryft-xla-sys-<XLA_COMMIT>-<XLA_BUILD>` tag at that exact Ryft commit. The workflow checks the tag before the build
   and again before publication. Keep published tags fixed unless a move is explicitly approved. Publish using the
   existing tag. Using `target_commitish` for a commit that changes workflow files can require permission to write
   workflows.
2. Set `branch` to the pushed branch name and dispatch the build.

   ```sh
   gh workflow run build_ryft_xla_sys.yaml --repo eaplatanios/ryft --ref "$branch"
   ```

   Locate the run in the workflow's run list and set `run_id` to its ID to check progress. A full build can take several
   hours.

   ```sh
   gh run view "$run_id" --repo eaplatanios/ryft --json status,conclusion
   ```

3. After publication, set `XLA_COMMIT` and `XLA_BUILD` to their values in `MODULE.bazel`. Confirm the release records
   the expected Ryft commit and run. Download the final assets into a new directory and hash those exact bytes.

   ```sh
   directory=$(mktemp -d)
   gh release download "ryft-xla-sys-$XLA_COMMIT-$XLA_BUILD" --repo eaplatanios/ryft --pattern '*.tar.gz' \
     --dir "$directory"
   shasum -a 256 "$directory"/*.tar.gz
   ```

4. Compare any intermediate artifacts used for verification with the published files. Update
   `BuildConfiguration::precompiled_artifact_name`, `precompiled_artifact_url_prefix`, and
   `precompiled_artifact_checksum` in `build.rs` as needed. Use only the final checksums. Verify a downstream consumer
   links against the published archive on every affected platform.

### Check the Bindings and Consumers

1. Compare `xla/pjrt/c/pjrt_c_api.h` and the extension headers at both OpenXLA revisions. Include extensions outside the
   generator's input list. Update the input headers and exported symbols where needed.
2. Regenerate against the matching native headers with `generate-bindings`. Review `OUT_DIR/bindings.rs` and follow the
   [binding audit][binding-audit] before updating `src/bindings.rs`. Preserve the manual prelude and remove declarations
   owned by the handwritten FFI modules.
3. Keep the [PJRT wrappers][pjrt-source] and [extensions][pjrt-extensions] in sync, including new extension modules,
   options, convenience functions, documentation, and tests. Check the C++ and Rust [distributed runtime
   bindings][distributed] and synchronize [`src/protos.rs`][protos] with the relevant upstream `.proto` files.
4. Inspect LLVM, MLIR, StableHLO, and Triton at the revisions selected by OpenXLA. Check dialect definitions, including
   StableHLO's `VhloDialect.td`, against [`ryft-mlir`][ryft-mlir] and downstream consumers.
5. Run the [archive checks](#native-archive-contract) with the pinned roots and final archive, then the full library
   tests for affected crates. Record hardware coverage separately. Update the changelog of each crate whose public
   surface, bindings, or tests changed.

## Further Examples

- The [MLIR example][mlir-example] builds and verifies a StableHLO function that squares three samples. The [PJRT
  example][pjrt-example] compiles it with the built-in CPU plugin and reads back the result.
- The [XLA example][xla-example] computes the energy of a sampled signal. Changing the sample values lets XLA reuse the
  compiled code. Appending a zero changes the shape and requires a new specialization.

[archive-tests]: https://docs.rs/crate/ryft-xla-sys/latest/source/tests/archive_contract_test.py
[bazel-build]: https://docs.rs/crate/ryft-xla-sys/latest/source/BUILD.bazel
[bazel-module]: https://docs.rs/crate/ryft-xla-sys/latest/source/MODULE.bazel
[bazel-version]: https://docs.rs/crate/ryft-xla-sys/latest/source/.bazelversion
[bazelrc]: https://docs.rs/crate/ryft-xla-sys/latest/source/.bazelrc
[binding-audit]:
  https://github.com/eaplatanios/ryft/blob/16620ac374eccd9a/.agents/skills/upgrade-xla/references/bindings.md
[bindings]: https://docs.rs/crate/ryft-xla-sys/latest/source/src/bindings.rs
[build]: https://docs.rs/crate/ryft-xla-sys/latest/source/build.rs
[build-workflow]:
  https://github.com/eaplatanios/ryft/blob/16620ac374eccd9a/.github/workflows/build_ryft_xla_sys.yaml
[distributed]: https://docs.rs/crate/ryft-xla-sys/latest/source/src/distributed.rs
[guide]: https://platanios.ai/ryft/
[guide-low-level-bindings]: https://platanios.ai/ryft/reference/low-level-bindings.html
[lib]: https://docs.rs/crate/ryft-xla-sys/latest/source/src/lib.rs
[manifest]: https://docs.rs/crate/ryft-xla-sys/latest/source/Cargo.toml.orig
[mlir-context]: https://docs.rs/crate/ryft-mlir/latest/source/src/context.rs
[mlir-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/README.md#example
[mlir-stablehlo]: https://docs.rs/crate/ryft-mlir/latest/source/src/dialects/stable_hlo/mod.rs
[mosaic-gpu]: https://docs.rs/crate/ryft-xla-sys/latest/source/src/mlir/dialects/mosaic/gpu.rs
[neuron]: https://awsdocs-neuron.readthedocs-hosted.com/en/v2.34.0/neuron-runtime/guides/nrt-developer-guide.html
[patches]: https://docs.rs/crate/ryft-xla-sys/latest/source/patches/
[pjrt-distributed]: https://docs.rs/crate/ryft-pjrt/latest/source/src/distributed.rs
[pjrt-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md#example
[pjrt-extensions]: https://docs.rs/crate/ryft-pjrt/latest/source/src/extensions/
[pjrt-lib]: https://docs.rs/crate/ryft-pjrt/latest/source/src/lib.rs
[pjrt-plugins]: https://docs.rs/crate/ryft-pjrt/latest/source/src/plugins.rs
[pjrt-plugins-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md#using-another-plugin
[pjrt-source]: https://docs.rs/crate/ryft-pjrt/latest/source/src/
[protos]: https://docs.rs/crate/ryft-xla-sys/latest/source/src/protos.rs
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[ryft-mlir]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/README.md
[ryft-pjrt]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md
[ryft-xla]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md
[symbol-tests]: https://docs.rs/crate/ryft-xla-sys/latest/source/tests/symbol_contract_test.py
[triton]: https://docs.rs/crate/ryft-xla-sys/latest/source/src/triton.rs
[triton-compiler]: https://docs.rs/crate/ryft-xla-sys/latest/source/src/c%2B%2B/triton_compiler.h
[xla-cache-keys]: https://docs.rs/crate/ryft-xla/latest/source/src/compilation/keys.rs
[xla-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#example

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
