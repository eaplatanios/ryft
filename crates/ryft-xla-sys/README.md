<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-xla-sys-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-xla-sys-wordmark.svg"
      alt="ryft-xla-sys" width="460">
  </picture>
</h1>

<p align="center">
  Rust bindings for XLA
</p>

This library contains low-level Rust bindings for components of the [XLA compiler](https://openxla.org/xla)
that are used by the `ryft` framework. Specifically, it contains bindings for:

- [MLIR](https://mlir.llvm.org/), including the [StableHLO dialect](https://openxla.org/stablehlo) that is used by XLA.
  The `ryft-mlir` crate provides a higher-level safe API for interacting with the MLIR bindings.
- [PJRT](https://openxla.org/xla/pjrt), including support for a built-in CPU-only plugin and support for loading
  arbitrary PJRT plugins. The `ryft-pjrt` crate provides a higher-level safe API for interacting with the PJRT bindings.
- [Protobuf](https://protobuf.dev/) message definitions that are used by XLA and which are often used when interacting
  with PJRT plugins.
- Bindings for the distributed runtime service and client that is provided by XLA and which is used by
  [JAX](https://docs.jax.dev/en/latest/).

This is a `-sys` crate, meaning that it handles locating native artifacts (in this case also potentially donwloading
them, as explained further down) and wiring the linker, and it is not intended to be used directly. Instead, users are
advised to use the higher-level safe APIs provided by the `ryft-mlir` and `ryft-pjrt` crates.

## Dependencies

This crate depends on a static XLA library that it is linked to at build time. This library can be built from source
using Bazel (though that is not supported when using `cargo vendor` since it requires network access) or it can be
provided as a precompiled archive using the `RYFT_XLA_SYS_ARCHIVE` environment variable. Note that, by default this
crate will attempt to download a precompiled archive from GitHub releases of `ryft`, if one can be found for the target
platform and `RYFT_XLA_SYS_ARCHIVE` is not set.

Cargo selects the CPU archive by default. On Linux, the `triton` feature selects the GPU archive for the enabled
backend feature. When several GPU features are enabled, Cargo selects CUDA 13, CUDA 12, then ROCm 10 in that order
because CUDA archives can compile both PTX and HSACO. CUDA archives are built for Linux x86-64 and AArch64. The
ROCm 10 archive is built for Linux x86-64. `RYFT_XLA_SYS_ARCHIVE` overrides the selection.

Furthermore, this crate has optional features for loading PJRT plugins for various kinds of accelerators, each having
potentially different build time and runtime requirements:

- **`cuda-12`:** Enables support for loading the PJRT [CUDA 12](https://docs.nvidia.com/cuda/) plugin for leveraging
  CUDA-enabled GPUs by Nvidia. If this feature is enabled, similar to what happens with the static XLA library,
  the corresponding PJRT plugin can be built from source using Bazel (though that is not supported when using
  `cargo vendor` since it requires network access) or it can be provided as a precompiled archive using the
  `PJRT_PLUGIN_CUDA_12_LIB` environment variable. Note that, by default this crate will attempt to download
  a precompiled plugin from GitHub releases of `ryft`, if one can be found for the target platform and
  `PJRT_PLUGIN_CUDA_12_LIB` is not set. Note that this plugin has various runtime dependencies that are not included
  in the shared library provided by this feature, including but not limited to: `cublas`, `cudart`, `cudnn`, `cufft`,
  `cupti`, `cusolver`, `cusparse`, `nccl`, `nvjitlink`, `nvptxcompiler`, `nvrtc`, and `nvshmem`. For Ubuntu 24.04 on
  x86-64, you can install these dependencies using the following commands:

  ```bash
  wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb
  sudo apt update -y
  sudo apt install cuda-toolkit-12-9 \
    libcublas-12-9 \
    cuda-cudart-12-9 \
    cuda-nvrtc-12-9 \
    libcufft-12-9 \
    libnvjitlink-12-9 \
    libcudnn9-cuda-12 \
    libcudnn9-dev-cuda-12
  ```

- **`cuda-13`:** Enables support for loading the PJRT [CUDA 13](https://docs.nvidia.com/cuda/) plugin for leveraging
  CUDA-enabled GPUs by Nvidia. If this feature is enabled, similar to what happens with the static XLA library,
  the corresponding PJRT plugin can be built from source using Bazel (though that is not supported when using
  `cargo vendor` since it requires network access) or it can be provided as a precompiled archive using the
  `PJRT_PLUGIN_CUDA_13_LIB` environment variable. Note that, by default this crate will attempt to download
  a precompiled plugin from GitHub releases of `ryft`, if one can be found for the target platform and
  `PJRT_PLUGIN_CUDA_13_LIB` is not set. Note that this plugin has various runtime dependencies that are not included
  in the shared library provided by this feature, including but not limited to: `cublas`, `cudart`, `cudnn`, `cufft`,
  `cupti`, `cusolver`, `cusparse`, `nccl`, `nvjitlink`, `nvptxcompiler`, `nccl`, `nvrtc`, and `nvshmem`. For Ubuntu
  24.04 on x86-64, you can install the CUDA 13.4 dependencies used by the pinned build with these commands:

  ```bash
  wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb
  sudo apt update -y
  sudo apt install cuda-toolkit-13-4 \
    libcublas-13-4 \
    cuda-cudart-13-4 \
    cuda-nvrtc-13-4 \
    libcufft-13-4 \
    libnccl2 \
    libnvjitlink-13-4 \
    libcudnn9-cuda-13 \
    libcudnn9-dev-cuda-13
  ```

  You might also need to install `nvshmem` version 3 specifically if version 5 is installed for your system by default.
  You can do that with a command similar to this:

  ```bash
  pip install nvidia-nvshmem-cu13==3.3.20 --target /usr/lib/nvshmem3 --no-deps
  ```

  Then, you will need to add this path to your `LD_LIBRARY_PATH`: `/usr/lib/nvshmem3/nvidia/nvshmem/lib`.

- **`rocm-10`:** Enables support for loading the PJRT [ROCm 10](https://rocm.docs.amd.com/) plugin for leveraging
  ROCm-enabled GPUs by AMD. If this feature is enabled, similar to what happens with the static XLA library,
  the corresponding PJRT plugin can be built from source using Bazel (though that is not supported when using
  `cargo vendor` since it requires network access) or it can be provided as a precompiled archive using the
  `PJRT_PLUGIN_ROCM_10_LIB` environment variable. Note that, by default this crate will attempt to download
  a precompiled plugin from GitHub releases of `ryft`, if one can be found for the target platform and
  `PJRT_PLUGIN_ROCM_10_LIB` is not set. Note that this plugin has various ROCm runtime dependencies that are not
  included in the shared library provided by this feature. The pinned XLA build uses AMD's ROCm 10.2.0 multiarch
  distribution. Install a compatible AMD GPU driver, then use the matching runtime distribution with these commands:

  ```bash
  wget https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-multiarch-10.2.0.tar.gz
  sha256sum --check <<'SHA256'
  6ac0b54de1a410b9727c37607c4c2cb6b4795c3db0a9b01393bccc8d8d01e87b  therock-dist-linux-multiarch-10.2.0.tar.gz
  SHA256
  mkdir -p rocm-10.2.0
  tar -xzf therock-dist-linux-multiarch-10.2.0.tar.gz -C rocm-10.2.0
  export LD_LIBRARY_PATH="$PWD/rocm-10.2.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  ```

- **`tpu`:** Enables support for loading the PJRT [TPU](https://cloud.google.com/tpu) plugin for leveraging
  TPUs by Google. If this feature is enabled, this crate will attempt to download a precompiled plugin provided
  by Google, if one can be found for the target platform and `PJRT_PLUGIN_TPU_LIB` is not set. Similar to the other
  feature flags, `PJRT_PLUGIN_TPU_LIB` can be used to provide a path to the precompiled plugin to avoid downloading it.
  Note that, in contrast to some of the other PJRT plugins, the TPU plugin is closed source and thus cannot be built
  from source.

- **`neuron`:** Enables support for loading the PJRT [AWS Neuron](https://awsdocs-neuron.readthedocs-hosted.com/) plugin
  for leveraging Inferentia and Trainium accelerators by Amazon. If this feature is enabled, this crate will attempt to
  download a precompiled plugin provided by Amazon, if one can be found for the target platform and
  `PJRT_PLUGIN_NEURON_LIB` is not set. Similar to the other feature flags, `PJRT_PLUGIN_NEURON_LIB` can be used to
  provide a path to the precompiled plugin to avoid downloading it. Note that, in contrast to some of the other PJRT
  plugins, the AWS Neuron plugin is closed source and thus cannot be built from source. Also note that this plugin has
  various AWS Neuron SDK runtime dependencies that are not included in the shared library provided by this feature.
  For Ubuntu, you can install these dependencies using the following commands:

  ```bash
  wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo apt-key add -
  echo "deb [signed-by=/usr/share/keyrings/neuron-keyring.gpg] https://apt.repos.neuron.amazonaws.com noble main" | sudo tee /etc/apt/sources.list.d/neuron.list
  sudo apt update -y
  sudo apt install -y \
    aws-neuronx-dkms \
    aws-neuronx-collectives \
    aws-neuronx-runtime-lib \
    aws-neuronx-tools
  ```

- **`metal`:** Enables support for loading the PJRT [Metal](https://developer.apple.com/metal/jax/) plugin for
  leveraging Apple Silicon accelerators. If this feature is enabled, this crate will attempt to download a precompiled
  plugin provided as part of [JAX Metal](https://pypi.org/project/jax-metal/), if one can be found for the target
  platform and `PJRT_PLUGIN_METAL_LIB` is not set. Similar to the other feature flags, `PJRT_PLUGIN_METAL_LIB` can be
  used to provide a path to the precompiled plugin to avoid downloading it. Note that, in contrast to some of the other
  PJRT plugins, the Metal plugin is closed source and thus cannot be built from source.

- **`mps`:** Enables support for loading the PJRT [jax-mps](https://pypi.org/project/jax-mps/) plugin for leveraging
  Apple Silicon accelerators through MPS and MLX. If this feature is enabled, this crate will attempt to download a
  precompiled plugin provided as part of `jax-mps`, if one can be found for the target platform and
  `PJRT_PLUGIN_MPS_LIB` is not set. Similar to the other feature flags, `PJRT_PLUGIN_MPS_LIB` can be used to provide a
  path to the precompiled plugin to avoid downloading it. The `jax-mps` plugin also requires its `mlx.metallib` shader
  library to be located next to the plugin library at runtime. Unlike the `metal` feature, this uses the open-source
  `jax-mps` project rather than Apple's JAX Metal package. Building it from source is not supported by this crate
  because `jax-mps` uses its own CMake-based build.

Note that, in cases where precompiled binaries are downloaded, the build script of this crate will verify their SHA-256
checksums and will make sure to cache them for future builds.

Note that for offline builds (e.g., when using `cargo vendor`), you must use the aforementioned environment variables to
provide precompiled binaries that you have already downloaded ahead of time.

### Precompiled Artifacts and Supported Platforms

Currently, precompiled binaries are only available for the following target platforms:

- **`ryft-xla-sys` Static Library:**
    - Linux `x86_64`
    - Linux `aarch64`
    - MacOS `aarch64`
    - Windows `x86_64`
- **PJRT Plugins for CUDA 12 & 13, ROCm 10, TPUs, and AWS Neuron:**
    - Linux `x86_64`
- **PJRT Plugin for Metal (JAX Metal):**
    - MacOS `aarch64`
- **PJRT Plugin for MPS (`jax-mps`):**
    - MacOS `aarch64`

The CUDA 12 plugin targets compute capability 6.0 or newer, following the pinned Eigen headers' minimum. CUDA 12 and
CUDA 13 build rows prove that the plugins and their native dependencies compile and link. They do not claim GPU
execution. Executable Mosaic GPU and cuTile seam probes require the dedicated Linux NVIDIA workflow, a supported
compute capability, NVIDIA driver r580 or newer, CUDA Toolkit 13.1 or newer, and the pinned cuTile toolchain.

### Native Archive Contract

The static library archive contains one main library under `lib/`, public C/C++ headers under `include/`, Protobuf
sources and descriptors under `proto/`, and MLIR TableGen inputs under `td/`. Archive construction normalizes member
ordering, timestamps, ownership, and permissions so identical inputs produce byte-identical release artifacts. Archive
tests reject missing or duplicate canonical paths and incidental libraries. On macOS, they also require every object
in the static library to include a platform version command, including the objects that embed XLA's LLVM bitcode.

Validate the source and archive contracts with `tests/symbol_contract_test.py`, passing `--archive` and the exact JAX,
OpenXLA, LLVM/MLIR, `ryft-xla-sys`, and `ryft-mlir` source roots through the corresponding `--*-root` options. The
checker compares pinned and local source surfaces, deliberately excludes TPU, and derives the required native symbols
in memory before checking the finished archive. CI runs this combined check once and uses `python -m unittest
tests/symbol_contract_test.py` to test the checker itself. No generated Pallas inventory or symbol list files are
shipped in Cargo source packages or native release archives.

### Mosaic GPU Contract

The portable archive exposes the pinned Mosaic GPU dialect C API and the `mosaic_gpu-serde` pass. Its Rust constants
record serde version 9, `MosaicGpuKernelProto` resource version 4, and the `mosaic_gpu_v2` XLA FFI target. Programs
cross the compiler boundary as MLIR bytecode; the private wheel functions `MosaicGpuCompile`, `MosaicGpuUnload`, and
`MosaicGpuClearKernelCache` are not a supported ABI.

Only the Linux CUDA PJRT plugin links JAX's Mosaic GPU runtime, passes, target support, and custom-call registration.
The registration is retained through JAX's always-link targets, and the build workflow asserts that every Linux CUDA
plugin retains the `mosaic_gpu_v2` registration while exporting only `GetPjrtApi`. CPU, ROCm, macOS, and Windows
builds remain free of that CUDA-only dependency; `tests/symbol_contract_test.py` rejects CPU archives that define the
private `MosaicGpu*` runtime ABI, CUDA Driver API entry points such as `cuLaunchKernel`, or cuTile symbols. The native
linkage does not impose a closed list of SM architectures; runtime and compiler capability checks remain authoritative.

### Native Triton Compiler

The native archive exposes XLA's pinned Triton pipeline through [C bindings](src/c++/triton_compiler.h) and the Rust
`triton` module. CUDA-configured archives support PTX and HSACO compilation; ROCm-configured archives support HSACO.
CPU-only archives report compilation unavailable through the same interface. Compilation runs in process without
creating a GPU context and retains ordinary XLA failure semantics. AMD compilation uses embedded device bitcode and
does not require an AMD device or ROCm installation.

The compiler borrows an MLIR module under an exclusive context guard and lowers a clone, preserving the original.
Results contain owned artifact buffers, resource metadata and bounded diagnostics; callers release owned buffers
through the matching destroy function. Version queries expose source revisions, compiler availability and CUDA toolchain
versions for cache compatibility. [`ryft-triton`](../ryft-triton/README.md) owns portable lowering, target admission and
artifact validation; its guide documents supported kernels, configuration, cancellation and hardware qualification.
Native ABI and ownership details are documented in the C header and Rust bindings.

## Contribution

When upgrading the OpenXLA commit used by this crate, treat it as a cross-crate change and follow this checklist:

1. Update all references to the old commit in this crate.
    - Update `XLA_COMMIT` and `XLA_SHA256` in `MODULE.bazel`.
    - Update any `build.rs` references that still point to the old commit.
    - Update `JAX_COMMIT` and `JAX_SHA256` only when required by the selected OpenXLA commit.
    - Set `TRITON_COMMIT` in `MODULE.bazel` to the revision in the selected OpenXLA tree's
      `third_party/triton/workspace.bzl`. Bazel verifies this pin when generating the source revision header for the
      native version query.
    - Update the root module overrides for OpenXLA's toolchain and patched dependencies. Bazel only applies overrides
      from the root module. Fetch upstream patches from the selected OpenXLA commit and verify their integrity hashes.
      Keep Ryft-specific patches in `patches/`.
    - Align `.bazelversion` and dependency initialization with the selected OpenXLA sources. Keep Bazel sandboxing
      enabled as unsandboxed actions can pick up undeclared, checked-in generated headers from third-party repositories
      instead of the generated headers supplied by their declared dependencies.
    - Keep MLIR C API dependencies in one target family as mixing normal targets with their `Objects` variants
      introduces duplicate definitions. Cargo links the merged archive with `+whole-archive` to retain upstream
      registration-only objects, including the PJRT CPU compiler.
2. Rebuild and publish precompiled `ryft-xla-sys` artifacts using `.github/workflows/build_ryft_xla_sys.yaml`.
    - GPU jobs build the static archive and the PJRT plugin with the same Bazel configuration. Expect both
      `ryft-xla-sys-<os>-<arch>-<device>.tar.gz` and `pjrt-plugin-<os>-<arch>-<device>.tar.gz` for each GPU row.
    - Make sure your OpenXLA upgrade changes are committed and pushed to a branch before triggering the workflow.
    - Create and push `ryft-xla-sys-<XLA_COMMIT>` at that exact build commit. The workflow checks the tag before
      building and again before publication, and records the build commit and run in the release. Publish using the
      existing tag. Passing the branch commit as `target_commitish` can require workflow-write permission when that
      commit changes workflow files. Do not move an existing published tag without explicit approval.
    - Trigger the GitHub workflow that builds `ryft-xla-sys` on the branch that contains your changes:
      ```bash
      gh workflow run build_ryft_xla_sys.yaml --repo eaplatanios/ryft --ref <branch-name>
      ```
    - You can use the following command to check the run status periodically:
      ```bash
      gh run view <run-id> --repo eaplatanios/ryft --json status,conclusion
      ```
      This workflow can take a couple of hours because it builds multiple platform-specific artifacts.
    - After successful publication, download the finalized release assets for checksum verification:
      ```bash
      gh release download ryft-xla-sys-<XLA_COMMIT> \
        --repo eaplatanios/ryft \
        --pattern '*.tar.gz' \
        --dir /tmp/ryft-xla-sys-release
      ```
    - Confirm that the release tag follows the expected format (`ryft-xla-sys-<XLA_COMMIT>`), and then compute
      the updated SHA-256 checksum for every downloaded asset from its final bytes:
      ```bash
      shasum -a 256 /tmp/ryft-xla-sys-release/*.tar.gz
      ```
      Compare final bytes with any workflow artifacts used for earlier checks. Intermediate hashes must not replace
      finalized release checksums.
    - For Rust-only consumer fixes after publication, reuse the consumer matrix against the existing
      release without rebuilding or replacing native artifacts. Its release tag comes from the checked-out XLA pin:
      ```bash
      gh workflow run build_ryft_xla_sys.yaml \
        --repo eaplatanios/ryft \
        --ref <branch-name> \
        -f verify_published_only=true
      ```
    - After the workflow publishes release artifacts for the new `XLA_COMMIT`, update these functions in `build.rs`:
        - `BuildConfiguration::precompiled_artifact_name`
        - `BuildConfiguration::precompiled_artifact_url_prefix`
        - `BuildConfiguration::precompiled_artifact_checksum`
3. Compare the old and new `xla/pjrt/c/pjrt_c_api.h` headers:
    - Regenerate bindings with the `generate-bindings` feature and sync `src/bindings.rs`.
    - Update any affected `ffi` modules in `crates/ryft-pjrt/src`.
    - Optionally, you can use `git diff <old_commit> <new_commit> xla/pjrt/c` in a checkout of the OpenXLA code
      repository to better understand what changed in the PJRT C API headers.
4. Compare all PJRT extension headers referenced by `pjrt_c_api.h` between the old and new commits.
    - Update `src/bindings.rs` and any affected modules in `crates/ryft-pjrt/src/extensions`.
    - If a new extension was added upstream, add a new module in `crates/ryft-pjrt/src/extensions` and include
      corresponding documentation and tests following existing repository conventions.
5. Compare Protobuf messages referenced by `src/protos.rs` with the corresponding upstream `.proto` files and update
   any stale message definitions.
6. Update `crates/ryft-xla-sys/CHANGELOG.md` as needed.
7. Propagate the changes through `crates/ryft-pjrt`, make sure that tests pass, and update
   `crates/ryft-pjrt/CHANGELOG.md` as needed.
8. Check whether the OpenXLA upgrade changed LLVM; if it did, update `crates/ryft-mlir` as needed, and final update
   `crates/ryft-mlir/CHANGELOG.md` as needed. Note that you may have to do this if the XLA upgrade resulted in a new
   StableHLO version being supported by our built-in PJRT plugins. If that is the case, you should refer to the
   [StableHLO repository](https://github.com/openxla/stablehlo/blob/main/stablehlo/dialect/VhloDialect.td#L29)
   for information on what changed.
9. Audit downstream crates in this repository and apply any compatibility fixes required by the new XLA revision,
   also updating their corresponding `CHANGELOG.md` files as needed.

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
