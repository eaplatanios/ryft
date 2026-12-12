<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-rocm-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-rocm-wordmark.svg"
      alt="ryft-rocm" width="407">
  </picture>
</h1>

`ryft-rocm` owns concrete HSACO artifacts and the HIP launcher used by Ryft's direct Triton adapter. It does not
compile kernels, allocate outer program buffers, or create streams. The embedding runtime supplies a primary-context
stream and pointer arguments and retains them through its existing asynchronous completion fence.

The driver contract is HIP **7.13 or 7.17** on 64-bit Linux. Runtime major/minor are checked before versioned device
properties or module APIs are used. Missing libraries, incompatible versions, graph capture, unsupported targets, and
invalid launch geometry produce explicit errors. AMD hardware execution remains unqualified; deterministic native-call
injection tests establish ownership and validation behavior, not hardware correctness.

The launcher retains modules in a bounded cache across all device contexts. Eviction synchronizes the owning context
before unloading a module and releasing its primary-context retain. Explicit shutdown follows the same ordering and
is retryable after a native cleanup failure. Destructor failures are exposed through `Error::take_cleanup_errors`;
resources that cannot safely be released remain retained rather than invalidating pending work.

No stream in a context being evicted or shut down may participate in graph capture, and no graph may refer to its
cached modules. The caller owns memory bounds, permissions, alias legality, stream ordering and completion. These
obligations form the safety contract of the borrowed-handle constructors and launch/shutdown functions.

## XLA integration

By default, this crate does not depend on PJRT or XLA. The optional `xla` feature adds `ryft_rocm::xla`.
`RocmKernelCustomCallAdapter` builds XLA custom calls from HSACO artifacts, and the ROCm kernel runtime executes calls
to `ROCM_KERNEL_CUSTOM_CALL_TARGET` (i.e., `ryft.kernel.rocm`). Add `ryft_rocm::xla::runtime_provider()` to the
session's `RuntimeExtensions` with `RuntimeExtensions::with_provider`. Creating this provider is unsafe because the
caller vouches for each native image and its ABI in every submitting session, including restored executables, and
coordinates graph capture across shared contexts until teardown. The `rocm-10` feature includes `xla` and selects the
ROCm PJRT plugin. Custom call construction and validation run on hosts without HIP, and the runtime has never been run
on an AMD GPU.

## Native source contract

Headers were read from AMD's configured
[`therock-dist-linux-gfx908-7.13.0.tar.gz`](https://repo.amd.com/rocm/tarball/therock-dist-linux-gfx908-7.13.0.tar.gz)
archive. The inspected headers identify HIP `7.13.99004`, source revision `3309c6114a`. Only the archive prefix needed
for the headers was downloaded; its full distribution checksum was not verified. The exact header hashes are:

- `hip_runtime_api.h`: `2b10f6e53712d7d6fdc09ad74f1b8eb7feb7bbb0a71598d60ee408d19446df07`
- `hip_version.h`: `1b328b56af5a6779c8d0c1bdbd5deaa060e81aea574d28a25630bbdead9348e4`

TheRock 10.2.0 ships HIP 7.17. AMD's Ubuntu 24.04
[`amdrocm-runtime-dev10.2` package](https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/pool/main/amdrocm-runtime-dev10.2_10.2.0-2_amd64.deb)
reports HIP `7.17.26434`. Its `hip_runtime_api.h` matches the
[10.2 release source](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/hip/include/hip/hip_runtime_api.h)
and has SHA-256 `06d7c70c870d4306087291d5559f3077a78719863470e6348e309fc62028bfed`.
Both versions declare the same device properties fields and all 17 entry points used by this crate.

The effective properties symbol is `hipGetDevicePropertiesR0600`. Its structure size, alignment and architecture-field
layout were checked by a native Linux/aarch64 C probe and Linux/x86_64 compile-time assertions. No HIP runtime was
loaded by these layout checks.

## Artifact admission and fixtures

Artifacts must be little-endian ELF64 AMD HSA code objects v5, with one global entry function and its 64-byte `.kd`
descriptor. The bounded reader checks ELF table ranges, MessagePack metadata, pointer argument offsets and sizes,
wavefront and workgroup requirements, and descriptor resource fields and relative entry address. Hidden arguments,
dynamic stack, scalar arguments and unsupported metadata layouts are rejected before module loading. The current
base architecture set is `gfx908`, `gfx90a`, and `gfx942`; explicit XNACK and SRAM ECC requirements must match
the runtime device. Architecture admission is a compiler contract, not a claim of device execution qualification.

The `src/fixtures` vector and IEEE matrix multiplication HSACO files were generated for `gfx942` by the optional
`ryft-xla-sys` compiler worker with XLA `eb6b90ed013f511eca088c52f541f3c0819f919e`, JAX
`a7606f995e1a92707cbeb257e487fa53e7abe84b`, and Triton `a77e7c793abc0d0c923a9afb275058e2fe57a198`.
Both have three global pointers, a 256-thread workgroup and zero static LDS. Matrix multiplication additionally
requires 4096 bytes of dynamic LDS, supplied by the compiler's launch metadata. The native target spelling
`amdgcn-unknown-amdhsa-amdgiz-gfx942` comes from the pinned XLA AMDGPU target triple.

Run deterministic ownership and artifact validation with `cargo test -p ryft-rocm --lib`. These tests require no HIP
runtime or AMD device; the fixture reader uses actual compiler products and native ownership tests use injected
function pointers whose handles never refer to device memory.
