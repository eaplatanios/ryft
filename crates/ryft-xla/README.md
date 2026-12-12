<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-xla-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-xla-wordmark.svg"
      alt="ryft-xla" width="338">
  </picture>
</h1>

<p align="center">
  XLA backend for Ryft
</p>

> [!WARNING]
> `ryft` is currently a work in progress and is evolving very actively. APIs and module or crate boundaries may change.

This crate provides an XLA backend functionality for Ryft. It builds on [`ryft-core`](../ryft-core) for core
abstractions, [`ryft-mlir`](../ryft-mlir) for MLIR bindings, and [`ryft-pjrt`](../ryft-pjrt) for the PJRT runtime
interface. `ryft-xla` is where traced Ryft programs are lowered to [StableHLO](https://openxla.org/stablehlo),
partitioned via [Shardy](https://github.com/openxla/shardy), and executed through PJRT.

Note that this crate forwards the following feature flags directly to `ryft-pjrt`: `cuda-12`, `cuda-13`, `rocm-10`,
`tpu`, `neuron`, `metal`, and `mps`. For information on what those flags represent and guidance on how to use them,
refer to [`crates/ryft-xla-sys/README.md`](../ryft-xla-sys/README.md).

On CUDA, printing or checking an assertion that reads device data requires the CUDA 12.8 driver entry point
`cuMemcpyBatchAsync`. Refer to the
[CUDA copy semantics](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__MEM.html) for how
source access order lets the callback finish reading each borrowed operand before returning, even if a later stream
synchronization fails. When the driver lacks that entry point, the callback returns `Unavailable` for non-empty
operand reads.

Kernel platform integrations live in the crates of their platforms (e.g., the `xla` feature of
[`ryft-cuda`](../ryft-cuda)), not in this crate. Sessions install no platform kernel runtime, so add
the provider that such a crate exposes as `xla::runtime_provider()` to the session's `RuntimeExtensions` with
`RuntimeExtensions::with_provider`. The CUDA and ROCm providers require an unsafe attestation for all native kernels
executed by sessions using the provider. Their safety contracts cover persisted executables, buffer accesses, and
capture on shared device contexts through teardown.

## Coming Soon

`ryft-xla` is expected to grow into the main home for XLA-specific functionality.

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
