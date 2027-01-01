# Platform Support

This page records which combinations of operating system, processor, XLA platform and kernel compiler have run Ryft
programs, and what each run showed. Each test has one of four outcomes.

- **passed**: a program ran on that combination, completed and passed its assertions, and its output or the platform's
  own log shows that it ran on the stated platform and devices.
- **failed**: such a run did not complete or did not pass its assertions.
- **untested**: the runs listed on this page do not establish the outcome.
- **unsupported**: Ryft lacks this capability or rejects the combination by design.

A skipped test, a test count of zero or a fallback to another code path does not count as a pass. That matters for
XLA, because `Session::new()` uses the CPU without an error when an accelerator plugin fails to load. A Cargo feature,
a published native archive or a job in the repository's CI is not evidence either, so this page lists them separately
from the runs. Each **passed** cell names its evidence, which [Evidence](#evidence) describes.

## Checking Your Own Machine

To find out where your own program runs, read the platform and the devices of its session, as
[Sessions and Platforms](../xla/sessions-and-platforms.md) shows, and request an accelerator explicitly with
`Session::builder().platform(...)`, so that a plugin that fails to load becomes an error. Before the first run on an
accelerator, make the three checks of [Accelerator Plugins](../getting-started/installation.md#accelerator-plugins)
in Installation. On the DGX Spark below, `Session::new()` chose the CPU while the CUDA 13.4 runtime libraries were
missing from the loader's search path. The explicit request failed with a plugin loading error that named
`libnvrtc-builtins.so.13.4`, and `ldd` listed the same file. The system's CUDA 13.0 toolkit alone did not satisfy the
plugin.

## XLA Platforms

Find your target and feature in [Building Ryft](#building-ryft), then check [Running a Program](#running-a-program) for
the operations that ran on that combination. [Kernel Compilers](#kernel-compilers) covers kernel launches.

### Building Ryft

The first row uses the Reference backend, the built-in `Array`, which needs no native code. The other rows use XLA.
"Published native files" lists what the build script of `ryft-xla-sys` downloads for each target. See the
[native library README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#precompiled-artifacts-and-supported-platforms)
for the runtime requirements.

| Target | Platform | `ryft` features | Published native files | Build |
|---|---|---|---|---|
| macOS `aarch64`, Linux `aarch64` | Reference | `default-features = false` | None needed | **passed** (M1, S1) |
| macOS `aarch64` | CPU | `xla` | CPU archive | **passed** (M2) |
| Linux `aarch64` | CPU | `xla` | CPU archive | **passed** (S1) |
| Linux `x86_64` | CPU | `xla` | CPU archive | **untested** (C1) |
| Windows `x86_64` | CPU | `xla` | CPU archive | **untested** (C2) |
| macOS `x86_64`, Windows `aarch64` | CPU | `xla` | None, so the build script tries a Bazel source build | **untested** |
| Linux `aarch64` | CUDA, NVIDIA GB10 | `cuda-13` | CPU archive and CUDA 13 plugin | **passed** (S2) |
| Linux `aarch64` | CUDA | `cuda-12` | CPU archive and CUDA 12 plugin | **untested** |
| Linux `x86_64` | CUDA | `cuda-12` or `cuda-13` | CPU archive and the matching plugin | **untested** |
| Linux `x86_64` | ROCm | `rocm-10` | CPU archive and ROCm 10 plugin | **untested** |
| Linux `aarch64` | ROCm | `rocm-10` | CPU archive only, so the build script tries a Bazel source build for the plugin | **untested** |
| Linux `x86_64` | TPU | `tpu` | CPU archive and Google's `libtpu` wheel | **untested** |
| Linux `x86_64` | Neuron | `neuron` | CPU archive and Amazon's `libneuronxla` wheel | **untested** |
| macOS `aarch64` | Metal | `metal` | CPU archive and Apple's `jax-metal` wheel | **untested** |
| macOS `aarch64` | MPS | `mps` | CPU archive and the `jax-mps` wheel | **untested** |

### Running a Program

"Eager" means dispatching one operation at a time from Rust, as in [Eager Execution](../xla/eager-execution.md).
"Compiled" means compiling a function with `jit` and calling it again. "Sharding" covers placement across several
devices of one process, as in [Meshes and Sharded Arrays](../sharding/meshes-and-sharded-arrays.md). "Prints and
assertions" are the host callbacks of [Debugging](../xla/debugging.md). "Profiling" covers collecting runtime profiles
as in [Profile-Guided Optimization](../xla/profile-guided-optimization.md).

| Platform and target | Eager | Compiled | Sharding | Prints and assertions | Profiling |
|---|---|---|---|---|---|
| Reference on macOS `aarch64`, Linux `aarch64` | **passed** (M1, S1) | **unsupported** (A1) | **unsupported** (A1) | **untested** | **unsupported** (A1) |
| CPU on macOS `aarch64` | **passed** (M2) | **passed** (M2) | **passed** (M3) | **passed** (M5) | **unsupported** (M6) |
| CPU on Linux `aarch64` | **passed** (S1) | **passed** (S1) | **untested** | **untested** | **unsupported** (M6) |
| CPU on Linux `x86_64` | **untested** (C1) | **untested** (C1) | **untested** (C1) | **untested** (C1) | **unsupported** (M6) |
| CPU on Windows `x86_64` | **untested** | **untested** | **untested** | **untested** | **unsupported** (M6) |
| CPU on macOS `x86_64`, Windows `aarch64` | **untested** | **untested** | **untested** | **untested** | **unsupported** (M6) |
| CUDA 13 (NVIDIA GB10) on Linux `aarch64` | **passed** (S2) | **passed** (S2) | **untested** (S2) | **untested** | **passed** (S7) |
| CUDA 12 on Linux `aarch64` | **untested** | **untested** | **untested** | **untested** | **untested** |
| CUDA 12 or 13 on Linux `x86_64` | **untested** | **untested** | **untested** | **untested** | **untested** |
| ROCm on Linux `x86_64` | **untested** | **untested** | **untested** | **untested** | **untested** |
| ROCm on Linux `aarch64` | **untested** | **untested** | **untested** | **untested** | **untested** |
| TPU on Linux `x86_64` | **untested** | **untested** | **untested** | **untested** (A3) | **unsupported** (M6) |
| Neuron on Linux `x86_64` | **untested** | **untested** | **untested** | **untested** (A3) | **unsupported** (M6) |
| Metal on macOS `aarch64` | **untested** | **untested** | **untested** | **unsupported** (A2) | **unsupported** (M6) |
| MPS on macOS `aarch64` | **untested** | **untested** | **unsupported** (A4) | **unsupported** (A2) | **unsupported** (M6) |

On the macOS CPU, the [two-process example](../sharding/multiple-processes.md) **passed** the placement check across
processes. Compiling the collective across those processes was **unsupported** (M4).

No run on ROCm, TPU, Neuron, Metal, MPS, Windows or Linux `x86_64` is available for this page. The DGX Spark has one
GPU, so sharding across GPUs, the two-GPU collectives of `ryft-cuda` and the GPU version of
[Multiple Processes](../sharding/multiple-processes.md) remain untested. The first run of
[Buffers and Data Transfers](../arrays/buffers-and-data-transfers.md) on the GB10 failed with `index out of bounds:
the len is 1 but the index is 1`. On its second run, the program selected device 0 when no second device was available.
This checked the single-device path only (S8).

The guide shows the CPU outputs. On the GB10, two XLA examples gave different numbers (S8). An earlier version of
[A Complete Training Loop](../training/complete-training-loop.md) without a data loader passed its assertions with
different losses and predictions, and [Rematerialization](../differentiation/rematerialization.md) failed an exact
gradient comparison. The gradient example now allows an absolute difference of `1e-6`, and it passed on subsequent
GB10 runs.

## Kernel Compilers

Start with the [host interpreter](../kernels/kernel-language.md) to check a kernel on concrete inputs. Admission checks
whether a compiler accepts the kernel, target and settings. Lowering translates the body into the compiler's input
language. A compiler may lower the body as part of admission and still reject the request if a required tool is missing.
Native compilation produces device code. Launch tests compare the result on a device with the interpreter's result.

This table covers the guide runs in [Evidence](#evidence). The [Triton
README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md#supported-contract) also records
earlier inspections of PTX for CUDA `8.0` and code objects for AMD GPUs. Those checks did not run the kernels on those
devices.

| Compiler | Target | Admission | Lowering | Native compilation | Launch |
|---|---|---|---|---|---|
| Host interpreter | macOS `aarch64`, Linux `aarch64` | Not needed | Not needed | Not needed | **passed** on the host (M1, S1) |
| Ryft GPU compilers | XLA CPU | **unsupported** (A6) | **unsupported** | **unsupported** | **unsupported** |
| cuTile | CUDA `12.1` (`sm_121`) | **passed** (S4) | **passed** (S4) | **passed** (S4) | **passed** on the GB10 (S4, S9) |
| cuTile | Other admitted CUDA targets, from `8.0` through `12.0` | **untested** | **untested** | **untested** | **untested** |
| cuTile | CUDA `7.5` | **unsupported** (M7) | **unsupported** | **unsupported** | **unsupported** |
| Triton with the Linux CUDA 13 archive | CUDA `12.1` | **passed** (S5) | **passed** (S5) | **passed** (S5) | **passed** on the GB10 (S5, S9) |
| Triton with the CPU archive | CUDA `12.1` | **unsupported** (M7) | **passed** (M7) | **unsupported** (M7, S5) | **untested** |
| Triton | CUDA `8.0`, `9.0`, `10.0`, `10.3`, `11.0` (CUDA 13) and `12.0` | **untested** | **untested** | **untested** | **untested** |
| Triton | Other CUDA targets, such as `7.5` | **unsupported** (M7) | **unsupported** | **unsupported** | **unsupported** |
| Triton | AMD `gfx90a` and `gfx942` | **untested** | **untested** | **untested** | **untested** |
| Mosaic GPU (experimental) | CUDA `9.0` | **passed** (M7) | **passed** (M7) | **untested** | **untested** |
| Mosaic GPU (experimental) | Tensor memory kernels on CUDA `10.0` | **passed** (M7) | **untested** | **untested** | **untested** |
| Mosaic GPU (experimental) | CUDA `12.1` | **passed** (S6) | **passed** (S6) | **passed** at launch (S6) | **passed** on the GB10 (S6, S9) |
| Mosaic GPU (experimental) | Tensor memory kernels on CUDA `12.1` | **unsupported** (M7) | **unsupported** | **unsupported** | **unsupported** |
| Mosaic GPU (experimental) | CUDA `8.0` | **unsupported** (M7) | **unsupported** | **unsupported** | **unsupported** |
| Mosaic TPU | TPU | **unsupported** (A5) | **unsupported** (A5) | **unsupported** (A5) | **unsupported** (A5) |
| Precompiled HSACO through `ryft-rocm` | AMD GPUs | Not needed | Not needed | Not needed | **untested** |

[Writing PTX in Rust](../kernels/cuda.md#writing-ptx-in-rust) uses a separate path. You can generate and verify PTX
for `sm_100a` (B200) and `sm_121` (DGX Spark) on the host without XLA or a CUDA installation. Assembling a kernel
requires `ptxas` and running it requires a matching GPU. Only `sm_100a` supports tensor memory on this path.

[Mosaic GPU](../kernels/mosaic-gpu.md) is experimental because its upstream interface can change. The CUDA PJRT plugin
compiles the kernel when the program first runs, so native compilation and launch share one piece of evidence. For an
XLA launch to count, the optimized program must contain the kernel and the result must match the interpreter. A
derivative computed by a pure fallback, as in [Using Kernels in Programs](../kernels/using-kernels-in-programs.md),
executes no kernel. That example checks the kernel separately with the host interpreter.

## Evidence

The Mac runs used commit `b56865788`. Checks S1–S8 on DGX Spark used `34340a913` for the first runs, then
`2daf8f07d` and `b56865788`, and `702f45c11` for the last runs, among them the second run of `session-platform` in S2.
Those runs took place on 2026-12-19 (UTC) and used XLA revision `81e0dbf11b26`. S9 used commit
`2a413e018` and XLA revision `4bc010d082a2` on 2026-12-31 (UTC). Every run had uncommitted changes in the working tree,
and both machines used Rust 1.100.1. The reported outputs and assertions refer to the versions of the programs at the
time of those runs. For example, the current bundle program also restores the compiler binding from disk, a step the
Spark run in S4 did not exercise. Recheck the affected cells after changing Ryft, a native archive, a plugin, a driver
or a compiler.

The Mac is an Apple M5 Max with macOS 27.2. It linked `ryft-xla-sys-macos-arm64-cpu.tar.gz` with the SHA-256 digest
`4a0c8bfc…9316c` that the build script records. To run the compiled energy example from M2, use the guide checker from
the repository root.

```sh
cargo run --locked -p ryft-docs -- check xla-cpu --case energy-compiled
```

The DGX Spark runs Ubuntu on `aarch64` with one NVIDIA GB10 of compute capability 12.1 and driver 580.173.02. It linked
`ryft-xla-sys-linux-arm64-cpu.tar.gz`, for CUDA also `pjrt-plugin-linux-arm64-cuda-13.tar.gz` and for Triton
`ryft-xla-sys-linux-arm64-cuda-13.tar.gz`, each with the digest that the build script records. The CUDA plugin loaded
with the CUDA 13.4 runtime, cuDNN 9.29 and NCCL 2.32.7 from NVIDIA's Python packages on `LD_LIBRARY_PATH`, and XLA
reported `NVIDIA GB10, Compute Capability 12.1a` with runtime 13.4.0. cuTile used `tileiras` 13.3.36 through
`RYFT_CUTILE_TILEIRAS`.

For S2 and S8, the Spark runs used copies of CPU programs with the `ryft` features changed to `cuda-13` and `xla`.
Running the original cases with `check xla-cpu` checks the CPU versions. For cases that already require CUDA, request
execution explicitly. For example, on Linux with a supported NVIDIA GPU and the CUDA 13 PJRT plugin, run the memory
example from S7 with this command from the repository root.

```sh
cargo run --locked -p ryft-docs -- check xla-cpu \
    --case memory-cuda --run-environment-required
```

Two cases in S4 require manual steps. [Loading a precompiled
kernel](../kernels/cuda.md#loading-and-running-a-precompiled-kernel) needs the files from the preceding compilation. The
[Cargo example](../kernels/cuda.md#further-examples) needs a CUDA plugin feature in addition to `cutile`.

| Label | Runs | What the output shows |
|---|---|---|
| M1 | Mac, `check host`: `energy-eager`, `xor-reference`, `square-samples` | The eager energy, gradient and trained XOR predictions match their expected output. The interpreted kernel passes its assertion on all five squares. |
| M2 | Mac, `check xla-cpu`: `session-platform`, `eager-dispatch`, `energy-compiled` | `platform = cpu` with four CPU devices. In `eager-dispatch`, eager and compiled calls compute the same energy, `[256.0]`, and the dispatcher misses once and hits 99 times. In `energy-compiled`, the two energies are `[13.0]` and `[9.0]`. |
| M3 | Mac, `check xla-cpu`: `sharding-meshes` | A 4x2 array placed, resharded and constrained across the four CPU devices, with the shard of each device and the column sums `[12.0, 16.0]`. |
| M4 | Mac, `check xla-cpu`: `processes-collective` | Two processes join one job and place their shards. Compiling the collective fails in both with `device … is not visible to the compilation target`, because the CPU plugin compiles only for the devices of its own process. |
| M5 | Mac, `check xla-cpu`: `debugging-effects` | Prints in eager and compiled calls, and the failed assertion `the energy must stay below 100`. |
| M6 | Mac, `check xla-cpu`: `profiling-targets` | ``profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `cpu` ``. Ryft refuses a profiling policy on every platform except CUDA and ROCm. |
| M7 | Mac, `check xla-cpu`: `kernels-programs`, `cuda-cutile-report`, `triton-admission`, `mosaic-gpu-targets` | On the CPU platform, `kernel call has no explicitly enabled XLA compiler binding`. cuTile reports settings for `sm_121` without checking admission and rejects target `7.5`. Triton rejects `7.5` as unqualified. For `12.1`, [admission](../kernels/triton.md#lowering-compilation-and-execution) reaches TTIR but fails because the CPU archive has no Triton compiler. Mosaic GPU verifies and serializes the `9.0` module, rejects `8.0` and checks tensor memory admission alone for `10.0` (accepted) and `12.1` (rejected). |
| S1 | Spark, `check host` and `check xla-cpu`: `energy-eager`, `xor-reference`, `square-samples`, `energy-compiled`, `xor-xla`, `session-platform` | All six pass. `session-platform` prints `platform = cpu` and four CPU devices. `xor-xla` runs the training loop eagerly on XLA. |
| S2 | Spark with `cuda-13`: `energy-compiled`, `xor-xla`, `session-platform` | XLA's log shows its CUDA service on the GB10, and the first two programs printed exactly the output expected of them at the time. Both have changed since. `xor-xla` now trains with Adam and `energy-compiled` reports dispatch misses and hits, and neither new version has run on the GB10. `session-platform` prints `platform = cuda`, one GB10 device and its default placement. Its first run failed with `index out of bounds: the len is 1 but the index is 1`, because the program assumed a second device. The program now falls back to the first device, and its second run passed. |
| S3 | Spark with `cuda-13`, without the CUDA 13.4 libraries | The fallback and the plugin loading error described in [Checking Your Own Machine](#checking-your-own-machine). |
| S4 | Spark: `cuda-cutile-compilation`, `cuda-cutile-compile`, `cuda-cutile-restore` (manual), `example-kernels-cutile` (manual), `kernels-programs-cutile`, `kernels-bundle` | `tileiras` compiles for `sm_121`, also with no GPU visible. A restored cubin, the `kernels_cutile` example and the cuTile program of [Using Kernels in Programs](../kernels/using-kernels-in-programs.md) produce the interpreter's results on the GB10, and the optimized programs of the last two contain one `ryft.kernel.cuda` custom call. The original bundle program tunes, saves and loads a kernel using its live binding. This run predates the example that restores the binding from disk. |
| S5 | Spark: `triton-compiling-without-a-gpu`, `triton-compiling-a-kernel`, `triton-run` | Compilation with the CUDA 13 archive, also with no GPU visible. On the GB10, all 1,003 values of the README program and the guide's five squares match the interpreter, and the root of the optimized program is a `ryft.kernel.cuda` custom call compiled for `sm_12.1a`. With the CPU archive, compilation fails with `linked native archive does not include the requested Triton compiler target`. |
| S6 | Spark: `mosaic-running-a-kernel-on-cuda`, `mosaic-gpu-run` | All 1,003 values and the guide's five squares match the interpreter. The root of the optimized program is a `mosaic_gpu_v2` custom call. |
| S7 | Spark: `profiling-cuda`, `memory-cuda` | Both request `Platform::Cuda` explicitly, so they cannot fall back to the CPU. The first session collects two profiles and switches to the optimized executable, and a second session restores it without profiling again. The memory program reports 67,108,864 bytes in use after placing its array and 0 after dropping it. |
| S8 | Spark with `cuda-13`: `dot-products-xla`, `low-precision-xla`, `training-loop-xla`, `rematerialization-xla`, `arrays-transfers` | The first two print exactly their expected output. `arrays-transfers` places three arrays on the GB10 and then fails at its copy to device 1, which does not exist. `training-loop-xla` passes its own assertions, but its losses and predictions differ from the expected output, for example 0.4860 instead of 0.2516 after update 50. `rematerialization-xla` fails its exact comparison of gradients by one unit in the last place. In a second round after the programs were corrected, `arrays-transfers` passed with all arrays on device 0 and `bytes by device = {0: 40}`, and `rematerialization-xla` passed five of five runs with the CPU output. |
| S9 | Spark: the kernel conformance check, once per compiler, and the device tests of `ryft-triton`, `ryft-cuda` and `ryft-mosaic` | Triton, cuTile and Mosaic GPU reproduce the expected outputs of the same kernels exactly after reloading each executable. The device tests that compute capability 12.1 supports pass. The WGMMA test of `ryft-mosaic` needs `9.0` and did not run. |
| S10 | Spark: the kernel conformance check, once per compiler, and the device tests of `ryft-triton`, `ryft-cuda` and `ryft-mosaic` | Triton, cuTile and Mosaic GPU reproduce the expected outputs of the same kernels exactly after reloading each executable. The device tests that compute capability 12.1 supports pass. The WGMMA test of `ryft-mosaic` needs `9.0` and did not run. |

The following sources document limitations and CI coverage for combinations without a recorded run.

| Label | Source |
|---|---|
| A1 | The Reference backend traces and interprets programs on the host. Its [`shard_map` interpreter](../api/ryft/operations/sharding/shard_map/index.html) emulates shards on the host. It has no compiler, placement across physical devices or profiler. |
| A2 | The Metal and MPS plugins lack the foreign function interface that host callbacks need. See [Debugging](../xla/debugging.md#the-boundary-of-host-interaction). |
| A3 | Ryft admits ordered prints on CPU, CUDA and ROCm. On other platforms such a program fails with `RuntimeError::UnsupportedPlatform` unless the session admits the platform explicitly. |
| A4 | The MPS plugin has one device and no Shardy dialect, so Ryft compiles without sharding information and rejects `shard_map`, as [`Platform::Mps`](../api/ryft_xla/sessions/platforms/enum.Platform.html#variant.Mps) states. |
| A5 | The Mosaic TPU dialect bindings in `ryft-xla-sys` provide no compiler path, as [Mosaic GPU](../kernels/mosaic-gpu.md) explains. |
| A6 | The [kernel compilers](../kernels/using-kernels-in-programs.md#compiling-the-call) target GPUs. The CPU can interpret a kernel on host arrays and trace a call for XLA, but Ryft supplies no compiler targeting XLA CPU. |
| C1 | The CI workflow [`docs.yaml`](https://github.com/eaplatanios/ryft/blob/main/.github/workflows/docs.yaml) invokes `check host` and `check xla-cpu` on `ubuntu-latest` for each pull request and push to `main`. The jobs run the `run` cases and verify expected failures. They type-check `check-only` cases. For cases that need a special environment, they skip execution and type-check only those that allow it. This page has no recorded result of either job. |
| C2 | When it is dispatched by hand, [`build_ryft_xla_sys.yaml`](https://github.com/eaplatanios/ryft/blob/main/.github/workflows/build_ryft_xla_sys.yaml) runs the `ryft-pjrt` library tests against the published Windows archive. This page has no recorded result of it. |

The manual [GPU probes](https://github.com/eaplatanios/ryft/blob/main/.github/workflows/gpu_probes.yaml) run selected
Mosaic GPU tests on an H100 with CUDA 12 and CUDA 13. The CUDA 13 job also exercises cuTile. Both jobs run Compute
Sanitizer and compare the reported leaks with a control that loads the same plugin.

The native build workflow also builds every published archive and plugin and runs Rust tests against them. Its GPU
jobs test the Triton compiler in each GPU archive and leave execution on GPU hardware untested. The [conformance
check](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/tools/benchmarks/USAGE.md#check-kernels-across-compilers)
compares device results with independent references when `RYFT_PJRT_RUN_CUTILE_KERNELS=1`,
`RYFT_PJRT_RUN_TRITON_KERNELS=1` or `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` is set. It ran on the GB10 with each of them
(S9).
