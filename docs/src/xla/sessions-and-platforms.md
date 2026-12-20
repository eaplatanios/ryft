# Sessions and Platforms

A _session_ connects your program to the devices XLA can run on. It holds a client for one _platform_, such as the CPU
or CUDA, and a compilation cache. Each device array keeps a handle to its session. You can drop the original session
handle and continue to use the array.

This chapter asks a session what it selected. You will read the platform and devices that `Session::new` chose, see
where an upload lands by default, and ask for a specific platform to turn a silent fallback into an error. It applies
to the XLA backend only. Built-in arrays, tracing and interpretation do not need a session.

## Example

The only dependency is `ryft` with its `xla` feature. The first build downloads a native library of about 160 MB unless
a copy is already cached. No accelerator feature is enabled, so the following program runs on any supported host:

```toml
{{#include ../../generated/session-platform.toml}}
```

```rust
{{#include ../../examples/sessions/platform.rs:imports}}

{{#include ../../examples/sessions/platform.rs:main}}
```

Run `cargo run` with only the `xla` feature enabled. Compare the first line, where automatic selection succeeds on the
CPU, with the last line, where the explicit request for CUDA names the missing feature.

```text
{{#include ../../examples/sessions/platform_output.txt}}
```

## How a Session Chooses a Platform

### Automatic Selection

`Session::new()` uses
[`Platform::Auto`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/sessions/platforms.rs). It
tries the accelerator platforms in a fixed order and takes the first one whose Cargo feature is enabled and whose
client reports at least one device this process can address. If none qualifies, it uses the CPU.

```text
              `Session::new()`
                     │
                     ▼
   CUDA ─► ROCm ─► TPU ─► Neuron ─► Metal ─► MPS ┄┄┄► CPU
   └─────────────────┬─────────────────────────┘       │
     the first one with its Cargo feature              │ when none
     enabled and an addressable device                 │ qualifies
                     │                                 │
                     ▼                                 ▼
              `session.target()?.platform_name()`
```

A platform whose feature is disabled or whose client fails to start is skipped without an error. That is
convenient for code that should run anywhere, and it is why the first line of the output matters. Read
`session.target()?.platform_name()` whenever you need to know where the work will run.

| Platform | Cargo feature of `ryft` |
|---|---|
| `Platform::Cpu` | `xla` |
| `Platform::Cuda` | `cuda-13` or `cuda-12`, with CUDA 13 preferred when both are enabled |
| `Platform::Rocm` | `rocm-10` |
| `Platform::Tpu` | `tpu` |
| `Platform::Neuron` | `neuron` |
| `Platform::Metal` | `metal` |
| `Platform::Mps` | `mps` |

### Devices

The _target_ is a snapshot of the platform and its devices. The example lists four CPU devices because the CPU
plugin creates four by default. They are a convenience for trying computations that span several devices, and they
do not correspond to processor cores. Every device is addressable here because this program is the only process.

### Where an Upload Lands

A _mesh_ names the devices a computation can use. A new session has no default mesh, so `session.place` with default
options puts the array on the first addressable device, which is device 0 in the output.

`session.with_default_device(device)?` returns another handle to the same session. It shares the session's client
and caches, and uploads through it land on the device you named. The program names the second addressable device,
so the last placement line shows device 1. On a machine with a single accelerator it names the only device there is.

### Asking for a Specific Platform

`Session::builder().platform(Platform::Cuda).build()` asks for CUDA and nothing else. This program was built without
a CUDA feature, so the builder returns `SessionError::UnavailablePlatform`, and its message names the feature to
enable. The same request through `Session::new()` would have fallen back to the CPU without a word.

Select a platform explicitly when a missing accelerator should be an error. Enabling the feature is only the first
requirement. With the feature enabled, `build()` returns `Error::Pjrt` if the plugin cannot be loaded or initialized
or its client cannot be created, where automatic selection would have skipped the platform. This program checked the
missing feature case on a host without an accelerator.
[A Missing Runtime Library](../getting-started/installation.md#a-missing-runtime-library) reports a plugin that failed
to load on a machine with a GPU.

To try the difference, change `Platform::Cuda` to `Platform::Cpu`. The `match` then takes its `Ok` branch and prints
`platform = cpu`.

## Further Examples

- [Running on an Accelerator](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#running-on-an-accelerator)
  in the XLA README lists what each accelerator feature needs at build time and at run time.
- The [native library README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md) explains
  the download, the cache and how to point the build at a local archive.
- [Training a Network on XOR](../training/xor.md#xla) places a whole model on the device a session selected.
