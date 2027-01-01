# Installation

Create a Cargo project and use Ryft to sum the columns of a matrix. Both backends should print `[5.0, 7.0, 9.0]`. You
will need Rust installed with [rustup](https://rust-lang.github.io/rustup/) and a terminal where you can run `cargo`. If
you already have Rust 1.100.1, go straight to the [example](#example).

## Prerequisites

Ryft is built and tested with Rust 1.100.1. The repository pins that release in its `rust-toolchain.toml`, but a
project that depends on Ryft does not inherit the pin. Install the release once:

```sh
rustup toolchain install 1.100.1
```

`ryft-macros` depends on `ra-ap-rustc_lexer`, which checks at compile time that its Unicode tables match those of the
standard library. With a toolchain whose Unicode version differs, the build stops with the message
`rustc_unicode::UNICODE_VERSION does not match char::UNICODE_VERSION`. Pinning the toolchain in your project, as the
next section does, avoids that failure.

A _backend_ is the implementation that carries out the array operations. The Reference backend is the built-in
`Array`, which computes in host memory and needs nothing beyond Rust. The XLA backend compiles for a CPU or an
accelerator through a native library. It needs a target with a published native archive, which is Linux on `x86_64` or
`aarch64`, macOS on `aarch64` or Windows on `x86_64`, and network access for the first build. It does not need a GPU.
The [supported platforms](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#precompiled-artifacts-and-supported-platforms)
table lists the accelerator plugins that each target can use.

## Example

Create an empty project and pin the toolchain in it:

```sh
cargo new ryft-start
cd ryft-start
rustup override set 1.100.1
```

`rustup override set` applies to this directory only. A `rust-toolchain.toml` file with `channel = "1.100.1"` under
`[toolchain]` has the same effect and can be committed with the project.

The program builds a rank-2 array with two rows of three samples and sums each column. Choose a backend, append its
dependency entries to `Cargo.toml` and replace the contents of `src/main.rs` with the Rust program. Run `cargo run` in
`ryft-start`. To try the other backend, replace both the `[dependencies.ryft]` section and the Rust program.

<div class="tabs" data-tabs-key="backend">

### Reference

Setting `default-features = false` leaves out XLA and every other native library.

```toml
{{#include ../../generated/installation-reference.toml}}
```

```rust
{{#include ../../examples/installation/reference.rs:imports}}

{{#include ../../examples/installation/reference.rs:main}}
```

`cargo run` prints the three column sums:

```text
{{#include ../../examples/installation/reference_output.txt}}
```

The `Reduce` import provides `sum`, and `&[0]` names the dimension to sum over. Change it to `&[1]` and the program sums
each row instead. The sums become `[6.0, 15.0]`, so the assertion fails and reports both vectors. Restore `&[0]` to make
the check pass again.

### XLA

The `xla` feature adds the XLA backend. The first build downloads a native library of about 160 MB unless a copy is
already cached, so it needs network access. [How the Native Library Is Found](#how-the-native-library-is-found)
explains where the library comes from.

```toml
{{#include ../../generated/installation-xla.toml}}
```

```rust
{{#include ../../examples/installation/xla.rs:imports}}

{{#include ../../examples/installation/xla.rs:main}}
```

`cargo run` prints the platform that the session selected and the three column sums:

```text
{{#include ../../examples/installation/xla_output.txt}}
```

The platform is the CPU because no accelerator feature is enabled. `session.place` copies the array to a device of
that platform, and `copy_to_host` brings the result back so that Rust can print it.
[Sessions and Platforms](../xla/sessions-and-platforms.md) explains how a session chooses its platform.

</div>

## Which Code the Dependency Entries Install

<!-- edition: development -->
The entries above name the Ryft repository and a full commit with `git` and `rev`. Cargo fetches that commit, which is
the revision this book documents, and records it in `Cargo.lock`. Every Ryft crate in a program then comes from the same
commit, and later changes to the repository do not reach your project until you change `rev`.

The READMEs of the Ryft crates use `cargo add ryft`, which installs the newest release from crates.io instead. A
release can lack functions that this book uses, so read the documentation of that release when you depend on it.
<!-- /edition -->
<!-- edition: release -->
The entries above name the version of each Ryft crate that this book documents, and the last line of the
[Introduction](../index.md) names the release. Cargo downloads those versions from crates.io and records them in
`Cargo.lock`. Cargo reads each `version` entry as a requirement that also accepts later releases it considers
compatible, so `cargo update` can move a project to one of them. `Cargo.lock` shows the version that a build uses.

The READMEs of the Ryft crates use `cargo add ryft`, which installs the newest release. When it is newer than the
release of this book, read the guide and the [API reference](../reference/api-reference.md#released-packages) of the
version in your `Cargo.lock`.
<!-- /edition -->

The features of `ryft` decide which backends and native libraries a build includes:

| Dependency entry | What the program can use | Native files the build fetches |
|---|---|---|
| `default-features = false` | Built-in arrays, transforms, parameterized structures and the kernel language | None |
| No `default-features` key, or `features = ["xla"]` | Also `ryft::xla`, `ryft::mlir` and `ryft::pjrt` | The native library |
| `"checkpoints"`, `"datasets"` or `"optimizers"` in `features` | Also `ryft::checkpoints`, `ryft::datasets` or `ryft::optimizers` | None of their own |
| `"sequences"` in `features` | [Tokenizers and conversation renderers](../training/sequences.md) in `ryft::sequences` | None of their own |
| `default-features = false, features = ["ptx"]` | [Generate and verify PTX](../kernels/cuda.md#writing-ptx-in-rust) on the host | None. For assembly, install `ptxas` separately |
| `"mosaic"` or `"cutile"` in `features` | XLA and the [Mosaic GPU](../kernels/mosaic-gpu.md) or [cuTile](../kernels/cuda.md) compiler | The native library. For cuTile, install `tileiras` separately |
| An accelerator feature, such as `"cuda-13"` | XLA with that accelerator | The native library and one plugin |

The accelerator features are `cuda-12`, `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal` and `mps`, and each one enables
`xla`. The [feature flags](https://github.com/eaplatanios/ryft/blob/main/README.md#feature-flags) of the root README
describe the rest, including the kernel compilers. `triton` downloads the native library even without `xla`.

## How the Native Library Is Found

The XLA backend links a static library that contains MLIR, the XLA compiler and the CPU plugin. The build script of
`ryft-xla-sys` provides it in one of three ways. It chooses the first one that applies, and an explicit path always
wins.

### The Normal Download

Without an explicit path, the build script first looks for an extracted copy in its cache. If there is none, it
downloads `ryft-xla-sys-<os>-<arch>-cpu.tar.gz` from the
[Ryft release](https://github.com/eaplatanios/ryft/releases) named `ryft-xla-sys-<XLA_COMMIT>-<XLA_BUILD>`, checks its
SHA-256 digest against the digest recorded in the build script, and extracts it. The archive names use `amd64` for
`x86_64` and `arm64` for `aarch64`.

The cache lives under `ryft/xla` in the user cache directory, which is `$XDG_CACHE_HOME` or `~/.cache` on Linux,
`~/Library/Caches` on macOS and the local application data folder on Windows. The download goes to `downloads` and the
extracted library to `extracted`. On the Mac where this page was checked, the archive took 160 MB and the extracted
copy 697 MB. On a DGX Spark with one NVIDIA GB10 and Linux arm64, with `XDG_CACHE_HOME` unset, the cache was
`~/.cache/ryft/xla`, and the archive took 197.7 MB and the extracted copy 1.1 GB. The name of each extracted copy
includes the target, the XLA and JAX revisions and the digest. A Ryft revision with different native sources therefore
gets a new entry, and every project built for the same revision reuses the existing one without network access. The
build script does not remove old entries.

Cargo shows the messages of a dependency's build script only when the build fails or when you pass `-vv`. To see
which revisions your build linked, read the environment that the build script set:

```sh
cargo build --message-format=json | grep -o '"RYFT_[A-Z0-9_]*","[^"]*"'
```

The command prints `RYFT_XLA_COMMIT`, `RYFT_JAX_COMMIT` and `RYFT_TRITON_COMMIT` with their revisions, and
`RYFT_XLA_BUILD` with the number of the native build. It works even when Cargo reuses an earlier build, and with an
accelerator feature it also prints the plugin path described in [Accelerator Plugins](#accelerator-plugins). On the DGX
Spark with the `cuda-13` feature, a build that Cargo reused printed the three revisions and `RYFT_PJRT_PLUGIN_CUDA_13`
with the path of the plugin under `~/.cache/ryft/xla`.

### A Local Archive

Set `RYFT_XLA_SYS_ARCHIVE` to the absolute path of a release archive, for example on a machine without network access:

```sh
export RYFT_XLA_SYS_ARCHIVE="$HOME/archives/ryft-xla-sys-linux-amd64-cpu.tar.gz"
cargo build -vv
```

The build script then prints
``Using the `ryft-xla-sys` artifact specified in the `RYFT_XLA_SYS_ARCHIVE` environment variable: <path>.`` with
your path in place of `<path>`, and it uses that file without checking its digest.

Verify an archive yourself before you use it. It must come from the release for the `XLA_COMMIT` and `XLA_BUILD` of your
Ryft revision, which the command in the previous section prints with the prefix `RYFT_`. The variable may also name a
directory with the layout of an extracted cache entry. The build script never falls back to the cache or a download
while the variable is set, even if the path does not exist.

Extracting an override replaces the cache entry for the same configuration. When you unset the variable, later builds
keep using those files. Delete the matching directory under `ryft/xla/extracted` to return to the verified download.

### A Source Build

The build script builds the native library from source with [Bazel](https://bazel.build/) only when no published
archive exists for the target, as on macOS for `x86_64`, or when the download fails. It announces the build with
``Starting `ryft-xla-sys` compilation using Bazel...``. A source build can take hours and needs network access, the
Bazel version that the native crate pins and the platform's C++ toolchain. No setting forces a source build when an
archive exists. To link a library that you built yourself, build the archive as the
[native workflow](https://github.com/eaplatanios/ryft/blob/main/.github/workflows/build_ryft_xla_sys.yaml) does and
point `RYFT_XLA_SYS_ARCHIVE` at it.

## Accelerator Plugins

An accelerator feature adds a _PJRT plugin_, a shared library that runs programs on that accelerator. The build
script fetches it the same way as the static library, from the Ryft release for CUDA and ROCm and from a published
Python wheel for TPU, Neuron, Metal and MPS. It compiles the plugin's path into your program. The program opens the
plugin only when it asks for that platform, so the plugin file and the runtime libraries it depends on must be present
on the machine that runs the program.

Each plugin has its own override variable, such as `PJRT_PLUGIN_CUDA_13_LIB`, which behaves like
`RYFT_XLA_SYS_ARCHIVE`. The [native library README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#dependencies)
lists every variable and the drivers and runtime libraries that each plugin needs.

Before you run on an accelerator, check three things:

1. **The plugin file.** The command from [The Normal Download](#the-normal-download) prints a line such as
   `"RYFT_PJRT_PLUGIN_CUDA_13","<path>"`. Check that the file at that path exists on the machine that runs the program.
2. **Its runtime libraries.** On Linux, `ldd <path> | grep 'not found'` lists each library that the plugin needs and
   the loader cannot find. No output means that every library resolves.
3. **The platform.** Request the platform explicitly with `Session::builder().platform(...)`, as
   [Asking for a Specific Platform](../xla/sessions-and-platforms.md#asking-for-a-specific-platform) shows.
   `Session::new()` skips a plugin that fails to load and falls back to the CPU without an error, so the XLA program
   above would still print `platform = cpu`.

## Diagnosing Failures

When the build script fails, Cargo prints its output, which includes the messages below. Run `cargo build -vv` to see
them while it is still running. They are quoted from the source of the build script and the plugin loader at this
revision. This page did not reproduce the failures of the build script.

### A Missing or Mismatched Archive

When no archive is published for the target, the build script reports the following, with the target in the
parentheses, and starts a source build:

```text
no precompiled `ryft-xla-sys` artifact found for this build configuration (…)
Attempting to build from source instead.
```

When the download fails or its digest differs, the first line is
``failed to download a precompiled `ryft-xla-sys` artifact for the current build configuration due to the following
reason: …`` instead. The reason contains, for example, `encountered HTTP error (…) while downloading '…'` or
`checksum mismatch (expected '…' but got '…')`. A cached download whose digest differs is downloaded again first,
after `Checksum verification failed; re-downloading file...`. On the DGX Spark, a cached CUDA 13 archive with an
outdated digest printed that message and was downloaded again.

If you did not intend a source build, interrupt it. Check the target against the supported platforms above, fix the
network access, or supply a verified archive through `RYFT_XLA_SYS_ARCHIVE`. If Bazel is not installed, the build
fails right after the source build starts.

The build script does not check an override. A `.tar.gz` path that cannot be opened stops it with
``failed to open artifact archive `…` ``. A directory that does not exist or lacks the library is only detected when
the linker looks for it. An archive from another XLA revision is not detected by the build script at all. Unset the
variable, delete the cache entry as described in [A Local Archive](#a-local-archive), and rebuild.

### A Missing Plugin

If the feature of a platform is not enabled, an explicit request for that platform fails with
[`SessionError::UnavailablePlatform`](../api/ryft_xla/sessions/enum.SessionError.html#variant.UnavailablePlatform),
whose message names the feature to add. For CUDA, the message is
``platform `cuda` is unavailable because `ryft-xla` was built without its `cuda-13` feature``.

If the feature is enabled but the plugin file is missing where the program runs, for example because the program was
copied to another machine or the cache entry was deleted, the request fails with
[`Error::Pjrt`](../api/ryft_xla/errors/enum.Error.html#variant.Pjrt). Its message has the form
``error while loading a PJRT plugin from `<path>`: <loader error>``. Copy the plugin to that path or rebuild the program
on the machine that runs it. You can also load a plugin from another path with
[`load_plugin`](../api/ryft_pjrt/plugins/fn.load_plugin.html) and pass it to
[`SessionBuilder::plugin`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.plugin).

### A Missing Runtime Library

A plugin loads only if the operating system can also find every library it links against, such as the CUDA runtime,
cuDNN or NCCL for a CUDA plugin. When one is missing, an explicit request for the platform fails with the same plugin
loading error, and the loader error at its end names the missing file. On the DGX Spark with the `cuda-13` feature and
without the CUDA 13.4 runtime libraries on the loader path, the loader error named `libnvrtc-builtins.so.13.4`, even
though a CUDA 13.0 toolkit was installed. `Session::new()` on the same machine fell back to the CPU without an error.

Install the versions that the
[native library README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#nvidia-gpus) lists
for your plugin, or add the directory that holds them to `LD_LIBRARY_PATH`. The `ldd` check from
[Accelerator Plugins](#accelerator-plugins) should list the same libraries before you run the program. On the DGX
Spark, it printed `libnvrtc-builtins.so.13.4 => not found` as its only line, and nothing once the CUDA 13.4 libraries
were on `LD_LIBRARY_PATH`, where an explicit request for CUDA then succeeded. This page did not exercise a missing
plugin file on an accelerator.

## Where to Go Next

- [Quickstart](quickstart.md) uses the same dependency entries to differentiate, batch and compile a function.
- [Sessions and Platforms](../xla/sessions-and-platforms.md) lists the devices of a session and shows how each
  accelerator feature maps to a platform.
- The [native library README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md) holds the
  full set of environment variables, the archive layout and the steps for building the archives.
