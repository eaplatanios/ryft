# Exporting Functions

An _export_ turns a staged function into a portable StableHLO module, together with the contract by which callers
invoke it. You can write it to a file, read it in another process, possibly on another machine, and compile it there
for that machine's devices.

This chapter exports the shared `energy` function for signals of 1 to 8 samples, writes the export to a file, reads it
back, loads it into a session and checks its results. It ends with an export that the session refuses to load. The
chapter assumes that you know staging, which traces a Rust function into a program without compiling it.
[Staging a Program](staging-and-ahead-of-time-compilation.md#staging-a-program) covers staging in more detail, and
[Declaring a Bounded Dimension](dynamic-shapes-and-padding.md#declaring-a-bounded-dimension) explains the bounded
dimension that the example declares. The chapter applies to the XLA backend only.

## Example

The example uses `ryft` with its `xla` feature and `tempfile` to give the export a fresh directory.

```toml
{{#include ../../generated/export-round-trip.toml}}
```

```rust
{{#include ../../examples/export/round_trip.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/export/round_trip.rs:main}}
```

Run `cargo run` on the CPU. Look for the two inputs of `@main`, the buffer and its runtime extent. Follow them through
`stablehlo.set_dimension_size` to see where the vector acquires its dynamic shape. The last three lines show the two
energies and the platform check.

```text
{{#include ../../examples/export/round_trip_output.txt}}
```

## How Export Works

### Staging the Function

[`StagedFunction::stage`](../api/ryft_xla/compilation/functions/struct.StagedFunction.html#method.stage) traces
`energy` for the declared input type `f32[length]`, where `length` is a dimension variable with the extents 1 to 8.
Nothing is compiled at this point. The staged function keeps the compilation options it was staged with, including the
mesh of one device.

### What an Export Records

[`Session::export_staged_function`](../api/ryft_xla/sessions/struct.Session.html#method.export_staged_function)
lowers the staged function for the platforms in its
[`ExportOptions`](../api/ryft_xla/export/functions/struct.ExportOptions.html). `ExportOptions::new()` selects the
platform of the exporting session, which is `cpu` here.

The printed module shows how the bounded dimension crosses the boundary. The entry function `main` takes the signal at
its bound, `tensor<8xf32>`, followed by its runtime extent as an `i32`. `stablehlo.set_dimension_size` turns the
storage back into a vector of that extent, and the multiplication and the reduction work on
`tensor<?xf32, #stablehlo.bounds<8>>`, a vector of at most 8 elements. The export also records what a caller needs
besides the module: the logical input and output types with their dimension variables, the paths of their parameter
structures, the platforms, the logical mesh and its device count, the shardings and the donated inputs. It names no
devices, so the export runs on whatever devices the mesh that loads it provides. The
[module documentation](../api/ryft_xla/export/index.html#artifact) lists the full record.

### Serializing and Reading Back

[`ExportedFunction::serialize`](../api/ryft_xla/export/functions/struct.ExportedFunction.html#method.serialize)
writes the wire representation of the export: a fixed header, a JSON record of the contract and a payload with the
StableHLO module. The payload also holds the values of the arrays that the function captures and of the session
constants that its lowering binds, and the module receives them as hidden inputs. This function has none, so `main` in
the output takes only the signal and its extent. The program writes the bytes to a file under the system's temporary
directory, reads them back and deletes the file.

[`ExportedFunction::deserialize`](../api/ryft_xla/export/functions/struct.ExportedFunction.html#method.deserialize)
trusts nothing it reads. It checks the schema and calling convention versions, the sizes and SHA-256 digests of every
section, the internal consistency of the contract and the StableHLO version, before it returns an `ExportedFunction`.

### Loading

[`Session::load_exported_function`](../api/ryft_xla/sessions/struct.Session.html#method.load_exported_function)
compiles the module for a mesh of the loading session and returns an `ExecutableFunction`. Rust parameter structures
cannot be rebuilt from recorded data, so the caller supplies the input and output structures, here `Placeholder` for
one array each, and loading checks them against the recorded paths. The flat view of one leaf per input and output,
which [`flat_input_structure`](../api/ryft_xla/export/functions/struct.ExportedFunction.html#method.flat_input_structure)
returns, is accepted for every export.

Before it compiles anything, loading checks that the mesh has the recorded device count and logical mesh, that the
platform of the session is among the exported platforms, and that the module matches its contract. It then compiles
the module with the compilation options of the loading session. Each call passes the extent of its signal along with
the padded storage, so the loaded function computes the energies 13 and 9 for signals of 3 and 5 samples.

## Portability Limits

The last line of the output shows a rejection. The second export names only `cuda` in
[`with_platforms`](../api/ryft_xla/export/functions/struct.ExportOptions.html#method.with_platforms), so a CPU session
refuses to load it with
[`ExportError::UnsupportedPlatform`](../api/ryft_xla/export/enum.ExportError.html#variant.UnsupportedPlatform). Name
every platform that should load the function, as in `with_platforms(["cpu", "cuda"])`, which lowers one module that
selects its platform when it runs. Change `["cuda"]` to `["cpu", "cuda"]` in the program, and the `match` takes its
`Ok` branch and prints `loaded on cpu`.

The other limits come from the format and from this version of Ryft:

- **StableHLO versions.** The module is a [StableHLO portable artifact](https://openxla.org/stablehlo/compatibility)
  for the version that consumers released within the last four weeks can read, which is `1.23.0` in the output.
  Reading rejects a module whose version this build cannot read with `ExportError::UnsupportedStableHloVersion`.
- **Shardy.** [Shardy](https://openxla.org/shardy) is the partitioner that splits a computation across devices.
  Whether Shardy partitions the module is decided by the plugin of the exporting session, not by the target platforms.
  A module that Shardy partitions loads only on platforms whose plugins compile with Shardy, and its Shardy parts need
  an MLIR context with the Shardy dialect to be read.
- **Devices.** The mesh that loads an export must have the logical mesh and device count it was exported for. Exports
  are not polymorphic in the device count.
- **Functions that cannot be exported.** Export rejects functions that capture values other than arrays, that bind
  external reference state, that embed kernels whose executables depend on the machine, and that have bounded dynamic
  shapes on several devices. Each case has its own
  [`ExportError`](../api/ryft_xla/export/enum.ExportError.html) variant.
- **Settings that stay behind.** The compiler options and the feedback-directed profile of the exporting session are
  not recorded, so they do not apply when the export is loaded.
- **Trust.** The module is compiled as it is, so load exports only from producers you trust, as you would run their
  executables.

This guide ran the export and the round trip on the CPU only. It did not load an export on an accelerator or in a
second process.

## Exports and Cache Entries

A [disk cache](compilation-cache.md) also stores compiled functions on disk, but for a different purpose:

| | Export | Disk cache entry |
|---|---|---|
| Contents | StableHLO module and its calling contract | Compiled native executable and its metadata |
| Created by | An explicit `export_staged_function` call | The session, after it compiles a program |
| Loaded by | A compatible consumer on a supported mesh and platform | A session that verifies the key and signature |
| Cost of use | A full compilation when loaded | Deserialization, with no compilation |
| Purpose | Ship a function to another program, machine or release | Skip recompilation when the same program runs again |

The [persistent key](compilation-cache.md#compatibility-checks) records the `ryft-xla` version, the OpenXLA and JAX
revisions and the compiler flags that affect generated code. A new dump directory can leave the key unchanged. A new
OpenXLA revision changes it.

An export can survive such an upgrade if the consumer still supports the format, module and calling contract. Loading an
export compiles outside both levels of the session's compilation cache. Loading the same export twice pays for two
compilations and neither appears in the cache statistics. Keep the returned `ExecutableFunction` to run it again.

## Further Examples

- The [export module documentation](../api/ryft_xla/export/index.html#calling-convention) specifies the calling
  convention, the validation on reading and loading, and how shape polymorphism differs from JAX.
- [`ExportedFunction::call`](../api/ryft_xla/export/functions/struct.ExportedFunction.html#method.call) calls an export
  inside another function, and
  [`ExportOptions::with_vjp_order`](../api/ryft_xla/export/functions/struct.ExportOptions.html#method.with_vjp_order)
  exports its reverse mode derivatives so that such calls can be differentiated.
- [Compilation Cache](compilation-cache.md) shows how a session reuses executables across processes.
