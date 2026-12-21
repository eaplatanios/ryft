<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-pjrt-wordmark.svg"
    alt="ryft-pjrt" width="361">
</p>

---

<p align="center">
  Rust APIs for Compiling and Running Programs with PJRT
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-pjrt"><img
    src="https://img.shields.io/crates/v/ryft-pjrt.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-pjrt"><img
    src="https://docs.rs/ryft-pjrt/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-pjrt` lets you compile a program for a device, supply its inputs, and run it from Rust.
[PJRT](https://openxla.org/xla/pjrt) gives each platform a common interface through a _plugin_. The plugin provides a
client that manages devices, buffers, and compiled programs. You decide when to submit work and when to wait for it.

For a step-by-step introduction, read [Low-Level Bindings][guide-low-level-bindings] in the [Ryft guide][guide].

## Example

The [MLIR example][mlir-example] represents a sampled signal as a vector of three 32-bit floats and builds a function
that squares each sample. Here we will compile that function for the CPU and check that `[-2, 0, 3]` produces
`[4, 0, 9]`. The program below includes the whole function, so you can run it independently.

The only dependency is [`ryft`][ryft]. Its default `xla` feature exposes `ryft::pjrt`. The first build may download the
[native library][xla-sys-example], which includes the CPU plugin.

```rust
use ryft::pjrt::protos::{CompilationOptions, ExecutableCompilationOptions};
use ryft::pjrt::{BufferType, ClientOptions, Error, ExecutionDeviceInputs, ExecutionInput, Program, load_cpu_plugin};

fn main() -> Result<(), Error> {
    let plugin = load_cpu_plugin()?;
    plugin.initialize()?;
    let client = plugin.client(ClientOptions::default())?;

    let module = r#"
        module {
          func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
            %0 = stablehlo.multiply %arg0, %arg0 : tensor<3xf32>
            return %0 : tensor<3xf32>
          }
        }
    "#;
    let program = Program::Mlir { bytecode: module.as_bytes().to_vec() };
    let options = CompilationOptions {
        executable_build_options: Some(ExecutableCompilationOptions {
            device_ordinal: -1,
            replica_count: 1,
            partition_count: 1,
            ..Default::default()
        }),
        ..Default::default()
    };
    let executable = client.compile(&program, &options)?;
    let device = executable.addressable_devices()?[0].clone();

    let bytes = [-2.0f32, 0.0, 3.0].map(f32::to_ne_bytes).concat();
    let buffer = client.buffer(bytes.as_slice(), BufferType::F32, [3], None, device, None)?;
    let inputs = [ExecutionInput::from(buffer)];
    let device_inputs = vec![ExecutionDeviceInputs::from(&inputs[..])];
    let execution = executable.execute(device_inputs, Vec::new(), 0, None, None, None, None, &[])?;
    let outputs = execution.block_until_ready()?;

    let squares = &outputs[0].outputs[0];
    assert_eq!(squares.dimensions()?, &[3]);
    assert_eq!(squares.element_type()?, BufferType::F32);
    let copy = squares.copy_to_host(None)?;
    assert_eq!(copy.r#await()?, [4.0f32, 0.0, 9.0].map(f32::to_ne_bytes).concat());

    Ok(())
}
```

`client.compile` turns the program into a _loaded executable_ that you can run repeatedly. `executable.execute` submits
one signal and returns an `Execution`. The example waits twice. First, `execution.block_until_ready()?` checks that the
whole launch succeeded. At this point the three squares are still in a device buffer. Then `copy_to_host` starts a
transfer, and `copy.r#await()?` returns the bytes for the assertion once the transfer finishes.

## How a Program Runs

### Compiling for a Device

[`load_cpu_plugin`][plugins] selects the CPU implementation. Calling `initialize()?` explicitly lets you handle
initialization errors. Otherwise, the plugin initializes on first use and panics if that fails. The [client][clients]
that the plugin creates handles both compilation and memory allocation.

The CPU plugin accepts MLIR text in the `bytecode` field of [`Program::Mlir`][programs]. If you build a module with
`ryft::mlir`, you can pass `module.as_operation()?.bytecode()` directly. Each plugin determines which program formats
and dialects it accepts.

One replica and one partition put the entire computation on one device. `device_ordinal: -1` lets the compiler choose
that device. To find out where to put the input, ask the executable for its _addressable_ devices. These are the devices
this process can issue commands to. A client in a distributed job may also know about devices on other hosts.

### Matching Inputs to the Executable

The program declares one argument of type `tensor<3xf32>`. [`client.buffer`][buffers] describes the same vector to the
runtime with `BufferType::F32`, shape `[3]`, and twelve bytes in native byte order. The two `None` arguments select
dense layouts for the host and the device. Passing `device` selects its default [memory][memories]. A shape of `[1, 3]`
would require the same twelve bytes but describe a matrix, so it would no longer match the function's argument. The CPU
plugin does not reject that mismatch. The example still returns a vector of three squares, so checking the shape of
each input against the program is up to you.

`ExecutionInput::from(buffer)` keeps the buffer in a shared handle and leaves donation disabled. Donation lets the
runtime reuse input storage for an output when the caller gives up the input. `ExecutionDeviceInputs` groups all the
inputs for one device. The result has the same two levels of indexing. `outputs[0].outputs[0]` is the first result on
the first device, a buffer holding all three squares.

### When Is the Work Complete?

| What you need            | What to use                      | What you get on success                       |
|--------------------------|----------------------------------|-----------------------------------------------|
| Inputs for more work     | `execution.into_parts()`         | Pending outputs and the execution fence.      |
| Readiness of one buffer  | `buffer.ready()?`                | An event for that buffer.                     |
| Completion of the launch | `execution.block_until_ready()?` | Outputs after all devices and effects finish. |
| A copy in host memory    | `copy.r#await()?`                | The bytes of the result.                      |

If the next step also runs on the device, you can pass the pending outputs from `execution.into_parts()` directly to
another executable. PJRT orders the dependent work on the device. Keep the [execution fence][programs] and call
`fence.block_until_ready()?` to check for errors from the entire launch, including work that produces no output buffer.
Waiting on one buffer alone can miss such errors.

`copy_to_host(None)` preserves the buffer's layout and returns an [event][events] for a transfer that has already
started. Use `copy.r#await()?` to block the calling thread or `copy.await?` in an asynchronous function. If you drop the
event, Ryft keeps the destination alive while PJRT can still write to it.

To process another signal with the same shape and element type, reuse `executable` with the new samples. Try replacing
`stablehlo.multiply` with `stablehlo.add` and expecting `[-4, 0, 6]`. The program changes, so you need to compile it
again.

### Reusing Host Memory

With the `&[u8]` slice in the example, PJRT finishes reading the source before `client.buffer` returns. You can reuse
that storage immediately even if the device buffer is still pending. Always supply enough storage for the shape, type,
and byte strides you specify.

Pass an `Arc<[u8]>` to let Ryft keep the source alive until the transfer finishes. With `borrowed_buffer` or
`borrowed_mut_buffer`, a CPU buffer can share the original allocation for its lifetime. For the return trip,
`copy_to_host_buffer` takes ownership of a destination you supply. Await the returned event to get the allocation back
for the next copy.

## Using Another Plugin

Enable the plugin's [Cargo feature on `ryft`][ryft-manifest] and change the loader in both the import and the call. For
example, enable `cuda-13` and replace `load_cpu_plugin` with `load_cuda_13_plugin`. Ryft forwards `cuda-12`, `cuda-13`,
`rocm-10`, `tpu`, `neuron`, `metal`, and `mps` to [`ryft-xla-sys`][xla-sys-dependencies], which locates the plugin at
build time. Use `ryft::pjrt::load_plugin` with the path of a trusted shared library for another PJRT implementation.

[Extensions][extensions] depend on the loaded plugin. For example, check `client.layouts_extension()` to find out
whether the plugin exposes memory layouts. A missing extension returns `Error::Unimplemented`. For calls through the
base API, [`Error::MissingFunction`][errors] means the plugin had no entry point for the call. The plugin can also
accept the call and report `Error::Unimplemented`.

## Further Examples

- [`test_loaded_executable_execute`][programs] compiles a StableHLO addition, passes two input buffers to the
  executable, and checks that a cloned completion fence is ready before copying the result to the host.
- The [buffer tests][buffers] show how to supply a host destination and how to share a host allocation with a CPU
  buffer.
- The [distributed runtime examples][distributed] show how processes coordinate through a service and a key-value store.
  [`client_with_key_value_store`][plugins] connects a PJRT client to that store.

[buffers]: https://docs.rs/crate/ryft-pjrt/latest/source/src/buffers.rs
[clients]: https://docs.rs/crate/ryft-pjrt/latest/source/src/clients.rs
[distributed]: https://docs.rs/crate/ryft-pjrt/latest/source/src/distributed.rs
[errors]: https://docs.rs/crate/ryft-pjrt/latest/source/src/errors.rs
[events]: https://docs.rs/crate/ryft-pjrt/latest/source/src/events.rs
[extensions]: https://docs.rs/crate/ryft-pjrt/latest/source/src/extensions/
[guide]: https://platanios.ai/ryft/
[guide-low-level-bindings]: https://platanios.ai/ryft/reference/low-level-bindings.html
[memories]: https://docs.rs/crate/ryft-pjrt/latest/source/src/memories.rs
[mlir-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/README.md#example
[plugins]: https://docs.rs/crate/ryft-pjrt/latest/source/src/plugins.rs
[programs]: https://docs.rs/crate/ryft-pjrt/latest/source/src/programs.rs
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[ryft-manifest]: https://docs.rs/crate/ryft/latest/source/Cargo.toml.orig
[xla-sys-dependencies]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#dependencies
[xla-sys-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#example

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
