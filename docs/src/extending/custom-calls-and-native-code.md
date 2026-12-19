# Custom Calls and Native Code

A _custom call_ is a StableHLO operation that passes its inputs to a native function registered with XLA under a name.
The function is called a _handler_. Use a custom call when a program needs work that XLA cannot compile from StableHLO,
such as a host library or a kernel you compiled yourself. The handler receives raw pointers and runs inside XLA, so
neither Ryft nor XLA can check what it does with them. The code that registers it takes on that responsibility.

This chapter writes a handler in Rust, registers it through a runtime provider of a session, calls it, checks the
result on the host and propagates an error from the handler. It then follows the CUDA integration from registration
to teardown. It assumes [Sessions and Platforms](../xla/sessions-and-platforms.md) and applies to the XLA backend
only.

## Example

The only dependency is `ryft` with its `xla` feature. The handler is an `unsafe extern "C"` Rust function, so you can
write the whole example in `src/main.rs`.

```toml
{{#include ../../generated/custom-calls-native-handler.toml}}
```

```rust
{{#include ../../examples/custom_calls/native.rs:imports}}

{{#include ../../examples/custom_calls/native.rs:handler}}

{{#include ../../examples/custom_calls/native.rs:provider}}

{{#include ../../examples/custom_calls/native.rs:main}}
```

The CPU output of `cargo run` shows three outcomes. The first call returns 13. The handler rejects the second input, and
the last call fails before reaching the handler because the new session lacks the provider.

```text
{{#include ../../examples/custom_calls/native_output.txt}}
```

## How Custom Calls Work

### Declaring the Call

[`CustomCallOperation::new`](../api/ryft/struct.CustomCallOperation.html) names the target, which is the name the
handler is registered under, and the types of the outputs. XLA allocates the outputs from these types before it calls
the handler, so they are part of the contract between the program and the handler. `with_attribute` adds constant
attributes that the handler reads from its call frame. The example needs none.
[`with_runtime_requirements`](../api/ryft_xla/sessions/runtimes/trait.CustomCallOperationExtension.html) records the
runtime contract that the call needs, here `guide.energy` version 1.

[`CustomCall::custom_call`](../api/ryft/trait.CustomCall.html) applies the operation. The example calls it eagerly on
arrays placed in a session. Inside a traced function, the same call becomes an instruction of the program. Ryft
lowers it to a `stablehlo.custom_call` with API version 4, the typed foreign function interface (FFI) of XLA. The
built-in reference backend rejects custom calls, because it has no native handlers.

### The Handler ABI

XLA calls a handler with a pointer to a call frame, which describes the inputs, the outputs, the attributes and the
execution stage. The handler returns a null pointer on success and an XLA error otherwise. The
[XLA FFI documentation](https://openxla.org/xla/custom_call) defines this contract.
[`FfiHandler::dispatch`](../api/ryft_pjrt/extensions/ffi/handlers/struct.FfiHandler.html#method.dispatch) handles its
mechanics. It answers metadata queries, where `FfiTypeId::UNKNOWN` declares that the handler keeps no state. For a
regular invocation with a valid frame and error API, it calls the closure with a safe
[`FfiCallFrame`](../api/ryft_pjrt/extensions/ffi/handlers/struct.FfiCallFrame.html). It turns an `FfiError` into an
error that XLA owns and catches a panic unwinding out of the closure as `FfiError::Internal`. The closure selects the
stages it handles. `energy_handler` computes in the execution stage only.

### Trust and Memory Safety

The `unsafe` blocks of `native_energy` rely on properties that no metadata check can establish, so each `SAFETY`
comment says where its property comes from. `validate_type_and_shape` compares the buffer descriptors with what the
handler expects, which catches a call declared with other types. It cannot show that a pointer is valid for the
declared extents. That guarantee comes from XLA, which allocated the buffers.

| Property | How the example establishes it |
|---|---|
| Memory space | The handler is registered for `"cpu"` only, and the provider rejects other platforms, so pointers refer to host memory. |
| Bounds | XLA allocates each buffer for the type and extents of its descriptor, and the handler checks the descriptor first. |
| Alignment | The handler rejects pointers that are not aligned for `f32` instead of assuming an alignment. |
| Aliasing | The call declares no input-output alias, so the output never shares memory with the input. |
| Lifetime | The slice and the pointers live only for the call. The handler keeps nothing after it returns. |
| Completion | The CPU handler finishes its work before it returns, so the execution sees the written output. |

A handler that finishes its work later, such as a GPU kernel on a stream, must tell XLA when the work completes and
keep everything it uses alive until then. [`FfiFuture`](../api/ryft_pjrt/extensions/ffi/futures/struct.FfiFuture.html)
represents such work. The CUDA integration below launches on the stream of the invocation instead.

Keep the handler independent of the session that launched it. An opaque registered handler must never reenter Ryft
dispatch or wait on a barrier. For example, calling `session.synchronize()` inside `native_energy` could wait for the
very call that needs the handler to return. Compute from the buffers in the handler, return to XLA and wait in the
caller. See [Effects and Completion](../api/ryft_xla/sessions/struct.Session.html#effects-and-completion).

### Which Programs Can Call a Handler

[`Client::register_ffi_handler`](../api/ryft_pjrt/clients/struct.Client.html#method.register_ffi_handler) registers the
target name for a platform in the PJRT plugin. Other sessions in the same process using that plugin and platform can
reach the handler. Registering `guide.energy` for the CPU does not register it for CUDA.

In a variation of the example, a second CPU session had no provider and called `guide.energy` with no runtime
requirement. Before the first session ran the provider, the second session reported the missing handler.

```text
No FFI handler registered for guide.energy on a platform Host (canonical host)
```

The same call succeeded with `[13.0]` after the provider had registered the handler. A runtime requirement therefore
makes sure that the handler is registered when a program needs it. It does not limit which programs can call the
handler. Choose target names that no other library uses, and register only handlers you trust with every program the
process runs.

### Errors from the Handler

The second signal has a `NaN` at index 1. The handler returns `FfiError::invalid_argument` with the message
`sample 1 is not finite`. In the CPU run, `custom_call` returned that error directly. The call can also return a
pending output. In that case, [`block_until_ready`](../api/ryft_xla/arrays/struct.Array.html#method.block_until_ready)
waits for execution and reports the failure. The program checks for the same message in either case. The first call
already waits for its output when it copies the energy to the host.

To try a different error, change the declared output in `CustomCallOperation::new` from `DataType::F32` to
`DataType::F64`. Now even the first call fails. In our run `validate_type_and_shape` reported
`output buffer differs from its declared element type or shape`. Restore `DataType::F32` to run the rest of the
example. An unwinding panic in the closure would produce an error starting with `FFI handler panicked`, according to
the source of `dispatch`. This guide did not run that case.

### The Runtime Provider

A [`RuntimeProvider`](../api/ryft_xla/sessions/runtimes/trait.RuntimeProvider.html) implements one runtime contract
for a session. [`RuntimeExtensions`](../api/ryft_xla/sessions/runtimes/struct.RuntimeExtensions.html) collects the
providers of a session. `RuntimeExtensions::new()` starts with the built-in providers of Ryft, such as the one for
printing, and `with_provider` adds one more.

The session calls `initialize` once for each requirement, before it first compiles, loads or executes a program that
needs it, and keeps the returned
[`RuntimeExtension`](../api/ryft_xla/sessions/runtimes/trait.RuntimeExtension.html) for later calls. `EnergyProvider`
checks the ABI version and the platform before it registers the handler. A variation that required version 2 failed
with ``runtime extension `guide.energy` does not support ABI version 2``. A failed initialization may be retried, so
registration must be safe to repeat. XLA accepts a second registration of the same handler.

A session without a provider for the requirement rejects the call before it can submit the work to the device. The
last line of the output shows this failure even though the first session has already registered the handler. The
returned extension can also check the devices of each execution in `validate` and attach data for the handler in
`prepare`. `EnergyRuntime` keeps no state and uses both defaults.

### Following the CUDA Integration

The CUDA integration in [`ryft-cuda`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/src/xla/mod.rs)
uses the same pieces for compiled GPU kernels. This guide describes it from its source and did not run it.

```text
  unsafe runtime_provider()       caller vouches for every kernel image
            │
            ▼
  first program that needs        initialize: reject non-CUDA clients, load the
  `ryft.kernel.cuda`              driver and a launcher, register the handler
            │
            ▼
  every execution                 validate the devices, retain the launcher,
                                  lend it to the handler as user data
            │
            ▼
  handler                         check the buffers, launch on the stream of
                                  the invocation
            │
            ▼
  completion and teardown         release the launcher, unload cached modules
```

[`ryft_cuda::xla::runtime_provider`](../api/ryft_cuda/xla/fn.runtime_provider.html) is `unsafe` because neither XLA
nor the CUDA driver can verify that a kernel image matches its declared parameters, stays within its buffers, respects
aliasing and keeps asynchronous resources alive. Its caller must control every program that any session using the
provider runs, including restored executables and handwritten custom calls. The Triton and cuTile compiler
bindings supply this provider for the kernels they compile, so only raw calls and restored executables add it by hand.

In `prepare`, the runtime checks that the execution uses the client it was initialized for. It keeps a reference to
the launcher with
[`ExecutionResources::retain`](../api/ryft_xla/sessions/runtimes/struct.ExecutionResources.html#method.retain) until
the execution completes, and passes a pointer to it to the handler with the `unsafe`
[`add_ffi_user_data`](../api/ryft_xla/sessions/runtimes/struct.ExecutionResources.html#method.add_ffi_user_data). Its
safety argument is that the retained reference outlives every use of the pointer. The launcher unloads cached modules
during cleanup, including when the last session is dropped, and the caller must make sure that no CUDA graph capture
runs during a launch or that cleanup.

## Further Examples

- The tests of [`ryft-xla/src/sessions/runtimes.rs`][runtime-tests] write providers whose extensions pass state to a
  handler through `prepare` and user data.
- The tests of [`ryft-xla/src/operations/custom_call.rs`][call-tests] read attributes in a handler.
- [Lowering Rules and Runtime Extensions](lowering-rules-and-runtime-extensions.md) changes the StableHLO of an
  operation when no native code is needed.
- [Using Kernels in Programs](../kernels/using-kernels-in-programs.md) calls compiled kernels, whose bindings supply
  their runtime providers.

[runtime-tests]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/sessions/runtimes.rs
[call-tests]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/operations/custom_call.rs
