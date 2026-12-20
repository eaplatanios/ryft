# Architecture and Extensibility

Ryft is split into crates that you can change or replace one at a time. This page follows one function through those
crates and then maps the changes you are most likely to make to the public interface where each one starts, the
source file that implements it and the guide that checks it. It assumes you have run the [Introduction](../index.md)
and [Training a Network on XOR](../training/xor.md). The kernel example comes from
[The Kernel Language](../kernels/kernel-language.md).

## One Function Through the Layers

The `energy` function from the introduction is the whole computation:

```rust
{{#include ../../examples/introduction/energy.rs:energy}}
```

The bounds name two _capabilities_, `Mul` and `Reduce`. A capability is a trait in `ryft-core` that says what a value
can be asked to do. `energy` never names a backend, so the caller decides what kind of value flows through it. The
introduction called it in three ways, and each one reaches a different set of crates.

- **Eager call on `Array`.** `Array` is the array type of the reference backend, and it lives in `ryft-core`. It
  implements `Mul` and `Reduce` directly, so `samples.mul(&samples)` multiplies the elements on the host as soon as
  the function reaches it. No other Ryft crate takes part.
- **`differentiate_at(samples).gradient(energy)`.** The differentiation _transform_, which turns a function into
  another function, calls `energy` with values of its own. Each such value carries a _context_, the object that
  decides what applying an operation means. On these values `mul` binds a
  [`MulOperation`](../api/ryft/struct.MulOperation.html) through the context, the context applies that operation's
  differentiation rule, and the numbers are still computed by `Array`. Transforms, their contexts and the rules of the
  built-in operations are all part of `ryft-core`.
- **`jit` from `ryft-xla`.** The first call to the dispatcher's `execute` function traces `energy` with symbolic values
  that record each operation. The result is a _program_, the list of operations that `energy` applied, together with
  their inputs and output types. `ryft-xla` lowers the program to StableHLO through `ryft-mlir` and looks for an
  executable in the session's compilation cache. On a miss, XLA compiles the program. `ryft-pjrt` provides the PJRT
  bindings for compilation and execution. The eager XLA loop in the XOR tutorial also uses compilation. For each device
  operation that the loop reaches, the session looks for a cached program for that operation alone and prepares one on a
  miss.

```text
          Rust functions and parameterized structures
                               │
                               ▼
     ryft-core  ·  capabilities, operations and transforms
              │                                 │
     `Array` (reference)                 traced program
              │                                 │
      eager on the host                     ryft-xla
                                       ┌────────┴────────┐
                                   ryft-mlir         ryft-pjrt
                                   lowering          execution

ryft-kernels  ·  verified definition built from core operations
                    │                           │
            host interpreter             kernel compiler
                                                │
                                     target-specific result
```

The diagram shows where a computation can go, not which crate depends on which. A kernel call can be part of a traced
program, and XLA can lower that call through a configured kernel compiler. A standalone kernel can also be verified
and interpreted without an XLA session. [Crates](../reference/crates.md) lists every crate and its features, and
[its dependency table](../reference/crates.md#how-the-crates-depend-on-each-other) shows which crate depends on which.

The Cargo dependencies keep these paths separate. Within Ryft, `ryft-core` depends only on `ryft-macros`, and
`ryft-kernels` depends only on `ryft-core` and `ryft-macros`. `ryft-xla` adds `ryft-mlir`, `ryft-pjrt` and
`ryft-xla-sys`, which provides the native XLA library. Neither `ryft-xla` nor `ryft-kernels` has a normal dependency
on `ryft-cuda`, `ryft-rocm`, `ryft-triton` or `ryft-mosaic`. The dependency points the other way: each of those four
crates can use `ryft-xla` through an optional dependency, and the `ryft` crate adds each of them through a feature of
the same name.

## Three Independent Choices

The programs you have already run each changed one thing and left the rest in place.

### The Update Rule

In the XOR program, the optimizer appears only in `main`. `Adam::new(0.05)` creates it, `optimizer.initialize` creates
its state, and `optimizer.update` turns gradients into an update. Calling `model.apply_update(update)` returns the next
model. `Linear`, `Mlp`, `loss` and the call to `differentiate_at` do not name the optimizer. Choosing another optimizer
from `ryft-optimizers` changes only those lines.

To write your own optimizer, implement [`Optimizer`](../api/ryft_optimizers/trait.Optimizer.html). Define the state,
create it in `initialize` and implement [`transform`](../api/ryft_optimizers/trait.Optimizer.html#tymethod.transform) to
return the updates and the next state. The default `update` calls `transform` with a shared
[`UpdateContext`](../api/ryft_optimizers/struct.UpdateContext.html) followed by the current parameters, the incoming
updates and the state. If your rule needs the current loss, call `context.require_value(self)?`. Passing `self` lets the
error name your rule when the caller omits the loss, even inside a chain. If the loss is optional, use
`context.value()`. In both cases, [`UpdateArguments`](../api/ryft_optimizers/struct.UpdateArguments.html) has already
checked that any supplied loss is a rank-0 signed floating-point array.

### The Array Representation

The XLA version of the XOR program kept `Linear`, `Mlp`, `loss` and `xor_problem` unchanged and replaced `main`. The
forward pass only requires `A: ArrayOperations`, so the same layers run on `Array` and on XLA arrays. The obligation
moves to the backend, which must provide every capability those bounds name. A function that asks for a capability
the backend lacks does not compile for that backend, as [Writing a Backend](writing-a-backend.md) shows.

### The Device

The kernel in [The Kernel Language](../kernels/kernel-language.md) was verified and then interpreted on the host.
Running it on a device keeps the definition and adds three obligations: admission, compilation and a launch path. A
[`KernelCompiler`](../api/ryft_kernels/compilation/trait.KernelCompiler.html) owns the first two. It admits the
kernel, which checks that it supports every operation the kernel uses and the requested target, and then compiles it.
Inside an XLA program, a [`KernelCustomCallAdapter`](../api/ryft_xla/kernels/trait.KernelCustomCallAdapter.html)
turns the compiled output into a custom call, and a
[`RuntimeProvider`](../api/ryft_xla/sessions/runtimes/trait.RuntimeProvider.html) supplies native handlers when the
launch needs a runtime that the PJRT plugin does not provide. The host interpreter stays the reference that a device
result is compared against.

## Choosing an Interface

Start with the row that describes your change. Each linked file or directory defines the interface and holds its unit
tests in a `tests` module at the end of each file. The last column names the check that shows the change works and the
guide that walks through it.

| Your change | Start with | Check and guide |
|---|---|---|
| Add a layer | A Rust function and a [parameterized structure](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/src/parameters.rs) | Add a bias and follow its path into the gradient. See [Parameter Structures](../concepts/parameter-structures.md). |
| Change training behavior | [`Optimizer`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-optimizers/src/lib.rs) or [`Schedule`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-optimizers/src/schedules.rs) | Change the learning rate over two updates and check the state. See [Optimizers](../training/optimizers.md). |
| Change checkpoint behavior | [`ArrayFormat`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/src/formats.rs) for encoding, [`FileSystem`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/src/filesystems/mod.rs) for storage, [`ParameterHandler`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/src/handlers/parameterized.rs) for parameter conversion or [`PreservationPolicy`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/src/management.rs) for retention | Round-trip one structure and check which saves survive. See [Checkpointing](../training/checkpointing.md). |
| Change a derivative | [`composite`](https://github.com/eaplatanios/ryft/tree/main/crates/ryft-core/src/operations/composites) with `with_jvp` or `with_vjp` | Compare with a numerical derivative and exercise each mode the rule promises. See [Custom Derivatives](../differentiation/custom-derivatives.md). |
| Add a primitive | [`Operation`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/src/programs/operations.rs), its type rule and the capability and provider that apply it | Follow [`AddOperation` and `Add`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/src/operations/arithmetic.rs) from eager execution to tracing. Check interpretation, replay and the transforms it supports. See [Adding a New Operation](../operations/adding-a-new-operation.md). |
| Add a backend | [`Context`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/src/contexts.rs), [`Value`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/src/programs/values.rs), its type and the operation family it implements | Run one function on two backends, then call an operation the new one lacks. See [Writing a Backend](writing-a-backend.md). |
| Run on another XLA platform | A [supported platform](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/sessions/platforms.rs) and its PJRT plugin, or a client supplied to the session | Check device discovery and execution. Adding a platform to automatic selection also needs a feature, plugin loading and selection logic. See [Sessions and Platforms](../xla/sessions-and-platforms.md). |
| Change XLA lowering | A [`LoweringRule`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/lowering/rules.rs) registered with `SessionBuilder::lowering_rule` or `SessionBuilder::named_composite_lowering_rule`, and [`LowerableOperation`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/lowering/operations.rs) for the lowering of an operation family | Inspect the lowered program and compare the result with the built-in lowering in a separate session. See [Lowering Rules and Runtime Extensions](lowering-rules-and-runtime-extensions.md). |
| Compile a kernel | A [`KernelCompiler`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/src/compilation.rs) for a target. Inside XLA programs, a [`KernelCompilerBinding`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/kernels/staging.rs) and a [`KernelCustomCallAdapter`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/kernels/mod.rs) | Reject an unsupported definition and compare an admitted result with the interpreter. See [Using Kernels in Programs](../kernels/using-kernels-in-programs.md). |
| Supply native execution | A [`RuntimeProvider`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/sessions/runtimes.rs) when the execution path needs an additional runtime | Follow the [CUDA integration](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/src/xla/mod.rs) from registration through completion and teardown. See [Custom Calls and Native Code](custom-calls-and-native-code.md). |

Start with a Rust function over existing capabilities. A capability lets you call an operation, but a backend can still
reject a particular case, as [Writing a Backend](writing-a-backend.md#checking-a-backend-against-its-type-rules) shows
for a maximum. To change a derivative, try a composite. A new primitive needs a rule for each path it supports,
including interpretation on the host, each transform and lowering on each compiled backend.

The guides teach the public contract and give you a program you can build downstream. The API reference for
[`Context`](../api/ryft/trait.Context.html), [`Value`](../api/ryft/trait.Value.html) and
[`Operation`](../api/ryft/trait.Operation.html) states the full contracts of the core interfaces. Contributors
changing Ryft itself follow the
[operation skill](https://github.com/eaplatanios/ryft/blob/main/.agents/skills/add-or-review-core-operation/SKILL.md)
in the repository.
