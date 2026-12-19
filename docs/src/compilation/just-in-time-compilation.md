# Just-In-Time Compilation

`ryft::xla::jit` wraps a Rust function so that its first call requests an executable and later calls with matching
inputs can reuse it. This chapter shows when that reuse happens. You will call one compiled function with different
inputs, see which calls reuse earlier work and read the explanation Ryft gives for each call that does not. Then you
will compile the whole training step of [Training a Network on XOR](../training/xor.md), with the model and the
optimizer state donated to each step. The chapter assumes you have run the [Introduction](../index.md) and know what a
[session](../xla/sessions-and-platforms.md) is. It applies to the XLA backend only.

## Example

The only dependency is `ryft` with its `xla` feature:

```toml
{{#include ../../generated/jit-specializations.toml}}
```

The program squares the samples of a signal and reduces them to one number. With `ReductionKind::Sum` that number is
the energy of the signal, as in the Introduction, and with `ReductionKind::Mean` it is the mean of the squares. It
calls the same compiled function five times:

```rust
{{#include ../../examples/jit/specializations.rs:imports}}

{{#include ../../examples/jit/specializations.rs:main}}
```

Run `cargo run` and read the ends of the three `miss:` lines. The first says the cache is empty. The next two explain
what changed. Look for `f32[4]` on one and `Mean` on the other.

```text
{{#include ../../examples/jit/specializations_output.txt}}
```

The first call compiles, the second reuses that work, and the third and fourth compile again. The last call reuses
the code compiled for the first one. The rest of this section explains each of these decisions.

## How the Dispatcher Reuses Compiled Code

### One Version per Specialization

`jit` returns a _dispatcher_. It compiles nothing until `execute` supplies inputs. Each call to `execute` computes a
_specialization key_ from what the call passes and looks for a version of the function compiled for that key. Such a
version is a _specialization_. The key holds:

- the static input, here the `ReductionKind`,
- the structure of the dynamic input, here a single array,
- the type of each array, which includes its data type and shape,
- and any runtime shardings over auto mesh axes that the dispatcher needs in addition to those types.

For these single-device inputs the type captures all the placement information that matters to dispatch. On a mesh with
[auto axes](../sharding/meshes-and-sharded-arrays.md#explicit-versus-auto-axes), an array's type omits the placement
over those axes. The [`DispatchKey`](../api/ryft_xla/compilation/keys/struct.DispatchKey.html) then records the relevant
runtime placement unless the compilation options already specify the input shardings.

The values of the samples are not part of the key. The second call has different samples from the first and the
same key, so it is a _hit_. The five calls of the example make the following decisions:

| Call | Static input | Input type | Result | Dispatcher action |
|---|---|---|---:|---|
| 1 | `Sum` | `f32[3]` | 13 | Miss. Nothing is retained yet. |
| 2 | `Sum` | `f32[3]` | 9 | Hit. |
| 3 | `Sum` | `f32[4]` | 9 | Miss. The shape differs. |
| 4 | `Mean` | `f32[3]` | 3 | Miss. The static input differs. |
| 5 | `Sum` | `f32[3]` | 41 | Hit. The specialization of call 1 is still retained. |

The dispatcher retains up to 256 specializations, which is the second number on each `miss:` line, so the fifth call
finds the version that the first call prepared even though two other versions were compiled in between.

### What Happens on a Miss

On a miss the dispatcher runs three phases before it can execute anything. The closure receives _tracers_ instead of
arrays. A tracer is a value that records each operation applied to it, so _tracing_ the closure produces a _program_,
the recorded list of operations with their input and output types. _Lowering_ translates the program into
[StableHLO](https://openxla.org/stablehlo/spec), and _compilation_ asks the session to find or compile an executable. A
hit skips all three and goes straight to _execution_.

```text
                  `compiled.execute(kind, input)`
                                │
                                ▼
          specialization key: static input, input structure,
                  input types and their placement
                                │
              hit ┌─────────────┴─────────────┐ miss
                  │                           ▼
                  │               trace the closure into a program
                  │                           │
                  │                           ▼
                  │                  lower it to StableHLO
                  │                           │
                  │                           ▼
                  │             find or compile an executable
                  │                           │
                  └─────────────┬─────────────┘
                                ▼
                       run the executable
```

The `traces`, `lowerings` and `compilation requests` counters in
[`compiled.statistics()`](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.statistics)
count these phases. Each of the three misses traced, lowered and requested one compilation. A hit never calls the
closure, so any Rust code in the closure (e.g., a `println!`) runs once per specialization and not once per call.

### Static Inputs

The first argument of the closure is the _static input_. The dispatcher passes it to the closure as an ordinary Rust
value while it traces, so the closure can branch on it with `if` or `match` and the program contains only the branch
taken. The program for `Mean` and the program for `Sum` are different programs, which is why the fourth call
compiled. The static input type must implement `Clone`, `Debug`, `Eq` and `Hash`. Use it for configuration with few
distinct values, such as an axis, a flag or a reduction kind, and pass numbers that change from call to call as
arrays. `()` means that the function has no static input, as in the Introduction.

### Reading the Miss Reporter

[`with_miss_reporter`](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.with_miss_reporter)
installs a function that the dispatcher calls on every miss before it traces. Each
[`DispatchMissExplanation`](../api/ryft/struct.DispatchMissExplanation.html) compares the requested key with the
closest retained specialization and names the first part of the key, in the order of the list above, in which they
differ. When that part is the types and placements of the arrays, it lists every array that differs. In the output,
the third call reports that the type is `f32[4]` now and `f32[3]` before. The input path `$` names the whole input,
because the input is a single array. For a structure of arrays, each path names a leaf whose type changed. The fourth
call reports the static input instead. Hits do not call the reporter.

### Dispatch Misses and XLA Compilations

A miss requests a compilation, but it does not always make XLA compile. The session keeps a compilation cache that
all functions compiled through it share, and the last line of the output reads its statistics through
[`session.compilation_cache()`](../api/ryft_xla/sessions/struct.Session.html#method.compilation_cache). Here every
request needed a new executable, so XLA compiled three times.

To see the difference, move the `let compiled = jit::<...>(...)` statement, including its miss reporter, into the
loop, pass `options.clone()` to it and remove the dispatcher statistics and their assertion. Each call then gets a
new dispatcher with nothing retained, and all five calls print `no specialization is retained`. The last line still
reads `XLA compilations = 3`, because the session found the executables for the second and fifth calls in its cache.
Each of those calls still traced and lowered the function again, which the dispatcher outside the loop avoids.
[Compilation Cache](compilation-cache.md#reuse-in-one-process) explains how the session matches a request to an
executable and how a later process can reuse it.

## Compiling a Training Step

The XOR program of [Training a Network on XOR](../training/xor.md#xla) runs each XLA operation as the loop reaches
it. The program below compiles the whole step instead, which computes the loss and the gradients, updates the Adam
state and applies the updates. Add `ryft-optimizers` to the dependencies:

```toml
{{#include ../../generated/jit-xor-step.toml}}
```

The model is the one of the XOR chapter, with three more derives on its two structures that `jit` needs, as
[When a Structure Cannot Be a Key](#when-a-structure-cannot-be-a-key) explains. The XOR chapter's file does not have
them, so this program carries its own copy of the two structures and of `loss` and `xor_problem`, which are unchanged,
and takes only the imports and `forward` from that file. The new parts are `train_step` and `main`:

```rust
{{#include ../../examples/jit/xor_step.rs:imports}}
{{#include ../../examples/xor/model.rs:imports}}

{{#include ../../examples/jit/xor_step.rs:model}}

{{#include ../../examples/xor/model.rs:forward}}

{{#include ../../examples/jit/xor_step.rs:functions}}

{{#include ../../examples/jit/xor_step.rs:main}}
```

`cargo run` prints the following:

```text
{{#include ../../examples/jit/xor_step_output.txt}}
```

The first five lines agree to the printed precision with the eager runs in the XOR chapter on the CPU. The program
checks that each prediction is within 0.01 of its target. The last line shows one dispatch miss followed by 199 hits.
Only the first step asked the session for an executable. The dispatcher counters alone cannot tell whether the session
compiled it or found it in the cache.

### One Step as One Function

`train_step` is the body of the eager loop, written for `ArrayCompilationTracer` leaves, which are the tracers that a
compiled function receives. Differentiation and the optimizer work on tracers as they do on arrays, so the whole step
ends up in one program and XLA can optimize the forward pass, the backward pass and the update together. The step
returns `ProgramError`, which both the derivative and the optimizer errors convert into, and the closure passed to
`jit` converts it into the XLA error.

The step takes the model, the Adam state, the inputs and the targets and returns the next model, the next state and
the loss. `StepInputs<ArrayType>` and `StepOutputs<ArrayType>` describe these structures to `jit`, and
`StepInputs<ArrayCompilationTracer>` is what the closure receives.

### Donating the Model and the State

Each step replaces the model and the state with new ones, so the old arrays are dead as soon as the step starts.
[`with_donation_flags`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_donation_flags)
marks them as _donated_. A donated input lets the executable reuse its device buffer for an output instead of
allocating a new one. The flags form one `bool` per leaf, in the order of the inputs. Here that is one per model
array, one per state array, and `false` for the inputs and targets, which every step reads again.

`step.execute` takes its inputs by value, so Rust already prevents the loop from using a donated model after the
call. Donation is a permission and not a guarantee. XLA may still allocate new outputs, and an array whose device
buffers another clone still shares is not donated. This program does not measure whether XLA reused the buffers.

### Logging Outside the Compiled Function

The step returns the loss as a device array, and the loop copies it to the host only every 50 steps. A `println!`
inside `train_step` would run only while the step is traced, not once per step, and it would see tracers rather than
numbers. Reading a value on the host waits for the device to finish computing it, so keeping the logging outside
also keeps the host from waiting on every step.

The predictions come from a second compiled function, `predict`, for the same device. Its first call is its only
miss, and it is not counted in the statistics of `step`. Calling `model.forward(&inputs)` eagerly on the trained model
instead fails with a `mesh mismatch` error that names two meshes, one with a `device` axis and one without axes.
Compiling the forward pass for the mesh of the step, as `predict` does, runs.

## When a Structure Cannot Be a Key

The input structure is part of the specialization key, so `jit` requires that the parameter structure of its input
implements `Eq` and `Hash`. For the model, that structure is `Mlp<Placeholder>`, the model with each leaf replaced
by a placeholder. The XOR chapter derives only `Clone` and `Parameterized`:

```rust
{{#include ../../examples/jit/unhashable.rs:model}}
```

With these two structures in place of the ones above, the program does not compile. Among the errors, `rustc`
reports the following:

```text
error[E0277]: the trait bound `Mlp<Placeholder>: Eq` is not satisfied
error[E0277]: the trait bound `Mlp<Placeholder>: Hash` is not satisfied
help: consider annotating `Mlp<Placeholder>` with `#[derive(Eq, Hash, PartialEq)]`
```

Restore the derives of `PartialEq`, `Eq` and `Hash` on both `Linear` and `Mlp`. The dispatcher hashes the parameter
structure of the input, so the model's array values need no such derives. Structures used only for outputs need none of
these derives either.

## Further Examples

- [Staging and Ahead-of-Time Compilation](staging-and-ahead-of-time-compilation.md) shows how to trace a function, lower
  and compile it before the inputs exist, then run it when they arrive.
- [Dynamic Shapes and Padding](dynamic-shapes-and-padding.md) avoids one specialization per sequence length.
- [Compilation Cache](compilation-cache.md) reuses executables across processes.
- [What Gets Reused?](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#what-gets-reused) in
  the XLA README follows the energy example through the same decisions.
- The API reference for [`jit`](../api/ryft_xla/compilation/functions/fn.jit.html) and
  [`DispatcherStatistics`](../api/ryft/struct.DispatcherStatistics.html) defines what the dispatcher retains and
  counts.
