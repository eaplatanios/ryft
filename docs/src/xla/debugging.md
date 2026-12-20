# Debugging

A compiled function runs on the device as one program, so a Rust `println!` inside it runs only while the function is
traced, not when the program runs. To see values while the program runs, or to stop it when a value is wrong, the
program itself has to print and check. This chapter adds both to the `energy` function of the
[Introduction](../index.md), collects the printed lines in memory, and reads the programs that Ryft and XLA build from
it. It assumes you have read [Eager Execution](eager-execution.md), which explains how the same function runs eagerly
and compiled.

## Example

`checked_energy` prints the samples, their squares and the energy, and asserts that the energy stays below 100. The
program calls it eagerly and compiled, on a signal that passes the check and on one whose energy is exactly 100. It
needs `ryft` with its `xla` feature:

```toml
{{#include ../../generated/debugging-effects.toml}}
```

```rust
{{#include ../../examples/debugging/effects.rs:imports}}

{{#include ../../examples/debugging/effects.rs:checked_energy}}

{{#include ../../examples/debugging/effects.rs:main}}
```

It prints:

```text
{{#include ../../examples/debugging/effects_output.txt}}
```

## How Prints and Assertions Work

### Printing

[`print`](../api/ryft/trait.Print.html) returns its input unchanged and prints it with a label when the operation runs.
Eagerly, that is as soon as the function reaches it. In a compiled function, XLA calls back into the host while the
program runs, so the lines of every call appear, and not only those of the call that traced the function.

A print has an _effect_, which tells transforms and compilers to retain the print even if nothing uses its output. The
default [`EffectClass::OrderedIo`](../api/ryft/enum.EffectClass.html#variant.OrderedIo) orders prints within one call
and across calls in the same _effect scope_. That is why each successful call prints `samples`, `squares` and `energy`
in that order. Cloning a session handle shares its scope.
[`with_new_effect_scope()`](../api/ryft_xla/sessions/struct.Session.html#method.with_new_effect_scope) starts an
independent sequence for work such as another request.

Use `print_with_effect_class` to relax the ordering.
[`DeviceOrderedIo`](../api/ryft/enum.EffectClass.html#variant.DeviceOrderedIo) orders prints on each device separately.
Inside a [`shard_map`](../sharding/manual-parallelism-with-shard-map.md) that maps every mesh axis, each device can
print its own shard. [`UnorderedIo`](../api/ryft/enum.EffectClass.html#variant.UnorderedIo) retains the print without
ordering it.

### Print Sinks

A session writes printed lines to standard error unless
[`SessionBuilder::print_sink`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.print_sink) installs a _print
sink_. The program installs a [`PrintCapture`](../api/ryft_xla/operations/debugging/struct.PrintCapture.html), which
keeps the lines in memory. You can also pass a closure of type `'static + Fn(&str) + Send + Sync`. Each line has the
form `<label>: <value>`.

A compiled call can return before its prints have run, so read the captured lines only after
[`Session::effects_barrier`](../api/ryft_xla/sessions/struct.Session.html#method.effects_barrier), which waits for the
effects already submitted in this scope, or after `Session::synchronize`, which covers all scopes of the session. The
device waits while the sink runs, so a sink should return quickly. It must not dispatch work or enter a barrier. Waiting
for an array that the printing call computes would also wait for the call that is waiting for the sink. The
[`PrintSink`](../api/ryft_xla/operations/debugging/trait.PrintSink.html) contract lists the rest.

### Assertions

[`assert`](../api/ryft/trait.Assert.html) takes a scalar Boolean condition, a message and labeled values to report, and
fails when the condition is false. Eagerly, it fails at once and returns the error from the call, after the prints that
come before it in the function. That is the third block of the output.

A compiled assertion fails the call. In our runs, `execute` itself returned the error, with the same message. Which
prints ran before the failure is not specified, because assertions follow an order of their own,
[`EffectClass::OrderedAssertion`](../api/ryft/enum.EffectClass.html#variant.OrderedAssertion), which keeps assertions in
order relative to each other but not relative to prints. In our run, `samples` and `squares` were printed for the
failing call and `energy` was not, which is why the example shows the compiled prints only on success.

In a variation of the example on CPU, another compiled call after the failure succeeded and printed its lines. A failure
can also surface after submission, for example while waiting for a result. If a call with ordered I/O fails that way,
its scope can reject the next ordered call with `SessionError::UnacknowledgedEffectFailures`. Call `effects_barrier()`
on the same scope, inspect the failures and account for any effects that already ran. Once the ordered work has
finished, [`acknowledge_effect_errors()`](../api/ryft_xla/sessions/struct.Session.html#method.acknowledge_effect_errors)
lets the next ordered call start a new chain. Acknowledgment leaves errors on existing outputs intact.

## Inspecting Programs

The next program stages `checked_energy` for a vector of three `F32` samples and prints the StableHLO module that the
session lowers it to. It then compiles the function and reads the program that XLA optimized. Keep the same dependencies
and replace all of `src/main.rs`, including the imports.

<details>
<summary>Show the Complete Program for Inspecting <code>checked_energy</code></summary>

```toml
{{#include ../../generated/debugging-programs.toml}}
```

```rust
{{#include ../../examples/debugging/programs.rs:imports}}

{{#include ../../examples/debugging/effects.rs:checked_energy}}

{{#include ../../examples/debugging/programs.rs:main}}
```

</details>

Follow the tokens `%0`, `%2` and `%4` through the three `@ryft.print` calls. Which token reaches `@ryft.assert`? The
last three lines report what the program found in the optimized module.

```text
{{#include ../../examples/debugging/programs_output.txt}}
```

[`Session::export_staged_function`](../api/ryft_xla/sessions/struct.Session.html#method.export_staged_function) produces
the portable form of the function, and
[`ExportedFunction::to_stable_hlo`](../api/ryft_xla/export/functions/struct.ExportedFunction.html#method.to_stable_hlo)
renders it as text. The module shows how the effects are ordered. Each `@ryft.print` call takes a `!stablehlo.token` and
returns the next one, so `%0`, `%2` and `%4` form a chain that runs the prints in order. The token enters as an argument
and leaves as a result, which carries the order from one call to the next. The `@ryft.assert` call takes a fresh token
from `stablehlo.after_all` instead, so nothing orders it relative to the prints. Its only link to them is the energy it
checks.

[`CompiledProgram::optimized`](../api/ryft_xla/compilation/programs/struct.CompiledProgram.html#method.optimized)
returns the optimized program as bytes. On the CPU platform they are a serialized HLO module with its configuration,
which the program searches for the names of the two host callbacks. Both names appear in the bytes. To inspect the
actual instructions, let XLA write the optimized program to a directory with `--xla_dump_to`, as [Configuration
Flags](configuration-flags.md) shows.

## The Boundary of Host Interaction

Prints and assertions reach the host while a compiled function runs. Each is a host callback that XLA calls through its
foreign function interface, and both copy their values to the host. Data does not flow back into the running program,
and a print cannot change what the function computes.

- Ordered prints carry a token from one call to the next, which Ryft admits on the CPU, CUDA and ROCm platforms. CPU is
  checked by the programs in this chapter. CUDA is covered by Ryft's own tests, and ROCm is admitted on the evidence of
  XLA's source without having run on an AMD GPU. This guide ran neither of them.
- The Metal and MPS plugins have no foreign function interface, so neither prints nor assertions can run there.
- A sink receives the lines only on plugins that pass Ryft's execution options on to the callbacks. On other plugins,
  the lines go to standard error.
- In a function that spans several devices, each print and assertion outside a mapped function runs once, on the first
  device that holds its values, after the values are gathered there. This guide did not run such a function.

## Further Examples

- [Configuration Flags](configuration-flags.md) dumps the optimized program as text and explains how XLA options reach
  the compiler.
- [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) covers the dispatcher, which traces the
  function again for every new input signature. Only then does a Rust `println!` inside it run.
- The API reference for [`Print`](../api/ryft/trait.Print.html) and [`Assert`](../api/ryft/trait.Assert.html) defines
  how transforms treat the two operations, for example that differentiation prints only primal values.
