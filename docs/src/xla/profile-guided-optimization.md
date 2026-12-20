# Profile-Guided Optimization

XLA can compile a program again with the costs that it measured while the program ran. In Ryft, _profile-guided
optimization_ runs the compiled program as usual, collects runtime profiles of a few of its executions, compiles it once
more with the aggregated profile and switches the later calls to the optimized executable. The switch happens inside
ordinary calls, so the code that calls the function does not change.

This chapter configures a policy for that lifecycle, shows what happens on a platform that cannot profile and walks
through the lifecycle on CUDA, including a profile that a second session reloads from disk. It applies to the XLA
backend only and assumes the `jit` dispatcher of [Just-In-Time Compilation](../compilation/just-in-time-compilation.md).
Only CUDA and ROCm can profile. This guide ran the CPU part on the CPU plugin and the CUDA part on a DGX Spark with one
NVIDIA GB10 and the CUDA 13.4 runtime libraries, in one process.

## Example

The first program needs `ryft` with its `xla` feature and runs on any supported host:

```toml
{{#include ../../generated/profiling-targets.toml}}
```

```rust
{{#include ../../examples/profiling/targets.rs:imports}}

{{#include ../../examples/profiling/targets.rs:main}}
```

Run `cargo run` and compare the last two lines. The first request fails because it requires profiling on the CPU. The
second succeeds with no policy.

```text
{{#include ../../examples/profiling/targets_output.txt}}
```

## How Profile-Guided Optimization Works

### The Policy

A [`ProfileGuidedOptimizationOptions`](../api/ryft_xla/compilation/profiling/struct.ProfileGuidedOptimizationOptions.html)
value is the _policy_ of the lifecycle. `new(2, 4)` asks for two successful profiles in at most four profiling attempts,
counting failed ones. The output shows the defaults of the other settings, which are one unprofiled warmup execution
before profiling starts and an aggregation at the 90th percentile of the measured instruction costs. `new` returns
`Error::Compilation` when the profile count is zero or larger than the number of attempts. The `with_` functions of the
policy change the warmup executions, the percentile, the profile version and the agreement timeout of several processes.

You can set a default for a session or choose a policy for one function.

| Where | What follows the policy |
|---|---|
| [`SessionBuilder::profile_guided_optimization`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.profile_guided_optimization) | The executable specializations of `jit` and `jit_statefully` in this session unless the function has its own policy. |
| [`CompilationOptions::with_profile_guided_optimization`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_profile_guided_optimization) | The function compiled with these options. Its policy takes precedence over the session default. |
| [`CompiledFunction::profile_guided`](../api/ryft_xla/compilation/functions/struct.CompiledFunction.html#method.profile_guided) | The executable handle it returns for an already compiled function. The original function must have neither a policy nor a profile. |

`compile` and `compile_statefully` do not inherit the session default. To profile a function compiled ahead of time, set
the policy in its compilation options or call `profile_guided` afterward. If you supply a profile with
`with_feedback_directed_profile`, XLA compiles with that profile right away and Ryft skips automatic profiling, even
when the function or session has a policy.

A function called inside a trace or a transform becomes part of the enclosing program, so it does not collect a separate
profile. The session policy does not apply to eager operations.

### Target Limits

Collecting a profile requires CUDA or ROCm and the PJRT profiler extension. Building the CPU session with a policy in
the example fails with `Error::Compilation`, whose message names the platform. On the CPU, calling
`CompiledFunction::profile_guided` or compiling a function with a policy and no supplied profile fails the same way.

The example's `new_session` supplies the policy only when you explicitly select CUDA or ROCm. It leaves profiling off
for `Platform::Auto`, even if that choice would select a GPU. The program ends by checking that the CPU session built
this way returns `None` from `session.profile_guided_optimization()`.

### The Phases

The second program uses `jit` to compile the `energy` function of the [Introduction](../index.md) in a CUDA session with
a policy and a disk cache. It calls the function five times and prints the phase after each call. A second session then
calls the same function once. This requires Linux, an NVIDIA GPU and the CUDA 13 PJRT plugin with its profiler
extension. Enable the `cuda-13` feature of `ryft` and add `tempfile` for the shared cache directory.

```toml
{{#include ../../generated/profiling-cuda.toml}}
```

```rust
{{#include ../../examples/profiling/cuda.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/profiling/cuda.rs:main}}
```

On the DGX Spark, the first session printed the phase `Profiling` after calls 0 and 1, with one profile collected after
call 1, and `Optimized { profiles_collected: 2, profile_attempts: 2 }` after calls 2 to 4. Its statistics lines were
`baseline = 3, warmup = 1, profiled = 2, optimized = 2` and `persisted = 1, restored = 0`. The second session printed
`Optimized { profiles_collected: 0, profile_attempts: 0 }` after its only call, then
`baseline = 0, warmup = 0, profiled = 0, optimized = 1` and `persisted = 0, restored = 1`.

Read the [phase](../api/ryft_xla/compilation/profiling/enum.ProfileGuidedOptimizationPhase.html) after each call to see
which executable will run next.

1. `Profiling` holds while the baseline executable stays active. The first call is the warmup, which runs without the
   profiler. The next calls run under the profiler and wait for their own completion.
2. The call that collects the last required profile aggregates the profiles and moves to `Compiling` while it recompiles
   the program. In this run, call 2 used the baseline and installed the optimized executable before returning.
3. `Optimized` holds once the optimized executable runs every later call.
4. `Failed` holds when profiling or the second compilation stops for good, for example when the attempts run out
   before enough profiles succeed. The baseline executable stays active, and the `reason` field says why.

The dispatcher waits for the warmup and profiled calls to complete. After the switch, `compiled.execute((), input)?` can
return a pending array. The example's `output.copy_to_host()?` waits for the energy before checking it. To measure the
time to a ready result without copying it, call `output.block_until_ready()?` just after `compiled.execute` and stop the
clock before `copy_to_host`.

The array dispatcher that `jit` returns exposes `execute`. An `ExecutableFunction` also exposes
[`execute_async`](../api/ryft_xla/compilation/functions/struct.ExecutableFunction.html#method.execute_async), which runs
the active executable without claiming a warmup or collecting a profile. Use `execute` during warmup and profiling. See
[Execution and Completion](../compilation/staging-and-ahead-of-time-compilation.md#execution-and-completion) for how to
wait for a whole call.

### Statistics

[`profile_guided_specializations`](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.profile_guided_specializations)
returns the phase and the
[`ProfileGuidedOptimizationStatistics`](../api/ryft_xla/compilation/profiling/struct.ProfileGuidedOptimizationStatistics.html)
of each specialization of a dispatcher, from the most to the least recently used. A function from `compile` reports the
same pair through `profile_guided_optimization`. The statistics count executions of each kind, profiling attempts and
failures, compilations with a profile, and the profiles that were persisted and restored. They hold no timings, so
measure the speed of the optimized executable yourself, after the switch.

### Persisting and Reloading a Profile

With a disk cache, the session writes the aggregated profile next to the executables once the optimized executable is
active. A failure to write it is counted in `profile_persistence_failures` rather than returned, because the optimized
executable already runs. A later session that compiles the same program with the same cache reads the profile, compiles
with it right away and starts in `Optimized` with zero profiles collected, and its `profile_restoration_hits` is 1. The
second session of the program shows that, as its `restored = 1` line on the GB10 did.

The profile is stored under the persistent compilation key of the baseline program together with the profile count, the
percentile, the profile version and the number of warmup executions. Changing any of these, or the program, collects a
new profile. The agreement timeout is not part of the key. To keep a profile across runs, open the same directory with
[`DiskCache::open`](../api/ryft/struct.DiskCache.html#method.open) in every run. The example removes its directory at
the end, so each run starts without a profile.

### Several Processes

This guide ran no program of several processes on GPUs, so this section describes the source. When the mesh of a
program spans several processes, every process profiles its own executions, and the processes agree through their
distributed runtime (or, in a session without one, through the artifact exchange of its compilation cache) on the
profile and on one call at which all of them switch to the optimized executable or all keep the baseline. The CUDA tests
of the profiling module explain why. The latency hiding scheduler can order the collectives of the baseline and the
optimized executable differently, so processes that ran different executables for one call could hang or exchange the
wrong values.

A process waits for a record of another process for at most the agreement timeout, which is 20 minutes by default. A
process whose wait ends proposes to keep the baseline, but every process follows the one decision that the records
hold, so the processes still switch together or not at all. Only the leader of the agreement, the lowest process that
owns a device of the mesh, persists the profile. A policy over several processes is refused when the session has
neither a distributed runtime nor an artifact exchange that covers them. The calls themselves stay the job of the
caller, so every process must still call the function in the same order, as
[Multiple Processes](../sharding/multiple-processes.md) explains.

## Further Examples

- The [profiling module](../api/ryft_xla/compilation/profiling/index.html) describes the lifecycle, the shared state of
  handles of one program and the agreement among processes.
- [`CompilationOptions::with_feedback_directed_profile`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_feedback_directed_profile)
  compiles with a profile that you collected yourself, for example with `collect_feedback_directed_profile`.
- [Sessions and Platforms](sessions-and-platforms.md) shows how to read the platform that a session selected.
