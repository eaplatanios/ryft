# Configuration Flags

XLA has hundreds of compiler options, from where it writes its intermediate programs to how it fuses operations.
Ryft lets you set them at three levels: for the whole process through the `XLA_FLAGS` environment variable, for every
compilation of a session, and for one compiled function. This chapter sets the same option at each level and checks
which compilations it reached and what it did to compilation reuse. It assumes you have read
[Sessions and Platforms](sessions-and-platforms.md) and know how [`jit`](../compilation/just-in-time-compilation.md)
wraps a function.

The option is `xla_dump_to`, which makes XLA write every module it compiles to a directory. Its effect is a set of files
that a program can count.

## Example

The program uses the `energy` function of the [Introduction](../index.md). It needs `ryft` with its `xla` feature and
`tempfile` for a fresh dump directory.

```toml
{{#include ../../generated/flags-dumps.toml}}
```

```rust
{{#include ../../examples/flags/dumps.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/flags/dumps.rs:main}}
```

Run `cargo run` without arguments. The program counts the optimized modules in each directory before removing the
temporary files. On the CPU platform the two compilations of `energy` account for one module in `process` and one in
`function`. Look for the extra module in `process`.

```text
{{#include ../../examples/flags/dumps_output.txt}}
```

XLA also logs that dumping is enabled on standard error.

## How the Three Levels Work

### The Process: `XLA_FLAGS`

XLA reads `XLA_FLAGS` once when it initializes. The program starts a child process with the flag already set and passes
it the temporary directory as its first argument. Only the child creates sessions. This keeps the environment of the
running program unchanged.

To inspect the files yourself, pass a fresh directory as the first argument. The program then uses the flags you set in
the shell and leaves the files in place. In a Unix shell, run these commands in the same Cargo project.

```sh
dumps=$(mktemp -d) &&
  XLA_FLAGS="--xla_dump_to=$dumps/process" cargo run -- "$dumps" &&
  ls "$dumps/process"
```

The argument tells the program where to count files. The flag tells XLA where to write them. Keep the `/process` suffix
on the flag so that the two agree. Each run starts new sessions without a disk cache. In your own project, start a new
process and temporarily disable the disk cache or point it at an empty directory. Restoring an executable skips the
compilation that would write the dump.

The `process` directory holds two optimized modules. One is the `energy` function. The other is a module of one
operation that Ryft compiles, but never runs, to find out whether the compiler accepts the Shardy sharding annotations
that Ryft emits. Each module produces several files, such as the program before optimization
(i.e., `*.before_optimizations.txt`), the optimized program (i.e., `*.cpu_after_optimizations.txt`) and the buffer
assignment. The optimized program of `energy` looks like this, with the `metadata`, `sharding` and `frontend_attributes`
attributes removed and long lines wrapped:

```text
%fused_computation (param_0.2: f32[3]) -> f32[] {
  %param_0.2 = f32[3]{0} parameter(0)
  %multiply.0 = f32[3]{0} multiply(%param_0.2, %param_0.2)
  %constant.0 = f32[] constant(0)
  ROOT %reduce.0 = f32[] reduce(%multiply.0, %constant.0), dimensions={0},
      to_apply=%region_0.1
}

ENTRY %main.2 (Arg_0.3: f32[3]) -> f32[] {
  %Arg_0.3 = f32[3]{0} parameter(0)
  ROOT %multiply_reduce_fusion = f32[] fusion(%Arg_0.3), kind=kLoop,
      calls=%fused_computation
}
```

XLA fused the multiplication and the sum into one loop. The file names and the numbers in the instruction names
(`module_0002`, `%param_0.2`) depend on the order of compilations in the process, so they vary between programs.

The flags that XLA accepts are defined, with a description of each, in
[`debug_options_flags.cc`](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc).

### One Function: Compilation Options

[`CompilationOptions::with_pjrt_compilation_option_override`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_pjrt_compilation_option_override)
sets one XLA option by name for the compilations of one function, and it takes precedence over `XLA_FLAGS` for that
option. The `function` directory holds the one module that the overridden function compiled, and the `process` directory
did not receive a second copy of it.

The session includes the override in its in-memory cache key. The first dispatcher with the override therefore missed
the program that the plain dispatcher had compiled, and the session compiled `energy` a second time. The next dispatcher
asked for the same key, so the session returned the executable it already had. That accounts for the two compilations
and one memory hit in the first output line. The [disk cache](../compilation/compilation-cache.md#invalidation) omits
this override because it only changes where XLA writes diagnostics.

### Every Compilation of a Session

[`SessionBuilder::compilation_options`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.compilation_options)
takes [`SessionCompilationOptions`](../api/ryft_xla/compilation/options/struct.SessionCompilationOptions.html), the
defaults that every compilation of the session starts from. They apply to compiled functions, to the programs of eager
operations and to loaded exported functions. The second session in the program never compiled a function, but its two
eager operations each compiled a module into the `session` directory.

A function can still override a session default. Overrides of single options from the two levels are merged, and the
function wins where both name the same option. A complete
[`PjrtCompilationOptions`](../api/ryft_pjrt/protos/struct.CompilationOptions.html) template, set with
`with_pjrt_compilation_options`, replaces the template and the overrides of the session as a whole instead.

## Changing Flags After Initialization

To change a compiler option while the process runs, use an override on a session or function. To change `XLA_FLAGS`,
start a new process. By the time `Session::new` returns, XLA has already read its flags.

Ryft reads `XLA_FLAGS` when it lowers a program for the target. It sorts the flags and filters out settings such as
`--xla_dump_to` that leave generated code unchanged. Both the in-memory and persistent compilation keys use the flags
recorded at that point. Changing a flag such as `--xla_cpu_enable_fast_math` after XLA initializes can therefore cause a
cache miss even while XLA continues to use its initial settings. A hit in a `jit` dispatcher or in the eager dispatch
cache skips lowering and compilation key construction altogether.

[`Session::clear_cache`](../api/ryft_xla/sessions/struct.Session.html#method.clear_cache) clears the session's eager
dispatch cache and in-memory compilation cache. A dispatcher that you keep can still reuse its own specializations.

## Further Examples

- [Eager Execution](eager-execution.md) counts the programs that eager operations compile.
- [Debugging](debugging.md) prints the StableHLO module of a function and reads the optimized program without a dump.
- The XLA documentation on [HLO dumps](https://openxla.org/xla/hlo_dumps) explains the other dump options and the files
  that they write.
