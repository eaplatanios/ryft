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

The program uses the `energy` function of the [Introduction](../index.md) and needs `ryft` with its `xla` feature:

```toml
{{#include ../../generated/flags-dumps.toml}}
```

```rust
{{#include ../../examples/flags/dumps.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/flags/dumps.rs:main}}
```

On the CPU platform, it prints:

```text
{{#include ../../examples/flags/dumps_output.txt}}
```

XLA also writes two lines of its own log to standard error, which announce that dumping is enabled.

## How the Three Levels Work

### The Process: `XLA_FLAGS`

XLA reads `XLA_FLAGS` from the environment of the process itself, once, when it initializes. Set it before the first
session exists. The program sets it at the start of `main`, which needs `unsafe` because another thread could read the
environment at the same time. From a shell, set it for one run instead:

```sh
XLA_FLAGS="--xla_dump_to=/tmp/xla-dumps" cargo run
```

To check the timing, we moved the `set_var` call below `Session::new()` and ran the program again. XLA never created the
`process` directory, so reading it failed with `No such file or directory`. By the time `Session::new` returns, XLA has
already read its flags.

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

The override is part of the key under which the session caches the compiled program. The first overridden dispatcher
therefore missed the program that the plain dispatcher had compiled, and the session compiled `energy` a second time.
The second overridden dispatcher had empty caches of its own, but it asked for the same key, so the compilation cache of
the session returned the program without compiling it. That is the first output line: two compilations and one memory
hit.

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

Ryft reads `XLA_FLAGS` again for every compilation and records it in the compilation key, which keeps programs compiled
under different flags apart. XLA does not read the variable again, so a change after initialization costs compilations
without changing the flags that the compiler uses.

We checked this with a variation of the program that sets `XLA_FLAGS` to `--xla_cpu_enable_fast_math=false` right after
the first call of the plain dispatcher. Calling that dispatcher again compiled nothing, because the dispatcher reused
its own program. A new dispatcher with the same options compiled `energy` again, because the key had changed, and XLA
still wrote that module to the `process` directory, because it still used the flags it read at initialization. The eager
dispatch cache of a session does not read the variable at all on a hit, and
[`Session::clear_cache`](../api/ryft_xla/sessions/struct.Session.html#method.clear_cache) empties it along with the
compilation cache.

To change a compiler option while the process runs, use an override in the options of a session or function. To change
`XLA_FLAGS`, start a new process.

## Further Examples

- [Eager Execution](eager-execution.md) counts the programs that eager operations compile.
- [Debugging](debugging.md) prints the StableHLO module of a function and reads the optimized program without a dump.
- The XLA documentation on [HLO dumps](https://openxla.org/xla/hlo_dumps) explains the other dump options and the files
  that they write.
