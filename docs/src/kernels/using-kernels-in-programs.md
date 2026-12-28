# Using Kernels in Programs

A verified kernel definition is not tied to the host interpreter. Called with host arrays, a kernel runs in the
interpreter, as in [The Kernel Language](kernel-language.md). Called inside a traced XLA function, the same call becomes
one instruction of a larger computation. Batching can add an axis to the kernel's grid. Forward mode can compute the
value and its tangent in the same kernel.

This chapter computes the average power of a signal with the `square_samples` kernel and traces the computation for XLA.
It shows how to batch signals, call a kernel that has no inputs and differentiate `square_samples`. It assumes The
Kernel Language and [Just-In-Time Compilation](../compilation/just-in-time-compilation.md).

Every program except one runs on a host with XLA's CPU plugin. XLA runs a kernel only after a _kernel compiler_ turns it
into device code, and no kernel compiler targets the CPU. On the host, the interpreter computes every kernel result, and
the programs show where XLA stops. The programs that run on the host use this dependency entry:

```toml
{{#include ../../generated/kernels-programs.toml}}
```

## Example

The average power of a signal is the mean of its squared samples. For the five samples of The Kernel Language, the
squares are 4, 1, 9, 16 and 25, so the average power is $55 / 5 = 11$. The two bounds of `average_power` describe the
two steps. [`KernelCall`](../api/ryft_kernels/authoring/trait.KernelCall.html) lets the function call `square_samples`,
and [`Reduce`](../api/ryft/trait.Reduce.html) lets it take the mean. Host arrays and XLA array tracers support both.

```rust
{{#include ../../examples/kernels/programs.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/programs.rs:average_power}}

{{#include ../../examples/kernels/programs.rs:main}}
```

Look for `host = [11.0]`, then follow the output `%1` of `kernel_call` to the `reduce` near the end of the trace. The
last line explains why XLA cannot compile the function with these options.

```text
{{#include ../../examples/kernels/programs_output.txt}}
```

## How a Kernel Call Becomes Part of a Program

### One Instruction With the Body Attached

[`trace_with_context`](../api/ryft_xla/tracing/fn.trace_with_context.html) calls `average_power` once with a _tracer_,
a placeholder that records each operation instead of computing it. The record is a _program_. In this chapter a
program is a traced function, not one run of the kernel body at a grid point. `trace_with_context` also passes the
function a context, which this program ignores and which [Kernels Without Inputs](#kernels-without-inputs) needs.

When `square_samples` receives a tracer instead of a host array, it builds and verifies the definition and records a
single `kernel_call` instruction. The instruction carries the whole definition. It has the grid, parameters and block
mappings of the definition that The Kernel Language printed, and the body follows as an attached region. The `reduce`
instruction after the call is an ordinary XLA operation. It reads the output of the call, `%1`, like any other array.

### Compiling the Call

The last line of the output comes from compiling the same function with
[`jit`](../api/ryft_xla/compilation/functions/fn.jit.html). XLA lowers `reduce` itself, but a `kernel_call` needs a
[`KernelCompilerBinding`](../api/ryft_xla/kernels/staging/struct.KernelCompilerBinding.html) in the compilation options.
The binding names the kernel compiler, its target and options, a schedule, and the custom call adapter that packages
the compiled kernel for XLA's runtime. Without a binding, compilation fails, and Ryft does not substitute the
interpreter or an ordinary program for the kernel.

On a GPU, the same `jit` call runs the kernel once the options carry a binding. The following program compiles with
cuTile for an NVIDIA GPU and compares the result with the interpreter. It needs Linux with an NVIDIA GPU that cuTile
supports, the CUDA 13 PJRT plugin, and `tileiras` from CUDA 13.3 or newer with its matching `ptxas` and `libnvvm`,
located through `RYFT_CUTILE_TILEIRAS`. It uses a different dependency entry, which adds the `cuda-13` feature for the
plugin. On a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, with `tileiras` 13.3, the program
passed its assertion and printed `cuTile = [11.0]`, and the program that XLA ran contained the cuTile kernel as a custom
call:

```toml
{{#include ../../generated/kernels-programs-cutile.toml}}
```

```rust
{{#include ../../examples/kernels/cutile.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/programs.rs:average_power}}

{{#include ../../examples/kernels/cutile.rs:main}}
```

`average_power` has no fallback, and the CPU run shows that without a binding the call does not compile. A result that
matches the interpreter on the GPU therefore comes from the compiled kernel. Other compilers keep the same structure
and change the compiler, target, options and adapter types. Triton uses `ryft::triton::kernels` with
`ryft::triton::xla::TritonCustomCallAdapter`, and Mosaic GPU uses `ryft::mosaic::kernels::gpu` with
`ryft::mosaic::xla::MosaicGpuCustomCallAdapter`. The [CUDA](cuda.md), [Triton](triton.md) and
[Mosaic GPU](mosaic-gpu.md) chapters cover what each compiler admits and which environment it needs.

### Choosing a Compiler for One Kernel

Suppose a program uses cuTile for most calls, has a PTX implementation of a copy and
uses Mosaic GPU for `square_samples`. Add the `mosaic` feature to the cuTile dependency above.
Use [`with_kernel`](../api/ryft_xla/kernels/staging/struct.KernelCompilerBinding.html#method.with_kernel)
to assign each exception to the default binding. The following function takes the copy definition and a trusted
[`PtxKernel`](../api/ryft_cuda/kernels/cutile/ptx/struct.PtxKernel.html) already bound to it. For `square`, pass
`&square_samples::definition(&samples.r#type())?` with [`Typed`](../api/ryft/trait.Typed.html) in scope.

```rust
{{#include ../../examples/kernels/compilers.rs:compilers}}
```

Pass the result to `with_kernel_compiler_binding` as above. Only the copy uses
[`Options::with_ptx`](../api/ryft_cuda/kernels/cutile/struct.Options.html#method.with_ptx). It shares the default
cuTile binding's private runtime. The CUDA PJRT plugin launches the Mosaic GPU call. Neither needs a provider installed
by hand.

Assignments match the definition's semantic key. For example, changing the length of `samples` changes the definition
of `square_samples`, so assign the new definition too if it should use Mosaic GPU. A later assignment for the same key
replaces the earlier one. Assigning a definition without an exact key fails. If the selected compiler rejects a call,
Ryft reports its error without trying another compiler.

### Reusing Compiled Kernels

If a program calls `square_samples` on two signals with the same array type, Ryft compiles the kernel once. Both calls
run, each with its own inputs, placement and source locations. During one compilation Ryft shares code across calls with
the same [semantic key](../api/ryft_kernels/calls/struct.KernelDefinition.html#method.semantic_key). The key covers the
kernel body, grid and parameter mappings.

When a kernel has no exact key, Ryft skips reuse in memory and on disk. It submits each call separately to the compiler.
cuTile, Triton and Mosaic GPU require an exact key and reject such kernels.

A session with a [disk cache](../compilation/compilation-cache.md) can reuse compiled kernels across
programs and processes. The adapter must be able to validate the cached code, and the binding must provide a
[private runtime](../api/ryft_xla/kernels/staging/struct.KernelCompilerBinding.html#method.runtime). The cuTile
binding above provides one. Wrapping the compiler in another type can leave the binding without a private runtime,
even if you install the same runtime in the session. In that case Ryft still shares code within each compilation.

### Batching a Kernel Call

Use the [host dependency entry](#using-kernels-in-programs) again if you tried cuTile. Keep the kernel and
`average_power`, and trace the function for a batch of two signals.

```rust
{{#include ../../examples/kernels/batching.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/programs.rs:average_power}}

{{#include ../../examples/kernels/batching.rs:main}}
```

Compare the `grid` near the top with the preceding trace. The extra axis selects the signal. At the bottom, `reduce` now
removes axis 1, so the program returns two means. The last line shows the two rows of squares before that reduction.

```text
{{#include ../../examples/kernels/batching_output.txt}}
```

[`batch_in_parent`](../api/ryft/fn.batch_in_parent.html) batches the function in the XLA context that the array tracer
belongs to, and that context can batch a kernel call. With [`batch`](../api/ryft/fn.batch.html), the closure would
receive batching tracers of the array view, which do not implement `KernelCall`. That version does not compile, and the
compiler reports that the trait bound `KernelCall` is not satisfied.

Batching rewrites this call to use a second parallel grid axis with one point per signal,
`grid=[3:parallel, 2:parallel]`. The new grid coordinate `batch` selects the row in both block mappings. Each block
holds one row, `[1, 5]` for the samples and `[1, 2]` for the squares, and the body reads and writes row 0 of its block.
The `reduce` that follows now averages over axis 1, which leaves one average power per signal.

The host cannot run the batched program, but it can run the batched definition.
[`KernelDefinition::batched`](../api/ryft_kernels/calls/struct.KernelDefinition.html#method.batched) applies the same
rewrite to the definition. The first argument is the number of batch items, and the slice gives the position of the
batch axis for each parameter, the output included. The batched definition is verified again, with a budget of six
grid points for the $3 \times 2$ grid. Interpreting it gives both rows of squares, and the loop checks each row against
an ordinary call of `square_samples`.

The signals share the same grid bounds. A kernel can also share a scalar prefetch input across the batch. If each signal
supplies its own prefetched scalar, batching stages a `scan` that calls the original kernel once per signal and stacks
the results along a leading axis. For example, each signal can select a different starting offset for its first tile.
To vary the number of tiles too, use a bounded dimension as the extent and bind it to a prefetched scalar. For example,
`GridAxis::parallel(count).with_prefetch(0)` takes its extent from the first prefetched scalar. A zero extent skips the
body. An `inout` array retains its original values outside the updated prefix. Every element of a fresh output must
still be initialized.

Native compilation needs static grid bounds and known prefetch values. When these vary, specialize each call on the host
with [`specialize_grid`](../api/ryft_kernels/calls/struct.KernelDefinition.html#method.specialize_grid) and
[`specialize_prefetch`](../api/ryft_kernels/calls/struct.KernelDefinition.html#method.specialize_prefetch) before
staging it.

### Kernels Without Inputs

A kernel can produce its outputs from constants alone. This one writes five equal weights that sum to one.

```rust
{{#include ../../examples/kernels/no_inputs.rs:imports}}

{{#include ../../examples/kernels/no_inputs.rs:kernel}}

{{#include ../../examples/kernels/no_inputs.rs:main}}
```

Compare the host result with the error from tracing the same call. The trace below the error shows how an explicit
context lets Ryft record the call even when the kernel has no inputs.

```text
{{#include ../../examples/kernels/no_inputs_output.txt}}
```

On the host, the generated function takes no arguments. No input fixes the array type, so the call names it with
`::<Array>`. In a trace, the generated function finds the trace through its inputs, so without inputs it cannot know
where to record the call. The second line of the output is that error. The context that `trace_with_context` passes to
the closure removes the ambiguity.
[`call_projected_kernel`](../api/ryft_kernels/authoring/trait.KernelCallContext.html#method.call_projected_kernel)
records the call in that context and returns the outputs as array tracers. The recorded program has no inputs, and its
`kernel_call` has an empty grid and a single write-only parameter.
[Creating Arrays Without Inputs](../concepts/backends-and-contexts.md#creating-arrays-without-inputs) in Backends and
Contexts describes the same situation for ordinary operations.

## Derivative Rules and Pure Fallbacks

For a sample $x$ and an input direction $dx$, forward mode computes the square $x^2$ and its tangent $2x\,dx$ in one
pass over the tiles. The following program checks the resulting kernel against a _pure fallback_, an ordinary program
that computes the same squares. It then supplies a rule that calls the original kernel for the squares and computes the
tangent separately. Both alternatives use
[`KernelStagingContext`](../api/ryft_xla/kernels/staging/trait.KernelStagingContext.html) to attach the derivative to
the call.

```rust
{{#include ../../examples/kernels/fallback.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/fallback.rs:main}}
```

For the first sample, $x = -2$ and $dx = 1$, so the first square is 4 and the first tangent is $-4$.

```text
{{#include ../../examples/kernels/fallback_output.txt}}
```

The first trace contains one `kernel_call` even after differentiation. To inspect or run that kernel directly, use
[`VerifiedKernel::jvp`](../api/ryft_kernels/compilation/struct.VerifiedKernel.html#method.jvp). The selection `&[0]`
asks for the derivative with respect to the first input. The new definition accepts the samples followed by their
tangents. Each of the three grid points writes a tile of squares and a tile of tangents. Both stores skip the sixth
position, which lies outside the five-element signal.

Automatic forward mode requires separate inputs and outputs, effects confined to local array state and a forward rule
for each operation in the body. Specialize scalar prefetch values first. A tiled body can use masks and non-atomic loads
and stores. Structured control flow requires a body expressed entirely in array IR. For a kernel that updates an input
in place, supply an explicit derivative. Peer calls, linearization and reverse mode also require explicit rules.

[`trace_projected`](../api/ryft/struct.TracingContext.html#method.trace_projected) traces the fallback
$x \mapsto x \cdot x$ for the type of `samples`, and
[`stage_kernel_with_fallback`](../api/ryft_xla/kernels/staging/trait.KernelStagingContext.html#method.stage_kernel_with_fallback)
attaches it to the call. Ordinary execution of the staged call still runs the kernel. Its forward mode derivative,
printed after the two arrays, contains no `kernel_call`. Both the value `%2` and the tangent `%5` come from the
fallback. The two products `%3` and `%4` each contribute $x\,dx$ to the tangent. XLA can run those ordinary array
operations on the CPU without a kernel compiler.

Try changing `tile * tile` to `tile + tile` in `square_samples`. The first printed value becomes $-4$ and its tangent
becomes 2. The fallback still computes 4 and $-4$, so the comparison fails. Restore `tile * tile` to reach the explicit
rule.

This comparison checks that the fallback agrees with the interpreted kernel on these inputs. To catch a compiler that
generates incorrect device code, also run the kernel on the GPU. The cuTile program above compares the average power.
The [standalone CUDA program](cuda.md#loading-and-running-a-precompiled-kernel) compares all five squares.

[`stage_kernel_with_jvp`](../api/ryft_xla/kernels/staging/trait.KernelStagingContext.html#method.stage_kernel_with_jvp)
attaches a rule instead. [`trace_projected_jvp`](../api/ryft/struct.TracingContext.html#method.trace_projected_jvp)
traces a function of `x` and `dx` that returns the value and the tangent. This rule computes the value with
`square_samples`, so the derivative calls the kernel. Running it on the CPU fails with the same missing binding as
compiling `average_power`. With a binding on a GPU, the value would come from the kernel and the tangent from the
ordinary operations of the rule. That GPU run was not checked here.

The fallback must be free of references and observable effects, and the kernel must have no effects beyond its own
outputs, because ordinary execution keeps the kernel and differentiation uses the fallback. For reverse mode rules, use
[`stage_kernel_with_vjp`](../api/ryft_xla/kernels/staging/trait.KernelStagingContext.html#method.stage_kernel_with_vjp)
with a forward and a backward program, which you can trace with
[`trace_projected_vjp`](../api/ryft/struct.TracingContext.html#method.trace_projected_vjp).
[`stage_kernel_with_rules`](../api/ryft_xla/kernels/staging/trait.KernelStagingContext.html#method.stage_kernel_with_rules)
attaches a registered set of custom rules. [Custom Derivatives](../differentiation/custom-derivatives.md) explains
custom rules for ordinary functions.

## Further Examples

- The [rules example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/rules.rs) wraps a
  kernel call in a composite with a forward mode rule, which needs no explicit context.
- The [selection example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/selection.rs)
  compares two kernels with an ordinary XLA addition on the CPU, where neither kernel has a compiler and the addition
  wins.
- The [paged decode example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/paged_decode/main.rs)
  computes attention over a paged key and value cache with two kernels and checks the result in the host interpreter.
- [Tuning and Ahead-of-Time Bundles](tuning-and-ahead-of-time-bundles.md) chooses a schedule for a kernel and saves the
  compiled kernel for later runs.
