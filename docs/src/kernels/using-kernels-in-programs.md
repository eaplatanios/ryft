# Using Kernels in Programs

A verified kernel definition is not tied to the host interpreter. Called with host arrays, a kernel runs in the
interpreter, as in [The Kernel Language](kernel-language.md). Called inside a traced XLA function, the same call becomes
one instruction of a larger computation. Batching can add an axis to the kernel's grid, and differentiation can derive
new kernels from its body.

This chapter computes the average power of a signal with the `square_samples` kernel and traces the computation for XLA.
It shows how to batch signals, call a kernel that has no inputs and take the gradient of `square_samples`. It assumes
The Kernel Language and [Just-In-Time Compilation](../compilation/just-in-time-compilation.md).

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

The XLA program still needs a kernel compiler. To check the tiles on the host, run the batched definition directly.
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

## Differentiating a Kernel

A gradient of a function that calls a kernel needs no extra code. The average power is the mean of the squares, so its
gradient is $2x / 5$ for each of the five samples $x$. This program takes that gradient:

```rust
{{#include ../../examples/kernels/gradient.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/programs.rs:average_power}}

{{#include ../../examples/kernels/gradient.rs:main}}
```

The output lists the operations of the traced program. Look for the two kernel calls.

```text
{{#include ../../examples/kernels/gradient_output.txt}}
```

The first `kernel_call` is `square_samples`. Ryft derived the second one from its body. It takes the samples and the
weights of the squares, and each grid point stores the gradient of the tile that it squared.

A derived kernel computes the intermediate values that it needs again instead of saving them. This is usually faster
for elementwise functions. After an expensive step such as a matrix product, split the kernel in two. The array between
them is then saved for the backward computation. For a function of a product of $1024 \times 256$ and $256 \times 1024$
matrices with tiles of 64, this reduced the time of the loss and its gradient from 8.4 ms to 3.7 ms through cuTile on a
DGX Spark.

[`differentiate_in_parent_at`](../api/ryft/fn.differentiate_in_parent_at.html) differentiates in the XLA context, which
can call kernels, just as `batch_in_parent` does for batching.

To run the gradient on a GPU, make three changes to the [cuTile program](#compiling-the-call). The binding then also
compiles the derived kernel. The changed program passed its assertion on the DGX Spark described there.

- Import `ryft::differentiate_in_parent_at`.
- Replace the body of the closure with
  `Ok(differentiate_in_parent_at(samples).gradient(|x| average_power(&x))?)`.
- Set `expected` to `Array::vector(vec![-0.8f32, 0.4, 1.2, -1.6, 2.0])?`.

Use [`pullback`](../api/ryft_kernels/compilation/struct.VerifiedKernel.html#method.pullback) to inspect a derived
kernel, run it in isolation or choose its compiler. Its first list selects inputs of the kernel and its second list
selects outputs.

Matrix products of `F32` arrays in ordinary XLA programs may use `TensorFloat-32` on a GPU.
If you compare the gradient of a kernel with such a program, request the `Highest`
[precision](../operations/dot-products-and-einsum.md#varying-the-precision) there.

### Differentiating the Whole Program on the Host

The example above supplies the weight $1/5$ by hand when it runs the pullback. To check the derivative of the mean as
well, trace the whole computation with `TracingContext<ArrayIrValue<Array>, KernelOperation>`. Use
[`ryft::kernels::KernelOperation`](../api/ryft_kernels/operations/enum.KernelOperation.html) without an extension. This
operation family supports both array operations and portable kernel calls. You can disable the default features of
`ryft` for this computation.

1. Use [`TracingContext::trace`](../api/ryft/struct.TracingContext.html#method.trace) with the input type
   `ArrayIrType::Array(signal)`. Inside the closure, apply [`differentiate_at`](../api/ryft/fn.differentiate_at.html)
   to the input tracer and call `gradient` on the function that computes the mean of the squares.
2. In that function, call the square kernel with [`KernelCallContext::call_kernel`][call-kernel] on the tracer's domain.
   Pass the definition and a slice containing the tracer. Project the single output to an array with `into_projected()`
   to take the mean, then lift the scalar back to an array IR value with `from_projected`.
3. Run [`Program::interpret`](../api/ryft/struct.Program.html#method.interpret) with the samples wrapped in
   `ArrayIrValue::Array`. The result should match all five entries of the printed gradient. Replace the mean by a sum
   and the first gradient changes from $-0.8$ to $-4$ because the weight of each square is now 1.

For forward mode, trace the original computation and call `jvp()` on its flat program. Pass the samples followed by
their tangents. One kernel computes both the squares and their tangents. With a direction of all ones, the two means
are $11$ and $2(-2 + 1 + 3 - 4 + 5)/5 = 1.2$.

During linearization Ryft separates the primal call from the computation that needs a tangent. When all the inputs of
a local kernel are known, partial evaluation can run it immediately on the host or record it in an outer trace. This
also lets a [custom forward rule](../differentiation/custom-derivatives.md#calling-kernels-from-a-rule) save the output
for its backward rule. Specializing a program in an eager context keeps the call in the residual program.

[call-kernel]: ../api/ryft_kernels/authoring/trait.KernelCallContext.html#tymethod.call_kernel

### Reusing Forward Outputs

A pullback normally recomputes the values it needs. If the forward kernel stores some of them, use
[`pullback_with_saved_outputs`](../api/ryft_kernels/compilation/struct.VerifiedKernel.html#method.pullback_with_saved_outputs).
The third list selects the outputs to reuse. For example, an attention kernel can return its result followed by the row
maxima, the sums of the weights and the weighted sums before division.

```text
forward(inputs)                         ──▶ (result, maxima, sums, weighted)
pullback_with_saved_outputs(&[0, 1, 2], &[0], &[1, 2, 3])
    (inputs, maxima, sums, weighted, dy) ──▶ (dq, dk, dv)
```

Supply the selected arrays from the same forward call in selection order. Each must have in-bounds windows that
different grid points write independently. Saving a value preserves its contribution to the derivative. The second list
still determines which outputs receive cotangents.

Here the backward kernel can visit the keys once. It needs the numerator and denominator to differentiate the division,
so saving just the rounded result will not remove the sum over the keys. Keeping the `F32` numerator also costs one
extra array of the result's shape. Compare the cost of writing and reading these arrays with the work they replace,
including the forward call in the comparison.

### Inlining a Tile Pullback

If your backward kernel already visits the tiles, let it choose when to add each contribution. Write the computation for
one tile as a pure portable kernel. Suppose `weighted` takes $x$ and $y$ and returns $w = \exp(x)$ and $p = wy$. In a
Rust helper inside the backward trace, call `weighted::inline_pullback_for_accumulation` with four lists. The generated
function infers the definition from the input tiles. If you already have the definition, call
[`KernelDefinition::inline_pullback_for_accumulation`][inline-pullback] directly.

| Argument | Example | Meaning |
| --- | --- | --- |
| Primal tiles | `&[&x, &y]` | Supply all projected inputs in declaration order. |
| Input indices | `[1, 0]` | Return the cotangent of $y$ first, then that of $x$. |
| Seeds | `&[(1, &dp), (0, &dw)]` | Pair each selected output with its cotangent. |
| Saved outputs | `&[(0, &w)]` | Reuse $w$ from the same forward evaluation. |

The results are $\bar y = w\bar p$ and $\bar x = w(\bar w + y\bar p)$. Here output 0 has both a seed and a saved value.
Remove `(0, &dw)` to give $w$ a direct weight of zero. Its contribution through $p$ remains, and saving $w$ still avoids
recomputing the exponential.

Use at least one input, separate outputs and whole tiles with static shapes and in-bounds windows. Leave the grid,
output tiling, prefetching and mutable state to the enclosing kernel. Select each index at most once per list. Integer
and Boolean inputs can control the computation, but you cannot request their cotangents.

For `BF16` and `F16` inputs the helper returns `F32` cotangents so you can sum contributions before rounding. In the
[FlashAttention-4 tour](cuda.md#comparing-two-schedules-for-attention), follow `tile_gradients` as it passes the
cotangent of the probabilities from one pullback to the next and reuses the unrounded probabilities.

[inline-pullback]: ../api/ryft_kernels/calls/struct.KernelDefinition.html#method.inline_pullback_for_accumulation

### Inputs That Several Grid Points Read

Grid points can read the same element of an input in parallel, but they cannot all write its gradient. In an outer
product $y_{ij} = x_i w_j$, every grid point $(i, j)$ of a row reads the same $x_i$ and contributes to its gradient.

```rust
{{#include ../../examples/kernels/shared_input.rs:imports}}

{{#include ../../examples/kernels/shared_input.rs:kernel}}

{{#include ../../examples/kernels/shared_input.rs:main}}
```

Compare the shapes that the derived kernel stores with those of `x` and `w`, which have two and three elements.

```text
{{#include ../../examples/kernels/shared_input_output.txt}}
```

The `[3, 2]` array has a separate gradient of `x` for each $j$, so no two grid points write the same element. Ryft then
adds up its rows. For the first element of `x`, the sum is $3 \cdot 1 + 5 \cdot 10 + 7 \cdot 100 = 753$.

The separate gradients of one input window can take at most as much memory as all arrays that the backward computation
takes and returns. If they need more, then Ryft runs the largest shared grid axis in order and adds to a single
gradient, which can take several kernels. This is only possible if all grid points along that axis read the same window.
Overlapping windows, as in a stencil, therefore usually fail with an error that names the input. Load each neighbor as a
tile of its own instead (e.g., `tiles.load([i])` and `tiles.load([i + 1])`).

For a deep matrix product, accumulate over a [sequential grid axis](../api/ryft_kernels/index.html#declaring-a-grid),
whose steps run in order, instead of a loop with `#[unroll]`. For two $1024 \times 1024$ matrices and tiles of 64 on a
DGX Spark, the backward computation through Triton took 0.65 ms with a sequential axis and about 30 ms with an unrolled
loop. Through cuTile, both took about 10 ms. For second derivatives, the work of an unrolled loop grows with the square
of the number of tiles.

### Choosing a Compiler for a Derivative

Derived kernels use the default compiler of the binding, even if you
[assigned another one](#choosing-a-compiler-for-one-kernel) to the original kernel. To choose a compiler for them,
derive the same kernels and assign it to each. In this function, `square` is the definition of `square_samples` and
`compiler` is a binding such as `mosaic` above.

```rust
{{#include ../../examples/kernels/compilers.rs:derivative}}
```

Select exactly the inputs that you differentiate and the outputs that the result depends on. With another selection,
the calls in the gradient use the default compiler without an error.

### What Ryft Can Differentiate

Ryft derives kernels only from bodies that it can read. The table lists what a kernel does with a differentiated input
or an output, and whether each transform supports it. `linearize` is the reusable form of `jvp`, and reverse mode covers
`vjp` and `gradient`. Unsupported kernels fail while Ryft stages the derivative, before anything is compiled.

| Kernel | `jvp` | `linearize` | Reverse mode | What to do instead |
|---|---|---|---|---|
| Tile loads, masked loads and stores, conditions, lookups such as `table.dynamic_index(0, row).load()`, and sums along a sequential axis such as a tiled matrix product | Yes | Yes | Yes | |
| Other updates along a sequential axis, such as a maximum, `log_add_exp` or a partial sum that is also stored | Yes | No | No | Attach a rule |
| Loops that compute with the input | Yes | Yes | [Additive loops](../operations/control-flow.md#reverse-mode-in-a-traced-loop) | Use a `for` loop with `#[unroll]` |
| Loops that select rows with `dynamic_index` | Yes | Yes | No | Use a `for` loop with `#[unroll]` |
| Loops that load tiles of the input directly, including `#[pipeline(stages = N)]` | Yes | Yes | Additive loops | Move the load out of nested loops and conditions |
| Tile loads of the input in a condition | Yes | No | No | Load the tile before the condition |
| Lookups through padded tiles, such as `tiles.load([row, 0])` with an unsigned index | Yes | Yes | Yes | |
| Dynamic grids and prefetched scalars | No | No | No | [Specialize them](#batching-a-kernel-call) for each call |
| `inout` arrays, scratch memory, tile `for` loops with `#[pipeline(N)]`, asynchronous copies, atomic updates, peer calls and operations of one compiler | No | No | No | Attach a rule |

[Derivative Rules and Pure Fallbacks](#derivative-rules-and-pure-fallbacks) shows how to attach a rule. Use `#[unroll]`
without a number, because `#[unroll(2)]` keeps a loop. In an unrolled loop, select row `k` with `x.index(0, k).load()`
instead of `dynamic_index`.

A derivative can be differentiated again under the same rules, with some limits after reverse mode. The backward
computation of a `dynamic_index` lookup only supports `jvp`. A backward kernel with a read-write parameter has no
further derivative. This includes the atomic updates for a padded tile selected from a table. For a higher-order
derivative, apply `jvp` first and reverse mode to its result.

"Yes" means that Ryft derives a kernel and that the host interpreter runs it. A kernel compiler can still reject a
derived kernel, even if it accepts the original one, and its error names the operation. For example, cuTile, Triton and
Mosaic GPU reject the backward computation of a lookup inside a condition, so load the row before the condition. The
derived kernels have only run on one GPU, an NVIDIA GB10, through these three compilers. Other GPUs are untested.

A fused `jvp` loads each tangent at the same position as its primal, even when a loop reads the position from a
table. For example, `x.tiles([2]).pad(1.5)` loads `1.5` beyond the last element of `x` and zero for the corresponding
tangent. The loop keeps its iteration bound and pipeline hint. Its condition can read references but cannot write to
them.

A separate pushforward can also use a table. Load tiles directly in the kernel body or in a single loop, use one
tile shape and boundary policy per input and keep the padding constant across iterations. The padding must have a zero
tangent. For example, an unsigned table can select different padded tiles on each iteration when its indices need no
runtime checks. A signed table that requires a check would risk running it twice, so Ryft rejects that loop.

When a loop adds to a running sum, the backward kernel can visit the tiles in the same order. Inside or outside a
loop, each table lookup adds its contribution to the corresponding input tile with an atomic `F32` addition.
Overlapping tiles can receive their contributions in different orders, so the last bits can vary. For `BF16` and `F16`
inputs Ryft accumulates in `F32` before converting the result back. A second derivative through the atomic writes is
unsupported.

For a normalized weighted sum, a separate loop can compute a maximum to subtract from every score before taking
the exponential. If the normalization cancels this shift, use `maximum.stop_gradient()` to keep the maximum out of
the derivative. The sum then has an additive update even though the maximum does not. If you round the weights to
`BF16` before multiplying by the values, changing the shift can change which way the weights round. Check both
outputs and gradients against a reference that rounds at the same steps.

For `BF16` inputs with default precision, `left.dot::<f32>(right, cotangent = bf16)` lets the pullback use `BF16`
matrix instructions. For `Y = A · B`, it rounds the incoming `dY` to `BF16` before computing `dY · Bᵀ` and `Aᵀ · dY`.
Both products still accumulate in `F32`. The forward computation and its forward derivative are unchanged.
Choose this separately for each product. For example, in attention you can round the cotangent of the weighted
sum while keeping the score cotangent in `F32`. Leave out `cotangent` when small differences between terms matter.

- **Outputs in Conditions.** For `linearize` and reverse mode, compute the value before storing it once. A masked
  load of an output in a condition prevents these transforms.
- **Padding:** If the derivative at the padding value is infinite, as for a square root at 0, then it can turn the
  derivatives of valid elements in the same tile into NaN. Choose a padding value with a finite derivative. A value
  other than zero works for a loop as described above. For tiles selected by the grid alone, `linearize` and
  reverse mode require a single window per input when the padding is nonzero.
- **Checked Indices:** Ryft checks a tile index while the kernel runs if it cannot prove it valid, such as an index from
  a signed array. A fused `jvp` requires the checks to be proved unnecessary. Otherwise Ryft tries a separate
  pushforward, which preserves the checks when supported. cuTile rejects them even in the original kernel. Its option
  [`with_clamped_indices`](../api/ryft_cuda/kernels/cutile/struct.Options.html#method.with_clamped_indices) limits such
  an index to the valid range instead.
- **Cumulative Operations:** Of the native compilers, only cuTile accepts the cumulative operations that a Rust helper
  can apply, except for log-sum-exp. It compiles the derivatives of the sum, but not those of the product, maximum and
  minimum. For these, provide a pure fallback.
- **Rematerialization:** A kernel call inside [`rematerialize`](../differentiation/rematerialization.md) supports `jvp`
  and reverse mode, but not `linearize`. If the call is in a `scan`, reverse mode only works if you rematerialize the
  body of the `scan` instead of the whole loop.
- **Large Grids:** If Ryft must check every grid point to verify a mapping, it cannot differentiate a kernel with more
  than 10,000 grid points. Try a [mapping with provable bounds](kernel-language.md#sharing-a-read-only-tile) or attach
  a rule.
- **Layouts:** Create tangents without an explicit layout, because `jvp` and `linearize` reject one.

## Derivative Rules and Pure Fallbacks

You can replace the derived kernels with a derivative of your own. The table above says where this is necessary. It is
also the better choice if you know a formula that is faster or more accurate than the derivative of the body, or if you
have already tuned a kernel for the backward computation.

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
