# Dynamic Shapes and Padding

By default a `jit` dispatcher specializes a function for the exact shapes of its inputs, as [One Version per
Specialization](just-in-time-compilation.md#one-version-per-specialization) shows. For signals, sentences and other
sequences of variable length, each new length causes a dispatch miss. Preparing all those specializations can cost more
time than running them.

This chapter computes the mean power of signals with six different lengths in three ways. The first compiles one
version per length. The other two pad each signal to the bound of a _bucket_, a range of lengths that shares one
version, and mask the padding so that the results do not change. You will compare the results and the number of
misses, and then declare a bounded dimension that serves every length up to its bound with a single compilation. The
chapter assumes that you have read [Just-In-Time Compilation](just-in-time-compilation.md) and applies to the XLA
backend only.

## Example

The only dependency is `ryft` with its `xla` feature:

```toml
{{#include ../../generated/dynamic-shapes-padding.toml}}
```

```rust
{{#include ../../examples/dynamic_shapes/padding.rs:imports}}

{{#include ../../examples/dynamic_shapes/padding.rs:power}}

{{#include ../../examples/dynamic_shapes/padding.rs:masked_power}}

{{#include ../../examples/dynamic_shapes/padding.rs:main}}
```

`cargo run` prints the mean power of each signal, computed by each dispatcher, and how often each dispatcher missed:

```text
{{#include ../../examples/dynamic_shapes/padding_output.txt}}
```

## How Padding Works

### One Version per Extent

The mean power of a signal $x$ with $n$ samples is its energy divided by its length,

$$ P(x) = \frac{1}{n} \sum_{i=1}^{n} x_i^2 . $$

For the first signal, $(-2, 0, 3)$, that is $13 / 3 \approx 4.3333$. The `exact` dispatcher compiles `power` for the
type of each input, and the type of a vector records its _extent_, the number of elements along its only dimension.
Six signals with six extents cause six misses and no hits.

### Padding and Masking by Hand

The `padded` dispatcher only ever sees extents 4 and 8. The program rounds each length up to the next power of two
with `ExtentBucketing::PowerOfTwo.bound(length)`, which is the `bound` column of the output, and appends zeros up to
that bound. Lengths 3 and 4 share the bound 4, and lengths 5 to 8 share the bound 8, so the dispatcher misses twice and
hits four times.

Zeros do not change the energy, but they do change the length. The mask $m$ holds a one for every original sample and a
zero for every padding position, so `masked_power` computes

$$ P(x) = \frac{\sum_i m_i x_i^2}{\sum_i m_i} , $$

which equals the unpadded result for a non-empty signal. To see why the mask matters, change the `padded` closure to
`|(), (samples, _mask)| Ok(power(samples)?)` and remove the assertion on `padded_power`. The first signal then reports
`3.2500`, which is $13 / 4$, and the signal of length 7 reports `8.7500` instead of `10.0000`. Only the signals whose
length is already a power of two keep their results. Restore the closure and the assertion before continuing.

### Bucketing Input Extents

The `bucketed` dispatcher receives the unpadded signal and a mask of ones, and Ryft does the padding. Its
[`InputExtentBucketing`](../api/ryft_xla/compilation/options/struct.InputExtentBucketing.html) selects the axes to
bucket. Each axis is a pair of the index of a flat input and the position of the axis in its shape, so `(0, 0)` is the
only axis of the samples and `(1, 0)` the only axis of the mask. One call of
[`with_axes`](../api/ryft_xla/compilation/options/struct.InputExtentBucketing.html#method.with_axes) groups the axes
into one dimension. Its axes must have the same extent at every call, and they share one _dimension variable_, a named
extent that is known only when the program runs. Every axis that the policy does not select keeps its exact extent.

[`ExtentBucketing`](../api/ryft_xla/compilation/options/enum.ExtentBucketing.html) chooses the bound of each bucket.
`PowerOfTwo` keeps the bound below twice the extent for non-empty inputs. `MultipleOf(n)` rounds up to a multiple of
`n`, a `NonZeroUsize`. Use `Boundaries` to supply a list of bounds. An extent above every boundary has no bucket,
so a call with it fails.

On a miss, the dispatcher stages the selected axes as one dynamic dimension whose bound is the largest extent of the
bucket, and compiles that version once. On every call, the session pads each input below its bound with zeros and
passes the runtime extent to the executable as a separate scalar. The function sees a dimension whose extent is the
runtime extent, so the mask of ones still sums to the length of the signal, and the results match the other two
columns. Bucketing therefore misses as often as manual padding, but the caller no longer pads anything.

### Where the Padding Happens

Only the signals of lengths 3, 5, 6 and 7 need padding. The signals of lengths 4 and 8 already fill their buckets. Each
signal and its mask take at most 32 bytes apiece at the bound, below the default limit of 1 MiB per input for padding on
the host. If the session can read an input back as one host array and the plugin supports background uploads, Ryft reads
it back, pads it and uploads it again in the background. This path compiles nothing.

Larger inputs and inputs that cannot use this path are padded on the device. The session caches a padding program for
each combination of input type and padding amounts. Those compilations do not count as misses of `bucketed`. The session
builder's
[`host_padding_byte_limit`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.host_padding_byte_limit) lets you
adjust the limit. Lower it to avoid repeated transfers for shapes that recur. Raise it to avoid compiling padding
programs for shapes that rarely recur.

### Compiling Buckets for Static Shapes

A dynamic dimension limits a function to one device and cannot reach a portable kernel. Call
[`with_static_shapes`](../api/ryft_xla/compilation/options/struct.InputExtentBucketing.html#method.with_static_shapes)
on the policy to compile each bucket for the extents at its bounds instead. Ryft still pads the inputs, and calls in one
bucket still share a version.

The function then sees the bound in place of the runtime extent, as the `padded` dispatcher does. Outputs have the
shapes that follow from the bound, and nothing distinguishes padding from data. In the example, the mask of ones is
padded with zeros together with the signal, so its sum is still the length of the signal and `masked_power` returns the
same results. A function that creates its own mask from the shape of its input would count the padding as data.

Padding follows the last element of the global array. If the bucketed axis is itself split over devices, elements move
between them, and every bound must be a multiple of the number of parts. For data that belongs to one device each, use
one axis for the devices and bucket another axis.

## Declaring a Bounded Dimension

Bucketing creates dimension variables for you. You can also declare one yourself. This program uses a variable named
`length` to compile a single version of `energy` for signals of lengths 1 through 8. It tries four lengths, including
one outside the bounds.

```toml
{{#include ../../generated/dynamic-shapes-bounded.toml}}
```

```rust
{{#include ../../examples/dynamic_shapes/bounded.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/dynamic_shapes/bounded.rs:main}}
```

Compare the energies for lengths 3, 5 and 8 with the error for length 9.

```text
{{#include ../../examples/dynamic_shapes/bounded_output.txt}}
```

[`DimensionBounds::new(1, Some(9))`](../api/ryft/struct.DimensionBounds.html) admits the extents 1 to 8, because the
upper bound is exclusive. [`DimensionVariable`](../api/ryft/struct.DimensionVariable.html) names the dimension, and the
type `f32[length]` uses it in place of a fixed extent. The rendered type shows the name of the variable and not its
bounds. [`CompiledFunction::compile`](../api/ryft_xla/compilation/functions/struct.CompiledFunction.html#method.compile)
compiles the function for that type immediately, without waiting for a call, as
[Compiling Ahead of Time](staging-and-ahead-of-time-compilation.md#compiling-ahead-of-time) describes. The first two
arguments of its closure describe captured arrays, and this function captures none. The session holds one compiled
program after all four calls. The signals of lengths 3 and 5 are padded to 8 when they run, as bucketed inputs are,
and the energy covers only their own samples. The sum needs no mask, because zeros do not change it.

The signal of length 9 is outside the bounds, so `execute` rejects it with the error on the line for length 9.
Declare a larger bound when longer signals can occur. A larger bound costs more padding, because every shorter signal
is padded to it on every call.

## Limits

Unless a policy selects static shapes, a bucketed or bounded dimension is dynamic inside the compiled function, which
limits what the function can compute and where it can run:

- **Means over a dynamic dimension.** Change the `bucketed` closure to `|(), (samples, _mask)| Ok(power(samples)?)`. Its
  first call fails while Ryft lowers the function, and the program exits with a `Lowering(UnsupportedOperation { .. })`
  error whose reason is ``"`reduce` mean over dynamically sized axis 0"``. Ryft currently computes the divisor for
  `mean` during lowering, when the number of samples is still unknown. Restore `masked_power`, which computes that
  divisor at run time by summing the mask.
- **Axes bucketed separately.** Replace the single `with_axes` call with one call for `(0, 0)` and another for `(1, 0)`.
  The first call of the `bucketed` dispatcher then fails while Ryft traces the function, with a type error whose message
  starts with `` `mul` input types are not broadcast-compatible ``. Two separate dimensions can have different extents,
  so Ryft cannot multiply the samples by the mask. The
  [`every_axis`](../api/ryft_xla/compilation/options/struct.InputExtentBucketing.html#method.every_axis) policy also
  buckets every axis on its own. Group the axes again with one `with_axes` call to restore the shared extent.
- **One device.** Bucketing accepts only a mesh with a single device. A dynamic shape needs the Shardy partitioner
  to be disabled, and Ryft does not do that implicitly for several devices.
  [Static shapes](#compiling-buckets-for-static-shapes) lift this limit.
- **Extents computed from data.** Bucketing applies to the extents of inputs that the host sees before the call. An
  extent that the program derives from data inside the function is not bucketed.

Two limits apply to static shapes as well. Bucketing accepts only array inputs, and an input below its bound must have
all its shards on devices of the calling process.

## Further Examples

- [`CompilationOptions::with_input_extent_bucketing`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_input_extent_bucketing)
  states the full contract of bucketing, including which axes it changes and how the extent reaches the executable.
- [Exporting Functions](exporting-functions.md) exports a function with a bounded dimension and keeps the bound in the
  exported types.
- [Compilation Cache](compilation-cache.md) shows how the versions that a dispatcher compiles can be reused by a later
  process.
