# Low Precision Arithmetic

Narrow floating-point types can reduce storage and let accelerators use specialized matrix units. How much accuracy do
you give up? Compare the errors from narrowing the same samples to four data types. Then simulate a format with
`reduce_precision`, store 4-bit elements with a shared scale, return a `BF16` dot product as `F32` and request an
accuracy for an exponential.

This chapter assumes you have read [Rounding to a Narrower Data
Type](../arrays/creating-arrays.md#rounding-to-a-narrower-data-type) and [Dot Products and
Einsum](dot-products-and-einsum.md).

## Example

The `max_relative_error` function is generic over the array type, so both backends measure errors with the same code.
Pick a backend. Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The reference backend is the built-in `Array`, which runs each operation on the host as the program reaches it.

```toml
{{#include ../../generated/low-precision-reference.toml}}
```

```rust
{{#include ../../examples/low_precision/reference.rs:imports}}
{{#include ../../examples/low_precision/error.rs:imports}}

{{#include ../../examples/low_precision/error.rs:error}}

{{#include ../../examples/low_precision/reference.rs:main}}
```

### XLA

The XLA program copies every input to a device and copies each result back to the host before it prints or compares it.

```toml
{{#include ../../generated/low-precision-xla.toml}}
```

```rust
{{#include ../../examples/low_precision/xla.rs:imports}}
{{#include ../../examples/low_precision/error.rs:imports}}

{{#include ../../examples/low_precision/error.rs:error}}

{{#include ../../examples/low_precision/xla.rs:main}}
```

</div>

On both backends six values of `narrowed` become zeros, the four of the second block and the first two of the third.
Find those same positions in `dequantized`. Sharing a scale brings the second block back exactly and cuts the largest
relative error from 1 to 0.0625.

```text
{{#include ../../examples/low_precision/output.txt}}
```

On a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, the XLA program printed the same lines.

## How the Errors Arise

### Narrowing and Widening

For normal values between $2^e$ and $2^{e+1}$, a format with $m$ fraction bits has spacing $2^{e-m}$. Rounding to the
nearest value moves a number $x$ in that range by at most half the spacing. For values within the finite range this
gives a bound on the relative error.

$$ \frac{2^{e-m-1}}{|x|} \le \frac{2^{e-m-1}}{2^e} = 2^{-(m+1)} . $$

The program checks this bound for `F16` ($m = 10$), `BF16` ($m = 7$), `F8E4M3FN` ($m = 3$) and `F8E5M2` ($m = 2$).
Converting back to `F32` adds no error because `F32` holds every finite value of those types. Each printed error
therefore measures narrowing alone.

The samples lie between 0.1 and 300.7, within the normal range of all four types. Below that range the spacing stops
shrinking and small values lose relative precision. At the other end, a value such as 70000 overflows to infinity in
`F16` and becomes NaN in `F8E4M3FN`.

### Simulating a Format with `reduce_precision`

[`reduce_precision`](../api/ryft/trait.ReducePrecision.html) rounds each element to the values of a format with the
given numbers of exponent and mantissa bits and keeps the data type of its input. With 8 exponent bits and 7 mantissa
bits, the format of `BF16`, the samples become `[0.100097656, 0.33398438, 2.71875, 100.0, 300.0]` and stay `f32[5]`. For
these samples the result equals the round trip through `BF16`, which the program asserts. Rounding inside `F32` lets a
program measure what a narrower format would do without changing the data types of its other operations.

Try a value near zero. `F16` holds $10^{-5}$ as the subnormal value $168 \cdot 2^{-24} \approx 1.001358 \cdot 10^{-5}$.
When reducing the exponent width, `reduce_precision` checks the exponent after rounding. It flushes results below the
reduced normal range to zero, so `reduce_precision(5, 10)` returns zero here. Values past the largest finite exponent
overflow to infinity, and NaN inputs stay NaN. Differentiation treats `reduce_precision` as linear, so derivatives carry
the same reduced precision as the values. The reference backend reduces `F16`, `BF16`, `F32` and `F64` elements.

### Block Scaling

A 4-bit `F4E2M1FN` element holds only 0, 0.5, 1, 1.5, 2, 3, 4 and 6 and their negatives. Narrowing the second block of
the program, which is the first block divided by 128, therefore rounds all four values to zero, and the relative error
of the narrowed values is 1. _Block scaling_ stores one scale for each block of consecutive values, divides the block by
its scale before narrowing it and multiplies by the scale to recover it.
[`block_quantize`](../api/ryft/trait.BlockQuantize.html#method.block_quantize) returns a
[`BlockQuantizedValue`](../api/ryft/struct.BlockQuantizedValue.html) with the narrow elements and the scales, and
[`block_dequantize`](../api/ryft/trait.BlockDequantize.html) multiplies them back together at the data type you name.

With `F8E4M3FN` scales, the `NVFP4` recipe divides the largest magnitude in a block by the largest finite element of the
narrow type, here 6. Ryft clamps the scale to $[2^{-9}, 448]$ and rounds it to `F8E4M3FN` before dividing the elements
by it. Even a block of zeros gets a positive scale, $2^{-9}$, so the division is defined. Ryft also clamps the quotients
to the finite range of the narrow type before rounding them.

With `F8E8M0FNU` scales the standard recipe uses a power of two to bring the largest magnitude into the highest exponent
range of the narrow type. It clamps the scale to $[2^{-126}, 2^{127}]$. This is the Open Compute Project microscaling
recipe used by formats such as `MXFP8`. The program uses `F8E4M3FN` scales throughout.
For the CUDA implementations of both recipes, see
[Choosing a Block Quantizer for XLA](../kernels/cuda.md#choosing-a-block-quantizer-for-xla).

| Block | Largest magnitude | Scale | Elements | Dequantized |
|---|---|---|---|---|
| 1 | 6 | 1 | 3, 1.5, 0.5, 6 | exact |
| 2 | 6 / 128 | 1 / 128 | 3, 1.5, 0.5, 6 | exact |
| 3 | 0.4 | 9 / 128 | 1.5, 3, 4, 6 | 0.10546875, 0.2109375, 0.28125, 0.421875 |

In the third block, $0.4 / 6 \approx 0.0667$ is not an `F8E4M3FN` value and rounds to $9/128 = 0.0703125$. The quotients
$1.42$, $2.84$, $4.27$ and $5.69$ then round to elements, and the largest relative error is that of 0.3, which comes
back as 0.28125, an error of $0.0625$. Every quotient in the block is at least 1, where a 1-bit mantissa bounds the
relative error by $2^{-2}$, and the program asserts that bound.

For `block_quantize`, choose `F4E2M1FN`, `F8E4M3FN` or `F8E5M2` elements. The input must have data type `F32` or `F64`
and the last extent must be a positive multiple of the block size, which must be at least 2. Avoid NaN inputs because
the results are unspecified.

Quantization rounds to piecewise constant values, so its gradients are zero. To train through block-scaled products, use
[`block_scaled_dot`](../api/ryft/fn.block_scaled_dot.html), whose rules define their own gradients.
[`ScaledDot`](../api/ryft/trait.ScaledDot.html) contracts quantized values directly.

### Counting the Bytes

Twelve `F32` elements take 48 bytes. The [encoding width](../api/ryft/enum.DataType.html#method.bit_width) of `F4E2M1FN`
is four bits, but a host `Array` stores each element in its own byte. The three blocks therefore take 12 bytes for their
elements plus 3 bytes for the `F8E4M3FN` scales, or 15 bytes. A device that packs two elements per byte needs 6 bytes
plus the same 3 bytes for scales, or 9 bytes. These are payload sizes. Alignment and allocator overhead can increase the
actual memory cost.

### Accumulating at a Wider Type

With `BF16` inputs, `dot` returns a `BF16` array by default. The reference backend already accumulates these products in
`F32`. The precision loss here occurs when it rounds the sum to the output type. The exact sum $256 + 1 = 257$ lies
halfway between 256 and 258 in `BF16`, so it rounds to 256.

[`dot_with_accumulation_type`](../api/ryft/trait.Dot.html#method.dot_with_accumulation_type) with `F32` keeps the result
in `F32`, so it prints `257.0` with the type `f32[]`. For an ordinary dot, floating-point inputs allow any
floating-point accumulation type. Integer inputs accept integer accumulation types with the same signedness that are at
least as wide.

### Accuracy Modes

Eleven elementwise operations accept an [`Accuracy`](../api/ryft/enum.Accuracy.html). They are `sin`, `cos`, `tan`,
`tanh`, `exp`, `exp_m1`, `log`, `ln_1p`, `logistic`, `sqrt` and `rsqrt`. Set the accuracy through a function such as
[`exp_with_accuracy`](../api/ryft/trait.Exp.html#method.exp_with_accuracy). `Accuracy::Default` lets the backend choose,
`Accuracy::Highest` asks for its most accurate implementation and `Accuracy::Tolerance` asks for one whose error stays
within a [`Tolerance`](../api/ryft/struct.Tolerance.html). An accuracy never changes the data type of the result or the
function it computes. The reference backend has one implementation of each operation and uses it for every accuracy.
According to the documentation of `Accuracy`, a compiler that cannot satisfy a requested tolerance reports an error. The
program requests only `Accuracy::Highest`, so this page has not checked that error.

## Data Types and Targets

Ryft names these floating-point data types. Each name gives its exponent bits after `E` and its mantissa bits after `M`.
`FN` marks types without infinities, `UZ` types without a negative zero, which use that encoding as their only NaN, and
a final `U` types without a sign.

| Data types | Exponent bits | Mantissa bits |
|---|---|---|
| `F64`, `F32` | 11, 8 | 52, 23 |
| `F16`, `BF16` | 5, 8 | 10, 7 |
| `F8E5M2`, `F8E5M2FNUZ` | 5 | 2 |
| `F8E4M3`, `F8E4M3FN`, `F8E4M3FNUZ`, `F8E4M3B11FNUZ` | 4 | 3 |
| `F8E3M4` | 3 | 4 |
| `F8E5M3FNU` | 5 | 3 |
| `F8E8M0FNU` | 8 | 0 |
| `F6E3M2FN`, `F6E2M3FN` | 3, 2 | 2, 3 |
| `F4E2M1FN` | 2 | 1 |

The 4-bit, 6-bit and 8-bit types do not promote, so arithmetic that mixes them with other types needs an explicit
conversion. A `dot` requires inputs of one data type, except that two different 8-bit floating-point types other than
`F8E4M3B11FNUZ` may be contracted together with an accumulation type.

The results above were checked with the reference backend, with XLA on the CPU and with XLA on the GB10. The API
documents the following restrictions on other targets, which this page has not tested.

- XLA on GPUs folds a conversion to a narrow type into a following conversion back, so a round trip such as the one in
  the first loop of the program may not round at all inside a compiled GPU program. `block_quantize` rounds
  arithmetically to grid values before it converts, so that every conversion is exact and the folding changes nothing.
- The XLA backend lowers `ScaledDot` to the block-scaled matrix product of cuDNN on CUDA where cuDNN supports the call,
  and otherwise to the decomposition that XLA names `xla.scaled_dot`.
- The precision of a `dot` depends on the target as well, which [Varying the
  Precision](dot-products-and-einsum.md#varying-the-precision) shows for the CPU.

## Further Examples

- [Creating Arrays](../arrays/creating-arrays.md) converts five values to integer, 16-bit and 8-bit types and shows the
  error that mixing types without promotion produces.
- The [quantization module](../api/ryft/operations/quantization/index.html) documents both block scaling recipes, the
  scale rules and the gradient policies of `block_scaled_dot`.
- The [`DataType`](../api/ryft/enum.DataType.html) reference lists the encoding, bias, infinities and NaN values of
  every data type, and the promotion table.
