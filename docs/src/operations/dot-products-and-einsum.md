# Dot Products and Einsum

A matrix product, a batch of matrix-vector products and the scores of an attention layer are all _contractions_. Each
pairs some dimensions of two arrays, multiplies the paired elements and sums over some of those dimensions. This page
writes the same contractions twice, once with `dot`, which names dimensions by their positions, and once with `einsum`,
which names them with letters. It then computes attention for three queries whose weights you can work out by hand, and
asks for a lower precision to see the result change. It assumes you have read
[Creating Arrays](../arrays/creating-arrays.md) and [Built-In Operations](built-in-operations.md).

## Example

The `attention` function is generic over the array type, so the same function runs on both backends. A _backend_ is the
implementation that stores arrays and executes their operations. Pick one. Each choice has its own dependency entries
and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The reference backend is the built-in `Array`, which runs each operation on the host as the program reaches it.

```toml
{{#include ../../generated/dot-products-reference.toml}}
```

```rust
{{#include ../../examples/dot_products/reference.rs:imports}}
{{#include ../../examples/dot_products/attention.rs:imports}}

{{#include ../../examples/dot_products/attention.rs:attention}}

{{#include ../../examples/dot_products/reference.rs:main}}
```

### XLA

The XLA program copies every input to a device and copies each result back to the host before it prints or compares it.

```toml
{{#include ../../generated/dot-products-xla.toml}}
```

```rust
{{#include ../../examples/dot_products/xla.rs:imports}}
{{#include ../../examples/dot_products/attention.rs:imports}}

{{#include ../../examples/dot_products/attention.rs:attention}}

{{#include ../../examples/dot_products/xla.rs:main}}
```

</div>

Both programs print the same lines:

```text
{{#include ../../examples/dot_products/output.txt}}
```

On a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, the XLA program printed the same lines.

## How Contractions Work

### Contracting and Batching Dimensions

[`dot`](../api/ryft/trait.Dot.html#method.dot) takes the right-hand side input and a
[`DotDimensionNumbers`](../api/ryft/struct.DotDimensionNumbers.html), which holds four lists of dimension indices. The
first two pair the _contracting_ dimensions of the left-hand side and right-hand side inputs, whose products are summed.
The last two pair the _batching_ dimensions, which are aligned item by item and kept. Every other dimension is a
_result_ dimension and is kept as well. The output shape is the batching dimensions, followed by the result dimensions
of the left-hand side and then those of the right-hand side, each in their original order.

| Product | Contracting | Batching | Shapes | Einsum |
|---|---|---|---|---|
| `a · b` | `[1]` and `[0]` | none | `[2, 3]`, `[3, 2]` → `[2, 2]` | `"ij,jk->ik"` |
| `a · aᵀ` | `[1]` and `[1]` | none | `[2, 3]`, `[2, 3]` → `[2, 2]` | `"ij,kj->ik"` |
| `x · y` | `[2]` and `[1]` | `[0]` and `[0]` | `[2, 2, 3]`, `[2, 3]` → `[2, 2]` | `"bij,bj->bi"` |

`DotDimensionNumbers::matmul()` is shorthand for the first row, which the program checks against the explicit
`DotDimensionNumbers::new(vec![1], vec![0], vec![], vec![])`. The second row contracts the rows of `a` with each other,
so it computes $a a^\top$ without a transpose. In the third row, dimension 0 pairs the two matrices of `x` with the two
vectors of `y`. The second batch item is

$$ \begin{bmatrix} 7 & 8 & 9 \\ 10 & 11 & 12 \end{bmatrix} \begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix}
= \begin{bmatrix} 8 \\ 11 \end{bmatrix} , $$

which is the second row of the printed `x · y`. Type inference rejects lists of different lengths, repeated dimensions,
a dimension that both contracts and batches, and paired dimensions whose extents differ.
[`DotOperation`](../api/ryft/struct.DotOperation.html) states the full contract, including which data types two inputs
may have.

### Naming Dimensions with Einsum

[`einsum_with`](../api/ryft/trait.Einsum.html#method.einsum_with) describes the same contractions with one letter per
dimension. A letter that appears in two inputs pairs those dimensions. A letter that is missing from the output, after
`->`, is summed over. A letter that appears in the output keeps its dimension, in the order the output lists the
letters. In `"bij,bj->bi"` the letter `b` is a batching dimension, `j` is a contracting dimension and `i` is a result
dimension. A letter repeated within one input selects its diagonal, and an einsum may take more than two inputs.

`einsum` is not a separate operation. Ryft breaks it down into pairwise `dot` contractions, sums, diagonals and
transposes, so every transform and backend that supports those operations supports it. The `einsum_with` call plans that
decomposition every time it runs. The [`einsum`](../api/ryft/fn.einsum.html) function instead creates an
[`EinsumComposite`](../api/ryft/struct.EinsumComposite.html). A _composite_ is a function that a program calls by name
with a body of ordinary operations, and this one plans the decomposition once for each set of input types.
[`EinsumOptions`](../api/ryft/struct.EinsumOptions.html) selects the order of the pairwise contractions and passes a
precision and an accumulation data type to each of them.

### A Small Attention Calculation

Scaled dot product attention weighs a set of values by how well each query matches each key. With queries $Q$ of shape
`[q, d]`, keys $K$ of shape `[k, d]` and values $V$ of shape `[k, v]`,

$$ W = \operatorname{softmax}\!\left( s \, Q K^\top \right) , \qquad O = W V , $$

where the [softmax](../api/ryft/trait.Softmax.html) normalizes each row of scores over the keys and $s = 1 / \sqrt{d}$
is the scale. The `attention` function computes the scores with `"qd,kd->qk"`, which contracts the shared `d` dimension,
and the outputs with `"qk,kv->qv"`, which contracts over the keys. The scale is a rank-0 array, because the generic
function multiplies arrays of its own type, and a rank-0 array broadcasts over the scores.

The program uses $d = 4$, so $s = 0.5$. The two keys are $(2, 0, 0, 0)$ and $(0, 2, 0, 0)$, and the two values are
$(4, 0)$ and $(0, 4)$.

- The first query is zero. Both of its scores are zero, so both weights are $0.5$ and the output is the mean of the
  values, $(2, 2)$.
- The second query is $(\ln 3, 0, 0, 0)$. Its scores are $0.5 \cdot 2 \ln 3 = \ln 3$ and $0$, so its weights are
  $3 / (3 + 1) = 0.75$ and $1 / (3 + 1) = 0.25$, and its output is $0.75 \cdot (4, 0) + 0.25 \cdot (0, 4) = (3, 1)$.
- The third query mirrors the second one and gives the weights $0.25$ and $0.75$ and the output $(1, 3)$.

The program compares each weight with the value computed by hand to within $10^{-6}$ and each output to within
$10^{-5}$, because `3.0f32.ln()` and the exponential round. Change `scale` to 1 and the scores of the second query
double to $2 \ln 3$. Its weights become $9/10$ and $1/10$ and the program prints `[0.9000, 0.1000]` and
`[3.6000, 0.4000]` before the first assertion fails. Without the scale, the scores grow with $d$, and the softmax
concentrates its weight on fewer keys.

## Varying the Precision

Every contraction above ran at the default precision. A [`DotPrecision`](../api/ryft/enum.DotPrecision.html) passed to
[`dot_with_precision`](../api/ryft/trait.Dot.html#method.dot_with_precision) changes how a contraction is computed and
never changes its output type. It takes one of three forms.

- A [`DotInputPrecision`](../api/ryft/enum.DotInputPrecision.html) for each input (`Default`, `High` or `Highest`) is a
  hint. According to its documentation, it affects only `F32` contractions on accelerators, and CPU backends and the
  reference backend use one implementation for every hint. This page checks only the `Highest` hint, on the CPU.
- A [`DotAlgorithmPreset`](../api/ryft/enum.DotAlgorithmPreset.html), named `LHS_RHS_ACCUMULATION`, fixes the data types
  that the contraction computes with. The inputs are rounded to the first two and the result to the third, before it is
  converted to the output type.
- A [`DotAlgorithm`](../api/ryft/struct.DotAlgorithm.html) spells out the same choice field by field.

The next program computes one inner product with four precisions. Its exact value is $3 + 2^{-10}$. The XLA version
selects the CPU explicitly, because the results of algorithms depend on the platform.

<div class="tabs" data-tabs-key="backend">

### Reference

```toml
{{#include ../../generated/dot-products-precision-reference.toml}}
```

```rust
{{#include ../../examples/dot_products/precision_reference.rs:imports}}

{{#include ../../examples/dot_products/precision_reference.rs:main}}
```

The reference backend prints:

```text
{{#include ../../examples/dot_products/precision_reference_output.txt}}
```

### XLA

```toml
{{#include ../../generated/dot-products-precision-xla.toml}}
```

```rust
{{#include ../../examples/dot_products/precision_xla.rs:imports}}

{{#include ../../examples/dot_products/precision_xla.rs:main}}
```

XLA on the CPU prints:

```text
{{#include ../../examples/dot_products/precision_xla_output.txt}}
```

</div>

The default precision and the `Highest` hint leave the result exact on both backends. The `BF16_BF16_F32` preset rounds
both inputs to `BF16`, which keeps 7 mantissa bits. The first element, $1 + 2^{-10}$, needs 10 of them, so it becomes 1
and the product becomes $1 + 2 = 3$. Both backends print that value.

The `TF32_TF32_F32` preset is where the backends differ. The reference backend keeps `F32` inputs as they are for this
preset, so it prints the exact result. XLA on the CPU rejects the algorithm, and the error names it. According to the
source of the XLA lowering, the CPU accepts only the `F16_F16_F16`, `F32_F32_F32`, `F64_F64_F64` and `BF16_BF16_F32`
presets and the `X3` and `X6` variants of the last one. This page ran only the two presets above. To run such a program
on the CPU, choose one of those presets or keep the default precision. The `TensorFloat-32` presets are meant for GPUs.
On the GB10, the program with `Platform::Cuda` in place of `Platform::Cpu` printed the same first three lines and
`tf32_tf32_f32: 3.0009766`, so XLA accepted the preset there and the final assertion, which checks the CPU, failed.
This page has not run the other `TensorFloat-32` presets.

According to the API documentation, which this page has not checked on a GPU, the default precision of an `F32`
contraction may also use `TensorFloat-32` on GPUs. With XLA,
[`with_default_f32_dot_precision`](../api/ryft_xla/compilation/options/struct.SessionCompilationOptions.html#method.with_default_f32_dot_precision)
sets the precision of the `F32` contractions in a session that request the default precision. To keep the result of
narrow inputs from losing precision, accumulate it at a wider data type, which
[Low Precision Arithmetic](low-precision-arithmetic.md) shows.

## Further Examples

- [Training a Network on XOR](../training/xor.md) builds each layer on `DotDimensionNumbers::matmul()` and
  differentiates through it.
- [`dot_product_attention`](../api/ryft/fn.dot_product_attention.html) stages attention as a named function that
  backends may replace with their own kernels. According to its documentation, the XLA backend uses the fused
  attention kernels of cuDNN when the configuration and the input types are eligible. This page has not run it.
- [Low Precision Arithmetic](low-precision-arithmetic.md) measures the error of narrow data types and of block scaling.
- The API reference for [`DotDimensionNumbers`](../api/ryft/struct.DotDimensionNumbers.html) and
  [`Einsum`](../api/ryft/trait.Einsum.html) defines the contracts this page relies on.
