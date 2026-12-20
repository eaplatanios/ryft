# Dot Products and Einsum

A matrix product, a batch of matrix-vector products and the scores of an attention layer are all _contractions_. Each
pairs some dimensions of two arrays, multiplies the paired elements and sums over some of those dimensions. This page
writes the same contractions twice, once with `dot`, which names dimensions by their positions, and once with `einsum`,
which names them with letters. It then computes attention for three queries whose weights you can work out by hand, and
asks for a lower precision to see the result change. It assumes you have read [Creating
Arrays](../arrays/creating-arrays.md) and [Built-In Operations](built-in-operations.md).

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

Compare the rows of `weights`. The first query gives equal weight to both keys. The other two each favor a different key
by a factor of three. Both programs print the same results.

```text
{{#include ../../examples/dot_products/output.txt}}
```

On a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, the XLA program printed the same lines.

## How Contractions Work

### Contracting and Batching Dimensions

[`dot`](../api/ryft/trait.Dot.html#method.dot) takes the right-hand side input and a
[`DotDimensionNumbers`](../api/ryft/struct.DotDimensionNumbers.html) with four lists of dimension indices. The first two
lists pair the _contracting_ dimensions of the left-hand side and right-hand side inputs. Ryft sums the products over
those dimensions. The last two lists pair the _batching_ dimensions, which Ryft aligns item by item. Every other
dimension is a _result_ dimension.

To predict the output shape, start with the batching dimensions in the order listed. Append the result dimensions of the
left-hand side input, then those of the right-hand side input. Within each input, keep the result dimensions in their
original order.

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

Ryft decomposes an einsum into operations such as pairwise `dot` contractions, sums, diagonals and transposes. The
`einsum_with` call plans that decomposition every time it runs. [`EinsumOptions`](../api/ryft/struct.EinsumOptions.html)
selects a contraction order and passes a precision and an accumulation data type to each contraction.

If you repeat the same contraction, create an [`EinsumComposite`](../api/ryft/struct.EinsumComposite.html) once with
[`einsum`](../api/ryft/fn.einsum.html) and reuse it. Ryft plans once per set of input types. A simple matrix product
such as `"ij,jk->ik"` still stages inline. For a longer plan such as `"ij,jk,kl->il"`, Ryft can record a single call to
a named composite whose body contains both contractions. This lets eager XLA dispatch the whole calculation at once.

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
$10^{-5}$, because `3.0f32.ln()` and the exponential round.

What happens if you omit the scaling? In either program, change `0.5f32` in the definition of `scale` to `1.0f32`. The
second query now has scores $2 \ln 3$ and 0. Its weights become $9/10$ and $1/10$, so the second row of `outputs`
becomes `[3.6000, 0.4000]`. Doubling the scores concentrates more weight on the better match.

The original assertions now fail. To check all three queries, change the expected arrays and run the program again. The
first row stays the same because both keys still receive equal scores.

| Binding | Value with the new scale |
|---|---|
| `expected_weights` | `[0.5f32, 0.5, 0.9, 0.1, 0.1, 0.9]` |
| `expected_outputs` | `[2.0f32, 2.0, 3.6, 0.4, 0.4, 3.6]` |

## Varying the Precision

Every contraction above ran at the default precision. Pass a [`DotPrecision`](../api/ryft/enum.DotPrecision.html) to
[`dot_with_precision`](../api/ryft/trait.Dot.html#method.dot_with_precision) to request a different calculation at the
same output type. There are three ways to specify the precision.

- A [`DotInputPrecision`](../api/ryft/enum.DotInputPrecision.html) for each input gives the backend a hint. Choose
  `Default`, `High` or `Highest`. Hints affect `F32` contractions on accelerators. The CPU and reference backends use
  the same implementation for every hint.
- A [`DotAlgorithmPreset`](../api/ryft/enum.DotAlgorithmPreset.html) named `LHS_RHS_ACCUMULATION` requests types for the
  left-hand side input, the right-hand side input and the accumulation. The backend determines how it implements the
  request.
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

Only the third line changes the value on the reference backend. Look for the contribution of $2^{-10}$ in each result.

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

Look at the last line. On the CPU the XLA backend rejects `tf32_tf32_f32` during lowering, before executing the dot
product. The program expects the fourth call to fail.

```text
{{#include ../../examples/dot_products/precision_xla_output.txt}}
```

</div>

For these vectors the default precision and the `Highest` hint give the exact result on both backends. The
`BF16_BF16_F32` preset gives 3, the result of rounding the inputs to `BF16`. The first element, $1 + 2^{-10}$, needs 10
fraction bits. With only 7 it becomes 1, so the inner product becomes $1 + 2 = 3$.

The [reference implementation](../api/ryft/struct.DotOperation.html) rounds `F32` inputs to `BF16` for this preset, and
so does the XLA backend. XLA's own CPU compiler rounds them only for small contractions like this one, so for a CPU
session Ryft converts the inputs to `BF16` before the contraction. To store the inputs as `BF16` as well, convert the
arrays explicitly and [request an `F32` result](low-precision-arithmetic.md#accumulating-at-a-wider-type).

For `TF32_TF32_F32` the reference backend keeps the original `F32` inputs, so it prints the exact result. XLA rejects
that preset on the CPU. Its CPU lowering accepts `F16_F16_F16`, `F32_F32_F32`, `F64_F64_F64`, `BF16_BF16_F32` and the
`X3` and `X6` variants of the last one. Choose a supported preset or keep the default precision on the CPU. This example
exercises only the two presets in the output.

`TensorFloat-32` targets GPUs. On the GB10 the program printed the same first three lines and `tf32_tf32_f32:
3.0009766`. To reproduce that run, enable `features = ["cuda-13"]` on `ryft` as described in [Accelerator
Plugins](../getting-started/installation.md#accelerator-plugins). Then replace `Platform::Cpu` with `Platform::Cuda` and
the final `None` in the assertion with `Some(exact)`. Other GPU configurations can give different results.

The default precision of an `F32` contraction may itself use `TensorFloat-32` on GPUs. This example cannot distinguish
that case because $1 + 2^{-10}$ fits in the 10 fraction bits of `TensorFloat-32`. With XLA,
[`with_default_f32_dot_precision`][precision] sets the precision of the `F32` contractions in a session that request the
default precision.

[precision]:
  ../api/ryft_xla/compilation/options/struct.SessionCompilationOptions.html#method.with_default_f32_dot_precision

## Further Examples

- [Training a Network on XOR](../training/xor.md) builds each layer on `DotDimensionNumbers::matmul()` and
  differentiates through it.
- [`dot_product_attention`](../api/ryft/fn.dot_product_attention.html) stages attention as a named function that
  backends may replace with their own kernels. According to its documentation, the XLA backend uses the fused attention
  kernels of cuDNN when the configuration and the input types are eligible. This page has not run it.
- [Low Precision Arithmetic](low-precision-arithmetic.md) measures the error of narrow data types and of block scaling.
- The API reference for [`DotDimensionNumbers`](../api/ryft/struct.DotDimensionNumbers.html) and
  [`Einsum`](../api/ryft/trait.Einsum.html) defines the contracts this page relies on.
