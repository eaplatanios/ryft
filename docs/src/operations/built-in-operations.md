# Built-In Operations

Ryft groups its operations into families by the task they serve, such as elementwise math, comparison and selection,
reductions, linear algebra, shape manipulation, and constants and conversions. This page runs operations of each common
family on arrays small enough to check by hand. It shows how the shapes of two inputs broadcast, what happens when an
operation does not accept a shape or a data type, and where each family is documented and taught in depth. It assumes
that you have read [Creating Arrays](../arrays/creating-arrays.md).

## Example

Each operation is a function of a _capability_, a trait such as `Add` or `Reduce` that a value implements when it
supports that operation. The bound `A: ArrayOperations` on the `families` function below collects the capabilities of
the array operations in one trait, so the same function runs on both backends. Pick the backend you want to run. Each
choice has its own dependency entries, a complete program for `src/main.rs` and the output that it prints.

<div class="tabs" data-tabs-key="backend">

### Reference

```toml
{{#include ../../generated/operations-families-reference.toml}}
```

```rust
{{#include ../../examples/operations/reference.rs:imports}}
{{#include ../../examples/operations/families.rs:imports}}

{{#include ../../examples/operations/families.rs:families}}

{{#include ../../examples/operations/reference.rs:main}}
```

Find the line for `matrix + x`. Each row gets the same vector. After `matrix + 1`, look for the error that names two
incompatible shapes, then see how reshaping the vector fixes the addition.

```text
{{#include ../../examples/operations/reference_output.txt}}
```

### XLA

```toml
{{#include ../../generated/operations-families-xla.toml}}
```

The `families` function is the same as in the reference program. The `main` function copies the inputs to a device first
and copies every result back to the host to print it.

```rust
{{#include ../../examples/operations/xla.rs:imports}}
{{#include ../../examples/operations/families.rs:imports}}

{{#include ../../examples/operations/families.rs:families}}

{{#include ../../examples/operations/xla.rs:main}}
```

Find the `add` error after `matrix + 1`. XLA reports that the input types cannot broadcast. The next line shows the
result after reshaping the vector into a column.

```text
{{#include ../../examples/operations/xla_output.txt}}
```

</div>

The two backends print the same values with two exceptions. The last digit of $\tanh(3)$ differs, because the backends
evaluate the function differently. The error for the mismatched shapes also differs, as [Restrictions](#restrictions)
explains.

## How the Families Work

All calculations use the samples $x = [-2, 0, 3]$ and the rank-2 matrix $M$ with rows $[1, 2, 3]$ and $[4, 5, 6]$, both
`F32`. Each family links to its module in the API reference, which lists all of its operations.

### Elementwise Math

[Arithmetic](../api/ryft/operations/arithmetic/index.html),
[exponential](../api/ryft/operations/exponential/index.html),
[trigonometric](../api/ryft/operations/trigonometric/index.html), [rounding](../api/ryft/operations/rounding/index.html)
and [extrema](../api/ryft/operations/extrema/index.html) operations apply a function to each element, or to each pair of
elements of two inputs. The program computes $|x - 1| = [3, 1, 2]$, and $\tanh(x)$ is close to $-1$, $0$ and $1$.
`clamp` limits every element to $[-1, 1]$.

[`round`](../api/ryft/trait.Round.html#tymethod.round) rounds a tie to the even integer, so
$x - 0.5 = [-2.5, -0.5, 2.5]$ becomes $[-2, -0, 2]$. Rust's `f32::round` rounds ties away from zero and would give
$[-3, -1, 3]$. `round_with_method` takes a [`RoundingMethod`](../api/ryft/enum.RoundingMethod.html) that names the rule
for ties.

### Comparison, Logic and Selection

[Comparisons](../api/ryft/operations/comparisons/index.html) return Boolean arrays of the broadcast shape of their
inputs, so `x > 0` is `bool[3]`. [Logical](../api/ryft/operations/logical/index.html) operations such as `or` combine
Boolean arrays. [`select`](../api/ryft/trait.Select.html) takes the element of its first input where the mask is true
and the element of its second input elsewhere, which gives $\max(x, 0) = [0, 0, 3]$. Both inputs of `select` are
computed before it chooses between them. [Control Flow](control-flow.md) shows how to run only one branch.

### Reductions, Scans, Sorting and Normalization

[Reductions](../api/ryft/operations/reductions/index.html) remove the axes they reduce. `sum(&[1])` adds along the
second axis of $M$ and returns the row sums $[6, 15]$. `argmax(1)` returns the column of each row maximum as `I32`
indices. [Cumulative](../api/ryft/operations/cumulative/index.html) operations keep the axis and return running results,
here $[-2, -2, 1]$. [`sort`](../api/ryft/trait.Sort.html) takes a slice of arrays and sorts them together by the first
one. [`softmax`](../api/ryft/operations/softmax/index.html) normalizes along an axis, and its largest probability is
$e^3 / (e^{-2} + e^0 + e^3) \approx 0.9465$.

### Linear Algebra

[`einsum`](../api/ryft/trait.Einsum.html) contracts the dimensions that its subscripts name. `"ij,j->i"` multiplies $M$
by $x$, which gives $[1 \cdot (-2) + 2 \cdot 0 + 3 \cdot 3, \; 4 \cdot (-2) + 5 \cdot 0 + 6 \cdot 3] = [7, 10]$. [Dot
Products and Einsum](dot-products-and-einsum.md) covers [`dot`](../api/ryft/operations/dot/index.html), contracting and
batching dimensions, and precision.

The [linear algebra](../api/ryft/operations/linear_algebra/index.html) module works on the last two axes of its inputs
and treats earlier axes as batches. [`triangle`](../api/ryft/trait.Triangle.html) keeps the lower or upper triangle of
each matrix. [`triangular_solve`](../api/ryft/trait.TriangularSolve.html) solves $A X = B$ or $X A = B$ for $X$, where
$A$ is triangular. [`cholesky`](../api/ryft/trait.Cholesky.html) factors a symmetric positive definite matrix as
$A = L L^\top$, where $L$ is lower triangular, and fills the lower triangle of $L$ with `NaN` when $A$ is not positive
definite. [`qr`](../api/ryft/trait.Qr.html) factors a matrix of any shape as $A = Q R$, where $Q$ has orthonormal
columns and $R$ is upper triangular.
[`hermitian_eigendecomposition`](../api/ryft/trait.HermitianEigendecomposition.html) factors a symmetric matrix as
$A = V \operatorname{diag}(w) V^\top$, where $w$ holds the eigenvalues in ascending order and the columns of $V$ are
orthonormal eigenvectors, and `hermitian_eigenvalues` returns only $w$. JAX calls these functions `eigh` and `eigvalsh`.
With the current XLA build, compiled programs compute `F64` eigenvectors, and eigenvalues that are close together, only
to about the precision of `F32`. [`singular_value_decomposition`](../api/ryft/trait.SingularValueDecomposition.html)
factors a matrix of any shape as $A = U \operatorname{diag}(s) V^\top$, where $s$ holds the non-negative singular values
in descending order and the columns of $U$ and $V$ are orthonormal. It returns $V^\top$ rather than $V$, and
`singular_values` returns only $s$. Solves and factorizations accept `F32` and `F64` matrices with static shapes.

### Shape Manipulation

[Manipulation](../api/ryft/operations/manipulation/index.html) operations rearrange elements without changing them.
`transpose([1, 0])` swaps the two axes of $M$, `concatenate` joins $x$ and $\max(x, 0)$ along their only axis, and
`slice` keeps the first row as a rank-2 array of shape `[1, 3]`. [Indexing and
Manipulation](../arrays/indexing-and-manipulation.md) covers indexing, gather and scatter.

### Constants and Conversions

[Constants](../api/ryft/operations/constants/index.html) create arrays of a given type, here with `zero_like`,
`one_like` and `fill_like` at the top of the function and with `iota_like`, which counts along an axis.
`convert_element_type` changes the data type. [Low Precision Arithmetic](low-precision-arithmetic.md) covers narrow data
types and `reduce_precision`.

## Broadcasting

Elementwise operations such as `add` and `mul` broadcast their inputs to a common shape, following the [NumPy
broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html). Ryft compares the shapes from the last
dimension. Two extents match when they are equal or one is 1. A missing leading dimension counts as extent 1.

Other operations have their own shape rules. [Concatenation](../arrays/indexing-and-manipulation.md#concatenation) joins
arrays along one axis. A [dot product](dot-products-and-einsum.md) pairs the axes you specify and sums over the
contracting axes. The three expressions below all use elementwise broadcasting.

| Expression | Shapes | Result |
|---|---|---|
| `matrix + x` | `[2, 3]` and `[3]` | `[2, 3]`, with the samples added to each row |
| `matrix * 0.5` | `[2, 3]` and `[]` | `[2, 3]`, because a rank-0 array broadcasts to any shape |
| `matrix + 1` | `[2, 3]` and a Rust number | `[2, 3]` |

A Rust number is converted to the data type of the array before the operation, as [Creating
Arrays](../arrays/creating-arrays.md) shows. The [`Broadcastable`](../api/ryft/trait.Broadcastable.html) trait documents
the rules for shapes, data types and placements.

## Restrictions

An operation that cannot accept the types of its inputs returns a typed error instead of a result. The program triggers
two such errors.

The vector `[1, 2]` has shape `[2]`, and its only extent does not match the last extent of the matrix, which is 3.
Adding it to the matrix fails. The error names both shapes, as the line after `matrix + 1` in the output shows. On XLA
the message also names the operation, starting with `` `add` input types are not broadcast-compatible ``. The remedy is
the same on both backends. If each element of the pair belongs to one row, reshape the pair into the column `[2, 1]`,
which broadcasts across the three columns.

Many operations accept only some data types. `sqrt` is defined for floating-point and complex arrays, so the square root
of `I32` counts fails with ``"`sqrt` does not support input data type `i32`"``. Convert the counts to `F32` first, as
the program does before it checks the roots $[1, 2, 3]$. The rustdoc of each operation lists the data types it accepts.

The `ArrayOperations` bound covers many operations, but `top_k`, sampling functions such as `random_uniform` and control
flow have separate capabilities. Try adding `let (largest, indices) = samples.top_k(2, 0)?;` inside `families`. Rust
reports that it cannot find `top_k` on `&A`. Add [`ryft::TopK`](../api/ryft/trait.TopK.html) to the bound so it reads
`A: ArrayOperations + ryft::TopK`. For these samples the two largest values are `[3, 0]` at indices `[2, 1]`. To see
both, include `("largest", largest)` and `("indices", indices)` in the vector that `families` returns.

## Where Each Family Lives

Each row of this table links to the modules that document a family and to the chapter that teaches it. The XLA backend
has lowering rules for every family in the table, or for the operations that `einsum` and `softmax` break down into.
This page's programs check only the operations that they call, on the CPU. [Platform
Support](../reference/platform-support.md) lists which platforms and modes have been checked.

| Task | Families | Chapter |
|---|---|---|
| Elementwise Math | [arithmetic](../api/ryft/operations/arithmetic/index.html), [exponential](../api/ryft/operations/exponential/index.html), [trigonometric](../api/ryft/operations/trigonometric/index.html), [special](../api/ryft/operations/special/index.html), [rounding](../api/ryft/operations/rounding/index.html), [extrema](../api/ryft/operations/extrema/index.html), [complex](../api/ryft/operations/complex/index.html) | This page |
| Comparison and Selection | [comparisons](../api/ryft/operations/comparisons/index.html), [logical](../api/ryft/operations/logical/index.html), [control flow](../api/ryft/operations/control_flow/index.html) | [Control Flow](control-flow.md) |
| Reductions and Scans | [reductions](../api/ryft/operations/reductions/index.html), [cumulative](../api/ryft/operations/cumulative/index.html), [sorting](../api/ryft/operations/sorting/index.html), [softmax](../api/ryft/operations/softmax/index.html) | This page |
| Linear Algebra | [dot](../api/ryft/operations/dot/index.html), [einsum](../api/ryft/operations/einsum/index.html), [linear algebra](../api/ryft/operations/linear_algebra/index.html), [attention](../api/ryft/operations/attention/index.html) | [Dot Products and Einsum](dot-products-and-einsum.md) |
| Shapes | [manipulation](../api/ryft/operations/manipulation/index.html) | [Indexing and Manipulation](../arrays/indexing-and-manipulation.md) |
| Constants and Data Types | [constants](../api/ryft/operations/constants/index.html), [quantization](../api/ryft/operations/quantization/index.html) | [Low Precision Arithmetic](low-precision-arithmetic.md) |
| Randomness | [random](../api/ryft/operations/random/index.html) | [Random Numbers](random-numbers.md) |
| Derivatives | [differentiation](../api/ryft/operations/differentiation/index.html), [composites](../api/ryft/operations/composites/index.html), [tagging](../api/ryft/operations/tagging/index.html) | [Custom Derivatives](../differentiation/custom-derivatives.md) |
| Devices and Parallelism | [sharding](../api/ryft/operations/sharding/index.html), [collectives](../api/ryft/operations/collectives/index.html) | [Meshes and Sharded Arrays](../sharding/meshes-and-sharded-arrays.md) |
| Mutable State | [references](../api/ryft/operations/references/index.html) | [Introduction to References](../references/introduction-to-references.md) |
| Host Interaction | [debugging](../api/ryft/operations/debugging/index.html), [assertions](../api/ryft/operations/assertions/index.html), [custom calls](../api/ryft/operations/custom_call/index.html) | [Debugging](../xla/debugging.md) |

## Further Examples

- [Control Flow](control-flow.md) compares `select` with a condition that runs only one branch, and with loops.
- [Writing Backend-Independent Code](../concepts/writing-backend-independent-code.md) explains when a generic function
  needs bounds beyond `ArrayOperations`.
- The API reference for [`ArrayOperations`](../api/ryft/trait.ArrayOperations.html) lists every capability in the bound,
  and the [operations module](../api/ryft/operations/index.html) lists every family.
