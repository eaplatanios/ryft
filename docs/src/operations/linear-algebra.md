# Linear Algebra

Fitting a line to measurements, compressing a matrix and bounding how much a layer can amplify its input all come down
to factoring a matrix. This page solves a small least squares problem, approximates a matrix by one of lower rank,
computes five matrix norms and differentiates through one of them. It also shows what a factorization that fails
returns, and lists where Ryft differs from JAX. It assumes that you have read [Built-In
Operations](built-in-operations.md) and [Dot Products and Einsum](dot-products-and-einsum.md).

## Example

The functions `least_squares` and `rank_one` are generic over the array type, so the same code runs on both backends.
Pick one. Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

```toml
{{#include ../../generated/linear-algebra-reference.toml}}
```

```rust
{{#include ../../examples/linear_algebra/reference.rs:imports}}
{{#include ../../examples/linear_algebra/functions.rs:imports}}

{{#include ../../examples/linear_algebra/functions.rs:fit}}

{{#include ../../examples/linear_algebra/functions.rs:approximate}}

{{#include ../../examples/linear_algebra/reference.rs:main}}
```

### XLA

```toml
{{#include ../../generated/linear-algebra-xla.toml}}
```

```rust
{{#include ../../examples/linear_algebra/xla.rs:imports}}
{{#include ../../examples/linear_algebra/functions.rs:imports}}

{{#include ../../examples/linear_algebra/functions.rs:fit}}

{{#include ../../examples/linear_algebra/functions.rs:approximate}}

{{#include ../../examples/linear_algebra/xla.rs:main}}
```

</div>

Both programs print the same lines.

```text
{{#include ../../examples/linear_algebra/output.txt}}
```

## Matrices and Batches

Every function in the [linear algebra](../api/ryft/operations/linear_algebra/index.html) module treats the last two axes
of its input as the rows and columns of a matrix, and any axes before them as a batch. An input of shape `[8, 3, 5]`
holds eight matrices with three rows and five columns, and its singular values have the shape `[8, 3]`.

The table names each function next to its closest equivalent in JAX. For a matrix with $m$ rows and $n$ columns, let
$k = \min(m, n)$.

| Ryft | Result | JAX |
|---|---|---|
| [`triangle`](../api/ryft/trait.Triangle.html) | Lower or upper triangle, with zeros elsewhere | `jnp.tril`, `jnp.triu` |
| [`triangular_solve`](../api/ryft/trait.TriangularSolve.html) | Solution $X$ of $A X = B$ or $X A = B$ for a triangular $A$ | `lax.linalg.triangular_solve` |
| [`cholesky`](../api/ryft/trait.Cholesky.html) | Lower triangular $L$ with $A = L L^\top$ | `jnp.linalg.cholesky` |
| [`qr`](../api/ryft/trait.Qr.html) | $Q$ with $k$ orthonormal columns and upper triangular $R$ with $A = Q R$ | `jnp.linalg.qr` |
| [`hermitian_eigendecomposition`](../api/ryft/trait.HermitianEigendecomposition.html) | Ascending eigenvalues and the eigenvectors of a symmetric matrix | `jnp.linalg.eigh` |
| [`singular_value_decomposition`](../api/ryft/trait.SingularValueDecomposition.html) | $U$, descending $s$ and $V^\top$ with $A = U \operatorname{diag}(s) V^\top$ | `jnp.linalg.svd` |
| [`matrix_norm`](../api/ryft/trait.MatrixNorm.html) | One norm for each matrix | `jnp.linalg.matrix_norm` |

`hermitian_eigenvalues` and `singular_values` return only the spectrum. `qr` and `singular_value_decomposition` take a
[`FactorKind`](../api/ryft/enum.FactorKind.html). `Reduced` gives factors with $k$ columns or rows, and `Full` completes
them to square matrices. JAX defaults to full factors for `svd` and reduced ones for `qr`, while Ryft asks you to choose
in both cases.

## Solving a Least Squares Problem

The line $y = x_0 + x_1 t$ cannot pass through all three points $(0, 1)$, $(1, 1)$ and $(2, 4)$. The program looks for
the coefficients that minimize the sum of squared differences,

$$ \min_x \lVert A x - b \rVert^2 , \qquad
A = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix} , \qquad
b = \begin{bmatrix} 1 \\ 1 \\ 4 \end{bmatrix} . $$

With $A = Q R$, the minimizer solves $R x = Q^\top b$. `least_squares` multiplies by $Q^\top$ with an einsum and solves
the remaining system with [`triangular_solve`](../api/ryft/trait.TriangularSolve.html), which substitutes the solved
unknowns one at a time. The result $x = (0.5, 1.5)$ gives the values $0.5$, $2$ and $3.5$, so the differences from the
three points are $-0.5$, $1$ and $-0.5$. They sum to zero, as they must for a line with an intercept.

You could also solve the normal equations $A^\top A x = A^\top b$ with `cholesky` and two triangular solves. That takes
less work, but forming $A^\top A$ squares the condition number of the problem, so it loses accuracy when the columns of
$A$ are close to being linearly dependent. Ryft has no function that inverts a matrix or solves a general square system.
For a square $A$ with linearly independent columns, `least_squares` returns the solution of $A x = b$.

## Approximating a Matrix

The matrix of the second step has the singular values $3 \sqrt{5} \approx 6.7082$ and $\sqrt{5} \approx 2.2361$.
`rank_one` keeps only the first one and multiplies it by its singular vectors, $\sigma_1 u_1 v_1^\top$. No matrix of
rank 1 is closer to the original one in the spectral norm, and the distance is the second singular value,

$$ \left\lVert \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix} - \begin{bmatrix} 1.5 & 1.5 \\ 4.5 & 4.5 \end{bmatrix}
\right\rVert_2 = \sqrt{5} . $$

The sign of a pair $u_i$, $v_i$ is arbitrary, because negating both leaves their product unchanged. The same holds for
eigenvectors. Backends and platforms may choose different signs, so compare products such as $u_1 v_1^\top$ instead of
the vectors themselves. `qr` does not normalize the signs of $R$ either.

## Computing Norms

[`matrix_norm`](../api/ryft/trait.MatrixNorm.html) takes a
[`MatrixNormKind`](../api/ryft/enum.MatrixNormKind.html). Check the printed norms against the elements of the matrix.

- `Frobenius` is the square root of the sum of squared elements, $\sqrt{9 + 16 + 25} \approx 7.0711$.
- `One` is the largest sum of magnitudes in a column. The columns sum to 7 and 5.
- `Infinity` is the largest sum of magnitudes in a row. The rows sum to 3 and 9.
- `Spectral` is the largest singular value. It bounds how much the matrix can stretch a vector.
- `Nuclear` is the sum of the singular values, $4 \sqrt{5} \approx 8.9443$.

The first three only need reductions. `Spectral` and `Nuclear` compute the singular values, which takes much more work.

## Detecting Failures

A shape or data type that a function does not support is an error, which the call returns before any work starts. A
matrix whose elements make a factorization impossible is not an error, because a compiled program finds out only while
it runs. The result for that matrix then has elements that are not finite, and the rest of the batch is intact.

The last step factors two matrices in one call. The second one, $\begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$, has the
eigenvalues 3 and $-1$, so it is not positive definite. The lower triangle of its factor is `NaN`, and the elements
above the diagonal are zero as for every other factor. The symmetric eigenvalue and singular value decompositions also
return `NaN` when a matrix has elements that are not finite or when they do not converge. `triangular_solve` divides by
the diagonal, so a zero on it generally leads to infinite or `NaN` elements. This is how `least_squares` can fail when
the columns of `a` are linearly dependent, although rounding may also turn the zero into a tiny number and the solution
into a huge one.

## Differentiating Through Factorizations

All of these functions support forward and reverse mode. The gradient of the spectral norm is $u_1 v_1^\top$, which is
$\begin{bmatrix} 1 & 1 \\ 3 & 3 \end{bmatrix} / \sqrt{20}$ here. Derivatives exist only where the result changes
smoothly. At other matrices the derivatives are not meaningful, and no error tells you so.

- Individual eigenvectors and singular vectors have no derivative when their eigenvalue or singular value is repeated.
  Their derivatives are also inaccurate when two values are close.
- Singular values have no derivative at zero, because they cannot become negative.
- The factors of `qr` have a derivative only if the first $k$ columns of the matrix are linearly independent.

Differentiating the full factors of a singular value decomposition is an error unless the matrix is square, and so is
differentiating the full factors of `qr` for a matrix with more rows than columns. The additional vectors are arbitrary
in these cases.

The documentation of each operation, such as
[`SingularValueDecompositionOperation`](../api/ryft/struct.SingularValueDecompositionOperation.html), states its exact
behavior.

## Requirements and Platforms

Inputs must have `F32` or `F64` elements and static shapes. The factorizations, solves, and the spectral and nuclear
norms also need the matrix axes to be replicated when an array is sharded, while batch axes may be sharded. `triangle`
accepts every data type that can represent zero, and dynamic shapes.

The XLA backend needs no additional native library. Its tests ran on the CPU of an Apple silicon Mac, and on the CPU and
the GPU of a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries. No other platform has been tested. The
first call for a new shape compiles a solver. On the Spark, compiling the decomposition of a matrix of shape
`[512, 512]` with both factors took about 20 seconds for the GPU, and about 0.2 seconds for the CPU.

With the current XLA build, compiled programs compute `F64` eigenvectors, and eigenvalues that are close together, only
to about the precision of `F32`.

Compared to JAX, Ryft does not have

- pivoted QR and the selection of a part of the spectrum with `subset_by_index`,
- LU decompositions, inverses, determinants, general solves and eigendecompositions of matrices that are not symmetric,
- the norms of the smallest column, row or singular value, which JAX selects with `-1`, `-inf` and `-2`, and
- complex inputs, or norms of `F16` and `BF16` matrices. Convert the latter to `F32` first.

## Further Examples

- [Optimizers](../training/optimizers.md) introduces update rules. The Muon optimizer divides each matrix by its
  Frobenius norm before it orthogonalizes it. Select [`MuonPreconditioning::Spectral`][spectral] to divide by the
  spectral norm instead.
- [Batching](../batching/batching.md) maps a function over an axis of its inputs, which also works for functions that
  factor a matrix.
- The API reference for the [linear algebra](../api/ryft/operations/linear_algebra/index.html) module lists every
  function and its requirements.

[spectral]: ../api/ryft_optimizers/transformations/muon/enum.MuonPreconditioning.html#variant.Spectral
