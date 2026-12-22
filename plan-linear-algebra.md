# Linear Algebra in Ryft

Add triangular solves, Cholesky, QR, Hermitian eigendecomposition and singular value decomposition (SVD) to `ryft-core`.
Ship each operation with eager execution, program transformations and compiled execution through `ryft-xla`. Finish with
matrix norms and an SVD-based spectral preconditioner for [Muon][muon]. Users who want a fixed number of matrix products
can continue to use Schatten preconditioning.

Start with triangular solves. They support the derivatives of Cholesky and QR, and [Ryft's StableHLO bindings][bindings]
already cover both triangular solves and Cholesky. The full sequence adds no native dependency. Faster native solvers
are a [follow-up](#follow-up-native-solvers) that needs measurements to justify it.

## Public API

Group the new capabilities in `ryft_core::operations::linear_algebra`. Expose them individually and through a
`LinearAlgebraOperations` bundle. Include that bundle in `ArrayOperations`, because [`OptimizerValue`][optimizer-value]
builds on it and Muon needs singular values. Keep `Dot` and `Einsum` in their current modules. Use ordinary Ryft arrays
for matrices, factors and spectra.

Use separate modules for triangular solves, Cholesky, QR, Hermitian eigendecomposition, SVD and norms. Mirror primitive
lowerings under `ryft-xla/src/operations`. Follow [`Sort`][sort] for primitives with several outputs and
[`Diagonal`][diagonal] for compositions such as norms.

For a matrix `A` of shape `[..., m, n]`, let `k = min(m, n)`. Leading axes index independent matrices. A superscript `ᴴ`
denotes the conjugate transpose. Cholesky and Hermitian eigendecomposition require square inputs.

| Call                                       | Result for each matrix                                      |
| ------------------------------------------ | ----------------------------------------------------------- |
| `a.triangular_solve(&b, options)?`         | Solution with the shape of the right-hand side `b`          |
| `a.cholesky()?`                            | Lower triangular `L` with `A = L Lᴴ`                        |
| `a.qr(factors)?`                           | Reduced `(Q, R)` of shapes `[m, k]` and `[k, n]`            |
| `a.hermitian_eigendecomposition()?`        | Ascending real eigenvalues and eigenvectors as columns      |
| `a.hermitian_eigenvalues()?`               | Ascending real eigenvalues                                  |
| `a.singular_value_decomposition(factors)?` | Reduced `(U, s, Vᴴ)` of shapes `[m, k]`, `[k]` and `[k, n]` |
| `a.singular_values()?`                     | Descending, non-negative real singular values               |
| `a.matrix_norm(norm)?`                     | One real norm                                               |

The `factors` argument selects reduced or full factors, and the table shows the reduced shapes. The `norm` argument
selects the Frobenius, induced 1, induced infinity, spectral or nuclear norm. The `options` of a solve hold the side,
triangle, unit diagonal and transposition. Mention the JAX names `eigh`, `eigvalsh` and `svd` in the documentation so
that readers can find these functions.

Use separate functions when the result count changes, but one operation per factorization. The eigendecomposition and
SVD operations record whether to compute vectors. Keep solver selection and workspace allocation in the backend.

## Solver Strategy

Eager arrays use small kernels in `ryft-core` that favor clarity and accuracy over speed. Use Householder reflections
for QR and Jacobi rotations for the eigendecomposition and SVD. No external library is needed.

Compiled programs use solvers that the [pinned XLA revision][xla-revision] provides for both CPU and GPU. Cholesky and
triangular solves have StableHLO operations. XLA's expansion passes also recognize custom calls named `Qr`,
`ProductOfElementaryHouseholderReflectors` and `Eigh`. XLA has no such target for SVD, so Ryft lowers it to a loop of
one-sided Jacobi rotations after a QR decomposition.

The custom calls were run through Ryft's macOS CPU plugin on 2026-12-21 with random `f64` matrices. GPU execution has
not been tested.

| Factorization          | Shape        | Largest residual entry | Largest orthogonality error | Warm run |
| ---------------------- | ------------ | ---------------------- | --------------------------- | -------- |
| QR                     | `[512, 256]` | 2.6e-15                | 1.9e-15                     | 22 ms    |
| Hermitian eigenproblem | `[512, 512]` | 1.3e-7                 | 1.4e-13                     | 1.1 s    |

The eigendecomposition residual is too large for `f64`. In tests with matrices of size 5 and 64, changing the tolerance
or allowing more iterations did not reduce it, while the eigenvalues were accurate to about 1e-13. XLA [skips small
rotations][eigh-epsilon] using the `f32` epsilon for every data type. Milestone 5 corrects this.

## Shared Contracts

These decisions apply to every operation below.

- **Data Types:** Start with `f32` and `f64`. Reject narrower floating-point types until their computation and result
  types are specified. Define real spectra and conjugation in derivative rules from the start, so that complex inputs
  can follow without changing the API.
- **Shapes:** Require static extents and reject dynamic ones during type inference with a clear diagnostic. Define the
  result for empty matrices per operation.
- **Failures:** Report invalid shapes as errors during type inference. Fill the outputs of a matrix with NaN when its
  factorization fails, and leave the other matrices in the batch intact, as JAX does.
- **Hermitian Inputs:** Cholesky and eigendecomposition average the input with its conjugate transpose, as JAX does by
  default. Their operations then read only the lower triangle. Derivatives follow the same path.
- **Derivatives:** Compute primal outputs in instructions that take no tangents. Otherwise, partial evaluation defers
  the primal result and differentiation through `rematerialize` fails. When a derivative needs vectors, let one
  decomposition supply both the primal output and those vectors.
- **Full Factors:** Reject derivatives of full factors for matrices that are not square. The additional basis vectors
  are arbitrary. JAX rejects the SVD case and needs a general linear solve for tall QR, which is outside this plan.

## Implementation Sequence

### 1. Shared Helpers

- [x] Add a capability that keeps the lower or upper triangle of each matrix, with an optional diagonal offset. Solves,
      Cholesky, QR and the eigendecomposition all need it.
- [x] Add the module, the capability bundle and the shared shape validation. Keep helpers for batched products and
      conjugate transposes private to the module.

### 2. Triangular Solves

- [x] Implement forward and backward substitution for eager arrays. Cover left and right solves, either triangle, unit
      or explicit diagonal, and ordinary, transposed and adjoint systems. Support multiple right-hand sides.
- [x] Lower through [`stablehlo.triangular_solve`][solve]. Verify that unused triangle entries and the stored diagonal
      in unit mode cannot affect the answer. Supply actual ones where a backend reads that diagonal.
- [x] Differentiate both inputs using solves. For `A X = B`, solve `A dX = dB − dA X`. Project the coefficient tangent
      onto the active triangle and clear its diagonal in unit mode.
- [x] Transpose the solve with respect to `B`. Ryft pairs complex values without conjugation, so the transpose of an
      adjoint solve uses the conjugate of `A` with no transposition. StableHLO has no such mode. Stage the conjugation
      of `A` explicitly.
- [x] Batch a mapped right-hand side with shared coefficients as additional columns or rows, so that the coefficients
      are not copied.

### 3. Cholesky

- [x] Factor symmetric or Hermitian positive-definite matrices into a lower triangular factor. Zero the unused triangle
      explicitly, because [`stablehlo.cholesky`][cholesky] leaves it unspecified. Callers can take the conjugate
      transpose for an upper factor.
- [x] Express derivatives with triangular solves and matrix products. Test reconstruction, positive real diagonal,
      ill-conditioned valid inputs and a batch that mixes valid and invalid matrices.

### 4. QR

- [x] Implement reduced and full QR for eager arrays. Verify reconstruction and orthogonality for tall, wide, square,
      empty and rank-deficient matrices.
- [x] Lower through the `Qr` and `ProductOfElementaryHouseholderReflectors` custom calls. For full factors of a tall
      matrix, pad the reflectors with zero columns before forming `Q`.
- [x] Check batches sharded over several devices. In the pinned source, the partitioner keeps the batch sharding of
      Cholesky and triangular solves but replicates these custom calls. Preserve the batch sharding or document the cost
      before moving on, because the eigendecomposition has the same problem.
- [x] Differentiate reduced factors with triangular solves for matrices whose leading `k` columns are linearly
      independent. For wide matrices, differentiate the leading square block and derive the remaining columns of `R`
      from it.

### 5. Hermitian Eigendecomposition

- [x] Implement Jacobi rotations for eager arrays. Verify eigenpair residuals, orthonormal columns and ascending order.
- [x] Lower through the `Eigh` custom call. Add a patch that makes its rotation threshold use the epsilon of the input's
      data type. Until patched artifacts are available, document the limited accuracy for `f64`.
- [ ] Rebuild and verify the native artifacts with the patch through the [upgrade workflow][upgrade], and propose the
      change upstream. Then tighten the tests and remove the documented limitation for `f64`.
- [x] Detect failed convergence in compiled programs. XLA's expansion stops after a fixed number of sweeps and does not
      report whether it converged, so the NaN contract needs an explicit check.
- [x] Add the path that returns only eigenvalues. XLA's expansion updates the eigenvectors in both cases. This path
      saves no measurable work on CPU or CUDA, so no benefit is documented.
- [x] Check derivatives for separated eigenvalues and define behavior at repeated eigenvalues. Compare invariant
      subspaces with projectors when a basis is not unique.

### 6. Singular Value Decomposition

- [x] Implement one-sided Jacobi rotations for eager arrays. Avoid forming `Aᴴ A`, which squares the condition number
      and loses accuracy for small singular values.
- [x] Prototype the compiled path before building on it. This plan first proposed the polar decomposition `A = W H`
      followed by the eigendecomposition of `H`, as [JAX does on TPU][jax-tpu-svd]. Compiled programs now rotate the
      columns directly, after reducing rectangular inputs with QR. The polar route would add several factorizations to
      `Eigh`, inherit its limited accuracy for `f64`, and hide whether it converged. Its speed was not measured.
- [x] Sort singular values in descending order and clamp rounding errors below zero. Test reduced and full factors, wide
      inputs, numerical rank deficiency and clustered spectra. Check `A = U diag(s) Vᴴ` and the orthogonality of both
      factors.
- [x] Add the path that returns only singular values. Skip vector computation where the solver allows it. Compare the
      API and shape rules with [JAX SVD][jax-svd].
- [x] Differentiate singular values and reduced factors on their smooth domains. Document and test the limits at
      repeated or zero singular values.

### 7. Matrix Norms and Muon

- [ ] Compose the Frobenius, induced 1 and infinity norms from reductions. Compute spectral and nuclear norms from
      singular values. Define the empty matrix behavior for each norm.
- [ ] Add `MuonPreconditioning::Spectral` using the largest singular value plus `ε` before Newton–Schulz iteration,
      including when the step count is zero. Check [Optax's normalization][optax] on rectangular and batched inputs.
      Keep [`MuonPreconditioning::Schatten`][muon] as the default, and check that its programs contain no solver.
- [ ] Add a guide chapter with runnable examples. Update the operation inventory and changelogs. List verified platforms
      and the remaining differences from JAX, including pivoted QR and partial spectra.

## Verification

Follow the [operation review workflow][review] for each primitive. It covers transformations, serialization, array IR
values and backend integration. Linear algebra needs the following additional checks.

- [ ] Compare invariant quantities when signs, phases or basis choices can differ. Use finite differences only on smooth
      inputs. Choose tolerances that account for precision, conditioning and matrix size.
- [ ] Compare eager and compiled results in both `f32` and `f64`, and check both against independent reference values.
- [ ] Differentiate each operation inside `rematerialize`, and check batches that share an input.
- [ ] Record compilation time and synchronized warm execution separately for small batches and one large matrix. Run
      each lowering on CPU and CUDA. Mark unavailable hardware as unverified.

## Size Estimate

These estimates count lines of code without blank lines. They extrapolate from `sort`, `dot` and similar operations,
which have about 2.2 lines of tests per line of production code. Documentation includes rustdoc and code comments.

| Work                         | Production | Tests      | Documentation |
| ---------------------------- | ---------: | ---------: | ------------: |
| Shared helpers, integration  |        450 |        600 |           150 |
| Triangular solves            |        900 |      1,850 |           330 |
| Cholesky                     |        480 |      1,100 |           200 |
| QR                           |        830 |      1,650 |           280 |
| Hermitian eigendecomposition |        800 |      1,600 |           290 |
| SVD                          |      1,400 |      2,600 |           400 |
| Norms and Muon               |        330 |        950 |           250 |
| Guide chapter and examples   |          – |          – |           600 |
| **Total**                    |  **5,190** | **10,350** |     **2,500** |

Expect the total of about 18,000 lines to be accurate to within roughly 25%. SVD took about half of its
estimate, with 700 lines of production code, 1,050 of tests and 190 of documentation.

## Follow-Up: Native Solvers

Write a separate plan for LAPACK, cuSOLVER, rocSOLVER or hipSOLVER if measurements show that XLA's solvers limit a real
workload. No comparison with LAPACK has been made, and large matrices on CPU are the most likely reason to need it. That
plan would register native kernels through [Ryft's custom call lowering][calls] and would have to settle packaging,
workspace reuse and asynchronous error handling. Expect at least 5,000 additional lines of production code for CPU and
GPU together.

Complex inputs, narrower data types, dynamic extents and general eigenproblems that are not Hermitian are also outside
this sequence.

[muon]: crates/ryft-optimizers/src/transformations/muon.rs
[bindings]: crates/ryft-mlir/src/dialects/stable_hlo/operations/linear_algebra.rs
[optimizer-value]: crates/ryft-optimizers/src/lib.rs
[sort]: crates/ryft-core/src/operations/sorting.rs
[diagonal]: crates/ryft-core/src/operations/manipulation/diagonal.rs
[xla-revision]: https://github.com/openxla/xla/tree/81e0dbf11b269cffad51cfc546dab6f078249227/xla/hlo/transforms/expanders
[eigh-epsilon]: https://github.com/openxla/xla/blob/81e0dbf11b269cffad51cfc546dab6f078249227/xla/hlo/transforms/expanders/eigh_expander.cc#L130-L132
[solve]: https://openxla.org/stablehlo/spec#triangular_solve
[cholesky]: https://openxla.org/stablehlo/spec#cholesky
[upgrade]: .agents/skills/upgrade-xla/SKILL.md
[jax-svd]: https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.svd.html
[jax-tpu-svd]: https://github.com/jax-ml/jax/blob/f8a234aec66f5a0e65ebab822a4753cce6afd217/jax/_src/tpu/linalg/svd.py
[optax]: https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py#L341-L344
[calls]: crates/ryft-xla/src/operations/custom_call.rs
[review]: .agents/skills/add-or-review-core-operation/SKILL.md
