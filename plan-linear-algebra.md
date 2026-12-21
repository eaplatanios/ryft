# Linear Algebra in Ryft

Add triangular solves, Cholesky, QR, Hermitian eigendecomposition and singular value decomposition (SVD) to `ryft-core`.
Ship each operation with eager execution, program transformations and compiled CPU execution through `ryft-xla`. Finish
with matrix norms and an SVD-based spectral preconditioner for [Muon][muon]. Users who want a fixed number of matrix
products can continue to use Schatten preconditioning.

Start with triangular solves. They support the derivatives of Cholesky and QR, and [Ryft's StableHLO bindings][bindings]
already cover both triangular solves and Cholesky. Resolve the backend strategy for the remaining factorizations before
committing to a native dependency.

## Public API

Group the new capabilities in `ryft_core::operations::linear_algebra`. Expose them individually and through a
`LinearAlgebraOperations` bundle in the existing facades. Follow [`Dot`][dot] for primitives and [`Softmax`][softmax]
for compositions. Keep `Dot` and `Einsum` in their current modules. Use ordinary Ryft arrays for matrices, factors and
spectra.

Use separate modules for triangular solves, Cholesky, QR, Hermitian eigendecomposition, SVD and norms. Mirror primitive
lowerings under `ryft-xla/src/operations`.

For a matrix `A` of shape `[..., m, n]`, let `k = min(m, n)`. Leading axes index independent matrices. A superscript `ᴴ`
denotes the conjugate transpose. Cholesky and Hermitian eigendecomposition require square inputs.

| Call                               | Default result for each matrix                              |
| ---------------------------------- | ----------------------------------------------------------- |
| `a.triangular_solve(&b, options)?` | Solution with the shape of the right-hand side `b`          |
| `a.cholesky()?`                    | Lower triangular `L` with `A = L Lᴴ`                        |
| `a.qr()?`                          | Reduced `(Q, R)` of shapes `[m, k]` and `[k, n]`            |
| `a.eigh()?`                        | Ascending real eigenvalues and eigenvectors as columns      |
| `a.eigvalsh()?`                    | Ascending real eigenvalues                                  |
| `a.svd()?`                         | Reduced `(U, s, Vᴴ)` of shapes `[m, k]`, `[k]` and `[k, n]` |
| `a.singular_values()?`             | Descending, non-negative real singular values               |
| `a.spectral_norm()?`               | Largest singular value                                      |

Use separate functions when the result count changes. Give callers typed options for the side, triangle and transpose of
a solve and the choice of reduced or full factors. Keep solver selection and workspace allocation in the backend.

## Implementation Sequence

### 1. Establish the Matrix Contracts

- [ ] Specify shape inference, batch compatibility, supported layouts and the handling of empty matrices. Start with
      static matrix axes. Preserve leading dynamic extents where the backend supports them. Reject unsupported extents
      during validation and test the diagnostic before adding broader support.
- [ ] Start with `f32` and `f64`. Specify real outputs for complex spectra, conjugation in derivative rules and the
      computation and result types for narrow floating-point inputs. Record support per operation and backend.
- [ ] Define what callers can rely on for invalid shapes, singular inputs, failed convergence and non-finite values.
      Separate errors that type inference can detect from failures specific to one batch element at execution time.
- [ ] Prototype a batched rectangular factorization on the pinned CPU backend. Compare an established Rust library for
      eager arrays and LAPACK for compiled CPU execution. Measure accuracy, layout conversions, memory, build cost and
      licensing requirements before choosing dependencies.

### 2. Triangular Solves

- [ ] Implement forward and backward substitution for eager arrays. Cover left and right solves, either triangle, unit
      or explicit diagonal, and ordinary, transposed and adjoint systems. Support multiple right-hand sides.
- [ ] Lower through [`stablehlo.triangular_solve`][solve]. If Ryft promises to ignore the stored diagonal in unit mode,
      supply actual ones to the backend. Verify that unused triangle entries cannot affect the answer.
- [ ] Differentiate both inputs using solves. For `A X = B`, solve `A dX = dB − dA X`. Project the coefficient gradient
      onto the active triangle and clear the diagonal in unit mode. Check residuals and adjoint identities for each
      orientation, including a mapped right-hand side with shared coefficients.

### 3. Cholesky

- [ ] Factor symmetric or Hermitian positive-definite matrices. Provide lower and upper output and zero the unused
      triangle explicitly. [`stablehlo.cholesky`][cholesky] leaves that triangle unspecified and requires a valid input.
- [ ] Express derivatives with triangular solves and matrix products. Test reconstruction, positive real diagonal, the
      unused triangle, ill-conditioned valid inputs and the agreed behavior outside the domain.

### 4. QR

- [ ] Implement reduced and complete QR using stable Householder transformations. Verify reconstruction and
      orthogonality for tall, wide, square, empty and rank-deficient matrices.
- [ ] Compare the pinned XLA decomposition with native solver calls. Check output layout, workspace ownership,
      per-matrix failure reporting and the cost of a batch of small matrices.
- [ ] Use triangular solves for derivatives where the factors are locally unique after fixing signs or phases. Specify
      the supported ranks and shapes. Test the behavior for non-unique bases and complete factors.

### 5. Hermitian Eigendecomposition

- [ ] Support real symmetric and complex Hermitian inputs. Define which triangle supplies the input and whether the
      frontend symmetrizes it. Keep that choice consistent in the derivative and on every backend.
- [ ] Check the [OpenXLA eigendecomposition expander][eigh] against Ryft's pinned revision and compare it with native
      solvers. Verify eigenpair residuals, orthonormal columns, sorting and the eigenvalues-only path.
- [ ] Check derivatives for separated eigenvalues and define behavior at repeated eigenvalues. Compare invariant
      subspaces with projectors when a basis is non-unique. Track general non-symmetric eigenproblems separately.

### 6. Singular Value Decomposition

- [ ] Use a direct SVD algorithm. Forming `Aᴴ A` squares the condition number and loses accuracy for small singular
      values. Test reduced and full factors, descending order, wide inputs, numerical rank deficiency and clustered
      spectra. Check `A = U diag(s) Vᴴ` and the orthogonality of both factors.
- [ ] Provide a singular-values-only path. Check that ordinary forward execution skips vector computation when the
      solver allows it. For differentiation, obtain the vectors needed by the derivative without running two full
      decompositions. Compare the API and shape rules with [JAX SVD][jax-svd].
- [ ] Implement derivatives of singular values and reduced factors on their smooth domains. Document the limits at
      repeated or zero singular values and for arbitrary complement bases in full factors. Test those cases directly.

### 7. Matrix Norms and Muon

- [ ] Compose the Frobenius, induced 1 and infinity norms from reductions. Compute spectral and nuclear norms from
      singular values. Return one real value per matrix. Define the empty-matrix behavior for each norm.
- [ ] Add `MuonPreconditioning::Spectral` using the largest singular value plus `ε` before Newton–Schulz iteration,
      including when the step count is zero. Check [Optax's normalization][optax] on rectangular and batched inputs.
      Keep [`MuonPreconditioning::Schatten`][muon] independent of solver availability, including the default Frobenius
      normalization at `gram_iterations = 0`.

### 8. Accelerated Solvers and Broader Coverage

- [ ] Compare cuSOLVER on CUDA and rocSOLVER or hipSOLVER on ROCm with the portable implementations where available. Use
      [Ryft's existing custom call lowering][calls] for registered kernels. Keep eager execution independent of the XLA
      runtime. Verify registration, buffer lifetimes, workspace reuse and asynchronous error handling.
- [ ] Exercise complex inputs, supported dynamic matrix axes, low-precision promotion and distributed placements on each
      target. Preserve batch sharding. Make any replication of matrix axes explicit and measure its cost.
- [ ] Publish the support matrix and remaining gaps. Mark unavailable hardware as unverified and distinguish backend
      limitations from mathematical restrictions on derivatives.

## Verification for Each Milestone

Follow the [operation review workflow][review] for each primitive. Use the [array operation families][arrays] and [XLA
dispatch][xla] to trace integration. A milestone is ready when it meets the following checks.

- [ ] Cover type inference, eager evaluation, tracing, replay, reference discharge, partial evaluation, serialization
      and array IR projection. Verify both successful and rejected shapes, placements and element types.
- [ ] Check batching against independent slices, including nested mapping and shared inputs. Test forward and reverse
      mode, transposition, zero tangents and higher derivatives where defined. Use finite differences only on smooth
      inputs. Compare invariant quantities when signs, phases or basis choices can differ.
- [ ] Check lowered programs and execute them on the intended backend. Compare with independent numerical references
      using tolerances that account for precision, conditioning and matrix size.
- [ ] Measure compilation separately from synchronized warm execution. Cover individual and batched matrices, square and
      rectangular shapes, values-only calls and differentiated calls. Record peak workspace, layout conversions and any
      host transfers alongside latency.
- [ ] Update examples and public documentation. Run the affected core and backend suites, doctests and downstream
      checks. When changing a trait contract consumed by derives, include the macro integration tests.

## Effort and Decision Points

These cumulative estimates assume one engineer and access to the target hardware. Revisit them after the CPU solver
prototype and the first accelerator integration. Packaging and testing native solvers across platforms carry the most
uncertainty.

| Milestone                                     | Estimated effort |
| --------------------------------------------- | ---------------- |
| Matrix contracts, triangular solves, Cholesky | 2–3 weeks        |
| QR and Hermitian eigendecomposition           | 4–7 weeks        |
| SVD, matrix norms and Muon integration        | 6–11 weeks       |
| Optimized CPU, CUDA and ROCm coverage         | 9–16 weeks       |

[muon]: crates/ryft-optimizers/src/transformations/muon.rs
[bindings]: crates/ryft-mlir/src/dialects/stable_hlo/operations/linear_algebra.rs
[dot]: crates/ryft-core/src/operations/dot.rs
[softmax]: crates/ryft-core/src/operations/softmax.rs
[solve]: https://openxla.org/stablehlo/spec#triangular_solve
[cholesky]: https://openxla.org/stablehlo/spec#cholesky
[eigh]: https://github.com/openxla/xla/blob/main/xla/hlo/transforms/expanders/eigh_expander.cc
[jax-svd]: https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.svd.html
[optax]: https://github.com/google-deepmind/optax/blob/main/optax/contrib/_muon.py#L314-L317
[calls]: crates/ryft-xla/src/operations/custom_call.rs
[review]: .agents/skills/add-or-review-core-operation/SKILL.md
[arrays]: crates/ryft-core/src/arrays/operations.rs
[xla]: crates/ryft-xla/src/operations/mod.rs
