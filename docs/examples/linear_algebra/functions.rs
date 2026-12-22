// ANCHOR: imports
use ryft::{
    ArrayMemberType, ArrayOperations, FactorKind, ProgramError, TriangleKind,
    TriangularSolveOptions,
};
// ANCHOR_END: imports

// ANCHOR: fit
/// Returns the coefficients `x` that minimize the sum of squared elements of
/// `a x - b`. The columns of `a` must be linearly independent.
fn least_squares<A: ArrayOperations>(a: &A, b: &A) -> Result<A, ProgramError> {
    // Factor `a` into a matrix `q` with orthonormal columns and a square
    // upper triangular matrix `r`.
    let (q, r) = a.qr(FactorKind::Reduced)?;

    // Multiply the transpose of `q` by `b`, and solve `r x = qᵀ b`.
    let projection = q.einsum_with("ij,ik->jk", [b])?;
    let options = TriangularSolveOptions::new(TriangleKind::Upper);
    r.triangular_solve(&projection, options)
}
// ANCHOR_END: fit

// ANCHOR: approximate
/// Returns the matrix of rank 1 that is closest to `a`.
fn rank_one<A: ArrayOperations<Type: ArrayMemberType>>(
    a: &A,
) -> Result<A, ProgramError> {
    // The singular values are in descending order, so the first column of
    // `u` and the first row of `vt` belong to the largest one.
    let (u, s, vt) = a.singular_value_decomposition(FactorKind::Reduced)?;
    let u = u.slice_axis(1, 0, 1, 1)?;
    let s = s.slice_axis(0, 0, 1, 1)?;
    let vt = vt.slice_axis(0, 0, 1, 1)?;
    u.einsum_with("ik,k,kj->ij", [&s, &vt])
}
// ANCHOR_END: approximate
