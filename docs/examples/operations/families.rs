// ANCHOR: imports
use ryft::{ArrayOperations, DataType, ProgramError, SortDirection};
// ANCHOR_END: imports

// ANCHOR: families
/// Applies operations of each family to three samples and to a matrix with
/// two rows, and returns every result with a label.
fn families<A: ArrayOperations>(
    samples: &A,
    matrix: &A,
) -> Result<Vec<(&'static str, A)>, ProgramError> {
    let zero = samples.zero_like()?;
    let one = samples.one_like()?;
    let half = samples.fill_like(0.5f32)?;

    // Elementwise arithmetic, math functions, rounding and extrema.
    let arithmetic = samples.sub(&one)?.abs()?;
    let tanh = samples.tanh()?;
    let rounded = samples.sub(&half)?.round()?;
    let clamped = samples.clamp(&samples.fill_like(-1.0f32)?, &one)?;

    // Comparison, logical operations and elementwise selection.
    let positive = samples.greater_than(&zero)?;
    let negative = samples.less_than(&zero)?;
    let nonzero = positive.or(&negative)?;
    let relu = positive.select(samples, &zero)?;

    // Reductions, scans along an axis, sorting and normalization.
    let row_sums = matrix.sum(&[1])?;
    let row_argmax = matrix.argmax(1)?;
    let running = samples.cumulative_sum(0)?;
    let sorted = A::sort(&[samples.clone()], 0, SortDirection::Descending)?;
    let softmax = samples.softmax(0)?;

    // Linear algebra.
    let product = A::einsum("ij,j->i", [matrix, samples])?;

    // Shape manipulation.
    let transposed = matrix.transpose([1, 0])?;
    let stacked = A::concatenate([samples, &relu], 0)?;
    let first_row = A::slice(matrix, &[0, 0], &[1, 3], &[1, 1])?;

    // Constants and data type conversions.
    let positions = samples.iota_like(0, DataType::I32)?;
    let integers = samples.convert_element_type(DataType::I32)?;

    Ok(vec![
        ("abs(x - 1)", arithmetic),
        ("tanh(x)", tanh),
        ("round(x - 0.5)", rounded),
        ("clamp(x, -1, 1)", clamped),
        ("x > 0", positive),
        ("x > 0 or x < 0", nonzero),
        ("select(x > 0, x, 0)", relu),
        ("row sums", row_sums),
        ("row argmax", row_argmax),
        ("cumulative sum", running),
        ("sorted", sorted[0].clone()),
        ("softmax(x)", softmax),
        ("matrix x", product),
        ("transpose", transposed),
        ("concatenate", stacked),
        ("first row", first_row),
        ("positions", positions),
        ("as i32", integers),
    ])
}
// ANCHOR_END: families
