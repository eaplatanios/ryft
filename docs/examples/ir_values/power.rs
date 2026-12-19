// ANCHOR: power
/// Computes the mean power of one signal, its energy divided by the number
/// of samples.
fn mean_power<V: ArrayIrOperations + Mul + Reduce>(
    samples: V,
) -> Result<V, ProgramError> {
    // Read the number of samples as a dimension and convert it to a scalar
    // array, so that it can take part in arithmetic.
    let count = samples.dimension_size(0)?.to_scalar()?;
    let count = count.convert_element_type(DataType::F32)?;
    Ok(energy(samples)? / count)
}
// ANCHOR_END: power
