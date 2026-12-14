//! The ordinary XLA baseline for grouped paged attention. XLA chooses its own fusions for these array operations.

use ryft_core::{
    Add, ArrayType, Broadcast, BroadcastLike, Compare, ComparisonDirection, CompilationTracer, ConvertElementType,
    DataType, Div, Dot, DotDimensionNumbers, Exp, Fill, FillLike, Gather, GatherMode, Iota, Max, Mul, ProgramError,
    Reduce, ReductionKind, Reshape, Select, Slice, Sub, Transpose, Typed, Value, ValueProjection, ZeroLike,
};
use ryft_xla::Session;

/// Matches the two-split fixture. Each slot gathers one page per split and updates all eight groups of four heads.
/// Lengths and physical page indices are device inputs, so the staged program can handle every sample of one size.
pub(super) fn decode(inputs: Vec<CompilationTracer<Session>>) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let inputs = inputs
        .into_iter()
        .map(ValueProjection::<ArrayType>::into_projected)
        .collect::<Result<Vec<_>, _>>()?;
    let [queries, keys, values, table, lengths] = inputs.as_slice() else {
        return Err(ProgramError::InvalidInputCount { expected: 5, actual: inputs.len() });
    };
    let page_size = keys.r#type().static_dimensions().unwrap()[2];
    let context = queries.domain();
    let query = queries.reshape([8, 4, 128])?;
    let lengths = lengths.reshape([2])?;
    let counts = lengths.broadcast(ArrayType::new_static(DataType::U32, [2, page_size]), &[0])?;
    let offsets = context.iota(&counts.r#type(), 1)?;
    let mut maximum = context.fill(&ArrayType::new_static(DataType::F32, [8, 4, 2, 1]), f32::MIN)?;
    let mut normalizer = maximum.zero_like()?;
    let mut weighted = context.fill(&ArrayType::new_static(DataType::F32, [8, 4, 2, 128]), 0f32)?;
    for slot in 0..2 {
        let pages = table.slice_axis(2, slot, slot + 1, 1)?.reshape([2])?;
        let key = keys.gather_axis(&pages, 1, GatherMode::Clip)?;
        let value = values.gather_axis(&pages, 1, GatherMode::Clip)?;
        let logits = query.dot_with_accumulation_type(
            &key,
            &DotDimensionNumbers::new(vec![2], vec![3], vec![0], vec![0]),
            DataType::F32,
        )?;
        let logits = logits.mul(&logits.fill_like(1f32 / 128f32.sqrt())?)?;

        // Inactive slots can hold NaNs. Mask the logits before reducing and zero padding before the value dot.
        let positions = offsets.add(&offsets.fill_like((slot * page_size) as u32)?)?;
        let live = positions.compare(&counts, ComparisonDirection::LessThan)?;
        let mask = live.broadcast_like(&logits, &[2, 3])?;
        let scores = mask.select(&logits, &logits.fill_like(f32::MIN)?)?;
        let value = live.broadcast_like(&value, &[1, 2])?.select(&value, &value.zero_like()?)?;
        let next = maximum.max(&scores.reduce(&[3], ReductionKind::Max)?.reshape([8, 4, 2, 1])?)?;
        let scale = maximum.sub(&next)?.exp()?;
        let weights = scores.sub(&next)?.exp()?;
        // An empty split starts at the masking sentinel, so exp(score - next) alone would give each lane one.
        let weights = mask.select(&weights, &weights.zero_like()?)?;

        // Batch the product over KV heads and splits. Match the kernels' BF16 rounding within each page.
        let contribution = weights.convert_element_type(DataType::BF16)?.dot_with_accumulation_type(
            &value,
            &DotDimensionNumbers::new(vec![3], vec![2], vec![0, 2], vec![0, 1]),
            DataType::F32,
        )?;
        weighted = weighted.mul(&scale)?.add(&contribution.transpose([0, 2, 1, 3])?)?;
        normalizer = normalizer.mul(&scale)?.add(&weights.reduce(&[3], ReductionKind::Sum)?.reshape([8, 4, 2, 1])?)?;
        maximum = next;
    }
    let scale = maximum.sub(&maximum.reduce(&[2], ReductionKind::Max)?.reshape([8, 4, 1, 1])?)?.exp()?;
    let numerator = weighted.mul(&scale)?.reduce(&[2], ReductionKind::Sum)?;
    let denominator = normalizer.mul(&scale)?.reduce(&[2], ReductionKind::Sum)?;
    let output = numerator.div(&denominator.max(&denominator.fill_like(1f32)?)?)?;
    Ok(vec![output.reshape([1, 32, 128])?.convert_element_type(DataType::BF16)?.into_value()])
}
