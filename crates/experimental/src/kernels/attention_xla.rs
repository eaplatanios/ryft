//! Ordinary XLA controls for grouped paged attention and its output projection.

use pretty_assertions::assert_eq;
use ryft_core::macros::check_count;
use ryft_core::{
    Add, ArrayIrType, ArrayType, Broadcast, BroadcastLike, Compare, ComparisonDirection, CompilationTracer,
    ConvertElementType, DataType, Div, DomainTracingContext, Dot, DotDimensionNumbers, Exp, Fill, FillLike, Gather,
    GatherMode, Iota, Maximum, Mul, ParameterProjection, ProgramError, Reduce, ReductionKind, Reshape, Select, Slice,
    Sub, Transpose, TypeError, Typed, Value, ZeroLike,
};
use ryft_xla::{Session, Value as XlaValue};

/// Gathers one page per row and split at each slot. Four query heads share each KV head. The program specializes
/// to the input shapes and reads the live lengths and physical page numbers from the device on each call.
pub(super) fn decode(inputs: Vec<CompilationTracer<Session>>) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let inputs = inputs.project_parameters::<ArrayType>()?;
    let [queries, keys, values, table, lengths] = inputs.as_slice() else {
        return Err(ProgramError::InvalidInputCount { expected: 5, actual: inputs.len() });
    };
    let [rows, heads, width] = dimensions(&queries.r#type(), DataType::BF16, "queries")?;
    let [groups, pages, page_size, channels] = dimensions(&keys.r#type(), DataType::BF16, "keys")?;
    let [batch, splits, slots] = dimensions(&table.r#type(), DataType::U32, "table")?;
    if rows == 0 || groups == 0 || groups.checked_mul(4) != Some(heads) || width != 128 || channels != width {
        return Err(TypeError::invalid("decode requires four width-128 query heads per KV head in every row").into());
    }
    if pages == 0
        || !matches!(page_size, 16 | 32 | 64)
        || dimensions(&values.r#type(), DataType::BF16, "values")? != [groups, pages, page_size, channels]
    {
        return Err(
            TypeError::invalid("decode requires matching key and value pools of 16, 32 or 64-token pages").into()
        );
    }
    if batch != rows
        || splits == 0
        || slots == 0
        || slots > u32::MAX as usize / page_size + 1
        || dimensions(&lengths.r#type(), DataType::U32, "lengths")? != [rows, splits]
    {
        return Err(TypeError::invalid("decode requires matching rows and splits with U32 token offsets").into());
    }

    // Gathering along the pool's page axis leaves the KV group first and inserts the row and split axes.
    // Move the query group ahead of the row so both can be batch axes in each dot.
    let context = queries.domain();
    let query = queries.reshape([rows, groups, 4, width])?.transpose([1, 0, 2, 3])?;
    let counts = lengths.broadcast(ArrayType::new_static(DataType::U32, [rows, splits, page_size]), &[0, 1])?;
    let offsets = context.iota(&counts.r#type(), 2)?;
    let shape = [groups, rows, 4, splits, 1];
    let mut maximum = context.fill(&ArrayType::new_static(DataType::F32, shape), f32::MIN)?;
    let mut normalizer = maximum.zero_like()?;
    let mut weighted = context.fill(&ArrayType::new_static(DataType::F32, [groups, rows, 4, splits, width]), 0f32)?;
    for slot in 0..slots {
        let pages = table.slice_axis(2, slot, slot + 1, 1)?.reshape([rows, splits])?;
        let key = keys.gather_axis(&pages, 1, GatherMode::Clip)?;
        let value = values.gather_axis(&pages, 1, GatherMode::Clip)?;
        let logits = query.dot_with_accumulation_type(
            &key,
            &DotDimensionNumbers::new(vec![3], vec![4], vec![0, 1], vec![0, 1]),
            DataType::F32,
        )?;
        let logits = logits.mul(&logits.fill_like(1f32 / 128f32.sqrt())?)?;

        // Inactive slots can hold NaNs. Mask the logits before reducing and zero padding before the value dot.
        let positions = offsets.add(&offsets.fill_like((slot * page_size) as u32)?)?;
        let live = positions.compare(&counts, ComparisonDirection::LessThan)?;
        let mask = live.broadcast_like(&logits, &[1, 3, 4])?;
        let scores = mask.select(&logits, &logits.fill_like(f32::MIN)?)?;
        let value = live.broadcast_like(&value, &[1, 2, 3])?.select(&value, &value.zero_like()?)?;
        let next = maximum.maximum(&scores.reduce(&[4], ReductionKind::Max)?.reshape(shape)?)?;
        let scale = maximum.sub(&next)?.exp()?;
        let weights = scores.sub(&next)?.exp()?;
        // An empty split starts at the masking sentinel, so exp(score - next) alone would give each lane one.
        let weights = mask.select(&weights, &weights.zero_like()?)?;

        // Batch the product over KV heads, rows and splits. Match the kernels' BF16 rounding within each page.
        let contribution = weights.convert_element_type(DataType::BF16)?.dot_with_accumulation_type(
            &value,
            &DotDimensionNumbers::new(vec![4], vec![3], vec![0, 1, 3], vec![0, 1, 2]),
            DataType::F32,
        )?;
        weighted = weighted.mul(&scale)?.add(&contribution.transpose([0, 1, 3, 2, 4])?)?;
        normalizer = normalizer.mul(&scale)?.add(&weights.reduce(&[4], ReductionKind::Sum)?.reshape(shape)?)?;
        maximum = next;
    }
    let reference = maximum.reduce(&[3], ReductionKind::Max)?.reshape([groups, rows, 4, 1, 1])?;
    let scale = maximum.sub(&reference)?.exp()?;
    let numerator = weighted.mul(&scale)?.reduce(&[3], ReductionKind::Sum)?;
    let denominator = normalizer.mul(&scale)?.reduce(&[3], ReductionKind::Sum)?;
    let output = numerator.div(&denominator.maximum(&denominator.fill_like(1f32)?)?)?;
    let output = output.transpose([1, 0, 2, 3])?.reshape([rows, heads, width])?;
    Ok(vec![output.convert_element_type(DataType::BF16)?.into_value()])
}

/// Projects the rounded attention output with Inkling 2's weight layout and result type. Both controls receive
/// the prepared BF16 weights, so neither measures conversion of the master weights.
pub(super) fn project(
    inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let inputs = inputs.project_parameters::<ArrayType>()?;
    let [attention, weights] = inputs.as_slice() else {
        return Err(ProgramError::InvalidInputCount { expected: 2, actual: inputs.len() });
    };
    let [rows, heads, width] = dimensions(&attention.r#type(), DataType::BF16, "attention")?;
    let [hidden, channels] = dimensions(&weights.r#type(), DataType::BF16, "output weights")?;
    if rows == 0 || heads == 0 || width != 128 || hidden == 0 || heads.checked_mul(width) != Some(channels) {
        return Err(TypeError::invalid(
            "projection requires non-empty arrays, width-128 attention heads and one weight column per channel",
        )
        .into());
    }
    let attention = attention.reshape([rows, channels])?;
    let dimensions = DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]);
    let output = attention.dot_with_accumulation_type(weights, &dimensions, DataType::BF16)?;
    Ok(vec![output.into_value()])
}

/// Stages attention and projection together so XLA can optimize across the boundary.
pub(super) fn decode_and_project(
    mut inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    check_count!("input", inputs, 6, ProgramError);
    let weights = inputs.pop().unwrap();
    let mut projection_inputs = decode(inputs)?;
    projection_inputs.push(weights);
    project(projection_inputs)
}

/// Checks an input's element type and static rank before using its dimensions.
fn dimensions<const N: usize>(input: &ArrayType, data_type: DataType, name: &str) -> Result<[usize; N], ProgramError> {
    if input.data_type() == data_type
        && let Some(shape) = input.static_dimensions()
        && let Ok(dimensions) = shape.try_into()
    {
        return Ok(dimensions);
    }
    Err(TypeError::invalid(format!("expected a static rank-{N} `{data_type}` array for {name}")).into())
}

#[test]
fn test_decode() {
    let inputs = vec![
        ArrayType::new_static(DataType::BF16, [2, 12, 128]),
        ArrayType::new_static(DataType::BF16, [3, 7, 16, 128]),
        ArrayType::new_static(DataType::BF16, [3, 7, 16, 128]),
        ArrayType::new_static(DataType::U32, [2, 3, 4]),
        ArrayType::new_static(DataType::U32, [2, 3]),
    ];
    let trace = |types: Vec<ArrayType>| {
        let types = types.into_iter().map(ArrayIrType::Array).collect::<Vec<_>>();
        DomainTracingContext::<Session, XlaValue>::trace(decode, types).map(|(outputs, _)| outputs)
    };
    assert_eq!(trace(inputs.clone()), Ok(vec![ArrayIrType::Array(inputs[0].clone())]));
    assert_eq!(trace(vec![]), Err(ProgramError::InvalidInputCount { expected: 5, actual: 0 }));

    // Equal element counts alone do not assure matching groups, page layout or row ownership.
    let table_error = "decode requires matching rows and splits with U32 token offsets";
    for (index, replacement, message) in [
        (
            0,
            ArrayType::new_static(DataType::BF16, [2, 8, 128]),
            "decode requires four width-128 query heads per KV head in every row",
        ),
        (
            2,
            ArrayType::new_static(DataType::BF16, [3, 16, 7, 128]),
            "decode requires matching key and value pools of 16, 32 or 64-token pages",
        ),
        (3, ArrayType::new_static(DataType::U32, [2, 3, 0]), table_error),
        (3, ArrayType::new_static(DataType::U32, [2, 3, u32::MAX as usize / 16 + 2]), table_error),
        (4, ArrayType::new_static(DataType::U32, [3, 2]), table_error),
        (4, ArrayType::new_static(DataType::I32, [2, 3]), "expected a static rank-2 `u32` array for lengths"),
    ] {
        let mut invalid = inputs.clone();
        invalid[index] = replacement;
        assert_eq!(trace(invalid), Err(ProgramError::Type(TypeError::invalid(message))));
    }
}

#[test]
fn test_project() {
    let trace = |weights| {
        let attention = ArrayType::new_static(DataType::BF16, [2, 8, 128]);
        let inputs = vec![ArrayIrType::Array(attention), ArrayIrType::Array(weights)];
        DomainTracingContext::<Session, XlaValue>::trace(project, inputs).map(|(outputs, _)| outputs)
    };
    let weights = ArrayType::new_static(DataType::BF16, [17, 1024]);
    assert_eq!(trace(weights), Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [2, 17]))]));
    assert_eq!(project(vec![]).unwrap_err(), ProgramError::InvalidInputCount { expected: 2, actual: 0 });
    for shape in [[1024, 17], [0, 1024]] {
        assert_eq!(
            trace(ArrayType::new_static(DataType::BF16, shape)),
            Err(ProgramError::Type(TypeError::invalid(
                "projection requires non-empty arrays, width-128 attention heads and one weight column per channel",
            ))),
        );
    }
    assert_eq!(
        trace(ArrayType::new_static(DataType::F32, [17, 1024])),
        Err(ProgramError::Type(TypeError::invalid("expected a static rank-2 `bf16` array for output weights"))),
    );
}

#[test]
fn test_decode_and_project() {
    // Match the release projection dimensions while using the paged decoder's four heads per KV head.
    let inputs = vec![
        ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [1, 24, 128])),
        ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [6, 3, 16, 128])),
        ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [6, 3, 16, 128])),
        ArrayIrType::Array(ArrayType::new_static(DataType::U32, [1, 2, 2])),
        ArrayIrType::Array(ArrayType::new_static(DataType::U32, [1, 2])),
        ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [2304, 3072])),
    ];
    let (outputs, program) = DomainTracingContext::<Session, XlaValue>::trace(decode_and_project, inputs).unwrap();
    assert_eq!(outputs, vec![ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [1, 2304]))]);
    assert!(program.effects().is_pure());
    assert_eq!(decode_and_project(vec![]).unwrap_err(), ProgramError::InvalidInputCount { expected: 6, actual: 0 });
}
