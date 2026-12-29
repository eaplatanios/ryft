//! Region inputs and assignments of staged loops and conditions.

use pretty_assertions::assert_eq;
use ryft_macros::kernel;

use core_alias::{
    ADD_OPERATION_NAME, Array, ArrayElement, ArrayType, DOT_OPERATION_NAME, DataType, DifferentiationError, Operation,
    PartialEvaluationOutput, ProgramError, TypeError, Typed, WHILE_OPERATION_NAME, bf16,
};
use kernels_alias::{
    ASYNC_COPY_OPERATION_NAME, KernelDefinition, KernelError, KernelInitializationError, KernelMemoryError, KernelRead,
    SCRATCH_OPERATION_NAME, WAIT_OPERATION_NAME,
};
use ryft::xla::trace_with_context;

/// The attribute resolves this path from the generated definition module.
const MATRIX_UNROLL: usize = 2;

#[test]
fn test_kernel_partially_unrolled_matmul() {
    /// Start with the first product. The five remaining tiles form two pairs and a final half-full tile.
    #[kernel(crate = "kernels_alias")]
    fn matmul(
        #[input(data_type = F32, rank = 2)] left: &Array,
        #[input(data_type = F32, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
    ) {
        let lhs = left.tiles([2, 2]).pad(0.0);
        let rhs = right.tiles([2, 2]).pad(0.0);
        let mut total = lhs.load([0, 0]).dot(rhs.load([0, 0]));
        #[unroll(self::MATRIX_UNROLL)]
        for k in 1..left.shape()[1].div_ceil(2) {
            total += lhs.load([0, k]).dot(rhs.load([k, 0]));
        }
        output.store(total);
    }

    let values = (1..=11).map(|value| value as f32).collect::<Vec<_>>();
    let left = Array::matrix(2, 11, [values.clone(), vec![1.0; 11]].concat()).unwrap();
    let right = Array::matrix(11, 2, values.into_iter().flat_map(|value| [1.0, value]).collect()).unwrap();
    let definition = matmul::definition(&left.r#type(), &right.r#type()).unwrap();
    definition.verify().unwrap();
    let loops = definition.body().instructions().iter().filter(|op| op.operation().name() == WHILE_OPERATION_NAME);
    assert_eq!(loops.count(), 2);
    assert_eq!(matmul(&left, &right), Ok(Array::matrix(2, 2, vec![66.0f32, 506.0, 11.0, 66.0]).unwrap()));
}

/// Append each index as a digit so that both the absolute index and the order of updates are observable.
#[kernel(inline, crate = "kernels_alias")]
fn append<const FACTOR: usize>(input: &Array) -> Array {
    let mut value = input;
    #[unroll(FACTOR)]
    for digit in 2..7 {
        value = value * 10i64 + digit;
    }
    value
}

#[test]
fn test_kernel_partially_unrolled_inline() {
    /// A factor supplied by the caller also specializes the staged loop inside the helper.
    #[kernel(crate = "kernels_alias")]
    fn digits<const FACTOR: usize>(#[inout(data_type = I64, rank = 0)] value: &mut Array) {
        value.store(append::<FACTOR, _, _>(value.load()));
        // A reference keeps its identity across the groups and the tail. Its writes still have to take effect.
        #[unroll(FACTOR)]
        for digit in 7..10 {
            value.store(value.load() * 10i64 + digit);
        }
    }

    let initial = Array::scalar(1i64).unwrap();
    assert_eq!(digits::<2, _>(&initial), Ok(Array::scalar(123456789i64).unwrap()));
    assert_eq!(
        digits::definition::<0>(&initial.r#type()).unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid("kernel loop unroll factor must be positive"))),
    );
}

/// Maximum number of rows in a weighted sum. The definition resolves this path from inside the attribute.
const MAX_ROWS: usize = 8;

/// Accumulate with a different weight per row so that swapping tiles is observable.
#[kernel(inline, crate = "kernels_alias")]
fn accumulate(total: &Array, row: &Array, weight: &Array) -> Array {
    total + (row as f32) * weight
}

/// Processes the same rows with direct reads, one scratch tile or two alternating tiles.
#[kernel(crate = "kernels_alias")]
fn weighted_sum<T: ArrayElement, const MODE: usize>(
    #[input(data_type = T, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[1]])] output: &mut Array,
) {
    let mut total = zeros::<f32>([input.shape()[1]]);
    #[specialize]
    if MODE == 2 {
        #[pipeline(self::MAX_ROWS)]
        for (i, tile) in input {
            total = accumulate(total, tile, scalar::<f32>(i + 1));
        }
    } else if MODE == 1 {
        let slot = scratch_aligned::<T>([input.shape()[1]], 16);
        #[unroll]
        for i in 0..input.shape()[0] {
            input.index(0, i).copy_to(slot).wait();
            total = accumulate(total, slot.load(), scalar::<f32>(i + 1));
        }
    } else {
        #[unroll]
        for i in 0..input.shape()[0] {
            total = accumulate(total, input.index(0, i).load(), scalar::<f32>(i + 1));
        }
    }
    output.store(total);
}

#[test]
fn test_kernel_tile_pipeline() {
    /// Compare every buffering choice with the host result, then replay the restored pipeline.
    fn check<T: ArrayElement>(input: Array, expected: &Array, rows: usize) {
        let definition = weighted_sum::definition::<T, 2>(&input.r#type()).unwrap();
        definition.verify().unwrap();
        let count = |name| definition.body().instructions().iter().filter(|op| op.operation().name() == name).count();
        assert_eq!(count(SCRATCH_OPERATION_NAME), rows.min(2));
        assert_eq!(count(ASYNC_COPY_OPERATION_NAME), rows);
        assert_eq!(count(WAIT_OPERATION_NAME), rows);
        let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(weighted_sum::<T, 0, _>(&input).unwrap(), *expected);
        assert_eq!(weighted_sum::<T, 1, _>(&input).unwrap(), *expected);
        assert_eq!(weighted_sum::<T, 2, _>(&input).unwrap(), *expected);
        assert_eq!(restored.interpret(vec![input], 1).unwrap(), std::slice::from_ref(expected));
    }

    for rows in [0, 1, 2, 3, 7, MAX_ROWS] {
        let values = (0..rows * 4).map(|i| i as f32).collect::<Vec<_>>();
        let mut expected = vec![0.0f32; 4];
        for (i, row) in values.as_chunks::<4>().0.iter().enumerate() {
            for (total, value) in expected.iter_mut().zip(row) {
                *total += value * (i + 1) as f32;
            }
        }
        let expected = Array::vector(expected).unwrap();
        let narrow = values.iter().copied().map(bf16::from_f32).collect();
        check::<f32>(Array::matrix(rows, 4, values).unwrap(), &expected, rows);
        check::<bf16>(Array::matrix(rows, 4, narrow).unwrap(), &expected, rows);
    }
    let too_many = ArrayType::new_static(DataType::F32, [MAX_ROWS + 1, 4]);
    assert_eq!(
        weighted_sum::definition::<f32, 2>(&too_many).unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel tile pipeline requires 9 tiles but its bound is 8",
        ))),
    );
}

#[test]
fn test_kernel_tile_pipeline_chunks() {
    #[kernel(crate = "kernels_alias")]
    fn product<const STAGES: usize, const RESULTS: usize>(
        #[input(data_type = F32, rank = 2)] a: &Array,
        #[input(data_type = F32, rank = 2)] b: &Array,
        #[output(data_type = F32, shape = [2, 1])] output: &mut Array,
    ) {
        let mut sum = zeros::<f32>([2, 1]);
        #[pipeline(4, stages = STAGES, results = RESULTS)]
        for (_, (x, y)) in (a.chunks(1, 2), b.chunks(0, 2)) {
            let partial = x.dot::<f32>(y);
            sum += partial;
        }
        output.store(sum);
    }

    let a = Array::matrix(2, 8, (1..=16).map(|x| x as f32).collect::<Vec<_>>()).unwrap();
    let b = Array::matrix(8, 1, vec![1.0f32, -1.0, 2.0, 3.0, 1.0, 2.0, 1.0, 2.0]).unwrap();
    let definition = product::definition::<3, 2>(&a.r#type(), &b.r#type()).unwrap();
    let operations = definition.body().instructions().iter().map(|op| op.operation().name()).collect::<Vec<_>>();
    for (name, count) in [(SCRATCH_OPERATION_NAME, 6), (ASYNC_COPY_OPERATION_NAME, 8), (WAIT_OPERATION_NAME, 8)] {
        assert_eq!(operations.iter().filter(|&&operation| operation == name).count(), count);
    }
    let first_wait = operations.iter().position(|&op| op == WAIT_OPERATION_NAME).unwrap();
    assert_eq!(operations[..first_wait].iter().filter(|&&op| op == ASYNC_COPY_OPERATION_NAME).count(), 6);
    let compute = operations
        .iter()
        .copied()
        .filter(|&name| name == DOT_OPERATION_NAME || name == ADD_OPERATION_NAME)
        .collect::<Vec<_>>();
    let (dot, add) = (DOT_OPERATION_NAME, ADD_OPERATION_NAME);
    assert_eq!(compute, [dot, dot, add, dot, add, dot, add, add]);
    let expected = Array::matrix(2, 1, vec![57.0f32, 145.0]).unwrap();
    assert_eq!(product::<3, 2, _>(&a, &b), Ok(expected.clone()));
    assert_eq!(product::<1, 5, _>(&a, &b), Ok(expected.clone()));
    assert_eq!(product::<3, 1, _>(&a, &b), Ok(expected));
    assert!(product::definition::<3, 0>(&a.r#type(), &b.r#type()).is_err());
    for k in [0, 5, 6, 10] {
        let invalid = ArrayType::new_static(DataType::F32, [k, 1]);
        assert!(product::definition::<3, 2>(&a.r#type(), &invalid).is_err());
    }
}

#[test]
fn test_kernel_tile_pipeline_groups() {
    #[kernel(crate = "kernels_alias")]
    fn combine(
        #[input(data_type = I32, rank = 2)] rows: &Array,
        #[input(data_type = I32, rank = 1)] weights: &Array,
        #[output(data_type = I32, shape = [2])] output: &mut Array,
    ) {
        let mut total = zeros::<i32>([2]);
        #[pipeline(3)]
        for (_, (row, weight)) in (rows, weights.chunks(0, 2)) {
            total += row * weight;
        }
        #[pipeline(3, results = 2)]
        for (_, pair) in weights.chunks(0, 2) {
            let square = pair * pair;
            total -= square;
        }
        output.store(total);
    }

    let rows = Array::matrix(3, 2, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
    let weights = Array::vector(vec![1i32, 2, 2, 3, 3, 4]).unwrap();
    assert_eq!(combine(&rows, &weights), Ok(Array::vector(vec![8i32, 11]).unwrap()));
}

#[test]
fn test_kernel_tile_pipeline_group_loop() {
    #[kernel(crate = "kernels_alias")]
    fn combine(
        #[input(data_type = I32, rank = 1)] a: &Array,
        #[input(data_type = I32, rank = 1)] b: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut total = 0i32;
        #[pipeline(8, window = 3, stages = 2)]
        for (_, (x, y)) in (a, b) {
            total += x * y;
        }
        output.store(total);
    }

    let a = Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap();
    let b = Array::vector(vec![5i32, 4, 3, 2, 1]).unwrap();
    assert_eq!(combine(&a, &b), Ok(Array::scalar(35i32).unwrap()));
    let empty = Array::vector(Vec::<i32>::new()).unwrap();
    assert_eq!(combine(&empty, &empty), Ok(Array::scalar(0i32).unwrap()));
    assert!(combine(&a, &empty).is_err());
}

#[test]
fn test_kernel_tile_pipeline_stages() {
    /// A static index remains valid for selecting a second input at the same position.
    #[kernel(crate = "kernels_alias")]
    fn sum<const STAGES: usize>(
        #[input(data_type = I32, rank = 1)] x: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let mut total = 0i32;
        #[pipeline(8, stages = STAGES)]
        for (i, value) in x {
            total += value * scalar::<i32>(i + 1);
        }
        y.store(total);
    }

    fn check<const STAGES: usize>(input: &Array) {
        let definition = sum::definition::<STAGES>(&input.r#type()).unwrap();
        let allocations =
            definition.body().instructions().iter().filter(|op| op.operation().name() == SCRATCH_OPERATION_NAME);
        assert_eq!(allocations.count(), STAGES.min(7));
        assert_eq!(sum::<STAGES, _>(input), Ok(Array::scalar(140i32).unwrap()));
    }

    let input = Array::vector((1i32..=7).collect()).unwrap();
    check::<1>(&input);
    check::<2>(&input);
    check::<3>(&input);
    check::<8>(&input);
    assert_eq!(
        sum::definition::<0>(&input.r#type()).unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel tile pipelines require a positive stage count",
        ))),
    );
}

/// Both accumulators must survive every window, including a shorter final one. The index is absolute.
#[kernel(crate = "kernels_alias")]
fn rolling_sum<const WINDOW: usize, const STAGES: usize>(
    #[input(data_type = I32, rank = 1)] x: &Array,
    #[output(data_type = I32, shape = [])] y: &mut Array,
) {
    let mut total = 3i32;
    let mut weighted = 7i32;
    #[pipeline(2048, stages = STAGES, window = WINDOW)]
    for (i, value) in x {
        total += value;
        weighted += total * ((i as i32) + 1i32);
    }
    y.store(weighted);
}

#[test]
fn test_kernel_tile_pipeline_loop() {
    for count in [0, 1, 2, 4, 5, 6, 10, 13, 1025] {
        let values = (0..count).map(|i| (i % 7) as i32 - 3).collect::<Vec<_>>();
        let mut total = 3;
        let mut weighted = 7;
        for (i, value) in values.iter().enumerate() {
            total += value;
            weighted += total * (i as i32 + 1);
        }
        let input = Array::vector(values).unwrap();
        let definition = rolling_sum::definition::<5, 3>(&input.r#type()).unwrap();
        definition.verify().unwrap();
        let operations = |name| {
            definition
                .body()
                .regions()
                .iter()
                .flat_map(|region| region.instructions())
                .filter(|op| op.operation().name() == name)
                .count()
        };
        let full = usize::from(count >= 5);
        assert_eq!(operations(WHILE_OPERATION_NAME), full + usize::from(count % 5 != 0));
        assert_eq!(operations(ASYNC_COPY_OPERATION_NAME), 5 * full + count % 5);
        assert_eq!(operations(WAIT_OPERATION_NAME), operations(ASYNC_COPY_OPERATION_NAME));
        assert_eq!(operations(SCRATCH_OPERATION_NAME), 3 * full + (count % 5).min(3));
        let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(restored.interpret(vec![input], 1), Ok(vec![Array::scalar(weighted).unwrap()]));
    }
}

#[test]
fn test_kernel_tile_pipeline_loop_bounds() {
    let vector = ArrayType::new_static(DataType::I32, [2049]);
    let error = |message| KernelError::Program(ProgramError::Type(TypeError::invalid(message)));
    assert_eq!(
        rolling_sum::definition::<5, 3>(&vector).unwrap_err(),
        error("kernel tile pipeline requires 2049 tiles but its bound is 2048"),
    );
    assert_eq!(
        rolling_sum::definition::<0, 2>(&vector).unwrap_err(),
        error("kernel tile pipelines require a positive window size"),
    );
    let vector = ArrayType::new_static(DataType::I32, [2047]);
    assert_eq!(
        rolling_sum::definition::<1024, 1>(&vector).unwrap_err(),
        error("kernel definition exceeds the limit of `1024` unrolled iterations"),
    );
    let first = rolling_sum::definition::<4, 2>(&vector).unwrap();
    let second = rolling_sum::definition::<4, 3>(&vector).unwrap();
    assert_ne!(first.semantic_key().unwrap(), second.semantic_key().unwrap());
}

#[test]
fn test_kernel_tile_pipeline_loop_transforms() {
    let vector = ArrayType::new_static(DataType::I32, [5]);
    let definition = rolling_sum::definition::<2, 2>(&vector).unwrap();
    let batched = definition.batched(2, &[Some(0), Some(0)], 2).unwrap();
    let input = Array::matrix(2, 5, vec![1i32, 2, 3, 4, 5, -1, -2, -3, -4, -5]).unwrap();
    assert_eq!(batched.interpret(vec![input], 2), Ok(vec![Array::vector(vec![192i32, -88]).unwrap()]));
}

#[test]
fn test_kernel_tile_pipeline_transforms() {
    let matrix = ArrayType::new_static(DataType::F32, [3, 2]);
    let definition = weighted_sum::definition::<f32, 2>(&matrix).unwrap();
    let batched = definition.batched(2, &[Some(0), Some(0)], 2).unwrap();
    let input = Array::from_elements(
        ArrayType::new_static(DataType::F32, [2, 3, 2]),
        &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
    )
    .unwrap();
    let expected = Array::matrix(2, 2, vec![16.0f32, 22.0, 52.0, 58.0]).unwrap();
    assert_eq!(batched.interpret(vec![input], 2), Ok(vec![expected]));

    // The call and its private effects stay together. A known input puts the entire call in the outer trace,
    // while an unknown input leaves it in the residual program.
    let program = trace_with_context(|_, input| weighted_sum::<f32, 2, _>(&input), matrix)
        .unwrap()
        .into_flat_program();
    let known = program.partition(&[true]).unwrap();
    assert_eq!(known.outputs(), &[PartialEvaluationOutput::Known(0)]);
    assert_eq!(known.known_program().to_string(), program.to_string());
    assert!(known.residual_program().instructions().is_empty());
    let unknown = program.partition(&[false]).unwrap();
    assert_eq!(unknown.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
    assert!(unknown.known_program().instructions().is_empty());
    assert_eq!(unknown.residual_program().to_string(), program.to_string());

    // Forward mode reaches the pipeline's scratch allocation, which has no derivative rule.
    assert_eq!(
        program.jvp().unwrap_err(),
        DifferentiationError::from(ProgramError::UnsupportedOperation {
            message: format!(
                "kernel pushforwards and transposes do not support `{SCRATCH_OPERATION_NAME}` (use an explicit kernel \
                 derivative or a pure fallback instead)",
            ),
        }),
    );
}

#[test]
fn test_kernel_tile_pipeline_views() {
    /// Only the taken branch accesses the rows. Each copy and its wait stay inside the branch.
    #[kernel(crate = "kernels_alias", grid(block = 2))]
    fn selected(
        #[input(data_type = I32, rank = 3, block = [1, 3, 2], index = [block, 0, 0])] x: &Array,
        #[input(data_type = Boolean, rank = 1, block = [1], index = [block])] active: &Array,
        #[output(data_type = I32, shape = [2, 2], block = [1, 2], index = [block, 0])] y: &mut Array,
    ) {
        let mut sum = zeros::<i32>([2]);
        if active.index(0, 0).load() {
            #[pipeline(3)]
            for (_, row) in x.index(0, 0) {
                sum += row;
            }
        }
        y.store(sum.reshape([1, 2]));
    }

    let x =
        Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3, 2]), &(0i32..12).collect::<Vec<_>>()).unwrap();
    let active = Array::vector(vec![false, true]).unwrap();
    assert_eq!(selected(&x, &active), Ok(Array::matrix(2, 2, vec![0i32, 0, 24, 27]).unwrap()));
}

#[test]
fn test_kernel_tile_pipeline_masked_tail() {
    /// The window's last two positions can include padding. Read these separately with a zero fill.
    #[kernel(crate = "kernels_alias")]
    fn total<const END: usize>(
        #[input(data_type = I32, rank = 1, block = [8], index = [0], boundary = masked)] x: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let mut sum = 0i32;
        let prefix = x.slice([0..END]);
        #[pipeline(8)]
        for (_, tile) in prefix {
            sum += tile;
        }
        #[specialize]
        if END < 8 {
            sum += x.slice([END..8]).load_or(0).sum([0]);
        }
        y.store(sum);
    }

    let input = Array::vector((1i32..=7).collect()).unwrap();
    assert_eq!(total::<6, _>(&input), Ok(Array::scalar(28i32).unwrap()));
    let padded = total::definition::<8>(&input.r#type()).unwrap();
    assert_eq!(
        padded.validate_for_staging(),
        Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
            operation: ASYNC_COPY_OPERATION_NAME,
        })),
    );
}

/// Reads the selected scalar through a borrowed view.
fn read<V>(source: &impl KernelRead<V>) -> Result<V, ProgramError> {
    source.load()
}

/// Exercises one independent region at each point in a copy's lifetime. A named token and an immediate wait must
/// produce identical programs when the wait precedes the region.
macro_rules! check_copy {
    // Use the supplied name in the local declaration and the region so both have the same macro hygiene.
    ($value:ident, $region:expr, $expected:expr) => {{
        #[kernel(crate = "kernels_alias")]
        fn pending(
            #[input(data_type = I32, rank = 0)] input: &Array,
            #[input(data_type = I32, rank = 0)] other: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            let staging = scratch::<i32>([]);
            let token = input.copy_to(staging);
            let mut $value = other.load();
            $region;
            token.wait();
            output.store(staging.load() + $value);
        }

        #[kernel(crate = "kernels_alias")]
        fn waited(
            #[input(data_type = I32, rank = 0)] input: &Array,
            #[input(data_type = I32, rank = 0)] other: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            let staging = scratch::<i32>([]);
            let token = input.copy_to(staging);
            token.wait();
            let mut $value = other.load();
            $region;
            output.store(staging.load() + $value);
        }

        #[kernel(crate = "kernels_alias")]
        fn chained(
            #[input(data_type = I32, rank = 0)] input: &Array,
            #[input(data_type = I32, rank = 0)] other: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            let staging = scratch::<i32>([]);
            input.copy_to(staging).wait();
            let mut $value = other.load();
            $region;
            output.store(staging.load() + $value);
        }

        #[kernel(crate = "kernels_alias")]
        fn later(
            #[input(data_type = I32, rank = 0)] input: &Array,
            #[input(data_type = I32, rank = 0)] other: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            let staging = scratch::<i32>([]);
            let mut $value = other.load();
            $region;
            let token = input.copy_to(staging);
            token.wait();
            output.store(staging.load() + $value);
        }

        let scalar = ArrayType::scalar(DataType::I32);
        let named = waited::definition(&scalar, &scalar).unwrap();
        let immediate = chained::definition(&scalar, &scalar).unwrap();
        assert_eq!(named.body().to_string(), immediate.body().to_string());
        assert_eq!(named.semantic_key().unwrap(), immediate.semantic_key().unwrap());

        for definition in [
            pending::definition(&scalar, &scalar).unwrap(),
            named,
            immediate,
            later::definition(&scalar, &scalar).unwrap(),
        ] {
            definition.verify().unwrap();
            let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
            assert_eq!(restored.body().to_string(), definition.body().to_string());
            assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
        }

        let input = Array::scalar(17i32).unwrap();
        let other = Array::scalar(4i32).unwrap();
        let expected = Array::scalar($expected).unwrap();
        assert_eq!(pending(&input, &other), Ok(expected.clone()));
        assert_eq!(waited(&input, &other), Ok(expected.clone()));
        assert_eq!(chained(&input, &other), Ok(expected.clone()));
        assert_eq!(later(&input, &other), Ok(expected));
    }};
}

#[test]
fn test_kernel_copy_across_statement_condition() {
    check_copy!(
        value,
        if value > 0 {
            value += 1;
        },
        22i32
    );
}

#[test]
fn test_kernel_copy_across_value_condition() {
    check_copy!(value, value = if value > 0 { value + 1 } else { value }, 22i32);
}

#[test]
fn test_kernel_copy_across_loop() {
    check_copy!(
        value,
        for index in 0..2 {
            value += 1;
        },
        23i32
    );
}

#[test]
fn test_kernel_copy_across_inactive_view_access() {
    /// A read through a borrowed view is observable even when the caller discards its result. An empty unrolled
    /// range never performs that read, so neither the condition nor the loop needs the reserved destination.
    #[kernel(crate = "kernels_alias")]
    fn optional<const COUNT: usize>(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let staging = scratch::<i32>([2]);
        let selected = staging.index(0, 1);
        let token = input.copy_to(staging);
        let mut total = 0i32;
        for i in 0..2 {
            if i > 0 {
                #[unroll]
                for j in 0..COUNT {
                    read(&selected);
                }
                total += 1;
            }
        }
        token.wait();
        output.store(total + selected.load());
    }

    /// The same copy and computation without the optional access.
    #[kernel(crate = "kernels_alias")]
    fn baseline(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let staging = scratch::<i32>([2]);
        let selected = staging.index(0, 1);
        let token = input.copy_to(staging);
        let mut total = 0i32;
        for i in 0..2 {
            if i > 0 {
                total += 1;
            }
        }
        token.wait();
        output.store(total + selected.load());
    }

    let vector = ArrayType::new_static(DataType::I32, [2]);
    let expected = baseline::definition(&vector).unwrap();
    let empty = optional::definition::<0>(&vector).unwrap();
    empty.verify().unwrap();
    assert_eq!(empty.body().to_string(), expected.body().to_string());
    assert_eq!(empty.semantic_key().unwrap(), expected.semantic_key().unwrap());
    assert_eq!(empty.references(), expected.references());
    let input = Array::vector(vec![42i32, 7]).unwrap();
    assert_eq!(empty.interpret(vec![input], 1), Ok(vec![Array::scalar(8i32).unwrap()]));
    let accessed = optional::definition::<1>(&vector).unwrap();
    assert!(matches!(accessed.verify(), Err(KernelInitializationError::CrossRegionCopy { .. })));
}

#[test]
fn test_kernel_empty_captures() {
    /// All constants in the nested branches must use the innermost tracing context.
    #[kernel(crate = "kernels_alias")]
    fn select_constant(
        #[input(data_type = Boolean, rank = 0)] flag: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        for index in 0..0 {}
        if flag.load() {}
        let result = if flag.load() { if true { 11i32 } else { 12i32 } } else { 13i32 };
        output.store(result);
    }

    assert_eq!(select_constant(&Array::scalar(true).unwrap()), Ok(Array::scalar(11i32).unwrap()));
    assert_eq!(select_constant(&Array::scalar(false).unwrap()), Ok(Array::scalar(13i32).unwrap()));
}

#[test]
fn test_kernel_nested_view_capture() {
    /// The sole use of the view is a helper call two regions below the original selection. Each dynamic index
    /// must keep its declaration-time value even when the local supplying it is reassigned.
    #[kernel(crate = "kernels_alias")]
    fn gather(
        #[input(data_type = I32, rank = 2)] input: &Array,
        #[input(data_type = I32, rank = 0)] position: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut index = position.load();
        let row = input.dynamic_index(0, index);
        let element = row.dynamic_index(0, index);
        index += 1;
        let mut total = 0i32;
        for step in 0..2 {
            if index > 1 {
                total += read(&element);
            }
        }
        output.store(total + index);
    }

    let matrix = Array::matrix(3, 3, (0..9i32).collect()).unwrap();
    assert_eq!(gather(&matrix, &Array::scalar(1i32).unwrap()), Ok(Array::scalar(10i32).unwrap()));
    assert_eq!(gather(&matrix, &Array::scalar(0i32).unwrap()), Ok(Array::scalar(1i32).unwrap()));
}

#[test]
fn test_kernel_copy_invalid_accesses() {
    /// A second wait still consumes a dead handle.
    #[kernel(crate = "kernels_alias")]
    fn consumed(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let token = input.copy_to(y);
        token.wait();
        token.wait();
    }

    /// A read before the matching wait is invalid.
    #[kernel(crate = "kernels_alias")]
    fn read_pending(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let data = scratch::<i32>([]);
        let token = input.copy_to(data);
        y.store(data.load());
        token.wait();
    }

    /// Starting a copy still requires completion in its own region.
    #[kernel(crate = "kernels_alias")]
    fn missing(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let data = scratch::<i32>([]);
        let _token = input.copy_to(data);
        y.store(1i32);
    }

    /// A branch that really uses a reserved destination still receives it as a region input.
    #[kernel(crate = "kernels_alias")]
    fn reserved(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let data = scratch::<i32>([]);
        let token = input.copy_to(data);
        if true {
            data.store(42i32);
        }
        token.wait();
        y.store(data.load());
    }

    let scalar = ArrayType::scalar(DataType::I32);
    assert_eq!(
        consumed::definition(&scalar).unwrap_err(),
        KernelError::Program(ProgramError::MalformedProgram(format!(
            "`{WAIT_OPERATION_NAME}` consumes a reference whose alias family `{WAIT_OPERATION_NAME}` already \
             consumed",
        ))),
    );
    assert!(matches!(
        read_pending::definition(&scalar).unwrap().verify(),
        Err(KernelInitializationError::PendingCopyAccess { .. })
    ));
    assert!(matches!(
        missing::definition(&scalar).unwrap().verify(),
        Err(KernelInitializationError::UnwaitedCopy { .. })
    ));
    assert!(matches!(
        reserved::definition(&scalar).unwrap().verify(),
        Err(KernelInitializationError::CrossRegionCopy { .. })
    ));
}
