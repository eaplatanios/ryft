//! Source-level GPU regressions. Each case has a host oracle independent of the staged operations.

use std::collections::HashSet;

use pretty_assertions::assert_eq;
use ryft::bf16;

use super::attention::{merge, paged_decode};
use super::*;

/// The only difference between these kernels is the source of the unused reference capture.
macro_rules! scratch_loop {
    ($name:ident, $slot:ident, $total:ident, $($body:tt)*) => {
        #[kernel]
        fn $name(
            #[input(data_type = F32, rank = 0)] input: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let $slot = scratch::<f32>([]);
            $slot.store(input.load());
            let mut $total = zeros::<f32>([]);
            for i in 0..2 {
                $($body)*
                $total += 1.0f32;
            }
            output.store($slot.load() + $total);
        }
    }
}

scratch_loop!(baseline, slot, total,);
scratch_loop!(
    disabled,
    slot,
    total,
    #[specialize]
    if false {
        total += slot.load();
    }
);
scratch_loop!(
    empty,
    slot,
    total,
    #[unroll]
    for j in 0..0 {
        total += slot.load();
    }
);

/// Returns the first maximal index, including the first NaN on rows containing NaNs.
#[kernel]
fn indices(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load().argmax(-1));
}

/// Clips both accesses to the second width-four tile at column six.
#[kernel]
fn update_cache(
    #[input(data_type = I32, rank = 0)] row: &Array,
    #[input(data_type = I32, rank = 1)] values: &Array,
    #[inout(data_type = I32, rank = 2)] cache: &mut Array,
) {
    let dst = cache.dynamic_index(0, row.load()).tiles([4]);
    let src = values.tiles([4]).pad(0);
    dst.store([0i32], src.load([0i32]));
    dst.store([1i32], src.load([1i32]));
}

/// Exercises the initially false predicate, early exit and exhaustion of the static budget.
#[kernel]
fn bounded(
    #[input(data_type = F32, rank = 0)] limit: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    let mut total = 0.0f32;
    #[bound(4)]
    while total < limit.load() {
        total += 1.0f32;
    }
    output.store(total);
}

/// One set of inputs and all expected outputs, including the separate merge when present.
#[derive(Clone)]
pub(super) struct Sample {
    pub(super) inputs: Vec<Array>,
    pub(super) expected: Vec<Array>,
}

/// Each definition is compiled once per schedule. Every sample must run on the same executable.
pub(super) struct Case {
    pub(super) name: &'static str,
    pub(super) definition: KernelDefinition,
    pub(super) merge: Option<KernelDefinition>,
    pub(super) samples: Vec<Sample>,
}

impl Case {
    /// Creates a fixture with a single invocation and no second kernel.
    pub(super) fn new(name: &'static str, definition: KernelDefinition, inputs: Vec<Array>, output: Array) -> Self {
        Self { name, definition, merge: None, samples: vec![Sample { inputs, expected: vec![output] }] }
    }

    /// Checks element types and shapes as well as the full set of mutated reference parameters.
    pub(super) fn check(&self) {
        self.definition.verify().unwrap();
        let inputs = self.definition.operation().input_types();
        let outputs = self.definition.operation().output_types();
        let parameters = self.definition.references().parameters();
        let mutated = parameters.iter().flatten().filter(|parameter| parameter.is_mutated()).count();
        assert_eq!(mutated, outputs.len(), "{}", self.name);
        for sample in &self.samples {
            assert_eq!(inputs.len(), sample.inputs.len());
            for (input, expected) in sample.inputs.iter().zip(&inputs) {
                assert_eq!(&ArrayIrType::Array(input.r#type().into_owned()), expected);
            }
            let mut actual = self.definition.interpret(sample.inputs.clone(), 1024).unwrap();
            if let Some(merge) = &self.merge {
                merge.verify().unwrap();
                actual.extend(merge.interpret(actual.clone(), 1024).unwrap());
            }
            assert_eq!(actual.len(), sample.expected.len());
            for (value, expected) in actual.iter().zip(&sample.expected) {
                assert_eq!(value.r#type(), expected.r#type());
                self.compare(&value.logical_bytes(), expected);
            }
        }
    }

    /// Scores and normalized weights are computed in F32. The second dot rounds weights to BF16, and the
    /// merge rounds its final result to BF16. All other cases require exact agreement, including zero signs.
    pub(super) fn compare(&self, actual: &[u8], expected: &Array) {
        if self.merge.is_none() {
            Comparison::ExactBits.check(self.name, actual, expected);
            return;
        }
        compare_attention(self.name, actual, expected);
    }
}

/// Relative error limit used for both BF16 result checks and qualification of warmed variants.
pub(super) const BF16_ATTENTION_RELATIVE_TOLERANCE: f32 = 1.0 / 128.0;

/// Applies the same numerical contract to a separate merge, a fused worker and ordinary XLA.
pub(super) fn compare_attention(name: &str, actual: &[u8], expected: &Array) {
    let actual = Array::from_logical_bytes(expected.r#type().into_owned(), actual).unwrap();
    let decode = |array: &Array| match array.r#type().data_type() {
        DataType::F32 => array.elements::<f32>().unwrap(),
        DataType::BF16 => array.elements::<bf16>().unwrap().into_iter().map(f32::from).collect(),
        other => panic!("unexpected attention result {other:?}"),
    };
    let tolerance =
        if expected.r#type().data_type() == DataType::BF16 { BF16_ATTENTION_RELATIVE_TOLERANCE } else { 0.00002 };
    let mut maximum_error = 0.0f32;
    for (index, (value, reference)) in decode(&actual).into_iter().zip(decode(expected)).enumerate() {
        let error = (value - reference).abs();
        let allowed = if reference == 0.0 || reference == f32::MIN { 0.0 } else { tolerance * reference.abs() };
        assert!(error <= allowed, "{} at {index} expected {reference}, got {value}", name);
        maximum_error = maximum_error.max(error);
    }
    eprintln!("{} {} maximum absolute error {maximum_error}", name, expected.r#type());
}

/// Reuses the original width-67 source. Distinct, non-zero batches expose addressing or scratch aliasing errors.
fn batched_copy() -> Case {
    let vector = ArrayType::new_static(DataType::F32, [67]);
    let original = async_copy::definition(&vector).unwrap();
    let definition = original.batched(2, &[Some(0), Some(0)], 10).unwrap();
    let data = (0..134).map(|index| index as f32 - 31.0).collect::<Vec<_>>();
    for row in data.as_chunks::<67>().0 {
        let input = Array::vector(row.to_vec()).unwrap();
        assert_eq!(original.interpret(vec![input.clone()], 10), Ok(vec![input]));
    }
    let input = Array::matrix(2, 67, data).unwrap();
    Case::new("batched_copy", definition, vec![input.clone()], input)
}

/// Includes a padded final lane, ties, first and repeated NaNs, and infinities.
fn argmax() -> Case {
    let definition = indices::definition(&ArrayType::new_static(DataType::F32, [2, 3])).unwrap();
    let samples = [
        ([1.0f32, 9.0, 9.0, -0.0, 0.0, -1.0], [1i32, 0]),
        ([f32::INFINITY, -f32::NAN, f32::NAN, f32::NEG_INFINITY, 1.0, f32::INFINITY], [1, 2]),
        ([f32::NAN, f32::NAN, 0.0, -4.0, -5.0, -3.0], [0, 2]),
    ]
    .into_iter()
    .map(|(values, expected)| Sample {
        inputs: vec![Array::matrix(2, 3, values.to_vec()).unwrap()],
        expected: vec![Array::vector(expected.to_vec()).unwrap()],
    })
    .collect();
    Case { name: "argmax", definition, merge: None, samples }
}

/// Selects a distinct initial value for every cell. The expected row numbers are independent of device arithmetic.
fn cache() -> Case {
    let definition = update_cache::definition(
        &ArrayType::scalar(DataType::I32),
        &ArrayType::new_static(DataType::I32, [6]),
        &ArrayType::new_static(DataType::I32, [3, 6]),
    )
    .unwrap();
    let samples = [(1, 1), (-1, 2), (-3, 0), (-100, 0), (100, 2), (i32::MIN, 0), (i32::MAX, 2)]
        .into_iter()
        .map(|(row, selected)| {
            let mut data = (1..=18).collect::<Vec<i32>>();
            let values = vec![-7, -6, -5, -4, -3, -2];
            let original = Array::matrix(3, 6, data.clone()).unwrap();
            data[selected * 6..selected * 6 + 6].copy_from_slice(&values);
            Sample {
                inputs: vec![Array::scalar(row).unwrap(), Array::vector(values).unwrap(), original],
                expected: vec![Array::matrix(3, 6, data).unwrap()],
            }
        })
        .collect();
    Case { name: "update_cache", definition, merge: None, samples }
}

/// Uses a different limit for each trip count without specializing the scalar operand.
fn predicate() -> Case {
    let definition = bounded::definition(&ArrayType::scalar(DataType::F32)).unwrap();
    let samples = [(-1.0f32, 0.0f32), (2.0, 2.0), (9.0, 4.0)]
        .into_iter()
        .map(|(limit, result)| Sample {
            inputs: vec![Array::scalar(limit).unwrap()],
            expected: vec![Array::scalar(result).unwrap()],
        })
        .collect();
    Case { name: "bounded", definition, merge: None, samples }
}

/// Builds a repeated prefix, a short final page with NaN padding, and two independent split lengths.
/// Only the first and last channels contribute to each logit. The scalar oracle visits tokens in logical order,
/// rounds weights within each page to BF16, then combines page contributions using full precision scaling.
pub(super) fn pages<const SPLITS: usize>(size: usize, lengths: [usize; SPLITS]) -> Sample {
    let table = &[2usize, 0, 2, 1][..2 * SPLITS];
    let mut queries = vec![bf16::ZERO; 32 * 128];
    let pool = ArrayType::new_static(DataType::BF16, [8, 3, size, 128]);
    let mut keys = vec![bf16::NAN; 8 * 3 * size * 128];
    let mut values = keys.clone();
    let mut maxima = vec![f32::MIN; 32 * SPLITS];
    let mut sums = vec![0.0f32; 32 * SPLITS];
    let mut partials = vec![0.0f32; 32 * SPLITS * 128];
    let mut output = vec![bf16::ZERO; 32 * 128];
    for head in 0..32 {
        let query = if head % 4 == 0 { -1.0 } else { (head % 4 + 1) as f32 };
        queries[head * 128] = bf16::from_f32(query);
        // The last product is not representable in BF16. Rounding it before accumulation changes the maximum.
        let last_query = bf16::from_f32(1.125);
        queries[head * 128 + 127] = last_query;
        for (split, length) in lengths.into_iter().enumerate() {
            let row = head * SPLITS + split;
            let mut logits = Vec::new();
            for index in 0..length {
                let page = table[2 * split + index / size];
                let token = index % size;
                let offset = (((head / 4) * 3 + page) * size + token) * 128;
                let key = bf16::from_f32((token % 7) as f32 / 8.0 - page as f32);
                keys[offset..offset + 128].fill(key);
                let last_key = bf16::from_f32(137.0 / 128.0);
                keys[offset + 127] = last_key;
                for channel in 0..128 {
                    let value = ((offset / 128 + channel) % 31 + 1) as f32 / 16.0;
                    values[offset + channel] = bf16::from_f32(value);
                }
                let score = (query * f32::from(key) + f32::from(last_query) * f32::from(last_key)) / 128.0f32.sqrt();
                maxima[row] = maxima[row].max(score);
                logits.push((score, offset));
            }
            // The maximum rises on page two for positive queries and stays on page one for negative queries.
            // Round each weight relative to the best score so far, then rescale to the final maximum.
            let mut maximum = f32::MIN;
            for page in logits.chunks(size) {
                maximum = page.iter().map(|(score, _)| *score).fold(maximum, f32::max);
                for &(score, offset) in page {
                    sums[row] += (score - maxima[row]).exp();
                    let weight = f32::from(bf16::from_f32((score - maximum).exp())) * (maximum - maxima[row]).exp();
                    for channel in 0..128 {
                        partials[row * 128 + channel] += weight * f32::from(values[offset + channel]);
                    }
                }
            }
        }
        let rows = head * SPLITS..(head + 1) * SPLITS;
        let maximum = maxima[rows.clone()].iter().copied().fold(f32::MIN, f32::max);
        let mut denominator = 0.0;
        let mut numerator = [0.0; 128];
        for row in rows {
            let scale = (maxima[row] - maximum).exp();
            denominator += sums[row] * scale;
            for channel in 0..128 {
                numerator[channel] += partials[row * 128 + channel] * scale;
            }
        }
        for channel in 0..128 {
            output[head * 128 + channel] = bf16::from_f32(numerator[channel] / denominator.max(1.0));
        }
    }
    let shape = ArrayType::new_static(DataType::BF16, [1, 32, 128]);
    let columns = ArrayType::new_static(DataType::F32, [1, 32, SPLITS]);
    Sample {
        inputs: vec![
            Array::from_elements(shape.clone(), &queries).unwrap(),
            Array::from_elements(pool.clone(), &keys).unwrap(),
            Array::from_elements(pool, &values).unwrap(),
            Array::from_elements(
                ArrayType::new_static(DataType::U32, [1, SPLITS, 2]),
                &table.iter().map(|&i| i as u32).collect::<Vec<_>>(),
            )
            .unwrap(),
            Array::matrix(1, SPLITS, lengths.map(|length| length as u32).to_vec()).unwrap(),
        ],
        expected: vec![
            Array::from_elements(columns.clone(), &maxima).unwrap(),
            Array::from_elements(columns, &sums).unwrap(),
            Array::from_elements(ArrayType::new_static(DataType::F32, [1, 32, SPLITS, 128]), &partials).unwrap(),
            Array::from_elements(shape, &output).unwrap(),
        ],
    }
}

/// Stages the packaged example twice, changing only the loop form.
pub(super) fn attention<const BOUNDED: usize>(size: usize) -> Case {
    let name = if BOUNDED == 0 { "paged_decode" } else { "bounded_decode" };
    let samples = vec![pages(size, [size + 3, 0]), pages(size, [2 * size, size + 5]), pages(size, [0, 0])];
    decoder::<BOUNDED>(name, samples)
}

/// Binds the exact input shapes supplied by the reference computation.
pub(super) fn decoder<const BOUNDED: usize>(name: &'static str, samples: Vec<Sample>) -> Case {
    let [query, keys, values, table, lengths] = &samples[0].inputs[..] else { unreachable!() };
    let definition = paged_decode::definition::<BOUNDED>(
        &query.r#type(),
        &keys.r#type(),
        &values.r#type(),
        &table.r#type(),
        &lengths.r#type(),
    )
    .unwrap();
    let [maxima, sums, partials, _] = &samples[0].expected[..] else { unreachable!() };
    let merge = merge::definition(&maxima.r#type(), &sums.r#type(), &partials.r#type()).unwrap();
    Case { name, definition, merge: Some(merge), samples }
}

/// The original three scratch programs count separately as sources, but share one semantic definition.
pub(super) fn cases() -> Vec<Case> {
    let scalar = ArrayType::scalar(DataType::F32);
    let scratch = |name, definition| {
        Case::new(name, definition, vec![Array::scalar(7.0f32).unwrap()], Array::scalar(9.0f32).unwrap())
    };
    vec![
        scratch("scratch_loop", baseline::definition(&scalar).unwrap()),
        scratch("disabled_branch", disabled::definition(&scalar).unwrap()),
        scratch("empty_unroll", empty::definition(&scalar).unwrap()),
        batched_copy(),
        argmax(),
        cache(),
        attention::<0>(16),
        predicate(),
    ]
}

/// Additional geometries and observable loop effects are separate from the eight-source admission count.
fn variations() -> Vec<Case> {
    /// The predicate decrements even on its first false evaluation. Only entered iterations increment the second
    /// counter. An extra predicate at the cap or speculative execution of the body changes a visible output.
    #[kernel]
    fn effects(
        #[input(data_type = F32, rank = 0)] initial: &Array,
        #[output(data_type = F32, shape = [])] remaining: &mut Array,
        #[output(data_type = F32, shape = [])] steps: &mut Array,
    ) {
        remaining.store(initial.load());
        steps.store(5.0f32);
        #[bound(3)]
        while remaining.swap(remaining.load() - 1.0f32) > 0.0f32 {
            steps.store(steps.load() + 1.0f32);
        }
    }

    /// The complementary axis catches implementations which always reduce the contiguous dimension.
    #[kernel]
    fn columns(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[1]])] output: &mut Array,
    ) {
        output.store(input.load().argmax(0));
    }

    let scalar = ArrayType::scalar(DataType::F32);
    let samples = [(0f32, -1f32, 0f32), (2., -1., 2.), (3., 0., 3.), (7., 4., 3.)]
        .into_iter()
        .map(|(initial, remaining, count)| Sample {
            inputs: vec![Array::scalar(initial).unwrap()],
            expected: vec![Array::scalar(remaining).unwrap(), Array::scalar(count + 5.0).unwrap()],
        })
        .collect();
    let definition = effects::definition(&scalar).unwrap();
    let mut cases = vec![Case { name: "predicate_effects", definition, merge: None, samples }];
    let input = Array::matrix(3, 2, vec![2.0f32, -1., f32::NAN, 0., f32::NAN, 1.]).unwrap();
    cases.push(Case::new(
        "argmax_columns",
        columns::definition(&input.r#type()).unwrap(),
        vec![input],
        Array::vector(vec![1i32, 2]).unwrap(),
    ));
    let input = Array::matrix(2, 1, vec![f32::NAN, f32::NEG_INFINITY]).unwrap();
    cases.push(Case::new(
        "argmax_singleton",
        indices::definition(&input.r#type()).unwrap(),
        vec![input],
        Array::vector(vec![0i32, 0]).unwrap(),
    ));

    let copy = async_copy::definition(&ArrayType::new_static(DataType::F32, [67])).unwrap();
    let leading = copy.batched(2, &[Some(0), Some(0)], 10).unwrap();
    for (name, definition, shape) in [
        ("interior_copy", copy.batched(2, &[Some(1), Some(1)], 10).unwrap(), vec![67, 2]),
        ("nested_copy", leading.batched(3, &[Some(1), Some(1)], 10).unwrap(), vec![2, 3, 67]),
    ] {
        let data = (0..shape.iter().product::<usize>()).map(|i| i as f32 - 500.).collect::<Vec<_>>();
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, shape), &data).unwrap();
        cases.push(Case::new(name, definition, vec![input.clone()], input));
    }
    let data = (0..67).map(|i| 3.0 - i as f32).collect::<Vec<_>>();
    cases.push(Case::new(
        "shared_copy",
        copy.batched(2, &[None, Some(0)], 10).unwrap(),
        vec![Array::vector(data.clone()).unwrap()],
        Array::matrix(2, 67, data.repeat(2)).unwrap(),
    ));

    let cache = cache().definition.batched(2, &[Some(0), Some(0), Some(0)], 10).unwrap();
    let shape = ArrayType::new_static(DataType::I32, [2, 3, 6]);
    let mut data = (0..36).collect::<Vec<i32>>();
    let values = (1..=12).map(|i| -i).collect::<Vec<i32>>();
    let inputs = vec![
        Array::vector(vec![i32::MIN, -1]).unwrap(),
        Array::matrix(2, 6, values.clone()).unwrap(),
        Array::from_elements(shape.clone(), &data).unwrap(),
    ];
    data[..6].copy_from_slice(&values[..6]);
    data[30..].copy_from_slice(&values[6..]);
    cases.push(Case::new("batched_cache", cache, inputs, Array::from_elements(shape, &data).unwrap()));
    cases.push(decoder::<0>("single_split", vec![pages(16, [19])]));
    cases
}

#[test]
fn test_variations() {
    for case in variations() {
        case.check();
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_variations_on_cuda() {
    use ryft_kernels::KernelSchedule;

    for backend in [execution::Backend::Triton, execution::Backend::CuTile, execution::Backend::Mosaic] {
        execution::run(backend, |runner| {
            for case in variations() {
                let binding = runner
                    .binding(&case, KernelSchedule::default(), false)
                    .unwrap_or_else(|error| panic!("{backend:?} {} {error}", case.name));
                let program = runner.compile(&case, binding).unwrap();
                for sample in &case.samples {
                    program.execute(&case, sample);
                }
                eprintln!("{backend:?} {} matched its oracle after reload", case.name);
            }
        });
    }
}

#[test]
fn test_qualification() {
    let cases = cases();
    let keys = cases.iter().map(|case| case.definition.semantic_key().unwrap()).collect::<HashSet<_>>();
    assert_eq!(cases.len(), 8);
    assert_eq!(keys.len(), 6);
    for case in &cases {
        case.check();
    }
    for size in [16, 32, 64] {
        if size != 16 {
            attention::<0>(size).check();
        }
        attention::<1>(size).check();
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_compiler_admission() {
    use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};

    let mut lowered = 0;
    for case in cases() {
        let kernel = case.definition.verify().unwrap();
        check_mosaic(case.name, &kernel);
        check_cutile(case.name, &kernel);
        let triton = check_triton(case.name, &kernel);
        assert!(!matches!(triton, TritonResult::MissingBarrier));
        eprintln!("{} verified, Mosaic GPU serialized, cuTile lowered, Triton {triton:?}", case.name);
        lowered += 3;
        if let Some(merge) = case.merge {
            // The merge is a separate kernel and does not count as one of the eight source cases.
            let merge = merge.verify().unwrap();
            check_mosaic("merge", &merge);
            check_cutile("merge", &merge);
            assert!(!matches!(check_triton("merge", &merge), TritonResult::MissingBarrier));
        }
    }
    for case in variations() {
        for definition in std::iter::once(&case.definition).chain(&case.merge) {
            let kernel = definition.verify().unwrap();
            check_mosaic(case.name, &kernel);
            check_cutile(case.name, &kernel);
            assert!(!matches!(check_triton(case.name, &kernel), TritonResult::MissingBarrier));
        }
    }
    assert_eq!(lowered, 24);
    eprintln!("{lowered}/24 additional verified lowerings for CUDA compute capability 12.1");
}

/// Execute exactly the definitions in the lowering matrix, including every inout result. Small integers
/// keep the sums exact across reduction orders. The exponential fixture emits only zero and one.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_matrix_on_cuda() {
    use super::execution::{Backend, run};

    if std::env::var("RYFT_KERNEL_MATRIX").as_deref() != Ok("1") {
        return;
    }
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            let mut count = 0;
            for (name, definition) in super::macro_definitions() {
                let inputs = definition
                    .operation()
                    .input_types()
                    .into_iter()
                    .enumerate()
                    .map(|(index, ty)| {
                        let ArrayIrType::Array(ty) = ty else { unreachable!() };
                        assert_eq!(ty.data_type(), DataType::F32);
                        let values = (0..ty.element_count().unwrap().unwrap())
                            .map(|i| match name {
                                "non_positive_exp_sum" => (i % 3) as f32,
                                _ => ((i * 7 + index * 11) % 23) as f32 - 11.0,
                            })
                            .collect::<Vec<_>>();
                        Array::from_elements(ty, &values).unwrap()
                    })
                    .collect::<Vec<_>>();
                let expected = definition.interpret(inputs.clone(), 1024).unwrap();
                let case = Case { name, definition, merge: None, samples: vec![Sample { inputs, expected }] };
                let binding = runner.binding(&case, ryft_kernels::KernelSchedule::default(), false).unwrap();
                let program =
                    runner.compile(&case, binding).unwrap_or_else(|error| panic!("{backend:?} {name} {error}"));
                for _ in 0..2 {
                    program.execute(&case, &case.samples[0]);
                }
                count += 1;
                eprintln!("matrix {backend:?} {name} reloaded and executed twice");
            }
            assert_eq!(count, 18);
            launched = true;
        });
    }
    assert!(launched, "enable a CUDA adapter to qualify the matrix");
}

/// Runs the three source-equivalent cases through one reloaded executable per adapter. The cache is local
/// to this device and test. It includes compiler configuration and both semantic keys.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
fn qualify(backend: execution::Backend) {
    use std::collections::HashMap;

    use ryft_kernels::KernelSchedule;

    execution::run(backend, |runner| {
        let mut programs = HashMap::new();
        let mut invocations = 0;
        let mut extras = 0;
        for (index, case) in cases()
            .into_iter()
            .chain([attention::<1>(16), attention::<0>(32), attention::<1>(32), attention::<0>(64), attention::<1>(64)])
            .enumerate()
        {
            let name = case.name;
            eprintln!("{backend:?} {name} input types {:?}", case.definition.operation().input_types());
            let binding = runner
                .binding(&case, KernelSchedule::default(), false)
                .unwrap_or_else(|error| panic!("{backend:?} {name} {error}"));
            let key = (
                case.definition.semantic_key().unwrap(),
                case.merge.as_ref().map(|merge| merge.semantic_key().unwrap()),
                binding.configuration().to_vec(),
            );
            let reused = programs.contains_key(&key);
            assert_eq!(reused, matches!(index, 1 | 2), "{name}");
            let program = programs.entry(key).or_insert_with(|| runner.compile(&case, binding).unwrap());
            for sample in &case.samples {
                for _ in 0..2 {
                    program.execute(&case, sample);
                    if index < 8 {
                        invocations += 1;
                    } else {
                        extras += 1;
                    }
                }
            }
            eprintln!("{backend:?} {name} passed {} invocations after reload, reused {reused}", case.samples.len() * 2);
        }
        assert_eq!(programs.len(), 11);
        assert_eq!(invocations, 40);
        assert_eq!(extras, 30);
        eprintln!(
            "{backend:?} 8 sources, 6 executables, {invocations} invocations, {extras} extra attention invocations"
        );
    });
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_triton_on_cuda() {
    qualify(execution::Backend::Triton);
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_cutile_on_cuda() {
    qualify(execution::Backend::CuTile);
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_mosaic_on_cuda() {
    qualify(execution::Backend::Mosaic);
}
