//! Matrix product accuracy, bounded storage and completion with fresh or resident inputs.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{Array, ArrayType, DataType, Dot, DotDimensionNumbers, ParameterProjection, Typed, bf16};
use ryft_kernels::{
    KernelCatalog, KernelCompilationError, KernelCompiler, KernelContract, KernelDefinition, KernelNumerics,
    KernelRequest, KernelSchedule,
};
use ryft_mosaic::kernels::gpu::{Compiler, Error, Options, Target};
use ryft_xla::{
    CompilationOptions, KernelRegion, KernelSelectionOptions, KernelTuner, KernelTuningBudget, PreparedKernel, Session,
};

use super::execution::{Backend, check_inputs, run};
use super::qualification::{Case, Sample};

// Use the exact kernels and reference data timed by the standalone benchmark.
#[path = "../../../../ryft-kernels/tools/benchmarks/kernels/matrix/products.rs"]
mod products;

fn cases<const TILES: usize>(batches: usize) -> Vec<(Case, usize, usize, KernelSchedule)> {
    let samples = [false, true].map(|tail| {
        let (inputs, output) = products::sample(batches, TILES, tail);
        Sample { inputs, expected: vec![output] }
    });
    products::variants::<TILES>(&samples[0].inputs)
        .into_iter()
        .map(|variant| {
            let case =
                Case { name: variant.name, definition: variant.definition, merge: None, samples: samples.to_vec() };
            (case, variant.window, variant.stages, variant.schedule)
        })
        .collect()
}

/// Count the predicate and body of a loop exactly once regardless of the trip count.
fn instruction_count(definition: &KernelDefinition) -> usize {
    definition.body().regions().iter().map(|region| region.instructions().len()).sum()
}

#[test]
fn test_product() {
    for (case, _, _, _) in cases::<2>(2).into_iter().chain(cases::<7>(2)).chain(cases::<8>(2)) {
        case.check();
        let restored = KernelDefinition::from_source(case.definition.to_source().unwrap()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), case.definition.semantic_key().unwrap());
    }
}

#[test]
fn test_product_storage() {
    let target = Target::new(12, 1).unwrap();
    let mut previous = BTreeMap::new();
    for group in [cases::<8>(1), cases::<16>(1), cases::<32>(1)] {
        for (case, window, _, schedule) in group {
            let kernel = case.definition.verify().unwrap();
            let compiled = Compiler.compile(&kernel, &target, &Options::default(), &schedule);
            if case.name.starts_with("window") || case.name.starts_with("loop") {
                let usage = (instruction_count(&case.definition), compiled.unwrap().shared_memory_bytes());
                if let Some(prior) = previous.insert(case.name, usage) {
                    assert_eq!(usage, prior);
                }
            } else if window == 32 {
                // A single-use dot no longer needs its own shared tile. Even the unrolled schedules
                // should now fit. Tightening the budget by one byte must reject the same definition.
                let bytes = compiled.unwrap().shared_memory_bytes();
                assert!(bytes <= target.maximum_shared_memory_bytes());
                let limited = schedule.with_maximum_scratch_bytes(bytes - 1);
                assert!(matches!(
                    Compiler.compile(&kernel, &target, &Options::default(), &limited),
                    Err(KernelCompilationError::Compiler(Error::SharedMemory { required, maximum }))
                        if required == bytes && maximum == bytes - 1
                ));
            } else {
                compiled.unwrap();
            }
        }
    }
}

/// Exercise the F32 copy path with an absolute index into a second input and a shorter final window.
#[kernel(requires = matrix.shape()[0] == weights.shape()[0])]
fn weighted_sum(
    #[input(data_type = F32, rank = 2)] matrix: &Array,
    #[input(data_type = F32, rank = 1)] weights: &Array,
    #[output(data_type = F32, shape = [matrix.shape()[1]])] output: &mut Array,
) {
    let mut sums = zeros::<f32>([matrix.shape()[1]]);
    #[pipeline(4096, window = 4, stages = 2)]
    for (i, row) in matrix {
        sums += row * weights.dynamic_index(0, i).load();
    }
    output.store(sums);
}

#[test]
fn test_weighted_sum_admission() {
    use std::path::PathBuf;

    use ryft_cuda::kernels::cutile;
    use ryft_triton::kernels as triton;

    use super::compilers::{MISSING_TILEIRAS, check_mosaic};

    let matrix = ArrayType::new_static(DataType::F32, [7, 128]);
    let weights = ArrayType::new_static(DataType::F32, [7]);
    let definition = weighted_sum::definition(&matrix, &weights).unwrap();
    let kernel = definition.verify().unwrap();
    check_mosaic("weighted_sum", &kernel);
    // Entry-only scratch promotion must not silently turn a copy in a loop into a static snapshot.
    let schedule = KernelSchedule::default();
    let target = triton::Target::Cuda { major: 12, minor: 1 };
    let result = triton::Compiler::new().admit(&kernel, &target, &triton::Options::default(), &schedule);
    assert!(
        matches!(&result, Err(KernelCompilationError::Unsupported { operation: "scratch", location: Some(_), .. })),
        "{result:?}"
    );
    let target = cutile::Target::new(12, 1).unwrap();
    let compiler = cutile::Compiler::new(PathBuf::from(MISSING_TILEIRAS));
    let result = compiler.admit(&kernel, &target, &cutile::Options::default(), &schedule);
    assert!(
        matches!(&result, Err(KernelCompilationError::Unsupported { operation: "scratch", location: Some(_), .. })),
        "{result:?}"
    );
}

/// Each row's contribution depends on its absolute position in the reduction.
fn weighted(rows: usize) -> Case {
    let values = (0..rows * 128).map(|i| (i % 23) as f32).collect::<Vec<_>>();
    let weights = (0..rows).map(|i| (i % 7) as f32 - 3.0).collect::<Vec<_>>();
    let mut expected = vec![0.0f32; 128];
    for (row, weight) in values.as_chunks::<128>().0.iter().zip(&weights) {
        for (sum, value) in expected.iter_mut().zip(row) {
            *sum += weight * value;
        }
    }
    let matrix = Array::matrix(rows, 128, values).unwrap();
    let weights = Array::vector(weights).unwrap();
    let definition = weighted_sum::definition(&matrix.r#type(), &weights.r#type()).unwrap();
    Case::new("weighted_sum", definition, vec![matrix, weights], Array::vector(expected).unwrap())
}

#[test]
fn test_counted_loop() {
    /// Keep the previous row and its index alive across an update. The final index selects the next row.
    #[kernel]
    fn rows<const END: usize>(
        #[input(data_type = I64, rank = 2)] matrix: &Array,
        #[output(data_type = I64, shape = [matrix.shape()[1]])] output: &mut Array,
    ) {
        let mut index = 1i64;
        let mut last = 0i64;
        let mut total = matrix.index(0, 0).load();
        let mut previous = total;
        #[bound(2)]
        while index < scalar::<i64>(END) {
            last = index;
            previous = total;
            total += matrix.dynamic_index(0, index).load();
            index += 1i64;
        }
        output.store(previous + total + matrix.dynamic_index(0, index).load() + last);
    }

    let matrix = Array::matrix(4, 2, vec![1i64, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let empty = rows::definition::<1>(&matrix.r#type()).unwrap();
    let clipped = rows::definition::<4>(&matrix.r#type()).unwrap();
    let cases = [
        Case::new("empty", empty, vec![matrix.clone()], Array::vector(vec![5i64, 8]).unwrap()),
        Case::new("clipped", clipped, vec![matrix], Array::vector(vec![22i64, 28]).unwrap()),
    ];
    for (case, expected) in cases.iter().zip([1..1, 1..3]) {
        case.check();
        let kernel = case.definition.verify().unwrap();
        let entry = case.definition.body().entry_region_ref();
        let loops = entry.instructions_in_closure().filter_map(|(id, _)| kernel.counted_loop(id));
        // The captured reference to the matrix occupies the first position.
        assert_eq!(loops.collect::<Vec<_>>(), [(1, expected)]);
    }
    run(Backend::Mosaic, |runner| {
        for case in &cases {
            let binding = runner.binding(case, KernelSchedule::default(), false).unwrap();
            runner.compile(case, binding).unwrap().execute(case, &case.samples[0]);
        }
    });
}

#[test]
fn test_product_rounding() {
    // The first tile contributes one. The second contributes 2^24 and -2^24. Starting its dot
    // with the previous total would round away the one before the two products cancel.
    let mut left = vec![bf16::from_f32(0.0); 2 * 8 * 16];
    let mut right = vec![bf16::from_f32(0.0); 2 * 16 * 16];
    for row in 0..8 {
        left[row * 16] = bf16::from_f32(1.0);
        let start = (8 + row) * 16;
        left[start..start + 2].fill(bf16::from_f32(4096.0));
    }
    right[..16].fill(bf16::from_f32(1.0));
    right[256..272].fill(bf16::from_f32(4096.0));
    right[272..288].fill(bf16::from_f32(-4096.0));
    let left = Array::from_elements(ArrayType::new_static(DataType::BF16, [1, 2, 8, 16]), &left).unwrap();
    let right = Array::from_elements(ArrayType::new_static(DataType::BF16, [1, 2, 16, 16]), &right).unwrap();
    let expected = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 8, 16]), &[1.0f32; 128]).unwrap();
    let definition = products::compact::definition::<2, 1, 0>(&left.r#type(), &right.r#type()).unwrap();
    let case = Case::new("cancellation", definition, vec![left, right], expected);
    case.check();
    run(Backend::Mosaic, |runner| {
        let binding = runner.binding(&case, KernelSchedule::default(), false).unwrap();
        runner.compile(&case, binding).unwrap().execute(&case, &case.samples[0]);
    });
}

#[test]
fn test_product_tail_on_cuda() {
    // The second reduction exceeds the definition-wide budget of a fully unrolled pipeline.
    let reductions = [weighted(7), weighted(1025)];
    for case in &reductions {
        case.check();
    }
    run(Backend::Mosaic, |runner| {
        let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(2).unwrap());
        for case in &reductions {
            let binding = runner.binding(case, schedule, false).unwrap();
            runner.compile(case, binding).unwrap().execute(case, &case.samples[0]);
        }
        for group in [cases::<1>(3), cases::<2>(3), cases::<3>(3), cases::<7>(3), cases::<9>(3)] {
            for (case, _, _, schedule) in group {
                if case.name.starts_with("loop") {
                    let binding = runner.binding(&case, schedule, false).unwrap();
                    let program = runner.compile(&case, binding).unwrap();
                    for sample in &case.samples {
                        program.execute(&case, sample);
                    }
                }
            }
        }
    });
}

/// Prepare the ordinary matrix product with the same input contract and session as the reloaded loop.
/// Its upload path must provide the same inputs as uploading the two operands separately.
fn prepare_uploads(session: &Session, case: &Case) -> (KernelCatalog<PreparedKernel>, KernelContract) {
    let mesh = session.device_mesh().unwrap();
    let environment = session.kernel_environment(mesh).unwrap();
    let sample = &case.samples[0];
    let types = sample.inputs.iter().map(|input| input.r#type().into_owned()).collect();
    let contract =
        KernelContract::from_kernel(&case.definition.verify().unwrap(), 1, environment, KernelNumerics::Exact, types)
            .unwrap();
    let reference = KernelRegion::new("matrix", CompilationOptions::new(mesh.clone()), |inputs| {
        let inputs = inputs.project_parameters::<ArrayType>()?;
        let dimensions = DotDimensionNumbers::new(vec![1, 3], vec![1, 2], vec![0], vec![0]);
        Ok(vec![inputs[0].dot_with_accumulation_type(&inputs[1], &dimensions, DataType::F32)?.into_value()])
    });
    let budget = KernelTuningBudget::new(1, 0, 1, Duration::from_secs(60)).unwrap();
    let options = KernelSelectionOptions::new(budget, b"matrix uploads").with_expected(vec![sample.expected.clone()]);
    let mut catalog = KernelCatalog::new(0);
    KernelTuner::for_session(session)
        .prepare_contract(
            session,
            &contract,
            reference,
            vec![],
            std::slice::from_ref(&sample.inputs),
            &options,
            &AtomicBool::new(false),
            &mut catalog,
            1,
        )
        .unwrap();
    (catalog, contract)
}

#[test]
fn test_completion_on_cuda() {
    run(Backend::Mosaic, |runner| {
        let (case, _, _, schedule) = cases::<7>(3).into_iter().find(|(case, ..)| case.name == "loop_direct").unwrap();
        let binding = runner.binding(&case, schedule, false).unwrap();
        let program = runner.compile(&case, binding).unwrap();
        let (catalog, contract) = prepare_uploads(&program.upload_session(), &case);
        let selected = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let inputs = program.upload(&case.samples[0]);

        // Alternate the resident and padded operands to expose stale reads on the same executable.
        for budget in [None, Some(Duration::ZERO), Some(Duration::from_millis(1))] {
            for upload in [None, Some(selected.program())] {
                let (outputs, _) = program.invoke_with_polling(&inputs, budget);
                let [output] = outputs.as_slice() else { panic!("expected one product") };
                case.compare(&output.copy_to_host_bytes().unwrap(), &case.samples[0].expected[0]);
                program.execute_with_transfers(&case, &case.samples[1], upload, budget);
            }
        }
        check_inputs(case.name, &inputs, &case.samples[0].inputs);
    });
}
