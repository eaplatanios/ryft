//! Static assignment of consecutive vector tiles to a bounded number of independent workers.
//!
//! Each output contains the input value plus the logical task number. Computing that number in the kernel
//! body makes an addressing error visible even when the input and output windows have the same permutation.
//! The control launches one parallel program per task. The flat assignment launches one per worker, with
//! sequential steps. Neither implementation needs scratch, a queue or synchronization between workers.

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{Array, ArrayType, DataType, DimensionBounds, DimensionVariable};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use ryft_kernels::KernelSchedule;
use ryft_kernels::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelDefinition, KernelInitializationError};

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::execution::{Backend, DeviceRunner, run};
use super::qualification::{Case, Sample};

/// The last of 17 tasks has only 15 live lanes. A launch of 64 workers leaves 47 completely idle.
const SMALL: usize = 16 * 32 + 15;

/// The last of 10,001 tasks of width 32 has 17 live lanes. The same vector needs 2,501 tasks of width 128.
const LARGE: usize = 10_000 * 32 + 17;

/// Runs one program per tile, including a masked final tile.
#[kernel(grid(task = input.shape()[0].div_ceil(WIDTH)))]
fn direct<const WIDTH: usize>(
    #[input(data_type = U32, rank = 1, block = [WIDTH], index = [task], boundary = masked)] input: &Array,
    #[output(data_type = U32, shape = [input.shape()[0]], block = [WIDTH], index = [task], boundary = masked)]
    output: &mut Array,
) {
    output.store(input.load_or(0u32) + (task as u32));
}

/// The worker number is the low digit of the task number. An incomplete last step can include an entirely
/// masked tile as well as a partially live tile. Specialize the step count before verifying either mapping.
#[kernel(grid(worker = WORKERS, step = sequential(symbolic(steps))))]
fn flat<const WIDTH: usize, const WORKERS: usize>(
    #[input(data_type = U32, rank = 1, block = [WIDTH], index = [worker + WORKERS * step], boundary = masked)]
    input: &Array,
    #[output(
        data_type = U32,
        shape = [input.shape()[0]],
        block = [WIDTH],
        index = [worker + WORKERS * step],
        boundary = masked,
    )]
    output: &mut Array,
) {
    let task = (worker as u32) + scalar::<u32>(WORKERS) * (step as u32);
    output.store(input.load_or(0u32) + task);
}

/// Processes two independent input streams in one launch. With two live inputs, stage the next load before
/// consuming the current tile. With one, finish the first store before loading the second tile. Native compilers
/// may reschedule the operations. Neither specialization relies on an asynchronous copy or a schedule hint.
#[kernel(
    grid(worker = 128, step = sequential(left.shape()[0].div_ceil(128).div_ceil(128))),
    requires = right.shape()[0] <= left.shape()[0],
)]
fn pair<const BUFFERS: usize>(
    #[input(data_type = U32, rank = 1, block = [128], index = [worker + 128 * step], boundary = masked)] left: &Array,
    #[input(data_type = U32, rank = 1, block = [128], index = [worker + 128 * step], boundary = masked)] right: &Array,
    #[output(
        data_type = U32, shape = [left.shape()[0]], block = [128], index = [worker + 128 * step], boundary = masked,
    )]
    first: &mut Array,
    #[output(
        data_type = U32, shape = [right.shape()[0]], block = [128], index = [worker + 128 * step], boundary = masked,
    )]
    second: &mut Array,
) {
    let task = (worker as u32) + 128u32 * (step as u32);
    let current = left.load_or(0u32);
    #[specialize]
    if BUFFERS == 2 {
        let next = right.load_or(0u32);
        first.store(current + task);
        second.store(next + task);
    } else {
        first.store(current + task);
        second.store(right.load_or(0u32) + task);
    }
}

/// Creates distinct, non-zero input values. The scalar oracle derives the task number from the element position,
/// independently of the grid dimensions or visit order.
fn sample(length: usize, width: usize, bias: u32) -> Sample {
    let values = (0..length).map(|index| 3 * index as u32 + bias).collect::<Vec<_>>();
    let expected = values.iter().enumerate().map(|(index, value)| value + (index / width) as u32).collect::<Vec<_>>();
    Sample { inputs: vec![Array::vector(values).unwrap()], expected: vec![Array::vector(expected).unwrap()] }
}

/// Specializes the grid after a round trip through the kernel source representation.
fn assignment<const WIDTH: usize, const WORKERS: usize>(input: &ArrayType, tasks: usize) -> (usize, KernelDefinition) {
    let steps = tasks.div_ceil(WORKERS);
    let bound = DimensionVariable::new("steps", DimensionBounds::non_negative(Some(steps + 1)).unwrap());
    let definition = flat::definition::<WIDTH, WORKERS>(input, &bound).unwrap();
    let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
    assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
    (WORKERS, restored.specialize_grid(&[WORKERS, steps]).unwrap())
}

/// Pairs the direct control with three worker counts for the same shape, tile width and input data.
fn assignments<const WIDTH: usize>(length: usize) -> [(usize, Case); 4] {
    let shape = ArrayType::new_static(DataType::U32, [length]);
    let tasks = length.div_ceil(WIDTH);
    let control = (tasks, direct::definition::<WIDTH>(&shape).unwrap());
    let [first, second, third] = if length == LARGE {
        [
            assignment::<WIDTH, 32>(&shape, tasks),
            assignment::<WIDTH, 128>(&shape, tasks),
            assignment::<WIDTH, 1024>(&shape, tasks),
        ]
    } else {
        [
            assignment::<WIDTH, 1>(&shape, tasks),
            assignment::<WIDTH, 4>(&shape, tasks),
            assignment::<WIDTH, 64>(&shape, tasks),
        ]
    };
    let samples = vec![sample(length, WIDTH, 1), sample(length, WIDTH, 103)];
    [control, first, second, third].map(|(workers, definition)| {
        let name = if definition.operation().grid().rank() == 1 { "direct" } else { "flat" };
        (workers, Case { name, definition, merge: None, samples: samples.clone() })
    })
}

/// Splits the wide input into two streams with independent task numbers. The shorter one ends exactly on a tile
/// boundary and the longer one has a final tile with only 17 live lanes.
fn buffering() -> [(usize, Case); 2] {
    let right = 160_000;
    let left = LARGE - right;
    let samples = [1, 103]
        .map(|bias| {
            let mut first = sample(left, 128, bias);
            let second = sample(right, 128, bias + 17);
            first.inputs.extend(second.inputs);
            first.expected.extend(second.expected);
            first
        })
        .to_vec();
    let left = ArrayType::new_static(DataType::U32, [left]);
    let right = ArrayType::new_static(DataType::U32, [right]);
    let single = pair::definition::<1>(&left, &right).unwrap();
    let double = pair::definition::<2>(&left, &right).unwrap();
    [("single", single), ("double", double)]
        .map(|(name, definition)| (128, Case { name, definition, merge: None, samples: samples.clone() }))
}

/// Exercise two different inputs on the same reloaded executable for each assignment.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
fn qualify<const N: usize>(runner: &DeviceRunner, cases: [(usize, Case); N]) {
    for (_, case) in cases {
        let binding = runner.binding(&case, KernelSchedule::default(), false).unwrap();
        let program = runner.compile(&case, binding).unwrap();
        for sample in &case.samples {
            program.execute(&case, sample);
        }
    }
}

#[test]
fn test_flat() {
    // Three steps of four workers can cover only twelve of the seventeen tasks.
    let steps = DimensionVariable::new("steps", DimensionBounds::non_negative(Some(6)).unwrap());
    let definition = flat::definition::<32, 4>(&ArrayType::new_static(DataType::U32, [SMALL]), &steps).unwrap();
    assert_eq!(
        definition.verify().unwrap_err(),
        KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" },
    );
    let incomplete = definition.specialize_grid(&[4, 3]).unwrap();
    assert_eq!(incomplete.verify().unwrap_err(), KernelInitializationError::IncompleteOutput { parameter: 1 });
    // Empty grids execute no body. The exact multiple and the partial tile cover both kinds of final step.
    for length in [0, 1, 16 * 32, SMALL] {
        for (_, case) in assignments::<32>(length) {
            case.definition.verify_with_limit(0).unwrap();
            case.check();
        }
    }
}

#[test]
fn test_flat_large_grid() {
    let cases = assignments::<32>(LARGE);
    for (workers, case) in &cases {
        let grid = case.definition.operation().grid();
        let extents = grid.static_extents().unwrap();
        let programs = grid.points(&extents).unwrap().len();
        assert!(programs > DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS);
        if case.name == "flat" {
            assert_eq!(extents, vec![*workers, LARGE.div_ceil(32).div_ceil(*workers)]);
            for parameter in case.definition.operation().parameters() {
                assert!(parameter.mapping().has_mixed_radix_tiling(grid));
            }
        }
        case.definition.verify_with_limit(0).unwrap();
    }
    // Replay all programs of one large assignment, including the entirely masked final windows.
    let (workers, case) = &cases[2];
    let sample = &case.samples[0];
    let programs = workers * LARGE.div_ceil(32).div_ceil(*workers);
    assert_eq!(case.definition.interpret(sample.inputs.clone(), programs).unwrap(), sample.expected);
}

#[test]
fn test_pair() {
    let cases = buffering();
    let [(_, single), (_, double)] = &cases;
    assert_eq!(single.definition.operation().grid(), double.definition.operation().grid());
    assert_ne!(single.definition.semantic_key().unwrap(), double.definition.semantic_key().unwrap());
    for (_, case) in cases {
        let grid = case.definition.operation().grid();
        assert_eq!(grid.static_extents(), Some(vec![128, 10]));
        case.definition.verify_with_limit(0).unwrap();
        let sample = &case.samples[0];
        assert_eq!(case.definition.interpret(sample.inputs.clone(), 1280).unwrap(), sample.expected);
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_compiler_admission() {
    let cases = [assignments::<32>(SMALL), assignments::<32>(LARGE), assignments::<128>(LARGE)];
    for (_, case) in cases.into_iter().flatten().chain(buffering()) {
        let kernel = case.definition.verify_with_limit(0).unwrap();
        check_mosaic(case.name, &kernel);
        check_cutile(case.name, &kernel);
        assert!(!matches!(check_triton(case.name, &kernel), TritonResult::MissingBarrier));
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_workers_on_cuda() {
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            qualify(runner, assignments::<32>(SMALL));
            qualify(runner, assignments::<32>(LARGE));
            qualify(runner, assignments::<128>(LARGE));
            qualify(runner, buffering());
        });
    }
}
