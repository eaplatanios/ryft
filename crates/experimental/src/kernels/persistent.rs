//! Bounded workers with independent state rows. No worker waits for another to be scheduled.

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{Array, ArrayType, DataType, Typed};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use ryft_kernels::KernelSchedule;
use ryft_kernels::{KernelDebugOptions, WAIT_OPERATION_NAME};

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::execution::{Backend, run};
use super::qualification::{Case, Sample};

/// Each task produces a private tile, reads the previous state during the copy and consumes the tile
/// only after waiting. Every round finishes the last read before the worker can reuse the slot.
#[kernel(
    grid(task = cyclic(WORKERS, input.shape()[0].div_ceil(WORKERS))),
    requires = input.shape()[0] == state.shape()[0] && input.shape()[1] == 128 && state.shape()[1] == 128
)]
fn consume<const WORKERS: usize>(
    #[input(data_type = F32, rank = 2, block = [1, 128], index = [task, 0])] input: &Array,
    #[inout(data_type = F32, rank = 2, block = [1, 128], index = [task, 0])] state: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0], 128], block = [1, 128], index = [task, 0])] energy: &mut Array,
) {
    let slot = scratch_aligned::<f32>([1, 128], 16);
    let pending = input.copy_to(slot);
    let previous = state.load();
    pending.wait();
    let tile = slot.load();
    state.store(previous * 0.5f32 + tile);
    energy.store(tile * tile);
}

/// The packed input is immutable. An empty sequence can start one past the final live row.
/// Padded task slots load a zero length, execute no iterations and perform no writes.
#[kernel(
    grid(task = cyclic(WORKERS, lengths.shape()[0].div_ceil(WORKERS * CHUNK), CHUNK)),
    requires = starts.shape()[0] == lengths.shape()[0] && lengths.shape()[0] == seed.shape()[0]
        && values.shape()[1] == 128 && seed.shape()[1] == 128
)]
fn scan<const WORKERS: usize, const CHUNK: usize>(
    #[input(data_type = F32, rank = 2)] values: &Array,
    #[input(data_type = I32, rank = 1, block = [1], index = [task], boundary = masked)] starts: &Array,
    #[input(data_type = I32, rank = 1, block = [1], index = [task], boundary = masked)] lengths: &Array,
    #[input(data_type = F32, rank = 2, block = [1, 128], index = [task, 0], boundary = masked)] seed: &Array,
    #[output(data_type = F32, shape = [seed.shape()[0], 128], block = [1, 128], index = [task, 0], boundary = masked)]
    state: &mut Array,
    #[output(data_type = F32, shape = [seed.shape()[0], 128], block = [1, 128], index = [task, 0], boundary = masked)]
    delta: &mut Array,
) {
    let start = starts.load_or(0i32).reshape([]);
    let length = lengths.load_or(0i32).reshape([]);
    let previous = seed.load_or(0.0f32).reshape([128]);
    let mut current = previous;
    let mut step = 0i32;
    #[bound(64)]
    while step < length {
        current = current * 0.5f32 + values.dynamic_index(0, start + step).load();
        step += 1i32;
    }
    state.store(current.reshape([1, 128]));
    delta.store((current - previous).reshape([1, 128]));
}

/// Use the same packed rows and changed requests as the Triton controls in `megakernel_workers.py`.
/// Compute the reference one channel at a time, independently of the launch geometry.
fn samples(count: usize, ragged: bool) -> Vec<Sample> {
    let lengths = [0, 1].map(|phase| {
        (0..count)
            .map(|task| if ragged { [64, 5, 5, 5, 0, 0, 0, 0][(task + phase) % 8] } else { 1 })
            .collect::<Vec<i32>>()
    });
    let capacity = lengths.iter().map(|v| v.iter().sum::<i32>() as usize).max().unwrap().max(1);
    let mut samples = Vec::new();
    for (phase, lengths) in lengths.into_iter().enumerate() {
        let mut starts = Vec::new();
        let mut rows = 0;
        for &length in &lengths {
            starts.push(rows as i32);
            rows += length as usize;
        }
        let mut values = (0..rows * 128).map(|i| ((i % 29 + phase) as f32) - 14.0).collect::<Vec<_>>();
        let mut initial = Vec::new();
        let mut updated = Vec::new();
        let mut output = Vec::new();
        for (task, (&start, &length)) in starts.iter().zip(&lengths).enumerate() {
            for lane in 0..128 {
                let previous = ((task * 128 + lane) % 17 + phase) as f32 - 8.0;
                let mut current = previous;
                for row in start..start + length {
                    current = current * 0.5 + values[row as usize * 128 + lane];
                }
                initial.push(previous);
                updated.push(current);
                output.push(if ragged {
                    current - previous
                } else {
                    let tile = values[task * 128 + lane];
                    tile * tile
                });
            }
        }
        // Both phases share the same executable. Poison unused rows, including the empty request.
        values.resize(capacity * 128, f32::NAN);
        let mut inputs = vec![Array::matrix(capacity, 128, values).unwrap()];
        if ragged {
            inputs.extend([Array::vector(starts).unwrap(), Array::vector(lengths).unwrap()]);
        }
        inputs.push(Array::matrix(count, 128, initial).unwrap());
        let expected = vec![Array::matrix(count, 128, updated).unwrap(), Array::matrix(count, 128, output).unwrap()];
        samples.push(Sample { inputs, expected });
    }
    samples
}

fn producer_consumer<const WORKERS: usize>(count: usize) -> Case {
    let ty = ArrayType::new_static(DataType::F32, [count, 128]);
    let definition = consume::definition::<WORKERS>(&ty, &ty).unwrap();
    Case { name: "producer_consumer", definition, merge: None, samples: samples(count, false) }
}

fn sequences<const WORKERS: usize, const CHUNK: usize>(count: usize) -> Case {
    let samples = samples(count, true);
    let inputs = &samples[0].inputs;
    let definition = scan::definition::<WORKERS, CHUNK>(
        &inputs[0].r#type(),
        &inputs[1].r#type(),
        &inputs[2].r#type(),
        &inputs[3].r#type(),
    )
    .unwrap();
    Case { name: "ragged_workers", definition, merge: None, samples }
}

#[test]
fn test_persistent_worker_replay() {
    let case = producer_consumer::<2>(6);
    case.check();
    let definition = &case.definition;
    let steps = definition.body().entry_region_ref().instructions().len();
    let options = KernelDebugOptions::new().with_maximum_programs(6).with_maximum_steps(6 * (steps + 1));
    let order = [3, 4, 5, 0, 1, 2]
        .into_iter()
        .flat_map(|point| std::iter::repeat_n(point, steps))
        .collect::<Vec<_>>();
    for sample in &case.samples {
        let replay =
            |order: &[usize]| definition.interpret_interleaving(sample.inputs.clone(), &options, order).unwrap();
        let serial = replay(&order);
        assert_eq!(serial.result().as_ref().unwrap(), &sample.expected);
        assert_eq!(serial.trace().iter().filter(|entry| entry.operation() == WAIT_OPERATION_NAME).count(), 6);
        for run in definition.interpret_random_interleavings(sample.inputs.clone(), &options, 8, 42).unwrap() {
            assert_eq!(run.result().as_ref().unwrap(), &sample.expected);
            assert_eq!(replay(run.order()), run);
        }
    }

    let mut inputs = case.samples[0].inputs.clone();
    inputs[0] = Array::matrix(6, 128, vec![f32::NAN; 6 * 128]).unwrap();
    let options = options.with_nan_checks(true);
    let failure = definition.interpret_interleaving(inputs.clone(), &options, &order).unwrap();
    assert!(failure.result().is_err());
    assert!(!failure.trace().is_empty());
    assert!(failure.trace().len() < order.len());
    assert_eq!(failure.order(), order);
    assert_eq!(definition.interpret_interleaving(inputs, &options, failure.order()), Ok(failure));
}

#[test]
fn test_persistent_worker_tails() {
    for count in [0, 1, 8, 9, 17] {
        sequences::<4, 1>(count).check();
        sequences::<4, 2>(count).check();
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_producer_consumer_on_cuda() {
    for backend in [Backend::Triton, Backend::Mosaic, Backend::CuTile] {
        run(backend, |runner| {
            for case in [producer_consumer::<2>(6), producer_consumer::<2048>(4096)] {
                let binding = runner.binding(&case, KernelSchedule::default(), false).unwrap();
                let program = runner.compile(&case, binding).unwrap();
                for sample in &case.samples {
                    program.execute(&case, sample);
                }
            }
        });
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_persistent_sequences_on_triton() {
    run(Backend::Triton, |runner| {
        for case in [sequences::<192, 1>(257), sequences::<192, 2>(257), sequences::<192, 1>(1536)] {
            let binding = runner.binding(&case, KernelSchedule::default(), false).unwrap();
            let program = runner.compile(&case, binding).unwrap();
            for sample in &case.samples {
                program.execute(&case, sample);
            }
        }
    });
}
