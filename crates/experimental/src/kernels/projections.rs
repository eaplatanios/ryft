//! Compare paged attention followed by an ordinary output projection with projecting each KV group locally.
//! Both paths round the normalized context to BF16 before reading the same prepared BF16 weights. Each local
//! projection repeats attention for one output tile. A second launch sums the F32 partials across KV groups.
//! No worker waits for another block and no partially reduced output crosses the measured boundary.

use pretty_assertions::assert_eq;
use ryft::bf16;
use ryft_core::{Array, ArrayIrType, ArrayType, DataType, Typed};
use ryft_kernels::{KernelDefinition, KernelParameterAccess};

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::adapters::{TritonResult, check_cutile, check_mosaic, check_triton};
use super::attention::{PROJECTION_TILE, merge_projection, projected_paged_decode};
use super::megakernel::schedules;
use super::qualification::{Sample, compare_attention, decoder};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::sweep::label;
use super::workloads::{Pattern, Workload};

/// The small cases exercise masked output tiles. At hidden width 2304, six groups match Mini's context
/// width and eight match its KV head count. The example uses four query heads per group throughout.
const SHAPES: [(Workload, usize); 5] = [
    (Workload::new(1, 1, 2, 3, 16), 17),
    (Workload::new(3, 2, 4, 1, 64), 127),
    (Workload::new(1, 6, 2, 2, 16), 2304),
    (Workload::new(1, 8, 2, 2, 16), 2304),
    (Workload::new(4, 8, 4, 4, 32), 2304),
];

/// Four width-128 query heads share one group of KV pages.
const CHANNELS: usize = 4 * 128;

/// Use distinct dyadic coefficients for each channel. The values in the page pool have alternating signs.
/// Reverse some products to exercise cancellation while keeping the final result well conditioned.
fn weights(groups: usize, hidden: usize) -> Array {
    let width = groups * CHANNELS;
    let mut state = 0x917aa9b5u32;
    let values = (0..hidden * width)
        .map(|index| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let negative = (index + index / width) % 2 == 1;
            let factor = if negative ^ (state & 7 == 0) { -1.0 } else { 1.0 };
            bf16::from_f32(factor * (1 + (state >> 28)) as f32 / 512.0)
        })
        .collect();
    Array::matrix(hidden, width, values).unwrap()
}

/// Compute the per-group contributions and the unpartitioned dot independently of the kernel operations.
/// Use the rounded BF16 context and sum in F64. The final dot never reads a rounded partial.
fn reference(context: &Array, weights: &Array) -> (Array, Array) {
    let [hidden, width] = weights.r#type().static_dimensions().unwrap()[..] else { unreachable!() };
    let [rows, heads, channels] = context.r#type().static_dimensions().unwrap()[..] else { unreachable!() };
    assert_eq!(heads * channels, width);
    assert_eq!(width % CHANNELS, 0);
    let groups = width / CHANNELS;
    let values = context.elements::<bf16>().unwrap();
    let weights = weights.elements::<bf16>().unwrap();
    let mut partials = vec![0f32; rows * groups * hidden];
    let mut output = Vec::with_capacity(rows * hidden);
    for (row, context) in values.chunks_exact(width).enumerate() {
        let context = context.as_chunks::<CHANNELS>().0;
        for (column, weight) in weights.chunks_exact(width).enumerate() {
            let mut total = 0f64;
            for (group, (input, weight)) in context.iter().zip(weight.as_chunks::<CHANNELS>().0).enumerate() {
                let sum = input.iter().zip(weight).map(|(x, y)| x.to_f64() * y.to_f64()).sum::<f64>();
                partials[(row * groups + group) * hidden + column] = sum as f32;
                total += sum;
            }
            output.push(bf16::from_f64(total));
        }
    }
    let partial_type = ArrayType::new_static(DataType::F32, [rows, groups, hidden]);
    (Array::from_elements(partial_type, &partials).unwrap(), Array::matrix(rows, hidden, output).unwrap())
}

/// Bind the reduction directly to the producer's output layout.
fn definitions(sample: &Sample, weights: &ArrayType) -> [KernelDefinition; 2] {
    let [queries, keys, values, table, lengths] = &sample.inputs[..] else { unreachable!() };
    let projected = projected_paged_decode::definition(
        &queries.r#type(),
        &keys.r#type(),
        &values.r#type(),
        &table.r#type(),
        &lengths.r#type(),
        weights,
    )
    .unwrap();
    let outputs = projected.operation().output_types();
    let [ArrayIrType::Array(partials)] = &outputs[..] else { unreachable!() };
    [projected, merge_projection::definition(partials).unwrap()]
}

#[test]
fn test_reference() {
    // Rounding the first partial to BF16 would lose exactly half a unit in the last place.
    let context_type = ArrayType::new_static(DataType::BF16, [1, 8, 128]);
    let context = Array::from_elements(context_type, &[bf16::ONE; 2 * CHANNELS]).unwrap();
    let mut weights = vec![bf16::ZERO; 4 * CHANNELS];
    weights[0] = bf16::ONE;
    weights[1] = bf16::from_f32(1.0 / 256.0);
    weights[CHANNELS] = weights[1];
    weights[2 * CHANNELS] = bf16::ONE;
    weights[3 * CHANNELS] = bf16::from_f32(-1.0);
    let (partials, output) = reference(&context, &Array::matrix(2, 2 * CHANNELS, weights).unwrap());
    assert_eq!(partials.elements::<f32>().unwrap(), [257.0 / 256.0, 1.0, 1.0 / 256.0, -1.0]);
    assert_eq!(output.elements::<bf16>().unwrap(), [bf16::from_f32(129.0 / 128.0), bf16::ZERO]);
}

#[test]
fn test_definitions() {
    for (shape, hidden) in SHAPES {
        let weights = ArrayType::new_static(DataType::BF16, [hidden, shape.groups() * CHANNELS]);
        let sample = shape.sample(Pattern::Empty);
        let [projected, merge] = definitions(&sample, &weights);
        let mut inputs = sample
            .inputs
            .iter()
            .map(|array| ArrayIrType::Array(array.r#type().into_owned()))
            .collect::<Vec<_>>();
        inputs.push(ArrayIrType::Array(weights));
        assert_eq!(projected.operation().input_types(), inputs);
        let tiles = shape.rows() * hidden.div_ceil(PROJECTION_TILE);
        assert_eq!(projected.operation().grid().parallel_count(), Some(tiles * shape.groups()));
        assert_eq!(merge.operation().grid().parallel_count(), Some(tiles));
        let partials = ArrayType::new_static(DataType::F32, [shape.rows(), shape.groups(), hidden]);
        let output = ArrayType::new_static(DataType::BF16, [shape.rows(), hidden]);
        assert_eq!(projected.operation().output_types(), [ArrayIrType::Array(partials)]);
        assert_eq!(projected.operation().output_types(), merge.operation().input_types());
        assert_eq!(merge.operation().output_types(), [ArrayIrType::Array(output)]);
        for (definition, readers) in [(projected, 6), (merge, 1)] {
            definition.verify().unwrap();
            let parameters = definition.references().parameters();
            let access = parameters.iter().flatten().map(|p| (p.access(), p.is_mutated())).collect::<Vec<_>>();
            let mut expected = vec![(KernelParameterAccess::ReadOnly, false); readers];
            expected.push((KernelParameterAccess::WriteOnly, true));
            assert_eq!(access, expected);
        }
    }
}

#[test]
fn test_projections_on_host() {
    for (shape, pattern, hidden) in [
        (Workload::new(1, 1, 2, 1, 16), Pattern::Empty, 1),
        (Workload::new(2, 2, 2, 1, 16), Pattern::Skewed, 17),
        (Workload::new(1, 3, 3, 1, 16), Pattern::Rescale, 16),
    ] {
        let sample = shape.sample(pattern);
        let weights = weights(shape.groups(), hidden);
        let [projected, merge] = definitions(&sample, &weights.r#type());
        // Check F32 partials against the same rounded attention values. A change of one BF16 unit in
        // the context can exceed the much tighter F32 dot tolerance. Check the full output independently.
        let [_, _, fused] = schedules(decoder::<1>("bounded", vec![sample.clone()]));
        let context = fused.definition.interpret(sample.inputs.clone(), 1024).unwrap().remove(0);
        compare_attention("context", &context.logical_bytes(), &sample.expected[3]);
        let (expected, _) = reference(&context, &weights);
        let (_, output) = reference(&sample.expected[3], &weights);
        let mut inputs = sample.inputs;
        inputs.push(weights);
        let partials = projected.interpret(inputs, 1024).unwrap();
        assert_eq!(partials[0].r#type(), expected.r#type());
        compare_attention("projected", &partials[0].logical_bytes(), &expected);
        let result = merge.interpret(partials, 1024).unwrap();
        assert_eq!(result[0].r#type(), output.r#type());
        compare_attention("merge_projection", &result[0].logical_bytes(), &output);
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_projection_admission() {
    for (shape, hidden) in SHAPES {
        let weights = ArrayType::new_static(DataType::BF16, [hidden, shape.groups() * CHANNELS]);
        let sample = shape.sample(Pattern::Empty);
        let name = format!("{}h{hidden}", label(shape));
        for definition in definitions(&sample, &weights) {
            let kernel = definition.verify().unwrap();
            assert!(!matches!(check_triton(&name, &kernel), TritonResult::MissingBarrier));
            check_cutile(&name, &kernel);
            check_mosaic(&name, &kernel);
        }
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_projections_on_cuda() {
    device::measure();
}

/// Reload each candidate once and leave input upload, validation and logging outside the measured calls.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod device {
    use std::env;

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Typed};
    use ryft_kernels::KernelSchedule;
    use ryft_xla::KernelStagingContext;

    use super::super::attention_xla;
    use super::super::execution::{Backend, DeviceRunner, Program, run};
    use super::super::sweep::{label, orders};
    use super::{Pattern, SHAPES, Workload, compare_attention, decoder, definitions, reference, schedules, weights};

    /// One complete attention and output projection, including any partials and their consumer.
    struct Candidate {
        /// Stable label for the paired timings and trace.
        name: &'static str,

        /// Reloaded executable taking all six resident inputs.
        program: Program,

        /// Number of explicit Ryft kernels. XLA chooses all additional fusions and library calls.
        launches: usize,
    }

    /// Vary the implementation of the projection boundary while retaining one six-input signature.
    fn compile(runner: &DeviceRunner, label: &str, shape: Workload, weights: &Array) -> Vec<Candidate> {
        let backend = runner.backend;
        let sample = shape.sample(Pattern::Empty);
        let [projected, merge] = definitions(&sample, &weights.r#type());
        let inputs = projected.operation().input_types();
        eprintln!("projection_config {backend:?} {label} xla");
        let xla = runner.compile_inputs("xla", inputs.clone(), None, None, attention_xla::decode_and_project).unwrap();
        let mut programs = vec![Candidate { name: "xla", program: xla, launches: 0 }];
        let guarded = decoder::<0>("guarded", vec![sample.clone()]);
        let [bounded, _, fused] = schedules(decoder::<1>("bounded", vec![sample]));
        for case in [guarded, bounded, fused] {
            eprintln!("projection_config {backend:?} {label} {}", case.name);
            let binding = runner.binding(&case, KernelSchedule::default(), false).unwrap();
            let program = runner
                .compile_inputs(case.name, inputs.clone(), Some(binding), None, |mut inputs| {
                    let weights = inputs.pop().unwrap();
                    let context = inputs[0].context();
                    let mut outputs = context.stage_kernel(&case.definition, &inputs)?;
                    if let Some(merge) = &case.merge {
                        outputs = context.stage_kernel(merge, &outputs)?;
                    }
                    outputs.push(weights);
                    attention_xla::project(outputs)
                })
                .unwrap();
            programs.push(Candidate { name: case.name, program, launches: if case.merge.is_some() { 2 } else { 1 } });
        }
        eprintln!("projection_config {backend:?} {label} projected");
        let binding = runner
            .binding_for(&[&projected, &merge], KernelSchedule::default(), false)
            .unwrap_or_else(|error| panic!("{backend:?} {label} projected admission failed, {error}"));
        let program = runner
            .compile_inputs("projected", inputs, Some(binding), None, |inputs| {
                let context = inputs[0].context();
                let partials = context.stage_kernel(&projected, &inputs)?;
                context.stage_kernel(&merge, &partials)
            })
            .unwrap();
        programs.push(Candidate { name: "projected", program, launches: 2 });
        programs
    }

    /// The outer readback intervals identify each candidate's launch sequence in a CUDA trace. Only the
    /// middle interval contains paired rounds. Host and device clocks can have unrelated origins.
    fn compare(id: &str, programs: &[Candidate], inputs: &[Array], expected: &Array, index: usize, reverse: bool) {
        let first = &programs[0].program;
        let resident = first.upload_inputs(inputs);
        let marker = first.upload_inputs(&[Array::vector(vec![0u32; 257 + index]).unwrap()]);
        let bytes = 4 * (257 + index);
        let mark = || assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), bytes);
        let validate = |phase: &str| {
            for candidate in programs {
                let name = candidate.name;
                let (outputs, _) = candidate.program.invoke(&resident);
                let [output] = outputs.as_slice() else { panic!("expected one output from {name}") };
                assert_eq!(output.data_type(), expected.r#type().data_type());
                assert_eq!(output.r#type().static_dimensions(), expected.r#type().static_dimensions());
                let bytes = output.copy_to_host_bytes().unwrap();
                eprintln!("projection_validate {id} {phase} {name} {}", bytes.len());
                compare_attention(name, &bytes, expected);
            }
        };
        let cycle = orders(programs.len(), reverse);
        let warmups = 2 * cycle.len();
        let rounds = 40usize.div_ceil(cycle.len()) * cycle.len();
        let names = programs.iter().map(|candidate| candidate.name).collect::<Vec<_>>();
        let counts = programs.iter().map(|candidate| candidate.launches).collect::<Vec<_>>();
        let mut times = vec![vec![0u128; rounds]; programs.len()];
        eprintln!("projection_begin {id} {rounds} {warmups} {names:?}");
        eprintln!("projection_order {id} {cycle:?}");
        eprintln!("projection_marker {id} {bytes} {counts:?}");
        mark();
        validate("before");
        mark();
        for round in 0..warmups + rounds {
            for &candidate in &cycle[round % cycle.len()] {
                let (_, elapsed) = programs[candidate].program.invoke(&resident);
                if round >= warmups {
                    times[candidate][round - warmups] = elapsed.as_nanos();
                }
            }
        }
        mark();
        validate("after");
        mark();
        for (index, (input, original)) in resident.iter().zip(inputs).enumerate() {
            assert!(input.copy_to_host_bytes().unwrap() == original.storage_bytes(), "{id} changed input {index}");
        }
        eprintln!("projection_end {id}");
        for (name, samples) in names.into_iter().zip(times) {
            eprintln!("projection_ns {id} {name} {samples:?}");
        }
    }

    /// Keep compiled schedules and weights fixed across the runtime length and page permutations.
    pub(super) fn measure() {
        let Ok(direction) = env::var("RYFT_KERNEL_PROJECTIONS") else { return };
        let reverse = match direction.as_str() {
            "forward" => false,
            "reverse" => true,
            _ => panic!("expected forward or reverse"),
        };
        let mut backends = [Backend::Triton, Backend::CuTile, Backend::Mosaic];
        let mut shapes = SHAPES;
        let mut patterns = Pattern::ALL;
        if reverse {
            backends.reverse();
            shapes.reverse();
            patterns.reverse();
        }
        let shape_filter = env::var("RYFT_KERNEL_PROJECTIONS_SHAPE").ok();
        let pattern_filter = env::var("RYFT_KERNEL_PROJECTIONS_PATTERN").ok();
        let mut series = 0;
        for backend in backends {
            run(backend, |runner| {
                for (shape, hidden) in shapes {
                    let label = format!("{}h{hidden}", label(shape));
                    if shape_filter.as_ref().is_some_and(|name| name != &label) {
                        continue;
                    }
                    let weights = weights(shape.groups(), hidden);
                    let programs = compile(runner, &label, shape, &weights);
                    for pattern in patterns {
                        if pattern_filter.as_ref().is_some_and(|name| name != pattern.name()) {
                            continue;
                        }
                        let id = format!("{backend:?} {label} {}", pattern.name());
                        eprintln!("projection_lengths {id} {:?}", shape.lengths(pattern));
                        let mut sample = shape.sample(pattern);
                        let (_, expected) = reference(&sample.expected[3], &weights);
                        sample.inputs.push(weights.clone());
                        compare(&id, &programs, &sample.inputs, &expected, series, reverse);
                        series += 1;
                    }
                }
            });
        }
        assert!(series > 0, "enable a CUDA 13 adapter and select a registered shape and pattern");
        eprintln!("projection_series {series}");
    }
}
