//! Compare paged attention followed by an ordinary output projection with projecting each KV group locally.
//! Both paths round the normalized context to BF16 before reading the same prepared BF16 weights. Each local
//! projection repeats attention for one output tile. A second launch sums the F32 partials across KV groups.
//! The host reference checks both the partials and the final projection independently.

use pretty_assertions::assert_eq;
use ryft::bf16;
use ryft_core::{Array, ArrayIrType, ArrayType, DataType, Typed};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use ryft_kernels::{KernelCallContext, KernelSchedule};
use ryft_kernels::{KernelDefinition, KernelParameterAccess};

use super::attention::{PROJECTION_TILE, merge_projection, projected_paged_decode};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::execution::{DeviceRunner, Program};
use super::megakernel::schedules;
use super::qualification::{Sample, compare_attention, decoder};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::sweep::label;
use super::workloads::{Pattern, Workload};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::{attention_xla, megakernel};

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
    use super::execution::{Backend, run};

    if std::env::var("RYFT_KERNEL_PROJECTIONS").as_deref() != Ok("1") {
        return;
    }
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            for (shape, hidden) in SHAPES {
                let weights = weights(shape.groups(), hidden);
                let programs = compile(runner, shape, &weights);
                for pattern in Pattern::ALL {
                    let mut sample = shape.sample(pattern);
                    let (_, expected) = reference(&sample.expected[3], &weights);
                    sample.inputs.push(weights.clone());
                    for (name, program) in &programs {
                        program.check_attention(name, &sample.inputs, &expected);
                    }
                }
            }
            launched = true;
        });
    }
    assert!(launched, "enable a CUDA 13 adapter for the projection checks");
}

/// Vary the implementation of the projection while retaining one six-input signature.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
fn compile(runner: &DeviceRunner, shape: Workload, weights: &Array) -> Vec<(&'static str, Program)> {
    let sample = shape.sample(Pattern::Empty);
    let [projected, merge] = definitions(&sample, &weights.r#type());
    let inputs = projected.operation().input_types();
    let xla = runner.compile_inputs("xla", inputs.clone(), None, None, attention_xla::decode_and_project).unwrap();
    let mut programs = vec![("xla", xla)];
    let guarded = decoder::<0>("guarded", vec![sample.clone()]);
    let [bounded, _, fused] = schedules(decoder::<1>("bounded", vec![sample]));
    for case in [guarded, bounded, fused] {
        let binding = runner.binding(&case, KernelSchedule::default(), false).unwrap();
        let program = runner
            .compile_inputs(case.name, inputs.clone(), Some(binding), None, |mut inputs| {
                let weights = inputs.pop().unwrap();
                let mut outputs = megakernel::decode(&case, inputs)?;
                outputs.push(weights);
                attention_xla::project(outputs)
            })
            .unwrap();
        programs.push((case.name, program));
    }
    let binding = runner.binding_for(&[&projected, &merge], KernelSchedule::default(), false).unwrap();
    let program = runner
        .compile_inputs("projected", inputs, Some(binding), None, |inputs| {
            let context = inputs[0].context();
            let partials = context.call_kernel(&projected, &inputs)?;
            context.call_kernel(&merge, &partials)
        })
        .unwrap();
    programs.push(("projected", program));
    programs
}
