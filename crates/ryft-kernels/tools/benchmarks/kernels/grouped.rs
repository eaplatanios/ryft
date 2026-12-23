//! Compare grouped `NVFP4` inference on resident packed inputs with training calls that pack the masters on the device.
//! Vary how many blocks pack each expert and whether the `BF16` gradient products decode their inputs directly.

use serde_json::json;

use ryft::kernels::{KernelCallContext, KernelSchedule};
use ryft::mosaic::kernels::gpu::{
    Compiler, GpuOperation, Mma, Options, mxfp8_dequantize, mxfp8_quantize, nvfp4_dequantize, nvfp4_quantize,
    nvfp4_quantize_with_maximum, tmem_scaled_matmul,
};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::{ArrayCompilationTracer, KernelCompilerBinding};
use ryft::{
    Abs, Array, ArrayType, BlockQuantize, ConvertElementType, DataType, Dot, DotDimensionNumbers, Nvfp4GlobalScaling,
    Nvfp4ScaleSelection, ParameterProjection, ProgramError, Reduce, Reshape, Slice, Transpose, Typed, bf16, kernel,
};
use ryft_checkpoints::Nvfp4OuterScale;
use ryft_checkpoints::codecs::{decode_mxfp8, decode_nvfp4, encode_nvfp4};

use super::execution::{DeviceRunner, Program, run_grouped};

const EXPERTS: usize = 16;
const SIZE: usize = 128;
const ROWS: usize = EXPERTS * SIZE;
const ROWS_PER_BLOCK: usize = 4;
const ROW_TILES: usize = SIZE / ROWS_PER_BLOCK;
const COLUMNS_PER_BLOCK: usize = 32;
const COLUMN_TILES: usize = SIZE / COLUMNS_PER_BLOCK;
const THREADS: u32 = 192;

#[derive(Copy, Clone, PartialEq, Eq)]
enum Pass {
    Mxfp8,
    Packing { parallel: bool },
    Inference,
    Training,
    Batched { parallel: bool },
}

impl Pass {
    /// Keep the model's token-major interface and include all changes of layout in the compiled program.
    fn stage(self, inputs: &[ArrayCompilationTracer]) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
        let context = inputs[0].value().context();
        if self == Self::Mxfp8 {
            let definition = mxfp8::definition(&inputs[0].r#type()).unwrap();
            return context.call_projected_kernel(&definition, inputs);
        }

        let packed = if self == Self::Inference {
            inputs.to_vec()
        } else {
            let left = inputs[0].transpose([1, 0, 2])?.reshape([ROWS, SIZE])?;
            let right = inputs[1].reshape([ROWS, SIZE])?;
            let activations = pack_activations::definition(&left.r#type()).unwrap();
            let mut packed = context.call_projected_kernel(&activations, &[left])?;

            if matches!(self, Self::Packing { parallel: true } | Self::Batched { parallel: true }) {
                let maxima = inputs[1].abs()?.reduce_max(&[1, 2])?.reshape([EXPERTS, 1])?;
                let weights = pack_weight_tiles::definition(&right.r#type(), &maxima.r#type()).unwrap();
                let mut encoded = context.call_projected_kernel(&weights, &[right, maxima])?;

                // Each tile rounds the same outer scale. Keep the first copy for each expert.
                let outer = encoded.last_mut().unwrap();
                *outer = outer.slice_axis(0, 0, ROWS / ROWS_PER_BLOCK, ROW_TILES)?;
                packed.extend(encoded);
            } else {
                let weights = pack_weights::definition(&right.r#type()).unwrap();
                packed.extend(context.call_projected_kernel(&weights, &[right])?);
            }

            packed
        };
        if let Self::Packing { .. } = self {
            return Ok(packed);
        }

        let [input, input_scales, tokens, weights, weight_scales, experts] = packed.as_slice() else { unreachable!() };
        let forward = project::definition(
            &input.r#type(),
            &input_scales.r#type(),
            &tokens.r#type(),
            &weights.r#type(),
            &weight_scales.r#type(),
            &experts.r#type(),
        )
        .unwrap();
        let output = context.call_projected_kernel(&forward, &packed)?.remove(0);
        let output = output.reshape([EXPERTS, SIZE, SIZE])?.transpose([1, 0, 2])?;
        if self == Self::Inference {
            return Ok(vec![output]);
        }

        let cotangent = inputs[2].convert_element_type(DataType::BF16)?.transpose([1, 0, 2])?;
        if let Self::Batched { .. } = self {
            let decoder = decode::definition(
                &input.r#type(),
                &input_scales.r#type(),
                &tokens.r#type(),
                &weights.r#type(),
                &weight_scales.r#type(),
                &experts.r#type(),
            )
            .unwrap();
            let decoded = context.call_projected_kernel(&decoder, &packed)?;
            let [input, weights] = decoded.as_slice() else { unreachable!() };
            let input_gradient = cotangent.dot_with_accumulation_type(
                &weights.reshape([EXPERTS, SIZE, SIZE])?,
                &DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]),
                DataType::F32,
            )?;
            let weight_gradient = cotangent.dot_with_accumulation_type(
                &input.reshape([EXPERTS, SIZE, SIZE])?,
                &DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0]),
                DataType::F32,
            )?;
            return Ok(vec![output, input_gradient.transpose([1, 0, 2])?, weight_gradient]);
        }

        let left = cotangent.reshape([ROWS, SIZE])?;
        let right = cotangent.transpose([0, 2, 1])?.reshape([ROWS, SIZE])?;
        let input_gradient =
            gradient::definition::<1>(&left.r#type(), &weights.r#type(), &weight_scales.r#type(), &experts.r#type())
                .unwrap();
        let weight_gradient =
            gradient::definition::<SIZE>(&right.r#type(), &input.r#type(), &input_scales.r#type(), &tokens.r#type())
                .unwrap();
        let left = [left, weights.clone(), weight_scales.clone(), experts.clone()];
        let right = [right, input.clone(), input_scales.clone(), tokens.clone()];
        let input_gradient = context.call_projected_kernel(&input_gradient, &left)?.remove(0);
        let weight_gradient = context.call_projected_kernel(&weight_gradient, &right)?.remove(0);
        Ok(vec![
            output,
            input_gradient.reshape([EXPERTS, SIZE, SIZE])?.transpose([1, 0, 2])?,
            weight_gradient.reshape([EXPERTS, SIZE, SIZE])?,
        ])
    }

    fn compile(self, runner: &DeviceRunner, name: &str, inputs: &[Array]) -> (Program, Program) {
        let target = runner
            .mosaic_target()
            .with_threads_per_block(THREADS)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            target,
            Options::default().with_mma(Mma::Tmem),
            KernelSchedule::default(),
            MosaicGpuCustomCallAdapter,
            ROWS,
        )
        .unwrap();
        let types = inputs.iter().map(|input| input.r#type().into_owned().into()).collect();
        runner
            .compile_and_reload(name, types, binding, |inputs| {
                let inputs = inputs.project_parameters::<ArrayType>()?;
                Ok(self.stage(&inputs)?.into_iter().map(|output| output.into_value()).collect())
            })
            .unwrap()
    }
}

struct Projection {
    inputs: [Array; 3],
    packed: Vec<Array>,
    reference: [Vec<f64>; 3],
}

impl Projection {
    /// Start with identity matrices and unit cotangents. Then vary the scale across experts and within each row.
    fn new(exact: bool) -> Self {
        let [input, weights, cotangent] = [1u32, 2, 3].map(|seed| {
            let mut state = seed;
            (0..ROWS * SIZE)
                .map(|i| {
                    if exact {
                        let row = if seed == 1 { i / SIZE / EXPERTS } else { i / SIZE % SIZE };
                        return u8::from(seed == 3 || i % SIZE == row) as f32;
                    }

                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let value = ((state >> 16) as f32 - 32_768.0) / 32_768.0;
                    if seed == 2 { value / (1 << (i / SIZE / SIZE % 4)) as f32 } else { value }
                })
                .collect::<Vec<_>>()
        });

        let tokens = ArrayType::new_static(DataType::F32, [SIZE, EXPERTS, SIZE]);
        let experts = ArrayType::new_static(DataType::F32, [EXPERTS, SIZE, SIZE]);
        let inputs = [
            Array::from_elements(tokens.clone(), &input).unwrap(),
            Array::from_elements(experts, &weights).unwrap(),
            Array::from_elements(tokens, &cotangent).unwrap(),
        ];
        let input = inputs[0].transpose([1, 0, 2]).unwrap().elements::<f32>().unwrap();
        let (left, input) = encode(&input, false);
        let (right, weights) = encode(&weights, true);
        let packed = left.into_iter().chain(right).collect();

        // Accumulate all three contractions independently in `f64`. Only the gradient products round their
        // reconstructed inputs and output cotangent to `BF16` before multiplying.
        let mut reference = [(); 3].map(|_| vec![0.0; ROWS * SIZE]);
        let [output, input_gradient, weight_gradient] = &mut reference;
        for expert in 0..EXPERTS {
            for token in 0..SIZE {
                let row = (token * EXPERTS + expert) * SIZE;
                let input_row = (expert * SIZE + token) * SIZE;
                for channel in 0..SIZE {
                    let weight_row = (expert * SIZE + channel) * SIZE;
                    let gradient = bf16::from_f32(cotangent[row + channel]).to_f64();
                    for k in 0..SIZE {
                        let activation = input[input_row + k];
                        let weight = weights[weight_row + k];
                        output[row + channel] += f64::from(activation) * f64::from(weight);
                        input_gradient[row + k] += gradient * bf16::from_f32(weight).to_f64();
                        weight_gradient[weight_row + k] += gradient * bf16::from_f32(activation).to_f64();
                    }
                }
            }
        }

        Self { inputs, packed, reference }
    }

    fn inputs(&self, pass: Pass) -> &[Array] {
        match pass {
            Pass::Mxfp8 => unreachable!(),
            Pass::Packing { .. } => &self.inputs[..2],
            Pass::Inference => &self.packed,
            Pass::Training | Pass::Batched { .. } => &self.inputs,
        }
    }
}

/// Each warp packs one token with its own outer scale.
#[kernel(extension = GpuOperation, grid(tile = ROWS / ROWS_PER_BLOCK))]
fn pack_activations(
    #[input(data_type = F32, rank = 2, block = [ROWS_PER_BLOCK, SIZE], index = [tile, 0])] input: &Array,
    #[output(data_type = U8, shape = [ROWS, SIZE / 2], block = [ROWS_PER_BLOCK, SIZE / 2], index = [tile, 0])]
    elements: &mut Array,
    #[output(data_type = F8E4M3FN, shape = [ROWS, SIZE / 16], block = [ROWS_PER_BLOCK, SIZE / 16], index = [tile, 0])]
    scales: &mut Array,
    #[output(data_type = F32, shape = [ROWS, 1], block = [ROWS_PER_BLOCK, 1], index = [tile, 0])] outer: &mut Array,
) {
    let (packed, blocks, tokens) =
        nvfp4_quantize(input.load(), Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
    elements.store(packed);
    scales.store(blocks);
    outer.store(tokens);
}

/// An expert's weights share an outer scale across all rows.
#[kernel(extension = GpuOperation, grid(expert = EXPERTS))]
fn pack_weights(
    #[input(data_type = F32, rank = 2, block = [SIZE, SIZE], index = [expert, 0])] weights: &Array,
    #[output(data_type = U8, shape = [ROWS, SIZE / 2], block = [SIZE, SIZE / 2], index = [expert, 0])]
    elements: &mut Array,
    #[output(data_type = F8E4M3FN, shape = [ROWS, SIZE / 16], block = [SIZE, SIZE / 16], index = [expert, 0])]
    scales: &mut Array,
    #[output(data_type = F32, shape = [EXPERTS, 1], block = [1, 1], index = [expert, 0])] outer: &mut Array,
) {
    let (packed, blocks, global) =
        nvfp4_quantize(weights.load(), Nvfp4GlobalScaling::PerGroup, Nvfp4ScaleSelection::FourOverSix);
    elements.store(packed);
    scales.store(blocks);
    outer.store(global);
}

/// All tiles of an expert use its maximum absolute weight, including tiles that do not contain it.
#[kernel(extension = GpuOperation, grid(tile = ROWS / ROWS_PER_BLOCK))]
fn pack_weight_tiles(
    #[input(data_type = F32, rank = 2, block = [ROWS_PER_BLOCK, SIZE], index = [tile, 0])] weights: &Array,
    #[input(data_type = F32, rank = 2, block = [1, 1], index = [tile / ROW_TILES, 0])] maxima: &Array,
    #[output(data_type = U8, shape = [ROWS, SIZE / 2], block = [ROWS_PER_BLOCK, SIZE / 2], index = [tile, 0])]
    elements: &mut Array,
    #[output(data_type = F8E4M3FN, shape = [ROWS, SIZE / 16], block = [ROWS_PER_BLOCK, SIZE / 16], index = [tile, 0])]
    scales: &mut Array,
    #[output(data_type = F32, shape = [ROWS / ROWS_PER_BLOCK, 1], block = [1, 1], index = [tile, 0])] outer: &mut Array,
) {
    let (packed, blocks, global) =
        nvfp4_quantize_with_maximum(weights.load(), maxima.load(), Nvfp4ScaleSelection::FourOverSix);
    elements.store(packed);
    scales.store(blocks);
    outer.store(global);
}

/// Apply the outer factors in the same order as the model, after the complete contraction.
#[kernel(extension = GpuOperation, grid(expert = EXPERTS, column = COLUMN_TILES))]
fn project(
    #[input(data_type = U8, rank = 2, block = [SIZE, SIZE / 2], index = [expert, 0])] left: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [SIZE, SIZE / 16], index = [expert, 0])] left_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [SIZE, 1], index = [expert, 0])] left_outer: &Array,
    #[input(
        data_type = U8, rank = 2, block = [COLUMNS_PER_BLOCK, SIZE / 2],
        index = [expert * COLUMN_TILES + column, 0],
    )]
    right: &Array,
    #[input(
        data_type = F8E4M3FN, rank = 2, block = [COLUMNS_PER_BLOCK, SIZE / 16],
        index = [expert * COLUMN_TILES + column, 0],
    )]
    right_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [1, 1], index = [expert, 0])] right_outer: &Array,
    #[output(data_type = F32, shape = [ROWS, SIZE], block = [SIZE, COLUMNS_PER_BLOCK], index = [expert, column])]
    output: &mut Array,
) {
    let product = tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load());
    output.store(product * left_outer.load() * right_outer.load());
}

/// Decode the saved weights for `dX = G · W` and the saved activations for `dW = Gᵀ · X` inside the consuming block.
#[kernel(extension = GpuOperation, grid(expert = EXPERTS))]
fn gradient<const SCALES: usize>(
    #[input(data_type = BF16, rank = 2, block = [SIZE, SIZE], index = [expert, 0])] cotangent: &Array,
    #[input(data_type = U8, rank = 2, block = [SIZE, SIZE / 2], index = [expert, 0])] elements: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [SIZE, SIZE / 16], index = [expert, 0])] scales: &Array,
    #[input(data_type = F32, rank = 2, block = [SCALES, 1], index = [expert, 0])] outer: &Array,
    #[output(data_type = F32, shape = [ROWS, SIZE], block = [SIZE, SIZE], index = [expert, 0])] output: &mut Array,
) {
    let decoded = nvfp4_dequantize(elements.load(), scales.load(), outer.load());
    output.store(cotangent.load().dot::<f32>(decoded));
}

/// Give each lane one activation and one weight. Only the outer scale of the weights is shared across rows.
#[kernel(extension = GpuOperation, grid(row = ROWS))]
fn decode(
    #[input(data_type = U8, rank = 2, block = [1, SIZE / 2], index = [row, 0])] left: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [1, SIZE / 16], index = [row, 0])] left_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [1, 1], index = [row, 0])] left_outer: &Array,
    #[input(data_type = U8, rank = 2, block = [1, SIZE / 2], index = [row, 0])] right: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [1, SIZE / 16], index = [row, 0])] right_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [1, 1], index = [row / SIZE, 0])] right_outer: &Array,
    #[output(data_type = BF16, shape = [ROWS, SIZE], block = [1, SIZE], index = [row, 0])] activations: &mut Array,
    #[output(data_type = BF16, shape = [ROWS, SIZE], block = [1, SIZE], index = [row, 0])] weights: &mut Array,
) {
    activations.store(nvfp4_dequantize(left.load(), left_scales.load(), left_outer.load()));
    weights.store(nvfp4_dequantize(right.load(), right_scales.load(), right_outer.load()));
}

/// Expose both the native codes and their reconstruction to check the power-of-two scales independently.
#[kernel(extension = GpuOperation)]
fn mxfp8(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = F8E4M3FN, shape = [SIZE, SIZE])] codes: &mut Array,
    #[output(data_type = F8E8M0FNU, shape = [SIZE, SIZE / 32])] blocks: &mut Array,
    #[output(data_type = BF16, shape = [SIZE, SIZE])] decoded: &mut Array,
) {
    let (elements, scales) = mxfp8_quantize(input.load());
    codes.store(elements);
    blocks.store(scales);
    decoded.store(mxfp8_dequantize(elements, scales));
}

/// Host encodings use the checkpoint codec, independently of the native quantization and tile decoder.
fn encode(input: &[f32], weights: bool) -> ([Array; 3], Vec<f32>) {
    let mut elements = Vec::new();
    let mut scales = Vec::new();
    let mut outer = Vec::new();
    let mut decoded = Vec::new();
    for group in input.chunks_exact(if weights { SIZE * SIZE } else { SIZE }) {
        let factor = if weights {
            let maximum = group.iter().fold(0.0f32, |maximum, &value| maximum.max(value.abs()));
            Nvfp4OuterScale::for_weights(maximum, 2688.0).unwrap()
        } else {
            Nvfp4OuterScale::for_activations(group)
        };
        let (codes, blocks) = encode_nvfp4(group, factor, Nvfp4ScaleSelection::FourOverSix).unwrap();
        decoded.extend(decode_nvfp4(&codes, &blocks, factor.scale()).unwrap());
        elements.extend(codes);
        scales.extend(blocks);
        outer.push(factor.scale());
    }
    let elements = Array::matrix(ROWS, SIZE / 2, elements).unwrap();
    let scales = Array::new(ArrayType::new_static(DataType::F8E4M3FN, [ROWS, SIZE / 16]), scales).unwrap();
    let outer = Array::matrix(outer.len(), 1, outer).unwrap();
    ([elements, scales, outer], decoded)
}

/// Compare every bit before and after serialization, including the sign of a quantized zero.
fn check(programs: &(Program, Program), inputs: &[Array]) -> Vec<Vec<u8>> {
    let execute = |program: &Program| {
        let inputs = program.upload_inputs(inputs);
        let (outputs, _) = program.invoke(&inputs);
        outputs.iter().map(|output| output.copy_to_host_bytes().unwrap()).collect::<Vec<_>>()
    };
    let original = execute(&programs.0);
    let restored = execute(&programs.1);
    assert!(original == restored, "reloading the executable changed the outputs");
    restored
}

/// Report the first unequal byte without dumping the whole expert tensor.
fn check_bytes(actual: &[u8], expected: &[u8], output: usize) {
    assert_eq!(actual.len(), expected.len());
    if let Some(index) = actual.iter().zip(expected).position(|(a, b)| a != b) {
        assert_eq!(actual[index], expected[index], "output {output}, byte {index}");
    }
}

fn check_mxfp8(runner: &DeviceRunner, sample: &Projection) {
    let mut values = sample.inputs[0].elements::<f32>().unwrap();
    values.truncate(SIZE * SIZE);
    values[..32].fill(0.0);
    values[32] = -448.0;
    values[64] = 449.0;
    let inputs = [Array::matrix(SIZE, SIZE, values).unwrap()];
    let quantized = inputs[0].block_quantize(32, DataType::F8E4M3FN, DataType::F8E8M0FNU).unwrap();
    let codes = quantized.elements.storage_bytes();
    let blocks = quantized.scales.storage_bytes();
    let decoded = decode_mxfp8(codes, blocks).unwrap().into_iter().map(bf16::from_f32).collect();

    let programs = Pass::Mxfp8.compile(runner, "mxfp8", &inputs);
    let outputs = check(&programs, &inputs);
    check_bytes(&outputs[0], codes, 0);
    check_bytes(&outputs[1], blocks, 1);
    check_bytes(&outputs[2], Array::matrix(SIZE, SIZE, decoded).unwrap().storage_bytes(), 2);
}

#[test]
#[ignore = "requires a CUDA 13 device with tensor memory"]
fn test_grouped_projection_on_cuda() {
    const BATCH_SIZE: usize = 16;
    const WARMUPS: usize = 3;
    const SAMPLES: usize = 11;

    run_grouped(|runner, command_buffers| {
        let exact = Projection::new(true);
        let realistic = Projection::new(false);
        check_mxfp8(runner, &realistic);

        let mut inference = Vec::new();
        for (name, pass) in [
            ("packing", Pass::Packing { parallel: false }),
            ("parallel_packing", Pass::Packing { parallel: true }),
            ("inference", Pass::Inference),
            ("training", Pass::Training),
            ("batched", Pass::Batched { parallel: false }),
            ("parallel_batched", Pass::Batched { parallel: true }),
        ] {
            let programs = pass.compile(runner, name, realistic.inputs(pass));
            if let Pass::Packing { .. } = pass {
                // The adjacent-pair reduction ties and keeps six. A left fold would choose four.
                let mut input = vec![0.0; ROWS * SIZE];
                input[..8].copy_from_slice(&[8.0, 5.0, 6.0, 7.0, 1.0, 2.0, 5.0, 3.0]);

                // These two experts distinguish independently rounded divisions from reciprocals and products. Keep
                // the second maximum outside the first warp. The remaining experts check the zero outer scale.
                let mut weights = vec![0.0; ROWS * SIZE];
                weights[..2].copy_from_slice(&[53.0, 6.625]);
                weights[SIZE * SIZE..][..2].copy_from_slice(&[1.375, 0.25]);
                weights[2 * SIZE * SIZE - 1] = 33.0;

                let (left, _) = encode(&input, false);
                let (right, _) = encode(&weights, true);
                let inputs = [
                    Array::from_elements(exact.inputs[0].r#type().into_owned(), &input).unwrap(),
                    Array::from_elements(exact.inputs[1].r#type().into_owned(), &weights).unwrap(),
                ];
                let outputs = check(&programs, &inputs);
                for (i, (actual, expected)) in outputs.iter().zip(left.into_iter().chain(right)).enumerate() {
                    check_bytes(actual, expected.storage_bytes(), i);
                }
            }

            let integers = check(&programs, exact.inputs(pass));
            let reference = check(&programs, realistic.inputs(pass));
            let mut errors = Vec::new();
            for (sample, outputs, integral) in [(&exact, &integers, true), (&realistic, &reference, false)] {
                if let Pass::Packing { .. } = pass {
                    assert_eq!(outputs.len(), sample.packed.len());
                    for (i, (actual, expected)) in outputs.iter().zip(&sample.packed).enumerate() {
                        check_bytes(actual, expected.storage_bytes(), i);
                    }
                    continue;
                }

                // Relative L2 limits apply to arithmetic on the decoded values, excluding the quantization error.
                let limits = [1e-3, 1e-4, 1e-4];
                assert_eq!(outputs.len(), if pass == Pass::Inference { 1 } else { 3 });
                for (i, (actual, expected)) in outputs.iter().zip(&sample.reference).enumerate() {
                    assert_eq!(actual.len(), expected.len() * 4);
                    let mut error = 0.0;
                    let mut norm = 0.0;
                    for (bytes, &value) in actual.as_chunks::<4>().0.iter().zip(expected) {
                        let observed = f64::from(f32::from_ne_bytes(*bytes));
                        error += (observed - value).powi(2);
                        norm += value * value;
                    }
                    let relative = (error / norm).sqrt();
                    if integral {
                        assert_eq!(relative, 0.0, "{name} output {i}");
                    } else {
                        assert!(relative < limits[i], "{name} output {i} relative L2 error {relative}");
                        errors.push(relative);
                    }
                }
                if !integral {
                    if pass == Pass::Inference {
                        inference = outputs[0].clone();
                    } else {
                        assert!(outputs[0] == inference, "training and inference disagree");
                    }
                }
            }

            let programs = [programs.0, programs.1];
            let inputs = programs.each_ref().map(|program| program.upload_inputs(realistic.inputs(pass)));
            let mut times = [[0; SAMPLES]; 2];
            let mut batch_times = [[0; SAMPLES]; 2];
            let mut batches = [Vec::new(), Vec::new()];
            for (count, samples) in [(1, &mut times), (BATCH_SIZE, &mut batch_times)] {
                for round in 0..WARMUPS + SAMPLES {
                    for index in [round % 2, (round + 1) % 2] {
                        let elapsed = if count == 1 {
                            programs[index].invoke(&inputs[index]).1
                        } else {
                            let (outputs, elapsed) = programs[index].invoke_batch(&inputs[index], count);
                            if round + 1 == WARMUPS + SAMPLES {
                                batches[index] = outputs;
                            }
                            elapsed
                        };
                        if round >= WARMUPS {
                            samples[index][round - WARMUPS] = elapsed.as_nanos();
                        }
                    }
                }
            }

            for (index, program) in programs.iter().enumerate() {
                let (outputs, _) = program.invoke(&inputs[index]);
                assert_eq!(batches[index].len(), BATCH_SIZE);
                for outputs in batches[index].iter().chain([&outputs]) {
                    assert_eq!(outputs.len(), reference.len());
                    for (i, (actual, expected)) in outputs.iter().zip(&reference).enumerate() {
                        check_bytes(&actual.copy_to_host_bytes().unwrap(), expected, i);
                    }
                }

                let record = json!({
                    "pass": name, "experts": EXPERTS, "tokens": SIZE, "inputs": SIZE, "outputs": SIZE,
                    "projection_columns_per_block": COLUMNS_PER_BLOCK, "threads": THREADS, "stages": 1,
                    "command_buffers": command_buffers,
                    "peak_bytes": program.peak_bytes(), "temporary_bytes": program.scratch_bytes(),
                    "relative_l2": errors, "host_ns": times[index], "reloaded": index == 1,
                    "batch_size": BATCH_SIZE, "batch_ns": batch_times[index],
                });
                eprintln!("\ngrouped {record}");
            }
        }
    });
}
