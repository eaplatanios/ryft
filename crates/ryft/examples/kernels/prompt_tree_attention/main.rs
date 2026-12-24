//! Runs grouped-query attention and its backward pass on two prompts that share a prefix, an unrelated prompt
//! and a single token. Each query attends to itself and its ancestors. The queries already include any desired
//! scaling, so the attention formula is `softmax(Q Kᵀ) V` over the visible keys.
//!
//! ```text
//!  0 ── … ── 15 ─┬─ 16 ── … ── 98
//!                └─ 99 ── … ── 191
//!  192 ── … ── 254
//!  255
//! ```
//!
//! Numbering tokens in depth-first order puts each subtree in a contiguous interval. For instance, token 99 can
//! see token 15 because its subtree ends at 192. It cannot see token 16 because that subtree ends at 99, exclusive.
//! A table skips whole tiles that contain no visible pairs. The kernels check visibility inside the remaining tiles.
//!
//! Add `--mixed` to quantize queries, keys and values to NVFP4 and reconstruct them once in BF16 before the
//! forward pass. The GPU packs and decodes the rows in shared memory. Both passes multiply the same reconstructed
//! BF16 inputs, accumulate in F32 and keep the output cotangents in BF16.
//!
//! On a B200, combine `--cuda` with one of these options to use block-scaled tensor core products.
//!
//! - `--mxfp8` uses E4M3 elements with an E8M0 scale per 32 elements in every product.
//! - `--nvfp4-fp8` uses NVFP4 for `Q Kᵀ` and its recomputation, and MXFP8 for the remaining products.
//! - `--nvfp4` uses NVFP4 throughout. Each block of 16 elements has an E4M3 scale chosen by FourOverSix.
//!
//! The kernels pack inputs independently along channels and tokens. The output and value gradient visit 64 tokens
//! at a time, preserving separate MXFP8 scales for each half. The kernels compute softmax in F32 and quantize the
//! probabilities or score cotangents before multiplying them. The backward pass treats rounding as the identity
//! and uses the encoding along each product's contracting axis. To differentiate softmax, it subtracts the
//! probability-weighted mean of the same packed `dO Vᵀ` products. The two encodings of V can differ,
//! so `dO · O` would give a different mean.
//!
//! By default, the block-scaled kernels take the output cotangent up front and reuse row statistics across both
//! passes. Add `--split` to run forward without the cotangent and keep the channel encodings of Q and K on the
//! GPU. Backward recomputes the row statistics while accumulating the correction for the softmax derivative.
//!
//! With `--online`, MXFP8 and mixed NVFP4/FP8 run split calls and accumulate the numerator while computing row
//! statistics. Backward uses the inner product of the BF16 output and cotangent as an approximate correction.
//! Compared with `--split`, this saves one traversal in each pass. It changes the rounding of the output and
//! the query and key gradients.
//!
//! The mask excludes invisible keys from softmax. Packing V along tokens still lets a later token or a sibling in the
//! same block influence the scale used to round a visible value. Use the BF16 or reconstructed mode when each output
//! must be independent of all invisible inputs.
//!
//! The host interpreter uses 16 channels per head. With the CUDA 13 PJRT plugin, `--cuda` uses 256 channels. Add
//! `--global` to try the 512-channel BF16 schedule on the same tree with the same two query heads. The output and value
//! gradient visit 64 tokens at a time. The query and key gradients visit 16 to fit both score products.
//!
//! Each mode checks every output and gradient by following parent pointers. The BF16 and reconstructed modes use an
//! `f64` reference on the original or reconstructed inputs. The block-scaled reference uses dense F32 arithmetic with
//! the same quantization axes and BF16 output boundaries. These checks measure implementation error within each mode.
//! Quantization can change both the output and gradients relative to BF16.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example kernels_prompt_tree_attention
//! cargo run -p ryft --no-default-features --example kernels_prompt_tree_attention -- --mixed
//! cargo test -p ryft --no-default-features --example kernels_prompt_tree_attention
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --global
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --mixed
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --mxfp8
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --nvfp4-fp8
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --nvfp4
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention \
//!   -- --cuda --mxfp8 --split
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention \
//!   -- --cuda --nvfp4-fp8 --online
//! ```

use std::error::Error;
use std::iter::successors;

use ryft::kernels::KernelCall;
use ryft::{
    Array, ArrayElement, ArrayType, BlockDequantize, BlockQuantize, BlockScaleRule, ConvertElementType, DataType, Mul,
    Nvfp4GlobalScaling, ProgramError, Reduce, ReductionKind, Reshape, Transpose, Typed, bf16,
};

use self::kernels::{ROWS, forward, key_gradients, query_gradients, value_gradients};

// The macro generates a separate input for each matrix, statistic and visit table.
#[allow(clippy::too_many_arguments)]
mod kernels;

// Each packed matrix contributes its elements, block scales and, for NVFP4, outer factors.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "mosaic")]
mod native;

#[cfg(feature = "mosaic")]
mod reference;

/// Number of tokens across all trees, a multiple of the output tile size.
const TOKENS: usize = 256;

/// Number of key/value heads.
const GROUPS: usize = 1;

/// Number of query heads sharing one key/value head.
const MEMBERS: usize = 2;

/// Number of query heads.
const HEADS: usize = GROUPS * MEMBERS;

/// Number of tiles that an unsigned byte can address in one window.
const WINDOW_TILES: usize = 256;

/// Arithmetic used for the matrix products in both traversals.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Precision {
    Bf16,
    Reconstructed,
    Mxfp8,
    Nvfp4Fp8,
    Nvfp4,
}

impl Precision {
    /// Whether the products consume block scales directly on the tensor cores.
    fn is_native(self) -> bool {
        matches!(self, Self::Mxfp8 | Self::Nvfp4Fp8 | Self::Nvfp4)
    }

    /// Width of a token tile for the query and key gradients.
    fn gradient_width(self) -> usize {
        if self == Self::Nvfp4 { 64 } else { 32 }
    }
}

/// Returns the previous token on the same path, including the jump back to the shared prefix at token 99.
fn parent(token: usize) -> Option<usize> {
    match token {
        0 | 192 | 255 => None,
        99 => Some(15),
        _ => Some(token - 1),
    }
}

/// Builds a list of visible tiles per output tile. Absolute indices use one counted loop. Byte indices restart at zero
/// every 256 tiles, with a separate count for each window.
fn visits(ends: &[u32], width: usize, query_major: bool, index_type: DataType) -> Result<[Array; 2], Box<dyn Error>> {
    let rows = ends.len() / ROWS;
    let columns = ends.len() / width;
    let capacity = if index_type == DataType::U8 { WINDOW_TILES } else { columns };
    let windows = columns.div_ceil(capacity);
    let mut slots = vec![0u32; rows * windows * capacity];
    let mut counts = vec![0u32; rows * windows];
    for row in 0..rows {
        for column in 0..columns {
            let output = row * ROWS..(row + 1) * ROWS;
            let input = column * width..(column + 1) * width;
            let (queries, keys) = if query_major { (output, input) } else { (input, output) };
            if keys.start >= queries.end
                || !ends[keys.start..keys.end.min(queries.end)].iter().any(|&end| end as usize > queries.start)
            {
                continue;
            }

            let window = row * windows + column / capacity;
            slots[window * capacity + counts[window] as usize] = (column % capacity) as u32;
            counts[window] += 1;
        }
    }

    let tiles = Array::matrix(rows, windows * capacity, slots)?.convert_element_type(index_type)?;
    Ok([tiles, Array::matrix(rows, windows, counts)?])
}

/// Generates distinct, reproducible rows of queries, keys, values and output cotangents.
fn matrix<const SIZE: usize>(heads: usize, mut state: u32) -> Result<Array, Box<dyn Error>> {
    let data = (0..TOKENS * heads * SIZE)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            bf16::from_f32((state >> 16) as f32 / 262144.0 - 0.125)
        })
        .collect::<Vec<_>>();
    Ok(Array::from_elements(ArrayType::new_static(DataType::BF16, [TOKENS, heads, SIZE]), &data)?)
}

/// Computes subtree ends from leaves to roots. Only the fully NVFP4 kernels share the same visit tables
/// across all four outputs. The other modes use narrower visits for the query and key gradients.
fn example<const SIZE: usize>(precision: Precision) -> Result<Vec<Array>, Box<dyn Error>> {
    let mut ends = (1..=TOKENS as u32).collect::<Vec<_>>();
    for token in (0..TOKENS).rev() {
        if let Some(parent) = parent(token) {
            ends[parent] = ends[parent].max(ends[token]);
        }
    }

    let mut inputs = vec![
        matrix::<SIZE>(HEADS, 1)?,
        matrix::<SIZE>(GROUPS, 2)?,
        matrix::<SIZE>(GROUPS, 3)?,
        matrix::<SIZE>(HEADS, 4)?,
        Array::vector(ends.clone())?,
    ];

    // A single loop avoids unrolling every 256-tile window of a long global sequence.
    let index_type = if SIZE == 512 || precision.is_native() { DataType::U32 } else { DataType::U8 };
    let width = if SIZE == 512 { 16 } else { precision.gradient_width() };
    inputs.extend(visits(&ends, 64, true, index_type)?);
    if width != 64 {
        inputs.extend(visits(&ends, width, true, index_type)?);
        inputs.extend(visits(&ends, width, false, index_type)?);
    }
    inputs.extend(visits(&ends, 64, false, index_type)?);

    Ok(inputs)
}

/// Adapts the [Humans& recipe](https://humansand.ai/blog/nvfp4-rl) to queries, keys and values. Each token and
/// head has its own outer scale. Choosing between four and six as the target magnitude for each block of 16
/// channels reduces reconstruction error. Reconstructing once lets both traversals reuse the same BF16 rows.
/// The backward pass treats the quantizer as the identity when returning gradients to the caller.
fn reconstruct(inputs: &mut [Array]) -> Result<(), ProgramError> {
    for input in &mut inputs[..3] {
        let quantized = input.convert_element_type(DataType::F32)?.block_quantize_with_options(
            16,
            DataType::F4E2M1FN,
            DataType::F8E4M3FN,
            BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
            -1,
            None,
            None,
        )?;

        *input = quantized.block_dequantize(-1, DataType::F32)?.convert_element_type(DataType::BF16)?;
    }

    Ok(())
}

/// Sums the partial gradients from the query heads that share a key/value head.
fn sum_heads<const SIZE: usize, V: Reshape + ConvertElementType + Reduce>(input: &V) -> Result<V, ProgramError> {
    input
        .reshape([TOKENS, GROUPS, MEMBERS, SIZE])?
        .convert_element_type(DataType::F32)?
        .reduce(&[2], ReductionKind::Sum)?
        .convert_element_type(DataType::BF16)
}

/// Computes attention and the cotangents of the three inputs. The backward pass reconstructs probabilities
/// from the saved row maxima and normalizers, so the full matrix of attention weights never leaves a kernel.
fn attention<Index: ArrayElement, const SIZE: usize, const WIDTH: usize, const STAGES: usize, V>(
    inputs: &[V],
) -> Result<[V; 4], ProgramError>
where
    V: KernelCall + ConvertElementType + Reshape + Transpose + Mul + Reduce,
{
    let [
        queries,
        keys,
        values,
        cotangents,
        ends,
        tiles,
        counts,
        query_tiles,
        query_counts,
        key_tiles,
        key_counts,
        value_tiles,
        value_counts,
    ] = inputs
    else {
        return Err(ProgramError::InvalidArgument {
            message: "expected matrices, subtree ends and four visit tables".into(),
        });
    };

    // Flatten the heads into the channel axis so that every pass can read the same token-major matrices.
    let queries = queries.reshape([TOKENS, HEADS * SIZE])?;
    let keys = keys.reshape([TOKENS, GROUPS * SIZE])?;
    let values = values.reshape([TOKENS, GROUPS * SIZE])?;
    let end_rows = ends.reshape([1, TOKENS])?;
    let (output, maxima, normalizers) =
        forward::<Index, 64, SIZE, _>(&queries, &keys, &values, &end_rows, tiles, counts)?;

    // Subtracting this inner product from every weight cotangent gives the softmax derivative after
    // multiplication by the normalized probability. Both score gradients read these inner products by head.
    let output = output.reshape([TOKENS, HEADS, SIZE])?;
    let projections = cotangents
        .convert_element_type(DataType::F32)?
        .mul(&output.convert_element_type(DataType::F32)?)?
        .reduce(&[2], ReductionKind::Sum)?
        .transpose([1, 0])?;
    let cotangents = cotangents.reshape([TOKENS, HEADS * SIZE])?;
    let query_gradient = query_gradients::<Index, WIDTH, SIZE, STAGES, _>(
        &queries,
        &keys,
        &values,
        &cotangents,
        &maxima,
        &normalizers,
        &projections,
        &end_rows,
        query_tiles,
        query_counts,
    )?;
    let key_gradient = key_gradients::<Index, WIDTH, SIZE, STAGES, _>(
        &queries,
        &keys,
        &values,
        &cotangents,
        &maxima,
        &normalizers,
        &projections,
        ends,
        key_tiles,
        key_counts,
    )?;
    let value_gradient = value_gradients::<Index, 64, SIZE, _>(
        &queries,
        &keys,
        &cotangents,
        &maxima,
        &normalizers,
        ends,
        value_tiles,
        value_counts,
    )?;
    Ok([
        output,
        query_gradient.reshape([TOKENS, HEADS, SIZE])?,
        sum_heads::<SIZE, _>(&key_gradient)?,
        sum_heads::<SIZE, _>(&value_gradient)?,
    ])
}

/// Checks all channels of the output and gradients using the ancestor path of each query, independently of
/// tile selection, the subtree mask, the running softmax and the saved statistics.
fn check<const SIZE: usize>(inputs: &[Array], outputs: &[Array]) -> Result<(), Box<dyn Error>> {
    let queries = inputs[0].elements::<bf16>()?;
    let keys = inputs[1].elements::<bf16>()?;
    let values = inputs[2].elements::<bf16>()?;
    let cotangents = inputs[3].elements::<bf16>()?;
    let mut output = vec![0f64; queries.len()];
    let mut query_gradient = vec![0f64; queries.len()];
    let mut key_gradient = vec![0f64; keys.len()];
    let mut value_gradient = vec![0f64; values.len()];

    for token in 0..TOKENS {
        for head in 0..HEADS {
            let start = (token * HEADS + head) * SIZE;
            let scores = successors(Some(token), |&key| parent(key))
                .map(|key| {
                    let offset = (key * GROUPS + head / MEMBERS) * SIZE;
                    let score = (0..SIZE).map(|i| queries[start + i].to_f64() * keys[offset + i].to_f64()).sum::<f64>();
                    let gradient =
                        (0..SIZE).map(|i| cotangents[start + i].to_f64() * values[offset + i].to_f64()).sum::<f64>();
                    (offset, score, gradient)
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().map(|&(_, score, _)| score).fold(f64::NEG_INFINITY, f64::max);
            let sum = scores.iter().map(|&(_, score, _)| (score - maximum).exp()).sum::<f64>();
            let correction =
                scores.iter().map(|&(_, score, gradient)| (score - maximum).exp() * gradient / sum).sum::<f64>();
            for (offset, score, gradient) in scores {
                let weight = (score - maximum).exp() / sum;
                let derivative = weight * (gradient - correction);
                for i in 0..SIZE {
                    output[start + i] += weight * values[offset + i].to_f64();
                    query_gradient[start + i] += derivative * keys[offset + i].to_f64();
                    key_gradient[offset + i] += derivative * queries[start + i].to_f64();
                    value_gradient[offset + i] += weight * cotangents[start + i].to_f64();
                }
            }
        }
    }

    let expected = [
        ("output", output, HEADS),
        ("query gradient", query_gradient, HEADS),
        ("key gradient", key_gradient, GROUPS),
        ("value gradient", value_gradient, GROUPS),
    ];
    assert_eq!(outputs.len(), expected.len());
    for (actual, (name, expected, heads)) in outputs.iter().zip(expected) {
        assert_eq!(actual.r#type().static_dimensions().unwrap(), [TOKENS, heads, SIZE]);
        check_metrics(actual, &expected, name)?;
    }
    Ok(())
}

/// Bounds the relative error of the entire tensor, including small entries near zero.
fn check_metrics(actual: &Array, expected: &[f64], name: &str) -> Result<(), Box<dyn Error>> {
    let actual = actual.elements::<bf16>()?;
    assert_eq!(actual.len(), expected.len());
    let error = actual.iter().zip(expected).map(|(a, &b)| (a.to_f64() - b).powi(2)).sum::<f64>();
    let norm = expected.iter().map(|value| value * value).sum::<f64>();
    let relative = (error / norm).sqrt();
    println!("{name} relative L2 error against the reference = {relative:.6}");
    assert!(relative < 0.01);
    Ok(())
}

/// Runs the forward and backward passes and checks the results.
fn main() -> Result<(), Box<dyn Error>> {
    let mut precision = Precision::Bf16;
    let mut cuda = false;
    let mut global = false;
    let mut split = false;
    let mut online = false;
    for option in std::env::args().skip(1) {
        let selected = match option.as_str() {
            "--cuda" => {
                cuda = true;
                continue;
            }
            "--global" => {
                global = true;
                continue;
            }
            "--split" => {
                split = true;
                continue;
            }
            "--online" => {
                online = true;
                continue;
            }
            "--mixed" => Precision::Reconstructed,
            "--mxfp8" => Precision::Mxfp8,
            "--nvfp4-fp8" => Precision::Nvfp4Fp8,
            "--nvfp4" => Precision::Nvfp4,
            _ => {
                return Err(
                    "expected `--cuda`, `--global`, `--split`, `--online`, `--mixed`, `--mxfp8`, `--nvfp4-fp8` \
                     or `--nvfp4`"
                        .into(),
                );
            }
        };

        if precision != Precision::Bf16 {
            return Err("choose at most one precision option".into());
        }

        precision = selected;
    }

    if global && (!cuda || precision != Precision::Bf16) {
        return Err("`--global` requires `--cuda` without a precision option".into());
    }

    if online && !matches!(precision, Precision::Mxfp8 | Precision::Nvfp4Fp8) {
        return Err("`--online` requires `--mxfp8` or `--nvfp4-fp8`".into());
    }

    if split && !precision.is_native() {
        return Err("`--split` requires a block-scaled precision".into());
    }

    if cuda {
        #[cfg(feature = "mosaic")]
        return if global {
            cuda::run::<512>(precision, split, online)
        } else {
            cuda::run::<256>(precision, split, online)
        };

        #[cfg(not(feature = "mosaic"))]
        return Err("use --features mosaic,cuda-13 for the B200 example".into());
    }

    if precision.is_native() {
        return Err("native block-scaled products require `--cuda`".into());
    }

    let mut inputs = example::<16>(precision)?;
    if precision == Precision::Reconstructed {
        reconstruct(&mut inputs)?;
    }

    check::<16>(&inputs, &attention::<u8, 16, 32, 4, _>(&inputs)?)
}

/// Runs the attention kernels, including layout changes and any saved encodings, on the GPU.
#[cfg(feature = "mosaic")]
mod cuda {
    use std::error::Error;
    use std::num::NonZeroUsize;

    use ryft::kernels::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelCallContext, KernelSchedule};
    use ryft::mosaic::kernels::gpu::{Compiler, GpuOperation, Mma, Options, Target, nvfp4_dequantize, nvfp4_quantize};
    use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
    use ryft::pjrt::Value as PjrtValue;
    use ryft::xla::{CompilationOptions, KernelCompilerBinding, PlacementOptions, Platform, Session, Type, Value};
    use ryft::{
        ArrayType, Nvfp4GlobalScaling, Nvfp4ScaleSelection, ParameterProjection, ProgramError, Reshape, StagedFunction,
        Typed, kernel,
    };

    use super::{GROUPS, HEADS, Precision, TOKENS, attention, check, example, reconstruct};

    /// Each warp rounds one head of one token. Packed values and scales stay in shared memory.
    #[kernel(
        extension = GpuOperation,
        grid(tile = input.shape()[0] / 4),
        requires = input.shape()[0] % 4 == 0 && input.shape()[1] == 256,
    )]
    fn reconstruct_rows(
        #[input(data_type = BF16, rank = 2, block = [4, 256], index = [tile, 0])] input: &Array,
        #[output(data_type = BF16, shape = [input.shape()[0], 256], block = [4, 256], index = [tile, 0])]
        output: &mut Array,
    ) {
        let (elements, scales, outer) =
            nvfp4_quantize(input.load(), Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
        output.store(nvfp4_dequantize(elements, scales, outer));
    }

    /// A root sees only itself. Adding infinity to its row maximum masks the whole row when computing
    /// score derivatives. Each tree occupies the interval from its root to its exclusive subtree end.
    fn root_mask(ends: &[u32]) -> Vec<f32> {
        let mut mask = vec![0.0; ends.len()];
        let mut root = 0;
        for (token, &end) in ends.iter().enumerate() {
            if token == root {
                mask[token] = f32::INFINITY;
                root = end as usize;
            }
        }
        mask
    }

    /// Compiles for a single B200 and copies only the four final results back to the host.
    pub(super) fn run<const SIZE: usize>(
        precision: Precision,
        split: bool,
        online: bool,
    ) -> Result<(), Box<dyn Error>> {
        let session = Session::builder().platform(Platform::Cuda).build()?;
        let device = session.client().addressable_devices()?.into_iter().next().ok_or("no CUDA device")?;
        if !matches!(device.attribute("compute_capability")?, PjrtValue::String(value) if value == "10.0") {
            return Err("this example targets compute capability 10.0".into());
        }

        // Four warps compute one row per lane. Two more issue the copies and tensor core operations.
        let target = Target::new(10, 0)?.with_threads_per_block(192)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let stages = if SIZE == 512 || precision.is_native() { 2 } else { 3 };
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            target,
            Options::default().with_mma(Mma::Tmem),
            KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap()),
            MosaicGpuCustomCallAdapter,
            DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
        )?;

        let mut inputs = example::<SIZE>(precision)?;
        if online {
            inputs.push(ryft::Array::vector(root_mask(&inputs[4].elements::<u32>()?))?);
        }
        let options = CompilationOptions::new(session.mesh([])?).with_kernel_compiler_binding(binding);
        let mut arguments = session
            .place(inputs.clone(), PlacementOptions::default())?
            .into_iter()
            .map(Value::Array)
            .collect::<Vec<_>>();
        let count = arguments.len();
        let execute = |arguments: Vec<Value>, forward: bool| -> Result<Vec<Value>, Box<dyn Error>> {
            let types = arguments.iter().map(|value| value.r#type().into_owned()).collect();
            let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
                |_, _, inputs| {
                    let mut inputs = inputs.project_parameters::<ArrayType>()?;
                    if precision == Precision::Reconstructed {
                        for (input, heads) in inputs.iter_mut().zip([HEADS, GROUPS, GROUPS]) {
                            let rows = input.reshape([TOKENS * heads, 256])?;
                            let definition =
                                reconstruct_rows::definition(&rows.r#type()).map_err(ProgramError::custom)?;
                            let rounded = input.value().context().call_projected_kernel(&definition, &[rows])?;
                            *input = rounded[0].reshape([TOKENS, heads, 256])?;
                        }
                    }

                    let outputs = if forward {
                        super::native::forward(&inputs, precision, online)?
                    } else if precision.is_native() {
                        let (inputs, saved) = inputs.split_at(count);
                        super::native::attention(inputs, precision, saved, online)?
                    } else if SIZE == 512 {
                        Vec::from(attention::<u32, SIZE, 16, 2, _>(&inputs)?)
                    } else {
                        Vec::from(attention::<u8, SIZE, 32, 4, _>(&inputs)?)
                    };
                    Ok(outputs.into_iter().map(|output| output.into_value()).collect())
                },
                vec![],
                types,
                options.clone(),
            )?;
            let compiled = staged.lower(&session)?.compile(&session)?;
            Ok(compiled.into_executable().execute(&session, arguments)?)
        };

        let mut outputs = Vec::new();
        if split || online {
            // Only the separate statistics traversal needs the second query-major table. Online backward
            // reuses the output and both row statistics in addition to the channel encodings of Q and K.
            let end = if online || precision == Precision::Nvfp4 { 7 } else { 9 };
            let mut state = execute([&arguments[..3], &arguments[4..end]].concat(), true)?;
            outputs.push(if online { state[0].clone() } else { state.remove(0) });
            arguments.extend(state);
        }
        outputs.extend(execute(arguments, false)?);

        let mut host = Vec::new();
        for output in outputs {
            host.push(output.as_array().ok_or("expected an array output")?.copy_to_host()?);
        }

        if precision.is_native() {
            return super::reference::check(&inputs, &host, precision, online);
        }
        if precision == Precision::Reconstructed {
            reconstruct(&mut inputs)?;
        }
        check::<SIZE>(&inputs, &host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_visits() -> Result<(), Box<dyn Error>> {
        // Every token after the root is a leaf. The last query tile sees the root in the first window and
        // its own four key tiles in the next. In reverse, every query tile must visit the root.
        let tokens = WINDOW_TILES * 32 + ROWS;
        let mut ends = (1..=tokens as u32).collect::<Vec<_>>();
        ends[0] = tokens as u32;
        let [tiles, counts] = visits(&ends, 32, true, DataType::U8)?;
        let last = tokens / ROWS - 1;
        assert_eq!(&counts.elements::<u32>()?[last * 2..], &[1, 4]);
        let tiles = tiles.elements::<u8>()?;
        assert_eq!(tiles[last * 2 * WINDOW_TILES], 0);
        assert_eq!(&tiles[(last * 2 + 1) * WINDOW_TILES..][..4], &[0, 1, 2, 3]);

        let [tiles, counts] = visits(&ends, 32, false, DataType::U8)?;
        assert_eq!(&counts.elements::<u32>()?[..4], &[256, 4, 4, 0]);
        assert_eq!(&tiles.elements::<u8>()?[255..260], &[255, 0, 1, 2, 3]);

        // Absolute indices retain the high bits when a single traversal crosses a window boundary.
        let [tiles, counts] = visits(&ends, 16, true, DataType::U32)?;
        assert_eq!(counts.elements::<u32>()?[last], 9);
        let start = last * (tokens / 16);
        assert_eq!(&tiles.elements::<u32>()?[start..start + 9], &[0, 512, 513, 514, 515, 516, 517, 518, 519]);
        Ok(())
    }

    #[test]
    fn test_reconstruct() -> Result<(), Box<dyn Error>> {
        let inputs = example::<16>(Precision::Bf16)?;
        let mut mixed = inputs.clone();
        reconstruct(&mut mixed)?;
        for (original, rounded) in inputs[..3].iter().zip(&mixed[..3]) {
            assert_eq!(original.r#type(), rounded.r#type());
            assert_ne!(original.storage_bytes(), rounded.storage_bytes());
        }
        assert_eq!(inputs[3..], mixed[3..]);
        Ok(())
    }
}
