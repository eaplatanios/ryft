//! Fused NVFP4 block quantization for XLA on Blackwell GPUs.

use ryft_core::{
    Abs, Add, And, ArrayType, BlockGlobalScale, BlockQuantize, BlockQuantizedValue, BlockQuantizer, BlockScaleFormat,
    BlockScaleRule, BlockScaledDotConfiguration, Broadcast, Compare, ComparisonDirection, Concatenate,
    ConvertElementType, CustomCall, CustomCallOperation, DataType, Div, DotDimensionNumbers, Fill, Iota, Maximum,
    Minimum, Mul, Pad, ProgramError, ProjectedValue, RandomAlgorithm, RandomState, Reduce, ReducePrecision,
    ReductionKind, ReferenceRead, ReferenceWrite, Reshape, Select, Sharding, Shift, Slice, Transpose, TypeError, Typed,
    Value, ValueProjection, Xor,
};
use ryft_kernels::{Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess, KernelTracer};

use crate::xla::cublaslt::{
    TILE_ROWS, Tracer, is_whole_device_array, scaled_matmul, tile_scales, tiled_scale_count, untile_scales,
};
use crate::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter};
use crate::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterBinding,
    CudaScalarType, CudaTensorMapLayout, CudaTensorMapSwizzle,
};

/// Dynamic shared memory of `ryft_nvfp4_tile_maxima`: four buffers of 8 KiB, four barriers and eight partial maxima.
const TILE_MAXIMA_SHARED_MEMORY_BYTES: u32 = 32_832;

/// Dynamic shared memory of `ryft_nvfp4_pair_combined`, the size of its `CombinedPairShared`.
const COMBINED_PAIR_SHARED_MEMORY_BYTES: u32 = 232_128;

/// Computes block scales, draws stochastic rounding samples and packs pairs of NVFP4 elements in a single CUDA launch
/// per matrix after determining its global scale. For training with the signed Hadamard transform, the reduction and
/// packing kernels each read the original `BF16` input and compute the transform in registers. They produce both packed
/// orientations without storing a widened matrix. Each matrix uses 16-element row or column blocks, or square weight
/// tiles with nearest rounding. [`Nvfp4Recipe::TransformerEngine`] derives the scales of weight tiles from the maximum
/// of the matrix instead of its global scale. Other formats, shapes, placements and random algorithms use the portable
/// implementation unless the request requires native stochastic rounding. In that case the quantizer returns an error
/// to preserve the selected numerical policy.
///
/// Compile [`Self::SOURCE`] to PTX with `nvcc -std=c++17 --ptx -arch=sm_100a --ftz=false` and provide the resulting
/// image to [`Self::new`]. Use the quantizer with [`BlockScaledDotConfiguration::with_quantizer`] on a session with the
/// [CUDA runtime provider](crate::xla::runtime_provider). The provider's safety contract requires trusted images and
/// excludes graph capture. Use finite inputs and positive finite global scales.
///
/// The quantizer reproduces the portable codes, scales and draws unless [`Self::with_recipe`] selects
/// [`Nvfp4Recipe::Native`] or [`Nvfp4Recipe::TransformerEngine`].
pub struct Nvfp4Quantizer {
    /// PTX for the entry points in [`Self::SOURCE`].
    ptx: Box<[u8]>,

    /// Arithmetic of the stochastic rounding.
    recipe: Nvfp4Recipe,
}

impl Nvfp4Quantizer {
    /// CUDA source for the matrix packing kernels.
    pub const SOURCE: &str = include_str!("nvfp4.cu");

    /// Creates a quantizer from the `sm_100a` PTX image compiled from [`Self::SOURCE`]. It uses
    /// [`Nvfp4Recipe::Portable`].
    pub fn new(ptx: impl Into<Box<[u8]>>) -> Self {
        Self { ptx: ptx.into(), recipe: Nvfp4Recipe::Portable }
    }

    /// Selects the arithmetic of the stochastic rounding. The recipe is part of the numerical policy of a
    /// training run, so record it with the run and keep it when restarting from a checkpoint.
    pub fn with_recipe(mut self, recipe: Nvfp4Recipe) -> Self {
        self.recipe = recipe;
        self
    }

    /// Returns the arithmetic of the stochastic rounding.
    pub fn recipe(&self) -> Nvfp4Recipe {
        self.recipe
    }
}

/// Scale arithmetic and rounding for [`Nvfp4Quantizer`]. [`Self::Portable`] and [`Self::Native`] share the same
/// block scales and nearest rounding. [`Self::TransformerEngine`] also changes how the quantizer computes scales.
/// Within a recipe, the same [`RandomState`] replays the same stochastic rounding.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Nvfp4Recipe {
    /// The rounding of [`BlockQuantize`]. Every element divides by the global scale and by its block scale and uses one
    /// `f32` sample of [`RandomState::random_uniform`], which keeps 24 random bits. The codes are those of the portable
    /// implementation.
    Portable,

    /// The rounding of the `cvt.rs.satfinite.e2m1x4.f32` instruction of `sm_100a`, which converts four elements
    /// with one random word. Use this recipe with stochastic gradient rounding and the Hadamard transform, as in
    /// [`BlockScaledDotConfiguration::nvfp4_training`]. Use `bf16` activations and request a `bf16` result with
    /// [`BlockScaledDotConfiguration::with_accumulation_type`] so the output cotangent also has type `bf16`.
    /// The following choices determine the native codes and the order of the random draws.
    ///
    ///   - Each element is multiplied by the reciprocal of the product of its decoded block scale and the global scale.
    ///     If the reciprocal overflows, the element is divided by the product directly.
    ///   - A magnitude rounds away from zero when its 16 leading discarded bits and the 16 random bits of its element
    ///     carry. Negative magnitudes that round to zero remain negative zeros.
    ///   - The random words are [`RandomState::rng_bit_generator`] draws of `u32` at `state`, of shape
    ///     `[1, rows, columns / 4]` for the original matrix followed by `[1, rows / 4, columns]` for the transformed
    ///     matrix. Each word serves four consecutive elements of a block. The first and third elements take their low
    ///     bytes from bits 0 to 7 and 8 to 15 and their high bytes from bits 16 to 23 and 24 to 31. The second and
    ///     fourth elements read the 16 bits of the first and third in reverse order, so the two elements of such a
    ///     pair are not independent.
    ///
    /// This recipe also contracts the packed operands with cuBLASLt for supported shapes. The product accumulates
    /// in `f32`, applies both global scales and converts to the result type without a full-size `f32` intermediate.
    /// Its kernels read block scales in tiles of 128 rows and four blocks. The paired packer stores them in this
    /// order for activations and cotangents whose dimensions are multiples of 128. Weight scales remain compact
    /// until the product. The session loads `libcublasLt` on first use. Other shapes use [`ryft_core::ScaledDot`].
    ///
    /// The quantizer returns an error instead of using the portable implementation when it cannot round a matrix with
    /// this recipe.
    Native,

    /// The arithmetic of the NVFP4 recipe of NVIDIA Transformer Engine 2.22 for a `bf16` matrix packed together with
    /// its Hadamard transform, such as an activation or, with stochastic rounding, a cotangent.
    /// [`BlockQuantizer::quantize_with_hadamard`] then produces the codes, block scales and global scales of that
    /// library with Ryft's own kernels, without loading the library, for finite inputs. A NaN element gives other
    /// codes than the library, which propagates it. The recipe differs from the other recipes in its scale arithmetic
    /// and in its random draws.
    ///
    ///   - The global encoding factor is `2688 / maximum`, at most the largest `f32` and 1 when the maximum or the
    ///     factor is zero. The block scale is the block maximum times the factor times the `f32` nearest to 1/6,
    ///     rounded to E4M3 with saturation.
    ///   - Each element is multiplied by the reciprocal of the rounded product of its decoded block scale and the
    ///     reciprocal of the global encoding factor, at most the largest `f32`, and the product rounds to the nearest
    ///     code with saturation. This differs from the portable division by both scales in some positions.
    ///   - The transformed matrix is rounded to `bf16` before its maximum and its codes are computed. Each transformed
    ///     element is a sum of 16 products, which the kernels compute with tensor core instructions. These truncate
    ///     every product toward zero to 25 bits below the leading bit of the largest one, add the truncated products
    ///     exactly and round the sum to `f32` toward zero. The portable definition of the recipe follows this
    ///     behavior, which was measured for `tcgen05.mma` and `mma.sync` on compute capability 10.0.
    ///   - Stochastic rounding reads the two words of a `ThreeFry` state as the seed and the offset of the library's
    ///     Philox-4x32 generator, and both orientations share this state. Each block of 16 elements reads the four
    ///     words of one Philox output, at the position where the library draws them. Equal states replay equal codes.
    ///
    /// Both orientations store their block scales in the order of the matrix product, and the recipe contracts the
    /// packed operands with cuBLASLt like [`Self::Native`]. The quantizer returns each global scale as
    /// [`BlockScaleFormat::current_scale`] of the measured maximum, as `TransformerEngineQuantizer` does. The recipe
    /// requires whole `bf16` matrices whose rows and columns are multiples of 128 and returns an error for every other
    /// request of [`BlockQuantizer::quantize_with_hadamard`]. Like [`Self::Native`], it rounds stochastically only
    /// together with the transform.
    ///
    /// Weights pack in square tiles of 16 × 16 elements with the same arithmetic and one block scale per tile, which
    /// both orientations share. The matrix is rounded to `bf16` first, and [`BlockQuantizer::rhs_precision`] declares
    /// that precision, so its current maximum describes the values that the recipe packs. A provided global scale
    /// stands for the maximum 2688 times larger. [`BlockQuantizer::quantize_with_transpose`] and tiled requests of
    /// [`BlockQuantizer::quantize`] accept replicated `bf16` and `f32` matrices whose rows and columns are multiples of
    /// 16 and return an error otherwise. Other matrices that are not packed together with their transform keep the
    /// nearest codes of the other recipes.
    TransformerEngine,
}

impl BlockQuantizer<Tracer> for Nvfp4Quantizer {
    fn rhs_precision(&self, format: BlockScaleFormat) -> Option<DataType> {
        // The combined-scale recipe packs `bf16` weights, so their maximum is measured on the values that it packs.
        (self.recipe == Nvfp4Recipe::TransformerEngine && format == BlockScaleFormat::nvfp4()).then_some(DataType::BF16)
    }

    fn quantize(
        &self,
        input: &Tracer,
        format: BlockScaleFormat,
        block_axes: &[usize],
        global_scale: Option<BlockGlobalScale<'_, Tracer>>,
        state: Option<&RandomState<Tracer>>,
    ) -> Result<Option<(Tracer, Tracer)>, ProgramError> {
        if self.recipe != Nvfp4Recipe::Portable && state.is_some() {
            return Err(TypeError::invalid(format!(
                "`Nvfp4Recipe::{:?}` rounds stochastically only together with the Hadamard transform",
                self.recipe,
            ))
            .into());
        }

        if self.recipe == Nvfp4Recipe::TransformerEngine && block_axes == [1, 2] {
            let [bytes, scales]: [Tracer; 2] =
                self.combined_tiles(input, format, global_scale, Layout::Tiles)?.try_into().unwrap();
            return Ok(Some((bytes, scales)));
        }

        let Some(global_scale) = global_scale else { return Ok(None) };
        if format != BlockScaleFormat::nvfp4() {
            return Ok(None);
        }

        let mut inputs = vec![input, global_scale.scale()];
        if let Some(state) = state {
            inputs.push(state.value());
        }

        let layout = match block_axes {
            [2] => Layout::Rows,
            [1] => Layout::Columns,
            [1, 2] => Layout::Tiles,
            _ => return Ok(None),
        };

        let types = inputs.iter().map(|value| value.r#type().into_owned()).collect();
        let Some(pack) = Pack::new(types, layout, Nvfp4Recipe::Portable)? else { return Ok(None) };
        let [bytes, scales] = pack.launch(&self.ptx, &inputs)?;

        Ok(Some((pack.elements(&bytes, false)?, scales.bitcast_element_type(DataType::F8E4M3FN)?)))
    }

    fn quantize_with_hadamard(
        &self,
        input: &Tracer,
        format: BlockScaleFormat,
        state: Option<&RandomState<Tracer>>,
    ) -> Result<Option<[BlockQuantizedValue<Tracer>; 2]>, ProgramError> {
        // Check the key and both output layouts before staging either launch.
        let ty = input.r#type().into_owned();
        let scalar = ArrayType::scalar(DataType::F32);

        if self.recipe == Nvfp4Recipe::TransformerEngine {
            let mut types = vec![ty.clone(), scalar.clone(), scalar.clone()];
            types.extend(state.map(|state| state.value().r#type().into_owned()));
            let packs = (format == BlockScaleFormat::nvfp4())
                .then(|| {
                    let maxima = Pack::new(vec![ty.clone()], Layout::TileMaxima, self.recipe)?;
                    let pack = Pack::new(types, Layout::TiledPair, self.recipe)?;
                    Ok::<_, ProgramError>(maxima.zip(pack))
                })
                .transpose()?
                .flatten();
            let Some((maxima, pack)) = packs else {
                return Err(TypeError::invalid(
                    "`Nvfp4Recipe::TransformerEngine` requires `nvfp4` blocks, a replicated `bf16` matrix whose rows \
                     and columns are multiples of 128, and a `ThreeFry` state if any",
                )
                .into());
            };

            let [original, transformed] = maxima.launch(&self.ptx, &[input])?;
            let maximum = original.reduce(&[0, 1], ReductionKind::Max)?;
            let transformed_maximum = transformed.reduce(&[0, 1], ReductionKind::Max)?;
            let mut inputs = vec![input, &maximum, &transformed_maximum];
            inputs.extend(state.map(RandomState::value));
            let [bytes, scales, transposed, transposed_scales] = pack.launch(&self.ptx, &inputs)?;
            return Ok(Some([
                BlockQuantizedValue::new(pack.elements(&bytes, false)?, pack.scales(&scales, false)?)
                    .with_global_scale(format.current_scale(&maximum)?),
                BlockQuantizedValue::new(pack.elements(&transposed, true)?, pack.scales(&transposed_scales, true)?)
                    .with_global_scale(format.current_scale(&transformed_maximum)?),
            ]));
        }

        let mut types = vec![ty.clone(), scalar.clone(), scalar];

        if let Some(state) = state {
            types.push(state.value().r#type().into_owned());
        }

        let packs = if format == BlockScaleFormat::nvfp4() {
            // The native recipe contracts with cuBLASLt, which reads the scales of complete tiles as they are.
            let tiled = match self.recipe {
                Nvfp4Recipe::Native => Pack::new(types.clone(), Layout::TiledPair, self.recipe)?,
                Nvfp4Recipe::Portable | Nvfp4Recipe::TransformerEngine => None,
            };
            let pack = match tiled {
                Some(pack) => Some(pack),
                None => Pack::new(types, Layout::Pair, self.recipe)?,
            };
            pack.zip(Pack::new(vec![ty], Layout::Maxima, self.recipe)?)
        } else {
            None
        };

        let Some((pack, maxima)) = packs else {
            // The portable implementation would silently replace the selected rounding.
            if self.recipe == Nvfp4Recipe::Native && state.is_some() {
                return Err(TypeError::invalid(
                    "`Nvfp4Recipe::Native` requires `nvfp4` blocks, a replicated `bf16` matrix \
                     whose rows and columns are multiples of 16, and a `ThreeFry` state",
                )
                .into());
            }
            return Ok(None);
        };

        let [original, transformed] = maxima.launch(&self.ptx, &[input])?;
        let scale = format.current_scale(&original.reduce(&[0, 1], ReductionKind::Max)?)?;
        let transformed_scale = format.current_scale(&transformed.reduce(&[0, 1], ReductionKind::Max)?)?;

        let mut inputs = vec![input, &scale, &transformed_scale];
        if let Some(state) = state {
            inputs.push(state.value());
        }
        let [bytes, scales, transposed, transposed_scales] = pack.launch(&self.ptx, &inputs)?;

        Ok(Some([
            BlockQuantizedValue::new(pack.elements(&bytes, false)?, pack.scales(&scales, false)?)
                .with_global_scale(scale),
            BlockQuantizedValue::new(pack.elements(&transposed, true)?, pack.scales(&transposed_scales, true)?)
                .with_global_scale(transformed_scale),
        ]))
    }

    fn quantize_with_transpose(
        &self,
        input: &Tracer,
        format: BlockScaleFormat,
        global_scale: BlockGlobalScale<'_, Tracer>,
    ) -> Result<Option<(Tracer, Tracer, Tracer)>, ProgramError> {
        if self.recipe == Nvfp4Recipe::TransformerEngine {
            let [bytes, scales, transposed]: [Tracer; 3] =
                self.combined_tiles(input, format, Some(global_scale), Layout::TransposedTiles)?.try_into().unwrap();
            return Ok(Some((bytes, scales, transposed)));
        }

        if format != BlockScaleFormat::nvfp4() {
            return Ok(None);
        }

        let global_scale = global_scale.scale();
        let types = vec![input.r#type().into_owned(), global_scale.r#type().into_owned()];
        let Some(pack) = Pack::new(types, Layout::TransposedTiles, Nvfp4Recipe::Portable)? else { return Ok(None) };
        let [bytes, scales, transposed] = pack.launch(&self.ptx, &[input, global_scale])?;
        Ok(Some((
            pack.elements(&bytes, false)?,
            scales.bitcast_element_type(DataType::F8E4M3FN)?,
            pack.elements(&transposed, true)?,
        )))
    }

    fn scaled_dot(
        &self,
        lhs: &BlockQuantizedValue<Tracer>,
        rhs: &BlockQuantizedValue<Tracer>,
        dimensions: &DotDimensionNumbers,
        accumulation_type: DataType,
        data_type: DataType,
    ) -> Result<Option<Tracer>, ProgramError> {
        // `scaled_matmul` also contracts MXFP8 inputs, which this quantizer does not pack.
        if self.recipe == Nvfp4Recipe::Portable || lhs.elements.r#type().data_type() != DataType::F4E2M1FN {
            return Ok(None);
        }
        scaled_matmul(lhs, rhs, dimensions, accumulation_type, data_type)
    }
}

impl Nvfp4Quantizer {
    /// Packs `input` in square tiles with [`Nvfp4Recipe::TransformerEngine`], with the transpose of the tiles for
    /// [`Layout::TransposedTiles`]. The matrix is rounded to `bf16` first. Its maximum magnitude is the measured one
    /// of [`BlockGlobalScale::Current`], or the scale of [`BlockGlobalScale::Provided`] times 2688, the product of the
    /// largest E4M3 and E2M1 magnitudes. Returns the codes, the tile scales and, for the transpose, its codes.
    fn combined_tiles(
        &self,
        input: &Tracer,
        format: BlockScaleFormat,
        global_scale: Option<BlockGlobalScale<'_, Tracer>>,
        layout: Layout,
    ) -> Result<Vec<Tracer>, ProgramError> {
        let error = || {
            ProgramError::from(TypeError::invalid(
                "`Nvfp4Recipe::TransformerEngine` packs square tiles only of `nvfp4` blocks of a replicated `bf16` or \
                 `f32` matrix whose rows and columns are multiples of 16, with an `f32` global scale",
            ))
        };

        let data_type = input.r#type().data_type();
        let Some(global_scale) = global_scale
            .filter(|_| format == BlockScaleFormat::nvfp4() && matches!(data_type, DataType::BF16 | DataType::F32))
        else {
            return Err(error());
        };

        // XLA removes a conversion to `bf16` and back, so `f32` values are rounded with `reduce_precision` instead.
        let input = match data_type {
            DataType::BF16 => input.convert_element_type(DataType::F32)?,
            _ => input.reduce_precision(8, 7)?,
        };

        let maximum = match global_scale {
            BlockGlobalScale::Provided(scale) => {
                scale.mul(&input.domain().fill(&ArrayType::scalar(DataType::F32), 6.0f64 * 448.0)?)?
            }
            BlockGlobalScale::Current { maximum, .. } => maximum.clone(),
        };

        let types = vec![input.r#type().into_owned(), maximum.r#type().into_owned()];
        let Some(pack) = Pack::new(types, layout, self.recipe)? else { return Err(error()) };
        let outputs = Tracer::custom_call(&pack.custom_call(&self.ptx)?, [&input, &maximum])?;

        let mut results =
            vec![pack.elements(&outputs[0], false)?, outputs[1].bitcast_element_type(DataType::F8E4M3FN)?];
        if let Some(transposed) = outputs.get(2) {
            results.push(pack.elements(transposed, true)?);
        }

        Ok(results)
    }
}

/// Layout of the output buffers of one launch.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Layout {
    /// Quantize consecutive groups of 16 columns.
    Rows,

    /// Quantize consecutive groups of 16 rows.
    Columns,

    /// Quantize square tiles of 16 rows and columns.
    Tiles,

    /// Also write the transpose of the quantized square tiles.
    TransposedTiles,

    /// Compute partial maxima of the original and transformed matrices.
    Maxima,

    /// Quantize rows and transformed columns, storing the latter transposed.
    Pair,

    /// Quantize like [`Self::Pair`] and store both scale arrays in the order of [`tile_scales`], in which a matrix
    /// product reads them. Under [`Nvfp4Recipe::TransformerEngine`], the second and third inputs are the maxima of
    /// the original and the transformed matrix instead of their global scales.
    TiledPair,

    /// Compute the maxima of the original and the `bf16` transformed matrices in tiles of 128 rows and columns.
    TileMaxima,
}

impl Layout {
    /// Describes the buffers of one launch and traces the corresponding reference computation.
    fn definition(
        self,
        types: &[ArrayType],
        rows: usize,
        columns: usize,
        stochastic: bool,
        recipe: Nvfp4Recipe,
    ) -> Result<KernelDefinition, ProgramError> {
        let blocks = columns.div_ceil(128);
        let bytes = |m, n| ArrayType::new_static(DataType::U8, [1, m, n]);
        let outputs = match self {
            Self::Rows => vec![bytes(rows, columns / 2), bytes(rows, columns / 16)],
            Self::Columns => vec![bytes(rows, columns / 2), bytes(rows / 16, columns)],
            Self::Tiles => vec![bytes(rows, columns / 2), bytes(rows / 16, columns / 16)],
            Self::TransposedTiles => {
                vec![bytes(rows, columns / 2), bytes(rows / 16, columns / 16), bytes(columns, rows / 2)]
            }
            Self::Maxima => vec![ArrayType::new_static(DataType::F32, [rows / 16, blocks]); 2],
            Self::Pair => vec![
                bytes(rows, columns / 2),
                bytes(rows, columns / 16),
                bytes(columns, rows / 2),
                bytes(columns, rows / 16),
            ],
            Self::TiledPair => vec![
                bytes(rows, columns / 2),
                ArrayType::new_static(DataType::U8, [tiled_scale_count(rows, columns)]),
                bytes(columns, rows / 2),
                ArrayType::new_static(DataType::U8, [tiled_scale_count(columns, rows)]),
            ],
            Self::TileMaxima => vec![ArrayType::new_static(DataType::F32, [rows / 128, columns / 128]); 2],
        };

        let mut parameters = types
            .iter()
            .cloned()
            .map(|ty| KernelParameter::whole_array(ty, KernelParameterAccess::ReadOnly))
            .collect::<Result<Vec<_>, _>>()
            .map_err(ProgramError::custom)?;
        for ty in outputs {
            parameters.push(
                KernelParameter::whole_array(ty, KernelParameterAccess::WriteOnly).map_err(ProgramError::custom)?,
            );
        }

        let grid = Grid::new(vec![]).map_err(ProgramError::custom)?;
        let operation = KernelCallOperation::new(grid, parameters).map_err(ProgramError::custom)?;
        KernelDefinition::trace(operation, |(references, _)| {
            let read = |index: usize| -> Result<_, ProgramError> {
                Ok(ValueProjection::<ArrayType>::into_projected(references[index].read()?)?)
            };

            let input = read(0)?.convert_element_type(DataType::F32)?;
            let outputs = &references[types.len()..];
            let paired = matches!(self, Self::Pair | Self::TiledPair);

            // Bytes of block scales in the order in which this layout stores them.
            let stored = |scales: &ProjectedValue<ArrayType, KernelTracer>| {
                let bytes = scales.bitcast_element_type(DataType::U8)?;
                if self == Self::TiledPair { tile_scales(&bytes) } else { Ok(bytes) }
            };

            // The transform of the combined-scale recipe is rounded to `bf16` before any further use.
            let rounded_transform = |value: &ProjectedValue<ArrayType, KernelTracer>| {
                tensor_core_transform(value)?
                    .convert_element_type(DataType::BF16)?
                    .convert_element_type(DataType::F32)
            };

            if self == Self::TileMaxima {
                let transformed = rounded_transform(&input)?;
                for (value, output) in [input, transformed].into_iter().zip(outputs) {
                    let maxima = value
                        .abs()?
                        .reshape([rows / 128, 128, columns / 128, 128])?
                        .reduce(&[1, 3], ReductionKind::Max)?;
                    output.write(&maxima.into_value())?;
                }
                return Ok(());
            }

            if self == Self::TiledPair && recipe == Nvfp4Recipe::TransformerEngine {
                let transformed = rounded_transform(&input)?;
                let state = stochastic.then(|| read(types.len() - 1)).transpose()?;
                for (index, (value, axis)) in [(&input, 2), (&transformed, 1)].into_iter().enumerate() {
                    let bits = state.as_ref().map(|state| combined_draws(state, rows, columns, axis)).transpose()?;
                    let (elements, scales) = encode_combined(value, &read(1 + index)?, &[axis], bits.as_ref())?;

                    // The transformed matrix is stored transposed.
                    let (elements, scales, rows, columns) = if index == 0 {
                        (elements, scales, rows, columns)
                    } else {
                        (elements.transpose([0, 2, 1])?, scales.transpose([0, 2, 1])?, columns, rows)
                    };

                    let bytes = elements.reshape([1, rows, columns / 2, 2])?.bitcast_element_type(DataType::U8)?;

                    outputs[2 * index].write(&bytes.into_value())?;
                    outputs[2 * index + 1].write(&stored(&scales)?.into_value())?;
                }
                return Ok(());
            }

            if self == Self::Maxima {
                let transformed = BlockScaledDotConfiguration::apply_hadamard_transform(&input)?;
                for (value, output) in [input, transformed].into_iter().zip(outputs) {
                    let mut value = value.abs()?;
                    if !columns.is_multiple_of(128) {
                        let zero = value.domain().fill(&ArrayType::scalar(DataType::F32), 0.0f64)?;
                        value = value.pad(&zero, &[0; 3], &[0, 0, (blocks * 128 - columns) as i64], &[0; 3])?;
                    }
                    let maxima = value.reshape([rows / 16, 16, blocks, 128])?.reduce(&[1, 3], ReductionKind::Max)?;
                    output.write(&maxima.into_value())?;
                }
                return Ok(());
            }

            if paired && stochastic && recipe == Nvfp4Recipe::Native {
                let mut state = RandomState::new(read(types.len() - 1)?);
                let transformed = BlockScaledDotConfiguration::apply_hadamard_transform(&input)?;
                for (index, (value, axis)) in [(&input, 2), (&transformed, 1)].into_iter().enumerate() {
                    // Nearest rounding produces the block scales of both recipes.
                    let scale = read(1 + index)?;
                    let scales = value
                        .block_quantize_with_options(
                            16,
                            DataType::F4E2M1FN,
                            DataType::F8E4M3FN,
                            BlockScaleRule::Standard,
                            &[axis][..],
                            Some(&scale),
                            None,
                        )?
                        .scales;

                    let mut shape = [1, rows, columns];
                    shape[axis] /= 4;
                    let bits_type = ArrayType::new_static(DataType::U32, shape);
                    let (next, bits) = state.rng_bit_generator(RandomAlgorithm::ThreeFry, &bits_type)?;
                    state = next;
                    let elements = round_natively(value, &scale, &scales, &bits, axis)?;

                    // The transformed matrix is stored transposed.
                    let (elements, scales, rows, columns) = if index == 0 {
                        (elements, scales, rows, columns)
                    } else {
                        (elements.transpose([0, 2, 1])?, scales.transpose([0, 2, 1])?, columns, rows)
                    };
                    let bytes = elements.reshape([1, rows, columns / 2, 2])?.bitcast_element_type(DataType::U8)?;
                    outputs[2 * index].write(&bytes.into_value())?;
                    outputs[2 * index + 1].write(&stored(&scales)?.into_value())?;
                }

                return Ok(());
            }

            if matches!(self, Self::Tiles | Self::TransposedTiles) && recipe == Nvfp4Recipe::TransformerEngine {
                // The second input is the maximum magnitude of the matrix, and both orientations share the tile scales.
                let (elements, scales) = encode_combined(&input, &read(1)?, &[1, 2], None)?;
                let bytes = elements.reshape([1, rows, columns / 2, 2])?.bitcast_element_type(DataType::U8)?;
                outputs[0].write(&bytes.into_value())?;
                outputs[1].write(&scales.bitcast_element_type(DataType::U8)?.into_value())?;
                if self == Self::TransposedTiles {
                    let bytes = elements
                        .transpose([0, 2, 1])?
                        .reshape([1, columns, rows / 2, 2])?
                        .bitcast_element_type(DataType::U8)?;
                    outputs[2].write(&bytes.into_value())?;
                }
                return Ok(());
            }

            let axes = match self {
                Self::Rows | Self::Pair | Self::TiledPair => &[2][..],
                Self::Columns => &[1][..],
                Self::Tiles | Self::TransposedTiles => &[1, 2][..],
                Self::Maxima | Self::TileMaxima => unreachable!(),
            };

            let mut state = stochastic.then(|| read(types.len() - 1).map(RandomState::new)).transpose()?;
            let mut quantize = |value: &ProjectedValue<ArrayType, KernelTracer>, scale, axes: &[usize]| {
                let noise = if let Some(current) = state.take() {
                    let (next, samples) =
                        current.random_uniform(&ArrayType::new_static(DataType::F32, [1, rows, columns]))?;
                    state = Some(next);
                    Some(samples)
                } else {
                    None
                };
                value.block_quantize_with_options(
                    16,
                    DataType::F4E2M1FN,
                    DataType::F8E4M3FN,
                    BlockScaleRule::Standard,
                    axes,
                    Some(&read(scale)?),
                    noise.as_ref(),
                )
            };

            let packed = quantize(&input, 1, axes)?;
            let elements = packed.elements.reshape([1, rows, columns / 2, 2])?.bitcast_element_type(DataType::U8)?;
            outputs[0].write(&elements.into_value())?;
            outputs[1].write(&stored(&packed.scales)?.into_value())?;

            if paired || self == Self::TransposedTiles {
                let elements = if paired {
                    let transformed = BlockScaledDotConfiguration::apply_hadamard_transform(&input)?;
                    let packed = quantize(&transformed, 2, &[1])?;
                    outputs[3].write(&stored(&packed.scales.transpose([0, 2, 1])?)?.into_value())?;
                    packed.elements
                } else {
                    packed.elements
                };

                let bytes = elements
                    .transpose([0, 2, 1])?
                    .reshape([1, columns, rows / 2, 2])?
                    .bitcast_element_type(DataType::U8)?;
                outputs[2].write(&bytes.into_value())?;
            }

            Ok(())
        })
        .map_err(ProgramError::custom)
    }
}

/// A complete matrix forms one portable program. The CUDA implementation subdivides the same draw across blocks using
/// the state at the start of this matrix.
struct Pack {
    /// Portable program that defines the input and output buffers.
    definition: KernelDefinition,

    /// Placement shared by the packed codes and the deterministic scales at the call boundary.
    sharding: Option<Sharding>,

    /// Entry point for this block layout and rounding mode.
    symbol: &'static str,

    /// Number of rows in the local matrix.
    rows: u32,

    /// Number of columns in the local matrix.
    columns: u32,

    /// Kernel arguments in terms of the arrays of [`Self::definition`].
    parameters: Vec<CudaKernelParameterBinding>,

    /// Grid, block and dynamic shared memory of the launch.
    launch: CudaKernelLaunchDimensions,

    /// Alignment in bytes that the entry point requires of every array address.
    alignment: u64,

    /// Whether the launch stores block scales in the order of [`tile_scales`].
    tiled: bool,
}

impl Pack {
    /// Builds the portable program for a supported local matrix and its CUDA launch geometry.
    fn new(mut types: Vec<ArrayType>, layout: Layout, recipe: Nvfp4Recipe) -> Result<Option<Self>, ProgramError> {
        let paired = matches!(layout, Layout::Pair | Layout::TiledPair);
        let state_index = if paired {
            3
        } else if matches!(layout, Layout::Maxima | Layout::TileMaxima) {
            1
        } else {
            2
        };
        let Ok(sharding) = pack_sharding(&types[..state_index], types.get(state_index)) else { return Ok(None) };

        // Describe a launch in terms of local arrays. The call still binds the original sharded inputs.
        for ty in &mut types {
            if !is_whole_device_array(ty) {
                return Ok(None);
            }

            if ty.sharding().is_some() {
                *ty = ty.clone().with_sharding(None).map_err(TypeError::from)?;
            }
        }

        let shape = types[0].static_dimensions().unwrap_or_default();
        let &[1, rows, columns] = shape.as_slice() else { return Ok(None) };
        let input_type = match layout {
            Layout::Maxima | Layout::Pair | Layout::TiledPair | Layout::TileMaxima => DataType::BF16,
            _ => DataType::F32,
        };

        if types[0].data_type() != input_type
            || types.iter().take(state_index).skip(1).any(|ty| ty.data_type() != DataType::F32 || ty.rank() != 0)
            || rows == 0
            || columns == 0
            || !rows.is_multiple_of(16)
            || !columns.is_multiple_of(16)
            || rows / 16 > 65535
            || columns > u32::MAX as usize
            || (matches!(layout, Layout::TiledPair | Layout::TileMaxima)
                && !(rows.is_multiple_of(TILE_ROWS) && columns.is_multiple_of(TILE_ROWS)))
            || types
                .get(state_index)
                .is_some_and(|state| RandomAlgorithm::from_state_type(state) != Ok(RandomAlgorithm::ThreeFry))
        {
            return Ok(None);
        }

        let stochastic = types.len() > state_index;
        let symbol = match (layout, stochastic, recipe) {
            (Layout::Rows, false, _) => "ryft_nvfp4_rows",
            (Layout::Rows, true, Nvfp4Recipe::Portable) => "ryft_nvfp4_rows_stochastic",
            (Layout::Columns, false, _) => "ryft_nvfp4_columns",
            (Layout::Columns, true, Nvfp4Recipe::Portable) => "ryft_nvfp4_columns_stochastic",
            (Layout::Tiles, false, Nvfp4Recipe::TransformerEngine) => "ryft_nvfp4_tiles_combined",
            (Layout::TransposedTiles, false, Nvfp4Recipe::TransformerEngine) => "ryft_nvfp4_tiles_transposed_combined",
            (Layout::Tiles, false, _) => "ryft_nvfp4_tiles",
            (Layout::TransposedTiles, false, _) => "ryft_nvfp4_tiles_transposed",
            (Layout::Maxima, false, _) => "ryft_nvfp4_maxima",
            (Layout::Pair, false, _) => "ryft_nvfp4_pair",
            (Layout::Pair, true, Nvfp4Recipe::Portable) => "ryft_nvfp4_pair_stochastic",
            (Layout::Pair, true, Nvfp4Recipe::Native) => "ryft_nvfp4_pair_stochastic_native",
            (Layout::TiledPair, false, Nvfp4Recipe::TransformerEngine) => "ryft_nvfp4_pair_combined",
            (Layout::TiledPair, false, _) => "ryft_nvfp4_pair_tiled",
            (Layout::TileMaxima, false, _) => "ryft_nvfp4_tile_maxima",
            (Layout::TiledPair, true, Nvfp4Recipe::Native) => "ryft_nvfp4_pair_stochastic_native_tiled",
            (Layout::TiledPair, true, Nvfp4Recipe::TransformerEngine) => "ryft_nvfp4_pair_combined_stochastic",
            _ => return Ok(None),
        };

        let definition = layout.definition(&types, rows, columns, stochastic, recipe)?;
        let (rows, columns) = (rows as u32, columns as u32);
        let count = definition.operation().parameters().len();
        let combined =
            layout == Layout::TileMaxima || (layout == Layout::TiledPair && recipe == Nvfp4Recipe::TransformerEngine);
        let (parameters, launch, alignment) = if combined {
            // The kernels read the input through a tensor map of swizzled tiles of 64 columns. The layout has the rank
            // of the array, whose leading dimension of 1 the kernels address with coordinate zero.
            let (height, width) = (u64::from(rows), u64::from(columns));
            let tile_rows = if layout == Layout::TileMaxima { 64 } else { 128 };
            let map = CudaTensorMapLayout::new(
                CudaScalarType::BF16,
                [width, height, 1],
                [2 * width, 2 * height * width],
                [64, tile_rows, 1],
            )
            .with_swizzle(CudaTensorMapSwizzle::Bytes128);
            let mut parameters = vec![CudaKernelParameterBinding::TensorMap { array: 0, layout: map }];
            parameters.extend((1..count).map(CudaKernelParameterBinding::Array));
            let launch = if layout == Layout::TileMaxima {
                CudaKernelLaunchDimensions::from_2d([columns / 128, rows / 128], [128, 1])
                    .map(|launch| launch.with_dynamic_shared_memory_bytes(TILE_MAXIMA_SHARED_MEMORY_BYTES))
            } else {
                parameters.extend([rows.into(), columns.into()]);
                CudaKernelLaunchDimensions::from_2d([columns / 128, rows.div_ceil(1024)], [512, 1])
                    .map(|launch| launch.with_dynamic_shared_memory_bytes(COMBINED_PAIR_SHARED_MEMORY_BYTES))
            };

            // The packer stores 32 bytes of codes per instruction.
            (parameters, launch, 32)
        } else {
            let mut parameters = (0..count).map(CudaKernelParameterBinding::Array).collect::<Vec<_>>();
            parameters.push(columns.into());
            let threads = if paired || layout == Layout::Maxima { 128 } else { 256 };
            (parameters, CudaKernelLaunchDimensions::from_2d([columns.div_ceil(128), rows / 16], [threads, 1]), 16)
        };
        let launch = launch.map_err(ProgramError::custom)?;
        let tiled = layout == Layout::TiledPair;
        Ok(Some(Self { definition, sharding, symbol, rows, columns, parameters, launch, alignment, tiled }))
    }

    /// Binds the implementation to the verified portable buffer order, followed by the shape arguments.
    fn custom_call(&self, ptx: &[u8]) -> Result<CustomCallOperation, ProgramError> {
        let kernel = self.definition.verify().map_err(ProgramError::custom)?;
        let types = self.parameters.iter().map(|parameter| parameter.r#type()).collect::<Vec<_>>();
        let abi = CudaKernelAbi::new("ryft.nvfp4.pack", 1, types).map_err(ProgramError::custom)?;
        let artifact = CudaKernelArtifact::new(CudaArtifactFormat::Ptx, ptx, self.symbol, "sm_100a", self.launch, abi)
            .and_then(|artifact| artifact.with_pointer_alignment(self.alignment))
            .map_err(ProgramError::custom)?;
        let adapter =
            CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, self.parameters.clone())
                .with_row_major_layouts(true);
        adapter
            .custom_call_with_sharding(&kernel, &artifact, self.sharding.as_ref())
            .map_err(ProgramError::custom)
    }

    /// Stages the implementation on the original inputs, retaining their placement.
    fn launch<const N: usize>(&self, ptx: &[u8], inputs: &[&Tracer]) -> Result<[Tracer; N], ProgramError> {
        Ok(Tracer::custom_call(&self.custom_call(ptx)?, inputs.iter().copied())?.try_into().unwrap())
    }

    /// Unpacks the innermost pairs as a bitcast, preserving the order produced by the kernel.
    fn elements(&self, bytes: &Tracer, transposed: bool) -> Result<Tracer, ProgramError> {
        let (rows, columns) = if transposed { (self.columns, self.rows) } else { (self.rows, self.columns) };
        bytes.bitcast_element_type(DataType::F4E2M1FN)?.reshape([1, rows as usize, columns as usize])
    }

    /// Returns the block scales of the matrix, or of its transpose, in matrix order from the bytes that the kernel
    /// stored. A product that reads tiled scales uses the stored bytes of a tiled launch without a copy.
    fn scales(&self, bytes: &Tracer, transposed: bool) -> Result<Tracer, ProgramError> {
        let (rows, columns) = if transposed { (self.columns, self.rows) } else { (self.rows, self.columns) };
        let scales = bytes.bitcast_element_type(DataType::F8E4M3FN)?;
        if self.tiled { untile_scales(&scales, rows as usize, columns as usize / 16) } else { Ok(scales) }
    }
}

/// Returns the placement of one packing call as a scalar sharding. All outputs share the manual variation of the
/// matrix and its scales. An additional varying axis in the random state would affect only the codes, so the fused
/// call cannot represent it.
pub(super) fn pack_sharding(inputs: &[ArrayType], state: Option<&ArrayType>) -> Result<Option<Sharding>, TypeError> {
    let mut sharding = None;
    for input in inputs.iter().filter_map(ArrayType::sharding) {
        let output = sharding.get_or_insert_with(|| Sharding::replicated(input.mesh().clone(), 0));
        if input.mesh() != output.mesh() {
            return Err(TypeError::invalid("`NVFP4` packing requires inputs on one mesh"));
        }
        output.extend_varying_manual_axes(input.varying_manual_axes().iter().cloned())?;
    }

    if let Some(state) = state.and_then(ArrayType::sharding) {
        if sharding.as_ref().is_some_and(|output| state.mesh() != output.mesh()) {
            return Err(TypeError::invalid("`NVFP4` packing requires inputs on one mesh"));
        }
        if state
            .varying_manual_axes()
            .iter()
            .any(|axis| !sharding.as_ref().is_some_and(|output| output.varying_manual_axes().contains(axis)))
        {
            return Err(TypeError::invalid(
                "`NVFP4` packing cannot vary the random state along additional manual axes",
            ));
        }
    }

    Ok(sharding)
}

/// Traces the stochastic rounding of [`Nvfp4Recipe::Native`] for one orientation of a matrix. `value` is the `f32`
/// matrix in `[1, rows, columns]` order, `scales` holds its block scales along `axis` and every word of `bits` serves
/// four consecutive elements along `axis`.
fn round_natively(
    value: &ProjectedValue<ArrayType, KernelTracer>,
    global_scale: &ProjectedValue<ArrayType, KernelTracer>,
    scales: &ProjectedValue<ArrayType, KernelTracer>,
    bits: &ProjectedValue<ArrayType, KernelTracer>,
    axis: usize,
) -> Result<ProjectedValue<ArrayType, KernelTracer>, ProgramError> {
    let domain = value.domain();
    let ty = value.r#type().into_owned();
    let shape = ty.static_dimensions().unwrap();

    // Repeat each value for the consecutive elements along `axis` that share it.
    let expand = |values: &ProjectedValue<ArrayType, KernelTracer>, count: usize| {
        let mut dimensions = values.r#type().static_dimensions().unwrap();
        dimensions.insert(axis + 1, 1);
        let values = values.reshape(dimensions.clone())?;
        dimensions[axis + 1] = count;
        values.broadcast_to(dimensions)?.reshape(shape.clone())
    };

    // Current scales are at least 2^-126 and decoded block scales at least 2^-9. A subnormal product can still have
    // an infinite reciprocal. Divide by the product in that case to retain small quotients and signed zeros.
    let decoded = expand(&scales.convert_element_type(DataType::F32)?, 16)?;
    let global_scale = global_scale.reshape([1, 1, 1])?.broadcast_to(shape.clone())?;
    let product = decoded.mul(&global_scale)?;
    let reciprocal = domain.fill(&ty, 1.0f64)?.div(&product)?;
    let finite = reciprocal.compare(&domain.fill(&ty, f64::INFINITY)?, ComparisonDirection::LessThan)?;
    let scaled = finite.select(&value.mul(&reciprocal)?, &value.div(&product)?)?;
    round_with_samples(&scaled, bits, axis)
}

/// Traces the conversion instruction for stochastic rounding, with saturation, of the scaled `f32` matrix `scaled` in
/// `[1, rows, columns]` order. Every word of `bits` serves four consecutive elements along `axis`.
fn round_with_samples(
    scaled: &ProjectedValue<ArrayType, KernelTracer>,
    bits: &ProjectedValue<ArrayType, KernelTracer>,
    axis: usize,
) -> Result<ProjectedValue<ArrayType, KernelTracer>, ProgramError> {
    let domain = scaled.domain();
    let ty = scaled.r#type().into_owned();
    let shape = ty.static_dimensions().unwrap();
    let bits_type = bits.r#type().into_owned();
    let word = |constant: u32| domain.fill(&bits_type, f64::from(constant));

    // Codes below 2 are 0.5 apart, codes below 4 are 1 apart and the remaining codes are 2 apart.
    let magnitude = scaled.abs()?.minimum(&domain.fill(&ty, 6.0f64)?)?;
    let mut step = domain.fill(&ty, 0.5f64)?;
    for (threshold, increment) in [(2.0f64, 0.5f64), (4.0, 1.0)] {
        let above = magnitude
            .compare(&domain.fill(&ty, threshold)?, ComparisonDirection::GreaterThanOrEqual)?
            .convert_element_type(DataType::F32)?;
        step = step.add(&above.mul(&domain.fill(&ty, increment)?)?)?;
    }

    // The two 16-bit halves of a word serve its first and third elements. Reversing the bits of a half
    // in four exchanges of adjacent groups gives the sample of the following element.
    let byte = |index: u32| bits.div(&word(1 << (8 * index))?)?.and(&word(0xff)?);
    let reverse = |half: &ProjectedValue<ArrayType, KernelTracer>| {
        let mut half = half.clone();
        for (mask, width) in [(0x5555, 2), (0x3333, 4), (0x0f0f, 16), (0x00ff, 256)] {
            let (mask, width) = (word(mask)?, word(width)?);
            half = half.and(&mask)?.mul(&width)?.add(&half.div(&width)?.and(&mask)?)?;
        }
        Ok::<_, ProgramError>(half)
    };
    let low = byte(2)?.mul(&word(256)?)?.add(&byte(0)?)?;
    let high = byte(3)?.mul(&word(256)?)?.add(&byte(1)?)?;
    let mut dimensions = bits_type.static_dimensions().unwrap();
    dimensions.insert(axis + 1, 1);
    let samples = [low.clone(), reverse(&low)?, high.clone(), reverse(&high)?]
        .iter()
        .map(|sample| sample.reshape(dimensions.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let samples = ProjectedValue::concatenate(&samples, axis + 1)?.reshape(shape)?;

    // A magnitude rounds away from zero when its 16 leading discarded bits and its sample carry.
    let fraction = domain.fill(&ty, 65536.0f64)?;
    let units = magnitude.div(&step)?.mul(&fraction)?.convert_element_type(DataType::U32)?;
    let samples_type = samples.r#type().into_owned();
    let rounded = units.add(&samples)?.div(&domain.fill(&samples_type, 65536.0f64)?)?;
    let rounded = rounded.convert_element_type(DataType::F32)?.mul(&step)?.minimum(&domain.fill(&ty, 6.0f64)?)?;

    // Every rounded magnitude is a code, so the conversion is exact. Adding the sign bit keeps negative zeros.
    let sign = scaled.bitcast_element_type(DataType::U32)?.and(&domain.fill(&samples_type, 2147483648.0f64)?)?;
    rounded
        .bitcast_element_type(DataType::U32)?
        .add(&sign)?
        .bitcast_element_type(DataType::F32)?
        .convert_element_type(DataType::F4E2M1FN)
}

/// Traces the transform of [`Nvfp4Recipe::TransformerEngine`] for the `f32` matrix `value` in `[1, rows, columns]`
/// order, whose elements are `bf16` values, as the tensor cores of compute capability 10.0 compute it. Each transformed
/// element is a sum of 16 products of an element and a coefficient of ±1/4. On a B200, `tcgen05.mma` and `mma.sync`
/// both truncated every product toward zero to 25 bits below the leading bit of the largest product, added the
/// truncated products exactly and rounded the sum to `f32` toward zero, or to an infinity beyond the largest `f32`.
/// This model reproduced all 33,554,432 measured sums of each instruction, including sums whose terms spread over
/// more than 40 binades, sums with subnormal terms and sums beyond the largest `f32`.
fn tensor_core_transform(
    value: &ProjectedValue<ArrayType, KernelTracer>,
) -> Result<ProjectedValue<ArrayType, KernelTracer>, ProgramError> {
    let domain = value.domain();
    let shape = value.r#type().static_dimensions().unwrap();
    let (rows, columns) = (shape[1], shape[2]);
    let grouped = value.convert_element_type(DataType::F64)?.reshape([1, rows / 16, 16, columns])?;
    let groups = ArrayType::new_static(DataType::F64, [1, rows / 16, 1, columns]);

    // Each product has a quarter of the magnitude of its element, so scaling the elements of a group by the power of
    // two that leaves 25 bits below the leading bit of the largest one and truncating them gives the truncated
    // products in units of their last kept bit. Truncation commutes with the signs of the coefficients.
    let largest = grouped.abs()?.reduce(&[2], ReductionKind::Max)?.reshape([1, rows / 16, 1, columns])?;
    let exponent_mask = domain
        .fill(&ArrayType::new_static(DataType::U64, [1, rows / 16, 1, columns]), 0x7ff0_0000_0000_0000u64 as f64)?;
    let power = largest
        .bitcast_element_type(DataType::U64)?
        .and(&exponent_mask)?
        .bitcast_element_type(DataType::F64)?;
    let unit = power
        .compare(&domain.fill(&groups, 0.0)?, ComparisonDirection::Equal)?
        .select(&domain.fill(&groups, 1.0)?, &domain.fill(&groups, 2f64.powi(25))?.div(&power)?)?
        .broadcast_to([1, rows / 16, 16, columns])?;
    let truncated = grouped.mul(&unit)?.convert_element_type(DataType::I64)?.convert_element_type(DataType::F64)?;

    // The truncated products are integers below 2^26, so their signed sums are exact in `f64` in any order.
    let unit = unit.reshape([1, rows, columns])?;
    let exact =
        BlockScaledDotConfiguration::apply_hadamard_transform(&truncated.reshape([1, rows, columns])?)?.div(&unit)?;

    // Step the sums that rounded away from zero back by one unit in the last place. A sum that rounded to an infinity
    // stays infinite. One between the largest `f32` and the midpoint to the next power of two stays at the largest
    // `f32`, which rounds to the same `bf16` infinity.
    let nearest = exact.convert_element_type(DataType::F32)?;
    let away = nearest
        .convert_element_type(DataType::F64)?
        .abs()?
        .compare(&exact.abs()?, ComparisonDirection::GreaterThan)?;
    let finite = nearest.abs()?.compare(
        &domain.fill(&ArrayType::new_static(DataType::F32, [1, rows, columns]), f64::from(f32::MAX))?,
        ComparisonDirection::LessThanOrEqual,
    )?;
    let smaller = nearest
        .bitcast_element_type(DataType::U32)?
        .add(&domain.fill(&ArrayType::new_static(DataType::U32, [1, rows, columns]), f64::from(u32::MAX))?)?
        .bitcast_element_type(DataType::F32)?;
    away.select(&finite.select(&smaller, &nearest)?, &nearest)
}

/// Traces the rounding of [`Nvfp4Recipe::TransformerEngine`] for one orientation of a matrix. `value` is the `f32`
/// matrix in `[1, rows, columns]` order, whose blocks span 16 elements along each of `axes`, and `maximum` is the
/// maximum magnitude of the matrix. Blocks along both axes are the square tiles of weights. Without `bits` the codes
/// are the nearest ones. Otherwise, they round stochastically, and every word of `bits` serves four consecutive
/// elements along the single axis of the blocks. Returns the codes and the block scales. Every step is a single
/// rounded `f32` operation, as in the kernel.
fn encode_combined(
    value: &ProjectedValue<ArrayType, KernelTracer>,
    maximum: &ProjectedValue<ArrayType, KernelTracer>,
    axes: &[usize],
    bits: Option<&ProjectedValue<ArrayType, KernelTracer>>,
) -> Result<(ProjectedValue<ArrayType, KernelTracer>, ProjectedValue<ArrayType, KernelTracer>), ProgramError> {
    let domain = value.domain();
    let shape = value.r#type().static_dimensions().unwrap();
    let scalar = ArrayType::scalar(DataType::F32);
    let constant = |value: f32| domain.fill(&scalar, f64::from(value));
    let broadcast = |value: &ProjectedValue<ArrayType, KernelTracer>, shape: &[usize]| {
        value.reshape([1, 1, 1])?.broadcast_to(shape.to_vec())
    };

    // A zero maximum, or one so large that the factor underflows, leaves the elements unscaled.
    let (zero, one, largest) = (constant(0.0)?, constant(1.0)?, constant(f32::MAX)?);
    let encoding = constant(2688.0)?.div(maximum)?.minimum(&largest)?;
    let encoding = maximum.compare(&zero, ComparisonDirection::Equal)?.select(&one, &encoding)?;
    let encoding = encoding.compare(&zero, ComparisonDirection::Equal)?.select(&one, &encoding)?;
    let multiplier = encoding.mul(&constant(1.0 / 6.0)?)?;
    let global = one.div(&encoding)?;

    // Each blocked axis splits into its blocks and the 16 elements of a block.
    let (mut blocked, mut expanded, mut scales_shape, mut within) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (index, &extent) in shape.iter().enumerate() {
        if axes.contains(&index) {
            blocked.extend([extent / 16, 16]);
            expanded.extend([extent / 16, 1]);
            scales_shape.push(extent / 16);
            within.push(blocked.len() - 1);
        } else {
            blocked.push(extent);
            expanded.push(extent);
            scales_shape.push(extent);
        }
    }

    let peaks = value.abs()?.reshape(blocked.clone())?.reduce(&within, ReductionKind::Max)?;
    let scales = peaks
        .mul(&broadcast(&multiplier, &scales_shape)?)?
        .minimum(&domain.fill(&peaks.r#type(), 448.0f64)?)?
        .convert_element_type(DataType::F8E4M3FN)?;

    // Each element is multiplied by the reciprocal of the product of its decoded block scale and the global scale.
    let product = scales.convert_element_type(DataType::F32)?.mul(&broadcast(&global, &scales_shape)?)?;
    let factors = domain
        .fill(&product.r#type(), 1.0f64)?
        .div(&product)?
        .minimum(&domain.fill(&product.r#type(), f64::from(f32::MAX))?)?;
    let factors = factors.reshape(expanded)?.broadcast_to(blocked)?.reshape(shape.clone())?;
    let ty = value.r#type().into_owned();
    let scaled = value.mul(&factors)?;
    let codes = match bits {
        Some(bits) => round_with_samples(&scaled, bits, axes[0])?,
        None => scaled
            .maximum(&domain.fill(&ty, -6.0f64)?)?
            .minimum(&domain.fill(&ty, 6.0f64)?)?
            .convert_element_type(DataType::F4E2M1FN)?,
    };
    Ok((codes, scales))
}

/// Traces the random words of the stochastic rounding of [`Nvfp4Recipe::TransformerEngine`] for one orientation of a
/// matrix of `rows` and `columns`, whose blocks of 16 elements run along `axis`. The two words of `state` are the seed
/// and the offset of the Philox generator. Returns one `u32` word per four elements along `axis`,
/// as [`round_with_samples`] reads them. Each block reads the four words of the Philox output
/// whose counter the kernel's `draw_counter` describes.
fn combined_draws(
    state: &ProjectedValue<ArrayType, KernelTracer>,
    rows: usize,
    columns: usize,
    axis: usize,
) -> Result<ProjectedValue<ArrayType, KernelTracer>, ProgramError> {
    let domain = state.domain();
    let transposed = axis == 1;
    let mut blocks = [1, rows, columns];
    blocks[axis] /= 16;
    let wide = ArrayType::new_static(DataType::U64, blocks);
    let constant = |value: u64| domain.fill(&wide, value as f64);
    let word = |index: usize| state.slice(&[index], &[index + 1], &[1])?.reshape([1, 1, 1])?.broadcast_to(blocks);

    // The coordinates of the first element of each block. Every divisor and modulus is a power of two, so the
    // remainders are masks.
    let mut row = domain.iota(&wide, 1)?;
    let mut column = domain.iota(&wide, 2)?;
    if transposed {
        row = row.mul(&constant(16)?)?;
    } else {
        column = column.mul(&constant(16)?)?;
    }

    let part = |value: &ProjectedValue<ArrayType, KernelTracer>, divisor: u64, modulus: u64| {
        value.div(&constant(divisor)?)?.and(&constant(modulus - 1)?)
    };

    let strip = row
        .div(&constant(1024)?)?
        .mul(&constant((columns / 128) as u64)?)?
        .add(&column.div(&constant(128)?)?)?;
    let tile = strip
        .mul(&constant((rows / 128).min(8) as u64)?)?
        .add(&part(&row, 128, 8)?)?
        .add(&constant(u64::from(!transposed))?)?;

    let (thread, index) = if transposed {
        (constant(128)?.add(&part(&column, 1, 128)?)?, part(&row, 16, 8)?)
    } else {
        let thread = constant(256)?.add(&part(&row, 1, 128)?.mul(&constant(2)?)?)?.add(&part(&column, 64, 2)?)?;
        (thread, part(&column, 16, 4)?)
    };

    let offset = word(1)?;
    let low = offset.add(&index)?;
    let carry = low.compare(&offset, ComparisonDirection::LessThan)?.select(&constant(1)?, &constant(0)?)?;
    let high = tile.mul(&constant(512)?)?.add(&thread)?.add(&carry)?;

    // Split the 64-bit halves of the counter and the seed into the `u32` words of the generator.
    let halves = |value: &ProjectedValue<ArrayType, KernelTracer>| {
        let low = value.and(&constant(u64::from(u32::MAX))?)?.convert_element_type(DataType::U32)?;
        let high = value.shift_right_logical(&constant(32)?)?.convert_element_type(DataType::U32)?;
        Ok::<_, ProgramError>([low, high])
    };

    let [first, second] = halves(&low)?;
    let [third, fourth] = halves(&high)?;
    let words = philox([first, second, third, fourth], halves(&word(0)?)?)?;

    // The four words of a block serve its four groups of four elements in order.
    let mut dimensions = blocks.to_vec();
    dimensions.insert(axis + 1, 1);
    let words = words.iter().map(|word| word.reshape(dimensions.clone())).collect::<Result<Vec<_>, _>>()?;

    let mut shape = [1, rows, columns];
    shape[axis] /= 4;

    ProjectedValue::concatenate(&words, axis + 1)?.reshape(shape)
}

/// Traces ten rounds of the Philox-4x32 generator, as defined by Salmon et al. (2011), for every element of the `u32`
/// arrays `counter`, with the two key words `key` of the same shape. Returns the four output words.
fn philox(
    counter: [ProjectedValue<ArrayType, KernelTracer>; 4],
    key: [ProjectedValue<ArrayType, KernelTracer>; 2],
) -> Result<[ProjectedValue<ArrayType, KernelTracer>; 4], ProgramError> {
    let domain = counter[0].domain();
    let narrow = counter[0].r#type().into_owned();
    let wide = ArrayType::new_static(DataType::U64, narrow.static_dimensions().unwrap());
    let word = |value: u32| domain.fill(&narrow, f64::from(value));

    // Returns the high and the low word of the 64-bit product of `value` and `multiplier`.
    let multiply = |value: &ProjectedValue<ArrayType, KernelTracer>, multiplier: u32| {
        let product = value.convert_element_type(DataType::U64)?.mul(&domain.fill(&wide, f64::from(multiplier))?)?;
        let high = product.shift_right_logical(&domain.fill(&wide, 32.0f64)?)?.convert_element_type(DataType::U32)?;
        let low = product.and(&domain.fill(&wide, f64::from(u32::MAX))?)?.convert_element_type(DataType::U32)?;
        Ok::<_, ProgramError>((high, low))
    };

    let [mut first, mut second, mut third, mut fourth] = counter;
    let [mut left, mut right] = key;
    for _ in 0..10 {
        let (even_high, even_low) = multiply(&first, 0xd251_1f53)?;
        let (odd_high, odd_low) = multiply(&third, 0xcd9e_8d57)?;
        (first, second, third, fourth) =
            (odd_high.xor(&second)?.xor(&left)?, odd_low, even_high.xor(&fourth)?.xor(&right)?, even_low);
        left = left.add(&word(0x9e37_79b9)?)?;
        right = right.add(&word(0xbb67_ae85)?)?;
    }

    Ok([first, second, third, fourth])
}

#[cfg(test)]
mod tests {
    #[cfg(all(feature = "cuda-13", feature = "transformer-engine"))]
    use std::env;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, LogicalMesh, MeshAxis, MeshAxisType, Operation, ParameterProjection, ShardingDimension, StagedFunction,
        composite,
    };
    #[cfg(all(feature = "cuda-13", feature = "transformer-engine"))]
    use ryft_xla::{Array as XlaArray, RuntimeExtensions, Value as XlaValue};
    use ryft_xla::{CompilationOptions, Error as XlaError, Platform, Session, Type};

    #[cfg(all(feature = "cuda-13", feature = "transformer-engine"))]
    use crate::xla::tests::cuda_client;
    #[cfg(feature = "cuda-13")]
    use crate::xla::tests::{check_pack_launch, packing_session};
    #[cfg(all(feature = "cuda-13", feature = "transformer-engine"))]
    use crate::xla::{TransformerEngineQuantizer, runtime_provider, transformer_engine_runtime_provider};

    use super::*;

    /// Returns a subnormal `bf16` matrix, both global scales and a random state for a paired stochastic packing call.
    /// Row zero and transformed column four start with the same two magnitudes. The second tile is all zeros.
    fn subnormal_inputs() -> Vec<Array> {
        let mut values = vec![0.0f32; 32 * 16];
        values[..4].copy_from_slice(&[0.75, 0.25, -0.0, -0.25]);
        for row in 0..16 {
            let magnitude = if row % 2 == 0 { 0.25 } else { 0.125 };
            values[row * 16 + 4] = if (0xd7e8 >> row) & 1 == 0 { magnitude } else { -magnitude };
        }
        for value in &mut values {
            *value *= f32::MIN_POSITIVE;
        }

        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 32, 16]), &values)
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap();
        let scale = Array::scalar(f32::MIN_POSITIVE).unwrap();
        let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 5892).unwrap();
        vec![input, scale.clone(), scale, state.value().clone()]
    }

    /// Returns a `bf16` matrix for the combined-scale recipe whose transformed elements are exact sums in `f32`.
    /// Elements are multiples of 1/8 in [-6, 6), and the last element is the maximum 7.5. With at least 64 rows, rows
    /// 16 to 31 hold subnormal values, and the first 16 columns of row 32 and row 33 hold negative and positive zeros.
    #[cfg(feature = "cuda-13")]
    fn combined_input(rows: usize, columns: usize) -> Array {
        let mut values = (0..rows * columns).map(|index| (index % 97) as f32 / 8.0 - 6.0).collect::<Vec<_>>();
        if rows >= 64 {
            for (index, value) in values[16 * columns..32 * columns].iter_mut().enumerate() {
                *value = (index % 61) as f32 * 2.0f32.powi(-133) * if index % 3 == 0 { -1.0 } else { 1.0 };
            }
            values[32 * columns..32 * columns + 16].fill(-0.0);
            values[33 * columns..33 * columns + 16].fill(0.0);
        }
        values[rows * columns - 1] = 7.5;
        Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, columns]), &values)
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap()
    }

    /// Returns a `bf16` matrix whose groups of 16 rows spread their exponents over up to 40 binades, so that most of
    /// its transformed sums are not exact in `f32`. The spread of a group cycles through 0, 4, ..., 40 binades, and
    /// every element has a pseudorandom sign and fraction. The first column of rows 0 to 2 holds 2^20, 2^12 and
    /// 1.5 · 2^-4, and the rest of its group holds zeros. Their first transformed element lies 0.75 units in the last
    /// place of `f32` above the midpoint of two `bf16` values and is the maximum of the first tile. Rounding its sum to
    /// nearest instead of toward zero changes that maximum.
    #[cfg(feature = "cuda-13")]
    fn spread_input(rows: usize, columns: usize) -> Array {
        let mut state = 0x9e37_79b9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut values = vec![0.0f32; rows * columns];
        for group in 0..rows / 16 {
            for column in 0..columns {
                let spread = 4 * ((group * columns + column) % 11) as u32;
                let base = -28 + (next() % (41 - spread)) as i32;
                for row in 16 * group..16 * group + 16 {
                    let exponent = base + (next() % (spread + 1)) as i32;
                    let fraction = 1.0 + (next() % 128) as f32 / 128.0;
                    let sign = if next() % 2 == 0 { 1.0 } else { -1.0 };
                    values[row * columns + column] = sign * fraction * 2.0f32.powi(exponent);
                }
            }
        }
        for row in 0..16 {
            values[row * columns] =
                [2.0f32.powi(20), 2.0f32.powi(12), 1.5 * 2.0f32.powi(-4)].get(row).copied().unwrap_or(0.0);
        }
        Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, columns]), &values)
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap()
    }

    #[test]
    fn test_nvfp4_quantizer() {
        let matrix = ArrayType::new_static(DataType::F32, [1, 16, 16]);
        let scale = ArrayType::scalar(DataType::F32);
        let types = vec![matrix.clone(), scale.clone()];
        let values = (0..256).map(|i| if i % 17 == 0 { 6.0f32 } else { 1.25f32 }).collect::<Vec<_>>();
        let input = Array::from_elements(matrix.clone(), &values).unwrap();
        let global_scale = Array::scalar(1.0f32).unwrap();

        // Each row and column contains one maximum. A square tile stores that same scale only once.
        for (layout, symbol, count) in [
            (Layout::Rows, "ryft_nvfp4_rows", 16),
            (Layout::Columns, "ryft_nvfp4_columns", 16),
            (Layout::Tiles, "ryft_nvfp4_tiles", 1),
        ] {
            let pack = Pack::new(types.clone(), layout, Nvfp4Recipe::Portable).unwrap().unwrap();
            assert_eq!(pack.symbol, symbol);
            let outputs = pack.definition.interpret(vec![input.clone(), global_scale.clone()], 1).unwrap();
            let bytes = outputs[0].elements::<u8>().unwrap();
            assert_eq!(bytes[0], 0x27);
            assert_eq!(bytes[8], 0x72);
            assert_eq!(outputs[1].elements::<u8>().unwrap(), vec![0x38; count]);
        }

        // The second draw starts at the counter returned by the first. Every non-maximum is halfway between
        // two representable values, so its low bit tells which sample the encoder used.
        let mut state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 5892).unwrap();
        let mut types = types;
        types.push(RandomAlgorithm::ThreeFry.state_type());
        for (layout, symbol) in
            [(Layout::Rows, "ryft_nvfp4_rows_stochastic"), (Layout::Columns, "ryft_nvfp4_columns_stochastic")]
        {
            let pack = Pack::new(types.clone(), layout, Nvfp4Recipe::Portable).unwrap().unwrap();
            assert_eq!(pack.symbol, symbol);
            let inputs = vec![input.clone(), global_scale.clone(), state.value().clone()];
            let outputs = pack.definition.interpret(inputs, 1).unwrap();
            let bytes = outputs[0].elements::<u8>().unwrap();
            let (next, noise) = state.random_uniform(&matrix).unwrap();
            state = next;
            for (index, &sample) in noise.elements::<f32>().unwrap().iter().enumerate() {
                let code = (bytes[index / 2] >> (index % 2 * 4)) & 15;
                assert_eq!(code, if index % 17 == 0 { 7 } else { 2 + u8::from(2.5 + sample >= 3.0) });
            }
        }
    }

    #[test]
    fn test_nvfp4_quantizer_with_recipe() {
        let quantizer = Nvfp4Quantizer::new(Vec::new());
        assert_eq!(quantizer.recipe(), Nvfp4Recipe::Portable);
        assert_eq!(quantizer.with_recipe(Nvfp4Recipe::Native).recipe(), Nvfp4Recipe::Native);

        // Only the stochastic packing of both orientations has a native entry point.
        let matrix = ArrayType::new_static(DataType::BF16, [1, 16, 16]);
        let scalar = ArrayType::scalar(DataType::F32);
        let mut types = vec![matrix.clone(), scalar.clone(), scalar.clone()];
        let pack = Pack::new(types.clone(), Layout::Pair, Nvfp4Recipe::Native).unwrap().unwrap();
        assert_eq!(pack.symbol, "ryft_nvfp4_pair");
        types.push(RandomAlgorithm::ThreeFry.state_type());
        let pack = Pack::new(types, Layout::Pair, Nvfp4Recipe::Native).unwrap().unwrap();
        assert_eq!(pack.symbol, "ryft_nvfp4_pair_stochastic_native");
        let types = vec![matrix.clone(), scalar.clone(), RandomAlgorithm::ThreeFry.state_type()];
        assert!(Pack::new(types, Layout::Rows, Nvfp4Recipe::Native).unwrap().is_none());
        let types = vec![matrix.clone(), scalar.clone(), scalar, RandomAlgorithm::Philox.state_type()];
        assert!(Pack::new(types, Layout::Pair, Nvfp4Recipe::Native).unwrap().is_none());

        // Every non-maximum is halfway between two representable magnitudes, so it rounds away from zero
        // when the leading bit of its sample is set. The four elements of a word read bits 23, 0, 31 and 8.
        let values = (0..256)
            .map(|i| match i {
                i if i % 17 == 0 => 6.0f32,
                i if i % 2 == 0 => 1.25f32,
                _ => -1.25f32,
            })
            .collect::<Vec<_>>();
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 16, 16]), &values)
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap();
        let scale = Array::scalar(1.0f32).unwrap();
        let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 5892).unwrap();
        let inputs = vec![input, scale.clone(), scale.clone(), state.value().clone()];
        let outputs = pack.definition.interpret(inputs, 1).unwrap();
        let bytes = outputs[0].elements::<u8>().unwrap();
        let words = ArrayType::new_static(DataType::U32, [1, 16, 4]);
        let (advanced, bits) = state.rng_bit_generator(RandomAlgorithm::ThreeFry, &words).unwrap();
        let bits = bits.elements::<u32>().unwrap();
        for index in 0..256 {
            let up = ((bits[index / 4] >> [23, 0, 31, 8][index % 4]) & 1) as u8;
            let code = (bytes[index / 2] >> (index % 2 * 4)) & 15;
            assert_eq!(code, if index % 17 == 0 { 7 } else { 2 + up + 8 * (index % 2) as u8 });
        }
        assert_eq!(outputs[1].elements::<u8>().unwrap(), vec![0x38; 16]);

        // The transform negates the rows that the set bits of 0xd7e8 mark, so this matrix transforms to 6 in
        // the first row and to 1.25 elsewhere. The transformed matrix is stored transposed and uses the draw
        // that follows the draw of the original matrix from the same seed.
        let values = (0..256)
            .map(|i| {
                let magnitude = if i < 16 { 6.1875f32 } else { 1.1875f32 };
                if (0xd7e8 >> (i / 16)) & 1 == 0 { magnitude } else { -magnitude }
            })
            .collect::<Vec<_>>();
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 16, 16]), &values)
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap();
        let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 5892).unwrap();
        let inputs = vec![input, scale.clone(), scale, state.value().clone()];
        let outputs = pack.definition.interpret(inputs, 1).unwrap();
        let bytes = outputs[2].elements::<u8>().unwrap();
        let words = ArrayType::new_static(DataType::U32, [1, 4, 16]);
        let (_, bits) = advanced.rng_bit_generator(RandomAlgorithm::ThreeFry, &words).unwrap();
        let bits = bits.elements::<u32>().unwrap();
        for index in 0..256 {
            let (column, row) = (index / 16, index % 16);
            let up = ((bits[row / 4 * 16 + column] >> [23, 0, 31, 8][row % 4]) & 1) as u8;
            let code = (bytes[index / 2] >> (index % 2 * 4)) & 15;
            assert_eq!(code, if row == 0 { 7 } else { 2 + up });
        }
        assert_eq!(outputs[3].elements::<u8>().unwrap(), vec![0x38; 16]);
    }

    #[test]
    fn test_nvfp4_quantizer_with_recipe_subnormal_scales() {
        let inputs = subnormal_inputs();
        let types = inputs.iter().map(|input| input.r#type().into_owned()).collect();
        let pack = Pack::new(types, Layout::Pair, Nvfp4Recipe::Native).unwrap().unwrap();
        let outputs = pack.definition.interpret(inputs, 1).unwrap();

        // A block scale of 1/8 gives a divisor of 2^-129. The first two values map to 6 and 2, with codes 7 and 4.
        let bytes = outputs[0].elements::<u8>().unwrap();
        let scales = outputs[1].elements::<u8>().unwrap();
        assert_eq!(&bytes[..8], &[0x47, 0xc8, 4, 0, 0, 0, 0, 0]);
        assert_eq!(scales[0], 0x20);
        assert_eq!(&bytes[128..], &[0; 128]);
        assert_eq!(&scales[16..], &[1; 16]);

        let transposed = outputs[2].elements::<u8>().unwrap();
        let scales = outputs[3].elements::<u8>().unwrap();
        assert_eq!(&transposed[64..80], &[0x47, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&scales[8..10], &[0x20, 1]);
    }

    #[test]
    fn test_nvfp4_quantizer_with_transformer_engine_recipe() {
        // Only complete tiles of `bf16` matrices have entry points.
        let recipe = Nvfp4Recipe::TransformerEngine;
        let matrix = ArrayType::new_static(DataType::BF16, [1, 128, 128]);
        let scalar = ArrayType::scalar(DataType::F32);
        let maxima = Pack::new(vec![matrix.clone()], Layout::TileMaxima, recipe).unwrap().unwrap();
        assert_eq!(maxima.symbol, "ryft_nvfp4_tile_maxima");
        let types = vec![matrix.clone(), scalar.clone(), scalar.clone()];
        let pack = Pack::new(types.clone(), Layout::TiledPair, recipe).unwrap().unwrap();
        assert_eq!(pack.symbol, "ryft_nvfp4_pair_combined");
        let mut stochastic = types;
        stochastic.push(RandomAlgorithm::ThreeFry.state_type());
        let stochastic = Pack::new(stochastic, Layout::TiledPair, recipe).unwrap().unwrap();
        assert_eq!(stochastic.symbol, "ryft_nvfp4_pair_combined_stochastic");
        assert_eq!(stochastic.parameters.len(), 10);
        let partial = ArrayType::new_static(DataType::BF16, [1, 128, 144]);
        assert!(Pack::new(vec![partial.clone()], Layout::TileMaxima, recipe).unwrap().is_none());
        assert!(Pack::new(vec![partial, scalar.clone(), scalar], Layout::TiledPair, recipe).unwrap().is_none());

        // The kernels read the input through tensor maps and write 32 bytes of codes per instruction.
        assert!(matches!(pack.parameters[0], CudaKernelParameterBinding::TensorMap { array: 0, .. }));
        assert_eq!(pack.parameters.len(), 9);
        assert_eq!(pack.alignment, 32);
        assert_eq!(pack.launch.dynamic_shared_memory_bytes(), COMBINED_PAIR_SHARED_MEMORY_BYTES);
        assert_eq!(maxima.parameters.len(), 3);

        // The maximum of 1 is in the last block of the last row. With a block maximum of 0.875, the block scale
        // rounds to 384 and 0.5 scales to 3.4999998, which rounds to 3. Dividing by both scales would give 3.5,
        // which rounds to 4. The first block of row two holds only zeros.
        let mut values = vec![0.0f32; 128 * 128];
        values[..4].copy_from_slice(&[0.875, 0.5, -0.0, -0.5]);
        values[128 * 128 - 1] = 1.0;
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 128, 128]), &values)
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap();
        let partials = maxima.definition.interpret(vec![input.clone()], 1).unwrap();
        assert_eq!(partials[0].elements::<f32>().unwrap(), [1.0]);
        let scale = Array::scalar(1.0f32).unwrap();
        let transformed_scale = Array::scalar(partials[1].elements::<f32>().unwrap()[0]).unwrap();
        let outputs = pack.definition.interpret(vec![input, scale, transformed_scale], 1).unwrap();
        let bytes = outputs[0].elements::<u8>().unwrap();
        let scales = outputs[1].elements::<u8>().unwrap();
        assert_eq!(&bytes[..2], &[0x57, 0xd8]);
        assert_eq!(bytes[128 * 64 - 1], 0x70);
        assert_eq!(&bytes[64..72], &[0; 8]);
        assert_eq!(scales[0], 0x7c);
        assert_eq!(scales[16], 0);

        // The scale of the last block of row 127 is at the end of its tile of 128 rows and four blocks.
        assert_eq!(scales[1023], 0x7e);
    }

    #[test]
    fn test_philox() {
        // The known-answer vectors of the Philox-4x32 generator with ten rounds, one per column: the four counter
        // words, then the two key words.
        let input = ArrayType::new_static(DataType::U32, [6, 3]);
        let output = ArrayType::new_static(DataType::U32, [4, 3]);
        let parameters = vec![
            KernelParameter::whole_array(input.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
        ];
        let operation = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            let words: ProjectedValue<ArrayType, KernelTracer> =
                ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let row = |index: usize| words.slice(&[index, 0], &[index + 1, 3], &[1, 1]);
            let counter = [row(0)?, row(1)?, row(2)?, row(3)?];
            let outputs = philox(counter, [row(4)?, row(5)?])?;
            references[1].write(&ProjectedValue::concatenate(&outputs, 0)?.into_value())
        })
        .unwrap();
        #[rustfmt::skip]
        let words = [
            0, u32::MAX, 0x243f_6a88,
            0, u32::MAX, 0x85a3_08d3,
            0, u32::MAX, 0x1319_8a2e,
            0, u32::MAX, 0x0370_7344,
            0, u32::MAX, 0xa409_3822,
            0, u32::MAX, 0x299f_31d0,
        ];
        let outputs = definition.interpret(vec![Array::from_elements(input, &words).unwrap()], 1).unwrap();
        #[rustfmt::skip]
        let expected = [
            0x6627_e8d5, 0x408f_276d, 0xd16c_fe09,
            0xe169_c58d, 0x41c8_3b0e, 0x94fd_cceb,
            0xbc57_ac4c, 0xa20b_c7c6, 0x5001_e420,
            0x9b00_dbd8, 0x6d54_51fd, 0x2412_6ea1,
        ];
        assert_eq!(outputs[0].elements::<u32>().unwrap(), expected);
    }

    #[test]
    fn test_nvfp4_quantizer_orientations() {
        // The two halves of each row have different maxima. A single nonzero row contributes one
        // quarter of its value to every transformed row, with the signs of the Hadamard matrix.
        let matrix = ArrayType::new_static(DataType::F32, [1, 16, 32]);
        let mut values = vec![0.0f32; 16 * 32];
        values[32..48].fill(6.0);
        values[48..64].fill(3.0);
        let input = Array::from_elements(matrix.clone(), &values).unwrap();
        let scalar = ArrayType::scalar(DataType::F32);
        let scale = Array::scalar(1.0f32).unwrap();
        let types = vec![matrix, scalar.clone()];
        let pack = Pack::new(types, Layout::TransposedTiles, Nvfp4Recipe::Portable).unwrap().unwrap();
        let tiled = pack.definition.interpret(vec![input.clone(), scale.clone()], 1).unwrap();
        assert_eq!(tiled[1].elements::<u8>().unwrap(), [0x38, 0x30]);
        assert_eq!(tiled[2].elements::<u8>().unwrap(), [0x70, 0, 0, 0, 0, 0, 0, 0].repeat(32));

        // The last block has only 32 valid columns. Padding contributes nothing to either maximum.
        let input = input.convert_element_type(DataType::BF16).unwrap();
        let matrix = input.r#type().into_owned();
        let maxima = Pack::new(vec![matrix.clone()], Layout::Maxima, Nvfp4Recipe::Portable).unwrap().unwrap();
        let partials = maxima.definition.interpret(vec![input.clone()], 1).unwrap();
        assert_eq!(partials[0].elements::<f32>().unwrap(), [6.0]);
        assert_eq!(partials[1].elements::<f32>().unwrap(), [1.5]);

        let mut types = vec![matrix, scalar.clone(), scalar];
        let pack = Pack::new(types.clone(), Layout::Pair, Nvfp4Recipe::Portable).unwrap().unwrap();
        let outputs = pack.definition.interpret(vec![input, scale.clone(), scale.clone()], 1).unwrap();
        let bytes = outputs[0].elements::<u8>().unwrap();
        assert_eq!(&bytes[16..32], &[0x77; 16]);
        assert_eq!(outputs[2].elements::<u8>().unwrap(), vec![0xf7; 32 * 8]);
        let scales = outputs[3].elements::<u8>().unwrap();
        assert_eq!(&scales[..16], &[0x28; 16]);
        assert_eq!(&scales[16..], &[0x20; 16]);

        // At [1, 0] the first draw rounds 4.25 up to 6. The second rounds the transformed and scaled
        // value -2.5 down to -3. Reusing the first draw would round it up to -2 instead.
        values[0] = 1.75;
        values[32] = 4.25;
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 16, 32]), &values)
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap();
        let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 16).unwrap();
        types.push(RandomAlgorithm::ThreeFry.state_type());
        let pack = Pack::new(types, Layout::Pair, Nvfp4Recipe::Portable).unwrap().unwrap();
        let inputs = vec![input, scale.clone(), scale, state.value().clone()];
        let outputs = pack.definition.interpret(inputs, 1).unwrap();
        assert_eq!(outputs[0].elements::<u8>().unwrap()[16] & 15, 7);
        assert_eq!(outputs[2].elements::<u8>().unwrap()[0] >> 4, 13);
    }

    #[test]
    fn test_nvfp4_quantizer_tiled_scales() {
        // Only the native recipe has entry points that store tiled scales, for matrices of complete tiles.
        let matrix = ArrayType::new_static(DataType::BF16, [1, 128, 256]);
        let scalar = ArrayType::scalar(DataType::F32);
        let types = vec![matrix.clone(), scalar.clone(), scalar.clone()];
        let pair = Pack::new(types.clone(), Layout::Pair, Nvfp4Recipe::Native).unwrap().unwrap();
        let tiled = Pack::new(types.clone(), Layout::TiledPair, Nvfp4Recipe::Native).unwrap().unwrap();
        assert_eq!(tiled.symbol, "ryft_nvfp4_pair_tiled");
        let mut stochastic = types.clone();
        stochastic.push(RandomAlgorithm::ThreeFry.state_type());
        let pack = Pack::new(stochastic.clone(), Layout::TiledPair, Nvfp4Recipe::Native).unwrap().unwrap();
        assert_eq!(pack.symbol, "ryft_nvfp4_pair_stochastic_native_tiled");
        assert!(Pack::new(stochastic, Layout::TiledPair, Nvfp4Recipe::Portable).unwrap().is_none());
        let partial = ArrayType::new_static(DataType::BF16, [1, 128, 192]);
        let types = vec![partial, scalar.clone(), scalar];
        assert!(Pack::new(types, Layout::TiledPair, Nvfp4Recipe::Native).unwrap().is_none());

        // The magnitude depends on the block of rows and of columns, so the scales of both orientations differ
        // between blocks and a misplaced scale changes the comparison.
        let values = (0..128 * 256)
            .map(|index| {
                let (row, column) = (index / 256, index % 256);
                let magnitude = (1 << ((row / 16 + 3 * (column / 16)) % 7)) as f32 / 16.0;
                magnitude * (1.0 + (column % 16) as f32 / 16.0) * if (row + column) % 3 == 0 { -1.0 } else { 1.0 }
            })
            .collect::<Vec<_>>();
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 128, 256]), &values)
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap();
        let scale = Array::scalar(1.0f32).unwrap();
        let inputs = vec![input, scale.clone(), scale];
        let expected = pair.definition.interpret(inputs.clone(), 1).unwrap();
        let actual = tiled.definition.interpret(inputs, 1).unwrap();
        assert_eq!(actual[0].elements::<u8>().unwrap(), expected[0].elements::<u8>().unwrap());
        assert_eq!(actual[2].elements::<u8>().unwrap(), expected[2].elements::<u8>().unwrap());

        // A product reads the scale of a row and a block of 16 elements at this offset.
        for (index, rows, blocks) in [(1, 128, 16), (3, 256, 8)] {
            let scales = expected[index].elements::<u8>().unwrap();
            let mut stored = vec![0u8; tiled_scale_count(rows, 16 * blocks)];
            for (position, &scale) in scales.iter().enumerate() {
                let (row, block) = (position / blocks, position % blocks);
                let tile = (row / 128) * (blocks / 4) + block / 4;
                stored[tile * 512 + (row % 32) * 16 + (row % 128) / 32 * 4 + block % 4] = scale;
            }
            assert_eq!(actual[index].elements::<u8>().unwrap(), stored);
        }
    }

    #[test]
    fn test_nvfp4_quantizer_with_transformer_engine_recipe_errors() -> Result<(), XlaError> {
        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let mesh = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Manual)?])?;
        let partitioned = Sharding::new(
            mesh,
            vec![ShardingDimension::Replicated, ShardingDimension::Replicated, ShardingDimension::sharded(["a"])],
        )?;
        let matrix = ArrayType::new_static(DataType::BF16, [1, 128, 256]);
        let types = [
            matrix.clone(),
            ArrayType::new_static(DataType::BF16, [1, 128, 144]),
            matrix.with_sharding(partitioned)?,
            ArrayType::scalar(DataType::F32),
            RandomAlgorithm::ThreeFry.state_type(),
            RandomAlgorithm::Philox.state_type(),
        ];
        StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let function = composite(move |arguments: Vec<Tracer>| {
                    let [matrix, partial, partitioned, scale, state, philox]: [Tracer; 6] =
                        arguments.try_into().unwrap();
                    // Staging only requires a PTX image that is not empty.
                    let ptx = b"// PTX".to_vec();
                    let quantizer = Nvfp4Quantizer::new(ptx).with_recipe(Nvfp4Recipe::TransformerEngine);
                    let format = BlockScaleFormat::nvfp4();
                    let (state, philox) = (RandomState::new(state), RandomState::new(philox));
                    let [original, _] = quantizer.quantize_with_hadamard(&matrix, format, None)?.unwrap();

                    // With a `ThreeFry` state the recipe rounds stochastically. It returns an error for every request
                    // that it cannot serve instead of using another recipe: another random state, a width that is not
                    // a multiple of 128, a partitioned matrix and another block format.
                    assert!(quantizer.quantize_with_hadamard(&matrix, format, Some(&state))?.is_some());
                    for (input, format, state) in [
                        (&matrix, format, Some(&philox)),
                        (&partial, format, None),
                        (&partitioned, format, None),
                        (&matrix, BlockScaleFormat::mxfp4(), None),
                    ] {
                        assert_eq!(
                            quantizer.quantize_with_hadamard(input, format, state).map(|_| ()),
                            Err(TypeError::invalid(
                                "`Nvfp4Recipe::TransformerEngine` requires `nvfp4` blocks, a replicated `bf16` matrix \
                                 whose rows and columns are multiples of 128, and a `ThreeFry` state if any",
                            )
                            .into()),
                        );
                    }

                    // A matrix packed without its transform is not rounded stochastically.
                    assert_eq!(
                        quantizer
                            .quantize(&matrix, format, &[2], Some(BlockGlobalScale::Provided(&scale)), Some(&state))
                            .map(|_| ()),
                        Err(TypeError::invalid(
                            "`Nvfp4Recipe::TransformerEngine` rounds stochastically only together with the Hadamard \
                             transform",
                        )
                        .into()),
                    );
                    Ok(vec![original.elements])
                });
                let outputs = function.call(arguments.project_parameters::<ArrayType>()?)?;
                Ok(outputs.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types.into_iter().map(Type::from).collect(),
            CompilationOptions::new(session.mesh([])?),
        )?;
        Ok(())
    }

    #[test]
    fn test_nvfp4_quantizer_with_transformer_engine_recipe_weights() -> Result<(), XlaError> {
        let quantizer = Nvfp4Quantizer::new(Vec::new());
        assert_eq!(quantizer.rhs_precision(BlockScaleFormat::nvfp4()), None);
        let quantizer = quantizer.with_recipe(Nvfp4Recipe::TransformerEngine);
        assert_eq!(quantizer.rhs_precision(BlockScaleFormat::nvfp4()), Some(DataType::BF16));
        assert_eq!(quantizer.rhs_precision(BlockScaleFormat::mxfp4()), None);

        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let mesh = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Manual)?])?;
        let partitioned = Sharding::new(
            mesh,
            vec![ShardingDimension::Replicated, ShardingDimension::Replicated, ShardingDimension::sharded(["a"])],
        )?;
        let weights = ArrayType::new_static(DataType::F32, [1, 128, 256]);
        let types = [
            weights.clone(),
            ArrayType::new_static(DataType::BF16, [1, 128, 256]),
            ArrayType::new_static(DataType::F32, [1, 128, 136]),
            weights.with_sharding(partitioned)?,
            ArrayType::new_static(DataType::F16, [1, 128, 256]),
            ArrayType::scalar(DataType::F32),
            RandomAlgorithm::ThreeFry.state_type(),
        ];
        StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let function = composite(move |arguments: Vec<Tracer>| {
                    let [weights, matrix, partial, partitioned, half, scale, state]: [Tracer; 7] =
                        arguments.try_into().unwrap();
                    // Staging only requires a PTX image that is not empty.
                    let ptx = b"// PTX".to_vec();
                    let quantizer = Nvfp4Quantizer::new(ptx).with_recipe(Nvfp4Recipe::TransformerEngine);
                    let format = BlockScaleFormat::nvfp4();
                    let current = || BlockGlobalScale::Current { scale: &scale, maximum: &scale };

                    // `f32` and `bf16` weights pack with either kind of global scale.
                    let (elements, _, transposed) =
                        quantizer.quantize_with_transpose(&weights, format, current())?.unwrap();
                    assert_eq!(transposed.r#type().static_dimensions(), Some(vec![1, 256, 128]));
                    let (_, scales) = quantizer
                        .quantize(&matrix, format, &[1, 2], Some(BlockGlobalScale::Provided(&scale)), None)?
                        .unwrap();
                    assert_eq!(scales.r#type().static_dimensions(), Some(vec![1, 8, 16]));

                    // Every other request of square tiles returns an error instead of using another recipe.
                    let error = Err(TypeError::invalid(
                        "`Nvfp4Recipe::TransformerEngine` packs square tiles only of `nvfp4` blocks of a replicated \
                         `bf16` or `f32` matrix whose rows and columns are multiples of 16, with an `f32` global scale",
                    )
                    .into());
                    for (input, format) in [
                        (&partial, format),
                        (&partitioned, format),
                        (&half, format),
                        (&weights, BlockScaleFormat::mxfp4()),
                    ] {
                        assert_eq!(quantizer.quantize_with_transpose(input, format, current()).map(|_| ()), error);
                    }
                    assert_eq!(quantizer.quantize(&weights, format, &[1, 2], None, None).map(|_| ()), error);
                    assert_eq!(
                        quantizer
                            .quantize(&weights, format, &[1, 2], Some(current()), Some(&RandomState::new(state)))
                            .map(|_| ()),
                        Err(TypeError::invalid(
                            "`Nvfp4Recipe::TransformerEngine` rounds stochastically only together with the Hadamard \
                             transform",
                        )
                        .into()),
                    );
                    Ok(vec![elements])
                });
                let outputs = function.call(arguments.project_parameters::<ArrayType>()?)?;
                Ok(outputs.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types.into_iter().map(Type::from).collect(),
            CompilationOptions::new(session.mesh([])?),
        )?;
        Ok(())
    }

    #[test]
    fn test_nvfp4_quantizer_fallback() {
        let matrix = ArrayType::new_static(DataType::F32, [1, 16, 32]);
        let scale = ArrayType::scalar(DataType::F32);
        let partial = ArrayType::new_static(DataType::F32, [1, 15, 32]);
        assert!(Pack::new(vec![partial, scale.clone()], Layout::Rows, Nvfp4Recipe::Portable).unwrap().is_none());
        let philox = vec![matrix.clone(), scale.clone(), RandomAlgorithm::Philox.state_type()];
        assert!(Pack::new(philox, Layout::Rows, Nvfp4Recipe::Portable).unwrap().is_none());

        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let partition = Sharding::along(mesh, "x", Some(1), 3).unwrap();
        let partitioned = matrix.clone().with_sharding(partition).unwrap();
        assert!(Pack::new(vec![partitioned, scale.clone()], Layout::Rows, Nvfp4Recipe::Portable).unwrap().is_none());

        // A varying key must not make invariant scales vary along the manual axis.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["a"]).unwrap();
        let state = RandomAlgorithm::ThreeFry.state_type().with_sharding(sharding).unwrap();
        assert!(
            Pack::new(vec![matrix.clone(), scale.clone(), state.clone()], Layout::Columns, Nvfp4Recipe::Portable)
                .unwrap()
                .is_none()
        );
        let sharding = Sharding::replicated(mesh, 3).with_varying_manual_axes(["a"]).unwrap();
        let types = vec![matrix.with_sharding(sharding).unwrap(), scale, state];
        assert!(Pack::new(types, Layout::Columns, Nvfp4Recipe::Portable).unwrap().is_some());
    }

    #[test]
    fn test_nvfp4_quantizer_scaled_dot() -> Result<(), XlaError> {
        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let types = [
            ArrayType::new_static(DataType::F4E2M1FN, [1, 128, 64]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 128, 4]),
            ArrayType::scalar(DataType::F32),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 128, 128]),
            ArrayType::new_static(DataType::F8E8M0FNU, [1, 128, 4]),
        ];
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let arguments = arguments.project_parameters::<ArrayType>()?;
                let function = composite(|arguments: Vec<Tracer>| {
                    let [elements, scales, scale, bytes, byte_scales]: [Tracer; 5] = arguments.try_into().unwrap();
                    let nvfp4 = BlockQuantizedValue::new(elements, scales).with_global_scale(scale);
                    let mxfp8 = BlockQuantizedValue::new(bytes, byte_scales);
                    let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
                    let product = |recipe, value: &BlockQuantizedValue<Tracer>| {
                        let quantizer = Nvfp4Quantizer::new(Vec::new()).with_recipe(recipe);
                        quantizer.scaled_dot(value, value, &dimensions, DataType::F32, DataType::F32)
                    };

                    // Only the native recipe contracts with cuBLASLt, which could also contract the MXFP8 inputs that
                    // the quantizer does not pack.
                    assert!(product(Nvfp4Recipe::Portable, &nvfp4)?.is_none());
                    assert!(product(Nvfp4Recipe::Native, &mxfp8)?.is_none());
                    Ok(vec![product(Nvfp4Recipe::Native, &nvfp4)?.unwrap()])
                });
                Ok(function.call(arguments)?.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types.into_iter().map(Type::from).collect(),
            CompilationOptions::new(session.mesh([])?),
        )?;
        assert_eq!(staged.output_types(), [Type::from(ArrayType::new_static(DataType::F32, [1, 128, 128]))]);
        Ok(())
    }

    #[test]
    fn test_pack_custom_call() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let matrix = ArrayType::new_static(DataType::F32, [1, 16, 32]);
        let scale = ArrayType::scalar(DataType::F32);
        let replicated = Sharding::replicated(mesh.clone(), 3);
        let bytes = ArrayType::new_static(DataType::U8, [1, 16, 16]);
        let scales = ArrayType::new_static(DataType::U8, [1, 16, 2]);

        // The local kernel has no mesh. Its custom call must retain an explicitly replicated placement even when
        // there are no varying axes for ordinary custom call inference to propagate.
        let types = vec![matrix.clone().with_sharding(replicated.clone()).unwrap(), scale.clone()];
        let pack = Pack::new(types.clone(), Layout::Rows, Nvfp4Recipe::Portable).unwrap().unwrap();
        assert!(
            pack.definition
                .operation()
                .parameters()
                .iter()
                .all(|parameter| parameter.r#type().sharding().is_none())
        );
        let call = pack.custom_call(b".target sm_100a").unwrap();
        assert_eq!(
            call.infer_output_types(&types, &[]),
            Ok(vec![
                bytes.clone().with_sharding(replicated.clone()).unwrap(),
                scales.clone().with_sharding(replicated.clone()).unwrap(),
            ]),
        );

        // A key varying on the scale's axis can change codes without adding any variation to the scales.
        let matrix = matrix.with_sharding(replicated.clone().with_varying_manual_axes(["x"]).unwrap()).unwrap();
        let scale = scale
            .with_sharding(Sharding::replicated(mesh.clone(), 0).with_varying_manual_axes(["y"]).unwrap())
            .unwrap();
        let key = RandomAlgorithm::ThreeFry
            .state_type()
            .with_sharding(Sharding::replicated(mesh, 1).with_varying_manual_axes(["y"]).unwrap())
            .unwrap();
        let types = vec![matrix, scale, key];
        let pack = Pack::new(types.clone(), Layout::Rows, Nvfp4Recipe::Portable).unwrap().unwrap();
        let call = pack.custom_call(b".target sm_100a").unwrap();
        let varying = replicated.with_varying_manual_axes(["x", "y"]).unwrap();
        assert_eq!(
            call.infer_output_types(&types, &[]),
            Ok(vec![bytes.with_sharding(varying.clone()).unwrap(), scales.with_sharding(varying).unwrap()]),
        );
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_pack_launch() -> Result<(), XlaError> {
        let Some((session, ptx)) = packing_session(Nvfp4Quantizer::SOURCE)? else { return Ok(()) };
        let check = |inputs: Vec<Array>, layout, recipe| {
            let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            let pack = Pack::new(types, layout, recipe).unwrap().unwrap();
            check_pack_launch(&session, &pack.definition, pack.custom_call(&ptx).unwrap(), inputs)
        };

        // The compact layouts leave only two lanes of each row group active in the last tile.
        // The tiled layout stages the rows in shared memory and reads them back by column.
        for (layout, rows, columns, recipe) in [
            (Layout::Pair, 16, 16, Nvfp4Recipe::Portable),
            (Layout::Pair, 16, 144, Nvfp4Recipe::Portable),
            (Layout::TiledPair, 128, 256, Nvfp4Recipe::Native),
        ] {
            let mut values = (0..rows * columns).map(|index| (index % 97) as f32 / 8.0 - 6.0).collect::<Vec<_>>();

            // One small normal value makes its warp use ordinary division. Other warps correct the product
            // with the reciprocal of the same non-power-of-two scale.
            if columns == 144 {
                values[0] = 2.0f32.powi(-110);
            }

            let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, columns]), &values)
                .unwrap()
                .convert_element_type(DataType::BF16)
                .unwrap();
            let scale = Array::scalar(if columns == 144 { 0.7f32 } else { 1.0f32 }).unwrap();
            let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 5892).unwrap();
            let mut inputs = vec![input, scale.clone(), scale];
            check(inputs.clone(), layout, recipe)?;
            inputs.push(state.value().clone());
            check(inputs, layout, recipe)?;
        }
        check(subnormal_inputs(), Layout::Pair, Nvfp4Recipe::Native)
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_pack_launch_with_transformer_engine_recipe() -> Result<(), XlaError> {
        let Some((session, ptx)) = packing_session(Nvfp4Quantizer::SOURCE)? else { return Ok(()) };
        let recipe = Nvfp4Recipe::TransformerEngine;

        // The second shape leaves one tile of 128 rows for the last block of each strip. The last uses the width of
        // the up projection of the benchmark. Interpreting the definition at the width of the down projection takes
        // minutes, so the comparison with the library covers that width. The spread inputs have inexact sums.
        let inputs = [(128, 128), (1152, 256), (128, 5376)].map(|(rows, columns)| combined_input(rows, columns));
        let spread = [(128, 128), (1152, 256)].map(|(rows, columns)| spread_input(rows, columns));
        for input in inputs.into_iter().chain(spread) {
            let matrix = input.r#type().into_owned();
            let maxima = Pack::new(vec![matrix.clone()], Layout::TileMaxima, recipe).unwrap().unwrap();
            check_pack_launch(&session, &maxima.definition, maxima.custom_call(&ptx).unwrap(), vec![input.clone()])?;

            let maximum = |partials: &Array| {
                let maximum = partials.elements::<f32>().unwrap().into_iter().fold(0.0f32, f32::max);
                Array::scalar(maximum).unwrap()
            };
            let partials = maxima.definition.interpret(vec![input.clone()], 1).unwrap();
            let inputs = vec![input, maximum(&partials[0]), maximum(&partials[1])];
            let scalar = ArrayType::scalar(DataType::F32);
            let mut types = vec![matrix, scalar.clone(), scalar];
            let pack = Pack::new(types.clone(), Layout::TiledPair, recipe).unwrap().unwrap();
            check_pack_launch(&session, &pack.definition, pack.custom_call(&ptx).unwrap(), inputs.clone())?;

            // An offset that is not a multiple of four, and one whose counters carry into the high half.
            types.push(RandomAlgorithm::ThreeFry.state_type());
            let pack = Pack::new(types, Layout::TiledPair, recipe).unwrap().unwrap();
            for words in [[0x0123_4567_89ab_cdefu64, 7], [0xfedc_ba98_7654_3210, u64::MAX - 5]] {
                let mut inputs = inputs.clone();
                inputs.push(Array::from_elements(RandomAlgorithm::ThreeFry.state_type(), &words).unwrap());
                check_pack_launch(&session, &pack.definition, pack.custom_call(&ptx).unwrap(), inputs)?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_pack_launch_with_transformer_engine_recipe_tiles() -> Result<(), XlaError> {
        let Some((session, ptx)) = packing_session(Nvfp4Quantizer::SOURCE)? else { return Ok(()) };
        let recipe = Nvfp4Recipe::TransformerEngine;

        // Each input is packed with its own maximum and with a maximum 100 times smaller, which saturates the scales of
        // the largest tiles. The zero matrix has a zero maximum.
        let shapes = [(128, 128), (1152, 256), (256, 5376)];
        let mut inputs = shapes.map(|(rows, columns)| combined_input(rows, columns)).to_vec();
        inputs.extend(shapes.map(|(rows, columns)| spread_input(rows, columns)));
        inputs.push(Array::from_elements(ArrayType::new_static(DataType::F32, [1, 128, 256]), &[0.0f32; 128 * 256])?);
        for input in inputs {
            let input = input.convert_element_type(DataType::F32)?;
            let maximum = input.elements::<f32>()?.into_iter().fold(0.0f32, |maximum, value| maximum.max(value.abs()));
            for maximum in [maximum, maximum / 100.0] {
                let inputs = vec![input.clone(), Array::scalar(maximum)?];
                let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
                for layout in [Layout::Tiles, Layout::TransposedTiles] {
                    let pack = Pack::new(types.clone(), layout, recipe).unwrap().unwrap();
                    check_pack_launch(&session, &pack.definition, pack.custom_call(&ptx).unwrap(), inputs.clone())?;
                }
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda-13", feature = "transformer-engine"))]
    #[test]
    fn test_nvfp4_weights_with_transformer_engine_library() -> Result<(), XlaError> {
        /// Returns the bytes of the square tiles of `weights` with the transpose and `Current` scales, followed by
        /// those without the transpose and with the scale `provided`.
        fn pack(
            quantizer: &impl BlockQuantizer<Tracer>,
            weights: &Tracer,
            maximum: &Tracer,
            scale: &Tracer,
            provided: &Tracer,
        ) -> Result<Vec<Tracer>, ProgramError> {
            let format = BlockScaleFormat::nvfp4();
            let bytes = |value: &Tracer| {
                let shape = value.r#type().static_dimensions().unwrap();
                value.reshape([1, shape[1], shape[2] / 2, 2])?.bitcast_element_type(DataType::U8)
            };
            let current = BlockGlobalScale::Current { scale, maximum };
            let (elements, scales, transposed) = quantizer.quantize_with_transpose(weights, format, current)?.unwrap();
            let mut outputs = vec![bytes(&elements)?, scales.bitcast_element_type(DataType::U8)?, bytes(&transposed)?];
            let provided = Some(BlockGlobalScale::Provided(provided));
            let (elements, scales) = quantizer.quantize(weights, format, &[1, 2], provided, None)?.unwrap();
            outputs.extend([bytes(&elements)?, scales.bitcast_element_type(DataType::U8)?]);
            Ok(outputs)
        }

        let Ok(library) = env::var("RYFT_TEST_TRANSFORMER_ENGINE_LIBRARY") else { return Ok(()) };
        let Some((_, ptx)) = packing_session(Nvfp4Quantizer::SOURCE)? else { return Ok(()) };
        let Some((_, client)) = cuda_client()? else { return Ok(()) };

        // SAFETY: The environment names a trusted library, and this test submits only its own programs.
        let extensions = unsafe {
            RuntimeExtensions::new()
                .with_provider(transformer_engine_runtime_provider(&library))?
                .with_provider(runtime_provider())?
        };
        let session = Session::builder().client(client).runtime_extensions(extensions).build()?;

        // Pseudorandom `f32` weights at the weight shapes of the benchmark and two smaller ones, and at the smaller
        // shapes also `bf16` values whose exponents spread over up to 40 binades. Both quantizers pack each matrix in
        // square tiles with and without the transpose, with its measured maximum and with a provided scale that
        // saturates some tiles.
        for (rows, columns) in [(128, 128), (1152, 384), (5376, 21504), (21504, 5376)] {
            let mut state = 0x2545_f491u32;
            let values = (0..rows * columns)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    ((state % 20_001) as f32 / 1000.0 - 10.0) * 0.003
                })
                .collect::<Vec<_>>();
            let uniform = Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, columns]), &values)?;
            let spread = (rows * columns <= 1152 * 384).then(|| spread_input(rows, columns));
            for input in [Some(uniform), spread].into_iter().flatten() {
                let matrix = input.r#type().into_owned();
                let maximum = input
                    .convert_element_type(DataType::BF16)?
                    .convert_element_type(DataType::F32)?
                    .elements::<f32>()?
                    .into_iter()
                    .fold(0.0f32, |maximum, value| maximum.max(value.abs()));
                let scalar = ArrayType::scalar(DataType::F32);
                let ptx = ptx.clone();
                let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
                    move |_, _, arguments| {
                        let arguments = arguments.project_parameters::<ArrayType>()?;
                        let ptx = ptx.clone();
                        let function = composite(move |arguments: Vec<Tracer>| {
                            let [weights, maximum, scale, provided]: [Tracer; 4] = arguments.try_into().unwrap();
                            let ours = Nvfp4Quantizer::new(ptx.clone()).with_recipe(Nvfp4Recipe::TransformerEngine);
                            let mut outputs = pack(&ours, &weights, &maximum, &scale, &provided)?;
                            outputs.extend(pack(
                                &TransformerEngineQuantizer::new(),
                                &weights,
                                &maximum,
                                &scale,
                                &provided,
                            )?);
                            Ok(outputs)
                        });
                        Ok(function.call(arguments)?.into_iter().map(|output| output.into_value()).collect())
                    },
                    vec![],
                    [matrix.clone(), scalar.clone(), scalar.clone(), scalar.clone()].map(Type::from).to_vec(),
                    CompilationOptions::new(session.mesh([])?),
                )
                .unwrap();
                let executable = staged.lower(&session)?.compile(&session)?.into_executable();
                let arguments = [
                    input.clone(),
                    Array::scalar(maximum)?,
                    Array::scalar(maximum / 2688.0)?,
                    Array::scalar(maximum / 2688.0 * 0.37)?,
                ]
                .into_iter()
                .map(|argument| {
                    let ty = argument.r#type().into_owned();
                    Ok(XlaValue::Array(XlaArray::from_host_buffer(&session, ty, None, None, argument.storage_bytes())?))
                })
                .collect::<Result<Vec<_>, XlaError>>()?;
                let outputs = executable
                    .execute(&session, arguments)?
                    .iter()
                    .map(|output| output.as_array().unwrap().copy_to_host())
                    .collect::<Result<Vec<_>, _>>()?;
                assert_eq!(outputs[..5], outputs[5..]);
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda-13", feature = "transformer-engine"))]
    #[test]
    fn test_pack_launch_with_transformer_engine_library() -> Result<(), XlaError> {
        let Ok(library) = env::var("RYFT_TEST_TRANSFORMER_ENGINE_LIBRARY") else { return Ok(()) };
        let Some((_, ptx)) = packing_session(Nvfp4Quantizer::SOURCE)? else { return Ok(()) };
        let Some((_, client)) = cuda_client()? else { return Ok(()) };

        // SAFETY: The environment names a trusted library, and this test submits only its own programs.
        let extensions = unsafe {
            RuntimeExtensions::new()
                .with_provider(transformer_engine_runtime_provider(&library))?
                .with_provider(runtime_provider())?
        };
        let session = Session::builder().client(client).runtime_extensions(extensions).build()?;

        // Pseudorandom values whose transformed sums are not all exact and values whose exponents spread over up to 40
        // binades, at the widths of the benchmark, rounded to the nearest codes and stochastically with two states.
        // The second state's counters carry into the high half.
        let state_type = RandomAlgorithm::ThreeFry.state_type();
        for (rows, columns) in [(1152, 5376), (1152, 21504)] {
            let mut state = 0x2545_f491u32;
            let values = (0..rows * columns)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state % 20_001) as f32 / 1000.0 - 10.0
                })
                .collect::<Vec<_>>();
            let uniform = Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, columns]), &values)?
                .convert_element_type(DataType::BF16)?;
            let matrix = uniform.r#type().into_owned();
            let ptx = ptx.clone();
            let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
                move |_, _, arguments| {
                    let arguments = arguments.project_parameters::<ArrayType>()?;
                    let ptx = ptx.clone();
                    let function = composite(move |arguments: Vec<Tracer>| {
                        let format = BlockScaleFormat::nvfp4();
                        let ours = Nvfp4Quantizer::new(ptx.clone()).with_recipe(Nvfp4Recipe::TransformerEngine);
                        let library = TransformerEngineQuantizer::new();
                        let state = RandomState::new(arguments[1].clone());
                        let mut outputs = Vec::new();
                        for values in [
                            ours.quantize_with_hadamard(&arguments[0], format, None)?.unwrap(),
                            library.quantize_with_hadamard(&arguments[0], format, None)?.unwrap(),
                            ours.quantize_with_hadamard(&arguments[0], format, Some(&state))?.unwrap(),
                            library.quantize_with_hadamard(&arguments[0], format, Some(&state))?.unwrap(),
                        ] {
                            for value in values {
                                let shape = value.elements.r#type().static_dimensions().unwrap();
                                let elements = value.elements.reshape([1, shape[1], shape[2] / 2, 2])?;
                                outputs.push(elements.bitcast_element_type(DataType::U8)?);
                                outputs.push(value.scales.bitcast_element_type(DataType::U8)?);
                                outputs.push(value.global_scale.unwrap());
                            }
                        }
                        Ok(outputs)
                    });
                    Ok(function.call(arguments)?.into_iter().map(|output| output.into_value()).collect())
                },
                vec![],
                vec![Type::from(matrix.clone()), Type::from(state_type.clone())],
                CompilationOptions::new(session.mesh([])?),
            )
            .unwrap();
            let executable = staged.lower(&session)?.compile(&session)?.into_executable();
            let spread = spread_input(rows, columns);
            for input in [&uniform, &spread] {
                for words in [[0x0123_4567_89ab_cdefu64, 7], [0xfedc_ba98_7654_3210, u64::MAX - 5]] {
                    let state = Array::from_elements(state_type.clone(), &words)?;
                    let argument =
                        XlaArray::from_host_buffer(&session, matrix.clone(), None, None, input.storage_bytes())?;
                    let state =
                        XlaArray::from_host_buffer(&session, state_type.clone(), None, None, state.storage_bytes())?;
                    let outputs = executable
                        .execute(&session, vec![XlaValue::Array(argument), XlaValue::Array(state)])?
                        .iter()
                        .map(|output| output.as_array().unwrap().copy_to_host())
                        .collect::<Result<Vec<_>, _>>()?;
                    assert_eq!(outputs[..6], outputs[6..12]);
                    assert_eq!(outputs[12..18], outputs[18..]);
                }
            }
        }
        Ok(())
    }
}
