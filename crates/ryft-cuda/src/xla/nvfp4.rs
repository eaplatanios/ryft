//! Fused NVFP4 block quantization for XLA on Blackwell GPUs.

use ryft_core::{
    Abs, Add, And, ArrayType, BlockGlobalScale, BlockQuantize, BlockQuantizedValue, BlockQuantizer, BlockScaleFormat,
    BlockScaleRule, BlockScaledDotConfiguration, Broadcast, Compare, ComparisonDirection, Concatenate,
    ConvertElementType, CustomCall, CustomCallOperation, DataType, Div, DotDimensionNumbers, Fill, Minimum, Mul, Pad,
    ProgramError, ProjectedValue, RandomAlgorithm, RandomState, Reduce, ReductionKind, ReferenceRead, ReferenceWrite,
    Reshape, Select, Sharding, Transpose, TypeError, Typed, Value, ValueProjection,
};
use ryft_kernels::{Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess, KernelTracer};

use crate::xla::cublaslt::{
    TILE_ROWS, Tracer, is_whole_device_array, scaled_matmul, tile_scales, tiled_scale_count, untile_scales,
};
use crate::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter};
use crate::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterBinding,
};

/// Computes block scales, draws stochastic rounding samples and packs pairs of NVFP4 elements in a single CUDA launch
/// per matrix after determining its global scale. For training with the signed Hadamard transform, the reduction and
/// packing kernels each read the original `BF16` input and compute the transform in registers. They produce both packed
/// orientations without storing a widened matrix. Each matrix uses 16-element row or column blocks, or square weight
/// tiles with nearest rounding. Other formats, shapes, placements and random algorithms use the portable
/// implementation unless the request requires native stochastic rounding. In that case the quantizer returns
/// an error to preserve the selected numerical policy.
///
/// Compile [`Self::SOURCE`] to PTX with `nvcc -std=c++17 --ptx -arch=sm_100a --ftz=false` and provide the resulting
/// image to [`Self::new`]. Use the quantizer with [`BlockScaledDotConfiguration::with_quantizer`] on a session with the
/// [CUDA runtime provider](crate::xla::runtime_provider). The provider's safety contract requires trusted images and
/// excludes graph capture. Use finite inputs and positive finite global scales.
///
/// The quantizer reproduces the portable codes, scales and draws unless [`Self::with_recipe`] selects
/// [`Nvfp4Recipe::Native`].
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

/// Arithmetic that an [`Nvfp4Quantizer`] uses to round stochastically. Both recipes store the same block scales and
/// round activations and weights to the nearest code in the same way. Within a recipe, the same [`RandomState`] replays
/// the same stochastic rounding.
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
}

impl BlockQuantizer<Tracer> for Nvfp4Quantizer {
    fn quantize(
        &self,
        input: &Tracer,
        format: BlockScaleFormat,
        block_axes: &[usize],
        global_scale: Option<BlockGlobalScale<'_, Tracer>>,
        state: Option<&RandomState<Tracer>>,
    ) -> Result<Option<(Tracer, Tracer)>, ProgramError> {
        if self.recipe == Nvfp4Recipe::Native && state.is_some() {
            return Err(TypeError::invalid(
                "`Nvfp4Recipe::Native` rounds stochastically only together with the Hadamard transform",
            )
            .into());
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
        let mut types = vec![ty.clone(), scalar.clone(), scalar];

        if let Some(state) = state {
            types.push(state.value().r#type().into_owned());
        }

        let packs = if format == BlockScaleFormat::nvfp4() {
            // The native recipe contracts with cuBLASLt, which reads the scales of complete tiles as they are.
            let tiled = match self.recipe {
                Nvfp4Recipe::Native => Pack::new(types.clone(), Layout::TiledPair, self.recipe)?,
                Nvfp4Recipe::Portable => None,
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
        if self.recipe != Nvfp4Recipe::Native || lhs.elements.r#type().data_type() != DataType::F4E2M1FN {
            return Ok(None);
        }
        scaled_matmul(lhs, rhs, dimensions, accumulation_type, data_type)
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
    /// product reads them.
    TiledPair,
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

            let axes = match self {
                Self::Rows | Self::Pair | Self::TiledPair => &[2][..],
                Self::Columns => &[1][..],
                Self::Tiles | Self::TransposedTiles => &[1, 2][..],
                Self::Maxima => unreachable!(),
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

    /// Threads per block of 16 rows and up to 128 columns.
    threads: u32,

    /// Whether the launch stores block scales in the order of [`tile_scales`].
    tiled: bool,
}

impl Pack {
    /// Builds the portable program for a supported local matrix and its CUDA launch geometry.
    fn new(mut types: Vec<ArrayType>, layout: Layout, recipe: Nvfp4Recipe) -> Result<Option<Self>, ProgramError> {
        let paired = matches!(layout, Layout::Pair | Layout::TiledPair);
        let state_index = if paired {
            3
        } else if layout == Layout::Maxima {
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
            Layout::Maxima | Layout::Pair | Layout::TiledPair => DataType::BF16,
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
            || (layout == Layout::TiledPair && !(rows.is_multiple_of(TILE_ROWS) && columns.is_multiple_of(TILE_ROWS)))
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
            (Layout::Tiles, false, _) => "ryft_nvfp4_tiles",
            (Layout::TransposedTiles, false, _) => "ryft_nvfp4_tiles_transposed",
            (Layout::Maxima, false, _) => "ryft_nvfp4_maxima",
            (Layout::Pair, false, _) => "ryft_nvfp4_pair",
            (Layout::Pair, true, Nvfp4Recipe::Portable) => "ryft_nvfp4_pair_stochastic",
            (Layout::Pair, true, Nvfp4Recipe::Native) => "ryft_nvfp4_pair_stochastic_native",
            (Layout::TiledPair, false, _) => "ryft_nvfp4_pair_tiled",
            (Layout::TiledPair, true, Nvfp4Recipe::Native) => "ryft_nvfp4_pair_stochastic_native_tiled",
            _ => return Ok(None),
        };

        let definition = layout.definition(&types, rows, columns, stochastic, recipe)?;
        let threads = if paired || layout == Layout::Maxima { 128 } else { 256 };
        let tiled = layout == Layout::TiledPair;
        Ok(Some(Self { definition, sharding, symbol, rows: rows as u32, columns: columns as u32, threads, tiled }))
    }

    /// Binds the implementation to the verified portable buffer order, followed by the row stride.
    fn custom_call(&self, ptx: &[u8]) -> Result<CustomCallOperation, ProgramError> {
        let kernel = self.definition.verify().map_err(ProgramError::custom)?;
        let count = self.definition.operation().parameters().len();
        let mut parameters = (0..count).map(CudaKernelParameterBinding::Array).collect::<Vec<_>>();
        parameters.push(self.columns.into());
        let abi = CudaKernelAbi::new("ryft.nvfp4.pack", 1, parameters.iter().map(|p| p.r#type()).collect::<Vec<_>>())
            .map_err(ProgramError::custom)?;
        let launch =
            CudaKernelLaunchDimensions::from_2d([self.columns.div_ceil(128), self.rows / 16], [self.threads, 1])
                .map_err(ProgramError::custom)?;
        let artifact = CudaKernelArtifact::new(CudaArtifactFormat::Ptx, ptx, self.symbol, "sm_100a", launch, abi)
            .and_then(|artifact| artifact.with_pointer_alignment(16))
            .map_err(ProgramError::custom)?;
        let adapter = CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, parameters)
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
    let bits_type = bits.r#type().into_owned();
    let word = |constant: u32| domain.fill(&bits_type, f64::from(constant));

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

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, LogicalMesh, MeshAxis, MeshAxisType, Operation, ParameterProjection, StagedFunction, composite,
    };
    use ryft_xla::{CompilationOptions, Error as XlaError, Platform, Session, Type};

    #[cfg(feature = "cuda-13")]
    use crate::xla::tests::{check_pack_launch, packing_session};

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
}
