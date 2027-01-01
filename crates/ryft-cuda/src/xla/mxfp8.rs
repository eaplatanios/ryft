//! Fused MXFP8 block quantization for XLA on Blackwell GPUs.

use ryft_core::{
    ArrayType, BlockGlobalScale, BlockQuantize, BlockQuantizedValue, BlockQuantizer, BlockScaleFormat, BlockScaleRule,
    ConvertElementType, CustomCall, CustomCallOperation, DataType, DotDimensionNumbers, ProgramError, RandomState,
    ReferenceRead, ReferenceWrite, Sharding, Transpose, TypeError, Typed, ValueProjection,
};
use ryft_kernels::{Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess};

use crate::xla::cublaslt::{Tracer, is_whole_device_array, scaled_matmul, tile_scales, untile_scales};
use crate::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter};
use crate::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterBinding,
};

/// Quantizes both orientations of an `MXFP8` matrix in one CUDA launch. Each group of 32 consecutive values along
/// a row or column has its own `f8e8m0fnu` scale. Both encodings start from the original values. Transposing the
/// row codes would give the wrong scales for the backward products.
///
/// Use [`BlockScaleFormat::mxfp8`] with [`BlockScaleRule::Standard`] or [`BlockScaleRule::RoundUp`]. For nearest
/// rounding, the quantizer accepts contiguous, unpartitioned `bf16` and `f32` device matrices of shape
/// `[1, rows, columns]` with both dimensions positive multiples of 32. For quantized backward products without
/// a Hadamard transform, [`ryft_core::BlockScaledDot`] can pass `bf16` matrices directly. The kernel widens each
/// value to `f32` as it reads it. Other shapes and stochastic rounding use the portable operations.
///
/// A product that accumulates in `f32`, like each quantized backward product, contracts the packed inputs with
/// cuBLASLt, which writes the result at its final data type. No `f32` result is then stored and converted in a separate
/// pass. This requires a contracted extent that is a multiple of 128 and a result with a multiple of eight columns for
/// `bf16` or four columns for `f32`. A `bf16` product that requests `bf16` accumulation over two complete row-blocked
/// tiles of 128 × 128, like the forward product, also uses cuBLASLt and accumulates in `f32`. The session loads
/// `libcublasLt` when it first executes such a product. Other products use [`ryft_core::ScaledDot`].
///
/// Both encodings keep the input order, and cuBLASLt reads a column-blocked operand in that order. A `bf16` matrix
/// whose dimensions are multiples of 128 is packed in blocks of 128 × 128 that write their scales in the tiled order
/// of cuBLASLt, so a product of these encodings reads the scales without rearranging them.
///
/// Compile [`Self::SOURCE`] to PTX with `nvcc -std=c++17 --ptx -arch=sm_100a --ftz=false` and provide the image to
/// [`Self::new`]. Attach the quantizer with [`ryft_core::BlockScaledDotConfiguration::with_quantizer`] and use a
/// session with the [CUDA runtime provider](crate::xla::runtime_provider). The provider requires trusted images
/// and excludes graph capture.
pub struct Mxfp8Quantizer {
    /// PTX for the entry points in [`Self::SOURCE`].
    ptx: Box<[u8]>,
}

impl Mxfp8Quantizer {
    /// CUDA source for the matrix packing kernel.
    pub const SOURCE: &str = include_str!("mxfp8.cu");

    /// Creates a quantizer from the `sm_100a` PTX image compiled from [`Self::SOURCE`].
    pub fn new(ptx: impl Into<Box<[u8]>>) -> Self {
        Self { ptx: ptx.into() }
    }
}

impl BlockQuantizer<Tracer> for Mxfp8Quantizer {
    fn supports_bf16_input(&self, format: BlockScaleFormat) -> bool {
        Pack::supports_format(format)
    }

    fn quantize(
        &self,
        input: &Tracer,
        format: BlockScaleFormat,
        block_axes: &[usize],
        global_scale: Option<BlockGlobalScale<'_, Tracer>>,
        state: Option<&RandomState<Tracer>>,
    ) -> Result<Option<(Tracer, Tracer)>, ProgramError> {
        if global_scale.is_some() || state.is_some() || !matches!(block_axes, [1] | [2]) {
            return Ok(None);
        }

        let Some(pack) = Pack::new(&input.r#type(), format)? else { return Ok(None) };

        // Both requests stage one pure call. Restoring the logical view and then tiling it for a product cancels
        // exactly when the kernel has already written the scales in the tiled order.
        let outputs = Tracer::custom_call(&pack.custom_call(&self.ptx)?, [input])?;
        let column = block_axes == [1];
        let (index, rows, columns) = if column {
            (2, pack.columns as usize, pack.rows as usize)
        } else {
            (0, pack.rows as usize, pack.columns as usize)
        };
        let elements = outputs[index].bitcast_element_type(format.element_type())?;
        let scales = outputs[index + 1].bitcast_element_type(format.scale_type())?;
        let scales = if pack.tiled { untile_scales(&scales, rows, columns / 32)? } else { scales };
        let scales = if column { scales.transpose([0, 2, 1])? } else { scales };
        Ok(Some((elements, scales)))
    }

    fn scaled_dot(
        &self,
        lhs: &BlockQuantizedValue<Tracer>,
        rhs: &BlockQuantizedValue<Tracer>,
        dimensions: &DotDimensionNumbers,
        accumulation_type: DataType,
        data_type: DataType,
    ) -> Result<Option<Tracer>, ProgramError> {
        // `scaled_matmul` also contracts NVFP4 inputs, which this quantizer does not pack.
        if lhs.elements.r#type().data_type() != DataType::F8E4M3FN {
            return Ok(None);
        }

        // A product may accumulate above the requested precision. The forward product over complete tiles requests
        // `bf16` accumulation, and cuBLASLt accumulates it in `f32` and still writes a `bf16` result.
        let complete = |v: &BlockQuantizedValue<Tracer>| {
            let shape = v.elements.r#type().static_dimensions().unwrap_or_default();
            matches!(shape.as_slice(), [1, rows, columns] if rows.is_multiple_of(128) && columns.is_multiple_of(128))
        };
        let forward = accumulation_type == DataType::BF16
            && data_type == DataType::BF16
            && dimensions.lhs_contracting_dimensions() == [2]
            && dimensions.rhs_contracting_dimensions() == [2]
            && complete(lhs)
            && complete(rhs);
        let accumulation_type = if forward { DataType::F32 } else { accumulation_type };
        scaled_matmul(lhs, rhs, dimensions, accumulation_type, data_type)
    }
}

/// The local kernel consumes one matrix and writes the codes and scales of both orientations as bytes.
struct Pack {
    /// Portable quantization and buffer order for both orientations.
    definition: KernelDefinition,

    /// Placement of the matrix and all four outputs at the call boundary.
    sharding: Option<Sharding>,

    /// Number of rows in the original matrix.
    rows: u32,

    /// Number of columns in the original matrix.
    columns: u32,

    /// Whether to double the scale of a block whose maximum would otherwise clip.
    round_up: bool,

    /// Whether the kernel packs complete tiles of 128 × 128 and writes both arrays of scales in the tiled order of
    /// cuBLASLt.
    tiled: bool,
}

impl Pack {
    /// Returns `None` unless every warp owns a complete 32 × 32 tile and the grid fits the CUDA launch limits.
    fn new(input: &ArrayType, format: BlockScaleFormat) -> Result<Option<Self>, ProgramError> {
        let dimensions = input.static_dimensions().unwrap_or_default();
        let &[1, rows, columns] = dimensions.as_slice() else { return Ok(None) };
        let rule = format.scale_rule();
        if !Self::supports_format(format)
            || !matches!(input.data_type(), DataType::F32 | DataType::BF16)
            || !is_whole_device_array(input)
            || rows == 0
            || columns == 0
            || !rows.is_multiple_of(32)
            || !columns.is_multiple_of(32)
            || rows / 32 > 65535
            || columns > u32::MAX as usize
        {
            return Ok(None);
        }

        let tiled = input.data_type() == DataType::BF16 && rows.is_multiple_of(128) && columns.is_multiple_of(128);
        let local = input.clone().with_sharding(None).map_err(TypeError::from)?;
        let mut parameters =
            vec![KernelParameter::whole_array(local, KernelParameterAccess::ReadOnly).map_err(ProgramError::custom)?];
        for (m, n) in [(rows, columns), (columns, rows)] {
            let elements = ArrayType::new_static(DataType::U8, [1, rows, columns]);
            let scales = if tiled {
                ArrayType::new_static(DataType::U8, [m * (n / 32)])
            } else {
                ArrayType::new_static(DataType::U8, [1, m, n / 32])
            };
            for ty in [elements, scales] {
                parameters.push(
                    KernelParameter::whole_array(ty, KernelParameterAccess::WriteOnly).map_err(ProgramError::custom)?,
                );
            }
        }
        let grid = Grid::new(vec![]).map_err(ProgramError::custom)?;
        let operation = KernelCallOperation::new(grid, parameters).map_err(ProgramError::custom)?;
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let input = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?
                .convert_element_type(DataType::F32)?;
            for (axis, outputs) in [2, 1].into_iter().zip(references[1..].as_chunks::<2>().0) {
                let packed = input.block_quantize_with_options(
                    format.block_size(),
                    format.element_type(),
                    format.scale_type(),
                    rule,
                    &[axis][..],
                    None,
                    None,
                )?;
                let scales = if axis == 1 { packed.scales.transpose([0, 2, 1])? } else { packed.scales };
                let scales = if tiled { tile_scales(&scales)? } else { scales };
                for (value, output) in [packed.elements, scales].into_iter().zip(outputs) {
                    output.write(&value.bitcast_element_type(DataType::U8)?.into_value())?;
                }
            }
            Ok(())
        })
        .map_err(ProgramError::custom)?;

        Ok(Some(Self {
            definition,
            sharding: input.sharding().cloned(),
            rows: rows as u32,
            columns: columns as u32,
            round_up: rule == BlockScaleRule::RoundUp,
            tiled,
        }))
    }

    /// Both input types use the same block size, element type and scale rules.
    fn supports_format(format: BlockScaleFormat) -> bool {
        let rule = format.scale_rule();
        format == BlockScaleFormat::mxfp8().with_scale_rule(rule)
            && matches!(rule, BlockScaleRule::Standard | BlockScaleRule::RoundUp)
    }

    /// Binds the five buffers, both row strides and the scale rule to the verified implementation.
    fn custom_call(&self, ptx: &[u8]) -> Result<CustomCallOperation, ProgramError> {
        let kernel = self.definition.verify().map_err(ProgramError::custom)?;
        let mut parameters = (0..5).map(CudaKernelParameterBinding::Array).collect::<Vec<_>>();
        parameters.extend([self.rows, self.columns, u32::from(self.round_up)].map(CudaKernelParameterBinding::from));
        let abi = CudaKernelAbi::new("ryft.mxfp8.pack", 1, parameters.iter().map(|p| p.r#type()).collect::<Vec<_>>())
            .map_err(ProgramError::custom)?;
        let input = self.definition.operation().parameters()[0].referent_type();
        let (grid, threads, entry) = if self.tiled {
            ([self.columns / 128, self.rows / 128], 512, "ryft_mxfp8_tiles_bf16")
        } else {
            let entry = if input.data_type() == DataType::BF16 {
                "ryft_mxfp8_matrix_pair_bf16"
            } else {
                "ryft_mxfp8_matrix_pair"
            };
            ([self.columns.div_ceil(128), self.rows / 32], 128, entry)
        };
        let launch = CudaKernelLaunchDimensions::from_2d(grid, [threads, 1]).map_err(ProgramError::custom)?;
        let artifact = CudaKernelArtifact::new(CudaArtifactFormat::Ptx, ptx, entry, "sm_100a", launch, abi)
            .and_then(|artifact| artifact.with_pointer_alignment(16))
            .map_err(ProgramError::custom)?;
        CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, parameters)
            .with_row_major_layouts(true)
            .custom_call_with_sharding(&kernel, &artifact, self.sharding.as_ref())
            .map_err(ProgramError::custom)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, LogicalMesh, Memory, MeshAxis, MeshAxisType, ParameterProjection, RandomAlgorithm, ScaledDot,
        StagedFunction, composite,
    };
    use ryft_xla::{CompilationOptions, Error as XlaError, Platform, Session, Type};

    #[cfg(feature = "cuda-13")]
    use ryft_xla::{Array as XlaArray, Value as XlaValue};

    #[cfg(feature = "cuda-13")]
    use crate::xla::tests::{check_pack_launch, packing_session};

    use super::*;

    /// Matrix shared by the host encoding checks and the device comparison.
    fn input() -> Array {
        // Only the first warp owns columns in the last tile. The five row blocks cover the RoundUp boundary,
        // subnormal inputs, the largest finite exponent and the exceptional scale for infinities.
        let mut values = vec![0.0f32; 64 * 160];
        values[..5].copy_from_slice(&[1.75, 1.0625, -1.1875, -0.0, 2f32.powi(-18)]);
        values[32..35].copy_from_slice(&[1.75f32.next_up(), -1.875, 1.75]);
        values[64..67].copy_from_slice(&[f32::MIN_POSITIVE, f32::MIN_POSITIVE / 2.0, -f32::from_bits(1)]);
        values[96..98].copy_from_slice(&[f32::MAX, -f32::MAX]);
        values[128..131].copy_from_slice(&[f32::INFINITY, f32::NEG_INFINITY, f32::MAX]);
        values[160] = 4.0;

        // The transposed matrix has two scale columns. Populate every word of the second tile.
        for (index, value) in values[32 * 160..].iter_mut().enumerate() {
            *value = (index % 137) as f32 / 8.0 - 9.0;
        }
        Array::from_elements(ArrayType::new_static(DataType::F32, [1, 64, 160]), &values).unwrap()
    }

    #[test]
    fn test_pack_new() {
        let format = BlockScaleFormat::mxfp8();
        let matrix = ArrayType::new_static(DataType::F32, [1, 32, 160]);
        for input in [
            matrix.clone().with_data_type(DataType::F64),
            matrix.clone().with_memory(Memory::Host { pinned: false }),
            ArrayType::new_static(DataType::F32, [2, 32, 32]),
            ArrayType::new_static(DataType::F32, [1, 0, 32]),
            ArrayType::new_static(DataType::F32, [1, 16, 32]),
            ArrayType::new_static(DataType::F32, [1, 32, 48]),
            ArrayType::new_static(DataType::F32, [1, 65536 * 32, 32]),
        ] {
            assert!(Pack::new(&input, format).unwrap().is_none());
        }
        assert!(Pack::new(&matrix, BlockScaleFormat::mxfp4()).unwrap().is_none());
    }

    #[test]
    fn test_mxfp8_quantizer() -> Result<(), XlaError> {
        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?;
        let sharding = |rank| Sharding::replicated(mesh.clone(), rank).with_varying_manual_axes(["x"]);
        let matrix = |ty, m, n| ArrayType::new_static(ty, [1, m, n]).with_sharding(sharding(3)?);
        let types = [
            matrix(DataType::F32, 64, 160)?,
            matrix(DataType::BF16, 128, 256)?,
            matrix(DataType::BF16, 256, 128)?,
            RandomAlgorithm::ThreeFry.state_type().with_sharding(sharding(1)?)?,
            ArrayType::scalar(DataType::F32).with_sharding(sharding(0)?)?,
            matrix(DataType::F4E2M1FN, 128, 64)?,
            matrix(DataType::F8E4M3FN, 128, 4)?,
        ];

        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let function = composite(|arguments: Vec<Tracer>| {
                    let [input, wide, tall, state, scale, nvfp4, nvfp4_scales]: [Tracer; 7] =
                        arguments.try_into().unwrap();
                    let state = RandomState::new(state);
                    let quantizer = Mxfp8Quantizer::new(b".target sm_100a".as_slice());
                    let format = BlockScaleFormat::mxfp8();
                    let pack = |axes: &[usize], scale, state| quantizer.quantize(&input, format, axes, scale, state);
                    assert!(pack(&[1, 2], None, None)?.is_none());
                    assert!(pack(&[2], Some(BlockGlobalScale::Provided(&scale)), None)?.is_none());
                    assert!(pack(&[1], None, Some(&state))?.is_none());

                    let (rows, row_scales) = pack(&[2], None, None)?.unwrap();
                    let (columns, column_scales) = pack(&[1], None, None)?.unwrap();

                    // The forward and backward products over whole tiles use cuBLASLt. Each keeps the placement of
                    // the portable contraction at the final data type.
                    let quantized = |input: &Tracer, axis: usize| {
                        let (elements, scales) = quantizer.quantize(input, format, &[axis], None, None)?.unwrap();
                        Ok::<_, ProgramError>(BlockQuantizedValue::new(elements, scales))
                    };
                    let (lhs, rhs) = (quantized(&wide, 2)?, quantized(&tall, 1)?);
                    let dimensions = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
                    let product = |lhs, rhs, dimensions, accumulation_type| {
                        quantizer.scaled_dot(lhs, rhs, dimensions, accumulation_type, DataType::BF16)
                    };
                    assert!(product(&lhs, &rhs, &dimensions, DataType::BF16)?.is_none());
                    let narrow = BlockQuantizedValue::new(rows.clone(), row_scales.clone());
                    let row_dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
                    assert!(product(&narrow, &narrow, &row_dimensions, DataType::F32)?.is_none());
                    assert!(product(&narrow, &narrow, &row_dimensions, DataType::BF16)?.is_none());
                    assert!(product(&lhs, &lhs, &row_dimensions, DataType::BF16)?.is_some());

                    // cuBLASLt could contract these NVFP4 inputs, which the quantizer does not pack.
                    let other = BlockQuantizedValue::new(nvfp4, nvfp4_scales).with_global_scale(scale.clone());
                    assert!(product(&other, &other, &row_dimensions, DataType::F32)?.is_none());

                    let output = product(&lhs, &rhs, &dimensions, DataType::F32)?.unwrap();
                    let portable = lhs.scaled_dot(&rhs, Some(&dimensions), Some(DataType::F32))?;
                    assert_eq!(
                        output.r#type().into_owned(),
                        portable.r#type().into_owned().with_data_type(DataType::BF16)
                    );
                    Ok(vec![rows, row_scales, columns, column_scales, output])
                });
                let outputs = function.call(arguments.project_parameters::<ArrayType>()?)?;
                Ok(outputs.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types.into_iter().map(Type::from).collect(),
            CompilationOptions::new(session.mesh([])?),
        )?;

        // Both logical encodings keep the input shape and variation. The product has the free dimensions of its two
        // sides.
        let expected = [
            matrix(DataType::F8E4M3FN, 64, 160)?,
            matrix(DataType::F8E8M0FNU, 64, 5)?,
            matrix(DataType::F8E4M3FN, 64, 160)?,
            matrix(DataType::F8E8M0FNU, 2, 160)?,
            matrix(DataType::BF16, 128, 128)?,
        ];
        assert_eq!(staged.output_types(), expected.map(Type::from));

        Ok(())
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_mxfp8_quantizer_scaled_dot_execution() -> Result<(), XlaError> {
        let Some((session, ptx)) = packing_session(Mxfp8Quantizer::SOURCE)? else { return Ok(()) };

        // Every 32 by 32 region holds multiples of one half with magnitudes up to three, times a power of two that
        // differs from its neighbors. Each block of either orientation then has its own scale and quantizes exactly,
        // and every `f32` sum of products is exact.
        let matrix = |rows: usize, columns: usize| {
            let values = (0..rows * columns)
                .map(|index| {
                    let (row, column) = (index / columns, index % columns);
                    let value = ((index * 7 + row * 3) % 13) as f32 / 2.0 - 3.0;
                    value * 2f32.powi(((row / 32 + 2 * (column / 32)) % 4) as i32)
                })
                .collect::<Vec<_>>();
            let array = Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, columns]), &values);
            (values, array.unwrap().convert_element_type(DataType::BF16).unwrap())
        };
        let ((wide, wide_input), (tall, tall_input)) = (matrix(128, 256), matrix(256, 128));
        let product = |term: &dyn Fn(usize, usize, usize) -> f32| {
            let elements = (0..128 * 128)
                .map(|index| (0..256).map(|k| term(index / 128, index % 128, k)).sum::<f32>())
                .collect::<Vec<_>>();
            let array = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 128, 128]), &elements);
            array.unwrap().convert_element_type(DataType::BF16).unwrap()
        };

        // The products contract two row-blocked inputs, a row-blocked with a column-blocked input, and two
        // column-blocked inputs. The kernel stores both encodings in input order.
        let cases = [(0, 2, 0, 2), (0, 2, 1, 1), (1, 1, 0, 2), (1, 1, 1, 1)];
        let expected = [
            product(&|i, j, k| wide[i * 256 + k] * wide[j * 256 + k]),
            product(&|i, j, k| wide[i * 256 + k] * tall[k * 128 + j]),
            product(&|i, j, k| tall[k * 128 + i] * wide[j * 256 + k]),
            product(&|i, j, k| tall[k * 128 + i] * tall[k * 128 + j]),
        ];
        let inputs = [wide_input, tall_input];
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let quantizer = Mxfp8Quantizer::new(ptx.clone());
                let function = composite(move |arguments: Vec<Tracer>| {
                    let quantized = |input: usize, axis: usize| {
                        let format = BlockScaleFormat::mxfp8();
                        let (elements, scales) =
                            quantizer.quantize(&arguments[input], format, &[axis], None, None)?.unwrap();
                        Ok::<_, ProgramError>(BlockQuantizedValue::new(elements, scales))
                    };
                    cases
                        .into_iter()
                        .map(|(lhs, lhs_axis, rhs, rhs_axis)| {
                            let (lhs, rhs) = (quantized(lhs, lhs_axis)?, quantized(rhs, rhs_axis)?);
                            let dimensions = DotDimensionNumbers::new(vec![lhs_axis], vec![rhs_axis], vec![0], vec![0]);
                            let accumulation =
                                if (lhs_axis, rhs_axis) == (2, 2) { DataType::BF16 } else { DataType::F32 };
                            Ok(quantizer.scaled_dot(&lhs, &rhs, &dimensions, accumulation, DataType::BF16)?.unwrap())
                        })
                        .collect::<Result<Vec<_>, ProgramError>>()
                });
                let outputs = function.call(arguments.project_parameters::<ArrayType>()?)?;
                Ok(outputs.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            inputs.iter().map(|input| Type::from(input.r#type().into_owned())).collect(),
            CompilationOptions::new(session.mesh([])?),
        )?;
        let executable = staged.lower(&session)?.compile(&session)?.into_executable();
        let arguments = inputs
            .iter()
            .map(|input| {
                XlaArray::from_host_buffer(&session, input.r#type().into_owned(), None, None, input.storage_bytes())
                    .map(XlaValue::Array)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = executable.execute(&session, arguments)?;
        assert_eq!(outputs.len(), expected.len());
        for (output, expected) in outputs.iter().zip(expected) {
            assert_eq!(output.as_array().unwrap().copy_to_host()?, expected);
        }

        Ok(())
    }

    #[test]
    fn test_pack_definition() {
        let input = input();
        for (rule, scales, code) in [
            (BlockScaleRule::Standard, [119, 119, 1, 246, 254], 0xfe),
            (BlockScaleRule::RoundUp, [119, 120, 1, 247, 254], 0xf7),
        ] {
            let format = BlockScaleFormat::mxfp8().with_scale_rule(rule);
            let pack = Pack::new(&input.r#type(), format).unwrap().unwrap();
            let outputs = pack.definition.interpret(vec![input.clone()], 1).unwrap();
            let elements = outputs[0].elements::<u8>().unwrap();
            assert_eq!(&elements[..5], &[0x7e, 0x78, 0xfa, 0x80, 0x00]);
            assert_eq!(elements[33], code);
            assert_eq!(&outputs[1].elements::<u8>().unwrap()[..5], &scales);

            // The first column has maximum 4.0. At scale 2^-6 the first two values encode 112 and 256.
            let codes = outputs[2].elements::<u8>().unwrap();
            assert_eq!([codes[0], codes[160]], [0x6e, 0x78]);
            let column_scales = outputs[3].elements::<u8>().unwrap();
            assert_eq!(column_scales[0], 121);
            assert_eq!(column_scales[32 * 2], scales[1]);
        }
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_pack_launch() -> Result<(), XlaError> {
        let Some((session, ptx)) = packing_session(Mxfp8Quantizer::SOURCE)? else { return Ok(()) };
        let values = input();

        // Give consecutive 32-element groups distinct scales to check the byte order and row stride of
        // the four-scale stores across neighboring blocks.
        let groups = (0..64 * 256).map(|i| 2f32.powi((i / 32) % 127 - 63)).collect::<Vec<_>>();
        let aligned = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 64, 256]), &groups).unwrap();
        // Fill several full tiles in each direction. The input varies at every row and column block.
        let tiled = (0..256 * 384)
            .map(|index| {
                let (i, j) = (index / 384, index % 384);
                let exponent = ((17 * (i / 32) + 5 * (j / 32)) % 121) - 60;
                let x = ((i * 13 + j * 31) % 255 - 127) as f32 / 64.0;
                x * 2.0f32.powi(exponent)
            })
            .collect::<Vec<_>>();
        let tiled = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 256, 384]), &tiled)?;
        for input in
            [values.convert_element_type(DataType::BF16)?, values, aligned, tiled.convert_element_type(DataType::BF16)?]
        {
            for rule in [BlockScaleRule::Standard, BlockScaleRule::RoundUp] {
                let format = BlockScaleFormat::mxfp8().with_scale_rule(rule);
                let pack = Pack::new(&input.r#type(), format).unwrap().unwrap();
                assert_eq!(pack.tiled, input.r#type().static_dimensions().unwrap() == [1, 256, 384]);
                check_pack_launch(&session, &pack.definition, pack.custom_call(&ptx).unwrap(), vec![input.clone()])?;
            }
        }

        Ok(())
    }
}
