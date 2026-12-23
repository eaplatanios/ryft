//! Matrix products and quantization operations for Mosaic GPU kernels.
//!
//! [`GpuOperation`] extends [`KernelOperation`](ryft_kernels::KernelOperation) with native matrix products and tile
//! conversions. Its [`Operation`] implementation checks the input types and records effects during staging.
//! [`KernelExtension`] describes when writes become visible and encodes the payload for the kernel's semantic key.
//! [`Compiler`](crate::kernels::gpu::Compiler) then checks the target and tile sizes before lowering the kernel.

use std::borrow::Cow;
use std::fmt::{Display, Formatter};

use ryft_core::{
    ArrayIrType, ArrayReferenceTransform, ArrayType, DataType, DimensionVariable, DotDimensionNumbers, DotOperation,
    EffectClass, EffectClasses, Effects, Nvfp4GlobalScaling, Nvfp4ScaleSelection, Operation, OperationFormatter,
    ProgramError, ReferenceAccessDescriptor, ReferenceAccessOperation, RegionInterface, TypeError,
};
use ryft_kernels::{KernelExtension, KernelExtensionMemorySemantics, NoKernelExtension};

use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::tmem::{TmemOperation, block_scaled_shape};

/// Operations whose instruction selection is part of the kernel contract.
///
/// These operations use canonical array values and Ryft's ordinary staging machinery. They require a compiler that
/// implements the exact instruction family. A scalar fallback is invalid. Target admission checks architecture,
/// participating threads, input shapes and storage before constructing native code.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GpuOperation {
    /// A [`TmemOperation`] that manages tensor memory or issues an asynchronous product on datacenter Blackwell.
    Tmem(TmemOperation),

    /// Encodes a tile of activations or weights, or reconstructs one for a matrix product.
    Quantization(QuantizationOperation),

    /// Hopper warpgroup matrix multiplication of two rank-2 `F16` or `BF16` arrays, with `F32` accumulation and result.
    /// The left-hand side input has shape `[64, K]` and the right-hand side input has shape `[K, N]`. Target admission
    /// requires positive `K` divisible by 16, positive `N` divisible by 8 and no larger than 256, and one warpgroup of
    /// 128 threads. The accumulator starts at zero and follows the native WGMMA instruction's rounding rules.
    Wgmma,

    /// Multiplies two immutable tiles with block scales on datacenter Blackwell. Both formats produce an `F32` array of
    /// shape `[M, N]` with native rounding. The accumulator starts at zero unless the product accumulates directly into
    /// an exclusive loop sum. Apply any outer scales separately.
    ///
    ///   - `MXFP8` uses [`TmemOperation::MmaBlockScaled`] with `F8E4M3FN` arrays `[M, K]` and `[K, N]`, followed by
    ///     `F8E8M0FNU` scales `[M, K / 32]` and `[N, K / 32]`. Only the right scales are transposed.
    ///   - `NVFP4` uses [`TmemOperation::MmaNvfp4`] with packed `U8` arrays `[M, K / 2]` and `[N, K / 2]`, followed by
    ///     signed `F8E4M3FN` scales `[M, K / 16]` and `[N, K / 16]`. Both right inputs are transposed. Each byte holds
    ///     two `E2M1` values with the earlier contraction element in the low nibble.
    ///
    /// `M` must be 128 or 256, `N` a power of two from 32 through 512, and `K` a positive multiple of 32 for `MXFP8` or
    /// 64 for `NVFP4`. Scale storage supports up to 128 blocks along `K`. The compiler may split the output columns and
    /// their scales across instructions.
    BlockScaledMatmul,

    /// Dense Blackwell `NVFP4` multiplication with `F32` accumulation, tensor scaling, and an `F32` addend.
    ///
    /// Inputs are packed `U8` arrays `[M, K / 2]` and `[N, K / 2]`, signed `F8E4M3FN` block scales `[M, K / 16]` and
    /// `[N, K / 16]`, and an `F32` addend `[M, N]`. Each byte holds two `E2M1` values, with the earlier contraction
    /// element in the low nibble. The right-hand side input and its scales are stored transposed. Every bit pattern in
    /// the packed arrays denotes an `E2M1` value, including signed zero.
    ///
    /// A scale applies to 16 consecutive contraction elements. Its sign is folded into those `E2M1` values before
    /// multiplication with unsigned scales. NaN scales remain NaNs. The native product uses `F32` accumulation. The
    /// result is `tensor_scale * product + addend`, with separate `F32` multiplication and addition after the native
    /// product. Omitting the tensor scale means exactly `1.0f32`. Native accumulation order and rounding apply. No
    /// input quantization, saturation, sparsity, or conversion of the result is implicit.
    ///
    /// Native admission requires complete 16-by-8-by-64 tiles on compute capability 12.0 or 12.1.
    Nvfp4 {
        /// Whether a sixth input supplies a scalar `F32` tensor scale.
        tensor_scale: bool,
    },

    /// Pairwise sparse Blackwell `NVFP4` multiplication with explicit ordered pair metadata.
    ///
    /// The compressed left-hand side input and the transposed right-hand side input are packed `U8` arrays of shape
    /// `[M, K / 4]` and `[N, K / 2]`. They are followed by signed `F8E4M3FN` scales `[M, K / 32]` and `[N, K / 32]`,
    /// an `F32` addend `[M, N]` and `U8` metadata `[M, K / 8]`. For every eight logical elements of the left-hand side
    /// input, pairwise 4:8 sparsity retains two ordered adjacent pairs. The metadata byte for each group is one of
    /// `0x4`, `0x8`, `0x9`, `0xc`, `0xd` or `0xe`. The low two bits select the first pair and the next two bits select
    /// the second pair. Compressed values retain their original order, with earlier elements in the low nibble. Omitted
    /// pairs denote zero.
    ///
    /// Each scale spans 32 logical contraction elements, including 16 retained values on the left. Signed scale
    /// handling, `F32` product accumulation, and final tensor multiplication/addition follow [`Self::Nvfp4`]. This
    /// scale span differs from the dense operation's 16 logical elements. A seventh scalar `F32` input supplies the
    /// optional tensor scale. Native admission requires complete 16-by-8-by-128 tiles on compute capability 12.0 or
    /// 12.1. Invalid runtime metadata raises an ordered assertion before any native sparse instruction.
    Nvfp4Sparse {
        /// Whether a seventh input supplies a scalar `F32` tensor scale.
        tensor_scale: bool,
    },
}

impl From<NoKernelExtension> for GpuOperation {
    #[inline]
    fn from(extension: NoKernelExtension) -> Self {
        match extension {}
    }
}

impl Display for GpuOperation {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for GpuOperation {
    type Type = ArrayIrType;

    fn name(&self) -> &'static str {
        match self {
            Self::Tmem(operation) => operation.name(),
            Self::Quantization(operation) => operation.name(),
            Self::Wgmma => "mosaic_gpu.wgmma",
            Self::BlockScaledMatmul => "mosaic_gpu.block_scaled_matmul",
            Self::Nvfp4 { .. } => "mosaic_gpu.nvfp4",
            Self::Nvfp4Sparse { .. } => "mosaic_gpu.nvfp4_sparse",
        }
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        if !region_interfaces.is_empty() {
            return Err(TypeError::invalid(format!("`{}` does not accept regions", self.name())));
        }

        match self {
            Self::Tmem(operation) => operation.infer_output_types(input_types, region_interfaces),
            Self::Quantization(operation) => operation.infer_output_types(input_types),
            Self::Wgmma => {
                let [ArrayIrType::Array(left), ArrayIrType::Array(right)] = input_types else {
                    return Err(TypeError::invalid("`mosaic_gpu.wgmma` requires two array inputs"));
                };

                if left.rank() != 2
                    || right.rank() != 2
                    || !matches!(left.data_type(), DataType::F16 | DataType::BF16)
                    || left.data_type() != right.data_type()
                {
                    return Err(TypeError::invalid(
                        "`mosaic_gpu.wgmma` requires two rank-2 inputs with the same `f16` or `bf16` element type",
                    ));
                }

                DotOperation::matmul()
                    .with_accumulation_type(DataType::F32)
                    .infer_output_types(&[left.clone(), right.clone()], &[])
                    .map(|outputs| outputs.into_iter().map(ArrayIrType::Array).collect())
            }
            Self::BlockScaledMatmul => {
                let [
                    ArrayIrType::Array(left),
                    ArrayIrType::Array(right),
                    ArrayIrType::Array(left_scales),
                    ArrayIrType::Array(right_scales),
                ] = input_types
                else {
                    return Err(TypeError::invalid("`mosaic_gpu.block_scaled_matmul` requires four array inputs"));
                };

                let packed = left.data_type() == DataType::U8;
                if block_scaled_shape(left, right, left_scales, right_scales, packed).is_none() {
                    return Err(TypeError::invalid(format!(
                        "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                         with 128 or 256 rows and a power of two in [32, 512] columns but got `{left}`, `{right}`, \
                         `{left_scales}` and `{right_scales}`",
                    )));
                }

                ArrayType::check_matching_manual_variation(self.name(), &[left, right, left_scales, right_scales])?;

                // The contracted extent drops out of the result, so contracting packed pairs gives the same output
                // shape and placement as contracting logical elements. Only the right axis changes.
                let dimensions = DotDimensionNumbers::new(vec![1], vec![usize::from(packed)], vec![], vec![]);
                let inputs = [left, right].map(|input| input.clone().with_data_type(DataType::F32));
                DotOperation::new(dimensions)
                    .infer_output_types(&inputs, &[])
                    .map(|outputs| outputs.into_iter().map(ArrayIrType::Array).collect())
            }
            Self::Nvfp4 { tensor_scale } | Self::Nvfp4Sparse { tensor_scale } => {
                let expected = self.base_input_count();
                if input_types.len() != expected {
                    return Err(TypeError::invalid(format!(
                        "`{}` expects {} inputs but got {}",
                        self.name(),
                        expected,
                        input_types.len(),
                    )));
                }

                let sparse = matches!(self, Self::Nvfp4Sparse { .. });
                let matrix_count = expected - usize::from(*tensor_scale);
                let inputs = input_types
                    .iter()
                    .map(|input| match input {
                        ArrayIrType::Array(array) => Ok(array),
                        _ => Err(TypeError::invalid(format!("`{}` requires array inputs", self.name()))),
                    })
                    .collect::<Result<Vec<_>, TypeError>>()?;
                let shapes = inputs[..matrix_count]
                    .iter()
                    .map(|input| {
                        input.static_shape().filter(|shape| shape.dimensions().len() == 2).ok_or_else(|| {
                            TypeError::invalid(format!("`{}` requires static rank-2 matrix inputs", self.name()))
                        })
                    })
                    .collect::<Result<Vec<_>, TypeError>>()?;

                let left = shapes[0].dimensions();
                let right = shapes[1].dimensions();
                if inputs[0].data_type() != DataType::U8
                    || inputs[1].data_type() != DataType::U8
                    || inputs[2].data_type() != DataType::F8E4M3FN
                    || inputs[3].data_type() != DataType::F8E4M3FN
                    || inputs[4].data_type() != DataType::F32
                {
                    return Err(TypeError::invalid(format!(
                        "`{}` requires packed `u8` inputs, `f8e4m3fn` scales and an `f32` addend",
                        self.name(),
                    )));
                }

                if sparse && inputs[5].data_type() != DataType::U8 {
                    return Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` metadata must be a `u8` array"));
                }

                // One packed byte holds two elements. Sparse inputs retain half the elements on the left, so
                // each scale covers eight bytes on the left and sixteen on the right. One metadata byte describes
                // four retained elements.
                if left[1] == 0
                    || left[1] % 8 != 0
                    || left[1].checked_mul(if sparse { 2 } else { 1 }) != Some(right[1])
                    || shapes[2].dimensions() != [left[0], left[1] / 8]
                    || shapes[3].dimensions() != [right[0], right[1] / if sparse { 16 } else { 8 }]
                    || shapes[4].dimensions() != [left[0], right[0]]
                {
                    return Err(TypeError::invalid(format!(
                        "`{}` input, scale and addend shapes are incompatible",
                        self.name(),
                    )));
                }

                if sparse && shapes[5].dimensions() != [left[0], left[1] / 2] {
                    return Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` metadata must have shape `[M, K / 8]`"));
                }

                if *tensor_scale
                    && (inputs[matrix_count].data_type() != DataType::F32 || inputs[matrix_count].rank() != 0)
                {
                    return Err(TypeError::invalid(format!(
                        "`{}` tensor scale must be a scalar `f32` array",
                        self.name(),
                    )));
                }

                Ok(vec![ArrayIrType::Array(inputs[4].clone())])
            }
        }
    }

    fn effects(&self) -> Cow<'_, Effects> {
        match self {
            Self::Tmem(operation) => operation.effects(),
            Self::Quantization(_) | Self::Wgmma | Self::BlockScaledMatmul | Self::Nvfp4 { .. } => {
                Cow::Borrowed(Effects::empty())
            }
            Self::Nvfp4Sparse { .. } => {
                Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)))
            }
        }
    }

    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        match self {
            Self::Tmem(operation) => operation.render(formatter, indentation),
            Self::Quantization(QuantizationOperation::Nvfp4Quantize { global_scaling, scale_selection }) => {
                OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
                    operation.field("global_scaling", format_args!("{global_scaling:?}"))?;
                    operation.field("scale_selection", format_args!("{scale_selection:?}"))
                })
            }
            Self::Quantization(QuantizationOperation::Nvfp4QuantizeWithMaximum(scale_selection)) => {
                OperationFormatter::new(formatter, indentation, self.name())?
                    .bracketed(|operation| operation.field("scale_selection", format_args!("{scale_selection:?}")))
            }
            Self::Quantization(_) | Self::Wgmma | Self::BlockScaledMatmul => formatter.write_str(self.name()),
            Self::Nvfp4 { tensor_scale } | Self::Nvfp4Sparse { tensor_scale } => {
                OperationFormatter::new(formatter, indentation, self.name())?
                    .bracketed(|operation| operation.field("tensor_scale", tensor_scale))
            }
        }
    }
}

impl ReferenceAccessOperation for GpuOperation {
    type Transform = ArrayReferenceTransform;

    fn base_input_count(&self) -> usize {
        match self {
            Self::Tmem(operation) => operation.base_input_count(),
            Self::Quantization(operation) => operation.base_input_count(),
            Self::Wgmma => 2,
            Self::BlockScaledMatmul => 4,
            Self::Nvfp4 { tensor_scale } => 5 + usize::from(*tensor_scale),
            Self::Nvfp4Sparse { tensor_scale } => 6 + usize::from(*tensor_scale),
        }
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
        match self {
            Self::Tmem(operation) => operation.reference_access_descriptor(input_index),
            _ => None,
        }
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<Self::Transform>,
    ) -> Result<Self, ProgramError> {
        match self {
            Self::Tmem(operation) => {
                operation.with_reference_access_transforms(input_index, transforms).map(Self::Tmem)
            }
            _ => Err(ProgramError::UnsupportedOperation {
                message: format!("`{}` has no reference inputs", self.name()),
            }),
        }
    }
}

impl KernelExtension for GpuOperation {
    fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        match self {
            Self::Tmem(operation) => operation.semantic_key(identity),
            Self::Quantization(operation) => {
                let mut key = format!("ryft-mosaic.gpu.operations.v1\0{}\0", operation.name()).into_bytes();
                // Preserve the four-over-six keys, including the empty suffix for a supplied maximum.
                match *operation {
                    QuantizationOperation::Nvfp4Quantize { global_scaling, scale_selection } => {
                        key.push(match (global_scaling, scale_selection) {
                            (Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::Six) => 4,
                            (Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix) => 2,
                            (Nvfp4GlobalScaling::PerGroup, Nvfp4ScaleSelection::Six) => 5,
                            (Nvfp4GlobalScaling::PerGroup, Nvfp4ScaleSelection::FourOverSix) => 3,
                        });
                    }
                    QuantizationOperation::Nvfp4QuantizeWithMaximum(Nvfp4ScaleSelection::Six) => key.push(4),
                    QuantizationOperation::Nvfp4QuantizeWithMaximum(Nvfp4ScaleSelection::FourOverSix)
                    | QuantizationOperation::Nvfp4Dequantize
                    | QuantizationOperation::Mxfp8Quantize
                    | QuantizationOperation::Mxfp8Dequantize => {}
                }
                Ok(key)
            }
            Self::Wgmma => Ok(b"ryft-mosaic.gpu.operations.v1\0wgmma\0".to_vec()),
            Self::BlockScaledMatmul => Ok(b"ryft-mosaic.gpu.operations.v1\0block_scaled_matmul\0".to_vec()),
            Self::Nvfp4 { tensor_scale } => {
                let mut key = b"ryft-mosaic.gpu.operations.v1\0nvfp4\0".to_vec();
                key.push(u8::from(*tensor_scale));
                Ok(key)
            }
            Self::Nvfp4Sparse { tensor_scale } => {
                let mut key = b"ryft-mosaic.gpu.operations.v1\0nvfp4_sparse\0".to_vec();
                key.push(u8::from(*tensor_scale));
                Ok(key)
            }
        }
    }

    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        match self {
            Self::Tmem(operation) => operation.memory_semantics(),
            _ => Ok(KernelExtensionMemorySemantics::Synchronous),
        }
    }

    fn replay_cost(&self) -> Option<usize> {
        match self {
            Self::Tmem(operation) => operation.replay_cost(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::ReferenceType;

    use super::*;

    #[test]
    fn test_gpu_operation() {
        assert_eq!(GpuOperation::Tmem(TmemOperation::Wait).to_string(), "mosaic_gpu.tmem.wait");

        let quantize = QuantizationOperation::Nvfp4Quantize {
            global_scaling: Nvfp4GlobalScaling::PerSlice,
            scale_selection: Nvfp4ScaleSelection::FourOverSix,
        };
        assert_eq!(
            GpuOperation::Quantization(quantize).to_string(),
            "mosaic_gpu.nvfp4_quantize [global_scaling=PerSlice, scale_selection=FourOverSix]",
        );
        let supplied = QuantizationOperation::Nvfp4QuantizeWithMaximum(Nvfp4ScaleSelection::Six);
        assert_eq!(
            GpuOperation::Quantization(supplied).to_string(),
            "mosaic_gpu.nvfp4_quantize_with_maximum [scale_selection=Six]",
        );

        assert_eq!(GpuOperation::Wgmma.name(), "mosaic_gpu.wgmma");
        assert_eq!(GpuOperation::Wgmma.to_string(), "mosaic_gpu.wgmma");
        assert_eq!(GpuOperation::BlockScaledMatmul.to_string(), "mosaic_gpu.block_scaled_matmul");
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: false }.to_string(), "mosaic_gpu.nvfp4 [tensor_scale=false]");
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: true }.to_string(), "mosaic_gpu.nvfp4 [tensor_scale=true]");
        assert_eq!(
            GpuOperation::Nvfp4Sparse { tensor_scale: false }.to_string(),
            "mosaic_gpu.nvfp4_sparse [tensor_scale=false]",
        );
    }

    #[test]
    fn test_gpu_operation_wgmma_type_inference() {
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::F16, [64, 16])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F16, [16, 8])),
        ];
        assert_eq!(
            GpuOperation::Wgmma.infer_output_types(&inputs, &[]),
            Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::F32, [64, 8]))]),
        );
        assert_eq!(
            GpuOperation::Wgmma.infer_output_types(&inputs[..1], &[]),
            Err(TypeError::invalid("`mosaic_gpu.wgmma` requires two array inputs")),
        );

        let region = RegionInterface::new(vec![], vec![], EffectClasses::NONE);
        assert_eq!(
            GpuOperation::Wgmma.infer_output_types(&inputs, &[region]),
            Err(TypeError::invalid("`mosaic_gpu.wgmma` does not accept regions")),
        );

        inputs[1] = ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [16, 8]));
        assert_eq!(
            GpuOperation::Wgmma.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.wgmma` requires two rank-2 inputs with the same `f16` or `bf16` element type",
            )),
        );
    }

    #[test]
    fn test_gpu_operation_block_scaled_matmul_type_inference() {
        let operation = GpuOperation::BlockScaledMatmul;
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [256, 64])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [64, 512])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [256, 2])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [512, 2])),
        ];
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::F32, [256, 512]))]),
        );
        assert_eq!(
            operation.infer_output_types(&inputs[..3], &[]),
            Err(TypeError::invalid("`mosaic_gpu.block_scaled_matmul` requires four array inputs")),
        );

        // The right scales are transposed even when the elements are in contraction-major order.
        inputs[3] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [2, 512]));
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                 with 128 or 256 rows and a power of two in [32, 512] columns but got `f8e4m3fn[256, 64]`, \
                 `f8e4m3fn[64, 512]`, `f8e8m0fnu[256, 2]` and `f8e8m0fnu[2, 512]`",
            )),
        );

        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [128, 64])),
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [32, 64])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [128, 8])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [32, 8])),
        ];
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::F32, [128, 32]))]),
        );

        // A logical four-bit element cannot stand in for a packed pair.
        inputs[0] = ArrayIrType::Array(ArrayType::new_static(DataType::F4E2M1FN, [128, 64]));
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                 with 128 or 256 rows and a power of two in [32, 512] columns but got `f4e2m1fn[128, 64]`, \
                 `u8[32, 64]`, `f8e4m3fn[128, 8]` and `f8e4m3fn[32, 8]`",
            )),
        );
    }

    #[test]
    fn test_gpu_operation_nvfp4_type_inference() {
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [16, 32])),
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [8, 32])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [16, 4])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [8, 4])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [16, 8])),
            ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
        ];
        let operation = GpuOperation::Nvfp4 { tensor_scale: false };
        let scaled = GpuOperation::Nvfp4 { tensor_scale: true };
        assert_eq!(operation.infer_output_types(&inputs[..5], &[]), Ok(vec![inputs[4].clone()]));
        assert_eq!(scaled.infer_output_types(&inputs, &[]), Ok(vec![inputs[4].clone()]));
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` expects 5 inputs but got 6")),
        );
        assert_eq!(
            scaled.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` expects 6 inputs but got 5")),
        );

        inputs[5] = ArrayIrType::Array(ArrayType::scalar(DataType::F64));
        assert_eq!(
            scaled.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` tensor scale must be a scalar `f32` array")),
        );

        inputs[3] = ReferenceType::new(ArrayType::new_static(DataType::F8E4M3FN, [8, 4])).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` requires array inputs")),
        );
        inputs[3] = ArrayType::new_static(DataType::F8E4M3FN, [32]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` requires static rank-2 matrix inputs")),
        );
        inputs[3] = ArrayType::new_static(DataType::F32, [8, 4]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.nvfp4` requires packed `u8` inputs, `f8e4m3fn` scales and an `f32` addend",
            )),
        );
        inputs[3] = ArrayType::new_static(DataType::F8E4M3FN, [8, 2]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` input, scale and addend shapes are incompatible")),
        );
    }

    #[test]
    fn test_gpu_operation_nvfp4_sparse_type_inference() {
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [16, 32])),
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [8, 64])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [16, 4])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [8, 4])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [16, 8])),
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [16, 16])),
            ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
        ];
        let operation = GpuOperation::Nvfp4Sparse { tensor_scale: false };
        let scaled = GpuOperation::Nvfp4Sparse { tensor_scale: true };
        assert_eq!(operation.infer_output_types(&inputs[..6], &[]), Ok(vec![inputs[4].clone()]));
        assert_eq!(scaled.infer_output_types(&inputs, &[]), Ok(vec![inputs[4].clone()]));
        assert_eq!(
            scaled.infer_output_types(&inputs[..6], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` expects 7 inputs but got 6")),
        );

        inputs[5] = ArrayType::new_static(DataType::I32, [16, 16]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..6], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` metadata must be a `u8` array")),
        );
        inputs[5] = ArrayType::new_static(DataType::U8, [16, 8]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..6], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` metadata must have shape `[M, K / 8]`")),
        );
    }

    #[test]
    fn test_gpu_operation_effects() {
        assert_eq!(GpuOperation::Tmem(TmemOperation::Release).effects(), TmemOperation::Release.effects());
        assert_eq!(GpuOperation::Wgmma.effects().as_ref(), Effects::empty());
        assert_eq!(GpuOperation::BlockScaledMatmul.effects().as_ref(), Effects::empty());
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: false }.effects().as_ref(), Effects::empty());
        assert_eq!(
            GpuOperation::Nvfp4Sparse { tensor_scale: false }.effects().classes(),
            EffectClasses::single(EffectClass::OrderedAssertion),
        );
    }

    #[test]
    fn test_gpu_operation_base_input_count() {
        assert_eq!(GpuOperation::Tmem(TmemOperation::CopyScales).base_input_count(), 2);
        assert_eq!(GpuOperation::Wgmma.base_input_count(), 2);
        assert_eq!(GpuOperation::BlockScaledMatmul.base_input_count(), 4);
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: false }.base_input_count(), 5);
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: true }.base_input_count(), 6);
        assert_eq!(GpuOperation::Nvfp4Sparse { tensor_scale: false }.base_input_count(), 6);
        assert_eq!(GpuOperation::Nvfp4Sparse { tensor_scale: true }.base_input_count(), 7);
    }

    #[test]
    fn test_gpu_operation_reference_access_descriptor() {
        assert_eq!(
            GpuOperation::Tmem(TmemOperation::CopyScales).reference_access_descriptor(1),
            Some(ReferenceAccessDescriptor::new(&[], 2..2)),
        );
        assert_eq!(GpuOperation::Wgmma.reference_access_descriptor(0), None);
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: false }.reference_access_descriptor(4), None);
    }

    #[test]
    fn test_gpu_operation_with_reference_access_transforms() {
        let copy = GpuOperation::Tmem(TmemOperation::CopyScales);
        assert_eq!(copy.with_reference_access_transforms(1, vec![]), Ok(copy));
        assert_eq!(
            GpuOperation::Wgmma.with_reference_access_transforms(0, vec![]),
            Err(ProgramError::UnsupportedOperation {
                message: "`mosaic_gpu.wgmma` has no reference inputs".to_owned(),
            }),
        );
    }

    #[test]
    fn test_gpu_operation_semantic_key() {
        let cases: &[(GpuOperation, &[u8])] = &[
            (GpuOperation::Tmem(TmemOperation::Commit), b"ryft-mosaic.gpu.tmem.v1\0\x02"),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
                    global_scaling: Nvfp4GlobalScaling::PerSlice,
                    scale_selection: Nvfp4ScaleSelection::FourOverSix,
                }),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize\0\x02",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
                    global_scaling: Nvfp4GlobalScaling::PerGroup,
                    scale_selection: Nvfp4ScaleSelection::FourOverSix,
                }),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize\0\x03",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
                    global_scaling: Nvfp4GlobalScaling::PerSlice,
                    scale_selection: Nvfp4ScaleSelection::Six,
                }),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize\0\x04",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
                    global_scaling: Nvfp4GlobalScaling::PerGroup,
                    scale_selection: Nvfp4ScaleSelection::Six,
                }),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize\0\x05",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4QuantizeWithMaximum(
                    Nvfp4ScaleSelection::FourOverSix,
                )),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize_with_maximum\0",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4QuantizeWithMaximum(Nvfp4ScaleSelection::Six)),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize_with_maximum\0\x04",
            ),
            (GpuOperation::Wgmma, b"ryft-mosaic.gpu.operations.v1\0wgmma\0"),
            (GpuOperation::BlockScaledMatmul, b"ryft-mosaic.gpu.operations.v1\0block_scaled_matmul\0"),
            (GpuOperation::Nvfp4 { tensor_scale: false }, b"ryft-mosaic.gpu.operations.v1\0nvfp4\0\0"),
            (GpuOperation::Nvfp4 { tensor_scale: true }, b"ryft-mosaic.gpu.operations.v1\0nvfp4\0\x01"),
            (GpuOperation::Nvfp4Sparse { tensor_scale: false }, b"ryft-mosaic.gpu.operations.v1\0nvfp4_sparse\0\0"),
            (GpuOperation::Nvfp4Sparse { tensor_scale: true }, b"ryft-mosaic.gpu.operations.v1\0nvfp4_sparse\0\x01"),
        ];
        for &(operation, expected) in cases {
            assert_eq!(operation.semantic_key(&mut |_| 0), Ok(expected.to_vec()));
        }
    }

    #[test]
    fn test_gpu_operation_memory_semantics() {
        assert_eq!(
            GpuOperation::Tmem(TmemOperation::Commit).memory_semantics(),
            TmemOperation::Commit.memory_semantics(),
        );
        for operation in [
            GpuOperation::Wgmma,
            GpuOperation::BlockScaledMatmul,
            GpuOperation::Nvfp4 { tensor_scale: false },
            GpuOperation::Nvfp4Sparse { tensor_scale: false },
        ] {
            assert_eq!(operation.memory_semantics(), Ok(KernelExtensionMemorySemantics::Synchronous));
        }
    }

    #[test]
    fn test_gpu_operation_replay_cost() {
        assert_eq!(GpuOperation::Tmem(TmemOperation::Commit).replay_cost(), None);
        assert_eq!(GpuOperation::Wgmma.replay_cost(), None);
    }
}
