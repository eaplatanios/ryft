//! Exact GPU operations carried by the canonical kernel extension family.

use std::borrow::Cow;
use std::fmt::{Display, Formatter};

use ryft_core::{
    ArrayIrType, ArrayReferenceTransform, DataType, DimensionVariable, DotOperation, EffectClass, EffectClasses,
    Effects, Operation, OperationFormatter, ProgramError, ReferenceAccessDescriptor, ReferenceAccessOperation,
    RegionInterface, TypeError,
};
use ryft_kernels::{KernelExtension, KernelExtensionMemorySemantics, NoKernelExtension};

use crate::kernels::gpu::tmem::TmemOperation;

// TODO(eaplatanios): Review this module.

/// Operations whose instruction selection is part of the kernel contract.
///
/// These operations use canonical array values and Ryft's ordinary staging machinery. They require a
/// compiler that implements the exact instruction family. A scalar fallback is invalid. Target admission
/// checks architecture, participating threads, input shapes and storage before constructing native code.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GpuOperation {
    /// Explicit datacenter Blackwell tensor-memory allocation, asynchronous arithmetic, and lifetime operations.
    Tmem(TmemOperation),

    /// Hopper warpgroup matrix multiplication of two rank-2 `F16` or `BF16` arrays, with `F32` accumulation and result.
    /// The left-hand side input has shape `[64, K]` and the right-hand side input has shape `[K, N]`. Target admission
    /// requires positive `K` divisible by 16, positive `N` divisible by 8 and no larger than 256, and one 128-thread
    /// warpgroup. The accumulator starts at zero and follows the native WGMMA instruction's rounding rules.
    Wgmma,

    /// Dense Blackwell `NVFP4` multiplication with `F32` accumulation, tensor scaling, and an `F32` addend.
    ///
    /// Inputs are packed `U8` arrays `[M, K / 2]` and `[N, K / 2]`, signed `F8E4M3FN` block scales `[M, K / 16]` and
    /// `[N, K / 16]`, and an `F32` addend `[M, N]`. Each byte holds two `E2M1` values, with the earlier contraction
    /// element in the low nibble. The right-hand side input and its scales are stored transposed. Every bit pattern in
    /// the packed arrays denotes an `E2M1` value, including signed zero.
    ///
    /// A scale applies to 16 consecutive contraction elements. Its sign is folded into those `E2M1` values before
    /// native unsigned-scale multiplication. NaN scales remain NaNs. The native product uses `F32` accumulation. The
    /// result is `tensor_scale * product + addend`, with separate `F32` multiplication and addition after the native
    /// product. Omitting the tensor scale means exactly `1.0f32`. Native accumulation order and rounding apply. No
    /// input quantization, saturation, sparsity, or conversion of the result is implicit.
    ///
    /// Target admission requires complete native instruction tiles and the exact block-scaled instruction feature.
    Nvfp4 {
        /// Whether a sixth input supplies a scalar `F32` tensor scale.
        tensor_scale: bool,
    },

    /// Pairwise sparse Blackwell `NVFP4` multiplication with explicit ordered pair metadata.
    ///
    /// Inputs are compressed packed `U8` A `[M, K / 4]`, transposed packed `U8` B `[N, K / 2]`, signed
    /// `F8E4M3FN` scales `[M, K / 32]` and `[N, K / 32]`, an `F32` addend `[M, N]`, and `U8` metadata
    /// `[M, K / 8]`. Each logical eight-element A chunk retains two ordered adjacent pairs (pairwise 4:8
    /// sparsity). Its metadata byte is exactly one of `0x4`, `0x8`, `0x9`, `0xc`, `0xd`, or `0xe`. The low
    /// two bits select the first pair and the next two bits select the second pair. Compressed values retain
    /// their original order, with earlier elements in the low nibble. Omitted pairs denote zero.
    ///
    /// Each scale spans 32 logical contraction elements, including 16 retained A values. Signed scale handling, `F32`
    /// product accumulation, and final tensor multiplication/addition follow [`Self::Nvfp4`]. This scale span differs
    /// from the dense operation's 16 logical elements. A seventh scalar `F32` input supplies the optional tensor scale.
    /// Native admission requires complete 16-by-8-by-128 tiles on the exact supported architecture. Invalid runtime
    /// metadata raises an ordered assertion before any native sparse instruction.
    Nvfp4Sparse {
        /// Whether a seventh input supplies a scalar `F32` tensor scale.
        tensor_scale: bool,
    },
}

impl From<NoKernelExtension> for GpuOperation {
    fn from(extension: NoKernelExtension) -> Self {
        match extension {}
    }
}

impl Display for GpuOperation {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for GpuOperation {
    type Type = ArrayIrType;

    fn name(&self) -> &'static str {
        match self {
            Self::Tmem(operation) => operation.name(),
            Self::Wgmma => "mosaic_gpu.wgmma",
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
                        "`mosaic_gpu.wgmma` requires two rank-2 inputs with the same F16 or BF16 element type",
                    ));
                }
                DotOperation::matmul()
                    .with_accumulation_type(DataType::F32)
                    .infer_output_types(&[left.clone(), right.clone()], &[])
                    .map(|outputs| outputs.into_iter().map(ArrayIrType::Array).collect())
            }
            Self::Nvfp4 { tensor_scale } | Self::Nvfp4Sparse { tensor_scale } => {
                let expected = self.base_input_count();
                if input_types.len() != expected {
                    return Err(TypeError::invalid(format!(
                        "`{}` expects {expected} inputs but got {}",
                        self.name(),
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
                        "`{}` requires packed U8 inputs, F8E4M3FN scales, and an F32 addend",
                        self.name(),
                    )));
                }
                if sparse && inputs[5].data_type() != DataType::U8 {
                    return Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` metadata must be a U8 array"));
                }

                if left[1] == 0
                    || left[1] % 8 != 0
                    || left[1].checked_mul(if sparse { 2 } else { 1 }) != Some(right[1])
                    || shapes[2].dimensions() != [left[0], left[1] / 8]
                    || shapes[3].dimensions() != [right[0], right[1] / if sparse { 16 } else { 8 }]
                    || (sparse && shapes[5].dimensions() != [left[0], left[1] / 2])
                    || shapes[4].dimensions() != [left[0], right[0]]
                {
                    return Err(TypeError::invalid(format!(
                        "`{}` input, block-scale, and addend shapes are incompatible",
                        self.name(),
                    )));
                }
                if *tensor_scale
                    && (inputs[matrix_count].data_type() != DataType::F32 || inputs[matrix_count].rank() != 0)
                {
                    return Err(TypeError::invalid(format!(
                        "`{}` tensor scale must be a scalar F32 array",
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
            Self::Nvfp4Sparse { .. } => {
                Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)))
            }
            _ => Cow::Borrowed(Effects::empty()),
        }
    }

    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        match self {
            Self::Tmem(operation) => operation.render(formatter, indentation),
            Self::Wgmma => formatter.write_str(self.name()),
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
            Self::Wgmma => 2,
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
            Self::Wgmma => Ok(b"ryft-mosaic.gpu.operations.v1\0wgmma\0".to_vec()),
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
    use ryft_core::ArrayType;

    use super::*;

    #[test]
    fn test_gpu_operation() {
        assert_eq!(GpuOperation::Wgmma.name(), "mosaic_gpu.wgmma");
        assert_eq!(GpuOperation::Wgmma.to_string(), "mosaic_gpu.wgmma");
        assert_eq!(format!("{:?}", GpuOperation::Wgmma), "Wgmma");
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
        inputs[1] = ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [16, 8]));
        assert_eq!(
            GpuOperation::Wgmma.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.wgmma` requires two rank-2 inputs with the same F16 or BF16 element type",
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
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` tensor scale must be a scalar F32 array")),
        );
        inputs[3] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [8, 2]));
        assert_eq!(
            operation.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` input, block-scale, and addend shapes are incompatible")),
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
        ];
        let operation = GpuOperation::Nvfp4Sparse { tensor_scale: false };
        assert_eq!(operation.infer_output_types(&inputs, &[]), Ok(vec![inputs[4].clone()]));
        assert_eq!(
            GpuOperation::Nvfp4Sparse { tensor_scale: true }.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` expects 7 inputs but got 6")),
        );
        inputs[5] = ArrayIrType::Array(ArrayType::new_static(DataType::U8, [16, 8]));
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` input, block-scale, and addend shapes are incompatible")),
        );
    }

    #[test]
    fn test_gpu_operation_effects() {
        assert_eq!(GpuOperation::Wgmma.effects().as_ref(), Effects::empty());
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: false }.effects().as_ref(), Effects::empty());
        assert_eq!(
            GpuOperation::Nvfp4Sparse { tensor_scale: false }.effects().classes(),
            EffectClasses::single(EffectClass::OrderedAssertion),
        );
    }

    #[test]
    fn test_gpu_operation_semantic_key() {
        let cases: &[(GpuOperation, &[u8])] = &[
            (GpuOperation::Wgmma, b"ryft-mosaic.gpu.operations.v1\0wgmma\0"),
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
        for operation in [
            GpuOperation::Wgmma,
            GpuOperation::Nvfp4 { tensor_scale: false },
            GpuOperation::Nvfp4Sparse { tensor_scale: false },
        ] {
            assert_eq!(operation.memory_semantics(), Ok(KernelExtensionMemorySemantics::Synchronous));
        }
    }
}
