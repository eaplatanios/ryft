//! Explicit tensor-memory lifetimes and fifth-generation tensor-core operations.

use std::borrow::Cow;
use std::fmt::{Display, Formatter};
use std::sync::LazyLock;

use ryft_core::{
    ArrayIrType, ArrayReferenceTransform, ArrayType, DataType, DimensionVariable, EffectClasses, Effects, Operation,
    OperationFormatter, ProgramError, ReferenceAccessDescriptor, ReferenceAccessMode, ReferenceAccessOperation,
    ReferenceEffect, ReferenceType, RegionInterface, TypeError,
};
use ryft_kernels::{KernelExtension, KernelExtensionCompletionProtocol, KernelExtensionMemorySemantics};

/// Tensor memory completion tokens require exactly one commit before their wait.
const TMEM_COMPLETION_PROTOCOL: KernelExtensionCompletionProtocol =
    KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").with_required_commit();

// TODO(eaplatanios): Review this module.

/// A datacenter Blackwell tensor-memory allocation and its ordered asynchronous operations.
///
/// Tensor memory uses canonical reference types for logical contents and lifetime analysis. Its physical placement
/// is established by [`Self::Allocate`] or [`Self::AllocateScales`] and retained by the GPU compiler. An ordinary
/// array or scratch reference cannot replace that allocation. An accumulator has 128 rows for one CTA or 256 rows
/// for a two-CTA cooperative program. Native target admission checks that the launch geometry supports these rows.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TmemOperation {
    /// Allocates uninitialized block scales with `F8E8M0FNU` or signed `F8E4M3FN` elements. Logical rows are multiples
    /// of 32 from 32 through 256. Each row contains `blocks` values. Scale magnitudes and any sign storage belong
    /// to the same reference and become initialized together after a copy wait.
    AllocateScales { rows: u16, blocks: u16, data_type: DataType },

    /// Copies an immutable scale array into the second input's allocation of the same type, returning a completion
    /// token. Signed E4M3 scale signs are preserved separately from native magnitudes. The physical arrays include
    /// zero padding outside the logical scale array. Both become initialized after [`Self::Commit`] and [`Self::Wait`].
    CopyScales,

    /// Issues MXFP8 matrix multiplication using F8E4M3FN inputs, unsigned exponent-only block32 scale references,
    /// and the fifth input's F32 destination. Scale references have shapes `[M, K / 32]` and `[N, K / 32]`, with
    /// `M` equal to 128 or 256. Native multiplication and F32 accumulation define rounding. This operation does
    /// not prescale to BF16 or fall back to scalar arithmetic.
    MmaBlockScaled { accumulate: bool },

    /// Issues packed E2M1 matrix multiplication using signed E4M3FN block16 scale references. Inputs are packed U8
    /// arrays `[M, K / 2]` and `[N, K / 2]`, scale references `[M, K / 16]` and `[N, K / 16]`, and an F32 destination
    /// reference `[M, N]`. Negative scale signs move into the packed multiplicands without changing their magnitude.
    /// Within each byte, the low nibble stores the earlier contraction element. `M` is 128 or 256, `N` is a power of
    /// two from 32 through 256, and `K` is positive and divisible by 64. Native multiplication and F32 accumulation
    /// define rounding. `accumulate` requires an initialized destination. Tensor-wide scales and addends use ordinary
    /// array operations after load.
    MmaNvfp4 { accumulate: bool },

    /// Allocates an uninitialized F32 tensor-memory matrix with 128 or 256 rows and a power-of-two column count in
    /// `32..=512`. Each participating CTA physically owns 128 rows.
    Allocate { rows: u16, columns: u16 },

    /// Issues F16 or BF16 matrix multiplication into the third input's F32 tensor-memory reference. The first two
    /// inputs are immutable arrays shaped `[M, K]` and `[K, N]`, with `M` equal to 128 or 256. Returns a completion
    /// token reference. With `accumulate`, the destination must already be initialized and its values are added to
    /// the product.
    Mma { accumulate: bool },

    /// Associates a pending matrix product or scale copy with its completion barrier. [`Self::Wait`] publishes
    /// the destination writes.
    Commit,

    /// Waits for a committed matrix product or scale copy, publishes its writes, and consumes its completion token.
    Wait,

    /// Loads the initialized tensor-memory reference into an ordinary F32 array, waiting for native loads to finish.
    Load,

    /// Releases a tensor-memory allocation after all its outstanding operations have completed.
    Release,
}

impl Display for TmemOperation {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for TmemOperation {
    type Type = ArrayIrType;

    fn name(&self) -> &'static str {
        match self {
            Self::AllocateScales { .. } => "mosaic_gpu.tmem.allocate_scales",
            Self::CopyScales => "mosaic_gpu.tmem.copy_scales",
            Self::MmaBlockScaled { .. } => "mosaic_gpu.tmem.mma_block_scaled",
            Self::MmaNvfp4 { .. } => "mosaic_gpu.tmem.mma_nvfp4",
            Self::Allocate { .. } => "mosaic_gpu.tmem.allocate",
            Self::Mma { .. } => "mosaic_gpu.tmem.mma",
            Self::Commit => "mosaic_gpu.tmem.commit",
            Self::Wait => "mosaic_gpu.tmem.wait",
            Self::Load => "mosaic_gpu.tmem.load",
            Self::Release => "mosaic_gpu.tmem.release",
        }
    }

    fn infer_output_types(
        &self,
        inputs: &[ArrayIrType],
        regions: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        if !regions.is_empty() {
            return Err(TypeError::invalid(format!("`{}` does not accept regions", self.name())));
        }
        let count = self.base_input_count();
        if inputs.len() != count {
            return Err(TypeError::invalid(format!("`{}` requires {count} inputs", self.name())));
        }
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        match self {
            Self::AllocateScales { rows, blocks, data_type } => {
                if !matches!(data_type, DataType::F8E8M0FNU | DataType::F8E4M3FN) {
                    return Err(TypeError::invalid("tensor-memory scale storage requires F8E8M0FNU or F8E4M3FN"));
                }
                if !(32..=256).contains(rows) || rows % 32 != 0 || *blocks == 0 || *blocks > 128 {
                    return Err(TypeError::invalid(
                        "tensor-memory scales require rows divisible by 32 in [32, 256] and blocks in [1, 128]",
                    ));
                }
                Ok(vec![
                    ReferenceType::new(ArrayType::new_static(*data_type, [usize::from(*rows), usize::from(*blocks)]))
                        .into(),
                ])
            }
            Self::CopyScales => {
                let ArrayIrType::Array(source) = &inputs[0] else {
                    return Err(TypeError::invalid("tensor-memory scale copy requires an immutable array source"));
                };
                let destination = <&ReferenceType<ArrayType>>::try_from(&inputs[1])?.referent();
                if source != destination || !matches!(source.data_type(), DataType::F8E8M0FNU | DataType::F8E4M3FN) {
                    return Err(TypeError::invalid(
                        "tensor-memory scale copy requires identical F8E8M0FNU or F8E4M3FN array and reference types",
                    ));
                }
                Ok(vec![token])
            }
            Self::MmaBlockScaled { .. } | Self::MmaNvfp4 { .. } => {
                let (ArrayIrType::Array(left), ArrayIrType::Array(right)) = (&inputs[0], &inputs[1]) else {
                    return Err(TypeError::invalid(
                        "block-scaled tensor-memory multiplication requires immutable array inputs",
                    ));
                };
                let scale_left = <&ReferenceType<ArrayType>>::try_from(&inputs[2])?.referent();
                let scale_right = <&ReferenceType<ArrayType>>::try_from(&inputs[3])?.referent();
                let destination = <&ReferenceType<ArrayType>>::try_from(&inputs[4])?.referent();
                let shapes = [left, right, scale_left, scale_right, destination]
                    .map(|array| array.static_shape().map(|shape| shape.dimensions().to_vec()));
                let packed = matches!(self, Self::MmaNvfp4 { .. });
                let geometry = match &shapes {
                    [Some(left), Some(right), ..] if left.len() == 2 && right.len() == 2 => {
                        left[1].checked_mul(if packed { 2 } else { 1 }).map(|contraction| {
                            (
                                left[0],
                                contraction,
                                right[if packed { 0 } else { 1 }],
                                right[if packed { 1 } else { 0 }] == left[1],
                            )
                        })
                    }
                    _ => None,
                };
                let data_type = if packed { DataType::U8 } else { DataType::F8E4M3FN };
                let scale_type = if packed { DataType::F8E4M3FN } else { DataType::F8E8M0FNU };
                let valid = geometry.is_some_and(|(rows, contraction, columns, compatible)| {
                    compatible
                        && matches!(rows, 128 | 256)
                        && contraction > 0
                        && contraction % if packed { 64 } else { 32 } == 0
                        && (32..=256).contains(&columns)
                        && columns.is_power_of_two()
                        && shapes[2].as_deref() == Some(&[rows, contraction / if packed { 16 } else { 32 }])
                        && shapes[3].as_deref() == Some(&[columns, contraction / if packed { 16 } else { 32 }])
                        && shapes[4].as_deref() == Some(&[rows, columns])
                });
                if left.data_type() != data_type
                    || right.data_type() != data_type
                    || scale_left.data_type() != scale_type
                    || scale_right.data_type() != scale_type
                    || destination.data_type() != DataType::F32
                    || !valid
                {
                    return Err(TypeError::invalid(if packed {
                        concat!(
                            "nvfp4 tensor-memory multiplication requires packed U8 [M, K / 2] and [N, K / 2] arrays, ",
                            "F8E4M3FN block16 scales, and an F32 [M, N] destination, with M in {128, 256}, ",
                            "positive K divisible by 64, and power-of-two N in [32, 256]",
                        )
                    } else {
                        concat!(
                            "block-scaled tensor-memory multiplication requires F8E4M3FN [M, K] and [K, N] arrays, ",
                            "F8E8M0FNU block32 scales, and an F32 [M, N] destination, with M in {128, 256}, ",
                            "positive K divisible by 32, and power-of-two N in [32, 256]",
                        )
                    }));
                }
                Ok(vec![token])
            }
            Self::Allocate { rows, columns } => {
                if !matches!(*rows, 128 | 256) {
                    return Err(TypeError::invalid("tensor-memory accumulator rows must be 128 or 256"));
                }
                if !(32..=512).contains(columns) || !columns.is_power_of_two() {
                    return Err(TypeError::invalid("tensor-memory columns must be a power of two in [32, 512]"));
                }
                Ok(vec![
                    ReferenceType::new(ArrayType::new_static(
                        DataType::F32,
                        [usize::from(*rows), usize::from(*columns)],
                    ))
                    .into(),
                ])
            }
            Self::Mma { .. } => {
                let (ArrayIrType::Array(left), ArrayIrType::Array(right)) = (&inputs[0], &inputs[1]) else {
                    return Err(TypeError::invalid("tensor-memory multiplication requires immutable array inputs"));
                };
                let destination = <&ReferenceType<ArrayType>>::try_from(&inputs[2])?.referent();
                let left_shape = left.static_shape().map(|shape| shape.dimensions().to_vec());
                let right_shape = right.static_shape().map(|shape| shape.dimensions().to_vec());
                let destination_shape = destination.static_shape().map(|shape| shape.dimensions().to_vec());
                if !matches!(left.data_type(), DataType::F16 | DataType::BF16)
                    || left.data_type() != right.data_type()
                    || destination.data_type() != DataType::F32
                    || !matches!((&left_shape, &right_shape, &destination_shape),
                        (Some(left), Some(right), Some(destination))
                        if left.len() == 2 && right.len() == 2 && destination.len() == 2
                            && matches!(left[0], 128 | 256) && left[1] > 0 && left[1] % 16 == 0
                            && right[0] == left[1] && right[1] >= 32 && right[1] <= 256
                            && right[1].is_power_of_two() && destination == &[left[0], right[1]])
                {
                    return Err(TypeError::invalid(concat!(
                        "tensor-memory multiplication requires F16 or BF16 [M, K] and [K, N] arrays ",
                        "and an F32 [M, N] reference, with M in {128, 256}, positive K divisible by 16 ",
                        "and power-of-two N in [32, 256]",
                    )));
                }
                Ok(vec![token])
            }
            Self::Commit | Self::Wait => {
                if inputs[0] != token {
                    return Err(TypeError::invalid(format!("`{}` requires a completion-token reference", self.name())));
                }
                Ok(vec![])
            }
            Self::Load | Self::Release => {
                let reference = <&ReferenceType<ArrayType>>::try_from(&inputs[0])?;
                let array = reference.referent();
                if matches!(self, Self::Release)
                    && matches!(array.data_type(), DataType::F8E8M0FNU | DataType::F8E4M3FN)
                {
                    return Ok(vec![]);
                }
                if array.data_type() != DataType::F32
                    || !array.static_shape().is_some_and(|shape| {
                        let dimensions = shape.dimensions();
                        dimensions.len() == 2
                            && matches!(dimensions[0], 128 | 256)
                            && (32..=512).contains(&dimensions[1])
                            && dimensions[1].is_power_of_two()
                    })
                {
                    return Err(TypeError::invalid(
                        "tensor-memory access requires an F32 [M, columns] reference with M in {128, 256}",
                    ));
                }
                Ok(if matches!(self, Self::Load) { vec![array.clone().into()] } else { vec![] })
            }
        }
    }

    fn effects(&self) -> Cow<'_, Effects> {
        // Every variant declares one of a few fixed effect lists. Each list is built once, so that the per-input
        // descriptor queries issued by layout validation and lowering do not allocate.
        fn declare(effects: Vec<ReferenceEffect>) -> Effects {
            Effects::new(EffectClasses::NONE, effects).unwrap()
        }
        static ALLOCATE: LazyLock<Effects> =
            LazyLock::new(|| declare(vec![ReferenceEffect::Allocate { output_index: 0 }]));
        static COPY_SCALES: LazyLock<Effects> = LazyLock::new(|| {
            declare(vec![
                ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Write },
                ReferenceEffect::Allocate { output_index: 0 },
            ])
        });

        // An accumulating multiplication also reads its destination. Index the lists by `accumulate`.
        static SCALED_MMA: LazyLock<[Effects; 2]> = LazyLock::new(|| {
            [ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite].map(|mode| {
                declare(vec![
                    ReferenceEffect::Access { input_index: 2, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 3, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 4, mode },
                    ReferenceEffect::Allocate { output_index: 0 },
                ])
            })
        });
        static MMA: LazyLock<[Effects; 2]> = LazyLock::new(|| {
            [ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite].map(|mode| {
                declare(vec![
                    ReferenceEffect::Access { input_index: 2, mode },
                    ReferenceEffect::Allocate { output_index: 0 },
                ])
            })
        });
        static READ: LazyLock<Effects> = LazyLock::new(|| {
            declare(vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }])
        });
        static CONSUME: LazyLock<Effects> = LazyLock::new(|| {
            declare(vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }])
        });
        Cow::Borrowed(match self {
            Self::AllocateScales { .. } | Self::Allocate { .. } => &ALLOCATE,
            Self::CopyScales => &COPY_SCALES,
            Self::MmaBlockScaled { accumulate } | Self::MmaNvfp4 { accumulate } => {
                &SCALED_MMA[usize::from(*accumulate)]
            }
            Self::Mma { accumulate } => &MMA[usize::from(*accumulate)],
            Self::Commit | Self::Load => &READ,
            Self::Wait | Self::Release => &CONSUME,
        })
    }

    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        match self {
            Self::AllocateScales { rows, blocks, data_type } => {
                OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
                    operation.field("rows", rows)?;
                    operation.field("blocks", blocks)?;
                    operation.field("data_type", data_type)
                })
            }
            Self::Allocate { rows, columns } => OperationFormatter::new(formatter, indentation, self.name())?
                .bracketed(|operation| {
                    operation.field("rows", rows)?;
                    operation.field("columns", columns)
                }),
            Self::MmaBlockScaled { accumulate } | Self::MmaNvfp4 { accumulate } | Self::Mma { accumulate } => {
                OperationFormatter::new(formatter, indentation, self.name())?
                    .bracketed(|operation| operation.field("accumulate", accumulate))
            }
            _ => formatter.write_str(self.name()),
        }
    }
}

impl ReferenceAccessOperation for TmemOperation {
    type Transform = ArrayReferenceTransform;

    fn base_input_count(&self) -> usize {
        match self {
            Self::AllocateScales { .. } | Self::Allocate { .. } => 0,
            Self::CopyScales => 2,
            Self::MmaBlockScaled { .. } | Self::MmaNvfp4 { .. } => 5,
            Self::Mma { .. } => 3,
            _ => 1,
        }
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
        // Tensor-memory accesses take whole references, so every access has an empty path and no bindings.
        let count = self.base_input_count();
        self.effects()
            .reference_accesses()
            .any(|(index, _)| index == input_index)
            .then(|| ReferenceAccessDescriptor::new(&[], count..count))
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<Self::Transform>,
    ) -> Result<Self, ProgramError> {
        if transforms.is_empty() && self.reference_access_descriptor(input_index).is_some() {
            return Ok(*self);
        }
        Err(ProgramError::UnsupportedOperation {
            message: "tensor-memory operations require whole references".to_owned(),
        })
    }
}

impl KernelExtension for TmemOperation {
    fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        let _ = identity;
        let mut key = b"ryft-mosaic.gpu.tmem.v2\0".to_vec();
        match self {
            Self::AllocateScales { rows, blocks, data_type } => {
                key.push(6);
                key.push(match data_type {
                    DataType::F8E8M0FNU => 0,
                    DataType::F8E4M3FN => 1,
                    _ => return Err(TypeError::invalid("tensor-memory scale storage requires F8E8M0FNU or F8E4M3FN")),
                });
                key.extend_from_slice(&rows.to_le_bytes());
                key.extend_from_slice(&blocks.to_le_bytes());
            }
            Self::CopyScales => key.push(7),
            Self::MmaBlockScaled { accumulate } => key.extend_from_slice(&[8, u8::from(*accumulate)]),
            Self::MmaNvfp4 { accumulate } => key.extend_from_slice(&[9, u8::from(*accumulate)]),
            Self::Allocate { rows, columns } => {
                key.push(0);
                key.extend_from_slice(&rows.to_le_bytes());
                key.extend_from_slice(&columns.to_le_bytes());
            }
            Self::Mma { accumulate } => key.extend_from_slice(&[1, u8::from(*accumulate)]),
            Self::Commit => key.push(2),
            Self::Wait => key.push(3),
            Self::Load => key.push(4),
            Self::Release => key.push(5),
        }
        Ok(key)
    }

    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        Ok(match self {
            Self::AllocateScales { .. } | Self::Allocate { .. } => {
                KernelExtensionMemorySemantics::Allocation { output_index: 0 }
            }
            Self::CopyScales | Self::MmaBlockScaled { .. } | Self::MmaNvfp4 { .. } | Self::Mma { .. } => {
                KernelExtensionMemorySemantics::Asynchronous {
                    completion_output_index: 0,
                    protocol: TMEM_COMPLETION_PROTOCOL,
                }
            }
            Self::Commit => {
                KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol: TMEM_COMPLETION_PROTOCOL }
            }
            Self::Wait => {
                KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol: TMEM_COMPLETION_PROTOCOL }
            }
            Self::Load => KernelExtensionMemorySemantics::Synchronous,
            Self::Release => KernelExtensionMemorySemantics::Release { input_index: 0 },
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;
    use ryft_core::{Context, InstructionId, ReferenceRead, ReferenceRoot, RegionId};
    use ryft_kernels::{
        AsyncCopyOperation, Grid, KernelCallOperation, KernelDefinition, KernelError, KernelInitializationError,
        KernelOperation, KernelParameter, KernelParameterAccess, ScratchOperation, WaitOperation,
    };

    use crate::kernels::gpu::operations::GpuOperation;

    use super::*;

    /// Stages a matrix product with explicit completion and lifetime operations to exercise the kernel verifier.
    fn product_with_steps(steps: &[TmemOperation]) -> Result<KernelDefinition<GpuOperation>, KernelError> {
        let parameters = [[128, 16], [16, 32]].map(|shape| {
            KernelParameter::whole_array(ArrayType::new_static(DataType::F16, shape), KernelParameterAccess::ReadOnly)
                .unwrap()
        });
        let operation = KernelCallOperation::new(Grid::empty(), parameters.into())?;
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32 };
            let allocation =
                context.bind(KernelOperation::Extension(GpuOperation::Tmem(allocate)), vec![], &[])?.remove(0);
            let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Mma { accumulate: false }));
            let token = context.bind(operation, vec![], &[left, right, allocation.clone()])?.remove(0);
            for &step in steps {
                let input = match step {
                    TmemOperation::Commit | TmemOperation::Wait => &token,
                    TmemOperation::Release | TmemOperation::Load => &allocation,
                    _ => panic!("expected an operation on the token or its destination"),
                };
                context.bind(
                    KernelOperation::Extension(GpuOperation::Tmem(step)),
                    vec![],
                    std::slice::from_ref(input),
                )?;
            }
            Ok(())
        })
    }

    #[test]
    fn test_tmem_operation() {
        let allocate = TmemOperation::Allocate { rows: 128, columns: 32 };
        let different = TmemOperation::Allocate { rows: 128, columns: 64 };
        assert_eq!(allocate.to_string(), "mosaic_gpu.tmem.allocate [rows=128, columns=32]");
        assert_eq!(format!("{allocate:?}"), "Allocate { rows: 128, columns: 32 }");
        assert_eq!(allocate, TmemOperation::Allocate { rows: 128, columns: 32 });
        assert_ne!(allocate, different);
        let values = HashMap::from([(allocate, 1), (different, 2)]);
        assert_eq!(values[&TmemOperation::Allocate { rows: 128, columns: 32 }], 1);
    }

    #[test]
    fn test_tmem_operation_type_inference() {
        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [128, 32])));
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        assert_eq!(
            TmemOperation::Allocate { rows: 128, columns: 32 }.infer_output_types(&[], &[]),
            Ok(vec![destination.clone()]),
        );

        let inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [128, 16])),
            ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [16, 32])),
            destination.clone(),
        ];
        assert_eq!(TmemOperation::Mma { accumulate: false }.infer_output_types(&inputs, &[]), Ok(vec![token.clone()]));
        assert_eq!(TmemOperation::Mma { accumulate: true }.infer_output_types(&inputs, &[]), Ok(vec![token.clone()]));
        assert_eq!(TmemOperation::Commit.infer_output_types(std::slice::from_ref(&token), &[]), Ok(vec![]));
        assert_eq!(TmemOperation::Wait.infer_output_types(&[token], &[]), Ok(vec![]));
        assert_eq!(
            TmemOperation::Load.infer_output_types(std::slice::from_ref(&destination), &[]),
            Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::F32, [128, 32]))]),
        );
        assert_eq!(TmemOperation::Release.infer_output_types(&[destination], &[]), Ok(vec![]));

        assert_eq!(
            TmemOperation::Allocate { rows: 128, columns: 48 }.infer_output_types(&[], &[]),
            Err(TypeError::invalid("tensor-memory columns must be a power of two in [32, 512]")),
        );
        assert_eq!(
            TmemOperation::Wait.infer_output_types(&inputs[..1], &[]),
            Err(TypeError::invalid("`mosaic_gpu.tmem.wait` requires a completion-token reference")),
        );
    }

    #[test]
    fn test_tmem_operation_type_inference_scales() {
        let scale_left = ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]);
        let scale_right = ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]);
        let allocation = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU };
        assert_eq!(allocation.infer_output_types(&[], &[]), Ok(vec![ReferenceType::new(scale_left.clone()).into()]));
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        assert_eq!(
            TmemOperation::CopyScales
                .infer_output_types(&[scale_left.clone().into(), ReferenceType::new(scale_left.clone()).into()], &[]),
            Ok(vec![token.clone()]),
        );

        let mut inputs = [
            ArrayType::new_static(DataType::F8E4M3FN, [128, 32]).into(),
            ArrayType::new_static(DataType::F8E4M3FN, [32, 32]).into(),
            ReferenceType::new(scale_left).into(),
            ReferenceType::new(scale_right.clone()).into(),
            ReferenceType::new(ArrayType::new_static(DataType::F32, [128, 32])).into(),
        ];
        assert_eq!(
            TmemOperation::MmaBlockScaled { accumulate: false }.infer_output_types(&inputs, &[]),
            Ok(vec![token]),
        );
        inputs[3] = ReferenceType::new(ArrayType::new_static(DataType::F8E4M3FN, [32, 1])).into();
        assert_eq!(
            TmemOperation::MmaBlockScaled { accumulate: false }.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid(concat!(
                "block-scaled tensor-memory multiplication requires F8E4M3FN [M, K] and [K, N] arrays, ",
                "F8E8M0FNU block32 scales, and an F32 [M, N] destination, with M in {128, 256}, ",
                "positive K divisible by 32, and power-of-two N in [32, 256]",
            ))),
        );
        assert_eq!(
            TmemOperation::Release.infer_output_types(&[ReferenceType::new(scale_right).into()], &[]),
            Ok(vec![]),
        );
    }

    #[test]
    fn test_tmem_operation_type_inference_nvfp4() {
        let allocation = TmemOperation::AllocateScales { rows: 128, blocks: 8, data_type: DataType::F8E4M3FN };
        assert_eq!(
            allocation.infer_output_types(&[], &[]),
            Ok(vec![ReferenceType::new(ArrayType::new_static(DataType::F8E4M3FN, [128, 8])).into()]),
        );
        let signed = ArrayType::new_static(DataType::F8E4M3FN, [128, 8]);
        assert_eq!(
            TmemOperation::CopyScales
                .infer_output_types(&[signed.clone().into(), ReferenceType::new(signed.clone()).into()], &[]),
            Ok(vec![ReferenceType::new(ArrayType::scalar(DataType::Token)).into()]),
        );
        let unsigned = ReferenceType::new(ArrayType::new_static(DataType::F8E8M0FNU, [128, 8]));
        assert_eq!(
            TmemOperation::CopyScales.infer_output_types(&[signed.into(), unsigned.into()], &[]),
            Err(TypeError::invalid(
                "tensor-memory scale copy requires identical F8E8M0FNU or F8E4M3FN array and reference types",
            )),
        );

        let mut inputs = [
            ArrayType::new_static(DataType::U8, [128, 64]).into(),
            ArrayType::new_static(DataType::U8, [32, 64]).into(),
            ReferenceType::new(ArrayType::new_static(DataType::F8E4M3FN, [128, 8])).into(),
            ReferenceType::new(ArrayType::new_static(DataType::F8E4M3FN, [32, 8])).into(),
            ReferenceType::new(ArrayType::new_static(DataType::F32, [128, 32])).into(),
        ];
        let operation = TmemOperation::MmaNvfp4 { accumulate: true };
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Ok(vec![ReferenceType::new(ArrayType::scalar(DataType::Token)).into()]),
        );
        let diagnostic = concat!(
            "nvfp4 tensor-memory multiplication requires packed U8 [M, K / 2] and [N, K / 2] arrays, ",
            "F8E4M3FN block16 scales, and an F32 [M, N] destination, with M in {128, 256}, ",
            "positive K divisible by 64, and power-of-two N in [32, 256]",
        );
        inputs[1] = ArrayType::new_static(DataType::U8, [64, 32]).into();
        assert_eq!(operation.infer_output_types(&inputs, &[]), Err(TypeError::invalid(diagnostic)));
        inputs[1] = ArrayType::new_static(DataType::U8, [32, 64]).into();
        inputs[3] = ReferenceType::new(ArrayType::new_static(DataType::F8E8M0FNU, [32, 8])).into();
        assert_eq!(operation.infer_output_types(&inputs, &[]), Err(TypeError::invalid(diagnostic)));
    }

    #[test]
    fn test_tmem_operation_effects() {
        for (accumulate, mode) in [(false, ReferenceAccessMode::Write), (true, ReferenceAccessMode::ReadWrite)] {
            let scaled = [
                ReferenceEffect::Access { input_index: 2, mode: ReferenceAccessMode::Read },
                ReferenceEffect::Access { input_index: 3, mode: ReferenceAccessMode::Read },
                ReferenceEffect::Access { input_index: 4, mode },
                ReferenceEffect::Allocate { output_index: 0 },
            ];
            assert_eq!(TmemOperation::MmaBlockScaled { accumulate }.effects().reference_effects(), &scaled);
            assert_eq!(TmemOperation::MmaNvfp4 { accumulate }.effects().reference_effects(), &scaled);
            assert_eq!(
                TmemOperation::Mma { accumulate }.effects().reference_effects(),
                &[ReferenceEffect::Access { input_index: 2, mode }, ReferenceEffect::Allocate { output_index: 0 }],
            );
        }
    }

    #[test]
    fn test_tmem_operation_semantic_key() {
        let unsigned = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU };
        let signed = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E4M3FN };
        let cases: &[(TmemOperation, &[u8])] = &[
            (unsigned, &[6, 0, 128, 0, 1, 0]),
            (signed, &[6, 1, 128, 0, 1, 0]),
            (
                TmemOperation::AllocateScales { rows: 256, blocks: 2, data_type: DataType::F8E8M0FNU },
                &[6, 0, 0, 1, 2, 0],
            ),
            (TmemOperation::CopyScales, &[7]),
            (TmemOperation::MmaBlockScaled { accumulate: false }, &[8, 0]),
            (TmemOperation::MmaBlockScaled { accumulate: true }, &[8, 1]),
            (TmemOperation::MmaNvfp4 { accumulate: false }, &[9, 0]),
            (TmemOperation::MmaNvfp4 { accumulate: true }, &[9, 1]),
            (TmemOperation::Allocate { rows: 128, columns: 32 }, &[0, 128, 0, 32, 0]),
            (TmemOperation::Allocate { rows: 256, columns: 512 }, &[0, 0, 1, 0, 2]),
            (TmemOperation::Mma { accumulate: false }, &[1, 0]),
            (TmemOperation::Mma { accumulate: true }, &[1, 1]),
            (TmemOperation::Commit, &[2]),
            (TmemOperation::Wait, &[3]),
            (TmemOperation::Load, &[4]),
            (TmemOperation::Release, &[5]),
        ];
        for &(operation, payload) in cases {
            let expected = [b"ryft-mosaic.gpu.tmem.v2\0".as_slice(), payload].concat();
            assert_eq!(operation.semantic_key(&mut |_| 0), Ok(expected));
        }
    }

    #[test]
    fn test_tmem_operation_memory_semantics() {
        let protocol = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").with_required_commit();
        let allocation = KernelExtensionMemorySemantics::Allocation { output_index: 0 };
        let asynchronous = KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol };
        for (operation, expected) in [
            (TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU }, allocation),
            (TmemOperation::CopyScales, asynchronous),
            (TmemOperation::MmaBlockScaled { accumulate: false }, asynchronous),
            (TmemOperation::MmaNvfp4 { accumulate: false }, asynchronous),
            (TmemOperation::Allocate { rows: 128, columns: 64 }, allocation),
            (TmemOperation::Mma { accumulate: true }, asynchronous),
            (TmemOperation::Commit, KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }),
            (TmemOperation::Wait, KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol }),
            (TmemOperation::Load, KernelExtensionMemorySemantics::Synchronous),
            (TmemOperation::Release, KernelExtensionMemorySemantics::Release { input_index: 0 }),
        ] {
            assert_eq!(operation.memory_semantics(), Ok(expected));
            assert_eq!(GpuOperation::Tmem(operation).memory_semantics(), Ok(expected));
        }
        assert_eq!(GpuOperation::Tmem(TmemOperation::Commit).replay_cost(), None);
    }

    #[test]
    fn test_tmem_operation_memory_semantics_validates_completion_sequences() {
        // Starts either a tensor memory scale copy or a portable copy into scratch storage, and then applies each of
        // `completions` to its token.
        let definition = |scales: bool, completions: &[TmemOperation], portable_wait: bool| {
            let r#type = if scales {
                ArrayType::new_static(DataType::F8E8M0FNU, [128, 1])
            } else {
                ArrayType::new_static(DataType::I32, [4])
            };
            let operation = KernelCallOperation::new(
                Grid::empty(),
                vec![KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap()],
            )
            .unwrap();
            KernelDefinition::<GpuOperation>::trace(operation, |(references, _)| {
                let context = references[0].context();
                let token = if scales {
                    let source = references[0].read()?;
                    let allocation =
                        TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU };
                    let destination = context
                        .bind(KernelOperation::Extension(GpuOperation::Tmem(allocation)), vec![], &[])?
                        .remove(0);
                    let copy = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::CopyScales));
                    context.bind(copy, vec![], &[source, destination])?.remove(0)
                } else {
                    let scratch = KernelOperation::Scratch(ScratchOperation::new(r#type, 16).unwrap());
                    let destination = context.bind(scratch, vec![], &[])?.remove(0);
                    let copy = KernelOperation::AsyncCopy(AsyncCopyOperation::new());
                    context.bind(copy, vec![], &[references[0].clone(), destination])?.remove(0)
                };
                for &completion in completions {
                    let completion = KernelOperation::Extension(GpuOperation::Tmem(completion));
                    context.bind(completion, vec![], std::slice::from_ref(&token))?;
                }
                if portable_wait {
                    context.bind(KernelOperation::Wait(WaitOperation), vec![], &[token])?;
                }
                Ok(())
            })
            .unwrap()
        };
        let verify = |definition: &KernelDefinition<GpuOperation>| definition.verify().map(|_| ());
        let region = RegionId::new(0);
        let incompatible = |instruction, token| KernelInitializationError::IncompatibleCompletion {
            instruction: InstructionId::new(region, instruction),
            token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, token), output_index: 0 },
        };
        assert_eq!(verify(&definition(true, &[TmemOperation::Commit, TmemOperation::Wait], false)), Ok(()));
        assert_eq!(verify(&definition(true, &[TmemOperation::Wait], false)), Err(incompatible(3, 2)));
        assert_eq!(
            verify(&definition(true, &[TmemOperation::Commit, TmemOperation::Commit, TmemOperation::Wait], false)),
            Err(incompatible(4, 2)),
        );
        assert_eq!(verify(&definition(true, &[TmemOperation::Commit], true)), Err(incompatible(4, 2)));
        assert_eq!(verify(&definition(false, &[], true)), Ok(()));
        assert_eq!(
            verify(&definition(false, &[TmemOperation::Commit, TmemOperation::Wait], false)),
            Err(incompatible(2, 1)),
        );
        assert_eq!(verify(&definition(false, &[TmemOperation::Wait], false)), Err(incompatible(2, 1)));
    }

    #[test]
    fn test_tmem_operation_memory_semantics_matrix_lifetime() {
        let region = RegionId::new(0);
        let token = ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 };
        let wait = TmemOperation::Wait;
        let commit = TmemOperation::Commit;
        let load = TmemOperation::Load;
        let release = TmemOperation::Release;
        assert_eq!(
            product_with_steps(&[commit]).unwrap().verify().unwrap_err(),
            KernelInitializationError::UnwaitedCopy { token },
        );
        assert_eq!(
            product_with_steps(&[commit, load, wait, release]).unwrap().verify().unwrap_err(),
            KernelInitializationError::PendingCopyAccess { instruction: InstructionId::new(region, 5), token },
        );
        assert_eq!(
            product_with_steps(&[commit, release, wait]).unwrap().verify().unwrap_err(),
            KernelInitializationError::PendingCopyAccess { instruction: InstructionId::new(region, 5), token },
        );
        assert_eq!(
            product_with_steps(&[commit, wait, wait]).unwrap_err(),
            KernelError::Program(ProgramError::MalformedProgram(
                "`mosaic_gpu.tmem.wait` consumes a reference whose alias family `mosaic_gpu.tmem.wait` already consumed"
                    .to_owned(),
            )),
        );
        assert_eq!(
            product_with_steps(&[commit, wait, release, load]).unwrap_err(),
            KernelError::Program(ProgramError::MalformedProgram(
                "`mosaic_gpu.tmem.load` reads a reference whose alias family `mosaic_gpu.tmem.release` already consumed"
                    .to_owned(),
            )),
        );
    }
}
