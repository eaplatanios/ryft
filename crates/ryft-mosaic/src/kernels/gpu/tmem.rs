//! Tensor memory allocation, matrix products and completion on Blackwell GPUs.
//!
//! Each [`TmemOperation`] declares reference effects for validation. An allocation starts uninitialized. A store writes
//! the entire allocation synchronously. A copy or product reserves its destination and any input references until the
//! kernel commits and waits for its token. The wait publishes the writes so the next product can accumulate into the
//! same destination. Loading an accumulator yields an immutable array that remains valid after release.
//!
//! The [`KernelExtension`] implementation supplies this completion protocol to the kernel verifier. The Mosaic compiler
//! separately checks physical placement and the available tensor memory.

use std::borrow::Cow;
use std::fmt::{Display, Formatter};
use std::sync::LazyLock;

use ryft_core::{
    ArrayIrType, ArrayReferenceTransform, ArrayType, DataType, DimensionVariable, EffectClasses, Effects, Operation,
    OperationFormatter, ProgramError, ReferenceAccessDescriptor, ReferenceAccessMode, ReferenceAccessOperation,
    ReferenceEffect, ReferenceType, RegionInterface, TypeError,
};
use ryft_kernels::{KernelExtension, KernelExtensionCompletionProtocol, KernelExtensionMemorySemantics};

/// One step in the lifetime of a tensor memory allocation on datacenter Blackwell GPUs.
///
/// Tensor memory uses canonical reference types for logical contents and lifetime analysis. [`Self::Allocate`],
/// [`Self::AllocateInput`] and [`Self::AllocateScales`] establish physical placement. An ordinary array or scratch
/// reference cannot replace that allocation. An accumulator or left-hand side input has 128 rows for one CTA or 256
/// rows for two cooperating CTAs. Native target admission checks that the launch geometry supports these rows.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TmemOperation {
    /// Allocates an uninitialized `F32` accumulator. Each participating CTA owns 128 rows.
    Allocate {
        /// Number of rows across all participating CTAs, either 128 or 256.
        rows: u16,

        /// Number of columns, a power of two from 32 through 512.
        columns: u16,
    },

    /// Allocates an uninitialized left-hand side input for [`Self::MmaFromTmem`]. Each physical column holds two
    /// consecutive elements of each row. Use [`Self::Store`] to initialize the allocation.
    AllocateInput {
        /// Number of rows across all participating CTAs, either 128 or 256.
        rows: u16,

        /// Number of logical columns, a power of two from 32 through 1,024.
        columns: u16,

        /// Element type of both product inputs, either `F16` or `BF16`.
        data_type: DataType,
    },

    /// Allocates uninitialized block scales. Scale magnitudes and any sign storage belong to the same reference and
    /// become initialized together after a copy wait.
    AllocateScales {
        /// Number of logical rows, a multiple of 32 from 32 through 256.
        rows: u16,

        /// Number of scales in each logical row, from 1 through 128.
        blocks: u16,

        /// Scale representation, either `F8E8M0FNU` for `MXFP8` or signed `F8E4M3FN` for `NVFP4`.
        data_type: DataType,
    },

    /// Copies an immutable scale array into the second input's allocation of the same type, returning a completion
    /// token. The compiler stores `F8E4M3FN` signs separately from their magnitudes and pads both arrays with zeros
    /// outside the logical scale array. [`Self::Commit`] and [`Self::Wait`] publish the signs and magnitudes together.
    CopyScales,

    /// Issues `F16` or `BF16` matrix multiplication into the third input's `F32` tensor memory reference. The first two
    /// inputs are immutable arrays shaped `[M, K]` and `[K, N]`. Their element types must agree. `M` is 128 or 256, `K`
    /// is a positive multiple of 16 and `N` is a power of two from 32 through 256. Returns a completion token.
    Mma {
        /// Whether to add the product to an initialized destination instead of replacing its contents.
        accumulate: bool,
    },

    /// Issues [`Self::Mma`] with the left-hand side input in tensor memory. Pass an initialized [`Self::AllocateInput`]
    /// reference and an immutable array for the right-hand side input. The token reserves both the input reference and
    /// the destination until [`Self::Wait`].
    MmaFromTmem {
        /// Whether to add the product to an initialized destination instead of replacing its contents.
        accumulate: bool,
    },

    /// Issues `MXFP8` matrix multiplication using `F8E4M3FN` inputs of shapes `[M, K]` and `[K, N]`, `F8E8M0FNU` scales
    /// of shapes `[M, K / 32]` and `[N, K / 32]`, and an `F32` destination of shape `[M, N]`. Each scale covers 32
    /// consecutive contraction elements. `M` is 128 or 256, `N` is a power of two from 32 through 256, and `K` is
    /// positive and divisible by 32. Native multiplication and `F32` accumulation define rounding, without prescaling
    /// to `BF16` or falling back to scalar arithmetic.
    MmaBlockScaled {
        /// Whether to add the product to an initialized destination instead of replacing its contents.
        accumulate: bool,
    },

    /// Multiplies packed `E2M1` matrices using signed `F8E4M3FN` scales. The `U8` arrays have shapes `[M, K / 2]` and
    /// `[N, K / 2]`, the scale references have shapes `[M, K / 16]` and `[N, K / 16]`, and the `F32` destination has
    /// shape `[M, N]`. Each scale covers 16 contraction elements. `M` is 128 or 256, `N` is a power of two from 32
    /// through 256, and `K` is positive and divisible by 64.
    ///
    /// The low nibble stores the earlier contraction element. Negative scale signs move into the packed inputs without
    /// changing their magnitude. Native multiplication and `F32` accumulation define rounding. Apply tensor scales and
    /// addends with ordinary array operations after loading the result.
    MmaNvfp4 {
        /// Whether to add the product to an initialized destination instead of replacing its contents.
        accumulate: bool,
    },

    /// Associates a pending matrix product or scale copy with its completion barrier. [`Self::Wait`] publishes the
    /// destination writes.
    Commit,

    /// Waits for a committed matrix product or scale copy, publishes its writes, and consumes its completion token.
    Wait,

    /// Loads the initialized tensor memory reference into an ordinary `F32` array, waiting for native loads to finish.
    Load,

    /// Stores an immutable array into the second input's matching accumulator or left-hand side input. The entire write
    /// completes before the next operation, so the allocation can immediately participate in a product.
    Store,

    /// Releases a tensor memory allocation after all its outstanding operations have completed.
    Release,
}

impl Display for TmemOperation {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for TmemOperation {
    type Type = ArrayIrType;

    fn name(&self) -> &'static str {
        match self {
            Self::Allocate { .. } => "mosaic_gpu.tmem.allocate",
            Self::AllocateInput { .. } => "mosaic_gpu.tmem.allocate_input",
            Self::AllocateScales { .. } => "mosaic_gpu.tmem.allocate_scales",
            Self::CopyScales => "mosaic_gpu.tmem.copy_scales",
            Self::Mma { .. } => "mosaic_gpu.tmem.mma",
            Self::MmaFromTmem { .. } => "mosaic_gpu.tmem.mma_from_tmem",
            Self::MmaBlockScaled { .. } => "mosaic_gpu.tmem.mma_block_scaled",
            Self::MmaNvfp4 { .. } => "mosaic_gpu.tmem.mma_nvfp4",
            Self::Commit => "mosaic_gpu.tmem.commit",
            Self::Wait => "mosaic_gpu.tmem.wait",
            Self::Load => "mosaic_gpu.tmem.load",
            Self::Store => "mosaic_gpu.tmem.store",
            Self::Release => "mosaic_gpu.tmem.release",
        }
    }

    fn infer_output_types(
        &self,
        inputs: &[ArrayIrType],
        regions: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        /// Checks the logical shape before packing two elements into each tensor memory column.
        fn validate_input(array: &ArrayType) -> Result<(), TypeError> {
            if !matches!(array.data_type(), DataType::F16 | DataType::BF16)
                || !matrix_shape(array).is_some_and(|[rows, columns]| {
                    matches!(rows, 128 | 256) && (32..=1024).contains(&columns) && columns.is_power_of_two()
                })
            {
                return Err(TypeError::invalid(
                    "tensor memory input requires `f16` or `bf16` with 128 or 256 rows and a column count that is a \
                     power of two in `[32, 1024]`",
                ));
            }

            Ok(())
        }

        if !regions.is_empty() {
            return Err(TypeError::invalid(format!("`{}` does not accept regions", self.name())));
        }

        let count = self.base_input_count();
        if inputs.len() != count {
            return Err(TypeError::invalid(format!("`{}` requires {count} inputs", self.name())));
        }

        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        match self {
            Self::Allocate { rows, columns } => {
                if !matches!(*rows, 128 | 256) {
                    return Err(TypeError::invalid("tensor memory accumulator rows must be 128 or 256"));
                }

                if !(32..=512).contains(columns) || !columns.is_power_of_two() {
                    return Err(TypeError::invalid("tensor memory columns must be a power of two in `[32, 512]`"));
                }

                let shape = [usize::from(*rows), usize::from(*columns)];
                Ok(vec![ReferenceType::new(ArrayType::new_static(DataType::F32, shape)).into()])
            }
            Self::AllocateInput { rows, columns, data_type } => {
                let array = ArrayType::new_static(*data_type, [usize::from(*rows), usize::from(*columns)]);
                validate_input(&array)?;
                Ok(vec![ReferenceType::new(array).into()])
            }
            Self::AllocateScales { rows, blocks, data_type } => {
                if !matches!(data_type, DataType::F8E8M0FNU | DataType::F8E4M3FN) {
                    return Err(TypeError::invalid("tensor memory scales require `f8e8m0fnu` or `f8e4m3fn`"));
                }

                if !(32..=256).contains(rows) || rows % 32 != 0 || *blocks == 0 || *blocks > 128 {
                    return Err(TypeError::invalid(
                        "tensor memory scales require `rows` divisible by 32 in `[32, 256]` and `blocks` in `[1, 128]`",
                    ));
                }

                let shape = [usize::from(*rows), usize::from(*blocks)];
                Ok(vec![ReferenceType::new(ArrayType::new_static(*data_type, shape)).into()])
            }
            Self::CopyScales => {
                let ArrayIrType::Array(source) = &inputs[0] else {
                    return Err(TypeError::invalid("tensor memory scale copy requires an immutable array source"));
                };

                let destination = <&ReferenceType<ArrayType>>::try_from(&inputs[1])?.referent();
                if source != destination || !matches!(source.data_type(), DataType::F8E8M0FNU | DataType::F8E4M3FN) {
                    return Err(TypeError::invalid(
                        "scale copy requires matching `f8e8m0fnu` or `f8e4m3fn` source and destination types",
                    ));
                }

                Ok(vec![token])
            }
            Self::Mma { .. } | Self::MmaFromTmem { .. } => {
                let (left, right) = match (self, &inputs[0], &inputs[1]) {
                    (Self::Mma { .. }, ArrayIrType::Array(left), ArrayIrType::Array(right)) => (left, right),
                    (Self::MmaFromTmem { .. }, ArrayIrType::Reference(left), ArrayIrType::Array(right)) => {
                        validate_input(left.referent())?;
                        (left.referent(), right)
                    }
                    (Self::MmaFromTmem { .. }, ..) => {
                        return Err(TypeError::invalid(
                            "`mosaic_gpu.tmem.mma_from_tmem` requires a left reference and an immutable right array",
                        ));
                    }
                    _ => {
                        return Err(TypeError::invalid("tensor memory multiplication requires immutable array inputs"));
                    }
                };

                let destination = <&ReferenceType<ArrayType>>::try_from(&inputs[2])?.referent();
                let valid = matches!(
                    (matrix_shape(left), matrix_shape(right)),
                    (Some([rows, contraction]), Some([width, columns]))
                        if matches!(rows, 128 | 256)
                            && contraction > 0
                            && contraction.is_multiple_of(16)
                            && width == contraction
                            && (32..=256).contains(&columns)
                            && columns.is_power_of_two()
                            && matrix_shape(destination) == Some([rows, columns]),
                );

                if !matches!(left.data_type(), DataType::F16 | DataType::BF16)
                    || left.data_type() != right.data_type()
                    || destination.data_type() != DataType::F32
                    || !valid
                {
                    return Err(TypeError::invalid(if matches!(self, Self::MmaFromTmem { .. }) {
                        "`mosaic_gpu.tmem.mma_from_tmem` requires matching input element types and shapes `[M, K]` \
                         and `[K, N]` and an `f32` destination `[M, N]`, with `N` a power of two in `[32, 256]`"
                    } else {
                        concat!(
                            "tensor memory multiplication requires `f16` or `bf16` arrays of shape `[M, K]` and ",
                            "`[K, N]` and an `f32` reference `[M, N]`, with `M` in `{128, 256}`, positive `K` ",
                            "divisible by 16 and `N` a power of two in `[32, 256]`",
                        )
                    }));
                }

                Ok(vec![token])
            }
            Self::MmaBlockScaled { .. } | Self::MmaNvfp4 { .. } => {
                let (ArrayIrType::Array(left), ArrayIrType::Array(right)) = (&inputs[0], &inputs[1]) else {
                    return Err(TypeError::invalid(
                        "tensor memory multiplication with block scales requires immutable array inputs",
                    ));
                };

                let scale_left = <&ReferenceType<ArrayType>>::try_from(&inputs[2])?.referent();
                let scale_right = <&ReferenceType<ArrayType>>::try_from(&inputs[3])?.referent();
                let destination = <&ReferenceType<ArrayType>>::try_from(&inputs[4])?.referent();

                let packed = matches!(self, Self::MmaNvfp4 { .. });
                let shape = block_scaled_shape(left, right, scale_left, scale_right, packed);
                if destination.data_type() != DataType::F32
                    || !shape.is_some_and(|shape| shape[1] <= 256 && matrix_shape(destination) == Some(shape))
                {
                    return Err(TypeError::invalid(if packed {
                        concat!(
                            "`mosaic_gpu.tmem.mma_nvfp4` requires packed `u8` arrays `[M, K / 2]` and `[N, K / 2]`, ",
                            "`f8e4m3fn` scales per 16 elements and an `f32` destination `[M, N]`, with ",
                            "`M` in `{128, 256}`, positive `K` divisible by 64 and `N` a power of two in `[32, 256]`",
                        )
                    } else {
                        concat!(
                            "`mosaic_gpu.tmem.mma_block_scaled` requires `f8e4m3fn` arrays `[M, K]` and `[K, N]`, ",
                            "`f8e8m0fnu` scales per 32 elements and an `f32` destination `[M, N]`, with ",
                            "`M` in `{128, 256}`, positive `K` divisible by 32 and `N` a power of two in `[32, 256]`",
                        )
                    }));
                }

                Ok(vec![token])
            }
            Self::Commit | Self::Wait => {
                if inputs[0] != token {
                    return Err(TypeError::invalid(format!("`{}` requires a completion token reference", self.name())));
                }
                Ok(vec![])
            }
            Self::Load | Self::Store | Self::Release => {
                let reference = <&ReferenceType<ArrayType>>::try_from(&inputs[count - 1])?;
                let array = reference.referent();

                if matches!(self, Self::Store) && !matches!(&inputs[0], ArrayIrType::Array(source) if source == array) {
                    return Err(TypeError::invalid("tensor memory store requires a matching immutable array source"));
                }

                if !matches!(self, Self::Load) && matches!(array.data_type(), DataType::F16 | DataType::BF16) {
                    validate_input(array)?;
                    return Ok(vec![]);
                }

                if !matches!(self, Self::Load) && matches!(array.data_type(), DataType::F8E8M0FNU | DataType::F8E4M3FN)
                {
                    if matches!(self, Self::Store) {
                        return Err(TypeError::invalid(format!(
                            "use `{}` to write tensor memory scales",
                            Self::CopyScales.name(),
                        )));
                    }
                    return Ok(vec![]);
                }

                if array.data_type() != DataType::F32
                    || !matrix_shape(array).is_some_and(|[rows, columns]| {
                        matches!(rows, 128 | 256) && (32..=512).contains(&columns) && columns.is_power_of_two()
                    })
                {
                    return Err(TypeError::invalid(
                        "tensor memory access requires an `f32` accumulator with 128 or 256 rows and a column \
                         count that is a power of two in `[32, 512]`",
                    ));
                }

                Ok(if matches!(self, Self::Load) { vec![array.clone().into()] } else { vec![] })
            }
        }
    }

    fn effects(&self) -> Cow<'_, Effects> {
        /// Declares only the reference effects of a tensor memory operation.
        fn declare(effects: Vec<ReferenceEffect>) -> Effects {
            Effects::new(EffectClasses::NONE, effects).unwrap()
        }

        // Build each effect list once so layout validation and lowering can query the descriptor of each input
        // without allocating.
        static ALLOCATE: LazyLock<Effects> =
            LazyLock::new(|| declare(vec![ReferenceEffect::Allocate { output_index: 0 }]));

        static COPY_SCALES: LazyLock<Effects> = LazyLock::new(|| {
            declare(vec![
                ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Write },
                ReferenceEffect::Allocate { output_index: 0 },
            ])
        });

        // An accumulating multiplication also reads its destination. Index the lists by `accumulate`.
        static MMA: LazyLock<[Effects; 2]> = LazyLock::new(|| {
            [ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite].map(|mode| {
                declare(vec![
                    ReferenceEffect::Access { input_index: 2, mode },
                    ReferenceEffect::Allocate { output_index: 0 },
                ])
            })
        });

        static MMA_FROM_TMEM: LazyLock<[Effects; 2]> = LazyLock::new(|| {
            [ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite].map(|mode| {
                declare(vec![
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 2, mode },
                    ReferenceEffect::Allocate { output_index: 0 },
                ])
            })
        });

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

        static READ: LazyLock<Effects> = LazyLock::new(|| {
            declare(vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }])
        });

        static STORE: LazyLock<Effects> = LazyLock::new(|| {
            declare(vec![ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Write }])
        });

        static CONSUME: LazyLock<Effects> = LazyLock::new(|| {
            declare(vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }])
        });

        Cow::Borrowed(match self {
            Self::Allocate { .. } | Self::AllocateInput { .. } | Self::AllocateScales { .. } => &ALLOCATE,
            Self::CopyScales => &COPY_SCALES,
            Self::Mma { accumulate } => &MMA[usize::from(*accumulate)],
            Self::MmaFromTmem { accumulate } => &MMA_FROM_TMEM[usize::from(*accumulate)],
            Self::MmaBlockScaled { accumulate } | Self::MmaNvfp4 { accumulate } => {
                &SCALED_MMA[usize::from(*accumulate)]
            }
            Self::Commit | Self::Load => &READ,
            Self::Store => &STORE,
            Self::Wait | Self::Release => &CONSUME,
        })
    }

    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        match self {
            Self::Allocate { rows, columns } | Self::AllocateInput { rows, columns, .. } => {
                OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
                    operation.field("rows", rows)?;
                    operation.field("columns", columns)?;
                    if let Self::AllocateInput { data_type, .. } = self {
                        operation.field("data_type", data_type)?;
                    }
                    Ok(())
                })
            }
            Self::AllocateScales { rows, blocks, data_type } => {
                OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
                    operation.field("rows", rows)?;
                    operation.field("blocks", blocks)?;
                    operation.field("data_type", data_type)
                })
            }
            Self::Mma { accumulate }
            | Self::MmaFromTmem { accumulate }
            | Self::MmaBlockScaled { accumulate }
            | Self::MmaNvfp4 { accumulate } => OperationFormatter::new(formatter, indentation, self.name())?
                .bracketed(|operation| operation.field("accumulate", accumulate)),
            Self::CopyScales | Self::Commit | Self::Wait | Self::Load | Self::Store | Self::Release => {
                formatter.write_str(self.name())
            }
        }
    }
}

impl ReferenceAccessOperation for TmemOperation {
    type Transform = ArrayReferenceTransform;

    fn base_input_count(&self) -> usize {
        match self {
            Self::Allocate { .. } | Self::AllocateInput { .. } | Self::AllocateScales { .. } => 0,
            Self::CopyScales | Self::Store => 2,
            Self::Mma { .. } | Self::MmaFromTmem { .. } => 3,
            Self::MmaBlockScaled { .. } | Self::MmaNvfp4 { .. } => 5,
            Self::Commit | Self::Wait | Self::Load | Self::Release => 1,
        }
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
        // Tensor memory accesses take whole references, so every access has an empty path and no bindings.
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
            message: "tensor memory operations require whole references".to_owned(),
        })
    }
}

impl KernelExtension for TmemOperation {
    fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        let _ = identity;

        // Operation tags are part of the kernel key and independent of enum declaration order.
        let mut key = b"ryft-mosaic.gpu.tmem.v1\0".to_vec();
        match self {
            Self::Allocate { rows, columns } => {
                key.push(0);
                key.extend_from_slice(&rows.to_le_bytes());
                key.extend_from_slice(&columns.to_le_bytes());
            }
            Self::AllocateInput { rows, columns, data_type } => {
                key.push(10);
                key.push(match data_type {
                    DataType::F16 => 0,
                    DataType::BF16 => 1,
                    _ => return Err(TypeError::invalid("tensor memory input requires `f16` or `bf16`")),
                });
                key.extend_from_slice(&rows.to_le_bytes());
                key.extend_from_slice(&columns.to_le_bytes());
            }
            Self::AllocateScales { rows, blocks, data_type } => {
                key.push(6);
                key.push(match data_type {
                    DataType::F8E8M0FNU => 0,
                    DataType::F8E4M3FN => 1,
                    _ => return Err(TypeError::invalid("tensor memory scales require `f8e8m0fnu` or `f8e4m3fn`")),
                });
                key.extend_from_slice(&rows.to_le_bytes());
                key.extend_from_slice(&blocks.to_le_bytes());
            }
            Self::CopyScales => key.push(7),
            Self::Mma { accumulate } => key.extend_from_slice(&[1, u8::from(*accumulate)]),
            Self::MmaFromTmem { accumulate } => key.extend_from_slice(&[11, u8::from(*accumulate)]),
            Self::MmaBlockScaled { accumulate } => key.extend_from_slice(&[8, u8::from(*accumulate)]),
            Self::MmaNvfp4 { accumulate } => key.extend_from_slice(&[9, u8::from(*accumulate)]),
            Self::Commit => key.push(2),
            Self::Wait => key.push(3),
            Self::Load => key.push(4),
            Self::Store => key.push(12),
            Self::Release => key.push(5),
        }

        Ok(key)
    }

    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        Ok(match self {
            Self::Allocate { .. } | Self::AllocateInput { .. } | Self::AllocateScales { .. } => {
                KernelExtensionMemorySemantics::Allocation { output_index: 0 }
            }
            Self::CopyScales
            | Self::Mma { .. }
            | Self::MmaFromTmem { .. }
            | Self::MmaBlockScaled { .. }
            | Self::MmaNvfp4 { .. } => KernelExtensionMemorySemantics::Asynchronous {
                completion_output_index: 0,
                protocol: TMEM_COMPLETION_PROTOCOL,
            },
            Self::Commit => {
                KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol: TMEM_COMPLETION_PROTOCOL }
            }
            Self::Wait => {
                KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol: TMEM_COMPLETION_PROTOCOL }
            }
            Self::Load | Self::Store => KernelExtensionMemorySemantics::Synchronous,
            Self::Release => KernelExtensionMemorySemantics::Release { input_index: 0 },
        })
    }
}

/// Tensor memory completion tokens require exactly one commit before their wait.
const TMEM_COMPLETION_PROTOCOL: KernelExtensionCompletionProtocol =
    KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").with_required_commit();

/// Returns the shape of a native block-scaled product. An immutable product can split 512 columns across multiple
/// instructions. A product with an explicit destination must fit the 256 columns of one instruction.
pub(super) fn block_scaled_shape(
    left: &ArrayType,
    right: &ArrayType,
    left_scales: &ArrayType,
    right_scales: &ArrayType,
    packed: bool,
) -> Option<[usize; 2]> {
    // Each instruction consumes 32 bytes per row. `NVFP4` packs two values per byte and stores the right-hand side
    // input transposed. Its scales cover eight bytes instead of 32.
    let [rows, bytes] = matrix_shape(left)?;
    let [first, second] = matrix_shape(right)?;
    let [width, columns] = if packed { [second, first] } else { [first, second] };
    let data_type = if packed { DataType::U8 } else { DataType::F8E4M3FN };
    let scale_type = if packed { DataType::F8E4M3FN } else { DataType::F8E8M0FNU };
    let blocks = bytes / if packed { 8 } else { 32 };
    if left.data_type() != data_type
        || right.data_type() != data_type
        || left_scales.data_type() != scale_type
        || right_scales.data_type() != scale_type
        || !matches!(rows, 128 | 256)
        || bytes == 0
        || !bytes.is_multiple_of(32)
        || (packed && bytes.checked_mul(2).is_none())
        || width != bytes
        || !(32..=512).contains(&columns)
        || !columns.is_power_of_two()
        || matrix_shape(left_scales) != Some([rows, blocks])
        || matrix_shape(right_scales) != Some([columns, blocks])
    {
        return None;
    }

    Some([rows, columns])
}

/// Extracts the two static extents without allocating a temporary shape for each input.
fn matrix_shape(array: &ArrayType) -> Option<[usize; 2]> {
    let [rows, columns] = array.shape().dimensions() else { return None };
    Some([rows.value()?, columns.value()?])
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayReferenceTransformIndex, Context, InstructionId, ReferenceRead, ReferenceRoot, RegionId,
        check_operation_type_inference,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelError, KernelInitializationError,
        KernelParameter, KernelParameterAccess,
    };

    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;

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
            let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
            let operation = Extension(Tmem(TmemOperation::Mma { accumulate: false }));
            let token = context.bind(operation, vec![], &[left, right, allocation.clone()])?.remove(0);
            for &step in steps {
                let input = match step {
                    TmemOperation::Commit | TmemOperation::Wait => &token,
                    TmemOperation::Release | TmemOperation::Load => &allocation,
                    _ => panic!("expected an operation on the token or its destination"),
                };
                context.bind(Extension(Tmem(step)), vec![], std::slice::from_ref(input))?;
            }
            Ok(())
        })
    }

    #[test]
    fn test_tmem_operation() {
        let allocate = TmemOperation::Allocate { rows: 128, columns: 32 };
        assert_eq!(allocate.to_string(), "mosaic_gpu.tmem.allocate [rows=128, columns=32]");
        let input = TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::BF16 };
        assert_eq!(input.to_string(), "mosaic_gpu.tmem.allocate_input [rows=128, columns=64, data_type=bf16]");
        let scales = TmemOperation::AllocateScales { rows: 128, blocks: 4, data_type: DataType::F8E4M3FN };
        assert_eq!(scales.to_string(), "mosaic_gpu.tmem.allocate_scales [rows=128, blocks=4, data_type=f8e4m3fn]");
        assert_eq!(TmemOperation::Mma { accumulate: true }.to_string(), "mosaic_gpu.tmem.mma [accumulate=true]");

        let different = TmemOperation::Allocate { rows: 128, columns: 64 };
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
            Err(TypeError::invalid("tensor memory columns must be a power of two in `[32, 512]`")),
        );
        assert_eq!(
            TmemOperation::Mma { accumulate: false }.infer_output_types(&inputs[..2], &[]),
            Err(TypeError::invalid("`mosaic_gpu.tmem.mma` requires 3 inputs")),
        );
        assert_eq!(
            TmemOperation::Wait.infer_output_types(&inputs[..1], &[]),
            Err(TypeError::invalid("`mosaic_gpu.tmem.wait` requires a completion token reference")),
        );
    }

    #[test]
    fn test_tmem_operation_type_inference_input() {
        let left = ArrayType::new_static(DataType::BF16, [128, 64]);
        let input = ArrayIrType::Reference(ReferenceType::new(left.clone()));
        let right = ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [64, 32]));
        let accumulator = ArrayType::new_static(DataType::F32, [128, 32]);
        let destination = ArrayIrType::Reference(ReferenceType::new(accumulator.clone()));

        check_operation_type_inference!(
            operation = TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::BF16 },
            cases = [{ input_types = [], output_types = [input.clone()] }],
        );
        check_operation_type_inference!(
            operation = TmemOperation::AllocateInput { rows: 128, columns: 48, data_type: DataType::F16 },
            cases = [{
                input_types = [],
                error = "tensor memory input requires `f16` or `bf16` with 128 or 256 rows and a column count that is \
                         a power of two in `[32, 1024]`",
            }],
        );

        check_operation_type_inference!(
            operation = TmemOperation::Store,
            cases = [
                { input_types = [left.clone().into(), input.clone()], output_types = [] },
                { input_types = [accumulator.into(), destination.clone()], output_types = [] },
                {
                    input_types = [left.clone().into(), destination.clone()],
                    error = "tensor memory store requires a matching immutable array source",
                },
            ],
        );
        check_operation_type_inference!(
            operation = TmemOperation::MmaFromTmem { accumulate: false },
            cases = [
                {
                    input_types = [input.clone(), right.clone(), destination.clone()],
                    output_types = [ReferenceType::new(ArrayType::scalar(DataType::Token)).into()],
                },
                {
                    input_types = [left.into(), right, destination],
                    error = "`mosaic_gpu.tmem.mma_from_tmem` requires a left reference and an immutable right array",
                },
            ],
        );
        check_operation_type_inference!(
            operation = TmemOperation::Release,
            cases = [{ input_types = [input], output_types = [] }],
        );
    }

    #[test]
    fn test_tmem_operation_type_inference_scales() {
        let scale_left = ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]);
        let scale_right = ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]);
        let allocation = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU };
        assert_eq!(allocation.infer_output_types(&[], &[]), Ok(vec![ReferenceType::new(scale_left.clone()).into()]));
        assert_eq!(
            TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F32 }
                .infer_output_types(&[], &[]),
            Err(TypeError::invalid("tensor memory scales require `f8e8m0fnu` or `f8e4m3fn`")),
        );
        assert_eq!(
            TmemOperation::AllocateScales { rows: 128, blocks: 0, data_type: DataType::F8E8M0FNU }
                .infer_output_types(&[], &[]),
            Err(TypeError::invalid(
                "tensor memory scales require `rows` divisible by 32 in `[32, 256]` and `blocks` in `[1, 128]`",
            )),
        );

        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        let copy = [scale_left.clone().into(), ReferenceType::new(scale_left.clone()).into()];
        assert_eq!(TmemOperation::CopyScales.infer_output_types(&copy, &[]), Ok(vec![token.clone()]));
        assert_eq!(
            TmemOperation::Store.infer_output_types(&copy, &[]),
            Err(TypeError::invalid("use `mosaic_gpu.tmem.copy_scales` to write tensor memory scales")),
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
                "`mosaic_gpu.tmem.mma_block_scaled` requires `f8e4m3fn` arrays `[M, K]` and `[K, N]`, ",
                "`f8e8m0fnu` scales per 32 elements and an `f32` destination `[M, N]`, with ",
                "`M` in `{128, 256}`, positive `K` divisible by 32 and `N` a power of two in `[32, 256]`",
            ))),
        );

        // Only accumulator references can be loaded, but a scale reference can be released.
        let scales = [ReferenceType::new(scale_right).into()];
        assert_eq!(
            TmemOperation::Load.infer_output_types(&scales, &[]),
            Err(TypeError::invalid(
                "tensor memory access requires an `f32` accumulator with 128 or 256 rows and a column \
                 count that is a power of two in `[32, 512]`",
            )),
        );
        assert_eq!(TmemOperation::Release.infer_output_types(&scales, &[]), Ok(vec![]));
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
                "scale copy requires matching `f8e8m0fnu` or `f8e4m3fn` source and destination types",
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
            "`mosaic_gpu.tmem.mma_nvfp4` requires packed `u8` arrays `[M, K / 2]` and `[N, K / 2]`, ",
            "`f8e4m3fn` scales per 16 elements and an `f32` destination `[M, N]`, with ",
            "`M` in `{128, 256}`, positive `K` divisible by 64 and `N` a power of two in `[32, 256]`",
        );
        inputs[1] = ArrayType::new_static(DataType::U8, [64, 32]).into();
        assert_eq!(operation.infer_output_types(&inputs, &[]), Err(TypeError::invalid(diagnostic)));
        inputs[1] = ArrayType::new_static(DataType::U8, [32, 64]).into();
        inputs[3] = ReferenceType::new(ArrayType::new_static(DataType::F8E8M0FNU, [32, 8])).into();
        assert_eq!(operation.infer_output_types(&inputs, &[]), Err(TypeError::invalid(diagnostic)));

        // An explicit destination still describes one instruction, even when an immutable product can split it.
        inputs[1] = ArrayType::new_static(DataType::U8, [512, 64]).into();
        inputs[3] = ReferenceType::new(ArrayType::new_static(DataType::F8E4M3FN, [512, 8])).into();
        inputs[4] = ReferenceType::new(ArrayType::new_static(DataType::F32, [128, 512])).into();
        assert_eq!(operation.infer_output_types(&inputs, &[]), Err(TypeError::invalid(diagnostic)));
    }

    #[test]
    fn test_tmem_operation_effects() {
        let allocation = ReferenceEffect::Allocate { output_index: 0 };
        let accumulator = TmemOperation::Allocate { rows: 128, columns: 32 };
        let input = TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F16 };
        let scales = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU };
        assert_eq!(accumulator.effects().reference_effects(), &[allocation]);
        assert_eq!(input.effects().reference_effects(), &[allocation]);
        assert_eq!(scales.effects().reference_effects(), &[allocation]);
        assert_eq!(
            TmemOperation::CopyScales.effects().reference_effects(),
            &[ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Write }, allocation],
        );

        let read = ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read };
        for (accumulate, mode) in [(false, ReferenceAccessMode::Write), (true, ReferenceAccessMode::ReadWrite)] {
            assert_eq!(
                TmemOperation::Mma { accumulate }.effects().reference_effects(),
                &[ReferenceEffect::Access { input_index: 2, mode }, allocation],
            );
            assert_eq!(
                TmemOperation::MmaFromTmem { accumulate }.effects().reference_effects(),
                &[read, ReferenceEffect::Access { input_index: 2, mode }, allocation],
            );
            let scaled = [
                ReferenceEffect::Access { input_index: 2, mode: ReferenceAccessMode::Read },
                ReferenceEffect::Access { input_index: 3, mode: ReferenceAccessMode::Read },
                ReferenceEffect::Access { input_index: 4, mode },
                allocation,
            ];
            assert_eq!(TmemOperation::MmaBlockScaled { accumulate }.effects().reference_effects(), &scaled);
            assert_eq!(TmemOperation::MmaNvfp4 { accumulate }.effects().reference_effects(), &scaled);
        }

        let consume = ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume };
        assert_eq!(TmemOperation::Commit.effects().reference_effects(), &[read]);
        assert_eq!(TmemOperation::Wait.effects().reference_effects(), &[consume]);
        assert_eq!(TmemOperation::Load.effects().reference_effects(), &[read]);
        assert_eq!(
            TmemOperation::Store.effects().reference_effects(),
            &[ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Write }],
        );
        assert_eq!(TmemOperation::Release.effects().reference_effects(), &[consume]);
    }

    #[test]
    fn test_tmem_operation_reference_access_descriptor() {
        let operation = TmemOperation::MmaBlockScaled { accumulate: true };
        assert_eq!(operation.reference_access_descriptor(0), None);
        assert_eq!(operation.reference_access_descriptor(1), None);
        for input in 2..5 {
            assert_eq!(operation.reference_access_descriptor(input), Some(ReferenceAccessDescriptor::new(&[], 5..5)));
        }
        assert_eq!(operation.reference_access_descriptor(5), None);
    }

    #[test]
    fn test_tmem_operation_with_reference_access_transforms() {
        let operation = TmemOperation::Mma { accumulate: false };
        assert_eq!(operation.with_reference_access_transforms(2, vec![]), Ok(operation));

        let error = ProgramError::UnsupportedOperation {
            message: "tensor memory operations require whole references".to_owned(),
        };
        let index = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
        assert_eq!(operation.with_reference_access_transforms(2, vec![index]), Err(error.clone()));
        assert_eq!(operation.with_reference_access_transforms(0, vec![]), Err(error));
    }

    #[test]
    fn test_tmem_operation_semantic_key() {
        let unsigned = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU };
        let signed = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E4M3FN };
        let cases: &[(TmemOperation, &[u8])] = &[
            (TmemOperation::Allocate { rows: 128, columns: 32 }, &[0, 128, 0, 32, 0]),
            (TmemOperation::Allocate { rows: 256, columns: 512 }, &[0, 0, 1, 0, 2]),
            (
                TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F16 },
                &[10, 0, 128, 0, 64, 0],
            ),
            (
                TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::BF16 },
                &[10, 1, 128, 0, 64, 0],
            ),
            (unsigned, &[6, 0, 128, 0, 1, 0]),
            (signed, &[6, 1, 128, 0, 1, 0]),
            (
                TmemOperation::AllocateScales { rows: 256, blocks: 2, data_type: DataType::F8E8M0FNU },
                &[6, 0, 0, 1, 2, 0],
            ),
            (TmemOperation::CopyScales, &[7]),
            (TmemOperation::Mma { accumulate: false }, &[1, 0]),
            (TmemOperation::Mma { accumulate: true }, &[1, 1]),
            (TmemOperation::MmaFromTmem { accumulate: false }, &[11, 0]),
            (TmemOperation::MmaFromTmem { accumulate: true }, &[11, 1]),
            (TmemOperation::MmaBlockScaled { accumulate: false }, &[8, 0]),
            (TmemOperation::MmaBlockScaled { accumulate: true }, &[8, 1]),
            (TmemOperation::MmaNvfp4 { accumulate: false }, &[9, 0]),
            (TmemOperation::MmaNvfp4 { accumulate: true }, &[9, 1]),
            (TmemOperation::Commit, &[2]),
            (TmemOperation::Wait, &[3]),
            (TmemOperation::Load, &[4]),
            (TmemOperation::Store, &[12]),
            (TmemOperation::Release, &[5]),
        ];
        for &(operation, payload) in cases {
            let expected = [b"ryft-mosaic.gpu.tmem.v1\0".as_slice(), payload].concat();
            assert_eq!(operation.semantic_key(&mut |_| 0), Ok(expected));
        }

        let invalid = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F32 };
        assert_eq!(
            invalid.semantic_key(&mut |_| 0),
            Err(TypeError::invalid("tensor memory scales require `f8e8m0fnu` or `f8e4m3fn`")),
        );
    }

    #[test]
    fn test_tmem_operation_memory_semantics() {
        let protocol = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").with_required_commit();
        let allocation = KernelExtensionMemorySemantics::Allocation { output_index: 0 };
        let asynchronous = KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol };
        for (operation, expected) in [
            (TmemOperation::Allocate { rows: 128, columns: 64 }, allocation),
            (TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F16 }, allocation),
            (TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU }, allocation),
            (TmemOperation::CopyScales, asynchronous),
            (TmemOperation::Mma { accumulate: true }, asynchronous),
            (TmemOperation::MmaFromTmem { accumulate: true }, asynchronous),
            (TmemOperation::MmaBlockScaled { accumulate: false }, asynchronous),
            (TmemOperation::MmaNvfp4 { accumulate: false }, asynchronous),
            (TmemOperation::Commit, KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }),
            (TmemOperation::Wait, KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol }),
            (TmemOperation::Load, KernelExtensionMemorySemantics::Synchronous),
            (TmemOperation::Store, KernelExtensionMemorySemantics::Synchronous),
            (TmemOperation::Release, KernelExtensionMemorySemantics::Release { input_index: 0 }),
        ] {
            assert_eq!(operation.memory_semantics(), Ok(expected));
        }
    }

    #[test]
    fn test_tmem_operation_memory_semantics_validates_completion_sequences() {
        // Apply the requested completion sequence to a tensor memory scale copy or a portable copy into scratch.
        let verify = |scales: bool, completions: &[TmemOperation], portable_wait: bool| {
            let r#type = if scales {
                ArrayType::new_static(DataType::F8E8M0FNU, [128, 1])
            } else {
                ArrayType::new_static(DataType::I32, [4])
            };
            let parameter = KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap();
            let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();

            KernelDefinition::<GpuOperation>::trace(operation, |(references, _)| {
                let context = references[0].context();
                let token = if scales {
                    let source = references[0].read()?;
                    let allocation =
                        TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU };
                    let destination = context.bind(Extension(Tmem(allocation)), vec![], &[])?.remove(0);
                    context.bind(Extension(Tmem(TmemOperation::CopyScales)), vec![], &[source, destination])?.remove(0)
                } else {
                    let destination = context.scratch::<i32>([4], 16)?;
                    context.async_copy(&references[0], &destination)?
                };

                for &completion in completions {
                    context.bind(Extension(Tmem(completion)), vec![], std::slice::from_ref(&token))?;
                }
                if portable_wait {
                    context.wait(&token)?;
                }
                Ok(())
            })
            .unwrap()
            .verify()
            .map(|_| ())
        };

        let commit = TmemOperation::Commit;
        let wait = TmemOperation::Wait;
        assert_eq!(verify(true, &[commit, wait], false), Ok(()));
        assert_eq!(verify(false, &[], true), Ok(()));

        // A scale copy needs exactly one commit followed by a tensor memory wait.
        let region = RegionId::new(0);
        let token = ReferenceRoot::Allocation { instruction: InstructionId::new(region, 2), output_index: 0 };
        assert_eq!(
            verify(true, &[wait], false),
            Err(KernelInitializationError::IncompatibleCompletion {
                instruction: InstructionId::new(region, 3),
                token,
            }),
        );
        let error =
            KernelInitializationError::IncompatibleCompletion { instruction: InstructionId::new(region, 4), token };
        assert_eq!(verify(true, &[commit, commit, wait], false), Err(error.clone()));
        assert_eq!(verify(true, &[commit], true), Err(error));

        // A portable copy rejects both a tensor memory commit and a tensor memory wait.
        let error = KernelInitializationError::IncompatibleCompletion {
            instruction: InstructionId::new(region, 2),
            token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 },
        };
        assert_eq!(verify(false, &[commit, wait], false), Err(error.clone()));
        assert_eq!(verify(false, &[wait], false), Err(error));
    }

    #[test]
    fn test_tmem_operation_memory_semantics_matrix_lifetime() {
        let region = RegionId::new(0);
        let token = ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 };
        let commit = TmemOperation::Commit;
        let wait = TmemOperation::Wait;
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

    #[test]
    fn test_tmem_operation_memory_semantics_input_lifetime() {
        let parameters = [[128, 32], [32, 32]].map(|shape| {
            KernelParameter::whole_array(ArrayType::new_static(DataType::F16, shape), KernelParameterAccess::ReadOnly)
                .unwrap()
        });
        let operation = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let verify = |initialize: bool, overwrite_before_wait: bool| {
            KernelDefinition::<GpuOperation>::trace(operation.clone(), |(references, _)| {
                let context = references[0].context();
                let allocate = TmemOperation::AllocateInput { rows: 128, columns: 32, data_type: DataType::F16 };
                let input = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32 };
                let destination = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);

                let store = Extension(Tmem(TmemOperation::Store));
                let source = [references[0].read()?, input.clone()];
                if initialize {
                    context.bind(store.clone(), vec![], &source)?;
                }

                let product = Extension(Tmem(TmemOperation::MmaFromTmem { accumulate: false }));
                let inputs = [input.clone(), references[1].read()?, destination.clone()];
                let token = context.bind(product, vec![], &inputs)?;
                context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                if overwrite_before_wait {
                    context.bind(store, vec![], &source)?;
                }
                context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;

                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[destination])?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[input])?;
                Ok(())
            })
            .unwrap()
            .verify()
            .map(|_| ())
        };

        // A store initializes the input immediately. The product reserves it until its wait.
        let region = RegionId::new(0);
        assert_eq!(verify(true, false), Ok(()));
        assert_eq!(
            verify(false, false),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 4),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
        assert_eq!(
            verify(true, true),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region, 7),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 5), output_index: 0 },
            }),
        );
    }
}
