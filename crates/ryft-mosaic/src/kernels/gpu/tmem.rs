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
    Array, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayReferenceTransform, ArrayType, DataType, DimensionVariable,
    EffectClasses, Effects, NamedAxes, Operation, OperationFormatter, ProgramError, ReductionKind,
    ReferenceAccessDescriptor, ReferenceAccessMode, ReferenceAccessOperation, ReferenceEffect, ReferenceType,
    RegionInterface, Reshape, StagingContext, Tracer, Transpose, TypeError, Typed,
};
use ryft_kernels::{
    KernelExtension, KernelExtensionCompletionProtocol, KernelExtensionMemorySemantics, KernelOperation,
};

use crate::kernels::gpu::{GpuOperation, MatrixRef, accumulation_type, supports_product};

/// One step in the lifetime of a tensor memory allocation on datacenter Blackwell GPUs.
///
/// Tensor memory uses canonical reference types for logical contents and lifetime analysis. [`Self::Allocate`],
/// [`Self::AllocateInput`], [`Self::AllocateScales`] and [`Self::AllocateSparseMetadata`] establish physical placement.
/// An ordinary array or scratch reference cannot replace that allocation. An accumulator or left-hand side input has
/// 128 rows for one CTA or 256 rows for two cooperating CTAs. Native target admission checks that the block can supply
/// these rows.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TmemOperation {
    /// Allocates an uninitialized accumulator. Each participating CTA owns 128 rows. A physical column holds one
    /// element of each row, even for `F16`.
    Allocate {
        /// Number of rows across all participating CTAs, either 128 or 256.
        rows: u16,

        /// Number of columns, a power of two from 32 through 512.
        columns: u16,

        /// Element type of the sum, either `F32`, `F16` for products of `F16`, `F8E4M3FN` or `F8E5M2` matrices, or
        /// `I32` for products of `I8` matrices.
        data_type: DataType,
    },

    /// Allocates an uninitialized left-hand side input for [`Self::MmaFromTmem`]. Each physical column holds two `F16`
    /// or `BF16` elements or four `I8`, `F8E4M3FN` or `F8E5M2` elements, all consecutive elements of one row. Use
    /// [`Self::Store`] or [`Self::Copy`] to initialize the allocation.
    AllocateInput {
        /// Number of rows across all participating CTAs, either 128 or 256.
        rows: u16,

        /// Number of logical columns, a power of two from 32 through 1,024, or from 64 through 2,048 for 8-bit
        /// elements.
        columns: u16,

        /// Element type of the input, either `F16`, `BF16`, `I8`, `F8E4M3FN` or `F8E5M2`.
        data_type: DataType,
    },

    /// Copies a whole immutable matrix into a matching [accumulator](Self::Allocate) or
    /// [left-hand side input](Self::AllocateInput). The compiler packs the source in shared memory and issues
    /// asynchronous copies of 32 bytes per row. The second input is the destination reference. [Commit](Self::Commit)
    /// and [wait](Self::Wait) on the returned token before using the destination. An `F16` accumulator requires
    /// [`Self::Store`] instead because the copy cannot give each element its own column.
    Copy,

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

    /// Allocates 2:4 sparsity selectors for a logical left matrix `[M, K]`. Use [`Self::CopySparseMetadata`] to
    /// initialize the allocation before any [sparse product](Self::MmaSparse).
    AllocateSparseMetadata {
        /// Number of rows `M`, 128 for one block or 256 for two cooperating blocks.
        rows: u16,

        /// Number of contraction positions `K` before compression, a positive multiple of 128 up to 16,384.
        contraction: u16,
    },

    /// Copies the [formatted selectors](format_tmem_sparse_metadata) into the second input's metadata allocation. The
    /// source is an immutable `U8` array of shape `[M / 128, K / 128, 128, 16]`. Each nibble holds two positions in a
    /// group of four, lower position in the low two bits. If the positions are equal or decreasing, the copy selects
    /// positions zero and one for that group. This gives every input byte a defined result. [Commit](Self::Commit) and
    /// [wait](Self::Wait) before using the metadata.
    CopySparseMetadata,

    /// Issues a matrix multiplication into the third input's tensor memory reference. The first two inputs are
    /// immutable arrays shaped `[M, K]` and `[K, N]`. Both have the same `F16`, `BF16` or `I8` type, or each uses
    /// either `F8E4M3FN` or `F8E5M2`. `M` is 128 or 256, `K` is a positive multiple of 16, or of 32 for 8-bit elements,
    /// and `N` is a power of two from 32 through 256. Returns a completion token.
    ///
    /// The element type of the [accumulator](Self::Allocate) selects the arithmetic. `I8` products require `I32`, which
    /// wraps on overflow. All others accept `F32`. Products of `F16`, `F8E4M3FN` or `F8E5M2` matrices also accept
    /// `F16`. The hardware does not specify the evaluation order or intermediate rounding of an `F16` sum. Host
    /// interpretation rounds to `F16` after every instruction, so the results can differ.
    Mma {
        /// Whether to add the product to an initialized destination instead of replacing its contents.
        accumulate: bool,
    },

    /// Issues [`Self::Mma`] with the left-hand side input in tensor memory. Pass an initialized [`Self::AllocateInput`]
    /// reference and an immutable array for the right-hand side input. The element types follow the rules of
    /// [`Self::Mma`]. The token reserves both the input reference and the destination until [`Self::Wait`].
    MmaFromTmem {
        /// Whether to add the product to an initialized destination instead of replacing its contents.
        accumulate: bool,
    },

    /// Issues a 2:4 sparse product. Pass a compressed left matrix `[M, K / 2]`, a right matrix `[K, N]`, an initialized
    /// [metadata allocation](Self::AllocateSparseMetadata) for `[M, K]` and a destination `[M, N]`. The immutable input
    /// matrices have matching `F16`, `BF16` or `I8` elements, or each uses either `F8E4M3FN` or `F8E5M2`. The number of
    /// columns `N` must be a power of two between 32 and 256. The destination follows the rules of [`Self::Mma`].
    ///
    /// Each pair in a compressed row supplies the two retained elements of four consecutive logical positions. For
    /// example, selectors `(0, 2)` expand `[a, b]` to `[a, 0, b, 0]`. The returned token reserves both the metadata and
    /// the destination until [`Self::Wait`]. An omitted position skips the corresponding right-hand side value,
    /// including infinities and NaNs. A retained zero participates in the product.
    MmaSparse {
        /// Whether to add the product to an initialized destination instead of replacing its contents.
        accumulate: bool,
    },

    /// Issues [`Self::MmaSparse`] with a scale per 64 logical contraction positions. Each matrix uses
    /// either `F8E4M3FN` or `F8E5M2`, and the destination uses `F32`. Pass two initialized `F8E8M0FNU`
    /// [scale allocations](Self::AllocateScales) between the matrices and the metadata, first `[M, K / 64]` for the
    /// left input, then `[N, K / 64]` for the right. The left scale applies to the 32 retained values in the group.
    /// Both allocations remain in use until [`Self::Wait`].
    MmaSparseBlockScaled {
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

    /// Associates a pending matrix product or copy with its completion barrier. [`Self::Wait`] publishes the
    /// destination writes.
    Commit,

    /// Waits for a committed matrix product or copy, publishes its writes, and consumes its completion token.
    Wait,

    /// Loads an initialized accumulator into an ordinary array of the same type, waiting for native loads to finish.
    /// The load can run between the commit and the wait of a product into another accumulator.
    Load,

    /// Loads an initialized `F32` accumulator and reduces its columns. Returns the original matrix `[M, N]` and one
    /// extremum per row `[M]`. A NaN propagates to its row's extremum. Negative zero compares below positive zero.
    /// Both outputs are ready before the allocation can be reused.
    LoadReduce {
        /// Row operation, either [`ReductionKind::Min`] or [`ReductionKind::Max`].
        kind: ReductionKind,

        /// Whether to reduce absolute values. The matrix output always retains the original signs.
        absolute: bool,
    },

    /// Stores an immutable array into the second input's matching accumulator or left-hand side input. The entire write
    /// completes before the next operation, so the allocation can immediately participate in a product.
    Store,

    /// Releases a tensor memory allocation after all its outstanding operations have completed.
    Release,
}

impl TmemOperation {
    /// Issues a matrix product into a tensor memory accumulator held by the caller. The operation selects both the
    /// arithmetic and whether the product replaces or adds to the accumulator. Use 128 rows for one block and 256 rows
    /// for two cooperating blocks.
    ///
    /// Pass `scales` only for [`Self::MmaBlockScaled`], [`Self::MmaNvfp4`] and [`Self::MmaSparseBlockScaled`], as two
    /// initialized [scale allocations](Self::AllocateScales) in left-to-right order. Pass `metadata` only for
    /// [`Self::MmaSparse`] and [`Self::MmaSparseBlockScaled`], as an initialized
    /// [metadata allocation](Self::AllocateSparseMetadata). [`Self::Mma`] and [`Self::MmaFromTmem`] take neither.
    ///
    /// Use [`MatrixRef::tmem`] for the left input of [`Self::MmaFromTmem`]. Other matrix views are read when the
    /// product is issued. The returned token reserves the tensor memory inputs and destination. The caller must
    /// [commit](Self::Commit) the token and [wait](Self::Wait) before reusing those allocations.
    ///
    /// # Errors
    ///
    /// Rejects other operations, missing or unused scales and metadata, and transformed tensor memory inputs.
    /// Propagates matrix load, type and staging errors. Kernel verification checks initialization and token use.
    pub fn issue<C>(
        self,
        left: &MatrixRef<'_, C>,
        right: &MatrixRef<'_, C>,
        scales: Option<[&Tracer<C>; 2]>,
        metadata: Option<&Tracer<C>>,
        destination: &Tracer<C>,
    ) -> Result<Tracer<C>, ProgramError>
    where
        C: NamedAxes
            + StagingContext<
                Type = ArrayIrType,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<GpuOperation>,
            >,
    {
        let dense = matches!(self, Self::Mma { .. } | Self::MmaFromTmem { .. });
        if !(dense || self.sparse() || self.block_scaled())
            || scales.is_some() != self.block_scaled()
            || metadata.is_some() != self.sparse()
        {
            return Err(TypeError::invalid(
                "tensor memory issue requires a matrix product with exactly the scales and metadata that it reads",
            )
            .into());
        }

        let left = if matches!(self, Self::MmaFromTmem { .. }) { left.tmem_input()? } else { left.load()? };
        let mut inputs = vec![left, right.load()?];
        inputs.extend(scales.into_iter().flatten().chain(metadata).cloned());
        inputs.push(destination.clone());

        let operation = KernelOperation::Extension(GpuOperation::Tmem(self));
        Ok(destination.context().bind(operation, vec![], &inputs)?.remove(0))
    }

    /// Whether the product takes the two scale references immediately after its matrix inputs.
    pub(super) fn block_scaled(self) -> bool {
        matches!(self, Self::MmaBlockScaled { .. } | Self::MmaSparseBlockScaled { .. } | Self::MmaNvfp4 { .. })
    }

    /// Whether the product takes a metadata reference immediately before its destination.
    pub(super) fn sparse(self) -> bool {
        matches!(self, Self::MmaSparse { .. } | Self::MmaSparseBlockScaled { .. })
    }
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
            Self::Copy => "mosaic_gpu.tmem.copy",
            Self::AllocateScales { .. } => "mosaic_gpu.tmem.allocate_scales",
            Self::CopyScales => "mosaic_gpu.tmem.copy_scales",
            Self::AllocateSparseMetadata { .. } => "mosaic_gpu.tmem.allocate_sparse_metadata",
            Self::CopySparseMetadata => "mosaic_gpu.tmem.copy_sparse_metadata",
            Self::Mma { .. } => "mosaic_gpu.tmem.mma",
            Self::MmaFromTmem { .. } => "mosaic_gpu.tmem.mma_from_tmem",
            Self::MmaSparse { .. } => "mosaic_gpu.tmem.mma_sparse",
            Self::MmaSparseBlockScaled { .. } => "mosaic_gpu.tmem.mma_sparse_block_scaled",
            Self::MmaBlockScaled { .. } => "mosaic_gpu.tmem.mma_block_scaled",
            Self::MmaNvfp4 { .. } => "mosaic_gpu.tmem.mma_nvfp4",
            Self::Commit => "mosaic_gpu.tmem.commit",
            Self::Wait => "mosaic_gpu.tmem.wait",
            Self::Load => "mosaic_gpu.tmem.load",
            Self::LoadReduce { .. } => "mosaic_gpu.tmem.load_reduce",
            Self::Store => "mosaic_gpu.tmem.store",
            Self::Release => "mosaic_gpu.tmem.release",
        }
    }

    fn infer_output_types(
        &self,
        inputs: &[ArrayIrType],
        regions: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        /// Checks the logical shape before packing the elements into 16 to 512 tensor memory columns.
        fn validate_input(array: &ArrayType) -> Result<(), TypeError> {
            if !matrix_shape(array).is_some_and(|[rows, columns]| {
                let range = match array.data_type() {
                    DataType::I8 | DataType::F8E4M3FN | DataType::F8E5M2 => 64..=2048,
                    DataType::F16 | DataType::BF16 => 32..=1024,
                    _ => return false,
                };
                matches!(rows, 128 | 256) && range.contains(&columns) && columns.is_power_of_two()
            }) {
                return Err(TypeError::invalid(
                    "tensor memory input requires 128 or 256 rows and a column count that is a power of two, in \
                     `[32, 1024]` for `f16` or `bf16` elements or in `[64, 2048]` for `i8` or `fp8` elements",
                ));
            }

            Ok(())
        }

        /// Checks that the tensor cores can add products of `input` elements to the destination.
        fn validate_accumulator(input: DataType, destination: &ArrayType) -> Result<(), TypeError> {
            let data_type = destination.data_type();
            if accumulation_type(input, Some(data_type)) != data_type {
                return Err(TypeError::invalid(format!(
                    "tensor memory products of `{input}` matrices cannot accumulate in `{data_type}`",
                )));
            }

            Ok(())
        }

        if !regions.is_empty() {
            return Err(TypeError::invalid(format!("`{}` does not accept regions", self.name())));
        }

        let count = self.base_input_count();
        if inputs.len() != count {
            return Err(TypeError::invalid(format!("`{}` requires {} inputs", self.name(), count)));
        }

        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        match self {
            Self::Allocate { rows, columns, data_type } => {
                if !matches!(*rows, 128 | 256) {
                    return Err(TypeError::invalid("tensor memory accumulator rows must be 128 or 256"));
                }

                if !(32..=512).contains(columns) || !columns.is_power_of_two() {
                    return Err(TypeError::invalid("tensor memory columns must be a power of two in `[32, 512]`"));
                }

                if !matches!(data_type, DataType::I32 | DataType::F16 | DataType::F32) {
                    return Err(TypeError::invalid(
                        "tensor memory accumulators require `i32`, `f16` or `f32` elements",
                    ));
                }

                let shape = [usize::from(*rows), usize::from(*columns)];
                Ok(vec![ReferenceType::new(ArrayType::new_static(*data_type, shape)).into()])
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
            Self::AllocateSparseMetadata { rows, contraction } => {
                if !matches!(rows, 128 | 256)
                    || !(128..=16_384).contains(contraction)
                    || !contraction.is_multiple_of(128)
                {
                    return Err(TypeError::invalid(
                        "sparse metadata requires 128 or 256 rows and a positive multiple of 128 contraction positions \
                         up to 16384",
                    ));
                }

                let shape = [usize::from(rows / 128), usize::from(contraction / 128), 128, 16];
                Ok(vec![ReferenceType::new(ArrayType::new_static(DataType::U8, shape)).into()])
            }
            Self::CopySparseMetadata => {
                let destination = <&ReferenceType<ArrayType>>::try_from(&inputs[1])?.referent();
                if sparse_shape(destination).is_none()
                    || !matches!(&inputs[0], ArrayIrType::Array(source) if source == destination)
                {
                    return Err(TypeError::invalid(
                        "sparse metadata copy requires a formatted `u8` tile and a matching metadata allocation",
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
                let data_type = left.data_type();
                let valid = matches!(
                    (matrix_shape(left), matrix_shape(right)),
                    (Some([rows, contraction]), Some([width, columns]))
                        if matches!(rows, 128 | 256)
                            && contraction > 0
                            && contraction.is_multiple_of(256 / data_type.bit_width())
                            && width == contraction
                            && (32..=256).contains(&columns)
                            && columns.is_power_of_two()
                            && matrix_shape(destination) == Some([rows, columns]),
                );

                if !supports_product(data_type, right.data_type()) || !valid {
                    return Err(TypeError::invalid(if matches!(self, Self::MmaFromTmem { .. }) {
                        "`mosaic_gpu.tmem.mma_from_tmem` requires matching or `fp8` input element types, shapes \
                         `[M, K]` and `[K, N]` and a destination `[M, N]`, with `N` a power of two in `[32, 256]`"
                    } else {
                        concat!(
                            "tensor memory multiplication requires matching `i8`, `f16` or `bf16` or two `fp8` ",
                            "arrays of shape `[M, K]` and `[K, N]` and a reference `[M, N]`, with `M` in ",
                            "`{128, 256}`, positive `K` divisible by 16, or 32 for 8-bit elements, and `N` a power of ",
                            "two in `[32, 256]`",
                        )
                    }));
                }

                validate_accumulator(data_type, destination)?;
                Ok(vec![token])
            }
            Self::MmaSparse { .. } | Self::MmaSparseBlockScaled { .. } => {
                let (ArrayIrType::Array(left), ArrayIrType::Array(right)) = (&inputs[0], &inputs[1]) else {
                    return Err(TypeError::invalid("sparse multiplication requires immutable matrix inputs"));
                };
                let metadata = <&ReferenceType<ArrayType>>::try_from(&inputs[count - 2])?.referent();
                let destination = <&ReferenceType<ArrayType>>::try_from(&inputs[count - 1])?.referent();
                let Some([rows, contraction]) = sparse_shape(metadata) else {
                    return Err(TypeError::invalid("sparse multiplication requires a tensor memory metadata tile"));
                };

                let Some([width, columns]) = matrix_shape(right) else {
                    return Err(TypeError::invalid("sparse multiplication requires a static right matrix"));
                };
                if !supports_product(left.data_type(), right.data_type())
                    || matrix_shape(left) != Some([rows, contraction / 2])
                    || width != contraction
                    || !matches!(columns, 32 | 64 | 128 | 256)
                    || matrix_shape(destination) != Some([rows, columns])
                {
                    return Err(TypeError::invalid(
                        "sparse multiplication requires matching `i8`, `f16` or `bf16` or two `fp8` inputs \
                         `[M, K / 2]` and `[K, N]`, a destination `[M, N]` and `N` in `{32, 64, 128, 256}`",
                    ));
                }

                validate_accumulator(left.data_type(), destination)?;

                if matches!(self, Self::MmaSparseBlockScaled { .. }) {
                    let left_scale = <&ReferenceType<ArrayType>>::try_from(&inputs[2])?.referent();
                    let right_scale = <&ReferenceType<ArrayType>>::try_from(&inputs[3])?.referent();
                    if !matches!(left.data_type(), DataType::F8E4M3FN | DataType::F8E5M2)
                        || destination.data_type() != DataType::F32
                        || left_scale.data_type() != DataType::F8E8M0FNU
                        || right_scale.data_type() != DataType::F8E8M0FNU
                        || matrix_shape(left_scale) != Some([rows, contraction / 64])
                        || matrix_shape(right_scale) != Some([columns, contraction / 64])
                    {
                        return Err(TypeError::invalid(
                            "block-scaled sparse multiplication requires `fp8` inputs, `f8e8m0fnu` scales per 64 \
                             logical contraction positions and an `f32` destination",
                        ));
                    }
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
            Self::Copy | Self::Load | Self::LoadReduce { .. } | Self::Store | Self::Release => {
                let reference = <&ReferenceType<ArrayType>>::try_from(&inputs[count - 1])?;
                let array = reference.referent();

                if matches!(self, Self::Copy | Self::Store)
                    && !matches!(&inputs[0], ArrayIrType::Array(source) if source == array)
                {
                    let operation = if *self == Self::Copy { "copy" } else { "store" };
                    return Err(TypeError::invalid(format!(
                        "tensor memory {operation} requires a matching immutable array source",
                    )));
                }

                // An `F8E4M3FN` reference with the shape of an input can also hold scales. Lowering checks how it was
                // allocated.
                let load = matches!(self, Self::Load | Self::LoadReduce { .. });
                if !load
                    && (matches!(array.data_type(), DataType::I8 | DataType::F16 | DataType::BF16 | DataType::F8E5M2)
                        || validate_input(array).is_ok())
                {
                    validate_input(array)?;
                    return Ok(if *self == Self::Copy { vec![token] } else { vec![] });
                }

                if !load && matches!(array.data_type(), DataType::F8E8M0FNU | DataType::F8E4M3FN) {
                    if *self != Self::Release {
                        return Err(TypeError::invalid(format!(
                            "use `{}` to write tensor memory scales",
                            Self::CopyScales.name(),
                        )));
                    }
                    return Ok(vec![]);
                }

                if matches!(self, Self::Release) && sparse_shape(array).is_some() {
                    return Ok(vec![]);
                }

                if !matches!(array.data_type(), DataType::I32 | DataType::F16 | DataType::F32)
                    || !matrix_shape(array).is_some_and(|[rows, columns]| {
                        matches!(rows, 128 | 256) && (32..=512).contains(&columns) && columns.is_power_of_two()
                    })
                {
                    return Err(TypeError::invalid(
                        "tensor memory access requires an `i32`, `f16` or `f32` accumulator with 128 or 256 rows and \
                         a column count that is a power of two in `[32, 512]`",
                    ));
                }

                match self {
                    Self::Copy => Ok(vec![token]),
                    Self::Load => Ok(vec![array.clone().into()]),
                    Self::LoadReduce { kind, .. } => {
                        if !matches!(kind, ReductionKind::Min | ReductionKind::Max) {
                            return Err(TypeError::invalid("tensor memory loads can only reduce with `min` or `max`"));
                        }

                        if array.data_type() != DataType::F32 {
                            return Err(TypeError::invalid("tensor memory loads can only reduce `f32` accumulators"));
                        }

                        let rows = array.dimension(0).value().unwrap();
                        Ok(vec![array.clone().into(), ArrayType::new_static(DataType::F32, [rows]).into()])
                    }
                    _ => Ok(vec![]),
                }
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

        static COPY: LazyLock<Effects> = LazyLock::new(|| {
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

        static SPARSE_MMA: LazyLock<[Effects; 2]> = LazyLock::new(|| {
            [ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite].map(|mode| {
                declare(vec![
                    ReferenceEffect::Access { input_index: 2, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 3, mode },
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

        static SCALED_SPARSE_MMA: LazyLock<[Effects; 2]> = LazyLock::new(|| {
            [ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite].map(|mode| {
                declare(vec![
                    ReferenceEffect::Access { input_index: 2, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 3, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 4, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 5, mode },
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
            Self::Allocate { .. }
            | Self::AllocateInput { .. }
            | Self::AllocateScales { .. }
            | Self::AllocateSparseMetadata { .. } => &ALLOCATE,
            Self::Copy | Self::CopyScales | Self::CopySparseMetadata => &COPY,
            Self::Mma { accumulate } => &MMA[usize::from(*accumulate)],
            Self::MmaFromTmem { accumulate } => &MMA_FROM_TMEM[usize::from(*accumulate)],
            Self::MmaSparse { accumulate } => &SPARSE_MMA[usize::from(*accumulate)],
            Self::MmaSparseBlockScaled { accumulate } => &SCALED_SPARSE_MMA[usize::from(*accumulate)],
            Self::MmaBlockScaled { accumulate } | Self::MmaNvfp4 { accumulate } => {
                &SCALED_MMA[usize::from(*accumulate)]
            }
            Self::Commit | Self::Load | Self::LoadReduce { .. } => &READ,
            Self::Store => &STORE,
            Self::Wait | Self::Release => &CONSUME,
        })
    }

    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        match self {
            Self::Allocate { rows, columns, data_type } | Self::AllocateInput { rows, columns, data_type } => {
                OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
                    operation.field("rows", rows)?;
                    operation.field("columns", columns)?;
                    operation.field("data_type", data_type)
                })
            }
            Self::AllocateScales { rows, blocks, data_type } => {
                OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
                    operation.field("rows", rows)?;
                    operation.field("blocks", blocks)?;
                    operation.field("data_type", data_type)
                })
            }
            Self::AllocateSparseMetadata { rows, contraction } => {
                OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
                    operation.field("rows", rows)?;
                    operation.field("contraction", contraction)
                })
            }
            Self::Mma { accumulate }
            | Self::MmaFromTmem { accumulate }
            | Self::MmaSparse { accumulate }
            | Self::MmaSparseBlockScaled { accumulate }
            | Self::MmaBlockScaled { accumulate }
            | Self::MmaNvfp4 { accumulate } => OperationFormatter::new(formatter, indentation, self.name())?
                .bracketed(|operation| operation.field("accumulate", accumulate)),
            Self::LoadReduce { kind, absolute } => OperationFormatter::new(formatter, indentation, self.name())?
                .bracketed(|operation| {
                    operation.field("kind", kind)?;
                    operation.field("absolute", absolute)
                }),
            Self::Copy
            | Self::CopyScales
            | Self::CopySparseMetadata
            | Self::Commit
            | Self::Wait
            | Self::Load
            | Self::Store
            | Self::Release => formatter.write_str(self.name()),
        }
    }
}

impl ReferenceAccessOperation for TmemOperation {
    type Transform = ArrayReferenceTransform;

    fn base_input_count(&self) -> usize {
        match self {
            Self::Allocate { .. }
            | Self::AllocateInput { .. }
            | Self::AllocateScales { .. }
            | Self::AllocateSparseMetadata { .. } => 0,
            Self::Copy | Self::CopyScales | Self::CopySparseMetadata | Self::Store => 2,
            Self::Mma { .. } | Self::MmaFromTmem { .. } => 3,
            Self::MmaSparse { .. } => 4,
            Self::MmaSparseBlockScaled { .. } => 6,
            Self::MmaBlockScaled { .. } | Self::MmaNvfp4 { .. } => 5,
            Self::Commit | Self::Wait | Self::Load | Self::LoadReduce { .. } | Self::Release => 1,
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
            Self::Allocate { rows, columns, data_type } => {
                key.push(0);
                key.push(match data_type {
                    DataType::F32 => 0,
                    DataType::F16 => 1,
                    DataType::I32 => 2,
                    _ => {
                        return Err(TypeError::invalid(
                            "tensor memory accumulators require `i32`, `f16` or `f32` elements",
                        ));
                    }
                });
                key.extend_from_slice(&rows.to_le_bytes());
                key.extend_from_slice(&columns.to_le_bytes());
            }
            Self::AllocateInput { rows, columns, data_type } => {
                key.push(10);
                key.push(match data_type {
                    DataType::F16 => 0,
                    DataType::BF16 => 1,
                    DataType::I8 => 2,
                    DataType::F8E4M3FN => 3,
                    DataType::F8E5M2 => 4,
                    _ => return Err(TypeError::invalid("tensor memory input requires `i8`, `f16`, `bf16` or `fp8`")),
                });
                key.extend_from_slice(&rows.to_le_bytes());
                key.extend_from_slice(&columns.to_le_bytes());
            }
            Self::Copy => key.push(17),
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
            Self::AllocateSparseMetadata { rows, contraction } => {
                key.push(13);
                key.extend_from_slice(&rows.to_le_bytes());
                key.extend_from_slice(&contraction.to_le_bytes());
            }
            Self::CopySparseMetadata => key.push(14),
            Self::Mma { accumulate } => key.extend_from_slice(&[1, u8::from(*accumulate)]),
            Self::MmaFromTmem { accumulate } => key.extend_from_slice(&[11, u8::from(*accumulate)]),
            Self::MmaSparse { accumulate } => key.extend_from_slice(&[15, u8::from(*accumulate)]),
            Self::MmaSparseBlockScaled { accumulate } => key.extend_from_slice(&[16, u8::from(*accumulate)]),
            Self::MmaBlockScaled { accumulate } => key.extend_from_slice(&[8, u8::from(*accumulate)]),
            Self::MmaNvfp4 { accumulate } => key.extend_from_slice(&[9, u8::from(*accumulate)]),
            Self::Commit => key.push(2),
            Self::Wait => key.push(3),
            Self::Load => key.push(4),
            Self::LoadReduce { kind, absolute } => {
                let kind = match kind {
                    ReductionKind::Min => 0,
                    ReductionKind::Max => 1,
                    _ => return Err(TypeError::invalid("tensor memory loads can only reduce with `min` or `max`")),
                };
                key.extend_from_slice(&[18, kind, u8::from(*absolute)]);
            }
            Self::Store => key.push(12),
            Self::Release => key.push(5),
        }

        Ok(key)
    }

    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        Ok(match self {
            Self::Allocate { .. }
            | Self::AllocateInput { .. }
            | Self::AllocateScales { .. }
            | Self::AllocateSparseMetadata { .. } => KernelExtensionMemorySemantics::Allocation { output_index: 0 },
            Self::Copy
            | Self::CopyScales
            | Self::CopySparseMetadata
            | Self::Mma { .. }
            | Self::MmaFromTmem { .. }
            | Self::MmaSparse { .. }
            | Self::MmaSparseBlockScaled { .. }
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
            Self::Load | Self::LoadReduce { .. } | Self::Store => KernelExtensionMemorySemantics::Synchronous,
            Self::Release => KernelExtensionMemorySemantics::Release { input_index: 0 },
        })
    }
}

/// Tensor memory completion tokens require exactly one commit before their wait.
const TMEM_COMPLETION_PROTOCOL: KernelExtensionCompletionProtocol =
    KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").with_required_commit();

/// Returns the logical matrix shape described by a tensor memory allocation of packed selectors. Each 128-by-128 tile
/// occupies four of the 512 tensor memory columns in its block.
pub(super) fn sparse_shape(metadata: &ArrayType) -> Option<[usize; 2]> {
    let [rows, columns, height, bytes] = metadata.shape().dimensions() else { return None };
    let (rows, columns) = (rows.value()?, columns.value()?);
    (metadata.data_type() == DataType::U8
        && matches!(rows, 1 | 2)
        && (1..=128).contains(&columns)
        && height.value()? == 128
        && bytes.value()? == 16)
        .then_some([rows * 128, columns * 128])
}

/// Formats the selectors of a 2:4 sparse left-hand side input for `tcgen05` tensor memory.
///
/// For a logical matrix `[M, K]`, pass a `U8` array of shape `[M, K / 8]`. Each group of four elements retains two in
/// increasing position order. Each selector is a two-bit position within its group. One byte encodes two consecutive
/// groups, with the earliest selector in the low two bits.
///
/// ```text
/// positions       0 1 2 3    0 1 2 3
/// retained        ● · ● ·    · ● · ●
/// selectors         0 2        1 3
/// packed byte      11 01 10 00  =  0xd8
/// ```
///
/// The result has shape `[M / 128, K / 128, 128, 16]`. Each tile contains the selectors for 128 rows and 128
/// contraction elements. The order within a tile depends on `input_type`, the element type of the left-hand side input.
/// `I8`, `F8E4M3FN` and `F8E5M2` keep the original order. For `BF16` and `F16`, groups of eight rows exchange places
/// with pairs of bytes. Both formats preserve every selector bit.
///
/// This helper only rearranges the bytes. [`TmemOperation::CopySparseMetadata`] checks the selectors and issues the
/// tensor memory copies. The helper accepts ordinary arrays and staged kernel values. The [`Reshape`] and [`Transpose`]
/// operations also work on [`ArrayType`] to compute the destination type before tracing.
///
/// [`Nvfp4Sparse`](GpuOperation::Nvfp4Sparse) uses a separate 4:8 encoding. Pass its row-major metadata directly
/// to the operation.
///
/// # Errors
///
/// Returns a [`ProgramError`] for an unsupported `input_type`, metadata other than a static `U8` matrix, or a logical
/// extent that is not a positive multiple of 128. Propagates reshape and transpose errors.
pub fn format_tmem_sparse_metadata<V>(metadata: &V, input_type: DataType) -> Result<V, ProgramError>
where
    V: Typed<Type: ArrayMemberType> + Reshape + Transpose,
{
    let r#type = metadata.r#type();
    let array = r#type.as_array_type()?;
    let Some([rows, bytes]) = matrix_shape(array).filter(|_| array.data_type() == DataType::U8) else {
        return Err(TypeError::invalid("sparse metadata requires a static `u8` matrix of packed selectors").into());
    };

    if rows == 0 || bytes == 0 || !rows.is_multiple_of(128) || !bytes.is_multiple_of(16) {
        return Err(TypeError::invalid(
            "sparse metadata requires a positive multiple of 128 rows and a positive multiple of 16 bytes per row",
        )
        .into());
    }

    let row_tiles = rows / 128;
    let column_tiles = bytes / 16;
    match input_type {
        DataType::I8 | DataType::F8E4M3FN | DataType::F8E5M2 => {
            metadata.reshape([row_tiles, 128, column_tiles, 16])?.transpose([0, 2, 1, 3])
        }
        DataType::BF16 | DataType::F16 => {
            // Exchange bit 3 of the row with bit 1 of the byte column. A selector pair never crosses a byte.
            metadata
                .reshape([row_tiles, 8, 2, 8, column_tiles, 4, 2, 2])?
                .transpose([0, 4, 1, 6, 3, 5, 2, 7])?
                .reshape([row_tiles, column_tiles, 128, 16])
        }
        _ => {
            Err(TypeError::invalid("sparse metadata requires `i8`, `bf16`, `f16`, `f8e4m3fn` or `f8e5m2` inputs")
                .into())
        }
    }
}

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
        Add, Array, ArrayReferenceTransformIndex, Context, ConvertElementType, InstructionId, ReferenceRead,
        ReferenceRoot, ReferenceWrite, RegionId, check_operation_type_inference,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompiler, KernelContextExtension, KernelDefinition, KernelError,
        KernelInitializationError, KernelParameter, KernelParameterAccess, KernelSchedule,
    };
    use ryft_mlir::dialects::nvvm::Tcgen05CpShape;
    use ryft_mlir::{Attribute, Context as MlirContext, Operation as MlirOperation, OperationResultRef, Value};

    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::tests::named_operations;
    use crate::kernels::gpu::{Compiler, ExplicitKernel, Options, Target};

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
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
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
        let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
        assert_eq!(allocate.to_string(), "mosaic_gpu.tmem.allocate [rows=128, columns=32, data_type=f32]");
        let input = TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::BF16 };
        assert_eq!(input.to_string(), "mosaic_gpu.tmem.allocate_input [rows=128, columns=64, data_type=bf16]");
        let scales = TmemOperation::AllocateScales { rows: 128, blocks: 4, data_type: DataType::F8E4M3FN };
        assert_eq!(scales.to_string(), "mosaic_gpu.tmem.allocate_scales [rows=128, blocks=4, data_type=f8e4m3fn]");
        assert_eq!(TmemOperation::Mma { accumulate: true }.to_string(), "mosaic_gpu.tmem.mma [accumulate=true]");
        let load = TmemOperation::LoadReduce { kind: ReductionKind::Min, absolute: true };
        assert_eq!(load.to_string(), "mosaic_gpu.tmem.load_reduce [kind=min, absolute=true]");

        let different = TmemOperation::Allocate { rows: 128, columns: 64, data_type: DataType::F32 };
        assert_eq!(allocate, TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 });
        assert_ne!(allocate, different);
        let values = HashMap::from([(allocate, 1), (different, 2)]);
        assert_eq!(values[&TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 }], 1);
    }

    #[test]
    fn test_tmem_operation_issue() {
        // A single launch covers the whole logical tile. In a cluster the second block sees different rows.
        for (rows, product) in [
            (128, TmemOperation::MmaFromTmem { accumulate: false }),
            (256, TmemOperation::Mma { accumulate: false }),
            (128, TmemOperation::MmaBlockScaled { accumulate: false }),
            (256, TmemOperation::MmaNvfp4 { accumulate: false }),
        ] {
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap()
                .with_maximum_shared_memory_bytes(225 * 1024)
                .unwrap();
            let packed = matches!(product, TmemOperation::MmaNvfp4 { .. });
            let mxfp8 = matches!(product, TmemOperation::MmaBlockScaled { .. });
            let dense = |rows, columns, data_type| {
                Array::matrix(rows, columns, vec![1.0f32; rows * columns])
                    .unwrap()
                    .convert_element_type(data_type)
                    .unwrap()
            };
            let mut inputs = if packed {
                vec![
                    Array::matrix(rows, 32, vec![0x22u8; rows * 32]).unwrap(),
                    Array::matrix(32, 32, vec![0x22u8; 32 * 32]).unwrap(),
                    dense(rows, 4, DataType::F8E4M3FN),
                    dense(32, 4, DataType::F8E4M3FN),
                ]
            } else if mxfp8 {
                vec![
                    dense(rows, 32, DataType::F8E4M3FN),
                    dense(32, 32, DataType::F8E4M3FN),
                    dense(rows, 1, DataType::F8E8M0FNU),
                    dense(32, 1, DataType::F8E8M0FNU),
                ]
            } else {
                vec![dense(rows, 32, DataType::BF16), dense(32, 32, DataType::BF16)]
            };
            if rows == 256 {
                let index = if packed { 2 } else { 0 };
                let columns = if packed { 4 } else { 32 };
                let values = [vec![1.0f32; 128 * columns], vec![-1.0; 128 * columns]].concat();
                inputs[index] = Array::matrix(rows, columns, values)
                    .unwrap()
                    .convert_element_type(inputs[index].r#type().data_type())
                    .unwrap();
            }

            let mut parameters = inputs
                .iter()
                .map(|array| {
                    KernelParameter::whole_array(array.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
                })
                .collect::<Vec<_>>();
            let output = ArrayType::new_static(DataType::F32, [rows, 32]);
            parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let (kernel, choice) = ExplicitKernel::trace(call, &target, |kernel, references, _| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let complete = |tokens: &[_]| -> Result<(), ProgramError> {
                    bind(TmemOperation::Commit, tokens)?;
                    bind(TmemOperation::Wait, tokens)?;
                    Ok(())
                };

                let rows = rows as u16;
                let mut allocations = Vec::new();
                if matches!(product, TmemOperation::MmaFromTmem { .. }) {
                    let allocate = TmemOperation::AllocateInput { rows, columns: 32, data_type: DataType::BF16 };
                    let input = bind(allocate, &[])?.remove(0);
                    MatrixRef::tmem(&input)?.store(&references[0].read()?)?;
                    allocations.push(input);
                }
                if packed || mxfp8 {
                    for (index, rows) in [(2, rows), (3, 32)] {
                        let blocks = if packed { 4 } else { 1 };
                        let data_type = inputs[index].r#type().data_type();
                        let scales = bind(TmemOperation::AllocateScales { rows, blocks, data_type }, &[])?.remove(0);
                        complete(&bind(TmemOperation::CopyScales, &[references[index].read()?, scales.clone()])?)?;
                        allocations.push(scales);
                    }
                }

                let allocation = bind(TmemOperation::Allocate { rows, columns: 32, data_type: DataType::F32 }, &[])?;
                let left = if let [input] = &allocations[..] {
                    MatrixRef::tmem(input)?
                } else {
                    MatrixRef::new(&references[0])?
                };
                let right = MatrixRef::new(&references[1])?;
                let scales = (allocations.len() == 2).then(|| [&allocations[0], &allocations[1]]);
                let token = product.issue(&left, &right, scales, None, &allocation[0])?;
                complete(&[token])?;
                let result = MatrixRef::tmem(&allocation[0])?.load()?;
                for reference in allocations.into_iter().chain(allocation) {
                    bind(TmemOperation::Release, &[reference])?;
                }

                // A single warp can use the loaded matrix after the whole block releases its allocations.
                let output = if mxfp8 { kernel.warps(1..2, || result.add(&result))? } else { result };
                references[inputs.len()].write(&output)
            })
            .unwrap();
            let options = Options::default().with_loop_schedule(choice);
            Compiler.compile(&kernel.verify().unwrap(), &target, &options, &KernelSchedule::default()).unwrap();

            let value = if packed || mxfp8 { 64.0f32 } else { 32.0 };
            let mut expected = vec![value; rows * 32];
            expected[128 * 32..].fill(-value);
            assert_eq!(kernel.interpret(inputs, 1), Ok(vec![Array::matrix(rows, 32, expected).unwrap()]));
        }
    }

    #[test]
    fn test_tmem_operation_issue_transformed_input() {
        // The transpose of a square matrix preserves its type. Dropping the view would silently change the product.
        let right = ArrayType::new_static(DataType::BF16, [128, 32]);
        let parameter = KernelParameter::whole_array(right, KernelParameterAccess::ReadOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let result = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            let input = TmemOperation::AllocateInput { rows: 128, columns: 128, data_type: DataType::BF16 };
            let output = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
            let input = context.bind(Extension(Tmem(input)), vec![], &[])?.remove(0);
            let output = context.bind(Extension(Tmem(output)), vec![], &[])?.remove(0);
            let left = MatrixRef::tmem(&input)?.transpose();
            let right = MatrixRef::new(&references[0])?;
            let product = TmemOperation::MmaFromTmem { accumulate: false };
            product.issue(&left, &right, None, None, &output)?;
            Ok(())
        });
        assert_eq!(
            result.unwrap_err(),
            KernelError::Program(ProgramError::Type(TypeError::invalid(
                "a tensor memory input must use its entire allocation",
            ))),
        );
    }

    #[test]
    fn test_tmem_operation_issue_invalid_arguments() {
        // A missing or superfluous allocation must fail before the product reads its matrices.
        let input = ArrayType::new_static(DataType::BF16, [128, 32]);
        let parameter = KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap();
        for (product, scaled, sparse) in [
            (TmemOperation::Mma { accumulate: false }, false, true),
            (TmemOperation::Mma { accumulate: false }, true, false),
            (TmemOperation::MmaSparse { accumulate: false }, false, false),
            (TmemOperation::MmaSparseBlockScaled { accumulate: false }, false, true),
            (TmemOperation::MmaBlockScaled { accumulate: false }, false, false),
            (TmemOperation::Load, false, false),
        ] {
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter.clone()]).unwrap();
            let result = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let input = &references[0];
                let matrix = MatrixRef::new(input)?;
                let scales = scaled.then_some([input, input]);
                product.issue(&matrix, &matrix, scales, sparse.then_some(input), input)?;
                Ok(())
            });
            assert_eq!(
                result.unwrap_err(),
                KernelError::Program(ProgramError::Type(TypeError::invalid(
                    "tensor memory issue requires a matrix product with exactly the scales and metadata that it reads",
                ))),
            );
        }
    }

    #[test]
    fn test_tmem_operation_issue_sparse() {
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();

        for (left_type, right_type, accumulator, rows, columns, scaled) in [
            (DataType::BF16, DataType::BF16, DataType::F32, 128, 128, false),
            (DataType::F16, DataType::F16, DataType::F16, 128, 32, false),
            (DataType::I8, DataType::I8, DataType::I32, 256, 64, false),
            (DataType::F8E4M3FN, DataType::F8E5M2, DataType::F32, 256, 32, false),
            (DataType::F8E5M2, DataType::F8E4M3FN, DataType::F16, 256, 64, false),
            (DataType::F8E5M2, DataType::F8E4M3FN, DataType::F32, 256, 128, true),
        ] {
            let target = target.clone().with_blocks_per_cluster((rows / 128) as u32).unwrap();
            let accumulate = columns < 128;

            // Each case uses four instructions. Exercise every selector byte. Multiplication by selected columns of the
            // identity exposes the positions of the retained values in all four groups.
            let contraction = 4 * (512 / left_type.bit_width());
            let codes = (0..rows * contraction / 8).map(|i| (i * 73 + i / 16) as u8).collect::<Vec<_>>();
            let retained = (0..rows * contraction / 2).map(|i| (i % 13) as f32 - 6.0).collect::<Vec<_>>();
            let mut dense = vec![0.0f32; rows * contraction];
            for (i, pair) in retained.as_chunks::<2>().0.iter().enumerate() {
                let code = (codes[i / 2] >> (4 * (i % 2))) & 15;
                let [first, second] = match code {
                    8 => [0, 2],
                    9 => [1, 2],
                    12 => [0, 3],
                    13 => [1, 3],
                    14 => [2, 3],
                    _ => [0, 1],
                };
                dense[4 * i + first] = pair[0];
                dense[4 * i + second] = pair[1];
            }

            let selected = |column: usize| column * 73 % contraction;
            let identity = (0..contraction * columns)
                .map(|i| f32::from(i / columns == selected(i % columns)))
                .collect::<Vec<_>>();
            let left = Array::matrix(rows, contraction / 2, retained).unwrap().convert_element_type(left_type).unwrap();
            let right = Array::matrix(contraction, columns, identity.clone())
                .unwrap()
                .convert_element_type(right_type)
                .unwrap();
            let metadata = Array::matrix(rows, contraction / 8, codes).unwrap();
            let mut inputs = vec![left, right, metadata];
            if accumulate {
                let initial = Array::matrix(rows, columns, identity.clone()).unwrap();
                inputs.push(initial.convert_element_type(accumulator).unwrap());
            }
            if scaled {
                for size in [rows, columns] {
                    let scales = (0..size * 4).map(|i| (1 << (i % 4)) as f32).collect::<Vec<_>>();
                    let scales =
                        Array::matrix(size, 4, scales).unwrap().convert_element_type(DataType::F8E8M0FNU).unwrap();
                    inputs.push(scales);
                }
            }

            let mut parameters = inputs
                .iter()
                .map(|array| {
                    KernelParameter::whole_array(array.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
                })
                .collect::<Vec<_>>();
            let output = ArrayType::new_static(accumulator, [rows, columns]);
            parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let tile = format_tmem_sparse_metadata(&references[2].read()?, left_type)?;
                let allocate =
                    TmemOperation::Allocate { rows: rows as u16, columns: columns as u16, data_type: accumulator };
                let destination = bind(allocate, &[])?.remove(0);
                let allocate =
                    TmemOperation::AllocateSparseMetadata { rows: rows as u16, contraction: contraction as u16 };
                let metadata = bind(allocate, &[])?.remove(0);

                if accumulate {
                    bind(TmemOperation::Store, &[references[3].read()?, destination.clone()])?;
                }

                let mut allocations = Vec::new();
                if scaled {
                    for (i, rows) in [rows, columns].into_iter().enumerate() {
                        let allocate = TmemOperation::AllocateScales {
                            rows: rows as u16,
                            blocks: 4,
                            data_type: DataType::F8E8M0FNU,
                        };
                        let scale = bind(allocate, &[])?.remove(0);
                        let copy = bind(TmemOperation::CopyScales, &[references[3 + i].read()?, scale.clone()])?;
                        bind(TmemOperation::Commit, &copy)?;
                        bind(TmemOperation::Wait, &copy)?;
                        allocations.push(scale);
                    }
                }

                let copy = bind(TmemOperation::CopySparseMetadata, &[tile, metadata.clone()])?;
                bind(TmemOperation::Commit, &copy)?;
                bind(TmemOperation::Wait, &copy)?;

                let left = MatrixRef::new(&references[0])?;
                let right = MatrixRef::new(&references[1])?;
                let token = if let [left_scales, right_scales] = &allocations[..] {
                    let product = TmemOperation::MmaSparseBlockScaled { accumulate };
                    product.issue(&left, &right, Some([left_scales, right_scales]), Some(&metadata), &destination)?
                } else {
                    let product = TmemOperation::MmaSparse { accumulate };
                    product.issue(&left, &right, None, Some(&metadata), &destination)?
                };
                bind(TmemOperation::Commit, std::slice::from_ref(&token))?;
                bind(TmemOperation::Wait, &[token])?;
                allocations.push(metadata);
                for allocation in allocations {
                    bind(TmemOperation::Release, &[allocation])?;
                }

                let result = bind(TmemOperation::Load, std::slice::from_ref(&destination))?;
                bind(TmemOperation::Release, &[destination])?;
                references.last().unwrap().write(&result[0])
            })
            .unwrap();

            let expected = (0..rows * columns)
                .map(|i| {
                    let k = selected(i % columns);
                    let scale = if scaled { (1 << (k / 64)) as f32 } else { 1.0 };
                    dense[i / columns * contraction + k] * scale * scale + if accumulate { identity[i] } else { 0.0 }
                })
                .collect::<Vec<_>>();
            let expected = Array::matrix(rows, columns, expected).unwrap().convert_element_type(accumulator).unwrap();
            let kernel = definition.verify().unwrap();
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected]));

            // A copy fills four metadata columns. A 16-bit issue selects one column of its pair. An 8-bit issue
            // consumes both and leaves the selector at zero.
            let context = MlirContext::new();
            let module = Compiler
                .module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();
            let copy = if scaled {
                named_operations::<4>(&module, "nvvm.tcgen05.cp")[2]
            } else if contraction == 256 {
                named_operations::<2>(&module, "nvvm.tcgen05.cp")[0]
            } else {
                named_operations::<1>(&module, "nvvm.tcgen05.cp")[0]
            };
            let shape = context.nvvm_tcgen05_cp_shape_attribute(Tcgen05CpShape::Shape128x128b).unwrap();
            assert_eq!(copy.attribute("shape").unwrap(), Some(shape.as_ref()));
            let issues = named_operations::<4>(&module, "llvm.call_intrinsic");
            let selectors = issues.map(|issue| {
                assert_eq!(
                    issue.string_attribute("intrin").unwrap().string().as_str(),
                    Ok(if scaled {
                        "llvm.nvvm.tcgen05.mma.sp.shared.mxf8f6f4.block_scale.block32"
                    } else {
                        "llvm.nvvm.tcgen05.mma.sp.shared"
                    })
                );
                let descriptor =
                    issue.operand_value(3).unwrap().cast::<OperationResultRef>().unwrap().operation().unwrap();
                let descriptor = descriptor.integer_attribute("value").unwrap().signless_value();
                if !scaled {
                    let code = match accumulator {
                        DataType::F16 => 0,
                        DataType::F32 => 1,
                        _ => 2,
                    };
                    assert_eq!((descriptor >> 4) & 3, code);
                }
                descriptor & 7
            });
            assert_eq!(selectors, if contraction == 256 { [4; 4] } else { [4, 5, 4, 5] });
        }
    }

    #[test]
    fn test_tmem_operation_type_inference() {
        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [128, 32])));
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        assert_eq!(
            TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 }.infer_output_types(&[], &[]),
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
            TmemOperation::Allocate { rows: 128, columns: 48, data_type: DataType::F32 }.infer_output_types(&[], &[]),
            Err(TypeError::invalid("tensor memory columns must be a power of two in `[32, 512]`")),
        );
        assert_eq!(
            TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::BF16 }.infer_output_types(&[], &[]),
            Err(TypeError::invalid("tensor memory accumulators require `i32`, `f16` or `f32` elements")),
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
    fn test_tmem_operation_type_inference_accumulation_type() {
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        let selectors = ArrayType::new_static(DataType::U8, [1, 1, 128, 16]);
        for (input, accumulator, supported) in [
            (DataType::I8, DataType::I32, true),
            (DataType::I8, DataType::F16, false),
            (DataType::I8, DataType::F32, false),
            (DataType::F16, DataType::I32, false),
            (DataType::F16, DataType::F16, true),
            (DataType::F16, DataType::F32, true),
            (DataType::BF16, DataType::I32, false),
            (DataType::BF16, DataType::F16, false),
            (DataType::BF16, DataType::F32, true),
            (DataType::F8E4M3FN, DataType::I32, false),
            (DataType::F8E4M3FN, DataType::F16, true),
            (DataType::F8E5M2, DataType::F32, true),
        ] {
            let array = |shape| ArrayIrType::Array(ArrayType::new_static(input, shape));
            let matrix = ArrayType::new_static(accumulator, [128, 32]);
            let reference = ArrayIrType::Reference(ReferenceType::new(matrix.clone()));
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: accumulator };
            assert_eq!(allocate.infer_output_types(&[], &[]), Ok(vec![reference.clone()]));
            assert_eq!(
                TmemOperation::Load.infer_output_types(std::slice::from_ref(&reference), &[]),
                Ok(vec![matrix.clone().into()]),
            );
            let store = [matrix.into(), reference.clone()];
            assert_eq!(TmemOperation::Store.infer_output_types(&store, &[]), Ok(vec![]));

            let expected = if supported {
                Ok(vec![token.clone()])
            } else {
                Err(TypeError::invalid(format!(
                    "tensor memory products of `{input}` matrices cannot accumulate in `{accumulator}`",
                )))
            };
            let inputs = [array([128, 32]), array([32, 32]), reference.clone()];
            assert_eq!(TmemOperation::Mma { accumulate: true }.infer_output_types(&inputs, &[]), expected);
            let metadata = ReferenceType::new(selectors.clone()).into();
            let inputs = [array([128, 64]), array([128, 32]), metadata, reference];
            assert_eq!(TmemOperation::MmaSparse { accumulate: true }.infer_output_types(&inputs, &[]), expected);
        }

        // The format of each FP8 input is independent, but both must be FP8. An instruction consumes 32 bytes per row.
        // Sixteen `I8` elements fill only half of them.
        let array = |data_type, shape| ArrayIrType::Array(ArrayType::new_static(data_type, shape));
        let reference = |data_type| ReferenceType::new(ArrayType::new_static(data_type, [128, 32])).into();
        let message = "tensor memory multiplication requires matching `i8`, `f16` or `bf16` or two `fp8` arrays of \
                       shape `[M, K]` and `[K, N]` and a reference `[M, N]`, with `M` in `{128, 256}`, positive `K` \
                       divisible by 16, or 32 for 8-bit elements, and `N` a power of two in `[32, 256]`";
        let mixed = [array(DataType::F8E5M2, [128, 32]), array(DataType::F8E4M3FN, [32, 32])];
        let incompatible = array(DataType::I8, [32, 32]);
        let short = [array(DataType::I8, [128, 16]), array(DataType::I8, [16, 32])];
        check_operation_type_inference!(
            operation = TmemOperation::Mma { accumulate: false },
            cases = [
                {
                    input_types = [mixed[0].clone(), mixed[1].clone(), reference(DataType::F16)],
                    output_types = [token.clone()],
                },
                { input_types = [mixed[0].clone(), incompatible, reference(DataType::F32)], error = message },
                { input_types = [short[0].clone(), short[1].clone(), reference(DataType::I32)], error = message },
            ],
        );
        check_operation_type_inference!(
            operation = TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: false },
            cases = [{
                input_types = [reference(DataType::I32)],
                error = "tensor memory loads can only reduce `f32` accumulators",
            }],
        );
    }

    #[test]
    fn test_tmem_operation_type_inference_input() {
        let left = ArrayType::new_static(DataType::BF16, [128, 64]);
        let input = ArrayIrType::Reference(ReferenceType::new(left.clone()));
        let right = ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [64, 32]));
        let accumulator = ArrayType::new_static(DataType::F32, [128, 32]);
        let destination = ArrayIrType::Reference(ReferenceType::new(accumulator.clone()));
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        let fp8 = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F8E4M3FN, [128, 64])));
        let half = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F16, [128, 32])));

        check_operation_type_inference!(
            operation = TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::BF16 },
            cases = [{ input_types = [], output_types = [input.clone()] }],
        );

        // Four 8-bit elements share a physical column, so an allocation of the same width holds twice as many elements.
        for (data_type, columns, supported) in [
            (DataType::F16, 48, false),
            (DataType::F16, 1024, true),
            (DataType::F16, 2048, false),
            (DataType::I8, 32, false),
            (DataType::I8, 64, true),
            (DataType::I8, 2048, true),
            (DataType::F8E4M3FN, 32, false),
            (DataType::F8E4M3FN, 64, true),
            (DataType::F8E5M2, 2048, true),
            (DataType::F32, 64, false),
        ] {
            let array = ArrayType::new_static(data_type, [128, usize::from(columns)]);
            let expected = if supported {
                Ok(vec![ReferenceType::new(array).into()])
            } else {
                Err(TypeError::invalid(
                    "tensor memory input requires 128 or 256 rows and a column count that is a power of two, in \
                     `[32, 1024]` for `f16` or `bf16` elements or in `[64, 2048]` for `i8` or `fp8` elements",
                ))
            };
            let operation = TmemOperation::AllocateInput { rows: 128, columns, data_type };
            assert_eq!(operation.infer_output_types(&[], &[]), expected);
        }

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
                    output_types = [token.clone()],
                },
                {
                    input_types = [fp8.clone(), ArrayType::new_static(DataType::F8E5M2, [64, 32]).into(), half],
                    output_types = [token.clone()],
                },
                {
                    input_types = [fp8.clone(), right.clone(), destination.clone()],
                    error = "`mosaic_gpu.tmem.mma_from_tmem` requires matching or `fp8` input element types, shapes \
                             `[M, K]` and `[K, N]` and a destination `[M, N]`, with `N` a power of two in `[32, 256]`",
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

        // This `F8E4M3FN` reference type can describe an input or scales, so inference accepts every kind of write.
        for operation in [TmemOperation::Store, TmemOperation::Copy, TmemOperation::CopyScales] {
            let source = ArrayType::new_static(DataType::F8E4M3FN, [128, 64]).into();
            let expected = if operation == TmemOperation::Store { vec![] } else { vec![token.clone()] };
            assert_eq!(operation.infer_output_types(&[source, fp8.clone()], &[]), Ok(expected));
        }
    }

    #[test]
    fn test_tmem_operation_type_inference_copy() {
        let matrix = ArrayType::new_static(DataType::F32, [256, 64]);
        let input = matrix.clone().with_data_type(DataType::F16);
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        let destination = ArrayIrType::Reference(ReferenceType::new(matrix.clone()));
        check_operation_type_inference!(
            operation = TmemOperation::Copy,
            cases = [
                { input_types = [matrix.into(), destination.clone()], output_types = [token.clone()] },
                {
                    input_types = [input.clone().into(), ReferenceType::new(input.clone()).into()],
                    output_types = [token],
                },
                {
                    input_types = [input.into(), destination],
                    error = "tensor memory copy requires a matching immutable array source",
                },
            ],
        );
    }

    #[test]
    fn test_tmem_operation_type_inference_load_reduce() {
        let matrix = ArrayType::new_static(DataType::F32, [128, 32]);
        let reference = ArrayIrType::Reference(ReferenceType::new(matrix.clone()));
        check_operation_type_inference!(
            operation = TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: false },
            cases = [
                {
                    input_types = [reference.clone()],
                    output_types = [matrix.into(), ArrayType::new_static(DataType::F32, [128]).into()],
                },
                {
                    input_types = [ReferenceType::new(ArrayType::new_static(DataType::BF16, [128, 32])).into()],
                    error = "tensor memory access requires an `i32`, `f16` or `f32` accumulator with 128 or 256 rows \
                             and a column count that is a power of two in `[32, 512]`",
                },
            ],
        );
        check_operation_type_inference!(
            operation = TmemOperation::LoadReduce { kind: ReductionKind::Sum, absolute: true },
            cases = [{
                input_types = [reference],
                error = "tensor memory loads can only reduce with `min` or `max`",
            }],
        );
    }

    #[test]
    fn test_tmem_operation_type_inference_sparse() {
        let tile = ArrayType::new_static(DataType::U8, [1, 1, 128, 16]);
        let metadata = ArrayIrType::Reference(ReferenceType::new(tile.clone()));
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        check_operation_type_inference!(
            operation = TmemOperation::AllocateSparseMetadata { rows: 256, contraction: 192 },
            cases = [{
                input_types = [],
                error = "sparse metadata requires 128 or 256 rows and a positive multiple of 128 contraction positions \
                         up to 16384",
            }],
        );
        check_operation_type_inference!(
            operation = TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 128 },
            cases = [{ input_types = [], output_types = [metadata.clone()] }],
        );
        check_operation_type_inference!(
            operation = TmemOperation::CopySparseMetadata,
            cases = [
                { input_types = [tile.into(), metadata.clone()], output_types = [token.clone()] },
                {
                    input_types = [ArrayType::new_static(DataType::U8, [128, 16]).into(), metadata.clone()],
                    error = "sparse metadata copy requires a formatted `u8` tile and a matching metadata allocation",
                },
            ],
        );

        let left = ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [128, 64]));
        let right = ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [128, 128]));
        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [128, 128])));
        check_operation_type_inference!(
            operation = TmemOperation::MmaSparse { accumulate: true },
            cases = [
                {
                    input_types = [left.clone(), right.clone(), metadata.clone(), destination.clone()],
                    output_types = [token],
                },
                {
                    input_types = [left, right.clone(), destination.clone(), destination.clone()],
                    error = "sparse multiplication requires a tensor memory metadata tile",
                },
                {
                    input_types = [right.clone(), right, metadata.clone(), destination.clone()],
                    error = "sparse multiplication requires matching `i8`, `f16` or `bf16` or two `fp8` inputs \
                             `[M, K / 2]` and `[K, N]`, a destination `[M, N]` and `N` in `{32, 64, 128, 256}`",
                },
            ],
        );

        // A sparse scale spans 64 logical positions, twice the width of a dense FP8 scale.
        let array = |shape| ArrayType::new_static(DataType::F8E4M3FN, shape).into();
        let scale = |blocks| ReferenceType::new(ArrayType::new_static(DataType::F8E8M0FNU, [128, blocks])).into();
        let half = ReferenceType::new(ArrayType::new_static(DataType::F16, [128, 128])).into();
        let message = "block-scaled sparse multiplication requires `fp8` inputs, `f8e8m0fnu` scales per 64 logical \
                       contraction positions and an `f32` destination";
        check_operation_type_inference!(
            operation = TmemOperation::MmaSparseBlockScaled { accumulate: false },
            cases = [
                {
                    input_types = [
                        array([128, 64]),
                        array([128, 128]),
                        scale(2),
                        scale(4),
                        metadata.clone(),
                        destination,
                    ],
                    error = message,
                },
                {
                    input_types = [array([128, 64]), array([128, 128]), scale(2), scale(2), metadata, half],
                    error = message,
                },
            ],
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
                "tensor memory access requires an `i32`, `f16` or `f32` accumulator with 128 or 256 rows and a column \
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
        let accumulator = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
        let input = TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F16 };
        let scales = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU };
        assert_eq!(accumulator.effects().reference_effects(), &[allocation]);
        assert_eq!(input.effects().reference_effects(), &[allocation]);
        assert_eq!(scales.effects().reference_effects(), &[allocation]);
        assert_eq!(
            TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 128 }.effects().reference_effects(),
            &[allocation]
        );
        for copy in [TmemOperation::Copy, TmemOperation::CopyScales, TmemOperation::CopySparseMetadata] {
            assert_eq!(
                copy.effects().reference_effects(),
                &[ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Write }, allocation],
            );
        }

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
            assert_eq!(
                TmemOperation::MmaSparse { accumulate }.effects().reference_effects(),
                &[
                    ReferenceEffect::Access { input_index: 2, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 3, mode },
                    allocation,
                ],
            );
            let scaled = [
                ReferenceEffect::Access { input_index: 2, mode: ReferenceAccessMode::Read },
                ReferenceEffect::Access { input_index: 3, mode: ReferenceAccessMode::Read },
                ReferenceEffect::Access { input_index: 4, mode },
                allocation,
            ];
            assert_eq!(TmemOperation::MmaBlockScaled { accumulate }.effects().reference_effects(), &scaled);
            assert_eq!(TmemOperation::MmaNvfp4 { accumulate }.effects().reference_effects(), &scaled);
            assert_eq!(
                TmemOperation::MmaSparseBlockScaled { accumulate }.effects().reference_effects(),
                &[
                    ReferenceEffect::Access { input_index: 2, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 3, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 4, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 5, mode },
                    allocation,
                ],
            );
        }

        let consume = ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume };
        assert_eq!(TmemOperation::Commit.effects().reference_effects(), &[read]);
        assert_eq!(TmemOperation::Wait.effects().reference_effects(), &[consume]);
        assert_eq!(TmemOperation::Load.effects().reference_effects(), &[read]);
        let load = TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: true };
        assert_eq!(load.effects().reference_effects(), &[read]);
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
            (TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 }, &[0, 0, 128, 0, 32, 0]),
            (TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F16 }, &[0, 1, 128, 0, 32, 0]),
            (TmemOperation::Allocate { rows: 256, columns: 512, data_type: DataType::I32 }, &[0, 2, 0, 1, 0, 2]),
            (
                TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F16 },
                &[10, 0, 128, 0, 64, 0],
            ),
            (
                TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::BF16 },
                &[10, 1, 128, 0, 64, 0],
            ),
            (TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::I8 }, &[10, 2, 128, 0, 64, 0]),
            (
                TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F8E4M3FN },
                &[10, 3, 128, 0, 64, 0],
            ),
            (
                TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F8E5M2 },
                &[10, 4, 128, 0, 64, 0],
            ),
            (unsigned, &[6, 0, 128, 0, 1, 0]),
            (signed, &[6, 1, 128, 0, 1, 0]),
            (
                TmemOperation::AllocateScales { rows: 256, blocks: 2, data_type: DataType::F8E8M0FNU },
                &[6, 0, 0, 1, 2, 0],
            ),
            (TmemOperation::CopyScales, &[7]),
            (TmemOperation::Copy, &[17]),
            (TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 128 }, &[13, 128, 0, 128, 0]),
            (TmemOperation::CopySparseMetadata, &[14]),
            (TmemOperation::Mma { accumulate: false }, &[1, 0]),
            (TmemOperation::Mma { accumulate: true }, &[1, 1]),
            (TmemOperation::MmaFromTmem { accumulate: false }, &[11, 0]),
            (TmemOperation::MmaFromTmem { accumulate: true }, &[11, 1]),
            (TmemOperation::MmaSparse { accumulate: false }, &[15, 0]),
            (TmemOperation::MmaSparse { accumulate: true }, &[15, 1]),
            (TmemOperation::MmaSparseBlockScaled { accumulate: true }, &[16, 1]),
            (TmemOperation::MmaBlockScaled { accumulate: false }, &[8, 0]),
            (TmemOperation::MmaBlockScaled { accumulate: true }, &[8, 1]),
            (TmemOperation::MmaNvfp4 { accumulate: false }, &[9, 0]),
            (TmemOperation::MmaNvfp4 { accumulate: true }, &[9, 1]),
            (TmemOperation::Commit, &[2]),
            (TmemOperation::Wait, &[3]),
            (TmemOperation::Load, &[4]),
            (TmemOperation::LoadReduce { kind: ReductionKind::Min, absolute: true }, &[18, 0, 1]),
            (TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: false }, &[18, 1, 0]),
            (TmemOperation::Store, &[12]),
            (TmemOperation::Release, &[5]),
        ];
        for &(operation, payload) in cases {
            let expected = [b"ryft-mosaic.gpu.tmem.v1\0".as_slice(), payload].concat();
            assert_eq!(operation.semantic_key(&mut |_| 0), Ok(expected));
        }

        let invalid = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::BF16 };
        assert_eq!(
            invalid.semantic_key(&mut |_| 0),
            Err(TypeError::invalid("tensor memory accumulators require `i32`, `f16` or `f32` elements")),
        );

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
            (TmemOperation::Allocate { rows: 128, columns: 64, data_type: DataType::F32 }, allocation),
            (TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F16 }, allocation),
            (TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type: DataType::F8E8M0FNU }, allocation),
            (TmemOperation::CopyScales, asynchronous),
            (TmemOperation::Copy, asynchronous),
            (TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 128 }, allocation),
            (TmemOperation::CopySparseMetadata, asynchronous),
            (TmemOperation::Mma { accumulate: true }, asynchronous),
            (TmemOperation::MmaFromTmem { accumulate: true }, asynchronous),
            (TmemOperation::MmaSparse { accumulate: false }, asynchronous),
            (TmemOperation::MmaSparseBlockScaled { accumulate: false }, asynchronous),
            (TmemOperation::MmaBlockScaled { accumulate: false }, asynchronous),
            (TmemOperation::MmaNvfp4 { accumulate: false }, asynchronous),
            (TmemOperation::Commit, KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }),
            (TmemOperation::Wait, KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol }),
            (TmemOperation::Load, KernelExtensionMemorySemantics::Synchronous),
            (
                TmemOperation::LoadReduce { kind: ReductionKind::Min, absolute: false },
                KernelExtensionMemorySemantics::Synchronous,
            ),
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
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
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

    #[test]
    fn test_format_tmem_sparse_metadata() {
        // Encode all six ordered pairs in both nibbles. Two tiles along each axis expose incorrect tile strides.
        let pairs = [0x4u8, 0x8, 0x9, 0xc, 0xd, 0xe];
        let bytes = (0..256 * 32).map(|i| pairs[i % 6] | (pairs[i / 6 % 6] << 4)).collect::<Vec<_>>();
        let input = Array::matrix(256, 32, bytes.clone()).unwrap();
        for input_type in [DataType::I8, DataType::BF16, DataType::F16, DataType::F8E4M3FN, DataType::F8E5M2] {
            let mut expected = vec![0u8; bytes.len()];
            for row in 0..256 {
                for column in 0..32 {
                    let tile = (row / 128) * 2 + column / 16;
                    let (mut r, mut c) = (row % 128, column % 16);
                    if input_type.bit_width() == 16 {
                        (r, c) = ((r & !8) | ((c & 2) << 2), (c & !2) | ((r & 8) >> 2));
                    }
                    expected[(tile * 128 + r) * 16 + c] = bytes[row * 32 + column];
                }
            }
            let expected = Array::vector(expected).unwrap().reshape([2, 2, 128, 16]).unwrap();
            assert_eq!(format_tmem_sparse_metadata(&input, input_type), Ok(expected));
        }
    }

    #[test]
    fn test_format_tmem_sparse_metadata_kernel() {
        let input = ArrayType::new_static(DataType::U8, [128, 16]);
        let output = format_tmem_sparse_metadata(&input, DataType::BF16).unwrap();
        let parameters = vec![
            KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let tile = format_tmem_sparse_metadata(&references[0].read()?, DataType::BF16)?;
            references[1].write(&tile)
        })
        .unwrap();

        // The first byte of row eight moves to the third byte of row zero.
        let mut bytes = vec![0xd8u8; 128 * 16];
        bytes[8 * 16] = 0x4d;
        let input = Array::matrix(128, 16, bytes.clone()).unwrap();
        bytes.swap(8 * 16, 2);
        let expected = Array::vector(bytes).unwrap().reshape([1, 1, 128, 16]).unwrap();
        assert_eq!(definition.interpret(vec![input], 1), Ok(vec![expected]));

        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        Compiler.compile(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
    }

    #[test]
    fn test_format_tmem_sparse_metadata_invalid_arguments() {
        let invalid = "sparse metadata requires a static `u8` matrix of packed selectors";
        let shape =
            "sparse metadata requires a positive multiple of 128 rows and a positive multiple of 16 bytes per row";
        for (input, reason) in [
            (ArrayType::new_static(DataType::U32, [128, 16]), invalid),
            (ArrayType::new_static(DataType::U8, [128, 8, 2]), invalid),
            (ArrayType::new_static(DataType::U8, [64, 16]), shape),
            (ArrayType::new_static(DataType::U8, [128, 15]), shape),
            (ArrayType::new_static(DataType::U8, [0, 16]), shape),
        ] {
            assert_eq!(
                format_tmem_sparse_metadata(&input, DataType::F16),
                Err(ProgramError::Type(TypeError::invalid(reason))),
            );
        }

        let input = ArrayType::new_static(DataType::U8, [128, 16]);
        assert_eq!(
            format_tmem_sparse_metadata(&input, DataType::F32),
            Err(ProgramError::Type(TypeError::invalid(
                "sparse metadata requires `i8`, `bf16`, `f16`, `f8e4m3fn` or `f8e5m2` inputs",
            ))),
        );
    }
}
