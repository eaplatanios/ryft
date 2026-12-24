//! Tensor memory transport on Blackwell GPUs using native NVVM instructions.
//!
//! Warp zero of each CTA allocates and releases tensor memory collectively. One thread of the first CTA issues matrix
//! products and commits their completion barriers. The four computation warps load their own 128 accumulator rows with
//! `tcgen05.ld.32x32b` and `wait::ld`. Complete output windows take those rows directly. A shared result requires each
//! CTA to gather its peer's rows before any thread can consume the full matrix.
//!
//! Each CTA needs the left scales for its own 128 rows and the right scales for every output column. The native
//! `32x128b.warpx4` copy replicates the scales across all four warps within the CTA. They become readable after the
//! explicit completion wait.
//!
//! Packed shared inputs use atoms of eight 32-byte rows with a 32-byte swizzle and 256-byte base alignment.
//! A right-hand side input already laid out as contiguous 8 by 8 cells can use the original shared tile without
//! swizzling. A left-hand side input in tensor memory packs two consecutive `F16` or `BF16` elements into each 32-bit
//! column. Shared memory descriptors follow [PTX ISA 8.8] §9.7.16.4.1–2 and the tensor memory layout follows
//! §9.7.16.10.2–5. Cross-thread ordering and shared memory proxy fences follow §9.7.16.6.4-5.
//!
//! [PTX ISA 8.8]: https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html

use ryft_core::{
    ArrayAddressing, ArrayReferenceTransform, ArraySliceAxis, ArrayType, DataType, InstructionId, ValueId,
};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, llvm, memref, nvvm, scf, vector};
use ryft_mlir::{Attribute, Block, DetachedBlock, Type, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::mma::MAX_DESCRIPTOR_STRIDE;
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::tiles::TileLayout;
use crate::kernels::gpu::lowering::{
    Buffer, KernelValue, Lowered, Lowering, Participants, Reference, Storage, append, shape,
};
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, SPECIALIZED_THREADS, Target, tensor_issuer};

/// Number of bytes in one native scale tile of 128 rows by four scale blocks.
const SCALE_TILE_BYTES: usize = 128 * 4;

/// A scale tile uses an unswizzled 128-byte stride and descriptor version one.
pub(super) const SCALE_DESCRIPTOR: u64 = (1 << 46) | (8 << 32);

/// A load reads a complete 32-column group before waiting. Only packed inputs can have fewer columns.
const LOAD_WIDTH: usize = 32;

/// A store can also write a packed input with just 16 columns.
const STORE_WIDTH: usize = 16;

/// A native tensor memory allocation, kept separate from ordinary memrefs and their address calculations.
#[derive(Clone)]
pub(super) struct Tmem<'c, 't> {
    /// Canonical allocation result used by lifetime and synchronization analysis.
    owner: ValueId,

    /// Pointer to the allocation in NVVM address space `6`.
    address: KernelValue<'c, 't>,

    /// Offset in 32-bit columns from the allocation used by synchronization checks.
    first_column: usize,

    /// Number of columns in this view, each with space for 128 `F32` elements.
    columns: usize,

    /// Sign bits of the scales whose magnitudes reside in tensor memory.
    scale_signs: Option<Buffer<'c, 't>>,
}

impl<'c, 't> Tmem<'c, 't> {
    /// Selects the logical owner and sign storage of a disjoint scale interval.
    pub(super) fn with_scale_signs(mut self, owner: ValueId, signs: Option<Buffer<'c, 't>>) -> Self {
        self.owner = owner;
        self.scale_signs = signs;
        self
    }

    /// Returns the sign bits to fold into the packed elements when the scales carry signs.
    pub(super) fn scale_signs(&self) -> Option<&Buffer<'c, 't>> {
        self.scale_signs.as_ref()
    }
}

/// One pending multiplication or scale copy and its shared completion barrier.
#[derive(Clone)]
pub(super) struct TmemToken<'c, 't> {
    /// Canonical completion token result.
    owner: ValueId,

    /// Shared mbarrier initialized for one completion arrival.
    barrier: KernelValue<'c, 't>,
}

/// Left-hand side input of a pipelined product.
pub(super) enum ProductInput<'c, 't> {
    /// Column address in tensor memory.
    Tensor(KernelValue<'c, 't>),

    /// Descriptor of an invariant matrix packed in shared memory.
    Shared(KernelValue<'c, 't>),
}

/// Checks the architecture and full participating CTA required by the initial pinned NVVM instruction set.
pub(super) fn admit(target: &Target) -> Result<(), Error> {
    if !matches!(target.compute_capability(), (10, 0) | (10, 1) | (11, 0)) {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` requires compute capability 10.0, 10.1, or 11.0 in the pinned compiler".to_owned(),
        });
    }

    if target.threads_per_block() != 128
        && !(target.threads_per_block() == SPECIALIZED_THREADS && target.blocks_per_cluster() == 1)
    {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` requires 128 threads per block or 192 threads in a single-block cluster".to_owned(),
        });
    }

    Ok(())
}

/// Returns the two flat shared buffers for the verified matrix inputs. Each CTA packs its own rows and columns.
pub(super) fn requirements(inputs: [ArrayType; 2]) -> Result<[ArrayType; 2], Error> {
    let left = shape(&inputs[0])?;
    let right = shape(&inputs[1])?;

    // The descriptor encodes an eight-row stride in 16-byte units. Each ordinary input element occupies two
    // bytes. Scale allocations already limit the narrower formats to a smaller contraction dimension.
    if left[1] > MAX_DESCRIPTOR_STRIDE {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` shared memory stride exceeds the descriptor encoding".to_owned(),
        });
    }

    Ok([
        ArrayType::new_static(inputs[0].data_type(), [128 * left[1]]),
        ArrayType::new_static(inputs[1].data_type(), [right[0] * right[1] / (left[0] / 128)]),
    ])
}

/// Returns the native column quota for the replicated scale layout, rounded to a legal tensor memory allocation.
pub(super) fn scale_columns(rows: usize, blocks: usize) -> Result<usize, Error> {
    if !(32..=256).contains(&rows) || !rows.is_multiple_of(32) || blocks == 0 || blocks > 128 {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "scale storage requires rows divisible by 32 in [32, 256] and blocks in [1, 128]".to_owned(),
        });
    }

    Ok(scale_width(rows, blocks).max(32).next_power_of_two())
}

/// Descriptor fields for a matrix with a 32-byte swizzle. The stride spans eight rows in 16-byte units.
pub(super) fn matrix_descriptor(row_bytes: usize) -> u64 {
    ((row_bytes as u64 / 2) << 32) | (1 << 46) | (6 << 61)
}

/// Number of columns occupied by a scale tile before rounding its enclosing allocation.
pub(super) fn scale_width(rows: usize, blocks: usize) -> usize {
    scale_stride(rows) * blocks.div_ceil(4)
}

/// Returns the flat byte transport for groups of four scales in native `32x128b.warpx4` copy order. Each CTA needs just
/// one 128-row tile per group of a partitioned scale allocation.
pub(super) fn scale_requirements(source: &ArrayType, partition_rows: bool) -> Result<ArrayType, Error> {
    let dimensions = shape(source)?;
    if !matches!(source.data_type(), DataType::F8E8M0FNU | DataType::F8E4M3FN) || dimensions.len() != 2 {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "scale transport requires a rank-2 `f8e8m0fnu` or `f8e4m3fn` array".to_owned(),
        });
    }

    scale_columns(dimensions[0], dimensions[1])?;
    let row_tiles = if partition_rows { 1 } else { dimensions[0].div_ceil(128) };

    Ok(ArrayType::new_static(DataType::U8, [row_tiles * dimensions[1].div_ceil(4) * SCALE_TILE_BYTES]))
}

impl<'c, 't> Lowering<'c, 't> {
    /// Allocates columns collectively in warp zero and broadcasts the returned address through its shared slot.
    pub(super) fn tmem_allocate(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        owner: ValueId,
        columns: usize,
        address_slot: KernelValue<'c, 't>,
        scale_signs: Option<Buffer<'c, 't>>,
    ) -> Result<Tmem<'c, 't>, Error> {
        for thread in 0..32 {
            self.record_synchronization(None, thread, SynchronizationEvent::AllocateTensorMemory { value: owner })?;
        }

        let base = self.tmem_allocate_columns(block, address_slot, columns)?;
        let address = append(block, llvm::inttoptr(base, self.mlir_context.llvm_pointer_type(6)?, self.location)?)?;
        Ok(Tmem { owner, address, first_column: 0, columns, scale_signs })
    }

    /// Publishes one allocation to all warps. Its native 32-bit address counts columns in the low 16 bits.
    pub(super) fn tmem_allocate_columns(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        address_slot: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let pointer = self.shared_pointer(block, address_slot)?;
        self.with_participants(block, Participants::FirstWarp, |lowering, body| {
            let columns = lowering.integer(body, 32, columns as u64)?;
            body.append_operation(nvvm::tcgen05_alloc(
                &[pointer, columns],
                &[],
                &[("group", lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)?;

        let zero = self.index(block, 0)?;
        append(
            block,
            memref::load(
                address_slot,
                &[zero],
                self.mlir_context.signless_integer_type(32),
                false,
                None,
                self.location,
            )?,
        )
    }

    /// Packs shared inputs, initializes the completion barrier, and issues native asynchronous matrix products.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_mma(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        left: &Lowered<'c, 't>,
        right: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
        owner: ValueId,
        barrier_slot: KernelValue<'c, 't>,
        transport: InstructionId,
        packed_left: Option<usize>,
        tile: Option<TileLayout>,
        accumulate: bool,
        scales: Option<&[Tmem<'c, 't>; 2]>,
    ) -> Result<TmemToken<'c, 't>, Error> {
        let data_type = right.buffer.r#type.data_type();
        let packed = data_type == DataType::U8;
        let element_bytes = if scales.is_some() { 1 } else { 2 };
        let collective = self.cluster_rank.is_some();
        let contraction = tile.map_or(right.shape[usize::from(packed)], TileLayout::contraction);

        let signs = [0, 1].map(|index| scales.and_then(|scales| scales[index].scale_signs()));
        if packed && signs.iter().any(Option::is_none) {
            return Err(Error::Unsupported {
                operation: "mosaic_gpu.tmem",
                reason: "`NVFP4` multiplication requires signed scale storage on the allocation".to_owned(),
            });
        }

        // Partition the left input by row and the right input by column. The packed right input is transposed.
        let right_axis = usize::from(!packed);
        let left_base = if let Lowered::Tmem(input) = left {
            input.address
        } else if let Some(slot) = packed_left {
            self.tmem_descriptor(block, self.instruction_scratch[&transport][slot], contraction * element_bytes)?
        } else {
            let buffer = self.instruction_scratch[&transport][0];
            self.tmem_pack(block, left.reference(), buffer, 0, element_bytes, signs[0])?;
            self.tmem_descriptor(block, buffer, contraction * element_bytes)?
        };

        let right_base = if let Some(layout) = tile {
            self.mma_descriptor(block, right.buffer.memref(), layout.descriptor())?
        } else {
            let buffer = *self.instruction_scratch[&transport].last().unwrap();
            self.tmem_pack(block, right, buffer, right_axis, element_bytes, signs[1])?;
            self.tmem_descriptor(block, buffer, contraction * element_bytes)?
        };

        let barrier = self.tmem_issue_barrier(block, barrier_slot)?;

        self.with_participants(block, Participants::TensorIssuer, |lowering, body| {
            lowering.tmem_issue(
                body,
                left_base,
                right_base,
                destination.address,
                matches!(left, Lowered::Tmem(_)),
                tile,
                data_type,
                contraction,
                destination.columns,
                accumulate,
                scales.map(|[left, right]| [left.address, right.address]),
            )
        })?;

        let left_slice = |rank: Option<usize>| {
            if let Lowered::Tmem(input) = left {
                let rows = ArraySliceAxis::new(rank.unwrap_or(0) * 128, 128, 1);
                let columns = ArraySliceAxis::new(2 * input.first_column, contraction, 1);
                (input.owner, ArrayReferenceTransform::Slice { axes: vec![rows, columns] })
            } else {
                operand_slice(left.reference(), 0, rank)
            }
        };

        let scales = scales.map(|scales| scales.iter().map(|scale| scale.owner).collect()).unwrap_or_default();
        if collective {
            let left = [0, 1].map(|rank| left_slice(Some(rank)));
            let right = [0, 1].map(|rank| operand_slice(right, right_axis, Some(rank)));
            self.record_synchronization(
                Some(0),
                0,
                SynchronizationEvent::IssueTensorMemoryCluster {
                    token: owner,
                    destination: destination.owner,
                    left,
                    right,
                    accumulate,
                    scales,
                },
            )?;
        } else {
            self.tmem_issue_event(SynchronizationEvent::IssueTensorMemory {
                token: owner,
                destination: destination.owner,
                left: left_slice(None),
                right: operand_slice(right, right_axis, None),
                accumulate,
                scales,
            })?;
        }

        Ok(TmemToken { owner, barrier })
    }

    /// Packs a second invariant matrix before the pipeline publishes the shared stores and initializes its barriers.
    pub(super) fn tmem_product_input(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        transport: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.tmem_pack(block, window, transport, 0, 2, None)?;
        self.tmem_descriptor(block, transport, window.shape[1] * 2)
    }

    /// Issues an unscaled product on the elected lane. The pipeline owns the completion signal and the lifetime of each
    /// slice. Tensor memory addresses are in columns and the shared tile address is in bytes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: ProductInput<'c, 't>,
        right: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        layout: TileLayout,
        columns: usize,
        data_type: DataType,
        accumulate: bool,
    ) -> Result<(), Error> {
        let pointer = self.mlir_context.llvm_pointer_type(6)?;
        let (left, tensor_left) = match left {
            ProductInput::Tensor(address) => (append(block, llvm::inttoptr(address, pointer, self.location)?)?, true),
            ProductInput::Shared(descriptor) => (descriptor, false),
        };
        let destination = append(block, llvm::inttoptr(destination, pointer, self.location)?)?;
        let address = append(block, arith::extui(right, self.mlir_context.signless_integer_type(64), self.location)?)?;
        let right = self.mma_descriptor_at(block, address, layout.descriptor())?;
        self.tmem_issue(
            block,
            left,
            right,
            destination,
            tensor_left,
            Some(layout),
            data_type,
            layout.contraction(),
            columns,
            accumulate,
            None,
        )
    }

    /// Emits one native matrix instruction for each 32-byte group along the contracting axis.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_issue(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left_base: KernelValue<'c, 't>,
        right_base: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        tensor_left: bool,
        tile: Option<TileLayout>,
        data_type: DataType,
        contraction: usize,
        columns: usize,
        accumulate: bool,
        scales: Option<[KernelValue<'c, 't>; 2]>,
    ) -> Result<(), Error> {
        let packed = data_type == DataType::U8;
        let element_bytes = if scales.is_some() { 1 } else { 2 };
        let collective = self.cluster_rank.is_some();
        let rows = if collective { 256 } else { 128 };

        // Both instruction descriptors encode N in units of 8 and M in units of 16. Bits 7 and 10 select the two input
        // formats. In the ordinary form, bit 4 selects `F32` accumulation and bit 16 transposes the right-hand side
        // input. The scaled form uses bit 23 for `UE8M0` and bits 4 and 29 for the right and left scale indices within
        // a group of four.
        let formats = if scales.is_some() {
            if packed { (1 << 7) | (1 << 10) } else { 1 << 23 }
        } else {
            let format = u64::from(data_type == DataType::BF16);
            let transpose = u64::from(tile.is_some_and(TileLayout::contiguous_columns));
            (1 << 4) | (format << 7) | (format << 10) | (transpose << 16)
        };
        let descriptor = formats | ((columns as u64 / 8) << 17) | ((rows as u64 / 16) << 24);

        for group in 0..contraction / (32 / element_bytes) {
            let scale_index = if scales.is_some() && !packed { group as u64 % 4 } else { 0 };
            let descriptor = self.integer(block, 32, descriptor | (scale_index << 4) | (scale_index << 29))?;

            // Each issue advances by 32 bytes per row, or eight packed tensor memory columns. A tile of unswizzled
            // cells supplies its own stride along the contracting axis.
            let offset = tile.map_or(group * 16, |layout| layout.offset(group));
            let offset = self.integer(block, 64, offset as u64)?;
            let right_input = append(block, arith::addi(right_base, offset, self.location)?)?;
            let left_input = if tensor_left {
                self.tmem_offset(block, left_base, group * 8)?
            } else {
                let offset = if tile.is_some() { self.integer(block, 64, (group * 16) as u64)? } else { offset };
                append(block, arith::addi(left_base, offset, self.location)?)?
            };
            let enabled = self.integer(block, 1, u64::from(accumulate || group != 0))?;

            // The pinned Mosaic deserializer cannot reconstruct the NVVM MMA enum attributes. Use the corresponding
            // LLVM intrinsics with explicit CTA count and discard both operand collectors.
            let mut arguments = vec![destination, left_input, right_input, descriptor, enabled];
            let intrinsic = if let Some(scales) = scales {
                let scale_group = if packed { group } else { group / 4 };
                let left_scale = self.tmem_offset(block, scales[0], scale_group * scale_stride(rows))?;
                let right_scale = self.tmem_offset(block, scales[1], scale_group * scale_stride(columns))?;
                arguments.extend([left_scale, right_scale]);
                if packed {
                    "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16"
                } else {
                    "llvm.nvvm.tcgen05.mma.shared.mxf8f6f4.block_scale.block32"
                }
            } else {
                // The `F16` instruction kind also handles `BF16`, selected by the instruction descriptor.
                arguments.push(self.integer(block, 32, 0)?);
                if tensor_left { "llvm.nvvm.tcgen05.mma.tensor" } else { "llvm.nvvm.tcgen05.mma.shared" }
            };

            arguments.push(self.integer(block, 32, if collective { 2 } else { 1 })?);

            let discard = self.integer(block, 32, 0)?;
            arguments.extend([discard, discard]);

            block.append_operation(llvm::call_intrinsic(
                &arguments,
                &[],
                None,
                self.mlir_context.string_attribute(intrinsic).as_ref(),
                None,
                None,
                None,
                None,
                None,
                self.location,
            )?)?;
        }

        Ok(())
    }

    /// Packs groups of four scales, zeroes missing elements and issues `tcgen05.cp.32x128b.warpx4`. Completion remains
    /// pending until explicit commit and wait.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_scale_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
        owner: ValueId,
        barrier_slot: KernelValue<'c, 't>,
        transport: KernelValue<'c, 't>,
        partition_rows: bool,
    ) -> Result<TmemToken<'c, 't>, Error> {
        self.record_copy_read(source)?;
        let rows = source.shape[0];
        let blocks = source.shape[1];
        let block_tiles = blocks.div_ceil(4);
        let local_row_tiles = if partition_rows { 1 } else { rows.div_ceil(128) };

        // Each native word contains four consecutive scales from the same row. A single scale
        // fills its word by zero extension. Partial groups and strided reads use individual bytes.
        let wide =
            blocks.is_multiple_of(4) && source.strides[1] == 1 && !matches!(source.buffer.storage, Storage::View(_));
        let width = if wide || blocks == 1 { 4 } else { 1 };
        let alignment = self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(64), 4);

        // Both CTAs read the same tensor memory address in their own allocation. Select the left operand's 128
        // rows while packing each CTA's shared source. Right scales stay replicated even for 256 output columns.
        self.distributed(block, local_row_tiles * block_tiles * SCALE_TILE_BYTES / width, |lowering, body, index| {
            let tile_bytes = lowering.index(body, SCALE_TILE_BYTES)?;
            let sixteen = lowering.index(body, 16)?;
            let four = lowering.index(body, 4)?;
            let thirty_two = lowering.index(body, 32)?;
            let tile_rows = lowering.index(body, 128)?;
            let block_tiles = lowering.index(body, block_tiles)?;
            let index = if width == 4 { append(body, arith::muli(index, four, lowering.location)?)? } else { index };

            let tile = append(body, arith::divui(index, tile_bytes, lowering.location)?)?;
            let within = append(body, arith::remui(index, tile_bytes, lowering.location)?)?;
            let row_in_quarter = append(body, arith::divui(within, sixteen, lowering.location)?)?;
            let packed_column = append(body, arith::remui(within, sixteen, lowering.location)?)?;
            let quarter = append(body, arith::divui(packed_column, four, lowering.location)?)?;
            let block_in_tile = append(body, arith::remui(packed_column, four, lowering.location)?)?;

            let row_tile = if partition_rows {
                lowering.cluster_rank.unwrap()
            } else {
                append(body, arith::divui(tile, block_tiles, lowering.location)?)?
            };

            let block_tile = append(body, arith::remui(tile, block_tiles, lowering.location)?)?;
            let row_base = append(body, arith::muli(row_tile, tile_rows, lowering.location)?)?;
            let quarter_base = append(body, arith::muli(quarter, thirty_two, lowering.location)?)?;
            let row = append(body, arith::addi(row_base, quarter_base, lowering.location)?)?;
            let row = append(body, arith::addi(row, row_in_quarter, lowering.location)?)?;
            let column_base = append(body, arith::muli(block_tile, four, lowering.location)?)?;
            let column = append(body, arith::addi(column_base, block_in_tile, lowering.location)?)?;

            let row_bound = lowering.index(body, rows)?;
            let column_bound = lowering.index(body, blocks)?;
            let valid_row = append(
                body,
                arith::cmpi(row, row_bound, arith::IntegerComparisonPredicate::UnsignedLessThan, lowering.location)?,
            )?;

            let valid_column = append(
                body,
                arith::cmpi(
                    column,
                    column_bound,
                    arith::IntegerComparisonPredicate::UnsignedLessThan,
                    lowering.location,
                )?,
            )?;

            let valid = append(body, arith::andi(valid_row, valid_column, lowering.location)?)?;

            let byte = |block: &mut DetachedBlock<'c, 't>, bits| {
                let value = lowering.integer(block, 8, bits)?;
                if wide { lowering.broadcast_vector(block, value, 4) } else { Ok(value) }
            };
            let store = |block: &mut DetachedBlock<'c, 't>, base, index, value| -> Result<(), Error> {
                if wide {
                    block.append_operation(vector::store(
                        vector::StoreArguments {
                            value_to_store: value,
                            base,
                            indices: vec![index],
                            non_temporal: None,
                            alignment: Some(alignment),
                        },
                        lowering.location,
                    )?)?;
                } else {
                    block.append_operation(memref::store(value, base, &[index], false, None, lowering.location)?)?;
                }
                Ok(())
            };

            let mut present = lowering.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let source_index = lowering.tmem_source_index(&mut present, source, row, column)?;
            let value = if wide {
                let vector = lowering.mlir_context.vector_type(
                    lowering.mlir_context.signless_integer_type(8),
                    &[VectorTypeDimension::Fixed(4)],
                    lowering.location,
                )?;
                let aligned = source.strides[0].is_multiple_of(4)
                    && matches!(&source.static_transform, Some(ArrayReferenceTransform::Slice { axes })
                        if axes.last().is_some_and(|axis| axis.start().is_multiple_of(4)));
                append(
                    &mut present,
                    vector::load(
                        vector::LoadArguments {
                            base: source.buffer.memref(),
                            indices: vec![source_index],
                            result_type: vector.as_ref(),
                            non_temporal: None,
                            alignment: aligned.then_some(alignment),
                        },
                        lowering.location,
                    )?,
                )?
            } else {
                lowering.load(&mut present, &source.buffer, source_index)?
            };

            let value = if let Some(signs) = &destination.scale_signs {
                // The packed input reads signs in tile order even when the source starts partway through a matrix.
                let sign_mask = byte(&mut present, 0x80)?;
                let sign = append(&mut present, arith::andi(value, sign_mask, lowering.location)?)?;
                let index = lowering.row_major_index(&mut present, row, column_bound, column)?;
                store(&mut present, signs.memref(), index, sign)?;
                let magnitude_mask = byte(&mut present, 0x7f)?;
                append(&mut present, arith::andi(value, magnitude_mask, lowering.location)?)?
            } else {
                value
            };

            present.append_operation(scf::r#yield(&[value], lowering.location)?)?;

            let mut absent = lowering.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let zero = byte(&mut absent, 0)?;
            absent.append_operation(scf::r#yield(&[zero], lowering.location)?)?;

            let value = append(
                body,
                scf::r#if(valid, &[value.r#type()?], present.try_into()?, Some(absent.try_into()?), lowering.location)?,
            )?;

            if blocks == 1 {
                let integer = lowering.mlir_context.signless_integer_type(32);
                let word = append(body, arith::extui(value, integer, lowering.location)?)?;
                let pointer = lowering.element_pointer(body, transport, index, 1, 3)?;
                body.append_operation(llvm::store(word, pointer, Some(4), false, lowering.location)?)?;
                Ok(())
            } else {
                store(body, transport, index, value)
            }
        })?;

        let barrier = self.tmem_issue_barrier(block, barrier_slot)?;

        // Scale tiles are unswizzled, with descriptor version one and a 128-byte stride in 16-byte units.
        let descriptor = self.mma_descriptor(block, transport, SCALE_DESCRIPTOR)?;
        self.with_participants(block, Participants::TensorIssuer, |lowering, body| {
            lowering.tmem_copy_scales(body, descriptor, destination.address, rows, blocks, partition_rows)
        })?;

        // The simulator checks the exact byte count of the logical copy. For an immutable parameter with a runtime
        // origin, the first tile represents every complete window of the same shape.
        let selection = source.static_transform.clone().unwrap_or_else(|| {
            debug_assert!(matches!(source.buffer.storage, Storage::Global(_)));
            ArrayReferenceTransform::Slice { axes: vec![(0..rows).into(), (0..blocks).into()] }
        });
        let source = (source.buffer.owner, selection);
        let destination = destination.owner;

        if self.cluster_rank.is_some() {
            let event = SynchronizationEvent::CopyTensorMemoryCluster { token: owner, source, destination };
            self.record_synchronization(Some(0), 0, event)?;
        } else {
            self.tmem_issue_event(SynchronizationEvent::CopyTensorMemory { token: owner, source, destination })?;
        }

        Ok(TmemToken { owner, barrier })
    }

    /// Issues the packed scale tiles from the elected thread. The caller orders their source writes
    /// and commits the copies before allowing any consumer to use the destination.
    pub(super) fn tmem_copy_scales(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        descriptor: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        rows: usize,
        blocks: usize,
        partition_rows: bool,
    ) -> Result<(), Error> {
        let block_tiles = blocks.div_ceil(4);
        let local_row_tiles = if partition_rows { 1 } else { rows.div_ceil(128) };
        let group = self.mlir_context.nvvm_cta_group_kind_attribute(self.tmem_group())?;
        let shape = self.mlir_context.nvvm_tcgen05_cp_shape_attribute(nvvm::Tcgen05CpShape::Shape32x128b)?;
        let multicast = self.mlir_context.nvvm_tcgen05_cp_multicast_attribute(nvvm::Tcgen05CpMulticast::Warpx4)?;

        // Keep the allocation's full group stride used by the MMA descriptors. A partitioned copy populates
        // the first four columns of each group in both CTAs from their respective shared tiles.
        for row_tile in 0..local_row_tiles {
            for block_tile in 0..block_tiles {
                let offset =
                    self.integer(block, 64, ((row_tile * block_tiles + block_tile) * (SCALE_TILE_BYTES / 16)) as u64)?;
                let source = append(block, arith::addi(descriptor, offset, self.location)?)?;
                let destination =
                    self.tmem_offset(block, destination, scale_stride(rows) * block_tile + 4 * row_tile)?;
                block.append_operation(nvvm::tcgen05_cp(
                    &[destination, source],
                    &[],
                    &[("group", group.as_ref()), ("shape", shape.as_ref()), ("multicast", multicast.as_ref())],
                    false,
                    self.location,
                )?)?;
            }
        }

        Ok(())
    }

    /// Attaches the pending operation to its barrier. Kernel verification requires exactly one commit before wait.
    pub(super) fn tmem_commit(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: &TmemToken<'c, 't>,
    ) -> Result<(), Error> {
        self.with_participants(block, Participants::TensorIssuer, |lowering, body| {
            let mut operands = vec![token.barrier];
            if lowering.cluster_rank.is_some() {
                // Multicast one arrival to each CTA's matching barrier using mask bits 0 and 1.
                operands.push(lowering.integer(body, 16, 0b11)?);
            }

            body.append_operation(nvvm::tcgen05_commit(
                &operands,
                &[],
                &[("group", lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;

            Ok(())
        })?;

        if self.cluster_rank.is_some() {
            self.record_synchronization(
                Some(0),
                0,
                SynchronizationEvent::CommitTensorMemoryCluster { token: token.owner },
            )?;
        } else {
            self.tmem_issue_event(SynchronizationEvent::CommitTensorMemory { token: token.owner })?;
        }

        Ok(())
    }

    /// Waits for the committed operation before retiring its native barrier and publishing writes to the CTA.
    pub(super) fn tmem_wait(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: &TmemToken<'c, 't>,
    ) -> Result<(), Error> {
        let issuer = if self.specialized { Participants::TensorIssuer } else { Participants::FirstThread };
        self.tmem_issue_event(SynchronizationEvent::WaitTensorMemory { token: token.owner })?;
        self.with_participants(block, issuer, |lowering, body| {
            // Each issue starts at phase zero.
            let phase = lowering.integer(body, 32, 0)?;
            lowering.await_transfer(body, token.barrier, phase)?;

            // Only this thread waits on the local barrier. Retire it before publishing completion so the same
            // rendezvous also orders reuse of the barrier storage.
            body.append_operation(nvvm::mbarrier_inval(&[token.barrier], &[], &[], false, lowering.location)?)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::Before)
        })?;

        self.barrier(block)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)
    }

    /// Loads one tensor memory row per computation thread and publishes this slice before reusing its columns.
    pub(super) fn tmem_load(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        output: &Reference<'c, 't>,
        factors: &[&Reference<'c, 't>],
    ) -> Result<(), Error> {
        self.record_tmem_load(source)?;
        self.with_participants(block, Participants::Compute, |lowering, body| {
            lowering.tmem_load_rows(body, source, output, factors)
        })?;

        self.barrier(block)
    }

    /// Records the exact row and column interval read by each computation thread.
    fn record_tmem_load(&mut self, source: &Tmem<'c, 't>) -> Result<(), Error> {
        for rank in 0..self.synchronization.len() {
            for thread in 0..128 {
                self.record_synchronization(
                    Some(rank),
                    thread,
                    SynchronizationEvent::LoadTensorMemory {
                        value: source.owner,
                        transform: ArrayReferenceTransform::Slice {
                            axes: vec![
                                ArraySliceAxis::new(rank * 128 + thread as usize, 1, 1),
                                ArraySliceAxis::new(source.first_column, source.columns, 1),
                            ],
                        },
                    },
                )?;
            }
        }

        Ok(())
    }

    /// Transfers one complete row per lane of the four computation warps.
    fn tmem_load_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        output: &Reference<'c, 't>,
        factors: &[&Reference<'c, 't>],
    ) -> Result<(), Error> {
        let (row, row_start, base) = self.tmem_row(block, output, source)?;
        let mut scales = Vec::with_capacity(factors.len());
        for factor in factors {
            let index = if factor.shape[0] == 1 {
                factor.offset
            } else {
                let stride = self.index(block, factor.strides[0])?;
                self.row_major_index(block, row, stride, factor.offset)?
            };
            let value = self.load(block, &factor.buffer, index)?;
            scales.push(self.broadcast_vector(block, value, LOAD_WIDTH)?);
        }

        for column in (0..source.columns).step_by(LOAD_WIDTH) {
            let mut values = self.tmem_load_vector(block, base, column, LOAD_WIDTH)?;
            for &scale in &scales {
                values = append(block, arith::mulf(values, scale, self.location)?)?;
            }

            let column = self.index(block, column)?;
            let index = append(block, arith::addi(row_start, column, self.location)?)?;
            block.append_operation(vector::store(
                vector::StoreArguments {
                    value_to_store: values,
                    base: output.buffer.memref(),
                    indices: vec![index],
                    non_temporal: None,
                    alignment: None,
                },
                self.location,
            )?)?;
        }

        // Each `wait::ld` completes only the issuing thread's loads. Order all four warps' reads before the first
        // rendezvous so a later issue or collective release cannot reuse columns while another warp is reading.
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)
    }

    /// Loads consecutive `F32` values from this warp's rows and waits before using their registers.
    pub(super) fn tmem_load_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        start: usize,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = self.tmem_address(block, base, start)?;
        let words = self.tmem_words(columns)?;
        let shape = self.mlir_context.nvvm_tcgen05_ld_st_shape_attribute(nvvm::Tcgen05LdStShape::Shape32x32b)?;
        let values =
            append(block, nvvm::tcgen05_ld(&[address], &[words], &[("shape", shape.as_ref())], false, self.location)?)?;
        self.tmem_complete(block, nvvm::Tcgen05WaitKind::Load)?;

        let dimensions = [VectorTypeDimension::Fixed(columns)];
        let floats = self.mlir_context.vector_type(self.mlir_context.float32_type(), &dimensions, self.location)?;
        append(block, arith::bitcast(values, floats, self.location)?)
    }

    /// Stores one row per computation thread, packing two `F16` or `BF16` inputs or one `F32` accumulator per column.
    /// The caller must publish the stores with a block barrier before another warp can use the allocation.
    pub(super) fn tmem_store(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
    ) -> Result<(), Error> {
        self.record_copy_read(source)?;
        self.record_uniform_synchronization(SynchronizationEvent::StoreTensorMemory { value: destination.owner })?;

        self.with_participants(block, Participants::Compute, |lowering, body| {
            lowering.tmem_store_rows(body, source, destination)
        })
    }

    /// Writes one complete row per lane before the block publishes the new contents.
    fn tmem_store_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
    ) -> Result<(), Error> {
        let data_type = source.buffer.r#type.data_type();
        let elements_per_column = if data_type == DataType::F32 { 1 } else { 2 };
        let width = STORE_WIDTH * elements_per_column;
        let element = element_type(self.mlir_context, data_type)?;
        let values = self.mlir_context.vector_type(element, &[VectorTypeDimension::Fixed(width)], self.location)?;
        let words = self.tmem_words(STORE_WIDTH)?;
        let (_, row_start, base) = self.tmem_row(block, source, destination)?;

        // Order the overwrite after earlier readers. The smallest packed input uses only half of its allocation.
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
        for start in (0..source.shape[1]).step_by(width) {
            let offset = self.index(block, start)?;
            let index = append(block, arith::addi(row_start, offset, self.location)?)?;
            let source = append(
                block,
                vector::load(
                    vector::LoadArguments {
                        base: source.buffer.memref(),
                        indices: vec![index],
                        result_type: values.as_ref(),
                        non_temporal: None,
                        alignment: None,
                    },
                    self.location,
                )?,
            )?;
            let bits = append(
                block,
                vector::bit_cast(vector::BitCastArguments { source, result_type: words }, self.location)?,
            )?;
            self.tmem_store_vector(block, base, start / elements_per_column, bits)?;
        }

        // The wait covers all disjoint stores by this thread. Publish them before any warp can use the tile.
        self.tmem_complete(block, nvvm::Tcgen05WaitKind::Store)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)
    }

    /// Issues a store of packed 32-bit columns. The caller completes all stores before publishing this warp's rows.
    pub(super) fn tmem_store_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        start: usize,
        values: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let address = self.tmem_address(block, base, start)?;
        let shape = self.mlir_context.nvvm_tcgen05_ld_st_shape_attribute(nvvm::Tcgen05LdStShape::Shape32x32b)?;
        block.append_operation(nvvm::tcgen05_st(
            &[address, values],
            &[],
            &[("shape", shape.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Seeds the entire sum before the loop, including when its trip count is zero.
    pub(super) fn tmem_initialize_sum(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        sum: &Tmem<'c, 't>,
        initial: &Initializer,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        self.tmem_write_sum(block, sum, |lowering, body, lane| {
            lowering.initialize_matrix(body, lane, 0, initial, values)
        })
    }

    /// Applies the row and column factors in order before adding this product to its slice of the resident sum.
    pub(super) fn tmem_update_sum(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        sum: &Tmem<'c, 't>,
        start: usize,
        row: &Buffer<'c, 't>,
        column: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        debug_assert!(start + source.columns <= sum.columns);
        self.record_tmem_load(source)?;
        self.tmem_write_sum(block, sum, |lowering, body, lane| {
            let location = lowering.location;
            let product = lowering.tmem_row_base(body, source)?;
            let row = lowering.load(body, row, lowering.thread)?;
            let row = lowering.broadcast_vector(body, row, LOAD_WIDTH)?;
            for offset in (0..source.columns).step_by(LOAD_WIDTH) {
                let index = lowering.index(body, start + offset)?;
                let factors = append(
                    body,
                    vector::load(
                        vector::LoadArguments {
                            base: column.memref(),
                            indices: vec![index],
                            result_type: row.r#type()?,
                            non_temporal: None,
                            alignment: None,
                        },
                        location,
                    )?,
                )?;

                let values = lowering.tmem_load_vector(body, product, offset, LOAD_WIDTH)?;
                let values = append(body, arith::mulf(values, row, location)?)?;
                let values = append(body, arith::mulf(values, factors, location)?)?;
                let previous = lowering.tmem_load_vector(body, lane, start + offset, LOAD_WIDTH)?;
                let updated = append(body, arith::addf(previous, values, location)?)?;
                let words = lowering.tmem_pack_vector(body, updated, DataType::F32, LOAD_WIDTH)?;
                lowering.tmem_store_vector(body, lane, start + offset, words)?;
            }

            Ok(())
        })
    }

    /// Streams the complete sum to the output before releasing its columns.
    pub(super) fn tmem_store_sum(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        sum: &Tmem<'c, 't>,
        outputs: &Epilogue,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        self.record_tmem_load(sum)?;
        self.with_participants(block, Participants::Compute, |lowering, body| {
            let lane = lowering.tmem_row_base(body, sum)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::After)?;
            lowering.store_outputs(body, lane, 0, outputs, &[], values)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::Before)
        })?;
        self.barrier(block)
    }

    /// Each warp owns its rows and completes each load with `wait::ld` before overwriting the same columns.
    /// Record the update as one store and publish all rows together before another warp can reuse the allocation.
    fn tmem_write_sum(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        sum: &Tmem<'c, 't>,
        write: impl FnOnce(&Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.record_uniform_synchronization(SynchronizationEvent::StoreTensorMemory { value: sum.owner })?;
        self.with_participants(block, Participants::Compute, |lowering, body| {
            let lane = lowering.tmem_row_base(body, sum)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::After)?;
            write(lowering, body, lane)?;
            lowering.tmem_complete(body, nvvm::Tcgen05WaitKind::Store)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::Before)
        })?;
        self.barrier(block)
    }

    /// Completes this thread's outstanding tensor memory loads or stores before accessing their results.
    pub(super) fn tmem_complete(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: nvvm::Tcgen05WaitKind,
    ) -> Result<(), Error> {
        let wait = self.mlir_context.nvvm_tcgen05_wait_kind_attribute(kind)?;
        block.append_operation(nvvm::tcgen05_wait(&[], &[], &[("kind", wait.as_ref())], false, self.location)?)?;
        Ok(())
    }

    /// Packs one `F32` value or two rounded `F16` or `BF16` values into each 32-bit column.
    pub(super) fn tmem_pack_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        floats: KernelValue<'c, 't>,
        data_type: DataType,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let source = if data_type == DataType::F32 {
            floats
        } else {
            let element = element_type(self.mlir_context, data_type)?;
            let dimensions = [VectorTypeDimension::Fixed(2 * columns)];
            let packed = self.mlir_context.vector_type(element, &dimensions, self.location)?;
            append(block, arith::truncf(floats, packed, self.location)?)?
        };
        let result_type = self.tmem_words(columns)?;
        append(block, vector::bit_cast(vector::BitCastArguments { source, result_type }, self.location)?)
    }

    /// Reads a whole group of 32-bit columns at a proven 16-byte aligned element index in the input allocation.
    pub(super) fn load_global_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let bytes = ArrayAddressing::element_byte_width_for_data_type(source.buffer.r#type.data_type());
        let pointer = self.element_pointer(block, source.buffer.memref(), index, bytes, 1)?;
        append(block, llvm::load(pointer, self.tmem_words(columns)?, Some(16), false, self.location)?)
    }

    /// Writes packed columns at a proven 16-byte aligned element index in the output allocation.
    pub(super) fn store_global_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        destination: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
        values: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let bytes = ArrayAddressing::element_byte_width_for_data_type(destination.buffer.r#type.data_type());
        let pointer = self.element_pointer(block, destination.buffer.memref(), index, bytes, 1)?;
        block.append_operation(llvm::store(values, pointer, Some(16), false, self.location)?)?;
        Ok(())
    }

    /// One native transfer contains a power of two 32-bit words per lane.
    pub(super) fn tmem_words(&self, columns: usize) -> Result<TypeRef<'c, 't>, Error> {
        debug_assert!(columns.is_power_of_two() && columns <= 128);
        let integer = self.mlir_context.signless_integer_type(32);
        Ok(self
            .mlir_context
            .vector_type(integer, &[VectorTypeDimension::Fixed(columns)], self.location)?
            .as_ref())
    }

    /// Releases the allocation collectively after every thread has completed its tensor memory loads.
    pub(super) fn tmem_release(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        value: &Tmem<'c, 't>,
    ) -> Result<(), Error> {
        self.barrier(block)?;
        for thread in 0..32 {
            self.record_synchronization(
                None,
                thread,
                SynchronizationEvent::ReleaseTensorMemory { value: value.owner },
            )?;
        }
        self.tmem_deallocate(block, value.address, value.columns)
    }

    /// Waits for the pipeline's final readers before releasing its single allocation.
    pub(super) fn tmem_release_columns(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<(), Error> {
        self.barrier(block)?;
        let address = append(block, llvm::inttoptr(base, self.mlir_context.llvm_pointer_type(6)?, self.location)?)?;
        self.tmem_deallocate(block, address, columns)
    }

    /// Publishes warp zero's release before the next allocation.
    fn tmem_deallocate(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<(), Error> {
        self.with_participants(block, Participants::FirstWarp, |lowering, body| {
            let columns = lowering.integer(body, 32, columns as u64)?;
            body.append_operation(nvvm::tcgen05_dealloc(
                &[address, columns],
                &[],
                &[("group", lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Relinquishes the CTA's allocation permit after its final logical grid iteration and all releases.
    pub(super) fn tmem_relinquish(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.with_participants(block, Participants::FirstWarp, |lowering, body| {
            body.append_operation(nvvm::tcgen05_relinquish_alloc_permit(
                &[],
                &[],
                &[("group", lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Resolves a logical element of a complete matrix or scale tile against its original allocation.
    fn tmem_source_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        row: KernelValue<'c, 't>,
        mut column: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if window.strides[1] != 1 {
            let stride = self.index(block, window.strides[1])?;
            column = append(block, arith::muli(column, stride, self.location)?)?;
        }
        let stride = self.index(block, window.strides[0])?;
        let index = self.row_major_index(block, row, stride, column)?;
        append(block, arith::addi(window.offset, index, self.location)?)
    }

    /// Packs one CTA's portion of an input into shared memory, with the contraction dimension varying fastest.
    pub(super) fn tmem_pack(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        transport: KernelValue<'c, 't>,
        major_axis: usize,
        element_bytes: usize,
        signs: Option<&Buffer<'c, 't>>,
    ) -> Result<(), Error> {
        // Check a prefetched snapshot at its first packing load. The issue barrier comes too late to publish it.
        self.record_copy_read(window)?;

        let source = &window.buffer;

        // A transposed tile already stores the contracting dimension contiguously. Pack it like the left matrix.
        let contraction_minor = major_axis == 0 || window.strides[1] != 1;
        let contraction = window.shape[1 - major_axis];
        let local_major = window.shape[major_axis] / if self.cluster_rank.is_some() { 2 } else { 1 };
        let local_columns = if contraction_minor { contraction } else { local_major };

        // The swizzle preserves each 16-byte sector. Contiguous `MXFP8` rows can move a whole sector at a time.
        // An `NVFP4` block shares one sign across half a sector. Whole input windows preserve both alignments.
        let vector_width = if element_bytes == 1 {
            let width = if signs.is_some() { 8 } else { 16 };
            if window.strides[1 - major_axis] == 1 && window.strides[major_axis].is_multiple_of(width) {
                width
            } else {
                1
            }
        } else if contraction_minor {
            8
        } else {
            4
        };

        let alignment = (element_bytes == 1 && vector_width > 1).then(|| {
            self.mlir_context
                .integer_attribute(self.mlir_context.signless_integer_type(64), vector_width as i64)
        });

        self.distributed(block, local_major * contraction / vector_width, |lowering, body, index| {
            let index = if vector_width == 1 {
                index
            } else {
                let stride = lowering.index(body, vector_width)?;
                append(body, arith::muli(index, stride, lowering.location)?)?
            };

            let width = lowering.index(body, local_columns)?;
            let row = append(body, arith::divui(index, width, lowering.location)?)?;
            let column = append(body, arith::remui(index, width, lowering.location)?)?;
            let (major, reduction) = if contraction_minor { (row, column) } else { (column, row) };
            let swizzled = lowering.mma_swizzled_index(body, major, reduction, contraction, element_bytes)?;

            let source_major = if let Some(rank) = lowering.cluster_rank {
                let extent = lowering.index(body, local_major)?;
                let offset = append(body, arith::muli(rank, extent, lowering.location)?)?;
                append(body, arith::addi(major, offset, lowering.location)?)?
            } else {
                major
            };

            let (source_row, source_column) =
                if major_axis == 0 { (source_major, reduction) } else { (reduction, source_major) };
            let source_index = lowering.tmem_source_index(body, window, source_row, source_column)?;

            // XOR the scale sign into both `E2M1` nibbles of each byte, including signed zeros.
            let apply_sign = |body: &mut DetachedBlock<'c, 't>, value| {
                let Some(signs) = signs else { return Ok(value) };
                let block_bytes = lowering.index(body, 8)?;
                let scale_column = append(body, arith::divui(source_column, block_bytes, lowering.location)?)?;
                let scale_columns = lowering.index(body, contraction / 8)?;
                let scale_index = lowering.row_major_index(body, source_row, scale_columns, scale_column)?;
                let sign = lowering.load(body, signs, scale_index)?;
                let shift = lowering.integer(body, 8, 4)?;
                let low_sign = append(body, arith::shrui(sign, shift, lowering.location)?)?;
                let mask = append(body, arith::ori(sign, low_sign, lowering.location)?)?;
                let mask = if vector_width > 1 { lowering.broadcast_vector(body, mask, vector_width)? } else { mask };
                append(body, arith::xori(value, mask, lowering.location)?)
            };

            if vector_width > 1 {
                let element = element_type(lowering.mlir_context, source.r#type.data_type())?;
                let vector = lowering.mlir_context.vector_type(
                    element,
                    &[VectorTypeDimension::Fixed(vector_width)],
                    lowering.location,
                )?;

                let values = append(
                    body,
                    vector::load(
                        vector::LoadArguments {
                            base: source.memref(),
                            indices: vec![source_index],
                            result_type: vector.as_ref(),
                            non_temporal: None,
                            alignment,
                        },
                        lowering.location,
                    )?,
                )?;
                let values = apply_sign(body, values)?;

                if !contraction_minor {
                    for element_index in 0..vector_width {
                        let offset = lowering.integer(body, 32, element_index as u64)?;
                        let value = append(body, llvm::extract_element(values, offset, element, lowering.location)?)?;
                        let index = if element_index == 0 {
                            swizzled
                        } else {
                            let offset = lowering.index(body, element_index)?;
                            let major = append(body, arith::addi(major, offset, lowering.location)?)?;
                            lowering.mma_swizzled_index(body, major, reduction, contraction, element_bytes)?
                        };
                        body.append_operation(memref::store(
                            value,
                            transport,
                            &[index],
                            false,
                            None,
                            lowering.location,
                        )?)?;
                    }

                    return Ok(());
                }

                body.append_operation(vector::store(
                    vector::StoreArguments {
                        value_to_store: values,
                        base: transport,
                        indices: vec![swizzled],
                        non_temporal: None,
                        alignment,
                    },
                    lowering.location,
                )?)?;

                return Ok(());
            }

            let value = lowering.load(body, source, source_index)?;
            let value = apply_sign(body, value)?;
            body.append_operation(memref::store(value, transport, &[swizzled], false, None, lowering.location)?)?;

            Ok(())
        })
    }

    /// Replicates shared results once both CTAs have published every slice of their 128 contiguous rows.
    pub(super) fn cluster_gather_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let Some(rank) = self.cluster_rank else { return Ok(()) };
        if !matches!(buffer.storage, Storage::Shared(_)) {
            return Ok(());
        }

        let rows_per_cta = 128;
        let dimensions = shape(&buffer.r#type)?;
        let participants = self.synchronization[0].participants().get();
        if dimensions.len() != 2 || dimensions[0] != 2 * rows_per_cta || rows_per_cta != participants as usize {
            return Err(Error::Invalid {
                message: "cluster row replication requires one shared row per declared thread in each CTA".to_owned(),
            });
        }

        let columns = dimensions[1];
        for cta_index in 0..2 {
            for thread in 0..participants {
                let row = (1 - cta_index) * rows_per_cta + thread as usize;
                let transform = ArrayReferenceTransform::Slice {
                    axes: vec![ArraySliceAxis::new(row, 1, 1), ArraySliceAxis::new(0, columns, 1)],
                };
                self.record_synchronization(
                    Some(cta_index),
                    thread,
                    SynchronizationEvent::DistributedCopy {
                        source_block: (1 - cta_index) as u32,
                        source: (buffer.owner, transform.clone()),
                        destination: (buffer.owner, transform),
                    },
                )?;
            }
        }

        let one = self.index(block, 1)?;
        let peer = append(block, arith::subi(one, rank, self.location)?)?;
        let peer_rank =
            append(block, arith::index_castui(peer, self.mlir_context.signless_integer_type(32), self.location)?)?;
        let row_count = self.index(block, rows_per_cta)?;
        let row_start = append(block, arith::muli(peer, row_count, self.location)?)?;
        let row_width = self.index(block, columns)?;

        let bytes = ArrayAddressing::new(buffer.r#type.clone())?.element_byte_width();
        let element_bytes = self.index(block, bytes)?;
        let base = append(block, memref::extract_aligned_pointer_as_index(buffer.memref(), self.location)?)?;

        self.distributed(block, rows_per_cta, |lowering, body, row| {
            let row = append(body, arith::addi(row_start, row, lowering.location)?)?;
            let row_offset = append(body, arith::muli(row, row_width, lowering.location)?)?;
            let zero = lowering.index(body, 0)?;
            let one = lowering.index(body, 1)?;
            let mut copy =
                lowering.mlir_context.block(&[(lowering.mlir_context.index_type().as_ref(), lowering.location)]);
            let column = copy.argument(0)?.as_ref();
            let index = append(&mut copy, arith::addi(row_offset, column, lowering.location)?)?;

            let offset = append(&mut copy, arith::muli(index, element_bytes, lowering.location)?)?;
            let address = append(&mut copy, arith::addi(base, offset, lowering.location)?)?;
            let address = append(
                &mut copy,
                arith::index_castui(address, lowering.mlir_context.signless_integer_type(64), lowering.location)?,
            )?;
            let address = append(
                &mut copy,
                llvm::inttoptr(address, lowering.mlir_context.llvm_pointer_type(3)?, lowering.location)?,
            )?;
            let address = append(
                &mut copy,
                nvvm::mapa(
                    &[address, peer_rank],
                    &[lowering.mlir_context.llvm_pointer_type(7)?.as_ref()],
                    &[],
                    false,
                    lowering.location,
                )?,
            )?;

            let value = append(
                &mut copy,
                llvm::load(
                    address,
                    element_type(lowering.mlir_context, buffer.r#type.data_type())?,
                    Some(bytes as i64),
                    false,
                    lowering.location,
                )?,
            )?;

            lowering.store(&mut copy, buffer, index, value)?;

            copy.append_operation(scf::r#yield(&[], lowering.location)?)?;
            body.append_operation(scf::r#for(zero, row_width, one, &[], false, copy.try_into()?, lowering.location)?)?;

            Ok(())
        })?;

        self.barrier(block)
    }

    /// Publishes the packed inputs and returns the barrier that tracks this issue.
    fn tmem_issue_barrier(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        slot: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        // Initialization fences shared stores into the async proxy before the CTA and cluster rendezvous. A separate
        // tensor memory fence orders the next asynchronous write after loads by other warps, even when a scale copy
        // targets columns recycled from a previous accumulator.
        let barrier = self.shared_pointer(block, slot)?;
        self.initialize_barrier(block, barrier)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
        Ok(barrier)
    }

    /// Orders asynchronous tensor memory operations across a thread synchronization point.
    pub(super) fn tmem_fence(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: nvvm::Tcgen05FenceKind,
    ) -> Result<(), Error> {
        block.append_operation(nvvm::tcgen05_fence(
            &[],
            &[],
            &[("kind", self.mlir_context.nvvm_tcgen05_fence_kind_attribute(kind)?.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Selects the single native CTA group used by every tensor memory instruction in this launch.
    fn tmem_group(&self) -> nvvm::CtaGroupKind {
        if self.cluster_rank.is_some() { nvvm::CtaGroupKind::Cta2 } else { nvvm::CtaGroupKind::Cta1 }
    }

    /// Records an operation performed by the issuing lane of each participating CTA.
    fn tmem_issue_event(&mut self, event: SynchronizationEvent) -> Result<(), Error> {
        let thread = tensor_issuer(self.synchronization[0].participants().get());
        self.record_synchronization(None, thread, event)
    }

    /// Encodes the shared memory descriptor for a matrix input with the contraction dimension varying fastest.
    fn tmem_descriptor(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
        row_bytes: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.mma_descriptor(block, value, matrix_descriptor(row_bytes))
    }

    /// Returns this thread's logical row, its first array element and the tensor memory base shared by its warp.
    fn tmem_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        array: &Reference<'c, 't>,
        tensor: &Tmem<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let width = self.index(block, array.strides[0])?;
        let row = if let Some(rank) = self.cluster_rank {
            let rows = self.index(block, 128)?;
            let offset = append(block, arith::muli(rank, rows, self.location)?)?;
            append(block, arith::addi(self.thread, offset, self.location)?)?
        } else {
            self.thread
        };
        let row_start = append(block, arith::muli(row, width, self.location)?)?;
        let row_start = append(block, arith::addi(array.offset, row_start, self.location)?)?;

        Ok((row, row_start, self.tmem_row_base(block, tensor)?))
    }

    /// Returns the first column in the rows owned by this warp.
    fn tmem_row_base(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        tensor: &Tmem<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer = self.mlir_context.signless_integer_type(32);
        let base = append(block, llvm::ptrtoint(tensor.address, integer, self.location)?)?;
        self.tmem_lane(block, base)
    }

    /// The high 16 bits select a tensor memory lane. Each warp advances by 32 lanes at the same column.
    pub(super) fn tmem_lane(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer = self.mlir_context.signless_integer_type(32);
        let warp_size = self.index(block, 32)?;
        let warp = append(block, arith::divui(self.thread, warp_size, self.location)?)?;
        let warp = append(block, arith::index_castui(warp, integer, self.location)?)?;
        let row_stride = self.integer(block, 32, 32 << 16)?;
        let warp_offset = append(block, arith::muli(warp, row_stride, self.location)?)?;
        append(block, arith::addi(base, warp_offset, self.location)?)
    }

    /// Selects consecutive columns while retaining the allocation identity for synchronization and release.
    pub(super) fn tmem_slice(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        allocation: &Tmem<'c, 't>,
        start: usize,
        columns: usize,
    ) -> Result<Tmem<'c, 't>, Error> {
        debug_assert!(start + columns <= allocation.columns);
        let address = if start == 0 { allocation.address } else { self.tmem_offset(block, allocation.address, start)? };
        Ok(Tmem { address, first_column: allocation.first_column + start, columns, ..allocation.clone() })
    }

    /// Adds a native tensor memory column offset without applying ordinary pointer element arithmetic.
    fn tmem_offset(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer = self.mlir_context.signless_integer_type(32);
        let address = append(block, llvm::ptrtoint(address, integer, self.location)?)?;
        self.tmem_address(block, address, columns)
    }

    /// Converts a 32-bit tensor memory base plus a column offset to an NVVM tensor memory pointer.
    fn tmem_address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let columns = self.integer(block, 32, columns as u64)?;
        let address = append(block, arith::addi(address, columns, self.location)?)?;
        append(block, llvm::inttoptr(address, self.mlir_context.llvm_pointer_type(6)?, self.location)?)
    }
}

/// Returns the number of tensor memory columns between groups of four scale blocks.
fn scale_stride(rows: usize) -> usize {
    4 * rows.div_ceil(128)
}

/// Reserves the physical source of an MMA for one CTA. Only complete windows into immutable global parameters can
/// have a runtime origin. Reserving the contiguous root covers every such origin without enumerating grid points.
fn operand_slice(
    window: &Reference<'_, '_>,
    major_axis: usize,
    rank: Option<usize>,
) -> (ValueId, ArrayReferenceTransform) {
    let axes = match &window.static_transform {
        Some(ArrayReferenceTransform::Slice { axes }) => {
            let mut axes = axes.clone();
            if let Some(rank) = rank {
                let axis = &axes[major_axis];
                let size = axis.size() / 2;
                axes[major_axis] = ArraySliceAxis::new(axis.start() + rank * size * axis.stride(), size, axis.stride());
            }
            axes
        }
        None if matches!(window.buffer.storage, Storage::Global(_)) => window
            .buffer
            .r#type
            .static_shape()
            .unwrap()
            .dimensions()
            .iter()
            .map(|extent| ArraySliceAxis::new(0, *extent, 1))
            .collect(),
        _ => unreachable!("matrix inputs are whole snapshots or complete global windows"),
    };
    (window.buffer.owner, ArrayReferenceTransform::Slice { axes })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::num::{NonZeroU32, NonZeroUsize};

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, AddOperation, Array, ArrayElement, ArrayIrType, ArrayIrValue, ArrayOperation, AtomId, Compare,
        Context as CoreContext, MulOperation, ProgramError, ProjectedValue, ReferenceRead, ReferenceWrite, RegionId,
        StagingContext, Tracer as CoreTracer, Transpose, ValueProjection, bf16, f16,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelOperation,
        KernelParameterAccess, KernelSchedule, MappingExpression, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{BlockArgumentRef, Context, Operation};

    use crate::kernels::gpu::authoring::{tmem_matmul, tmem_matmul_sum, tmem_scaled_matmul, with_tmem_accumulator};
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, deserialize, integer_constant, is_shared, lowering, producer,
    };
    use crate::kernels::gpu::lowering::{Plan, SharedMemory, module, serialize};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::synchronization::{CtaSynchronization, SynchronizationError};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::tmem::TmemOperation;
    use crate::kernels::gpu::{Compiler, Mma, Options};

    use super::*;

    /// Selects the element type at definition time while keeping the native `F32` accumulation contract.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn product<T: ArrayElement>(
        #[input(data_type = T, rank = 2)] left: &Array,
        #[input(data_type = T, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(tmem_matmul(left.load(), right.load()));
    }

    /// Retains the concrete family while inferring the context of the enclosing branch.
    #[kernel(inline, crate = "ryft_kernels", extension = self::GpuOperation)]
    fn inline_product(left: &Array, right: &Array) -> Array {
        tmem_matmul(left, right)
    }

    /// Exercises the same scoped product in a region nested inside a loop.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn nested_product(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = Boolean, rank = 0)] enabled: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        let mut result = zeros::<f32>([left.shape()[0], right.shape()[1]]);
        for index in 0..2 {
            if enabled.load() & (index == 0) {
                result = inline_product(left.load(), right.load());
            }
        }
        output.store(result);
    }

    /// Computes two products on the same allocation, sharing the right matrix.
    fn sum<C>(
        first: &ProjectedValue<ArrayType, CoreTracer<C>>,
        second: &ProjectedValue<ArrayType, CoreTracer<C>>,
        right: &ProjectedValue<ArrayType, CoreTracer<C>>,
    ) -> Result<ProjectedValue<ArrayType, CoreTracer<C>>, ProgramError>
    where
        C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
    {
        with_tmem_accumulator(first, right, |accumulator| accumulator.accumulate(second, right))
    }

    /// Each matrix contributes one contraction group to the same destination.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn sum_of_products(
        #[input(data_type = BF16, rank = 2)] first: &Array,
        #[input(data_type = BF16, rank = 2)] second: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [first.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(sum(first.load(), second.load(), right.load()));
    }

    /// Reuses the first operand pair after a different product to exercise consecutive prefetches.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn series(
        #[input(data_type = BF16, rank = 2)] a: &Array,
        #[input(data_type = BF16, rank = 2)] b: &Array,
        #[input(data_type = BF16, rank = 2)] c: &Array,
        #[input(data_type = BF16, rank = 2)] d: &Array,
        #[output(data_type = F32, shape = [a.shape()[0], b.shape()[1]])] output: &mut Array,
    ) {
        output.store(tmem_matmul_sum([&a, &c, &c, &a, &a], [&b, &d, &d, &b, &b]));
    }

    /// Traces two native contraction groups and both scale copies. A collective packed product maps a second
    /// pair of input tiles to expose non-zero origins for both the ordinary left input and the transposed right input.
    fn scaled_product(rows: usize, packed: bool, post_scale: bool) -> KernelDefinition<GpuOperation> {
        let blocks = if packed { 8 } else { 2 };
        let scale_type = if packed { DataType::F8E4M3FN } else { DataType::F8E8M0FNU };
        let types = [
            ArrayType::new_static(if packed { DataType::U8 } else { DataType::F8E4M3FN }, [rows, 64]),
            if packed {
                ArrayType::new_static(DataType::U8, [32, 64])
            } else {
                ArrayType::new_static(DataType::F8E4M3FN, [64, 32])
            },
            ArrayType::new_static(scale_type, [rows, blocks]),
            ArrayType::new_static(scale_type, [32, blocks]),
            ArrayType::new_static(DataType::F32, [rows, 32]),
        ];

        // In the packed collective case, advance both inputs by row. The right input is already transposed.
        let mapped = packed && rows == 256;
        let grid = if mapped { Grid::new(vec![GridAxis::parallel(2usize)]).unwrap() } else { Grid::empty() };
        let parameters = types
            .into_iter()
            .enumerate()
            .map(|(index, r#type)| {
                let access =
                    if index == 4 { KernelParameterAccess::WriteOnly } else { KernelParameterAccess::ReadOnly };
                if mapped && matches!(index, 0 | 1 | 4) {
                    let block_shape = r#type.static_dimensions().unwrap();
                    let array = ArrayType::new_static(r#type.data_type(), [2 * block_shape[0], block_shape[1]]);
                    let window = ParameterWindow::BlockIndices {
                        block_shape,
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
                    };
                    (array, access, window)
                } else {
                    (r#type, access, ParameterWindow::WholeArray)
                }
            })
            .collect();
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();

        KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;

            let mut scales = Vec::new();
            for (index, rows) in [(2, rows as u16), (3, 32)] {
                let source = references[index].read()?;
                let allocate = TmemOperation::AllocateScales { rows, blocks: blocks as u16, data_type: scale_type };
                let destination = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
                let token =
                    context.bind(Extension(Tmem(TmemOperation::CopyScales)), vec![], &[source, destination.clone()])?;
                context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                scales.push(destination);
            }

            let allocate = TmemOperation::Allocate { rows: rows as u16, columns: 32 };
            let destination = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
            let mma = if packed {
                TmemOperation::MmaNvfp4 { accumulate: false }
            } else {
                TmemOperation::MmaBlockScaled { accumulate: false }
            };
            let inputs = [left, right, scales[0].clone(), scales[1].clone(), destination.clone()];
            let token = context.bind(Extension(Tmem(mma)), vec![], &inputs)?;
            context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
            context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;

            let result = context
                .bind(Extension(Tmem(TmemOperation::Load)), vec![], std::slice::from_ref(&destination))?
                .remove(0);
            let result = if post_scale {
                let scale = context.lift(ArrayIrValue::Array(Array::scalar(2.0f32)?))?;
                let scaled = context
                    .bind(
                        KernelOperation::Portable(ArrayOperation::Mul(MulOperation::new()).into()),
                        vec![],
                        &[result, scale],
                    )?
                    .remove(0);
                let addend = context.lift(ArrayIrValue::Array(Array::scalar(3.0f32)?))?;
                context
                    .bind(
                        KernelOperation::Portable(ArrayOperation::Add(AddOperation::new()).into()),
                        vec![],
                        &[scaled, addend],
                    )?
                    .remove(0)
            } else {
                result
            };
            references[4].write(&result)?;

            for reference in scales.into_iter().chain([destination]) {
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[reference])?;
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_admit() {
        for (major, minor) in [(10, 0), (10, 1), (11, 0)] {
            admit(&Target::new(major, minor).unwrap().with_threads_per_block(128).unwrap()).unwrap();
        }
        for (major, minor) in [(9, 0), (10, 3), (12, 0), (12, 1)] {
            assert!(matches!(
                admit(&Target::new(major, minor).unwrap().with_threads_per_block(128).unwrap()),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "`tcgen05` requires compute capability 10.0, 10.1, or 11.0 in the pinned compiler",
            ));
        }
        let specialized = Target::new(10, 0).unwrap().with_threads_per_block(192).unwrap();
        admit(&specialized).unwrap();
        for target in [Target::new(10, 0).unwrap(), specialized.with_blocks_per_cluster(2).unwrap()] {
            assert!(matches!(
            admit(&target),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` requires 128 threads per block or 192 threads in a single-block cluster",
            ));
        }
    }

    #[test]
    fn test_requirements() {
        let inputs = [ArrayType::new_static(DataType::F16, [128, 16]), ArrayType::new_static(DataType::F16, [16, 32])];
        assert_eq!(
            requirements(inputs).unwrap(),
            [ArrayType::new_static(DataType::F16, [2048]), ArrayType::new_static(DataType::F16, [512])],
        );

        let collective =
            [ArrayType::new_static(DataType::F16, [256, 16]), ArrayType::new_static(DataType::F16, [16, 32])];
        assert_eq!(
            requirements(collective).unwrap(),
            [ArrayType::new_static(DataType::F16, [2048]), ArrayType::new_static(DataType::F16, [256])],
        );

        let overflow =
            [ArrayType::new_static(DataType::BF16, [128, 16_384]), ArrayType::new_static(DataType::BF16, [16_384, 32])];
        assert!(matches!(
            requirements(overflow),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` shared memory stride exceeds the descriptor encoding",
        ));
    }

    #[test]
    fn test_scale_columns() {
        assert_eq!(scale_columns(128, 1).unwrap(), 32);
        assert_eq!(scale_columns(256, 17).unwrap(), 64);
        assert_eq!(scale_columns(256, 128).unwrap(), 256);
        assert!(matches!(
            scale_columns(31, 4),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "scale storage requires rows divisible by 32 in [32, 256] and blocks in [1, 128]",
        ));
    }

    #[test]
    fn test_scale_requirements() {
        assert_eq!(
            scale_requirements(&ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]), false).unwrap(),
            ArrayType::new_static(DataType::U8, [512]),
        );

        // Even identically shaped scales need different transports for the two operands of a collective product.
        let scales = ArrayType::new_static(DataType::F8E8M0FNU, [256, 5]);
        assert_eq!(scale_requirements(&scales, true).unwrap(), ArrayType::new_static(DataType::U8, [1024]));
        assert_eq!(scale_requirements(&scales, false).unwrap(), ArrayType::new_static(DataType::U8, [2048]));

        for invalid in [ArrayType::new_static(DataType::F8E8M0FNU, [32]), ArrayType::new_static(DataType::U8, [32, 1])]
        {
            assert!(matches!(
                scale_requirements(&invalid, false),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "scale transport requires a rank-2 `f8e8m0fnu` or `f8e4m3fn` array",
            ));
        }
    }

    #[test]
    fn test_lowering_tmem_allocate_loop() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn products(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[inout(data_type = F32, rank = 2)] output: &mut Array,
        ) {
            for _index in 0..2 {
                output.store(tmem_matmul(left.load(), right.load()));
            }
        }

        let definition = products::definition(
            &ArrayType::new_static(DataType::BF16, [128, 16]),
            &ArrayType::new_static(DataType::BF16, [16, 32]),
            &ArrayType::new_static(DataType::F32, [128, 32]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let module = Compiler
            .module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();

        let mut counted = None;
        let mut sequence = Vec::new();
        for operation in operations(&module) {
            let step = match operation.name().as_str().unwrap() {
                "scf.for"
                    if operation.operand_value(0).unwrap().r#type().unwrap()
                        == mlir_context.signless_integer_type(64).as_ref() =>
                {
                    assert!(counted.is_none());
                    counted = Some(operation);
                    continue;
                }
                "nvvm.tcgen05.alloc" => "allocate",
                "llvm.call_intrinsic" => "mma",
                "nvvm.tcgen05.dealloc" => "release",
                _ => continue,
            };
            let guard = operation.parent_operation().unwrap().unwrap();
            assert_eq!(guard.parent_operation().unwrap().unwrap(), counted.unwrap());
            sequence.push(step);
        }
        assert_eq!(sequence, ["allocate", "mma", "release"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_allocate_conditional() {
        let definition = nested_product::definition(
            &ArrayType::new_static(DataType::BF16, [128, 16]),
            &ArrayType::new_static(DataType::BF16, [16, 32]),
            &ArrayType::scalar(DataType::Boolean),
        )
        .unwrap();
        let verified = definition.verify().unwrap();
        let operations = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .filter_map(|(id, instruction)| match instruction.operation() {
                Extension(Tmem(operation)) => Some((id, *operation)),
                _ => None,
            })
            .collect::<Vec<_>>();
        let region = operations[0].0.region();
        assert_ne!(region, definition.body().entry_region_ref().id());
        assert!(operations.iter().all(|(id, _)| id.region() == region));
        assert_eq!(
            operations.iter().map(|(_, operation)| *operation).collect::<Vec<_>>(),
            vec![
                TmemOperation::Allocate { rows: 128, columns: 32 },
                TmemOperation::Mma { accumulate: false },
                TmemOperation::Commit,
                TmemOperation::Wait,
                TmemOperation::Load,
                TmemOperation::Release,
            ],
        );

        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let Err(Error::Instruction { location, source }) =
            Compiler.module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
        else {
            panic!("expected rejection of the nested tensor memory allocation");
        };
        assert_eq!(location.instruction(), operations[0].0);
        let allocation = &definition.body().region_ref(region).unwrap().instructions()[operations[0].0.index()];
        assert_eq!(location.provenance(), allocation.provenance());
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason }
                if reason == "tensor memory operations require the entry region or a loop body with a single caller",
        ));
    }

    #[test]
    fn test_lowering_tmem_mma() {
        for (major, minor, rows) in [(10, 0, 128), (10, 1, 256), (11, 0, 128)] {
            let left = ArrayType::new_static(DataType::BF16, [rows, 16]);
            let right = ArrayType::new_static(DataType::BF16, [16, 32]);
            let definition = sum_of_products::definition(&left, &left, &right).unwrap();
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(major, minor)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();

            let module = Compiler
                .module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();

            let mut sequence = Vec::new();
            let mut products = Vec::new();
            for operation in operations(&module) {
                let name = operation.name().as_str().unwrap().to_owned();
                match name.as_str() {
                    "llvm.call_intrinsic" => {
                        // Operand four selects whether this issue adds the prior accumulator contents.
                        let enabled = integer_constant(operation.operand_value(4).unwrap());
                        products.push((operation.operand_value(0).unwrap(), enabled != 0));
                        sequence.push(name);
                    }
                    "nvvm.tcgen05.ld"
                    | "nvvm.tcgen05.alloc"
                    | "nvvm.tcgen05.commit"
                    | "nvvm.mbarrier.try_wait.parity"
                    | "nvvm.tcgen05.dealloc"
                    | "nvvm.tcgen05.relinquish_alloc_permit" => sequence.push(name),
                    _ => {}
                }
            }

            assert_eq!(
                sequence,
                [
                    "nvvm.tcgen05.alloc",
                    "llvm.call_intrinsic",
                    "nvvm.tcgen05.commit",
                    "nvvm.mbarrier.try_wait.parity",
                    "llvm.call_intrinsic",
                    "nvvm.tcgen05.commit",
                    "nvvm.mbarrier.try_wait.parity",
                    "nvvm.tcgen05.ld",
                    "nvvm.tcgen05.dealloc",
                    "nvvm.tcgen05.relinquish_alloc_permit",
                ],
            );
            let destination = products[0].0;
            assert_eq!(products, [(destination, false), (destination, true)]);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_from_tmem() {
        let mlir_context = Context::new();
        for (data_type, rows, columns) in [(DataType::BF16, 128, 32), (DataType::F16, 256, 64)] {
            let output = ArrayType::new_static(DataType::F32, [rows, 32]);
            let inputs = [
                ArrayType::new_static(data_type, [rows, columns]),
                ArrayType::new_static(data_type, [columns, 32]),
                output.clone(),
                ArrayType::scalar(DataType::I64),
            ];
            let call = KernelCallOperation::from_windows(
                Grid::empty(),
                inputs
                    .into_iter()
                    .map(|input| (input, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray))
                    .chain([(output, KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray)])
                    .collect(),
                vec![],
            )
            .unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let [left, right, initial, limit, output] = references.as_slice() else { unreachable!() };
                let context = left.context();
                let input = TmemOperation::AllocateInput { rows: rows as u16, columns: columns as u16, data_type };
                let allocation = TmemOperation::Allocate { rows: rows as u16, columns: 32 };
                let operand = context.bind(Extension(Tmem(input)), vec![], &[])?.remove(0);
                let accumulator = context.bind(Extension(Tmem(allocation)), vec![], &[])?.remove(0);
                context.bind(Extension(Tmem(TmemOperation::Store)), vec![], &[left.read()?, operand.clone()])?;
                context.bind(Extension(Tmem(TmemOperation::Store)), vec![], &[initial.read()?, accumulator.clone()])?;

                let state = vec![context.scalar::<i64>(0)?, limit.read()?, operand, right.clone(), accumulator];
                let results = context.while_loop(
                    4,
                    None,
                    state,
                    |_, state| state[0].less_than(&state[1]),
                    |body, mut state| {
                        let product = TmemOperation::MmaFromTmem { accumulate: true };
                        let inputs = [state[2].clone(), state[3].read()?, state[4].clone()];
                        let token = body.bind(Extension(Tmem(product)), vec![], &inputs)?;
                        body.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                        body.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                        state[0] = state[0].add(&body.scalar::<i64>(1)?)?;
                        Ok(state)
                    },
                )?;

                let result = context.bind(Extension(Tmem(TmemOperation::Load)), vec![], &results[4..5])?;
                output.write(&result[0])?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &results[4..5])?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &results[2..3])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();
            let options = Options::default();
            let schedule = KernelSchedule::default();

            // Only the right input needs a shared transport. Both addresses survive even a zero-trip loop.
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(plan.instruction_scratch.len(), 1);
            assert_eq!(plan.instruction_scratch[0].1, [ArrayType::new_static(data_type, [columns * 32 * 128 / rows])]);
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
            let mut sequence = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.alloc" => sequence.push("allocate"),
                    "nvvm.tcgen05.st" => sequence.push("store"),
                    "nvvm.tcgen05.wait" => {
                        let kind = operation
                            .attribute("kind")
                            .unwrap()
                            .unwrap()
                            .cast::<nvvm::Tcgen05WaitKindAttributeRef>()
                            .unwrap();
                        sequence.push(match kind.value().unwrap() {
                            nvvm::Tcgen05WaitKind::Load => "wait::ld",
                            nvvm::Tcgen05WaitKind::Store => "wait::st",
                        });
                    }
                    "scf.while" => sequence.push("loop"),
                    "llvm.call_intrinsic" => {
                        let guard = operation.parent_operation().unwrap().unwrap();
                        assert_eq!(guard.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.while"));
                        assert_eq!(
                            operation.string_attribute("intrin").unwrap().string().as_str(),
                            Ok("llvm.nvvm.tcgen05.mma.tensor"),
                        );
                        assert_ne!(integer_constant(operation.operand_value(4).unwrap()), 0);
                        sequence.push("mma");
                    }
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("complete"),
                    "nvvm.tcgen05.ld" => sequence.push("load"),
                    "nvvm.tcgen05.dealloc" => {
                        let guard = operation.parent_operation().unwrap().unwrap();
                        assert_eq!(guard.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
                        sequence.push("release");
                    }
                    _ => {}
                }
            }
            let mut expected = vec!["allocate", "allocate"];
            expected.extend(vec!["store"; columns / 32]);
            expected.extend(["wait::st", "store", "store", "wait::st", "loop"]);
            expected.extend(vec!["mma"; columns / 16]);
            expected.extend(["commit", "complete", "load", "wait::ld", "release", "release"]);
            assert_eq!(sequence, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_prefetch() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = series::definition(&left, &right, &left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());

        // One pair of swizzled operands, two alternating input pairs and a single reinitialized barrier.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.instruction_scratch.len(), 1);
        assert_eq!(plan.shared_memory.bytes, 15_392);

        for warps in 0..=3 {
            let schedule = match NonZeroUsize::new(warps) {
                None => schedule,
                Some(warps) => schedule.with_producer_warps(warps),
            };
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();

            let mut sequence = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "vector.load" => sequence.push("pack"),
                    "gpu.barrier" if !sequence.is_empty() => sequence.push("barrier"),
                    "llvm.call_intrinsic" => sequence.push("issue"),
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "nvgpu.device_async_copy" => sequence.push("copy"),
                    "nvgpu.device_async_wait" => sequence.push("drain"),
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                    "nvvm.tcgen05.ld" => break,
                    _ => (),
                }
            }
            let mut expected =
                ["pack", "pack", "barrier", "issue", "commit", "copy", "copy", "drain", "wait", "barrier"].repeat(4);
            expected.extend(["pack", "pack", "barrier", "issue", "commit", "wait", "barrier"]);
            assert_eq!(sequence, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_prefetch_multiple_uses() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let series = series::definition(&left, &right, &left, &right).unwrap();
        let definition = KernelDefinition::trace(series.operation().clone(), |(references, _)| {
            let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
            let result = with_tmem_accumulator(&left, &right, |accumulator| {
                let reused_left = ValueProjection::<ArrayType>::into_projected(references[2].read()?)?;
                let reused_right = ValueProjection::<ArrayType>::into_projected(references[3].read()?)?;
                accumulator.accumulate(&reused_left, &reused_right)?;
                for _ in 0..2 {
                    let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                    let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                    accumulator.accumulate(&left, &right)?;
                }
                accumulator.accumulate(&reused_left, &reused_right)
            })?;
            references[4].write(result.value())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let plan = Plan::new(&verified, &target, &options, &schedule).unwrap();

        // The first pair remains live through the final product. Neither of the next two pairs can overwrite it.
        assert_eq!(plan.prefetches().len(), 6);
        assert!(plan.prefetches().iter().all(|id| !plan.matrix.slots.contains_key(id)));

        let mlir_context = Context::new();
        let module = Compiler.module(&mlir_context, &verified, &target, &options, &schedule).unwrap();
        assert_eq!(module.verify(), Ok(true));
    }

    #[test]
    fn test_lowering_tmem_mma_prefetch_mixed_shapes() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());

        let wider_left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let taller_right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let mixed = series::definition(&left, &right, &wider_left, &taller_right).unwrap();
        let mixed = mixed.verify().unwrap();
        let larger = target.clone().with_maximum_shared_memory_bytes(51_264).unwrap();
        let plan = Plan::new(&mixed, &larger, &options, &schedule).unwrap();
        assert_eq!(plan.instruction_scratch.len(), 3);
        assert_eq!(plan.shared_memory.bytes, 51_264);
        assert!(matches!(
            Plan::new(&mixed, &target, &options, &schedule),
            Err(Error::SharedMemory { required: 51_264, maximum: 49_152 }),
        ));
    }

    #[test]
    fn test_lowering_tmem_scale_copy() {
        for (rows, packed, post_scale) in
            [(128, false, false), (256, false, false), (128, true, false), (256, true, false), (128, true, true)]
        {
            let definition = scaled_product(rows, packed, post_scale);
            let mapped = packed && rows == 256;
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();

            // Both operands can be packed directly. Only a tile consumed by arithmetic needs a snapshot.
            let target = if post_scale { target.with_maximum_shared_memory_bytes(131_072).unwrap() } else { target };
            let plan = Plan::new(&verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(plan.matrix.direct.len(), if post_scale { 2 } else { 3 });

            let module = Compiler
                .module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();
            assert_eq!(module.verify(), Ok(true));

            let mut post_operations = Vec::new();
            let mut scale_tiles = Vec::new();
            let mut products = Vec::new();
            let mut mapped_rows = Vec::new();
            for operation in operations(&module) {
                let name = operation.name().as_str().unwrap().to_owned();

                // Trace the first two shared byte reads to the 128-row tile selection for each set of scales.
                // A collective left read starts at `(block_id % 2) * 128`. All other reads enumerate the tiles.
                if name == (if packed { "vector.load" } else { "memref.load" })
                    && scale_tiles.len() < 2
                    && operation.result_type(0).unwrap().to_string() == (if packed { "vector<4xi8>" } else { "i8" })
                    && is_shared(operation.operand_value(0).unwrap())
                {
                    let address = producer(operation.operand_value(1).unwrap());
                    let index = producer(address.operand_value(1).unwrap());
                    let row_start = producer(index.operand_value(0).unwrap());
                    let row = producer(row_start.operand_value(0).unwrap());
                    let quarter = producer(row.operand_value(0).unwrap());
                    let row_base = producer(quarter.operand_value(0).unwrap());
                    assert_eq!(row_base.name().as_str(), Ok("arith.muli"));
                    assert_eq!(integer_constant(row_base.operand_value(1).unwrap()), 128);
                    let tile = producer(row_base.operand_value(0).unwrap());
                    if tile.name().as_str() == Ok("arith.remui") {
                        assert_eq!(
                            tile.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(),
                            0,
                        );
                        assert_eq!(integer_constant(tile.operand_value(1).unwrap()), 2);
                    }
                    scale_tiles.push(tile.name().as_str().unwrap().to_owned());
                }

                // A grid step moves a full input tile. The second CTA starts halfway through that tile.
                if mapped
                    && name == "vector.store"
                    && is_shared(operation.operand_value(1).unwrap())
                    && operation.operand_value(0).unwrap().r#type().unwrap().to_string() == "vector<8xi8>"
                {
                    let signed = producer(operation.operand_value(0).unwrap());
                    assert_eq!(signed.name().as_str(), Ok("arith.xori"));
                    let load = producer(signed.operand_value(0).unwrap());
                    assert_eq!(load.name().as_str(), Ok("vector.load"));
                    assert!(!is_shared(load.operand_value(0).unwrap()));
                    assert_eq!(load.result_type(0).unwrap().to_string(), "vector<8xi8>");
                    assert_eq!(load.integer_attribute("alignment").unwrap().signless_value(), 8);
                    assert_eq!(operation.integer_attribute("alignment").unwrap().signless_value(), 8);
                    let address = producer(load.operand_value(1).unwrap());
                    let origin = producer(address.operand_value(0).unwrap());
                    let row_origin = producer(origin.operand_value(0).unwrap());
                    let row_offset = producer(row_origin.operand_value(1).unwrap());
                    let start = producer(row_offset.operand_value(0).unwrap());
                    let physical = producer(address.operand_value(1).unwrap());
                    let row_start = producer(physical.operand_value(0).unwrap());
                    let row = producer(row_start.operand_value(0).unwrap());
                    let offset = producer(row.operand_value(1).unwrap());
                    mapped_rows.push((
                        integer_constant(start.operand_value(1).unwrap()),
                        integer_constant(offset.operand_value(1).unwrap()),
                    ));

                    // The same tile row supplies one sign for all sixteen elements, in both nibbles.
                    let broadcast = producer(signed.operand_value(1).unwrap());
                    assert_eq!(broadcast.name().as_str(), Ok("vector.broadcast"));
                    let mask = producer(broadcast.operand_value(0).unwrap());
                    assert_eq!(mask.name().as_str(), Ok("arith.ori"));
                    let low = producer(mask.operand_value(1).unwrap());
                    assert_eq!(low.name().as_str(), Ok("arith.shrui"));
                    assert_eq!(integer_constant(low.operand_value(1).unwrap()), 4);
                    assert_eq!(low.operand_value(0).unwrap(), mask.operand_value(0).unwrap());
                    let sign = producer(mask.operand_value(0).unwrap());
                    assert!(is_shared(sign.operand_value(0).unwrap()));
                    let index = producer(sign.operand_value(1).unwrap());
                    let scale_row = producer(index.operand_value(0).unwrap());
                    assert_eq!(scale_row.operand_value(0).unwrap(), row_start.operand_value(0).unwrap());
                    let column = producer(index.operand_value(1).unwrap());
                    assert_eq!(column.name().as_str(), Ok("arith.divui"));
                    assert_eq!(column.operand_value(0).unwrap(), physical.operand_value(1).unwrap());
                    assert_eq!(integer_constant(column.operand_value(1).unwrap()), 8);
                }

                if matches!(name.as_str(), "arith.mulf" | "arith.addf") {
                    post_operations.push(name.clone());
                }
                if name == "llvm.call_intrinsic" {
                    let intrinsic = if packed {
                        "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16"
                    } else {
                        "llvm.nvvm.tcgen05.mma.shared.mxf8f6f4.block_scale.block32"
                    };
                    assert_eq!(operation.attribute("intrin").unwrap().unwrap().to_string(), format!("\"{intrinsic}\""));
                    assert_eq!(operation.operand_count(), 10);
                    assert_eq!(operation.result_count(), 0);
                    let descriptor = integer_constant(operation.operand_value(3).unwrap());
                    let scale_offsets = [5, 6].map(|index| {
                        let pointer = producer(operation.operand_value(index).unwrap());
                        let address = producer(pointer.operand_value(0).unwrap());
                        integer_constant(address.operand_value(1).unwrap())
                    });
                    products.push((descriptor, scale_offsets));
                }
            }

            if mapped {
                assert_eq!(mapped_rows, [(256, 128), (32, 16)]);
            }
            assert_eq!(scale_tiles, [if rows == 256 { "arith.remui" } else { "arith.divui" }, "arith.divui"]);
            assert_eq!(post_operations, if post_scale { vec!["arith.mulf", "arith.addf"] } else { vec![] });

            // `NVFP4` advances by one tile per issue. `MXFP8` selects the next scale within each tile instead.
            let shape = if rows == 256 { 0x1008_0000 } else { 0x0808_0000 };
            if packed {
                let descriptor = shape | 0x480;
                assert_eq!(products, [(descriptor, [0, 0]), (descriptor, [if rows == 256 { 8 } else { 4 }, 4])]);
            } else {
                assert_eq!(products, [(shape | 0x0080_0000, [0, 0]), (shape | 0x2080_0010, [0, 0])]);
            }

            // The mapped product is round-tripped with attribute checks below.
            if !mapped {
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_tmem_scale_copy_window() {
        /// Each program reads four of twelve scale columns for its right-hand side input.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = 2, column = 3))]
        fn mapped(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2, block = [32, 4], index = [row, column])] right_scales: &Array,
            #[output(data_type = F32, shape = [256, 96], block = [128, 32], index = [row, column])] output: &mut Array,
        ) {
            output.store(tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load()));
        }

        let definition = mapped::definition(
            &ArrayType::new_static(DataType::U8, [128, 32]),
            &ArrayType::new_static(DataType::U8, [32, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 4]),
            &ArrayType::new_static(DataType::F8E4M3FN, [64, 12]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

        // Follow the sign stores to their original scale reads. Only the reads include the mapped origin and stride.
        let mut strides = Vec::new();
        for store in operations(&module) {
            if store.name().as_str() != Ok("vector.store") {
                continue;
            }
            let sign = producer(store.operand_value(0).unwrap());
            if sign.name().as_str() != Ok("arith.andi") {
                continue;
            }
            let load = producer(sign.operand_value(0).unwrap());
            assert_eq!(load.result_type(0).unwrap().to_string(), "vector<4xi8>");
            assert!(!is_shared(load.operand_value(0).unwrap()));
            let address = producer(load.operand_value(1).unwrap());
            let source = producer(address.operand_value(1).unwrap());
            let destination = producer(store.operand_value(2).unwrap());
            let input_row = producer(source.operand_value(0).unwrap());
            let output_row = producer(destination.operand_value(0).unwrap());
            assert_eq!(input_row.operand_value(0).unwrap(), output_row.operand_value(0).unwrap());
            assert_eq!(source.operand_value(1).unwrap(), destination.operand_value(1).unwrap());
            strides.push((
                integer_constant(input_row.operand_value(1).unwrap()),
                integer_constant(output_row.operand_value(1).unwrap()),
            ));
        }
        assert_eq!(strides, [(4, 4), (12, 4)]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_scale_copy_serialization() {
        // Omitted group and multicast attributes would still verify with their single-CTA defaults.
        let definition = scaled_product(256, true, false);
        let verified = definition.verify().unwrap();
        let target =
            Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let mlir_context = Context::new();
        let module = Compiler
            .module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();

        let restored_context = Context::new();
        let restored = deserialize(&restored_context, &serialize(&module).unwrap());
        let group = restored_context.nvvm_cta_group_kind_attribute(nvvm::CtaGroupKind::Cta2).unwrap();
        let shape = restored_context.nvvm_tcgen05_cp_shape_attribute(nvvm::Tcgen05CpShape::Shape32x128b).unwrap();
        let multicast = restored_context.nvvm_tcgen05_cp_multicast_attribute(nvvm::Tcgen05CpMulticast::Warpx4).unwrap();
        let load = restored_context.nvvm_tcgen05_ld_st_shape_attribute(nvvm::Tcgen05LdStShape::Shape32x32b).unwrap();
        let wait = restored_context.nvvm_tcgen05_wait_kind_attribute(nvvm::Tcgen05WaitKind::Load).unwrap();

        let mut sequence = Vec::new();
        for operation in operations(&restored) {
            let name = operation.name().as_str().unwrap().to_owned();
            if matches!(
                name.as_str(),
                "nvvm.tcgen05.alloc"
                    | "nvvm.tcgen05.dealloc"
                    | "nvvm.tcgen05.commit"
                    | "nvvm.tcgen05.relinquish_alloc_permit"
                    | "nvvm.tcgen05.cp",
            ) {
                assert_eq!(operation.attribute("group").unwrap(), Some(group.as_ref()));
            }
            match name.as_str() {
                "nvvm.tcgen05.alloc" => sequence.push("allocate"),
                "nvvm.fence.proxy" => sequence.push("proxy"),
                "nvvm.tcgen05.fence" => {
                    let kind = operation
                        .attribute("kind")
                        .unwrap()
                        .unwrap()
                        .cast::<nvvm::Tcgen05FenceKindAttributeRef>()
                        .unwrap();
                    sequence.push(kind.value().unwrap().as_str());
                }
                "nvvm.tcgen05.cp" => {
                    assert_eq!(operation.attribute("shape").unwrap(), Some(shape.as_ref()));
                    assert_eq!(operation.attribute("multicast").unwrap(), Some(multicast.as_ref()));
                    sequence.push("copy");
                }
                "llvm.call_intrinsic" => sequence.push("issue"),
                "nvvm.tcgen05.commit" => {
                    assert_eq!(operation.operand_count(), 2);
                    assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 3);
                    sequence.push("commit");
                }
                "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                "nvvm.tcgen05.ld" => {
                    assert_eq!(operation.attribute("shape").unwrap(), Some(load.as_ref()));
                    assert_eq!(operation.result_type(0).unwrap().to_string(), "vector<32xi32>");
                    sequence.push("load");
                }
                "nvvm.tcgen05.wait" => {
                    assert_eq!(operation.attribute("kind").unwrap(), Some(wait.as_ref()));
                    sequence.push("wait::ld");
                }
                "nvvm.tcgen05.dealloc" => sequence.push("release"),
                "nvvm.tcgen05.relinquish_alloc_permit" => sequence.push("relinquish"),
                _ => (),
            }
        }

        let mut expected =
            ["allocate", "proxy", "after", "copy", "copy", "commit", "wait", "before", "after"].repeat(2);
        expected.extend(["allocate", "proxy", "after", "issue", "issue", "commit", "wait", "before", "after"]);
        expected.extend(["load", "wait::ld", "before"]);
        expected.extend(["release", "release", "release", "relinquish"]);
        assert_eq!(sequence, expected);
    }

    #[test]
    fn test_lowering_tmem_wait() {
        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let product = product::definition::<bf16>(&left, &right).unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        for dependent in [false, true] {
            let definition = KernelDefinition::trace(product.operation().clone(), |(references, _)| {
                let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                let result = with_tmem_accumulator(&left, &right, |accumulator| {
                    let next = right.matrix_transpose()?;
                    let next = if dependent { next.matrix_transpose()? } else { next };
                    accumulator.accumulate(&left, &next)
                })?;
                references[2].write(result.value())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            if dependent {
                // The second transpose would read the first one's shared result before the wait.
                let expected = "wait for the pending tensor memory operation before synchronizing the block";
                assert!(matches!(
                    Plan::new(&kernel, &target, &options, &schedule),
                    Err(Error::Instruction { location, source })
                        if location.instruction().index() == 5
                            && matches!(*source, Error::Unsupported { operation: "transpose", ref reason }
                                if reason == expected),
                ));
                continue;
            }

            let mlir_context = Context::new();
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();

            let mut sequence = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "memref.store" if !sequence.is_empty() => sequence.push("store"),
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                    "nvvm.mbarrier.inval" => sequence.push("retire"),
                    "gpu.barrier" if !sequence.is_empty() => {
                        sequence.push("barrier");
                        break;
                    }
                    _ => (),
                }
            }
            assert_eq!(sequence, ["commit", "store", "wait", "retire", "barrier"]);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_load_row_factors() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(tile = 2))]
        fn scaled(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2, block = [128, 1], index = [0, tile])] rows: &Array,
            #[input(data_type = F32, rank = 2, block = [1, 1], index = [0, tile])] scale: &Array,
            #[output(data_type = F32, shape = [128, 64], block = [128, 32], index = [0, tile])] output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()) * rows.load() * scale.load());
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let rows = ArrayType::new_static(DataType::F32, [128, 2]);
        let scale = ArrayType::new_static(DataType::F32, [1, 2]);
        let definition = scaled::definition(&left, &right, &rows, &scale).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let module = Compiler
            .module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert_eq!(module.verify(), Ok(true));

        // Multiply the loaded vector twice in the original order before writing it directly to the output.
        let [_, store] = named_operations(&module, "vector.store");
        assert!(!is_shared(store.operand_value(1).unwrap()));
        let [first, second] = named_operations(&module, "arith.mulf");
        assert_eq!(producer(store.operand_value(0).unwrap()), second);
        assert_eq!(producer(second.operand_value(0).unwrap()), first);
        assert_eq!(producer(first.operand_value(0).unwrap()).name().as_str(), Ok("arith.bitcast"));

        // The first factor advances by the physical row stride even though the window is one column wide.
        let [rows, _] = [first, second].map(|multiply| {
            let broadcast = producer(multiply.operand_value(1).unwrap());
            assert_eq!(broadcast.name().as_str(), Ok("vector.broadcast"));
            let load = producer(broadcast.operand_value(0).unwrap());
            assert!(!is_shared(load.operand_value(0).unwrap()));
            producer(load.operand_value(1).unwrap())
        });
        let offset = producer(rows.operand_value(0).unwrap());
        assert_eq!(offset.name().as_str(), Ok("arith.muli"));
        assert_eq!(integer_constant(offset.operand_value(1).unwrap()), 2);
    }

    #[test]
    fn test_lowering_tmem_update_sum() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn accumulate<const N: usize>(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[input(data_type = F32, rank = 2)] columns: &Array,
            #[output(data_type = F32, shape = [128, N])] output: &mut Array,
        ) {
            let mut sum = zeros::<f32>([128, N]);
            for index in 0..2 {
                let row = rows.load();
                let column = columns.load();
                let product = tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load());
                sum += product * row * column;
            }
            output.store(sum);
        }

        let context = Context::new();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(128 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        for (channels, width) in [(256, 256), (32, 1)] {
            let definition = if channels == 256 { accumulate::definition::<256> } else { accumulate::definition::<32> };
            let definition = definition(
                &ArrayType::new_static(DataType::U8, [128, 32]),
                &ArrayType::new_static(DataType::U8, [channels, 32]),
                &ArrayType::new_static(DataType::F8E4M3FN, [128, 4]),
                &ArrayType::new_static(DataType::F8E4M3FN, [channels, 4]),
                &ArrayType::new_static(DataType::F32, [128, 1]),
                &ArrayType::new_static(DataType::F32, [1, width]),
            )
            .unwrap();
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

            // A single broadcast scalar cannot supply a full vector of column factors.
            if width == 1 {
                let [add] = named_operations(&module, "arith.addf");
                assert_eq!(add.result_type(0).unwrap().to_string(), "f32");
            } else {
                // Two 128-column issues share one set of factors. The second must continue at column 128.
                let adds = named_operations::<8>(&module, "arith.addf");
                for (index, add) in adds.into_iter().enumerate() {
                    let columns = producer(add.operand_value(1).unwrap());
                    let rows = producer(columns.operand_value(0).unwrap());
                    let factors = producer(columns.operand_value(1).unwrap());
                    assert_eq!(rows.name().as_str(), Ok("arith.mulf"));
                    assert_eq!(columns.name().as_str(), Ok("arith.mulf"));
                    assert_eq!(producer(rows.operand_value(1).unwrap()).name().as_str(), Ok("vector.broadcast"));
                    assert_eq!(factors.name().as_str(), Ok("vector.load"));
                    assert_eq!(integer_constant(factors.operand_value(1).unwrap()), (index * 32) as i64);
                }
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_load_multiple_uses() {
        #[kernel(crate = "ryft_kernels")]
        fn scaled(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
            #[output(data_type = F32, shape = [128, 32])] original: &mut Array,
        ) {
            let product = left.load().dot::<f32>(right.load());
            output.store(product * rows.load());
            original.store(product);
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let rows = ArrayType::new_static(DataType::F32, [128, 1]);
        let definition = scaled::definition(&left, &right, &rows).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert_eq!(module.verify(), Ok(true));

        // Keep the unscaled product available for the second reader.
        let [_, store] = named_operations(&module, "vector.store");
        assert!(is_shared(store.operand_value(1).unwrap()));
        assert_eq!(producer(store.operand_value(0).unwrap()).name().as_str(), Ok("arith.bitcast"));
    }

    #[test]
    fn test_lowering_tmem_load_before_reuse() {
        for (data_type, rows) in
            [(DataType::F16, 128), (DataType::BF16, 128), (DataType::F16, 256), (DataType::BF16, 256)]
        {
            let left = ArrayType::new_static(data_type, [rows, 16]);
            let right = ArrayType::new_static(data_type, [16, 32]);
            let product = match data_type {
                DataType::F16 => product::definition::<f16>(&left, &right),
                DataType::BF16 => product::definition::<bf16>(&left, &right),
                _ => unreachable!(),
            }
            .unwrap();

            let definition = KernelDefinition::trace(product.operation().clone(), |(references, _)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows: rows as u16, columns: 32 };
                let destination = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);

                // Reuse the allocation for an overwrite and an accumulation after reading the preceding result.
                for accumulate in [false, false, true] {
                    let inputs = [references[0].read()?, references[1].read()?, destination.clone()];
                    let token = context.bind(Extension(Tmem(TmemOperation::Mma { accumulate })), vec![], &inputs)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                    let result = context
                        .bind(Extension(Tmem(TmemOperation::Load)), vec![], std::slice::from_ref(&destination))?
                        .remove(0);
                    references[2].write(&result)?;
                }

                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[destination])?;
                Ok(())
            })
            .unwrap();

            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();
            let module = Compiler
                .module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();

            let mut sequence = Vec::new();
            let mut products = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.alloc" => sequence.push("allocate"),
                    "nvvm.fence.proxy" => sequence.push("proxy"),
                    "gpu.barrier" if !sequence.is_empty() => sequence.push("barrier"),
                    "nvvm.cluster.arrive" if !sequence.is_empty() => sequence.push("arrive"),
                    "nvvm.cluster.wait" if !sequence.is_empty() => sequence.push("cluster wait"),
                    "nvvm.tcgen05.fence" => {
                        let kind = operation
                            .attribute("kind")
                            .unwrap()
                            .unwrap()
                            .cast::<nvvm::Tcgen05FenceKindAttributeRef>()
                            .unwrap();
                        sequence.push(kind.value().unwrap().as_str());
                    }
                    "llvm.call_intrinsic" => {
                        assert_eq!(
                            operation.attribute("intrin").unwrap().unwrap().to_string(),
                            "\"llvm.nvvm.tcgen05.mma.shared\"",
                        );
                        assert_eq!(operation.operand_count(), 9);
                        assert_eq!(operation.result_count(), 0);
                        let descriptor = integer_constant(operation.operand_value(3).unwrap());
                        let accumulate = integer_constant(operation.operand_value(4).unwrap()) != 0;
                        products.push((descriptor, accumulate));

                        // Version 1, 32-byte swizzle and an eight-row stride of 256 bytes in 16-byte units.
                        for index in [1, 2] {
                            let operand = producer(operation.operand_value(index).unwrap());
                            let shared = producer(operand.operand_value(0).unwrap());
                            assert_eq!(
                                integer_constant(shared.operand_value(1).unwrap()) as u64,
                                0xc000_4010_0000_0000,
                            );
                        }
                        sequence.push("issue");
                    }
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                    "nvvm.tcgen05.ld" => sequence.push("load"),
                    "nvvm.tcgen05.wait" => sequence.push("wait::ld"),
                    "nvvm.tcgen05.dealloc" => {
                        sequence.push("release");
                        break;
                    }
                    _ => (),
                }
            }

            let shape = if rows == 256 { 0x1008_0000 } else { 0x0808_0000 };
            let descriptor = shape | if data_type == DataType::BF16 { 0x490 } else { 0x10 };
            assert_eq!(products, [(descriptor, false), (descriptor, false), (descriptor, true)]);

            let barrier = if rows == 256 { &["barrier", "arrive", "cluster wait"][..] } else { &["barrier"] };
            let mut expected = vec!["allocate"];
            expected.extend_from_slice(barrier);
            for _ in 0..3 {
                expected.push("proxy");
                expected.extend_from_slice(barrier);
                expected.extend(["after", "issue", "commit", "wait", "before"]);
                expected.extend_from_slice(barrier);
                expected.push("after");
                expected.extend(["load", "wait::ld", "before"]);
                expected.extend_from_slice(barrier);
            }
            expected.extend_from_slice(barrier);
            expected.push("release");
            assert_eq!(sequence, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_pack_vector() {
        let context = Context::new();
        let location = context.unknown_location();
        let dimensions = [VectorTypeDimension::Fixed(32)];
        let floats = context.vector_type(context.float32_type(), &dimensions, location).unwrap();
        let mut block = context.block(&[(floats.as_ref(), location), (context.index_type().as_ref(), location)]);
        let row = block.argument(0).unwrap().as_ref();
        let thread = block.argument(1).unwrap().as_ref();
        let lowering = lowering(&context, thread, thread);

        // Round once before packing two values per column. Accumulators retain every bit of the original row.
        for (data_type, columns) in [(DataType::F32, 32), (DataType::F16, 16), (DataType::BF16, 16)] {
            let packed = producer(lowering.tmem_pack_vector(&mut block, row, data_type, columns).unwrap());
            assert_eq!(packed.name().as_str(), Ok("vector.bitcast"));
            assert_eq!(packed.result_type(0).unwrap().to_string(), format!("vector<{columns}xi32>"));
            let source = packed.operand_value(0).unwrap();
            if data_type == DataType::F32 {
                assert_eq!(source, row);
            } else {
                let conversion = producer(source);
                assert_eq!(conversion.name().as_str(), Ok("arith.truncf"));
                assert_eq!(conversion.operand_value(0).unwrap(), row);
                let element = element_type(&context, data_type).unwrap();
                assert_eq!(
                    source.r#type().unwrap(),
                    context.vector_type(element, &dimensions, location).unwrap().as_ref(),
                );
            }
        }
    }

    #[test]
    fn test_lowering_tmem_pack_mxfp8() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn multiply(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let input = left.load();
            let tiles = right.tiles([32, 32]).pad(0);
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..3 {
                let matrix = tiles.load([index, 0]);
                let columns = right_scales.load();
                let first = tmem_scaled_matmul(input, matrix, left_scales.load(), columns);
                let second = tmem_scaled_matmul(input, matrix.transpose([1, 0]), left_scales.load(), columns);
                total += first + second;
            }
            output.store(total);
        }

        let definition = multiply::definition(
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [96, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(128 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

        // Both products share one packed left input despite the separate scale reads. Only the transposed right
        // input stores consecutive contraction elements in a sector.
        let sector = context
            .vector_type(
                context.signless_integer_type(8),
                &[VectorTypeDimension::Fixed(16)],
                context.unknown_location(),
            )
            .unwrap();
        let mut sources = Vec::new();
        for store in operations(&module) {
            if store.name().as_str() == Ok("vector.store")
                && store.operand_value(0).unwrap().r#type().unwrap() == sector.as_ref()
            {
                assert!(is_shared(store.operand_value(1).unwrap()));
                let load = producer(store.operand_value(0).unwrap());
                assert_eq!(load.name().as_str(), Ok("vector.load"));
                assert_eq!(load.integer_attribute("alignment").unwrap().signless_value(), 16);
                assert_eq!(store.integer_attribute("alignment").unwrap().signless_value(), 16);
                sources.push(is_shared(load.operand_value(0).unwrap()));
            }
        }
        assert_eq!(sources, [false, true]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_pack_invariant_input() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn projections(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] first_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] second_scales: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let matrix = left.load();
            let first = first_scales.load();
            let second = second_scales.load();
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..3 {
                let values = right.load();
                let factors = scales.load();
                let product = tmem_scaled_matmul(matrix, values, first, factors);
                total += product + tmem_scaled_matmul(matrix, values, second, factors);
            }
            output.store(total);
        }

        let scales = ArrayType::new_static(DataType::F8E4M3FN, [128, 4]);
        let definition = projections::definition(
            &ArrayType::new_static(DataType::U8, [128, 32]),
            &scales,
            &scales,
            &ArrayType::new_static(DataType::U8, [32, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [32, 4]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(128 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

        // The same bytes with different scale signs need distinct packed inputs and scale intervals.
        // Without room for the second input, both products refresh the signs and pack inside the loop.
        let context = Context::new();
        for (budget, expected) in [(plan.shared_memory.bytes, 2), (plan.shared_memory.bytes - 1, 0)] {
            let schedule = schedule.with_maximum_scratch_bytes(budget);
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let mut packed = Vec::new();
            let mut scales = 0;
            for operation in operations(&module) {
                if operation.name().as_str() == Ok("nvvm.tcgen05.cp") {
                    let issuer = operation.parent_operation().unwrap().unwrap();
                    let parent = issuer.parent_operation().unwrap().unwrap();
                    if parent.name().as_str() == Ok("gpu.launch") {
                        scales += 1;
                    }
                }
                if operation.name().as_str() == Ok("vector.store")
                    && is_shared(operation.operand_value(1).unwrap())
                    && producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("arith.xori")
                {
                    let packing = operation.parent_operation().unwrap().unwrap();
                    let parent = packing.parent_operation().unwrap().unwrap();
                    if parent.name().as_str() == Ok("gpu.launch") {
                        packed.push(operation.operand_value(1).unwrap());
                    }
                }
            }
            assert_eq!(packed.len(), expected);
            assert_eq!(scales, expected);
            if expected == 2 {
                assert_ne!(packed[0], packed[1]);
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_pack_before_publication() {
        let mlir_context = Context::new();
        let input = ArrayType::new_static(DataType::BF16, [128, 16]);
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        module::build(
            &mlir_context,
            &target,
            "prefetch",
            &[(0, input.clone())],
            &SharedMemory::new(
                vec![(input.clone(), 16), (ArrayType::new_static(DataType::BF16, [2048]), 256)],
                target.maximum_shared_memory_bytes(),
            )
            .unwrap(),
            &[],
            [1, 1, 1],
            |block, globals, shared, _| {
                let mut lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                let region = RegionId::new(0);
                let source = ValueId::new(region, AtomId::new(0));
                let snapshot = ValueId::new(region, AtomId::new(1));
                lowering.synchronization = vec![CtaSynchronization::new(
                    NonZeroU32::new(128).unwrap(),
                    HashMap::from([(source, input.clone()), (snapshot, input.clone())]),
                )?];
                let source = lowering.reference(
                    block,
                    Buffer { owner: source, storage: Storage::Global(globals[0]), r#type: input.clone() },
                )?;
                let operand = lowering.reference(
                    block,
                    Buffer { owner: snapshot, storage: Storage::Shared(shared[0]), r#type: input.clone() },
                )?;

                // Only the final warp copies. Waiting drains its groups but cannot publish them to warp zero.
                lowering.issue_copy(block, &source, &operand, snapshot, Some(32))?;
                lowering.wait_groups(block, 0)?;
                let read = InstructionId::new(region, 1);
                lowering.current_instruction = Some(read);
                lowering.tmem_pack(block, &operand, shared[1], 0, 2, None)?;
                lowering.barrier(block)?;
                assert_eq!(
                    lowering.synchronization[0].simulate(),
                    Err(SynchronizationError::PendingAccess { thread: 0, instruction: read, value: snapshot }),
                );
                Ok(())
            },
        )
        .unwrap();
    }

    #[test]
    fn test_lowering_cluster_gather_rows() {
        /// Multiplies mapped tiles and masks the last output tile when the result has fewer columns than the product.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = 2, column = 3))]
        fn mapped<const ROWS: usize, const COLUMNS: usize>(
            #[input(data_type = F16, rank = 2, block = [ROWS, 16], index = [row, 0])] left: &Array,
            #[input(data_type = F16, rank = 2, block = [16, 32], index = [0, column])] right: &Array,
            #[output(
                data_type = F32,
                shape = [left.shape()[0], COLUMNS],
                block = [ROWS, 32],
                index = [row, column],
                boundary = masked,
            )]
            output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()));
        }

        /// Checks that clipping adds one shared output tile and requires a gather only when two blocks share the tile.
        fn check<const ROWS: usize>() {
            let left = ArrayType::new_static(DataType::F16, [2 * ROWS, 16]);
            let right = ArrayType::new_static(DataType::F16, [16, 96]);
            let mlir_context = Context::new();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((ROWS / 128) as u32)
                .unwrap();
            let options = Options::default();
            let schedule = KernelSchedule::default();
            let lower = |definition: KernelDefinition<GpuOperation>| {
                let kernel = definition.verify().unwrap();
                let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
                let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
                assert_eq!(module.verify(), Ok(true));

                let gathered =
                    operations(&module).into_iter().any(|operation| operation.name().as_str() == Ok("nvvm.mapa"));
                (plan.shared_memory.bytes, gathered)
            };
            let (complete, gathered) = lower(mapped::definition::<ROWS, 96>(&left, &right).unwrap());

            assert!(!gathered);
            let clipped = lower(mapped::definition::<ROWS, 95>(&left, &right).unwrap());
            assert_eq!(clipped, (complete.next_multiple_of(16) + ROWS * 32 * 4, ROWS == 256));
        }

        check::<128>();
        check::<256>();
    }

    #[test]
    fn test_operand_slice() {
        let mlir_context = Context::new();
        let matrix = ArrayType::new_static(DataType::BF16, [512, 64]);
        let owner = ValueId::new(RegionId::new(0), AtomId::new(0));
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        module::build(
            &mlir_context,
            &target,
            "matrix_window",
            &[(0, matrix.clone())],
            &SharedMemory::default(),
            &[],
            [1, 1, 1],
            |block, globals, _, _| {
                let lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                let root = lowering
                    .reference(block, Buffer { owner, storage: Storage::Global(globals[0]), r#type: matrix.clone() })?;
                let starts = [lowering.index(block, 256)?, lowering.index(block, 32)?];
                let mut window = lowering.window(block, &root, &starts, &[256, 32])?;

                // An unknown origin requires covering every possible tile, including those read by the second CTA.
                assert_eq!(operand_slice(&window, 0, Some(1)), (owner, root.static_transform.unwrap()));

                // A known origin lets us reserve just the rows or columns owned by the second CTA.
                window.static_transform =
                    Some(ArrayReferenceTransform::Slice { axes: vec![(256..512).into(), (32..64).into()] });
                assert_eq!(
                    operand_slice(&window, 0, Some(1)),
                    (owner, ArrayReferenceTransform::Slice { axes: vec![(384..512).into(), (32..64).into()] }),
                );
                assert_eq!(
                    operand_slice(&window, 1, Some(1)),
                    (owner, ArrayReferenceTransform::Slice { axes: vec![(256..512).into(), (48..64).into()] }),
                );
                Ok(())
            },
        )
        .unwrap();
    }
}
