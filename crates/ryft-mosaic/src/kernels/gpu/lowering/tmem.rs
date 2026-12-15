//! Datacenter Blackwell tensor-memory transport through native NVVM instructions.
//!
//! Instruction and shared descriptors follow PTX 9.2 sections 9.7.16.4.1–2. Operand packing uses eight-row atoms with
//! 32 bytes per row, the 32-byte swizzle, and 256-byte base alignment. All lanes of warp zero allocate and deallocate
//! collectively. The elected CTA's thread zero issues MMA and commits its completion barriers. After completion, each
//! CTA's four warps load their own 128 accumulator rows using `tcgen05.ld.32x32b` and `wait::ld`. Cooperative kernels
//! then exchange row halves through cluster shared memory.
//!
//! Each CTA needs the left scales for its own 128 rows and the right scales for every output column. The native
//! `32x128b.warpx4` copy replicates these scales across all four warps within the CTA. They become readable after
//! the explicit completion wait.

use ryft_core::{ArrayReferenceTransform, ArraySliceAxis, ArrayType, DataType, ValueId};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, llvm, memref, nvvm, scf, vector};
use ryft_mlir::{Attribute, Block, DetachedBlock, Type, TypeRef, UnknownLocationRef};

use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::{Buffer, KernelValue, Lowering, Reference, append, shape};
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, Target};

// TODO(eaplatanios): Review this module.

/// A native tensor-memory allocation, kept separate from ordinary memrefs and their address calculations.
#[derive(Clone)]
pub(super) struct Tmem<'c, 't> {
    /// Canonical allocation result used by lifetime and synchronization analysis.
    owner: ValueId,

    /// Native address-space-six pointer returned by tensor-memory allocation.
    address: KernelValue<'c, 't>,

    /// Number of allocated columns, each with space for 128 `F32` elements.
    columns: usize,

    /// Sign bits of the scales whose magnitudes reside in tensor memory.
    scale_signs: Option<Buffer<'c, 't>>,
}

/// One pending multiplication or scale copy and its shared completion barrier.
#[derive(Clone)]
pub(super) struct TmemToken<'c, 't> {
    /// Canonical completion-token result.
    owner: ValueId,

    /// Shared mbarrier initialized for one completion arrival.
    barrier: KernelValue<'c, 't>,

    /// Whether the issuing thread has attached the operation to this barrier.
    committed: bool,
}

/// Checks the architecture and full participating CTA required by the initial pinned NVVM instruction set.
pub(super) fn admit(target: &Target) -> Result<(), Error> {
    if !matches!(target.compute_capability(), (10, 0) | (10, 1) | (11, 0)) {
        return Err(unsupported("tcgen05 requires compute capability 10.0, 10.1, or 11.0 in the pinned compiler"));
    }
    if target.threads_per_block() != 128 {
        return Err(unsupported("tcgen05 requires exactly 128 threads per block"));
    }
    Ok(())
}

/// Returns the exact two K-fastest shared transports for already type-checked MMA operands.
pub(super) fn requirements(inputs: &[ArrayType]) -> Result<[ArrayType; 2], Error> {
    if inputs.len() != 2 {
        return Err(unsupported("tcgen05 requires two multiplicand arrays"));
    }
    let left = shape(&inputs[0])?;
    let right = shape(&inputs[1])?;
    if left.len() != 2 || right.len() != 2 || !matches!(left[0], 128 | 256) || left[1] >= 16_384 {
        return Err(unsupported("tcgen05 shared-memory stride exceeds the descriptor encoding"));
    }
    Ok([
        ArrayType::new_static(inputs[0].data_type(), [128 * left[1]]),
        ArrayType::new_static(inputs[1].data_type(), [right[0] * right[1] / (left[0] / 128)]),
    ])
}

/// Returns the native column quota for the replicated scale layout, rounded to a legal tensor-memory allocation.
pub(super) fn scale_columns(rows: usize, blocks: usize) -> Result<usize, Error> {
    if !(32..=256).contains(&rows) || !rows.is_multiple_of(32) || blocks == 0 || blocks > 128 {
        return Err(unsupported("scale storage requires rows divisible by 32 in [32, 256] and blocks in [1, 128]"));
    }
    Ok((rows.div_ceil(128) * blocks.div_ceil(4) * 4).max(32).next_power_of_two())
}

/// Returns the flat byte transport for four-scale groups in native `32x128b.warpx4` copy order. A partitioned
/// scale allocation only needs one 128-row tile per group in each CTA's shared memory.
pub(super) fn scale_requirements(source: &ArrayType, partition_rows: bool) -> Result<ArrayType, Error> {
    let dimensions = shape(source)?;
    if !matches!(source.data_type(), DataType::F8E8M0FNU | DataType::F8E4M3FN) || dimensions.len() != 2 {
        return Err(unsupported("scale transport requires a rank-2 `F8E8M0FNU` or `F8E4M3FN` array"));
    }
    scale_columns(dimensions[0], dimensions[1])?;
    let row_tiles = if partition_rows { 1 } else { dimensions[0].div_ceil(128) };
    Ok(ArrayType::new_static(DataType::U8, [row_tiles * dimensions[1].div_ceil(4) * 512]))
}

/// Constructs an exact compiler-owned admission or protocol error.
fn unsupported(reason: &str) -> Error {
    Error::Unsupported { operation: "mosaic_gpu.tmem", reason: reason.to_owned() }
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
            self.tmem_event(thread, SynchronizationEvent::AllocateTensorMemory { value: owner })?;
        }
        let pointer = self.tmem_shared_pointer(block, address_slot)?;
        self.with_participants(block, true, false, |lowering, body| {
            let columns = lowering.tmem_integer(body, 32, columns as u64)?;
            body.append_operation(nvvm::tcgen05_alloc(
                &[pointer, columns],
                &[],
                &[("group", lowering.context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)?;
        let zero = self.index(block, 0)?;
        let address = append(
            block,
            memref::load(address_slot, &[zero], self.context.signless_integer_type(32), false, None, self.location)?,
        )?;
        let address = append(block, llvm::inttoptr(address, self.context.llvm_pointer_type(6)?, self.location)?)?;
        Ok(Tmem { owner, address, columns, scale_signs })
    }

    /// Packs immutable operands, initializes the completion barrier, and issues native asynchronous matrix products.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_mma(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        operands: &[Reference<'c, 't>; 2],
        destination: &Tmem<'c, 't>,
        owner: ValueId,
        barrier_slot: KernelValue<'c, 't>,
        transport: &[KernelValue<'c, 't>; 2],
        accumulate: bool,
        scales: Option<&[Tmem<'c, 't>; 2]>,
    ) -> Result<TmemToken<'c, 't>, Error> {
        let inputs = [&operands[0].buffer, &operands[1].buffer];
        let packed = inputs[0].r#type.data_type() == DataType::U8;
        if packed && scales.is_none_or(|scales| scales.iter().any(|scale| scale.scale_signs.is_none())) {
            return Err(unsupported("nvfp4 multiplication requires allocation-owned signed scale storage"));
        }
        let element_bytes = if scales.is_some() { 1 } else { 2 };
        let contraction = operands[0].shape[1];
        let columns = destination.columns;
        let collective = self.cluster_rank.is_some();
        for (operand, source) in inputs.iter().enumerate() {
            let contraction_minor = operand == 0 || packed;
            let local_major = if operand == 0 { 128 } else { columns / if collective { 2 } else { 1 } };
            let window = &operands[operand];
            let local_columns = if contraction_minor { contraction } else { local_major };

            // The swizzle preserves each 16-byte sector. Move a full sector of the left matrix and transpose
            // four adjacent right elements per thread. Block-scaled formats retain their own packing.
            let lanes = if scales.is_some() {
                1
            } else if operand == 0 {
                8
            } else {
                4
            };
            self.distributed(block, local_major * contraction / lanes, |lowering, body, index| {
                let index = if lanes == 1 {
                    index
                } else {
                    let stride = lowering.index(body, lanes)?;
                    append(body, arith::muli(index, stride, lowering.location)?)?
                };
                let width = lowering.index(body, local_columns)?;
                let row = append(body, arith::divui(index, width, lowering.location)?)?;
                let column = append(body, arith::remui(index, width, lowering.location)?)?;
                let (major, reduction) = if contraction_minor { (row, column) } else { (column, row) };
                let swizzled = lowering.mma_swizzled_index(body, major, reduction, contraction, element_bytes)?;
                let (source_row, source_column) = if let Some(rank) = lowering.cluster_rank {
                    let extent = lowering.index(body, local_major)?;
                    let offset = append(body, arith::muli(rank, extent, lowering.location)?)?;
                    if contraction_minor {
                        (append(body, arith::addi(row, offset, lowering.location)?)?, column)
                    } else {
                        (row, append(body, arith::addi(column, offset, lowering.location)?)?)
                    }
                } else {
                    (row, column)
                };
                let width = lowering.index(body, window.strides[0])?;
                let source_index = append(body, arith::muli(source_row, width, lowering.location)?)?;
                let source_index = append(body, arith::addi(source_index, source_column, lowering.location)?)?;
                let source_index = append(body, arith::addi(window.offset, source_index, lowering.location)?)?;
                if lanes > 1 {
                    let element = element_type(lowering.context, source.r#type.data_type())?;
                    let vector = lowering.context.vector_type(
                        element,
                        &[VectorTypeDimension::Fixed(lanes)],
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
                                alignment: None,
                            },
                            lowering.location,
                        )?,
                    )?;
                    if !contraction_minor {
                        for lane in 0..lanes {
                            let offset = lowering.tmem_integer(body, 32, lane as u64)?;
                            let value =
                                append(body, llvm::extract_element(values, offset, element, lowering.location)?)?;
                            let offset = lowering.index(body, lane)?;
                            let major = append(body, arith::addi(major, offset, lowering.location)?)?;
                            let index =
                                lowering.mma_swizzled_index(body, major, reduction, contraction, element_bytes)?;
                            body.append_operation(memref::store(
                                value,
                                transport[operand],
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
                            base: transport[operand],
                            indices: vec![swizzled],
                            non_temporal: None,
                            alignment: None,
                        },
                        lowering.location,
                    )?)?;
                    return Ok(());
                }
                let value = lowering.load(body, source, source_index)?;
                let value = if packed {
                    let signs = scales.unwrap()[operand].scale_signs.as_ref().unwrap();
                    let block_bytes = lowering.index(body, 8)?;
                    let scale_column = append(body, arith::divui(source_column, block_bytes, lowering.location)?)?;
                    let scale_columns = lowering.index(body, contraction / 8)?;
                    let scale_index = append(body, arith::muli(source_row, scale_columns, lowering.location)?)?;
                    let scale_index = append(body, arith::addi(scale_index, scale_column, lowering.location)?)?;
                    let sign = lowering.load(body, signs, scale_index)?;
                    let shift = lowering.tmem_integer(body, 8, 4)?;
                    let low_sign = append(body, arith::shrui(sign, shift, lowering.location)?)?;
                    let both_signs = append(body, arith::ori(sign, low_sign, lowering.location)?)?;
                    append(body, arith::xori(value, both_signs, lowering.location)?)?
                } else {
                    value
                };
                body.append_operation(memref::store(
                    value,
                    transport[operand],
                    &[swizzled],
                    false,
                    None,
                    lowering.location,
                )?)?;
                Ok(())
            })?;
        }
        let barrier = self.tmem_shared_pointer(block, barrier_slot)?;
        self.with_participants(block, false, false, |lowering, body| {
            let one = lowering.tmem_integer(body, 32, 1)?;
            body.append_operation(nvvm::mbarrier_init(&[barrier, one], &[], &[], false, lowering.location)?)?;
            body.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        block.append_operation(nvvm::fence_proxy(
            &[],
            &[],
            &[
                ("kind", self.context.nvvm_proxy_kind_attribute(nvvm::ProxyKind::AsyncShared)?.as_ref()),
                ("space", self.context.nvvm_shared_space_attribute(nvvm::SharedSpace::Cta)?.as_ref()),
            ],
            false,
            self.location,
        )?)?;
        self.barrier(block)?;
        block.append_operation(nvvm::tcgen05_fence(
            &[],
            &[],
            &[("kind", self.context.nvvm_tcgen05_fence_kind_attribute(nvvm::Tcgen05FenceKind::After)?.as_ref())],
            false,
            self.location,
        )?)?;
        let descriptors = [
            self.tmem_descriptor(block, transport[0], contraction * element_bytes)?,
            self.tmem_descriptor(block, transport[1], contraction * element_bytes)?,
        ];
        let format = u64::from(inputs[0].r#type.data_type() == DataType::BF16);
        let descriptor = if scales.is_some() {
            (if packed { (1 << 7) | (1 << 10) } else { 1 << 23 })
                | ((columns as u64 / 8) << 17)
                | (if collective { 2 } else { 1 } << 27)
        } else {
            (1 << 4)
                | (format << 7)
                | (format << 10)
                | ((columns as u64 / 8) << 17)
                | (if collective { 16 } else { 8 } << 24)
        };
        self.with_participants(block, false, true, |lowering, body| {
            for group in 0..contraction / (32 / element_bytes) {
                let descriptor = lowering.tmem_integer(
                    body,
                    32,
                    descriptor
                        | if scales.is_some() && !packed {
                            ((group as u64 % 4) << 4) | ((group as u64 % 4) << 29)
                        } else {
                            0
                        },
                )?;
                let offset = lowering.tmem_integer(body, 64, (group * 16) as u64)?;
                let left = append(body, arith::addi(descriptors[0], offset, lowering.location)?)?;
                let right = append(body, arith::addi(descriptors[1], offset, lowering.location)?)?;
                let enabled = lowering.tmem_integer(body, 1, u64::from(accumulate || group != 0))?;

                // The pinned Mosaic deserializer cannot reconstruct the NVVM MMA enum attributes. Use the
                // corresponding LLVM intrinsics with explicit CTA count and discard both operand collectors.
                let mut arguments = vec![destination.address, left, right, descriptor, enabled];
                let intrinsic = if let Some(scales) = scales {
                    let scale_group = if packed { group } else { group / 4 };
                    let left_scale = lowering.tmem_offset(
                        body,
                        scales[0].address,
                        scale_group * 4 * if collective { 2 } else { 1 },
                    )?;
                    let right_scale =
                        lowering.tmem_offset(body, scales[1].address, scale_group * 4 * columns.div_ceil(128))?;
                    arguments.extend([left_scale, right_scale]);
                    if packed {
                        "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16"
                    } else {
                        "llvm.nvvm.tcgen05.mma.shared.mxf8f6f4.block_scale.block32"
                    }
                } else {
                    // The F16 instruction kind also handles BF16, selected by the instruction descriptor.
                    arguments.push(lowering.tmem_integer(body, 32, 0)?);
                    "llvm.nvvm.tcgen05.mma.shared"
                };
                arguments.push(lowering.tmem_integer(body, 32, if collective { 2 } else { 1 })?);
                let discard = lowering.tmem_integer(body, 32, 0)?;
                arguments.extend([discard, discard]);
                body.append_operation(llvm::call_intrinsic(
                    &arguments,
                    &[],
                    None,
                    lowering.context.string_attribute(intrinsic).as_ref(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    lowering.location,
                )?)?;
            }
            Ok(())
        })?;
        if collective {
            let left = [0, 1].map(|rank| {
                (
                    inputs[0].owner,
                    ArrayReferenceTransform::Slice {
                        axes: vec![ArraySliceAxis::new(rank * 128, 128, 1), ArraySliceAxis::new(0, contraction, 1)],
                    },
                )
            });
            let right = [0, 1].map(|rank| {
                (
                    inputs[1].owner,
                    ArrayReferenceTransform::Slice {
                        axes: vec![
                            ArraySliceAxis::new(
                                if packed { rank * columns / 2 } else { 0 },
                                if packed { columns / 2 } else { contraction },
                                1,
                            ),
                            ArraySliceAxis::new(
                                if packed { 0 } else { rank * columns / 2 },
                                if packed { contraction } else { columns / 2 },
                                1,
                            ),
                        ],
                    },
                )
            });
            self.record_synchronization(
                Some(0),
                0,
                SynchronizationEvent::IssueTensorMemoryCluster {
                    token: owner,
                    destination: destination.owner,
                    left,
                    right,
                    accumulate,
                    scales: scales.map(|scales| scales.iter().map(|scale| scale.owner).collect()).unwrap_or_default(),
                },
            )?;
        } else {
            self.tmem_event(
                0,
                SynchronizationEvent::IssueTensorMemory {
                    token: owner,
                    destination: destination.owner,
                    left: (
                        inputs[0].owner,
                        ArrayReferenceTransform::Slice {
                            axes: shape(&inputs[0].r#type)?
                                .into_iter()
                                .map(|size| ArraySliceAxis::new(0, size, 1))
                                .collect(),
                        },
                    ),
                    right: (
                        inputs[1].owner,
                        ArrayReferenceTransform::Slice {
                            axes: shape(&inputs[1].r#type)?
                                .into_iter()
                                .map(|size| ArraySliceAxis::new(0, size, 1))
                                .collect(),
                        },
                    ),
                    accumulate,
                    scales: scales.map(|scales| scales.iter().map(|scale| scale.owner).collect()).unwrap_or_default(),
                },
            )?;
        }
        Ok(TmemToken { owner, barrier, committed: false })
    }

    /// Packs logical scale rows into four-scale groups, pads absent lanes, and copies them with
    /// `tcgen05.cp.32x128b.warpx4`. Completion remains pending until explicit commit and wait.
    pub(super) fn tmem_scale_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Buffer<'c, 't>,
        destination: &Tmem<'c, 't>,
        owner: ValueId,
        barrier_slot: KernelValue<'c, 't>,
        partition_rows: bool,
    ) -> Result<TmemToken<'c, 't>, Error> {
        let transport = self.instruction_scratch[&self.current_instruction.unwrap()][0];
        let dimensions = shape(&source.r#type)?;
        let rows = dimensions[0];
        let blocks = dimensions[1];
        let row_tiles = rows.div_ceil(128);
        let block_tiles = blocks.div_ceil(4);
        let local_row_tiles = if partition_rows { 1 } else { row_tiles };

        // Both CTAs read the same tensor memory address in their own allocation. Select the left operand's 128
        // rows while packing each CTA's shared source. Right scales stay replicated even for 256 output columns.
        self.distributed(block, local_row_tiles * block_tiles * 512, |lowering, body, index| {
            let tile_bytes = lowering.index(body, 512)?;
            let sixteen = lowering.index(body, 16)?;
            let four = lowering.index(body, 4)?;
            let thirty_two = lowering.index(body, 32)?;
            let tile_rows = lowering.index(body, 128)?;
            let block_tiles = lowering.index(body, block_tiles)?;
            let tile = append(body, arith::divui(index, tile_bytes, lowering.location)?)?;
            let within = append(body, arith::remui(index, tile_bytes, lowering.location)?)?;
            let lane = append(body, arith::divui(within, sixteen, lowering.location)?)?;
            let packed_column = append(body, arith::remui(within, sixteen, lowering.location)?)?;
            let quarter = append(body, arith::divui(packed_column, four, lowering.location)?)?;
            let block_lane = append(body, arith::remui(packed_column, four, lowering.location)?)?;
            let row_tile = if partition_rows {
                lowering.cluster_rank.unwrap()
            } else {
                append(body, arith::divui(tile, block_tiles, lowering.location)?)?
            };
            let block_tile = append(body, arith::remui(tile, block_tiles, lowering.location)?)?;
            let row_base = append(body, arith::muli(row_tile, tile_rows, lowering.location)?)?;
            let quarter_base = append(body, arith::muli(quarter, thirty_two, lowering.location)?)?;
            let row = append(body, arith::addi(row_base, quarter_base, lowering.location)?)?;
            let row = append(body, arith::addi(row, lane, lowering.location)?)?;
            let column_base = append(body, arith::muli(block_tile, four, lowering.location)?)?;
            let column = append(body, arith::addi(column_base, block_lane, lowering.location)?)?;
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
            let integer = lowering.context.signless_integer_type(8);
            let mut present = lowering.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let row_start = append(&mut present, arith::muli(row, column_bound, lowering.location)?)?;
            let source_index = append(&mut present, arith::addi(row_start, column, lowering.location)?)?;
            let value = lowering.load(&mut present, source, source_index)?;
            let value = if let Some(signs) = &destination.scale_signs {
                let sign_mask = lowering.tmem_integer(&mut present, 8, 0x80)?;
                let sign = append(&mut present, arith::andi(value, sign_mask, lowering.location)?)?;
                lowering.store(&mut present, signs, source_index, sign)?;
                let magnitude_mask = lowering.tmem_integer(&mut present, 8, 0x7f)?;
                append(&mut present, arith::andi(value, magnitude_mask, lowering.location)?)?
            } else {
                value
            };
            present.append_operation(scf::r#yield(&[value], lowering.location)?)?;
            let mut absent = lowering.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let zero = lowering.tmem_integer(&mut absent, 8, 0)?;
            absent.append_operation(scf::r#yield(&[zero], lowering.location)?)?;
            let value = append(
                body,
                scf::r#if(
                    valid,
                    &[integer.as_ref()],
                    present.try_into()?,
                    Some(absent.try_into()?),
                    lowering.location,
                )?,
            )?;
            body.append_operation(memref::store(value, transport, &[index], false, None, lowering.location)?)?;
            Ok(())
        })?;

        let barrier = self.tmem_shared_pointer(block, barrier_slot)?;
        self.with_participants(block, false, false, |lowering, body| {
            let one = lowering.tmem_integer(body, 32, 1)?;
            body.append_operation(nvvm::mbarrier_init(&[barrier, one], &[], &[], false, lowering.location)?)?;
            body.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        block.append_operation(nvvm::fence_proxy(
            &[],
            &[],
            &[
                ("kind", self.context.nvvm_proxy_kind_attribute(nvvm::ProxyKind::AsyncShared)?.as_ref()),
                ("space", self.context.nvvm_shared_space_attribute(nvvm::SharedSpace::Cta)?.as_ref()),
            ],
            false,
            self.location,
        )?)?;
        self.barrier(block)?;
        let address = self.mma_descriptor_address(block, transport)?;
        let fields = self.tmem_integer(block, 64, (1 << 46) | (8 << 32))?;
        let descriptor = append(block, arith::ori(address, fields, self.location)?)?;
        self.with_participants(block, false, true, |lowering, body| {
            // Keep the allocation's full group stride used by the MMA descriptors. A partitioned copy populates
            // the first four columns of each group in both CTAs from their respective shared tiles.
            for row_tile in 0..local_row_tiles {
                for block_tile in 0..block_tiles {
                    let offset =
                        lowering.tmem_integer(body, 64, ((row_tile * block_tiles + block_tile) * 32) as u64)?;
                    let source = append(body, arith::addi(descriptor, offset, lowering.location)?)?;
                    let destination =
                        lowering.tmem_offset(body, destination.address, 4 * row_tiles * block_tile + 4 * row_tile)?;
                    body.append_operation(nvvm::tcgen05_cp(
                        &[destination, source],
                        &[],
                        &[
                            ("group", lowering.context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref()),
                            (
                                "shape",
                                lowering
                                    .context
                                    .nvvm_tcgen05_cp_shape_attribute(nvvm::Tcgen05CpShape::Shape32x128b)?
                                    .as_ref(),
                            ),
                            (
                                "multicast",
                                lowering
                                    .context
                                    .nvvm_tcgen05_cp_multicast_attribute(nvvm::Tcgen05CpMulticast::Warpx4)?
                                    .as_ref(),
                            ),
                        ],
                        false,
                        lowering.location,
                    )?)?;
                }
            }
            Ok(())
        })?;

        // Reserve the logical scale array in each reading CTA. The physical transport can be smaller.
        let source = (
            source.owner,
            ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(0, rows, 1), ArraySliceAxis::new(0, blocks, 1)],
            },
        );
        let destination = destination.owner;
        if self.cluster_rank.is_some() {
            let event = SynchronizationEvent::CopyTensorMemoryCluster { token: owner, source, destination };
            self.record_synchronization(Some(0), 0, event)?;
        } else {
            self.tmem_event(0, SynchronizationEvent::CopyTensorMemory { token: owner, source, destination })?;
        }
        Ok(TmemToken { owner, barrier, committed: false })
    }

    /// Attaches the issuing thread's pending operation to the token's completion barrier exactly once.
    pub(super) fn tmem_commit(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: &mut TmemToken<'c, 't>,
    ) -> Result<(), Error> {
        if token.committed {
            return Err(unsupported("tensor-memory completion token has already been committed"));
        }
        self.with_participants(block, false, true, |lowering, body| {
            let mut operands = vec![token.barrier];
            if lowering.cluster_rank.is_some() {
                operands.push(lowering.tmem_integer(body, 16, 3)?);
            }
            body.append_operation(nvvm::tcgen05_commit(
                &operands,
                &[],
                &[("group", lowering.context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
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
            self.tmem_event(0, SynchronizationEvent::CommitTensorMemory { token: token.owner })?;
        }
        token.committed = true;
        Ok(())
    }

    /// Waits for the committed operation before retiring its native barrier and publishing writes to the CTA.
    pub(super) fn tmem_wait(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: TmemToken<'c, 't>,
    ) -> Result<(), Error> {
        if !token.committed {
            return Err(unsupported("tensor-memory completion token must be committed before waiting"));
        }
        self.tmem_event(0, SynchronizationEvent::WaitTensorMemory { token: token.owner })?;
        self.with_participants(block, false, false, |lowering, body| {
            let phase = lowering.tmem_integer(body, 32, 0)?;
            let ticks = lowering.tmem_integer(body, 32, 10_000_000)?;
            body.append_operation(nvvm::mbarrier_try_wait_parity(
                &[token.barrier, phase, ticks],
                &[],
                &[],
                false,
                lowering.location,
            )?)?;
            body.append_operation(nvvm::tcgen05_fence(
                &[],
                &[],
                &[(
                    "kind",
                    lowering.context.nvvm_tcgen05_fence_kind_attribute(nvvm::Tcgen05FenceKind::Before)?.as_ref(),
                )],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)?;
        block.append_operation(nvvm::tcgen05_fence(
            &[],
            &[],
            &[("kind", self.context.nvvm_tcgen05_fence_kind_attribute(nvvm::Tcgen05FenceKind::After)?.as_ref())],
            false,
            self.location,
        )?)?;
        self.with_participants(block, false, false, |lowering, body| {
            body.append_operation(nvvm::mbarrier_inval(&[token.barrier], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Loads one tensor-memory row per CTA thread, with explicit per-thread completion before register use.
    pub(super) fn tmem_load(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        output: &Reference<'c, 't>,
    ) -> Result<(), Error> {
        for rank in 0..if self.cluster_rank.is_some() { 2 } else { 1 } {
            for thread in 0..128 {
                self.record_synchronization(
                    Some(rank),
                    thread,
                    SynchronizationEvent::LoadTensorMemory {
                        value: source.owner,
                        transform: ArrayReferenceTransform::Slice {
                            axes: vec![
                                ArraySliceAxis::new(rank * 128 + thread as usize, 1, 1),
                                ArraySliceAxis::new(0, source.columns, 1),
                            ],
                        },
                    },
                )?;
            }
        }
        let integer = self.context.signless_integer_type(32);

        // Every admitted tile has a multiple of 32 columns. Group the loads to amortize the per-thread wait.
        const WIDTH: usize = 16;
        let dimensions = [VectorTypeDimension::Fixed(WIDTH)];
        let vector = self.context.vector_type(integer, &dimensions, self.location)?;
        let floats = self.context.vector_type(self.context.float32_type(), &dimensions, self.location)?;
        let width = self.index(block, output.strides[0])?;
        let row = if let Some(rank) = self.cluster_rank {
            let rows = self.index(block, 128)?;
            let offset = append(block, arith::muli(rank, rows, self.location)?)?;
            append(block, arith::addi(self.thread, offset, self.location)?)?
        } else {
            self.thread
        };
        let row_start = append(block, arith::muli(row, width, self.location)?)?;
        let row_start = append(block, arith::addi(output.offset, row_start, self.location)?)?;
        let warp_size = self.index(block, 32)?;
        let warp = append(block, arith::divui(self.thread, warp_size, self.location)?)?;
        let warp = append(block, arith::index_castui(warp, integer, self.location)?)?;
        let row_stride = self.tmem_integer(block, 32, 32 << 16)?;
        let warp_offset = append(block, arith::muli(warp, row_stride, self.location)?)?;
        let base = append(block, llvm::ptrtoint(source.address, integer, self.location)?)?;
        let base = append(block, arith::addi(base, warp_offset, self.location)?)?;
        for column in (0..source.columns).step_by(WIDTH) {
            let column_offset = self.tmem_integer(block, 32, column as u64)?;
            let address = append(block, arith::addi(base, column_offset, self.location)?)?;
            let address = append(block, llvm::inttoptr(address, self.context.llvm_pointer_type(6)?, self.location)?)?;
            let values = append(
                block,
                nvvm::tcgen05_ld(
                    &[address],
                    &[vector.as_ref()],
                    &[(
                        "shape",
                        self.context.nvvm_tcgen05_ld_st_shape_attribute(nvvm::Tcgen05LdStShape::Shape32x32b)?.as_ref(),
                    )],
                    false,
                    self.location,
                )?,
            )?;
            block.append_operation(nvvm::tcgen05_wait(
                &[],
                &[],
                &[("kind", self.context.nvvm_tcgen05_wait_kind_attribute(nvvm::Tcgen05WaitKind::Load)?.as_ref())],
                false,
                self.location,
            )?)?;

            // Each lane owns a full row and every row contains a whole number of vectors.
            let values = append(block, arith::bitcast(values, floats, self.location)?)?;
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
        if self.cluster_rank.is_some() {
            self.cluster_gather_rows(block, &output.buffer, 128)
        } else {
            self.barrier(block)
        }
    }

    /// Releases the allocation collectively after every thread has completed its tensor-memory loads.
    pub(super) fn tmem_release(&mut self, block: &mut DetachedBlock<'c, 't>, value: Tmem<'c, 't>) -> Result<(), Error> {
        self.barrier(block)?;
        for thread in 0..32 {
            self.tmem_event(thread, SynchronizationEvent::ReleaseTensorMemory { value: value.owner })?;
        }
        self.with_participants(block, true, false, |lowering, body| {
            let columns = lowering.tmem_integer(body, 32, value.columns as u64)?;
            body.append_operation(nvvm::tcgen05_dealloc(
                &[value.address, columns],
                &[],
                &[("group", lowering.context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Relinquishes the CTA's allocation permit after its final logical grid iteration and all releases.
    pub(super) fn tmem_relinquish(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.with_participants(block, true, false, |lowering, body| {
            body.append_operation(nvvm::tcgen05_relinquish_alloc_permit(
                &[],
                &[],
                &[("group", lowering.context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Selects the single native CTA group used by every tensor-memory instruction in this launch.
    fn tmem_group(&self) -> nvvm::CtaGroupKind {
        if self.cluster_rank.is_some() { nvvm::CtaGroupKind::Cta2 } else { nvvm::CtaGroupKind::Cta1 }
    }

    /// Records the actual participants and canonical ownership of a tensor-memory instruction.
    fn tmem_event(&mut self, thread: u32, event: SynchronizationEvent) -> Result<(), Error> {
        self.record_synchronization(None, thread, event)
    }

    /// Encodes aligned shared operands in K-fastest atoms with the required fixed descriptor bit and 32-byte swizzle.
    fn tmem_descriptor(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
        row_bytes: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = self.mma_descriptor_address(block, value)?;
        let fields = self.tmem_integer(block, 64, ((row_bytes as u64 / 2) << 32) | (1 << 46) | (6 << 61))?;
        append(block, arith::ori(address, fields, self.location)?)
    }

    /// Adds a native tensor-memory column offset without applying ordinary pointer element arithmetic.
    fn tmem_offset(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer = self.context.signless_integer_type(32);
        let address = append(block, llvm::ptrtoint(address, integer, self.location)?)?;
        let columns = self.tmem_integer(block, 32, columns as u64)?;
        let address = append(block, arith::addi(address, columns, self.location)?)?;
        append(block, llvm::inttoptr(address, self.context.llvm_pointer_type(6)?, self.location)?)
    }

    /// Converts a shared memref into the explicit pointer type required by allocation and barrier instructions.
    fn tmem_shared_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = append(block, memref::extract_aligned_pointer_as_index(value, self.location)?)?;
        let address =
            append(block, arith::index_castui(address, self.context.signless_integer_type(64), self.location)?)?;
        append(block, llvm::inttoptr(address, self.context.llvm_pointer_type(3)?, self.location)?)
    }

    /// Constructs exact instruction descriptor and control operands at their native integer widths.
    fn tmem_integer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        width: usize,
        value: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        append(
            block,
            arith::constant(
                self.context.integer_attribute(self.context.signless_integer_type(width), value as i64),
                self.location,
            )?,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;
    #[cfg(feature = "xla")]
    use ryft_core::TracingContext;
    use ryft_core::{
        AddOperation, Array, ArrayElement, ArrayIrType, ArrayIrValue, ArrayOperation, Context as CoreContext,
        MulOperation, ProgramError, ProjectedValue, ReferenceRead, ReferenceWrite, StagingContext,
        Tracer as CoreTracer, Transpose, ValueProjection, bf16, f16,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration, KernelDefinition, KernelOperation,
        KernelParameter, KernelParameterAccess, KernelSchedule, KernelSetting,
    };
    #[cfg(feature = "xla")]
    use ryft_kernels::{KernelCallContext, KernelExtension};
    use ryft_macros::kernel;
    use ryft_mlir::{BlockArgumentRef, Context, Operation, Value, WalkOrder, WalkResult};
    #[cfg(feature = "xla")]
    use ryft_xla::{Constant, Operation as XlaOperation, Tracer};

    use crate::kernels::gpu::authoring::{tmem_matmul, tmem_matmul_sum, with_tmem_accumulator};
    use crate::kernels::gpu::lowering::tests::producer;
    use crate::kernels::gpu::lowering::{module, validate};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::tmem::TmemOperation;
    use crate::kernels::gpu::{Compiler, Options};

    use super::*;

    /// Selects the element type at definition time while keeping the native F32 accumulation contract.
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

    /// Reuse the first operand pair after a different product to exercise consecutive prefetches.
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

    #[test]
    fn test_admit() {
        for (major, minor) in [(10, 0), (10, 1), (11, 0)] {
            admit(&Target::new(major, minor).unwrap().with_threads_per_block(128).unwrap()).unwrap();
        }
        for (major, minor) in [(9, 0), (10, 3), (12, 0), (12, 1)] {
            assert!(matches!(admit(&Target::new(major, minor).unwrap().with_threads_per_block(128).unwrap()),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "tcgen05 requires compute capability 10.0, 10.1, or 11.0 in the pinned compiler"));
        }
        assert!(matches!(admit(&Target::new(10, 0).unwrap()),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
            if reason == "tcgen05 requires exactly 128 threads per block"));
    }

    #[test]
    fn test_requirements() {
        let inputs = [ArrayType::new_static(DataType::F16, [128, 16]), ArrayType::new_static(DataType::F16, [16, 32])];
        assert_eq!(
            requirements(&inputs).unwrap(),
            [ArrayType::new_static(DataType::F16, [2048]), ArrayType::new_static(DataType::F16, [512])]
        );
        let collective =
            [ArrayType::new_static(DataType::F16, [256, 16]), ArrayType::new_static(DataType::F16, [16, 32])];
        assert_eq!(
            requirements(&collective).unwrap(),
            [ArrayType::new_static(DataType::F16, [2048]), ArrayType::new_static(DataType::F16, [256])]
        );
        assert!(matches!(requirements(&inputs[..1]),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason }) if reason == "tcgen05 requires two multiplicand arrays"));
    }

    #[test]
    fn test_scale_columns() {
        assert_eq!(scale_columns(128, 1).unwrap(), 32);
        assert_eq!(scale_columns(256, 17).unwrap(), 64);
        assert_eq!(scale_columns(256, 128).unwrap(), 256);
        assert!(matches!(scale_columns(31, 4), Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
            if reason == "scale storage requires rows divisible by 32 in [32, 256] and blocks in [1, 128]"));
    }

    #[test]
    fn test_scale_requirements() {
        assert_eq!(
            scale_requirements(&ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]), false).unwrap(),
            ArrayType::new_static(DataType::U8, [512])
        );

        // Even identically shaped scales need different transports for the two operands of a collective product.
        let scales = ArrayType::new_static(DataType::F8E8M0FNU, [256, 5]);
        assert_eq!(scale_requirements(&scales, true).unwrap(), ArrayType::new_static(DataType::U8, [1024]));
        assert_eq!(scale_requirements(&scales, false).unwrap(), ArrayType::new_static(DataType::U8, [2048]));
    }

    #[test]
    fn test_tmem_native_lifetime() {
        for (data_type, rows) in
            [(DataType::F16, 128), (DataType::BF16, 128), (DataType::F16, 256), (DataType::BF16, 256)]
        {
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(
                        ArrayType::new_static(data_type, [rows, 16]),
                        KernelParameterAccess::ReadOnly,
                    )
                    .unwrap(),
                    KernelParameter::whole_array(
                        ArrayType::new_static(data_type, [16, 32]),
                        KernelParameterAccess::ReadOnly,
                    )
                    .unwrap(),
                    KernelParameter::whole_array(
                        ArrayType::new_static(DataType::F32, [rows, 32]),
                        KernelParameterAccess::WriteOnly,
                    )
                    .unwrap(),
                ],
            )
            .unwrap();
            let explicit = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let left = references[0].read()?;
                let right = references[1].read()?;
                let destination = context
                    .bind(
                        KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Allocate {
                            rows: rows as u16,
                            columns: 32,
                        })),
                        vec![],
                        &[],
                    )?
                    .remove(0);
                let token = context
                    .bind(
                        KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Mma { accumulate: false })),
                        vec![],
                        &[left, right, destination.clone()],
                    )?
                    .remove(0);
                context.bind(
                    KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Commit)),
                    vec![],
                    std::slice::from_ref(&token),
                )?;
                context.bind(KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Wait)), vec![], &[token])?;
                let result = context
                    .bind(
                        KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Load)),
                        vec![],
                        std::slice::from_ref(&destination),
                    )?
                    .remove(0);
                context.bind(
                    KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Release)),
                    vec![],
                    &[destination],
                )?;
                references[2].write(&result)
            })
            .unwrap();
            let left = ArrayType::new_static(data_type, [rows, 16]);
            let right = ArrayType::new_static(data_type, [16, 32]);
            let definition = match data_type {
                DataType::F16 => product::definition::<f16>(&left, &right),
                DataType::BF16 => product::definition::<bf16>(&left, &right),
                _ => unreachable!(),
            }
            .unwrap();
            explicit.verify().unwrap();
            assert_eq!(definition.semantic_key().unwrap(), explicit.semantic_key().unwrap());
            assert_eq!(definition.body().to_string(), explicit.body().to_string());
            assert_eq!(definition.operation().output_types(), explicit.operation().output_types());
            assert_eq!(definition.effects(), explicit.effects());
            assert_eq!(definition.references(), explicit.references());
            let verified = definition.verify().unwrap();
            let context = Context::new();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();
            let module = Compiler
                .module(&context, &verified, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();
            assert_eq!(module.verify(), Ok(true));
            let mut operations = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                let name = operation.name().as_str().unwrap().to_owned();
                if name == "llvm.call_intrinsic" {
                    assert_eq!(
                        operation.attribute("intrin").unwrap().unwrap().to_string(),
                        "\"llvm.nvvm.tcgen05.mma.shared\""
                    );
                    assert_eq!(operation.operand_count(), 9);
                    assert_eq!(operation.result_count(), 0);
                    operations.push(name);
                } else if name.starts_with("nvvm.tcgen05") || name == "nvvm.mbarrier.try_wait.parity" {
                    operations.push(name);
                }
                WalkResult::Advance
            });
            assert_eq!(
                &operations[..5],
                &[
                    "nvvm.tcgen05.alloc",
                    "nvvm.tcgen05.fence",
                    "llvm.call_intrinsic",
                    "nvvm.tcgen05.commit",
                    "nvvm.mbarrier.try_wait.parity"
                ]
            );
            assert_eq!(operations.iter().filter(|name| name.as_str() == "nvvm.tcgen05.ld").count(), 2);
            assert_eq!(operations.iter().filter(|name| name.as_str() == "nvvm.tcgen05.wait").count(), 2);
            assert_eq!(
                &operations[operations.len() - 2..],
                &["nvvm.tcgen05.dealloc", "nvvm.tcgen05.relinquish_alloc_permit"]
            );
            module::tests::assert_deserializes(&module::serialize(&module).unwrap());
        }
    }

    #[test]
    fn test_tmem_native_accumulation() {
        for (major, minor, rows) in [(10, 0, 128), (10, 1, 256), (11, 0, 128)] {
            let left = ArrayType::new_static(DataType::BF16, [rows, 16]);
            let right = ArrayType::new_static(DataType::BF16, [16, 32]);
            let definition = sum_of_products::definition(&left, &left, &right).unwrap();
            let verified = definition.verify().unwrap();
            let context = Context::new();
            let target = Target::new(major, minor)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();

            // The two-block case stages two full-height left matrices. The shared storage for both operands,
            // result and transports needs more than the default 48 KiB budget.
            let target = if rows == 256 {
                assert!(matches!(
                    Compiler.module(&context, &verified, &target, &Options::default(), &KernelSchedule::default()),
                    Err(Error::SharedMemory { required: 50_224, maximum: 49_152 }),
                ));
                target.with_maximum_shared_memory_bytes(65_536).unwrap()
            } else {
                target
            };
            let module = Compiler
                .module(&context, &verified, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();
            assert_eq!(module.verify(), Ok(true));
            let mut operations = Vec::new();
            let mut products = Vec::new();
            let mut loads = 0;
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                let name = operation.name().as_str().unwrap().to_owned();
                match name.as_str() {
                    "llvm.call_intrinsic" => {
                        // Operand four selects whether this issue adds the prior accumulator contents.
                        let enabled = producer(operation.operand_value(4).unwrap())
                            .integer_attribute("value")
                            .unwrap()
                            .signless_value();
                        products.push((operation.operand_value(0).unwrap(), enabled != 0));
                        operations.push(name);
                    }
                    "nvvm.tcgen05.ld" => {
                        if loads == 0 {
                            operations.push(name);
                        }
                        loads += 1;
                    }
                    "nvvm.tcgen05.alloc"
                    | "nvvm.tcgen05.commit"
                    | "nvvm.mbarrier.try_wait.parity"
                    | "nvvm.tcgen05.dealloc"
                    | "nvvm.tcgen05.relinquish_alloc_permit" => operations.push(name),
                    _ => {}
                }
                WalkResult::Advance
            });
            assert_eq!(
                operations,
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
            assert_eq!(loads, 2);
            module::tests::assert_deserializes(&module::serialize(&module).unwrap());
        }
    }

    #[test]
    fn test_tmem_mapped_product() {
        // The last column of the result can be clipped independently of either operand.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = 2, column = 3))]
        fn mapped<const COLUMNS: usize>(
            #[input(data_type = F16, rank = 2, block = [128, 16], index = [row, 0])] left: &Array,
            #[input(data_type = F16, rank = 2, block = [16, 32], index = [0, column])] right: &Array,
            #[output(
                data_type = F32,
                shape = [256, COLUMNS],
                block = [128, 32],
                index = [row, column],
                boundary = masked,
            )]
            output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()));
        }

        let left = ArrayType::new_static(DataType::F16, [256, 16]);
        let right = ArrayType::new_static(DataType::F16, [16, 96]);
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let storage = |definition: KernelDefinition<GpuOperation>| {
            let kernel = definition.verify().unwrap();
            let plan = validate(&kernel, &target, &options, &schedule).unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_eq!(module.verify(), Ok(true));
            plan.shared_memory_bytes
        };
        let complete = storage(mapped::definition::<96>(&left, &right).unwrap());
        let clipped = storage(mapped::definition::<95>(&left, &right).unwrap());
        assert_eq!(clipped, complete + 128 * 32 * 4);
    }

    #[test]
    fn test_tmem_prefetch_and_storage_reuse() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = series::definition(&left, &right, &left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());

        // One pair of swizzled operands, two alternating input pairs and a single reinitialized barrier.
        let plan = validate(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.instruction_scratch.len(), 1);
        assert_eq!(plan.shared_memory_bytes, 15_872);
        let mut keys = Vec::new();
        for warps in 0..=3 {
            let schedule = match NonZeroUsize::new(warps) {
                None => schedule,
                Some(warps) => schedule.with_producer_warps(warps),
            };
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.effective_schedule(), schedule);
            let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
            assert!(!keys.contains(&key));
            keys.push(key);

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_eq!(module.verify(), Ok(true));
            let mut operations = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                match operation.name().as_str().unwrap() {
                    "llvm.call_intrinsic" => operations.push("issue"),
                    "nvvm.tcgen05.commit" => operations.push("commit"),
                    "nvgpu.device_async_copy" => operations.push("copy"),
                    "nvgpu.device_async_wait" => operations.push("drain"),
                    "nvvm.mbarrier.try_wait.parity" => operations.push("wait"),
                    "nvvm.tcgen05.dealloc" => operations.push("release"),
                    _ => {}
                }
                WalkResult::Advance
            });
            let mut expected = ["issue", "commit", "copy", "copy", "drain", "wait"].repeat(4);
            expected.extend(["issue", "commit", "wait", "release"]);
            assert_eq!(operations, expected);
            module::tests::assert_deserializes(&module::serialize(&module).unwrap());
        }
    }

    #[test]
    fn test_tmem_prefetch_multiple_uses() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let series = series::definition(&left, &right, &left, &right).unwrap();
        let definition = KernelDefinition::trace(series.operation().clone(), |(references, _)| {
            let read = |index: usize| -> Result<_, ProgramError> {
                Ok(ValueProjection::<ArrayType>::into_projected(references[index].read()?)?)
            };
            let result = with_tmem_accumulator(&read(0)?, &read(1)?, |accumulator| {
                let left = read(2)?;
                let right = read(3)?;
                accumulator.accumulate(&left, &right)?;
                accumulator.accumulate(&read(0)?, &read(1)?)?;
                accumulator.accumulate(&read(0)?, &read(1)?)?;
                accumulator.accumulate(&left, &right)
            })?;
            references[4].write(result.value())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let plan = validate(&verified, &target, &options, &schedule).unwrap();

        // The first pair remains live through the final product. Neither of the next two pairs can overwrite it.
        assert_eq!(plan.prefetches().len(), 6);
        assert!(plan.prefetches().iter().all(|id| !plan.matrix.slots.contains_key(id)));
        let context = Context::new();
        Compiler.module(&context, &verified, &target, &options, &schedule).unwrap();
    }

    #[test]
    fn test_tmem_prefetch_schedule() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = series::definition(&left, &right, &left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let key = Compiler.code_generation_key(&target, &options, &report).unwrap();

        // The two implicit copies drain at the next wait, even when TMA is enabled for explicit copies.
        let tma = options.clone().with_tma(true);
        let deeper = schedule.with_buffering_depth(NonZeroUsize::new(4).unwrap());
        let report = Compiler.report(&kernel, &target, &tma, &deeper);
        assert_eq!(report.settings()["tma"], KernelSetting::Ignored("TMA".into()));
        assert_eq!(report.effective_schedule(), schedule);
        assert_eq!(Compiler.code_generation_key(&target, &tma, &report).unwrap(), key);
        let invalid = schedule.with_producer_warps(NonZeroUsize::new(4).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &invalid);
        assert!(matches!(report.settings()["producer_warps"], KernelSetting::Rejected { .. }));
        assert!(Compiler.admit(&kernel, &target, &options, &invalid).is_err());

        let wider_left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let taller_right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let mixed = series::definition(&left, &right, &wider_left, &taller_right).unwrap();
        let mixed = mixed.verify().unwrap();
        let larger = target.clone().with_maximum_shared_memory_bytes(65_536).unwrap();
        let plan = validate(&mixed, &larger, &options, &schedule).unwrap();
        assert_eq!(plan.instruction_scratch.len(), 3);
        assert!(plan.shared_memory_bytes > target.maximum_shared_memory_bytes());
        assert!(Compiler.admit(&mixed, &target, &options, &schedule).is_err());

        // Eager snapshots have no work for a separate producer warp.
        let eager = sum_of_products::definition(&left, &left, &right).unwrap();
        let eager = eager.verify().unwrap();
        let report = Compiler.report(&eager, &target, &options, &invalid);
        assert_eq!(report.settings()["producer_warps"], KernelSetting::Ignored("4".into()));
        assert_eq!(report.effective_schedule(), KernelSchedule::new());
    }

    #[test]
    fn test_tmem_native_accumulation_admission() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = sum_of_products::definition(&left, &left, &right).unwrap();
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let lower = |target: &Target| {
            Compiler
                .module(&context, &verified, target, &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause)
        };
        let spark = Target::new(12, 1).unwrap().with_threads_per_block(128).unwrap();
        assert!(matches!(
            lower(&spark),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "tcgen05 requires compute capability 10.0, 10.1, or 11.0 in the pinned compiler",
        ));
        let target = Target::new(10, 0).unwrap();
        assert!(matches!(
            lower(&target),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "tcgen05 requires exactly 128 threads per block",
        ));
        let clustered = target.with_threads_per_block(128).unwrap().with_blocks_per_cluster(2).unwrap();
        assert!(matches!(
            lower(&clustered),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "tensor-memory accumulator rows must equal 128 times the blocks per cluster",
        ));
    }

    #[test]
    fn test_tmem_wait_before_publication() {
        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let product = product::definition::<bf16>(&left, &right).unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        for wait in [false, true] {
            let definition = KernelDefinition::trace(product.operation().clone(), |(references, _)| {
                let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                let result = with_tmem_accumulator(&left, &right, |accumulator| {
                    if wait {
                        accumulator.wait()?;
                    }
                    accumulator.accumulate(&left, &right.matrix_transpose()?)
                })?;
                references[2].write(result.value())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            if wait {
                let context = Context::new();
                Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            } else {
                let result = validate(&kernel, &target, &options, &schedule);
                assert!(matches!(result, Err(Error::Instruction { location, source })
                    if location.instruction().index() == 5 && matches!(*source, Error::Unsupported { operation: "transpose", .. })));
            }
        }
    }

    #[test]
    fn test_tmem_native_lifetime_nested() {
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
                KernelOperation::Extension(GpuOperation::Tmem(operation)) => Some((id, *operation)),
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
            ]
        );
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let Err(Error::Instruction { location, source }) =
            Compiler.module(&context, &verified, &target, &Options::default(), &KernelSchedule::default())
        else {
            panic!("expected rejection of the nested tensor memory allocation");
        };
        assert_eq!(location.instruction(), operations[0].0);
        let allocation = &definition.body().region_ref(region).unwrap().instructions()[operations[0].0.index()];
        assert_eq!(location.provenance(), allocation.provenance());
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason }
                if reason == "tensor-memory operations must remain in the kernel entry region",
        ));
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_tmem_native_lifetime_xla() {
        let definition = product::definition::<bf16>(
            &ArrayType::new_static(DataType::BF16, [128, 16]),
            &ArrayType::new_static(DataType::BF16, [16, 32]),
        )
        .unwrap();
        let (outputs, program) = TracingContext::<Constant, XlaOperation>::trace(
            |inputs: Vec<Tracer>| inputs[0].context().call_kernel(&definition, &inputs),
            definition.operation().input_types(),
        )
        .unwrap();
        assert_eq!(outputs, definition.operation().output_types());
        let [call] = program.instructions() else { panic!("expected one kernel call") };
        let body = program.region_ref(call.regions()[0]).unwrap();
        assert_eq!(body.effects(), definition.body().effects());
        assert_eq!(body.instructions().len(), definition.body().instructions().len());
        for (staged, original) in body.instructions().iter().zip(definition.body().instructions()) {
            let KernelOperation::Extension(expected) = original.operation() else { continue };
            let XlaOperation::Kernel(operation) = staged.operation() else { panic!("expected a kernel operation") };
            let KernelOperation::Extension(extension) = operation.operation() else {
                panic!("expected a tensor memory operation");
            };
            assert_eq!(extension.memory_semantics().unwrap(), expected.memory_semantics().unwrap());
            assert_eq!(GpuOperation::try_from(extension.clone()).unwrap(), *expected);
            assert_eq!(staged.inputs(), original.inputs());
            assert_eq!(staged.outputs(), original.outputs());
        }
    }

    #[test]
    fn test_tmem_native_block_scaled_lifetime() {
        for (rows, packed, post_scale) in
            [(128, false, false), (256, false, false), (128, true, false), (256, true, false), (128, true, true)]
        {
            let contraction = if packed { 128 } else { 32 };
            let blocks = contraction / if packed { 16 } else { 32 };
            let scale_type = if packed { DataType::F8E4M3FN } else { DataType::F8E8M0FNU };
            let types = [
                ArrayType::new_static(
                    if packed { DataType::U8 } else { DataType::F8E4M3FN },
                    [rows, contraction / if packed { 2 } else { 1 }],
                ),
                if packed {
                    ArrayType::new_static(DataType::U8, [32, contraction / 2])
                } else {
                    ArrayType::new_static(DataType::F8E4M3FN, [contraction, 32])
                },
                ArrayType::new_static(scale_type, [rows, blocks]),
                ArrayType::new_static(scale_type, [32, blocks]),
                ArrayType::new_static(DataType::F32, [rows, 32]),
            ];
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                types
                    .into_iter()
                    .enumerate()
                    .map(|(index, r#type)| {
                        KernelParameter::whole_array(
                            r#type,
                            if index == 4 { KernelParameterAccess::WriteOnly } else { KernelParameterAccess::ReadOnly },
                        )
                        .unwrap()
                    })
                    .collect(),
            )
            .unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let left = references[0].read()?;
                let right = references[1].read()?;
                let mut scales = Vec::new();
                for (index, rows) in [(2, rows as u16), (3, 32)] {
                    let source = references[index].read()?;
                    let destination = context
                        .bind(
                            KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::AllocateScales {
                                rows,
                                blocks: blocks as u16,
                                data_type: scale_type,
                            })),
                            vec![],
                            &[],
                        )?
                        .remove(0);
                    let token = context
                        .bind(
                            KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::CopyScales)),
                            vec![],
                            &[source, destination.clone()],
                        )?
                        .remove(0);
                    context.bind(
                        KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Commit)),
                        vec![],
                        std::slice::from_ref(&token),
                    )?;
                    context.bind(
                        KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Wait)),
                        vec![],
                        &[token],
                    )?;
                    scales.push(destination);
                }
                let destination = context
                    .bind(
                        KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Allocate {
                            rows: rows as u16,
                            columns: 32,
                        })),
                        vec![],
                        &[],
                    )?
                    .remove(0);
                let token = context
                    .bind(
                        KernelOperation::Extension(GpuOperation::Tmem(if packed {
                            TmemOperation::MmaNvfp4 { accumulate: false }
                        } else {
                            TmemOperation::MmaBlockScaled { accumulate: false }
                        })),
                        vec![],
                        &[left, right, scales[0].clone(), scales[1].clone(), destination.clone()],
                    )?
                    .remove(0);
                context.bind(
                    KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Commit)),
                    vec![],
                    std::slice::from_ref(&token),
                )?;
                context.bind(KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Wait)), vec![], &[token])?;
                let result = context
                    .bind(
                        KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Load)),
                        vec![],
                        std::slice::from_ref(&destination),
                    )?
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
                    context.bind(
                        KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Release)),
                        vec![],
                        &[reference],
                    )?;
                }
                Ok(())
            })
            .unwrap();
            let verified = definition.verify().unwrap();
            let context = Context::new();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();
            let target = if packed { target.with_maximum_shared_memory_bytes(131_072).unwrap() } else { target };

            // Packing just the local left scales lets the two-block MXFP8 product fit the default 48 KiB budget.
            if rows == 256 && !packed {
                let plan = validate(&verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
                assert_eq!(plan.shared_memory_bytes, 48_960);
            }

            let module = Compiler
                .module(&context, &verified, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();
            assert_eq!(module.verify(), Ok(true));

            let mut operations = Vec::new();
            let mut post_operations = Vec::new();
            let mut scale_tiles = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                let name = operation.name().as_str().unwrap().to_owned();

                // Trace the first two shared byte reads to the 128-row tile selection for each set of scales.
                // A collective left read starts at `(block_id % 2) * 128`. All other reads enumerate the tiles.
                if name == "memref.load"
                    && scale_tiles.len() < 2
                    && operation.operand_value(0).unwrap().is::<BlockArgumentRef>()
                    && operation.result_type(0).unwrap().to_string() == "i8"
                {
                    let index = producer(operation.operand_value(1).unwrap());
                    let row_start = producer(index.operand_value(0).unwrap());
                    let row = producer(row_start.operand_value(0).unwrap());
                    let quarter = producer(row.operand_value(0).unwrap());
                    let row_base = producer(quarter.operand_value(0).unwrap());
                    assert_eq!(row_base.name().as_str(), Ok("arith.muli"));
                    assert_eq!(
                        producer(row_base.operand_value(1).unwrap()).attribute("value").unwrap().unwrap().to_string(),
                        "128 : index",
                    );
                    let tile = producer(row_base.operand_value(0).unwrap());
                    if tile.name().as_str() == Ok("arith.remui") {
                        assert_eq!(
                            tile.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(),
                            0
                        );
                        assert_eq!(
                            producer(tile.operand_value(1).unwrap()).attribute("value").unwrap().unwrap().to_string(),
                            "2 : index",
                        );
                    }
                    scale_tiles.push(tile.name().as_str().unwrap().to_owned());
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
                    operations.push(name);
                } else if matches!(name.as_str(), "nvvm.tcgen05.cp" | "nvvm.tcgen05.commit") {
                    operations.push(name);
                }
                WalkResult::Advance
            });

            module::tests::assert_deserializes(&module::serialize(&module).unwrap());
            assert_eq!(scale_tiles, [if rows == 256 { "arith.remui" } else { "arith.divui" }, "arith.divui"]);
            assert_eq!(post_operations, if post_scale { vec!["arith.mulf", "arith.addf"] } else { vec![] });
            assert_eq!(
                operations,
                if packed {
                    vec![
                        "nvvm.tcgen05.cp",
                        "nvvm.tcgen05.cp",
                        "nvvm.tcgen05.commit",
                        "nvvm.tcgen05.cp",
                        "nvvm.tcgen05.cp",
                        "nvvm.tcgen05.commit",
                        "llvm.call_intrinsic",
                        "llvm.call_intrinsic",
                        "nvvm.tcgen05.commit",
                    ]
                } else {
                    vec![
                        "nvvm.tcgen05.cp",
                        "nvvm.tcgen05.commit",
                        "nvvm.tcgen05.cp",
                        "nvvm.tcgen05.commit",
                        "llvm.call_intrinsic",
                        "nvvm.tcgen05.commit",
                    ]
                }
            );
        }
    }
}
