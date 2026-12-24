//! Block-scaled operands of a product pipeline. Each projection keeps its invariant input in shared memory and
//! its scales in tensor memory. The matrix warp packs changing inputs after acquiring their copy slot. The row
//! warps encode the left input of the update directly into the same slot's separate scratch.

use std::ops::Range;

use ryft_core::{ArrayIrOperation, ArrayMemberType, ArrayOperation, AtomId, DataType, InstructionId, Typed, ValueId};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::dialects::{arith, llvm, nvvm};
use ryft_mlir::{Block, DetachedBlock};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::epilogue::parameter_window;
use crate::kernels::gpu::lowering::packing::Source;
use crate::kernels::gpu::lowering::pipeline::Pipeline;
use crate::kernels::gpu::lowering::placement::Pair;
use crate::kernels::gpu::lowering::tiles::TileLayout;
use crate::kernels::gpu::lowering::tmem::{SCALE_DESCRIPTOR, matrix_descriptor, scale_width};
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, MatrixPlan, append};
use crate::kernels::gpu::synchronization::ProductBarrier;

/// A complete, contiguous parameter window read before the loop.
struct Input {
    /// Position of the loaded value among the loop captures.
    position: usize,

    /// Entry instruction replaced by packing the input.
    read: usize,

    /// Reference supplying the window.
    parameter: AtomId,
}

/// A matrix and its scale groups. Invariant offsets are relative to the shared allocation. Changing offsets
/// are relative to the packed slot, except that native cells use the copy slot directly.
#[derive(Copy, Clone)]
struct Tile {
    /// Byte offset of the first matrix element.
    data: usize,

    /// Byte offset of the first scale group.
    scales: usize,

    /// Number of matrix rows before padding the scale groups.
    rows: usize,

    /// Bytes per matrix row, including two elements per byte for packed inputs.
    bytes: usize,

    /// Number of scale blocks per row.
    blocks: usize,
}

impl Tile {
    fn reserve(cursor: &mut usize, rows: usize, bytes: usize, blocks: usize, source: Option<usize>) -> Self {
        let data = source.unwrap_or(*cursor);
        let scales = if source.is_some() { *cursor } else { data + rows * bytes };
        *cursor = scales + 128 * scale_width(rows, blocks);
        Self { data, scales, rows, bytes, blocks }
    }
}

/// A projection or update. The right input always comes from a pair of staged tiles.
struct Product {
    /// Invariant input of a projection or the row operation's quantized result.
    left: Tile,

    /// Changing input in the packed slot or in the original copy slot for native cells.
    right: Tile,

    /// Element and scale offsets in the copy slot before packing.
    source: [usize; 2],

    /// Native layout of the right matrix when its copy slot can be read directly.
    layout: Option<TileLayout>,

    /// Storage type of both matrices.
    data_type: DataType,
}

/// Scratch for two alternating sets of changing matrices and their scales.
pub(super) struct ScaledProducts {
    /// Invariant element and scale windows in projection order.
    inputs: Vec<[Input; 2]>,

    /// Independent products that publish their rows together.
    projections: Vec<Product>,

    /// Optional product that accumulates the transformed rows.
    update: Option<Product>,

    /// Byte offset of the changing matrices after the copy ring, barriers and invariant inputs.
    start: usize,

    /// Bytes per slot of packed operands.
    stride: usize,
}

impl ScaledProducts {
    /// Requires two copy slots. The input wait then also orders the previous use of the corresponding packed
    /// matrices. An FP8 right operand must transpose a staged matrix or restore its native cells. Packed FP4
    /// already has the required orientation.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
        pair: Pair,
        copies: &Pipeline,
        matrix: &MatrixPlan,
    ) -> Option<Self> {
        if copies.stages() != 2 {
            return None;
        }

        let entry = kernel.definition().body().entry_region_ref();
        let instruction = &entry.instructions()[id.index()];
        let body = entry.with_id(instruction.regions()[1]).ok()?;
        let input = |atom| {
            let position = body.input_ids().iter().position(|&input| input == atom)?;
            let value = instruction.inputs()[position];
            let read = entry.instructions()[..id.index()].iter().position(|read| read.outputs() == [value])?;
            let load = &entry.instructions()[read];
            let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) = load.operation() else {
                return None;
            };
            let parameter = load.inputs()[0];
            let source = parameter_window(kernel, parameter, KernelParameterAccess::ReadOnly)?;
            if !operation.transforms().is_empty()
                || source.mapping().block_shape().last() != source.r#type().static_shape()?.dimensions().last()
            {
                return None;
            }
            Some(Input { position, read, parameter })
        };

        let mut inputs = Vec::new();
        let mut projections = Vec::new();
        let mut update = None;
        let barriers = scale_barriers(pair.update().is_some()).end;
        let mut start = (2 * copies.slot_bytes() + 8 * barriers).next_multiple_of(256);
        let mut stride = 0;
        for id in pair.first().into_iter().chain(pair.additional()).chain(pair.update()) {
            let operands = body.instructions()[id.index()].inputs();
            let array = |atom: AtomId| body.atoms()[atom.index()].r#type().as_array_type().ok().cloned();
            let data_type = array(operands[0])?.data_type();
            let bytes = array(operands[0])?.static_dimensions()?[1];
            let blocks = array(operands[2])?.static_dimensions()?[1];
            let rows = array(operands[3])?.static_dimensions()?[0];
            let layout = matrix.product_tile(id);
            let right = if let Some(layout) = layout {
                layout.source()
            } else if data_type == DataType::U8 {
                ValueId::new(body.id(), operands[1])
            } else {
                let producer = body.instructions().iter().find(|instruction| instruction.outputs() == [operands[1]])?;
                let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Transpose(transpose))) =
                    producer.operation()
                else {
                    return None;
                };
                if transpose.permutation().normalize(2).ok()? != [1, 0] {
                    return None;
                }
                ValueId::new(body.id(), producer.inputs()[0])
            };

            let source = [copies.load_offset(right)?, copies.load_offset(ValueId::new(body.id(), operands[3]))?];
            let right = Tile::reserve(&mut stride, rows, bytes, blocks, layout.map(|_| source[0]));
            if Some(id) == pair.update() {
                let left = Tile::reserve(&mut stride, 128, bytes, blocks, None);
                update = Some(Product { left, right, source, layout, data_type });
            } else {
                inputs.push([input(operands[0])?, input(operands[2])?]);
                let left = Tile::reserve(&mut start, 128, bytes, blocks, None);
                projections.push(Product { left, right, source, layout, data_type });
            }
        }

        Some(Self { inputs, projections, update, start, stride })
    }

    /// The packed matrices replace these parameter reads and loop captures.
    pub(super) fn reads(&self) -> impl Iterator<Item = usize> + '_ {
        self.inputs.iter().flatten().map(|input| input.read)
    }

    /// Returns whether the packed inputs supply this position in the loop state.
    pub(super) fn captures(&self, position: usize) -> bool {
        self.inputs.iter().flatten().any(|input| input.position == position)
    }

    /// Barrier indices following the copy ring, one per scale group committed by the issuer.
    pub(super) fn barriers(&self) -> Range<usize> {
        scale_barriers(self.update.is_some())
    }

    /// Total shared footprint including the copy ring and barriers.
    pub(super) fn bytes(&self) -> usize {
        self.start + 2 * self.stride
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// All four compute warps pack the invariant operands before publishing the initial barriers.
    pub(super) fn pack_scaled_inputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scaled: &ScaledProducts,
        shared: KernelValue<'c, 't>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        for ([data, scales], product) in scaled.inputs.iter().zip(&scaled.projections) {
            let left = product.left;
            let destination = self.add_offset(block, shared, left.data)?;
            let scale_destination = self.add_offset(block, shared, left.scales)?;
            self.pack_scaled(
                block,
                [
                    Source::Global(values[data.parameter.index()].as_ref().unwrap().reference()),
                    Source::Global(values[scales.parameter.index()].as_ref().unwrap().reference()),
                ],
                (Some(destination), scale_destination),
                128,
                left.bytes,
                product.data_type == DataType::U8,
            )?;
        }
        Ok(())
    }

    /// Each compute lane owns a complete row of the update, including all its 32-element scale groups.
    pub(super) fn encode_product_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scaled: &ScaledProducts,
        shared: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
        values: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let left = scaled.update.as_ref().unwrap().left;
        let base = self.add_offset(block, shared, scaled.start)?;
        let slot = self.product_slot(block, base, iteration, 2, scaled.stride)?;
        let data = self.add_offset(block, slot, left.data)?;
        let scales = self.add_offset(block, slot, left.scales)?;
        let (codes, word) = self.quantize_mxfp8_row(block, values, left.bytes)?;
        self.store_scaled_row(block, codes, word, data, scales, left.bytes)?;
        self.fence_async_shared(block)
    }

    /// Packs the changing matrices with one warp. The issuer copies the scales as a group and waits before
    /// issuing the products. The regular projection and release signals cover the packed operands as well.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_scaled_products(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scaled: &ScaledProducts,
        shared: KernelValue<'c, 't>,
        raw: KernelValue<'c, 't>,
        tensor: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        barriers: KernelValue<'c, 't>,
        completion: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
        project: bool,
    ) -> Result<(), Error> {
        let base = self.add_offset(block, shared, scaled.start)?;
        let slot = self.product_slot(block, base, iteration, 2, scaled.stride)?;
        let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
        if project {
            for product in scaled.projections.iter().chain(&scaled.update) {
                let right = product.right;
                let data = self.add_offset(block, raw, product.source[0])?;
                let scales = self.add_offset(block, raw, product.source[1])?;
                let destination =
                    if product.layout.is_none() { Some(self.add_offset(block, slot, right.data)?) } else { None };
                let scale_destination = self.add_offset(block, slot, right.scales)?;
                self.pack_scaled(
                    block,
                    [Source::Shared(data), Source::Shared(scales)],
                    (destination, scale_destination),
                    right.rows,
                    right.bytes,
                    product.data_type == DataType::U8,
                )?;
            }
            self.fence_async_shared(block)?;
            block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, self.location)?)?;
        }

        self.when_product_issuer(block, |body| {
            let products = if project { &scaled.projections[..] } else { scaled.update.as_slice() };
            let zero = self.integer(body, 32, 0)?;
            let first =
                append(body, arith::cmpi(iteration, zero, arith::IntegerComparisonPredicate::Equal, self.location)?)?;
            let pointer = self.mlir_context.llvm_pointer_type(6)?;

            // Two invariant groups of at most 16 columns, then two alternating sets of 48 columns. Each set
            // has 16 columns per projection and 4 + 8 columns for the update's left and right scales.
            let changing = self.add_offset(body, tensor, 32)?;
            let changing = self.product_slot(body, changing, iteration, 2, 48)?;
            let mut operands = Vec::new();
            for (index, product) in products.iter().enumerate() {
                let (left, right) = if project {
                    (self.add_offset(body, tensor, index * 16)?, self.add_offset(body, changing, index * 16)?)
                } else {
                    (self.add_offset(body, changing, 32)?, self.add_offset(body, changing, 36)?)
                };
                let left = append(body, llvm::inttoptr(left, pointer, self.location)?)?;
                let right = append(body, llvm::inttoptr(right, pointer, self.location)?)?;
                let base = if project { shared } else { slot };
                let copy = |block: &mut DetachedBlock<'c, 't>, tile: Tile, base, target| {
                    let descriptor = self.scaled_descriptor(block, base, tile.scales, SCALE_DESCRIPTOR)?;
                    self.tmem_copy_scales(block, descriptor, target, tile.rows, tile.blocks, false)
                };
                if project {
                    self.when(body, first, |block| copy(block, product.left, base, left))?;
                } else {
                    copy(body, product.left, base, left)?;
                }
                copy(body, product.right, slot, right)?;
                let fields = matrix_descriptor(product.left.bytes);
                let left_descriptor = self.scaled_descriptor(body, base, product.left.data, fields)?;
                let (base, fields) = product.layout.map_or((slot, fields), |layout| (raw, layout.descriptor()));
                let right_descriptor = self.scaled_descriptor(body, base, product.right.data, fields)?;
                operands.push((left_descriptor, right_descriptor, [left, right]));
            }

            let offset = (scaled.barriers().start + usize::from(!project)) * 8;
            let barrier = self.add_offset(body, barriers, offset)?;
            let barrier = self.shared_pointer_at(body, barrier)?;
            self.commit_product(body, barrier)?;
            let one = self.integer(body, 32, 1)?;
            let phase = append(body, arith::andi(iteration, one, self.location)?)?;
            self.await_transfer(body, barrier, phase)?;
            self.tmem_fence(body, nvvm::Tcgen05FenceKind::After)?;
            for (index, (product, (left, right, scales))) in products.iter().zip(operands).enumerate() {
                let output = self.add_offset(body, destination, index * product.right.rows)?;
                let output = append(body, llvm::inttoptr(output, pointer, self.location)?)?;
                self.tmem_issue(
                    body,
                    left,
                    right,
                    output,
                    false,
                    product.layout,
                    product.data_type,
                    product.left.bytes,
                    product.right.rows,
                    !project,
                    Some(scales),
                )?;
            }

            self.commit_product(body, completion)
        })?;

        block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, self.location)?)?;

        Ok(())
    }

    fn scaled_descriptor(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        offset: usize,
        fields: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = self.add_offset(block, base, offset)?;
        let address =
            append(block, arith::extui(address, self.mlir_context.signless_integer_type(64), self.location)?)?;
        self.mma_descriptor_at(block, address, fields)
    }
}

/// The projection and the delayed update each advance their own parity once per input iteration.
fn scale_barriers(update: bool) -> Range<usize> {
    let first = ProductBarrier::count(2);
    first..first + 1 + usize::from(update)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_kernels::KernelSchedule;
    use ryft_mlir::{Context, Operation};

    use crate::kernels::gpu::lowering::Plan;
    use crate::kernels::gpu::lowering::pipeline::{capture_starts, plan_product_loop};
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, integer_constant, loop_id, scaled_projection_definition,
    };
    use crate::kernels::gpu::tests::operations;
    use crate::kernels::gpu::{Compiler, Mma, Options, Target};

    use super::*;

    #[test]
    fn test_scaled_products_new() {
        let definition = scaled_projection_definition::<0>();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert!(plan.pairs_products());

        let id = loop_id(&definition);
        let pair = plan.matrix.pair(&kernel, id).unwrap();
        let entry = definition.body().entry_region_ref();
        let starts = capture_starts(entry, None);
        let copies = plan_product_loop(&kernel, id, 2, &starts, &[]).unwrap();
        let scaled = ScaledProducts::new(&kernel, id, pair, &copies, &plan.matrix).unwrap();

        // Only the invariant matrix and its scales replace reads and loop captures.
        assert_eq!(scaled.reads().collect::<Vec<_>>(), [0, 1]);
        let inputs = entry.instructions()[id.index()].inputs();
        let captures = (0..inputs.len()).filter(|&position| scaled.captures(position)).map(|position| inputs[position]);
        let reads = scaled.reads().map(|read| entry.instructions()[read].outputs()[0]);
        assert_eq!(captures.collect::<Vec<_>>(), reads.collect::<Vec<_>>());

        // The update reads its 8 KiB matrix from the copy slot. Only its scales need separate storage.
        let update = scaled.update.as_ref().unwrap();
        assert_eq!(update.right.data, update.source[0]);
        assert_eq!(scaled.stride, 32 * 32 + 128 * 32 + (128 + 256 + 128) * 4);
        assert_eq!(scaled.barriers(), 9..11);
        assert!(plan.shared_memory.bytes <= 40 * 1024);

        // A third copy slot would allow a packed slot to be overwritten before its previous use finishes.
        let copies = plan_product_loop(&kernel, id, 3, &starts, &[]).unwrap();
        assert!(ScaledProducts::new(&kernel, id, pair, &copies, &plan.matrix).is_none());

        // If the second slot cannot fit, the ordinary plan must remain available.
        let mut fallback = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
        assert!(!fallback.plan_product_pipeline(&kernel, 2, plan.shared_memory.bytes - 1).unwrap());
        assert!(!fallback.pairs_products());
        assert_eq!(
            fallback.product_fallback.map(|(_, reason)| reason),
            Some("the complete copy ring exceeds the shared memory budget"),
        );
    }

    #[test]
    fn test_lowering_encode_product_row() {
        let definition = scaled_projection_definition::<1>();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(192).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // Each lane encodes one row in pairs. The update must retain its row scale across encoding.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let pair = plan.matrix.pair(&kernel, loop_id(&definition)).unwrap();
        assert!(pair.scale().is_some());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let conversions = operations(&module)
            .into_iter()
            .filter(|operation| {
                operation.name().as_str() == Ok("llvm.call_intrinsic")
                    && operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.ff.to.e4m3x2.rn")
            })
            .map(|operation| integer_constant(operation.operand_value(2).unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(conversions, [0; 16]);
        assert_serializes(&module);
    }

    #[test]
    fn test_scale_barriers() {
        assert_eq!(scale_barriers(false), 9..10);
    }
}
