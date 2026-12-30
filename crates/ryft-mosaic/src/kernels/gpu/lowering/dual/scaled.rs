//! Block-scaled products of the split-product schedule.
//!
//! A block-scaled matrix consists of elements and one scale per block of consecutive elements in a row. The native
//! instruction reads the elements from shared memory and the scales from tensor memory. This module plans where both
//! parts go and emits the packing and the products. It serves split-product schedules in which all five products are
//! block-scaled and split-product schedules in which only one projection is.
//!
//! During planning, [`ScaledSources::new`] matches the sources and assigns shared memory offsets. During emission,
//! the [`split_products`](crate::kernels::gpu::lowering::dual::split_products) module calls three functions.
//!
//!   - [`Lowering::pack_invariant_inputs`] packs the invariant inputs once before the loop.
//!   - [`Lowering::pack_changing_inputs`] packs the changing inputs in every iteration.
//!   - [`Lowering::issue_encoded_products`] copies the scales to tensor memory and issues the products.
//!
//! The row warps encode the transformed rows and their scales directly into the tiles that
//! [`ScaledSources::transformed`] returns.
//!
//! # Division Between Blocks
//!
//! Each block packs the elements of only its own half of every matrix, which is 64 rows of a left-hand side input or
//! half of the output columns of a right-hand side input. The scales differ. A block needs only the scales of its own
//! 64 rows on the left-hand side, but it needs the scales of both column halves on the right-hand side, because it
//! computes its rows of the result for all output columns.
//!
//! # Shared Memory
//!
//! Every [`Tile`] holds the elements that one block supplies, followed by the scales. If all products are block-scaled,
//! the tiles have the following order. The names are those of the [`dual`](crate::kernels::gpu::lowering::dual) module.
//!
//! ```text
//!   ┌─────┬────────────┬─────┬────────────┬─────┬─────┬─────┬──────┬─────────┐
//!   │ `A` │ `X` or `R` │ `B` │ `Y` or `S` │ `F` │ `W` │ `Z` │ `Wᵀ` │ padding │
//!   └─────┴────────────┴─────┴────────────┴─────┴─────┴─────┴──────┴─────────┘
//! ```
//!
//! `R` reuses the buffer of `X` and `S` reuses the buffer of `Y`, because both projections complete before the updates
//! need their inputs. If only one projection is block-scaled, the layout has only the tiles of that projection and the
//! padding.

use ryft_core::{ArrayIrOperation, ArrayMemberType, ArrayOperation, AtomId, DataType, InstructionId, Typed, ValueId};
use ryft_kernels::{KernelExtension, KernelOperation, VerifiedKernel};
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::{arith, nvvm};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::dual::work::ProductLoop;
use crate::kernels::gpu::lowering::memory::Reduction;
use crate::kernels::gpu::lowering::pipeline::{MATRIX_ALIGNMENT, Pipeline};
use crate::kernels::gpu::lowering::scaled::{Input, Tile};
use crate::kernels::gpu::lowering::tiles::transpose_input;
use crate::kernels::gpu::lowering::tmem::scale_width;
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, Reference, append};
use crate::kernels::gpu::scheduling::placement::{
    PROJECTION_COLUMNS, REDUCTION_COLUMN, SUM_COLUMNS, SplitProductPlacement, TENSOR_COLUMNS,
};

/// Sources and shared memory layout of the block-scaled products of one split-product schedule.
///
/// An instance describes the invariant parameter reads, the changing tile loads and where each block packs them. Both
/// blocks use the same offsets. All offsets are in bytes and relative to a base that the caller passes to the packing
/// and issuing functions. The base is the start of the pipeline's shared allocation if all products are block-scaled.
/// Otherwise, it is the slot that the layout of the dense matrices reserves for the block-scaled projection.
pub(super) struct ScaledSources {
    /// Elements and scales of the invariant inputs, in this order within each pair. The left-hand side inputs of the
    /// projections come first, followed by the right-hand side input of a block-scaled reduction.
    inputs: Vec<[Input; 2]>,

    /// Indices in [`Pipeline::loads`] of the elements and scales of the changing right-hand side inputs, in this order
    /// within each pair. The projections come first, followed by the two sums if they are block-scaled.
    loads: Vec<[usize; 2]>,

    /// One or two projections, whose results feed the row computation.
    projections: Vec<Product>,

    /// The two sums followed by the reduction if they are block-scaled. Otherwise, this list is empty.
    updates: Vec<Product>,

    /// Number of bytes of shared memory that the packed tiles occupy, including trailing alignment.
    bytes: usize,
}

impl ScaledSources {
    /// Only the elected issuer waits on scale copies, so only the leader's barrier advances.
    pub(super) const SCALE_MASK: u16 = 0b01;

    /// Matches the sources of the block-scaled products and assigns their shared memory offsets.
    ///
    /// Every input must be contiguous and already encoded along the contracted dimension. A leading singleton dimension
    /// may select an outer batch without changing the matrix layout.
    ///
    /// # Parameters
    ///
    ///   - `kernel`: Kernel that contains the loop.
    ///   - `work`: Loop with the encoded projections first and the updates paired with their source rows.
    ///   - `copies`: Planned tile loads of the loop, which must include all changing inputs.
    ///   - `setup`: One flag per entry instruction. The function clears the flags of the reads that packing replaces.
    ///
    /// # Errors
    ///
    /// Returns the instruction and the first unmet requirement when the split-product schedule cannot pack an input.
    /// The caller uses the instruction's original location to explain the decline.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        work: &ProductLoop<'_>,
        copies: &Pipeline,
        setup: &mut [bool],
    ) -> Result<Self, (InstructionId, &'static str)> {
        let id = work.instruction();
        let channels = work.channels();
        let projections = work.projections();
        let projections = if work.scaled() == 1 { &projections[..1] } else { &projections[..] };
        let updates = (work.scaled() == 5).then(|| (work.updates(), work.reduction()));
        let entry = kernel.definition().body().entry_region_ref();
        let instruction = &entry.instructions()[id.index()];
        let body = entry.with_id(instruction.regions()[1]).unwrap();
        let array = |value: AtomId| body.atoms()[value.index()].r#type().as_array_type().ok().cloned();

        // Report a rejected capture at the entry instruction that supplies it. A literal or parameter without a
        // producer leaves the product as the first instruction that can explain the mismatch.
        let source = |value, product| {
            let Some(position) = body.input_ids().iter().position(|&input| input == value) else {
                return work.producer(value).unwrap_or(product);
            };

            let input = ValueId::new(entry.id(), instruction.inputs()[position]);
            kernel.definition().body().producer(input).unwrap().unwrap_or(product)
        };

        let invariant = |product, elements, scales| {
            let elements = Input::new(kernel, id, elements).ok_or_else(|| {
                (source(elements, product), "requires complete, contiguous rows of a read-only encoded matrix")
            })?;
            let scales = Input::new(kernel, id, scales).ok_or_else(|| {
                (source(scales, product), "requires complete, contiguous rows of read-only block scales")
            })?;
            Ok([elements, scales])
        };

        let right = |product, inputs: &[AtomId]| {
            let left = array(inputs[0]).ok_or((product, "requires a block-scaled matrix"))?;
            if left.data_type() == DataType::U8 {
                return Ok(inputs[1]);
            }
            transpose_input(body, inputs[1]).ok_or((product, "requires a transposed `MXFP8` right-hand side input"))
        };

        let load = |value| {
            let producer = work.producer(value)?;
            let op = &body.instructions()[producer.index()];
            let value = if matches!(
                op.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_)))
            ) {
                op.inputs()[0]
            } else {
                value
            };

            let index = copies.loads().iter().position(|load| load.output().atom() == value)?;
            let load = &copies.loads()[index];
            let root = instruction.inputs()[load.source()];
            let parameter = kernel.definition().body().input_ids().iter().position(|&input| input == root)?;
            let source = kernel.definition().operation().parameters()[parameter].r#type().static_shape()?;

            let tile = load.tile().static_dimensions()?;
            if !matches!(tile.as_slice(), [_, _] | [1, _, _]) || source.dimensions().last() != tile.last() {
                return None;
            }

            Some(index)
        };

        let changing = |product, inputs: &[AtomId]| {
            let elements = right(product, inputs)?;
            let elements = load(elements).ok_or_else(|| {
                (source(elements, product), "requires a tile load of complete, contiguous encoded rows")
            })?;
            let scales = load(inputs[3]).ok_or_else(|| {
                (source(inputs[3], product), "requires a tile load of complete, contiguous rows of block scales")
            })?;
            Ok([elements, scales])
        };

        // The changing input of a projection and that of an update share a buffer because their lifetimes are disjoint.
        // The projection input can be larger for wide contractions and smaller for packed elements, so the buffer has
        // the size of the larger one.
        let mut cursor = 0;
        let mut inputs = Vec::with_capacity(3);
        let mut loads = Vec::with_capacity(4);
        let mut products = Vec::with_capacity(projections.len());
        let mut sources = Vec::with_capacity(3);
        for &projection in projections {
            let arguments = body.instructions()[projection.index()].inputs();
            let left = array(arguments[0]).ok_or((projection, "requires a block-scaled matrix"))?;
            let packed = left.data_type() == DataType::U8;
            let bytes = if packed { channels / 2 } else { channels };
            let blocks = if packed { channels / 16 } else { channels / 32 };
            if left.static_dimensions().as_deref() != Some(&[128, bytes]) {
                return Err((projection, "requires 128 encoded rows matching the projection's contracted extent"));
            }

            inputs.push(invariant(projection, arguments[0], arguments[2])?);
            loads.push(changing(projection, arguments)?);
            let left = Tile::partition(&mut cursor, 128, bytes, blocks, true);
            let mut end = cursor;
            let right = Tile::partition(&mut cursor, 128, bytes, blocks, false);
            if updates.is_some() {
                sources.push(Tile::partition(&mut end, 256, 128, 4, false));
                cursor = cursor.max(end);
            }

            products.push(Product { left, right });
        }

        if let Some((sums, reduction)) = updates {
            let arguments = body.instructions()[reduction.index()].inputs();
            inputs.push(invariant(reduction, right(reduction, arguments)?, arguments[3])?);
            for sum in sums {
                let arguments = body.instructions()[sum.index()].inputs();
                loads.push(changing(sum, arguments)?);
            }
            sources.push(Tile::partition(&mut cursor, 256, 128, 4, false));
        }

        for input in inputs.iter().flatten() {
            setup[input.read()] = false;
        }

        let updates = sources
            .into_iter()
            .map(|right| Product { left: Tile::partition(&mut cursor, 128, 128, 4, true), right })
            .collect();

        // The reduction swizzle starts at a full pattern boundary, even when an odd number
        // of half-kilobyte scale groups precedes its first transfer.
        let bytes = cursor.next_multiple_of(MATRIX_ALIGNMENT);
        Ok(Self { inputs, loads, projections: products, updates, bytes })
    }

    /// Returns whether packing reads the loop input at `position` directly from its kernel parameter.
    pub(super) fn captures(&self, position: usize) -> bool {
        self.inputs.iter().flatten().any(|input| input.position() == position)
    }

    /// Returns whether the tile load at index `load` supplies matrix elements or scales.
    pub(super) fn contains(&self, load: usize) -> bool {
        self.loads.iter().flatten().any(|&index| index == load)
    }

    /// Returns the number of bytes reserved for all of the packed tiles. If all products are block-scaled, the
    /// reduction buffers start at this offset.
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Returns the byte offset of the tiles with one value per row, which follow the reduction buffers. This applies
    /// only if all products are block-scaled.
    pub(super) fn rows(&self) -> usize {
        self.bytes + Reduction::SPLIT_PRODUCT_SHARED_BYTES
    }

    /// Returns the packed inputs in matrix issue order. The verifier uses the same tiles to check shared memory
    /// reuse and the tensor memory columns occupied by their scales.
    pub(super) fn tiles(&self, project: bool) -> impl Iterator<Item = [Tile; 2]> + '_ {
        let products = if project { &self.projections } else { &self.updates };
        products.iter().map(|product| [product.left, product.right])
    }

    /// Returns the destinations of the first transformed matrix, the second one and the transpose of the first. The
    /// updates must be block-scaled.
    pub(super) fn transformed(&self) -> [Tile; 3] {
        [0, 1, 2].map(|i| self.updates[i].left)
    }
}

/// Packed tiles of one block-scaled product. Both matrices have the same contracted extent and representation, which is
/// either `MXFP8` or packed `NVFP4`.
#[derive(Copy, Clone)]
struct Product {
    /// Left-hand side input, of which each block holds the elements and scales of its own 64 rows.
    left: Tile,

    /// Right-hand side input, whose rows are the output columns of the product. Each block holds the elements of half
    /// of these rows and the scales of all of them.
    right: Tile,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Packs this block's part of the invariant inputs from global to shared memory. These are the left-hand side
    /// inputs of the projections and the right-hand side input of a block-scaled reduction.
    ///
    /// The first 128 threads of each block must run the emitted operations, and the caller publishes the tiles.
    /// `shared` is the address in bytes that the offsets in `scaled` are relative to. `values` holds the lowered
    /// values of the entry region, indexed by atom.
    pub(super) fn pack_invariant_inputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scaled: &ScaledSources,
        shared: KernelValue<'c, 't>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let tiles = scaled
            .projections
            .iter()
            .map(|product| product.left)
            .chain(scaled.updates.get(2).map(|product| product.right));
        for (input, tile) in scaled.inputs.iter().zip(tiles) {
            let sources = input.each_ref().map(|input| values[input.parameter().index()].as_ref().unwrap().reference());
            self.pack_partition(block, shared, tile, sources)?;
        }
        Ok(())
    }

    /// Packs this block's part of the changing right-hand side inputs of the projections or of the two sums.
    ///
    /// The first 128 threads of each block must run the emitted operations, and the caller publishes the tiles. The
    /// inputs of the sums overwrite those of the projections, so the caller must first wait for both projections.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operations.
    ///   - `scaled`: Sources and layout of the products.
    ///   - `shared`: Address in bytes that the offsets in `scaled` are relative to.
    ///   - `copies`: Planned tile loads of the loop.
    ///   - `captures`: Lowered loop inputs, indexed by their position in the loop state.
    ///   - `index`: Current iteration, which selects the tiles.
    ///   - `project`: Whether to pack the inputs of the projections instead of those of the sums.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_changing_inputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scaled: &ScaledSources,
        shared: KernelValue<'c, 't>,
        copies: &Pipeline,
        captures: &[Option<Lowered<'c, 't>>],
        index: KernelValue<'c, 't>,
        project: bool,
    ) -> Result<(), Error> {
        let (projections, updates) = scaled.loads.split_at(scaled.projections.len());
        let (products, loads) =
            if project { (&scaled.projections[..], projections) } else { (&scaled.updates[..2], updates) };
        let load = |block: &mut DetachedBlock<'c, 't>, i: usize| {
            self.pipeline_window(block, &copies.loads()[i], |p| captures[p].as_ref().unwrap(), index)
        };
        for (product, &[data, scales]) in products.iter().zip(loads) {
            let data = load(block, data)?;
            let scales = load(block, scales)?;
            self.pack_partition(block, shared, product.right, [&data, &scales])?;
        }
        Ok(())
    }

    /// Copies the scales of a group of products to tensor memory, waits for them and issues the products.
    ///
    /// The scales of the projections occupy the columns of the previous reduction, which both blocks must have
    /// released. Once the transformed rows have been published, the three products that consume them can reuse the
    /// columns of the two projections for their scales. The two updates accumulate into the sums, while the projections
    /// and the reduction overwrite their destination.
    ///
    /// Only the elected thread of the first block may run the emitted operations, after the packed tiles of both blocks
    /// are complete. The function commits the scale copies but leaves the commit of the products to the caller.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operations.
    ///   - `scaled`: Sources and layout of the products.
    ///   - `shared`: Address in bytes that the offsets in `scaled` are relative to.
    ///   - `tensor`: Address of the first column of the tensor memory allocation.
    ///   - `placement`: Physical groups of tensor columns shared by the products and their scale transfers.
    ///   - `signal`: Completion barrier for the scale copies.
    ///   - `phase`: Parity of the phase of `signal` to wait for.
    ///   - `project`: Whether to issue the projections instead of the two updates and the reduction.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_encoded_products(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scaled: &ScaledSources,
        shared: KernelValue<'c, 't>,
        tensor: KernelValue<'c, 't>,
        placement: &SplitProductPlacement,
        signal: KernelValue<'c, 't>,
        phase: KernelValue<'c, 't>,
        project: bool,
    ) -> Result<(), Error> {
        let (products, mut column, end) = if project {
            (&scaled.projections[..], REDUCTION_COLUMN, TENSOR_COLUMNS)
        } else {
            (&scaled.updates[..], PROJECTION_COLUMNS[0], REDUCTION_COLUMN)
        };

        let mut prepared = Vec::with_capacity(products.len());
        for product in products {
            let mut copy = |tile: Tile| {
                let source = self.add_offset(block, shared, tile.scales())?;
                let destination = self.add_offset(block, tensor, placement.column(column))?;
                column += scale_width(128, tile.blocks());
                self.copy_split_product_scales(block, source, destination, tile)?;
                Ok::<_, Error>(destination)
            };
            let scales = [copy(product.left)?, copy(product.right)?];
            let data = [
                self.add_offset(block, shared, product.left.data())?,
                self.add_offset(block, shared, product.right.data())?,
            ];
            prepared.push((data, scales));
        }

        debug_assert!(column <= end);

        // Only the issuing thread waits for the scales, so the commit signals only the first block. The barrier of the
        // peer must not advance to a phase that no thread will acquire.
        self.commit_split_product(block, signal, ScaledSources::SCALE_MASK)?;
        self.await_transfer(block, signal, phase)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;

        for (i, (product, (inputs, scales))) in products.iter().zip(prepared).enumerate() {
            let accumulate = !project && i < SUM_COLUMNS.len();
            let column = if project {
                PROJECTION_COLUMNS[i]
            } else if accumulate {
                SUM_COLUMNS[i]
            } else {
                REDUCTION_COLUMN
            };
            let destination = self.add_offset(block, tensor, placement.column(column))?;
            self.issue_scaled_split_product(
                block,
                inputs,
                scales,
                destination,
                product.left.bytes(),
                product.right.rows(),
                product.left.packed(),
                accumulate,
            )?;
        }
        Ok(())
    }

    /// Packs this block's half of one matrix into `tile`, along with the scales that the block needs.
    ///
    /// The rows of a right-hand side input are the output columns of its product. If the tile has 256 rows and the
    /// cluster owns only an interval of the output channels, the function first moves both sources to the rows of that
    /// interval. The two blocks share the scales of the interval, but each supplies only its half of the elements.
    ///
    /// `shared` is the address in bytes that the offsets of `tile` are relative to. The last argument holds the global
    /// windows of the elements and of the scales.
    fn pack_partition(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        shared: KernelValue<'c, 't>,
        tile: Tile,
        [data, scales]: [&Reference<'c, 't>; 2],
    ) -> Result<(), Error> {
        let width = self.index(block, tile.rows() / 2)?;
        let first = append(block, arith::muli(self.pair_rank.unwrap(), width, self.location)?)?;
        let destinations =
            [self.add_offset(block, shared, tile.data())?, self.add_offset(block, shared, tile.scales())?];
        let offset = |block: &mut DetachedBlock<'c, 't>, source: &Reference<'c, 't>, stride| {
            let mut source = source.clone();
            if tile.rows() == 256
                && let Some(column) = self.first_channel
            {
                let stride = self.index(block, stride)?;
                source.offset = self.row_major_index(block, column, stride, source.offset)?;
            }
            Ok::<_, Error>(source)
        };

        let data = offset(block, data, tile.bytes())?;
        let scales = offset(block, scales, tile.blocks())?;
        self.pack_split_input(
            block,
            [&data, &scales],
            destinations,
            first,
            tile.rows(),
            tile.bytes(),
            tile.packed(),
            !tile.column_halves(),
        )
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType};
    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelDefinition, KernelOperation, KernelSchedule};
    use ryft_macros::kernel;
    use ryft_mlir::dialects::nvvm;
    use ryft_mlir::{Attribute, Context, Operation};

    use crate::kernels::gpu::authoring::tmem_scaled_matmul;
    use crate::kernels::gpu::lowering::dual::tests::{cluster_options, target};
    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant};
    use crate::kernels::gpu::quantization::mxfp8_quantize;
    use crate::kernels::gpu::scheduling::split_products::SPLIT_PRODUCT_THREADS;
    use crate::kernels::gpu::scheduling::{LoopSchedule, ProductSchedule};
    use crate::kernels::gpu::tests::{is_named, named_operations, operations};
    use crate::kernels::gpu::{Compiler, GpuOperation};

    /// Builds two scaled projections, two scaled updates and a scaled reduction.
    pub(crate) fn scaled_definition<const MISMATCH: usize>() -> KernelDefinition<GpuOperation> {
        /// Can reuse the row scales in the reduction or reshape the projection input in place of its transpose.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn project<const MISMATCH: usize>(
            #[input(data_type = F8E4M3FN, rank = 2)] first: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] second: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] factors: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] rows: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] fixed: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] blocks: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[output(data_type = BF16, shape = [128, 512])] x: &mut Array,
            #[output(data_type = BF16, shape = [128, 512])] y: &mut Array,
        ) {
            let a = first.load();
            let b = second.load();
            let scale = factors.load();
            let source = fixed.load();
            let fixed_scales = blocks.load();
            let inputs = rows.tiles([128, 512]).pad(0);
            let input_scales = scales.tiles([128, 16]).pad(1);
            let tiles = fixed.tiles([512, 128]).pad(0);
            let groups = blocks.tiles([512, 4]).pad(1);
            let updates = totals.tiles([128, 512]);

            let mut u = zeros::<f32>([128, 512]);
            let mut v = zeros::<f32>([128, 512]);
            let mut i = 0u32;

            #[bound(2)]
            while i < 2u32 {
                let tile = inputs.load([i, 0u32]);
                #[specialize]
                let rhs = if MISMATCH == 2 { tile.reshape([512, 128]) } else { tile.transpose([1, 0]) };
                let s = input_scales.load([i, 0u32]);
                let p = tmem_scaled_matmul(a, rhs, scale, s);
                let q = tmem_scaled_matmul(b, rhs, scale, s);
                let (left, lhs) = mxfp8_quantize(p);
                let (other, other_scales) = mxfp8_quantize(q);
                #[specialize]
                let reduction_input = if MISMATCH == 3 { p } else { p.transpose([1, 0]) };
                let (transposed, columns) = mxfp8_quantize(reduction_input);
                let right = tiles.load([0u32, 0u32]).transpose([1, 0]);
                let rhs_scales = groups.load([0u32, 0u32]);

                #[specialize]
                let reduction_scales = if MISMATCH == 1 { lhs } else { columns };

                v += tmem_scaled_matmul(other, right, other_scales, rhs_scales);
                u += tmem_scaled_matmul(left, right, lhs, rhs_scales);
                let partial = tmem_scaled_matmul(transposed, source.transpose([1, 0]), reduction_scales, fixed_scales);
                updates.reduce_sum([i, 0u32], partial);
                i += 1u32;
            }

            x.store(u as bf16);
            y.store(v as bf16);
        }

        let matrix = |rows, columns| ArrayType::new_static(DataType::F8E4M3FN, [rows, columns]);
        let scales = |rows, columns: usize| ArrayType::new_static(DataType::F8E8M0FNU, [rows, columns / 32]);
        project::definition::<MISMATCH>(
            &matrix(128, 512),
            &matrix(128, 512),
            &scales(128, 512),
            &matrix(256, 512),
            &scales(256, 512),
            &matrix(512, 128),
            &scales(512, 128),
            &ArrayType::new_static(DataType::F32, [256, 512]),
        )
        .unwrap()
    }

    #[test]
    fn test_scaled_sources_new() {
        let target = target();
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // A reshape gives the required shape but leaves the contracted elements in the wrong order.
        let definition = scaled_definition::<2>();
        let kernel = definition.verify().unwrap();
        let (projection, _) = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .find(|(_, op)| matches!(op.operation(), KernelOperation::Extension(GpuOperation::BlockScaledMatmul)))
            .unwrap();
        let reason = "cannot apply `Products(SplitProducts)` (requires a transposed `MXFP8` right-hand side input)";
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Unsupported { location: Some(location), requested, .. })
                if location.instruction() == projection && requested == reason,
        ));
    }

    #[test]
    fn test_lowering_issue_encoded_products() {
        let target = target();
        let options = cluster_options(SPLIT_PRODUCT_THREADS);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();
        for swap in [false, true] {
            let definition = if swap { scaled_definition::<1>() } else { scaled_definition::<0>() };
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule);

            // Using the original scales with transposed codes is valid source arithmetic, but the fused
            // schedule always encodes each orientation independently and must decline that program.
            if swap {
                assert!(module.is_err());
                continue;
            }

            let report = Compiler.report(&kernel, &target, &options, &schedule);
            report.require_applied("split_product_protocol").unwrap();
            assert_eq!(report.effective_schedule().producer_warps(), None);
            let module = module.unwrap();
            let [launch] = named_operations(&module, "gpu.launch");
            assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 4);

            // Each pair of commits publishes scales to the leader, then a group of products to both blocks. The
            // reduction and row warps acquire the final commit, which covers both updates and the reduction. Their
            // waits have cluster scope, because the leader commits for both blocks. The issuer waits for its own
            // scales.
            let commits = named_operations::<4>(&module, "nvvm.tcgen05.commit");
            assert_eq!(commits.map(|commit| integer_constant(commit.operand_value(1).unwrap())), [1, 3, 1, 3]);
            let commits = commits.map(|commit| commit.operand_value(0).unwrap());
            let operations = operations(&module);
            let sources = |name| {
                let waits = operations.iter().filter(|operation| is_named(operation, name));
                waits
                    .filter_map(|wait| commits.iter().position(|commit| *commit == wait.operand_value(0).unwrap()))
                    .collect::<Vec<_>>()
            };

            assert_eq!(sources("nvvm.mbarrier.try_wait.parity"), [0, 2]);
            assert_eq!(sources("llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta"), [1, 3, 3]);

            // Both blocks must run before they allocate together. They must observe all initialized barriers before any
            // loop, then finish their stores before retirement. Only the three active roles have loops when the row
            // warps pack every changing input.
            let mut joins = 0;
            let mut initialized = Vec::new();
            let mut retired = Vec::new();
            for operation in &operations {
                match operation.name().as_str().unwrap() {
                    "nvvm.cluster.wait" => joins += 1,
                    "nvvm.mbarrier.init" => {
                        assert_eq!(joins, 2);
                        initialized.push(operation.operand_value(0).unwrap());
                    }
                    "scf.for" | "nvvm.cp.async.bulk.wait_group" => assert_eq!(joins, 3),
                    "nvvm.mbarrier.inval" => {
                        assert_eq!(joins, 4);
                        retired.push(operation.operand_value(0).unwrap());
                    }
                    "nvvm.tcgen05.dealloc" => assert_eq!(joins, 5),
                    _ => {}
                }
            }
            assert_eq!(initialized.len(), 17);
            assert_eq!(retired, initialized);

            let after = context.nvvm_tcgen05_fence_kind_attribute(nvvm::Tcgen05FenceKind::After).unwrap();
            for pair in operations.windows(2) {
                if pair[0].name().as_str() == Ok("nvvm.mbarrier.try_wait.parity") {
                    assert_eq!(pair[1].name().as_str(), Ok("nvvm.tcgen05.fence"));
                    assert_eq!(pair[1].attribute("kind").unwrap(), Some(after.as_ref()));
                }
            }

            // Two 512-byte projections and three 128-byte updates each issue 32 bytes at a time.
            let issues = operations
                .into_iter()
                .filter(|operation| {
                    operation.name().as_str() == Ok("llvm.call_intrinsic")
                        && operation.string_attribute("intrin").unwrap().string().as_str()
                            == Ok("llvm.nvvm.tcgen05.mma.shared.mxf8f6f4.block_scale.block32")
                })
                .count();
            assert_eq!(issues, 44);
            assert_serializes(&module);
        }
    }
}
