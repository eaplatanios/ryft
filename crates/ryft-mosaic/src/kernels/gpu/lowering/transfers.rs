//! Native loads for channels-last images and independently indexed rows.
//!
//! A tile already carries the coordinates and padding of the read. An image transfer consumes them directly.
//! A gather combines four rows at a time and writes them in concatenation order, even when indices repeat.
//!
//! Both forms follow the protocol of explicit [TMA copies](super::memory). Each transfer has its own transaction
//! barrier, and one join at the start of the program publishes all of them. Every thread waits for a transfer itself,
//! so the consumers of the array need neither another join nor any knowledge of the transfer or the layout of the
//! source. A block that executes one grid step on its own can exit after the reads. A cluster or a block that
//! executes several steps also joins the waiters and invalidates the barriers as shown below.
//!
//! ```text
//! Thread 0        initialize   fence   join   issue   wait   read   issue   wait   read   join   invalidate
//! Other Threads                fence   join           wait   read           wait   read   join
//! ```

use std::collections::{BTreeMap, HashSet};

use ryft_core::{
    ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayReferenceTransform, ArraySliceAxis, ArrayType, AtomId,
    DataType, InstructionId, ReferenceAccessMode, Typed, ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::arith;

use crate::kernels::gpu::lowering::memory::{CopyToken, TmaLoad, descriptor_capacity, validate_tma_type};
use crate::kernels::gpu::lowering::module::TmaWindow;
use crate::kernels::gpu::lowering::validation::atom_use_counts;
use crate::kernels::gpu::lowering::{
    Buffer, EntrySchedule, Lowered, Lowering, Participants, Plan, SharedMemory, append, element_count, pipeline, shape,
};
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, Target};

/// Loads and the single-use rows they subsume, keyed by the result of each instruction.
#[derive(Default)]
pub(super) struct Transfers {
    /// Native transfer that produces each result, either an image window or a concatenation of gathered rows.
    loads: BTreeMap<ValueId, Transfer>,

    /// Row loads that a gather subsumes, so they need neither storage nor a copy of their own.
    rows: HashSet<ValueId>,
}

impl Transfers {
    /// Returns the native transfer that produces each result.
    pub(super) fn loads(&self) -> &BTreeMap<ValueId, Transfer> {
        &self.loads
    }

    /// Returns the results of the row loads that a gather subsumes.
    pub(super) fn rows(&self) -> &HashSet<ValueId> {
        &self.rows
    }
}

/// A tensor map window and the coordinates of its origin in logical axis order. For a gather the last
/// coordinate is the common column and the preceding coordinates select one row each.
pub(super) struct Transfer {
    /// Instruction that produces the result. Its scratch storage holds the transaction barrier of the transfer.
    instruction: InstructionId,

    /// Position of the read-only kernel parameter that the transfer reads.
    parameter: usize,

    /// Kind and extents of the window, which select the tensor map descriptor.
    window: TmaWindow,

    /// Run-time coordinates of the origin of the window.
    indices: Vec<AtomId>,

    /// Shape of the whole parameter, used to keep masked coordinates out of bounds.
    shape: Vec<usize>,
}

impl Transfer {
    /// Returns the instruction whose scratch storage holds the transaction barrier.
    pub(super) fn instruction(&self) -> InstructionId {
        self.instruction
    }

    /// Returns the position of the read-only kernel parameter that the transfer reads.
    pub(super) fn parameter(&self) -> usize {
        self.parameter
    }

    /// Returns the kind and extents of the window.
    pub(super) fn window(&self) -> TmaWindow {
        self.window
    }
}

impl Plan {
    /// Returns the instruction selected for a tile load, including rows issued by their concatenation, or for the read
    /// or load of a matrix that a WGMMA product transfers.
    pub(crate) fn tile_transfer(&self, output: ValueId) -> Option<&'static str> {
        if self.transfers.rows.contains(&output) {
            Some("cp.async.bulk.tensor.tile::gather4")
        } else if self.transfers.loads.contains_key(&output) {
            Some("cp.async.bulk.tensor.im2col")
        } else if self.matrix.wgmma_inputs.contains_key(&output) {
            Some("cp.async.bulk.tensor")
        } else {
            None
        }
    }

    /// Tries the native layout before charging the ordinary row buffers against the budget. Only a flat entry
    /// with no other scratch can renumber its buffers. Reserve the descriptor of a pending bulk reduction too.
    ///
    /// On success, this function records the final shared memory layout and returns `true`, and the caller skips the
    /// rest of its layout step. That step also records the slots of pair barriers, grid claims, streams and copy
    /// pipelines, so this function must reject every plan whose `buffers` contain anything besides [`Self::storage`].
    pub(super) fn plan_transfers<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        buffers: &[(ArrayType, usize)],
        reduction: bool,
        maximum: usize,
    ) -> Result<bool, Error> {
        let definition = kernel.definition();
        let body = definition.body();
        if !matches!(self.entry, EntrySchedule::Ordinary)
            || body.regions().len() != 1
            || self.launch.blocks_per_cluster() != 1
            || buffers.len() != self.storage.len()
            || !self.choices.only_grid()
            || !target.supports_bulk_copies()
        {
            return Ok(false);
        }

        let entry = body.entry_region_ref();
        let instructions = entry.instructions();
        if !instructions
            .iter()
            .any(|instruction| matches!(instruction.operation(), KernelOperation::TileLoad(_)))
        {
            return Ok(false);
        }

        let capacity = descriptor_capacity(self.buffer_types.len())
            .saturating_sub(self.tensor_maps(kernel).count() + usize::from(reduction));
        let gather = target.minimum_tmem_ptx().is_some_and(|min| target.ptx_version().is_none_or(|ptx| ptx >= min));
        let producers = kernel.producers(entry.id()).unwrap();
        let uses = atom_use_counts(entry);
        let starts = pipeline::capture_starts(entry, None);
        let stored = |atom| self.storage.binary_search_by_key(&ValueId::new(entry.id(), atom), |(id, _)| *id).ok();
        let zero = |atom: AtomId| {
            if let Some(ArrayIrValue::Array(value)) = entry.atoms()[atom.index()].as_constant() {
                return value.storage_bytes().iter().all(|&byte| byte == 0);
            }
            let Some(index) = producers.get(atom) else { return false };
            match instructions[index].operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(_))) => true,
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(value))) => {
                    value.value().storage_bytes().iter().all(|&byte| byte == 0)
                }
                _ => false,
            }
        };

        // Delaying reads until concatenation is safe only for immutable parameters. With a whole parameter
        // the logical coordinates are exactly the coordinates expected by the host descriptor. The synchronization
        // record names the selection that a transfer reads, so no window can be wider than the parameter.
        let tile = |atom: AtomId| {
            let instruction = &instructions[producers.get(atom)?];
            let KernelOperation::TileLoad(load) = instruction.operation() else { return None };
            let [source, indices @ .., padding] = instruction.inputs() else { return None };
            if !load.transforms().is_empty() || !zero(*padding) {
                return None;
            }

            let parameter = entry.input_ids().iter().position(|input| input == source)?;
            let call = definition.operation();
            let input = call.parameters().get(parameter)?;
            let array = input.r#type();
            let shape = array.static_shape()?.dimensions().to_vec();
            let bytes = array.data_type().bit_width() / 8;
            let width = *load.block_shape().last()?;
            if input.access() != KernelParameterAccess::ReadOnly
                || input.mapping().block_shape() != shape
                || !input.mapping().has_complete_tiles(call.grid(), &shape)
                || shape.iter().any(|&extent| extent == 0 || extent > i32::MAX as usize)
                || width > *shape.last()?
                || shape.iter().skip(1).try_fold(bytes, |size, &extent| size.checked_mul(extent))? >= 1 << 40
                || !(shape.last()? * bytes).is_multiple_of(16)
                || validate_tma_type(&self.storage[stored(atom)?].1).is_err()
                || !starts[indices.last()?.index()]?.is_multiple_of(16 / bytes)
            {
                return None;
            }

            Some((parameter, shape, indices, width, load.block_shape()))
        };

        let mut transfers = Transfers::default();
        let mut images = Vec::new();
        let mut first_row = 0;
        for (index, instruction) in instructions.iter().enumerate() {
            if transfers.loads.len() >= capacity {
                break;
            }

            // Moving a row read to the concatenation must not move it across a trace event or another
            // extension whose ordering is observable.
            if matches!(instruction.operation(), KernelOperation::Extension(_)) {
                first_row = index + 1;
                continue;
            }

            let [output] = instruction.outputs() else { continue };
            let Some(buffer) = stored(*output) else { continue };
            let (parameter, shape, indices, window) = match instruction.operation() {
                KernelOperation::TileLoad(load) if (3..=5).contains(&load.block_shape().len()) => {
                    let Some((parameter, shape, indices, width, block)) = tile(*output) else { continue };
                    let spatial = shape.len() - 2;
                    let pixels = block[spatial];

                    // An im2col transfer advances into the next row at the image edge. A rectangular tile
                    // pads there instead, so prove that a run of pixels stays inside a single row.
                    if block[..spatial].iter().any(|&extent| extent != 1)
                        || pixels > 1
                            && !starts[indices[spatial].index()]
                                .and_then(|start| start.constant_value())
                                .is_some_and(|first| first.saturating_add(pixels) <= shape[spatial])
                    {
                        continue;
                    }
                    (parameter, shape, indices.to_vec(), TmaWindow::Image([pixels, width]))
                }
                KernelOperation::Portable(operation) if gather => {
                    let rows = match operation {
                        ArrayIrOperation::Array(ArrayOperation::Concatenate(concat)) if concat.axis() == 0 => {
                            instruction.inputs()
                        }
                        ArrayIrOperation::Concatenate(concat) if concat.axis() == 0 => {
                            instruction.inputs().split_last().unwrap().1
                        }
                        _ => continue,
                    };

                    if rows.is_empty() || !rows.len().is_multiple_of(4) {
                        continue;
                    }

                    let Some((parameter, shape, first, width, [1, _])) = tile(rows[0]) else { continue };

                    // Each group starts a separate tensor transfer, so every destination needs the same
                    // 128-byte alignment as the first one.
                    let bytes = self.storage[buffer].1.data_type().bit_width() / 8;
                    if rows.len() > 4 && !(4 * width * bytes).is_multiple_of(128) {
                        continue;
                    }

                    let Some(column) = starts[first[1].index()].and_then(|start| start.constant_value()) else {
                        continue;
                    };

                    let indices = rows
                        .iter()
                        .map(|&row| {
                            let (input, _, indices, columns, [1, _]) = tile(row)? else { return None };
                            (uses[row.index()] == 1
                                && producers.get(row)? >= first_row
                                && input == parameter
                                && columns == width
                                && starts[indices[1].index()]?.constant_value()? == column)
                                .then_some(indices[0])
                        })
                        .collect::<Option<Vec<_>>>();

                    let Some(mut indices) = indices else { continue };

                    if validate_tma_type(&self.storage[buffer].1).is_err() {
                        continue;
                    }

                    indices.push(first[1]);
                    transfers.rows.extend(rows.iter().map(|&row| ValueId::new(entry.id(), row)));

                    (parameter, shape, indices, TmaWindow::Gather(width))
                }
                _ => continue,
            };

            let owner = ValueId::new(entry.id(), *output);
            let instruction = InstructionId::new(entry.id(), index);
            let transfer = Transfer { instruction, parameter, window, indices, shape };
            if matches!(window, TmaWindow::Image(_)) {
                if images.len() < capacity {
                    images.push((owner, transfer));
                }
            } else {
                transfers.loads.insert(owner, transfer);
            }
        }

        // A gather replaces the storage of its rows. Give it priority over an image when descriptors
        // are scarce, and retry without the image alignments if the two kinds do not fit together.
        let gathers = transfers.loads.len();
        transfers.loads.extend(images.into_iter().take(capacity - gathers));
        if transfers.loads.is_empty() {
            return Ok(false);
        }

        let counter = ArrayType::scalar(DataType::U64);
        let allocate = |transfers: &Transfers| {
            let mut buffers = self
                .storage
                .iter()
                .zip(buffers)
                .filter(|((owner, _), _)| !transfers.rows.contains(owner))
                .map(|((owner, _), (array, alignment))| {
                    (array.clone(), if transfers.loads.contains_key(owner) { 128 } else { *alignment })
                })
                .collect::<Vec<_>>();
            buffers.extend(std::iter::repeat_n((counter.clone(), 16), transfers.loads.len()));
            SharedMemory::new(buffers, maximum)
        };

        let layout = match allocate(&transfers) {
            Err(Error::SharedMemory { .. }) if gathers > 0 && gathers < transfers.loads.len() => {
                transfers.loads.retain(|_, transfer| matches!(transfer.window, TmaWindow::Gather(_)));
                allocate(&transfers)?
            }
            result => result?,
        };

        self.shared_memory = layout;
        self.storage.retain(|(owner, _)| !transfers.rows.contains(owner));
        let barriers = transfers.loads.values().map(|transfer| (transfer.instruction, vec![counter.clone()]));
        self.instruction_scratch.extend(barriers);
        self.transfers = transfers;

        Ok(true)
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Issues the transfer that produces `output`, with all rows against one byte count, and waits for it in every
    /// thread. The caller must have [initialized](Self::initialize_copies) its transaction barrier at the start of the
    /// program and [retires](Self::retire_copies) it before reuse or cluster exit. `source` is the parameter that
    /// the transfer reads, and `values` are the lowered values of the entry region.
    pub(super) fn transfer(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        transfer: &Transfer,
        source: &Buffer<'c, 't>,
        values: &[Option<Lowered<'c, 't>>],
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let owner = output.owner;
        let barrier = self.shared_pointer(block, self.instruction_scratch[&transfer.instruction][0])?;
        let descriptor = self.tma_descriptors[&(owner, transfer.window)];
        self.record_access(source, ReferenceAccessMode::Read);
        self.copy_destinations.insert(owner);

        let shape = shape(&output.r#type)?;
        let bytes = output.r#type.data_type().bit_width() / 8;
        let total = element_count(&shape) * bytes;
        let arrival = SynchronizationEvent::ArriveExpectTransaction { barrier: owner, bytes: total };
        self.record_synchronization(None, 0, arrival)?;

        // A gather can select a row several times, so the record contains one copy for each row. An image window has a
        // single batch. The parameter is read-only, so any selection of the same shape represents the source.
        let selection = |row| {
            let mut axes = shape.iter().map(|&extent| ArraySliceAxis::new(0, extent, 1)).collect::<Vec<_>>();
            axes[0] = ArraySliceAxis::new(row, 1, 1);
            ArrayReferenceTransform::Slice { axes }
        };

        for row in 0..shape[0] {
            let (source, destination) = ((source.owner, selection(0)), (owner, selection(row)));
            let event = SynchronizationEvent::TmaCopy { barrier: owner, source, destination };
            self.record_synchronization(None, 0, event)?;
        }

        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            let location = lowering.location;
            let word = lowering.mlir_context.signless_integer_type(32);
            let expected = lowering.integer(body, 32, total as u64)?;
            lowering.expect_transfer(body, barrier, expected)?;

            // A dimension can be wider than a signed tensor coordinate. Clamp completely masked positions
            // to the first invalid element before narrowing so they cannot wrap back into the input.
            let coordinate = |body: &mut DetachedBlock<'c, 't>, atom: AtomId, extent| {
                let value = values[atom.index()].as_ref().unwrap().dimension();
                let end = lowering.index(body, extent)?;
                let index = append(body, arith::minui(value, end, location)?)?;
                append(body, arith::index_castui(index, word, location)?)
            };
            let shape = &transfer.shape;
            match transfer.window {
                TmaWindow::Image(_) => {
                    let mut coordinates = transfer
                        .indices
                        .iter()
                        .zip(shape)
                        .rev()
                        .map(|(&atom, &extent)| coordinate(body, atom, extent))
                        .collect::<Result<Vec<_>, _>>()?;
                    // The base pixel must be inside the spatial bounding box even for a padded read.
                    // Move an invalid pixel to the first row of an out-of-bounds batch for zero fill.
                    let (batch, pixels) = coordinates.split_last_mut().unwrap();
                    let end = lowering.integer(body, 32, shape[0] as u64)?;
                    let zero = lowering.integer(body, 32, 0)?;
                    for (pixel, &extent) in pixels.iter_mut().skip(1).rev().zip(&shape[1..]) {
                        let limit = lowering.integer(body, 32, extent as u64)?;
                        let predicate = arith::IntegerComparisonPredicate::Equal;
                        let padded = append(body, arith::cmpi(*pixel, limit, predicate, location)?)?;
                        *batch = append(body, arith::select(padded, end, *batch, location)?)?;
                        *pixel = append(body, arith::select(padded, zero, *pixel, location)?)?;
                    }
                    let destination = lowering.shared_pointer(body, output.memref())?;
                    lowering.issue_tma(body, descriptor, &coordinates, destination, barrier, TmaLoad::Image)?;
                }
                TmaWindow::Gather(width) => {
                    let (&column, rows) = transfer.indices.split_last().unwrap();
                    let column = coordinate(body, column, shape[1])?;
                    let base = lowering.shared_address(body, output.memref())?;
                    for (index, group) in rows.as_chunks::<4>().0.iter().enumerate() {
                        let mut coordinates = vec![column];
                        for &row in group {
                            coordinates.push(coordinate(body, row, shape[0])?);
                        }
                        let offset = lowering.integer(body, 64, (index * 4 * width * bytes) as u64)?;
                        let address = append(body, arith::addi(base, offset, location)?)?;
                        let destination = lowering.shared_pointer_at(body, address)?;
                        lowering.issue_tma(body, descriptor, &coordinates, destination, barrier, TmaLoad::Gather)?;
                    }
                }
                TmaWindow::Whole
                | TmaWindow::Rows(_)
                | TmaWindow::Swizzled(_)
                | TmaWindow::Interleaved(_)
                | TmaWindow::Folded { .. }
                | TmaWindow::PackedRows { .. } => {
                    unreachable!()
                }
            }

            Ok(())
        })?;

        self.wait(block, CopyToken::Tma { barrier, owner })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::num::NonZeroU32;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Concatenate, ConvertElementType, DimensionToScalar, ReferenceRead, ReferenceWrite, RegionId, Reshape,
        Tracer,
    };
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration,
        KernelContextExtension, KernelDefinition, KernelParameter, KernelSchedule, MappingExpression, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Block, Context as MlirContext, Module, Operation, Type, Value, ValueRef};

    #[cfg(feature = "xla")]
    use ryft_core::Array;
    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::lowering::tests::{assert_serializes, evaluate, integer_constant, lowering};
    use crate::kernels::gpu::lowering::{Storage, module};
    use crate::kernels::gpu::synchronization::CtaSynchronization;
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, DEFAULT_SHARED_MEMORY_BYTES, GpuOperation, Launch, Options, trace_event};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, run_gpu_kernel};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Adds one after either a horizontal run of `count` pixels or `count` independently selected rows.
    fn definition(image: bool, padding: f32, [count, width]: [usize; 2]) -> KernelDefinition<GpuOperation> {
        let shape = if image { vec![2, 4, 8, width] } else { vec![16, width] };
        let parameters = [
            (ArrayType::new_static(DataType::F32, shape), KernelParameterAccess::ReadOnly),
            (ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F32, [count, width]), KernelParameterAccess::WriteOnly),
        ]
        .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let [input, index, output] = references.as_slice() else { unreachable!() };
            let context = input.context();
            let zero = context.scalar::<u32>(0)?;
            let row = index.read()?;
            let tile = if image {
                let indices = [zero.clone(), row, zero.clone(), zero];
                context.tile_load(input, [1, 1, count, width], &indices, Some(padding))?.reshape([count, width])?
            } else {
                let mut rows = Vec::new();
                for selected in [None, Some(1), None, Some(16), Some(2), Some(7), None, Some(0)].iter().take(count) {
                    let index = selected.map_or(Ok(row.clone()), |index| context.scalar::<u32>(index))?;
                    rows.push(context.tile_load(input, [1, width], &[index, zero.clone()], Some(padding))?);
                }
                Tracer::concatenate(&rows, 0)?
            };
            output.write(&tile.add(&context.full([count, width], 1f32)?)?)
        })
        .unwrap()
    }

    /// Adds a run of four pixels to four rows of a table in each step of a sequential grid.
    fn steps() -> KernelDefinition<GpuOperation> {
        let output = ParameterWindow::BlockIndices {
            block_shape: vec![4, 32],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
        };

        let tile = |shape: &[usize]| ArrayType::new_static(DataType::F32, shape.to_vec());
        let parameters = vec![
            (tile(&[2, 4, 8, 32]), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
            (tile(&[16, 32]), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
            (tile(&[8, 32]), KernelParameterAccess::WriteOnly, output),
        ];
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        KernelDefinition::trace(call, |(references, coordinates)| {
            let [image, table, output] = references.as_slice() else { unreachable!() };
            let context = image.context();
            let zero = context.scalar::<u32>(0)?;
            let step = coordinates[0].to_scalar()?.convert_element_type(DataType::U32)?;
            let indices = [zero.clone(), step.clone(), zero.clone(), zero.clone()];
            let pixels = context.tile_load(image, [1, 1, 4, 32], &indices, Some(0.0f32))?;
            let mut rows = Vec::new();
            for offset in [2, 7, 0, 15] {
                let row = step.add(&context.scalar::<u32>(offset)?)?;
                rows.push(context.tile_load(table, [1, 32], &[row, zero.clone()], Some(0.0f32))?);
            }

            output.write(&pixels.reshape([4, 32])?.add(&Tracer::concatenate(&rows, 0)?)?)
        })
        .unwrap()
    }

    /// Returns the row index that every thread of [`definition`] reads from its scalar parameter.
    fn row_index<'o, 'c, 't>(module: &'o Module<'c, 't>) -> ValueRef<'o, 'c, 't> {
        let word = module.context().signless_integer_type(32).as_ref();
        let load = operations(module)
            .into_iter()
            .find(|operation| {
                operation.name().as_str() == Ok("memref.load") && operation.result(0).unwrap().r#type().unwrap() == word
            })
            .unwrap();
        load.parent_operation().unwrap().unwrap().result(0).unwrap().as_ref()
    }

    #[test]
    fn test_plan_transfers() {
        for (image, target, padding, native) in [
            (true, Target::new(9, 0).unwrap(), 0.0, true),
            (true, Target::new(10, 0).unwrap(), -0.0, false),
            (false, Target::new(9, 0).unwrap(), 0.0, false),
            (false, Target::new(10, 0).unwrap().with_ptx_version(8, 5), 0.0, false),
            (false, Target::new(10, 0).unwrap(), 0.0, true),
            (false, Target::new(10, 0).unwrap(), 1.0, false),
        ] {
            let definition = definition(image, padding, [4, 32]);
            let kernel = definition.verify().unwrap();
            let options = Options::default().with_tma(true);
            let schedule = KernelSchedule::new();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(plan.transfers.loads.len(), usize::from(native), "image = {image}, padding = {padding}");
            assert_eq!(plan.transfers.rows.len(), if native && !image { 4 } else { 0 });
            if native {
                // The row stays in a register. The reshape, constant broadcast and addition feed the final store.
                assert_eq!(plan.storage.iter().filter(|(_, array)| array.rank() > 0).count(), 1);
                assert_eq!(plan.launch.threads_per_block(), 128);
                assert_eq!(plan.scalar_loads.len(), 1);
                assert!(!plan.storage.iter().any(|(value, _)| plan.scalar_loads.contains(value)));
            }

            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.require_applied("tma").is_ok(), native);

            let context = MlirContext::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let text = module.to_string();
            assert_eq!(text.contains("mosaic_gpu_init_tma_im2col_desc"), native && image);
            assert_eq!(text.contains("tile_gather4"), native && !image);
            assert_serializes(&module);
        }
    }

    /// Reads a pixel and four rows. A trace event can separate the row reads from their concatenation.
    fn gather(trace: bool) -> KernelDefinition<GpuOperation> {
        let parameters = [
            (ArrayType::new_static(DataType::F32, [1, 1, 4]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F32, [4, 4]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::U64, [3]), KernelParameterAccess::ReadWrite),
            (ArrayType::new_static(DataType::F32, [1, 1, 4]), KernelParameterAccess::WriteOnly),
            (ArrayType::new_static(DataType::F32, [4, 4]), KernelParameterAccess::WriteOnly),
        ]
        .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let [image, table, log, first, second] = references.as_slice() else { unreachable!() };
            let context = image.context();
            let zero = context.scalar::<u32>(0)?;
            let pixel =
                context.tile_load(image, [1, 1, 4], &[zero.clone(), zero.clone(), zero.clone()], Some(0.0f32))?;
            let mut rows = Vec::new();
            for index in [2, 3, 0, 1] {
                rows.push(context.tile_load(
                    table,
                    [1, 4],
                    &[context.scalar::<u32>(index)?, zero.clone()],
                    Some(0.0f32),
                )?);
            }

            if trace {
                trace_event(log, 1)?;
            }
            first.write(&pixel)?;
            second.write(&Tracer::concatenate(&rows, 0)?)
        })
        .unwrap()
    }

    #[test]
    fn test_plan_transfers_gather_scratch_limit() {
        let definition = gather(false);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.transfers.loads.len(), 2);

        // Two aligned destinations cost more than the budget. Keep the gather because it replaces the
        // individual rows. The pixel can use an ordinary load and only the barrier needs extra storage.
        let bytes = (4 + 4 * 4) * size_of::<f32>() + size_of::<u64>();
        let limit = schedule.with_maximum_scratch_bytes(bytes);
        let plan = Plan::new(&kernel, &target, &options, &limit).unwrap();
        assert_eq!(plan.shared_memory.bytes, bytes);
        assert_eq!(plan.transfers.rows.len(), 4);
        assert_eq!(plan.transfers.loads.len(), 1);

        let smaller = schedule.with_maximum_scratch_bytes(bytes - 1);
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &smaller),
            Err(Error::SharedMemory { required, .. }) if required == bytes,
        ));
    }

    #[test]
    fn test_plan_transfers_trace_event() {
        let definition = gather(true);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_tma(true);
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();

        // A gather at the concatenation would move all four reads past the timestamp.
        assert!(plan.transfers.rows.is_empty());
    }

    #[test]
    fn test_plan_transfers_image_windows() {
        // A window with more channels than the image keeps the ordinary load.
        for (width, expected) in [(32, vec![TmaWindow::Image([1, 32])]), (48, vec![])] {
            let parameters = [
                (ArrayType::new_static(DataType::F32, [2, 4, 8, 32]), KernelParameterAccess::ReadOnly),
                (ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::F32, [width]), KernelParameterAccess::WriteOnly),
            ]
            .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let [input, index, output] = references.as_slice() else { unreachable!() };
                let context = input.context();
                let image = context.image_windows(input, [2, 2], [(1, 0), (0, 1)])?;
                let zero = context.scalar::<u32>(0)?;
                output.write(&image.load(&index.read()?, [&zero, &zero], &zero, width)?)
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let target = Target::new(9, 0).unwrap();
            let options = Options::default().with_tma(true);
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
            let windows = plan.transfers.loads.values().map(|transfer| transfer.window).collect::<Vec<_>>();
            assert_eq!(windows, expected);
        }
    }

    #[test]
    fn test_plan_transfers_scratch_limit() {
        /// Only the image transfer is optional. The row always needs a tensor map.
        #[kernel(crate = "ryft_kernels")]
        fn copy(
            #[input(data_type = F32, rank = 1)] row: &Array,
            #[input(data_type = F32, rank = 3)] image: &Array,
            #[output(data_type = F32, shape = [32])] saved: &mut Array,
            #[output(data_type = F32, shape = [1, 1, 32])] pixel: &mut Array,
        ) {
            let scratch = scratch_aligned::<f32>([32], 16);
            row.copy_to(scratch).wait();
            saved.store(scratch.load());
            let pixels = image.tiles([1, 1, 32]).pad(0.0);
            pixel.store(pixels.load([0u32, 1u32, 0u32]));
        }

        let row = ArrayType::new_static(DataType::F32, [32]);
        let image = ArrayType::new_static(DataType::F32, [2, 4, 32]);
        let definition = copy::definition(&row, &image).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default().with_tma(true);
        let native = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(native.transfers.loads.len(), 1);
        let limit = schedule.with_maximum_scratch_bytes(native.shared_memory.bytes - 1);
        let fallback = Plan::new(&kernel, &target, &options, &limit).unwrap();
        assert!(fallback.transfers.loads.is_empty());

        let key = |schedule| {
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            report.require_applied("tma").unwrap();
            Compiler.code_generation_key(&target, &options, &report).unwrap()
        };
        assert_ne!(key(schedule), key(limit));
    }

    #[test]
    fn test_lowering_transfer() {
        let definition = definition(true, 0.0, [4, 32]);
        let kernel = definition.verify().unwrap();
        let context = MlirContext::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_tma(true);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let [charge] = named_operations(&module, "nvvm.mbarrier.arrive.expect_tx");
        assert_eq!(integer_constant(charge.operand_value(1).unwrap()), 4 * 32 * 4);
        let row = row_index(&module);
        let [copy] = named_operations(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");

        // The coordinates are the channel, column, row and batch. A row outside of the image selects the first row of a
        // batch outside of the image, because the base pixel must stay inside the spatial bounding box.
        for (index, expected) in [
            (0, [0, 0, 0, 0]),
            (1, [0, 0, 1, 0]),
            (3, [0, 0, 3, 0]),
            (4, [0, 0, 0, 2]),
            (u32::MAX as usize, [0, 0, 0, 2]),
        ] {
            let coordinates = [2, 3, 4, 5].map(|i| evaluate(copy.operand_value(i).unwrap(), vec![(row, index)]));
            assert_eq!(coordinates, expected);
        }
    }

    #[test]
    fn test_lowering_transfer_events() {
        // Gathers four rows of a table and reads the result in every thread.
        let table = ArrayType::new_static(DataType::F32, [16, 4]);
        let rows = ArrayType::new_static(DataType::F32, [4, 4]);
        let shared = vec![(rows.clone(), 128), (ArrayType::scalar(DataType::U64), 16)];
        let shared = SharedMemory::new(shared, DEFAULT_SHARED_MEMORY_BYTES).unwrap();
        let window = TmaWindow::Gather(4);
        let mlir_context = MlirContext::new();
        let module = module::build(
            &mlir_context,
            &Target::new(10, 0).unwrap(),
            Launch::new(32).unwrap(),
            "gather",
            &[(0, table.clone())],
            &shared,
            &[(0, window)],
            [1, 1, 1],
            |block, globals, shared, descriptors| {
                let [source, output] = [0, 1].map(|index| ValueId::new(RegionId::new(0), AtomId::new(index)));
                let instruction = InstructionId::new(RegionId::new(0), 0);
                let storage = HashMap::from([(source, table.clone()), (output, rows.clone())]);
                let mut lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                lowering.synchronization = vec![CtaSynchronization::new(NonZeroU32::new(32).unwrap(), storage)?];
                lowering.instruction_scratch.insert(instruction, vec![shared[1]]);
                lowering.tma_descriptors.insert((output, window), descriptors[0]);

                // All rows and the column start at the first element.
                let index = lowering.index(block, 0)?;
                let input = Buffer { owner: source, storage: Storage::Global(globals[0]), r#type: table.clone() };
                let values = [Some(Lowered::Dimension(index))];
                let indices = vec![AtomId::new(0); 5];
                let transfer = Transfer { instruction, parameter: 0, window, indices, shape: vec![16, 4] };
                let result = Buffer { owner: output, storage: Storage::Shared(shared[0]), r#type: rows.clone() };
                lowering.initialize_copies(block, &[(output, shared[1])])?;
                lowering.transfer(block, &transfer, &input, &values, &result)?;
                lowering.load(block, &result, index)?;
                lowering.block_barrier(block)?;
                lowering.retire_copies(block)?;

                // The replay sees the rows, the wait of every thread and the reads that rely on it.
                let row = |start| {
                    let axes = vec![ArraySliceAxis::new(start, 1, 1), ArraySliceAxis::new(0, 4, 1)];
                    ArrayReferenceTransform::Slice { axes }
                };
                let copy = |index| {
                    let (source, destination) = ((source, row(0)), (output, row(index)));
                    SynchronizationEvent::TmaCopy { barrier: output, source, destination }
                };
                let axes = vec![ArraySliceAxis::new(0, 4, 1); 2];
                let transform = ArrayReferenceTransform::Slice { axes };
                assert_eq!(
                    lowering.synchronization[0].events().cloned().collect::<Vec<_>>(),
                    [
                        SynchronizationEvent::InitializeBarrier { barrier: output, arrival_count: 1 },
                        SynchronizationEvent::Barrier { site: 0 },
                        SynchronizationEvent::ArriveExpectTransaction { barrier: output, bytes: 64 },
                        copy(0),
                        copy(1),
                        copy(2),
                        copy(3),
                        SynchronizationEvent::WaitBarrier { barrier: output, generation: 0 },
                        SynchronizationEvent::Access { value: output, transform, mode: ReferenceAccessMode::Read },
                        SynchronizationEvent::Barrier { site: 1 },
                        SynchronizationEvent::InvalidateBarrier { barrier: output },
                    ],
                );
                assert!(lowering.synchronization[0].simulate().is_ok());
                Ok(())
            },
        )
        .unwrap();
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_transfer_sequence() {
        // One join at the start of a step publishes the barriers of both transfers. Every thread waits for them, and
        // the first one retires their barriers after the last join, before the next step initializes them again.
        let definition = steps();
        let kernel = definition.verify().unwrap();
        let context = MlirContext::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_tma(true);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let mut events = Vec::new();
        let mut barriers = Vec::new();
        for operation in operations(&module) {
            let event = match operation.name().as_str().unwrap() {
                "nvvm.mbarrier.init" => "initialize",
                "nvvm.mbarrier.arrive.expect_tx" => "charge",
                "nvvm.cp.async.bulk.tensor.shared.cluster.global" => "issue",
                "nvvm.mbarrier.try_wait.parity" => {
                    // Only the loop over the steps contains the wait, so no branch restricts the threads.
                    let parent = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(parent.name().as_str(), Ok("scf.for"));
                    "wait"
                }
                "nvvm.mbarrier.inval" => "invalidate",
                "gpu.barrier" => "join",
                "memref.store" if events.last() != Some(&"store") => "store",
                _ => continue,
            };

            events.push(event);
            if matches!(event, "initialize" | "charge" | "wait" | "invalidate") {
                barriers.push(evaluate(operation.operand_value(0).unwrap(), vec![]));
            }
        }

        // The write of the output ends with a join of its own.
        assert_eq!(
            events,
            [
                "initialize",
                "initialize",
                "join",
                "charge",
                "issue",
                "wait",
                "charge",
                "issue",
                "wait",
                "store",
                "join",
                "join",
                "invalidate",
                "invalidate",
            ],
        );

        // Both barriers have their own address.
        let [first, second] = [barriers[0], barriers[1]];
        assert_ne!(first, second);
        assert_eq!(barriers, [first, second, first, first, second, second, first, second]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_transfer_gather_groups() {
        let context = MlirContext::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new();
        let wide = definition(false, 0.0, [8, 32]);
        let module = Compiler.module(&context, &wide.verify().unwrap(), &target, &options, &schedule).unwrap();

        // The block exits after this grid step. It never reuses the transaction barrier.
        let [] = named_operations(&module, "nvvm.mbarrier.inval");

        // Both groups share one byte count. The second one starts after the four rows of the first one.
        let [charge] = named_operations(&module, "nvvm.mbarrier.arrive.expect_tx");
        assert_eq!(integer_constant(charge.operand_value(1).unwrap()), 8 * 32 * 4);
        let row = row_index(&module);
        let copies = named_operations::<2>(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        let [first, second] = copies.map(|copy| evaluate(copy.operand_value(0).unwrap(), vec![]));
        assert_eq!(second - first, 512);

        // The common column precedes the four rows. A row outside of the table stops at its first invalid row.
        for (index, selected) in [(5, 5), (15, 15), (16, 16), (u32::MAX as usize, 16)] {
            let coordinates = copies.map(|copy| {
                [2, 3, 4, 5, 6].map(|input| evaluate(copy.operand_value(input).unwrap(), vec![(row, index)]))
            });
            assert_eq!(coordinates, [[0, selected, 1, selected, 16], [0, 2, 7, selected, 0]]);
        }
        assert_serializes(&module);

        // Four rows of 16 bytes would start the second group at an unaligned address.
        let narrow = definition(false, 0.0, [8, 4]);
        let plan = Plan::new(&narrow.verify().unwrap(), &target, &options, &schedule).unwrap();
        assert!(plan.transfers.rows.is_empty());
        let single = definition(false, 0.0, [4, 4]);
        let plan = Plan::new(&single.verify().unwrap(), &target, &options, &schedule).unwrap();
        assert_eq!(plan.transfers.rows.len(), 4);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_transfer_gpu() {
        let session = gpu_session();
        let array = |shape: &[usize]| {
            let elements = (0..shape.iter().product::<usize>()).map(|i| i as f32).collect();
            Array::vector(elements).unwrap().reshape(shape.to_vec()).unwrap()
        };
        let mut cases = vec![(steps(), [array(&[2, 4, 8, 32]), array(&[16, 32])])];
        for (image, count, row) in [(false, 4, 5u32), (false, 8, 5), (true, 4, 1), (true, 4, 4)] {
            let input = if image { array(&[2, 4, 8, 32]) } else { array(&[16, 32]) };
            cases.push((definition(image, 0.0, [count, 32]), [input, Array::scalar(row).unwrap()]));
        }

        for (definition, inputs) in cases {
            let expected = definition.interpret(inputs.to_vec(), 1).unwrap();
            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                Target::new(10, 0).unwrap(),
                Options::default().with_tma(true),
                KernelSchedule::new(),
                MosaicGpuCustomCallAdapter,
                1,
            )
            .unwrap();
            let actual = run_gpu_kernel(&session, &definition, binding, &inputs);
            assert_eq!(actual, expected[0].logical_bytes());
        }
    }
}
