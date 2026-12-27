//! Native loads for channels-last images and independently indexed rows.
//!
//! A tile already carries the coordinates and padding of the read. An image transfer consumes them directly.
//! A gather combines four rows at a time and writes them in concatenation order, even when indices repeat.
//! Both forms share one transaction barrier. A block finishes the transfer before publishing the array, so
//! its consumers need no knowledge of the transfer or the layout of the source.

use std::collections::{BTreeMap, HashSet};

use ryft_core::{
    ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayType, AtomId, DataType, InstructionId, Typed, ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::dialects::{arith, nvvm};
use ryft_mlir::{Block, DetachedBlock};

use crate::kernels::gpu::lowering::memory::{TmaLoad, descriptor_capacity, validate_tma_type};
use crate::kernels::gpu::lowering::module::TmaWindow;
use crate::kernels::gpu::lowering::validation::atom_use_counts;
use crate::kernels::gpu::lowering::{
    Buffer, EntrySchedule, Lowered, Lowering, Participants, Plan, SharedMemory, append, pipeline,
};
use crate::kernels::gpu::{Error, Target};

/// Loads and the single-use rows they subsume, keyed by the result of each instruction.
#[derive(Default)]
pub(super) struct Transfers {
    /// Native transfer that produces each result, either an image window or a concatenation of gathered rows.
    pub(super) loads: BTreeMap<ValueId, Transfer>,

    /// Row loads that a gather subsumes, so they need neither storage nor a copy of their own.
    pub(super) rows: HashSet<ValueId>,
}

/// A tensor map window and the coordinates of its origin in logical axis order. For a gather the last
/// coordinate is the common column and the preceding coordinates select one row each.
pub(super) struct Transfer {
    /// Position of the read-only kernel parameter that the transfer reads.
    pub(super) parameter: usize,

    /// Kind and extents of the window, which select the tensor map descriptor.
    pub(super) window: TmaWindow,

    /// Run-time coordinates of the origin of the window.
    indices: Vec<AtomId>,

    /// Shape of the whole parameter, used to keep masked coordinates out of bounds.
    shape: Vec<usize>,

    /// Instruction whose scratch storage holds the transaction barrier of the transfer.
    barrier: InstructionId,
}

impl Plan {
    /// Returns the instruction selected for a tile load, including rows issued by their concatenation.
    pub(crate) fn tile_transfer(&self, output: ValueId) -> Option<&'static str> {
        if self.transfers.rows.contains(&output) {
            Some("cp.async.bulk.tensor.tile::gather4")
        } else if self.transfers.loads.contains_key(&output) {
            Some("cp.async.bulk.tensor.im2col")
        } else {
            None
        }
    }

    /// Tries the native layout before charging the ordinary row buffers against the budget. Only a flat entry
    /// with no other scratch can renumber its buffers. Reserve the descriptor of a pending bulk reduction too.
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
        // the logical coordinates are exactly the coordinates expected by the host descriptor.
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
        let mut barrier = None;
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

            let barrier = *barrier.get_or_insert(InstructionId::new(entry.id(), index));
            let owner = ValueId::new(entry.id(), *output);
            let transfer = Transfer { parameter, window, indices, shape, barrier };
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
        let Some(barrier) = barrier else { return Ok(false) };
        let gathers = transfers.loads.len();
        transfers.loads.extend(images.into_iter().take(capacity - gathers));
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
            buffers.push((counter.clone(), 16));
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
        self.instruction_scratch.push((barrier, vec![counter]));
        self.transfers = transfers;

        Ok(true)
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Issues all rows against one byte count. Only the issuer waits and invalidates the barrier. The block
    /// join publishes the result and retires the counter before another transfer can initialize it.
    pub(super) fn transfer(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        transfer: &Transfer,
        values: &[Option<Lowered<'c, 't>>],
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let descriptor = self.tma_descriptors[&(output.owner, transfer.window)];
        let barrier = self.shared_pointer(block, self.instruction_scratch[&transfer.barrier][0])?;
        self.initialize_barrier(block, barrier)?;
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            let location = lowering.location;
            let word = lowering.mlir_context.signless_integer_type(32);
            let bytes = output.r#type.data_type().bit_width() / 8;
            let count = output.r#type.static_shape().unwrap().dimensions().iter().product::<usize>();
            let expected = lowering.integer(body, 32, (count * bytes) as u64)?;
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
                _ => unreachable!(),
            }

            let phase = lowering.integer(body, 32, 0)?;
            lowering.await_transfer(body, barrier, phase)?;
            body.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, location)?)?;

            Ok(())
        })?;

        self.barrier(block)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Add, Concatenate, ReferenceRead, ReferenceWrite, Reshape, Tracer};
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration, KernelContextExtension,
        KernelDefinition, KernelParameter, KernelSchedule,
    };
    use ryft_macros::kernel;
    use ryft_mlir::Context as MlirContext;

    #[cfg(feature = "xla")]
    use ryft_core::Array;
    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::lowering::module;
    use crate::kernels::gpu::lowering::tests::assert_serializes;
    use crate::kernels::gpu::{Compiler, GpuOperation, Options};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, run_gpu_kernel};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Adds one after either a horizontal run of four pixels or four independently selected rows.
    fn definition(image: bool, padding: f32) -> KernelDefinition<GpuOperation> {
        let shape = if image { vec![2, 4, 8, 32] } else { vec![16, 32] };
        let parameters = [
            (ArrayType::new_static(DataType::F32, shape), KernelParameterAccess::ReadOnly),
            (ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F32, [4, 32]), KernelParameterAccess::WriteOnly),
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
                context.tile_load(input, [1, 1, 4, 32], &indices, Some(padding))?.reshape([4, 32])?
            } else {
                let mut rows = Vec::new();
                for index in [row.clone(), context.scalar::<u32>(1)?, row, context.scalar::<u32>(16)?] {
                    rows.push(context.tile_load(input, [1, 32], &[index, zero.clone()], Some(padding))?);
                }
                Tracer::concatenate(&rows, 0)?
            };
            output.write(&tile.add(&context.full([4, 32], 1f32)?)?)
        })
        .unwrap()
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
            let definition = definition(image, padding);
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
            let (module, ..) = module(&context, &kernel, &target, &options, &schedule).unwrap();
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
                crate::kernels::gpu::trace_event(log, 1)?;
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
        // A gather at the concatenation would move all four reads past the timestamp.
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_tma(true);
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
        assert!(plan.transfers.rows.is_empty());
    }

    #[test]
    fn test_plan_transfers_image_windows() {
        let parameters = [
            (ArrayType::new_static(DataType::F32, [2, 4, 8, 32]), KernelParameterAccess::ReadOnly),
            (ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F32, [32]), KernelParameterAccess::WriteOnly),
        ]
        .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let [input, index, output] = references.as_slice() else { unreachable!() };
            let context = input.context();
            let image = context.image_windows(input, [2, 2], [(1, 0), (0, 1)])?;
            let zero = context.scalar::<u32>(0)?;
            output.write(&image.load(&index.read()?, [&zero, &zero], &zero, 32)?)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_tma(true);
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let mut windows = plan.transfers.loads.values().map(|transfer| transfer.window);
        assert!(matches!(windows.next(), Some(TmaWindow::Image([1, 32]))));
        assert!(windows.next().is_none());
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

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_transfer_gpu() {
        let session = gpu_session();
        for (image, row) in [(false, 5u32), (true, 1), (true, 4)] {
            let definition = definition(image, 0.0);
            let shape = if image { vec![2, 4, 8, 32] } else { vec![16, 32] };
            let input = Array::vector((0..shape.iter().product::<usize>()).map(|i| i as f32).collect()).unwrap();
            let inputs = [input.reshape(shape).unwrap(), Array::scalar(row).unwrap()];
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
