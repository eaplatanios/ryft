//! Plans the tensor memory allocations of a kernel and checks the operations that access them.
//!
//! A kernel can allocate and use tensor memory explicitly with [`TmemOperation`]. This module decides how many columns
//! each of these allocations occupies, how it lays out block scales and which shared memory its operations need. In
//! `placement`, the compiler sizes the allocations of its own products from the columns that remain. Emission follows
//! both plans with the native instructions in [`tmem`].
//!
//! [`plan_tensor_allocations`] assigns the columns for the whole kernel. [`plan_tensor_memory`] then visits each
//! region, reserves the slots of its operations and checks their order. The documentation of each function lists its
//! exact requirements. Together they enforce the following rules:
//!
//!   - The live allocations of a block fit in 512 columns, unless a single exclusive allocation uses the additional
//!     columns of compute capability 10.7.
//!   - Physical widths never increase from one allocation to the next. Allocations that a loop or the grid repeats
//!     therefore need equal widths.
//!   - Only tensor memory operations use an allocation or a completion token, although a loop can carry an allocation.
//!   - A slice selects complete native units, and all participants compute the same index within its bounds.
//!   - An operation that synchronizes the block waits for the pending product or copy, unless it cannot access the
//!     result.

use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, AtomId, Concretizable, DataType,
    Instruction, InstructionId, Operation, ReferenceAccessOperation, ReferenceMemberType, RegionId, RegionRef, Typed,
    ValueId,
};
use ryft_kernels::{GridExecution, KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};

use crate::kernels::gpu::lowering::validation::{array_type, requires_barrier};
use crate::kernels::gpu::lowering::{MatrixPlan, arrays, pipeline, tmem};
use crate::kernels::gpu::operations::{GpuExtension, GpuOperation};
use crate::kernels::gpu::tmem::{Accumulation, TmemAccess, TmemOperation, sparse_shape};
use crate::kernels::gpu::{Error, Launch, Target};

/// Returns whether each block of the program owns only 64 rows of the tensor memory accumulator `atom`.
pub(super) fn half_rows<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    atom: AtomId,
    launch: Launch,
) -> bool {
    let r#type = region.atoms()[atom.index()].r#type();
    let rows = r#type.referent().and_then(|array| array.dimension(0).value());
    rows == Some(64 * launch.blocks_per_program() as usize)
}

/// Returns the tensor memory operation of an instruction with its optional column selections.
pub(super) fn tmem_instruction<Extension: GpuExtension>(
    instruction: &Instruction<KernelOperation<Extension>>,
) -> Option<TmemAccess> {
    let KernelOperation::Extension(extension) = instruction.operation() else { return None };
    let GpuOperation::Tmem(access) = extension.operation() else { return None };
    Some(access)
}

/// Returns the tensor memory operation only if it acts on whole allocations. Product pipelines derive the address
/// and width from the allocation and cannot substitute it for a slice.
pub(super) fn tmem_operation<Extension: GpuExtension>(
    instruction: &Instruction<KernelOperation<Extension>>,
) -> Option<TmemOperation> {
    tmem_instruction(instruction).filter(|access| !access.is_sliced()).map(TmemAccess::operation)
}

/// Checks the target against the product's input and scale formats. The right matrix is always an array, even
/// when the left matrix occupies selected columns in tensor memory. Packed matrices store two elements per byte.
/// A sparse product uses twice as many logical elements for each scale.
pub(super) fn validate_tmem_product<Extension: KernelExtension>(
    target: &Target,
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    inputs: &[AtomId],
    access: TmemAccess,
) -> Result<(), Error> {
    let operation = access.operation();
    let right = array_type(region, inputs[1]);
    tmem::admit_product(target, right.data_type())?;
    if operation.block_scaled() && right.data_type() == DataType::U8 {
        let scales = region.atoms()[inputs[2].index()].r#type();
        let scales = scales.referent().unwrap();
        let blocks = access
            .slice(2)
            .map_or_else(|| scales.dimension(1).value().unwrap(), |slice| usize::from(slice.columns()));
        let bytes = right.dimension(1).value().unwrap();
        if operation.sparse() {
            // A selector addresses a single element on compute capability 10.7 and a packed pair otherwise.
            let index = operation.destination_index() - 1;
            let metadata = region.atoms()[inputs[index].index()].r#type();
            let metadata = metadata.referent().unwrap();
            let positions = access
                .slice(index)
                .map_or_else(|| sparse_shape(metadata).unwrap()[1], |slice| usize::from(slice.columns()));
            let individual = target.compute_capability() == (10, 7);
            let required = if individual { 2 * bytes } else { bytes };
            if positions != required {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: if individual {
                        "sparse FP4 products on compute capability 10.7 require 2:4 selectors".to_owned()
                    } else {
                        "sparse FP4 products outside compute capability 10.7 require 4:8 selectors".to_owned()
                    },
                });
            }
        }

        let long = bytes / blocks == if operation.sparse() { 32 } else { 16 };
        if target.compute_capability() != (10, 7)
            && (scales.data_type() == DataType::F8E5M3FNU || scales.data_type() == DataType::F8E4M3FN && long)
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "packed matrix products with `F8E5M3FNU` scales or `F8E4M3FN` scales per 32 elements \
                         (64 for sparse products) require compute capability 10.7"
                    .to_owned(),
            });
        }
    }

    Ok(())
}

/// Assigns columns to the explicit tensor memory allocations and returns the first allocation still live at exit.
///
/// The walk enters each loop body at its point of use, so its local allocations count against the columns still live in
/// the enclosing region. The portable verifier checks initialization, reference identity and use after release. The
/// caller reports a missing release only after validating the remaining instructions.
///
/// One block repeats the entry region for each sequential grid step and, if `repeats_programs` is set, for each of its
/// programs. Every repetition returns from the last allocation to the first.
///
/// The following fields of [`MatrixPlan`] are updated:
///
///   - `columns` holds the physical width of each allocation and of every loop input or output that refers to it.
///     Emission allocates this many columns.
///   - `live_columns` holds the peak explicit width in each region for the compiler report.
///   - `partitioned` and `column_halves` already hold the scale inputs of the products that need these layouts. The
///     function adds the allocations behind them and all their loop aliases, so that every copy uses the same layout.
///   - `row_scales` holds the left scales that each thread can read from its own row, including their loop aliases.
///   - `packed` holds the allocations for left-hand side inputs, including their loop aliases.
///   - `placement` observes the peak and the widest allocation, which bound the columns left for compiler-managed
///     products.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the live allocations exceed 512 columns without a single exclusive allocation,
/// if their widths increase or differ across iterations, if the rows do not match the program or if a loop condition
/// reads an allocation. Operations outside of the entry region and loop bodies with a single caller return the same
/// error.
pub(super) fn plan_tensor_allocations<Extension: GpuExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    launch: Launch,
    repeats_programs: bool,
    uses: &[usize],
    counted_loops: &HashMap<InstructionId, (usize, Range<usize>)>,
    matrix: &mut MatrixPlan,
) -> Result<Option<InstructionId>, Error> {
    let entry = kernel.definition().body().entry_region_ref();
    let grid = kernel.definition().operation().grid();
    let repeated = repeats_programs
        || grid
            .axes()
            .iter()
            .zip(grid.static_extents().unwrap())
            .any(|(axis, extent)| axis.execution() == GridExecution::Sequential && extent > 1);

    // Resolve loop aliases before sizing scales. A product in a loop body can select a different physical
    // layout for an allocation in the entry region. Record only the boundaries that affect live columns.
    #[derive(Copy, Clone)]
    enum Event {
        /// An allocation by instruction `id`. `sequence` is the innermost enclosing loop body that runs more than
        /// once, if any.
        Allocate { id: InstructionId, value: ValueId, sequence: Option<RegionId> },

        /// The release of an allocation, named by the value that owns it.
        Release(ValueId),

        /// Entry into a loop body while allocations are live.
        Enter(RegionId),
    }

    let unsupported = |id, reason: &str| {
        let instruction = kernel.definition().body().instruction(id).unwrap();
        Error::Unsupported { operation: instruction.operation().name(), reason: reason.to_owned() }
            .at_instruction(id, instruction.provenance())
    };

    // Each pending entry holds a region, the next instruction to visit and the outermost region that repeats it.
    let mut events = Vec::new();
    let mut live = Vec::new();
    let mut aliases = HashMap::new();
    let mut regions = HashSet::new();
    let mut pending = vec![(entry, 0, repeated.then_some(entry.id()))];
    while let Some((region, start, sequence)) = pending.pop() {
        regions.insert(region.id());
        for (index, instruction) in region.instructions().iter().enumerate().skip(start) {
            let id = InstructionId::new(region.id(), index);
            let owner = |input, aliases: &HashMap<ValueId, ValueId>| {
                let value = ValueId::new(region.id(), input);
                aliases.get(&value).copied().unwrap_or(value)
            };

            if let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() {
                let condition = region.with_id(instruction.regions()[0])?;
                let body = region.with_id(instruction.regions()[1])?;
                if !live.is_empty() {
                    events.push(Event::Enter(body.id()));
                }

                let mut carried = HashSet::new();
                for (position, &input) in instruction.inputs().iter().enumerate() {
                    let allocation = owner(input, &aliases);
                    if !live.iter().any(|&(value, _)| value == allocation) {
                        continue;
                    }

                    if uses[body.id().index()] != 1 {
                        return Err(unsupported(id, "tensor memory carries require a loop body with a single caller"));
                    }

                    carried.insert(condition.input_ids()[position]);
                    aliases.insert(ValueId::new(body.id(), body.input_ids()[position]), allocation);
                    aliases.insert(ValueId::new(region.id(), instruction.outputs()[position]), allocation);
                }

                // The condition shares the same input list but must not access the allocation.
                if !carried.is_empty()
                    && condition
                        .instructions()
                        .iter()
                        .flat_map(Instruction::inputs)
                        .any(|input| carried.contains(input))
                {
                    return Err(unsupported(id, "loop conditions cannot access tensor memory"));
                }

                // Visit the body next and then resume this region after the loop.
                if uses[body.id().index()] == 1 {
                    let iterations =
                        counted_loops.get(&id).map_or(operation.iteration_bound().unwrap(), |(_, range)| range.len());
                    pending.push((region, index + 1, sequence));
                    pending.push((body, 0, sequence.or((iterations > 1).then_some(body.id()))));
                    break;
                }

                continue;
            }

            let Some(operation) = tmem_operation(instruction) else { continue };
            match operation {
                TmemOperation::Allocate { .. }
                | TmemOperation::AllocateInput { .. }
                | TmemOperation::AllocateScales { .. }
                | TmemOperation::AllocateSparseMetadata { .. } => {
                    let value = ValueId::new(region.id(), instruction.outputs()[0]);
                    if matches!(operation, TmemOperation::AllocateInput { .. }) {
                        matrix.packed.insert(value);
                    }

                    events.push(Event::Allocate { id, value, sequence });
                    live.push((value, id));
                }
                TmemOperation::Release => {
                    let allocation = owner(instruction.inputs()[0], &aliases);
                    if let Some(index) = live.iter().position(|&(value, _)| value == allocation) {
                        live.remove(index);
                        events.push(Event::Release(allocation));
                    }
                }
                TmemOperation::Copy
                | TmemOperation::CopyScales
                | TmemOperation::CopySparseMetadata
                | TmemOperation::Mma { .. }
                | TmemOperation::MmaSparse { .. }
                | TmemOperation::MmaSparseBlockScaled { .. }
                | TmemOperation::MmaBlockScaled { .. }
                | TmemOperation::MmaNvfp4 { .. }
                | TmemOperation::Commit
                | TmemOperation::Wait
                | TmemOperation::Load
                | TmemOperation::LoadReduce { .. }
                | TmemOperation::Store => {}
            }
        }
    }

    for (id, instruction) in entry.instructions_in_closure() {
        if !regions.contains(&id.region()) && (tmem_instruction(instruction).is_some() || matrix.placement.contains(id))
        {
            return Err(unsupported(
                id,
                "tensor memory operations require the entry region or a loop body with a single caller",
            ));
        }
    }

    if target.compute_capability() == (10, 7) && target.ptx_version().is_some_and(|version| version >= (9, 4)) {
        matrix.row_scales = row_scales(kernel, launch, &aliases);
    }

    // All aliases of a scale allocation use the same physical layout, even when copied before the loop.
    for scales in [&mut matrix.partitioned, &mut matrix.column_halves, &mut matrix.row_scales] {
        for (alias, owner) in &aliases {
            if scales.contains(alias) {
                scales.insert(*owner);
            }
        }

        for (alias, owner) in &aliases {
            if scales.contains(owner) {
                scales.insert(*alias);
            }
        }
    }

    // All allocations in one repeated sequence must have the same width, including across its back edge.
    let mut widths = HashMap::<RegionId, usize>::new();
    for &event in &events {
        let Event::Allocate { id, value, sequence } = event else { continue };
        let instruction = kernel.definition().body().instruction(id)?;
        let columns = match tmem_operation(instruction).unwrap() {
            TmemOperation::Allocate { rows, columns, data_type }
            | TmemOperation::AllocateInput { rows, columns, data_type } => {
                let input = matrix.packed.contains(&value);
                let blocks = launch.blocks_per_program();
                let halved = !input && u32::from(rows) == 64 * blocks;

                if u32::from(rows) != 128 * blocks && !halved {
                    return Err(unsupported(
                        id,
                        if input {
                            "tensor memory rows must equal 128 times the blocks per program"
                        } else {
                            "tensor memory accumulator rows must equal 64 or 128 times the blocks per program"
                        },
                    ));
                }

                if !input && blocks > 1 && !columns.is_multiple_of(32) {
                    return Err(unsupported(
                        id,
                        "tensor memory accumulators of two blocks require a multiple of 32 columns",
                    ));
                }

                // Only an exclusive allocation can address the final 64 columns. Managed products reserve
                // their columns for the entire launch, even outside the region that issues the product.
                if !input && columns > 512 {
                    if target.compute_capability() != (10, 7) || halved {
                        return Err(unsupported(
                            id,
                            "exclusive tensor memory requires compute capability 10.7 and 128 rows per block",
                        ));
                    }
                    if matrix.placement.has_products() {
                        return Err(unsupported(id, "exclusive tensor memory cannot coexist with managed products"));
                    }
                }

                // Two groups of 64 threads hold different halves of the output columns at the same address.
                let columns = usize::from(columns);
                tmem::allocation_width(if input {
                    columns * data_type.bit_width() / 32
                } else if halved {
                    columns / 2
                } else {
                    columns
                })
            }
            TmemOperation::AllocateScales { rows, blocks, .. } => matrix
                .scale_copy(value)
                .columns(usize::from(rows), usize::from(blocks))
                .map_err(|error| error.at_instruction(id, instruction.provenance()))?,
            TmemOperation::AllocateSparseMetadata { rows, contraction } => {
                if u32::from(rows) != 128 * launch.blocks_per_program() {
                    return Err(unsupported(id, "sparse metadata requires 128 rows per block"));
                }

                // Every 32 logical positions consume one column per block.
                tmem::allocation_width(usize::from(contraction / 32))
            }
            _ => unreachable!(),
        };

        matrix.columns.insert(value, columns);
        if !matrix.row_scales.is_empty()
            && let Some(sequence) = sequence
        {
            let width = widths.entry(sequence).or_default();
            *width = (*width).max(columns);
        }
    }

    // Native widths cannot increase even across releases. Pad a compact row layout only when a later allocation
    // or another member of its repeated sequence needs more columns. Padding does not change the scale stride.
    if !matrix.row_scales.is_empty() {
        let mut next = 0;
        for &event in events.iter().rev() {
            let Event::Allocate { value, sequence, .. } = event else { continue };
            let columns = matrix.columns.get_mut(&value).unwrap();
            if matrix.row_scales.contains(&value) {
                let repeated = sequence.map_or(0, |sequence| widths[&sequence]);
                *columns = (*columns).max(next).max(repeated).min(512);
            }
            next = *columns;
        }
    }

    let mut previous_columns = None;
    let mut allocated = 0;
    for event in events {
        let (id, value, sequence) = match event {
            Event::Enter(region) => {
                // Every caller of a shared body reports its own live columns, and the region keeps the peak.
                let peak = matrix.live_columns.entry(region).or_default();
                *peak = allocated.max(*peak);
                continue;
            }
            Event::Release(value) => {
                allocated -= matrix.columns[&value];
                continue;
            }
            Event::Allocate { id, value, sequence } => (id, value, sequence),
        };

        let columns = matrix.columns[&value];
        if let Some((previous, previous_sequence)) = previous_columns
            && (columns > previous || sequence.is_some() && sequence == previous_sequence && columns != previous)
        {
            return Err(unsupported(
                id,
                "tensor memory allocation widths must not increase across instructions or iterations",
            ));
        }

        previous_columns = Some((columns, sequence));
        allocated += columns;
        if allocated > 512 && !(allocated == columns && matches!(columns, 544 | 576)) {
            return Err(unsupported(id, "live tensor memory allocations exceed 512 columns per CTA"));
        }

        let peak = matrix.live_columns.entry(id.region()).or_default();
        *peak = (*peak).max(allocated);
        matrix.placement.observe(allocated, columns);
    }

    for (alias, owner) in aliases {
        if matrix.packed.contains(&owner) {
            matrix.packed.insert(alias);
        }

        matrix.columns.insert(alias, matrix.columns[&owner]);
    }

    Ok(live.first().map(|&(_, id)| id))
}

/// Finds left scales that can take one tensor memory row for each row of the product. Each block must supply 128 rows
/// of complete 16-byte groups. A use as right scales or a column selection anywhere in the lifetime requires the
/// ordinary layout, even if the allocation reaches that use through a loop.
fn row_scales<Extension: GpuExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    launch: Launch,
    aliases: &HashMap<ValueId, ValueId>,
) -> HashSet<ValueId> {
    let mut selected = HashSet::new();
    let mut excluded = HashSet::new();
    let body = kernel.definition().body();
    for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
        let Some(access) = tmem_instruction(instruction) else { continue };
        let operation = access.operation();
        let owner = |index: usize| {
            let value = ValueId::new(id.region(), instruction.inputs()[index]);
            aliases.get(&value).copied().unwrap_or(value)
        };

        if operation.block_scaled() {
            let left = owner(2);
            excluded.insert(owner(3));
            if access.slice(2).is_some() {
                excluded.insert(left);
                continue;
            }

            let region = body.region(id.region()).unwrap();
            let scales = region.atoms()[instruction.inputs()[2].index()].r#type();
            let scales = scales.referent().unwrap();
            if scales.dimension(0).value() == Some(128 * launch.blocks_per_program() as usize)
                && scales.dimension(1).value().is_some_and(|blocks| blocks.is_multiple_of(16))
            {
                selected.insert(left);
            }
        } else if access.is_sliced() && operation == TmemOperation::CopyScales {
            excluded.insert(owner(1));
        } else if access.is_sliced() && operation == TmemOperation::Load {
            excluded.insert(owner(0));
        }
    }

    selected.retain(|value| !excluded.contains(value));
    selected
}

/// Proves that both blocks of a product use the same scalar inputs. Register placement alone proves uniformity
/// within a block. A reduction of a local tile, for example, can give every thread of each block its own result.
///
/// Both blocks execute one grid point and share the counter of a counted loop. Scalar arithmetic preserves equality
/// across blocks when all inputs come from these sources, literals or immutable scalar parameters.
pub(super) fn uniform_tmem_inputs<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: Option<usize>,
) -> Vec<bool> {
    let mut uniform = region.atoms().iter().map(|atom| atom.as_constant().is_some()).collect::<Vec<_>>();
    if let Some(position) = induction {
        uniform[region.input_ids()[position].index()] = true;
    }
    if region.id() == kernel.definition().body().entry() {
        for &input in region.input_ids() {
            uniform[input.index()] =
                matches!(region.atoms()[input.index()].r#type().as_ref(), ArrayIrType::Dimension(_));
        }
    }

    for instruction in region.instructions() {
        let &[output] = instruction.outputs() else { continue };
        uniform[output.index()] = match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) => {
                let source = ValueId::new(region.id(), instruction.inputs()[0]);
                operation.transforms().is_empty()
                    && instruction.inputs().len() == 1
                    && pipeline::source_parameter(kernel.definition(), source)
                        .and_then(|position| kernel.definition().operation().parameters().get(position))
                        .is_some_and(|parameter| {
                            parameter.access() == KernelParameterAccess::ReadOnly && parameter.r#type().rank() == 0
                        })
            }
            KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Constant(_) | ArrayOperation::Zero(_) | ArrayOperation::One(_),
            )) => true,
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) if arrays::is_pointwise(operation) => {
                instruction.inputs().iter().all(|input| uniform[input.index()])
            }
            KernelOperation::Portable(
                ArrayIrOperation::Dimension(_) | ArrayIrOperation::DimensionToScalar(_) | ArrayIrOperation::Compare(_),
            ) => instruction.inputs().iter().all(|input| uniform[input.index()]),
            _ => false,
        };
    }

    uniform
}

/// Checks that a sliced reference names complete native units and that every participant computes the same
/// in-bounds address. Type inference has already checked the selected shape and the last possible selection.
fn validate_tmem_access<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    inputs: &[AtomId],
    access: TmemAccess,
    launch: Launch,
    matrix: &MatrixPlan,
    uniform: &impl Fn(AtomId) -> bool,
    producers: &OnceCell<Vec<Option<usize>>>,
) -> Result<(), Error> {
    let operation = access.operation();
    for (index, &input) in inputs[..operation.base_input_count()].iter().enumerate() {
        let Some(slice) = access.reference_slice(index) else { continue };
        let value = ValueId::new(region.id(), input);
        let r#type = region.atoms()[input.index()].r#type();
        let array = r#type.referent().unwrap();
        let scales = matrix.holds_scales(value, array.data_type());

        // A scale tile holds four scales per row. A product consumes 32 bytes of a packed input per row,
        // but a load or store can transfer 16. An accumulator uses a full word per column, even for F16.
        let alignment = if access.metadata_input() == Some(index) {
            // Two metadata columns encode the selectors for 64 contraction positions.
            64
        } else if scales {
            4
        } else if matrix.packed.contains(&value) {
            let bits = if operation.left_in_tmem() { 256 } else { 128 };
            bits / array.data_type().bit_width()
        } else if half_rows(region, input, launch) {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "tensor memory accumulator slices require 128 rows per block".to_owned(),
            });
        } else if launch.blocks_per_program() == 2 {
            32
        } else {
            8
        };

        // A scale copy pads its final tile. Only a fixed selection ending at the allocation boundary can safely
        // include that padding without overwriting another selection.
        let tail =
            scales && slice.index().is_none() && array.dimension(1).value() == Some(slice.start() + slice.size());
        if !slice.start().is_multiple_of(alignment)
            || !tail && !slice.size().is_multiple_of(alignment)
            || slice.index().is_some_and(|index| !index.stride.is_multiple_of(alignment))
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: format!(
                    "tensor memory slice at input {index} requires alignment to {alignment} logical columns"
                ),
            });
        }

        if let Some(slice_index) = slice.index() {
            let count = slice_index.count;
            let producers = producers.get_or_init(|| region.region().instruction_by_output());
            let selector = inputs[slice_index.input];
            if !uniform(selector) || !bounded_tmem_index(region, producers, selector, count) {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: format!(
                        "tensor memory slice at input {index} requires a uniform index proven in 0..{count}"
                    ),
                });
            }
        }
    }

    Ok(())
}

/// Returns the value of a literal `U32` tensor memory selector. Planning indexes the producers of a region once.
/// Emission can omit the index and search for the producer only when a selector is not a constant atom.
pub(super) fn tmem_index<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    index: AtomId,
    producers: Option<&[Option<usize>]>,
) -> Option<usize> {
    if let Some(ArrayIrValue::Array(value)) = region.atoms()[index.index()].as_constant() {
        return value.concretize().ok();
    }

    let instructions = region.instructions();
    let producer = match producers {
        Some(producers) => &instructions[producers[index.index()]?],
        None => instructions.iter().find(|instruction| instruction.outputs() == [index])?,
    };
    let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = producer.operation() else { return None };
    match operation {
        ArrayOperation::Constant(constant) => constant.value().concretize().ok(),
        ArrayOperation::Zero(_) => Some(0),
        ArrayOperation::One(_) => Some(1),
        _ => None,
    }
}

/// Proves that a scalar `U32` index selects one of `count` slices. Remainders and masks bound even an otherwise
/// unknown index. Reject a zero divisor because it does not bound the result.
fn bounded_tmem_index<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    producers: &[Option<usize>],
    index: AtomId,
    count: usize,
) -> bool {
    if let Some(value) = tmem_index(region, index, Some(producers)) {
        return value < count;
    }

    let Some(position) = producers[index.index()] else { return false };
    let instruction = &region.instructions()[position];

    match (instruction.operation(), instruction.inputs()) {
        (KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Rem(_))), &[_, divisor]) => {
            tmem_index(region, divisor, Some(producers)).is_some_and(|value| (1..=count).contains(&value))
        }
        (KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::And(_))), inputs) => inputs
            .iter()
            .any(|&input| tmem_index(region, input, Some(producers)).is_some_and(|mask| mask < count)),
        _ => false,
    }
}

/// Plans the address slots, shared transports and completion barriers of the explicit tensor memory instructions in one
/// region and checks their order.
///
/// Each allocation gets a 32-bit slot for its address in `storage`. Each product or scale copy gets a 64-bit slot for
/// its completion barrier and an entry in `scratch` for the inputs that it must pack. A right-hand side input with a
/// native cell layout needs no packing. Each loop iteration must drain its own operations.
///
/// Between the commit and the wait of a product or copy, only array operations, complete writes, tile stores and loads
/// of allocations that it does not write can use a block barrier. All other instructions that need one are rejected
/// there, and none can use one between the issue and the commit. Allocations and tokens can be used only by tensor
/// memory operations, apart from loops that carry an allocation. All violations return [`Error::Unsupported`].
pub(super) fn plan_tensor_memory<Extension: GpuExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    launch: Launch,
    matrix: &MatrixPlan,
    scalars: &[bool],
    depths: &[u8],
    uniform: impl Fn(AtomId) -> bool,
    storage: &mut Vec<(ValueId, ArrayType)>,
    scratch: &mut Vec<(InstructionId, Vec<ArrayType>)>,
) -> Result<(), Error> {
    // Token of the product or scale copy that has been issued but not yet waited on.
    let mut pending = None;

    // Whether the pending operation has been committed.
    let mut committed = false;

    let producers = OnceCell::new();
    let mut validate = |index: usize| {
        let instruction = &region.instructions()[index];
        let id = InstructionId::new(region.id(), index);
        let tensor = tmem_instruction(instruction);

        // A block barrier does not complete a committed operation, so loads, array operations, complete writes and tile
        // stores can publish their results before the wait. Kernel verification already rejects a load that
        // overlaps the pending write.
        let overlaps = match tensor.map(TmemAccess::operation) {
            Some(TmemOperation::Commit | TmemOperation::Wait) => true,
            Some(TmemOperation::Load | TmemOperation::LoadReduce { .. }) => committed,
            _ => {
                committed
                    && matches!(
                        instruction.operation(),
                        KernelOperation::Portable(ArrayIrOperation::Array(_) | ArrayIrOperation::ReferenceWrite(_))
                            | KernelOperation::TileStore(_)
                    )
            }
        };

        if pending.is_some()
            && (matrix.placement.contains(id)
                || !overlaps
                    && requires_barrier(instruction, |atom| {
                        let value = ValueId::new(region.id(), atom);
                        if scalars[atom.index()] {
                            return !matches!(
                                instruction.operation(),
                                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(_)))
                            );
                        }

                        depths[atom.index()] != 0
                            || matrix.prefetches.contains(&value)
                            || matrix.direct.contains_key(&value)
                    }))
        {
            return Err(Error::Unsupported {
                operation: instruction.operation().name(),
                reason: "wait for the pending tensor memory operation before synchronizing the block".to_owned(),
            });
        }

        let Some(access) = tensor else {
            if !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
                && instruction.inputs().iter().any(|input| {
                    let owner = ValueId::new(region.id(), *input);
                    matrix.columns.contains_key(&owner) || pending == Some(owner)
                })
            {
                return Err(Error::Unsupported {
                    operation: instruction.operation().name(),
                    reason: "only tensor memory operations may use their allocations and completion tokens".to_owned(),
                });
            }
            return Ok(());
        };

        let operation = access.operation();
        validate_tmem_access(region, instruction.inputs(), access, launch, matrix, &uniform, &producers)?;

        // A run-time predicate follows the destination. The indices of any dynamic slices come after it.
        let inputs = &instruction.inputs()[..operation.base_input_count()];

        // An `F8E4M3FN` reference can hold scales or a left-hand side input, which have different native layouts.
        if let TmemOperation::Copy | TmemOperation::CopyScales | TmemOperation::Store = operation
            && array_type(region, inputs[0]).data_type() == DataType::F8E4M3FN
        {
            let destination = ValueId::new(region.id(), inputs[1]);
            let scales = operation == TmemOperation::CopyScales;
            if matrix.columns.contains_key(&destination) && matrix.packed.contains(&destination) == scales {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: if scales {
                        "a left input allocation requires a store or copy instead of a scale copy".to_owned()
                    } else {
                        "tensor memory scales require a scale copy".to_owned()
                    },
                });
            }
        }

        match operation {
            TmemOperation::Allocate { .. }
            | TmemOperation::AllocateInput { .. }
            | TmemOperation::AllocateScales { .. }
            | TmemOperation::AllocateSparseMetadata { .. } => {
                if let TmemOperation::AllocateScales { rows, blocks, data_type: DataType::F8E4M3FN } = operation {
                    scratch.push((
                        id,
                        vec![ArrayType::new_static(DataType::U8, [usize::from(rows), usize::from(blocks)])],
                    ));
                }
                storage.push((ValueId::new(region.id(), instruction.outputs()[0]), ArrayType::scalar(DataType::U32)));
            }
            TmemOperation::Copy | TmemOperation::CopyScales | TmemOperation::CopySparseMetadata => {
                let destination = ValueId::new(region.id(), inputs[1]);
                if !matrix.columns.contains_key(&destination) {
                    let kind = match operation {
                        TmemOperation::Copy => "matrix",
                        TmemOperation::CopySparseMetadata => "metadata",
                        _ => "scale",
                    };
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: format!("{kind} destination must be a live direct tensor memory allocation"),
                    });
                }

                let input_type = array_type(region, inputs[0]);
                if operation == TmemOperation::Copy
                    && input_type.data_type() == DataType::F16
                    && !matrix.packed.contains(&destination)
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "an `F16` accumulator requires a store because a copy packs two elements per column"
                            .to_owned(),
                    });
                }

                if operation == TmemOperation::Copy && half_rows(region, destination.atom(), launch) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "an accumulator with 64 rows per block requires a store because a copy writes 128 rows"
                            .to_owned(),
                    });
                }

                let transport = match operation {
                    TmemOperation::Copy | TmemOperation::CopySparseMetadata => {
                        let count = input_type.element_count()?.unwrap() / launch.blocks_per_program() as usize;
                        ArrayType::new_static(input_type.data_type(), [count])
                    }
                    _ => tmem::scale_requirements(&input_type, matrix.scale_copy(destination))?,
                };
                scratch.push((id, vec![transport]));

                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                storage.push((result, ArrayType::scalar(DataType::U64)));

                pending = Some(result);
            }
            TmemOperation::Mma { .. }
            | TmemOperation::MmaSparse { .. }
            | TmemOperation::MmaSparseBlockScaled { .. }
            | TmemOperation::MmaBlockScaled { .. }
            | TmemOperation::MmaNvfp4 { .. } => {
                let position = operation.destination_index();

                // A shared scalar is published to its whole block. Only a product spanning two blocks needs
                // a separate proof that the leader and its peer see the same condition.
                if operation.accumulation() == Some(Accumulation::Runtime)
                    && launch.blocks_per_program() > 1
                    && !uniform(inputs[position + 1])
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "the accumulation predicate must be uniform across both blocks".to_owned(),
                    });
                }

                let destination = ValueId::new(region.id(), inputs[position]);
                if !matrix.columns.contains_key(&destination) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "matrix destination must be a live direct tensor memory allocation".to_owned(),
                    });
                }

                if matrix.packed.contains(&destination) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "matrix destination must be an accumulator instead of a left input allocation"
                            .to_owned(),
                    });
                }

                // Each block supplies half of the columns of every instruction.
                let r#type = region.atoms()[destination.atom().index()].r#type();
                let columns = access.slice(position).map_or_else(
                    || r#type.referent().and_then(|array| array.dimension(1).value()).unwrap(),
                    |slice| usize::from(slice.columns()),
                );
                if launch.blocks_per_program() > 1 && columns > 256 {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "products of two blocks support at most 256 output columns".to_owned(),
                    });
                }

                if operation.sparse() {
                    let metadata = ValueId::new(region.id(), inputs[position - 1]);
                    if !matrix.columns.contains_key(&metadata) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "sparse metadata must be a live direct tensor memory allocation".to_owned(),
                        });
                    }
                }

                if operation.block_scaled() {
                    let [left_scale, right_scale] = [2, 3].map(|index| ValueId::new(region.id(), inputs[index]));
                    if !matrix.columns.contains_key(&left_scale) || !matrix.columns.contains_key(&right_scale) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix scales must be live direct tensor memory allocations".to_owned(),
                        });
                    }

                    if matrix.packed.contains(&left_scale) || matrix.packed.contains(&right_scale) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix scales must be scale allocations instead of left input allocations"
                                .to_owned(),
                        });
                    }

                    if matrix.column_halves.contains(&right_scale) != half_rows(region, destination.atom(), launch) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "products with 64 and 128 rows per block require separate right scale allocations"
                                .to_owned(),
                        });
                    }

                    if matrix.column_halves.contains(&right_scale) {
                        let [scales, sum] =
                            [right_scale, destination].map(|value| region.atoms()[value.atom().index()].r#type());
                        if scales.referent().unwrap().dimension(0) != sum.referent().unwrap().dimension(1) {
                            return Err(Error::Unsupported {
                                operation: operation.name(),
                                reason: "products with 64 rows per block require right scales with one row per output \
                                         column"
                                    .to_owned(),
                            });
                        }
                    }

                    if matrix.partitioned.contains(&right_scale) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "left and right scales in a two-block product require separate tensor memory \
                                     allocations"
                                .to_owned(),
                        });
                    }
                }

                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                if operation.left_in_tmem() {
                    let left = ValueId::new(region.id(), inputs[0]);
                    if !matrix.columns.contains_key(&left) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix left input must be a live tensor memory allocation".to_owned(),
                        });
                    }

                    if !matrix.packed.contains(&left) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix left input must be a left input allocation instead of an accumulator or \
                                     scales"
                                .to_owned(),
                        });
                    }

                    if !matrix.tiles.contains_key(&id) {
                        let right = array_type(region, inputs[1]);
                        let count = right.element_count()?.unwrap() / launch.blocks_per_program() as usize;
                        scratch.push((id, vec![ArrayType::new_static(right.data_type(), [count])]));
                    }
                } else {
                    let arrays = [0, 1].map(|index| array_type(region, inputs[index]));
                    let [left, right] = tmem::requirements(arrays, launch.blocks_per_program() as usize)?;

                    // A complete pair consumes the four immutable snapshots directly. There is no pack.
                    if !matrix.uses_cells(ValueId::new(region.id(), inputs[1])) {
                        let transports = if matrix.tiles.contains_key(&id) { vec![left] } else { vec![left, right] };
                        scratch.push((id, transports));
                    }
                }
                storage.push((result, ArrayType::scalar(DataType::U64)));
                pending = Some(result);
            }
            TmemOperation::Commit => {
                committed = true;
            }
            TmemOperation::Wait => {
                pending = None;
                committed = false;
            }
            TmemOperation::Load | TmemOperation::LoadReduce { .. } | TmemOperation::Store | TmemOperation::Release => {
                let allocation = ValueId::new(region.id(), *inputs.last().unwrap());
                if !matrix.columns.contains_key(&allocation) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor memory access requires a live direct allocation".to_owned(),
                    });
                }

                if matches!(operation, TmemOperation::LoadReduce { .. }) && half_rows(region, allocation.atom(), launch)
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "a reducing load requires 128 rows per block because each thread reduces a whole row"
                            .to_owned(),
                    });
                }
            }
        }

        Ok(())
    };

    for (index, instruction) in region.instructions().iter().enumerate() {
        let id = InstructionId::new(region.id(), index);
        validate(index).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, AddOperation, And, Compare, CompareOperation, ComparisonDirection, Condition, Context, ConvertElementType,
        DimensionBounds, DimensionFromScalarOperation, DimensionToScalar, DimensionType, DimensionValue, ExpOperation,
        Placeholder, ProgramBuilder, ProgramError, ProvenanceScope, ReductionKind, ReferenceRead, ReferenceWrite,
        ReferenceWriteOperation, Rem, Reshape, WhileOperation,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelParameter,
        KernelSchedule, ParameterWindow, TILE_STORE_OPERATION_NAME, TileStoreOperation,
    };
    use ryft_mlir::Context as MlirContext;

    use crate::kernels::gpu::lowering::Plan;
    use crate::kernels::gpu::lowering::tests::tmem_definition;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, Schedule};
    use crate::kernels::gpu::tests::tmem_product;
    use crate::kernels::gpu::tmem::TmemSlice;
    use crate::kernels::gpu::{Compiler, Options};

    use super::*;

    /// Returns a zero matrix for products whose placement depends only on their shape and element type.
    fn matrix(data_type: DataType, rows: usize, columns: usize) -> Array {
        let bytes = rows * columns * data_type.bit_width() / 8;
        Array::new(ArrayType::new_static(data_type, [rows, columns]), vec![0; bytes]).unwrap()
    }

    /// Copies the scales and optionally decodes a dimension while the copy is pending. Omitting the release leaves
    /// allocations live in both the entry region and a loop body.
    fn scale_definition(
        data_type: DataType,
        release: bool,
        pending_input: Option<Array>,
    ) -> KernelDefinition<GpuOperation> {
        let scales = ArrayType::new_static(data_type, [128, 1]);
        let parameter = KernelParameter::whole_array(scales, KernelParameterAccess::ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let source = references[0].read()?;
            let scalar =
                pending_input.map(|input| context.lift(ArrayIrValue::Array(input))?.reshape([])).transpose()?;
            let allocate = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type };
            let destination = context
                .invoke_with_provenance_scope(ProvenanceScope::new("scales"), || {
                    context.bind(Extension(Tmem(allocate.into())), vec![], &[])
                })?
                .remove(0);

            let token = context.bind(
                Extension(Tmem(TmemOperation::CopyScales.into())),
                vec![],
                &[source, destination.clone()],
            )?;
            context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;

            if let Some(scalar) = scalar {
                let bounds = DimensionBounds::non_negative(Some(2)).unwrap();
                let operation = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
                context.bind(ArrayIrOperation::DimensionFromScalar(operation), vec![], &[scalar])?;
            }

            context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
            if release {
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[destination])?;
            } else {
                // The body has a lower region ID even though its allocation comes second.
                context.for_loop(0..1, None, vec![references[0].clone()], |index, state| {
                    let body = index.context();
                    let local = body.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
                    let copy = body.bind(
                        Extension(Tmem(TmemOperation::CopyScales.into())),
                        vec![],
                        &[state[0].read()?, local],
                    )?;
                    body.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &copy)?;
                    body.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &copy)?;
                    Ok(state)
                })?;
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_plan_new_tmem_resources() {
        let definition = tmem_definition(Grid::empty(), &[256, 256]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert!(plan.uses_tmem);
        assert_eq!(plan.shared_memory.bytes, 20);
        assert_eq!(
            plan.storage.iter().map(|(_, value)| value.clone()).collect::<Vec<_>>(),
            vec![ArrayType::scalar(DataType::U32), ArrayType::scalar(DataType::U32)],
        );

        let definition = tmem_definition(Grid::empty(), &[512, 32]);
        let kernel = definition.verify().unwrap();

        // Splitting the rows reduces the first allocation to 256 columns per block. The smaller allocation
        // still occupies the minimum of 32 columns. A pinned single block cannot use this layout.
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
        assert_eq!(plan.launch, Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        assert_eq!(plan.matrix.live_columns[&definition.body().entry_region_ref().id()], 288);

        let error = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).err().unwrap();
        assert_eq!(plan.rejected_schedule, Some(format!("one block: {error}")));
        let Error::Instruction { location, source } = error else {
            panic!("expected a diagnostic on the second tensor memory allocation");
        };
        assert_eq!(location.instruction(), InstructionId::new(definition.body().entry_region_ref().id(), 1));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason }
                if reason == "live tensor memory allocations exceed 512 columns per CTA",
        ));
    }

    #[test]
    fn test_plan_new_tmem_shared_loop_body() {
        // Two loops run the same counting body, each before the release of one allocation. A traced kernel gives every
        // loop its own body, so build the program directly.
        let plan = |carried: bool| {
            let scalar = |value: i64| ArrayIrValue::Array(Array::scalar(value).unwrap());
            let counter = ArrayType::scalar(DataType::I64);
            let parameter = KernelParameter::whole_array(counter.clone(), KernelParameterAccess::WriteOnly).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<GpuOperation>>::new();
            let destination = builder.add_input(call.body_input_types()[0].clone());

            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
            let allocations = [(); 2]
                .map(|()| builder.add_instruction(Extension(Tmem(allocate.into())), vec![], vec![], None).unwrap()[0]);
            let mut types = vec![ArrayIrType::from(counter)];
            if carried {
                types.push(builder.atoms()[allocations[0].index()].r#type().into_owned());
            }
            let structure = vec![Placeholder; types.len()];

            let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<GpuOperation>>::new();
            let inputs = types.iter().map(|r#type| condition.add_input(r#type.clone())).collect::<Vec<_>>();
            let limit = condition.add_constant(scalar(2));
            let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
            let predicate = condition
                .add_instruction(ArrayIrOperation::Array(compare), vec![], vec![inputs[0], limit], None)
                .unwrap()[0];
            let condition = condition
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![predicate],
                    structure.clone(),
                    vec![Placeholder],
                )
                .unwrap();

            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<GpuOperation>>::new();
            let mut outputs = types.into_iter().map(|r#type| body.add_input(r#type)).collect::<Vec<_>>();
            let one = body.add_constant(scalar(1));
            let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
            outputs[0] = body.add_instruction(add, vec![], vec![outputs[0], one], None).unwrap()[0];
            let body = body
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, structure.clone(), structure)
                .unwrap();

            let condition = builder.import_region(condition.entry_region_ref());
            let body = builder.import_region(body.entry_region_ref());
            let mut count = builder.add_constant(scalar(0));
            for allocation in allocations {
                let mut inputs = vec![count];
                if carried {
                    inputs.push(allocation);
                }
                let operation = ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(2).unwrap());
                count = builder.add_instruction(operation, vec![condition, body], inputs, None).unwrap()[0];
                let release = Extension(Tmem(TmemOperation::Release.into()));
                builder.add_instruction(release, vec![], vec![allocation], None).unwrap();
            }

            // Writing the final count keeps both loops live.
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![destination, count], None)
                .unwrap();
            let program = builder.build(vec![], vec![Placeholder; 1], vec![]).unwrap();
            let definition = KernelDefinition::new(call, program).unwrap();
            let entry = definition.body().entry_region_ref();
            let bodies = entry
                .instructions()
                .iter()
                .filter(|instruction| !instruction.regions().is_empty())
                .map(|instruction| instruction.regions()[1])
                .collect::<Vec<_>>();
            let [body, other] = bodies[..] else { panic!("expected two loops") };
            assert_eq!(body, other);

            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new())
                .map(|plan| plan.matrix.live_columns[&body])
                .map_err(Error::into_cause)
        };

        // The second loop runs beside a single allocation and must not hide the peak of the first loop.
        assert_eq!(plan(false).unwrap(), 64);
        assert!(matches!(
            plan(true),
            Err(Error::Unsupported { operation: "while", reason })
                if reason == "tensor memory carries require a loop body with a single caller",
        ));
    }

    #[test]
    fn test_plan_new_tmem_allocation_exclusive() {
        let plan = |target: Target, blocks: u32, columns: &[u16]| {
            let definition = tmem_definition(Grid::empty(), columns);
            let kernel = definition.verify().unwrap();
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch);
            Plan::new(&kernel, &target, &options, &KernelSchedule::new()).map_err(Error::into_cause)
        };

        // Two blocks split the 128 rows of the allocation, which leaves each block with only 64 of them.
        for (major, minor, blocks) in [(10, 3, 1), (11, 0, 1), (10, 7, 2)] {
            let target = Target::new(major, minor).unwrap().with_ptx_version(9, 4);
            assert!(matches!(
                plan(target, blocks, &[576]),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                    if reason == "exclusive tensor memory requires compute capability 10.7 and 128 rows per block",
            ));
        }

        // Exactly 576 live columns still require a single allocation. Two ordinary allocations also retain
        // the 512-column limit, even on a target that supports exclusive allocations.
        for columns in [[544, 32], [512, 64]] {
            let target = Target::new(10, 7).unwrap().with_ptx_version(9, 4);
            assert!(matches!(
                plan(target, 1, &columns),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                    if reason == "live tensor memory allocations exceed 512 columns per CTA",
            ));
        }
    }

    #[test]
    fn test_plan_new_tmem_allocation_order() {
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let repeated = Grid::new(vec![GridAxis::sequential(2usize)]).unwrap();
        let plan = |grid, columns| {
            let definition = tmem_definition(grid, columns);
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, &options, &KernelSchedule::default()).map_err(Error::into_cause)
        };
        let reason = "tensor memory allocation widths must not increase across instructions or iterations";

        // Both 96 and 128 columns need 128 physical ones.
        plan(Grid::empty(), &[64, 32]).unwrap();
        plan(Grid::empty(), &[96, 128]).unwrap();
        assert!(matches!(
            plan(Grid::empty(), &[32, 64]),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason: actual }) if actual == reason,
        ));

        // Even a decreasing pair is invalid across a backedge, where the first allocation follows the second.
        plan(repeated.clone(), &[32, 32]).unwrap();
        assert!(matches!(
            plan(repeated, &[64, 32]),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason: actual }) if actual == reason,
        ));
    }

    #[test]
    fn test_plan_new_tmem_allocation_order_repeated_programs() {
        let target = Target::new(10, 0).unwrap();
        let plan = |programs: usize, workers, dynamic: bool, columns| {
            let definition = tmem_definition(Grid::new(vec![GridAxis::parallel(programs)]).unwrap(), columns);
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(workers).unwrap());
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let options = if dynamic {
                let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
                options.with_loop_schedule(LoopSchedule::Explicit(choice))
            } else {
                options
            };
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause)
        };

        // A block that runs a single program never returns to the first allocation.
        plan(2, 2, false, &[64, 32]).unwrap();
        plan(1, 1, true, &[64, 32]).unwrap();

        // A persistent worker and a cluster that claims canceled work both start the next program with 64 columns.
        for (workers, dynamic) in [(1, false), (2, true)] {
            plan(2, workers, dynamic, &[32, 32]).unwrap();
            assert!(matches!(
                plan(2, workers, dynamic, &[64, 32]),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                    if reason == "tensor memory allocation widths must not increase across instructions or iterations",
            ));
        }
    }

    #[test]
    fn test_plan_new_tmem_loop_allocations() {
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let plan = |outer, iterations| {
            let parameter =
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly)
                    .unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows: 128, columns: outer, data_type: DataType::F32 };
                let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?;
                context.while_loop(
                    4,
                    None,
                    vec![context.scalar::<i64>(0)?],
                    |condition, state| state[0].less_than(&condition.scalar::<i64>(iterations)?),
                    |body, state| {
                        for columns in [64, 32] {
                            let allocate = TmemOperation::Allocate { rows: 128, columns, data_type: DataType::F32 };
                            let local = body.bind(Extension(Tmem(allocate.into())), vec![], &[])?;
                            body.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &local)?;
                        }
                        Ok(vec![state[0].add(&body.scalar::<i64>(1)?)?])
                    },
                )?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &allocation)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, &options, &KernelSchedule::default()).map_err(Error::into_cause)
        };

        // The predicate proves one iteration despite the bound of four. A second would increase the width again.
        plan(128, 1).unwrap();
        assert!(matches!(
            plan(128, 2),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "tensor memory allocation widths must not increase across instructions or iterations",
        ));

        // Live outer allocations count against the budget even when the body does not reference them.
        assert!(matches!(
            plan(512, 1),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "live tensor memory allocations exceed 512 columns per CTA",
        ));
    }

    #[test]
    fn test_plan_new_tmem_i8() {
        let accumulate = Accumulation::Constant(false);
        let dense = TmemOperation::Mma { accumulate, left_in_tmem: false };
        let sparse = TmemOperation::MmaSparse { accumulate, left_in_tmem: true };
        for product in [dense, sparse] {
            let contraction = if product.sparse() { 128 } else { 64 };
            let mut inputs = vec![matrix(DataType::I8, 128, 64), matrix(DataType::I8, contraction, 32)];
            if product.sparse() {
                let metadata = ArrayType::new_static(DataType::U8, [1, 1, 128, 16]);
                inputs.push(Array::new(metadata, vec![0x44; 128 * 16]).unwrap());
            }
            inputs.push(matrix(DataType::I32, 128, 32));
            let definition = tmem_product(product, &inputs, inputs.len() - 1, TmemOperation::Load, false, 1);
            let kernel = definition.verify().unwrap();
            let plan = |minor| {
                let target = Target::new(10, minor).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
                Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause)
            };

            // The same target can still copy and load the packed input. Only the multiplication is unavailable.
            plan(0).unwrap();
            for minor in [3, 7] {
                assert!(matches!(
                    plan(minor),
                    Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                        if reason == "`tcgen05.mma` with `i8` inputs requires compute capability 10.0, 10.1, or 11.0",
                ));
            }
        }
    }

    #[test]
    fn test_plan_new_tmem_slice_index() {
        let mlir_context = MlirContext::new();
        let matrix = ArrayType::new_static(DataType::F32, [128, 32]);
        let parameters = [matrix, ArrayType::scalar(DataType::U32)]
            .map(|array| (array, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray));
        let grid = Grid::new(vec![GridAxis::parallel(4)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters.into(), vec![]).unwrap();
        let plan = |mask, bound| {
            let definition = KernelDefinition::trace(call.clone(), |(references, coordinates)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
                let store = Extension(Tmem(TmemOperation::Store.into()));
                context.bind(store, vec![], &[references[0].read()?, allocation.clone()])?;

                let bound = context.scalar::<u32>(bound)?;
                let index = if mask {
                    references[1].read()?.and(&bound)?
                } else {
                    coordinates[0].to_scalar()?.convert_element_type(DataType::U32)?.rem(&bound)?
                };
                let load = TmemOperation::Load.with_slice(0, TmemSlice::new(0, 16)?.with_index(16, 2)?)?;
                context.bind(Extension(GpuOperation::Tmem(load)), vec![], &[allocation.clone(), index])?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[allocation])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            Compiler
                .module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause)
        };

        for (mask, bound) in [(true, 1), (false, 2)] {
            plan(mask, bound).unwrap();
        }

        for (mask, bound) in [(true, 2), (false, 3), (false, 0)] {
            assert!(matches!(
                plan(mask, bound),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem.load", reason })
                    if reason == "tensor memory slice at input 0 requires a uniform index proven in 0..2",
            ));
        }
    }

    #[test]
    fn test_plan_new_tmem_slice_alignment() {
        let rows = 128;
        let columns = 32;
        let input = TmemOperation::AllocateInput { rows, columns, data_type: DataType::F16 };
        let scales = TmemOperation::AllocateScales { rows, blocks: 8, data_type: DataType::F8E4M3FN };
        for (allocate, operation, start, width, alignment) in [
            // Four F16 values fill just two packed input columns.
            (input, TmemOperation::Store, 4, 16, 8),
            // Padding a partial tile would overwrite scales 2 and 3.
            (scales, TmemOperation::CopyScales, 0, 2, 4),
        ] {
            let data_type = if operation == TmemOperation::Store { DataType::F16 } else { DataType::F8E4M3FN };
            let matrix = ArrayType::new_static(data_type, [usize::from(rows), usize::from(width)]);
            let parameter = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
                let access = operation.with_slice(1, TmemSlice::new(start, width)?)?;
                let inputs = [references[0].read()?, allocation.clone()];
                let token = context.bind(Extension(GpuOperation::Tmem(access)), vec![], &inputs)?;
                if operation == TmemOperation::CopyScales {
                    context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                }
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[allocation])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            assert!(matches!(
                plan.map_err(Error::into_cause),
                Err(Error::Unsupported { operation: name, reason })
                    if name == operation.name()
                        && reason == format!("tensor memory slice at input 1 requires alignment to {alignment} logical \
                                           columns"),
            ));
        }
    }

    #[test]
    fn test_plan_new_tmem_cluster_membership() {
        let call = tmem_definition(Grid::empty(), &[32]).operation().clone();
        let accumulator = |rows| TmemOperation::Allocate { rows, columns: 32, data_type: DataType::F32 };
        let target = Target::new(10, 0).unwrap();
        let plan = |allocate: TmemOperation, options: &Options| {
            let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &allocation)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, options, &KernelSchedule::new()).map_err(Error::into_cause)
        };

        // A 128-row accumulator prefers one block when unpinned. Scale rows alone never imply a cluster.
        for (allocate, blocks) in [
            (accumulator(128), 1),
            (accumulator(256), 2),
            (TmemOperation::AllocateInput { rows: 256, columns: 32, data_type: DataType::F32 }, 2),
            (TmemOperation::AllocateSparseMetadata { rows: 256, contraction: 128 }, 2),
            (TmemOperation::AllocateScales { rows: 256, blocks: 1, data_type: DataType::F8E8M0FNU }, 1),
        ] {
            let expected = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            assert_eq!(plan(allocate, &Options::default()).unwrap().launch, expected);
        }

        for (blocks, allocate, expected) in [
            (1, accumulator(64), None),
            (2, accumulator(128), None),
            (4, accumulator(128), None),
            (6, accumulator(256), None),
            (8, TmemOperation::AllocateInput { rows: 256, columns: 32, data_type: DataType::F32 }, None),
            (
                1,
                accumulator(256),
                Some("tensor memory accumulator rows must equal 64 or 128 times the blocks per program"),
            ),
            (
                2,
                accumulator(64),
                Some("tensor memory accumulator rows must equal 64 or 128 times the blocks per program"),
            ),
            (
                2,
                TmemOperation::Allocate { rows: 256, columns: 48, data_type: DataType::F32 },
                Some("tensor memory accumulators of two blocks require a multiple of 32 columns"),
            ),
            (
                2,
                TmemOperation::AllocateInput { rows: 128, columns: 32, data_type: DataType::F32 },
                Some("tensor memory rows must equal 128 times the blocks per program"),
            ),
            (
                2,
                TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 128 },
                Some("sparse metadata requires 128 rows per block"),
            ),
        ] {
            let options =
                Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap());
            match (plan(allocate, &options), expected) {
                (Ok(_), None) => {}
                (Err(Error::Unsupported { operation, reason }), Some(expected)) => {
                    assert_eq!((operation, reason.as_str()), (allocate.name(), expected));
                }
                (Ok(_), Some(expected)) => panic!("expected `{expected}`"),
                (Err(error), _) => panic!("unexpected {error}"),
            }
        }
    }

    #[test]
    fn test_plan_new_tmem_cluster_columns() {
        let target = Target::new(10, 0).unwrap();
        for (blocks, data_type, columns, supported) in [
            (2, DataType::BF16, 96, true),
            (2, DataType::BF16, 512, false),
            (2, DataType::I8, 96, true),
            (6, DataType::BF16, 96, true),
        ] {
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch);
            let parameters = [[256, 32], [32, columns]].map(|shape| {
                let matrix = ArrayType::new_static(data_type, shape);
                KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap()
            });
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let sum = if data_type == DataType::I8 { DataType::I32 } else { DataType::F32 };
                let allocate = TmemOperation::Allocate { rows: 256, columns: columns as u16, data_type: sum };
                let accumulator = bind(allocate, &[])?.remove(0);
                let product = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };
                let token = bind(product, &[references[0].read()?, references[1].read()?, accumulator.clone()])?;
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)?;
                bind(TmemOperation::Release, &[accumulator])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            if supported {
                // One block packs half of each matrix regardless of the number of other pairs in the cluster.
                let plan = plan.unwrap();
                let [(_, inputs)] = plan.instruction_scratch.as_slice() else { panic!("expected one product") };
                assert_eq!(
                    inputs,
                    &[128 * 32, 32 * (columns / 2)].map(|size| ArrayType::new_static(data_type, [size]))
                );
            } else {
                assert!(matches!(
                    plan.map_err(Error::into_cause),
                    Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma", reason })
                        if reason == "products of two blocks support at most 256 output columns",
                ));
            }
        }
    }

    #[test]
    fn test_plan_new_tmem_accumulation_predicate() {
        // A single block publishes even a mutable scalar to all its threads. Two blocks can rely on the same
        // value only if no participant can change it.
        let target = Target::new(10, 0).unwrap();
        let plan = |access, blocks| {
            let parameters = [
                (ArrayType::new_static(DataType::BF16, [128, 16]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::BF16, [16, 32]), KernelParameterAccess::ReadOnly),
                (ArrayType::scalar(DataType::Boolean), access),
            ]
            .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, inputs: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], inputs)
                };
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let sum = bind(allocate, &[])?;
                bind(TmemOperation::Store, &[context.zeros::<f32>([128, 32])?, sum[0].clone()])?;
                let product = TmemOperation::Mma { accumulate: Accumulation::Runtime, left_in_tmem: false };
                let inputs = [references[0].read()?, references[1].read()?, sum[0].clone(), references[2].read()?];
                let token = bind(product, &inputs)?;
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)?;
                bind(TmemOperation::Release, &sum)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch);
            Plan::new(&kernel, &target, &options, &KernelSchedule::default()).map_err(Error::into_cause)
        };

        plan(KernelParameterAccess::ReadWrite, 1).unwrap();
        plan(KernelParameterAccess::ReadOnly, 2).unwrap();
        assert!(matches!(
            plan(KernelParameterAccess::ReadWrite, 2),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma", reason })
                if reason == "the accumulation predicate must be uniform across both blocks",
        ));
    }

    #[test]
    fn test_plan_new_tmem_half_rows() {
        // A single block owns all 64 rows of an accumulator.
        let allocate = TmemOperation::Allocate { rows: 64, columns: 32, data_type: DataType::F32 };
        let slice = TmemSlice::new(0, 16).unwrap();
        for (operation, expected) in [
            (
                Tmem(TmemOperation::Copy.into()),
                "an accumulator with 64 rows per block requires a store because a copy writes 128 rows",
            ),
            (
                Tmem(TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: false }.into()),
                "a reducing load requires 128 rows per block because each thread reduces a whole row",
            ),
            (
                GpuOperation::Tmem(TmemOperation::Load.with_slice(0, slice).unwrap()),
                "tensor memory accumulator slices require 128 rows per block",
            ),
        ] {
            let matrix = ArrayType::new_static(DataType::F32, [64, 32]);
            let parameter = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(operation), vec![], values);
                let matrix = references[0].read()?;
                let allocation = bind(Tmem(allocate.into()), &[])?.remove(0);
                if operation == Tmem(TmemOperation::Copy.into()) {
                    let token = bind(operation, &[matrix, allocation.clone()])?;
                    bind(Tmem(TmemOperation::Commit.into()), &token)?;
                    bind(Tmem(TmemOperation::Wait.into()), &token)?;
                } else {
                    bind(Tmem(TmemOperation::Store.into()), &[matrix, allocation.clone()])?;
                    bind(operation, std::slice::from_ref(&allocation))?;
                }
                bind(Tmem(TmemOperation::Release.into()), &[allocation])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            assert!(matches!(
                plan.map_err(Error::into_cause),
                Err(Error::Unsupported { operation: name, reason }) if name == operation.name() && reason == expected,
            ));
        }
    }

    #[test]
    fn test_plan_new_tmem_half_rows_right_scales() {
        // The first two inputs hold elements and scales for 256 rows. The last two hold them for 128 rows or columns.
        let parameters = [
            (DataType::U8, [256, 32]),
            (DataType::F8E4M3FN, [256, 4]),
            (DataType::U8, [128, 32]),
            (DataType::F8E4M3FN, [128, 4]),
        ]
        .map(|(data_type, shape)| {
            let array = ArrayType::new_static(data_type, shape);
            KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap()
        });
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        for (right_scales, expected) in [
            ([2, 3], None),
            ([2, 2], Some("products with 64 and 128 rows per block require separate right scale allocations")),
            ([2, 4], Some("products with 64 rows per block require right scales with one row per output column")),
        ] {
            let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let finish = |token: Vec<_>| {
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)
                };
                let inputs = references.iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;

                let accumulators = [256, 128].map(|rows| {
                    let allocate = TmemOperation::Allocate { rows, columns: 128, data_type: DataType::F32 };
                    bind(allocate, &[]).unwrap().remove(0)
                });
                let scales = [(256, 1), (128, 3), (128, 3), (128, 3), (256, 1)].map(|(rows, input): (_, usize)| {
                    let allocate = TmemOperation::AllocateScales { rows, blocks: 4, data_type: DataType::F8E4M3FN };
                    let scales = bind(allocate, &[]).unwrap().remove(0);
                    finish(bind(TmemOperation::CopyScales, &[inputs[input].clone(), scales.clone()]).unwrap()).unwrap();
                    scales
                });

                for (index, accumulator) in accumulators.iter().enumerate() {
                    let right = inputs[2].clone();
                    let product = [
                        inputs[2 * index].clone(),
                        right,
                        scales[index].clone(),
                        scales[right_scales[index]].clone(),
                        accumulator.clone(),
                    ];
                    finish(bind(TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false }, &product)?)?;
                }
                for allocation in scales.iter().chain(&accumulators) {
                    bind(TmemOperation::Release, std::slice::from_ref(allocation))?;
                }
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let result = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            let reason = result.err().map(|error| match error.into_cause() {
                Error::Unsupported { reason, .. } => reason,
                error => panic!("unexpected error {error}"),
            });
            assert_eq!(reason.as_deref(), expected);
        }
    }

    #[test]
    fn test_plan_new_tmem_reference_access() {
        let array = ArrayType::new_static(DataType::F32, [128, 32]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();

        // Matching shape and element type do not authorize tensor memory access to a parameter.
        let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
            let result =
                references[0].context().bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &references)?;
            references[0].write(&result[0])
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.load", reason })
                if reason == "tensor memory access requires a live direct allocation",
        ));

        // The predicate receives the same loop state as the body but cannot access its tensor memory.
        let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
            let context = references[0].context();
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
            let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?;
            context.bind(
                Extension(Tmem(TmemOperation::Store.into())),
                vec![],
                &[references[0].read()?, allocation[0].clone()],
            )?;
            let result = context.while_loop(
                2,
                None,
                allocation,
                |condition, state| {
                    state[0].read()?;
                    condition.lift(ArrayIrValue::Array(Array::scalar(false)?))
                },
                |_, state| Ok(state),
            )?;
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &result)?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "while", reason })
                if reason == "loop conditions cannot access tensor memory",
        ));

        // An ordinary write cannot target a tensor memory accumulator, even through a loop carry.
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
            let destination = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?;
            let inputs = vec![destination[0].clone(), references[0].clone()];
            let state = context.for_loop(0..2, None, inputs, |_, state| {
                state[0].write(&state[1].read()?)?;
                Ok(state)
            })?;
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &state[..1])?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "reference_write", reason })
                if reason == "only tensor memory operations may use their allocations and completion tokens",
        ));
    }

    #[test]
    fn test_plan_new_tmem_packed_input() {
        // An `F16` accumulator has one element per column and a left-hand side input has two, but both have the same
        // reference type. Validation must distinguish the allocations, including through a loop.
        let matrix = ArrayType::new_static(DataType::F16, [128, 32]);
        let square = ArrayType::new_static(DataType::F16, [32, 32]);
        let parameters =
            [matrix, square].map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let input = TmemOperation::AllocateInput { rows: 128, columns: 32, data_type: DataType::F16 };
        let accumulator = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F16 };
        let product = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };
        let product_left_in_tmem = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: true };
        let destination = "matrix destination must be an accumulator instead of a left input allocation";
        for (operation, allocations, expected) in [
            (TmemOperation::Load, [accumulator, accumulator], None),
            (TmemOperation::Load, [accumulator, input], None),
            (TmemOperation::Copy, [accumulator, input], None),
            (
                TmemOperation::Copy,
                [input, accumulator],
                Some("an `F16` accumulator requires a store because a copy packs two elements per column"),
            ),
            (product, [input, accumulator], None),
            (product, [accumulator, input], Some(destination)),
            (product_left_in_tmem, [input, accumulator], None),
            (product_left_in_tmem, [input, input], Some(destination)),
            (
                product_left_in_tmem,
                [accumulator, accumulator],
                Some("matrix left input must be a left input allocation instead of an accumulator or scales"),
            ),
        ] {
            let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let matrix = references[0].read()?;
                let square = references[1].read()?;
                let mut state = Vec::new();
                for allocate in allocations {
                    let allocation = bind(allocate, &[])?.remove(0);
                    bind(TmemOperation::Store, &[matrix.clone(), allocation.clone()])?;
                    state.push(allocation);
                }

                let state = context.for_loop(0..2, None, state, |_, state| Ok(state))?;
                let inputs = match operation {
                    TmemOperation::Load => vec![state[1].clone()],
                    TmemOperation::Copy => vec![matrix, state[1].clone()],
                    _ => {
                        let left = if operation.left_in_tmem() { state[0].clone() } else { matrix };
                        vec![left, square, state[1].clone()]
                    }
                };
                let outputs = bind(operation, &inputs)?;
                if operation != TmemOperation::Load {
                    bind(TmemOperation::Commit, &outputs)?;
                    bind(TmemOperation::Wait, &outputs)?;
                }
                for allocation in state {
                    bind(TmemOperation::Release, &[allocation])?;
                }
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let result = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            let reason = result.err().map(|error| match error.into_cause() {
                Error::Unsupported { operation: name, reason } if name == operation.name() => reason,
                error => panic!("unexpected error {error}"),
            });
            assert_eq!(reason.as_deref(), expected);
        }
    }

    #[test]
    fn test_plan_new_tmem_packed_input_scales() {
        // An `F8E4M3FN` reference type can describe both scales and a left-hand side input. Validation must check how
        // the allocation was created.
        let parameters = [(DataType::F8E4M3FN, [128, 64]), (DataType::F8E5M2, [64, 128]), (DataType::U8, [128, 512])]
            .map(|(data_type, shape)| {
                KernelParameter::whole_array(ArrayType::new_static(data_type, shape), KernelParameterAccess::ReadOnly)
                    .unwrap()
            });
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let input = TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F8E4M3FN };
        let scales = TmemOperation::AllocateScales { rows: 128, blocks: 64, data_type: DataType::F8E4M3FN };
        let dense = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: true };
        let scaled = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
        for (allocate, write, product, expected) in [
            (input, TmemOperation::Store, dense, None),
            (input, TmemOperation::Copy, dense, None),
            (scales, TmemOperation::CopyScales, scaled, None),
            (
                input,
                TmemOperation::CopyScales,
                dense,
                Some("a left input allocation requires a store or copy instead of a scale copy"),
            ),
            (scales, TmemOperation::Store, scaled, Some("tensor memory scales require a scale copy")),
            (scales, TmemOperation::Copy, scaled, Some("tensor memory scales require a scale copy")),
            (
                input,
                TmemOperation::Store,
                scaled,
                Some("matrix scales must be scale allocations instead of left input allocations"),
            ),
            (
                scales,
                TmemOperation::CopyScales,
                dense,
                Some("matrix left input must be a left input allocation instead of an accumulator or scales"),
            ),
        ] {
            let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let finish = |tokens: Vec<_>| -> Result<_, ProgramError> {
                    for token in tokens {
                        bind(TmemOperation::Commit, std::slice::from_ref(&token))?;
                        bind(TmemOperation::Wait, &[token])?;
                    }
                    Ok(())
                };

                let accumulator = TmemOperation::Allocate { rows: 128, columns: 128, data_type: DataType::F32 };
                let destination = bind(accumulator, &[])?.remove(0);
                let allocation = bind(allocate, &[])?.remove(0);
                finish(bind(write, &[references[0].read()?, allocation.clone()])?)?;
                let inputs = if product == scaled {
                    let packed = references[2].read()?;
                    vec![packed.clone(), packed, allocation.clone(), allocation.clone(), destination.clone()]
                } else {
                    vec![allocation.clone(), references[1].read()?, destination.clone()]
                };
                finish(bind(product, &inputs)?)?;
                bind(TmemOperation::Release, &[allocation])?;
                bind(TmemOperation::Release, &[destination])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let result = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            let reason = result.err().map(|error| match error.into_cause() {
                Error::Unsupported { reason, .. } => reason,
                error => panic!("unexpected error {error}"),
            });
            assert_eq!(reason.as_deref(), expected);
        }
    }

    #[test]
    fn test_validate_tmem_product_sparse_fp4() {
        let product = TmemOperation::MmaSparseBlockScaled { accumulate: false.into() };
        for tiles in [1, 2] {
            // Each selector addresses a packed pair on 10.0 and an individual element on 10.7. Both products
            // have 256 logical contraction positions, so the latter needs twice as many selector tiles.
            let metadata = ArrayType::new_static(DataType::U8, [1, tiles, 128, 16]);
            let inputs = [
                matrix(DataType::U8, 128, 64),
                matrix(DataType::U8, 32, 128),
                matrix(DataType::F8E4M3FN, 128, 8),
                matrix(DataType::F8E4M3FN, 32, 8),
                Array::new(metadata, vec![0x44; tiles * 128 * 16]).unwrap(),
                matrix(DataType::F32, 128, 32),
            ];
            let definition = tmem_product(product, &inputs, 5, TmemOperation::Load, false, 1);
            let kernel = definition.verify().unwrap();
            for minor in [0, 7] {
                let target = Target::new(10, minor)
                    .unwrap()
                    .with_ptx_version(9, 4)
                    .with_maximum_shared_memory_bytes(96 * 1024)
                    .unwrap();
                let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new());
                if (minor == 7) == (tiles == 2) {
                    plan.unwrap();
                } else {
                    let expected = if minor == 7 {
                        "sparse FP4 products on compute capability 10.7 require 2:4 selectors"
                    } else {
                        "sparse FP4 products outside compute capability 10.7 require 4:8 selectors"
                    };
                    assert!(matches!(
                        plan.map_err(Error::into_cause),
                        Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_sparse_block_scaled", reason })
                            if reason == expected,
                    ));
                }
            }
        }

        // Four scales cover 256 logical positions, or 64 positions each. Only 10.7 supports scales this sparse.
        let inputs = [
            matrix(DataType::U8, 128, 64),
            matrix(DataType::U8, 32, 128),
            matrix(DataType::F8E4M3FN, 128, 4),
            matrix(DataType::F8E4M3FN, 32, 4),
            Array::new(ArrayType::new_static(DataType::U8, [1, 1, 128, 16]), vec![0x44; 128 * 16]).unwrap(),
            matrix(DataType::F32, 128, 32),
        ];
        let definition = tmem_product(product, &inputs, 5, TmemOperation::Load, false, 1);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new()).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_sparse_block_scaled", reason })
                if reason == "packed matrix products with `F8E5M3FNU` scales or `F8E4M3FN` scales per 32 elements \
                              (64 for sparse products) require compute capability 10.7",
        ));
    }

    #[test]
    fn test_plan_new_tmem_scaled_placement() {
        /// A verified product with an invalid physical placement or lifetime.
        enum Placement {
            GlobalDestination,
            GlobalScales,
            CopyToGlobal,
            AliasedScales,
            Unreleased,
        }

        let plan = |placement| {
            let data_type = DataType::F8E8M0FNU;
            let parameters = [
                (ArrayType::new_static(DataType::F8E4M3FN, [256, 32]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::F8E4M3FN, [32, 256]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(data_type, [256, 1]), KernelParameterAccess::ReadWrite),
                (ArrayType::new_static(DataType::F32, [256, 256]), KernelParameterAccess::ReadWrite),
            ];
            let call = KernelCallOperation::new(
                Grid::empty(),
                parameters
                    .into_iter()
                    .map(|(r#type, access)| KernelParameter::whole_array(r#type, access).unwrap())
                    .collect(),
            )
            .unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows: 256, columns: 256, data_type: DataType::F32 };
                let destination = if matches!(placement, Placement::GlobalDestination) {
                    references[3].clone()
                } else {
                    context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0)
                };

                // The right scale may alias the left in the logical program. In a two-block product only the left
                // scales are partitioned, so physical placement requires separate allocations.
                let copy_scales = |to_global| -> Result<_, ProgramError> {
                    let allocate = TmemOperation::AllocateScales { rows: 256, blocks: 1, data_type };
                    let scales = if to_global {
                        references[2].clone()
                    } else {
                        context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0)
                    };
                    let inputs = [references[2].read()?, scales.clone()];
                    let token = context.bind(Extension(Tmem(TmemOperation::CopyScales.into())), vec![], &inputs)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                    Ok(scales)
                };
                let left = copy_scales(false)?;
                let right = match placement {
                    Placement::GlobalDestination | Placement::Unreleased => copy_scales(false)?,
                    Placement::GlobalScales => references[2].clone(),
                    Placement::CopyToGlobal => copy_scales(true)?,
                    Placement::AliasedScales => left.clone(),
                };

                let inputs = [references[0].read()?, references[1].read()?, left, right, destination];
                let operation = TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false };
                let token = context.bind(Extension(Tmem(operation.into())), vec![], &inputs)?;
                context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
            Plan::new(&kernel, &target, &options, &KernelSchedule::default()).map_err(Error::into_cause)
        };

        assert!(matches!(
            plan(Placement::GlobalDestination),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "matrix destination must be a live direct tensor memory allocation",
        ));
        assert!(matches!(
            plan(Placement::GlobalScales),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "matrix scales must be live direct tensor memory allocations",
        ));
        assert!(matches!(
            plan(Placement::CopyToGlobal),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.copy_scales", reason })
                if reason == "scale destination must be a live direct tensor memory allocation",
        ));
        assert!(matches!(
            plan(Placement::AliasedScales),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "left and right scales in a two-block product require separate tensor memory allocations",
        ));

        // Three allocations remain live. Always report the accumulator, which precedes both scale allocations.
        assert!(matches!(
            plan(Placement::Unreleased),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "every tensor memory allocation must be explicitly released before kernel exit",
        ));
    }

    #[test]
    fn test_plan_new_tmem_scale_slices() {
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let data_type = DataType::F8E8M0FNU;
        for blocks in [1, 2] {
            // One block can share the scales between both matrices and products of different widths. In a
            // cluster, the right scales cover all 256 output columns, split between two warp pairs, while the
            // left scales must occupy a separate allocation partitioned between the blocks.
            let (rows, columns, products): (u16, u16, &[(u16, u16)]) =
                if blocks == 1 { (128, 16, &[(8, 132), (16, 4)]) } else { (256, 256, &[(256, 4)]) };
            let mut arrays = vec![ArrayType::new_static(data_type, [usize::from(rows), 136])];
            if blocks == 2 {
                arrays.push(ArrayType::new_static(data_type, [128, 4]));
            }
            for &(width, scales) in products {
                let bytes = usize::from(scales) * 8;
                arrays.push(ArrayType::new_static(DataType::U8, [128, bytes]));
                arrays.push(ArrayType::new_static(DataType::U8, [usize::from(width), bytes]));
            }

            let parameters = arrays
                .into_iter()
                .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
                .collect();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let finish = |token: Vec<_>| {
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)
                };
                let mut parameters = references.iter();
                let mut copy = |rows, blocks| -> Result<_, ProgramError> {
                    let allocate = TmemOperation::AllocateScales { rows, blocks, data_type };
                    let scales = bind(allocate, &[])?.remove(0);
                    finish(bind(TmemOperation::CopyScales, &[parameters.next().unwrap().read()?, scales.clone()])?)?;
                    Ok(scales)
                };

                let right = copy(rows, 136)?;
                let sum = TmemOperation::Allocate { rows: 128, columns, data_type: DataType::F32 };
                let sum = bind(sum, &[])?.remove(0);
                let left = if blocks == 1 { right.clone() } else { copy(128, 4)? };
                for &(width, scales) in products {
                    let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
                    let mut access = product.with_slice(3, TmemSlice::new(136 - scales, scales)?)?;
                    if blocks == 1 {
                        access = access.with_slice(2, TmemSlice::new(0, scales)?)?;
                        access = access.with_slice(4, TmemSlice::new(0, width)?)?;
                    }

                    let inputs = [
                        parameters.next().unwrap().read()?,
                        parameters.next().unwrap().read()?,
                        left.clone(),
                        right.clone(),
                        sum.clone(),
                    ];
                    finish(context.bind(Extension(GpuOperation::Tmem(access)), vec![], &inputs)?)?;
                }

                if blocks == 2 {
                    bind(TmemOperation::Release, &[left])?;
                }
                bind(TmemOperation::Release, &[sum])?;
                bind(TmemOperation::Release, &[right])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch);
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();
            let columns = plan.matrix.columns.values().sum::<usize>();
            assert_eq!(columns, if blocks == 1 { 256 + 32 } else { 256 + 128 + 32 });
        }
    }

    #[test]
    fn test_row_scales() {
        // Copy scales before the loop, then use them through loop carries. Selecting half the columns doubles
        // the number of elements per scale without changing the allocation.
        let data_type = DataType::F8E4M3FN;
        let parameters = [
            ArrayType::new_static(DataType::U8, [128, 128]),
            ArrayType::new_static(DataType::U8, [32, 128]),
            ArrayType::new_static(data_type, [128, 16]),
        ]
        .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let plan = |target: &Target, shared, sliced| {
            let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let sum = bind(allocate, &[])?.remove(0);
                let copy = || -> Result<_, ProgramError> {
                    let allocate = TmemOperation::AllocateScales { rows: 128, blocks: 16, data_type };
                    let scales = bind(allocate, &[])?.remove(0);
                    let token = bind(TmemOperation::CopyScales, &[references[2].read()?, scales.clone()])?;
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)?;
                    Ok(scales)
                };
                let state = vec![references[0].read()?, references[1].read()?, copy()?, copy()?, sum];
                let state = context.for_loop(0..2, None, state, |index, state| {
                    let context = index.context();
                    let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
                    let operation = if sliced {
                        let slice = TmemSlice::new(0, 8)?;
                        GpuOperation::Tmem(product.with_slice(2, slice)?.with_slice(3, slice)?)
                    } else {
                        Tmem(product.into())
                    };
                    let mut inputs = state.clone();
                    if shared {
                        inputs[3] = inputs[2].clone();
                    }
                    let token = context.bind(Extension(operation), vec![], &inputs)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                    Ok(state)
                })?;
                for allocation in &state[2..] {
                    bind(TmemOperation::Release, std::slice::from_ref(allocation))?;
                }
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, target, &Options::default(), &KernelSchedule::new()).map_err(Error::into_cause)
        };

        let target = Target::new(10, 7).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        assert!(plan(&target, false, false).unwrap().matrix.row_scales.is_empty());
        let target = target.with_ptx_version(9, 4);
        // The allocation, loop input and loop result must all use the same layout.
        let scales = plan(&target, false, false).unwrap().matrix.row_scales;
        assert_eq!(scales.len(), 3);
        assert!(plan(&target, true, false).unwrap().matrix.row_scales.is_empty());
        assert!(plan(&target, false, true).unwrap().matrix.row_scales.is_empty());

        let target = Target::new(10, 3).unwrap();
        assert!(matches!(
            plan(&target, false, true),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_nvfp4", reason })
                if reason == "packed matrix products with `F8E5M3FNU` scales or `F8E4M3FN` scales per 32 elements \
                              (64 for sparse products) require compute capability 10.7",
        ));
    }

    #[test]
    fn test_plan_tensor_allocations_row_scales() {
        let target = Target::new(10, 7)
            .unwrap()
            .with_ptx_version(9, 4)
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
        for (columns, rows, expected) in [(32, 32, 32), (64, 64, 32), (64, 256, 64)] {
            // A row of 32 scales occupies eight columns in the compact row layout. The smallest allocation holds 32.
            // A padded right matrix with 256 rows needs 64 columns and forces the preceding allocation to match.
            let inputs = [
                matrix(DataType::U8, 256, 256),
                matrix(DataType::U8, columns, 256),
                matrix(DataType::F8E5M3FNU, 256, 32),
                matrix(DataType::F8E5M3FNU, rows, 32),
                matrix(DataType::F32, 256, columns),
            ];
            let definition = tmem_product(product, &inputs, 2, TmemOperation::Load, false, 1);
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
            let matrix = &plan.matrix;
            assert_eq!(matrix.row_scales.len(), 1);
            let left = matrix.row_scales.iter().next().unwrap();
            assert_eq!(matrix.columns[left], expected);
            assert_eq!(matrix.live_columns[&left.region()], columns + 2 * expected);
        }
    }

    #[test]
    fn test_plan_new_tmem_scale_capacity() {
        // Two disjoint sets of 132 scales require all 512 columns, whether in one allocation or two.
        let call = tmem_definition(Grid::empty(), &[32]).operation().clone();
        for sets in [&[132, 132][..], &[264]] {
            let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let mut live = Vec::new();
                for &blocks in sets {
                    let scales = TmemOperation::AllocateScales { rows: 128, blocks, data_type: DataType::F8E8M0FNU };
                    live.push(bind(scales, &[])?);
                }
                live.push(bind(TmemOperation::Allocate { rows: 128, columns: 8, data_type: DataType::F32 }, &[])?);
                for allocation in live {
                    bind(TmemOperation::Release, &allocation)?;
                }
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            let error = plan.err().expect("an accumulator must exceed the remaining capacity").into_cause();
            assert!(
                matches!(
                    &error,
                    Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason }
                        if reason == "live tensor memory allocations exceed 512 columns per CTA",
                ),
                "{error}"
            );
        }
    }

    #[test]
    fn test_plan_new_tmem_scale_copy() {
        // Both unsigned formats copy the same bytes. The target restriction applies only at the product.
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        for data_type in [DataType::F8E8M0FNU, DataType::F8E5M3FNU] {
            let definition = scale_definition(data_type, true, None);
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();
            assert!(plan.uses_tmem);
            assert_eq!(plan.shared_memory.bytes, 664);
            assert_eq!(
                plan.instruction_scratch.iter().map(|(_, types)| types.clone()).collect::<Vec<_>>(),
                vec![vec![ArrayType::new_static(DataType::U8, [512])]],
            );
        }
    }

    #[test]
    fn test_plan_new_tmem_signed_scale_storage() {
        let definition = scale_definition(DataType::F8E4M3FN, true, None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();

        let signs = ArrayType::new_static(DataType::U8, [128, 1]);
        let transport = ArrayType::new_static(DataType::U8, [512]);
        assert_eq!(plan.shared_memory.bytes, 920);
        assert_eq!(
            plan.shared_memory.buffers.iter().map(|&(_, alignment)| alignment).collect::<Vec<_>>(),
            [16, 16, 16, 256, 256],
        );
        assert_eq!(
            plan.instruction_scratch.iter().map(|(_, types)| types.clone()).collect::<Vec<_>>(),
            vec![vec![signs], vec![transport]],
        );

        assert!(matches!(
            Plan::new(&kernel, &target, &options, &KernelSchedule::default().with_maximum_scratch_bytes(919),),
            Err(Error::SharedMemory { required: 920, maximum: 919 }),
        ));
    }

    #[test]
    fn test_plan_new_tmem_pending_scalar_read() {
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();

        // A scalar literal stays in a register. Reading a reshaped vector would require a block barrier between the
        // commit and wait.
        let uniform = scale_definition(DataType::F8E8M0FNU, true, Some(Array::scalar(1i32).unwrap()));
        Plan::new(&uniform.verify().unwrap(), &target, &options, &schedule).unwrap();

        let shared = scale_definition(DataType::F8E8M0FNU, true, Some(Array::vector(vec![1i32]).unwrap()));
        let result = Plan::new(&shared.verify().unwrap(), &target, &options, &schedule);
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected a rejection at the shared scalar conversion");
        };
        assert_eq!(location.instruction(), InstructionId::new(shared.body().entry_region_ref().id(), 5));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "dimension_from_scalar", reason }
                if reason == "wait for the pending tensor memory operation before synchronizing the block",
        ));
    }

    #[test]
    fn test_plan_new_tmem_pending_barriers() {
        let parameters = [
            (DataType::F16, [128, 16], KernelParameterAccess::ReadOnly),
            (DataType::F16, [16, 32], KernelParameterAccess::ReadOnly),
            (DataType::F32, [128, 32], KernelParameterAccess::ReadOnly),
            (DataType::F32, [128, 32], KernelParameterAccess::ReadWrite),
        ]
        .map(|(data_type, shape, access)| {
            KernelParameter::whole_array(ArrayType::new_static(data_type, shape), access).unwrap()
        });
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();
        let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
        let product = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };

        // Stage one instruction that needs a block barrier before or after the commit of a product. The Boolean value
        // tells whether the instruction can run after the commit.
        for (name, accepted) in [
            ("mosaic_gpu.tmem.load", true),
            ("mosaic_gpu.tmem.load_reduce", true),
            ("exp", true),
            ("reference_write", true),
            (TILE_STORE_OPERATION_NAME, true),
            ("while", false),
            ("condition", false),
            ("mosaic_gpu.tmem.mma", false),
            ("mosaic_gpu.tmem.allocate", false),
            ("mosaic_gpu.tmem.release", false),
            ("mosaic_gpu.tmem.store", false),
            ("reference_read", false),
        ] {
            for committed in [false, true] {
                let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
                    let context = references[0].context();
                    let bind = |operation: TmemOperation, values: &[_]| {
                        context.bind(Extension(Tmem(operation.into())), vec![], values)
                    };
                    let output = &references[3];
                    let left = references[0].read()?;
                    let right = references[1].read()?;
                    let data = references[2].read()?;
                    let zero = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()))?;
                    let predicate = context.lift(ArrayIrValue::Array(Array::scalar(true)?))?;
                    let accumulator = bind(allocate, &[])?.remove(0);
                    let other = bind(allocate, &[])?.remove(0);
                    bind(TmemOperation::Store, &[data.clone(), other.clone()])?;

                    let token = bind(product, &[left.clone(), right.clone(), accumulator.clone()])?;
                    if committed {
                        bind(TmemOperation::Commit, &token)?;
                    }
                    let results = match name {
                        "mosaic_gpu.tmem.load" => bind(TmemOperation::Load, std::slice::from_ref(&other))?,
                        "mosaic_gpu.tmem.load_reduce" => {
                            let load = TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: false };
                            bind(load, std::slice::from_ref(&other))?
                        }
                        "exp" => context.bind(ArrayOperation::Exp(ExpOperation::new()), vec![], &[data])?,
                        "reference_write" => {
                            output.write(&data)?;
                            vec![]
                        }
                        TILE_STORE_OPERATION_NAME => {
                            let store = TileStoreOperation::new(vec![128, 32], BoundaryPolicy::InBounds)?;
                            context.bind(store, vec![], &[output.clone(), zero.clone(), zero, data])?
                        }
                        "while" => context.for_loop(0..2, None, vec![output.clone(), data], |_, state| {
                            state[0].write(&state[1])?;
                            Ok(state)
                        })?,
                        "condition" => vec![predicate.condition(
                            |inputs: Vec<_>| Ok(inputs[0].clone()),
                            |inputs: Vec<_>| Ok(inputs[1].clone()),
                            vec![data.clone(), data],
                        )?],
                        "mosaic_gpu.tmem.mma" => bind(product, &[left, right, other.clone()])?,
                        "mosaic_gpu.tmem.allocate" => bind(allocate, &[])?,
                        "mosaic_gpu.tmem.release" => bind(TmemOperation::Release, std::slice::from_ref(&other))?,
                        "mosaic_gpu.tmem.store" => bind(TmemOperation::Store, &[data, other.clone()])?,
                        "reference_read" => vec![output.read()?],
                        _ => unreachable!(),
                    };
                    if !committed {
                        bind(TmemOperation::Commit, &token)?;
                    }
                    bind(TmemOperation::Wait, &token)?;

                    // Use the results after the wait, since tracing removes unused instructions without effects.
                    match name {
                        "mosaic_gpu.tmem.mma" => {
                            bind(TmemOperation::Commit, &results)?;
                            bind(TmemOperation::Wait, &results)?;
                        }
                        "mosaic_gpu.tmem.allocate" => {
                            bind(TmemOperation::Release, &results)?;
                        }
                        "while" => (),
                        _ => results.first().map_or(Ok(()), |result| output.write(result))?,
                    }
                    if name != "mosaic_gpu.tmem.release" {
                        bind(TmemOperation::Release, &[other])?;
                    }
                    bind(TmemOperation::Release, &[accumulator])?;
                    Ok(())
                })
                .unwrap();

                let entry = definition.body().entry_region_ref();
                let names = entry.instructions().iter().map(|instruction| instruction.operation().name());
                let names = names.collect::<Vec<_>>();
                let issue = names.iter().position(|&name| name == product.name()).unwrap();
                let index = issue + 1 + usize::from(committed);
                assert_eq!(names[index], name);

                let kernel = definition.verify().unwrap();
                let rejection = Plan::new(&kernel, &target, &options, &schedule).err().map(|error| match error {
                    Error::Instruction { location, source } => match *source {
                        Error::Unsupported { operation, reason } => (location.instruction(), operation, reason),
                        error => panic!("unexpected error {error}"),
                    },
                    error => panic!("unexpected error {error}"),
                });
                let reason = "wait for the pending tensor memory operation before synchronizing the block";
                let expected =
                    (!accepted || !committed).then(|| (InstructionId::new(entry.id(), index), name, reason.to_owned()));
                assert_eq!(rejection, expected);
            }
        }
    }

    #[test]
    fn test_plan_new_tmem_requires_release() {
        let definition = scale_definition(DataType::F8E8M0FNU, false, None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let result = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected an error at the unreleased scale allocation");
        };
        let entry = definition.body().entry_region_ref();
        assert_eq!(location.instruction(), InstructionId::new(entry.id(), 1));
        assert_eq!(location.provenance(), entry.instructions()[1].provenance());
        assert_eq!(location.provenance().as_scope().unwrap().0.name(), "scales");
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate_scales", reason }
                if reason == "every tensor memory allocation must be explicitly released before kernel exit",
        ));
    }
}
