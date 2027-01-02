//! Pipelines of `mma.sync` products that keep their results in registers.
//!
//! Each warp owns 16 rows of every result. A thread holds four elements of each 16-by-8 fragment, in the layout that
//! the instruction defines (refer to the [`mma`] module). The following table shows the owner of each element in a
//! fragment. Each number is a thread of the warp. The lower eight rows repeat the upper eight.
//!
//! ```text
//!  column     0    1    2    3    4    5    6    7
//!          ┌─────────┬─────────┬─────────┬─────────┐
//!  row 0   │    0    │    1    │    2    │    3    │   thread = 4 × (row % 8) + column / 2
//!  row 1   │    4    │    5    │    6    │    7    │
//!    ⋮     │    ⋮    │    ⋮    │    ⋮    │    ⋮    │
//!  row 7   │   28    │   29    │   30    │   31    │
//!          └─────────┴─────────┴─────────┴─────────┘
//! ```
//!
//! Two neighboring fragments of a projection hold 16 elements of each row. This is also the layout of the left-hand
//! side input of the next product, so a computed matrix becomes an input without leaving the registers.
//!
//! # Roles
//!
//! A block consists of computation warps followed by one copy warp. The computation warps form groups. Every group
//! covers all rows, and each one owns an equal part of the columns of a wide sum. The groups repeat the projections
//! that the sum needs, which costs less than an exchange of the rows through shared memory. The following figure shows
//! the warps of a block with 32 rows, two groups and one copy warp.
//!
//! ```text
//!              columns 0..128   columns 128..256
//!            ┌────────────────┬─────────────────┐
//!  rows 0..16│     warp 0     │     warp 2      │
//!            ├────────────────┼─────────────────┤    warp 4 copies the input tiles
//! rows 16..32│     warp 1     │     warp 3      │
//!            └────────────────┴─────────────────┘
//! ```
//!
//! # Overlap
//!
//! Shared memory holds the inputs that stay the same in every iteration and a ring of slots for the others. The copy
//! warp fills slot `i % stages` for iteration `i` while the computation warps read the slots of earlier iterations.
//!
//! ```text
//! copy warp         copy 0 │ copy 1 │ wait for the release of slot 0, copy 2 │ ...
//! computation warps          wait for slot 0, products, release │ wait for slot 1, products, release │ ...
//! ```
//!
//! A transaction barrier per slot announces its tiles, and a second barrier per slot collects one arrival from each
//! computation warp once the warp has read the tiles. [`ProductSynchronization`] replays both.
//!
//! # Tiles in Halves
//!
//! If neither whole tiles nor the ordinary lowering fit in shared memory, the largest tile can arrive in two halves
//! along the contraction of the product that reads it. The halves have a second ring with its own barriers. It has one
//! slot less than the halves of all stages, so it holds fewer complete tiles than the caller requested. All other tiles
//! keep their stages.
//!
//! ```text
//! copy warp         other tiles 0 │ half 0 of tile 0 │ half 1 of tile 0 │ other tiles 1 │ half 0 of tile 1 │ ...
//! computation warps   wait for the other tiles 0 │ half 0, product, release │ half 1, product, release │ ...
//! ```
//!
//! The second part of the product continues with the sums of the first one, so the instructions and their order are the
//! same as for a whole tile. The product has to read its other input on demand and accumulate all fragments of a warp
//! together, and nothing else can read the split tile. [`FragmentPipeline::split_copies`] checks these conditions.
//!
//! # Order of Operations
//!
//! Every element is the result of the same sequence of operations as in the ordinary lowering. A contraction starts at
//! zero and visits its inputs in order, 16 elements per instruction. The result is then added to the running sum. A
//! reduction over the columns of a row passes its partial result from thread to thread, in the order of the columns.
//!
//! # Resources
//!
//! [`Plan::plan_fragments`] chooses the number of groups. An estimate of the registers per thread excludes groups that
//! are too wide. Among the others, it selects the one with the fewest matrix instructions per tensor core. A streaming
//! multiprocessor has four of them, so more than four warps only repeat the products that the groups have in common. Of
//! several equal choices, the smallest block wins. The ring has the number of stages that the caller requested, limited
//! only by the iterations of the loop and the largest ring. The tiles belong to the kernel, so the compiler never
//! selects smaller ones. It only splits a copy if neither the whole tiles nor the ordinary lowering fit.
//!
//! # Admission
//!
//! The pipeline replaces the ordinary lowering of the whole kernel, so it must emit every effect itself. It only
//! accepts the following instructions. Any other one keeps the ordinary lowering, and [`Plan::product_fallback`] has
//! its position.
//!
//!   | Region                | Instruction                                            | Emission                      |
//!   | --------------------- | ------------------------------------------------------ | ----------------------------- |
//!   | Body                  | Loads and stores of tiles that [`Pipeline`] owns       | Copy warp, computation warps  |
//!   | Body                  | Products and the operations on their results           | Registers                     |
//!   | Body                  | Other array operations without storage                 | On demand in each thread      |
//!   | Body                  | Operations without effects that no result needs        | None                          |
//!   | Entry, before loop    | Loads of whole parameters and tiles                    | Ordinary lowering             |
//!   | Entry                 | Array operations without storage, dimension arithmetic | Ordinary lowering             |
//!   | Entry, after loop     | Operations on results of the loop                      | Registers                     |
//!   | Entry, after loop     | One store of a result to each parameter                | Computation warps             |
//!
//! Registers hold either one element per row or rows of complete fragments. The operations on them are element-wise
//! operations on arrays of equal shapes, where a matrix with one column can also repeat along the columns of another
//! matrix, reshapes, reductions over the columns of a matrix, and broadcasts that repeat each row. Another product
//! can also read such a matrix as its left-hand side input.
//!
//! A kernel also keeps the ordinary lowering if the pipeline needs more registers or shared memory than the block has.

use std::collections::{HashMap, HashSet};
use std::iter;
use std::rc::Rc;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, Atom, AtomId, DataType, EffectClass,
    InstructionId, Operation as CoreOperation, ReductionKind, ReferenceAccessOperation, RegionRef, Typed, ValueId,
};
use ryft_kernels::{GridExecution, KernelExtension, KernelOperation, VerifiedKernel};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::{arith, memref, nvvm, scf};
use ryft_mlir::{Block, DetachedBlock, Operation, Type, Value};

use crate::kernels::gpu::lowering::arrays::{is_pointwise, reduction_identity, splat, warp_extremum_width};
use crate::kernels::gpu::lowering::memory::{TmaLoad, descriptor_capacity};
use crate::kernels::gpu::lowering::mma::{self, WARP_ROWS, peak_registers, register_limit};
use crate::kernels::gpu::lowering::module::{element_type, memref_type};
use crate::kernels::gpu::lowering::pipeline::{
    MATRIX_ALIGNMENT, MatrixCopy, Pipeline, capture_starts, plan_product_loop, source_parameter,
};
use crate::kernels::gpu::lowering::validation::array_type;
use crate::kernels::gpu::lowering::{
    Buffer, EntrySchedule, KernelValue, LoopLoad, Lowered, Lowering, Participants, Plan, Reference, ScalarView,
    SharedMemory, Storage, append, shape,
};
use crate::kernels::gpu::operations::GpuExtension;
use crate::kernels::gpu::scheduling::roles::ProductRoles;
use crate::kernels::gpu::scheduling::single_block::copies as copy_actions;
use crate::kernels::gpu::synchronization::{ProductAction, ProductBarrier, ProductRole, ProductSynchronization};
use crate::kernels::gpu::{Error, LoopResources, LoopSchedule, MAXIMUM_COPY_GROUPS, Options, Target};

/// Largest number of computation warps in a block.
const MAXIMUM_WARPS: usize = 16;

/// Tensor cores of a streaming multiprocessor. Warps with the same index modulo this number share one of them.
const TENSOR_CORES: usize = 4;

/// Elements along the contraction that one `mma.sync` instruction consumes.
const CONTRACTION: usize = 16;

/// Columns of one fragment.
const COLUMNS: usize = 8;

/// Registers for addresses, loop counters and temporary values that the estimate does not count one by one.
///
/// With this number, the estimate was between 2 registers below and 49 registers above the smallest limit at which
/// `ptxas` 13.0 compiled a module for `sm_120a` without spills. This covers nineteen modules with tiles of 16 or 32
/// queries and keys. The allocator can still spill at some larger limits, so only its output shows whether a kernel
/// spills.
const WORKING_REGISTERS: usize = 56;

/// Returns whether each thread can evaluate any element of the result by itself, without shared memory or a barrier.
///
/// This list is deliberately explicit and only has operations whose results the device tests compare with the host. Any
/// other operation keeps the ordinary lowering of the whole kernel.
fn evaluates_on_demand<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    index: usize,
) -> bool {
    let instruction = &region.instructions()[index];
    let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else { return false };
    match operation {
        ArrayOperation::Zero(_)
        | ArrayOperation::One(_)
        | ArrayOperation::Constant(_)
        | ArrayOperation::Iota(_)
        | ArrayOperation::Transpose(_)
        | ArrayOperation::Reshape(_)
        | ArrayOperation::Broadcast(_) => true,
        // An extremum that a warp computes together ends with a block barrier, which the copy warp would not reach.
        ArrayOperation::Reduce(reduction) => {
            matches!(
                reduction.kind(),
                ReductionKind::Sum | ReductionKind::Product | ReductionKind::Max | ReductionKind::Min
            ) && warp_extremum_width(32, &array_type(region, instruction.inputs()[0]), reduction).is_none()
        }
        operation => is_pointwise(operation),
    }
}

/// Arrangement of the elements of an array across the registers of a group of warps.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum FragmentLayout {
    /// One element per row. Four threads of a warp hold copies of the same element.
    Rows,

    /// Rows of `columns` elements that are divided into fragments.
    Matrix {
        /// Elements per row of the whole array.
        columns: usize,

        /// Whether each group of warps owns only its part of the columns.
        split: bool,
    },
}

impl FragmentLayout {
    /// Returns the number of fragments of each warp if the block has the given number of `groups`.
    fn fragments(self, groups: usize) -> usize {
        match self {
            Self::Rows => 1,
            Self::Matrix { columns, split } => columns / COLUMNS / if split { groups } else { 1 },
        }
    }

    /// Returns the elements that each thread holds, in the order of the fragments.
    fn elements(self, groups: usize) -> impl Iterator<Item = Element> {
        let pairs = if self == Self::Rows { 1 } else { 2 };
        (0..self.fragments(groups)).flat_map(move |fragment| {
            (0..2).flat_map(move |half| (0..pairs).map(move |pair| Element { fragment, half, pair }))
        })
    }
}

/// Position of one element in the registers of a thread.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct Element {
    /// Fragment within the columns of the warp.
    fragment: usize,

    /// Whether the element belongs to the upper (0) or to the lower (1) eight rows of the warp.
    half: usize,

    /// Position within the two neighboring columns of the thread.
    pair: usize,
}

/// Analysis of the instructions in one region.
struct FragmentRegion {
    /// Layout of each atom in registers, or `None` if threads can evaluate any element of the atom on demand.
    layouts: Vec<Option<FragmentLayout>>,

    /// Instruction that produces each atom.
    producers: Vec<Option<usize>>,
}

/// A product whose right-hand side input arrives in two halves along the contraction.
struct SplitProduct {
    /// Position of the product in the loop body.
    position: usize,

    /// Copies of the first and the second half, which share one ring.
    copies: [Pipeline; 2],
}

/// A loop of `mma.sync` products whose copies run ahead, together with the stores that follow it.
pub(super) struct FragmentPipeline {
    /// Loop in the entry region.
    id: InstructionId,

    /// Ring of input tiles, without the one that belongs to [`Self::split`].
    copies: Pipeline,

    /// Product with a tile whose halves have their own ring, if the whole tiles of all stages do not fit.
    split: Option<SplitProduct>,

    /// One flag per entry instruction. The ordinary lowering emits the marked ones before the loop.
    setup: Vec<bool>,

    /// Rows of every result.
    rows: usize,

    /// Groups of warps that divide the columns of wide sums.
    groups: usize,

    /// Positions of the loop state that changes in every iteration, without the counter.
    carries: Vec<usize>,

    /// One flag per body instruction. Threads evaluate the marked ones on demand because a result needs them.
    demanded: Vec<bool>,

    /// Layouts of the loop body.
    body: FragmentRegion,

    /// Layouts of the entry region.
    entry: FragmentRegion,

    /// Estimated number of 32-bit registers per thread.
    registers: usize,
}

/// Groups elements that must be divided in the same way.
struct FragmentClasses {
    /// Parent of each element in a forest whose roots represent the classes.
    parents: Vec<usize>,

    /// Elements whose class needs complete rows in every warp.
    complete: Vec<usize>,
}

impl FragmentClasses {
    /// Returns the representative of the class of `index`.
    fn find(&self, mut index: usize) -> usize {
        while self.parents[index] != index {
            index = self.parents[index];
        }
        index
    }

    /// Merges the classes of two elements.
    fn join(&mut self, left: usize, right: usize) {
        let (left, right) = (self.find(left), self.find(right));
        self.parents[left] = right;
    }
}

impl FragmentRegion {
    /// Finds the atoms that depend on a product and checks that each of them can stay in registers.
    ///
    /// # Parameters
    ///
    ///   - `region`: Region to analyze.
    ///   - `rows`: Rows of every product.
    ///   - `layouts`: Layouts of the atoms that exist before the first instruction.
    ///   - `offset`: Index of the first atom of this region in `classes`.
    ///   - `classes`: Receives the relations between the columns of different atoms.
    fn new<Extension: KernelExtension>(
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: usize,
        mut layouts: Vec<Option<FragmentLayout>>,
        offset: usize,
        classes: &mut FragmentClasses,
    ) -> Result<Self, (InstructionId, &'static str)> {
        let mut producers = vec![None; region.atoms().len()];
        for (index, instruction) in region.instructions().iter().enumerate() {
            let fail = |reason| (InstructionId::new(region.id(), index), reason);
            for output in instruction.outputs() {
                producers[output.index()] = Some(index);
            }

            let inputs = instruction.inputs();
            let depends = inputs.iter().any(|input| layouts[input.index()].is_some());
            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
                // The caller checks all loops, stores and other effects. Nothing else can consume a product.
                let consumes = matches!(
                    instruction.operation(),
                    KernelOperation::TileStore(_)
                        | KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_) | ArrayIrOperation::While(_))
                );

                if depends && !consumes {
                    return Err(fail("the operation cannot read a product from registers"));
                }

                continue;
            };

            let output = instruction.outputs()[0];
            let r#type = array_type(region, output);
            let count = r#type.element_count().ok().flatten();
            if let ArrayOperation::Dot(dot) = operation {
                let [left, right] = [inputs[0], inputs[1]];
                let axes = mma::matrix_axes(dot).ok_or_else(|| fail("the product has batch dimensions"))?;
                let shape = r#type.static_dimensions().unwrap_or_default();

                let &[height, columns] = shape.as_slice() else {
                    return Err(fail("the product does not return a matrix"));
                };

                if height != rows {
                    return Err(fail("all products must have the same number of rows"));
                }

                if contraction(region, index).is_none_or(|(extent, _)| !extent.is_multiple_of(CONTRACTION)) {
                    return Err(fail("the contraction of a product must consist of complete instructions"));
                }

                if layouts[right.index()].is_some() {
                    return Err(fail("the right-hand side input of a product depends on another product"));
                }

                if layouts[left.index()].is_some() {
                    if axes[0] != 1 {
                        return Err(fail("the left-hand side input of a product is the transpose of another product"));
                    }

                    classes.complete.push(offset + left.index());
                }

                layouts[output.index()] = Some(FragmentLayout::Matrix { columns, split: false });
                continue;
            }

            if !depends {
                continue;
            }

            if !matches!(
                r#type.data_type(),
                DataType::BF16 | DataType::F16 | DataType::F32 | DataType::I32 | DataType::U32 | DataType::Boolean
            ) {
                return Err(fail("registers cannot hold results with this data type"));
            }

            let layout = count
                .filter(|count| *count > 0 && count.is_multiple_of(rows))
                .map(|count| {
                    if count == rows {
                        FragmentLayout::Rows
                    } else {
                        FragmentLayout::Matrix { columns: count / rows, split: false }
                    }
                })
                .ok_or_else(|| fail("the result does not have complete rows"))?;
            let source = inputs.iter().find(|input| layouts[input.index()].is_some()).unwrap();
            let source_shape = array_type(region, *source).static_dimensions().unwrap_or_default();
            let shape = r#type.static_dimensions().unwrap_or_default();
            match operation {
                operation if is_pointwise(operation) => {
                    for input in inputs.iter().filter(|input| layouts[input.index()].is_some()) {
                        // A matrix with one column can repeat along the columns of another matrix. In every other
                        // case, an operation that stretches its input could pair different rows.
                        let input_shape = array_type(region, *input).static_dimensions().unwrap_or_default();
                        if input_shape == shape {
                            classes.join(offset + input.index(), offset + output.index());
                        } else if input_shape != [rows, 1] || shape.len() != 2 || shape[0] != rows {
                            return Err(fail("the inputs in registers have different shapes"));
                        }
                    }
                }
                ArrayOperation::Reshape(_) => classes.join(offset + source.index(), offset + output.index()),
                ArrayOperation::Broadcast(broadcast) => {
                    // Only the axis with the rows can have more than one element, and it has to stay the first one.
                    let axis = source_shape.iter().position(|&extent| extent == rows);
                    if layouts[source.index()] != Some(FragmentLayout::Rows)
                        || shape.first() != Some(&rows)
                        || axis.is_none_or(|axis| broadcast.output_axes()[axis] != 0)
                    {
                        return Err(fail("the broadcast does not repeat rows"));
                    }
                }
                ArrayOperation::Reduce(reduction) => {
                    let data_type = array_type(region, *source).data_type();
                    if source_shape.len() != 2
                        || source_shape[0] != rows
                        || reduction.axes() != [1]
                        || data_type.bit_width() != 32
                        || !matches!(
                            reduction.kind(),
                            ReductionKind::Sum | ReductionKind::Product | ReductionKind::Max | ReductionKind::Min
                        )
                    {
                        return Err(fail("the reduction is not a sum, a product or an extremum of complete rows"));
                    }
                    classes.complete.push(offset + source.index());
                }
                _ => return Err(fail("the operation cannot read a product from registers")),
            }

            layouts[output.index()] = Some(layout);
        }

        // Each thread owns two neighboring columns of a fragment.
        for (index, layout) in layouts.iter().enumerate() {
            if let Some(FragmentLayout::Matrix { columns, .. }) = layout
                && !columns.is_multiple_of(COLUMNS)
            {
                let id = InstructionId::new(region.id(), producers[index].unwrap_or_default());
                return Err((id, "the columns of a product do not form complete fragments"));
            }
        }

        Ok(Self { layouts, producers })
    }

    /// Divides the columns of every atom whose class satisfies `divisible`.
    fn split(&mut self, offset: usize, divisible: impl Fn(usize) -> bool) {
        for (index, layout) in self.layouts.iter_mut().enumerate() {
            if let Some(FragmentLayout::Matrix { split, .. }) = layout {
                *split = divisible(offset + index);
            }
        }
    }
}

/// Returns the extent of the contraction of a product and the axis of its right-hand side input that it consumes.
fn contraction<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    index: usize,
) -> Option<(usize, [usize; 2])> {
    let instruction = &region.instructions()[index];
    let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot))) = instruction.operation() else {
        return None;
    };
    let axes = mma::matrix_axes(dot)?;
    Some((array_type(region, instruction.inputs()[0]).static_dimensions()?[axes[0]], axes))
}

/// Returns the position of the only product that reads the given `tile` if the first half of the tile in row-major
/// order holds the first half of the contraction. Returns `None` if anything else reads the tile.
///
/// The product can read the tile through any sequence of reshapes and transposes. An element of the second half must be
/// at the same position within its half as the element of the first half with the same column and the corresponding
/// position along the contraction. Otherwise, a product could not read both halves in the same way.
fn split_contraction<Extension: KernelExtension>(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    tile: AtomId,
) -> Option<usize> {
    let count = array_type(body, tile).element_count().ok()??;

    // Position within the tile of each element of the tile and its views.
    let mut elements = HashMap::from([(tile, (0..count).collect::<Vec<_>>())]);
    let mut product = None;
    for (index, instruction) in body.instructions().iter().enumerate() {
        let inputs = instruction.inputs();
        let Some(source) = inputs.iter().find_map(|input| elements.get(input)) else { continue };
        let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
            return None;
        };
        let view = match operation {
            ArrayOperation::Reshape(_) => source.clone(),
            ArrayOperation::Transpose(transpose) => {
                let shape = array_type(body, inputs[0]).static_dimensions()?;
                let mut view = vec![0];
                for axis in transpose.permutation().normalize(shape.len()).ok()? {
                    let stride = shape[axis + 1..].iter().product::<usize>();
                    view = view.iter().flat_map(|base| (0..shape[axis]).map(move |i| base + i * stride)).collect();
                }
                view.into_iter().map(|position| source[position]).collect()
            }
            ArrayOperation::Dot(_) if product.is_none() && !elements.contains_key(&inputs[0]) => {
                product = Some((index, source.clone()));
                continue;
            }
            _ => return None,
        };
        elements.insert(instruction.outputs()[0], view);
    }

    if body.output_ids().iter().any(|output| elements.contains_key(output)) {
        return None;
    }

    let (index, elements) = product?;
    let (extent, [_, axis]) = contraction(body, index)?;
    let columns = count / extent;
    let element =
        |k: usize, column: usize| elements[if axis == 0 { k * columns + column } else { column * extent + k }];
    let halves = (0..extent / 2).all(|k| {
        (0..columns).all(|column| {
            let first = element(k, column);
            first < count / 2 && element(k + extent / 2, column) == first + count / 2
        })
    });
    (extent.is_multiple_of(2) && halves).then_some(index)
}

/// Returns whether a product accumulates all fragments of a warp in a single loop over the contraction.
///
/// Such a loop reads the left-hand side input once but keeps the sums of all fragments live. Otherwise, the left-hand
/// side input stays in registers while one fragment after the other passes over it. The choice depends on which of the
/// two needs fewer registers.
fn accumulates_together(contraction: usize, fragments: usize) -> bool {
    contraction / CONTRACTION > fragments
}

impl FragmentPipeline {
    /// Analyzes a kernel with one loop of portable `mma.sync` products.
    ///
    /// Returns the loop without a choice of groups and stages and the classes of its atoms. The error names the first
    /// requirement that the kernel does not meet.
    ///
    /// # Parameters
    ///
    ///   - `requested`: Number of stages if the loop has no hint of its own.
    fn new<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        requested: usize,
    ) -> Result<(Self, FragmentClasses), (InstructionId, &'static str)> {
        let program = kernel.definition().body();
        let entry = program.entry_region_ref();
        let mut loops = entry.instructions().iter().enumerate().filter(|(_, instruction)| {
            matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
        });
        let (Some((index, instruction)), None) = (loops.next(), loops.next()) else {
            return Err((InstructionId::new(entry.id(), 0), "requires a single loop in the entry region"));
        };

        let id = InstructionId::new(entry.id(), index);
        let parallel = |axis: &ryft_kernels::GridAxis| axis.execution() == GridExecution::Parallel;
        if !entry.output_ids().is_empty() || !kernel.definition().operation().grid().axes().iter().all(parallel) {
            return Err((id, "requires a parallel grid and an entry region without outputs"));
        }

        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
            unreachable!();
        };
        let stages = operation.pipeline_stages().map_or(requested, |stages| stages.get());
        for (position, instruction) in entry.instructions().iter().enumerate() {
            let fail = |reason| Err((InstructionId::new(entry.id(), position), reason));
            if instruction.operation().effects().classes().contains(EffectClass::OrderedAssertion) {
                return fail("cannot reorder an ordered assertion");
            }

            if position != index && !instruction.regions().is_empty() {
                return fail("cannot pass a product to a nested region");
            }
        }

        let body = entry.with_id(instruction.regions()[1]).map_err(|_| (id, "the loop has no body"))?;
        let rows = (0..body.instructions().len())
            .find(|&index| contraction(body, index).is_some())
            .and_then(|index| array_type(body, body.instructions()[index].outputs()[0]).static_dimensions())
            .and_then(|dimensions| dimensions.first().copied())
            .ok_or((id, "the loop has no product"))?;
        if !rows.is_multiple_of(WARP_ROWS) || rows > WARP_ROWS * MAXIMUM_WARPS {
            return Err((id, "the rows of a product must divide evenly among up to 16 warps"));
        }

        if let Some(position) = body.instructions().iter().position(|instruction| !instruction.regions().is_empty()) {
            let reason = "the copies cannot run ahead of a nested region in the loop body";
            return Err((InstructionId::new(body.id(), position), reason));
        }

        let copies = plan_product_loop(kernel, id, stages, &capture_starts(entry, None), &[], true)
            .ok_or((id, "every tile must be complete, aligned and known before its iteration"))?;

        // A changed array stays in registers between iterations. Its shape alone determines the layout.
        let mut layouts = vec![None; body.atoms().len()];
        let mut carries = Vec::new();
        for (position, &input) in body.input_ids().iter().enumerate() {
            if position == copies.counter() || body.output_ids()[position] == input {
                continue;
            }

            let count = match body.atoms()[input.index()].r#type().as_ref() {
                ArrayIrType::Array(array) => array.element_count().ok().flatten(),
                _ => None,
            };

            layouts[input.index()] = Some(match count {
                Some(count) if count == rows => FragmentLayout::Rows,
                Some(count) if count > rows && count.is_multiple_of(rows * COLUMNS) => {
                    FragmentLayout::Matrix { columns: count / rows, split: false }
                }
                _ => return Err((id, "the loop state must consist of rows or complete fragments")),
            });

            carries.push(position);
        }

        let offset = body.atoms().len();
        let count = offset + entry.atoms().len();
        let mut classes = FragmentClasses { parents: (0..count).collect(), complete: Vec::new() };
        let body_region = FragmentRegion::new(body, rows, layouts, 0, &mut classes)?;

        // The final state has the layouts of the loop.
        let mut layouts = vec![None; entry.atoms().len()];
        for &position in &carries {
            let output = instruction.outputs()[position];
            let input = body.input_ids()[position];
            layouts[output.index()] = body_region.layouts[input.index()];
            classes.join(input.index(), body.output_ids()[position].index());
            classes.join(input.index(), offset + output.index());
        }

        let entry_region = FragmentRegion::new(entry, rows, layouts, offset, &mut classes)?;
        let loads = |operation: &KernelOperation<Extension>| {
            matches!(
                operation,
                KernelOperation::TileLoad(_) | KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_))
            )
        };
        let mut setup = vec![false; entry.instructions().len()];
        for (position, instruction) in entry.instructions().iter().enumerate() {
            let fail = |reason| Err((InstructionId::new(entry.id(), position), reason));
            let write =
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)));
            if write {
                let plain = instruction.operation().base_input_count() == instruction.inputs().len();
                if position < index
                    || !plain
                    || !entry.input_ids().contains(&instruction.inputs()[0])
                    || entry_region.layouts[instruction.inputs()[1].index()].is_none()
                {
                    return fail("only results of the loop can be stored");
                }
                continue;
            }

            let effects = !instruction.operation().effects().classes().is_empty();
            let read = loads(instruction.operation());
            if position != index && effects && !(read && position < index) {
                return fail("only loads can precede the loop and only stores can follow it");
            }

            let depends = instruction.outputs().iter().any(|output| entry_region.layouts[output.index()].is_some());

            if contraction(entry, position).is_some() {
                return fail("products must be part of the loop");
            }

            if position == index || depends {
                continue;
            }

            // The ordinary lowering emits this instruction before the loop, for all threads of the block.
            if instruction.inputs().iter().any(|input| entry_region.producers[input.index()] == Some(index)) {
                return fail("only operations on products can use the final state of the loop");
            }

            let dimension = matches!(
                instruction.operation(),
                KernelOperation::Portable(
                    ArrayIrOperation::Dimension(_)
                        | ArrayIrOperation::DimensionSize(_)
                        | ArrayIrOperation::DimensionFromScalar(_)
                        | ArrayIrOperation::DimensionToScalar(_)
                )
            );

            if !read && !dimension && !evaluates_on_demand(entry, position) {
                return fail("the kernel needs an operation that threads cannot evaluate on demand");
            }

            setup[position] = true;
        }

        // Every thread stores the elements that it owns. There is no barrier between two stores, so they must have
        // different destinations. For the same reason, a store must not overtake a thread that reads a scalar on
        // demand. Larger arrays are copied to shared memory before the loop.
        let mut written = HashSet::new();
        for store in copies.stores() {
            if body_region.layouts[store.value().index()].is_none() {
                return Err((id, "a stored tile does not depend on a product"));
            }

            let source = ValueId::new(entry.id(), instruction.inputs()[store.source()]);
            if !written.insert(source_parameter(kernel.definition(), source)) {
                return Err((id, "two stores have the same destination"));
            }
        }

        for (position, instruction) in entry.instructions().iter().enumerate() {
            if let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) = instruction.operation() {
                let source = ValueId::new(entry.id(), instruction.inputs()[0]);
                if !written.insert(source_parameter(kernel.definition(), source)) {
                    return Err((InstructionId::new(entry.id(), position), "two stores have the same destination"));
                }
            }
        }

        for (position, instruction) in entry.instructions().iter().enumerate() {
            let (true, [output]) = (loads(instruction.operation()), instruction.outputs()) else { continue };
            let source = ValueId::new(entry.id(), instruction.inputs()[0]);
            if array_type(entry, *output).element_count().ok().flatten() == Some(1)
                && written.contains(&source_parameter(kernel.definition(), source))
            {
                return Err((
                    InstructionId::new(entry.id(), position),
                    "a store can overwrite a scalar before its use",
                ));
            }
        }

        let demanded = Self::demanded(body, &copies, &body_region, &carries)?;

        for region in [body, entry] {
            for (atom, value) in region.atoms().iter().enumerate() {
                if let Atom::Constant(ArrayIrValue::Array(value)) = value
                    && value.r#type().rank() != 0
                    && splat(value).is_none()
                {
                    let position = region.instructions().iter().position(|i| i.inputs().contains(&AtomId::new(atom)));
                    return Err((
                        InstructionId::new(region.id(), position.unwrap_or_default()),
                        "the elements of a constant array must be equal",
                    ));
                }
            }
        }

        let pipeline = Self {
            id,
            copies,
            split: None,
            setup,
            rows,
            groups: 1,
            carries,
            demanded,
            body: body_region,
            entry: entry_region,
            registers: 0,
        };

        Ok((pipeline, classes))
    }

    /// Checks that the pipeline emits every effect of the loop body and returns [`Self::demanded`].
    ///
    /// # Parameters
    ///
    ///   - `body`: Body of the loop.
    ///   - `copies`: Loads and stores of the ring.
    ///   - `region`: Layouts of the body.
    ///   - `carries`: Positions of the loop state that changes in every iteration.
    fn demanded<Extension: KernelExtension>(
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        copies: &Pipeline,
        region: &FragmentRegion,
        carries: &[usize],
    ) -> Result<Vec<bool>, (InstructionId, &'static str)> {
        let loads = copies.loads().iter().map(|load| load.instruction());
        let copied = loads.chain(copies.tables().map(|(table, _)| table)).collect::<HashSet<_>>();
        let id = |index| InstructionId::new(body.id(), index);

        // Follow the stored tiles and the updated state back to the loaded tiles.
        let mut demanded = vec![false; body.instructions().len()];
        let mut pending = copies.stores().iter().map(|store| store.value()).collect::<Vec<_>>();
        pending.extend(carries.iter().map(|&position| body.output_ids()[position]));
        while let Some(atom) = pending.pop() {
            if let Some(producer) = region.producers[atom.index()]
                && !copied.contains(&id(producer))
                && !demanded[producer]
            {
                demanded[producer] = true;
                pending.extend(body.instructions()[producer].inputs());
            }
        }

        let mut stores = 0;
        for (index, instruction) in body.instructions().iter().enumerate() {
            if copied.contains(&id(index)) {
                continue;
            }

            if matches!(instruction.operation(), KernelOperation::TileStore(_)) {
                stores += 1;
                continue;
            }

            if instruction.outputs().iter().any(|output| region.layouts[output.index()].is_some()) {
                demanded[index] = false;
                continue;
            }

            if demanded[index] {
                if !evaluates_on_demand(body, index) {
                    return Err((id(index), "the kernel needs an operation that threads cannot evaluate on demand"));
                }

                continue;
            }

            // The copies have proven the range of each scalar that becomes a coordinate.
            let proven =
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(_)));
            if !proven && !instruction.operation().effects().classes().is_empty() || !instruction.regions().is_empty() {
                return Err((id(index), "the loop body has an effect other than loads and stores of tiles"));
            }
        }

        if stores != copies.stores().len() {
            return Err((id(0), "the loop body has an effect other than loads and stores of tiles"));
        }

        Ok(demanded)
    }

    /// Returns whether the ordinary lowering emits the entry instruction at `index` before the loop.
    pub(super) fn setup(&self, index: usize) -> bool {
        self.setup[index]
    }

    /// Returns the copies that use a tensor map.
    pub(super) fn matrices(&self) -> impl Iterator<Item = MatrixCopy> {
        self.copies.loads().iter().filter_map(|load| load.matrix())
    }

    /// Returns the number of warps that compute.
    pub(super) fn warps(&self) -> usize {
        self.rows / WARP_ROWS * self.groups
    }

    /// Returns the body of the loop with the resources of its ring.
    pub(super) fn resources<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> (usize, LoopResources) {
        let instruction = kernel.definition().body().instruction(self.id).unwrap();
        let usage =
            LoopResources { stages: self.copies.stages(), shared_bytes: self.ring_bytes(), ..Default::default() };
        (instruction.regions()[1].index(), usage)
    }

    /// Returns the copies of each ring. There is a second ring if a tile arrives in halves.
    fn rings(&self) -> impl Iterator<Item = &Pipeline> {
        iter::once(&self.copies).chain(self.split.iter().map(|split| &split.copies[0]))
    }

    /// Returns the size of the slots and the barriers that follow them.
    fn ring_bytes(&self) -> usize {
        self.barriers() + self.rings().map(|copies| 8 * ProductBarrier::count(copies.stages())).sum::<usize>()
    }

    /// Returns the offset of the first barrier relative to the first slot.
    fn barriers(&self) -> usize {
        self.rings().map(|copies| copies.stages() * copies.slot_bytes()).sum::<usize>().next_multiple_of(8)
    }

    /// Finds a product whose right-hand side tile can arrive in two halves along the contraction and plans such copies.
    ///
    /// The halves of `stages` iterations get one slot less than their number, so the ring holds fewer complete tiles
    /// than the caller requested. The function only considers the largest tile. A single product must read it, through
    /// views that keep the two halves of the contraction apart, and it must accumulate all of its columns in one loop.
    /// That loop then stops after the first half and continues with the same sums, so the order of the additions stays
    /// the same. The sums are live before all other results, which the estimate of the registers has to cover.
    ///
    /// Returns whether the plan changed.
    fn split_copies<Extension: KernelExtension>(
        &mut self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> bool {
        let stages = 2 * self.copies.stages() - 1;
        let Some(tile) = self.copies.loads().iter().max_by_key(|load| load.bytes()).map(|load| load.output()) else {
            return false;
        };
        let Some(position) = split_contraction(body, tile.atom()) else { return false };
        let instruction = &body.instructions()[position];
        let layout = self.body.layouts[instruction.outputs()[0].index()].unwrap();
        let registers = self.registers + layout.elements(self.groups).count();
        let (extent, _) = contraction(body, position).unwrap();
        if stages > MAXIMUM_COPY_GROUPS
            || u32::try_from(2 * self.copies.range().len()).is_err()
            || !extent.is_multiple_of(2 * CONTRACTION)
            || !accumulates_together(extent, layout.fragments(self.groups))
            || self.body.layouts[instruction.inputs()[0].index()].is_some()
            || registers > register_limit(32 * (self.warps() + 1))
        {
            return false;
        }

        let Some(copies) = self.copies.split_tile(tile, stages) else { return false };
        self.split = Some(SplitProduct { position, copies });
        self.registers = registers;
        true
    }

    /// Returns the slot and the number of arrivals of every barrier that a ring with the given `stages` uses.
    fn arrivals(roles: &ProductRoles, stages: usize) -> impl Iterator<Item = (usize, usize)> {
        let barriers =
            [ProductBarrier::Input, ProductBarrier::Release].map(|barrier| (barrier, roles.arrivals(barrier)));
        barriers.into_iter().flat_map(move |(barrier, count)| {
            (0..barrier.slots(stages)).map(move |slot| (barrier.offset(stages) + slot, count))
        })
    }

    /// Describes the roles and resources for the compiler report.
    pub(super) fn description(&self) -> String {
        let warps = self.warps();
        let halves = self.split.as_ref().map_or_else(String::new, |split| {
            format!(" with the halves of one tile in {} slots", split.copies[0].stages())
        });
        format!(
            "warps 0..{warps} with {WARP_ROWS} rows each, column groups {}, copy warp {warps}, {} stages{halves}, {} \
             registers per thread estimated",
            self.groups,
            self.copies.stages(),
            self.registers,
        )
    }

    /// Describes the threads that have each role in the block.
    pub(super) fn participants(&self) -> String {
        let warps = self.warps();
        format!("products, array operations and stores by warps 0..{warps}, tile copies by one thread of warp {warps}")
    }

    /// Returns the number of matrix instructions that each warp executes per iteration.
    fn instructions<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        groups: usize,
    ) -> usize {
        (0..body.instructions().len())
            .filter_map(|index| {
                let output = body.instructions()[index].outputs().first()?;
                let (contraction, _) = contraction(body, index)?;
                Some(contraction / CONTRACTION * self.body.layouts[output.index()]?.fragments(groups))
            })
            .sum()
    }

    /// Estimates the largest number of 32-bit registers that a thread needs at once.
    ///
    /// The loop state is always live. [`peak_registers`] adds the results of the loop body, which count in full unless
    /// every group owns only a part of their columns. Such results are computed one fragment at a time. The estimate
    /// does not model addresses and temporary values, for which it adds [`WORKING_REGISTERS`]. Only the assembler knows
    /// the exact number, so a kernel close to the limit can still spill.
    fn estimate<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        groups: usize,
    ) -> usize {
        let words = |atom: AtomId| -> Option<usize> {
            let width = array_type(body, atom).data_type().bit_width().div_ceil(32);
            Some(self.body.layouts[atom.index()]?.elements(groups).count() * width)
        };
        let state = self.carries.iter().filter_map(|&position| words(body.input_ids()[position])).sum::<usize>();

        let peak = peak_registers(body, |index, output| {
            let layout = self.body.layouts[output.index()]?;
            let mut temporary = 0;
            let mut whole = !matches!(layout, FragmentLayout::Matrix { split: true, .. });
            if let Some((contraction, _)) = contraction(body, index) {
                let together = accumulates_together(contraction, layout.fragments(groups));
                whole |= together;
                temporary = if together { 6 } else { 4 * (contraction / CONTRACTION) + 6 };
            }

            Some([if whole { words(output)? } else { 4 }, temporary])
        });

        state + peak + WORKING_REGISTERS
    }
}

impl Plan {
    /// Tries to run the loop of a kernel as a [`FragmentPipeline`].
    ///
    /// The plan does not change if the target or the options rule out such a pipeline. If the kernel does not meet its
    /// requirements, [`Plan::product_fallback`] records the first one. If its resources do not suffice, the function
    /// also returns the error that describes the missing ones. In all of these cases, the caller can use the ordinary
    /// plan.
    ///
    /// With `halves`, the largest tile can arrive [in two halves](FragmentPipeline::split_copies) if the whole tiles do
    /// not fit. The error then has the size that the halves need.
    pub(super) fn plan_fragments<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        maximum: usize,
        halves: bool,
    ) -> Result<Option<Error>, Error> {
        if !self.matrix.warp
            || !target.selects_fragment_schedule()
            || options.has_peers()
            || !matches!(options.loop_schedule(), LoopSchedule::Auto)
        {
            return Ok(None);
        }

        // Without a request, the loop keeps the ordinary lowering and its report does not mention a pipeline.
        let program = kernel.definition().body();
        let entry = program.entry_region_ref();
        let requested = entry.instructions().iter().any(|instruction| match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                operation.pipeline_stages().map_or(self.default_stages, |stages| stages.get()) >= 2
            }
            _ => false,
        });
        if !requested {
            return Ok(None);
        }

        let (mut pipeline, classes) = match FragmentPipeline::new(kernel, self.default_stages) {
            Ok(result) => result,
            Err(failure) => {
                self.product_fallback = Some(failure);
                return Ok(None);
            }
        };

        if self.tma_copies.len() + pipeline.matrices().count() > descriptor_capacity(self.buffer_types.len()) {
            self.product_fallback = Some((pipeline.id, "the matrix descriptors exceed the kernel parameter limit"));
            return Ok(None);
        }

        let instruction = &entry.instructions()[pipeline.id.index()];
        let body = program.region_ref(instruction.regions()[1])?;
        let complete = classes.complete.iter().map(|&index| classes.find(index)).collect::<HashSet<_>>();
        let divisible = |index| !complete.contains(&classes.find(index));
        pipeline.body.split(0, divisible);
        pipeline.entry.split(body.atoms().len(), divisible);

        // Compare all divisions of the columns with a legal number of warps. More groups divide the work of a wide sum
        // but repeat the products that precede it.
        let regions = [&pipeline.body, &pipeline.entry];
        let row_warps = pipeline.rows / WARP_ROWS;
        let mut best: Option<(usize, usize, usize)> = None;
        let mut smallest = None;
        for groups in (0..).map(|exponent| 1 << exponent).take_while(|groups| row_warps * groups <= MAXIMUM_WARPS) {
            let mut splits = regions
                .iter()
                .flat_map(|region| &region.layouts)
                .filter_map(|layout| match layout {
                    Some(FragmentLayout::Matrix { columns, split: true }) => Some(*columns),
                    _ => None,
                })
                .peekable();
            if groups > 1
                && (splits.peek().is_none() || !splits.all(|columns| columns.is_multiple_of(COLUMNS * groups)))
            {
                break;
            }

            let threads = 32 * (row_warps * groups + 1);
            if options.launch().is_some_and(|launch| launch.threads_per_block() as usize != threads) {
                continue;
            }

            let registers = pipeline.estimate(body, groups);
            if smallest.is_none_or(|(_, previous)| registers < previous) {
                smallest = Some((threads, registers));
            }

            if registers > register_limit(threads) {
                continue;
            }

            let work = pipeline.instructions(body, groups) * (row_warps * groups).div_ceil(TENSOR_CORES);
            if best.is_none_or(|(previous, ..)| work < previous) {
                best = Some((work, groups, registers));
            }
        }

        let Some((_, groups, registers)) = best else {
            let Some((threads, registers)) = smallest else {
                self.product_fallback =
                    Some((pipeline.id, "the requested launch does not match the rows of the products"));
                return Ok(None);
            };

            self.product_fallback = Some((pipeline.id, "the products need too many registers"));

            let reason = format!(
                "the products need about {} registers per thread, exceeding the limit {} of a block with {} threads",
                registers,
                register_limit(threads),
                threads,
            );

            return Ok(Some(
                Error::Unsupported { operation: instruction.operation().name(), reason }
                    .at_instruction(pipeline.id, instruction.provenance()),
            ));
        };
        pipeline.groups = groups;
        pipeline.registers = registers;

        // The loop reads only loads of the entry region from shared memory. Threads evaluate everything else on demand.
        let mut storage = Vec::new();
        for (index, instruction) in entry.instructions().iter().enumerate() {
            if !pipeline.setup(index)
                || matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::Array(_)))
            {
                continue;
            }

            for &atom in instruction.outputs() {
                if let ArrayIrType::Array(array) = entry.atoms()[atom.index()].r#type().as_ref()
                    && array.element_count()? != Some(1)
                {
                    storage.push((ValueId::new(entry.id(), atom), array.clone()));
                }
            }
        }

        storage.sort_by_key(|(value, _)| *value);

        let alignment = if pipeline.matrices().next().is_some() { MATRIX_ALIGNMENT } else { 16 };
        let place = |pipeline: &FragmentPipeline| {
            let mut buffers = storage.iter().map(|(_, array)| (array.clone(), 16)).collect::<Vec<_>>();
            buffers.push((ArrayType::new_static(DataType::U8, [pipeline.ring_bytes()]), alignment));
            SharedMemory::new(buffers, maximum)
        };
        let mut shared_memory = place(&pipeline);
        if halves
            && let Err(error @ Error::SharedMemory { .. }) = &shared_memory
            && pipeline.split_copies(body)
        {
            self.add_rejected_schedules(&[format!("Fragments with whole tiles: {error}")]);
            shared_memory = place(&pipeline);
        }
        let shared_memory = match shared_memory {
            Err(error @ Error::SharedMemory { .. }) => {
                // The caller chose the tiles and the number of stages, so keep them.
                self.product_fallback = Some((pipeline.id, "the requested stages exceed the shared memory"));
                return Ok(Some(error));
            }
            result => result?,
        };

        self.launch.threads_per_block = 32 * (pipeline.warps() as u32 + 1);
        self.pipeline_barriers = Some(storage.len());
        self.storage = storage;
        self.shared_memory = shared_memory;
        self.instruction_scratch.clear();
        self.pipelines.clear();
        self.bulk_stores.clear();

        for (table, _) in pipeline.copies.tables() {
            self.pipeline_loads.insert(table, LoopLoad::Index);
        }

        for load in pipeline.rings().flat_map(Pipeline::loads) {
            let kind = if load.matrix().is_some() { LoopLoad::Matrix } else { LoopLoad::Prefetched };
            self.pipeline_loads.insert(load.instruction(), kind);
        }

        self.entry = EntrySchedule::Fragments(Box::new(pipeline));
        self.product_fallback = None;

        Ok(None)
    }
}

/// Coordinates of the calling thread within the results of a [`FragmentPipeline`].
#[derive(Copy, Clone)]
struct FragmentThread<'c, 't> {
    /// First row of the thread in each half of its warp.
    rows: [KernelValue<'c, 't>; 2],

    /// First of the two columns that the thread owns in each fragment.
    column: KernelValue<'c, 't>,

    /// Position of the column that the thread reads from each fragment of a right-hand side input.
    input: KernelValue<'c, 't>,

    /// Group of warps, or `None` if there is only one.
    group: Option<KernelValue<'c, 't>>,

    /// First thread of the four that share two rows, relative to the warp.
    quad: KernelValue<'c, 't>,
}

/// Ring of a [`FragmentPipeline`] during emission.
///
/// The two halves of a [`SplitProduct`] have the same slots and barriers and take turns. Each half has its own record
/// of the synchronization, because the emitted code repeats the steps of the protocol for both.
struct FragmentRing<'o, 'c, 't> {
    /// Tiles that one slot holds.
    copies: &'o Pipeline,

    /// Shared memory address of the first slot.
    slots: KernelValue<'c, 't>,

    /// Shared memory address of the first barrier.
    barriers: KernelValue<'c, 't>,

    /// Half of a tile that `copies` transfers, or `None` if each iteration fills one slot with whole tiles.
    half: Option<usize>,

    /// Emitted steps of the protocol.
    synchronization: ProductSynchronization,
}

/// Values of one region while its results stay in registers.
struct FragmentScope<'o, 'c, 't, Extension: KernelExtension> {
    /// Region that defines the values.
    region: RegionRef<'o, ArrayIrValue<Array>, KernelOperation<Extension>>,

    /// Layouts of the region.
    plan: &'o FragmentRegion,

    /// Number of groups that divide the columns.
    groups: usize,

    /// Coordinates of the calling thread.
    thread: FragmentThread<'c, 't>,

    /// Atoms that threads evaluate on demand.
    values: Vec<Option<Lowered<'c, 't>>>,

    /// Elements that the thread already holds. An element on demand can belong to rows of different lengths, so the
    /// key includes the layout of its consumer.
    elements: HashMap<(AtomId, FragmentLayout, Element), KernelValue<'c, 't>>,

    /// Packed left-hand side inputs of products that visit one fragment at a time.
    inputs: HashMap<usize, Vec<[KernelValue<'c, 't>; 4]>>,
}

impl<'c, 't, Extension: KernelExtension> FragmentScope<'_, 'c, 't, Extension> {
    /// Returns the array that threads evaluate on demand for `atom`.
    fn buffer(&self, atom: AtomId) -> Result<&Buffer<'c, 't>, Error> {
        match &self.values[atom.index()] {
            Some(Lowered::Array(buffer)) => Ok(buffer),
            _ => Err(missing_element()),
        }
    }
}

/// Returns the error for an element that the calling thread does not have. [`FragmentRegion::new`] rules this out, so
/// the error indicates a difference between the analysis and the emission.
fn missing_element() -> Error {
    Error::Unsupported { operation: "mma.sync", reason: "a thread does not have a required array element".to_owned() }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits the loop of `pipeline` and the stores that follow it. Every thread of the block runs the emitted code.
    ///
    /// The caller must have emitted the [setup instructions](FragmentPipeline::setup), whose results `values` holds by
    /// atom of the `entry` region.
    pub(super) fn fragment_pipeline<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        pipeline: &FragmentPipeline,
        entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);
        let instruction = &entry.instructions()[pipeline.id.index()];
        let body = entry.with_id(instruction.regions()[1])?;
        let copies = &pipeline.copies;
        let stages = copies.stages();

        // Every thread reads the scalars that the loop captures before the roles separate.
        let mut captures = Vec::with_capacity(instruction.inputs().len());
        for (position, input) in instruction.inputs().iter().enumerate() {
            let mut capture = values[input.index()].clone();
            if !pipeline.carries.contains(&position)
                && let Some(Lowered::Array(buffer)) = &mut capture
                && buffer.r#type.element_count()? == Some(1)
            {
                let scalar = self.read_scalar(block, buffer)?;
                buffer.storage = Storage::View(Rc::new(ScalarView::Uniform(scalar)));
            }
            captures.push(capture);
        }

        let range = copies.range();
        let start = self.index(block, range.start)?;
        let mut end = self.literal(block, DataType::I64, range.end as u64)?;
        if let Some(limit) = copies.limit() {
            let limit = captures[limit].as_ref().unwrap().array();
            let value = self.widen_index_scalar(block, limit.uniform_scalar().unwrap(), limit.r#type.data_type())?;
            let lower = self.literal(block, DataType::I64, range.start as u64)?;
            let value = append(block, arith::maxsi(value, lower, location)?)?;
            end = append(block, arith::minsi(value, end, location)?)?;
        }

        let upper = append(block, arith::index_castui(end, self.mlir_context.index_type(), location)?)?;
        let count = append(block, arith::subi(upper, start, location)?)?;
        let count = append(block, arith::index_castui(count, word, location)?)?;

        let memory = self.pipeline_barriers.unwrap();
        let shared = append(block, memref::extract_aligned_pointer_as_index(memory, location)?)?;
        let shared = append(block, arith::index_castui(shared, word, location)?)?;
        let barriers = self.add_offset(block, shared, pipeline.barriers())?;
        let roles = self.synchronization[0].roles().clone();
        let ring_of = |copies, slots, barriers, half| {
            let synchronization = ProductSynchronization::new(pipeline.id, Pipeline::stages(copies), roles.clone());
            FragmentRing { copies, slots, barriers, half, synchronization }
        };
        let mut rings = vec![ring_of(copies, shared, barriers, None)];
        if let Some(split) = &pipeline.split {
            let slots = self.add_offset(block, shared, stages * copies.slot_bytes())?;
            let barriers = self.add_offset(block, barriers, 8 * ProductBarrier::count(stages))?;
            for (half, copies) in split.copies.iter().enumerate() {
                rings.push(ring_of(copies, slots, barriers, Some(half)));
            }
        }

        let set_barriers =
            |this: &Self, block: &mut DetachedBlock<'c, 't>, rings: &[FragmentRing<'_, 'c, 't>], first| {
                for ring in rings.iter().filter(|ring| ring.half != Some(1)) {
                    let arrivals = FragmentPipeline::arrivals(&roles, ring.copies.stages());
                    this.set_product_barriers(block, ring.barriers, arrivals, first)?;
                }
                Ok::<_, Error>(())
            };
        self.with_participants(block, Participants::CopyIssuer, |this, body| set_barriers(this, body, &rings, true))?;

        self.fence_async_shared(block)?;
        self.barrier(block)?;

        let threads = plan.launch.threads_per_block();
        for ring in &rings {
            let arrivals = FragmentPipeline::arrivals(&roles, ring.copies.stages());
            ring.synchronization.validate_register_participants(threads, pipeline.warps(), arrivals)?;
        }

        // A copy waits only for slots that earlier iterations release. The computation warps reach those releases
        // without any later copy, so the two rings of a split tile cannot block each other.
        self.with_participants(block, Participants::CopyIssuer, |this, block| {
            this.product_iterations(block, count, &[], |this, block, iteration, _| {
                for ring in &mut rings {
                    this.copy_fragment_tiles(block, ring, &captures, start, iteration)?;
                }
                Ok(Vec::new())
            })?;

            // Each release barrier must complete its last phase before it becomes invalid. The halves of a tile share
            // their barriers, so the loop for the first half also waits for the second one.
            let (first, second) = rings.split_at_mut(pipeline.rings().count());
            for ring in first {
                let count = match ring.half {
                    Some(_) => append(block, arith::addi(count, count, location)?)?,
                    None => count,
                };
                let depth = this.integer(block, 32, ring.copies.stages() as u64)?;
                let drained = append(block, arith::minui(count, depth, location)?)?;
                this.product_iterations(block, drained, &[], |this, block, distance, _| {
                    let step = append(block, arith::subi(count, distance, location)?)?;
                    this.await_product(block, ring.barriers, &mut ring.synchronization, ProductAction::Drain, step)?;
                    Ok(Vec::new())
                })?;
            }
            for ring in second {
                ring.synchronization.record(ProductAction::Drain);
            }

            Ok(())
        })?;

        self.with_participants(block, Participants::Compute, |this, block| {
            let thread = this.fragment_thread(block, pipeline)?;
            let mut final_values = FragmentScope {
                region: entry,
                plan: &pipeline.entry,
                groups: pipeline.groups,
                thread,
                values: values.to_vec(),
                elements: HashMap::new(),
                inputs: HashMap::new(),
            };

            let layouts = pipeline.carries.iter().map(|&position| {
                let atom = body.input_ids()[position];
                (position, pipeline.body.layouts[atom.index()].unwrap())
            });
            let state = layouts
                .flat_map(|(position, layout)| {
                    layout.elements(pipeline.groups).map(move |element| (position, layout, element))
                })
                .collect::<Vec<_>>();
            let mut initial = Vec::with_capacity(state.len());
            for &(position, layout, element) in &state {
                initial.push(this.fragment_element(
                    block,
                    &mut final_values,
                    instruction.inputs()[position],
                    layout,
                    element,
                )?);
            }

            let results = this.product_iterations(block, count, &initial, |this, block, iteration, carries| {
                let (whole, halves) = rings.split_first_mut().unwrap();
                let slot = this.await_fragment_tiles(block, whole, iteration)?;
                let index = this.product_index(block, start, iteration)?;
                let mut scope = FragmentScope {
                    region: body,
                    plan: &pipeline.body,
                    groups: pipeline.groups,
                    thread,
                    values: Vec::new(),
                    elements: HashMap::new(),
                    inputs: HashMap::new(),
                };

                if let Some(split) = &pipeline.split {
                    // The product continues with the sums of the first half. No other result reads this tile, so its
                    // slot is free as soon as the product has visited it.
                    let output = body.instructions()[split.position].outputs()[0];
                    let layout = pipeline.body.layouts[output.index()].unwrap();
                    for ring in halves {
                        let step = this.fragment_step(block, ring, iteration)?;
                        let half = this.await_fragment_tiles(block, ring, step)?;
                        let addresses = [memory, slot, shared, half];
                        scope.values =
                            this.fragment_values(block, plan, pipeline, body, &captures, index, addresses)?;
                        this.fragment_product(block, &mut scope, split.position, layout, 0, ring.half)?;
                        this.release_fragment_tiles(block, ring, step)?;
                    }
                } else {
                    let addresses = [memory, slot, shared, slot];
                    scope.values = this.fragment_values(block, plan, pipeline, body, &captures, index, addresses)?;
                }

                for (&(position, layout, element), &value) in state.iter().zip(carries) {
                    scope.elements.insert((body.input_ids()[position], layout, element), value);
                }

                let writes = body.instructions().iter().enumerate();
                let writes = writes.filter(|(_, write)| matches!(write.operation(), KernelOperation::TileStore(_)));
                for (store, (position, _)) in copies.stores().iter().zip(writes) {
                    let parent = this.current_instruction.replace(InstructionId::new(body.id(), position));
                    let carry = |position: usize| captures[position].as_ref().unwrap();
                    let window = this.pipeline_store_window(block, store, carry, index)?;
                    this.store_fragments(block, &mut scope, store.value(), &window)?;
                    this.current_instruction = parent;
                }

                let mut updated = Vec::with_capacity(state.len());
                for &(position, layout, element) in &state {
                    updated.push(this.fragment_element(
                        block,
                        &mut scope,
                        body.output_ids()[position],
                        layout,
                        element,
                    )?);
                }

                this.release_fragment_tiles(block, whole, iteration)?;
                Ok(updated)
            })?;

            for (&(position, layout, element), value) in state.iter().zip(results) {
                final_values.elements.insert((instruction.outputs()[position], layout, element), value);
            }

            for (position, &output) in instruction.outputs().iter().enumerate() {
                if position == copies.counter() {
                    let r#type = array_type(entry, output).clone();
                    let scalar = element_type(this.mlir_context, r#type.data_type())?;
                    let scalar = append(block, arith::index_castui(upper, scalar, location)?)?;
                    final_values.values[output.index()] =
                        Some(this.uniform_array(ValueId::new(entry.id(), output), r#type, scalar));
                } else if !pipeline.carries.contains(&position) {
                    final_values.values[output.index()] = captures[position].clone();
                }
            }

            for (position, write) in entry.instructions().iter().enumerate() {
                if let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) = write.operation() {
                    let parent = this.current_instruction.replace(InstructionId::new(entry.id(), position));
                    let window = values[write.inputs()[0].index()].as_ref().unwrap().reference();
                    this.store_fragments(block, &mut final_values, write.inputs()[1], window)?;
                    this.current_instruction = parent;
                }
            }

            Ok(())
        })?;

        for ring in &rings {
            ring.synchronization.simulate()?;
        }

        self.barrier(block)?;
        self.with_participants(block, Participants::CopyIssuer, |this, body| set_barriers(this, body, &rings, false))
    }

    /// Returns the position of `iteration` in the sequence of steps that fill one slot of `ring` each.
    fn fragment_step(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        ring: &FragmentRing<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let Some(half) = ring.half else { return Ok(iteration) };
        let first = append(block, arith::addi(iteration, iteration, self.location)?)?;
        self.add_offset(block, first, half)
    }

    /// Issues the copies of `ring` for one iteration from the copy warp, after the preceding use of the slot has ended.
    fn copy_fragment_tiles(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        ring: &mut FragmentRing<'_, 'c, 't>,
        captures: &[Option<Lowered<'c, 't>>],
        start: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let step = self.fragment_step(block, ring, iteration)?;
        let FragmentRing { copies, slots, barriers, synchronization, .. } = ring;
        let stages = copies.stages();
        let transferred = copies.loads().iter().map(|load| load.bytes()).sum();
        let [reuse, copy] = copy_actions(copies.total_bytes(), transferred);

        let depth = self.integer(block, 32, stages as u64)?;
        let reused =
            append(block, arith::cmpi(step, depth, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, location)?)?;
        self.when(block, reused, |block| {
            self.await_product(block, *barriers, synchronization, reuse, step)?;

            // The computation warps read the slot through the generic proxy. Order those reads before the asynchronous
            // copies that overwrite it.
            self.fence_async_shared(block)
        })?;

        synchronization.record_election(ProductRole::Copy);

        let slot = self.product_slot(block, *slots, step, stages, copies.slot_bytes())?;
        let index = self.product_index(block, start, iteration)?;
        let ready = self.product_barrier(block, *barriers, copy.barrier(), stages, step)?;

        self.issue_product_copies(block, copies, captures, index, slot, ready, TmaLoad::Tile)?;
        synchronization.record(copy);
        Ok(())
    }

    /// Waits in a computation warp for the tiles of one `step` of `ring` and returns the address of their slot.
    fn await_fragment_tiles(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        ring: &mut FragmentRing<'_, 'c, 't>,
        step: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.await_product(block, ring.barriers, &mut ring.synchronization, ProductAction::WaitForInput, step)?;
        self.product_slot(block, ring.slots, step, ring.copies.stages(), ring.copies.slot_bytes())
    }

    /// Releases the slot of one `step` of `ring` from a computation warp.
    fn release_fragment_tiles(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        ring: &mut FragmentRing<'_, 'c, 't>,
        step: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;

        // All threads of a warp must have read the slot before one of them releases it.
        let members = self.integer(block, 32, u64::from(u32::MAX))?;
        block.append_operation(nvvm::bar_warp_sync(&[members], &[], &[], false, location)?)?;
        ring.synchronization.record_election(ProductRole::Product);
        let release = ProductAction::Accumulate;
        let step = self.add_offset(block, step, release.distance(ring.copies.stages()))?;
        let (_, pointer) = self.product_site(block, ring.barriers, &mut ring.synchronization, release, step)?;
        let warp = self.index(block, 32)?;
        let member = append(block, arith::remui(self.thread, warp, location)?)?;
        let zero = self.index(block, 0)?;
        let leader = append(block, arith::cmpi(member, zero, IntegerComparisonPredicate::Equal, location)?)?;

        self.when(block, leader, |body| {
            self.integer_intrinsic(body, "llvm.nvvm.mbarrier.arrive.shared", &[pointer], 64)?;
            Ok(())
        })
    }

    /// Binds an array whose elements all have the value of `scalar`.
    fn uniform_array(&self, owner: ValueId, r#type: ArrayType, scalar: KernelValue<'c, 't>) -> Lowered<'c, 't> {
        Lowered::Array(Buffer { owner, storage: Storage::View(Rc::new(ScalarView::Uniform(scalar))), r#type })
    }

    /// Calculates the coordinates of the calling thread.
    fn fragment_thread(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &FragmentPipeline,
    ) -> Result<FragmentThread<'c, 't>, Error> {
        let location = self.location;
        let width = self.index(block, 32)?;
        let four = self.index(block, 4)?;
        let two = self.index(block, 2)?;
        let eight = self.index(block, WARP_ROWS / 2)?;
        let height = self.index(block, WARP_ROWS)?;
        let warp = append(block, arith::divui(self.thread, width, location)?)?;
        let member = append(block, arith::remui(self.thread, width, location)?)?;
        let input = append(block, arith::divui(member, four, location)?)?;
        let pair = append(block, arith::remui(member, four, location)?)?;
        let column = append(block, arith::muli(pair, two, location)?)?;
        let quad = append(block, arith::subi(member, pair, location)?)?;
        let quad = append(block, arith::index_castui(quad, self.mlir_context.signless_integer_type(32), location)?)?;

        let (warp, group) = if pipeline.groups > 1 {
            let count = self.index(block, pipeline.rows / WARP_ROWS)?;
            let group = append(block, arith::divui(warp, count, location)?)?;
            (append(block, arith::remui(warp, count, location)?)?, Some(group))
        } else {
            (warp, None)
        };

        let upper = self.row_major_index(block, warp, height, input)?;
        let lower = append(block, arith::addi(upper, eight, location)?)?;
        Ok(FragmentThread { rows: [upper, lower], column, input, group, quad })
    }

    /// Binds the values of the loop body that do not depend on a product.
    ///
    /// # Parameters
    ///
    ///   - `captures`: Loop inputs by position.
    ///   - `index`: Value of the counter.
    ///   - `addresses`: Byte array with all slots, address of the current slot, address of the first slot and address
    ///     of the current slot of a [split tile](SplitProduct). The array of such a tile has the type of the whole tile
    ///     and starts at the half in the slot, so only the elements of the first half have a valid position.
    #[allow(clippy::too_many_arguments)]
    fn fragment_values<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        pipeline: &FragmentPipeline,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        captures: &[Option<Lowered<'c, 't>>],
        index: KernelValue<'c, 't>,
        [memory, slot, shared, half]: [KernelValue<'c, 't>; 4],
    ) -> Result<Vec<Option<Lowered<'c, 't>>>, Error> {
        let copies = &pipeline.copies;
        let inputs = captures.iter().map(|capture| capture.clone().unwrap()).collect::<Vec<_>>();
        let mut values = self.region_values(block, plan, body, &inputs)?;
        let counter = body.input_ids()[copies.counter()];
        let r#type = array_type(body, counter).clone();
        let scalar = element_type(self.mlir_context, r#type.data_type())?;
        let scalar = append(block, arith::index_castui(index, scalar, self.location)?)?;
        values[counter.index()] = Some(self.uniform_array(ValueId::new(body.id(), counter), r#type, scalar));

        for (table, (_, output)) in copies.tables().enumerate() {
            let scalar = self.product_table_entry(block, copies, slot, table)?;
            let r#type = array_type(body, output).clone();
            values[output.index()] = Some(self.uniform_array(ValueId::new(body.id(), output), r#type, scalar));
        }

        for (copies, slot) in pipeline.rings().zip([slot, half]) {
            let base = append(block, arith::subi(slot, shared, self.location)?)?;
            for load in copies.loads() {
                let owner = load.output();
                let r#type = array_type(body, owner.atom()).clone();
                let offset = self.add_offset(block, base, copies.load_offset(owner).unwrap())?;
                let offset =
                    append(block, arith::index_castui(offset, self.mlir_context.index_type(), self.location)?)?;
                let (tile, _) = memref_type(self.mlir_context, &r#type, true)?;
                let view = append(block, memref::view(memory, offset, &[], tile, self.location)?)?;
                values[owner.atom().index()] =
                    Some(Lowered::Array(Buffer { owner, storage: Storage::Shared(view), r#type }));
            }
        }

        // Coordinates of the copies are not part of the computation. Bind only what the results need.
        for (position, instruction) in body.instructions().iter().enumerate() {
            if pipeline.demanded[position] {
                let id = InstructionId::new(body.id(), position);
                let parent = self.current_instruction.replace(id);
                self.instruction(block, plan, body, position, &mut values, &mut None)
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                self.current_instruction = parent;
            }
        }

        Ok(values)
    }

    /// Stores all elements of `value` that the calling thread owns. If several threads hold the same element, only the
    /// first one stores it.
    fn store_fragments<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scope: &mut FragmentScope<'_, 'c, 't, Extension>,
        value: AtomId,
        window: &Reference<'c, 't>,
    ) -> Result<(), Error> {
        let layout = scope.plan.layouts[value.index()].unwrap();
        let mut stores = Vec::new();
        for element in layout.elements(scope.groups) {
            let value = self.fragment_element(block, scope, value, layout, element)?;
            let index = self.fragment_position(block, scope, layout, element)?;
            let (offset, valid) = self.address(block, window, index)?;
            stores.push((offset, valid, value));
        }

        let zero = self.index(block, 0)?;
        let mut owners = Vec::new();

        if layout == FragmentLayout::Rows {
            owners.push(scope.thread.column);
        }

        if !matches!(layout, FragmentLayout::Matrix { split: true, .. }) {
            owners.extend(scope.thread.group);
        }

        let mut owner = self.integer(block, 1, 1)?;
        for index in owners {
            let first = append(block, arith::cmpi(index, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
            owner = append(block, arith::andi(owner, first, self.location)?)?;
        }

        for (offset, valid, value) in stores {
            let valid = append(block, arith::andi(valid, owner, self.location)?)?;
            self.when(block, valid, |block| self.store(block, &window.buffer, offset, value))?;
        }

        Ok(())
    }

    /// Returns the flat index of an element in an array with the given `layout`.
    fn fragment_position<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scope: &FragmentScope<'_, 'c, 't, Extension>,
        layout: FragmentLayout,
        element: Element,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let row = scope.thread.rows[element.half];
        let FragmentLayout::Matrix { columns, .. } = layout else { return Ok(row) };
        let offset = self.index(block, element.pair)?;
        let column = append(block, arith::addi(scope.thread.column, offset, self.location)?)?;
        let column = self.fragment_column(block, scope, layout, element.fragment, column)?;
        let stride = self.index(block, columns)?;
        self.row_major_index(block, row, stride, column)
    }

    /// Moves a column within a fragment to the columns of the calling warp.
    fn fragment_column<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scope: &FragmentScope<'_, 'c, 't, Extension>,
        layout: FragmentLayout,
        fragment: usize,
        column: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let offset = self.index(block, COLUMNS * fragment)?;
        let column = append(block, arith::addi(column, offset, self.location)?)?;
        match (layout, scope.thread.group) {
            (FragmentLayout::Matrix { split: true, .. }, Some(group)) => {
                let width = self.index(block, COLUMNS * layout.fragments(scope.groups))?;
                self.row_major_index(block, group, width, column)
            }
            _ => Ok(column),
        }
    }

    /// Returns one element of an array in a register of the calling thread.
    ///
    /// The function emits the calculation at the first request and returns the same register afterward. `layout` is the
    /// layout of the consumer, which also determines the element of an array that threads evaluate on demand.
    fn fragment_element<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scope: &mut FragmentScope<'_, 'c, 't, Extension>,
        atom: AtomId,
        layout: FragmentLayout,
        element: Element,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if let Some(&value) = scope.elements.get(&(atom, layout, element)) {
            return Ok(value);
        }

        let value = if scope.plan.layouts[atom.index()].is_none() {
            let index = self.fragment_position(block, scope, layout, element)?;
            self.load(block, scope.buffer(atom)?, index)?
        } else {
            let region = scope.region;
            let Some(position) = scope.plan.producers[atom.index()] else { return Err(missing_element()) };
            let instruction = &region.instructions()[position];
            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
                return Err(missing_element());
            };
            let inputs = instruction.inputs();
            match operation {
                ArrayOperation::Dot(_) => {
                    self.fragment_product(block, scope, position, layout, element.fragment, None)?;
                    return scope.elements.get(&(atom, layout, element)).copied().ok_or_else(missing_element);
                }
                ArrayOperation::Reshape(_) => self.fragment_element(block, scope, inputs[0], layout, element)?,
                ArrayOperation::Broadcast(_) => {
                    let element = Element { fragment: 0, pair: 0, ..element };
                    self.fragment_element(block, scope, inputs[0], FragmentLayout::Rows, element)?
                }
                ArrayOperation::Reduce(reduction) => {
                    self.reduce_fragment_row(block, scope, inputs[0], reduction.kind(), element.half)?
                }
                operation => {
                    let output = array_type(region, atom);
                    let dimensions = shape(&output)?;
                    let mut operands = Vec::with_capacity(inputs.len());
                    for &input in inputs {
                        let r#type = array_type(region, input);
                        let value = if scope.plan.layouts[input.index()] == Some(FragmentLayout::Rows) {
                            let element = Element { fragment: 0, pair: 0, ..element };
                            self.fragment_element(block, scope, input, FragmentLayout::Rows, element)?
                        } else if shape(&r#type)? == dimensions {
                            self.fragment_element(block, scope, input, layout, element)?
                        } else {
                            // The operation repeats an input of lower rank, which never depends on a product.
                            let index = self.fragment_position(block, scope, layout, element)?;
                            let coordinates = self.coordinates(block, index, &dimensions)?;
                            let axes = dimensions.len() - r#type.rank()..dimensions.len();
                            self.broadcast(block, scope.buffer(input)?, axes, &coordinates)?
                        };
                        operands.push(value);
                    }
                    let source = array_type(region, *inputs.last().unwrap()).data_type();
                    self.scalar(block, operation, source, output.data_type(), &operands)?
                }
            }
        };
        scope.elements.insert((atom, layout, element), value);
        Ok(value)
    }

    /// Reduces the columns of one row, which four threads hold.
    ///
    /// An extremum does not depend on the order of its inputs. Each thread first combines its own elements, and two
    /// exchanges then combine the results. Other reductions follow the order of the columns. In each step, one of the
    /// four threads adds its two columns and passes the partial result on to the others.
    fn reduce_fragment_row<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scope: &mut FragmentScope<'_, 'c, 't, Extension>,
        input: AtomId,
        kind: ReductionKind,
        half: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let layout = scope.plan.layouts[input.index()].unwrap();
        let data_type = array_type(scope.region, input).data_type();
        let mut result = self.literal(block, data_type, reduction_identity(kind, data_type))?;
        if layout == FragmentLayout::Rows {
            // All four threads hold the only element of the row.
            let value = self.fragment_element(block, scope, input, layout, Element { fragment: 0, half, pair: 0 })?;
            return self.combine(block, kind, data_type, None, result, value);
        }

        let fragments = layout.fragments(scope.groups);
        if matches!(kind, ReductionKind::Max | ReductionKind::Min) {
            for element in layout.elements(scope.groups).filter(|element| element.half == half) {
                let value = self.fragment_element(block, scope, input, layout, element)?;
                result = self.combine(block, kind, data_type, None, result, value)?;
            }

            for distance in [1, 2] {
                let other = self.shuffle(block, result, distance)?;
                result = self.combine(block, kind, data_type, None, result, other)?;
            }

            return Ok(result);
        }

        // The `gpu` dialect has no exchange in which each thread names its source.
        let shuffle = match data_type {
            DataType::F32 => "llvm.nvvm.shfl.sync.idx.f32",
            _ => "llvm.nvvm.shfl.sync.idx.i32",
        };
        let members = self.integer(block, 32, u32::MAX.into())?;
        let limit = self.integer(block, 32, 31)?;
        for fragment in 0..fragments {
            let mut values = Vec::with_capacity(2);
            for pair in 0..2 {
                values.push(self.fragment_element(block, scope, input, layout, Element { fragment, half, pair })?);
            }

            for thread in 0..4 {
                for &value in &values {
                    result = self.combine(block, kind, data_type, None, result, value)?;
                }

                let owner = self.add_offset(block, scope.thread.quad, thread)?;
                let inputs = [members, result, owner, limit];

                result = self.intrinsic(block, shuffle, &inputs, result.r#type()?)?;
            }
        }

        Ok(result)
    }

    /// Computes the product at instruction `position` for `fragment`, or for all fragments of the warp if they
    /// [accumulate together](accumulates_together), and adds the results to the elements of `scope`.
    ///
    /// With `half`, the function visits only that half of the contraction of a [`SplitProduct`]. The second half
    /// continues with the results of the first one, which `scope` must hold.
    fn fragment_product<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scope: &mut FragmentScope<'_, 'c, 't, Extension>,
        position: usize,
        layout: FragmentLayout,
        fragment: usize,
        half: Option<usize>,
    ) -> Result<(), Error> {
        let location = self.location;
        let region = scope.region;
        let instruction = &region.instructions()[position];
        let (contraction, [left_axis, right_axis]) = contraction(region, position).unwrap();
        let steps = contraction / CONTRACTION;
        let together = accumulates_together(contraction, layout.fragments(scope.groups));
        let fragments = if together { 0..layout.fragments(scope.groups) } else { fragment..fragment + 1 };
        let [left, right] = [instruction.inputs()[0], instruction.inputs()[1]];
        let data_type = array_type(region, left).data_type();
        let mut columns = Vec::with_capacity(fragments.len());
        for fragment in fragments.clone() {
            columns.push(self.fragment_column(block, scope, layout, fragment, scope.thread.input)?);
        }

        // Both inputs take consecutive elements along the contraction. The four pairs of the left-hand side input
        // belong to the two rows of the thread, first for the upper and then for the lower eight elements.
        let zero = self.literal(block, DataType::F32, 0)?;
        let mut sums = vec![[zero; 4]; columns.len()];
        if half == Some(1) {
            // Continue with the sums of the first half.
            for (fragment, sums) in sums.iter_mut().enumerate() {
                for (index, sum) in sums.iter_mut().enumerate() {
                    let element = Element { fragment, half: index / 2, pair: index % 2 };
                    *sum = scope.elements[&(instruction.outputs()[0], layout, element)];
                }
            }
        }
        let rhs = scope.buffer(right)?.clone();
        let extent = self.index(block, contraction)?;
        let width = self.index(block, array_type(region, instruction.outputs()[0]).static_dimensions().unwrap()[1])?;
        let thread = scope.thread;
        let issue = |block: &mut DetachedBlock<'c, 't>,
                     step: KernelValue<'c, 't>,
                     left: [KernelValue<'c, 't>; 4],
                     sums: &mut [[KernelValue<'c, 't>; 4]]| {
            for (&column, sums) in columns.iter().zip(sums) {
                let mut registers = left.to_vec();
                for upper in [0, 8] {
                    let mut pair = Vec::with_capacity(2);
                    for next in 0..2 {
                        let k = self.fragment_contraction(block, thread.column, step, upper + next)?;
                        let index = if right_axis == 0 {
                            self.row_major_index(block, k, width, column)?
                        } else {
                            self.row_major_index(block, column, extent, k)?
                        };

                        pair.push(self.load(block, &rhs, index)?);
                    }

                    registers.push(self.warp_input(block, data_type, [pair[0], pair[1]])?);
                }

                registers.extend(*sums);
                *sums = self.warp_product(block, data_type, &registers)?;
            }

            Ok::<_, Error>(())
        };

        if together && scope.plan.layouts[left.index()].is_none() {
            let lhs = scope.buffer(left)?.clone();
            let index = self.mlir_context.index_type();
            let float = self.mlir_context.float32_type();
            let mut arguments = vec![(index.as_ref(), location)];
            arguments.extend(vec![(float.as_ref(), location); 4 * sums.len()]);
            let initial = sums.iter().flatten().copied().collect::<Vec<_>>();
            let mut body = self.mlir_context.block(&arguments);
            let step = body.argument(0)?.as_ref();

            // The array of a split tile starts at the current half, while the left-hand side input is complete.
            let left_step = match half {
                Some(half @ 1..) => {
                    let first = self.index(&mut body, half * contraction / 2)?;
                    append(&mut body, arith::addi(step, first, location)?)?
                }
                _ => step,
            };
            for (position, sum) in sums.iter_mut().flatten().enumerate() {
                *sum = body.argument(position + 1)?.as_ref();
            }

            let height = self.index(&mut body, array_type(region, left).static_dimensions().unwrap()[1])?;
            let mut registers = Vec::with_capacity(4);
            for upper in [0, 8] {
                for row in scope.thread.rows {
                    let mut pair = Vec::with_capacity(2);
                    for next in 0..2 {
                        let k = self.fragment_contraction(&mut body, scope.thread.column, left_step, upper + next)?;
                        let index = if left_axis == 0 {
                            self.row_major_index(&mut body, k, height, row)?
                        } else {
                            self.row_major_index(&mut body, row, height, k)?
                        };

                        pair.push(self.load(&mut body, &lhs, index)?);
                    }

                    registers.push(self.warp_input(&mut body, data_type, [pair[0], pair[1]])?);
                }
            }

            issue(&mut body, step, registers.try_into().unwrap(), &mut sums)?;

            let results = sums.iter().flatten().copied().collect::<Vec<_>>();
            body.append_operation(scf::r#yield(&results, location)?)?;

            let lower = self.index(block, 0)?;
            let upper = if half.is_some() { self.index(block, contraction / 2)? } else { extent };
            let stride = self.index(block, CONTRACTION)?;
            let results = block.append_operation(scf::r#for(
                lower,
                upper,
                stride,
                &initial,
                false,
                body.try_into()?,
                location,
            )?)?;

            for (position, sum) in sums.iter_mut().flatten().enumerate() {
                *sum = results.result(position)?.as_ref();
            }
        } else {
            if !scope.inputs.contains_key(&position) {
                let mut inputs = Vec::with_capacity(steps);
                for step in 0..steps {
                    inputs.push(self.fragment_input(block, scope, left, left_axis, contraction, step)?);
                }
                scope.inputs.insert(position, inputs);
            }

            for (step, &registers) in scope.inputs[&position].iter().enumerate() {
                let offset = self.index(block, CONTRACTION * step)?;
                issue(block, offset, registers, &mut sums)?;
            }
        }

        for (fragment, sums) in fragments.zip(sums) {
            for (index, sum) in sums.into_iter().enumerate() {
                let element = Element { fragment, half: index / 2, pair: index % 2 };
                scope.elements.insert((instruction.outputs()[0], layout, element), sum);
            }
        }

        Ok(())
    }

    /// Packs the left-hand side input of one `step` of a product in four registers.
    fn fragment_input<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scope: &mut FragmentScope<'_, 'c, 't, Extension>,
        input: AtomId,
        axis: usize,
        contraction: usize,
        step: usize,
    ) -> Result<[KernelValue<'c, 't>; 4], Error> {
        let r#type = array_type(scope.region, input);
        let layout = FragmentLayout::Matrix { columns: contraction, split: false };
        let mut registers = Vec::with_capacity(4);
        for fragment in [2 * step, 2 * step + 1] {
            for half in 0..2 {
                let mut pair = Vec::with_capacity(2);
                for next in 0..2 {
                    let element = Element { fragment, half, pair: next };
                    pair.push(if axis == 1 {
                        self.fragment_element(block, scope, input, layout, element)?
                    } else {
                        let start = self.index(block, CONTRACTION * step)?;
                        let upper = COLUMNS * (fragment % 2) + next;
                        let k = self.fragment_contraction(block, scope.thread.column, start, upper)?;
                        let height = self.index(block, shape(&r#type)?[1])?;
                        let index = self.row_major_index(block, k, height, scope.thread.rows[half])?;
                        self.load(block, scope.buffer(input)?, index)?
                    });
                }

                registers.push(self.warp_input(block, r#type.data_type(), [pair[0], pair[1]])?);
            }
        }

        Ok(registers.try_into().unwrap())
    }

    /// Returns the position along the contraction of the element at `offset` from the first one of the thread.
    fn fragment_contraction(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        first: KernelValue<'c, 't>,
        step: KernelValue<'c, 't>,
        offset: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let start = append(block, arith::addi(step, first, self.location)?)?;
        let offset = self.index(block, offset)?;
        append(block, arith::addi(start, offset, self.location)?)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::ops::Range;

    #[cfg(feature = "xla")]
    use std::process::abort;
    #[cfg(feature = "xla")]
    use std::sync::mpsc::{RecvTimeoutError, channel};
    #[cfg(feature = "xla")]
    use std::thread::spawn;
    #[cfg(feature = "xla")]
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayElement, ArrayType, DataType, bf16, f16};
    use ryft_kernels::{KernelCompiler, KernelDefinition, KernelSchedule, KernelSetting};
    use ryft_macros::kernel;
    use ryft_mlir::{Context, Module, OperationRef, Region};

    #[cfg(feature = "xla")]
    use ryft_core::{Array, ConvertElementType, Reshape};
    #[cfg(feature = "xla")]
    use ryft_xla::{KernelCompilerBinding, Session};

    use crate::kernels::gpu::lowering::tests::{
        Site, assert_serializes, attention_definitions, evaluate, integer_constant, producer, run_thread,
    };
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::tests::{is_named, named_operations, operations};
    use crate::kernels::gpu::{Compiler, Error, Launch, Mma, Options, Target};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{check_gpu_kernel, gpu_session, gpu_target, run_gpu_kernel_outputs};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Number of iterations that the tables of the test kernels can hold.
    const VISITS: usize = 6;

    /// Adds the products of scaled weights and values. The table can select a tile past the end of the values.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn weighted_sums<T: ArrayElement, const ROWS: usize, const KEYS: usize, const COLUMNS: usize>(
        #[input(data_type = F32, rank = 2)] weights: &Array,
        #[input(data_type = F32, rank = 2)] scales: &Array,
        #[input(data_type = T, rank = 2)] values: &Array,
        #[input(data_type = U32, rank = 2)] table: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[output(data_type = F32, shape = [ROWS, COLUMNS])] output: &mut Array,
    ) {
        let weight_tiles = weights.tiles([1, ROWS * KEYS]).pad(0.0);
        let scale_tiles = scales.tiles([1, ROWS]).pad(0.0);
        let value_tiles = values.tiles([1, KEYS * COLUMNS]).pad(0.0);
        let entries = table.tiles([1, 1]).pad(0);
        let count = limit.load();

        let mut sum = full::<f32>([ROWS, COLUMNS], 0.5);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 3)]
        while visit < count {
            let tile = entries.load([0u32, visit]).reshape([]);
            let weight = weight_tiles.load([visit, 0u32]).reshape([ROWS, KEYS]);
            let scale = scale_tiles.load([visit, 0u32]).reshape([ROWS, 1]);
            let value = value_tiles.load([tile, 0u32]).reshape([KEYS, COLUMNS]);
            sum += ((weight * scale) as T).dot::<f32>(value);
            visit += 1u32;
        }

        output.store(sum);
    }

    /// Multiplies queries by keys, reduces the scores of each row and multiplies them by values. The keys and values
    /// are tiles of wider matrices, so their rows are not contiguous.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn attention<T: ArrayElement, const ROWS: usize, const KEYS: usize, const CHANNELS: usize, const STAGES: usize>(
        #[input(data_type = T, rank = 2)] queries: &Array,
        #[input(data_type = T, rank = 2)] keys: &Array,
        #[input(data_type = T, rank = 2)] values: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[output(data_type = F32, shape = [ROWS, CHANNELS])] sums: &mut Array,
        #[inout(data_type = F32, rank = 2)] maxima: &mut Array,
        #[output(data_type = F32, shape = [ROWS])] normalizers: &mut Array,
        #[inout(data_type = F32, rank = 2)] scores: &mut Array,
    ) {
        let query = queries.load();
        let key_tiles = keys.tiles([KEYS, CHANNELS]).pad(0.0);
        let value_tiles = values.tiles([KEYS, CHANNELS]).pad(0.0);
        let score_tiles = scores.tiles([1, ROWS * KEYS]);
        let count = limit.load();

        let mut maximum = maxima.load().reshape([ROWS, 1]);
        let mut normalizer = zeros::<f32>([ROWS, 1]);
        let mut sum = zeros::<f32>([ROWS, CHANNELS]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = STAGES)]
        while visit < count {
            let key = key_tiles.load([visit, 1u32]);
            let value = value_tiles.load([visit, 1u32]);
            let products = query.dot::<f32>(key.transpose([1, 0]));
            let next = maximum.maximum(products.max_keep_dims([1]));

            // The factor is not a power of two, so the result depends on the order of the additions.
            normalizer = normalizer + (products * 0.1).sum_keep_dims([1]);
            score_tiles.store([visit, 0u32], (products - next).reshape([1, ROWS * KEYS]));
            sum = sum + (products as T).dot::<f32>(value);
            maximum = next;
            visit += 1u32;
        }

        sums.store(sum - maximum);
        maxima.store(maximum.reshape([1, ROWS]));
        normalizers.store(normalizer.reshape([ROWS]));
    }

    /// Uses a product in a way that needs elements from other threads, except for the default case.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn rearranged<const CASE: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[output(data_type = F32, shape = [32, 32])] output: &mut Array,
    ) {
        let left_tiles = left.tiles([32, 32]).pad(0.0);
        let right_tiles = right.tiles([32, 32]).pad(0.0);
        let count = limit.load();
        let mut sum = zeros::<f32>([32, 32]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 2)]
        while visit < count {
            let queries = left_tiles.load([visit, 0u32]);
            let keys = right_tiles.load([visit, 0u32]);
            let product = queries.dot::<f32>(keys);
            #[specialize]
            let result = if CASE == 0 {
                product
            } else if CASE == 1 {
                product.transpose([1, 0])
            } else if CASE == 2 {
                queries.dot::<f32>(product as bf16)
            } else if CASE == 3 {
                (product as bf16).transpose([1, 0]).dot::<f32>(keys)
            } else if CASE == 4 {
                product.sum_keep_dims([0]).broadcast([32, 32], [0, 1])
            } else {
                product.reshape([1024]).sum_keep_dims([0]).reshape([]) + product
            };
            sum += result;
            visit += 1u32;
        }
        output.store(sum);
    }

    /// Adds products of tiles in a loop whose body or whose surrounding instructions also do something else. The
    /// pipeline only emits case 6. The others need an effect, a barrier or shared memory that it does not have.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn observed<const CASE: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 2)] marks: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[inout(data_type = F32, rank = 2)] trace: &mut Array,
        #[output(data_type = F32, shape = [32, 32])] output: &mut Array,
    ) {
        let left_tiles = left.tiles([32, 32]).pad(0.0);
        let right_tiles = right.tiles([32, 32]).pad(0.0);
        let mark_tiles = marks.tiles([1, 32]).pad(0);
        let count = limit.load();
        let scale = trace.slice([0..1, 0..1]).load().reshape([]);
        let mut sum = zeros::<f32>([32, 32]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 2)]
        while visit < count {
            let queries = left_tiles.load([visit, 0u32]);
            let keys = right_tiles.load([visit, 0u32]);
            let mark = mark_tiles.load([visit, 0u32]).reshape([32]);
            #[specialize]
            let product = if CASE == 2 {
                queries.dot::<f32>(keys) * (mark.min([0]) as f32)
            } else if CASE == 3 {
                queries.dot::<f32>(keys) * (mark.max([0]) as f32)
            } else if CASE == 4 {
                left.slice([0..32, 0..32]).load().dot::<f32>(keys)
            } else if CASE == 5 {
                concatenate([queries, keys], 1).dot::<f32>(concatenate([keys, queries], 0))
            } else {
                queries.dot::<f32>(keys) + mark.sum([0]) as f32
            };
            sum += product;
            #[specialize]
            if CASE == 0 {
                trace.store(sum);
            } else if CASE == 1 {
                trace.store(keys as f32);
            }
            visit += 1u32;
        }

        #[specialize]
        if CASE == 7 {
            output.store(sum * (visit as f32));
        } else if CASE == 8 {
            output.store(sum * scale);
            trace.store(sum);
        } else if CASE == 9 {
            output.store(sum);
            output.store(sum * 2.0);
        } else {
            output.store(sum);
        }
    }

    /// Adds products that contract the given axes of their inputs, with the row sums of the result if `TOTALS` is one.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn contractions<
        T: ArrayElement,
        const LEFT: usize,
        const RIGHT: usize,
        const ROWS: usize,
        const KEYS: usize,
        const COLUMNS: usize,
        const STAGES: usize,
        const TOTALS: usize,
    >(
        #[input(data_type = T, rank = 2)] left: &Array,
        #[input(data_type = T, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[inout(data_type = F32, rank = 2)] output: &mut Array,
        #[inout(data_type = F32, rank = 1)] totals: &mut Array,
    ) {
        let left_tiles = left.tiles([1, ROWS * KEYS]).pad(0.0);
        let right_tiles = right.tiles([1, KEYS * COLUMNS]).pad(0.0);
        let count = limit.load();
        let mut sum = output.load();
        let mut total = zeros::<f32>([ROWS, 1]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = STAGES)]
        while visit < count {
            let queries = left_tiles.load([visit, 0u32]);
            let keys = right_tiles.load([visit, 0u32]);
            #[specialize]
            let product = if LEFT == 1 && RIGHT == 0 {
                queries.reshape([ROWS, KEYS]).dot::<f32>(keys.reshape([KEYS, COLUMNS]), contracting = ([1], [0]))
            } else if LEFT == 0 && RIGHT == 0 {
                queries.reshape([KEYS, ROWS]).dot::<f32>(keys.reshape([KEYS, COLUMNS]), contracting = ([0], [0]))
            } else if LEFT == 1 {
                queries.reshape([ROWS, KEYS]).dot::<f32>(keys.reshape([COLUMNS, KEYS]), contracting = ([1], [1]))
            } else {
                queries.reshape([KEYS, ROWS]).dot::<f32>(keys.reshape([COLUMNS, KEYS]), contracting = ([0], [1]))
            };
            sum += product;
            #[specialize]
            if TOTALS == 1 {
                total = total + sum.sum_keep_dims([1]);
            }
            visit += 1u32;
        }
        output.store(sum);
        #[specialize]
        if TOTALS == 1 {
            totals.store((total + sum.max_keep_dims([1])).reshape([ROWS]));
        }
    }

    /// Combines a matrix in registers with a tile that threads evaluate on demand. Every case adds one operation or
    /// one pair of layouts.
    #[kernel(crate = "ryft_kernels", inline)]
    fn combination<const CASE: usize, const ROWS: usize>(product: &Array, tile: &Array, scale: &Array) -> Array {
        #[specialize]
        let result = if CASE == 0 {
            product * 0.5 - tile
        } else if CASE == 1 {
            product + product.maximum(tile) * product.minimum(0.0)
        } else if CASE == 2 {
            (3.0 - product) * scale
        } else if CASE == 3 {
            product + tile.sum([0])
        } else if CASE == 4 {
            tile.sum_keep_dims([0]) - product
        } else if CASE == 5 {
            product * tile.sum_keep_dims([1])
        } else if CASE == 6 {
            product + product.sum_keep_dims([1])
        } else if CASE == 7 {
            product.sum([1]).reshape([ROWS, 1]) - product
        } else if CASE == 8 {
            product - select(product > 0.0, full::<f32>([ROWS, 16], 2.0), 1.0).product_keep_dims([1])
        } else if CASE == 9 {
            product - select(product > 0.0, full::<f32>([ROWS, 16], 2.0), 1.0).product([1]).reshape([ROWS, 1])
        } else if CASE == 10 {
            product - product.max_keep_dims([1])
        } else if CASE == 11 {
            product - product.min([1]).reshape([ROWS, 1])
        } else if CASE == 12 {
            product + product.sum_keep_dims([1]).sum([1]).reshape([ROWS, 1])
        } else if CASE == 13 {
            product + product.sum_keep_dims([1]).sum_keep_dims([1])
        } else if CASE == 14 {
            product
                - select(product > 0.0, full::<f32>([ROWS, 16], 2.0), 1.0)
                    .product_keep_dims([1])
                    .product_keep_dims([1])
        } else if CASE == 15 {
            product
                - product.max_keep_dims([1]).max_keep_dims([1]) * product.min_keep_dims([1]).min([1]).reshape([ROWS, 1])
        } else if CASE == 16 {
            let integers = product as i32;
            let signs = select(integers > 0, full::<i32>([ROWS, 16], 2), -1);
            let rows = integers.sum_keep_dims([1]) + signs.product_keep_dims([1]);
            let extrema = integers.max_keep_dims([1]) - integers.min_keep_dims([1]);
            (integers - rows.sum_keep_dims([1]) * extrema.min_keep_dims([1])) as f32
        } else if CASE == 17 {
            let integers = (product + 500.0) as u32;
            let signs = select(integers > 500u32, full::<u32>([ROWS, 16], 2), 1u32);
            let rows = integers.sum_keep_dims([1]) + signs.product_keep_dims([1]);
            let extrema = integers.max_keep_dims([1]) - integers.min_keep_dims([1]);
            (integers + rows.max_keep_dims([1]) + extrema.product_keep_dims([1])) as f32
        } else if CASE == 18 {
            (product.sum([1]) + tile.sum([1]) * 2.0).broadcast([ROWS, 16], [0]) + product
        } else if CASE == 19 {
            product.max_keep_dims([1]).broadcast([ROWS, 16], [0, 1]) + tile
        } else if CASE == 20 {
            product.sum([1]).broadcast([ROWS, 1], [0]) + product
        } else if CASE == 21 {
            (product.sum([1]).broadcast([ROWS, 2, 8], [0]) + product.reshape([ROWS, 2, 8])).reshape([ROWS, 16])
        } else if CASE == 22 {
            (product.reshape([ROWS, 2, 8]) * tile.reshape([ROWS, 2, 8])).reshape([ROWS, 16])
        } else if CASE == 23 {
            (product.reshape([2, ROWS * 8]) - tile.reshape([2, ROWS * 8])).reshape([ROWS, 16])
        } else if CASE == 24 {
            (product.sum([1]).reshape([4, ROWS / 4]) * 2.0 + tile.sum([1]).reshape([4, ROWS / 4])).reshape([ROWS, 1])
                + product
        } else if CASE == 25 {
            select(product < tile, product, tile * 2.0) + select(product.sum_keep_dims([1]) > 0.0, product, tile)
        } else if CASE == 26 {
            ((product as bf16) as f32)
                + ((product as f16) as f32)
                + ((product > tile) as f32)
                + ((product as i32) as f32)
        } else if CASE == 27 {
            let scaled = product * 0.0625;
            let rounded = scaled.floor() + scaled.ceil() * 2.0 + scaled.abs() - (-scaled).sign();
            let limited = scaled.clamp(-2.0, 2.0) / 4.0 + product % 7.0 + scaled.round();
            rounded + limited.stop_gradient()
        } else if CASE == 28 {
            let scaled = (product * 0.01).clamp(-1.0, 1.0);
            let positive = scaled.abs() + 0.5;
            let roots = positive.sqrt() + positive.rsqrt() + positive.log() + positive.ln_1p() + positive.pow(1.5);
            let waves = scaled.sin() + scaled.cos() + scaled.tan() + scaled.tanh() + scaled.atan2(positive);
            roots + waves + scaled.exp() + scaled.exp_m1() + scaled.logistic() + scaled.erf()
        } else if CASE == 29 {
            let integers = product as i32;
            let bits = ((integers & 12) | 1) ^ (integers.shift_left(2)) ^ integers.shift_right_arithmetic(1);
            let flags = !(integers > 3) & (integers != 5) | (integers == 9);
            let natural = (product + 500.0) as u32;
            let counts = natural.count_leading_zeros() + natural.saturating_sub(510u32) + natural % 7u32;
            select(flags, bits, integers / 3) as f32 + counts as f32
        } else if CASE == 30 {
            product.sum([1]).reshape([1, ROWS]).broadcast([16, ROWS], [0, 1]).transpose([1, 0]) + product
        } else if CASE == 31 {
            (product.max_keep_dims([1]) + tile.reshape([2, ROWS, 8])).reshape([ROWS, 16])
        } else if CASE == 32 {
            (product.reshape([1, ROWS, 16]) + product).reshape([ROWS, 16])
        } else if CASE == 33 {
            (product.sum([1]) + product.sum_keep_dims([1]).reshape([1, ROWS])).reshape([ROWS, 1]) + product
        } else if CASE == 34 {
            product + product.reshape([16, ROWS]).sum([0]).reshape([ROWS, 1])
        } else if CASE == 35 {
            product + product.sum([0, 1])
        } else if CASE == 36 {
            product + product.reshape([ROWS, 2, 8]).sum([2]).sum([1]).reshape([ROWS, 1])
        } else if CASE == 37 {
            product + product.mean_keep_dims([1])
        } else if CASE == 38 {
            product - select((product > 0.0).any_keep_dims([1]), full::<f32>([ROWS, 1], 2.0), 1.0)
        } else if CASE == 39 {
            product.reshape([16, ROWS]).transpose([1, 0]) + tile
        } else if CASE == 40 {
            product.broadcast([ROWS, 16], [0, 1]) + tile
        } else if CASE == 41 {
            product + product.sum([1]).transpose([0]).reshape([ROWS, 1])
        } else if CASE == 42 {
            product + tile.mean_keep_dims([1])
        } else if CASE == 43 {
            let weights = (iota::<u32>(16) % 3u32) as f32;
            let extrema = tile.max_keep_dims([1]) + tile.min_keep_dims([1]) + tile.max([0]) + tile.min([0]);
            let signs = select(tile > 0.0, full::<f32>([ROWS, 16], 2.0), 1.0).product_keep_dims([1]);
            let swapped = tile.transpose([1, 0]).reshape([2, 8, ROWS]).transpose([2, 0, 1]).reshape([ROWS, 16]);
            let repeated = tile.sum([1]).broadcast([ROWS, 16], [0]) + ones::<f32>([ROWS, 16]);
            product * weights + extrema - signs + swapped + repeated + zeros::<f32>([ROWS, 16])
        } else if CASE == 44 {
            ((product as i64) as f32) + product
        } else if CASE == 45 {
            let rows = product.sum_keep_dims([1]);
            let corner = tile.sum([0, 1]).reshape([1, 1]);
            let halves = (rows as bf16) as f32 + (rows as f16) as f32;
            let casts = halves + (rows as i32) as f32 + ((rows + 5000.0) as u32) as f32 + (rows > 0.0) as f32;
            let limited = (-rows).abs().maximum(corner).minimum(rows * scale);
            product + casts - limited + rows.product([1]).reshape([ROWS, 1])
        } else {
            product
        };
        result
    }

    /// Applies [`combination`] to each product in the loop and stores the results (`PLACE` is zero), or applies it to
    /// their sum after the loop. The second sum never depends on complete rows, so groups of warps can divide it.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation, inline(combination))]
    fn combinations<const CASE: usize, const PLACE: usize, const ROWS: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = F32, rank = 2)] tile: &Array,
        #[input(data_type = F32, rank = 0)] scale: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[inout(data_type = F32, rank = 2)] trace: &mut Array,
        #[output(data_type = F32, shape = [ROWS, 16])] output: &mut Array,
        #[output(data_type = F32, shape = [ROWS, 16])] divided: &mut Array,
    ) {
        let left_tiles = left.tiles([1, ROWS * 16]).pad(0.0);
        let right_tiles = right.tiles([1, 256]).pad(0.0);
        let trace_tiles = trace.tiles([1, ROWS * 16]);
        let values = tile.load();
        let factor = scale.load();
        let count = limit.load();
        let mut sum = zeros::<f32>([ROWS, 16]);
        let mut other = zeros::<f32>([ROWS, 16]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 2)]
        while visit < count {
            let queries = left_tiles.load([visit, 0u32]).reshape([ROWS, 16]);
            let keys = right_tiles.load([visit, 0u32]).reshape([16, 16]);
            let product = queries.dot::<f32>(keys);
            #[specialize]
            if PLACE == 0 {
                let result = combination::<CASE, ROWS>(product, queries as f32, factor);
                trace_tiles.store([visit, 0u32], result.reshape([1, ROWS * 16]));
                sum += result;
            } else {
                sum += product;
            }
            other += queries.dot::<f32>((keys as f32 * 2.0) as bf16);
            visit += 1u32;
        }

        #[specialize]
        if PLACE == 0 {
            output.store(sum);
        } else {
            output.store(combination::<CASE, ROWS>(sum, values, factor));
        }
        divided.store(other);
    }

    /// Updates loop state of a different shape or type in each case. The first one and the tenth reduce state that has
    /// one element per row.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn states<const CASE: usize, const ROWS: usize, const HAS_ROWS: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = F32, rank = 2)] tile: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[inout(data_type = BF16, rank = 2)] products: &mut Array,
        #[inout(data_type = I32, rank = 2)] totals: &mut Array,
        #[inout(data_type = F32, rank = 2)] matrix: &mut Array,
        #[inout(data_type = F32, rank = 1)] rows: &mut Array,
        #[output(data_type = F32, shape = [ROWS, 16])] output: &mut Array,
        #[output(data_type = BF16, shape = [ROWS, 16])] divided: &mut Array,
        #[output(data_type = F16, shape = [ROWS, 16])] halves: &mut Array,
        #[output(data_type = U32, shape = [ROWS, 16])] naturals: &mut Array,
        #[output(data_type = Boolean, shape = [ROWS, 16])] flags: &mut Array,
        #[output(data_type = I32, shape = [ROWS])] integers: &mut Array,
    ) {
        let left_tiles = left.tiles([1, ROWS * 16]).pad(0.0);
        let right_tiles = right.tiles([1, 256]).pad(0.0);
        let product_tiles = products.tiles([1, ROWS * 16]);
        let total_tiles = totals.tiles([1, ROWS]);
        let values = tile.load();
        let count = limit.load();
        #[specialize]
        let mut state = if CASE == 0 {
            zeros::<f32>([ROWS, 1])
        } else if CASE == 1 {
            full::<f32>([ROWS], -1000.0)
        } else if CASE == 2 {
            values.reshape([ROWS, 2, 8])
        } else if CASE == 3 {
            values as i32
        } else if CASE == 4 {
            values as bf16
        } else if CASE == 5 {
            values > 0.0
        } else if CASE == 6 {
            zeros::<f32>([ROWS, 16])
        } else if CASE == 7 {
            zeros::<f32>([ROWS, 1])
        } else if CASE == 8 {
            values
        } else if CASE == 9 {
            zeros::<f32>([1, ROWS])
        } else if CASE == 10 {
            ones::<f32>([ROWS, 1])
        } else if CASE == 11 {
            zeros::<u32>([ROWS])
        } else if CASE == 12 {
            (iota::<u32>(16) as f32).broadcast([ROWS, 16], [1])
        } else if CASE == 13 {
            values * 2.0
        } else if CASE == 14 {
            values.sum_keep_dims([1]) > 0.0
        } else if CASE == 15 {
            values as f16
        } else if CASE == 16 {
            (values + 5.0) as u32
        } else if CASE == 17 {
            zeros::<i32>([ROWS])
        } else if CASE == 18 {
            zeros::<bf16>([ROWS, 1])
        } else {
            zeros::<f16>([ROWS])
        };
        let mut sum = zeros::<f32>([ROWS, 16]);
        let mut other = zeros::<f32>([ROWS, 16]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 2)]
        while visit < count {
            let queries = left_tiles.load([visit, 0u32]).reshape([ROWS, 16]);
            let keys = right_tiles.load([visit, 0u32]).reshape([16, 16]);
            let product = queries.dot::<f32>(keys);
            product_tiles.store([visit, 0u32], (product as bf16).reshape([1, ROWS * 16]));
            total_tiles.store([visit, 0u32], (product.sum([1]) as i32).reshape([1, ROWS]));
            #[specialize]
            if CASE == 0 {
                state = state + state.sum_keep_dims([1]) + product.min_keep_dims([1]);
            } else if CASE == 1 {
                state = state.maximum(product.max([1]));
            } else if CASE == 2 {
                state = state * 0.5 + product.reshape([ROWS, 2, 8]);
            } else if CASE == 3 {
                state = state + product as i32;
            } else if CASE == 4 {
                state = (state as f32 + product) as bf16;
            } else if CASE == 5 {
                state = (product > 0.0) ^ state;
            } else if CASE == 6 {
                sum += state;
                state = queries as f32;
            } else if CASE == 7 {
                sum += state;
                state = (queries as f32).sum_keep_dims([1]);
            } else if CASE == 8 {
                state = (state as bf16).dot::<f32>(keys).clamp(-3.0, 3.0);
            } else if CASE == 9 {
                state = state + product.sum([1]).reshape([1, ROWS]);
            } else if CASE == 10 {
                let factor = select(product.sum_keep_dims([1]) > 0.0, full::<f32>([ROWS, 1], 2.0), 1.0);
                state = state.product_keep_dims([1]) * factor;
            } else if CASE == 11 {
                state = state.maximum((product.max([1]) + 500.0) as u32);
            } else if CASE == 12 {
                state = state - product;
            } else if CASE == 13 {
                let next = sum + product;
                sum = state;
                state = next;
            } else if CASE == 14 {
                state = state ^ (product.sum_keep_dims([1]) > 0.0);
            } else if CASE == 15 {
                state = (state as f32 + product) as f16;
            } else if CASE == 16 {
                state = state + (product + 500.0) as u32;
            } else if CASE == 17 {
                state = state + product.sum([1]) as i32;
            } else if CASE == 18 {
                state = (state as f32 + product.sum_keep_dims([1])) as bf16;
            } else if CASE == 19 {
                state = (state as f32 - product.max([1])) as f16;
            }
            sum += product;
            other += queries.dot::<f32>((keys as f32 * 2.0) as bf16);
            visit += 1u32;
        }

        #[specialize]
        if HAS_ROWS == 1 {
            rows.store(state.reshape([ROWS]) as f32);
        } else {
            matrix.store(state.reshape([ROWS, 16]) as f32);
        }
        output.store(sum);
        divided.store(other as bf16);
        halves.store(other as f16);
        naturals.store((other + 5000.0) as u32);
        flags.store(other > 0.0);
        integers.store(sum.sum([1]) as i32);
    }

    /// Adds products in a loop whose body has a condition around a store or around a value.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn branches<const CASE: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[inout(data_type = F32, rank = 2)] trace: &mut Array,
        #[output(data_type = F32, shape = [16, 16])] output: &mut Array,
    ) {
        let left_tiles = left.tiles([1, 256]).pad(0.0);
        let right_tiles = right.tiles([1, 256]).pad(0.0);
        let count = limit.load();
        let mut sum = zeros::<f32>([16, 16]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 2)]
        while visit < count {
            let queries = left_tiles.load([visit, 0u32]).reshape([16, 16]);
            let keys = right_tiles.load([visit, 0u32]).reshape([16, 16]);
            #[specialize]
            if CASE == 0 {
                sum += queries.dot::<f32>(keys);
                if visit < 3u32 {
                    trace.store(sum);
                }
            } else {
                let scale = if visit < 2u32 { full::<f32>([], 2.0) } else { full::<f32>([], 1.0) };
                sum += queries.dot::<f32>(keys) * scale;
            }
            visit += 1u32;
        }
        output.store(sum);
    }

    /// Adds products of tiles that are parts of wider matrices. The ring aligns each of them, which leaves gaps.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn aligned_products(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[output(data_type = F32, shape = [16, 8])] output: &mut Array,
    ) {
        let left_tiles = left.tiles([16, 48]).pad(0.0);
        let right_tiles = right.tiles([48, 8]).pad(0.0);
        let count = limit.load();
        let mut sum = zeros::<f32>([16, 8]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 2)]
        while visit < count {
            sum += left_tiles.load([visit, 1u32]).dot::<f32>(right_tiles.load([visit, 1u32]));
            visit += 1u32;
        }
        output.store(sum);
    }

    /// Adds products of tiles with gaps in the ring, where the ordinary lowering needs less memory than whole tiles.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn gap_products(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[output(data_type = F32, shape = [16, 24])] output: &mut Array,
    ) {
        let left_tiles = left.tiles([16, 96]).pad(0.0);
        let right_tiles = right.tiles([1, 96 * 24]).pad(0.0);
        let count = limit.load();
        let mut sum = zeros::<f32>([16, 24]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 4)]
        while visit < count {
            let keys = right_tiles.load([visit, 0u32]).reshape([96, 24]);
            sum += left_tiles.load([visit, 1u32]).dot::<f32>(keys);
            visit += 1u32;
        }
        output.store(sum);
    }

    /// Adds products with tiles that are stored in cells of eight rows and eight contracted elements. In case 1, two
    /// products read each tile. In case 2, the left-hand side input is the result of another product.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn cell_products<const CASE: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[output(data_type = F32, shape = [32, 32])] output: &mut Array,
    ) {
        let cells = right.tiles([1, 32 * 128]).pad(0.0);
        let queries = left.load();
        let count = limit.load();
        let mut sum = zeros::<f32>([32, 32]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 2)]
        while visit < count {
            let keys = cells.load([visit, 0u32]).reshape([16, 4, 8, 8]).transpose([1, 2, 0, 3]).reshape([32, 128]);
            #[specialize]
            if CASE == 2 {
                let projection = queries.dot::<f32>(full::<bf16>([128, 128], 0.5));
                sum += (projection as bf16).dot::<f32>(keys.transpose([1, 0]));
            } else {
                sum += queries.dot::<f32>(keys.transpose([1, 0]));
            }
            #[specialize]
            if CASE == 1 {
                sum += queries.dot::<f32>(keys.transpose([1, 0]));
            }
            visit += 1u32;
        }
        output.store(sum);
    }

    /// Adds products whose left-hand side tiles are contiguous, which both pipelines with sums in registers support.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn common_products(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[output(data_type = F32, shape = [64, 64])] output: &mut Array,
    ) {
        let left_tiles = left.tiles([64, 64]).pad(0.0);
        let right_tiles = right.tiles([64, 64]).pad(0.0);
        let count = limit.load();
        let mut sum = zeros::<f32>([64, 64]);
        let mut visit = 0u32;
        #[bound(6)]
        #[pipeline(stages = 2)]
        while visit < count {
            sum += left_tiles.load([visit, 0u32]).dot::<f32>(right_tiles.load([visit, 0u32]));
            visit += 1u32;
        }
        output.store(sum);
    }

    /// Returns a definition of [`contractions`].
    fn contraction_definition<
        T: ArrayElement,
        const LEFT: usize,
        const RIGHT: usize,
        const ROWS: usize,
        const KEYS: usize,
        const COLUMNS: usize,
        const STAGES: usize,
        const TOTALS: usize,
    >() -> KernelDefinition<GpuOperation> {
        contractions::definition::<T, LEFT, RIGHT, ROWS, KEYS, COLUMNS, STAGES, TOTALS>(
            &ArrayType::new_static(T::data_type(), [VISITS, ROWS * KEYS]),
            &ArrayType::new_static(T::data_type(), [VISITS, KEYS * COLUMNS]),
            &ArrayType::scalar(DataType::U32),
            &ArrayType::new_static(DataType::F32, [ROWS, COLUMNS]),
            &ArrayType::new_static(DataType::F32, [ROWS]),
        )
        .unwrap()
    }

    /// Returns a definition of [`cell_products`].
    fn cell_definition<const CASE: usize>() -> KernelDefinition<GpuOperation> {
        cell_products::definition::<CASE>(
            &ArrayType::new_static(DataType::BF16, [32, 128]),
            &ArrayType::new_static(DataType::BF16, [VISITS, 32 * 128]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap()
    }

    /// Returns kernels with a tile that can arrive in halves and the slots that the halves then have. The tile depends
    /// on a table and has padding in the first kernel, and it is the only tile of the last one.
    fn split_definitions() -> [(KernelDefinition<GpuOperation>, usize); 4] {
        [
            (weighted_definition::<bf16, 16, 128, 48>(), 5),
            (contraction_definition::<bf16, 1, 0, 32, 128, 48, 2, 1>(), 3),
            (contraction_definition::<f16, 0, 0, 32, 128, 48, 4, 0>(), 7),
            (cell_definition::<0>(), 3),
        ]
    }

    /// Returns a definition of [`combinations`].
    fn combination_definition<const CASE: usize, const PLACE: usize, const ROWS: usize>()
    -> KernelDefinition<GpuOperation> {
        combinations::definition::<CASE, PLACE, ROWS>(
            &ArrayType::new_static(DataType::BF16, [VISITS, ROWS * 16]),
            &ArrayType::new_static(DataType::BF16, [VISITS, 256]),
            &ArrayType::new_static(DataType::F32, [ROWS, 16]),
            &ArrayType::scalar(DataType::F32),
            &ArrayType::scalar(DataType::U32),
            &ArrayType::new_static(DataType::F32, [VISITS, ROWS * 16]),
        )
        .unwrap()
    }

    /// Returns a definition of [`states`].
    fn state_definition<const CASE: usize, const ROWS: usize, const HAS_ROWS: usize>() -> KernelDefinition<GpuOperation>
    {
        states::definition::<CASE, ROWS, HAS_ROWS>(
            &ArrayType::new_static(DataType::BF16, [VISITS, ROWS * 16]),
            &ArrayType::new_static(DataType::BF16, [VISITS, 256]),
            &ArrayType::new_static(DataType::F32, [ROWS, 16]),
            &ArrayType::scalar(DataType::U32),
            &ArrayType::new_static(DataType::BF16, [VISITS, ROWS * 16]),
            &ArrayType::new_static(DataType::I32, [VISITS, ROWS]),
            &ArrayType::new_static(DataType::F32, [ROWS, 16]),
            &ArrayType::new_static(DataType::F32, [ROWS]),
        )
        .unwrap()
    }

    /// Returns the definitions of one case of [`combinations`] with their number of rows, in the loop and after it.
    fn combination_case<const CASE: usize>() -> [(usize, KernelDefinition<GpuOperation>); 4] {
        [
            (16, combination_definition::<CASE, 0, 16>()),
            (16, combination_definition::<CASE, 1, 16>()),
            (32, combination_definition::<CASE, 0, 32>()),
            (32, combination_definition::<CASE, 1, 32>()),
        ]
    }

    /// Returns the definitions of one case of [`states`] with their number of rows.
    fn state_case<const CASE: usize, const HAS_ROWS: usize>() -> [(usize, KernelDefinition<GpuOperation>); 2] {
        [(16, state_definition::<CASE, 16, HAS_ROWS>()), (32, state_definition::<CASE, 32, HAS_ROWS>())]
    }

    /// Returns all cases of [`states`].
    fn state_cases() -> Vec<[(usize, KernelDefinition<GpuOperation>); 2]> {
        vec![
            state_case::<0, 1>(),
            state_case::<1, 1>(),
            state_case::<2, 0>(),
            state_case::<3, 0>(),
            state_case::<4, 0>(),
            state_case::<5, 0>(),
            state_case::<6, 0>(),
            state_case::<7, 1>(),
            state_case::<8, 0>(),
            state_case::<9, 1>(),
            state_case::<10, 1>(),
            state_case::<11, 1>(),
            state_case::<12, 0>(),
            state_case::<13, 0>(),
            state_case::<14, 1>(),
            state_case::<15, 0>(),
            state_case::<16, 0>(),
            state_case::<17, 1>(),
            state_case::<18, 1>(),
            state_case::<19, 1>(),
        ]
    }

    /// Returns all cases of [`combinations`] with the reason why the pipeline declines them.
    fn combination_cases() -> Vec<([(usize, KernelDefinition<GpuOperation>); 4], Option<&'static str>)> {
        let operation = Some("the operation cannot read a product from registers");
        let broadcast = Some("the broadcast does not repeat rows");
        let shapes = Some("the inputs in registers have different shapes");
        let reduction = Some("the reduction is not a sum, a product or an extremum of complete rows");
        let data_type = Some("registers cannot hold results with this data type");
        let incomplete = Some("the result does not have complete rows");
        let demand = Some("the kernel needs an operation that threads cannot evaluate on demand");
        vec![
            (combination_case::<0>(), None),
            (combination_case::<1>(), None),
            (combination_case::<2>(), None),
            (combination_case::<3>(), None),
            (combination_case::<4>(), None),
            (combination_case::<5>(), None),
            (combination_case::<6>(), None),
            (combination_case::<7>(), None),
            (combination_case::<8>(), None),
            (combination_case::<9>(), None),
            (combination_case::<10>(), None),
            (combination_case::<11>(), None),
            (combination_case::<12>(), None),
            (combination_case::<13>(), None),
            (combination_case::<14>(), None),
            (combination_case::<15>(), None),
            (combination_case::<16>(), None),
            (combination_case::<17>(), None),
            (combination_case::<18>(), None),
            (combination_case::<19>(), None),
            (combination_case::<20>(), None),
            (combination_case::<21>(), None),
            (combination_case::<22>(), None),
            (combination_case::<23>(), None),
            (combination_case::<24>(), None),
            (combination_case::<25>(), None),
            (combination_case::<26>(), None),
            (combination_case::<27>(), None),
            (combination_case::<28>(), None),
            (combination_case::<29>(), None),
            (combination_case::<30>(), broadcast),
            (combination_case::<31>(), shapes),
            (combination_case::<32>(), shapes),
            (combination_case::<33>(), shapes),
            (combination_case::<34>(), reduction),
            (combination_case::<35>(), incomplete),
            (combination_case::<36>(), reduction),
            (combination_case::<37>(), reduction),
            (combination_case::<38>(), reduction),
            (combination_case::<39>(), operation),
            (combination_case::<40>(), broadcast),
            (combination_case::<41>(), operation),
            (combination_case::<42>(), demand),
            (combination_case::<43>(), None),
            (combination_case::<44>(), data_type),
            (combination_case::<45>(), None),
        ]
    }

    /// Returns a definition of [`aligned_products`].
    fn aligned_definition() -> KernelDefinition<GpuOperation> {
        aligned_products::definition(
            &ArrayType::new_static(DataType::BF16, [VISITS * 16, 96]),
            &ArrayType::new_static(DataType::BF16, [VISITS * 48, 16]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap()
    }

    /// Returns a definition of [`observed`].
    fn observed_definition<const CASE: usize>() -> KernelDefinition<GpuOperation> {
        let tiles = ArrayType::new_static(DataType::BF16, [VISITS * 32, 32]);
        observed::definition::<CASE>(
            &tiles,
            &tiles,
            &ArrayType::new_static(DataType::U32, [VISITS, 32]),
            &ArrayType::scalar(DataType::U32),
            &ArrayType::new_static(DataType::F32, [32, 32]),
        )
        .unwrap()
    }

    /// Returns a definition of [`weighted_sums`].
    fn weighted_definition<T: ArrayElement, const ROWS: usize, const KEYS: usize, const COLUMNS: usize>()
    -> KernelDefinition<GpuOperation> {
        weighted_sums::definition::<T, ROWS, KEYS, COLUMNS>(
            &ArrayType::new_static(DataType::F32, [VISITS, ROWS * KEYS]),
            &ArrayType::new_static(DataType::F32, [VISITS, ROWS]),
            &ArrayType::new_static(T::data_type(), [VISITS, KEYS * COLUMNS]),
            &ArrayType::new_static(DataType::U32, [1, VISITS]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap()
    }

    /// Returns a definition of [`attention`] with 32 keys per iteration.
    fn attention_definition<T: ArrayElement, const ROWS: usize, const CHANNELS: usize, const STAGES: usize>()
    -> KernelDefinition<GpuOperation> {
        let tiles = ArrayType::new_static(T::data_type(), [VISITS * 32, 2 * CHANNELS]);
        attention::definition::<T, ROWS, 32, CHANNELS, STAGES>(
            &ArrayType::new_static(T::data_type(), [ROWS, CHANNELS]),
            &tiles,
            &tiles,
            &ArrayType::scalar(DataType::U32),
            &ArrayType::new_static(DataType::F32, [1, ROWS]),
            &ArrayType::new_static(DataType::F32, [VISITS, ROWS * 32]),
        )
        .unwrap()
    }

    /// Plans `definition` for compute capability 12.0 with the given shared memory per block.
    fn fragment_plan(definition: &KernelDefinition<GpuOperation>, bytes: usize) -> Result<Plan, Error> {
        let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(bytes).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        Plan::new(&definition.verify().unwrap(), &target, &options, &KernelSchedule::default())
    }

    /// Returns the smallest shared memory size that admits `definition`.
    fn minimum_bytes(definition: &KernelDefinition<GpuOperation>) -> usize {
        match fragment_plan(definition, 1024) {
            Err(Error::SharedMemory { required, .. }) => required,
            _ => panic!("expected a kernel that needs more shared memory"),
        }
    }

    /// Lowers `definition` for compute capability 12.0 with the given shared memory per block.
    fn fragment_module<'c, 't>(
        mlir_context: &'c Context<'t>,
        definition: &KernelDefinition<GpuOperation>,
        bytes: usize,
    ) -> Module<'c, 't> {
        let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(bytes).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let kernel = definition.verify().unwrap();
        Compiler.module(mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap()
    }

    /// Slot of the global buffer and byte offset there from which a copy in the loop read an element, or `None` and a
    /// position after the shared address for an array that the kernel loads before the loop.
    type SharedElement = (Option<usize>, usize);

    /// Runs the copies, the barriers and the products of `module` on the host for a loop with `count` iterations.
    ///
    /// The copy thread and two threads of each computation warp take turns. Each of them runs until it has to wait.
    /// There are four runs. Either the copy thread or the others have priority, and a copy completes either at once or
    /// only when no thread can continue. The function panics if the threads wait forever, if two barriers share an
    /// address, if a barrier ends in the middle of a phase or if a product reads a tile before its copy is complete.
    ///
    /// Returns the elements that the products of each computation thread read, in order and for both inputs. They must
    /// be the same in all runs. The source of each tile comes from the emitted copy. Whole tiles must be the rows of
    /// their buffers that the iteration selects.
    fn replay_products(
        definition: &KernelDefinition<GpuOperation>,
        pipeline: &FragmentPipeline,
        module: &Module<'_, '_>,
        count: usize,
    ) -> Vec<Vec<[Vec<SharedElement>; 2]>> {
        /// State of a barrier.
        struct Barrier {
            /// Arrivals in each phase.
            arrivals: usize,

            /// Arrivals that the current phase still needs.
            remaining: usize,

            /// Completed phases.
            phases: usize,
        }

        /// Tile in shared memory.
        struct Tile {
            /// Addresses of the tile.
            addresses: Range<usize>,

            /// Slot of the global buffer and byte offset there.
            source: [usize; 2],

            /// Size of an element in bytes.
            element_bytes: usize,

            /// Barrier of the copy while it is in flight.
            pending: Option<usize>,
        }

        /// Counts one arrival at a barrier.
        fn arrive(barrier: &mut Barrier) {
            barrier.remaining -= 1;
            if barrier.remaining == 0 {
                barrier.remaining = barrier.arrivals;
                barrier.phases += 1;
            }
        }

        /// Completes the oldest copies in flight, which signal one barrier. Returns whether there were any.
        fn complete(flights: &mut VecDeque<usize>, tiles: &mut [Tile], barriers: &mut HashMap<usize, Barrier>) -> bool {
            let Some(barrier) = flights.pop_front() else { return false };
            for tile in tiles.iter_mut().filter(|tile| tile.pending == Some(barrier)) {
                tile.pending = None;
            }
            arrive(barriers.get_mut(&barrier).unwrap());
            true
        }

        // The number of iterations is the upper bound of the loop that issues the copies.
        let launch = named_operations::<1>(module, "gpu.launch")[0];
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let sequence = body.operations().unwrap().map(Result::unwrap).collect::<Vec<OperationRef<'_, '_, '_>>>();
        let first = operations(module)
            .into_iter()
            .find(|operation| is_named(operation, "nvvm.mbarrier.arrive.expect_tx"));
        let limit = first.unwrap().parent_operation().unwrap().unwrap().operand_value(1).unwrap();
        let initial = operations(module).into_iter().find(|operation| is_named(operation, "nvvm.mbarrier.init"));
        let barriers = evaluate(initial.unwrap().operand_value(0).unwrap(), Vec::new());

        let copier = 32 * pipeline.warps();
        let mut threads = (0..copier).step_by(32).flat_map(|leader| [leader, leader + 13]).collect::<Vec<_>>();
        threads.push(copier);
        let slots = (0..64).collect::<Vec<_>>();
        let runs = threads
            .iter()
            .map(|&thread| run_thread(body, &sequence, 0, thread, barriers, &slots, Some((limit, count))));
        let (sites, mut sources): (Vec<_>, Vec<_>) = runs.map(|thread| (thread.sites, thread.sources)).unzip();
        let sources = sources.pop().unwrap();

        // Copies of each iteration in the order of their issue.
        let program = definition.body();
        let entry = program.entry_region_ref();
        let region = program.region_ref(entry.instructions()[pipeline.id.index()].regions()[1]).unwrap();
        let halves = pipeline.split.iter().flat_map(|split| &split.copies);
        let rings = iter::once(&pipeline.copies).chain(halves).collect::<Vec<_>>();

        let runs = [[true, true], [true, false], [false, true], [false, false]].map(|[copies_first, delayed]| {
            let mut state = HashMap::<usize, Barrier>::new();
            let mut tiles = Vec::<Tile>::new();
            let mut flights = VecDeque::new();
            let (mut issued, mut copied) = (0, 0);
            let mut positions = vec![0; threads.len()];
            let mut products = vec![Vec::new(); threads.len() - 1];
            let mut order = (0..threads.len()).collect::<Vec<_>>();
            if copies_first {
                order.reverse();
            }
            loop {
                let mut waiting = true;
                for &thread in &order {
                    while let Some(site) = sites[thread].get(positions[thread]) {
                        match site {
                            Site::Initialize { barrier: [_, barrier], arrivals } => {
                                let value = Barrier { arrivals: *arrivals, remaining: *arrivals, phases: 0 };
                                assert!(state.insert(*barrier, value).is_none(), "two barriers have the same address");
                            }
                            Site::Wait { barrier: [_, barrier], parity, .. } => {
                                if state[barrier].phases % 2 == *parity {
                                    break;
                                }
                            }
                            Site::Arrive { barrier: [_, barrier], .. } => arrive(state.get_mut(barrier).unwrap()),
                            Site::Expect { barrier: [_, barrier], bytes } => {
                                let (iteration, ring) = (issued / rings.len(), issued % rings.len());
                                let mut transferred = 0;
                                for (index, load) in rings[ring].loads().iter().enumerate() {
                                    let Site::Copy { barrier: [_, signal], destination } =
                                        sites[thread][positions[thread] + 1 + index]
                                    else {
                                        panic!("expected a copy of each tile")
                                    };
                                    assert_eq!(signal, *barrier);
                                    let addresses = destination..destination + load.bytes();
                                    tiles.retain(|tile| {
                                        tile.addresses.end <= addresses.start || addresses.end <= tile.addresses.start
                                    });
                                    let source = sources[copied].unwrap();
                                    copied += 1;
                                    if rings.len() == 1 {
                                        // Every buffer has one tile per row. A table selects the values of
                                        // `weighted_sums` in slot 2, and loaded entries evaluate to zero.
                                        let row = if source[0] == 2 { 0 } else { iteration };
                                        assert_eq!(source[1], row * load.bytes(), "the copy reads another tile");
                                    }
                                    let data_type = array_type(region, load.output().atom()).data_type();
                                    tiles.push(Tile {
                                        addresses,
                                        source,
                                        element_bytes: data_type.bit_width() / 8,
                                        pending: Some(*barrier),
                                    });
                                    transferred += load.bytes();
                                }
                                assert_eq!(transferred, *bytes);
                                assert!(
                                    !flights.contains(barrier),
                                    "the previous copies to the slot are still in flight"
                                );
                                issued += 1;
                                flights.push_back(*barrier);
                            }
                            Site::WarpProduct { inputs } => {
                                let read = |&[address, index]: &[usize; 2]| match tiles
                                    .iter()
                                    .find(|tile| tile.addresses.contains(&address))
                                {
                                    Some(tile) => {
                                        assert_eq!((tile.addresses.start, tile.pending), (address, None));
                                        (Some(tile.source[0]), tile.source[1] + index * tile.element_bytes)
                                    }
                                    None => (None, address + index),
                                };
                                let inputs = inputs.each_ref().map(|loads| loads.iter().map(read).collect());
                                products[thread].push(inputs);
                            }
                            Site::Retire { barrier: [_, barrier] } => {
                                let barrier = state.remove(barrier).unwrap();
                                assert_eq!(barrier.remaining, barrier.arrivals);
                            }
                            // All threads have to reach the barrier of the block.
                            Site::Other(name) if name == "gpu.barrier" => {
                                let passed = |thread: usize, end: usize| {
                                    let sites = sites[thread][..end].iter();
                                    sites.filter(|other| *other == site).count()
                                };
                                let own = passed(thread, positions[thread]);
                                let reached = (0..threads.len()).all(|other| {
                                    let next = sites[other].get(positions[other]) == Some(site);
                                    passed(other, positions[other]) + usize::from(next) > own
                                });
                                if !reached {
                                    break;
                                }
                            }
                            _ => {}
                        }
                        positions[thread] += 1;
                        waiting = false;
                        if !delayed {
                            complete(&mut flights, &mut tiles, &mut state);
                        }
                    }
                }
                if waiting && !complete(&mut flights, &mut tiles, &mut state) {
                    break;
                }
            }
            let ends = sites.iter().map(Vec::len).collect::<Vec<_>>();
            assert_eq!(positions, ends, "the threads wait forever");
            products
        });
        assert!(runs.iter().all(|products| *products == runs[0]));
        runs.into_iter().next().unwrap()
    }

    #[test]
    fn test_fragment_layout_elements() {
        let matrix = FragmentLayout::Matrix { columns: 32, split: true };
        assert_eq!(FragmentLayout::Rows.fragments(4), 1);
        assert_eq!(matrix.fragments(1), 4);
        assert_eq!(matrix.fragments(2), 2);
        assert_eq!(FragmentLayout::Matrix { columns: 32, split: false }.fragments(2), 4);

        let element = |fragment, half, pair| Element { fragment, half, pair };
        let rows = FragmentLayout::Rows.elements(2).collect::<Vec<_>>();
        assert_eq!(rows, [element(0, 0, 0), element(0, 1, 0)]);
        let elements = matrix.elements(4).collect::<Vec<_>>();
        assert_eq!(elements, [element(0, 0, 0), element(0, 0, 1), element(0, 1, 0), element(0, 1, 1)]);
        assert_eq!(matrix.elements(2).count(), 8);
    }

    #[test]
    fn test_plan_fragments() {
        // The two halves of the sum have their own warps. A reduced product needs complete rows in each of them.
        let definition = attention_definition::<bf16, 32, 256, 2>();
        let plan = fragment_plan(&definition, 99 * 1024).unwrap();
        let pipeline = plan.entry.fragments().unwrap();
        assert_eq!((pipeline.rows, pipeline.groups, pipeline.warps()), (32, 2, 4));
        assert_eq!(pipeline.copies.stages(), 2);
        assert_eq!(plan.launch, Launch::new(160).unwrap());
        assert!(plan.pairs_products() && plan.has_copy_warp(0));
        let roles = plan.product_roles();
        assert_eq!((roles.threads(), roles.computation(), roles.copies()), (160, 0..128, 128..160));
        assert_eq!(roles.arrivals(ProductBarrier::Release), 4);

        let split = |region: &FragmentRegion| {
            let layouts = region.layouts.iter().flatten();
            layouts.filter(|layout| matches!(layout, FragmentLayout::Matrix { split: true, .. })).count()
        };
        assert!(split(&pipeline.body) > 0 && split(&pipeline.entry) > 0);
        assert!(pipeline.body.layouts.contains(&Some(FragmentLayout::Matrix { columns: 32, split: false })));

        // The keys and values are strided in their parameters, so each needs a tensor map.
        assert_eq!(pipeline.matrices().count(), 2);
        let kernel = definition.verify().unwrap();
        assert_eq!(plan.tensor_maps(&kernel).count(), 2);
        let resources = plan.loop_resources(&kernel);
        let body = definition.body().instruction(pipeline.id).unwrap().regions()[1].index();
        assert_eq!(resources[body].stages, 2);
        assert_eq!(resources[body].shared_bytes, 2 * pipeline.copies.slot_bytes() + 8 * ProductBarrier::count(2));

        // A pinned launch selects the matching number of groups.
        let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(99 * 1024).unwrap();
        for (threads, groups) in [(96, Some(1)), (160, Some(2)), (288, Some(4)), (128, None)] {
            let options = Options::default().with_mma(Mma::Warp).with_launch(Launch::new(threads).unwrap());
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            assert_eq!(plan.ok().and_then(|plan| plan.entry.fragments().map(|pipeline| pipeline.groups)), groups);
        }

        // Tensor memory and a loop without lookahead keep their own lowering.
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
        assert!(plan.is_ok_and(|plan| plan.entry.fragments().is_none() && plan.product_fallback.is_none()));
        let plan = fragment_plan(&attention_definition::<bf16, 16, 64, 1>(), 99 * 1024).unwrap();
        assert!(plan.entry.fragments().is_none() && plan.product_fallback.is_none());
    }

    #[test]
    fn test_plan_fragments_targets() {
        // Other compute capabilities keep the ordinary lowering, even if they have the same instructions.
        let definition = attention_definition::<bf16, 32, 128, 2>();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        for (major, minor, expected) in [(9, 0, false), (10, 0, false), (11, 0, false), (12, 0, true), (12, 1, true)] {
            let target = Target::new(major, minor).unwrap().with_maximum_shared_memory_bytes(99 * 1024).unwrap();
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();
            assert_eq!(plan.entry.fragments().is_some(), expected);
            assert_eq!(plan.product_fallback, None);
        }
    }

    #[test]
    fn test_plan_fragments_shared_memory() {
        // The slots, their alignment and the barriers all count toward the budget.
        for definition in [weighted_definition::<bf16, 32, 32, 256>(), attention_definition::<bf16, 32, 128, 3>()] {
            let plan = fragment_plan(&definition, 99 * 1024).unwrap();
            let pipeline = plan.entry.fragments().unwrap();
            assert_eq!(pipeline.copies.stages(), 3);

            let complete = plan.shared_memory.bytes;
            let ring = plan.shared_memory.offsets[plan.pipeline_barriers.unwrap()];
            assert!((ring + pipeline.barriers()).is_multiple_of(8));
            assert!(ring + pipeline.barriers() + 8 * ProductBarrier::count(3) <= complete);
            let slot = pipeline.copies.slot_bytes();
            let alignment = if pipeline.matrices().next().is_some() { MATRIX_ALIGNMENT } else { 16 };
            assert!(slot.is_multiple_of(alignment) && ring.is_multiple_of(alignment));
            assert_eq!(fragment_plan(&definition, complete).unwrap().shared_memory.bytes, complete);

            // With one byte less, the pipeline does not use fewer stages than the caller requested. The ordinary
            // lowering has larger slots here, so the error describes the smaller requirement.
            let Err(Error::SharedMemory { required, maximum }) = fragment_plan(&definition, complete - 1) else {
                panic!()
            };
            assert_eq!((required, maximum), (complete, complete - 1));
        }
    }

    #[test]
    fn test_split_contraction() {
        // The right-hand side tile is the last load of the loop body.
        let position = |definition: KernelDefinition<GpuOperation>| {
            let program = definition.body();
            let mut instructions = program.entry_region_ref().instructions().iter();
            let region = instructions.find_map(|instruction| instruction.regions().get(1)).unwrap();
            let body = program.region_ref(*region).unwrap();
            let mut instructions = body.instructions().iter();
            let load = instructions.rfind(|load| matches!(load.operation(), KernelOperation::TileLoad(_))).unwrap();
            let product = (0..body.instructions().len()).find(|&index| contraction(body, index).is_some());
            split_contraction(body, load.outputs()[0]).map(|position| Some(position) == product)
        };
        for (definition, _) in split_definitions() {
            assert_eq!(position(definition), Some(true));
        }

        // The contracted elements of a column must not alternate with those of other columns, and nothing else can
        // read the tile.
        assert_eq!(position(contraction_definition::<bf16, 1, 1, 32, 128, 48, 2, 1>()), None);
        assert_eq!(position(cell_definition::<1>()), None);
    }

    #[test]
    fn test_plan_fragments_split_copies() {
        for (definition, slots) in split_definitions() {
            // Whole tiles have priority, no matter how little shared memory remains.
            let plan = fragment_plan(&definition, 99 * 1024).unwrap();
            let complete = plan.shared_memory.bytes;
            let plan = fragment_plan(&definition, complete).unwrap();
            let pipeline = plan.entry.fragments().unwrap();
            assert!(pipeline.split.is_none());
            let (stages, registers) = (pipeline.copies.stages(), pipeline.registers);
            let slot = pipeline.copies.slot_bytes();

            // Otherwise, the ring has room for one half less. The stages of all other tiles stay the same.
            let plan = fragment_plan(&definition, minimum_bytes(&definition)).unwrap();
            let pipeline = plan.entry.fragments().unwrap();
            let [first, second] = &pipeline.split.as_ref().unwrap().copies;
            assert_eq!([first.stages(), second.stages()], [slots, slots]);
            assert_eq!((pipeline.copies.stages(), 2 * stages - 1), (stages, slots));
            assert_eq!(first.total_bytes(), second.total_bytes());
            assert!(pipeline.copies.slot_bytes() + 2 * first.total_bytes() <= slot);
            assert!(pipeline.registers > registers);
            assert!(plan.shared_memory.bytes < complete);

            // The report names the halves, because fewer complete tiles than stages are in flight.
            let description = pipeline.description();
            let expected = format!("{stages} stages with the halves of one tile in {slots} slots");
            assert!(description.contains(&expected), "{description}");
        }

        // Without halves that the product can read one after the other, the kernel needs the whole tiles.
        for definition in [contraction_definition::<bf16, 1, 1, 32, 128, 48, 2, 1>(), cell_definition::<1>()] {
            let complete = fragment_plan(&definition, 99 * 1024).unwrap().shared_memory.bytes;
            let plan = fragment_plan(&definition, complete - 1).ok();
            assert!(plan.is_none_or(|plan| plan.entry.fragments().is_none()));
        }

        // A product that keeps its left-hand side input in registers reads the complete right-hand side tile for it.
        let definition = cell_definition::<2>();
        let plan = fragment_plan(&definition, 99 * 1024).unwrap();
        assert!(plan.entry.fragments().is_some());
        assert_eq!(minimum_bytes(&definition), plan.shared_memory.bytes);

        // The sums are live together with the results of the previous iteration. Here they exceed the 255 registers of
        // a thread, although the halves would fit into the shared memory.
        let definition = contraction_definition::<bf16, 1, 0, 16, 224, 104, 2, 1>();
        let Err(error) = fragment_plan(&definition, 99 * 1024) else { panic!("expected an error") };
        assert_eq!(error.to_string(), "Mosaic GPU requires 114248 shared memory bytes, exceeding the limit 101376");
    }

    #[test]
    fn test_plan_fragments_split_copies_order() {
        // The ordinary lowering needs less memory than whole tiles, so the halves only matter below its requirement.
        let definition = gap_products::definition(
            &ArrayType::new_static(DataType::BF16, [VISITS * 16, 192]),
            &ArrayType::new_static(DataType::BF16, [VISITS, 96 * 24]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap();
        for (limit, bytes, split) in [
            (99 * 1024, 32_872, Some(false)),
            (32_872, 32_872, Some(false)),
            (32_871, 32_272, None),
            (32_272, 32_272, None),
            (32_271, 28_672, Some(true)),
            (28_672, 28_672, Some(true)),
        ] {
            let plan = fragment_plan(&definition, limit).unwrap();
            assert_eq!(plan.shared_memory.bytes, bytes, "{limit}");
            assert_eq!(plan.entry.fragments().map(|pipeline| pipeline.split.is_some()), split, "{limit}");
        }

        // The report explains why the schedules before the halves do not fit.
        let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(28_672).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let report = Compiler.report(&definition.verify().unwrap(), &target, &options, &KernelSchedule::default());
        let Some(KernelSetting::Ignored(fallback)) = report.settings().get("schedule_fallback") else { panic!() };
        let reasons = [
            ("Fragments with whole tiles", 32_872),
            ("one block of 32 threads", 32_272),
            ("one block of 96 threads", 32_272),
        ];
        let reasons = reasons.map(|(schedule, bytes)| {
            format!("{schedule}: Mosaic GPU requires {bytes} shared memory bytes, exceeding the limit 28672")
        });
        assert_eq!(fallback, &reasons.join("; "));

        // If nothing fits, the error has the requirement of the halves, which is the smallest one.
        assert_eq!(minimum_bytes(&definition), 28_672);
        let [_, _, (_, definition), ..] = attention_definitions::<32, 32, 2, 4>();
        let error = fragment_plan(&definition, 86_511).err().map(|error| error.to_string());
        let expected = "Mosaic GPU requires 86512 shared memory bytes, exceeding the limit 86511";
        assert_eq!(error.as_deref(), Some(expected));
    }

    #[test]
    fn test_plan_fragments_resource_fallback() {
        // The ordinary lowering keeps the sum in shared memory and admits this kernel. The pipeline needs more
        // registers than a thread has, so it must not reject the kernel.
        let definition = contraction_definition::<bf16, 1, 0, 16, 16, 512, 2, 1>();
        let kernel = definition.verify().unwrap();
        let plan = fragment_plan(&definition, 99 * 1024).unwrap();
        assert!(plan.entry.fragments().is_none());
        assert_eq!(plan.product_fallback.map(|(_, reason)| reason), Some("the products need too many registers"));

        let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(99 * 1024).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let report = Compiler.report(&kernel, &target, &options, &KernelSchedule::default());
        let Some(KernelSetting::Ignored(fallback)) = report.settings().get("schedule_fallback") else { panic!() };
        let expected = "Fragments: Mosaic GPU cannot lower `while`: the products need about";
        assert!(fallback.contains(expected), "{fallback}");
        let stages = report.settings().iter().find(|(name, _)| name.starts_with("pipeline_stages")).unwrap();
        assert_eq!(stages.1, &KernelSetting::Applied("2".to_owned()));

        // The ordinary lowering does not fit this kernel either, so its error remains.
        let Err(error) = fragment_plan(&weighted_definition::<bf16, 32, 16, 1024>(), 99 * 1024) else { panic!() };
        let expected = "Mosaic GPU requires 238992 shared memory bytes, exceeding the limit 101376";
        assert_eq!(error.to_string(), expected);
    }

    /// Returns options that pin the number of column groups through the launch.
    fn grouped_options(rows: usize, groups: usize) -> Options {
        let threads = 32 * (rows / WARP_ROWS * groups + 1);
        Options::default().with_mma(Mma::Warp).with_launch(Launch::new(threads as u32).unwrap())
    }

    #[test]
    fn test_plan_fragments_combinations() {
        // The device test below compares all of these kernels with the host.
        let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(99 * 1024).unwrap();
        let check = |name: String, rows: usize, definition: &KernelDefinition<GpuOperation>, expected| {
            let kernel = definition.verify().unwrap();
            for groups in [1, 2] {
                let options = grouped_options(rows, groups);
                let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();
                assert_eq!(plan.product_fallback.map(|(_, reason)| reason), expected, "{name}");
                assert_eq!(plan.entry.fragments().map(|p| p.groups), expected.is_none().then_some(groups), "{name}");
                let context = Context::new();
                let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
                assert_eq!(module.verify(), Ok(true), "{name}");
            }
        };
        for (case, (definitions, expected)) in combination_cases().into_iter().enumerate() {
            for (index, (rows, definition)) in definitions.iter().enumerate() {
                check(format!("combination {case}, definition {index}"), *rows, definition, expected);
            }
        }
        for (case, definitions) in state_cases().into_iter().enumerate() {
            for (rows, definition) in &definitions {
                check(format!("state {case}, {rows} rows"), *rows, definition, None);
            }
        }
    }

    #[test]
    fn test_lowering_reduce_fragment_row_single_column() {
        // All threads of a row hold the only element, so the second reduction needs no exchange between them. Each of
        // the two halves of the warp has one exchange per thread and fragment for the first reduction.
        let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(99 * 1024).unwrap();
        let exchanges = |definition: KernelDefinition<GpuOperation>| {
            let kernel = definition.verify().unwrap();
            let context = Context::new();
            let options = grouped_options(16, 1);
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
            let operations = operations(&module);
            operations.iter().filter(|operation| is_named(operation, "llvm.nvvm.shfl.sync.idx.f32")).count()
        };
        let single = exchanges(combination_definition::<6, 0, 16>());
        assert_eq!(single, 2 * 2 * 4);
        assert_eq!(exchanges(combination_definition::<12, 0, 16>()), single);
        assert_eq!(exchanges(combination_definition::<13, 0, 16>()), single);
        assert_eq!(exchanges(combination_definition::<13, 1, 16>()), single);

        // The state has one element per row. The only exchanges belong to the two row sums that every case stores.
        assert_eq!(exchanges(state_definition::<0, 16, 1>()), 2 * single);
    }

    #[test]
    fn test_plan_fragments_rejects_conditions() {
        // Neither lowering can copy the tiles ahead of a condition, so the error has to name it.
        for definition in [branches::definition::<0>, branches::definition::<1>] {
            let tiles = ArrayType::new_static(DataType::BF16, [VISITS, 256]);
            let trace = ArrayType::new_static(DataType::F32, [16, 16]);
            let definition = definition(&tiles, &tiles, &ArrayType::scalar(DataType::U32), &trace).unwrap();
            let Err(Error::Instruction { source, .. }) = fragment_plan(&definition, 99 * 1024) else { panic!() };
            assert_eq!(
                source.to_string(),
                "Mosaic GPU cannot lower `tile_load`: the loop requests multiple pipeline stages but this tile load \
                 cannot run ahead (the copies cannot run ahead of a nested region in the loop body)",
            );
        }
    }

    #[test]
    fn test_plan_fragments_dispatch() {
        // `Options::mma` selects the instruction, so the two pipelines with sums in registers never compete for a loop.
        let definition = common_products::definition(
            &ArrayType::new_static(DataType::BF16, [VISITS * 64, 64]),
            &ArrayType::new_static(DataType::BF16, [VISITS * 64, 128]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        for capability in [(9, 0), (10, 0), (10, 3), (11, 0), (12, 0), (12, 1)] {
            let target = Target::new(capability.0, capability.1).unwrap();
            let target = target.with_maximum_shared_memory_bytes(99 * 1024).unwrap();
            for mma in [None, Some(Mma::Warp), Some(Mma::Wgmma), Some(Mma::Tmem)] {
                let options = mma.map_or(Options::default(), |mma| Options::default().with_mma(mma)).with_tma(true);
                let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).ok();
                let pipeline = plan.as_ref().and_then(|plan| match &plan.entry {
                    EntrySchedule::Registers(_) => Some("registers"),
                    EntrySchedule::Fragments(_) => Some("fragments"),
                    _ => None,
                });
                let expected = match (capability, mma) {
                    ((9, 0), Some(Mma::Wgmma)) => Some("registers"),
                    ((12, _), Some(Mma::Warp)) => Some("fragments"),
                    _ => None,
                };
                assert_eq!(pipeline, expected, "{capability:?}, {mma:?}");
            }
        }
    }

    #[test]
    fn test_plan_fragments_shared_memory_fallback() {
        // The gaps between the tiles make the ring larger than the shared memory of the ordinary lowering.
        let definition = aligned_definition();
        for (bytes, fragments) in [(5_376, false), (6_208, false), (6_216, true), (6_400, true)] {
            let plan = fragment_plan(&definition, bytes).unwrap();
            assert_eq!(plan.entry.fragments().is_some(), fragments, "{bytes}");
            let reason = (!fragments).then_some("the requested stages exceed the shared memory");
            assert_eq!(plan.product_fallback.map(|(_, reason)| reason), reason);
            let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(bytes).unwrap();
            let options = Options::default().with_mma(Mma::Warp);
            let kernel = definition.verify().unwrap();
            let report = Compiler.report(&kernel, &target, &options, &KernelSchedule::default());
            let message =
                format!("Fragments: Mosaic GPU requires 6216 shared memory bytes, exceeding the limit {bytes}");
            let setting = report.settings().get("schedule_fallback");
            let found = matches!(setting, Some(KernelSetting::Ignored(fallback)) if fallback.contains(&message));
            assert_eq!(found, !fragments, "{setting:?}");
        }

        // If neither fits, the error has the smaller requirement.
        let error = fragment_plan(&definition, 5_120).err().map(|error| error.to_string());
        let expected = "Mosaic GPU requires 5136 shared memory bytes, exceeding the limit 5120";
        assert_eq!(error.as_deref(), Some(expected));
    }

    #[test]
    fn test_plan_fragments_registers() {
        let summary = |definition| {
            let plan = fragment_plan(&definition, 99 * 1024).unwrap();
            plan.entry
                .fragments()
                .map(|pipeline| (pipeline.groups, pipeline.registers))
                .ok_or(plan.rejected_schedule)
        };
        assert_eq!(summary(weighted_definition::<bf16, 32, 32, 256>()), Ok((2, 138)));
        assert_eq!(summary(attention_definition::<bf16, 32, 256, 2>()), Ok((2, 174)));
        assert_eq!(summary(weighted_definition::<bf16, 32, 16, 512>()), Ok((2, 198)));
    }

    #[test]
    fn test_plan_fragments_rejects_effects() {
        fn reason<const CASE: usize>() -> Option<&'static str> {
            let plan = fragment_plan(&observed_definition::<CASE>(), 99 * 1024).unwrap();
            assert_eq!(plan.entry.fragments().is_none(), plan.product_fallback.is_some());
            plan.product_fallback.map(|(_, reason)| reason)
        }
        let effect = Some("the loop body has an effect other than loads and stores of tiles");
        let operation = Some("the kernel needs an operation that threads cannot evaluate on demand");
        assert_eq!(reason::<0>(), effect);
        assert_eq!(reason::<1>(), effect);
        assert_eq!(reason::<2>(), operation);
        assert_eq!(reason::<3>(), operation);
        assert_eq!(reason::<4>(), operation);
        assert_eq!(reason::<5>(), operation);
        assert_eq!(reason::<6>(), None);
        assert_eq!(reason::<7>(), Some("only operations on products can use the final state of the loop"));
        assert_eq!(reason::<8>(), Some("a store can overwrite a scalar before its use"));
        assert_eq!(reason::<9>(), Some("two stores have the same destination"));
    }

    #[test]
    fn test_plan_fragments_tree_attention() {
        // The copy warp loads the tiles of later iterations while the others compute. The stages are part of the
        // request, so the sizes change if the compiler uses fewer.
        let bytes = |definitions: [(&'static str, KernelDefinition<GpuOperation>); 5]| {
            definitions.map(|(name, definition)| {
                let plan = fragment_plan(&definition, 99 * 1024).unwrap_or_else(|error| panic!("{name}: {error}"));
                let pipeline = plan.entry.fragments().unwrap_or_else(|| panic!("{name}"));
                assert!(pipeline.copies.stages() >= 2 && plan.has_copy_warp(0));
                plan.shared_memory.bytes
            })
        };
        assert_eq!(bytes(attention_definitions::<32, 16, 3, 4>()), [68_832, 82_632, 67_944, 37_544, 37_480]);
        assert_eq!(bytes(attention_definitions::<16, 32, 2, 4>()), [75_920, 82_408, 84_200, 70_056, 20_840]);
        assert_eq!(bytes(attention_definitions::<16, 16, 3, 4>()), [60_576, 66_056, 50_408, 35_240, 18_792]);

        // Larger tiles leave too little memory for two whole stages of the third kernel, which needs 102,760 bytes. Its
        // values arrive in halves.
        let definitions = attention_definitions::<32, 32, 2, 4>();
        let split = definitions.each_ref().map(|(_, definition)| {
            fragment_plan(definition, 99 * 1024).unwrap().entry.fragments().unwrap().split.is_some()
        });
        assert_eq!(split, [false, false, true, false, false]);
        assert_eq!(bytes(definitions), [84_176, 98_920, 86_512, 74_408, 41_576]);
    }

    #[test]
    fn test_plan_fragments_rejects_incompatible_products() {
        fn reason<const CASE: usize>() -> Option<&'static str> {
            let tiles = ArrayType::new_static(DataType::BF16, [6 * 32, 32]);
            let definition = rearranged::definition::<CASE>(&tiles, &tiles, &ArrayType::scalar(DataType::U32)).unwrap();
            let plan = fragment_plan(&definition, 99 * 1024).unwrap();
            assert_eq!(plan.entry.fragments().is_none(), plan.product_fallback.is_some());
            plan.product_fallback.map(|(_, reason)| reason)
        }

        assert_eq!(reason::<0>(), None);
        assert_eq!(reason::<1>(), Some("the operation cannot read a product from registers"));
        assert_eq!(reason::<2>(), Some("the right-hand side input of a product depends on another product"));
        assert_eq!(reason::<3>(), Some("the operation cannot read a product from registers"));
        assert_eq!(reason::<4>(), Some("the reduction is not a sum, a product or an extremum of complete rows"));
        assert_eq!(reason::<5>(), Some("the result does not have complete rows"));
    }

    #[test]
    fn test_plan_fragments_rejects_incompatible_loops() {
        // The loop can still run ahead with the ordinary lowering, which keeps the reason for the report.
        let plan = fragment_plan(&weighted_definition::<bf16, 272, 16, 8>(), 99 * 1024).unwrap();
        assert!(plan.entry.fragments().is_none());
        assert_eq!(
            plan.product_fallback.map(|(_, reason)| reason),
            Some("the rows of a product must divide evenly among up to 16 warps"),
        );

        // The last of the six visits is outside the matrices, so neither lowering can run ahead and the error names
        // the requirement of the pipeline as well.
        let tiles = ArrayType::new_static(DataType::BF16, [5 * 32, 32]);
        let definition = rearranged::definition::<0>(&tiles, &tiles, &ArrayType::scalar(DataType::U32)).unwrap();
        let Err(Error::Instruction { source, .. }) = fragment_plan(&definition, 99 * 1024) else { panic!() };
        assert_eq!(
            source.to_string(),
            "Mosaic GPU cannot lower `tile_load`: the loop requests multiple pipeline stages but this tile load cannot \
             run ahead (every tile must be complete, aligned and known before its iteration)",
        );
    }

    #[test]
    fn test_plan_report_schedule_fragments() {
        let definition = weighted_definition::<bf16, 32, 32, 256>();
        let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(99 * 1024).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let report = Compiler.report(&definition.verify().unwrap(), &target, &options, &KernelSchedule::default());
        let plan = fragment_plan(&definition, 99 * 1024).unwrap();
        for (name, value) in [
            ("loop_schedule", "fragments".to_owned()),
            ("product_pipeline", "mma.sync".to_owned()),
            (
                "product_order",
                "warps 0..4 with 16 rows each, column groups 2, copy warp 4, 3 stages, 138 registers per thread \
                 estimated"
                    .to_owned(),
            ),
            (
                "thread_roles",
                "products, array operations and stores by warps 0..4, tile copies by one thread of warp 4".to_owned(),
            ),
            ("product_resources", format!("{} shared bytes per block, 0 tensor maps", plan.shared_memory.bytes)),
        ] {
            assert_eq!(report.settings().get(name), Some(&KernelSetting::Applied(value)));
        }
    }

    #[test]
    fn test_lowering_fragment_pipeline() {
        for (data_type, intrinsic) in [
            (DataType::BF16, "llvm.nvvm.mma.m16n8k16.row.col.bf16"),
            (DataType::F16, "llvm.nvvm.mma.m16n8k16.row.col.f32.f32"),
        ] {
            let definition = match data_type {
                DataType::BF16 => attention_definition::<bf16, 32, 256, 2>(),
                _ => attention_definition::<f16, 32, 256, 2>(),
            };
            let kernel = definition.verify().unwrap();
            let target = Target::new(12, 0).unwrap().with_maximum_shared_memory_bytes(99 * 1024).unwrap();
            let options = Options::default().with_mma(Mma::Warp);
            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
            assert_eq!(module.verify(), Ok(true));

            let operations = operations(&module);
            let count = |name: &str| operations.iter().filter(|operation| is_named(operation, name)).count();

            // One loop over the contraction computes the four fragments of the scores. The sixteen fragments of each
            // half of the sum take two steps each.
            assert_eq!(count(intrinsic), 4 + 2 * 16);

            // Each row passes through four threads for each of the four fragments of both halves.
            assert_eq!(count("llvm.nvvm.shfl.sync.idx.f32"), 2 * 4 * 4);
            assert_eq!(count("gpu.shuffle"), 2 * 2);

            // Two slots have an input and a release barrier. The copy warp issues both tiles and the computation warps
            // release them once.
            assert_eq!(count("nvvm.mbarrier.init"), 4);
            assert_eq!(count("nvvm.mbarrier.inval"), 4);
            assert_eq!(count("nvvm.bar.warp.sync"), 1);
            assert_eq!(count("llvm.nvvm.mbarrier.arrive.shared"), 1);

            // The copies and the products have separate loops over the iterations, so they overlap. They only meet at
            // the barriers of the slots.
            let first_loop = |name: &str| {
                let mut operation = *operations.iter().find(|operation| is_named(operation, name)).unwrap();
                let mut outermost = None;
                while let Ok(Some(parent)) = operation.parent_operation() {
                    if parent.name().as_str() == Ok("scf.for") {
                        outermost = Some(parent);
                    }
                    operation = parent;
                }
                operations.iter().position(|operation| Some(*operation) == outermost).unwrap()
            };
            assert!(first_loop("nvvm.cp.async.bulk.tensor.shared.cluster.global") != first_loop(intrinsic));

            // The computation waits for a slot before the first product and releases it after the last one.
            let position = |name: &str| operations.iter().position(|operation| is_named(operation, name)).unwrap();
            let last = operations.iter().rposition(|operation| is_named(operation, intrinsic)).unwrap();
            assert!(position(intrinsic) < last && last < position("nvvm.bar.warp.sync"));
            assert!(position("nvvm.bar.warp.sync") < position("llvm.nvvm.mbarrier.arrive.shared"));
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_fragment_pipeline_split_copies() {
        let definition = cell_definition::<0>();
        let context = Context::new();
        let module = fragment_module(&context, &definition, minimum_bytes(&definition));
        assert_eq!(module.verify(), Ok(true));

        let operations = operations(&module);
        let positions = |name: &str| {
            let operations = operations.iter().enumerate();
            operations
                .filter(|(_, operation)| is_named(operation, name))
                .map(|(index, _)| index)
                .collect::<Vec<_>>()
        };

        // The two slots of an iteration and the three slots for halves have an input and a release barrier each.
        assert_eq!(positions("nvvm.mbarrier.init").len(), 2 * (2 + 3));
        assert_eq!(positions("nvvm.mbarrier.inval").len(), 2 * (2 + 3));

        // Every half has its own copy, its own loop over the contraction with all fragments of the warp, and its own
        // release. The second loop starts after the release of the first half.
        let copies = positions("nvvm.cp.async.bulk.shared.cluster.global");
        let products = positions("llvm.nvvm.mma.m16n8k16.row.col.bf16");
        let releases = positions("llvm.nvvm.mbarrier.arrive.shared");
        let meetings = positions("nvvm.bar.warp.sync");
        assert_eq!([copies.len(), releases.len(), meetings.len()], [2, 3, 3]);
        let fragments = products.len() / 2;
        assert!(products[fragments - 1] < meetings[0] && meetings[0] < releases[0]);
        assert!(releases[0] < products[fragments] && products[2 * fragments - 1] < meetings[1]);
        assert!(meetings[1] < releases[1] && releases[1] < meetings[2] && meetings[2] < releases[2]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_fragment_pipeline_split_copies_products() {
        for (definition, _) in split_definitions() {
            let limits = [99 * 1024, minimum_bytes(&definition)];
            let plans = limits.map(|bytes| fragment_plan(&definition, bytes).unwrap());
            let pipelines = plans.each_ref().map(|plan| plan.entry.fragments().unwrap());
            assert_eq!(pipelines.map(|pipeline| pipeline.split.is_some()), [false, true]);
            let context = Context::new();
            let [whole, split] = limits.map(|bytes| fragment_module(&context, &definition, bytes));

            // Both modules must multiply the same elements in the same order, no matter when threads and copies run.
            for count in [0, 1, 2, 3, 6] {
                let expected = replay_products(&definition, pipelines[0], &whole, count);
                assert_eq!(expected.iter().all(|products| products.is_empty()), count == 0);
                assert!(replay_products(&definition, pipelines[1], &split, count) == expected, "{count} iterations");
            }

            // The first loop over the contraction starts at zero and the second one continues with its sums.
            let mut loops = Vec::new();
            for operation in operations(&split) {
                let name = operation.string_attribute("intrin");
                if name.is_ok_and(|name| name.string().as_str().unwrap().starts_with("llvm.nvvm.mma.m16n8k16")) {
                    loops.push(operation.parent_operation().unwrap().unwrap());
                }
            }
            loops.dedup();
            let [first, second] = loops[..] else { panic!("expected a loop for each half") };
            for index in 0..first.result_count() {
                let initial = producer(first.operand_value(3 + index).unwrap());
                assert_eq!(integer_constant(initial.operand_value(0).unwrap()), 0);
                assert_eq!(second.operand_value(3 + index).unwrap(), first.result(index).unwrap().as_ref());
            }
        }
    }

    /// Returns a compiler binding for the first GPU of `session` with the given shared memory per block.
    #[cfg(feature = "xla")]
    fn fragment_binding(session: &Session, options: Options, bytes: usize) -> KernelCompilerBinding {
        KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            gpu_target(session).with_maximum_shared_memory_bytes(bytes).unwrap(),
            options,
            KernelSchedule::default(),
            MosaicGpuCustomCallAdapter,
            1024,
        )
        .unwrap()
    }

    /// Runs [`contractions`] with matrices of the given element type and compares them with the host.
    #[cfg(feature = "xla")]
    fn check_contractions<T: ArrayElement>(session: &Session) {
        let array = |data_type: DataType, [rows, columns]: [usize; 2], period: usize| {
            let values = (0..rows * columns).map(|index| ((index * 5 + index / 29) % period) as f32 - 3.0).collect();
            Array::matrix(rows, columns, values).unwrap().convert_element_type(data_type).unwrap()
        };
        for (definition, rows, keys, columns) in [
            (contraction_definition::<T, 1, 0, 32, 16, 64, 2, 1>(), 32, 16, 64),
            (contraction_definition::<T, 0, 0, 32, 16, 64, 2, 1>(), 32, 16, 64),
            (contraction_definition::<T, 1, 1, 32, 16, 64, 3, 1>(), 32, 16, 64),
            (contraction_definition::<T, 0, 1, 32, 16, 64, 5, 1>(), 32, 16, 64),
            (contraction_definition::<T, 0, 1, 32, 16, 256, 2, 0>(), 32, 16, 256),
            (contraction_definition::<T, 0, 0, 16, 48, 8, 2, 0>(), 16, 48, 8),
            (contraction_definition::<T, 0, 1, 16, 48, 8, 2, 0>(), 16, 48, 8),
            (contraction_definition::<T, 1, 0, 16, 48, 8, 2, 0>(), 16, 48, 8),
            (contraction_definition::<T, 1, 1, 16, 48, 8, 2, 0>(), 16, 48, 8),
        ] {
            assert!(fragment_plan(&definition, 99 * 1024).unwrap().entry.fragments().is_some());
            for count in [0u32, 1, 6] {
                let inputs = [
                    array(T::data_type(), [VISITS, rows * keys], 7),
                    array(T::data_type(), [VISITS, keys * columns], 9),
                    Array::scalar(count).unwrap(),
                    array(DataType::F32, [rows, columns], 11),
                    Array::vector(vec![0.0f32; rows]).unwrap(),
                ];
                let binding = fragment_binding(session, Options::default().with_mma(Mma::Warp), 99 * 1024);
                check_gpu_kernel(session, &definition, binding, &inputs, 0.0);
            }
        }
    }

    /// Runs the test kernels with matrices of the given element type and compares them with the host.
    #[cfg(feature = "xla")]
    fn check_fragment_pipelines<T: ArrayElement>(session: &Session) {
        // Small integers keep the products exact, so the result does not depend on the rounding inside an instruction.
        let array = |data_type: DataType, [rows, columns]: [usize; 2], period: usize| {
            let value = |index| ((index + index / 23 + index / 13) % period) as f32 - 3.0;
            let values = Array::matrix(rows, columns, (0..rows * columns).map(value).collect()).unwrap();
            values.convert_element_type(data_type).unwrap()
        };

        let data_type = T::data_type();
        for (rows, columns, definition) in [
            (32, 256, weighted_definition::<T, 32, 32, 256>()),
            (64, 64, weighted_definition::<T, 64, 32, 64>()),
            (16, 24, weighted_definition::<T, 16, 32, 24>()),
            (128, 64, weighted_definition::<T, 128, 32, 64>()),
        ] {
            for count in [0u32, 1, 3, 6] {
                let binding = fragment_binding(session, Options::default().with_mma(Mma::Warp), 99 * 1024);
                let inputs = [
                    array(DataType::F32, [VISITS, rows * 32], 9),
                    array(DataType::F32, [VISITS, rows], 5),
                    array(data_type, [VISITS, 32 * columns], 7),
                    Array::matrix(1, VISITS, vec![4u32, 0, 17, 5, 5, 2]).unwrap(),
                    Array::scalar(count).unwrap(),
                ];
                check_gpu_kernel(session, &definition, binding, &inputs, 0.0);
            }
        }

        for (rows, channels, definition, ordinary) in [
            (32, 128, attention_definition::<T, 32, 128, 2>(), None),
            (32, 64, attention_definition::<T, 32, 64, 2>(), Some(attention_definition::<T, 32, 64, 1>())),
            (16, 64, attention_definition::<T, 16, 64, 2>(), Some(attention_definition::<T, 16, 64, 1>())),
        ] {
            for count in [0u32, 1, 5] {
                let inputs = [
                    array(data_type, [rows, channels], 3),
                    array(data_type, [VISITS * 32, 2 * channels], 4),
                    array(data_type, [VISITS * 32, 2 * channels], 5),
                    Array::scalar(count).unwrap(),
                    array(DataType::F32, [1, rows], 11),
                    array(DataType::F32, [VISITS, rows * 32], 9),
                ];

                // The host adds long rows pairwise. Without the pipeline, the device adds them in the same order.
                let binding = || fragment_binding(session, Options::default().with_mma(Mma::Warp), 99 * 1024);
                check_gpu_kernel(session, &definition, binding(), &inputs, 0.01);
                if let Some(ordinary) = &ordinary {
                    let expected = run_gpu_kernel_outputs(session, ordinary, binding(), &inputs);
                    assert!(expected == run_gpu_kernel_outputs(session, &definition, binding(), &inputs));
                }
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 12.0 or 12.1 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_fragment_pipeline_gpu() {
        let session = gpu_session();
        check_fragment_pipelines::<bf16>(&session);
        check_fragment_pipelines::<f16>(&session);
        check_contractions::<bf16>(&session);
        check_contractions::<f16>(&session);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 12.0 or 12.1 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_fragment_pipeline_split_copies_gpu() {
        let session = gpu_session();
        for (definition, _) in split_definitions() {
            let [complete, smaller] = [99 * 1024, minimum_bytes(&definition)];
            assert!(fragment_plan(&definition, complete).unwrap().entry.fragments().unwrap().split.is_none());
            assert!(fragment_plan(&definition, smaller).unwrap().entry.fragments().unwrap().split.is_some());

            // The products of small integers are exact, so the host must have the same results. Sums of the other
            // numbers depend on the order of the additions, which must not change with the copies.
            for (scale, offset) in [(1.0, 3.0), (0.37, 1.1)] {
                for count in [0u32, 1, 2, 5, 6] {
                    let inputs = definition.operation().input_types().into_iter().map(|r#type| {
                        let ArrayIrType::Array(r#type) = r#type else { panic!("expected an array") };
                        let shape = r#type.static_dimensions().unwrap();
                        if r#type.data_type() == DataType::U32 {
                            // The tables select tiles, one of them past the end. A scalar limits the iterations.
                            let elements = if shape.is_empty() { vec![count] } else { vec![4, 0, 17, 5, 5, 2] };
                            return Array::from_elements(r#type, &elements).unwrap();
                        }
                        let value = |index| ((index * 5 + index / 29) % 7) as f32 * scale - offset;
                        let values = Array::vector((0..shape.iter().product()).map(value).collect()).unwrap();
                        values.reshape(shape).unwrap().convert_element_type(r#type.data_type()).unwrap()
                    });
                    let inputs = inputs.collect::<Vec<_>>();
                    let binding = |bytes| fragment_binding(&session, Options::default().with_mma(Mma::Warp), bytes);
                    if scale == 1.0 {
                        check_gpu_kernel(&session, &definition, binding(smaller), &inputs, 0.0);
                    }
                    let whole = run_gpu_kernel_outputs(&session, &definition, binding(complete), &inputs);
                    let halves = run_gpu_kernel_outputs(&session, &definition, binding(smaller), &inputs);
                    assert!(whole == halves);
                }
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 12.0 or 12.1 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_fragment_combinations_gpu() {
        let session = gpu_session();
        let array = |data_type: DataType, [rows, columns]: [usize; 2], period: usize| {
            let values = (0..rows * columns).map(|index| ((index * 5 + index / 29) % period) as f32 - 3.0).collect();
            Array::matrix(rows, columns, values).unwrap().convert_element_type(data_type).unwrap()
        };
        let check = |name: String,
                     options,
                     definition: &KernelDefinition<GpuOperation>,
                     inputs: &[Array],
                     tolerance| {
            let expected = definition.interpret(inputs.to_vec(), 1024).unwrap();
            let outputs =
                run_gpu_kernel_outputs(&session, definition, fragment_binding(&session, options, 99 * 1024), inputs);
            assert_eq!(outputs.len(), expected.len());
            for (index, (output, expected)) in outputs.iter().zip(&expected).enumerate() {
                let output = Array::from_logical_bytes(expected.r#type().into_owned(), output).unwrap();
                let elements = |array: &Array| {
                    array.convert_element_type(DataType::F32).unwrap().elements::<f32>().unwrap().to_vec()
                };
                for (position, (actual, expected)) in elements(&output).iter().zip(elements(expected)).enumerate() {
                    let equal = *actual == expected || (actual - expected).abs() <= tolerance;
                    assert!(equal, "{name}, output {index}, element {position}: {actual} instead of {expected}");
                }
            }
        };
        for (case, (definitions, _)) in combination_cases().into_iter().enumerate() {
            // Only this case has functions that the device and the host approximate differently.
            let tolerance = if case == 28 { 1e-3 } else { 0.0 };
            for (index, (rows, definition)) in definitions.iter().enumerate() {
                for (groups, count) in [(1, 0u32), (1, 1), (1, 5), (2, 1), (2, 5)] {
                    let inputs = [
                        array(DataType::BF16, [VISITS, rows * 16], 7),
                        array(DataType::BF16, [VISITS, 256], 9),
                        array(DataType::F32, [*rows, 16], 11),
                        Array::scalar(2.0f32).unwrap(),
                        Array::scalar(count).unwrap(),
                        array(DataType::F32, [VISITS, rows * 16], 5),
                    ];
                    let name = format!("combination {case}, definition {index}, {groups} groups, {count} visits");
                    check(name, grouped_options(*rows, groups), definition, &inputs, tolerance);
                }
            }
        }
        for (case, definitions) in state_cases().into_iter().enumerate() {
            for (rows, definition) in &definitions {
                for (groups, count) in [(1, 0u32), (1, 1), (1, 5), (2, 1), (2, 5)] {
                    let inputs = [
                        array(DataType::BF16, [VISITS, rows * 16], 7),
                        array(DataType::BF16, [VISITS, 256], 9),
                        array(DataType::F32, [*rows, 16], 11),
                        Array::scalar(count).unwrap(),
                        array(DataType::BF16, [VISITS, rows * 16], 5),
                        array(DataType::I32, [VISITS, *rows], 5),
                        array(DataType::F32, [*rows, 16], 13),
                        Array::vector((0..*rows).map(|index| index as f32).collect()).unwrap(),
                    ];
                    let name = format!("state {case}, {rows} rows, {groups} groups, {count} visits");
                    check(name, grouped_options(*rows, groups), definition, &inputs, 0.0);
                }
            }
        }

        // The smaller budget selects the ordinary lowering.
        let inputs = [
            array(DataType::BF16, [VISITS * 16, 96], 7),
            array(DataType::BF16, [VISITS * 48, 16], 9),
            Array::scalar(5u32).unwrap(),
        ];
        for bytes in [5_888, 99 * 1024] {
            let binding = fragment_binding(&session, Options::default().with_mma(Mma::Warp), bytes);
            check_gpu_kernel(&session, &aligned_definition(), binding, &inputs, 0.0);
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 12.0 or 12.1 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_fragment_effects_gpu() {
        // A block that waits for a missing thread never returns, so end the process instead of waiting for the device.
        let (finished, waiting) = channel();
        let watchdog = spawn(move || {
            if waiting.recv_timeout(Duration::from_secs(240)) == Err(RecvTimeoutError::Timeout) {
                eprintln!("the kernels with other effects did not finish within 240 seconds");
                abort();
            }
        });

        let session = gpu_session();
        let matrix = |rows: usize, period: usize| {
            let values = (0..rows * 32).map(|index| ((index + index / 23) % period) as f32 - 3.0).collect();
            Array::matrix(rows, 32, values).unwrap()
        };
        let tiles = |period| matrix(VISITS * 32, period).convert_element_type(DataType::BF16).unwrap();
        let marks = (0..VISITS * 32).map(|index| (index * 7 % 31 + 2) as u32).collect();
        let marks = Array::matrix(VISITS, 32, marks).unwrap();
        for definition in [
            observed_definition::<0>(),
            observed_definition::<1>(),
            observed_definition::<2>(),
            observed_definition::<3>(),
            observed_definition::<4>(),
            observed_definition::<5>(),
            observed_definition::<6>(),
            observed_definition::<7>(),
            observed_definition::<8>(),
            observed_definition::<9>(),
        ] {
            for count in [0u32, 1, 5] {
                let inputs = [tiles(7), tiles(9), marks.clone(), Array::scalar(count).unwrap(), matrix(32, 5)];
                let binding = fragment_binding(&session, Options::default().with_mma(Mma::Warp), 99 * 1024);
                check_gpu_kernel(&session, &definition, binding, &inputs, 0.0);
            }
        }
        finished.send(()).unwrap();
        watchdog.join().unwrap();
    }
}
