//! Product pipeline for targets without tensor memory, whose sums stay in the accumulator registers of WGMMA products.
//!
//! The schedule replaces a whole kernel with a single loop that projects, updates a running sum or does both. One or
//! two computation warpgroups own 64 rows each, and one more warp copies the tiles of later iterations.
//!
//! ```text
//! global memory ──▶ copy warp ──▶ ring of S slots in shared memory
//!                                      │
//!                        ┌─────────────┴──────────────┐
//!                        ▼                            ▼
//! invariant cells ─▶ projection ─▶ row operations ─▶ update ─▶ sum in registers ─▶ stores after the loop
//!                                      │              ▲
//!                                      └─▶ left cells ┘
//! ```
//!
//! # Ownership
//!
//! The hardware decides which thread holds which elements of a WGMMA result. In each group of 16 rows, thread `t` of a
//! warp owns rows `t / 4` and `t / 4 + 8`. In both rows, it owns columns `2 * (t % 4)` and `2 * (t % 4) + 1` of every
//! group of eight. The projection, the left-hand side input of the update and the sum all use these *fragments*, so no
//! element moves between threads on its way from one product to the next. Four threads share each row. They exchange
//! the partial results of a row reduction through register shuffles and hold equal copies of all row scalars.
//!
//! Only the left-hand side inputs need shared memory, because WGMMA reads both inputs there. They use unswizzled cells
//! of eight rows and eight columns. The right-hand side inputs stay in the layout that the copy warp delivers. A
//! descriptor without a swizzle reads cells of eight elements by eight channels, and one with a swizzle reads the
//! groups of a tensor map copy, so neither needs repacking.
//!
//! # Order of Operations
//!
//! The sum is rescaled and then accumulates the update, as in the kernel. The elements that a product contracts enter
//! the carried sum directly, which changes the order of the additions in the same way as an accumulating `tcgen05`
//! product. Selecting [`Mma::Wgmma`](crate::kernels::gpu::Mma::Wgmma) permits that order.
//!
//! # Synchronization
//!
//! Slot `n % S` has one barrier that completes with the copies of iteration `n` and another one that completes when
//! every computation warp has finished with the slot. Each warp waits for its own asynchronous products before it reads
//! their registers or releases the slot. The threads of a warpgroup join once after writing the left-hand side input of
//! the update and once more before they overwrite it. [`RegisterProtocol`] records these steps during emission and
//! checks them before the compiler emits the end of the loop. The record cannot show a missing operation in the emitted
//! module, so the unit tests read the order of the operations from the module itself.
//!
//! # Registers
//!
//! `ptxas` allows at most 255 registers per thread in a block of 160 threads and 168 in a block of 288 threads. A
//! thread holds `N / 2` registers of each result with `N` columns. Wide products of 128 rows can therefore spill, and
//! `ptxas` then reports warning C7512 if it serializes the products. [`RegisterPipeline::estimate`] predicts the
//! registers of a thread, and the compiler report compares them with the limit. The prediction can be too low or too
//! high, so only the output of `ptxas` shows whether a kernel spills.
//! [`Compiler::report_assembly`](crate::kernels::gpu::Compiler::report_assembly) adds that output to the report.
//!
//! Unlike the `mma.sync` pipeline, which can divide the columns among more warps or leave the loop to the ordinary
//! lowering, this one still applies if the estimate exceeds the limit. The kernel determines the rows of its tiles, the
//! ordinary lowering often needs more shared memory than a block has, and some kernels whose estimate is above the
//! limit do not spill.

use std::collections::HashSet;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, AtomId, DataType, EffectClass,
    InstructionId, Operation as CoreOperation, RegionId, RegionRef, Typed, ValueId,
};
use ryft_kernels::{GridExecution, KernelExtension, KernelOperation, VerifiedKernel};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::{arith, llvm, memref, nvvm};
use ryft_mlir::{
    Attribute, Block, DetachedBlock, Operation as MlirOperation, OperationResultRef, Region, Type, Value, ValueRef,
};

use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::memory::{TmaLoad, descriptor_capacity};
use crate::kernels::gpu::lowering::mma::{self, peak_registers, register_limit};
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::pipeline::{
    MATRIX_ALIGNMENT, MatrixCopy, Pipeline, PipelineStore, capture_starts, plan_product_loop,
};
use crate::kernels::gpu::lowering::placement::slot;
use crate::kernels::gpu::lowering::products::{ProductBounds, owns_stored_parameters, validate_setup};
use crate::kernels::gpu::lowering::rows::Rows;
use crate::kernels::gpu::lowering::tiles::{MatrixInput, TileLayout, plan_tiles};
use crate::kernels::gpu::lowering::validation::{array_type, atom_use_counts, read_only};
use crate::kernels::gpu::lowering::{
    EntrySchedule, KernelValue, LoopLoad, Lowered, Lowering, MatrixPlan, Plan, Reference, SharedMemory, append,
};
use crate::kernels::gpu::operations::GpuExtension;
use crate::kernels::gpu::scheduling::roles::{AccumulatorStorage, ProductRoles};
use crate::kernels::gpu::synchronization::ProductBarrier;
use crate::kernels::gpu::{Error, LoopResources, Options};

/// Number of elements of a 16-bit input that one native instruction contracts.
const ISSUE_ELEMENTS: usize = 16;

/// Number of output rows of one native instruction, which one warpgroup computes.
const GROUP_ROWS: usize = 64;

/// Registers for addresses, loop counters and temporary values that the estimate does not count one by one.
///
/// With this number, the estimate was between about 14 registers below and 40 registers above the smallest limit at
/// which `ptxas` 13.0 compiled a module for `sm_90a` without spills. This covers modules with tiles of 64 or 128 rows,
/// for which the limit was searched in steps of eight. One more module, whose estimate is 242, spills even with 255
/// registers. No single number suits all kernels. One that covers the low estimates would put other modules above the
/// limit that do not spill, so [`REGISTER_MARGIN`] covers them instead.
const WORKING_REGISTERS: usize = 16;

/// Distance below the register limit within which the compiler report warns that `ptxas` can spill.
///
/// The estimate was up to about 14 registers too low in the measurements that [`WORKING_REGISTERS`] describes, which
/// this margin rounds up to a multiple of the allocation unit of eight registers. For example, a module with the
/// estimate 162 spilled at the limit 168. The margin is not a guarantee. A kernel further below the limit can also
/// spill.
const REGISTER_MARGIN: usize = 16;

/// The schedule of a whole kernel with one loop whose sums stay in registers. The [module documentation](self)
/// describes it, [`Plan::plan_register_pipeline`] creates it and [`Lowering::register_pipeline`] emits it.
pub(super) struct RegisterPipeline {
    /// One flag per entry instruction. Only marked instructions run before the loop to supply captures and bounds.
    setup: Vec<bool>,

    /// Entry instruction that owns the condition and body regions.
    id: InstructionId,

    /// Product whose result the row operations read in the same iteration.
    projection: Option<Projection>,

    /// Product that accumulates in the carried sum.
    update: Option<Update>,

    /// Row operations between the two products, and the values of the tiles that the loop stores.
    rows: Rows,

    /// Copies that fill the ring, the loop bounds and the stored tiles.
    copies: Pipeline,

    /// One tensor map for each strided matrix parameter.
    matrices: Vec<MatrixCopy>,

    /// Loop positions of the state that holds one scalar per row and changes across iterations.
    carries: Vec<usize>,

    /// Initial row scalars in the order of `carries`.
    initial: Vec<Initializer>,

    /// Loop positions and values of the unchanged arrays with one scalar per row.
    row_inputs: Vec<(usize, Initializer)>,

    /// Stores that consume the final sum, the final row scalars and the final value of the induction variable.
    epilogue: Epilogue,

    /// Estimated number of 32-bit registers per thread.
    registers: usize,
}

/// One WGMMA product whose right-hand side input lies in a slot of the copy ring.
struct RegisterProduct {
    /// Instruction of the source kernel.
    id: InstructionId,

    /// Layout of the right-hand side input and its byte offset in the slot.
    right: MatrixInput,

    /// Element type of both inputs.
    data_type: DataType,

    /// Number of contracted elements.
    contraction: usize,

    /// Number of output columns.
    columns: usize,
}

/// The product of an input that the loop never changes and a tile of the iteration.
struct Projection {
    /// Native product.
    product: RegisterProduct,

    /// Left-hand side input, which the computation threads pack once before the loop.
    input: Initializer,
}

/// The product of the row results and a tile of the iteration, which the loop adds to its sum.
struct Update {
    /// Native product.
    product: RegisterProduct,

    /// Contents of the sum before the first iteration.
    initial: Initializer,
}

impl RegisterPipeline {
    /// Plans the loop without committing any storage.
    ///
    /// Returns `None` if the kernel does not have exactly one loop, if that loop has no portable matrix product or if
    /// it does not request lookahead. For any other kernel that does not qualify, returns the responsible instruction
    /// and the first unmet requirement. These are mostly the requirements of
    /// [`ProductPipeline`](crate::kernels::gpu::lowering::products::ProductPipeline) for a single loop, with the
    /// following differences:
    ///
    ///   - **Products:** The loop has at most one projection and at most one update. Both are WGMMA products with the
    ///     same 64 or 128 rows, and their contraction is a multiple of 16 elements.
    ///   - **Rows:** The four threads that share a row can divide every row operation, as [`Rows::supports_fragments`]
    ///     describes.
    ///   - **Sum:** Its initial value is uniform or comes from a complete parameter window with aligned rows.
    ///   - **Effects:** The loop body only reads parameters and stores tiles.
    fn new<Extension: GpuExtension>(
        plan: &Plan,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
    ) -> Result<Option<Self>, (InstructionId, &'static str)> {
        let program = kernel.definition().body();
        let entry = program.entry_region_ref();
        let mut loops = entry.instructions().iter().enumerate().filter_map(|(index, instruction)| {
            let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
                return None;
            };
            Some((InstructionId::new(entry.id(), index), instruction, operation))
        });

        let (Some((id, instruction, operation)), None) = (loops.next(), loops.next()) else { return Ok(None) };
        let stages = operation.pipeline_stages().map_or(plan.default_stages, |stages| stages.get());
        let body = entry.with_id(instruction.regions()[1]).unwrap();

        let products = body
            .instructions()
            .iter()
            .enumerate()
            .filter_map(|(index, instruction)| match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(operation))) => {
                    Some((InstructionId::new(body.id(), index), instruction, operation))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        if products.is_empty() || stages < 2 {
            return Ok(None);
        }

        let call = kernel.definition().operation();
        if !entry.output_ids().is_empty()
            || call.grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
        {
            return Err((id, "requires a parallel grid and an entry region without outputs"));
        }

        if let Some(index) = entry
            .instructions()
            .iter()
            .position(|instruction| instruction.operation().effects().classes().contains(EffectClass::OrderedAssertion))
        {
            return Err((InstructionId::new(entry.id(), index), "cannot reorder an ordered assertion"));
        }

        // Find the projection and the update. A projection reads an input that every iteration forwards. The sum of an
        // update is private to the loop, so the product can accumulate in place.
        let uses = atom_use_counts(body);
        let position = |atom| body.input_ids().iter().position(|&input| input == atom);
        let forwarded = |atom| position(atom).filter(|&position| body.output_ids()[position] == atom);
        let producer = |atom: AtomId| {
            let id = program.producer(ValueId::new(body.id(), atom)).ok()??;
            let instruction = &body.instructions()[id.index()];
            match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                    Some((operation, instruction.inputs()))
                }
                _ => None,
            }
        };

        let mut projection = None;
        let mut update = None;
        let mut height = None;
        for &(product, instruction, operation) in &products {
            let types = instruction.inputs().iter().map(|&input| array_type(body, input)).collect::<Vec<_>>();
            let result = instruction.outputs()[0];
            let output = array_type(body, result);
            if mma::requirements(operation, &types, &output).is_err() {
                return Err((product, "requires products that one WGMMA instruction per 64 rows can compute"));
            }

            let [rows, contraction] = [0, 1].map(|axis| types[0].dimension(axis).value().unwrap());
            if !matches!(rows, 64 | 128)
                || height.replace(rows).is_some_and(|height| height != rows)
                || !contraction.is_multiple_of(ISSUE_ELEMENTS)
            {
                return Err((
                    product,
                    "requires 64 or 128 rows in every product and a contraction that is a multiple of 16 elements",
                ));
            }

            if let Some(input) = forwarded(instruction.inputs()[0])
                && projection.is_none()
            {
                projection = Some((product, input, contraction));
                continue;
            }

            // Both orders of the addition and of the multiplication give the same results.
            let sum = body.output_ids().iter().enumerate().find_map(|(position, &output)| {
                let Some((ArrayOperation::Add(_), &[first, second])) = producer(output) else { return None };
                let previous = if first == result { second } else { first };
                if uses[output.index()] != 1 || uses[result.index()] != 1 || ![first, second].contains(&result) {
                    return None;
                }

                let carry = body.input_ids()[position];
                if uses[carry.index()] != 1 {
                    return None;
                }

                if previous == carry {
                    return Some((position, None));
                }

                let Some((ArrayOperation::Mul(_), &[first, second])) = producer(previous) else { return None };
                let factor = if first == carry { second } else { first };
                let exclusive = uses[previous.index()] == 1 && [first, second].contains(&carry);
                let column = array_type(body, factor).static_dimensions().is_some_and(|shape| shape == [rows, 1]);
                (exclusive && column).then_some((position, Some(factor)))
            });

            if let Some((position, factor)) = sum
                && update.is_none()
            {
                update = Some((product, position, factor, instruction.inputs()[0], contraction));
                continue;
            }

            return Err((product, "requires one projection of an invariant input, one exclusive sum or both"));
        }

        let height = height.unwrap();
        let leader = products[0].0;
        let entry_uses = atom_use_counts(entry);
        if owns_stored_parameters(kernel, id, &entry_uses) != Some(true) {
            return Err((leader, "a read-write parameter can change a staged input"));
        }

        // Find the layout of each right-hand side input with the recognizer of the tensor memory pipeline. The scratch
        // plan keeps the ordinary placement intact in case this schedule does not apply.
        let ids = products.iter().map(|&(id, ..)| id).collect::<Vec<_>>();
        let mut matrix = MatrixPlan::default();
        plan_tiles(body, &uses, &mut matrix, &mut vec![0; body.atoms().len()], &ids);
        let tiles = ids.iter().map(|&id| matrix.product_tile(id)).collect::<Option<Vec<_>>>();
        let tiles = tiles.ok_or((leader, "requires right-hand side inputs that come directly from loaded tiles"))?;
        let swizzled = tiles.iter().filter(|tile| tile.swizzled()).map(|tile| tile.source()).collect::<Vec<_>>();
        if !swizzled.is_empty() && !Plan::can_use_matrix_maps(options) {
            return Err((leader, "strided matrix inputs require `tma`"));
        }

        let starts = capture_starts(entry, None);
        let copies = plan_product_loop(kernel, id, stages, &starts, &swizzled, false)
            .filter(|copies| copies.range().len() <= i32::MAX as usize - 2)
            .ok_or((leader, "requires a bounded loop with aligned bulk copies or complete matrix windows"))?;

        // Emission only evaluates values that the products, the carries and the planned tile stores need. Decline any
        // other operation that could have an effect, because the emitted loop would silently omit it.
        if let Some(index) = body.instructions().iter().position(|instruction| {
            !matches!(instruction.operation(), KernelOperation::TileStore(_))
                && (!read_only(instruction.operation()) || !instruction.regions().is_empty())
        }) {
            return Err((InstructionId::new(body.id(), index), "requires a loop body that only writes tiles"));
        }

        let mut matrices = Vec::<MatrixCopy>::new();
        for matrix in copies.loads().iter().filter_map(|load| load.matrix()) {
            match matrices.iter().find(|copy| copy.input() == matrix.input()) {
                Some(existing) if *existing != matrix => {
                    return Err((leader, "requires one tile shape for each matrix parameter"));
                }
                Some(_) => {}
                None => matrices.push(matrix),
            }
        }

        let product = |id: InstructionId, contraction| {
            let tile = tiles[ids.iter().position(|&product| product == id).unwrap()];
            let right = body.instructions()[id.index()].inputs()[1];
            let array = array_type(body, right);
            let offset = copies.load_offset(tile.source()).filter(|_| tile.contraction() == contraction);
            let offset = offset.ok_or((id, "requires right-hand side inputs in a slot of the copy ring"))?;
            Ok(RegisterProduct {
                id,
                right: MatrixInput::new(tile, offset),
                data_type: array.data_type(),
                contraction,
                columns: array.dimension(1).value().unwrap(),
            })
        };

        // All mutable positions except the induction variable and the sum must hold one scalar per row.
        let unsupported = (leader, "requires exclusive carries and independent rows");
        let mut setup = vec![true; entry.instructions().len()];
        let mut initialize = |position: usize| {
            let value = Initializer::for_rows(kernel, instruction.inputs()[position], height)?;
            for index in value.instructions() {
                setup[index] = false;
            }
            Some(value)
        };
        let input = projection.map(|(_, input, _)| input);
        let sum = update.map(|(_, sum, ..)| sum);
        let mut carries = Vec::new();
        let mut row_inputs = Vec::new();
        for (position, (&input_id, &output_id)) in body.input_ids().iter().zip(body.output_ids()).enumerate() {
            if Some(position) == sum || Some(position) == input || position == copies.counter() {
                continue;
            }

            let value = body.atoms()[input_id.index()].r#type();
            let array = match value.as_array_type() {
                Ok(array) if array.rank() != 0 => array,
                _ if input_id == output_id => continue,
                _ => return Err(unsupported),
            };

            if !matches!(array.static_dimensions().as_deref(), Some([rows] | [rows, 1]) if *rows == height) {
                return Err(unsupported);
            }

            if input_id == output_id {
                row_inputs.push((position, initialize(position).ok_or(unsupported)?));
            } else {
                carries.push(position);
            }
        }

        // The loop must be the only reader of the initial values that it replaces.
        if sum.iter().chain(&carries).any(|&position| entry_uses[instruction.inputs()[position].index()] != 1) {
            return Err(unsupported);
        }

        let staged = copies
            .loads()
            .iter()
            .filter(|load| load.matrix().is_none())
            .map(|load| load.output().atom())
            .chain(copies.tables().map(|(_, entry)| entry))
            .chain(row_inputs.iter().map(|(position, _)| body.input_ids()[*position]))
            .collect::<Vec<_>>();
        let stored = copies.stores().iter().map(PipelineStore::value).collect::<Vec<_>>();
        let projected = projection.map(|(id, ..)| array_type(body, body.instructions()[id.index()].outputs()[0]));
        let width = match (&projected, update) {
            (Some(output), _) => output.dimension(1).value().unwrap(),
            (None, Some((.., contraction))) => contraction,
            (None, None) => unreachable!("every product is a projection or an update"),
        };
        let results = projection.iter().map(|(id, ..)| body.instructions()[id.index()].outputs()[0]).collect();
        let left = update.map(|(_, _, _, left, _)| left);
        let factor = update.and_then(|(_, _, factor, ..)| factor);
        let rows = Rows::new(body, width, results, left, factor, &carries, &staged, &stored)
            .filter(|rows| rows.height() == height && rows.supports_fragments(body))
            .ok_or((leader, "requires row operations that four threads can share"))?;

        // Bound the scalar work of the unrolled rows, including the widest possible rescale and the final stores.
        let projection = projection
            .map(|(id, position, contraction)| {
                let input = initialize(position)
                    .filter(|input| input.has_aligned_cells(kernel))
                    .ok_or((id, "requires an invariant input from a complete parameter window with aligned rows"))?;
                Ok(Projection { product: product(id, contraction)?, input })
            })
            .transpose()?;
        let update = update
            .map(|(id, position, _, _, contraction)| {
                let initial = initialize(position)
                    .filter(|initial| initial.has_fragments(kernel))
                    .ok_or((id, "requires a uniform initial sum or one from a complete window with aligned rows"))?;
                Ok(Update { product: product(id, contraction)?, initial })
            })
            .transpose()?;
        let columns = update.as_ref().map_or(0, |update| update.product.columns);
        if rows.work() + 2 * columns > options.maximum_instructions() {
            return Err((leader, "unrolling the row operations exceeds the work limit"));
        }

        let initial = carries
            .iter()
            .map(|&position| initialize(position))
            .collect::<Option<Vec<_>>>()
            .ok_or(unsupported)?;
        let state = carries.iter().copied().chain([copies.counter()]).map(|position| instruction.outputs()[position]);
        let epilogue = Epilogue::new(kernel, sum.map(|sum| instruction.outputs()[sum]), &state.collect::<Vec<_>>())
            .filter(|epilogue| epilogue.has_fragments(kernel))
            .ok_or((id, "requires final stores of the sum and the row state to complete windows"))?;
        for index in epilogue.instructions().chain([id.index()]) {
            setup[index] = false;
        }

        validate_setup(entry, &setup, &[id], |_, position| {
            Some(position) == sum
                || Some(position) == input
                || carries.contains(&position)
                || row_inputs.iter().any(|&(index, _)| position == index)
        })?;

        let mut pipeline = Self {
            setup,
            id,
            projection,
            update,
            rows,
            copies,
            matrices,
            carries,
            initial,
            row_inputs,
            epilogue,
            registers: 0,
        };
        pipeline.registers = pipeline.estimate(body);

        Ok(Some(pipeline))
    }

    /// Returns whether the entry instruction at `index` runs before the loop.
    pub(super) fn setup(&self, index: usize) -> bool {
        self.setup[index]
    }

    /// Returns the tensor maps of all strided matrix inputs.
    pub(super) fn matrices(&self) -> &[MatrixCopy] {
        &self.matrices
    }

    /// Returns the number of slots in the copy ring.
    pub(super) fn stages(&self) -> usize {
        self.copies.stages()
    }

    /// Returns the row operations for queries about their arithmetic.
    pub(super) fn rows(&self) -> &Rows {
        &self.rows
    }

    /// Returns the stores after the loop for queries about their arithmetic.
    pub(super) fn epilogue(&self) -> &Epilogue {
        &self.epilogue
    }

    /// Returns the body of the loop with its stages and shared memory for the compiler report.
    pub(super) fn resources(&self) -> (RegionId, LoopResources) {
        let inputs = self.inputs().iter().flatten().map(|(_, array)| array_bytes(array)).sum::<usize>();
        let usage = LoopResources {
            stages: self.stages(),
            matrix_groups: 0,
            shared_bytes: inputs + self.ring_bytes() + 16 * self.stages(),
            columns: 0,
        };
        (self.products().next().unwrap().id.region(), usage)
    }

    /// Describes the participants and their work for the compiler report.
    pub(super) fn participants(&self) -> String {
        format!("{} computation threads, copy warp at thread {0}", self.threads())
    }

    /// Describes the products of one iteration for the compiler report.
    pub(super) fn description(&self) -> String {
        let steps = [
            self.projection.as_ref().map(|_| "project into registers"),
            self.rows.rescales().then_some("rescale the sum"),
            self.update.as_ref().map(|_| "accumulate in registers"),
        ];
        steps.into_iter().flatten().collect::<Vec<_>>().join(", then ")
    }

    /// Describes the estimated registers of a thread for the compiler report.
    pub(super) fn register_usage(&self) -> String {
        describe_registers(self.registers, self.threads() + 32)
    }

    /// Estimates the largest number of 32-bit registers that a computation thread needs at once.
    ///
    /// The sum, both rows of each carried scalar and both rows of each unchanged row scalar are live in every
    /// iteration. Emission finishes one row before it starts the other one, so [`peak_registers`] adds the row
    /// operations of a single row. Meanwhile, the projection of the other row waits in its accumulator registers. The
    /// update adds to the registers of the sum and needs no others for its result. The estimate does not model
    /// addresses and temporary values, for which it adds [`WORKING_REGISTERS`].
    fn estimate<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> usize {
        let words = |atom: AtomId| array_type(body, atom).data_type().bit_width().div_ceil(32);
        let sum = self.update.as_ref().map_or(0, |update| update.product.columns / 2);
        let waiting = self.projection.as_ref().map_or(0, |projection| projection.product.columns / 4);
        let scalars = self.carries.iter().chain(self.row_inputs.iter().map(|(position, _)| position));
        let scalars = scalars.map(|&position| 2 * words(body.input_ids()[position])).sum::<usize>();

        let widths = self.rows.fragment_widths();
        let peak = peak_registers(body, |_, output| {
            let held = widths[output.index()] != 0 && body.atoms()[output.index()].r#type().as_array_type().is_ok();
            held.then(|| [widths[output.index()] * words(output), 0])
        });

        sum + waiting + scalars + peak + WORKING_REGISTERS
    }

    /// Returns both products in execution order.
    fn products(&self) -> impl Iterator<Item = &RegisterProduct> {
        let projection = self.projection.as_ref().map(|projection| &projection.product);
        projection.into_iter().chain(self.update.as_ref().map(|update| &update.product))
    }

    /// Returns the number of computation warpgroups.
    fn groups(&self) -> usize {
        self.rows.height() / GROUP_ROWS
    }

    /// Returns the number of computation threads, which precede the copy warp.
    fn threads(&self) -> usize {
        128 * self.groups()
    }

    /// Returns the number of bytes of the copy ring, which its barriers follow.
    fn ring_bytes(&self) -> usize {
        self.copies.stages() * self.copies.slot_bytes()
    }

    /// Returns the shared buffers of the left-hand side inputs of the projection and the update.
    fn inputs(&self) -> [Option<(ValueId, ArrayType)>; 2] {
        let array = |index, product: &RegisterProduct| {
            (slot(index), ArrayType::new_static(product.data_type, [self.rows.height() * product.contraction]))
        };
        [
            self.projection.as_ref().map(|projection| array(1, &projection.product)),
            self.update.as_ref().map(|update| array(2, &update.product)),
        ]
    }
}

/// Compares the estimated registers of a thread with the limit of a block that has `threads` threads. The text warns
/// that `ptxas` can spill unless the estimate is more than [`REGISTER_MARGIN`] below the limit.
fn describe_registers(registers: usize, threads: usize) -> String {
    let limit = register_limit(threads);
    let (relation, consequence) = if registers > limit {
        ("exceeding", ", so `ptxas` can spill")
    } else if registers + REGISTER_MARGIN >= limit {
        ("close to", ", so `ptxas` can spill")
    } else {
        ("within", "")
    };
    format!(
        "{registers} per thread estimated, {relation} the limit {limit} of a block with {threads} threads{consequence}"
    )
}

/// Returns the number of bytes of a static array without padding.
fn array_bytes(array: &ArrayType) -> usize {
    array.element_count().unwrap().unwrap() * array.data_type().bit_width() / 8
}

impl Plan {
    /// Returns the schedule that keeps its sums in registers if it owns the entry region.
    pub(super) fn registers(&self) -> Option<&RegisterPipeline> {
        match &self.entry {
            EntrySchedule::Registers(products) => Some(products),
            _ => None,
        }
    }

    /// Replaces the ordinary schedule with a [`RegisterPipeline`] if the kernel qualifies and its buffers fit in
    /// `maximum` bytes of shared memory. Otherwise, keeps the plan and records the unmet requirement in
    /// [`Plan::product_fallback`].
    ///
    /// On success, this function also adds a second computation warpgroup for 128 rows and the copy warp to the launch.
    ///
    /// ```text
    /// ┌──────────────┬──────────────────┬────────────────┬─────────────┬──────────────────────┐
    /// │ setup values │ `slot(1)`        │ `slot(2)`      │ copy ring   │ S input barriers and │
    /// │              │ projection cells │ update cells   │ S slots     │ S release barriers   │
    /// └──────────────┴──────────────────┴────────────────┴─────────────┴──────────────────────┘
    /// ```
    pub(super) fn plan_register_pipeline<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        maximum: usize,
        options: &Options,
    ) -> Result<(), Error> {
        let products = match RegisterPipeline::new(self, kernel, options) {
            Ok(Some(products)) => products,
            Ok(None) => return Ok(()),
            Err(failure) => {
                self.product_fallback = Some(failure);
                return Ok(());
            }
        };

        let leader = products.products().next().unwrap().id;
        if self.tma_copies.len() + products.matrices.len() > descriptor_capacity(self.buffer_types.len()) {
            self.product_fallback = Some((leader, "the matrix descriptors exceed the kernel parameter limit"));
            return Ok(());
        }

        let entry = kernel.definition().body().entry_region_ref();
        let mut storage = Vec::new();
        for (index, instruction) in entry.instructions().iter().enumerate() {
            for &atom in instruction.outputs().iter().filter(|_| products.setup(index)) {
                let id = ValueId::new(entry.id(), atom);
                if let Ok(index) = self.storage.binary_search_by_key(&id, |(id, _)| *id) {
                    storage.push(self.storage[index].clone());
                }
            }
        }

        let mut buffers = storage.iter().map(|(_, array)| (array.clone(), 16)).collect::<Vec<_>>();
        for (id, array) in products.inputs().into_iter().flatten() {
            buffers.push((array.clone(), 256));
            storage.push((id, array));
        }

        let alignment = if products.matrices.is_empty() { 16 } else { MATRIX_ALIGNMENT };
        let bytes = products.ring_bytes() + 16 * products.stages();
        buffers.push((ArrayType::new_static(DataType::U8, [bytes]), alignment));
        let shared_memory = match SharedMemory::with_pins(buffers, maximum, &[], &[]) {
            Ok(layout) => layout,
            Err(Error::SharedMemory { .. }) => {
                self.product_fallback = Some((leader, "the complete copy ring exceeds the shared memory budget"));
                return Ok(());
            }
            Err(error) => return Err(error),
        };

        self.launch.threads_per_block = products.threads() as u32 + 32;
        self.pipeline_barriers = Some(storage.len());
        self.storage = storage;
        self.shared_memory = shared_memory;
        self.instruction_scratch.clear();
        self.pipelines.clear();

        for (table, _) in products.copies.tables() {
            self.pipeline_loads.insert(table, LoopLoad::Index);
        }

        for load in products.copies.loads() {
            let kind = if load.matrix().is_some() { LoopLoad::Matrix } else { LoopLoad::Prefetched };
            self.pipeline_loads.insert(load.instruction(), kind);
        }

        self.entry = EntrySchedule::Registers(Box::new(products));
        self.product_fallback = None;

        Ok(())
    }
}

/// One step of a computation warpgroup in an iteration of a [`RegisterPipeline`], in the order of emission.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RegisterEvent {
    /// Waits until the copies of the iteration have arrived.
    WaitForInput,

    /// Reads a staged tile with ordinary loads.
    ReadInput,

    /// Issues the instructions of a product, which read the slot. An update also reads the left-hand side cells.
    Issue {
        /// Whether the product is the update instead of the projection.
        update: bool,
    },

    /// Commits all issued instructions to one asynchronous group.
    Commit,

    /// Waits until all committed groups of the warp are complete.
    Wait,

    /// Reads or replaces the accumulator registers of a product.
    AccessSum {
        /// Whether the registers belong to the update instead of the projection.
        update: bool,
    },

    /// Writes the left-hand side cells of the update.
    WriteLeft,

    /// Makes preceding shared writes visible to asynchronous readers.
    Fence,

    /// Joins the threads of the warpgroup.
    Join,

    /// Joins the threads of the warp.
    JoinWarp,

    /// Signals that the warp no longer reads the slot.
    Release,
}

/// Contents of the shared cells for the left-hand side input of the update.
#[derive(Copy, Clone, PartialEq, Eq)]
enum LeftState {
    /// No thread reads the cells, and all threads of the warpgroup know that.
    Free,

    /// Some threads have written the cells.
    Written,

    /// Every thread has ordered its writes before later asynchronous reads.
    Fenced,

    /// All threads of the warpgroup have written and fenced the cells.
    Ready,
}

/// Synchronization steps that emission records for one iteration, and the ring that connects them to the copy warp.
struct RegisterProtocol {
    /// Threads that compute and copy.
    roles: ProductRoles,

    /// Number of slots.
    stages: usize,

    /// Number of iterations between the use of a slot whose release the copy warp awaits and the iteration that it
    /// copies next. The emitted wait and its validation both read this value.
    reuse: usize,

    /// Steps of each computation warpgroup in one iteration.
    events: Vec<RegisterEvent>,
}

impl RegisterProtocol {
    /// Returns the arrival count of each barrier in physical order. The copies of a slot complete its input barrier by
    /// their byte count, and every computation warp releases the slot once.
    fn arrivals(&self) -> impl Iterator<Item = usize> {
        let barriers = [ProductBarrier::Input, ProductBarrier::Release];
        barriers
            .into_iter()
            .flat_map(|barrier| std::iter::repeat_n(self.roles.arrivals(barrier), self.stages))
    }

    /// Checks the participants for products of `rows` rows, the recorded iteration on its own, and the ring for all
    /// iteration counts that can reuse each slot twice.
    fn validate(&self, rows: usize) -> Result<(), Error> {
        self.validate_participants(rows, self.arrivals())?;
        self.validate_iterations()?;
        (0..=2 * self.stages + 1).try_for_each(|count| self.validate_ring(count))
    }

    /// Checks that complete warpgroups compute `rows` rows next to one copy warp and that each barrier waits for
    /// exactly the warps that arrive at it. Derives the expected threads from the rows and not from the roles.
    fn validate_participants(&self, rows: usize, arrivals: impl Iterator<Item = usize>) -> Result<(), Error> {
        let threads = rows / GROUP_ROWS * 128;
        let owners = std::iter::repeat_n(1, self.stages).chain(std::iter::repeat_n(threads / 32, self.stages));
        if threads == 0
            || !rows.is_multiple_of(GROUP_ROWS)
            || self.roles != ProductRoles::separate(AccumulatorStorage::Registers, threads as u32)
            || !arrivals.eq(owners)
        {
            return Err(Error::Invalid {
                message: "register product pipeline requires complete warpgroups, a copy warp and their arrivals"
                    .into(),
            });
        }
        Ok(())
    }

    /// Replays two consecutive iterations of one warpgroup. The second one starts in the state that the first one
    /// leaves.
    fn validate_iterations(&self) -> Result<(), Error> {
        let mut input = false;
        let mut left = LeftState::Free;

        // Whether the threads of the warp have joined after their last read of the slot.
        let mut joined = false;

        // Products without a commit and committed products without a wait, indexed by whether they are an update.
        let mut issued = [false; 2];
        let mut committed = [false; 2];
        for &event in self.events.iter().chain(&self.events) {
            let reading = issued[1] || committed[1];
            let valid = match event {
                RegisterEvent::WaitForInput => !std::mem::replace(&mut input, true),
                RegisterEvent::ReadInput => {
                    joined = false;
                    input
                }
                RegisterEvent::Issue { update } => {
                    joined = false;
                    issued[usize::from(update)] = true;
                    input && (!update || left == LeftState::Ready)
                }
                RegisterEvent::Commit => {
                    let valid = issued.contains(&true);
                    for (committed, issued) in committed.iter_mut().zip(&mut issued) {
                        *committed |= std::mem::take(issued);
                    }
                    valid
                }
                RegisterEvent::Wait => {
                    committed = [false; 2];
                    true
                }
                RegisterEvent::AccessSum { update } => !issued[usize::from(update)] && !committed[usize::from(update)],
                RegisterEvent::WriteLeft => {
                    let valid = left == LeftState::Free;
                    left = LeftState::Written;
                    valid
                }
                RegisterEvent::Fence => {
                    if left == LeftState::Written {
                        left = LeftState::Fenced;
                    }
                    true
                }
                RegisterEvent::JoinWarp => {
                    joined = true;
                    true
                }
                RegisterEvent::Join => {
                    joined = true;
                    left = match left {
                        LeftState::Fenced => LeftState::Ready,
                        LeftState::Ready if !reading => LeftState::Free,
                        left => left,
                    };
                    left != LeftState::Written
                }
                RegisterEvent::Release => {
                    std::mem::take(&mut input) && joined && issued == [false; 2] && committed == [false; 2]
                }
            };

            if !valid {
                return Err(Error::Invalid { message: format!("register product pipeline cannot run {event:?} here") });
            }
        }

        if input {
            return Err(Error::Invalid { message: "register product pipeline never releases its input slot".into() });
        }

        Ok(())
    }

    /// Explores every interleaving of the copy warp and two independent computation agents over `count` iterations.
    ///
    /// Both agents stand for a part of the warps, which all behave alike. Before the copy warp overwrites a slot for
    /// iteration `n`, it waits for the release of iteration `n - reuse`. A wait only sees the parity of the number of
    /// completed phases, exactly as on the device.
    fn validate_ring(&self, count: usize) -> Result<(), Error> {
        let reuse = self.reuse;
        let invalid = |message: &str| Err(Error::Invalid { message: format!("register product ring {message}") });
        let phases = |iterations: usize, slot: usize| (iterations + self.stages - 1 - slot) / self.stages;
        let passes = |completed: usize, iteration: usize| completed % 2 != iteration / self.stages % 2;

        // The state holds the number of completed copies, the number of iterations that each agent has released and
        // whether it is currently reading the next one.
        let mut visited = HashSet::new();
        let mut pending = vec![(0usize, [(0usize, false); 2])];
        while let Some(state) = pending.pop() {
            if !visited.insert(state) {
                continue;
            }

            let (copied, agents) = state;
            let mut next = Vec::new();
            if copied < count {
                let released =
                    agents.iter().map(|&(released, _)| phases(released, copied % self.stages)).min().unwrap();
                if copied < reuse || passes(released, copied - reuse) {
                    // The slot still holds iteration `copied - stages`, which both agents must have finished.
                    if agents.iter().any(|&(released, _)| copied >= self.stages && released <= copied - self.stages) {
                        return invalid("overwrites a slot that a warp still reads");
                    }
                    next.push((copied + 1, agents));
                }
            }

            for (index, &(released, reading)) in agents.iter().enumerate() {
                let mut agents = agents;
                if reading {
                    agents[index] = (released + 1, false);
                } else if released < count && passes(phases(copied, released % self.stages), released) {
                    if copied <= released || copied > released + self.stages {
                        return invalid("reads a slot that holds another iteration");
                    }
                    agents[index] = (released, true);
                } else {
                    continue;
                }
                next.push((copied, agents));
            }

            if next.is_empty() && state != (count, [(count, false); 2]) {
                return invalid("stops before the last iteration");
            }

            pending.extend(next);
        }

        Ok(())
    }
}

/// Emission state of a [`RegisterPipeline`] that all its parts share.
struct RegisterRun<'o, 'c, 't> {
    /// Schedule being emitted.
    pipeline: &'o RegisterPipeline,

    /// Scalars that the loop captures and its bounds.
    bounds: ProductBounds<'c, 't>,

    /// 32-bit shared memory address of the first copy slot.
    shared: KernelValue<'c, 't>,

    /// 32-bit shared memory address of the first barrier.
    barriers: KernelValue<'c, 't>,

    /// The two rows of which the calling thread owns a fragment.
    rows: [KernelValue<'c, 't>; 2],

    /// First column of its fragments, which is twice its position among the four threads that share the rows.
    column: KernelValue<'c, 't>,

    /// Warpgroup of the calling thread.
    group: KernelValue<'c, 't>,

    /// Recorded synchronization of one iteration.
    protocol: RegisterProtocol,
}

/// Checks that the emitted body of the computation loop ends with the release of the slot by the first thread of each
/// warp. Any later operation could still read the slot, and any other thread would complete the barrier too early.
/// Unlike [`RegisterProtocol::validate`], this reads the emitted operations instead of the recorded steps.
///
/// # Parameters
///
///   - `block`: Emitted body of the loop, without its terminator.
///   - `thread`: Position of the calling thread in its block.
fn validate_release<'b, 'c: 'b, 't: 'c>(
    block: &impl Block<'b, 'c, 't>,
    thread: ValueRef<'_, 'c, 't>,
) -> Result<(), Error> {
    let is_released = || {
        let guard = block.operations().ok()?.last()?.ok().filter(|guard| guard.name().as_str() == Ok("scf.if"))?;
        let guarded = guard.region(0).ok()?.blocks().ok()?.next()?.ok()?.operations().ok()?;
        let guarded = guarded.collect::<Result<Vec<_>, _>>().ok()?;
        let [release, _] = guarded.as_slice() else { return None };
        let intrinsic = release.string_attribute("intrin").ok()?;
        let condition = guard.operand_value(0).ok()?.cast::<OperationResultRef>()?.operation().ok()?;
        let predicate = condition.integer_attribute("predicate").ok()?.signless_value();
        let member = condition.operand_value(0).ok()?.cast::<OperationResultRef>()?.operation().ok()?;
        let constant = |value: ValueRef<'_, 'c, 't>| {
            let constant = value.cast::<OperationResultRef>()?.operation().ok()?;
            Some(constant.integer_attribute("value").ok()?.signless_value())
        };
        Some(
            intrinsic.string().as_str() == Ok("llvm.nvvm.mbarrier.arrive.shared")
                && predicate == IntegerComparisonPredicate::Equal as i64
                && constant(condition.operand_value(1).ok()?)? == 0
                && member.name().as_str() == Ok("arith.remui")
                && member.operand_value(0).ok()? == thread
                && constant(member.operand_value(1).ok()?)? == 32,
        )
    };

    if is_released() != Some(true) {
        return Err(Error::Invalid {
            message: "register product pipeline must end with one release by the first thread of each warp".into(),
        });
    }

    Ok(())
}

/// Returns the elements of an accumulator that belong to the first or second of the two rows of a thread.
fn row_fragment<T: Copy>(registers: &[T], row: usize) -> Vec<T> {
    registers.as_chunks::<2>().0.iter().skip(row).step_by(2).flatten().copied().collect()
}

/// Joins the fragments of both rows in the register order of an accumulator.
fn join_fragments<T: Copy>(rows: &[Vec<T>; 2]) -> Vec<T> {
    let pairs = rows[0].as_chunks::<2>().0.iter().zip(rows[1].as_chunks::<2>().0);
    pairs.flat_map(|(first, second)| [first[0], first[1], second[0], second[1]]).collect()
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits the loop of `pipeline` and the final stores. Every thread of the block runs the emitted code, which then
    /// branches by role.
    ///
    ///   1. The computation threads pack the invariant input, and the copy issuer initializes the barriers. A block
    ///      barrier publishes both.
    ///   2. The copy issuer and the computation threads run separate loops over the same iterations. The computation
    ///      threads then store the final results.
    ///   3. Another block barrier waits for both roles before the copy issuer invalidates the barriers.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `pipeline`: Schedule to emit.
    ///   - `entry`: Entry region of the kernel.
    ///   - `values`: Entry values indexed by atom. Values that the pipeline supplies itself are `None`.
    ///
    /// # Errors
    ///
    /// Returns an error if the recorded protocol is invalid.
    pub(super) fn register_pipeline<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &RegisterPipeline,
        entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let location = self.location;
        let instruction = &entry.instructions()[pipeline.id.index()];
        let body = entry.with_id(instruction.regions()[1])?;
        let stages = pipeline.stages();
        let word = self.mlir_context.signless_integer_type(32);
        let ring = self.pipeline_barriers.unwrap();
        let shared = append(block, memref::extract_aligned_pointer_as_index(ring, location)?)?;
        let shared = append(block, arith::index_castui(shared, word, location)?)?;
        let barriers = self.add_offset(block, shared, pipeline.ring_bytes())?;
        let bounds = self.product_bounds(block, instruction.inputs(), &pipeline.copies, values)?;
        let [four, eight, sixteen, width] = [4, 8, 16, 32].map(|value| self.index(block, value));
        let [four, eight, sixteen, width] = [four?, eight?, sixteen?, width?];
        let warp = append(block, arith::divui(self.thread, width, location)?)?;
        let member = append(block, arith::remui(self.thread, width, location)?)?;
        let first = append(block, arith::divui(member, four, location)?)?;
        let first = self.row_major_index(block, warp, sixteen, first)?;
        let second = append(block, arith::addi(first, eight, location)?)?;
        let position = append(block, arith::remui(member, four, location)?)?;
        let column = append(block, arith::addi(position, position, location)?)?;
        let group = append(block, arith::divui(warp, four, location)?)?;
        let roles = self.synchronization[0].roles().clone();
        let protocol = RegisterProtocol { roles, stages, reuse: stages, events: Vec::new() };
        let arrivals = protocol.arrivals().enumerate().collect::<Vec<_>>();
        let mut run =
            RegisterRun { pipeline, bounds, shared, barriers, rows: [first, second], column, group, protocol };

        if let Some(projection) = &pipeline.projection {
            let cells = self.register_input(block, 1)?;
            let (rows, threads) = (pipeline.rows.height(), pipeline.threads());
            self.compute_product_rows(block, threads, |this, block| {
                this.pack_cells(block, &projection.input, rows, threads, cells, values)?;
                this.fence_async_shared(block)?;
                Ok(Vec::new())
            })?;
        }

        self.with_input_issuer(block, |this, body| {
            this.set_product_barriers(body, barriers, arrivals.iter().copied(), true)
        })?;
        self.fence_async_shared(block)?;
        self.barrier(block)?;

        self.with_input_issuer(block, |this, block| {
            this.product_iterations(block, run.bounds.count, &[], |this, block, iteration, _| {
                this.copy_register_inputs(block, &run, iteration)?;
                Ok(Vec::new())
            })?;
            this.claim_next_program(block)
        })?;

        self.compute_product_rows(block, pipeline.threads(), |this, block| {
            // The state holds both rows of every carried scalar, followed by the registers of the sum.
            let mut state = Vec::new();
            for initial in &pipeline.initial {
                for row in run.rows {
                    state.push(this.row_value(block, initial, row, None, values)?);
                }
            }

            if let Some(update) = &pipeline.update {
                let fragments = [
                    this.initialize_fragment(block, &update.initial, run.rows[0], run.column, values)?,
                    this.initialize_fragment(block, &update.initial, run.rows[1], run.column, values)?,
                ];
                state.extend(join_fragments(&fragments));
            }

            let mut inputs = [Vec::new(), Vec::new()];
            for (position, input) in &pipeline.row_inputs {
                for (inputs, row) in inputs.iter_mut().zip(run.rows) {
                    inputs.push((body.input_ids()[*position], this.row_value(block, input, row, None, values)?));
                }
            }

            let count = run.bounds.count;
            let state = this.product_iterations(block, count, &state, |this, block, iteration, state| {
                let next = this.update_register_rows(block, &mut run, body, iteration, inputs, state)?;
                validate_release(block, this.thread)?;
                Ok(next)
            })?;

            run.protocol.validate(pipeline.rows.height())?;
            this.store_register_results(block, &run, body, &state, values)?;

            Ok(Vec::new())
        })?;

        self.barrier(block)?;
        self.with_input_issuer(block, |this, body| {
            this.set_product_barriers(body, barriers, arrivals.iter().copied(), false)
        })
    }

    /// Returns the 32-bit shared memory address of the left-hand side cells in `slot(index)`.
    fn register_input(&self, block: &mut DetachedBlock<'c, 't>, index: usize) -> Result<KernelValue<'c, 't>, Error> {
        let buffer = self.storage[&slot(index)].memref();
        let address = append(block, memref::extract_aligned_pointer_as_index(buffer, self.location)?)?;
        append(block, arith::index_castui(address, self.mlir_context.signless_integer_type(32), self.location)?)
    }

    /// Emits one iteration of the copy issuer. It waits for the previous use of the slot to end and then issues all
    /// copies of `iteration` in one transaction.
    fn copy_register_inputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &RegisterRun<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let copies = &run.pipeline.copies;
        let stages = copies.stages();
        let depth = self.integer(block, 32, run.protocol.reuse as u64)?;
        let reused = append(
            block,
            arith::cmpi(iteration, depth, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, self.location)?,
        )?;

        self.when(block, reused, |block| {
            let previous = append(block, arith::subi(iteration, depth, self.location)?)?;
            let release = self.add_offset(block, run.barriers, 8 * stages)?;
            let release = self.product_slot(block, release, previous, stages, 8)?;
            let release = self.shared_pointer_at(block, release)?;
            let phase = self.product_phase(block, previous, stages)?;
            self.await_transfer(block, release, phase)?;

            // The computation threads read staged rows with ordinary loads. Order them before the next copies.
            self.fence_async_shared(block)
        })?;

        let ready = self.product_slot(block, run.barriers, iteration, stages, 8)?;
        let ready = self.shared_pointer_at(block, ready)?;
        let slot = self.product_slot(block, run.shared, iteration, stages, copies.slot_bytes())?;
        let index = self.product_index(block, run.bounds.start, iteration)?;
        self.issue_product_copies(block, copies, &run.bounds.captures, index, slot, ready, TmaLoad::Tile)
    }

    /// Emits one iteration of the computation threads and returns the next state.
    ///
    /// # Parameters
    ///
    ///   - `block`: Body of the loop over iterations.
    ///   - `run`: Schedule being emitted.
    ///   - `body`: Body region of the source loop.
    ///   - `iteration`: Zero-based iteration.
    ///   - `inputs`: Scalars of the unchanged row arrays for both rows, keyed by body atom.
    ///   - `state`: Both rows of each carried scalar, followed by the registers of the sum.
    fn update_register_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut RegisterRun<'_, 'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        iteration: KernelValue<'c, 't>,
        inputs: [Vec<(AtomId, KernelValue<'c, 't>)>; 2],
        state: &[KernelValue<'c, 't>],
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let pipeline = run.pipeline;
        let copies = &pipeline.copies;
        let stages = copies.stages();
        let ready = self.product_slot(block, run.barriers, iteration, stages, 8)?;
        let ready = self.shared_pointer_at(block, ready)?;
        let phase = self.product_phase(block, iteration, stages)?;
        self.await_transfer(block, ready, phase)?;
        run.protocol.events.push(RegisterEvent::WaitForInput);
        let slot = self.product_slot(block, run.shared, iteration, stages, copies.slot_bytes())?;

        let mut projected = Vec::new();
        if let Some(projection) = &pipeline.projection {
            let columns = projection.product.columns;
            let zero = self.literal(block, DataType::F32, 0)?;
            let zeros = vec![zero; columns / 2];
            let cells = self.register_input(block, 1)?;
            projected = self.register_product(block, run, &projection.product, false, cells, slot, &zeros)?;
        }

        // The scalars of the iteration and the addresses of its tiles are the same for both rows.
        let counter = body.input_ids()[copies.counter()];
        let counter_type = array_type(body, counter).data_type();
        let index = self.product_index(block, run.bounds.start, iteration)?;
        let value = arith::index_castui(index, element_type(self.mlir_context, counter_type)?, location)?;

        let mut common = vec![(counter, append(block, value)?)];
        for (&atom, capture) in body.input_ids().iter().zip(&run.bounds.captures).filter(|(atom, _)| **atom != counter)
        {
            match capture {
                Some(Lowered::Array(array)) => common.push((atom, array.uniform_scalar().unwrap())),
                Some(Lowered::Dimension(value)) => common.push((atom, *value)),
                _ => {}
            }
        }

        for (table, (_, atom)) in copies.tables().enumerate() {
            common.push((atom, self.product_table_entry(block, copies, slot, table)?));
        }

        let mut offset = 0;
        for load in copies.loads() {
            common.push((load.output().atom(), self.add_offset(block, slot, offset)?));
            offset += load.bytes();
        }

        // Finish one row before starting the other one, so that only the projection and the sum stay in registers for
        // both.
        run.protocol.events.push(RegisterEvent::ReadInput);
        let windows = copies
            .stores()
            .iter()
            .map(|store| {
                let captures = &run.bounds.captures;
                self.pipeline_store_window(block, store, |position| captures[position].as_ref().unwrap(), index)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let sum = &state[2 * pipeline.carries.len()..];
        let mut sums = [row_fragment(sum, 0), row_fragment(sum, 1)];
        let mut updates = Vec::with_capacity(2);
        for (index, mut inputs) in inputs.into_iter().enumerate() {
            inputs.extend(&common);
            for (carry, &position) in pipeline.carries.iter().enumerate() {
                inputs.push((body.input_ids()[position], state[2 * carry + index]));
            }

            let row = run.rows[index];
            let projection = row_fragment(&projected, index);
            let fragment = self.compute_fragment(block, body, &pipeline.rows, row, run.column, &inputs, &projection)?;
            for (window, elements) in windows.iter().zip(&fragment.stores) {
                self.store_row_fragment(block, run, window, row, elements)?;
            }

            if let Some(factor) = fragment.factor {
                for element in &mut sums[index] {
                    *element = append(block, arith::mulf(*element, factor, location)?)?;
                }
            }

            if let Some(Update { product, .. }) = &pipeline.update {
                let cells = self.register_input(block, 2)?;
                self.store_cell_pairs(block, product, cells, row, run.column, &fragment.left)?;
            }

            updates.push(fragment.updates);
        }

        let mut next = Vec::with_capacity(state.len());
        for carry in 0..pipeline.carries.len() {
            next.extend(updates.iter().map(|updates| updates[carry]));
        }

        if let Some(Update { product, .. }) = &pipeline.update {
            run.protocol.events.extend([RegisterEvent::AccessSum { update: true }, RegisterEvent::WriteLeft]);
            self.fence_async_shared(block)?;
            run.protocol.events.push(RegisterEvent::Fence);
            self.join_warpgroup(block, run)?;
            let cells = self.register_input(block, 2)?;
            next.extend(self.register_product(block, run, product, true, cells, slot, &join_fragments(&sums))?);

            // Each warp only waits for its own products. Join before any thread overwrites cells that another warp
            // reads.
            self.join_warpgroup(block, run)?;
        }

        // The first thread of each warp releases the slot after all 32 threads have finished their loads.
        let release = self.add_offset(block, run.barriers, 8 * stages)?;
        let release = self.product_slot(block, release, iteration, stages, 8)?;
        let release = self.shared_pointer_at(block, release)?;
        let mask = self.integer(block, 32, u64::from(u32::MAX))?;
        block.append_operation(nvvm::bar_warp_sync(&[mask], &[], &[], false, location)?)?;
        run.protocol.events.push(RegisterEvent::JoinWarp);
        let width = self.index(block, 32)?;
        let member = append(block, arith::remui(self.thread, width, location)?)?;
        let zero = self.index(block, 0)?;
        let leader = append(block, arith::cmpi(member, zero, IntegerComparisonPredicate::Equal, location)?)?;
        self.when(block, leader, |block| {
            self.integer_intrinsic(block, "llvm.nvvm.mbarrier.arrive.shared", &[release], 64)?;
            Ok(())
        })?;
        run.protocol.events.push(RegisterEvent::Release);

        Ok(next)
    }

    /// Issues all instructions of one product, commits them as one group, waits for it and returns the registers.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that only the computation threads run.
    ///   - `run`: Schedule being emitted.
    ///   - `product`: Product to issue.
    ///   - `update`: Whether it is the update instead of the projection.
    ///   - `cells`: 32-bit shared memory address of the left-hand side input.
    ///   - `slot`: 32-bit shared memory address of the copy slot with the right-hand side input.
    ///   - `sum`: Registers to which the product is added.
    #[allow(clippy::too_many_arguments)]
    fn register_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut RegisterRun<'_, 'c, 't>,
        product: &RegisterProduct,
        update: bool,
        cells: KernelValue<'c, 't>,
        slot: KernelValue<'c, 't>,
        sum: &[KernelValue<'c, 't>],
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let float = self.mlir_context.float32_type().as_ref();
        let registers = self.mlir_context.llvm_literal_struct_type(&vec![float; sum.len()], false)?;

        // TODO(eaplatanios): Confirm on a device with compute capability 9.0 that the products read cells without a
        //  swizzle in this order and that the registers keep the sum across iterations.
        let left = TileLayout::row_cells(product.right.layout().source(), product.contraction);
        let right = product.right.layout();
        let mut input = self.tmem_descriptor_at(block, cells, left.wgmma_descriptor())?;
        if run.pipeline.groups() > 1 {
            let stride = self.index(block, left.row_offset(GROUP_ROWS))?;
            let offset = append(block, arith::muli(run.group, stride, location)?)?;
            let offset = append(block, arith::index_castui(offset, input.r#type()?, location)?)?;
            input = append(block, arith::addi(input, offset, location)?)?;
        }
        let address = self.add_offset(block, slot, product.right.data())?;
        let tile = self.tmem_descriptor_at(block, address, right.wgmma_descriptor())?;

        let data_type = if product.data_type == DataType::F16 { nvvm::WgmmaType::F16 } else { nvvm::WgmmaType::Bf16 };
        let attributes = self.wgmma_attributes(
            product.columns,
            ISSUE_ELEMENTS,
            [data_type, data_type, nvvm::WgmmaType::F32],
            right.contiguous_columns(),
        )?;

        let mut accumulator = self.tie_registers(block, sum, registers.as_ref())?;
        block.append_operation(nvvm::wgmma_fence_aligned(&[], &[], &[], false, location)?)?;
        for issue in 0..product.contraction / ISSUE_ELEMENTS {
            let mut descriptors = [input, tile];
            for (descriptor, layout) in descriptors.iter_mut().zip([left, right]) {
                let offset = self.integer(block, 64, layout.offset(issue, 2) as u64)?;
                *descriptor = append(block, arith::addi(*descriptor, offset, location)?)?;
            }

            let [left, right] = descriptors;
            let inputs = [accumulator, left, right];
            let issue = nvvm::wgmma_mma_async(&inputs, &[accumulator.r#type()?], &attributes, false, location)?;

            accumulator = append(block, issue)?;
        }

        run.protocol.events.push(RegisterEvent::Issue { update });

        block.append_operation(nvvm::wgmma_commit_group_sync_aligned(&[], &[], &[], false, location)?)?;
        run.protocol.events.push(RegisterEvent::Commit);
        let word = self.mlir_context.signless_integer_type(64);
        let group = self.mlir_context.integer_attribute(word, 0);
        let wait = nvvm::wgmma_wait_group_sync_aligned(&[], &[], &[("group", group.as_ref())], false, location)?;
        block.append_operation(wait)?;
        run.protocol.events.push(RegisterEvent::Wait);

        let values = (0..sum.len())
            .map(|register| {
                let position = self.mlir_context.dense_i64_array_attribute(&[register as i64])?;
                append(block, llvm::extract_value(accumulator, float, position.as_ref(), location)?)
            })
            .collect();
        run.protocol.events.push(RegisterEvent::AccessSum { update });
        values
    }

    /// Joins the 128 threads of the calling warpgroup. Barrier zero is reserved for the whole block, where the copy
    /// warp can already wait.
    fn join_warpgroup(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut RegisterRun<'_, 'c, 't>,
    ) -> Result<(), Error> {
        let one = self.index(block, 1)?;
        let barrier = append(block, arith::addi(run.group, one, self.location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let barrier = append(block, arith::index_castui(barrier, word, self.location)?)?;
        let threads = self.integer(block, 32, 128)?;
        self.void_intrinsic(block, "llvm.nvvm.barrier.cta.sync.count", &[barrier, threads])?;
        run.protocol.events.push(RegisterEvent::Join);
        Ok(())
    }

    /// Writes the owned columns of one row of a stored tile to global memory. All four threads that share the row hold
    /// a tile with a single element per row, so only the first one writes it.
    fn store_row_fragment(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &RegisterRun<'_, 'c, 't>,
        window: &Reference<'c, 't>,
        row: KernelValue<'c, 't>,
        elements: &[KernelValue<'c, 't>],
    ) -> Result<(), Error> {
        let width = window.shape.iter().product::<usize>() / run.pipeline.rows.height();
        let stride = self.index(block, width)?;
        let first = self.row_major_index(block, row, stride, window.offset)?;
        if width == 1 {
            return self.when_row_leader(block, run, |block| self.store(block, &window.buffer, first, elements[0]));
        }

        let first = append(block, arith::addi(first, run.column, self.location)?)?;
        let data_type = window.buffer.r#type.data_type();
        for (position, pair) in elements.as_chunks::<2>().0.iter().enumerate() {
            let offset = self.index(block, 8 * position)?;
            let element = append(block, arith::addi(first, offset, self.location)?)?;
            let pair = self.register_vector(block, pair, data_type)?;
            self.store_global_pair(block, window, element, pair)?;
        }

        Ok(())
    }

    /// Writes the owned columns of one row of the update input to the cells at `cells`. Two 16-bit elements share each
    /// 32-bit store.
    fn store_cell_pairs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        product: &RegisterProduct,
        cells: KernelValue<'c, 't>,
        row: KernelValue<'c, 't>,
        column: KernelValue<'c, 't>,
        elements: &[KernelValue<'c, 't>],
    ) -> Result<(), Error> {
        // Cells of eight rows hold 16 bytes per row. All cells of the same eight rows are consecutive.
        let eight = self.index(block, 8)?;
        let strip = append(block, arith::divui(row, eight, self.location)?)?;
        let within = append(block, arith::remui(row, eight, self.location)?)?;
        let strip_bytes = self.index(block, 16 * product.contraction)?;
        let row_bytes = self.index(block, 16)?;
        let element_bytes = self.index(block, 2)?;
        let offset = append(block, arith::muli(strip, strip_bytes, self.location)?)?;
        let offset = self.row_major_index(block, within, row_bytes, offset)?;
        let offset = self.row_major_index(block, column, element_bytes, offset)?;
        let word = self.mlir_context.signless_integer_type(32);
        let offset = append(block, arith::index_castui(offset, word, self.location)?)?;
        let first = append(block, arith::addi(cells, offset, self.location)?)?;
        for (cell, pair) in elements.as_chunks::<2>().0.iter().enumerate() {
            let address = self.add_offset(block, first, 128 * cell)?;
            let pointer = self.shared_pointer_at(block, address)?;
            let pair = self.register_vector(block, pair, product.data_type)?;
            block.append_operation(llvm::store(pair, pointer, Some(4), false, self.location)?)?;
        }
        Ok(())
    }

    /// Runs the operations built by `emit` in the first of the four threads that share a row.
    fn when_row_leader(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &RegisterRun<'_, 'c, 't>,
        emit: impl FnOnce(&mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let zero = self.index(block, 0)?;
        let leader = append(block, arith::cmpi(run.column, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
        self.when(block, leader, emit)
    }

    /// Writes the final sum, the final row scalars and the final value of the induction variable to global memory.
    fn store_register_results<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &RegisterRun<'_, 'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        state: &[KernelValue<'c, 't>],
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let pipeline = run.pipeline;
        let counter_type = array_type(body, body.input_ids()[pipeline.copies.counter()]).data_type();
        let counter_type = element_type(self.mlir_context, counter_type)?;
        let counter = append(block, arith::index_castui(run.bounds.upper, counter_type, self.location)?)?;
        let (carries, sum) = state.split_at(2 * pipeline.carries.len());
        for (index, row) in run.rows.into_iter().enumerate() {
            let scalars = carries.iter().copied().skip(index).step_by(2).chain([counter]).collect::<Vec<_>>();
            let scalars = self.final_rows(block, &pipeline.epilogue, &scalars)?;
            let sum = row_fragment(sum, index);
            self.store_fragment(block, &pipeline.epilogue, row, run.column, &sum, &scalars, values)?;
            self.when_row_leader(block, run, |block| {
                self.store_statistics(block, &pipeline.epilogue, row, &scalars, values, None)
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::DataType::{BF16, F32, U32};
    use ryft_kernels::{KernelCompiler, KernelCompilerConfiguration, KernelDefinition, KernelSchedule, KernelSetting};
    use ryft_macros::kernel;
    use ryft_mlir::{BlockArgumentRef, Context, DialectHandle, Module, Operation, OperationRef, ValueRef};

    #[cfg(feature = "xla")]
    use ryft_core::bf16;
    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::lowering::tests::{assert_serializes, attention_definitions, integer_constant, producer};
    use crate::kernels::gpu::tests::{is_named, named_operations, operations};
    use crate::kernels::gpu::{Compiler, GpuOperation, Launch, Mma, RowReduction, Target};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{check_gpu_kernel, gpu_session};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::RegisterEvent::{
        AccessSum, Commit, Fence, Issue, Join, JoinWarp, ReadInput, Release, Wait, WaitForInput, WriteLeft,
    };
    use super::*;

    /// Number of iterations for which [`staged`] has room.
    const VISITS: usize = 5;

    /// Restores a matrix of 64 rows and 64 columns from cells of eight rows and eight columns.
    #[kernel(crate = "ryft_kernels", inline)]
    fn cells(row: &Array) -> Array {
        row.reshape([8, 8, 8, 8]).transpose([1, 2, 0, 3]).reshape([64, 64])
    }

    /// Projects tiles that a table selects at runtime, stores the projections, halves the sum whenever a row finds a
    /// new maximum and accumulates the product of the projection with a second tile. The results of the projection have
    /// four consumers. Grid indices after the first one read and write at non-zero offsets, and a table entry past the
    /// last tile selects a padded one.
    #[kernel(
        crate = "ryft_kernels",
        extension = GpuOperation,
        inline(cells),
        grid(tile = visits.shape()[0]),
        requires = visits.shape()[1] == VISITS && counts.shape()[0] == visits.shape()[0]
            && queries.shape()[0] == visits.shape()[0] * ROWS && queries.shape()[1] == 64
            && projections.shape()[0] == visits.shape()[0] && projections.shape()[1] == VISITS
            && projections.shape()[2] == ROWS * 64,
    )]
    fn staged<const ROWS: usize>(
        #[input(data_type = BF16, rank = 2, block = [ROWS, 64], index = [tile, 0])] queries: &Array,
        #[input(data_type = BF16, rank = 1)] keys: &Array,
        #[input(data_type = BF16, rank = 1)] values: &Array,
        #[input(data_type = U32, rank = 2)] visits: &Array,
        #[input(data_type = U32, rank = 1, block = [1], index = [tile])] counts: &Array,
        #[inout(data_type = F32, rank = 3, block = [1, VISITS, ROWS * 64], index = [tile, 0, 0])]
        projections: &mut Array,
        #[output(
            data_type = F32,
            shape = [visits.shape()[0] * ROWS, 64],
            block = [ROWS, 64],
            index = [tile, 0],
        )]
        output: &mut Array,
        #[output(data_type = F32, shape = [visits.shape()[0] * ROWS, 1], block = [ROWS, 1], index = [tile, 0])]
        maxima: &mut Array,
    ) {
        let query = queries.load();
        let key_tiles = keys.tiles([64 * 64]).pad(0.5);
        let value_tiles = values.tiles([64 * 64]).pad(1.0);
        let visit_tiles = visits.tiles([1, 1]).pad(0);
        let projection_tiles = projections.tiles([1, 1, ROWS * 64]);
        let count = counts.load().reshape([]);
        let row = tile as u32;

        let mut maximum = full::<f32>([ROWS, 1], -1024.0);
        let mut sum = zeros::<f32>([ROWS, 64]);
        let mut visit = 0u32;
        #[bound(VISITS)]
        while visit < count {
            let index = visit_tiles.load([row, visit]).reshape([]);
            let key = cells(key_tiles.load([index]));
            let value = cells(value_tiles.load([index]));
            let scores = query.dot::<f32>(key.transpose([1, 0]));
            let next = maximum.maximum(scores.reduce_max_keep_dims([1]));
            projection_tiles.store([0u32, visit, 0u32], scores.reshape([1, 1, ROWS * 64]));
            sum = sum * select(maximum < next, 0.5f32, 1.0f32) + (scores as bf16).dot::<f32>(value);
            maximum = next;
            visit += 1u32;
        }

        output.store(sum);
        maxima.store(maximum);
    }

    /// Projects and accumulates windows of wider matrices. Their last column group is never read. The totals reduce the
    /// projection along `AXIS`, and the update adds `TERMS` copies of its tile first.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn strided<const ROWS: usize, const AXIS: usize, const TERMS: usize>(
        #[input(data_type = BF16, rank = 2)] queries: &Array,
        #[input(data_type = BF16, rank = 2)] keys: &Array,
        #[input(data_type = BF16, rank = 2)] values: &Array,
        #[output(data_type = F32, shape = [ROWS, 64])] output: &mut Array,
        #[output(data_type = F32, shape = [ROWS, 1])] totals: &mut Array,
    ) {
        let query = queries.load();
        let key_tiles = keys.tiles([32, 64]);
        let value_tiles = values.tiles([32, 64]);
        let mut sum = zeros::<f32>([ROWS, 64]);
        let mut total = zeros::<f32>([ROWS, 1]);
        for index in 0..4 {
            let key = key_tiles.load([index as u32, 1u32]);
            let value = value_tiles.load([index as u32, 1u32]);
            let scores = query.dot::<f32>(key.transpose([1, 0]));
            #[specialize]
            let row = if AXIS == 1 {
                scores.reduce_sum_keep_dims([1])
            } else {
                scores.reduce_sum_keep_dims([0]).reduce_sum_keep_dims([1]).broadcast([ROWS, 1], [0, 1])
            };
            #[specialize]
            let right = if TERMS == 2 { ((value as f32) + (value as f32)) as bf16 } else { value };
            sum += (scores as bf16).dot::<f32>(right);
            total += row;
        }
        output.store(sum);
        totals.store(total);
    }

    /// Projects staged tiles and also writes a parameter in every iteration, either the projection or a value that no
    /// other operation needs.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn traced<const ROWS: usize, const PROJECTION: usize>(
        #[input(data_type = BF16, rank = 2)] queries: &Array,
        #[input(data_type = BF16, rank = 2)] keys: &Array,
        #[output(data_type = F32, shape = [ROWS, 1])] totals: &mut Array,
        #[output(data_type = F32, shape = [ROWS, 64])] trace: &mut Array,
    ) {
        let query = queries.load();
        let key_tiles = keys.tiles([64, 64]);
        let mut total = zeros::<f32>([ROWS, 1]);
        for index in 0..4 {
            let key = key_tiles.load([index as u32, 0u32]);
            let scores = query.dot::<f32>(key.transpose([1, 0]));
            total += scores.reduce_sum_keep_dims([1]);
            #[specialize]
            if PROJECTION == 1 {
                trace.store(scores);
            } else {
                trace.store(query as f32);
            }
        }
        totals.store(total);
    }

    /// Weights the rows of wide tiles by the exponential of a projection. The first iteration has the index `START`.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn weighted<const ROWS: usize, const INNER: usize, const COLUMNS: usize, const START: usize>(
        #[input(data_type = BF16, rank = 2)] queries: &Array,
        #[input(data_type = BF16, rank = 2)] keys: &Array,
        #[input(data_type = BF16, rank = 2)] values: &Array,
        #[output(data_type = F32, shape = [ROWS, COLUMNS])] output: &mut Array,
        #[output(data_type = F32, shape = [ROWS, 1])] totals: &mut Array,
        #[output(data_type = F32, shape = [ROWS, 1])] doubled: &mut Array,
    ) {
        let query = queries.load();
        let key_tiles = keys.tiles([INNER, 64]);
        let value_tiles = values.tiles([INNER, COLUMNS]);
        let mut sum = zeros::<f32>([ROWS, COLUMNS]);
        let mut total = zeros::<f32>([ROWS, 1]);
        for index in START..START + 4 {
            let key = key_tiles.load([index as u32, 0u32]);
            let value = value_tiles.load([index as u32, 0u32]);
            let weights = query.dot::<f32>(key.transpose([1, 0])).exp();
            total += weights.reduce_sum_keep_dims([1]);
            sum += (weights as bf16).dot::<f32>(value);
        }
        output.store(sum);
        totals.store(total);
        doubled.store(total + total);
    }

    /// Returns the steps that synchronize the threads of a [`RegisterPipeline`] in program order, read from the emitted
    /// module. Consecutive reads, writes, copies and barrier updates count as one step. Also checks which threads take
    /// part in each join and release, and which group each WGMMA wait names.
    fn synchronization_steps(module: &Module<'_, '_>) -> Vec<&'static str> {
        let mut steps = Vec::new();
        for operation in operations(module) {
            let step = match operation.name().as_str().unwrap() {
                "gpu.barrier" => "block barrier",
                "nvvm.mbarrier.init" => "initialize",
                "nvvm.mbarrier.inval" => "invalidate",
                "nvvm.mbarrier.try_wait.parity" => "wait",
                "nvvm.mbarrier.arrive.expect_tx" => "expect",
                "nvvm.cp.async.bulk.shared.cluster.global" => "copy",
                "nvvm.fence.proxy" => "fence",
                "nvvm.wgmma.fence.aligned" => "start",
                "nvvm.wgmma.mma_async" => "issue",
                "nvvm.wgmma.commit.group.sync.aligned" => "commit",
                "nvvm.wgmma.wait.group.sync.aligned" => {
                    // Group zero is the last committed group. Any other number leaves that group running.
                    assert_eq!(operation.integer_attribute("group").unwrap().signless_value(), 0);
                    "finish"
                }
                "nvvm.bar.warp.sync" => {
                    assert_eq!(integer_constant(operation.operand_value(0).unwrap()) as u32, u32::MAX);
                    "join warp"
                }
                "llvm.load" => match operation.operand_value(0).unwrap().r#type().unwrap().to_string().as_str() {
                    "!llvm.ptr<3>" => "read",
                    _ => continue,
                },
                "llvm.store" => match operation.operand_value(1).unwrap().r#type().unwrap().to_string().as_str() {
                    "!llvm.ptr<3>" => "write",
                    _ => continue,
                },
                _ if is_named(&operation, "llvm.nvvm.barrier.cta.sync.count") => {
                    // A warpgroup joins by itself at its own barrier, because the copy warp never arrives.
                    for thread in 0..256 {
                        let operands = [0, 1].map(|index| value_at(operation.operand_value(index).unwrap(), 0, thread));
                        assert_eq!(operands, [1 + thread / 128, 128]);
                    }
                    "join group"
                }
                _ if is_named(&operation, "llvm.nvvm.mbarrier.arrive.shared") => {
                    let guard = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(guard.name().as_str(), Ok("scf.if"));
                    let guard = producer(guard.operand_value(0).unwrap());
                    let predicate = guard.integer_attribute("predicate").unwrap().signless_value();
                    assert_eq!(predicate, IntegerComparisonPredicate::Equal as i64);
                    for thread in 0..256 {
                        let operands = [0, 1].map(|index| value_at(guard.operand_value(index).unwrap(), 0, thread));
                        assert_eq!(operands, [thread % 32, 0]);
                    }
                    "release"
                }
                _ => continue,
            };
            if !(["read", "write", "copy", "initialize", "invalidate"].contains(&step) && steps.last() == Some(&step)) {
                steps.push(step);
            }
        }
        steps
    }

    /// Evaluates a scalar that depends only on the loop iteration and the thread. Buffers start at address zero.
    fn value_at(value: ValueRef<'_, '_, '_>, iteration: usize, thread: usize) -> usize {
        if let Some(variable) = value.cast::<BlockArgumentRef>() {
            return match variable.argument_index() {
                0 => iteration,
                3 => thread,
                index => panic!("unexpected block argument {index}"),
            };
        }

        let operation = producer(value);
        let operand = |index| value_at(operation.operand_value(index).unwrap(), iteration, thread);
        match operation.name().as_str().unwrap() {
            "arith.constant" => integer_constant(value) as usize,
            "memref.extract_aligned_pointer_as_index" => 0,
            "arith.index_castui" | "llvm.inttoptr" => operand(0),
            "arith.addi" => operand(0) + operand(1),
            "arith.subi" => operand(0) - operand(1),
            "arith.muli" => operand(0) * operand(1),
            "arith.divui" => operand(0) / operand(1),
            "arith.remui" => operand(0) % operand(1),
            "arith.andi" => operand(0) & operand(1),
            name => panic!("unexpected operation {name}"),
        }
    }

    /// Returns [`traced`] for a parameter with four tiles.
    fn traced_definition<const ROWS: usize, const PROJECTION: usize>() -> KernelDefinition<GpuOperation> {
        let queries = ArrayType::new_static(BF16, [ROWS, 64]);
        let keys = ArrayType::new_static(BF16, [4 * 64, 64]);
        traced::definition::<ROWS, PROJECTION>(&queries, &keys).unwrap()
    }

    /// Returns [`staged`] for two grid indices and parameters with three complete tiles.
    fn staged_definition<const ROWS: usize>() -> KernelDefinition<GpuOperation> {
        staged_definition_with_keys::<ROWS>(3 * 64 * 64)
    }

    /// Returns [`staged`] for two grid indices and a key parameter with the given number of elements.
    fn staged_definition_with_keys<const ROWS: usize>(keys: usize) -> KernelDefinition<GpuOperation> {
        staged::definition::<ROWS>(
            &ArrayType::new_static(BF16, [2 * ROWS, 64]),
            &ArrayType::new_static(BF16, [keys]),
            &ArrayType::new_static(BF16, [3 * 64 * 64]),
            &ArrayType::new_static(U32, [2, VISITS]),
            &ArrayType::new_static(U32, [2]),
            &ArrayType::new_static(F32, [2, VISITS, ROWS * 64]),
        )
        .unwrap()
    }

    /// Returns [`strided`] with four windows per matrix.
    fn strided_definition<const ROWS: usize, const AXIS: usize, const TERMS: usize>() -> KernelDefinition<GpuOperation>
    {
        let matrix = ArrayType::new_static(BF16, [4 * 32, 3 * 64]);
        let queries = ArrayType::new_static(BF16, [ROWS, 64]);
        strided::definition::<ROWS, AXIS, TERMS>(&queries, &matrix, &matrix).unwrap()
    }

    /// Returns [`weighted`] for parameters that end with the last tile of the loop.
    fn weighted_definition<const ROWS: usize, const INNER: usize, const COLUMNS: usize, const START: usize>()
    -> KernelDefinition<GpuOperation> {
        let queries = ArrayType::new_static(BF16, [ROWS, 64]);
        let keys = ArrayType::new_static(BF16, [(START + 4) * INNER, 64]);
        let values = ArrayType::new_static(BF16, [(START + 4) * INNER, COLUMNS]);
        weighted::definition::<ROWS, INNER, COLUMNS, START>(&queries, &keys, &values).unwrap()
    }

    /// Returns the target of an H100.
    fn target() -> Target {
        Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap()
    }

    /// Returns options with native products and tensor map copies.
    fn options() -> Options {
        Options::default().with_mma(Mma::Wgmma).with_tma(true)
    }

    /// Returns a schedule with the given number of copy slots.
    fn stages(count: usize) -> KernelSchedule {
        KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(count).unwrap())
    }

    #[test]
    fn test_plan_plan_register_pipeline() {
        let definitions = [(64, staged_definition::<64>()), (128, staged_definition::<128>())];
        for (rows, definition) in &definitions {
            let kernel = definition.verify().unwrap();
            for count in [2, 3, 5] {
                // The shared memory holds the left-hand side cells of both products, one table entry that occupies an
                // aligned slot, both tiles of every stage and two barriers per stage.
                let bytes = 2 * rows * 64 * 2 + count * (2 * 64 * 64 * 2 + 16 + 16);
                let exact = stages(count).with_maximum_scratch_bytes(bytes);
                let plan = Plan::new(&kernel, &target(), &options(), &exact).unwrap();
                assert!(plan.registers().is_some());
                assert_eq!(plan.launch(), Launch::new(2 * *rows as u32 + 32).unwrap());
                assert_eq!(plan.pipeline_stages(), count);
                assert_eq!(plan.shared_memory.bytes, bytes);
                assert!(plan.pipelines.is_empty());
                assert!(plan.instruction_scratch.is_empty());

                let limited = stages(count).with_maximum_scratch_bytes(bytes - 1);
                let plan = Plan::new(&kernel, &target(), &options(), &limited);
                assert!(!plan.is_ok_and(|plan| plan.registers().is_some()));
            }

            // One stage leaves no iteration to copy ahead.
            let plan = Plan::new(&kernel, &target(), &options(), &stages(1)).unwrap();
            assert!(plan.registers().is_none());
            assert_eq!(plan.product_fallback, None);

            let schedule = stages(2);
            let report = Compiler.report(&kernel, &target(), &options(), &schedule);
            assert_eq!(report.settings()["product_pipeline"], KernelSetting::Applied("wgmma".into()));
            let threads = 2 * rows;
            let participants = format!("{threads} computation threads, copy warp at thread {threads}");
            assert_eq!(report.settings()["thread_roles"], KernelSetting::Applied(participants));
            assert_eq!(report.settings()["pipeline_stages"], KernelSetting::Applied("2".into()));

            let (limit, block) = if *rows == 64 { (255, 160) } else { (168, 288) };
            let registers =
                format!("99 per thread estimated, within the limit {limit} of a block with {block} threads");
            assert_eq!(report.settings()["product_registers"], KernelSetting::Applied(registers));

            // The estimate only describes the code, so the key does not include it.
            let key = Compiler.code_generation_key(&target(), &options(), &report).unwrap();
            assert!(!String::from_utf8(key).unwrap().contains("product_registers"));

            // Both inputs arrive in complete rows, so the tensor map option has no effect.
            assert_eq!(report.settings()["tma"], KernelSetting::Ignored("TMA".into()));
        }

        let definition = strided_definition::<64, 1, 1>();
        let report = Compiler.report(&definition.verify().unwrap(), &target(), &options(), &stages(2));
        assert_eq!(report.settings()["product_pipeline"], KernelSetting::Applied("wgmma".into()));
        assert_eq!(report.settings()["tma"], KernelSetting::Applied("TMA".into()));
    }

    #[test]
    fn test_plan_plan_register_pipeline_launch() {
        // The pipeline also applies if the caller pins the launch that it would select.
        for (threads, definition) in [(160, strided_definition::<64, 1, 1>()), (288, strided_definition::<128, 1, 1>())]
        {
            let kernel = definition.verify().unwrap();
            for (launch, applies) in [(128, false), (160, threads == 160), (288, threads == 288)] {
                let options = options().with_launch(Launch::new(launch).unwrap());
                let plan = Plan::new(&kernel, &target(), &options, &stages(2));
                assert_eq!(plan.is_ok_and(|plan| plan.registers().is_some()), applies);
            }
        }
    }

    #[test]
    fn test_plan_plan_register_pipeline_registers() {
        let usage = |definition: &KernelDefinition<GpuOperation>| {
            let plan = Plan::new(&definition.verify().unwrap(), &target(), &options(), &stages(2)).ok()?;
            plan.registers().map(|pipeline| (pipeline.registers, pipeline.register_usage()))
        };

        // The sum has 32 registers, the waiting row of the projection 8 and the carried total 2. The operations of a
        // row need up to 17 for 8 elements of the projection, 8 converted ones and the sum of the row.
        let expected = 32 + 8 + 2 + 17 + WORKING_REGISTERS;
        let (registers, description) = usage(&strided_definition::<64, 1, 1>()).unwrap();
        assert_eq!(registers, expected);
        assert_eq!(description, "75 per thread estimated, within the limit 255 of a block with 160 threads");
        let (registers, description) = usage(&strided_definition::<128, 1, 1>()).unwrap();
        assert_eq!(registers, expected);
        assert_eq!(description, "75 per thread estimated, within the limit 168 of a block with 288 threads");

        // With `ptxas` 13.0.88, a module with this loop needed 176 registers and spilled 24 bytes at the limit 168.
        let (registers, description) = usage(&weighted_definition::<128, 64, 192, 0>()).unwrap();
        assert_eq!(registers, 162);
        let expected =
            "162 per thread estimated, close to the limit 168 of a block with 288 threads, so `ptxas` can spill";
        assert_eq!(description, expected);

        // Products of 128 rows that exceed the limit keep the schedule. `transposed_weighted_sums` always has 128 rows.
        // The estimate can also be too high, since `ptxas` did not spill any registers of `weighted_sums` with 128
        // queries or of `tree_attention` with 64 queries.
        let usages = |definitions: [(&'static str, KernelDefinition<GpuOperation>); 5]| {
            definitions.map(|(_, definition)| {
                let (registers, description) = usage(&definition)?;
                Some((
                    registers,
                    ["within", "close to", "exceeding"].into_iter().find(|&text| description.contains(text))?,
                ))
            })
        };
        assert_eq!(
            usages(attention_definitions::<64, 64, 2, 4>()),
            [
                Some((250, "close to")),
                Some((116, "within")),
                Some((81, "within")),
                Some((177, "within")),
                Some((192, "exceeding")),
            ],
        );
        assert_eq!(
            usages(attention_definitions::<128, 64, 2, 4>()),
            [Some((250, "exceeding")), None, None, Some((177, "exceeding")), Some((240, "exceeding"))],
        );
    }

    #[test]
    fn test_describe_registers() {
        for (registers, threads, expected) in [
            (151, 288, "151 per thread estimated, within the limit 168 of a block with 288 threads"),
            (
                152,
                288,
                "152 per thread estimated, close to the limit 168 of a block with 288 threads, so `ptxas` can spill",
            ),
            (
                168,
                288,
                "168 per thread estimated, close to the limit 168 of a block with 288 threads, so `ptxas` can spill",
            ),
            (
                169,
                288,
                "169 per thread estimated, exceeding the limit 168 of a block with 288 threads, so `ptxas` can spill",
            ),
            (238, 160, "238 per thread estimated, within the limit 255 of a block with 160 threads"),
            (
                255,
                160,
                "255 per thread estimated, close to the limit 255 of a block with 160 threads, so `ptxas` can spill",
            ),
            (
                256,
                160,
                "256 per thread estimated, exceeding the limit 255 of a block with 160 threads, so `ptxas` can spill",
            ),
        ] {
            assert_eq!(describe_registers(registers, threads), expected);
        }
    }

    #[test]
    fn test_plan_plan_register_pipeline_fallback() {
        let strided = strided_definition::<64, 1, 1>();
        let columns = strided_definition::<64, 0, 1>();
        let doubled = strided_definition::<64, 1, 2>();
        let partial = staged_definition_with_keys::<64>(3 * 64 * 64 - 64);
        let projections = traced_definition::<64, 1>();
        let queries = traced_definition::<128, 0>();
        for (definition, options, reason) in [
            (&strided, options().with_tma(false), "strided matrix inputs require `tma`"),
            (&columns, options(), "requires row operations that four threads can share"),
            (&doubled, options(), "requires right-hand side inputs that come directly from loaded tiles"),
            (&partial, options(), "requires a bounded loop with aligned bulk copies or complete matrix windows"),
            (&projections, options(), "requires a loop body that only writes tiles"),
            (&queries, options(), "requires a loop body that only writes tiles"),
            (&strided, options().with_maximum_instructions(64), "unrolling the row operations exceeds the work limit"),
        ] {
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target(), &options, &stages(2)).unwrap();
            assert!(plan.registers().is_none());
            assert_eq!(plan.product_fallback.map(|(_, reason)| reason), Some(reason));

            // The ordinary lowering still accepts the kernel.
            Compiler.module(&Context::new(), &kernel, &target(), &options, &stages(2)).unwrap();
        }
    }

    #[test]
    fn test_register_protocol_validate_iterations() {
        let events = vec![
            WaitForInput,
            Issue { update: false },
            Commit,
            Wait,
            AccessSum { update: false },
            ReadInput,
            AccessSum { update: true },
            WriteLeft,
            Fence,
            Join,
            Issue { update: true },
            Commit,
            Wait,
            AccessSum { update: true },
            Join,
            JoinWarp,
            Release,
        ];
        let roles = ProductRoles::separate(AccumulatorStorage::Registers, 128);
        let validate = |events| RegisterProtocol { roles: roles.clone(), stages: 2, reuse: 2, events }.validate(64);
        assert!(validate(events.clone()).is_ok());

        // Each of these steps protects a later one. The remaining steps only read or write data, except for the join of
        // the warp, which the preceding join of the warpgroup already covers here.
        for index in [0, 2, 3, 8, 9, 11, 12, 14, 16] {
            let mut events = events.clone();
            let removed = events.remove(index);
            assert!(validate(events).is_err(), "{removed:?} at {index}");
        }

        // An early release lets the copy warp overwrite tiles that a product or an ordinary load still reads.
        for position in [1, 2, 5, 11, 12] {
            let mut events = events.clone();
            events.pop();
            events.insert(position, Release);
            assert!(validate(events).is_err(), "release at {position}");
        }

        // A projection without an update has no other join between its last read of the slot and the release.
        let projection = |join: bool| {
            let mut events = events[..6].to_vec();
            events.extend(join.then_some(JoinWarp));
            events.push(Release);
            events
        };
        assert!(validate(projection(true)).is_ok());
        assert!(validate(projection(false)).is_err());
    }

    #[test]
    fn test_register_protocol_validate_participants() {
        for (rows, warps) in [(64, 4), (128, 8)] {
            let separate = ProductRoles::separate(AccumulatorStorage::Registers, 32 * warps as u32);
            let protocol = RegisterProtocol { roles: separate, stages: 2, reuse: 2, events: Vec::new() };
            let validate = |rows, arrivals: [usize; 4]| protocol.validate_participants(rows, arrivals.into_iter());
            assert_eq!(protocol.arrivals().collect::<Vec<_>>(), [1, 1, warps, warps]);
            assert!(validate(rows, [1, 1, warps, warps]).is_ok());

            // The copy warp never arrives at a release barrier, and waiting for it would hang the block.
            assert!(validate(rows, [1, 1, warps + 1, warps + 1]).is_err());
            assert!(validate(rows, [warps, warps, 1, 1]).is_err());
            assert!(validate(192 - rows, [1, 1, warps, warps]).is_err());
            assert!(validate(rows + 32, [1, 1, warps, warps]).is_err());

            for roles in [
                ProductRoles::shared(AccumulatorStorage::Registers, 32 * warps as u32),
                ProductRoles::separate(AccumulatorStorage::TensorMemory, 128),
            ] {
                let protocol = RegisterProtocol { roles, stages: 2, reuse: 2, events: Vec::new() };
                assert!(protocol.validate_participants(rows, [1, 1, warps, warps].into_iter()).is_err());
            }
        }
    }

    #[test]
    fn test_register_protocol_validate_ring() {
        for stages in 2..=5 {
            let roles = ProductRoles::separate(AccumulatorStorage::Registers, 128);
            let mut protocol = RegisterProtocol { roles, stages, reuse: stages, events: Vec::new() };
            for count in 0..=3 * stages + 1 {
                assert!(protocol.validate_ring(count).is_ok());
            }

            // Waiting for an older iteration does not protect the slot. A newer one is not copied yet.
            for reuse in [stages - 1, stages + 1] {
                protocol.reuse = reuse;
                assert!(protocol.validate_ring(2 * stages + 1).is_err());
            }
        }
    }

    #[test]
    fn test_row_fragment() {
        // Thread zero owns columns 0, 1, 8 and 9 of rows 0 and 8 in this 16-column result.
        let registers = [(0, 0), (0, 1), (8, 0), (8, 1), (0, 8), (0, 9), (8, 8), (8, 9)];
        let rows = [row_fragment(&registers, 0), row_fragment(&registers, 1)];
        assert_eq!(rows[0], [(0, 0), (0, 1), (0, 8), (0, 9)]);
        assert_eq!(rows[1], [(8, 0), (8, 1), (8, 8), (8, 9)]);
        assert_eq!(join_fragments(&rows), registers);
    }

    #[test]
    fn test_lowering_register_pipeline() {
        for (definition, threads, matrices) in [
            (staged_definition::<64>(), 160, 0),
            (staged_definition::<128>(), 288, 0),
            (strided_definition::<64, 1, 1>(), 160, 2),
            (strided_definition::<128, 1, 1>(), 288, 2),
        ] {
            let kernel = definition.verify().unwrap();
            for reduction in [RowReduction::Ordered, RowReduction::Eight] {
                let options = options().with_row_reduction(reduction);
                let plan = Plan::new(&kernel, &target(), &options, &stages(2)).unwrap();
                assert_eq!(plan.launch().threads_per_block(), threads);

                let mlir_context = Context::new();
                let module = Compiler.module(&mlir_context, &kernel, &target(), &options, &stages(2)).unwrap();
                let operations = operations(&module);
                let count = |name: &str| operations.iter().filter(|operation| is_named(operation, name)).count();

                // Each product contracts 16 elements per instruction and waits for its own group.
                let issues = if matrices == 0 { 64 / 16 + 64 / 16 } else { 32 / 16 + 64 / 16 };
                assert_eq!(count("nvvm.wgmma.mma_async"), issues);
                assert_eq!(count("nvvm.wgmma.commit.group.sync.aligned"), 2);
                assert_eq!(count("nvvm.wgmma.wait.group.sync.aligned"), 2);
                assert_eq!(count("llvm.nvvm.barrier.cta.sync.count"), 2);

                // The copy warp never reaches a barrier in the code of the computation threads. Only the two block
                // barriers around the loops of both roles can therefore appear.
                assert_eq!(count("gpu.barrier"), 2);

                // Each thread reduces two rows. The maximum needs two exchanges. The sum of 32 columns needs one
                // exchange per pair of columns in source order and four with eight partial sums.
                let shuffles = match (matrices, reduction) {
                    (0, _) => 2 * 2,
                    (_, RowReduction::Eight) => 2 * 4,
                    _ => 2 * 16,
                };
                assert_eq!(count("gpu.shuffle"), shuffles);

                // The form of the instruction with a group of blocks requires tensor memory support.
                let copies = operations
                    .iter()
                    .filter(|operation| is_named(operation, "nvvm.cp.async.bulk.tensor.shared.cluster.global"))
                    .collect::<Vec<_>>();
                assert_eq!(copies.len(), matrices);
                assert!(copies.iter().all(|copy| !copy.has_attribute("group")));
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_register_pipeline_start() {
        let definition = weighted_definition::<64, 64, 64, 3>();
        let kernel = definition.verify().unwrap();
        assert!(Plan::new(&kernel, &target(), &options(), &stages(2)).unwrap().registers().is_some());
        let mlir_context = Context::new();
        let module = Compiler.module(&mlir_context, &kernel, &target(), &options(), &stages(2)).unwrap();

        // The copy warp and the computation threads each convert their zero-based iteration to the index of the source
        // loop, which starts at 3.
        let indices = operations(&module)
            .into_iter()
            .filter(|operation| is_named(operation, "arith.addi"))
            .filter_map(|operation| {
                let iteration = operation.operand_value(1).unwrap().cast::<OperationResultRef>()?.operation().unwrap();
                let converted = is_named(&iteration, "arith.index_castui")
                    && iteration.operand_value(0).unwrap().cast::<BlockArgumentRef>().is_some();
                converted
                    .then(|| [0, 1, 3].map(|iteration| value_at(operation.result(0).unwrap().as_ref(), iteration, 0)))
            })
            .collect::<Vec<_>>();
        assert_eq!(indices, [[3, 4, 6]; 2]);
    }

    #[test]
    fn test_validate_release() {
        let valid = indoc! {r#"
            %zero = arith.constant 0 : index
            %width = arith.constant 32 : index
            %thread = arith.constant 5 : index
            %barrier = llvm.mlir.zero : !llvm.ptr<3>
            %member = arith.remui %thread, %width : index
            %leader = arith.cmpi eq, %member, %zero : index
            scf.if %leader {
              %token = llvm.call_intrinsic "llvm.nvvm.mbarrier.arrive.shared"(%barrier) : (!llvm.ptr<3>) -> i64
            }
        "#};
        let validate = |source: &str| {
            let mlir_context = Context::new();
            for dialect in [DialectHandle::arith(), DialectHandle::scf(), DialectHandle::llvm()] {
                mlir_context.load_dialect(dialect.unwrap()).unwrap();
            }
            let module = mlir_context.parse_module(source).unwrap();
            let block = module.body().unwrap();
            let thread = block.operations().unwrap().nth(2).unwrap().unwrap().result(0).unwrap();
            validate_release(&block, thread.as_ref()).is_ok()
        };
        assert!(validate(valid));

        // A different thread, several threads or none may not release, and the guard must protect the release.
        for (old, new) in [
            ("constant 0 ", "constant 1 "),
            ("constant 32 ", "constant 16 "),
            ("remui %thread", "remui %zero"),
            ("cmpi eq", "cmpi ne"),
            ("arrive.shared", "inval.shared"),
        ] {
            assert!(valid.contains(old));
            assert!(!validate(&valid.replace(old, new)), "{new}");
        }

        // Neither may every thread release, nor may a read of the slot follow the release inside or after the guard.
        let token =
            "%token = llvm.call_intrinsic \"llvm.nvvm.mbarrier.arrive.shared\"(%barrier) : (!llvm.ptr<3>) -> i64";
        assert!(!validate(&format!("{}{token}\n", valid.split_once("scf.if").unwrap().0)));
        let read = "%value = llvm.load %barrier : !llvm.ptr<3> -> f32\n";
        assert!(!validate(&format!("{valid}{read}")));
        assert!(!validate(&valid.replace("-> i64\n", &format!("-> i64\n{read}"))));
    }

    #[test]
    fn test_lowering_register_pipeline_synchronization() {
        // The protocol only checks what emission records. Read the order from the module instead.
        let setup = ["write", "fence", "initialize", "fence", "block barrier"];
        let product = ["start", "issue", "issue", "issue", "issue", "commit", "finish"];
        let update = [&["write", "fence", "join group"][..], &product, &["join group"]].concat();
        let end = ["join warp", "release", "block barrier", "invalidate"];

        // The first copied value is the table entry of the iteration. The fences after the other two order the padding
        // of each tile before asynchronous reads.
        let copies = ["wait", "fence", "write", "fence", "write", "fence", "expect", "copy"];
        let expected = [&setup[..], &copies, &["wait"], &product, &["read"], &update, &end].concat();
        for (definition, threads) in [(staged_definition::<64>(), 128), (staged_definition::<128>(), 256)] {
            let kernel = definition.verify().unwrap();
            for count in [2, 3, 5] {
                let plan = Plan::new(&kernel, &target(), &options(), &stages(count)).unwrap();
                let ring = plan.registers().unwrap().ring_bytes();
                let mlir_context = Context::new();
                let module = Compiler.module(&mlir_context, &kernel, &target(), &options(), &stages(count)).unwrap();
                assert_eq!(synchronization_steps(&module), expected);

                // The copy warp waits for the release of the iteration that last used the slot, from the first reuse
                // on.
                let [reuse, input] = named_operations(&module, "nvvm.mbarrier.try_wait.parity");
                let guard = producer(reuse.parent_operation().unwrap().unwrap().operand_value(0).unwrap());
                let predicate = guard.integer_attribute("predicate").unwrap().signless_value();
                assert_eq!(predicate, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual as i64);
                let [release] = named_operations(&module, "llvm.nvvm.mbarrier.arrive.shared");
                for iteration in 0..3 * count {
                    let operand = |operation: &OperationRef<'_, '_, '_>, index| {
                        value_at(operation.operand_value(index).unwrap(), iteration, 0)
                    };
                    assert_eq!([operand(&guard, 0), operand(&guard, 1)], [iteration, count]);
                    let (slot, phase) = (iteration % count, iteration / count % 2);
                    assert_eq!([operand(&input, 0), operand(&input, 1)], [ring + 8 * slot, phase]);
                    assert_eq!(operand(&release, 0), ring + 8 * (count + slot));
                    if iteration >= count {
                        assert_eq!([operand(&reuse, 0), operand(&reuse, 1)], [ring + 8 * (count + slot), 1 - phase]);
                    }
                }

                // Every warp arrives at the release barriers and only the copy warp at the input barriers.
                let arrivals = operations(&module)
                    .iter()
                    .filter(|operation| is_named(operation, "nvvm.mbarrier.init"))
                    .map(|barrier| [0, 1].map(|index| value_at(barrier.operand_value(index).unwrap(), 0, 0)))
                    .collect::<Vec<_>>();
                let owners = std::iter::repeat_n(1, count).chain(std::iter::repeat_n(threads / 32, count));
                let barriers = owners.enumerate().map(|(index, owners)| [ring + 8 * index, owners]);
                assert_eq!(arrivals, barriers.collect::<Vec<_>>());
            }
        }

        // Without an update, only the join of each warp separates its last read of a slot from the release.
        let [_, (_, weights), ..] = attention_definitions::<64, 64, 2, 2>();
        let kernel = weights.verify().unwrap();
        let mlir_context = Context::new();
        let module = Compiler.module(&mlir_context, &kernel, &target(), &options(), &stages(2)).unwrap();
        let steps = synchronization_steps(&module);
        let position = steps.iter().rposition(|&step| step == "wait").unwrap();
        let projection = [&["wait", "start"][..], &["issue"; 32], &["commit", "finish", "read"]].concat();
        assert_eq!(steps[position..], [&projection[..], &end].concat());
    }

    #[test]
    fn test_lowering_register_pipeline_attention() {
        // Wide products of 128 rows compile here but can exceed the registers that `ptxas` has for 288 threads.
        let too_large = "Mosaic GPU requires 732416 shared memory bytes, exceeding the limit 232448";
        let no_lookahead = "the loop requests multiple pipeline stages but this tile load cannot run ahead";
        for (definitions, expected) in [
            (attention_definitions::<64, 64, 2, 2>(), [Ok(174_336), Ok(197_696), Ok(213_568), Ok(90_688), Ok(115_776)]),
            (
                attention_definitions::<128, 64, 2, 2>(),
                [Ok(215_296), Err(too_large), Err(no_lookahead), Ok(115_776), Ok(231_488)],
            ),
        ] {
            for ((_, definition), expected) in definitions.iter().zip(expected) {
                let kernel = definition.verify().unwrap();
                match Plan::new(&kernel, &target(), &options(), &KernelSchedule::new()) {
                    Ok(plan) => {
                        assert!(plan.registers().is_some());
                        assert_eq!(Ok(plan.shared_memory.bytes), expected);
                        let mlir_context = Context::new();
                        let schedule = KernelSchedule::new();
                        let module = Compiler.module(&mlir_context, &kernel, &target(), &options(), &schedule);
                        assert_serializes(&module.unwrap());
                    }
                    Err(error) => {
                        let message = error.to_string();
                        assert!(expected.is_err_and(|expected| message.contains(expected)), "{message}");
                    }
                }
            }
        }
    }

    // TODO(eaplatanios): Run this test on a device with compute capability 9.0. The schedule has only been compiled so
    //  far.
    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 9.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_register_pipeline_gpu() {
        let session = gpu_session();

        // Small integers and quarters keep every intermediate value exact, so the results cannot depend on the order.
        let values = |rows: usize, columns: usize, seed: usize| {
            let value = |index: usize| ((index * 7 + index / 64 * 5 + seed) % 5) as f32 * 0.5 - 1.0;
            (0..rows * columns).map(|index| bf16::from_f32(value(index))).collect::<Vec<_>>()
        };
        let matrix = |rows, columns, seed| Array::matrix(rows, columns, values(rows, columns, seed)).unwrap();
        let vector = |elements, seed| Array::vector(values(elements, 1, seed)).unwrap();
        let visits = Array::matrix(2, VISITS, vec![2u32, 0, 3, 1, 1, 1, 2, 0, 0, 3]).unwrap();
        for (rows, staged, strided) in [
            (64, staged_definition::<64>(), strided_definition::<64, 1, 1>()),
            (128, staged_definition::<128>(), strided_definition::<128, 1, 1>()),
        ] {
            for count in [1, 2, 3, 5] {
                let binding = || {
                    KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                        Compiler,
                        target(),
                        options(),
                        stages(count),
                        MosaicGpuCustomCallAdapter,
                        1,
                    )
                    .unwrap()
                };
                let inputs = [matrix(rows, 64, 1), matrix(4 * 32, 3 * 64, 2), matrix(4 * 32, 3 * 64, 3)];
                check_gpu_kernel(&session, &strided, binding(), &inputs, 0.0);

                for counts in [[0u32, 1], [5, 4]] {
                    let inputs = [
                        matrix(2 * rows, 64, 1),
                        vector(3 * 64 * 64, 2),
                        vector(3 * 64 * 64, 3),
                        visits.clone(),
                        Array::vector(counts.to_vec()).unwrap(),
                        Array::from_elements(
                            ArrayType::new_static(F32, [2, VISITS, rows * 64]),
                            &vec![-1.0f32; 2 * VISITS * rows * 64],
                        )
                        .unwrap(),
                    ];
                    check_gpu_kernel(&session, &staged, binding(), &inputs, 0.0);
                }
            }
        }
    }
}
