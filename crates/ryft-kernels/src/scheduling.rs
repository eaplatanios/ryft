//! Bounded exploration, sampling, and exact replay of host operation interleavings for qualified flat kernels.
//!
//! [Ordinary host interpretation](KernelDefinition::interpret) runs grid points one at a time. A device can interleave
//! their instructions, which can change the result of a floating-point atomic accumulation.
//! [Exhaustive exploration](KernelDefinition::interpret_interleavings) replays all admitted interleavings if their
//! count is within a caller-supplied limit. [Random sampling](KernelDefinition::interpret_random_interleavings)
//! provides a reproducible way to explore kernels with too many interleavings to enumerate. Use
//! [exact replay](KernelDefinition::interpret_interleaving) to reproduce a failure from its saved order or to test a
//! specific schedule, such as one in which each worker finishes before the next starts. All three approaches are
//! independent of device timing.
//!
//! # Interleavings
//!
//! An interleaving merges the body instructions of all grid points while preserving program order within each point.
//! [`GridExecution::Parallel`] axes impose no further constraints. Along a [`GridExecution::Sequential`] axis, a point
//! with a non-zero coordinate waits for its immediate predecessor to finish. Applying this rule on each sequential axis
//! enforces the full partial order of the [`Grid`].
//!
//! The [order](KernelInterleaving::order) represents an interleaving as a sequence of row-major grid point indices.
//! Each index selects the grid point that executes its next body instruction.
//!
//! The explorer qualifies the specialized definition once and computes the parameter windows once per grid point. It
//! replays each interleaving with fresh private storage and runtime state, using the same
//! [`RegionInterpreter`](ryft_core::RegionInterpreter) and qualified context as
//! [`KernelDefinition::interpret_with_trace`].
//!
//! # Admission
//!
//! All three functions specialize scalar prefetch values from their inputs and then admit only kernels whose
//! interleavings are _well-defined_ at the granularity of one body instruction.
//!
//!   - The body must be flat. The scheduler cannot interleave instructions in attached regions with those of another
//!     grid point.
//!   - Every parameter mapping must use [`BoundaryPolicy::InBounds`]. Ordinary interpretation publishes a masked tile's
//!     valid region when its grid point finishes. Scheduled replay has no such publication step.
//!   - Every atomic update must select at most one element, so that one step represents one indivisible update.
//!   - Every extension operation must declare a positive [`KernelExtension::replay_cost`]. Its interpretation rule runs
//!     without interruption. Operations it binds consume additional replay steps within that instruction. The declared
//!     cost must cover those bindings even when the rule fails, or a step limit can hide the original error.
//!   - Extensions with [`KernelExtensionMemorySemantics::Asynchronous`] must not access atomic-only
//!     [`KernelParameterAccess::ReadWrite`] parameters. Qualification allows parallel windows of a mutated parameter to
//!     overlap only when all its accesses use [`ReferenceAccessMode::AtomicAccumulate`]. An asynchronous extension can
//!     apply its effects at issue or at wait, and pending reservations are local to one grid point. An access from
//!     another point between issue and wait would therefore have no portable meaning for a shared atomic parameter.
//!
//! Grid extents must already be static. The [initialization analysis](crate::initialization) rejects races and
//! uninitialized accesses before exploration. Nested regions, masked windows, and arbitrary extension operations remain
//! executable by ordinary host interpretation, and unsupported kernels (e.g., extension operations without a known
//! positive replay cost) fail with [`KernelSchedulingError::Unsupported`].
//!
//! # Limits and Results
//!
//! [`KernelDebugOptions::maximum_programs`] bounds the number of grid points. For each point, the explorer charges one
//! replay step for entry into the body, one per built-in instruction, and the declared cost of each extension
//! instruction. It computes this upper bound with checked arithmetic and checks it against
//! [`KernelDebugOptions::maximum_steps`] when set. Each interleaving has its own budget.
//!
//! Exhaustive exploration fails before replay if the number of interleavings exceeds `maximum_interleavings`. A launch
//! with no grid points or no instructions admits one empty interleaving. Sampling draws `sample_count` interleavings
//! with replacement. Each [`KernelInterleaving`] retains the full grid point order, the trace of attempted bindings
//! selected by the coordinate filter, and either the functional outputs or the execution error. If replay fails for one
//! interleaving, the explorer continues with the remaining interleavings.

use std::alloc::Layout;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use thiserror::Error;

use ryft_core::{
    Array, ArrayIrType, ArrayIrValue, Domain, EagerContext, InstructionId, InterpretableOperation, LiteralIdentity,
    Operation, ProgramError, ReferenceAccessMode, ReferenceRoot, Typed, ValueId,
};

use crate::calls::KernelDefinition;
use crate::grids::{Grid, GridExecution};
use crate::initialization::{KernelInitializationError, RegionRefKernelInitializationExtension};
use crate::interpretation::{KernelDebugOptions, KernelInterpretationError, KernelTraceEntry, ScheduledReplay};
use crate::mappings::BoundaryPolicy;
use crate::operations::{KernelExtension, KernelExtensionMemorySemantics, KernelOperation};
use crate::validation::KernelParameterAccess;

/// Admission, order, and resource limit failures of scheduled replay. Static admission and planning failures are
/// returned before any interleaving executes. [`Self::Unsupported`] can also be recorded in
/// [`KernelInterleaving::result`] when an extension rule dynamically binds an unsupported operation during replay.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelSchedulingError {
    #[error("kernel interleaving exploration does not support {reason}")]
    Unsupported { reason: &'static str },

    #[error("kernel interleaving count exceeds the limit {maximum}")]
    InterleavingLimit { maximum: usize },

    #[error("kernel interleaving step count exceeds the host index range")]
    StepCountOverflow,

    #[error("kernel interleaving requires {required} replay steps, exceeding the limit {maximum}")]
    StepLimit { required: usize, maximum: usize },

    #[error("kernel interleaving order has {actual} entries, expected {expected}")]
    OrderLength { expected: usize, actual: usize },

    #[error("kernel interleaving step {step} selects program {program} outside the grid of {programs} programs")]
    ProgramOutOfBounds { step: usize, program: usize, programs: usize },

    #[error("kernel interleaving step {step} selects completed program {program}")]
    CompletedProgram { step: usize, program: usize },

    #[error("kernel interleaving step {step} starts program {program} before predecessor {predecessor} finishes")]
    UnfinishedPredecessor { step: usize, program: usize, predecessor: usize },
}

/// Result, operation trace, and scheduled grid point order from [`KernelDefinition::interpret_interleaving`],
/// [`KernelDefinition::interpret_interleavings`] or [`KernelDefinition::interpret_random_interleavings`].
///
/// If replay fails, the error stays with the trace for that interleaving and replay continues with the remaining
/// interleavings. Allocation identities are normalized within each trace, and successful output arrays compare and hash
/// through [`LiteralIdentity`] so signed zeros and NaN payloads preserve reflexive [`Eq`] and [`Hash`] semantics.
#[derive(Clone, Debug)]
pub struct KernelInterleaving {
    /// Functional outputs, or the exact execution diagnostic for this interleaving.
    result: Result<Vec<Array>, ProgramError>,

    /// Attempted operation bindings in their actual execution order.
    trace: Vec<KernelTraceEntry>,

    /// Row-major grid point indices scheduled at each body instruction step.
    order: Vec<usize>,
}

impl KernelInterleaving {
    /// Returns the functional outputs or the exact execution diagnostic for this interleaving.
    #[inline]
    pub fn result(&self) -> &Result<Vec<Array>, ProgramError> {
        &self.result
    }

    /// Returns the attempted bindings selected by the trace filter in execution order, including nested bindings made
    /// by extension rules. A failed replay records only the bindings attempted up to the failure.
    #[inline]
    pub fn trace(&self) -> &[KernelTraceEntry] {
        &self.trace
    }

    /// Returns the row-major grid point index scheduled at each body instruction step. The order is complete even if
    /// execution stopped early or the trace was filtered.
    #[inline]
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// Consumes this interleaving and returns its functional outputs or execution diagnostic.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] that stopped replay of this interleaving (e.g., due to an enabled NaN or infinity
    /// check or an asynchronous copy protocol violation).
    #[inline]
    pub fn into_result(self) -> Result<Vec<Array>, ProgramError> {
        self.result
    }

    /// Consumes this interleaving and returns its attempted operation bindings in execution order.
    #[inline]
    pub fn into_trace(self) -> Vec<KernelTraceEntry> {
        self.trace
    }

    /// Consumes this interleaving and returns its result, operation trace, and scheduled grid point order.
    #[inline]
    pub fn into_parts(self) -> (Result<Vec<Array>, ProgramError>, Vec<KernelTraceEntry>, Vec<usize>) {
        (self.result, self.trace, self.order)
    }
}

impl PartialEq for KernelInterleaving {
    fn eq(&self, other: &Self) -> bool {
        let results_equal = match (&self.result, &other.result) {
            (Ok(left), Ok(right)) => {
                left.len() == right.len()
                    && left.iter().zip(right).all(|(left_array, right_array)| left_array.literal_eq(right_array))
            }
            (Err(left), Err(right)) => left == right,
            _ => false,
        };
        results_equal && self.trace == other.trace && self.order == other.order
    }
}

impl Eq for KernelInterleaving {}

impl Hash for KernelInterleaving {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.result {
            Ok(arrays) => {
                0u8.hash(state);
                arrays.len().hash(state);

                for array in arrays {
                    array.literal_hash(state);
                }
            }
            Err(error) => {
                1u8.hash(state);
                error.hash(state);
            }
        }

        self.trace.hash(state);
        self.order.hash(state);
    }
}

impl<Extension> KernelDefinition<Extension>
where
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    /// Replays one complete instruction order under the same admission and budget checks as
    /// [`Self::interpret_interleavings`]. For example, pass [`KernelInterleaving::order`] from a sampled failure to
    /// reproduce it with the same definition, inputs, and checks. You can change the trace filter independently.
    ///
    /// Each entry selects the next instruction of one grid point. Every point must appear once per body instruction,
    /// after all its sequential predecessors finish. Body entry and nested bindings of extension rules count toward the
    /// replay budget but take no entries in the order. An empty grid or body requires an empty order.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Arrays in the definition's ordinary input order, followed by any scalar prefetch values.
    ///   - `options`: Grid point and replay step limits, optional numerical checks, and trace filter.
    ///   - `order`: Row-major grid point indices. Both the indices and the step positions start at zero.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for invalid inputs, failed qualification, unsupported kernels, or exceeded limits. A
    /// malformed order produces a [`KernelSchedulingError`] before replay, even if execution would fail before reaching
    /// the invalid step. Execution failures are recorded in [`KernelInterleaving::result`] alongside the attempted
    /// trace and the complete order.
    #[inline]
    pub fn interpret_interleaving(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
        order: &[usize],
    ) -> Result<KernelInterleaving, ProgramError> {
        Ok(self
            .interpret_selected_interleavings(inputs, options, InterleavingSelection::Exact(order))?
            .pop()
            .unwrap())
    }

    /// Replays every interleaving that respects program order and the grid's sequential axes. Each replay starts from
    /// the same inputs and produces a [`KernelInterleaving`] with its own result and trace.
    ///
    /// Scalar prefetch values are specialized from the inputs. The resulting kernel must have static grid extents, a
    /// flat body, [`BoundaryPolicy::InBounds`] windows and atomic updates of at most one element. Extensions must
    /// declare a positive [`KernelExtension::replay_cost`], including for failing bindings. Asynchronous extensions
    /// cannot access atomic-only read-write parameters. Qualification rejects races and uninitialized reads.
    ///
    /// Before replay, the interpreter checks the grid size, the replay step bound per interleaving, and the total
    /// number of interleavings. A grid with no points or a body with no instructions admits one empty interleaving.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Arrays in the definition's ordinary input order, followed by any scalar prefetch values.
    ///   - `options`: Grid point limit, optional replay step limit, optional NaN and infinity checks, and optional
    ///     coordinate filter applied to the trace recorded for each interleaving.
    ///   - `maximum_interleavings`: Maximum number of interleavings to replay.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] when the inputs do not match the signature of the definition, when the grid exceeds
    /// [`KernelDebugOptions::maximum_programs`] (i.e., [`KernelInterpretationError::ProgramLimit`]), when scalar
    /// prefetch specialization or qualification fails (e.g., with a [`KernelInitializationError`] for a dynamic grid
    /// extent, overlapping non-atomic parallel windows, or an uninitialized read), or with a [`KernelSchedulingError`]
    /// when the kernel is unsupported, the grid or the sequence of grid point indices exceeds the host address space,
    /// or the interleaving count or planned replay steps exceed their limits. Errors encountered during replay are
    /// recorded in the corresponding [`KernelInterleaving::result`].
    #[inline]
    pub fn interpret_interleavings(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
        maximum_interleavings: usize,
    ) -> Result<Vec<KernelInterleaving>, ProgramError> {
        self.interpret_selected_interleavings(
            inputs,
            options,
            InterleavingSelection::Exhaustive { maximum_interleavings },
        )
    }

    /// Samples `sample_count` interleavings with replacement from a deterministic stream initialized by `seed` and
    /// replays each one. The same admission, qualification, and replay step checks as [`Self::interpret_interleavings`]
    /// run even when `sample_count` is zero.
    ///
    /// Each step chooses a ready grid point in proportion to its remaining instructions plus its share of downstream
    /// sequential work. For independent chains of remaining lengths `r₁, …, rₙ`, choosing chain `i` with probability
    /// `rᵢ / ∑ⱼ rⱼ` samples uniformly from the `(∑ⱼ rⱼ)! / ∏ⱼ (rⱼ!)` possible interleavings. With multiple sequential
    /// axes, a point can depend on several predecessors. The sampler respects every such dependency, but the
    /// distribution over interleavings need not be uniform.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Arrays in the definition's ordinary input order, followed by any scalar prefetch values.
    ///   - `options`: Grid point limit, optional replay step limit, optional NaN and infinity checks, and optional
    ///     coordinate filter applied to the trace recorded for each sampled interleaving.
    ///   - `sample_count`: Number of interleavings to sample and replay.
    ///   - `seed`: Seed for deterministic selection weighted by remaining work among ready grid points at each step.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] when the inputs do not match the signature of the definition, when the grid exceeds
    /// [`KernelDebugOptions::maximum_programs`] (i.e., [`KernelInterpretationError::ProgramLimit`]), when scalar
    /// prefetch specialization or qualification fails (e.g., with a [`KernelInitializationError`] for a dynamic grid
    /// extent, overlapping non-atomic parallel windows, or an uninitialized read), or with a [`KernelSchedulingError`]
    /// when the kernel is not admitted, the grid or sample list exceeds the host address space, or its replay step
    /// count overflows or exceeds [`KernelDebugOptions::maximum_steps`]. Failures of individual sampled interleavings
    /// are returned in their [`KernelInterleaving::result`] instead.
    #[inline]
    pub fn interpret_random_interleavings(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
        sample_count: usize,
        seed: u64,
    ) -> Result<Vec<KernelInterleaving>, ProgramError> {
        self.interpret_selected_interleavings(inputs, options, InterleavingSelection::Random { sample_count, seed })
    }

    /// Qualifies this definition once and precomputes the parameter windows for each grid point. It then replays each
    /// interleaving chosen by `selection` with fresh reference storage and trace state.
    fn interpret_selected_interleavings(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
        selection: InterleavingSelection<'_>,
    ) -> Result<Vec<KernelInterleaving>, ProgramError> {
        let invocation = self.specialize_for_execution(inputs)?;
        let specialized = invocation.definition();

        let costs = specialized.scheduled_replay_costs()?;
        let grid = specialized.operation().grid();
        let extents = grid.static_extents().ok_or_else(|| {
            ProgramError::custom(KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" })
        })?;

        let points = grid.points(&extents).map_err(ProgramError::custom)?;
        if points.len() > options.maximum_programs() {
            return Err(ProgramError::custom(KernelInterpretationError::ProgramLimit {
                programs: points.len(),
                maximum: options.maximum_programs(),
            }));
        }

        let references = Rc::new(
            specialized
                .body()
                .entry_region_ref()
                .validate_kernel_initialization(specialized.operation(), options.maximum_programs())
                .map_err(ProgramError::custom)?,
        );

        let instructions = costs.len();
        let required = replay_steps(costs, points.len()).map_err(ProgramError::custom)?;
        if let Some(maximum) = options.maximum_steps()
            && required > maximum
        {
            return Err(ProgramError::custom(KernelSchedulingError::StepLimit { required, maximum }));
        }

        // Check the limits before allocating coordinates. Even an empty launch admits one interleaving. Validate a
        // supplied order in full or enumerate eagerly so exceeding the interleaving limit fails before any replay.
        // Sampling has a known count and can yield one order at a time. All strategies use the same replay loop so
        // every interleaving starts from the same inputs and uses the same parameter windows.
        let mut exact;
        let mut exhaustive;
        let mut random;
        let orders: &mut dyn Iterator<Item = Vec<usize>> = match selection {
            InterleavingSelection::Exact(order) => {
                grid.validate_interleaving(&extents, points.len(), instructions, order)
                    .map_err(ProgramError::custom)?;
                exact = std::iter::once(order.to_vec());
                &mut exact
            }
            InterleavingSelection::Exhaustive { maximum_interleavings } => {
                exhaustive = grid
                    .interleavings(&extents, points.len(), instructions, maximum_interleavings)
                    .map_err(ProgramError::custom)?
                    .into_iter();
                &mut exhaustive
            }
            InterleavingSelection::Random { sample_count, seed } => {
                // A request for no samples still has to pass qualification and the replay budget checks.
                if sample_count == 0 {
                    return Ok(Vec::new());
                }

                if Layout::array::<KernelInterleaving>(sample_count).is_err() {
                    return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                        reason: "sample counts beyond the host address space",
                    }));
                }

                random = grid
                    .random_interleavings(&extents, points.len(), instructions, sample_count, seed)
                    .map_err(ProgramError::custom)?;
                &mut random
            }
        };

        let windows = specialized.operation().prepare_scheduled_windows(points.collect())?;
        let mut interleavings = Vec::new();

        for order in orders {
            let mut trace = Vec::new();
            let result = invocation.replay_with_trace(
                options,
                Some(ScheduledReplay::new(&order, &references, &windows)),
                &mut trace,
            );

            interleavings.push(KernelInterleaving { result, trace, order });
        }

        Ok(interleavings)
    }

    /// Checks whether this specialized body can be interleaved at instruction boundaries and returns the replay step
    /// bound of each instruction in program order.
    fn scheduled_replay_costs(&self) -> Result<Vec<usize>, ProgramError> {
        let body = self.body().entry_region_ref();
        if body.instructions().iter().any(|instruction| !instruction.regions().is_empty()) {
            return Err(ProgramError::custom(KernelSchedulingError::Unsupported { reason: "attached regions" }));
        }

        if self
            .operation()
            .parameters()
            .iter()
            .any(|parameter| parameter.mapping().boundary_policy() != BoundaryPolicy::InBounds)
        {
            return Err(ProgramError::custom(KernelSchedulingError::Unsupported { reason: "masked windows" }));
        }

        let references = self.references();
        let mut costs = Vec::with_capacity(body.instructions().len());

        for (index, instruction) in body.instructions().iter().enumerate() {
            let operation = instruction.operation();
            let (cost, asynchronous) = match operation {
                // Each of these built-in instructions binds only itself in a flat body.
                KernelOperation::Portable(_)
                | KernelOperation::Call(_)
                | KernelOperation::Scratch(_)
                | KernelOperation::TileLoad(_)
                | KernelOperation::TileStore(_)
                | KernelOperation::AsyncCopy(_)
                | KernelOperation::Wait(_)
                | KernelOperation::MaskedLoad(_)
                | KernelOperation::MaskedStore(_)
                | KernelOperation::MaskedSwap(_)
                | KernelOperation::MaskedAtomicAddUpdate(_)
                | KernelOperation::WindowMask(_)
                | KernelOperation::Composite(_)
                | KernelOperation::CompositeTranspose(_) => (1, false),
                KernelOperation::Extension(_) if operation.is_exchange() => {
                    return Err(ProgramError::custom(KernelSchedulingError::Unsupported { reason: "exchange points" }));
                }
                KernelOperation::Extension(extension) => {
                    let cost = validate_extension_replay_cost(extension).map_err(ProgramError::custom)?;

                    // Qualification diagnoses invalid memory declarations before replaying any interleaving.
                    let asynchronous =
                        matches!(extension.memory_semantics(), Ok(KernelExtensionMemorySemantics::Asynchronous { .. }));

                    (cost, asynchronous)
                }
            };
            costs.push(cost);

            let effects = operation.effects();
            if asynchronous {
                // Parallel grid points can share an atomic-only parameter. If another point updates it between issue
                // and wait, the relative order of the updates depends on when the extension applies its effect.
                for (input, _) in effects.reference_accesses() {
                    let value = ValueId::new(body.id(), instruction.inputs()[input]);
                    if let Some(ReferenceRoot::RegionInput { region, input_index }) =
                        references.analysis().analysis().root_of(value)
                        && region == body.id()
                        && let Some(summary) = references.parameter(input_index)
                        && summary.access() == KernelParameterAccess::ReadWrite
                        && summary.is_atomic_only()
                    {
                        return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                            reason: "asynchronous extension atomic-only parameter accesses",
                        }));
                    }
                }
            }

            for (input, mode) in effects.reference_accesses() {
                if mode != ReferenceAccessMode::AtomicAccumulate {
                    continue;
                }

                // Tile starts are independent of the reference transforms. A scalar tile can address one element of
                // an arbitrary view even when the view itself contains many elements.
                if let KernelOperation::TileStore(store) = operation
                    && (store.block_shape().contains(&0) || store.block_shape().iter().all(|&size| size == 1))
                {
                    continue;
                }

                // An indexed update can be scalar even when its referent is an array. Definition validation already
                // recorded the transform path for each reference access.
                let r#type = body.atoms()[instruction.inputs()[input].index()].r#type();
                let ArrayIrType::Reference(reference) = r#type.as_ref() else { unreachable!() };
                let path = references.path(InstructionId::new(body.id(), index), input).unwrap();
                let view = path.output_type(reference.referent())?;
                if view.element_count()?.is_none_or(|count| count > 1) {
                    return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                        reason: "non-scalar atomic updates",
                    }));
                }
            }
        }

        Ok(costs)
    }
}

impl Grid {
    /// Checks a supplied order against the same program counts and sequential edges used during enumeration. The exact
    /// length and the upper bound on each count imply that every program finishes.
    fn validate_interleaving(
        &self,
        extents: &[usize],
        program_count: usize,
        instructions: usize,
        order: &[usize],
    ) -> Result<(), KernelSchedulingError> {
        let expected = order_steps(program_count, instructions)?;
        if order.len() != expected {
            return Err(KernelSchedulingError::OrderLength { expected, actual: order.len() });
        }

        if order.is_empty() {
            return Ok(());
        }

        let predecessors = self.predecessors(extents, program_count);
        let mut counts = vec![0; program_count];
        for (step, &program) in order.iter().enumerate() {
            if program >= program_count {
                return Err(KernelSchedulingError::ProgramOutOfBounds { step, program, programs: program_count });
            }

            if counts[program] == instructions {
                return Err(KernelSchedulingError::CompletedProgram { step, program });
            }

            if counts[program] == 0
                && let Some(&predecessor) = predecessors[program].iter().find(|&&point| counts[point] < instructions)
            {
                return Err(KernelSchedulingError::UnfinishedPredecessor { step, program, predecessor });
            }

            counts[program] += 1;
        }

        Ok(())
    }

    /// Enumerates all admitted interleavings, returning the grid point order of each one. Each order contains one
    /// row-major grid point index per body instruction step. Iterative backtracking avoids recursion proportional to
    /// kernel size. Checking immediate predecessors along sequential axes enforces the grid's full partial order.
    fn interleavings(
        &self,
        extents: &[usize],
        program_count: usize,
        instructions: usize,
        maximum: usize,
    ) -> Result<Vec<Vec<usize>>, KernelSchedulingError> {
        if maximum == 0 {
            return Err(KernelSchedulingError::InterleavingLimit { maximum });
        }

        let steps = order_steps(program_count, instructions)?;
        if steps == 0 {
            return Ok(vec![vec![]]);
        }

        let predecessors = self.predecessors(extents, program_count);

        // `counts` records how many instructions each program contributes to the current prefix in `order`.
        // `next_program` is the first candidate we have yet to try for this prefix.
        let mut counts = vec![0; program_count];
        let mut order = Vec::with_capacity(steps);
        let mut next_program = 0;
        let mut completed_orders = Vec::new();

        loop {
            if order.len() == steps {
                if completed_orders.len() == maximum {
                    return Err(KernelSchedulingError::InterleavingLimit { maximum });
                }
                completed_orders.push(order.clone());
            } else if let Some(program) = (next_program..program_count).find(|&program| {
                counts[program] < instructions
                    && predecessors[program].iter().all(|&previous| counts[previous] == instructions)
            }) {
                counts[program] += 1;
                order.push(program);
                next_program = 0;
                continue;
            }

            // On backtracking, the last choice tells us where to resume searching at the previous depth.
            let Some(program) = order.pop() else { break };
            counts[program] -= 1;
            next_program = program + 1;
        }

        Ok(completed_orders)
    }

    /// Lazily samples `sample_count` interleavings with replacement, yielding the grid point order of each one in the
    /// same format as [`Self::interleavings`]. The sampler initializes SplitMix64 with `seed` and weights each ready
    /// point by its remaining instructions and its share of downstream work. A Fenwick tree supports selection and
    /// weight updates in logarithmic time in the number of points.
    fn random_interleavings(
        &self,
        extents: &[usize],
        program_count: usize,
        instructions: usize,
        sample_count: usize,
        seed: u64,
    ) -> Result<impl Iterator<Item = Vec<usize>>, KernelSchedulingError> {
        let steps = order_steps(program_count, instructions)?;
        let predecessors = self.predecessors(extents, program_count);
        let mut dependents = vec![Vec::new(); program_count];

        for (program, previous) in predecessors.iter().enumerate() {
            for &predecessor in previous {
                dependents[predecessor].push(program);
            }
        }

        // In reverse row-major order each dependent's weight is known before its predecessors need it. Split the weight
        // equally at joins, rounding down so the total ready weight never exceeds `steps`. For independent chains the
        // resulting weights count the remaining instructions exactly.
        let mut downstream_steps = vec![0usize; program_count];
        for program in (0..program_count).rev() {
            downstream_steps[program] = dependents[program]
                .iter()
                .map(|&dependent| (instructions + downstream_steps[dependent]) / predecessors[dependent].len())
                .sum();
        }

        // Only programs without predecessors can run initially. Leave all other weights at zero so the sampler cannot
        // select a program before its last predecessor finishes.
        let initial_remaining_predecessors = predecessors.iter().map(Vec::len).collect::<Vec<_>>();
        let mut initial_fenwick = vec![0u64; program_count + 1];
        let mut initial_total_weight = 0u64;

        for (program, previous) in predecessors.iter().enumerate() {
            if previous.is_empty() {
                let weight = (instructions + downstream_steps[program]) as u64;
                initial_fenwick[program + 1] = weight;
                initial_total_weight += weight;
            }
        }

        // Build the one-based Fenwick tree in linear time. Each node precedes its parent, so its range sum is complete
        // by the time we add it to the parent.
        for index in 1..=program_count {
            let parent = index + index.isolate_lowest_one();
            if parent <= program_count {
                initial_fenwick[parent] += initial_fenwick[index];
            }
        }

        // Reset the schedule for each sample, but advance a single random stream across samples. Resetting the seed as
        // well would produce the same interleaving every time.
        let mut state = seed;
        Ok((0..sample_count).map(move |_| {
            let mut counts = vec![0; program_count];
            let mut remaining_predecessors = initial_remaining_predecessors.clone();
            let mut fenwick = initial_fenwick.clone();
            let mut total_weight = initial_total_weight;
            let mut order = Vec::with_capacity(steps);

            for _ in 0..steps {
                // Use binary lifting to skip the longest prefix whose weight is at most the sampled target. Each
                // skipped range reduces the target by its weight. The number of programs skipped is the zero-based
                // index of the selected program, even though the tree uses one-based indices.
                let mut target = sample_weight(&mut state, total_weight);
                let mut index = 0usize;
                let mut bit = program_count.isolate_highest_one();

                while bit != 0 {
                    let next = index + bit;
                    if next <= program_count && fenwick[next] <= target {
                        target -= fenwick[next];
                        index = next;
                    }
                    bit >>= 1;
                }

                let program = index;
                order.push(program);
                counts[program] += 1;

                // Each instruction consumes one unit of weight. A finished program can no longer be selected, so its
                // last instruction also removes its entire share of downstream work.
                let finished = counts[program] == instructions;
                let removed = if finished { 1 + downstream_steps[program] as u64 } else { 1 };
                let mut cursor = program + 1;
                while cursor <= program_count {
                    fenwick[cursor] -= removed;
                    cursor += cursor.isolate_lowest_one();
                }

                total_weight -= removed;
                if finished {
                    // At a join, only the last predecessor to finish makes the dependent ready. Add its full weight
                    // once, including any remainder lost when splitting its work among predecessors.
                    for &dependent in &dependents[program] {
                        remaining_predecessors[dependent] -= 1;
                        if remaining_predecessors[dependent] == 0 {
                            let added = (instructions + downstream_steps[dependent]) as u64;
                            let mut cursor = dependent + 1;
                            while cursor <= program_count {
                                fenwick[cursor] += added;
                                cursor += cursor.isolate_lowest_one();
                            }
                            total_weight += added;
                        }
                    }
                }
            }

            order
        }))
    }

    /// Returns the immediate sequential predecessors of the `program_count` row-major points in the validated grid.
    /// Dividing by the stride and taking the remainder modulo the extent recovers this axis's coordinate.
    fn predecessors(&self, extents: &[usize], program_count: usize) -> Vec<Vec<usize>> {
        let mut predecessors = vec![Vec::new(); program_count];
        let mut stride = 1;

        for (axis, &extent) in self.axes().iter().zip(extents).rev() {
            if axis.execution() == GridExecution::Sequential {
                for (program, previous) in predecessors.iter_mut().enumerate() {
                    if !(program / stride).is_multiple_of(extent) {
                        previous.push(program - stride);
                    }
                }
            }
            stride *= extent;
        }
        predecessors
    }
}

/// Strategy used by [`KernelDefinition`] to select interleavings after qualification.
#[derive(Copy, Clone, Debug)]
enum InterleavingSelection<'o> {
    /// Replays exactly one caller-supplied instruction order.
    Exact(&'o [usize]),

    /// Enumerates all admitted interleavings or fails if their count exceeds `maximum_interleavings`.
    Exhaustive {
        /// Maximum number of interleavings allowed before returning [`KernelSchedulingError::InterleavingLimit`].
        maximum_interleavings: usize,
    },

    /// Samples interleavings with replacement from a deterministic stream initialized by `seed`.
    Random {
        /// Number of interleavings to sample.
        sample_count: usize,

        /// Seed initializing the deterministic sampler.
        seed: u64,
    },
}

/// Checks the replay cost of an extension, whether it appears in the scheduled body or a rule binds it at runtime.
pub(crate) fn validate_extension_replay_cost(extension: &impl KernelExtension) -> Result<usize, KernelSchedulingError> {
    match extension.replay_cost() {
        None => Err(KernelSchedulingError::Unsupported { reason: "extension operations of unknown replay cost" }),
        Some(0) => {
            Err(KernelSchedulingError::Unsupported { reason: "extension operations without a positive replay cost" })
        }
        Some(cost) => Ok(cost),
    }
}

/// Returns the length of the grid point order for one interleaving. Checks the layouts of the order and the per-point
/// coordinate and predecessor tables before allocating any of them.
fn order_steps(points: usize, instructions: usize) -> Result<usize, KernelSchedulingError> {
    if Layout::array::<Vec<usize>>(points).is_err() {
        return Err(KernelSchedulingError::Unsupported { reason: "grids beyond the host address space" });
    }

    let steps = points.checked_mul(instructions).ok_or(KernelSchedulingError::StepCountOverflow)?;
    Layout::array::<usize>(steps).map_err(|_| KernelSchedulingError::StepCountOverflow)?;
    Ok(steps)
}

/// Draws a uniformly distributed weight in `0..total` from a SplitMix64 stream. Rejecting the first `2⁶⁴ % total`
/// values leaves a multiple of the positive ready weight and avoids modulo bias.
fn sample_weight(state: &mut u64, total: u64) -> u64 {
    // For positive `total`, wrapping negation gives `2⁶⁴ - total`, which has the same remainder modulo `total` as `2⁶⁴`
    // and fits in a `u64`.
    let threshold = total.wrapping_neg() % total;
    loop {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = *state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;

        if value >= threshold {
            return value % total;
        }
    }
}

/// Bounds the replay steps for one interleaving by charging each grid point one body entry plus the positive replay
/// costs of its instructions. A grid without points takes no steps even when the per-point cost would overflow.
fn replay_steps(costs: impl IntoIterator<Item = usize>, points: usize) -> Result<usize, KernelSchedulingError> {
    // Validate every declared cost even for an empty grid. Defer reporting overflow until we know that at least one
    // grid point will actually incur the per-point cost.
    let mut steps_per_point = Some(1usize);

    for cost in costs {
        if cost == 0 {
            return Err(KernelSchedulingError::Unsupported {
                reason: "extension operations without a positive replay cost",
            });
        }
        steps_per_point = steps_per_point.and_then(|steps| steps.checked_add(cost));
    }

    if points == 0 {
        return Ok(0);
    }

    steps_per_point
        .and_then(|steps| steps.checked_mul(points))
        .ok_or(KernelSchedulingError::StepCountOverflow)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::{BTreeSet, HashMap};

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayIrOperation, ArrayOperation, ArrayReference, ArrayReferenceTransform, ArrayReferenceTransformIndex,
        ArrayType, AttachedRegions, CompareOperation, ComparisonDirection, ConditionOperation, Context, DataType,
        DimensionBounds, DimensionToScalarOperation, DimensionType, DimensionValue, DynamicReshapeOperation,
        EffectClass, EffectClasses, Effects, InterpretationDriver, LogicalMesh, MeshAxis, MeshAxisType, Placeholder,
        ProgramBuilder, Provenance, REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME, REFERENCE_READ_OPERATION_NAME,
        REFERENCE_WRITE_OPERATION_NAME, ReferenceAccessDescriptor, ReferenceAccessOperation, ReferenceAtomicAddUpdate,
        ReferenceAtomicAddUpdateOperation, ReferenceEffect, ReferenceRead, ReferenceReadOperation, ReferenceType,
        ReferenceWrite, ReferenceWriteOperation, RegionInterface, SUB_OPERATION_NAME, SelectOperation, Sharding,
        SubOperation, TypeError,
    };

    use crate::authoring::{MappingExpression, ParameterWindow};
    use crate::calls::{KernelCallOperation, KernelParameter};
    use crate::grids::GridAxis;
    use crate::indexing::TileStoreOperation;
    use crate::memory::{
        AsyncCopyOperation, MaskedAtomicAddUpdateOperation, SCRATCH_OPERATION_NAME, ScratchOperation, WaitOperation,
    };
    use crate::operations::tests::TestExtension;
    use crate::operations::{KernelExtensionCompletionProtocol, NoKernelExtension};

    use super::*;

    /// Values of the kernel bodies used in these tests.
    type TestValue = ArrayIrValue<Array>;

    /// Builds kernel bodies with optional test extensions.
    type TestBuilder<Extension = NoKernelExtension> = ProgramBuilder<TestValue, KernelOperation<Extension>>;

    /// Eager context in which the test extensions bind operations during replay.
    type TestEagerContext<Extension> = EagerContext<TestValue, KernelOperation<Extension>>;

    /// Exercises the scheduler's parameter access checks at admission and during dynamic binding.
    #[derive(Copy, Clone, Debug)]
    enum SchedulingAccessExtension {
        /// Binds a portable atomic update of a two-element private vector.
        DynamicVectorAtomic,

        /// Starts a copy from input `0` to input `1`.
        Copy,

        /// Starts an asynchronous accumulation of five into the scalar reference at input `0`.
        AtomicStart,

        /// Binds an atomic start and its matching wait inside one synchronous instruction.
        DynamicAtomic,

        /// Completes the token at input `0`.
        Wait,
    }

    impl Operation for SchedulingAccessExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::DynamicVectorAtomic => "test_dynamic_vector_atomic",
                Self::Copy => "test_async_parameter_copy",
                Self::AtomicStart => "test_async_parameter_atomic_start",
                Self::DynamicAtomic => "test_async_parameter_dynamic_atomic",
                Self::Wait => "test_async_parameter_wait",
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = (input_types, region_interfaces);
            match self {
                Self::Copy | Self::AtomicStart => {
                    Ok(vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)))])
                }
                Self::DynamicVectorAtomic | Self::DynamicAtomic | Self::Wait => Ok(vec![]),
            }
        }

        fn effects(&self) -> Cow<'_, Effects> {
            let effects = match self {
                Self::DynamicVectorAtomic => {
                    // Retain the wrapper even though it has no inputs or outputs.
                    return Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)));
                }
                Self::Copy => vec![
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Write },
                    ReferenceEffect::Allocate { output_index: 0 },
                ],
                Self::AtomicStart => vec![
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::AtomicAccumulate },
                    ReferenceEffect::Allocate { output_index: 0 },
                ],
                Self::DynamicAtomic => {
                    vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::AtomicAccumulate }]
                }
                Self::Wait => vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }],
            };
            Cow::Owned(Effects::new(EffectClasses::NONE, effects).unwrap())
        }
    }

    impl ReferenceAccessOperation for SchedulingAccessExtension {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            match self {
                Self::DynamicVectorAtomic => 0,
                Self::Copy => 2,
                Self::AtomicStart | Self::DynamicAtomic | Self::Wait => 1,
            }
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
            let count = self.base_input_count();
            (input_index < count).then(|| ReferenceAccessDescriptor::new(&[], count..count))
        }

        fn with_reference_access_transforms(
            &self,
            input_index: usize,
            transforms: Vec<ArrayReferenceTransform>,
        ) -> Result<Self, ProgramError> {
            let _ = (input_index, transforms);
            Err(ProgramError::UnsupportedOperation { message: "test extension has no reference transforms".to_owned() })
        }
    }

    impl KernelExtension for SchedulingAccessExtension {
        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            let protocol = KernelExtensionCompletionProtocol::new("test.async_parameter");
            Ok(match self {
                Self::DynamicVectorAtomic | Self::DynamicAtomic => KernelExtensionMemorySemantics::Synchronous,
                Self::Copy | Self::AtomicStart => {
                    KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol }
                }
                Self::Wait => KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol },
            })
        }

        fn replay_cost(&self) -> Option<usize> {
            // Count the wrapper itself and every binding it makes on the successful path.
            Some(match self {
                Self::DynamicVectorAtomic => 2,
                Self::Copy | Self::AtomicStart | Self::Wait => 1,
                Self::DynamicAtomic => 3,
            })
        }
    }

    impl InterpretableOperation<TestEagerContext<Self>> for SchedulingAccessExtension {
        fn interpret<D: InterpretationDriver<TestEagerContext<Self>>>(
            &self,
            context: &TestEagerContext<Self>,
            driver: &D,
            inputs: &[TestValue],
        ) -> Result<Vec<TestValue>, ProgramError> {
            match self {
                Self::DynamicVectorAtomic => {
                    let target = TestValue::Reference(ArrayReference::new(Array::vector(vec![0.0f32, 0.0])?));
                    let update = TestValue::Array(Array::vector(vec![1.0f32, 1.0])?);
                    return driver.bind(
                        context,
                        ReferenceAtomicAddUpdateOperation::new().into(),
                        AttachedRegions::Empty,
                        &[target, update],
                    );
                }
                Self::Copy => {
                    let [TestValue::Reference(source), TestValue::Reference(destination)] = inputs else {
                        unreachable!()
                    };

                    destination.write(source.read()?)?;
                }
                Self::AtomicStart => {
                    let [TestValue::Reference(destination)] = inputs else { unreachable!() };
                    let current = destination.read()?.elements::<i32>()?[0];
                    destination.write(Array::scalar(current + 5)?)?;
                }
                Self::DynamicAtomic => {
                    let token = driver
                        .bind(context, KernelOperation::Extension(Self::AtomicStart), AttachedRegions::Empty, inputs)?
                        .remove(0);
                    return driver.bind(
                        context,
                        KernelOperation::Extension(Self::Wait),
                        AttachedRegions::Empty,
                        &[token],
                    );
                }
                Self::Wait => {
                    let [TestValue::Reference(token)] = inputs else { unreachable!() };
                    token.freeze()?;
                    return Ok(vec![]);
                }
            }

            let token = ArrayReference::new(Array::new(ArrayType::scalar(DataType::Token), vec![])?);
            Ok(vec![TestValue::Reference(token)])
        }
    }

    /// Synchronous extensions with a configurable upper bound on the steps taken by a binding.
    #[derive(Clone, Debug)]
    enum CostExtension {
        /// Has no inputs or outputs. Unordered I/O keeps the operation in the simplified body.
        Fixed(usize),

        /// Returns a zero input unchanged and binds two diagnostic subtractions before failing on a non-zero input.
        Diagnose(usize),
    }

    impl Operation for CostExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::Fixed(_) => "test_fixed_cost",
                Self::Diagnose(_) => "test_diagnosing",
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = region_interfaces;
            Ok(match self {
                Self::Fixed(_) => vec![],
                Self::Diagnose(_) => input_types.to_vec(),
            })
        }

        fn effects(&self) -> Cow<'_, Effects> {
            match self {
                Self::Fixed(_) => Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo))),
                Self::Diagnose(_) => Cow::Borrowed(Effects::empty()),
            }
        }
    }

    impl ReferenceAccessOperation for CostExtension {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            0
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
            let _ = input_index;
            None
        }

        fn with_reference_access_transforms(
            &self,
            input_index: usize,
            transforms: Vec<ArrayReferenceTransform>,
        ) -> Result<Self, ProgramError> {
            let _ = (input_index, transforms);
            Err(ProgramError::UnsupportedOperation { message: "test extension has no reference accesses".to_owned() })
        }
    }

    impl KernelExtension for CostExtension {
        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            Ok(KernelExtensionMemorySemantics::Synchronous)
        }

        fn replay_cost(&self) -> Option<usize> {
            match self {
                Self::Fixed(cost) | Self::Diagnose(cost) => Some(*cost),
            }
        }
    }

    impl InterpretableOperation<TestEagerContext<Self>> for CostExtension {
        fn interpret<D: InterpretationDriver<TestEagerContext<Self>>>(
            &self,
            context: &TestEagerContext<Self>,
            driver: &D,
            inputs: &[TestValue],
        ) -> Result<Vec<TestValue>, ProgramError> {
            if let Self::Fixed(_) = self {
                return Ok(vec![]);
            }
            let [TestValue::Array(input)] = inputs else { unreachable!() };
            if input.elements::<i32>()?[0] == 0 {
                return Ok(inputs.to_vec());
            }

            for _ in 0..2 {
                let operation =
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Sub(SubOperation::new())));
                driver.bind(context, operation, AttachedRegions::Empty, &[inputs[0].clone(), inputs[0].clone()])?;
            }
            Err(ProgramError::UnsupportedOperation { message: "non-zero diagnosing input".to_owned() })
        }
    }

    /// Builds a kernel with no parameters or instructions so only grid point entries consume steps.
    fn empty_definition(grid: Grid) -> KernelDefinition {
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        KernelDefinition::trace(call, |_| Ok(())).unwrap()
    }

    /// Each program adds a large value with sign determined by its last coordinate, then adds one. Rounding absorbs
    /// unit updates that precede cancellation of the large values.
    fn atomic_definition(axes: Vec<GridAxis>) -> KernelDefinition {
        let call = KernelCallOperation::from_windows(
            Grid::new(axes).unwrap(),
            vec![(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let zero = context.lift(TestValue::Dimension(DimensionValue::constant(0)?))?;
            let first = context
                .bind(
                    ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                    vec![],
                    &[coordinates.last().unwrap().clone(), zero],
                )?
                .remove(0);

            let positive = context.lift(TestValue::Array(Array::scalar(1e20f32)?))?;
            let negative = context.lift(TestValue::Array(Array::scalar(-1e20f32)?))?;
            let update = context
                .bind(
                    ArrayIrOperation::Array(ArrayOperation::Select(SelectOperation::new())),
                    vec![],
                    &[first, positive, negative],
                )?
                .remove(0);
            references[0].atomic_add_update(&update)?;
            let one = context.lift(TestValue::Array(Array::scalar(1.0f32)?))?;
            references[0].atomic_add_update(&one)
        })
        .unwrap()
    }

    /// Replays the only interleaving of two sequential programs, retaining the trace for the accessor tests.
    fn sequential_interleaving() -> KernelInterleaving {
        let definition = atomic_definition(vec![GridAxis::sequential(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 1).unwrap().remove(0)
    }

    /// Two unordered programs write the same scalar without an atomic operation.
    fn racing_definition() -> KernelDefinition {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let one = references[0].context().lift(TestValue::Array(Array::scalar(1i32)?))?;
            references[0].write(&one)
        })
        .unwrap()
    }

    /// A single program with one scalar output and no ordinary inputs.
    fn scalar_output_call() -> KernelCallOperation {
        KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap()
    }

    /// Both programs see the whole vector but each atomic update selects just one element. A dynamic index uses the
    /// executing program's coordinate.
    fn indexed_atomic_definition(index: ArrayReferenceTransformIndex) -> KernelDefinition {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [2]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let update = context.lift(TestValue::Array(Array::scalar(1.0f32)?))?;
            let mut inputs = vec![references[0].clone(), update];
            if index == ArrayReferenceTransformIndex::Dynamic {
                inputs.push(context.bind(DimensionToScalarOperation, vec![], &coordinates)?.remove(0));
            }
            let transform = ArrayReferenceTransform::Index { axis: 0, index };
            let operation = ReferenceAtomicAddUpdateOperation::new().with_transforms(vec![transform]);
            context.bind(operation, vec![], &inputs)?;
            Ok(())
        })
        .unwrap()
    }

    /// Two parallel programs each add `update` once to the same scalar.
    fn constant_atomic_definition(update: f32, boundary: BoundaryPolicy) -> KernelDefinition {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::scalar(DataType::F32),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::BlockIndices { block_shape: vec![], boundary, indices: vec![] },
            )],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(TestValue::Array(Array::scalar(update)?))?;
            references[0].atomic_add_update(&value)
        })
        .unwrap()
    }

    /// Checks every interleaving of two parallel copies, including that each wait sees only its own pending token.
    fn assert_parallel_copy_orders(
        definition: &KernelDefinition<SchedulingAccessExtension>,
        input: Array,
        outputs: Vec<Array>,
        operations: &[&str],
        interleaving_count: usize,
    ) {
        let expected = Ok(outputs);
        assert_eq!(definition.interpret(vec![input.clone()], 2), expected);

        let executions = definition
            .interpret_interleavings(vec![input], &KernelDebugOptions::new(), interleaving_count)
            .unwrap();
        assert_eq!(executions.len(), interleaving_count);
        assert!(executions.windows(2).all(|pair| pair[0].order() < pair[1].order()));

        for execution in &executions {
            assert_eq!(execution.result(), &expected);
            assert_eq!(execution.order().len(), 2 * operations.len());
            assert_eq!(execution.trace().len(), execution.order().len());

            let mut positions = [0; 2];
            for (&point, entry) in execution.order().iter().zip(execution.trace()) {
                assert_eq!(entry.coordinate(), &[point]);
                assert_eq!(entry.operation(), operations[positions[point]]);

                positions[point] += 1;
                if entry.operation() == SchedulingAccessExtension::Wait.name() {
                    let [access] = entry.accesses() else { panic!("expected one token access") };
                    assert_eq!(access.mode(), ReferenceAccessMode::Consume);
                    assert_eq!(entry.pending_copies(), &[access.root()]);
                } else {
                    assert!(entry.pending_copies().is_empty());
                }
            }

            assert_eq!(positions, [operations.len(); 2]);
        }
    }

    /// Stages a scalar asynchronous accumulation, optionally starting with a write that makes the parameter mutable.
    /// When `dynamic` is true a single synchronous instruction binds the start and wait through its driver.
    fn atomic_extension_definition(
        grid: Grid,
        initial_write: Option<i32>,
        dynamic: bool,
    ) -> KernelDefinition<SchedulingAccessExtension> {
        let call = KernelCallOperation::from_windows(
            grid,
            vec![(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            if let Some(value) = initial_write {
                references[0].write(&context.lift(TestValue::Array(Array::scalar(value)?))?)?;
            }
            if dynamic {
                let operation = KernelOperation::Extension(SchedulingAccessExtension::DynamicAtomic);
                context.bind(operation, vec![], &references)?;
            } else {
                let start = KernelOperation::Extension(SchedulingAccessExtension::AtomicStart);

                let wait = KernelOperation::Extension(SchedulingAccessExtension::Wait);
                let token = context.bind(start, vec![], &references)?.remove(0);
                context.bind(wait, vec![], &[token])?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Runs one scalar extension between a read and a write at the single point of a rank-zero grid.
    fn scalar_extension_definition<Extension: KernelExtension>(
        data_type: DataType,
        extension: Extension,
    ) -> KernelDefinition<Extension> {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(data_type), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(data_type), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::<Extension>::trace(call, |(references, _)| {
            let input = references[0].read()?;
            let operation = KernelOperation::Extension(extension);
            let output = references[0].context().bind(operation, vec![], &[input])?.remove(0);
            references[1].write(&output)
        })
        .unwrap()
    }

    /// Builds a body with a single effectful extension and no parameters. Only the grid determines how often it runs.
    fn effect_extension_definition<Extension: KernelExtension>(
        grid: Grid,
        extension: Extension,
    ) -> KernelDefinition<Extension> {
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let mut builder = TestBuilder::<Extension>::new();
        for coordinate in call.coordinate_types() {
            builder.add_input(coordinate.clone().into());
        }
        builder.add_instruction(KernelOperation::Extension(extension), vec![], vec![], None).unwrap();
        let inputs = vec![Placeholder; call.coordinate_types().len()];
        KernelDefinition::new(call, builder.build(vec![], inputs, vec![]).unwrap()).unwrap()
    }

    /// Places the same zero-cost declaration on a rank-zero grid with one point and on a grid with no points.
    fn zero_cost_definitions() -> [KernelDefinition<CostExtension>; 2] {
        [Grid::empty(), Grid::new(vec![GridAxis::parallel(0)]).unwrap()]
            .map(|grid| effect_extension_definition(grid, CostExtension::Fixed(0)))
    }

    /// Step budgets that must all reject an unknown or zero cost during admission.
    fn extension_step_budgets() -> [KernelDebugOptions; 4] {
        [
            KernelDebugOptions::new().with_maximum_steps(0),
            KernelDebugOptions::new().with_maximum_steps(1),
            KernelDebugOptions::new().with_maximum_steps(usize::MAX),
            KernelDebugOptions::new().without_maximum_steps(),
        ]
    }

    /// Checks the sole interleaving's three grid point indices and attempted bindings, including nested diagnostics.
    fn assert_scalar_extension_order(
        interleavings: &[KernelInterleaving],
        result: Result<Vec<Array>, ProgramError>,
        operations: &[&str],
    ) {
        assert_eq!(interleavings.len(), 1);

        let execution = &interleavings[0];
        assert_eq!(execution.order(), &[0, 0, 0]);
        assert_eq!(execution.result(), &result);
        assert_eq!(execution.trace().iter().map(KernelTraceEntry::operation).collect::<Vec<_>>(), operations);
    }

    #[test]
    fn test_kernel_scheduling_error_display() {
        assert_eq!(
            KernelSchedulingError::Unsupported { reason: "masked windows" }.to_string(),
            "kernel interleaving exploration does not support masked windows",
        );
        assert_eq!(
            KernelSchedulingError::InterleavingLimit { maximum: 3 }.to_string(),
            "kernel interleaving count exceeds the limit 3",
        );
        assert_eq!(
            KernelSchedulingError::StepCountOverflow.to_string(),
            "kernel interleaving step count exceeds the host index range",
        );
        assert_eq!(
            KernelSchedulingError::StepLimit { required: 10, maximum: 9 }.to_string(),
            "kernel interleaving requires 10 replay steps, exceeding the limit 9",
        );
        assert_eq!(
            KernelSchedulingError::OrderLength { expected: 8, actual: 7 }.to_string(),
            "kernel interleaving order has 7 entries, expected 8",
        );
        assert_eq!(
            KernelSchedulingError::ProgramOutOfBounds { step: 1, program: 2, programs: 2 }.to_string(),
            "kernel interleaving step 1 selects program 2 outside the grid of 2 programs",
        );
        assert_eq!(
            KernelSchedulingError::CompletedProgram { step: 4, program: 0 }.to_string(),
            "kernel interleaving step 4 selects completed program 0",
        );
        assert_eq!(
            KernelSchedulingError::UnfinishedPredecessor { step: 3, program: 1, predecessor: 0 }.to_string(),
            "kernel interleaving step 3 starts program 1 before predecessor 0 finishes",
        );
    }

    #[test]
    fn test_kernel_scheduling_error_debug_equality_and_hash() {
        let unsupported = KernelSchedulingError::Unsupported { reason: "masked windows" };
        let other_unsupported = KernelSchedulingError::Unsupported { reason: "attached regions" };
        let interleaving_limit = KernelSchedulingError::InterleavingLimit { maximum: 3 };
        let overflow = KernelSchedulingError::StepCountOverflow;
        let step_limit = KernelSchedulingError::StepLimit { required: 10, maximum: 9 };
        let length = KernelSchedulingError::OrderLength { expected: 8, actual: 7 };
        let outside = KernelSchedulingError::ProgramOutOfBounds { step: 1, program: 2, programs: 2 };
        let completed = KernelSchedulingError::CompletedProgram { step: 4, program: 0 };
        let unfinished = KernelSchedulingError::UnfinishedPredecessor { step: 3, program: 1, predecessor: 0 };

        assert_eq!(format!("{unsupported:?}"), "Unsupported { reason: \"masked windows\" }");
        assert_eq!(format!("{interleaving_limit:?}"), "InterleavingLimit { maximum: 3 }");
        assert_eq!(format!("{overflow:?}"), "StepCountOverflow");
        assert_eq!(format!("{step_limit:?}"), "StepLimit { required: 10, maximum: 9 }");
        assert_eq!(format!("{length:?}"), "OrderLength { expected: 8, actual: 7 }");
        assert_eq!(format!("{outside:?}"), "ProgramOutOfBounds { step: 1, program: 2, programs: 2 }");
        assert_eq!(format!("{completed:?}"), "CompletedProgram { step: 4, program: 0 }");
        assert_eq!(format!("{unfinished:?}"), "UnfinishedPredecessor { step: 3, program: 1, predecessor: 0 }");

        assert_eq!(unsupported, unsupported.clone());
        assert_ne!(unsupported, other_unsupported);
        assert_ne!(unsupported, interleaving_limit);
        assert_ne!(interleaving_limit, overflow);
        assert_ne!(overflow, step_limit);

        let labels = HashMap::from([
            (unsupported.clone(), "unsupported"),
            (interleaving_limit.clone(), "interleaving_limit"),
            (overflow.clone(), "overflow"),
            (step_limit.clone(), "step_limit"),
            (length.clone(), "length"),
            (outside.clone(), "outside"),
            (completed.clone(), "completed"),
            (unfinished.clone(), "unfinished"),
        ]);

        assert_eq!(labels.get(&unsupported), Some(&"unsupported"));
        assert_eq!(labels.get(&other_unsupported), None);
        assert_eq!(labels.get(&interleaving_limit), Some(&"interleaving_limit"));
        assert_eq!(labels.get(&overflow), Some(&"overflow"));
        assert_eq!(labels.get(&step_limit), Some(&"step_limit"));
        assert_eq!(labels.get(&length), Some(&"length"));
        assert_eq!(labels.get(&outside), Some(&"outside"));
        assert_eq!(labels.get(&completed), Some(&"completed"));
        assert_eq!(labels.get(&unfinished), Some(&"unfinished"));
    }

    #[test]
    fn test_kernel_interleaving_result() {
        assert_eq!(sequential_interleaving().result(), &Ok(vec![Array::scalar(1.0f32).unwrap()]));
    }

    #[test]
    fn test_kernel_interleaving_trace() {
        let execution = sequential_interleaving();
        assert_eq!(
            execution.trace().iter().map(KernelTraceEntry::coordinate).collect::<Vec<_>>(),
            vec![&[0], &[0], &[0], &[0], &[1], &[1], &[1], &[1]],
        );
    }

    #[test]
    fn test_kernel_interleaving_order() {
        assert_eq!(sequential_interleaving().order(), &[0, 0, 0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn test_kernel_interleaving_into_result() {
        assert_eq!(sequential_interleaving().into_result(), Ok(vec![Array::scalar(1.0f32).unwrap()]));
        let error = ProgramError::UnsupportedOperation { message: "failed".to_owned() };
        let failed = KernelInterleaving { result: Err(error.clone()), trace: vec![], order: vec![0] };
        assert_eq!(failed.into_result(), Err(error));
    }

    #[test]
    fn test_kernel_interleaving_into_trace() {
        let execution = sequential_interleaving();
        assert_eq!(execution.clone().into_trace(), execution.trace);
    }

    #[test]
    fn test_kernel_interleaving_into_parts() {
        let execution = sequential_interleaving();
        assert_eq!(execution.clone().into_parts(), (execution.result, execution.trace, execution.order));
    }

    #[test]
    fn test_kernel_interleaving_debug_equality_and_hash() {
        let empty = KernelInterleaving { result: Ok(vec![]), trace: vec![], order: vec![] };
        assert_eq!(format!("{empty:?}"), "KernelInterleaving { result: Ok([]), trace: [], order: [] }");

        let execution = sequential_interleaving();
        let untraced = KernelInterleaving { trace: vec![], ..execution.clone() };
        let reordered = KernelInterleaving { order: vec![0, 1, 0, 1, 0, 1, 0, 1], ..untraced.clone() };
        let failed = KernelInterleaving {
            result: Err(ProgramError::UnsupportedOperation { message: "failed".to_owned() }),
            ..empty.clone()
        };
        let other_failure = KernelInterleaving {
            result: Err(ProgramError::UnsupportedOperation { message: "other failure".to_owned() }),
            ..empty.clone()
        };

        assert_eq!(execution, execution.clone());
        assert_ne!(execution, untraced);
        assert_ne!(untraced, reordered);
        assert_ne!(empty, failed);
        assert_ne!(failed, other_failure);

        let labels = HashMap::from([(execution.clone(), "success"), (failed.clone(), "failure")]);
        assert_eq!(labels.get(&execution), Some(&"success"));
        assert_eq!(labels.get(&failed), Some(&"failure"));
        assert_eq!(labels.get(&untraced), None);
        assert_eq!(labels.get(&other_failure), None);
    }

    #[test]
    fn test_kernel_interleaving_literal_identity() {
        // Successful results use bitwise identity for each output, including signed zeros and NaN payloads.
        let nan = Array::scalar(f32::from_bits(0x7fc0_0001)).unwrap();
        let other_nan = Array::scalar(f32::from_bits(0x7fc0_0002)).unwrap();
        let positive = Array::scalar(0.0f32).unwrap();
        let negative = Array::scalar(-0.0f32).unwrap();
        let execution =
            KernelInterleaving { result: Ok(vec![nan.clone(), positive.clone()]), trace: vec![], order: vec![0] };
        let shorter = KernelInterleaving { result: Ok(vec![nan.clone()]), ..execution.clone() };
        let signed = KernelInterleaving { result: Ok(vec![nan, negative]), ..execution.clone() };
        let payload = KernelInterleaving { result: Ok(vec![other_nan, positive]), ..execution.clone() };

        assert_eq!(execution, execution.clone());
        assert_ne!(execution, shorter);
        assert_ne!(execution, signed);
        assert_ne!(execution, payload);

        let labels = HashMap::from([(execution.clone(), "positive"), (signed.clone(), "negative")]);
        assert_eq!(labels.get(&execution), Some(&"positive"));
        assert_eq!(labels.get(&signed), Some(&"negative"));
        assert_eq!(labels.get(&payload), None);
    }

    #[test]
    fn test_kernel_definition_interpret_interleaving() {
        let definition = atomic_definition(vec![GridAxis::parallel(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new().with_maximum_programs(2).with_maximum_steps(10);
        let order = [0, 0, 0, 1, 1, 1, 0, 1];
        let execution = definition.interpret_interleaving(vec![input.clone()], &options, &order).unwrap();
        assert_eq!(execution.order(), &order);
        assert_eq!(execution.result(), &Ok(vec![Array::scalar(2.0f32).unwrap()]));

        for sample in definition.interpret_random_interleavings(vec![input.clone()], &options, 4, 42).unwrap() {
            assert_eq!(definition.interpret_interleaving(vec![input.clone()], &options, sample.order()), Ok(sample));
        }
        assert_eq!(input, Array::scalar(0.0f32).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_interleaving_partial_order() {
        // Programs 1 and 2 can overlap after 0 completes. Both must finish before 3 starts.
        let definition = atomic_definition(vec![GridAxis::sequential(2), GridAxis::sequential(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new();
        let replay = |order: &[usize]| definition.interpret_interleaving(vec![input.clone()], &options, order);
        let order = [0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1, 3, 3, 3, 3];
        assert_eq!(replay(&order).unwrap().order(), &order);

        for (first, last) in [(1, 2), (2, 1)] {
            let invalid = [0, 0, 0, 0, first, first, first, first, last, last, last, 3, last, 3, 3, 3];
            assert_eq!(
                replay(&invalid),
                Err(ProgramError::custom(KernelSchedulingError::UnfinishedPredecessor {
                    step: 11,
                    program: 3,
                    predecessor: last,
                })),
            );
        }
    }

    #[test]
    fn test_kernel_definition_interpret_interleaving_invalid_order() {
        let definition = atomic_definition(vec![GridAxis::parallel(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new();
        let replay = |order: &[usize]| definition.interpret_interleaving(vec![input.clone()], &options, order);

        for actual in [7, 9] {
            assert_eq!(
                replay(&vec![0; actual]),
                Err(ProgramError::custom(KernelSchedulingError::OrderLength { expected: 8, actual })),
            );
        }

        assert_eq!(
            replay(&[0, 0, 0, 0, 1, 1, 1, usize::MAX]),
            Err(ProgramError::custom(KernelSchedulingError::ProgramOutOfBounds {
                step: 7,
                program: usize::MAX,
                programs: 2,
            })),
        );
        assert_eq!(
            replay(&[0, 0, 0, 0, 0, 1, 1, 1]),
            Err(ProgramError::custom(KernelSchedulingError::CompletedProgram { step: 4, program: 0 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleaving_admission() {
        let definition = atomic_definition(vec![GridAxis::parallel(2)]);
        let options = KernelDebugOptions::new();
        let order = [0, 0, 0, 0, 1, 1, 1, 1];

        for inputs in [vec![], vec![Array::scalar(0i32).unwrap()]] {
            assert_eq!(
                definition.interpret_interleaving(inputs, &options, &order),
                Err(ProgramError::Type(TypeError::invalid(
                    "`kernel_call` input types do not match its logical signature"
                ))),
            );
        }

        assert_eq!(
            racing_definition().interpret_interleaving(vec![Array::scalar(0i32).unwrap()], &options, &[0, 1]),
            Err(ProgramError::custom(KernelInitializationError::OverlappingWindows { parameter: 0 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleaving_limits() {
        let definition = atomic_definition(vec![GridAxis::parallel(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new();
        let order = [0, 0, 0, 0, 1, 1, 1, 1];

        assert_eq!(
            definition.interpret_interleaving(vec![input.clone()], &options.clone().with_maximum_programs(1), &order),
            Err(ProgramError::custom(KernelInterpretationError::ProgramLimit { programs: 2, maximum: 1 })),
        );
        assert_eq!(
            definition.interpret_interleaving(vec![input], &options.with_maximum_steps(9), &order),
            Err(ProgramError::custom(KernelSchedulingError::StepLimit { required: 10, maximum: 9 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleaving_empty_order() {
        let body = empty_definition(Grid::new(vec![GridAxis::parallel(2)]).unwrap());
        let grid =
            effect_extension_definition(Grid::new(vec![GridAxis::parallel(0)]).unwrap(), CostExtension::Fixed(1));
        let empty = KernelInterleaving { result: Ok(vec![]), trace: vec![], order: vec![] };
        let options = KernelDebugOptions::new().with_maximum_steps(2);

        assert_eq!(body.interpret_interleaving(vec![], &options, &[]), Ok(empty.clone()));
        assert_eq!(
            body.interpret_interleaving(vec![], &options, &[0]),
            Err(ProgramError::custom(KernelSchedulingError::OrderLength { expected: 0, actual: 1 })),
        );

        let options = options.with_maximum_steps(0);
        assert_eq!(grid.interpret_interleaving(vec![], &options, &[]), Ok(empty));
        assert_eq!(
            body.interpret_interleaving(vec![], &options, &[]),
            Err(ProgramError::custom(KernelSchedulingError::StepLimit { required: 2, maximum: 0 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleaving_failure() {
        let extension = CostExtension::Diagnose(3);
        let name = extension.name();
        let definition = scalar_extension_definition(DataType::I32, extension);
        let options = KernelDebugOptions::new().with_maximum_steps(6);
        let input = Array::scalar(1i32).unwrap();
        let failure = definition.interpret_interleaving(vec![input.clone()], &options, &[0, 0, 0]).unwrap();

        assert_scalar_extension_order(
            &[failure],
            Err(ProgramError::UnsupportedOperation { message: "non-zero diagnosing input".to_owned() }),
            &[REFERENCE_READ_OPERATION_NAME, name, SUB_OPERATION_NAME, SUB_OPERATION_NAME],
        );

        // Validate even the unexecuted suffix before running the failing extension.
        assert_eq!(
            definition.interpret_interleaving(vec![input.clone()], &options, &[0, 0, 1]),
            Err(ProgramError::custom(KernelSchedulingError::ProgramOutOfBounds { step: 2, program: 1, programs: 1 })),
        );
        assert_eq!(
            definition.interpret_interleaving(vec![input], &options.with_maximum_steps(5), &[0, 0, 0]),
            Err(ProgramError::custom(KernelSchedulingError::StepLimit { required: 6, maximum: 5 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings() {
        // The two four-instruction programs admit exactly 70 interleavings. Both rounded sums are legal.
        let definition = atomic_definition(vec![GridAxis::parallel(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new().with_maximum_programs(2).with_maximum_steps(10);
        let executions = definition.interpret_interleavings(vec![input.clone()], &options, 70).unwrap();
        assert_eq!(executions.len(), 70);
        assert_eq!(executions.iter().map(KernelInterleaving::order).collect::<BTreeSet<_>>().len(), 70);

        let results = executions
            .iter()
            .map(|execution| execution.result().as_ref().unwrap()[0].elements::<f32>().unwrap()[0].to_bits())
            .collect::<BTreeSet<_>>();
        assert_eq!(results, BTreeSet::from([1.0f32.to_bits(), 2.0f32.to_bits()]));
        assert_eq!(input, Array::scalar(0.0f32).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_limits() {
        let definition = atomic_definition(vec![GridAxis::parallel(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new();

        assert_eq!(
            definition.interpret_interleavings(vec![input.clone()], &options.clone().with_maximum_programs(1), 70),
            Err(ProgramError::custom(KernelInterpretationError::ProgramLimit { programs: 2, maximum: 1 })),
        );
        assert_eq!(
            definition.interpret_interleavings(vec![input.clone()], &options.clone().with_maximum_steps(9), 70),
            Err(ProgramError::custom(KernelSchedulingError::StepLimit { required: 10, maximum: 9 })),
        );
        assert_eq!(
            definition.interpret_interleavings(vec![input], &options, 69),
            Err(ProgramError::custom(KernelSchedulingError::InterleavingLimit { maximum: 69 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_sequential() {
        // Replaying the only admitted interleaving must agree with ordinary traced interpretation.
        let definition = atomic_definition(vec![GridAxis::sequential(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new().without_maximum_steps();
        let mut trace = Vec::new();
        let result = definition.interpret_with_trace(vec![input.clone()], &options, &mut trace);

        assert_eq!(
            definition.interpret_interleavings(vec![input], &options, 1),
            Ok(vec![KernelInterleaving { result, trace, order: vec![0, 0, 0, 0, 1, 1, 1, 1] }]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_partial_order() {
        // Program 0 precedes programs 1 and 2, which can interleave in six ways before program 3 starts.
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(2), GridAxis::sequential(2)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::F32, [2, 2]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1, 1],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(1)],
                    },
                ),
                (ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let read = ReferenceReadOperation::new().with_transforms(vec![
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
            ]);
            let increment = references[0].context().bind(read, vec![], &references[..1])?.remove(0);
            references[1].atomic_add_update(&increment)
        })
        .unwrap();

        let table = Array::matrix(2, 2, vec![1e20f32, -1e20, 1.0, 1.0]).unwrap();
        let initial = Array::scalar(0.0f32).unwrap();
        let executions =
            definition.interpret_interleavings(vec![table, initial], &KernelDebugOptions::new(), 6).unwrap();

        assert_eq!(
            executions.iter().map(|execution| execution.order().to_vec()).collect::<Vec<_>>(),
            vec![
                vec![0, 0, 1, 1, 2, 2, 3, 3],
                vec![0, 0, 1, 2, 1, 2, 3, 3],
                vec![0, 0, 1, 2, 2, 1, 3, 3],
                vec![0, 0, 2, 1, 1, 2, 3, 3],
                vec![0, 0, 2, 1, 2, 1, 3, 3],
                vec![0, 0, 2, 2, 1, 1, 3, 3],
            ],
        );

        let results = executions
            .iter()
            .map(|execution| execution.result().as_ref().unwrap()[0].elements::<f32>().unwrap()[0])
            .collect::<Vec<_>>();
        assert_eq!(results, vec![2.0f32, 2.0, 1.0, 2.0, 1.0, 1.0]);
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_empty_body() {
        // An empty body admits one empty interleaving, but entering its region still costs one step per point.
        let definition = empty_definition(Grid::new(vec![GridAxis::parallel(2)]).unwrap());
        let options = KernelDebugOptions::new().with_maximum_steps(2);
        assert_eq!(
            definition.interpret_interleavings(vec![], &options, 1),
            Ok(vec![KernelInterleaving { result: Ok(vec![]), trace: vec![], order: vec![] }]),
        );
        assert_eq!(
            definition.interpret_interleavings(vec![], &options.with_maximum_steps(1), 1),
            Err(ProgramError::custom(KernelSchedulingError::StepLimit { required: 2, maximum: 1 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_dynamic_grid() {
        let extent = DimensionType::new("n", DimensionBounds::non_negative(Some(4)).unwrap()).dimension().clone();
        let definition = empty_definition(Grid::new(vec![GridAxis::parallel(extent)]).unwrap());
        assert_eq!(
            definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 1),
            Err(ProgramError::custom(KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_oversized_grid() {
        // Even an empty body admits one interleaving, so a limit of zero fails before coordinates are allocated.
        let definition = empty_definition(Grid::new(vec![GridAxis::parallel(isize::MAX as usize)]).unwrap());
        let options = KernelDebugOptions::new().with_maximum_programs(usize::MAX).without_maximum_steps();
        assert_eq!(
            definition.interpret_interleavings(vec![], &options, 0),
            Err(ProgramError::custom(KernelSchedulingError::InterleavingLimit { maximum: 0 })),
        );
        assert_eq!(
            definition.interpret_interleavings(vec![], &options, 1),
            Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                reason: "grids beyond the host address space",
            })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_oversized_order() {
        // The coordinate table fits in the host index range, but each point contributes four entries to the order.
        let points = isize::MAX as usize / size_of::<usize>() / 4 + 1;
        let definition = atomic_definition(vec![GridAxis::parallel(points)]);
        let options = KernelDebugOptions::new().with_maximum_programs(points).without_maximum_steps();

        assert_eq!(
            definition.interpret_interleaving(vec![Array::scalar(0.0f32).unwrap()], &options, &[]),
            Err(ProgramError::custom(KernelSchedulingError::StepCountOverflow)),
        );
        assert_eq!(
            definition.interpret_interleavings(vec![Array::scalar(0.0f32).unwrap()], &options, 1),
            Err(ProgramError::custom(KernelSchedulingError::StepCountOverflow)),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_races() {
        let definition = racing_definition();
        let input = Array::scalar(0i32).unwrap();
        assert_eq!(
            definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 2),
            Err(ProgramError::custom(KernelInitializationError::OverlappingWindows { parameter: 0 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_uninitialized_reads() {
        let definition: KernelDefinition = KernelDefinition::trace(scalar_output_call(), |(references, _)| {
            let allocation = ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap();
            let scratch = references[0].context().bind(allocation, vec![], &[])?.remove(0);
            references[0].write(&scratch.read()?)
        })
        .unwrap();

        let region = definition.body().entry_region_ref().id();
        assert_eq!(
            definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 1),
            Err(ProgramError::custom(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 1),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_attached_regions() {
        let mut branch: TestBuilder = TestBuilder::new();
        let value = branch.add_constant(TestValue::Array(Array::scalar(1i32).unwrap()));
        let branch = branch.build::<Vec<TestValue>, Vec<TestValue>>(vec![value], vec![], vec![Placeholder]).unwrap();
        let call = scalar_output_call();
        let mut builder: TestBuilder = TestBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let branch = builder.import_program(branch);
        let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));

        let value = builder
            .add_instruction(ConditionOperation::new(), vec![branch, branch], vec![predicate], None)
            .unwrap()[0];
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();

        // A shared branch still makes the body ineligible for instruction-level interleaving.
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::scalar(1i32).unwrap()]));
        let error = definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 1).unwrap_err();
        assert_eq!(error, ProgramError::custom(KernelSchedulingError::Unsupported { reason: "attached regions" }));
        assert_eq!(error.to_string(), "kernel interleaving exploration does not support attached regions");
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_masked_windows() {
        let definition = constant_atomic_definition(1.0, BoundaryPolicy::Masked);
        let input = Array::scalar(0.0f32).unwrap();
        let error = definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 2).unwrap_err();
        assert_eq!(error, ProgramError::custom(KernelSchedulingError::Unsupported { reason: "masked windows" }));
        assert_eq!(error.to_string(), "kernel interleaving exploration does not support masked windows");
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_prefetch_placement() {
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(scalar.clone(), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray)],
            vec![scalar.clone()],
        )
        .unwrap();

        let definition: KernelDefinition =
            KernelDefinition::trace_with_prefetch(call, |(references, _, values)| references[0].write(&values[0]))
                .unwrap();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh, 0);
        let options = KernelDebugOptions::new();

        // A replicated scalar specializes to a physical constant and leaves the result unsharded.
        let input_type = scalar.clone().with_sharding(replicated.clone()).unwrap();
        let input = Array::from_elements(input_type, &[3i32]).unwrap();
        let expected = Ok(vec![Array::scalar(3i32).unwrap()]);
        assert_eq!(definition.interpret(vec![input.clone()], 1), expected);

        let executions = definition.interpret_interleavings(vec![input], &options, 1).unwrap();
        assert_eq!(executions.len(), 1);
        assert_eq!(executions[0].result(), &expected);

        // The result must retain variation along `x` even after specialization removes the only placed input.
        let varying = replicated.with_varying_manual_axes(["x"]).unwrap();
        let input = Array::from_elements(scalar.with_sharding(varying).unwrap(), &[3i32]).unwrap();
        let expected = Ok(vec![input.clone()]);
        assert_eq!(definition.interpret(vec![input.clone()], 1), expected);

        let executions = definition.interpret_interleavings(vec![input], &options, 1).unwrap();
        assert_eq!(executions.len(), 1);
        assert_eq!(executions[0].result(), &expected);
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_element_atomics() {
        // Admission checks the selected scalar even when the surrounding vector has two elements.
        let definition = indexed_atomic_definition(ArrayReferenceTransformIndex::Static(0));
        let input = Array::vector(vec![0.0f32, 0.0]).unwrap();
        let executions = definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 2).unwrap();
        assert_eq!(executions.len(), 2);

        let expected = Ok(vec![Array::vector(vec![2.0f32, 0.0]).unwrap()]);
        assert_eq!(executions[0].result(), &expected);
        assert_eq!(executions[0].order(), &[0, 1]);

        let operation = REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME;
        let path = "/slice(axes=[0:2])/index(axis=0, index=0)";
        assert_eq!(
            executions[0].trace().iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                format!("[0] {operation} input[0]=atomic accumulate(root[0]{path}) pending=[]"),
                format!("[1] {operation} input[0]=atomic accumulate(root[0]{path}) pending=[]"),
            ],
        );
        assert_eq!(executions[1].result(), &expected);
        assert_eq!(executions[1].order(), &[1, 0]);
        assert_eq!(executions[1].trace(), executions[0].trace().iter().rev().cloned().collect::<Vec<_>>());
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_dynamic_element_atomics() {
        // The index is unknown at admission, but the selected view always contains exactly one element.
        let definition = indexed_atomic_definition(ArrayReferenceTransformIndex::Dynamic);
        let input = Array::vector(vec![2.0f32, 7.0]).unwrap();
        let expected = Ok(vec![Array::vector(vec![3.0f32, 8.0]).unwrap()]);
        assert_eq!(definition.interpret(vec![input.clone()], 2), expected);

        let executions = definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 6).unwrap();
        assert_eq!(
            executions.iter().map(|execution| execution.order().to_vec()).collect::<Vec<_>>(),
            vec![
                vec![0, 0, 1, 1],
                vec![0, 1, 0, 1],
                vec![0, 1, 1, 0],
                vec![1, 0, 0, 1],
                vec![1, 0, 1, 0],
                vec![1, 1, 0, 0],
            ],
        );

        for execution in executions {
            assert_eq!(execution.result(), &expected);

            let mut paths = execution
                .trace()
                .iter()
                .filter(|entry| entry.operation() == REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME)
                .map(|entry| (entry.coordinate()[0], entry.accesses()[0].path()))
                .collect::<Vec<_>>();
            paths.sort_unstable();

            assert_eq!(
                paths,
                vec![
                    (0, "/slice(axes=[0:2])/index(axis=0, index=0)"),
                    (1, "/slice(axes=[0:2])/index(axis=0, index=1)"),
                ],
            );
        }
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_atomic_tile_store() {
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(vector, KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();

        let definition = |width| {
            KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let start = context.lift(TestValue::Dimension(DimensionValue::constant(1)?))?;
                let tile = context.lift(TestValue::Array(Array::vector(vec![3i32; width])?))?;
                let store = TileStoreOperation::new(vec![width], BoundaryPolicy::Masked)?.with_atomic_add();
                context.bind(store, vec![], &[references[0].clone(), start, tile])?;
                Ok(())
            })
            .unwrap()
        };

        // A scalar tile is indivisible even when its destination has more than one element.
        let input = Array::vector(vec![1i32, 2, 3]).unwrap();
        let options = KernelDebugOptions::new();
        let scalar: KernelDefinition = definition(1);
        let executions = scalar.interpret_interleavings(vec![input.clone()], &options, 2).unwrap();
        assert_eq!(executions.len(), 2);
        let expected = Ok(vec![Array::vector(vec![1i32, 8, 3]).unwrap()]);
        assert_eq!(executions[0].result(), &expected);
        assert_eq!(executions[1].result(), &expected);

        // A multi-element update could interleave with the other program between its two additions.
        assert_eq!(
            definition(2).interpret_interleavings(vec![input], &options, 2),
            Err(ProgramError::custom(KernelSchedulingError::Unsupported { reason: "non-scalar atomic updates" })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_masked_atomic_add_update() {
        // Both programs target a single element. Only the mask at point zero enables the update.
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [1]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let zero = context.lift(TestValue::Dimension(DimensionValue::constant(0)?))?;
            let predicate = context
                .bind(CompareOperation::new(ComparisonDirection::Equal), vec![], &[coordinates[0].clone(), zero])?
                .remove(0);
            let one = context.lift(TestValue::Dimension(DimensionValue::constant(1)?))?;
            let mask = context.bind(DynamicReshapeOperation::new(), vec![], &[predicate, one])?.remove(0);
            let update = context.lift(TestValue::Array(Array::vector(vec![5.0f32])?))?;
            context.bind(MaskedAtomicAddUpdateOperation::new(), vec![], &[references[0].clone(), update, mask])?;
            Ok(())
        })
        .unwrap();

        let input = Array::vector(vec![1.0f32]).unwrap();
        let executions = definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 20).unwrap();
        assert_eq!(executions.len(), 20);
        assert_eq!(executions.iter().map(KernelInterleaving::order).collect::<BTreeSet<_>>().len(), 20);

        let expected = Ok(vec![Array::vector(vec![6.0f32]).unwrap()]);
        for execution in executions {
            assert_eq!(execution.result(), &expected);
        }
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_masked_vector_atomics() {
        // The selected view has two elements even though only one mask element is active.
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let parameter = KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let update = context.lift(TestValue::Array(Array::vector(vec![1.0f32, 2.0])?))?;
            let mask = context.lift(TestValue::Array(Array::vector(vec![true, false])?))?;
            context.bind(MaskedAtomicAddUpdateOperation::new(), vec![], &[references[0].clone(), update, mask])?;
            Ok(())
        })
        .unwrap();

        let input = Array::vector(vec![0.0f32, 0.0]).unwrap();
        assert_eq!(
            definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 1),
            Err(ProgramError::custom(KernelSchedulingError::Unsupported { reason: "non-scalar atomic updates" })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_vector_atomics() {
        let input = Array::vector(vec![0.0f32, 0.0]).unwrap();
        let parameter =
            KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let update = references[0].context().lift(TestValue::Array(Array::vector(vec![1.0f32, 1.0])?))?;
            references[0].atomic_add_update(&update)
        })
        .unwrap();

        // Ordinary interpretation can execute the update, but it would span two atomic elements in one step.
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![Array::vector(vec![1.0f32, 1.0]).unwrap()]));

        let error = definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 1).unwrap_err();
        assert_eq!(
            error,
            ProgramError::custom(KernelSchedulingError::Unsupported { reason: "non-scalar atomic updates" }),
        );
        assert_eq!(error.to_string(), "kernel interleaving exploration does not support non-scalar atomic updates");
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_dynamic_vector_atomics() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let mut builder = TestBuilder::<SchedulingAccessExtension>::new();
        let operation = KernelOperation::Extension(SchedulingAccessExtension::DynamicVectorAtomic);
        builder.add_instruction(operation, vec![], vec![], None).unwrap();
        let definition = KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap();
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![]));

        // The wrapper is admissible. The binding that violates the scalar restriction appears in the failed trace.
        let executions = definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 1).unwrap();
        let [execution] = executions.as_slice() else { panic!("expected one interleaving") };
        assert_eq!(execution.order(), &[0]);
        assert_eq!(
            execution.result(),
            &Err(ProgramError::custom(KernelSchedulingError::Unsupported { reason: "non-scalar atomic updates" })),
        );
        assert_eq!(
            execution.trace().iter().map(KernelTraceEntry::operation).collect::<Vec<_>>(),
            vec![SchedulingAccessExtension::DynamicVectorAtomic.name(), REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME],
        );

        let [access] = execution.trace()[1].accesses() else { panic!("expected one atomic access") };
        assert_eq!(access.mode(), ReferenceAccessMode::AtomicAccumulate);
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_asynchronous_extension_disjoint_windows() {
        // Both grid points read the same parameter and write disjoint one-element windows.
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [1]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::WholeArray,
                ),
                (
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();

        let copy = SchedulingAccessExtension::Copy;
        let wait = SchedulingAccessExtension::Wait;
        let definition = KernelDefinition::<SchedulingAccessExtension>::trace(call, |(references, _)| {
            let context = references[0].context();
            let token = context.bind(KernelOperation::Extension(copy), vec![], &references)?.remove(0);
            context.bind(KernelOperation::Extension(wait), vec![], &[token])?;
            Ok(())
        })
        .unwrap();

        assert_parallel_copy_orders(
            &definition,
            Array::vector(vec![9i32]).unwrap(),
            vec![Array::vector(vec![9i32, 9]).unwrap()],
            &[copy.name(), wait.name()],
            6,
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_asynchronous_extension_scratch() {
        // Each point can reserve its private scratch destination independently.
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();

        let copy = SchedulingAccessExtension::Copy;
        let wait = SchedulingAccessExtension::Wait;
        let definition = KernelDefinition::<SchedulingAccessExtension>::trace(call, |(references, _)| {
            let context = references[0].context();
            let scratch = ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap();
            let scratch = context.bind(scratch, vec![], &[])?.remove(0);
            let inputs = [references[0].clone(), scratch];
            let token = context.bind(KernelOperation::Extension(copy), vec![], &inputs)?.remove(0);
            context.bind(KernelOperation::Extension(wait), vec![], &[token])?;
            Ok(())
        })
        .unwrap();

        assert_parallel_copy_orders(
            &definition,
            Array::scalar(9i32).unwrap(),
            vec![],
            &[SCRATCH_OPERATION_NAME, copy.name(), wait.name()],
            20,
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_asynchronous_extension_mixed_accesses() {
        // A direct write before the atomic update makes this read-write parameter subject to ordinary race checks.
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let definition = atomic_extension_definition(grid, Some(1), false);
        let input = Array::scalar(17i32).unwrap();
        let expected = Ok(vec![Array::scalar(6i32).unwrap()]);
        assert_eq!(definition.interpret(vec![input.clone()], 2), expected);

        let executions = definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 1).unwrap();
        let [execution] = executions.as_slice() else { panic!("expected one sequential order") };
        assert_eq!(execution.order(), &[0, 0, 0, 1, 1, 1]);
        assert_eq!(execution.result(), &expected);

        let start = SchedulingAccessExtension::AtomicStart.name();
        let wait = SchedulingAccessExtension::Wait.name();
        assert_eq!(
            execution.trace().iter().map(KernelTraceEntry::operation).collect::<Vec<_>>(),
            vec![REFERENCE_WRITE_OPERATION_NAME, start, wait, REFERENCE_WRITE_OPERATION_NAME, start, wait],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_dynamic_atomic_replay_cost() {
        let definition = atomic_extension_definition(Grid::empty(), Some(7), true);
        let input = Array::scalar(1i32).unwrap();

        // The entry and write take one step each. The wrapper, start and wait use another three replay steps.
        let short = KernelDebugOptions::new().with_maximum_steps(4);
        assert_eq!(
            definition.interpret_interleavings(vec![input.clone()], &short, 1),
            Err(ProgramError::custom(KernelSchedulingError::StepLimit { required: 5, maximum: 4 })),
        );

        let exact = KernelDebugOptions::new().with_maximum_steps(5);
        let executions = definition.interpret_interleavings(vec![input], &exact, 1).unwrap();
        let [execution] = executions.as_slice() else { panic!("expected one interleaving") };
        assert_eq!(execution.result(), &Ok(vec![Array::scalar(12i32).unwrap()]));
        assert_eq!(execution.order(), &[0, 0]);
        assert_eq!(
            execution.trace().iter().map(KernelTraceEntry::operation).collect::<Vec<_>>(),
            vec![
                REFERENCE_WRITE_OPERATION_NAME,
                SchedulingAccessExtension::DynamicAtomic.name(),
                SchedulingAccessExtension::AtomicStart.name(),
                SchedulingAccessExtension::Wait.name(),
            ],
        );

        let wait = &execution.trace()[3];
        let [access] = wait.accesses() else { panic!("expected one completion token") };
        assert_eq!(wait.pending_copies(), &[access.root()]);
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_asynchronous_atomic_only_accesses() {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let definition = atomic_extension_definition(grid, None, false);
        let input = Array::scalar(1i32).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(vec![Array::scalar(11i32).unwrap()]));

        // The parameter is shared. Another point could touch it between issue and wait.
        let error = definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 6).unwrap_err();
        assert_eq!(
            error,
            ProgramError::custom(KernelSchedulingError::Unsupported {
                reason: "asynchronous extension atomic-only parameter accesses",
            }),
        );
        assert_eq!(
            error.to_string(),
            "kernel interleaving exploration does not support asynchronous extension atomic-only parameter accesses",
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_dynamic_asynchronous_atomic_only_accesses() {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let definition = atomic_extension_definition(grid, None, true);
        let input = Array::scalar(1i32).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(vec![Array::scalar(11i32).unwrap()]));

        // Every interleaving fails on the first point's nested start, before its wait or the second point can execute.
        let executions = definition.interpret_interleavings(vec![input], &KernelDebugOptions::new(), 2).unwrap();
        assert_eq!(executions.len(), 2);
        assert_eq!(executions[0].order(), &[0, 1]);
        assert_eq!(executions[1].order(), &[1, 0]);

        for execution in &executions {
            let point = execution.order()[0];
            assert_eq!(
                execution.result(),
                &Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                    reason: "asynchronous extension atomic-only parameter accesses",
                })),
            );
            assert_eq!(
                execution.trace().iter().map(|entry| (entry.coordinate(), entry.operation())).collect::<Vec<_>>(),
                vec![
                    (&[point][..], SchedulingAccessExtension::DynamicAtomic.name()),
                    (&[point][..], SchedulingAccessExtension::AtomicStart.name()),
                ],
            );
        }
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_extension_replay_costs() {
        let definition = scalar_extension_definition(DataType::F32, TestExtension::Rebinding);
        let input = Array::scalar(3.0f32).unwrap();
        let outputs = vec![Array::scalar(0.0f32).unwrap()];
        let options = KernelDebugOptions::new().with_maximum_steps(5);

        // One body entry and four bindings cost five steps. Only the three body instructions contribute to the order.
        let mut trace = Vec::new();
        assert_eq!(definition.interpret_with_trace(vec![input.clone()], &options, &mut trace), Ok(outputs.clone()));
        assert_eq!(
            trace.iter().map(KernelTraceEntry::operation).collect::<Vec<_>>(),
            vec![
                REFERENCE_READ_OPERATION_NAME,
                TestExtension::Rebinding.name(),
                SUB_OPERATION_NAME,
                REFERENCE_WRITE_OPERATION_NAME,
            ],
        );
        assert_eq!(
            definition.interpret_interleavings(vec![input.clone()], &options, 1),
            Ok(vec![KernelInterleaving { result: Ok(outputs), trace, order: vec![0, 0, 0] }]),
        );
        assert_eq!(
            definition.interpret_interleavings(vec![input], &options.with_maximum_steps(4), 1),
            Err(ProgramError::custom(KernelSchedulingError::StepLimit { required: 5, maximum: 4 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_unknown_extension_cost() {
        let definition = effect_extension_definition(Grid::empty(), TestExtension::Synchronous);
        for options in extension_step_budgets() {
            assert_eq!(
                definition.interpret_interleavings(vec![], &options, 1),
                Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                    reason: "extension operations of unknown replay cost",
                })),
            );
        }
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_exchange_points() {
        let definition = KernelDefinition::<TestExtension>::trace(scalar_output_call(), |(references, _)| {
            let operation = KernelOperation::Extension(TestExtension::Exchange { publish: 0, receive: 1 });
            references[0].context().bind(operation, vec![], &references).map(drop)
        })
        .unwrap();
        for options in extension_step_budgets() {
            assert_eq!(
                definition.interpret_interleavings(vec![], &options, 1),
                Err(ProgramError::custom(KernelSchedulingError::Unsupported { reason: "exchange points" })),
            );
        }
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_rejects_zero_extension_cost() {
        let [point, empty] = zero_cost_definitions();
        for options in extension_step_budgets() {
            let error = point.interpret_interleavings(vec![], &options, 1).unwrap_err();
            assert_eq!(
                error,
                ProgramError::custom(KernelSchedulingError::Unsupported {
                    reason: "extension operations without a positive replay cost",
                }),
            );
            assert_eq!(
                error.to_string(),
                "kernel interleaving exploration does not support extension operations without a positive replay cost",
            );
            assert_eq!(empty.interpret_interleavings(vec![], &options, 1), Err(error));
        }
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_extension_failure_replay_costs() {
        let extension = CostExtension::Diagnose(3);
        let name = extension.name();
        let definition = scalar_extension_definition(DataType::I32, extension);
        let options = KernelDebugOptions::new().with_maximum_steps(6);
        let zero = Array::scalar(0i32).unwrap();
        let one = Array::scalar(1i32).unwrap();

        // The bound includes the body entry, read, three extension steps and write, even on the shorter success path.
        let success = definition.interpret_interleavings(vec![zero.clone()], &options, 1).unwrap();
        assert_scalar_extension_order(
            &success,
            Ok(vec![zero]),
            &[REFERENCE_READ_OPERATION_NAME, name, REFERENCE_WRITE_OPERATION_NAME],
        );

        let failure = definition.interpret_interleavings(vec![one.clone()], &options, 1).unwrap();
        assert_scalar_extension_order(
            &failure,
            Err(ProgramError::UnsupportedOperation { message: "non-zero diagnosing input".to_owned() }),
            &[REFERENCE_READ_OPERATION_NAME, name, SUB_OPERATION_NAME, SUB_OPERATION_NAME],
        );
        assert_eq!(
            definition.interpret_interleavings(vec![one], &options.with_maximum_steps(5), 1),
            Err(ProgramError::custom(KernelSchedulingError::StepLimit { required: 6, maximum: 5 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_underestimated_extension_cost() {
        // A cost of one covers only success. The failing interleaving exhausts its budget on the second subtraction.
        let extension = CostExtension::Diagnose(1);
        let name = extension.name();
        let definition = scalar_extension_definition(DataType::I32, extension);
        let options = KernelDebugOptions::new().with_maximum_steps(4);
        let failure = definition.interpret_interleavings(vec![Array::scalar(1i32).unwrap()], &options, 1).unwrap();

        assert_scalar_extension_order(
            &failure,
            Err(ProgramError::custom(KernelInterpretationError::StepLimit {
                maximum_steps: 4,
                coordinate: vec![],
                operation: SUB_OPERATION_NAME,
                provenance: Provenance::unknown(),
            })),
            &[REFERENCE_READ_OPERATION_NAME, name, SUB_OPERATION_NAME, SUB_OPERATION_NAME],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_empty_grid_extension_cost() {
        let grid = Grid::new(vec![GridAxis::parallel(0)]).unwrap();
        let definition = effect_extension_definition(grid, CostExtension::Fixed(usize::MAX));
        let options = KernelDebugOptions::new().with_maximum_steps(0);
        let mut trace = Vec::new();
        assert_eq!(definition.interpret_with_trace(vec![], &options, &mut trace), Ok(vec![]));
        assert!(trace.is_empty());

        // A grid with no points admits one empty interleaving and incurs no body entry or binding costs.
        assert_eq!(
            definition.interpret_interleavings(vec![], &options, 1),
            Ok(vec![KernelInterleaving { result: Ok(vec![]), trace: vec![], order: vec![] }]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_extension_step_count_overflow() {
        // A rank-zero grid has one point. Its body entry uses one step in addition to the extension's declared cost.
        let definition = effect_extension_definition(Grid::empty(), CostExtension::Fixed(usize::MAX));
        assert_eq!(
            definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 1),
            Err(ProgramError::custom(KernelSchedulingError::StepCountOverflow)),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_retains_failed_traces() {
        let definition = constant_atomic_definition(f32::NAN, BoundaryPolicy::InBounds);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new().with_maximum_programs(2).with_maximum_steps(4).with_nan_checks(true);
        let executions = definition.interpret_interleavings(vec![input.clone()], &options, 2).unwrap();
        assert_eq!(executions.len(), 2);

        for (program, execution) in executions.iter().enumerate() {
            // Each trace stops at its first failed binding, but the order still contains both grid point indices.
            assert_eq!(execution.order(), &[program, 1 - program]);

            let error = execution.result().as_ref().unwrap_err();
            assert_eq!(
                error.downcast_custom::<KernelInterpretationError>(),
                Some(&KernelInterpretationError::NaN {
                    operation: REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME,
                    position: "input",
                    value: 1,
                    element: 0,
                    data_type: DataType::F32,
                    coordinate: vec![program],
                    provenance: Provenance::unknown(),
                }),
            );
            assert_eq!(
                error.to_string(),
                format!(
                    "nan in `{REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME}` input 1 element 0 of type `f32` \
                     at grid point [{program}]",
                ),
            );
            assert_eq!(execution.trace().len(), 1);
            assert_eq!(execution.trace()[0].operation(), REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME);
            assert_eq!(execution.trace()[0].coordinate(), &[program]);
        }

        assert_eq!(input, Array::scalar(0.0f32).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_continues_after_failure() {
        // Point zero adds `MAX` to the initial `MAX`, which overflows unless point one first cancels the initial value.
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
                (
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let read = ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Static(0),
            }]);
            let update = references[1].context().bind(read, vec![], &references[1..])?.remove(0);
            references[0].atomic_add_update(&update)
        })
        .unwrap();

        let initial = Array::scalar(f32::MAX).unwrap();
        let updates = Array::vector(vec![f32::MAX, -f32::MAX]).unwrap();
        let options = KernelDebugOptions::new().with_infinity_checks(true);
        let executions = definition.interpret_interleavings(vec![initial.clone(), updates], &options, 6).unwrap();

        let overflow = Err(ProgramError::custom(KernelInterpretationError::Infinity {
            operation: REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME,
            position: "output",
            value: 0,
            element: 0,
            data_type: DataType::F32,
            coordinate: vec![0],
            provenance: Provenance::unknown(),
        }));
        let finite = Ok(vec![initial]);
        assert_eq!(
            executions
                .iter()
                .map(|execution| (execution.order().to_vec(), execution.result(), execution.trace().len()))
                .collect::<Vec<_>>(),
            vec![
                (vec![0, 0, 1, 1], &overflow, 2),
                (vec![0, 1, 0, 1], &overflow, 3),
                (vec![0, 1, 1, 0], &finite, 4),
                (vec![1, 0, 0, 1], &overflow, 3),
                (vec![1, 0, 1, 0], &finite, 4),
                (vec![1, 1, 0, 0], &finite, 4),
            ],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_interleavings_coordinate_filter() {
        // The second update overflows in both interleavings. The filter records point one even when point zero fails.
        let definition = constant_atomic_definition(f32::MAX, BoundaryPolicy::InBounds);
        let options = KernelDebugOptions::new().with_infinity_checks(true).with_coordinate_filter(vec![1]);
        let input = Array::scalar(0.0f32).unwrap();
        let executions = definition.interpret_interleavings(vec![input], &options, 2).unwrap();

        assert_eq!(executions.len(), 2);
        assert_eq!(executions[0].order(), &[0, 1]);
        assert_eq!(executions[1].order(), &[1, 0]);

        for execution in executions {
            assert_eq!(
                execution.result(),
                &Err(ProgramError::custom(KernelInterpretationError::Infinity {
                    operation: REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME,
                    position: "output",
                    value: 0,
                    element: 0,
                    data_type: DataType::F32,
                    coordinate: vec![execution.order()[1]],
                    provenance: Provenance::unknown(),
                })),
            );
            assert_eq!(execution.trace().len(), 1);
            assert_eq!(execution.trace()[0].operation(), REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME);
            assert_eq!(execution.trace()[0].coordinate(), &[1]);
        }
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings() {
        // These four parallel programs admit 63,063,000 interleavings. The sampler needs to generate only 64.
        let definition = atomic_definition(vec![GridAxis::parallel(2), GridAxis::parallel(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new().with_maximum_programs(4).with_maximum_steps(20);
        let samples = definition.interpret_random_interleavings(vec![input.clone()], &options, 64, 7).unwrap();
        assert_eq!(samples.len(), 64);
        assert_eq!(definition.interpret_random_interleavings(vec![input.clone()], &options, 64, 7).unwrap(), samples);
        assert_ne!(definition.interpret_random_interleavings(vec![input], &options, 64, 8).unwrap(), samples);

        let points = definition.operation().grid().points(&[2, 2]).unwrap().collect::<Vec<_>>();
        let mut results = BTreeSet::new();
        for sample in &samples {
            let mut counts = [0; 4];
            for &program in sample.order() {
                counts[program] += 1;
            }

            assert_eq!(counts, [4; 4]);
            assert_eq!(
                sample.trace().iter().map(KernelTraceEntry::coordinate).collect::<Vec<_>>(),
                sample.order().iter().map(|&program| points[program].as_slice()).collect::<Vec<_>>(),
            );
            results.insert(sample.result().as_ref().unwrap()[0].elements::<f32>().unwrap()[0].to_bits());
        }
        assert_eq!(results, BTreeSet::from([1.0f32.to_bits(), 2.0f32.to_bits(), 3.0f32.to_bits(), 4.0f32.to_bits()]));
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings_limits() {
        let definition = atomic_definition(vec![GridAxis::parallel(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new();
        assert_eq!(definition.interpret_random_interleavings(vec![input.clone()], &options, 0, 7), Ok(vec![]));

        // Both planning limits take precedence over an empty or unrepresentable sample list.
        let programs = options.clone().with_maximum_programs(1);
        let steps = options.with_maximum_steps(9);
        for count in [0, usize::MAX] {
            assert_eq!(
                definition.interpret_random_interleavings(vec![input.clone()], &programs, count, 7),
                Err(ProgramError::custom(KernelInterpretationError::ProgramLimit { programs: 2, maximum: 1 })),
            );
            assert_eq!(
                definition.interpret_random_interleavings(vec![input.clone()], &steps, count, 7),
                Err(ProgramError::custom(KernelSchedulingError::StepLimit { required: 10, maximum: 9 })),
            );
        }
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings_sequential() {
        // Sampling with replacement repeats the sole admitted interleaving.
        let definition = atomic_definition(vec![GridAxis::sequential(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        assert_eq!(
            definition.interpret_random_interleavings(vec![input], &KernelDebugOptions::new(), 4, 0),
            Ok(vec![sequential_interleaving(); 4]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings_mixed_axes() {
        // Each column is a sequential chain. The two columns interleave freely.
        let definition = atomic_definition(vec![GridAxis::sequential(2), GridAxis::parallel(2)]);
        let input = Array::scalar(0.0f32).unwrap();
        let options = KernelDebugOptions::new();
        let samples = definition.interpret_random_interleavings(vec![input], &options, 32, 42).unwrap();
        assert_eq!(samples.len(), 32);

        let results = samples
            .iter()
            .map(|sample| sample.result().as_ref().unwrap()[0].elements::<f32>().unwrap()[0].to_bits())
            .collect::<BTreeSet<_>>();
        assert_eq!(results, BTreeSet::from([1.0f32.to_bits(), 2.0f32.to_bits()]));
        for sample in samples {
            let order = sample.order();
            assert_eq!(order.iter().copied().filter(|id| id % 2 == 0).collect::<Vec<_>>(), [0, 0, 0, 0, 2, 2, 2, 2]);
            assert_eq!(order.iter().copied().filter(|id| id % 2 == 1).collect::<Vec<_>>(), [1, 1, 1, 1, 3, 3, 3, 3]);
        }
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings_dynamic_grid() {
        let extent = DimensionType::new("n", DimensionBounds::non_negative(Some(4)).unwrap()).dimension().clone();
        let definition = empty_definition(Grid::new(vec![GridAxis::parallel(extent)]).unwrap());
        assert_eq!(
            definition.interpret_random_interleavings(vec![], &KernelDebugOptions::new(), 0, 0),
            Err(ProgramError::custom(KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings_oversized_grid() {
        let definition = empty_definition(Grid::new(vec![GridAxis::parallel(isize::MAX as usize)]).unwrap());
        let options = KernelDebugOptions::new().with_maximum_programs(usize::MAX).without_maximum_steps();

        // Only a positive, representable sample count requires a coordinate table.
        assert_eq!(definition.interpret_random_interleavings(vec![], &options, 0, 0), Ok(vec![]));
        assert_eq!(
            definition.interpret_random_interleavings(vec![], &options, usize::MAX, 0),
            Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                reason: "sample counts beyond the host address space",
            })),
        );
        assert_eq!(
            definition.interpret_random_interleavings(vec![], &options, 1, 0),
            Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                reason: "grids beyond the host address space",
            })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings_rejects_races() {
        // Qualification runs before sampling, even when the caller requests no samples.
        let definition = racing_definition();
        let input = Array::scalar(0i32).unwrap();
        let options = KernelDebugOptions::new();
        let expected = Err(ProgramError::custom(KernelInitializationError::OverlappingWindows { parameter: 0 }));
        assert_eq!(definition.interpret_random_interleavings(vec![input.clone()], &options, 1, 0), expected);
        assert_eq!(definition.interpret_random_interleavings(vec![input], &options, 0, 0), expected);
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings_filtered_pending_copies() {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(_, coordinates)| {
            let context = coordinates[0].context();
            let scratch = ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap();
            let source = context.bind(scratch.clone(), vec![], &[])?.remove(0);
            let destination = context.bind(scratch, vec![], &[])?.remove(0);
            let one = context.lift(TestValue::Array(Array::scalar(1i32)?))?;
            source.write(&one)?;
            let token = context.bind(AsyncCopyOperation::new(), vec![], &[source, destination])?.remove(0);
            context.bind(WaitOperation, vec![], &[token])?;
            Ok(())
        })
        .unwrap();

        // In the second sample both copies are pending when point zero waits. Its trace sees only its own token.
        let options = KernelDebugOptions::new().with_coordinate_filter(vec![0]);
        let samples = definition.interpret_random_interleavings(vec![], &options, 4, 3).unwrap();
        assert_eq!(samples.len(), 4);
        assert_eq!(samples[1].order(), &[0, 0, 1, 0, 1, 1, 1, 0, 0, 1]);

        for sample in samples {
            assert_eq!(sample.result(), &Ok(vec![]));
            assert_eq!(
                sample.trace().iter().map(ToString::to_string).collect::<Vec<_>>(),
                vec![
                    "[0] scratch pending=[]",
                    "[0] scratch pending=[]",
                    "[0] reference_write input[0]=write(root[0]) pending=[]",
                    "[0] async_copy input[0]=read(root[0]) input[1]=write(root[1]) pending=[]",
                    "[0] wait input[0]=consume(root[2]) pending=[2]",
                ],
            );
        }
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings_rejects_zero_extension_cost() {
        let [point, empty] = zero_cost_definitions();
        let error = ProgramError::custom(KernelSchedulingError::Unsupported {
            reason: "extension operations without a positive replay cost",
        });
        for options in extension_step_budgets() {
            assert_eq!(point.interpret_random_interleavings(vec![], &options, 1, 0), Err(error.clone()));
            assert_eq!(empty.interpret_random_interleavings(vec![], &options, 1, 0), Err(error.clone()));
        }
    }

    #[test]
    fn test_kernel_definition_interpret_random_interleavings_extension_step_count_overflow() {
        // The interpreter checks the planned step count even when sampling zero interleavings.
        let definition = effect_extension_definition(Grid::empty(), CostExtension::Fixed(usize::MAX));
        assert_eq!(
            definition.interpret_random_interleavings(vec![], &KernelDebugOptions::new(), 0, 0),
            Err(ProgramError::custom(KernelSchedulingError::StepCountOverflow)),
        );
    }

    #[test]
    fn test_grid_interleavings() {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        assert_eq!(
            grid.interleavings(&[2], 2, 2, 6),
            Ok(vec![
                vec![0, 0, 1, 1],
                vec![0, 1, 0, 1],
                vec![0, 1, 1, 0],
                vec![1, 0, 0, 1],
                vec![1, 0, 1, 0],
                vec![1, 1, 0, 0],
            ]),
        );
        assert_eq!(grid.interleavings(&[2], 2, 2, 5), Err(KernelSchedulingError::InterleavingLimit { maximum: 5 }));
        assert_eq!(grid.interleavings(&[2], 2, 2, 0), Err(KernelSchedulingError::InterleavingLimit { maximum: 0 }));
    }

    #[test]
    fn test_grid_interleavings_partial_order() {
        let grid = Grid::new(vec![GridAxis::sequential(2), GridAxis::sequential(2)]).unwrap();
        assert_eq!(grid.interleavings(&[2, 2], 4, 1, 2), Ok(vec![vec![0, 1, 2, 3], vec![0, 2, 1, 3]]));
    }

    #[test]
    fn test_grid_interleavings_empty_order() {
        let grid = Grid::new(vec![GridAxis::parallel(0)]).unwrap();
        assert_eq!(grid.interleavings(&[0], 0, usize::MAX, 1), Ok(vec![vec![]]));
        assert_eq!(grid.interleavings(&[0], 0, 3, 0), Err(KernelSchedulingError::InterleavingLimit { maximum: 0 }));
        assert_eq!(Grid::empty().interleavings(&[], 1, 0, 1), Ok(vec![vec![]]));
    }

    #[test]
    fn test_grid_interleavings_oversized_order() {
        let grid = Grid::empty();
        let instructions = isize::MAX as usize / size_of::<usize>() + 1;
        assert_eq!(grid.interleavings(&[], 1, instructions, 1), Err(KernelSchedulingError::StepCountOverflow));
    }

    #[test]
    fn test_grid_random_interleavings() {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        assert_eq!(
            grid.random_interleavings(&[2], 2, 2, 6, 19).map(Vec::from_iter),
            Ok(vec![
                vec![0, 1, 1, 0],
                vec![1, 1, 0, 0],
                vec![0, 1, 1, 0],
                vec![1, 0, 0, 1],
                vec![1, 1, 0, 0],
                vec![1, 0, 1, 0],
            ]),
        );
    }

    #[test]
    fn test_grid_random_interleavings_remaining_work() {
        // Treat the four instructions as distinct one-step programs. Grouping the programs into pairs maps exactly four
        // of the 24 possible permutations to each interleaving of the two pairs.
        let single_steps = Grid::new(vec![GridAxis::parallel(4)]).unwrap();
        let expected = single_steps
            .random_interleavings(&[4], 4, 1, 64, 19)
            .unwrap()
            .map(|order| order.into_iter().map(|program| program / 2).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let sampled = grid.random_interleavings(&[2], 2, 2, 64, 19).unwrap().collect::<Vec<_>>();

        assert_eq!(sampled, expected);
        assert_eq!(sampled.into_iter().collect::<BTreeSet<_>>().len(), 6);
    }

    #[test]
    fn test_grid_random_interleavings_independent_chains() {
        // A chain of two one-instruction points has the same remaining weight as one two-instruction point. With the
        // same seed, projecting the sampled points to their chains must give identical orders.
        let parallel = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let expected = parallel.random_interleavings(&[2], 2, 2, 64, 19).unwrap().collect::<Vec<_>>();
        let chains = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(2)]).unwrap();
        let sampled = chains
            .random_interleavings(&[2, 2], 4, 1, 64, 19)
            .unwrap()
            .map(|order| order.into_iter().map(|program| program / 2).collect::<Vec<_>>())
            .collect::<Vec<_>>();

        assert_eq!(sampled, expected);
    }

    #[test]
    fn test_grid_random_interleavings_partial_order() {
        let grid = Grid::new(vec![GridAxis::sequential(2), GridAxis::sequential(2)]).unwrap();
        let sampled = grid.random_interleavings(&[2, 2], 4, 1, 16, 0).unwrap().collect::<BTreeSet<_>>();
        assert_eq!(sampled, BTreeSet::from([vec![0, 1, 2, 3], vec![0, 2, 1, 3]]));
    }

    #[test]
    fn test_grid_random_interleavings_empty_order() {
        let grid = Grid::new(vec![GridAxis::parallel(0)]).unwrap();
        assert_eq!(grid.random_interleavings(&[0], 0, usize::MAX, 2, 0).map(Vec::from_iter), Ok(vec![vec![], vec![]]));

        let grid = Grid::empty();
        assert_eq!(grid.random_interleavings(&[], 1, 0, 2, 0).map(Vec::from_iter), Ok(vec![vec![], vec![]]));
        assert_eq!(grid.random_interleavings(&[], 1, 1, 0, 0).map(Vec::from_iter), Ok(vec![]));
    }

    #[test]
    fn test_grid_random_interleavings_oversized_order() {
        let grid = Grid::empty();
        let instructions = isize::MAX as usize / size_of::<usize>() + 1;
        assert_eq!(
            grid.random_interleavings(&[], 1, instructions, 1, 0).map(Vec::from_iter),
            Err(KernelSchedulingError::StepCountOverflow),
        );
    }

    #[test]
    fn test_grid_predecessors() {
        let grid = Grid::new(vec![GridAxis::sequential(2), GridAxis::parallel(2), GridAxis::sequential(2)]).unwrap();
        assert_eq!(
            grid.predecessors(&[2, 2, 2], 8),
            vec![vec![], vec![0], vec![], vec![2], vec![0], vec![4, 1], vec![2], vec![6, 3]],
        );
    }

    #[test]
    fn test_order_steps() {
        let maximum = isize::MAX as usize / size_of::<usize>();
        assert_eq!(order_steps(0, usize::MAX), Ok(0));
        assert_eq!(
            order_steps(usize::MAX, 0),
            Err(KernelSchedulingError::Unsupported { reason: "grids beyond the host address space" }),
        );
        assert_eq!(order_steps(2, 3), Ok(6));
        assert_eq!(order_steps(1, maximum), Ok(maximum));
        assert_eq!(order_steps(1, maximum + 1), Err(KernelSchedulingError::StepCountOverflow));
        assert_eq!(order_steps(2, usize::MAX), Err(KernelSchedulingError::StepCountOverflow));
    }

    #[test]
    fn test_sample_weight() {
        // The first SplitMix64 increment wraps to zero. With three possible weights, zero is the only draw that must be
        // discarded to leave a multiple of three equally likely values.
        let increment = 0x9e37_79b9_7f4a_7c15u64;
        let mut state = increment.wrapping_neg();
        assert_eq!(sample_weight(&mut state, 3), 1);
        assert_eq!(state, increment);
    }

    #[test]
    fn test_replay_steps() {
        assert_eq!(replay_steps([1; 4], 2), Ok(10));
        assert_eq!(replay_steps([1, 2, 1], 1), Ok(5));
        assert_eq!(replay_steps([], 3), Ok(3));
        assert_eq!(replay_steps([1; 3], 0), Ok(0));
    }

    #[test]
    fn test_replay_steps_overflow() {
        assert_eq!(replay_steps([], usize::MAX), Ok(usize::MAX));
        assert_eq!(replay_steps([usize::MAX - 1], 1), Ok(usize::MAX));
        assert_eq!(replay_steps([1], usize::MAX), Err(KernelSchedulingError::StepCountOverflow));
        assert_eq!(replay_steps([usize::MAX], 1), Err(KernelSchedulingError::StepCountOverflow));
        assert_eq!(replay_steps([usize::MAX], 0), Ok(0));
        assert_eq!(replay_steps([usize::MAX - 1, 1], 0), Ok(0));
    }

    #[test]
    fn test_replay_steps_zero_cost() {
        assert_eq!(
            replay_steps([0], 1),
            Err(KernelSchedulingError::Unsupported { reason: "extension operations without a positive replay cost" }),
        );
        assert_eq!(
            replay_steps([0], 0),
            Err(KernelSchedulingError::Unsupported { reason: "extension operations without a positive replay cost" }),
        );
    }
}
