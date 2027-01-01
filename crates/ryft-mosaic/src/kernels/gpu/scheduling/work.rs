//! Selects operations and their dependencies in a verified kernel before choosing a GPU schedule.
//!
//! Start at [`LoopWork::entry`] and follow each [`WorkLoop`] to its [body](WorkLoop::body). A handle identifies the
//! instruction in that particular use of the body. If two loops share a body, the same instruction can read different
//! tiles or update different sums in the two loops.
//!
//! A [product](WorkProduct) can be selected by position or by following the data. For example, a product that reads
//! the transpose of a matrix used by a sum can be found through its [reduction](WorkRegion::only_reduction). Follow
//! the [transpose](WorkValue::transpose_source) to the matrix, then ask [which update](WorkRegion::update_using_lhs)
//! uses it. This still finds the same sum when another sum moves earlier in the body.
//!
//! ```text
//!                              ┌─ transpose ─ product ─ reduction
//! projections ─ rows ─ matrix ─┤
//!                              └───────────── product ─ update
//! ```
//!
//! When the product takes block scales, [trace the codes and scales together](WorkValue::quantization_source) first.
//! Encoding a transpose can give different scales from transposing an encoding.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation, AtomId, EagerContext,
    FlatProgram, Instruction, InstructionId, Operation, Permutation, Region, RegionId, Typed, ValueId,
};
use ryft_kernels::{KernelOperation, KernelProducers, VerifiedKernel};

use crate::kernels::gpu::operations::{GpuExtension, GpuOperation};
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::{Error, source_hash};

/// The logical work of one [verified kernel](VerifiedKernel), independent of the target and the order of issue.
///
/// Handles borrow this index. Two indexes of the same kernel are interchangeable. A handle from a different kernel is
/// rejected even if both kernels have the same signature. Only the [source identity](Self::source_hash), region
/// paths and positions in the program are needed to resolve the selected instructions again.
#[derive(Debug)]
pub struct LoopWork {
    /// Digest of the kernel's semantic key and its loop pipeline hints. Two indexes with the same digest accept each
    /// other's handles.
    source_hash: [u8; 32],

    /// Program of the kernel with the original positions of all regions, instructions and atoms.
    body: FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<GpuOperation>>>,

    /// Producers and direct carry additions in the original verified program, indexed by region.
    producers: Vec<KernelProducers>,

    /// Result of [`VerifiedKernel::loop_bounds`] for each loop, namely the position of the counter in the loop state,
    /// its range and the position of any runtime limit. A loop without a proven counter has no entry.
    bounds: BTreeMap<InstructionId, (usize, Range<usize>, Option<usize>)>,

    /// Trip budgets for unit-step loops without a known start. Only copy scheduling accepts these loops.
    /// Admission must still prove non-negative indices and the addresses of all future tiles.
    runtime_starts: BTreeMap<InstructionId, usize>,
}

impl LoopWork {
    /// Indexes the verified program once per region. Shared bodies keep their original identities. A region path
    /// is created only when the caller descends into a particular loop.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Type`] if the kernel has no stable semantic key.
    pub fn new<Extension: GpuExtension>(kernel: &VerifiedKernel<'_, Extension>) -> Result<Self, Error> {
        let source_hash = source_hash(kernel)?;
        let body = kernel
            .definition()
            .body()
            .map_operations(|operation| operation.clone().map_extension(|extension| Ok(extension.operation())))?;

        let mut producers = Vec::with_capacity(body.regions().len());
        let mut bounds = BTreeMap::new();
        let mut runtime_starts = BTreeMap::new();
        for (region_index, region) in body.regions().iter().enumerate() {
            let region_id = RegionId::new(region_index);
            producers.push(kernel.producers(region_id).unwrap());
            for (index, instruction) in region.instructions().iter().enumerate() {
                let id = InstructionId::new(region_id, index);
                let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
                    continue;
                };
                if let Some(range) = kernel.loop_bounds(id) {
                    bounds.insert(id, range);
                } else if let Some((position, end, _)) = kernel.loop_induction(id) {
                    // The exclusive limit bounds the trip count only when the counter cannot start below zero.
                    let counter = instruction.inputs()[position];
                    let mut iterations = operation.iteration_bound().unwrap();
                    if region.atoms()[counter.index()].r#type().as_array_type()?.data_type().is_unsigned() {
                        iterations = iterations.min(end);
                    }
                    runtime_starts.insert(id, iterations);
                }
            }
        }

        Ok(Self { source_hash, body, producers, bounds, runtime_starts })
    }

    /// Returns the compiler's digest of the kernel's semantic key and its loop pipeline hints. The key preserves
    /// instruction order and the bindings of every attached region. Source locations and the schedule chosen for this
    /// kernel do not affect the digest.
    pub fn source_hash(&self) -> &[u8; 32] {
        &self.source_hash
    }

    /// Returns the entry region, which has no enclosing loops.
    pub fn entry(&self) -> WorkRegion<'_> {
        WorkRegion { work: self, id: self.body.entry(), path: Arc::default() }
    }

    /// Rejects an instruction of this kernel for a schedule of the kernel with digest `source`. Region paths and
    /// instruction positions identify work only within one kernel.
    pub(super) fn validate_source(&self, source: &[u8; 32], instruction: InstructionId) -> Result<(), Error> {
        if &self.source_hash != source {
            return Err(self.invalid(Some(instruction), "the instruction belongs to a different kernel".into()));
        }

        Ok(())
    }

    /// Associates a failed query with the responsible instruction when there is one.
    pub(super) fn invalid(&self, instruction: Option<InstructionId>, message: String) -> Error {
        let error = Error::Invalid { message };
        match instruction {
            Some(id) => error.at_instruction(id, self.body.instruction(id).unwrap().provenance()),
            None => error,
        }
    }
}

/// One use of the kernel's entry region or a loop body. All indices start at zero and count only the requested kind of
/// work directly in this region, excluding nested loops. Instruction order is the order before scheduling.
#[derive(Clone, Debug)]
pub struct WorkRegion<'o> {
    /// Index of the kernel, which resolves the region and every instruction in it.
    work: &'o LoopWork,

    /// Position of the region in the program. Two loops that share a body also share this identity.
    id: RegionId,

    /// Instructions that lead from the entry region to this use of the region, outermost first. The path is empty for
    /// the entry region. It can also pass through branches when a warp role covers structured control flow.
    path: Arc<[InstructionId]>,
}

impl<'o> WorkRegion<'o> {
    /// Returns the index that owns this region.
    pub fn work(&self) -> &'o LoopWork {
        self.work
    }

    /// Returns the region's identity in the original program. Several loops can share this identity.
    pub fn id(&self) -> RegionId {
        self.id
    }

    /// Returns the instructions of the enclosing loops, from the entry region to the immediate caller.
    pub fn path(&self) -> &[InstructionId] {
        &self.path
    }

    /// Returns the loop that entered this body along the selected path, or [`None`] for the entry region.
    pub fn enclosing_loop(&self) -> Option<WorkLoop<'o>> {
        let (&instruction, parents) = self.path.split_last()?;
        let region = Self { work: self.work, id: instruction.region(), path: parents.into() };
        Some(WorkLoop { region, index: instruction.index() })
    }

    /// Returns the direct [kernel loops](ArrayIrOperation::While) in instruction order.
    pub fn loops(&self) -> impl Iterator<Item = WorkLoop<'o>> + '_ {
        self.indices(|operation| matches!(operation, KernelOperation::Portable(ArrayIrOperation::While(_))))
            .map(|index| WorkLoop { region: self.clone(), index })
    }

    /// Returns the loop at `index`, or an error if the region contains too few loops.
    pub fn loop_at(&self, index: usize) -> Result<WorkLoop<'o>, Error> {
        self.loops().nth(index).ok_or_else(|| self.missing("loop", index))
    }

    /// Returns the unique direct loop. Fails if there are no loops or more than one.
    pub fn only_loop(&self) -> Result<WorkLoop<'o>, Error> {
        let mut loops = self.loops();
        let first = loops.next().ok_or_else(|| self.invalid("expected one direct loop, found none"))?;
        if let Some(second) = loops.next() {
            return Err(second.invalid("expected one direct loop, found multiple"));
        }
        Ok(first)
    }

    /// Returns the direct tile loads in instruction order.
    pub fn loads(&self) -> impl Iterator<Item = WorkLoad<'o>> + '_ {
        self.indices(|operation| matches!(operation, KernelOperation::TileLoad(_)))
            .map(|index| WorkLoad { region: self.clone(), index })
    }

    /// Returns the tile load at `index`, or an error if the region contains too few loads.
    pub fn load(&self, index: usize) -> Result<WorkLoad<'o>, Error> {
        self.loads().nth(index).ok_or_else(|| self.missing("tile load", index))
    }

    /// Returns the products in instruction order. Dense and block-scaled products share a single ordering.
    pub fn products(&self) -> impl Iterator<Item = WorkProduct<'o>> + '_ {
        self.indices(is_product).map(|index| WorkProduct { region: self.clone(), index })
    }

    /// Returns the product at `index`, or an error if the region contains too few products.
    pub fn product(&self, index: usize) -> Result<WorkProduct<'o>, Error> {
        self.products().nth(index).ok_or_else(|| self.missing("product", index))
    }

    /// Returns the products feeding other products directly or through pure computations in this region. A projection
    /// shared by several products appears once, in instruction order.
    pub fn projections(&self) -> impl Iterator<Item = WorkProduct<'o>> + '_ {
        let mut needed = vec![false; self.body().atoms().len()];
        for instruction in self.body().instructions().iter().rev() {
            if is_product(instruction.operation())
                || instruction.outputs().iter().any(|output| needed[output.index()]) && is_row_computation(instruction)
            {
                for input in instruction.inputs() {
                    needed[input.index()] = true;
                }
            }
        }
        self.products().filter(move |product| needed[product.output().atom.index()])
    }

    /// Returns the loop state in boundary order, including the counter and any unchanged captures. The entry region
    /// has no carries.
    pub fn carries(&self) -> impl ExactSizeIterator<Item = WorkCarry<'o>> + '_ {
        let count = if self.path.is_empty() { 0 } else { self.body().input_ids().len() };
        (0..count).map(|position| WorkCarry { region: self.clone(), position })
    }

    /// Returns the carry at `index`, or an error if the region contains too few carries.
    pub fn carry(&self, index: usize) -> Result<WorkCarry<'o>, Error> {
        self.carries().nth(index).ok_or_else(|| self.missing("carry", index))
    }

    /// Returns the additions that update a carry with a direct product, in addition order. As in
    /// [`KernelProducers::addition`], either input can be the old carry. Other changes to the state remain visible
    /// through [`Self::carries`].
    pub fn updates(&self) -> impl Iterator<Item = WorkUpdate<'o>> + '_ {
        let mut updates = self
            .carries()
            .filter_map(|carry| {
                let (index, contribution) = self.producers().addition(carry.position())?;
                let product = self.value(contribution).product()?;
                Some(WorkUpdate { carry, product, index })
            })
            .collect::<Vec<_>>();
        updates.sort_unstable_by_key(|update| update.index);
        updates.into_iter()
    }

    /// Returns the update at `index`, or an error if the region contains too few updates.
    pub fn update(&self, index: usize) -> Result<WorkUpdate<'o>, Error> {
        self.updates().nth(index).ok_or_else(|| self.missing("product update", index))
    }

    /// Finds the unique sum whose product reads `value` as its left-hand side input. A block-scaled product can match
    /// either its exact pair of codes and scales or the value from which that pair was encoded.
    ///
    /// # Errors
    ///
    /// Returns an error for a foreign value, a missing or ambiguous update, or a local encoding whose scales come
    /// from a different operation.
    pub fn update_using_lhs(&self, value: WorkValue<'o>) -> Result<WorkUpdate<'o>, Error> {
        self.validate_value(&value)?;

        let mut found = None;
        for update in self.updates() {
            let left = update.product.lhs();
            let encoded = value.scale.is_none() && left.scale.is_some() && left.is_encoded();
            if left != value && !(encoded && left.quantization_source()? == value) {
                continue;
            }

            if found.is_some() {
                return Err(self.work.invalid(
                    Some(update.instruction()),
                    "multiple product updates use this left-hand side input".into(),
                ));
            }

            found = Some(update);
        }

        found.ok_or_else(|| value.invalid("no product update uses this left-hand side input"))
    }

    /// Returns all tile stores in instruction order, including atomic additions and relaxed reductions.
    pub fn stores(&self) -> impl Iterator<Item = WorkStore<'o>> + '_ {
        self.indices(|operation| matches!(operation, KernelOperation::TileStore(_)))
            .map(|index| WorkStore { region: self.clone(), index })
    }

    /// Returns the tile store at `index`, or an error if the region contains too few stores.
    pub fn store(&self, index: usize) -> Result<WorkStore<'o>, Error> {
        self.stores().nth(index).ok_or_else(|| self.missing("tile store", index))
    }

    /// Returns only the tile stores that allow a relaxed reduction. Strict atomic additions are excluded.
    pub fn reductions(&self) -> impl Iterator<Item = WorkStore<'o>> + '_ {
        self.stores().filter(
            |store| matches!(store.operation(), KernelOperation::TileStore(operation) if operation.is_reduction()),
        )
    }

    /// Returns the unique relaxed reduction. Fails if there are no reductions or more than one.
    pub fn only_reduction(&self) -> Result<WorkStore<'o>, Error> {
        let mut reductions = self.reductions();
        let first = reductions.next().ok_or_else(|| self.invalid("expected one tile reduction, found none"))?;
        if let Some(second) = reductions.next() {
            return Err(self
                .work
                .invalid(Some(second.instruction()), "expected one tile reduction, found multiple".into()));
        }
        Ok(first)
    }

    /// Returns the pure array computations between inputs and products in program order. Constants and products
    /// are inputs to a row. Use [`Self::rows_feeding`] to include any quantization supplying codes and scales.
    pub fn rows(&self) -> impl Iterator<Item = WorkRow<'o>> + '_ {
        (0..self.body().instructions().len()).filter_map(|index| self.row_at(index))
    }

    /// Returns the direct computations that supply `value`, including conversions and any encoding of codes and
    /// scales. Stops at products, tile loads, reference reads, constants and region inputs. Each instruction occurs
    /// once in program order, even when several consumers share it.
    ///
    /// This query describes data dependencies. The selected GPU schedule must still prove it can evaluate the slice
    /// at the requested strip width and preserve the arithmetic within each row.
    ///
    /// # Errors
    ///
    /// Returns an error if `value` belongs to another region or path, or a dependency crosses a nested region
    /// or an effectful operation other than a load.
    pub fn rows_feeding(&self, value: WorkValue<'o>) -> Result<Vec<WorkRow<'o>>, Error> {
        self.validate_value(&value)?;

        let mut needed = vec![false; self.body().atoms().len()];
        needed[value.atom.index()] = true;
        if let Some(scale) = value.scale {
            needed[scale.index()] = true;
        }

        let mut rows = Vec::new();
        for (index, instruction) in self.body().instructions().iter().enumerate().rev() {
            if !instruction.outputs().iter().any(|output| needed[output.index()])
                || is_row_input(instruction.operation())
            {
                continue;
            }

            if !is_row_computation(instruction) {
                return Err(self.work.invalid(
                    Some(InstructionId::new(self.id, index)),
                    "row computation crosses a region or an effect".into(),
                ));
            }

            rows.push(WorkRow { region: self.clone(), index });
            for input in instruction.inputs() {
                needed[input.index()] = true;
            }
        }

        rows.reverse();
        Ok(rows)
    }

    /// Selects a row by its instruction index without scanning the preceding roles in the region.
    pub(super) fn row_at(&self, index: usize) -> Option<WorkRow<'o>> {
        let operation = self.body().instructions()[index].operation();
        if matches!(operation, KernelOperation::Portable(ArrayIrOperation::Array(_)))
            && !is_row_input(operation)
            && operation.effects().summary().is_pure()
        {
            Some(WorkRow { region: self.clone(), index })
        } else {
            None
        }
    }

    /// Extends the path while assigning a role to the instructions of a structured region. Branches are
    /// private to the role builder. Public handles descend only through loop bodies.
    pub(super) fn nested(&self, instruction: InstructionId, id: RegionId) -> Self {
        let mut path = self.path.to_vec();
        path.push(instruction);
        Self { work: self.work, id, path: path.into() }
    }

    /// Returns the region from the original position in the verified program.
    pub(super) fn body(&self) -> &'o Region<ArrayIrValue<Array>, KernelOperation<GpuOperation>> {
        &self.work.body.regions()[self.id.index()]
    }

    /// Returns the same producer index used by values and loop-carried updates.
    pub(super) fn producers(&self) -> &KernelProducers {
        &self.work.producers[self.id.index()]
    }

    /// Filters instructions without changing their positions in the original program.
    fn indices<'a>(
        &'a self,
        select: impl Fn(&KernelOperation<GpuOperation>) -> bool + 'a,
    ) -> impl Iterator<Item = usize> + 'a {
        self.body()
            .instructions()
            .iter()
            .enumerate()
            .filter_map(move |(index, instruction)| select(instruction.operation()).then_some(index))
    }

    /// Identifies one value in this use of the body.
    fn value(&self, atom: AtomId) -> WorkValue<'o> {
        WorkValue { region: self.clone(), atom, scale: None }
    }

    /// Checks the owning index and every enclosing loop before resolving a value in this region.
    fn validate_value(&self, value: &WorkValue<'_>) -> Result<(), Error> {
        if *self != value.region {
            return Err(value.invalid("value belongs to a different kernel or use of the loop body"));
        }
        Ok(())
    }

    /// Identifies the enclosing loop when a query fails without a more specific location.
    fn invalid(&self, message: &str) -> Error {
        self.work.invalid(self.path.last().copied(), message.to_owned())
    }

    /// Reports the missing kind and position in the caller's enumeration.
    fn missing(&self, kind: &str, index: usize) -> Error {
        self.invalid(&format!("no {kind} at index {index} in region `{}`", self.id))
    }
}

impl PartialEq for WorkRegion<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.work.source_hash == other.work.source_hash && self.id == other.id && self.path == other.path
    }
}

impl Eq for WorkRegion<'_> {}

/// Defines the common accessors of an instruction selected in one use of a region.
macro_rules! work_instruction {
    // Each handle stores its position in the verified instruction sequence, before filtering by operation.
    () => {
        /// Returns the index that owns this instruction.
        pub fn work(&self) -> &'o LoopWork {
            self.region.work()
        }

        /// Returns the use of the region containing this instruction.
        pub fn region(&self) -> &WorkRegion<'o> {
            &self.region
        }

        /// Returns the instructions of the enclosing loops, starting at the entry region.
        pub fn path(&self) -> &[InstructionId] {
            self.region.path()
        }

        /// Returns the original instruction identity. The [path](Self::path) distinguishes uses of a
        /// shared region.
        pub fn instruction(&self) -> InstructionId {
            InstructionId::new(self.region.id, self.index)
        }

        /// Returns the original portable or [`GpuOperation`] instruction.
        pub fn operation(&self) -> &'o KernelOperation<GpuOperation> {
            self.region.body().instructions()[self.index].operation()
        }

        /// Returns all inputs in instruction order, including any reference, index and scale inputs.
        pub fn inputs(&self) -> impl ExactSizeIterator<Item = WorkValue<'o>> + '_ {
            self.region.body().instructions()[self.index]
                .inputs()
                .iter()
                .map(|&atom| self.region.value(atom))
        }

        /// Returns all outputs in instruction order. Each output of a shared producer has a distinct identity.
        pub fn outputs(&self) -> impl ExactSizeIterator<Item = WorkValue<'o>> + '_ {
            self.region.body().instructions()[self.index]
                .outputs()
                .iter()
                .map(|&atom| self.region.value(atom))
        }
    };
}

/// One direct loop. Its inputs bind the [carries](WorkRegion::carries) of the selected body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkLoop<'o> {
    /// Use of the region that contains the loop instruction, as opposed to the body of the loop.
    region: WorkRegion<'o>,

    /// Position of the loop among all instructions of the region, not only among its loops.
    index: usize,
}

impl<'o> WorkLoop<'o> {
    work_instruction!();

    /// Returns the counter position, iteration range and optional runtime limit position proved by
    /// [`VerifiedKernel::loop_bounds`]. Returns [`None`] if the counter or its bounds could not be proved.
    pub fn bounds(&self) -> Option<(usize, Range<usize>, Option<usize>)> {
        self.work().bounds.get(&self.instruction()).cloned()
    }

    /// Returns the stage count set directly on the loop. [`None`] leaves the depth to the schedule.
    pub fn pipeline_stages(&self) -> Option<NonZeroUsize> {
        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = self.operation() else { unreachable!() };
        operation.pipeline_stages()
    }

    /// Enters this loop's body, preserving the path through the enclosing loops.
    pub fn body(&self) -> WorkRegion<'o> {
        let instruction = &self.region.body().instructions()[self.index];
        self.region.nested(self.instruction(), instruction.regions()[1])
    }

    /// Returns the maximum trip count used to size a ring before admission checks its tiles.
    pub(super) fn copy_iterations(&self) -> Option<usize> {
        self.bounds()
            .map(|(_, range, _)| range.len())
            .or_else(|| self.work().runtime_starts.get(&self.instruction()).copied())
    }

    /// Two-block schedules take ownership of one loop, including the stores after it.
    pub(super) fn validate_only_entry_loop(&self) -> Result<(), Error> {
        if !self.path().is_empty() || self.region.loops().count() != 1 {
            return Err(self.invalid("a two-block product schedule requires a single entry loop"));
        }
        Ok(())
    }

    /// Locates a scheduling conflict at the instruction that binds the loop state.
    pub(super) fn invalid(&self, message: impl Into<String>) -> Error {
        self.work().invalid(Some(self.instruction()), message.into())
    }
}

/// One tile load, including its original coordinates and padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkLoad<'o> {
    /// Use of the region that contains the load. A copy ring for the tile belongs to the loop that entered this region.
    region: WorkRegion<'o>,

    /// Position of the load among all instructions of the region, not only among its loads.
    index: usize,
}

impl<'o> WorkLoad<'o> {
    work_instruction!();

    /// Returns the loaded tile.
    pub fn output(&self) -> WorkValue<'o> {
        self.outputs().next().unwrap()
    }

    /// Locates a staging error at the original tile load.
    pub(super) fn invalid(&self, message: impl Into<String>) -> Error {
        self.work().invalid(Some(self.instruction()), message.into())
    }
}

/// One matrix product. Its two inputs retain the identities of the codes and scales when the product is block-scaled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkProduct<'o> {
    /// Use of the region that contains the product. It distinguishes the products of two loops that share a body.
    region: WorkRegion<'o>,

    /// Position of the product among all instructions of the region, not only among its products.
    index: usize,
}

impl<'o> WorkProduct<'o> {
    work_instruction!();

    /// Returns the left-hand side input with its optional scale.
    pub fn lhs(&self) -> WorkValue<'o> {
        self.input(0)
    }

    /// Returns the right-hand side input with its optional scale.
    pub fn rhs(&self) -> WorkValue<'o> {
        self.input(1)
    }

    /// Returns the instruction's output, including a fused addend or tensor scale when present.
    pub fn output(&self) -> WorkValue<'o> {
        self.outputs().next().unwrap()
    }

    /// Resolves each matrix and its scale from the operation's input convention. Warp and warpgroup products
    /// with an initial accumulator take it first. A portable scaled dot can omit either scale.
    fn input(&self, position: usize) -> WorkValue<'o> {
        let inputs = self.region.body().instructions()[self.index].inputs();
        if matches!(
            self.operation(),
            KernelOperation::Extension(GpuOperation::WarpMma | GpuOperation::Wgmma { accumulate: true }),
        ) {
            return self.region.value(inputs[1 + position]);
        }

        let mut value = self.region.value(inputs[position]);
        value.scale = match self.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ScaledDot(operation))) => {
                if position == 0 {
                    operation.has_lhs_scale().then(|| inputs[2])
                } else {
                    operation.has_rhs_scale().then(|| inputs[inputs.len() - 1])
                }
            }
            KernelOperation::Extension(
                GpuOperation::BlockScaledMatmul | GpuOperation::Nvfp4 { .. } | GpuOperation::Nvfp4Sparse { .. },
            ) => Some(inputs[2 + position]),
            _ => None,
        };
        value
    }
}

/// One position in the loop state, including unchanged captures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkCarry<'o> {
    /// Loop body that receives and returns the state. It is never the entry region, which has no carries.
    region: WorkRegion<'o>,

    /// Position in the state. The inputs of the loop and the inputs and outputs of its body share this index.
    position: usize,
}

impl<'o> WorkCarry<'o> {
    /// Returns the zero-based position in the loop's state.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Returns the initial value in the parent region. This binding can differ between two uses of one body.
    pub fn initial(&self) -> WorkValue<'o> {
        self.region.enclosing_loop().unwrap().inputs().nth(self.position).unwrap()
    }

    /// Returns the value at the start of an iteration.
    pub fn input(&self) -> WorkValue<'o> {
        self.region.value(self.region.body().input_ids()[self.position])
    }

    /// Returns the value passed to the next iteration or returned after the last iteration.
    pub fn output(&self) -> WorkValue<'o> {
        self.region.value(self.region.body().output_ids()[self.position])
    }
}

/// One addition of a product to a loop carry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkUpdate<'o> {
    /// Loop state that holds the running sum before and after the addition.
    carry: WorkCarry<'o>,

    /// Product added to the sum. It belongs to the same loop body as the carry.
    product: WorkProduct<'o>,

    /// Position of the addition, rather than the product, among all instructions of the loop body.
    index: usize,
}

impl<'o> WorkUpdate<'o> {
    /// Returns the instruction adding the contribution to the old sum.
    pub fn instruction(&self) -> InstructionId {
        InstructionId::new(self.carry.region.id, self.index)
    }

    /// Returns the state holding the sum.
    pub fn carry(&self) -> &WorkCarry<'o> {
        &self.carry
    }

    /// Returns the product that contributes to the sum.
    pub fn product(&self) -> WorkProduct<'o> {
        self.product.clone()
    }
}

/// One contribution to a [row computation](WorkRegion::rows_feeding). All outputs of a quantization stay together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkRow<'o> {
    /// Use of the region that contains the computation. A warp role records the path to it.
    region: WorkRegion<'o>,

    /// Position of the computation among all instructions of the region. A strip requires consecutive positions.
    index: usize,
}

impl<'o> WorkRow<'o> {
    work_instruction!();
}

/// A tile store, atomic addition or relaxed reduction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkStore<'o> {
    /// Use of the region that contains the store. A dependent launch requires the entry region.
    region: WorkRegion<'o>,

    /// Position of the store among all instructions of the region, not only among its stores.
    index: usize,
}

impl<'o> WorkStore<'o> {
    work_instruction!();

    /// Returns the tile written to the destination.
    pub fn input(&self) -> WorkValue<'o> {
        let KernelOperation::TileStore(store) = self.operation() else { unreachable!() };

        // Transform bindings follow the stored value when the destination is a view.
        self.inputs().nth(store.block_shape().len() + 1).unwrap()
    }

    /// Returns the direct product supplying this store. Fails at the store if another operation supplies its tile.
    pub fn product(&self) -> Result<WorkProduct<'o>, Error> {
        self.input().product().ok_or_else(|| {
            self.work().invalid(Some(self.instruction()), "tile store does not receive a direct product".into())
        })
    }

    /// Finds the product before any changes of tile layout. The product scheduler still has to verify the complete
    /// transformation and its destination during admission.
    pub(super) fn layout_product(&self) -> Result<WorkProduct<'o>, Error> {
        let mut value = self.input();
        while let Some(producer) = value.producer() {
            let instruction = &value.region.body().instructions()[producer.index()];
            if !matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::Reshape(_) | ArrayOperation::Transpose(_)
                ))
            ) {
                break;
            }
            value = value.region.value(instruction.inputs()[0]);
        }
        value.product().ok_or_else(|| {
            self.work()
                .invalid(Some(self.instruction()), "expected a product followed only by tile layout changes".into())
        })
    }
}

/// One value in a particular use of a region. The [left](WorkProduct::lhs) and [right](WorkProduct::rhs) inputs of a
/// scaled product also retain the corresponding scale so that traversing the graph can check both producers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkValue<'o> {
    /// Use of the region that defines the value. The same atom can hold different data in another use of the region.
    region: WorkRegion<'o>,

    /// Identity of the value within the region. For a block-scaled input, this is the array of codes.
    atom: AtomId,

    /// Scales paired with the codes, defined in the same region. Only [`WorkProduct::lhs`] and [`WorkProduct::rhs`] set
    /// this field, so the same codes reached in another way compare as a different value.
    scale: Option<AtomId>,
}

impl<'o> WorkValue<'o> {
    /// Returns the use of the region in which this value is defined.
    pub fn region(&self) -> &WorkRegion<'o> {
        &self.region
    }

    /// Returns the identity of this value in the program. For a scaled input, this identifies the codes.
    pub fn id(&self) -> ValueId {
        ValueId::new(self.region.id, self.atom)
    }

    /// Returns the scale of this product input, or [`None`] for a value without a scale.
    pub fn scale(&self) -> Option<Self> {
        self.scale.map(|atom| self.region.value(atom))
    }

    /// Returns the instruction producing the value, or [`None`] for a region input or a constant in the atom table.
    pub fn producer(&self) -> Option<InstructionId> {
        let index = self.region.producers().get(self.atom)?;
        Some(InstructionId::new(self.region.id, index))
    }

    /// Returns the matrix that was encoded to produce both the codes and their block scales.
    ///
    /// # Errors
    ///
    /// Fails if the input is unscaled, the codes and scales come from different instructions, or the encoding was
    /// performed outside this region. The caller must retain the exact pair when the source cannot be proved.
    pub fn quantization_source(&self) -> Result<Self, Error> {
        if let Some(scale) = self.scale
            && let Some(producer) = self.producer()
            && self.is_encoded()
        {
            let instruction = &self.region.body().instructions()[producer.index()];
            if instruction.outputs().starts_with(&[self.atom, scale]) {
                return Ok(self.region.value(instruction.inputs()[0]));
            }
        }

        Err(self.invalid("expected codes and scales from the same quantization"))
    }

    /// Returns the input of a transpose with the requested permutation. Negative axes count from the end.
    ///
    /// # Errors
    ///
    /// Fails if the requested permutation does not describe this transpose. For block-scaled products, first follow
    /// the pair to its [common source](Self::quantization_source).
    pub fn transpose_source(&self, permutation: impl Into<Permutation>) -> Result<Self, Error> {
        if self.scale.is_none()
            && let Some(producer) = self.producer()
        {
            let instruction = &self.region.body().instructions()[producer.index()];
            if let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Transpose(transpose))) =
                instruction.operation()
            {
                let rank = transpose.permutation().len();
                let axes = permutation
                    .into()
                    .normalize(rank)
                    .map_err(|error| Error::Type(error).at_instruction(producer, instruction.provenance()))?;
                if transpose.permutation().normalize(rank)? == axes {
                    return Ok(self.region.value(instruction.inputs()[0]));
                }
            }
        }

        Err(self.invalid("expected a direct transpose with the requested permutation"))
    }

    /// Recognizes an encoder that produces a pair of codes and block scales locally.
    fn is_encoded(&self) -> bool {
        self.producer().is_some_and(|producer| {
            matches!(
                self.region.body().instructions()[producer.index()].operation(),
                KernelOperation::Extension(GpuOperation::Quantization(
                    QuantizationOperation::Nvfp4Quantize { .. }
                        | QuantizationOperation::Nvfp4QuantizeWithMaximum(_)
                        | QuantizationOperation::Mxfp8Quantize
                ))
            )
        })
    }

    /// Returns the direct product producing this value, if there is one.
    fn product(&self) -> Option<WorkProduct<'o>> {
        let index = self.producer()?.index();
        is_product(self.region.body().instructions()[index].operation())
            .then(|| WorkProduct { region: self.region.clone(), index })
    }

    /// Reports a dependency failure at the producing instruction or the loop binding the value.
    fn invalid(&self, message: &str) -> Error {
        self.region
            .work
            .invalid(self.producer().or_else(|| self.region.path.last().copied()), message.to_owned())
    }
}

impl Typed for WorkValue<'_> {
    type Type = ArrayIrType;

    fn r#type(&self) -> Cow<'_, Self::Type> {
        self.region.body().atoms()[self.atom.index()].r#type()
    }
}

/// Recognizes direct array products, excluding instructions that operate on mutable accumulators.
fn is_product(operation: &KernelOperation<GpuOperation>) -> bool {
    matches!(
        operation,
        KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_)))
            | KernelOperation::Extension(
                GpuOperation::WarpMma
                    | GpuOperation::Wgmma { .. }
                    | GpuOperation::BlockScaledMatmul
                    | GpuOperation::Nvfp4 { .. }
                    | GpuOperation::Nvfp4Sparse { .. }
            )
    )
}

/// Stops a row slice at values supplied by other parts of the schedule or embedded in the kernel.
fn is_row_input(operation: &KernelOperation<GpuOperation>) -> bool {
    is_product(operation)
        || matches!(
            operation,
            KernelOperation::TileLoad(_)
                | KernelOperation::Portable(
                    ArrayIrOperation::ReferenceRead(_) | ArrayIrOperation::Array(ArrayOperation::Constant(_))
                )
        )
}

/// Checks whether a dependency can be followed locally without crossing control flow or observing mutable state.
fn is_row_computation(instruction: &Instruction<KernelOperation<GpuOperation>>) -> bool {
    instruction.regions().is_empty() && instruction.operation().effects().summary().is_pure()
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Add, ArrayType, ConstantOperation, Context, DataType, ReferenceRead, ReferenceWrite};
    use ryft_kernels::{Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess};
    use ryft_macros::kernel;

    use crate::kernels::gpu::authoring::tmem_scaled_matmul;
    use crate::kernels::gpu::quantization::mxfp8_quantize;
    use crate::kernels::gpu::tests::{
        dense_definition, product_loops, projection_definition, shared_product_loops, warp_mma_definition,
        wgmma_accumulate_definition,
    };

    use super::*;

    /// Encodes both orientations of a matrix and uses the wrong orientation of the scales in one reduction.
    fn encoded_products() -> LoopWork {
        /// Uses one dense projection and three scaled products.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn encoded(
            #[input(data_type = BF16, rank = 2)] matrix: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[output(data_type = F32, shape = [128, 128])] output: &mut Array,
        ) {
            let values = matrix.load();
            let updates = totals.tiles([128, 128]);
            let mut result = zeros::<f32>([128, 128]);
            let mut index = 0u32;

            #[bound(2)]
            while index < 2u32 {
                let projection = values.dot::<f32>(values);
                let (left, rows) = mxfp8_quantize(projection);
                let (transposed, columns) = mxfp8_quantize(projection.transpose([1, 0]));
                let right = left.transpose([1, 0]);

                result += tmem_scaled_matmul(left, right, rows, rows);
                updates.reduce_sum([index, 0u32], tmem_scaled_matmul(transposed, right, columns, rows));
                updates.reduce_sum([index, 0u32], tmem_scaled_matmul(transposed, right, rows, rows));
                index += 1u32;
            }

            output.store(result);
        }

        let definition = encoded::definition(
            &ArrayType::new_static(DataType::BF16, [128, 128]),
            &ArrayType::new_static(DataType::F32, [256, 128]),
        )
        .unwrap();
        LoopWork::new(&definition.verify().unwrap()).unwrap()
    }

    /// Feeds two sums and a reduction from the rows of two projections. The sum sharing its rows with the reduction
    /// comes first by default and second for an `ORDER` of one. For an `ORDER` of two both sums share them.
    fn projected_products<const ORDER: usize>() -> LoopWork {
        /// Reuses the input tile of each projection in one of the sums.
        #[kernel(crate = "ryft_kernels")]
        fn products<const ORDER: usize>(
            #[input(data_type = BF16, rank = 2)] matrix: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[output(data_type = F32, shape = [16, 16])] x: &mut Array,
            #[output(data_type = F32, shape = [16, 16])] y: &mut Array,
        ) {
            let values = matrix.load();
            let first_tiles = first.tiles([16, 16]).pad(0.0);
            let second_tiles = second.tiles([16, 16]).pad(0.0);
            let updates = totals.tiles([16, 16]);
            let mut first_sum = zeros::<f32>([16, 16]);
            let mut second_sum = zeros::<f32>([16, 16]);
            let mut index = 0u32;

            #[bound(2)]
            while index < 2u32 {
                let row = index;
                let a = first_tiles.load([row, 0u32]);
                let b = second_tiles.load([row, 0u32]);
                #[specialize]
                if ORDER == 1 {
                    index += 1u32;
                }

                let u = values.dot::<f32>(a.transpose([1, 0]));
                let v = values.dot::<f32>(b.transpose([1, 0]));
                let product = u * v;
                let shared = (product + product) as bf16;
                #[specialize]
                let other = if ORDER == 2 { shared } else { u as bf16 };
                #[specialize]
                if ORDER == 1 {
                    second_sum += other.dot::<f32>(b);
                    first_sum += shared.dot::<f32>(a);
                } else {
                    first_sum += shared.dot::<f32>(a);
                    second_sum += other.dot::<f32>(b);
                }

                updates.reduce_sum([row, 0u32], shared.transpose([1, 0]).dot::<f32>(values));
                #[specialize]
                if ORDER != 1 {
                    index += 1u32;
                }
            }

            x.store(first_sum);
            y.store(second_sum);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [16, 16]);
        let tiles = ArrayType::new_static(DataType::BF16, [32, 16]);
        let totals = ArrayType::new_static(DataType::F32, [32, 16]);
        let definition = products::definition::<ORDER>(&matrix, &tiles, &tiles, &totals).unwrap();
        LoopWork::new(&definition.verify().unwrap()).unwrap()
    }

    /// Checks both the instruction context and the exact cause attached by the work query.
    #[track_caller]
    fn assert_invalid(error: Error, instruction: InstructionId, expected: &str) {
        let Error::Instruction { location, source } = error else { panic!("expected a located error") };
        assert_eq!(location.instruction(), instruction);
        assert!(matches!(*source, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_loop_work_new() {
        let definition = product_loops::<64>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let repeated = LoopWork::new(&kernel).unwrap();
        assert_eq!(work.source_hash(), repeated.source_hash());
        assert_eq!(work.entry().id(), definition.body().entry());
        assert_eq!(work.entry().path(), &[]);

        // Handles from two indexes of the same kernel are interchangeable.
        let body = work.entry().loop_at(0).unwrap().body();
        let product = repeated.entry().loop_at(0).unwrap().body().product(0).unwrap();
        assert_eq!(product, body.product(0).unwrap());
        assert_eq!(body.rows_feeding(product.output()).unwrap(), []);

        // The same positions in a kernel with other shapes name different work.
        let other = LoopWork::new(&product_loops::<128>().verify().unwrap()).unwrap();
        let foreign = other.entry().loop_at(0).unwrap().body().product(0).unwrap();
        assert_eq!(foreign.instruction(), product.instruction());
        assert_invalid(
            body.rows_feeding(foreign.output()).unwrap_err(),
            foreign.instruction(),
            "value belongs to a different kernel or use of the loop body",
        );
    }

    #[test]
    fn test_loop_work_source_hash() {
        let definition = product_loops::<64>();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();

        // A loop hint changes the compiler binding while preserving the portable definition's semantic key.
        let body = definition
            .body()
            .map_operations(|operation| {
                let mut operation = operation.clone();
                if let KernelOperation::Portable(ArrayIrOperation::While(loop_operation)) = &mut operation {
                    *loop_operation = (*loop_operation).with_pipeline_stages(NonZeroUsize::new(3).unwrap());
                }
                Ok(operation)
            })
            .unwrap();
        let changed = KernelDefinition::new(definition.operation().clone(), body).unwrap();
        assert_eq!(definition.semantic_key().unwrap(), changed.semantic_key().unwrap());
        assert_ne!(work.source_hash(), LoopWork::new(&changed.verify().unwrap()).unwrap().source_hash());
    }

    #[test]
    fn test_work_region_enclosing_loop() {
        let definition = shared_product_loops();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let entry = work.entry();
        let first = entry.loop_at(0).unwrap();
        let second = entry.loop_at(1).unwrap();
        assert_eq!(entry.loops().collect::<Vec<_>>(), [first.clone(), second.clone()]);
        assert_eq!(entry.enclosing_loop(), None);
        assert_eq!(first.body().enclosing_loop(), Some(first.clone()));
        assert_eq!(second.body().enclosing_loop(), Some(second.clone()));

        // Both uses have the same instruction identity but different paths and different initial sums.
        let x = first.body().update(0).unwrap();
        let y = second.body().update(0).unwrap();
        assert_eq!(x.product().instruction(), y.product().instruction());
        assert_eq!(x.product().path(), &[first.instruction()]);
        assert_eq!(y.product().path(), &[second.instruction()]);
        assert_ne!(x.product(), y.product());
        assert_ne!(x.carry().initial(), y.carry().initial());
        assert_invalid(
            first.body().update_using_lhs(y.product().lhs()).unwrap_err(),
            second.instruction(),
            "value belongs to a different kernel or use of the loop body",
        );
    }

    #[test]
    fn test_work_region_only_loop() {
        let definition = product_loops::<64>();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let entry = work.entry();
        let second = entry.loop_at(1).unwrap();
        assert_invalid(
            entry.only_loop().unwrap_err(),
            second.instruction(),
            "expected one direct loop, found multiple",
        );
        assert_invalid(
            second.body().only_loop().unwrap_err(),
            second.instruction(),
            "expected one direct loop, found none",
        );
    }

    #[test]
    fn test_work_region_load() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let selected = work.entry().only_loop().unwrap();
        let body = selected.body();
        let first = body.load(0).unwrap();
        let second = body.load(1).unwrap();
        assert_eq!(body.loads().collect::<Vec<_>>(), [first.clone(), second.clone()]);
        assert_eq!(first.output().producer(), Some(first.instruction()));
        assert_ne!(first.output().id(), second.output().id());
        assert_invalid(
            body.load(2).unwrap_err(),
            selected.instruction(),
            &format!("no tile load at index 2 in region `{}`", body.id()),
        );
    }

    #[test]
    fn test_work_region_product() {
        let work = projected_products::<0>();
        let body = work.entry().only_loop().unwrap().body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        assert_eq!(body.products().count(), 5);
        assert_eq!(body.projections().collect::<Vec<_>>(), [first.clone(), second.clone()]);
        assert_eq!(first.rhs().transpose_source([1, 0]).unwrap(), body.load(0).unwrap().output());
        assert_eq!(second.rhs().transpose_source([1, 0]).unwrap(), body.load(1).unwrap().output());

        let store = body.only_reduction().unwrap();
        assert_eq!(body.store(0).unwrap(), store);
        assert_eq!(store.product().unwrap(), body.product(4).unwrap());
        assert_eq!(store.input(), body.product(4).unwrap().output());
    }

    #[test]
    fn test_work_region_carries() {
        let definition = product_loops::<64>();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        assert_eq!(work.entry().carries().len(), 0);

        let first = work.entry().loop_at(0).unwrap();
        let body = first.body();
        let carries = body.carries().collect::<Vec<_>>();
        assert_eq!(carries.iter().map(WorkCarry::initial).collect::<Vec<_>>(), first.inputs().collect::<Vec<_>>());

        // The two captured matrices keep their values. The counter and sum advance on each iteration.
        assert_eq!(carries.iter().filter(|carry| carry.input() == carry.output()).count(), 2);
        let update = body.update(0).unwrap();
        assert_eq!(update.carry(), &carries[update.carry().position()]);
        assert_eq!(update.carry().output().producer(), Some(update.instruction()));
    }

    #[test]
    fn test_work_region_updates() {
        let definition = projection_definition::<1, 32, 2>(32, 32);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let first = work.entry().loop_at(0).unwrap();
        let body = first.body();

        // Multiplying the old sum by a scale before adding a product changes the recurrence.
        let product = body.product(1).unwrap();
        assert_eq!(body.updates().next(), None);
        assert_invalid(
            body.update_using_lhs(product.lhs()).unwrap_err(),
            product.lhs().producer().unwrap(),
            "no product update uses this left-hand side input",
        );
    }

    #[test]
    fn test_work_region_update_using_lhs() {
        let original = projected_products::<0>();
        let body = original.entry().only_loop().unwrap().body();
        let reduced = body.only_reduction().unwrap().product().unwrap();
        let weight = reduced.lhs().transpose_source([1, 0]).unwrap();
        let update = body.update_using_lhs(weight).unwrap();
        assert_eq!(update.product(), body.product(2).unwrap());
        assert_eq!(update.carry(), &body.carry(update.carry().position()).unwrap());

        // The counter advances before the projections and the two additions trade places.
        let changed = projected_products::<1>();
        assert_ne!(original.source_hash(), changed.source_hash());
        let reordered = changed.entry().only_loop().unwrap().body();
        let reduced = reordered.only_reduction().unwrap().product().unwrap();
        let weight = reduced.lhs().transpose_source([-1, -2]).unwrap();
        let other = reordered.update_using_lhs(weight).unwrap();
        assert_ne!(body.product(0).unwrap().instruction(), reordered.product(0).unwrap().instruction());
        assert_eq!(other.product(), reordered.product(3).unwrap());
        assert_eq!(other, reordered.update(1).unwrap());
    }

    #[test]
    fn test_work_region_update_using_lhs_ambiguous() {
        let work = projected_products::<2>();
        let body = work.entry().only_loop().unwrap().body();
        let input = body.update(0).unwrap().product().lhs();
        assert_invalid(
            body.update_using_lhs(input).unwrap_err(),
            body.update(1).unwrap().instruction(),
            "multiple product updates use this left-hand side input",
        );
    }

    #[test]
    fn test_work_region_only_reduction() {
        let definition = product_loops::<64>();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let first = work.entry().loop_at(0).unwrap();
        assert_invalid(
            first.body().only_reduction().unwrap_err(),
            first.instruction(),
            "expected one tile reduction, found none",
        );

        let work = encoded_products();
        let body = work.entry().only_loop().unwrap().body();
        assert_invalid(
            body.only_reduction().unwrap_err(),
            body.store(1).unwrap().instruction(),
            "expected one tile reduction, found multiple",
        );
    }

    #[test]
    fn test_work_region_rows() {
        let array = ArrayType::new_static(DataType::I32, [2]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let input = &references[0];
            let bias = ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![1i32, 2])?));
            let bias = input.context().bind(ArrayIrOperation::Array(bias), vec![], &[])?.remove(0);
            input.write(&input.read()?.add(&bias)?)
        })
        .unwrap();

        // A dense constant can require a single writer. Only the addition can be assigned to a row role.
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let entry = work.entry();
        let rows = entry.rows().collect::<Vec<_>>();
        let [add] = rows.as_slice() else { panic!() };
        assert_eq!(entry.rows_feeding(add.outputs().next().unwrap()).unwrap(), rows);
    }

    #[test]
    fn test_work_region_rows_feeding() {
        let work = projected_products::<0>();
        let body = work.entry().only_loop().unwrap().body();
        let input = body.update(0).unwrap().product().lhs();
        let rows = body.rows_feeding(input.clone()).unwrap();
        let [multiply, add, convert] = rows.as_slice() else { panic!() };

        // The shared expression feeds both inputs of the addition and appears once in the slice.
        assert_eq!(
            multiply.inputs().collect::<Vec<_>>(),
            [body.product(0).unwrap().output(), body.product(1).unwrap().output()]
        );
        let shared = multiply.outputs().next().unwrap();
        assert_eq!(add.inputs().collect::<Vec<_>>(), [shared.clone(), shared]);
        assert_eq!(convert.inputs().next(), add.outputs().next());
        assert_eq!(convert.outputs().next(), Some(input));
        assert_eq!(body.rows_feeding(body.product(0).unwrap().output()).unwrap(), []);
    }

    #[test]
    fn test_work_region_rows_feeding_nested_loop() {
        let definition = product_loops::<64>();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let first = work.entry().loop_at(0).unwrap();
        let output = first.outputs().next().unwrap();
        assert_invalid(
            work.entry().rows_feeding(output).unwrap_err(),
            first.instruction(),
            "row computation crosses a region or an effect",
        );
    }

    #[test]
    fn test_work_loop_bounds() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let selected = work.entry().only_loop().unwrap();
        assert_eq!(selected.bounds(), kernel.loop_bounds(selected.instruction()));
        assert!(matches!(selected.bounds(), Some((_, range, Some(_))) if range == (0..3)));
    }

    #[test]
    fn test_work_loop_pipeline_stages() {
        let definition = shared_product_loops();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let entry = work.entry();
        assert_eq!(entry.loop_at(0).unwrap().pipeline_stages(), Some(NonZeroUsize::MIN));
        assert_eq!(entry.loop_at(1).unwrap().pipeline_stages(), None);
    }

    #[test]
    fn test_work_loop_copy_iterations() {
        /// A signed counter starting at -5 can run all four iterations before reaching 1.
        #[kernel(crate = "ryft_kernels")]
        fn advance(
            #[input(data_type = I64, rank = 0)] start: &Array,
            #[output(data_type = I64, shape = [])] output: &mut Array,
        ) {
            let mut signed = start.load();
            let mut unsigned = signed as u32;

            #[bound(4)]
            while signed < 1i64 {
                signed += 1i64;
            }

            #[bound(4)]
            while unsigned < 1u32 {
                unsigned += 1u32;
            }

            output.store(signed + unsigned as i64);
        }

        let definition = advance::definition(&ArrayType::scalar(DataType::I64)).unwrap();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let entry = work.entry();
        assert_eq!(entry.loop_at(0).unwrap().copy_iterations(), Some(4));
        assert_eq!(entry.loop_at(1).unwrap().copy_iterations(), Some(1));
    }

    #[test]
    fn test_work_product_lhs() {
        let definition = dense_definition();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let product = work.entry().product(0).unwrap();
        let inputs = product.inputs().collect::<Vec<_>>();

        // A fused tensor scale and addend follow the two block scales.
        assert_eq!(inputs.len(), 6);
        assert_eq!(product.lhs().id(), inputs[0].id());
        assert_eq!(product.rhs().id(), inputs[1].id());
        assert_eq!(product.lhs().scale().as_ref(), Some(&inputs[2]));
        assert_eq!(product.rhs().scale().as_ref(), Some(&inputs[3]));
        assert_eq!(*product.output().r#type(), ArrayIrType::Array(ArrayType::new_static(DataType::F32, [16, 8])));
    }

    #[test]
    fn test_work_product_lhs_after_accumulator() {
        for definition in
            [warp_mma_definition([DataType::BF16; 2]), wgmma_accumulate_definition(64, [DataType::BF16; 2])]
        {
            let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
            let product = work.entry().product(0).unwrap();
            let inputs = product.inputs().collect::<Vec<_>>();
            assert_eq!(product.lhs(), inputs[1]);
            assert_eq!(product.rhs(), inputs[2]);
        }
    }

    #[test]
    fn test_work_value_quantization_source() {
        let work = encoded_products();
        let body = work.entry().only_loop().unwrap().body();
        let left = body.store(0).unwrap().product().unwrap().lhs();
        let source = left.quantization_source().unwrap().transpose_source([1, 0]).unwrap();
        let update = body.update_using_lhs(source).unwrap();
        assert_eq!(update.product(), body.product(1).unwrap());
        assert_eq!(body.product(2).unwrap().lhs(), left);

        let rows = body.rows_feeding(update.product().lhs()).unwrap();
        let [encode] = rows.as_slice() else { panic!() };
        assert_eq!(encode.inputs().next().unwrap(), body.product(0).unwrap().output());
        assert_eq!(encode.outputs().nth(1).unwrap(), update.product().lhs().scale().unwrap());
        for output in encode.outputs() {
            assert_eq!(output.producer(), Some(encode.instruction()));
        }

        // The other reduction supplies scales from the untransposed matrix. Equal shapes do not prove shared origin.
        let other = body.store(1).unwrap().product().unwrap().lhs();
        assert_eq!(left.id(), other.id());
        assert_ne!(left, other);
        assert_invalid(
            other.quantization_source().unwrap_err(),
            other.producer().unwrap(),
            "expected codes and scales from the same quantization",
        );
    }

    #[test]
    fn test_work_value_transpose_source() {
        let work = encoded_products();
        let body = work.entry().only_loop().unwrap().body();
        let left = body.store(0).unwrap().product().unwrap().lhs();
        assert_invalid(
            left.transpose_source([1, 0]).unwrap_err(),
            left.producer().unwrap(),
            "expected a direct transpose with the requested permutation",
        );

        let transposed = left.quantization_source().unwrap();
        assert_eq!(transposed.transpose_source([1, 0]).unwrap(), body.product(0).unwrap().output());
        assert_invalid(
            transposed.transpose_source([0, 1]).unwrap_err(),
            transposed.producer().unwrap(),
            "expected a direct transpose with the requested permutation",
        );
    }
}
