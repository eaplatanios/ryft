//! Reads the values, indices and layouts of a portable definition and keeps track of the instructions that a schedule
//! implements.
//!
//! The bindings start from the stores of a definition and follow its values backwards through a [`Dataflow`].
//! Each instruction that they assign to a part of the schedule is covered. At the end, [`Dataflow::finish`] reports
//! the first instruction that no part implements, so the schedule cannot silently drop work of the definition.
//!
//! An instruction only counts as understood if all of its attributes and types are. The functions here therefore
//! reject an attribute that they do not interpret, unless it has its default value. In particular, [`Dataflow::shape`]
//! has no result for an array with a layout, a memory or a sharding, and an index must fit its integer type.
//!
//! Indices of windows and masks become [`Affine`] functions of the grid coordinates and the loop counter. The bindings
//! then compare them with the coordinate functions of the schedule at every point.
//!
//! The number of visits is such a function too, unless it depends on the length of a sequence.
//! [`Dataflow::visits_for_length`] then compares it with the schedule for every length, and the indices treat it as
//! another variable.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Add, Mul, Range, Sub};

use ryft_core::{
    AddOperation, Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, Atom,
    ComparisonDirection, ConvertElementTypeOperation, DataType, DimensionOperation, DimensionValue, DivOperation,
    Instruction, InstructionId, MaxOperation, MulOperation, Operation, Region, RegionId, Reshape, ReshapeOperation,
    SubOperation, Transpose, Typed, ValueId,
};
use ryft_kernels::{
    BlockWindow, GridExecution, KernelCompilationError, KernelInstructionLocation, KernelOperation, KernelParameter,
    KernelProducers, VerifiedKernel,
};

use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::portable::{Elementwise, ElementwiseArithmetic, ElementwiseSource};

/// Name of the compiler in errors.
const OWNER: &str = "ptx attention";

/// Result of matching a definition.
pub(super) type Result<T> = std::result::Result<T, KernelCompilationError<Error>>;

/// Integer function of the grid coordinates, the loop counter, the position in a vector and the number of visits.
///
/// All arithmetic saturates. Numbers of this size are outside every limit of an index, so they are always rejected.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Affine {
    /// Value where all variables are zero.
    constant: i64,

    /// Factors of the variables.
    coefficients: [i64; Self::VARIABLES],
}

impl Affine {
    /// Number of variables. The first three are the coordinates of the grid.
    pub(super) const VARIABLES: usize = 6;

    /// Variable that counts the visits of the loop.
    pub(super) const VISIT: usize = 3;

    /// Variable that counts the elements of a vector.
    pub(super) const ELEMENT: usize = 4;

    /// Number of visits of the loop, if it depends on the length of the sequence.
    pub(super) const VISITS: usize = 5;

    /// Returns a constant function.
    pub(super) fn constant(constant: i64) -> Self {
        Self { constant, coefficients: [0; Self::VARIABLES] }
    }

    /// Returns one of the variables.
    fn variable(variable: usize) -> Self {
        let mut coefficients = [0; Self::VARIABLES];
        coefficients[variable] = 1;
        Self { constant: 0, coefficients }
    }

    /// Returns the factor of a variable.
    pub(super) fn coefficient(&self, variable: usize) -> i64 {
        self.coefficients[variable]
    }

    /// Returns the function without one of its variables.
    pub(super) fn without(mut self, variable: usize) -> Self {
        self.coefficients[variable] = 0;
        self
    }

    /// Evaluates the function.
    pub(super) fn at(&self, point: &[i64; Self::VARIABLES]) -> i64 {
        let terms = self.coefficients.iter().zip(point).map(|(factor, value)| factor.saturating_mul(*value));
        terms.fold(self.constant, i64::saturating_add)
    }

    /// Returns the smallest and the largest value while each variable is below its extent.
    fn range(&self, extents: &[i64; Self::VARIABLES]) -> (i64, i64) {
        let last = |extent: &i64| (extent - 1).max(0);
        let ends = self.coefficients.iter().zip(extents).map(|(factor, extent)| factor.saturating_mul(last(extent)));
        ends.fold((self.constant, self.constant), |(low, high), end| {
            (low.saturating_add(end.min(0)), high.saturating_add(end.max(0)))
        })
    }

    /// Combines two functions term by term.
    fn zip(self, other: Self, combine: impl Fn(i64, i64) -> i64) -> Self {
        let mut coefficients = self.coefficients;
        for (first, second) in coefficients.iter_mut().zip(other.coefficients) {
            *first = combine(*first, second);
        }

        Self { constant: combine(self.constant, other.constant), coefficients }
    }

    /// Returns the value of a constant function.
    fn as_constant(&self) -> Option<i64> {
        (self.coefficients == [0; Self::VARIABLES]).then_some(self.constant)
    }
}

impl Add for Affine {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        self.zip(other, i64::saturating_add)
    }
}

impl Sub for Affine {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self.zip(other, i64::saturating_sub)
    }
}

impl Mul<i64> for Affine {
    type Output = Self;

    fn mul(self, factor: i64) -> Self {
        self.zip(self, |value, _| value.saturating_mul(factor))
    }
}

/// Instruction of a verified definition.
pub(super) type DefinitionInstruction = Instruction<KernelOperation>;

/// Only loop of a definition.
#[derive(Copy, Clone, Debug)]
struct Loop {
    /// Loop in the entry region.
    instruction: InstructionId,

    /// Region of one visit.
    body: RegionId,

    /// Position of the counter in the loop state.
    counter: usize,

    /// Position of the number of visits in the loop state.
    limit: usize,

    /// Exclusive upper bound of the counter.
    bound: usize,
}

/// Values of a definition with at most one loop, and the instructions that the schedule implements so far.
pub(super) struct Dataflow<'o> {
    /// Definition.
    kernel: VerifiedKernel<'o>,

    /// Producers of the values of each region.
    producers: Vec<KernelProducers>,

    /// Loop, if any.
    step: Option<Loop>,

    /// Exclusive upper bounds of the variables of an [`Affine`] function.
    extents: [i64; Affine::VARIABLES],

    /// Instructions that the schedule implements.
    covered: BTreeSet<InstructionId>,

    /// Indices that have to be non-negative and less than a limit at every point.
    limits: Vec<(Affine, i64)>,

    /// Values and the ones that take their places in [`Self::reads`].
    equivalents: BTreeMap<ValueId, ValueId>,

    /// Largest length of the sequence if the last parameter is this length.
    largest_length: Option<u32>,

    /// Number of visits, if it depends on the length of the sequence.
    count: Option<ValueId>,
}

impl<'o> Dataflow<'o> {
    /// Indexes a definition with a static grid of at most three dimensions, whose points can run in any order.
    ///
    /// # Errors
    ///
    /// Returns an error for any other grid, for several loops, and for a loop that does not count its visits from zero
    /// to a limit.
    pub(super) fn new(kernel: VerifiedKernel<'o>) -> Result<Self> {
        let program = kernel.definition().body();
        let producers = (0..program.regions().len()).map(|region| kernel.producers(RegionId::new(region)).unwrap());
        let mut this = Self {
            kernel,
            producers: producers.collect(),
            step: None,
            extents: [1; Affine::VARIABLES],
            covered: BTreeSet::new(),
            limits: Vec::new(),
            equivalents: BTreeMap::new(),
            largest_length: None,
            count: None,
        };

        let grid = this.grid();
        if grid.is_empty() || grid.len() > Affine::VISIT {
            return Err(mismatch("grid", "one to three static dimensions"));
        }

        let axes = kernel.definition().operation().grid().axes();
        if axes.iter().any(|axis| axis.execution() != GridExecution::Parallel) {
            return Err(mismatch("grid", "points that can run in any order"));
        }

        for (extent, size) in this.extents.iter_mut().zip(grid) {
            *extent = size as i64;
        }

        let loops = this.instructions(program.entry(), |operation| {
            matches!(operation, KernelOperation::Portable(ArrayIrOperation::While(_)))
        });

        for instruction in loops {
            let (Some((counter, Range { start: 0, end: bound }, Some(limit))), &[condition, body], None) =
                (kernel.loop_bounds(instruction), this.instruction(instruction).regions(), this.step)
            else {
                let capability = "one loop whose `U32` or `I64` counter runs from zero to a limit in the loop state";
                return Err(this.unsupported(instruction, capability));
            };

            this.step = Some(Loop { instruction, body, counter, limit, bound });
            this.extents[Affine::VISIT] = bound as i64;

            // The loop bounds prove that the condition only compares the counter, and that the body adds one to it.
            this.cover(instruction);
            for index in 0..this.region(condition).instructions().len() {
                this.cover(InstructionId::new(condition, index));
            }

            let next = ValueId::new(body, this.region(body).output_ids()[counter]);
            let increment = this.producer(next).unwrap();
            this.cover(increment);
        }

        Ok(this)
    }

    /// Returns the parameters without the length of the sequence.
    pub(super) fn parameters(&self) -> &'o [KernelParameter] {
        let parameters = self.kernel.definition().operation().parameters();
        &parameters[..parameters.len() - usize::from(self.largest_length.is_some())]
    }

    /// Returns the grid.
    pub(super) fn grid(&self) -> Vec<usize> {
        self.kernel.definition().operation().grid().static_extents().unwrap_or_default()
    }

    /// Returns the region outside the loop.
    pub(super) fn entry(&self) -> RegionId {
        self.kernel.definition().body().entry()
    }

    /// Returns the region of one visit, or the entry region without a loop.
    pub(super) fn body(&self) -> RegionId {
        self.step.map_or(self.entry(), |step| step.body)
    }

    /// Returns the instructions of a region whose operation satisfies `filter`.
    pub(super) fn instructions(
        &self,
        region: RegionId,
        filter: impl Fn(&KernelOperation) -> bool,
    ) -> Vec<InstructionId> {
        let instructions = self.region(region).instructions().iter().enumerate();
        let selected = instructions.filter(|(_, instruction)| filter(instruction.operation()));
        selected.map(|(index, _)| InstructionId::new(region, index)).collect()
    }

    /// Returns an instruction.
    pub(super) fn instruction(&self, id: InstructionId) -> &'o DefinitionInstruction {
        &self.region(id.region()).instructions()[id.index()]
    }

    /// Returns the operation on arrays that an instruction applies, if it is one.
    pub(super) fn array_operation(&self, id: InstructionId) -> Option<&'o ArrayOperation<Array>> {
        match self.instruction(id).operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) => Some(operation),
            _ => None,
        }
    }

    /// Returns the only instruction of a region whose operation on arrays satisfies `filter`.
    pub(super) fn find(
        &self,
        region: RegionId,
        subject: &'static str,
        filter: impl Fn(&ArrayOperation<Array>, InstructionId) -> bool,
    ) -> Result<InstructionId> {
        let candidates = self.instructions(region, |_| true).into_iter();
        one(candidates.filter(|id| self.array_operation(*id).is_some_and(|operation| filter(operation, *id))), subject)
    }

    /// Returns whether the schedule already covers an instruction.
    pub(super) fn is_covered(&self, id: InstructionId) -> bool {
        self.covered.contains(&id)
    }

    /// Returns the instruction that produces a value.
    pub(super) fn producer(&self, value: ValueId) -> Option<InstructionId> {
        let index = self.producers[value.region().index()].get(value.atom())?;
        Some(InstructionId::new(value.region(), index))
    }

    /// Returns an input of an instruction. A value that the loop never changes is replaced by its value before the
    /// loop.
    pub(super) fn input(&self, id: InstructionId, position: usize) -> ValueId {
        self.resolve(ValueId::new(id.region(), self.instruction(id).inputs()[position]))
    }

    /// Returns the first output of an instruction.
    pub(super) fn output(&self, id: InstructionId) -> ValueId {
        ValueId::new(id.region(), self.instruction(id).outputs()[0])
    }

    /// Returns the element type and the extents of an array whose type has no other properties.
    pub(super) fn shape(&self, value: ValueId) -> Option<(DataType, Vec<usize>)> {
        let r#type = self.region(value.region()).atoms()[value.atom().index()].r#type();
        let r#type = r#type.as_array_type().ok()?;
        let shape = (r#type.data_type(), r#type.static_dimensions()?);
        (*r#type == ArrayType::new_static(shape.0, shape.1.clone())).then_some(shape)
    }

    /// Returns the number of visits.
    pub(super) fn visits(&mut self) -> Result<Affine> {
        let Some(step) = self.step else { return Ok(Affine::constant(1)) };
        let count = self.input(step.instruction, step.limit);
        let count = self.affine(count)?;
        if count.range(&self.extents).1 > step.bound as i64 {
            return Err(self.unsupported(step.instruction, "a bound that never ends the loop early"));
        }

        Ok(count)
    }

    /// Declares that the last parameter is the length of the sequence, which is at most `largest`. It is no longer one
    /// of the [`Self::parameters`].
    pub(super) fn set_length(&mut self, largest: u32) {
        self.largest_length = Some(largest);
    }

    /// Covers the load of the length of the sequence if a value is this length, and returns whether it is.
    pub(super) fn is_length(&mut self, value: ValueId) -> bool {
        let value = self.resolve(value);
        let is_length = self.largest_length.is_some() && self.read(value) == Some(self.parameters().len());
        if is_length {
            self.covered.extend(self.producer(value));
        }

        is_length
    }

    /// Covers the computation of a number of visits that depends on the length of the sequence, and returns it as a
    /// variable. It must be equal to `expected` for each value of the last grid coordinate and each length, which are
    /// the arguments of the function, and must not depend on the other coordinates.
    pub(super) fn visits_for_length(&mut self, expected: impl Fn(u32, u32) -> u32) -> Result<Affine> {
        let (Some(step), Some(largest)) = (self.step, self.largest_length) else {
            return Err(mismatch("loop", "a loop whose visits depend on the length of the sequence"));
        };

        let count = self.input(step.instruction, step.limit);
        let lengths = (0..=i64::from(largest)).collect::<Vec<_>>();
        for coordinate in 0..self.grid().last().map_or(0, |extent| *extent as u32) {
            let counts = self.evaluate(count, i64::from(coordinate), &lengths)?;
            let is_expected = |(length, count): (u32, &i64)| {
                *count == i64::from(expected(coordinate, length)) && *count <= step.bound as i64
            };

            if !(0..).zip(&counts).all(is_expected) {
                return Err(self.unsupported(step.instruction, "the visits of the schedule for each length"));
            }
        }

        self.count = Some(count);
        self.extents[Affine::VISITS] = step.bound as i64 + 1;
        Ok(Affine::variable(Affine::VISITS))
    }

    /// Returns whether the results of [`Self::affine`] are correct at a point. Otherwise, the definition clips a tile
    /// at the end of an array, or an integer wraps around.
    pub(super) fn is_exact(&self, point: &[i64; Affine::VARIABLES]) -> bool {
        self.limits.iter().all(|(index, limit)| (0..*limit).contains(&index.at(point)))
    }

    /// Marks an instruction as implemented.
    pub(super) fn cover(&mut self, id: InstructionId) {
        self.covered.insert(id);
    }

    /// Marks an instruction as implemented by a part of the schedule that does its work only once.
    ///
    /// # Errors
    ///
    /// Returns an error if another part already implements the instruction.
    pub(super) fn claim(&mut self, id: InstructionId) -> Result<()> {
        if !self.covered.insert(id) {
            return Err(self.unsupported(id, "one role in the schedule"));
        }

        Ok(())
    }

    /// Checks that the schedule implements every instruction.
    pub(super) fn finish(&self) -> Result<()> {
        for region in (0..self.producers.len()).map(RegionId::new) {
            for id in self.instructions(region, |_| true) {
                if !self.covered.contains(&id) {
                    return Err(self.unsupported(id, "a role in the schedule"));
                }
            }
        }

        Ok(())
    }

    /// Returns the position of the parameter that a reference stands for.
    pub(super) fn parameter(&self, reference: ValueId) -> Option<usize> {
        let program = self.kernel.definition().body();
        (reference.region() == program.entry())
            .then(|| program.input_ids().iter().position(|input| *input == reference.atom()))
            .flatten()
    }

    /// Returns the window of a parameter at the given grid coordinates.
    pub(super) fn window(&self, parameter: usize, coordinates: &[i64]) -> Result<BlockWindow> {
        let parameter = &self.parameters()[parameter];
        let coordinates = coordinates.iter().map(|&value| DimensionValue::constant(value as usize).unwrap());
        let shape = parameter.r#type().static_dimensions().unwrap_or_default();
        parameter
            .mapping()
            .evaluate(&coordinates.collect::<Vec<_>>(), &shape)
            .map_err(|error| mismatch("parameter", error.to_string()))
    }

    /// Returns the position of the loop state from which a value after the loop comes, if it is a result of the loop.
    pub(super) fn carry(&self, value: ValueId) -> Option<usize> {
        let step = self.step?;
        (self.producer(value) == Some(step.instruction))
            .then(|| self.instruction(step.instruction).outputs().iter().position(|output| *output == value.atom()))
            .flatten()
    }

    /// Returns the results of the loop, whose positions are the ones of the loop state.
    pub(super) fn results(&self) -> Vec<ValueId> {
        let outputs = self.step.map_or(&[][..], |step| self.instruction(step.instruction).outputs());
        outputs.iter().map(|output| ValueId::new(self.entry(), *output)).collect()
    }

    /// Returns the value with which a part of the loop state starts.
    pub(super) fn start(&self, carry: usize) -> ValueId {
        self.input(self.step.unwrap().instruction, carry)
    }

    /// Returns a part of the loop state at the start and at the end of a visit.
    pub(super) fn state(&self, carry: usize) -> [ValueId; 2] {
        let body = self.region(self.body());
        [body.input_ids()[carry], body.output_ids()[carry]].map(|value| ValueId::new(self.body(), value))
    }

    /// Covers the zeros with which a sum in the loop state starts, its multiplication by a factor and the addition of
    /// a term in each visit. Returns the factor and the term.
    pub(super) fn scaled_sum(&mut self, carry: usize) -> Result<[ValueId; 2]> {
        self.cover_zeros(carry)?;
        let [start, end] = self.state(carry);
        let loop_instruction = self.step.unwrap().instruction;
        let error = || self.unsupported(loop_instruction, "sums that are scaled and grow once per visit");

        // Both operations are commutative, so each input can come first.
        let is_addition = |id: &InstructionId| self.array_operation(*id).is_some_and(is_addition);
        let addition = self.producer(end).filter(is_addition).ok_or_else(error)?;
        let matches = [0, 1].into_iter().filter_map(|scaled| {
            let id = self.producer(self.input(addition, scaled))?;
            self.array_operation(id).filter(|operation| is_multiplication(operation))?;
            let sum = [0, 1].into_iter().find(|position| self.input(id, *position) == start)?;
            Some((id, [self.input(id, 1 - sum), self.input(addition, 1 - scaled)]))
        });

        let (multiplication, result) = matches.collect::<Vec<_>>().pop().ok_or_else(error)?;

        // Each row has one factor, and nothing else is broadcast.
        let (data_type, extents) = self.shape(start).ok_or_else(error)?;
        let factors = (data_type, vec![extents[0], 1]);
        let sums = (data_type, extents);
        if data_type != DataType::F32
            || result.map(|value| self.shape(value)) != [Some(factors), Some(sums.clone())]
            || self.shape(self.output(multiplication)) != Some(sums)
        {
            return Err(error());
        }

        self.claim(addition)?;
        self.claim(multiplication)?;
        Ok(result)
    }

    /// Covers the addition that updates a sum in the loop state and the zeros with which the sum starts. Returns the
    /// value that each visit adds.
    pub(super) fn accumulated(&mut self, carry: usize) -> Result<ValueId> {
        self.cover_zeros(carry)?;
        let step = self.step.unwrap();
        let [start, _] = self.state(carry);
        let addition = self.producers[step.body.index()].addition(carry).filter(|(addition, value)| {
            let is_addition = self.array_operation(InstructionId::new(step.body, *addition)).is_some_and(is_addition);
            let term = self.shape(ValueId::new(step.body, *value));
            is_addition && term == self.shape(start) && term.is_some_and(|(data_type, _)| data_type == DataType::F32)
        });

        let (addition, value) =
            addition.ok_or_else(|| self.unsupported(step.instruction, "sums that grow once per visit"))?;
        self.claim(InstructionId::new(step.body, addition))?;
        Ok(self.resolve(ValueId::new(step.body, value)))
    }

    /// Covers the zeros with which a sum in the loop state starts.
    fn cover_zeros(&mut self, carry: usize) -> Result<()> {
        let start = self.producer(self.start(carry)).filter(|start| {
            matches!(
                self.instruction(*start).operation(),
                KernelOperation::Portable(ArrayIrOperation::Zero(_) | ArrayIrOperation::Array(ArrayOperation::Zero(_)))
            )
        });

        let start = start.ok_or_else(|| self.unsupported(self.step.unwrap().instruction, "sums that start at zero"))?;
        self.cover(start);
        Ok(())
    }

    /// Covers the rounding of an `F32` matrix to `BF16` and returns its input.
    pub(super) fn rounded(&mut self, value: ValueId) -> Result<ValueId> {
        let id = self.producer(value).ok_or_else(|| mismatch("matrix", "a conversion to `BF16`"))?;
        match self.array_operation(id) {
            Some(ArrayOperation::ConvertElementType(conversion))
                if *conversion == ConvertElementTypeOperation::new(DataType::BF16, false)
                    && self.shape(self.input(id, 0)).is_some_and(|(data_type, _)| data_type == DataType::F32) =>
            {
                self.claim(id)?;
                Ok(self.input(id, 0))
            }
            _ => Err(self.unsupported(id, "a conversion to `BF16`")),
        }
    }

    /// Covers the changes of layout between a value and its origin. Returns the first value with another origin, and
    /// the position in it of each element of `value`, both in row-major order.
    pub(super) fn arrangement(&mut self, value: ValueId) -> Result<(ValueId, Vec<u32>)> {
        let (source, changes) = self.origin(value);
        self.covered.extend(&changes);

        // Moving the positions instead of the elements shows where each element ends up.
        let (_, shape) = self.shape(source).ok_or_else(|| mismatch("matrix", "a static shape"))?;
        let positions = (0..shape.iter().product::<usize>() as u32).collect::<Vec<_>>();
        let r#type = ArrayType::new_static(DataType::U32, shape);
        let mut positions = Array::from_elements(r#type, &positions).unwrap();

        for id in changes.into_iter().rev() {
            positions = match self.array_operation(id) {
                Some(ArrayOperation::Reshape(change)) => positions.reshape(change.output_shape().clone()),
                Some(ArrayOperation::Transpose(change)) => positions.transpose(change.permutation()),
                _ => unreachable!("only these operations change a layout"),
            }
            .map_err(|error| self.unsupported(id, error.to_string()))?;
        }

        Ok((source, positions.elements().unwrap()))
    }

    /// Lets [`Self::reads`] treat `value` as `replacement`, and covers the load of `replacement` if it is a parameter.
    pub(super) fn set_equivalent(&mut self, value: ValueId, replacement: ValueId) {
        self.equivalents.insert(value, replacement);
        self.covered.extend(self.producer(replacement).filter(|_| self.read(replacement).is_some()));
    }

    /// Returns the parameters that a value of the entry region depends on. Each one comes with the last value that has
    /// the elements of the parameter in some layout.
    pub(super) fn reads(&self, value: ValueId) -> Vec<(usize, ValueId)> {
        let mut pending = vec![value];
        let mut visited = BTreeSet::new();
        let mut reads = Vec::new();

        while let Some(value) = pending.pop() {
            if !visited.insert(value) {
                continue;
            }

            let source = self.origin(value).0;
            let source = self.equivalents.get(&source).copied().unwrap_or(source);
            if let Some(parameter) = self.read(source) {
                reads.push((parameter, value));
            } else if let Some(id) = self.producer(value) {
                pending.extend((0..self.instruction(id).inputs().len()).map(|position| self.input(id, position)));
            }
        }

        reads
    }

    /// Returns the position of the parameter whose complete window a value holds, if any.
    pub(super) fn read(&self, value: ValueId) -> Option<usize> {
        let id = self.producer(value)?;
        match self.instruction(id).operation() {
            KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read)) if read.transforms().is_empty() => {
                self.parameter(self.input(id, 0))
            }
            _ => None,
        }
    }

    /// Returns whether a value depends on another one without crossing `barriers`.
    pub(super) fn depends(&self, value: ValueId, source: ValueId, barriers: &[InstructionId]) -> bool {
        let mut pending = vec![value];
        let mut visited = BTreeSet::new();
        while let Some(value) = pending.pop() {
            if value == source {
                return true;
            }

            if let Some(id) = self.producer(value).filter(|id| !barriers.contains(id) && visited.insert(*id)) {
                pending.extend((0..self.instruction(id).inputs().len()).map(|position| self.input(id, position)));
            }
        }

        false
    }

    /// Extracts a formula from values of one region without covering its instructions.
    pub(super) fn formula(
        &self,
        sources: &[(ValueId, ElementwiseSource)],
        output: ValueId,
        arithmetic: ElementwiseArithmetic,
    ) -> Result<Elementwise> {
        let region = output.region();
        if sources.iter().any(|(source, _)| source.region() != region) {
            return Err(mismatch("formula", "values of the same region"));
        }

        let sources = sources.iter().map(|(source, meaning)| (source.atom(), *meaning)).collect::<Vec<_>>();
        Elementwise::extract(&self.kernel, region, &sources, output.atom(), arithmetic)
    }

    /// Covers the computation of an integer, or of a vector that grows by a constant from element to element.
    ///
    /// The result assumes that every number fits its type, so that no integer wraps around, and that no index is
    /// clipped. The conditions that do not follow from the extents of the grid have to be checked with
    /// [`Self::is_exact`].
    pub(super) fn affine(&mut self, value: ValueId) -> Result<Affine> {
        let value = self.resolve(value);
        let atom = &self.region(value.region()).atoms()[value.atom().index()];
        if let Atom::Constant(constant) = atom {
            let constant =
                integer(constant).ok_or_else(|| mismatch("constant", "a scalar of the type `U32` or `I64`"))?;
            return Ok(Affine::constant(constant));
        }

        if self.count == Some(value) {
            return Ok(Affine::variable(Affine::VISITS));
        }

        let Some(id) = self.producer(value) else {
            if self
                .step
                .is_some_and(|step| value == ValueId::new(step.body, self.region(step.body).input_ids()[step.counter]))
            {
                return Ok(Affine::variable(Affine::VISIT));
            }

            // A verified definition has no scalars after the coordinates, because it needs none before its launch.
            let parameters = self.kernel.definition().operation().parameters().len();
            let coordinate = self.parameter(value).and_then(|position| position.checked_sub(parameters));
            return coordinate.map(Affine::variable).ok_or_else(|| mismatch("index", "a coordinate of the grid"));
        };

        let KernelOperation::Portable(operation) = self.instruction(id).operation() else {
            return Err(self.unsupported(id, "an integer operation"));
        };

        // A vector with one element would otherwise look like one that grows from element to element.
        let (extents, range) = self.integers(value).ok_or_else(|| self.unsupported(id, "integers in one dimension"))?;
        let is_aligned = |input| match self.integers(input) {
            Some((inputs, _)) => inputs.is_empty() || inputs == extents,
            None => false,
        };

        if !(0..self.instruction(id).inputs().len()).all(|position| is_aligned(self.input(id, position))) {
            return Err(self.unsupported(id, "integer inputs with one element for each result or a single one"));
        }

        self.cover(id);
        let result = match operation {
            ArrayIrOperation::Iota(iota) | ArrayIrOperation::Array(ArrayOperation::Iota(iota))
                if iota.dimension() == 0 && extents.len() == 1 =>
            {
                let element = &mut self.extents[Affine::ELEMENT];
                *element = (*element).max(extents[0] as i64);
                Some(Affine::variable(Affine::ELEMENT))
            }
            ArrayIrOperation::DimensionToScalar(_) | ArrayIrOperation::DimensionFromScalar(_) => {
                Some(self.affine(self.input(id, 0))?)
            }
            ArrayIrOperation::Array(ArrayOperation::ConvertElementType(conversion)) if !conversion.bitcast() => {
                Some(self.affine(self.input(id, 0))?)
            }
            ArrayIrOperation::Array(ArrayOperation::Add(operation)) if *operation == AddOperation::default() => {
                Some(self.affine(self.input(id, 0))? + self.affine(self.input(id, 1))?)
            }
            ArrayIrOperation::Array(ArrayOperation::Sub(operation)) if *operation == SubOperation::default() => {
                Some(self.affine(self.input(id, 0))? - self.affine(self.input(id, 1))?)
            }
            ArrayIrOperation::Array(ArrayOperation::Mul(_))
            | ArrayIrOperation::Dimension(DimensionOperation::Mul(_))
                if self.array_operation(id).is_none_or(is_multiplication) =>
            {
                let (first, second) = (self.affine(self.input(id, 0))?, self.affine(self.input(id, 1))?);
                match (first.as_constant(), second.as_constant()) {
                    (_, Some(factor)) => Some(first * factor),
                    (Some(factor), None) => Some(second * factor),
                    (None, None) => None,
                }
            }
            ArrayIrOperation::Dimension(DimensionOperation::Min(_)) => {
                let (index, limit) = (self.affine(self.input(id, 0))?, self.affine(self.input(id, 1))?);
                limit.as_constant().map(|limit| {
                    self.require(index, limit);
                    index
                })
            }
            _ => None,
        };

        // The definition computes most indices with 32-bit integers, which must not wrap.
        let result = result.ok_or_else(|| self.unsupported(id, "an affine index"))?;
        self.require(result - Affine::constant(range.start), range.end - range.start);
        Ok(result)
    }

    /// Evaluates an integer of the entry region for each of the given lengths at one value of the last grid coordinate,
    /// and covers its computation.
    fn evaluate(&mut self, value: ValueId, coordinate: i64, lengths: &[i64]) -> Result<Vec<i64>> {
        if self.is_length(value) {
            return Ok(lengths.to_vec());
        }

        let Some(id) = self.producer(value) else {
            let function = self.affine(value)?;
            let last = self.grid().len() - 1;
            if function.without(last).as_constant().is_none() {
                return Err(mismatch("loop", "visits that only depend on the last coordinate and the length"));
            }

            let mut point = [0; Affine::VARIABLES];
            point[last] = coordinate;
            return Ok(vec![function.at(&point); lengths.len()]);
        };

        self.cover(id);
        let operation = self.instruction(id).operation();
        let mut input = |position| self.evaluate(self.input(id, position), coordinate, lengths);
        let combine = |first: Vec<i64>, second: Vec<i64>, function: fn(i64, i64) -> i64| {
            first.into_iter().zip(second).map(|(first, second)| function(first, second)).collect::<Vec<_>>()
        };

        let result = match operation {
            KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => Some(input(0)?),
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) => match operation {
                ArrayOperation::ConvertElementType(conversion) if !conversion.bitcast() => Some(input(0)?),
                ArrayOperation::Add(_) if is_addition(operation) => Some(combine(input(0)?, input(1)?, |a, b| a + b)),
                ArrayOperation::Mul(_) if is_multiplication(operation) => {
                    Some(combine(input(0)?, input(1)?, i64::saturating_mul))
                }
                ArrayOperation::Div(division) if *division == DivOperation::default() => {
                    let (dividends, divisors) = (input(0)?, input(1)?);
                    divisors.iter().all(|divisor| *divisor > 0).then(|| combine(dividends, divisors, |a, b| a / b))
                }
                ArrayOperation::Max(maximum) if *maximum == MaxOperation::default() => {
                    Some(combine(input(0)?, input(1)?, i64::max))
                }
                ArrayOperation::Compare(comparison) if comparison.direction() == ComparisonDirection::LessThan => {
                    Some(combine(input(0)?, input(1)?, |a, b| i64::from(a < b)))
                }
                ArrayOperation::Select(_) => {
                    let (accepted, rejected) = (input(1)?, input(2)?);
                    let values = input(0)?.into_iter().zip(accepted.into_iter().zip(rejected));
                    Some(values.map(|(condition, (a, b))| if condition == 1 { a } else { b }).collect())
                }
                _ => None,
            },
            _ => None,
        };

        // The definition computes most of these numbers with 32-bit integers, which must not wrap.
        let is_scalar = self.shape(self.output(id)).is_some_and(|(data_type, extents)| {
            matches!(data_type, DataType::U32 | DataType::I64 | DataType::Boolean) && extents.is_empty()
        });

        result
            .filter(|values| is_scalar && values.iter().all(|value| (0..1 << 32).contains(value)))
            .ok_or_else(|| self.unsupported(id, "a scalar below 2³² that follows from the length"))
    }

    /// Returns the extents of an integer or of a vector of integers, and the non-negative numbers below `2^32` that
    /// its type can represent.
    fn integers(&self, value: ValueId) -> Option<(Vec<usize>, Range<i64>)> {
        let limit = |bits: usize| 1 << bits.min(32);
        let atom = &self.region(value.region()).atoms()[value.atom().index()];
        if let ArrayIrType::Dimension(dimension) = &*atom.r#type() {
            let (low, high) = dimension.bounds().representable_extent_range().ok()?;
            return Some((vec![], low as i64..(high as i64).saturating_add(1).min(limit(32))));
        }

        let (data_type, extents) = self.shape(value)?;
        let bits = data_type.bit_width() - usize::from(data_type.is_signed());
        (data_type.is_integer() && extents.len() <= 1).then(|| (extents, 0..limit(bits)))
    }

    /// Adds a limit unless the extents of the variables already imply it.
    fn require(&mut self, index: Affine, limit: i64) {
        // The visits of a cluster can depend on its position, which these extents do not express.
        let (low, high) = index.range(&self.extents);
        if low >= 0 && high < limit {
            return;
        }

        // An index is monotonic in the elements of a vector, so the first and the last one are sufficient.
        let (first, step) = (index.without(Affine::ELEMENT), index.coefficient(Affine::ELEMENT));
        for end in [first, first + Affine::constant(step * (self.extents[Affine::ELEMENT] - 1))] {
            if !self.limits.contains(&(end, limit)) {
                self.limits.push((end, limit));
            }
        }
    }

    /// Returns an error about an instruction that does not match the schedule.
    pub(super) fn unsupported(
        &self,
        id: InstructionId,
        capability: impl Into<String>,
    ) -> KernelCompilationError<Error> {
        let instruction = self.instruction(id);
        KernelCompilationError::Unsupported {
            owner: OWNER.into(),
            operation: instruction.operation().name(),
            requested: "definition".into(),
            capability: capability.into(),
            location: Some(Box::new(KernelInstructionLocation::new(id, instruction.provenance().clone()))),
            source: None,
        }
    }

    /// Follows a value back through changes of its layout. Returns the first value with another origin and the
    /// changes, starting with the last one.
    fn origin(&self, value: ValueId) -> (ValueId, Vec<InstructionId>) {
        let mut source = value;
        let mut changes = Vec::new();
        while let Some(id) = self.producer(source) {
            let is_change = match self.array_operation(id) {
                Some(ArrayOperation::Reshape(change)) => {
                    *change == ReshapeOperation::new(change.input_shape().clone(), change.output_shape().clone())
                }
                Some(ArrayOperation::Transpose(_)) => true,
                _ => false,
            };

            if !is_change {
                break;
            }

            changes.push(id);
            source = self.input(id, 0);
        }

        (source, changes)
    }

    /// Replaces a value that the loop never changes by its value before the loop.
    fn resolve(&self, value: ValueId) -> ValueId {
        let Some(step) = self.step.filter(|step| step.body == value.region()) else { return value };
        let body = self.region(step.body);
        match body.input_ids().iter().position(|input| *input == value.atom()) {
            Some(position) if body.output_ids()[position] == value.atom() => self.input(step.instruction, position),
            _ => value,
        }
    }

    /// Returns a region.
    fn region(&self, region: RegionId) -> &'o Region<ArrayIrValue<Array>, KernelOperation> {
        self.kernel.definition().body().region(region).unwrap()
    }
}

/// Returns whether an operation is a sum of two arrays.
fn is_addition(operation: &ArrayOperation<Array>) -> bool {
    matches!(operation, ArrayOperation::Add(addition) if *addition == AddOperation::default())
}

/// Returns whether an operation is a product of the elements of two arrays.
fn is_multiplication(operation: &ArrayOperation<Array>) -> bool {
    matches!(operation, ArrayOperation::Mul(multiplication) if *multiplication == MulOperation::default())
}

/// Returns an error that does not belong to a single instruction.
pub(super) fn mismatch(subject: &'static str, capability: impl Into<String>) -> KernelCompilationError<Error> {
    KernelCompilationError::unsupported(OWNER, subject, "definition", capability)
}

/// Returns the only match and distinguishes missing and ambiguous matches.
pub(super) fn one<T>(candidates: impl IntoIterator<Item = T>, subject: &'static str) -> Result<T> {
    let mut candidates = candidates.into_iter();
    let candidate = candidates.next().ok_or_else(|| mismatch(subject, "a match"))?;
    if candidates.next().is_some() {
        return Err(mismatch(subject, "a unique match"));
    }

    Ok(candidate)
}

/// Returns the integer in a constant scalar.
fn integer(value: &ArrayIrValue<Array>) -> Option<i64> {
    match value {
        ArrayIrValue::Array(array) => {
            let elements = match array.r#type().data_type() {
                DataType::U32 => array.elements::<u32>().ok()?.into_iter().map(i64::from).collect(),
                DataType::I64 => array.elements::<i64>().ok()?,
                _ => return None,
            };

            <[i64; 1]>::try_from(elements).ok().map(|[value]| value)
        }
        ArrayIrValue::Dimension(dimension) => i64::try_from(dimension.extent()).ok(),
        ArrayIrValue::Reference(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use ryft_kernels::KernelDefinition;
    use ryft_macros::kernel;

    use super::*;

    /// Adds the tiles from the row of the grid on, and stores the transposed sum.
    #[kernel(crate = "ryft_kernels", grid(row = 4))]
    fn sums(#[input(data_type = F32, rank = 2)] values: &Array, #[inout(data_type = F32, rank = 2)] total: &mut Array) {
        let tiles = values.tiles([2, 8]).pad(0.0);
        let updates = total.tiles([8, 2]);
        let count = 4u32 - (row as u32);
        let mut sum = zeros::<f32>([2, 8]);
        let mut visit = 0u32;
        #[bound(4)]
        while visit < count {
            sum += tiles.load([(row as u32) + visit, 0u32]);
            visit += 1u32;
        }

        updates.reduce_sum([0u32, 0u32], sum.transpose([1, 0]));
    }

    /// Loads the tile whose row is computed as `CONVERSION` selects, after 100 rows for each point of the grid.
    #[kernel(crate = "ryft_kernels", grid(row = 4))]
    fn converted<const CONVERSION: usize>(
        #[input(data_type = F32, rank = 2)] values: &Array,
        #[output(data_type = F32, shape = [4, 8], block = [1, 8], index = [row, 0])] outputs: &mut Array,
    ) {
        let first = (row as u32) * 100u32;
        #[specialize]
        let index = if CONVERSION == 0 {
            (first as u8) as u32
        } else if CONVERSION == 1 {
            (first as i8) as u32
        } else if CONVERSION == 2 {
            (first as i64) as u32
        } else if CONVERSION == 4 {
            ((row as i32) * 100i32) as u32
        } else {
            (first as f32) as u32
        };

        let tiles = values.tiles([1, 8]).pad(0.0);
        outputs.store(tiles.load([index, 0u32]));
    }

    /// Copies one row after the other.
    #[kernel(crate = "ryft_kernels", grid(row = sequential(4)))]
    fn ordered(
        #[input(data_type = F32, rank = 2, block = [1, 8], index = [row, 0])] values: &Array,
        #[output(data_type = F32, shape = [4, 8], block = [1, 8], index = [row, 0])] outputs: &mut Array,
    ) {
        outputs.store(values.load());
    }

    /// Counts the visits of its loop with 32-bit signed integers.
    #[kernel(crate = "ryft_kernels", grid(row = 4))]
    fn signed(#[output(data_type = F32, shape = [4, 8], block = [1, 8], index = [row, 0])] outputs: &mut Array) {
        let count = 4i32 - (row as i32);
        let mut sum = zeros::<f32>([1, 8]);
        let mut visit = 0i32;
        #[bound(4)]
        while visit < count {
            sum += 1.0f32.broadcast([1, 8], []);
            visit += 1i32;
        }

        outputs.store(sum);
    }

    /// Counts its visits from a length. The count is correct if `DEFECT` is zero. Any other value selects one change.
    #[kernel(crate = "ryft_kernels", grid(row = 2, tile = 4))]
    fn counted<const DEFECT: usize>(
        #[output(data_type = F32, shape = [8, 8], block = [1, 8], index = [row * 4 + tile, 0])] outputs: &mut Array,
        #[input(data_type = U32, rank = 0)] length: &Array,
    ) {
        let end = length.load();
        let first = (tile as u32) * 8u32;
        #[specialize]
        let blocks = if DEFECT == 1 {
            (end + 6u32) / 8u32
        } else if DEFECT == 2 {
            ((end + (row as u32)) + 7u32) / 8u32
        } else if DEFECT == 3 {
            (end * 268435456u32) / 268435456u32
        } else if DEFECT == 4 {
            (end + 7u32) / first
        } else {
            (end + 7u32) / 8u32
        };
        #[specialize]
        let count = if DEFECT == 5 {
            blocks.maximum(1u32)
        } else if DEFECT == 6 {
            select(first < end, blocks, 0u32)
        } else {
            select(first < end, blocks.maximum(1u32), 1u32)
        };

        let mut sum = zeros::<f32>([1, 8]);
        let mut visit = 0u32;
        #[bound(4)]
        while visit < count {
            sum += 1.0f32.broadcast([1, 8], []);
            visit += 1u32;
        }

        outputs.store(sum);
    }

    /// Returns the definition of [`sums`].
    fn definition() -> KernelDefinition {
        let values = ArrayType::new_static(DataType::F32, [8, 8]);
        sums::definition(&values, &ArrayType::new_static(DataType::F32, [8, 2])).unwrap()
    }

    /// Returns the only instruction of the region with the given name.
    fn find(flow: &Dataflow, region: RegionId, name: &str) -> InstructionId {
        one(flow.instructions(region, |operation| operation.name() == name), "instruction").unwrap()
    }

    #[test]
    fn test_affine() {
        let visit = Affine::variable(Affine::VISIT);
        let index = Affine::variable(0) * 3 - visit * 2 + Affine::constant(7);
        assert_eq!(index.at(&[5, 0, 0, 4, 0, 0]), 14);
        assert_eq!(index.range(&[6, 1, 1, 5, 1, 1]), (-1, 22));
        assert_eq!((index.coefficient(0), index.coefficient(Affine::VISIT)), (3, -2));
        assert_eq!(index.without(0).without(Affine::VISIT).as_constant(), Some(7));
        assert_eq!(index.as_constant(), None);

        // Numbers that exceed 64 bits stay outside every limit.
        let index = Affine::variable(0) * i64::MAX * 4 + Affine::constant(i64::MAX);
        assert_eq!((index.at(&[2, 0, 0, 0, 0, 0]), index.range(&[3, 1, 1, 1, 1, 1])), (i64::MAX, (i64::MAX, i64::MAX)));
    }

    #[test]
    fn test_dataflow_new() {
        let definition = ordered::definition(&ArrayType::new_static(DataType::F32, [4, 8])).unwrap();
        let error = Dataflow::new(definition.verify().unwrap()).err().unwrap().to_string();
        assert!(error.contains("points that can run in any order"), "{error}");
        let error = Dataflow::new(signed::definition().unwrap().verify().unwrap()).err().unwrap().to_string();
        assert!(error.contains("`U32` or `I64` counter"), "{error}");
    }

    #[test]
    fn test_dataflow_visits() {
        let definition = definition();
        let mut flow = Dataflow::new(definition.verify().unwrap()).unwrap();
        assert_eq!((flow.grid(), flow.parameters().len()), (vec![4], 2));
        assert_eq!(flow.visits().unwrap(), Affine::constant(4) - Affine::variable(0));
    }

    #[test]
    fn test_dataflow_visits_for_length() {
        /// Compares the count for lengths up to `largest`.
        fn bind<const DEFECT: usize>(largest: u32) -> std::result::Result<Affine, String> {
            let definition = counted::definition::<DEFECT>(&ArrayType::new_static(DataType::U32, [])).unwrap();
            let mut flow = Dataflow::new(definition.verify().unwrap()).unwrap();
            flow.set_length(largest);
            let expected = |tile, length: u32| if 8 * tile < length { length.div_ceil(8) } else { 1 };
            flow.visits_for_length(expected).map_err(|error| error.to_string())
        }

        assert_eq!(bind::<0>(32), Ok(Affine::variable(Affine::VISITS)));
        let schedule = "the visits of the schedule for each length";
        for (name, result, expected) in [
            ("more visits than the bound", bind::<0>(33), schedule),
            ("one visit too few", bind::<1>(32), schedule),
            ("other coordinate", bind::<2>(32), "visits that only depend on the last coordinate and the length"),
            ("overflow", bind::<3>(32), "a scalar below 2³² that follows from the length"),
            ("division by zero", bind::<4>(32), "a scalar below 2³² that follows from the length"),
            ("visits for padding", bind::<5>(32), schedule),
            ("no visit for padding", bind::<6>(32), schedule),
        ] {
            assert!(result.as_ref().is_err_and(|error| error.contains(expected)), "{name}: {result:?}");
        }
    }

    #[test]
    fn test_dataflow_affine() {
        let definition = definition();
        let mut flow = Dataflow::new(definition.verify().unwrap()).unwrap();
        let load = find(&flow, flow.body(), "tile_load");
        let start = flow.affine(flow.input(load, 1)).unwrap();
        assert_eq!(start, (Affine::variable(0) + Affine::variable(Affine::VISIT)) * 2);
        assert!(flow.is_exact(&[1, 0, 0, 2, 0, 0]));
        assert!(!flow.is_exact(&[1, 0, 0, 3, 0, 0]));

        let error = flow.affine(flow.output(load)).unwrap_err();
        assert!(error.to_string().contains("an integer operation"), "{error}");
    }

    #[test]
    fn test_dataflow_affine_conversions() {
        // Returns the row of the loaded tile, and the points at which it fits all integer types on the way.
        let row = |definition: KernelDefinition| {
            let mut flow = Dataflow::new(definition.verify().unwrap()).unwrap();
            let load = find(&flow, flow.entry(), "tile_load");
            let index = flow.affine(flow.input(load, 1))?;
            Ok((index, [0, 1, 2, 3].map(|row| flow.is_exact(&[row, 0, 0, 0, 0, 0]))))
        };

        let values = ArrayType::new_static(DataType::F32, [400, 8]);
        let expected = Affine::variable(0) * 100;
        for (definition, is_exact) in [
            (converted::definition::<0>(&values), [true, true, true, false]),
            (converted::definition::<1>(&values), [true, true, false, false]),
            (converted::definition::<2>(&values), [true; 4]),
        ] {
            assert_eq!(row(definition.unwrap()).unwrap(), (expected, is_exact));
        }

        // A detour through a floating-point number can round.
        let error: Result<_> = row(converted::definition::<3>(&values).unwrap());
        let error = error.unwrap_err().to_string();
        assert!(error.contains("`convert_element_type`") && error.contains("integer inputs"), "{error}");
        let error: Result<_> = row(converted::definition::<4>(&values).unwrap());
        assert!(error.unwrap_err().to_string().contains("a scalar of the type `U32` or `I64`"));
    }

    #[test]
    fn test_dataflow_finish() {
        let definition = definition();
        let mut flow = Dataflow::new(definition.verify().unwrap()).unwrap();
        let store = find(&flow, flow.entry(), "tile_store");
        flow.claim(store).unwrap();
        assert!(flow.claim(store).unwrap_err().to_string().contains("one role in the schedule"));
        for position in [1, 2] {
            flow.affine(flow.input(store, position)).unwrap();
        }

        assert_eq!(flow.parameter(flow.input(store, 0)), Some(1));

        // Following the stored value covers its transposition, the loop and the addition.
        let (sum, positions) = flow.arrangement(flow.input(store, 3)).unwrap();
        assert_eq!(positions, [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]);
        let term = flow.accumulated(flow.carry(sum).unwrap()).unwrap();
        let load = find(&flow, flow.body(), "tile_load");
        assert_eq!(term, flow.output(load));
        flow.visits().unwrap();
        flow.affine(flow.input(load, 1)).unwrap();
        let error = flow.finish().unwrap_err().to_string();
        assert!(error.contains("`tile_load`") && error.contains("a role in the schedule"), "{error}");
        flow.claim(load).unwrap();
        flow.finish().unwrap();
    }

    #[test]
    fn test_one() {
        assert_eq!(one([3], "number").unwrap(), 3);
        for (candidates, capability) in [(vec![], "a match"), (vec![1, 2], "a unique match")] {
            assert!(one(candidates, "number").unwrap_err().to_string().contains(capability));
        }
    }
}
