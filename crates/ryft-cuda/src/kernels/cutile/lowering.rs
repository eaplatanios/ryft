//! Deterministic Tile IR over the canonical portable kernel arena.
//!
//! Global windows use bounds-checked element loads, stores, and atomic updates, including completely empty edge
//! windows. Tile values use power-of-two physical shapes. Reductions and prefix scans mask logical padding with the
//! operator identity before combining elements.
//!
//! The validity mask of a window excludes its logical tile padding, its elements beyond the enclosing window, and, for
//! a window with [`BoundaryPolicy::Masked`], its elements beyond the end of the array. Reads, writes, and additive
//! updates, including [`TileLoadOperation`](ryft_kernels::TileLoadOperation),
//! [`TileStoreOperation`](ryft_kernels::TileStoreOperation), and
//! [`ReferenceAtomicAddUpdateOperation`](ryft_core::ReferenceAtomicAddUpdateOperation), access memory under that mask,
//! and a [`WindowMaskOperation`](ryft_kernels::WindowMaskOperation) returns the validity mask of a whole or
//! transformed reference view as a Boolean tile whose padding is false. The masked accesses (i.e.,
//! [`MaskedLoadOperation`](ryft_kernels::MaskedLoadOperation),
//! [`MaskedStoreOperation`](ryft_kernels::MaskedStoreOperation),
//! [`MaskedSwapOperation`](ryft_kernels::MaskedSwapOperation), and
//! [`MaskedAtomicAddUpdateOperation`](ryft_kernels::MaskedAtomicAddUpdateOperation)) access memory under the
//! intersection of that mask with their explicit mask, so they never touch padding, and a load or swap takes the
//! corresponding element of its `other` input for every element outside that intersection. A swap reads before writing
//! when its old value is live. The verifier classifies a swap whose old value is dead as a store, including a swap
//! that initializes its output.
//!
//! The host rejects an in-bounds tile load or store whose window leaves its view and any tile load or store whose
//! window limit exceeds the canonical dimension width, and the generated kernel cannot report such a failure at run
//! time. Admission therefore requires the start bounds of every tile load and store to rule it out, so an admitted
//! in-bounds access touches only valid elements and lowers like a masked one. Scalar dimension decoding requires
//! either the input type or the bounds of a counted loop to prove the result lies in its declared range. A native
//! assertion can leave its failing block running, so unproved conversions and standalone assertions require a
//! qualified failure path.
//!
//! Whole private scratch slots proven by [`VerifiedKernel::private_scratch`] hold immutable tiles. A copy reads its
//! source under the usual mask at issue and publishes the tile at the matching wait. Promotion requests no explicit
//! device allocation and makes no guarantee of hardware overlap.
//!
//! A dot lowers to one rank-2 or batched rank-3 matrix multiply-accumulate after permuting its batching, result, and
//! contracting axes into canonical order and flattening power-of-two axis groups. Narrow floating-point contractions
//! (e.g., `f8e4m3fn`, `f8e5m2`, `bf16`, and `f16`) accumulate in `f32` by default and round once to the output element
//! type, while explicit [`DotPrecision`] configurations that execute as one contraction convert their operands and
//! accumulator to the requested computation types, including `tf32`.
//!
//! # Entry Function
//!
//! The entry function takes a device pointer, the `i32` extents, and the `i32` element strides of every parameter, in
//! that order. The extents are static in the canonical kernel, and the function nevertheless reads them from its
//! arguments and states what the static extents imply. Each extent is assumed to be a multiple of the largest power of
//! two that divides its static value, and to be non-negative. All divisibility assumptions come first, and each
//! parameter then repeats the divisibility of its extents after their bounds and builds its tensor view. The strides
//! are static in the view types.
//!
//! The launch grid has one physical axis that enumerates the parallel grid coordinates in row-major order. The
//! decoding takes the block index as a signed `i64` and peels the coordinates off from the last axis to the first with
//! a floor division and a remainder that has the sign of the divisor. Each sequential grid axis is a loop inside the
//! kernel. An empty grid launches no block, and its kernel runs its body only for a negative block index, which does
//! not exist.
//!
//! An access to a window computes one pointer per element from the global element indices and the strides, and loads,
//! stores, or atomically accumulates under the intersection of the validity mask with the elements whose indices lie
//! inside the runtime extents. A rank-0 parameter has one physical element, which whole window reads and writes access
//! as the only tile of a partition view with one element per tile.
//!
//! # Loops and Conditions
//!
//! A bounded `while` is a loop over its iteration bound that carries a Boolean activity flag after its ordinary
//! values. An iteration evaluates the predicate only while the flag holds, and it runs the body and updates the
//! carried values only when the predicate holds, so every iteration after the first false predicate changes nothing. A
//! `condition` is one Tile IR condition whose results are the array and dimension results of the selected branch while
//! unchanged reference views pass through statically.
//!
//! # Correspondence with the cuTile Python Frontend
//!
//! This backend first generated Python source for the cuTile frontend, and it was qualified through that path. The
//! lowering emits the operations that the frontend emitted for that source, in the same order, and
//! [`tiles`](crate::kernels::cutile::tiles) applies the passes of the frontend, so that `tileiras` generates the same
//! machine code as it did for the output of the frontend. Three consequences are visible in this module.
//!
//!   - The source spelled some values as expressions that the frontend compiled again at every use. An [`Expression`]
//!     other than [`Expression::Tile`] is such a value, and its operations are appended again at every use, because
//!     `tileiras` generates different code for a kernel that shares what the frontend repeated.
//!   - A floating-point literal is the bitcast of an integer constant, which preserves every NaN payload.
//!   - Operations appear in the order in which Python evaluates the corresponding expression, which is operands first
//!     and from left to right.

use std::cmp::Ordering;
use std::iter::repeat_n;
use std::ops::{Range, RangeInclusive};

use cutile_ir::ir::ScalarType;
use ryft_core::{
    Accuracy, Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation,
    ArrayReferenceTransform, ArrayReferenceTransformIndex, ArrayType, Atom, AtomId, CONSTANT_OPERATION_NAME,
    ComparisonDirection, CumulativeKind, CumulativeOperation, DataType, DimensionOperation, DimensionValue,
    DotAlgorithmPreset, DotInputPrecision, DotOperation, DotPrecision, EffectClass, Instruction, InstructionId, Memory,
    Operation, ProgramError, ReduceOperation, ReductionKind, ReferenceAccessOperation, RegionRef, TypeError, Typed,
    WhileType, bf16, f16, validated_reference_access_descriptors,
};
use ryft_kernels::{
    BlockMapping, BoundaryPolicy, GridExecution, KERNEL_CALL_OPERATION_NAME, KernelOperation, KernelSchedule,
    KernelSwapLowering, NoKernelExtension, TileLoadWindowError, VerifiedKernel,
};

use crate::kernels::cutile::tiles::{
    Function, Reduction, Signedness, Value as TileValue, bytecode, common_shape, element_type, pointer, tile,
    validate_module,
};
use crate::kernels::cutile::{Error, Options, Parameter, Target, launch_grid, validate_local_sharding};

// TODO(eaplatanios): Review this module.

/// Checked Tile IR and the exact logical parameter ABI of its entry function.
#[derive(Debug)]
pub(super) struct TileIr {
    /// Textual form of the module that defines the fixed exported symbol.
    #[cfg(test)]
    text: String,

    /// Tile IR bytecode of that module, which is the input of `tileiras`.
    bytecode: Vec<u8>,

    /// Flattened parallel launch grid. Sequential axes remain inside the kernel.
    grid: [u32; 3],

    /// Array constraints in canonical body reference order.
    parameters: Vec<Parameter>,
}

impl TileIr {
    /// Returns the Tile IR bytecode of the module.
    pub(super) fn bytecode(&self) -> &[u8] {
        &self.bytecode
    }

    /// Returns the physical parallel launch grid.
    pub(super) fn grid(&self) -> [u32; 3] {
        self.grid
    }

    /// Returns the constraints of the array parameters.
    pub(super) fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }

    /// Takes ownership of the constraints of the array parameters.
    pub(super) fn into_parameters(self) -> Vec<Parameter> {
        self.parameters
    }

    /// Returns the textual form of the module.
    #[cfg(test)]
    fn text(&self) -> &str {
        &self.text
    }
}

/// Validates and lowers a [`VerifiedKernel`] to Tile IR bytecode for `target` before any compiler process can start.
///
/// # Errors
///
/// Returns [`Error::Invalid`] when construction exceeds the instruction budget in `options` or violates a Tile IR
/// module invariant, [`Error::Unsupported`] when the kernel, schedule, or `target` uses capabilities outside the
/// admitted cuTile subset, and [`Error::Program`] or [`Error::Type`] when canonical program or type queries fail.
pub(super) fn lower(
    kernel: &VerifiedKernel<'_, NoKernelExtension>,
    target: Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<TileIr, Error> {
    if schedule.maximum_scratch_bytes().is_some() {
        return Err(unsupported(
            KERNEL_CALL_OPERATION_NAME,
            "cuTile does not expose a validated compiler scratch-memory bound",
        ));
    }
    let call = kernel.definition().operation();
    if !call.prefetch_types().is_empty() {
        return Err(unsupported(
            KERNEL_CALL_OPERATION_NAME,
            "scalar prefetch must be specialized before cuTile compilation",
        ));
    }
    if kernel.call_effect_classes().contains(EffectClass::OrderedAssertion) {
        return Err(unsupported(
            KERNEL_CALL_OPERATION_NAME,
            "runtime checks in grid or block mappings require native failure propagation",
        ));
    }
    let mut remaining = options.maximum_instructions();
    charge(&mut remaining, call.parameters().len())?;
    charge(&mut remaining, call.grid().rank())?;
    let mut parameters = Vec::new();
    let mut data_types = Vec::new();
    let mut inputs = Vec::new();
    for parameter in call.parameters() {
        let r#type = parameter.r#type();
        charge(&mut remaining, r#type.rank())?;
        data_types.push(r#type.data_type());
        let parameter = Parameter::from_type(&r#type)?;
        // Every data type that a parameter admits has an element type.
        inputs.push(pointer(element_type(r#type.data_type()).unwrap()));
        inputs.extend(repeat_n(tile(&[], ScalarType::I32), 2 * parameter.shape.len()));
        parameters.push(parameter);
    }
    let grid = launch_grid(kernel)?;
    // A verified kernel has a grid with static extents.
    let extents = call.grid().static_extents().unwrap();

    // Every parameter contributes its pointer, its extents, and its strides to the arguments, in that order.
    let (mut function, arguments) = Function::new(inputs);
    let mut bases = Vec::new();
    let mut divisible = Vec::new();
    let mut argument = 0;
    for parameter in &parameters {
        bases.push(argument);
        for (axis, extent) in parameter.shape.iter().enumerate() {
            let value = arguments[argument + 1 + axis];
            let divisor = 1u64 << extent.trailing_zeros();
            divisible.push(if divisor > 1 { function.assume_divisible_by(value, divisor)? } else { value });
        }
        argument += 1 + 2 * parameter.shape.len();
    }
    let mut divisible = divisible.into_iter();
    let mut globals = Vec::new();
    for ((parameter, base), data_type) in parameters.iter().zip(bases).zip(data_types) {
        let mut assumed = Vec::new();
        for extent in &parameter.shape {
            let bounded = function.assume_non_negative(divisible.next().unwrap())?;
            let divisor = 1u64 << extent.trailing_zeros();
            assumed.push(if divisor > 1 { function.assume_divisible_by(bounded, divisor)? } else { bounded });
        }
        let strides = parameter.strides.iter().map(|&stride| stride as i64).collect::<Vec<_>>();
        let view = function.tensor_view(arguments[base], &assumed, &strides)?;
        globals.push(Global { pointer: arguments[base], extents: assumed, strides, view, data_type });
    }

    let mut lowering = Lowering { function, globals, target, remaining, depth: 1 };
    // No block of an empty grid runs, and the body still has to be a valid kernel, so it runs under a condition that
    // never holds without emitting empty grid loops.
    let guard = if extents.contains(&0) {
        let [index, _, _] = lowering.function.block_index();
        let zero = lowering.function.scalar(ScalarType::I32, 0)?;
        let negative = lowering.function.compare(ComparisonDirection::LessThan, index, zero, Signedness::Signed)?;
        lowering.function.begin(&[]);
        lowering.enter(KERNEL_CALL_OPERATION_NAME)?;
        Some(negative)
    } else {
        None
    };
    let mut coordinates = vec![None; extents.len()];
    let mut block = None;
    for axis in (0..extents.len()).rev() {
        if call.grid().axes()[axis].execution() == GridExecution::Parallel {
            if guard.is_some() {
                coordinates[axis] = Some(Expression::dimension(0));
                continue;
            }
            let extent = Expression::dimension(extents[axis].max(1));
            let index = lowering.block_index(block)?;
            coordinates[axis] = Some(Expression::Tile(lowering.modulo(index, &extent)?));
            let index = lowering.block_index(block)?;
            let extent = lowering.emit(&extent)?;
            block = Some(lowering.function.floor_divide(index, extent)?);
        }
    }
    let mut loops = Vec::new();
    for axis in 0..extents.len() {
        if call.grid().axes()[axis].execution() == GridExecution::Sequential {
            let extent = extents[axis];
            if extent > i32::MAX as usize {
                return Err(unsupported(
                    KERNEL_CALL_OPERATION_NAME,
                    "sequential grid extent exceeds signed 32-bit indexing",
                ));
            }
            if guard.is_some() || extent <= 1 {
                coordinates[axis] = Some(Expression::dimension(0));
                continue;
            }
            let bounds = lowering.range(extent)?;
            let counter = lowering.function.begin(&[tile(&[], ScalarType::I32)])[0];
            lowering.enter(KERNEL_CALL_OPERATION_NAME)?;
            let counter = lowering.function.extend(counter, ScalarType::I64, Signedness::Signed)?;
            coordinates[axis] = Some(Expression::Tile(counter));
            loops.push(bounds);
        }
    }
    let coordinates = coordinates.into_iter().map(Option::unwrap).collect::<Vec<_>>();
    let mut inputs = Vec::new();
    for (parameter, declaration) in call.parameters().iter().enumerate() {
        let starts = lowering.mapping(declaration.mapping(), &coordinates)?;
        let shape = declaration.mapping().block_shape().to_vec();
        // A masked window may cross the end of its array, so its limits also clip to the array extents. Its mask is
        // then its exact validity, which masked accesses and window masks require, instead of relying on the bounds
        // checks of the element accesses.
        let masked = declaration.mapping().boundary_policy() == BoundaryPolicy::Masked;
        let mut limits = Vec::new();
        for (axis, (start, &extent)) in starts.iter().zip(&shape).enumerate() {
            let limit = Expression::add(start.clone(), Expression::dimension(extent));
            limits.push(if masked {
                // A verified kernel has parameters with static shapes.
                let size = declaration.r#type().static_shape().unwrap().dimensions()[axis];
                Expression::minimum(limit, Expression::dimension(size))
            } else {
                limit
            });
        }
        let axes = (0..shape.len()).collect();
        let fixed = vec![None; shape.len()];
        inputs.push(Value::Reference { parameter, starts, shape, limits, axes, fixed, validity: vec![] });
    }
    inputs.extend(coordinates.into_iter().map(Value::Expression));
    let entry = ScalarFacts::new(kernel.definition().body().entry_region_ref());
    lowering.region(entry, &inputs, kernel, None)?;
    for [start, end, step] in loops.into_iter().rev() {
        lowering.function.continue_with(&[]);
        let body = lowering.function.end();
        lowering.depth -= 1;
        lowering.function.repeat(start, end, step, &[], body)?;
    }
    if let Some(negative) = guard {
        lowering.function.yield_with(&[]);
        let then = lowering.function.end();
        lowering.depth -= 1;
        lowering.function.begin(&[]);
        lowering.enter(KERNEL_CALL_OPERATION_NAME)?;
        lowering.function.yield_with(&[]);
        let otherwise = lowering.function.end();
        lowering.depth -= 1;
        lowering.function.branch(negative, then, otherwise, &[])?;
    }
    debug_assert_eq!(lowering.depth, 1);
    let module =
        lowering
            .function
            .finish_with_hints("ryft_cutile_kernel", options.worker_warps(), options.occupancy())?;
    validate_module(&module, &target.architecture())?;
    let bytecode = bytecode(&module)?;
    Ok(TileIr {
        #[cfg(test)]
        text: module.to_mlir_text(),
        bytecode,
        grid,
        parameters,
    })
}

/// A value that an instruction can use more than once. An expression other than [`Expression::Tile`] is appended
/// again at every use, as the [module documentation](self) explains.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Expression {
    /// Result of an operation that was appended once.
    Tile(TileValue),

    /// Scalar constant of the given element type with the given bits.
    Scalar(ScalarType, u64),

    /// Wrapping sum of two integer expressions.
    Add(Box<Expression>, Box<Expression>),

    /// Signed minimum of two integer expressions.
    Minimum(Box<Expression>, Box<Expression>),

    /// Signed comparison that holds where the first integer expression is smaller than the second.
    LessThan(Box<Expression>, Box<Expression>),

    /// Conjunction of two Boolean expressions.
    And(Box<Expression>, Box<Expression>),
}

impl Expression {
    /// True Boolean scalar constant.
    const TRUE: Self = Self::Scalar(ScalarType::I1, 1);

    /// Returns the signed `i64` scalar constant `value` of canonical dimension arithmetic.
    fn dimension(value: usize) -> Self {
        Self::Scalar(ScalarType::I64, value as u64)
    }

    /// Returns the wrapping sum of `left` and `right`.
    fn add(left: Self, right: Self) -> Self {
        Self::Add(Box::new(left), Box::new(right))
    }

    /// Returns the signed minimum of `left` and `right`.
    fn minimum(left: Self, right: Self) -> Self {
        Self::Minimum(Box::new(left), Box::new(right))
    }

    /// Returns the signed comparison that holds where `left` is smaller than `right`.
    fn less_than(left: Self, right: Self) -> Self {
        Self::LessThan(Box::new(left), Box::new(right))
    }

    /// Returns the conjunction of `left` and `right`.
    fn and(left: Self, right: Self) -> Self {
        Self::And(Box::new(left), Box::new(right))
    }
}

/// An expression, global window, private scratch slot, or pending copy.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Value {
    /// Ordinary immutable tile or dimension value.
    Expression(Expression),

    /// Last completed whole write to a private slot, initially uninitialized.
    Scratch(Option<TileValue>),

    /// Immutable source snapshot to publish at the matching wait.
    PendingCopy { destination: AtomId, snapshot: TileValue },

    /// Global window retaining physical coordinates for dimensions removed by canonical indexing.
    Reference {
        /// Original global parameter position.
        parameter: usize,

        /// Logical window starts along surviving axes.
        starts: Vec<Expression>,

        /// Logical tile extents along surviving axes.
        shape: Vec<usize>,

        /// Exclusive enclosing window limits along surviving axes.
        limits: Vec<Expression>,

        /// Physical parameter axis for each surviving logical axis.
        axes: Vec<usize>,

        /// Fixed physical coordinates for indexed axes. Surviving axes contain `None`.
        fixed: Vec<Option<Expression>>,

        /// Validity constraints retained for indexed axes.
        validity: Vec<Expression>,
    },
}

impl Value {
    /// Extracts a non-reference expression after canonical type checking.
    fn expression(&self) -> Result<&Expression, Error> {
        match self {
            Self::Expression(value) => Ok(value),
            Self::Reference { .. } => Err(unsupported("reference", "reference cannot escape as a tile value")),
            Self::Scratch(_) | Self::PendingCopy { .. } => {
                Err(unsupported("scratch", "private state cannot escape as a tile value"))
            }
        }
    }
}

/// Physical arguments of one global parameter.
#[derive(Debug)]
struct Global {
    /// Device pointer to the first element.
    pointer: TileValue,

    /// Physical extents as non-negative `i32` scalars.
    extents: Vec<TileValue>,

    /// Static element strides of the physical axes.
    strides: Vec<i64>,

    /// Tensor view of the parameter.
    view: TileValue,

    /// Element data type of the parameter.
    data_type: DataType,
}

/// Region-local definitions used to prove that a checked dimension conversion cannot fail.
struct ScalarFacts<'r> {
    /// Region whose atom identifiers the proof uses.
    region: RegionRef<'r, ArrayIrValue<Array>, KernelOperation>,

    /// Defining instruction of each result, absent for inputs and literal constants.
    producers: Vec<Option<&'r Instruction<KernelOperation>>>,
}

impl<'r> ScalarFacts<'r> {
    /// Indexes each result once so that checking a conversion takes constant time.
    fn new(region: RegionRef<'r, ArrayIrValue<Array>, KernelOperation>) -> Self {
        let mut producers = vec![None; region.atoms().len()];
        for instruction in region.instructions() {
            for output in instruction.outputs() {
                producers[output.index()] = Some(instruction);
            }
        }
        Self { region, producers }
    }

    /// Returns the portable array operation producing `value` and its operands.
    fn array(&self, value: AtomId) -> Option<(&ArrayOperation<Array>, &[AtomId])> {
        let producer = self.producers[value.index()]?;
        let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = producer.operation() else {
            return None;
        };
        Some((operation, producer.inputs()))
    }

    /// Extracts a signed scalar constant without interpreting any nonconstant instruction.
    fn constant(&self, value: AtomId) -> Option<i64> {
        let array = match &self.region.atoms()[value.index()] {
            Atom::Constant(ArrayIrValue::Array(array)) => array,
            _ => {
                let (ArrayOperation::Constant(operation), []) = self.array(value)? else { return None };
                operation.value()
            }
        };
        if array.r#type().rank() != 0 || array.r#type().data_type() != DataType::I64 {
            return None;
        }
        array.elements::<i64>().ok()?.first().copied()
    }

    /// Recognizes a constant initial value, a strict upper bound and a unit increment of the same first carry.
    /// The checked sum includes the final increment even though the body never uses the resulting index.
    fn induction(&self, inputs: &[AtomId], condition: &Self, body: &Self, bound: usize) -> Option<Range<i64>> {
        let start = self.constant(*inputs.first()?)?;
        let (ArrayOperation::Compare(compare), [index, end]) =
            condition.array(*condition.region.output_ids().first()?)?
        else {
            return None;
        };
        if compare.direction() != ComparisonDirection::LessThan || index != condition.region.input_ids().first()? {
            return None;
        }
        let end = condition.constant(*end)?;
        let (ArrayOperation::Add(_), [index, step]) = body.array(*body.region.output_ids().first()?)? else {
            return None;
        };
        if index != body.region.input_ids().first()? || body.constant(*step)? != 1 {
            return None;
        }
        Some(start..start.checked_add(i64::try_from(bound).ok()?)?.min(end))
    }

    /// Checks the induction value or its monotone clamp `select(i < limit, i, limit)` at both reachable extremes.
    fn proves_extent(&self, input: AtomId, induction: Option<&Range<i64>>, range: &RangeInclusive<usize>) -> bool {
        let Some(induction) = induction else { return false };
        let index = self.region.input_ids()[0];
        let maximum = if input == index {
            i64::MAX
        } else {
            let Some((ArrayOperation::Select(_), [predicate, left, right])) = self.array(input) else {
                return false;
            };
            let Some((ArrayOperation::Compare(compare), operands)) = self.array(*predicate) else {
                return false;
            };
            if *left != index || compare.direction() != ComparisonDirection::LessThan || operands != [index, *right] {
                return false;
            }
            let Some(limit) = self.constant(*right) else { return false };
            limit
        };
        induction.is_empty()
            || [induction.start, induction.end - 1]
                .into_iter()
                .all(|value| usize::try_from(value.min(maximum)).is_ok_and(|extent| range.contains(&extent)))
    }
}

/// Tile IR writer with a checked expansion budget.
struct Lowering {
    /// Entry function under construction.
    function: Function,

    /// Physical arguments of every global parameter.
    globals: Vec<Global>,

    /// Selected CUDA target architecture.
    target: Target,

    /// Remaining canonical instruction and literal work.
    remaining: usize,

    /// Number of blocks around the next operation, counting the function body.
    depth: usize,
}

impl Lowering {
    /// Charges lowering work before expanding a canonical instruction or literal.
    fn charge(&mut self, count: usize) -> Result<(), Error> {
        charge(&mut self.remaining, count)
    }

    /// Enters a nested region of `operation`. Canonical control flow nests without a bound of its own, so the lowering
    /// admits at most sixteen regions inside the entry block.
    fn enter(&mut self, operation: &'static str) -> Result<(), Error> {
        if self.depth >= 17 {
            return Err(unsupported(operation, "generated control flow exceeds sixteen nested regions"));
        }
        self.depth += 1;
        Ok(())
    }

    /// Appends the bounds of a loop over `0..extent` and returns its start, its end, and its step.
    fn range(&mut self, extent: usize) -> Result<[TileValue; 3], Error> {
        let end = self.function.scalar(ScalarType::I32, extent as u64)?;
        let start = self.function.scalar(ScalarType::I32, 0)?;
        let step = self.function.scalar(ScalarType::I32, 1)?;
        Ok([start, end, step])
    }

    /// Returns `block` when the decoding of the launch grid has already peeled a coordinate off, and appends the index
    /// of the executing block as a signed `i64` scalar otherwise.
    fn block_index(&mut self, block: Option<TileValue>) -> Result<TileValue, Error> {
        match block {
            Some(block) => Ok(block),
            None => {
                let [index, _, _] = self.function.block_index();
                self.function.extend(index, ScalarType::I64, Signedness::Signed)
            }
        }
    }

    /// Appends the operations of `expression`, operands first and from left to right, and returns its value.
    fn emit(&mut self, expression: &Expression) -> Result<TileValue, Error> {
        match expression {
            Expression::Tile(value) => Ok(*value),
            Expression::Scalar(element, bits) => self.function.scalar(*element, *bits),
            Expression::Add(left, right) => {
                let (left, right) = (self.emit(left)?, self.emit(right)?);
                self.function.add(left, right)
            }
            Expression::Minimum(left, right) => {
                let (left, right) = (self.emit(left)?, self.emit(right)?);
                self.function.minimum(left, right, Signedness::Signed)
            }
            Expression::LessThan(left, right) => {
                let (left, right) = (self.emit(left)?, self.emit(right)?);
                self.function.compare(ComparisonDirection::LessThan, left, right, Signedness::Signed)
            }
            Expression::And(left, right) => {
                let (left, right) = (self.emit(left)?, self.emit(right)?);
                self.function.and(left, right)
            }
        }
    }

    /// Appends the operations of every expression in `expressions`, in order, and returns their values.
    fn emit_all<'e>(&mut self, expressions: impl IntoIterator<Item = &'e Expression>) -> Result<Vec<TileValue>, Error> {
        expressions.into_iter().map(|expression| self.emit(expression)).collect()
    }

    /// Appends the remainder of the signed division of `value` by `divisor` that has the sign of `divisor`. This is a
    /// truncating remainder followed by a correction where the remainder is not zero and its sign differs from the
    /// sign of the divisor. A constant divisor is a canonical extent, which is not negative.
    fn modulo(&mut self, value: TileValue, divisor: &Expression) -> Result<TileValue, Error> {
        let constant = matches!(divisor, Expression::Scalar(..));
        let divisor = self.emit(divisor)?;
        let remainder = self.function.remainder(value, divisor)?;
        let zero = self.function.scalar(ScalarType::I64, 0)?;
        let negative = self.function.compare(ComparisonDirection::LessThan, remainder, zero, Signedness::Signed)?;
        let negative_divisor = if constant {
            self.function.scalar(ScalarType::I1, 0)?
        } else {
            self.function.compare(ComparisonDirection::LessThan, divisor, zero, Signedness::Signed)?
        };
        let opposite = self.function.xor(negative, negative_divisor)?;
        let inexact = self.function.compare(ComparisonDirection::NotEqual, remainder, zero, Signedness::Signed)?;
        let correct = self.function.and(opposite, inexact)?;
        let corrected = self.function.add(remainder, divisor)?;
        self.function.select(correct, corrected, remainder)
    }

    /// Appends a checked [`BlockMapping`] over dimensions using its existing arena.
    fn mapping(&mut self, mapping: &BlockMapping, inputs: &[Expression]) -> Result<Vec<Expression>, Error> {
        let program = mapping.program();
        let mut values = vec![None; program.atoms().len()];
        for (id, input) in program.input_ids().iter().zip(inputs) {
            values[id.index()] = Some(input.clone());
        }
        for (index, atom) in program.atoms().iter().enumerate() {
            if let Atom::Constant(ArrayIrValue::Dimension(value)) = atom {
                values[index] = Some(Expression::dimension(value.extent()));
            }
        }
        for instruction in program.instructions() {
            self.charge(1)?;
            let ArrayIrOperation::Dimension(operation) = instruction.operation() else { unreachable!() };
            let inputs = instruction.inputs().iter().map(|id| values[id.index()].as_ref().unwrap()).collect::<Vec<_>>();
            values[instruction.outputs()[0].index()] = Some(Expression::Tile(self.arithmetic(operation, &inputs)?));
        }
        Ok(program.output_ids().iter().map(|id| values[id.index()].clone().unwrap()).collect())
    }

    /// Appends a [`DimensionOperation`] only when canonical bounds already prove that it cannot raise an assertion.
    fn arithmetic(
        &mut self,
        operation: &DimensionOperation<DimensionValue>,
        inputs: &[&Expression],
    ) -> Result<TileValue, Error> {
        if operation.effects().has_execution_effects() {
            return Err(unsupported(operation.name(), "dimension arithmetic must be proven total"));
        }
        if let DimensionOperation::Constant(operation) = operation {
            return self.function.scalar(ScalarType::I64, operation.value().extent() as u64);
        }
        if let DimensionOperation::Pow(_) = operation {
            return Err(unsupported(operation.name(), "dimension operation is outside the arithmetic subset"));
        }
        let (left, right) = (self.emit(inputs[0])?, self.emit(inputs[1])?);
        match operation {
            DimensionOperation::Constant(_) => unreachable!(),
            DimensionOperation::Max(_) => self.function.maximum(left, right, Signedness::Signed),
            DimensionOperation::Min(_) => self.function.minimum(left, right, Signedness::Signed),
            DimensionOperation::Add(_) => self.function.add(left, right),
            DimensionOperation::Sub(_) => self.function.subtract(left, right),
            DimensionOperation::SaturatingSub(_) => {
                let difference = self.function.subtract(left, right)?;
                let zero = self.function.scalar(ScalarType::I64, 0)?;
                self.function.maximum(difference, zero, Signedness::Signed)
            }
            DimensionOperation::Mul(_) => self.function.multiply(left, right),
            DimensionOperation::Div(_) => self.function.floor_divide(left, right),
            // Canonical dimensions are non-negative and total division proves a positive divisor, so signed remainder
            // already coincides with Euclidean modulo.
            DimensionOperation::Rem(_) => self.function.remainder(left, right),
            DimensionOperation::Pow(_) => unreachable!(),
        }
    }

    /// Replays a canonical [`RegionRef`] as Tile IR without executing or unrolling dynamic control flow.
    fn region(
        &mut self,
        facts: ScalarFacts<'_>,
        inputs: &[Value],
        kernel: &VerifiedKernel<'_>,
        induction: Option<Range<i64>>,
    ) -> Result<Vec<Value>, Error> {
        let region = facts.region;
        let references = kernel.definition().references();
        let mut values = vec![None; region.atoms().len()];
        for (id, value) in region.input_ids().iter().zip(inputs) {
            values[id.index()] = Some(value.clone());
        }
        for (index, atom) in region.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                values[index] = Some(Value::Expression(match value {
                    ArrayIrValue::Array(value) => Expression::Tile(self.constant(CONSTANT_OPERATION_NAME, value)?),
                    ArrayIrValue::Dimension(value) => Expression::dimension(value.extent()),
                    ArrayIrValue::Reference(_) => {
                        return Err(unsupported(CONSTANT_OPERATION_NAME, "captured references are unsupported"));
                    }
                }));
            }
        }
        for (index, instruction) in region.instructions().iter().enumerate() {
            self.charge(1)?;
            let mut inputs =
                instruction.inputs().iter().map(|id| values[id.index()].clone().unwrap()).collect::<Vec<_>>();
            let operation = instruction.operation();
            let descriptors = validated_reference_access_descriptors(operation, instruction.inputs().len())?;
            for (input_index, descriptor) in descriptors.iter().enumerate() {
                for transform in descriptor.iter().flat_map(|descriptor| descriptor.transforms()) {
                    self.apply_transform(&mut inputs[input_index], transform, operation.name())?;
                }
            }
            if descriptors.iter().any(Option::is_some) {
                inputs.truncate(operation.base_input_count());
            }
            let types = instruction
                .inputs()
                .iter()
                .map(|id| region.atoms()[id.index()].r#type().into_owned())
                .collect::<Vec<_>>();
            let output_types = instruction
                .outputs()
                .iter()
                .map(|id| region.atoms()[id.index()].r#type().into_owned())
                .collect::<Vec<_>>();
            let id = InstructionId::new(region.id(), index);
            let computed = |value: TileValue| Value::Expression(Expression::Tile(value));
            let results = match instruction.operation() {
                // `ArrayOperation::Assert` has zero outputs, so it is matched before array operations with one output.
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(operation))) => {
                    return Err(unsupported(operation.name(), "runtime assertions require native failure propagation"));
                }
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                    let input_types = types
                        .iter()
                        .map(|r#type| match r#type {
                            ArrayIrType::Array(r#type) => Ok(r#type.clone()),
                            _ => Err(unsupported(operation.name(), "array operation received a non-array value")),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let [ArrayIrType::Array(output)] = output_types.as_slice() else {
                        return Err(unsupported(
                            operation.name(),
                            "array operations must have exactly one array result",
                        ));
                    };
                    let inputs = inputs.iter().map(Value::expression).collect::<Result<Vec<_>, _>>()?;
                    vec![Value::Expression(self.array(operation, &inputs, &input_types, output)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
                    let inputs = inputs.iter().map(Value::expression).collect::<Result<Vec<_>, _>>()?;
                    vec![computed(self.arithmetic(operation, &inputs)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::DimensionSize(operation)) => {
                    let ArrayIrType::Array(input) = &types[0] else {
                        return Err(unsupported(operation.name(), "dimension size requires an array input"));
                    };
                    let extent = input.shape().dimensions()[operation.axis()]
                        .value()
                        .ok_or_else(|| unsupported(operation.name(), "dynamic dimension size is unsupported"))?;
                    validate_shape(operation.name(), input)?;
                    vec![Value::Expression(Expression::dimension(extent))]
                }
                KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(operation)) => {
                    let ArrayIrType::Array(input) = &types[0] else { unreachable!() };
                    let Some(range) = operation.input_extent_range(input.data_type()) else {
                        return Err(unsupported(
                            operation.name(),
                            "input cannot represent any extent in the declared range",
                        ));
                    };
                    if !operation.is_infallible_for(input.data_type())
                        && !facts.proves_extent(instruction.inputs()[0], induction.as_ref(), &range)
                    {
                        return Err(unsupported(
                            operation.name(),
                            "checked dimension decoding requires a qualified failure path",
                        ));
                    }
                    vec![computed(self.converted(
                        operation.name(),
                        inputs[0].expression()?,
                        input.data_type(),
                        DataType::I64,
                    )?)]
                }
                // A dimension already is a signed `i64` scalar.
                KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => {
                    vec![computed(self.emit(inputs[0].expression()?)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) => {
                    let tile = if let Value::Scratch(slot) = inputs[0] {
                        slot.ok_or_else(|| unsupported(operation.name(), "uninitialized scratch"))?
                    } else {
                        self.read(operation.name(), &inputs[0], None)?
                    };
                    vec![computed(tile)]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(operation)) => {
                    if matches!(inputs[0], Value::Scratch(_)) {
                        let tile = self.emit(inputs[1].expression()?)?;
                        values[instruction.inputs()[0].index()] = Some(Value::Scratch(Some(tile)));
                    } else {
                        self.write(operation.name(), &inputs[0], inputs[1].expression()?)?;
                    }
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(operation)) => {
                    let previous = if references.swap_lowering(id) == Some(KernelSwapLowering::Store) {
                        vec![]
                    } else {
                        vec![computed(self.read(operation.name(), &inputs[0], None)?)]
                    };
                    self.write(operation.name(), &inputs[0], inputs[1].expression()?)?;
                    previous
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(operation)) => {
                    // The update loads, adds, and stores one window under a single pointer and mask computation. A
                    // rank-0 parameter has no window indices, so its single element is loaded and stored directly.
                    let ArrayIrType::Reference(reference) = &types[0] else { unreachable!() };
                    let ArrayIrType::Array(update_type) = &types[1] else { unreachable!() };
                    let data_type = reference.referent().data_type();
                    if is_fp8(data_type) {
                        return Err(unsupported(operation.name(), "FP8 additive updates require explicit widening"));
                    }
                    let update = inputs[1].expression()?;
                    let update_type = update_type.data_type();
                    if matches!(&inputs[0], Value::Reference { fixed, .. } if fixed.is_empty()) {
                        let current = self.read(operation.name(), &inputs[0], None)?;
                        let update = self.converted(operation.name(), update, update_type, data_type)?;
                        let sum = self.function.add(current, update)?;
                        self.write(operation.name(), &inputs[0], &Expression::Tile(sum))?;
                    } else {
                        let (_, pointers, mask) = self.window_pointers(operation.name(), &inputs[0])?;
                        let padding = self.function.scalar(element(operation.name(), data_type)?, 0)?;
                        let current = self.function.load_pointers(pointers, mask, padding)?;
                        let update = self.converted(operation.name(), update, update_type, data_type)?;
                        let sum = self.function.add(current, update)?;
                        self.function.store_pointers(pointers, sum, mask)?;
                    }
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(operation)) => {
                    let ArrayIrType::Reference(reference) = &types[0] else { unreachable!() };
                    let ArrayIrType::Array(update_type) = &types[1] else { unreachable!() };
                    let data_type = reference.referent().data_type();
                    if !is_atomic_add_type(data_type) {
                        return Err(unsupported(
                            operation.name(),
                            "atomic addition requires 32/64-bit integer or `f16`, `bf16`, `f32`, or `f64` elements",
                        ));
                    }
                    if data_type == DataType::BF16 && self.target.compute_capability().0 < 9 {
                        return Err(unsupported(
                            operation.name(),
                            "`bf16` atomic addition requires CUDA target `sm_90` or newer",
                        ));
                    }
                    let (_, pointers, mask) = self.window_pointers(operation.name(), &inputs[0])?;
                    let update =
                        self.converted(operation.name(), inputs[1].expression()?, update_type.data_type(), data_type)?;
                    self.function.atomic_add(pointers, update, Some(mask))?;
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::Compare(operation)) => {
                    let (left, right) = (self.emit(inputs[0].expression()?)?, self.emit(inputs[1].expression()?)?);
                    vec![computed(self.function.compare(operation.direction(), left, right, Signedness::Signed)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::Condition(operation)) => {
                    let ArrayIrType::Array(predicate_type) = &types[0] else { unreachable!() };
                    if predicate_type.rank() != 0 {
                        return Err(unsupported(operation.name(), "batched predicates require per item masking"));
                    }
                    let condition = self.emit(inputs[0].expression()?)?;
                    let mut branches = Vec::new();
                    for id in instruction.regions() {
                        self.function.begin(&[]);
                        self.enter(operation.name())?;
                        let branch = ScalarFacts::new(region.with_id(*id)?);
                        let outputs = self.region(branch, &inputs[1..], kernel, None)?;
                        let mut yielded = Vec::new();
                        for output in &outputs {
                            if let Value::Expression(expression) = output {
                                yielded.push(self.emit(expression)?);
                            }
                        }
                        let yielded_types =
                            yielded.iter().map(|&value| self.function.r#type(value).clone()).collect::<Vec<_>>();
                        self.function.yield_with(&yielded);
                        let block = self.function.end();
                        self.depth -= 1;
                        branches.push((block, outputs, yielded_types));
                    }
                    let [(then, then_outputs, then_types), (otherwise, else_outputs, _)] = <[_; 2]>::try_from(branches)
                        .map_err(|_| unsupported(operation.name(), "conditions must have exactly two branches"))?;
                    for (then_output, else_output) in then_outputs.iter().zip(&else_outputs) {
                        match (then_output, else_output) {
                            (Value::Expression(_), Value::Expression(_)) => {}
                            (Value::Reference { .. }, Value::Reference { .. }) if then_output == else_output => {}
                            _ => {
                                return Err(unsupported(
                                    operation.name(),
                                    "branch reference outputs must denote the same window",
                                ));
                            }
                        }
                    }
                    let mut branched = self.function.branch(condition, then, otherwise, &then_types)?.into_iter();
                    let mut results = Vec::with_capacity(then_outputs.len());
                    for output in then_outputs {
                        results.push(match output {
                            Value::Expression(_) => computed(branched.next().unwrap()),
                            reference => reference,
                        });
                    }
                    results
                }
                KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                    let bound = operation
                        .iteration_bound()
                        .ok_or_else(|| unsupported(operation.name(), "a finite iteration bound is required"))?;
                    if bound > i32::MAX as usize {
                        return Err(unsupported(operation.name(), "iteration bound exceeds signed 32-bit indexing"));
                    }
                    let condition = ScalarFacts::new(region.with_id(instruction.regions()[0])?);
                    if condition.region.output_types()[0].is_batched_while_predicate() {
                        return Err(unsupported(operation.name(), "batched predicates require per item masking"));
                    }
                    let body = ScalarFacts::new(region.with_id(instruction.regions()[1])?);
                    let induction = facts.induction(instruction.inputs(), &condition, &body, bound);
                    // The loop carries the ordinary values followed by the activity flag. Reference windows stay the
                    // same in every iteration.
                    let mut carries = Vec::new();
                    let mut initial = Vec::new();
                    for input in &inputs {
                        carries.push(match input {
                            Value::Expression(value) => {
                                initial.push(self.emit(value)?);
                                computed(initial[initial.len() - 1])
                            }
                            Value::Reference { .. } => input.clone(),
                            Value::Scratch(_) | Value::PendingCopy { .. } => {
                                return Err(unsupported(operation.name(), "private scratch cannot cross loop regions"));
                            }
                        });
                    }
                    let count = initial.len();
                    initial.push(self.function.scalar(ScalarType::I1, 1)?);
                    let [start, end, step] = self.range(bound)?;
                    let mut types = vec![tile(&[], ScalarType::I32)];
                    types.extend(initial.iter().map(|value| self.function.r#type(*value).clone()));
                    let arguments = self.function.begin(&types);
                    self.enter(operation.name())?;
                    let (current, active) = (&arguments[1..=count], arguments[count + 1]);
                    let mut next = current.iter();
                    for carry in &mut carries {
                        if let Value::Expression(_) = carry {
                            *carry = computed(*next.next().unwrap());
                        }
                    }
                    // An active iteration evaluates the predicate, which becomes the activity flag.
                    self.function.begin(&[]);
                    self.enter(operation.name())?;
                    let predicate = self.region(condition, &carries, kernel, None)?;
                    let predicate = self.emit(predicate[0].expression()?)?;
                    self.function.begin(&[]);
                    self.enter(operation.name())?;
                    let next = self.region(body, &carries, kernel, induction)?;
                    let mut updated = Vec::new();
                    for (carry, next) in carries.iter().zip(&next) {
                        match (carry, next) {
                            (Value::Expression(_), Value::Expression(next)) => updated.push(next),
                            (Value::Reference { .. }, Value::Reference { .. }) if carry == next => {}
                            _ => {
                                return Err(unsupported(
                                    operation.name(),
                                    "loop-carried reference windows must remain unchanged",
                                ));
                            }
                        }
                    }
                    let updated = self.emit_all(updated)?;
                    self.function.yield_with(&updated);
                    let body = self.function.end();
                    self.depth -= 1;
                    self.function.begin(&[]);
                    self.enter(operation.name())?;
                    self.function.yield_with(current);
                    let skipped = self.function.end();
                    self.depth -= 1;
                    let mut updated = self.function.branch(predicate, body, skipped, &types[1..=count])?;
                    updated.push(predicate);
                    self.function.yield_with(&updated);
                    let evaluated = self.function.end();
                    self.depth -= 1;
                    self.function.begin(&[]);
                    self.enter(operation.name())?;
                    self.function.yield_with(&arguments[1..]);
                    let inactive = self.function.end();
                    self.depth -= 1;
                    let updated = self.function.branch(active, evaluated, inactive, &types[1..])?;
                    self.function.continue_with(&updated);
                    let iteration = self.function.end();
                    self.depth -= 1;
                    let results = self.function.repeat(start, end, step, &initial, iteration)?;
                    let mut results = results.into_iter();
                    for (carry, input) in carries.iter_mut().zip(&inputs) {
                        if let Value::Expression(_) = input {
                            *carry = computed(results.next().unwrap());
                        }
                    }
                    carries
                }
                KernelOperation::Portable(ArrayIrOperation::Assert(operation)) => {
                    return Err(unsupported(operation.name(), "runtime assertions require native failure propagation"));
                }
                KernelOperation::Scratch(operation) => {
                    let slot = kernel.private_scratch(id).ok_or_else(|| {
                        unsupported(operation.name(), "scratch requires whole private accesses in the entry region")
                    })?;
                    let r#type = slot.referent();
                    if r#type.data_type() != DataType::F32
                        || r#type.memory() != Memory::Device
                        || r#type.sharding().is_some()
                        || !r#type.has_contiguous_row_major_layout()
                        || slot.alignment() > 16
                    {
                        return Err(unsupported(
                            operation.name(),
                            "scratch requires dense unsharded row-major F32 device arrays with alignment at most 16",
                        ));
                    }
                    validate_shape(operation.name(), r#type)?;
                    vec![Value::Scratch(None)]
                }
                KernelOperation::TileLoad(operation) => {
                    operation.validate_total_windows(&types).map_err(|error| match error {
                        TileLoadWindowError::Type(error) => Error::Type(error),
                        TileLoadWindowError::Unproven { reason } => unsupported(operation.name(), reason),
                    })?;
                    let Value::Reference { parameter, starts, limits, axes, fixed, validity, .. } = &inputs[0] else {
                        unreachable!()
                    };
                    let mut offset_starts = Vec::with_capacity(starts.len());
                    for (axis, start) in starts.iter().enumerate() {
                        offset_starts.push(Expression::add(start.clone(), inputs[axis + 1].expression()?.clone()));
                    }
                    let reference = Value::Reference {
                        parameter: *parameter,
                        starts: offset_starts,
                        shape: operation.block_shape().to_vec(),
                        limits: limits.clone(),
                        axes: axes.clone(),
                        fixed: fixed.clone(),
                        validity: validity.clone(),
                    };
                    vec![computed(self.read(
                        operation.name(),
                        &reference,
                        Some(inputs[inputs.len() - 1].expression()?),
                    )?)]
                }
                KernelOperation::TileStore(operation) => {
                    operation.validate_total_windows(&types).map_err(|error| match error {
                        TileLoadWindowError::Type(error) => Error::Type(error),
                        TileLoadWindowError::Unproven { reason } => unsupported(operation.name(), reason),
                    })?;
                    let Value::Reference { parameter, starts, limits, axes, fixed, validity, .. } = &inputs[0] else {
                        unreachable!()
                    };
                    let mut offset_starts = Vec::with_capacity(starts.len());
                    for (axis, start) in starts.iter().enumerate() {
                        offset_starts.push(Expression::add(start.clone(), inputs[axis + 1].expression()?.clone()));
                    }
                    let reference = Value::Reference {
                        parameter: *parameter,
                        starts: offset_starts,
                        shape: operation.block_shape().to_vec(),
                        limits: limits.clone(),
                        axes: axes.clone(),
                        fixed: fixed.clone(),
                        validity: validity.clone(),
                    };
                    self.write(operation.name(), &reference, inputs[inputs.len() - 1].expression()?)?;
                    vec![]
                }
                KernelOperation::AsyncCopy(operation) if matches!(inputs[1], Value::Scratch(_)) => {
                    let snapshot = self.read(operation.name(), &inputs[0], None)?;
                    vec![Value::PendingCopy { destination: instruction.inputs()[1], snapshot }]
                }
                KernelOperation::Wait(_) => {
                    let Value::PendingCopy { destination, snapshot } = inputs[0] else {
                        return Err(unsupported(operation.name(), "wait requires an outstanding private copy"));
                    };
                    values[destination.index()] = Some(Value::Scratch(Some(snapshot)));
                    vec![]
                }
                KernelOperation::MaskedLoad(operation) => {
                    let (parameter, indices, mask) =
                        self.masked_window(operation.name(), &inputs[0], inputs[1].expression()?)?;
                    vec![computed(self.masked_gather(
                        operation.name(),
                        parameter,
                        &indices,
                        mask,
                        inputs[2].expression()?,
                    )?)]
                }
                KernelOperation::MaskedStore(operation) => {
                    let (parameter, indices, mask) =
                        self.masked_window(operation.name(), &inputs[0], inputs[2].expression()?)?;
                    self.scatter(parameter, &indices, inputs[1].expression()?, &Expression::Tile(mask))?;
                    vec![]
                }
                KernelOperation::MaskedSwap(operation) => {
                    let (parameter, indices, logical_mask) =
                        self.masked_window(operation.name(), &inputs[0], inputs[2].expression()?)?;
                    if references.swap_lowering(id) == Some(KernelSwapLowering::Store) {
                        self.scatter(parameter, &indices, inputs[1].expression()?, &Expression::Tile(logical_mask))?;
                        vec![]
                    } else {
                        let indices = self.emit_all(&indices)?;
                        let (pointers, bounded_mask) = self.element_pointers(parameter, &indices, logical_mask)?;
                        let padding =
                            self.function.scalar(element(operation.name(), self.globals[parameter].data_type)?, 0)?;
                        let loaded = self.function.load_pointers(pointers, bounded_mask, padding)?;
                        let other = self.emit(inputs[3].expression()?)?;
                        let previous = self.function.select(logical_mask, loaded, other)?;
                        let value = self.emit(inputs[1].expression()?)?;
                        self.function.store_pointers(pointers, value, bounded_mask)?;
                        vec![computed(previous)]
                    }
                }
                KernelOperation::MaskedAtomicAddUpdate(operation) => {
                    let ArrayIrType::Reference(reference) = &types[0] else { unreachable!() };
                    let data_type = reference.referent().data_type();
                    if !is_atomic_add_type(data_type) {
                        return Err(unsupported(
                            operation.name(),
                            "atomic addition requires 32/64-bit integer or `f16`, `bf16`, `f32`, or `f64` elements",
                        ));
                    }
                    if data_type == DataType::BF16 && self.target.compute_capability().0 < 9 {
                        return Err(unsupported(
                            operation.name(),
                            "`bf16` atomic addition requires CUDA target `sm_90` or newer",
                        ));
                    }
                    let (parameter, indices, mask) =
                        self.masked_window(operation.name(), &inputs[0], inputs[2].expression()?)?;
                    let indices = self.emit_all(&indices)?;
                    let value = self.emit(inputs[1].expression()?)?;
                    let (pointers, bounded_mask) = self.element_pointers(parameter, &indices, mask)?;
                    self.function.atomic_add(pointers, value, Some(bounded_mask))?;
                    vec![]
                }
                KernelOperation::WindowMask(operation) => {
                    let mut reference = inputs[0].clone();
                    for transform in operation.transforms() {
                        self.apply_transform(&mut reference, transform, operation.name())?;
                    }
                    let Value::Reference { shape, .. } = &reference else { unreachable!() };
                    let shape = physical_shape(shape);
                    let (_, _, mask) = self.window(operation.name(), &reference)?;
                    vec![computed(if mask == Expression::TRUE {
                        self.function.full(&shape, ScalarType::I1, 1)?
                    } else {
                        let mask = self.emit(&mask)?;
                        self.function.broadcast(mask, &shape)?
                    })]
                }
                operation => {
                    return Err(unsupported(operation.name(), "operation is outside the portable cuTile subset"));
                }
            };
            for (id, result) in instruction.outputs().iter().zip(results) {
                values[id.index()] = Some(result);
            }
        }
        Ok(region.output_ids().iter().map(|id| values[id.index()].clone().unwrap()).collect())
    }

    /// Appends a uniform [`Array`] literal with its exact element bits.
    fn constant(&mut self, operation: &'static str, value: &Array) -> Result<TileValue, Error> {
        let r#type = value.r#type();
        let shape = validate_shape(operation, &r#type)?;
        self.charge(Array::element_count(&r#type)?)?;
        let size = ArrayAddressing::element_byte_width_for_data_type(r#type.data_type());
        let bytes = value.logical_bytes();
        if bytes.chunks_exact(size).any(|chunk| chunk != &bytes[..size]) {
            return Err(unsupported(operation, "non-uniform array literals are not yet supported"));
        }
        let mut bits = [0u8; 8];
        if !bytes.is_empty() {
            bits[..size].copy_from_slice(&bytes[..size]);
        }
        let scalar = self.literal(operation, r#type.data_type(), u64::from_le_bytes(bits))?;
        self.function.broadcast(scalar, &physical_shape(&shape))
    }

    /// Appends one scalar of `data_type` with its exact little-endian `bits`. A floating-point scalar is the bitcast
    /// of an integer constant of the same width.
    fn literal(&mut self, operation: &'static str, data_type: DataType, bits: u64) -> Result<TileValue, Error> {
        let (integer, float) = match element(operation, data_type)? {
            float @ (ScalarType::F16 | ScalarType::BF16) => (ScalarType::I16, float),
            ScalarType::F32 => (ScalarType::I32, ScalarType::F32),
            ScalarType::F64 => (ScalarType::I64, ScalarType::F64),
            float @ (ScalarType::F8E4M3FN | ScalarType::F8E5M2) => (ScalarType::I8, float),
            integer => return self.function.scalar(integer, bits),
        };
        let bits = self.function.scalar(integer, bits)?;
        self.function.bitcast(bits, float)
    }

    /// Appends the operations of `expression`, whose elements have type `source`, followed by their conversion to
    /// elements of type `target`.
    fn converted(
        &mut self,
        operation: &'static str,
        expression: &Expression,
        source: DataType,
        target: DataType,
    ) -> Result<TileValue, Error> {
        let value = self.emit(expression)?;
        self.convert(operation, value, source, target)
    }

    /// Appends the conversion of `value` from elements of type `source` to elements of type `target`. A Boolean
    /// converts to zero or one, numeric values convert to the Boolean that holds unless they are zero, floating-point
    /// to integer conversions saturate with NaN mapped to zero, and integers of one width share their elements.
    fn convert(
        &mut self,
        operation: &'static str,
        value: TileValue,
        source: DataType,
        target: DataType,
    ) -> Result<TileValue, Error> {
        if source == target {
            return Ok(value);
        }
        let (from, to) = (element(operation, source)?, element(operation, target)?);
        if is_fp8(source) || is_fp8(target) {
            return match (source, target) {
                (DataType::F8E4M3FN | DataType::F8E5M2, DataType::BF16 | DataType::F16 | DataType::F32) => {
                    self.function.float_to_float(value, to)
                }
                (DataType::BF16 | DataType::F16 | DataType::F32, DataType::F8E4M3FN | DataType::F8E5M2) => {
                    self.narrow_to_fp8(value, from, target, to)
                }
                _ => Err(unsupported(operation, "FP8 conversions require `f16`, `bf16`, or `f32` counterparts")),
            };
        }
        match (source.is_floating_point(), target.is_floating_point()) {
            (true, true) => self.function.float_to_float(value, to),
            (true, false) if target == DataType::Boolean => {
                let zero = self.function.scalar(from, 0)?;
                self.function.compare(ComparisonDirection::NotEqual, value, zero, Signedness::Signed)
            }
            (true, false) => self.saturating_float_to_integer(value, source, target, to),
            (false, true) => self.function.integer_to_float(value, to, signedness(source)),
            (false, false) if target == DataType::Boolean => {
                let zero = self.function.scalar(from, 0)?;
                self.function.compare(ComparisonDirection::NotEqual, value, zero, signedness(source))
            }
            (false, false) => match scalar_bit_width(from).cmp(&scalar_bit_width(to)) {
                Ordering::Less => self.function.extend(value, to, signedness(source)),
                Ordering::Equal => Ok(value),
                Ordering::Greater => self.function.truncate(value, to),
            },
        }
    }

    /// Appends a non-saturating conversion from `f16`, `bf16`, or `f32` (i.e., `from`) to `f8e4m3fn` or `f8e5m2`
    /// (i.e., `target` and `to`) matching `ryft-core` rounding, signed NaN preservation, and overflow policies, where
    /// `f8e5m2` overflows to `+-inf` at `|x| >= 61440.0` and `f8e4m3fn` overflows to signed NaN at `|x| > 464.0`,
    /// overriding PTX's saturating `ftof` behavior.
    fn narrow_to_fp8(
        &mut self,
        value: TileValue,
        from: ScalarType,
        target: DataType,
        to: ScalarType,
    ) -> Result<TileValue, Error> {
        let (integer_type, sign_bit) = match from {
            ScalarType::F16 | ScalarType::BF16 => (ScalarType::I16, 1u64 << 15),
            ScalarType::F32 => (ScalarType::I32, 1u64 << 31),
            _ => unreachable!(),
        };
        let encode = |number: f32| match from {
            ScalarType::F16 => f16::from_f32(number).to_bits() as u64,
            ScalarType::BF16 => bf16::from_f32(number).to_bits() as u64,
            ScalarType::F32 => number.to_bits() as u64,
            _ => unreachable!(),
        };
        let narrowed = self.function.float_to_float(value, to)?;
        let narrowed_bits = self.function.bitcast(narrowed, ScalarType::I8)?;
        let raw = self.function.bitcast(value, integer_type)?;
        let sign_mask = self.function.scalar(integer_type, sign_bit)?;
        let sign = self.function.and(raw, sign_mask)?;
        let zero = self.function.scalar(integer_type, 0)?;
        let is_negative = self.function.compare(ComparisonDirection::NotEqual, sign, zero, Signedness::Unsigned)?;
        let is_nan = self.function.compare(ComparisonDirection::NotEqual, value, value, Signedness::Signed)?;
        let result_bits = match target {
            DataType::F8E4M3FN => {
                let abs_value = self.function.abs(value)?;
                let limit = self.function.scalar(from, encode(464.0))?;
                let overflow =
                    self.function.compare(ComparisonDirection::GreaterThan, abs_value, limit, Signedness::Signed)?;
                let special = self.function.or(overflow, is_nan)?;
                let positive_nan = self.function.scalar(ScalarType::I8, 0x7f)?;
                let negative_nan = self.function.scalar(ScalarType::I8, 0xff)?;
                let signed_nan = self.function.select(is_negative, negative_nan, positive_nan)?;
                self.function.select(special, signed_nan, narrowed_bits)?
            }
            DataType::F8E5M2 => {
                let positive_limit = self.function.scalar(from, encode(61440.0))?;
                let negative_limit = self.function.scalar(from, encode(-61440.0))?;
                let positive_overflow = self.function.compare(
                    ComparisonDirection::GreaterThanOrEqual,
                    value,
                    positive_limit,
                    Signedness::Signed,
                )?;
                let negative_overflow = self.function.compare(
                    ComparisonDirection::LessThanOrEqual,
                    value,
                    negative_limit,
                    Signedness::Signed,
                )?;
                let positive_infinity = self.function.scalar(ScalarType::I8, 0x7c)?;
                let negative_infinity = self.function.scalar(ScalarType::I8, 0xfc)?;
                let positive_nan = self.function.scalar(ScalarType::I8, 0x7e)?;
                let negative_nan = self.function.scalar(ScalarType::I8, 0xfe)?;
                let signed_nan = self.function.select(is_negative, negative_nan, positive_nan)?;
                let with_positive = self.function.select(positive_overflow, positive_infinity, narrowed_bits)?;
                let with_infinity = self.function.select(negative_overflow, negative_infinity, with_positive)?;
                self.function.select(is_nan, signed_nan, with_infinity)?
            }
            _ => unreachable!(),
        };
        self.function.bitcast(result_bits, to)
    }

    /// Appends a saturating truncating conversion from an IEEE or `bf16` floating-point tile `value` of `source` to
    /// the integer element type `target` (i.e., `to`), mapping NaN to zero and clamping out-of-range values to the
    /// numeric bounds of `target`.
    fn saturating_float_to_integer(
        &mut self,
        value: TileValue,
        source: DataType,
        target: DataType,
        to: ScalarType,
    ) -> Result<TileValue, Error> {
        // Widen half-precision inputs to `f32` so every power-of-two integer bound is exact without overflowing `f16`.
        let (widened, work_float) = if matches!(source, DataType::BF16 | DataType::F16) {
            (self.function.float_to_float(value, ScalarType::F32)?, ScalarType::F32)
        } else {
            (value, if source == DataType::F64 { ScalarType::F64 } else { ScalarType::F32 })
        };
        let encode_float = |number: f64| {
            if work_float == ScalarType::F64 { number.to_bits() } else { (number as f32).to_bits() as u64 }
        };
        let bits = target.bit_width() as i32;
        let signed = target.is_signed();
        let lower_bound = if signed { -2.0f64.powi(bits - 1) } else { 0.0 };
        let upper_bound = if signed { 2.0f64.powi(bits - 1) } else { 2.0f64.powi(bits) };
        let lower_float = self.function.scalar(work_float, encode_float(lower_bound))?;
        let upper_float = self.function.scalar(work_float, encode_float(upper_bound))?;
        let zero_float = self.function.scalar(work_float, 0)?;
        let too_low =
            self.function
                .compare(ComparisonDirection::LessThanOrEqual, widened, lower_float, Signedness::Signed)?;
        let too_high =
            self.function
                .compare(ComparisonDirection::GreaterThanOrEqual, widened, upper_float, Signedness::Signed)?;
        let nan = self.function.compare(ComparisonDirection::NotEqual, widened, widened, Signedness::Signed)?;
        let out_of_bounds = self.function.or(too_low, too_high)?;
        let out_of_bounds = self.function.or(out_of_bounds, nan)?;
        let safe = self.function.select(out_of_bounds, zero_float, widened)?;
        let converted = self.function.float_to_integer(safe, to, signedness(target))?;
        if signed {
            let minimum = self.function.scalar(to, 1u64 << (bits - 1))?;
            let maximum = self.function.scalar(to, (1u64 << (bits - 1)) - 1)?;
            let clamped = self.function.select(too_low, minimum, converted)?;
            self.function.select(too_high, maximum, clamped)
        } else {
            let maximum = self.function.scalar(to, u64::MAX)?;
            self.function.select(too_high, maximum, converted)
        }
    }

    /// Applies one supported [`ArrayReferenceTransform`] while preserving enclosing window bounds.
    fn apply_transform(
        &mut self,
        reference: &mut Value,
        transform: &ArrayReferenceTransform,
        operation: &'static str,
    ) -> Result<(), Error> {
        self.charge(1)?;
        let Value::Reference { starts, shape, limits, axes, fixed, validity, .. } = reference else {
            return Err(unsupported(operation, "expected a global reference"));
        };
        match transform {
            ArrayReferenceTransform::Index { axis, index: ArrayReferenceTransformIndex::Static(index) } => {
                let coordinate = Expression::add(starts.remove(*axis), Expression::dimension(*index));
                let coordinate = Expression::Tile(self.emit(&coordinate)?);
                validity.push(Expression::less_than(coordinate.clone(), limits.remove(*axis)));
                fixed[axes.remove(*axis)] = Some(coordinate);
                shape.remove(*axis);
            }
            ArrayReferenceTransform::Index { axis: _, index: ArrayReferenceTransformIndex::Dynamic } => {
                return Err(unsupported(operation, "dynamic reference transforms are unsupported"));
            }
            ArrayReferenceTransform::Slice { axes: selections } => {
                if selections.iter().any(|selection| selection.stride() != 1) {
                    return Err(unsupported(operation, "strided reference transforms are unsupported"));
                }
                for (axis, selection) in selections.iter().enumerate() {
                    let start = Expression::add(starts[axis].clone(), Expression::dimension(selection.start()));
                    starts[axis] = Expression::Tile(self.emit(&start)?);
                    let end = Expression::add(starts[axis].clone(), Expression::dimension(selection.size()));
                    let limit = Expression::minimum(limits[axis].clone(), end);
                    limits[axis] = Expression::Tile(self.emit(&limit)?);
                    shape[axis] = selection.size();
                }
            }
        }
        Ok(())
    }

    /// Returns the mask of the logical elements of an intermediate tile with the logical `shape`, which excludes its
    /// physical padding.
    fn shape_mask(&mut self, shape: &[usize]) -> Result<Expression, Error> {
        let mut mask = None;
        for (axis, &extent) in shape.iter().enumerate() {
            let mut dimensions = vec![1; shape.len()];
            dimensions[axis] = extent.max(1).next_power_of_two() as i64;
            let index = self.function.iota(dimensions[axis], ScalarType::I32)?;
            let index = self.function.reshape(index, &dimensions)?;
            let valid =
                Expression::less_than(Expression::Tile(index), Expression::Scalar(ScalarType::I32, extent as u64));
            mask = Some(match mask {
                Some(mask) => Expression::and(mask, valid),
                None => valid,
            });
        }
        Ok(mask.unwrap_or(Expression::TRUE))
    }

    /// Returns the parameter of a global window, its global element indices along the physical parameter axes, and its
    /// validity mask, which excludes logical tile padding, elements beyond the enclosing window, and indexed axis
    /// coordinates outside their window. A window into a rank-0 parameter selects its only element, which is always
    /// valid.
    fn window(
        &mut self,
        operation: &'static str,
        reference: &Value,
    ) -> Result<(usize, Vec<Expression>, Expression), Error> {
        let Value::Reference { parameter, starts, shape, limits, axes, fixed, validity } = reference else {
            unreachable!()
        };
        validate_tile(operation, shape)?;
        if fixed.is_empty() {
            return Ok((*parameter, vec![Expression::dimension(0)], Expression::TRUE));
        }
        let mut indices = fixed.clone();
        let mut mask = None;
        for (axis, ((&extent, start), limit)) in shape.iter().zip(starts).zip(limits).enumerate() {
            let mut dimensions = vec![1; shape.len()];
            dimensions[axis] = extent.max(1).next_power_of_two() as i64;
            let local = self.function.iota(dimensions[axis], ScalarType::I64)?;
            let local = self.function.reshape(local, &dimensions)?;
            let start = self.emit(start)?;
            let index = Expression::Tile(self.function.add(start, local)?);
            let valid = Expression::and(
                Expression::less_than(Expression::Tile(local), Expression::dimension(extent)),
                Expression::less_than(index.clone(), limit.clone()),
            );
            mask = Some(match mask {
                Some(mask) => Expression::and(mask, valid),
                None => valid,
            });
            indices[axes[axis]] = Some(index);
        }
        for condition in validity {
            mask = Some(match mask {
                Some(mask) => Expression::and(mask, condition.clone()),
                None => condition.clone(),
            });
        }
        Ok((*parameter, indices.into_iter().map(Option::unwrap).collect(), mask.unwrap_or(Expression::TRUE)))
    }

    /// Returns the parameter and global element indices of a global window together with the intersection of its
    /// validity mask with the explicit Boolean tile `mask`.
    fn masked_window(
        &mut self,
        operation: &'static str,
        reference: &Value,
        mask: &Expression,
    ) -> Result<(usize, Vec<Expression>, TileValue), Error> {
        let (parameter, indices, validity) = self.window(operation, reference)?;
        let mask = if validity == Expression::TRUE { mask.clone() } else { Expression::and(validity, mask.clone()) };
        Ok((parameter, indices, self.emit(&mask)?))
    }

    /// Computes the parameter index, element pointers, and validity mask bounded by the runtime extents of `reference`
    /// once so read-modify-write and atomic updates do not emit address and bounds expressions twice.
    fn window_pointers(
        &mut self,
        operation: &'static str,
        reference: &Value,
    ) -> Result<(usize, TileValue, TileValue), Error> {
        let (parameter, indices, mask) = self.window(operation, reference)?;
        let indices = self.emit_all(&indices)?;
        let mask = self.emit(&mask)?;
        let (pointers, mask) = self.element_pointers(parameter, &indices, mask)?;
        Ok((parameter, pointers, mask))
    }

    /// Appends the address arithmetic of an access to the elements of parameter `parameter` at `indices`, which has
    /// one index tile per physical axis. Returns one pointer per element and the intersection of `mask` with the
    /// elements whose indices lie inside the runtime extents of the parameter. The `i32` extents are sign-extended and
    /// compared as unsigned integers, so one comparison rejects negative and out-of-bounds indices.
    fn element_pointers(
        &mut self,
        parameter: usize,
        indices: &[TileValue],
        mask: TileValue,
    ) -> Result<(TileValue, TileValue), Error> {
        let mut shape = Vec::new();
        for &index in indices {
            shape = common_shape(&shape, self.function.shape(index)?)?;
        }
        let mut bounds = None;
        let mut offset = None;
        for (axis, &index) in indices.iter().enumerate() {
            let index = self.function.broadcast(index, &shape)?;
            let extent = self.globals[parameter].extents[axis];
            let extent = self.function.extend(extent, ScalarType::I64, Signedness::Signed)?;
            let inside = self.function.compare(ComparisonDirection::LessThan, index, extent, Signedness::Unsigned)?;
            bounds = Some(match bounds {
                Some(bounds) => self.function.and(bounds, inside)?,
                None => inside,
            });
            let stride = self.globals[parameter].strides[axis];
            let scaled = if stride == 1 {
                index
            } else {
                let stride = self.function.scalar(ScalarType::I64, stride as u64)?;
                self.function.multiply(index, stride)?
            };
            offset = Some(match offset {
                Some(offset) => self.function.add(offset, scaled)?,
                None => scaled,
            });
        }
        // Every parameter has at least one physical axis.
        let pointers = self.function.offset(self.globals[parameter].pointer, offset.unwrap())?;
        let mask = self.function.broadcast(mask, &shape)?;
        let mask = self.function.and(bounds.unwrap(), mask)?;
        Ok((pointers, mask))
    }

    /// Appends the load of the elements of parameter `parameter` at `indices` that `mask` selects. Every other element
    /// of the result is the corresponding element of `other`, or zero without it.
    fn gather(
        &mut self,
        operation: &'static str,
        parameter: usize,
        indices: &[Expression],
        mask: &Expression,
        other: Option<&Expression>,
    ) -> Result<TileValue, Error> {
        let indices = self.emit_all(indices)?;
        let mask = self.emit(mask)?;
        let other = other.map(|other| self.emit(other)).transpose()?;
        let (pointers, mask) = self.element_pointers(parameter, &indices, mask)?;
        let padding = match other {
            Some(other) => other,
            None => self.function.scalar(element(operation, self.globals[parameter].data_type)?, 0)?,
        };
        self.function.load_pointers(pointers, mask, padding)
    }

    /// Appends the store of the elements of `value` that `mask` selects to parameter `parameter` at `indices`.
    fn scatter(
        &mut self,
        parameter: usize,
        indices: &[Expression],
        value: &Expression,
        mask: &Expression,
    ) -> Result<(), Error> {
        let indices = self.emit_all(indices)?;
        let value = self.emit(value)?;
        let mask = self.emit(mask)?;
        let (pointers, mask) = self.element_pointers(parameter, &indices, mask)?;
        self.function.store_pointers(pointers, value, mask)
    }

    /// Appends the load of the elements that `mask` selects and takes the corresponding element of `other` for every
    /// other element. Selecting explicitly preserves a non-uniform fallback tile.
    fn masked_gather(
        &mut self,
        operation: &'static str,
        parameter: usize,
        indices: &[Expression],
        mask: TileValue,
        other: &Expression,
    ) -> Result<TileValue, Error> {
        let loaded = self.gather(operation, parameter, indices, &Expression::Tile(mask), None)?;
        let other = self.emit(other)?;
        self.function.select(mask, loaded, other)
    }

    /// Appends the load of a clipped global window, whose invalid elements are those of `other`, or zero without it.
    fn read(
        &mut self,
        operation: &'static str,
        reference: &Value,
        other: Option<&Expression>,
    ) -> Result<TileValue, Error> {
        let (parameter, indices, mask) = self.window(operation, reference)?;
        if matches!(reference, Value::Reference { fixed, .. } if fixed.is_empty()) {
            // A rank-0 parameter has one physical element, which is the only tile of a partition view with one element
            // per tile.
            let index = self.function.scalar(ScalarType::I32, 0)?;
            let view = self.function.partition_view(self.globals[parameter].view, &[1], None)?;
            let element = self.function.load(view, &[index])?;
            return self.function.reshape(element, &[]);
        }
        self.gather(operation, parameter, &indices, &mask, other)
    }

    /// Appends the store of `value` to the valid elements of a global window.
    fn write(&mut self, operation: &'static str, reference: &Value, value: &Expression) -> Result<(), Error> {
        let (parameter, indices, mask) = self.window(operation, reference)?;
        if matches!(reference, Value::Reference { fixed, .. } if fixed.is_empty()) {
            let index = self.function.scalar(ScalarType::I32, 0)?;
            let value = self.emit(value)?;
            let element = self.function.reshape(value, &[1])?;
            let view = self.function.partition_view(self.globals[parameter].view, &[1], None)?;
            return self.function.store(view, &[index], element);
        }
        self.scatter(parameter, &indices, value, &mask)
    }

    /// Lowers an ordinary [`ArrayOperation`], retaining its canonical logical output type.
    fn array(
        &mut self,
        operation: &ArrayOperation<Array>,
        inputs: &[&Expression],
        types: &[ArrayType],
        output: &ArrayType,
    ) -> Result<Expression, Error> {
        let shape = validate_shape(operation.name(), output)?;
        for r#type in types {
            validate_shape(operation.name(), r#type)?;
        }
        let data_type = output.data_type();
        let target = element(operation.name(), data_type)?;
        let physical = physical_shape(&shape);
        // Core chooses the common element type of the operands of promoting operations, and each operand converts to
        // it at every use.
        let sources = types.iter().map(ArrayType::data_type).collect::<Vec<_>>();
        let mut targets = sources.clone();
        if matches!(operation, ArrayOperation::Pow(_)) {
            targets = vec![data_type, data_type];
        } else {
            let promoted_range = match operation {
                ArrayOperation::Min(_)
                | ArrayOperation::Max(_)
                | ArrayOperation::Add(_)
                | ArrayOperation::Sub(_)
                | ArrayOperation::SaturatingSub(_)
                | ArrayOperation::Mul(_)
                | ArrayOperation::Div(_)
                | ArrayOperation::Rem(_)
                | ArrayOperation::Atan2(_)
                | ArrayOperation::And(_)
                | ArrayOperation::Or(_)
                | ArrayOperation::Xor(_)
                | ArrayOperation::Compare(_) => Some(0..2),
                ArrayOperation::Clamp(_) => Some(0..3),
                ArrayOperation::Select(_) => Some(1..3),
                _ => None,
            };
            if let Some(range) = promoted_range {
                let promoted = DataType::promoted(&sources[range.clone()]).map_err(TypeError::custom)?;
                for index in range {
                    if sources[index] != promoted {
                        element(operation.name(), promoted)?;
                        targets[index] = promoted;
                    }
                }
            }
        }
        let input = |lowering: &mut Self, index: usize| {
            lowering.converted(operation.name(), inputs[index], sources[index], targets[index])
        };
        let result = match operation {
            ArrayOperation::Zero(_) | ArrayOperation::ZeroLike(_) => self.function.full(&physical, target, 0)?,
            ArrayOperation::One(_) | ArrayOperation::OneLike(_) => {
                self.function.full(&physical, target, one_bits(target))?
            }
            ArrayOperation::Constant(operation) => {
                return Ok(Expression::Tile(self.constant(operation.name(), operation.value())?));
            }
            ArrayOperation::Iota(iota) => self.iota(operation.name(), &physical, iota.dimension(), data_type)?,
            ArrayOperation::FillLike(operation) => {
                // The fill value is a rank-0 literal, so its logical bytes encode exactly one element.
                let bytes = operation.value().logical_bytes();
                let mut bits = [0u8; 8];
                bits[..bytes.len()].copy_from_slice(&bytes);
                let scalar = self.literal(operation.name(), data_type, u64::from_le_bytes(bits))?;
                self.function.broadcast(scalar, &physical)?
            }
            ArrayOperation::IotaLike(iota) => self.iota(operation.name(), &physical, iota.dimension(), data_type)?,
            ArrayOperation::Min(_) | ArrayOperation::Max(_) if !is_fp8(data_type) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.extremum_value(matches!(operation, ArrayOperation::Max(_)), left, right, targets[0])?
            }
            ArrayOperation::Clamp(_) if !is_fp8(data_type) => {
                let (lower, value, upper) = (input(self, 0)?, input(self, 1)?, input(self, 2)?);
                let above_lower = self.extremum_value(true, value, lower, data_type)?;
                self.extremum_value(false, above_lower, upper, data_type)?
            }
            ArrayOperation::Sign(_) if !is_fp8(data_type) => {
                let value = input(self, 0)?;
                self.sign_value(value, data_type, target)?
            }
            ArrayOperation::Neg(_) if !is_fp8(data_type) => {
                let value = input(self, 0)?;
                self.function.negate(value)?
            }
            ArrayOperation::Abs(_) if !is_fp8(data_type) => {
                let value = input(self, 0)?;
                self.function.abs(value)?
            }
            ArrayOperation::Add(_) if !is_fp8(data_type) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.add(left, right)?
            }
            ArrayOperation::Sub(_) if !is_fp8(data_type) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.subtract(left, right)?
            }
            ArrayOperation::SaturatingSub(_) if data_type.is_integer() => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.saturating_sub_value(left, right, data_type, target)?
            }
            ArrayOperation::Mul(_) if !is_fp8(data_type) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.multiply(left, right)?
            }
            ArrayOperation::Div(_) if is_arithmetic_float(data_type) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.divide(left, right)?
            }
            ArrayOperation::Div(_) if data_type.is_integer() => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.integer_div_or_rem(left, right, data_type, target, false)?
            }
            ArrayOperation::Rem(_) if is_arithmetic_float(data_type) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.float_remainder(left, right)?
            }
            ArrayOperation::Rem(_) if data_type.is_integer() => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.integer_div_or_rem(left, right, data_type, target, true)?
            }
            ArrayOperation::Pow(_) if is_arithmetic_float(data_type) => {
                let (base, exponent) = (input(self, 0)?, input(self, 1)?);
                self.function.pow(base, exponent)?
            }
            ArrayOperation::Sqrt(sqrt) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), sqrt.accuracy())?;
                let value = input(self, 0)?;
                self.function.sqrt(value)?
            }
            ArrayOperation::Rsqrt(rsqrt) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), rsqrt.accuracy())?;
                let value = input(self, 0)?;
                self.function.rsqrt(value)?
            }
            ArrayOperation::Sin(sin) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), sin.accuracy())?;
                let value = input(self, 0)?;
                self.function.sin(value)?
            }
            ArrayOperation::Cos(cos) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), cos.accuracy())?;
                let value = input(self, 0)?;
                self.function.cos(value)?
            }
            ArrayOperation::Tan(tan) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), tan.accuracy())?;
                let value = input(self, 0)?;
                self.function.tan(value)?
            }
            ArrayOperation::Tanh(tanh) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), tanh.accuracy())?;
                let value = input(self, 0)?;
                self.function.tanh(value)?
            }
            ArrayOperation::Atan2(_) if is_arithmetic_float(data_type) => {
                let (y, x) = (input(self, 0)?, input(self, 1)?);
                self.function.atan2(y, x)?
            }
            ArrayOperation::Exp(exp) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), exp.accuracy())?;
                let value = input(self, 0)?;
                self.function.exp(value)?
            }
            ArrayOperation::ExpM1(exp_m1) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), exp_m1.accuracy())?;
                let value = input(self, 0)?;
                self.exp_m1_value(value, target)?
            }
            ArrayOperation::Log(log) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), log.accuracy())?;
                let value = input(self, 0)?;
                self.function.log(value)?
            }
            ArrayOperation::Ln1p(ln_1p) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), ln_1p.accuracy())?;
                let value = input(self, 0)?;
                self.ln_1p_value(value, target)?
            }
            ArrayOperation::Logistic(logistic) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), logistic.accuracy())?;
                let value = input(self, 0)?;
                self.logistic_value(value, target)?
            }
            ArrayOperation::Floor(_) if is_arithmetic_float(data_type) => {
                let value = input(self, 0)?;
                self.function.floor(value)?
            }
            ArrayOperation::Ceil(_) if is_arithmetic_float(data_type) => {
                let value = input(self, 0)?;
                self.function.ceil(value)?
            }
            ArrayOperation::Not(_) if data_type == DataType::Boolean || data_type.is_integer() => {
                let value = input(self, 0)?;
                let ones = self.function.scalar(target, if target == ScalarType::I1 { 1 } else { u64::MAX })?;
                self.function.xor(value, ones)?
            }
            ArrayOperation::And(_) if data_type == DataType::Boolean || data_type.is_integer() => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.and(left, right)?
            }
            ArrayOperation::Or(_) if data_type == DataType::Boolean || data_type.is_integer() => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.or(left, right)?
            }
            ArrayOperation::Xor(_) if data_type == DataType::Boolean || data_type.is_integer() => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.xor(left, right)?
            }
            ArrayOperation::Reduce(reduce) => {
                self.reduce_array(operation.name(), reduce, inputs[0], &types[0], sources[0], data_type)?
            }
            ArrayOperation::Cumulative(cumulative) => self.cumulative_array(
                operation.name(),
                cumulative,
                inputs[0],
                &types[0],
                sources[0],
                data_type,
                &physical,
            )?,
            ArrayOperation::Dot(dot) => {
                self.dot_array(operation.name(), dot, inputs, types, &sources, data_type, &physical)?
            }
            ArrayOperation::ScaledDot(_) => {
                return Err(unsupported(
                    operation.name(),
                    "canonical low-precision byte storage and scaled-dot rounding are not interchangeable with packed \
                     cuTile `mmaf_scaled`",
                ));
            }
            ArrayOperation::Compare(operation) if !is_fp8(targets[0]) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.compare(operation.direction(), left, right, signedness(targets[0]))?
            }
            ArrayOperation::Select(_) => {
                let (condition, on_true, on_false) = (input(self, 0)?, input(self, 1)?, input(self, 2)?);
                self.function.select(condition, on_true, on_false)?
            }
            ArrayOperation::Transpose(operation) => {
                let permutation = operation.permutation().normalize(shape.len()).map_err(ProgramError::from)?;
                let value = input(self, 0)?;
                self.function.permute(value, &permutation)?
            }
            ArrayOperation::Reshape(reshape) => {
                if reshape.output_sharding().is_some() {
                    return Err(unsupported(operation.name(), "output shardings are unsupported"));
                }
                let source_shape = validate_shape(operation.name(), &types[0])?;
                let power_of_two = source_shape.iter().all(|extent| extent.is_power_of_two())
                    && shape.iter().all(|extent| extent.is_power_of_two());
                let unit_axes_only = source_shape
                    .iter()
                    .copied()
                    .filter(|&extent| extent != 1)
                    .eq(shape.iter().copied().filter(|&extent| extent != 1));
                if !power_of_two && !unit_axes_only {
                    return Err(unsupported(operation.name(), "array operation or shape is outside the cuTile subset"));
                }
                let value = input(self, 0)?;
                self.function.reshape(value, &physical)?
            }
            ArrayOperation::Broadcast(broadcast) => {
                self.broadcast(operation.name(), inputs[0], &types[0], broadcast.output_axes(), &physical)?
            }
            ArrayOperation::BroadcastLike(broadcast) => {
                self.broadcast(operation.name(), inputs[0], &types[0], broadcast.output_axes(), &physical)?
            }
            ArrayOperation::ConvertElementType(operation) => {
                if sources[0] == data_type {
                    return Ok(inputs[0].clone());
                }
                if operation.bitcast() {
                    let source = element(operation.name(), sources[0])?;
                    if validate_shape(operation.name(), &types[0])? != shape
                        || sources[0] == DataType::Boolean
                        || data_type == DataType::Boolean
                        || scalar_bit_width(source) != scalar_bit_width(target)
                    {
                        return Err(unsupported(
                            operation.name(),
                            "bitcasts require equal-width non-Boolean element types",
                        ));
                    }
                    let value = input(self, 0)?;
                    self.function.bitcast(value, target)?
                } else {
                    let value = input(self, 0)?;
                    self.convert(operation.name(), value, sources[0], data_type)?
                }
            }
            _ => return Err(unsupported(operation.name(), "array operation or shape is outside the cuTile subset")),
        };
        Ok(Expression::Tile(result))
    }

    /// Appends the coordinates of a tile with the physical shape `physical` along `axis`, converted to elements of
    /// type `data_type`. Coordinates in the physical padding exceed the logical extent, which is harmless because
    /// padding never reaches global memory.
    fn iota(
        &mut self,
        operation: &'static str,
        physical: &[i64],
        axis: usize,
        data_type: DataType,
    ) -> Result<TileValue, Error> {
        let mut expanded = vec![1; physical.len()];
        expanded[axis] = physical[axis];
        let coordinates = self.function.iota(physical[axis], ScalarType::I64)?;
        let coordinates = self.function.reshape(coordinates, &expanded)?;
        let coordinates = self.function.broadcast(coordinates, physical)?;
        self.convert(operation, coordinates, DataType::I64, data_type)
    }

    /// Appends the canonical elementwise extremum of `left` and `right` for `data_type`, propagating NaN on
    /// floating-point elements and using logical conjunction/disjunction on Booleans.
    fn extremum_value(
        &mut self,
        maximum: bool,
        left: TileValue,
        right: TileValue,
        data_type: DataType,
    ) -> Result<TileValue, Error> {
        let sign = signedness(data_type);
        if data_type == DataType::Boolean {
            if maximum { self.function.or(left, right) } else { self.function.and(left, right) }
        } else if data_type.is_floating_point() {
            // Tile IR extrema return the non-NaN operand when one operand is NaN, whereas canonical extrema propagate
            // NaN from either operand without re-emitting the inputs.
            let left_nan = self.function.compare(ComparisonDirection::NotEqual, left, left, sign)?;
            let right_nan = self.function.compare(ComparisonDirection::NotEqual, right, right, sign)?;
            let extremum = if maximum {
                self.function.maximum(left, right, sign)?
            } else {
                self.function.minimum(left, right, sign)?
            };
            let extremum = self.function.select(right_nan, right, extremum)?;
            self.function.select(left_nan, left, extremum)
        } else if maximum {
            self.function.maximum(left, right, sign)
        } else {
            self.function.minimum(left, right, sign)
        }
    }

    /// Appends the elementwise sign of `value` for `data_type`, preserving floating-point signed zeros and NaNs.
    fn sign_value(&mut self, value: TileValue, data_type: DataType, target: ScalarType) -> Result<TileValue, Error> {
        let zero = self.function.scalar(target, 0)?;
        let one = self.function.scalar(target, one_bits(target))?;
        if data_type.is_floating_point() {
            let minus_one = self.function.negate(one)?;
            let positive = self.function.compare(ComparisonDirection::GreaterThan, value, zero, Signedness::Signed)?;
            let negative = self.function.compare(ComparisonDirection::LessThan, value, zero, Signedness::Signed)?;
            let positive_or_self = self.function.select(positive, one, value)?;
            self.function.select(negative, minus_one, positive_or_self)
        } else if data_type.is_signed() {
            let minus_one = self.function.scalar(target, u64::MAX)?;
            let positive = self.function.compare(ComparisonDirection::GreaterThan, value, zero, Signedness::Signed)?;
            let negative = self.function.compare(ComparisonDirection::LessThan, value, zero, Signedness::Signed)?;
            let positive_or_zero = self.function.select(positive, one, zero)?;
            self.function.select(negative, minus_one, positive_or_zero)
        } else {
            let nonzero = self.function.compare(ComparisonDirection::NotEqual, value, zero, Signedness::Unsigned)?;
            self.function.select(nonzero, one, zero)
        }
    }

    /// Appends integer saturating subtraction over `left` and `right`.
    fn saturating_sub_value(
        &mut self,
        left: TileValue,
        right: TileValue,
        data_type: DataType,
        target: ScalarType,
    ) -> Result<TileValue, Error> {
        let difference = self.function.subtract(left, right)?;
        let zero = self.function.scalar(target, 0)?;
        if data_type.is_signed() {
            let opposite_signs = self.function.xor(left, right)?;
            let sign_changed = self.function.xor(left, difference)?;
            let overflow_bits = self.function.and(opposite_signs, sign_changed)?;
            let overflow =
                self.function.compare(ComparisonDirection::LessThan, overflow_bits, zero, Signedness::Signed)?;
            let negative_left = self.function.compare(ComparisonDirection::LessThan, left, zero, Signedness::Signed)?;
            let bits = data_type.bit_width();
            let minimum = self.function.scalar(target, 1u64 << (bits - 1))?;
            let maximum = self.function.scalar(target, (1u64 << (bits - 1)) - 1)?;
            let saturated = self.function.select(negative_left, minimum, maximum)?;
            self.function.select(overflow, saturated, difference)
        } else {
            let above = self.function.compare(ComparisonDirection::GreaterThan, left, right, Signedness::Unsigned)?;
            self.function.select(above, difference, zero)
        }
    }

    /// Appends total integer truncating division or remainder matching `ryft-core` semantics without exposing zero
    /// divisors or signed `MIN / -1` overflow to the underlying hardware division instruction.
    fn integer_div_or_rem(
        &mut self,
        left: TileValue,
        right: TileValue,
        data_type: DataType,
        target: ScalarType,
        remainder: bool,
    ) -> Result<TileValue, Error> {
        let sign = signedness(data_type);
        let zero = self.function.scalar(target, 0)?;
        let one = self.function.scalar(target, 1)?;
        let zero_divisor = self.function.compare(ComparisonDirection::Equal, right, zero, sign)?;
        let substitute_one = if data_type.is_signed() {
            let minimum = self.function.scalar(target, 1u64 << (data_type.bit_width() - 1))?;
            let minus_one = self.function.scalar(target, u64::MAX)?;
            let is_minimum = self.function.compare(ComparisonDirection::Equal, left, minimum, Signedness::Signed)?;
            let is_minus_one =
                self.function.compare(ComparisonDirection::Equal, right, minus_one, Signedness::Signed)?;
            let minimum_overflow = self.function.and(is_minimum, is_minus_one)?;
            self.function.or(zero_divisor, minimum_overflow)?
        } else {
            zero_divisor
        };
        let safe_right = self.function.select(substitute_one, one, right)?;
        if remainder {
            let result = self.function.integer_remainder(left, safe_right, sign)?;
            self.function.select(zero_divisor, left, result)
        } else {
            let result = self.function.integer_divide(left, safe_right, sign)?;
            let all_ones = self.function.scalar(target, u64::MAX)?;
            self.function.select(zero_divisor, all_ones, result)
        }
    }

    /// Appends `exp(value) - 1` retaining accuracy near zero and preserving signed zeros, infinities, and NaNs.
    fn exp_m1_value(&mut self, value: TileValue, target: ScalarType) -> Result<TileValue, Error> {
        let work = if matches!(target, ScalarType::F16 | ScalarType::BF16) { ScalarType::F32 } else { target };
        let x = self.function.float_to_float(value, work)?;
        let encode_float = |number: f64| {
            if work == ScalarType::F64 { number.to_bits() } else { (number as f32).to_bits() as u64 }
        };
        let one = self.function.scalar(work, one_bits(work))?;
        let half = self.function.scalar(work, encode_float(0.5))?;
        let two = self.function.scalar(work, encode_float(2.0))?;
        let u = self.function.exp(x)?;
        let u_minus_one = self.function.subtract(u, one)?;
        let is_unit = self.function.compare(ComparisonDirection::Equal, u, one, Signedness::Signed)?;
        let above_half = self.function.compare(ComparisonDirection::GreaterThan, u, half, Signedness::Signed)?;
        let below_two = self.function.compare(ComparisonDirection::LessThan, u, two, Signedness::Signed)?;
        let needs_compensation = self.function.and(above_half, below_two)?;
        let log_u = self.function.log(u)?;
        let scaled = self.function.divide(x, log_u)?;
        let compensated = self.function.multiply(u_minus_one, scaled)?;
        let non_unit = self.function.select(needs_compensation, compensated, u_minus_one)?;
        let result = self.function.select(is_unit, x, non_unit)?;
        self.function.float_to_float(result, target)
    }

    /// Appends `ln(1 + value)` retaining accuracy near zero and preserving signed zeros, infinities, and NaNs.
    fn ln_1p_value(&mut self, value: TileValue, target: ScalarType) -> Result<TileValue, Error> {
        let work = if matches!(target, ScalarType::F16 | ScalarType::BF16) { ScalarType::F32 } else { target };
        let x = self.function.float_to_float(value, work)?;
        let one = self.function.scalar(work, one_bits(work))?;
        let positive_infinity = self.function.scalar(work, positive_infinity_bits(work))?;
        let u = self.function.add(one, x)?;
        let u_minus_one = self.function.subtract(u, one)?;
        let log_u = self.function.log(u)?;
        let ratio = self.function.divide(x, u_minus_one)?;
        let refined = self.function.multiply(log_u, ratio)?;
        let is_infinite_u =
            self.function.compare(ComparisonDirection::Equal, u, positive_infinity, Signedness::Signed)?;
        let is_one_u = self.function.compare(ComparisonDirection::Equal, u, one, Signedness::Signed)?;
        let result = self.function.select(is_infinite_u, log_u, refined)?;
        let result = self.function.select(is_one_u, x, result)?;
        self.function.float_to_float(result, target)
    }

    /// Appends the elementwise logistic sigmoid `1 / (1 + exp(-value))` without overflowing on large negative inputs,
    /// preserving NaNs.
    fn logistic_value(&mut self, value: TileValue, target: ScalarType) -> Result<TileValue, Error> {
        let work_type = if matches!(target, ScalarType::F16 | ScalarType::BF16) { ScalarType::F32 } else { target };
        let x = self.function.float_to_float(value, work_type)?;
        let abs_x = self.function.abs(x)?;
        let negated_abs_x = self.function.negate(abs_x)?;
        let exp_term = self.function.exp(negated_abs_x)?;
        let zero = self.function.scalar(work_type, 0)?;
        let one = self.function.scalar(work_type, one_bits(work_type))?;
        let non_negative =
            self.function.compare(ComparisonDirection::GreaterThanOrEqual, x, zero, Signedness::Signed)?;
        let numerator = self.function.select(non_negative, one, exp_term)?;
        let denominator = self.function.add(one, exp_term)?;
        let result = self.function.divide(numerator, denominator)?;
        self.function.float_to_float(result, target)
    }

    /// Appends the [`ReduceOperation`] `reduce` over `input`, masking physical padding with the operator identity and
    /// propagating floating-point NaNs across extrema.
    fn reduce_array(
        &mut self,
        operation: &'static str,
        reduce: &ReduceOperation,
        input: &Expression,
        input_type: &ArrayType,
        source: DataType,
        data_type: DataType,
    ) -> Result<TileValue, Error> {
        if reduce.output_sharding().is_some() {
            return Err(unsupported(operation, "output shardings are unsupported"));
        }
        match reduce.kind() {
            ReductionKind::Sum | ReductionKind::Product => {}
            ReductionKind::Mean | ReductionKind::LogSumExp => {
                return Err(unsupported(operation, "reduction kind is outside the cuTile subset"));
            }
            ReductionKind::Max | ReductionKind::Min | ReductionKind::Any | ReductionKind::All => {}
        }
        if is_fp8(source) {
            return Err(unsupported(operation, "FP8 reductions require explicit widening"));
        }
        if matches!(reduce.kind(), ReductionKind::Any | ReductionKind::All) && source != DataType::Boolean {
            return Err(unsupported(operation, "Boolean reductions require Boolean inputs"));
        }
        if matches!(reduce.kind(), ReductionKind::Sum | ReductionKind::Product) && source == DataType::Boolean {
            return Err(unsupported(operation, "numeric reductions reject Boolean inputs"));
        }
        if reduce.axes().is_empty() {
            return self.emit(input);
        }
        let input_shape = validate_shape(operation, input_type)?;
        // Narrow sums and products accumulate in `f32` and round once to the output element type.
        let accumulated = if matches!(reduce.kind(), ReductionKind::Sum | ReductionKind::Product)
            && matches!(source, DataType::BF16 | DataType::F16)
        {
            DataType::F32
        } else {
            source
        };
        let accumulated_scalar = element(operation, accumulated)?;
        let (reduction, identity_bits) = match reduce.kind() {
            ReductionKind::Sum => (Reduction::Sum, 0),
            ReductionKind::Product => (Reduction::Product, one_bits(accumulated_scalar)),
            ReductionKind::Mean | ReductionKind::LogSumExp => unreachable!(),
            ReductionKind::Max if accumulated == DataType::Boolean => (Reduction::Or, 0),
            ReductionKind::Max => (Reduction::Maximum, min_bound_bits(accumulated)),
            ReductionKind::Min if accumulated == DataType::Boolean => (Reduction::And, 1),
            ReductionKind::Min => (Reduction::Minimum, max_bound_bits(accumulated)),
            ReductionKind::Any => (Reduction::Or, 0),
            ReductionKind::All => (Reduction::And, 1),
        };
        let mask = self.shape_mask(&input_shape)?;
        let valid = self.emit(&mask)?;
        let argument = self.converted(operation, input, source, accumulated)?;
        let identity = self.function.scalar(accumulated_scalar, identity_bits)?;
        let mut result = self.function.select(valid, argument, identity)?;
        // Tile IR extrema ignore NaN, whereas canonical extrema yield NaN whenever any valid reduced element is NaN.
        let mut any_nan = if accumulated.is_floating_point()
            && matches!(reduce.kind(), ReductionKind::Max | ReductionKind::Min)
        {
            let nan = self.function.compare(ComparisonDirection::NotEqual, argument, argument, Signedness::Signed)?;
            Some(self.function.and(valid, nan)?)
        } else {
            None
        };
        let mut axes = reduce.axes().to_vec();
        axes.sort_unstable_by(|left, right| right.cmp(left));
        for axis in axes {
            self.enter(operation)?;
            result = self.function.reduce(reduction, result, axis, signedness(accumulated))?;
            self.depth -= 1;
            if let Some(any_nan) = &mut any_nan {
                self.enter(operation)?;
                *any_nan = self.function.reduce(Reduction::Or, *any_nan, axis, Signedness::Unsigned)?;
                self.depth -= 1;
            }
        }
        if let Some(any_nan) = any_nan {
            let nan = self.function.scalar(accumulated_scalar, nan_bits(accumulated))?;
            result = self.function.select(any_nan, nan, result)?;
        }
        self.convert(operation, result, accumulated, data_type)
    }

    /// Appends the inclusive [`CumulativeOperation`] `cumulative` over one axis of `input`, masking physical padding
    /// along the scanned axis with the operator identity when that axis is not a power of two and propagating
    /// floating-point NaNs.
    #[allow(clippy::too_many_arguments)]
    fn cumulative_array(
        &mut self,
        operation: &'static str,
        cumulative: &CumulativeOperation,
        input: &Expression,
        input_type: &ArrayType,
        source: DataType,
        data_type: DataType,
        physical: &[i64],
    ) -> Result<TileValue, Error> {
        let target = element(operation, data_type)?;
        let (reduction, identity_bits) = match cumulative.kind() {
            CumulativeKind::Sum => {
                // Pad invalid lanes with `-0.0` to preserve negative zero tail sums while `Function::scan` records
                // `0.0` as the scan region identity attribute.
                let negative_zero = if data_type.is_floating_point() { 1u64 << (data_type.bit_width() - 1) } else { 0 };
                (Reduction::Sum, negative_zero)
            }
            CumulativeKind::Product => (Reduction::Product, one_bits(target)),
            CumulativeKind::LogSumExp => {
                return Err(unsupported(operation, "cumulative `log_sum_exp` is outside the cuTile subset"));
            }
            CumulativeKind::Max => (Reduction::Maximum, min_bound_bits(data_type)),
            CumulativeKind::Min => (Reduction::Minimum, max_bound_bits(data_type)),
        };
        if is_fp8(data_type) {
            return Err(unsupported(operation, "FP8 cumulative scans require explicit widening"));
        }
        let input_shape = validate_shape(operation, input_type)?;
        let axis = cumulative.axis();
        let reverse = cumulative.reverse();
        let value = self.converted(operation, input, source, data_type)?;
        let (padded, valid_axis) = if input_shape[axis].is_power_of_two() {
            (value, None)
        } else {
            let mut dimensions = vec![1; input_shape.len()];
            dimensions[axis] = physical[axis];
            let local = self.function.iota(physical[axis], ScalarType::I32)?;
            let local = self.function.reshape(local, &dimensions)?;
            let extent = self.function.scalar(ScalarType::I32, input_shape[axis] as u64)?;
            let valid = self.function.compare(ComparisonDirection::LessThan, local, extent, Signedness::Signed)?;
            let identity = self.function.scalar(target, identity_bits)?;
            (self.function.select(valid, value, identity)?, Some(valid))
        };
        self.enter(operation)?;
        let scanned = self.function.scan(reduction, padded, axis, reverse, signedness(data_type))?;
        self.depth -= 1;
        if data_type.is_floating_point() && matches!(cumulative.kind(), CumulativeKind::Max | CumulativeKind::Min) {
            let mut is_nan = self.function.compare(ComparisonDirection::NotEqual, value, value, Signedness::Signed)?;
            if let Some(valid) = valid_axis {
                is_nan = self.function.and(valid, is_nan)?;
            }
            self.enter(operation)?;
            let prefix_nan = self.function.scan(Reduction::Or, is_nan, axis, reverse, Signedness::Unsigned)?;
            self.depth -= 1;
            let nan = self.function.scalar(target, nan_bits(data_type))?;
            self.function.select(prefix_nan, nan, scanned)
        } else {
            Ok(scanned)
        }
    }

    /// Appends a generalized floating-point [`DotOperation`] `dot` lowered to one rank-2 or batched rank-3 `mmaf`
    /// operation.
    #[allow(clippy::too_many_arguments)]
    fn dot_array(
        &mut self,
        operation: &'static str,
        dot: &DotOperation,
        inputs: &[&Expression],
        types: &[ArrayType],
        sources: &[DataType],
        data_type: DataType,
        physical: &[i64],
    ) -> Result<TileValue, Error> {
        if dot.output_sharding().is_some() {
            return Err(unsupported(operation, "output shardings are unsupported"));
        }
        let lhs_shape = validate_shape(operation, &types[0])?;
        let rhs_shape = validate_shape(operation, &types[1])?;
        let dimensions = dot.dimensions();
        let lhs_batch = dimensions.lhs_batching_dimensions();
        let rhs_batch = dimensions.rhs_batching_dimensions();
        let lhs_contract = dimensions.lhs_contracting_dimensions();
        let rhs_contract = dimensions.rhs_contracting_dimensions();
        let lhs_result = dimensions.lhs_result_dimensions(lhs_shape.len());
        let rhs_result = dimensions.rhs_result_dimensions(rhs_shape.len());
        let group_admissible =
            |axes: &[usize], shape: &[usize]| axes.len() <= 1 || axes.iter().all(|&axis| shape[axis].is_power_of_two());
        if lhs_contract.is_empty()
            || !group_admissible(lhs_batch, &lhs_shape)
            || !group_admissible(&lhs_result, &lhs_shape)
            || !group_admissible(&rhs_result, &rhs_shape)
            || !group_admissible(lhs_contract, &lhs_shape)
        {
            return Err(unsupported(operation, "array operation or shape is outside the cuTile subset"));
        }

        let precision = dot.precision();
        let unsupported_precision =
            || unsupported(operation, &format!("precision `{precision}` has no qualified cuTile MMA conversion"));
        let (operand_data_type, mma_input_scalar, mma_accumulator_scalar, post_accumulation_data_type) = match precision
        {
            DotPrecision::Inputs { lhs: DotInputPrecision::Default, rhs: DotInputPrecision::Default } => {
                if sources[0] != sources[1] {
                    return Err(unsupported(operation, "unsupported cuTile MMA accumulation type"));
                }
                match (sources[0], data_type) {
                    (
                        input_type @ (DataType::F8E4M3FN | DataType::F8E5M2 | DataType::BF16 | DataType::F16),
                        DataType::F8E4M3FN | DataType::F8E5M2 | DataType::BF16 | DataType::F16 | DataType::F32,
                    )
                    | (input_type @ DataType::F32, DataType::F32) => {
                        (input_type, element(operation, input_type)?, ScalarType::F32, DataType::F32)
                    }
                    (DataType::F64, DataType::F64) => (DataType::F64, ScalarType::F64, ScalarType::F64, DataType::F64),
                    _ => return Err(unsupported(operation, "unsupported cuTile MMA accumulation type")),
                }
            }
            DotPrecision::Inputs { .. } => return Err(unsupported_precision()),
            DotPrecision::Algorithm(algorithm) => {
                if algorithm.lhs_component_count() != 1
                    || algorithm.rhs_component_count() != 1
                    || algorithm.primitive_operation_count() != 1
                    || algorithm.allow_imprecise_accumulation()
                    || algorithm.lhs_precision_type() != algorithm.rhs_precision_type()
                {
                    return Err(unsupported_precision());
                }
                match (algorithm.lhs_precision_type(), algorithm.accumulation_type()) {
                    (
                        input_type @ (DataType::F8E4M3FN | DataType::F8E5M2 | DataType::F16),
                        accumulation_type @ (DataType::F16 | DataType::F32),
                    ) => (
                        input_type,
                        element(operation, input_type)?,
                        element(operation, accumulation_type)?,
                        accumulation_type,
                    ),
                    (DataType::BF16, accumulation_type @ (DataType::BF16 | DataType::F32)) => {
                        (DataType::BF16, ScalarType::BF16, ScalarType::F32, accumulation_type)
                    }
                    (DataType::F64, DataType::F64) => (DataType::F64, ScalarType::F64, ScalarType::F64, DataType::F64),
                    _ => return Err(unsupported_precision()),
                }
            }
            DotPrecision::Preset(preset) => match preset {
                DotAlgorithmPreset::Any_F8_Any_F8_F32 if sources[0] == sources[1] && is_fp8(sources[0]) => {
                    (sources[0], element(operation, sources[0])?, ScalarType::F32, DataType::F32)
                }
                DotAlgorithmPreset::F16_F16_F16 => (DataType::F16, ScalarType::F16, ScalarType::F16, DataType::F16),
                DotAlgorithmPreset::F16_F16_F32 => (DataType::F16, ScalarType::F16, ScalarType::F32, DataType::F32),
                DotAlgorithmPreset::BF16_BF16_BF16 => {
                    (DataType::BF16, ScalarType::BF16, ScalarType::F32, DataType::BF16)
                }
                DotAlgorithmPreset::BF16_BF16_F32 => (DataType::BF16, ScalarType::BF16, ScalarType::F32, DataType::F32),
                DotAlgorithmPreset::TF32_TF32_F32 => (DataType::F32, ScalarType::TF32, ScalarType::F32, DataType::F32),
                DotAlgorithmPreset::F64_F64_F64 => (DataType::F64, ScalarType::F64, ScalarType::F64, DataType::F64),
                _ => return Err(unsupported_precision()),
            },
        };

        // Mask logical padding to zero before contracting so padded lanes contribute nothing to inner products.
        let left_mask = self.shape_mask(&lhs_shape)?;
        let right_mask = self.shape_mask(&rhs_shape)?;
        let mut operands = Vec::with_capacity(2);
        for (index, mask) in [left_mask, right_mask].iter().enumerate() {
            let valid = self.emit(mask)?;
            let value = self.converted(operation, inputs[index], sources[index], operand_data_type)?;
            let zero = self.function.scalar(element(operation, operand_data_type)?, 0)?;
            let masked = self.function.select(valid, value, zero)?;
            operands.push(if mma_input_scalar == ScalarType::TF32 {
                self.function.float_to_float(masked, ScalarType::TF32)?
            } else {
                masked
            });
        }

        let group_extent = |axes: &[usize], shape: &[usize]| -> i64 {
            axes.iter().map(|&axis| shape[axis].max(1).next_power_of_two() as i64).product()
        };
        let batch_extent = group_extent(lhs_batch, &lhs_shape);
        let m_extent = group_extent(&lhs_result, &lhs_shape);
        let k_extent = group_extent(lhs_contract, &lhs_shape);
        let n_extent = group_extent(&rhs_result, &rhs_shape);
        let (lhs_mma_shape, rhs_mma_shape, accumulator_mma_shape) = if lhs_batch.is_empty() {
            (vec![m_extent, k_extent], vec![k_extent, n_extent], vec![m_extent, n_extent])
        } else {
            (
                vec![batch_extent, m_extent, k_extent],
                vec![batch_extent, k_extent, n_extent],
                vec![batch_extent, m_extent, n_extent],
            )
        };
        let lhs_permutation = [lhs_batch, lhs_result.as_slice(), lhs_contract].concat();
        let rhs_permutation = [rhs_batch, rhs_contract, rhs_result.as_slice()].concat();
        let lhs = self.function.permute(operands[0], &lhs_permutation)?;
        let lhs = self.function.reshape(lhs, &lhs_mma_shape)?;
        let rhs = self.function.permute(operands[1], &rhs_permutation)?;
        let rhs = self.function.reshape(rhs, &rhs_mma_shape)?;
        let accumulator = self.function.full(&accumulator_mma_shape, mma_accumulator_scalar, 0)?;
        let product = self.function.multiply_matrices(lhs, rhs, accumulator)?;
        let product = if mma_accumulator_scalar == ScalarType::F32 && post_accumulation_data_type == DataType::BF16 {
            let rounded = self.function.float_to_float(product, ScalarType::BF16)?;
            self.convert(operation, rounded, DataType::BF16, data_type)?
        } else {
            let accumulator_data_type = match mma_accumulator_scalar {
                ScalarType::F16 => DataType::F16,
                ScalarType::F64 => DataType::F64,
                _ => DataType::F32,
            };
            self.convert(operation, product, accumulator_data_type, data_type)?
        };
        self.function.reshape(product, physical)
    }

    /// Appends the broadcast of `input` to a tile with the physical shape `physical`, where `output_axes` contains
    /// the output axis of each input axis. Unordered `output_axes` permute the input axes into ascending output order
    /// before inserting unit extents and broadcasting.
    fn broadcast(
        &mut self,
        operation: &'static str,
        input: &Expression,
        input_type: &ArrayType,
        output_axes: &[usize],
        physical: &[i64],
    ) -> Result<TileValue, Error> {
        let input_shape = physical_shape(&validate_shape(operation, input_type)?);
        let mut ordered = output_axes
            .iter()
            .copied()
            .enumerate()
            .map(|(source_axis, output_axis)| (output_axis, source_axis))
            .collect::<Vec<_>>();
        ordered.sort_unstable_by_key(|&(output_axis, _)| output_axis);
        let permutation = ordered.iter().map(|&(_, source_axis)| source_axis).collect::<Vec<_>>();
        let mut expanded = vec![1; physical.len()];
        for &(output_axis, source_axis) in &ordered {
            expanded[output_axis] = input_shape[source_axis];
        }
        let value = self.emit(input)?;
        let value = self.function.permute(value, &permutation)?;
        let value = self.function.reshape(value, &expanded)?;
        self.function.broadcast(value, physical)
    }
}

/// Returns how integer operations read the elements of `data_type`.
fn signedness(data_type: DataType) -> Signedness {
    match data_type {
        DataType::Boolean | DataType::U8 | DataType::U16 | DataType::U32 | DataType::U64 => Signedness::Unsigned,
        _ => Signedness::Signed,
    }
}

/// Returns the logical bit width of `element`.
fn scalar_bit_width(element: ScalarType) -> usize {
    match element {
        ScalarType::I1 => 1,
        ScalarType::I8 | ScalarType::F8E4M3FN | ScalarType::F8E5M2 => 8,
        ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => 16,
        ScalarType::I32 | ScalarType::F32 | ScalarType::TF32 => 32,
        ScalarType::I64 | ScalarType::F64 => 64,
        _ => unreachable!(),
    }
}

/// Returns whether `data_type` supports general Tile IR floating-point arithmetic (i.e., `bf16`, `f16`, `f32`, or
/// `f64`).
fn is_arithmetic_float(data_type: DataType) -> bool {
    matches!(data_type, DataType::BF16 | DataType::F16 | DataType::F32 | DataType::F64)
}

/// Returns whether `data_type` is an admitted 8-bit floating-point storage type (i.e., `f8e4m3fn` or `f8e5m2`).
fn is_fp8(data_type: DataType) -> bool {
    matches!(data_type, DataType::F8E4M3FN | DataType::F8E5M2)
}

/// Returns whether `data_type` supports Tile IR atomic addition (i.e., `i32`, `i64`, `u32`, `u64`, `bf16`, `f16`,
/// `f32`, or `f64`).
fn is_atomic_add_type(data_type: DataType) -> bool {
    matches!(
        data_type,
        DataType::I32
            | DataType::I64
            | DataType::U32
            | DataType::U64
            | DataType::BF16
            | DataType::F16
            | DataType::F32
            | DataType::F64,
    )
}

/// Returns the raw constant bit encoding of `1` for `target`.
fn one_bits(target: ScalarType) -> u64 {
    match target {
        ScalarType::F16 => f16::ONE.to_bits() as u64,
        ScalarType::BF16 => bf16::ONE.to_bits() as u64,
        ScalarType::F32 => 1.0f32.to_bits() as u64,
        ScalarType::F64 => 1.0f64.to_bits(),
        ScalarType::F8E4M3FN => 0x38,
        ScalarType::F8E5M2 => 0x3c,
        _ => 1,
    }
}

/// Returns the raw constant bit encoding of `+inf` for an arithmetic floating-point `target`.
fn positive_infinity_bits(target: ScalarType) -> u64 {
    match target {
        ScalarType::F16 => f16::INFINITY.to_bits() as u64,
        ScalarType::BF16 => bf16::INFINITY.to_bits() as u64,
        ScalarType::F32 => f32::INFINITY.to_bits() as u64,
        ScalarType::F64 => f64::INFINITY.to_bits(),
        _ => unreachable!(),
    }
}

/// Returns the raw constant bit encoding of the smallest value of `data_type` (i.e., the neutral identity of `Max`).
fn min_bound_bits(data_type: DataType) -> u64 {
    match data_type {
        DataType::BF16 => bf16::NEG_INFINITY.to_bits() as u64,
        DataType::F16 => f16::NEG_INFINITY.to_bits() as u64,
        DataType::F32 => f32::NEG_INFINITY.to_bits() as u64,
        DataType::F64 => f64::NEG_INFINITY.to_bits(),
        _ if data_type.is_signed() => 1u64 << (data_type.bit_width() - 1),
        _ => 0,
    }
}

/// Returns the raw constant bit encoding of the largest value of `data_type` (i.e., the neutral identity of `Min`).
fn max_bound_bits(data_type: DataType) -> u64 {
    match data_type {
        DataType::BF16 => bf16::INFINITY.to_bits() as u64,
        DataType::F16 => f16::INFINITY.to_bits() as u64,
        DataType::F32 => f32::INFINITY.to_bits() as u64,
        DataType::F64 => f64::INFINITY.to_bits(),
        _ if data_type.is_signed() => (1u64 << (data_type.bit_width() - 1)) - 1,
        _ => u64::MAX,
    }
}

/// Returns the canonical quiet NaN bit encoding for an arithmetic floating-point `data_type`.
fn nan_bits(data_type: DataType) -> u64 {
    match data_type {
        DataType::BF16 => bf16::NAN.to_bits() as u64,
        DataType::F16 => f16::NAN.to_bits() as u64,
        DataType::F32 => f32::NAN.to_bits() as u64,
        DataType::F64 => f64::NAN.to_bits(),
        _ => unreachable!(),
    }
}

/// Returns power-of-two physical tile extents.
fn physical_shape(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|extent| (*extent).max(1).next_power_of_two() as i64).collect()
}

/// Rejects unbounded expansion and unsupported physical tiles before code generation.
fn validate_tile(operation: &'static str, shape: &[usize]) -> Result<(), Error> {
    if shape.len() > 4
        || shape
            .iter()
            .try_fold(1usize, |size, extent| size.checked_mul((*extent).max(1).checked_next_power_of_two()?))
            .is_none_or(|count| count > 1_048_576)
    {
        return Err(unsupported(operation, "tile exceeds rank 4 or 1048576 physical elements"));
    }
    Ok(())
}

/// Checks the local sharding, element type, and static physical tile bounds of an intermediate [`ArrayType`].
fn validate_shape(operation: &'static str, r#type: &ArrayType) -> Result<Vec<usize>, Error> {
    element(operation, r#type.data_type())?;
    validate_local_sharding(r#type).map_err(|_| unsupported(operation, "requires local manual-only sharding"))?;
    let shape = r#type.static_shape().ok_or_else(|| unsupported(operation, "static array shapes are required"))?;
    validate_tile(operation, shape.dimensions())?;
    Ok(shape.dimensions().to_vec())
}

/// Validates that the [`Accuracy`] `accuracy` does not request an unqualified error tolerance.
fn validate_accuracy(operation: &'static str, accuracy: Accuracy) -> Result<(), Error> {
    match accuracy {
        Accuracy::Default | Accuracy::Highest => Ok(()),
        Accuracy::Tolerance(_) => Err(unsupported(operation, "cuTile has no qualified error tolerance")),
    }
}

/// Returns the qualified Tile IR element type for an array element type.
fn element(operation: &'static str, data_type: DataType) -> Result<ScalarType, Error> {
    match (element_type(data_type), data_type) {
        (Some(element), _) => Ok(element),
        (None, DataType::F4E2M1FN) => Err(unsupported(
            operation,
            "canonical FP4 uses byte-per-value storage whereas packed cuTile FP4 requires an explicit storage and \
             rounding contract",
        )),
        _ => Err(unsupported(operation, "element data type is outside the qualified cuTile subset")),
    }
}

/// Charges lowering work to the budget `remaining` before expanding a canonical instruction or literal.
fn charge(remaining: &mut usize, count: usize) -> Result<(), Error> {
    *remaining = remaining
        .checked_sub(count)
        .ok_or_else(|| Error::Invalid { message: "source construction exceeds the instruction budget".into() })?;
    Ok(())
}

/// Returns the admission failure of `operation` for `reason`.
fn unsupported(operation: &'static str, reason: &str) -> Error {
    Error::Unsupported { operation, reason: reason.to_owned() }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        AbsOperation, AddOperation, AndOperation, ArraySliceAxis, AssertOperation, Atan2Operation,
        BroadcastLikeOperation, BroadcastOperation, CeilOperation, ClampOperation, CompareOperation, Condition,
        ConditionOperation, ConstantOperation, Context, ConvertElementTypeOperation, CosOperation, Dimension,
        DimensionAddOperation, DimensionBounds, DimensionDivOperation, DimensionFromScalarOperation,
        DimensionMaxOperation, DimensionMinOperation, DimensionMulOperation, DimensionPowOperation,
        DimensionRemOperation, DimensionSizeOperation, DimensionSubOperation, DimensionToScalarOperation,
        DimensionType, DimensionVariable, DivOperation, Dot, DotAlgorithm, DotDimensionNumbers, ExpM1Operation,
        ExpOperation, FillLikeOperation, FloorOperation, IotaLikeOperation, IotaOperation, Ln1pOperation, LogOperation,
        LogicalMesh, LogisticOperation, MAX_DIMENSION_EXTENT, MaxOperation, MeshAxis, MeshAxisType, MinOperation,
        MulOperation, Neg, NegOperation, NestedTracingContext, NotOperation, OneLikeOperation, OneOperation,
        OrOperation, Placeholder, PowOperation, ProgramBuilder, ReferenceAtomicAddUpdateOperation, ReferenceRead,
        ReferenceReadOperation, ReferenceSwap, ReferenceType, ReferenceWrite, ReferenceWriteOperation, RemOperation,
        ReshapeOperation, RsqrtOperation, SaturatingSubOperation, ScaledDotOperation, SelectOperation, Shape, Sharding,
        ShardingDimension, SignOperation, SinOperation, SqrtOperation, SubOperation, TanOperation, TanhOperation,
        Tolerance, Tracer, TracingContext, TransposeOperation, WhileOperation, XorOperation, ZeroLikeOperation,
        ZeroOperation, f8e4m3fn,
    };
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelInitializationError,
        KernelParameter, KernelParameterAccess, MappingExpression, MaskedAtomicAddUpdateOperation, ParameterWindow,
        TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation,
        WindowMaskOperation,
    };

    use crate::kernels::cutile::tests::partial_matmul;

    use super::*;

    /// Value of a branch or of a loop body that is traced inside the body of a kernel.
    type NestedTracer = Tracer<NestedTracingContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>>;

    /// Reason for which admission rejects an in-bounds tile load whose window it cannot prove valid.
    const IN_BOUNDS_REASON: &str =
        "in-bounds tile loads require start bounds that prove the window lies inside the source view";

    /// Returns the default `sm_121` target used across lowering tests.
    fn default_target() -> Target {
        Target::new(12, 1).unwrap()
    }

    /// Creates a copy of one `f32` scalar to another that every block of a grid with the given axes performs. With
    /// `round_trip`, each block then reads the copy and writes it back to the source, so that a load follows a store.
    fn scalar_copy(axes: Vec<GridAxis>, round_trip: bool) -> KernelDefinition {
        let r#type = ArrayType::scalar(DataType::F32);
        let (source, target) = match round_trip {
            true => (KernelParameterAccess::ReadWrite, KernelParameterAccess::ReadWrite),
            false => (KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly),
        };
        let parameters =
            vec![(r#type.clone(), source, ParameterWindow::WholeArray), (r#type, target, ParameterWindow::WholeArray)];
        let operation = KernelCallOperation::from_windows(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[0].read()?)?;
            if round_trip {
                references[0].write(&references[1].read()?)?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Verifies and lowers `definition` on `sm_121` with the default options and schedule.
    fn lowered(definition: &KernelDefinition) -> TileIr {
        let kernel = definition.verify().unwrap();
        lower(&kernel, default_target(), &Options::default(), &KernelSchedule::default()).unwrap()
    }

    /// Returns a whole array parameter of `r#type` with the access `access`.
    fn whole(r#type: &ArrayType, access: KernelParameterAccess) -> (ArrayType, KernelParameterAccess, ParameterWindow) {
        (r#type.clone(), access, ParameterWindow::WholeArray)
    }

    /// Returns a lowering without global parameters whose entry function has no arguments and whose instruction budget
    /// is `remaining`.
    fn empty_lowering(remaining: usize) -> Lowering {
        Lowering {
            function: Function::new(vec![]).0,
            globals: Vec::new(),
            target: Target::new(12, 1).unwrap(),
            remaining,
            depth: 1,
        }
    }

    /// Builds a call over two parallel programs whose parameters have the given types, accesses, and boundary policies.
    /// Every window has three elements, so the second window of a five-element array has one padding element, and its
    /// physical tile has four elements.
    fn tiled_call(parameters: Vec<(ArrayType, KernelParameterAccess, BoundaryPolicy)>) -> KernelCallOperation {
        KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2usize)]).unwrap(),
            parameters
                .into_iter()
                .map(|(r#type, access, boundary)| {
                    let window = ParameterWindow::BlockIndices {
                        block_shape: vec![3],
                        boundary,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    };
                    (r#type, access, window)
                })
                .collect(),
            vec![],
        )
        .unwrap()
    }

    /// Returns the operation and reason of the admission failure of `definition` on `sm_121`.
    fn rejection(definition: &KernelDefinition) -> (&'static str, String) {
        let kernel = definition.verify().unwrap();
        match lower(&kernel, default_target(), &Options::default(), &KernelSchedule::default()) {
            Err(Error::Unsupported { operation, reason }) => (operation, reason),
            Err(error) => panic!("expected an admission failure, got {error:?}"),
            Ok(_) => panic!("expected an admission failure"),
        }
    }

    /// Loads two elements with padding value `-1` at `start` in the view selected by `transforms` from a four-element
    /// input, then stores them in a two-element output.
    fn tile_load_definition(
        boundary: BoundaryPolicy,
        start: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [4]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()));
        let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
        let operation = TileLoadOperation::new(vec![2], boundary).unwrap().with_transforms(transforms);
        let tile = builder.add_instruction(operation, vec![], vec![inputs[0], start, other], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Stores a uniform two-element tile at `start` in the view selected by `transforms` of a four-element destination.
    fn tile_store_definition(
        boundary: BoundaryPolicy,
        start: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(call.body_input_types()[0].clone());
        let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()));
        let tile = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![7i32, 7]).unwrap()));
        let operation = TileStoreOperation::new(vec![2], boundary).unwrap().with_transforms(transforms);
        builder.add_instruction(operation, vec![], vec![destination, start, tile], None).unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap()
    }

    /// Builds the assertion fixture that checks the constant `condition` with `operation`, which has no results, and
    /// then copies its one-element input to its output.
    fn assertion_definition(operation: KernelOperation, condition: bool) -> KernelDefinition {
        let r#type = ArrayType::new_static(DataType::F32, [1]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let condition = builder.add_constant(ArrayIrValue::Array(Array::scalar(condition).unwrap()));
        builder.add_instruction(operation, vec![], vec![condition], None).unwrap();
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], value], None)
            .unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Constructs an empty body over a static grid to expose the complete generated coordinate traversal.
    fn empty_grid_kernel(axes: Vec<GridAxis>) -> KernelDefinition {
        let call = KernelCallOperation::new(Grid::new(axes).unwrap(), vec![]).unwrap();
        KernelDefinition::trace(call, |_| Ok(())).unwrap()
    }

    /// Builds the kernel that reads one whole input per type in `types`, applies `operation`, and writes its result of
    /// type `output`, or returns `None` when the canonical kernel does not admit it.
    fn fragment_definition(
        operation: &ArrayOperation<Array>,
        types: &[ArrayType],
        output: &ArrayType,
    ) -> Option<KernelDefinition> {
        let mut parameters = Vec::new();
        for r#type in types {
            parameters.push(KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).ok()?);
        }
        parameters.push(KernelParameter::whole_array(output.clone(), KernelParameterAccess::WriteOnly).ok()?);
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).ok()?;
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let mut values = Vec::new();
        for input in &inputs[..types.len()] {
            values.push(builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![*input], None).ok()?[0]);
        }
        let operation = KernelOperation::Portable(ArrayIrOperation::Array(operation.clone()));
        let result = builder.add_instruction(operation, vec![], values, None).ok()?[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[types.len()], result], None)
            .ok()?;
        let body = builder.build(vec![], vec![Placeholder; types.len() + 1], vec![]).ok()?;
        KernelDefinition::new(call, body).ok()
    }

    /// Lowers [`fragment_definition`] for `operation` over `types` on `target`, validating target capabilities and
    /// bytecode encoding, and returns the canonicalized operation body without the parameter load/store envelope.
    fn array_body_on(operation: ArrayOperation<Array>, types: &[ArrayType], target: Target) -> Result<String, Error> {
        let output = operation.infer_output_types(types, &[]).unwrap().remove(0);
        let definition = fragment_definition(&operation, types, &output).unwrap();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&kernel, target, &Options::default(), &KernelSchedule::default())?;
        Ok(slice_body(lowered.text(), output.rank()))
    }

    /// Lowers [`fragment_definition`] for `operation` over `types` on `sm_121` and returns the canonicalized operation
    /// body or the lowering failure.
    fn array_body(operation: ArrayOperation<Array>, types: &[ArrayType]) -> Result<String, Error> {
        array_body_on(operation, types, default_target())
    }

    /// Lowers a single [`DimensionOperation`] over constants `7` and `3`, or zero inputs for `Constant`, on `sm_121`
    /// and returns the canonicalized operation body or the lowering failure.
    fn dimension_body(operation: DimensionOperation<DimensionValue>) -> Result<String, Error> {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.body_input_types()[0].clone());
        let arguments = if matches!(operation, DimensionOperation::Constant(_)) {
            vec![]
        } else {
            [7, 3]
                .map(|value| builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(value).unwrap())))
                .to_vec()
        };
        let dimension = builder.add_instruction(operation, vec![], arguments, None).unwrap()[0];
        let scalar = builder
            .add_instruction(
                ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                vec![],
                vec![dimension],
                None,
            )
            .unwrap()[0];
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, scalar], None).unwrap();
        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&kernel, default_target(), &Options::default(), &KernelSchedule::default())?;
        Ok(slice_body(lowered.text(), 0))
    }

    /// Strips the entry parameter assumptions, input loads, and trailing output store from `text`, renumbering the
    /// loaded input tiles (i.e., `%0`, `%1`, ...) and the remaining body SSA values sequentially in appearance order.
    fn slice_body(text: &str, output_rank: usize) -> String {
        let lines = text.lines().collect::<Vec<_>>();
        let entry_lines = &lines[2..lines.len() - 3];
        let last_join =
            entry_lines.iter().rposition(|line| line.starts_with("    %") && line.contains(" = join_tokens "));
        let start = match last_join {
            Some(index) if entry_lines[index - 1].contains(" = load_view_tko ") => index + 2,
            Some(index) => index + 1,
            None => entry_lines
                .iter()
                .position(|line| {
                    !line.contains(" = make_token ")
                        && !line.contains(" = assume ")
                        && !line.contains(" = make_tensor_view ")
                })
                .unwrap_or(entry_lines.len()),
        };
        let end = if output_rank == 0 {
            entry_lines.len() - 4
        } else {
            let store = entry_lines[entry_lines.len() - 1];
            let after_weak = store.split_once("store_ptr_tko weak ").unwrap().1;
            let after_pointers = after_weak.split_once(", ").unwrap().1;
            let result_value = after_pointers.split_once(", ").unwrap().0;
            let assign_prefix = format!("    {result_value} = ");
            let tuple_prefix = format!("    {result_value}, ");
            let defined_at = entry_lines
                .iter()
                .position(|line| line.starts_with(&assign_prefix) || line.starts_with(&tuple_prefix))
                .unwrap();
            if defined_at < start {
                start
            } else {
                let mut stop = defined_at;
                if entry_lines[stop].ends_with(" {") {
                    while entry_lines[stop] != "    }" {
                        stop += 1;
                    }
                }
                stop + 1
            }
        };
        let mut mapping = HashMap::new();
        for (index, line) in entry_lines[..start].iter().enumerate() {
            if let Some(prefix) = line.strip_prefix("    ") {
                if prefix.contains(" = load_ptr_tko ") {
                    let next_id = mapping.len();
                    mapping.insert(prefix.split_once(',').unwrap().0.to_owned(), next_id);
                } else if prefix.contains(" = load_view_tko ") {
                    let reshape_line = entry_lines[index + 2].strip_prefix("    ").unwrap();
                    let next_id = mapping.len();
                    mapping.insert(reshape_line.split_once(" = ").unwrap().0.to_owned(), next_id);
                }
            }
        }
        renumber_ssa(&entry_lines[start..end], mapping)
    }

    /// Dedents `lines` by 4 spaces and renumbers `%<digits>` SSA tokens sequentially using `mapping`.
    fn renumber_ssa(lines: &[&str], mut mapping: HashMap<String, usize>) -> String {
        let mut output = String::new();
        for &line in lines {
            let dedented = &line[4..];
            let bytes = dedented.as_bytes();
            let mut cursor = 0;
            while cursor < bytes.len() {
                if bytes[cursor] == b'%' {
                    let start = cursor;
                    cursor += 1;
                    while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                        cursor += 1;
                    }
                    let token = &dedented[start..cursor];
                    let next_id = mapping.len();
                    let id = *mapping.entry(token.to_owned()).or_insert(next_id);
                    output.push('%');
                    output.push_str(&id.to_string());
                } else {
                    let character = dedented[cursor..].chars().next().unwrap();
                    output.push(character);
                    cursor += character.len_utf8();
                }
            }
            output.push('\n');
        }
        output
    }

    #[test]
    fn test_tile_ir_bytecode() {
        let definition = scalar_copy(vec![], false);
        let bytecode = lowered(&definition).bytecode().to_vec();
        assert_eq!(&bytecode[..8], &[0x7f, b'T', b'i', b'l', b'e', b'I', b'R', 0x00]);
        assert_eq!(bytecode, lowered(&definition).bytecode());
        assert_ne!(bytecode, lowered(&scalar_copy(vec![], true)).bytecode());
    }

    #[test]
    fn test_tile_ir_grid() {
        assert_eq!(lowered(&scalar_copy(vec![], false)).grid(), [1, 1, 1]);
        let axes = vec![GridAxis::parallel(2usize), GridAxis::sequential(5usize), GridAxis::parallel(3usize)];
        let r#type = ArrayType::new_static(DataType::F32, [2, 3]);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1, 1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(2)],
        };
        let parameters = vec![
            (r#type.clone(), KernelParameterAccess::ReadOnly, window.clone()),
            (r#type, KernelParameterAccess::ReadWrite, window),
        ];
        let operation = KernelCallOperation::from_windows(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        let definition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        assert_eq!(lowered(&definition).grid(), [6, 1, 1]);
    }

    #[test]
    fn test_tile_ir_parameters() {
        let lowered = lowered(&scalar_copy(vec![], false));
        let parameters = vec![Parameter::from_type(&ArrayType::scalar(DataType::F32)).unwrap(); 2];
        assert_eq!(lowered.parameters(), parameters);
    }

    #[test]
    fn test_tile_ir_into_parameters() {
        let lowered = lowered(&scalar_copy(vec![], false));
        let parameters = vec![Parameter::from_type(&ArrayType::scalar(DataType::F32)).unwrap(); 2];
        assert_eq!(lowered.into_parameters(), parameters);
    }

    #[test]
    fn test_tile_ir_text() {
        let definition = scalar_copy(vec![], false);
        let lowered = lowered(&definition);
        assert_eq!(
            lowered.text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = make_tensor_view %0, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %9 = assume bounded<0, ?>, %4 : tile<i32>
                    %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                        tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %11 = constant <i32: 0> : tile<i32>
                    %12 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %13, %14 = load_view_tko weak %12[%11] token = %6 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %15 = join_tokens %6, %14 : token
                    %16 = reshape %13 : tile<1xf32> -> tile<f32>
                    %17 = constant <i32: 0> : tile<i32>
                    %18 = reshape %16 : tile<f32> -> tile<1xf32>
                    %19 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %20 = store_view_tko weak %18, %19[%17] token = %15 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower() {
        // Every extent is assumed to be non-negative. The extent 6 is also a multiple of 2 and the extent 8 is a
        // multiple of 8, while 3 has no even divisor.
        let matrix = ArrayType::new_static(DataType::I32, [6, 3]);
        let vector = ArrayType::new_static(DataType::F64, [8]);
        let parameters = vec![
            whole(&matrix, KernelParameterAccess::ReadOnly),
            whole(&vector, KernelParameterAccess::ReadOnly),
            whole(&matrix, KernelParameterAccess::WriteOnly),
            whole(&vector, KernelParameterAccess::WriteOnly),
        ];
        let operation = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            references[2].write(&references[0].read()?)?;
            references[3].write(&references[1].read()?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<f64>>, %6: tile<i32>, %7: tile<i32>, %8: tile<ptr<i32>>, \
                      %9: tile<i32>, %10: tile<i32>, %11: tile<i32>, %12: tile<i32>, %13: tile<ptr<f64>>, \
                      %14: tile<i32>, %15: tile<i32>) {
                    %16 = make_token : token
                    %17 = assume div_by<2>, %1 : tile<i32>
                    %18 = assume div_by<8>, %6 : tile<i32>
                    %19 = assume div_by<2>, %9 : tile<i32>
                    %20 = assume div_by<8>, %14 : tile<i32>
                    %21 = assume bounded<0, ?>, %17 : tile<i32>
                    %22 = assume div_by<2>, %21 : tile<i32>
                    %23 = assume bounded<0, ?>, %2 : tile<i32>
                    %24 = assume bounded<0, ?>, %18 : tile<i32>
                    %25 = assume div_by<8>, %24 : tile<i32>
                    %26 = assume bounded<0, ?>, %19 : tile<i32>
                    %27 = assume div_by<2>, %26 : tile<i32>
                    %28 = assume bounded<0, ?>, %10 : tile<i32>
                    %29 = assume bounded<0, ?>, %20 : tile<i32>
                    %30 = assume div_by<8>, %29 : tile<i32>
                    %31 = iota : tile<8xi64>
                    %32 = reshape %31 : tile<8xi64> -> tile<8x1xi64>
                    %33 = constant <i64: 0> : tile<i64>
                    %34 = reshape %33 : tile<i64> -> tile<1x1xi64>
                    %35 = broadcast %34 : tile<1x1xi64> -> tile<8x1xi64>
                    %36 = addi %35, %32 : tile<8x1xi64>
                    %37 = iota : tile<4xi64>
                    %38 = reshape %37 : tile<4xi64> -> tile<1x4xi64>
                    %39 = constant <i64: 0> : tile<i64>
                    %40 = reshape %39 : tile<i64> -> tile<1x1xi64>
                    %41 = broadcast %40 : tile<1x1xi64> -> tile<1x4xi64>
                    %42 = addi %41, %38 : tile<1x4xi64>
                    %43 = constant <i64: 6> : tile<i64>
                    %44 = reshape %43 : tile<i64> -> tile<1x1xi64>
                    %45 = broadcast %44 : tile<1x1xi64> -> tile<8x1xi64>
                    %46 = cmpi less_than %32, %45, signed : tile<8x1xi64> -> tile<8x1xi1>
                    %47 = constant <i64: 0> : tile<i64>
                    %48 = constant <i64: 6> : tile<i64>
                    %49 = addi %47, %48 : tile<i64>
                    %50 = reshape %49 : tile<i64> -> tile<1x1xi64>
                    %51 = broadcast %50 : tile<1x1xi64> -> tile<8x1xi64>
                    %52 = cmpi less_than %36, %51, signed : tile<8x1xi64> -> tile<8x1xi1>
                    %53 = andi %46, %52 : tile<8x1xi1>
                    %54 = constant <i64: 3> : tile<i64>
                    %55 = reshape %54 : tile<i64> -> tile<1x1xi64>
                    %56 = broadcast %55 : tile<1x1xi64> -> tile<1x4xi64>
                    %57 = cmpi less_than %38, %56, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %58 = constant <i64: 0> : tile<i64>
                    %59 = constant <i64: 3> : tile<i64>
                    %60 = addi %58, %59 : tile<i64>
                    %61 = reshape %60 : tile<i64> -> tile<1x1xi64>
                    %62 = broadcast %61 : tile<1x1xi64> -> tile<1x4xi64>
                    %63 = cmpi less_than %42, %62, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %64 = andi %57, %63 : tile<1x4xi1>
                    %65 = broadcast %53 : tile<8x1xi1> -> tile<8x4xi1>
                    %66 = broadcast %64 : tile<1x4xi1> -> tile<8x4xi1>
                    %67 = andi %65, %66 : tile<8x4xi1>
                    %68 = broadcast %36 : tile<8x1xi64> -> tile<8x4xi64>
                    %69 = exti %22 signed : tile<i32> -> tile<i64>
                    %70 = reshape %69 : tile<i64> -> tile<1x1xi64>
                    %71 = broadcast %70 : tile<1x1xi64> -> tile<8x4xi64>
                    %72 = cmpi less_than %68, %71, unsigned : tile<8x4xi64> -> tile<8x4xi1>
                    %73 = constant <i64: 3> : tile<i64>
                    %74 = reshape %73 : tile<i64> -> tile<1x1xi64>
                    %75 = broadcast %74 : tile<1x1xi64> -> tile<8x4xi64>
                    %76 = muli %68, %75 : tile<8x4xi64>
                    %77 = broadcast %42 : tile<1x4xi64> -> tile<8x4xi64>
                    %78 = exti %23 signed : tile<i32> -> tile<i64>
                    %79 = reshape %78 : tile<i64> -> tile<1x1xi64>
                    %80 = broadcast %79 : tile<1x1xi64> -> tile<8x4xi64>
                    %81 = cmpi less_than %77, %80, unsigned : tile<8x4xi64> -> tile<8x4xi1>
                    %82 = andi %72, %81 : tile<8x4xi1>
                    %83 = addi %76, %77 : tile<8x4xi64>
                    %84 = reshape %0 : tile<ptr<i32>> -> tile<1x1xptr<i32>>
                    %85 = broadcast %84 : tile<1x1xptr<i32>> -> tile<8x4xptr<i32>>
                    %86 = offset %85, %83 : tile<8x4xptr<i32>>, tile<8x4xi64> -> tile<8x4xptr<i32>>
                    %87 = andi %82, %67 : tile<8x4xi1>
                    %88 = constant <i32: 0> : tile<i32>
                    %89 = reshape %88 : tile<i32> -> tile<1x1xi32>
                    %90 = broadcast %89 : tile<1x1xi32> -> tile<8x4xi32>
                    %91, %92 = load_ptr_tko weak %86, %87, %90 token=%16 : \
                        tile<8x4xptr<i32>>, tile<8x4xi1>, tile<8x4xi32> -> tile<8x4xi32>, token
                    %93 = join_tokens %16, %92 : token
                    %94 = iota : tile<8xi64>
                    %95 = reshape %94 : tile<8xi64> -> tile<8x1xi64>
                    %96 = constant <i64: 0> : tile<i64>
                    %97 = reshape %96 : tile<i64> -> tile<1x1xi64>
                    %98 = broadcast %97 : tile<1x1xi64> -> tile<8x1xi64>
                    %99 = addi %98, %95 : tile<8x1xi64>
                    %100 = iota : tile<4xi64>
                    %101 = reshape %100 : tile<4xi64> -> tile<1x4xi64>
                    %102 = constant <i64: 0> : tile<i64>
                    %103 = reshape %102 : tile<i64> -> tile<1x1xi64>
                    %104 = broadcast %103 : tile<1x1xi64> -> tile<1x4xi64>
                    %105 = addi %104, %101 : tile<1x4xi64>
                    %106 = constant <i64: 6> : tile<i64>
                    %107 = reshape %106 : tile<i64> -> tile<1x1xi64>
                    %108 = broadcast %107 : tile<1x1xi64> -> tile<8x1xi64>
                    %109 = cmpi less_than %95, %108, signed : tile<8x1xi64> -> tile<8x1xi1>
                    %110 = constant <i64: 0> : tile<i64>
                    %111 = constant <i64: 6> : tile<i64>
                    %112 = addi %110, %111 : tile<i64>
                    %113 = reshape %112 : tile<i64> -> tile<1x1xi64>
                    %114 = broadcast %113 : tile<1x1xi64> -> tile<8x1xi64>
                    %115 = cmpi less_than %99, %114, signed : tile<8x1xi64> -> tile<8x1xi1>
                    %116 = andi %109, %115 : tile<8x1xi1>
                    %117 = constant <i64: 3> : tile<i64>
                    %118 = reshape %117 : tile<i64> -> tile<1x1xi64>
                    %119 = broadcast %118 : tile<1x1xi64> -> tile<1x4xi64>
                    %120 = cmpi less_than %101, %119, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %121 = constant <i64: 0> : tile<i64>
                    %122 = constant <i64: 3> : tile<i64>
                    %123 = addi %121, %122 : tile<i64>
                    %124 = reshape %123 : tile<i64> -> tile<1x1xi64>
                    %125 = broadcast %124 : tile<1x1xi64> -> tile<1x4xi64>
                    %126 = cmpi less_than %105, %125, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %127 = andi %120, %126 : tile<1x4xi1>
                    %128 = broadcast %116 : tile<8x1xi1> -> tile<8x4xi1>
                    %129 = broadcast %127 : tile<1x4xi1> -> tile<8x4xi1>
                    %130 = andi %128, %129 : tile<8x4xi1>
                    %131 = broadcast %99 : tile<8x1xi64> -> tile<8x4xi64>
                    %132 = exti %27 signed : tile<i32> -> tile<i64>
                    %133 = reshape %132 : tile<i64> -> tile<1x1xi64>
                    %134 = broadcast %133 : tile<1x1xi64> -> tile<8x4xi64>
                    %135 = cmpi less_than %131, %134, unsigned : tile<8x4xi64> -> tile<8x4xi1>
                    %136 = constant <i64: 3> : tile<i64>
                    %137 = reshape %136 : tile<i64> -> tile<1x1xi64>
                    %138 = broadcast %137 : tile<1x1xi64> -> tile<8x4xi64>
                    %139 = muli %131, %138 : tile<8x4xi64>
                    %140 = broadcast %105 : tile<1x4xi64> -> tile<8x4xi64>
                    %141 = exti %28 signed : tile<i32> -> tile<i64>
                    %142 = reshape %141 : tile<i64> -> tile<1x1xi64>
                    %143 = broadcast %142 : tile<1x1xi64> -> tile<8x4xi64>
                    %144 = cmpi less_than %140, %143, unsigned : tile<8x4xi64> -> tile<8x4xi1>
                    %145 = andi %135, %144 : tile<8x4xi1>
                    %146 = addi %139, %140 : tile<8x4xi64>
                    %147 = reshape %8 : tile<ptr<i32>> -> tile<1x1xptr<i32>>
                    %148 = broadcast %147 : tile<1x1xptr<i32>> -> tile<8x4xptr<i32>>
                    %149 = offset %148, %146 : tile<8x4xptr<i32>>, tile<8x4xi64> -> tile<8x4xptr<i32>>
                    %150 = andi %145, %130 : tile<8x4xi1>
                    %151 = store_ptr_tko weak %149, %91, %150 token=%93 : \
                        tile<8x4xptr<i32>>, tile<8x4xi32>, tile<8x4xi1> -> token
                    %152 = iota : tile<8xi64>
                    %153 = constant <i64: 0> : tile<i64>
                    %154 = reshape %153 : tile<i64> -> tile<1xi64>
                    %155 = broadcast %154 : tile<1xi64> -> tile<8xi64>
                    %156 = addi %155, %152 : tile<8xi64>
                    %157 = constant <i64: 8> : tile<i64>
                    %158 = reshape %157 : tile<i64> -> tile<1xi64>
                    %159 = broadcast %158 : tile<1xi64> -> tile<8xi64>
                    %160 = cmpi less_than %152, %159, signed : tile<8xi64> -> tile<8xi1>
                    %161 = constant <i64: 0> : tile<i64>
                    %162 = constant <i64: 8> : tile<i64>
                    %163 = addi %161, %162 : tile<i64>
                    %164 = reshape %163 : tile<i64> -> tile<1xi64>
                    %165 = broadcast %164 : tile<1xi64> -> tile<8xi64>
                    %166 = cmpi less_than %156, %165, signed : tile<8xi64> -> tile<8xi1>
                    %167 = andi %160, %166 : tile<8xi1>
                    %168 = exti %25 signed : tile<i32> -> tile<i64>
                    %169 = reshape %168 : tile<i64> -> tile<1xi64>
                    %170 = broadcast %169 : tile<1xi64> -> tile<8xi64>
                    %171 = cmpi less_than %156, %170, unsigned : tile<8xi64> -> tile<8xi1>
                    %172 = reshape %5 : tile<ptr<f64>> -> tile<1xptr<f64>>
                    %173 = broadcast %172 : tile<1xptr<f64>> -> tile<8xptr<f64>>
                    %174 = offset %173, %156 : tile<8xptr<f64>>, tile<8xi64> -> tile<8xptr<f64>>
                    %175 = andi %171, %167 : tile<8xi1>
                    %176 = constant <f64: 0.0> : tile<f64>
                    %177 = reshape %176 : tile<f64> -> tile<1xf64>
                    %178 = broadcast %177 : tile<1xf64> -> tile<8xf64>
                    %179, %180 = load_ptr_tko weak %174, %175, %178 token=%151 : \
                        tile<8xptr<f64>>, tile<8xi1>, tile<8xf64> -> tile<8xf64>, token
                    %181 = join_tokens %151, %180 : token
                    %182 = iota : tile<8xi64>
                    %183 = constant <i64: 0> : tile<i64>
                    %184 = reshape %183 : tile<i64> -> tile<1xi64>
                    %185 = broadcast %184 : tile<1xi64> -> tile<8xi64>
                    %186 = addi %185, %182 : tile<8xi64>
                    %187 = constant <i64: 8> : tile<i64>
                    %188 = reshape %187 : tile<i64> -> tile<1xi64>
                    %189 = broadcast %188 : tile<1xi64> -> tile<8xi64>
                    %190 = cmpi less_than %182, %189, signed : tile<8xi64> -> tile<8xi1>
                    %191 = constant <i64: 0> : tile<i64>
                    %192 = constant <i64: 8> : tile<i64>
                    %193 = addi %191, %192 : tile<i64>
                    %194 = reshape %193 : tile<i64> -> tile<1xi64>
                    %195 = broadcast %194 : tile<1xi64> -> tile<8xi64>
                    %196 = cmpi less_than %186, %195, signed : tile<8xi64> -> tile<8xi1>
                    %197 = andi %190, %196 : tile<8xi1>
                    %198 = exti %30 signed : tile<i32> -> tile<i64>
                    %199 = reshape %198 : tile<i64> -> tile<1xi64>
                    %200 = broadcast %199 : tile<1xi64> -> tile<8xi64>
                    %201 = cmpi less_than %186, %200, unsigned : tile<8xi64> -> tile<8xi1>
                    %202 = reshape %13 : tile<ptr<f64>> -> tile<1xptr<f64>>
                    %203 = broadcast %202 : tile<1xptr<f64>> -> tile<8xptr<f64>>
                    %204 = offset %203, %186 : tile<8xptr<f64>>, tile<8xi64> -> tile<8xptr<f64>>
                    %205 = andi %201, %197 : tile<8xi1>
                    %206 = store_ptr_tko weak %204, %179, %205 token=%181 : \
                        tile<8xptr<f64>>, tile<8xf64>, tile<8xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_memory_ordering() {
        // The second load waits for the first store, and the second store waits for the join of both.
        assert_eq!(
            lowered(&scalar_copy(vec![], true)).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = make_tensor_view %0, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %9 = assume bounded<0, ?>, %4 : tile<i32>
                    %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                        tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %11 = constant <i32: 0> : tile<i32>
                    %12 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %13, %14 = load_view_tko weak %12[%11] token = %6 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %15 = join_tokens %6, %14 : token
                    %16 = reshape %13 : tile<1xf32> -> tile<f32>
                    %17 = constant <i32: 0> : tile<i32>
                    %18 = reshape %16 : tile<f32> -> tile<1xf32>
                    %19 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %20 = store_view_tko weak %18, %19[%17] token = %15 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    %21 = constant <i32: 0> : tile<i32>
                    %22 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %23, %24 = load_view_tko weak %22[%21] token = %20 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %25 = join_tokens %20, %24 : token
                    %26 = reshape %23 : tile<1xf32> -> tile<f32>
                    %27 = constant <i32: 0> : tile<i32>
                    %28 = reshape %26 : tile<f32> -> tile<1xf32>
                    %29 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %30 = store_view_tko weak %28, %29[%27] token = %25 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_parallel_grid() {
        // The parallel coordinates come from the block index, last axis first, and a sequential axis with one
        // iteration has the coordinate zero. Each block copies one element of a row that the first and the last
        // axis select.
        let axes = vec![GridAxis::parallel(2usize), GridAxis::sequential(1usize), GridAxis::parallel(3usize)];
        let r#type = ArrayType::new_static(DataType::F32, [2, 3]);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1, 1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(2)],
        };
        let parameters = vec![
            (r#type.clone(), KernelParameterAccess::ReadOnly, window.clone()),
            (r#type, KernelParameterAccess::WriteOnly, window),
        ];
        let operation = KernelCallOperation::from_windows(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let input = Array::matrix(2, 3, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 6), Ok(vec![input]));
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>, %8: tile<i32>, %9: tile<i32>) {
                    %10 = make_token : token
                    %11 = assume div_by<2>, %1 : tile<i32>
                    %12 = assume div_by<2>, %6 : tile<i32>
                    %13 = assume bounded<0, ?>, %11 : tile<i32>
                    %14 = assume div_by<2>, %13 : tile<i32>
                    %15 = assume bounded<0, ?>, %2 : tile<i32>
                    %16 = assume bounded<0, ?>, %12 : tile<i32>
                    %17 = assume div_by<2>, %16 : tile<i32>
                    %18 = assume bounded<0, ?>, %7 : tile<i32>
                    %19, %20, %21 = get_tile_block_id : tile<i32>
                    %22 = exti %19 signed : tile<i32> -> tile<i64>
                    %23 = constant <i64: 3> : tile<i64>
                    %24 = remi %22, %23 signed : tile<i64>
                    %25 = constant <i64: 0> : tile<i64>
                    %26 = cmpi less_than %24, %25, signed : tile<i64> -> tile<i1>
                    %27 = constant <i1: 0> : tile<i1>
                    %28 = xori %26, %27 : tile<i1>
                    %29 = cmpi not_equal %24, %25, signed : tile<i64> -> tile<i1>
                    %30 = andi %28, %29 : tile<i1>
                    %31 = addi %24, %23 : tile<i64>
                    %32 = select %30, %31, %24 : tile<i1>, tile<i64>
                    %33, %34, %35 = get_tile_block_id : tile<i32>
                    %36 = exti %33 signed : tile<i32> -> tile<i64>
                    %37 = constant <i64: 3> : tile<i64>
                    %38 = divi %36, %37 signed rounding negative_inf : tile<i64>
                    %39 = constant <i64: 2> : tile<i64>
                    %40 = remi %38, %39 signed : tile<i64>
                    %41 = constant <i64: 0> : tile<i64>
                    %42 = cmpi less_than %40, %41, signed : tile<i64> -> tile<i1>
                    %43 = constant <i1: 0> : tile<i1>
                    %44 = xori %42, %43 : tile<i1>
                    %45 = cmpi not_equal %40, %41, signed : tile<i64> -> tile<i1>
                    %46 = andi %44, %45 : tile<i1>
                    %47 = addi %40, %39 : tile<i64>
                    %48 = select %46, %47, %40 : tile<i1>, tile<i64>
                    %49 = constant <i64: 1> : tile<i64>
                    %50 = muli %48, %49 : tile<i64>
                    %51 = constant <i64: 1> : tile<i64>
                    %52 = muli %32, %51 : tile<i64>
                    %53 = constant <i64: 1> : tile<i64>
                    %54 = muli %48, %53 : tile<i64>
                    %55 = constant <i64: 1> : tile<i64>
                    %56 = muli %32, %55 : tile<i64>
                    %57 = iota : tile<1xi64>
                    %58 = reshape %57 : tile<1xi64> -> tile<1x1xi64>
                    %59 = reshape %50 : tile<i64> -> tile<1x1xi64>
                    %60 = addi %59, %58 : tile<1x1xi64>
                    %61 = iota : tile<1xi64>
                    %62 = reshape %61 : tile<1xi64> -> tile<1x1xi64>
                    %63 = reshape %52 : tile<i64> -> tile<1x1xi64>
                    %64 = addi %63, %62 : tile<1x1xi64>
                    %65 = constant <i64: 1> : tile<i64>
                    %66 = reshape %65 : tile<i64> -> tile<1x1xi64>
                    %67 = cmpi less_than %58, %66, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %68 = constant <i64: 1> : tile<i64>
                    %69 = addi %50, %68 : tile<i64>
                    %70 = reshape %69 : tile<i64> -> tile<1x1xi64>
                    %71 = cmpi less_than %60, %70, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %72 = andi %67, %71 : tile<1x1xi1>
                    %73 = constant <i64: 1> : tile<i64>
                    %74 = reshape %73 : tile<i64> -> tile<1x1xi64>
                    %75 = cmpi less_than %62, %74, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %76 = constant <i64: 1> : tile<i64>
                    %77 = addi %52, %76 : tile<i64>
                    %78 = reshape %77 : tile<i64> -> tile<1x1xi64>
                    %79 = cmpi less_than %64, %78, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %80 = andi %75, %79 : tile<1x1xi1>
                    %81 = andi %72, %80 : tile<1x1xi1>
                    %82 = exti %14 signed : tile<i32> -> tile<i64>
                    %83 = reshape %82 : tile<i64> -> tile<1x1xi64>
                    %84 = cmpi less_than %60, %83, unsigned : tile<1x1xi64> -> tile<1x1xi1>
                    %85 = constant <i64: 3> : tile<i64>
                    %86 = reshape %85 : tile<i64> -> tile<1x1xi64>
                    %87 = muli %60, %86 : tile<1x1xi64>
                    %88 = exti %15 signed : tile<i32> -> tile<i64>
                    %89 = reshape %88 : tile<i64> -> tile<1x1xi64>
                    %90 = cmpi less_than %64, %89, unsigned : tile<1x1xi64> -> tile<1x1xi1>
                    %91 = andi %84, %90 : tile<1x1xi1>
                    %92 = addi %87, %64 : tile<1x1xi64>
                    %93 = reshape %0 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %94 = offset %93, %92 : tile<1x1xptr<f32>>, tile<1x1xi64> -> tile<1x1xptr<f32>>
                    %95 = andi %91, %81 : tile<1x1xi1>
                    %96 = constant <f32: 0.0> : tile<f32>
                    %97 = reshape %96 : tile<f32> -> tile<1x1xf32>
                    %98, %99 = load_ptr_tko weak %94, %95, %97 token=%10 : \
                        tile<1x1xptr<f32>>, tile<1x1xi1>, tile<1x1xf32> -> tile<1x1xf32>, token
                    %100 = join_tokens %10, %99 : token
                    %101 = iota : tile<1xi64>
                    %102 = reshape %101 : tile<1xi64> -> tile<1x1xi64>
                    %103 = reshape %54 : tile<i64> -> tile<1x1xi64>
                    %104 = addi %103, %102 : tile<1x1xi64>
                    %105 = iota : tile<1xi64>
                    %106 = reshape %105 : tile<1xi64> -> tile<1x1xi64>
                    %107 = reshape %56 : tile<i64> -> tile<1x1xi64>
                    %108 = addi %107, %106 : tile<1x1xi64>
                    %109 = constant <i64: 1> : tile<i64>
                    %110 = reshape %109 : tile<i64> -> tile<1x1xi64>
                    %111 = cmpi less_than %102, %110, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %112 = constant <i64: 1> : tile<i64>
                    %113 = addi %54, %112 : tile<i64>
                    %114 = reshape %113 : tile<i64> -> tile<1x1xi64>
                    %115 = cmpi less_than %104, %114, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %116 = andi %111, %115 : tile<1x1xi1>
                    %117 = constant <i64: 1> : tile<i64>
                    %118 = reshape %117 : tile<i64> -> tile<1x1xi64>
                    %119 = cmpi less_than %106, %118, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %120 = constant <i64: 1> : tile<i64>
                    %121 = addi %56, %120 : tile<i64>
                    %122 = reshape %121 : tile<i64> -> tile<1x1xi64>
                    %123 = cmpi less_than %108, %122, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %124 = andi %119, %123 : tile<1x1xi1>
                    %125 = andi %116, %124 : tile<1x1xi1>
                    %126 = exti %17 signed : tile<i32> -> tile<i64>
                    %127 = reshape %126 : tile<i64> -> tile<1x1xi64>
                    %128 = cmpi less_than %104, %127, unsigned : tile<1x1xi64> -> tile<1x1xi1>
                    %129 = constant <i64: 3> : tile<i64>
                    %130 = reshape %129 : tile<i64> -> tile<1x1xi64>
                    %131 = muli %104, %130 : tile<1x1xi64>
                    %132 = exti %18 signed : tile<i32> -> tile<i64>
                    %133 = reshape %132 : tile<i64> -> tile<1x1xi64>
                    %134 = cmpi less_than %108, %133, unsigned : tile<1x1xi64> -> tile<1x1xi1>
                    %135 = andi %128, %134 : tile<1x1xi1>
                    %136 = addi %131, %108 : tile<1x1xi64>
                    %137 = reshape %5 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %138 = offset %137, %136 : tile<1x1xptr<f32>>, tile<1x1xi64> -> tile<1x1xptr<f32>>
                    %139 = andi %135, %125 : tile<1x1xi1>
                    %140 = store_ptr_tko weak %138, %98, %139 token=%100 : \
                        tile<1x1xptr<f32>>, tile<1x1xf32>, tile<1x1xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_options_and_target_capabilities() {
        let empty_definition = empty_grid_kernel(vec![]);
        let empty = empty_definition.verify().unwrap();
        let options = Options::default().with_worker_warps(Some(8)).unwrap().with_occupancy(Some(2)).unwrap();
        let hinted = lower(&empty, default_target(), &options, &KernelSchedule::default()).unwrap();
        assert_eq!(
            hinted.text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel() optimization_hints = #cuda_tile.optimization_hints<\
                      default = {num_worker_warps_per_cta = 8, occupancy = 2}> {
                    return
                  }
                }
            "},
        );

        // FP8 element types require `sm_90+`, so `validate_module` inside `lower` admits `sm_90` and rejects `sm_80`.
        let fp8 = ArrayType::scalar(DataType::F8E4M3FN);
        let fp8_to_f32 = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F32, false));
        assert_eq!(
            array_body_on(fp8_to_f32.clone(), std::slice::from_ref(&fp8), Target::new(9, 0).unwrap()).unwrap(),
            "%1 = ftof %0 : tile<f8e4m3fn> -> tile<f32>\n",
        );
        assert!(matches!(
            array_body_on(fp8_to_f32, &[fp8], Target::new(8, 0).unwrap()),
            Err(Error::Unsupported { operation: "kernel_call", reason }) if reason.contains("sm_90"),
        ));
    }

    #[test]
    fn test_lower_empty_grid() {
        // A grid without blocks still launches one block, which a negative block index never selects, and an empty
        // sequential axis emits no `for 0..0` loop inside that guard.
        let expected = indoc! {"
            cuda_tile.module @ryft {
              entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                  %4: tile<i32>, %5: tile<i32>) {
                %6 = make_token : token
                %7 = assume bounded<0, ?>, %1 : tile<i32>
                %8 = make_tensor_view %0, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                %9 = assume bounded<0, ?>, %4 : tile<i32>
                %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                    tile<i32> -> tensor_view<?xf32, strides=[1]>
                %11, %12, %13 = get_tile_block_id : tile<i32>
                %14 = constant <i32: 0> : tile<i32>
                %15 = cmpi less_than %11, %14, signed : tile<i32> -> tile<i1>
                if %15 {
                  %16 = constant <i32: 0> : tile<i32>
                  %17 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                  %18, %19 = load_view_tko weak %17[%16] token = %6 : \
                      partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                  %20 = join_tokens %6, %19 : token
                  %21 = reshape %18 : tile<1xf32> -> tile<f32>
                  %22 = constant <i32: 0> : tile<i32>
                  %23 = reshape %21 : tile<f32> -> tile<1xf32>
                  %24 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                  %25 = store_view_tko weak %23, %24[%22] token = %20 : \
                      tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                  %26 = constant <i32: 0> : tile<i32>
                  %27 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                  %28, %29 = load_view_tko weak %27[%26] token = %25 : \
                      partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                  %30 = join_tokens %25, %29 : token
                  %31 = reshape %28 : tile<1xf32> -> tile<f32>
                  %32 = constant <i32: 0> : tile<i32>
                  %33 = reshape %31 : tile<f32> -> tile<1xf32>
                  %34 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                  %35 = store_view_tko weak %33, %34[%32] token = %30 : \
                      tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                }
                return
              }
            }
        "};
        assert_eq!(lowered(&scalar_copy(vec![GridAxis::parallel(0usize)], true)).text(), expected);
        assert_eq!(lowered(&scalar_copy(vec![GridAxis::sequential(0usize)], true)).text(), expected);
    }

    #[test]
    fn test_lower_sequential_grid() {
        // Every block multiplies 2×2 tiles of two 2×4 and 4×2 matrices over the sequential axis. The first
        // iteration clears the output tile in a branch that stores, and every iteration adds one tile product to
        // it. The loop carries both memory tokens, and so does the condition, although only one branch stores.
        let window = |axes: [usize; 2]| ParameterWindow::BlockIndices {
            block_shape: vec![2, 2],
            boundary: BoundaryPolicy::InBounds,
            indices: axes.map(MappingExpression::GridCoordinate).to_vec(),
        };
        let axes = vec![GridAxis::parallel(1usize), GridAxis::parallel(1usize), GridAxis::sequential(2usize)];
        let parameters = vec![
            (ArrayType::new_static(DataType::F32, [2, 4]), KernelParameterAccess::ReadOnly, window([0, 2])),
            (ArrayType::new_static(DataType::F32, [4, 2]), KernelParameterAccess::ReadOnly, window([2, 1])),
            (ArrayType::new_static(DataType::F32, [2, 2]), KernelParameterAccess::WriteOnly, window([0, 1])),
        ];
        let operation = KernelCallOperation::from_windows(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();
            let first = context.compare_dimension(&coordinates[2], ComparisonDirection::Equal, 0)?;
            first.condition(
                |values: Vec<NestedTracer>| {
                    values[0].write(&values[0].context().zeros::<f32>([2, 2])?)?;
                    Ok(Vec::<NestedTracer>::new())
                },
                |_values: Vec<NestedTracer>| Ok(Vec::<NestedTracer>::new()),
                vec![references[2].clone()],
            )?;
            let product = references[0].read()?.dot(&references[1].read()?, &DotDimensionNumbers::matmul())?;
            context.accumulate(&references[2], &product, BoundaryPolicy::InBounds)
        })
        .unwrap();
        let left = Array::matrix(2, 4, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let right = Array::matrix(4, 2, vec![1f32, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]).unwrap();
        let product = Array::matrix(2, 2, vec![7f32, 10.0, 19.0, 22.0]).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 2), Ok(vec![product]));
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>, %8: tile<i32>, %9: tile<i32>, \
                      %10: tile<ptr<f32>>, %11: tile<i32>, %12: tile<i32>, %13: tile<i32>, %14: tile<i32>) {
                    %15 = make_token : token
                    %16 = assume div_by<2>, %1 : tile<i32>
                    %17 = assume div_by<4>, %2 : tile<i32>
                    %18 = assume div_by<4>, %6 : tile<i32>
                    %19 = assume div_by<2>, %7 : tile<i32>
                    %20 = assume div_by<2>, %11 : tile<i32>
                    %21 = assume div_by<2>, %12 : tile<i32>
                    %22 = assume bounded<0, ?>, %16 : tile<i32>
                    %23 = assume div_by<2>, %22 : tile<i32>
                    %24 = assume bounded<0, ?>, %17 : tile<i32>
                    %25 = assume div_by<4>, %24 : tile<i32>
                    %26 = assume bounded<0, ?>, %18 : tile<i32>
                    %27 = assume div_by<4>, %26 : tile<i32>
                    %28 = assume bounded<0, ?>, %19 : tile<i32>
                    %29 = assume div_by<2>, %28 : tile<i32>
                    %30 = assume bounded<0, ?>, %20 : tile<i32>
                    %31 = assume div_by<2>, %30 : tile<i32>
                    %32 = assume bounded<0, ?>, %21 : tile<i32>
                    %33 = assume div_by<2>, %32 : tile<i32>
                    %34, %35, %36 = get_tile_block_id : tile<i32>
                    %37 = exti %34 signed : tile<i32> -> tile<i64>
                    %38 = constant <i64: 1> : tile<i64>
                    %39 = remi %37, %38 signed : tile<i64>
                    %40 = constant <i64: 0> : tile<i64>
                    %41 = cmpi less_than %39, %40, signed : tile<i64> -> tile<i1>
                    %42 = constant <i1: 0> : tile<i1>
                    %43 = xori %41, %42 : tile<i1>
                    %44 = cmpi not_equal %39, %40, signed : tile<i64> -> tile<i1>
                    %45 = andi %43, %44 : tile<i1>
                    %46 = addi %39, %38 : tile<i64>
                    %47 = select %45, %46, %39 : tile<i1>, tile<i64>
                    %48, %49, %50 = get_tile_block_id : tile<i32>
                    %51 = exti %48 signed : tile<i32> -> tile<i64>
                    %52 = constant <i64: 1> : tile<i64>
                    %53 = divi %51, %52 signed rounding negative_inf : tile<i64>
                    %54 = constant <i64: 1> : tile<i64>
                    %55 = remi %53, %54 signed : tile<i64>
                    %56 = constant <i64: 0> : tile<i64>
                    %57 = cmpi less_than %55, %56, signed : tile<i64> -> tile<i1>
                    %58 = constant <i1: 0> : tile<i1>
                    %59 = xori %57, %58 : tile<i1>
                    %60 = cmpi not_equal %55, %56, signed : tile<i64> -> tile<i1>
                    %61 = andi %59, %60 : tile<i1>
                    %62 = addi %55, %54 : tile<i64>
                    %63 = select %61, %62, %55 : tile<i1>, tile<i64>
                    %64 = constant <i32: 2> : tile<i32>
                    %65 = constant <i32: 0> : tile<i32>
                    %66 = constant <i32: 1> : tile<i32>
                    %67 = constant <i64: 2> : tile<i64>
                    %68 = muli %63, %67 : tile<i64>
                    %69 = constant <i64: 2> : tile<i64>
                    %70 = constant <i64: 2> : tile<i64>
                    %71 = constant <i64: 2> : tile<i64>
                    %72 = muli %47, %71 : tile<i64>
                    %73 = constant <i64: 2> : tile<i64>
                    %74 = muli %63, %73 : tile<i64>
                    %75 = constant <i64: 2> : tile<i64>
                    %76 = muli %47, %75 : tile<i64>
                    %77 = constant <i64: 0> : tile<i64>
                    %78 = iota : tile<2xi64>
                    %79 = reshape %78 : tile<2xi64> -> tile<2x1xi64>
                    %80 = reshape %68 : tile<i64> -> tile<1x1xi64>
                    %81 = broadcast %80 : tile<1x1xi64> -> tile<2x1xi64>
                    %82 = addi %81, %79 : tile<2x1xi64>
                    %83 = iota : tile<2xi64>
                    %84 = reshape %83 : tile<2xi64> -> tile<1x2xi64>
                    %85 = constant <i64: 2> : tile<i64>
                    %86 = reshape %85 : tile<i64> -> tile<1x1xi64>
                    %87 = broadcast %86 : tile<1x1xi64> -> tile<2x1xi64>
                    %88 = cmpi less_than %79, %87, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %89 = constant <i64: 2> : tile<i64>
                    %90 = addi %68, %89 : tile<i64>
                    %91 = reshape %90 : tile<i64> -> tile<1x1xi64>
                    %92 = broadcast %91 : tile<1x1xi64> -> tile<2x1xi64>
                    %93 = cmpi less_than %82, %92, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %94 = andi %88, %93 : tile<2x1xi1>
                    %95 = constant <i64: 2> : tile<i64>
                    %96 = reshape %95 : tile<i64> -> tile<1x1xi64>
                    %97 = broadcast %96 : tile<1x1xi64> -> tile<1x2xi64>
                    %98 = cmpi less_than %84, %97, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %99 = constant <i64: 2> : tile<i64>
                    %100 = broadcast %94 : tile<2x1xi1> -> tile<2x2xi1>
                    %101 = broadcast %82 : tile<2x1xi64> -> tile<2x2xi64>
                    %102 = exti %23 signed : tile<i32> -> tile<i64>
                    %103 = reshape %102 : tile<i64> -> tile<1x1xi64>
                    %104 = broadcast %103 : tile<1x1xi64> -> tile<2x2xi64>
                    %105 = cmpi less_than %101, %104, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %106 = constant <i64: 4> : tile<i64>
                    %107 = reshape %106 : tile<i64> -> tile<1x1xi64>
                    %108 = broadcast %107 : tile<1x1xi64> -> tile<2x2xi64>
                    %109 = muli %101, %108 : tile<2x2xi64>
                    %110 = exti %25 signed : tile<i32> -> tile<i64>
                    %111 = reshape %110 : tile<i64> -> tile<1x1xi64>
                    %112 = broadcast %111 : tile<1x1xi64> -> tile<2x2xi64>
                    %113 = reshape %0 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %114 = broadcast %113 : tile<1x1xptr<f32>> -> tile<2x2xptr<f32>>
                    %115 = constant <f32: 0.0> : tile<f32>
                    %116 = reshape %115 : tile<f32> -> tile<1x1xf32>
                    %117 = broadcast %116 : tile<1x1xf32> -> tile<2x2xf32>
                    %118 = iota : tile<2xi64>
                    %119 = reshape %118 : tile<2xi64> -> tile<2x1xi64>
                    %120 = iota : tile<2xi64>
                    %121 = reshape %120 : tile<2xi64> -> tile<1x2xi64>
                    %122 = reshape %72 : tile<i64> -> tile<1x1xi64>
                    %123 = broadcast %122 : tile<1x1xi64> -> tile<1x2xi64>
                    %124 = addi %123, %121 : tile<1x2xi64>
                    %125 = constant <i64: 2> : tile<i64>
                    %126 = reshape %125 : tile<i64> -> tile<1x1xi64>
                    %127 = broadcast %126 : tile<1x1xi64> -> tile<2x1xi64>
                    %128 = cmpi less_than %119, %127, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %129 = constant <i64: 2> : tile<i64>
                    %130 = constant <i64: 2> : tile<i64>
                    %131 = reshape %130 : tile<i64> -> tile<1x1xi64>
                    %132 = broadcast %131 : tile<1x1xi64> -> tile<1x2xi64>
                    %133 = cmpi less_than %121, %132, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %134 = constant <i64: 2> : tile<i64>
                    %135 = addi %72, %134 : tile<i64>
                    %136 = reshape %135 : tile<i64> -> tile<1x1xi64>
                    %137 = broadcast %136 : tile<1x1xi64> -> tile<1x2xi64>
                    %138 = cmpi less_than %124, %137, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %139 = andi %133, %138 : tile<1x2xi1>
                    %140 = broadcast %139 : tile<1x2xi1> -> tile<2x2xi1>
                    %141 = exti %27 signed : tile<i32> -> tile<i64>
                    %142 = reshape %141 : tile<i64> -> tile<1x1xi64>
                    %143 = broadcast %142 : tile<1x1xi64> -> tile<2x2xi64>
                    %144 = constant <i64: 2> : tile<i64>
                    %145 = reshape %144 : tile<i64> -> tile<1x1xi64>
                    %146 = broadcast %145 : tile<1x1xi64> -> tile<2x2xi64>
                    %147 = broadcast %124 : tile<1x2xi64> -> tile<2x2xi64>
                    %148 = exti %29 signed : tile<i32> -> tile<i64>
                    %149 = reshape %148 : tile<i64> -> tile<1x1xi64>
                    %150 = broadcast %149 : tile<1x1xi64> -> tile<2x2xi64>
                    %151 = cmpi less_than %147, %150, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %152 = reshape %5 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %153 = broadcast %152 : tile<1x1xptr<f32>> -> tile<2x2xptr<f32>>
                    %154 = constant <f32: 0.0> : tile<f32>
                    %155 = reshape %154 : tile<f32> -> tile<1x1xf32>
                    %156 = broadcast %155 : tile<1x1xf32> -> tile<2x2xf32>
                    %157 = iota : tile<2xi32>
                    %158 = reshape %157 : tile<2xi32> -> tile<2x1xi32>
                    %159 = iota : tile<2xi32>
                    %160 = reshape %159 : tile<2xi32> -> tile<1x2xi32>
                    %161 = iota : tile<2xi32>
                    %162 = reshape %161 : tile<2xi32> -> tile<2x1xi32>
                    %163 = iota : tile<2xi32>
                    %164 = reshape %163 : tile<2xi32> -> tile<1x2xi32>
                    %165 = constant <i32: 2> : tile<i32>
                    %166 = reshape %165 : tile<i32> -> tile<1x1xi32>
                    %167 = broadcast %166 : tile<1x1xi32> -> tile<2x1xi32>
                    %168 = cmpi less_than %158, %167, signed : tile<2x1xi32> -> tile<2x1xi1>
                    %169 = constant <i32: 2> : tile<i32>
                    %170 = reshape %169 : tile<i32> -> tile<1x1xi32>
                    %171 = broadcast %170 : tile<1x1xi32> -> tile<1x2xi32>
                    %172 = cmpi less_than %160, %171, signed : tile<1x2xi32> -> tile<1x2xi1>
                    %173 = broadcast %168 : tile<2x1xi1> -> tile<2x2xi1>
                    %174 = broadcast %172 : tile<1x2xi1> -> tile<2x2xi1>
                    %175 = andi %173, %174 : tile<2x2xi1>
                    %176 = constant <f32: 0.0> : tile<f32>
                    %177 = reshape %176 : tile<f32> -> tile<1x1xf32>
                    %178 = broadcast %177 : tile<1x1xf32> -> tile<2x2xf32>
                    %179 = constant <i32: 2> : tile<i32>
                    %180 = reshape %179 : tile<i32> -> tile<1x1xi32>
                    %181 = broadcast %180 : tile<1x1xi32> -> tile<2x1xi32>
                    %182 = cmpi less_than %162, %181, signed : tile<2x1xi32> -> tile<2x1xi1>
                    %183 = constant <i32: 2> : tile<i32>
                    %184 = reshape %183 : tile<i32> -> tile<1x1xi32>
                    %185 = broadcast %184 : tile<1x1xi32> -> tile<1x2xi32>
                    %186 = cmpi less_than %164, %185, signed : tile<1x2xi32> -> tile<1x2xi1>
                    %187 = broadcast %182 : tile<2x1xi1> -> tile<2x2xi1>
                    %188 = broadcast %186 : tile<1x2xi1> -> tile<2x2xi1>
                    %189 = andi %187, %188 : tile<2x2xi1>
                    %190 = constant <f32: 0.0> : tile<f32>
                    %191 = reshape %190 : tile<f32> -> tile<1x1xf32>
                    %192 = broadcast %191 : tile<1x1xf32> -> tile<2x2xf32>
                    %193 = constant <f32: 0.0> : tile<2x2xf32>
                    %194 = iota : tile<2xi64>
                    %195 = reshape %194 : tile<2xi64> -> tile<2x1xi64>
                    %196 = reshape %74 : tile<i64> -> tile<1x1xi64>
                    %197 = broadcast %196 : tile<1x1xi64> -> tile<2x1xi64>
                    %198 = addi %197, %195 : tile<2x1xi64>
                    %199 = iota : tile<2xi64>
                    %200 = reshape %199 : tile<2xi64> -> tile<1x2xi64>
                    %201 = reshape %76 : tile<i64> -> tile<1x1xi64>
                    %202 = broadcast %201 : tile<1x1xi64> -> tile<1x2xi64>
                    %203 = addi %202, %200 : tile<1x2xi64>
                    %204 = constant <i64: 2> : tile<i64>
                    %205 = reshape %204 : tile<i64> -> tile<1x1xi64>
                    %206 = broadcast %205 : tile<1x1xi64> -> tile<2x1xi64>
                    %207 = cmpi less_than %195, %206, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %208 = constant <i64: 2> : tile<i64>
                    %209 = addi %74, %208 : tile<i64>
                    %210 = reshape %209 : tile<i64> -> tile<1x1xi64>
                    %211 = broadcast %210 : tile<1x1xi64> -> tile<2x1xi64>
                    %212 = cmpi less_than %198, %211, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %213 = andi %207, %212 : tile<2x1xi1>
                    %214 = constant <i64: 2> : tile<i64>
                    %215 = reshape %214 : tile<i64> -> tile<1x1xi64>
                    %216 = broadcast %215 : tile<1x1xi64> -> tile<1x2xi64>
                    %217 = cmpi less_than %200, %216, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %218 = constant <i64: 2> : tile<i64>
                    %219 = addi %76, %218 : tile<i64>
                    %220 = reshape %219 : tile<i64> -> tile<1x1xi64>
                    %221 = broadcast %220 : tile<1x1xi64> -> tile<1x2xi64>
                    %222 = cmpi less_than %203, %221, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %223 = andi %217, %222 : tile<1x2xi1>
                    %224 = broadcast %213 : tile<2x1xi1> -> tile<2x2xi1>
                    %225 = broadcast %223 : tile<1x2xi1> -> tile<2x2xi1>
                    %226 = andi %224, %225 : tile<2x2xi1>
                    %227 = broadcast %198 : tile<2x1xi64> -> tile<2x2xi64>
                    %228 = exti %31 signed : tile<i32> -> tile<i64>
                    %229 = reshape %228 : tile<i64> -> tile<1x1xi64>
                    %230 = broadcast %229 : tile<1x1xi64> -> tile<2x2xi64>
                    %231 = cmpi less_than %227, %230, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %232 = constant <i64: 2> : tile<i64>
                    %233 = reshape %232 : tile<i64> -> tile<1x1xi64>
                    %234 = broadcast %233 : tile<1x1xi64> -> tile<2x2xi64>
                    %235 = muli %227, %234 : tile<2x2xi64>
                    %236 = broadcast %203 : tile<1x2xi64> -> tile<2x2xi64>
                    %237 = exti %33 signed : tile<i32> -> tile<i64>
                    %238 = reshape %237 : tile<i64> -> tile<1x1xi64>
                    %239 = broadcast %238 : tile<1x1xi64> -> tile<2x2xi64>
                    %240 = cmpi less_than %236, %239, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %241 = andi %231, %240 : tile<2x2xi1>
                    %242 = addi %235, %236 : tile<2x2xi64>
                    %243 = reshape %10 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %244 = broadcast %243 : tile<1x1xptr<f32>> -> tile<2x2xptr<f32>>
                    %245 = offset %244, %242 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                    %246 = andi %241, %226 : tile<2x2xi1>
                    %247 = constant <f32: 0.0> : tile<f32>
                    %248 = reshape %247 : tile<f32> -> tile<1x1xf32>
                    %249 = broadcast %248 : tile<1x1xf32> -> tile<2x2xf32>
                    %361, %362 = for %250 in (%65 to %64, step %66) : \
                        tile<i32> iter_values(%251 = %15, %252 = %15) -> (token, token) {
                      %253 = exti %250 signed : tile<i32> -> tile<i64>
                      %254 = muli %253, %69 : tile<i64>
                      %255 = muli %253, %70 : tile<i64>
                      %256 = cmpi equal %253, %77, signed : tile<i64> -> tile<i1>
                      %312, %313 = if %256 -> (token, token) {
                        %257 = constant <f32: 0.0> : tile<2x2xf32>
                        %258 = iota : tile<2xi64>
                        %259 = reshape %258 : tile<2xi64> -> tile<2x1xi64>
                        %260 = reshape %74 : tile<i64> -> tile<1x1xi64>
                        %261 = broadcast %260 : tile<1x1xi64> -> tile<2x1xi64>
                        %262 = addi %261, %259 : tile<2x1xi64>
                        %263 = iota : tile<2xi64>
                        %264 = reshape %263 : tile<2xi64> -> tile<1x2xi64>
                        %265 = reshape %76 : tile<i64> -> tile<1x1xi64>
                        %266 = broadcast %265 : tile<1x1xi64> -> tile<1x2xi64>
                        %267 = addi %266, %264 : tile<1x2xi64>
                        %268 = constant <i64: 2> : tile<i64>
                        %269 = reshape %268 : tile<i64> -> tile<1x1xi64>
                        %270 = broadcast %269 : tile<1x1xi64> -> tile<2x1xi64>
                        %271 = cmpi less_than %259, %270, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %272 = constant <i64: 2> : tile<i64>
                        %273 = addi %74, %272 : tile<i64>
                        %274 = reshape %273 : tile<i64> -> tile<1x1xi64>
                        %275 = broadcast %274 : tile<1x1xi64> -> tile<2x1xi64>
                        %276 = cmpi less_than %262, %275, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %277 = andi %271, %276 : tile<2x1xi1>
                        %278 = constant <i64: 2> : tile<i64>
                        %279 = reshape %278 : tile<i64> -> tile<1x1xi64>
                        %280 = broadcast %279 : tile<1x1xi64> -> tile<1x2xi64>
                        %281 = cmpi less_than %264, %280, signed : tile<1x2xi64> -> tile<1x2xi1>
                        %282 = constant <i64: 2> : tile<i64>
                        %283 = addi %76, %282 : tile<i64>
                        %284 = reshape %283 : tile<i64> -> tile<1x1xi64>
                        %285 = broadcast %284 : tile<1x1xi64> -> tile<1x2xi64>
                        %286 = cmpi less_than %267, %285, signed : tile<1x2xi64> -> tile<1x2xi1>
                        %287 = andi %281, %286 : tile<1x2xi1>
                        %288 = broadcast %277 : tile<2x1xi1> -> tile<2x2xi1>
                        %289 = broadcast %287 : tile<1x2xi1> -> tile<2x2xi1>
                        %290 = andi %288, %289 : tile<2x2xi1>
                        %291 = broadcast %262 : tile<2x1xi64> -> tile<2x2xi64>
                        %292 = exti %31 signed : tile<i32> -> tile<i64>
                        %293 = reshape %292 : tile<i64> -> tile<1x1xi64>
                        %294 = broadcast %293 : tile<1x1xi64> -> tile<2x2xi64>
                        %295 = cmpi less_than %291, %294, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                        %296 = constant <i64: 2> : tile<i64>
                        %297 = reshape %296 : tile<i64> -> tile<1x1xi64>
                        %298 = broadcast %297 : tile<1x1xi64> -> tile<2x2xi64>
                        %299 = muli %291, %298 : tile<2x2xi64>
                        %300 = broadcast %267 : tile<1x2xi64> -> tile<2x2xi64>
                        %301 = exti %33 signed : tile<i32> -> tile<i64>
                        %302 = reshape %301 : tile<i64> -> tile<1x1xi64>
                        %303 = broadcast %302 : tile<1x1xi64> -> tile<2x2xi64>
                        %304 = cmpi less_than %300, %303, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                        %305 = andi %295, %304 : tile<2x2xi1>
                        %306 = addi %299, %300 : tile<2x2xi64>
                        %307 = reshape %10 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                        %308 = broadcast %307 : tile<1x1xptr<f32>> -> tile<2x2xptr<f32>>
                        %309 = offset %308, %306 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                        %310 = andi %305, %290 : tile<2x2xi1>
                        %311 = store_ptr_tko weak %309, %257, %310 token=%251 : \
                            tile<2x2xptr<f32>>, tile<2x2xf32>, tile<2x2xi1> -> token
                        yield %311, %311 : token, token
                      } else {
                        yield %251, %252 : token, token
                      }
                      %314 = reshape %254 : tile<i64> -> tile<1x1xi64>
                      %315 = broadcast %314 : tile<1x1xi64> -> tile<1x2xi64>
                      %316 = addi %315, %84 : tile<1x2xi64>
                      %317 = addi %254, %99 : tile<i64>
                      %318 = reshape %317 : tile<i64> -> tile<1x1xi64>
                      %319 = broadcast %318 : tile<1x1xi64> -> tile<1x2xi64>
                      %320 = cmpi less_than %316, %319, signed : tile<1x2xi64> -> tile<1x2xi1>
                      %321 = andi %98, %320 : tile<1x2xi1>
                      %322 = broadcast %321 : tile<1x2xi1> -> tile<2x2xi1>
                      %323 = andi %100, %322 : tile<2x2xi1>
                      %324 = broadcast %316 : tile<1x2xi64> -> tile<2x2xi64>
                      %325 = cmpi less_than %324, %112, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                      %326 = andi %105, %325 : tile<2x2xi1>
                      %327 = addi %109, %324 : tile<2x2xi64>
                      %328 = offset %114, %327 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                      %329 = andi %326, %323 : tile<2x2xi1>
                      %330, %331 = load_ptr_tko weak %328, %329, %117 token=%313 : \
                          tile<2x2xptr<f32>>, tile<2x2xi1>, tile<2x2xf32> -> tile<2x2xf32>, token
                      %332 = join_tokens %312, %331 : token
                      %333 = reshape %255 : tile<i64> -> tile<1x1xi64>
                      %334 = broadcast %333 : tile<1x1xi64> -> tile<2x1xi64>
                      %335 = addi %334, %119 : tile<2x1xi64>
                      %336 = addi %255, %129 : tile<i64>
                      %337 = reshape %336 : tile<i64> -> tile<1x1xi64>
                      %338 = broadcast %337 : tile<1x1xi64> -> tile<2x1xi64>
                      %339 = cmpi less_than %335, %338, signed : tile<2x1xi64> -> tile<2x1xi1>
                      %340 = andi %128, %339 : tile<2x1xi1>
                      %341 = broadcast %340 : tile<2x1xi1> -> tile<2x2xi1>
                      %342 = andi %341, %140 : tile<2x2xi1>
                      %343 = broadcast %335 : tile<2x1xi64> -> tile<2x2xi64>
                      %344 = cmpi less_than %343, %143, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                      %345 = muli %343, %146 : tile<2x2xi64>
                      %346 = andi %344, %151 : tile<2x2xi1>
                      %347 = addi %345, %147 : tile<2x2xi64>
                      %348 = offset %153, %347 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                      %349 = andi %346, %342 : tile<2x2xi1>
                      %350, %351 = load_ptr_tko weak %348, %349, %156 token=%313 : \
                          tile<2x2xptr<f32>>, tile<2x2xi1>, tile<2x2xf32> -> tile<2x2xf32>, token
                      %352 = join_tokens %332, %351 : token
                      %353 = select %175, %330, %178 : tile<2x2xi1>, tile<2x2xf32>
                      %354 = select %189, %350, %192 : tile<2x2xi1>, tile<2x2xf32>
                      %355 = mmaf %353, %354, %193 : tile<2x2xf32>, tile<2x2xf32>, tile<2x2xf32>
                      %356, %357 = load_ptr_tko weak %245, %246, %249 token=%313 : \
                          tile<2x2xptr<f32>>, tile<2x2xi1>, tile<2x2xf32> -> tile<2x2xf32>, token
                      %358 = join_tokens %352, %357 : token
                      %359 = addf %356, %355 : tile<2x2xf32>
                      %360 = store_ptr_tko weak %245, %359, %246 token=%358 : \
                          tile<2x2xptr<f32>>, tile<2x2xf32>, tile<2x2xi1> -> token
                      continue %360, %360 : token, token
                    }
                    return
                  }
                }
            "},
        );

        // Each iteration of a sequential axis copies one element of a two element array.
        let grid = Grid::new(vec![GridAxis::sequential(2usize)]).unwrap();
        let r#type = ArrayType::new_static(DataType::I32, [2]);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let call = KernelCallOperation::from_windows(
            grid,
            vec![
                (r#type.clone(), KernelParameterAccess::ReadOnly, window.clone()),
                (r#type, KernelParameterAccess::WriteOnly, window),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let input = Array::vector(vec![3i32, 7]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(vec![input]));
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %1 : tile<i32>
                    %8 = assume div_by<2>, %4 : tile<i32>
                    %9 = assume bounded<0, ?>, %7 : tile<i32>
                    %10 = assume div_by<2>, %9 : tile<i32>
                    %11 = assume bounded<0, ?>, %8 : tile<i32>
                    %12 = assume div_by<2>, %11 : tile<i32>
                    %13 = constant <i32: 2> : tile<i32>
                    %14 = constant <i32: 0> : tile<i32>
                    %15 = constant <i32: 1> : tile<i32>
                    %16 = constant <i64: 1> : tile<i64>
                    %17 = constant <i64: 1> : tile<i64>
                    %18 = iota : tile<1xi64>
                    %19 = constant <i64: 1> : tile<i64>
                    %20 = reshape %19 : tile<i64> -> tile<1xi64>
                    %21 = cmpi less_than %18, %20, signed : tile<1xi64> -> tile<1xi1>
                    %22 = constant <i64: 1> : tile<i64>
                    %23 = exti %10 signed : tile<i32> -> tile<i64>
                    %24 = reshape %23 : tile<i64> -> tile<1xi64>
                    %25 = reshape %0 : tile<ptr<i32>> -> tile<1xptr<i32>>
                    %26 = constant <i32: 0> : tile<i32>
                    %27 = reshape %26 : tile<i32> -> tile<1xi32>
                    %28 = iota : tile<1xi64>
                    %29 = constant <i64: 1> : tile<i64>
                    %30 = reshape %29 : tile<i64> -> tile<1xi64>
                    %31 = cmpi less_than %28, %30, signed : tile<1xi64> -> tile<1xi1>
                    %32 = constant <i64: 1> : tile<i64>
                    %33 = exti %12 signed : tile<i32> -> tile<i64>
                    %34 = reshape %33 : tile<i64> -> tile<1xi64>
                    %35 = reshape %3 : tile<ptr<i32>> -> tile<1xptr<i32>>
                    %64, %65 = for %36 in (%14 to %13, step %15) : \
                        tile<i32> iter_values(%37 = %6, %38 = %6) -> (token, token) {
                      %39 = exti %36 signed : tile<i32> -> tile<i64>
                      %40 = muli %39, %16 : tile<i64>
                      %41 = muli %39, %17 : tile<i64>
                      %42 = reshape %40 : tile<i64> -> tile<1xi64>
                      %43 = addi %42, %18 : tile<1xi64>
                      %44 = addi %40, %22 : tile<i64>
                      %45 = reshape %44 : tile<i64> -> tile<1xi64>
                      %46 = cmpi less_than %43, %45, signed : tile<1xi64> -> tile<1xi1>
                      %47 = andi %21, %46 : tile<1xi1>
                      %48 = cmpi less_than %43, %24, unsigned : tile<1xi64> -> tile<1xi1>
                      %49 = offset %25, %43 : tile<1xptr<i32>>, tile<1xi64> -> tile<1xptr<i32>>
                      %50 = andi %48, %47 : tile<1xi1>
                      %51, %52 = load_ptr_tko weak %49, %50, %27 token=%38 : \
                          tile<1xptr<i32>>, tile<1xi1>, tile<1xi32> -> tile<1xi32>, token
                      %53 = join_tokens %37, %52 : token
                      %54 = reshape %41 : tile<i64> -> tile<1xi64>
                      %55 = addi %54, %28 : tile<1xi64>
                      %56 = addi %41, %32 : tile<i64>
                      %57 = reshape %56 : tile<i64> -> tile<1xi64>
                      %58 = cmpi less_than %55, %57, signed : tile<1xi64> -> tile<1xi1>
                      %59 = andi %31, %58 : tile<1xi1>
                      %60 = cmpi less_than %55, %34, unsigned : tile<1xi64> -> tile<1xi1>
                      %61 = offset %35, %55 : tile<1xptr<i32>>, tile<1xi64> -> tile<1xptr<i32>>
                      %62 = andi %60, %59 : tile<1xi1>
                      %63 = store_ptr_tko weak %61, %51, %62 token=%53 : \
                          tile<1xptr<i32>>, tile<1xi32>, tile<1xi1> -> token
                      continue %63, %63 : token, token
                    }
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_scratch_budget() {
        let definition = scalar_copy(vec![], false);
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            lower(
                &kernel,
                default_target(),
                &Options::default(),
                &KernelSchedule::default().with_maximum_scratch_bytes(0),
            ),
            Err(Error::Unsupported { operation: "kernel_call", reason })
                if reason == "cuTile does not expose a validated compiler scratch-memory bound",
        ));

        // Unspecialized scalar prefetch is rejected during kernel verification before cuTile lowering.
        let unspecialized_call = KernelCallOperation::from_windows(
            Grid::new(vec![]).unwrap(),
            vec![whole(&ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite)],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let unspecialized: KernelDefinition =
            KernelDefinition::trace(unspecialized_call, |(references, _)| references[0].write(&references[0].read()?))
                .unwrap();
        assert_eq!(
            unspecialized.verify().unwrap_err(),
            KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" },
        );

        // Runtime checks in block mappings that enumerate cleanly still retain `OrderedAssertion` on the call boundary
        // and are rejected before lowering.
        let coordinate = MappingExpression::GridCoordinate(0);
        let unchecked_mapping = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [2]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![coordinate.clone() * (MappingExpression::Constant(1) - coordinate)],
                },
            )],
            vec![],
        )
        .unwrap();
        let boundary_assertion = KernelDefinition::trace(unchecked_mapping, |_| Ok(())).unwrap();
        let verified = boundary_assertion.verify().unwrap();
        assert!(matches!(
            lower(&verified, default_target(), &Options::default(), &KernelSchedule::default()),
            Err(Error::Unsupported { operation: "kernel_call", reason })
                if reason == "runtime checks in grid or block mappings require native failure propagation",
        ));
    }

    #[test]
    fn test_lower_signature_budget() {
        let definition = scalar_copy(vec![], false);
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_maximum_instructions(1).unwrap();
        assert!(matches!(
            lower(&kernel, default_target(), &options, &KernelSchedule::default()),
            Err(Error::Invalid { message }) if message == "source construction exceeds the instruction budget",
        ));
    }

    #[test]
    fn test_lower_batched_folded_transforms() {
        let definition = scalar_copy(vec![], false).batched(2, &[Some(0), Some(0)], 2).unwrap();
        let lowered = lowered(&definition);
        assert_eq!(lowered.grid(), [2, 1, 1]);
        assert_eq!(
            lowered.parameters(),
            vec![Parameter::from_type(&ArrayType::new_static(DataType::F32, [2])).unwrap(); 2],
        );
        assert_eq!(definition.body().instructions().len(), 2);
    }

    #[test]
    fn test_lower_sequential_mapping_wider_than_i32() {
        // The last coordinate starts at `2^31`. Its product must stay in the dimension representation even though the
        // physical loop counter itself fits in `i32`.
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::Masked,
            starts: vec![MappingExpression::GridCoordinate(0) * MappingExpression::Constant(65536)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(32769usize)]).unwrap(),
            vec![(ArrayType::new_static(DataType::I32, [1]), KernelParameterAccess::ReadOnly, window)],
            vec![],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>) {
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_grid_regions() {
        let empty = indoc! {"
            cuda_tile.module @ryft {
              entry @ryft_cutile_kernel() {
                return
              }
            }
        "};
        for axes in [
            vec![],
            vec![GridAxis::sequential(1usize); 100],
            vec![GridAxis::parallel(2usize), GridAxis::sequential(2usize)],
            vec![GridAxis::parallel(0usize)],
            vec![GridAxis::sequential(0usize)],
        ] {
            assert_eq!(lowered(&empty_grid_kernel(axes)).text(), empty);
        }
        assert_eq!(
            rejection(&empty_grid_kernel(vec![GridAxis::sequential(2usize); 17])),
            ("kernel_call", "generated control flow exceeds sixteen nested regions".to_owned()),
        );
        assert_eq!(
            rejection(&empty_grid_kernel(vec![GridAxis::sequential(i32::MAX as usize + 1)])),
            ("kernel_call", "sequential grid extent exceeds signed 32-bit indexing".to_owned()),
        );
    }

    #[test]
    fn test_lower_repeated_slices() {
        let slice = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 4, 1)] };
        let definition = tile_load_definition(BoundaryPolicy::Masked, 2, vec![slice; 205]);
        // Every slice clips its limit once, so the module grows linearly with the number of slices.
        let text = lowered(&definition).text().to_owned();
        assert_eq!(text.lines().filter(|line| line.contains(" = mini ")).count(), 205);
    }

    #[test]
    fn test_lower_dimension_64_bit_literals_and_extrema() {
        let vector_type = ArrayType::new_static(DataType::I32, [3]);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(1usize)]).unwrap(),
            vec![
                (vector_type.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let array = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
        let size = builder
            .add_instruction(
                ArrayIrOperation::DimensionSize(DimensionSizeOperation::new(&vector_type, 0).unwrap()),
                vec![],
                vec![array],
                None,
            )
            .unwrap()[0];
        let large_left =
            builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(2_000_000_000).unwrap()));
        let large_right =
            builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(2_000_000_005).unwrap()));
        let left_type = DimensionType::from(Dimension::Static(2_000_000_000));
        let right_type = DimensionType::from(Dimension::Static(2_000_000_005));
        let minimum = builder
            .add_instruction(
                DimensionOperation::Min(DimensionMinOperation::new(&left_type, &right_type).unwrap()),
                vec![],
                vec![large_left, large_right],
                None,
            )
            .unwrap()[0];
        let clamped_zero = builder
            .add_instruction(
                DimensionOperation::SaturatingSub(SaturatingSubOperation::new()),
                vec![],
                vec![inputs[2], size],
                None,
            )
            .unwrap()[0];
        let zero_type = DimensionType::from(Dimension::Static(0));
        let maximum = builder
            .add_instruction(
                DimensionOperation::Max(DimensionMaxOperation::new(&zero_type, &left_type).unwrap()),
                vec![],
                vec![clamped_zero, large_left],
                None,
            )
            .unwrap()[0];
        let sum_large = builder
            .add_instruction(
                DimensionOperation::Add(DimensionAddOperation::new(&left_type, &left_type).unwrap()),
                vec![],
                vec![minimum, maximum],
                None,
            )
            .unwrap()[0];
        let sum_type = DimensionType::from(Dimension::Static(4_000_000_000));
        let size_type = DimensionType::from(Dimension::Static(3));
        let total = builder
            .add_instruction(
                DimensionOperation::Add(DimensionAddOperation::new(&sum_type, &size_type).unwrap()),
                vec![],
                vec![sum_large, size],
                None,
            )
            .unwrap()[0];
        let scalar = builder
            .add_instruction(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], vec![total], None)
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], scalar], None)
            .unwrap();
        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 3], vec![]).unwrap()).unwrap();
        assert_eq!(
            slice_body(lowered(&definition).text(), 0),
            indoc! {"
                %0 = constant <i64: 2000000000> : tile<i64>
                %1 = constant <i64: 2000000005> : tile<i64>
                %2 = mini %0, %1 signed : tile<i64>
                %3 = constant <i64: 0> : tile<i64>
                %4 = constant <i64: 3> : tile<i64>
                %5 = subi %3, %4 : tile<i64>
                %6 = constant <i64: 0> : tile<i64>
                %7 = maxi %5, %6 signed : tile<i64>
                %8 = constant <i64: 2000000000> : tile<i64>
                %9 = maxi %7, %8 signed : tile<i64>
                %10 = addi %2, %9 : tile<i64>
                %11 = constant <i64: 3> : tile<i64>
                %12 = addi %10, %11 : tile<i64>
            "},
        );
    }

    #[test]
    fn test_lower_dimension_size_refined() {
        // An array input whose static shape refines a declared dynamic `DimensionSizeOperation` lowers using the
        // refined static extent of the instruction's input type rather than `operation.input_dimension()`.
        let dynamic_type = ArrayType::new(
            DataType::I32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::unbounded()))]),
        );
        let static_type = ArrayType::new_static(DataType::I32, [5]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(static_type, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let array = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
        let size = builder
            .add_instruction(
                ArrayIrOperation::DimensionSize(DimensionSizeOperation::new(&dynamic_type, 0).unwrap()),
                vec![],
                vec![array],
                None,
            )
            .unwrap()[0];
        let scalar = builder
            .add_instruction(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], vec![size], None)
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], scalar], None)
            .unwrap();
        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        assert_eq!(slice_body(lowered(&definition).text(), 0), "%0 = constant <i64: 5> : tile<i64>\n");
    }

    #[test]
    fn test_lower_dimension_decoding() {
        let define = |data_type, bounds| {
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(data_type), KernelParameterAccess::ReadOnly)
                        .unwrap(),
                    KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                        .unwrap(),
                ],
            )
            .unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let input = references[0].read()?;
                let decode = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
                let dimension =
                    context.bind(ArrayIrOperation::DimensionFromScalar(decode), vec![], &[input])?.remove(0);
                let encode = ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation);
                let value = context.bind(encode, vec![], &[dimension])?.remove(0);
                references[1].write(&value)
            })
            .unwrap()
        };
        let unbounded = DimensionBounds::unbounded();
        let u32_definition = define(DataType::U32, unbounded);
        assert_eq!(slice_body(lowered(&u32_definition).text(), 0), "%1 = exti %0 unsigned : tile<i32> -> tile<i64>\n");
        let disjoint = DimensionBounds::at_least(i32::MAX as usize + 1);
        let reason = "checked dimension decoding requires a qualified failure path";
        for (data_type, bounds) in [(DataType::I32, unbounded), (DataType::U64, unbounded)] {
            assert_eq!(rejection(&define(data_type, bounds)), ("dimension_from_scalar", reason.to_owned()));
        }
        assert_eq!(
            rejection(&define(DataType::I32, disjoint)),
            ("dimension_from_scalar", "input cannot represent any extent in the declared range".to_owned()),
        );
    }

    #[test]
    fn test_lower_dimension_decoding_loop() {
        // Vary the canonical counted loop independently of its scalar decoding. Only the first carry has
        // induction bounds. The second initially holds an arbitrary input and receives the decoded scalar.
        enum Index {
            Counter,
            Other,
            Select { compare: i64, fallback: i64 },
        }
        let define = |start: Option<i64>, end: i64, step: i64, index: Index| {
            let scalar = ArrayType::scalar(DataType::I64);
            let parameters =
                vec![whole(&scalar, KernelParameterAccess::ReadOnly), whole(&scalar, KernelParameterAccess::WriteOnly)];
            let call = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let input = references[0].read()?;
                let initial = match start {
                    Some(value) => context.lift(ArrayIrValue::Array(Array::scalar(value)?))?,
                    None => input.clone(),
                };
                let types = vec![ArrayIrType::Array(scalar); 2];
                let less = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
                let (_, condition) = NestedTracingContext::trace(
                    context.clone(),
                    |state: Vec<NestedTracer>| {
                        let context = state[0].context();
                        let end = context.lift(ArrayIrValue::Array(Array::scalar(end)?))?;
                        context.bind(ArrayIrOperation::from(less.clone()), vec![], &[state[0].clone(), end])
                    },
                    types.clone(),
                )?;
                let (_, body) = NestedTracingContext::trace(
                    context.clone(),
                    |state: Vec<NestedTracer>| {
                        let context = state[0].context();
                        let counter = state[0].clone();
                        let selected = match index {
                            Index::Counter => counter.clone(),
                            Index::Other => state[1].clone(),
                            Index::Select { compare, fallback } => {
                                let limit = context.lift(ArrayIrValue::Array(Array::scalar(compare)?))?;
                                let predicate = context
                                    .bind(ArrayIrOperation::from(less), vec![], &[counter.clone(), limit.clone()])?
                                    .remove(0);
                                let fallback = if fallback == compare {
                                    limit
                                } else {
                                    context.lift(ArrayIrValue::Array(Array::scalar(fallback)?))?
                                };
                                let select = ArrayIrOperation::from(ArrayOperation::Select(SelectOperation::new()));
                                context.bind(select, vec![], &[predicate, counter.clone(), fallback])?.remove(0)
                            }
                        };
                        let bounds = DimensionBounds::new(0, Some(3)).unwrap();
                        let decode = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
                        let dimension =
                            context.bind(ArrayIrOperation::DimensionFromScalar(decode), vec![], &[selected])?;
                        let encode = ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation);
                        let scalar = context.bind(encode, vec![], &dimension)?.remove(0);
                        let step = context.lift(ArrayIrValue::Array(Array::scalar(step)?))?;
                        let add = ArrayIrOperation::from(AddOperation::new());
                        let next = context.bind(add, vec![], &[counter, step])?.remove(0);
                        Ok(vec![next, scalar])
                    },
                    types,
                )?;
                let loop_operation = ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(4)?);
                let output = context.bind(loop_operation, vec![condition, body], &[initial, input])?;
                references[1].write(&output[1])
            })
            .unwrap()
        };
        for (start, end, index, expected) in [
            (3, 3, Index::Counter, 7i64),
            (2, 3, Index::Counter, 2),
            (0, 3, Index::Counter, 2),
            (0, 4, Index::Select { compare: 2, fallback: 2 }, 2),
        ] {
            let definition = define(Some(start), end, 1, index);
            let input = Array::scalar(7i64).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::scalar(expected).unwrap()]));
            assert_eq!(lowered(&definition).grid(), [1, 1, 1]);
        }
        for definition in [
            define(Some(-1), 2, 1, Index::Counter),
            define(Some(0), 4, 1, Index::Counter),
            define(None, 2, 1, Index::Counter),
            define(Some(0), 2, 1, Index::Other),
            define(Some(0), 2, 2, Index::Counter),
            define(Some(0), 4, 1, Index::Select { compare: 2, fallback: 3 }),
            define(Some(0), 4, 1, Index::Select { compare: 4, fallback: 2 }),
            define(Some(0), 4, 1, Index::Select { compare: -1, fallback: -1 }),
            define(Some(i64::MAX - 1), i64::MAX, 1, Index::Select { compare: 2, fallback: 2 }),
        ] {
            assert_eq!(
                rejection(&definition),
                ("dimension_from_scalar", "checked dimension decoding requires a qualified failure path".into()),
            );
        }
    }

    #[test]
    fn test_lower_dimension_decoding_matmul() {
        let definition = partial_matmul();
        assert!(definition.verify().unwrap().effects().classes().contains(EffectClass::OrderedAssertion));
        // A different factor on each row and column makes every partial edge observable. All 35 products count.
        let left = Array::matrix(33, 35, (0..33 * 35).map(|index| (index / 35 + 1) as f32).collect()).unwrap();
        let right = Array::matrix(35, 34, (0..35 * 34).map(|index| (index % 34 + 1) as f32).collect()).unwrap();
        let expected = (0..33 * 34).map(|index| (35 * (index / 34 + 1) * (index % 34 + 1)) as f32).collect();
        let output = Array::matrix(33, 34, expected).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 4), Ok(vec![output]));
        let product = lowered(&definition);
        assert_eq!(product.grid(), [4, 1, 1]);
        assert_eq!(product.text().matches(" = for ").count(), 1);
        assert_eq!(product.text().matches(" = mmaf ").count(), 1);
    }

    #[test]
    fn test_lower_dead_swap() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(7.0f32)?))?;
            references[0].swap(&value)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume bounded<0, ?>, %1 : tile<i32>
                    %5 = make_tensor_view %0, shape = [%4], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %6 = constant <i32: 1088421888> : tile<i32>
                    %7 = bitcast %6 : tile<i32> -> tile<f32>
                    %8 = constant <i32: 0> : tile<i32>
                    %9 = reshape %7 : tile<f32> -> tile<1xf32>
                    %10 = make_partition_view %5 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %11 = store_view_tko weak %9, %10[%8] token = %3 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_live_swap() {
        let r#type = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(7.0f32)?))?;
            references[1].write(&references[0].swap(&value)?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = make_tensor_view %0, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %9 = assume bounded<0, ?>, %4 : tile<i32>
                    %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                        tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %11 = constant <i32: 1088421888> : tile<i32>
                    %12 = bitcast %11 : tile<i32> -> tile<f32>
                    %13 = constant <i32: 0> : tile<i32>
                    %14 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %15, %16 = load_view_tko weak %14[%13] token = %6 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %17 = join_tokens %6, %16 : token
                    %18 = reshape %15 : tile<1xf32> -> tile<f32>
                    %19 = constant <i32: 0> : tile<i32>
                    %20 = reshape %12 : tile<f32> -> tile<1xf32>
                    %21 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %22 = store_view_tko weak %20, %21[%19] token = %17 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    %23 = constant <i32: 0> : tile<i32>
                    %24 = reshape %18 : tile<f32> -> tile<1xf32>
                    %25 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %26 = store_view_tko weak %24, %25[%23] token = %22 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_reference_add_update() {
        // The update gathers the window, adds the update to it, and scatters the sum back under the same pointers and
        // mask without recomputing the window address.
        let operation = tiled_call(vec![(
            ArrayType::new_static(DataType::F32, [6]),
            KernelParameterAccess::ReadWrite,
            BoundaryPolicy::InBounds,
        )]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5f32; 3])?))?;
            context.accumulate(&references[0], &value, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume div_by<2>, %1 : tile<i32>
                    %5 = assume bounded<0, ?>, %4 : tile<i32>
                    %6 = assume div_by<2>, %5 : tile<i32>
                    %7, %8, %9 = get_tile_block_id : tile<i32>
                    %10 = exti %7 signed : tile<i32> -> tile<i64>
                    %11 = constant <i64: 2> : tile<i64>
                    %12 = remi %10, %11 signed : tile<i64>
                    %13 = constant <i64: 0> : tile<i64>
                    %14 = cmpi less_than %12, %13, signed : tile<i64> -> tile<i1>
                    %15 = constant <i1: 0> : tile<i1>
                    %16 = xori %14, %15 : tile<i1>
                    %17 = cmpi not_equal %12, %13, signed : tile<i64> -> tile<i1>
                    %18 = andi %16, %17 : tile<i1>
                    %19 = addi %12, %11 : tile<i64>
                    %20 = select %18, %19, %12 : tile<i1>, tile<i64>
                    %21 = constant <i64: 3> : tile<i64>
                    %22 = muli %20, %21 : tile<i64>
                    %23 = constant <i32: 1084227584> : tile<i32>
                    %24 = bitcast %23 : tile<i32> -> tile<f32>
                    %25 = reshape %24 : tile<f32> -> tile<1xf32>
                    %26 = broadcast %25 : tile<1xf32> -> tile<4xf32>
                    %27 = iota : tile<4xi64>
                    %28 = reshape %22 : tile<i64> -> tile<1xi64>
                    %29 = broadcast %28 : tile<1xi64> -> tile<4xi64>
                    %30 = addi %29, %27 : tile<4xi64>
                    %31 = constant <i64: 3> : tile<i64>
                    %32 = reshape %31 : tile<i64> -> tile<1xi64>
                    %33 = broadcast %32 : tile<1xi64> -> tile<4xi64>
                    %34 = cmpi less_than %27, %33, signed : tile<4xi64> -> tile<4xi1>
                    %35 = constant <i64: 3> : tile<i64>
                    %36 = addi %22, %35 : tile<i64>
                    %37 = reshape %36 : tile<i64> -> tile<1xi64>
                    %38 = broadcast %37 : tile<1xi64> -> tile<4xi64>
                    %39 = cmpi less_than %30, %38, signed : tile<4xi64> -> tile<4xi1>
                    %40 = andi %34, %39 : tile<4xi1>
                    %41 = exti %6 signed : tile<i32> -> tile<i64>
                    %42 = reshape %41 : tile<i64> -> tile<1xi64>
                    %43 = broadcast %42 : tile<1xi64> -> tile<4xi64>
                    %44 = cmpi less_than %30, %43, unsigned : tile<4xi64> -> tile<4xi1>
                    %45 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %46 = broadcast %45 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %47 = offset %46, %30 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %48 = andi %44, %40 : tile<4xi1>
                    %49 = constant <f32: 0.0> : tile<f32>
                    %50 = reshape %49 : tile<f32> -> tile<1xf32>
                    %51 = broadcast %50 : tile<1xf32> -> tile<4xf32>
                    %52, %53 = load_ptr_tko weak %47, %48, %51 token=%3 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %54 = join_tokens %3, %53 : token
                    %55 = addf %52, %26 : tile<4xf32>
                    %56 = store_ptr_tko weak %47, %55, %48 token=%54 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );

        // FP8 storage lacks direct Tile IR addition, so additive updates require explicit widening.
        let fp8_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F8E4M3FN), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let fp8_update = KernelDefinition::trace(fp8_call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::scalar(f8e4m3fn::from_f32(1.0).unwrap())?))?;
            context.accumulate(&references[0], &value, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            rejection(&fp8_update),
            ("reference_add_update", "FP8 additive updates require explicit widening".to_owned()),
        );

        // A rank-0 parameter has no window, so its only element is loaded and stored directly.
        let r#type = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![KernelParameter::whole_array(r#type, KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::scalar(5f32)?))?;
            context.accumulate(&references[0], &value, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume bounded<0, ?>, %1 : tile<i32>
                    %5 = make_tensor_view %0, shape = [%4], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %6 = constant <i32: 1084227584> : tile<i32>
                    %7 = bitcast %6 : tile<i32> -> tile<f32>
                    %8 = constant <i32: 0> : tile<i32>
                    %9 = make_partition_view %5 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %10, %11 = load_view_tko weak %9[%8] token = %3 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %12 = join_tokens %3, %11 : token
                    %13 = reshape %10 : tile<1xf32> -> tile<f32>
                    %14 = addf %13, %7 : tile<f32>
                    %15 = constant <i32: 0> : tile<i32>
                    %16 = reshape %14 : tile<f32> -> tile<1xf32>
                    %17 = make_partition_view %5 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %18 = store_view_tko weak %16, %17[%15] token = %12 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_reference_add_update_promotes_scalar() {
        for (shape, expected_text) in [
            (
                vec![],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>) {
                        %3 = make_token : token
                        %4 = assume bounded<0, ?>, %1 : tile<i32>
                        %5 = make_tensor_view %0, shape = [%4], strides = [1] : \
                            tile<i32> -> tensor_view<?xi64, strides=[1]>
                        %6 = constant <i32: 5> : tile<i32>
                        %7 = constant <i32: 0> : tile<i32>
                        %8 = make_partition_view %5 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %9, %10 = load_view_tko weak %8[%7] token = %3 : \
                            partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                        %11 = join_tokens %3, %10 : token
                        %12 = reshape %9 : tile<1xi64> -> tile<i64>
                        %13 = exti %6 unsigned : tile<i32> -> tile<i64>
                        %14 = addi %12, %13 : tile<i64>
                        %15 = constant <i32: 0> : tile<i32>
                        %16 = reshape %14 : tile<i64> -> tile<1xi64>
                        %17 = make_partition_view %5 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %18 = store_view_tko weak %16, %17[%15] token = %11 : \
                            tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
            (
                vec![2],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>) {
                        %3 = make_token : token
                        %4 = assume div_by<2>, %1 : tile<i32>
                        %5 = assume bounded<0, ?>, %4 : tile<i32>
                        %6 = assume div_by<2>, %5 : tile<i32>
                        %7 = constant <i32: 5> : tile<i32>
                        %8 = iota : tile<2xi64>
                        %9 = constant <i64: 0> : tile<i64>
                        %10 = reshape %9 : tile<i64> -> tile<1xi64>
                        %11 = broadcast %10 : tile<1xi64> -> tile<2xi64>
                        %12 = addi %11, %8 : tile<2xi64>
                        %13 = constant <i64: 2> : tile<i64>
                        %14 = reshape %13 : tile<i64> -> tile<1xi64>
                        %15 = broadcast %14 : tile<1xi64> -> tile<2xi64>
                        %16 = cmpi less_than %8, %15, signed : tile<2xi64> -> tile<2xi1>
                        %17 = constant <i64: 0> : tile<i64>
                        %18 = constant <i64: 2> : tile<i64>
                        %19 = addi %17, %18 : tile<i64>
                        %20 = reshape %19 : tile<i64> -> tile<1xi64>
                        %21 = broadcast %20 : tile<1xi64> -> tile<2xi64>
                        %22 = cmpi less_than %12, %21, signed : tile<2xi64> -> tile<2xi1>
                        %23 = andi %16, %22 : tile<2xi1>
                        %24 = exti %6 signed : tile<i32> -> tile<i64>
                        %25 = reshape %24 : tile<i64> -> tile<1xi64>
                        %26 = broadcast %25 : tile<1xi64> -> tile<2xi64>
                        %27 = cmpi less_than %12, %26, unsigned : tile<2xi64> -> tile<2xi1>
                        %28 = reshape %0 : tile<ptr<i64>> -> tile<1xptr<i64>>
                        %29 = broadcast %28 : tile<1xptr<i64>> -> tile<2xptr<i64>>
                        %30 = offset %29, %12 : tile<2xptr<i64>>, tile<2xi64> -> tile<2xptr<i64>>
                        %31 = andi %27, %23 : tile<2xi1>
                        %32 = constant <i64: 0> : tile<i64>
                        %33 = reshape %32 : tile<i64> -> tile<1xi64>
                        %34 = broadcast %33 : tile<1xi64> -> tile<2xi64>
                        %35, %36 = load_ptr_tko weak %30, %31, %34 token=%3 : \
                            tile<2xptr<i64>>, tile<2xi1>, tile<2xi64> -> tile<2xi64>, token
                        %37 = join_tokens %3, %36 : token
                        %38 = exti %7 unsigned : tile<i32> -> tile<i64>
                        %39 = reshape %38 : tile<i64> -> tile<1xi64>
                        %40 = broadcast %39 : tile<1xi64> -> tile<2xi64>
                        %41 = addi %35, %40 : tile<2xi64>
                        %42 = store_ptr_tko weak %30, %41, %31 token=%37 : \
                            tile<2xptr<i64>>, tile<2xi64>, tile<2xi1> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            let r#type = ArrayType::new_static(DataType::I64, shape);
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![KernelParameter::whole_array(r#type, KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let update = context.lift(ArrayIrValue::Array(Array::scalar(5u32)?))?;
                context.accumulate(&references[0], &update, BoundaryPolicy::InBounds)
            })
            .unwrap();
            assert_eq!(lowered(&definition).text(), expected_text);
        }
    }

    #[test]
    fn test_lower_condition() {
        // Both branches store, so the load after the condition waits for the store token that the condition
        // yields, and the last store waits for the join with that load.
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let parameters = vec![
            whole(&ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly),
            whole(&r#type, KernelParameterAccess::ReadOnly),
            whole(&r#type, KernelParameterAccess::ReadWrite),
            whole(&r#type, KernelParameterAccess::WriteOnly),
        ];
        let operation = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let predicate = references[0].read()?;
            predicate.condition(
                |values: Vec<NestedTracer>| {
                    values[1].write(&values[0].clone().neg()?)?;
                    Ok(Vec::<NestedTracer>::new())
                },
                |values: Vec<NestedTracer>| {
                    values[1].write(&values[0])?;
                    Ok(Vec::<NestedTracer>::new())
                },
                vec![references[1].read()?, references[2].clone()],
            )?;
            references[3].write(&references[2].read()?)
        })
        .unwrap();
        let value = Array::vector(vec![1f32, -2.0, 3.0, 0.5]).unwrap();
        let negated = Array::vector(vec![-1f32, 2.0, -3.0, -0.5]).unwrap();
        for (predicate, expected) in [(true, negated), (false, value.clone())] {
            let inputs = vec![Array::scalar(predicate).unwrap(), value.clone(), value.clone()];
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected.clone(), expected]));
        }
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>, \
                      %9: tile<ptr<f32>>, %10: tile<i32>, %11: tile<i32>) {
                    %12 = make_token : token
                    %13 = assume div_by<4>, %4 : tile<i32>
                    %14 = assume div_by<4>, %7 : tile<i32>
                    %15 = assume div_by<4>, %10 : tile<i32>
                    %16 = assume bounded<0, ?>, %1 : tile<i32>
                    %17 = make_tensor_view %0, shape = [%16], strides = [1] : \
                        tile<i32> -> tensor_view<?xi1, strides=[1]>
                    %18 = assume bounded<0, ?>, %13 : tile<i32>
                    %19 = assume div_by<4>, %18 : tile<i32>
                    %20 = assume bounded<0, ?>, %14 : tile<i32>
                    %21 = assume div_by<4>, %20 : tile<i32>
                    %22 = assume bounded<0, ?>, %15 : tile<i32>
                    %23 = assume div_by<4>, %22 : tile<i32>
                    %24 = constant <i32: 0> : tile<i32>
                    %25 = make_partition_view %17 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                    %26, %27 = load_view_tko weak %25[%24] token = %12 : \
                        partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> tile<1xi1>, token
                    %28 = join_tokens %12, %27 : token
                    %29 = reshape %26 : tile<1xi1> -> tile<i1>
                    %30 = iota : tile<4xi64>
                    %31 = constant <i64: 0> : tile<i64>
                    %32 = reshape %31 : tile<i64> -> tile<1xi64>
                    %33 = broadcast %32 : tile<1xi64> -> tile<4xi64>
                    %34 = addi %33, %30 : tile<4xi64>
                    %35 = constant <i64: 4> : tile<i64>
                    %36 = reshape %35 : tile<i64> -> tile<1xi64>
                    %37 = broadcast %36 : tile<1xi64> -> tile<4xi64>
                    %38 = cmpi less_than %30, %37, signed : tile<4xi64> -> tile<4xi1>
                    %39 = constant <i64: 0> : tile<i64>
                    %40 = constant <i64: 4> : tile<i64>
                    %41 = addi %39, %40 : tile<i64>
                    %42 = reshape %41 : tile<i64> -> tile<1xi64>
                    %43 = broadcast %42 : tile<1xi64> -> tile<4xi64>
                    %44 = cmpi less_than %34, %43, signed : tile<4xi64> -> tile<4xi1>
                    %45 = andi %38, %44 : tile<4xi1>
                    %46 = exti %19 signed : tile<i32> -> tile<i64>
                    %47 = reshape %46 : tile<i64> -> tile<1xi64>
                    %48 = broadcast %47 : tile<1xi64> -> tile<4xi64>
                    %49 = cmpi less_than %34, %48, unsigned : tile<4xi64> -> tile<4xi1>
                    %50 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %51 = broadcast %50 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %52 = offset %51, %34 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %53 = andi %49, %45 : tile<4xi1>
                    %54 = constant <f32: 0.0> : tile<f32>
                    %55 = reshape %54 : tile<f32> -> tile<1xf32>
                    %56 = broadcast %55 : tile<1xf32> -> tile<4xf32>
                    %57, %58 = load_ptr_tko weak %52, %53, %56 token=%12 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %59 = join_tokens %28, %58 : token
                    %111, %112 = if %29 -> (token, token) {
                      %60 = negf %57 : tile<4xf32>
                      %61 = iota : tile<4xi64>
                      %62 = constant <i64: 0> : tile<i64>
                      %63 = reshape %62 : tile<i64> -> tile<1xi64>
                      %64 = broadcast %63 : tile<1xi64> -> tile<4xi64>
                      %65 = addi %64, %61 : tile<4xi64>
                      %66 = constant <i64: 4> : tile<i64>
                      %67 = reshape %66 : tile<i64> -> tile<1xi64>
                      %68 = broadcast %67 : tile<1xi64> -> tile<4xi64>
                      %69 = cmpi less_than %61, %68, signed : tile<4xi64> -> tile<4xi1>
                      %70 = constant <i64: 0> : tile<i64>
                      %71 = constant <i64: 4> : tile<i64>
                      %72 = addi %70, %71 : tile<i64>
                      %73 = reshape %72 : tile<i64> -> tile<1xi64>
                      %74 = broadcast %73 : tile<1xi64> -> tile<4xi64>
                      %75 = cmpi less_than %65, %74, signed : tile<4xi64> -> tile<4xi1>
                      %76 = andi %69, %75 : tile<4xi1>
                      %77 = exti %21 signed : tile<i32> -> tile<i64>
                      %78 = reshape %77 : tile<i64> -> tile<1xi64>
                      %79 = broadcast %78 : tile<1xi64> -> tile<4xi64>
                      %80 = cmpi less_than %65, %79, unsigned : tile<4xi64> -> tile<4xi1>
                      %81 = reshape %6 : tile<ptr<f32>> -> tile<1xptr<f32>>
                      %82 = broadcast %81 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                      %83 = offset %82, %65 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                      %84 = andi %80, %76 : tile<4xi1>
                      %85 = store_ptr_tko weak %83, %60, %84 token=%59 : \
                          tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                      yield %85, %85 : token, token
                    } else {
                      %86 = iota : tile<4xi64>
                      %87 = constant <i64: 0> : tile<i64>
                      %88 = reshape %87 : tile<i64> -> tile<1xi64>
                      %89 = broadcast %88 : tile<1xi64> -> tile<4xi64>
                      %90 = addi %89, %86 : tile<4xi64>
                      %91 = constant <i64: 4> : tile<i64>
                      %92 = reshape %91 : tile<i64> -> tile<1xi64>
                      %93 = broadcast %92 : tile<1xi64> -> tile<4xi64>
                      %94 = cmpi less_than %86, %93, signed : tile<4xi64> -> tile<4xi1>
                      %95 = constant <i64: 0> : tile<i64>
                      %96 = constant <i64: 4> : tile<i64>
                      %97 = addi %95, %96 : tile<i64>
                      %98 = reshape %97 : tile<i64> -> tile<1xi64>
                      %99 = broadcast %98 : tile<1xi64> -> tile<4xi64>
                      %100 = cmpi less_than %90, %99, signed : tile<4xi64> -> tile<4xi1>
                      %101 = andi %94, %100 : tile<4xi1>
                      %102 = exti %21 signed : tile<i32> -> tile<i64>
                      %103 = reshape %102 : tile<i64> -> tile<1xi64>
                      %104 = broadcast %103 : tile<1xi64> -> tile<4xi64>
                      %105 = cmpi less_than %90, %104, unsigned : tile<4xi64> -> tile<4xi1>
                      %106 = reshape %6 : tile<ptr<f32>> -> tile<1xptr<f32>>
                      %107 = broadcast %106 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                      %108 = offset %107, %90 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                      %109 = andi %105, %101 : tile<4xi1>
                      %110 = store_ptr_tko weak %108, %57, %109 token=%59 : \
                          tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                      yield %110, %110 : token, token
                    }
                    %113 = iota : tile<4xi64>
                    %114 = constant <i64: 0> : tile<i64>
                    %115 = reshape %114 : tile<i64> -> tile<1xi64>
                    %116 = broadcast %115 : tile<1xi64> -> tile<4xi64>
                    %117 = addi %116, %113 : tile<4xi64>
                    %118 = constant <i64: 4> : tile<i64>
                    %119 = reshape %118 : tile<i64> -> tile<1xi64>
                    %120 = broadcast %119 : tile<1xi64> -> tile<4xi64>
                    %121 = cmpi less_than %113, %120, signed : tile<4xi64> -> tile<4xi1>
                    %122 = constant <i64: 0> : tile<i64>
                    %123 = constant <i64: 4> : tile<i64>
                    %124 = addi %122, %123 : tile<i64>
                    %125 = reshape %124 : tile<i64> -> tile<1xi64>
                    %126 = broadcast %125 : tile<1xi64> -> tile<4xi64>
                    %127 = cmpi less_than %117, %126, signed : tile<4xi64> -> tile<4xi1>
                    %128 = andi %121, %127 : tile<4xi1>
                    %129 = exti %21 signed : tile<i32> -> tile<i64>
                    %130 = reshape %129 : tile<i64> -> tile<1xi64>
                    %131 = broadcast %130 : tile<1xi64> -> tile<4xi64>
                    %132 = cmpi less_than %117, %131, unsigned : tile<4xi64> -> tile<4xi1>
                    %133 = reshape %6 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %134 = broadcast %133 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %135 = offset %134, %117 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %136 = andi %132, %128 : tile<4xi1>
                    %137 = constant <f32: 0.0> : tile<f32>
                    %138 = reshape %137 : tile<f32> -> tile<1xf32>
                    %139 = broadcast %138 : tile<1xf32> -> tile<4xf32>
                    %140, %141 = load_ptr_tko weak %135, %136, %139 token=%112 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %142 = join_tokens %111, %141 : token
                    %143 = iota : tile<4xi64>
                    %144 = constant <i64: 0> : tile<i64>
                    %145 = reshape %144 : tile<i64> -> tile<1xi64>
                    %146 = broadcast %145 : tile<1xi64> -> tile<4xi64>
                    %147 = addi %146, %143 : tile<4xi64>
                    %148 = constant <i64: 4> : tile<i64>
                    %149 = reshape %148 : tile<i64> -> tile<1xi64>
                    %150 = broadcast %149 : tile<1xi64> -> tile<4xi64>
                    %151 = cmpi less_than %143, %150, signed : tile<4xi64> -> tile<4xi1>
                    %152 = constant <i64: 0> : tile<i64>
                    %153 = constant <i64: 4> : tile<i64>
                    %154 = addi %152, %153 : tile<i64>
                    %155 = reshape %154 : tile<i64> -> tile<1xi64>
                    %156 = broadcast %155 : tile<1xi64> -> tile<4xi64>
                    %157 = cmpi less_than %147, %156, signed : tile<4xi64> -> tile<4xi1>
                    %158 = andi %151, %157 : tile<4xi1>
                    %159 = exti %23 signed : tile<i32> -> tile<i64>
                    %160 = reshape %159 : tile<i64> -> tile<1xi64>
                    %161 = broadcast %160 : tile<1xi64> -> tile<4xi64>
                    %162 = cmpi less_than %147, %161, unsigned : tile<4xi64> -> tile<4xi1>
                    %163 = reshape %9 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %164 = broadcast %163 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %165 = offset %164, %147 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %166 = andi %162, %158 : tile<4xi1>
                    %167 = store_ptr_tko weak %165, %140, %166 token=%142 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );

        // A condition over scalars yields the result of the selected branch.
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let predicate = references[0].read()?;
            let value = references[1].read()?;
            let output = predicate.condition(|value| value.neg(), Ok, value)?;
            references[2].write(&output)
        })
        .unwrap();
        for (predicate, expected) in [(true, -7i32), (false, 7)] {
            let inputs = vec![Array::scalar(predicate).unwrap(), Array::scalar(7i32).unwrap()];
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![Array::scalar(expected).unwrap()]));
        }
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<i32>>, %7: tile<i32>, %8: tile<i32>) {
                    %9 = make_token : token
                    %10 = assume bounded<0, ?>, %1 : tile<i32>
                    %11 = make_tensor_view %0, shape = [%10], strides = [1] : \
                        tile<i32> -> tensor_view<?xi1, strides=[1]>
                    %12 = assume bounded<0, ?>, %4 : tile<i32>
                    %13 = make_tensor_view %3, shape = [%12], strides = [1] : \
                        tile<i32> -> tensor_view<?xi32, strides=[1]>
                    %14 = assume bounded<0, ?>, %7 : tile<i32>
                    %15 = make_tensor_view %6, shape = [%14], strides = [1] : \
                        tile<i32> -> tensor_view<?xi32, strides=[1]>
                    %16 = constant <i32: 0> : tile<i32>
                    %17 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                    %18, %19 = load_view_tko weak %17[%16] token = %9 : \
                        partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> tile<1xi1>, token
                    %20 = join_tokens %9, %19 : token
                    %21 = reshape %18 : tile<1xi1> -> tile<i1>
                    %22 = constant <i32: 0> : tile<i32>
                    %23 = make_partition_view %13 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %24, %25 = load_view_tko weak %23[%22] token = %9 : \
                        partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> tile<1xi32>, token
                    %26 = join_tokens %20, %25 : token
                    %27 = reshape %24 : tile<1xi32> -> tile<i32>
                    %29 = if %21 -> (tile<i32>) {
                      %28 = negi %27 {overflow = 0} : tile<i32>
                      yield %28 : tile<i32>
                    } else {
                      yield %27 : tile<i32>
                    }
                    %30 = constant <i32: 0> : tile<i32>
                    %31 = reshape %29 : tile<i32> -> tile<1xi32>
                    %32 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %33 = store_view_tko weak %31, %32[%30] token = %26 : \
                        tile<1xi32>, partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_condition_dimension_and_reference_outputs() {
        // A condition can return dimension values and pass unchanged reference views through statically, while two
        // branches that select different reference windows or use a batched predicate are rejected.
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(8usize)]).unwrap(),
            vec![
                (ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let body_types = call.body_input_types();
        let reference_type = body_types[1].clone();
        let coordinate_type = body_types[2].clone();
        let build_branch = |write_constant: i64| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let destination = branch.add_input(reference_type.clone());
            let coordinate = branch.add_input(coordinate_type.clone());
            let constant = branch.add_constant(ArrayIrValue::Array(Array::scalar(write_constant).unwrap()));
            branch
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![destination, constant], None)
                .unwrap();
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![coordinate, destination],
                    vec![Placeholder; 2],
                    vec![Placeholder; 2],
                )
                .unwrap()
        };
        let then_branch = build_branch(10);
        let else_branch = build_branch(20);
        let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = body_types.into_iter().map(|r#type| entry.add_input(r#type)).collect::<Vec<_>>();
        let predicate = entry.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
        let then_id = entry.import_region(then_branch.entry_region_ref());
        let else_id = entry.import_region(else_branch.entry_region_ref());
        let conditioned = entry
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![then_id, else_id],
                vec![predicate, inputs[1], inputs[2]],
                None,
            )
            .unwrap()
            .to_vec();
        let scalar = entry
            .add_instruction(
                ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                vec![],
                vec![conditioned[0]],
                None,
            )
            .unwrap()[0];
        entry
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![conditioned[1], scalar], None)
            .unwrap();
        let definition =
            KernelDefinition::new(call, entry.build(vec![], vec![Placeholder; 3], vec![]).unwrap()).unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i64>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = make_tensor_view %0, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xi1, strides=[1]>
                    %9 = assume bounded<0, ?>, %4 : tile<i32>
                    %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %11 = constant <i32: 8> : tile<i32>
                    %12 = constant <i32: 0> : tile<i32>
                    %13 = constant <i32: 1> : tile<i32>
                    %14 = constant <i32: 0> : tile<i32>
                    %15 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                    %16 = constant <i32: 0> : tile<i32>
                    %17 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %40, %41 = for %18 in (%12 to %11, step %13) : \
                        tile<i32> iter_values(%19 = %6, %20 = %6) -> (token, token) {
                      %21 = exti %18 signed : tile<i32> -> tile<i64>
                      %22, %23 = load_view_tko weak %15[%14] token = %20 : \
                          partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> tile<1xi1>, token
                      %24 = join_tokens %19, %23 : token
                      %25 = reshape %22 : tile<1xi1> -> tile<i1>
                      %36, %37 = if %25 -> (tile<i64>, token) {
                        %26 = constant <i64: 10> : tile<i64>
                        %27 = constant <i32: 0> : tile<i32>
                        %28 = reshape %26 : tile<i64> -> tile<1xi64>
                        %29 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %30 = store_view_tko weak %28, %29[%27] token = %24 : \
                            tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                        yield %21, %30 : tile<i64>, token
                      } else {
                        %31 = constant <i64: 20> : tile<i64>
                        %32 = constant <i32: 0> : tile<i32>
                        %33 = reshape %31 : tile<i64> -> tile<1xi64>
                        %34 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %35 = store_view_tko weak %33, %34[%32] token = %24 : \
                            tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                        yield %21, %35 : tile<i64>, token
                      }
                      %38 = reshape %36 : tile<i64> -> tile<1xi64>
                      %39 = store_view_tko weak %38, %17[%16] token = %37 : \
                          tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                      continue %39, %39 : token, token
                    }
                    return
                  }
                }
            "},
        );

        let empty_definition = empty_grid_kernel(vec![]);
        let empty_kernel = empty_definition.verify().unwrap();
        let select_branch = |index: usize| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let first = branch.add_input(reference_type.clone());
            let second = branch.add_input(reference_type.clone());
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![if index == 0 { first } else { second }],
                    vec![Placeholder; 2],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let first_branch = select_branch(0);
        let second_branch = select_branch(1);
        let mut mismatched = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let predicate = mismatched.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)));
        let first = mismatched.add_input(reference_type.clone());
        let second = mismatched.add_input(reference_type);
        let first_id = mismatched.import_region(first_branch.entry_region_ref());
        let second_id = mismatched.import_region(second_branch.entry_region_ref());
        let selected = mismatched
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![first_id, second_id],
                vec![predicate, first, second],
                None,
            )
            .unwrap()[0];
        let mismatched = mismatched
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![selected],
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();
        let reference_window = |parameter: usize| Value::Reference {
            parameter,
            starts: vec![],
            shape: vec![],
            limits: vec![],
            axes: vec![],
            fixed: vec![],
            validity: vec![],
        };
        assert!(matches!(
            empty_lowering(10).region(
                ScalarFacts::new(mismatched.entry_region_ref()),
                &[Value::Expression(Expression::TRUE), reference_window(0), reference_window(1)],
                &empty_kernel,
                None,
            ),
            Err(Error::Unsupported { operation: "condition", reason })
                if reason == "branch reference outputs must denote the same window",
        ));

        let empty_branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let mut batched = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let batched_predicate = batched.add_input(ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, [2])));
        let then_empty = batched.import_region(empty_branch.entry_region_ref());
        let else_empty = batched.import_region(empty_branch.entry_region_ref());
        batched.add_instruction_unchecked(Instruction::new(
            KernelOperation::Portable(ArrayIrOperation::Condition(ConditionOperation::new())),
            vec![batched_predicate],
            vec![],
            vec![then_empty, else_empty],
        ));
        let batched = batched
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();
        assert!(matches!(
            empty_lowering(10).region(
                ScalarFacts::new(batched.entry_region_ref()),
                &[Value::Expression(Expression::TRUE)],
                &empty_kernel,
                None,
            ),
            Err(Error::Unsupported { operation: "condition", reason })
                if reason == "batched predicates require per item masking",
        ));
    }

    #[test]
    fn test_lower_while() {
        // Three iterations multiply the carried value by the scale and add the offset, which becomes one fused
        // operation, then store the result and carry what a load of it returns. The offset and the scale are
        // read once before the loop, and the loop carries the value and both memory tokens.
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let parameters = vec![
            whole(&r#type, KernelParameterAccess::ReadOnly),
            whole(&r#type, KernelParameterAccess::ReadOnly),
            whole(&r#type, KernelParameterAccess::ReadWrite),
        ];
        let operation = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let inputs =
                vec![references[2].read()?, references[0].read()?, references[1].read()?, references[2].clone()];
            context.for_loop(0..3, inputs, |_, values: Vec<NestedTracer>| {
                let context = values[0].context();
                let scaled = context
                    .bind(ArrayIrOperation::from(ArrayOperation::Mul(MulOperation::new())), vec![], &values[..2])?
                    .remove(0);
                let updated = context
                    .bind(
                        ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                        vec![],
                        &[scaled, values[2].clone()],
                    )?
                    .remove(0);
                values[3].write(&updated)?;
                Ok(vec![values[3].read()?, values[1].clone(), values[2].clone(), values[3].clone()])
            })?;
            Ok(())
        })
        .unwrap();
        let scale = Array::vector(vec![2f32, 2.0, 0.5, 1.0]).unwrap();
        let offset = Array::vector(vec![1f32, 0.0, 0.0, -1.0]).unwrap();
        let initial = Array::vector(vec![1f32, 3.0, 8.0, 0.0]).unwrap();
        let expected = Array::vector(vec![15f32, 24.0, 1.0, -3.0]).unwrap();
        assert_eq!(definition.interpret(vec![scale, offset, initial], 1), Ok(vec![expected]));
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>) {
                    %9 = make_token : token
                    %10 = assume div_by<4>, %1 : tile<i32>
                    %11 = assume div_by<4>, %4 : tile<i32>
                    %12 = assume div_by<4>, %7 : tile<i32>
                    %13 = assume bounded<0, ?>, %10 : tile<i32>
                    %14 = assume div_by<4>, %13 : tile<i32>
                    %15 = assume bounded<0, ?>, %11 : tile<i32>
                    %16 = assume div_by<4>, %15 : tile<i32>
                    %17 = assume bounded<0, ?>, %12 : tile<i32>
                    %18 = assume div_by<4>, %17 : tile<i32>
                    %19 = constant <i64: 0> : tile<i64>
                    %20 = iota : tile<4xi64>
                    %21 = constant <i64: 0> : tile<i64>
                    %22 = reshape %21 : tile<i64> -> tile<1xi64>
                    %23 = broadcast %22 : tile<1xi64> -> tile<4xi64>
                    %24 = addi %23, %20 : tile<4xi64>
                    %25 = constant <i64: 4> : tile<i64>
                    %26 = reshape %25 : tile<i64> -> tile<1xi64>
                    %27 = broadcast %26 : tile<1xi64> -> tile<4xi64>
                    %28 = cmpi less_than %20, %27, signed : tile<4xi64> -> tile<4xi1>
                    %29 = constant <i64: 0> : tile<i64>
                    %30 = constant <i64: 4> : tile<i64>
                    %31 = addi %29, %30 : tile<i64>
                    %32 = reshape %31 : tile<i64> -> tile<1xi64>
                    %33 = broadcast %32 : tile<1xi64> -> tile<4xi64>
                    %34 = cmpi less_than %24, %33, signed : tile<4xi64> -> tile<4xi1>
                    %35 = andi %28, %34 : tile<4xi1>
                    %36 = exti %18 signed : tile<i32> -> tile<i64>
                    %37 = reshape %36 : tile<i64> -> tile<1xi64>
                    %38 = broadcast %37 : tile<1xi64> -> tile<4xi64>
                    %39 = cmpi less_than %24, %38, unsigned : tile<4xi64> -> tile<4xi1>
                    %40 = reshape %6 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %41 = broadcast %40 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %42 = offset %41, %24 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %43 = andi %39, %35 : tile<4xi1>
                    %44 = constant <f32: 0.0> : tile<f32>
                    %45 = reshape %44 : tile<f32> -> tile<1xf32>
                    %46 = broadcast %45 : tile<1xf32> -> tile<4xf32>
                    %47, %48 = load_ptr_tko weak %42, %43, %46 token=%9 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %49 = join_tokens %9, %48 : token
                    %50 = iota : tile<4xi64>
                    %51 = constant <i64: 0> : tile<i64>
                    %52 = reshape %51 : tile<i64> -> tile<1xi64>
                    %53 = broadcast %52 : tile<1xi64> -> tile<4xi64>
                    %54 = addi %53, %50 : tile<4xi64>
                    %55 = constant <i64: 4> : tile<i64>
                    %56 = reshape %55 : tile<i64> -> tile<1xi64>
                    %57 = broadcast %56 : tile<1xi64> -> tile<4xi64>
                    %58 = cmpi less_than %50, %57, signed : tile<4xi64> -> tile<4xi1>
                    %59 = constant <i64: 0> : tile<i64>
                    %60 = constant <i64: 4> : tile<i64>
                    %61 = addi %59, %60 : tile<i64>
                    %62 = reshape %61 : tile<i64> -> tile<1xi64>
                    %63 = broadcast %62 : tile<1xi64> -> tile<4xi64>
                    %64 = cmpi less_than %54, %63, signed : tile<4xi64> -> tile<4xi1>
                    %65 = andi %58, %64 : tile<4xi1>
                    %66 = exti %14 signed : tile<i32> -> tile<i64>
                    %67 = reshape %66 : tile<i64> -> tile<1xi64>
                    %68 = broadcast %67 : tile<1xi64> -> tile<4xi64>
                    %69 = cmpi less_than %54, %68, unsigned : tile<4xi64> -> tile<4xi1>
                    %70 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %71 = broadcast %70 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %72 = offset %71, %54 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %73 = andi %69, %65 : tile<4xi1>
                    %74 = constant <f32: 0.0> : tile<f32>
                    %75 = reshape %74 : tile<f32> -> tile<1xf32>
                    %76 = broadcast %75 : tile<1xf32> -> tile<4xf32>
                    %77, %78 = load_ptr_tko weak %72, %73, %76 token=%9 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %79 = join_tokens %49, %78 : token
                    %80 = iota : tile<4xi64>
                    %81 = constant <i64: 0> : tile<i64>
                    %82 = reshape %81 : tile<i64> -> tile<1xi64>
                    %83 = broadcast %82 : tile<1xi64> -> tile<4xi64>
                    %84 = addi %83, %80 : tile<4xi64>
                    %85 = constant <i64: 4> : tile<i64>
                    %86 = reshape %85 : tile<i64> -> tile<1xi64>
                    %87 = broadcast %86 : tile<1xi64> -> tile<4xi64>
                    %88 = cmpi less_than %80, %87, signed : tile<4xi64> -> tile<4xi1>
                    %89 = constant <i64: 0> : tile<i64>
                    %90 = constant <i64: 4> : tile<i64>
                    %91 = addi %89, %90 : tile<i64>
                    %92 = reshape %91 : tile<i64> -> tile<1xi64>
                    %93 = broadcast %92 : tile<1xi64> -> tile<4xi64>
                    %94 = cmpi less_than %84, %93, signed : tile<4xi64> -> tile<4xi1>
                    %95 = andi %88, %94 : tile<4xi1>
                    %96 = exti %16 signed : tile<i32> -> tile<i64>
                    %97 = reshape %96 : tile<i64> -> tile<1xi64>
                    %98 = broadcast %97 : tile<1xi64> -> tile<4xi64>
                    %99 = cmpi less_than %84, %98, unsigned : tile<4xi64> -> tile<4xi1>
                    %100 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %101 = broadcast %100 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %102 = offset %101, %84 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %103 = andi %99, %95 : tile<4xi1>
                    %104 = constant <f32: 0.0> : tile<f32>
                    %105 = reshape %104 : tile<f32> -> tile<1xf32>
                    %106 = broadcast %105 : tile<1xf32> -> tile<4xf32>
                    %107, %108 = load_ptr_tko weak %102, %103, %106 token=%9 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %109 = join_tokens %79, %108 : token
                    %110 = constant <i1: 1> : tile<i1>
                    %111 = constant <i32: 3> : tile<i32>
                    %112 = constant <i32: 0> : tile<i32>
                    %113 = constant <i32: 1> : tile<i32>
                    %192, %193, %194, %195, %196, %197 = for %114 in (%112 to %111, step %113) : \
                        tile<i32> iter_values(%115 = %19, %116 = %47, %117 = %77, %118 = %107, %119 = %110, \
                        %120 = %109) -> (tile<i64>, tile<4xf32>, tile<4xf32>, tile<4xf32>, tile<i1>, token) {
                      %186, %187, %188, %189, %190, %191 = if %119 -> \
                          (tile<i64>, tile<4xf32>, tile<4xf32>, tile<4xf32>, tile<i1>, token) {
                        %121 = constant <i64: 3> : tile<i64>
                        %122 = cmpi less_than %115, %121, signed : tile<i64> -> tile<i1>
                        %181, %182, %183, %184, %185 = if %122 -> \
                            (tile<i64>, tile<4xf32>, tile<4xf32>, tile<4xf32>, token) {
                          %123 = constant <i64: 1> : tile<i64>
                          %124 = fma %116, %117, %118 : tile<4xf32>
                          %125 = iota : tile<4xi64>
                          %126 = constant <i64: 0> : tile<i64>
                          %127 = reshape %126 : tile<i64> -> tile<1xi64>
                          %128 = broadcast %127 : tile<1xi64> -> tile<4xi64>
                          %129 = addi %128, %125 : tile<4xi64>
                          %130 = constant <i64: 4> : tile<i64>
                          %131 = reshape %130 : tile<i64> -> tile<1xi64>
                          %132 = broadcast %131 : tile<1xi64> -> tile<4xi64>
                          %133 = cmpi less_than %125, %132, signed : tile<4xi64> -> tile<4xi1>
                          %134 = constant <i64: 0> : tile<i64>
                          %135 = constant <i64: 4> : tile<i64>
                          %136 = addi %134, %135 : tile<i64>
                          %137 = reshape %136 : tile<i64> -> tile<1xi64>
                          %138 = broadcast %137 : tile<1xi64> -> tile<4xi64>
                          %139 = cmpi less_than %129, %138, signed : tile<4xi64> -> tile<4xi1>
                          %140 = andi %133, %139 : tile<4xi1>
                          %141 = exti %18 signed : tile<i32> -> tile<i64>
                          %142 = reshape %141 : tile<i64> -> tile<1xi64>
                          %143 = broadcast %142 : tile<1xi64> -> tile<4xi64>
                          %144 = cmpi less_than %129, %143, unsigned : tile<4xi64> -> tile<4xi1>
                          %145 = reshape %6 : tile<ptr<f32>> -> tile<1xptr<f32>>
                          %146 = broadcast %145 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                          %147 = offset %146, %129 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                          %148 = andi %144, %140 : tile<4xi1>
                          %149 = store_ptr_tko weak %147, %124, %148 token=%120 : \
                              tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                          %150 = iota : tile<4xi64>
                          %151 = constant <i64: 0> : tile<i64>
                          %152 = reshape %151 : tile<i64> -> tile<1xi64>
                          %153 = broadcast %152 : tile<1xi64> -> tile<4xi64>
                          %154 = addi %153, %150 : tile<4xi64>
                          %155 = constant <i64: 4> : tile<i64>
                          %156 = reshape %155 : tile<i64> -> tile<1xi64>
                          %157 = broadcast %156 : tile<1xi64> -> tile<4xi64>
                          %158 = cmpi less_than %150, %157, signed : tile<4xi64> -> tile<4xi1>
                          %159 = constant <i64: 0> : tile<i64>
                          %160 = constant <i64: 4> : tile<i64>
                          %161 = addi %159, %160 : tile<i64>
                          %162 = reshape %161 : tile<i64> -> tile<1xi64>
                          %163 = broadcast %162 : tile<1xi64> -> tile<4xi64>
                          %164 = cmpi less_than %154, %163, signed : tile<4xi64> -> tile<4xi1>
                          %165 = andi %158, %164 : tile<4xi1>
                          %166 = exti %18 signed : tile<i32> -> tile<i64>
                          %167 = reshape %166 : tile<i64> -> tile<1xi64>
                          %168 = broadcast %167 : tile<1xi64> -> tile<4xi64>
                          %169 = cmpi less_than %154, %168, unsigned : tile<4xi64> -> tile<4xi1>
                          %170 = reshape %6 : tile<ptr<f32>> -> tile<1xptr<f32>>
                          %171 = broadcast %170 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                          %172 = offset %171, %154 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                          %173 = andi %169, %165 : tile<4xi1>
                          %174 = constant <f32: 0.0> : tile<f32>
                          %175 = reshape %174 : tile<f32> -> tile<1xf32>
                          %176 = broadcast %175 : tile<1xf32> -> tile<4xf32>
                          %177, %178 = load_ptr_tko weak %172, %173, %176 token=%149 : \
                              tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                          %179 = join_tokens %149, %178 : token
                          %180 = addi %115, %123 : tile<i64>
                          yield %180, %177, %117, %118, %179 : tile<i64>, tile<4xf32>, tile<4xf32>, tile<4xf32>, token
                        } else {
                          yield %115, %116, %117, %118, %120 : tile<i64>, tile<4xf32>, tile<4xf32>, tile<4xf32>, token
                        }
                        yield %181, %182, %183, %184, %122, %185 : \
                            tile<i64>, tile<4xf32>, tile<4xf32>, tile<4xf32>, tile<i1>, token
                      } else {
                        yield %115, %116, %117, %118, %119, %120 : \
                            tile<i64>, tile<4xf32>, tile<4xf32>, tile<4xf32>, tile<i1>, token
                      }
                      continue %186, %187, %188, %189, %190, %191 : \
                          tile<i64>, tile<4xf32>, tile<4xf32>, tile<4xf32>, tile<i1>, token
                    }
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_empty_while_body() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let reference_type = call.body_input_types()[0].clone();
        let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = condition.add_input(reference_type.clone());
        let predicate =
            condition.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap()[0];
        let condition = condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![predicate],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = body.add_input(reference_type.clone());
        let body = body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![reference],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = entry.add_input(reference_type);
        let condition = entry.import_region(condition.entry_region_ref());
        let body = entry.import_region(body.entry_region_ref());
        entry
            .add_instruction(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(1).unwrap()),
                vec![condition, body],
                vec![reference],
                None,
            )
            .unwrap();
        let entry = entry.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call, entry).unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>) {
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_batched_while_predicate() {
        let r#type = ArrayType::new_static(DataType::Boolean, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let mut identity = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let value = identity.add_input(ArrayIrType::Array(r#type));
        let identity = identity
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![value],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| entry.add_input(r#type)).collect::<Vec<_>>();
        let value = entry.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
        let condition = entry.import_region(identity.entry_region_ref());
        let body = entry.import_region(identity.entry_region_ref());
        let result = entry
            .add_instruction(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(1).unwrap()),
                vec![condition, body],
                vec![value],
                None,
            )
            .unwrap()[0];
        entry
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], result], None)
            .unwrap();
        let definition =
            KernelDefinition::new(call, entry.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        assert_eq!(rejection(&definition), ("while", "batched predicates require per item masking".to_owned()));

        let empty_definition = empty_grid_kernel(vec![]);
        let empty_kernel = empty_definition.verify().unwrap();
        let scalar_boolean = ArrayIrType::Array(ArrayType::scalar(DataType::Boolean));
        let mut condition_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let predicate = condition_builder.add_input(scalar_boolean.clone());
        let scalar_condition = condition_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![predicate],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let build_while = |while_operation: WhileOperation<ArrayIrType>| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_input(scalar_boolean.clone());
            let condition_id = builder.import_region(scalar_condition.entry_region_ref());
            let body_id = builder.import_region(scalar_condition.entry_region_ref());
            let output = builder
                .add_instruction(
                    ArrayIrOperation::While(while_operation),
                    vec![condition_id, body_id],
                    vec![input],
                    None,
                )
                .unwrap()[0];
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let unbounded = build_while(WhileOperation::new());
        assert!(matches!(
            empty_lowering(10).region(
                ScalarFacts::new(unbounded.entry_region_ref()),
                &[Value::Expression(Expression::TRUE)],
                &empty_kernel,
                None,
            ),
            Err(Error::Unsupported { operation: "while", reason }) if reason == "a finite iteration bound is required",
        ));

        let oversized_bound = build_while(WhileOperation::new().with_iteration_bound(i32::MAX as usize + 1).unwrap());
        assert!(matches!(
            empty_lowering(10).region(
                ScalarFacts::new(oversized_bound.entry_region_ref()),
                &[Value::Expression(Expression::TRUE)],
                &empty_kernel,
                None,
            ),
            Err(Error::Unsupported { operation: "while", reason })
                if reason == "iteration bound exceeds signed 32-bit indexing",
        ));

        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let mut carry_condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        carry_condition.add_input(reference_type.clone());
        carry_condition.add_input(reference_type.clone());
        let always_true = carry_condition.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let carry_condition = carry_condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![always_true],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let mut swapped_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let first = swapped_body.add_input(reference_type.clone());
        let second = swapped_body.add_input(reference_type.clone());
        let swapped_body = swapped_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![second, first],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();
        let mut mismatched_while = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let first = mismatched_while.add_input(reference_type.clone());
        let second = mismatched_while.add_input(reference_type);
        let condition_id = mismatched_while.import_region(carry_condition.entry_region_ref());
        let body_id = mismatched_while.import_region(swapped_body.entry_region_ref());
        mismatched_while
            .add_instruction(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(1).unwrap()),
                vec![condition_id, body_id],
                vec![first, second],
                None,
            )
            .unwrap();
        let mismatched_while = mismatched_while
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let reference_window = |parameter: usize| Value::Reference {
            parameter,
            starts: vec![],
            shape: vec![],
            limits: vec![],
            axes: vec![],
            fixed: vec![],
            validity: vec![],
        };
        assert!(matches!(
            empty_lowering(10).region(
                ScalarFacts::new(mismatched_while.entry_region_ref()),
                &[reference_window(0), reference_window(1)],
                &empty_kernel,
                None,
            ),
            Err(Error::Unsupported { operation: "while", reason })
                if reason == "loop-carried reference windows must remain unchanged",
        ));
    }

    #[test]
    fn test_lower_assertions() {
        // Runtime assertions have no native failure channel, so admission rejects both assertion carriers regardless
        // of whether the condition is statically true or false.
        let reason = "runtime assertions require native failure propagation".to_owned();
        for operation in [
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(AssertOperation::new("check")))),
            KernelOperation::Portable(ArrayIrOperation::Assert(AssertOperation::new("check"))),
        ] {
            assert_eq!(rejection(&assertion_definition(operation.clone(), true)), ("assert", reason.clone()));
            assert_eq!(rejection(&assertion_definition(operation, false)), ("assert", reason.clone()));
        }
    }

    #[test]
    fn test_lower_private_scratch() {
        let vector = ArrayType::new_static(DataType::F32, [67]);
        let parameters =
            vec![whole(&vector, KernelParameterAccess::ReadOnly), whole(&vector, KernelParameterAccess::WriteOnly)];
        let call = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let direct =
            KernelDefinition::trace(call.clone(), |(references, _)| references[1].write(&references[0].read()?))
                .unwrap();
        let synchronous = KernelDefinition::trace(call.clone(), |(references, _)| {
            let slot = references[0].context().scratch::<f32>([67], 4)?;
            slot.write(&references[0].read()?)?;
            references[1].write(&slot.read()?)
        })
        .unwrap();
        let waited = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let slot = context.scratch::<f32>([67], 16)?;
            let token = context.async_copy(&references[0], &slot)?;
            context.wait(&token)?;
            references[1].write(&slot.read()?)
        })
        .unwrap();
        // Both promoted slots disappear, leaving exactly the direct load and store with 61 masked padding lanes.
        let expected = lowered(&direct);
        let input = Array::vector((0..67).map(|index| index as f32 - 32.0).collect()).unwrap();
        for definition in [&synchronous, &waited] {
            assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input.clone()]));
            let actual = lowered(definition);
            assert_eq!(actual.text(), expected.text());
            assert_eq!(actual.bytecode(), expected.bytecode());
        }

        let mutable = waited.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        assert_eq!(
            rejection(&mutable),
            ("scratch", "scratch requires whole private accesses in the entry region".to_owned()),
        );
    }

    #[test]
    fn test_lower_private_scratch_snapshots() {
        let vector = ArrayType::new_static(DataType::F32, [67]);
        let parameters = vec![
            whole(&vector, KernelParameterAccess::ReadOnly),
            whole(&vector, KernelParameterAccess::ReadOnly),
            whole(&vector, KernelParameterAccess::WriteOnly),
            whole(&vector, KernelParameterAccess::WriteOnly),
        ];
        let call = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let direct = KernelDefinition::trace(call.clone(), |(references, _)| {
            let first = references[0].read()?;
            let second = references[1].read()?;
            references[2].write(&first)?;
            references[3].write(&second)
        })
        .unwrap();
        let waited = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let first = context.scratch::<f32>([67], 16)?;
            let second = context.scratch::<f32>([67], 16)?;
            // Wait in reverse order. Loads must still occur in issue order and preserve the snapshot across reuse.
            let first_token = context.async_copy(&references[0], &first)?;
            let second_token = context.async_copy(&references[1], &second)?;
            context.wait(&second_token)?;
            context.wait(&first_token)?;
            let snapshot = first.read()?;
            first.write(&second.read()?)?;
            references[2].write(&snapshot)?;
            references[3].write(&first.read()?)
        })
        .unwrap();
        let inputs = vec![Array::vector(vec![2.0f32; 67]).unwrap(), Array::vector(vec![-3.0f32; 67]).unwrap()];
        assert_eq!(waited.interpret(inputs.clone(), 1), Ok(inputs));
        assert_eq!(lowered(&waited).text(), lowered(&direct).text());
    }

    #[test]
    fn test_lower_private_scratch_limits() {
        let scalar = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![]).unwrap(),
            vec![whole(&scalar, KernelParameterAccess::ReadOnly)],
            vec![],
        )
        .unwrap();
        let allocate = |size, alignment| {
            KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let slot = context.scratch::<f32>([size], alignment)?;
                slot.write(&context.zeros::<f32>([size])?)
            })
            .unwrap()
        };
        let integer = KernelDefinition::trace(call.clone(), |(references, _)| {
            let context = references[0].context();
            let slot = context.scratch::<i32>([4], 4)?;
            slot.write(&context.zeros::<i32>([4])?)
        })
        .unwrap();
        for definition in [integer, allocate(4, 32)] {
            assert_eq!(
                rejection(&definition),
                (
                    "scratch",
                    "scratch requires dense unsharded row-major F32 device arrays with alignment at most 16".into()
                ),
            );
        }
        assert_eq!(
            rejection(&allocate(1_048_577, 4)),
            ("scratch", "tile exceeds rank 4 or 1048576 physical elements".to_owned()),
        );
    }

    #[test]
    fn test_lower_tile_load() {
        // A masked window at element 3 of a four-element source gathers its valid element and takes the padding value
        // for the element beyond the source view.
        let definition = tile_load_definition(BoundaryPolicy::Masked, 3, vec![]);
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<4>, %1 : tile<i32>
                    %8 = assume div_by<2>, %4 : tile<i32>
                    %9 = assume bounded<0, ?>, %7 : tile<i32>
                    %10 = assume div_by<4>, %9 : tile<i32>
                    %11 = assume bounded<0, ?>, %8 : tile<i32>
                    %12 = assume div_by<2>, %11 : tile<i32>
                    %13 = constant <i32: -1082130432> : tile<i32>
                    %14 = bitcast %13 : tile<i32> -> tile<f32>
                    %15 = iota : tile<2xi64>
                    %16 = constant <i64: 0> : tile<i64>
                    %17 = constant <i64: 3> : tile<i64>
                    %18 = addi %16, %17 : tile<i64>
                    %19 = reshape %18 : tile<i64> -> tile<1xi64>
                    %20 = broadcast %19 : tile<1xi64> -> tile<2xi64>
                    %21 = addi %20, %15 : tile<2xi64>
                    %22 = constant <i64: 2> : tile<i64>
                    %23 = reshape %22 : tile<i64> -> tile<1xi64>
                    %24 = broadcast %23 : tile<1xi64> -> tile<2xi64>
                    %25 = cmpi less_than %15, %24, signed : tile<2xi64> -> tile<2xi1>
                    %26 = constant <i64: 0> : tile<i64>
                    %27 = constant <i64: 4> : tile<i64>
                    %28 = addi %26, %27 : tile<i64>
                    %29 = reshape %28 : tile<i64> -> tile<1xi64>
                    %30 = broadcast %29 : tile<1xi64> -> tile<2xi64>
                    %31 = cmpi less_than %21, %30, signed : tile<2xi64> -> tile<2xi1>
                    %32 = andi %25, %31 : tile<2xi1>
                    %33 = exti %10 signed : tile<i32> -> tile<i64>
                    %34 = reshape %33 : tile<i64> -> tile<1xi64>
                    %35 = broadcast %34 : tile<1xi64> -> tile<2xi64>
                    %36 = cmpi less_than %21, %35, unsigned : tile<2xi64> -> tile<2xi1>
                    %37 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %38 = broadcast %37 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %39 = offset %38, %21 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %40 = andi %36, %32 : tile<2xi1>
                    %41 = reshape %14 : tile<f32> -> tile<1xf32>
                    %42 = broadcast %41 : tile<1xf32> -> tile<2xf32>
                    %43, %44 = load_ptr_tko weak %39, %40, %42 token=%6 : \
                        tile<2xptr<f32>>, tile<2xi1>, tile<2xf32> -> tile<2xf32>, token
                    %45 = join_tokens %6, %44 : token
                    %46 = iota : tile<2xi64>
                    %47 = constant <i64: 0> : tile<i64>
                    %48 = reshape %47 : tile<i64> -> tile<1xi64>
                    %49 = broadcast %48 : tile<1xi64> -> tile<2xi64>
                    %50 = addi %49, %46 : tile<2xi64>
                    %51 = constant <i64: 2> : tile<i64>
                    %52 = reshape %51 : tile<i64> -> tile<1xi64>
                    %53 = broadcast %52 : tile<1xi64> -> tile<2xi64>
                    %54 = cmpi less_than %46, %53, signed : tile<2xi64> -> tile<2xi1>
                    %55 = constant <i64: 0> : tile<i64>
                    %56 = constant <i64: 2> : tile<i64>
                    %57 = addi %55, %56 : tile<i64>
                    %58 = reshape %57 : tile<i64> -> tile<1xi64>
                    %59 = broadcast %58 : tile<1xi64> -> tile<2xi64>
                    %60 = cmpi less_than %50, %59, signed : tile<2xi64> -> tile<2xi1>
                    %61 = andi %54, %60 : tile<2xi1>
                    %62 = exti %12 signed : tile<i32> -> tile<i64>
                    %63 = reshape %62 : tile<i64> -> tile<1xi64>
                    %64 = broadcast %63 : tile<1xi64> -> tile<2xi64>
                    %65 = cmpi less_than %50, %64, unsigned : tile<2xi64> -> tile<2xi1>
                    %66 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %67 = broadcast %66 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %68 = offset %67, %50 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %69 = andi %65, %61 : tile<2xi1>
                    %70 = store_ptr_tko weak %68, %43, %69 token=%45 : \
                        tile<2xptr<f32>>, tile<2xf32>, tile<2xi1> -> token
                    return
                  }
                }
            "},
        );

        // Admission rejects every in-bounds load whose start bounds do not prove the window valid.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 3, vec![]);
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_lower_tile_load_boundaries() {
        // An in-bounds load whose start bounds prove a wholly valid window lowers like the masked load of that window.
        assert_eq!(
            lowered(&tile_load_definition(BoundaryPolicy::InBounds, 2, vec![])).text(),
            lowered(&tile_load_definition(BoundaryPolicy::Masked, 2, vec![])).text(),
        );

        // Bounds apply to the selected view of extent 3 rather than to the whole source, so the window at element 2 of
        // that view is rejected even though it lies inside the source.
        let slice = || vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] }];
        assert_eq!(
            lowered(&tile_load_definition(BoundaryPolicy::InBounds, 1, slice())).text(),
            lowered(&tile_load_definition(BoundaryPolicy::Masked, 1, slice())).text(),
        );
        assert_eq!(
            rejection(&tile_load_definition(BoundaryPolicy::InBounds, 2, slice())),
            (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()),
        );

        // A masked window that starts beyond the view consists entirely of padding.
        assert_eq!(
            lowered(&tile_load_definition(BoundaryPolicy::Masked, 4, vec![])).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<4>, %1 : tile<i32>
                    %8 = assume div_by<2>, %4 : tile<i32>
                    %9 = assume bounded<0, ?>, %7 : tile<i32>
                    %10 = assume div_by<4>, %9 : tile<i32>
                    %11 = assume bounded<0, ?>, %8 : tile<i32>
                    %12 = assume div_by<2>, %11 : tile<i32>
                    %13 = constant <i32: -1082130432> : tile<i32>
                    %14 = bitcast %13 : tile<i32> -> tile<f32>
                    %15 = iota : tile<2xi64>
                    %16 = constant <i64: 0> : tile<i64>
                    %17 = constant <i64: 4> : tile<i64>
                    %18 = addi %16, %17 : tile<i64>
                    %19 = reshape %18 : tile<i64> -> tile<1xi64>
                    %20 = broadcast %19 : tile<1xi64> -> tile<2xi64>
                    %21 = addi %20, %15 : tile<2xi64>
                    %22 = constant <i64: 2> : tile<i64>
                    %23 = reshape %22 : tile<i64> -> tile<1xi64>
                    %24 = broadcast %23 : tile<1xi64> -> tile<2xi64>
                    %25 = cmpi less_than %15, %24, signed : tile<2xi64> -> tile<2xi1>
                    %26 = constant <i64: 0> : tile<i64>
                    %27 = constant <i64: 4> : tile<i64>
                    %28 = addi %26, %27 : tile<i64>
                    %29 = reshape %28 : tile<i64> -> tile<1xi64>
                    %30 = broadcast %29 : tile<1xi64> -> tile<2xi64>
                    %31 = cmpi less_than %21, %30, signed : tile<2xi64> -> tile<2xi1>
                    %32 = andi %25, %31 : tile<2xi1>
                    %33 = exti %10 signed : tile<i32> -> tile<i64>
                    %34 = reshape %33 : tile<i64> -> tile<1xi64>
                    %35 = broadcast %34 : tile<1xi64> -> tile<2xi64>
                    %36 = cmpi less_than %21, %35, unsigned : tile<2xi64> -> tile<2xi1>
                    %37 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %38 = broadcast %37 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %39 = offset %38, %21 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %40 = andi %36, %32 : tile<2xi1>
                    %41 = reshape %14 : tile<f32> -> tile<1xf32>
                    %42 = broadcast %41 : tile<1xf32> -> tile<2xf32>
                    %43, %44 = load_ptr_tko weak %39, %40, %42 token=%6 : \
                        tile<2xptr<f32>>, tile<2xi1>, tile<2xf32> -> tile<2xf32>, token
                    %45 = join_tokens %6, %44 : token
                    %46 = iota : tile<2xi64>
                    %47 = constant <i64: 0> : tile<i64>
                    %48 = reshape %47 : tile<i64> -> tile<1xi64>
                    %49 = broadcast %48 : tile<1xi64> -> tile<2xi64>
                    %50 = addi %49, %46 : tile<2xi64>
                    %51 = constant <i64: 2> : tile<i64>
                    %52 = reshape %51 : tile<i64> -> tile<1xi64>
                    %53 = broadcast %52 : tile<1xi64> -> tile<2xi64>
                    %54 = cmpi less_than %46, %53, signed : tile<2xi64> -> tile<2xi1>
                    %55 = constant <i64: 0> : tile<i64>
                    %56 = constant <i64: 2> : tile<i64>
                    %57 = addi %55, %56 : tile<i64>
                    %58 = reshape %57 : tile<i64> -> tile<1xi64>
                    %59 = broadcast %58 : tile<1xi64> -> tile<2xi64>
                    %60 = cmpi less_than %50, %59, signed : tile<2xi64> -> tile<2xi1>
                    %61 = andi %54, %60 : tile<2xi1>
                    %62 = exti %12 signed : tile<i32> -> tile<i64>
                    %63 = reshape %62 : tile<i64> -> tile<1xi64>
                    %64 = broadcast %63 : tile<1xi64> -> tile<2xi64>
                    %65 = cmpi less_than %50, %64, unsigned : tile<2xi64> -> tile<2xi1>
                    %66 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %67 = broadcast %66 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %68 = offset %67, %50 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %69 = andi %65, %61 : tile<2xi1>
                    %70 = store_ptr_tko weak %68, %43, %69 token=%45 : \
                        tile<2xptr<f32>>, tile<2xf32>, tile<2xi1> -> token
                    return
                  }
                }
            "},
        );

        // A window limit beyond the canonical dimension width would overflow 64-bit window arithmetic, so admission
        // rejects it even for a masked load.
        assert_eq!(
            rejection(&tile_load_definition(BoundaryPolicy::Masked, MAX_DIMENSION_EXTENT - 1, vec![])),
            (
                TILE_LOAD_OPERATION_NAME,
                "tile load start bounds must prove that the window limit fits the canonical dimension width".to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_tile_load_unreachable() {
        // Admission cannot tell whether an in-bounds load runs, so it rejects the load even in an empty grid or an
        // untaken branch.
        let source = ArrayType::new_static(DataType::F32, [4]);
        let empty_grid = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(0usize)]).unwrap(),
            vec![
                (source.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::Masked,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        let untaken_branch = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let load = |builder: &mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation>, source| {
            let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()));
            let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
            let operation = TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
            builder.add_instruction(operation, vec![], vec![source, start, other], None).unwrap()[0]
        };

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = empty_grid
            .body_input_types()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        let tile = load(&mut builder, inputs[0]);
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        let empty_grid =
            KernelDefinition::new(empty_grid, builder.build(vec![], vec![Placeholder; 3], vec![]).unwrap()).unwrap();
        assert_eq!(rejection(&empty_grid), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));

        let mut taken = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = taken.add_input(untaken_branch.parameters()[0].body_type());
        let tile = load(&mut taken, reference);
        let taken = taken
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![tile],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut padding = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        padding.add_input(untaken_branch.parameters()[0].body_type());
        let fill = padding.add_constant(ArrayIrValue::Array(Array::vector(vec![-1f32, -1.0]).unwrap()));
        let padding = padding
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![fill],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = untaken_branch
            .body_input_types()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
        let taken = builder.import_region(taken.entry_region_ref());
        let padding = builder.import_region(padding.entry_region_ref());
        let tile = builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![taken, padding],
                vec![predicate, inputs[0]],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        let untaken_branch =
            KernelDefinition::new(untaken_branch, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap())
                .unwrap();
        assert_eq!(rejection(&untaken_branch), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_lower_tile_store() {
        let in_bounds_reason =
            "in-bounds tile stores require start bounds that prove the window lies inside the destination view";
        assert_eq!(
            lowered(&tile_store_definition(BoundaryPolicy::Masked, 3, vec![])).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume div_by<4>, %1 : tile<i32>
                    %5 = assume bounded<0, ?>, %4 : tile<i32>
                    %6 = assume div_by<4>, %5 : tile<i32>
                    %7 = constant <i32: 7> : tile<i32>
                    %8 = reshape %7 : tile<i32> -> tile<1xi32>
                    %9 = broadcast %8 : tile<1xi32> -> tile<2xi32>
                    %10 = iota : tile<2xi64>
                    %11 = constant <i64: 0> : tile<i64>
                    %12 = constant <i64: 3> : tile<i64>
                    %13 = addi %11, %12 : tile<i64>
                    %14 = reshape %13 : tile<i64> -> tile<1xi64>
                    %15 = broadcast %14 : tile<1xi64> -> tile<2xi64>
                    %16 = addi %15, %10 : tile<2xi64>
                    %17 = constant <i64: 2> : tile<i64>
                    %18 = reshape %17 : tile<i64> -> tile<1xi64>
                    %19 = broadcast %18 : tile<1xi64> -> tile<2xi64>
                    %20 = cmpi less_than %10, %19, signed : tile<2xi64> -> tile<2xi1>
                    %21 = constant <i64: 0> : tile<i64>
                    %22 = constant <i64: 4> : tile<i64>
                    %23 = addi %21, %22 : tile<i64>
                    %24 = reshape %23 : tile<i64> -> tile<1xi64>
                    %25 = broadcast %24 : tile<1xi64> -> tile<2xi64>
                    %26 = cmpi less_than %16, %25, signed : tile<2xi64> -> tile<2xi1>
                    %27 = andi %20, %26 : tile<2xi1>
                    %28 = exti %6 signed : tile<i32> -> tile<i64>
                    %29 = reshape %28 : tile<i64> -> tile<1xi64>
                    %30 = broadcast %29 : tile<1xi64> -> tile<2xi64>
                    %31 = cmpi less_than %16, %30, unsigned : tile<2xi64> -> tile<2xi1>
                    %32 = reshape %0 : tile<ptr<i32>> -> tile<1xptr<i32>>
                    %33 = broadcast %32 : tile<1xptr<i32>> -> tile<2xptr<i32>>
                    %34 = offset %33, %16 : tile<2xptr<i32>>, tile<2xi64> -> tile<2xptr<i32>>
                    %35 = andi %31, %27 : tile<2xi1>
                    %36 = store_ptr_tko weak %34, %9, %35 token=%3 : tile<2xptr<i32>>, tile<2xi32>, tile<2xi1> -> token
                    return
                  }
                }
            "},
        );
        assert_eq!(
            lowered(&tile_store_definition(BoundaryPolicy::InBounds, 2, vec![])).text(),
            lowered(&tile_store_definition(BoundaryPolicy::Masked, 2, vec![])).text(),
        );
        let slice = || vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] }];
        assert_eq!(
            lowered(&tile_store_definition(BoundaryPolicy::InBounds, 1, slice())).text(),
            lowered(&tile_store_definition(BoundaryPolicy::Masked, 1, slice())).text(),
        );
        assert_eq!(
            rejection(&tile_store_definition(BoundaryPolicy::InBounds, 3, vec![])),
            (TILE_STORE_OPERATION_NAME, in_bounds_reason.to_owned()),
        );
        assert_eq!(
            rejection(&tile_store_definition(BoundaryPolicy::InBounds, 2, slice())),
            (TILE_STORE_OPERATION_NAME, in_bounds_reason.to_owned()),
        );
        assert_eq!(
            rejection(&tile_store_definition(BoundaryPolicy::Masked, MAX_DIMENSION_EXTENT - 1, vec![])),
            (
                TILE_STORE_OPERATION_NAME,
                "tile store start bounds must prove that the window limit fits the canonical dimension width"
                    .to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_masked_load() {
        // The masked window limits clip to the array, so the padding element of the second window and the physical
        // padding of every tile take the value `other`.
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [5]), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
            (ArrayType::new_static(DataType::F32, [6]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[0].context().masked_load_or(&references[0], -1f32)?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %4 : tile<i32>
                    %8 = assume bounded<0, ?>, %1 : tile<i32>
                    %9 = assume bounded<0, ?>, %7 : tile<i32>
                    %10 = assume div_by<2>, %9 : tile<i32>
                    %11, %12, %13 = get_tile_block_id : tile<i32>
                    %14 = exti %11 signed : tile<i32> -> tile<i64>
                    %15 = constant <i64: 2> : tile<i64>
                    %16 = remi %14, %15 signed : tile<i64>
                    %17 = constant <i64: 0> : tile<i64>
                    %18 = cmpi less_than %16, %17, signed : tile<i64> -> tile<i1>
                    %19 = constant <i1: 0> : tile<i1>
                    %20 = xori %18, %19 : tile<i1>
                    %21 = cmpi not_equal %16, %17, signed : tile<i64> -> tile<i1>
                    %22 = andi %20, %21 : tile<i1>
                    %23 = addi %16, %15 : tile<i64>
                    %24 = select %22, %23, %16 : tile<i1>, tile<i64>
                    %25 = constant <i64: 3> : tile<i64>
                    %26 = muli %24, %25 : tile<i64>
                    %27 = constant <i64: 3> : tile<i64>
                    %28 = muli %24, %27 : tile<i64>
                    %29 = constant <i1: 1> : tile<i1>
                    %30 = reshape %29 : tile<i1> -> tile<1xi1>
                    %31 = broadcast %30 : tile<1xi1> -> tile<4xi1>
                    %32 = constant <i32: -1082130432> : tile<i32>
                    %33 = bitcast %32 : tile<i32> -> tile<f32>
                    %34 = reshape %33 : tile<f32> -> tile<1xf32>
                    %35 = broadcast %34 : tile<1xf32> -> tile<4xf32>
                    %36 = iota : tile<4xi64>
                    %37 = reshape %26 : tile<i64> -> tile<1xi64>
                    %38 = broadcast %37 : tile<1xi64> -> tile<4xi64>
                    %39 = addi %38, %36 : tile<4xi64>
                    %40 = constant <i64: 3> : tile<i64>
                    %41 = reshape %40 : tile<i64> -> tile<1xi64>
                    %42 = broadcast %41 : tile<1xi64> -> tile<4xi64>
                    %43 = cmpi less_than %36, %42, signed : tile<4xi64> -> tile<4xi1>
                    %44 = constant <i64: 3> : tile<i64>
                    %45 = addi %26, %44 : tile<i64>
                    %46 = constant <i64: 5> : tile<i64>
                    %47 = mini %45, %46 signed : tile<i64>
                    %48 = reshape %47 : tile<i64> -> tile<1xi64>
                    %49 = broadcast %48 : tile<1xi64> -> tile<4xi64>
                    %50 = cmpi less_than %39, %49, signed : tile<4xi64> -> tile<4xi1>
                    %51 = andi %43, %50 : tile<4xi1>
                    %52 = andi %51, %31 : tile<4xi1>
                    %53 = exti %8 signed : tile<i32> -> tile<i64>
                    %54 = reshape %53 : tile<i64> -> tile<1xi64>
                    %55 = broadcast %54 : tile<1xi64> -> tile<4xi64>
                    %56 = cmpi less_than %39, %55, unsigned : tile<4xi64> -> tile<4xi1>
                    %57 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %58 = broadcast %57 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %59 = offset %58, %39 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %60 = andi %56, %52 : tile<4xi1>
                    %61 = constant <f32: 0.0> : tile<f32>
                    %62 = reshape %61 : tile<f32> -> tile<1xf32>
                    %63 = broadcast %62 : tile<1xf32> -> tile<4xf32>
                    %64, %65 = load_ptr_tko weak %59, %60, %63 token=%6 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %66 = join_tokens %6, %65 : token
                    %67 = select %52, %64, %35 : tile<4xi1>, tile<4xf32>
                    %68 = iota : tile<4xi64>
                    %69 = reshape %28 : tile<i64> -> tile<1xi64>
                    %70 = broadcast %69 : tile<1xi64> -> tile<4xi64>
                    %71 = addi %70, %68 : tile<4xi64>
                    %72 = constant <i64: 3> : tile<i64>
                    %73 = reshape %72 : tile<i64> -> tile<1xi64>
                    %74 = broadcast %73 : tile<1xi64> -> tile<4xi64>
                    %75 = cmpi less_than %68, %74, signed : tile<4xi64> -> tile<4xi1>
                    %76 = constant <i64: 3> : tile<i64>
                    %77 = addi %28, %76 : tile<i64>
                    %78 = reshape %77 : tile<i64> -> tile<1xi64>
                    %79 = broadcast %78 : tile<1xi64> -> tile<4xi64>
                    %80 = cmpi less_than %71, %79, signed : tile<4xi64> -> tile<4xi1>
                    %81 = andi %75, %80 : tile<4xi1>
                    %82 = exti %10 signed : tile<i32> -> tile<i64>
                    %83 = reshape %82 : tile<i64> -> tile<1xi64>
                    %84 = broadcast %83 : tile<1xi64> -> tile<4xi64>
                    %85 = cmpi less_than %71, %84, unsigned : tile<4xi64> -> tile<4xi1>
                    %86 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %87 = broadcast %86 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %88 = offset %87, %71 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %89 = andi %85, %81 : tile<4xi1>
                    %90 = store_ptr_tko weak %88, %67, %89 token=%66 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_masked_store() {
        let operation = tiled_call(vec![(
            ArrayType::new_static(DataType::F32, [5]),
            KernelParameterAccess::WriteOnly,
            BoundaryPolicy::Masked,
        )]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5f32; 3])?))?;
            let mask = context.window_mask(&references[0])?;
            context.masked_store(&references[0], &value, &mask)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume bounded<0, ?>, %1 : tile<i32>
                    %5, %6, %7 = get_tile_block_id : tile<i32>
                    %8 = exti %5 signed : tile<i32> -> tile<i64>
                    %9 = constant <i64: 2> : tile<i64>
                    %10 = remi %8, %9 signed : tile<i64>
                    %11 = constant <i64: 0> : tile<i64>
                    %12 = cmpi less_than %10, %11, signed : tile<i64> -> tile<i1>
                    %13 = constant <i1: 0> : tile<i1>
                    %14 = xori %12, %13 : tile<i1>
                    %15 = cmpi not_equal %10, %11, signed : tile<i64> -> tile<i1>
                    %16 = andi %14, %15 : tile<i1>
                    %17 = addi %10, %9 : tile<i64>
                    %18 = select %16, %17, %10 : tile<i1>, tile<i64>
                    %19 = constant <i64: 3> : tile<i64>
                    %20 = muli %18, %19 : tile<i64>
                    %21 = constant <i32: 1084227584> : tile<i32>
                    %22 = bitcast %21 : tile<i32> -> tile<f32>
                    %23 = reshape %22 : tile<f32> -> tile<1xf32>
                    %24 = broadcast %23 : tile<1xf32> -> tile<4xf32>
                    %25 = iota : tile<4xi64>
                    %26 = reshape %20 : tile<i64> -> tile<1xi64>
                    %27 = broadcast %26 : tile<1xi64> -> tile<4xi64>
                    %28 = addi %27, %25 : tile<4xi64>
                    %29 = constant <i64: 3> : tile<i64>
                    %30 = reshape %29 : tile<i64> -> tile<1xi64>
                    %31 = broadcast %30 : tile<1xi64> -> tile<4xi64>
                    %32 = cmpi less_than %25, %31, signed : tile<4xi64> -> tile<4xi1>
                    %33 = constant <i64: 3> : tile<i64>
                    %34 = addi %20, %33 : tile<i64>
                    %35 = constant <i64: 5> : tile<i64>
                    %36 = mini %34, %35 signed : tile<i64>
                    %37 = reshape %36 : tile<i64> -> tile<1xi64>
                    %38 = broadcast %37 : tile<1xi64> -> tile<4xi64>
                    %39 = cmpi less_than %28, %38, signed : tile<4xi64> -> tile<4xi1>
                    %40 = andi %32, %39 : tile<4xi1>
                    %41 = iota : tile<4xi64>
                    %42 = reshape %20 : tile<i64> -> tile<1xi64>
                    %43 = broadcast %42 : tile<1xi64> -> tile<4xi64>
                    %44 = addi %43, %41 : tile<4xi64>
                    %45 = constant <i64: 3> : tile<i64>
                    %46 = reshape %45 : tile<i64> -> tile<1xi64>
                    %47 = broadcast %46 : tile<1xi64> -> tile<4xi64>
                    %48 = cmpi less_than %41, %47, signed : tile<4xi64> -> tile<4xi1>
                    %49 = constant <i64: 3> : tile<i64>
                    %50 = addi %20, %49 : tile<i64>
                    %51 = constant <i64: 5> : tile<i64>
                    %52 = mini %50, %51 signed : tile<i64>
                    %53 = reshape %52 : tile<i64> -> tile<1xi64>
                    %54 = broadcast %53 : tile<1xi64> -> tile<4xi64>
                    %55 = cmpi less_than %44, %54, signed : tile<4xi64> -> tile<4xi1>
                    %56 = andi %48, %55 : tile<4xi1>
                    %57 = andi %56, %40 : tile<4xi1>
                    %58 = exti %4 signed : tile<i32> -> tile<i64>
                    %59 = reshape %58 : tile<i64> -> tile<1xi64>
                    %60 = broadcast %59 : tile<1xi64> -> tile<4xi64>
                    %61 = cmpi less_than %44, %60, unsigned : tile<4xi64> -> tile<4xi1>
                    %62 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %63 = broadcast %62 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %64 = offset %63, %44 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %65 = andi %61, %57 : tile<4xi1>
                    %66 = store_ptr_tko weak %64, %24, %65 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_masked_swap() {
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [5]), KernelParameterAccess::ReadWrite, BoundaryPolicy::Masked),
            (ArrayType::new_static(DataType::F32, [6]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true; 3])?))?;
            let replacement = context.lift(ArrayIrValue::Array(Array::vector(vec![9f32; 3])?))?;
            references[1].write(&context.masked_swap(&references[0], &replacement, &mask, -1f32)?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %4 : tile<i32>
                    %8 = assume bounded<0, ?>, %1 : tile<i32>
                    %9 = assume bounded<0, ?>, %7 : tile<i32>
                    %10 = assume div_by<2>, %9 : tile<i32>
                    %11, %12, %13 = get_tile_block_id : tile<i32>
                    %14 = exti %11 signed : tile<i32> -> tile<i64>
                    %15 = constant <i64: 2> : tile<i64>
                    %16 = remi %14, %15 signed : tile<i64>
                    %17 = constant <i64: 0> : tile<i64>
                    %18 = cmpi less_than %16, %17, signed : tile<i64> -> tile<i1>
                    %19 = constant <i1: 0> : tile<i1>
                    %20 = xori %18, %19 : tile<i1>
                    %21 = cmpi not_equal %16, %17, signed : tile<i64> -> tile<i1>
                    %22 = andi %20, %21 : tile<i1>
                    %23 = addi %16, %15 : tile<i64>
                    %24 = select %22, %23, %16 : tile<i1>, tile<i64>
                    %25 = constant <i64: 3> : tile<i64>
                    %26 = muli %24, %25 : tile<i64>
                    %27 = constant <i64: 3> : tile<i64>
                    %28 = muli %24, %27 : tile<i64>
                    %29 = constant <i32: 1091567616> : tile<i32>
                    %30 = bitcast %29 : tile<i32> -> tile<f32>
                    %31 = reshape %30 : tile<f32> -> tile<1xf32>
                    %32 = broadcast %31 : tile<1xf32> -> tile<4xf32>
                    %33 = constant <i1: 1> : tile<i1>
                    %34 = reshape %33 : tile<i1> -> tile<1xi1>
                    %35 = broadcast %34 : tile<1xi1> -> tile<4xi1>
                    %36 = constant <i32: -1082130432> : tile<i32>
                    %37 = bitcast %36 : tile<i32> -> tile<f32>
                    %38 = reshape %37 : tile<f32> -> tile<1xf32>
                    %39 = broadcast %38 : tile<1xf32> -> tile<4xf32>
                    %40 = iota : tile<4xi64>
                    %41 = reshape %26 : tile<i64> -> tile<1xi64>
                    %42 = broadcast %41 : tile<1xi64> -> tile<4xi64>
                    %43 = addi %42, %40 : tile<4xi64>
                    %44 = constant <i64: 3> : tile<i64>
                    %45 = reshape %44 : tile<i64> -> tile<1xi64>
                    %46 = broadcast %45 : tile<1xi64> -> tile<4xi64>
                    %47 = cmpi less_than %40, %46, signed : tile<4xi64> -> tile<4xi1>
                    %48 = constant <i64: 3> : tile<i64>
                    %49 = addi %26, %48 : tile<i64>
                    %50 = constant <i64: 5> : tile<i64>
                    %51 = mini %49, %50 signed : tile<i64>
                    %52 = reshape %51 : tile<i64> -> tile<1xi64>
                    %53 = broadcast %52 : tile<1xi64> -> tile<4xi64>
                    %54 = cmpi less_than %43, %53, signed : tile<4xi64> -> tile<4xi1>
                    %55 = andi %47, %54 : tile<4xi1>
                    %56 = andi %55, %35 : tile<4xi1>
                    %57 = exti %8 signed : tile<i32> -> tile<i64>
                    %58 = reshape %57 : tile<i64> -> tile<1xi64>
                    %59 = broadcast %58 : tile<1xi64> -> tile<4xi64>
                    %60 = cmpi less_than %43, %59, unsigned : tile<4xi64> -> tile<4xi1>
                    %61 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %62 = broadcast %61 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %63 = offset %62, %43 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %64 = andi %60, %56 : tile<4xi1>
                    %65 = constant <f32: 0.0> : tile<f32>
                    %66 = reshape %65 : tile<f32> -> tile<1xf32>
                    %67 = broadcast %66 : tile<1xf32> -> tile<4xf32>
                    %68, %69 = load_ptr_tko weak %63, %64, %67 token=%6 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %70 = join_tokens %6, %69 : token
                    %71 = select %56, %68, %39 : tile<4xi1>, tile<4xf32>
                    %72 = store_ptr_tko weak %63, %32, %64 token=%70 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    %73 = iota : tile<4xi64>
                    %74 = reshape %28 : tile<i64> -> tile<1xi64>
                    %75 = broadcast %74 : tile<1xi64> -> tile<4xi64>
                    %76 = addi %75, %73 : tile<4xi64>
                    %77 = constant <i64: 3> : tile<i64>
                    %78 = reshape %77 : tile<i64> -> tile<1xi64>
                    %79 = broadcast %78 : tile<1xi64> -> tile<4xi64>
                    %80 = cmpi less_than %73, %79, signed : tile<4xi64> -> tile<4xi1>
                    %81 = constant <i64: 3> : tile<i64>
                    %82 = addi %28, %81 : tile<i64>
                    %83 = reshape %82 : tile<i64> -> tile<1xi64>
                    %84 = broadcast %83 : tile<1xi64> -> tile<4xi64>
                    %85 = cmpi less_than %76, %84, signed : tile<4xi64> -> tile<4xi1>
                    %86 = andi %80, %85 : tile<4xi1>
                    %87 = exti %10 signed : tile<i32> -> tile<i64>
                    %88 = reshape %87 : tile<i64> -> tile<1xi64>
                    %89 = broadcast %88 : tile<1xi64> -> tile<4xi64>
                    %90 = cmpi less_than %76, %89, unsigned : tile<4xi64> -> tile<4xi1>
                    %91 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %92 = broadcast %91 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %93 = offset %92, %76 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %94 = andi %90, %86 : tile<4xi1>
                    %95 = store_ptr_tko weak %93, %71, %94 token=%72 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_dead_masked_swap() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::Boolean, [3]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mask = references[1].read()?;
            let replacement = context.lift(ArrayIrValue::Array(Array::vector(vec![9i32; 3])?))?;
            context.masked_swap(&references[0], &replacement, &mask, -1i32)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = assume bounded<0, ?>, %4 : tile<i32>
                    %9 = constant <i32: 9> : tile<i32>
                    %10 = reshape %9 : tile<i32> -> tile<1xi32>
                    %11 = broadcast %10 : tile<1xi32> -> tile<4xi32>
                    %12 = iota : tile<4xi64>
                    %13 = constant <i64: 0> : tile<i64>
                    %14 = reshape %13 : tile<i64> -> tile<1xi64>
                    %15 = broadcast %14 : tile<1xi64> -> tile<4xi64>
                    %16 = addi %15, %12 : tile<4xi64>
                    %17 = constant <i64: 3> : tile<i64>
                    %18 = reshape %17 : tile<i64> -> tile<1xi64>
                    %19 = broadcast %18 : tile<1xi64> -> tile<4xi64>
                    %20 = cmpi less_than %12, %19, signed : tile<4xi64> -> tile<4xi1>
                    %21 = constant <i64: 0> : tile<i64>
                    %22 = constant <i64: 3> : tile<i64>
                    %23 = addi %21, %22 : tile<i64>
                    %24 = reshape %23 : tile<i64> -> tile<1xi64>
                    %25 = broadcast %24 : tile<1xi64> -> tile<4xi64>
                    %26 = cmpi less_than %16, %25, signed : tile<4xi64> -> tile<4xi1>
                    %27 = andi %20, %26 : tile<4xi1>
                    %28 = exti %8 signed : tile<i32> -> tile<i64>
                    %29 = reshape %28 : tile<i64> -> tile<1xi64>
                    %30 = broadcast %29 : tile<1xi64> -> tile<4xi64>
                    %31 = cmpi less_than %16, %30, unsigned : tile<4xi64> -> tile<4xi1>
                    %32 = reshape %3 : tile<ptr<i1>> -> tile<1xptr<i1>>
                    %33 = broadcast %32 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                    %34 = offset %33, %16 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                    %35 = andi %31, %27 : tile<4xi1>
                    %36 = constant <i1: 0> : tile<i1>
                    %37 = reshape %36 : tile<i1> -> tile<1xi1>
                    %38 = broadcast %37 : tile<1xi1> -> tile<4xi1>
                    %39, %40 = load_ptr_tko weak %34, %35, %38 token=%6 : \
                        tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> tile<4xi1>, token
                    %41 = join_tokens %6, %40 : token
                    %42 = iota : tile<4xi64>
                    %43 = constant <i64: 0> : tile<i64>
                    %44 = reshape %43 : tile<i64> -> tile<1xi64>
                    %45 = broadcast %44 : tile<1xi64> -> tile<4xi64>
                    %46 = addi %45, %42 : tile<4xi64>
                    %47 = constant <i64: 3> : tile<i64>
                    %48 = reshape %47 : tile<i64> -> tile<1xi64>
                    %49 = broadcast %48 : tile<1xi64> -> tile<4xi64>
                    %50 = cmpi less_than %42, %49, signed : tile<4xi64> -> tile<4xi1>
                    %51 = constant <i64: 0> : tile<i64>
                    %52 = constant <i64: 3> : tile<i64>
                    %53 = addi %51, %52 : tile<i64>
                    %54 = reshape %53 : tile<i64> -> tile<1xi64>
                    %55 = broadcast %54 : tile<1xi64> -> tile<4xi64>
                    %56 = cmpi less_than %46, %55, signed : tile<4xi64> -> tile<4xi1>
                    %57 = andi %50, %56 : tile<4xi1>
                    %58 = andi %57, %39 : tile<4xi1>
                    %59 = exti %7 signed : tile<i32> -> tile<i64>
                    %60 = reshape %59 : tile<i64> -> tile<1xi64>
                    %61 = broadcast %60 : tile<1xi64> -> tile<4xi64>
                    %62 = cmpi less_than %46, %61, unsigned : tile<4xi64> -> tile<4xi1>
                    %63 = reshape %0 : tile<ptr<i32>> -> tile<1xptr<i32>>
                    %64 = broadcast %63 : tile<1xptr<i32>> -> tile<4xptr<i32>>
                    %65 = offset %64, %46 : tile<4xptr<i32>>, tile<4xi64> -> tile<4xptr<i32>>
                    %66 = andi %62, %58 : tile<4xi1>
                    %67 = store_ptr_tko weak %65, %11, %66 token=%41 : \
                        tile<4xptr<i32>>, tile<4xi32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_atomic_add_updates() {
        // `ReferenceAtomicAddUpdateOperation` promotes a scalar `u32` update to `i64` and emits a masked device-scoped
        // acquire-release `atomic_rmw_tko` with `AtomicRMWMode::Add` (i.e., `mode = 3`).
        let atomic_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I64, [2]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(atomic_call.body_input_types()[0].clone());
        let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(5u32).unwrap()));
        builder
            .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![destination, update], None)
            .unwrap();
        let atomic_definition =
            KernelDefinition::new(atomic_call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(
            lowered(&atomic_definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume div_by<2>, %1 : tile<i32>
                    %5 = assume bounded<0, ?>, %4 : tile<i32>
                    %6 = assume div_by<2>, %5 : tile<i32>
                    %7 = constant <i32: 5> : tile<i32>
                    %8 = iota : tile<2xi64>
                    %9 = constant <i64: 0> : tile<i64>
                    %10 = reshape %9 : tile<i64> -> tile<1xi64>
                    %11 = broadcast %10 : tile<1xi64> -> tile<2xi64>
                    %12 = addi %11, %8 : tile<2xi64>
                    %13 = constant <i64: 2> : tile<i64>
                    %14 = reshape %13 : tile<i64> -> tile<1xi64>
                    %15 = broadcast %14 : tile<1xi64> -> tile<2xi64>
                    %16 = cmpi less_than %8, %15, signed : tile<2xi64> -> tile<2xi1>
                    %17 = constant <i64: 0> : tile<i64>
                    %18 = constant <i64: 2> : tile<i64>
                    %19 = addi %17, %18 : tile<i64>
                    %20 = reshape %19 : tile<i64> -> tile<1xi64>
                    %21 = broadcast %20 : tile<1xi64> -> tile<2xi64>
                    %22 = cmpi less_than %12, %21, signed : tile<2xi64> -> tile<2xi1>
                    %23 = andi %16, %22 : tile<2xi1>
                    %24 = exti %6 signed : tile<i32> -> tile<i64>
                    %25 = reshape %24 : tile<i64> -> tile<1xi64>
                    %26 = broadcast %25 : tile<1xi64> -> tile<2xi64>
                    %27 = cmpi less_than %12, %26, unsigned : tile<2xi64> -> tile<2xi1>
                    %28 = reshape %0 : tile<ptr<i64>> -> tile<1xptr<i64>>
                    %29 = broadcast %28 : tile<1xptr<i64>> -> tile<2xptr<i64>>
                    %30 = offset %29, %12 : tile<2xptr<i64>>, tile<2xi64> -> tile<2xptr<i64>>
                    %31 = andi %27, %23 : tile<2xi1>
                    %32 = exti %7 unsigned : tile<i32> -> tile<i64>
                    %33 = reshape %32 : tile<i64> -> tile<1xi64>
                    %34 = broadcast %33 : tile<1xi64> -> tile<2xi64>
                    %35, %36 = atomic_rmw_tko acq_rel device %30, %34, %31, %3 {mode = 3} : \
                        tile<2xptr<i64>>, tile<2xi64>, tile<2xi1>, token -> tile<2xi64>, token
                    return
                  }
                }
            "},
        );

        // `MaskedAtomicAddUpdateOperation` intersects its explicit mask with the window and runtime bounds before
        // emitting `atomic_rmw_tko` with `AtomicRMWMode::AddF` (i.e., `mode = 4`).
        let masked_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(masked_call.body_input_types()[0].clone());
        let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![5f32, 5.0]).unwrap()));
        let mask = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true, true]).unwrap()));
        builder
            .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![destination, value, mask], None)
            .unwrap();
        let masked_definition =
            KernelDefinition::new(masked_call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(
            lowered(&masked_definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume div_by<2>, %1 : tile<i32>
                    %5 = assume bounded<0, ?>, %4 : tile<i32>
                    %6 = assume div_by<2>, %5 : tile<i32>
                    %7 = constant <i32: 1084227584> : tile<i32>
                    %8 = bitcast %7 : tile<i32> -> tile<f32>
                    %9 = reshape %8 : tile<f32> -> tile<1xf32>
                    %10 = broadcast %9 : tile<1xf32> -> tile<2xf32>
                    %11 = constant <i1: 1> : tile<i1>
                    %12 = reshape %11 : tile<i1> -> tile<1xi1>
                    %13 = broadcast %12 : tile<1xi1> -> tile<2xi1>
                    %14 = iota : tile<2xi64>
                    %15 = constant <i64: 0> : tile<i64>
                    %16 = reshape %15 : tile<i64> -> tile<1xi64>
                    %17 = broadcast %16 : tile<1xi64> -> tile<2xi64>
                    %18 = addi %17, %14 : tile<2xi64>
                    %19 = constant <i64: 2> : tile<i64>
                    %20 = reshape %19 : tile<i64> -> tile<1xi64>
                    %21 = broadcast %20 : tile<1xi64> -> tile<2xi64>
                    %22 = cmpi less_than %14, %21, signed : tile<2xi64> -> tile<2xi1>
                    %23 = constant <i64: 0> : tile<i64>
                    %24 = constant <i64: 2> : tile<i64>
                    %25 = addi %23, %24 : tile<i64>
                    %26 = reshape %25 : tile<i64> -> tile<1xi64>
                    %27 = broadcast %26 : tile<1xi64> -> tile<2xi64>
                    %28 = cmpi less_than %18, %27, signed : tile<2xi64> -> tile<2xi1>
                    %29 = andi %22, %28 : tile<2xi1>
                    %30 = andi %29, %13 : tile<2xi1>
                    %31 = exti %6 signed : tile<i32> -> tile<i64>
                    %32 = reshape %31 : tile<i64> -> tile<1xi64>
                    %33 = broadcast %32 : tile<1xi64> -> tile<2xi64>
                    %34 = cmpi less_than %18, %33, unsigned : tile<2xi64> -> tile<2xi1>
                    %35 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %36 = broadcast %35 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %37 = offset %36, %18 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %38 = andi %34, %30 : tile<2xi1>
                    %39, %40 = atomic_rmw_tko acq_rel device %37, %10, %38, %3 {mode = 4} : \
                        tile<2xptr<f32>>, tile<2xf32>, tile<2xi1>, token -> tile<2xf32>, token
                    return
                  }
                }
            "},
        );

        // `bf16` atomic addition passes module validation on `sm_90`+ and is rejected on `sm_80`.
        let bf16_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::BF16), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(bf16_call.body_input_types()[0].clone());
        let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(bf16::from_f32(1.0)).unwrap()));
        builder
            .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![destination, update], None)
            .unwrap();
        let bf16_definition =
            KernelDefinition::new(bf16_call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let bf16_kernel = bf16_definition.verify().unwrap();
        assert_eq!(
            lower(&bf16_kernel, Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap()
                .text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<bf16>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume bounded<0, ?>, %1 : tile<i32>
                    %5 = constant <i16: 16256> : tile<i16>
                    %6 = bitcast %5 : tile<i16> -> tile<bf16>
                    %7 = constant <i64: 0> : tile<i64>
                    %8 = constant <i1: 1> : tile<i1>
                    %9 = exti %4 signed : tile<i32> -> tile<i64>
                    %10 = cmpi less_than %7, %9, unsigned : tile<i64> -> tile<i1>
                    %11 = offset %0, %7 : tile<ptr<bf16>>, tile<i64> -> tile<ptr<bf16>>
                    %12 = andi %10, %8 : tile<i1>
                    %13, %14 = atomic_rmw_tko acq_rel device %11, %6, %12, %3 {mode = 4} : \
                        tile<ptr<bf16>>, tile<bf16>, tile<i1>, token -> tile<bf16>, token
                    return
                  }
                }
            "},
        );
        assert!(matches!(
            lower(&bf16_kernel, Target::new(8, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
            Err(Error::Unsupported { operation: "reference_atomic_add_update", reason })
                if reason == "`bf16` atomic addition requires CUDA target `sm_90` or newer",
        ));

        let bf16_masked_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::BF16), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(bf16_masked_call.body_input_types()[0].clone());
        let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(bf16::from_f32(1.0)).unwrap()));
        let mask = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        builder
            .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![destination, update, mask], None)
            .unwrap();
        let bf16_masked_definition =
            KernelDefinition::new(bf16_masked_call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let bf16_masked_kernel = bf16_masked_definition.verify().unwrap();
        assert!(matches!(
            lower(&bf16_masked_kernel, Target::new(8, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
            Err(Error::Unsupported { operation: "masked_atomic_add_update", reason })
                if reason == "`bf16` atomic addition requires CUDA target `sm_90` or newer",
        ));

        // Narrow integer and FP8 element types are rejected by both atomic addition carriers.
        let atomic_reason =
            "atomic addition requires 32/64-bit integer or `f16`, `bf16`, `f32`, or `f64` elements".to_owned();
        for (data_type, scalar) in [
            (DataType::I8, Array::scalar(1i8).unwrap()),
            (DataType::U16, Array::scalar(1u16).unwrap()),
            (DataType::F8E4M3FN, Array::scalar(f8e4m3fn::from_f32(1.0).unwrap()).unwrap()),
        ] {
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(data_type), KernelParameterAccess::ReadWrite)
                        .unwrap(),
                ],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let destination = builder.add_input(call.body_input_types()[0].clone());
            let update = builder.add_constant(ArrayIrValue::Array(scalar.clone()));
            builder
                .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![destination, update], None)
                .unwrap();
            let unmasked =
                KernelDefinition::new(call.clone(), builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
            assert_eq!(rejection(&unmasked), ("reference_atomic_add_update", atomic_reason.clone()));

            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let destination = builder.add_input(call.body_input_types()[0].clone());
            let update = builder.add_constant(ArrayIrValue::Array(scalar));
            let mask = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            builder
                .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![destination, update, mask], None)
                .unwrap();
            let masked =
                KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
            assert_eq!(rejection(&masked), ("masked_atomic_add_update", atomic_reason.clone()));
        }
    }

    #[test]
    fn test_lower_window_mask() {
        // The mask is false at the padding element of the second window and at the physical padding of every tile.
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [5]), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
            (ArrayType::new_static(DataType::Boolean, [6]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[0].context().window_mask(&references[0])?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %4 : tile<i32>
                    %8 = assume bounded<0, ?>, %7 : tile<i32>
                    %9 = assume div_by<2>, %8 : tile<i32>
                    %10, %11, %12 = get_tile_block_id : tile<i32>
                    %13 = exti %10 signed : tile<i32> -> tile<i64>
                    %14 = constant <i64: 2> : tile<i64>
                    %15 = remi %13, %14 signed : tile<i64>
                    %16 = constant <i64: 0> : tile<i64>
                    %17 = cmpi less_than %15, %16, signed : tile<i64> -> tile<i1>
                    %18 = constant <i1: 0> : tile<i1>
                    %19 = xori %17, %18 : tile<i1>
                    %20 = cmpi not_equal %15, %16, signed : tile<i64> -> tile<i1>
                    %21 = andi %19, %20 : tile<i1>
                    %22 = addi %15, %14 : tile<i64>
                    %23 = select %21, %22, %15 : tile<i1>, tile<i64>
                    %24 = constant <i64: 3> : tile<i64>
                    %25 = muli %23, %24 : tile<i64>
                    %26 = constant <i64: 3> : tile<i64>
                    %27 = muli %23, %26 : tile<i64>
                    %28 = iota : tile<4xi64>
                    %29 = reshape %25 : tile<i64> -> tile<1xi64>
                    %30 = broadcast %29 : tile<1xi64> -> tile<4xi64>
                    %31 = addi %30, %28 : tile<4xi64>
                    %32 = constant <i64: 3> : tile<i64>
                    %33 = reshape %32 : tile<i64> -> tile<1xi64>
                    %34 = broadcast %33 : tile<1xi64> -> tile<4xi64>
                    %35 = cmpi less_than %28, %34, signed : tile<4xi64> -> tile<4xi1>
                    %36 = constant <i64: 3> : tile<i64>
                    %37 = addi %25, %36 : tile<i64>
                    %38 = constant <i64: 5> : tile<i64>
                    %39 = mini %37, %38 signed : tile<i64>
                    %40 = reshape %39 : tile<i64> -> tile<1xi64>
                    %41 = broadcast %40 : tile<1xi64> -> tile<4xi64>
                    %42 = cmpi less_than %31, %41, signed : tile<4xi64> -> tile<4xi1>
                    %43 = andi %35, %42 : tile<4xi1>
                    %44 = iota : tile<4xi64>
                    %45 = reshape %27 : tile<i64> -> tile<1xi64>
                    %46 = broadcast %45 : tile<1xi64> -> tile<4xi64>
                    %47 = addi %46, %44 : tile<4xi64>
                    %48 = constant <i64: 3> : tile<i64>
                    %49 = reshape %48 : tile<i64> -> tile<1xi64>
                    %50 = broadcast %49 : tile<1xi64> -> tile<4xi64>
                    %51 = cmpi less_than %44, %50, signed : tile<4xi64> -> tile<4xi1>
                    %52 = constant <i64: 3> : tile<i64>
                    %53 = addi %27, %52 : tile<i64>
                    %54 = reshape %53 : tile<i64> -> tile<1xi64>
                    %55 = broadcast %54 : tile<1xi64> -> tile<4xi64>
                    %56 = cmpi less_than %47, %55, signed : tile<4xi64> -> tile<4xi1>
                    %57 = andi %51, %56 : tile<4xi1>
                    %58 = exti %9 signed : tile<i32> -> tile<i64>
                    %59 = reshape %58 : tile<i64> -> tile<1xi64>
                    %60 = broadcast %59 : tile<1xi64> -> tile<4xi64>
                    %61 = cmpi less_than %47, %60, unsigned : tile<4xi64> -> tile<4xi1>
                    %62 = reshape %3 : tile<ptr<i1>> -> tile<1xptr<i1>>
                    %63 = broadcast %62 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                    %64 = offset %63, %47 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                    %65 = andi %61, %57 : tile<4xi1>
                    %66 = store_ptr_tko weak %64, %43, %65 token=%6 : tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );

        // `WindowMaskOperation` applies its own static `Index` and `Slice` reference transforms before computing the
        // window validity mask, and folds unconditionally valid rank-0 windows to `true`.
        let build_mask = |source: ArrayType, output: ArrayType, transforms: Vec<ArrayReferenceTransform>| {
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap(),
                    KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let inputs =
                call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
            let mask = builder
                .add_instruction(WindowMaskOperation::new().with_transforms(transforms), vec![], vec![inputs[0]], None)
                .unwrap()[0];
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], mask], None)
                .unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
        };
        let scalar_mask = build_mask(ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::Boolean), vec![]);
        assert_eq!(slice_body(lowered(&scalar_mask).text(), 0), "%0 = constant <i1: 1> : tile<i1>\n");

        let indexed_mask = build_mask(
            ArrayType::new_static(DataType::F32, [4]),
            ArrayType::scalar(DataType::Boolean),
            vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(2) }],
        );
        assert_eq!(
            slice_body(lowered(&indexed_mask).text(), 0),
            indoc! {"
                %0 = constant <i64: 0> : tile<i64>
                %1 = constant <i64: 2> : tile<i64>
                %2 = addi %0, %1 : tile<i64>
                %3 = constant <i64: 0> : tile<i64>
                %4 = constant <i64: 4> : tile<i64>
                %5 = addi %3, %4 : tile<i64>
                %6 = cmpi less_than %2, %5, signed : tile<i64> -> tile<i1>
            "},
        );

        let sliced_mask = build_mask(
            ArrayType::new_static(DataType::F32, [4]),
            ArrayType::new_static(DataType::Boolean, [2]),
            vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] }],
        );
        assert_eq!(
            slice_body(lowered(&sliced_mask).text(), 1),
            indoc! {"
                %0 = constant <i64: 0> : tile<i64>
                %1 = constant <i64: 1> : tile<i64>
                %2 = addi %0, %1 : tile<i64>
                %3 = constant <i64: 0> : tile<i64>
                %4 = constant <i64: 4> : tile<i64>
                %5 = addi %3, %4 : tile<i64>
                %6 = constant <i64: 2> : tile<i64>
                %7 = addi %2, %6 : tile<i64>
                %8 = mini %5, %7 signed : tile<i64>
                %9 = iota : tile<2xi64>
                %10 = reshape %2 : tile<i64> -> tile<1xi64>
                %11 = broadcast %10 : tile<1xi64> -> tile<2xi64>
                %12 = addi %11, %9 : tile<2xi64>
                %13 = constant <i64: 2> : tile<i64>
                %14 = reshape %13 : tile<i64> -> tile<1xi64>
                %15 = broadcast %14 : tile<1xi64> -> tile<2xi64>
                %16 = cmpi less_than %9, %15, signed : tile<2xi64> -> tile<2xi1>
                %17 = reshape %8 : tile<i64> -> tile<1xi64>
                %18 = broadcast %17 : tile<1xi64> -> tile<2xi64>
                %19 = cmpi less_than %12, %18, signed : tile<2xi64> -> tile<2xi1>
                %20 = andi %16, %19 : tile<2xi1>
            "},
        );

        let sliced_then_indexed_mask = build_mask(
            ArrayType::new_static(DataType::F32, [4]),
            ArrayType::scalar(DataType::Boolean),
            vec![
                ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) },
            ],
        );
        assert_eq!(
            slice_body(lowered(&sliced_then_indexed_mask).text(), 0),
            indoc! {"
                %0 = constant <i64: 0> : tile<i64>
                %1 = constant <i64: 1> : tile<i64>
                %2 = addi %0, %1 : tile<i64>
                %3 = constant <i64: 0> : tile<i64>
                %4 = constant <i64: 4> : tile<i64>
                %5 = addi %3, %4 : tile<i64>
                %6 = constant <i64: 2> : tile<i64>
                %7 = addi %2, %6 : tile<i64>
                %8 = mini %5, %7 signed : tile<i64>
                %9 = constant <i64: 1> : tile<i64>
                %10 = addi %2, %9 : tile<i64>
                %11 = cmpi less_than %10, %8, signed : tile<i64> -> tile<i1>
            "},
        );
    }

    #[test]
    fn test_lowering_charge() {
        let mut lowering = empty_lowering(1);
        lowering.charge(1).unwrap();
        assert_eq!(lowering.remaining, 0);
        assert!(matches!(
            lowering.charge(1),
            Err(Error::Invalid { message }) if message == "source construction exceeds the instruction budget",
        ));
    }

    #[test]
    fn test_lowering_arithmetic_dimensions() {
        let left = DimensionType::from(Dimension::Static(7));
        let right = DimensionType::from(Dimension::Static(3));
        assert_eq!(
            dimension_body(DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(42).unwrap())))
                .unwrap(),
            "%0 = constant <i64: 42> : tile<i64>\n",
        );
        for (operation, expected) in [
            (
                DimensionOperation::Max(DimensionMaxOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = maxi %0, %1 signed : tile<i64>
                "},
            ),
            (
                DimensionOperation::Min(DimensionMinOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = mini %0, %1 signed : tile<i64>
                "},
            ),
            (
                DimensionOperation::Add(DimensionAddOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = addi %0, %1 : tile<i64>
                "},
            ),
            (
                DimensionOperation::Sub(DimensionSubOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = subi %0, %1 : tile<i64>
                "},
            ),
            (
                DimensionOperation::SaturatingSub(SaturatingSubOperation::new()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = subi %0, %1 : tile<i64>
                    %3 = constant <i64: 0> : tile<i64>
                    %4 = maxi %2, %3 signed : tile<i64>
                "},
            ),
            (
                DimensionOperation::Mul(DimensionMulOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = muli %0, %1 : tile<i64>
                "},
            ),
            (
                DimensionOperation::Div(DimensionDivOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = divi %0, %1 signed rounding negative_inf : tile<i64>
                "},
            ),
            (
                DimensionOperation::Rem(DimensionRemOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = remi %0, %1 signed : tile<i64>
                "},
            ),
        ] {
            assert_eq!(dimension_body(operation).unwrap(), expected);
        }
        let pow = DimensionOperation::Pow(DimensionPowOperation::new(&left, &right).unwrap());
        assert!(matches!(
            dimension_body(pow),
            Err(Error::Unsupported { operation: "dimension_pow", reason })
                if reason == "dimension operation is outside the arithmetic subset",
        ));
    }

    #[test]
    fn test_lowering_constant_tile_and_budget() {
        let mut lowering = empty_lowering(2);
        let oversized = Array::vector(vec![1i32, 2, 3]).unwrap();
        assert!(matches!(
            lowering.constant("constant", &oversized),
            Err(Error::Invalid { message }) if message == "source construction exceeds the instruction budget",
        ));

        // An empty literal still has one physical element.
        let empty = Array::vector(Vec::<i32>::new()).unwrap();
        let value = lowering.constant("constant", &empty).unwrap();
        assert_eq!(lowering.function.r#type(value), &tile(&[1], ScalarType::I32));
        assert_eq!(lowering.remaining, 2);

        let five = ArrayType::new_static(DataType::I32, [1, 1, 1, 1, 1]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [1, 1, 1, 1]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let constant_definition: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let context = references[0].context();
            let literal = context.lift(ArrayIrValue::Array(Array::from_fn_elements(five.clone(), |_| Ok(1i32))?))?;
            let reduced = context
                .bind(ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)), vec![], &[literal])?
                .remove(0);
            references[0].write(&reduced)
        })
        .unwrap();
        assert_eq!(
            rejection(&constant_definition),
            ("constant", "tile exceeds rank 4 or 1048576 physical elements".to_owned()),
        );

        let broadcast_definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let scalar = context.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
            let expanded = context
                .bind(ArrayOperation::Broadcast(BroadcastOperation::new(five, vec![])), vec![], &[scalar])?
                .remove(0);
            let reduced = context
                .bind(ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)), vec![], &[expanded])?
                .remove(0);
            references[0].write(&reduced)
        })
        .unwrap();
        assert_eq!(
            rejection(&broadcast_definition),
            ("broadcast", "tile exceeds rank 4 or 1048576 physical elements".to_owned()),
        );
    }

    #[test]
    fn test_lowering_apply_transform() {
        let mut lowering = empty_lowering(10);
        let mut reference = Value::Reference {
            parameter: 0,
            starts: vec![Expression::dimension(8)],
            shape: vec![4],
            limits: vec![Expression::dimension(12)],
            axes: vec![0],
            fixed: vec![None],
            validity: vec![],
        };

        // A slice appends its start and its limit once, and an index then materializes the coordinate of the removed
        // axis once and retains its validity.
        lowering
            .apply_transform(
                &mut reference,
                &ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
                "reference_read",
            )
            .unwrap();
        let Value::Reference { starts, shape, limits, .. } = &reference else { unreachable!() };
        let (Expression::Tile(start), Expression::Tile(limit)) = (&starts[0], &limits[0]) else { unreachable!() };
        let (start, limit) = (*start, *limit);
        assert_eq!(shape, &vec![2]);
        assert_eq!(lowering.function.r#type(start), &tile(&[], ScalarType::I64));
        assert_eq!(lowering.function.r#type(limit), &tile(&[], ScalarType::I64));
        lowering
            .apply_transform(
                &mut reference,
                &ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) },
                "reference_read",
            )
            .unwrap();
        let Value::Reference { starts, shape, limits, axes, fixed, validity, .. } = &reference else { unreachable!() };
        assert_eq!((starts.len(), shape.len(), limits.len(), axes.len()), (0, 0, 0, 0));
        let [Some(Expression::Tile(coordinate))] = fixed.as_slice() else { unreachable!() };
        let coordinate = *coordinate;
        assert_eq!(lowering.function.r#type(coordinate), &tile(&[], ScalarType::I64));
        assert_eq!(fixed, &vec![Some(Expression::Tile(coordinate))]);
        assert_eq!(validity, &vec![Expression::less_than(Expression::Tile(coordinate), Expression::Tile(limit))]);
        assert_eq!(lowering.remaining, 8);

        assert!(matches!(
            lowering.apply_transform(
                &mut reference,
                &ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
                "reference_read",
            ),
            Err(Error::Unsupported { operation: "reference_read", reason })
                if reason == "dynamic reference transforms are unsupported",
        ));
        assert!(matches!(
            lowering.apply_transform(
                &mut reference,
                &ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 2)] },
                "reference_read",
            ),
            Err(Error::Unsupported { operation: "reference_read", reason })
                if reason == "strided reference transforms are unsupported",
        ));
    }

    #[test]
    fn test_lowering_shape_mask() {
        let mut lowering = empty_lowering(10);
        assert_eq!(lowering.shape_mask(&[]).unwrap(), Expression::TRUE);

        // Each axis compares one `i32` iota over its physical extent, reshaped along that axis, with its logical
        // extent.
        let mask = lowering.shape_mask(&[2, 3]).unwrap();
        let Expression::And(rows, columns) = &mask else { unreachable!() };
        let (Expression::LessThan(rows, _), Expression::LessThan(columns, _)) = (rows.as_ref(), columns.as_ref())
        else {
            unreachable!()
        };
        let (Expression::Tile(rows), Expression::Tile(columns)) = (rows.as_ref(), columns.as_ref()) else {
            unreachable!()
        };
        let (rows, columns) = (*rows, *columns);
        assert_eq!(
            mask,
            Expression::and(
                Expression::less_than(Expression::Tile(rows), Expression::Scalar(ScalarType::I32, 2)),
                Expression::less_than(Expression::Tile(columns), Expression::Scalar(ScalarType::I32, 3)),
            ),
        );
        assert_eq!(lowering.function.r#type(rows), &tile(&[2, 1], ScalarType::I32));
        assert_eq!(lowering.function.r#type(columns), &tile(&[1, 4], ScalarType::I32));
    }

    #[test]
    fn test_lowering_window() {
        let mut lowering = empty_lowering(10);
        let reference = Value::Reference {
            parameter: 0,
            starts: vec![Expression::dimension(16)],
            shape: vec![3],
            limits: vec![Expression::dimension(18)],
            axes: vec![0],
            fixed: vec![None],
            validity: vec![],
        };
        let (parameter, indices, mask) = lowering.window("reference_read", &reference).unwrap();
        assert_eq!(parameter, 0);
        let [Expression::Tile(index)] = indices.as_slice() else { unreachable!() };
        let Expression::And(local, _) = &mask else { unreachable!() };
        let Expression::LessThan(local, _) = local.as_ref() else { unreachable!() };
        let Expression::Tile(local) = local.as_ref() else { unreachable!() };
        let (index, local) = (*index, *local);
        assert_eq!(
            mask,
            Expression::and(
                Expression::less_than(Expression::Tile(local), Expression::dimension(3)),
                Expression::less_than(Expression::Tile(index), Expression::dimension(18)),
            ),
        );
        assert_eq!(lowering.function.r#type(local), &tile(&[4], ScalarType::I64));
        assert_eq!(lowering.function.r#type(index), &tile(&[4], ScalarType::I64));
    }

    #[test]
    fn test_lowering_read_indexed_reference() {
        // The read fixes coordinate 3 of the first axis once and reads two elements from coordinate 8 of the second.
        let input = ArrayType::new_static(DataType::F32, [4, 10]);
        let output = ArrayType::new_static(DataType::F32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let read = ReferenceReadOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(3) },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(8, 2, 1)] },
        ]);
        let value = builder.add_instruction(read, vec![], vec![inputs[0]], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], value], None)
            .unwrap();
        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>) {
                    %8 = make_token : token
                    %9 = assume div_by<4>, %1 : tile<i32>
                    %10 = assume div_by<2>, %2 : tile<i32>
                    %11 = assume div_by<2>, %6 : tile<i32>
                    %12 = assume bounded<0, ?>, %9 : tile<i32>
                    %13 = assume div_by<4>, %12 : tile<i32>
                    %14 = assume bounded<0, ?>, %10 : tile<i32>
                    %15 = assume div_by<2>, %14 : tile<i32>
                    %16 = assume bounded<0, ?>, %11 : tile<i32>
                    %17 = assume div_by<2>, %16 : tile<i32>
                    %18 = constant <i64: 0> : tile<i64>
                    %19 = constant <i64: 3> : tile<i64>
                    %20 = addi %18, %19 : tile<i64>
                    %21 = constant <i64: 0> : tile<i64>
                    %22 = constant <i64: 8> : tile<i64>
                    %23 = addi %21, %22 : tile<i64>
                    %24 = constant <i64: 0> : tile<i64>
                    %25 = constant <i64: 10> : tile<i64>
                    %26 = addi %24, %25 : tile<i64>
                    %27 = constant <i64: 2> : tile<i64>
                    %28 = addi %23, %27 : tile<i64>
                    %29 = mini %26, %28 signed : tile<i64>
                    %30 = iota : tile<2xi64>
                    %31 = reshape %23 : tile<i64> -> tile<1xi64>
                    %32 = broadcast %31 : tile<1xi64> -> tile<2xi64>
                    %33 = addi %32, %30 : tile<2xi64>
                    %34 = constant <i64: 2> : tile<i64>
                    %35 = reshape %34 : tile<i64> -> tile<1xi64>
                    %36 = broadcast %35 : tile<1xi64> -> tile<2xi64>
                    %37 = cmpi less_than %30, %36, signed : tile<2xi64> -> tile<2xi1>
                    %38 = reshape %29 : tile<i64> -> tile<1xi64>
                    %39 = broadcast %38 : tile<1xi64> -> tile<2xi64>
                    %40 = cmpi less_than %33, %39, signed : tile<2xi64> -> tile<2xi1>
                    %41 = andi %37, %40 : tile<2xi1>
                    %42 = constant <i64: 0> : tile<i64>
                    %43 = constant <i64: 4> : tile<i64>
                    %44 = addi %42, %43 : tile<i64>
                    %45 = cmpi less_than %20, %44, signed : tile<i64> -> tile<i1>
                    %46 = reshape %45 : tile<i1> -> tile<1xi1>
                    %47 = broadcast %46 : tile<1xi1> -> tile<2xi1>
                    %48 = andi %41, %47 : tile<2xi1>
                    %49 = reshape %20 : tile<i64> -> tile<1xi64>
                    %50 = broadcast %49 : tile<1xi64> -> tile<2xi64>
                    %51 = exti %13 signed : tile<i32> -> tile<i64>
                    %52 = reshape %51 : tile<i64> -> tile<1xi64>
                    %53 = broadcast %52 : tile<1xi64> -> tile<2xi64>
                    %54 = cmpi less_than %50, %53, unsigned : tile<2xi64> -> tile<2xi1>
                    %55 = constant <i64: 10> : tile<i64>
                    %56 = reshape %55 : tile<i64> -> tile<1xi64>
                    %57 = broadcast %56 : tile<1xi64> -> tile<2xi64>
                    %58 = muli %50, %57 : tile<2xi64>
                    %59 = exti %15 signed : tile<i32> -> tile<i64>
                    %60 = reshape %59 : tile<i64> -> tile<1xi64>
                    %61 = broadcast %60 : tile<1xi64> -> tile<2xi64>
                    %62 = cmpi less_than %33, %61, unsigned : tile<2xi64> -> tile<2xi1>
                    %63 = andi %54, %62 : tile<2xi1>
                    %64 = addi %58, %33 : tile<2xi64>
                    %65 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %66 = broadcast %65 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %67 = offset %66, %64 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %68 = andi %63, %48 : tile<2xi1>
                    %69 = constant <f32: 0.0> : tile<f32>
                    %70 = reshape %69 : tile<f32> -> tile<1xf32>
                    %71 = broadcast %70 : tile<1xf32> -> tile<2xf32>
                    %72, %73 = load_ptr_tko weak %67, %68, %71 token=%8 : \
                        tile<2xptr<f32>>, tile<2xi1>, tile<2xf32> -> tile<2xf32>, token
                    %74 = join_tokens %8, %73 : token
                    %75 = iota : tile<2xi64>
                    %76 = constant <i64: 0> : tile<i64>
                    %77 = reshape %76 : tile<i64> -> tile<1xi64>
                    %78 = broadcast %77 : tile<1xi64> -> tile<2xi64>
                    %79 = addi %78, %75 : tile<2xi64>
                    %80 = constant <i64: 2> : tile<i64>
                    %81 = reshape %80 : tile<i64> -> tile<1xi64>
                    %82 = broadcast %81 : tile<1xi64> -> tile<2xi64>
                    %83 = cmpi less_than %75, %82, signed : tile<2xi64> -> tile<2xi1>
                    %84 = constant <i64: 0> : tile<i64>
                    %85 = constant <i64: 2> : tile<i64>
                    %86 = addi %84, %85 : tile<i64>
                    %87 = reshape %86 : tile<i64> -> tile<1xi64>
                    %88 = broadcast %87 : tile<1xi64> -> tile<2xi64>
                    %89 = cmpi less_than %79, %88, signed : tile<2xi64> -> tile<2xi1>
                    %90 = andi %83, %89 : tile<2xi1>
                    %91 = exti %17 signed : tile<i32> -> tile<i64>
                    %92 = reshape %91 : tile<i64> -> tile<1xi64>
                    %93 = broadcast %92 : tile<1xi64> -> tile<2xi64>
                    %94 = cmpi less_than %79, %93, unsigned : tile<2xi64> -> tile<2xi1>
                    %95 = reshape %5 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %96 = broadcast %95 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %97 = offset %96, %79 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %98 = andi %94, %90 : tile<2xi1>
                    %99 = store_ptr_tko weak %97, %72, %98 token=%74 : \
                        tile<2xptr<f32>>, tile<2xf32>, tile<2xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_array_promotes_inputs() {
        let scalar = ArrayType::scalar;
        let add = ArrayOperation::Add(AddOperation::new());
        for (types, expected) in [
            (
                [DataType::I64, DataType::U64],
                indoc! {"
                    %2 = itof %0 signed : tile<i64> -> tile<f64>
                    %3 = itof %1 unsigned : tile<i64> -> tile<f64>
                    %4 = addf %2, %3 : tile<f64>
                "},
            ),
            (
                [DataType::I32, DataType::U32],
                indoc! {"
                    %2 = exti %0 signed : tile<i32> -> tile<i64>
                    %3 = exti %1 unsigned : tile<i32> -> tile<i64>
                    %4 = addi %2, %3 : tile<i64>
                "},
            ),
            (
                [DataType::I64, DataType::F16],
                indoc! {"
                    %2 = itof %0 signed : tile<i64> -> tile<f16>
                    %3 = addf %2, %1 : tile<f16>
                "},
            ),
        ] {
            assert_eq!(array_body(add.clone(), &types.map(scalar)).unwrap(), expected);
        }

        let vector_add =
            array_body(add, &[ArrayType::new_static(DataType::I32, [2]), ArrayType::new_static(DataType::U32, [2])])
                .unwrap();
        assert_eq!(
            vector_add,
            indoc! {"
                %2 = exti %0 signed : tile<2xi32> -> tile<2xi64>
                %3 = exti %1 unsigned : tile<2xi32> -> tile<2xi64>
                %4 = addi %2, %3 : tile<2xi64>
            "},
        );

        let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
        assert_eq!(
            array_body(compare, &[scalar(DataType::I64), scalar(DataType::U64)]).unwrap(),
            indoc! {"
                %2 = itof %0 signed : tile<i64> -> tile<f64>
                %3 = itof %1 unsigned : tile<i64> -> tile<f64>
                %4 = cmpf less_than ordered %2, %3 : tile<f64> -> tile<i1>
            "},
        );

        let select = ArrayOperation::Select(SelectOperation::new());
        assert_eq!(
            array_body(select, &[scalar(DataType::Boolean), scalar(DataType::U32), scalar(DataType::I64)]).unwrap(),
            indoc! {"
                %3 = exti %1 unsigned : tile<i32> -> tile<i64>
                %4 = select %0, %3, %2 : tile<i1>, tile<i64>
            "},
        );

        let clamp = ArrayOperation::Clamp(ClampOperation::new());
        assert_eq!(
            array_body(clamp, &[scalar(DataType::I16), scalar(DataType::U16), scalar(DataType::I32)]).unwrap(),
            indoc! {"
                %3 = exti %0 signed : tile<i16> -> tile<i32>
                %4 = exti %1 unsigned : tile<i16> -> tile<i32>
                %5 = maxi %4, %3 signed : tile<i32>
                %6 = mini %5, %2 signed : tile<i32>
            "},
        );

        let pow = ArrayOperation::Pow(PowOperation::new());
        assert_eq!(
            array_body(pow, &[scalar(DataType::F16), scalar(DataType::F32)]).unwrap(),
            indoc! {"
                %2 = ftof %0 : tile<f16> -> tile<f32>
                %3 = pow %2, %1 : tile<f32>
            "},
        );
    }

    #[test]
    fn test_lowering_array_zero_and_one() {
        let f32_tile = ArrayType::new_static(DataType::F32, [3]);
        for (operation, input_types, expected) in [
            (
                ArrayOperation::Zero(ZeroOperation::new(f32_tile.clone())),
                vec![],
                "%0 = constant <f32: 0.0> : tile<4xf32>\n",
            ),
            (
                ArrayOperation::ZeroLike(ZeroLikeOperation::new()),
                vec![ArrayType::new_static(DataType::I8, [3])],
                "%0 = constant <i8: 0> : tile<4xi8>\n",
            ),
            (ArrayOperation::One(OneOperation::new(f32_tile)), vec![], "%0 = constant <f32: 1.0> : tile<4xf32>\n"),
            (
                ArrayOperation::OneLike(OneLikeOperation::new()),
                vec![ArrayType::new_static(DataType::U16, [3])],
                "%0 = constant <i16: 1> : tile<4xi16>\n",
            ),
            (
                ArrayOperation::One(OneOperation::new(ArrayType::new_static(DataType::F8E4M3FN, [3]))),
                vec![],
                "%0 = constant <f8e4m3fn: 56> : tile<4xf8e4m3fn>\n",
            ),
            (
                ArrayOperation::One(OneOperation::new(ArrayType::new_static(DataType::F8E5M2, [3]))),
                vec![],
                "%0 = constant <f8e5m2: 60> : tile<4xf8e5m2>\n",
            ),
        ] {
            assert_eq!(array_body(operation, &input_types).unwrap(), expected);
        }

        let fp4_type = ArrayType::new_static(DataType::F4E2M1FN, [4]);
        let fp4_zero = ArrayOperation::Zero(ZeroOperation::new(fp4_type.clone()));
        assert!(matches!(
            empty_lowering(10).array(&fp4_zero, &[], &[], &fp4_type),
            Err(Error::Unsupported { operation: "zero", reason })
                if reason
                    == "canonical FP4 uses byte-per-value storage whereas packed cuTile FP4 requires an explicit \
                        storage and rounding contract",
        ));

        let complex_type = ArrayType::new_static(DataType::C64, [4]);
        let complex_zero = ArrayOperation::Zero(ZeroOperation::new(complex_type.clone()));
        assert!(matches!(
            empty_lowering(10).array(&complex_zero, &[], &[], &complex_type),
            Err(Error::Unsupported { operation: "zero", reason })
                if reason == "element data type is outside the qualified cuTile subset",
        ));

        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let explicit_sharding = Sharding::new(explicit_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let explicit_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(explicit_sharding).unwrap();
        let explicit_zero = ArrayOperation::Zero(ZeroOperation::new(explicit_type.clone()));
        assert!(matches!(
            empty_lowering(10).array(&explicit_zero, &[], &[], &explicit_type),
            Err(Error::Unsupported { operation: "zero", reason }) if reason == "requires local manual-only sharding",
        ));
    }

    #[test]
    fn test_lowering_array_constant_and_fill_like() {
        let uniform = ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![7i32, 7]).unwrap()));
        assert_eq!(
            array_body(uniform, &[]).unwrap(),
            indoc! {"
                %0 = constant <i32: 7> : tile<i32>
                %1 = reshape %0 : tile<i32> -> tile<1xi32>
                %2 = broadcast %1 : tile<1xi32> -> tile<2xi32>
            "},
        );
        let non_uniform = ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![1i32, 2]).unwrap()));
        assert!(matches!(
            array_body(non_uniform, &[]),
            Err(Error::Unsupported { operation: "constant", reason })
                if reason == "non-uniform array literals are not yet supported",
        ));

        // Floating-point fill values bitcast exact integer bits so signed zeros, NaN payloads, and FP8 bytes are
        // preserved verbatim.
        for (value, shape, expected) in [
            (
                Array::scalar(2.5f32).unwrap(),
                vec![2, 3],
                indoc! {"
                    %0 = constant <i32: 1075838976> : tile<i32>
                    %1 = bitcast %0 : tile<i32> -> tile<f32>
                    %2 = reshape %1 : tile<f32> -> tile<1x1xf32>
                    %3 = broadcast %2 : tile<1x1xf32> -> tile<2x4xf32>
                "},
            ),
            (
                Array::scalar(f32::from_bits(0xffc0_0001)).unwrap(),
                vec![2, 3],
                indoc! {"
                    %0 = constant <i32: -4194303> : tile<i32>
                    %1 = bitcast %0 : tile<i32> -> tile<f32>
                    %2 = reshape %1 : tile<f32> -> tile<1x1xf32>
                    %3 = broadcast %2 : tile<1x1xf32> -> tile<2x4xf32>
                "},
            ),
            (
                Array::scalar(-7i64).unwrap(),
                vec![3],
                indoc! {"
                    %0 = constant <i64: -7> : tile<i64>
                    %1 = reshape %0 : tile<i64> -> tile<1xi64>
                    %2 = broadcast %1 : tile<1xi64> -> tile<4xi64>
                "},
            ),
            (Array::scalar(true).unwrap(), vec![], "%0 = constant <i1: 1> : tile<i1>\n"),
            (
                Array::scalar(f8e4m3fn::from_f32(1.0).unwrap()).unwrap(),
                vec![2],
                indoc! {"
                    %0 = constant <i8: 56> : tile<i8>
                    %1 = bitcast %0 : tile<i8> -> tile<f8e4m3fn>
                    %2 = reshape %1 : tile<f8e4m3fn> -> tile<1xf8e4m3fn>
                    %3 = broadcast %2 : tile<1xf8e4m3fn> -> tile<2xf8e4m3fn>
                "},
            ),
        ] {
            let exemplar = ArrayType::new_static(value.r#type().data_type(), shape);
            let operation = ArrayOperation::FillLike(FillLikeOperation::new(value).unwrap());
            assert_eq!(array_body(operation, &[exemplar]).unwrap(), expected);
        }
    }

    #[test]
    fn test_lowering_array_iota() {
        let iota_i32 =
            ArrayOperation::Iota(IotaOperation::new(ArrayType::new_static(DataType::I32, [2, 3]), 1).unwrap());
        assert_eq!(
            array_body(iota_i32, &[]).unwrap(),
            indoc! {"
                %0 = iota : tile<4xi64>
                %1 = reshape %0 : tile<4xi64> -> tile<1x4xi64>
                %2 = broadcast %1 : tile<1x4xi64> -> tile<2x4xi64>
                %3 = trunci %2 : tile<2x4xi64> -> tile<2x4xi32>
            "},
        );

        let iota_u16 = ArrayOperation::Iota(IotaOperation::new(ArrayType::new_static(DataType::U16, [3]), 0).unwrap());
        assert_eq!(
            array_body(iota_u16, &[]).unwrap(),
            indoc! {"
                %0 = iota : tile<4xi64>
                %1 = trunci %0 : tile<4xi64> -> tile<4xi16>
            "},
        );

        let exemplar = ArrayType::new_static(DataType::Boolean, [2, 3, 5]);
        let iota_like = ArrayOperation::IotaLike(IotaLikeOperation::new(1, DataType::F32).unwrap());
        assert_eq!(
            array_body(iota_like, &[exemplar]).unwrap(),
            indoc! {"
                %0 = iota : tile<4xi64>
                %1 = reshape %0 : tile<4xi64> -> tile<1x4x1xi64>
                %2 = broadcast %1 : tile<1x4x1xi64> -> tile<2x4x8xi64>
                %3 = itof %2 signed : tile<2x4x8xi64> -> tile<2x4x8xf32>
            "},
        );

        let iota_fp8 =
            ArrayOperation::Iota(IotaOperation::new(ArrayType::new_static(DataType::F8E4M3FN, [4]), 0).unwrap());
        assert!(matches!(
            array_body(iota_fp8, &[]),
            Err(Error::Unsupported { operation: "iota", reason })
                if reason == "FP8 conversions require `f16`, `bf16`, or `f32` counterparts",
        ));

        let iota_fp4 = ArrayOperation::IotaLike(IotaLikeOperation::new(0, DataType::F4E2M1FN).unwrap());
        let fp4_exemplar = ArrayType::new_static(DataType::F32, [4]);
        let fp4_output = ArrayType::new_static(DataType::F4E2M1FN, [4]);
        let dummy = Expression::dimension(0);
        assert!(matches!(
            empty_lowering(10).array(&iota_fp4, &[&dummy], &[fp4_exemplar], &fp4_output),
            Err(Error::Unsupported { operation: "iota_like", reason })
                if reason
                    == "canonical FP4 uses byte-per-value storage whereas packed cuTile FP4 requires an explicit \
                        storage and rounding contract",
        ));
    }

    #[test]
    fn test_lowering_array_extrema_and_clamp() {
        let f32_five = ArrayType::new_static(DataType::F32, [5]);
        assert_eq!(
            array_body(ArrayOperation::Min(MinOperation::new()), &[f32_five.clone(), f32_five.clone()]).unwrap(),
            indoc! {"
                %2 = cmpf not_equal unordered %0, %0 : tile<8xf32> -> tile<8xi1>
                %3 = cmpf not_equal unordered %1, %1 : tile<8xf32> -> tile<8xi1>
                %4 = minf %0, %1 : tile<8xf32>
                %5 = select %3, %1, %4 : tile<8xi1>, tile<8xf32>
                %6 = select %2, %0, %5 : tile<8xi1>, tile<8xf32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Max(MaxOperation::new()), &[f32_five.clone(), f32_five]).unwrap(),
            indoc! {"
                %2 = cmpf not_equal unordered %0, %0 : tile<8xf32> -> tile<8xi1>
                %3 = cmpf not_equal unordered %1, %1 : tile<8xf32> -> tile<8xi1>
                %4 = maxf %0, %1 : tile<8xf32>
                %5 = select %3, %1, %4 : tile<8xi1>, tile<8xf32>
                %6 = select %2, %0, %5 : tile<8xi1>, tile<8xf32>
            "},
        );

        // NaN-propagating floating-point extrema evaluate each operand expression once instead of re-emitting it.
        let scalar_f32 = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(scalar_f32.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(scalar_f32.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(scalar_f32, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let single_emission: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;
            let sum = context.bind(ArrayOperation::Add(AddOperation::new()), vec![], &[left, right.clone()])?.remove(0);
            let minimum = context.bind(ArrayOperation::Min(MinOperation::new()), vec![], &[sum, right])?.remove(0);
            references[2].write(&minimum)
        })
        .unwrap();
        assert_eq!(
            slice_body(lowered(&single_emission).text(), 0),
            indoc! {"
                %2 = addf %0, %1 : tile<f32>
                %3 = cmpf not_equal unordered %2, %2 : tile<f32> -> tile<i1>
                %4 = cmpf not_equal unordered %1, %1 : tile<f32> -> tile<i1>
                %5 = minf %2, %1 : tile<f32>
                %6 = select %4, %1, %5 : tile<i1>, tile<f32>
                %7 = select %3, %2, %6 : tile<i1>, tile<f32>
            "},
        );

        let boolean_four = ArrayType::new_static(DataType::Boolean, [4]);
        assert_eq!(
            array_body(ArrayOperation::Min(MinOperation::new()), &[boolean_four.clone(), boolean_four.clone()])
                .unwrap(),
            "%2 = andi %0, %1 : tile<4xi1>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Max(MaxOperation::new()), &[boolean_four.clone(), boolean_four]).unwrap(),
            "%2 = ori %0, %1 : tile<4xi1>\n",
        );
        assert_eq!(
            array_body(
                ArrayOperation::Min(MinOperation::new()),
                &[ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)],
            )
            .unwrap(),
            "%2 = mini %0, %1 signed : tile<i32>\n",
        );
        assert_eq!(
            array_body(
                ArrayOperation::Max(MaxOperation::new()),
                &[ArrayType::scalar(DataType::U16), ArrayType::scalar(DataType::U16)],
            )
            .unwrap(),
            "%2 = maxi %0, %1 unsigned : tile<i16>\n",
        );

        let clamp = ArrayOperation::Clamp(ClampOperation::new());
        let i32_scalar = ArrayType::scalar(DataType::I32);
        assert_eq!(
            array_body(clamp.clone(), &[i32_scalar.clone(), i32_scalar.clone(), i32_scalar]).unwrap(),
            indoc! {"
                %3 = maxi %1, %0 signed : tile<i32>
                %4 = mini %3, %2 signed : tile<i32>
            "},
        );
        let u32_scalar = ArrayType::scalar(DataType::U32);
        assert_eq!(
            array_body(clamp.clone(), &[u32_scalar.clone(), u32_scalar.clone(), u32_scalar]).unwrap(),
            indoc! {"
                %3 = maxi %1, %0 unsigned : tile<i32>
                %4 = mini %3, %2 unsigned : tile<i32>
            "},
        );
        let f32_scalar = ArrayType::scalar(DataType::F32);
        assert_eq!(
            array_body(clamp.clone(), &[f32_scalar.clone(), f32_scalar.clone(), f32_scalar]).unwrap(),
            indoc! {"
                %3 = cmpf not_equal unordered %1, %1 : tile<f32> -> tile<i1>
                %4 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %5 = maxf %1, %0 : tile<f32>
                %6 = select %4, %0, %5 : tile<i1>, tile<f32>
                %7 = select %3, %1, %6 : tile<i1>, tile<f32>
                %8 = cmpf not_equal unordered %7, %7 : tile<f32> -> tile<i1>
                %9 = cmpf not_equal unordered %2, %2 : tile<f32> -> tile<i1>
                %10 = minf %7, %2 : tile<f32>
                %11 = select %9, %2, %10 : tile<i1>, tile<f32>
                %12 = select %8, %7, %11 : tile<i1>, tile<f32>
            "},
        );

        let fp8_scalar = ArrayType::scalar(DataType::F8E4M3FN);
        assert!(matches!(
            array_body(clamp, &[fp8_scalar.clone(), fp8_scalar.clone(), fp8_scalar]),
            Err(Error::Unsupported { operation: "clamp", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));
    }

    #[test]
    fn test_lowering_array_sign_neg_abs() {
        let f32_scalar = ArrayType::scalar(DataType::F32);
        let i32_scalar = ArrayType::scalar(DataType::I32);
        let u16_scalar = ArrayType::scalar(DataType::U16);
        assert_eq!(
            array_body(ArrayOperation::Sign(SignOperation::new()), std::slice::from_ref(&f32_scalar)).unwrap(),
            indoc! {"
                %1 = constant <f32: 0.0> : tile<f32>
                %2 = constant <f32: 1.0> : tile<f32>
                %3 = negf %2 : tile<f32>
                %4 = cmpf greater_than ordered %0, %1 : tile<f32> -> tile<i1>
                %5 = cmpf less_than ordered %0, %1 : tile<f32> -> tile<i1>
                %6 = select %4, %2, %0 : tile<i1>, tile<f32>
                %7 = select %5, %3, %6 : tile<i1>, tile<f32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Sign(SignOperation::new()), std::slice::from_ref(&i32_scalar)).unwrap(),
            indoc! {"
                %1 = constant <i32: 0> : tile<i32>
                %2 = constant <i32: 1> : tile<i32>
                %3 = constant <i32: -1> : tile<i32>
                %4 = cmpi greater_than %0, %1, signed : tile<i32> -> tile<i1>
                %5 = cmpi less_than %0, %1, signed : tile<i32> -> tile<i1>
                %6 = select %4, %2, %1 : tile<i1>, tile<i32>
                %7 = select %5, %3, %6 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Sign(SignOperation::new()), &[u16_scalar]).unwrap(),
            indoc! {"
                %1 = constant <i16: 0> : tile<i16>
                %2 = constant <i16: 1> : tile<i16>
                %3 = cmpi not_equal %0, %1, unsigned : tile<i16> -> tile<i1>
                %4 = select %3, %2, %1 : tile<i1>, tile<i16>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Neg(NegOperation::new()), std::slice::from_ref(&f32_scalar)).unwrap(),
            "%1 = negf %0 : tile<f32>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Neg(NegOperation::new()), std::slice::from_ref(&i32_scalar)).unwrap(),
            "%1 = negi %0 {overflow = 0} : tile<i32>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Abs(AbsOperation::new()), &[f32_scalar]).unwrap(),
            "%1 = absf %0 : tile<f32>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Abs(AbsOperation::new()), &[i32_scalar]).unwrap(),
            "%1 = absi %0 : tile<i32>\n",
        );
    }

    #[test]
    fn test_lowering_array_arithmetic() {
        let f32_scalar = ArrayType::scalar(DataType::F32);
        for (operation, expected) in [
            (ArrayOperation::Add(AddOperation::new()), "%2 = addf %0, %1 : tile<f32>\n"),
            (ArrayOperation::Sub(SubOperation::new()), "%2 = subf %0, %1 : tile<f32>\n"),
            (ArrayOperation::Mul(MulOperation::new()), "%2 = mulf %0, %1 : tile<f32>\n"),
            (ArrayOperation::Div(DivOperation::new()), "%2 = divf %0, %1 : tile<f32>\n"),
            (ArrayOperation::Rem(RemOperation::new()), "%2 = remf %0, %1 : tile<f32>\n"),
        ] {
            assert_eq!(array_body(operation, &[f32_scalar.clone(), f32_scalar.clone()]).unwrap(), expected);
        }

        let i32_scalar = ArrayType::scalar(DataType::I32);
        let u32_scalar = ArrayType::scalar(DataType::U32);
        assert_eq!(
            array_body(
                ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
                &[i32_scalar.clone(), i32_scalar.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = subi %0, %1 : tile<i32>
                %3 = constant <i32: 0> : tile<i32>
                %4 = xori %0, %1 : tile<i32>
                %5 = xori %0, %2 : tile<i32>
                %6 = andi %4, %5 : tile<i32>
                %7 = cmpi less_than %6, %3, signed : tile<i32> -> tile<i1>
                %8 = cmpi less_than %0, %3, signed : tile<i32> -> tile<i1>
                %9 = constant <i32: -2147483648> : tile<i32>
                %10 = constant <i32: 2147483647> : tile<i32>
                %11 = select %8, %9, %10 : tile<i1>, tile<i32>
                %12 = select %7, %11, %2 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
                &[u32_scalar.clone(), u32_scalar.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = subi %0, %1 : tile<i32>
                %3 = constant <i32: 0> : tile<i32>
                %4 = cmpi greater_than %0, %1, unsigned : tile<i32> -> tile<i1>
                %5 = select %4, %2, %3 : tile<i1>, tile<i32>
            "},
        );

        // Integer `Div` and `Rem` guard zero divisors and signed `MIN / -1` before the hardware division op.
        assert_eq!(
            array_body(ArrayOperation::Div(DivOperation::new()), &[i32_scalar.clone(), i32_scalar.clone()]).unwrap(),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = constant <i32: 1> : tile<i32>
                %4 = cmpi equal %1, %2, signed : tile<i32> -> tile<i1>
                %5 = constant <i32: -2147483648> : tile<i32>
                %6 = constant <i32: -1> : tile<i32>
                %7 = cmpi equal %0, %5, signed : tile<i32> -> tile<i1>
                %8 = cmpi equal %1, %6, signed : tile<i32> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = ori %4, %9 : tile<i1>
                %11 = select %10, %3, %1 : tile<i1>, tile<i32>
                %12 = divi %0, %11 signed : tile<i32>
                %13 = constant <i32: -1> : tile<i32>
                %14 = select %4, %13, %12 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Div(DivOperation::new()), &[u32_scalar.clone(), u32_scalar.clone()]).unwrap(),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = constant <i32: 1> : tile<i32>
                %4 = cmpi equal %1, %2, unsigned : tile<i32> -> tile<i1>
                %5 = select %4, %3, %1 : tile<i1>, tile<i32>
                %6 = divi %0, %5 unsigned : tile<i32>
                %7 = constant <i32: -1> : tile<i32>
                %8 = select %4, %7, %6 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Rem(RemOperation::new()), &[i32_scalar.clone(), i32_scalar]).unwrap(),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = constant <i32: 1> : tile<i32>
                %4 = cmpi equal %1, %2, signed : tile<i32> -> tile<i1>
                %5 = constant <i32: -2147483648> : tile<i32>
                %6 = constant <i32: -1> : tile<i32>
                %7 = cmpi equal %0, %5, signed : tile<i32> -> tile<i1>
                %8 = cmpi equal %1, %6, signed : tile<i32> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = ori %4, %9 : tile<i1>
                %11 = select %10, %3, %1 : tile<i1>, tile<i32>
                %12 = remi %0, %11 signed : tile<i32>
                %13 = select %4, %0, %12 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Rem(RemOperation::new()), &[u32_scalar.clone(), u32_scalar]).unwrap(),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = constant <i32: 1> : tile<i32>
                %4 = cmpi equal %1, %2, unsigned : tile<i32> -> tile<i1>
                %5 = select %4, %3, %1 : tile<i1>, tile<i32>
                %6 = remi %0, %5 unsigned : tile<i32>
                %7 = select %4, %0, %6 : tile<i1>, tile<i32>
            "},
        );

        let i8_scalar = ArrayType::scalar(DataType::I8);
        let u8_scalar = ArrayType::scalar(DataType::U8);
        assert_eq!(
            array_body(
                ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
                &[i8_scalar.clone(), i8_scalar.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = subi %0, %1 : tile<i8>
                %3 = constant <i8: 0> : tile<i8>
                %4 = xori %0, %1 : tile<i8>
                %5 = xori %0, %2 : tile<i8>
                %6 = andi %4, %5 : tile<i8>
                %7 = cmpi less_than %6, %3, signed : tile<i8> -> tile<i1>
                %8 = cmpi less_than %0, %3, signed : tile<i8> -> tile<i1>
                %9 = constant <i8: -128> : tile<i8>
                %10 = constant <i8: 127> : tile<i8>
                %11 = select %8, %9, %10 : tile<i1>, tile<i8>
                %12 = select %7, %11, %2 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
                &[u8_scalar.clone(), u8_scalar.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = subi %0, %1 : tile<i8>
                %3 = constant <i8: 0> : tile<i8>
                %4 = cmpi greater_than %0, %1, unsigned : tile<i8> -> tile<i1>
                %5 = select %4, %2, %3 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Div(DivOperation::new()), &[i8_scalar.clone(), i8_scalar.clone()]).unwrap(),
            indoc! {"
                %2 = constant <i8: 0> : tile<i8>
                %3 = constant <i8: 1> : tile<i8>
                %4 = cmpi equal %1, %2, signed : tile<i8> -> tile<i1>
                %5 = constant <i8: -128> : tile<i8>
                %6 = constant <i8: -1> : tile<i8>
                %7 = cmpi equal %0, %5, signed : tile<i8> -> tile<i1>
                %8 = cmpi equal %1, %6, signed : tile<i8> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = ori %4, %9 : tile<i1>
                %11 = select %10, %3, %1 : tile<i1>, tile<i8>
                %12 = divi %0, %11 signed : tile<i8>
                %13 = constant <i8: -1> : tile<i8>
                %14 = select %4, %13, %12 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Div(DivOperation::new()), &[u8_scalar.clone(), u8_scalar.clone()]).unwrap(),
            indoc! {"
                %2 = constant <i8: 0> : tile<i8>
                %3 = constant <i8: 1> : tile<i8>
                %4 = cmpi equal %1, %2, unsigned : tile<i8> -> tile<i1>
                %5 = select %4, %3, %1 : tile<i1>, tile<i8>
                %6 = divi %0, %5 unsigned : tile<i8>
                %7 = constant <i8: -1> : tile<i8>
                %8 = select %4, %7, %6 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Rem(RemOperation::new()), &[i8_scalar.clone(), i8_scalar]).unwrap(),
            indoc! {"
                %2 = constant <i8: 0> : tile<i8>
                %3 = constant <i8: 1> : tile<i8>
                %4 = cmpi equal %1, %2, signed : tile<i8> -> tile<i1>
                %5 = constant <i8: -128> : tile<i8>
                %6 = constant <i8: -1> : tile<i8>
                %7 = cmpi equal %0, %5, signed : tile<i8> -> tile<i1>
                %8 = cmpi equal %1, %6, signed : tile<i8> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = ori %4, %9 : tile<i1>
                %11 = select %10, %3, %1 : tile<i1>, tile<i8>
                %12 = remi %0, %11 signed : tile<i8>
                %13 = select %4, %0, %12 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Rem(RemOperation::new()), &[u8_scalar.clone(), u8_scalar]).unwrap(),
            indoc! {"
                %2 = constant <i8: 0> : tile<i8>
                %3 = constant <i8: 1> : tile<i8>
                %4 = cmpi equal %1, %2, unsigned : tile<i8> -> tile<i1>
                %5 = select %4, %3, %1 : tile<i1>, tile<i8>
                %6 = remi %0, %5 unsigned : tile<i8>
                %7 = select %4, %0, %6 : tile<i1>, tile<i8>
            "},
        );
    }

    #[test]
    fn test_lowering_array_elementary_functions() {
        let f32_scalar = ArrayType::scalar(DataType::F32);
        assert_eq!(
            array_body(ArrayOperation::Pow(PowOperation::new()), &[f32_scalar.clone(), f32_scalar.clone()]).unwrap(),
            "%2 = pow %0, %1 : tile<f32>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Atan2(Atan2Operation::new()), &[f32_scalar.clone(), f32_scalar.clone()])
                .unwrap(),
            "%2 = atan2 %0, %1 : tile<f32>\n",
        );

        for (operation, expected) in [
            (ArrayOperation::Sqrt(SqrtOperation::new()), "%1 = sqrt %0 : tile<f32>\n"),
            (ArrayOperation::Rsqrt(RsqrtOperation::new()), "%1 = rsqrt %0 : tile<f32>\n"),
            (ArrayOperation::Sin(SinOperation::new()), "%1 = sin %0 : tile<f32>\n"),
            (ArrayOperation::Cos(CosOperation::new()), "%1 = cos %0 : tile<f32>\n"),
            (ArrayOperation::Tan(TanOperation::new()), "%1 = tan %0 : tile<f32>\n"),
            (ArrayOperation::Tanh(TanhOperation::new()), "%1 = tanh %0 {rounding_mode = 5} : tile<f32>\n"),
            (ArrayOperation::Exp(ExpOperation::new()), "%1 = exp %0 {rounding_mode = 5} : tile<f32>\n"),
            (
                ArrayOperation::Exp(ExpOperation::new().with_accuracy(Accuracy::Highest)),
                "%1 = exp %0 {rounding_mode = 5} : tile<f32>\n",
            ),
            (ArrayOperation::Log(LogOperation::new()), "%1 = log %0 : tile<f32>\n"),
            (ArrayOperation::Floor(FloorOperation::new()), "%1 = floor %0 : tile<f32>\n"),
            (ArrayOperation::Ceil(CeilOperation::new()), "%1 = ceil %0 : tile<f32>\n"),
        ] {
            assert_eq!(array_body(operation, std::slice::from_ref(&f32_scalar)).unwrap(), expected);
        }

        assert_eq!(
            array_body(ArrayOperation::ExpM1(ExpM1Operation::new()), std::slice::from_ref(&f32_scalar)).unwrap(),
            indoc! {"
                %1 = constant <f32: 1.0> : tile<f32>
                %2 = constant <f32: 0.5> : tile<f32>
                %3 = constant <f32: 2.0> : tile<f32>
                %4 = exp %0 {rounding_mode = 5} : tile<f32>
                %5 = subf %4, %1 : tile<f32>
                %6 = cmpf equal ordered %4, %1 : tile<f32> -> tile<i1>
                %7 = cmpf greater_than ordered %4, %2 : tile<f32> -> tile<i1>
                %8 = cmpf less_than ordered %4, %3 : tile<f32> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = log %4 : tile<f32>
                %11 = divf %0, %10 : tile<f32>
                %12 = mulf %5, %11 : tile<f32>
                %13 = select %9, %12, %5 : tile<i1>, tile<f32>
                %14 = select %6, %0, %13 : tile<i1>, tile<f32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Ln1p(Ln1pOperation::new()), &[ArrayType::scalar(DataType::F16)]).unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f16> -> tile<f32>
                %2 = constant <f32: 1.0> : tile<f32>
                %3 = constant <f32: inf> : tile<f32>
                %4 = addf %2, %1 : tile<f32>
                %5 = subf %4, %2 : tile<f32>
                %6 = log %4 : tile<f32>
                %7 = divf %1, %5 : tile<f32>
                %8 = mulf %6, %7 : tile<f32>
                %9 = cmpf equal ordered %4, %3 : tile<f32> -> tile<i1>
                %10 = cmpf equal ordered %4, %2 : tile<f32> -> tile<i1>
                %11 = select %9, %6, %8 : tile<i1>, tile<f32>
                %12 = select %10, %1, %11 : tile<i1>, tile<f32>
                %13 = ftof %12 : tile<f32> -> tile<f16>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Logistic(LogisticOperation::new()), std::slice::from_ref(&f32_scalar)).unwrap(),
            indoc! {"
                %1 = absf %0 : tile<f32>
                %2 = negf %1 : tile<f32>
                %3 = exp %2 {rounding_mode = 5} : tile<f32>
                %4 = constant <f32: 0.0> : tile<f32>
                %5 = constant <f32: 1.0> : tile<f32>
                %6 = cmpf greater_than_or_equal ordered %0, %4 : tile<f32> -> tile<i1>
                %7 = select %6, %5, %3 : tile<i1>, tile<f32>
                %8 = addf %5, %3 : tile<f32>
                %9 = divf %7, %8 : tile<f32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Logistic(LogisticOperation::new()), &[ArrayType::scalar(DataType::F16)])
                .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f16> -> tile<f32>
                %2 = absf %1 : tile<f32>
                %3 = negf %2 : tile<f32>
                %4 = exp %3 {rounding_mode = 5} : tile<f32>
                %5 = constant <f32: 0.0> : tile<f32>
                %6 = constant <f32: 1.0> : tile<f32>
                %7 = cmpf greater_than_or_equal ordered %1, %5 : tile<f32> -> tile<i1>
                %8 = select %7, %6, %4 : tile<i1>, tile<f32>
                %9 = addf %6, %4 : tile<f32>
                %10 = divf %8, %9 : tile<f32>
                %11 = ftof %10 : tile<f32> -> tile<f16>
            "},
        );

        let tolerance = Accuracy::Tolerance(Tolerance::new(0.0, 1e-8, 0).unwrap());
        for (name, operation) in [
            ("sqrt", ArrayOperation::Sqrt(SqrtOperation::new().with_accuracy(tolerance))),
            ("rsqrt", ArrayOperation::Rsqrt(RsqrtOperation::new().with_accuracy(tolerance))),
            ("sin", ArrayOperation::Sin(SinOperation::new().with_accuracy(tolerance))),
            ("cos", ArrayOperation::Cos(CosOperation::new().with_accuracy(tolerance))),
            ("tan", ArrayOperation::Tan(TanOperation::new().with_accuracy(tolerance))),
            ("tanh", ArrayOperation::Tanh(TanhOperation::new().with_accuracy(tolerance))),
            ("exp", ArrayOperation::Exp(ExpOperation::new().with_accuracy(tolerance))),
            ("exp_m1", ArrayOperation::ExpM1(ExpM1Operation::new().with_accuracy(tolerance))),
            ("log", ArrayOperation::Log(LogOperation::new().with_accuracy(tolerance))),
            ("ln_1p", ArrayOperation::Ln1p(Ln1pOperation::new().with_accuracy(tolerance))),
            ("logistic", ArrayOperation::Logistic(LogisticOperation::new().with_accuracy(tolerance))),
        ] {
            assert!(matches!(
                array_body(operation, std::slice::from_ref(&f32_scalar)),
                Err(Error::Unsupported { operation: actual, reason })
                    if actual == name && reason == "cuTile has no qualified error tolerance",
            ));
        }
    }

    #[test]
    fn test_lowering_array_bitwise() {
        assert_eq!(
            array_body(ArrayOperation::Not(NotOperation::new()), &[ArrayType::new_static(DataType::Boolean, [3])])
                .unwrap(),
            indoc! {"
                %1 = constant <i1: 1> : tile<i1>
                %2 = reshape %1 : tile<i1> -> tile<1xi1>
                %3 = broadcast %2 : tile<1xi1> -> tile<4xi1>
                %4 = xori %0, %3 : tile<4xi1>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Not(NotOperation::new()), &[ArrayType::new_static(DataType::I32, [3])]).unwrap(),
            indoc! {"
                %1 = constant <i32: -1> : tile<i32>
                %2 = reshape %1 : tile<i32> -> tile<1xi32>
                %3 = broadcast %2 : tile<1xi32> -> tile<4xi32>
                %4 = xori %0, %3 : tile<4xi32>
            "},
        );
        // Bitwise complement broadcasts a scalar all-ones constant rather than materializing a dense tile literal.
        let large_i64 = ArrayType::new_static(DataType::I64, [1024, 1024]);
        let large_not: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![KernelParameter::whole_array(large_i64, KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap(),
            |(references, _)| {
                let context = references[0].context().clone();
                let value = references[0].read()?;
                let inverted = context.bind(ArrayOperation::Not(NotOperation::new()), vec![], &[value])?;
                references[0].write(&inverted[0])
            },
        )
        .unwrap();
        assert!(
            lower(
                &large_not.verify().unwrap(),
                Target::new(12, 1).unwrap(),
                &Options::default().with_maximum_instructions(16).unwrap(),
                &KernelSchedule::default(),
            )
            .is_ok(),
        );
        let boolean_scalar = ArrayType::scalar(DataType::Boolean);
        let u16_scalar = ArrayType::scalar(DataType::U16);
        for (operation, boolean_expected, integer_expected) in [
            (
                ArrayOperation::And(AndOperation::new()),
                "%2 = andi %0, %1 : tile<i1>\n",
                "%2 = andi %0, %1 : tile<i16>\n",
            ),
            (ArrayOperation::Or(OrOperation::new()), "%2 = ori %0, %1 : tile<i1>\n", "%2 = ori %0, %1 : tile<i16>\n"),
            (
                ArrayOperation::Xor(XorOperation::new()),
                "%2 = xori %0, %1 : tile<i1>\n",
                "%2 = xori %0, %1 : tile<i16>\n",
            ),
        ] {
            assert_eq!(
                array_body(operation.clone(), &[boolean_scalar.clone(), boolean_scalar.clone()]).unwrap(),
                boolean_expected,
            );
            assert_eq!(array_body(operation, &[u16_scalar.clone(), u16_scalar.clone()]).unwrap(), integer_expected);
        }
    }

    #[test]
    fn test_lowering_array_reduce() {
        for (r#type, kind) in [
            (ArrayType::scalar(DataType::F16), ReductionKind::Sum),
            (ArrayType::new_static(DataType::F32, [3]), ReductionKind::Max),
            (ArrayType::scalar(DataType::I32), ReductionKind::Min),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![], kind));
            assert_eq!(array_body(operation, &[r#type]).unwrap(), "");
        }

        // Narrow `f16` and `bf16` sums accumulate in `f32` and round once to the output element type.
        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0, 1], ReductionKind::Sum)),
                &[ArrayType::new_static(DataType::F16, [2, 2])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = reshape %1 : tile<2xi32> -> tile<2x1xi32>
                %3 = iota : tile<2xi32>
                %4 = reshape %3 : tile<2xi32> -> tile<1x2xi32>
                %5 = constant <i32: 2> : tile<i32>
                %6 = reshape %5 : tile<i32> -> tile<1x1xi32>
                %7 = broadcast %6 : tile<1x1xi32> -> tile<2x1xi32>
                %8 = cmpi less_than %2, %7, signed : tile<2x1xi32> -> tile<2x1xi1>
                %9 = constant <i32: 2> : tile<i32>
                %10 = reshape %9 : tile<i32> -> tile<1x1xi32>
                %11 = broadcast %10 : tile<1x1xi32> -> tile<1x2xi32>
                %12 = cmpi less_than %4, %11, signed : tile<1x2xi32> -> tile<1x2xi1>
                %13 = broadcast %8 : tile<2x1xi1> -> tile<2x2xi1>
                %14 = broadcast %12 : tile<1x2xi1> -> tile<2x2xi1>
                %15 = andi %13, %14 : tile<2x2xi1>
                %16 = ftof %0 : tile<2x2xf16> -> tile<2x2xf32>
                %17 = constant <f32: 0.0> : tile<f32>
                %18 = reshape %17 : tile<f32> -> tile<1x1xf32>
                %19 = broadcast %18 : tile<1x1xf32> -> tile<2x2xf32>
                %20 = select %15, %16, %19 : tile<2x2xi1>, tile<2x2xf32>
                %21 = reduce %20 dim=1 identities=[0] : tile<2x2xf32> -> tile<2xf32> {
                ^bb0(%22: tile<f32>, %23: tile<f32>):
                  %24 = addf %22, %23 : tile<f32>
                  yield %24 : tile<f32>
                }
                %25 = reduce %21 dim=0 identities=[0] : tile<2xf32> -> tile<f32> {
                ^bb0(%26: tile<f32>, %27: tile<f32>):
                  %28 = addf %26, %27 : tile<f32>
                  yield %28 : tile<f32>
                }
                %29 = ftof %25 : tile<f32> -> tile<f16>
            "},
        );

        // Floating-point extrema reuse the logical mask and operand once and reduce NaN presence over `tile<...xi1>`.
        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Min)),
                &[ArrayType::new_static(DataType::F32, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<4xi32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                %6 = constant <f32: inf> : tile<f32>
                %7 = reshape %6 : tile<f32> -> tile<1xf32>
                %8 = broadcast %7 : tile<1xf32> -> tile<4xf32>
                %9 = select %5, %0, %8 : tile<4xi1>, tile<4xf32>
                %10 = cmpf not_equal unordered %0, %0 : tile<4xf32> -> tile<4xi1>
                %11 = andi %5, %10 : tile<4xi1>
                %12 = reduce %9 dim=0 identities=[inf] : tile<4xf32> -> tile<f32> {
                ^bb0(%13: tile<f32>, %14: tile<f32>):
                  %15 = minf %13, %14 : tile<f32>
                  yield %15 : tile<f32>
                }
                %16 = reduce %11 dim=0 identities=[0] : tile<4xi1> -> tile<i1> {
                ^bb0(%17: tile<i1>, %18: tile<i1>):
                  %19 = ori %17, %18 : tile<i1>
                  yield %19 : tile<i1>
                }
                %20 = constant <f32: nan> : tile<f32>
                %21 = select %16, %20, %12 : tile<i1>, tile<f32>
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Product)),
                &[ArrayType::new_static(DataType::F32, [2])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = constant <i32: 2> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<2xi32>
                %5 = cmpi less_than %1, %4, signed : tile<2xi32> -> tile<2xi1>
                %6 = constant <f32: 1.0> : tile<f32>
                %7 = reshape %6 : tile<f32> -> tile<1xf32>
                %8 = broadcast %7 : tile<1xf32> -> tile<2xf32>
                %9 = select %5, %0, %8 : tile<2xi1>, tile<2xf32>
                %10 = reduce %9 dim=0 identities=[1] : tile<2xf32> -> tile<f32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = mulf %11, %12 : tile<f32>
                  yield %13 : tile<f32>
                }
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Max)),
                &[ArrayType::new_static(DataType::U16, [2])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = constant <i32: 2> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<2xi32>
                %5 = cmpi less_than %1, %4, signed : tile<2xi32> -> tile<2xi1>
                %6 = constant <i16: 0> : tile<i16>
                %7 = reshape %6 : tile<i16> -> tile<1xi16>
                %8 = broadcast %7 : tile<1xi16> -> tile<2xi16>
                %9 = select %5, %0, %8 : tile<2xi1>, tile<2xi16>
                %10 = reduce %9 dim=0 identities=[0] : tile<2xi16> -> tile<i16> {
                ^bb0(%11: tile<i16>, %12: tile<i16>):
                  %13 = maxi %11, %12 unsigned : tile<i16>
                  yield %13 : tile<i16>
                }
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Min)),
                &[ArrayType::new_static(DataType::I8, [2])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = constant <i32: 2> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<2xi32>
                %5 = cmpi less_than %1, %4, signed : tile<2xi32> -> tile<2xi1>
                %6 = constant <i8: 127> : tile<i8>
                %7 = reshape %6 : tile<i8> -> tile<1xi8>
                %8 = broadcast %7 : tile<1xi8> -> tile<2xi8>
                %9 = select %5, %0, %8 : tile<2xi1>, tile<2xi8>
                %10 = reduce %9 dim=0 identities=[127] : tile<2xi8> -> tile<i8> {
                ^bb0(%11: tile<i8>, %12: tile<i8>):
                  %13 = mini %11, %12 signed : tile<i8>
                  yield %13 : tile<i8>
                }
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::All)),
                &[ArrayType::new_static(DataType::Boolean, [2])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = constant <i32: 2> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<2xi32>
                %5 = cmpi less_than %1, %4, signed : tile<2xi32> -> tile<2xi1>
                %6 = constant <i1: 1> : tile<i1>
                %7 = reshape %6 : tile<i1> -> tile<1xi1>
                %8 = broadcast %7 : tile<1xi1> -> tile<2xi1>
                %9 = select %5, %0, %8 : tile<2xi1>, tile<2xi1>
                %10 = reduce %9 dim=0 identities=[1] : tile<2xi1> -> tile<i1> {
                ^bb0(%11: tile<i1>, %12: tile<i1>):
                  %13 = andi %11, %12 : tile<i1>
                  yield %13 : tile<i1>
                }
            "},
        );

        for (kind, input_type, expected_reason) in [
            (
                ReductionKind::Mean,
                ArrayType::new_static(DataType::F32, [2]),
                "reduction kind is outside the cuTile subset",
            ),
            (
                ReductionKind::LogSumExp,
                ArrayType::new_static(DataType::F32, [2]),
                "reduction kind is outside the cuTile subset",
            ),
            (
                ReductionKind::Max,
                ArrayType::new_static(DataType::F8E4M3FN, [2]),
                "FP8 reductions require explicit widening",
            ),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind));
            assert!(matches!(
                array_body(operation, &[input_type]),
                Err(Error::Unsupported { operation: "reduce", reason }) if reason == expected_reason,
            ));
        }

        let mesh = LogicalMesh::new(vec![]).unwrap();
        let sharded_input = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        let requested = ArrayOperation::Reduce(
            ReduceOperation::new(vec![0], ReductionKind::Sum)
                .with_output_sharding(Sharding::replicated(mesh, 0))
                .unwrap(),
        );
        let sharded_output = requested.infer_output_types(std::slice::from_ref(&sharded_input), &[]).unwrap().remove(0);
        assert!(fragment_definition(&requested, std::slice::from_ref(&sharded_input), &sharded_output).is_none());
        let dummy = Expression::dimension(0);
        assert!(matches!(
            empty_lowering(10).array(&requested, &[&dummy], &[sharded_input], &sharded_output),
            Err(Error::Unsupported { operation: "reduce", reason }) if reason == "output shardings are unsupported",
        ));
    }

    #[test]
    fn test_lowering_array_cumulative() {
        assert_eq!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Sum)),
                &[ArrayType::new_static(DataType::I32, [4])],
            )
            .unwrap(),
            indoc! {"
                %1 = scan %0 dim=0 reverse=false identities=[0] : tile<4xi32> -> tile<4xi32> {
                ^bb0(%2: tile<i32>, %3: tile<i32>):
                  %4 = addi %2, %3 : tile<i32>
                  yield %4 : tile<i32>
                }
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Sum)),
                &[ArrayType::new_static(DataType::F32, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<4xi32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                %6 = constant <f32: -0.0> : tile<f32>
                %7 = reshape %6 : tile<f32> -> tile<1xf32>
                %8 = broadcast %7 : tile<1xf32> -> tile<4xf32>
                %9 = select %5, %0, %8 : tile<4xi1>, tile<4xf32>
                %10 = scan %9 dim=0 reverse=false identities=[0] : tile<4xf32> -> tile<4xf32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = addf %11, %12 : tile<f32>
                  yield %13 : tile<f32>
                }
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Product).with_reverse(true)),
                &[ArrayType::new_static(DataType::U16, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<4xi32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                %6 = constant <i16: 1> : tile<i16>
                %7 = reshape %6 : tile<i16> -> tile<1xi16>
                %8 = broadcast %7 : tile<1xi16> -> tile<4xi16>
                %9 = select %5, %0, %8 : tile<4xi1>, tile<4xi16>
                %10 = scan %9 dim=0 reverse=true identities=[1] : tile<4xi16> -> tile<4xi16> {
                ^bb0(%11: tile<i16>, %12: tile<i16>):
                  %13 = muli %11, %12 : tile<i16>
                  yield %13 : tile<i16>
                }
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Max)),
                &[ArrayType::new_static(DataType::F32, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<4xi32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                %6 = constant <f32: -inf> : tile<f32>
                %7 = reshape %6 : tile<f32> -> tile<1xf32>
                %8 = broadcast %7 : tile<1xf32> -> tile<4xf32>
                %9 = select %5, %0, %8 : tile<4xi1>, tile<4xf32>
                %10 = scan %9 dim=0 reverse=false identities=[-inf] : tile<4xf32> -> tile<4xf32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = maxf %11, %12 : tile<f32>
                  yield %13 : tile<f32>
                }
                %14 = cmpf not_equal unordered %0, %0 : tile<4xf32> -> tile<4xi1>
                %15 = andi %5, %14 : tile<4xi1>
                %16 = scan %15 dim=0 reverse=false identities=[0] : tile<4xi1> -> tile<4xi1> {
                ^bb0(%17: tile<i1>, %18: tile<i1>):
                  %19 = ori %17, %18 : tile<i1>
                  yield %19 : tile<i1>
                }
                %20 = constant <f32: nan> : tile<f32>
                %21 = reshape %20 : tile<f32> -> tile<1xf32>
                %22 = broadcast %21 : tile<1xf32> -> tile<4xf32>
                %23 = select %16, %22, %10 : tile<4xi1>, tile<4xf32>
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Min).with_reverse(true)),
                &[ArrayType::new_static(DataType::F32, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<4xi32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                %6 = constant <f32: inf> : tile<f32>
                %7 = reshape %6 : tile<f32> -> tile<1xf32>
                %8 = broadcast %7 : tile<1xf32> -> tile<4xf32>
                %9 = select %5, %0, %8 : tile<4xi1>, tile<4xf32>
                %10 = scan %9 dim=0 reverse=true identities=[inf] : tile<4xf32> -> tile<4xf32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = minf %11, %12 : tile<f32>
                  yield %13 : tile<f32>
                }
                %14 = cmpf not_equal unordered %0, %0 : tile<4xf32> -> tile<4xi1>
                %15 = andi %5, %14 : tile<4xi1>
                %16 = scan %15 dim=0 reverse=true identities=[0] : tile<4xi1> -> tile<4xi1> {
                ^bb0(%17: tile<i1>, %18: tile<i1>):
                  %19 = ori %17, %18 : tile<i1>
                  yield %19 : tile<i1>
                }
                %20 = constant <f32: nan> : tile<f32>
                %21 = reshape %20 : tile<f32> -> tile<1xf32>
                %22 = broadcast %21 : tile<1xf32> -> tile<4xf32>
                %23 = select %16, %22, %10 : tile<4xi1>, tile<4xf32>
            "},
        );

        assert!(matches!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::LogSumExp)),
                &[ArrayType::new_static(DataType::F32, [4])],
            ),
            Err(Error::Unsupported { operation: "cumulative", reason })
                if reason == "cumulative `log_sum_exp` is outside the cuTile subset",
        ));
        assert!(matches!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Max)),
                &[ArrayType::new_static(DataType::F8E4M3FN, [4])],
            ),
            Err(Error::Unsupported { operation: "cumulative", reason })
                if reason == "FP8 cumulative scans require explicit widening",
        ));
    }

    #[test]
    fn test_lowering_array_dot() {
        assert_eq!(
            array_body(
                ArrayOperation::Dot(DotOperation::matmul()),
                &[ArrayType::new_static(DataType::F16, [1, 2]), ArrayType::new_static(DataType::F16, [2, 1])],
            )
            .unwrap(),
            indoc! {"
                %2 = iota : tile<1xi32>
                %3 = reshape %2 : tile<1xi32> -> tile<1x1xi32>
                %4 = iota : tile<2xi32>
                %5 = reshape %4 : tile<2xi32> -> tile<1x2xi32>
                %6 = iota : tile<2xi32>
                %7 = reshape %6 : tile<2xi32> -> tile<2x1xi32>
                %8 = iota : tile<1xi32>
                %9 = reshape %8 : tile<1xi32> -> tile<1x1xi32>
                %10 = constant <i32: 1> : tile<i32>
                %11 = reshape %10 : tile<i32> -> tile<1x1xi32>
                %12 = cmpi less_than %3, %11, signed : tile<1x1xi32> -> tile<1x1xi1>
                %13 = constant <i32: 2> : tile<i32>
                %14 = reshape %13 : tile<i32> -> tile<1x1xi32>
                %15 = broadcast %14 : tile<1x1xi32> -> tile<1x2xi32>
                %16 = cmpi less_than %5, %15, signed : tile<1x2xi32> -> tile<1x2xi1>
                %17 = broadcast %12 : tile<1x1xi1> -> tile<1x2xi1>
                %18 = andi %17, %16 : tile<1x2xi1>
                %19 = constant <f16: 0.0> : tile<f16>
                %20 = reshape %19 : tile<f16> -> tile<1x1xf16>
                %21 = broadcast %20 : tile<1x1xf16> -> tile<1x2xf16>
                %22 = select %18, %0, %21 : tile<1x2xi1>, tile<1x2xf16>
                %23 = constant <i32: 2> : tile<i32>
                %24 = reshape %23 : tile<i32> -> tile<1x1xi32>
                %25 = broadcast %24 : tile<1x1xi32> -> tile<2x1xi32>
                %26 = cmpi less_than %7, %25, signed : tile<2x1xi32> -> tile<2x1xi1>
                %27 = constant <i32: 1> : tile<i32>
                %28 = reshape %27 : tile<i32> -> tile<1x1xi32>
                %29 = cmpi less_than %9, %28, signed : tile<1x1xi32> -> tile<1x1xi1>
                %30 = broadcast %29 : tile<1x1xi1> -> tile<2x1xi1>
                %31 = andi %26, %30 : tile<2x1xi1>
                %32 = constant <f16: 0.0> : tile<f16>
                %33 = reshape %32 : tile<f16> -> tile<1x1xf16>
                %34 = broadcast %33 : tile<1x1xf16> -> tile<2x1xf16>
                %35 = select %31, %1, %34 : tile<2x1xi1>, tile<2x1xf16>
                %36 = constant <f32: 0.0> : tile<1x1xf32>
                %37 = mmaf %22, %35, %36 : tile<1x2xf16>, tile<2x1xf16>, tile<1x1xf32>
                %38 = ftof %37 : tile<1x1xf32> -> tile<1x1xf16>
            "},
        );

        let f32_one = ArrayType::new_static(DataType::F32, [1, 1]);
        assert_eq!(
            array_body(
                ArrayOperation::Dot(DotOperation::matmul().with_precision(DotAlgorithmPreset::TF32_TF32_F32)),
                &[f32_one.clone(), f32_one.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = iota : tile<1xi32>
                %3 = reshape %2 : tile<1xi32> -> tile<1x1xi32>
                %4 = iota : tile<1xi32>
                %5 = reshape %4 : tile<1xi32> -> tile<1x1xi32>
                %6 = iota : tile<1xi32>
                %7 = reshape %6 : tile<1xi32> -> tile<1x1xi32>
                %8 = iota : tile<1xi32>
                %9 = reshape %8 : tile<1xi32> -> tile<1x1xi32>
                %10 = constant <i32: 1> : tile<i32>
                %11 = reshape %10 : tile<i32> -> tile<1x1xi32>
                %12 = cmpi less_than %3, %11, signed : tile<1x1xi32> -> tile<1x1xi1>
                %13 = constant <i32: 1> : tile<i32>
                %14 = reshape %13 : tile<i32> -> tile<1x1xi32>
                %15 = cmpi less_than %5, %14, signed : tile<1x1xi32> -> tile<1x1xi1>
                %16 = andi %12, %15 : tile<1x1xi1>
                %17 = constant <f32: 0.0> : tile<f32>
                %18 = reshape %17 : tile<f32> -> tile<1x1xf32>
                %19 = select %16, %0, %18 : tile<1x1xi1>, tile<1x1xf32>
                %20 = ftof %19 : tile<1x1xf32> -> tile<1x1xtf32>
                %21 = constant <i32: 1> : tile<i32>
                %22 = reshape %21 : tile<i32> -> tile<1x1xi32>
                %23 = cmpi less_than %7, %22, signed : tile<1x1xi32> -> tile<1x1xi1>
                %24 = constant <i32: 1> : tile<i32>
                %25 = reshape %24 : tile<i32> -> tile<1x1xi32>
                %26 = cmpi less_than %9, %25, signed : tile<1x1xi32> -> tile<1x1xi1>
                %27 = andi %23, %26 : tile<1x1xi1>
                %28 = constant <f32: 0.0> : tile<f32>
                %29 = reshape %28 : tile<f32> -> tile<1x1xf32>
                %30 = select %27, %1, %29 : tile<1x1xi1>, tile<1x1xf32>
                %31 = ftof %30 : tile<1x1xf32> -> tile<1x1xtf32>
                %32 = constant <f32: 0.0> : tile<1x1xf32>
                %33 = mmaf %20, %31, %32 : tile<1x1xtf32>, tile<1x1xtf32>, tile<1x1xf32>
            "},
        );

        let f16_precision_expected = indoc! {"
            %2 = iota : tile<1xi32>
            %3 = reshape %2 : tile<1xi32> -> tile<1x1xi32>
            %4 = iota : tile<1xi32>
            %5 = reshape %4 : tile<1xi32> -> tile<1x1xi32>
            %6 = iota : tile<1xi32>
            %7 = reshape %6 : tile<1xi32> -> tile<1x1xi32>
            %8 = iota : tile<1xi32>
            %9 = reshape %8 : tile<1xi32> -> tile<1x1xi32>
            %10 = constant <i32: 1> : tile<i32>
            %11 = reshape %10 : tile<i32> -> tile<1x1xi32>
            %12 = cmpi less_than %3, %11, signed : tile<1x1xi32> -> tile<1x1xi1>
            %13 = constant <i32: 1> : tile<i32>
            %14 = reshape %13 : tile<i32> -> tile<1x1xi32>
            %15 = cmpi less_than %5, %14, signed : tile<1x1xi32> -> tile<1x1xi1>
            %16 = andi %12, %15 : tile<1x1xi1>
            %17 = ftof %0 : tile<1x1xf32> -> tile<1x1xf16>
            %18 = constant <f16: 0.0> : tile<f16>
            %19 = reshape %18 : tile<f16> -> tile<1x1xf16>
            %20 = select %16, %17, %19 : tile<1x1xi1>, tile<1x1xf16>
            %21 = constant <i32: 1> : tile<i32>
            %22 = reshape %21 : tile<i32> -> tile<1x1xi32>
            %23 = cmpi less_than %7, %22, signed : tile<1x1xi32> -> tile<1x1xi1>
            %24 = constant <i32: 1> : tile<i32>
            %25 = reshape %24 : tile<i32> -> tile<1x1xi32>
            %26 = cmpi less_than %9, %25, signed : tile<1x1xi32> -> tile<1x1xi1>
            %27 = andi %23, %26 : tile<1x1xi1>
            %28 = ftof %1 : tile<1x1xf32> -> tile<1x1xf16>
            %29 = constant <f16: 0.0> : tile<f16>
            %30 = reshape %29 : tile<f16> -> tile<1x1xf16>
            %31 = select %27, %28, %30 : tile<1x1xi1>, tile<1x1xf16>
            %32 = constant <f32: 0.0> : tile<1x1xf32>
            %33 = mmaf %20, %31, %32 : tile<1x1xf16>, tile<1x1xf16>, tile<1x1xf32>
        "};
        assert_eq!(
            array_body(
                ArrayOperation::Dot(DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_F32)),
                &[f32_one.clone(), f32_one.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = iota : tile<1xi32>
                %3 = reshape %2 : tile<1xi32> -> tile<1x1xi32>
                %4 = iota : tile<1xi32>
                %5 = reshape %4 : tile<1xi32> -> tile<1x1xi32>
                %6 = iota : tile<1xi32>
                %7 = reshape %6 : tile<1xi32> -> tile<1x1xi32>
                %8 = iota : tile<1xi32>
                %9 = reshape %8 : tile<1xi32> -> tile<1x1xi32>
                %10 = constant <i32: 1> : tile<i32>
                %11 = reshape %10 : tile<i32> -> tile<1x1xi32>
                %12 = cmpi less_than %3, %11, signed : tile<1x1xi32> -> tile<1x1xi1>
                %13 = constant <i32: 1> : tile<i32>
                %14 = reshape %13 : tile<i32> -> tile<1x1xi32>
                %15 = cmpi less_than %5, %14, signed : tile<1x1xi32> -> tile<1x1xi1>
                %16 = andi %12, %15 : tile<1x1xi1>
                %17 = ftof %0 : tile<1x1xf32> -> tile<1x1xbf16>
                %18 = constant <bf16: 0.0> : tile<bf16>
                %19 = reshape %18 : tile<bf16> -> tile<1x1xbf16>
                %20 = select %16, %17, %19 : tile<1x1xi1>, tile<1x1xbf16>
                %21 = constant <i32: 1> : tile<i32>
                %22 = reshape %21 : tile<i32> -> tile<1x1xi32>
                %23 = cmpi less_than %7, %22, signed : tile<1x1xi32> -> tile<1x1xi1>
                %24 = constant <i32: 1> : tile<i32>
                %25 = reshape %24 : tile<i32> -> tile<1x1xi32>
                %26 = cmpi less_than %9, %25, signed : tile<1x1xi32> -> tile<1x1xi1>
                %27 = andi %23, %26 : tile<1x1xi1>
                %28 = ftof %1 : tile<1x1xf32> -> tile<1x1xbf16>
                %29 = constant <bf16: 0.0> : tile<bf16>
                %30 = reshape %29 : tile<bf16> -> tile<1x1xbf16>
                %31 = select %27, %28, %30 : tile<1x1xi1>, tile<1x1xbf16>
                %32 = constant <f32: 0.0> : tile<1x1xf32>
                %33 = mmaf %20, %31, %32 : tile<1x1xbf16>, tile<1x1xbf16>, tile<1x1xf32>
            "},
        );
        for precision in [
            DotPrecision::from(DotAlgorithmPreset::F16_F16_F32),
            DotPrecision::from(DotAlgorithm::new(DataType::F16, DataType::F16, DataType::F32)),
        ] {
            let dot = ArrayOperation::Dot(DotOperation::matmul().with_precision(precision));
            assert_eq!(array_body(dot, &[f32_one.clone(), f32_one.clone()]).unwrap(), f16_precision_expected);
        }

        // Batched rank-3 contractions, transposed contractions, vector inner products, and power-of-two multi-axis
        // flattenings lower to one `mmaf` instruction.
        let batched = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
        let bf16_batched = ArrayType::new_static(DataType::BF16, [2, 2, 2]);
        assert_eq!(
            array_body(ArrayOperation::Dot(DotOperation::new(batched)), &[bf16_batched.clone(), bf16_batched]).unwrap(),
            indoc! {"
                %2 = iota : tile<2xi32>
                %3 = reshape %2 : tile<2xi32> -> tile<2x1x1xi32>
                %4 = iota : tile<2xi32>
                %5 = reshape %4 : tile<2xi32> -> tile<1x2x1xi32>
                %6 = iota : tile<2xi32>
                %7 = reshape %6 : tile<2xi32> -> tile<1x1x2xi32>
                %8 = iota : tile<2xi32>
                %9 = reshape %8 : tile<2xi32> -> tile<2x1x1xi32>
                %10 = iota : tile<2xi32>
                %11 = reshape %10 : tile<2xi32> -> tile<1x2x1xi32>
                %12 = iota : tile<2xi32>
                %13 = reshape %12 : tile<2xi32> -> tile<1x1x2xi32>
                %14 = constant <i32: 2> : tile<i32>
                %15 = reshape %14 : tile<i32> -> tile<1x1x1xi32>
                %16 = broadcast %15 : tile<1x1x1xi32> -> tile<2x1x1xi32>
                %17 = cmpi less_than %3, %16, signed : tile<2x1x1xi32> -> tile<2x1x1xi1>
                %18 = constant <i32: 2> : tile<i32>
                %19 = reshape %18 : tile<i32> -> tile<1x1x1xi32>
                %20 = broadcast %19 : tile<1x1x1xi32> -> tile<1x2x1xi32>
                %21 = cmpi less_than %5, %20, signed : tile<1x2x1xi32> -> tile<1x2x1xi1>
                %22 = broadcast %17 : tile<2x1x1xi1> -> tile<2x2x1xi1>
                %23 = broadcast %21 : tile<1x2x1xi1> -> tile<2x2x1xi1>
                %24 = andi %22, %23 : tile<2x2x1xi1>
                %25 = constant <i32: 2> : tile<i32>
                %26 = reshape %25 : tile<i32> -> tile<1x1x1xi32>
                %27 = broadcast %26 : tile<1x1x1xi32> -> tile<1x1x2xi32>
                %28 = cmpi less_than %7, %27, signed : tile<1x1x2xi32> -> tile<1x1x2xi1>
                %29 = broadcast %24 : tile<2x2x1xi1> -> tile<2x2x2xi1>
                %30 = broadcast %28 : tile<1x1x2xi1> -> tile<2x2x2xi1>
                %31 = andi %29, %30 : tile<2x2x2xi1>
                %32 = constant <bf16: 0.0> : tile<bf16>
                %33 = reshape %32 : tile<bf16> -> tile<1x1x1xbf16>
                %34 = broadcast %33 : tile<1x1x1xbf16> -> tile<2x2x2xbf16>
                %35 = select %31, %0, %34 : tile<2x2x2xi1>, tile<2x2x2xbf16>
                %36 = constant <i32: 2> : tile<i32>
                %37 = reshape %36 : tile<i32> -> tile<1x1x1xi32>
                %38 = broadcast %37 : tile<1x1x1xi32> -> tile<2x1x1xi32>
                %39 = cmpi less_than %9, %38, signed : tile<2x1x1xi32> -> tile<2x1x1xi1>
                %40 = constant <i32: 2> : tile<i32>
                %41 = reshape %40 : tile<i32> -> tile<1x1x1xi32>
                %42 = broadcast %41 : tile<1x1x1xi32> -> tile<1x2x1xi32>
                %43 = cmpi less_than %11, %42, signed : tile<1x2x1xi32> -> tile<1x2x1xi1>
                %44 = broadcast %39 : tile<2x1x1xi1> -> tile<2x2x1xi1>
                %45 = broadcast %43 : tile<1x2x1xi1> -> tile<2x2x1xi1>
                %46 = andi %44, %45 : tile<2x2x1xi1>
                %47 = constant <i32: 2> : tile<i32>
                %48 = reshape %47 : tile<i32> -> tile<1x1x1xi32>
                %49 = broadcast %48 : tile<1x1x1xi32> -> tile<1x1x2xi32>
                %50 = cmpi less_than %13, %49, signed : tile<1x1x2xi32> -> tile<1x1x2xi1>
                %51 = broadcast %46 : tile<2x2x1xi1> -> tile<2x2x2xi1>
                %52 = broadcast %50 : tile<1x1x2xi1> -> tile<2x2x2xi1>
                %53 = andi %51, %52 : tile<2x2x2xi1>
                %54 = constant <bf16: 0.0> : tile<bf16>
                %55 = reshape %54 : tile<bf16> -> tile<1x1x1xbf16>
                %56 = broadcast %55 : tile<1x1x1xbf16> -> tile<2x2x2xbf16>
                %57 = select %53, %1, %56 : tile<2x2x2xi1>, tile<2x2x2xbf16>
                %58 = constant <f32: 0.0> : tile<2x2x2xf32>
                %59 = mmaf %35, %57, %58 : tile<2x2x2xbf16>, tile<2x2x2xbf16>, tile<2x2x2xf32>
                %60 = ftof %59 : tile<2x2x2xf32> -> tile<2x2x2xbf16>
            "},
        );
        let transposed = DotDimensionNumbers::new(vec![0], vec![1], vec![], vec![]);
        assert_eq!(
            array_body(
                ArrayOperation::Dot(DotOperation::new(transposed)),
                &[ArrayType::new_static(DataType::F32, [2, 1]), ArrayType::new_static(DataType::F32, [1, 2])],
            )
            .unwrap(),
            indoc! {"
                %2 = iota : tile<2xi32>
                %3 = reshape %2 : tile<2xi32> -> tile<2x1xi32>
                %4 = iota : tile<1xi32>
                %5 = reshape %4 : tile<1xi32> -> tile<1x1xi32>
                %6 = iota : tile<1xi32>
                %7 = reshape %6 : tile<1xi32> -> tile<1x1xi32>
                %8 = iota : tile<2xi32>
                %9 = reshape %8 : tile<2xi32> -> tile<1x2xi32>
                %10 = constant <i32: 2> : tile<i32>
                %11 = reshape %10 : tile<i32> -> tile<1x1xi32>
                %12 = broadcast %11 : tile<1x1xi32> -> tile<2x1xi32>
                %13 = cmpi less_than %3, %12, signed : tile<2x1xi32> -> tile<2x1xi1>
                %14 = constant <i32: 1> : tile<i32>
                %15 = reshape %14 : tile<i32> -> tile<1x1xi32>
                %16 = cmpi less_than %5, %15, signed : tile<1x1xi32> -> tile<1x1xi1>
                %17 = broadcast %16 : tile<1x1xi1> -> tile<2x1xi1>
                %18 = andi %13, %17 : tile<2x1xi1>
                %19 = constant <f32: 0.0> : tile<f32>
                %20 = reshape %19 : tile<f32> -> tile<1x1xf32>
                %21 = broadcast %20 : tile<1x1xf32> -> tile<2x1xf32>
                %22 = select %18, %0, %21 : tile<2x1xi1>, tile<2x1xf32>
                %23 = constant <i32: 1> : tile<i32>
                %24 = reshape %23 : tile<i32> -> tile<1x1xi32>
                %25 = cmpi less_than %7, %24, signed : tile<1x1xi32> -> tile<1x1xi1>
                %26 = constant <i32: 2> : tile<i32>
                %27 = reshape %26 : tile<i32> -> tile<1x1xi32>
                %28 = broadcast %27 : tile<1x1xi32> -> tile<1x2xi32>
                %29 = cmpi less_than %9, %28, signed : tile<1x2xi32> -> tile<1x2xi1>
                %30 = broadcast %25 : tile<1x1xi1> -> tile<1x2xi1>
                %31 = andi %30, %29 : tile<1x2xi1>
                %32 = constant <f32: 0.0> : tile<f32>
                %33 = reshape %32 : tile<f32> -> tile<1x1xf32>
                %34 = broadcast %33 : tile<1x1xf32> -> tile<1x2xf32>
                %35 = select %31, %1, %34 : tile<1x2xi1>, tile<1x2xf32>
                %36 = permute %22 [1, 0] : tile<2x1xf32> -> tile<1x2xf32>
                %37 = permute %35 [1, 0] : tile<1x2xf32> -> tile<2x1xf32>
                %38 = constant <f32: 0.0> : tile<1x1xf32>
                %39 = mmaf %36, %37, %38 : tile<1x2xf32>, tile<2x1xf32>, tile<1x1xf32>
            "},
        );
        let inner = DotDimensionNumbers::inner_product();
        let f32_vector = ArrayType::new_static(DataType::F32, [4]);
        assert_eq!(
            array_body(ArrayOperation::Dot(DotOperation::new(inner)), &[f32_vector.clone(), f32_vector]).unwrap(),
            indoc! {"
                %2 = iota : tile<4xi32>
                %3 = iota : tile<4xi32>
                %4 = constant <i32: 4> : tile<i32>
                %5 = reshape %4 : tile<i32> -> tile<1xi32>
                %6 = broadcast %5 : tile<1xi32> -> tile<4xi32>
                %7 = cmpi less_than %2, %6, signed : tile<4xi32> -> tile<4xi1>
                %8 = constant <f32: 0.0> : tile<f32>
                %9 = reshape %8 : tile<f32> -> tile<1xf32>
                %10 = broadcast %9 : tile<1xf32> -> tile<4xf32>
                %11 = select %7, %0, %10 : tile<4xi1>, tile<4xf32>
                %12 = constant <i32: 4> : tile<i32>
                %13 = reshape %12 : tile<i32> -> tile<1xi32>
                %14 = broadcast %13 : tile<1xi32> -> tile<4xi32>
                %15 = cmpi less_than %3, %14, signed : tile<4xi32> -> tile<4xi1>
                %16 = constant <f32: 0.0> : tile<f32>
                %17 = reshape %16 : tile<f32> -> tile<1xf32>
                %18 = broadcast %17 : tile<1xf32> -> tile<4xf32>
                %19 = select %15, %1, %18 : tile<4xi1>, tile<4xf32>
                %20 = reshape %11 : tile<4xf32> -> tile<1x4xf32>
                %21 = reshape %19 : tile<4xf32> -> tile<4x1xf32>
                %22 = constant <f32: 0.0> : tile<1x1xf32>
                %23 = mmaf %20, %21, %22 : tile<1x4xf32>, tile<4x1xf32>, tile<1x1xf32>
                %24 = reshape %23 : tile<1x1xf32> -> tile<f32>
            "},
        );
        let flattened = DotDimensionNumbers::new(vec![1, 2], vec![0, 1], vec![], vec![]);
        let f32_cube = ArrayType::new_static(DataType::F32, [2, 2, 2]);
        assert_eq!(
            array_body(ArrayOperation::Dot(DotOperation::new(flattened)), &[f32_cube.clone(), f32_cube]).unwrap(),
            indoc! {"
                %2 = iota : tile<2xi32>
                %3 = reshape %2 : tile<2xi32> -> tile<2x1x1xi32>
                %4 = iota : tile<2xi32>
                %5 = reshape %4 : tile<2xi32> -> tile<1x2x1xi32>
                %6 = iota : tile<2xi32>
                %7 = reshape %6 : tile<2xi32> -> tile<1x1x2xi32>
                %8 = iota : tile<2xi32>
                %9 = reshape %8 : tile<2xi32> -> tile<2x1x1xi32>
                %10 = iota : tile<2xi32>
                %11 = reshape %10 : tile<2xi32> -> tile<1x2x1xi32>
                %12 = iota : tile<2xi32>
                %13 = reshape %12 : tile<2xi32> -> tile<1x1x2xi32>
                %14 = constant <i32: 2> : tile<i32>
                %15 = reshape %14 : tile<i32> -> tile<1x1x1xi32>
                %16 = broadcast %15 : tile<1x1x1xi32> -> tile<2x1x1xi32>
                %17 = cmpi less_than %3, %16, signed : tile<2x1x1xi32> -> tile<2x1x1xi1>
                %18 = constant <i32: 2> : tile<i32>
                %19 = reshape %18 : tile<i32> -> tile<1x1x1xi32>
                %20 = broadcast %19 : tile<1x1x1xi32> -> tile<1x2x1xi32>
                %21 = cmpi less_than %5, %20, signed : tile<1x2x1xi32> -> tile<1x2x1xi1>
                %22 = broadcast %17 : tile<2x1x1xi1> -> tile<2x2x1xi1>
                %23 = broadcast %21 : tile<1x2x1xi1> -> tile<2x2x1xi1>
                %24 = andi %22, %23 : tile<2x2x1xi1>
                %25 = constant <i32: 2> : tile<i32>
                %26 = reshape %25 : tile<i32> -> tile<1x1x1xi32>
                %27 = broadcast %26 : tile<1x1x1xi32> -> tile<1x1x2xi32>
                %28 = cmpi less_than %7, %27, signed : tile<1x1x2xi32> -> tile<1x1x2xi1>
                %29 = broadcast %24 : tile<2x2x1xi1> -> tile<2x2x2xi1>
                %30 = broadcast %28 : tile<1x1x2xi1> -> tile<2x2x2xi1>
                %31 = andi %29, %30 : tile<2x2x2xi1>
                %32 = constant <f32: 0.0> : tile<f32>
                %33 = reshape %32 : tile<f32> -> tile<1x1x1xf32>
                %34 = broadcast %33 : tile<1x1x1xf32> -> tile<2x2x2xf32>
                %35 = select %31, %0, %34 : tile<2x2x2xi1>, tile<2x2x2xf32>
                %36 = constant <i32: 2> : tile<i32>
                %37 = reshape %36 : tile<i32> -> tile<1x1x1xi32>
                %38 = broadcast %37 : tile<1x1x1xi32> -> tile<2x1x1xi32>
                %39 = cmpi less_than %9, %38, signed : tile<2x1x1xi32> -> tile<2x1x1xi1>
                %40 = constant <i32: 2> : tile<i32>
                %41 = reshape %40 : tile<i32> -> tile<1x1x1xi32>
                %42 = broadcast %41 : tile<1x1x1xi32> -> tile<1x2x1xi32>
                %43 = cmpi less_than %11, %42, signed : tile<1x2x1xi32> -> tile<1x2x1xi1>
                %44 = broadcast %39 : tile<2x1x1xi1> -> tile<2x2x1xi1>
                %45 = broadcast %43 : tile<1x2x1xi1> -> tile<2x2x1xi1>
                %46 = andi %44, %45 : tile<2x2x1xi1>
                %47 = constant <i32: 2> : tile<i32>
                %48 = reshape %47 : tile<i32> -> tile<1x1x1xi32>
                %49 = broadcast %48 : tile<1x1x1xi32> -> tile<1x1x2xi32>
                %50 = cmpi less_than %13, %49, signed : tile<1x1x2xi32> -> tile<1x1x2xi1>
                %51 = broadcast %46 : tile<2x2x1xi1> -> tile<2x2x2xi1>
                %52 = broadcast %50 : tile<1x1x2xi1> -> tile<2x2x2xi1>
                %53 = andi %51, %52 : tile<2x2x2xi1>
                %54 = constant <f32: 0.0> : tile<f32>
                %55 = reshape %54 : tile<f32> -> tile<1x1x1xf32>
                %56 = broadcast %55 : tile<1x1x1xf32> -> tile<2x2x2xf32>
                %57 = select %53, %1, %56 : tile<2x2x2xi1>, tile<2x2x2xf32>
                %58 = reshape %35 : tile<2x2x2xf32> -> tile<2x4xf32>
                %59 = reshape %57 : tile<2x2x2xf32> -> tile<4x2xf32>
                %60 = constant <f32: 0.0> : tile<2x2xf32>
                %61 = mmaf %58, %59, %60 : tile<2x4xf32>, tile<4x2xf32>, tile<2x2xf32>
            "},
        );

        // FP8 `mmaf` passes target validation on `sm_90`+ and is rejected on `sm_80`, including contractions with
        // default precision that round back to FP8.
        let fp8_matrix = ArrayType::new_static(DataType::F8E4M3FN, [2, 2]);
        let fp8_default = ArrayOperation::Dot(DotOperation::matmul());
        assert_eq!(
            array_body_on(fp8_default, &[fp8_matrix.clone(), fp8_matrix.clone()], Target::new(9, 0).unwrap()).unwrap(),
            indoc! {"
                %2 = iota : tile<2xi32>
                %3 = reshape %2 : tile<2xi32> -> tile<2x1xi32>
                %4 = iota : tile<2xi32>
                %5 = reshape %4 : tile<2xi32> -> tile<1x2xi32>
                %6 = iota : tile<2xi32>
                %7 = reshape %6 : tile<2xi32> -> tile<2x1xi32>
                %8 = iota : tile<2xi32>
                %9 = reshape %8 : tile<2xi32> -> tile<1x2xi32>
                %10 = constant <i32: 2> : tile<i32>
                %11 = reshape %10 : tile<i32> -> tile<1x1xi32>
                %12 = broadcast %11 : tile<1x1xi32> -> tile<2x1xi32>
                %13 = cmpi less_than %3, %12, signed : tile<2x1xi32> -> tile<2x1xi1>
                %14 = constant <i32: 2> : tile<i32>
                %15 = reshape %14 : tile<i32> -> tile<1x1xi32>
                %16 = broadcast %15 : tile<1x1xi32> -> tile<1x2xi32>
                %17 = cmpi less_than %5, %16, signed : tile<1x2xi32> -> tile<1x2xi1>
                %18 = broadcast %13 : tile<2x1xi1> -> tile<2x2xi1>
                %19 = broadcast %17 : tile<1x2xi1> -> tile<2x2xi1>
                %20 = andi %18, %19 : tile<2x2xi1>
                %21 = constant <f8e4m3fn: 0> : tile<f8e4m3fn>
                %22 = reshape %21 : tile<f8e4m3fn> -> tile<1x1xf8e4m3fn>
                %23 = broadcast %22 : tile<1x1xf8e4m3fn> -> tile<2x2xf8e4m3fn>
                %24 = select %20, %0, %23 : tile<2x2xi1>, tile<2x2xf8e4m3fn>
                %25 = constant <i32: 2> : tile<i32>
                %26 = reshape %25 : tile<i32> -> tile<1x1xi32>
                %27 = broadcast %26 : tile<1x1xi32> -> tile<2x1xi32>
                %28 = cmpi less_than %7, %27, signed : tile<2x1xi32> -> tile<2x1xi1>
                %29 = constant <i32: 2> : tile<i32>
                %30 = reshape %29 : tile<i32> -> tile<1x1xi32>
                %31 = broadcast %30 : tile<1x1xi32> -> tile<1x2xi32>
                %32 = cmpi less_than %9, %31, signed : tile<1x2xi32> -> tile<1x2xi1>
                %33 = broadcast %28 : tile<2x1xi1> -> tile<2x2xi1>
                %34 = broadcast %32 : tile<1x2xi1> -> tile<2x2xi1>
                %35 = andi %33, %34 : tile<2x2xi1>
                %36 = constant <f8e4m3fn: 0> : tile<f8e4m3fn>
                %37 = reshape %36 : tile<f8e4m3fn> -> tile<1x1xf8e4m3fn>
                %38 = broadcast %37 : tile<1x1xf8e4m3fn> -> tile<2x2xf8e4m3fn>
                %39 = select %35, %1, %38 : tile<2x2xi1>, tile<2x2xf8e4m3fn>
                %40 = constant <f32: 0.0> : tile<2x2xf32>
                %41 = mmaf %24, %39, %40 : tile<2x2xf8e4m3fn>, tile<2x2xf8e4m3fn>, tile<2x2xf32>
                %42 = ftof %41 : tile<2x2xf32> -> tile<2x2xf8e4m3fn>
                %43 = bitcast %42 : tile<2x2xf8e4m3fn> -> tile<2x2xi8>
                %44 = bitcast %41 : tile<2x2xf32> -> tile<2x2xi32>
                %45 = constant <i32: -2147483648> : tile<i32>
                %46 = reshape %45 : tile<i32> -> tile<1x1xi32>
                %47 = broadcast %46 : tile<1x1xi32> -> tile<2x2xi32>
                %48 = andi %44, %47 : tile<2x2xi32>
                %49 = constant <i32: 0> : tile<i32>
                %50 = reshape %49 : tile<i32> -> tile<1x1xi32>
                %51 = broadcast %50 : tile<1x1xi32> -> tile<2x2xi32>
                %52 = cmpi not_equal %48, %51, unsigned : tile<2x2xi32> -> tile<2x2xi1>
                %53 = cmpf not_equal unordered %41, %41 : tile<2x2xf32> -> tile<2x2xi1>
                %54 = absf %41 : tile<2x2xf32>
                %55 = constant <f32: 464.0> : tile<f32>
                %56 = reshape %55 : tile<f32> -> tile<1x1xf32>
                %57 = broadcast %56 : tile<1x1xf32> -> tile<2x2xf32>
                %58 = cmpf greater_than ordered %54, %57 : tile<2x2xf32> -> tile<2x2xi1>
                %59 = ori %58, %53 : tile<2x2xi1>
                %60 = constant <i8: 127> : tile<i8>
                %61 = constant <i8: -1> : tile<i8>
                %62 = reshape %61 : tile<i8> -> tile<1x1xi8>
                %63 = broadcast %62 : tile<1x1xi8> -> tile<2x2xi8>
                %64 = reshape %60 : tile<i8> -> tile<1x1xi8>
                %65 = broadcast %64 : tile<1x1xi8> -> tile<2x2xi8>
                %66 = select %52, %63, %65 : tile<2x2xi1>, tile<2x2xi8>
                %67 = select %59, %66, %43 : tile<2x2xi1>, tile<2x2xi8>
                %68 = bitcast %67 : tile<2x2xi8> -> tile<2x2xf8e4m3fn>
            "},
        );
        let fp8_dot = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F32));
        assert_eq!(
            array_body_on(fp8_dot.clone(), &[fp8_matrix.clone(), fp8_matrix.clone()], Target::new(9, 0).unwrap())
                .unwrap(),
            indoc! {"
                %2 = iota : tile<2xi32>
                %3 = reshape %2 : tile<2xi32> -> tile<2x1xi32>
                %4 = iota : tile<2xi32>
                %5 = reshape %4 : tile<2xi32> -> tile<1x2xi32>
                %6 = iota : tile<2xi32>
                %7 = reshape %6 : tile<2xi32> -> tile<2x1xi32>
                %8 = iota : tile<2xi32>
                %9 = reshape %8 : tile<2xi32> -> tile<1x2xi32>
                %10 = constant <i32: 2> : tile<i32>
                %11 = reshape %10 : tile<i32> -> tile<1x1xi32>
                %12 = broadcast %11 : tile<1x1xi32> -> tile<2x1xi32>
                %13 = cmpi less_than %3, %12, signed : tile<2x1xi32> -> tile<2x1xi1>
                %14 = constant <i32: 2> : tile<i32>
                %15 = reshape %14 : tile<i32> -> tile<1x1xi32>
                %16 = broadcast %15 : tile<1x1xi32> -> tile<1x2xi32>
                %17 = cmpi less_than %5, %16, signed : tile<1x2xi32> -> tile<1x2xi1>
                %18 = broadcast %13 : tile<2x1xi1> -> tile<2x2xi1>
                %19 = broadcast %17 : tile<1x2xi1> -> tile<2x2xi1>
                %20 = andi %18, %19 : tile<2x2xi1>
                %21 = constant <f8e4m3fn: 0> : tile<f8e4m3fn>
                %22 = reshape %21 : tile<f8e4m3fn> -> tile<1x1xf8e4m3fn>
                %23 = broadcast %22 : tile<1x1xf8e4m3fn> -> tile<2x2xf8e4m3fn>
                %24 = select %20, %0, %23 : tile<2x2xi1>, tile<2x2xf8e4m3fn>
                %25 = constant <i32: 2> : tile<i32>
                %26 = reshape %25 : tile<i32> -> tile<1x1xi32>
                %27 = broadcast %26 : tile<1x1xi32> -> tile<2x1xi32>
                %28 = cmpi less_than %7, %27, signed : tile<2x1xi32> -> tile<2x1xi1>
                %29 = constant <i32: 2> : tile<i32>
                %30 = reshape %29 : tile<i32> -> tile<1x1xi32>
                %31 = broadcast %30 : tile<1x1xi32> -> tile<1x2xi32>
                %32 = cmpi less_than %9, %31, signed : tile<1x2xi32> -> tile<1x2xi1>
                %33 = broadcast %28 : tile<2x1xi1> -> tile<2x2xi1>
                %34 = broadcast %32 : tile<1x2xi1> -> tile<2x2xi1>
                %35 = andi %33, %34 : tile<2x2xi1>
                %36 = constant <f8e4m3fn: 0> : tile<f8e4m3fn>
                %37 = reshape %36 : tile<f8e4m3fn> -> tile<1x1xf8e4m3fn>
                %38 = broadcast %37 : tile<1x1xf8e4m3fn> -> tile<2x2xf8e4m3fn>
                %39 = select %35, %1, %38 : tile<2x2xi1>, tile<2x2xf8e4m3fn>
                %40 = constant <f32: 0.0> : tile<2x2xf32>
                %41 = mmaf %24, %39, %40 : tile<2x2xf8e4m3fn>, tile<2x2xf8e4m3fn>, tile<2x2xf32>
            "},
        );
        assert!(matches!(
            array_body_on(fp8_dot, &[fp8_matrix.clone(), fp8_matrix], Target::new(8, 0).unwrap()),
            Err(Error::Unsupported { operation: "kernel_call", reason }) if reason.contains("sm_90"),
        ));

        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        let scaled = ScaledDotOperation::new(DotDimensionNumbers::matmul(), DataType::F32, false, false);
        assert!(matches!(
            array_body(ArrayOperation::ScaledDot(scaled), &[matrix.clone(), matrix.clone()]),
            Err(Error::Unsupported { operation: "scaled_dot", reason })
                if reason
                    == "canonical low-precision byte storage and scaled-dot rounding are not interchangeable with \
                        packed cuTile `mmaf_scaled`",
        ));

        assert!(matches!(
            array_body(
                ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F64)),
                &[matrix.clone(), matrix.clone()],
            ),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "unsupported cuTile MMA accumulation type",
        ));

        // `BF16_BF16_BF16` accumulates in `f32` on tensor cores and rounds once to `bf16` after accumulation.
        let bf16_one = ArrayType::new_static(DataType::BF16, [1, 1]);
        assert_eq!(
            array_body(
                ArrayOperation::Dot(DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_BF16)),
                &[bf16_one.clone(), bf16_one],
            )
            .unwrap(),
            indoc! {"
                %2 = iota : tile<1xi32>
                %3 = reshape %2 : tile<1xi32> -> tile<1x1xi32>
                %4 = iota : tile<1xi32>
                %5 = reshape %4 : tile<1xi32> -> tile<1x1xi32>
                %6 = iota : tile<1xi32>
                %7 = reshape %6 : tile<1xi32> -> tile<1x1xi32>
                %8 = iota : tile<1xi32>
                %9 = reshape %8 : tile<1xi32> -> tile<1x1xi32>
                %10 = constant <i32: 1> : tile<i32>
                %11 = reshape %10 : tile<i32> -> tile<1x1xi32>
                %12 = cmpi less_than %3, %11, signed : tile<1x1xi32> -> tile<1x1xi1>
                %13 = constant <i32: 1> : tile<i32>
                %14 = reshape %13 : tile<i32> -> tile<1x1xi32>
                %15 = cmpi less_than %5, %14, signed : tile<1x1xi32> -> tile<1x1xi1>
                %16 = andi %12, %15 : tile<1x1xi1>
                %17 = constant <bf16: 0.0> : tile<bf16>
                %18 = reshape %17 : tile<bf16> -> tile<1x1xbf16>
                %19 = select %16, %0, %18 : tile<1x1xi1>, tile<1x1xbf16>
                %20 = constant <i32: 1> : tile<i32>
                %21 = reshape %20 : tile<i32> -> tile<1x1xi32>
                %22 = cmpi less_than %7, %21, signed : tile<1x1xi32> -> tile<1x1xi1>
                %23 = constant <i32: 1> : tile<i32>
                %24 = reshape %23 : tile<i32> -> tile<1x1xi32>
                %25 = cmpi less_than %9, %24, signed : tile<1x1xi32> -> tile<1x1xi1>
                %26 = andi %22, %25 : tile<1x1xi1>
                %27 = constant <bf16: 0.0> : tile<bf16>
                %28 = reshape %27 : tile<bf16> -> tile<1x1xbf16>
                %29 = select %26, %1, %28 : tile<1x1xi1>, tile<1x1xbf16>
                %30 = constant <f32: 0.0> : tile<1x1xf32>
                %31 = mmaf %19, %29, %30 : tile<1x1xbf16>, tile<1x1xbf16>, tile<1x1xf32>
                %32 = ftof %31 : tile<1x1xf32> -> tile<1x1xbf16>
            "},
        );
        let i8_matrix = ArrayType::new_static(DataType::I8, [2, 2]);
        assert!(matches!(
            array_body(ArrayOperation::Dot(DotOperation::matmul()), &[i8_matrix.clone(), i8_matrix]),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "unsupported cuTile MMA accumulation type",
        ));

        for precision in [
            DotPrecision::from(DotInputPrecision::High),
            DotPrecision::from(DotInputPrecision::Highest),
            DotPrecision::from((DotInputPrecision::Default, DotInputPrecision::Highest)),
            DotPrecision::from(DotAlgorithmPreset::F32_F32_F32),
            DotPrecision::from(DotAlgorithmPreset::BF16_BF16_F32_X3),
            DotPrecision::from(DotAlgorithm::new(DataType::F32, DataType::F32, DataType::F64)),
        ] {
            let expected = format!("precision `{precision}` has no qualified cuTile MMA conversion");
            let dot = ArrayOperation::Dot(DotOperation::matmul().with_precision(precision));
            assert!(matches!(
                array_body(dot, &[matrix.clone(), matrix.clone()]),
                Err(Error::Unsupported { operation: "dot", reason }) if reason == expected,
            ));
        }

        let mesh = LogicalMesh::new(vec![]).unwrap();
        let placement = Sharding::replicated(mesh, 2);
        let sharded = matrix.with_sharding(placement.clone()).unwrap();
        let requested = ArrayOperation::Dot(DotOperation::matmul().with_output_sharding(placement));
        let types = [sharded.clone(), sharded];
        let output = requested.infer_output_types(&types, &[]).unwrap().remove(0);
        assert!(fragment_definition(&requested, &types, &output).is_none());
        let dummy = Expression::dimension(0);
        assert!(matches!(
            empty_lowering(10).array(&requested, &[&dummy, &dummy], &types, &output),
            Err(Error::Unsupported { operation: "dot", reason }) if reason == "output shardings are unsupported",
        ));

        let ragged_cube = ArrayType::new_static(DataType::F32, [2, 3, 2]);
        let bad_flatten = DotDimensionNumbers::new(vec![1, 2], vec![0, 1], vec![], vec![]);
        assert!(matches!(
            array_body(
                ArrayOperation::Dot(DotOperation::new(bad_flatten)),
                &[ragged_cube, ArrayType::new_static(DataType::F32, [3, 2, 2])],
            ),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));
    }

    #[test]
    fn test_lowering_array_compare_and_select() {
        let f32_scalar = ArrayType::scalar(DataType::F32);
        for (direction, expected) in [
            (ComparisonDirection::Equal, "%2 = cmpf equal ordered %0, %1 : tile<f32> -> tile<i1>\n"),
            (ComparisonDirection::NotEqual, "%2 = cmpf not_equal unordered %0, %1 : tile<f32> -> tile<i1>\n"),
            (ComparisonDirection::LessThan, "%2 = cmpf less_than ordered %0, %1 : tile<f32> -> tile<i1>\n"),
            (
                ComparisonDirection::LessThanOrEqual,
                "%2 = cmpf less_than_or_equal ordered %0, %1 : tile<f32> -> tile<i1>\n",
            ),
            (ComparisonDirection::GreaterThan, "%2 = cmpf greater_than ordered %0, %1 : tile<f32> -> tile<i1>\n"),
            (
                ComparisonDirection::GreaterThanOrEqual,
                "%2 = cmpf greater_than_or_equal ordered %0, %1 : tile<f32> -> tile<i1>\n",
            ),
        ] {
            let operation = ArrayOperation::Compare(CompareOperation::new(direction));
            assert_eq!(array_body(operation, &[f32_scalar.clone(), f32_scalar.clone()]).unwrap(), expected);
        }

        let less = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
        assert_eq!(
            array_body(less.clone(), &[ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)]).unwrap(),
            "%2 = cmpi less_than %0, %1, signed : tile<i32> -> tile<i1>\n",
        );
        assert_eq!(
            array_body(less.clone(), &[ArrayType::scalar(DataType::U8), ArrayType::scalar(DataType::U8)]).unwrap(),
            "%2 = cmpi less_than %0, %1, unsigned : tile<i8> -> tile<i1>\n",
        );
        assert_eq!(
            array_body(less.clone(), &[ArrayType::scalar(DataType::Boolean), ArrayType::scalar(DataType::Boolean)])
                .unwrap(),
            "%2 = cmpi less_than %0, %1, unsigned : tile<i1> -> tile<i1>\n",
        );
        let fp8 = ArrayType::scalar(DataType::F8E4M3FN);
        assert!(matches!(
            array_body(less, &[fp8.clone(), fp8]),
            Err(Error::Unsupported { operation: "compare", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));

        let f32_three = ArrayType::new_static(DataType::F32, [3]);
        assert_eq!(
            array_body(
                ArrayOperation::Select(SelectOperation::new()),
                &[ArrayType::new_static(DataType::Boolean, [3]), f32_three.clone(), f32_three],
            )
            .unwrap(),
            "%3 = select %0, %1, %2 : tile<4xi1>, tile<4xf32>\n",
        );
    }

    #[test]
    fn test_lowering_array_shape_operations() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        let flat = ArrayType::new_static(DataType::F32, [4]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(flat.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let transpose_then_reshape: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let input = references[0].read()?;
            let transposed = context
                .bind(ArrayOperation::Transpose(TransposeOperation::new(vec![1, 0])), vec![], &[input])?
                .remove(0);
            let reshape = ArrayOperation::Reshape(ReshapeOperation::new(matrix.shape().clone(), flat.shape().clone()));
            let reshaped = context.bind(reshape, vec![], &[transposed])?.remove(0);
            references[1].write(&reshaped)
        })
        .unwrap();
        assert_eq!(
            slice_body(lowered(&transpose_then_reshape).text(), 1),
            indoc! {"
                %1 = permute %0 [1, 0] : tile<2x2xf32> -> tile<2x2xf32>
                %2 = reshape %1 : tile<2x2xf32> -> tile<4xf32>
            "},
        );

        let squeezed_source = ArrayType::new_static(DataType::F32, [1, 3, 1]);
        let squeezed_target = ArrayType::new_static(DataType::F32, [3, 1]);
        assert_eq!(
            array_body(
                ArrayOperation::Reshape(ReshapeOperation::new(
                    squeezed_source.shape().clone(),
                    squeezed_target.shape().clone(),
                )),
                &[squeezed_source],
            )
            .unwrap(),
            "%1 = reshape %0 : tile<1x4x1xf32> -> tile<4x1xf32>\n",
        );
        let ragged_matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        let ragged_flat = ArrayType::new_static(DataType::F32, [6]);
        assert!(matches!(
            array_body(
                ArrayOperation::Reshape(ReshapeOperation::new(
                    ragged_matrix.shape().clone(),
                    ragged_flat.shape().clone(),
                )),
                &[ragged_matrix],
            ),
            Err(Error::Unsupported { operation: "reshape", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));

        let mesh = LogicalMesh::new(vec![]).unwrap();
        let sharded_matrix = matrix.clone().with_sharding(Sharding::replicated(mesh.clone(), 2)).unwrap();
        let requested = ArrayOperation::Reshape(
            ReshapeOperation::new(matrix.shape().clone(), flat.shape().clone())
                .with_output_sharding(Sharding::replicated(mesh, 1)),
        );
        let sharded_output =
            requested.infer_output_types(std::slice::from_ref(&sharded_matrix), &[]).unwrap().remove(0);
        assert!(fragment_definition(&requested, std::slice::from_ref(&sharded_matrix), &sharded_output).is_none());
        let dummy = Expression::dimension(0);
        assert!(matches!(
            empty_lowering(10).array(&requested, &[&dummy], &[sharded_matrix], &sharded_output),
            Err(Error::Unsupported { operation: "reshape", reason }) if reason == "output shardings are unsupported",
        ));

        let broadcast =
            ArrayOperation::Broadcast(BroadcastOperation::new(ArrayType::new_static(DataType::F32, [2, 3]), vec![1]));
        assert_eq!(
            array_body(broadcast, &[ArrayType::new_static(DataType::F32, [3])]).unwrap(),
            indoc! {"
                %1 = reshape %0 : tile<4xf32> -> tile<1x4xf32>
                %2 = broadcast %1 : tile<1x4xf32> -> tile<2x4xf32>
            "},
        );
        let permuted_broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(
            ArrayType::new_static(DataType::F32, [3, 2, 4]),
            vec![2, 0],
        ));
        assert_eq!(
            array_body(permuted_broadcast, &[ArrayType::new_static(DataType::F32, [4, 3])]).unwrap(),
            indoc! {"
                %1 = permute %0 [1, 0] : tile<4x4xf32> -> tile<4x4xf32>
                %2 = reshape %1 : tile<4x4xf32> -> tile<4x1x4xf32>
                %3 = broadcast %2 : tile<4x1x4xf32> -> tile<4x2x4xf32>
            "},
        );

        let exemplar = ArrayType::new_static(DataType::F16, [2, 3]);
        assert_eq!(
            array_body(
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1])),
                &[ArrayType::new_static(DataType::F32, [3]), exemplar.clone()],
            )
            .unwrap(),
            indoc! {"
                %1 = reshape %0 : tile<4xf32> -> tile<1x4xf32>
                %2 = broadcast %1 : tile<1x4xf32> -> tile<2x4xf32>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![0, 1])),
                &[ArrayType::new_static(DataType::F32, [1, 3]), exemplar],
            )
            .unwrap(),
            "%1 = broadcast %0 : tile<1x4xf32> -> tile<2x4xf32>\n",
        );
        assert_eq!(
            array_body(
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1, 0])),
                &[ArrayType::new_static(DataType::F32, [4, 2]), ArrayType::new_static(DataType::F32, [2, 4])],
            )
            .unwrap(),
            "%1 = permute %0 [1, 0] : tile<4x2xf32> -> tile<2x4xf32>\n",
        );
    }

    #[test]
    fn test_lowering_array_convert_element_type() {
        for bitcast in [true, false] {
            let identity =
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, bitcast));
            assert_eq!(array_body(identity, &[ArrayType::scalar(DataType::Boolean)]).unwrap(), "");
        }

        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U32, true)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            "%1 = bitcast %0 : tile<f32> -> tile<i32>\n",
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U8, true)),
                &[ArrayType::scalar(DataType::F8E4M3FN)],
            )
            .unwrap(),
            "%1 = bitcast %0 : tile<f8e4m3fn> -> tile<i8>\n",
        );
        for (source, target) in [(DataType::Boolean, DataType::U8), (DataType::I16, DataType::I32)] {
            let invalid_bitcast = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, true));
            let source_type = ArrayType::scalar(source);
            let target_type = ArrayType::scalar(target);
            let dummy = Expression::dimension(0);
            assert!(matches!(
                empty_lowering(10).array(&invalid_bitcast, &[&dummy], &[source_type], &target_type),
                Err(Error::Unsupported { operation: "convert_element_type", reason })
                    if reason == "bitcasts require equal-width non-Boolean element types",
            ));
        }

        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
                &[ArrayType::new_static(DataType::F32, [6])],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <f32: 0.0> : tile<f32>
                %2 = reshape %1 : tile<f32> -> tile<1xf32>
                %3 = broadcast %2 : tile<1xf32> -> tile<8xf32>
                %4 = cmpf not_equal unordered %0, %3 : tile<8xf32> -> tile<8xi1>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
                &[ArrayType::new_static(DataType::I32, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <i32: 0> : tile<i32>
                %2 = reshape %1 : tile<i32> -> tile<1xi32>
                %3 = broadcast %2 : tile<1xi32> -> tile<4xi32>
                %4 = cmpi not_equal %0, %3, signed : tile<4xi32> -> tile<4xi1>
            "},
        );

        for (source, target, expected) in [
            (DataType::I16, DataType::I64, "%1 = exti %0 signed : tile<i16> -> tile<i64>\n"),
            (DataType::U8, DataType::I32, "%1 = exti %0 unsigned : tile<i8> -> tile<i32>\n"),
            (DataType::I64, DataType::U16, "%1 = trunci %0 : tile<i64> -> tile<i16>\n"),
            (DataType::I32, DataType::U32, ""),
            (DataType::F8E4M3FN, DataType::BF16, "%1 = ftof %0 : tile<f8e4m3fn> -> tile<bf16>\n"),
            (DataType::U16, DataType::F32, "%1 = itof %0 unsigned : tile<i16> -> tile<f32>\n"),
        ] {
            let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, false));
            assert_eq!(array_body(operation, &[ArrayType::scalar(source)]).unwrap(), expected);
        }

        // Narrowing to `f8e4m3fn` and `f8e5m2` overrides PTX's saturating `ftof` on overflow and preserves signed NaN.
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E4M3FN, false)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f32> -> tile<f8e4m3fn>
                %2 = bitcast %1 : tile<f8e4m3fn> -> tile<i8>
                %3 = bitcast %0 : tile<f32> -> tile<i32>
                %4 = constant <i32: -2147483648> : tile<i32>
                %5 = andi %3, %4 : tile<i32>
                %6 = constant <i32: 0> : tile<i32>
                %7 = cmpi not_equal %5, %6, unsigned : tile<i32> -> tile<i1>
                %8 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %9 = absf %0 : tile<f32>
                %10 = constant <f32: 464.0> : tile<f32>
                %11 = cmpf greater_than ordered %9, %10 : tile<f32> -> tile<i1>
                %12 = ori %11, %8 : tile<i1>
                %13 = constant <i8: 127> : tile<i8>
                %14 = constant <i8: -1> : tile<i8>
                %15 = select %7, %14, %13 : tile<i1>, tile<i8>
                %16 = select %12, %15, %2 : tile<i1>, tile<i8>
                %17 = bitcast %16 : tile<i8> -> tile<f8e4m3fn>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E5M2, false)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f32> -> tile<f8e5m2>
                %2 = bitcast %1 : tile<f8e5m2> -> tile<i8>
                %3 = bitcast %0 : tile<f32> -> tile<i32>
                %4 = constant <i32: -2147483648> : tile<i32>
                %5 = andi %3, %4 : tile<i32>
                %6 = constant <i32: 0> : tile<i32>
                %7 = cmpi not_equal %5, %6, unsigned : tile<i32> -> tile<i1>
                %8 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %9 = constant <f32: 61440.0> : tile<f32>
                %10 = constant <f32: -61440.0> : tile<f32>
                %11 = cmpf greater_than_or_equal ordered %0, %9 : tile<f32> -> tile<i1>
                %12 = cmpf less_than_or_equal ordered %0, %10 : tile<f32> -> tile<i1>
                %13 = constant <i8: 124> : tile<i8>
                %14 = constant <i8: -4> : tile<i8>
                %15 = constant <i8: 126> : tile<i8>
                %16 = constant <i8: -2> : tile<i8>
                %17 = select %7, %16, %15 : tile<i1>, tile<i8>
                %18 = select %11, %13, %2 : tile<i1>, tile<i8>
                %19 = select %12, %14, %18 : tile<i1>, tile<i8>
                %20 = select %8, %17, %19 : tile<i1>, tile<i8>
                %21 = bitcast %20 : tile<i8> -> tile<f8e5m2>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E4M3FN, false)),
                &[ArrayType::scalar(DataType::F16)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f16> -> tile<f8e4m3fn>
                %2 = bitcast %1 : tile<f8e4m3fn> -> tile<i8>
                %3 = bitcast %0 : tile<f16> -> tile<i16>
                %4 = constant <i16: -32768> : tile<i16>
                %5 = andi %3, %4 : tile<i16>
                %6 = constant <i16: 0> : tile<i16>
                %7 = cmpi not_equal %5, %6, unsigned : tile<i16> -> tile<i1>
                %8 = cmpf not_equal unordered %0, %0 : tile<f16> -> tile<i1>
                %9 = absf %0 : tile<f16>
                %10 = constant <f16: 464.0> : tile<f16>
                %11 = cmpf greater_than ordered %9, %10 : tile<f16> -> tile<i1>
                %12 = ori %11, %8 : tile<i1>
                %13 = constant <i8: 127> : tile<i8>
                %14 = constant <i8: -1> : tile<i8>
                %15 = select %7, %14, %13 : tile<i1>, tile<i8>
                %16 = select %12, %15, %2 : tile<i1>, tile<i8>
                %17 = bitcast %16 : tile<i8> -> tile<f8e4m3fn>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E5M2, false)),
                &[ArrayType::scalar(DataType::BF16)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<bf16> -> tile<f8e5m2>
                %2 = bitcast %1 : tile<f8e5m2> -> tile<i8>
                %3 = bitcast %0 : tile<bf16> -> tile<i16>
                %4 = constant <i16: -32768> : tile<i16>
                %5 = andi %3, %4 : tile<i16>
                %6 = constant <i16: 0> : tile<i16>
                %7 = cmpi not_equal %5, %6, unsigned : tile<i16> -> tile<i1>
                %8 = cmpf not_equal unordered %0, %0 : tile<bf16> -> tile<i1>
                %9 = constant <bf16: 61440.0> : tile<bf16>
                %10 = constant <bf16: -61440.0> : tile<bf16>
                %11 = cmpf greater_than_or_equal ordered %0, %9 : tile<bf16> -> tile<i1>
                %12 = cmpf less_than_or_equal ordered %0, %10 : tile<bf16> -> tile<i1>
                %13 = constant <i8: 124> : tile<i8>
                %14 = constant <i8: -4> : tile<i8>
                %15 = constant <i8: 126> : tile<i8>
                %16 = constant <i8: -2> : tile<i8>
                %17 = select %7, %16, %15 : tile<i1>, tile<i8>
                %18 = select %11, %13, %2 : tile<i1>, tile<i8>
                %19 = select %12, %14, %18 : tile<i1>, tile<i8>
                %20 = select %8, %17, %19 : tile<i1>, tile<i8>
                %21 = bitcast %20 : tile<i8> -> tile<f8e5m2>
            "},
        );

        for (source, target) in [(DataType::F8E4M3FN, DataType::F64), (DataType::F8E4M3FN, DataType::I32)] {
            let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, false));
            assert!(matches!(
                array_body(operation, &[ArrayType::scalar(source)]),
                Err(Error::Unsupported { operation: "convert_element_type", reason })
                    if reason == "FP8 conversions require `f16`, `bf16`, or `f32` counterparts",
            ));
        }

        // Floating-point to integer conversions saturate to the destination bounds and map NaN to zero without
        // exposing out-of-range lanes to `ftoi`.
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::I32, false)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <f32: -2147483648.0> : tile<f32>
                %2 = constant <f32: 2147483648.0> : tile<f32>
                %3 = constant <f32: 0.0> : tile<f32>
                %4 = cmpf less_than_or_equal ordered %0, %1 : tile<f32> -> tile<i1>
                %5 = cmpf greater_than_or_equal ordered %0, %2 : tile<f32> -> tile<i1>
                %6 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %7 = ori %4, %5 : tile<i1>
                %8 = ori %7, %6 : tile<i1>
                %9 = select %8, %3, %0 : tile<i1>, tile<f32>
                %10 = ftoi %9 signed : tile<f32> -> tile<i32>
                %11 = constant <i32: -2147483648> : tile<i32>
                %12 = constant <i32: 2147483647> : tile<i32>
                %13 = select %4, %11, %10 : tile<i1>, tile<i32>
                %14 = select %5, %12, %13 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U8, false)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <f32: 0.0> : tile<f32>
                %2 = constant <f32: 256.0> : tile<f32>
                %3 = constant <f32: 0.0> : tile<f32>
                %4 = cmpf less_than_or_equal ordered %0, %1 : tile<f32> -> tile<i1>
                %5 = cmpf greater_than_or_equal ordered %0, %2 : tile<f32> -> tile<i1>
                %6 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %7 = ori %4, %5 : tile<i1>
                %8 = ori %7, %6 : tile<i1>
                %9 = select %8, %3, %0 : tile<i1>, tile<f32>
                %10 = ftoi %9 unsigned : tile<f32> -> tile<i8>
                %11 = constant <i8: -1> : tile<i8>
                %12 = select %5, %11, %10 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::I16, false)),
                &[ArrayType::scalar(DataType::F16)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f16> -> tile<f32>
                %2 = constant <f32: -32768.0> : tile<f32>
                %3 = constant <f32: 32768.0> : tile<f32>
                %4 = constant <f32: 0.0> : tile<f32>
                %5 = cmpf less_than_or_equal ordered %1, %2 : tile<f32> -> tile<i1>
                %6 = cmpf greater_than_or_equal ordered %1, %3 : tile<f32> -> tile<i1>
                %7 = cmpf not_equal unordered %1, %1 : tile<f32> -> tile<i1>
                %8 = ori %5, %6 : tile<i1>
                %9 = ori %8, %7 : tile<i1>
                %10 = select %9, %4, %1 : tile<i1>, tile<f32>
                %11 = ftoi %10 signed : tile<f32> -> tile<i16>
                %12 = constant <i16: -32768> : tile<i16>
                %13 = constant <i16: 32767> : tile<i16>
                %14 = select %5, %12, %11 : tile<i1>, tile<i16>
                %15 = select %6, %13, %14 : tile<i1>, tile<i16>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U64, false)),
                &[ArrayType::scalar(DataType::F64)],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <f64: 0.0> : tile<f64>
                %2 = constant <f64: 18446744073709552000.0> : tile<f64>
                %3 = constant <f64: 0.0> : tile<f64>
                %4 = cmpf less_than_or_equal ordered %0, %1 : tile<f64> -> tile<i1>
                %5 = cmpf greater_than_or_equal ordered %0, %2 : tile<f64> -> tile<i1>
                %6 = cmpf not_equal unordered %0, %0 : tile<f64> -> tile<i1>
                %7 = ori %4, %5 : tile<i1>
                %8 = ori %7, %6 : tile<i1>
                %9 = select %8, %3, %0 : tile<i1>, tile<f64>
                %10 = ftoi %9 unsigned : tile<f64> -> tile<i64>
                %11 = constant <i64: -1> : tile<i64>
                %12 = select %5, %11, %10 : tile<i1>, tile<i64>
            "},
        );
    }

    #[test]
    fn test_signedness() {
        for data_type in [DataType::Boolean, DataType::U8, DataType::U16, DataType::U32, DataType::U64] {
            assert_eq!(signedness(data_type), Signedness::Unsigned);
        }
        for data_type in [
            DataType::I8,
            DataType::I16,
            DataType::I32,
            DataType::I64,
            DataType::F8E4M3FN,
            DataType::F8E5M2,
            DataType::BF16,
            DataType::F16,
            DataType::F32,
            DataType::F64,
        ] {
            assert_eq!(signedness(data_type), Signedness::Signed);
        }
    }

    #[test]
    fn test_validate_tile() {
        validate_tile("reshape", &[0, 3, 5]).unwrap();
        assert_eq!(physical_shape(&[0, 3, 5]), vec![1, 4, 8]);
        assert!(matches!(
            validate_tile("reshape", &[1024, 2048]),
            Err(Error::Unsupported { operation: "reshape", reason })
                if reason == "tile exceeds rank 4 or 1048576 physical elements",
        ));

        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let explicit_sharding = Sharding::new(explicit_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let explicit_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(explicit_sharding).unwrap();
        assert!(matches!(
            validate_shape("reshape", &explicit_type),
            Err(Error::Unsupported { operation: "reshape", reason }) if reason == "requires local manual-only sharding",
        ));
    }
}
