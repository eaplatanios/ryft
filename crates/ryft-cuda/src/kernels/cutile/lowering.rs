//! Deterministic Tile IR over the canonical portable kernel arena.
//!
//! Global windows use bounds-checked element loads and stores, including completely empty edge windows. Tile values
//! use power-of-two physical shapes. Reductions mask logical padding with the reduction identity before arithmetic.
//!
//! The validity mask of a window excludes its logical tile padding, its elements beyond the enclosing window, and,
//! for a window with [`BoundaryPolicy::Masked`], its elements beyond the end of the array. Reads, writes, and add
//! updates, including [`TileLoadOperation`](ryft_kernels::TileLoadOperation), load and store under that mask, and a
//! [`WindowMaskOperation`](ryft_kernels::WindowMaskOperation) returns it as a Boolean tile whose padding is false. The
//! masked accesses (i.e., [`MaskedLoadOperation`](ryft_kernels::MaskedLoadOperation),
//! [`MaskedStoreOperation`](ryft_kernels::MaskedStoreOperation), and
//! [`MaskedSwapOperation`](ryft_kernels::MaskedSwapOperation)) load and store under the intersection of that mask
//! with their explicit mask, so they never touch padding, and a load or swap takes the corresponding element of its
//! `other` input for every element outside that intersection. A swap reads before writing when its old value is live.
//! The verifier classifies a swap whose old value is dead as a store, including a swap that initializes its output.
//!
//! The host rejects an in-bounds tile load whose window leaves its source view and any tile load whose window limit
//! exceeds the canonical dimension width, and the generated kernel cannot report such a failure at run time.
//! Admission therefore requires the start bounds of every tile load to rule it out, so an admitted in-bounds load
//! reads only valid elements and lowers like a masked one. Scalar dimension decoding requires an input type that
//! proves the result lies in its declared range. A native assertion can leave its failing block running, so checked
//! conversions and standalone assertions require a qualified failure path.
//!
//! A dot lowers to one matrix multiply-accumulate. F16 results accumulate in F32 and round once after the
//! contraction. Admission accepts only the default precision, because the input conversions for an explicit
//! precision or algorithm have not been qualified.
//!
//! # Entry Function
//!
//! The entry function takes a device pointer, the I32 extents, and the I32 element strides of every parameter, in
//! that order. The extents are static in the canonical kernel, and the function nevertheless reads them from its
//! arguments and states what the static extents imply. Each extent is assumed to be a multiple of the largest power
//! of two that divides its static value, and to be non-negative. All divisibility assumptions come first, and each
//! parameter then repeats the divisibility of its extents after their bounds and builds its tensor view. The strides
//! are static in the view types.
//!
//! The launch grid has one physical axis that enumerates the parallel grid coordinates in row-major order. The
//! decoding takes the block index as a signed I64 and peels the coordinates off from the last axis to the first
//! with a floor division and a remainder that has the sign of the divisor. Each sequential grid axis is a loop
//! inside the kernel. An empty grid launches no block, and its kernel runs its body only for a negative block
//! index, which does not exist.
//!
//! An access to a window computes one pointer per element from the global element indices and the strides, and
//! loads or stores under the intersection of the validity mask with the elements whose indices lie inside the
//! runtime extents. A rank-0 parameter has one physical element, which is loaded and stored as the only tile of a
//! partition view with one element per tile.
//!
//! # Loops and Conditions
//!
//! A bounded `while` is a loop over its iteration bound that carries a Boolean activity flag after its ordinary
//! values. An iteration evaluates the predicate only while the flag holds, and it runs the body and updates the
//! carried values only when the predicate holds, so every iteration after the first false predicate changes
//! nothing. A `condition` is one Tile IR condition whose results are the results of the selected branch.
//!
//! # Correspondence with the cuTile Python Frontend
//!
//! This backend first generated Python source for the cuTile frontend, and it was qualified through that path. The
//! lowering emits the operations that the frontend emitted for that source, in the same order, and
//! [`tiles`](crate::kernels::cutile::tiles) applies the passes of the frontend, so that `tileiras` generates the
//! same machine code as it did for the output of the frontend. Three consequences are visible in this module.
//!
//!   - The source spelled some values as expressions that the frontend compiled again at every use. An
//!     [`Expression`] other than [`Expression::Tile`] is such a value, and its operations are appended again at
//!     every use, because `tileiras` generates different code for a kernel that shares what the frontend repeated.
//!   - A floating-point literal is the bitcast of an integer constant, which preserves every NaN payload.
//!   - Operations appear in the order in which Python evaluates the corresponding expression, which is operands
//!     first and from left to right.

use std::cmp::Ordering;
use std::iter::repeat_n;

use cutile_ir::ir::ScalarType;
use ryft_core::{
    Accuracy, Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation,
    ArrayReferenceTransform, ArrayReferenceTransformIndex, ArrayType, Atom, ComparisonDirection, DataType,
    DimensionOperation, DimensionValue, DotDimensionNumbers, EffectClass, InstructionId, Operation, ProgramError,
    ReductionKind, ReferenceAccessOperation, RegionRef, TypeError, Typed, WhileType,
    validated_reference_access_descriptors,
};
use ryft_kernels::{
    BlockMapping, BoundaryPolicy, GridExecution, KernelOperation, KernelReferenceSummary, KernelSchedule,
    KernelSwapLowering, NoKernelExtension, TileLoadWindowError, VerifiedKernel,
};

use crate::kernels::cutile::tiles::{
    Function, Reduction, Signedness, Value as TileValue, bytecode, common_shape, element_type, pointer, tile,
};
use crate::kernels::cutile::{Error, Options, Parameter, launch_grid, validate_local_sharding};

// TODO(eaplatanios): Review this module.

/// Checked Tile IR and the exact logical parameter ABI of its entry function.
pub(super) struct TileIr {
    /// Textual form of the module that defines the fixed exported symbol.
    #[cfg(test)]
    text: String,

    /// Tile IR bytecode of that module, which is the input of `tileiras`.
    bytecode: Vec<u8>,

    /// Flattened parallel launch grid. Sequential axes remain inside the kernel.
    grid: [u32; 3],

    /// Array constraints in canonical body-reference order.
    parameters: Vec<Parameter>,
}

impl TileIr {
    /// Returns the textual form of the module.
    #[cfg(test)]
    pub(super) fn text(&self) -> &str {
        &self.text
    }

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
}

/// Validates and lowers a portable definition before any compiler process can start.
pub(super) fn lower(
    kernel: &VerifiedKernel<'_, NoKernelExtension>,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<TileIr, Error> {
    if schedule.maximum_scratch_bytes().is_some() {
        return Err(unsupported("kernel_call", "cuTile does not expose a validated compiler scratch-memory bound"));
    }
    let call = kernel.definition().operation();
    if !call.prefetch_types().is_empty() {
        return Err(unsupported("kernel_call", "scalar prefetch must be specialized before cuTile compilation"));
    }
    if kernel.boundary_effects().contains(EffectClass::OrderedAssertion) {
        return Err(unsupported(
            "kernel_call",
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
            divisible.push(if divisor > 1 { function.assume_divisible_by(value, divisor) } else { value });
        }
        argument += 1 + 2 * parameter.shape.len();
    }
    let mut divisible = divisible.into_iter();
    let mut globals = Vec::new();
    for ((parameter, base), data_type) in parameters.iter().zip(bases).zip(data_types) {
        let mut assumed = Vec::new();
        for extent in &parameter.shape {
            let bounded = function.assume_non_negative(divisible.next().unwrap());
            let divisor = 1u64 << extent.trailing_zeros();
            assumed.push(if divisor > 1 { function.assume_divisible_by(bounded, divisor) } else { bounded });
        }
        let strides = parameter.strides.iter().map(|&stride| stride as i64).collect::<Vec<_>>();
        let view = function.tensor_view(arguments[base], &assumed, &strides)?;
        globals.push(Global { pointer: arguments[base], extents: assumed, strides, view, data_type });
    }

    let mut lowering = Lowering { function, globals, remaining, depth: 1 };
    // No block of an empty grid runs, and the body still has to be a valid kernel, so it runs under a condition
    // that never holds.
    let guard = if extents.contains(&0) {
        let [index, _, _] = lowering.function.block_index();
        let zero = lowering.function.scalar(ScalarType::I32, 0)?;
        let negative = lowering.function.compare(ComparisonDirection::LessThan, index, zero, Signedness::Signed)?;
        lowering.function.begin(&[]);
        lowering.depth += 1;
        Some(negative)
    } else {
        None
    };
    let mut coordinates = vec![None; extents.len()];
    let mut block = None;
    for axis in (0..extents.len()).rev() {
        if call.grid().axes()[axis].execution() == GridExecution::Parallel {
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
            if extent == 1 {
                coordinates[axis] = Some(Expression::dimension(0));
                continue;
            }
            if extent > i32::MAX as usize {
                return Err(unsupported("kernel_call", "sequential grid extent exceeds signed 32-bit indexing"));
            }
            let bounds = lowering.range(extent)?;
            let counter = lowering.function.begin(&[tile(&[], ScalarType::I32)])[0];
            lowering.enter()?;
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
    lowering.region(kernel.definition().body().entry_region_ref(), &inputs, kernel.definition().references())?;
    for [start, end, step] in loops.into_iter().rev() {
        lowering.function.continue_with(&[]);
        let body = lowering.function.end();
        lowering.function.repeat(start, end, step, &[], body)?;
    }
    if let Some(negative) = guard {
        lowering.function.yield_with(&[]);
        let then = lowering.function.end();
        lowering.function.begin(&[]);
        lowering.function.yield_with(&[]);
        let otherwise = lowering.function.end();
        lowering.function.branch(negative, then, otherwise, &[])?;
    }
    let module = lowering.function.finish("ryft_cutile_kernel")?;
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
#[derive(Clone, PartialEq)]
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

    /// Returns the signed I64 scalar constant `value` of canonical dimension arithmetic.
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

/// An expression or a reference into one declared global parameter.
#[derive(Clone, PartialEq)]
enum Value {
    /// Ordinary immutable tile or dimension value.
    Expression(Expression),

    /// Global window retaining physical coordinates for dimensions removed by canonical indexing.
    Reference {
        /// Original global parameter position.
        parameter: usize,

        /// Logical window starts along surviving axes.
        starts: Vec<Expression>,

        /// Logical tile extents along surviving axes.
        shape: Vec<usize>,

        /// Exclusive enclosing-window limits along surviving axes.
        limits: Vec<Expression>,

        /// Physical parameter axis for each surviving logical axis.
        axes: Vec<usize>,

        /// Fixed physical coordinates for indexed axes. Surviving axes contain `None`.
        fixed: Vec<Option<Expression>>,

        /// Validity constraints retained for indexed-away axes.
        validity: Vec<Expression>,
    },
}

impl Value {
    /// Extracts a non-reference expression after canonical type checking.
    fn expression(&self) -> Result<&Expression, Error> {
        match self {
            Self::Expression(value) => Ok(value),
            Self::Reference { .. } => Err(unsupported("reference", "reference cannot escape as a tile value")),
        }
    }
}

/// Physical arguments of one global parameter.
struct Global {
    /// Device pointer to the first element.
    pointer: TileValue,

    /// Physical extents as non-negative I32 scalars.
    extents: Vec<TileValue>,

    /// Static element strides of the physical axes.
    strides: Vec<i64>,

    /// Tensor view of the parameter.
    view: TileValue,

    /// Element data type of the parameter.
    data_type: DataType,
}

/// Tile IR writer with a checked expansion budget.
struct Lowering {
    /// Entry function under construction.
    function: Function,

    /// Physical arguments of every global parameter.
    globals: Vec<Global>,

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

    /// Enters the block of a loop or of a branch of a condition. Canonical control flow nests without a bound of
    /// its own, so the lowering admits at most sixteen blocks inside one another.
    fn enter(&mut self) -> Result<(), Error> {
        if self.depth >= 17 {
            return Err(unsupported("kernel_call", "generated control flow exceeds sixteen nested suites"));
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

    /// Returns `block` when the decoding of the launch grid has already peeled a coordinate off, and appends the
    /// index of the executing block as a signed I64 scalar otherwise.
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
        let (left, right) = match expression {
            Expression::Tile(value) => return Ok(*value),
            Expression::Scalar(element, bits) => return self.function.scalar(*element, *bits),
            Expression::Add(left, right)
            | Expression::Minimum(left, right)
            | Expression::LessThan(left, right)
            | Expression::And(left, right) => (self.emit(left)?, self.emit(right)?),
        };
        match expression {
            Expression::Add(..) => self.function.add(left, right),
            Expression::Minimum(..) => self.function.minimum(left, right, Signedness::Signed),
            Expression::LessThan(..) => {
                self.function.compare(ComparisonDirection::LessThan, left, right, Signedness::Signed)
            }
            _ => self.function.and(left, right),
        }
    }

    /// Appends the operations of every expression in `expressions`, in order, and returns their values.
    fn emit_all<'e>(&mut self, expressions: impl IntoIterator<Item = &'e Expression>) -> Result<Vec<TileValue>, Error> {
        expressions.into_iter().map(|expression| self.emit(expression)).collect()
    }

    /// Appends the remainder of the signed division of `value` by `divisor` that has the sign of `divisor`. This
    /// is a C remainder followed by a correction where the remainder is not zero and its sign differs from the sign
    /// of the divisor. A constant divisor is a canonical extent, which is not negative.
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

    /// Appends a checked dimension-only block mapping using its existing arena.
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

    /// Appends dimension arithmetic only when canonical bounds already prove that it cannot raise an assertion.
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
        if !matches!(
            operation,
            DimensionOperation::Add(_)
                | DimensionOperation::Sub(_)
                | DimensionOperation::Mul(_)
                | DimensionOperation::Div(_)
                | DimensionOperation::Rem(_)
                | DimensionOperation::Min(_)
                | DimensionOperation::Max(_)
                | DimensionOperation::SaturatingSub(_),
        ) {
            return Err(unsupported(operation.name(), "dimension operation is outside the arithmetic subset"));
        }
        let left = self.emit(inputs[0])?;
        if let DimensionOperation::Rem(_) = operation {
            return self.modulo(left, inputs[1]);
        }
        let right = self.emit(inputs[1])?;
        match operation {
            DimensionOperation::Add(_) => self.function.add(left, right),
            DimensionOperation::Sub(_) => self.function.subtract(left, right),
            DimensionOperation::Mul(_) => self.function.multiply(left, right),
            DimensionOperation::Div(_) => self.function.floor_divide(left, right),
            DimensionOperation::Min(_) => self.function.minimum(left, right, Signedness::Signed),
            DimensionOperation::Max(_) => self.function.maximum(left, right, Signedness::Signed),
            _ => {
                let difference = self.function.subtract(left, right)?;
                let zero = self.function.scalar(ScalarType::I64, 0)?;
                self.function.maximum(difference, zero, Signedness::Signed)
            }
        }
    }

    /// Replays a canonical region as Tile IR without executing or unrolling dynamic control flow.
    fn region(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
        inputs: &[Value],
        references: &KernelReferenceSummary,
    ) -> Result<Vec<Value>, Error> {
        let mut values = vec![None; region.atoms().len()];
        for (id, value) in region.input_ids().iter().zip(inputs) {
            values[id.index()] = Some(value.clone());
        }
        for (index, atom) in region.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                values[index] = Some(Value::Expression(match value {
                    ArrayIrValue::Dimension(value) => Expression::dimension(value.extent()),
                    ArrayIrValue::Array(value) => Expression::Tile(self.constant(value)?),
                    ArrayIrValue::Reference(_) => {
                        return Err(unsupported("constant", "captured references are unsupported"));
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
                // An assertion has no results, and the generated kernel cannot report its failure to the caller.
                KernelOperation::Portable(ArrayIrOperation::Assert(_))
                | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(_))) => {
                    return Err(unsupported("assert", "runtime assertions require native failure propagation"));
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
                KernelOperation::Portable(ArrayIrOperation::Compare(operation)) => {
                    let (left, right) = (self.emit(inputs[0].expression()?)?, self.emit(inputs[1].expression()?)?);
                    vec![computed(self.function.compare(operation.direction(), left, right, Signedness::Signed)?)]
                }
                // A dimension already is a signed I64 scalar.
                KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => {
                    vec![computed(self.emit(inputs[0].expression()?)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(operation)) => {
                    let ArrayIrType::Array(input) = &types[0] else { unreachable!() };
                    if operation.input_extent_range(input.data_type()).is_none() {
                        return Err(unsupported(
                            operation.name(),
                            "input cannot represent any extent in the declared range",
                        ));
                    }
                    if !operation.is_infallible_for(input.data_type()) {
                        return Err(unsupported(
                            operation.name(),
                            "checked dimension decoding requires a qualified failure path",
                        ));
                    }
                    vec![computed(self.converted(inputs[0].expression()?, input.data_type(), DataType::I64)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::DimensionSize(operation)) => {
                    let extent = operation
                        .input_dimension()
                        .value()
                        .ok_or_else(|| unsupported("dimension_size", "dynamic dimension size is unsupported"))?;
                    vec![Value::Expression(Expression::dimension(extent))]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) => {
                    vec![computed(self.read(&inputs[0], None)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) => {
                    self.write(&inputs[0], inputs[1].expression()?)?;
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)) => {
                    let previous = if references.swap_lowering(id) == Some(KernelSwapLowering::Store) {
                        vec![]
                    } else {
                        vec![computed(self.read(&inputs[0], None)?)]
                    };
                    self.write(&inputs[0], inputs[1].expression()?)?;
                    previous
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(_)) => {
                    // The update is a load, an addition, and a store of one window under its validity mask, and
                    // the store follows the load because both access the same parameter. A rank-0 parameter has
                    // no window indices, so its only element is loaded and stored directly.
                    let ArrayIrType::Reference(reference) = &types[0] else { unreachable!() };
                    let ArrayIrType::Array(update_type) = &types[1] else { unreachable!() };
                    let data_type = reference.referent().data_type();
                    let update = inputs[1].expression()?;
                    let update_type = update_type.data_type();
                    if update_type != data_type {
                        element(data_type)?;
                    }
                    if matches!(&inputs[0], Value::Reference { fixed, .. } if fixed.is_empty()) {
                        let current = self.read(&inputs[0], None)?;
                        let update = self.converted(update, update_type, data_type)?;
                        let sum = self.function.add(current, update)?;
                        self.write(&inputs[0], &Expression::Tile(sum))?;
                    } else {
                        let (parameter, indices, mask) = self.window(&inputs[0])?;
                        let current = self.gather(parameter, &indices, &mask, None)?;
                        let update = self.converted(update, update_type, data_type)?;
                        let sum = self.function.add(current, update)?;
                        self.scatter(parameter, &indices, &Expression::Tile(sum), &mask)?;
                    }
                    vec![]
                }
                KernelOperation::TileLoad(operation) => {
                    operation.validate_total_windows(&types).map_err(|error| match error {
                        TileLoadWindowError::Type(error) => Error::Type(error),
                        TileLoadWindowError::Unproven { reason } => unsupported(operation.name(), reason),
                    })?;
                    let Value::Reference { parameter, starts, limits, axes, fixed, validity, .. } = &inputs[0] else {
                        unreachable!()
                    };
                    let mut offset_starts = Vec::new();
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
                    vec![computed(self.read(&reference, Some(inputs[inputs.len() - 1].expression()?))?)]
                }
                KernelOperation::MaskedLoad(_) => {
                    let (parameter, indices, mask) = self.masked_window(&inputs[0], inputs[1].expression()?)?;
                    vec![computed(self.masked_gather(parameter, &indices, mask, inputs[2].expression()?)?)]
                }
                KernelOperation::MaskedStore(_) => {
                    let (parameter, indices, mask) = self.masked_window(&inputs[0], inputs[2].expression()?)?;
                    self.scatter(parameter, &indices, inputs[1].expression()?, &Expression::Tile(mask))?;
                    vec![]
                }
                KernelOperation::MaskedSwap(_) => {
                    let (parameter, indices, mask) = self.masked_window(&inputs[0], inputs[2].expression()?)?;
                    let previous = if references.swap_lowering(id) == Some(KernelSwapLowering::Store) {
                        vec![]
                    } else {
                        vec![computed(self.masked_gather(parameter, &indices, mask, inputs[3].expression()?)?)]
                    };
                    self.scatter(parameter, &indices, inputs[1].expression()?, &Expression::Tile(mask))?;
                    previous
                }
                KernelOperation::WindowMask(operation) => {
                    if !operation.transforms().is_empty() {
                        return Err(unsupported("window_mask", "window masks do not yet support reference transforms"));
                    }
                    let Value::Reference { shape, .. } = &inputs[0] else { unreachable!() };
                    let shape = physical_shape(shape);
                    let (_, _, mask) = self.window(&inputs[0])?;
                    vec![computed(if mask == Expression::TRUE {
                        self.function.full(&shape, ScalarType::I1, 1)?
                    } else {
                        let mask = self.emit(&mask)?;
                        self.function.broadcast(mask, &shape)?
                    })]
                }
                KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                    let bound = operation
                        .iteration_bound()
                        .ok_or_else(|| unsupported("while", "a finite iteration bound is required"))?;
                    if bound > i32::MAX as usize {
                        return Err(unsupported("while", "iteration bound exceeds signed 32-bit indexing"));
                    }
                    let condition = region.with_id(instruction.regions()[0])?;
                    if condition.output_types()[0].is_batched_while_predicate() {
                        return Err(unsupported("while", "batched predicates require per item masking"));
                    }
                    // The loop carries the ordinary values followed by the activity flag. Reference windows stay
                    // the same in every iteration.
                    let mut carries = Vec::new();
                    let mut initial = Vec::new();
                    for input in &inputs {
                        carries.push(match input {
                            Value::Expression(value) => {
                                initial.push(self.emit(value)?);
                                computed(initial[initial.len() - 1])
                            }
                            Value::Reference { .. } => input.clone(),
                        });
                    }
                    let count = initial.len();
                    initial.push(self.function.scalar(ScalarType::I1, 1)?);
                    let [start, end, step] = self.range(bound)?;
                    let mut types = vec![tile(&[], ScalarType::I32)];
                    types.extend(initial.iter().map(|value| self.function.r#type(*value).clone()));
                    let arguments = self.function.begin(&types);
                    self.enter()?;
                    let (current, active) = (&arguments[1..=count], arguments[count + 1]);
                    let mut next = current.iter();
                    for carry in &mut carries {
                        if let Value::Expression(_) = carry {
                            *carry = computed(*next.next().unwrap());
                        }
                    }
                    // An active iteration evaluates the predicate, which becomes the activity flag.
                    self.function.begin(&[]);
                    self.enter()?;
                    let predicate = self.region(condition, &carries, references)?;
                    let predicate = self.emit(predicate[0].expression()?)?;
                    self.function.begin(&[]);
                    self.enter()?;
                    let next = self.region(region.with_id(instruction.regions()[1])?, &carries, references)?;
                    let mut updated = Vec::new();
                    for (carry, next) in carries.iter().zip(&next) {
                        match (carry, next) {
                            (Value::Expression(_), Value::Expression(next)) => updated.push(next),
                            (Value::Reference { .. }, Value::Reference { .. }) if carry == next => {}
                            _ => {
                                return Err(unsupported(
                                    "while",
                                    "loop-carried reference windows must remain unchanged",
                                ));
                            }
                        }
                    }
                    let updated = self.emit_all(updated)?;
                    self.function.yield_with(&updated);
                    let body = self.function.end();
                    self.function.begin(&[]);
                    self.function.yield_with(current);
                    let skipped = self.function.end();
                    let mut updated = self.function.branch(predicate, body, skipped, &types[1..=count])?;
                    updated.push(predicate);
                    self.function.yield_with(&updated);
                    let evaluated = self.function.end();
                    self.function.begin(&[]);
                    self.function.yield_with(&arguments[1..]);
                    let inactive = self.function.end();
                    let updated = self.function.branch(active, evaluated, inactive, &types[1..])?;
                    self.function.continue_with(&updated);
                    let iteration = self.function.end();
                    self.depth -= 3;
                    let results = self.function.repeat(start, end, step, &initial, iteration)?;
                    let mut results = results.into_iter();
                    for (carry, input) in carries.iter_mut().zip(&inputs) {
                        if let Value::Expression(_) = input {
                            *carry = computed(results.next().unwrap());
                        }
                    }
                    carries
                }
                KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
                    if output_types.iter().any(|r#type| !matches!(r#type, ArrayIrType::Array(_))) {
                        return Err(unsupported("condition", "condition results must be ordinary arrays"));
                    }
                    let condition = self.emit(inputs[0].expression()?)?;
                    let mut branches = Vec::new();
                    let mut types = Vec::new();
                    for id in instruction.regions() {
                        self.function.begin(&[]);
                        self.enter()?;
                        let results = self.region(region.with_id(*id)?, &inputs[1..], references)?;
                        let results = results.iter().map(Value::expression).collect::<Result<Vec<_>, _>>()?;
                        let results = self.emit_all(results)?;
                        types = results.iter().map(|value| self.function.r#type(*value).clone()).collect();
                        self.function.yield_with(&results);
                        self.depth -= 1;
                        branches.push(self.function.end());
                    }
                    let [then, otherwise] = <[_; 2]>::try_from(branches)
                        .map_err(|_| unsupported("condition", "conditions must have exactly two branches"))?;
                    self.function.branch(condition, then, otherwise, &types)?.into_iter().map(computed).collect()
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

    /// Appends a uniform array literal with its exact element bits.
    fn constant(&mut self, value: &Array) -> Result<TileValue, Error> {
        let r#type = value.r#type();
        let shape = validate_shape(&r#type)?;
        self.charge(Array::element_count(&r#type)?)?;
        let size = ArrayAddressing::element_byte_width_for_data_type(r#type.data_type());
        let bytes = value.logical_bytes();
        if bytes.chunks_exact(size).any(|chunk| chunk != &bytes[..size]) {
            return Err(unsupported("constant", "nonuniform array literals are not yet supported"));
        }
        let mut bits = [0u8; 8];
        if !bytes.is_empty() {
            bits[..size].copy_from_slice(&bytes[..size]);
        }
        let scalar = self.literal(r#type.data_type(), u64::from_le_bytes(bits))?;
        self.function.broadcast(scalar, &physical_shape(&shape))
    }

    /// Appends one scalar of `data_type` with its exact little-endian `bits`. A floating-point scalar is the
    /// bitcast of an integer constant of the same width.
    fn literal(&mut self, data_type: DataType, bits: u64) -> Result<TileValue, Error> {
        let (integer, float) = match element(data_type)? {
            float @ (ScalarType::F16 | ScalarType::BF16) => (ScalarType::I16, float),
            ScalarType::F32 => (ScalarType::I32, ScalarType::F32),
            ScalarType::F64 => (ScalarType::I64, ScalarType::F64),
            integer => return self.function.scalar(integer, bits),
        };
        let bits = self.function.scalar(integer, bits)?;
        self.function.bitcast(bits, float)
    }

    /// Appends the operations of `expression`, whose elements have type `source`, followed by their conversion to
    /// elements of type `target`.
    fn converted(&mut self, expression: &Expression, source: DataType, target: DataType) -> Result<TileValue, Error> {
        let value = self.emit(expression)?;
        self.convert(value, source, target)
    }

    /// Appends the conversion of `value` from elements of type `source` to elements of type `target`. A Boolean
    /// converts to zero or one, an integer converts to the Boolean that holds unless it is zero, and integers of
    /// one width share their elements.
    fn convert(&mut self, value: TileValue, source: DataType, target: DataType) -> Result<TileValue, Error> {
        if source == target {
            return Ok(value);
        }
        let (from, to) = (element(source)?, element(target)?);
        let width = |element| match element {
            ScalarType::I1 => 1,
            ScalarType::I32 => 32,
            _ => 64,
        };
        match (source.is_floating_point(), target.is_floating_point()) {
            (true, true) => self.function.float_to_float(value, to),
            (true, false) => {
                Err(unsupported("convert_element_type", "floating-point to integer saturation is unqualified"))
            }
            (false, true) => self.function.integer_to_float(value, to, signedness(source)),
            (false, false) if target == DataType::Boolean => {
                let shape = self.function.shape(value)?.to_vec();
                let zero = self.function.full(&shape, from, 0)?;
                self.function.compare(ComparisonDirection::NotEqual, value, zero, signedness(source))
            }
            (false, false) => match width(from).cmp(&width(to)) {
                Ordering::Less => self.function.extend(value, to, signedness(source)),
                Ordering::Equal => Ok(value),
                Ordering::Greater => self.function.truncate(value, to),
            },
        }
    }

    /// Applies one supported reference transform while preserving enclosing-window bounds.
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
                validity.push(Expression::less_than(coordinate.clone(), limits.remove(*axis)));
                fixed[axes.remove(*axis)] = Some(coordinate);
                shape.remove(*axis);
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
            ArrayReferenceTransform::Index { .. } => {
                return Err(unsupported(operation, "dynamic reference transforms are unsupported"));
            }
        }
        Ok(())
    }

    /// Returns the mask of the logical elements of an intermediate tile with the logical `shape`, which excludes
    /// its physical padding.
    fn shape_mask(&mut self, shape: &[usize]) -> Result<Expression, Error> {
        let mut mask = None;
        for (axis, &extent) in shape.iter().enumerate() {
            let mut dimensions = vec![1; shape.len()];
            dimensions[axis] = extent.max(1).next_power_of_two() as i64;
            let index = self.function.iota(dimensions[axis], ScalarType::I32);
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

    /// Returns the parameter of a global window, its global element indices along the physical parameter axes, and
    /// its validity mask, which excludes logical tile padding, elements beyond the enclosing window, and indexed away
    /// coordinates outside their window. A window into a rank-0 parameter selects its only element, which is always
    /// valid.
    fn window(&mut self, reference: &Value) -> Result<(usize, Vec<Expression>, Expression), Error> {
        let Value::Reference { parameter, starts, shape, limits, axes, fixed, validity } = reference else {
            unreachable!()
        };
        validate_tile(shape)?;
        if fixed.is_empty() {
            return Ok((*parameter, vec![Expression::dimension(0)], Expression::TRUE));
        }
        let mut indices = fixed.clone();
        let mut mask = None;
        for (axis, ((&extent, start), limit)) in shape.iter().zip(starts).zip(limits).enumerate() {
            let mut dimensions = vec![1; shape.len()];
            dimensions[axis] = extent.max(1).next_power_of_two() as i64;
            let local = self.function.iota(dimensions[axis], ScalarType::I64);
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
        let mut mask = mask.unwrap_or(Expression::TRUE);
        for condition in validity {
            mask = Expression::and(mask, condition.clone());
        }
        Ok((*parameter, indices.into_iter().map(Option::unwrap).collect(), mask))
    }

    /// Returns the parameter and global element indices of a global window together with the intersection of its
    /// validity mask with the explicit Boolean tile `mask`.
    fn masked_window(
        &mut self,
        reference: &Value,
        mask: &Expression,
    ) -> Result<(usize, Vec<Expression>, TileValue), Error> {
        let (parameter, indices, validity) = self.window(reference)?;
        let mask = if validity == Expression::TRUE { mask.clone() } else { Expression::and(validity, mask.clone()) };
        Ok((parameter, indices, self.emit(&mask)?))
    }

    /// Appends the address arithmetic of an access to the elements of parameter `parameter` at `indices`, which has
    /// one index tile per physical axis. Returns one pointer per element and the intersection of `mask` with the
    /// elements whose indices lie inside the runtime extents of the parameter. The I32 extents are sign-extended
    /// and compared as unsigned integers, so one comparison rejects negative and too large indices.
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

    /// Appends the load of the elements of parameter `parameter` at `indices` that `mask` selects. Every other
    /// element of the result is the corresponding element of `other`, or zero without it.
    fn gather(
        &mut self,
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
            None => self.function.scalar(element(self.globals[parameter].data_type)?, 0)?,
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

    /// Appends the load of the elements that `mask` selects and takes the corresponding element of `other` for
    /// every other element. Selecting explicitly preserves a nonuniform fallback tile.
    fn masked_gather(
        &mut self,
        parameter: usize,
        indices: &[Expression],
        mask: TileValue,
        other: &Expression,
    ) -> Result<TileValue, Error> {
        let loaded = self.gather(parameter, indices, &Expression::Tile(mask), None)?;
        let other = self.emit(other)?;
        self.function.select(mask, loaded, other)
    }

    /// Appends the load of a clipped global window, whose invalid elements are those of `other`, or zero without it.
    fn read(&mut self, reference: &Value, other: Option<&Expression>) -> Result<TileValue, Error> {
        let (parameter, indices, mask) = self.window(reference)?;
        if matches!(reference, Value::Reference { fixed, .. } if fixed.is_empty()) {
            // A rank-0 parameter has one physical element, which is the only tile of a partition view with one
            // element per tile.
            let index = self.function.scalar(ScalarType::I32, 0)?;
            let view = self.function.partition_view(self.globals[parameter].view, &[1], None)?;
            let element = self.function.load(view, &[index])?;
            return self.function.reshape(element, &[]);
        }
        self.gather(parameter, &indices, &mask, other)
    }

    /// Appends the store of `value` to the valid elements of a global window.
    fn write(&mut self, reference: &Value, value: &Expression) -> Result<(), Error> {
        let (parameter, indices, mask) = self.window(reference)?;
        if matches!(reference, Value::Reference { fixed, .. } if fixed.is_empty()) {
            let index = self.function.scalar(ScalarType::I32, 0)?;
            let value = self.emit(value)?;
            let element = self.function.reshape(value, &[1])?;
            let view = self.function.partition_view(self.globals[parameter].view, &[1], None)?;
            return self.function.store(view, &[index], element);
        }
        self.scatter(parameter, &indices, value, &mask)
    }

    /// Lowers ordinary array operations, retaining their canonical logical output type.
    fn array(
        &mut self,
        operation: &ArrayOperation<Array>,
        inputs: &[&Expression],
        types: &[ArrayType],
        output: &ArrayType,
    ) -> Result<Expression, Error> {
        let shape = validate_shape(output)?;
        for r#type in types {
            validate_shape(r#type)?;
        }
        let data_type = output.data_type();
        let target = element(data_type)?;
        let physical = physical_shape(&shape);
        // Core chooses the common element type of the operands of these operations, and each operand converts to
        // it at every use.
        let sources = types.iter().map(ArrayType::data_type).collect::<Vec<_>>();
        let mut targets = sources.clone();
        let promoted_pair = match operation {
            ArrayOperation::Add(_)
            | ArrayOperation::Sub(_)
            | ArrayOperation::Mul(_)
            | ArrayOperation::Div(_)
            | ArrayOperation::Min(_)
            | ArrayOperation::Max(_)
            | ArrayOperation::Compare(_) => Some(0),
            ArrayOperation::Select(_) => Some(1),
            _ => None,
        };
        if let Some(first) = promoted_pair {
            let promoted = DataType::promoted(&sources[first..first + 2]).map_err(TypeError::custom)?;
            for index in first..first + 2 {
                if sources[index] != promoted {
                    element(promoted)?;
                    targets[index] = promoted;
                }
            }
        }
        let input =
            |lowering: &mut Self, index: usize| lowering.converted(inputs[index], sources[index], targets[index]);
        let result = match operation {
            ArrayOperation::Constant(operation) => return Ok(Expression::Tile(self.constant(operation.value())?)),
            ArrayOperation::Zero(_) | ArrayOperation::ZeroLike(_) => self.function.full(&physical, target, 0)?,
            ArrayOperation::One(_) | ArrayOperation::OneLike(_) => {
                let one = match target {
                    ScalarType::F16 => 0x3c00,
                    ScalarType::BF16 => 0x3f80,
                    ScalarType::F32 => 1.0f32.to_bits() as u64,
                    ScalarType::F64 => 1.0f64.to_bits(),
                    _ => 1,
                };
                self.function.full(&physical, target, one)?
            }
            ArrayOperation::FillLike(operation) => {
                // The fill value is a rank-0 literal, so its logical bytes encode exactly one element.
                let bytes = operation.value().logical_bytes();
                let mut bits = [0u8; 8];
                bits[..bytes.len()].copy_from_slice(&bytes);
                let scalar = self.literal(data_type, u64::from_le_bytes(bits))?;
                self.function.broadcast(scalar, &physical)?
            }
            ArrayOperation::Iota(iota) => self.iota(&physical, iota.dimension(), data_type)?,
            ArrayOperation::IotaLike(iota) => self.iota(&physical, iota.dimension(), data_type)?,
            ArrayOperation::Add(_) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.add(left, right)?
            }
            ArrayOperation::Sub(_) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.subtract(left, right)?
            }
            ArrayOperation::SaturatingSub(_) => {
                return Err(unsupported(operation.name(), "integer saturation has no qualified cuTile implementation"));
            }
            ArrayOperation::Mul(_) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.multiply(left, right)?
            }
            ArrayOperation::Div(_) if matches!(data_type, DataType::F16 | DataType::F32 | DataType::F64) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.divide(left, right)?
            }
            ArrayOperation::Neg(_) => {
                let value = input(self, 0)?;
                self.function.negate(value)?
            }
            ArrayOperation::Exp(exp) => match exp.accuracy() {
                Accuracy::Default | Accuracy::Highest => {
                    let value = input(self, 0)?;
                    self.function.exp(value)?
                }
                Accuracy::Tolerance(_) => {
                    return Err(unsupported(operation.name(), "cuTile has no qualified error tolerance"));
                }
            },
            ArrayOperation::Max(_) | ArrayOperation::Min(_) => {
                let maximum = matches!(operation, ArrayOperation::Max(_));
                let signedness = signedness(targets[0]);
                if data_type == DataType::Boolean {
                    let (left, right) = (input(self, 0)?, input(self, 1)?);
                    if maximum { self.function.or(left, right)? } else { self.function.and(left, right)? }
                } else if data_type.is_floating_point() {
                    // The extrema of Tile IR return the other operand for a NaN, and the canonical extrema
                    // return the NaN.
                    let left = input(self, 0)?;
                    let left_nan = self.function.compare(ComparisonDirection::NotEqual, left, left, signedness)?;
                    let left = input(self, 0)?;
                    let right = input(self, 1)?;
                    let right_nan = self.function.compare(ComparisonDirection::NotEqual, right, right, signedness)?;
                    let right = input(self, 1)?;
                    let (first, second) = (input(self, 0)?, input(self, 1)?);
                    let extremum = self.extremum(maximum, first, second, signedness)?;
                    let extremum = self.function.select(right_nan, right, extremum)?;
                    self.function.select(left_nan, left, extremum)?
                } else {
                    let (left, right) = (input(self, 0)?, input(self, 1)?);
                    self.extremum(maximum, left, right, signedness)?
                }
            }
            ArrayOperation::Compare(operation) => {
                let (left, right) = (input(self, 0)?, input(self, 1)?);
                self.function.compare(operation.direction(), left, right, signedness(targets[0]))?
            }
            ArrayOperation::Select(_) => {
                let (condition, on_true, on_false) = (input(self, 0)?, input(self, 1)?, input(self, 2)?);
                self.function.select(condition, on_true, on_false)?
            }
            ArrayOperation::ConvertElementType(operation) => {
                if sources[0] == data_type {
                    return Ok(inputs[0].clone());
                }
                if operation.bitcast() {
                    let source = element(sources[0])?;
                    let width = |element| match element {
                        ScalarType::F16 | ScalarType::BF16 => 16,
                        ScalarType::I32 | ScalarType::F32 => 32,
                        _ => 64,
                    };
                    if validate_shape(&types[0])? != shape
                        || sources[0] == DataType::Boolean
                        || data_type == DataType::Boolean
                        || width(source) != width(target)
                    {
                        return Err(unsupported(
                            operation.name(),
                            "bitcasts require equal-width non-Boolean element types",
                        ));
                    }
                    let value = input(self, 0)?;
                    self.function.bitcast(value, target)?
                } else if sources[0].is_floating_point() && data_type == DataType::Boolean {
                    let value = input(self, 0)?;
                    let zero = self.function.scalar(element(sources[0])?, 0)?;
                    self.function.compare(ComparisonDirection::NotEqual, value, zero, Signedness::Signed)?
                } else if sources[0].is_floating_point() && data_type.is_integer() {
                    return Err(unsupported(operation.name(), "floating-point to integer saturation is unqualified"));
                } else {
                    let value = input(self, 0)?;
                    self.convert(value, sources[0], data_type)?
                }
            }
            ArrayOperation::Reshape(_)
                if validate_shape(&types[0])?.iter().all(|extent| extent.is_power_of_two())
                    && shape.iter().all(|extent| extent.is_power_of_two()) =>
            {
                let value = input(self, 0)?;
                self.function.reshape(value, &physical)?
            }
            ArrayOperation::Broadcast(broadcast) => {
                self.broadcast(operation.name(), inputs[0], &types[0], broadcast.output_axes(), &physical)?
            }
            ArrayOperation::BroadcastLike(broadcast) => {
                self.broadcast(operation.name(), inputs[0], &types[0], broadcast.output_axes(), &physical)?
            }
            ArrayOperation::Transpose(operation) => {
                let permutation = operation.permutation().normalize(shape.len()).map_err(ProgramError::from)?;
                let value = input(self, 0)?;
                self.function.permute(value, &permutation)?
            }
            ArrayOperation::Reduce(reduce)
                if matches!(reduce.kind(), ReductionKind::Sum | ReductionKind::Max | ReductionKind::Min) =>
            {
                if reduce.axes().is_empty() {
                    return Ok(inputs[0].clone());
                }
                let input_shape = validate_shape(&types[0])?;
                let sum = reduce.kind() == ReductionKind::Sum;
                let narrow = matches!(data_type, DataType::F16 | DataType::BF16);
                if !sum && narrow {
                    return Err(unsupported(
                        operation.name(),
                        "narrow floating-point extremum reductions are unqualified",
                    ));
                }
                if !sum && data_type == DataType::Boolean {
                    return Err(unsupported(operation.name(), "extremum reductions of Boolean inputs are unqualified"));
                }
                if !sum && data_type.is_integer() {
                    return Err(unsupported(operation.name(), "integer extremum reduction identities are unsupported"));
                }
                if sources[0] == DataType::Boolean {
                    return Err(unsupported(operation.name(), "sum reductions of Boolean inputs are unqualified"));
                }
                // Narrow sums accumulate in F32 and round once. The padding of the operand takes the identity of
                // the reduction.
                let accumulated = if narrow { DataType::F32 } else { sources[0] };
                let mask = self.shape_mask(&input_shape)?;
                let valid = self.emit(&mask)?;
                let argument = self.converted(inputs[0], sources[0], accumulated)?;
                let (reduction, identity) = match (reduce.kind(), accumulated) {
                    (ReductionKind::Sum, _) => (Reduction::Sum, 0),
                    (ReductionKind::Max, DataType::F32) => (Reduction::Maximum, f32::NEG_INFINITY.to_bits() as u64),
                    (ReductionKind::Max, _) => (Reduction::Maximum, f64::NEG_INFINITY.to_bits()),
                    (_, DataType::F32) => (Reduction::Minimum, f32::INFINITY.to_bits() as u64),
                    _ => (Reduction::Minimum, f64::INFINITY.to_bits()),
                };
                let identity = self.function.scalar(element(accumulated)?, identity)?;
                let mut result = self.function.select(valid, argument, identity)?;
                // An extremum of Tile IR ignores a NaN, and the canonical extremum is NaN when any element is.
                let mut any_nan = None;
                if !sum {
                    let valid = self.emit(&mask)?;
                    let value = self.emit(inputs[0])?;
                    let nan = self.function.compare(ComparisonDirection::NotEqual, value, value, Signedness::Signed)?;
                    let nan = self.function.and(valid, nan)?;
                    any_nan = Some(self.function.extend(nan, ScalarType::I32, Signedness::Unsigned)?);
                }
                let mut axes = reduce.axes().to_vec();
                axes.sort_unstable_by(|left, right| right.cmp(left));
                for axis in axes {
                    result = self.function.reduce(reduction, result, axis, signedness(accumulated))?;
                    if let Some(any_nan) = &mut any_nan {
                        *any_nan = self.function.reduce(Reduction::Maximum, *any_nan, axis, Signedness::Signed)?;
                    }
                }
                if let Some(any_nan) = any_nan {
                    let zero = self.function.scalar(ScalarType::I32, 0)?;
                    let any_nan =
                        self.function.compare(ComparisonDirection::NotEqual, any_nan, zero, Signedness::Signed)?;
                    let nan = if accumulated == DataType::F32 { f32::NAN.to_bits() as u64 } else { f64::NAN.to_bits() };
                    let nan = self.function.scalar(element(accumulated)?, nan)?;
                    self.function.select(any_nan, nan, result)?
                } else {
                    self.convert(result, accumulated, data_type)?
                }
            }
            ArrayOperation::Dot(dot)
                if dot.dimensions() == &DotDimensionNumbers::matmul()
                    && types[0].rank() == 2
                    && types[1].rank() == 2
                    && matches!(data_type, DataType::F16 | DataType::F32 | DataType::F64) =>
            {
                // Narrow results accumulate in F32 and round once. Explicit precision and algorithms require their
                // own qualified input conversions.
                if !dot.precision().is_default() {
                    let precision = dot.precision();
                    return Err(unsupported(
                        operation.name(),
                        &format!("precision `{precision}` has no qualified cuTile MMA conversion"),
                    ));
                }
                if dot.output_sharding().is_some() {
                    return Err(unsupported(operation.name(), "output shardings are unsupported"));
                }
                if sources[0] != sources[1]
                    || !matches!(
                        (sources[0], data_type),
                        (DataType::F16, DataType::F16 | DataType::F32)
                            | (DataType::BF16, DataType::F32)
                            | (DataType::F32, DataType::F32)
                            | (DataType::F64, DataType::F64),
                    )
                {
                    return Err(unsupported(operation.name(), "unsupported cuTile MMA accumulation type"));
                }
                // The padding of each operand is zero, so it adds nothing to the products.
                let left_mask = self.shape_mask(&validate_shape(&types[0])?)?;
                let right_mask = self.shape_mask(&validate_shape(&types[1])?)?;
                let mut operands = Vec::new();
                for (index, mask) in [left_mask, right_mask].iter().enumerate() {
                    let valid = self.emit(mask)?;
                    let value = self.emit(inputs[index])?;
                    let zero = self.function.scalar(element(sources[index])?, 0)?;
                    operands.push(self.function.select(valid, value, zero)?);
                }
                let narrow = data_type == DataType::F16;
                let accumulator = self.function.full(&physical, if narrow { ScalarType::F32 } else { target }, 0)?;
                let product = self.function.multiply_matrices(operands[0], operands[1], accumulator)?;
                if narrow { self.function.float_to_float(product, ScalarType::F16)? } else { product }
            }
            ArrayOperation::ScaledDot(_) => {
                return Err(unsupported(
                    operation.name(),
                    "canonical low-precision byte storage and scaled-dot rounding are not interchangeable with packed \
                     cuTile mma_scaled",
                ));
            }
            _ => return Err(unsupported(operation.name(), "array operation or shape is outside the cuTile subset")),
        };
        Ok(Expression::Tile(result))
    }

    /// Appends the elementwise maximum of `left` and `right` when `maximum` holds and their minimum otherwise.
    fn extremum(
        &mut self,
        maximum: bool,
        left: TileValue,
        right: TileValue,
        signedness: Signedness,
    ) -> Result<TileValue, Error> {
        if maximum {
            self.function.maximum(left, right, signedness)
        } else {
            self.function.minimum(left, right, signedness)
        }
    }

    /// Appends the coordinates of a tile with the physical shape `physical` along `axis`, converted to elements of
    /// type `data_type`. Coordinates in the physical padding exceed the logical extent, which is harmless because
    /// padding never reaches global memory.
    fn iota(&mut self, physical: &[i64], axis: usize, data_type: DataType) -> Result<TileValue, Error> {
        let mut expanded = vec![1; physical.len()];
        expanded[axis] = physical[axis];
        let coordinates = self.function.iota(physical[axis], ScalarType::I64);
        let coordinates = self.function.reshape(coordinates, &expanded)?;
        let coordinates = self.function.broadcast(coordinates, physical)?;
        self.convert(coordinates, DataType::I64, data_type)
    }

    /// Appends the broadcast of `input` to a tile with the physical shape `physical`, where `output_axes` contains
    /// the output axis of each input axis. The input is first reshaped so that it has unit extents along the axes
    /// that it does not occupy.
    fn broadcast(
        &mut self,
        operation: &'static str,
        input: &Expression,
        input_type: &ArrayType,
        output_axes: &[usize],
        physical: &[i64],
    ) -> Result<TileValue, Error> {
        if output_axes.windows(2).any(|axes| axes[0] >= axes[1]) {
            return Err(unsupported(operation, "broadcast axes must preserve source order"));
        }
        let input_shape = physical_shape(&validate_shape(input_type)?);
        let mut expanded = vec![1; physical.len()];
        for (axis, &output_axis) in output_axes.iter().enumerate() {
            expanded[output_axis] = input_shape[axis];
        }
        let value = self.emit(input)?;
        let value = self.function.reshape(value, &expanded)?;
        self.function.broadcast(value, physical)
    }
}

/// Returns how integer operations read the elements of `data_type`.
fn signedness(data_type: DataType) -> Signedness {
    match data_type {
        DataType::Boolean | DataType::U32 | DataType::U64 => Signedness::Unsigned,
        _ => Signedness::Signed,
    }
}

/// Returns power-of-two physical tile extents.
fn physical_shape(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|extent| (*extent).max(1).next_power_of_two() as i64).collect()
}

/// Rejects unbounded expansion and unsupported physical tiles before code generation.
fn validate_tile(shape: &[usize]) -> Result<(), Error> {
    if shape.len() > 4
        || shape
            .iter()
            .try_fold(1usize, |size, extent| size.checked_mul((*extent).max(1).checked_next_power_of_two()?))
            .is_none_or(|count| count > 1_048_576)
    {
        return Err(unsupported("array", "tile exceeds rank four or 1048576 physical elements"));
    }
    Ok(())
}

/// Checks the local sharding, element type, and static physical tile bounds of an intermediate array.
fn validate_shape(r#type: &ArrayType) -> Result<Vec<usize>, Error> {
    element(r#type.data_type())?;
    validate_local_sharding(r#type)?;
    let shape = r#type.static_shape().ok_or_else(|| unsupported("array", "static array shapes are required"))?;
    validate_tile(shape.dimensions())?;
    Ok(shape.dimensions().to_vec())
}

/// Returns the qualified Tile IR element type for an array element type.
fn element(data_type: DataType) -> Result<ScalarType, Error> {
    match (element_type(data_type), data_type) {
        (Some(element), _) => Ok(element),
        (None, DataType::F4E2M1FN) => Err(unsupported(
            "array",
            "canonical FP4 uses byte-per-value storage; packed cuTile FP4 requires an explicit storage and \
             rounding contract",
        )),
        _ => Err(unsupported("array", "element data type is outside the qualified cuTile subset")),
    }
}

/// Charges lowering work to the budget `remaining` before expanding a canonical instruction or literal.
fn charge(remaining: &mut usize, count: usize) -> Result<(), Error> {
    *remaining = remaining
        .checked_sub(count)
        .ok_or_else(|| unsupported("kernel_call", "source construction exceeds the instruction budget"))?;
    Ok(())
}

/// Returns the admission failure of `operation` for `reason`.
fn unsupported(operation: &'static str, reason: &str) -> Error {
    Error::Unsupported { operation, reason: reason.to_owned() }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, ArraySliceAxis, AssertOperation, AssertionError, BroadcastLikeOperation, BroadcastOperation,
        CompareOperation, Condition, ConditionOperation, ConstantOperation, Context, ConvertElementType,
        ConvertElementTypeOperation, Dimension, DimensionAddOperation, DimensionBounds, DimensionDivOperation,
        DimensionFromScalar, DimensionFromScalarOperation, DimensionMaxOperation, DimensionMinOperation,
        DimensionMulOperation, DimensionPowOperation, DimensionRemOperation, DimensionSizeOperation,
        DimensionSubOperation, DimensionToScalarOperation, DimensionType, DimensionVariable, DivOperation, Dot,
        DotAlgorithm, DotAlgorithmPreset, DotInputPrecision, DotOperation, DotPrecision, ExpOperation,
        FillLikeOperation, IotaLikeOperation, IotaOperation, LogicalMesh, MAX_DIMENSION_EXTENT, Max, MaxOperation, Min,
        MinOperation, MulOperation, Neg, NegOperation, NestedTracingContext, OneLikeOperation, OneOperation,
        Placeholder, ProgramBuilder, Reduce, ReduceOperation, ReferenceRead, ReferenceReadOperation, ReferenceSwap,
        ReferenceWrite, ReferenceWriteOperation, ReshapeOperation, SaturatingSubOperation, ScaledDotOperation,
        SelectOperation, Sharding, SubOperation, Tolerance, Tracer, TracingContext, TransposeOperation, WhileOperation,
        ZeroLikeOperation, ZeroOperation, f16,
    };
    use ryft_kernels::{
        BlockMappingError, Grid, GridAxis, KernelCallOperation, KernelDefinition, KernelParameterAccess,
        MappingExpression, ParameterWindow, TILE_LOAD_OPERATION_NAME, TileLoadOperation, accumulate, compare_dimension,
        dot, for_loop, mapped_call, masked_load_or, masked_store, masked_swap, whole_array_parameter, window_mask,
        zeros,
    };

    use crate::kernels::cutile::tests::scalar_copy;

    use super::*;

    /// Value of a branch or of a loop body that is traced inside the body of a kernel.
    type NestedTracer = Tracer<NestedTracingContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>>;

    /// Lowers `definition`, whose grid has at most `maximum_programs` programs, with the default options and schedule.
    fn lowered(definition: &KernelDefinition, maximum_programs: usize) -> TileIr {
        let kernel = VerifiedKernel::new(definition, maximum_programs).unwrap();
        lower(&kernel, &Options::default(), &KernelSchedule::default()).unwrap()
    }

    /// Returns a whole-array parameter of `r#type` with the access `access`.
    fn whole(r#type: &ArrayType, access: KernelParameterAccess) -> (ArrayType, KernelParameterAccess, ParameterWindow) {
        (r#type.clone(), access, ParameterWindow::WholeArray)
    }

    /// Returns a lowering without global parameters whose entry function has no arguments and whose instruction budget
    /// is `remaining`.
    fn empty_lowering(remaining: usize) -> Lowering {
        Lowering { function: Function::new(vec![]).0, globals: Vec::new(), remaining, depth: 1 }
    }

    /// Builds a call over two parallel programs whose parameters have the given types, accesses, and boundary policies.
    /// Every window has three elements, so the second window of a five element array has one padding element, and its
    /// physical tile has four elements.
    fn tiled_call(parameters: Vec<(ArrayType, KernelParameterAccess, BoundaryPolicy)>) -> KernelCallOperation {
        mapped_call(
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

    /// Reason for which admission rejects an in-bounds tile load whose window it cannot prove valid.
    const IN_BOUNDS_REASON: &str =
        "in-bounds tile loads require start bounds that prove the window lies inside the source view";

    /// Returns the operation and reason of the admission failure of `definition`.
    fn rejection(definition: &KernelDefinition) -> (&'static str, String) {
        let kernel = VerifiedKernel::new(definition, 1).unwrap();
        match lower(&kernel, &Options::default(), &KernelSchedule::default()) {
            Err(Error::Unsupported { operation, reason }) => (operation, reason),
            Err(error) => panic!("expected an admission failure, got {error:?}"),
            Ok(_) => panic!("expected an admission failure"),
        }
    }

    /// Loads two elements with padding value −1 at `start` in the view selected by `transforms` from a four-element
    /// input, then stores them in a two-element output.
    fn tile_load_definition(
        boundary: BoundaryPolicy,
        start: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::F32, [4]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(ArrayType::new_static(DataType::F32, [2]), KernelParameterAccess::WriteOnly)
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

    /// Builds two definitions that contain the in-bounds tile load of [`tile_load_definition`] at the start 3, which
    /// the host never executes. The first runs it over an empty grid, which leaves its read-write output unchanged, and
    /// the second runs it in the untaken branch of a condition whose other branch returns the padding value.
    fn unreachable_tile_load_definitions() -> Vec<KernelDefinition> {
        let source = ArrayType::new_static(DataType::F32, [4]);
        let empty_grid = mapped_call(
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
                whole_array_parameter(source.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::new_static(DataType::F32, [2]), KernelParameterAccess::WriteOnly)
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
        vec![empty_grid, untaken_branch]
    }

    /// Builds the dot precision fixture, which multiplies its two 32×32 inputs with `operation`, and returns it
    /// together with the inputs `1.0009765625 · I` and `I`, where `1.0009765625 = 1 + 2⁻¹⁰` is exact in F32 and
    /// TensorFloat-32 and rounds to 1 in BF16.
    fn dot_definition(operation: DotOperation) -> (KernelDefinition, Vec<Array>) {
        let r#type = ArrayType::new_static(DataType::F32, [32, 32]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(r#type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[0].read()?, references[1].read()?];
            let operation = ArrayIrOperation::from(ArrayOperation::Dot(operation));
            references[2].write(&inputs[0].context().bind(operation, vec![], &inputs)?.remove(0))
        })
        .unwrap();
        let diagonal = |value: f32| {
            let elements = (0..32 * 32).map(|index| if index % 33 == 0 { value } else { 0.0 }).collect::<Vec<_>>();
            Array::from_elements(r#type.clone(), &elements).unwrap()
        };
        (definition, vec![diagonal(1.0 + 1.0 / 1024.0), diagonal(1.0)])
    }

    /// Builds the assertion fixture, which checks the constant `condition` with the zero result `operation` and then
    /// copies its one element input to its output.
    fn assertion_definition(operation: KernelOperation, condition: bool) -> KernelDefinition {
        let r#type = ArrayType::new_static(DataType::F32, [1]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(r#type, KernelParameterAccess::WriteOnly).unwrap(),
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

    /// Lowers the kernel of [`fragment_definition`] for one canonical array instruction over inputs of the types
    /// `types`, and returns the text of its module or the failure of the lowering.
    fn array_fragment(operation: ArrayOperation<Array>, types: &[ArrayType]) -> Result<String, Error> {
        let output = operation.infer_output_types(types, &[]).unwrap().remove(0);
        let definition = fragment_definition(&operation, types, &output).unwrap();
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        lower(&kernel, &Options::default(), &KernelSchedule::default()).map(|lowered| lowered.text().to_owned())
    }

    /// Builds the kernel that reads one whole input per type in `types`, applies `operation`, and writes its result
    /// of type `output`, or returns `None` when the canonical kernel does not admit it.
    fn fragment_definition(
        operation: &ArrayOperation<Array>,
        types: &[ArrayType],
        output: &ArrayType,
    ) -> Option<KernelDefinition> {
        let mut parameters = Vec::new();
        for r#type in types {
            parameters.push(whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).ok()?);
        }
        parameters.push(whole_array_parameter(output.clone(), KernelParameterAccess::WriteOnly).ok()?);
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

    #[test]
    fn test_tile_ir_text() {
        let definition = scalar_copy(vec![], false);
        let lowered = lowered(&definition, 1);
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
    fn test_tile_ir_bytecode() {
        let definition = scalar_copy(vec![], false);
        let bytecode = lowered(&definition, 1).bytecode().to_vec();
        assert_eq!(&bytecode[..8], &[0x7f, b'T', b'i', b'l', b'e', b'I', b'R', 0x00]);
        assert_eq!(bytecode, lowered(&definition, 1).bytecode());
        assert_ne!(bytecode, lowered(&scalar_copy(vec![], true), 1).bytecode());
    }

    #[test]
    fn test_tile_ir_grid() {
        assert_eq!(lowered(&scalar_copy(vec![], false), 1).grid(), [1, 1, 1]);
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
        let operation = mapped_call(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        let definition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        assert_eq!(lowered(&definition, 30).grid(), [6, 1, 1]);
    }

    #[test]
    fn test_tile_ir_parameters() {
        let lowered = lowered(&scalar_copy(vec![], false), 1);
        let parameters = vec![Parameter::from_type(&ArrayType::scalar(DataType::F32)).unwrap(); 2];
        assert_eq!(lowered.parameters(), parameters);
        assert_eq!(lowered.into_parameters(), parameters);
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
        let operation = mapped_call(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            references[2].write(&references[0].read()?)?;
            references[3].write(&references[1].read()?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition, 1).text(),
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

        // A scalar copy has one block, its parameters are the two scalars, and its lowering is deterministic.
        let definition = scalar_copy(vec![], false);
        let copy = lowered(&definition, 1);
        assert_eq!(
            copy.text(),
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
        assert_eq!(copy.grid(), [1, 1, 1]);
        assert_eq!(copy.parameters(), vec![Parameter::from_type(&ArrayType::scalar(DataType::F32)).unwrap(); 2]);
        assert_eq!(copy.text(), lowered(&definition, 1).text());
    }

    #[test]
    fn test_lower_memory_ordering() {
        // The second load waits for the first store, and the second store waits for the join of both.
        assert_eq!(
            lowered(&scalar_copy(vec![], true), 1).text(),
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
        let operation = mapped_call(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let input = Array::matrix(2, 3, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 6), Ok(vec![input]));
        assert_eq!(
            lowered(&definition, 6).text(),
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
    fn test_lower_empty_grid() {
        // A grid without blocks still launches one block, which a negative block index never selects.
        assert_eq!(
            lowered(&scalar_copy(vec![GridAxis::parallel(0usize)], true), 1).text(),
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
            "},
        );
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
        let operation = mapped_call(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();
            let first = compare_dimension(context, &coordinates[2], ComparisonDirection::Equal, 0)?;
            first.condition(
                |values: Vec<NestedTracer>| {
                    values[0].write(&zeros::<f32, _>(values[0].context(), [2, 2])?)?;
                    Ok(Vec::<NestedTracer>::new())
                },
                |_values: Vec<NestedTracer>| Ok(Vec::<NestedTracer>::new()),
                vec![references[2].clone()],
            )?;
            let product = dot(&references[0].read()?, &references[1].read()?)?;
            accumulate(context, &references[2], &product, BoundaryPolicy::InBounds)
        })
        .unwrap();
        let left = Array::matrix(2, 4, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let right = Array::matrix(4, 2, vec![1f32, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]).unwrap();
        let product = Array::matrix(2, 2, vec![7f32, 10.0, 19.0, 22.0]).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 2), Ok(vec![product]));
        assert_eq!(
            lowered(&definition, 2).text(),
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
                    %250 = constant <i64: 2> : tile<i64>
                    %251 = reshape %250 : tile<i64> -> tile<1x1xi64>
                    %252 = broadcast %251 : tile<1x1xi64> -> tile<2x1xi64>
                    %253 = cmpi less_than %195, %252, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %254 = constant <i64: 2> : tile<i64>
                    %255 = addi %74, %254 : tile<i64>
                    %256 = reshape %255 : tile<i64> -> tile<1x1xi64>
                    %257 = broadcast %256 : tile<1x1xi64> -> tile<2x1xi64>
                    %258 = cmpi less_than %198, %257, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %259 = andi %253, %258 : tile<2x1xi1>
                    %260 = constant <i64: 2> : tile<i64>
                    %261 = reshape %260 : tile<i64> -> tile<1x1xi64>
                    %262 = broadcast %261 : tile<1x1xi64> -> tile<1x2xi64>
                    %263 = cmpi less_than %200, %262, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %264 = constant <i64: 2> : tile<i64>
                    %265 = addi %76, %264 : tile<i64>
                    %266 = reshape %265 : tile<i64> -> tile<1x1xi64>
                    %267 = broadcast %266 : tile<1x1xi64> -> tile<1x2xi64>
                    %268 = cmpi less_than %203, %267, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %269 = andi %263, %268 : tile<1x2xi1>
                    %270 = broadcast %259 : tile<2x1xi1> -> tile<2x2xi1>
                    %271 = broadcast %269 : tile<1x2xi1> -> tile<2x2xi1>
                    %272 = andi %270, %271 : tile<2x2xi1>
                    %273 = broadcast %198 : tile<2x1xi64> -> tile<2x2xi64>
                    %274 = exti %31 signed : tile<i32> -> tile<i64>
                    %275 = reshape %274 : tile<i64> -> tile<1x1xi64>
                    %276 = broadcast %275 : tile<1x1xi64> -> tile<2x2xi64>
                    %277 = cmpi less_than %273, %276, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %278 = constant <i64: 2> : tile<i64>
                    %279 = reshape %278 : tile<i64> -> tile<1x1xi64>
                    %280 = broadcast %279 : tile<1x1xi64> -> tile<2x2xi64>
                    %281 = muli %273, %280 : tile<2x2xi64>
                    %282 = broadcast %203 : tile<1x2xi64> -> tile<2x2xi64>
                    %283 = exti %33 signed : tile<i32> -> tile<i64>
                    %284 = reshape %283 : tile<i64> -> tile<1x1xi64>
                    %285 = broadcast %284 : tile<1x1xi64> -> tile<2x2xi64>
                    %286 = cmpi less_than %282, %285, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %287 = andi %277, %286 : tile<2x2xi1>
                    %288 = addi %281, %282 : tile<2x2xi64>
                    %289 = reshape %10 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %290 = broadcast %289 : tile<1x1xptr<f32>> -> tile<2x2xptr<f32>>
                    %291 = offset %290, %288 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                    %292 = andi %287, %272 : tile<2x2xi1>
                    %404, %405 = for %293 in (%65 to %64, step %66) : \
                        tile<i32> iter_values(%294 = %15, %295 = %15) -> (token, token) {
                      %296 = exti %293 signed : tile<i32> -> tile<i64>
                      %297 = muli %296, %69 : tile<i64>
                      %298 = muli %296, %70 : tile<i64>
                      %299 = cmpi equal %296, %77, signed : tile<i64> -> tile<i1>
                      %355, %356 = if %299 -> (token, token) {
                        %300 = constant <f32: 0.0> : tile<2x2xf32>
                        %301 = iota : tile<2xi64>
                        %302 = reshape %301 : tile<2xi64> -> tile<2x1xi64>
                        %303 = reshape %74 : tile<i64> -> tile<1x1xi64>
                        %304 = broadcast %303 : tile<1x1xi64> -> tile<2x1xi64>
                        %305 = addi %304, %302 : tile<2x1xi64>
                        %306 = iota : tile<2xi64>
                        %307 = reshape %306 : tile<2xi64> -> tile<1x2xi64>
                        %308 = reshape %76 : tile<i64> -> tile<1x1xi64>
                        %309 = broadcast %308 : tile<1x1xi64> -> tile<1x2xi64>
                        %310 = addi %309, %307 : tile<1x2xi64>
                        %311 = constant <i64: 2> : tile<i64>
                        %312 = reshape %311 : tile<i64> -> tile<1x1xi64>
                        %313 = broadcast %312 : tile<1x1xi64> -> tile<2x1xi64>
                        %314 = cmpi less_than %302, %313, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %315 = constant <i64: 2> : tile<i64>
                        %316 = addi %74, %315 : tile<i64>
                        %317 = reshape %316 : tile<i64> -> tile<1x1xi64>
                        %318 = broadcast %317 : tile<1x1xi64> -> tile<2x1xi64>
                        %319 = cmpi less_than %305, %318, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %320 = andi %314, %319 : tile<2x1xi1>
                        %321 = constant <i64: 2> : tile<i64>
                        %322 = reshape %321 : tile<i64> -> tile<1x1xi64>
                        %323 = broadcast %322 : tile<1x1xi64> -> tile<1x2xi64>
                        %324 = cmpi less_than %307, %323, signed : tile<1x2xi64> -> tile<1x2xi1>
                        %325 = constant <i64: 2> : tile<i64>
                        %326 = addi %76, %325 : tile<i64>
                        %327 = reshape %326 : tile<i64> -> tile<1x1xi64>
                        %328 = broadcast %327 : tile<1x1xi64> -> tile<1x2xi64>
                        %329 = cmpi less_than %310, %328, signed : tile<1x2xi64> -> tile<1x2xi1>
                        %330 = andi %324, %329 : tile<1x2xi1>
                        %331 = broadcast %320 : tile<2x1xi1> -> tile<2x2xi1>
                        %332 = broadcast %330 : tile<1x2xi1> -> tile<2x2xi1>
                        %333 = andi %331, %332 : tile<2x2xi1>
                        %334 = broadcast %305 : tile<2x1xi64> -> tile<2x2xi64>
                        %335 = exti %31 signed : tile<i32> -> tile<i64>
                        %336 = reshape %335 : tile<i64> -> tile<1x1xi64>
                        %337 = broadcast %336 : tile<1x1xi64> -> tile<2x2xi64>
                        %338 = cmpi less_than %334, %337, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                        %339 = constant <i64: 2> : tile<i64>
                        %340 = reshape %339 : tile<i64> -> tile<1x1xi64>
                        %341 = broadcast %340 : tile<1x1xi64> -> tile<2x2xi64>
                        %342 = muli %334, %341 : tile<2x2xi64>
                        %343 = broadcast %310 : tile<1x2xi64> -> tile<2x2xi64>
                        %344 = exti %33 signed : tile<i32> -> tile<i64>
                        %345 = reshape %344 : tile<i64> -> tile<1x1xi64>
                        %346 = broadcast %345 : tile<1x1xi64> -> tile<2x2xi64>
                        %347 = cmpi less_than %343, %346, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                        %348 = andi %338, %347 : tile<2x2xi1>
                        %349 = addi %342, %343 : tile<2x2xi64>
                        %350 = reshape %10 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                        %351 = broadcast %350 : tile<1x1xptr<f32>> -> tile<2x2xptr<f32>>
                        %352 = offset %351, %349 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                        %353 = andi %348, %333 : tile<2x2xi1>
                        %354 = store_ptr_tko weak %352, %300, %353 token=%294 : \
                            tile<2x2xptr<f32>>, tile<2x2xf32>, tile<2x2xi1> -> token
                        yield %354, %354 : token, token
                      } else {
                        yield %294, %295 : token, token
                      }
                      %357 = reshape %297 : tile<i64> -> tile<1x1xi64>
                      %358 = broadcast %357 : tile<1x1xi64> -> tile<1x2xi64>
                      %359 = addi %358, %84 : tile<1x2xi64>
                      %360 = addi %297, %99 : tile<i64>
                      %361 = reshape %360 : tile<i64> -> tile<1x1xi64>
                      %362 = broadcast %361 : tile<1x1xi64> -> tile<1x2xi64>
                      %363 = cmpi less_than %359, %362, signed : tile<1x2xi64> -> tile<1x2xi1>
                      %364 = andi %98, %363 : tile<1x2xi1>
                      %365 = broadcast %364 : tile<1x2xi1> -> tile<2x2xi1>
                      %366 = andi %100, %365 : tile<2x2xi1>
                      %367 = broadcast %359 : tile<1x2xi64> -> tile<2x2xi64>
                      %368 = cmpi less_than %367, %112, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                      %369 = andi %105, %368 : tile<2x2xi1>
                      %370 = addi %109, %367 : tile<2x2xi64>
                      %371 = offset %114, %370 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                      %372 = andi %369, %366 : tile<2x2xi1>
                      %373, %374 = load_ptr_tko weak %371, %372, %117 token=%356 : \
                          tile<2x2xptr<f32>>, tile<2x2xi1>, tile<2x2xf32> -> tile<2x2xf32>, token
                      %375 = join_tokens %355, %374 : token
                      %376 = reshape %298 : tile<i64> -> tile<1x1xi64>
                      %377 = broadcast %376 : tile<1x1xi64> -> tile<2x1xi64>
                      %378 = addi %377, %119 : tile<2x1xi64>
                      %379 = addi %298, %129 : tile<i64>
                      %380 = reshape %379 : tile<i64> -> tile<1x1xi64>
                      %381 = broadcast %380 : tile<1x1xi64> -> tile<2x1xi64>
                      %382 = cmpi less_than %378, %381, signed : tile<2x1xi64> -> tile<2x1xi1>
                      %383 = andi %128, %382 : tile<2x1xi1>
                      %384 = broadcast %383 : tile<2x1xi1> -> tile<2x2xi1>
                      %385 = andi %384, %140 : tile<2x2xi1>
                      %386 = broadcast %378 : tile<2x1xi64> -> tile<2x2xi64>
                      %387 = cmpi less_than %386, %143, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                      %388 = muli %386, %146 : tile<2x2xi64>
                      %389 = andi %387, %151 : tile<2x2xi1>
                      %390 = addi %388, %147 : tile<2x2xi64>
                      %391 = offset %153, %390 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                      %392 = andi %389, %385 : tile<2x2xi1>
                      %393, %394 = load_ptr_tko weak %391, %392, %156 token=%356 : \
                          tile<2x2xptr<f32>>, tile<2x2xi1>, tile<2x2xf32> -> tile<2x2xf32>, token
                      %395 = join_tokens %375, %394 : token
                      %396 = select %175, %373, %178 : tile<2x2xi1>, tile<2x2xf32>
                      %397 = select %189, %393, %192 : tile<2x2xi1>, tile<2x2xf32>
                      %398 = mmaf %396, %397, %193 : tile<2x2xf32>, tile<2x2xf32>, tile<2x2xf32>
                      %399, %400 = load_ptr_tko weak %245, %246, %249 token=%356 : \
                          tile<2x2xptr<f32>>, tile<2x2xi1>, tile<2x2xf32> -> tile<2x2xf32>, token
                      %401 = join_tokens %395, %400 : token
                      %402 = addf %399, %398 : tile<2x2xf32>
                      %403 = store_ptr_tko weak %291, %402, %292 token=%401 : \
                          tile<2x2xptr<f32>>, tile<2x2xf32>, tile<2x2xi1> -> token
                      continue %403, %403 : token, token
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
        let call = mapped_call(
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
            lowered(&definition, 2).text(),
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
        let operation = mapped_call(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let inputs =
                vec![references[2].read()?, references[0].read()?, references[1].read()?, references[2].clone()];
            for_loop(context, 0..3, inputs, |_, values: Vec<NestedTracer>| {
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
            lowered(&definition, 1).text(),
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
        let operation = mapped_call(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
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
            lowered(&definition, 1).text(),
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
                whole_array_parameter(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap(),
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
            lowered(&definition, 1).text(),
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
    fn test_lower_scratch_budget() {
        let definition = scalar_copy(vec![], false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        assert!(matches!(
            lower(&kernel, &Options::default(), &KernelSchedule::default().with_maximum_scratch_bytes(0)),
            Err(Error::Unsupported { operation: "kernel_call", reason })
                if reason == "cuTile does not expose a validated compiler scratch-memory bound",
        ));
    }

    #[test]
    fn test_lower_signature_budget() {
        let definition = scalar_copy(vec![], false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        let options = Options::default().with_maximum_instructions(1).unwrap();
        assert!(matches!(
            lower(&kernel, &options, &KernelSchedule::default()),
            Err(Error::Unsupported { operation: "kernel_call", reason })
                if reason == "source construction exceeds the instruction budget",
        ));
    }

    #[test]
    fn test_lower_batched_folded_transforms() {
        let definition = scalar_copy(vec![], false).batched(2, &[Some(0), Some(0)], 2).unwrap();
        let lowered = lowered(&definition, 2);
        assert_eq!(lowered.grid(), [2, 1, 1]);
        assert_eq!(
            lowered.parameters(),
            vec![Parameter::from_type(&ArrayType::new_static(DataType::F32, [2])).unwrap(); 2],
        );
        assert_eq!(definition.body().instructions().len(), 2);
    }

    #[test]
    fn test_lower_sequential_mapping_wider_than_i32() {
        // The last coordinate starts at 2^31. Its product must stay in the dimension representation even though
        // the physical loop counter itself fits in I32.
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::Masked,
            starts: vec![MappingExpression::GridCoordinate(0) * MappingExpression::Constant(65536)],
        };
        let call = mapped_call(
            Grid::new(vec![GridAxis::sequential(32769usize)]).unwrap(),
            vec![(ArrayType::new_static(DataType::I32, [1]), KernelParameterAccess::ReadOnly, window)],
            vec![],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        assert_eq!(
            lowered(&definition, 1).text(),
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
    fn test_lower_grid_suites() {
        let empty = indoc! {"
            cuda_tile.module @ryft {
              entry @ryft_cutile_kernel() {
                return
              }
            }
        "};
        assert_eq!(lowered(&empty_grid_kernel(vec![]), 1).text(), empty);
        assert_eq!(lowered(&empty_grid_kernel(vec![GridAxis::sequential(1usize); 100]), 1).text(), empty);
        assert_eq!(
            lowered(&empty_grid_kernel(vec![GridAxis::parallel(2usize), GridAxis::sequential(2usize)]), 1).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel() {
                    return
                  }
                }
            "},
        );
        assert_eq!(
            lowered(&empty_grid_kernel(vec![GridAxis::parallel(0usize)]), 1).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel() {
                    return
                  }
                }
            "},
        );
        assert_eq!(
            rejection(&empty_grid_kernel(vec![GridAxis::sequential(2usize); 17])),
            ("kernel_call", "generated control flow exceeds sixteen nested suites".to_owned()),
        );
    }

    #[test]
    fn test_lower_repeated_slices() {
        let slice = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 4, 1)] };
        let definition = tile_load_definition(BoundaryPolicy::Masked, 2, vec![slice; 205]);
        // Every slice clips its limit once, so the module grows linearly with the number of slices.
        let text = lowered(&definition, 1).text().to_owned();
        assert_eq!(text.lines().filter(|line| line.contains(" = mini ")).count(), 205);
        assert_eq!(text.lines().count(), 1094);
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1f32, 2.0, 3.0, 4.0]).unwrap()], 1),
            Ok(vec![Array::vector(vec![3f32, 4.0]).unwrap()]),
        );
    }

    #[test]
    fn test_lower_dead_swap() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(7.0f32)?))?;
            references[0].swap(&value)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::scalar(7.0f32).unwrap()]));
        assert_eq!(
            lowered(&definition, 1).text(),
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
                whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                whole_array_parameter(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(7.0f32)?))?;
            references[1].write(&references[0].swap(&value)?)
        })
        .unwrap();
        let initial = Array::scalar(3.0f32).unwrap();
        assert_eq!(definition.interpret(vec![initial.clone()], 1), Ok(vec![Array::scalar(7.0f32).unwrap(), initial]));
        assert_eq!(
            lowered(&definition, 1).text(),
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
    fn test_lower_empty_while_body() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly).unwrap()],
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
            lowered(&definition, 1).text(),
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
                whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(r#type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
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
    }

    #[test]
    fn test_lower_dot_precision() {
        // The host default preserves the diagonal value, and the default precision lowers to one matrix
        // multiply-accumulate over the unconverted operands that accumulates into an F32 tile.
        let (definition, inputs) = dot_definition(DotOperation::matmul());
        assert_eq!(definition.interpret(inputs.clone(), 1), Ok(vec![inputs[0].clone()]));
        assert_eq!(
            lowered(&definition, 1).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>, %8: tile<i32>, %9: tile<i32>, \
                      %10: tile<ptr<f32>>, %11: tile<i32>, %12: tile<i32>, %13: tile<i32>, %14: tile<i32>) {
                    %15 = make_token : token
                    %16 = assume div_by<32>, %1 : tile<i32>
                    %17 = assume div_by<32>, %2 : tile<i32>
                    %18 = assume div_by<32>, %6 : tile<i32>
                    %19 = assume div_by<32>, %7 : tile<i32>
                    %20 = assume div_by<32>, %11 : tile<i32>
                    %21 = assume div_by<32>, %12 : tile<i32>
                    %22 = assume bounded<0, ?>, %16 : tile<i32>
                    %23 = assume div_by<32>, %22 : tile<i32>
                    %24 = assume bounded<0, ?>, %17 : tile<i32>
                    %25 = assume div_by<32>, %24 : tile<i32>
                    %26 = assume bounded<0, ?>, %18 : tile<i32>
                    %27 = assume div_by<32>, %26 : tile<i32>
                    %28 = assume bounded<0, ?>, %19 : tile<i32>
                    %29 = assume div_by<32>, %28 : tile<i32>
                    %30 = assume bounded<0, ?>, %20 : tile<i32>
                    %31 = assume div_by<32>, %30 : tile<i32>
                    %32 = assume bounded<0, ?>, %21 : tile<i32>
                    %33 = assume div_by<32>, %32 : tile<i32>
                    %34 = iota : tile<32xi64>
                    %35 = reshape %34 : tile<32xi64> -> tile<32x1xi64>
                    %36 = constant <i64: 0> : tile<i64>
                    %37 = reshape %36 : tile<i64> -> tile<1x1xi64>
                    %38 = broadcast %37 : tile<1x1xi64> -> tile<32x1xi64>
                    %39 = addi %38, %35 : tile<32x1xi64>
                    %40 = iota : tile<32xi64>
                    %41 = reshape %40 : tile<32xi64> -> tile<1x32xi64>
                    %42 = constant <i64: 0> : tile<i64>
                    %43 = reshape %42 : tile<i64> -> tile<1x1xi64>
                    %44 = broadcast %43 : tile<1x1xi64> -> tile<1x32xi64>
                    %45 = addi %44, %41 : tile<1x32xi64>
                    %46 = constant <i64: 32> : tile<i64>
                    %47 = reshape %46 : tile<i64> -> tile<1x1xi64>
                    %48 = broadcast %47 : tile<1x1xi64> -> tile<32x1xi64>
                    %49 = cmpi less_than %35, %48, signed : tile<32x1xi64> -> tile<32x1xi1>
                    %50 = constant <i64: 0> : tile<i64>
                    %51 = constant <i64: 32> : tile<i64>
                    %52 = addi %50, %51 : tile<i64>
                    %53 = reshape %52 : tile<i64> -> tile<1x1xi64>
                    %54 = broadcast %53 : tile<1x1xi64> -> tile<32x1xi64>
                    %55 = cmpi less_than %39, %54, signed : tile<32x1xi64> -> tile<32x1xi1>
                    %56 = andi %49, %55 : tile<32x1xi1>
                    %57 = constant <i64: 32> : tile<i64>
                    %58 = reshape %57 : tile<i64> -> tile<1x1xi64>
                    %59 = broadcast %58 : tile<1x1xi64> -> tile<1x32xi64>
                    %60 = cmpi less_than %41, %59, signed : tile<1x32xi64> -> tile<1x32xi1>
                    %61 = constant <i64: 0> : tile<i64>
                    %62 = constant <i64: 32> : tile<i64>
                    %63 = addi %61, %62 : tile<i64>
                    %64 = reshape %63 : tile<i64> -> tile<1x1xi64>
                    %65 = broadcast %64 : tile<1x1xi64> -> tile<1x32xi64>
                    %66 = cmpi less_than %45, %65, signed : tile<1x32xi64> -> tile<1x32xi1>
                    %67 = andi %60, %66 : tile<1x32xi1>
                    %68 = broadcast %56 : tile<32x1xi1> -> tile<32x32xi1>
                    %69 = broadcast %67 : tile<1x32xi1> -> tile<32x32xi1>
                    %70 = andi %68, %69 : tile<32x32xi1>
                    %71 = broadcast %39 : tile<32x1xi64> -> tile<32x32xi64>
                    %72 = exti %23 signed : tile<i32> -> tile<i64>
                    %73 = reshape %72 : tile<i64> -> tile<1x1xi64>
                    %74 = broadcast %73 : tile<1x1xi64> -> tile<32x32xi64>
                    %75 = cmpi less_than %71, %74, unsigned : tile<32x32xi64> -> tile<32x32xi1>
                    %76 = constant <i64: 32> : tile<i64>
                    %77 = reshape %76 : tile<i64> -> tile<1x1xi64>
                    %78 = broadcast %77 : tile<1x1xi64> -> tile<32x32xi64>
                    %79 = muli %71, %78 : tile<32x32xi64>
                    %80 = broadcast %45 : tile<1x32xi64> -> tile<32x32xi64>
                    %81 = exti %25 signed : tile<i32> -> tile<i64>
                    %82 = reshape %81 : tile<i64> -> tile<1x1xi64>
                    %83 = broadcast %82 : tile<1x1xi64> -> tile<32x32xi64>
                    %84 = cmpi less_than %80, %83, unsigned : tile<32x32xi64> -> tile<32x32xi1>
                    %85 = andi %75, %84 : tile<32x32xi1>
                    %86 = addi %79, %80 : tile<32x32xi64>
                    %87 = reshape %0 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %88 = broadcast %87 : tile<1x1xptr<f32>> -> tile<32x32xptr<f32>>
                    %89 = offset %88, %86 : tile<32x32xptr<f32>>, tile<32x32xi64> -> tile<32x32xptr<f32>>
                    %90 = andi %85, %70 : tile<32x32xi1>
                    %91 = constant <f32: 0.0> : tile<f32>
                    %92 = reshape %91 : tile<f32> -> tile<1x1xf32>
                    %93 = broadcast %92 : tile<1x1xf32> -> tile<32x32xf32>
                    %94, %95 = load_ptr_tko weak %89, %90, %93 token=%15 : \
                        tile<32x32xptr<f32>>, tile<32x32xi1>, tile<32x32xf32> -> tile<32x32xf32>, token
                    %96 = join_tokens %15, %95 : token
                    %97 = iota : tile<32xi64>
                    %98 = reshape %97 : tile<32xi64> -> tile<32x1xi64>
                    %99 = constant <i64: 0> : tile<i64>
                    %100 = reshape %99 : tile<i64> -> tile<1x1xi64>
                    %101 = broadcast %100 : tile<1x1xi64> -> tile<32x1xi64>
                    %102 = addi %101, %98 : tile<32x1xi64>
                    %103 = iota : tile<32xi64>
                    %104 = reshape %103 : tile<32xi64> -> tile<1x32xi64>
                    %105 = constant <i64: 0> : tile<i64>
                    %106 = reshape %105 : tile<i64> -> tile<1x1xi64>
                    %107 = broadcast %106 : tile<1x1xi64> -> tile<1x32xi64>
                    %108 = addi %107, %104 : tile<1x32xi64>
                    %109 = constant <i64: 32> : tile<i64>
                    %110 = reshape %109 : tile<i64> -> tile<1x1xi64>
                    %111 = broadcast %110 : tile<1x1xi64> -> tile<32x1xi64>
                    %112 = cmpi less_than %98, %111, signed : tile<32x1xi64> -> tile<32x1xi1>
                    %113 = constant <i64: 0> : tile<i64>
                    %114 = constant <i64: 32> : tile<i64>
                    %115 = addi %113, %114 : tile<i64>
                    %116 = reshape %115 : tile<i64> -> tile<1x1xi64>
                    %117 = broadcast %116 : tile<1x1xi64> -> tile<32x1xi64>
                    %118 = cmpi less_than %102, %117, signed : tile<32x1xi64> -> tile<32x1xi1>
                    %119 = andi %112, %118 : tile<32x1xi1>
                    %120 = constant <i64: 32> : tile<i64>
                    %121 = reshape %120 : tile<i64> -> tile<1x1xi64>
                    %122 = broadcast %121 : tile<1x1xi64> -> tile<1x32xi64>
                    %123 = cmpi less_than %104, %122, signed : tile<1x32xi64> -> tile<1x32xi1>
                    %124 = constant <i64: 0> : tile<i64>
                    %125 = constant <i64: 32> : tile<i64>
                    %126 = addi %124, %125 : tile<i64>
                    %127 = reshape %126 : tile<i64> -> tile<1x1xi64>
                    %128 = broadcast %127 : tile<1x1xi64> -> tile<1x32xi64>
                    %129 = cmpi less_than %108, %128, signed : tile<1x32xi64> -> tile<1x32xi1>
                    %130 = andi %123, %129 : tile<1x32xi1>
                    %131 = broadcast %119 : tile<32x1xi1> -> tile<32x32xi1>
                    %132 = broadcast %130 : tile<1x32xi1> -> tile<32x32xi1>
                    %133 = andi %131, %132 : tile<32x32xi1>
                    %134 = broadcast %102 : tile<32x1xi64> -> tile<32x32xi64>
                    %135 = exti %27 signed : tile<i32> -> tile<i64>
                    %136 = reshape %135 : tile<i64> -> tile<1x1xi64>
                    %137 = broadcast %136 : tile<1x1xi64> -> tile<32x32xi64>
                    %138 = cmpi less_than %134, %137, unsigned : tile<32x32xi64> -> tile<32x32xi1>
                    %139 = constant <i64: 32> : tile<i64>
                    %140 = reshape %139 : tile<i64> -> tile<1x1xi64>
                    %141 = broadcast %140 : tile<1x1xi64> -> tile<32x32xi64>
                    %142 = muli %134, %141 : tile<32x32xi64>
                    %143 = broadcast %108 : tile<1x32xi64> -> tile<32x32xi64>
                    %144 = exti %29 signed : tile<i32> -> tile<i64>
                    %145 = reshape %144 : tile<i64> -> tile<1x1xi64>
                    %146 = broadcast %145 : tile<1x1xi64> -> tile<32x32xi64>
                    %147 = cmpi less_than %143, %146, unsigned : tile<32x32xi64> -> tile<32x32xi1>
                    %148 = andi %138, %147 : tile<32x32xi1>
                    %149 = addi %142, %143 : tile<32x32xi64>
                    %150 = reshape %5 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %151 = broadcast %150 : tile<1x1xptr<f32>> -> tile<32x32xptr<f32>>
                    %152 = offset %151, %149 : tile<32x32xptr<f32>>, tile<32x32xi64> -> tile<32x32xptr<f32>>
                    %153 = andi %148, %133 : tile<32x32xi1>
                    %154 = constant <f32: 0.0> : tile<f32>
                    %155 = reshape %154 : tile<f32> -> tile<1x1xf32>
                    %156 = broadcast %155 : tile<1x1xf32> -> tile<32x32xf32>
                    %157, %158 = load_ptr_tko weak %152, %153, %156 token=%15 : \
                        tile<32x32xptr<f32>>, tile<32x32xi1>, tile<32x32xf32> -> tile<32x32xf32>, token
                    %159 = join_tokens %96, %158 : token
                    %160 = iota : tile<32xi32>
                    %161 = reshape %160 : tile<32xi32> -> tile<32x1xi32>
                    %162 = iota : tile<32xi32>
                    %163 = reshape %162 : tile<32xi32> -> tile<1x32xi32>
                    %164 = iota : tile<32xi32>
                    %165 = reshape %164 : tile<32xi32> -> tile<32x1xi32>
                    %166 = iota : tile<32xi32>
                    %167 = reshape %166 : tile<32xi32> -> tile<1x32xi32>
                    %168 = constant <i32: 32> : tile<i32>
                    %169 = reshape %168 : tile<i32> -> tile<1x1xi32>
                    %170 = broadcast %169 : tile<1x1xi32> -> tile<32x1xi32>
                    %171 = cmpi less_than %161, %170, signed : tile<32x1xi32> -> tile<32x1xi1>
                    %172 = constant <i32: 32> : tile<i32>
                    %173 = reshape %172 : tile<i32> -> tile<1x1xi32>
                    %174 = broadcast %173 : tile<1x1xi32> -> tile<1x32xi32>
                    %175 = cmpi less_than %163, %174, signed : tile<1x32xi32> -> tile<1x32xi1>
                    %176 = broadcast %171 : tile<32x1xi1> -> tile<32x32xi1>
                    %177 = broadcast %175 : tile<1x32xi1> -> tile<32x32xi1>
                    %178 = andi %176, %177 : tile<32x32xi1>
                    %179 = constant <f32: 0.0> : tile<f32>
                    %180 = reshape %179 : tile<f32> -> tile<1x1xf32>
                    %181 = broadcast %180 : tile<1x1xf32> -> tile<32x32xf32>
                    %182 = select %178, %94, %181 : tile<32x32xi1>, tile<32x32xf32>
                    %183 = constant <i32: 32> : tile<i32>
                    %184 = reshape %183 : tile<i32> -> tile<1x1xi32>
                    %185 = broadcast %184 : tile<1x1xi32> -> tile<32x1xi32>
                    %186 = cmpi less_than %165, %185, signed : tile<32x1xi32> -> tile<32x1xi1>
                    %187 = constant <i32: 32> : tile<i32>
                    %188 = reshape %187 : tile<i32> -> tile<1x1xi32>
                    %189 = broadcast %188 : tile<1x1xi32> -> tile<1x32xi32>
                    %190 = cmpi less_than %167, %189, signed : tile<1x32xi32> -> tile<1x32xi1>
                    %191 = broadcast %186 : tile<32x1xi1> -> tile<32x32xi1>
                    %192 = broadcast %190 : tile<1x32xi1> -> tile<32x32xi1>
                    %193 = andi %191, %192 : tile<32x32xi1>
                    %194 = constant <f32: 0.0> : tile<f32>
                    %195 = reshape %194 : tile<f32> -> tile<1x1xf32>
                    %196 = broadcast %195 : tile<1x1xf32> -> tile<32x32xf32>
                    %197 = select %193, %157, %196 : tile<32x32xi1>, tile<32x32xf32>
                    %198 = constant <f32: 0.0> : tile<32x32xf32>
                    %199 = mmaf %182, %197, %198 : tile<32x32xf32>, tile<32x32xf32>, tile<32x32xf32>
                    %200 = iota : tile<32xi64>
                    %201 = reshape %200 : tile<32xi64> -> tile<32x1xi64>
                    %202 = constant <i64: 0> : tile<i64>
                    %203 = reshape %202 : tile<i64> -> tile<1x1xi64>
                    %204 = broadcast %203 : tile<1x1xi64> -> tile<32x1xi64>
                    %205 = addi %204, %201 : tile<32x1xi64>
                    %206 = iota : tile<32xi64>
                    %207 = reshape %206 : tile<32xi64> -> tile<1x32xi64>
                    %208 = constant <i64: 0> : tile<i64>
                    %209 = reshape %208 : tile<i64> -> tile<1x1xi64>
                    %210 = broadcast %209 : tile<1x1xi64> -> tile<1x32xi64>
                    %211 = addi %210, %207 : tile<1x32xi64>
                    %212 = constant <i64: 32> : tile<i64>
                    %213 = reshape %212 : tile<i64> -> tile<1x1xi64>
                    %214 = broadcast %213 : tile<1x1xi64> -> tile<32x1xi64>
                    %215 = cmpi less_than %201, %214, signed : tile<32x1xi64> -> tile<32x1xi1>
                    %216 = constant <i64: 0> : tile<i64>
                    %217 = constant <i64: 32> : tile<i64>
                    %218 = addi %216, %217 : tile<i64>
                    %219 = reshape %218 : tile<i64> -> tile<1x1xi64>
                    %220 = broadcast %219 : tile<1x1xi64> -> tile<32x1xi64>
                    %221 = cmpi less_than %205, %220, signed : tile<32x1xi64> -> tile<32x1xi1>
                    %222 = andi %215, %221 : tile<32x1xi1>
                    %223 = constant <i64: 32> : tile<i64>
                    %224 = reshape %223 : tile<i64> -> tile<1x1xi64>
                    %225 = broadcast %224 : tile<1x1xi64> -> tile<1x32xi64>
                    %226 = cmpi less_than %207, %225, signed : tile<1x32xi64> -> tile<1x32xi1>
                    %227 = constant <i64: 0> : tile<i64>
                    %228 = constant <i64: 32> : tile<i64>
                    %229 = addi %227, %228 : tile<i64>
                    %230 = reshape %229 : tile<i64> -> tile<1x1xi64>
                    %231 = broadcast %230 : tile<1x1xi64> -> tile<1x32xi64>
                    %232 = cmpi less_than %211, %231, signed : tile<1x32xi64> -> tile<1x32xi1>
                    %233 = andi %226, %232 : tile<1x32xi1>
                    %234 = broadcast %222 : tile<32x1xi1> -> tile<32x32xi1>
                    %235 = broadcast %233 : tile<1x32xi1> -> tile<32x32xi1>
                    %236 = andi %234, %235 : tile<32x32xi1>
                    %237 = broadcast %205 : tile<32x1xi64> -> tile<32x32xi64>
                    %238 = exti %31 signed : tile<i32> -> tile<i64>
                    %239 = reshape %238 : tile<i64> -> tile<1x1xi64>
                    %240 = broadcast %239 : tile<1x1xi64> -> tile<32x32xi64>
                    %241 = cmpi less_than %237, %240, unsigned : tile<32x32xi64> -> tile<32x32xi1>
                    %242 = constant <i64: 32> : tile<i64>
                    %243 = reshape %242 : tile<i64> -> tile<1x1xi64>
                    %244 = broadcast %243 : tile<1x1xi64> -> tile<32x32xi64>
                    %245 = muli %237, %244 : tile<32x32xi64>
                    %246 = broadcast %211 : tile<1x32xi64> -> tile<32x32xi64>
                    %247 = exti %33 signed : tile<i32> -> tile<i64>
                    %248 = reshape %247 : tile<i64> -> tile<1x1xi64>
                    %249 = broadcast %248 : tile<1x1xi64> -> tile<32x32xi64>
                    %250 = cmpi less_than %246, %249, unsigned : tile<32x32xi64> -> tile<32x32xi1>
                    %251 = andi %241, %250 : tile<32x32xi1>
                    %252 = addi %245, %246 : tile<32x32xi64>
                    %253 = reshape %10 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %254 = broadcast %253 : tile<1x1xptr<f32>> -> tile<32x32xptr<f32>>
                    %255 = offset %254, %252 : tile<32x32xptr<f32>>, tile<32x32xi64> -> tile<32x32xptr<f32>>
                    %256 = andi %251, %236 : tile<32x32xi1>
                    %257 = store_ptr_tko weak %255, %199, %256 token=%159 : \
                        tile<32x32xptr<f32>>, tile<32x32xf32>, tile<32x32xi1> -> token
                    return
                  }
                }
            "},
        );

        // Rounding the operands to BF16 rounds the diagonal value to 1 on the host. The input conversions of the
        // matrix multiply-accumulate for an explicit precision are not qualified, so admission rejects every
        // precision other than the default.
        let (definition, inputs) =
            dot_definition(DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_F32));
        assert_eq!(definition.interpret(inputs.clone(), 1), Ok(vec![inputs[1].clone()]));
        assert_eq!(
            rejection(&definition),
            ("dot", "precision `bf16_bf16_f32` has no qualified cuTile MMA conversion".to_owned()),
        );
        for precision in [
            DotPrecision::from(DotInputPrecision::High),
            DotPrecision::from(DotInputPrecision::Highest),
            DotPrecision::from((DotInputPrecision::Default, DotInputPrecision::Highest)),
            DotPrecision::from(DotAlgorithmPreset::F32_F32_F32),
            DotPrecision::from(DotAlgorithmPreset::TF32_TF32_F32),
            DotPrecision::from(DotAlgorithm::new(DataType::F32, DataType::F32, DataType::F32)),
        ] {
            let (definition, _) = dot_definition(DotOperation::matmul().with_precision(precision));
            assert_eq!(
                rejection(&definition),
                ("dot", format!("precision `{precision}` has no qualified cuTile MMA conversion")),
            );
        }
    }

    #[test]
    fn test_lower_assertions() {
        // A true assertion has no results, so the copy that follows it returns `[5.0]` on the host, while a false
        // assertion fails. The generated kernel cannot report an assertion failure to its caller, so admission rejects
        // both forms of the assertion whatever its condition, instead of dropping it.
        let source = Array::vector(vec![5f32]).unwrap();
        let reason = "runtime assertions require native failure propagation".to_owned();
        for operation in [
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(AssertOperation::new("check")))),
            KernelOperation::Portable(ArrayIrOperation::Assert(AssertOperation::new("check"))),
        ] {
            let passing = assertion_definition(operation.clone(), true);
            assert_eq!(passing.interpret(vec![source.clone()], 1), Ok(vec![source.clone()]));
            assert_eq!(rejection(&passing), ("assert", reason.clone()));
            let failing = assertion_definition(operation, false);
            assert_eq!(
                failing.interpret(vec![source.clone()], 1),
                Err(ProgramError::from(AssertionError::Failed { message: "check".to_owned(), observations: vec![] })),
            );
            assert_eq!(rejection(&failing), ("assert", reason.clone()));
        }
    }

    #[test]
    fn test_lower_dimension_decoding() {
        let define = |data_type, bounds| {
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    whole_array_parameter(ArrayType::scalar(data_type), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly).unwrap(),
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
        assert_eq!(
            u32_definition.interpret(vec![Array::scalar(u32::MAX).unwrap()], 1),
            Ok(vec![Array::scalar(i64::from(u32::MAX)).unwrap()]),
        );
        assert_eq!(
            lowered(&u32_definition, 1).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i64>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = make_tensor_view %0, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xi32, strides=[1]>
                    %9 = assume bounded<0, ?>, %4 : tile<i32>
                    %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %11 = constant <i32: 0> : tile<i32>
                    %12 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %13, %14 = load_view_tko weak %12[%11] token = %6 : \
                        partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> tile<1xi32>, token
                    %15 = join_tokens %6, %14 : token
                    %16 = reshape %13 : tile<1xi32> -> tile<i32>
                    %17 = exti %16 unsigned : tile<i32> -> tile<i64>
                    %18 = constant <i32: 0> : tile<i32>
                    %19 = reshape %17 : tile<i64> -> tile<1xi64>
                    %20 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %21 = store_view_tko weak %19, %20[%18] token = %15 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
        let disjoint = DimensionBounds::at_least(i32::MAX as usize + 1);
        let reason = "checked dimension decoding requires a qualified failure path";
        for (data_type, bounds) in [(DataType::I32, unbounded), (DataType::U64, unbounded)] {
            assert_eq!(rejection(&define(data_type, bounds)), ("dimension_from_scalar", reason.to_owned()));
        }
        assert_eq!(
            rejection(&define(DataType::I32, disjoint)),
            ("dimension_from_scalar", "input cannot represent any extent in the declared range".to_owned()),
        );
        let u64_definition = define(DataType::U64, unbounded);
        let limit = i64::MAX as u64;
        assert_eq!(
            u64_definition.interpret(vec![Array::scalar(limit).unwrap()], 1),
            Ok(vec![Array::scalar(i64::MAX).unwrap()]),
        );
        let failing = Array::scalar(limit + 1).unwrap();
        let expected = DimensionFromScalar::<DimensionValue, ArrayType>::to_dimension(
            &failing,
            DimensionVariable::new("extent", unbounded),
        )
        .unwrap_err();
        assert_eq!(u64_definition.interpret(vec![failing], 1), Err(expected));
    }

    #[test]
    fn test_lower_dimension_64_bit_literals_and_extrema() {
        let vector_type = ArrayType::new_static(DataType::I32, [3]);
        let call = mapped_call(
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
            definition.interpret(vec![Array::vector(vec![10i32, 20, 30]).unwrap()], 1),
            Ok(vec![Array::scalar(4_000_000_003i64).unwrap()]),
        );
        assert_eq!(
            lowered(&definition, 1).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i64>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %4 : tile<i32>
                    %8 = make_tensor_view %3, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %9 = constant <i64: 2000000000> : tile<i64>
                    %10 = constant <i64: 2000000005> : tile<i64>
                    %11 = mini %9, %10 signed : tile<i64>
                    %12 = constant <i64: 0> : tile<i64>
                    %13 = constant <i64: 3> : tile<i64>
                    %14 = subi %12, %13 : tile<i64>
                    %15 = constant <i64: 0> : tile<i64>
                    %16 = maxi %14, %15 signed : tile<i64>
                    %17 = constant <i64: 2000000000> : tile<i64>
                    %18 = maxi %16, %17 signed : tile<i64>
                    %19 = addi %11, %18 : tile<i64>
                    %20 = constant <i64: 3> : tile<i64>
                    %21 = addi %19, %20 : tile<i64>
                    %22 = constant <i32: 0> : tile<i32>
                    %23 = reshape %21 : tile<i64> -> tile<1xi64>
                    %24 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %25 = store_view_tko weak %23, %24[%22] token = %6 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_tile_load() {
        // A masked window at element 3 of `[3, 5, 7, 9]` gathers its valid element and takes the padding value for
        // the element beyond the source view.
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        let definition = tile_load_definition(BoundaryPolicy::Masked, 3, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![9f32, -1.0]).unwrap()]));
        assert_eq!(
            lowered(&definition, 1).text(),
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

        // The same window under the in-bounds policy fails on the host. The kernel cannot report that failure at run
        // time, so admission rejects every in-bounds load whose start bounds do not prove the window valid.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 3, vec![]);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 3, limit: 5, extent: 4 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_lower_tile_load_boundaries() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();

        // An in-bounds load whose start bounds prove a wholly valid window lowers like the masked load of that window.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(
            lowered(&definition, 1).text(),
            lowered(&tile_load_definition(BoundaryPolicy::Masked, 2, vec![]), 1).text(),
        );

        // Bounds apply to the selected view `[5, 7, 9]` rather than to the whole source, so the window at element 2 of
        // that view fails even though it lies inside the source.
        let slice = || vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] }];
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 1, slice());
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(
            lowered(&definition, 1).text(),
            lowered(&tile_load_definition(BoundaryPolicy::Masked, 1, slice()), 1).text(),
        );
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, slice());
        assert_eq!(
            definition.interpret(vec![source.clone()], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 2, limit: 4, extent: 3 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));

        // A masked window that starts beyond the view consists entirely of padding.
        let definition = tile_load_definition(BoundaryPolicy::Masked, 4, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![-1f32, -1.0]).unwrap()]));
        lowered(&definition, 1);

        // A window limit beyond the canonical dimension width fails on the host under either policy, and the 64-bit
        // window arithmetic of the kernel would overflow, so admission rejects it even for a masked load.
        let definition = tile_load_definition(BoundaryPolicy::Masked, MAX_DIMENSION_EXTENT - 1, vec![]);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::WindowLimitOverflow {
                axis: 0,
                start: MAX_DIMENSION_EXTENT - 1,
                block_extent: 2,
            })),
        );
        assert_eq!(
            rejection(&definition),
            (
                TILE_LOAD_OPERATION_NAME,
                "tile load start bounds must prove that the window limit fits the canonical dimension width".to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_tile_load_unreachable() {
        // Admission cannot tell whether an in-bounds load runs, so it rejects the load even where the host never
        // executes it.
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        let [empty_grid, untaken_branch] = unreachable_tile_load_definitions().try_into().ok().unwrap();
        let output = Array::vector(vec![1f32, 2.0]).unwrap();
        assert_eq!(empty_grid.interpret(vec![source.clone(), output.clone()], 1), Ok(vec![output]));
        assert_eq!(rejection(&empty_grid), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
        assert_eq!(untaken_branch.interpret(vec![source], 1), Ok(vec![Array::vector(vec![-1f32, -1.0]).unwrap()]));
        assert_eq!(rejection(&untaken_branch), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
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
            references[1].write(&masked_load_or(references[0].context(), &references[0], -1f32)?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition, 2).text(),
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
            let mask = window_mask(context, &references[0])?;
            masked_store(context, &references[0], &value, &mask)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition, 2).text(),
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
            references[1].write(&masked_swap(context, &references[0], &replacement, &mask, -1f32)?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition, 2).text(),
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
                    %72 = exti %8 signed : tile<i32> -> tile<i64>
                    %73 = reshape %72 : tile<i64> -> tile<1xi64>
                    %74 = broadcast %73 : tile<1xi64> -> tile<4xi64>
                    %75 = cmpi less_than %43, %74, unsigned : tile<4xi64> -> tile<4xi1>
                    %76 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %77 = broadcast %76 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %78 = offset %77, %43 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %79 = andi %75, %56 : tile<4xi1>
                    %80 = store_ptr_tko weak %78, %32, %79 token=%70 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    %81 = iota : tile<4xi64>
                    %82 = reshape %28 : tile<i64> -> tile<1xi64>
                    %83 = broadcast %82 : tile<1xi64> -> tile<4xi64>
                    %84 = addi %83, %81 : tile<4xi64>
                    %85 = constant <i64: 3> : tile<i64>
                    %86 = reshape %85 : tile<i64> -> tile<1xi64>
                    %87 = broadcast %86 : tile<1xi64> -> tile<4xi64>
                    %88 = cmpi less_than %81, %87, signed : tile<4xi64> -> tile<4xi1>
                    %89 = constant <i64: 3> : tile<i64>
                    %90 = addi %28, %89 : tile<i64>
                    %91 = reshape %90 : tile<i64> -> tile<1xi64>
                    %92 = broadcast %91 : tile<1xi64> -> tile<4xi64>
                    %93 = cmpi less_than %84, %92, signed : tile<4xi64> -> tile<4xi1>
                    %94 = andi %88, %93 : tile<4xi1>
                    %95 = exti %10 signed : tile<i32> -> tile<i64>
                    %96 = reshape %95 : tile<i64> -> tile<1xi64>
                    %97 = broadcast %96 : tile<1xi64> -> tile<4xi64>
                    %98 = cmpi less_than %84, %97, unsigned : tile<4xi64> -> tile<4xi1>
                    %99 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %100 = broadcast %99 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %101 = offset %100, %84 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %102 = andi %98, %94 : tile<4xi1>
                    %103 = store_ptr_tko weak %101, %71, %102 token=%80 : \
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
                whole_array_parameter(ArrayType::new_static(DataType::I32, [3]), KernelParameterAccess::ReadWrite)
                    .unwrap(),
                whole_array_parameter(ArrayType::new_static(DataType::Boolean, [3]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mask = references[1].read()?;
            let replacement = context.lift(ArrayIrValue::Array(Array::vector(vec![9i32; 3])?))?;
            masked_swap(context, &references[0], &replacement, &mask, -1i32)?;
            Ok(())
        })
        .unwrap();
        for (mask, expected) in [([true, false, true], [9, 2, 9]), ([false, true, false], [1, 9, 3])] {
            let inputs = vec![Array::vector(vec![1i32, 2, 3]).unwrap(), Array::vector(mask.to_vec()).unwrap()];
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![Array::vector(expected.to_vec()).unwrap()]));
        }
        assert_eq!(
            lowered(&definition, 1).text(),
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
    fn test_lower_window_mask() {
        // The mask is false at the padding element of the second window and at the physical padding of every tile.
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [5]), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
            (ArrayType::new_static(DataType::Boolean, [6]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&window_mask(references[0].context(), &references[0])?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition, 2).text(),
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
    }

    #[test]
    fn test_lower_reference_add_update() {
        // The update gathers the window, adds the update to it, and scatters the sum back under the same mask.
        let operation = tiled_call(vec![(
            ArrayType::new_static(DataType::F32, [6]),
            KernelParameterAccess::ReadWrite,
            BoundaryPolicy::InBounds,
        )]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5f32; 3])?))?;
            accumulate(context, &references[0], &value, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition, 2).text(),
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
                    %56 = constant <i64: 3> : tile<i64>
                    %57 = reshape %56 : tile<i64> -> tile<1xi64>
                    %58 = broadcast %57 : tile<1xi64> -> tile<4xi64>
                    %59 = cmpi less_than %27, %58, signed : tile<4xi64> -> tile<4xi1>
                    %60 = constant <i64: 3> : tile<i64>
                    %61 = addi %22, %60 : tile<i64>
                    %62 = reshape %61 : tile<i64> -> tile<1xi64>
                    %63 = broadcast %62 : tile<1xi64> -> tile<4xi64>
                    %64 = cmpi less_than %30, %63, signed : tile<4xi64> -> tile<4xi1>
                    %65 = andi %59, %64 : tile<4xi1>
                    %66 = exti %6 signed : tile<i32> -> tile<i64>
                    %67 = reshape %66 : tile<i64> -> tile<1xi64>
                    %68 = broadcast %67 : tile<1xi64> -> tile<4xi64>
                    %69 = cmpi less_than %30, %68, unsigned : tile<4xi64> -> tile<4xi1>
                    %70 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %71 = broadcast %70 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %72 = offset %71, %30 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %73 = andi %69, %65 : tile<4xi1>
                    %74 = store_ptr_tko weak %72, %55, %73 token=%54 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );

        // A rank-0 parameter has no window, so its only element is loaded and stored directly.
        let r#type = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(r#type, KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::scalar(5f32)?))?;
            accumulate(context, &references[0], &value, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition, 1).text(),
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
                        %42 = constant <i64: 2> : tile<i64>
                        %43 = reshape %42 : tile<i64> -> tile<1xi64>
                        %44 = broadcast %43 : tile<1xi64> -> tile<2xi64>
                        %45 = cmpi less_than %8, %44, signed : tile<2xi64> -> tile<2xi1>
                        %46 = constant <i64: 0> : tile<i64>
                        %47 = constant <i64: 2> : tile<i64>
                        %48 = addi %46, %47 : tile<i64>
                        %49 = reshape %48 : tile<i64> -> tile<1xi64>
                        %50 = broadcast %49 : tile<1xi64> -> tile<2xi64>
                        %51 = cmpi less_than %12, %50, signed : tile<2xi64> -> tile<2xi1>
                        %52 = andi %45, %51 : tile<2xi1>
                        %53 = exti %6 signed : tile<i32> -> tile<i64>
                        %54 = reshape %53 : tile<i64> -> tile<1xi64>
                        %55 = broadcast %54 : tile<1xi64> -> tile<2xi64>
                        %56 = cmpi less_than %12, %55, unsigned : tile<2xi64> -> tile<2xi1>
                        %57 = reshape %0 : tile<ptr<i64>> -> tile<1xptr<i64>>
                        %58 = broadcast %57 : tile<1xptr<i64>> -> tile<2xptr<i64>>
                        %59 = offset %58, %12 : tile<2xptr<i64>>, tile<2xi64> -> tile<2xptr<i64>>
                        %60 = andi %56, %52 : tile<2xi1>
                        %61 = store_ptr_tko weak %59, %41, %60 token=%37 : \
                            tile<2xptr<i64>>, tile<2xi64>, tile<2xi1> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            let r#type = ArrayType::new_static(DataType::I64, shape.clone());
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let update = context.lift(ArrayIrValue::Array(Array::scalar(5u32)?))?;
                accumulate(context, &references[0], &update, BoundaryPolicy::InBounds)
            })
            .unwrap();
            let count = shape.iter().product();
            let input = Array::from_elements(r#type.clone(), &vec![-4i64; count]).unwrap();
            let expected = Array::from_elements(r#type, &vec![1i64; count]).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![expected]));
            assert_eq!(lowered(&definition, 1).text(), expected_text);
        }
    }

    #[test]
    fn test_lower_mixed_signed_unsigned_add() {
        let input = Array::vector(vec![-1i32, i32::MAX]).unwrap();
        let other = Array::vector(vec![2u32, u32::MAX]).unwrap();
        let output = ArrayType::new_static(DataType::I64, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(other.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(output, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let values = [references[0].read()?, references[1].read()?];
            let operation = ArrayOperation::Add(AddOperation::new());
            let sum = values[0].context().bind(operation, vec![], &values)?.remove(0);
            references[2].write(&sum)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![input, other], 1),
            Ok(vec![Array::vector(vec![1i64, 6_442_450_942]).unwrap()]),
        );
        assert_eq!(
            lowered(&definition, 1).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<i64>>, %7: tile<i32>, %8: tile<i32>) {
                    %9 = make_token : token
                    %10 = assume div_by<2>, %1 : tile<i32>
                    %11 = assume div_by<2>, %4 : tile<i32>
                    %12 = assume div_by<2>, %7 : tile<i32>
                    %13 = assume bounded<0, ?>, %10 : tile<i32>
                    %14 = assume div_by<2>, %13 : tile<i32>
                    %15 = assume bounded<0, ?>, %11 : tile<i32>
                    %16 = assume div_by<2>, %15 : tile<i32>
                    %17 = assume bounded<0, ?>, %12 : tile<i32>
                    %18 = assume div_by<2>, %17 : tile<i32>
                    %19 = iota : tile<2xi64>
                    %20 = constant <i64: 0> : tile<i64>
                    %21 = reshape %20 : tile<i64> -> tile<1xi64>
                    %22 = broadcast %21 : tile<1xi64> -> tile<2xi64>
                    %23 = addi %22, %19 : tile<2xi64>
                    %24 = constant <i64: 2> : tile<i64>
                    %25 = reshape %24 : tile<i64> -> tile<1xi64>
                    %26 = broadcast %25 : tile<1xi64> -> tile<2xi64>
                    %27 = cmpi less_than %19, %26, signed : tile<2xi64> -> tile<2xi1>
                    %28 = constant <i64: 0> : tile<i64>
                    %29 = constant <i64: 2> : tile<i64>
                    %30 = addi %28, %29 : tile<i64>
                    %31 = reshape %30 : tile<i64> -> tile<1xi64>
                    %32 = broadcast %31 : tile<1xi64> -> tile<2xi64>
                    %33 = cmpi less_than %23, %32, signed : tile<2xi64> -> tile<2xi1>
                    %34 = andi %27, %33 : tile<2xi1>
                    %35 = exti %14 signed : tile<i32> -> tile<i64>
                    %36 = reshape %35 : tile<i64> -> tile<1xi64>
                    %37 = broadcast %36 : tile<1xi64> -> tile<2xi64>
                    %38 = cmpi less_than %23, %37, unsigned : tile<2xi64> -> tile<2xi1>
                    %39 = reshape %0 : tile<ptr<i32>> -> tile<1xptr<i32>>
                    %40 = broadcast %39 : tile<1xptr<i32>> -> tile<2xptr<i32>>
                    %41 = offset %40, %23 : tile<2xptr<i32>>, tile<2xi64> -> tile<2xptr<i32>>
                    %42 = andi %38, %34 : tile<2xi1>
                    %43 = constant <i32: 0> : tile<i32>
                    %44 = reshape %43 : tile<i32> -> tile<1xi32>
                    %45 = broadcast %44 : tile<1xi32> -> tile<2xi32>
                    %46, %47 = load_ptr_tko weak %41, %42, %45 token=%9 : \
                        tile<2xptr<i32>>, tile<2xi1>, tile<2xi32> -> tile<2xi32>, token
                    %48 = join_tokens %9, %47 : token
                    %49 = iota : tile<2xi64>
                    %50 = constant <i64: 0> : tile<i64>
                    %51 = reshape %50 : tile<i64> -> tile<1xi64>
                    %52 = broadcast %51 : tile<1xi64> -> tile<2xi64>
                    %53 = addi %52, %49 : tile<2xi64>
                    %54 = constant <i64: 2> : tile<i64>
                    %55 = reshape %54 : tile<i64> -> tile<1xi64>
                    %56 = broadcast %55 : tile<1xi64> -> tile<2xi64>
                    %57 = cmpi less_than %49, %56, signed : tile<2xi64> -> tile<2xi1>
                    %58 = constant <i64: 0> : tile<i64>
                    %59 = constant <i64: 2> : tile<i64>
                    %60 = addi %58, %59 : tile<i64>
                    %61 = reshape %60 : tile<i64> -> tile<1xi64>
                    %62 = broadcast %61 : tile<1xi64> -> tile<2xi64>
                    %63 = cmpi less_than %53, %62, signed : tile<2xi64> -> tile<2xi1>
                    %64 = andi %57, %63 : tile<2xi1>
                    %65 = exti %16 signed : tile<i32> -> tile<i64>
                    %66 = reshape %65 : tile<i64> -> tile<1xi64>
                    %67 = broadcast %66 : tile<1xi64> -> tile<2xi64>
                    %68 = cmpi less_than %53, %67, unsigned : tile<2xi64> -> tile<2xi1>
                    %69 = reshape %3 : tile<ptr<i32>> -> tile<1xptr<i32>>
                    %70 = broadcast %69 : tile<1xptr<i32>> -> tile<2xptr<i32>>
                    %71 = offset %70, %53 : tile<2xptr<i32>>, tile<2xi64> -> tile<2xptr<i32>>
                    %72 = andi %68, %64 : tile<2xi1>
                    %73 = constant <i32: 0> : tile<i32>
                    %74 = reshape %73 : tile<i32> -> tile<1xi32>
                    %75 = broadcast %74 : tile<1xi32> -> tile<2xi32>
                    %76, %77 = load_ptr_tko weak %71, %72, %75 token=%9 : \
                        tile<2xptr<i32>>, tile<2xi1>, tile<2xi32> -> tile<2xi32>, token
                    %78 = join_tokens %48, %77 : token
                    %79 = exti %46 signed : tile<2xi32> -> tile<2xi64>
                    %80 = exti %76 unsigned : tile<2xi32> -> tile<2xi64>
                    %81 = addi %79, %80 : tile<2xi64>
                    %82 = iota : tile<2xi64>
                    %83 = constant <i64: 0> : tile<i64>
                    %84 = reshape %83 : tile<i64> -> tile<1xi64>
                    %85 = broadcast %84 : tile<1xi64> -> tile<2xi64>
                    %86 = addi %85, %82 : tile<2xi64>
                    %87 = constant <i64: 2> : tile<i64>
                    %88 = reshape %87 : tile<i64> -> tile<1xi64>
                    %89 = broadcast %88 : tile<1xi64> -> tile<2xi64>
                    %90 = cmpi less_than %82, %89, signed : tile<2xi64> -> tile<2xi1>
                    %91 = constant <i64: 0> : tile<i64>
                    %92 = constant <i64: 2> : tile<i64>
                    %93 = addi %91, %92 : tile<i64>
                    %94 = reshape %93 : tile<i64> -> tile<1xi64>
                    %95 = broadcast %94 : tile<1xi64> -> tile<2xi64>
                    %96 = cmpi less_than %86, %95, signed : tile<2xi64> -> tile<2xi1>
                    %97 = andi %90, %96 : tile<2xi1>
                    %98 = exti %18 signed : tile<i32> -> tile<i64>
                    %99 = reshape %98 : tile<i64> -> tile<1xi64>
                    %100 = broadcast %99 : tile<1xi64> -> tile<2xi64>
                    %101 = cmpi less_than %86, %100, unsigned : tile<2xi64> -> tile<2xi1>
                    %102 = reshape %6 : tile<ptr<i64>> -> tile<1xptr<i64>>
                    %103 = broadcast %102 : tile<1xptr<i64>> -> tile<2xptr<i64>>
                    %104 = offset %103, %86 : tile<2xptr<i64>>, tile<2xi64> -> tile<2xptr<i64>>
                    %105 = andi %101, %97 : tile<2xi1>
                    %106 = store_ptr_tko weak %104, %81, %105 token=%78 : \
                        tile<2xptr<i64>>, tile<2xi64>, tile<2xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_charge() {
        let mut lowering = empty_lowering(1);
        lowering.charge(1).unwrap();
        assert_eq!(lowering.remaining, 0);
        assert!(matches!(lowering.charge(1), Err(Error::Unsupported { operation: "kernel_call", reason })
            if reason == "source construction exceeds the instruction budget"));
    }

    #[test]
    fn test_lowering_constant_tile_and_budget() {
        let mut lowering = empty_lowering(2);
        let oversized = Array::vector(vec![1i32, 2, 3]).unwrap();
        assert!(matches!(lowering.constant(&oversized),
            Err(Error::Unsupported { operation: "kernel_call", reason })
            if reason == "source construction exceeds the instruction budget"));

        // An empty literal still has one physical element.
        let empty = Array::vector(Vec::<i32>::new()).unwrap();
        let value = lowering.constant(&empty).unwrap();
        assert_eq!(lowering.function.r#type(value), &tile(&[1], ScalarType::I32));
        assert_eq!(lowering.remaining, 2);

        let five = ArrayType::new_static(DataType::I32, [1, 1, 1, 1, 1]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(
                    ArrayType::new_static(DataType::I32, [1, 1, 1, 1]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let literal = context.lift(ArrayIrValue::Array(Array::from_fn_elements(five, |_| Ok(1i32))?))?;
            let reduced = context
                .bind(ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)), vec![], &[literal])?
                .remove(0);
            references[0].write(&reduced)
        })
        .unwrap();
        assert_eq!(rejection(&definition), ("array", "tile exceeds rank four or 1048576 physical elements".to_owned()));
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

        // A slice appends its start and its limit once, and an index then fixes the coordinate of the removed axis
        // and retains its validity.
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
        let coordinate = Expression::add(Expression::Tile(start), Expression::dimension(1));
        assert!(fixed == &vec![Some(coordinate.clone())]);
        assert!(validity == &vec![Expression::less_than(coordinate, Expression::Tile(limit))]);
        assert_eq!(lowering.remaining, 8);

        assert!(matches!(lowering.apply_transform(&mut reference, &ArrayReferenceTransform::Index {
            axis: 0, index: ArrayReferenceTransformIndex::Dynamic,
        }, "reference_read"), Err(Error::Unsupported { operation: "reference_read", reason })
            if reason == "dynamic reference transforms are unsupported"));
        assert!(matches!(lowering.apply_transform(&mut reference, &ArrayReferenceTransform::Slice {
            axes: vec![ArraySliceAxis::new(0, 1, 2)],
        }, "reference_read"), Err(Error::Unsupported { operation: "reference_read", reason })
            if reason == "strided reference transforms are unsupported"));
    }

    #[test]
    fn test_lowering_shape_mask() {
        let mut lowering = empty_lowering(10);
        assert!(lowering.shape_mask(&[]).unwrap() == Expression::TRUE);

        // Each axis compares one I32 iota over its physical extent, reshaped along that axis, with its logical extent.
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
        assert!(
            mask == Expression::and(
                Expression::less_than(Expression::Tile(rows), Expression::Scalar(ScalarType::I32, 2)),
                Expression::less_than(Expression::Tile(columns), Expression::Scalar(ScalarType::I32, 3)),
            )
        );
        assert_eq!(lowering.function.r#type(rows), &tile(&[2, 1], ScalarType::I32));
        assert_eq!(lowering.function.r#type(columns), &tile(&[1, 4], ScalarType::I32));
    }

    #[test]
    fn test_lowering_window_indices() {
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
        let (parameter, indices, mask) = lowering.window(&reference).unwrap();
        assert_eq!(parameter, 0);
        let [Expression::Tile(index)] = indices.as_slice() else { unreachable!() };
        let Expression::And(local, _) = &mask else { unreachable!() };
        let Expression::LessThan(local, _) = local.as_ref() else { unreachable!() };
        let Expression::Tile(local) = local.as_ref() else { unreachable!() };
        let (index, local) = (*index, *local);
        assert!(
            mask == Expression::and(
                Expression::less_than(Expression::Tile(local), Expression::dimension(3)),
                Expression::less_than(Expression::Tile(index), Expression::dimension(18)),
            )
        );
        assert_eq!(lowering.function.r#type(local), &tile(&[4], ScalarType::I64));
        assert_eq!(lowering.function.r#type(index), &tile(&[4], ScalarType::I64));
    }

    #[test]
    fn test_lowering_read_indexed_reference() {
        // The read fixes the coordinate 3 of the first axis and reads two elements from coordinate 8 of the second.
        let input = ArrayType::new_static(DataType::F32, [4, 10]);
        let output = ArrayType::new_static(DataType::F32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(input, KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(output, KernelParameterAccess::WriteOnly).unwrap(),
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
        let elements = (0..40).map(|element| element as f32).collect::<Vec<_>>();
        let source = Array::from_elements(ArrayType::new_static(DataType::F32, [4, 10]), &elements).unwrap();
        assert_eq!(definition.interpret(vec![source], 1), Ok(vec![Array::vector(vec![38f32, 39.0]).unwrap()]));
        assert_eq!(
            lowered(&definition, 1).text(),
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
                    %19 = constant <i64: 8> : tile<i64>
                    %20 = addi %18, %19 : tile<i64>
                    %21 = constant <i64: 0> : tile<i64>
                    %22 = constant <i64: 10> : tile<i64>
                    %23 = addi %21, %22 : tile<i64>
                    %24 = constant <i64: 2> : tile<i64>
                    %25 = addi %20, %24 : tile<i64>
                    %26 = mini %23, %25 signed : tile<i64>
                    %27 = iota : tile<2xi64>
                    %28 = reshape %20 : tile<i64> -> tile<1xi64>
                    %29 = broadcast %28 : tile<1xi64> -> tile<2xi64>
                    %30 = addi %29, %27 : tile<2xi64>
                    %31 = constant <i64: 0> : tile<i64>
                    %32 = constant <i64: 3> : tile<i64>
                    %33 = addi %31, %32 : tile<i64>
                    %34 = constant <i64: 2> : tile<i64>
                    %35 = reshape %34 : tile<i64> -> tile<1xi64>
                    %36 = broadcast %35 : tile<1xi64> -> tile<2xi64>
                    %37 = cmpi less_than %27, %36, signed : tile<2xi64> -> tile<2xi1>
                    %38 = reshape %26 : tile<i64> -> tile<1xi64>
                    %39 = broadcast %38 : tile<1xi64> -> tile<2xi64>
                    %40 = cmpi less_than %30, %39, signed : tile<2xi64> -> tile<2xi1>
                    %41 = andi %37, %40 : tile<2xi1>
                    %42 = constant <i64: 0> : tile<i64>
                    %43 = constant <i64: 3> : tile<i64>
                    %44 = addi %42, %43 : tile<i64>
                    %45 = constant <i64: 0> : tile<i64>
                    %46 = constant <i64: 4> : tile<i64>
                    %47 = addi %45, %46 : tile<i64>
                    %48 = cmpi less_than %44, %47, signed : tile<i64> -> tile<i1>
                    %49 = reshape %48 : tile<i1> -> tile<1xi1>
                    %50 = broadcast %49 : tile<1xi1> -> tile<2xi1>
                    %51 = andi %41, %50 : tile<2xi1>
                    %52 = reshape %33 : tile<i64> -> tile<1xi64>
                    %53 = broadcast %52 : tile<1xi64> -> tile<2xi64>
                    %54 = exti %13 signed : tile<i32> -> tile<i64>
                    %55 = reshape %54 : tile<i64> -> tile<1xi64>
                    %56 = broadcast %55 : tile<1xi64> -> tile<2xi64>
                    %57 = cmpi less_than %53, %56, unsigned : tile<2xi64> -> tile<2xi1>
                    %58 = constant <i64: 10> : tile<i64>
                    %59 = reshape %58 : tile<i64> -> tile<1xi64>
                    %60 = broadcast %59 : tile<1xi64> -> tile<2xi64>
                    %61 = muli %53, %60 : tile<2xi64>
                    %62 = exti %15 signed : tile<i32> -> tile<i64>
                    %63 = reshape %62 : tile<i64> -> tile<1xi64>
                    %64 = broadcast %63 : tile<1xi64> -> tile<2xi64>
                    %65 = cmpi less_than %30, %64, unsigned : tile<2xi64> -> tile<2xi1>
                    %66 = andi %57, %65 : tile<2xi1>
                    %67 = addi %61, %30 : tile<2xi64>
                    %68 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %69 = broadcast %68 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %70 = offset %69, %67 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %71 = andi %66, %51 : tile<2xi1>
                    %72 = constant <f32: 0.0> : tile<f32>
                    %73 = reshape %72 : tile<f32> -> tile<1xf32>
                    %74 = broadcast %73 : tile<1xf32> -> tile<2xf32>
                    %75, %76 = load_ptr_tko weak %70, %71, %74 token=%8 : \
                        tile<2xptr<f32>>, tile<2xi1>, tile<2xf32> -> tile<2xf32>, token
                    %77 = join_tokens %8, %76 : token
                    %78 = iota : tile<2xi64>
                    %79 = constant <i64: 0> : tile<i64>
                    %80 = reshape %79 : tile<i64> -> tile<1xi64>
                    %81 = broadcast %80 : tile<1xi64> -> tile<2xi64>
                    %82 = addi %81, %78 : tile<2xi64>
                    %83 = constant <i64: 2> : tile<i64>
                    %84 = reshape %83 : tile<i64> -> tile<1xi64>
                    %85 = broadcast %84 : tile<1xi64> -> tile<2xi64>
                    %86 = cmpi less_than %78, %85, signed : tile<2xi64> -> tile<2xi1>
                    %87 = constant <i64: 0> : tile<i64>
                    %88 = constant <i64: 2> : tile<i64>
                    %89 = addi %87, %88 : tile<i64>
                    %90 = reshape %89 : tile<i64> -> tile<1xi64>
                    %91 = broadcast %90 : tile<1xi64> -> tile<2xi64>
                    %92 = cmpi less_than %82, %91, signed : tile<2xi64> -> tile<2xi1>
                    %93 = andi %86, %92 : tile<2xi1>
                    %94 = exti %17 signed : tile<i32> -> tile<i64>
                    %95 = reshape %94 : tile<i64> -> tile<1xi64>
                    %96 = broadcast %95 : tile<1xi64> -> tile<2xi64>
                    %97 = cmpi less_than %82, %96, unsigned : tile<2xi64> -> tile<2xi1>
                    %98 = reshape %5 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %99 = broadcast %98 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %100 = offset %99, %82 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %101 = andi %97, %93 : tile<2xi1>
                    %102 = store_ptr_tko weak %100, %75, %101 token=%77 : \
                        tile<2xptr<f32>>, tile<2xf32>, tile<2xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_array_zero_and_one() {
        let tile = ArrayType::new_static(DataType::F32, [3]);
        for (operation, input_types, expected) in [
            (
                ArrayOperation::Zero(ZeroOperation::new(tile.clone())),
                vec![],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                        %3 = make_token : token
                        %4 = assume bounded<0, ?>, %1 : tile<i32>
                        %5 = constant <f32: 0.0> : tile<4xf32>
                        %6 = iota : tile<4xi64>
                        %7 = constant <i64: 0> : tile<i64>
                        %8 = reshape %7 : tile<i64> -> tile<1xi64>
                        %9 = broadcast %8 : tile<1xi64> -> tile<4xi64>
                        %10 = addi %9, %6 : tile<4xi64>
                        %11 = constant <i64: 3> : tile<i64>
                        %12 = reshape %11 : tile<i64> -> tile<1xi64>
                        %13 = broadcast %12 : tile<1xi64> -> tile<4xi64>
                        %14 = cmpi less_than %6, %13, signed : tile<4xi64> -> tile<4xi1>
                        %15 = constant <i64: 0> : tile<i64>
                        %16 = constant <i64: 3> : tile<i64>
                        %17 = addi %15, %16 : tile<i64>
                        %18 = reshape %17 : tile<i64> -> tile<1xi64>
                        %19 = broadcast %18 : tile<1xi64> -> tile<4xi64>
                        %20 = cmpi less_than %10, %19, signed : tile<4xi64> -> tile<4xi1>
                        %21 = andi %14, %20 : tile<4xi1>
                        %22 = exti %4 signed : tile<i32> -> tile<i64>
                        %23 = reshape %22 : tile<i64> -> tile<1xi64>
                        %24 = broadcast %23 : tile<1xi64> -> tile<4xi64>
                        %25 = cmpi less_than %10, %24, unsigned : tile<4xi64> -> tile<4xi1>
                        %26 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %27 = broadcast %26 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                        %28 = offset %27, %10 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                        %29 = andi %25, %21 : tile<4xi1>
                        %30 = store_ptr_tko weak %28, %5, %29 token=%3 : \
                            tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                        return
                      }
                    }
                "},
            ),
            (
                ArrayOperation::ZeroLike(ZeroLikeOperation::new()),
                vec![tile.clone()],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                          %4: tile<i32>, %5: tile<i32>) {
                        %6 = make_token : token
                        %7 = assume bounded<0, ?>, %4 : tile<i32>
                        %8 = constant <f32: 0.0> : tile<4xf32>
                        %9 = iota : tile<4xi64>
                        %10 = constant <i64: 0> : tile<i64>
                        %11 = reshape %10 : tile<i64> -> tile<1xi64>
                        %12 = broadcast %11 : tile<1xi64> -> tile<4xi64>
                        %13 = addi %12, %9 : tile<4xi64>
                        %14 = constant <i64: 3> : tile<i64>
                        %15 = reshape %14 : tile<i64> -> tile<1xi64>
                        %16 = broadcast %15 : tile<1xi64> -> tile<4xi64>
                        %17 = cmpi less_than %9, %16, signed : tile<4xi64> -> tile<4xi1>
                        %18 = constant <i64: 0> : tile<i64>
                        %19 = constant <i64: 3> : tile<i64>
                        %20 = addi %18, %19 : tile<i64>
                        %21 = reshape %20 : tile<i64> -> tile<1xi64>
                        %22 = broadcast %21 : tile<1xi64> -> tile<4xi64>
                        %23 = cmpi less_than %13, %22, signed : tile<4xi64> -> tile<4xi1>
                        %24 = andi %17, %23 : tile<4xi1>
                        %25 = exti %7 signed : tile<i32> -> tile<i64>
                        %26 = reshape %25 : tile<i64> -> tile<1xi64>
                        %27 = broadcast %26 : tile<1xi64> -> tile<4xi64>
                        %28 = cmpi less_than %13, %27, unsigned : tile<4xi64> -> tile<4xi1>
                        %29 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %30 = broadcast %29 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                        %31 = offset %30, %13 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                        %32 = andi %28, %24 : tile<4xi1>
                        %33 = store_ptr_tko weak %31, %8, %32 token=%6 : \
                            tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                        return
                      }
                    }
                "},
            ),
            (
                ArrayOperation::One(OneOperation::new(tile.clone())),
                vec![],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                        %3 = make_token : token
                        %4 = assume bounded<0, ?>, %1 : tile<i32>
                        %5 = constant <f32: 1.0> : tile<4xf32>
                        %6 = iota : tile<4xi64>
                        %7 = constant <i64: 0> : tile<i64>
                        %8 = reshape %7 : tile<i64> -> tile<1xi64>
                        %9 = broadcast %8 : tile<1xi64> -> tile<4xi64>
                        %10 = addi %9, %6 : tile<4xi64>
                        %11 = constant <i64: 3> : tile<i64>
                        %12 = reshape %11 : tile<i64> -> tile<1xi64>
                        %13 = broadcast %12 : tile<1xi64> -> tile<4xi64>
                        %14 = cmpi less_than %6, %13, signed : tile<4xi64> -> tile<4xi1>
                        %15 = constant <i64: 0> : tile<i64>
                        %16 = constant <i64: 3> : tile<i64>
                        %17 = addi %15, %16 : tile<i64>
                        %18 = reshape %17 : tile<i64> -> tile<1xi64>
                        %19 = broadcast %18 : tile<1xi64> -> tile<4xi64>
                        %20 = cmpi less_than %10, %19, signed : tile<4xi64> -> tile<4xi1>
                        %21 = andi %14, %20 : tile<4xi1>
                        %22 = exti %4 signed : tile<i32> -> tile<i64>
                        %23 = reshape %22 : tile<i64> -> tile<1xi64>
                        %24 = broadcast %23 : tile<1xi64> -> tile<4xi64>
                        %25 = cmpi less_than %10, %24, unsigned : tile<4xi64> -> tile<4xi1>
                        %26 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %27 = broadcast %26 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                        %28 = offset %27, %10 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                        %29 = andi %25, %21 : tile<4xi1>
                        %30 = store_ptr_tko weak %28, %5, %29 token=%3 : \
                            tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                        return
                      }
                    }
                "},
            ),
            (
                ArrayOperation::OneLike(OneLikeOperation::new()),
                vec![tile],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                          %4: tile<i32>, %5: tile<i32>) {
                        %6 = make_token : token
                        %7 = assume bounded<0, ?>, %4 : tile<i32>
                        %8 = constant <f32: 1.0> : tile<4xf32>
                        %9 = iota : tile<4xi64>
                        %10 = constant <i64: 0> : tile<i64>
                        %11 = reshape %10 : tile<i64> -> tile<1xi64>
                        %12 = broadcast %11 : tile<1xi64> -> tile<4xi64>
                        %13 = addi %12, %9 : tile<4xi64>
                        %14 = constant <i64: 3> : tile<i64>
                        %15 = reshape %14 : tile<i64> -> tile<1xi64>
                        %16 = broadcast %15 : tile<1xi64> -> tile<4xi64>
                        %17 = cmpi less_than %9, %16, signed : tile<4xi64> -> tile<4xi1>
                        %18 = constant <i64: 0> : tile<i64>
                        %19 = constant <i64: 3> : tile<i64>
                        %20 = addi %18, %19 : tile<i64>
                        %21 = reshape %20 : tile<i64> -> tile<1xi64>
                        %22 = broadcast %21 : tile<1xi64> -> tile<4xi64>
                        %23 = cmpi less_than %13, %22, signed : tile<4xi64> -> tile<4xi1>
                        %24 = andi %17, %23 : tile<4xi1>
                        %25 = exti %7 signed : tile<i32> -> tile<i64>
                        %26 = reshape %25 : tile<i64> -> tile<1xi64>
                        %27 = broadcast %26 : tile<1xi64> -> tile<4xi64>
                        %28 = cmpi less_than %13, %27, unsigned : tile<4xi64> -> tile<4xi1>
                        %29 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %30 = broadcast %29 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                        %31 = offset %30, %13 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                        %32 = andi %28, %24 : tile<4xi1>
                        %33 = store_ptr_tko weak %31, %8, %32 token=%6 : \
                            tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            assert_eq!(array_fragment(operation, &input_types).unwrap(), expected);
        }
    }

    #[test]
    fn test_lowering_array_promotes_inputs() {
        let scalar = ArrayType::scalar;
        let add = ArrayOperation::Add(AddOperation::new());
        for (types, expected) in [
            (
                [DataType::I64, DataType::U64],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i64>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f64>>, %7: tile<i32>, %8: tile<i32>) {
                        %9 = make_token : token
                        %10 = assume bounded<0, ?>, %1 : tile<i32>
                        %11 = make_tensor_view %0, shape = [%10], strides = [1] : \
                            tile<i32> -> tensor_view<?xi64, strides=[1]>
                        %12 = assume bounded<0, ?>, %4 : tile<i32>
                        %13 = make_tensor_view %3, shape = [%12], strides = [1] : \
                            tile<i32> -> tensor_view<?xi64, strides=[1]>
                        %14 = assume bounded<0, ?>, %7 : tile<i32>
                        %15 = make_tensor_view %6, shape = [%14], strides = [1] : \
                            tile<i32> -> tensor_view<?xf64, strides=[1]>
                        %16 = constant <i32: 0> : tile<i32>
                        %17 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %18, %19 = load_view_tko weak %17[%16] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                        %20 = join_tokens %9, %19 : token
                        %21 = reshape %18 : tile<1xi64> -> tile<i64>
                        %22 = constant <i32: 0> : tile<i32>
                        %23 = make_partition_view %13 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %24, %25 = load_view_tko weak %23[%22] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                        %26 = join_tokens %20, %25 : token
                        %27 = reshape %24 : tile<1xi64> -> tile<i64>
                        %28 = itof %21 signed : tile<i64> -> tile<f64>
                        %29 = itof %27 unsigned : tile<i64> -> tile<f64>
                        %30 = addf %28, %29 : tile<f64>
                        %31 = constant <i32: 0> : tile<i32>
                        %32 = reshape %30 : tile<f64> -> tile<1xf64>
                        %33 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xf64, strides=[1]>>
                        %34 = store_view_tko weak %32, %33[%31] token = %26 : \
                            tile<1xf64>, partition_view<tile=(1), tensor_view<?xf64, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
            (
                [DataType::I32, DataType::U32],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<i64>>, %7: tile<i32>, %8: tile<i32>) {
                        %9 = make_token : token
                        %10 = assume bounded<0, ?>, %1 : tile<i32>
                        %11 = make_tensor_view %0, shape = [%10], strides = [1] : \
                            tile<i32> -> tensor_view<?xi32, strides=[1]>
                        %12 = assume bounded<0, ?>, %4 : tile<i32>
                        %13 = make_tensor_view %3, shape = [%12], strides = [1] : \
                            tile<i32> -> tensor_view<?xi32, strides=[1]>
                        %14 = assume bounded<0, ?>, %7 : tile<i32>
                        %15 = make_tensor_view %6, shape = [%14], strides = [1] : \
                            tile<i32> -> tensor_view<?xi64, strides=[1]>
                        %16 = constant <i32: 0> : tile<i32>
                        %17 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                        %18, %19 = load_view_tko weak %17[%16] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> tile<1xi32>, token
                        %20 = join_tokens %9, %19 : token
                        %21 = reshape %18 : tile<1xi32> -> tile<i32>
                        %22 = constant <i32: 0> : tile<i32>
                        %23 = make_partition_view %13 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                        %24, %25 = load_view_tko weak %23[%22] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> tile<1xi32>, token
                        %26 = join_tokens %20, %25 : token
                        %27 = reshape %24 : tile<1xi32> -> tile<i32>
                        %28 = exti %21 signed : tile<i32> -> tile<i64>
                        %29 = exti %27 unsigned : tile<i32> -> tile<i64>
                        %30 = addi %28, %29 : tile<i64>
                        %31 = constant <i32: 0> : tile<i32>
                        %32 = reshape %30 : tile<i64> -> tile<1xi64>
                        %33 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %34 = store_view_tko weak %32, %33[%31] token = %26 : \
                            tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
            (
                [DataType::I64, DataType::F16],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f16>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f16>>, %7: tile<i32>, %8: tile<i32>) {
                        %9 = make_token : token
                        %10 = assume bounded<0, ?>, %1 : tile<i32>
                        %11 = make_tensor_view %0, shape = [%10], strides = [1] : \
                            tile<i32> -> tensor_view<?xi64, strides=[1]>
                        %12 = assume bounded<0, ?>, %4 : tile<i32>
                        %13 = make_tensor_view %3, shape = [%12], strides = [1] : \
                            tile<i32> -> tensor_view<?xf16, strides=[1]>
                        %14 = assume bounded<0, ?>, %7 : tile<i32>
                        %15 = make_tensor_view %6, shape = [%14], strides = [1] : \
                            tile<i32> -> tensor_view<?xf16, strides=[1]>
                        %16 = constant <i32: 0> : tile<i32>
                        %17 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %18, %19 = load_view_tko weak %17[%16] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                        %20 = join_tokens %9, %19 : token
                        %21 = reshape %18 : tile<1xi64> -> tile<i64>
                        %22 = constant <i32: 0> : tile<i32>
                        %23 = make_partition_view %13 : partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>
                        %24, %25 = load_view_tko weak %23[%22] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>, tile<i32> -> tile<1xf16>, token
                        %26 = join_tokens %20, %25 : token
                        %27 = reshape %24 : tile<1xf16> -> tile<f16>
                        %28 = itof %21 signed : tile<i64> -> tile<f16>
                        %29 = addf %28, %27 : tile<f16>
                        %30 = constant <i32: 0> : tile<i32>
                        %31 = reshape %29 : tile<f16> -> tile<1xf16>
                        %32 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>
                        %33 = store_view_tko weak %31, %32[%30] token = %26 : \
                            tile<1xf16>, partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            assert_eq!(array_fragment(add.clone(), &types.map(scalar)).unwrap(), expected);
        }

        let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
        assert_eq!(
            array_fragment(compare, &[scalar(DataType::I64), scalar(DataType::U64)]).unwrap(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i64>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<i1>>, %7: tile<i32>, %8: tile<i32>) {
                    %9 = make_token : token
                    %10 = assume bounded<0, ?>, %1 : tile<i32>
                    %11 = make_tensor_view %0, shape = [%10], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %12 = assume bounded<0, ?>, %4 : tile<i32>
                    %13 = make_tensor_view %3, shape = [%12], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %14 = assume bounded<0, ?>, %7 : tile<i32>
                    %15 = make_tensor_view %6, shape = [%14], strides = [1] : \
                        tile<i32> -> tensor_view<?xi1, strides=[1]>
                    %16 = constant <i32: 0> : tile<i32>
                    %17 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %18, %19 = load_view_tko weak %17[%16] token = %9 : \
                        partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                    %20 = join_tokens %9, %19 : token
                    %21 = reshape %18 : tile<1xi64> -> tile<i64>
                    %22 = constant <i32: 0> : tile<i32>
                    %23 = make_partition_view %13 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %24, %25 = load_view_tko weak %23[%22] token = %9 : \
                        partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                    %26 = join_tokens %20, %25 : token
                    %27 = reshape %24 : tile<1xi64> -> tile<i64>
                    %28 = itof %21 signed : tile<i64> -> tile<f64>
                    %29 = itof %27 unsigned : tile<i64> -> tile<f64>
                    %30 = cmpf less_than ordered %28, %29 : tile<f64> -> tile<i1>
                    %31 = constant <i32: 0> : tile<i32>
                    %32 = reshape %30 : tile<i1> -> tile<1xi1>
                    %33 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                    %34 = store_view_tko weak %32, %33[%31] token = %26 : \
                        tile<1xi1>, partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );

        let select = ArrayOperation::Select(SelectOperation::new());
        assert_eq!(
            array_fragment(select, &[scalar(DataType::Boolean), scalar(DataType::U32), scalar(DataType::I64)]).unwrap(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<i64>>, %7: tile<i32>, %8: tile<i32>, \
                      %9: tile<ptr<i64>>, %10: tile<i32>, %11: tile<i32>) {
                    %12 = make_token : token
                    %13 = assume bounded<0, ?>, %1 : tile<i32>
                    %14 = make_tensor_view %0, shape = [%13], strides = [1] : \
                        tile<i32> -> tensor_view<?xi1, strides=[1]>
                    %15 = assume bounded<0, ?>, %4 : tile<i32>
                    %16 = make_tensor_view %3, shape = [%15], strides = [1] : \
                        tile<i32> -> tensor_view<?xi32, strides=[1]>
                    %17 = assume bounded<0, ?>, %7 : tile<i32>
                    %18 = make_tensor_view %6, shape = [%17], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %19 = assume bounded<0, ?>, %10 : tile<i32>
                    %20 = make_tensor_view %9, shape = [%19], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %21 = constant <i32: 0> : tile<i32>
                    %22 = make_partition_view %14 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                    %23, %24 = load_view_tko weak %22[%21] token = %12 : \
                        partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> tile<1xi1>, token
                    %25 = join_tokens %12, %24 : token
                    %26 = reshape %23 : tile<1xi1> -> tile<i1>
                    %27 = constant <i32: 0> : tile<i32>
                    %28 = make_partition_view %16 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %29, %30 = load_view_tko weak %28[%27] token = %12 : \
                        partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> tile<1xi32>, token
                    %31 = join_tokens %25, %30 : token
                    %32 = reshape %29 : tile<1xi32> -> tile<i32>
                    %33 = constant <i32: 0> : tile<i32>
                    %34 = make_partition_view %18 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %35, %36 = load_view_tko weak %34[%33] token = %12 : \
                        partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                    %37 = join_tokens %31, %36 : token
                    %38 = reshape %35 : tile<1xi64> -> tile<i64>
                    %39 = exti %32 unsigned : tile<i32> -> tile<i64>
                    %40 = select %26, %39, %38 : tile<i1>, tile<i64>
                    %41 = constant <i32: 0> : tile<i32>
                    %42 = reshape %40 : tile<i64> -> tile<1xi64>
                    %43 = make_partition_view %20 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %44 = store_view_tko weak %42, %43[%41] token = %37 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_array_arithmetic() {
        let r#type = ArrayType::scalar(DataType::F32);
        for (operation, expected) in [
            (
                ArrayOperation::Sub(SubOperation::new()),
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>) {
                        %9 = make_token : token
                        %10 = assume bounded<0, ?>, %1 : tile<i32>
                        %11 = make_tensor_view %0, shape = [%10], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %12 = assume bounded<0, ?>, %4 : tile<i32>
                        %13 = make_tensor_view %3, shape = [%12], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %14 = assume bounded<0, ?>, %7 : tile<i32>
                        %15 = make_tensor_view %6, shape = [%14], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %16 = constant <i32: 0> : tile<i32>
                        %17 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %18, %19 = load_view_tko weak %17[%16] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                        %20 = join_tokens %9, %19 : token
                        %21 = reshape %18 : tile<1xf32> -> tile<f32>
                        %22 = constant <i32: 0> : tile<i32>
                        %23 = make_partition_view %13 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %24, %25 = load_view_tko weak %23[%22] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                        %26 = join_tokens %20, %25 : token
                        %27 = reshape %24 : tile<1xf32> -> tile<f32>
                        %28 = subf %21, %27 : tile<f32>
                        %29 = constant <i32: 0> : tile<i32>
                        %30 = reshape %28 : tile<f32> -> tile<1xf32>
                        %31 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %32 = store_view_tko weak %30, %31[%29] token = %26 : \
                            tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
            (
                ArrayOperation::Mul(MulOperation::new()),
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>) {
                        %9 = make_token : token
                        %10 = assume bounded<0, ?>, %1 : tile<i32>
                        %11 = make_tensor_view %0, shape = [%10], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %12 = assume bounded<0, ?>, %4 : tile<i32>
                        %13 = make_tensor_view %3, shape = [%12], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %14 = assume bounded<0, ?>, %7 : tile<i32>
                        %15 = make_tensor_view %6, shape = [%14], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %16 = constant <i32: 0> : tile<i32>
                        %17 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %18, %19 = load_view_tko weak %17[%16] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                        %20 = join_tokens %9, %19 : token
                        %21 = reshape %18 : tile<1xf32> -> tile<f32>
                        %22 = constant <i32: 0> : tile<i32>
                        %23 = make_partition_view %13 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %24, %25 = load_view_tko weak %23[%22] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                        %26 = join_tokens %20, %25 : token
                        %27 = reshape %24 : tile<1xf32> -> tile<f32>
                        %28 = mulf %21, %27 : tile<f32>
                        %29 = constant <i32: 0> : tile<i32>
                        %30 = reshape %28 : tile<f32> -> tile<1xf32>
                        %31 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %32 = store_view_tko weak %30, %31[%29] token = %26 : \
                            tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
            (
                ArrayOperation::Div(DivOperation::new()),
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>) {
                        %9 = make_token : token
                        %10 = assume bounded<0, ?>, %1 : tile<i32>
                        %11 = make_tensor_view %0, shape = [%10], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %12 = assume bounded<0, ?>, %4 : tile<i32>
                        %13 = make_tensor_view %3, shape = [%12], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %14 = assume bounded<0, ?>, %7 : tile<i32>
                        %15 = make_tensor_view %6, shape = [%14], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %16 = constant <i32: 0> : tile<i32>
                        %17 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %18, %19 = load_view_tko weak %17[%16] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                        %20 = join_tokens %9, %19 : token
                        %21 = reshape %18 : tile<1xf32> -> tile<f32>
                        %22 = constant <i32: 0> : tile<i32>
                        %23 = make_partition_view %13 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %24, %25 = load_view_tko weak %23[%22] token = %9 : \
                            partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                        %26 = join_tokens %20, %25 : token
                        %27 = reshape %24 : tile<1xf32> -> tile<f32>
                        %28 = divf %21, %27 : tile<f32>
                        %29 = constant <i32: 0> : tile<i32>
                        %30 = reshape %28 : tile<f32> -> tile<1xf32>
                        %31 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %32 = store_view_tko weak %30, %31[%29] token = %26 : \
                            tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            assert_eq!(array_fragment(operation, &[r#type.clone(), r#type.clone()]).unwrap(), expected);
        }
        assert_eq!(
            array_fragment(ArrayOperation::Neg(NegOperation::new()), &[r#type]).unwrap(),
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
                    %17 = negf %16 : tile<f32>
                    %18 = constant <i32: 0> : tile<i32>
                    %19 = reshape %17 : tile<f32> -> tile<1xf32>
                    %20 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %21 = store_view_tko weak %19, %20[%18] token = %15 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
        let integer = ArrayType::scalar(DataType::I32);
        let operation = ArrayOperation::SaturatingSub(SaturatingSubOperation::new());
        assert!(matches!(
            array_fragment(operation, &[integer.clone(), integer]),
            Err(Error::Unsupported { operation: "saturating_sub", reason })
                if reason == "integer saturation has no qualified cuTile implementation",
        ));
    }

    #[test]
    fn test_lowering_array_extrema() {
        let left = f32::from_bits(0xffc0_1234);
        let right = f32::from_bits(0x7fc0_5678);
        let xs = Array::vector(vec![1.0, left, left, -0.0, 0.0]).unwrap();
        let ys = Array::vector(vec![right, 1.0, right, 0.0, -0.0]).unwrap();
        for (maximum, operation, expected_text) in [
            (
                false,
                ArrayOperation::Min(MinOperation::new()),
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>) {
                        %9 = make_token : token
                        %10 = assume bounded<0, ?>, %1 : tile<i32>
                        %11 = assume bounded<0, ?>, %4 : tile<i32>
                        %12 = assume bounded<0, ?>, %7 : tile<i32>
                        %13 = iota : tile<8xi64>
                        %14 = constant <i64: 0> : tile<i64>
                        %15 = reshape %14 : tile<i64> -> tile<1xi64>
                        %16 = broadcast %15 : tile<1xi64> -> tile<8xi64>
                        %17 = addi %16, %13 : tile<8xi64>
                        %18 = constant <i64: 5> : tile<i64>
                        %19 = reshape %18 : tile<i64> -> tile<1xi64>
                        %20 = broadcast %19 : tile<1xi64> -> tile<8xi64>
                        %21 = cmpi less_than %13, %20, signed : tile<8xi64> -> tile<8xi1>
                        %22 = constant <i64: 0> : tile<i64>
                        %23 = constant <i64: 5> : tile<i64>
                        %24 = addi %22, %23 : tile<i64>
                        %25 = reshape %24 : tile<i64> -> tile<1xi64>
                        %26 = broadcast %25 : tile<1xi64> -> tile<8xi64>
                        %27 = cmpi less_than %17, %26, signed : tile<8xi64> -> tile<8xi1>
                        %28 = andi %21, %27 : tile<8xi1>
                        %29 = exti %10 signed : tile<i32> -> tile<i64>
                        %30 = reshape %29 : tile<i64> -> tile<1xi64>
                        %31 = broadcast %30 : tile<1xi64> -> tile<8xi64>
                        %32 = cmpi less_than %17, %31, unsigned : tile<8xi64> -> tile<8xi1>
                        %33 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %34 = broadcast %33 : tile<1xptr<f32>> -> tile<8xptr<f32>>
                        %35 = offset %34, %17 : tile<8xptr<f32>>, tile<8xi64> -> tile<8xptr<f32>>
                        %36 = andi %32, %28 : tile<8xi1>
                        %37 = constant <f32: 0.0> : tile<f32>
                        %38 = reshape %37 : tile<f32> -> tile<1xf32>
                        %39 = broadcast %38 : tile<1xf32> -> tile<8xf32>
                        %40, %41 = load_ptr_tko weak %35, %36, %39 token=%9 : \
                            tile<8xptr<f32>>, tile<8xi1>, tile<8xf32> -> tile<8xf32>, token
                        %42 = join_tokens %9, %41 : token
                        %43 = iota : tile<8xi64>
                        %44 = constant <i64: 0> : tile<i64>
                        %45 = reshape %44 : tile<i64> -> tile<1xi64>
                        %46 = broadcast %45 : tile<1xi64> -> tile<8xi64>
                        %47 = addi %46, %43 : tile<8xi64>
                        %48 = constant <i64: 5> : tile<i64>
                        %49 = reshape %48 : tile<i64> -> tile<1xi64>
                        %50 = broadcast %49 : tile<1xi64> -> tile<8xi64>
                        %51 = cmpi less_than %43, %50, signed : tile<8xi64> -> tile<8xi1>
                        %52 = constant <i64: 0> : tile<i64>
                        %53 = constant <i64: 5> : tile<i64>
                        %54 = addi %52, %53 : tile<i64>
                        %55 = reshape %54 : tile<i64> -> tile<1xi64>
                        %56 = broadcast %55 : tile<1xi64> -> tile<8xi64>
                        %57 = cmpi less_than %47, %56, signed : tile<8xi64> -> tile<8xi1>
                        %58 = andi %51, %57 : tile<8xi1>
                        %59 = exti %11 signed : tile<i32> -> tile<i64>
                        %60 = reshape %59 : tile<i64> -> tile<1xi64>
                        %61 = broadcast %60 : tile<1xi64> -> tile<8xi64>
                        %62 = cmpi less_than %47, %61, unsigned : tile<8xi64> -> tile<8xi1>
                        %63 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %64 = broadcast %63 : tile<1xptr<f32>> -> tile<8xptr<f32>>
                        %65 = offset %64, %47 : tile<8xptr<f32>>, tile<8xi64> -> tile<8xptr<f32>>
                        %66 = andi %62, %58 : tile<8xi1>
                        %67 = constant <f32: 0.0> : tile<f32>
                        %68 = reshape %67 : tile<f32> -> tile<1xf32>
                        %69 = broadcast %68 : tile<1xf32> -> tile<8xf32>
                        %70, %71 = load_ptr_tko weak %65, %66, %69 token=%9 : \
                            tile<8xptr<f32>>, tile<8xi1>, tile<8xf32> -> tile<8xf32>, token
                        %72 = join_tokens %42, %71 : token
                        %73 = cmpf not_equal unordered %40, %40 : tile<8xf32> -> tile<8xi1>
                        %74 = cmpf not_equal unordered %70, %70 : tile<8xf32> -> tile<8xi1>
                        %75 = minf %40, %70 : tile<8xf32>
                        %76 = select %74, %70, %75 : tile<8xi1>, tile<8xf32>
                        %77 = select %73, %40, %76 : tile<8xi1>, tile<8xf32>
                        %78 = iota : tile<8xi64>
                        %79 = constant <i64: 0> : tile<i64>
                        %80 = reshape %79 : tile<i64> -> tile<1xi64>
                        %81 = broadcast %80 : tile<1xi64> -> tile<8xi64>
                        %82 = addi %81, %78 : tile<8xi64>
                        %83 = constant <i64: 5> : tile<i64>
                        %84 = reshape %83 : tile<i64> -> tile<1xi64>
                        %85 = broadcast %84 : tile<1xi64> -> tile<8xi64>
                        %86 = cmpi less_than %78, %85, signed : tile<8xi64> -> tile<8xi1>
                        %87 = constant <i64: 0> : tile<i64>
                        %88 = constant <i64: 5> : tile<i64>
                        %89 = addi %87, %88 : tile<i64>
                        %90 = reshape %89 : tile<i64> -> tile<1xi64>
                        %91 = broadcast %90 : tile<1xi64> -> tile<8xi64>
                        %92 = cmpi less_than %82, %91, signed : tile<8xi64> -> tile<8xi1>
                        %93 = andi %86, %92 : tile<8xi1>
                        %94 = exti %12 signed : tile<i32> -> tile<i64>
                        %95 = reshape %94 : tile<i64> -> tile<1xi64>
                        %96 = broadcast %95 : tile<1xi64> -> tile<8xi64>
                        %97 = cmpi less_than %82, %96, unsigned : tile<8xi64> -> tile<8xi1>
                        %98 = reshape %6 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %99 = broadcast %98 : tile<1xptr<f32>> -> tile<8xptr<f32>>
                        %100 = offset %99, %82 : tile<8xptr<f32>>, tile<8xi64> -> tile<8xptr<f32>>
                        %101 = andi %97, %93 : tile<8xi1>
                        %102 = store_ptr_tko weak %100, %77, %101 token=%72 : \
                            tile<8xptr<f32>>, tile<8xf32>, tile<8xi1> -> token
                        return
                      }
                    }
                "},
            ),
            (
                true,
                ArrayOperation::Max(MaxOperation::new()),
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>) {
                        %9 = make_token : token
                        %10 = assume bounded<0, ?>, %1 : tile<i32>
                        %11 = assume bounded<0, ?>, %4 : tile<i32>
                        %12 = assume bounded<0, ?>, %7 : tile<i32>
                        %13 = iota : tile<8xi64>
                        %14 = constant <i64: 0> : tile<i64>
                        %15 = reshape %14 : tile<i64> -> tile<1xi64>
                        %16 = broadcast %15 : tile<1xi64> -> tile<8xi64>
                        %17 = addi %16, %13 : tile<8xi64>
                        %18 = constant <i64: 5> : tile<i64>
                        %19 = reshape %18 : tile<i64> -> tile<1xi64>
                        %20 = broadcast %19 : tile<1xi64> -> tile<8xi64>
                        %21 = cmpi less_than %13, %20, signed : tile<8xi64> -> tile<8xi1>
                        %22 = constant <i64: 0> : tile<i64>
                        %23 = constant <i64: 5> : tile<i64>
                        %24 = addi %22, %23 : tile<i64>
                        %25 = reshape %24 : tile<i64> -> tile<1xi64>
                        %26 = broadcast %25 : tile<1xi64> -> tile<8xi64>
                        %27 = cmpi less_than %17, %26, signed : tile<8xi64> -> tile<8xi1>
                        %28 = andi %21, %27 : tile<8xi1>
                        %29 = exti %10 signed : tile<i32> -> tile<i64>
                        %30 = reshape %29 : tile<i64> -> tile<1xi64>
                        %31 = broadcast %30 : tile<1xi64> -> tile<8xi64>
                        %32 = cmpi less_than %17, %31, unsigned : tile<8xi64> -> tile<8xi1>
                        %33 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %34 = broadcast %33 : tile<1xptr<f32>> -> tile<8xptr<f32>>
                        %35 = offset %34, %17 : tile<8xptr<f32>>, tile<8xi64> -> tile<8xptr<f32>>
                        %36 = andi %32, %28 : tile<8xi1>
                        %37 = constant <f32: 0.0> : tile<f32>
                        %38 = reshape %37 : tile<f32> -> tile<1xf32>
                        %39 = broadcast %38 : tile<1xf32> -> tile<8xf32>
                        %40, %41 = load_ptr_tko weak %35, %36, %39 token=%9 : \
                            tile<8xptr<f32>>, tile<8xi1>, tile<8xf32> -> tile<8xf32>, token
                        %42 = join_tokens %9, %41 : token
                        %43 = iota : tile<8xi64>
                        %44 = constant <i64: 0> : tile<i64>
                        %45 = reshape %44 : tile<i64> -> tile<1xi64>
                        %46 = broadcast %45 : tile<1xi64> -> tile<8xi64>
                        %47 = addi %46, %43 : tile<8xi64>
                        %48 = constant <i64: 5> : tile<i64>
                        %49 = reshape %48 : tile<i64> -> tile<1xi64>
                        %50 = broadcast %49 : tile<1xi64> -> tile<8xi64>
                        %51 = cmpi less_than %43, %50, signed : tile<8xi64> -> tile<8xi1>
                        %52 = constant <i64: 0> : tile<i64>
                        %53 = constant <i64: 5> : tile<i64>
                        %54 = addi %52, %53 : tile<i64>
                        %55 = reshape %54 : tile<i64> -> tile<1xi64>
                        %56 = broadcast %55 : tile<1xi64> -> tile<8xi64>
                        %57 = cmpi less_than %47, %56, signed : tile<8xi64> -> tile<8xi1>
                        %58 = andi %51, %57 : tile<8xi1>
                        %59 = exti %11 signed : tile<i32> -> tile<i64>
                        %60 = reshape %59 : tile<i64> -> tile<1xi64>
                        %61 = broadcast %60 : tile<1xi64> -> tile<8xi64>
                        %62 = cmpi less_than %47, %61, unsigned : tile<8xi64> -> tile<8xi1>
                        %63 = reshape %3 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %64 = broadcast %63 : tile<1xptr<f32>> -> tile<8xptr<f32>>
                        %65 = offset %64, %47 : tile<8xptr<f32>>, tile<8xi64> -> tile<8xptr<f32>>
                        %66 = andi %62, %58 : tile<8xi1>
                        %67 = constant <f32: 0.0> : tile<f32>
                        %68 = reshape %67 : tile<f32> -> tile<1xf32>
                        %69 = broadcast %68 : tile<1xf32> -> tile<8xf32>
                        %70, %71 = load_ptr_tko weak %65, %66, %69 token=%9 : \
                            tile<8xptr<f32>>, tile<8xi1>, tile<8xf32> -> tile<8xf32>, token
                        %72 = join_tokens %42, %71 : token
                        %73 = cmpf not_equal unordered %40, %40 : tile<8xf32> -> tile<8xi1>
                        %74 = cmpf not_equal unordered %70, %70 : tile<8xf32> -> tile<8xi1>
                        %75 = maxf %40, %70 : tile<8xf32>
                        %76 = select %74, %70, %75 : tile<8xi1>, tile<8xf32>
                        %77 = select %73, %40, %76 : tile<8xi1>, tile<8xf32>
                        %78 = iota : tile<8xi64>
                        %79 = constant <i64: 0> : tile<i64>
                        %80 = reshape %79 : tile<i64> -> tile<1xi64>
                        %81 = broadcast %80 : tile<1xi64> -> tile<8xi64>
                        %82 = addi %81, %78 : tile<8xi64>
                        %83 = constant <i64: 5> : tile<i64>
                        %84 = reshape %83 : tile<i64> -> tile<1xi64>
                        %85 = broadcast %84 : tile<1xi64> -> tile<8xi64>
                        %86 = cmpi less_than %78, %85, signed : tile<8xi64> -> tile<8xi1>
                        %87 = constant <i64: 0> : tile<i64>
                        %88 = constant <i64: 5> : tile<i64>
                        %89 = addi %87, %88 : tile<i64>
                        %90 = reshape %89 : tile<i64> -> tile<1xi64>
                        %91 = broadcast %90 : tile<1xi64> -> tile<8xi64>
                        %92 = cmpi less_than %82, %91, signed : tile<8xi64> -> tile<8xi1>
                        %93 = andi %86, %92 : tile<8xi1>
                        %94 = exti %12 signed : tile<i32> -> tile<i64>
                        %95 = reshape %94 : tile<i64> -> tile<1xi64>
                        %96 = broadcast %95 : tile<1xi64> -> tile<8xi64>
                        %97 = cmpi less_than %82, %96, unsigned : tile<8xi64> -> tile<8xi1>
                        %98 = reshape %6 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %99 = broadcast %98 : tile<1xptr<f32>> -> tile<8xptr<f32>>
                        %100 = offset %99, %82 : tile<8xptr<f32>>, tile<8xi64> -> tile<8xptr<f32>>
                        %101 = andi %97, %93 : tile<8xi1>
                        %102 = store_ptr_tko weak %100, %77, %101 token=%72 : \
                            tile<8xptr<f32>>, tile<8xf32>, tile<8xi1> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            let elements = if maximum { xs.max(&ys).unwrap() } else { xs.min(&ys).unwrap() };
            let zero = if maximum { 0.0f32 } else { -0.0f32 };
            assert_eq!(
                elements.elements::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                [right, left, left, zero, zero].map(f32::to_bits),
            );
            let types = [xs.r#type().into_owned(), ys.r#type().into_owned()];
            assert_eq!(array_fragment(operation, &types).unwrap(), expected_text);
        }

        let left = Array::vector(vec![false, false, true, true]).unwrap();
        let right = Array::vector(vec![false, true, false, true]).unwrap();
        for (operation, expected_text, expected) in [
            (
                ArrayOperation::Min(MinOperation::new()),
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<i1>>, %7: tile<i32>, %8: tile<i32>) {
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
                        %19 = iota : tile<4xi64>
                        %20 = constant <i64: 0> : tile<i64>
                        %21 = reshape %20 : tile<i64> -> tile<1xi64>
                        %22 = broadcast %21 : tile<1xi64> -> tile<4xi64>
                        %23 = addi %22, %19 : tile<4xi64>
                        %24 = constant <i64: 4> : tile<i64>
                        %25 = reshape %24 : tile<i64> -> tile<1xi64>
                        %26 = broadcast %25 : tile<1xi64> -> tile<4xi64>
                        %27 = cmpi less_than %19, %26, signed : tile<4xi64> -> tile<4xi1>
                        %28 = constant <i64: 0> : tile<i64>
                        %29 = constant <i64: 4> : tile<i64>
                        %30 = addi %28, %29 : tile<i64>
                        %31 = reshape %30 : tile<i64> -> tile<1xi64>
                        %32 = broadcast %31 : tile<1xi64> -> tile<4xi64>
                        %33 = cmpi less_than %23, %32, signed : tile<4xi64> -> tile<4xi1>
                        %34 = andi %27, %33 : tile<4xi1>
                        %35 = exti %14 signed : tile<i32> -> tile<i64>
                        %36 = reshape %35 : tile<i64> -> tile<1xi64>
                        %37 = broadcast %36 : tile<1xi64> -> tile<4xi64>
                        %38 = cmpi less_than %23, %37, unsigned : tile<4xi64> -> tile<4xi1>
                        %39 = reshape %0 : tile<ptr<i1>> -> tile<1xptr<i1>>
                        %40 = broadcast %39 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                        %41 = offset %40, %23 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                        %42 = andi %38, %34 : tile<4xi1>
                        %43 = constant <i1: 0> : tile<i1>
                        %44 = reshape %43 : tile<i1> -> tile<1xi1>
                        %45 = broadcast %44 : tile<1xi1> -> tile<4xi1>
                        %46, %47 = load_ptr_tko weak %41, %42, %45 token=%9 : \
                            tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> tile<4xi1>, token
                        %48 = join_tokens %9, %47 : token
                        %49 = iota : tile<4xi64>
                        %50 = constant <i64: 0> : tile<i64>
                        %51 = reshape %50 : tile<i64> -> tile<1xi64>
                        %52 = broadcast %51 : tile<1xi64> -> tile<4xi64>
                        %53 = addi %52, %49 : tile<4xi64>
                        %54 = constant <i64: 4> : tile<i64>
                        %55 = reshape %54 : tile<i64> -> tile<1xi64>
                        %56 = broadcast %55 : tile<1xi64> -> tile<4xi64>
                        %57 = cmpi less_than %49, %56, signed : tile<4xi64> -> tile<4xi1>
                        %58 = constant <i64: 0> : tile<i64>
                        %59 = constant <i64: 4> : tile<i64>
                        %60 = addi %58, %59 : tile<i64>
                        %61 = reshape %60 : tile<i64> -> tile<1xi64>
                        %62 = broadcast %61 : tile<1xi64> -> tile<4xi64>
                        %63 = cmpi less_than %53, %62, signed : tile<4xi64> -> tile<4xi1>
                        %64 = andi %57, %63 : tile<4xi1>
                        %65 = exti %16 signed : tile<i32> -> tile<i64>
                        %66 = reshape %65 : tile<i64> -> tile<1xi64>
                        %67 = broadcast %66 : tile<1xi64> -> tile<4xi64>
                        %68 = cmpi less_than %53, %67, unsigned : tile<4xi64> -> tile<4xi1>
                        %69 = reshape %3 : tile<ptr<i1>> -> tile<1xptr<i1>>
                        %70 = broadcast %69 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                        %71 = offset %70, %53 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                        %72 = andi %68, %64 : tile<4xi1>
                        %73 = constant <i1: 0> : tile<i1>
                        %74 = reshape %73 : tile<i1> -> tile<1xi1>
                        %75 = broadcast %74 : tile<1xi1> -> tile<4xi1>
                        %76, %77 = load_ptr_tko weak %71, %72, %75 token=%9 : \
                            tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> tile<4xi1>, token
                        %78 = join_tokens %48, %77 : token
                        %79 = andi %46, %76 : tile<4xi1>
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
                        %96 = exti %18 signed : tile<i32> -> tile<i64>
                        %97 = reshape %96 : tile<i64> -> tile<1xi64>
                        %98 = broadcast %97 : tile<1xi64> -> tile<4xi64>
                        %99 = cmpi less_than %84, %98, unsigned : tile<4xi64> -> tile<4xi1>
                        %100 = reshape %6 : tile<ptr<i1>> -> tile<1xptr<i1>>
                        %101 = broadcast %100 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                        %102 = offset %101, %84 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                        %103 = andi %99, %95 : tile<4xi1>
                        %104 = store_ptr_tko weak %102, %79, %103 token=%78 : \
                            tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> token
                        return
                      }
                    }
                "},
                [false, false, false, true],
            ),
            (
                ArrayOperation::Max(MaxOperation::new()),
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<i1>>, %7: tile<i32>, %8: tile<i32>) {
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
                        %19 = iota : tile<4xi64>
                        %20 = constant <i64: 0> : tile<i64>
                        %21 = reshape %20 : tile<i64> -> tile<1xi64>
                        %22 = broadcast %21 : tile<1xi64> -> tile<4xi64>
                        %23 = addi %22, %19 : tile<4xi64>
                        %24 = constant <i64: 4> : tile<i64>
                        %25 = reshape %24 : tile<i64> -> tile<1xi64>
                        %26 = broadcast %25 : tile<1xi64> -> tile<4xi64>
                        %27 = cmpi less_than %19, %26, signed : tile<4xi64> -> tile<4xi1>
                        %28 = constant <i64: 0> : tile<i64>
                        %29 = constant <i64: 4> : tile<i64>
                        %30 = addi %28, %29 : tile<i64>
                        %31 = reshape %30 : tile<i64> -> tile<1xi64>
                        %32 = broadcast %31 : tile<1xi64> -> tile<4xi64>
                        %33 = cmpi less_than %23, %32, signed : tile<4xi64> -> tile<4xi1>
                        %34 = andi %27, %33 : tile<4xi1>
                        %35 = exti %14 signed : tile<i32> -> tile<i64>
                        %36 = reshape %35 : tile<i64> -> tile<1xi64>
                        %37 = broadcast %36 : tile<1xi64> -> tile<4xi64>
                        %38 = cmpi less_than %23, %37, unsigned : tile<4xi64> -> tile<4xi1>
                        %39 = reshape %0 : tile<ptr<i1>> -> tile<1xptr<i1>>
                        %40 = broadcast %39 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                        %41 = offset %40, %23 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                        %42 = andi %38, %34 : tile<4xi1>
                        %43 = constant <i1: 0> : tile<i1>
                        %44 = reshape %43 : tile<i1> -> tile<1xi1>
                        %45 = broadcast %44 : tile<1xi1> -> tile<4xi1>
                        %46, %47 = load_ptr_tko weak %41, %42, %45 token=%9 : \
                            tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> tile<4xi1>, token
                        %48 = join_tokens %9, %47 : token
                        %49 = iota : tile<4xi64>
                        %50 = constant <i64: 0> : tile<i64>
                        %51 = reshape %50 : tile<i64> -> tile<1xi64>
                        %52 = broadcast %51 : tile<1xi64> -> tile<4xi64>
                        %53 = addi %52, %49 : tile<4xi64>
                        %54 = constant <i64: 4> : tile<i64>
                        %55 = reshape %54 : tile<i64> -> tile<1xi64>
                        %56 = broadcast %55 : tile<1xi64> -> tile<4xi64>
                        %57 = cmpi less_than %49, %56, signed : tile<4xi64> -> tile<4xi1>
                        %58 = constant <i64: 0> : tile<i64>
                        %59 = constant <i64: 4> : tile<i64>
                        %60 = addi %58, %59 : tile<i64>
                        %61 = reshape %60 : tile<i64> -> tile<1xi64>
                        %62 = broadcast %61 : tile<1xi64> -> tile<4xi64>
                        %63 = cmpi less_than %53, %62, signed : tile<4xi64> -> tile<4xi1>
                        %64 = andi %57, %63 : tile<4xi1>
                        %65 = exti %16 signed : tile<i32> -> tile<i64>
                        %66 = reshape %65 : tile<i64> -> tile<1xi64>
                        %67 = broadcast %66 : tile<1xi64> -> tile<4xi64>
                        %68 = cmpi less_than %53, %67, unsigned : tile<4xi64> -> tile<4xi1>
                        %69 = reshape %3 : tile<ptr<i1>> -> tile<1xptr<i1>>
                        %70 = broadcast %69 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                        %71 = offset %70, %53 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                        %72 = andi %68, %64 : tile<4xi1>
                        %73 = constant <i1: 0> : tile<i1>
                        %74 = reshape %73 : tile<i1> -> tile<1xi1>
                        %75 = broadcast %74 : tile<1xi1> -> tile<4xi1>
                        %76, %77 = load_ptr_tko weak %71, %72, %75 token=%9 : \
                            tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> tile<4xi1>, token
                        %78 = join_tokens %48, %77 : token
                        %79 = ori %46, %76 : tile<4xi1>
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
                        %96 = exti %18 signed : tile<i32> -> tile<i64>
                        %97 = reshape %96 : tile<i64> -> tile<1xi64>
                        %98 = broadcast %97 : tile<1xi64> -> tile<4xi64>
                        %99 = cmpi less_than %84, %98, unsigned : tile<4xi64> -> tile<4xi1>
                        %100 = reshape %6 : tile<ptr<i1>> -> tile<1xptr<i1>>
                        %101 = broadcast %100 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                        %102 = offset %101, %84 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                        %103 = andi %99, %95 : tile<4xi1>
                        %104 = store_ptr_tko weak %102, %79, %103 token=%78 : \
                            tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> token
                        return
                      }
                    }
                "},
                [false, true, true, true],
            ),
        ] {
            let result = if matches!(operation, ArrayOperation::Max(_)) {
                left.max(&right).unwrap()
            } else {
                left.min(&right).unwrap()
            };
            assert_eq!(result.elements::<bool>().unwrap(), expected);
            let types = [left.r#type().into_owned(), right.r#type().into_owned()];
            assert_eq!(array_fragment(operation, &types).unwrap(), expected_text);
        }
    }

    #[test]
    fn test_lowering_array_conversion_boundaries() {
        let boolean = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false));
        let values = Array::vector(vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.25, -0.0, 0.0]).unwrap();
        let expected = values.convert_element_type(DataType::Boolean).unwrap();
        assert_eq!(expected.elements::<bool>().unwrap(), [true, true, true, true, false, false]);
        assert_eq!(
            array_fragment(boolean, &[values.r#type().into_owned()]).unwrap(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %1 : tile<i32>
                    %8 = assume div_by<2>, %4 : tile<i32>
                    %9 = assume bounded<0, ?>, %7 : tile<i32>
                    %10 = assume div_by<2>, %9 : tile<i32>
                    %11 = assume bounded<0, ?>, %8 : tile<i32>
                    %12 = assume div_by<2>, %11 : tile<i32>
                    %13 = iota : tile<8xi64>
                    %14 = constant <i64: 0> : tile<i64>
                    %15 = reshape %14 : tile<i64> -> tile<1xi64>
                    %16 = broadcast %15 : tile<1xi64> -> tile<8xi64>
                    %17 = addi %16, %13 : tile<8xi64>
                    %18 = constant <i64: 6> : tile<i64>
                    %19 = reshape %18 : tile<i64> -> tile<1xi64>
                    %20 = broadcast %19 : tile<1xi64> -> tile<8xi64>
                    %21 = cmpi less_than %13, %20, signed : tile<8xi64> -> tile<8xi1>
                    %22 = constant <i64: 0> : tile<i64>
                    %23 = constant <i64: 6> : tile<i64>
                    %24 = addi %22, %23 : tile<i64>
                    %25 = reshape %24 : tile<i64> -> tile<1xi64>
                    %26 = broadcast %25 : tile<1xi64> -> tile<8xi64>
                    %27 = cmpi less_than %17, %26, signed : tile<8xi64> -> tile<8xi1>
                    %28 = andi %21, %27 : tile<8xi1>
                    %29 = exti %10 signed : tile<i32> -> tile<i64>
                    %30 = reshape %29 : tile<i64> -> tile<1xi64>
                    %31 = broadcast %30 : tile<1xi64> -> tile<8xi64>
                    %32 = cmpi less_than %17, %31, unsigned : tile<8xi64> -> tile<8xi1>
                    %33 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %34 = broadcast %33 : tile<1xptr<f32>> -> tile<8xptr<f32>>
                    %35 = offset %34, %17 : tile<8xptr<f32>>, tile<8xi64> -> tile<8xptr<f32>>
                    %36 = andi %32, %28 : tile<8xi1>
                    %37 = constant <f32: 0.0> : tile<f32>
                    %38 = reshape %37 : tile<f32> -> tile<1xf32>
                    %39 = broadcast %38 : tile<1xf32> -> tile<8xf32>
                    %40, %41 = load_ptr_tko weak %35, %36, %39 token=%6 : \
                        tile<8xptr<f32>>, tile<8xi1>, tile<8xf32> -> tile<8xf32>, token
                    %42 = join_tokens %6, %41 : token
                    %43 = constant <f32: 0.0> : tile<f32>
                    %44 = reshape %43 : tile<f32> -> tile<1xf32>
                    %45 = broadcast %44 : tile<1xf32> -> tile<8xf32>
                    %46 = cmpf not_equal unordered %40, %45 : tile<8xf32> -> tile<8xi1>
                    %47 = iota : tile<8xi64>
                    %48 = constant <i64: 0> : tile<i64>
                    %49 = reshape %48 : tile<i64> -> tile<1xi64>
                    %50 = broadcast %49 : tile<1xi64> -> tile<8xi64>
                    %51 = addi %50, %47 : tile<8xi64>
                    %52 = constant <i64: 6> : tile<i64>
                    %53 = reshape %52 : tile<i64> -> tile<1xi64>
                    %54 = broadcast %53 : tile<1xi64> -> tile<8xi64>
                    %55 = cmpi less_than %47, %54, signed : tile<8xi64> -> tile<8xi1>
                    %56 = constant <i64: 0> : tile<i64>
                    %57 = constant <i64: 6> : tile<i64>
                    %58 = addi %56, %57 : tile<i64>
                    %59 = reshape %58 : tile<i64> -> tile<1xi64>
                    %60 = broadcast %59 : tile<1xi64> -> tile<8xi64>
                    %61 = cmpi less_than %51, %60, signed : tile<8xi64> -> tile<8xi1>
                    %62 = andi %55, %61 : tile<8xi1>
                    %63 = exti %12 signed : tile<i32> -> tile<i64>
                    %64 = reshape %63 : tile<i64> -> tile<1xi64>
                    %65 = broadcast %64 : tile<1xi64> -> tile<8xi64>
                    %66 = cmpi less_than %51, %65, unsigned : tile<8xi64> -> tile<8xi1>
                    %67 = reshape %3 : tile<ptr<i1>> -> tile<1xptr<i1>>
                    %68 = broadcast %67 : tile<1xptr<i1>> -> tile<8xptr<i1>>
                    %69 = offset %68, %51 : tile<8xptr<i1>>, tile<8xi64> -> tile<8xptr<i1>>
                    %70 = andi %66, %62 : tile<8xi1>
                    %71 = store_ptr_tko weak %69, %46, %70 token=%42 : tile<8xptr<i1>>, tile<8xi1>, tile<8xi1> -> token
                    return
                  }
                }
            "},
        );

        // A conversion to the same element type, including a bitcast, is the identity.
        for bitcast in [true, false] {
            let operation =
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, bitcast));
            assert_eq!(
                array_fragment(operation, &[ArrayType::scalar(DataType::Boolean)]).unwrap(),
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, \
                          %4: tile<i32>, %5: tile<i32>) {
                        %6 = make_token : token
                        %7 = assume bounded<0, ?>, %1 : tile<i32>
                        %8 = make_tensor_view %0, shape = [%7], strides = [1] : \
                            tile<i32> -> tensor_view<?xi1, strides=[1]>
                        %9 = assume bounded<0, ?>, %4 : tile<i32>
                        %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                            tile<i32> -> tensor_view<?xi1, strides=[1]>
                        %11 = constant <i32: 0> : tile<i32>
                        %12 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                        %13, %14 = load_view_tko weak %12[%11] token = %6 : \
                            partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> tile<1xi1>, token
                        %15 = join_tokens %6, %14 : token
                        %16 = reshape %13 : tile<1xi1> -> tile<i1>
                        %17 = constant <i32: 0> : tile<i32>
                        %18 = reshape %16 : tile<i1> -> tile<1xi1>
                        %19 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                        %20 = store_view_tko weak %18, %19[%17] token = %15 : \
                            tile<1xi1>, partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            );
        }
        for source in [DataType::F16, DataType::BF16, DataType::F32, DataType::F64] {
            for destination in [DataType::U32, DataType::I32, DataType::U64, DataType::I64] {
                let operation =
                    ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(destination, false));
                assert!(matches!(
                    array_fragment(operation, &[ArrayType::scalar(source)]),
                    Err(Error::Unsupported { operation: "convert_element_type", reason })
                        if reason == "floating-point to integer saturation is unqualified",
                ));
            }
        }
    }

    #[test]
    fn test_lowering_array_empty_reduction_axes() {
        // The signaling NaN must reach the output without an intermediate floating-point conversion.
        let narrow = ArrayType::scalar(DataType::F16);
        let input = Array::from_logical_bytes(narrow.clone(), &0x7c01u16.to_le_bytes()).unwrap();
        let reduced = input.reduce(&[], ReductionKind::Sum).unwrap();
        assert_eq!(reduced.logical_bytes(), input.logical_bytes());
        for (r#type, kind, expected) in [
            (
                narrow,
                ReductionKind::Sum,
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f16>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f16>>, \
                          %4: tile<i32>, %5: tile<i32>) {
                        %6 = make_token : token
                        %7 = assume bounded<0, ?>, %1 : tile<i32>
                        %8 = make_tensor_view %0, shape = [%7], strides = [1] : \
                            tile<i32> -> tensor_view<?xf16, strides=[1]>
                        %9 = assume bounded<0, ?>, %4 : tile<i32>
                        %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                            tile<i32> -> tensor_view<?xf16, strides=[1]>
                        %11 = constant <i32: 0> : tile<i32>
                        %12 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>
                        %13, %14 = load_view_tko weak %12[%11] token = %6 : \
                            partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>, tile<i32> -> tile<1xf16>, token
                        %15 = join_tokens %6, %14 : token
                        %16 = reshape %13 : tile<1xf16> -> tile<f16>
                        %17 = constant <i32: 0> : tile<i32>
                        %18 = reshape %16 : tile<f16> -> tile<1xf16>
                        %19 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>
                        %20 = store_view_tko weak %18, %19[%17] token = %15 : \
                            tile<1xf16>, partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
            (
                ArrayType::scalar(DataType::F32),
                ReductionKind::Max,
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                          %4: tile<i32>, %5: tile<i32>) {
                        %6 = make_token : token
                        %7 = assume bounded<0, ?>, %1 : tile<i32>
                        %8 = make_tensor_view %0, shape = [%7], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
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
            ),
            (
                ArrayType::scalar(DataType::I32),
                ReductionKind::Min,
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, \
                          %4: tile<i32>, %5: tile<i32>) {
                        %6 = make_token : token
                        %7 = assume bounded<0, ?>, %1 : tile<i32>
                        %8 = make_tensor_view %0, shape = [%7], strides = [1] : \
                            tile<i32> -> tensor_view<?xi32, strides=[1]>
                        %9 = assume bounded<0, ?>, %4 : tile<i32>
                        %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                            tile<i32> -> tensor_view<?xi32, strides=[1]>
                        %11 = constant <i32: 0> : tile<i32>
                        %12 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                        %13, %14 = load_view_tko weak %12[%11] token = %6 : \
                            partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> tile<1xi32>, token
                        %15 = join_tokens %6, %14 : token
                        %16 = reshape %13 : tile<1xi32> -> tile<i32>
                        %17 = constant <i32: 0> : tile<i32>
                        %18 = reshape %16 : tile<i32> -> tile<1xi32>
                        %19 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                        %20 = store_view_tko weak %18, %19[%17] token = %15 : \
                            tile<1xi32>, partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![], kind));
            assert_eq!(array_fragment(operation, &[r#type]).unwrap(), expected);
        }
    }

    #[test]
    fn test_lowering_array_exp_accuracy() {
        let r#type = ArrayType::scalar(DataType::F32);
        for accuracy in [Accuracy::Default, Accuracy::Highest] {
            let operation = ArrayOperation::Exp(ExpOperation::new().with_accuracy(accuracy));
            assert_eq!(
                array_fragment(operation, std::slice::from_ref(&r#type)).unwrap(),
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                          %4: tile<i32>, %5: tile<i32>) {
                        %6 = make_token : token
                        %7 = assume bounded<0, ?>, %1 : tile<i32>
                        %8 = make_tensor_view %0, shape = [%7], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %9 = assume bounded<0, ?>, %4 : tile<i32>
                        %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                            tile<i32> -> tensor_view<?xf32, strides=[1]>
                        %11 = constant <i32: 0> : tile<i32>
                        %12 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %13, %14 = load_view_tko weak %12[%11] token = %6 : \
                            partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                        %15 = join_tokens %6, %14 : token
                        %16 = reshape %13 : tile<1xf32> -> tile<f32>
                        %17 = exp %16 {rounding_mode = 5} : tile<f32>
                        %18 = constant <i32: 0> : tile<i32>
                        %19 = reshape %17 : tile<f32> -> tile<1xf32>
                        %20 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                        %21 = store_view_tko weak %19, %20[%18] token = %15 : \
                            tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            );
        }
        let tolerance = Accuracy::Tolerance(Tolerance::new(0.0, 1e-8, 0).unwrap());
        let operation = ArrayOperation::Exp(ExpOperation::new().with_accuracy(tolerance));
        assert!(matches!(
            array_fragment(operation, &[r#type]),
            Err(Error::Unsupported { operation: "exp", reason }) if reason == "cuTile has no qualified error tolerance",
        ));
    }

    #[test]
    fn test_lowering_array_broadcast() {
        let input = ArrayType::new_static(DataType::F32, [3]);
        let output = ArrayType::new_static(DataType::F32, [2, 3]);
        let operation = ArrayOperation::Broadcast(BroadcastOperation::new(output, vec![1]));
        assert_eq!(
            array_fragment(operation, &[input]).unwrap(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<i32>, %7: tile<i32>) {
                    %8 = make_token : token
                    %9 = assume div_by<2>, %4 : tile<i32>
                    %10 = assume bounded<0, ?>, %1 : tile<i32>
                    %11 = assume bounded<0, ?>, %9 : tile<i32>
                    %12 = assume div_by<2>, %11 : tile<i32>
                    %13 = assume bounded<0, ?>, %5 : tile<i32>
                    %14 = iota : tile<4xi64>
                    %15 = constant <i64: 0> : tile<i64>
                    %16 = reshape %15 : tile<i64> -> tile<1xi64>
                    %17 = broadcast %16 : tile<1xi64> -> tile<4xi64>
                    %18 = addi %17, %14 : tile<4xi64>
                    %19 = constant <i64: 3> : tile<i64>
                    %20 = reshape %19 : tile<i64> -> tile<1xi64>
                    %21 = broadcast %20 : tile<1xi64> -> tile<4xi64>
                    %22 = cmpi less_than %14, %21, signed : tile<4xi64> -> tile<4xi1>
                    %23 = constant <i64: 0> : tile<i64>
                    %24 = constant <i64: 3> : tile<i64>
                    %25 = addi %23, %24 : tile<i64>
                    %26 = reshape %25 : tile<i64> -> tile<1xi64>
                    %27 = broadcast %26 : tile<1xi64> -> tile<4xi64>
                    %28 = cmpi less_than %18, %27, signed : tile<4xi64> -> tile<4xi1>
                    %29 = andi %22, %28 : tile<4xi1>
                    %30 = exti %10 signed : tile<i32> -> tile<i64>
                    %31 = reshape %30 : tile<i64> -> tile<1xi64>
                    %32 = broadcast %31 : tile<1xi64> -> tile<4xi64>
                    %33 = cmpi less_than %18, %32, unsigned : tile<4xi64> -> tile<4xi1>
                    %34 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %35 = broadcast %34 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %36 = offset %35, %18 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %37 = andi %33, %29 : tile<4xi1>
                    %38 = constant <f32: 0.0> : tile<f32>
                    %39 = reshape %38 : tile<f32> -> tile<1xf32>
                    %40 = broadcast %39 : tile<1xf32> -> tile<4xf32>
                    %41, %42 = load_ptr_tko weak %36, %37, %40 token=%8 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %43 = join_tokens %8, %42 : token
                    %44 = reshape %41 : tile<4xf32> -> tile<1x4xf32>
                    %45 = broadcast %44 : tile<1x4xf32> -> tile<2x4xf32>
                    %46 = iota : tile<2xi64>
                    %47 = reshape %46 : tile<2xi64> -> tile<2x1xi64>
                    %48 = constant <i64: 0> : tile<i64>
                    %49 = reshape %48 : tile<i64> -> tile<1x1xi64>
                    %50 = broadcast %49 : tile<1x1xi64> -> tile<2x1xi64>
                    %51 = addi %50, %47 : tile<2x1xi64>
                    %52 = iota : tile<4xi64>
                    %53 = reshape %52 : tile<4xi64> -> tile<1x4xi64>
                    %54 = constant <i64: 0> : tile<i64>
                    %55 = reshape %54 : tile<i64> -> tile<1x1xi64>
                    %56 = broadcast %55 : tile<1x1xi64> -> tile<1x4xi64>
                    %57 = addi %56, %53 : tile<1x4xi64>
                    %58 = constant <i64: 2> : tile<i64>
                    %59 = reshape %58 : tile<i64> -> tile<1x1xi64>
                    %60 = broadcast %59 : tile<1x1xi64> -> tile<2x1xi64>
                    %61 = cmpi less_than %47, %60, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %62 = constant <i64: 0> : tile<i64>
                    %63 = constant <i64: 2> : tile<i64>
                    %64 = addi %62, %63 : tile<i64>
                    %65 = reshape %64 : tile<i64> -> tile<1x1xi64>
                    %66 = broadcast %65 : tile<1x1xi64> -> tile<2x1xi64>
                    %67 = cmpi less_than %51, %66, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %68 = andi %61, %67 : tile<2x1xi1>
                    %69 = constant <i64: 3> : tile<i64>
                    %70 = reshape %69 : tile<i64> -> tile<1x1xi64>
                    %71 = broadcast %70 : tile<1x1xi64> -> tile<1x4xi64>
                    %72 = cmpi less_than %53, %71, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %73 = constant <i64: 0> : tile<i64>
                    %74 = constant <i64: 3> : tile<i64>
                    %75 = addi %73, %74 : tile<i64>
                    %76 = reshape %75 : tile<i64> -> tile<1x1xi64>
                    %77 = broadcast %76 : tile<1x1xi64> -> tile<1x4xi64>
                    %78 = cmpi less_than %57, %77, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %79 = andi %72, %78 : tile<1x4xi1>
                    %80 = broadcast %68 : tile<2x1xi1> -> tile<2x4xi1>
                    %81 = broadcast %79 : tile<1x4xi1> -> tile<2x4xi1>
                    %82 = andi %80, %81 : tile<2x4xi1>
                    %83 = broadcast %51 : tile<2x1xi64> -> tile<2x4xi64>
                    %84 = exti %12 signed : tile<i32> -> tile<i64>
                    %85 = reshape %84 : tile<i64> -> tile<1x1xi64>
                    %86 = broadcast %85 : tile<1x1xi64> -> tile<2x4xi64>
                    %87 = cmpi less_than %83, %86, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                    %88 = constant <i64: 3> : tile<i64>
                    %89 = reshape %88 : tile<i64> -> tile<1x1xi64>
                    %90 = broadcast %89 : tile<1x1xi64> -> tile<2x4xi64>
                    %91 = muli %83, %90 : tile<2x4xi64>
                    %92 = broadcast %57 : tile<1x4xi64> -> tile<2x4xi64>
                    %93 = exti %13 signed : tile<i32> -> tile<i64>
                    %94 = reshape %93 : tile<i64> -> tile<1x1xi64>
                    %95 = broadcast %94 : tile<1x1xi64> -> tile<2x4xi64>
                    %96 = cmpi less_than %92, %95, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                    %97 = andi %87, %96 : tile<2x4xi1>
                    %98 = addi %91, %92 : tile<2x4xi64>
                    %99 = reshape %3 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %100 = broadcast %99 : tile<1x1xptr<f32>> -> tile<2x4xptr<f32>>
                    %101 = offset %100, %98 : tile<2x4xptr<f32>>, tile<2x4xi64> -> tile<2x4xptr<f32>>
                    %102 = andi %97, %82 : tile<2x4xi1>
                    %103 = store_ptr_tko weak %101, %45, %102 token=%43 : \
                        tile<2x4xptr<f32>>, tile<2x4xf32>, tile<2x4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_array_reduction_extrema() {
        let left = f32::from_bits(0x7fc1_0001);
        let right = f32::from_bits(0xffc2_0002);
        for (kind, expected_texts) in [
            (
                ReductionKind::Min,
                [
                    indoc! {"
                        cuda_tile.module @ryft {
                          entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, \
                              %3: tile<ptr<f32>>, %4: tile<i32>, %5: tile<i32>) {
                            %6 = make_token : token
                            %7 = assume bounded<0, ?>, %1 : tile<i32>
                            %8 = assume bounded<0, ?>, %4 : tile<i32>
                            %9 = make_tensor_view %3, shape = [%8], strides = [1] : \
                                tile<i32> -> tensor_view<?xf32, strides=[1]>
                            %10 = iota : tile<4xi64>
                            %11 = constant <i64: 0> : tile<i64>
                            %12 = reshape %11 : tile<i64> -> tile<1xi64>
                            %13 = broadcast %12 : tile<1xi64> -> tile<4xi64>
                            %14 = addi %13, %10 : tile<4xi64>
                            %15 = constant <i64: 3> : tile<i64>
                            %16 = reshape %15 : tile<i64> -> tile<1xi64>
                            %17 = broadcast %16 : tile<1xi64> -> tile<4xi64>
                            %18 = cmpi less_than %10, %17, signed : tile<4xi64> -> tile<4xi1>
                            %19 = constant <i64: 0> : tile<i64>
                            %20 = constant <i64: 3> : tile<i64>
                            %21 = addi %19, %20 : tile<i64>
                            %22 = reshape %21 : tile<i64> -> tile<1xi64>
                            %23 = broadcast %22 : tile<1xi64> -> tile<4xi64>
                            %24 = cmpi less_than %14, %23, signed : tile<4xi64> -> tile<4xi1>
                            %25 = andi %18, %24 : tile<4xi1>
                            %26 = exti %7 signed : tile<i32> -> tile<i64>
                            %27 = reshape %26 : tile<i64> -> tile<1xi64>
                            %28 = broadcast %27 : tile<1xi64> -> tile<4xi64>
                            %29 = cmpi less_than %14, %28, unsigned : tile<4xi64> -> tile<4xi1>
                            %30 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                            %31 = broadcast %30 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                            %32 = offset %31, %14 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                            %33 = andi %29, %25 : tile<4xi1>
                            %34 = constant <f32: 0.0> : tile<f32>
                            %35 = reshape %34 : tile<f32> -> tile<1xf32>
                            %36 = broadcast %35 : tile<1xf32> -> tile<4xf32>
                            %37, %38 = load_ptr_tko weak %32, %33, %36 token=%6 : \
                                tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                            %39 = join_tokens %6, %38 : token
                            %40 = iota : tile<4xi32>
                            %41 = constant <i32: 3> : tile<i32>
                            %42 = reshape %41 : tile<i32> -> tile<1xi32>
                            %43 = broadcast %42 : tile<1xi32> -> tile<4xi32>
                            %44 = cmpi less_than %40, %43, signed : tile<4xi32> -> tile<4xi1>
                            %45 = constant <f32: inf> : tile<f32>
                            %46 = reshape %45 : tile<f32> -> tile<1xf32>
                            %47 = broadcast %46 : tile<1xf32> -> tile<4xf32>
                            %48 = select %44, %37, %47 : tile<4xi1>, tile<4xf32>
                            %49 = constant <i32: 3> : tile<i32>
                            %50 = reshape %49 : tile<i32> -> tile<1xi32>
                            %51 = broadcast %50 : tile<1xi32> -> tile<4xi32>
                            %52 = cmpi less_than %40, %51, signed : tile<4xi32> -> tile<4xi1>
                            %53 = cmpf not_equal unordered %37, %37 : tile<4xf32> -> tile<4xi1>
                            %54 = andi %52, %53 : tile<4xi1>
                            %55 = exti %54 unsigned : tile<4xi1> -> tile<4xi32>
                            %59 = reduce %48 dim=0 identities=[inf] : tile<4xf32> -> tile<f32> {
                            ^bb0(%56: tile<f32>, %57: tile<f32>):
                              %58 = minf %56, %57 : tile<f32>
                              yield %58 : tile<f32>
                            }
                            %63 = reduce %55 dim=0 identities=[2147483648] : tile<4xi32> -> tile<i32> {
                            ^bb0(%60: tile<i32>, %61: tile<i32>):
                              %62 = maxi %60, %61 signed : tile<i32>
                              yield %62 : tile<i32>
                            }
                            %64 = constant <i32: 0> : tile<i32>
                            %65 = cmpi not_equal %63, %64, signed : tile<i32> -> tile<i1>
                            %66 = constant <f32: nan> : tile<f32>
                            %67 = select %65, %66, %59 : tile<i1>, tile<f32>
                            %68 = constant <i32: 0> : tile<i32>
                            %69 = reshape %67 : tile<f32> -> tile<1xf32>
                            %70 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                            %71 = store_view_tko weak %69, %70[%68] token = %39 : \
                                tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> \
                                token
                            return
                          }
                        }
                    "},
                    indoc! {"
                        cuda_tile.module @ryft {
                          entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, \
                              %3: tile<ptr<f32>>, %4: tile<i32>, %5: tile<i32>) {
                            %6 = make_token : token
                            %7 = assume div_by<4>, %1 : tile<i32>
                            %8 = assume bounded<0, ?>, %7 : tile<i32>
                            %9 = assume div_by<4>, %8 : tile<i32>
                            %10 = assume bounded<0, ?>, %4 : tile<i32>
                            %11 = make_tensor_view %3, shape = [%10], strides = [1] : \
                                tile<i32> -> tensor_view<?xf32, strides=[1]>
                            %12 = iota : tile<4xi64>
                            %13 = constant <i64: 0> : tile<i64>
                            %14 = reshape %13 : tile<i64> -> tile<1xi64>
                            %15 = broadcast %14 : tile<1xi64> -> tile<4xi64>
                            %16 = addi %15, %12 : tile<4xi64>
                            %17 = constant <i64: 4> : tile<i64>
                            %18 = reshape %17 : tile<i64> -> tile<1xi64>
                            %19 = broadcast %18 : tile<1xi64> -> tile<4xi64>
                            %20 = cmpi less_than %12, %19, signed : tile<4xi64> -> tile<4xi1>
                            %21 = constant <i64: 0> : tile<i64>
                            %22 = constant <i64: 4> : tile<i64>
                            %23 = addi %21, %22 : tile<i64>
                            %24 = reshape %23 : tile<i64> -> tile<1xi64>
                            %25 = broadcast %24 : tile<1xi64> -> tile<4xi64>
                            %26 = cmpi less_than %16, %25, signed : tile<4xi64> -> tile<4xi1>
                            %27 = andi %20, %26 : tile<4xi1>
                            %28 = exti %9 signed : tile<i32> -> tile<i64>
                            %29 = reshape %28 : tile<i64> -> tile<1xi64>
                            %30 = broadcast %29 : tile<1xi64> -> tile<4xi64>
                            %31 = cmpi less_than %16, %30, unsigned : tile<4xi64> -> tile<4xi1>
                            %32 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                            %33 = broadcast %32 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                            %34 = offset %33, %16 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                            %35 = andi %31, %27 : tile<4xi1>
                            %36 = constant <f32: 0.0> : tile<f32>
                            %37 = reshape %36 : tile<f32> -> tile<1xf32>
                            %38 = broadcast %37 : tile<1xf32> -> tile<4xf32>
                            %39, %40 = load_ptr_tko weak %34, %35, %38 token=%6 : \
                                tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                            %41 = join_tokens %6, %40 : token
                            %42 = iota : tile<4xi32>
                            %43 = constant <i32: 4> : tile<i32>
                            %44 = reshape %43 : tile<i32> -> tile<1xi32>
                            %45 = broadcast %44 : tile<1xi32> -> tile<4xi32>
                            %46 = cmpi less_than %42, %45, signed : tile<4xi32> -> tile<4xi1>
                            %47 = constant <f32: inf> : tile<f32>
                            %48 = reshape %47 : tile<f32> -> tile<1xf32>
                            %49 = broadcast %48 : tile<1xf32> -> tile<4xf32>
                            %50 = select %46, %39, %49 : tile<4xi1>, tile<4xf32>
                            %51 = constant <i32: 4> : tile<i32>
                            %52 = reshape %51 : tile<i32> -> tile<1xi32>
                            %53 = broadcast %52 : tile<1xi32> -> tile<4xi32>
                            %54 = cmpi less_than %42, %53, signed : tile<4xi32> -> tile<4xi1>
                            %55 = cmpf not_equal unordered %39, %39 : tile<4xf32> -> tile<4xi1>
                            %56 = andi %54, %55 : tile<4xi1>
                            %57 = exti %56 unsigned : tile<4xi1> -> tile<4xi32>
                            %61 = reduce %50 dim=0 identities=[inf] : tile<4xf32> -> tile<f32> {
                            ^bb0(%58: tile<f32>, %59: tile<f32>):
                              %60 = minf %58, %59 : tile<f32>
                              yield %60 : tile<f32>
                            }
                            %65 = reduce %57 dim=0 identities=[2147483648] : tile<4xi32> -> tile<i32> {
                            ^bb0(%62: tile<i32>, %63: tile<i32>):
                              %64 = maxi %62, %63 signed : tile<i32>
                              yield %64 : tile<i32>
                            }
                            %66 = constant <i32: 0> : tile<i32>
                            %67 = cmpi not_equal %65, %66, signed : tile<i32> -> tile<i1>
                            %68 = constant <f32: nan> : tile<f32>
                            %69 = select %67, %68, %61 : tile<i1>, tile<f32>
                            %70 = constant <i32: 0> : tile<i32>
                            %71 = reshape %69 : tile<f32> -> tile<1xf32>
                            %72 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                            %73 = store_view_tko weak %71, %72[%70] token = %41 : \
                                tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> \
                                token
                            return
                          }
                        }
                    "},
                ],
            ),
            (
                ReductionKind::Max,
                [
                    indoc! {"
                        cuda_tile.module @ryft {
                          entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, \
                              %3: tile<ptr<f32>>, %4: tile<i32>, %5: tile<i32>) {
                            %6 = make_token : token
                            %7 = assume bounded<0, ?>, %1 : tile<i32>
                            %8 = assume bounded<0, ?>, %4 : tile<i32>
                            %9 = make_tensor_view %3, shape = [%8], strides = [1] : \
                                tile<i32> -> tensor_view<?xf32, strides=[1]>
                            %10 = iota : tile<4xi64>
                            %11 = constant <i64: 0> : tile<i64>
                            %12 = reshape %11 : tile<i64> -> tile<1xi64>
                            %13 = broadcast %12 : tile<1xi64> -> tile<4xi64>
                            %14 = addi %13, %10 : tile<4xi64>
                            %15 = constant <i64: 3> : tile<i64>
                            %16 = reshape %15 : tile<i64> -> tile<1xi64>
                            %17 = broadcast %16 : tile<1xi64> -> tile<4xi64>
                            %18 = cmpi less_than %10, %17, signed : tile<4xi64> -> tile<4xi1>
                            %19 = constant <i64: 0> : tile<i64>
                            %20 = constant <i64: 3> : tile<i64>
                            %21 = addi %19, %20 : tile<i64>
                            %22 = reshape %21 : tile<i64> -> tile<1xi64>
                            %23 = broadcast %22 : tile<1xi64> -> tile<4xi64>
                            %24 = cmpi less_than %14, %23, signed : tile<4xi64> -> tile<4xi1>
                            %25 = andi %18, %24 : tile<4xi1>
                            %26 = exti %7 signed : tile<i32> -> tile<i64>
                            %27 = reshape %26 : tile<i64> -> tile<1xi64>
                            %28 = broadcast %27 : tile<1xi64> -> tile<4xi64>
                            %29 = cmpi less_than %14, %28, unsigned : tile<4xi64> -> tile<4xi1>
                            %30 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                            %31 = broadcast %30 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                            %32 = offset %31, %14 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                            %33 = andi %29, %25 : tile<4xi1>
                            %34 = constant <f32: 0.0> : tile<f32>
                            %35 = reshape %34 : tile<f32> -> tile<1xf32>
                            %36 = broadcast %35 : tile<1xf32> -> tile<4xf32>
                            %37, %38 = load_ptr_tko weak %32, %33, %36 token=%6 : \
                                tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                            %39 = join_tokens %6, %38 : token
                            %40 = iota : tile<4xi32>
                            %41 = constant <i32: 3> : tile<i32>
                            %42 = reshape %41 : tile<i32> -> tile<1xi32>
                            %43 = broadcast %42 : tile<1xi32> -> tile<4xi32>
                            %44 = cmpi less_than %40, %43, signed : tile<4xi32> -> tile<4xi1>
                            %45 = constant <f32: -inf> : tile<f32>
                            %46 = reshape %45 : tile<f32> -> tile<1xf32>
                            %47 = broadcast %46 : tile<1xf32> -> tile<4xf32>
                            %48 = select %44, %37, %47 : tile<4xi1>, tile<4xf32>
                            %49 = constant <i32: 3> : tile<i32>
                            %50 = reshape %49 : tile<i32> -> tile<1xi32>
                            %51 = broadcast %50 : tile<1xi32> -> tile<4xi32>
                            %52 = cmpi less_than %40, %51, signed : tile<4xi32> -> tile<4xi1>
                            %53 = cmpf not_equal unordered %37, %37 : tile<4xf32> -> tile<4xi1>
                            %54 = andi %52, %53 : tile<4xi1>
                            %55 = exti %54 unsigned : tile<4xi1> -> tile<4xi32>
                            %59 = reduce %48 dim=0 identities=[-inf] : tile<4xf32> -> tile<f32> {
                            ^bb0(%56: tile<f32>, %57: tile<f32>):
                              %58 = maxf %56, %57 : tile<f32>
                              yield %58 : tile<f32>
                            }
                            %63 = reduce %55 dim=0 identities=[2147483648] : tile<4xi32> -> tile<i32> {
                            ^bb0(%60: tile<i32>, %61: tile<i32>):
                              %62 = maxi %60, %61 signed : tile<i32>
                              yield %62 : tile<i32>
                            }
                            %64 = constant <i32: 0> : tile<i32>
                            %65 = cmpi not_equal %63, %64, signed : tile<i32> -> tile<i1>
                            %66 = constant <f32: nan> : tile<f32>
                            %67 = select %65, %66, %59 : tile<i1>, tile<f32>
                            %68 = constant <i32: 0> : tile<i32>
                            %69 = reshape %67 : tile<f32> -> tile<1xf32>
                            %70 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                            %71 = store_view_tko weak %69, %70[%68] token = %39 : \
                                tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> \
                                token
                            return
                          }
                        }
                    "},
                    indoc! {"
                        cuda_tile.module @ryft {
                          entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, \
                              %3: tile<ptr<f32>>, %4: tile<i32>, %5: tile<i32>) {
                            %6 = make_token : token
                            %7 = assume div_by<4>, %1 : tile<i32>
                            %8 = assume bounded<0, ?>, %7 : tile<i32>
                            %9 = assume div_by<4>, %8 : tile<i32>
                            %10 = assume bounded<0, ?>, %4 : tile<i32>
                            %11 = make_tensor_view %3, shape = [%10], strides = [1] : \
                                tile<i32> -> tensor_view<?xf32, strides=[1]>
                            %12 = iota : tile<4xi64>
                            %13 = constant <i64: 0> : tile<i64>
                            %14 = reshape %13 : tile<i64> -> tile<1xi64>
                            %15 = broadcast %14 : tile<1xi64> -> tile<4xi64>
                            %16 = addi %15, %12 : tile<4xi64>
                            %17 = constant <i64: 4> : tile<i64>
                            %18 = reshape %17 : tile<i64> -> tile<1xi64>
                            %19 = broadcast %18 : tile<1xi64> -> tile<4xi64>
                            %20 = cmpi less_than %12, %19, signed : tile<4xi64> -> tile<4xi1>
                            %21 = constant <i64: 0> : tile<i64>
                            %22 = constant <i64: 4> : tile<i64>
                            %23 = addi %21, %22 : tile<i64>
                            %24 = reshape %23 : tile<i64> -> tile<1xi64>
                            %25 = broadcast %24 : tile<1xi64> -> tile<4xi64>
                            %26 = cmpi less_than %16, %25, signed : tile<4xi64> -> tile<4xi1>
                            %27 = andi %20, %26 : tile<4xi1>
                            %28 = exti %9 signed : tile<i32> -> tile<i64>
                            %29 = reshape %28 : tile<i64> -> tile<1xi64>
                            %30 = broadcast %29 : tile<1xi64> -> tile<4xi64>
                            %31 = cmpi less_than %16, %30, unsigned : tile<4xi64> -> tile<4xi1>
                            %32 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                            %33 = broadcast %32 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                            %34 = offset %33, %16 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                            %35 = andi %31, %27 : tile<4xi1>
                            %36 = constant <f32: 0.0> : tile<f32>
                            %37 = reshape %36 : tile<f32> -> tile<1xf32>
                            %38 = broadcast %37 : tile<1xf32> -> tile<4xf32>
                            %39, %40 = load_ptr_tko weak %34, %35, %38 token=%6 : \
                                tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                            %41 = join_tokens %6, %40 : token
                            %42 = iota : tile<4xi32>
                            %43 = constant <i32: 4> : tile<i32>
                            %44 = reshape %43 : tile<i32> -> tile<1xi32>
                            %45 = broadcast %44 : tile<1xi32> -> tile<4xi32>
                            %46 = cmpi less_than %42, %45, signed : tile<4xi32> -> tile<4xi1>
                            %47 = constant <f32: -inf> : tile<f32>
                            %48 = reshape %47 : tile<f32> -> tile<1xf32>
                            %49 = broadcast %48 : tile<1xf32> -> tile<4xf32>
                            %50 = select %46, %39, %49 : tile<4xi1>, tile<4xf32>
                            %51 = constant <i32: 4> : tile<i32>
                            %52 = reshape %51 : tile<i32> -> tile<1xi32>
                            %53 = broadcast %52 : tile<1xi32> -> tile<4xi32>
                            %54 = cmpi less_than %42, %53, signed : tile<4xi32> -> tile<4xi1>
                            %55 = cmpf not_equal unordered %39, %39 : tile<4xf32> -> tile<4xi1>
                            %56 = andi %54, %55 : tile<4xi1>
                            %57 = exti %56 unsigned : tile<4xi1> -> tile<4xi32>
                            %61 = reduce %50 dim=0 identities=[-inf] : tile<4xf32> -> tile<f32> {
                            ^bb0(%58: tile<f32>, %59: tile<f32>):
                              %60 = maxf %58, %59 : tile<f32>
                              yield %60 : tile<f32>
                            }
                            %65 = reduce %57 dim=0 identities=[2147483648] : tile<4xi32> -> tile<i32> {
                            ^bb0(%62: tile<i32>, %63: tile<i32>):
                              %64 = maxi %62, %63 signed : tile<i32>
                              yield %64 : tile<i32>
                            }
                            %66 = constant <i32: 0> : tile<i32>
                            %67 = cmpi not_equal %65, %66, signed : tile<i32> -> tile<i1>
                            %68 = constant <f32: nan> : tile<f32>
                            %69 = select %67, %68, %61 : tile<i1>, tile<f32>
                            %70 = constant <i32: 0> : tile<i32>
                            %71 = reshape %69 : tile<f32> -> tile<1xf32>
                            %72 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                            %73 = store_view_tko weak %71, %72[%70] token = %41 : \
                                tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> \
                                token
                            return
                          }
                        }
                    "},
                ],
            ),
        ] {
            for (values, expected_text) in
                [vec![left, right, 1.0], vec![1.0, right, left, 2.0]].into_iter().zip(expected_texts)
            {
                let array = Array::vector(values).unwrap();
                let result = array.reduce(&[0], kind).unwrap();
                assert!(result.elements::<f32>().unwrap()[0].is_nan());
                let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind));
                assert_eq!(array_fragment(operation, &[array.r#type().into_owned()]).unwrap(), expected_text);
            }
            for (data_type, reason) in [
                (DataType::Boolean, "extremum reductions of Boolean inputs are unqualified"),
                (DataType::I64, "integer extremum reduction identities are unsupported"),
                (DataType::F16, "narrow floating-point extremum reductions are unqualified"),
                (DataType::BF16, "narrow floating-point extremum reductions are unqualified"),
            ] {
                let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind));
                assert!(matches!(
                    array_fragment(operation, &[ArrayType::new_static(data_type, [2])]),
                    Err(Error::Unsupported { operation: "reduce", reason: actual }) if actual == reason,
                ));
            }
        }
    }

    #[test]
    fn test_lowering_array_reduction_sum() {
        let values = [65504.0, 65504.0, -65504.0, -65504.0].map(f16::from_f32);
        let array = Array::from_elements(ArrayType::new_static(DataType::F16, [2, 2]), &values).unwrap();
        let sum = array.reduce(&[0, 1], ReductionKind::Sum).unwrap();
        assert_eq!(sum.logical_bytes(), 0u16.to_le_bytes());
        for (data_type, expected) in [
            (
                DataType::F16,
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f16>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                          %4: tile<i32>, %5: tile<ptr<f16>>, %6: tile<i32>, %7: tile<i32>) {
                        %8 = make_token : token
                        %9 = assume div_by<2>, %1 : tile<i32>
                        %10 = assume div_by<2>, %2 : tile<i32>
                        %11 = assume bounded<0, ?>, %9 : tile<i32>
                        %12 = assume div_by<2>, %11 : tile<i32>
                        %13 = assume bounded<0, ?>, %10 : tile<i32>
                        %14 = assume div_by<2>, %13 : tile<i32>
                        %15 = assume bounded<0, ?>, %6 : tile<i32>
                        %16 = make_tensor_view %5, shape = [%15], strides = [1] : \
                            tile<i32> -> tensor_view<?xf16, strides=[1]>
                        %17 = iota : tile<2xi64>
                        %18 = reshape %17 : tile<2xi64> -> tile<2x1xi64>
                        %19 = constant <i64: 0> : tile<i64>
                        %20 = reshape %19 : tile<i64> -> tile<1x1xi64>
                        %21 = broadcast %20 : tile<1x1xi64> -> tile<2x1xi64>
                        %22 = addi %21, %18 : tile<2x1xi64>
                        %23 = iota : tile<2xi64>
                        %24 = reshape %23 : tile<2xi64> -> tile<1x2xi64>
                        %25 = constant <i64: 0> : tile<i64>
                        %26 = reshape %25 : tile<i64> -> tile<1x1xi64>
                        %27 = broadcast %26 : tile<1x1xi64> -> tile<1x2xi64>
                        %28 = addi %27, %24 : tile<1x2xi64>
                        %29 = constant <i64: 2> : tile<i64>
                        %30 = reshape %29 : tile<i64> -> tile<1x1xi64>
                        %31 = broadcast %30 : tile<1x1xi64> -> tile<2x1xi64>
                        %32 = cmpi less_than %18, %31, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %33 = constant <i64: 0> : tile<i64>
                        %34 = constant <i64: 2> : tile<i64>
                        %35 = addi %33, %34 : tile<i64>
                        %36 = reshape %35 : tile<i64> -> tile<1x1xi64>
                        %37 = broadcast %36 : tile<1x1xi64> -> tile<2x1xi64>
                        %38 = cmpi less_than %22, %37, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %39 = andi %32, %38 : tile<2x1xi1>
                        %40 = constant <i64: 2> : tile<i64>
                        %41 = reshape %40 : tile<i64> -> tile<1x1xi64>
                        %42 = broadcast %41 : tile<1x1xi64> -> tile<1x2xi64>
                        %43 = cmpi less_than %24, %42, signed : tile<1x2xi64> -> tile<1x2xi1>
                        %44 = constant <i64: 0> : tile<i64>
                        %45 = constant <i64: 2> : tile<i64>
                        %46 = addi %44, %45 : tile<i64>
                        %47 = reshape %46 : tile<i64> -> tile<1x1xi64>
                        %48 = broadcast %47 : tile<1x1xi64> -> tile<1x2xi64>
                        %49 = cmpi less_than %28, %48, signed : tile<1x2xi64> -> tile<1x2xi1>
                        %50 = andi %43, %49 : tile<1x2xi1>
                        %51 = broadcast %39 : tile<2x1xi1> -> tile<2x2xi1>
                        %52 = broadcast %50 : tile<1x2xi1> -> tile<2x2xi1>
                        %53 = andi %51, %52 : tile<2x2xi1>
                        %54 = broadcast %22 : tile<2x1xi64> -> tile<2x2xi64>
                        %55 = exti %12 signed : tile<i32> -> tile<i64>
                        %56 = reshape %55 : tile<i64> -> tile<1x1xi64>
                        %57 = broadcast %56 : tile<1x1xi64> -> tile<2x2xi64>
                        %58 = cmpi less_than %54, %57, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                        %59 = constant <i64: 2> : tile<i64>
                        %60 = reshape %59 : tile<i64> -> tile<1x1xi64>
                        %61 = broadcast %60 : tile<1x1xi64> -> tile<2x2xi64>
                        %62 = muli %54, %61 : tile<2x2xi64>
                        %63 = broadcast %28 : tile<1x2xi64> -> tile<2x2xi64>
                        %64 = exti %14 signed : tile<i32> -> tile<i64>
                        %65 = reshape %64 : tile<i64> -> tile<1x1xi64>
                        %66 = broadcast %65 : tile<1x1xi64> -> tile<2x2xi64>
                        %67 = cmpi less_than %63, %66, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                        %68 = andi %58, %67 : tile<2x2xi1>
                        %69 = addi %62, %63 : tile<2x2xi64>
                        %70 = reshape %0 : tile<ptr<f16>> -> tile<1x1xptr<f16>>
                        %71 = broadcast %70 : tile<1x1xptr<f16>> -> tile<2x2xptr<f16>>
                        %72 = offset %71, %69 : tile<2x2xptr<f16>>, tile<2x2xi64> -> tile<2x2xptr<f16>>
                        %73 = andi %68, %53 : tile<2x2xi1>
                        %74 = constant <f16: 0.0> : tile<f16>
                        %75 = reshape %74 : tile<f16> -> tile<1x1xf16>
                        %76 = broadcast %75 : tile<1x1xf16> -> tile<2x2xf16>
                        %77, %78 = load_ptr_tko weak %72, %73, %76 token=%8 : \
                            tile<2x2xptr<f16>>, tile<2x2xi1>, tile<2x2xf16> -> tile<2x2xf16>, token
                        %79 = join_tokens %8, %78 : token
                        %80 = iota : tile<2xi32>
                        %81 = reshape %80 : tile<2xi32> -> tile<2x1xi32>
                        %82 = iota : tile<2xi32>
                        %83 = reshape %82 : tile<2xi32> -> tile<1x2xi32>
                        %84 = constant <i32: 2> : tile<i32>
                        %85 = reshape %84 : tile<i32> -> tile<1x1xi32>
                        %86 = broadcast %85 : tile<1x1xi32> -> tile<2x1xi32>
                        %87 = cmpi less_than %81, %86, signed : tile<2x1xi32> -> tile<2x1xi1>
                        %88 = constant <i32: 2> : tile<i32>
                        %89 = reshape %88 : tile<i32> -> tile<1x1xi32>
                        %90 = broadcast %89 : tile<1x1xi32> -> tile<1x2xi32>
                        %91 = cmpi less_than %83, %90, signed : tile<1x2xi32> -> tile<1x2xi1>
                        %92 = broadcast %87 : tile<2x1xi1> -> tile<2x2xi1>
                        %93 = broadcast %91 : tile<1x2xi1> -> tile<2x2xi1>
                        %94 = andi %92, %93 : tile<2x2xi1>
                        %95 = ftof %77 : tile<2x2xf16> -> tile<2x2xf32>
                        %96 = constant <f32: 0.0> : tile<f32>
                        %97 = reshape %96 : tile<f32> -> tile<1x1xf32>
                        %98 = broadcast %97 : tile<1x1xf32> -> tile<2x2xf32>
                        %99 = select %94, %95, %98 : tile<2x2xi1>, tile<2x2xf32>
                        %103 = reduce %99 dim=1 identities=[0] : tile<2x2xf32> -> tile<2xf32> {
                        ^bb0(%100: tile<f32>, %101: tile<f32>):
                          %102 = addf %100, %101 : tile<f32>
                          yield %102 : tile<f32>
                        }
                        %107 = reduce %103 dim=0 identities=[0] : tile<2xf32> -> tile<f32> {
                        ^bb0(%104: tile<f32>, %105: tile<f32>):
                          %106 = addf %104, %105 : tile<f32>
                          yield %106 : tile<f32>
                        }
                        %108 = ftof %107 : tile<f32> -> tile<f16>
                        %109 = constant <i32: 0> : tile<i32>
                        %110 = reshape %108 : tile<f16> -> tile<1xf16>
                        %111 = make_partition_view %16 : partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>
                        %112 = store_view_tko weak %110, %111[%109] token = %79 : \
                            tile<1xf16>, partition_view<tile=(1), tensor_view<?xf16, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
            (
                DataType::BF16,
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<bf16>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                          %4: tile<i32>, %5: tile<ptr<bf16>>, %6: tile<i32>, %7: tile<i32>) {
                        %8 = make_token : token
                        %9 = assume div_by<2>, %1 : tile<i32>
                        %10 = assume div_by<2>, %2 : tile<i32>
                        %11 = assume bounded<0, ?>, %9 : tile<i32>
                        %12 = assume div_by<2>, %11 : tile<i32>
                        %13 = assume bounded<0, ?>, %10 : tile<i32>
                        %14 = assume div_by<2>, %13 : tile<i32>
                        %15 = assume bounded<0, ?>, %6 : tile<i32>
                        %16 = make_tensor_view %5, shape = [%15], strides = [1] : \
                            tile<i32> -> tensor_view<?xbf16, strides=[1]>
                        %17 = iota : tile<2xi64>
                        %18 = reshape %17 : tile<2xi64> -> tile<2x1xi64>
                        %19 = constant <i64: 0> : tile<i64>
                        %20 = reshape %19 : tile<i64> -> tile<1x1xi64>
                        %21 = broadcast %20 : tile<1x1xi64> -> tile<2x1xi64>
                        %22 = addi %21, %18 : tile<2x1xi64>
                        %23 = iota : tile<2xi64>
                        %24 = reshape %23 : tile<2xi64> -> tile<1x2xi64>
                        %25 = constant <i64: 0> : tile<i64>
                        %26 = reshape %25 : tile<i64> -> tile<1x1xi64>
                        %27 = broadcast %26 : tile<1x1xi64> -> tile<1x2xi64>
                        %28 = addi %27, %24 : tile<1x2xi64>
                        %29 = constant <i64: 2> : tile<i64>
                        %30 = reshape %29 : tile<i64> -> tile<1x1xi64>
                        %31 = broadcast %30 : tile<1x1xi64> -> tile<2x1xi64>
                        %32 = cmpi less_than %18, %31, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %33 = constant <i64: 0> : tile<i64>
                        %34 = constant <i64: 2> : tile<i64>
                        %35 = addi %33, %34 : tile<i64>
                        %36 = reshape %35 : tile<i64> -> tile<1x1xi64>
                        %37 = broadcast %36 : tile<1x1xi64> -> tile<2x1xi64>
                        %38 = cmpi less_than %22, %37, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %39 = andi %32, %38 : tile<2x1xi1>
                        %40 = constant <i64: 2> : tile<i64>
                        %41 = reshape %40 : tile<i64> -> tile<1x1xi64>
                        %42 = broadcast %41 : tile<1x1xi64> -> tile<1x2xi64>
                        %43 = cmpi less_than %24, %42, signed : tile<1x2xi64> -> tile<1x2xi1>
                        %44 = constant <i64: 0> : tile<i64>
                        %45 = constant <i64: 2> : tile<i64>
                        %46 = addi %44, %45 : tile<i64>
                        %47 = reshape %46 : tile<i64> -> tile<1x1xi64>
                        %48 = broadcast %47 : tile<1x1xi64> -> tile<1x2xi64>
                        %49 = cmpi less_than %28, %48, signed : tile<1x2xi64> -> tile<1x2xi1>
                        %50 = andi %43, %49 : tile<1x2xi1>
                        %51 = broadcast %39 : tile<2x1xi1> -> tile<2x2xi1>
                        %52 = broadcast %50 : tile<1x2xi1> -> tile<2x2xi1>
                        %53 = andi %51, %52 : tile<2x2xi1>
                        %54 = broadcast %22 : tile<2x1xi64> -> tile<2x2xi64>
                        %55 = exti %12 signed : tile<i32> -> tile<i64>
                        %56 = reshape %55 : tile<i64> -> tile<1x1xi64>
                        %57 = broadcast %56 : tile<1x1xi64> -> tile<2x2xi64>
                        %58 = cmpi less_than %54, %57, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                        %59 = constant <i64: 2> : tile<i64>
                        %60 = reshape %59 : tile<i64> -> tile<1x1xi64>
                        %61 = broadcast %60 : tile<1x1xi64> -> tile<2x2xi64>
                        %62 = muli %54, %61 : tile<2x2xi64>
                        %63 = broadcast %28 : tile<1x2xi64> -> tile<2x2xi64>
                        %64 = exti %14 signed : tile<i32> -> tile<i64>
                        %65 = reshape %64 : tile<i64> -> tile<1x1xi64>
                        %66 = broadcast %65 : tile<1x1xi64> -> tile<2x2xi64>
                        %67 = cmpi less_than %63, %66, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                        %68 = andi %58, %67 : tile<2x2xi1>
                        %69 = addi %62, %63 : tile<2x2xi64>
                        %70 = reshape %0 : tile<ptr<bf16>> -> tile<1x1xptr<bf16>>
                        %71 = broadcast %70 : tile<1x1xptr<bf16>> -> tile<2x2xptr<bf16>>
                        %72 = offset %71, %69 : tile<2x2xptr<bf16>>, tile<2x2xi64> -> tile<2x2xptr<bf16>>
                        %73 = andi %68, %53 : tile<2x2xi1>
                        %74 = constant <bf16: 0.0> : tile<bf16>
                        %75 = reshape %74 : tile<bf16> -> tile<1x1xbf16>
                        %76 = broadcast %75 : tile<1x1xbf16> -> tile<2x2xbf16>
                        %77, %78 = load_ptr_tko weak %72, %73, %76 token=%8 : \
                            tile<2x2xptr<bf16>>, tile<2x2xi1>, tile<2x2xbf16> -> tile<2x2xbf16>, token
                        %79 = join_tokens %8, %78 : token
                        %80 = iota : tile<2xi32>
                        %81 = reshape %80 : tile<2xi32> -> tile<2x1xi32>
                        %82 = iota : tile<2xi32>
                        %83 = reshape %82 : tile<2xi32> -> tile<1x2xi32>
                        %84 = constant <i32: 2> : tile<i32>
                        %85 = reshape %84 : tile<i32> -> tile<1x1xi32>
                        %86 = broadcast %85 : tile<1x1xi32> -> tile<2x1xi32>
                        %87 = cmpi less_than %81, %86, signed : tile<2x1xi32> -> tile<2x1xi1>
                        %88 = constant <i32: 2> : tile<i32>
                        %89 = reshape %88 : tile<i32> -> tile<1x1xi32>
                        %90 = broadcast %89 : tile<1x1xi32> -> tile<1x2xi32>
                        %91 = cmpi less_than %83, %90, signed : tile<1x2xi32> -> tile<1x2xi1>
                        %92 = broadcast %87 : tile<2x1xi1> -> tile<2x2xi1>
                        %93 = broadcast %91 : tile<1x2xi1> -> tile<2x2xi1>
                        %94 = andi %92, %93 : tile<2x2xi1>
                        %95 = ftof %77 : tile<2x2xbf16> -> tile<2x2xf32>
                        %96 = constant <f32: 0.0> : tile<f32>
                        %97 = reshape %96 : tile<f32> -> tile<1x1xf32>
                        %98 = broadcast %97 : tile<1x1xf32> -> tile<2x2xf32>
                        %99 = select %94, %95, %98 : tile<2x2xi1>, tile<2x2xf32>
                        %103 = reduce %99 dim=1 identities=[0] : tile<2x2xf32> -> tile<2xf32> {
                        ^bb0(%100: tile<f32>, %101: tile<f32>):
                          %102 = addf %100, %101 : tile<f32>
                          yield %102 : tile<f32>
                        }
                        %107 = reduce %103 dim=0 identities=[0] : tile<2xf32> -> tile<f32> {
                        ^bb0(%104: tile<f32>, %105: tile<f32>):
                          %106 = addf %104, %105 : tile<f32>
                          yield %106 : tile<f32>
                        }
                        %108 = ftof %107 : tile<f32> -> tile<bf16>
                        %109 = constant <i32: 0> : tile<i32>
                        %110 = reshape %108 : tile<bf16> -> tile<1xbf16>
                        %111 = make_partition_view %16 : partition_view<tile=(1), tensor_view<?xbf16, strides=[1]>>
                        %112 = store_view_tko weak %110, %111[%109] token = %79 : \
                            tile<1xbf16>, partition_view<tile=(1), tensor_view<?xbf16, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0, 1], ReductionKind::Sum));
            assert_eq!(array_fragment(operation, &[ArrayType::new_static(data_type, [2, 2])]).unwrap(), expected);
        }
        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum));
        assert_eq!(
            array_fragment(operation, &[ArrayType::new_static(DataType::I32, [2])]).unwrap(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %1 : tile<i32>
                    %8 = assume bounded<0, ?>, %7 : tile<i32>
                    %9 = assume div_by<2>, %8 : tile<i32>
                    %10 = assume bounded<0, ?>, %4 : tile<i32>
                    %11 = make_tensor_view %3, shape = [%10], strides = [1] : \
                        tile<i32> -> tensor_view<?xi32, strides=[1]>
                    %12 = iota : tile<2xi64>
                    %13 = constant <i64: 0> : tile<i64>
                    %14 = reshape %13 : tile<i64> -> tile<1xi64>
                    %15 = broadcast %14 : tile<1xi64> -> tile<2xi64>
                    %16 = addi %15, %12 : tile<2xi64>
                    %17 = constant <i64: 2> : tile<i64>
                    %18 = reshape %17 : tile<i64> -> tile<1xi64>
                    %19 = broadcast %18 : tile<1xi64> -> tile<2xi64>
                    %20 = cmpi less_than %12, %19, signed : tile<2xi64> -> tile<2xi1>
                    %21 = constant <i64: 0> : tile<i64>
                    %22 = constant <i64: 2> : tile<i64>
                    %23 = addi %21, %22 : tile<i64>
                    %24 = reshape %23 : tile<i64> -> tile<1xi64>
                    %25 = broadcast %24 : tile<1xi64> -> tile<2xi64>
                    %26 = cmpi less_than %16, %25, signed : tile<2xi64> -> tile<2xi1>
                    %27 = andi %20, %26 : tile<2xi1>
                    %28 = exti %9 signed : tile<i32> -> tile<i64>
                    %29 = reshape %28 : tile<i64> -> tile<1xi64>
                    %30 = broadcast %29 : tile<1xi64> -> tile<2xi64>
                    %31 = cmpi less_than %16, %30, unsigned : tile<2xi64> -> tile<2xi1>
                    %32 = reshape %0 : tile<ptr<i32>> -> tile<1xptr<i32>>
                    %33 = broadcast %32 : tile<1xptr<i32>> -> tile<2xptr<i32>>
                    %34 = offset %33, %16 : tile<2xptr<i32>>, tile<2xi64> -> tile<2xptr<i32>>
                    %35 = andi %31, %27 : tile<2xi1>
                    %36 = constant <i32: 0> : tile<i32>
                    %37 = reshape %36 : tile<i32> -> tile<1xi32>
                    %38 = broadcast %37 : tile<1xi32> -> tile<2xi32>
                    %39, %40 = load_ptr_tko weak %34, %35, %38 token=%6 : \
                        tile<2xptr<i32>>, tile<2xi1>, tile<2xi32> -> tile<2xi32>, token
                    %41 = join_tokens %6, %40 : token
                    %42 = iota : tile<2xi32>
                    %43 = constant <i32: 2> : tile<i32>
                    %44 = reshape %43 : tile<i32> -> tile<1xi32>
                    %45 = broadcast %44 : tile<1xi32> -> tile<2xi32>
                    %46 = cmpi less_than %42, %45, signed : tile<2xi32> -> tile<2xi1>
                    %47 = constant <i32: 0> : tile<i32>
                    %48 = reshape %47 : tile<i32> -> tile<1xi32>
                    %49 = broadcast %48 : tile<1xi32> -> tile<2xi32>
                    %50 = select %46, %39, %49 : tile<2xi1>, tile<2xi32>
                    %54 = reduce %50 dim=0 identities=[0] : tile<2xi32> -> tile<i32> {
                    ^bb0(%51: tile<i32>, %52: tile<i32>):
                      %53 = addi %51, %52 : tile<i32>
                      yield %53 : tile<i32>
                    }
                    %55 = constant <i32: 0> : tile<i32>
                    %56 = reshape %54 : tile<i32> -> tile<1xi32>
                    %57 = make_partition_view %11 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %58 = store_view_tko weak %56, %57[%55] token = %41 : \
                        tile<1xi32>, partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_array_dot_narrow_output() {
        let left_type = ArrayType::new_static(DataType::F16, [1, 2]);
        let right_type = ArrayType::new_static(DataType::F16, [2, 1]);
        let left = Array::from_elements(left_type.clone(), &[f16::from_f32(256.0); 2]).unwrap();
        let right = Array::from_elements(right_type.clone(), &[256.0, -256.0].map(f16::from_f32)).unwrap();
        let result = left.dot(&right, &DotDimensionNumbers::matmul()).unwrap();
        assert_eq!(result.logical_bytes(), 0u16.to_le_bytes());
        let operation = ArrayOperation::Dot(DotOperation::matmul());
        assert_eq!(
            array_fragment(operation, &[left_type, right_type]).unwrap(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f16>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<f16>>, %6: tile<i32>, %7: tile<i32>, %8: tile<i32>, %9: tile<i32>, \
                      %10: tile<ptr<f16>>, %11: tile<i32>, %12: tile<i32>, %13: tile<i32>, %14: tile<i32>) {
                    %15 = make_token : token
                    %16 = assume div_by<2>, %2 : tile<i32>
                    %17 = assume div_by<2>, %6 : tile<i32>
                    %18 = assume bounded<0, ?>, %1 : tile<i32>
                    %19 = assume bounded<0, ?>, %16 : tile<i32>
                    %20 = assume div_by<2>, %19 : tile<i32>
                    %21 = assume bounded<0, ?>, %17 : tile<i32>
                    %22 = assume div_by<2>, %21 : tile<i32>
                    %23 = assume bounded<0, ?>, %7 : tile<i32>
                    %24 = assume bounded<0, ?>, %11 : tile<i32>
                    %25 = assume bounded<0, ?>, %12 : tile<i32>
                    %26 = iota : tile<1xi64>
                    %27 = reshape %26 : tile<1xi64> -> tile<1x1xi64>
                    %28 = constant <i64: 0> : tile<i64>
                    %29 = reshape %28 : tile<i64> -> tile<1x1xi64>
                    %30 = addi %29, %27 : tile<1x1xi64>
                    %31 = iota : tile<2xi64>
                    %32 = reshape %31 : tile<2xi64> -> tile<1x2xi64>
                    %33 = constant <i64: 0> : tile<i64>
                    %34 = reshape %33 : tile<i64> -> tile<1x1xi64>
                    %35 = broadcast %34 : tile<1x1xi64> -> tile<1x2xi64>
                    %36 = addi %35, %32 : tile<1x2xi64>
                    %37 = constant <i64: 1> : tile<i64>
                    %38 = reshape %37 : tile<i64> -> tile<1x1xi64>
                    %39 = cmpi less_than %27, %38, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %40 = constant <i64: 0> : tile<i64>
                    %41 = constant <i64: 1> : tile<i64>
                    %42 = addi %40, %41 : tile<i64>
                    %43 = reshape %42 : tile<i64> -> tile<1x1xi64>
                    %44 = cmpi less_than %30, %43, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %45 = andi %39, %44 : tile<1x1xi1>
                    %46 = constant <i64: 2> : tile<i64>
                    %47 = reshape %46 : tile<i64> -> tile<1x1xi64>
                    %48 = broadcast %47 : tile<1x1xi64> -> tile<1x2xi64>
                    %49 = cmpi less_than %32, %48, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %50 = constant <i64: 0> : tile<i64>
                    %51 = constant <i64: 2> : tile<i64>
                    %52 = addi %50, %51 : tile<i64>
                    %53 = reshape %52 : tile<i64> -> tile<1x1xi64>
                    %54 = broadcast %53 : tile<1x1xi64> -> tile<1x2xi64>
                    %55 = cmpi less_than %36, %54, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %56 = andi %49, %55 : tile<1x2xi1>
                    %57 = broadcast %45 : tile<1x1xi1> -> tile<1x2xi1>
                    %58 = andi %57, %56 : tile<1x2xi1>
                    %59 = broadcast %30 : tile<1x1xi64> -> tile<1x2xi64>
                    %60 = exti %18 signed : tile<i32> -> tile<i64>
                    %61 = reshape %60 : tile<i64> -> tile<1x1xi64>
                    %62 = broadcast %61 : tile<1x1xi64> -> tile<1x2xi64>
                    %63 = cmpi less_than %59, %62, unsigned : tile<1x2xi64> -> tile<1x2xi1>
                    %64 = constant <i64: 2> : tile<i64>
                    %65 = reshape %64 : tile<i64> -> tile<1x1xi64>
                    %66 = broadcast %65 : tile<1x1xi64> -> tile<1x2xi64>
                    %67 = muli %59, %66 : tile<1x2xi64>
                    %68 = exti %20 signed : tile<i32> -> tile<i64>
                    %69 = reshape %68 : tile<i64> -> tile<1x1xi64>
                    %70 = broadcast %69 : tile<1x1xi64> -> tile<1x2xi64>
                    %71 = cmpi less_than %36, %70, unsigned : tile<1x2xi64> -> tile<1x2xi1>
                    %72 = andi %63, %71 : tile<1x2xi1>
                    %73 = addi %67, %36 : tile<1x2xi64>
                    %74 = reshape %0 : tile<ptr<f16>> -> tile<1x1xptr<f16>>
                    %75 = broadcast %74 : tile<1x1xptr<f16>> -> tile<1x2xptr<f16>>
                    %76 = offset %75, %73 : tile<1x2xptr<f16>>, tile<1x2xi64> -> tile<1x2xptr<f16>>
                    %77 = andi %72, %58 : tile<1x2xi1>
                    %78 = constant <f16: 0.0> : tile<f16>
                    %79 = reshape %78 : tile<f16> -> tile<1x1xf16>
                    %80 = broadcast %79 : tile<1x1xf16> -> tile<1x2xf16>
                    %81, %82 = load_ptr_tko weak %76, %77, %80 token=%15 : \
                        tile<1x2xptr<f16>>, tile<1x2xi1>, tile<1x2xf16> -> tile<1x2xf16>, token
                    %83 = join_tokens %15, %82 : token
                    %84 = iota : tile<2xi64>
                    %85 = reshape %84 : tile<2xi64> -> tile<2x1xi64>
                    %86 = constant <i64: 0> : tile<i64>
                    %87 = reshape %86 : tile<i64> -> tile<1x1xi64>
                    %88 = broadcast %87 : tile<1x1xi64> -> tile<2x1xi64>
                    %89 = addi %88, %85 : tile<2x1xi64>
                    %90 = iota : tile<1xi64>
                    %91 = reshape %90 : tile<1xi64> -> tile<1x1xi64>
                    %92 = constant <i64: 0> : tile<i64>
                    %93 = reshape %92 : tile<i64> -> tile<1x1xi64>
                    %94 = addi %93, %91 : tile<1x1xi64>
                    %95 = constant <i64: 2> : tile<i64>
                    %96 = reshape %95 : tile<i64> -> tile<1x1xi64>
                    %97 = broadcast %96 : tile<1x1xi64> -> tile<2x1xi64>
                    %98 = cmpi less_than %85, %97, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %99 = constant <i64: 0> : tile<i64>
                    %100 = constant <i64: 2> : tile<i64>
                    %101 = addi %99, %100 : tile<i64>
                    %102 = reshape %101 : tile<i64> -> tile<1x1xi64>
                    %103 = broadcast %102 : tile<1x1xi64> -> tile<2x1xi64>
                    %104 = cmpi less_than %89, %103, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %105 = andi %98, %104 : tile<2x1xi1>
                    %106 = constant <i64: 1> : tile<i64>
                    %107 = reshape %106 : tile<i64> -> tile<1x1xi64>
                    %108 = cmpi less_than %91, %107, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %109 = constant <i64: 0> : tile<i64>
                    %110 = constant <i64: 1> : tile<i64>
                    %111 = addi %109, %110 : tile<i64>
                    %112 = reshape %111 : tile<i64> -> tile<1x1xi64>
                    %113 = cmpi less_than %94, %112, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %114 = andi %108, %113 : tile<1x1xi1>
                    %115 = broadcast %114 : tile<1x1xi1> -> tile<2x1xi1>
                    %116 = andi %105, %115 : tile<2x1xi1>
                    %117 = exti %22 signed : tile<i32> -> tile<i64>
                    %118 = reshape %117 : tile<i64> -> tile<1x1xi64>
                    %119 = broadcast %118 : tile<1x1xi64> -> tile<2x1xi64>
                    %120 = cmpi less_than %89, %119, unsigned : tile<2x1xi64> -> tile<2x1xi1>
                    %121 = broadcast %94 : tile<1x1xi64> -> tile<2x1xi64>
                    %122 = exti %23 signed : tile<i32> -> tile<i64>
                    %123 = reshape %122 : tile<i64> -> tile<1x1xi64>
                    %124 = broadcast %123 : tile<1x1xi64> -> tile<2x1xi64>
                    %125 = cmpi less_than %121, %124, unsigned : tile<2x1xi64> -> tile<2x1xi1>
                    %126 = andi %120, %125 : tile<2x1xi1>
                    %127 = addi %89, %121 : tile<2x1xi64>
                    %128 = reshape %5 : tile<ptr<f16>> -> tile<1x1xptr<f16>>
                    %129 = broadcast %128 : tile<1x1xptr<f16>> -> tile<2x1xptr<f16>>
                    %130 = offset %129, %127 : tile<2x1xptr<f16>>, tile<2x1xi64> -> tile<2x1xptr<f16>>
                    %131 = andi %126, %116 : tile<2x1xi1>
                    %132 = constant <f16: 0.0> : tile<f16>
                    %133 = reshape %132 : tile<f16> -> tile<1x1xf16>
                    %134 = broadcast %133 : tile<1x1xf16> -> tile<2x1xf16>
                    %135, %136 = load_ptr_tko weak %130, %131, %134 token=%15 : \
                        tile<2x1xptr<f16>>, tile<2x1xi1>, tile<2x1xf16> -> tile<2x1xf16>, token
                    %137 = join_tokens %83, %136 : token
                    %138 = iota : tile<1xi32>
                    %139 = reshape %138 : tile<1xi32> -> tile<1x1xi32>
                    %140 = iota : tile<2xi32>
                    %141 = reshape %140 : tile<2xi32> -> tile<1x2xi32>
                    %142 = iota : tile<2xi32>
                    %143 = reshape %142 : tile<2xi32> -> tile<2x1xi32>
                    %144 = iota : tile<1xi32>
                    %145 = reshape %144 : tile<1xi32> -> tile<1x1xi32>
                    %146 = constant <i32: 1> : tile<i32>
                    %147 = reshape %146 : tile<i32> -> tile<1x1xi32>
                    %148 = cmpi less_than %139, %147, signed : tile<1x1xi32> -> tile<1x1xi1>
                    %149 = constant <i32: 2> : tile<i32>
                    %150 = reshape %149 : tile<i32> -> tile<1x1xi32>
                    %151 = broadcast %150 : tile<1x1xi32> -> tile<1x2xi32>
                    %152 = cmpi less_than %141, %151, signed : tile<1x2xi32> -> tile<1x2xi1>
                    %153 = broadcast %148 : tile<1x1xi1> -> tile<1x2xi1>
                    %154 = andi %153, %152 : tile<1x2xi1>
                    %155 = constant <f16: 0.0> : tile<f16>
                    %156 = reshape %155 : tile<f16> -> tile<1x1xf16>
                    %157 = broadcast %156 : tile<1x1xf16> -> tile<1x2xf16>
                    %158 = select %154, %81, %157 : tile<1x2xi1>, tile<1x2xf16>
                    %159 = constant <i32: 2> : tile<i32>
                    %160 = reshape %159 : tile<i32> -> tile<1x1xi32>
                    %161 = broadcast %160 : tile<1x1xi32> -> tile<2x1xi32>
                    %162 = cmpi less_than %143, %161, signed : tile<2x1xi32> -> tile<2x1xi1>
                    %163 = constant <i32: 1> : tile<i32>
                    %164 = reshape %163 : tile<i32> -> tile<1x1xi32>
                    %165 = cmpi less_than %145, %164, signed : tile<1x1xi32> -> tile<1x1xi1>
                    %166 = broadcast %165 : tile<1x1xi1> -> tile<2x1xi1>
                    %167 = andi %162, %166 : tile<2x1xi1>
                    %168 = constant <f16: 0.0> : tile<f16>
                    %169 = reshape %168 : tile<f16> -> tile<1x1xf16>
                    %170 = broadcast %169 : tile<1x1xf16> -> tile<2x1xf16>
                    %171 = select %167, %135, %170 : tile<2x1xi1>, tile<2x1xf16>
                    %172 = constant <f32: 0.0> : tile<1x1xf32>
                    %173 = mmaf %158, %171, %172 : tile<1x2xf16>, tile<2x1xf16>, tile<1x1xf32>
                    %174 = ftof %173 : tile<1x1xf32> -> tile<1x1xf16>
                    %175 = iota : tile<1xi64>
                    %176 = reshape %175 : tile<1xi64> -> tile<1x1xi64>
                    %177 = constant <i64: 0> : tile<i64>
                    %178 = reshape %177 : tile<i64> -> tile<1x1xi64>
                    %179 = addi %178, %176 : tile<1x1xi64>
                    %180 = iota : tile<1xi64>
                    %181 = reshape %180 : tile<1xi64> -> tile<1x1xi64>
                    %182 = constant <i64: 0> : tile<i64>
                    %183 = reshape %182 : tile<i64> -> tile<1x1xi64>
                    %184 = addi %183, %181 : tile<1x1xi64>
                    %185 = constant <i64: 1> : tile<i64>
                    %186 = reshape %185 : tile<i64> -> tile<1x1xi64>
                    %187 = cmpi less_than %176, %186, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %188 = constant <i64: 0> : tile<i64>
                    %189 = constant <i64: 1> : tile<i64>
                    %190 = addi %188, %189 : tile<i64>
                    %191 = reshape %190 : tile<i64> -> tile<1x1xi64>
                    %192 = cmpi less_than %179, %191, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %193 = andi %187, %192 : tile<1x1xi1>
                    %194 = constant <i64: 1> : tile<i64>
                    %195 = reshape %194 : tile<i64> -> tile<1x1xi64>
                    %196 = cmpi less_than %181, %195, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %197 = constant <i64: 0> : tile<i64>
                    %198 = constant <i64: 1> : tile<i64>
                    %199 = addi %197, %198 : tile<i64>
                    %200 = reshape %199 : tile<i64> -> tile<1x1xi64>
                    %201 = cmpi less_than %184, %200, signed : tile<1x1xi64> -> tile<1x1xi1>
                    %202 = andi %196, %201 : tile<1x1xi1>
                    %203 = andi %193, %202 : tile<1x1xi1>
                    %204 = exti %24 signed : tile<i32> -> tile<i64>
                    %205 = reshape %204 : tile<i64> -> tile<1x1xi64>
                    %206 = cmpi less_than %179, %205, unsigned : tile<1x1xi64> -> tile<1x1xi1>
                    %207 = exti %25 signed : tile<i32> -> tile<i64>
                    %208 = reshape %207 : tile<i64> -> tile<1x1xi64>
                    %209 = cmpi less_than %184, %208, unsigned : tile<1x1xi64> -> tile<1x1xi1>
                    %210 = andi %206, %209 : tile<1x1xi1>
                    %211 = addi %179, %184 : tile<1x1xi64>
                    %212 = reshape %10 : tile<ptr<f16>> -> tile<1x1xptr<f16>>
                    %213 = offset %212, %211 : tile<1x1xptr<f16>>, tile<1x1xi64> -> tile<1x1xptr<f16>>
                    %214 = andi %210, %203 : tile<1x1xi1>
                    %215 = store_ptr_tko weak %213, %174, %214 token=%137 : \
                        tile<1x1xptr<f16>>, tile<1x1xf16>, tile<1x1xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_array_dot_rejections() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        let inputs = [matrix.clone(), matrix.clone()];
        let scaled = ScaledDotOperation::new(DotDimensionNumbers::matmul(), DataType::F32, false, false);
        let reason = "canonical low-precision byte storage and scaled-dot rounding are not interchangeable with packed \
                      cuTile mma_scaled";
        assert!(matches!(
            array_fragment(ArrayOperation::ScaledDot(scaled), &inputs),
            Err(Error::Unsupported { operation: "scaled_dot", reason: actual }) if actual == reason,
        ));
        let wider = DotOperation::matmul().with_accumulation_type(DataType::F64);
        assert!(matches!(
            array_fragment(ArrayOperation::Dot(wider), &inputs),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "unsupported cuTile MMA accumulation type",
        ));

        let mesh = LogicalMesh::new(vec![]).unwrap();
        let placement = Sharding::replicated(mesh, 2);
        let sharded = matrix.with_sharding(placement.clone()).unwrap();
        let requested = ArrayOperation::Dot(DotOperation::matmul().with_output_sharding(placement));
        let types = [sharded.clone(), sharded];
        let output = requested.infer_output_types(&types, &[]).unwrap().remove(0);

        // A kernel parameter cannot have a sharding, so the array lowering receives the operation directly.
        assert!(fragment_definition(&requested, &types, &output).is_none());
        let input = Expression::dimension(0);
        assert!(matches!(
            empty_lowering(10).array(&requested, &[&input, &input], &types, &output),
            Err(Error::Unsupported { operation: "dot", reason }) if reason == "output shardings are unsupported",
        ));

        let vector = ArrayType::new_static(DataType::F32, [2]);
        let inner = DotOperation::new(DotDimensionNumbers::inner_product());
        assert!(matches!(
            array_fragment(ArrayOperation::Dot(inner), &[vector.clone(), vector]),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));
    }

    #[test]
    fn test_lowering_array_bitcast() {
        let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U32, true));
        assert_eq!(
            array_fragment(operation, &[ArrayType::scalar(DataType::F32)]).unwrap(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = make_tensor_view %0, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %9 = assume bounded<0, ?>, %4 : tile<i32>
                    %10 = make_tensor_view %3, shape = [%9], strides = [1] : \
                        tile<i32> -> tensor_view<?xi32, strides=[1]>
                    %11 = constant <i32: 0> : tile<i32>
                    %12 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %13, %14 = load_view_tko weak %12[%11] token = %6 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %15 = join_tokens %6, %14 : token
                    %16 = reshape %13 : tile<1xf32> -> tile<f32>
                    %17 = bitcast %16 : tile<f32> -> tile<i32>
                    %18 = constant <i32: 0> : tile<i32>
                    %19 = reshape %17 : tile<i32> -> tile<1xi32>
                    %20 = make_partition_view %10 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %21 = store_view_tko weak %19, %20[%18] token = %15 : \
                        tile<1xi32>, partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_array_transpose_then_reshape() {
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 2]);
        let output = ArrayType::new_static(DataType::F32, [4]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(matrix_type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(output.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let input = references[0].read()?;
            let transpose = ArrayOperation::Transpose(TransposeOperation::new(vec![1, 0]));
            let transposed = input.context().bind(transpose, vec![], std::slice::from_ref(&input))?.remove(0);
            let reshape =
                ArrayOperation::Reshape(ReshapeOperation::new(matrix_type.shape().clone(), output.shape().clone()));
            let reshaped = transposed.context().bind(reshape, vec![], std::slice::from_ref(&transposed))?.remove(0);
            references[1].write(&reshaped)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition, 1).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>) {
                    %8 = make_token : token
                    %9 = assume div_by<2>, %1 : tile<i32>
                    %10 = assume div_by<2>, %2 : tile<i32>
                    %11 = assume div_by<4>, %6 : tile<i32>
                    %12 = assume bounded<0, ?>, %9 : tile<i32>
                    %13 = assume div_by<2>, %12 : tile<i32>
                    %14 = assume bounded<0, ?>, %10 : tile<i32>
                    %15 = assume div_by<2>, %14 : tile<i32>
                    %16 = assume bounded<0, ?>, %11 : tile<i32>
                    %17 = assume div_by<4>, %16 : tile<i32>
                    %18 = iota : tile<2xi64>
                    %19 = reshape %18 : tile<2xi64> -> tile<2x1xi64>
                    %20 = constant <i64: 0> : tile<i64>
                    %21 = reshape %20 : tile<i64> -> tile<1x1xi64>
                    %22 = broadcast %21 : tile<1x1xi64> -> tile<2x1xi64>
                    %23 = addi %22, %19 : tile<2x1xi64>
                    %24 = iota : tile<2xi64>
                    %25 = reshape %24 : tile<2xi64> -> tile<1x2xi64>
                    %26 = constant <i64: 0> : tile<i64>
                    %27 = reshape %26 : tile<i64> -> tile<1x1xi64>
                    %28 = broadcast %27 : tile<1x1xi64> -> tile<1x2xi64>
                    %29 = addi %28, %25 : tile<1x2xi64>
                    %30 = constant <i64: 2> : tile<i64>
                    %31 = reshape %30 : tile<i64> -> tile<1x1xi64>
                    %32 = broadcast %31 : tile<1x1xi64> -> tile<2x1xi64>
                    %33 = cmpi less_than %19, %32, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %34 = constant <i64: 0> : tile<i64>
                    %35 = constant <i64: 2> : tile<i64>
                    %36 = addi %34, %35 : tile<i64>
                    %37 = reshape %36 : tile<i64> -> tile<1x1xi64>
                    %38 = broadcast %37 : tile<1x1xi64> -> tile<2x1xi64>
                    %39 = cmpi less_than %23, %38, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %40 = andi %33, %39 : tile<2x1xi1>
                    %41 = constant <i64: 2> : tile<i64>
                    %42 = reshape %41 : tile<i64> -> tile<1x1xi64>
                    %43 = broadcast %42 : tile<1x1xi64> -> tile<1x2xi64>
                    %44 = cmpi less_than %25, %43, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %45 = constant <i64: 0> : tile<i64>
                    %46 = constant <i64: 2> : tile<i64>
                    %47 = addi %45, %46 : tile<i64>
                    %48 = reshape %47 : tile<i64> -> tile<1x1xi64>
                    %49 = broadcast %48 : tile<1x1xi64> -> tile<1x2xi64>
                    %50 = cmpi less_than %29, %49, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %51 = andi %44, %50 : tile<1x2xi1>
                    %52 = broadcast %40 : tile<2x1xi1> -> tile<2x2xi1>
                    %53 = broadcast %51 : tile<1x2xi1> -> tile<2x2xi1>
                    %54 = andi %52, %53 : tile<2x2xi1>
                    %55 = broadcast %23 : tile<2x1xi64> -> tile<2x2xi64>
                    %56 = exti %13 signed : tile<i32> -> tile<i64>
                    %57 = reshape %56 : tile<i64> -> tile<1x1xi64>
                    %58 = broadcast %57 : tile<1x1xi64> -> tile<2x2xi64>
                    %59 = cmpi less_than %55, %58, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %60 = constant <i64: 2> : tile<i64>
                    %61 = reshape %60 : tile<i64> -> tile<1x1xi64>
                    %62 = broadcast %61 : tile<1x1xi64> -> tile<2x2xi64>
                    %63 = muli %55, %62 : tile<2x2xi64>
                    %64 = broadcast %29 : tile<1x2xi64> -> tile<2x2xi64>
                    %65 = exti %15 signed : tile<i32> -> tile<i64>
                    %66 = reshape %65 : tile<i64> -> tile<1x1xi64>
                    %67 = broadcast %66 : tile<1x1xi64> -> tile<2x2xi64>
                    %68 = cmpi less_than %64, %67, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %69 = andi %59, %68 : tile<2x2xi1>
                    %70 = addi %63, %64 : tile<2x2xi64>
                    %71 = reshape %0 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %72 = broadcast %71 : tile<1x1xptr<f32>> -> tile<2x2xptr<f32>>
                    %73 = offset %72, %70 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                    %74 = andi %69, %54 : tile<2x2xi1>
                    %75 = constant <f32: 0.0> : tile<f32>
                    %76 = reshape %75 : tile<f32> -> tile<1x1xf32>
                    %77 = broadcast %76 : tile<1x1xf32> -> tile<2x2xf32>
                    %78, %79 = load_ptr_tko weak %73, %74, %77 token=%8 : \
                        tile<2x2xptr<f32>>, tile<2x2xi1>, tile<2x2xf32> -> tile<2x2xf32>, token
                    %80 = join_tokens %8, %79 : token
                    %81 = permute %78 [1, 0] : tile<2x2xf32> -> tile<2x2xf32>
                    %82 = reshape %81 : tile<2x2xf32> -> tile<4xf32>
                    %83 = iota : tile<4xi64>
                    %84 = constant <i64: 0> : tile<i64>
                    %85 = reshape %84 : tile<i64> -> tile<1xi64>
                    %86 = broadcast %85 : tile<1xi64> -> tile<4xi64>
                    %87 = addi %86, %83 : tile<4xi64>
                    %88 = constant <i64: 4> : tile<i64>
                    %89 = reshape %88 : tile<i64> -> tile<1xi64>
                    %90 = broadcast %89 : tile<1xi64> -> tile<4xi64>
                    %91 = cmpi less_than %83, %90, signed : tile<4xi64> -> tile<4xi1>
                    %92 = constant <i64: 0> : tile<i64>
                    %93 = constant <i64: 4> : tile<i64>
                    %94 = addi %92, %93 : tile<i64>
                    %95 = reshape %94 : tile<i64> -> tile<1xi64>
                    %96 = broadcast %95 : tile<1xi64> -> tile<4xi64>
                    %97 = cmpi less_than %87, %96, signed : tile<4xi64> -> tile<4xi1>
                    %98 = andi %91, %97 : tile<4xi1>
                    %99 = exti %17 signed : tile<i32> -> tile<i64>
                    %100 = reshape %99 : tile<i64> -> tile<1xi64>
                    %101 = broadcast %100 : tile<1xi64> -> tile<4xi64>
                    %102 = cmpi less_than %87, %101, unsigned : tile<4xi64> -> tile<4xi1>
                    %103 = reshape %5 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %104 = broadcast %103 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %105 = offset %104, %87 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %106 = andi %102, %98 : tile<4xi1>
                    %107 = store_ptr_tko weak %105, %82, %106 token=%80 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_array_fill_like() {
        // Floating literals are the bitcasts of integer constants, which preserves signs and NaN payloads exactly.
        for (value, shape, expected) in [
            (
                Array::scalar(2.5f32).unwrap(),
                vec![2, 3],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                          %4: tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>, %8: tile<i32>, \
                          %9: tile<i32>) {
                        %10 = make_token : token
                        %11 = assume div_by<2>, %6 : tile<i32>
                        %12 = assume bounded<0, ?>, %11 : tile<i32>
                        %13 = assume div_by<2>, %12 : tile<i32>
                        %14 = assume bounded<0, ?>, %7 : tile<i32>
                        %15 = constant <i32: 1075838976> : tile<i32>
                        %16 = bitcast %15 : tile<i32> -> tile<f32>
                        %17 = reshape %16 : tile<f32> -> tile<1x1xf32>
                        %18 = broadcast %17 : tile<1x1xf32> -> tile<2x4xf32>
                        %19 = iota : tile<2xi64>
                        %20 = reshape %19 : tile<2xi64> -> tile<2x1xi64>
                        %21 = constant <i64: 0> : tile<i64>
                        %22 = reshape %21 : tile<i64> -> tile<1x1xi64>
                        %23 = broadcast %22 : tile<1x1xi64> -> tile<2x1xi64>
                        %24 = addi %23, %20 : tile<2x1xi64>
                        %25 = iota : tile<4xi64>
                        %26 = reshape %25 : tile<4xi64> -> tile<1x4xi64>
                        %27 = constant <i64: 0> : tile<i64>
                        %28 = reshape %27 : tile<i64> -> tile<1x1xi64>
                        %29 = broadcast %28 : tile<1x1xi64> -> tile<1x4xi64>
                        %30 = addi %29, %26 : tile<1x4xi64>
                        %31 = constant <i64: 2> : tile<i64>
                        %32 = reshape %31 : tile<i64> -> tile<1x1xi64>
                        %33 = broadcast %32 : tile<1x1xi64> -> tile<2x1xi64>
                        %34 = cmpi less_than %20, %33, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %35 = constant <i64: 0> : tile<i64>
                        %36 = constant <i64: 2> : tile<i64>
                        %37 = addi %35, %36 : tile<i64>
                        %38 = reshape %37 : tile<i64> -> tile<1x1xi64>
                        %39 = broadcast %38 : tile<1x1xi64> -> tile<2x1xi64>
                        %40 = cmpi less_than %24, %39, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %41 = andi %34, %40 : tile<2x1xi1>
                        %42 = constant <i64: 3> : tile<i64>
                        %43 = reshape %42 : tile<i64> -> tile<1x1xi64>
                        %44 = broadcast %43 : tile<1x1xi64> -> tile<1x4xi64>
                        %45 = cmpi less_than %26, %44, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %46 = constant <i64: 0> : tile<i64>
                        %47 = constant <i64: 3> : tile<i64>
                        %48 = addi %46, %47 : tile<i64>
                        %49 = reshape %48 : tile<i64> -> tile<1x1xi64>
                        %50 = broadcast %49 : tile<1x1xi64> -> tile<1x4xi64>
                        %51 = cmpi less_than %30, %50, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %52 = andi %45, %51 : tile<1x4xi1>
                        %53 = broadcast %41 : tile<2x1xi1> -> tile<2x4xi1>
                        %54 = broadcast %52 : tile<1x4xi1> -> tile<2x4xi1>
                        %55 = andi %53, %54 : tile<2x4xi1>
                        %56 = broadcast %24 : tile<2x1xi64> -> tile<2x4xi64>
                        %57 = exti %13 signed : tile<i32> -> tile<i64>
                        %58 = reshape %57 : tile<i64> -> tile<1x1xi64>
                        %59 = broadcast %58 : tile<1x1xi64> -> tile<2x4xi64>
                        %60 = cmpi less_than %56, %59, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                        %61 = constant <i64: 3> : tile<i64>
                        %62 = reshape %61 : tile<i64> -> tile<1x1xi64>
                        %63 = broadcast %62 : tile<1x1xi64> -> tile<2x4xi64>
                        %64 = muli %56, %63 : tile<2x4xi64>
                        %65 = broadcast %30 : tile<1x4xi64> -> tile<2x4xi64>
                        %66 = exti %14 signed : tile<i32> -> tile<i64>
                        %67 = reshape %66 : tile<i64> -> tile<1x1xi64>
                        %68 = broadcast %67 : tile<1x1xi64> -> tile<2x4xi64>
                        %69 = cmpi less_than %65, %68, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                        %70 = andi %60, %69 : tile<2x4xi1>
                        %71 = addi %64, %65 : tile<2x4xi64>
                        %72 = reshape %5 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                        %73 = broadcast %72 : tile<1x1xptr<f32>> -> tile<2x4xptr<f32>>
                        %74 = offset %73, %71 : tile<2x4xptr<f32>>, tile<2x4xi64> -> tile<2x4xptr<f32>>
                        %75 = andi %70, %55 : tile<2x4xi1>
                        %76 = store_ptr_tko weak %74, %18, %75 token=%10 : \
                            tile<2x4xptr<f32>>, tile<2x4xf32>, tile<2x4xi1> -> token
                        return
                      }
                    }
                "},
            ),
            (
                Array::scalar(f32::from_bits(0xffc0_0001)).unwrap(),
                vec![2, 3],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                          %4: tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>, %8: tile<i32>, \
                          %9: tile<i32>) {
                        %10 = make_token : token
                        %11 = assume div_by<2>, %6 : tile<i32>
                        %12 = assume bounded<0, ?>, %11 : tile<i32>
                        %13 = assume div_by<2>, %12 : tile<i32>
                        %14 = assume bounded<0, ?>, %7 : tile<i32>
                        %15 = constant <i32: -4194303> : tile<i32>
                        %16 = bitcast %15 : tile<i32> -> tile<f32>
                        %17 = reshape %16 : tile<f32> -> tile<1x1xf32>
                        %18 = broadcast %17 : tile<1x1xf32> -> tile<2x4xf32>
                        %19 = iota : tile<2xi64>
                        %20 = reshape %19 : tile<2xi64> -> tile<2x1xi64>
                        %21 = constant <i64: 0> : tile<i64>
                        %22 = reshape %21 : tile<i64> -> tile<1x1xi64>
                        %23 = broadcast %22 : tile<1x1xi64> -> tile<2x1xi64>
                        %24 = addi %23, %20 : tile<2x1xi64>
                        %25 = iota : tile<4xi64>
                        %26 = reshape %25 : tile<4xi64> -> tile<1x4xi64>
                        %27 = constant <i64: 0> : tile<i64>
                        %28 = reshape %27 : tile<i64> -> tile<1x1xi64>
                        %29 = broadcast %28 : tile<1x1xi64> -> tile<1x4xi64>
                        %30 = addi %29, %26 : tile<1x4xi64>
                        %31 = constant <i64: 2> : tile<i64>
                        %32 = reshape %31 : tile<i64> -> tile<1x1xi64>
                        %33 = broadcast %32 : tile<1x1xi64> -> tile<2x1xi64>
                        %34 = cmpi less_than %20, %33, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %35 = constant <i64: 0> : tile<i64>
                        %36 = constant <i64: 2> : tile<i64>
                        %37 = addi %35, %36 : tile<i64>
                        %38 = reshape %37 : tile<i64> -> tile<1x1xi64>
                        %39 = broadcast %38 : tile<1x1xi64> -> tile<2x1xi64>
                        %40 = cmpi less_than %24, %39, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %41 = andi %34, %40 : tile<2x1xi1>
                        %42 = constant <i64: 3> : tile<i64>
                        %43 = reshape %42 : tile<i64> -> tile<1x1xi64>
                        %44 = broadcast %43 : tile<1x1xi64> -> tile<1x4xi64>
                        %45 = cmpi less_than %26, %44, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %46 = constant <i64: 0> : tile<i64>
                        %47 = constant <i64: 3> : tile<i64>
                        %48 = addi %46, %47 : tile<i64>
                        %49 = reshape %48 : tile<i64> -> tile<1x1xi64>
                        %50 = broadcast %49 : tile<1x1xi64> -> tile<1x4xi64>
                        %51 = cmpi less_than %30, %50, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %52 = andi %45, %51 : tile<1x4xi1>
                        %53 = broadcast %41 : tile<2x1xi1> -> tile<2x4xi1>
                        %54 = broadcast %52 : tile<1x4xi1> -> tile<2x4xi1>
                        %55 = andi %53, %54 : tile<2x4xi1>
                        %56 = broadcast %24 : tile<2x1xi64> -> tile<2x4xi64>
                        %57 = exti %13 signed : tile<i32> -> tile<i64>
                        %58 = reshape %57 : tile<i64> -> tile<1x1xi64>
                        %59 = broadcast %58 : tile<1x1xi64> -> tile<2x4xi64>
                        %60 = cmpi less_than %56, %59, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                        %61 = constant <i64: 3> : tile<i64>
                        %62 = reshape %61 : tile<i64> -> tile<1x1xi64>
                        %63 = broadcast %62 : tile<1x1xi64> -> tile<2x4xi64>
                        %64 = muli %56, %63 : tile<2x4xi64>
                        %65 = broadcast %30 : tile<1x4xi64> -> tile<2x4xi64>
                        %66 = exti %14 signed : tile<i32> -> tile<i64>
                        %67 = reshape %66 : tile<i64> -> tile<1x1xi64>
                        %68 = broadcast %67 : tile<1x1xi64> -> tile<2x4xi64>
                        %69 = cmpi less_than %65, %68, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                        %70 = andi %60, %69 : tile<2x4xi1>
                        %71 = addi %64, %65 : tile<2x4xi64>
                        %72 = reshape %5 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                        %73 = broadcast %72 : tile<1x1xptr<f32>> -> tile<2x4xptr<f32>>
                        %74 = offset %73, %71 : tile<2x4xptr<f32>>, tile<2x4xi64> -> tile<2x4xptr<f32>>
                        %75 = andi %70, %55 : tile<2x4xi1>
                        %76 = store_ptr_tko weak %74, %18, %75 token=%10 : \
                            tile<2x4xptr<f32>>, tile<2x4xf32>, tile<2x4xi1> -> token
                        return
                      }
                    }
                "},
            ),
            (
                Array::scalar(-7i64).unwrap(),
                vec![3],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i64>>, \
                          %4: tile<i32>, %5: tile<i32>) {
                        %6 = make_token : token
                        %7 = assume bounded<0, ?>, %4 : tile<i32>
                        %8 = constant <i64: -7> : tile<i64>
                        %9 = reshape %8 : tile<i64> -> tile<1xi64>
                        %10 = broadcast %9 : tile<1xi64> -> tile<4xi64>
                        %11 = iota : tile<4xi64>
                        %12 = constant <i64: 0> : tile<i64>
                        %13 = reshape %12 : tile<i64> -> tile<1xi64>
                        %14 = broadcast %13 : tile<1xi64> -> tile<4xi64>
                        %15 = addi %14, %11 : tile<4xi64>
                        %16 = constant <i64: 3> : tile<i64>
                        %17 = reshape %16 : tile<i64> -> tile<1xi64>
                        %18 = broadcast %17 : tile<1xi64> -> tile<4xi64>
                        %19 = cmpi less_than %11, %18, signed : tile<4xi64> -> tile<4xi1>
                        %20 = constant <i64: 0> : tile<i64>
                        %21 = constant <i64: 3> : tile<i64>
                        %22 = addi %20, %21 : tile<i64>
                        %23 = reshape %22 : tile<i64> -> tile<1xi64>
                        %24 = broadcast %23 : tile<1xi64> -> tile<4xi64>
                        %25 = cmpi less_than %15, %24, signed : tile<4xi64> -> tile<4xi1>
                        %26 = andi %19, %25 : tile<4xi1>
                        %27 = exti %7 signed : tile<i32> -> tile<i64>
                        %28 = reshape %27 : tile<i64> -> tile<1xi64>
                        %29 = broadcast %28 : tile<1xi64> -> tile<4xi64>
                        %30 = cmpi less_than %15, %29, unsigned : tile<4xi64> -> tile<4xi1>
                        %31 = reshape %3 : tile<ptr<i64>> -> tile<1xptr<i64>>
                        %32 = broadcast %31 : tile<1xptr<i64>> -> tile<4xptr<i64>>
                        %33 = offset %32, %15 : tile<4xptr<i64>>, tile<4xi64> -> tile<4xptr<i64>>
                        %34 = andi %30, %26 : tile<4xi1>
                        %35 = store_ptr_tko weak %33, %10, %34 token=%6 : \
                            tile<4xptr<i64>>, tile<4xi64>, tile<4xi1> -> token
                        return
                      }
                    }
                "},
            ),
            (
                Array::scalar(true).unwrap(),
                vec![],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, \
                          %4: tile<i32>, %5: tile<i32>) {
                        %6 = make_token : token
                        %7 = assume bounded<0, ?>, %4 : tile<i32>
                        %8 = make_tensor_view %3, shape = [%7], strides = [1] : \
                            tile<i32> -> tensor_view<?xi1, strides=[1]>
                        %9 = constant <i1: 1> : tile<i1>
                        %10 = constant <i32: 0> : tile<i32>
                        %11 = reshape %9 : tile<i1> -> tile<1xi1>
                        %12 = make_partition_view %8 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                        %13 = store_view_tko weak %11, %12[%10] token = %6 : \
                            tile<1xi1>, partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            let r#type = ArrayType::new_static(value.r#type().data_type(), shape);
            let operation = ArrayOperation::FillLike(FillLikeOperation::new(value).unwrap());
            assert_eq!(array_fragment(operation, &[r#type]).unwrap(), expected);
        }
    }

    #[test]
    fn test_lowering_array_iota() {
        let output = ArrayType::new_static(DataType::I32, [2, 3]);
        let iota = ArrayOperation::Iota(IotaOperation::new(output, 1).unwrap());
        assert_eq!(
            array_fragment(iota, &[]).unwrap(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>) {
                    %5 = make_token : token
                    %6 = assume div_by<2>, %1 : tile<i32>
                    %7 = assume bounded<0, ?>, %6 : tile<i32>
                    %8 = assume div_by<2>, %7 : tile<i32>
                    %9 = assume bounded<0, ?>, %2 : tile<i32>
                    %10 = iota : tile<4xi64>
                    %11 = reshape %10 : tile<4xi64> -> tile<1x4xi64>
                    %12 = broadcast %11 : tile<1x4xi64> -> tile<2x4xi64>
                    %13 = trunci %12 : tile<2x4xi64> -> tile<2x4xi32>
                    %14 = iota : tile<2xi64>
                    %15 = reshape %14 : tile<2xi64> -> tile<2x1xi64>
                    %16 = constant <i64: 0> : tile<i64>
                    %17 = reshape %16 : tile<i64> -> tile<1x1xi64>
                    %18 = broadcast %17 : tile<1x1xi64> -> tile<2x1xi64>
                    %19 = addi %18, %15 : tile<2x1xi64>
                    %20 = iota : tile<4xi64>
                    %21 = reshape %20 : tile<4xi64> -> tile<1x4xi64>
                    %22 = constant <i64: 0> : tile<i64>
                    %23 = reshape %22 : tile<i64> -> tile<1x1xi64>
                    %24 = broadcast %23 : tile<1x1xi64> -> tile<1x4xi64>
                    %25 = addi %24, %21 : tile<1x4xi64>
                    %26 = constant <i64: 2> : tile<i64>
                    %27 = reshape %26 : tile<i64> -> tile<1x1xi64>
                    %28 = broadcast %27 : tile<1x1xi64> -> tile<2x1xi64>
                    %29 = cmpi less_than %15, %28, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %30 = constant <i64: 0> : tile<i64>
                    %31 = constant <i64: 2> : tile<i64>
                    %32 = addi %30, %31 : tile<i64>
                    %33 = reshape %32 : tile<i64> -> tile<1x1xi64>
                    %34 = broadcast %33 : tile<1x1xi64> -> tile<2x1xi64>
                    %35 = cmpi less_than %19, %34, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %36 = andi %29, %35 : tile<2x1xi1>
                    %37 = constant <i64: 3> : tile<i64>
                    %38 = reshape %37 : tile<i64> -> tile<1x1xi64>
                    %39 = broadcast %38 : tile<1x1xi64> -> tile<1x4xi64>
                    %40 = cmpi less_than %21, %39, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %41 = constant <i64: 0> : tile<i64>
                    %42 = constant <i64: 3> : tile<i64>
                    %43 = addi %41, %42 : tile<i64>
                    %44 = reshape %43 : tile<i64> -> tile<1x1xi64>
                    %45 = broadcast %44 : tile<1x1xi64> -> tile<1x4xi64>
                    %46 = cmpi less_than %25, %45, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %47 = andi %40, %46 : tile<1x4xi1>
                    %48 = broadcast %36 : tile<2x1xi1> -> tile<2x4xi1>
                    %49 = broadcast %47 : tile<1x4xi1> -> tile<2x4xi1>
                    %50 = andi %48, %49 : tile<2x4xi1>
                    %51 = broadcast %19 : tile<2x1xi64> -> tile<2x4xi64>
                    %52 = exti %8 signed : tile<i32> -> tile<i64>
                    %53 = reshape %52 : tile<i64> -> tile<1x1xi64>
                    %54 = broadcast %53 : tile<1x1xi64> -> tile<2x4xi64>
                    %55 = cmpi less_than %51, %54, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                    %56 = constant <i64: 3> : tile<i64>
                    %57 = reshape %56 : tile<i64> -> tile<1x1xi64>
                    %58 = broadcast %57 : tile<1x1xi64> -> tile<2x4xi64>
                    %59 = muli %51, %58 : tile<2x4xi64>
                    %60 = broadcast %25 : tile<1x4xi64> -> tile<2x4xi64>
                    %61 = exti %9 signed : tile<i32> -> tile<i64>
                    %62 = reshape %61 : tile<i64> -> tile<1x1xi64>
                    %63 = broadcast %62 : tile<1x1xi64> -> tile<2x4xi64>
                    %64 = cmpi less_than %60, %63, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                    %65 = andi %55, %64 : tile<2x4xi1>
                    %66 = addi %59, %60 : tile<2x4xi64>
                    %67 = reshape %0 : tile<ptr<i32>> -> tile<1x1xptr<i32>>
                    %68 = broadcast %67 : tile<1x1xptr<i32>> -> tile<2x4xptr<i32>>
                    %69 = offset %68, %66 : tile<2x4xptr<i32>>, tile<2x4xi64> -> tile<2x4xptr<i32>>
                    %70 = andi %65, %50 : tile<2x4xi1>
                    %71 = store_ptr_tko weak %69, %13, %70 token=%5 : \
                        tile<2x4xptr<i32>>, tile<2x4xi32>, tile<2x4xi1> -> token
                    return
                  }
                }
            "},
        );
        let exemplar = ArrayType::new_static(DataType::Boolean, [2, 3, 5]);
        let iota_like = ArrayOperation::IotaLike(IotaLikeOperation::new(1, DataType::F32).unwrap());
        assert_eq!(
            array_fragment(iota_like, &[exemplar]).unwrap(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<i32>, %7: tile<ptr<f32>>, %8: tile<i32>, %9: tile<i32>, \
                      %10: tile<i32>, %11: tile<i32>, %12: tile<i32>, %13: tile<i32>) {
                    %14 = make_token : token
                    %15 = assume div_by<2>, %8 : tile<i32>
                    %16 = assume bounded<0, ?>, %15 : tile<i32>
                    %17 = assume div_by<2>, %16 : tile<i32>
                    %18 = assume bounded<0, ?>, %9 : tile<i32>
                    %19 = assume bounded<0, ?>, %10 : tile<i32>
                    %20 = iota : tile<4xi64>
                    %21 = reshape %20 : tile<4xi64> -> tile<1x4x1xi64>
                    %22 = broadcast %21 : tile<1x4x1xi64> -> tile<2x4x8xi64>
                    %23 = itof %22 signed : tile<2x4x8xi64> -> tile<2x4x8xf32>
                    %24 = iota : tile<2xi64>
                    %25 = reshape %24 : tile<2xi64> -> tile<2x1x1xi64>
                    %26 = constant <i64: 0> : tile<i64>
                    %27 = reshape %26 : tile<i64> -> tile<1x1x1xi64>
                    %28 = broadcast %27 : tile<1x1x1xi64> -> tile<2x1x1xi64>
                    %29 = addi %28, %25 : tile<2x1x1xi64>
                    %30 = iota : tile<4xi64>
                    %31 = reshape %30 : tile<4xi64> -> tile<1x4x1xi64>
                    %32 = constant <i64: 0> : tile<i64>
                    %33 = reshape %32 : tile<i64> -> tile<1x1x1xi64>
                    %34 = broadcast %33 : tile<1x1x1xi64> -> tile<1x4x1xi64>
                    %35 = addi %34, %31 : tile<1x4x1xi64>
                    %36 = iota : tile<8xi64>
                    %37 = reshape %36 : tile<8xi64> -> tile<1x1x8xi64>
                    %38 = constant <i64: 0> : tile<i64>
                    %39 = reshape %38 : tile<i64> -> tile<1x1x1xi64>
                    %40 = broadcast %39 : tile<1x1x1xi64> -> tile<1x1x8xi64>
                    %41 = addi %40, %37 : tile<1x1x8xi64>
                    %42 = constant <i64: 2> : tile<i64>
                    %43 = reshape %42 : tile<i64> -> tile<1x1x1xi64>
                    %44 = broadcast %43 : tile<1x1x1xi64> -> tile<2x1x1xi64>
                    %45 = cmpi less_than %25, %44, signed : tile<2x1x1xi64> -> tile<2x1x1xi1>
                    %46 = constant <i64: 0> : tile<i64>
                    %47 = constant <i64: 2> : tile<i64>
                    %48 = addi %46, %47 : tile<i64>
                    %49 = reshape %48 : tile<i64> -> tile<1x1x1xi64>
                    %50 = broadcast %49 : tile<1x1x1xi64> -> tile<2x1x1xi64>
                    %51 = cmpi less_than %29, %50, signed : tile<2x1x1xi64> -> tile<2x1x1xi1>
                    %52 = andi %45, %51 : tile<2x1x1xi1>
                    %53 = constant <i64: 3> : tile<i64>
                    %54 = reshape %53 : tile<i64> -> tile<1x1x1xi64>
                    %55 = broadcast %54 : tile<1x1x1xi64> -> tile<1x4x1xi64>
                    %56 = cmpi less_than %31, %55, signed : tile<1x4x1xi64> -> tile<1x4x1xi1>
                    %57 = constant <i64: 0> : tile<i64>
                    %58 = constant <i64: 3> : tile<i64>
                    %59 = addi %57, %58 : tile<i64>
                    %60 = reshape %59 : tile<i64> -> tile<1x1x1xi64>
                    %61 = broadcast %60 : tile<1x1x1xi64> -> tile<1x4x1xi64>
                    %62 = cmpi less_than %35, %61, signed : tile<1x4x1xi64> -> tile<1x4x1xi1>
                    %63 = andi %56, %62 : tile<1x4x1xi1>
                    %64 = broadcast %52 : tile<2x1x1xi1> -> tile<2x4x1xi1>
                    %65 = broadcast %63 : tile<1x4x1xi1> -> tile<2x4x1xi1>
                    %66 = andi %64, %65 : tile<2x4x1xi1>
                    %67 = constant <i64: 5> : tile<i64>
                    %68 = reshape %67 : tile<i64> -> tile<1x1x1xi64>
                    %69 = broadcast %68 : tile<1x1x1xi64> -> tile<1x1x8xi64>
                    %70 = cmpi less_than %37, %69, signed : tile<1x1x8xi64> -> tile<1x1x8xi1>
                    %71 = constant <i64: 0> : tile<i64>
                    %72 = constant <i64: 5> : tile<i64>
                    %73 = addi %71, %72 : tile<i64>
                    %74 = reshape %73 : tile<i64> -> tile<1x1x1xi64>
                    %75 = broadcast %74 : tile<1x1x1xi64> -> tile<1x1x8xi64>
                    %76 = cmpi less_than %41, %75, signed : tile<1x1x8xi64> -> tile<1x1x8xi1>
                    %77 = andi %70, %76 : tile<1x1x8xi1>
                    %78 = broadcast %66 : tile<2x4x1xi1> -> tile<2x4x8xi1>
                    %79 = broadcast %77 : tile<1x1x8xi1> -> tile<2x4x8xi1>
                    %80 = andi %78, %79 : tile<2x4x8xi1>
                    %81 = broadcast %29 : tile<2x1x1xi64> -> tile<2x4x8xi64>
                    %82 = exti %17 signed : tile<i32> -> tile<i64>
                    %83 = reshape %82 : tile<i64> -> tile<1x1x1xi64>
                    %84 = broadcast %83 : tile<1x1x1xi64> -> tile<2x4x8xi64>
                    %85 = cmpi less_than %81, %84, unsigned : tile<2x4x8xi64> -> tile<2x4x8xi1>
                    %86 = constant <i64: 15> : tile<i64>
                    %87 = reshape %86 : tile<i64> -> tile<1x1x1xi64>
                    %88 = broadcast %87 : tile<1x1x1xi64> -> tile<2x4x8xi64>
                    %89 = muli %81, %88 : tile<2x4x8xi64>
                    %90 = broadcast %35 : tile<1x4x1xi64> -> tile<2x4x8xi64>
                    %91 = exti %18 signed : tile<i32> -> tile<i64>
                    %92 = reshape %91 : tile<i64> -> tile<1x1x1xi64>
                    %93 = broadcast %92 : tile<1x1x1xi64> -> tile<2x4x8xi64>
                    %94 = cmpi less_than %90, %93, unsigned : tile<2x4x8xi64> -> tile<2x4x8xi1>
                    %95 = andi %85, %94 : tile<2x4x8xi1>
                    %96 = constant <i64: 5> : tile<i64>
                    %97 = reshape %96 : tile<i64> -> tile<1x1x1xi64>
                    %98 = broadcast %97 : tile<1x1x1xi64> -> tile<2x4x8xi64>
                    %99 = muli %90, %98 : tile<2x4x8xi64>
                    %100 = addi %89, %99 : tile<2x4x8xi64>
                    %101 = broadcast %41 : tile<1x1x8xi64> -> tile<2x4x8xi64>
                    %102 = exti %19 signed : tile<i32> -> tile<i64>
                    %103 = reshape %102 : tile<i64> -> tile<1x1x1xi64>
                    %104 = broadcast %103 : tile<1x1x1xi64> -> tile<2x4x8xi64>
                    %105 = cmpi less_than %101, %104, unsigned : tile<2x4x8xi64> -> tile<2x4x8xi1>
                    %106 = andi %95, %105 : tile<2x4x8xi1>
                    %107 = addi %100, %101 : tile<2x4x8xi64>
                    %108 = reshape %7 : tile<ptr<f32>> -> tile<1x1x1xptr<f32>>
                    %109 = broadcast %108 : tile<1x1x1xptr<f32>> -> tile<2x4x8xptr<f32>>
                    %110 = offset %109, %107 : tile<2x4x8xptr<f32>>, tile<2x4x8xi64> -> tile<2x4x8xptr<f32>>
                    %111 = andi %106, %80 : tile<2x4x8xi1>
                    %112 = store_ptr_tko weak %110, %23, %111 token=%14 : \
                        tile<2x4x8xptr<f32>>, tile<2x4x8xf32>, tile<2x4x8xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_array_iota_like_unsupported_data_type() {
        let operation = ArrayOperation::IotaLike(IotaLikeOperation::new(0, DataType::I8).unwrap());
        let exemplar = ArrayType::new_static(DataType::F32, [4]);
        let output = ArrayType::new_static(DataType::I8, [4]);

        // A kernel parameter cannot have I8 elements, so the array lowering also receives the operation directly.
        assert!(matches!(
            array_fragment(operation.clone(), std::slice::from_ref(&exemplar)),
            Err(Error::Unsupported { operation: "parameter", reason }) if reason == "unsupported data type `i8`",
        ));
        let input = Expression::dimension(0);
        assert!(matches!(
            empty_lowering(10).array(&operation, &[&input], &[exemplar], &output),
            Err(Error::Unsupported { operation: "array", reason })
                if reason == "element data type is outside the qualified cuTile subset",
        ));
    }

    #[test]
    fn test_lowering_array_broadcast_like() {
        // A new leading axis and a stretched unit axis both reshape the value to unit extents along the axes it does
        // not occupy. The exemplar's element type does not matter.
        let exemplar = ArrayType::new_static(DataType::F16, [2, 3]);
        for (value, output_axes, expected) in [
            (
                ArrayType::new_static(DataType::F32, [3]),
                vec![1],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f16>>, \
                          %4: tile<i32>, %5: tile<i32>, %6: tile<i32>, %7: tile<i32>, %8: tile<ptr<f32>>, \
                          %9: tile<i32>, %10: tile<i32>, %11: tile<i32>, %12: tile<i32>) {
                        %13 = make_token : token
                        %14 = assume div_by<2>, %9 : tile<i32>
                        %15 = assume bounded<0, ?>, %1 : tile<i32>
                        %16 = assume bounded<0, ?>, %14 : tile<i32>
                        %17 = assume div_by<2>, %16 : tile<i32>
                        %18 = assume bounded<0, ?>, %10 : tile<i32>
                        %19 = iota : tile<4xi64>
                        %20 = constant <i64: 0> : tile<i64>
                        %21 = reshape %20 : tile<i64> -> tile<1xi64>
                        %22 = broadcast %21 : tile<1xi64> -> tile<4xi64>
                        %23 = addi %22, %19 : tile<4xi64>
                        %24 = constant <i64: 3> : tile<i64>
                        %25 = reshape %24 : tile<i64> -> tile<1xi64>
                        %26 = broadcast %25 : tile<1xi64> -> tile<4xi64>
                        %27 = cmpi less_than %19, %26, signed : tile<4xi64> -> tile<4xi1>
                        %28 = constant <i64: 0> : tile<i64>
                        %29 = constant <i64: 3> : tile<i64>
                        %30 = addi %28, %29 : tile<i64>
                        %31 = reshape %30 : tile<i64> -> tile<1xi64>
                        %32 = broadcast %31 : tile<1xi64> -> tile<4xi64>
                        %33 = cmpi less_than %23, %32, signed : tile<4xi64> -> tile<4xi1>
                        %34 = andi %27, %33 : tile<4xi1>
                        %35 = exti %15 signed : tile<i32> -> tile<i64>
                        %36 = reshape %35 : tile<i64> -> tile<1xi64>
                        %37 = broadcast %36 : tile<1xi64> -> tile<4xi64>
                        %38 = cmpi less_than %23, %37, unsigned : tile<4xi64> -> tile<4xi1>
                        %39 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                        %40 = broadcast %39 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                        %41 = offset %40, %23 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                        %42 = andi %38, %34 : tile<4xi1>
                        %43 = constant <f32: 0.0> : tile<f32>
                        %44 = reshape %43 : tile<f32> -> tile<1xf32>
                        %45 = broadcast %44 : tile<1xf32> -> tile<4xf32>
                        %46, %47 = load_ptr_tko weak %41, %42, %45 token=%13 : \
                            tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                        %48 = join_tokens %13, %47 : token
                        %49 = reshape %46 : tile<4xf32> -> tile<1x4xf32>
                        %50 = broadcast %49 : tile<1x4xf32> -> tile<2x4xf32>
                        %51 = iota : tile<2xi64>
                        %52 = reshape %51 : tile<2xi64> -> tile<2x1xi64>
                        %53 = constant <i64: 0> : tile<i64>
                        %54 = reshape %53 : tile<i64> -> tile<1x1xi64>
                        %55 = broadcast %54 : tile<1x1xi64> -> tile<2x1xi64>
                        %56 = addi %55, %52 : tile<2x1xi64>
                        %57 = iota : tile<4xi64>
                        %58 = reshape %57 : tile<4xi64> -> tile<1x4xi64>
                        %59 = constant <i64: 0> : tile<i64>
                        %60 = reshape %59 : tile<i64> -> tile<1x1xi64>
                        %61 = broadcast %60 : tile<1x1xi64> -> tile<1x4xi64>
                        %62 = addi %61, %58 : tile<1x4xi64>
                        %63 = constant <i64: 2> : tile<i64>
                        %64 = reshape %63 : tile<i64> -> tile<1x1xi64>
                        %65 = broadcast %64 : tile<1x1xi64> -> tile<2x1xi64>
                        %66 = cmpi less_than %52, %65, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %67 = constant <i64: 0> : tile<i64>
                        %68 = constant <i64: 2> : tile<i64>
                        %69 = addi %67, %68 : tile<i64>
                        %70 = reshape %69 : tile<i64> -> tile<1x1xi64>
                        %71 = broadcast %70 : tile<1x1xi64> -> tile<2x1xi64>
                        %72 = cmpi less_than %56, %71, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %73 = andi %66, %72 : tile<2x1xi1>
                        %74 = constant <i64: 3> : tile<i64>
                        %75 = reshape %74 : tile<i64> -> tile<1x1xi64>
                        %76 = broadcast %75 : tile<1x1xi64> -> tile<1x4xi64>
                        %77 = cmpi less_than %58, %76, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %78 = constant <i64: 0> : tile<i64>
                        %79 = constant <i64: 3> : tile<i64>
                        %80 = addi %78, %79 : tile<i64>
                        %81 = reshape %80 : tile<i64> -> tile<1x1xi64>
                        %82 = broadcast %81 : tile<1x1xi64> -> tile<1x4xi64>
                        %83 = cmpi less_than %62, %82, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %84 = andi %77, %83 : tile<1x4xi1>
                        %85 = broadcast %73 : tile<2x1xi1> -> tile<2x4xi1>
                        %86 = broadcast %84 : tile<1x4xi1> -> tile<2x4xi1>
                        %87 = andi %85, %86 : tile<2x4xi1>
                        %88 = broadcast %56 : tile<2x1xi64> -> tile<2x4xi64>
                        %89 = exti %17 signed : tile<i32> -> tile<i64>
                        %90 = reshape %89 : tile<i64> -> tile<1x1xi64>
                        %91 = broadcast %90 : tile<1x1xi64> -> tile<2x4xi64>
                        %92 = cmpi less_than %88, %91, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                        %93 = constant <i64: 3> : tile<i64>
                        %94 = reshape %93 : tile<i64> -> tile<1x1xi64>
                        %95 = broadcast %94 : tile<1x1xi64> -> tile<2x4xi64>
                        %96 = muli %88, %95 : tile<2x4xi64>
                        %97 = broadcast %62 : tile<1x4xi64> -> tile<2x4xi64>
                        %98 = exti %18 signed : tile<i32> -> tile<i64>
                        %99 = reshape %98 : tile<i64> -> tile<1x1xi64>
                        %100 = broadcast %99 : tile<1x1xi64> -> tile<2x4xi64>
                        %101 = cmpi less_than %97, %100, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                        %102 = andi %92, %101 : tile<2x4xi1>
                        %103 = addi %96, %97 : tile<2x4xi64>
                        %104 = reshape %8 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                        %105 = broadcast %104 : tile<1x1xptr<f32>> -> tile<2x4xptr<f32>>
                        %106 = offset %105, %103 : tile<2x4xptr<f32>>, tile<2x4xi64> -> tile<2x4xptr<f32>>
                        %107 = andi %102, %87 : tile<2x4xi1>
                        %108 = store_ptr_tko weak %106, %50, %107 token=%48 : \
                            tile<2x4xptr<f32>>, tile<2x4xf32>, tile<2x4xi1> -> token
                        return
                      }
                    }
                "},
            ),
            (
                ArrayType::new_static(DataType::F32, [1, 3]),
                vec![0, 1],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                          %4: tile<i32>, %5: tile<ptr<f16>>, %6: tile<i32>, %7: tile<i32>, %8: tile<i32>, \
                          %9: tile<i32>, %10: tile<ptr<f32>>, %11: tile<i32>, %12: tile<i32>, %13: tile<i32>, \
                          %14: tile<i32>) {
                        %15 = make_token : token
                        %16 = assume div_by<2>, %11 : tile<i32>
                        %17 = assume bounded<0, ?>, %1 : tile<i32>
                        %18 = assume bounded<0, ?>, %2 : tile<i32>
                        %19 = assume bounded<0, ?>, %16 : tile<i32>
                        %20 = assume div_by<2>, %19 : tile<i32>
                        %21 = assume bounded<0, ?>, %12 : tile<i32>
                        %22 = iota : tile<1xi64>
                        %23 = reshape %22 : tile<1xi64> -> tile<1x1xi64>
                        %24 = constant <i64: 0> : tile<i64>
                        %25 = reshape %24 : tile<i64> -> tile<1x1xi64>
                        %26 = addi %25, %23 : tile<1x1xi64>
                        %27 = iota : tile<4xi64>
                        %28 = reshape %27 : tile<4xi64> -> tile<1x4xi64>
                        %29 = constant <i64: 0> : tile<i64>
                        %30 = reshape %29 : tile<i64> -> tile<1x1xi64>
                        %31 = broadcast %30 : tile<1x1xi64> -> tile<1x4xi64>
                        %32 = addi %31, %28 : tile<1x4xi64>
                        %33 = constant <i64: 1> : tile<i64>
                        %34 = reshape %33 : tile<i64> -> tile<1x1xi64>
                        %35 = cmpi less_than %23, %34, signed : tile<1x1xi64> -> tile<1x1xi1>
                        %36 = constant <i64: 0> : tile<i64>
                        %37 = constant <i64: 1> : tile<i64>
                        %38 = addi %36, %37 : tile<i64>
                        %39 = reshape %38 : tile<i64> -> tile<1x1xi64>
                        %40 = cmpi less_than %26, %39, signed : tile<1x1xi64> -> tile<1x1xi1>
                        %41 = andi %35, %40 : tile<1x1xi1>
                        %42 = constant <i64: 3> : tile<i64>
                        %43 = reshape %42 : tile<i64> -> tile<1x1xi64>
                        %44 = broadcast %43 : tile<1x1xi64> -> tile<1x4xi64>
                        %45 = cmpi less_than %28, %44, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %46 = constant <i64: 0> : tile<i64>
                        %47 = constant <i64: 3> : tile<i64>
                        %48 = addi %46, %47 : tile<i64>
                        %49 = reshape %48 : tile<i64> -> tile<1x1xi64>
                        %50 = broadcast %49 : tile<1x1xi64> -> tile<1x4xi64>
                        %51 = cmpi less_than %32, %50, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %52 = andi %45, %51 : tile<1x4xi1>
                        %53 = broadcast %41 : tile<1x1xi1> -> tile<1x4xi1>
                        %54 = andi %53, %52 : tile<1x4xi1>
                        %55 = broadcast %26 : tile<1x1xi64> -> tile<1x4xi64>
                        %56 = exti %17 signed : tile<i32> -> tile<i64>
                        %57 = reshape %56 : tile<i64> -> tile<1x1xi64>
                        %58 = broadcast %57 : tile<1x1xi64> -> tile<1x4xi64>
                        %59 = cmpi less_than %55, %58, unsigned : tile<1x4xi64> -> tile<1x4xi1>
                        %60 = constant <i64: 3> : tile<i64>
                        %61 = reshape %60 : tile<i64> -> tile<1x1xi64>
                        %62 = broadcast %61 : tile<1x1xi64> -> tile<1x4xi64>
                        %63 = muli %55, %62 : tile<1x4xi64>
                        %64 = exti %18 signed : tile<i32> -> tile<i64>
                        %65 = reshape %64 : tile<i64> -> tile<1x1xi64>
                        %66 = broadcast %65 : tile<1x1xi64> -> tile<1x4xi64>
                        %67 = cmpi less_than %32, %66, unsigned : tile<1x4xi64> -> tile<1x4xi1>
                        %68 = andi %59, %67 : tile<1x4xi1>
                        %69 = addi %63, %32 : tile<1x4xi64>
                        %70 = reshape %0 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                        %71 = broadcast %70 : tile<1x1xptr<f32>> -> tile<1x4xptr<f32>>
                        %72 = offset %71, %69 : tile<1x4xptr<f32>>, tile<1x4xi64> -> tile<1x4xptr<f32>>
                        %73 = andi %68, %54 : tile<1x4xi1>
                        %74 = constant <f32: 0.0> : tile<f32>
                        %75 = reshape %74 : tile<f32> -> tile<1x1xf32>
                        %76 = broadcast %75 : tile<1x1xf32> -> tile<1x4xf32>
                        %77, %78 = load_ptr_tko weak %72, %73, %76 token=%15 : \
                            tile<1x4xptr<f32>>, tile<1x4xi1>, tile<1x4xf32> -> tile<1x4xf32>, token
                        %79 = join_tokens %15, %78 : token
                        %80 = broadcast %77 : tile<1x4xf32> -> tile<2x4xf32>
                        %81 = iota : tile<2xi64>
                        %82 = reshape %81 : tile<2xi64> -> tile<2x1xi64>
                        %83 = constant <i64: 0> : tile<i64>
                        %84 = reshape %83 : tile<i64> -> tile<1x1xi64>
                        %85 = broadcast %84 : tile<1x1xi64> -> tile<2x1xi64>
                        %86 = addi %85, %82 : tile<2x1xi64>
                        %87 = iota : tile<4xi64>
                        %88 = reshape %87 : tile<4xi64> -> tile<1x4xi64>
                        %89 = constant <i64: 0> : tile<i64>
                        %90 = reshape %89 : tile<i64> -> tile<1x1xi64>
                        %91 = broadcast %90 : tile<1x1xi64> -> tile<1x4xi64>
                        %92 = addi %91, %88 : tile<1x4xi64>
                        %93 = constant <i64: 2> : tile<i64>
                        %94 = reshape %93 : tile<i64> -> tile<1x1xi64>
                        %95 = broadcast %94 : tile<1x1xi64> -> tile<2x1xi64>
                        %96 = cmpi less_than %82, %95, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %97 = constant <i64: 0> : tile<i64>
                        %98 = constant <i64: 2> : tile<i64>
                        %99 = addi %97, %98 : tile<i64>
                        %100 = reshape %99 : tile<i64> -> tile<1x1xi64>
                        %101 = broadcast %100 : tile<1x1xi64> -> tile<2x1xi64>
                        %102 = cmpi less_than %86, %101, signed : tile<2x1xi64> -> tile<2x1xi1>
                        %103 = andi %96, %102 : tile<2x1xi1>
                        %104 = constant <i64: 3> : tile<i64>
                        %105 = reshape %104 : tile<i64> -> tile<1x1xi64>
                        %106 = broadcast %105 : tile<1x1xi64> -> tile<1x4xi64>
                        %107 = cmpi less_than %88, %106, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %108 = constant <i64: 0> : tile<i64>
                        %109 = constant <i64: 3> : tile<i64>
                        %110 = addi %108, %109 : tile<i64>
                        %111 = reshape %110 : tile<i64> -> tile<1x1xi64>
                        %112 = broadcast %111 : tile<1x1xi64> -> tile<1x4xi64>
                        %113 = cmpi less_than %92, %112, signed : tile<1x4xi64> -> tile<1x4xi1>
                        %114 = andi %107, %113 : tile<1x4xi1>
                        %115 = broadcast %103 : tile<2x1xi1> -> tile<2x4xi1>
                        %116 = broadcast %114 : tile<1x4xi1> -> tile<2x4xi1>
                        %117 = andi %115, %116 : tile<2x4xi1>
                        %118 = broadcast %86 : tile<2x1xi64> -> tile<2x4xi64>
                        %119 = exti %20 signed : tile<i32> -> tile<i64>
                        %120 = reshape %119 : tile<i64> -> tile<1x1xi64>
                        %121 = broadcast %120 : tile<1x1xi64> -> tile<2x4xi64>
                        %122 = cmpi less_than %118, %121, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                        %123 = constant <i64: 3> : tile<i64>
                        %124 = reshape %123 : tile<i64> -> tile<1x1xi64>
                        %125 = broadcast %124 : tile<1x1xi64> -> tile<2x4xi64>
                        %126 = muli %118, %125 : tile<2x4xi64>
                        %127 = broadcast %92 : tile<1x4xi64> -> tile<2x4xi64>
                        %128 = exti %21 signed : tile<i32> -> tile<i64>
                        %129 = reshape %128 : tile<i64> -> tile<1x1xi64>
                        %130 = broadcast %129 : tile<1x1xi64> -> tile<2x4xi64>
                        %131 = cmpi less_than %127, %130, unsigned : tile<2x4xi64> -> tile<2x4xi1>
                        %132 = andi %122, %131 : tile<2x4xi1>
                        %133 = addi %126, %127 : tile<2x4xi64>
                        %134 = reshape %10 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                        %135 = broadcast %134 : tile<1x1xptr<f32>> -> tile<2x4xptr<f32>>
                        %136 = offset %135, %133 : tile<2x4xptr<f32>>, tile<2x4xi64> -> tile<2x4xptr<f32>>
                        %137 = andi %132, %117 : tile<2x4xi1>
                        %138 = store_ptr_tko weak %136, %80, %137 token=%79 : \
                            tile<2x4xptr<f32>>, tile<2x4xf32>, tile<2x4xi1> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            let operation = ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(output_axes));
            assert_eq!(array_fragment(operation, &[value, exemplar.clone()]).unwrap(), expected);
        }
    }

    #[test]
    fn test_lowering_array_broadcast_like_unordered_axes() {
        let operation = ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1, 0]));
        assert!(matches!(
            array_fragment(
                operation,
                &[ArrayType::new_static(DataType::F32, [4, 2]), ArrayType::new_static(DataType::F32, [2, 4])],
            ),
            Err(Error::Unsupported { operation: "broadcast_like", reason })
                if reason == "broadcast axes must preserve source order",
        ));
    }

    #[test]
    fn test_validate_tile() {
        validate_tile(&[0, 3, 5]).unwrap();
        assert_eq!(physical_shape(&[0, 3, 5]), vec![1, 4, 8]);
        assert!(matches!(validate_tile(&[1024, 2048]), Err(Error::Unsupported { operation: "array", reason })
            if reason == "tile exceeds rank four or 1048576 physical elements"));
    }

    #[test]
    fn test_dimension() {
        // Every operation combines the dimensions 7 and 3, and the result of each is written to its own output.
        let left = DimensionType::from(Dimension::Static(7));
        let right = DimensionType::from(Dimension::Static(3));
        let define = |operations: Vec<DimensionOperation<DimensionValue>>| {
            let parameters = operations
                .iter()
                .map(|_| {
                    whole_array_parameter(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly).unwrap()
                })
                .collect();
            let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let outputs =
                call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
            let inputs = [7, 3]
                .map(|value| builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(value).unwrap())));
            for (operation, output) in operations.iter().zip(&outputs) {
                let arguments =
                    if matches!(operation, DimensionOperation::Constant(_)) { vec![] } else { inputs.to_vec() };
                let dimension = builder.add_instruction(operation.clone(), vec![], arguments, None).unwrap()[0];
                let scalar = builder
                    .add_instruction(
                        ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                        vec![],
                        vec![dimension],
                        None,
                    )
                    .unwrap()[0];
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![*output, scalar], None)
                    .unwrap();
            }
            let body = builder.build(vec![], vec![Placeholder; operations.len()], vec![]).unwrap();
            KernelDefinition::new(call, body).unwrap()
        };
        let definition = define(vec![
            DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(42).unwrap())),
            DimensionOperation::Add(DimensionAddOperation::new(&left, &right).unwrap()),
            DimensionOperation::Sub(DimensionSubOperation::new(&left, &right).unwrap()),
            DimensionOperation::Mul(DimensionMulOperation::new(&left, &right).unwrap()),
            DimensionOperation::Div(DimensionDivOperation::new(&left, &right).unwrap()),
            DimensionOperation::Rem(DimensionRemOperation::new(&left, &right).unwrap()),
            DimensionOperation::Min(DimensionMinOperation::new(&left, &right).unwrap()),
            DimensionOperation::Max(DimensionMaxOperation::new(&left, &right).unwrap()),
            DimensionOperation::SaturatingSub(SaturatingSubOperation::new()),
        ]);
        let expected = [42i64, 10, 4, 21, 2, 1, 3, 7, 4].map(|value| Array::scalar(value).unwrap()).to_vec();
        assert_eq!(definition.interpret(vec![], 1), Ok(expected));
        assert_eq!(
            lowered(&definition, 1).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i64>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<i64>>, %7: tile<i32>, %8: tile<i32>, \
                      %9: tile<ptr<i64>>, %10: tile<i32>, %11: tile<i32>, %12: tile<ptr<i64>>, %13: tile<i32>, \
                      %14: tile<i32>, %15: tile<ptr<i64>>, %16: tile<i32>, %17: tile<i32>, %18: tile<ptr<i64>>, \
                      %19: tile<i32>, %20: tile<i32>, %21: tile<ptr<i64>>, %22: tile<i32>, %23: tile<i32>, \
                      %24: tile<ptr<i64>>, %25: tile<i32>, %26: tile<i32>) {
                    %27 = make_token : token
                    %28 = assume bounded<0, ?>, %1 : tile<i32>
                    %29 = make_tensor_view %0, shape = [%28], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %30 = assume bounded<0, ?>, %4 : tile<i32>
                    %31 = make_tensor_view %3, shape = [%30], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %32 = assume bounded<0, ?>, %7 : tile<i32>
                    %33 = make_tensor_view %6, shape = [%32], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %34 = assume bounded<0, ?>, %10 : tile<i32>
                    %35 = make_tensor_view %9, shape = [%34], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %36 = assume bounded<0, ?>, %13 : tile<i32>
                    %37 = make_tensor_view %12, shape = [%36], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %38 = assume bounded<0, ?>, %16 : tile<i32>
                    %39 = make_tensor_view %15, shape = [%38], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %40 = assume bounded<0, ?>, %19 : tile<i32>
                    %41 = make_tensor_view %18, shape = [%40], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %42 = assume bounded<0, ?>, %22 : tile<i32>
                    %43 = make_tensor_view %21, shape = [%42], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %44 = assume bounded<0, ?>, %25 : tile<i32>
                    %45 = make_tensor_view %24, shape = [%44], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %46 = constant <i64: 42> : tile<i64>
                    %47 = constant <i32: 0> : tile<i32>
                    %48 = reshape %46 : tile<i64> -> tile<1xi64>
                    %49 = make_partition_view %29 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %50 = store_view_tko weak %48, %49[%47] token = %27 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    %51 = constant <i64: 7> : tile<i64>
                    %52 = constant <i64: 3> : tile<i64>
                    %53 = addi %51, %52 : tile<i64>
                    %54 = constant <i32: 0> : tile<i32>
                    %55 = reshape %53 : tile<i64> -> tile<1xi64>
                    %56 = make_partition_view %31 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %57 = store_view_tko weak %55, %56[%54] token = %50 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    %58 = constant <i64: 7> : tile<i64>
                    %59 = constant <i64: 3> : tile<i64>
                    %60 = subi %58, %59 : tile<i64>
                    %61 = constant <i32: 0> : tile<i32>
                    %62 = reshape %60 : tile<i64> -> tile<1xi64>
                    %63 = make_partition_view %33 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %64 = store_view_tko weak %62, %63[%61] token = %57 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    %65 = constant <i64: 7> : tile<i64>
                    %66 = constant <i64: 3> : tile<i64>
                    %67 = muli %65, %66 : tile<i64>
                    %68 = constant <i32: 0> : tile<i32>
                    %69 = reshape %67 : tile<i64> -> tile<1xi64>
                    %70 = make_partition_view %35 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %71 = store_view_tko weak %69, %70[%68] token = %64 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    %72 = constant <i64: 7> : tile<i64>
                    %73 = constant <i64: 3> : tile<i64>
                    %74 = divi %72, %73 signed rounding negative_inf : tile<i64>
                    %75 = constant <i32: 0> : tile<i32>
                    %76 = reshape %74 : tile<i64> -> tile<1xi64>
                    %77 = make_partition_view %37 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %78 = store_view_tko weak %76, %77[%75] token = %71 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    %79 = constant <i64: 7> : tile<i64>
                    %80 = constant <i64: 3> : tile<i64>
                    %81 = remi %79, %80 signed : tile<i64>
                    %82 = constant <i64: 0> : tile<i64>
                    %83 = cmpi less_than %81, %82, signed : tile<i64> -> tile<i1>
                    %84 = constant <i1: 0> : tile<i1>
                    %85 = xori %83, %84 : tile<i1>
                    %86 = cmpi not_equal %81, %82, signed : tile<i64> -> tile<i1>
                    %87 = andi %85, %86 : tile<i1>
                    %88 = addi %81, %80 : tile<i64>
                    %89 = select %87, %88, %81 : tile<i1>, tile<i64>
                    %90 = constant <i32: 0> : tile<i32>
                    %91 = reshape %89 : tile<i64> -> tile<1xi64>
                    %92 = make_partition_view %39 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %93 = store_view_tko weak %91, %92[%90] token = %78 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    %94 = constant <i64: 7> : tile<i64>
                    %95 = constant <i64: 3> : tile<i64>
                    %96 = mini %94, %95 signed : tile<i64>
                    %97 = constant <i32: 0> : tile<i32>
                    %98 = reshape %96 : tile<i64> -> tile<1xi64>
                    %99 = make_partition_view %41 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %100 = store_view_tko weak %98, %99[%97] token = %93 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    %101 = constant <i64: 7> : tile<i64>
                    %102 = constant <i64: 3> : tile<i64>
                    %103 = maxi %101, %102 signed : tile<i64>
                    %104 = constant <i32: 0> : tile<i32>
                    %105 = reshape %103 : tile<i64> -> tile<1xi64>
                    %106 = make_partition_view %43 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %107 = store_view_tko weak %105, %106[%104] token = %100 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    %108 = constant <i64: 7> : tile<i64>
                    %109 = constant <i64: 3> : tile<i64>
                    %110 = subi %108, %109 : tile<i64>
                    %111 = constant <i64: 0> : tile<i64>
                    %112 = maxi %110, %111 signed : tile<i64>
                    %113 = constant <i32: 0> : tile<i32>
                    %114 = reshape %112 : tile<i64> -> tile<1xi64>
                    %115 = make_partition_view %45 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %116 = store_view_tko weak %114, %115[%113] token = %107 : \
                        tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
        let pow = DimensionOperation::Pow(DimensionPowOperation::new(&left, &right).unwrap());
        assert_eq!(
            rejection(&define(vec![pow])),
            ("dimension_pow", "dimension operation is outside the arithmetic subset".to_owned()),
        );
    }
}
