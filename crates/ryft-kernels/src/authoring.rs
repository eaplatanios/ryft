//! Authoring functions that build kernel calls and stage operations into kernel bodies.
//!
//! The [`kernel`](ryft_macros::kernel) attribute macro expands into calls of these functions, and explicit builders
//! that use [`KernelDefinition::trace`] can call them directly. Each function binds its operations through the context
//! of its values and adds no operation semantics or host evaluation path of its own, so explicit builders, generated
//! code, and ordinary program replay all see the same operation payloads.
//!
//!   - [`KernelCallFamily`], [`validate_kernel_call`], [`KernelCallContext`], [`call_kernel_in`], and [`KernelCall`]
//!     validate, invoke, or stage a portable [`KernelDefinition`] across concrete host arrays, array IR tracing and
//!     transform contexts, and backend execution and compilation domains.
//!   - [`mapped_call`] constructs a [`KernelCallOperation`] from a [`Grid`], one [`ParameterWindow`] per parameter, and
//!     the types of its scalar prefetch values. A window is the whole array or a block whose starts are
//!     [`MappingExpression`]s over the grid coordinates and the prefetched dimensions, which this function lowers into
//!     the [`BlockMapping`] of the parameter. [`whole_array_parameter`] declares a single [`KernelParameter`] whose
//!     window is its whole array, for a call with no grid axes and no scalar prefetch values.
//!   - [`KernelReferenceTarget`] unifies whole kernel reference values with [`ReferenceView`] selections across memory
//!     and tile operations.
//!   - [`tile_load`] and [`tile_store`] load a masked tile with a [`TileLoadOperation`] and store a dynamically
//!     positioned masked tile with a [`TileStoreOperation`].
//!   - [`masked_load`], [`masked_load_or`], [`masked_store`], [`masked_swap`], [`masked_atomic_accumulate`], and
//!     [`window_mask`] stage the masked accesses of [`memory`](crate::memory) and the validity mask of a window, with
//!     fill values supplied through [`KernelFill`]. [`accumulate`] adds a value into a window with a
//!     [`ReferenceAddUpdateOperation`], or with a masked load, an addition, and a masked store when the window is
//!     masked. [`scratch`], [`async_copy`], and [`wait`] allocate scratch storage and copy between references
//!     asynchronously, and [`reference_slice`] selects a static subwindow of a reference target as a [`ReferenceView`].
//!   - [`dot`] delegates to [`Dot`] with [`DotDimensionNumbers::matmul`], and [`compare_dimension`] compares a
//!     dimension (e.g., a grid coordinate) with a constant in the form that the first step initialization rule of
//!     [`validate_kernel_initialization`](crate::initialization::validate_kernel_initialization) recognizes.
//!   - [`for_loop`] stages a bounded range loop as a [`WhileOperation`].
//!   - [`zeros`], [`ones`], [`full`], and [`iota`] stage constant tiles.
//!
//! Operations that `ryft-core` already offers as capabilities of kernel body values are not repeated here. Bodies read
//! and write references with [`ReferenceRead`](ryft_core::ReferenceRead) and
//! [`ReferenceWrite`](ryft_core::ReferenceWrite), compare and select with [`Compare`](ryft_core::Compare) and
//! [`Select`](ryft_core::Select), accumulate atomically with
//! [`ReferenceAtomicAddUpdate`](ryft_core::ReferenceAtomicAddUpdate), convert element types with
//! [`ConvertElementType`](ryft_core::ConvertElementType), and branch with [`Condition`](ryft_core::Condition).
//! Inside a kernel call, writing a complete tile to a mapped output window publishes only its intersection with the
//! full output shape.
//!
//! The generated `definition` functions and body expressions also use six hidden functions that exist only for macro
//! expansion. They check static shape metadata, construct the call of a tiled kernel, and convert unsuffixed scalar
//! literals.

use std::cmp::Ordering;
use std::ops::Range;

use ryft_core::macros::check_count;
use ryft_core::{
    AddOperation, Array, ArrayElement, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation,
    ArrayReferenceTransform, ArraySliceAxis, ArrayType, AtomId, AttachedRegions, BroadcastOperation, Broadcastable,
    CompareOperation, ComparisonDirection, ConstantOperation, Context, DataType, Dimension, DimensionAddOperation,
    DimensionBounds, DimensionDivOperation, DimensionFromScalarOperation, DimensionMaxOperation, DimensionMinOperation,
    DimensionMulOperation, DimensionRemOperation, DimensionSubOperation, DimensionType, DimensionValue,
    DimensionVariable, Dot, DotDimensionNumbers, EffectClass, IotaOperation, MAX_DIMENSION_EXTENT,
    NestedTracingContext, OneOperation, Operation, ParallelVaryOperation, Placeholder, Program, ProgramBuilder,
    ProgramError, ProjectedValue, ReferenceAccessMode, ReferenceAddUpdateOperation, ReferenceTransform, ReferenceView,
    SaturatingSubOperation, SelectOperation, Sharding, ShardingDimension, StagingContext, Tracer, TypeError, Typed,
    Value, ValueDomainDispatch, WhileOperation, ZeroOperation, infer_reference_view_type,
};

use crate::calls::{KernelCallOperation, KernelDefinition, KernelError, KernelParameter};
use crate::compilation::VerifiedKernel;
use crate::grids::{Grid, GridAxis, GridExecution};
use crate::indexing::{TileLoadOperation, TileStoreOperation};
use crate::initialization::KernelInitializationError;
use crate::interpretation::DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
use crate::mappings::{BlockMapping, BlockMappingError, BoundaryPolicy};
use crate::memory::{
    AsyncCopyOperation, KernelMemoryError, MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedStoreOperation,
    MaskedSwapOperation, ScratchOperation, WaitOperation, WindowMaskOperation,
};
use crate::operations::{KernelExtension, KernelOperation};
use crate::validation::KernelParameterAccess;

// TODO(eaplatanios): Review this module.

/// Operation family over [`ArrayIrType`] that can stage or interpret portable [`KernelDefinition`] calls over
/// `Constant` literals.
pub trait KernelCallFamily<Constant: Value<Type = ArrayIrType>>: Sized + Operation<Type = ArrayIrType> {
    /// Converts `definition` into this operation family's kernel call operation and attached body program, after
    /// validating it with [`validate_kernel_call`]. A staged call relies on that validation, because its effects
    /// describe a qualified definition (refer to [`KernelCallOperation`]).
    ///
    /// # Errors
    ///
    /// Returns the [`KernelInitializationError`] of [`validate_kernel_call`] as [`ProgramError::Custom`], or the
    /// [`ProgramError`] of converting the body into this operation family.
    fn stage_kernel_call(
        definition: &KernelDefinition,
    ) -> Result<(Self, Program<Constant, Self, Vec<Constant>, Vec<Constant>>), ProgramError>;
}

impl<Extension: Operation<Type = ArrayIrType>> KernelCallFamily<ArrayIrValue<Array>> for KernelOperation<Extension> {
    fn stage_kernel_call(
        definition: &KernelDefinition,
    ) -> Result<
        (Self, Program<ArrayIrValue<Array>, Self, Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>),
        ProgramError,
    > {
        validate_kernel_call(definition).map_err(ProgramError::custom)?;
        let body = definition.body().map_operations(|operation| Ok(operation.clone().with_extension()))?;
        Ok((Self::Call(definition.operation().clone()), body))
    }
}

/// Validates `definition` with [`VerifiedKernel::new`] and [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS`] before a
/// call of it is staged into a program. [`KernelCallOperation::effects`] describes a qualified definition and declares
/// an assertion only for the launches that cannot be decided before they run, so a definition that fails static
/// qualification (e.g., a write-only output that its body never writes) must be rejected here. Otherwise
/// simplification could delete an unused call together with its failure. Every [`KernelCallFamily`] implementation
/// calls this function before staging.
///
/// A launch that is not decidable yet passes when its call keeps an assertion in its effects, which simplification
/// preserves. A [`KernelInitializationError::UnsupportedLaunch`] (i.e., a dynamic grid or unspecialized scalar prefetch
/// values) is qualified when it runs. The boundary and the structure of its body are validated before the launch is
/// deferred (e.g., an unbounded loop is rejected here). A [`KernelInitializationError::QualificationLimit`] depends on
/// the qualification budget of the consumer, which qualifies the definition again with its own budget when it
/// interprets or compiles the call, and which reports either the overrun or the error that a larger budget reaches even
/// when the results of the call are unused.
///
/// # Errors
///
/// Returns every other [`KernelInitializationError`] of [`VerifiedKernel::new`], and a
/// [`KernelInitializationError::UnsupportedLaunch`] or [`KernelInitializationError::QualificationLimit`] of a call
/// whose effects declare no assertion.
pub fn validate_kernel_call<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
) -> Result<(), KernelInitializationError> {
    match VerifiedKernel::new(definition, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS) {
        Ok(_) => Ok(()),
        // The effects of the call predict undecidable launches and qualification overruns from the call alone. Should
        // the two ever disagree, the call is rejected instead of becoming one that simplification may delete together
        // with an undiscovered failure.
        Err(
            KernelInitializationError::UnsupportedLaunch { .. } | KernelInitializationError::QualificationLimit { .. },
        ) if definition.operation().effects().classes().contains(EffectClass::OrderedAssertion) => Ok(()),
        Err(
            error @ (KernelInitializationError::Memory(_)
            | KernelInitializationError::Call(_)
            | KernelInitializationError::Program(_)
            | KernelInitializationError::Mapping(_)
            | KernelInitializationError::InvalidCopyToken { .. }
            | KernelInitializationError::InvalidCopyTokenAccess { .. }
            | KernelInitializationError::IncompatibleCompletion { .. }
            | KernelInitializationError::PendingCopyAccess { .. }
            | KernelInitializationError::OverlappingCopy { .. }
            | KernelInitializationError::CrossRegionCopy { .. }
            | KernelInitializationError::UnwaitedCopy { .. }
            | KernelInitializationError::UnboundedLoop { .. }
            | KernelInitializationError::UnsupportedOperation { .. }
            | KernelInitializationError::InvalidExtension { .. }
            | KernelInitializationError::UnknownSelection { .. }
            | KernelInitializationError::UninitializedRead { .. }
            | KernelInitializationError::IncompleteBody { .. }
            | KernelInitializationError::UnsupportedLaunch { .. }
            | KernelInitializationError::QualificationLimit { .. }
            | KernelInitializationError::OverlappingWindows { .. }
            | KernelInitializationError::IncompleteOutput { .. }),
        ) => Err(error),
    }
}

/// Array IR [`Context`] that can bind or execute portable [`KernelDefinition`] calls.
///
/// Every [`Context`] over [`ArrayIrType`] whose operation family implements [`KernelCallFamily`] for its constant
/// family implements this trait automatically, covering eager kernel interpretation, kernel tracing, `ryft-core`
/// program transforms (i.e., nested tracing, partial evaluation, batching, and differentiation), and backend domains.
pub trait KernelCallContext: Context<Type = ArrayIrType> {
    /// Binds or executes `definition` on `inputs` in this context, staging it through
    /// [`KernelCallFamily::stage_kernel_call`], which validates it first.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] of [`KernelCallFamily::stage_kernel_call`] or [`Context::bind`].
    fn call_kernel(
        &self,
        definition: &KernelDefinition,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError>;
}

impl<C: Context<Type = ArrayIrType>> KernelCallContext for C
where
    C::Operation: KernelCallFamily<C::Constant>,
{
    #[inline]
    fn call_kernel(
        &self,
        definition: &KernelDefinition,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError> {
        let (operation, body) = C::Operation::stage_kernel_call(definition)?;
        self.bind(operation, vec![body], inputs)
    }
}

/// Binds or executes `definition` in `context` over projected array values, including zero-input kernel calls that
/// have no input from which [`KernelCall::call_kernel`] could recover `context`.
///
/// # Parameters
///
///   - `context`: Target [`KernelCallContext`] that binds or executes the call.
///   - `definition`: Portable [`KernelDefinition`] to invoke.
///   - `inputs`: Projected array inputs to pass to the call.
///
/// # Errors
///
/// Returns the [`ProgramError`] of [`KernelCallContext::call_kernel`], or [`ProgramError::Type`] if an output is not
/// an array value.
pub fn call_kernel_in<C: KernelCallContext>(
    context: &C,
    definition: &KernelDefinition,
    inputs: &[ProjectedValue<ArrayType, C::Value>],
) -> Result<Vec<ProjectedValue<ArrayType, C::Value>>, ProgramError> {
    let inputs = inputs.iter().map(|input| input.value().clone()).collect::<Vec<_>>();
    context
        .call_kernel(definition, &inputs)?
        .into_iter()
        .map(|value| {
            let r#type = value.r#type().into_owned();
            let ArrayIrType::Array(r#type) = r#type else {
                return Err(ProgramError::Type(TypeError::invalid("kernel call returned a non-array result")));
            };
            Ok(ProjectedValue::new(value, r#type))
        })
        .collect()
}

/// Functional kernel invocation capability for array values. Concrete host arrays use the qualified reference
/// interpreter, and projected symbolic arrays bind the [`KernelCallOperation`] of the definition with its immutable
/// body into their [`KernelCallContext`]. Backend array families may implement this capability through their own
/// compilation domain and selected adapter. A definition remains independently inspectable and compilable through
/// [`KernelDefinition`].
///
/// Host arrays are interpreted through [`KernelDefinition::interpret`] with
/// [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS`] as the qualification budget (refer to [`VerifiedKernel::new`]).
/// Grid points are otherwise not capped, and replay has no step limit because kernel bodies admit only bounded loops.
pub trait KernelCall: Clone + Typed<Type = ArrayType> {
    /// Invokes or stages one portable definition with its ordinary array inputs and results.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] of [`KernelDefinition::interpret`] for concrete host [`Array`] inputs, or of
    /// [`call_kernel_in`] for symbolic [`ProjectedValue`] inputs. Symbolic [`ProjectedValue`] calls with empty
    /// `inputs` fail with [`ProgramError::Type`] because no context can be recovered from `inputs`, so callers should
    /// use [`call_kernel_in`] instead.
    fn call_kernel(definition: &KernelDefinition, inputs: &[Self]) -> Result<Vec<Self>, ProgramError>;
}

impl KernelCall for Array {
    fn call_kernel(definition: &KernelDefinition, inputs: &[Self]) -> Result<Vec<Self>, ProgramError> {
        definition.interpret(inputs.to_vec(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS)
    }
}

impl<V: Value<Type = ArrayIrType, Dispatch = ValueDomainDispatch>> KernelCall for ProjectedValue<ArrayType, V>
where
    V::Domain: KernelCallContext,
{
    fn call_kernel(definition: &KernelDefinition, inputs: &[Self]) -> Result<Vec<Self>, ProgramError> {
        let first = inputs.first().ok_or_else(|| {
            ProgramError::Type(TypeError::invalid(
                "symbolic zero-input kernel calls require an explicit context and definition binding",
            ))
        })?;
        call_kernel_in(&first.value().domain(), definition, inputs)
    }
}

/// Declares one [`KernelParameter`] whose window is its whole array, using a [`BlockMapping`] with no inputs that
/// returns zero starts, which suits a rank-0 logical grid. Generated tiled definitions use explicit mappings instead,
/// and this helper does not infer a tiled partition or bypass canonical slice validation.
///
/// # Parameters
///
///   - `r#type`: Full [`ArrayType`] of the parameter, which must have a static shape.
///   - `access`: Declared [`KernelParameterAccess`] mode of the parameter.
///
/// # Errors
///
/// Returns [`KernelError::Type`] when `r#type` has no static shape, and otherwise the errors of [`BlockMapping::new`]
/// and [`KernelParameter::new`].
pub fn whole_array_parameter(r#type: ArrayType, access: KernelParameterAccess) -> Result<KernelParameter, KernelError> {
    let shape = r#type
        .static_shape()
        .ok_or_else(|| KernelError::Type(TypeError::invalid("whole array kernel parameters require a static shape")))?;
    let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
    let outputs = if r#type.rank() == 0 {
        vec![]
    } else {
        let zero =
            builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).map_err(ProgramError::from)?));
        vec![zero; r#type.rank()]
    };
    let program = builder.build(outputs, vec![], vec![Placeholder; r#type.rank()])?;
    KernelParameter::new(
        r#type,
        access,
        BlockMapping::new(program, shape.dimensions().to_vec(), BoundaryPolicy::InBounds)?,
    )
}

/// Dimension arithmetic over the grid coordinates and the scalar prefetched dimensions of a kernel call, which
/// [`mapped_call`] lowers into the [`BlockMapping`] of a parameter. Every operation lowers to the checked dimension
/// operation of `ryft-core` with the same name (e.g., [`DimensionAddOperation`] for [`MappingExpression::Add`]), so
/// evaluating a mapping reports overflow, underflow of a plain subtraction, and division by zero as errors instead of
/// wrapping.
///
/// Expressions combine with the `+`, `-`, `*`, `/`, and `%` operators and with [`Self::min`], [`Self::max`], and
/// [`Self::saturating_sub`], so a start such as `i * 32 + offset` is written as
/// `MappingExpression::GridCoordinate(0) * MappingExpression::Constant(32) + MappingExpression::Prefetch(0)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MappingExpression {
    /// Coordinate of the current program along the grid axis at this position.
    GridCoordinate(usize),

    /// Value of the scalar prefetched array at this position, converted to a dimension.
    Prefetch(usize),

    /// Constant extent.
    Constant(usize),

    /// Sum of two expressions.
    Add(Box<Self>, Box<Self>),

    /// Difference of two expressions, which is an error when the right-hand side input exceeds the left-hand side
    /// input.
    Sub(Box<Self>, Box<Self>),

    /// Difference of two expressions, clamped at zero.
    SaturatingSub(Box<Self>, Box<Self>),

    /// Product of two expressions.
    Mul(Box<Self>, Box<Self>),

    /// Flooring quotient of two expressions.
    Div(Box<Self>, Box<Self>),

    /// Remainder of the flooring division of two expressions.
    Rem(Box<Self>, Box<Self>),

    /// Minimum of two expressions.
    Min(Box<Self>, Box<Self>),

    /// Maximum of two expressions.
    Max(Box<Self>, Box<Self>),
}

impl MappingExpression {
    /// Returns the difference of this expression and `right`, clamped at zero.
    pub fn saturating_sub(self, right: Self) -> Self {
        Self::SaturatingSub(Box::new(self), Box::new(right))
    }

    /// Returns the minimum of this expression and `right`.
    pub fn min(self, right: Self) -> Self {
        Self::Min(Box::new(self), Box::new(right))
    }

    /// Returns the maximum of this expression and `right`.
    pub fn max(self, right: Self) -> Self {
        Self::Max(Box::new(self), Box::new(right))
    }
}

impl std::ops::Add for MappingExpression {
    type Output = Self;

    fn add(self, right: Self) -> Self {
        Self::Add(Box::new(self), Box::new(right))
    }
}

impl std::ops::Sub for MappingExpression {
    type Output = Self;

    fn sub(self, right: Self) -> Self {
        Self::Sub(Box::new(self), Box::new(right))
    }
}

impl std::ops::Mul for MappingExpression {
    type Output = Self;

    fn mul(self, right: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(right))
    }
}

impl std::ops::Div for MappingExpression {
    type Output = Self;

    fn div(self, right: Self) -> Self {
        Self::Div(Box::new(self), Box::new(right))
    }
}

impl std::ops::Rem for MappingExpression {
    type Output = Self;

    fn rem(self, right: Self) -> Self {
        Self::Rem(Box::new(self), Box::new(right))
    }
}

/// Window of one parameter of a call that [`mapped_call`] constructs, which determines the [`BlockMapping`] of that
/// parameter.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParameterWindow {
    /// Whole array at every grid point, which requires a static array shape. Every element start is a constant zero
    /// and the boundary policy is [`BoundaryPolicy::InBounds`].
    WholeArray,

    /// Block whose element start along each axis is a block index times the block extent of that axis. A constant
    /// index becomes a constant start, and every other index is multiplied by a constant equal to the block extent, so
    /// an index that is a grid coordinate or a prefetched dimension produces the forms that
    /// [`BlockMapping::tiling_axes`] recognizes.
    BlockIndices {
        /// Static extents of the block, including any elements that a masked window must exclude.
        block_shape: Vec<usize>,

        /// Required handling of a block that crosses the boundary of its array.
        boundary: BoundaryPolicy,

        /// Block index per array axis.
        indices: Vec<MappingExpression>,
    },

    /// Block whose element start along each axis is an arbitrary expression. [`BlockMapping::tiling_axes`] recognizes
    /// a constant zero start or a mapping input scaled by the block extent. A unit extent admits the input directly.
    ElementStarts {
        /// Static extents of the block, including any elements that a masked window must exclude.
        block_shape: Vec<usize>,

        /// Required handling of a block that crosses the boundary of its array.
        boundary: BoundaryPolicy,

        /// Element start per array axis.
        starts: Vec<MappingExpression>,
    },
}

/// Constructs a [`KernelCallOperation`] over `grid` whose parameters have the given full array types, accesses, and
/// windows, followed by the scalar prefetch values with the rank-0 integer types `prefetch_types`. Each window is
/// lowered into a [`BlockMapping`] whose inputs are the grid coordinates followed by the prefetched dimensions. Those
/// input types are shared by all parameters, and each admits every coordinate that `grid` may execute, so they
/// satisfy the identity and bound checks of [`KernelCallOperation::new_with_prefetch`]. Parameters, grid
/// coordinates, and prefetch values keep their order in the body inputs.
///
/// # Parameters
///
///   - `grid`: Logical [`Grid`] over which the kernel body executes.
///   - `parameters`: Ordered `(type, access, window)` declarations for each array parameter.
///   - `prefetch_types`: Rank-0 integer [`ArrayType`]s of the trailing scalar prefetch inputs.
///
/// # Errors
///
/// Returns [`KernelError::Type`] when a whole array window has a type without a static shape, when an expression
/// references a grid axis or prefetch value that does not exist, or when a constant block index times its block
/// extent overflows [`MAX_DIMENSION_EXTENT`]. [`KernelError::Mapping`] carries [`BlockMappingError::RankMismatch`]
/// when a window's block rank differs from its parameter's array rank, [`BlockMappingError::OutputCountMismatch`] when
/// the number of indices or starts differs from the block rank, or [`BlockMappingError::InvalidBlockExtent`] when a
/// block extent exceeds [`MAX_DIMENSION_EXTENT`]. A dimension operation that rejects its inputs returns
/// [`KernelError::Program`]. Propagates the errors of [`BlockMapping::new`], [`KernelParameter::new`], and
/// [`KernelCallOperation::new_with_prefetch`].
pub fn mapped_call(
    grid: Grid,
    parameters: Vec<(ArrayType, KernelParameterAccess, ParameterWindow)>,
    prefetch_types: Vec<ArrayType>,
) -> Result<KernelCallOperation, KernelError> {
    let mut input_types = grid
        .axes()
        .iter()
        .enumerate()
        .map(|(index, axis)| {
            // A coordinate is at most the maximum extent of its axis minus one, and `Grid::new` guarantees that every
            // dynamic extent has a finite upper bound, which is exclusive.
            let maximum = match axis.extent() {
                Dimension::Static(extent) => *extent,
                Dimension::Dynamic(variable) => variable.bounds().upper().unwrap().saturating_sub(1),
            };
            let name = axis.name().map_or_else(|| format!("grid_axis_{index}"), str::to_string);
            DimensionType::new(name, DimensionBounds::non_negative(Some(maximum.max(1))).unwrap())
        })
        .collect::<Vec<_>>();
    input_types.extend(
        (0..prefetch_types.len())
            .map(|index| DimensionType::new(format!("prefetch_{index}"), DimensionBounds::unbounded())),
    );

    let grid_rank = grid.rank();
    let parameters = parameters
        .into_iter()
        .enumerate()
        .map(|(parameter, (r#type, access, window))| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let inputs = input_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();

            let (block_shape, boundary, starts) = match window {
                ParameterWindow::WholeArray => {
                    let shape = r#type.static_shape().ok_or_else(|| {
                        TypeError::invalid(format!(
                            "kernel parameter {parameter} with a whole array window requires a static shape",
                        ))
                    })?;
                    let starts = (0..shape.rank())
                        .map(|_| Ok(builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0)?))))
                        .collect::<Result<Vec<_>, ProgramError>>()?;
                    (shape.dimensions().to_vec(), BoundaryPolicy::InBounds, starts)
                }
                ParameterWindow::BlockIndices { block_shape, boundary, indices } => {
                    validate_window_shape(r#type.rank(), &block_shape, indices.len())?;
                    let starts = indices
                        .iter()
                        .zip(&block_shape)
                        .map(|(index, &block)| {
                            if let MappingExpression::Constant(index) = index {
                                let start = index
                                    .checked_mul(block)
                                    .filter(|&start| start <= MAX_DIMENSION_EXTENT)
                                    .ok_or_else(|| {
                                        TypeError::invalid(format!(
                                            "kernel parameter {parameter} block index {index} times block extent \
                                             {block} overflows",
                                        ))
                                    })?;
                                let start = DimensionValue::constant(start).map_err(ProgramError::from)?;
                                return Ok(builder.add_constant(ArrayIrValue::Dimension(start)));
                            }

                            let index = lower_mapping_expression(&mut builder, &inputs, grid_rank, index)?;
                            let scale = DimensionValue::constant(block).map_err(ProgramError::from)?;
                            let operation =
                                DimensionMulOperation::new(&atom_dimension_type(&builder, index), &scale.r#type())
                                    .map_err(ProgramError::from)?;
                            let scale = builder.add_constant(ArrayIrValue::Dimension(scale));
                            Ok(builder.add_instruction(operation, vec![], vec![index, scale], None)?[0])
                        })
                        .collect::<Result<Vec<_>, KernelError>>()?;
                    (block_shape, boundary, starts)
                }
                ParameterWindow::ElementStarts { block_shape, boundary, starts } => {
                    validate_window_shape(r#type.rank(), &block_shape, starts.len())?;
                    let starts = starts
                        .iter()
                        .map(|start| lower_mapping_expression(&mut builder, &inputs, grid_rank, start))
                        .collect::<Result<Vec<_>, KernelError>>()?;
                    (block_shape, boundary, starts)
                }
            };

            let rank = starts.len();
            let program = builder.build(starts, vec![Placeholder; inputs.len()], vec![Placeholder; rank])?;
            KernelParameter::new(r#type, access, BlockMapping::new(program, block_shape, boundary)?)
        })
        .collect::<Result<Vec<_>, KernelError>>()?;

    KernelCallOperation::new_with_prefetch(grid, parameters, prefetch_types)
}

/// Reference value or [`ReferenceView`] selection targeted by a kernel tile or memory authoring function.
pub trait KernelReferenceTarget<V: Value<Type = ArrayIrType>> {
    /// Returns the root reference value that receives the access.
    fn root(&self) -> &V;

    /// Returns the ordered [`ArrayReferenceTransform`]s applied before the access.
    fn transforms(&self) -> Vec<ArrayReferenceTransform>;

    /// Returns the dynamic binding values of [`Self::transforms`] in order.
    fn bindings(&self) -> Vec<V>;
}

impl<V: Value<Type = ArrayIrType>> KernelReferenceTarget<V> for V {
    #[inline]
    fn root(&self) -> &V {
        self
    }

    #[inline]
    fn transforms(&self) -> Vec<ArrayReferenceTransform> {
        Vec::new()
    }

    #[inline]
    fn bindings(&self) -> Vec<V> {
        Vec::new()
    }
}

impl<V: Value<Type = ArrayIrType>, R: Typed + KernelReferenceTarget<V>> KernelReferenceTarget<V>
    for ReferenceView<R, ArrayReferenceTransform, V>
{
    #[inline]
    fn root(&self) -> &V {
        self.root().root()
    }

    fn transforms(&self) -> Vec<ArrayReferenceTransform> {
        let mut transforms = self.root().transforms();
        transforms.extend(self.path().transforms().cloned());
        transforms
    }

    fn bindings(&self) -> Vec<V> {
        let mut bindings = self.root().bindings();
        bindings.extend(
            self.path()
                .bound_transforms()
                .iter()
                .flat_map(|bound_transform| bound_transform.bindings().iter().cloned()),
        );
        bindings
    }
}

/// Stages a [`TileLoadOperation`] that loads one masked tile of the reference `source`, translating tile indices into
/// checked element starts with [`DimensionMulOperation`]s. The elements of the tile that lie outside `source` take the
/// fill value `other`.
///
/// Every non-negative tile index is accepted, whether it is a dimension (e.g., a grid coordinate) or an integer scalar
/// array (e.g., a loop index), and a tile that lies entirely beyond `source` contains only `other`. Every index at or
/// beyond the number of tiles that cover an axis selects such a tile, so indices are clamped to that number before
/// multiplication. Dimensions and unsigned scalars whose full range fits a dimension use [`DimensionMinOperation`].
/// Other scalars use [`CompareOperation`] and [`SelectOperation`] before conversion to a dimension. Every tile of a
/// physically empty `source` contains only `other`, and a tile without elements is empty at every index, so the indices
/// of both are clamped to zero. The padding value `other` is converted through [`KernelFill`] to the element type of
/// `source` and takes its memory placement and rank-0 sharding metadata. The clamp preserves the result. It bounds the
/// product of the index and tile extent so the window limit provably fits the canonical dimension width whenever the
/// limit of the first tile beyond `source` (i.e., its start plus the tile extent) fits that width. It does not for a
/// non-empty source that reaches within one tile of that width, which no backend can materialize, or for a tile longer
/// than half that width. In those cases the multiplication or the tile load keeps its runtime check, which reports an
/// index that the clamp could not bound.
///
/// Scalar indices enter the dimension universe through a [`DimensionFromScalarOperation`] refined by
/// [`DimensionFromScalarOperation::with_input_types`], which rejects negative values. The tile load is refined with
/// [`TileLoadOperation::with_input_types`], so it declares no ordered assertion whenever the bounded element starts
/// prove its windows valid.
///
/// # Parameters
///
///   - `context`: Active [`Context`] in which the tile load and index arithmetic are bound.
///   - `source`: Source reference or [`ReferenceView`] with a static referent shape.
///   - `block_shape`: Static extents of the loaded tile.
///   - `indices`: One non-negative dimension or integer scalar tile index per referent axis.
///   - `other`: Padding [`KernelFill`] value converted to the referent element data type.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when `source` is not a statically shaped reference or carries unreduced axes, when
/// `block_shape` or `indices` does not match the referent rank or canonical dimension width, when an index is neither
/// a dimension nor an integer scalar, when `other` cannot convert to the referent element type, or when binding fails.
pub fn tile_load<T: KernelFill, C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>>>(
    context: &C,
    source: &impl KernelReferenceTarget<C::Value>,
    block_shape: impl Into<Vec<usize>>,
    indices: &[C::Value],
    other: T,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>> + From<TileLoadOperation>,
{
    let block_shape = block_shape.into();
    let referent = static_referent(source, ReferenceAccessMode::Read)?;
    let shape = referent.static_shape().unwrap();
    if indices.len() != block_shape.len() || indices.len() != shape.rank() {
        return Err(TypeError::invalid("kernel tile indices and block shape must match the source rank").into());
    }
    let operation =
        TileLoadOperation::new(block_shape.clone(), BoundaryPolicy::Masked)?.with_transforms(source.transforms());
    validate_tile_indices(indices)?;
    let other = scalar_for_type(other.into_scalar(referent.data_type())?, &referent)?;
    let mut inputs = vec![source.root().clone()];
    inputs.extend(stage_tile_starts(context, shape.dimensions(), &block_shape, indices)?);
    inputs.push(context.lift(ArrayIrValue::Array(other))?);
    inputs.extend(source.bindings());
    let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
    let operation = operation.with_input_types(&input_types)?;
    bind_one(context, operation, vec![], &inputs)
}

/// Stages a [`TileStoreOperation`] that writes `value` into one dynamically positioned masked tile of `destination`,
/// translating tile indices into checked element starts with the same clamping and bounds refinement as [`tile_load`].
/// Under [`BoundaryPolicy::Masked`], elements of `value` beyond the edge of `destination` are clipped and leave
/// storage untouched.
///
/// # Parameters
///
///   - `context`: Active [`Context`] in which the tile store and index arithmetic are bound.
///   - `destination`: Destination reference or [`ReferenceView`] with a static referent shape.
///   - `block_shape`: Static extents of the stored tile.
///   - `indices`: One non-negative dimension or integer scalar tile index per referent axis.
///   - `value`: Tile array whose static shape equals `block_shape`.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when `destination` is not a statically shaped reference, when `block_shape` or
/// `indices` does not match the referent rank or canonical dimension width, when an index is neither a dimension nor
/// an integer scalar, or when [`TileStoreOperation::with_input_types`] or binding rejects the store.
pub fn tile_store<C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>>>(
    context: &C,
    destination: &impl KernelReferenceTarget<C::Value>,
    block_shape: impl Into<Vec<usize>>,
    indices: &[C::Value],
    value: &C::Value,
) -> Result<(), ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>> + From<TileStoreOperation>,
{
    let block_shape = block_shape.into();
    let referent = static_referent(destination, ReferenceAccessMode::Write)?;
    let shape = referent.static_shape().unwrap();
    if indices.len() != block_shape.len() || indices.len() != shape.rank() {
        return Err(TypeError::invalid("kernel tile indices and block shape must match the destination rank").into());
    }
    let operation =
        TileStoreOperation::new(block_shape.clone(), BoundaryPolicy::Masked)?.with_transforms(destination.transforms());
    validate_tile_indices(indices)?;
    let mut inputs = vec![destination.root().clone()];
    inputs.extend(stage_tile_starts(context, shape.dimensions(), &block_shape, indices)?);
    inputs.push(value.clone());
    inputs.extend(destination.bindings());
    let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
    let operation = operation.with_input_types(&input_types)?;
    bind_none(context, operation, vec![], &inputs)
}

/// Fill value of a masked kernel tile or memory access (i.e., [`tile_load`], [`masked_load`], [`masked_load_or`], and
/// [`masked_swap`]), which the access converts to the element data type of its referent. Every [`ArrayElement`] is a
/// fill value.
pub trait KernelFill {
    /// Returns this fill value as a rank-0 host array for a referent with the element data type `data_type`, to which
    /// the access converts the result.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError`] if constructing the rank-0 [`Array`] fails, such as [`ProgramError::Type`] when this
    /// fill value is invalid or out of range for `data_type`.
    fn into_scalar(self, data_type: DataType) -> Result<Array, ProgramError>;
}

impl<T: ArrayElement> KernelFill for T {
    #[inline]
    fn into_scalar(self, data_type: DataType) -> Result<Array, ProgramError> {
        let _ = data_type;
        Array::scalar(self)
    }
}

/// Stages a [`MaskedLoadOperation`] that loads the elements of `reference` that `mask` selects and returns `other` for
/// every other element. `mask` is a Boolean array with the shape of the referent, and `other` is converted to the
/// referent element type and staged as a rank-0 constant that a [`BroadcastOperation`] expands to the referent type, so
/// no host tile is allocated while tracing. Inside a kernel call, the interpreter intersects the mask with the window
/// validity, so padding elements of a masked window take the value `other` as well.
///
/// # Parameters
///
///   - `context`: Active [`Context`] in which the masked load and fill broadcast are bound.
///   - `reference`: Source reference or [`ReferenceView`] with a static referent shape.
///   - `mask`: Boolean array with the shape of the selected referent.
///   - `other`: Fill [`KernelFill`] value converted to the referent element data type for inactive elements.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when `reference` is not a statically shaped reference or carries unreduced axes, when
/// `other` cannot convert to the referent element type, or when binding fails.
pub fn masked_load<T: KernelFill, C: Context<Type = ArrayIrType>>(
    context: &C,
    reference: &impl KernelReferenceTarget<C::Value>,
    mask: &C::Value,
    other: T,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>> + From<MaskedLoadOperation>,
{
    let referent = static_referent(reference, ReferenceAccessMode::Read)?;
    let other = broadcast_scalar(context, other.into_scalar(referent.data_type())?, referent)?;
    let operation = MaskedLoadOperation::new().with_transforms(reference.transforms());
    let mut inputs = vec![reference.root().clone(), mask.clone(), other];
    inputs.extend(reference.bindings());
    bind_one(context, operation, vec![], &inputs)
}

/// Stages a [`MaskedLoadOperation`] that loads the whole `reference` under a broadcast constant mask that selects every
/// element, which is the load of a window whose padding elements take the value `other` converted to the referent
/// element type. Inside a kernel call, the interpreter intersects the mask with the window validity, so it reads
/// exactly the valid elements.
///
/// # Parameters
///
///   - `context`: Active [`Context`] in which the masked load, validity mask, and fill broadcast are bound.
///   - `reference`: Source reference or [`ReferenceView`] with a static referent shape.
///   - `other`: Fill [`KernelFill`] value converted to the referent element data type for padding elements.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when `reference` is not a statically shaped reference or carries unreduced axes, when
/// `other` cannot convert to the referent element type, or when binding fails.
pub fn masked_load_or<T: KernelFill, C: Context<Type = ArrayIrType>>(
    context: &C,
    reference: &impl KernelReferenceTarget<C::Value>,
    other: T,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>> + From<MaskedLoadOperation>,
{
    let referent = static_referent(reference, ReferenceAccessMode::Read)?;
    validate_broadcast_shape(&referent)?;
    let other = scalar_for_type(other.into_scalar(referent.data_type())?, &referent)?;
    let mask = full_mask(context, &referent)?;
    let other = broadcast_prepared_scalar(context, other, referent)?;
    let operation = MaskedLoadOperation::new().with_transforms(reference.transforms());
    let mut inputs = vec![reference.root().clone(), mask, other];
    inputs.extend(reference.bindings());
    bind_one(context, operation, vec![], &inputs)
}

/// Stages a [`MaskedStoreOperation`] that writes the elements of `value` that `mask` selects into `reference` and
/// preserves every other element. `value` has the exact referent type, and `mask` is a Boolean array with the referent
/// shape. A store under the [`window_mask`] of the same reference initializes a masked write-only window completely.
///
/// # Parameters
///
///   - `context`: Active [`Context`] in which the masked store is bound.
///   - `reference`: Destination reference or [`ReferenceView`].
///   - `value`: Replacement array matching the exact referent type.
///   - `mask`: Boolean array with the shape of the selected referent.
///
/// # Errors
///
/// Returns the [`ProgramError`] produced when binding the [`MaskedStoreOperation`].
pub fn masked_store<C: Context<Type = ArrayIrType>>(
    context: &C,
    reference: &impl KernelReferenceTarget<C::Value>,
    value: &C::Value,
    mask: &C::Value,
) -> Result<(), ProgramError>
where
    C::Operation: From<MaskedStoreOperation>,
{
    let operation = MaskedStoreOperation::new().with_transforms(reference.transforms());
    let mut inputs = vec![reference.root().clone(), value.clone(), mask.clone()];
    inputs.extend(reference.bindings());
    bind_none(context, operation, vec![], &inputs)
}

/// Stages a [`MaskedSwapOperation`] that replaces the elements of `reference` that `mask` selects with the
/// corresponding elements of `value` and returns their previous values, with `other` converted to the referent element
/// type for every other element. `value` has the exact referent type, `mask` is a Boolean array with the referent
/// shape, and `other` is staged as a rank-0 constant that a [`BroadcastOperation`] expands to the referent type.
///
/// # Parameters
///
///   - `context`: Active [`Context`] in which the masked swap and fill broadcast are bound.
///   - `reference`: Target reference or [`ReferenceView`] with a static referent shape.
///   - `value`: Replacement array matching the exact referent type.
///   - `mask`: Boolean array with the shape of the selected referent.
///   - `other`: Fill [`KernelFill`] value converted to the referent element data type for inactive elements.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when `reference` is not a statically shaped reference or carries unreduced axes, when
/// `other` cannot convert to the referent element type, or when binding fails.
pub fn masked_swap<T: KernelFill, C: Context<Type = ArrayIrType>>(
    context: &C,
    reference: &impl KernelReferenceTarget<C::Value>,
    value: &C::Value,
    mask: &C::Value,
    other: T,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>> + From<MaskedSwapOperation>,
{
    let referent = static_referent(reference, ReferenceAccessMode::ReadWrite)?;
    let other = broadcast_scalar(context, other.into_scalar(referent.data_type())?, referent)?;
    let operation = MaskedSwapOperation::new().with_transforms(reference.transforms());
    let mut inputs = vec![reference.root().clone(), value.clone(), mask.clone(), other];
    inputs.extend(reference.bindings());
    bind_one(context, operation, vec![], &inputs)
}

/// Stages a [`MaskedAtomicAddUpdateOperation`] that atomically adds the elements of `value` that `mask` selects into
/// `reference` and leaves every other element untouched. `value` has the exact numeric referent type, and `mask` is a
/// Boolean array with the referent shape.
///
/// # Parameters
///
///   - `context`: Active [`Context`] in which the masked atomic accumulation is bound.
///   - `reference`: Target reference or [`ReferenceView`].
///   - `value`: Increment array matching the exact numeric referent type.
///   - `mask`: Boolean array with the shape of the selected referent.
///
/// # Errors
///
/// Returns the [`ProgramError`] produced when binding the [`MaskedAtomicAddUpdateOperation`].
pub fn masked_atomic_accumulate<C: Context<Type = ArrayIrType>>(
    context: &C,
    reference: &impl KernelReferenceTarget<C::Value>,
    value: &C::Value,
    mask: &C::Value,
) -> Result<(), ProgramError>
where
    C::Operation: From<MaskedAtomicAddUpdateOperation>,
{
    let operation = MaskedAtomicAddUpdateOperation::new().with_transforms(reference.transforms());
    let mut inputs = vec![reference.root().clone(), value.clone(), mask.clone()];
    inputs.extend(reference.bindings());
    bind_none(context, operation, vec![], &inputs)
}

/// Stages a [`WindowMaskOperation`] that returns which elements of the window of `reference` are valid for the current
/// grid point, as a Boolean array with the referent shape. Every element of an in-bounds window is valid.
///
/// # Errors
///
/// Returns the [`ProgramError`] produced when binding the [`WindowMaskOperation`].
pub fn window_mask<C: Context<Type = ArrayIrType>>(
    context: &C,
    reference: &impl KernelReferenceTarget<C::Value>,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<WindowMaskOperation>,
{
    let operation = WindowMaskOperation::new().with_transforms(reference.transforms());
    let mut inputs = vec![reference.root().clone()];
    inputs.extend(reference.bindings());
    bind_one(context, operation, vec![], &inputs)
}

/// Adds `value` into the window of `reference` in program order. A window with [`BoundaryPolicy::InBounds`] uses a
/// [`ReferenceAddUpdateOperation`]. A window with [`BoundaryPolicy::Masked`] may contain padding that an unmasked read
/// rejects, so it is instead loaded through a [`MaskedLoadOperation`] whose padding elements are zero, added to
/// `value`, and stored back through a [`MaskedStoreOperation`]. Both use one broadcast constant mask that selects every
/// element. Inside a kernel call, the interpreter restricts that mask to the valid elements of the window.
///
/// Under either policy, `value` broadcasts and promotes as in an [`AddOperation`] of the window and `value`, so a
/// rank-0 value, a value with unit extents, or a value with a narrower element type is added to every element of the
/// window. When the referent varies over manual mesh axes that `value` does not vary over and `value` carries no
/// conflicting sharding, [`ParallelVaryOperation`]s first align `value` to those manual axes. The sum must have the
/// exact referent type. A sum with any other type fails during staging with the type error of
/// [`ReferenceAddUpdateOperation`] for an in-bounds window or [`MaskedStoreOperation`] for a masked window.
///
/// # Parameters
///
///   - `context`: Active [`Context`] in which the accumulation operations are bound.
///   - `reference`: Target reference or [`ReferenceView`].
///   - `value`: Increment value added into `reference`.
///   - `boundary`: [`BoundaryPolicy`] of the target window.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when a masked `reference` is not a statically shaped reference or when the sum type
/// does not match the referent type, and the errors of binding the staged operations otherwise.
pub fn accumulate<C: Context<Type = ArrayIrType>>(
    context: &C,
    reference: &impl KernelReferenceTarget<C::Value>,
    value: &C::Value,
    boundary: BoundaryPolicy,
) -> Result<(), ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>> + From<MaskedLoadOperation> + From<MaskedStoreOperation>,
{
    if boundary == BoundaryPolicy::InBounds {
        let transforms = reference.transforms();
        let bindings = reference.bindings();
        let value = if let ArrayIrType::Reference(root_reference) = reference.root().r#type().as_ref() {
            let binding_types = bindings.iter().map(|binding| binding.r#type().into_owned()).collect::<Vec<_>>();
            let binding_type_refs = binding_types.iter().collect::<Vec<_>>();
            match infer_reference_view_type(
                root_reference.referent(),
                &transforms,
                &binding_type_refs,
                ReferenceAccessMode::Accumulate,
            ) {
                Ok(referent) => align_accumulation_value(context, &referent, value)?,
                Err(_) => value.clone(),
            }
        } else {
            value.clone()
        };
        let operation =
            ArrayIrOperation::ReferenceAddUpdate(ReferenceAddUpdateOperation::new().with_transforms(transforms));
        let mut inputs = vec![reference.root().clone(), value];
        inputs.extend(bindings);
        return bind_none(context, operation, vec![], &inputs);
    }

    let referent = static_referent(reference, ReferenceAccessMode::ReadWrite)?;
    let mask = full_mask(context, &referent)?;
    let zero = ArrayIrOperation::<Array>::from(ArrayOperation::Zero(ZeroOperation::new(referent.clone())));
    let zero = bind_one(context, zero, vec![], &[])?;
    let load = MaskedLoadOperation::new().with_transforms(reference.transforms());
    let mut load_inputs = vec![reference.root().clone(), mask.clone(), zero];
    load_inputs.extend(reference.bindings());
    let current = bind_one(context, load, vec![], &load_inputs)?;
    let value = align_accumulation_value(context, &referent, value)?;
    let sum =
        bind_one(context, ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())), vec![], &[current, value])?;
    masked_store(context, reference, &sum, &mask)
}

/// Stages a [`ScratchOperation`] that allocates logically uninitialized storage with the canonical element type of
/// `T`, the static shape `shape`, and a minimum native alignment of `alignment` bytes, scoped to the enclosing kernel
/// region. The natural alignment of `T` is `align_of::<T>()`.
///
/// # Errors
///
/// Returns [`ProgramError::Custom`] holding [`KernelMemoryError::InvalidAlignment`] when `alignment` is not a positive
/// power of two, and the errors of constructing or binding the operation otherwise.
pub fn scratch<T: ArrayElement, C: Context<Type = ArrayIrType>>(
    context: &C,
    shape: impl Into<Vec<usize>>,
    alignment: usize,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ScratchOperation>,
{
    let operation = match ScratchOperation::new(ArrayType::new_static(T::data_type(), shape), alignment) {
        Ok(operation) => operation,
        Err(KernelMemoryError::Program(error)) => return Err(error),
        Err(error) => return Err(ProgramError::custom(error)),
    };
    bind_one(context, operation, vec![], &[])
}

/// Stages an [`AsyncCopyOperation`] that starts copying `source` into `destination` and returns its completion token,
/// which a [`wait`] in the same region must consume. Until then, `source` may be read but not changed, and
/// `destination` may not be accessed.
///
/// # Errors
///
/// Returns the [`ProgramError`] produced when binding the [`AsyncCopyOperation`].
pub fn async_copy<C: Context<Type = ArrayIrType>>(
    context: &C,
    source: &impl KernelReferenceTarget<C::Value>,
    destination: &impl KernelReferenceTarget<C::Value>,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<AsyncCopyOperation>,
{
    let operation = AsyncCopyOperation::new()
        .with_source_transforms(source.transforms())
        .with_destination_transforms(destination.transforms());
    let mut inputs = vec![source.root().clone(), destination.root().clone()];
    inputs.extend(source.bindings());
    inputs.extend(destination.bindings());
    bind_one(context, operation, vec![], &inputs)
}

/// Stages a [`WaitOperation`] that completes the [`async_copy`] that returned `token`, after which its destination is
/// initialized.
///
/// # Errors
///
/// Returns the [`ProgramError`] produced when binding the [`WaitOperation`].
pub fn wait<C: Context<Type = ArrayIrType>>(context: &C, token: &C::Value) -> Result<(), ProgramError>
where
    C::Operation: From<WaitOperation>,
{
    bind_none(context, WaitOperation, vec![], std::slice::from_ref(token))
}

/// Compares the dimension `dimension` with the constant `constant` according to `direction` through a
/// [`CompareOperation`] in `context` and returns a rank-0 Boolean array. The constant is a lifted dimension constant
/// and the comparison is always staged, so a comparison of a grid coordinate with zero (e.g., `k == 0` on a sequential
/// axis) has the form that [`validate_kernel_initialization`](crate::initialization::validate_kernel_initialization)
/// recognizes as the first step of that axis.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when `constant` exceeds [`MAX_DIMENSION_EXTENT`] or `dimension` is not a dimension,
/// and the errors of lifting or binding otherwise.
pub fn compare_dimension<C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>>>(
    context: &C,
    dimension: &C::Value,
    direction: ComparisonDirection,
    constant: usize,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let constant = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(constant)?))?;
    bind_one(
        context,
        ArrayIrOperation::<Array>::Compare(CompareOperation::new(direction)),
        vec![],
        &[dimension.clone(), constant],
    )
}

/// Returns a [`ReferenceView`] of `reference` that selects one static range of elements per axis of its referent,
/// where `None` selects a whole axis. `reference` may be a root reference or an existing [`ReferenceView`], whose
/// ordered transforms and bindings are preserved ahead of the new slice. Constructing the view stages nothing.
/// Accesses through the [`ReferenceRead`](ryft_core::ReferenceRead), [`ReferenceWrite`](ryft_core::ReferenceWrite),
/// [`ReferenceSwap`](ryft_core::ReferenceSwap), and [`ReferenceAddUpdate`](ryft_core::ReferenceAddUpdate) capabilities
/// of the view, as well as the tile and masked memory functions of this module, apply the combined transform path to
/// the root reference.
///
/// # Parameters
///
///   - `reference`: Root reference or existing [`ReferenceView`] with a static referent shape.
///   - `ranges`: One static element range per referent axis, or `None` for the full extent of that axis.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when `reference` is not a reference with a static referent shape, when the number
/// of ranges differs from the referent rank, when a range is decreasing, or when a range exceeds its axis.
pub fn reference_slice<V: Value<Type = ArrayIrType>>(
    reference: &impl KernelReferenceTarget<V>,
    ranges: &[Option<Range<usize>>],
) -> Result<ReferenceView<V, ArrayReferenceTransform, V>, ProgramError> {
    let referent = static_referent(reference, ReferenceAccessMode::Read)?;
    let shape = referent.static_shape().unwrap();
    if ranges.len() != shape.rank() {
        return Err(TypeError::invalid(format!(
            "kernel slice has {} ranges but its reference has rank {}",
            ranges.len(),
            shape.rank(),
        ))
        .into());
    }
    let axes = ranges
        .iter()
        .zip(shape.dimensions())
        .map(|(range, &extent)| {
            let range = range.clone().unwrap_or(0..extent);
            let size = range.end.checked_sub(range.start).ok_or_else(|| {
                TypeError::invalid(format!("kernel slice range `{}..{}` is decreasing", range.start, range.end))
            })?;
            Ok(ArraySliceAxis::new(range.start, size, 1))
        })
        .collect::<Result<Vec<_>, ProgramError>>()?;

    let mut view = ReferenceView::new(reference.root().clone())?;
    let mut bindings = reference.bindings().into_iter();
    for transform in reference.transforms() {
        let binding_count = transform.binding_count();
        let transform_bindings = bindings.by_ref().take(binding_count).collect::<Vec<_>>();
        if transform_bindings.len() != binding_count {
            return Err(TypeError::invalid("reference target transform bindings do not match its transforms").into());
        }
        view = view.with_bound_transform(transform, transform_bindings)?;
    }
    if bindings.next().is_some() {
        return Err(TypeError::invalid("reference target has trailing transform bindings").into());
    }
    view.with_bound_transform(ArrayReferenceTransform::Slice { axes }, vec![])
}

/// Stages a bounded range loop with explicit carried values through a [`WhileOperation`], whose condition compares the
/// index with the end of the range through a [`CompareOperation`] and whose body increments the index through an
/// [`AddOperation`]. The body is traced exactly once even for an empty range. Its index is an ordinary signed 64-bit
/// scalar array, so callers use a [`DimensionFromScalarOperation`] when an indexing operation needs a dimension value.
///
/// # Parameters
///
///   - `context`: Active [`StagingContext`] in which the loop condition, body, and [`WhileOperation`] are staged.
///   - `range`: Half-open iteration range whose bounds fit in `i64`.
///   - `inputs`: Initial carried values threaded through each iteration.
///   - `function`: Body closure receiving the scalar `i64` loop index and the carried values of the current step.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when `range.start` or `range.end` exceeds `i64::MAX`, and the errors of tracing or
/// binding the [`WhileOperation`] otherwise.
pub fn for_loop<C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>>, F>(
    context: &C,
    range: Range<usize>,
    inputs: Vec<C::Value>,
    function: F,
) -> Result<Vec<C::Value>, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
    F: FnOnce(
        Tracer<NestedTracingContext<C>>,
        Vec<Tracer<NestedTracingContext<C>>>,
    ) -> Result<Vec<Tracer<NestedTracingContext<C>>>, ProgramError>,
{
    let start = i64::try_from(range.start)
        .map_err(|_| TypeError::invalid("kernel range start exceeds the signed 64-bit index domain"))?;
    let end = i64::try_from(range.end)
        .map_err(|_| TypeError::invalid("kernel range end exceeds the signed 64-bit index domain"))?;

    let index = context.lift(ArrayIrValue::Array(Array::scalar(start)?))?;
    let mut state = vec![index];
    state.extend(inputs);
    let types = state.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>();

    let (_, condition) = NestedTracingContext::trace(
        context.clone(),
        |state: Vec<_>| {
            let context = state[0].context();
            let end = context.lift(ArrayIrValue::Array(Array::scalar(end)?))?;
            context.bind(
                ArrayIrOperation::from(ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan))),
                vec![],
                &[state[0].clone(), end],
            )
        },
        types.clone(),
    )?;

    let (_, body) = NestedTracingContext::trace(
        context.clone(),
        |mut state: Vec<_>| {
            let index = state.remove(0);
            let values = function(index.clone(), state)?;
            let context = index.context();
            let one = context.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
            let mut next = context.bind(
                ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                vec![],
                &[index.clone(), one],
            )?;
            check_count!("output", next, 1, ProgramError);
            next.extend(values);
            Ok(next)
        },
        types,
    )?;

    let mut outputs = context.bind(
        ArrayIrOperation::<Array>::While(
            WhileOperation::new().with_iteration_bound(range.end.saturating_sub(range.start).max(1))?,
        ),
        vec![condition, body],
        &state,
    )?;
    check_count!("output", outputs, state.len(), ProgramError);
    outputs.remove(0);
    Ok(outputs)
}

/// Constructs a statically shaped zero tile with the canonical element type of `T`. The active context records the
/// ordinary [`ZeroOperation`], and no host tile is allocated while tracing. Shape and placement validation remain with
/// the canonical array type and operation.
///
/// # Errors
///
/// Returns the [`ProgramError`] produced when binding the [`ZeroOperation`].
pub fn zeros<T: ArrayElement, C: Context<Type = ArrayIrType>>(
    context: &C,
    shape: impl Into<Vec<usize>>,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let operation = ArrayIrOperation::<Array>::from(ArrayOperation::Zero(ZeroOperation::new(ArrayType::new_static(
        T::data_type(),
        shape,
    ))));
    bind_one(context, operation, Vec::new(), &[])
}

/// Constructs a statically shaped tile of ones with the canonical element type of `T` through the ordinary
/// [`OneOperation`], without allocating a host tile while tracing.
///
/// # Errors
///
/// Returns the [`ProgramError`] produced when binding the [`OneOperation`].
pub fn ones<T: ArrayElement, C: Context<Type = ArrayIrType>>(
    context: &C,
    shape: impl Into<Vec<usize>>,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let operation = ArrayIrOperation::<Array>::from(ArrayOperation::One(OneOperation::new(ArrayType::new_static(
        T::data_type(),
        shape,
    ))));
    bind_one(context, operation, Vec::new(), &[])
}

/// Constructs a statically shaped tile whose elements all equal `value`, with the canonical element type of `T`. The
/// value is staged as a rank-0 [`ConstantOperation`] and expanded by a [`BroadcastOperation`], so no host tile is
/// allocated while tracing.
///
/// # Errors
///
/// Returns the [`ProgramError`] produced when constructing or binding the scalar constant and broadcast.
pub fn full<T: ArrayElement, C: Context<Type = ArrayIrType>>(
    context: &C,
    shape: impl Into<Vec<usize>>,
    value: T,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    broadcast_scalar(context, Array::scalar(value)?, ArrayType::new_static(T::data_type(), shape))
}

/// Constructs a statically shaped tile with the canonical element type of `T` whose elements count up from zero along
/// `axis` and are constant along every other axis, through the ordinary [`IotaOperation`]. For example,
/// `iota::<i32, _>(context, [n], 0)` stages the vector `[0, 1, ..., n - 1]`.
///
/// # Errors
///
/// Returns the [`ProgramError`] produced when constructing or binding the [`IotaOperation`].
pub fn iota<T: ArrayElement, C: Context<Type = ArrayIrType>>(
    context: &C,
    shape: impl Into<Vec<usize>>,
    axis: usize,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let operation = IotaOperation::new(ArrayType::new_static(T::data_type(), shape), axis)?;
    let operation = ArrayIrOperation::<Array>::from(ArrayOperation::Iota(operation));
    bind_one(context, operation, Vec::new(), &[])
}

/// Multiplies two rank-2 tiles through [`Dot::dot`] with [`DotDimensionNumbers::matmul`], retaining its data type,
/// contraction, accumulation, sharding, manual variation alignment, and numerical contracts. Incompatible tiles return
/// the existing type diagnostic rather than panicking.
///
/// # Errors
///
/// Returns the [`ProgramError`] of [`Dot::dot`].
pub fn dot<V: Dot>(left: &V, right: &V) -> Result<V, ProgramError> {
    left.dot(right, &DotDimensionNumbers::matmul())
}

/// Returns one static array extent for generated shape metadata after checking the axis index and static extent.
/// This checked helper prevents indexing panics in the metadata expressions of an annotated kernel.
#[doc(hidden)]
pub fn static_extent(r#type: &ArrayType, axis: usize) -> Result<usize, KernelError> {
    let dimension =
        r#type.shape().dimensions().get(axis).ok_or_else(|| {
            KernelError::Type(TypeError::invalid("kernel shape metadata axis exceeds the input rank"))
        })?;
    match dimension {
        Dimension::Static(extent) => Ok(*extent),
        Dimension::Dynamic(_) => {
            Err(KernelError::Type(TypeError::invalid("kernel shape metadata requires a static axis extent")))
        }
    }
}

/// Constructs a [`KernelCallOperation`] on a parallel grid with one point per output tile, with read-only inputs whose
/// windows are their whole arrays and a write-only output whose mapped windows are disjoint. Every mapping consumes the
/// same canonical grid coordinate signature. Input mappings ignore those coordinates, so the full input references
/// remain available for dynamically selected loads inside the body. The call is constructed by [`mapped_call`], with
/// the grid coordinates as the block indices of the output. The output is the parameter at `output_index` and the
/// inputs keep their order around it, so the body references of an annotated kernel follow its declaration order.
#[doc(hidden)]
pub fn tiled_call(
    input_types: &[ArrayType],
    output_type: ArrayType,
    output_index: usize,
    block_shape: Vec<usize>,
    boundary: BoundaryPolicy,
) -> Result<KernelCallOperation, KernelError> {
    if output_index > input_types.len() {
        return Err(TypeError::invalid("kernel output index exceeds its parameter count").into());
    }
    let output_shape = output_type
        .static_shape()
        .ok_or_else(|| TypeError::invalid("kernel output tiling requires a static shape"))?;
    if output_type.rank() != block_shape.len() {
        return Err(TypeError::invalid("kernel output tile rank must equal its array rank").into());
    }
    if block_shape.contains(&0) {
        return Err(TypeError::invalid("kernel output tile extents must be positive").into());
    }
    let extents = output_shape
        .dimensions()
        .iter()
        .zip(&block_shape)
        .map(|(&extent, &block)| shape_div_ceil(extent, block))
        .collect::<Result<Vec<_>, _>>()?;
    let grid = Grid::new(extents.iter().map(|&extent| GridAxis::new(extent, GridExecution::Parallel)).collect())?;
    let mut parameters = input_types
        .iter()
        .map(|r#type| (r#type.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray))
        .collect::<Vec<_>>();
    let indices = (0..extents.len()).map(MappingExpression::GridCoordinate).collect();
    let window = ParameterWindow::BlockIndices { block_shape, boundary, indices };
    parameters.insert(output_index, (output_type, KernelParameterAccess::WriteOnly, window));
    mapped_call(grid, parameters, vec![])
}

/// Returns the ceiling of `extent` divided by `divisor` for static kernel shape metadata, rejecting a zero divisor.
#[doc(hidden)]
pub fn shape_div_ceil(extent: usize, divisor: usize) -> Result<usize, KernelError> {
    if divisor == 0 {
        return Err(KernelError::Type(TypeError::invalid("kernel shape ceiling division requires a positive divisor")));
    }
    Ok(extent.div_ceil(divisor))
}

/// Returns `left operator right` for static kernel shape metadata, where `operator` is one of `+`, `-`, `*`, `/`, and
/// `%`, rejecting arithmetic that overflows or divides by zero.
#[doc(hidden)]
pub fn shape_arithmetic(left: usize, operator: char, right: usize) -> Result<usize, KernelError> {
    let result = match operator {
        '+' => left.checked_add(right),
        '-' => left.checked_sub(right),
        '*' => left.checked_mul(right),
        '/' => left.checked_div(right),
        '%' => left.checked_rem(right),
        _ => {
            return Err(KernelError::Type(TypeError::invalid(format!(
                "unsupported kernel shape metadata operator `{operator}`",
            ))));
        }
    };
    result.ok_or_else(|| {
        let failure = if right == 0 && matches!(operator, '/' | '%') { "divides by zero" } else { "overflows" };
        KernelError::Type(TypeError::invalid(format!(
            "kernel shape metadata arithmetic `{left} {operator} {right}` {failure}",
        )))
    })
}

/// Unsuffixed scalar literal of an annotated kernel body. It holds the value that the source spells, because the
/// element data type that represents it is only known where the kernel is staged (e.g., once
/// [`scalar_literal_for_type`] sees the other input of its operation). [`scalar_literal_for_data_type`] is the only
/// conversion of such a literal to an element data type.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ScalarLiteral {
    /// Integer literal as its decimal spelling without digit separators, which may be negated. The spelling is kept
    /// because a floating-point element type represents integers that no Rust integer type holds.
    Integer(&'static str),

    /// Floating-point literal as its decimal spelling without digit separators, which may be negated. The spelling is
    /// kept because rounding it to `f64` first would round a literal that takes a narrower format twice.
    FloatingPoint(&'static str),
}

impl KernelFill for ScalarLiteral {
    #[inline]
    fn into_scalar(self, data_type: DataType) -> Result<Array, ProgramError> {
        scalar_literal_for_data_type(self, data_type)
    }
}

/// Converts the unsuffixed scalar `literal` of an annotated kernel body to the element data type, memory placement,
/// and rank-0 sharding metadata of `r#type`, the type of the other input of its operation, as [`broadcast_scalar`] does
/// for fill values. An integer literal takes any numeric element data type and a floating-point literal takes any
/// floating-point or complex element data type. Every other `literal`, including one whose other input is not an
/// array (e.g., a dimension), takes its default Rust type (i.e., `i32` or `f64`). The literal is converted to the
/// element data type that it takes by [`scalar_literal_for_data_type`].
///
/// # Errors
///
/// Returns the errors of [`scalar_literal_for_data_type`] for the element data type that `literal` takes.
#[doc(hidden)]
pub fn scalar_literal_for_type(literal: ScalarLiteral, r#type: &ArrayIrType) -> Result<Array, ProgramError> {
    let (default, array_type) = match (literal, r#type) {
        (ScalarLiteral::Integer(_), ArrayIrType::Array(r#type)) if r#type.data_type().is_numeric() => {
            (DataType::I32, Some(r#type))
        }
        (ScalarLiteral::FloatingPoint(_), ArrayIrType::Array(r#type))
            if r#type.data_type().is_floating_point() || r#type.data_type().is_complex() =>
        {
            (DataType::F64, Some(r#type))
        }
        (ScalarLiteral::Integer(_), _) => (DataType::I32, None),
        (ScalarLiteral::FloatingPoint(_), _) => (DataType::F64, None),
    };
    let scalar = scalar_literal_for_data_type(literal, array_type.map_or(default, ArrayType::data_type))?;
    match array_type {
        Some(r#type) => scalar_for_type(scalar, r#type),
        None => Ok(scalar),
    }
}

/// Converts the unsuffixed scalar `literal` of an annotated kernel body to a rank-0 host array with the element data
/// type `data_type`. This is the conversion of every such literal that takes its element data type from its context
/// (i.e., an input next to an array, a fill value of a masked access, and the input of a cast), so that a literal has
/// the same value wherever it is written.
///
///   - An integer literal that takes an integer element data type keeps its exact value.
///   - A literal that takes a floating-point or complex element data type is rounded once, to the nearest value of
///     that format, as [`float_literal_for_data_type`] describes. An integer literal is not limited by any Rust
///     integer type there, and an integer zero has no sign (i.e., `-0` is `0`, unlike `-0.0`).
///   - Every other conversion (e.g., a floating-point literal that fills integer storage) converts the `f64` nearest to
///     the literal, like the same literal with an `f64` suffix.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when an integer `literal` is out of the range of the integer `data_type`, which would
/// otherwise wrap (e.g., `256` for `u8`), and when `literal` is not a decimal literal of its kind.
#[doc(hidden)]
pub fn scalar_literal_for_data_type(literal: ScalarLiteral, data_type: DataType) -> Result<Array, ProgramError> {
    let spelling = match literal {
        ScalarLiteral::Integer(spelling) => {
            let magnitude = spelling.strip_prefix('-').unwrap_or(spelling);
            if magnitude.is_empty() || !magnitude.bytes().all(|digit| digit.is_ascii_digit()) {
                return Err(TypeError::invalid(format!("invalid kernel integer literal `{spelling}`")).into());
            }
            if data_type.is_integer() {
                let bit_width = data_type.bit_width() as u32;
                let range = if data_type.is_signed() {
                    -(1i128 << (bit_width - 1))..=(1i128 << (bit_width - 1)) - 1
                } else {
                    0..=(1i128 << bit_width) - 1
                };
                // Every integer element type fits in an `i128`, so a literal that does not is out of range as well.
                let value = spelling.parse::<i128>().ok().filter(|value| range.contains(value)).ok_or_else(|| {
                    TypeError::invalid(format!(
                        "kernel literal `{spelling}` is out of range for the element data type `{data_type}`",
                    ))
                })?;
                let scalar = if value < 0 { Array::scalar(value as i64)? } else { Array::scalar(value as u64)? };
                return scalar.converted_to(data_type);
            }
            // An integer zero has no sign, so its negation is not the negative zero of a floating-point format.
            if magnitude.bytes().all(|digit| digit == b'0') { magnitude } else { spelling }
        }
        ScalarLiteral::FloatingPoint(spelling) => spelling,
    };
    Array::scalar(float_literal_for_data_type(spelling, data_type)?)?.converted_to(data_type)
}

/// Validates the block rank, output count, and extents before lowering any index or start expressions.
fn validate_window_shape(
    array_rank: usize,
    block_shape: &[usize],
    expression_count: usize,
) -> Result<(), BlockMappingError> {
    let block_rank = block_shape.len();
    if block_rank != array_rank {
        return Err(BlockMappingError::RankMismatch { block_rank, array_rank });
    }
    BlockMapping::validate_block_shape(block_shape, expression_count)
}

/// Lowers `expression` into `builder`, whose inputs `inputs` are the grid coordinates followed by the prefetched
/// dimensions, and returns the atom that holds its value. Leaves add no instructions, and every operation adds exactly
/// one unfolded dimension instruction, so the mapping keeps the structure that [`BlockMapping::tiling_axes`] inspects.
fn lower_mapping_expression(
    builder: &mut ProgramBuilder<ArrayIrValue<Array>, ArrayIrOperation<Array>>,
    inputs: &[AtomId],
    grid_rank: usize,
    expression: &MappingExpression,
) -> Result<AtomId, KernelError> {
    let (left, right) = match expression {
        MappingExpression::GridCoordinate(axis) => {
            if *axis >= grid_rank {
                return Err(TypeError::invalid(format!(
                    "kernel mapping expression references grid axis {axis}, but the grid has rank {grid_rank}",
                ))
                .into());
            }
            return Ok(inputs[*axis]);
        }
        MappingExpression::Prefetch(index) => {
            return inputs[grid_rank..].get(*index).copied().ok_or_else(|| {
                TypeError::invalid(format!(
                    "kernel mapping expression references scalar prefetch {index}, but the call has {} scalar \
                     prefetch values",
                    inputs.len() - grid_rank,
                ))
                .into()
            });
        }
        MappingExpression::Constant(value) => {
            let value = DimensionValue::constant(*value).map_err(ProgramError::from)?;
            return Ok(builder.add_constant(ArrayIrValue::Dimension(value)));
        }
        MappingExpression::Add(left, right)
        | MappingExpression::Sub(left, right)
        | MappingExpression::SaturatingSub(left, right)
        | MappingExpression::Mul(left, right)
        | MappingExpression::Div(left, right)
        | MappingExpression::Rem(left, right)
        | MappingExpression::Min(left, right)
        | MappingExpression::Max(left, right) => (left, right),
    };
    let left = lower_mapping_expression(builder, inputs, grid_rank, left)?;
    let right = lower_mapping_expression(builder, inputs, grid_rank, right)?;
    let (left_type, right_type) = (atom_dimension_type(builder, left), atom_dimension_type(builder, right));
    let operation = match expression {
        MappingExpression::Add(..) => DimensionAddOperation::new(&left_type, &right_type).map(ArrayIrOperation::from),
        MappingExpression::Sub(..) => DimensionSubOperation::new(&left_type, &right_type).map(ArrayIrOperation::from),
        MappingExpression::SaturatingSub(..) => Ok(ArrayIrOperation::from(SaturatingSubOperation::new())),
        MappingExpression::Mul(..) => DimensionMulOperation::new(&left_type, &right_type).map(ArrayIrOperation::from),
        MappingExpression::Div(..) => DimensionDivOperation::new(&left_type, &right_type).map(ArrayIrOperation::from),
        MappingExpression::Rem(..) => DimensionRemOperation::new(&left_type, &right_type).map(ArrayIrOperation::from),
        MappingExpression::Min(..) => DimensionMinOperation::new(&left_type, &right_type).map(ArrayIrOperation::from),
        MappingExpression::Max(..) => DimensionMaxOperation::new(&left_type, &right_type).map(ArrayIrOperation::from),
        MappingExpression::GridCoordinate(_) | MappingExpression::Prefetch(_) | MappingExpression::Constant(_) => {
            unreachable!()
        }
    }
    .map_err(ProgramError::from)?;
    Ok(builder.add_instruction(operation, vec![], vec![left, right], None)?[0])
}

/// Returns the dimension type of an atom of a mapping program, all of whose atoms are dimensions.
fn atom_dimension_type(
    builder: &ProgramBuilder<ArrayIrValue<Array>, ArrayIrOperation<Array>>,
    atom: AtomId,
) -> DimensionType {
    let ArrayIrType::Dimension(r#type) = builder.atoms()[atom.index()].r#type().into_owned() else { unreachable!() };
    r#type
}

/// Returns the referent type selected by `reference` for `mode`, requiring a static referent shape.
fn static_referent<V: Value<Type = ArrayIrType>>(
    reference: &impl KernelReferenceTarget<V>,
    mode: ReferenceAccessMode,
) -> Result<ArrayType, ProgramError> {
    let root_type = reference.root().r#type();
    let ArrayIrType::Reference(root_reference) = root_type.as_ref() else {
        return Err(
            TypeError::invalid(format!("kernel memory access requires a reference but got `{root_type}`")).into()
        );
    };
    let transforms = reference.transforms();
    let bindings = reference.bindings();
    let binding_types = bindings.iter().map(|binding| binding.r#type().into_owned()).collect::<Vec<_>>();
    let binding_type_refs = binding_types.iter().collect::<Vec<_>>();
    let referent = infer_reference_view_type(root_reference.referent(), &transforms, &binding_type_refs, mode)?;
    if referent.static_shape().is_none() {
        return Err(TypeError::invalid(format!(
            "kernel memory access requires a static referent shape but got `{referent}`"
        ))
        .into());
    }
    Ok(referent)
}

/// Validates that every tile index in `indices` is a dimension or a rank-0 integer array before staging clamps.
fn validate_tile_indices<V: Typed<Type = ArrayIrType>>(indices: &[V]) -> Result<(), ProgramError> {
    for index in indices {
        match index.r#type().as_ref() {
            ArrayIrType::Dimension(_) => {}
            ArrayIrType::Array(r#type) if r#type.rank() == 0 && r#type.data_type().is_integer() => {}
            _ => {
                return Err(TypeError::invalid("kernel tile index must be a dimension or integer scalar array").into());
            }
        }
    }
    Ok(())
}

/// Clamps `indices` to the tile count along each axis and multiplies each clamped tile index by its `block_shape`
/// extent to produce bounded element starts for [`tile_load`] and [`tile_store`].
fn stage_tile_starts<C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>>>(
    context: &C,
    referent_dimensions: &[usize],
    block_shape: &[usize],
    indices: &[C::Value],
) -> Result<Vec<C::Value>, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let empty = referent_dimensions.contains(&0) || block_shape.contains(&0);
    let mut starts = Vec::with_capacity(indices.len());
    for (axis, index) in indices.iter().enumerate() {
        // Every index at or beyond `limit` selects a tile that lies entirely beyond the referent. A tile without
        // elements is empty at every index, and every tile of a physically empty referent is empty, so both clamp
        // every index along every axis to zero. This also keeps the start of the first tile beyond a referent axis
        // whose extent is near the canonical dimension width, or of a very long tile axis, from exceeding that width.
        let limit = if empty { 0 } else { referent_dimensions[axis].div_ceil(block_shape[axis]) };

        let dimension = match index.r#type().as_ref() {
            ArrayIrType::Dimension(_) => index.clone(),
            ArrayIrType::Array(r#type) if r#type.rank() == 0 && r#type.data_type().is_integer() => {
                // Decode unsigned indices over their entire range when it fits a dimension. The conversion is then
                // provably infallible from its input type alone, even when the tile count is much smaller. Clamp the
                // resulting dimension below. Wider integers need the scalar clamp, and signed indices still require
                // the conversion to reject negative values.
                let data_type = r#type.data_type();
                let magnitude_bits = data_type.bit_width() - usize::from(data_type.is_signed());
                let maximum_index = (1u128 << magnitude_bits) - 1;
                let scalar_limit = if data_type.is_unsigned() && maximum_index <= MAX_DIMENSION_EXTENT as u128 {
                    limit.max(maximum_index as usize)
                } else {
                    limit
                };
                let index = if (scalar_limit as u128) < maximum_index {
                    let typed_limit = Array::scalar(scalar_limit as u64)?.converted_to(data_type)?;
                    let typed_limit = Array::from_logical_bytes(r#type.clone(), &typed_limit.logical_bytes())?;
                    let typed_limit = context.lift(ArrayIrValue::Array(typed_limit))?;
                    let below = bind_one(
                        context,
                        ArrayIrOperation::from(ArrayOperation::Compare(CompareOperation::new(
                            ComparisonDirection::LessThan,
                        ))),
                        vec![],
                        &[index.clone(), typed_limit.clone()],
                    )?;
                    let operation = ArrayIrOperation::<Array>::from(ArrayOperation::Select(SelectOperation::new()));
                    bind_one(context, operation, vec![], &[below, index.clone(), typed_limit])?
                } else {
                    index.clone()
                };

                let bounds = DimensionBounds::new(0, scalar_limit.checked_add(1))?;
                let variable = DimensionVariable::new(format!("tile_index_{axis}"), bounds);
                let index_type = index.r#type().into_owned();
                let operation = DimensionFromScalarOperation::new(variable.into())
                    .with_input_types(std::slice::from_ref(&index_type))?;
                bind_one(context, ArrayIrOperation::DimensionFromScalar(operation), vec![], &[index])?
            }
            _ => {
                return Err(TypeError::invalid("kernel tile index must be a dimension or integer scalar array").into());
            }
        };

        let dimension_type = dimension.r#type();
        let ArrayIrType::Dimension(dimension_type) = dimension_type.as_ref() else { unreachable!() };
        let dimension = if dimension_type.maximum_extent().is_some_and(|maximum| maximum <= limit) {
            dimension
        } else {
            let limit = DimensionValue::constant(limit)?;
            let operation = DimensionMinOperation::new(dimension_type, limit.r#type().as_ref())?;
            let limit = context.lift(ArrayIrValue::Dimension(limit))?;
            bind_one(context, ArrayIrOperation::from(operation), vec![], &[dimension, limit])?
        };
        let scale_value = DimensionValue::constant(block_shape[axis])?;
        let dimension_type = dimension.r#type();
        let ArrayIrType::Dimension(dimension_type) = dimension_type.as_ref() else { unreachable!() };
        let operation = DimensionMulOperation::new(dimension_type, scale_value.r#type().as_ref())?;
        let scale = context.lift(ArrayIrValue::Dimension(scale_value))?;
        starts.push(bind_one(context, ArrayIrOperation::from(operation), vec![], &[dimension, scale])?);
    }
    Ok(starts)
}

/// Converts the rank-0 scalar `value` to the element data type, memory placement, and rank-0 sharding metadata of
/// `r#type`, rejecting unreduced shardings because a constant scalar cannot represent an unreduced partial sum.
fn scalar_for_type(value: Array, r#type: &ArrayType) -> Result<Array, ProgramError> {
    if r#type.sharding().is_some_and(|sharding| !sharding.unreduced_axes().is_empty()) {
        return Err(
            TypeError::invalid(format!("cannot stage a scalar constant for unreduced array type `{type}`")).into()
        );
    }
    let value = value.converted_to(r#type.data_type())?;
    let sharding = r#type
        .sharding()
        .map(|sharding| sharding.with_dimensions(Vec::new()))
        .transpose()
        .map_err(TypeError::from)?;
    let value_type = value
        .r#type()
        .into_owned()
        .with_memory(r#type.memory())
        .with_sharding(sharding)
        .map_err(TypeError::from)?;
    Array::from_logical_bytes(value_type, &value.logical_bytes())
}

/// Validates that no static axis extent of `r#type` exceeds [`MAX_DIMENSION_EXTENT`] before broadcasting to it.
fn validate_broadcast_shape(r#type: &ArrayType) -> Result<(), ProgramError> {
    if r#type
        .shape()
        .dimensions()
        .iter()
        .any(|dimension| matches!(dimension, Dimension::Static(extent) if *extent > MAX_DIMENSION_EXTENT))
    {
        return Err(TypeError::invalid(format!(
            "array shape `{}` exceeds the canonical dimension width",
            r#type.shape(),
        ))
        .into());
    }
    Ok(())
}

/// Stages an already converted rank-0 `value` (i.e., one produced by [`scalar_for_type`]) as a [`ConstantOperation`]
/// and expands it to `r#type` with a [`BroadcastOperation`].
fn broadcast_prepared_scalar<C: Context<Type = ArrayIrType>>(
    context: &C,
    value: Array,
    r#type: ArrayType,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let constant = ArrayIrOperation::<Array>::from(ArrayOperation::Constant(ConstantOperation::new(value)));
    let constant = bind_one(context, constant, Vec::new(), &[])?;
    let broadcast =
        ArrayIrOperation::<Array>::from(ArrayOperation::Broadcast(BroadcastOperation::new(r#type, Vec::new())));
    bind_one(context, broadcast, Vec::new(), &[constant])
}

/// Stages the rank-0 array `value` as a [`ConstantOperation`] and expands it to `r#type` with a [`BroadcastOperation`],
/// whose canonical type rules check the data type and memory placement and keep the shape, layout, and sharding of
/// `r#type`. The constant takes the element data type and memory placement of `r#type` and a rank-0 sharding with the
/// mesh, reduced axes, and varying manual axes of `r#type`, while rejecting unreduced axes. Every element of the result
/// has the exact encoding of the converted scalar. No host array of the shape of `r#type` is allocated, and an
/// interpreter that materializes the result checks its storage size.
fn broadcast_scalar<C: Context<Type = ArrayIrType>>(
    context: &C,
    value: Array,
    r#type: ArrayType,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    validate_broadcast_shape(&r#type)?;
    let value = scalar_for_type(value, &r#type)?;
    broadcast_prepared_scalar(context, value, r#type)
}

/// Stages an all-`true` Boolean mask compatible with `referent` for [`masked_load_or`] and [`accumulate`].
fn full_mask<C: Context<Type = ArrayIrType>>(context: &C, referent: &ArrayType) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let sharding = referent
        .sharding()
        .filter(|sharding| sharding.dimensions().iter().any(|dimension| *dimension != ShardingDimension::Replicated))
        .map(|sharding| Sharding::new(sharding.mesh().clone(), sharding.dimensions().to_vec()))
        .transpose()
        .map_err(TypeError::from)?;
    let mask_type = ArrayType::new(DataType::Boolean, referent.shape().clone())
        .with_memory(referent.memory())
        .with_sharding(sharding)
        .map_err(TypeError::from)?;
    broadcast_scalar(context, Array::scalar(true)?, mask_type)
}

/// Weakens `value` with [`ParallelVaryOperation`]s to carry any manual mesh axes of `referent` over which `value` is
/// invariant, when `value` is an array whose varying manual axes are a strict subset of `referent`'s and whose
/// sharding is otherwise broadcast compatible with `referent`.
fn align_accumulation_value<C: Context<Type = ArrayIrType>>(
    context: &C,
    referent: &ArrayType,
    value: &C::Value,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let Some(referent_sharding) = referent.sharding() else {
        return Ok(value.clone());
    };
    if referent_sharding.varying_manual_axes().is_empty() {
        return Ok(value.clone());
    }
    let ArrayIrType::Array(value_type) = value.r#type().into_owned() else {
        return Ok(value.clone());
    };
    if matches!(value_type.data_type(), DataType::Token | DataType::Zero) {
        return Ok(value.clone());
    }
    let value_varying = value_type.sharding().map(Sharding::varying_manual_axes).cloned().unwrap_or_default();
    if value_varying.len() >= referent_sharding.varying_manual_axes().len()
        || !value_varying.is_subset(referent_sharding.varying_manual_axes())
    {
        return Ok(value.clone());
    }
    let base_sharding = match value_type.sharding() {
        Some(sharding) if sharding.mesh() == referent_sharding.mesh() => sharding.clone(),
        Some(_) => return Ok(value.clone()),
        None => Sharding::replicated(referent_sharding.mesh().clone(), value_type.rank()),
    };
    let Ok(varied_sharding) = base_sharding
        .clone()
        .with_varying_manual_axes(referent_sharding.varying_manual_axes().iter().cloned())
    else {
        return Ok(value.clone());
    };
    let Ok(varied_type) = value_type.clone().with_sharding(varied_sharding) else {
        return Ok(value.clone());
    };
    if referent
        .clone()
        .with_data_type(DataType::F32)
        .with_layout(None)
        .broadcast(&varied_type.with_data_type(DataType::F32).with_layout(None))
        .is_err()
    {
        return Ok(value.clone());
    }

    let mut aligned = value.clone();
    if value_type.sharding().is_none() {
        let rank = value_type.rank();
        let placed = value_type.with_sharding(base_sharding).map_err(TypeError::from)?;
        let operation = ArrayIrOperation::<Array>::from(ArrayOperation::Broadcast(BroadcastOperation::new(
            placed,
            (0..rank).collect(),
        )));
        aligned = bind_one(context, operation, vec![], std::slice::from_ref(&aligned))?;
    }
    for axis in referent_sharding.varying_manual_axes().difference(&value_varying) {
        let operation =
            ArrayIrOperation::<Array>::from(ArrayOperation::ParallelVary(ParallelVaryOperation::new(axis.clone())));
        aligned = bind_one(context, operation, vec![], std::slice::from_ref(&aligned))?;
    }
    Ok(aligned)
}

/// Binds an operation expected to return a single value, validating its output count.
fn bind_one<'r, C, O, R>(context: &C, operation: O, regions: R, inputs: &[C::Value]) -> Result<C::Value, ProgramError>
where
    C: Context,
    C::Constant: 'r,
    C::Operation: 'r,
    O: Into<C::Operation>,
    R: Into<AttachedRegions<'r, C::Constant, C::Operation>>,
{
    let mut outputs = context.bind(operation, regions, inputs)?;
    check_count!("output", outputs, 1, ProgramError);
    Ok(outputs.remove(0))
}

/// Binds an operation expected to return no values, validating its output count.
fn bind_none<'r, C, O, R>(context: &C, operation: O, regions: R, inputs: &[C::Value]) -> Result<(), ProgramError>
where
    C: Context,
    C::Constant: 'r,
    C::Operation: 'r,
    O: Into<C::Operation>,
    R: Into<AttachedRegions<'r, C::Constant, C::Operation>>,
{
    let outputs = context.bind(operation, regions, inputs)?;
    check_count!("output", outputs, 0, ProgramError);
    Ok(())
}

/// Returns the `f64` that stands for the decimal literal `spelling`, which may be negated, where it is converted to the
/// element data type `data_type`, so that a literal that takes a floating-point format is rounded once to the nearest
/// value of that format.
///
/// For `f64` and `c128` that is the `f64` nearest to the literal. Rounding to that value first would round a literal
/// that takes a narrower floating-point or complex format twice, which changes its value when the first rounding lands
/// on a midpoint between two values of that format (e.g., `1.0000000596046448` next to an `f32` array would become
/// `1.0` instead of the next larger `f32`). For such a format the result is therefore rounded to odd. That is, an
/// inexact result has an odd significand, which is never a midpoint or a value of a format with at least two fewer
/// significand bits and which lies on the same side of each of them as the literal. Every other element data type
/// (e.g., an integer one) converts the result as it converts any `f64`, so it takes the nearest `f64` as well, which
/// is the value of the same literal with an `f64` suffix.
///
/// # Errors
///
/// Returns [`ProgramError::Type`] when `spelling` is not a decimal literal, which may have a fraction and an exponent.
fn float_literal_for_data_type(spelling: &str, data_type: DataType) -> Result<f64, ProgramError> {
    let (is_negative, magnitude) = match spelling.strip_prefix('-') {
        Some(magnitude) => (true, magnitude),
        None => (false, spelling),
    };

    // Compares decimal literals by the power of ten of their first significant digit and then by their significant
    // digits, which order like the values that they spell once leading and trailing zeros are removed.
    let decimal = |literal: &str| {
        let (mantissa, exponent) = literal.split_once(['e', 'E']).unwrap_or((literal, "0"));
        let (is_exponent_negative, exponent) = match exponent.strip_prefix('-') {
            Some(exponent) => (true, exponent),
            None => (false, exponent.strip_prefix('+').unwrap_or(exponent)),
        };
        let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let digits = format!("{integer}{fraction}");
        let is_number = |digits: &str| !digits.is_empty() && digits.bytes().all(|digit| digit.is_ascii_digit());
        if !is_number(&digits) || !is_number(exponent) {
            return None;
        }

        let significant = digits.trim_start_matches('0');
        let leading_zeros = digits.len() - significant.len();
        let significant = significant.trim_end_matches('0');
        if significant.is_empty() {
            // Zero has no significant digit and precedes every other magnitude, whatever its exponent.
            return Some((i128::MIN, String::new()));
        }

        // An exponent beyond the `i64` range saturates, which keeps its order relative to every finite `f64`, and
        // the sum below cannot overflow an `i128`.
        let exponent = i128::from(exponent.parse::<i64>().unwrap_or(i64::MAX));
        let exponent = if is_exponent_negative { -exponent } else { exponent };
        Some((exponent + integer.len() as i128 - leading_zeros as i128, significant.to_string()))
    };

    let is_narrower_format = (data_type.is_floating_point() || data_type.is_complex())
        && !matches!(data_type, DataType::F64 | DataType::C128);
    let value = decimal(magnitude)
        .and_then(|exact| {
            let nearest = magnitude.parse::<f64>().ok()?;
            let bits = nearest.to_bits();
            if !is_narrower_format || !nearest.is_finite() || bits & 1 == 1 {
                return Some(nearest);
            }

            // An `f64` has at most 767 significant decimal digits, so this spells `nearest` exactly. An even `nearest`
            // that is inexact is replaced by its neighbor on the side of the literal, whose significand is odd.
            Some(match exact.cmp(&decimal(&format!("{nearest:.800e}"))?) {
                Ordering::Greater => f64::from_bits(bits + 1),
                Ordering::Less => f64::from_bits(bits - 1),
                Ordering::Equal => nearest,
            })
        })
        .ok_or_else(|| TypeError::invalid(format!("invalid kernel floating-point literal `{spelling}`")))?;
    Ok(if is_negative { -value } else { value })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ArrayIrBatch, ArrayIrBatchingPolicy, ArrayReference, ArrayReferenceTransformIndex, BatchAxis, BatchingContext,
        BatchingTracer, Compare, Condition, ConvertElementType, DIMENSION_FROM_SCALAR_OPERATION_NAME, DimensionError,
        Domain, DotOperation, EagerContext, EffectClasses, Effects, InstructionId, InterpretableOperation,
        InterpretationDriver, Layout, LogicalMesh, Memory, MeshAxis, MeshAxisType, Provenance, ProvenanceScope,
        REFERENCE_ADD_UPDATE_OPERATION_NAME, ReferenceAccessDescriptor, ReferenceAccessOperation,
        ReferenceAtomicAddUpdate, ReferenceRead, ReferenceType, ReferenceWrite, RegionInterface, Select, Shape,
        TiledLayout, TracingContext, TypedProgram, ValueProjection, bf16,
    };

    use crate::operations::{KernelExtensionMemorySemantics, NoKernelExtension};

    use super::*;

    /// Synchronous test kernel extension used to verify staging and conversion into extended [`KernelOperation`]
    /// families.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct DummyExtension;

    impl std::fmt::Display for DummyExtension {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("dummy_extension")
        }
    }

    impl Operation for DummyExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            "dummy_extension"
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = (input_types, region_interfaces);
            Ok(vec![])
        }
    }

    impl ReferenceAccessOperation for DummyExtension {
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
            Ok(Self)
        }
    }

    impl<C: Domain<Type = ArrayIrType>> InterpretableOperation<C> for DummyExtension {
        fn interpret<D: InterpretationDriver<C>>(
            &self,
            context: &C,
            driver: &D,
            inputs: &[C::Value],
        ) -> Result<Vec<C::Value>, ProgramError> {
            let _ = (context, driver, inputs);
            Ok(vec![])
        }
    }

    impl KernelExtension for DummyExtension {
        fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
            let _ = identity;
            Ok(b"dummy\0".to_vec())
        }

        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            Ok(KernelExtensionMemorySemantics::Synchronous)
        }
    }

    /// Builds a matrix product of `f32[m, k]` and `f32[k, n]` inputs with square tiles of size `block` over the grid
    /// `(i, j, k)`, where only `k` is sequential, through [`mapped_call`] and the body functions of this module. The
    /// body zeroes its write-only output tile at `k == 0` and then accumulates one tile product into it at every `k`.
    /// Masked tiles are loaded with a zero fill and accumulated through masked accesses.
    fn carried_matmul_definition(shape: [usize; 3], block: usize, boundary: BoundaryPolicy) -> KernelDefinition {
        type BranchTracer = Tracer<NestedTracingContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>>;
        let [m, k, n] = shape;
        let window = |axes: [usize; 2]| ParameterWindow::BlockIndices {
            block_shape: vec![block, block],
            boundary,
            indices: axes.map(MappingExpression::GridCoordinate).to_vec(),
        };
        let grid = Grid::new(vec![
            GridAxis::new(m.div_ceil(block), GridExecution::Parallel).with_name("i").unwrap(),
            GridAxis::new(n.div_ceil(block), GridExecution::Parallel).with_name("j").unwrap(),
            GridAxis::new(k.div_ceil(block), GridExecution::Sequential).with_name("k").unwrap(),
        ])
        .unwrap();
        let operation = mapped_call(
            grid,
            vec![
                (ArrayType::new_static(DataType::F32, [m, k]), KernelParameterAccess::ReadOnly, window([0, 2])),
                (ArrayType::new_static(DataType::F32, [k, n]), KernelParameterAccess::ReadOnly, window([2, 1])),
                (ArrayType::new_static(DataType::F32, [m, n]), KernelParameterAccess::WriteOnly, window([0, 1])),
            ],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();
            let first = compare_dimension(context, &coordinates[2], ComparisonDirection::Equal, 0)?;
            first.condition(
                |values: Vec<BranchTracer>| {
                    values[0].write(&zeros::<f32, _>(values[0].context(), [block, block])?)?;
                    Ok(Vec::<BranchTracer>::new())
                },
                |values: Vec<BranchTracer>| {
                    let _ = values;
                    Ok(Vec::<BranchTracer>::new())
                },
                vec![references[2].clone()],
            )?;
            let tiles = references[..2]
                .iter()
                .map(|reference| match boundary {
                    BoundaryPolicy::InBounds => reference.read(),
                    BoundaryPolicy::Masked => masked_load_or(context, reference, 0f32),
                })
                .collect::<Result<Vec<_>, ProgramError>>()?;
            accumulate(context, &references[2], &dot(&tiles[0], &tiles[1])?, boundary)
        })
        .unwrap()
    }

    #[test]
    fn test_kernel_call_family_stage_kernel_call() {
        let output_type = ArrayType::new_static(DataType::I32, [4]);
        let call_operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(output_type.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();

        // A valid portable definition stages into both the default and extended `KernelOperation` families.
        let valid: KernelDefinition = KernelDefinition::trace(call_operation.clone(), |(references, _)| {
            references[0].write(&ones::<i32, _>(references[0].context(), [4])?)
        })
        .unwrap();
        let (staged, body) = KernelOperation::<NoKernelExtension>::stage_kernel_call(&valid).unwrap();
        assert_eq!(staged, KernelOperation::Call(valid.operation().clone()));
        assert_eq!(body.to_string(), valid.body().to_string());
        let (extended, extended_body) = KernelOperation::<DummyExtension>::stage_kernel_call(&valid).unwrap();
        assert_eq!(extended, KernelOperation::Call(valid.operation().clone()));
        assert_eq!(extended_body.to_string(), valid.body().to_string());

        // A write-only output that the body never writes fails qualification. Its call declares no effect, so staging
        // reports the failure instead of staging a call that simplification could delete.
        let unwritten: KernelDefinition = KernelDefinition::trace(call_operation, |_| Ok(())).unwrap();
        assert_eq!(unwritten.operation().effects().as_ref(), Effects::empty());
        let incomplete = ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 });
        assert_eq!(KernelOperation::<NoKernelExtension>::stage_kernel_call(&unwritten).err(), Some(incomplete));

        // Undecidable launches and staging budget overruns stage cleanly and retain `OrderedAssertion`.
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Dynamic(tiles), GridExecution::Parallel)]).unwrap(),
            vec![(
                output_type,
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let dynamic: KernelDefinition = KernelDefinition::trace(dynamic, |(references, _)| {
            references[0].write(&ones::<i32, _>(references[0].context(), [2])?)
        })
        .unwrap();
        let (operation, _) = KernelOperation::<NoKernelExtension>::stage_kernel_call(&dynamic).unwrap();
        assert_eq!(operation, KernelOperation::Call(dynamic.operation().clone()));
        assert_eq!(
            operation.effects().as_ref(),
            &Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)),
        );

        let programs = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS + 1;
        let enumerated = mapped_call(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [programs]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(programs - 1) - MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let enumerated: KernelDefinition = KernelDefinition::trace(enumerated, |_| Ok(())).unwrap();
        let (operation, _) = KernelOperation::<NoKernelExtension>::stage_kernel_call(&enumerated).unwrap();
        assert_eq!(
            operation.effects().as_ref(),
            &Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)),
        );
    }

    #[test]
    fn test_validate_kernel_call() {
        let output_type = ArrayType::new_static(DataType::I32, [4]);

        // A statically decidable call whose body initializes its output passes with no assertion effect.
        let valid_operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(output_type.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let valid: KernelDefinition = KernelDefinition::trace(valid_operation.clone(), |(references, _)| {
            references[0].write(&ones::<i32, _>(references[0].context(), [4])?)
        })
        .unwrap();
        assert_eq!(valid.operation().effects().as_ref(), Effects::empty());
        assert_eq!(validate_kernel_call(&valid), Ok(()));

        // A write-only output that the body never writes fails qualification immediately.
        let unwritten: KernelDefinition = KernelDefinition::trace(valid_operation, |_| Ok(())).unwrap();
        assert_eq!(unwritten.operation().effects().as_ref(), Effects::empty());
        assert_eq!(validate_kernel_call(&unwritten), Err(KernelInitializationError::IncompleteBody { parameter: 0 }));

        // Dynamic grids and unspecialized scalar prefetch launches defer qualification when `OrderedAssertion` is
        // present on the call.
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic_operation = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Dynamic(tiles), GridExecution::Parallel)]).unwrap(),
            vec![(
                output_type.clone(),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let dynamic: KernelDefinition = KernelDefinition::trace(dynamic_operation.clone(), |(references, _)| {
            references[0].write(&ones::<i32, _>(references[0].context(), [2])?)
        })
        .unwrap();
        assert!(dynamic.operation().effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(
            VerifiedKernel::new(&dynamic, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS).unwrap_err(),
            KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" },
        );
        assert_eq!(validate_kernel_call(&dynamic), Ok(()));

        let prefetched_operation = mapped_call(
            Grid::new(vec![GridAxis::parallel(1)]).unwrap(),
            vec![(
                output_type,
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![4],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::Prefetch(0)],
                },
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let prefetched: KernelDefinition = KernelDefinition::trace(prefetched_operation, |(references, _)| {
            references[0].write(&ones::<i32, _>(references[0].context(), [4])?)
        })
        .unwrap();
        assert!(prefetched.operation().effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(
            VerifiedKernel::new(&prefetched, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS).unwrap_err(),
            KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" },
        );
        assert_eq!(validate_kernel_call(&prefetched), Ok(()));

        // Body structure errors are rejected immediately even when `OrderedAssertion` is present on a dynamic launch.
        let unbounded: KernelDefinition = KernelDefinition::trace(dynamic_operation, |(references, coordinates)| {
            let context = references[0].context();
            let initial = context.lift(ArrayIrValue::Array(Array::vector(vec![1i32, 1])?))?;
            let state_types = vec![coordinates[0].r#type().into_owned(), initial.r#type().into_owned()];
            let (_, condition) = NestedTracingContext::trace(
                context.clone(),
                |state: Vec<_>| {
                    Ok(vec![compare_dimension(state[0].context(), &state[0], ComparisonDirection::LessThan, 1)?])
                },
                state_types.clone(),
            )?;
            let (_, body) = NestedTracingContext::trace(context.clone(), Ok, state_types)?;
            let outputs = context.bind(
                ArrayIrOperation::<Array>::While(WhileOperation::new()),
                vec![condition, body],
                &[coordinates[0].clone(), initial],
            )?;
            references[0].write(&outputs[1])
        })
        .unwrap();
        assert!(unbounded.operation().effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(
            validate_kernel_call(&unbounded),
            Err(KernelInitializationError::UnboundedLoop {
                instruction: InstructionId::new(unbounded.body().entry_region_ref().id(), 0),
            }),
        );

        // Qualification budget overruns are deferred when the call carries `OrderedAssertion`.
        let programs = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS + 1;
        let enumerated = mapped_call(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [programs]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(programs - 1) - MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let enumerated: KernelDefinition = KernelDefinition::trace(enumerated, |_| Ok(())).unwrap();
        assert!(enumerated.operation().effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(
            VerifiedKernel::new(&enumerated, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS).unwrap_err(),
            KernelInitializationError::QualificationLimit {
                programs,
                maximum: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            },
        );
        assert_eq!(validate_kernel_call(&enumerated), Ok(()));
    }

    #[test]
    fn test_kernel_call_context_call_kernel() {
        let vector_type = ArrayType::new_static(DataType::I32, [2]);
        let copy_operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector_type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector_type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let copy_definition: KernelDefinition =
            KernelDefinition::trace(copy_operation, |(references, _)| references[1].write(&references[0].read()?))
                .unwrap();

        let eager = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = Array::vector(vec![3i32, 7]).unwrap();
        assert_eq!(
            eager.call_kernel(&copy_definition, &[ArrayIrValue::Array(input.clone())]),
            Ok(vec![ArrayIrValue::Array(input)]),
        );

        // Staging contexts bind the validated `KernelOperation::Call` and its body region.
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| inputs[0].context().call_kernel(&copy_definition, &inputs),
            vec![ArrayIrType::Array(vector_type.clone())],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[2] .
                let %1:i32[2] = kernel_call [
                    grid=[],
                    parameter_0=read-only i32[2] [2] InBounds,
                    mapping_0={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                    parameter_1=write-only i32[2] [2] InBounds,
                    mapping_1={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[2]>, %1:ref<i32[2]> .
                        let %2:i32[2] = reference_read %0
                            () = reference_write %1 %2
                        in ()
                    },
                ]
                in (%1)"
            },
        );
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Array(Array::vector(vec![4i32, 9]).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![4i32, 9]).unwrap())]),
        );

        // Validation failures reject before binding, and deferred budget overruns surface at eager execution.
        let unwritten_operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(vector_type, KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let unwritten: KernelDefinition = KernelDefinition::trace(unwritten_operation, |_| Ok(())).unwrap();
        assert_eq!(
            eager.call_kernel(&unwritten, &[]),
            Err(ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 })),
        );

        let programs = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS + 1;
        let enumerated = mapped_call(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [programs]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(programs - 1) - MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let enumerated: KernelDefinition = KernelDefinition::trace(enumerated, |_| Ok(())).unwrap();
        assert_eq!(
            eager.call_kernel(&enumerated, &[]),
            Err(ProgramError::custom(KernelInitializationError::QualificationLimit {
                programs,
                maximum: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            })),
        );
    }

    #[test]
    fn test_call_kernel_in() {
        /// Mock [`Context`] returning a dimension instead of an array so [`call_kernel_in`] exercises its output check.
        #[derive(Clone)]
        struct NonArrayOutputContext;

        impl Domain for NonArrayOutputContext {
            type Type = ArrayIrType;
            type Value = ArrayIrValue<Array>;
            type Constant = ArrayIrValue<Array>;
            type Operation = KernelOperation;
        }

        impl Context for NonArrayOutputContext {
            fn lift(&self, constant: Self::Constant) -> Result<Self::Value, ProgramError> {
                Ok(constant)
            }

            fn bind<'r, O: Into<Self::Operation>, R: Into<AttachedRegions<'r, Self::Constant, Self::Operation>>>(
                &self,
                operation: O,
                regions: R,
                inputs: &[Self::Value],
            ) -> Result<Vec<Self::Value>, ProgramError>
            where
                Self::Constant: 'r,
                Self::Operation: 'r,
            {
                let _ = (operation, regions, inputs);
                Ok(vec![ArrayIrValue::Dimension(DimensionValue::constant(0)?)])
            }

            fn is_eager(&self) -> bool {
                true
            }

            fn provenance(&self) -> Provenance {
                Provenance::unknown()
            }

            fn invoke_with_provenance_origin<R, F: FnOnce() -> R>(&self, origin: Provenance, function: F) -> R {
                let _ = origin;
                function()
            }

            fn invoke_with_provenance_scope<R, F: FnOnce() -> R>(&self, scope: ProvenanceScope, function: F) -> R {
                let _ = scope;
                function()
            }
        }

        let vector_type = ArrayType::new_static(DataType::I32, [2]);
        let copy_operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector_type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector_type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let copy_definition: KernelDefinition =
            KernelDefinition::trace(copy_operation, |(references, _)| references[1].write(&references[0].read()?))
                .unwrap();

        let eager = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = Array::vector(vec![3i32, 7]).unwrap();
        let projected = ProjectedValue::new(ArrayIrValue::Array(input), vector_type.clone());
        assert_eq!(call_kernel_in(&eager, &copy_definition, std::slice::from_ref(&projected)), Ok(vec![projected]));

        // Zero-input kernels bind explicitly through `call_kernel_in`.
        let zero_operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(vector_type.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let zero_definition: KernelDefinition = KernelDefinition::trace(zero_operation.clone(), |(references, _)| {
            references[0].write(&ones::<i32, _>(references[0].context(), [2])?)
        })
        .unwrap();
        let input_type = ArrayIrType::Array(vector_type.clone());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace_with_context_and_named_axes(
            |context, input: Tracer<_>| {
                let first = call_kernel_in(context, &zero_definition, &[])?.remove(0);
                let input = ProjectedValue::new(input, vector_type.clone());
                let copied = call_kernel_in(context, &copy_definition, &[input])?.remove(0);
                Ok(vec![first.into_value(), copied.into_value()])
            },
            input_type,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[2] .
                let %1:i32[2] = kernel_call [
                    grid=[],
                    parameter_0=write-only i32[2] [2] InBounds,
                    mapping_0={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                ] [
                    body={
                        lambda %0:ref<i32[2]> .
                        let %1:i32[2] = one [type=i32[2]]
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                    %2:i32[2] = kernel_call [
                        grid=[],
                        parameter_0=read-only i32[2] [2] InBounds,
                        mapping_0={
                            lambda  .
                            let %0:dimension<0> = const 0
                            in (%0)
                        },
                        parameter_1=write-only i32[2] [2] InBounds,
                        mapping_1={
                            lambda  .
                            let %0:dimension<0> = const 0
                            in (%0)
                        },
                    ] %0 [
                        body={
                            lambda %0:ref<i32[2]>, %1:ref<i32[2]> .
                            let %2:i32[2] = reference_read %0
                                () = reference_write %1 %2
                            in ()
                        },
                    ]
                in (%1, %2)"
            },
        );
        assert_eq!(
            program.interpret(ArrayIrValue::Array(Array::vector(vec![4i32, 9]).unwrap())),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![1i32, 1]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![4i32, 9]).unwrap()),
            ]),
        );

        let unwritten: KernelDefinition = KernelDefinition::trace(zero_operation, |_| Ok(())).unwrap();
        assert_eq!(
            call_kernel_in(&eager, &unwritten, &[]),
            Err(ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 })),
        );
        assert_eq!(
            call_kernel_in(&NonArrayOutputContext, &zero_definition, &[]),
            Err(ProgramError::Type(TypeError::invalid("kernel call returned a non-array result"))),
        );
    }

    #[test]
    fn test_kernel_call_call_kernel() {
        let vector_type = ArrayType::new_static(DataType::I32, [2]);
        let copy_operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector_type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector_type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let copy_definition: KernelDefinition =
            KernelDefinition::trace(copy_operation, |(references, _)| references[1].write(&references[0].read()?))
                .unwrap();

        // Concrete host `Array`s execute through the reference interpreter.
        let input = Array::vector(vec![3i32, 7]).unwrap();
        assert_eq!(Array::call_kernel(&copy_definition, std::slice::from_ref(&input)), Ok(vec![input]));

        // Projected tracers stage `kernel_call`, while `KernelCall::call_kernel` on empty inputs rejects missing
        // context.
        assert_eq!(
            ProjectedValue::<ArrayType, Tracer<TracingContext<ArrayIrValue<Array>, KernelOperation>>>::call_kernel(
                &copy_definition,
                &[],
            ),
            Err(ProgramError::Type(TypeError::invalid(
                "symbolic zero-input kernel calls require an explicit context and definition binding",
            ))),
        );
        let input_types = vec![ArrayIrType::Array(vector_type.clone())];
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let input = ProjectedValue::new(inputs[0].clone(), vector_type.clone());
                let copied = ProjectedValue::call_kernel(&copy_definition, &[input])?.remove(0);
                Ok(vec![copied.into_value()])
            },
            input_types,
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[2] .
                let %1:i32[2] = kernel_call [
                    grid=[],
                    parameter_0=read-only i32[2] [2] InBounds,
                    mapping_0={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                    parameter_1=write-only i32[2] [2] InBounds,
                    mapping_1={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[2]>, %1:ref<i32[2]> .
                        let %2:i32[2] = reference_read %0
                            () = reference_write %1 %2
                        in ()
                    },
                ]
                in (%1)"
            },
        );
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Array(Array::vector(vec![4i32, 9]).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![4i32, 9]).unwrap())]),
        );

        // `BatchingContext` also implements `KernelCallContext`, batching a kernel call over projected batching
        // tracers.
        let batch_context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            EagerContext::<ArrayIrValue<Array>, KernelOperation>::new(),
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let batched_array = Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap();
        let batched_tracer = BatchingTracer::new(
            batch_context,
            ArrayIrBatch::new(ArrayIrValue::Array(batched_array.clone()), BatchAxis::new(0)).unwrap(),
        );
        let projected_batch = ValueProjection::<ArrayType>::into_projected(batched_tracer).unwrap();
        let batched_outputs = ProjectedValue::call_kernel(&copy_definition, &[projected_batch]).unwrap();
        assert_eq!(batched_outputs[0].value().batch().value(), &ArrayIrValue::Array(batched_array));
    }

    #[test]
    fn test_whole_array_parameter() {
        let scalar_type = ArrayType::scalar(DataType::I32);
        let scalar_parameter = whole_array_parameter(scalar_type.clone(), KernelParameterAccess::WriteOnly).unwrap();
        assert_eq!(scalar_parameter.r#type().as_ref(), &scalar_type);
        assert_eq!(scalar_parameter.access(), KernelParameterAccess::WriteOnly);
        assert_eq!(scalar_parameter.mapping().block_shape(), &[] as &[usize]);
        assert_eq!(scalar_parameter.mapping().evaluate(&[], &[]).unwrap().starts(), &[] as &[usize]);

        let r#type = ArrayType::new_static(DataType::F32, [2, 3]);
        let parameter = whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap();
        assert_eq!(parameter.r#type().as_ref(), &r#type);
        assert_eq!(parameter.mapping().block_shape(), &[2, 3]);
        assert_eq!(parameter.mapping().evaluate(&[], &[2, 3]).unwrap().starts(), &[0, 0]);
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionVariable::new("n", DimensionBounds::unbounded()).into()]),
        );
        assert_eq!(
            whole_array_parameter(dynamic, KernelParameterAccess::ReadOnly),
            Err(KernelError::Type(TypeError::invalid("whole array kernel parameters require a static shape"))),
        );
    }

    #[test]
    fn test_mapping_expression() {
        let coordinate = || Box::new(MappingExpression::GridCoordinate(0));
        let prefetch = || Box::new(MappingExpression::Prefetch(0));
        let expression =
            MappingExpression::GridCoordinate(0) * MappingExpression::Constant(2) + MappingExpression::Prefetch(0);
        assert_eq!(
            expression,
            MappingExpression::Add(
                Box::new(MappingExpression::Mul(coordinate(), Box::new(MappingExpression::Constant(2)))),
                prefetch(),
            ),
        );
        assert_eq!(
            MappingExpression::GridCoordinate(0) - MappingExpression::Prefetch(0),
            MappingExpression::Sub(coordinate(), prefetch()),
        );
        assert_eq!(
            MappingExpression::GridCoordinate(0) / MappingExpression::Prefetch(0),
            MappingExpression::Div(coordinate(), prefetch()),
        );
        assert_eq!(
            MappingExpression::GridCoordinate(0) % MappingExpression::Prefetch(0),
            MappingExpression::Rem(coordinate(), prefetch()),
        );
        assert_eq!(expression.clone(), expression);
        assert_ne!(expression, MappingExpression::GridCoordinate(1));
        assert_eq!(format!("{:?}", MappingExpression::Constant(2)), "Constant(2)");
        let map = HashMap::from([(expression.clone(), 42usize)]);
        assert_eq!(map.get(&expression), Some(&42));
        assert_eq!(map.get(&MappingExpression::Constant(2)), None);
    }

    #[test]
    fn test_mapping_expression_saturating_sub() {
        assert_eq!(
            MappingExpression::GridCoordinate(0).saturating_sub(MappingExpression::Prefetch(0)),
            MappingExpression::SaturatingSub(
                Box::new(MappingExpression::GridCoordinate(0)),
                Box::new(MappingExpression::Prefetch(0)),
            ),
        );
    }

    #[test]
    fn test_mapping_expression_min() {
        assert_eq!(
            MappingExpression::GridCoordinate(0).min(MappingExpression::Prefetch(0)),
            MappingExpression::Min(
                Box::new(MappingExpression::GridCoordinate(0)),
                Box::new(MappingExpression::Prefetch(0)),
            ),
        );
    }

    #[test]
    fn test_mapping_expression_max() {
        assert_eq!(
            MappingExpression::GridCoordinate(0).max(MappingExpression::Prefetch(0)),
            MappingExpression::Max(
                Box::new(MappingExpression::GridCoordinate(0)),
                Box::new(MappingExpression::Prefetch(0)),
            ),
        );
    }

    #[test]
    fn test_parameter_window() {
        let whole = ParameterWindow::WholeArray;
        let blocks = ParameterWindow::BlockIndices {
            block_shape: vec![2, 4],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(1)],
        };
        let starts = ParameterWindow::ElementStarts {
            block_shape: vec![2, 4],
            boundary: BoundaryPolicy::Masked,
            starts: vec![MappingExpression::GridCoordinate(0), MappingExpression::Prefetch(0)],
        };
        assert_eq!(whole.clone(), whole);
        assert_eq!(blocks.clone(), blocks);
        assert_eq!(starts.clone(), starts);
        assert_ne!(whole, blocks);
        assert_ne!(blocks, starts);
        assert_eq!(format!("{whole:?}"), "WholeArray");
        let map = HashMap::from([(whole.clone(), 1usize), (blocks.clone(), 2), (starts.clone(), 3)]);
        assert_eq!(map.get(&whole), Some(&1));
        assert_eq!(map.get(&blocks), Some(&2));
        assert_eq!(map.get(&starts), Some(&3));
        assert_eq!(
            map.get(&ParameterWindow::BlockIndices {
                block_shape: vec![2, 4],
                boundary: BoundaryPolicy::Masked,
                indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(1)],
            }),
            None,
        );
    }

    #[test]
    fn test_mapped_call() {
        // A whole array window, a tiled block, and an element offset window over a grid with one named axis.
        let grid = Grid::new(vec![
            GridAxis::new(3usize, GridExecution::Parallel).with_name("i").unwrap(),
            GridAxis::new(2usize, GridExecution::Sequential),
        ])
        .unwrap();
        let operation = mapped_call(
            grid,
            vec![
                (
                    ArrayType::new_static(DataType::F32, [2, 3]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::WholeArray,
                ),
                (
                    ArrayType::new_static(DataType::F32, [6, 8]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2, 4],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(1)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [16]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::Masked,
                        starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Prefetch(0)],
                    },
                ),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        assert_eq!(operation.grid().axis_index_by_name("i"), Some(0));
        assert_eq!(operation.coordinate_types().len(), 2);
        assert_eq!(operation.prefetch_types(), &[ArrayType::scalar(DataType::I32)]);
        let mappings = operation.parameters().iter().map(KernelParameter::mapping).collect::<Vec<_>>();
        assert_eq!(
            mappings.iter().map(|mapping| mapping.block_shape().to_vec()).collect::<Vec<_>>(),
            vec![vec![2, 3], vec![2, 4], vec![1]],
        );
        assert_eq!(
            mappings.iter().map(|mapping| mapping.boundary_policy()).collect::<Vec<_>>(),
            vec![BoundaryPolicy::InBounds, BoundaryPolicy::InBounds, BoundaryPolicy::Masked],
        );
        assert_eq!(
            mappings.iter().map(|mapping| mapping.tiling_axes()).collect::<Vec<_>>(),
            vec![Some(vec![None, None]), Some(vec![Some(0), Some(1)]), None],
        );
        assert_eq!(
            mappings[1].program().to_string(),
            indoc! {"
                lambda %0:dimension<i ∈ [0, 3)>, %1:dimension<grid_axis_1 ∈ [0, 2)>, %2:dimension<prefetch_0 ∈ [0, ∞)> .
                let %3:dimension<2> = const 2
                    %4:dimension<i * 2 ∈ [0, 5)> = dimension_mul %0 %3
                    %5:dimension<4> = const 4
                    %6:dimension<grid_axis_1 * 4 ∈ [0, 5)> = dimension_mul %1 %5
                in (%4, %6)"
            },
        );
        let inputs = [2, 1, 5].map(|extent| DimensionValue::constant(extent).unwrap());
        assert_eq!(mappings[0].evaluate(&inputs, &[2, 3]).unwrap().starts(), &[0, 0]);
        assert_eq!(mappings[1].evaluate(&inputs, &[6, 8]).unwrap().starts(), &[4, 4]);
        assert_eq!(mappings[2].evaluate(&inputs, &[16]).unwrap().starts(), &[7]);

        // Dynamic grid axes derive coordinate upper bounds from their maximum extent (i.e., `upper - 1`), clamped to
        // at least `1` when an axis admits only zero.
        let dynamic_grid = Grid::new(vec![
            GridAxis::new(
                Dimension::Dynamic(DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(7)).unwrap())),
                GridExecution::Parallel,
            )
            .with_name("tiles")
            .unwrap(),
            GridAxis::new(
                Dimension::Dynamic(DimensionVariable::new("pairs", DimensionBounds::non_negative(Some(3)).unwrap())),
                GridExecution::Sequential,
            ),
        ])
        .unwrap();
        let dynamic_operation = mapped_call(
            dynamic_grid,
            vec![
                (
                    ArrayType::new_static(DataType::F32, [12, 8]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2, 4],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(1)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::F32, [12, 8]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![],
        )
        .unwrap();
        assert_eq!(
            dynamic_operation.parameters()[0].mapping().program().input_types(),
            dynamic_operation.parameters()[1].mapping().program().input_types(),
        );
        assert_eq!(
            dynamic_operation.parameters()[0].mapping().program().to_string(),
            indoc! {"
                lambda %0:dimension<tiles ∈ [0, 6)>, %1:dimension<grid_axis_1 ∈ [0, 2)> .
                let %2:dimension<2> = const 2
                    %3:dimension<tiles * 2 ∈ [0, 11)> = dimension_mul %0 %2
                    %4:dimension<4> = const 4
                in (%3, %4)"
            },
        );
        let zero_grid = Grid::new(vec![GridAxis::new(
            Dimension::Dynamic(DimensionVariable::new("empty", DimensionBounds::non_negative(Some(1)).unwrap())),
            GridExecution::Parallel,
        )])
        .unwrap();
        let zero_operation = mapped_call(
            zero_grid,
            vec![(
                ArrayType::new_static(DataType::F32, [2]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();
        let ArrayIrType::Dimension(zero_coordinate) =
            &zero_operation.parameters()[0].mapping().program().input_types()[0]
        else {
            unreachable!()
        };
        assert_eq!(zero_coordinate.bounds(), DimensionBounds::non_negative(Some(1)).unwrap());
    }

    #[test]
    fn test_mapped_call_carried_matmul() {
        // Every output tile is zeroed at `k == 0` and then accumulates along the sequential axis `k`.
        let definition = carried_matmul_definition([4, 4, 4], 2, BoundaryPolicy::InBounds);
        let left = Array::matrix(4, 4, (1..=16).map(|value| value as f32).collect()).unwrap();
        let right = Array::matrix(4, 4, (1..=16).rev().map(|value| value as f32).collect()).unwrap();
        let expected = Array::matrix(
            4,
            4,
            vec![80f32, 70., 60., 50., 240., 214., 188., 162., 400., 358., 316., 274., 560., 502., 444., 386.],
        )
        .unwrap();
        assert_eq!(definition.interpret(vec![left, right], 8), Ok(vec![expected]));
    }

    #[test]
    fn test_mapped_call_carried_matmul_masked_edges() {
        // Every step after the first loads the valid elements that the previous step published into its fresh tile.
        let definition = carried_matmul_definition([3, 4, 3], 2, BoundaryPolicy::Masked);
        let left = Array::matrix(3, 4, (1..=12).map(|value| value as f32).collect()).unwrap();
        let right = Array::matrix(4, 3, (1..=12).map(|value| value as f32).collect()).unwrap();
        let expected = Array::matrix(3, 3, vec![70f32, 80., 90., 158., 184., 210., 246., 288., 330.]).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 8), Ok(vec![expected]));
    }

    #[test]
    fn test_mapped_call_element_starts() {
        // The input windows run backwards through the input, which no separable tiling proof describes, so
        // qualification enumerates the grid.
        let grid = Grid::new(vec![GridAxis::new(3usize, GridExecution::Parallel)]).unwrap();
        let reversed =
            MappingExpression::Constant(4) - MappingExpression::GridCoordinate(0) * MappingExpression::Constant(2);
        let operation = mapped_call(
            grid,
            vec![
                (
                    ArrayType::new_static(DataType::I32, [6]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![reversed],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [6]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        assert_eq!(operation.parameters()[0].mapping().tiling_axes(), None);
        let definition: KernelDefinition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let input = Array::vector(vec![0i32, 1, 2, 3, 4, 5]).unwrap();
        assert_eq!(
            definition.interpret(vec![input.clone()], 3),
            Ok(vec![Array::vector(vec![4i32, 5, 2, 3, 0, 1]).unwrap()]),
        );
        assert_eq!(
            definition.interpret(vec![input], 2).unwrap_err().downcast_custom::<KernelInitializationError>(),
            Some(&KernelInitializationError::QualificationLimit { programs: 3, maximum: 2 }),
        );
    }

    #[test]
    fn test_mapped_call_element_starts_arithmetic() {
        // Each start applies one dimension operation to the grid coordinate `g` and the prefetched dimension `p`.
        let coordinate = || MappingExpression::GridCoordinate(0);
        let prefetch = || MappingExpression::Prefetch(0);
        let constant = MappingExpression::Constant;
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(8usize, GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [64; 8]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1; 8],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![
                        coordinate() + prefetch(),
                        constant(9) - coordinate(),
                        coordinate().saturating_sub(prefetch()),
                        coordinate() * prefetch(),
                        constant(20) / (prefetch() + constant(1)),
                        constant(23) % (prefetch() + constant(1)),
                        coordinate().min(prefetch()),
                        coordinate().max(prefetch()),
                    ],
                },
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let mapping = operation.parameters()[0].mapping();
        let starts = |coordinate: usize, prefetch: usize| {
            let inputs = [coordinate, prefetch].map(|extent| DimensionValue::constant(extent).unwrap());
            mapping.evaluate(&inputs, &[64; 8]).unwrap().starts().to_vec()
        };
        assert_eq!(starts(5, 3), vec![8, 4, 2, 15, 5, 3, 3, 5]);
        assert_eq!(starts(1, 3), vec![4, 8, 0, 3, 5, 3, 1, 3]);
    }

    #[test]
    fn test_mapped_call_prefetch() {
        // The input window starts at the block whose index is the prefetched scalar.
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(1usize, GridExecution::Parallel)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [8]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::Prefetch(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        // Input 0 is the grid coordinate. The only block axis uses input 1, the prefetched value.
        assert_eq!(operation.parameters()[0].mapping().tiling_axes(), Some(vec![Some(1)]));
        let definition: KernelDefinition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let input = Array::vector((0..8i32).collect::<Vec<_>>()).unwrap();
        assert_eq!(
            definition.interpret(vec![input.clone(), Array::scalar(1i32).unwrap()], 1),
            Ok(vec![Array::vector(vec![2i32, 3]).unwrap()]),
        );
        let specialized = definition.specialize_prefetch(&[Array::scalar(3i32).unwrap()]).unwrap();
        assert_eq!(specialized.operation().prefetch_types(), &[]);
        assert_eq!(specialized.interpret(vec![input], 1), Ok(vec![Array::vector(vec![6i32, 7]).unwrap()]));
    }

    #[test]
    fn test_mapped_call_two_outputs() {
        // One input tile produces an element type conversion and a thresholded copy in two outputs.
        let window = || ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel)]).unwrap(),
            vec![
                (ArrayType::new_static(DataType::F32, [4]), KernelParameterAccess::ReadOnly, window()),
                (ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::WriteOnly, window()),
                (ArrayType::new_static(DataType::F32, [4]), KernelParameterAccess::WriteOnly, window()),
            ],
            vec![],
        )
        .unwrap();
        let definition = KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _)| {
            let context = references[0].context();
            let input = references[0].read()?;
            references[1].write(&input.convert_element_type(DataType::I32)?)?;
            let threshold = full::<f32, _>(context, [2], 2.5f32)?;
            let zero = zeros::<f32, _>(context, [2])?;
            let mask = input.compare(&threshold, ComparisonDirection::GreaterThan)?;
            references[2].write(&mask.select(&input, &zero)?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1.5f32, 2.0, 3.5, 4.0]).unwrap()], 2),
            Ok(vec![Array::vector(vec![1i32, 2, 3, 4]).unwrap(), Array::vector(vec![0f32, 0.0, 3.5, 4.0]).unwrap()]),
        );
    }

    #[test]
    fn test_mapped_call_read_write() {
        // Each grid point increments its own element of the first parameter and atomically increments the whole second
        // parameter, whose windows overlap across the parallel grid.
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(3usize, GridExecution::Parallel)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        assert_eq!(operation.aliases(), vec![(0, 0), (1, 1)]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            accumulate(context, &references[0], &ones::<i32, _>(context, [1])?, BoundaryPolicy::InBounds)?;
            references[1].atomic_add_update(&ones::<i32, _>(context, [])?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap(), Array::scalar(10i32).unwrap()], 3),
            Ok(vec![Array::vector(vec![2i32, 3, 4]).unwrap(), Array::scalar(13i32).unwrap()]),
        );
    }

    #[test]
    fn test_mapped_call_invalid() {
        let grid = || Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel)]).unwrap();
        let vector = ArrayType::new_static(DataType::I32, [4]);
        let window = |indices: Vec<MappingExpression>| ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            indices,
        };
        assert_eq!(
            mapped_call(
                grid(),
                vec![(
                    vector.clone(),
                    KernelParameterAccess::ReadOnly,
                    window(vec![MappingExpression::GridCoordinate(1)]),
                )],
                vec![],
            ),
            Err(KernelError::Type(TypeError::invalid(
                "kernel mapping expression references grid axis 1, but the grid has rank 1",
            ))),
        );
        assert_eq!(
            mapped_call(
                grid(),
                vec![(vector.clone(), KernelParameterAccess::ReadOnly, window(vec![MappingExpression::Prefetch(0)]))],
                vec![],
            ),
            Err(KernelError::Type(TypeError::invalid(
                "kernel mapping expression references scalar prefetch 0, but the call has 0 scalar prefetch values",
            ))),
        );
        // Both window forms validate the block rank before counting the expressions that select its starts.
        assert_eq!(
            mapped_call(
                grid(),
                vec![(
                    vector.clone(),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2, 2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                )],
                vec![],
            ),
            Err(KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 2, array_rank: 1 })),
        );
        assert_eq!(
            mapped_call(
                grid(),
                vec![(
                    vector.clone(),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![2, 2],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![MappingExpression::GridCoordinate(0)],
                    },
                )],
                vec![],
            ),
            Err(KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 2, array_rank: 1 })),
        );
        assert_eq!(
            mapped_call(
                grid(),
                vec![(
                    vector.clone(),
                    KernelParameterAccess::ReadOnly,
                    window(vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(0)]),
                )],
                vec![],
            ),
            Err(KernelError::Mapping(BlockMappingError::OutputCountMismatch { expected: 1, actual: 2 })),
        );
        for index in [MAX_DIMENSION_EXTENT, usize::MAX] {
            assert_eq!(
                mapped_call(
                    grid(),
                    vec![(
                        vector.clone(),
                        KernelParameterAccess::ReadOnly,
                        window(vec![MappingExpression::Constant(index)]),
                    )],
                    vec![],
                ),
                Err(KernelError::Type(TypeError::invalid(format!(
                    "kernel parameter 0 block index {index} times block extent 2 overflows",
                )))),
            );
        }
        let dynamic = ArrayType::new(
            DataType::I32,
            Shape::new(vec![DimensionVariable::new("extent", DimensionBounds::non_negative(Some(4)).unwrap()).into()]),
        );
        assert_eq!(
            mapped_call(grid(), vec![(dynamic, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)], vec![]),
            Err(KernelError::Type(TypeError::invalid(
                "kernel parameter 0 with a whole array window requires a static shape",
            ))),
        );
    }

    #[test]
    fn test_mapped_call_rejects_oversized_block_extent() {
        if let Some(extent) = MAX_DIMENSION_EXTENT.checked_add(1) {
            // The declared extent must be diagnosed before it is used to scale the grid coordinate.
            let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![1, extent],
                boundary: BoundaryPolicy::Masked,
                indices: vec![MappingExpression::Constant(0), MappingExpression::GridCoordinate(0)],
            };
            assert_eq!(
                mapped_call(
                    grid,
                    vec![(ArrayType::new_static(DataType::I32, [2, 4]), KernelParameterAccess::ReadOnly, window)],
                    vec![],
                ),
                Err(KernelError::Mapping(BlockMappingError::InvalidBlockExtent {
                    axis: 1,
                    source: DimensionError::ExtentExceedsBackendWidth { value: extent, maximum: MAX_DIMENSION_EXTENT },
                })),
            );
        }
    }

    #[test]
    fn test_mapped_call_invalid_prefetch_index() {
        // The prefetch index is checked against the prefetch suffix, so it cannot overflow into the grid coordinates.
        let grid = Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel)]).unwrap();
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::Prefetch(usize::MAX)],
        };
        assert_eq!(
            mapped_call(
                grid,
                vec![(ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::ReadOnly, window)],
                vec![ArrayType::scalar(DataType::I32)],
            ),
            Err(KernelError::Type(TypeError::invalid(format!(
                "kernel mapping expression references scalar prefetch {}, but the call has 1 scalar prefetch values",
                usize::MAX,
            )))),
        );
    }

    #[test]
    fn test_kernel_reference_target_root() {
        let root = ArrayIrValue::Reference(ArrayReference::new(
            Array::from_elements(ArrayType::new_static(DataType::I32, [3, 4, 5]), &(0..60i32).collect::<Vec<_>>())
                .unwrap(),
        ));
        assert_eq!(root.root(), &root);

        let row = ArrayIrValue::Array(Array::scalar(1i32).unwrap());
        let view = ReferenceView::new(root.clone()).unwrap().dynamic_index(0, &row).unwrap();
        assert_eq!(KernelReferenceTarget::root(&view), &root);

        let column = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
        let nested = ReferenceView::new(view)
            .unwrap()
            .dynamic_index(0, &column)
            .unwrap()
            .slice(&[ArraySliceAxis::new(1, 3, 1)])
            .unwrap();
        assert_eq!(KernelReferenceTarget::root(&nested), &root);
    }

    #[test]
    fn test_kernel_reference_target_transforms() {
        let root = ArrayIrValue::Reference(ArrayReference::new(
            Array::from_elements(ArrayType::new_static(DataType::I32, [3, 4, 5]), &(0..60i32).collect::<Vec<_>>())
                .unwrap(),
        ));
        assert_eq!(root.transforms(), vec![]);

        let row = ArrayIrValue::Array(Array::scalar(1i32).unwrap());
        let view = ReferenceView::new(root).unwrap().dynamic_index(0, &row).unwrap();
        let row_transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        assert_eq!(view.transforms(), vec![row_transform.clone()]);

        let column = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
        let slice_transform = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] };
        let nested = ReferenceView::new(view)
            .unwrap()
            .dynamic_index(0, &column)
            .unwrap()
            .slice(&[ArraySliceAxis::new(1, 3, 1)])
            .unwrap();
        assert_eq!(
            nested.transforms(),
            vec![
                row_transform,
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
                slice_transform,
            ],
        );
    }

    #[test]
    fn test_kernel_reference_target_bindings() {
        let root = ArrayIrValue::Reference(ArrayReference::new(
            Array::from_elements(ArrayType::new_static(DataType::I32, [3, 4, 5]), &(0..60i32).collect::<Vec<_>>())
                .unwrap(),
        ));
        assert_eq!(root.bindings(), vec![]);

        let row = ArrayIrValue::Array(Array::scalar(1i32).unwrap());
        let view = ReferenceView::new(root).unwrap().dynamic_index(0, &row).unwrap();
        assert_eq!(view.bindings(), vec![row.clone()]);

        let column = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
        let nested = ReferenceView::new(view)
            .unwrap()
            .dynamic_index(0, &column)
            .unwrap()
            .slice(&[ArraySliceAxis::new(1, 3, 1)])
            .unwrap();
        assert_eq!(nested.bindings(), vec![row, column]);
        let eager = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        assert_eq!(
            masked_load_or(&eager, &nested, -1i32),
            Ok(ArrayIrValue::Array(Array::vector(vec![31i32, 32, 33]).unwrap())),
        );

        // Authoring helpers stage cleanly inside an extended `KernelOperation<DummyExtension>` context across root
        // references, `ReferenceView`s, and nested `ReferenceView`s with runtime binding values.
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation<DummyExtension>>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                let dynamic_row = ReferenceView::new(inputs[0].clone())?.dynamic_index(0, &inputs[1])?;
                let nested_row = ReferenceView::new(dynamic_row)?.slice(&[ArraySliceAxis::new(0, 2, 1)])?;
                let sliced = reference_slice(&inputs[2], &[Some(1..3)])?;
                let validity = window_mask(&context, &nested_row)?;
                let loaded = masked_load_or(&context, &nested_row, 0i32)?;
                let swapped = masked_swap(&context, &sliced, &loaded, &validity, -1i32)?;
                accumulate(&context, &sliced, &swapped, BoundaryPolicy::InBounds)?;
                let scratch_buffer = scratch::<i32, _>(&context, [2], 4)?;
                let token = async_copy(&context, &sliced, &scratch_buffer)?;
                wait(&context, &token)?;
                sliced.write(&loaded)?;
                let carried = for_loop(&context, 0..1, vec![loaded], |_, values| Ok(values))?;
                Ok(carried)
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [3, 2]))),
                ArrayIrType::Array(ArrayType::scalar(DataType::I32)),
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [4]))),
            ],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[3, 2]>, %1:i32[], %2:ref<i32[4]> .
                let %3:bool[2] = window_mask [transforms=[index(axis=0, index=dynamic), slice(axes=[0:2])]] %0 %1
                    %4:bool[] = constant [value=true]
                    %5:bool[2] = broadcast [output_type=bool[2], output_axes=[]] %4
                    %6:i32[] = constant [value=0]
                    %7:i32[2] = broadcast [output_type=i32[2], output_axes=[]] %6
                    %8:i32[2] = masked_load [transforms=[index(axis=0, index=dynamic), slice(axes=[0:2])]] %0 %5 %7 %1
                    %9:i32[] = constant [value=-1]
                    %10:i32[2] = broadcast [output_type=i32[2], output_axes=[]] %9
                    %11:i32[2] = masked_swap [transforms=[slice(axes=[1:3])]] %2 %8 %3 %10
                    () = reference_add_update [transforms=[slice(axes=[1:3])]] %2 %11
                    %12:ref<i32[2]> = scratch [alignment=4]
                    %13:ref<token[]> = async_copy [source_transforms=[slice(axes=[1:3])]] %2 %12
                    %14:i64[] = const 0
                    () = wait %13
                    () = reference_write [transforms=[slice(axes=[1:3])]] %2 %8
                    %15:i64[], %16:i32[2] = while [iteration_bound=1] %14 %8 [
                        condition={
                            lambda %0:i64[], %1:i32[2] .
                            let %2:i64[] = const 1
                                %3:bool[] = compare [direction=LessThan] %0 %2
                            in (%3)
                        },
                        body={
                            lambda %0:i64[], %1:i32[2] .
                            let %2:i64[] = const 1
                                %3:i64[] = add %0 %2
                            in (%3, %1)
                        },
                    ]
                in (%16)"
            },
        );
    }

    #[test]
    fn test_tile_load() {
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let row = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                let column = context.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
                Ok(vec![tile_load(context, &inputs[0], [2, 2], &[row, column], -1i32)?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [3, 5])))],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[3, 5]> .
                let %1:dimension<0> = const 0
                    %2:i64[] = const 1
                    %3:dimension<2> = const 2
                    %4:i64[] = const 3
                    %5:bool[] = compare [direction=LessThan] %2 %4
                    %6:i64[] = select %5 %2 %4
                    %7:dimension<tile_index_1 ∈ [0, 4)> = dimension_from_scalar [bounds=[0, 4)] %6
                    %8:dimension<2> = const 2
                    %9:dimension<tile_index_1 * 2 ∈ [0, 7)> = dimension_mul %7 %8
                    %10:i32[] = const -1
                    %11:i32[2, 2] = tile_load [block_shape=[2, 2], boundary=Masked] %0 %1 %9 %10
                in (%11)"
            },
        );
        let source = ArrayReference::new(
            Array::from_elements(ArrayType::new_static(DataType::I32, [3, 5]), &(0..15i32).collect::<Vec<_>>())
                .unwrap(),
        );
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Reference(source)]),
            Ok(vec![ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[2i32, 3, 7, 8]).unwrap(),
            )]),
        );

        // `tile_load` accepts `ReferenceView`s and `KernelFill` padding values (e.g., `ScalarLiteral`), converts
        // padding scalars to narrow floating-point referent types, propagates manual axis variation onto the padding
        // scalar, and rejects out-of-range literals and unreduced sources.
        let (_, sliced_bf16) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let view = reference_slice(&inputs[0], &[Some(1..4)])?;
                let index = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(1)?))?;
                Ok(vec![tile_load(context, &view, [2], &[index], -0.5f32)?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::BF16, [5])))],
        )
        .unwrap();
        let bf16_source =
            ArrayReference::new(Array::vector([1.0f32, 2.0, 3.0, 4.0, 5.0].map(bf16::from_f32).to_vec()).unwrap());
        let expected_bf16 = Array::vector([4.0f32, -0.5].map(bf16::from_f32).to_vec()).unwrap();
        assert_eq!(
            sliced_bf16.interpret(vec![ArrayIrValue::Reference(bf16_source.clone())]),
            Ok(vec![ArrayIrValue::Array(expected_bf16.clone())]),
        );

        let (_, literal_bf16) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let view = reference_slice(&inputs[0], &[Some(1..4)])?;
                let index = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(1)?))?;
                Ok(vec![tile_load(context, &view, [2], &[index], ScalarLiteral::FloatingPoint("-0.5"))?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::BF16, [5])))],
        )
        .unwrap();
        assert_eq!(
            literal_bf16.interpret(vec![ArrayIrValue::Reference(bf16_source)]),
            Ok(vec![ArrayIrValue::Array(expected_bf16)]),
        );
        let out_of_range = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let index = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], [2], &[index], ScalarLiteral::Integer("3000000000"))?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [3])))],
        );
        assert_eq!(
            out_of_range.map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel literal `3000000000` is out of range for the element data type `i32`",
            ))),
        );

        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["m"]).unwrap();
        let varying_source = ArrayType::new_static(DataType::F32, [3]).with_sharding(Some(varying)).unwrap();
        let (_, varying_program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let index = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], [2], &[index], 0.0f32)?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(varying_source.clone()))],
        )
        .unwrap();
        assert_eq!(
            varying_program.output_types()[0],
            ArrayIrType::Array(varying_source.with_shape(Shape::new(vec![Dimension::Static(2)]))),
        );

        let unreduced = Sharding::replicated(mesh, 1).with_unreduced_axes(["m"]).unwrap();
        let unreduced_source = ArrayType::new_static(DataType::F32, [3]).with_sharding(Some(unreduced)).unwrap();
        let unreduced_result = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let index = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], [2], &[index], 0.0f32)?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(unreduced_source.clone()))],
        );
        assert_eq!(
            unreduced_result.map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "cannot stage a scalar constant for unreduced array type `{unreduced_source}`",
            )))),
        );
    }

    #[test]
    fn test_tile_load_index_domain() {
        // Loads one tile of width 2 with the fill -1 at a tile index that is an input of the given type.
        let program = |index_type: ArrayIrType, extent: usize| {
            TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| {
                    let context = inputs[0].context();
                    Ok(vec![tile_load(context, &inputs[0], vec![2], &[inputs[1].clone()], -1i32)?])
                },
                vec![
                    ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [extent]))),
                    index_type,
                ],
            )
            .unwrap()
            .1
        };
        let load = |program: &Program<_, _, _, _>, source: Vec<i32>, index| {
            let source = ArrayReference::new(Array::vector(source).unwrap());
            program.interpret(vec![ArrayIrValue::Reference(source), index])
        };
        let tile = |elements: [i32; 2]| Ok(vec![ArrayIrValue::Array(Array::vector(elements.to_vec()).unwrap())]);
        let scalar = |index: i64| ArrayIrValue::Array(Array::scalar(index).unwrap());
        let dimension = |index: usize| ArrayIrValue::Dimension(DimensionValue::constant(index).unwrap());
        let coordinate = |upper: usize| {
            ArrayIrType::Dimension(DimensionType::new("index", DimensionBounds::non_negative(Some(upper)).unwrap()))
        };
        let unbounded = ArrayIrType::Dimension(DimensionType::new("index", DimensionBounds::unbounded()));
        let scalar_index = program(ArrayIrType::Array(ArrayType::scalar(DataType::I64)), 2);
        let dimension_index = program(coordinate(2), 2);
        let unbounded_index = program(unbounded, 2);

        // An unsigned `u8` index into a source with at least `u8::MAX` tiles (e.g., `limit == 255` at extent 510 or
        // `limit == 256` at extent 512) needs neither clamping nor a runtime assertion on `dimension_from_scalar`, so
        // the entire load carries only its reference read effect.
        let pure_u8_at_limit = program(ArrayIrType::Array(ArrayType::scalar(DataType::U8)), 510);
        assert_eq!(pure_u8_at_limit.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
        assert_eq!(
            pure_u8_at_limit.to_string(),
            indoc! {"
                lambda %0:ref<i32[510]>, %1:u8[] .
                let %2:dimension<tile_index_0 ∈ [0, 256)> = \
                    dimension_from_scalar [bounds=[0, 256), requires_runtime_assertion=false] %1
                    %3:dimension<2> = const 2
                    %4:dimension<tile_index_0 * 2 ∈ [0, 511)> = dimension_mul %2 %3
                    %5:i32[] = const -1
                    %6:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %4 %5
                in (%6)"
            },
        );
        assert_eq!(
            load(&pure_u8_at_limit, (0..510).collect(), ArrayIrValue::Array(Array::scalar(255u8).unwrap())),
            tile([-1, -1]),
        );

        let pure_u8 = program(ArrayIrType::Array(ArrayType::scalar(DataType::U8)), 512);
        assert_eq!(pure_u8.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
        assert_eq!(
            pure_u8.to_string(),
            indoc! {"
                lambda %0:ref<i32[512]>, %1:u8[] .
                let %2:dimension<tile_index_0 ∈ [0, 257)> = \
                    dimension_from_scalar [bounds=[0, 257), requires_runtime_assertion=false] %1
                    %3:dimension<2> = const 2
                    %4:dimension<tile_index_0 * 2 ∈ [0, 513)> = dimension_mul %2 %3
                    %5:i32[] = const -1
                    %6:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %4 %5
                in (%6)"
            },
        );

        // An indirect page index covers the full `u32` range even for a small page pool. Clamping the dimension
        // keeps the conversion infallible without losing the tight bound on the element start.
        let page = program(ArrayIrType::Array(ArrayType::scalar(DataType::U32)), 3);
        assert_eq!(page.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
        // On a 32-bit host the exclusive upper bound of the full index domain cannot fit in a `usize`.
        let upper = if usize::BITS == 32 { "∞" } else { "4294967296" };
        assert_eq!(
            page.to_string(),
            formatdoc! {"
                lambda %0:ref<i32[3]>, %1:u32[] .
                let %2:dimension<tile_index_0 ∈ [0, {upper})> = \
                    dimension_from_scalar [bounds=[0, {upper}), requires_runtime_assertion=false] %1
                    %3:dimension<2> = const 2
                    %4:dimension<min(tile_index_0, 2) ∈ [0, 3)> = dimension_min %2 %3
                    %5:dimension<2> = const 2
                    %6:dimension<min(tile_index_0, 2) * 2 ∈ [0, 5)> = dimension_mul %4 %5
                    %7:i32[] = const -1
                    %8:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %6 %7
                in (%8)"
            },
        );
        assert_eq!(load(&page, vec![3, 5, 7], ArrayIrValue::Array(Array::scalar(1u32).unwrap())), tile([7, -1]));
        assert_eq!(load(&page, vec![3, 5, 7], ArrayIrValue::Array(Array::scalar(u32::MAX).unwrap())), tile([-1, -1]));

        // A signed `i8` index into a source with `i8::MAX` tiles (i.e., `limit == 127` at extent 254) likewise stages
        // no upper bound comparison or selection while keeping the non-negativity check on `dimension_from_scalar`.
        let signed_i8_at_limit = program(ArrayIrType::Array(ArrayType::scalar(DataType::I8)), 254);
        assert_eq!(
            signed_i8_at_limit.to_string(),
            indoc! {"
                lambda %0:ref<i32[254]>, %1:i8[] .
                let %2:dimension<tile_index_0 ∈ [0, 128)> = dimension_from_scalar [bounds=[0, 128)] %1
                    %3:dimension<2> = const 2
                    %4:dimension<tile_index_0 * 2 ∈ [0, 255)> = dimension_mul %2 %3
                    %5:i32[] = const -1
                    %6:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %4 %5
                in (%6)"
            },
        );
        assert_eq!(
            load(&signed_i8_at_limit, (0..254).collect(), ArrayIrValue::Array(Array::scalar(127i8).unwrap())),
            tile([-1, -1]),
        );

        // A tile that lies entirely beyond its source takes the fill for every index kind.
        assert_eq!(load(&scalar_index, vec![3, 5], scalar(1)), tile([-1, -1]));
        assert_eq!(load(&dimension_index, vec![3, 5], dimension(1)), tile([-1, -1]));
        assert_eq!(load(&unbounded_index, vec![3, 5], dimension(1)), tile([-1, -1]));
        assert_eq!(load(&scalar_index, vec![3, 5], scalar(7)), tile([-1, -1]));
        assert_eq!(load(&unbounded_index, vec![3, 5], dimension(7)), tile([-1, -1]));

        // A loop index is a signed scalar, so it selects tiles beyond the source like every other index.
        let (_, looped) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                let initial = full::<i32, _>(&context, [2], 0)?;
                let outputs = for_loop(&context, 1..2, vec![inputs[0].clone(), initial], |index, values| {
                    let context = index.context().clone();
                    Ok(vec![values[0].clone(), tile_load(&context, &values[0], vec![2], &[index], -1i32)?])
                })?;
                Ok(vec![outputs[1].clone()])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [2])))],
        )
        .unwrap();
        let source = ArrayReference::new(Array::vector(vec![3i32, 5]).unwrap());
        assert_eq!(looped.interpret(vec![ArrayIrValue::Reference(source)]), tile([-1, -1]));

        // The last valid tile of a source of length 3 is partial.
        let partial_scalar_index = program(ArrayIrType::Array(ArrayType::scalar(DataType::I64)), 3);
        let partial_dimension_index = program(coordinate(2), 3);
        assert_eq!(load(&partial_scalar_index, vec![3, 5, 7], scalar(1)), tile([7, -1]));
        assert_eq!(load(&partial_dimension_index, vec![3, 5, 7], dimension(1)), tile([7, -1]));
        assert_eq!(load(&partial_dimension_index, vec![3, 5, 7], dimension(0)), tile([3, 5]));

        // Indices whose unclamped element start would overflow the canonical dimension width are clamped first, so
        // the checked multiplication never overflows and they select a tile beyond the source as well.
        assert_eq!(load(&scalar_index, vec![3, 5], scalar(i64::MAX)), tile([-1, -1]));
        assert_eq!(load(&unbounded_index, vec![3, 5], dimension(MAX_DIMENSION_EXTENT)), tile([-1, -1]));
        let unsigned_index = program(ArrayIrType::Array(ArrayType::scalar(DataType::U64)), 2);
        assert_eq!(
            load(&unsigned_index, vec![3, 5], ArrayIrValue::Array(Array::scalar(u64::MAX).unwrap())),
            tile([-1, -1]),
        );

        // Negative scalar indices fail their checked conversion.
        assert_eq!(
            load(&scalar_index, vec![3, 5], scalar(-1)),
            Err(ProgramError::custom(DimensionError::RequirementViolation {
                message: format!(
                    "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `tile_index_0` = -1 is outside \
                     its declared bounds [0, 2)",
                ),
            })),
        );

        // Signed scalar indices are clamped by a comparison and a selection when their type can exceed the number of
        // tiles. The element starts of every index kind are bounded.
        assert_eq!(
            scalar_index.to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:i64[] .
                let %2:i64[] = const 1
                    %3:bool[] = compare [direction=LessThan] %1 %2
                    %4:i64[] = select %3 %1 %2
                    %5:dimension<tile_index_0 ∈ [0, 2)> = dimension_from_scalar [bounds=[0, 2)] %4
                    %6:dimension<2> = const 2
                    %7:dimension<tile_index_0 * 2 ∈ [0, 3)> = dimension_mul %5 %6
                    %8:i32[] = const -1
                    %9:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %7 %8
                in (%9)"
            },
        );
        assert_eq!(
            dimension_index.to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:dimension<index ∈ [0, 2)> .
                let %2:dimension<2> = const 2
                    %3:dimension<index * 2 ∈ [0, 3)> = dimension_mul %1 %2
                    %4:i32[] = const -1
                    %5:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %3 %4
                in (%5)"
            },
        );
        assert_eq!(
            unbounded_index.to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:dimension<index ∈ [0, ∞)> .
                let %2:dimension<1> = const 1
                    %3:dimension<min(index, 1) ∈ [0, 2)> = dimension_min %1 %2
                    %4:dimension<2> = const 2
                    %5:dimension<min(index, 1) * 2 ∈ [0, 3)> = dimension_mul %3 %4
                    %6:i32[] = const -1
                    %7:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %5 %6
                in (%7)"
            },
        );
    }

    #[test]
    fn test_tile_load_index_empty_source() {
        // An oversized index into a physically empty source of the widest extent selects the empty fill tile, even
        // though the start of the first tile beyond that extent does not fit the canonical dimension width.
        let shape = [MAX_DIMENSION_EXTENT, 0];
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let column = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], vec![2, 0], &[inputs[1].clone(), column], -1i32)?])
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, shape))),
                ArrayIrType::Array(ArrayType::scalar(DataType::I64)),
            ],
        )
        .unwrap();
        let source = Array::from_elements::<i32>(ArrayType::new_static(DataType::I32, shape), &[]).unwrap();
        let source = ArrayReference::new(source);
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Reference(source),
                ArrayIrValue::Array(Array::scalar(i64::MAX).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(
                Array::from_elements::<i32>(ArrayType::new_static(DataType::I32, [2, 0]), &[]).unwrap(),
            )]),
        );
    }

    #[test]
    fn test_tile_load_index_widest_source() {
        // The first tile beyond a source of the widest extent starts past the canonical dimension width, so the clamp
        // cannot map every large index to a padded tile. The multiplication then keeps its runtime check, which reports
        // such an index. No backend can materialize a source this wide unless it is empty.
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let column = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], vec![2, 1], &[inputs[1].clone(), column], -1i32)?])
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(
                    DataType::I32,
                    [MAX_DIMENSION_EXTENT, 1],
                ))),
                ArrayIrType::Array(ArrayType::scalar(DataType::I64)),
            ],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[9223372036854775807, 1]>, %1:i64[] .
                let %2:dimension<0> = const 0
                    %3:i64[] = const 4611686018427387904
                    %4:bool[] = compare [direction=LessThan] %1 %3
                    %5:i64[] = select %4 %1 %3
                    %6:dimension<tile_index_0 ∈ [0, 4611686018427387905)> = \
                        dimension_from_scalar [bounds=[0, 4611686018427387905)] %5
                    %7:dimension<2> = const 2
                    %8:dimension<tile_index_0 * 2 ∈ [0, 9223372036854775808)> = \
                        dimension_mul [requires_runtime_assertion=true] %6 %7
                    %9:dimension<1> = const 1
                    %10:i32[] = const -1
                    %11:i32[2, 1] = \
                        tile_load [block_shape=[2, 1], boundary=Masked, requires_runtime_assertion=true] %0 %8 %2 %10
                in (%11)"
            },
        );
    }

    #[test]
    fn test_tile_load_index_placement() {
        // The clamp limit of a scalar index takes the placement of that index, so a pinned host index traces and loads.
        let index_type = ArrayType::scalar(DataType::I64).with_memory(Memory::Host { pinned: true });
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let column = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], vec![2, 2], &[inputs[1].clone(), column], -1i32)?])
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [9, 11]))),
                ArrayIrType::Array(index_type.clone()),
            ],
        )
        .unwrap();
        let source = ArrayReference::new(
            Array::from_elements(ArrayType::new_static(DataType::I32, [9, 11]), &(0..99i32).collect::<Vec<_>>())
                .unwrap(),
        );
        let index = Array::from_logical_bytes(index_type, &0i64.to_ne_bytes()).unwrap();
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Reference(source), ArrayIrValue::Array(index)]),
            Ok(vec![ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[0i32, 1, 11, 12]).unwrap(),
            )]),
        );
    }

    #[test]
    fn test_tile_load_index_empty_tile() {
        // A tile without elements is empty at every index, so even an index whose tile would start beyond the
        // canonical dimension width loads the empty tile.
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let row = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(1)?))?;
                let column = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], vec![1 << 62, 0], &[row, column], -1i32)?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [1, 1])))],
        )
        .unwrap();
        // The result is compared through its type and bytes, because formatting the debug view of an array with an
        // axis this long does not finish.
        let source = ArrayReference::new(Array::matrix(1, 1, vec![7i32]).unwrap());
        let tile = program.interpret(vec![ArrayIrValue::Reference(source)]).map(|mut values| {
            let ArrayIrValue::Array(tile) = values.remove(0) else { unreachable!() };
            (tile.r#type().into_owned(), tile.logical_bytes())
        });
        assert_eq!(tile, Ok((ArrayType::new_static(DataType::I32, [1 << 62, 0]), vec![])));
    }

    #[test]
    fn test_tile_load_pinned_host_source() {
        // The padding value takes the memory placement of the source, so a tile of a pinned host source loads.
        let source_type = ArrayType::new_static(DataType::I32, [3]).with_memory(Memory::Host { pinned: true });
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let index = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], vec![4], &[index], -1i32)?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(source_type.clone()))],
        )
        .unwrap();
        let source = Array::from_elements(source_type, &[3i32, 5, 7]).unwrap();
        let tile_type = ArrayType::new_static(DataType::I32, [4]).with_memory(Memory::Host { pinned: true });
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Reference(ArrayReference::new(source))]),
            Ok(vec![ArrayIrValue::Array(Array::from_elements(tile_type, &[3i32, 5, 7, -1]).unwrap())]),
        );
    }

    #[test]
    fn test_tile_load_invalid() {
        let matrix_reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [3, 5])));

        // Index count and block rank must both match the referent rank.
        let mismatched_indices = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let row = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], [2, 2], &[row], -1i32)?])
            },
            vec![matrix_reference.clone()],
        );
        assert_eq!(
            mismatched_indices.map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel tile indices and block shape must match the source rank",
            ))),
        );
        let mismatched_block = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let index = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], [2], &[index.clone(), index], -1i32)?])
            },
            vec![matrix_reference],
        );
        assert_eq!(
            mismatched_block.map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel tile indices and block shape must match the source rank",
            ))),
        );

        // Tile indices must be dimensions or rank-0 integer arrays.
        for bad_index in [
            ArrayIrValue::Array(Array::scalar(0.0f32).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![0i32]).unwrap()),
        ] {
            let result = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| {
                    let context = inputs[0].context();
                    let index = context.lift(bad_index)?;
                    Ok(vec![tile_load(context, &inputs[0], [2], &[index], -1i32)?])
                },
                vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [3])))],
            );
            assert_eq!(
                result.map(|_| ()),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel tile index must be a dimension or integer scalar array",
                ))),
            );
        }

        // Source referent must have a static shape.
        let dynamic = ArrayType::new(
            DataType::I32,
            Shape::new(vec![DimensionVariable::new("n", DimensionBounds::unbounded()).into()]),
        );
        let dynamic_result = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let index = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![tile_load(context, &inputs[0], [2], &[index], -1i32)?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(dynamic.clone()))],
        );
        assert_eq!(
            dynamic_result.map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "kernel memory access requires a static referent shape but got `{dynamic}`",
            )))),
        );
    }

    #[test]
    fn test_tile_store() {
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let view = reference_slice(&inputs[0], &[Some(1..4)])?;
                tile_store(context, &view, [2], std::slice::from_ref(&inputs[1]), &inputs[2])?;
                Ok(Vec::<Tracer<_>>::new())
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [5]))),
                ArrayIrType::Array(ArrayType::scalar(DataType::I64)),
                ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2])),
            ],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[5]>, %1:i64[], %2:i32[2] .
                let %3:i64[] = const 2
                    %4:bool[] = compare [direction=LessThan] %1 %3
                    %5:i64[] = select %4 %1 %3
                    %6:dimension<tile_index_0 ∈ [0, 3)> = dimension_from_scalar [bounds=[0, 3)] %5
                    %7:dimension<2> = const 2
                    %8:dimension<tile_index_0 * 2 ∈ [0, 5)> = dimension_mul %6 %7
                    () = tile_store [block_shape=[2], boundary=Masked, transforms=[slice(axes=[1:4])]] %0 %8 %2
                in ()"
            },
        );

        // Tile 1 of `1..4` (i.e., length 3) clips `[90, 99]` to `[90]` at element 3 of the root array, while tile 5
        // beyond the slice writes nothing and negative scalar indices fail conversion.
        let target = ArrayReference::new(Array::vector(vec![10i32, 20, 30, 40, 50]).unwrap());
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Reference(target.clone()),
                ArrayIrValue::Array(Array::scalar(1i64).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![90i32, 99]).unwrap()),
            ]),
            Ok(vec![]),
        );
        assert_eq!(target.read().unwrap(), Array::vector(vec![10i32, 20, 30, 90, 50]).unwrap());

        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Reference(target.clone()),
                ArrayIrValue::Array(Array::scalar(5i64).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![77i32, 88]).unwrap()),
            ]),
            Ok(vec![]),
        );
        assert_eq!(target.read().unwrap(), Array::vector(vec![10i32, 20, 30, 90, 50]).unwrap());

        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Reference(target),
                ArrayIrValue::Array(Array::scalar(-1i64).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![77i32, 88]).unwrap()),
            ]),
            Err(ProgramError::custom(DimensionError::RequirementViolation {
                message: format!(
                    "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `tile_index_0` = -1 is outside \
                     its declared bounds [0, 3)",
                ),
            })),
        );

        let mismatched = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                tile_store(context, &inputs[0], [2], &[], &inputs[1])?;
                Ok(Vec::<Tracer<_>>::new())
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [5]))),
                ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2])),
            ],
        );
        assert_eq!(
            mismatched.map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel tile indices and block shape must match the destination rank",
            ))),
        );
    }

    #[test]
    fn test_kernel_fill_into_scalar() {
        // An array element keeps its own type, which the access converts, and a literal takes the element data type.
        assert_eq!(7i32.into_scalar(DataType::F32), Ok(Array::scalar(7i32).unwrap()));
        assert_eq!(ScalarLiteral::Integer("7").into_scalar(DataType::F32), Ok(Array::scalar(7f32).unwrap()));
        assert_eq!(ScalarLiteral::FloatingPoint("0.5").into_scalar(DataType::F64), Ok(Array::scalar(0.5f64).unwrap()));
    }

    #[test]
    fn test_masked_load() {
        // The input window extends past its array, so its padding elements take the fill value as well.
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(1usize, GridExecution::Parallel)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![4],
                        boundary: BoundaryPolicy::Masked,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true, false, true, true])?))?;
            references[1].write(&masked_load(context, &references[0], &mask, 7i32)?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2]).unwrap()], 1),
            Ok(vec![Array::vector(vec![1i32, 7, 7, 7]).unwrap()]),
        );

        // An unsuffixed literal fill is converted from its spelling, which gives the value of the element above, and
        // a literal that the element type cannot represent is rejected instead of wrapping.
        let literal = |fill: ScalarLiteral| {
            KernelDefinition::<NoKernelExtension>::trace(definition.operation().clone(), |(references, _)| {
                let context = references[0].context();
                let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true, false, true, true])?))?;
                references[1].write(&masked_load(context, &references[0], &mask, fill)?)
            })
        };
        assert_eq!(
            literal(ScalarLiteral::Integer("7"))
                .unwrap()
                .interpret(vec![Array::vector(vec![1i32, 2]).unwrap()], 1),
            Ok(vec![Array::vector(vec![1i32, 7, 7, 7]).unwrap()]),
        );
        assert_eq!(
            literal(ScalarLiteral::Integer("3000000000")).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "kernel literal `3000000000` is out of range for the element data type `i32`",
            )))),
        );
    }

    #[test]
    fn test_masked_load_placement() {
        // The fill keeps the exact bits of a NaN payload and the memory placement and layout of the referent.
        let r#type = ArrayType::new_static(DataType::F32, [3])
            .with_memory(Memory::Host { pinned: true })
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let mask_type =
                    ArrayType::new_static(DataType::Boolean, [3]).with_memory(Memory::Host { pinned: true });
                let mask = context.lift(ArrayIrValue::Array(Array::from_elements(mask_type, &[true, false, true])?))?;
                Ok(vec![masked_load(context, &inputs[0], &mask, f32::from_bits(0x7fc00001))?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(r#type.clone()))],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<f32[3][layout=tiled{0}]@Host[Pinned]> .
                let %1:bool[3]@Host[Pinned] = const [true, false, true]
                    %2:f32[]@Host[Pinned] = constant [value=NaN]
                    %3:f32[3][layout=tiled{0}]@Host[Pinned] = \
                        broadcast [output_type=f32[3][layout=tiled{0}]@Host[Pinned], output_axes=[]] %2
                    %4:f32[3][layout=tiled{0}]@Host[Pinned] = masked_load %0 %1 %3
                in (%4)"
            },
        );
        let source = Array::from_elements(r#type.clone(), &[1f32, 2.0, 3.0]).unwrap();
        let outputs = program.interpret(vec![ArrayIrValue::Reference(ArrayReference::new(source))]).unwrap();
        let [ArrayIrValue::Array(output)] = outputs.as_slice() else { unreachable!() };
        assert_eq!(output.r#type().as_ref(), &r#type);
        assert_eq!(
            output.elements::<f32>().unwrap().iter().map(|element| element.to_bits()).collect::<Vec<_>>(),
            vec![1f32.to_bits(), 0x7fc00001, 3f32.to_bits()],
        );
    }

    #[test]
    fn test_masked_load_shapes() {
        let trace = |shape: [usize; 2]| {
            TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| Ok(vec![masked_load(inputs[0].context(), &inputs[0], &inputs[1], -2i32)?]),
                vec![
                    ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, shape))),
                    ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, shape)),
                ],
            )
        };

        // Zero extents produce empty results.
        let (_, program) = trace([0, 3]).unwrap();
        let empty = Array::from_elements(ArrayType::new_static(DataType::I32, [0, 3]), &[0i32; 0]).unwrap();
        let empty_mask = Array::from_elements(ArrayType::new_static(DataType::Boolean, [0, 3]), &[false; 0]).unwrap();
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Reference(ArrayReference::new(empty.clone())),
                ArrayIrValue::Array(empty_mask),
            ]),
            Ok(vec![ArrayIrValue::Array(empty)]),
        );

        // A large representable shape traces without allocating host tiles of that shape.
        let (_, program) = trace([1 << 16, 1 << 16]).unwrap();
        let rendering = indoc! {"
            lambda %0:ref<i32[65536, 65536]>, %1:bool[65536, 65536] .
            let %2:i32[] = constant [value=-2]
                %3:i32[65536, 65536] = broadcast [output_type=i32[65536, 65536], output_axes=[]] %2
                %4:i32[65536, 65536] = masked_load %0 %1 %3
            in (%4)"
        };
        assert_eq!(program.to_string(), rendering);

        // A shape whose storage size is unrepresentable traces the same operations without materializing the fill.
        let (_, program) = trace([MAX_DIMENSION_EXTENT, 4]).unwrap();
        assert_eq!(program.to_string(), rendering.replace("65536, 65536", &format!("{MAX_DIMENSION_EXTENT}, 4")));
    }

    #[test]
    fn test_masked_load_or() {
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::Masked,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation.clone(), |(references, _)| {
            references[1].write(&masked_load_or(references[0].context(), &references[0], -1i32)?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 2),
            Ok(vec![Array::vector(vec![1i32, 2, 3, -1]).unwrap()]),
        );

        // Masked accesses require a reference.
        let result = KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = references[0].read()?;
            references[1].write(&masked_load_or(context, &value, -1i32)?)
        });
        assert_eq!(
            result.map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "kernel memory access requires a reference but got `i32[2]`",
            )))),
        );
    }

    #[test]
    fn test_masked_load_or_manual_variation() {
        // The compact fill carries the variation of a referent that varies along a manual mesh axis, so the masked
        // load traces on that reference.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1).with_varying_manual_axes(["m"]).unwrap();
        let referent = ArrayType::new_static(DataType::F32, [3]).with_sharding(Some(sharding)).unwrap();
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| Ok(vec![masked_load_or(inputs[0].context(), &inputs[0], -1f32)?]),
            vec![ArrayIrType::Reference(ReferenceType::new(referent))],
        )
        .unwrap();
        let sharded = "[sharding={mesh<['m'=2:manual]>, [{}], varying_manual={'m'}}]";
        let scalar = "[sharding={mesh<['m'=2:manual]>, [], varying_manual={'m'}}]";
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:ref<f32[3]{sharded}> .
                let %1:bool[] = constant [value=true]
                    %2:bool[3] = broadcast [output_type=bool[3], output_axes=[]] %1
                    %3:f32[]{scalar} = constant [value=-1.0]
                    %4:f32[3]{sharded} = broadcast [
                        output_type=f32[3]{sharded},
                        output_axes=[],
                    ] %3
                    %5:f32[3]{sharded} = masked_load %0 %2 %4
                in (%5)"
            },
        );
    }

    #[test]
    fn test_masked_load_or_shapes() {
        let trace = |shape: [usize; 2]| {
            TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| Ok(vec![masked_load_or(inputs[0].context(), &inputs[0], -1i32)?]),
                vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, shape)))],
            )
        };

        let (_, program) = trace([0, 3]).unwrap();
        let empty = Array::from_elements(ArrayType::new_static(DataType::I32, [0, 3]), &[0i32; 0]).unwrap();
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Reference(ArrayReference::new(empty.clone()))]),
            Ok(vec![ArrayIrValue::Array(empty)]),
        );

        let (_, program) = trace([1 << 16, 1 << 16]).unwrap();
        let rendering = indoc! {"
            lambda %0:ref<i32[65536, 65536]> .
            let %1:bool[] = constant [value=true]
                %2:bool[65536, 65536] = broadcast [output_type=bool[65536, 65536], output_axes=[]] %1
                %3:i32[] = constant [value=-1]
                %4:i32[65536, 65536] = broadcast [output_type=i32[65536, 65536], output_axes=[]] %3
                %5:i32[65536, 65536] = masked_load %0 %2 %4
            in (%5)"
        };
        assert_eq!(program.to_string(), rendering);

        let (_, program) = trace([MAX_DIMENSION_EXTENT, 4]).unwrap();
        assert_eq!(program.to_string(), rendering.replace("65536, 65536", &format!("{MAX_DIMENSION_EXTENT}, 4")));
    }

    #[test]
    fn test_masked_store() {
        // A store under the validity mask of its own window initializes the masked write-only output.
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::Masked,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5i32, 7])?))?;
            let mask = window_mask(context, &references[0])?;
            masked_store(context, &references[0], &value, &mask)
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));
    }

    #[test]
    fn test_masked_swap() {
        // The swap replaces only the selected valid elements and returns `other` for every other element.
        let window = || ParameterWindow::BlockIndices {
            block_shape: vec![4],
            boundary: BoundaryPolicy::Masked,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let r#type = ArrayType::new_static(DataType::I32, [5]);
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel)]).unwrap(),
            vec![
                (r#type.clone(), KernelParameterAccess::ReadWrite, window()),
                (r#type, KernelParameterAccess::WriteOnly, window()),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true, false, true, true])?))?;
            let replacement = context.lift(ArrayIrValue::Array(Array::vector(vec![9i32, 10, 11, 12])?))?;
            let old = masked_swap(context, &references[0], &replacement, &mask, -1i32)?;
            references[1].write(&old)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap()], 2),
            Ok(
                vec![Array::vector(vec![9i32, 2, 11, 12, 9]).unwrap(), Array::vector(vec![1i32, -1, 3, 4, 5]).unwrap(),]
            ),
        );
    }

    #[test]
    fn test_masked_swap_manual_variation() {
        // The compact fill carries the variation of a referent that varies along a manual mesh axis, so the masked
        // swap traces on that reference.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1).with_varying_manual_axes(["m"]).unwrap();
        let referent = ArrayType::new_static(DataType::F32, [3]).with_sharding(Some(sharding.clone())).unwrap();
        let mask = ArrayType::new_static(DataType::Boolean, [3]).with_sharding(Some(sharding)).unwrap();
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| Ok(vec![masked_swap(inputs[0].context(), &inputs[0], &inputs[1], &inputs[2], -2f32)?]),
            vec![
                ArrayIrType::Reference(ReferenceType::new(referent.clone())),
                ArrayIrType::Array(referent),
                ArrayIrType::Array(mask),
            ],
        )
        .unwrap();
        let sharded = "[sharding={mesh<['m'=2:manual]>, [{}], varying_manual={'m'}}]";
        let scalar = "[sharding={mesh<['m'=2:manual]>, [], varying_manual={'m'}}]";
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:ref<f32[3]{sharded}>, %1:f32[3]{sharded}, %2:bool[3]{sharded} .
                let %3:f32[]{scalar} = constant [value=-2.0]
                    %4:f32[3]{sharded} = broadcast [
                        output_type=f32[3]{sharded},
                        output_axes=[],
                    ] %3
                    %5:f32[3]{sharded} = masked_swap %0 %1 %2 %4
                in (%5)"
            },
        );
    }

    #[test]
    fn test_masked_swap_shapes() {
        let trace = |shape: [usize; 2]| {
            TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| Ok(vec![masked_swap(inputs[0].context(), &inputs[0], &inputs[1], &inputs[2], -3i32)?]),
                vec![
                    ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, shape))),
                    ArrayIrType::Array(ArrayType::new_static(DataType::I32, shape)),
                    ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, shape)),
                ],
            )
        };

        let (_, program) = trace([0, 3]).unwrap();
        let empty = Array::from_elements(ArrayType::new_static(DataType::I32, [0, 3]), &[0i32; 0]).unwrap();
        let empty_mask = Array::from_elements(ArrayType::new_static(DataType::Boolean, [0, 3]), &[false; 0]).unwrap();
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Reference(ArrayReference::new(empty.clone())),
                ArrayIrValue::Array(empty.clone()),
                ArrayIrValue::Array(empty_mask),
            ]),
            Ok(vec![ArrayIrValue::Array(empty)]),
        );

        let (_, program) = trace([1 << 16, 1 << 16]).unwrap();
        let rendering = indoc! {"
            lambda %0:ref<i32[65536, 65536]>, %1:i32[65536, 65536], %2:bool[65536, 65536] .
            let %3:i32[] = constant [value=-3]
                %4:i32[65536, 65536] = broadcast [output_type=i32[65536, 65536], output_axes=[]] %3
                %5:i32[65536, 65536] = masked_swap %0 %1 %2 %4
            in (%5)"
        };
        assert_eq!(program.to_string(), rendering);

        let (_, program) = trace([MAX_DIMENSION_EXTENT, 4]).unwrap();
        assert_eq!(program.to_string(), rendering.replace("65536, 65536", &format!("{MAX_DIMENSION_EXTENT}, 4")));
    }

    #[test]
    fn test_masked_atomic_accumulate() {
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let view = reference_slice(&inputs[0], &[Some(1..4)])?;
                masked_atomic_accumulate(context, &view, &inputs[1], &inputs[2])?;
                Ok(Vec::<Tracer<_>>::new())
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [5]))),
                ArrayIrType::Array(ArrayType::new_static(DataType::I32, [3])),
                ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, [3])),
            ],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[5]>, %1:i32[3], %2:bool[3] .
                let () = masked_atomic_add_update [transforms=[slice(axes=[1:4])]] %0 %1 %2
                in ()"
            },
        );
        let target = ArrayReference::new(Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap());
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Reference(target.clone()),
                ArrayIrValue::Array(Array::vector(vec![10i32, 20, 30]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![true, false, true]).unwrap()),
            ]),
            Ok(vec![]),
        );
        assert_eq!(target.read().unwrap(), Array::vector(vec![1i32, 12, 3, 34, 5]).unwrap());
    }

    #[test]
    fn test_window_mask() {
        // The input window of the second grid point has one valid element, and every output window is in bounds.
        let window = |boundary| ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadOnly,
                    window(BoundaryPolicy::Masked),
                ),
                (
                    ArrayType::new_static(DataType::Boolean, [4]),
                    KernelParameterAccess::WriteOnly,
                    window(BoundaryPolicy::InBounds),
                ),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&window_mask(references[0].context(), &references[0])?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 2),
            Ok(vec![Array::vector(vec![true, true, true, false]).unwrap()]),
        );
    }

    #[test]
    fn test_accumulate() {
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(3usize, GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            accumulate(context, &references[0], &full::<i32, _>(context, [1], 10)?, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1]>, %1:dimension<program_0 ∈ [0, 3)> .
                let %2:i32[] = constant [value=10]
                    %3:i32[1] = broadcast [output_type=i32[1], output_axes=[]] %2
                    () = reference_add_update %0 %3
                in ()"
            },
        );
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 3),
            Ok(vec![Array::vector(vec![11i32, 12, 13]).unwrap()]),
        );
    }

    #[test]
    fn test_accumulate_masked() {
        // The edge window of the second grid point loads, adds, and publishes only its one valid element.
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::Masked,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            accumulate(context, &references[0], &full::<i32, _>(context, [2], 10)?, BoundaryPolicy::Masked)
        })
        .unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:dimension<program_0 ∈ [0, 2)> .
                let %2:i32[] = constant [value=10]
                    %3:i32[2] = broadcast [output_type=i32[2], output_axes=[]] %2
                    %4:bool[] = constant [value=true]
                    %5:bool[2] = broadcast [output_type=bool[2], output_axes=[]] %4
                    %6:i32[2] = zero [type=i32[2]]
                    %7:i32[2] = masked_load %0 %5 %6
                    %8:i32[2] = add %7 %3
                    () = masked_store %0 %8 %5
                in ()"
            },
        );
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 2),
            Ok(vec![Array::vector(vec![11i32, 12, 13]).unwrap()]),
        );
    }

    #[test]
    fn test_accumulate_manual_variation() {
        // Masked and in-bounds accumulations into a referent that varies over a manual mesh axis align values that are
        // invariant over that axis (i.e., both placed on the mesh and unplaced) with `parallel_vary` before adding and
        // storing.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["m"]).unwrap();
        let invariant = Sharding::replicated(mesh, 1);
        let referent = ArrayType::new_static(DataType::F32, [3]).with_sharding(Some(varying)).unwrap();
        let invariant_value = ArrayType::new_static(DataType::F32, [3]).with_sharding(Some(invariant)).unwrap();
        let unplaced_value = ArrayType::new_static(DataType::F32, [3]);
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                accumulate(context, &inputs[0], &inputs[1], BoundaryPolicy::Masked)?;
                accumulate(context, &inputs[0], &inputs[2], BoundaryPolicy::Masked)?;
                accumulate(context, &inputs[0], &inputs[1], BoundaryPolicy::InBounds)?;
                Ok(Vec::<Tracer<_>>::new())
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(referent)),
                ArrayIrType::Array(invariant_value),
                ArrayIrType::Array(unplaced_value),
            ],
        )
        .unwrap();
        let varying = "f32[3][sharding={mesh<['m'=2:manual]>, [{}], varying_manual={'m'}}]";
        let invariant = "f32[3][sharding={mesh<['m'=2:manual]>, [{}]}]";
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:ref<{varying}>, %1:{invariant}, %2:f32[3] .
                let %3:bool[] = constant [value=true]
                    %4:bool[3] = broadcast [output_type=bool[3], output_axes=[]] %3
                    %5:{varying} = zero [type={varying}]
                    %6:{varying} = masked_load %0 %4 %5
                    %7:{varying} = parallel_vary [axis_name=\"m\"] %1
                    %8:{varying} = add %6 %7
                    () = masked_store %0 %8 %4
                    %9:bool[] = constant [value=true]
                    %10:bool[3] = broadcast [output_type=bool[3], output_axes=[]] %9
                    %11:{varying} = zero [type={varying}]
                    %12:{varying} = masked_load %0 %10 %11
                    %13:{invariant} = broadcast [output_type={invariant}, output_axes=[0]] %2
                    %14:{varying} = parallel_vary [axis_name=\"m\"] %13
                    %15:{varying} = add %12 %14
                    () = masked_store %0 %15 %10
                    %16:{varying} = parallel_vary [axis_name=\"m\"] %1
                    () = reference_add_update %0 %16
                in ()"
            },
        );
    }

    #[test]
    fn test_accumulate_broadcasting() {
        // Adds `value` into a read-write vector through windows of 2 elements on a grid of 2 programs. The in-bounds
        // vector has 4 elements, and the masked vector has 3, so its second window has one valid element.
        let accumulate_into = |boundary: BoundaryPolicy, value: Array| {
            let extent = if boundary == BoundaryPolicy::InBounds { 4 } else { 3 };
            let operation = mapped_call(
                Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel)]).unwrap(),
                vec![(
                    ArrayType::new_static(DataType::I32, [extent]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                )],
                vec![],
            )
            .unwrap();
            KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _)| {
                let context = references[0].context();
                let value = context.lift(ArrayIrValue::Array(value.clone()))?;
                accumulate(context, &references[0], &value, boundary)
            })
            .map(|definition| definition.interpret(vec![Array::vector((1..=extent as i32).collect()).unwrap()], 2))
        };

        // Under both policies, the value broadcasts and promotes like the addition of the window and the value, so a
        // rank-0 value, a value with unit extents, and a value with a narrower element type are added to every
        // element of the window.
        for value in [Array::scalar(10i32).unwrap(), Array::vector(vec![10i32]).unwrap(), Array::scalar(10i8).unwrap()]
        {
            assert_eq!(
                accumulate_into(BoundaryPolicy::InBounds, value.clone()),
                Ok(Ok(vec![Array::vector(vec![11i32, 12, 13, 14]).unwrap()])),
            );
            assert_eq!(
                accumulate_into(BoundaryPolicy::Masked, value),
                Ok(Ok(vec![Array::vector(vec![11i32, 12, 13]).unwrap()])),
            );
        }

        // A sum whose type differs from the referent type is rejected under both policies, by the operation that
        // each policy stages to write it.
        assert_eq!(
            accumulate_into(BoundaryPolicy::InBounds, Array::scalar(10i64).unwrap()).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
                "`{REFERENCE_ADD_UPDATE_OPERATION_NAME}` addition output type `i64[2]` must exactly match reference \
                 referent type `i32[2]`",
            ))))),
        );
        assert_eq!(
            accumulate_into(BoundaryPolicy::Masked, Array::scalar(10i64).unwrap()).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "masked memory input `1` type `i64[2]` must exactly match referent type `i32[2]`",
            )))),
        );
        assert_eq!(
            accumulate_into(BoundaryPolicy::InBounds, Array::matrix(1, 2, vec![10i32, 20]).unwrap()).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
                "`{REFERENCE_ADD_UPDATE_OPERATION_NAME}` addition output type `i32[1, 2]` must exactly match \
                 reference referent type `i32[2]`",
            ))))),
        );
        assert_eq!(
            accumulate_into(BoundaryPolicy::Masked, Array::matrix(1, 2, vec![10i32, 20]).unwrap()).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "masked memory input `1` type `i32[1, 2]` must exactly match referent type `i32[2]`",
            )))),
        );
    }

    #[test]
    fn test_accumulate_shapes() {
        let trace = |shape: [usize; 2]| {
            TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| {
                    accumulate(inputs[0].context(), &inputs[0], &inputs[1], BoundaryPolicy::Masked)?;
                    Ok(Vec::<Tracer<_>>::new())
                },
                vec![
                    ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, shape))),
                    ArrayIrType::Array(ArrayType::new_static(DataType::I32, shape)),
                ],
            )
        };

        let (_, program) = trace([0, 3]).unwrap();
        let empty = Array::from_elements(ArrayType::new_static(DataType::I32, [0, 3]), &[0i32; 0]).unwrap();
        let target = ArrayReference::new(empty.clone());
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Reference(target.clone()), ArrayIrValue::Array(empty.clone())]),
            Ok(vec![]),
        );
        assert_eq!(target.read().unwrap(), empty);

        let (_, program) = trace([1 << 16, 1 << 16]).unwrap();
        let rendering = indoc! {"
            lambda %0:ref<i32[65536, 65536]>, %1:i32[65536, 65536] .
            let %2:bool[] = constant [value=true]
                %3:bool[65536, 65536] = broadcast [output_type=bool[65536, 65536], output_axes=[]] %2
                %4:i32[65536, 65536] = zero [type=i32[65536, 65536]]
                %5:i32[65536, 65536] = masked_load %0 %3 %4
                %6:i32[65536, 65536] = add %5 %1
                () = masked_store %0 %6 %3
            in ()"
        };
        assert_eq!(program.to_string(), rendering);

        let (_, program) = trace([MAX_DIMENSION_EXTENT, 4]).unwrap();
        assert_eq!(program.to_string(), rendering.replace("65536, 65536", &format!("{MAX_DIMENSION_EXTENT}, 4")));
    }

    #[test]
    fn test_scratch() {
        let operation = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation.clone(), |(references, _)| {
            let storage = scratch::<i32, _>(references[0].context(), [], 4)?;
            storage.write(&references[0].read()?)?;
            references[1].write(&storage.read()?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::scalar(23i32).unwrap()], 1),
            Ok(vec![Array::scalar(23i32).unwrap()]),
        );

        // The alignment must be a positive power of two.
        let result = KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _)| {
            scratch::<i32, _>(references[0].context(), [], 3)?;
            Ok(())
        });
        assert_eq!(
            result.map(|_| ()),
            Err(KernelError::Program(ProgramError::custom(KernelMemoryError::InvalidAlignment { alignment: 3 }))),
        );
    }

    #[test]
    fn test_async_copy() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let operation = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![
                (vector.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (vector, KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let token = async_copy(context, &references[0], &references[1])?;
            wait(context, &token)
        })
        .unwrap();
        let input = Array::vector(vec![17i32, 29]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_wait() {
        // Only the token of an asynchronous copy completes one.
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [2])));
        let expected = WaitOperation.infer_output_types(std::slice::from_ref(&reference_type), &[]).unwrap_err();
        let result = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                wait(inputs[0].context(), &inputs[0])?;
                Ok(Vec::<Tracer<TracingContext<ArrayIrValue<Array>, KernelOperation>>>::new())
            },
            vec![reference_type],
        );
        assert_eq!(result.map(|_| ()), Err(ProgramError::Type(expected)));
    }

    #[test]
    fn test_compare_dimension() {
        // Each direction compares the dimension value 1 with the constant 1.
        for (direction, expected) in [
            (ComparisonDirection::Equal, true),
            (ComparisonDirection::NotEqual, false),
            (ComparisonDirection::LessThan, false),
            (ComparisonDirection::LessThanOrEqual, true),
            (ComparisonDirection::GreaterThan, false),
            (ComparisonDirection::GreaterThanOrEqual, true),
        ] {
            let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| Ok(vec![compare_dimension(inputs[0].context(), &inputs[0], direction, 1)?]),
                vec![ArrayIrType::Dimension(DimensionType::new(
                    "coordinate",
                    DimensionBounds::non_negative(Some(4)).unwrap(),
                ))],
            )
            .unwrap();
            assert_eq!(
                program.interpret(vec![ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap())]),
                Ok(vec![ArrayIrValue::Array(Array::scalar(expected).unwrap())]),
            );
        }

        // The comparison of a grid coordinate with a constant stays a staged instruction over a constant atom, whose
        // result the body writes.
        let output = ArrayType::scalar(DataType::Boolean);
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(2usize, GridExecution::Sequential)]).unwrap(),
            vec![(output, KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            references[0].write(&compare_dimension(
                references[0].context(),
                &coordinates[0],
                ComparisonDirection::Equal,
                0,
            )?)
        })
        .unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<bool[]>, %1:dimension<program_0 ∈ [0, 2)> .
                let %2:dimension<0> = const 0
                    %3:bool[] = compare [direction=Equal] %1 %2
                    () = reference_write %0 %3
                in ()"
            },
        );
    }

    #[test]
    fn test_reference_slice() {
        let operation = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [2, 3]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::WholeArray,
                ),
                (
                    ArrayType::new_static(DataType::I32, [2, 2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation.clone(), |(references, _)| {
            let view = reference_slice(&references[0], &[None, Some(1..3)])?;
            let value: Tracer<_> = view.read()?;
            references[1].write(&value)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap()], 1),
            Ok(vec![Array::matrix(2, 2, vec![2i32, 3, 5, 6]).unwrap()]),
        );

        // `reference_slice` composes over an existing `ReferenceView`, preserving prior static and dynamic transforms
        // and bindings ahead of the new slice.
        let (_, composed) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let first = reference_slice(&inputs[0], &[None, Some(1..4)])?;
                let second = reference_slice(&first, &[Some(1..2), Some(0..2)])?;
                let dynamic_row = ReferenceView::new(inputs[0].clone())?.dynamic_index(0, &inputs[1])?;
                let row_slice = reference_slice(&dynamic_row, &[Some(1..3)])?;
                Ok(vec![second.read()?, row_slice.read()?])
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [2, 4]))),
                ArrayIrType::Array(ArrayType::scalar(DataType::I32)),
            ],
        )
        .unwrap();
        assert_eq!(
            composed.to_string(),
            indoc! {"
                lambda %0:ref<i32[2, 4]>, %1:i32[] .
                let %2:i32[1, 2] = reference_read [transforms=[slice(axes=[0:2, 1:4]), slice(axes=[1:2, 0:2])]] %0
                    %3:i32[2] = reference_read [transforms=[index(axis=0, index=dynamic), slice(axes=[1:3])]] %0 %1
                in (%2, %3)"
            },
        );
        let matrix = ArrayReference::new(Array::matrix(2, 4, vec![1i32, 2, 3, 4, 5, 6, 7, 8]).unwrap());
        assert_eq!(
            composed
                .interpret(vec![ArrayIrValue::Reference(matrix), ArrayIrValue::Array(Array::scalar(1i32).unwrap()),]),
            Ok(vec![
                ArrayIrValue::Array(Array::matrix(1, 2, vec![6i32, 7]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![6i32, 7]).unwrap()),
            ]),
        );

        // Slices take one non-decreasing in-bounds range per axis.
        let result = KernelDefinition::<NoKernelExtension>::trace(operation.clone(), |(references, _)| {
            reference_slice(&references[0], &[None])?;
            Ok(())
        });
        assert_eq!(
            result.map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "kernel slice has 1 ranges but its reference has rank 2",
            )))),
        );
        let result = KernelDefinition::<NoKernelExtension>::trace(operation.clone(), |(references, _)| {
            reference_slice(&references[0], &[None, Some(Range { start: 2, end: 1 })])?;
            Ok(())
        });
        assert_eq!(
            result.map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "kernel slice range `2..1` is decreasing",
            )))),
        );
        let result = KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _)| {
            reference_slice(&references[0], &[None, Some(1..4)])?;
            Ok(())
        });
        assert_eq!(
            result.map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "reference slice on axis 1 with start 1 and size 3 exceeds input size 3",
            )))),
        );
    }

    #[test]
    fn test_for_loop() {
        let calls = Cell::new(0);
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                for_loop(&context, 0..3, inputs, |index, inputs| {
                    calls.set(calls.get() + 1);
                    index.context().bind(
                        ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                        vec![],
                        &[inputs[0].clone(), index.clone()],
                    )
                })
            },
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::I64))],
        )
        .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i64[] .
                let %1:i64[] = const 0
                    %2:i64[], %3:i64[] = while [iteration_bound=3] %1 %0 [
                        condition={
                            lambda %0:i64[], %1:i64[] .
                            let %2:i64[] = const 3
                                %3:bool[] = compare [direction=LessThan] %0 %2
                            in (%3)
                        },
                        body={
                            lambda %0:i64[], %1:i64[] .
                            let %2:i64[] = add %1 %0
                                %3:i64[] = const 1
                                %4:i64[] = add %0 %3
                            in (%4, %2)
                        },
                    ]
                in (%3)"
            },
        );
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Array(Array::scalar(5i64).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(8i64).unwrap())]),
        );
    }

    #[test]
    fn test_for_loop_empty_range_still_traces_once() {
        let calls = Cell::new(0);
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                for_loop(&context, 0..0, inputs, |_, inputs| {
                    calls.set(calls.get() + 1);
                    Ok(inputs)
                })
            },
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::I64))],
        )
        .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i64[] .
                let %1:i64[] = const 0
                    %2:i64[], %3:i64[] = while [iteration_bound=1] %1 %0 [
                        condition={
                            lambda %0:i64[], %1:i64[] .
                            let %2:i64[] = const 0
                                %3:bool[] = compare [direction=LessThan] %0 %2
                            in (%3)
                        },
                        body={
                            lambda %0:i64[], %1:i64[] .
                            let %2:i64[] = const 1
                                %3:i64[] = add %0 %2
                            in (%3, %1)
                        },
                    ]
                in (%3)"
            },
        );
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Array(Array::scalar(5i64).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(5i64).unwrap())]),
        );
    }

    #[test]
    fn test_for_loop_invalid_range() {
        if let Some(overflow) = (i64::MAX as usize).checked_add(1) {
            let invalid_start = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| {
                    let context = inputs[0].context().clone();
                    for_loop(&context, overflow..overflow, inputs, |_, values| Ok(values))
                },
                vec![ArrayIrType::Array(ArrayType::scalar(DataType::I64))],
            );
            assert_eq!(
                invalid_start.map(|_| ()),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel range start exceeds the signed 64-bit index domain",
                ))),
            );

            let invalid_end = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| {
                    let context = inputs[0].context().clone();
                    for_loop(&context, 0..overflow, inputs, |_, values| Ok(values))
                },
                vec![ArrayIrType::Array(ArrayType::scalar(DataType::I64))],
            );
            assert_eq!(
                invalid_end.map(|_| ()),
                Err(ProgramError::Type(TypeError::invalid("kernel range end exceeds the signed 64-bit index domain",))),
            );
        }
    }

    #[test]
    fn test_zeros() {
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::F32, [2, 3]), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let value = zeros::<f32, _>(references[0].context(), [2, 3])?;
            references[0].write(&value)
        })
        .unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<f32[2, 3]> .
                let %1:f32[2, 3] = zero [type=f32[2, 3]]
                    () = reference_write %0 %1
                in ()"
            },
        );
        assert_eq!(
            definition.interpret(vec![], 1),
            Ok(vec![Array::from_elements(ArrayType::new_static(DataType::F32, [2, 3]), &[0.0f32; 6]).unwrap()]),
        );
    }

    #[test]
    fn test_ones() {
        let operation = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [2, 3]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&ones::<f32, _>(references[0].context(), [2, 3])?)
        })
        .unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<f32[2, 3]> .
                let %1:f32[2, 3] = one [type=f32[2, 3]]
                    () = reference_write %0 %1
                in ()"
            },
        );
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::matrix(2, 3, vec![1f32; 6]).unwrap()]));
    }

    #[test]
    fn test_full() {
        let operation = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [2, 3]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&full::<i32, _>(references[0].context(), [2, 3], 7)?)
        })
        .unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[2, 3]> .
                let %1:i32[] = constant [value=7]
                    %2:i32[2, 3] = broadcast [output_type=i32[2, 3], output_axes=[]] %1
                    () = reference_write %0 %2
                in ()"
            },
        );
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::matrix(2, 3, vec![7i32; 6]).unwrap()]));

        // A shape whose storage size is unrepresentable still stages compactly as a scalar constant and broadcast, and
        // materializing it reports a typed error.
        let (_, unrepresentable) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| Ok(vec![full::<i32, _>(inputs[0].context(), [MAX_DIMENSION_EXTENT, 4], -1i32)?]),
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))],
        )
        .unwrap();
        assert_eq!(
            unrepresentable.interpret(vec![ArrayIrValue::Array(Array::scalar(0i32).unwrap())]),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "shape [{MAX_DIMENSION_EXTENT}, 4] element count does not fit in `usize`",
            )))),
        );
    }

    #[test]
    fn test_iota() {
        let operation = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [2, 3]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&iota::<i32, _>(references[0].context(), [2, 3], 1)?)
        })
        .unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[2, 3]> .
                let %1:i32[2, 3] = iota [type=i32[2, 3], dimension=1]
                    () = reference_write %0 %1
                in ()"
            },
        );
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::matrix(2, 3, vec![0i32, 1, 2, 0, 1, 2]).unwrap()]));
    }

    #[test]
    fn test_dot() {
        let left =
            Array::from_elements(ArrayType::new_static(DataType::F32, [2, 3]), &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
                .unwrap();
        let right =
            Array::from_elements(ArrayType::new_static(DataType::F32, [3, 2]), &[7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0])
                .unwrap();
        let expected =
            Array::from_elements(ArrayType::new_static(DataType::F32, [2, 2]), &[58.0f32, 64.0, 139.0, 154.0]).unwrap();
        assert_eq!(dot(&left, &right), Ok(expected.clone()));

        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::F32, [2, 3]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(ArrayType::new_static(DataType::F32, [3, 2]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(ArrayType::new_static(DataType::F32, [2, 2]), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let result = dot(&references[0].read()?, &references[1].read()?)?;
            references[2].write(&result)
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![left, right], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_dot_invalid_contraction() {
        let input_types = vec![
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2, 3])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [4, 2])),
        ];
        let expected = ArrayIrOperation::<Array>::from(ArrayOperation::Dot(DotOperation::matmul()))
            .infer_output_types(&input_types, &[])
            .unwrap_err();
        let bad_left = Array::matrix(2, 3, vec![0.0f32; 6]).unwrap();
        let bad_right = Array::matrix(4, 2, vec![0.0f32; 8]).unwrap();
        assert_eq!(dot(&bad_left, &bad_right), Err(ProgramError::Type(expected.clone())));
        let result = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| Ok(vec![dot(&inputs[0], &inputs[1])?]),
            input_types,
        );
        assert_eq!(result.map(|_| ()), Err(ProgramError::Type(expected)));
    }

    #[test]
    fn test_static_extent() {
        let r#type = ArrayType::new_static(DataType::F32, [2, 3]);
        assert_eq!(static_extent(&r#type, 1), Ok(3));
        assert_eq!(
            static_extent(&r#type, 2),
            Err(KernelError::Type(TypeError::invalid("kernel shape metadata axis exceeds the input rank"))),
        );

        // A static axis on a partially dynamic shape still resolves, while dynamic and out-of-bounds axes report
        // their distinct errors.
        let mixed = ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionVariable::new("n", DimensionBounds::unbounded()).into(), Dimension::Static(5)]),
        );
        assert_eq!(static_extent(&mixed, 1), Ok(5));
        assert_eq!(
            static_extent(&mixed, 0),
            Err(KernelError::Type(TypeError::invalid("kernel shape metadata requires a static axis extent"))),
        );
        assert_eq!(
            static_extent(&mixed, 2),
            Err(KernelError::Type(TypeError::invalid("kernel shape metadata axis exceeds the input rank"))),
        );
    }

    #[test]
    fn test_tiled_call() {
        let input_types = [ArrayType::new_static(DataType::F32, [3, 5]), ArrayType::new_static(DataType::F32, [4])];
        let output_type = ArrayType::new_static(DataType::F32, [3, 7]);
        let operation = tiled_call(&input_types, output_type.clone(), 2, vec![2, 4], BoundaryPolicy::Masked).unwrap();
        assert_eq!(operation.grid().points(&[2, 2]).unwrap().len(), 4);
        assert_eq!(operation.parameters()[0].mapping().block_shape(), &[3, 5]);
        assert_eq!(operation.parameters()[1].mapping().block_shape(), &[4]);
        assert_eq!(operation.parameters()[2].mapping().block_shape(), &[2, 4]);
        assert_eq!(operation.coordinate_types().len(), 2);

        // The output takes its declared position among the parameters, and the inputs keep their order around it.
        for output_index in 0..=2 {
            let operation =
                tiled_call(&input_types, output_type.clone(), output_index, vec![2, 4], BoundaryPolicy::Masked)
                    .unwrap();
            let mut expected =
                vec![(KernelParameterAccess::ReadOnly, vec![3, 5]), (KernelParameterAccess::ReadOnly, vec![4])];
            expected.insert(output_index, (KernelParameterAccess::WriteOnly, vec![2, 4]));
            assert_eq!(
                operation
                    .parameters()
                    .iter()
                    .map(|parameter| (parameter.access(), parameter.mapping().block_shape().to_vec()))
                    .collect::<Vec<_>>(),
                expected,
            );
        }

        let dynamic_output = ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionVariable::new("n", DimensionBounds::unbounded()).into()]),
        );
        assert_eq!(
            tiled_call(&input_types, dynamic_output, 2, vec![2], BoundaryPolicy::Masked),
            Err(KernelError::Type(TypeError::invalid("kernel output tiling requires a static shape"))),
        );
        assert_eq!(
            tiled_call(&[], ArrayType::scalar(DataType::F32), 0, vec![2], BoundaryPolicy::Masked),
            Err(KernelError::Type(TypeError::invalid("kernel output tile rank must equal its array rank"))),
        );
        assert_eq!(
            tiled_call(&input_types, output_type.clone(), 2, vec![0, 4], BoundaryPolicy::Masked),
            Err(KernelError::Type(TypeError::invalid("kernel output tile extents must be positive"))),
        );
        assert_eq!(
            tiled_call(&input_types, output_type, 3, vec![2, 4], BoundaryPolicy::Masked),
            Err(KernelError::Type(TypeError::invalid("kernel output index exceeds its parameter count"))),
        );

        // Each program writes the tile of the input that its coordinate selects plus 10 into its complete output
        // window, where the element of the last tile that lies past the end of the input is `-1`. The private tile of
        // the last program holds `[19, 9]`, and publication clips it to the output, so only its first element survives.
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let operation =
            tiled_call(std::slice::from_ref(&vector), vector.clone(), 1, vec![2], BoundaryPolicy::Masked).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();
            let tile = tile_load(context, &references[0], vec![2], std::slice::from_ref(&coordinates[0]), -1i32)?;
            let offset = full::<i32, _>(context, [2], 10)?;
            let operation = ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new()));
            let value = context.bind(operation, vec![], &[tile, offset])?.remove(0);
            references[1].write(&value)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![7i32, 8, 9]).unwrap()], 2),
            Ok(vec![Array::vector(vec![17i32, 18, 19]).unwrap()]),
        );
    }

    #[test]
    fn test_shape_div_ceil() {
        assert_eq!(shape_div_ceil(33, 32), Ok(2));
        assert_eq!(shape_div_ceil(0, 32), Ok(0));
        assert_eq!(
            shape_div_ceil(1, 0),
            Err(KernelError::Type(TypeError::invalid("kernel shape ceiling division requires a positive divisor"))),
        );
    }

    #[test]
    fn test_shape_arithmetic() {
        assert_eq!(shape_arithmetic(3, '+', 2), Ok(5));
        assert_eq!(shape_arithmetic(3, '-', 2), Ok(1));
        assert_eq!(shape_arithmetic(3, '*', 2), Ok(6));
        assert_eq!(shape_arithmetic(7, '/', 2), Ok(3));
        assert_eq!(shape_arithmetic(7, '%', 2), Ok(1));
        assert_eq!(
            shape_arithmetic(0, '-', 1),
            Err(KernelError::Type(TypeError::invalid("kernel shape metadata arithmetic `0 - 1` overflows"))),
        );
        assert_eq!(
            shape_arithmetic(usize::MAX, '*', 2),
            Err(KernelError::Type(TypeError::invalid(format!(
                "kernel shape metadata arithmetic `{} * 2` overflows",
                usize::MAX,
            )))),
        );
        assert_eq!(
            shape_arithmetic(4, '/', 0),
            Err(KernelError::Type(TypeError::invalid("kernel shape metadata arithmetic `4 / 0` divides by zero"))),
        );
        assert_eq!(
            shape_arithmetic(4, '%', 0),
            Err(KernelError::Type(TypeError::invalid("kernel shape metadata arithmetic `4 % 0` divides by zero"))),
        );
        assert_eq!(
            shape_arithmetic(4, '<', 2),
            Err(KernelError::Type(TypeError::invalid("unsupported kernel shape metadata operator `<`"))),
        );
    }

    #[test]
    fn test_scalar_literal() {
        let integer = ScalarLiteral::Integer("42");
        let copied = integer;
        let float = ScalarLiteral::FloatingPoint("3.5");
        assert_eq!(copied, integer);
        assert_eq!(Clone::clone(&integer), integer);
        assert_eq!(Clone::clone(&float), float);
        assert_ne!(integer, float);
        assert_ne!(integer, ScalarLiteral::Integer("7"));
        assert_eq!(format!("{integer:?}"), "Integer(\"42\")");
        assert_eq!(format!("{float:?}"), "FloatingPoint(\"3.5\")");
        let map = HashMap::from([(integer, 1usize), (float, 2)]);
        assert_eq!(map.get(&copied), Some(&1));
        assert_eq!(map.get(&float), Some(&2));
        assert_eq!(map.get(&ScalarLiteral::Integer("0")), None);
    }

    #[test]
    fn test_scalar_literal_for_type() {
        let host = Memory::Host { pinned: true };
        let array_type =
            |data_type: DataType| ArrayIrType::Array(ArrayType::new_static(data_type, [2]).with_memory(host));
        let scalar = |data_type: DataType, logical_bytes: &[u8]| {
            Array::from_logical_bytes(ArrayType::scalar(data_type).with_memory(host), logical_bytes).unwrap()
        };

        // Integer literals take numeric element types and floating-point literals take floating-point and complex
        // element types, together with the memory placement of the other input.
        let integer = ScalarLiteral::Integer("2");
        let float = ScalarLiteral::FloatingPoint("2.0");
        assert_eq!(scalar_literal_for_type(integer, &array_type(DataType::U8)), Ok(scalar(DataType::U8, &[2])));
        assert_eq!(
            scalar_literal_for_type(integer, &array_type(DataType::F32)),
            Ok(scalar(DataType::F32, &2.0f32.to_ne_bytes())),
        );
        assert_eq!(
            scalar_literal_for_type(float, &array_type(DataType::F32)),
            Ok(scalar(DataType::F32, &2.0f32.to_ne_bytes())),
        );
        assert_eq!(
            scalar_literal_for_type(float, &array_type(DataType::C64)),
            Ok(scalar(DataType::C64, &[2.0f32.to_ne_bytes(), 0.0f32.to_ne_bytes()].concat())),
        );

        // The negation of an integer zero is an integer zero, so it is not the negative zero that `-0.0` spells.
        assert_eq!(
            scalar_literal_for_type(ScalarLiteral::Integer("-0"), &array_type(DataType::F32)),
            Ok(scalar(DataType::F32, &0f32.to_ne_bytes())),
        );
        assert_eq!(
            scalar_literal_for_type(ScalarLiteral::FloatingPoint("-0.0"), &array_type(DataType::F32)),
            Ok(scalar(DataType::F32, &(-0f32).to_ne_bytes())),
        );

        // An integer literal keeps its magnitude up to the limits of the element type that it takes.
        assert_eq!(
            scalar_literal_for_type(ScalarLiteral::Integer("3000000000"), &array_type(DataType::I64)),
            Ok(scalar(DataType::I64, &3_000_000_000i64.to_ne_bytes())),
        );
        assert_eq!(
            scalar_literal_for_type(ScalarLiteral::Integer("18446744073709551615"), &array_type(DataType::U64)),
            Ok(scalar(DataType::U64, &u64::MAX.to_ne_bytes())),
        );
        assert_eq!(
            scalar_literal_for_type(ScalarLiteral::Integer("-128"), &array_type(DataType::I8)),
            Ok(scalar(DataType::I8, &(-128i8).to_ne_bytes())),
        );
        assert_eq!(
            scalar_literal_for_type(ScalarLiteral::Integer("255"), &array_type(DataType::U8)),
            Ok(scalar(DataType::U8, &[255])),
        );
        assert_eq!(
            scalar_literal_for_type(ScalarLiteral::Integer("3000000000"), &array_type(DataType::F64)),
            Ok(scalar(DataType::F64, &3e9f64.to_ne_bytes())),
        );

        // An integer literal that takes a floating-point element type is not limited by any integer type. These spell
        // `2^127` and `2^128`, and the next one spells `2^53 + 1`, which `f64` rounds to nearest.
        for (literal, data_type, logical_bytes) in [
            ("170141183460469231731687303715884105728", DataType::F64, 2f64.powi(127).to_ne_bytes().to_vec()),
            ("-340282366920938463463374607431768211456", DataType::F64, (-2f64.powi(128)).to_ne_bytes().to_vec()),
            ("170141183460469231731687303715884105728", DataType::F32, 2f32.powi(127).to_ne_bytes().to_vec()),
            ("9007199254740993", DataType::F64, 9007199254740992f64.to_ne_bytes().to_vec()),
        ] {
            assert_eq!(
                scalar_literal_for_type(ScalarLiteral::Integer(literal), &array_type(data_type)),
                Ok(scalar(data_type, &logical_bytes)),
            );
        }

        // A literal that takes a floating-point element type is rounded once, to the nearest value of that type. Each
        // of these literals is next to the midpoint of two values of its element type, where `f64` cannot tell them
        // apart.
        let above_one = (1.0f32 + f32::EPSILON).to_ne_bytes();
        for (literal, data_type, logical_bytes) in [
            ("1.0000000596046448", DataType::F32, above_one.to_vec()),
            ("10000000596046448e-16", DataType::F32, above_one.to_vec()),
            ("-1.0000000596046448", DataType::F32, (-1.0f32 - f32::EPSILON).to_ne_bytes().to_vec()),
            ("1.000000059604644775390625", DataType::F32, 1.0f32.to_ne_bytes().to_vec()),
            ("1.00000005960464477", DataType::F32, 1.0f32.to_ne_bytes().to_vec()),
            ("1.0000000596046448", DataType::C64, [above_one, 0.0f32.to_ne_bytes()].concat()),
            ("1.0000000596046448", DataType::F64, 1.0000000596046448f64.to_ne_bytes().to_vec()),
            ("1.00048828125000001", DataType::F16, 0x3C01u16.to_ne_bytes().to_vec()),
            ("1.00048828125", DataType::F16, 0x3C00u16.to_ne_bytes().to_vec()),
            ("2.5E+2", DataType::F32, 250.0f32.to_ne_bytes().to_vec()),
            ("0.0", DataType::F32, 0.0f32.to_ne_bytes().to_vec()),
            // Zero has every exponent, and an exponent beyond the `i64` range still orders a literal.
            ("0.0e9223372036854775807", DataType::F32, 0.0f32.to_ne_bytes().to_vec()),
            ("0.0e9223372036854775807", DataType::F64, 0.0f64.to_ne_bytes().to_vec()),
            ("0e-99999999999999999999", DataType::F32, 0.0f32.to_ne_bytes().to_vec()),
            ("1e-9223372036854775808", DataType::F32, 0.0f32.to_ne_bytes().to_vec()),
            ("1e-99999999999999999999", DataType::F64, 0.0f64.to_ne_bytes().to_vec()),
        ] {
            assert_eq!(
                scalar_literal_for_type(ScalarLiteral::FloatingPoint(literal), &array_type(data_type)),
                Ok(scalar(data_type, &logical_bytes)),
            );
        }
        assert_eq!(
            scalar_literal_for_type(ScalarLiteral::Integer("1152921573326323713"), &array_type(DataType::F32)),
            Ok(scalar(DataType::F32, &(((1u64 << 60) + (1u64 << 37)) as f32).to_ne_bytes())),
        );
        for literal in ["nan", "inf", "1.5f32", "0x10", "", "1e", "1e+-2", "0e1.5"] {
            assert_eq!(
                scalar_literal_for_type(ScalarLiteral::FloatingPoint(literal), &array_type(DataType::F32)),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "invalid kernel floating-point literal `{literal}`",
                )))),
            );
        }
        for literal in ["", "-", "1.5", "0x10", "+1", "1e3"] {
            for data_type in [DataType::I32, DataType::F32] {
                assert_eq!(
                    scalar_literal_for_type(ScalarLiteral::Integer(literal), &array_type(data_type)),
                    Err(ProgramError::Type(TypeError::invalid(format!("invalid kernel integer literal `{literal}`")))),
                );
            }
        }

        // An integer literal outside of those limits is rejected instead of wrapping.
        for (value, data_type, name) in [
            ("256", DataType::U8, "u8"),
            ("-1", DataType::U8, "u8"),
            ("-129", DataType::I8, "i8"),
            ("18446744073709551616", DataType::U64, "u64"),
            ("9223372036854775808", DataType::I64, "i64"),
            ("340282366920938463463374607431768211456", DataType::U64, "u64"),
        ] {
            assert_eq!(
                scalar_literal_for_type(ScalarLiteral::Integer(value), &array_type(data_type)),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "kernel literal `{value}` is out of range for the element data type `{name}`",
                )))),
            );
        }

        // Every other literal takes its default type, whose limits apply to it as well.
        let default_integer = Array::scalar(2i32).unwrap();
        let default_float = Array::scalar(2.0f64).unwrap();
        assert_eq!(scalar_literal_for_type(float, &array_type(DataType::I32)), Ok(default_float.clone()));
        assert_eq!(scalar_literal_for_type(integer, &array_type(DataType::Boolean)), Ok(default_integer.clone()));
        let dimension = ArrayIrType::Dimension(DimensionType::new("i", DimensionBounds::unbounded()));
        assert_eq!(scalar_literal_for_type(integer, &dimension), Ok(default_integer));
        assert_eq!(scalar_literal_for_type(float, &dimension), Ok(default_float));
        assert_eq!(
            scalar_literal_for_type(ScalarLiteral::Integer("3000000000"), &dimension),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel literal `3000000000` is out of range for the element data type `i32`",
            ))),
        );
    }

    #[test]
    fn test_scalar_literal_for_data_type() {
        let integer = |spelling: &'static str, data_type: DataType| {
            scalar_literal_for_data_type(ScalarLiteral::Integer(spelling), data_type)
        };
        let float = |spelling: &'static str, data_type: DataType| {
            scalar_literal_for_data_type(ScalarLiteral::FloatingPoint(spelling), data_type)
        };

        // An integer literal keeps its exact value in an integer element type, beyond the integers that `f64` holds.
        assert_eq!(integer("9007199254740993", DataType::I64), Ok(Array::scalar(9007199254740993i64).unwrap()));
        assert_eq!(integer("18446744073709551615", DataType::U64), Ok(Array::scalar(u64::MAX).unwrap()));
        assert_eq!(integer("-128", DataType::I8), Ok(Array::scalar(-128i8).unwrap()));
        assert_eq!(
            integer("300", DataType::U8),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel literal `300` is out of range for the element data type `u8`",
            ))),
        );

        // An integer zero has no sign in a floating-point format, however it is spelled, unlike a floating-point zero.
        for spelling in ["0", "-0", "-000"] {
            let zero = integer(spelling, DataType::F32).unwrap();
            assert_eq!(zero.logical_bytes(), 0f32.to_ne_bytes());
            let zero = integer(spelling, DataType::F64).unwrap();
            assert_eq!(zero.logical_bytes(), 0f64.to_ne_bytes());
        }
        assert_eq!(float("-0.0", DataType::F32).unwrap().logical_bytes(), (-0f32).to_ne_bytes());
        assert_eq!(float("-0e5", DataType::F64).unwrap().logical_bytes(), (-0f64).to_ne_bytes());

        // A literal that takes a floating-point format is rounded once, whatever its kind. `16777217` is the midpoint
        // of two `f32` values, and `2^129` exceeds every Rust integer type.
        assert_eq!(integer("16777217", DataType::F32), Ok(Array::scalar(16777216f32).unwrap()));
        assert_eq!(integer("-3", DataType::F16), Array::scalar(-3f32).unwrap().converted_to(DataType::F16));
        assert_eq!(
            integer("680564733841876926926749214863536422912", DataType::F64),
            Ok(Array::scalar(2f64.powi(129)).unwrap()),
        );
        assert_eq!(float("1.0000000596046448", DataType::F32), Ok(Array::scalar(1.0f32 + f32::EPSILON).unwrap()));

        // Every other conversion converts the nearest `f64`, like the same literal with an `f64` suffix.
        for (spelling, data_type) in [
            ("9007199254740993.0", DataType::I64),
            ("1.5", DataType::I64),
            ("-1.5", DataType::I32),
            ("0.5", DataType::Boolean),
            ("300.0", DataType::U8),
        ] {
            let suffixed = Array::scalar(spelling.parse::<f64>().unwrap()).unwrap().converted_to(data_type);
            assert_eq!(float(spelling, data_type), suffixed);
        }
        assert_eq!(integer("2", DataType::Boolean), Array::scalar(2f64).unwrap().converted_to(DataType::Boolean));
        assert_eq!(float("9007199254740993.0", DataType::I64), Ok(Array::scalar(9007199254740992i64).unwrap()));
        assert_eq!(float("1.5", DataType::I64), Ok(Array::scalar(1i64).unwrap()));
    }

    #[test]
    fn test_float_literal_for_data_type() {
        // A narrower floating-point or complex format rounds the result again, so an inexact result is rounded to odd.
        // This literal is `2^53 + 1`, the midpoint of two `f64` values, of which the one above has an odd significand.
        let literal = "9007199254740993.0";
        for data_type in [DataType::F32, DataType::C64, DataType::F16, DataType::BF16] {
            assert_eq!(float_literal_for_data_type(literal, data_type), Ok(9007199254740994.0));
        }

        // Every other element data type converts the nearest `f64`, like the same literal with an `f64` suffix.
        for data_type in [DataType::F64, DataType::C128, DataType::I64, DataType::U64, DataType::Boolean] {
            assert_eq!(float_literal_for_data_type(literal, data_type), Ok(9007199254740992.0));
            assert_eq!(float_literal_for_data_type("-9007199254740993.0", data_type), Ok(-9007199254740992.0));
        }
        assert_eq!(float_literal_for_data_type("0.5", DataType::I64), Ok(0.5));
        assert_eq!(
            float_literal_for_data_type("half", DataType::I64),
            Err(ProgramError::Type(TypeError::invalid("invalid kernel floating-point literal `half`"))),
        );
    }
}
