//! Building kernel calls and staging operations in kernel bodies.
//!
//! The [`kernel`](ryft_macros::kernel) attribute macro and explicit builders using [`KernelDefinition::trace`] bind
//! operations through the context of their values. Generated code, explicit builders, and ordinary program replay
//! therefore use the same operation payloads and evaluation rules.
//!
//!   - [`KernelCall`] invokes portable kernels on arrays. [`KernelCallContext`] binds a [`KernelDefinition`] in an
//!     explicit context for each extension family its operations support. [`KernelCallOperationFamily`] validates the
//!     definition with [`KernelDefinition::validate_for_staging`] and stages the call and its body together.
//!   - [`KernelCallOperation::from_windows`] constructs a call from a [`Grid`], one [`ParameterWindow`] per parameter,
//!     and the types of its scalar prefetch values. A window is the whole array or a block whose starts are
//!     [`MappingExpression`]s over the grid coordinates and the prefetched dimensions. The constructor lowers each
//!     window into a [`BlockMapping`].
//!   - [`KernelCallOperation::from_tiled_output`] derives a parallel grid from the output shape and tile shape. Each
//!     grid point writes a disjoint output tile and can read every input in full.
//!   - [`KernelParameter::whole_array`] creates a parameter that covers the entire array for calls without grid axes or
//!     scalar prefetch values.
//!   - [`KernelReferenceTarget`] lets tile and memory operations accept both root references and [`ReferenceView`]s.
//!     [`KernelReferenceTarget::slice_ranges`] selects a static subwindow of either. [`KernelFill`] supplies fill
//!     values for masked loads and swaps.
//!   - [`KernelRead`] and [`KernelWrite`] let Rust functions borrow references and views from a kernel body. The caller
//!     selects the view and its access. The function stages operations through the borrowed handle. [`TileRead`] and
//!     [`TileWrite`] do the same for tile views.
//!   - [`KernelContextExtension`] stages operations in a kernel body. [`KernelContextExtension::zeros`],
//!     [`KernelContextExtension::ones`], [`KernelContextExtension::full`], and [`KernelContextExtension::iota`] build
//!     tiles. [`KernelContextExtension::scalar`] lifts static shape metadata into a rank-0 array.
//!     [`KernelContextExtension::compare_dimension`] compares a dimension with a constant in a form that the
//!     [initialization analysis](crate::initialization) recognizes when checking the first step of a sequential axis.
//!     [`KernelContextExtension::for_loop`] and [`KernelContextExtension::while_loop`] stage bounded loops as
//!     [`WhileOperation`]s with a range or an explicit predicate. A `for` loop can group consecutive steps in one
//!     staged iteration. A `while` loop can override the pipeline depth.
//!     [`KernelContextExtension::tile_pipeline`] unrolls a bounded sequence of tile copies and consumers within the
//!     current region with a configurable number of scratch buffers.
//!     [`KernelContextExtension::tile_pipeline_loop`] repeats a fixed window of copies inside a bounded loop.
//!   - [`KernelContextExtension::scratch`] allocates scratch storage. [`KernelContextExtension::tile_load`],
//!     [`KernelContextExtension::tile_store`], [`KernelContextExtension::tile_atomic_accumulate`] and
//!     [`KernelContextExtension::tile_reduce_sum`] access tiles at dynamic offsets.
//!     [`KernelContextExtension::async_copy`] starts a copy between references and [`KernelContextExtension::wait`]
//!     completes it.
//!   - [`KernelContextExtension::snake_tile_indices`] maps a linear work index to a pair of tile indices in alternating
//!     strips. [`KernelContextExtension::image_windows`] loads channels from padded, overlapping image windows.
//!   - [`KernelContextExtension::masked_load`], [`KernelContextExtension::masked_load_or`],
//!     [`KernelContextExtension::masked_store`], [`KernelContextExtension::masked_swap`], and
//!     [`KernelContextExtension::masked_atomic_accumulate`] stage the masked accesses of [`memory`](crate::memory).
//!     [`KernelContextExtension::window_mask`] identifies valid elements. [`KernelContextExtension::accumulate`] adds
//!     into the window with a [`ReferenceAddUpdateOperation`] or a masked load, addition, and masked store.
//!
//! Operations that `ryft-core` already offers as capabilities of kernel body values are not repeated here. Bodies read
//! and write references with [`ReferenceRead`](ryft_core::ReferenceRead) and
//! [`ReferenceWrite`](ryft_core::ReferenceWrite), compare and select with [`Compare`](ryft_core::Compare) and
//! [`Select`](ryft_core::Select), contract arrays with [`Dot`](ryft_core::Dot) and [`ScaledDot`](ryft_core::ScaledDot),
//! accumulate atomically with [`ReferenceAtomicAddUpdate`](ryft_core::ReferenceAtomicAddUpdate), convert element types
//! with [`ConvertElementType`](ryft_core::ConvertElementType), and branch with [`Condition`](ryft_core::Condition).
//! Inside a kernel call, writing a complete tile to a mapped output window publishes only its intersection with the
//! full output shape.
//!
//! The macro generates checked shape expressions directly. It preserves the spelling of unsuffixed scalar literals
//! until staging determines their element data type.

use std::cell::Cell;
use std::cmp::Ordering;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use ryft_core::macros::{check_builders, check_count};
use ryft_core::{
    Add, AddOperation, Array, ArrayElement, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation,
    ArrayReferenceTransform, ArraySliceAxis, ArrayType, AtomId, Axis, BroadcastOperation, Broadcastable,
    CompareOperation, ComparisonDirection, ConstantOperation, Context, DIMENSION_DATA_TYPE, DataType, Dimension,
    DimensionAddOperation, DimensionBounds, DimensionDivOperation, DimensionError, DimensionFromScalarOperation,
    DimensionMaxOperation, DimensionMemberType, DimensionMinOperation, DimensionMulOperation, DimensionRemOperation,
    DimensionSubOperation, DimensionToScalarOperation, DimensionType, DimensionValue, EffectClass, IotaOperation,
    MAX_DIMENSION_EXTENT, Mul, NamedAxes, NestedTracingContext, OneOperation, Operation, ParallelVaryOperation,
    Placeholder, Program, ProgramBuilder, ProgramError, ProjectedValue, ReferenceAccessMode,
    ReferenceAddUpdateOperation, ReferenceReadOperation, ReferenceTransform, ReferenceView, SaturatingSubOperation,
    SelectOperation, Sharding, ShardingDimension, StagingContext, Tracer, Type, TypeError, Typed, Value,
    ValueDomainDispatch, ValueProjection, WhileOperation, ZeroOperation, infer_reference_view_type,
};

use crate::authoring::control_flow::{
    bind_loop, carry_signature, grouped_loop, range_bounds, range_loop, step_index, validate_carries,
};
use crate::authoring::pipelines::{tile_pipeline, tile_pipeline_loop, tile_pipeline_map, tile_pipeline_phases};
use crate::authoring::tiles::snake_tile_indices;
use crate::calls::{KernelCallOperation, KernelDefinition, KernelError, KernelParameter, KernelTracer};
use crate::contracts::{KernelContract, KernelContractError, KernelEnvironment, KernelNumerics};
use crate::grids::{Grid, GridAxis, GridExecution};
use crate::indexing::{TileLoadOperation, TileStoreOperation};
use crate::initialization::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelInitializationError};
use crate::mappings::{BlockMapping, BlockMappingError, BoundaryPolicy};
use crate::memory::{
    AsyncCopyOperation, KernelMemoryError, MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedStoreOperation,
    MaskedSwapOperation, ScratchOperation, WaitOperation, WindowMaskOperation,
};
use crate::operations::{KernelExtension, KernelOperation, NoKernelExtension};
use crate::validation::KernelParameterAccess;

pub mod control_flow;
pub mod pipelines;
pub mod references;
pub mod tiles;

pub use pipelines::{TileStep, TileStream};
pub use references::{KernelRead, KernelWrite, TileRead, TileWrite};
pub use tiles::ImageWindows;

/// Operation family over [`ArrayIrType`] that represents a [`KernelDefinition`] as a call operation and an attached
/// body program with `Constant` literals. The default [`NoKernelExtension`] covers portable kernels. A backend can
/// implement this trait for each additional extension family that it can represent in the attached body.
pub trait KernelCallOperationFamily<Constant, Extension: KernelExtension = NoKernelExtension>:
    Operation<Type = ArrayIrType>
where
    Constant: Value<Type = ArrayIrType>,
{
    /// Validates `definition` with [`KernelDefinition::validate_for_staging`] and converts it into this operation
    /// family's kernel call operation and attached body program. The effects of a staged [`KernelCallOperation`] rely
    /// on this validation.
    ///
    /// # Errors
    ///
    /// Returns the [`KernelInitializationError`] from [`KernelDefinition::validate_for_staging`] as
    /// [`ProgramError::Custom`], or the [`ProgramError`] from converting the body into this operation family.
    fn stage_kernel_call(
        definition: &KernelDefinition<Extension>,
    ) -> Result<(Self, Program<Constant, Self, Vec<Constant>, Vec<Constant>>), ProgramError>;
}

impl<Extension: KernelExtension> KernelCallOperationFamily<ArrayIrValue<Array>> for KernelOperation<Extension> {
    #[inline]
    fn stage_kernel_call(
        definition: &KernelDefinition,
    ) -> Result<
        (Self, Program<ArrayIrValue<Array>, Self, Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>),
        ProgramError,
    > {
        definition.validate_for_staging().map_err(ProgramError::custom)?;
        let body = definition.body().map_operations(|operation| Ok(operation.clone().with_extension()))?;
        Ok((Self::Call(definition.operation().clone()), body))
    }
}

impl<Extension: KernelExtension> KernelDefinition<Extension> {
    /// Validates that a call to this definition can be staged in a program. Every [`KernelCallOperationFamily`]
    /// implementation calls this function before staging. It runs [`Self::verify`] to reject static failures such as a
    /// write-only output that the body never writes. Otherwise, simplification could remove an unused call and hide
    /// its failure.
    ///
    /// Validation can defer verification only when [`KernelCallOperation::effects`] declares an
    /// [`EffectClass::OrderedAssertion`] that preserves the call even when its results are unused. For a dynamic grid
    /// or unspecialized scalar prefetch values, validation still checks the boundary and body structure (e.g., it
    /// rejects unbounded loops) before deferring launch qualification until execution. If verification exceeds the
    /// default budget, the interpreter or compiler retries with its own budget and reports any failure it encounters.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::verify`] except [`KernelInitializationError::UnsupportedLaunch`] and
    /// [`KernelInitializationError::QualificationLimit`] when the call declares an [`EffectClass::OrderedAssertion`].
    pub fn validate_for_staging(&self) -> Result<(), KernelInitializationError> {
        match self.verify() {
            Ok(_) => Ok(()),
            Err(error)
                if error.is_deferrable() && self.operation().effects().declares(EffectClass::OrderedAssertion) =>
            {
                // The call predicts which launches may need deferred verification from its metadata alone. If that
                // prediction misses a case, reject the call so simplification cannot discard a potential failure.
                Ok(())
            }
            Err(error) => Err(error),
        }
    }
}

/// Array IR [`Context`] that can bind or execute a [`KernelDefinition`]. Every context over [`ArrayIrType`] implements
/// this trait for each `Extension` that its operation family supports through [`KernelCallOperationFamily`]. The
/// default [`NoKernelExtension`] covers portable calls in eager interpretation, kernel tracing, program transforms and
/// backend domains. For a kernel with compiler-specific operations, the definition determines the extension family.
/// Both ordinary and projected calls use the same validation and binding path.
pub trait KernelCallContext<Extension: KernelExtension = NoKernelExtension>: Context<Type = ArrayIrType> {
    /// Binds or executes `definition` on `inputs` in this context, staging it through
    /// [`KernelCallOperationFamily::stage_kernel_call`], which validates it first.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] of [`KernelCallOperationFamily::stage_kernel_call`] or [`Context::bind`].
    fn call_kernel(
        &self,
        definition: &KernelDefinition<Extension>,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError>;

    /// Binds or executes `definition` on projected array `inputs` in this context and projects the outputs back to
    /// array values. Use this function for zero-input calls, where [`KernelCall::call_kernel`] has no input from which
    /// to recover the context.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::call_kernel`], [`ProgramError::InvalidOutputCount`] when the context returns the
    /// wrong number of outputs, or [`ProgramError::Type`] when an output is not an array.
    fn call_projected_kernel(
        &self,
        definition: &KernelDefinition<Extension>,
        inputs: &[ProjectedValue<ArrayType, Self::Value>],
    ) -> Result<Vec<ProjectedValue<ArrayType, Self::Value>>, ProgramError> {
        let inputs = inputs.iter().map(|input| input.value().clone()).collect::<Vec<_>>();
        let outputs = self.call_kernel(definition, &inputs)?;
        check_count!("output", outputs, definition.operation().parameter_output_types().count(), ProgramError);

        outputs
            .into_iter()
            .map(|value| {
                let r#type = value.r#type().into_owned();
                let ArrayIrType::Array(r#type) = r#type else {
                    return Err(ProgramError::Type(TypeError::invalid("kernel call returned a non-array output")));
                };
                Ok(ProjectedValue::new(value, r#type))
            })
            .collect()
    }
}

impl<C: Context<Type = ArrayIrType>, Extension: KernelExtension> KernelCallContext<Extension> for C
where
    C::Operation: KernelCallOperationFamily<C::Constant, Extension>,
{
    #[inline]
    fn call_kernel(
        &self,
        definition: &KernelDefinition<Extension>,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError> {
        let (operation, body) = KernelCallOperationFamily::stage_kernel_call(definition)?;
        self.bind(operation, vec![body], inputs)
    }
}

/// Functional kernel invocation capability for array values. Concrete host arrays use the qualified reference
/// interpreter, and projected symbolic arrays bind the [`KernelCallOperation`] of the definition with its immutable
/// body into their [`KernelCallContext`]. Backend array families may implement this capability through their own
/// compilation domain and selected compiler. A definition remains independently inspectable and compilable through
/// [`KernelDefinition`].
///
/// Host arrays are interpreted through [`KernelDefinition::interpret`] with
/// [`DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS`] as the qualification budget (see [`KernelDefinition::verify`]).
/// Grid points are otherwise not capped, and replay has no step limit because kernel bodies admit only bounded loops.
pub trait KernelCall: Clone + Typed<Type = ArrayType> {
    /// Invokes or stages one portable definition with its ordinary array inputs and results.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] of [`KernelDefinition::interpret`] for concrete host [`Array`] inputs, or of
    /// [`KernelCallContext::call_projected_kernel`] for symbolic [`ProjectedValue`] inputs. A symbolic call with empty
    /// `inputs` fails with [`ProgramError::Type`] because it has no input from which to recover the context.
    fn call_kernel(definition: &KernelDefinition, inputs: &[Self]) -> Result<Vec<Self>, ProgramError>;
}

impl KernelCall for Array {
    #[inline]
    fn call_kernel(definition: &KernelDefinition, inputs: &[Self]) -> Result<Vec<Self>, ProgramError> {
        definition.interpret(inputs.to_vec(), DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS)
    }
}

impl<V: Value<Type = ArrayIrType, Dispatch = ValueDomainDispatch>> KernelCall for ProjectedValue<ArrayType, V>
where
    V::Domain: KernelCallContext,
{
    #[inline]
    fn call_kernel(definition: &KernelDefinition, inputs: &[Self]) -> Result<Vec<Self>, ProgramError> {
        let first = inputs.first().ok_or_else(|| {
            ProgramError::Type(TypeError::invalid(
                "symbolic zero-input kernel calls require an explicit context and definition binding",
            ))
        })?;
        first.value().domain().call_projected_kernel(definition, inputs)
    }
}

/// Physical axes of a bounded cyclic task assignment generated by `#[kernel]`. A worker owns `chunk` consecutive tasks
/// on each round. Its task index is `(round * workers + worker) * chunk + offset`.
#[doc(hidden)]
pub struct CyclicAxis {
    /// Index of the parallel worker axis in the expanded grid. The round axis immediately follows it.
    worker: usize,

    /// Number of parallel workers that share each round.
    workers: usize,

    /// Number of consecutive tasks assigned to each worker per round. A chunk of one omits the offset axis.
    chunk: usize,
}

impl CyclicAxis {
    /// Appends a parallel worker axis followed by sequential rounds and, for chunks larger than one, offsets. Zero
    /// rounds give an empty launch.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] for zero workers, zero chunk size or a task count outside the dimension range, and
    /// [`KernelError::Grid`] for an invalid axis name.
    pub fn append(
        axes: &mut Vec<GridAxis>,
        name: &str,
        workers: usize,
        rounds: usize,
        chunk: usize,
    ) -> Result<Self, KernelError> {
        if workers == 0 || chunk == 0 {
            return Err(TypeError::invalid("cyclic grids require positive worker counts and chunk sizes").into());
        }

        workers
            .checked_mul(chunk)
            .and_then(|stride| stride.checked_mul(rounds.max(1)))
            .filter(|&tasks| tasks <= MAX_DIMENSION_EXTENT)
            .ok_or_else(|| TypeError::invalid("cyclic grid stride or task count exceeds the dimension range"))?;

        let worker = axes.len();
        axes.push(GridAxis::parallel(workers).with_name(name)?);
        axes.push(GridAxis::sequential(rounds).with_name(format!("{name}.round"))?);
        if chunk > 1 {
            axes.push(GridAxis::sequential(chunk).with_name(format!("{name}.offset"))?);
        }

        Ok(Self { worker, workers, chunk })
    }

    /// Returns the task index for block mappings.
    pub fn mapping(&self) -> MappingExpression {
        axis_mapping(self.worker + 1, self.digits())
    }

    /// Stages the same task index in a kernel body traced over the expanded grid.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] if any required coordinate is missing. Propagates errors from staging the
    /// dimension arithmetic.
    pub fn coordinate<Extension: KernelExtension>(
        &self,
        coordinates: &[KernelTracer<Extension>],
    ) -> Result<KernelTracer<Extension>, ProgramError> {
        axis_coordinate("cyclic", coordinates, self.worker + 1, self.digits())
    }

    /// Returns the grid axis and radix of each digit following the round in the logical task index.
    fn digits(&self) -> impl Iterator<Item = (usize, usize)> {
        std::iter::once((self.worker, self.workers)).chain((self.chunk > 1).then_some((self.worker + 2, self.chunk)))
    }
}

/// A parallel grid axis split by `#[kernel]` into groups of adjacent coordinates. The group stays in the original axis
/// position and the offset follows all the declared axes.
#[doc(hidden)]
pub struct GroupedAxis {
    /// Position of the group in the expanded grid.
    outer: usize,

    /// Position and extent of the offset axis, omitted for groups of one.
    offset: Option<(usize, usize)>,
}

impl GroupedAxis {
    /// Divides the extent at `outer` by `group` and appends a parallel offset axis for groups larger than one.
    /// The logical index is `outer * group + offset`. A group of one leaves the grid and index unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] unless the axis is static and parallel, the extent and group size fit the
    /// dimension range, and the group size is a positive divisor of the extent.
    pub fn split(axes: &mut Vec<GridAxis>, outer: usize, group: usize) -> Result<Self, KernelError> {
        let axis = axes
            .get(outer)
            .filter(|axis| axis.execution() == GridExecution::Parallel)
            .ok_or_else(|| TypeError::invalid("grouped grids require a parallel axis"))?;

        let extent =
            axis.extent().value().ok_or_else(|| TypeError::invalid("grouped grids require a static extent"))?;
        if extent > MAX_DIMENSION_EXTENT || group > MAX_DIMENSION_EXTENT {
            return Err(TypeError::invalid("grouped grid extent or group size exceeds the dimension range").into());
        }

        if group == 0 || !extent.is_multiple_of(group) {
            return Err(TypeError::invalid(format!(
                "grid group size {group} must be positive and evenly divide the axis extent {extent}",
            ))
            .into());
        }

        if group == 1 {
            return Ok(Self { outer, offset: None });
        }

        let mut offset = GridAxis::parallel(group);
        if let Some(name) = axis.name() {
            offset = offset.with_name(format!("{name}.offset"))?;
        }

        axes[outer] = axis.clone().with_extent(extent / group);

        let inner = axes.len();

        axes.push(offset);

        Ok(Self { outer, offset: Some((inner, group)) })
    }

    /// Returns the original logical index for block mappings.
    #[inline]
    pub fn mapping(&self) -> MappingExpression {
        axis_mapping(self.outer, self.offset)
    }

    /// Stages the original logical index in the kernel body.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] if a coordinate is missing and propagates dimension arithmetic errors.
    #[inline]
    pub fn coordinate<Extension: KernelExtension>(
        &self,
        coordinates: &[KernelTracer<Extension>],
    ) -> Result<KernelTracer<Extension>, ProgramError> {
        axis_coordinate("grouped", coordinates, self.outer, self.offset)
    }
}

/// Dimension arithmetic over the grid coordinates and the scalar prefetched dimensions of a kernel call.
/// [`KernelCallOperation::from_windows`] lowers these expressions into the [`BlockMapping`] of each parameter. Every
/// operation lowers to the checked dimension operation of `ryft-core` with the same name (e.g.,
/// [`DimensionAddOperation`] for [`MappingExpression::Add`]), so evaluating a mapping reports overflow, underflow of a
/// plain subtraction, and division by zero as errors instead of wrapping.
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
    #[inline]
    pub fn saturating_sub(self, right: Self) -> Self {
        Self::SaturatingSub(Box::new(self), Box::new(right))
    }

    /// Returns the minimum of this expression and `right`.
    #[inline]
    pub fn min(self, right: Self) -> Self {
        Self::Min(Box::new(self), Box::new(right))
    }

    /// Returns the maximum of this expression and `right`.
    #[inline]
    pub fn max(self, right: Self) -> Self {
        Self::Max(Box::new(self), Box::new(right))
    }

    /// Lowers this expression into a mapping program with the given grid coordinates and scalar prefetch inputs. Emit
    /// one instruction per operation without folding it so [`BlockMapping::tiling_axes`] can recognize tilings.
    fn lower(
        &self,
        builder: &mut ProgramBuilder<ArrayIrValue<Array>, ArrayIrOperation<Array>>,
        coordinates: &[AtomId],
        prefetches: &[AtomId],
    ) -> Result<AtomId, KernelError> {
        let (left, right) = match self {
            Self::GridCoordinate(axis) => {
                return coordinates.get(*axis).copied().ok_or_else(|| {
                    TypeError::invalid(format!(
                        "kernel mapping expression references grid axis {}, but the grid has rank {}",
                        axis,
                        coordinates.len(),
                    ))
                    .into()
                });
            }
            Self::Prefetch(index) => {
                return prefetches.get(*index).copied().ok_or_else(|| {
                    TypeError::invalid(format!(
                        "kernel mapping expression references scalar prefetch {}, but the call has {} scalar \
                         prefetch values",
                        index,
                        prefetches.len(),
                    ))
                    .into()
                });
            }
            Self::Constant(value) => {
                let value = DimensionValue::constant(*value).map_err(ProgramError::from)?;
                return Ok(builder.add_constant(ArrayIrValue::Dimension(value)));
            }
            Self::Add(left, right)
            | Self::Sub(left, right)
            | Self::SaturatingSub(left, right)
            | Self::Mul(left, right)
            | Self::Div(left, right)
            | Self::Rem(left, right)
            | Self::Min(left, right)
            | Self::Max(left, right) => (left, right),
        };

        let left = left.lower(builder, coordinates, prefetches)?;
        let right = right.lower(builder, coordinates, prefetches)?;
        let left_type = builder.atoms()[left.index()].r#type();
        let right_type = builder.atoms()[right.index()].r#type();
        let (left_type, right_type) = (left_type.as_dimension_type()?, right_type.as_dimension_type()?);

        let operation = match self {
            Self::Add(..) => DimensionAddOperation::new(left_type, right_type).map(ArrayIrOperation::from),
            Self::Sub(..) => DimensionSubOperation::new(left_type, right_type).map(ArrayIrOperation::from),
            Self::SaturatingSub(..) => Ok(ArrayIrOperation::from(SaturatingSubOperation::new())),
            Self::Mul(..) => DimensionMulOperation::new(left_type, right_type).map(ArrayIrOperation::from),
            Self::Div(..) => DimensionDivOperation::new(left_type, right_type).map(ArrayIrOperation::from),
            Self::Rem(..) => DimensionRemOperation::new(left_type, right_type).map(ArrayIrOperation::from),
            Self::Min(..) => DimensionMinOperation::new(left_type, right_type).map(ArrayIrOperation::from),
            Self::Max(..) => DimensionMaxOperation::new(left_type, right_type).map(ArrayIrOperation::from),
            Self::GridCoordinate(_) | Self::Prefetch(_) | Self::Constant(_) => {
                unreachable!()
            }
        }
        .map_err(ProgramError::from)?;

        Ok(builder.add_instruction(operation, vec![], vec![left, right], None)?[0])
    }
}

impl std::ops::Add for MappingExpression {
    type Output = Self;

    #[inline]
    fn add(self, right: Self) -> Self {
        Self::Add(Box::new(self), Box::new(right))
    }
}

impl std::ops::Sub for MappingExpression {
    type Output = Self;

    #[inline]
    fn sub(self, right: Self) -> Self {
        Self::Sub(Box::new(self), Box::new(right))
    }
}

impl std::ops::Mul for MappingExpression {
    type Output = Self;

    #[inline]
    fn mul(self, right: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(right))
    }
}

impl std::ops::Div for MappingExpression {
    type Output = Self;

    #[inline]
    fn div(self, right: Self) -> Self {
        Self::Div(Box::new(self), Box::new(right))
    }
}

impl std::ops::Rem for MappingExpression {
    type Output = Self;

    #[inline]
    fn rem(self, right: Self) -> Self {
        Self::Rem(Box::new(self), Box::new(right))
    }
}

/// Window of one kernel parameter. [`KernelCallOperation::from_windows`] lowers this declaration into the parameter's
/// [`BlockMapping`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParameterWindow {
    /// Whole array at every grid point, which requires a static array shape. Every element start is a constant zero and
    /// the boundary policy is [`BoundaryPolicy::InBounds`].
    WholeArray,

    /// Block whose element start along each axis is a block index times the block extent of that axis. A constant index
    /// becomes a constant start, and every other index is multiplied by a constant equal to the block extent, so for
    /// positive block extents a grid coordinate or prefetched dimension produces the form that
    /// [`BlockMapping::tiling_axes`] recognizes.
    BlockIndices {
        /// Static extents of the block, including any elements that a masked window must exclude.
        block_shape: Vec<usize>,

        /// Required handling of a block that crosses the boundary of its array.
        boundary: BoundaryPolicy,

        /// Block index per array axis.
        indices: Vec<MappingExpression>,
    },

    /// Block whose element start along each axis is an arbitrary expression. [`BlockMapping::tiling_axes`] recognizes a
    /// constant zero start or a mapping input scaled by a positive block extent. A unit extent admits the
    /// input directly.
    ElementStarts {
        /// Static extents of the block, including any elements that a masked window must exclude.
        block_shape: Vec<usize>,

        /// Required handling of a block that crosses the boundary of its array.
        boundary: BoundaryPolicy,

        /// Element start per array axis.
        starts: Vec<MappingExpression>,
    },
}

impl KernelCallOperation {
    /// Creates a call over `grid` from one [`ParameterWindow`] per array parameter and the types of the scalar prefetch
    /// inputs. Each window becomes a [`BlockMapping`] whose inputs are the grid coordinates followed by the prefetched
    /// dimensions. All mappings share the same input types, which admit every coordinate that `grid` may execute and
    /// satisfy the identity and bound checks of [`Self::new_with_prefetch`]. Parameters, grid coordinates, and prefetch
    /// values keep their order in the body inputs.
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
    /// when the block and array ranks differ, [`BlockMappingError::OutputCountMismatch`] when the number of indices or
    /// starts differs from the block rank, or [`BlockMappingError::InvalidBlockExtent`] when a block extent exceeds
    /// [`MAX_DIMENSION_EXTENT`]. An unrepresentable dimension constant or a dimension operation that rejects its inputs
    /// returns [`KernelError::Program`]. Propagates the errors of [`BlockMapping::new`], [`KernelParameter::new`], and
    /// [`Self::new_with_prefetch`].
    pub fn from_windows(
        grid: Grid,
        parameters: Vec<(ArrayType, KernelParameterAccess, ParameterWindow)>,
        prefetch_types: Vec<ArrayType>,
    ) -> Result<Self, KernelError> {
        let mut input_types =
            grid.axes()
                .iter()
                .enumerate()
                .map(|(index, axis)| {
                    // The largest possible extent is the exclusive upper bound on coordinates. A dynamic extent's own
                    // upper bound is exclusive too. Even an empty axis needs a non-empty type to trace the body.
                    let maximum =
                        match axis.extent() {
                            Dimension::Static(extent) => *extent,
                            Dimension::Dynamic(variable) => {
                                variable.bounds().upper().ok_or_else(|| DimensionError::Unbounded {
                                    dimension: variable.name().to_owned(),
                                })? - 1
                            }
                        };

                    let name = axis.name().map_or_else(|| format!("grid_axis_{index}"), str::to_string);
                    Ok(DimensionType::new(name, DimensionBounds::non_negative(Some(maximum.max(1)))?))
                })
                .collect::<Result<Vec<_>, ProgramError>>()?;

        input_types.extend(
            (0..prefetch_types.len())
                .map(|index| DimensionType::new(format!("prefetch_{index}"), DimensionBounds::unbounded())),
        );

        let grid_rank = grid.rank();
        let parameters = parameters
            .into_iter()
            .enumerate()
            .map(|(parameter, (r#type, access, window))| {
                // Validate both block window forms before lowering expressions. Zipping indices with block extents
                // would otherwise silently discard extra indices or leave axes without a start.
                if let ParameterWindow::BlockIndices { block_shape, indices: expressions, .. }
                | ParameterWindow::ElementStarts { block_shape, starts: expressions, .. } = &window
                {
                    let block_rank = block_shape.len();
                    let array_rank = r#type.rank();
                    if block_rank != array_rank {
                        return Err(BlockMappingError::RankMismatch { block_rank, array_rank }.into());
                    }
                    BlockMapping::validate_block_shape(block_shape, expressions.len())?;
                }

                let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                let inputs =
                    input_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();

                let (coordinates, prefetches) = inputs.split_at(grid_rank);
                let (block_shape, boundary, starts) = match window {
                    ParameterWindow::WholeArray => {
                        let dimensions = r#type.static_dimensions().ok_or_else(|| {
                            TypeError::invalid(format!(
                                "kernel parameter {parameter} with a whole array window requires a static shape",
                            ))
                        })?;

                        let starts = if dimensions.is_empty() {
                            vec![]
                        } else {
                            let zero = DimensionValue::constant(0).map_err(ProgramError::from)?;
                            vec![builder.add_constant(ArrayIrValue::Dimension(zero)); dimensions.len()]
                        };

                        (dimensions, BoundaryPolicy::InBounds, starts)
                    }
                    ParameterWindow::BlockIndices { block_shape, boundary, indices } => {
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

                                    // A zero extent can hide an index that cannot itself be represented as a dimension.
                                    if block == 0 {
                                        DimensionValue::constant(*index).map_err(ProgramError::from)?;
                                    }
                                    let start = DimensionValue::constant(start).map_err(ProgramError::from)?;

                                    return Ok(builder.add_constant(ArrayIrValue::Dimension(start)));
                                }

                                let index = index.lower(&mut builder, coordinates, prefetches)?;
                                let scale = DimensionValue::constant(block).map_err(ProgramError::from)?;
                                let index_type = builder.atoms()[index.index()].r#type();
                                let operation =
                                    DimensionMulOperation::new(index_type.as_dimension_type()?, &scale.r#type())
                                        .map_err(ProgramError::from)?;
                                let scale = builder.add_constant(ArrayIrValue::Dimension(scale));

                                Ok(builder.add_instruction(operation, vec![], vec![index, scale], None)?[0])
                            })
                            .collect::<Result<Vec<_>, KernelError>>()?;

                        (block_shape, boundary, starts)
                    }
                    ParameterWindow::ElementStarts { block_shape, boundary, starts } => {
                        let starts = starts
                            .iter()
                            .map(|start| start.lower(&mut builder, coordinates, prefetches))
                            .collect::<Result<Vec<_>, KernelError>>()?;
                        (block_shape, boundary, starts)
                    }
                };

                let rank = starts.len();
                let program = builder.build(starts, vec![Placeholder; inputs.len()], vec![Placeholder; rank])?;
                KernelParameter::new(r#type, access, BlockMapping::new(program, block_shape, boundary)?)
            })
            .collect::<Result<Vec<_>, KernelError>>()?;

        Self::new_with_prefetch(grid, parameters, prefetch_types)
    }

    /// Creates a call over a parallel [`Grid`] with one point per output tile. Each grid axis has the corresponding
    /// output extent divided by the tile extent, rounded up. [`Self::from_windows`] uses the grid coordinates as block
    /// indices for the output, so distinct grid points write disjoint tiles. The input mappings accept the same
    /// coordinates but ignore them, leaving each entire input available for dynamic tile loads in the body.
    ///
    /// # Parameters
    ///
    ///   - `input_types`: Ordered [`ArrayType`]s of the read-only inputs, each with a static shape.
    ///   - `output_type`: [`ArrayType`] of the write-only output, with a static shape.
    ///   - `output_index`: Position of the output in the parameter list. The inputs retain their relative order. An
    ///     index of `input_types.len()` places the output last.
    ///   - `block_shape`: One positive tile extent per output axis.
    ///   - `boundary`: [`BoundaryPolicy`] for tiles that extend beyond the output shape.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] when `output_index` exceeds `input_types.len()`, when an input or the output has a
    /// dynamic shape, or when `block_shape` has the wrong rank or contains a zero extent. Propagates the errors of
    /// [`Grid::new`] and [`Self::from_windows`].
    pub fn from_tiled_output(
        input_types: &[ArrayType],
        output_type: ArrayType,
        output_index: usize,
        block_shape: Vec<usize>,
        boundary: BoundaryPolicy,
    ) -> Result<Self, KernelError> {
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

        let axes = output_shape
            .dimensions()
            .iter()
            .zip(&block_shape)
            .map(|(&extent, &block)| GridAxis::parallel(extent.div_ceil(block)))
            .collect();
        let grid = Grid::new(axes)?;
        let mut parameters = input_types
            .iter()
            .map(|r#type| (r#type.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray))
            .collect::<Vec<_>>();

        let indices = (0..grid.rank()).map(MappingExpression::GridCoordinate).collect();
        let window = ParameterWindow::BlockIndices { block_shape, boundary, indices };
        parameters.insert(output_index, (output_type, KernelParameterAccess::WriteOnly, window));

        Self::from_windows(grid, parameters, vec![])
    }
}

/// Root reference or [`ReferenceView`] targeted by the tile and memory functions of [`KernelContextExtension`].
pub trait KernelReferenceTarget<V: Value<Type = ArrayIrType>> {
    /// Returns the root reference value that receives the access.
    fn root(&self) -> &V;

    /// Returns the ordered [`ArrayReferenceTransform`]s applied before the access.
    fn transforms(&self) -> Vec<ArrayReferenceTransform>;

    /// Returns the dynamic binding values of [`Self::transforms`] in order.
    fn bindings(&self) -> Vec<V>;

    /// Returns a [`ReferenceView`] that selects one static range per axis of this target's referent. Each entry in
    /// `ranges` is a half-open range of elements or [`None`] for the entire axis. Slicing an existing view preserves
    /// its transforms and dynamic bindings in order and appends the new slice.
    ///
    /// Constructing the view stages nothing. Accesses through [`ReferenceRead`](ryft_core::ReferenceRead),
    /// [`ReferenceWrite`](ryft_core::ReferenceWrite), [`ReferenceSwap`](ryft_core::ReferenceSwap),
    /// [`ReferenceAddUpdate`](ryft_core::ReferenceAddUpdate), and the tile and masked memory functions of
    /// [`KernelContextExtension`] apply the combined transform path to the root reference.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when the target is not a reference with a static referent shape, when the number
    /// of ranges differs from the referent rank, or when a range is decreasing or exceeds its axis.
    fn slice_ranges(
        &self,
        ranges: &[Option<Range<usize>>],
    ) -> Result<ReferenceView<V, ArrayReferenceTransform, V>, ProgramError> {
        let reference = StaticReference::new(self, ReferenceAccessMode::Read)?;
        let dimensions = &reference.dimensions;

        if ranges.len() != dimensions.len() {
            return Err(TypeError::invalid(format!(
                "kernel slice has {} ranges but its reference has rank {}",
                ranges.len(),
                dimensions.len(),
            ))
            .into());
        }

        let axes = ranges
            .iter()
            .zip(dimensions)
            .map(|(range, &extent)| {
                let range = range.clone().unwrap_or(0..extent);
                let size = range.end.checked_sub(range.start).ok_or_else(|| {
                    TypeError::invalid(format!("kernel slice range `{}..{}` is decreasing", range.start, range.end))
                })?;
                Ok(ArraySliceAxis::new(range.start, size, 1))
            })
            .collect::<Result<Vec<_>, ProgramError>>()?;

        reference.into_view()?.with_bound_transform(ArrayReferenceTransform::Slice { axes }, vec![])
    }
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

/// Fill value for the masked loads and swaps of [`KernelContextExtension`]. The access converts the fill to the element
/// data type of its referent. Every [`ArrayElement`] is a fill value.
pub trait KernelFill {
    /// Returns this fill value as a rank-0 host array. The access checks the rank and converts the result to the
    /// referent element type `data_type`. A one-element vector is not a scalar.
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

/// Unsuffixed scalar literal of an annotated kernel body. Its decimal spelling is preserved until staging determines
/// the element data type. Casts and fills supply that type to [`KernelFill::into_scalar`] directly. For a literal next
/// to another input, [`Self::into_scalar_for_type`] infers the type from that input.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ScalarLiteral<'o> {
    /// Integer literal as its decimal spelling without digit separators, which may be negated. The spelling is kept
    /// because a floating-point element type represents integers that no Rust integer type holds.
    Integer(&'o str),

    /// Floating-point literal as its decimal spelling without digit separators, which may be negated. The spelling is
    /// kept because rounding it to `f64` first would round a literal that takes a narrower format twice.
    FloatingPoint(&'o str),
}

impl ScalarLiteral<'_> {
    /// Converts this literal to a rank-0 host array using the type of the other input to the operation. An integer
    /// literal can take any numeric element data type. A floating-point literal can take any floating-point or complex
    /// element data type. In either case, the scalar also inherits the array's memory placement and rank-0 sharding
    /// metadata. If `r#type` is incompatible or is not an array type, the literal takes its default Rust type (i.e.,
    /// `i32` or `f64`) with default placement.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when the array supplying the element data type has unreduced axes. Propagates
    /// errors from [`KernelFill::into_scalar`] and the construction of the placed scalar.
    pub fn into_scalar_for_type(self, r#type: &ArrayIrType) -> Result<Array, ProgramError> {
        let array_type = match (self, r#type) {
            (Self::Integer(_), ArrayIrType::Array(r#type)) if r#type.data_type().is_numeric() => r#type,
            (Self::FloatingPoint(_), ArrayIrType::Array(r#type))
                if r#type.data_type().is_floating_point() || r#type.data_type().is_complex() =>
            {
                r#type
            }
            (Self::Integer(_), _) => return self.into_scalar(DataType::I32),
            (Self::FloatingPoint(_), _) => return self.into_scalar(DataType::F64),
        };
        scalar_for_type(self.into_scalar(array_type.data_type())?, array_type)
    }
}

impl KernelFill for ScalarLiteral<'_> {
    /// Converts this literal to a rank-0 host array with element data type `data_type`. Inputs, masked fills, and casts
    /// use the same conversion so that a literal has the same value wherever it is written.
    ///
    ///   - An integer literal that takes an integer element data type keeps its exact value.
    ///   - A literal that takes a floating-point or complex element data type is rounded once to the nearest value of
    ///     that format. Integer literals can exceed the range of Rust's integer types, and an integer zero has no sign
    ///     (i.e., `-0` is `0`, unlike `-0.0`).
    ///   - Every other conversion (e.g., a floating-point literal that fills integer storage) converts the `f64`
    ///     nearest to the literal, like the same literal with an `f64` suffix.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when an integer literal is out of range for the integer `data_type` (e.g., `256`
    /// for `u8`) or when the spelling is not a decimal literal of its kind.
    fn into_scalar(self, data_type: DataType) -> Result<Array, ProgramError> {
        let spelling = match self {
            Self::Integer(spelling) => {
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
                    let value =
                        spelling.parse::<i128>().ok().filter(|value| range.contains(value)).ok_or_else(|| {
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
            Self::FloatingPoint(spelling) => spelling,
        };

        let (is_negative, magnitude) = match spelling.strip_prefix('-') {
            Some(magnitude) => (true, magnitude),
            None => (false, spelling),
        };

        // Compare decimal magnitudes by the power of ten of their first significant digit and then by the digits
        // themselves. Removing leading and trailing zeros makes equivalent spellings compare equal.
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

        // Rounding to the nearest `f64` first can move a literal onto a midpoint of a narrower format. For example,
        // `1.0000000596046448` would then round down to `1.0f32` instead of up to the next `f32`. Round an inexact
        // intermediate to odd for these formats. With at least two fewer significand bits, neither a representable
        // value nor a midpoint can have an odd `f64` significand, so the literal stays on the correct side of each.
        let is_narrower_format = (data_type.is_floating_point() || data_type.is_complex())
            && !matches!(data_type, DataType::F64 | DataType::C128);
        let value = decimal(magnitude)
            .and_then(|exact| {
                let nearest = magnitude.parse::<f64>().ok()?;
                let bits = nearest.to_bits();
                if !is_narrower_format || !nearest.is_finite() || bits & 1 == 1 {
                    return Some(nearest);
                }

                // An `f64` has at most 767 significant decimal digits, so this spells `nearest` exactly. If `nearest`
                // is even and inexact, choose its neighbor on the side of the literal, whose significand is odd.
                Some(match exact.cmp(&decimal(&format!("{nearest:.800e}"))?) {
                    Ordering::Greater => f64::from_bits(bits + 1),
                    Ordering::Less => f64::from_bits(bits - 1),
                    Ordering::Equal => nearest,
                })
            })
            .ok_or_else(|| TypeError::invalid(format!("invalid kernel floating-point literal `{spelling}`")))?;
        let value = if is_negative { -value } else { value };
        Array::scalar(value)?.converted_to(data_type)
    }
}

/// Operations for authoring a kernel body in an array IR [`Context`]. Each function requires only the operations it
/// binds. For example, [`Self::scratch`] requires [`ScratchOperation`], while [`Self::for_loop`] requires a
/// [`StagingContext`] that can trace the loop condition and body. Use [`KernelCallContext`] to invoke a
/// kernel definition.
///
/// ```rust
/// # use ryft_core::{Array, ArrayIrValue, EagerContext};
/// # use ryft_kernels::{KernelContextExtension, KernelOperation};
/// let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
/// let indices = context.iota::<i32>([3], 0).unwrap();
/// assert_eq!(indices, ArrayIrValue::Array(Array::vector(vec![0i32, 1, 2]).unwrap()));
/// ```
pub trait KernelContextExtension: Context<Type = ArrayIrType> {
    /// Constructs a statically shaped zero tile with the canonical element type of `T`. The active context records the
    /// ordinary [`ZeroOperation`], and no host tile is allocated while tracing.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when an extent exceeds [`MAX_DIMENSION_EXTENT`], and otherwise the errors of
    /// binding the [`ZeroOperation`].
    fn zeros<T: ArrayElement>(&self, shape: impl Into<Vec<usize>>) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<ArrayIrOperation<Array>>,
    {
        let r#type = ArrayType::new_static(T::data_type(), shape);
        validate_tile_shape(&r#type)?;
        let operation = ArrayIrOperation::<Array>::from(ZeroOperation::new(r#type));
        let mut outputs = self.bind(operation, vec![], &[])?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }

    /// Constructs a statically shaped tile of ones with the canonical element type of `T` through the ordinary
    /// [`OneOperation`], without allocating a host tile while tracing.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when an extent exceeds [`MAX_DIMENSION_EXTENT`], and otherwise the errors of
    /// binding the [`OneOperation`].
    fn ones<T: ArrayElement>(&self, shape: impl Into<Vec<usize>>) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<ArrayIrOperation<Array>>,
    {
        let r#type = ArrayType::new_static(T::data_type(), shape);
        validate_tile_shape(&r#type)?;
        let operation = ArrayIrOperation::<Array>::from(OneOperation::new(r#type));
        let mut outputs = self.bind(operation, vec![], &[])?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }

    /// Constructs a statically shaped tile whose elements all equal `value`, with the canonical element type of `T`.
    /// The value is staged as a rank-0 [`ConstantOperation`] and expanded by a [`BroadcastOperation`], so no host tile
    /// is allocated while tracing.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when an extent exceeds [`MAX_DIMENSION_EXTENT`], and otherwise the errors of
    /// constructing or binding the scalar constant and broadcast.
    fn full<T: ArrayElement>(&self, shape: impl Into<Vec<usize>>, value: T) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<ArrayIrOperation<Array>>,
    {
        let value = Array::scalar(value)?;
        let r#type = ArrayType::new_static(T::data_type(), shape);
        validate_tile_shape(&r#type)?;
        let value = scalar_for_type(value, &r#type)?;
        broadcast_scalar(self, value, r#type)
    }

    /// Lifts static shape metadata as a rank-0 array with the numeric element type of `T`. Integer elements must
    /// represent `value` exactly. Floating-point and complex elements round once to their destination format.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] if `T` is not numeric or `value` exceeds the range of an integer type. Propagates
    /// errors from constructing and lifting the array.
    fn scalar<T: ArrayElement>(&self, value: usize) -> Result<Self::Value, ProgramError>
    where
        Self: Context<Constant = ArrayIrValue<Array>>,
    {
        let data_type = T::data_type();
        if !data_type.is_numeric() {
            return Err(TypeError::invalid(format!(
                "kernel `scalar` requires a numeric element data type but got `{data_type}`",
            ))
            .into());
        }

        let scalar = ScalarLiteral::Integer(&value.to_string()).into_scalar(data_type)?;
        self.lift(ArrayIrValue::Array(scalar))
    }

    /// Constructs a statically shaped tile with the canonical element type of `T` whose elements count up from zero
    /// along `axis` and are constant along every other axis, through the ordinary [`IotaOperation`]. For example,
    /// `context.iota::<i32>([n], 0)` stages the vector `[0, 1, ..., n - 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when an extent exceeds [`MAX_DIMENSION_EXTENT`], and otherwise the errors of
    /// constructing or binding the [`IotaOperation`].
    fn iota<T: ArrayElement>(&self, shape: impl Into<Vec<usize>>, axis: usize) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<ArrayIrOperation<Array>>,
    {
        let r#type = ArrayType::new_static(T::data_type(), shape);
        validate_tile_shape(&r#type)?;
        let operation = IotaOperation::new(r#type, axis)?;
        let operation = ArrayIrOperation::<Array>::from(operation);
        let mut outputs = self.bind(operation, vec![], &[])?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }

    /// Compares the dimension `dimension` with the constant `constant` according to `direction` through a
    /// [`CompareOperation`] and returns a rank-0 Boolean array. The constant is a lifted dimension constant and the
    /// comparison is always staged, so a comparison of a grid coordinate with zero (e.g., `k == 0` on a sequential
    /// axis) lets the [initialization analysis](crate::initialization) recognize the first step of that axis.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Custom`] containing a [`DimensionError`] when `constant` exceeds
    /// [`MAX_DIMENSION_EXTENT`], [`ProgramError::Type`] when `dimension` is not a dimension, and the errors of lifting
    /// or binding otherwise.
    fn compare_dimension(
        &self,
        dimension: &Self::Value,
        direction: ComparisonDirection,
        constant: usize,
    ) -> Result<Self::Value, ProgramError>
    where
        Self: Context<Constant = ArrayIrValue<Array>>,
        Self::Operation: From<ArrayIrOperation<Array>>,
    {
        let constant = self.lift(ArrayIrValue::Dimension(DimensionValue::constant(constant)?))?;
        let operation = ArrayIrOperation::<Array>::Compare(CompareOperation::new(direction));
        let mut outputs = self.bind(operation, vec![], &[dimension.clone(), constant])?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }

    /// Stages a bounded range as a [`WhileOperation`] with explicit carried values. A [`CompareOperation`] tests the
    /// index against the end of the range and an [`AddOperation`] increments it. The body receives the absolute index
    /// as a scalar `I64` array. Use a [`DimensionFromScalarOperation`] when an indexing operation needs a dimension.
    /// A state slot that the body only forwards unchanged bypasses the loop and returns the original tracer.
    ///
    /// With partial unrolling, each iteration runs a group of consecutive steps in order. A shorter final group runs
    /// in a separate loop with one iteration. The unrolling budget counts the steps traced in one full group and the
    /// final group, if present. An empty range always traces one step without running it.
    ///
    /// # Parameters
    ///
    ///   - `range`: Half-open iteration range whose bounds fit in `i64`.
    ///   - `unroll_factor`: `None` traces the body once without using the unrolling budget. `Some(n)` groups up to
    ///     `n` steps per iteration, capped at the length of the range.
    ///   - `inputs`: Initial carried values threaded through each step.
    ///   - `function`: Receives the index and current state. Return the next state with the same types and reference
    ///     identities.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for a zero factor, invalid range bounds, incompatible state, a missing or exhausted
    /// unrolling budget or a failure to trace or bind a loop.
    fn for_loop<F>(
        &self,
        range: Range<usize>,
        unroll_factor: Option<usize>,
        inputs: Vec<Self::Value>,
        mut function: F,
    ) -> Result<Vec<Self::Value>, ProgramError>
    where
        Self: StagingContext<Constant = ArrayIrValue<Array>>,
        Self::Operation: From<ArrayIrOperation<Array>>,
        F: FnMut(
            Tracer<NestedTracingContext<Self>>,
            Vec<Tracer<NestedTracingContext<Self>>>,
        ) -> Result<Vec<Tracer<NestedTracingContext<Self>>>, ProgramError>,
    {
        let Some(factor) = unroll_factor else {
            return range_loop(self, range, inputs, function);
        };

        if factor == 0 {
            return Err(TypeError::invalid("kernel loop unroll factor must be positive").into());
        }

        range_bounds(&range)?;

        for input in &inputs {
            validate_kernel_tracer(self, input)?;
        }

        grouped_loop(self, range.len(), factor, inputs, |base, length, mut state| {
            let nested = base.context();
            let signature = carry_signature(nested, &state)?;
            for offset in 0..length {
                let index = step_index(&base, range.start + offset)?;
                state = function(index, state)?;
                validate_carries(nested, &state, &signature, "kernel unrolled loop")?;
            }

            Ok(state)
        })
    }

    /// Stages a [`WhileOperation`] with a runtime predicate and a static upper bound. The predicate and body are each
    /// traced once, in separate contexts with the same ordered state. During execution the loop evaluates the predicate
    /// before each iteration. A false initial predicate forwards the original inputs. After `bound` iterations the loop
    /// returns the final state without evaluating the predicate again.
    ///
    /// # Parameters
    ///
    ///   - `bound`: Maximum number of body executions, from one through [`MAX_DIMENSION_EXTENT`].
    ///   - `pipeline_stages`: Optional pipeline depth for this loop. `None` inherits the kernel schedule and `Some(1)`
    ///     disables lookahead. The interpreter and compilers without pipelining support ignore this hint.
    ///   - `inputs`: Initial loop state, which can be empty.
    ///   - `predicate`: Receives the condition context and current state and returns a rank-0 Boolean array.
    ///   - `function`: Receives the body context and current state and returns the next state. Each slot keeps its
    ///     type. The body must return each reference in its original slot, even when inputs alias.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] for an invalid bound, a zero pipeline stage count or an invalid predicate
    /// type. Propagates errors from tracing either region, validating the loop state and binding the [`WhileOperation`].
    fn while_loop<P, F>(
        &self,
        bound: usize,
        pipeline_stages: Option<usize>,
        inputs: Vec<Self::Value>,
        predicate: P,
        function: F,
    ) -> Result<Vec<Self::Value>, ProgramError>
    where
        Self: StagingContext<Constant = ArrayIrValue<Array>>,
        Self::Operation: From<ArrayIrOperation<Array>>,
        P: FnOnce(
            NestedTracingContext<Self>,
            Vec<Tracer<NestedTracingContext<Self>>>,
        ) -> Result<Tracer<NestedTracingContext<Self>>, ProgramError>,
        F: FnOnce(
            NestedTracingContext<Self>,
            Vec<Tracer<NestedTracingContext<Self>>>,
        ) -> Result<Vec<Tracer<NestedTracingContext<Self>>>, ProgramError>,
    {
        let mut operation = WhileOperation::new();
        if let Some(stages) = pipeline_stages {
            let stages = NonZeroUsize::new(stages)
                .ok_or_else(|| TypeError::invalid("kernel `while` pipeline stage count must be at least 1"))?;
            operation = operation.with_pipeline_stages(stages);
        }

        let operation = operation.with_iteration_bound(bound)?;
        let mut types = inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>();

        // Nested tracing supplies its context through the input tracers. For empty state, use a temporary parameter
        // solely to recover that context. Neither closure sees it, and it never enters the outer trace.
        let empty = inputs.is_empty();
        if empty {
            types.push(ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)));
        }

        let arguments = |mut values: Vec<Tracer<NestedTracingContext<Self>>>| {
            let context = values[0].context().clone();
            if empty {
                values.clear();
            }
            (context, values)
        };

        let (_, mut condition) = NestedTracingContext::trace(
            self.clone(),
            |values| {
                let (context, values) = arguments(values);
                predicate(context, values)
            },
            types.clone(),
        )?;

        let predicate_type = &condition.interface().output_types()[0];
        if !matches!(
            predicate_type,
            ArrayIrType::Array(array) if array.rank() == 0 && array.data_type() == DataType::Boolean
        ) {
            return Err(TypeError::invalid(format!(
                "kernel `while` predicate must be a rank-0 Boolean array, but got `{predicate_type}`",
            ))
            .into());
        }

        let (_, mut body) = NestedTracingContext::trace(
            self.clone(),
            |values| {
                let (context, values) = arguments(values);
                function(context, values)
            },
            types,
        )?;

        if empty {
            check_count!("output", body.output_ids(), 0, ProgramError);
            condition = condition.with_boundary(&[], &[0])?;
            body = body.with_boundary(&[], &[])?;
        }

        bind_loop(self, operation, inputs, condition, body)
    }

    /// Stages a [`ScratchOperation`] that allocates logically uninitialized storage with the canonical element type of
    /// `T`, the static shape `shape`, and a minimum native alignment of `alignment` bytes, scoped to the enclosing
    /// kernel region. The natural alignment of `T` is `align_of::<T>()`.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when an extent exceeds [`MAX_DIMENSION_EXTENT`] and [`ProgramError::Custom`]
    /// holding [`KernelMemoryError::InvalidAlignment`] when `alignment` is not a positive power of two. Propagates
    /// other errors of constructing or binding the operation.
    #[inline]
    fn scratch<T: ArrayElement>(
        &self,
        shape: impl Into<Vec<usize>>,
        alignment: usize,
    ) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<ScratchOperation>,
    {
        bind_scratch(self, ArrayType::new_static(T::data_type(), shape), alignment)
    }

    /// Stages one tile per leading position of a reference in the current kernel region. Ryft issues one copy per
    /// private scratch buffer before the first wait. Each step waits for the current copy and calls `consume` with
    /// the tile index and an immutable snapshot. Ryft reuses the buffer only after `consume` returns. The generated
    /// operations permit overlap on supported targets. The interpreter runs them in order.
    ///
    /// # Parameters
    ///
    ///   - `source`: A statically shaped input reference or static view of shape `[count, ...]`. Every selected element
    ///     must be valid. Handle a partially valid final tile separately with a masked load.
    ///   - `maximum_tiles`: Upper bound on `count`. The definition's shared unrolling budget also applies.
    ///   - `stages`: Maximum number of scratch buffers, capped at `count`. Each buffer is aligned to 16 bytes.
    ///     `None` defaults to two stages. `Some(1)` serializes each copy with its consumer.
    ///   - `consume`: Called while tracing in ascending index order with the leading axis removed. It may update
    ///     captured accumulators. An empty leading axis allocates no scratch and never calls `consume`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an invalid source, a missing leading axis, a dynamic view, an exceeded bound
    /// or zero stages. Propagates errors staging the scratch, copies, waits, reads and consumer. As with
    /// [`Self::async_copy`], [`KernelDefinition::verify`] checks initialization and conflicts between pending accesses.
    #[inline]
    fn tile_pipeline(
        &self,
        source: &impl KernelReferenceTarget<Self::Value>,
        maximum_tiles: usize,
        stages: Option<usize>,
        mut consume: impl FnMut(usize, Self::Value) -> Result<(), ProgramError>,
    ) -> Result<(), ProgramError>
    where
        Self: StagingContext,
        Self::Operation: From<ScratchOperation>
            + From<AsyncCopyOperation>
            + From<WaitOperation>
            + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
    {
        let stages = stages.unwrap_or(2);
        self.tile_pipeline_group([TileStream::rows(source)], maximum_tiles, stages, |i, [value]| consume(i, value))
    }

    /// Maps a linear work index to a pair of `U32` tile indices in a rectangular grid of the given `shape`.
    ///
    /// The traversal splits `minor_axis` into strips of up to `strip_width` tiles. Within each strip, the minor
    /// coordinate varies fastest. The other coordinate reverses direction from one strip to the next, keeping
    /// consecutive tiles close at strip boundaries. For example, `shape = [5, 3]`, `minor_axis = 0` and
    /// `strip_width = 2` visit each tile at the following linear index:
    ///
    /// ```text
    ///   0   2   4
    ///   1   3   5
    ///  10   8   6
    ///  11   9   7
    ///  12  13  14
    /// ```
    ///
    /// Pass a grid coordinate whose bounds fit the traversal or a scalar `U32` array whose value is less than
    /// `shape[0] * shape[1]`. The result is always in array axis order. Use it as the block indices of a
    /// [tile load](Self::tile_load).
    ///
    /// ```rust
    /// # use ryft_core::{Array, ArrayType, DataType, ReferenceWrite, Reshape};
    /// # use ryft_kernels::{BoundaryPolicy, KernelCallOperation, KernelContextExtension, KernelDefinition};
    ///
    /// // The grid has one program per element of the output vector, so 15 programs with indices 0 through 14. Each
    /// // one writes a tile of one element.
    /// let matrix = ArrayType::new_static(DataType::U32, [5, 3]);
    /// let visited = ArrayType::new_static(DataType::U32, [15]);
    /// let call = KernelCallOperation::from_tiled_output(&[matrix], visited, 1, vec![1], BoundaryPolicy::InBounds)
    ///     .unwrap();
    ///
    /// let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
    ///     let context = references[0].context();
    ///
    ///     // The only grid coordinate is the linear index of this program. Its bounds prove that it is less than 15,
    ///     // so the mapping needs no check at execution. Strips are two rows tall because axis 0 is the minor axis.
    ///     let indices = context.snake_tile_indices(&coordinates[0], [5, 3], 0, 2)?;
    ///
    ///     // The result is `[row, column]`, in the order of the matrix axes, whichever axis is the minor one. Here it
    ///     // selects a tile of one element, and the program stores that element at its own position in the output.
    ///     let tile = context.tile_load(&references[0], [1, 1], &indices, None::<u32>)?;
    ///     references[1].write(&tile.reshape([1])?)
    /// })
    /// .unwrap();
    ///
    /// // Number the elements in row-major order to see where each program landed.
    /// //
    /// //    1   2   3        programs 0 to 5 run down and up the first two rows, left to right
    /// //    4   5   6
    /// //    7   8   9        programs 6 to 11 return through the next two rows, right to left
    /// //   10  11  12
    /// //   13  14  15        programs 12 to 14 finish the last, partial strip
    /// let matrix = Array::matrix(5, 3, (1..=15u32).collect()).unwrap();
    /// let visited = Array::vector(vec![1u32, 4, 2, 5, 3, 6, 9, 12, 8, 11, 7, 10, 13, 14, 15]).unwrap();
    /// assert_eq!(definition.interpret(vec![matrix], 15).unwrap(), vec![visited]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an invalid axis, a zero extent or width, a grid size exceeding `u32::MAX`,
    /// an incompatible index type, or a failure to stage the indexing arithmetic.
    #[inline]
    fn snake_tile_indices<Extension: KernelExtension>(
        &self,
        index: &Tracer<Self>,
        shape: [usize; 2],
        minor_axis: impl Into<Axis>,
        strip_width: usize,
    ) -> Result<[Tracer<Self>; 2], ProgramError>
    where
        Self: NamedAxes + StagingContext<Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
    {
        snake_tile_indices(index, shape, minor_axis, strip_width)
    }

    /// Views `source`, a reference of shape `[batch, spatial..., channels]`, as [overlapping windows](ImageWindows)
    /// with unit strides. Each pair in `padding` gives the number of zeros before and after the corresponding spatial
    /// axis. An axis of length `s` with padding `(lo, hi)` and window size `k` contributes `s + lo + hi - k + 1`
    /// positions per image.
    ///
    /// ```rust
    /// # use ryft_core::{Array, ArrayType, DataType, ReferenceWrite, Reshape};
    /// # use ryft_kernels::{BoundaryPolicy, KernelCallOperation, KernelContextExtension, KernelDefinition};
    ///
    /// // One image of two rows, three columns and two channels. A window of two by two pixels and one column of
    /// // padding on the right give `2 - 2 + 1 = 1` position down and `3 + 1 - 2 + 1 = 3` positions across, so three
    /// // windows. The grid has one program per window, and each writes one row of two channels.
    /// let image = ArrayType::new_static(DataType::U32, [1, 2, 3, 2]);
    /// let corners = ArrayType::new_static(DataType::U32, [3, 2]);
    /// let call = KernelCallOperation::from_tiled_output(&[image], corners, 1, vec![1, 2], BoundaryPolicy::InBounds)
    ///     .unwrap();
    ///
    /// let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
    ///     let context = references[0].context();
    ///
    ///     // The view copies nothing. It only records the window size and the padding of each spatial axis.
    ///     let windows = context.image_windows(&references[0], [2, 2], [(0, 0), (0, 1)])?;
    ///
    ///     // Read both channels of the bottom right pixel of this program's window. The first grid coordinate is the
    ///     // window, the offsets select the pixel within it, and the last two arguments select channels 0 and 1.
    ///     let one = context.scalar::<u32>(1)?;
    ///     let zero = context.scalar::<u32>(0)?;
    ///     let pixel = windows.load(&coordinates[0], [&one, &one], &zero, 2)?;
    ///     references[1].write(&pixel.reshape([1, 2])?)
    /// })
    /// .unwrap();
    ///
    /// // Each pixel holds its two channels. The dots are the padding column, which reads as zeros.
    /// //
    /// //    1,2    3,4    5,6    ·          window 0 covers columns 0 and 1
    /// //    7,8    9,10   11,12  ·          window 1 covers columns 1 and 2
    /// //                                    window 2 covers column 2 and the padding
    /// let image = Array::vector((1..=12u32).collect()).unwrap().reshape([1, 2, 3, 2]).unwrap();
    /// let corners = Array::matrix(3, 2, vec![9u32, 10, 11, 12, 0, 0]).unwrap();
    /// assert_eq!(definition.interpret(vec![image], 3).unwrap(), vec![corners]);
    /// ```
    ///
    /// # Errors
    ///
    /// Requires a static source with one to three spatial axes and a byte-sized or wider element type that represents
    /// zero. Rejects an empty or oversized window and dimensions that cannot represent the padded coordinates, row
    /// count or first masked position.
    #[inline]
    fn image_windows<'o, Extension: KernelExtension, const N: usize>(
        &self,
        source: &'o Tracer<Self>,
        window: [usize; N],
        padding: [(usize, usize); N],
    ) -> Result<ImageWindows<'o, Self, N>, ProgramError>
    where
        Self: NamedAxes + StagingContext<Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
    {
        ImageWindows::new(source, window, padding)
    }

    /// Prefetches one tile per [stream](TileStream) at each step. Each of the `stages` slots owns a scratch buffer per
    /// asynchronous copy or an array for a [dynamic block](TileStream::dynamic_blocks). The consumer receives all tiles
    /// in source order after their copies finish. A stream can [index tiles at runtime](TileStream::indexed) and
    /// [delay reuse](TileStream::with_release_delay) of its own buffer after the consumer returns.
    ///
    /// ```rust
    /// # use ryft_core::{Array, ArrayType, DataType, ReferenceView, ReferenceWrite};
    /// # use ryft_kernels::{
    /// #     Grid, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelParameter,
    /// #     KernelParameterAccess, KernelReferenceTarget, TileStream,
    /// # };
    ///
    /// let rows = ArrayType::new_static(DataType::I32, [3, 2]);
    /// let weights = ArrayType::new_static(DataType::I32, [6]);
    /// let call = KernelCallOperation::new(
    ///     Grid::empty(),
    ///     vec![
    ///         KernelParameter::whole_array(rows.clone(), KernelParameterAccess::ReadOnly).unwrap(),
    ///         KernelParameter::whole_array(weights, KernelParameterAccess::ReadOnly).unwrap(),
    ///         KernelParameter::whole_array(rows, KernelParameterAccess::WriteOnly).unwrap(),
    ///     ],
    /// )
    /// .unwrap();
    ///
    /// let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
    ///     // Both streams yield three tiles of shape `[2]`. The first drops the leading axis of the matrix and the
    ///     // second splits the vector into pairs.
    ///     let rows = TileStream::rows(&references[0]);
    ///     let weights = TileStream::chunks(&references[1], 0, 2);
    ///     let output = ReferenceView::new(references[2].clone())?;
    ///
    ///     // Two stages give each stream two scratch buffers. Each slot holds one tile of every stream, so the copies
    ///     // of step `i + 1` are in flight while the consumer of step `i` runs. A slot is refilled only after its
    ///     // consumer returns.
    ///     //
    ///     //   slot 0    copy r0 w0 ── wait ── consume 0 ── copy r2 w2 ──────────────── wait ── consume 2
    ///     //   slot 1    copy r1 w1 ────────────────────── wait ── consume 1
    ///     //
    ///     // The bound of three tiles must cover the three steps.
    ///     references[0].context().tile_pipeline_group([rows, weights], 3, 2, |index, [row, weight]| {
    ///         // The tiles arrive in the order of the streams, after both copies of this step have finished.
    ///         // They are immutable snapshots, so they stay valid when the slot is refilled.
    ///         output.clone().index(0, index)?.write(&(row * weight))
    ///     })
    /// })
    /// .unwrap();
    ///
    /// let rows = Array::matrix(3, 2, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
    /// let weights = Array::vector(vec![1i32, 2, 2, 3, 3, 4]).unwrap();
    /// let expected = Array::matrix(3, 2, vec![1i32, 4, 6, 12, 15, 24]).unwrap();
    /// assert_eq!(definition.interpret(vec![rows, weights], 1).unwrap(), vec![expected]);
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects empty groups, unequal tile counts, partial chunks, out-of-bounds blocks, invalid index types and release
    /// delays of `stages` or more. Propagates errors from [`Self::tile_pipeline`].
    #[inline]
    fn tile_pipeline_group<const N: usize>(
        &self,
        sources: [TileStream<'_, Self::Value>; N],
        maximum_tiles: usize,
        stages: usize,
        mut consume: impl FnMut(usize, [Self::Value; N]) -> Result<(), ProgramError>,
    ) -> Result<(), ProgramError>
    where
        Self: StagingContext,
        Self::Operation: From<ScratchOperation>
            + From<AsyncCopyOperation>
            + From<WaitOperation>
            + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
    {
        tile_pipeline(self, &[sources], maximum_tiles, stages, |_, index, step| consume(index, step.wait_all()?))
    }

    /// Runs one or more phases with a shared ring of `stages` slots. Each phase supplies one [stream](TileStream)
    /// per input. The callback receives the phase number, the step within that phase and the current [tiles](TileStep).
    /// Wait for each input before releasing it. Release can start a prefetch for the next phase while the current phase
    /// is still computing. Only the last phase drains the ring.
    ///
    /// For example, with two stages and two steps per phase, releasing the first input of phase A at step zero starts
    /// copying the first input of phase B. The next wait for slot zero belongs to phase B.
    ///
    /// ```text
    /// slot 0    copy A0 ── wait A0 ── release ── copy B0 ── wait B0 ── release
    /// slot 1    copy A1 ───────────────── wait A1 ── release ── copy B1 ── wait B1 ── release
    /// ```
    ///
    /// ```rust
    /// # use ryft_core::{Array, ArrayType, DataType, ReferenceView, ReferenceWrite};
    /// # use ryft_kernels::{
    /// #     Grid, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelParameter,
    /// #     KernelParameterAccess, KernelReferenceTarget, TileStream,
    /// # };
    ///
    /// let vector = ArrayType::new_static(DataType::I32, [4]);
    /// let call = KernelCallOperation::new(
    ///     Grid::empty(),
    ///     vec![
    ///         KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
    ///         KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap(),
    ///     ],
    /// )
    /// .unwrap();
    ///
    /// let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
    ///     // Phase A reads the first two elements and phase B the last two. Both yield scalar tiles from the same
    ///     // kind of storage, so they can share the two slots.
    ///     let source = &references[0];
    ///     let first = source.slice_ranges(&[Some(0..2)])?;
    ///     let second = source.slice_ranges(&[Some(2..4)])?;
    ///     let phases = [[TileStream::rows(&first)], [TileStream::rows(&second)]];
    ///     let output = ReferenceView::new(references[1].clone())?;
    ///
    ///     // The bound of four tiles covers the steps of both phases together.
    ///     source.context().tile_pipeline_phases(&phases, 4, 2, |phase, index, step| {
    ///         // The copy of this tile started before the callback. Waiting returns an immutable snapshot.
    ///         let tile = step.wait(0)?;
    ///
    ///         // Releasing hands the slot to the step two positions ahead and starts its copy at once.
    ///         //
    ///         //   (A, 0)    slot 0 starts copying B0, while phase A still has a step left
    ///         //   (A, 1)    slot 1 starts copying B1
    ///         //   (B, 0)    nothing is left to copy
    ///         //   (B, 1)    nothing is left to copy, and the pipeline drains
    ///         //
    ///         // Without phases, a second pipeline could issue its first copy only after the first had drained.
    ///         step.release(0)?;
    ///
    ///         // The snapshot outlives the release. Work placed here overlaps the copy that the release started.
    ///         output.clone().index(0, 2 * phase + index)?.write(&tile)
    ///     })
    /// })
    /// .unwrap();
    ///
    /// let input = Array::vector(vec![2i32, 3, 5, 7]).unwrap();
    /// assert_eq!(definition.interpret(vec![input.clone()], 1).unwrap(), vec![input]);
    /// ```
    ///
    /// # Errors
    ///
    /// Requires at least one phase and at most `maximum_tiles` steps in total. For each input, all phases must have the
    /// same tile type and use the same storage (scratch or array). Each step must wait for and release each input once.
    /// Manual releases cannot use [delays](TileStream::with_release_delay). Propagates errors from [group
    /// validation](Self::tile_pipeline_group) and the callback.
    fn tile_pipeline_phases<const N: usize>(
        &self,
        phases: &[[TileStream<'_, Self::Value>; N]],
        maximum_tiles: usize,
        stages: usize,
        consume: impl FnMut(usize, usize, &mut TileStep<'_, Self::Value>) -> Result<(), ProgramError>,
    ) -> Result<(), ProgramError>
    where
        Self: StagingContext,
        Self::Operation: From<ScratchOperation>
            + From<AsyncCopyOperation>
            + From<WaitOperation>
            + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
    {
        tile_pipeline_phases(self, phases, maximum_tiles, stages, consume)
    }

    /// Stages a bounded [`WhileOperation`] over fixed windows of tiles. The body is traced once for a full window and
    /// once more for a shorter final window if necessary. Only these traced tiles count against the unrolling budget.
    /// Each window drains its copies before the next begins. No copy token escapes.
    ///
    /// # Parameters
    ///
    ///   - `source`: A static read-only reference or view of shape `[count, ...]` with fully valid tiles.
    ///   - `maximum_tiles`: Upper bound on the entire leading extent, including the last window.
    ///   - `window`: Positive number of tiles per loop iteration.
    ///   - `stages`: Positive maximum number of scratch slots rotating within each window.
    ///   - `inputs`: Initial loop state. An empty source returns these values unchanged.
    ///   - `consume`: Receives the absolute scalar `I64` tile index, the loaded tile and the current state. Return the
    ///     next state with the same types and reference identities.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for a zero window or stage count, invalid source, exceeded bound or incompatible
    /// state. Propagates errors from staging the loop, copies, waits and consumer.
    #[inline]
    fn tile_pipeline_loop<F>(
        &self,
        source: &impl KernelReferenceTarget<Self::Value>,
        maximum_tiles: usize,
        window: usize,
        stages: usize,
        inputs: Vec<Self::Value>,
        mut consume: F,
    ) -> Result<Vec<Self::Value>, ProgramError>
    where
        Self: StagingContext<Constant = ArrayIrValue<Array>>,
        Self::Operation: From<ArrayIrOperation<Array>>
            + From<ScratchOperation>
            + From<AsyncCopyOperation>
            + From<WaitOperation>
            + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
        F: FnMut(
            Tracer<NestedTracingContext<Self>>,
            Tracer<NestedTracingContext<Self>>,
            Vec<Tracer<NestedTracingContext<Self>>>,
        ) -> Result<Vec<Tracer<NestedTracingContext<Self>>>, ProgramError>,
    {
        self.tile_pipeline_group_loop(
            [TileStream::rows(source)],
            maximum_tiles,
            window,
            stages,
            inputs,
            |i, [value], state| consume(i, value, state),
        )
    }

    /// Produces one immutable array per group of input tiles and consumes the results in order. Up to `results` arrays
    /// can be outstanding. Each input's [release delay](TileStream::with_release_delay) counts calls to `produce`,
    /// independently of the result's lifetime. For example, the next matrix product can start before the preceding
    /// product is added to a sum. A compiler may use the data dependency between producer and consumer to synchronize
    /// asynchronous work.
    ///
    /// # Errors
    ///
    /// Rejects zero result capacity and non-array products. Propagates errors from [`Self::tile_pipeline_group`],
    /// the producer and the consumer.
    #[inline]
    fn tile_pipeline_map<const N: usize>(
        &self,
        sources: [TileStream<'_, Self::Value>; N],
        maximum_tiles: usize,
        stages: usize,
        results: usize,
        produce: impl FnMut(usize, [Self::Value; N]) -> Result<Self::Value, ProgramError>,
        consume: impl FnMut(usize, Self::Value) -> Result<(), ProgramError>,
    ) -> Result<(), ProgramError>
    where
        Self: StagingContext,
        Self::Operation: From<ScratchOperation>
            + From<AsyncCopyOperation>
            + From<WaitOperation>
            + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
    {
        tile_pipeline_map(self, sources, maximum_tiles, stages, results, produce, consume)
    }

    /// Combines [`Self::tile_pipeline_group`] with the bounded windows of [`Self::tile_pipeline_loop`]. Every
    /// stream selects tiles along its leading axis. The last window may contain fewer than `window` steps.
    ///
    /// # Errors
    ///
    /// Rejects any selection other than [`TileStream::rows`]. Propagates group validation, window and loop state
    /// errors.
    #[inline]
    fn tile_pipeline_group_loop<F, const N: usize>(
        &self,
        sources: [TileStream<'_, Self::Value>; N],
        maximum_tiles: usize,
        window: usize,
        stages: usize,
        inputs: Vec<Self::Value>,
        consume: F,
    ) -> Result<Vec<Self::Value>, ProgramError>
    where
        Self: StagingContext<Constant = ArrayIrValue<Array>>,
        Self::Operation: From<ArrayIrOperation<Array>>
            + From<ScratchOperation>
            + From<AsyncCopyOperation>
            + From<WaitOperation>
            + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
        F: FnMut(
            Tracer<NestedTracingContext<Self>>,
            [Tracer<NestedTracingContext<Self>>; N],
            Vec<Tracer<NestedTracingContext<Self>>>,
        ) -> Result<Vec<Tracer<NestedTracingContext<Self>>>, ProgramError>,
    {
        tile_pipeline_loop(self, sources, maximum_tiles, window, stages, inputs, consume)
    }

    /// Stages a [`TileLoadOperation`] that loads one tile of the reference `source`, translating tile indices into
    /// checked element starts with [`DimensionMulOperation`]s. Each index is a non-negative dimension (e.g., a grid
    /// coordinate) or integer scalar array (e.g., a loop index). With a fill value `other`, the load is masked and the
    /// elements outside `source` take that value. Without one, every index must select a complete tile.
    ///
    /// # Loads With Padding
    ///
    /// A tile entirely beyond `source` contains only `other`. Clamping each index to the number of tiles that cover its
    /// axis therefore preserves all visible elements. If either the tile or the source is empty, every index is clamped
    /// to zero. The padding value `other` takes the element type, memory placement, and rank-0 sharding of `source`.
    ///
    /// Dimensions and unsigned scalars whose full range fits a dimension are clamped with [`DimensionMinOperation`].
    /// Other scalars are clamped with [`CompareOperation`] and [`SelectOperation`] before conversion when their range
    /// exceeds the limit. [`DimensionFromScalarOperation::with_input_types`] preserves the check for negative indices.
    /// The conversion's upper bound accounts for the largest value representable by the scalar type.
    ///
    /// [`TileLoadOperation::with_input_types`] omits the ordered window check when the bounded starts prove that every
    /// window limit (i.e., its start plus the tile extent) fits the canonical dimension width. For very large extents,
    /// even the first fully masked tile can exceed that width. The multiplication or the load then retains a runtime
    /// check and reports overflow at execution.
    ///
    /// # Loads Without Padding
    ///
    /// An index is valid if it is smaller than the number of complete tiles along its axis. For example, an axis of 5
    /// elements has 2 complete tiles of 2 elements, so its valid indices are 0 and 1. If a dimension's bounds prove
    /// that its index is valid, the load uses it directly. Otherwise, a [`DimensionFromScalarOperation`] checks the
    /// index against the number of complete tiles. An invalid index fails the conversion at execution. The conversion
    /// needs no check when every value of the scalar type is valid (e.g., a `U8` index into 256 tiles).
    ///
    /// # Parameters
    ///
    ///   - `source`: Source reference or [`ReferenceView`] with a static referent shape.
    ///   - `block_shape`: Static extents of the loaded tile.
    ///   - `indices`: One non-negative dimension or integer scalar tile index per referent axis. Scalar indices must
    ///     have no manual variation or unreduced axes.
    ///   - `other`: Optional padding [`KernelFill`] value converted to the referent element data type. With [`None`],
    ///     every index must select a complete tile.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when `source` is not a statically shaped reference or carries unreduced axes,
    /// when `block_shape` or `indices` does not match the referent rank or canonical dimension width, when an index is
    /// neither a dimension nor an integer scalar, or when `other` does not yield a scalar convertible to the referent
    /// element type. Without `other`, also returns [`ProgramError::Type`] when an axis has no complete tile or when the
    /// bounds of a dimension index exclude every complete tile. Propagates errors from binding the staged operations.
    fn tile_load<T: KernelFill>(
        &self,
        source: &impl KernelReferenceTarget<Self::Value>,
        block_shape: impl Into<Vec<usize>>,
        indices: &[Self::Value],
        other: Option<T>,
    ) -> Result<Self::Value, ProgramError>
    where
        Self: Context<Constant = ArrayIrValue<Array>>,
        Self::Operation: From<ArrayIrOperation<Array>> + From<TileLoadOperation>,
    {
        let block_shape = block_shape.into();
        let StaticReference { root, transforms, bindings, referent, dimensions } =
            StaticReference::new(source, ReferenceAccessMode::Read)?;

        if indices.len() != block_shape.len() || indices.len() != dimensions.len() {
            return Err(TypeError::invalid("kernel tile indices and block shape must match the source rank").into());
        }

        let (boundary, validated, other) = match other {
            Some(other) => (
                BoundaryPolicy::Masked,
                validate_tile_indices(&dimensions, &block_shape, indices)?,
                other.into_scalar(referent.data_type())?,
            ),
            // The operation always takes a padding value, but an in-bounds load never uses it.
            None => (
                BoundaryPolicy::InBounds,
                validate_complete_tile_indices(&dimensions, &block_shape, indices)?,
                Array::scalar(false)?,
            ),
        };

        let operation = TileLoadOperation::new(block_shape.clone(), boundary)?.with_transforms(transforms);
        let other = scalar_for_type(other, &referent)?;
        validate_tile_access(&operation, root, indices.len(), other.r#type().into_owned().into(), &bindings)?;

        let mut inputs = Vec::with_capacity(2 + indices.len() + bindings.len());
        inputs.push(root.clone());
        for ((index, &block), plan) in indices.iter().zip(&block_shape).zip(validated) {
            inputs.push(plan.stage_start(self, index, block)?);
        }
        inputs.push(self.lift(ArrayIrValue::Array(other))?);
        inputs.extend(bindings);

        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let operation = operation.with_input_types(&input_types)?;

        let mut outputs = self.bind(operation, vec![], &inputs)?;
        check_count!("output", outputs, 1, ProgramError);

        Ok(outputs.remove(0))
    }

    /// Stages a [`TileStoreOperation`] that writes `value` into one dynamically positioned masked tile of
    /// `destination`, translating tile indices into checked element starts with the same clamping and bounds refinement
    /// as [`Self::tile_load`] with padding. Under [`BoundaryPolicy::Masked`], elements of `value` beyond the edge of
    /// `destination` are clipped and leave storage untouched.
    ///
    /// # Parameters
    ///
    ///   - `destination`: Destination reference or [`ReferenceView`] with a static referent shape.
    ///   - `block_shape`: Static extents of the stored tile.
    ///   - `indices`: One non-negative dimension or integer scalar tile index per referent axis. Scalar indices must
    ///     have no manual variation or unreduced axes.
    ///   - `value`: Tile array whose static shape equals `block_shape`.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when `destination` is not a statically shaped reference, when `block_shape` or
    /// `indices` does not match the referent rank or canonical dimension width, when an index is neither a dimension
    /// nor an integer scalar, or when [`TileStoreOperation::with_input_types`] or binding rejects the store.
    fn tile_store(
        &self,
        destination: &impl KernelReferenceTarget<Self::Value>,
        block_shape: impl Into<Vec<usize>>,
        indices: &[Self::Value],
        value: &Self::Value,
    ) -> Result<(), ProgramError>
    where
        Self: Context<Constant = ArrayIrValue<Array>>,
        Self::Operation: From<ArrayIrOperation<Array>> + From<TileStoreOperation>,
    {
        let operation = TileStoreOperation::new(block_shape.into(), BoundaryPolicy::Masked)?;
        bind_tile_store(self, destination, operation, indices, value)
    }

    /// Atomically adds each valid element of `value` to one initialized tile of `destination`. The shape, indices and
    /// clipping follow [`Self::tile_store`]. Parallel grid points may update overlapping tiles if all accesses to the
    /// parameter are atomic additions.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::tile_store`] and, additionally, rejects non-numeric elements and pending
    /// reductions other than sums.
    fn tile_atomic_accumulate(
        &self,
        destination: &impl KernelReferenceTarget<Self::Value>,
        block_shape: impl Into<Vec<usize>>,
        indices: &[Self::Value],
        value: &Self::Value,
    ) -> Result<(), ProgramError>
    where
        Self: Context<Constant = ArrayIrValue<Array>>,
        Self::Operation: From<ArrayIrOperation<Array>> + From<TileStoreOperation>,
    {
        let operation = TileStoreOperation::new(block_shape.into(), BoundaryPolicy::Masked)?.with_atomic_add();
        bind_tile_store(self, destination, operation, indices, value)
    }

    /// Adds the valid elements of `value` to a tile of an initialized `F32` parameter. The shape, indices and clipping
    /// follow [`Self::tile_store`]. Only reductions may access this parameter during the kernel. See
    /// [`TileStoreOperation`] for the rounding and ordering guarantees.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::tile_atomic_accumulate`] and, additionally, rejects non-`F32` destinations.
    fn tile_reduce_sum(
        &self,
        destination: &impl KernelReferenceTarget<Self::Value>,
        block_shape: impl Into<Vec<usize>>,
        indices: &[Self::Value],
        value: &Self::Value,
    ) -> Result<(), ProgramError>
    where
        Self: Context<Constant = ArrayIrValue<Array>>,
        Self::Operation: From<ArrayIrOperation<Array>> + From<TileStoreOperation>,
    {
        let operation = TileStoreOperation::new(block_shape.into(), BoundaryPolicy::Masked)?.with_reduce_sum();
        bind_tile_store(self, destination, operation, indices, value)
    }

    /// Stages an [`AsyncCopyOperation`] that starts copying `source` into `destination` and returns its completion
    /// token, which a [`Self::wait`] in the same region must consume. Until then, `source` may be read but not changed,
    /// and `destination` may not be accessed.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] produced when binding the [`AsyncCopyOperation`].
    fn async_copy(
        &self,
        source: &impl KernelReferenceTarget<Self::Value>,
        destination: &impl KernelReferenceTarget<Self::Value>,
    ) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<AsyncCopyOperation>,
    {
        let operation = AsyncCopyOperation::new()
            .with_source_transforms(source.transforms())
            .with_destination_transforms(destination.transforms());
        let mut inputs = vec![source.root().clone(), destination.root().clone()];
        inputs.extend(source.bindings());
        inputs.extend(destination.bindings());

        let mut outputs = self.bind(operation, vec![], &inputs)?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }

    /// Stages a [`WaitOperation`] that completes the [`Self::async_copy`] that returned `token`, after which its
    /// destination is initialized.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] produced when binding the [`WaitOperation`].
    fn wait(&self, token: &Self::Value) -> Result<(), ProgramError>
    where
        Self::Operation: From<WaitOperation>,
    {
        let outputs = self.bind(WaitOperation, vec![], std::slice::from_ref(token))?;
        check_count!("output", outputs, 0, ProgramError);
        Ok(())
    }

    /// Stages a [`MaskedLoadOperation`] that loads the elements of `reference` that `mask` selects and returns `other`
    /// for every other element. `mask` is a Boolean array with the shape of the referent, and `other` is converted to
    /// the referent element type and staged as a rank-0 constant that a [`BroadcastOperation`] expands to the referent
    /// type, so no host tile is allocated while tracing. Inside a kernel call, the interpreter intersects the mask with
    /// the window validity, so padding elements of a masked window take the value `other` as well.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Source reference or [`ReferenceView`] with a static referent shape.
    ///   - `mask`: Boolean array with the shape of the selected referent.
    ///   - `other`: Fill [`KernelFill`] value converted to the referent element data type for inactive elements.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when `reference` is not a statically shaped reference or carries unreduced axes,
    /// when `other` does not yield a scalar convertible to the referent element type, or when the operation rejects its
    /// input types. Propagates errors from binding the staged operations.
    fn masked_load<T: KernelFill>(
        &self,
        reference: &impl KernelReferenceTarget<Self::Value>,
        mask: &Self::Value,
        other: T,
    ) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<ArrayIrOperation<Array>> + From<MaskedLoadOperation>,
    {
        let reference = StaticReference::new(reference, ReferenceAccessMode::Read)?;
        let other = other.into_scalar(reference.referent.data_type())?;
        validate_tile_shape(&reference.referent)?;
        let other = scalar_for_type(other, &reference.referent)?;
        reference.bind_masked_load(self, mask.clone(), other)
    }

    /// Stages a [`MaskedLoadOperation`] that loads the whole `reference` under a broadcast constant mask that selects
    /// every element, which is the load of a window whose padding elements take the value `other` converted to the
    /// referent element type. Inside a kernel call, the interpreter intersects the mask with the window validity, so it
    /// reads exactly the valid elements.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Source reference or [`ReferenceView`] with a static referent shape.
    ///   - `other`: Fill [`KernelFill`] value converted to the referent element data type for padding elements.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when `reference` is not a statically shaped reference or carries unreduced axes,
    /// when `other` does not yield a scalar convertible to the referent element type, or when the operation rejects its
    /// input types. Propagates errors from binding the staged operations.
    fn masked_load_or<T: KernelFill>(
        &self,
        reference: &impl KernelReferenceTarget<Self::Value>,
        other: T,
    ) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<ArrayIrOperation<Array>> + From<MaskedLoadOperation>,
    {
        let reference = StaticReference::new(reference, ReferenceAccessMode::Read)?;
        validate_tile_shape(&reference.referent)?;
        let other = scalar_for_type(other.into_scalar(reference.referent.data_type())?, &reference.referent)?;
        let mask = full_mask(self, &reference.referent)?;
        reference.bind_masked_load(self, mask, other)
    }

    /// Stages a [`MaskedStoreOperation`] that writes the elements of `value` that `mask` selects into `reference` and
    /// preserves every other element. `value` has the exact referent type, and `mask` is a Boolean array with the
    /// referent shape. A store under the [`Self::window_mask`] of the same reference initializes a masked write-only
    /// window completely.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Destination reference or [`ReferenceView`].
    ///   - `value`: Replacement array matching the exact referent type.
    ///   - `mask`: Boolean array with the shape of the selected referent.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] produced when binding the [`MaskedStoreOperation`].
    fn masked_store(
        &self,
        reference: &impl KernelReferenceTarget<Self::Value>,
        value: &Self::Value,
        mask: &Self::Value,
    ) -> Result<(), ProgramError>
    where
        Self::Operation: From<MaskedStoreOperation>,
    {
        let operation = MaskedStoreOperation::new().with_transforms(reference.transforms());
        let mut inputs = vec![reference.root().clone(), value.clone(), mask.clone()];
        inputs.extend(reference.bindings());

        let outputs = self.bind(operation, vec![], &inputs)?;
        check_count!("output", outputs, 0, ProgramError);
        Ok(())
    }

    /// Stages a [`MaskedSwapOperation`] that replaces the elements of `reference` that `mask` selects with the
    /// corresponding elements of `value` and returns their previous values, with `other` converted to the referent
    /// element type for every other element. `value` has the exact referent type, `mask` is a Boolean array with the
    /// referent shape, and `other` is staged as a rank-0 constant that a [`BroadcastOperation`] expands to the referent
    /// type.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Target reference or [`ReferenceView`] with a static referent shape.
    ///   - `value`: Replacement array matching the exact referent type.
    ///   - `mask`: Boolean array with the shape of the selected referent.
    ///   - `other`: Fill [`KernelFill`] value converted to the referent element data type for inactive elements.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when `reference` is not a statically shaped reference or carries unreduced axes,
    /// when `other` does not yield a scalar convertible to the referent element type, or when the operation rejects its
    /// input types. Propagates errors from binding the staged operations.
    fn masked_swap<T: KernelFill>(
        &self,
        reference: &impl KernelReferenceTarget<Self::Value>,
        value: &Self::Value,
        mask: &Self::Value,
        other: T,
    ) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<ArrayIrOperation<Array>> + From<MaskedSwapOperation>,
    {
        let StaticReference { root, transforms, bindings, referent, .. } =
            StaticReference::new(reference, ReferenceAccessMode::ReadWrite)?;
        let other = other.into_scalar(referent.data_type())?;
        validate_tile_shape(&referent)?;
        let other = scalar_for_type(other, &referent)?;
        let other = broadcast_scalar(self, other, referent)?;

        let operation = MaskedSwapOperation::new().with_transforms(transforms);
        let mut inputs = vec![root.clone(), value.clone(), mask.clone(), other];
        inputs.extend(bindings);

        let mut outputs = self.bind(operation, vec![], &inputs)?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }

    /// Stages a [`MaskedAtomicAddUpdateOperation`] that atomically adds the elements of `value` that `mask` selects
    /// into `reference` and leaves every other element untouched. `value` has the exact numeric referent type, and
    /// `mask` is a Boolean array with the referent shape.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Target reference or [`ReferenceView`].
    ///   - `value`: Increment array matching the exact numeric referent type.
    ///   - `mask`: Boolean array with the shape of the selected referent.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] produced when binding the [`MaskedAtomicAddUpdateOperation`].
    fn masked_atomic_accumulate(
        &self,
        reference: &impl KernelReferenceTarget<Self::Value>,
        value: &Self::Value,
        mask: &Self::Value,
    ) -> Result<(), ProgramError>
    where
        Self::Operation: From<MaskedAtomicAddUpdateOperation>,
    {
        let operation = MaskedAtomicAddUpdateOperation::new().with_transforms(reference.transforms());
        let mut inputs = vec![reference.root().clone(), value.clone(), mask.clone()];
        inputs.extend(reference.bindings());

        let outputs = self.bind(operation, vec![], &inputs)?;
        check_count!("output", outputs, 0, ProgramError);
        Ok(())
    }

    /// Stages a [`WindowMaskOperation`] that returns which elements of the window of `reference` are valid for the
    /// current grid point, as a Boolean array with the referent shape. Every element of an in-bounds window is valid.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] produced when binding the [`WindowMaskOperation`].
    fn window_mask(&self, reference: &impl KernelReferenceTarget<Self::Value>) -> Result<Self::Value, ProgramError>
    where
        Self::Operation: From<WindowMaskOperation>,
    {
        let operation = WindowMaskOperation::new().with_transforms(reference.transforms());
        let mut inputs = vec![reference.root().clone()];
        inputs.extend(reference.bindings());
        let mut outputs = self.bind(operation, vec![], &inputs)?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }

    /// Adds `value` into the window of `reference` in program order. A window with [`BoundaryPolicy::InBounds`] uses a
    /// [`ReferenceAddUpdateOperation`]. A window with [`BoundaryPolicy::Masked`] may contain padding that an unmasked
    /// read rejects, so it is instead loaded through a [`MaskedLoadOperation`] whose padding elements are zero, added
    /// to `value`, and stored back through a [`MaskedStoreOperation`]. Both use one broadcast constant mask that
    /// selects every element. Inside a kernel call, the interpreter restricts that mask to the valid elements of the
    /// window.
    ///
    /// Under either policy, `value` broadcasts and promotes as in an [`AddOperation`] of the window and `value`, so a
    /// rank-0 value, a value with unit extents, or a value with a narrower element type is added to every element of
    /// the window. When the referent varies over manual mesh axes that `value` does not vary over and `value` carries
    /// no conflicting sharding, [`ParallelVaryOperation`]s first align `value` to those manual axes. The sum must have
    /// the exact referent type. A sum with any other type fails during staging with the type error of
    /// [`ReferenceAddUpdateOperation`] for an in-bounds window or [`MaskedStoreOperation`] for a masked window.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Target reference or [`ReferenceView`].
    ///   - `value`: Increment value added into `reference`.
    ///   - `boundary`: [`BoundaryPolicy`] of the target window.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when a masked `reference` is not a statically shaped reference or when the sum
    /// type does not match the referent type, and the errors of binding the staged operations otherwise.
    fn accumulate(
        &self,
        reference: &impl KernelReferenceTarget<Self::Value>,
        value: &Self::Value,
        boundary: BoundaryPolicy,
    ) -> Result<(), ProgramError>
    where
        Self::Operation: From<ArrayIrOperation<Array>> + From<MaskedLoadOperation> + From<MaskedStoreOperation>,
    {
        if boundary == BoundaryPolicy::InBounds {
            let transforms = reference.transforms();
            let bindings = reference.bindings();
            let value = if let ArrayIrType::Reference(root_reference) = reference.root().r#type().as_ref() {
                let binding_types = bindings.iter().map(Typed::r#type).collect::<Vec<_>>();
                let binding_type_refs = binding_types.iter().map(AsRef::as_ref).collect::<Vec<_>>();

                match infer_reference_view_type(
                    root_reference.referent(),
                    &transforms,
                    &binding_type_refs,
                    ReferenceAccessMode::Accumulate,
                ) {
                    Ok(referent) => align_accumulation_value(self, &referent, value)?,
                    Err(_) => value.clone(),
                }
            } else {
                value.clone()
            };

            let operation =
                ArrayIrOperation::ReferenceAddUpdate(ReferenceAddUpdateOperation::new().with_transforms(transforms));
            let mut inputs = Vec::with_capacity(2 + bindings.len());
            inputs.extend([reference.root().clone(), value]);
            inputs.extend(bindings);

            let outputs = self.bind(operation, vec![], &inputs)?;
            check_count!("output", outputs, 0, ProgramError);

            return Ok(());
        }

        let StaticReference { root, transforms, bindings, referent, .. } =
            StaticReference::new(reference, ReferenceAccessMode::ReadWrite)?;
        let mask = full_mask(self, &referent)?;
        let zero = ArrayIrOperation::<Array>::from(ZeroOperation::new(referent.clone()));
        let mut outputs = self.bind(zero, vec![], &[])?;
        check_count!("output", outputs, 1, ProgramError);
        let zero = outputs.remove(0);

        let load = MaskedLoadOperation::new().with_transforms(transforms.clone());
        let mut inputs = Vec::with_capacity(3 + bindings.len());
        inputs.extend([root.clone(), mask, zero]);
        inputs.extend(bindings);
        let mut outputs = self.bind(load, vec![], &inputs)?;
        check_count!("output", outputs, 1, ProgramError);
        let current = outputs.remove(0);

        let value = align_accumulation_value(self, &referent, value)?;
        let add = ArrayIrOperation::from(AddOperation::new());
        let mut outputs = self.bind(add, vec![], &[current, value])?;
        check_count!("output", outputs, 1, ProgramError);
        let sum = outputs.remove(0);

        // Reuse the resolved path and its bindings. The load takes `[root, mask, other, ...bindings]` and the store
        // takes `[root, value, mask, ...bindings]`.
        let store = MaskedStoreOperation::new().with_transforms(transforms);
        inputs.swap(1, 2);
        inputs[1] = sum;

        let outputs = self.bind(store, vec![], &inputs)?;
        check_count!("output", outputs, 0, ProgramError);

        Ok(())
    }
}

impl<C: Context<Type = ArrayIrType>> KernelContextExtension for C {}

/// The result of a Rust helper called as a statement in a [`kernel`](ryft_macros::kernel). A helper may return unit,
/// an array or a dimension independently of how it receives its inputs. A tuple requires an explicit destructuring
/// pattern.
#[doc(hidden)]
#[diagnostic::on_unimplemented(
    message = "kernel helpers can return only staged arrays and dimensions, or unit as a statement",
    note = "wrap the result in `Result` and destructure tuples explicitly, using `_` for discarded results"
)]
pub trait KernelStatementResult<C: StagingContext<Type = ArrayIrType>>: sealed::Sealed {
    /// Checks the discarded value just as a used result would be checked by [`kernel_output`].
    fn discard(self, context: &C) -> Result<(), ProgramError>;
}

impl<C: StagingContext<Type = ArrayIrType>> KernelStatementResult<C> for () {
    #[inline]
    fn discard(self, _context: &C) -> Result<(), ProgramError> {
        Ok(())
    }
}

impl<C: StagingContext<Type = ArrayIrType>> KernelStatementResult<C> for ProjectedValue<ArrayType, Tracer<C>> {
    #[inline]
    fn discard(self, context: &C) -> Result<(), ProgramError> {
        kernel_output(context, self).map(|_| ())
    }
}

impl<C: StagingContext<Type = ArrayIrType>> KernelStatementResult<C> for ProjectedValue<DimensionType, Tracer<C>> {
    #[inline]
    fn discard(self, context: &C) -> Result<(), ProgramError> {
        kernel_output(context, self).map(|_| ())
    }
}

/// Only unit, projected arrays and projected dimensions have checked discard semantics in generated kernel bodies.
mod sealed {
    /// Prevents helpers from bypassing the validation of results by providing their own conversion.
    pub trait Sealed {}
}

impl sealed::Sealed for () {}

impl<C: StagingContext<Type = ArrayIrType>> sealed::Sealed for ProjectedValue<ArrayType, Tracer<C>> {}

impl<C: StagingContext<Type = ArrayIrType>> sealed::Sealed for ProjectedValue<DimensionType, Tracer<C>> {}

/// The placed signature of a portable kernel specialization. The generated binder owns this metadata, so it can accept
/// new values after the caller has consumed the definition. Neither the binder nor a pending output checker keeps any
/// input alive.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct KernelSignature {
    /// Input and inout types in declaration order, followed by prefetch types.
    inputs: Arc<[ArrayIrType]>,

    /// Output types in declaration order, shared by all outstanding calls.
    outputs: Arc<[ArrayIrType]>,

    /// Call output and input positions for each read-write parameter.
    aliases: Vec<(usize, usize)>,
}

impl KernelSignature {
    /// Checks the input placements against the physical definition and derives the corresponding output placements.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KernelCallOperation::output_types_for`] for incompatible inputs.
    pub fn new(definition: &KernelDefinition, inputs: &[&ArrayType]) -> Result<Self, ProgramError> {
        let inputs = inputs.iter().map(|input| ArrayIrType::Array((*input).clone())).collect::<Arc<[_]>>();
        let outputs = definition.operation().output_types_for(&inputs)?.into();
        Ok(Self { inputs, outputs, aliases: definition.operation().aliases() })
    }

    /// Describes a versioned reference computation with this placed signature and its read-write parameters.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KernelContract::new`] or a type error for a non-array input or output.
    pub fn contract(
        &self,
        name: impl Into<String>,
        version: u64,
        environment: KernelEnvironment,
        numerics: KernelNumerics,
    ) -> Result<KernelContract, KernelContractError> {
        let arrays = |types: &[ArrayIrType]| {
            types
                .iter()
                .map(<&ArrayType>::try_from)
                .map(|r#type| r#type.cloned())
                .collect::<Result<Vec<_>, _>>()
        };
        KernelContract::new(
            name,
            version,
            environment,
            numerics,
            arrays(&self.inputs)?,
            arrays(&self.outputs)?,
            self.aliases.clone(),
        )
    }

    /// Validates the named inputs of one call and returns an independent function that checks and packs the outputs.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if an input or the output packer does not match the specialization. The returned
    /// function rejects a mismatched output type or count before packing any outputs.
    pub fn bind<V: KernelCall, const N: usize, Output>(
        &self,
        inputs: &[(&str, &V)],
        pack: fn([V; N]) -> Output,
    ) -> Result<impl FnOnce(Vec<V>) -> Result<Output, ProgramError> + use<V, N, Output>, ProgramError> {
        check_count!("input", inputs, self.inputs.len(), ProgramError);

        for ((name, input), expected) in inputs.iter().zip(self.inputs.iter()) {
            let actual = input.r#type();
            if actual.as_ref() != <&ArrayType>::try_from(expected)? {
                return Err(TypeError::invalid(format!(
                    "kernel input `{name}` has type `{actual}` but the specialization requires `{expected}`",
                ))
                .into());
            }
        }

        check_count!("output", self.outputs, N, ProgramError);

        let expected = self.outputs.clone();
        Ok(move |outputs: Vec<V>| {
            for (output, expected) in outputs.iter().zip(expected.iter()) {
                if output.r#type().as_ref() != <&ArrayType>::try_from(expected)? {
                    return Err(
                        TypeError::invalid("kernel callback output type does not match the kernel signature").into()
                    );
                }
            }

            let outputs = outputs
                .try_into()
                .map_err(|outputs: Vec<V>| ProgramError::InvalidOutputCount { expected: N, actual: outputs.len() })?;

            Ok(pack(outputs))
        })
    }
}

/// Projects a live array from the current trace for a Rust function called by a kernel body.
#[doc(hidden)]
pub fn kernel_input<C: StagingContext<Type = ArrayIrType>>(
    context: &C,
    value: Tracer<C>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError> {
    validate_kernel_tracer(context, &value)?;
    Ok(ValueProjection::<ArrayType>::into_projected(value)?)
}

/// Projects a live dimension from the current trace for a Rust function or a `let` binding annotated with `Dimension`.
#[doc(hidden)]
pub fn kernel_dimension_input<C: StagingContext<Type = ArrayIrType>>(
    context: &C,
    value: Tracer<C>,
) -> Result<ProjectedValue<DimensionType, Tracer<C>>, ProgramError> {
    validate_kernel_tracer(context, &value)?;
    Ok(ValueProjection::<DimensionType>::into_projected(value)?)
}

/// Checks an array or dimension returned by a function before the body can use or discard it. The sealed
/// [`KernelStatementResult`] bound excludes projections of references. A manually constructed projection can also
/// report a different type from the staged value that it wraps.
#[doc(hidden)]
pub fn kernel_output<T: Type, C: StagingContext<Type = ArrayIrType>>(
    context: &C,
    value: ProjectedValue<T, Tracer<C>>,
) -> Result<Tracer<C>, ProgramError>
where
    Tracer<C>: ValueProjection<T>,
    ProjectedValue<T, Tracer<C>>: KernelStatementResult<C>,
{
    let tracer = value.value();
    validate_kernel_tracer(context, tracer)?;

    if ValueProjection::<T>::projected(tracer)?.r#type() != value.r#type() {
        return Err(TypeError::invalid("kernel helper result type does not match its staged value").into());
    }

    Ok(value.into_value())
}

/// Checks a value whose kind the macro could not determine. Only arrays and dimensions can leave a specialized branch
/// or unrolled iteration. A reference could let a local allocation or copy token escape.
#[doc(hidden)]
pub fn kernel_static_output<C: StagingContext<Type = ArrayIrType>>(
    context: &C,
    value: Tracer<C>,
) -> Result<Tracer<C>, ProgramError> {
    validate_kernel_tracer(context, &value)?;
    match value.r#type().as_ref() {
        ArrayIrType::Array(_) | ArrayIrType::Dimension(_) => {}
        ArrayIrType::Reference(_) => {
            return Err(TypeError::invalid(
                "only staged arrays and dimensions can leave a specialized branch or unrolled iteration",
            )
            .into());
        }
    }

    Ok(value)
}

/// Limits the work of tracing explicit loop unrolling across the whole definition, including inline functions.
pub(crate) const MAXIMUM_UNROLLED_ITERATIONS: usize = 1024;

thread_local! {
    /// Tracing runs synchronously on the thread building the definition. Every nested region and inline function shares
    /// that definition's budget, even when called through an ordinary Rust function.
    static UNROLL_BUDGET: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Charges a single iteration of a loop marked with `#[unroll]`, before entering its body.
#[doc(hidden)]
pub fn kernel_unroll_iteration() -> Result<(), ProgramError> {
    charge_unrolled_iterations(1)
}

/// Reserves the traced steps of a grouped loop or tile pipeline, or one fully unrolled step before entering it.
fn charge_unrolled_iterations(count: usize) -> Result<(), ProgramError> {
    let remaining = UNROLL_BUDGET.get().ok_or_else(|| TypeError::invalid("unrolling requires a kernel definition"))?;
    let remaining = remaining.checked_sub(count).ok_or_else(|| {
        TypeError::invalid(format!(
            "kernel definition exceeds the limit of `{MAXIMUM_UNROLLED_ITERATIONS}` unrolled iterations",
        ))
    })?;
    UNROLL_BUDGET.set(Some(remaining));
    Ok(())
}

/// Runs one definition's tracing closure with a fresh unrolling budget. A nested definition has its own budget and
/// restores the enclosing definition's count on return, error or unwind.
pub(crate) fn with_kernel_unroll_budget<T>(function: impl FnOnce() -> T) -> T {
    /// Restores the enclosing definition even if a Rust helper panics.
    struct Restore(Option<usize>);

    impl Drop for Restore {
        fn drop(&mut self) {
            UNROLL_BUDGET.set(self.0);
        }
    }

    let _restore = Restore(UNROLL_BUDGET.replace(Some(MAXIMUM_UNROLLED_ITERATIONS)));

    function()
}

/// A reference and its statically shaped view. Keep the transforms and their bindings together so each operation uses
/// the same path for type inference and staging, even for a nested [`ReferenceView`].
struct StaticReference<'o, V> {
    /// Root reference passed to the operation.
    root: &'o V,

    /// Path from the root to the selected view.
    transforms: Vec<ArrayReferenceTransform>,

    /// Dynamic inputs of the transforms in path order.
    bindings: Vec<V>,

    /// Type of the selected view.
    referent: ArrayType,

    /// Static extents of the selected view.
    dimensions: Vec<usize>,
}

impl<'o, V: Value<Type = ArrayIrType>> StaticReference<'o, V> {
    /// Creates a new [`StaticReference`] by resolving the path and checks that it supports `mode` before staging any
    /// operations.
    fn new<R: KernelReferenceTarget<V> + ?Sized>(
        reference: &'o R,
        mode: ReferenceAccessMode,
    ) -> Result<Self, ProgramError> {
        let root = reference.root();
        let root_type = root.r#type();
        let ArrayIrType::Reference(root_reference) = root_type.as_ref() else {
            return Err(
                TypeError::invalid(format!("kernel memory access requires a reference but got `{root_type}`")).into()
            );
        };

        let transforms = reference.transforms();
        let bindings = reference.bindings();
        let binding_types = bindings.iter().map(Typed::r#type).collect::<Vec<_>>();
        let binding_type_refs = binding_types.iter().map(AsRef::as_ref).collect::<Vec<_>>();
        let referent = infer_reference_view_type(root_reference.referent(), &transforms, &binding_type_refs, mode)?;
        let dimensions = referent.static_dimensions().ok_or_else(|| {
            TypeError::invalid(format!("kernel memory access requires a static referent shape but got `{referent}`"))
        })?;

        Ok(Self { root, transforms, bindings, referent, dimensions })
    }

    /// Rebuilds a single view of the root, keeping dynamic bindings with their transforms. This stages no access.
    fn into_view(self) -> Result<ReferenceView<V, ArrayReferenceTransform, V>, ProgramError> {
        let mut view = ReferenceView::new(self.root.clone())?;
        let mut bindings = self.bindings.into_iter();

        for transform in self.transforms {
            let binding_count = transform.binding_count();
            let transform_bindings = bindings.by_ref().take(binding_count).collect::<Vec<_>>();
            if transform_bindings.len() != binding_count {
                return Err(
                    TypeError::invalid("reference target transform bindings do not match its transforms").into()
                );
            }
            view = view.with_bound_transform(transform, transform_bindings)?;
        }

        if bindings.next().is_some() {
            return Err(TypeError::invalid("reference target has trailing transform bindings").into());
        }

        Ok(view)
    }

    /// Broadcasts the converted scalar fill and binds a masked load through the resolved reference path.
    fn bind_masked_load<C: Context<Type = ArrayIrType, Value = V>>(
        self,
        context: &C,
        mask: V,
        other: Array,
    ) -> Result<V, ProgramError>
    where
        C::Operation: From<ArrayIrOperation<Array>> + From<MaskedLoadOperation>,
    {
        let other = broadcast_scalar(context, other, self.referent)?;
        let operation = MaskedLoadOperation::new().with_transforms(self.transforms);
        let mut inputs = vec![self.root.clone(), mask, other];
        inputs.extend(self.bindings);

        let mut outputs = context.bind(operation, vec![], &inputs)?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

/// Validated bounds and scalar conversion for one tile index.
struct TileIndex {
    /// Largest admitted index. A masked access admits the first tile entirely beyond the referent, or only zero when
    /// the tile or referent is empty. An in-bounds access admits the last complete tile.
    limit: usize,

    /// Checked conversion of an integer scalar, absent for a dimension that needs no check. An in-bounds access also
    /// uses it to check a dimension, which is first converted to a scalar.
    conversion: Option<DimensionFromScalarOperation>,

    /// Upper clamp in the scalar's own type when the conversion cannot accept its full positive range.
    scalar_limit: Option<Array>,
}

impl TileIndex {
    /// Converts this validated [`TileIndex`] to an element start. In a masked access, every index at or beyond the
    /// number of tiles selects an entirely masked window, so clamping preserves the visible elements. An in-bounds
    /// access never clamps, because its conversion already establishes the limit.
    fn stage_start<C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>>>(
        self,
        context: &C,
        index: &C::Value,
        block: usize,
    ) -> Result<C::Value, ProgramError>
    where
        C::Operation: From<ArrayIrOperation<Array>>,
    {
        let Self { limit, conversion, scalar_limit } = self;

        let mut dimension = index.clone();
        if let Some(value) = scalar_limit {
            let scalar = context.lift(ArrayIrValue::Array(value))?;
            let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
            let mut outputs =
                context.bind(ArrayIrOperation::from(compare), vec![], &[index.clone(), scalar.clone()])?;
            check_count!("output", outputs, 1, ProgramError);
            let below = outputs.remove(0);

            let select = ArrayIrOperation::from(ArrayOperation::Select(SelectOperation::new()));
            let mut outputs = context.bind(select, vec![], &[below, dimension, scalar])?;
            check_count!("output", outputs, 1, ProgramError);
            dimension = outputs.remove(0);
        }

        if let Some(conversion) = conversion {
            if matches!(dimension.r#type().as_ref(), ArrayIrType::Dimension(_)) {
                let operation = ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation);
                let mut outputs = context.bind(operation, vec![], &[dimension])?;
                check_count!("output", outputs, 1, ProgramError);
                dimension = outputs.remove(0);
            }

            let mut outputs = context.bind(ArrayIrOperation::DimensionFromScalar(conversion), vec![], &[dimension])?;
            check_count!("output", outputs, 1, ProgramError);
            dimension = outputs.remove(0);
        }

        let dimension_type = dimension.r#type();
        let dimension_type = dimension_type.as_dimension_type()?;
        let dimension = if dimension_type.maximum_extent().is_some_and(|maximum| maximum <= limit) {
            dimension
        } else {
            let limit = DimensionValue::constant(limit)?;
            let operation = DimensionMinOperation::new(dimension_type, limit.r#type().as_ref())?;
            let limit = context.lift(ArrayIrValue::Dimension(limit))?;
            let mut outputs = context.bind(ArrayIrOperation::from(operation), vec![], &[dimension, limit])?;
            check_count!("output", outputs, 1, ProgramError);
            outputs.remove(0)
        };

        let scale_value = DimensionValue::constant(block)?;
        let dimension_type = dimension.r#type();
        let dimension_type = dimension_type.as_dimension_type()?;
        let operation = DimensionMulOperation::new(dimension_type, scale_value.r#type().as_ref())?;
        let scale = context.lift(ArrayIrValue::Dimension(scale_value))?;

        let mut outputs = context.bind(ArrayIrOperation::from(operation), vec![], &[dimension, scale])?;
        check_count!("output", outputs, 1, ProgramError);

        Ok(outputs.remove(0))
    }
}

/// Reconstructs one logical grid index from the leading coordinate and the following mixed-radix digits.
fn axis_mapping(leading: usize, digits: impl IntoIterator<Item = (usize, usize)>) -> MappingExpression {
    let mut index = MappingExpression::GridCoordinate(leading);
    for (axis, radix) in digits {
        index = index * MappingExpression::Constant(radix) + MappingExpression::GridCoordinate(axis);
    }
    index
}

/// Stages the same dimension arithmetic as [`axis_mapping`] in the kernel body.
fn axis_coordinate<Extension: KernelExtension>(
    kind: &str,
    coordinates: &[KernelTracer<Extension>],
    leading: usize,
    digits: impl IntoIterator<Item = (usize, usize)>,
) -> Result<KernelTracer<Extension>, ProgramError> {
    let coordinate = |axis: usize| {
        coordinates.get(axis).ok_or_else(|| {
            TypeError::invalid(format!("{} grid axis {} is missing from {} coordinates", kind, axis, coordinates.len()))
        })
    };

    let mut index = coordinate(leading)?.clone();
    for (axis, radix) in digits {
        let factor = index.context().lift(ArrayIrValue::Dimension(DimensionValue::constant(radix)?))?;
        index = index.mul(&factor)?.add(coordinate(axis)?)?;
    }

    Ok(index)
}

/// Validates that no static axis extent of `r#type` exceeds [`MAX_DIMENSION_EXTENT`] before constructing a tile.
fn validate_tile_shape(r#type: &ArrayType) -> Result<(), ProgramError> {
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

/// Validates the index conversions for all axes before any of them can leave an ordered assertion in the trace.
fn validate_tile_indices<V: Typed<Type = ArrayIrType>>(
    referent: &[usize],
    block_shape: &[usize],
    indices: &[V],
) -> Result<Vec<TileIndex>, ProgramError> {
    // A tile with no elements or a physically empty referent needs no offset on any axis. Clamping every index to zero
    // avoids overflowing the start on an unrelated axis whose extent is near the dimension limit.
    let empty = referent.contains(&0) || block_shape.contains(&0);
    indices
        .iter()
        .enumerate()
        .map(|(axis, index)| {
            let limit = if empty { 0 } else { referent[axis].div_ceil(block_shape[axis]) };
            let index_type = index.r#type();
            match index_type.as_ref() {
                ArrayIrType::Dimension(_) => Ok(TileIndex { limit, conversion: None, scalar_limit: None }),
                ArrayIrType::Array(array) if array.rank() == 0 && array.data_type().is_integer() => {
                    // Convert narrow unsigned indices over their entire domain, then clamp the dimension. Wider
                    // integers must be clamped before conversion. Signed indices still need a check for negatives.
                    let data_type = array.data_type();
                    let magnitude_bits = data_type.bit_width() - usize::from(data_type.is_signed());
                    let maximum = (1u128 << magnitude_bits) - 1;
                    let bound = if data_type.is_unsigned() && maximum <= MAX_DIMENSION_EXTENT as u128 {
                        maximum as usize
                    } else {
                        maximum.min(limit as u128) as usize
                    };

                    let bounds = DimensionBounds::non_negative(bound.checked_add(1))?;
                    let dimension = DimensionType::new(format!("tile_index_{axis}"), bounds);
                    let conversion = DimensionFromScalarOperation::new(dimension)
                        .with_input_types(std::slice::from_ref(index_type.as_ref()))?;

                    let scalar_limit = if (bound as u128) < maximum {
                        let scalar = Array::scalar(bound as u64)?.converted_to(data_type)?;
                        Some(Array::from_logical_bytes(array.clone(), &scalar.logical_bytes())?)
                    } else {
                        None
                    };

                    Ok(TileIndex { limit, conversion: Some(conversion), scalar_limit })
                }
                _ => Err(TypeError::invalid("kernel tile index must be a dimension or integer scalar array").into()),
            }
        })
        .collect()
}

/// Validates the indices of an in-bounds access for all axes before any of them can leave an ordered assertion in the
/// trace. Indices whose types do not prove that they select a complete tile get a conversion with exactly that bound.
fn validate_complete_tile_indices<V: Typed<Type = ArrayIrType>>(
    referent: &[usize],
    block_shape: &[usize],
    indices: &[V],
) -> Result<Vec<TileIndex>, ProgramError> {
    indices
        .iter()
        .enumerate()
        .map(|(axis, index)| {
            let (extent, block) = (referent[axis], block_shape[axis]);
            let count = extent.checked_div(block).filter(|&count| count > 0).ok_or_else(|| {
                TypeError::invalid(format!(
                    "kernel tile load without padding requires a complete tile of extent {block} along axis {axis} of \
                     extent {extent}",
                ))
            })?;

            let limit = count - 1;
            let index_type = index.r#type();
            let scalar_type = match index_type.as_ref() {
                ArrayIrType::Array(array) if array.rank() == 0 && array.data_type().is_integer() => {
                    index_type.into_owned()
                }
                ArrayIrType::Dimension(dimension) => {
                    if dimension.maximum_extent().is_some_and(|maximum| maximum <= limit) {
                        return Ok(TileIndex { limit, conversion: None, scalar_limit: None });
                    }

                    if dimension.bounds().lower() > limit {
                        return Err(TypeError::invalid(format!(
                            "kernel tile index of type `{dimension}` cannot select one of the {count} complete tiles \
                             along axis {axis}",
                        ))
                        .into());
                    }

                    ArrayType::scalar(DIMENSION_DATA_TYPE).into()
                }
                ArrayIrType::Array(_) | ArrayIrType::Reference(_) => {
                    return Err(
                        TypeError::invalid("kernel tile index must be a dimension or integer scalar array").into()
                    );
                }
            };

            let bounds = DimensionBounds::non_negative(Some(count))?;
            let dimension = DimensionType::new(format!("tile_index_{axis}"), bounds);
            let conversion = DimensionFromScalarOperation::new(dimension).with_input_types(&[scalar_type])?;
            Ok(TileIndex { limit, conversion: Some(conversion), scalar_limit: None })
        })
        .collect()
}

/// Checks the reference, padding or stored value, and bindings before staging any ordered index checks. A new tile
/// operation retains its window check, so only the number of dimension starts matters for type inference. The caller
/// refines the window check with the actual start types after staging.
fn validate_tile_access<V: Typed<Type = ArrayIrType>>(
    operation: &impl Operation<Type = ArrayIrType>,
    root: &V,
    rank: usize,
    value: ArrayIrType,
    bindings: &[V],
) -> Result<(), TypeError> {
    let mut input_types = Vec::with_capacity(rank + 2 + bindings.len());
    input_types.push(root.r#type().into_owned());
    let start = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(0)));
    input_types.extend(std::iter::repeat_n(start, rank));
    input_types.push(value);
    input_types.extend(bindings.iter().map(|binding| binding.r#type().into_owned()));

    operation.infer_output_types(&input_types, &[])?;
    Ok(())
}

/// Stages the checked starts and destination bindings shared by replacement and atomic tile stores.
fn bind_tile_store<C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>>>(
    context: &C,
    destination: &impl KernelReferenceTarget<C::Value>,
    operation: TileStoreOperation,
    indices: &[C::Value],
    value: &C::Value,
) -> Result<(), ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>> + From<TileStoreOperation>,
{
    let StaticReference { root, transforms, bindings, dimensions, .. } =
        StaticReference::new(destination, operation.access_mode())?;

    if indices.len() != operation.block_shape().len() || indices.len() != dimensions.len() {
        return Err(TypeError::invalid("kernel tile indices and block shape must match the destination rank").into());
    }

    let operation = operation.with_transforms(transforms);
    let validated = validate_tile_indices(&dimensions, operation.block_shape(), indices)?;

    validate_tile_access(&operation, root, indices.len(), value.r#type().into_owned(), &bindings)?;

    let mut inputs = Vec::with_capacity(2 + indices.len() + bindings.len());
    inputs.push(root.clone());
    for ((index, &block), plan) in indices.iter().zip(operation.block_shape()).zip(validated) {
        inputs.push(plan.stage_start(context, index, block)?);
    }
    inputs.push(value.clone());
    inputs.extend(bindings);

    let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
    let operation = operation.with_input_types(&input_types)?;

    let outputs = context.bind(operation, vec![], &inputs)?;
    check_count!("output", outputs, 0, ProgramError);

    Ok(())
}

/// Allocates scratch with either an explicit element type or the element type inferred from a pipeline input.
fn bind_scratch<C: Context<Type = ArrayIrType>>(
    context: &C,
    referent: ArrayType,
    alignment: usize,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ScratchOperation>,
{
    validate_tile_shape(&referent)?;
    let operation = match ScratchOperation::new(referent, alignment) {
        Ok(operation) => operation,
        Err(KernelMemoryError::Program(error)) => return Err(error),
        Err(error) => return Err(ProgramError::custom(error)),
    };

    let mut outputs = context.bind(operation, vec![], &[])?;
    check_count!("output", outputs, 1, ProgramError);
    Ok(outputs.remove(0))
}

/// Converts the rank-0 scalar `value` to the element data type, memory placement, and rank-0 sharding metadata of
/// `r#type`, rejecting unreduced shardings because a constant scalar cannot represent an unreduced partial sum.
pub(crate) fn scalar_for_type(value: Array, r#type: &ArrayType) -> Result<Array, ProgramError> {
    // A custom `KernelFill` can return a one-element vector with the same byte length as a scalar.
    if value.r#type().rank() != 0 {
        return Err(TypeError::invalid("kernel fill must be a rank-0 array").into());
    }

    if r#type.sharding().is_some_and(|sharding| !sharding.unreduced_axes().is_empty()) {
        return Err(
            TypeError::invalid(format!("cannot stage a scalar constant for unreduced array type `{type}`")).into()
        );
    }

    let value = value.converted_to(r#type.data_type())?;
    Array::from_logical_bytes(r#type.scalar_like()?, &value.logical_bytes())
}

/// Stages the rank-0 `value` prepared by [`scalar_for_type`] as a [`ConstantOperation`] and expands it to the validated
/// tile type `r#type` with a [`BroadcastOperation`]. Broadcasting preserves the converted scalar's exact encoding and
/// the tile's shape, layout, and sharding without allocating a host tile while tracing.
fn broadcast_scalar<C: Context<Type = ArrayIrType>>(
    context: &C,
    value: Array,
    r#type: ArrayType,
) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let constant = ArrayIrOperation::<Array>::from(ArrayOperation::Constant(ConstantOperation::new(value)));
    let inputs = context.bind(constant, vec![], &[])?;
    check_count!("output", inputs, 1, ProgramError);

    let operation = ArrayOperation::Broadcast(BroadcastOperation::new(r#type, Vec::new()));
    let operation = ArrayIrOperation::<Array>::from(operation);
    let mut outputs = context.bind(operation, vec![], &inputs)?;
    check_count!("output", outputs, 1, ProgramError);
    Ok(outputs.remove(0))
}

/// Returns the type of a Boolean mask compatible with `referent` for loads and accumulations on masked windows.
pub(crate) fn full_mask_type(referent: &ArrayType) -> Result<ArrayType, ProgramError> {
    let sharding = referent
        .sharding()
        .filter(|sharding| sharding.dimensions().iter().any(|dimension| *dimension != ShardingDimension::Replicated))
        .map(|sharding| Sharding::new(sharding.mesh().clone(), sharding.dimensions().to_vec()))
        .transpose()
        .map_err(TypeError::from)?;
    Ok(ArrayType::new(DataType::Boolean, referent.shape().clone())
        .with_memory(referent.memory())
        .with_sharding(sharding)
        .map_err(TypeError::from)?)
}

/// Stages an all-`true` Boolean mask of the type that [`full_mask_type`] returns for `referent`.
fn full_mask<C: Context<Type = ArrayIrType>>(context: &C, referent: &ArrayType) -> Result<C::Value, ProgramError>
where
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let mask_type = full_mask_type(referent)?;
    validate_tile_shape(&mask_type)?;
    let value = scalar_for_type(Array::scalar(true)?, &mask_type)?;
    broadcast_scalar(context, value, mask_type)
}

/// Weakens `value` with [`ParallelVaryOperation`]s to carry any manual mesh axes of `referent` over which `value` is
/// invariant, when `value` is an array whose varying manual axes are a strict subset of `referent`'s and whose sharding
/// is otherwise broadcast compatible with `referent`.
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
        let mut outputs = context.bind(operation, vec![], std::slice::from_ref(&aligned))?;
        check_count!("output", outputs, 1, ProgramError);
        aligned = outputs.remove(0);
    }

    for axis in referent_sharding.varying_manual_axes().difference(&value_varying) {
        let operation = ArrayIrOperation::<Array>::from(ParallelVaryOperation::new(axis.clone()));
        let mut outputs = context.bind(operation, vec![], std::slice::from_ref(&aligned))?;
        check_count!("output", outputs, 1, ProgramError);
        aligned = outputs.remove(0);
    }

    Ok(aligned)
}

/// Checks the active builder and its actual atom, including when a helper constructed a tracer manually.
fn validate_kernel_tracer<C: StagingContext<Type = ArrayIrType>>(
    context: &C,
    value: &Tracer<C>,
) -> Result<(), ProgramError> {
    check_builders!(context.builder(), value.builder())?;
    let id = value.atom_id()?;
    let builder = context.builder().borrow();
    let atom = builder.atoms().get(id.index()).ok_or(ProgramError::UnboundAtomId { id })?;
    if atom.r#type() != value.r#type() {
        return Err(TypeError::invalid("kernel helper tracer type does not match its staged atom").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayIrBatch, ArrayIrBatchingPolicy, ArrayReference, ArrayReferenceTransformIndex, AttachedRegions, BatchAxis,
        BatchingContext, BatchingTracer, COMPARE_OPERATION_NAME, Compare, Complex, Condition, ConvertElementType,
        DIMENSION_DIV_OPERATION_NAME, DIMENSION_FROM_SCALAR_OPERATION_NAME, DimensionVariable, Domain, Dot,
        DotDimensionNumbers, EagerContext, EffectClasses, Effects, FlatProgram, IOTA_OPERATION_NAME, InstructionId,
        Layout, LogicalMesh, Memory, MeshAxis, MeshAxisType, Provenance, ProvenanceScope,
        REFERENCE_ADD_UPDATE_OPERATION_NAME, ReferenceAtomicAddUpdate, ReferenceRead, ReferenceType, ReferenceWrite,
        Select, Shape, SubOperation, TiledLayout, TracerState, TracingContext, TypedProgram, WHILE_OPERATION_NAME,
        bf16, f16, i4, u4,
    };

    use crate::calls::KERNEL_CALL_OPERATION_NAME;
    use crate::grids::GridError;
    use crate::indexing::{TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME};
    use crate::memory::WAIT_OPERATION_NAME;
    use crate::operations::tests::TestExtension;

    use super::MappingExpression::{Constant, GridCoordinate, Prefetch};
    use super::*;

    /// The first window has over four billion elements. The second has more than `usize::MAX`. Both must trace without
    /// materializing the mask or the fill.
    const LARGE_WINDOW_SHAPES: [[usize; 2]; 2] = [[1 << 16; 2], [MAX_DIMENSION_EXTENT, 4]];

    /// Values carried by portable kernel calls and their bodies.
    type TestValue = ArrayIrValue<Array>;

    /// Context for tracing a portable kernel call or body.
    pub(super) type TestContext = TracingContext<TestValue, KernelOperation>;

    /// Context for interpreting kernel operations on host arrays.
    type TestEagerContext = EagerContext<TestValue, KernelOperation>;

    /// A traced kernel program with flat inputs and outputs.
    type TestProgram = FlatProgram<TestEagerContext>;

    /// Declares a single write-only `i32[2]` output on a rank-0 grid.
    fn vector_output_call() -> KernelCallOperation {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let output = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        KernelCallOperation::new(Grid::empty(), vec![output]).unwrap()
    }

    /// Fills every element of the call's single `i32` output window with one.
    fn filled_output_definition(call: KernelCallOperation) -> KernelDefinition {
        let shape = call.parameters()[0].mapping().block_shape().to_vec();
        KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].context().ones::<i32>(shape)?)
        })
        .unwrap()
    }

    /// Leaves the write-only output untouched so that qualification fails before the call can be staged.
    fn unwritten_output_definition() -> KernelDefinition {
        KernelDefinition::trace(vector_output_call(), |_| Ok(())).unwrap()
    }

    /// Advances a vector window by one block for each point on the single grid axis.
    pub(super) fn vector_window(block: usize, boundary: BoundaryPolicy) -> ParameterWindow {
        ParameterWindow::BlockIndices { block_shape: vec![block], boundary, indices: vec![GridCoordinate(0)] }
    }

    /// Maps a dynamic number of two-element tiles onto a four-element output.
    fn dynamic_output_call() -> KernelCallOperation {
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(8)).unwrap());
        KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(tiles)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [4]),
                KernelParameterAccess::WriteOnly,
                vector_window(2, BoundaryPolicy::InBounds),
            )],
            vec![],
        )
        .unwrap()
    }

    /// Reverses the window order so qualification must enumerate the grid. When `programs` exceeds the staging budget,
    /// the consumer must still check the missing write.
    fn reversed_output_definition(programs: usize) -> KernelDefinition {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [programs]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![Constant(programs - 1) - GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |_| Ok(())).unwrap()
    }

    /// Declares a read-only input and a write-only output of the same type on a rank-0 grid.
    pub(super) fn copy_call(r#type: ArrayType) -> KernelCallOperation {
        let input = KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap();
        KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap()
    }

    /// Copies a whole `i32[2]` input into a write-only output.
    fn copy_definition() -> KernelDefinition {
        let call = copy_call(ArrayType::new_static(DataType::I32, [2]));
        KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap()
    }

    /// Checks the complete staged copy and replays it on a concrete vector.
    fn assert_copy_program(program: &TestProgram) {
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

        let input = TestValue::Array(Array::vector(vec![4i32, 9]).unwrap());
        assert_eq!(program.interpret(vec![input.clone()]), Ok(vec![input]));
    }

    /// Builds a tiled matrix product with [`KernelCallOperation::from_windows`] over a grid `(i, j, k)` where only `k`
    /// is sequential. The body zeroes its write-only output tile at `k == 0` and then accumulates one tile product into
    /// it at every `k`. Masked tiles are loaded with a zero fill and accumulated through masked accesses.
    fn carried_matmul_definition(shape: [usize; 3], block: usize, boundary: BoundaryPolicy) -> KernelDefinition {
        let [rows, depth, columns] = shape;
        let window = |axes: [usize; 2]| ParameterWindow::BlockIndices {
            block_shape: vec![block, block],
            boundary,
            indices: axes.map(GridCoordinate).to_vec(),
        };

        let grid = Grid::new(vec![
            GridAxis::parallel(rows.div_ceil(block)).with_name("i").unwrap(),
            GridAxis::parallel(columns.div_ceil(block)).with_name("j").unwrap(),
            GridAxis::sequential(depth.div_ceil(block)).with_name("k").unwrap(),
        ])
        .unwrap();

        let operation = KernelCallOperation::from_windows(
            grid,
            vec![
                (ArrayType::new_static(DataType::F32, [rows, depth]), KernelParameterAccess::ReadOnly, window([0, 2])),
                (
                    ArrayType::new_static(DataType::F32, [depth, columns]),
                    KernelParameterAccess::ReadOnly,
                    window([2, 1]),
                ),
                (
                    ArrayType::new_static(DataType::F32, [rows, columns]),
                    KernelParameterAccess::WriteOnly,
                    window([0, 1]),
                ),
            ],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();

            let first = context.compare_dimension(&coordinates[2], ComparisonDirection::Equal, 0)?;
            first.condition(
                |values: Vec<Tracer<NestedTracingContext<TestContext>>>| {
                    values[0].write(&values[0].context().zeros::<f32>([block, block])?)?;
                    Ok(Vec::<Tracer<_>>::new())
                },
                |_| Ok(Vec::new()),
                vec![references[2].clone()],
            )?;

            let tiles = references[..2]
                .iter()
                .map(|reference| match boundary {
                    BoundaryPolicy::InBounds => reference.read(),
                    BoundaryPolicy::Masked => context.masked_load_or(reference, 0f32),
                })
                .collect::<Result<Vec<_>, ProgramError>>()?;
            let product = tiles[0].dot(&tiles[1], &DotDimensionNumbers::matmul())?;
            context.accumulate(&references[2], &product, boundary)
        })
        .unwrap()
    }

    /// Applies one window to a four-element input on a two-point grid. This isolates window validation from output
    /// initialization and scalar prefetch handling.
    fn vector_input_call(window: ParameterWindow) -> Result<KernelCallOperation, KernelError> {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let input = ArrayType::new_static(DataType::I32, [4]);
        KernelCallOperation::from_windows(grid, vec![(input, KernelParameterAccess::ReadOnly, window)], vec![])
    }

    /// Selects a row and column through distinct dynamic bindings, followed by a static slice of the last axis.
    fn nested_reference() -> (
        TestValue,
        ReferenceView<ReferenceView<TestValue, ArrayReferenceTransform, TestValue>, ArrayReferenceTransform, TestValue>,
    ) {
        let r#type = ArrayType::new_static(DataType::I32, [3, 4, 5]);
        let root = TestValue::Reference(ArrayReference::new(
            Array::from_elements(r#type, &(0..60i32).collect::<Vec<_>>()).unwrap(),
        ));
        let row = TestValue::Array(Array::scalar(1i32).unwrap());
        let column = TestValue::Array(Array::scalar(2i32).unwrap());
        let outer = ReferenceView::new(root.clone()).unwrap().dynamic_index(0, &row).unwrap();
        let nested = ReferenceView::new(outer)
            .unwrap()
            .dynamic_index(0, &column)
            .unwrap()
            .slice(&[ArraySliceAxis::new(1, 3, 1)])
            .unwrap();
        (root, nested)
    }

    /// Checks the exact scalar type and representation of a converted literal. Array equality alone would treat
    /// positive and negative floating-point zero as equal.
    fn assert_scalar_literal<T: ArrayElement>(literal: ScalarLiteral<'_>, expected: T) {
        let data_type = T::data_type();
        let actual = literal.into_scalar(data_type).map(|array| (array.r#type().into_owned(), array.logical_bytes()));
        assert_eq!(
            actual,
            Ok((ArrayType::scalar(data_type), Array::scalar(expected).unwrap().logical_bytes())),
            "{literal:?} as {data_type}",
        );
    }

    /// Declares the single output of the constant tile tests.
    fn tile_output_call(data_type: DataType) -> KernelCallOperation {
        let tile = ArrayType::new_static(data_type, [2, 3]);
        let output = KernelParameter::whole_array(tile, KernelParameterAccess::WriteOnly).unwrap();
        KernelCallOperation::new(Grid::empty(), vec![output]).unwrap()
    }

    /// Checks that an oversized extent on an empty tile fails before staging any instructions.
    fn assert_rejects_oversized_extent(
        build: impl FnOnce(&TestContext, [usize; 2]) -> Result<Tracer<TestContext>, ProgramError>,
    ) {
        let Some(extent) = MAX_DIMENSION_EXTENT.checked_add(1) else { return };
        let context = TestContext::new();
        assert_eq!(
            build(&context, [0, extent]).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "array shape `[0, {extent}]` exceeds the canonical dimension width",
            )))),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    /// Loads the second two-element tile of a three-element `bf16` view so only the last element needs a fill.
    fn sliced_tile_load(fill: impl KernelFill) -> TestProgram {
        let source = ArrayType::new_static(DataType::BF16, [5]);
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let view = inputs[0].slice_ranges(&[Some(1..4)])?;
                let index = context.lift(TestValue::Dimension(DimensionValue::constant(1)?))?;
                Ok(vec![context.tile_load(&view, [2], &[index], Some(fill))?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(source))],
        )
        .unwrap();
        program
    }

    /// Stages a two-element tile load with a runtime index and optional padding.
    fn indexed_tile_load(extent: usize, index: impl Into<ArrayIrType>, padding: Option<i32>) -> TestProgram {
        let source = ArrayType::new_static(DataType::I32, [extent]);
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let indices = std::slice::from_ref(&inputs[1]);
                Ok(vec![inputs[0].context().tile_load(&inputs[0], [2], indices, padding)?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(source)), index.into()],
        )
        .unwrap();
        program
    }

    /// Runs an indexed tile load against a fresh reference so that each index exercises the same source.
    fn load_indexed_tile(
        program: &TestProgram,
        source: Vec<i32>,
        index: impl Into<TestValue>,
    ) -> Result<Vec<TestValue>, ProgramError> {
        let source = ArrayReference::new(Array::vector(source)?);
        program.interpret(vec![TestValue::Reference(source), index.into()])
    }

    /// Stages a load from the first column of a matrix whose row extent reaches the canonical dimension limit.
    fn widest_tile_load(columns: usize) -> TestProgram {
        let source = ArrayType::new_static(DataType::I32, [MAX_DIMENSION_EXTENT, columns]);
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let column = context.lift(TestValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![context.tile_load(&inputs[0], [2, 1], &[inputs[1].clone(), column], Some(-1i32))?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(source)), ArrayType::scalar(DataType::I64).into()],
        )
        .unwrap();
        program
    }

    /// Reads a partial window into a full output so that both inactive and padded elements expose `fill`.
    fn masked_load_definition(fill: impl KernelFill) -> Result<KernelDefinition, KernelError> {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(1)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::ReadOnly,
                    vector_window(4, BoundaryPolicy::Masked),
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
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(TestValue::Array(Array::vector(vec![true, false, true, true])?))?;
            references[1].write(&context.masked_load(&references[0], &mask, fill)?)
        })
    }

    /// Traces a load with an explicit mask and a scalar fill for the given shape.
    fn trace_masked_load(shape: [usize; 2]) -> TestProgram {
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| Ok(vec![inputs[0].context().masked_load(&inputs[0], &inputs[1], -2i32)?]),
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, shape))),
                ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, shape)),
            ],
        )
        .unwrap();
        program
    }

    /// Traces a load with a broadcast mask and fill for the given shape.
    fn trace_masked_load_or(shape: [usize; 2]) -> TestProgram {
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| Ok(vec![inputs[0].context().masked_load_or(&inputs[0], -1i32)?]),
            vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, shape)))],
        )
        .unwrap();
        program
    }

    /// Traces a swap with an explicit mask and fill for the given shape.
    fn trace_masked_swap(shape: [usize; 2]) -> TestProgram {
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| Ok(vec![inputs[0].context().masked_swap(&inputs[0], &inputs[1], &inputs[2], -3i32)?]),
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, shape))),
                ArrayIrType::Array(ArrayType::new_static(DataType::I32, shape)),
                ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, shape)),
            ],
        )
        .unwrap();
        program
    }

    /// Adds `value` to two consecutive windows. The masked case has only one valid element in the final window.
    fn accumulation_definition(boundary: BoundaryPolicy, value: Array) -> Result<KernelDefinition, KernelError> {
        let extent = if boundary == BoundaryPolicy::InBounds { 4 } else { 3 };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [extent]),
                KernelParameterAccess::ReadWrite,
                vector_window(2, boundary),
            )],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(TestValue::Array(value))?;
            context.accumulate(&references[0], &value, boundary)
        })
    }

    /// Traces a masked accumulation with an implicit mask and zero fill for the given shape.
    fn trace_masked_accumulation(shape: [usize; 2]) -> TestProgram {
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                inputs[0].context().accumulate(&inputs[0], &inputs[1], BoundaryPolicy::Masked)?;
                Ok(Vec::<Tracer<_>>::new())
            },
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, shape))),
                ArrayIrType::Array(ArrayType::new_static(DataType::I32, shape)),
            ],
        )
        .unwrap();
        program
    }

    #[test]
    fn test_kernel_call_operation_family_stage_kernel_call() {
        let definition = filled_output_definition(vector_output_call());
        let expected = indoc! {"
            lambda %0:ref<i32[2]> .
            let %1:i32[2] = one [type=i32[2]]
                () = reference_write %0 %1
            in ()"};
        let (operation, body) = KernelOperation::<NoKernelExtension>::stage_kernel_call(&definition).unwrap();

        assert_eq!(operation, KernelOperation::Call(definition.operation().clone()));
        assert_eq!(body.to_string(), expected);

        // Converting the portable body to another operation family preserves its full signature and writes.
        let (operation, body) = KernelOperation::<TestExtension>::stage_kernel_call(&definition).unwrap();
        assert_eq!(operation, KernelOperation::Call(definition.operation().clone()));
        assert_eq!(body.to_string(), expected);
    }

    #[test]
    fn test_kernel_call_operation_family_stage_kernel_call_rejects_incomplete_body() {
        // A call with no effects could be deleted if staging deferred this failure.
        let definition = unwritten_output_definition();
        assert_eq!(
            KernelOperation::<NoKernelExtension>::stage_kernel_call(&definition).unwrap_err(),
            ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_kernel_call_operation_family_stage_kernel_call_deferred_qualification() {
        // Dynamic grid extents and exhausted proof budgets both require an assertion on the staged call.
        let assertion = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion));
        let dynamic = filled_output_definition(dynamic_output_call());
        let (operation, body) = KernelOperation::<NoKernelExtension>::stage_kernel_call(&dynamic).unwrap();

        assert_eq!(operation, KernelOperation::Call(dynamic.operation().clone()));
        assert_eq!(operation.effects().as_ref(), &assertion);
        assert_eq!(
            body.to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:dimension<program_0 ∈ [0, 7)> .
                let %2:i32[2] = one [type=i32[2]]
                    () = reference_write %0 %2
                in ()"},
        );

        let programs = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS + 1;
        let enumerated = reversed_output_definition(programs);
        let (operation, body) = KernelOperation::<NoKernelExtension>::stage_kernel_call(&enumerated).unwrap();

        assert_eq!(operation, KernelOperation::Call(enumerated.operation().clone()));
        assert_eq!(operation.effects().as_ref(), &assertion);
        assert_eq!(
            body.to_string(),
            formatdoc! {"
                lambda %0:ref<i32[1]>, %1:dimension<program_0 ∈ [0, {programs})> .
                in ()"},
        );
    }

    #[test]
    fn test_kernel_definition_validate_for_staging() {
        let valid = filled_output_definition(vector_output_call());
        assert_eq!(valid.operation().effects().as_ref(), Effects::empty());
        assert_eq!(valid.validate_for_staging(), Ok(()));

        let unwritten = unwritten_output_definition();
        assert_eq!(unwritten.operation().effects().as_ref(), Effects::empty());
        assert_eq!(unwritten.validate_for_staging(), Err(KernelInitializationError::IncompleteBody { parameter: 0 }));
    }

    #[test]
    fn test_kernel_definition_validate_for_staging_dynamic_grid() {
        let dynamic = filled_output_definition(dynamic_output_call());
        assert_eq!(
            dynamic.verify().unwrap_err(),
            KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" },
        );
        assert_eq!(dynamic.validate_for_staging(), Ok(()));
    }

    #[test]
    fn test_kernel_definition_validate_for_staging_scalar_prefetch() {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(1)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [4]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![4],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![Prefetch(0)],
                },
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();

        let prefetched = filled_output_definition(call);
        assert_eq!(
            prefetched.operation().effects().as_ref(),
            &Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)),
        );
        assert_eq!(
            prefetched.verify().unwrap_err(),
            KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" },
        );
        assert_eq!(prefetched.validate_for_staging(), Ok(()));
    }

    #[test]
    fn test_kernel_definition_validate_for_staging_rejects_unbounded_loop_on_dynamic_grid() {
        // A dynamic launch can defer its grid checks, but the body must already have a bounded loop.
        let unbounded: KernelDefinition =
            KernelDefinition::trace(dynamic_output_call(), |(references, coordinates)| {
                let context = references[0].context();
                let initial = context.lift(TestValue::Array(Array::vector(vec![1i32, 1])?))?;
                let state_types = vec![coordinates[0].r#type().into_owned(), initial.r#type().into_owned()];
                let (_, condition) = NestedTracingContext::trace(
                    context.clone(),
                    |state: Vec<_>| {
                        Ok(vec![state[0].context().compare_dimension(&state[0], ComparisonDirection::LessThan, 1)?])
                    },
                    state_types.clone(),
                )?;
                let (_, body) = NestedTracingContext::trace(context.clone(), Ok, state_types)?;
                let outputs =
                    context.bind(WhileOperation::new(), vec![condition, body], &[coordinates[0].clone(), initial])?;
                references[0].write(&outputs[1])
            })
            .unwrap();

        assert_eq!(
            unbounded.operation().effects().as_ref(),
            &Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)),
        );
        assert_eq!(
            unbounded.validate_for_staging(),
            Err(KernelInitializationError::UnboundedLoop {
                instruction: InstructionId::new(unbounded.body().entry_region_ref().id(), 0),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_validate_for_staging_qualification_limit() {
        let programs = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS + 1;
        let enumerated = reversed_output_definition(programs);
        assert_eq!(
            enumerated.verify().unwrap_err(),
            KernelInitializationError::QualificationLimit {
                programs,
                maximum: DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
            },
        );
        assert_eq!(enumerated.validate_for_staging(), Ok(()));

        // Increasing the consumer's budget exposes the failure that the staged assertion protects.
        assert_eq!(
            enumerated.verify_with_limit(programs).unwrap_err(),
            KernelInitializationError::IncompleteBody { parameter: 0 },
        );
    }

    #[test]
    fn test_kernel_call_context_call_kernel() {
        let eager = TestEagerContext::new();
        let definition = copy_definition();
        let input = TestValue::Array(Array::vector(vec![3i32, 7]).unwrap());
        assert_eq!(eager.call_kernel(&definition, std::slice::from_ref(&input)), Ok(vec![input]));

        // Binding still validates the supplied array against the staged call's signature.
        let scalar = TestValue::Array(Array::scalar(3i32).unwrap());
        assert_eq!(
            eager.call_kernel(&definition, &[scalar]),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
            )))),
        );
    }

    #[test]
    fn test_kernel_call_context_call_kernel_staging() {
        let definition = copy_definition();
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| inputs[0].context().call_kernel(&definition, &inputs),
            definition.operation().input_types(),
        )
        .unwrap();
        assert_copy_program(&program);
    }

    #[test]
    fn test_kernel_call_context_call_kernel_qualification_errors() {
        let eager = TestEagerContext::new();
        assert_eq!(
            eager.call_kernel(&unwritten_output_definition(), &[]),
            Err(ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 })),
        );

        // Eager execution checks the qualification budget even when the call passed staging.
        let programs = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS + 1;
        let enumerated = reversed_output_definition(programs);
        assert_eq!(
            eager.call_kernel(&enumerated, &[]),
            Err(ProgramError::custom(KernelInitializationError::QualificationLimit {
                programs,
                maximum: DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
            })),
        );
    }

    #[test]
    fn test_kernel_call_context_call_projected_kernel() {
        let eager = TestEagerContext::new();
        let input = Array::vector(vec![3i32, 7]).unwrap();
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let projected = ProjectedValue::new(TestValue::Array(input), vector);

        assert_eq!(
            eager.call_projected_kernel(&copy_definition(), std::slice::from_ref(&projected)),
            Ok(vec![projected]),
        );
        assert_eq!(
            eager.call_projected_kernel(&unwritten_output_definition(), &[]),
            Err(ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 })),
        );
    }

    #[test]
    fn test_kernel_call_context_call_projected_kernel_multiple_outputs() {
        // The read-write input contributes an output before the scalar write-only output.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let scalar = ArrayType::scalar(DataType::F32);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let definition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[1].context().ones::<f32>([])?)
        })
        .unwrap();
        let input = ProjectedValue::new(TestValue::Array(Array::vector(vec![3i32, 7]).unwrap()), vector);
        let output = ProjectedValue::new(TestValue::Array(Array::scalar(1f32).unwrap()), scalar);

        assert_eq!(
            TestEagerContext::new().call_projected_kernel(&definition, std::slice::from_ref(&input)),
            Ok(vec![input, output]),
        );
    }

    #[test]
    fn test_kernel_call_context_call_projected_kernel_staging() {
        // The first call has no input tracer. Both calls attach their bodies to the supplied context.
        let fill = filled_output_definition(vector_output_call());
        let copy = copy_definition();
        let vector_type = ArrayType::new_static(DataType::I32, [2]);
        let input_type = ArrayIrType::Array(vector_type.clone());
        let (_, program) = TestContext::trace_with_context_and_named_axes(
            |context, input: Tracer<_>| {
                let first = context.call_projected_kernel(&fill, &[])?.remove(0);
                let input = ProjectedValue::new(input, vector_type);
                let copied = context.call_projected_kernel(&copy, &[input])?.remove(0);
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

        let input = TestValue::Array(Array::vector(vec![4i32, 9]).unwrap());
        let ones = TestValue::Array(Array::vector(vec![1i32, 1]).unwrap());
        assert_eq!(program.interpret(input.clone()), Ok(vec![ones, input]));
    }

    #[test]
    fn test_kernel_call_context_call_projected_kernel_rejects_invalid_outputs() {
        /// Returns the supplied outputs from each binding to exercise the checks before and during projection.
        #[derive(Clone)]
        struct OutputContext(Vec<TestValue>);

        impl Domain for OutputContext {
            type Type = ArrayIrType;
            type Value = TestValue;
            type Constant = TestValue;
            type Operation = KernelOperation;
        }

        impl Context for OutputContext {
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
                Ok(self.0.clone())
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

        let definition = filled_output_definition(vector_output_call());
        let dimension = TestValue::Dimension(DimensionValue::constant(0).unwrap());
        assert_eq!(
            OutputContext(vec![]).call_projected_kernel(&definition, &[]),
            Err(ProgramError::InvalidOutputCount { expected: 1, actual: 0 }),
        );

        // A count mismatch takes precedence even if projecting the first value would fail.
        let extra = OutputContext(vec![dimension.clone(), dimension.clone()]);
        assert_eq!(
            extra.call_projected_kernel(&definition, &[]),
            Err(ProgramError::InvalidOutputCount { expected: 1, actual: 2 }),
        );
        assert_eq!(
            OutputContext(vec![dimension]).call_projected_kernel(&definition, &[]),
            Err(ProgramError::Type(TypeError::invalid("kernel call returned a non-array output"))),
        );
    }

    #[test]
    fn test_kernel_call_call_kernel() {
        let input = Array::vector(vec![3i32, 7]).unwrap();
        assert_eq!(Array::call_kernel(&copy_definition(), std::slice::from_ref(&input)), Ok(vec![input]));

        // A host array call can execute without inputs. A symbolic call needs a value to recover its context.
        let fill = filled_output_definition(vector_output_call());
        assert_eq!(Array::call_kernel(&fill, &[]), Ok(vec![Array::vector(vec![1i32, 1]).unwrap()]));
        assert_eq!(
            ProjectedValue::<ArrayType, Tracer<TestContext>>::call_kernel(&fill, &[]),
            Err(ProgramError::Type(TypeError::invalid(
                "symbolic zero-input kernel calls require an explicit context and definition binding",
            ))),
        );
    }

    #[test]
    fn test_kernel_call_call_kernel_qualification_limit() {
        let programs = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS + 1;
        assert_eq!(
            Array::call_kernel(&reversed_output_definition(programs), &[]),
            Err(ProgramError::custom(KernelInitializationError::QualificationLimit {
                programs,
                maximum: DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
            })),
        );
    }

    #[test]
    fn test_kernel_call_call_kernel_staging() {
        let definition = copy_definition();
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let input = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
                let copied = ProjectedValue::call_kernel(&definition, &[input])?.remove(0);
                Ok(vec![copied.into_value()])
            },
            definition.operation().input_types(),
        )
        .unwrap();

        assert_copy_program(&program);
    }

    #[test]
    fn test_kernel_call_call_kernel_batching() {
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            TestEagerContext::new(),
            TestValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let array = Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap();
        let batch = ArrayIrBatch::new(TestValue::Array(array), BatchAxis::new(0)).unwrap();
        let tracer = BatchingTracer::new(context, batch.clone());
        let input = ValueProjection::<ArrayType>::into_projected(tracer).unwrap();
        let outputs = ProjectedValue::call_kernel(&copy_definition(), &[input]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].r#type().as_ref(), &ArrayType::new_static(DataType::I32, [2]));
        assert_eq!(outputs[0].value().batch(), &batch);
    }

    #[test]
    fn test_cyclic_axis_append() {
        let mut axes = vec![GridAxis::parallel(5)];
        CyclicAxis::append(&mut axes, "task", 3, 0, 1).unwrap();
        assert_eq!(
            axes,
            vec![
                GridAxis::parallel(5),
                GridAxis::parallel(3).with_name("task").unwrap(),
                GridAxis::sequential(0).with_name("task.round").unwrap(),
            ],
        );
    }

    #[test]
    fn test_cyclic_axis_append_invalid_extents() {
        let mut axes = vec![GridAxis::parallel(5)];
        for (workers, rounds, chunk) in [(0, 3, 1), (2, 1, 0)] {
            assert_eq!(
                CyclicAxis::append(&mut axes, "task", workers, rounds, chunk).err(),
                Some(KernelError::Type(TypeError::invalid(
                    "cyclic grids require positive worker counts and chunk sizes",
                ))),
            );
        }

        for (workers, rounds, chunk) in [(MAX_DIMENSION_EXTENT, 2, 1), (2, 0, MAX_DIMENSION_EXTENT), (usize::MAX, 1, 2)]
        {
            assert_eq!(
                CyclicAxis::append(&mut axes, "task", workers, rounds, chunk).err(),
                Some(KernelError::Type(TypeError::invalid(
                    "cyclic grid stride or task count exceeds the dimension range",
                ))),
            );
        }

        assert_eq!(axes, vec![GridAxis::parallel(5)]);
    }

    #[test]
    fn test_cyclic_axis_mapping() {
        let mut axes = vec![GridAxis::parallel(5)];
        let task = CyclicAxis::append(&mut axes, "task", 3, 4, 2).unwrap();
        assert_eq!(
            task.mapping(),
            (GridCoordinate(2) * Constant(3) + GridCoordinate(1)) * Constant(2) + GridCoordinate(3),
        );
    }

    #[test]
    fn test_cyclic_axis_coordinate() {
        let task = CyclicAxis::append(&mut Vec::new(), "task", 3, 4, 2).unwrap();
        let types = ["worker", "round", "offset"]
            .map(|name| ArrayIrType::Dimension(DimensionType::new(name, DimensionBounds::unbounded())));
        let (_, program) = TestContext::trace(|inputs: Vec<_>| task.coordinate(&inputs), types.to_vec()).unwrap();
        let inputs = [2, 1, 1].map(|extent| TestValue::Dimension(DimensionValue::constant(extent).unwrap()));

        assert_eq!(program.interpret(inputs.to_vec()), Ok(TestValue::Dimension(DimensionValue::constant(11).unwrap())));
        assert_eq!(
            task.coordinate::<NoKernelExtension>(&[]).err(),
            Some(ProgramError::Type(TypeError::invalid("cyclic grid axis 1 is missing from 0 coordinates"))),
        );
    }

    #[test]
    fn test_grouped_axis_split() {
        let mut axes = vec![GridAxis::parallel(6).with_name("row").unwrap(), GridAxis::parallel(4)];
        let original = axes.clone();
        GroupedAxis::split(&mut axes, 0, 1).unwrap();
        assert_eq!(axes, original);
        GroupedAxis::split(&mut axes, 0, 3).unwrap();
        assert_eq!(
            axes,
            vec![
                GridAxis::parallel(2).with_name("row").unwrap(),
                GridAxis::parallel(4),
                GridAxis::parallel(3).with_name("row.offset").unwrap(),
            ],
        );
    }

    #[test]
    fn test_grouped_axis_split_invalid() {
        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(6)).unwrap());
        for (axis, group, expected) in [
            (GridAxis::sequential(6), 3, "grouped grids require a parallel axis"),
            (GridAxis::parallel(rows), 3, "grouped grids require a static extent"),
            (GridAxis::parallel(0), 0, "grid group size 0 must be positive and evenly divide the axis extent 0"),
            (GridAxis::parallel(5), 2, "grid group size 2 must be positive and evenly divide the axis extent 5"),
            (
                GridAxis::parallel(MAX_DIMENSION_EXTENT + 1),
                2,
                "grouped grid extent or group size exceeds the dimension range",
            ),
            (
                GridAxis::parallel(0),
                MAX_DIMENSION_EXTENT + 1,
                "grouped grid extent or group size exceeds the dimension range",
            ),
        ] {
            let mut axes = vec![axis.clone()];
            assert_eq!(
                GroupedAxis::split(&mut axes, 0, group).err(),
                Some(KernelError::Type(TypeError::invalid(expected)))
            );
            assert_eq!(axes, [axis]);
        }
    }

    #[test]
    fn test_grouped_axis_mapping() {
        let mut axes = vec![GridAxis::parallel(4), GridAxis::parallel(6), GridAxis::parallel(2)];
        assert_eq!(GroupedAxis::split(&mut axes, 1, 1).unwrap().mapping(), GridCoordinate(1));
        assert_eq!(
            GroupedAxis::split(&mut axes, 1, 3).unwrap().mapping(),
            GridCoordinate(1) * Constant(3) + GridCoordinate(3),
        );
    }

    #[test]
    fn test_grouped_axis_coordinate() {
        let mut axes = vec![GridAxis::parallel(6), GridAxis::parallel(2)];
        let row = GroupedAxis::split(&mut axes, 0, 3).unwrap();
        let types = ["row", "column", "offset"]
            .map(|name| ArrayIrType::Dimension(DimensionType::new(name, DimensionBounds::unbounded())));
        let (_, program) = TestContext::trace(|inputs: Vec<_>| row.coordinate(&inputs), types.to_vec()).unwrap();
        let inputs = [1, 0, 2].map(|extent| TestValue::Dimension(DimensionValue::constant(extent).unwrap()));
        assert_eq!(program.interpret(inputs.to_vec()), Ok(TestValue::Dimension(DimensionValue::constant(5).unwrap())));
        assert_eq!(
            row.coordinate::<NoKernelExtension>(&[]).err(),
            Some(ProgramError::Type(TypeError::invalid("grouped grid axis 0 is missing from 0 coordinates"))),
        );
    }

    #[test]
    fn test_mapping_expression() {
        let expression = GridCoordinate(0) * Constant(2) + Prefetch(0);
        let other = GridCoordinate(1) * Constant(2) + Prefetch(0);
        assert_eq!(expression.clone(), expression);
        assert_ne!(expression, other);
        assert_eq!(format!("{:?}", Constant(2)), "Constant(2)");

        let map = HashMap::from([(expression.clone(), 42usize)]);
        assert_eq!(map.get(&expression), Some(&42));
        assert_eq!(map.get(&other), None);
    }

    #[test]
    fn test_mapping_expression_saturating_sub() {
        assert_eq!(
            GridCoordinate(0).saturating_sub(Prefetch(0)),
            MappingExpression::SaturatingSub(Box::new(GridCoordinate(0)), Box::new(Prefetch(0))),
        );
    }

    #[test]
    fn test_mapping_expression_min() {
        assert_eq!(
            GridCoordinate(0).min(Prefetch(0)),
            MappingExpression::Min(Box::new(GridCoordinate(0)), Box::new(Prefetch(0))),
        );
    }

    #[test]
    fn test_mapping_expression_max() {
        assert_eq!(
            GridCoordinate(0).max(Prefetch(0)),
            MappingExpression::Max(Box::new(GridCoordinate(0)), Box::new(Prefetch(0))),
        );
    }

    #[test]
    fn test_mapping_expression_add() {
        assert_eq!(
            GridCoordinate(0) + Prefetch(0),
            MappingExpression::Add(Box::new(GridCoordinate(0)), Box::new(Prefetch(0))),
        );
    }

    #[test]
    fn test_mapping_expression_sub() {
        assert_eq!(
            GridCoordinate(0) - Prefetch(0),
            MappingExpression::Sub(Box::new(GridCoordinate(0)), Box::new(Prefetch(0))),
        );
    }

    #[test]
    fn test_mapping_expression_mul() {
        assert_eq!(
            GridCoordinate(0) * Prefetch(0),
            MappingExpression::Mul(Box::new(GridCoordinate(0)), Box::new(Prefetch(0))),
        );
    }

    #[test]
    fn test_mapping_expression_div() {
        assert_eq!(
            GridCoordinate(0) / Prefetch(0),
            MappingExpression::Div(Box::new(GridCoordinate(0)), Box::new(Prefetch(0))),
        );
    }

    #[test]
    fn test_mapping_expression_rem() {
        assert_eq!(
            GridCoordinate(0) % Prefetch(0),
            MappingExpression::Rem(Box::new(GridCoordinate(0)), Box::new(Prefetch(0))),
        );
    }

    #[test]
    fn test_parameter_window() {
        let whole = ParameterWindow::WholeArray;
        let blocks = ParameterWindow::BlockIndices {
            block_shape: vec![2, 4],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![GridCoordinate(0), Constant(1)],
        };
        let starts = ParameterWindow::ElementStarts {
            block_shape: vec![2, 4],
            boundary: BoundaryPolicy::Masked,
            starts: vec![GridCoordinate(0), Prefetch(0)],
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
                indices: vec![GridCoordinate(0), Constant(1)],
            }),
            None,
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows() {
        // All three windows share the grid coordinates and scalar prefetch, even when only one uses the prefetch.
        let grid = Grid::new(vec![GridAxis::parallel(3).with_name("i").unwrap(), GridAxis::sequential(2)]).unwrap();
        let operation = KernelCallOperation::from_windows(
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
                        indices: vec![GridCoordinate(0), GridCoordinate(1)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [16]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::Masked,
                        starts: vec![GridCoordinate(0) + Prefetch(0)],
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
    }

    #[test]
    fn test_kernel_call_operation_from_windows_whole_array() {
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![
                (
                    ArrayType::new_static(DataType::F32, [2, 3]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::WholeArray,
                ),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();

        // All axes share one zero start. Scalars need no start at all.
        assert_eq!(
            call.parameters()[0].mapping().program().to_string(),
            indoc! {"
                lambda  .
                let %0:dimension<0> = const 0
                in (%0, %0)"},
        );
        assert_eq!(
            call.parameters()[1].mapping().program().to_string(),
            indoc! {"
                lambda  .
                in ()"},
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_dynamic_grid() {
        // Both upper bounds are exclusive. An extent below 7 admits at most 6 distinct coordinates.
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(7)).unwrap());
        let pairs = DimensionVariable::new("pairs", DimensionBounds::non_negative(Some(3)).unwrap());
        let dynamic_grid =
            Grid::new(vec![GridAxis::parallel(tiles).with_name("tiles").unwrap(), GridAxis::sequential(pairs)])
                .unwrap();
        let dynamic_operation = KernelCallOperation::from_windows(
            dynamic_grid,
            vec![
                (
                    ArrayType::new_static(DataType::F32, [12, 8]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2, 4],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![GridCoordinate(0), Constant(1)],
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

        // Even when the grid can only be empty, tracing needs a coordinate type. Its only possible value is zero.
        let empty = DimensionVariable::new("empty", DimensionBounds::non_negative(Some(1)).unwrap());
        let zero_grid = Grid::new(vec![GridAxis::parallel(empty)]).unwrap();
        let zero_operation = KernelCallOperation::from_windows(
            zero_grid,
            vec![(
                ArrayType::new_static(DataType::F32, [2]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();

        assert_eq!(
            zero_operation.parameters()[0].mapping().program().to_string(),
            indoc! {"
                lambda %0:dimension<0> .
                let %1:dimension<0> = const 0
                in (%1)"
            },
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_carried_matmul() {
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
    fn test_kernel_call_operation_from_windows_carried_matmul_masked_edges() {
        // Each step reads the previous partial sum only where the edge tile overlaps the output.
        let definition = carried_matmul_definition([3, 4, 3], 2, BoundaryPolicy::Masked);
        let left = Array::matrix(3, 4, (1..=12).map(|value| value as f32).collect()).unwrap();
        let right = Array::matrix(4, 3, (1..=12).map(|value| value as f32).collect()).unwrap();
        let expected = Array::matrix(3, 3, vec![70f32, 80., 90., 158., 184., 210., 246., 288., 330.]).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 8), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_call_operation_from_windows_element_starts() {
        // Reversing the input windows forces qualification to enumerate all three grid points.
        let grid = Grid::new(vec![GridAxis::parallel(3)]).unwrap();
        let reversed = Constant(4) - GridCoordinate(0) * Constant(2);
        let operation = KernelCallOperation::from_windows(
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
                    vector_window(2, BoundaryPolicy::InBounds),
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
            definition.interpret(vec![input], 2),
            Err(ProgramError::custom(KernelInitializationError::QualificationLimit { programs: 3, maximum: 2 })),
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_element_starts_arithmetic() {
        // Each axis exercises a different operation on the same grid coordinate and prefetched dimension.
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1; 8],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![
                GridCoordinate(0) + Prefetch(0),
                Constant(7) - GridCoordinate(0),
                GridCoordinate(0).saturating_sub(Prefetch(0)),
                GridCoordinate(0) * Prefetch(0),
                Constant(20) / (Prefetch(0) + Constant(1)),
                Constant(23) % (Prefetch(0) + Constant(1)),
                GridCoordinate(0).min(Prefetch(0)),
                GridCoordinate(0).max(Prefetch(0)),
            ],
        };

        let shape = [8; 8];
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(4)]).unwrap(),
            vec![(ArrayType::new_static(DataType::I32, shape), KernelParameterAccess::ReadOnly, window)],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let mapping = operation.parameters()[0].mapping();
        let inputs = [3, 2].map(|extent| DimensionValue::constant(extent).unwrap());

        assert_eq!(mapping.evaluate(&inputs, &shape).unwrap().starts(), &[5, 4, 1, 6, 6, 2, 2, 3]);

        // A smaller grid coordinate saturates subtraction and becomes the minimum.
        let inputs = [1, 2].map(|extent| DimensionValue::constant(extent).unwrap());
        assert_eq!(mapping.evaluate(&inputs, &shape).unwrap().starts(), &[3, 6, 0, 2, 6, 2, 1, 2]);
    }

    #[test]
    fn test_kernel_call_operation_from_windows_element_starts_checked_division() {
        // The divisor can be zero, so the mapping must retain the check until the grid coordinate is known.
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![Constant(4) / GridCoordinate(0)],
        };

        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(ArrayType::new_static(DataType::I32, [8]), KernelParameterAccess::ReadOnly, window)],
            vec![],
        )
        .unwrap();
        let mapping = operation.parameters()[0].mapping();

        assert_eq!(mapping.evaluate(&[DimensionValue::constant(1).unwrap()], &[8]).unwrap().starts(), &[4]);
        assert_eq!(
            mapping.evaluate(&[DimensionValue::constant(0).unwrap()], &[8]),
            Err(BlockMappingError::Program(ProgramError::custom(DimensionError::RequirementViolation {
                message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=4, right=0"),
            }))),
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_prefetch() {
        // The input window starts at the block whose index is the prefetched scalar.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(1)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [8]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![Prefetch(0)],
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
    fn test_kernel_call_operation_from_windows_two_outputs() {
        // One input tile produces an element type conversion and a thresholded copy in two outputs.
        let window = vector_window(2, BoundaryPolicy::InBounds);
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (ArrayType::new_static(DataType::F32, [4]), KernelParameterAccess::ReadOnly, window.clone()),
                (ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::WriteOnly, window.clone()),
                (ArrayType::new_static(DataType::F32, [4]), KernelParameterAccess::WriteOnly, window),
            ],
            vec![],
        )
        .unwrap();

        let definition = KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _)| {
            let context = references[0].context();
            let input = references[0].read()?;
            references[1].write(&input.convert_element_type(DataType::I32)?)?;
            let threshold = context.full::<f32>([2], 2.5f32)?;
            let zero = context.zeros::<f32>([2])?;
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
    fn test_kernel_call_operation_from_windows_read_write() {
        // Each grid point increments a distinct vector element. Updating the shared scalar requires an atomic add.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(3)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadWrite,
                    vector_window(1, BoundaryPolicy::InBounds),
                ),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();

        assert_eq!(operation.aliases(), vec![(0, 0), (1, 1)]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            context.accumulate(&references[0], &context.ones::<i32>([1])?, BoundaryPolicy::InBounds)?;
            references[1].atomic_add_update(&context.ones::<i32>([])?)
        })
        .unwrap();

        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap(), Array::scalar(10i32).unwrap()], 3),
            Ok(vec![Array::vector(vec![2i32, 3, 4]).unwrap(), Array::scalar(13i32).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_rejects_unknown_inputs() {
        assert_eq!(
            vector_input_call(ParameterWindow::BlockIndices {
                block_shape: vec![2],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![GridCoordinate(1)],
            }),
            Err(KernelError::Type(TypeError::invalid(
                "kernel mapping expression references grid axis 1, but the grid has rank 1",
            ))),
        );
        assert_eq!(
            vector_input_call(ParameterWindow::BlockIndices {
                block_shape: vec![2],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![Prefetch(0)],
            }),
            Err(KernelError::Type(TypeError::invalid(
                "kernel mapping expression references scalar prefetch 0, but the call has 0 scalar prefetch values",
            ))),
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_rejects_oversized_prefetch_index() {
        // The prefetch index is checked against the prefetch suffix, so it cannot overflow into the grid coordinates.
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![Prefetch(usize::MAX)],
        };

        assert_eq!(
            KernelCallOperation::from_windows(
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
    fn test_kernel_call_operation_from_windows_rejects_mismatched_block_rank() {
        // Both window forms check the block rank before counting the expressions.
        let mismatch = Err(KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 2, array_rank: 1 }));
        assert_eq!(
            vector_input_call(ParameterWindow::BlockIndices {
                block_shape: vec![2, 2],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![GridCoordinate(0)],
            }),
            mismatch,
        );
        assert_eq!(
            vector_input_call(ParameterWindow::ElementStarts {
                block_shape: vec![2, 2],
                boundary: BoundaryPolicy::InBounds,
                starts: vec![GridCoordinate(0)],
            }),
            mismatch,
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_rejects_wrong_expression_count() {
        // Reject extra indices and missing starts before lowering any expressions.
        assert_eq!(
            vector_input_call(ParameterWindow::BlockIndices {
                block_shape: vec![2],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![GridCoordinate(0), GridCoordinate(1)],
            }),
            Err(KernelError::Mapping(BlockMappingError::OutputCountMismatch { expected: 1, actual: 2 })),
        );
        assert_eq!(
            vector_input_call(ParameterWindow::ElementStarts {
                block_shape: vec![2],
                boundary: BoundaryPolicy::InBounds,
                starts: vec![],
            }),
            Err(KernelError::Mapping(BlockMappingError::OutputCountMismatch { expected: 1, actual: 0 })),
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_rejects_block_index_overflow() {
        // The scaled start must fit both the dimension domain and the host integer type.
        for index in [MAX_DIMENSION_EXTENT, usize::MAX] {
            assert_eq!(
                vector_input_call(ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![Constant(index)],
                }),
                Err(KernelError::Type(TypeError::invalid(format!(
                    "kernel parameter 0 block index {index} times block extent 2 overflows",
                )))),
            );
        }
    }

    #[test]
    fn test_kernel_call_operation_from_windows_rejects_dynamic_whole_array() {
        let dynamic = ArrayType::new(
            DataType::I32,
            Shape::new(vec![DimensionVariable::new("extent", DimensionBounds::non_negative(Some(4)).unwrap()).into()]),
        );

        assert_eq!(
            KernelCallOperation::from_windows(
                Grid::empty(),
                vec![(dynamic, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)],
                vec![],
            ),
            Err(KernelError::Type(TypeError::invalid(
                "kernel parameter 0 with a whole array window requires a static shape",
            ))),
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_rejects_oversized_index_with_empty_block() {
        // Scaling by zero would otherwise hide an unrepresentable index.
        let Some(index) = MAX_DIMENSION_EXTENT.checked_add(1) else { return };
        assert_eq!(
            vector_input_call(ParameterWindow::BlockIndices {
                block_shape: vec![0],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![Constant(index)],
            }),
            Err(KernelError::Program(ProgramError::custom(DimensionError::ExtentExceedsBackendWidth {
                value: index,
                maximum: MAX_DIMENSION_EXTENT,
            }))),
        );
    }

    #[test]
    fn test_kernel_call_operation_from_windows_rejects_oversized_block_extent() {
        let Some(extent) = MAX_DIMENSION_EXTENT.checked_add(1) else { return };

        // The declared extent must be diagnosed before it is used to scale the grid coordinate.
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1, extent],
            boundary: BoundaryPolicy::Masked,
            indices: vec![Constant(0), GridCoordinate(0)],
        };

        assert_eq!(
            KernelCallOperation::from_windows(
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

    #[test]
    fn test_kernel_call_operation_from_tiled_output() {
        let input = ArrayType::new_static(DataType::F32, [3, 5]);
        let output = ArrayType::new_static(DataType::F32, [3, 9]);
        let call =
            KernelCallOperation::from_tiled_output(&[input], output, 1, vec![2, 4], BoundaryPolicy::Masked).unwrap();
        assert_eq!(call.grid().axes(), &[GridAxis::parallel(2), GridAxis::parallel(3)]);
        assert_eq!(call.coordinate_types().len(), 2);

        let input = call.parameters()[0].mapping();
        let output = call.parameters()[1].mapping();
        assert_eq!(input.boundary_policy(), BoundaryPolicy::InBounds);
        assert_eq!(output.boundary_policy(), BoundaryPolicy::Masked);
        assert_eq!(input.program().input_types(), output.program().input_types());
        assert_eq!(
            output.program().to_string(),
            indoc! {"
                lambda %0:dimension<grid_axis_0 ∈ [0, 2)>, %1:dimension<grid_axis_1 ∈ [0, 3)> .
                let %2:dimension<2> = const 2
                    %3:dimension<grid_axis_0 * 2 ∈ [0, 3)> = dimension_mul %0 %2
                    %4:dimension<4> = const 4
                    %5:dimension<grid_axis_1 * 4 ∈ [0, 9)> = dimension_mul %1 %4
                in (%3, %5)"
            },
        );

        // The last program still sees the full input while its output window starts at the last partial tile.
        let coordinates = [1, 2].map(|extent| DimensionValue::constant(extent).unwrap());
        assert_eq!(input.evaluate(&coordinates, &[3, 5]).unwrap().starts(), &[0, 0]);
        assert_eq!(output.evaluate(&coordinates, &[3, 9]).unwrap().starts(), &[2, 8]);
    }

    #[test]
    fn test_kernel_call_operation_from_tiled_output_preserves_parameter_order() {
        let inputs = [ArrayType::new_static(DataType::F32, [3, 5]), ArrayType::new_static(DataType::F32, [4])];
        let output = ArrayType::new_static(DataType::F32, [3, 7]);
        let first = (KernelParameterAccess::ReadOnly, [3, 5].as_slice());
        let second = (KernelParameterAccess::ReadOnly, [4].as_slice());
        let tile = (KernelParameterAccess::WriteOnly, [2, 4].as_slice());

        for (index, expected) in [(0, [tile, first, second]), (1, [first, tile, second]), (2, [first, second, tile])] {
            let call = KernelCallOperation::from_tiled_output(
                &inputs,
                output.clone(),
                index,
                vec![2, 4],
                BoundaryPolicy::Masked,
            )
            .unwrap();

            assert_eq!(
                call.parameters()
                    .iter()
                    .map(|parameter| (parameter.access(), parameter.mapping().block_shape()))
                    .collect::<Vec<_>>(),
                expected,
            );
        }
    }

    #[test]
    fn test_kernel_call_operation_from_tiled_output_scalar_output() {
        // A rank-0 output has one tile at the empty coordinate tuple.
        let call = KernelCallOperation::from_tiled_output(
            &[],
            ArrayType::scalar(DataType::I32),
            0,
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        assert_eq!(call.grid(), &Grid::empty());
        assert!(call.coordinate_types().is_empty());
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(TestValue::Array(Array::scalar(7i32)?))?;
            references[0].write(&value)
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::scalar(7i32).unwrap()]));
    }

    #[test]
    fn test_kernel_call_operation_from_tiled_output_empty_output() {
        // A zero extent leaves no programs to run, even though the body sees a non-empty tile.
        let output = ArrayType::new_static(DataType::I32, [0, 5]);
        let call = KernelCallOperation::from_tiled_output(&[], output, 0, vec![2, 4], BoundaryPolicy::Masked).unwrap();
        assert_eq!(call.grid().axes(), &[GridAxis::parallel(0), GridAxis::parallel(2)]);

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().full::<i32>([2, 4], 7)?;
            references[0].write(&value)
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 0), Ok(vec![Array::matrix(0, 5, Vec::<i32>::new()).unwrap()]));
    }

    #[test]
    fn test_kernel_call_operation_from_tiled_output_clips_partial_output_tiles() {
        // The final tile adds ten to `[9, -1]`. Only the first element of `[19, 9]` belongs to the output.
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let call = KernelCallOperation::from_tiled_output(
            std::slice::from_ref(&vector),
            vector.clone(),
            1,
            vec![2],
            BoundaryPolicy::Masked,
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let tile = context.tile_load(&references[0], [2], &coordinates, Some(-1i32))?;
            let offset = context.full::<i32>([2], 10)?;
            let value = context.bind(AddOperation::new(), vec![], &[tile, offset])?.remove(0);
            references[1].write(&value)
        })
        .unwrap();

        assert_eq!(
            definition.interpret(vec![Array::vector(vec![7i32, 8, 9]).unwrap()], 2),
            Ok(vec![Array::vector(vec![17i32, 18, 19]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_call_operation_from_tiled_output_rejects_invalid_output_metadata() {
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionVariable::new("n", DimensionBounds::unbounded()).into()]),
        );

        assert_eq!(
            KernelCallOperation::from_tiled_output(&[], dynamic, 0, vec![2], BoundaryPolicy::Masked),
            Err(KernelError::Type(TypeError::invalid("kernel output tiling requires a static shape"))),
        );
        assert_eq!(
            KernelCallOperation::from_tiled_output(
                &[],
                ArrayType::scalar(DataType::F32),
                0,
                vec![2],
                BoundaryPolicy::Masked,
            ),
            Err(KernelError::Type(TypeError::invalid("kernel output tile rank must equal its array rank"))),
        );

        let output = ArrayType::new_static(DataType::F32, [3, 7]);
        assert_eq!(
            KernelCallOperation::from_tiled_output(&[], output.clone(), 0, vec![2, 0], BoundaryPolicy::Masked),
            Err(KernelError::Type(TypeError::invalid("kernel output tile extents must be positive"))),
        );
        assert_eq!(
            KernelCallOperation::from_tiled_output(&[], output, 1, vec![2, 4], BoundaryPolicy::Masked),
            Err(KernelError::Type(TypeError::invalid("kernel output index exceeds its parameter count"))),
        );
    }

    #[test]
    fn test_kernel_call_operation_from_tiled_output_rejects_grid_overflow() {
        let output = ArrayType::new_static(DataType::U8, [MAX_DIMENSION_EXTENT, 3]);
        assert_eq!(
            KernelCallOperation::from_tiled_output(&[], output, 0, vec![1, 1], BoundaryPolicy::InBounds),
            Err(KernelError::Grid(GridError::ProgramCountOverflow)),
        );
    }

    #[test]
    fn test_kernel_reference_target_root() {
        let (root, nested) = nested_reference();
        assert_eq!(root.root(), &root);
        assert_eq!(KernelReferenceTarget::root(nested.root()), &root);
        assert_eq!(KernelReferenceTarget::root(&nested), &root);
    }

    #[test]
    fn test_kernel_reference_target_transforms() {
        let (root, nested) = nested_reference();
        let index = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        let slice = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] };
        assert_eq!(root.transforms(), vec![]);
        assert_eq!(nested.root().transforms(), vec![index.clone()]);
        assert_eq!(nested.transforms(), vec![index.clone(), index, slice]);
    }

    #[test]
    fn test_kernel_reference_target_bindings() {
        let (root, nested) = nested_reference();
        let row = TestValue::Array(Array::scalar(1i32).unwrap());
        let column = TestValue::Array(Array::scalar(2i32).unwrap());

        assert_eq!(root.bindings(), vec![]);
        assert_eq!(nested.root().bindings(), vec![row.clone()]);
        assert_eq!(nested.bindings(), vec![row, column]);
        assert_eq!(
            TestEagerContext::new().masked_load_or(&nested, -1i32),
            Ok(TestValue::Array(Array::vector(vec![31i32, 32, 33]).unwrap())),
        );
    }

    #[test]
    fn test_kernel_reference_target_bindings_extended_family() {
        // Stage accesses through a nested view in a family that also admits extension operations.
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                let dynamic_row = ReferenceView::new(inputs[0].clone())?.dynamic_index(0, &inputs[1])?;
                let nested_row = ReferenceView::new(dynamic_row)?.slice(&[ArraySliceAxis::new(0, 2, 1)])?;
                let sliced = inputs[2].slice_ranges(&[Some(1..3)])?;
                let validity = context.window_mask(&nested_row)?;
                let loaded = context.masked_load_or(&nested_row, 0i32)?;
                let swapped = context.masked_swap(&sliced, &loaded, &validity, -1i32)?;
                context.accumulate(&sliced, &swapped, BoundaryPolicy::InBounds)?;
                let scratch_buffer = context.scratch::<i32>([2], 4)?;
                let token = context.async_copy(&sliced, &scratch_buffer)?;
                context.wait(&token)?;
                sliced.write(&loaded)?;
                context.for_loop(0..1, None, vec![loaded], |_, values| Ok(values))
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
                    %15:i64[] = while [iteration_bound=1] %14 [
                        condition={
                            lambda %0:i64[] .
                            let %1:i64[] = const 1
                                %2:bool[] = compare [direction=LessThan] %0 %1
                            in (%2)
                        },
                        body={
                            lambda %0:i64[] .
                            let %1:i64[] = const 1
                                %2:i64[] = add %0 %1
                            in (%2)
                        },
                    ]
                in (%8)"
            },
        );
    }

    #[test]
    fn test_kernel_reference_target_slice_ranges() {
        let operation = KernelCallOperation::from_windows(
            Grid::empty(),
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

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let view = references[0].slice_ranges(&[None, Some(1..3)])?;
            let value: Tracer<_> = view.read()?;
            references[1].write(&value)
        })
        .unwrap();

        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[2, 3]>, %1:ref<i32[2, 2]> .
                let %2:i32[2, 2] = reference_read [transforms=[slice(axes=[0:2, 1:3])]] %0
                    () = reference_write %1 %2
                in ()"},
        );
        assert_eq!(
            definition.interpret(vec![Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap()], 1),
            Ok(vec![Array::matrix(2, 2, vec![2i32, 3, 5, 6]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_reference_target_slice_ranges_composed() {
        // The new slice follows all existing transforms and keeps the dynamic row index bound to its transform.
        let (_, composed) = TestContext::trace(
            |inputs: Vec<_>| {
                let first = inputs[0].slice_ranges(&[None, Some(1..4)])?;
                let second = first.slice_ranges(&[Some(1..2), Some(0..2)])?;
                let dynamic_row = ReferenceView::new(inputs[0].clone())?.dynamic_index(0, &inputs[1])?;
                let row_slice = dynamic_row.slice_ranges(&[Some(1..3)])?;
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
            composed.interpret(vec![TestValue::Reference(matrix), TestValue::Array(Array::scalar(0i32).unwrap())]),
            Ok(vec![
                TestValue::Array(Array::matrix(1, 2, vec![6i32, 7]).unwrap()),
                TestValue::Array(Array::vector(vec![2i32, 3]).unwrap()),
            ]),
        );
    }

    #[test]
    fn test_kernel_reference_target_slice_ranges_nested_bindings() {
        // Rebuilding the view must consume the row and column bindings in order before applying the final slice.
        let (root, nested) = nested_reference();
        let view = nested.slice_ranges(&[Some(1..3)]).unwrap();
        assert_eq!(view.root(), &root);
        assert_eq!(view.bindings(), nested.bindings());
        assert_eq!(view.read(), Ok(TestValue::Array(Array::vector(vec![32i32, 33]).unwrap())));
    }

    #[test]
    fn test_kernel_reference_target_slice_ranges_empty_range() {
        let vector = TestValue::Reference(ArrayReference::new(Array::vector(vec![1i32, 2, 3]).unwrap()));
        let empty = vector.slice_ranges(&[Some(3..3)]).unwrap();
        assert_eq!(empty.read(), Ok(TestValue::Array(Array::vector(Vec::<i32>::new()).unwrap())));
    }

    #[test]
    fn test_kernel_reference_target_slice_ranges_rejects_invalid_ranges() {
        let matrix = TestValue::Reference(ArrayReference::new(Array::matrix(2, 3, vec![0i32; 6]).unwrap()));
        assert_eq!(
            matrix.slice_ranges(&[None]).unwrap_err(),
            ProgramError::Type(TypeError::invalid("kernel slice has 1 ranges but its reference has rank 2")),
        );
        assert_eq!(
            matrix.slice_ranges(&[None, Some(Range { start: 2, end: 1 })]).unwrap_err(),
            ProgramError::Type(TypeError::invalid("kernel slice range `2..1` is decreasing")),
        );
        assert_eq!(
            matrix.slice_ranges(&[None, Some(1..4)]).unwrap_err(),
            ProgramError::Type(TypeError::invalid(
                "reference slice on axis 1 with start 1 and size 3 exceeds input size 3",
            )),
        );
    }

    #[test]
    fn test_kernel_fill_into_scalar() {
        // A typed element keeps its type until the access converts it. An unsuffixed literal takes the target type.
        assert_eq!(7i32.into_scalar(DataType::F32), Ok(Array::scalar(7i32).unwrap()));
        assert_eq!(ScalarLiteral::Integer("7").into_scalar(DataType::F32), Ok(Array::scalar(7f32).unwrap()));
        assert_eq!(ScalarLiteral::FloatingPoint("0.5").into_scalar(DataType::F64), Ok(Array::scalar(0.5f64).unwrap()));
    }

    #[test]
    fn test_scalar_literal() {
        let integer = ScalarLiteral::Integer("42");
        let float = ScalarLiteral::FloatingPoint("3.5");
        assert_eq!(integer, ScalarLiteral::Integer("42"));
        assert_eq!(float, ScalarLiteral::FloatingPoint("3.5"));
        assert_ne!(integer, ScalarLiteral::FloatingPoint("42"));
        assert_ne!(integer, ScalarLiteral::Integer("042"));
        assert_ne!(float, ScalarLiteral::FloatingPoint("3.50"));
        assert_eq!(format!("{integer:?}"), "Integer(\"42\")");
        assert_eq!(format!("{float:?}"), "FloatingPoint(\"3.5\")");

        let map = HashMap::from([(integer, 1usize), (float, 2)]);
        assert_eq!(map.get(&integer), Some(&1));
        assert_eq!(map.get(&float), Some(&2));
        assert_eq!(map.get(&ScalarLiteral::Integer("0")), None);
    }

    #[test]
    fn test_scalar_literal_into_scalar_for_type() {
        let integer = ScalarLiteral::Integer("2");
        let float = ScalarLiteral::FloatingPoint("2.0");
        let vector = |data_type| ArrayIrType::Array(ArrayType::new_static(data_type, [2]));
        assert_eq!(integer.into_scalar_for_type(&vector(DataType::U8)), Ok(Array::scalar(2u8).unwrap()));
        assert_eq!(integer.into_scalar_for_type(&vector(DataType::F32)), Ok(Array::scalar(2f32).unwrap()));
        assert_eq!(float.into_scalar_for_type(&vector(DataType::F32)), Ok(Array::scalar(2f32).unwrap()));

        let complex = Array::scalar(Complex::new(2f32, 0.0)).unwrap();
        assert_eq!(integer.into_scalar_for_type(&vector(DataType::C64)), Ok(complex.clone()));
        assert_eq!(float.into_scalar_for_type(&vector(DataType::C64)), Ok(complex));

        // The selected element type determines the range before the default integer type can narrow the literal.
        let large = ScalarLiteral::Integer("3000000000");
        assert_eq!(large.into_scalar_for_type(&vector(DataType::I64)), Ok(Array::scalar(3_000_000_000i64).unwrap()));
        assert_eq!(large.into_scalar_for_type(&vector(DataType::F64)), Ok(Array::scalar(3e9f64).unwrap()));
    }

    #[test]
    fn test_scalar_literal_into_scalar_for_type_preserves_placement_and_manual_variation() {
        let host = Memory::Host { pinned: true };
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let vector = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["m"]).unwrap();
        let scalar = Sharding::replicated(mesh, 0).with_varying_manual_axes(["m"]).unwrap();
        let input = ArrayType::new_static(DataType::F32, [2]).with_memory(host).with_sharding(vector).unwrap();
        let expected = ArrayType::scalar(DataType::F32).with_memory(host).with_sharding(scalar).unwrap();
        for literal in [ScalarLiteral::Integer("2"), ScalarLiteral::FloatingPoint("2.0")] {
            assert_eq!(
                literal.into_scalar_for_type(&ArrayIrType::Array(input.clone())),
                Ok(Array::from_elements(expected.clone(), &[2f32]).unwrap()),
            );
        }
    }

    #[test]
    fn test_scalar_literal_into_scalar_for_type_rejects_unreduced_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let unreduced = Sharding::replicated(mesh, 1).with_unreduced_axes(["m"]).unwrap();
        let input = ArrayType::new_static(DataType::F32, [2]).with_sharding(unreduced).unwrap();
        assert_eq!(
            ScalarLiteral::Integer("1").into_scalar_for_type(&ArrayIrType::Array(input.clone())),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "cannot stage a scalar constant for unreduced array type `{input}`",
            )))),
        );
    }

    #[test]
    fn test_scalar_literal_into_scalar_for_type_defaults() {
        // An incompatible array supplies neither an element type nor placement for the default scalar.
        let host = Memory::Host { pinned: true };
        let boolean = ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, [2]).with_memory(host));
        let integral = ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2]).with_memory(host));
        let integer = ScalarLiteral::Integer("2");
        let float = ScalarLiteral::FloatingPoint("2.0");
        assert_eq!(integer.into_scalar_for_type(&boolean), Ok(Array::scalar(2i32).unwrap()));
        assert_eq!(float.into_scalar_for_type(&integral), Ok(Array::scalar(2f64).unwrap()));

        let dimension = ArrayIrType::Dimension(DimensionType::new("i", DimensionBounds::unbounded()));
        assert_eq!(integer.into_scalar_for_type(&dimension), Ok(Array::scalar(2i32).unwrap()));
        assert_eq!(float.into_scalar_for_type(&dimension), Ok(Array::scalar(2f64).unwrap()));
        assert_eq!(
            ScalarLiteral::Integer("3000000000").into_scalar_for_type(&dimension),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel literal `3000000000` is out of range for the element data type `i32`",
            ))),
        );
    }

    #[test]
    fn test_scalar_literal_into_scalar() {
        // Integer targets keep the exact value even beyond the consecutive integers representable by `f64`.
        assert_scalar_literal(ScalarLiteral::Integer("9007199254740993"), 9_007_199_254_740_993i64);
        assert_scalar_literal(ScalarLiteral::Integer("-9223372036854775808"), i64::MIN);
        assert_scalar_literal(ScalarLiteral::Integer("18446744073709551615"), u64::MAX);
        assert_scalar_literal(ScalarLiteral::Integer("-128"), i8::MIN);
        assert_scalar_literal(ScalarLiteral::Integer("255"), u8::MAX);
        assert_scalar_literal(ScalarLiteral::Integer("-8"), i4::MIN);
        assert_scalar_literal(ScalarLiteral::Integer("15"), u4::MAX);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("2.5E+2"), 250f32);
    }

    #[test]
    fn test_scalar_literal_into_scalar_rejects_out_of_range_integers() {
        for (value, data_type) in [
            ("-9", DataType::I4),
            ("8", DataType::I4),
            ("16", DataType::U4),
            ("-129", DataType::I8),
            ("-1", DataType::U8),
            ("256", DataType::U8),
            ("-9223372036854775809", DataType::I64),
            ("9223372036854775808", DataType::I64),
            ("18446744073709551616", DataType::U64),
            ("340282366920938463463374607431768211456", DataType::U64),
        ] {
            assert_eq!(
                ScalarLiteral::Integer(value).into_scalar(data_type),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "kernel literal `{value}` is out of range for the element data type `{data_type}`",
                )))),
            );
        }
    }

    #[test]
    fn test_scalar_literal_into_scalar_rejects_invalid_spelling() {
        for spelling in ["", "-", "1.5", "0x10", "+1", "1e3", "1_000"] {
            let expected =
                Err(ProgramError::Type(TypeError::invalid(format!("invalid kernel integer literal `{spelling}`"))));
            let literal = ScalarLiteral::Integer(spelling);
            assert_eq!(literal.into_scalar(DataType::I32), expected);
            assert_eq!(literal.into_scalar(DataType::F32), expected);
        }

        for spelling in ["nan", "inf", "1.5f32", "0x10", "", ".", "1e", "1e+-2", "0e1.5", "half"] {
            let expected = Err(ProgramError::Type(TypeError::invalid(format!(
                "invalid kernel floating-point literal `{spelling}`",
            ))));
            let literal = ScalarLiteral::FloatingPoint(spelling);
            assert_eq!(literal.into_scalar(DataType::F32), expected);
            assert_eq!(literal.into_scalar(DataType::I64), expected);
        }
    }

    #[test]
    fn test_scalar_literal_into_scalar_signed_zero() {
        // An integer zero has no sign, even when the destination can encode negative zero.
        for spelling in ["0", "-0", "-000"] {
            assert_scalar_literal(ScalarLiteral::Integer(spelling), 0f32);
            assert_scalar_literal(ScalarLiteral::Integer(spelling), 0f64);
        }
        assert_scalar_literal(ScalarLiteral::FloatingPoint("0.0"), 0f32);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("-0.0"), -0f32);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("-0e5"), -0f64);
    }

    #[test]
    fn test_scalar_literal_into_scalar_large_integer_rounding() {
        // Floating-point targets accept magnitudes beyond the range of Rust's signed and unsigned integers.
        let power = ScalarLiteral::Integer("170141183460469231731687303715884105728");
        assert_scalar_literal(power, 2f64.powi(127));
        assert_scalar_literal(power, 2f32.powi(127));
        assert_scalar_literal(ScalarLiteral::Integer("-340282366920938463463374607431768211456"), -2f64.powi(128));
        assert_scalar_literal(ScalarLiteral::Integer("680564733841876926926749214863536422912"), 2f64.powi(129));

        // Exact midpoints round to even. The last integer lies one above an `f32` midpoint that `f64` rounds it to.
        assert_scalar_literal(ScalarLiteral::Integer("9007199254740993"), 9_007_199_254_740_992f64);
        assert_scalar_literal(ScalarLiteral::Integer("16777217"), 16_777_216f32);
        assert_scalar_literal(ScalarLiteral::Integer("1152921573326323713"), ((1u64 << 60) + (1u64 << 37)) as f32);
    }

    #[test]
    fn test_scalar_literal_into_scalar_f32_overflow_midpoint() {
        // Both integers round to 2^128 - 2^103 in `f64`. Only the second reaches the threshold for infinity.
        assert_scalar_literal(ScalarLiteral::Integer("340282356779733661637539395458142568447"), f32::MAX);
        assert_scalar_literal(ScalarLiteral::Integer("340282356779733661637539395458142568448"), f32::INFINITY);
    }

    #[test]
    fn test_scalar_literal_into_scalar_rounds_once() {
        // The nearest `f64` cannot distinguish the two sides of the midpoint above 1 in each narrower format.
        let above = ScalarLiteral::FloatingPoint("1.0000000596046448");
        let next = 1f32 + f32::EPSILON;
        assert_scalar_literal(above, next);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("10000000596046448e-16"), next);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("-1.0000000596046448"), -next);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1.000000059604644775390625"), 1f32);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1.00000005960464477"), 1f32);

        // Just below the next midpoint, rounding to the nearest `f64` first would round up instead.
        let below = ScalarLiteral::FloatingPoint("1.0000001788139343");
        assert_scalar_literal(below, next);
        assert_scalar_literal(above, Complex::new(next, 0f32));
        assert_scalar_literal(below, Complex::new(next, 0f32));
        assert_scalar_literal(above, 1.0000000596046448f64);
        assert_scalar_literal(below, Complex::new(1.0000001788139343f64, 0f64));

        assert_scalar_literal(ScalarLiteral::Integer("-3"), f16::from_bits(0xC200));
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1.00048828125"), f16::from_bits(0x3C00));
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1.00048828125000001"), f16::from_bits(0x3C01));
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1.00146484374999999"), f16::from_bits(0x3C01));
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1.00390625000000001"), bf16::from_bits(0x3F81));
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1.01171874999999999"), bf16::from_bits(0x3F81));
    }

    #[test]
    fn test_scalar_literal_into_scalar_extreme_exponents() {
        // Zero stays exact at any exponent. A non-zero magnitude can underflow or overflow even when its exponent
        // exceeds the range of the integer used to compare decimal magnitudes.
        assert_scalar_literal(ScalarLiteral::FloatingPoint("0.0e9223372036854775807"), 0f32);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("0.0e9223372036854775807"), 0f64);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("0e-99999999999999999999"), 0f32);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1e-9223372036854775808"), 0f32);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1e-99999999999999999999"), 0f64);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("-1e99999999999999999999"), f32::NEG_INFINITY);
    }

    #[test]
    fn test_scalar_literal_into_scalar_non_floating_targets() {
        // Floating-point literals round to `f64` before truncation, saturation, or conversion to a Boolean.
        assert_scalar_literal(ScalarLiteral::FloatingPoint("9007199254740993.0"), 9_007_199_254_740_992i64);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("-9007199254740993.0"), -9_007_199_254_740_992i64);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("9007199254740993.0"), 9_007_199_254_740_992u64);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("1.5"), 1i64);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("-1.5"), -1i32);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("300.0"), u8::MAX);
        assert_scalar_literal(ScalarLiteral::FloatingPoint("0.5"), true);
        assert_scalar_literal(ScalarLiteral::Integer("2"), true);
    }

    #[test]
    fn test_kernel_context_extension_zeros() {
        let operation = tile_output_call(DataType::F32);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].context().zeros::<f32>([2, 3])?)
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
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::matrix(2, 3, vec![0f32; 6]).unwrap()]));
    }

    #[test]
    fn test_kernel_context_extension_zeros_rejects_oversized_extent() {
        assert_rejects_oversized_extent(TestContext::zeros::<i32>);
    }

    #[test]
    fn test_kernel_context_extension_ones() {
        let operation = tile_output_call(DataType::F32);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].context().ones::<f32>([2, 3])?)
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
    fn test_kernel_context_extension_ones_rejects_oversized_extent() {
        assert_rejects_oversized_extent(TestContext::ones::<i32>);
    }

    #[test]
    fn test_kernel_context_extension_full() {
        let operation = tile_output_call(DataType::I32);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].context().full::<i32>([2, 3], 7)?)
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
    }

    #[test]
    fn test_kernel_context_extension_full_unrepresentable_storage() {
        // Staging only needs a scalar and a broadcast. The element count overflows when materializing the tile.
        let (_, program) = TestContext::trace_with_context_and_named_axes(
            |context, ()| context.full::<i32>([MAX_DIMENSION_EXTENT, 4], -1i32),
            (),
            Vec::new(),
        )
        .unwrap();

        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda  .
                let %0:i32[] = constant [value=-1]
                    %1:i32[{MAX_DIMENSION_EXTENT}, 4] = broadcast \
                    [output_type=i32[{MAX_DIMENSION_EXTENT}, 4], output_axes=[]] %0
                in (%1)"
            },
        );
        assert_eq!(
            program.interpret(()),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "shape [{MAX_DIMENSION_EXTENT}, 4] element count does not fit in `usize`",
            )))),
        );
    }

    #[test]
    fn test_kernel_context_extension_full_rejects_oversized_extent() {
        assert_rejects_oversized_extent(|context, shape| context.full::<i32>(shape, 4));
    }

    #[test]
    fn test_kernel_context_extension_scalar() {
        let (_, program) =
            TestContext::trace_with_context_and_named_axes(|context, ()| context.scalar::<u32>(16), (), Vec::new())
                .unwrap();

        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda  .
                let %0:u32[] = const 16
                in (%0)"
            },
        );
        assert_eq!(program.interpret(()), Ok(TestValue::Array(Array::scalar(16u32).unwrap())));
    }

    #[test]
    fn test_kernel_context_extension_scalar_conversion() {
        let context = TestEagerContext::new();
        assert_eq!(context.scalar::<u8>(0), Ok(TestValue::Array(Array::scalar(0u8).unwrap())));
        assert_eq!(context.scalar::<i4>(7), Ok(TestValue::Array(Array::scalar(i4::MAX).unwrap())));
        assert_eq!(context.scalar::<u64>(usize::MAX), Ok(TestValue::Array(Array::scalar(usize::MAX as u64).unwrap())));
        assert_eq!(
            context.scalar::<Complex<f32>>(3),
            Ok(TestValue::Array(Array::scalar(Complex::new(3f32, 0f32)).unwrap())),
        );

        // The midpoint rounds to even. One above a larger midpoint must still round up when the nearest `f64` is the
        // midpoint itself.
        assert_eq!(context.scalar::<f32>(16_777_217), Ok(TestValue::Array(Array::scalar(16_777_216f32).unwrap())));
        if let Ok(value) = usize::try_from((1u64 << 60) + (1u64 << 36) + 1) {
            let rounded = ((1u64 << 60) + (1u64 << 37)) as f32;
            assert_eq!(context.scalar::<f32>(value), Ok(TestValue::Array(Array::scalar(rounded).unwrap())));
        }
    }

    #[test]
    fn test_kernel_context_extension_scalar_rejects_invalid_values() {
        let context = TestEagerContext::new();
        assert_eq!(
            context.scalar::<i4>(8),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel literal `8` is out of range for the element data type `i4`",
            ))),
        );
        assert_eq!(
            context.scalar::<bool>(1),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel `scalar` requires a numeric element data type but got `bool`",
            ))),
        );
    }

    #[test]
    fn test_kernel_context_extension_iota() {
        let operation = tile_output_call(DataType::I32);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].context().iota::<i32>([2, 3], 1)?)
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
    fn test_kernel_context_extension_iota_rejects_invalid_axis() {
        let context = TestContext::new();
        assert_eq!(
            context.iota::<i32>([2, 3], 2).unwrap_err(),
            ProgramError::Type(TypeError::invalid(format!(
                "`{IOTA_OPERATION_NAME}` dimension 2 is out of bounds for rank 2",
            ))),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_iota_rejects_oversized_extent() {
        assert_rejects_oversized_extent(|context, shape| context.iota::<i32>(shape, 1));
    }

    #[test]
    fn test_kernel_context_extension_compare_dimension() {
        let context = TestEagerContext::new();
        let dimension = TestValue::Dimension(DimensionValue::constant(1).unwrap());
        for (direction, greater, equal, less) in [
            (ComparisonDirection::Equal, false, true, false),
            (ComparisonDirection::NotEqual, true, false, true),
            (ComparisonDirection::LessThan, false, false, true),
            (ComparisonDirection::LessThanOrEqual, false, true, true),
            (ComparisonDirection::GreaterThan, true, false, false),
            (ComparisonDirection::GreaterThanOrEqual, true, true, false),
        ] {
            assert_eq!(
                context.compare_dimension(&dimension, direction, 0),
                Ok(TestValue::Array(Array::scalar(greater).unwrap())),
            );
            assert_eq!(
                context.compare_dimension(&dimension, direction, 1),
                Ok(TestValue::Array(Array::scalar(equal).unwrap())),
            );
            assert_eq!(
                context.compare_dimension(&dimension, direction, 2),
                Ok(TestValue::Array(Array::scalar(less).unwrap())),
            );
        }
    }

    #[test]
    fn test_kernel_context_extension_compare_dimension_grid_coordinate() {
        // Initialization analysis recognizes the first step from a comparison with a dimension constant.
        let output = ArrayType::scalar(DataType::Boolean);
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(2)]).unwrap(),
            vec![(output, KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            references[0].write(&references[0].context().compare_dimension(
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
    fn test_kernel_context_extension_compare_dimension_rejects_array() {
        let input = TestValue::Array(Array::scalar(1i32).unwrap());
        assert_eq!(
            TestEagerContext::new().compare_dimension(&input, ComparisonDirection::Equal, 1),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{COMPARE_OPERATION_NAME}` inputs must both be arrays or both be first-class dimensions, but got \
                 `i32[]` and `dimension<1>`",
            )))),
        );
    }

    #[test]
    fn test_kernel_context_extension_compare_dimension_rejects_oversized_constant() {
        let Some(value) = MAX_DIMENSION_EXTENT.checked_add(1) else { return };
        let dimension = TestValue::Dimension(DimensionValue::constant(0).unwrap());
        assert_eq!(
            TestEagerContext::new().compare_dimension(&dimension, ComparisonDirection::Equal, value),
            Err(ProgramError::custom(DimensionError::ExtentExceedsBackendWidth {
                value,
                maximum: MAX_DIMENSION_EXTENT,
            })),
        );
    }

    #[test]
    fn test_kernel_context_extension_for_loop() {
        let calls = Cell::new(0);
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                context.for_loop(1..4, None, inputs, |index, inputs| {
                    calls.set(calls.get() + 1);
                    index.context().bind(
                        ArrayIrOperation::from(AddOperation::new()),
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
                let %1:i64[] = const 1
                    %2:i64[], %3:i64[] = while [iteration_bound=3] %1 %0 [
                        condition={
                            lambda %0:i64[], %1:i64[] .
                            let %2:i64[] = const 4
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
            program.interpret(vec![TestValue::Array(Array::scalar(5i64).unwrap())]),
            Ok(vec![TestValue::Array(Array::scalar(11i64).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_for_loop_empty_range_still_traces_once() {
        let calls = Cell::new(0);
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                context.for_loop(0..0, None, inputs, |_, inputs| {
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
                    %2:i64[] = while [iteration_bound=1] %1 [
                        condition={
                            lambda %0:i64[] .
                            let %1:i64[] = const 0
                                %2:bool[] = compare [direction=LessThan] %0 %1
                            in (%2)
                        },
                        body={
                            lambda %0:i64[] .
                            let %1:i64[] = const 1
                                %2:i64[] = add %0 %1
                            in (%2)
                        },
                    ]
                in (%0)"
            },
        );
        assert_eq!(
            program.interpret(vec![TestValue::Array(Array::scalar(5i64).unwrap())]),
            Ok(vec![TestValue::Array(Array::scalar(5i64).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_for_loop_rejects_oversized_bounds() {
        let Some(overflow) = (i64::MAX as usize).checked_add(1) else { return };
        let context = TestContext::new();
        assert_eq!(
            context.for_loop(overflow..overflow, None, vec![], |_, values| Ok(values)).unwrap_err(),
            ProgramError::Type(TypeError::invalid("kernel range start exceeds the signed 64-bit index domain")),
        );
        assert_eq!(
            context.for_loop(0..overflow, None, vec![], |_, values| Ok(values)).unwrap_err(),
            ProgramError::Type(TypeError::invalid("kernel range end exceeds the signed 64-bit index domain")),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_for_loop_unrolled() {
        let mut calls = 0;
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                with_kernel_unroll_budget(|| {
                    context.for_loop(3..8, Some(2), inputs, |index, state| {
                        calls += 1;
                        index.context().bind(
                            ArrayIrOperation::Array(ArrayOperation::Sub(SubOperation::new())),
                            vec![],
                            &[index.clone(), state[0].clone()],
                        )
                    })
                })
            },
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::I64))],
        )
        .unwrap();

        // Two iterations of the first body and a shorter final body run all five subtractions in order.
        assert_eq!(calls, 3);
        assert_eq!(
            program.interpret(vec![TestValue::Array(Array::scalar(7i64).unwrap())]),
            Ok(vec![TestValue::Array(Array::scalar(-2i64).unwrap())]),
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i64[] .
                let %1:i64[] = const 0
                    %2:i64[], %3:i64[] = while [iteration_bound=2] %1 %0 [
                        condition={
                            lambda %0:i64[], %1:i64[] .
                            let %2:i64[] = const 2
                                %3:bool[] = compare [direction=LessThan] %0 %2
                            in (%3)
                        },
                        body={
                            lambda %0:i64[], %1:i64[] .
                            let %2:i64[] = const 2
                                %3:i64[] = mul %0 %2
                                %4:i64[] = const 3
                                %5:i64[] = add %3 %4
                                %6:i64[] = sub %5 %1
                                %7:i64[] = const 4
                                %8:i64[] = add %3 %7
                                %9:i64[] = sub %8 %6
                                %10:i64[] = const 1
                                %11:i64[] = add %0 %10
                            in (%11, %9)
                        },
                    ]
                    %4:i64[] = const 2
                    %5:i64[], %6:i64[] = while [iteration_bound=1] %4 %3 [
                        condition={
                            lambda %0:i64[], %1:i64[] .
                            let %2:i64[] = const 3
                                %3:bool[] = compare [direction=LessThan] %0 %2
                            in (%3)
                        },
                        body={
                            lambda %0:i64[], %1:i64[] .
                            let %2:i64[] = const 2
                                %3:i64[] = mul %0 %2
                                %4:i64[] = const 3
                                %5:i64[] = add %3 %4
                                %6:i64[] = sub %5 %1
                                %7:i64[] = const 1
                                %8:i64[] = add %0 %7
                            in (%8, %6)
                        },
                    ]
                in (%6)"
            },
        );
    }

    #[test]
    fn test_kernel_context_extension_for_loop_unrolled_short_ranges() {
        // Charge the actual number of traced steps, including the one checked step for a zero-trip loop.
        for (range, factor, traced, result) in [(3..3, 2, 1, 8i64), (3..5, usize::MAX, 2, 4), (0..5, 1, 1, 4)] {
            let mut calls = 0;
            let (_, program) = TestContext::trace(
                |inputs: Vec<_>| {
                    let context = inputs[0].context().clone();
                    with_kernel_unroll_budget(|| {
                        charge_unrolled_iterations(1024 - traced)?;
                        context.for_loop(range, Some(factor), inputs, |index, _| {
                            calls += 1;
                            Ok(vec![index])
                        })
                    })
                },
                vec![ArrayIrType::Array(ArrayType::scalar(DataType::I64))],
            )
            .unwrap();

            assert_eq!(calls, traced);
            assert_eq!(
                program.interpret(vec![TestValue::Array(Array::scalar(8i64).unwrap())]),
                Ok(vec![TestValue::Array(Array::scalar(result).unwrap())]),
            );
        }
    }

    #[test]
    fn test_kernel_context_extension_for_loop_unrolled_limits() {
        let context = TestContext::new();
        let unreachable = |_, _| panic!("the loop body must not run before validation");

        // An explicit factor of one still consumes the definition's unrolling budget.
        assert_eq!(
            context.for_loop(0..1, Some(1), vec![], unreachable),
            Err(ProgramError::Type(TypeError::invalid("unrolling requires a kernel definition"))),
        );

        with_kernel_unroll_budget(|| {
            assert_eq!(
                context.for_loop(0..0, Some(0), vec![], unreachable),
                Err(ProgramError::Type(TypeError::invalid("kernel loop unroll factor must be positive"))),
            );

            if let Some(overflow) = (i64::MAX as usize).checked_add(1) {
                assert_eq!(
                    context.for_loop(0..overflow, Some(2), vec![], unreachable),
                    Err(ProgramError::Type(TypeError::invalid(
                        "kernel range end exceeds the signed 64-bit index domain",
                    ))),
                );
            }

            // Reserving a full body and its tail needs 1,025 slots. Failure must leave the entire budget available.
            assert_eq!(
                context.for_loop(0..1025, Some(1024), vec![], unreachable),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel definition exceeds the limit of `1024` unrolled iterations",
                ))),
            );
            charge_unrolled_iterations(1024).unwrap();
        });
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_for_loop_unrolled_carries() {
        let context = TestContext::new();
        let reference = ReferenceType::new(ArrayType::scalar(DataType::I64));
        let left = context.input(reference.clone().into());
        let right = context.input(reference.into());
        let initial = context.input(ArrayType::scalar(DataType::I32).into());

        with_kernel_unroll_budget(|| {
            let mut calls = 0;
            let result = context.for_loop(0..2, Some(2), vec![left, right], |_, mut state| {
                calls += 1;
                state.swap(0, 1);
                Ok(state)
            });
            assert_eq!(calls, 1);
            assert_eq!(
                result,
                Err(ProgramError::Type(TypeError::invalid("kernel unrolled loop carry changed reference identity"))),
            );
            assert_eq!(
                context.for_loop(0..2, Some(2), vec![initial.clone()], |index, _| Ok(vec![index])),
                Err(ProgramError::Type(TypeError::invalid("kernel unrolled loop carry changed type"))),
            );

            // An empty range still checks one step, even with the largest possible factor.
            assert_eq!(
                context.for_loop(3..3, Some(usize::MAX), vec![initial.clone()], |_, _| Ok(vec![])),
                Err(ProgramError::InvalidOutputCount { expected: 1, actual: 0 }),
            );
            let foreign = NestedTracingContext::new(context.clone()).input(ArrayType::scalar(DataType::I32).into());
            assert_eq!(
                context.for_loop(0..2, Some(2), vec![initial], |_, _| Ok(vec![foreign.clone()])),
                Err(ProgramError::MismatchedProgramBuilders),
            );
        });
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_while_loop() {
        let predicates = Cell::new(0);
        let bodies = Cell::new(0);
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                context.while_loop(
                    3,
                    None,
                    inputs,
                    |condition, values| {
                        predicates.set(predicates.get() + 1);
                        let end = condition.lift(ArrayIrValue::Array(Array::scalar(5i32)?))?;
                        let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
                        condition
                            .bind(ArrayIrOperation::from(compare), vec![], &[values[0].clone(), end])
                            .map(|mut values| values.remove(0))
                    },
                    |body, values| {
                        bodies.set(bodies.get() + 1);
                        let one = body.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
                        body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &[values[0].clone(), one])
                    },
                )
            },
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))],
        )
        .unwrap();

        assert_eq!((predicates.get(), bodies.get()), (1, 1));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[] = while [iteration_bound=3] %0 [
                    condition={
                        lambda %0:i32[] .
                        let %1:i32[] = const 5
                            %2:bool[] = compare [direction=LessThan] %0 %1
                        in (%2)
                    },
                    body={
                        lambda %0:i32[] .
                        let %1:i32[] = const 1
                            %2:i32[] = add %0 %1
                        in (%2)
                    },
                ]
                in (%1)"
            },
        );

        for (initial, expected) in [(0i32, 3i32), (4, 5), (5, 5)] {
            assert_eq!(
                program.interpret(vec![TestValue::Array(Array::scalar(initial).unwrap())]),
                Ok(vec![TestValue::Array(Array::scalar(expected).unwrap())]),
            );
        }
        assert_eq!((predicates.get(), bodies.get()), (1, 1));
    }

    #[test]
    fn test_kernel_context_extension_while_loop_empty_state() {
        let context = TestContext::new();
        let outputs = context
            .while_loop(
                1,
                None,
                vec![],
                |condition, values| {
                    assert!(values.is_empty());
                    condition.lift(ArrayIrValue::Array(Array::scalar(false)?))
                },
                |body, values| {
                    assert!(values.is_empty());
                    body.zeros::<i32>([])?;
                    Ok(values)
                },
            )
            .unwrap();
        assert!(outputs.is_empty());

        let builder = context.builder().borrow();
        assert!(builder.atoms().is_empty());
        assert!(builder.instructions()[0].inputs().is_empty());
        assert!(builder.instructions()[0].outputs().is_empty());

        let error = TestContext::new()
            .while_loop(
                1,
                None,
                vec![],
                |condition, _| condition.lift(ArrayIrValue::Array(Array::scalar(false)?)),
                |body, _| Ok(vec![body.zeros::<i32>([])?]),
            )
            .unwrap_err();

        assert_eq!(error, ProgramError::InvalidOutputCount { expected: 0, actual: 1 });
    }

    #[test]
    fn test_kernel_context_extension_while_loop_invalid_carries() {
        let context = TestContext::new();
        let input = context.input(ArrayIrType::Array(ArrayType::scalar(DataType::I32)));
        let error = context
            .while_loop(
                1,
                None,
                vec![input],
                |condition, _| condition.lift(ArrayIrValue::Array(Array::scalar(false)?)),
                |body, _| Ok(vec![body.zeros::<f32>([])?]),
            )
            .unwrap_err();

        assert_eq!(
            error,
            ProgramError::Type(TypeError::invalid(format!(
                "`{WHILE_OPERATION_NAME}` body output type signature mismatch: expected [i32[]] but got [f32[]]",
            ))),
        );

        // Matching reference types are insufficient. A loop must preserve each reference's allocation.
        let context = TestContext::new();
        let reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)));
        let inputs = vec![context.input(reference.clone()), context.input(reference)];
        let error = context
            .while_loop(
                1,
                None,
                inputs,
                |condition, _| condition.lift(ArrayIrValue::Array(Array::scalar(false)?)),
                |_, mut values| {
                    values.swap(0, 1);
                    Ok(values)
                },
            )
            .unwrap_err();

        assert_eq!(
            error,
            ProgramError::Type(TypeError::invalid(format!(
                "`{WHILE_OPERATION_NAME}` body does not return carry 0 as the reference it entered with, so the loop \
                 state has no fixed point",
            ))),
        );
    }

    #[test]
    fn test_kernel_context_extension_while_loop_pipeline_stages() {
        // The hint stays on the loop even when all its carries are pruned.
        let context = TestContext::new();
        let input = context.input(ArrayIrType::Array(ArrayType::scalar(DataType::I32)));
        context
            .while_loop(5, Some(3), vec![input], |condition, _| condition.full([], false), |_, values| Ok(values))
            .unwrap();

        let builder = context.builder().borrow();
        let instruction = &builder.instructions()[0];
        assert!(instruction.inputs().is_empty());
        let operation = WhileOperation::new()
            .with_iteration_bound(5)
            .unwrap()
            .with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        assert_eq!(instruction.operation(), &KernelOperation::Portable(ArrayIrOperation::While(operation)));
    }

    #[test]
    fn test_kernel_context_extension_scratch() {
        let operation = copy_call(ArrayType::scalar(DataType::I32));
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let storage = references[0].context().scratch::<i32>([], 4)?;
            storage.write(&references[0].read()?)?;
            references[1].write(&storage.read()?)
        })
        .unwrap();

        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]>, %1:ref<i32[]> .
                let %2:ref<i32[]> = scratch [alignment=4]
                    %3:i32[] = reference_read %0
                    () = reference_write %2 %3
                    %4:i32[] = reference_read %2
                    () = reference_write %1 %4
                in ()"
            },
        );

        let input = Array::scalar(23i32).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_context_extension_scratch_rejects_invalid_alignment() {
        let context = TestContext::new();
        assert_eq!(
            context.scratch::<i32>([], 3).unwrap_err(),
            ProgramError::custom(KernelMemoryError::InvalidAlignment { alignment: 3 }),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_scratch_rejects_oversized_extent() {
        assert_rejects_oversized_extent(|context, shape| context.scratch::<i32>(shape, 4));
    }

    #[test]
    fn test_kernel_context_extension_tile_load() {
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let row = context.lift(TestValue::Dimension(DimensionValue::constant(0)?))?;
                let column = context.lift(TestValue::Array(Array::scalar(1i64)?))?;
                Ok(vec![context.tile_load(&inputs[0], [2, 2], &[row, column], Some(-1i32))?])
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
                in (%11)"},
        );

        let source = ArrayReference::new(Array::matrix(3, 5, (0..15i32).collect()).unwrap());
        assert_eq!(
            program.interpret(vec![TestValue::Reference(source)]),
            Ok(vec![TestValue::Array(Array::matrix(2, 2, vec![2i32, 3, 7, 8]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_sliced_fill() {
        // A typed fill and an unsuffixed literal both convert to the element type of the selected view.
        let source = Array::vector([1.0f32, 2.0, 3.0, 4.0, 5.0].map(bf16::from_f32).to_vec()).unwrap();
        let expected = TestValue::Array(Array::vector([4.0f32, -0.5].map(bf16::from_f32).to_vec()).unwrap());
        for program in [sliced_tile_load(-0.5f32), sliced_tile_load(ScalarLiteral::FloatingPoint("-0.5"))] {
            assert_eq!(
                program.to_string(),
                indoc! {"
                    lambda %0:ref<bf16[5]> .
                    let %1:dimension<1> = const 1
                        %2:dimension<2> = const 2
                        %3:bf16[] = const -0.5
                        %4:bf16[2] = \
                            tile_load [block_shape=[2], boundary=Masked, transforms=[slice(axes=[1:4])]] %0 %2 %3
                    in (%4)"},
            );

            let reference = ArrayReference::new(source.clone());
            assert_eq!(program.interpret(vec![TestValue::Reference(reference)]), Ok(vec![expected.clone()]));
        }
    }

    #[test]
    fn test_kernel_context_extension_tile_load_manual_variation() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = Sharding::replicated(mesh, 1).with_varying_manual_axes(["m"]).unwrap();
        let source = ArrayType::new_static(DataType::F32, [3]).with_sharding(varying).unwrap();
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let index = context.lift(TestValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![context.tile_load(&inputs[0], [2], &[index], Some(0.0f32))?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(source))],
        )
        .unwrap();

        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<f32[3][sharding={mesh<['m'=2:manual]>, [{}], varying_manual={'m'}}]> .
                let %1:dimension<0> = const 0
                    %2:dimension<2> = const 2
                    %3:f32[][sharding={mesh<['m'=2:manual]>, [], varying_manual={'m'}}] = const 0.0
                    %4:f32[2][sharding={mesh<['m'=2:manual]>, [{}], varying_manual={'m'}}] = \
                        tile_load [block_shape=[2], boundary=Masked] %0 %1 %3
                in (%4)"},
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_signed_index() {
        // Clamp before scaling so even the largest positive index selects a fully padded tile.
        let program = indexed_tile_load(2, ArrayType::scalar(DataType::I64), Some(-1));
        assert_eq!(
            program.to_string(),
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
                in (%9)"},
        );

        let padded = Ok(vec![TestValue::Array(Array::vector(vec![-1i32, -1]).unwrap())]);
        assert_eq!(load_indexed_tile(&program, vec![3, 5], Array::scalar(1i64).unwrap()), padded);
        assert_eq!(load_indexed_tile(&program, vec![3, 5], Array::scalar(i64::MAX).unwrap()), padded);
        assert_eq!(
            load_indexed_tile(&program, vec![3, 5], Array::scalar(-1i64).unwrap()),
            Err(ProgramError::custom(DimensionError::RequirementViolation {
                message: format!(
                    "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `tile_index_0` = -1 is outside \
                     its declared bounds [0, 2)",
                ),
            })),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_signed_index_at_limit() {
        // Every non-negative `i8` fits the tile count. Only the non-negativity check remains.
        let program = indexed_tile_load(254, ArrayType::scalar(DataType::I8), Some(-1));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[254]>, %1:i8[] .
                let %2:dimension<tile_index_0 ∈ [0, 128)> = dimension_from_scalar [bounds=[0, 128)] %1
                    %3:dimension<2> = const 2
                    %4:dimension<tile_index_0 * 2 ∈ [0, 255)> = dimension_mul %2 %3
                    %5:i32[] = const -1
                    %6:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %4 %5
                in (%6)"},
        );
        assert_eq!(
            load_indexed_tile(&program, (0..254).collect(), Array::scalar(i8::MAX).unwrap()),
            Ok(vec![TestValue::Array(Array::vector(vec![-1i32, -1]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_unsigned_index() {
        // The full `u32` range fits a dimension. Clamp after conversion to give the element start a tight bound.
        let program = indexed_tile_load(3, ArrayType::scalar(DataType::U32), Some(-1));
        assert_eq!(program.effects().classes(), EffectClasses::single(EffectClass::OrderedState));

        let upper = if usize::BITS == 32 { "∞" } else { "4294967296" };
        assert_eq!(
            program.to_string(),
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
                in (%8)"},
        );
        assert_eq!(
            load_indexed_tile(&program, vec![3, 5, 7], Array::scalar(1u32).unwrap()),
            Ok(vec![TestValue::Array(Array::vector(vec![7i32, -1]).unwrap())]),
        );
        assert_eq!(
            load_indexed_tile(&program, vec![3, 5, 7], Array::scalar(u32::MAX).unwrap()),
            Ok(vec![TestValue::Array(Array::vector(vec![-1i32, -1]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_unsigned_index_at_limit() {
        // The last `u8` index is just outside a source with 255 tiles and inside one with 256 tiles. Larger sources
        // still cannot put the start past element 510, so neither multiplication nor loading can overflow.
        let index_type = ArrayType::scalar(DataType::U8);
        let outside = indexed_tile_load(510, index_type.clone(), Some(-1));
        let inside = indexed_tile_load(512, index_type.clone(), Some(-1));
        let widest = indexed_tile_load(MAX_DIMENSION_EXTENT, index_type, Some(-1));

        for (extent, program) in [(510, &outside), (512, &inside), (MAX_DIMENSION_EXTENT, &widest)] {
            assert_eq!(program.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
            assert_eq!(
                program.to_string(),
                formatdoc! {"
                    lambda %0:ref<i32[{extent}]>, %1:u8[] .
                    let %2:dimension<tile_index_0 ∈ [0, 256)> = \
                        dimension_from_scalar [bounds=[0, 256), requires_runtime_assertion=false] %1
                        %3:dimension<2> = const 2
                        %4:dimension<tile_index_0 * 2 ∈ [0, 511)> = dimension_mul %2 %3
                        %5:i32[] = const -1
                        %6:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %4 %5
                    in (%6)"},
            );
        }

        // Only the two small sources need backing storage.
        let index = Array::scalar(u8::MAX).unwrap();
        assert_eq!(
            load_indexed_tile(&outside, (0..510).collect(), index.clone()),
            Ok(vec![TestValue::Array(Array::vector(vec![-1i32, -1]).unwrap())]),
        );
        assert_eq!(
            load_indexed_tile(&inside, (0..512).collect(), index),
            Ok(vec![TestValue::Array(Array::vector(vec![510i32, 511]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_unsigned_index_wider_than_dimension() {
        // A `u64` can exceed the canonical dimension width, so clamp the scalar before conversion.
        let program = indexed_tile_load(2, ArrayType::scalar(DataType::U64), Some(-1));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:u64[] .
                let %2:u64[] = const 1
                    %3:bool[] = compare [direction=LessThan] %1 %2
                    %4:u64[] = select %3 %1 %2
                    %5:dimension<tile_index_0 ∈ [0, 2)> = dimension_from_scalar [bounds=[0, 2)] %4
                    %6:dimension<2> = const 2
                    %7:dimension<tile_index_0 * 2 ∈ [0, 3)> = dimension_mul %5 %6
                    %8:i32[] = const -1
                    %9:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %7 %8
                in (%9)"},
        );
        assert_eq!(
            load_indexed_tile(&program, vec![3, 5], Array::scalar(u64::MAX).unwrap()),
            Ok(vec![TestValue::Array(Array::vector(vec![-1i32, -1]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_dimension_index() {
        // A coordinate bounded by the number of tiles needs no clamp.
        let index = DimensionType::new("index", DimensionBounds::non_negative(Some(2)).unwrap());
        let program = indexed_tile_load(2, index.clone(), Some(-1));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:dimension<index ∈ [0, 2)> .
                let %2:dimension<2> = const 2
                    %3:dimension<index * 2 ∈ [0, 3)> = dimension_mul %1 %2
                    %4:i32[] = const -1
                    %5:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %3 %4
                in (%5)"},
        );

        let padded = Ok(vec![TestValue::Array(Array::vector(vec![-1i32, -1]).unwrap())]);
        assert_eq!(load_indexed_tile(&program, vec![3, 5], DimensionValue::constant(1).unwrap()), padded);

        // With a partial final tile, only its last element takes the fill.
        let program = indexed_tile_load(3, index, Some(-1));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[3]>, %1:dimension<index ∈ [0, 2)> .
                let %2:dimension<2> = const 2
                    %3:dimension<index * 2 ∈ [0, 3)> = dimension_mul %1 %2
                    %4:i32[] = const -1
                    %5:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %3 %4
                in (%5)"},
        );
        assert_eq!(
            load_indexed_tile(&program, vec![3, 5, 7], DimensionValue::constant(0).unwrap()),
            Ok(vec![TestValue::Array(Array::vector(vec![3i32, 5]).unwrap())]),
        );
        assert_eq!(
            load_indexed_tile(&program, vec![3, 5, 7], DimensionValue::constant(1).unwrap()),
            Ok(vec![TestValue::Array(Array::vector(vec![7i32, -1]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_unbounded_dimension_index() {
        let index = DimensionType::new("index", DimensionBounds::unbounded());
        let program = indexed_tile_load(2, index, Some(-1));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:dimension<index ∈ [0, ∞)> .
                let %2:dimension<1> = const 1
                    %3:dimension<min(index, 1) ∈ [0, 2)> = dimension_min %1 %2
                    %4:dimension<2> = const 2
                    %5:dimension<min(index, 1) * 2 ∈ [0, 3)> = dimension_mul %3 %4
                    %6:i32[] = const -1
                    %7:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %5 %6
                in (%7)"},
        );

        let padded = Ok(vec![TestValue::Array(Array::vector(vec![-1i32, -1]).unwrap())]);
        assert_eq!(load_indexed_tile(&program, vec![3, 5], DimensionValue::constant(1).unwrap()), padded);
        assert_eq!(
            load_indexed_tile(&program, vec![3, 5], DimensionValue::constant(MAX_DIMENSION_EXTENT).unwrap()),
            padded,
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_loop_index() {
        // The loop carries the source reference alongside the last tile. Its signed index selects a padded tile.
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                let initial = context.full::<i32>([2], 0)?;
                let outputs = context.for_loop(1..2, None, vec![inputs[0].clone(), initial], |index, values| {
                    let context = index.context().clone();
                    Ok(vec![values[0].clone(), context.tile_load(&values[0], [2], &[index], Some(-1i32))?])
                })?;
                Ok(vec![outputs[1].clone()])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [2])))],
        )
        .unwrap();

        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[2]> .
                let %1:i32[] = constant [value=0]
                    %2:i32[2] = broadcast [output_type=i32[2], output_axes=[]] %1
                    %3:i64[] = const 1
                    %4:i64[], %5:ref<i32[2]>, %6:i32[2] = while [iteration_bound=1] %3 %0 %2 [
                        condition={
                            lambda %0:i64[], %1:ref<i32[2]>, %2:i32[2] .
                            let %3:i64[] = const 2
                                %4:bool[] = compare [direction=LessThan] %0 %3
                            in (%4)
                        },
                        body={
                            lambda %0:i64[], %1:ref<i32[2]>, %2:i32[2] .
                            let %3:i64[] = const 1
                                %4:bool[] = compare [direction=LessThan] %0 %3
                                %5:i64[] = select %4 %0 %3
                                %6:dimension<tile_index_0 ∈ [0, 2)> = dimension_from_scalar [bounds=[0, 2)] %5
                                %7:dimension<2> = const 2
                                %8:dimension<tile_index_0 * 2 ∈ [0, 3)> = dimension_mul %6 %7
                                %9:i32[] = const -1
                                %10:i32[2] = tile_load [block_shape=[2], boundary=Masked] %1 %8 %9
                                %11:i64[] = const 1
                                %12:i64[] = add %0 %11
                            in (%12, %1, %10)
                        },
                    ]
                in (%6)"},
        );

        let source = ArrayReference::new(Array::vector(vec![3i32, 5]).unwrap());
        assert_eq!(
            program.interpret(vec![TestValue::Reference(source)]),
            Ok(vec![TestValue::Array(Array::vector(vec![-1i32, -1]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_empty_source() {
        // A source with no columns gives a fully padded tile. The row index must also clamp to zero before scaling,
        // even though the row extent reaches the widest dimension.
        let maximum = MAX_DIMENSION_EXTENT;
        let program = widest_tile_load(0);
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:ref<i32[{maximum}, 0]>, %1:i64[] .
                let %2:dimension<0> = const 0
                    %3:i64[] = const 0
                    %4:bool[] = compare [direction=LessThan] %1 %3
                    %5:i64[] = select %4 %1 %3
                    %6:dimension<0> = dimension_from_scalar [bounds=[0, 1)] %5
                    %7:dimension<2> = const 2
                    %8:dimension<1> = const 1
                    %9:i32[] = const -1
                    %10:i32[2, 1] = tile_load [block_shape=[2, 1], boundary=Masked] %0 %6 %2 %9
                in (%10)"},
        );

        let source = ArrayReference::new(Array::matrix(maximum, 0, Vec::<i32>::new()).unwrap());
        let row = TestValue::Array(Array::scalar(i64::MAX).unwrap());
        assert_eq!(
            program.interpret(vec![TestValue::Reference(source), row]),
            Ok(vec![TestValue::Array(Array::matrix(2, 1, vec![-1i32, -1]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_widest_source() {
        // The first tile beyond this source starts past the canonical dimension limit. Both multiplication and loading
        // need runtime checks. The source is too large to materialize, so only trace the program.
        let program = widest_tile_load(1);
        let maximum = MAX_DIMENSION_EXTENT;
        let limit = maximum.div_ceil(2);
        let upper = limit + 1;
        let product_upper = maximum.checked_add(1).map_or_else(|| "∞".to_owned(), |value| value.to_string());

        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:ref<i32[{maximum}, 1]>, %1:i64[] .
                let %2:dimension<0> = const 0
                    %3:i64[] = const {limit}
                    %4:bool[] = compare [direction=LessThan] %1 %3
                    %5:i64[] = select %4 %1 %3
                    %6:dimension<tile_index_0 ∈ [0, {upper})> = \
                        dimension_from_scalar [bounds=[0, {upper})] %5
                    %7:dimension<2> = const 2
                    %8:dimension<tile_index_0 * 2 ∈ [0, {product_upper})> = \
                        dimension_mul [requires_runtime_assertion=true] %6 %7
                    %9:dimension<1> = const 1
                    %10:i32[] = const -1
                    %11:i32[2, 1] = \
                        tile_load [block_shape=[2, 1], boundary=Masked, requires_runtime_assertion=true] %0 %8 %2 %10
                in (%11)"},
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_empty_tile() {
        // A tile of zero width has no elements. Clamping before scaling keeps its row start representable.
        let height = MAX_DIMENSION_EXTENT.div_ceil(2);
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let row = context.lift(TestValue::Dimension(DimensionValue::constant(2)?))?;
                let column = context.lift(TestValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![context.tile_load(&inputs[0], [height, 0], &[row, column], Some(-1i32))?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [1, 1])))],
        )
        .unwrap();

        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:ref<i32[1, 1]> .
                let %1:dimension<2> = const 2
                    %2:dimension<0> = const 0
                    %3:dimension<0> = const 0
                    %4:dimension<{height}> = const {height}
                    %5:dimension<0> = const 0
                    %6:i32[] = const -1
                    %7:i32[{height}, 0] = tile_load [block_shape=[{height}, 0], boundary=Masked] %0 %3 %2 %6
                in (%7)"},
        );

        // Comparing the type and bytes avoids formatting a row for every element of the first axis on failure.
        let source = ArrayReference::new(Array::matrix(1, 1, vec![7i32]).unwrap());
        let values = program.interpret(vec![TestValue::Reference(source)]).unwrap();
        let [TestValue::Array(tile)] = values.as_slice() else { panic!("expected one array tile") };
        assert_eq!(tile.r#type().as_ref(), &ArrayType::new_static(DataType::I32, [height, 0]));
        assert_eq!(tile.logical_bytes(), Vec::<u8>::new());
    }

    #[test]
    fn test_kernel_context_extension_tile_load_exceeds_host_capacity() {
        // The tile fits in the dimension domain, but its padded storage exceeds the host byte limit by one.
        let extent = isize::MAX as usize / size_of::<i32>() + 1;
        let source = TestValue::Reference(ArrayReference::new(Array::vector(vec![7i32]).unwrap()));
        let index = TestValue::Dimension(DimensionValue::constant(0).unwrap());
        assert_eq!(
            TestEagerContext::new().tile_load(&source, [extent], &[index], Some(-1i32)),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "array type `i32[{extent}]` requires more storage bytes than the host can allocate",
            )))),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_pinned_host_index() {
        // The clamp constant follows the index, while the tile follows the source.
        let index_type = ArrayType::scalar(DataType::I64).with_memory(Memory::Host { pinned: true });
        let program = indexed_tile_load(3, index_type.clone(), Some(-1));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[3]>, %1:i64[]@Host[Pinned] .
                let %2:i64[]@Host[Pinned] = const 2
                    %3:bool[]@Host[Pinned] = compare [direction=LessThan] %1 %2
                    %4:i64[]@Host[Pinned] = select %3 %1 %2
                    %5:dimension<tile_index_0 ∈ [0, 3)> = dimension_from_scalar [bounds=[0, 3)] %4
                    %6:dimension<2> = const 2
                    %7:dimension<tile_index_0 * 2 ∈ [0, 5)> = dimension_mul %5 %6
                    %8:i32[] = const -1
                    %9:i32[2] = tile_load [block_shape=[2], boundary=Masked] %0 %7 %8
                in (%9)"},
        );

        let index = Array::from_elements(index_type, &[1i64]).unwrap();
        assert_eq!(
            load_indexed_tile(&program, vec![3, 5, 7], index),
            Ok(vec![TestValue::Array(Array::vector(vec![7i32, -1]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_pinned_host_source() {
        // The padding value takes the memory placement of the source, so a tile of a pinned host source loads.
        let source_type = ArrayType::new_static(DataType::I32, [3]).with_memory(Memory::Host { pinned: true });
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let index = context.lift(TestValue::Dimension(DimensionValue::constant(0)?))?;
                Ok(vec![context.tile_load(&inputs[0], [4], &[index], Some(-1i32))?])
            },
            vec![ArrayIrType::Reference(ReferenceType::new(source_type.clone()))],
        )
        .unwrap();

        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[3]@Host[Pinned]> .
                let %1:dimension<0> = const 0
                    %2:dimension<4> = const 4
                    %3:i32[]@Host[Pinned] = const -1
                    %4:i32[4]@Host[Pinned] = tile_load [block_shape=[4], boundary=Masked] %0 %1 %3
                in (%4)"},
        );

        let source = Array::from_elements(source_type, &[3i32, 5, 7]).unwrap();
        let tile_type = ArrayType::new_static(DataType::I32, [4]).with_memory(Memory::Host { pinned: true });
        assert_eq!(
            program.interpret(vec![TestValue::Reference(ArrayReference::new(source))]),
            Ok(vec![TestValue::Array(Array::from_elements(tile_type, &[3i32, 5, 7, -1]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_rejects_unreduced_referent() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();

        // A constant fill cannot represent a partial sum over the mesh.
        let unreduced = Sharding::replicated(mesh, 1).with_unreduced_axes(["m"]).unwrap();
        let source = ArrayType::new_static(DataType::F32, [3]).with_sharding(unreduced).unwrap();
        let context = TestContext::new();
        let reference = context.input(ReferenceType::new(source.clone()).into());
        let index = context.input(DimensionType::from(Dimension::Static(0)).into());

        assert_eq!(
            context.tile_load(&reference, [2], &[index], Some(0.0f32)).unwrap_err(),
            ProgramError::Type(TypeError::invalid(format!(
                "cannot stage a scalar constant for unreduced array type `{source}`",
            ))),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_rejects_invalid_fill_before_staging() {
        let context = TestContext::new();
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let source = context.input(ReferenceType::new(vector).into());

        // Reject the fill before converting the runtime index to an element start.
        let index = context.input(ArrayType::scalar(DataType::I64).into());
        let fill = ScalarLiteral::Integer("3000000000");
        assert_eq!(
            context.tile_load(&source, [2], &[index], Some(fill)).unwrap_err(),
            ProgramError::Type(TypeError::invalid(
                "kernel literal `3000000000` is out of range for the element data type `i32`",
            )),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_tile_load_rejects_non_scalar_fill() {
        /// A malformed fill with the same storage size as a scalar.
        struct VectorFill;

        impl KernelFill for VectorFill {
            fn into_scalar(self, data_type: DataType) -> Result<Array, ProgramError> {
                Array::from_elements(ArrayType::new_static(data_type, [1]), &[1i32])
            }
        }

        let context = TestContext::new();
        let source = context.input(ReferenceType::new(ArrayType::scalar(DataType::I32)).into());
        assert_eq!(
            context.tile_load(&source, [], &[], Some(VectorFill)).unwrap_err(),
            ProgramError::Type(TypeError::invalid("kernel fill must be a rank-0 array")),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_rejects_mismatched_rank() {
        let context = TestContext::new();
        let matrix = ArrayType::new_static(DataType::I32, [3, 5]);
        let source = context.input(ReferenceType::new(matrix).into());
        let index = context.input(DimensionType::from(Dimension::Static(0)).into());
        let expected =
            ProgramError::Type(TypeError::invalid("kernel tile indices and block shape must match the source rank"));

        assert_eq!(
            context.tile_load(&source, [2, 2], std::slice::from_ref(&index), Some(-1i32)).unwrap_err(),
            expected,
        );
        assert_eq!(context.tile_load(&source, [2], &[index], Some(-1i32)).unwrap_err(), expected);
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_tile_load_rejects_invalid_indices() {
        let context = TestContext::new();
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let source = context.input(ReferenceType::new(vector).into());
        let float = context.input(ArrayType::scalar(DataType::F32).into());
        let indices = context.input(ArrayType::new_static(DataType::I32, [1]).into());
        let expected =
            ProgramError::Type(TypeError::invalid("kernel tile index must be a dimension or integer scalar array"));

        assert_eq!(context.tile_load(&source, [2], &[float], Some(-1i32)).unwrap_err(), expected);
        assert_eq!(context.tile_load(&source, [2], &[indices], Some(-1i32)).unwrap_err(), expected);
    }

    #[test]
    fn test_kernel_context_extension_tile_load_rejects_dynamic_source() {
        let context = TestContext::new();
        let extent = DimensionVariable::new("n", DimensionBounds::unbounded());
        let dynamic = ArrayType::new(DataType::I32, Shape::new(vec![extent.into()]));
        let source = context.input(ReferenceType::new(dynamic.clone()).into());
        let index = context.input(DimensionType::from(Dimension::Static(0)).into());

        assert_eq!(
            context.tile_load(&source, [2], &[index], Some(-1i32)).unwrap_err(),
            ProgramError::Type(TypeError::invalid(format!(
                "kernel memory access requires a static referent shape but got `{dynamic}`",
            ))),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_rejects_varying_index_before_staging() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 0).with_varying_manual_axes(["m"]).unwrap();
        let index = ArrayType::scalar(DataType::I32);
        let varying = index.clone().with_sharding(sharding).unwrap();
        let context = TestContext::new();
        let source =
            context.input(ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [4, 4]))));
        let indices = [context.input(index.into()), context.input(varying.into())];

        let error = context.tile_load(&source, [2, 2], &indices, Some(-1i32)).unwrap_err();
        let ProgramError::Type(error) = error else { panic!("expected a type error") };
        assert!(matches!(error.downcast_custom::<DimensionError>(), Some(DimensionError::VaryingScalar { .. })));
        assert_eq!(
            error.to_string(),
            "a dimension of type `dimension<tile_index_1 ∈ [0, 3)>` cannot be created from a scalar that varies along \
             manual mesh axis `m`, because a dimension must be the same on every device",
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_tile_load_rejects_sharded_axis_before_staging() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let vector = ArrayType::new_static(DataType::I32, [4]).with_sharding(sharding).unwrap();
        let context = TestContext::new();
        let source = context.input(ReferenceType::new(vector).into());
        let index = context.input(ArrayType::scalar(DataType::I32).into());

        assert_eq!(
            context.tile_load(&source, [2], &[index], Some(-1i32)).unwrap_err(),
            ProgramError::Type(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` with masked boundary policy cannot shard non-empty tile axis 0 over \
                 explicit mesh axes of size 2",
            ))),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_tile_load_without_padding() {
        // Five elements have two complete tiles. The type of the converted index proves that the tile is complete, so
        // only the conversion needs a check.
        let program = indexed_tile_load(5, ArrayType::scalar(DataType::I32), None);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[5]>, %1:i32[] .
                let %2:dimension<tile_index_0 ∈ [0, 2)> = dimension_from_scalar [bounds=[0, 2)] %1
                    %3:dimension<2> = const 2
                    %4:dimension<tile_index_0 * 2 ∈ [0, 3)> = dimension_mul %2 %3
                    %5:i32[] = const 0
                    %6:i32[2] = tile_load [block_shape=[2], boundary=InBounds] %0 %4 %5
                in (%6)"
            },
        );

        for index in [
            Array::scalar(1i8).unwrap(),
            Array::scalar(1i32).unwrap(),
            Array::scalar(1i64).unwrap(),
            Array::scalar(1u8).unwrap(),
            Array::scalar(1u32).unwrap(),
            Array::scalar(1u64).unwrap(),
        ] {
            let program = indexed_tile_load(5, index.r#type().into_owned(), None);
            assert_eq!(
                load_indexed_tile(&program, vec![3, 5, 7, 9, 11], index),
                Ok(vec![TestValue::Array(Array::vector(vec![7i32, 9]).unwrap())]),
            );
        }

        // The last partial tile is invalid, as are negative indices and values beyond the source.
        for (index, value) in [
            (Array::scalar(-1i8).unwrap(), i128::from(-1i8)),
            (Array::scalar(2i32).unwrap(), 2),
            (Array::scalar(i64::MIN).unwrap(), i128::from(i64::MIN)),
            (Array::scalar(u8::MAX).unwrap(), i128::from(u8::MAX)),
            (Array::scalar(2u32).unwrap(), 2),
            (Array::scalar(u64::MAX).unwrap(), i128::from(u64::MAX)),
        ] {
            let program = indexed_tile_load(5, index.r#type().into_owned(), None);
            assert_eq!(
                load_indexed_tile(&program, vec![3, 5, 7, 9, 11], index),
                Err(ProgramError::custom(DimensionError::RequirementViolation {
                    message: format!(
                        "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `tile_index_0` = {value} is \
                         outside its declared bounds [0, 2)",
                    ),
                })),
            );
        }

        // Every `u8` value is the index of one of 256 complete tiles.
        let program = indexed_tile_load(512, ArrayType::scalar(DataType::U8), None);
        assert_eq!(program.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
    }

    #[test]
    fn test_kernel_context_extension_tile_load_without_padding_dimension_index() {
        // The bounds of the first index admit only the two complete tiles. Those of the second one also admit others.
        let bounds = DimensionBounds::non_negative(Some(2)).unwrap();
        let program = indexed_tile_load(5, DimensionType::new("i", bounds), None);
        assert_eq!(program.effects().classes(), EffectClasses::single(EffectClass::OrderedState));

        let index = DimensionType::new("i", DimensionBounds::non_negative(Some(9)).unwrap());
        let program = indexed_tile_load(5, index.clone(), None);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[5]>, %1:dimension<i ∈ [0, 9)> .
                let %2:i64[] = dimension_to_scalar %1
                    %3:dimension<tile_index_0 ∈ [0, 2)> = dimension_from_scalar [bounds=[0, 2)] %2
                    %4:dimension<2> = const 2
                    %5:dimension<tile_index_0 * 2 ∈ [0, 3)> = dimension_mul %3 %4
                    %6:i32[] = const 0
                    %7:i32[2] = tile_load [block_shape=[2], boundary=InBounds] %0 %5 %6
                in (%7)"
            },
        );

        let source = Array::vector(vec![3i32, 5, 7, 9, 11]).unwrap();
        let load = |extent| {
            program.interpret(vec![
                TestValue::Reference(ArrayReference::new(source.clone())),
                TestValue::Dimension(DimensionValue::new(index.clone(), extent).unwrap()),
            ])
        };
        assert_eq!(load(1), Ok(vec![TestValue::Array(Array::vector(vec![7i32, 9]).unwrap())]));
        assert_eq!(
            load(2),
            Err(ProgramError::custom(DimensionError::RequirementViolation {
                message: format!(
                    "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `tile_index_0` = 2 is outside \
                     its declared bounds [0, 2)",
                ),
            })),
        );
    }

    #[test]
    fn test_kernel_context_extension_tile_load_without_padding_rejects_incomplete_tiles_before_staging() {
        let context = TestContext::new();
        let source = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [4, 3])).into());
        let scalar = context.input(ArrayType::scalar(DataType::I32).into());
        let constant = context.input(DimensionType::from(Dimension::Static(2)).into());
        let bounds = DimensionBounds::new(2, Some(9)).unwrap();
        let ranged = context.input(DimensionType::new("i", bounds).into());

        for (block_shape, index, message) in [
            (
                [2, 4],
                &scalar,
                "kernel tile load without padding requires a complete tile of extent 4 along axis 1 of extent 3",
            ),
            (
                [0, 3],
                &scalar,
                "kernel tile load without padding requires a complete tile of extent 0 along axis 0 of extent 4",
            ),
            (
                [2, 3],
                &constant,
                "kernel tile index of type `dimension<2>` cannot select one of the 2 complete tiles along axis 0",
            ),
            (
                [2, 3],
                &ranged,
                "kernel tile index of type `dimension<i ∈ [2, 9)>` cannot select one of the 2 complete tiles along \
                 axis 0",
            ),
        ] {
            assert_eq!(
                context.tile_load(&source, block_shape, &[index.clone(), scalar.clone()], None::<i32>).unwrap_err(),
                ProgramError::Type(TypeError::invalid(message)),
            );
        }
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_tile_store() {
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let view = inputs[0].slice_ranges(&[Some(1..4)])?;
                context.tile_store(&view, [2], std::slice::from_ref(&inputs[1]), &inputs[2])?;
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
                in ()"},
        );

        // The first tile fills two elements of the slice. The second writes only its one remaining element.
        let target = ArrayReference::new(Array::vector(vec![10i32, 20, 30, 40, 50]).unwrap());
        let reference = TestValue::Reference(target.clone());
        let first = TestValue::Array(Array::vector(vec![77i32, 88]).unwrap());
        let second = TestValue::Array(Array::vector(vec![90i32, 99]).unwrap());
        let zero = TestValue::Array(Array::scalar(0i64).unwrap());
        let one = TestValue::Array(Array::scalar(1i64).unwrap());

        assert_eq!(program.interpret(vec![reference.clone(), zero, first]), Ok(vec![]));
        assert_eq!(target.read(), Ok(Array::vector(vec![10i32, 77, 88, 40, 50]).unwrap()));
        assert_eq!(program.interpret(vec![reference.clone(), one, second]), Ok(vec![]));

        let expected = Ok(Array::vector(vec![10i32, 77, 88, 90, 50]).unwrap());
        assert_eq!(target.read(), expected);

        // A tile beyond the view writes nothing. A negative index fails before modifying the destination.
        let ignored = TestValue::Array(Array::vector(vec![55i32, 66]).unwrap());
        let beyond = TestValue::Array(Array::scalar(i64::MAX).unwrap());
        assert_eq!(program.interpret(vec![reference.clone(), beyond, ignored.clone()]), Ok(vec![]));
        assert_eq!(target.read(), expected);

        let negative = TestValue::Array(Array::scalar(-1i64).unwrap());
        assert_eq!(
            program.interpret(vec![reference, negative, ignored]),
            Err(ProgramError::custom(DimensionError::RequirementViolation {
                message: format!(
                    "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `tile_index_0` = -1 is outside \
                     its declared bounds [0, 3)",
                ),
            })),
        );
        assert_eq!(target.read(), expected);
    }

    #[test]
    fn test_kernel_context_extension_tile_store_rejects_mismatched_rank() {
        let context = TestContext::new();
        let vector = ArrayType::new_static(DataType::I32, [5]);
        let destination = context.input(ReferenceType::new(vector).into());
        let scalar = context.input(ArrayType::scalar(DataType::I32).into());
        let tile = context.input(ArrayType::new_static(DataType::I32, [2]).into());

        let expected = Err(ProgramError::Type(TypeError::invalid(
            "kernel tile indices and block shape must match the destination rank",
        )));
        assert_eq!(context.tile_store(&destination, [2], &[], &tile), expected);
        assert_eq!(context.tile_store(&destination, [], &[], &scalar), expected);
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_tile_store_rejects_invalid_shape_before_staging() {
        let context = TestContext::new();
        let target =
            context.input(ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [4]))));
        let index = context.input(ArrayType::scalar(DataType::I32).into());
        let tile = context.input(ArrayType::new_static(DataType::I32, [3]).into());

        assert_eq!(
            context.tile_store(&target, [2], &[index], &tile),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` tile value shape `[3]` must match block shape `[2]`",
            )))),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_tile_atomic_accumulate() {
        let context = TestEagerContext::new();
        let target = ArrayReference::new(Array::vector(vec![2i32, 3, 4, 5, 6]).unwrap());
        let reference = TestValue::Reference(target.clone());
        let view = reference.slice_ranges(&[Some(1..4)]).unwrap();
        let value = TestValue::Array(Array::vector(vec![10i32, 20]).unwrap());
        let index = TestValue::Array(Array::scalar(1u32).unwrap());
        let beyond = TestValue::Array(Array::scalar(u32::MAX).unwrap());

        // Only the first element of the second tile lies in the slice. A tile beyond the slice contributes nothing.
        context.tile_atomic_accumulate(&view, [2], &[index], &value).unwrap();
        context.tile_atomic_accumulate(&view, [2], &[beyond], &value).unwrap();
        assert_eq!(target.read(), Ok(Array::vector(vec![2i32, 3, 4, 15, 6]).unwrap()));
    }

    #[test]
    fn test_kernel_context_extension_async_copy() {
        let operation = copy_call(ArrayType::new_static(DataType::I32, [2]));
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let token = context.async_copy(&references[0], &references[1])?;
            context.wait(&token)
        })
        .unwrap();

        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:ref<i32[2]> .
                let %2:ref<token[]> = async_copy %0 %1
                    () = wait %2
                in ()"
            },
        );

        let input = Array::vector(vec![17i32, 29]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_context_extension_async_copy_dynamic_views() {
        // The source and destination bind different rows. Only the selected row of the destination is overwritten.
        let matrix = ArrayType::new_static(DataType::I32, [2, 2]);
        let operation = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![
                (matrix.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (matrix, KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let one = context.lift(TestValue::Array(Array::scalar(1i32)?))?;
            let zero = context.lift(TestValue::Array(Array::scalar(0i32)?))?;
            let source = ReferenceView::new(references[0].clone())?.dynamic_index(0, &one)?;
            let destination = ReferenceView::new(references[1].clone())?.dynamic_index(0, &zero)?;
            let token = context.async_copy(&source, &destination)?;
            context.wait(&token)
        })
        .unwrap();

        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[2, 2]>, %1:ref<i32[2, 2]> .
                let %2:i32[] = const 1
                    %3:i32[] = const 0
                    %4:ref<token[]> = async_copy [
                        source_transforms=[index(axis=0, index=dynamic)],
                        destination_transforms=[index(axis=0, index=dynamic)],
                    ] %0 %1 %2 %3
                    () = wait %4
                in ()"
            },
        );

        let source = Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap();
        let destination = Array::matrix(2, 2, vec![5i32, 6, 7, 8]).unwrap();
        let expected = Array::matrix(2, 2, vec![3i32, 4, 7, 8]).unwrap();
        assert_eq!(definition.interpret(vec![source, destination], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_context_extension_wait() {
        // Waiting makes the scratch buffer readable before the kernel returns.
        let call = copy_call(ArrayType::scalar(DataType::I32));
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<i32>([], 4)?;
            let token = context.async_copy(&references[0], &scratch)?;
            context.wait(&token)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();

        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]>, %1:ref<i32[]> .
                let %2:ref<i32[]> = scratch [alignment=4]
                    %3:ref<token[]> = async_copy %0 %2
                    () = wait %3
                    %4:i32[] = reference_read %2
                    () = reference_write %1 %4
                in ()"
            },
        );

        let input = Array::scalar(23i32).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_context_extension_wait_rejects_non_token_reference() {
        let context = TestContext::new();
        let reference = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [2])).into());
        assert_eq!(
            context.wait(&reference),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{WAIT_OPERATION_NAME}` input type `ref<i32[2]>` must be `ref<token[]>`",
            )))),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_context_extension_masked_load() {
        // The second element is masked off explicitly. The final two lie beyond the input array.
        let input = Array::vector(vec![1i32, 2]).unwrap();
        let expected = Array::vector(vec![1i32, 7, 7, 7]).unwrap();
        let definition = masked_load_definition(7i32).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![expected.clone()]));

        // Both a narrower array element and an unsuffixed literal convert to the referent element type.
        let narrow = masked_load_definition(7i8).unwrap();
        assert_eq!(narrow.interpret(vec![input.clone()], 1), Ok(vec![expected.clone()]));

        let literal = masked_load_definition(ScalarLiteral::Integer("7")).unwrap();
        assert_eq!(literal.interpret(vec![input], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_context_extension_masked_load_placement() {
        // The fill keeps the exact bits of a NaN payload and the memory placement and layout of the referent.
        let r#type = ArrayType::new_static(DataType::F32, [3])
            .with_memory(Memory::Host { pinned: true })
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])));
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let mask_type =
                    ArrayType::new_static(DataType::Boolean, [3]).with_memory(Memory::Host { pinned: true });
                let mask = context.lift(TestValue::Array(Array::from_elements(mask_type, &[true, false, true])?))?;
                Ok(vec![context.masked_load(&inputs[0], &mask, f32::from_bits(0x7fc00001))?])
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
        let outputs = program.interpret(vec![TestValue::Reference(ArrayReference::new(source))]).unwrap();
        let [TestValue::Array(output)] = outputs.as_slice() else { panic!("expected one array output") };
        assert_eq!(output.r#type().as_ref(), &r#type);
        assert_eq!(
            output.elements::<f32>().unwrap().iter().map(|element| element.to_bits()).collect::<Vec<_>>(),
            vec![1f32.to_bits(), 0x7fc00001, 3f32.to_bits()],
        );
    }

    #[test]
    fn test_kernel_context_extension_masked_load_empty_window() {
        let program = trace_masked_load([0, 3]);
        let empty = Array::matrix(0, 3, Vec::<i32>::new()).unwrap();
        let empty_mask = Array::matrix(0, 3, Vec::<bool>::new()).unwrap();

        assert_eq!(
            program.interpret(vec![
                TestValue::Reference(ArrayReference::new(empty.clone())),
                TestValue::Array(empty_mask),
            ]),
            Ok(vec![TestValue::Array(empty)]),
        );
    }

    #[test]
    fn test_kernel_context_extension_masked_load_large_windows() {
        for shape in LARGE_WINDOW_SHAPES {
            let program = trace_masked_load(shape);
            assert_eq!(
                program.to_string(),
                formatdoc! {"
                    lambda %0:ref<i32{shape:?}>, %1:bool{shape:?} .
                    let %2:i32[] = constant [value=-2]
                        %3:i32{shape:?} = broadcast [output_type=i32{shape:?}, output_axes=[]] %2
                        %4:i32{shape:?} = masked_load %0 %1 %3
                    in (%4)"
                },
            );
        }
    }

    #[test]
    fn test_kernel_context_extension_masked_load_rejects_out_of_range_fill() {
        assert_eq!(
            masked_load_definition(ScalarLiteral::Integer("3000000000")).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "kernel literal `3000000000` is out of range for the element data type `i32`",
            )))),
        );
    }

    #[test]
    fn test_kernel_context_extension_masked_load_or() {
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadOnly,
                    vector_window(2, BoundaryPolicy::Masked),
                ),
                (
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::WriteOnly,
                    vector_window(2, BoundaryPolicy::InBounds),
                ),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[0].context().masked_load_or(&references[0], -1i32)?)
        })
        .unwrap();

        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 2),
            Ok(vec![Array::vector(vec![1i32, 2, 3, -1]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_context_extension_masked_load_or_manual_variation() {
        // The fill scalar and its broadcast inherit the referent's manual variation.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1).with_varying_manual_axes(["m"]).unwrap();
        let referent = ArrayType::new_static(DataType::F32, [3]).with_sharding(sharding).unwrap();
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| Ok(vec![inputs[0].context().masked_load_or(&inputs[0], -1f32)?]),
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
    fn test_kernel_context_extension_masked_load_or_empty_window() {
        let program = trace_masked_load_or([0, 3]);
        let empty = Array::matrix(0, 3, Vec::<i32>::new()).unwrap();
        assert_eq!(
            program.interpret(vec![TestValue::Reference(ArrayReference::new(empty.clone()))]),
            Ok(vec![TestValue::Array(empty)]),
        );
    }

    #[test]
    fn test_kernel_context_extension_masked_load_or_large_windows() {
        for shape in LARGE_WINDOW_SHAPES {
            let program = trace_masked_load_or(shape);
            assert_eq!(
                program.to_string(),
                formatdoc! {"
                    lambda %0:ref<i32{shape:?}> .
                    let %1:bool[] = constant [value=true]
                        %2:bool{shape:?} = broadcast [output_type=bool{shape:?}, output_axes=[]] %1
                        %3:i32[] = constant [value=-1]
                        %4:i32{shape:?} = broadcast [output_type=i32{shape:?}, output_axes=[]] %3
                        %5:i32{shape:?} = masked_load %0 %2 %4
                    in (%5)"
                },
            );
        }
    }

    #[test]
    fn test_kernel_context_extension_masked_load_or_rejects_non_reference() {
        let value = TestValue::Array(Array::vector(vec![1i32, 2]).unwrap());
        assert_eq!(
            TestEagerContext::new().masked_load_or(&value, -1i32),
            Err(ProgramError::Type(TypeError::invalid("kernel memory access requires a reference but got `i32[2]`"))),
        );
    }

    #[test]
    fn test_kernel_context_extension_masked_load_or_rejects_unreduced_referent() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1).with_unreduced_axes(["m"]).unwrap();
        let referent = ArrayType::new_static(DataType::F32, [3]).with_sharding(sharding).unwrap();
        let context = TestContext::new();
        let reference = context.input(ReferenceType::new(referent.clone()).into());

        assert_eq!(
            context.masked_load_or(&reference, 0f32).unwrap_err(),
            ProgramError::Type(TypeError::invalid(format!(
                "cannot stage a scalar constant for unreduced array type `{referent}`",
            ))),
        );
    }

    #[test]
    fn test_kernel_context_extension_masked_store() {
        // A store under the validity mask of its own window initializes the masked write-only output.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::WriteOnly,
                vector_window(2, BoundaryPolicy::Masked),
            )],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(TestValue::Array(Array::vector(vec![5i32, 7])?))?;
            let mask = context.window_mask(&references[0])?;
            context.masked_store(&references[0], &value, &mask)
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));
    }

    #[test]
    fn test_kernel_context_extension_masked_store_dynamic_view() {
        // The explicit mask applies within the selected row. Neither the other row nor the masked element changes.
        let target = ArrayReference::new(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap());
        let matrix = ReferenceView::new(TestValue::Reference(target.clone())).unwrap();
        let row = matrix.dynamic_index(0, &TestValue::Array(Array::scalar(1i32).unwrap())).unwrap();
        let value = TestValue::Array(Array::vector(vec![7i32, 8, 9]).unwrap());
        let mask = TestValue::Array(Array::vector(vec![true, false, true]).unwrap());
        assert_eq!(TestEagerContext::new().masked_store(&row, &value, &mask), Ok(()));
        assert_eq!(target.read(), Ok(Array::matrix(2, 3, vec![1i32, 2, 3, 7, 5, 9]).unwrap()));
    }

    #[test]
    fn test_kernel_context_extension_masked_swap() {
        // The full output exposes the fill for both explicitly masked elements and elements beyond the input.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [5]),
                    KernelParameterAccess::ReadWrite,
                    vector_window(4, BoundaryPolicy::Masked),
                ),
                (
                    ArrayType::new_static(DataType::I32, [8]),
                    KernelParameterAccess::WriteOnly,
                    vector_window(4, BoundaryPolicy::InBounds),
                ),
            ],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(TestValue::Array(Array::vector(vec![true, false, true, true])?))?;
            let replacement = context.lift(TestValue::Array(Array::vector(vec![9i32, 10, 11, 12])?))?;
            let old = context.masked_swap(&references[0], &replacement, &mask, -1i32)?;
            references[1].write(&old)
        })
        .unwrap();

        let input = Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap();
        let updated = Array::vector(vec![9i32, 2, 11, 12, 9]).unwrap();
        let previous = Array::vector(vec![1i32, -1, 3, 4, 5, -1, -1, -1]).unwrap();
        assert_eq!(definition.interpret(vec![input], 2), Ok(vec![updated, previous]));
    }

    #[test]
    fn test_kernel_context_extension_masked_swap_manual_variation() {
        // The fill scalar and its broadcast must vary along the same manual axis as the replacement.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1).with_varying_manual_axes(["m"]).unwrap();
        let referent = ArrayType::new_static(DataType::F32, [3]).with_sharding(sharding.clone()).unwrap();
        let mask = ArrayType::new_static(DataType::Boolean, [3]).with_sharding(sharding).unwrap();
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| Ok(vec![inputs[0].context().masked_swap(&inputs[0], &inputs[1], &inputs[2], -2f32)?]),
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
    fn test_kernel_context_extension_masked_swap_empty_window() {
        let program = trace_masked_swap([0, 3]);
        let empty = Array::matrix(0, 3, Vec::<i32>::new()).unwrap();
        let empty_mask = Array::matrix(0, 3, Vec::<bool>::new()).unwrap();

        assert_eq!(
            program.interpret(vec![
                TestValue::Reference(ArrayReference::new(empty.clone())),
                TestValue::Array(empty.clone()),
                TestValue::Array(empty_mask),
            ]),
            Ok(vec![TestValue::Array(empty)]),
        );
    }

    #[test]
    fn test_kernel_context_extension_masked_swap_large_windows() {
        for shape in LARGE_WINDOW_SHAPES {
            let program = trace_masked_swap(shape);
            assert_eq!(
                program.to_string(),
                formatdoc! {"
                    lambda %0:ref<i32{shape:?}>, %1:i32{shape:?}, %2:bool{shape:?} .
                    let %3:i32[] = constant [value=-3]
                        %4:i32{shape:?} = broadcast [output_type=i32{shape:?}, output_axes=[]] %3
                        %5:i32{shape:?} = masked_swap %0 %1 %2 %4
                    in (%5)"
                },
            );
        }
    }

    #[test]
    fn test_kernel_context_extension_masked_atomic_accumulate() {
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let view = inputs[0].slice_ranges(&[Some(1..4)])?;
                context.masked_atomic_accumulate(&view, &inputs[1], &inputs[2])?;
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
                TestValue::Reference(target.clone()),
                TestValue::Array(Array::vector(vec![10i32, 20, 30]).unwrap()),
                TestValue::Array(Array::vector(vec![true, false, true]).unwrap()),
            ]),
            Ok(vec![]),
        );
        assert_eq!(target.read(), Ok(Array::vector(vec![1i32, 12, 3, 34, 5]).unwrap()));
    }

    #[test]
    fn test_kernel_context_extension_window_mask() {
        // The input window of the second grid point has one valid element, and every output window is in bounds.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadOnly,
                    vector_window(2, BoundaryPolicy::Masked),
                ),
                (
                    ArrayType::new_static(DataType::Boolean, [4]),
                    KernelParameterAccess::WriteOnly,
                    vector_window(2, BoundaryPolicy::InBounds),
                ),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[0].context().window_mask(&references[0])?)
        })
        .unwrap();

        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 2),
            Ok(vec![Array::vector(vec![true, true, true, false]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_context_extension_accumulate() {
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(3)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::ReadWrite,
                vector_window(1, BoundaryPolicy::InBounds),
            )],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            context.accumulate(&references[0], &context.full::<i32>([1], 10)?, BoundaryPolicy::InBounds)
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
    fn test_kernel_context_extension_accumulate_masked() {
        // The edge window of the second grid point loads, adds, and publishes only its one valid element.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::ReadWrite,
                vector_window(2, BoundaryPolicy::Masked),
            )],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            context.accumulate(&references[0], &context.full::<i32>([2], 10)?, BoundaryPolicy::Masked)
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
    fn test_kernel_context_extension_accumulate_masked_empty_window() {
        let program = trace_masked_accumulation([0, 3]);
        let empty = Array::matrix(0, 3, Vec::<i32>::new()).unwrap();
        let target = ArrayReference::new(empty.clone());
        assert_eq!(
            program.interpret(vec![TestValue::Reference(target.clone()), TestValue::Array(empty.clone())]),
            Ok(vec![]),
        );
        assert_eq!(target.read(), Ok(empty));
    }

    #[test]
    fn test_kernel_context_extension_accumulate_masked_large_windows() {
        for shape in LARGE_WINDOW_SHAPES {
            let program = trace_masked_accumulation(shape);
            assert_eq!(
                program.to_string(),
                formatdoc! {"
                    lambda %0:ref<i32{shape:?}>, %1:i32{shape:?} .
                    let %2:bool[] = constant [value=true]
                        %3:bool{shape:?} = broadcast [output_type=bool{shape:?}, output_axes=[]] %2
                        %4:i32{shape:?} = zero [type=i32{shape:?}]
                        %5:i32{shape:?} = masked_load %0 %3 %4
                        %6:i32{shape:?} = add %5 %1
                        () = masked_store %0 %6 %3
                    in ()"
                },
            );
        }
    }

    #[test]
    fn test_kernel_context_extension_accumulate_manual_variation() {
        // Both accumulation paths use `parallel_vary` to match the referent's manual variation. An unplaced value must
        // first be broadcast onto the mesh.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["m"]).unwrap();
        let invariant = Sharding::replicated(mesh, 1);
        let referent = ArrayType::new_static(DataType::F32, [3]).with_sharding(varying).unwrap();
        let invariant_value = ArrayType::new_static(DataType::F32, [3]).with_sharding(invariant).unwrap();
        let unplaced_value = ArrayType::new_static(DataType::F32, [3]);
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                context.accumulate(&inputs[0], &inputs[1], BoundaryPolicy::Masked)?;
                context.accumulate(&inputs[0], &inputs[2], BoundaryPolicy::Masked)?;
                context.accumulate(&inputs[0], &inputs[1], BoundaryPolicy::InBounds)?;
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
    fn test_kernel_context_extension_accumulate_broadcasting() {
        // Scalars and singleton vectors broadcast across each window. A narrower scalar also promotes to `i32`.
        for value in [Array::scalar(10i32).unwrap(), Array::vector(vec![10i32]).unwrap(), Array::scalar(10i8).unwrap()]
        {
            let in_bounds = accumulation_definition(BoundaryPolicy::InBounds, value.clone()).unwrap();
            let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
            assert_eq!(in_bounds.interpret(vec![input], 2), Ok(vec![Array::vector(vec![11i32, 12, 13, 14]).unwrap()]));

            let masked = accumulation_definition(BoundaryPolicy::Masked, value).unwrap();
            let input = Array::vector(vec![1i32, 2, 3]).unwrap();
            assert_eq!(masked.interpret(vec![input], 2), Ok(vec![Array::vector(vec![11i32, 12, 13]).unwrap()]));
        }
    }

    #[test]
    fn test_kernel_context_extension_accumulate_dynamic_view() {
        // A negative index selects the final row. The following slice must keep that binding for both the masked load
        // and store, and for the in-bounds update.
        let context = TestEagerContext::new();
        let row = TestValue::Array(Array::scalar(-1i32).unwrap());
        let value = TestValue::Array(Array::scalar(10i8).unwrap());

        for boundary in [BoundaryPolicy::InBounds, BoundaryPolicy::Masked] {
            let target = ArrayReference::new(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap());
            let matrix = ReferenceView::new(TestValue::Reference(target.clone())).unwrap();
            let selected = matrix.dynamic_index(0, &row).unwrap();
            let view = selected.slice_ranges(&[Some(1..3)]).unwrap();
            assert_eq!(context.accumulate(&view, &value, boundary), Ok(()));
            assert_eq!(target.read(), Ok(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 15, 16]).unwrap()));
        }
    }

    #[test]
    fn test_kernel_context_extension_accumulate_rejects_incompatible_sum() {
        // The operation that writes the result enforces the referent's element type and rank.
        assert_eq!(
            accumulation_definition(BoundaryPolicy::InBounds, Array::scalar(10i64).unwrap()).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
                "`{REFERENCE_ADD_UPDATE_OPERATION_NAME}` addition output type `i64[2]` must exactly match reference \
                 referent type `i32[2]`",
            ))))),
        );
        assert_eq!(
            accumulation_definition(BoundaryPolicy::Masked, Array::scalar(10i64).unwrap()).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "masked memory input `1` type `i64[2]` must exactly match referent type `i32[2]`",
            )))),
        );
        assert_eq!(
            accumulation_definition(BoundaryPolicy::InBounds, Array::matrix(1, 2, vec![10i32, 20]).unwrap())
                .map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
                "`{REFERENCE_ADD_UPDATE_OPERATION_NAME}` addition output type `i32[1, 2]` must exactly match \
                 reference referent type `i32[2]`",
            ))))),
        );
        assert_eq!(
            accumulation_definition(BoundaryPolicy::Masked, Array::matrix(1, 2, vec![10i32, 20]).unwrap()).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "masked memory input `1` type `i32[1, 2]` must exactly match referent type `i32[2]`",
            )))),
        );
    }

    #[test]
    fn test_kernel_statement_result_discard() {
        let context = TestContext::new();
        let array = ArrayType::scalar(DataType::I32);
        let value = context.input(ArrayIrType::Array(array.clone()));
        let result = kernel_input(&context, value.clone()).unwrap();
        assert_eq!(().discard(&context), Ok(()));
        assert_eq!(result.clone().discard(&context), Ok(()));
        assert_eq!(result.discard(&TestContext::new()), Err(ProgramError::MismatchedProgramBuilders));

        let forged = ProjectedValue::new(value, ArrayType::scalar(DataType::F32));
        assert_eq!(
            forged.discard(&context),
            Err(ProgramError::Type(TypeError::invalid("kernel helper result type does not match its staged value"))),
        );

        let invalid = Tracer::new(context.clone(), TracerState::Poison, ArrayIrType::Array(array.clone()));
        assert_eq!(ProjectedValue::new(invalid, array).discard(&context), Err(ProgramError::PoisonedValue));

        let dimension = context.input(ArrayIrType::Dimension(DimensionType::new("i", DimensionBounds::unbounded())));
        let dimension = kernel_dimension_input(&context, dimension).unwrap();
        assert_eq!(dimension.clone().discard(&context), Ok(()));
        assert_eq!(dimension.discard(&TestContext::new()), Err(ProgramError::MismatchedProgramBuilders));
    }

    #[test]
    fn test_kernel_signature_new() {
        let definition = copy_definition();
        let input = ArrayType::new_static(DataType::I32, [2]);
        let signature = KernelSignature::new(&definition, &[&input]).unwrap();
        assert_eq!(signature.inputs.as_ref(), definition.operation().input_types());
        assert_eq!(signature.outputs.as_ref(), definition.operation().output_types());
        assert_eq!(
            KernelSignature::new(&definition, &[]).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid("`kernel_call` input types do not match its logical signature"))),
        );
    }

    #[test]
    fn test_kernel_signature_contract() {
        let input = ArrayType::new_static(DataType::I32, [2]);
        let definition = copy_definition();
        let signature = KernelSignature::new(&definition, &[&input]).unwrap();
        let contract = signature.contract("copy", 2, KernelEnvironment::Interpreter, KernelNumerics::Exact).unwrap();

        assert_eq!(contract.input_types(), std::slice::from_ref(&input));
        assert_eq!(contract.output_types(), &[input]);
        assert_eq!(contract.validate_kernel(&definition.verify().unwrap()), Ok(()));
        assert_eq!(
            signature.contract("", 2, KernelEnvironment::Interpreter, KernelNumerics::Exact),
            Err(KernelContractError::Invalid { message: "empty computation name" }),
        );
    }

    #[test]
    fn test_kernel_signature_bind() {
        let input = Array::vector(vec![3i32, 7]).unwrap();
        let signature = KernelSignature::new(&copy_definition(), &[&input.r#type()]).unwrap();
        let inputs = [("x", &input)];
        let check = signature.bind(&inputs, |[output]| output).unwrap();

        assert_eq!(check(vec![input.clone()]), Ok(input.clone()));
        assert_eq!(
            signature.bind::<Array, 1, _>(&[], |[output]| output).map(|_| ()),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 })
        );
        assert_eq!(
            signature.bind(&[("x", &Array::scalar(3i32).unwrap())], |[output]| output).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel input `x` has type `i32[]` but the specialization requires `i32[2]`",
            )))
        );
        assert_eq!(
            signature.bind(&inputs, |[]| ()).map(|_| ()),
            Err(ProgramError::InvalidOutputCount { expected: 0, actual: 1 })
        );

        let check = signature.bind(&inputs, |[output]| output).unwrap();
        assert_eq!(check(vec![]), Err(ProgramError::InvalidOutputCount { expected: 1, actual: 0 }));

        let check = signature.bind(&inputs, |[output]| output).unwrap();
        drop(signature);
        assert_eq!(
            check(vec![Array::scalar(1i32).unwrap(), input]),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel callback output type does not match the kernel signature"
            ))),
        );
    }

    #[test]
    fn test_kernel_input() {
        let context = TestContext::new();
        let array = ArrayType::scalar(DataType::F32);
        let value = context.input(ArrayIrType::Array(array.clone()));
        assert_eq!(kernel_input(&context, value.clone()), Ok(ProjectedValue::new(value.clone(), array)));
        assert_eq!(kernel_input(&TestContext::new(), value), Err(ProgramError::MismatchedProgramBuilders));

        let dimension = context.input(ArrayIrType::Dimension(DimensionType::new("i", DimensionBounds::unbounded())));
        assert_eq!(
            kernel_input(&context, dimension),
            Err(ProgramError::Type(TypeError::invalid("expected array type but got dimension type"))),
        );
    }

    #[test]
    fn test_kernel_dimension_input() {
        let context = TestContext::new();
        let dimension = DimensionType::new("i", DimensionBounds::unbounded());
        let value = context.input(ArrayIrType::Dimension(dimension.clone()));
        assert_eq!(kernel_dimension_input(&context, value.clone()), Ok(ProjectedValue::new(value.clone(), dimension)));
        assert_eq!(kernel_dimension_input(&TestContext::new(), value), Err(ProgramError::MismatchedProgramBuilders));

        let array = context.input(ArrayIrType::Array(ArrayType::scalar(DataType::I32)));
        assert_eq!(
            kernel_dimension_input(&context, array),
            Err(ProgramError::Type(TypeError::invalid("expected dimension type but got array type"))),
        );
    }

    #[test]
    fn test_kernel_output() {
        let context = TestContext::new();
        let array = ArrayType::scalar(DataType::I32);
        let value = context.input(ArrayIrType::Array(array.clone()));
        let projected = kernel_input(&context, value.clone()).unwrap();
        assert_eq!(kernel_output(&context, projected), Ok(value.clone()));

        let forged = ProjectedValue::new(value, ArrayType::scalar(DataType::F32));
        assert_eq!(
            kernel_output(&context, forged),
            Err(ProgramError::Type(TypeError::invalid("kernel helper result type does not match its staged value"))),
        );

        let dimension = context.input(ArrayIrType::Dimension(DimensionType::new("i", DimensionBounds::unbounded())));
        let projected = kernel_dimension_input(&context, dimension.clone()).unwrap();
        assert_eq!(kernel_output(&context, projected), Ok(dimension));
    }

    #[test]
    fn test_kernel_static_output() {
        let context = TestContext::new();
        let array = context.input(ArrayType::scalar(DataType::F32).into());
        let dimension = context.input(DimensionType::new("i", DimensionBounds::unbounded()).into());

        assert_eq!(kernel_static_output(&context, array.clone()), Ok(array));
        assert_eq!(kernel_static_output(&context, dimension.clone()), Ok(dimension.clone()));
        assert_eq!(kernel_static_output(&TestContext::new(), dimension), Err(ProgramError::MismatchedProgramBuilders));

        let reference = context.input(ReferenceType::new(ArrayType::scalar(DataType::F32)).into());
        assert_eq!(
            kernel_static_output(&context, reference),
            Err(ProgramError::Type(TypeError::invalid(
                "only staged arrays and dimensions can leave a specialized branch or unrolled iteration",
            ))),
        );
    }

    #[test]
    fn test_kernel_unroll_iteration() {
        let outside = Err(ProgramError::Type(TypeError::invalid("unrolling requires a kernel definition")));
        assert_eq!(kernel_unroll_iteration(), outside);

        with_kernel_unroll_budget(|| {
            for _ in 0..1024 {
                kernel_unroll_iteration().unwrap();
            }
            let exhausted = Err(ProgramError::Type(TypeError::invalid(
                "kernel definition exceeds the limit of `1024` unrolled iterations",
            )));

            assert_eq!(kernel_unroll_iteration(), exhausted);
            assert_eq!(with_kernel_unroll_budget(kernel_unroll_iteration), Ok(()));
            assert_eq!(kernel_unroll_iteration(), exhausted);
        });
        assert_eq!(kernel_unroll_iteration(), outside);
    }

    #[test]
    fn test_with_kernel_unroll_budget() {
        with_kernel_unroll_budget(|| {
            kernel_unroll_iteration().unwrap();
            assert!(std::panic::catch_unwind(|| with_kernel_unroll_budget(|| panic!("trace failed"))).is_err());
            assert_eq!(UNROLL_BUDGET.get(), Some(1023));
        });
        assert_eq!(UNROLL_BUDGET.get(), None);
    }

    #[test]
    fn test_validate_kernel_tracer() {
        let context = TestContext::new();
        let value = context.input(ArrayIrType::Array(ArrayType::scalar(DataType::I32)));
        let check = |state| {
            let value = Tracer::new(context.clone(), state, ArrayIrType::Array(ArrayType::scalar(DataType::F32)));
            validate_kernel_tracer(&context, &value)
        };
        let id = AtomId::new(123);

        assert_eq!(check(TracerState::Poison), Err(ProgramError::PoisonedValue));
        assert_eq!(check(TracerState::Live(id)), Err(ProgramError::UnboundAtomId { id }));
        assert_eq!(
            check(TracerState::Live(value.atom_id().unwrap())),
            Err(ProgramError::Type(TypeError::invalid("kernel helper tracer type does not match its staged atom"))),
        );
    }
}
