//! Transforms of kernel definitions, which currently consist of batching.
//!
//! Kernel transforms preserve canonical regions, array metadata, and confined reference effects. Batching turns a
//! [`KernelDefinition`] that processes one item into one that processes a batch in a single launch. It adds a grid
//! axis and assigns disjoint windows of each mapped array to its coordinates.
//!
//! # Batching Model
//!
//! [`KernelDefinition::batched`] appends a parallel grid axis whose extent is the batch size, so each item has its
//! own `batch` coordinate. Every mapped parameter gains a batch axis in its full array type and block shape. Its
//! mapping selects a window of extent 1 at the batch coordinate along that axis. Every reference access and
//! [`WindowMaskOperation`](crate::memory::WindowMaskOperation) validity query of a mapped parameter receives a leading
//! static index into its window of extent 1, so the body reaches the original referents and window validity masks
//! through folded access paths, while attached [`ConditionOperation`](ryft_core::ConditionOperation) and
//! [`WhileOperation`](ryft_core::WhileOperation) regions widen any carried mapped reference inputs and outputs
//! recursively. Unmapped read-only parameters remain shared by all batch items, as do unmapped read-write parameters
//! that the body never mutates or accesses only through [`ryft_core::ReferenceAccessMode::AtomicAccumulate`].
//!
//! Parameter types are physical, so the batch dimension has no placement. The batched call accepts packed inputs
//! however their batch axes are placed (refer to [`KernelCallOperation`]). At the call boundary, a read-write result
//! has the type of its packed input. A write-only result has no placement unless an input varies along manual mesh
//! axes.
//!
//! Batching rejects the inputs for which this rewrite is not sound, with a [`KernelTransformError::Unsupported`]
//! that names the rejected contract.
//!
//!   - Every write-only parameter and every read-write parameter with a non-atomic mutation or mixed read and atomic
//!     access must be mapped, because concurrent batch items would otherwise race on one shared array.
//!   - A mapped reference may only be accessed through reference accesses, queried with a
//!     [`WindowMaskOperation`](crate::memory::WindowMaskOperation), or carried across
//!     [`ConditionOperation`](ryft_core::ConditionOperation) and [`WhileOperation`](ryft_core::WhileOperation)
//!     regions. Passing it into an unsupported non-access input or forwarding it through another aliased reference
//!     output is rejected.
//!   - Mapped parameters must not have explicit layouts, and scalar prefetched inputs must be specialized first.
//!   - [`KernelDefinition::batched_inputs`], which derives the batch axes from packed batched inputs, rejects dynamic
//!     batch extents, because the new grid axis requires a static extent. It also rejects a replicated input of a
//!     read-write parameter that the body mutates in any way, because every batch item must update its own copy of
//!     that input, which only an explicit sharing request through [`KernelDefinition::batched`] may waive.
//!
//! The batched call and body are rebuilt through their canonical constructors. [`KernelDefinition::batched`] and
//! [`KernelDefinition::batched_inputs`] qualify the result with a new [`VerifiedKernel`] proof. Their unverified
//! counterparts leave qualification to the caller so that staging can apply its usual [`validate_kernel_call`] policy.
//!
//! # Composition with Ordinary Batching
//!
//! [`KernelOperation`] implements [`BatchableOperation`], so a kernel call staged in an ordinary program batches
//! under the program transforms of `ryft-core`. The implementation rebuilds the complete definition from the call and
//! its attached body. A call with one or more inputs, all replicated, can run once for a known positive batch extent,
//! even a symbolic one. Otherwise the context must supply a static extent that agrees with every mapped input.
//! Zero-input calls also require a static extent. An empty batch adds a grid axis of extent zero, so the body
//! never executes.
//!
//! When forming a batch, [`prepare_batched_inputs`] broadcasts replicated inputs of mutated read-write parameters
//! along a leading batch axis so that each item updates its own copy. After binding the call in the parent context,
//! [`PreparedKernelBatch::finish_outputs`] propagates batch axis sharding to write-only outputs over the shared mesh.
//! Kernel-specific body operations can only be batched as part of their complete kernel call.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ryft_core::macros::check_count;
use ryft_core::{
    Array, ArrayBatchingPolicy, ArrayIrBatch, ArrayIrBatchingPolicy, ArrayIrOperation, ArrayIrType, ArrayIrValue,
    ArrayOperation, ArrayReferenceTransform, ArrayReferenceTransformIndex, ArrayType, Atom, BatchAxis,
    BatchableOperation, BatchingContext, BatchingDriver, BatchingError, Broadcast, BroadcastOperation, Context,
    DataType, Dimension, DimensionBounds, DimensionSize, DimensionType, DynamicArrayExtentBatchingPolicy,
    DynamicBroadcast, EagerContext, FlatProgram, InputRegionProvenance, LogicalMesh, MemberBatchableOperation,
    MeshAxisType, NamedAxes, Operation, ParallelVary, Placeholder, ProgramBuilder, ProgramError, ProjectedContext,
    ReferenceType, RegionId, RegionRef, ReshardOperation, Select, Sharding, ShardingDimension, StagingContext,
    StopGradient, TracingContext, Transpose, TypeError, Typed, TypedProgram, Value, ValueProjection, Zero,
    rewrite_reference_access_transforms, validated_reference_access_descriptors,
};
use thiserror::Error;

use crate::authoring::validate_kernel_call;
use crate::calls::{KernelCallOperation, KernelDefinition, KernelError, KernelParameter};
use crate::compilation::VerifiedKernel;
use crate::grids::{Grid, GridAxis};
use crate::initialization::KernelInitializationError;
use crate::mappings::BlockMapping;
use crate::operations::{KernelExtension, KernelOperation};
use crate::validation::KernelParameterAccess;

/// Error produced when a kernel transform cannot preserve the declared boundary or prove its rewritten accesses.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelTransformError {
    #[error(transparent)]
    Kernel(#[from] KernelError),

    #[error(transparent)]
    Initialization(#[from] KernelInitializationError),

    #[error(transparent)]
    Batching(#[from] BatchingError),

    #[error("kernel transform is unsupported: {message}")]
    Unsupported { message: String },
}

impl<Extension: KernelExtension> KernelDefinition<Extension> {
    /// Returns whether the body of this kernel mutates the read-write parameter that receives each kernel call input,
    /// in call input order, including `false` for every trailing scalar prefetched input.
    ///
    /// Under batching semantics every batch item updates its own copy of such an input, so batching rules give each
    /// replicated input marked here a leading batch axis (e.g., with a broadcast) whenever a batch is formed, before
    /// calling [`KernelDefinition::batched_inputs`], which rejects such inputs when they remain replicated. Read-only
    /// inputs and unmutated read-write inputs remain shared across batch items.
    pub fn mutated_inputs(&self) -> Vec<bool> {
        let call = self.operation();
        call.parameters()
            .iter()
            .enumerate()
            .filter(|(_, parameter)| parameter.access() != KernelParameterAccess::WriteOnly)
            .map(|(index, parameter)| {
                parameter.access() == KernelParameterAccess::ReadWrite
                    && self.references().parameter(index).unwrap().is_mutated()
            })
            .chain(std::iter::repeat_n(false, call.prefetch_types().len()))
            .collect()
    }

    /// Adds a parallel batch axis to the grid and canonical windows of extent 1 for mapped parameters. The body selects
    /// the original referents and window validity masks through folded access paths, widens carried mapped references
    /// across [`ConditionOperation`](ryft_core::ConditionOperation) and [`WhileOperation`](ryft_core::WhileOperation)
    /// regions, and executes once per original grid point per batch item. Read-only parameters can remain shared. A
    /// read-write parameter can remain shared only if the body never mutates it or accesses it exclusively through
    /// [`ryft_core::ReferenceAccessMode::AtomicAccumulate`]. Write-only parameters must be mapped.
    ///
    /// `axes` follows all parameters, including write-only outputs. Each mapped axis is inserted into the full array
    /// and block shape of its parameter. The full array type is batched with [`ArrayType::batched`], which preserves
    /// the data type and memory while clearing the layout. Parameter types are physical, so the batch dimension has no
    /// placement, and the batched call accepts packed inputs however their batch is placed. Explicit source layouts are
    /// rejected because restoring them on the selected referents is not justified. Scalar prefetched inputs must be
    /// specialized first (e.g., with [`KernelDefinition::specialize_prefetch`]). A new executable proof checks all
    /// transformed accesses.
    ///
    /// # Parameters
    ///
    ///   - `batch_size`: Static number of independent items. Zero produces an empty launch.
    ///   - `axes`: Position of the new batch axis in each mapped array, or `None` for a shared parameter.
    ///   - `maximum_programs`: Qualification budget of the batched definition, which bounds the grid points that
    ///     qualification enumerates and the first and later cases of carried axes that it analyzes.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTransformError::Unsupported`] when `axes` does not cover every parameter, when the call has
    /// scalar prefetched inputs, when a parameter that requires disjoint storage is unmapped, when a mapped parameter
    /// has an explicit layout, or when the body uses a mapped reference in an unsupported non-access position. Returns
    /// [`KernelTransformError::Batching`] when a mapped axis is out of bounds, [`KernelTransformError::Kernel`] when
    /// canonical construction rejects the batched call or body, and [`KernelTransformError::Initialization`] when the
    /// new executable proof rejects the transformed accesses.
    #[inline]
    pub fn batched(
        &self,
        batch_size: usize,
        axes: &[Option<usize>],
        maximum_programs: usize,
    ) -> Result<Self, KernelTransformError> {
        let definition = self.batched_unverified(batch_size, axes)?;
        VerifiedKernel::new(&definition, maximum_programs)?;
        Ok(definition)
    }

    /// Batches this definition like [`KernelDefinition::batched`] without verifying the batched definition. Callers
    /// that stage the batched call use this function, because staging validates the call with [`validate_kernel_call`].
    /// That validation leaves a qualification that may exceed the staging budget to the consumer of the call, so a
    /// batch is accepted whenever its call is accepted when it is staged directly.
    ///
    /// # Parameters
    ///
    ///   - `batch_size`: Static number of independent items. Zero produces an empty launch.
    ///   - `axes`: Position of the new batch axis in each mapped array, or `None` for a shared parameter.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KernelDefinition::batched`] other than [`KernelTransformError::Initialization`].
    pub fn batched_unverified(&self, batch_size: usize, axes: &[Option<usize>]) -> Result<Self, KernelTransformError> {
        // Validate parameter coverage and prefetch specialization, then append the parallel batch axis to the grid.
        let call = self.operation();
        if axes.len() != call.parameters().len() {
            return Err(KernelTransformError::Unsupported {
                message: "batch axes must match every kernel parameter".to_owned(),
            });
        }

        if !call.prefetch_types().is_empty() {
            return Err(KernelTransformError::Unsupported {
                message: "scalar prefetched inputs must be specialized before batching".to_owned(),
            });
        }

        let mut grid_axes = call.grid().axes().to_vec();
        grid_axes.push(GridAxis::parallel(batch_size));
        let grid = Grid::new(grid_axes).map_err(KernelError::from)?;
        let coordinate = DimensionType::new("batch", DimensionBounds::non_negative(Some(batch_size.max(1))).unwrap());

        // Batch each parameter's array type, block shape, and mapping program.
        let mut parameters = Vec::with_capacity(axes.len());
        for (index, (parameter, axis)) in call.parameters().iter().zip(axes).enumerate() {
            if axis.is_none() {
                // Parallel batch items share an unmapped parameter. They can safely share a mutated read-write
                // parameter only when every access is an atomic accumulation.
                let requires_mapping = match parameter.access() {
                    KernelParameterAccess::ReadOnly => false,
                    KernelParameterAccess::WriteOnly => true,
                    KernelParameterAccess::ReadWrite => {
                        let summary = self.references().parameter(index).unwrap();
                        summary.is_mutated() && !summary.is_atomic_only()
                    }
                };
                if requires_mapping {
                    return Err(KernelTransformError::Unsupported {
                        message: format!("writable parameter {index} requires a mapped batch axis"),
                    });
                }
            } else if parameter.r#type().layout().is_some() {
                return Err(KernelTransformError::Unsupported {
                    message: format!("mapped parameter {index} has an explicit layout"),
                });
            }

            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let inputs = parameter
                .mapping()
                .program()
                .input_types()
                .into_owned()
                .into_iter()
                .map(|r#type| builder.add_input(r#type))
                .collect::<Vec<_>>();
            let batch = builder.add_input(ArrayIrType::Dimension(coordinate.clone()));
            let mut starts =
                builder.splice_program(parameter.mapping().program(), &inputs).map_err(KernelError::from)?;
            let mut shape = parameter.mapping().block_shape().to_vec();
            let mut r#type = parameter.r#type().into_owned();
            if let Some(axis) = *axis {
                r#type = r#type.batched(axis, Dimension::Static(batch_size), ShardingDimension::Replicated)?;
                starts.insert(axis, batch);
                shape.insert(axis, 1);
            }
            let program = builder
                .build(starts, vec![Placeholder; inputs.len() + 1], vec![Placeholder; shape.len()])
                .map_err(KernelError::from)?;
            let mapping =
                BlockMapping::new(program, shape, parameter.mapping().boundary_policy()).map_err(KernelError::from)?;
            parameters.push(KernelParameter::new(r#type, parameter.access(), mapping)?);
        }

        // Append the batch coordinate to both the call signature and the body inputs.
        let mut coordinates = call.coordinate_types().to_vec();
        coordinates.push(coordinate.clone());
        let operation = KernelCallOperation::from_parts(grid, parameters, coordinates, vec![])?;
        let source = self.body();
        let mut entry_mapped_inputs = axes.to_vec();
        entry_mapped_inputs.resize(source.input_ids().len(), None);
        let mut batched_regions = BatchedRegionCache::new();
        let (body, _) = source.entry_region_ref().batch_kernel_region(
            &entry_mapped_inputs,
            &[ArrayIrType::Dimension(coordinate)],
            &mut batched_regions,
        )?;

        Ok(Self::new(operation, body)?)
    }

    /// Derives parameter batch axes from canonical packed input carriers and batches the definition with
    /// [`KernelDefinition::batched`], returning the batched definition together with the batch axis of every output.
    ///
    /// Write-only results acquire a leading batch axis, and read-write results retain the axis of their input. Unlike
    /// the explicit axes of [`KernelDefinition::batched`], the derived axes never share a read-write input that the
    /// body mutates, so such an input must already carry a batch axis whenever a batch is formed. With entirely
    /// replicated inputs, the definition is qualified with [`VerifiedKernel`] and returned unchanged together with
    /// replicated result axes. Kernel batching adds a grid axis whose extent is the batch size. This axis requires
    /// a static extent because the launch has no sealed program boundary to transport a dynamic one. Every batch
    /// item uses the same statically shaped block windows.
    ///
    /// The packed inputs may be placed. Their unbatched types must match the declared input types up to their
    /// shardings, and the batched call accepts the packed inputs as they are, because the parameter types of a kernel
    /// are physical and placement belongs to the call. The results are typed by the batched call. A read-write result
    /// has the type of its packed input, and a write-only result has no placement unless an input varies along manual
    /// mesh axes.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Packed input carriers in outer kernel call input order.
    ///   - `maximum_programs`: Qualification budget of the batched definition, which bounds the grid points that
    ///     qualification enumerates and the first and later cases of carried axes that it analyzes.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTransformError::Kernel`] when [`KernelCallOperation::output_types_for`] rejects the unbatched
    /// or packed input types (e.g., because of a signature mismatch, distinct meshes, or an explicit packed layout),
    /// [`KernelTransformError::Unsupported`] when a mapped input has a dynamic batch extent or has a batch extent that
    /// differs from that of another input, or when a batch is formed and a read-write parameter that the body mutates
    /// receives a replicated input, and otherwise the errors of [`KernelDefinition::batched`] and
    /// [`VerifiedKernel::new`].
    #[inline]
    pub fn batched_inputs<V: Value<Type = ArrayIrType>>(
        &self,
        inputs: &[ArrayIrBatch<V>],
        maximum_programs: usize,
    ) -> Result<(Self, Vec<Option<usize>>), KernelTransformError> {
        let (definition, axes) = self.batched_inputs_unverified(inputs, None)?;
        VerifiedKernel::new(&definition, maximum_programs)?;
        Ok((definition, axes))
    }

    /// Batches this definition from `inputs` like [`KernelDefinition::batched_inputs`] without verifying the result.
    /// Batching rules pass the extent that [`prepare_batched_inputs`] returns and stage the result. An explicit extent
    /// forms a batch even when no input carries a mapped axis (e.g., for empty launches or zero-input calls).
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Packed input carriers in outer kernel call input order.
    ///   - `explicit_batch_size`: Static batch extent that every mapped input must match, or `None` to derive the
    ///     extent solely from mapped inputs.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KernelDefinition::batched_inputs`] other than
    /// [`KernelTransformError::Initialization`], and [`KernelTransformError::Unsupported`] when a mapped input has a
    /// batch extent other than `explicit_batch_size`.
    pub fn batched_inputs_unverified<V: Value<Type = ArrayIrType>>(
        &self,
        inputs: &[ArrayIrBatch<V>],
        explicit_batch_size: Option<usize>,
    ) -> Result<(Self, Vec<Option<usize>>), KernelTransformError> {
        let call = self.operation();
        let unbatched_types = inputs.iter().map(ArrayIrBatch::unbatched_type).collect::<Vec<_>>();
        call.output_types_for(&unbatched_types).map_err(KernelError::from)?;
        if !call.prefetch_types().is_empty() {
            return Err(KernelTransformError::Unsupported {
                message: "scalar prefetched inputs must be specialized before batching".to_owned(),
            });
        }

        let size = validate_batch_size(inputs, explicit_batch_size).map_err(|error| match error {
            BatchingError::MismatchedBatchSizes { .. } => {
                KernelTransformError::Unsupported { message: "kernel inputs have different batch extents".to_owned() }
            }
            BatchingError::UnsupportedOperation { message } => KernelTransformError::Unsupported { message },
            error => KernelTransformError::Batching(error),
        })?;

        let Some(batch_size) = size else {
            return Ok((self.clone(), vec![None; call.parameter_output_types().count()]));
        };

        // Write-only parameters have no packed input. They acquire a leading axis, while read-write outputs retain
        // their input axis. A mutated input must have its own storage for every item.
        let mutated = self.mutated_inputs();
        let mut axes = Vec::with_capacity(call.parameters().len());
        let mut output_axes = Vec::new();
        for (index, (input, output)) in call.parameter_slots().enumerate() {
            let axis = match input {
                Some(input) => {
                    let axis = inputs[input].batch_axis_position();
                    if axis.is_none() && mutated[input] {
                        return Err(KernelTransformError::Unsupported {
                            message: format!("writable parameter {index} requires a mapped batch axis"),
                        });
                    }
                    axis
                }
                None => Some(0),
            };
            axes.push(axis);
            if output.is_some() {
                output_axes.push(axis);
            }
        }

        let input_types = inputs.iter().map(|input| input.value().r#type().into_owned()).collect::<Vec<_>>();
        let batched = self.batched_unverified(batch_size, &axes)?;
        batched.operation().output_types_for(&input_types).map_err(KernelError::from)?;

        Ok((batched, output_axes))
    }
}

// TODO(eaplatanios): Review from here onwards.

impl<C, Extension: KernelExtension> BatchableOperation<C, ArrayIrBatchingPolicy> for KernelOperation<Extension>
where
    C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = Self> + Zero<C::Value>,
    C::Value: DimensionSize<Extent = C::Value>
        + DynamicBroadcast
        + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>
        + ValueProjection<DimensionType, Projected: Value<Type = DimensionType>>,
    <C::Value as ValueProjection<ArrayType>>::Projected: Broadcast + ParallelVary + Select + StopGradient + Transpose,
    <<C::Value as ValueProjection<ArrayType>>::Projected as Value>::Domain: NamedAxes,
    ProjectedContext<C, ArrayType>: Context<
            Type = ArrayType,
            Value = <C::Value as ValueProjection<ArrayType>>::Projected,
            Constant = Array,
            Operation = ArrayOperation<Array>,
        >,
    ArrayOperation<Array>:
        BatchableOperation<ProjectedContext<C, ArrayType>, ArrayBatchingPolicy<DynamicArrayExtentBatchingPolicy>>,
    TracingContext<ArrayIrValue<Array>, Self>:
        StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = Self>,
{
    fn batch<D: BatchingDriver<C, ArrayIrBatchingPolicy>>(
        &self,
        context: &BatchingContext<C, ArrayIrBatchingPolicy>,
        driver: &D,
        inputs: &[ArrayIrBatch<C::Value>],
    ) -> Result<Vec<ArrayIrBatch<C::Value>>, BatchingError> {
        let call = match self {
            Self::Portable(operation) => {
                return match operation {
                    ArrayIrOperation::Zero(operation) => operation.batch_in_parent(context, driver, inputs),
                    ArrayIrOperation::One(operation) => operation.batch_in_parent(context, driver, inputs),
                    ArrayIrOperation::Iota(operation) => operation.batch_in_parent(context, driver, inputs),
                    ArrayIrOperation::Array(operation) => context.batch_projected_operation(operation, inputs),
                    ArrayIrOperation::Dimension(operation) => {
                        context.batch_replicated_projected_operation::<DimensionType>(operation, inputs)
                    }
                    ArrayIrOperation::DimensionSize(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::DimensionFromScalar(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::DimensionToScalar(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::ReferenceNew(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::ReferenceRead(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::ReferenceWrite(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::ReferenceSwap(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::ReferenceAddUpdate(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::ReferenceAtomicAddUpdate(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::ReferenceFreeze(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::ParallelAllGather(_)
                    | ArrayIrOperation::ParallelSumScatter(_)
                    | ArrayIrOperation::ParallelAllToAll(_)
                    | ArrayIrOperation::ParallelRaggedAllToAll(_) => Err(BatchingError::UnsupportedOperation {
                        message: format!("batching `{}` in a kernel program is not supported", self.name()),
                    }),
                    ArrayIrOperation::Compare(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Reshape(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Broadcast(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Pad(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Concatenate(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::DynamicSlice(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::ShardMap(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Condition(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::While(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Scan(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Rematerialize(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::LinearCall(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Call(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::RngBitGenerator(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Assert(_) => Err(BatchingError::UnsupportedOperation {
                        message: format!("batching `{}` in a kernel program is not supported", self.name()),
                    }),
                    ArrayIrOperation::Guard(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::Cast(operation) => operation.batch(context, driver, inputs),
                    ArrayIrOperation::CustomCall(_)
                    | ArrayIrOperation::Composite(_)
                    | ArrayIrOperation::CompositeTranspose(_)
                    | ArrayIrOperation::LiftedComposite(_)
                    | ArrayIrOperation::LiftedCompositeTranspose(_) => Err(BatchingError::UnsupportedOperation {
                        message: format!("batching `{}` in a kernel program is not supported", self.name()),
                    }),
                };
            }
            Self::Call(call) => call,
            Self::Scratch(_)
            | Self::TileLoad(_)
            | Self::TileStore(_)
            | Self::AsyncCopy(_)
            | Self::Wait(_)
            | Self::MaskedLoad(_)
            | Self::MaskedStore(_)
            | Self::MaskedSwap(_)
            | Self::MaskedAtomicAddUpdate(_)
            | Self::WindowMask(_)
            | Self::Extension(_) => {
                return Err(BatchingError::UnsupportedOperation {
                    message: format!(
                        "kernel operation `{}` must be batched through its complete kernel call",
                        self.name(),
                    ),
                });
            }
        };

        call.validate_region_count(driver.region_count())?;

        let definition =
            KernelDefinition::new(call.clone(), driver.region(0)?.to_program()).map_err(ProgramError::custom)?;

        let prepared = prepare_batched_inputs(context, &definition, inputs.to_vec())?;

        // The batched call is bound directly, so it is validated here like every other staged call.
        let (definition, axes) = definition
            .batched_inputs_unverified(prepared.inputs(), prepared.explicit_batch_size())
            .and_then(|(definition, axes)| {
                validate_kernel_call(&definition)?;
                Ok((definition, axes))
            })
            .map_err(|error| match error {
                KernelTransformError::Kernel(KernelError::Type(error)) => error.into(),
                KernelTransformError::Batching(error) => error,
                error => ProgramError::custom(error).into(),
            })?;

        let values = context.parent().bind(
            definition.operation().clone(),
            vec![definition.body().clone()],
            &prepared.inputs().iter().map(|input| input.value().clone()).collect::<Vec<_>>(),
        )?;

        prepared.finish_outputs(context.parent(), &definition, &axes, values)
    }
}

/// Packed input carriers, optional explicit batch extent, shared mesh, and reconciled batch axis sharding produced by
/// [`prepare_batched_inputs`].
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedKernelBatch<V: Value<Type = ArrayIrType>> {
    /// Packed input carriers, with replicated inputs of mutated read-write parameters broadcast to a leading batch
    /// axis when a batch is formed.
    inputs: Vec<ArrayIrBatch<V>>,

    /// Static batch extent when a batch grid axis is formed, or `None` when one unbatched call serves all items.
    explicit_batch_size: Option<usize>,

    /// Shared [`LogicalMesh`] of the placed array inputs, if any.
    mesh: Option<LogicalMesh>,

    /// Reconciled [`ShardingDimension`] of the batch axis across the batching context and mapped array inputs.
    axis_sharding: ShardingDimension,
}

impl<V: Value<Type = ArrayIrType>> PreparedKernelBatch<V> {
    /// Returns the prepared packed input carriers.
    #[inline]
    pub fn inputs(&self) -> &[ArrayIrBatch<V>] {
        &self.inputs
    }

    /// Returns the static batch extent when a batch grid axis is formed, or `None` when one unbatched call serves all
    /// batch items.
    #[inline]
    pub fn explicit_batch_size(&self) -> Option<usize> {
        self.explicit_batch_size
    }

    /// Returns the shared [`LogicalMesh`] of the placed array inputs, if any.
    #[inline]
    pub fn mesh(&self) -> Option<&LogicalMesh> {
        self.mesh.as_ref()
    }

    /// Returns the reconciled [`ShardingDimension`] of the batch axis.
    #[inline]
    pub fn axis_sharding(&self) -> &ShardingDimension {
        &self.axis_sharding
    }

    /// Decomposes this prepared batch into `(inputs, explicit_batch_size, mesh, axis_sharding)`.
    #[inline]
    pub fn into_parts(self) -> (Vec<ArrayIrBatch<V>>, Option<usize>, Option<LogicalMesh>, ShardingDimension) {
        (self.inputs, self.explicit_batch_size, self.mesh, self.axis_sharding)
    }

    /// Restores the reconciled batch axis sharding onto write-only outputs over the shared mesh while preserving
    /// manual variation, and wraps `values` in [`ArrayIrBatch`] carriers at `axes`. When `axis` is `None` and the
    /// batch axis sharding is not replicated, the replicated write-only carrier is placed with replicated dimensions
    /// on the shared mesh so outer batch output materialization preserves that mesh and batch axis sharding.
    ///
    /// # Parameters
    ///
    ///   - `context`: Parent [`Context`] in which any output reshard or broadcast operation is bound.
    ///   - `definition`: Batched or unbatched [`KernelDefinition`] whose output parameter accesses classify `values`.
    ///   - `axes`: Output batch axis position of each value in `values`, or `None` for a replicated output.
    ///   - `values`: Raw output values produced by binding or staging the kernel call in `context`.
    ///
    /// # Errors
    ///
    /// Returns [`BatchingError::MisalignedBatchAxes`] when `axes` does not match the non-read-only parameter count of
    /// `definition` or when constructing the target output sharding fails, [`BatchingError::Program`] when `values`
    /// does not match that output count, [`BatchingError::Type`] when an output is not an array, and the
    /// errors of binding any output reshard or broadcast or constructing [`ArrayIrBatch`] carriers otherwise.
    pub fn finish_outputs<C: Context<Type = ArrayIrType, Value = V>, Extension: KernelExtension>(
        self,
        context: &C,
        definition: &KernelDefinition<Extension>,
        axes: &[Option<usize>],
        values: Vec<V>,
    ) -> Result<Vec<ArrayIrBatch<V>>, BatchingError>
    where
        C::Constant: ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        ArrayOperation<<C::Constant as ValueProjection<ArrayType>>::Projected>: Into<C::Operation>,
    {
        let call = definition.operation();
        let output_count = call.parameter_output_types().count();
        if axes.len() != output_count {
            return Err(BatchingError::MisalignedBatchAxes {
                message: format!("expected {output_count} output batch axes but got {}", axes.len()),
            });
        }
        check_count!("output", values, output_count, ProgramError);
        let outputs =
            call.parameters().iter().filter(|parameter| parameter.access() != KernelParameterAccess::ReadOnly);
        values
            .into_iter()
            .zip(axes)
            .zip(outputs)
            .map(|((mut value, &axis), parameter)| {
                let access = parameter.access();
                let value_type = value.r#type();
                let ArrayIrType::Array(output_type) = value_type.as_ref() else {
                    return Err(TypeError::invalid(format!("kernel {access} output must be an array")).into());
                };

                // A read-write result already carries the placement of its packed input.
                let batch_axis = BatchAxis::from_optional_position(axis);
                if access == KernelParameterAccess::WriteOnly
                    && let Some(mesh) = &self.mesh
                    && !matches!(self.axis_sharding, ShardingDimension::Replicated)
                {
                    let mut dimensions = vec![ShardingDimension::Replicated; output_type.rank()];
                    if let (_, Some(position)) = output_type.normalize_batch_axis(batch_axis)? {
                        dimensions[position] = self.axis_sharding.clone();
                    }
                    let sharding = Sharding::new(mesh.clone(), dimensions)
                        .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?;
                    // A reshard cannot target a manual axis, including one introduced by a later batching level.
                    // An identity broadcast can carry the placement across those levels without changing the
                    // output shape or its existing manual variation.
                    let operation = if mesh.axes().iter().any(|axis| axis.r#type() == MeshAxisType::Manual) {
                        let target = match output_type.sharding() {
                            Some(existing) => sharding
                                .with_varying_manual_axes(existing.varying_manual_axes().iter().cloned())
                                .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?,
                            None => sharding,
                        };
                        if output_type.sharding() == Some(&target) {
                            return ArrayIrBatch::new(value, batch_axis);
                        }
                        let output_axes = (0..output_type.rank()).collect();
                        let target_type = output_type
                            .clone()
                            .with_sharding(target)
                            .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?;
                        ArrayOperation::Broadcast(BroadcastOperation::new(target_type, output_axes))
                    } else {
                        ArrayOperation::Reshard(ReshardOperation::new(sharding))
                    };
                    let mut placed = context.bind(operation, vec![], std::slice::from_ref(&value))?;
                    check_count!("output", placed, 1, ProgramError);
                    value = placed.remove(0);
                }
                ArrayIrBatch::new(value, batch_axis)
            })
            .collect::<Result<Vec<_>, _>>()
    }
}

/// Prepares the packed `inputs` of `definition` for batching over [`BatchingContext::axis_extent`]. [`KernelOperation`]
/// and operation families that embed kernel calls share this preparation step.
///
/// First, [`KernelCallOperation::output_types_for`] checks the unbatched input count, array types, memory spaces,
/// layouts, pending reduction state, and shared mesh placement. A batch is formed when an input is mapped, the batch
/// may be empty, or the call has no inputs. In these cases the context and every mapped input must agree on a static
/// extent before any broadcasts or per-device staging. Otherwise one unbatched call serves all items, even for a
/// symbolic positive extent.
///
/// Among mapped inputs, a sharded batch axis takes precedence over replication, and replication takes precedence
/// over an unconstrained axis. The resulting sharding is reconciled with [`BatchingContext::axis_sharding`] and
/// checked against the shared mesh of placed inputs. When a batch is formed, the parent context broadcasts each
/// replicated input marked by [`KernelDefinition::mutated_inputs`] along a leading axis so each item can update its
/// own copy. Placed inputs use the reconciled sharding on that axis. Calls with scalar prefetched inputs skip these
/// broadcasts because batching requires prior specialization.
///
/// Returns a [`PreparedKernelBatch`] holding the prepared inputs, the batch extent that
/// [`KernelDefinition::batched_inputs_unverified`] must use when a batch is formed so that an empty batch appends an
/// empty parallel grid axis and never executes the body, the shared logical mesh of the placed array inputs, and the
/// batch axis sharding.
///
/// # Parameters
///
///   - `context`: Active [`BatchingContext`] supplying the batch extent, explicit axis sharding, and parent context.
///   - `definition`: Target [`KernelDefinition`] whose call inputs are being prepared.
///   - `inputs`: Packed input carriers in outer kernel call input order.
///
/// # Errors
///
/// Returns [`BatchingError::Type`] when [`KernelCallOperation::output_types_for`] rejects the unbatched input types or
/// when the batch extent is not a dimension, [`BatchingError::UnsupportedOperation`] when a required grid extent
/// is dynamic, [`BatchingError::MismatchedBatchSizes`] when a mapped extent differs from the context extent,
/// [`BatchingError::MisalignedBatchAxes`] when the batch axis shardings conflict or the
/// reconciled sharding is invalid on the shared mesh, and the errors of binding the broadcasts otherwise.
pub fn prepare_batched_inputs<C: Context<Type = ArrayIrType>, Extension: KernelExtension>(
    context: &BatchingContext<C, ArrayIrBatchingPolicy>,
    definition: &KernelDefinition<Extension>,
    mut inputs: Vec<ArrayIrBatch<C::Value>>,
) -> Result<PreparedKernelBatch<C::Value>, BatchingError>
where
    C::Constant: ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
    ArrayOperation<<C::Constant as ValueProjection<ArrayType>>::Projected>: Into<C::Operation>,
{
    let unbatched_types = inputs.iter().map(ArrayIrBatch::unbatched_type).collect::<Vec<_>>();
    definition.operation().output_types_for(&unbatched_types)?;

    let extent_type = context.axis_extent().r#type();
    let ArrayIrType::Dimension(extent_type) = extent_type.as_ref() else {
        return Err(TypeError::invalid("batch extent must be a dimension").into());
    };

    // Check the global batch size before staging broadcasts or passing the inputs to a per-device kernel
    // batching rule. A positive, entirely replicated batch can share a single unbatched invocation.
    let forms_batch = inputs.is_empty()
        || extent_type.bounds().lower() == 0
        || inputs.iter().any(|input| !input.batch_axis().is_replicated());
    let explicit_batch_size = if forms_batch {
        let size = extent_type.extent().ok_or_else(|| BatchingError::UnsupportedOperation {
            message: "kernel batching requires a static extent for the batch grid axis".to_owned(),
        })?;
        validate_batch_size(&inputs, Some(size))?
    } else {
        None
    };

    // Reconcile the context's batch axis sharding with any sharding carried by the mapped array inputs on their
    // shared logical mesh.
    let mut mesh = None::<LogicalMesh>;
    let mut inferred_axis_sharding = None::<ShardingDimension>;
    for input in &inputs {
        let value_type = input.value().r#type();
        let ArrayIrType::Array(array_type) = value_type.as_ref() else { unreachable!() };
        let Some(sharding) = array_type.sharding() else { continue };
        if mesh.is_none() {
            mesh = Some(sharding.mesh().clone());
        }
        let Some(position) = input.batch_axis_position() else { continue };
        let current = &sharding.dimensions()[position];
        inferred_axis_sharding = match (inferred_axis_sharding, current) {
            (Some(folded), current) if &folded == current => Some(folded),
            (Some(ShardingDimension::Unconstrained), current) => Some(current.clone()),
            (Some(folded), ShardingDimension::Unconstrained) => Some(folded),
            (Some(ShardingDimension::Replicated), current) => Some(current.clone()),
            (Some(folded), ShardingDimension::Replicated) => Some(folded),
            (Some(folded), current) => {
                return Err(BatchingError::MisalignedBatchAxes {
                    message: format!("mismatched batch axis sharding: `{folded}` vs `{current}`"),
                });
            }
            (None, current) => Some(current.clone()),
        };
    }
    let inferred_axis_sharding = inferred_axis_sharding.unwrap_or(ShardingDimension::Replicated);
    let axis_sharding = match (context.axis_sharding(), &inferred_axis_sharding) {
        (ShardingDimension::Replicated, inferred) => inferred.clone(),
        (explicit, ShardingDimension::Replicated | ShardingDimension::Unconstrained) => explicit.clone(),
        (explicit, inferred) if explicit == inferred => explicit.clone(),
        (explicit, inferred) => {
            return Err(BatchingError::MisalignedBatchAxes {
                message: format!(
                    "the explicit batch axis sharding `{explicit}` conflicts with the batch axis sharding `{inferred}` \
                     of the mapped inputs",
                ),
            });
        }
    };
    if let Some(mesh) = &mesh
        && !matches!(axis_sharding, ShardingDimension::Replicated)
    {
        let sharding = Sharding::new(mesh.clone(), vec![axis_sharding.clone()])
            .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?;
        ArrayType::new_static(DataType::F32, [1])
            .with_sharding(sharding)
            .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?;
    }

    // Replicated mutable inputs need independent storage along the leading physical axis, including when an
    // empty launch needs an empty result. Read-only and unmutated inputs can stay shared.
    if let Some(batch_size) = explicit_batch_size
        && definition.operation().prefetch_types().is_empty()
    {
        for (input, is_mutated) in inputs.iter_mut().zip(definition.mutated_inputs()) {
            if is_mutated && input.batch_axis().is_replicated() {
                let ArrayIrType::Array(array_type) = input.value().r#type().into_owned() else { unreachable!() };
                let batched_type = array_type.batched(0, Dimension::Static(batch_size), axis_sharding.clone())?;
                let output_axes = (1..=array_type.rank()).collect::<Vec<_>>();
                let mut broadcasted = context.parent().bind(
                    ArrayOperation::Broadcast(BroadcastOperation::new(batched_type, output_axes)),
                    vec![],
                    std::slice::from_ref(input.value()),
                )?;
                check_count!("output", broadcasted, 1, ProgramError);
                *input = ArrayIrBatch::new(broadcasted.remove(0), BatchAxis::from_position(0))?;
            }
        }
    }
    Ok(PreparedKernelBatch { inputs, explicit_batch_size, mesh, axis_sharding })
}

// TODO(eaplatanios): Review this module.

/// Batches a [`RegionRef`] containing [`KernelOperation`]s for [`KernelDefinition::batched_unverified`].
trait RegionRefKernelBatchingExtension {
    /// Kernel extension used by the operations in this region.
    type Extension: KernelExtension;

    /// Returns the batched program for this region and one entry per output in region order. An output that forwards
    /// a mapped reference gets `Some(axis)` with that reference's batch axis. All other outputs get `None`.
    ///
    /// For each `Some(axis)` in `mapped_inputs`, the array referenced by that input gains a dimension of extent 1
    /// at `axis`. Reference accesses and window masks select index 0 along that dimension. Only the entry region
    /// receives the batch coordinate through `extra_input_types`.
    ///
    /// Recursively batches [`ConditionOperation`](ryft_core::ConditionOperation) and
    /// [`WhileOperation`](ryft_core::WhileOperation) regions, reusing a program from `batched_regions` when the
    /// region identifier and mapped input axes match.
    fn batch_kernel_region(
        self,
        mapped_inputs: &[Option<usize>],
        extra_input_types: &[ArrayIrType],
        batched_regions: &mut BatchedRegionCache<Self::Extension>,
    ) -> Result<
        (FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Self::Extension>>>, Vec<Option<usize>>),
        KernelTransformError,
    >;
}

impl<Extension: KernelExtension> RegionRefKernelBatchingExtension
    for RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>
{
    type Extension = Extension;

    fn batch_kernel_region(
        self,
        mapped_inputs: &[Option<usize>],
        extra_input_types: &[ArrayIrType],
        batched_regions: &mut BatchedRegionCache<Self::Extension>,
    ) -> Result<
        (FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Self::Extension>>>, Vec<Option<usize>>),
        KernelTransformError,
    > {
        // Widen mapped reference inputs with a unit batch dimension and preserve region constants.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<Extension>>::new();
        let mut atoms = vec![None; self.atoms().len()];
        let mut mapped = BTreeMap::new();
        for (&original, &axis) in self.input_ids().iter().zip(mapped_inputs) {
            let mut r#type = self.atoms()[original.index()].r#type().into_owned();
            if let Some(axis) = axis {
                let ArrayIrType::Reference(reference) = r#type else {
                    return Err(KernelTransformError::Unsupported {
                        message: "mapped kernel region input must be an array reference".to_owned(),
                    });
                };
                let referent =
                    reference.referent().batched(axis, Dimension::Static(1), ShardingDimension::Replicated)?;
                r#type = ArrayIrType::Reference(ReferenceType::new(referent));
                mapped.insert(original, axis);
            }
            atoms[original.index()] = Some(builder.add_input(r#type));
        }
        for r#type in extra_input_types {
            builder.add_input(r#type.clone());
        }
        for (index, atom) in self.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                atoms[index] = Some(builder.add_constant(value.clone()));
            }
        }

        // Import attached regions that are not rewritten recursively at most once per distinct region identifier.
        let verbatim_ids = self
            .instructions()
            .iter()
            .filter(|instruction| {
                !matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Condition(_) | ArrayIrOperation::While(_)),
                )
            })
            .flat_map(|instruction| instruction.regions().iter().copied())
            .collect::<BTreeSet<_>>();
        let verbatim_regions = verbatim_ids
            .iter()
            .map(|&id| self.with_id(id))
            .collect::<Result<Vec<_>, _>>()
            .map_err(KernelError::from)?;
        let imported = builder.import_regions(&verbatim_regions).map_err(KernelError::from)?;
        let verbatim_regions = verbatim_ids.into_iter().zip(imported).collect::<BTreeMap<_, _>>();

        // Rewrite instructions, widening carried mapped references across control flow and prepending static unit axis
        // selections onto window masks and reference accesses.
        for instruction in self.instructions() {
            if matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Condition(_) | ArrayIrOperation::While(_)),
            ) {
                let operation = instruction.operation();
                let mut attached = Vec::with_capacity(instruction.regions().len());
                let mut child_outputs = Vec::with_capacity(instruction.regions().len());
                for (region_index, &child_id) in instruction.regions().iter().enumerate() {
                    let child_region = self.with_id(child_id).map_err(KernelError::from)?;
                    let child_mapped_inputs = (0..child_region.input_ids().len())
                        .map(|child_input_index| {
                            match operation.input_region_provenance(region_index, child_input_index) {
                                InputRegionProvenance::Input { index } => {
                                    instruction.inputs().get(index).and_then(|input| mapped.get(input).copied())
                                }
                                InputRegionProvenance::Local | InputRegionProvenance::None => None,
                            }
                        })
                        .collect::<Vec<_>>();
                    let key = (child_id, child_mapped_inputs);
                    let (program, outputs) = if let Some(cached) = batched_regions.get(&key) {
                        cached
                    } else {
                        let (program, outputs) = child_region.batch_kernel_region(&key.1, &[], batched_regions)?;
                        batched_regions.entry(key).or_insert((Arc::new(program), outputs))
                    };
                    attached.push(builder.intern_callee(program, None).map_err(KernelError::from)?);
                    child_outputs.push(outputs.clone());
                }

                // Every possible source of an output must agree on its axis, including an unmapped source. A
                // loop can also return its entering reference without executing the body.
                let mut instruction_mapped_outputs = Vec::with_capacity(instruction.outputs().len());
                for output_index in 0..instruction.outputs().len() {
                    let entering = operation
                        .reference_output_identity_input(output_index)
                        .map(|input| mapped.get(&instruction.inputs()[input]).copied());
                    let forwarded = operation
                        .output_region_provenance(output_index)
                        .into_iter()
                        .map(|source| child_outputs[source.region_index][source.output_index]);
                    let mut sources = entering.into_iter().chain(forwarded);
                    let axis = sources.next().flatten();
                    if sources.any(|other| other != axis) {
                        return Err(KernelTransformError::Unsupported {
                            message: format!(
                                "operation `{}` forwards incompatible mapped reference axes through output \
                                 {output_index}",
                                operation.name(),
                            ),
                        });
                    }
                    instruction_mapped_outputs.push(axis);
                }

                let inputs = instruction.inputs().iter().map(|input| atoms[input.index()].unwrap()).collect();
                let outputs = builder
                    .add_instruction(operation.clone(), attached, inputs, Some(instruction.provenance().clone()))
                    .map_err(KernelError::from)?;
                for ((&original, &output), output_axis) in
                    instruction.outputs().iter().zip(outputs).zip(instruction_mapped_outputs)
                {
                    atoms[original.index()] = Some(output);
                    if let Some(axis) = output_axis {
                        mapped.insert(original, axis);
                    }
                }
                continue;
            }

            if let KernelOperation::WindowMask(window_mask) = instruction.operation() {
                for (input_index, input) in instruction.inputs().iter().enumerate().skip(1) {
                    if mapped.contains_key(input) {
                        return Err(KernelTransformError::Unsupported {
                            message: format!(
                                "operation `{}` uses mapped reference input {input_index} outside a reference access",
                                instruction.operation().name(),
                            ),
                        });
                    }
                }
                let operation = if let Some(&axis) = instruction.inputs().first().and_then(|input| mapped.get(input)) {
                    let mut transforms =
                        vec![ArrayReferenceTransform::Index { axis, index: ArrayReferenceTransformIndex::Static(0) }];
                    transforms.extend_from_slice(window_mask.transforms());
                    KernelOperation::WindowMask(window_mask.clone().with_transforms(transforms))
                } else {
                    instruction.operation().clone()
                };
                let inputs = instruction.inputs().iter().map(|input| atoms[input.index()].unwrap()).collect();
                let outputs = builder
                    .add_instruction(operation, vec![], inputs, Some(instruction.provenance().clone()))
                    .map_err(KernelError::from)?;
                for (&original, &output) in instruction.outputs().iter().zip(outputs) {
                    atoms[original.index()] = Some(output);
                }
                continue;
            }

            if (0..instruction.outputs().len()).any(|output_index| {
                instruction
                    .operation()
                    .reference_output_identity_input(output_index)
                    .and_then(|input_index| instruction.inputs().get(input_index))
                    .is_some_and(|input| mapped.contains_key(input))
            }) {
                return Err(KernelTransformError::Unsupported {
                    message: format!(
                        "operation `{}` forwards a mapped reference input through an aliased output",
                        instruction.operation().name(),
                    ),
                });
            }

            let mut rewritten = instruction.clone();
            for (input_index, input) in instruction.inputs().iter().enumerate() {
                let Some(&axis) = mapped.get(input) else { continue };
                let descriptors =
                    validated_reference_access_descriptors(rewritten.operation(), rewritten.inputs().len())
                        .map_err(KernelError::from)?;
                let descriptor =
                    descriptors[input_index].as_ref().ok_or_else(|| KernelTransformError::Unsupported {
                        message: format!(
                            "operation `{}` uses mapped reference input {input_index} outside a reference access",
                            instruction.operation().name(),
                        ),
                    })?;
                let mut transforms =
                    vec![ArrayReferenceTransform::Index { axis, index: ArrayReferenceTransformIndex::Static(0) }];
                transforms.extend_from_slice(descriptor.transforms());
                let bindings = rewritten.inputs()[descriptor.bindings()].to_vec();
                rewritten = rewrite_reference_access_transforms(&rewritten, input_index, transforms, bindings)
                    .map_err(KernelError::from)?;
            }

            let inputs = rewritten.inputs().iter().map(|input| atoms[input.index()].unwrap()).collect();
            let attached = rewritten.regions().iter().map(|region| verbatim_regions[region]).collect();
            let outputs = builder
                .add_instruction(rewritten.operation().clone(), attached, inputs, Some(rewritten.provenance().clone()))
                .map_err(KernelError::from)?;
            for (&original, &output) in instruction.outputs().iter().zip(outputs) {
                atoms[original.index()] = Some(output);
            }
        }

        // Collect rewritten region outputs and seal the transformed region program.
        let mapped_outputs = self.output_ids().iter().map(|output| mapped.get(output).copied()).collect::<Vec<_>>();
        let outputs = self.output_ids().iter().map(|output| atoms[output.index()].unwrap()).collect::<Vec<_>>();
        let input_count = self.input_ids().len() + extra_input_types.len();
        let output_count = outputs.len();
        let program = builder
            .build(outputs, vec![Placeholder; input_count], vec![Placeholder; output_count])
            .map_err(KernelError::from)?;
        Ok((program, mapped_outputs))
    }
}

/// Maps each child region identifier and its mapped input axes to the batched program and its mapped output axes.
type BatchedRegionCache<Extension> = BTreeMap<
    (RegionId, Vec<Option<usize>>),
    (Arc<FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>>, Vec<Option<usize>>),
>;

/// Validates the mapped dimensions of a signature-checked kernel call against each other and any explicit
/// batch size. A replicated input contributes no extent.
fn validate_batch_size<V: Value<Type = ArrayIrType>>(
    inputs: &[ArrayIrBatch<V>],
    mut size: Option<usize>,
) -> Result<Option<usize>, BatchingError> {
    for input in inputs {
        let Some(axis) = input.batch_axis_position() else { continue };
        let r#type = input.value().r#type();
        let ArrayIrType::Array(array) = r#type.as_ref() else { unreachable!() };
        let Dimension::Static(actual) = array.shape().dimensions()[axis] else {
            return Err(BatchingError::UnsupportedOperation {
                message: "kernel batching requires a static extent for the batch grid axis".to_owned(),
            });
        };
        if let Some(expected) = size
            && expected != actual
        {
            return Err(BatchingError::MismatchedBatchSizes { expected, actual });
        }
        size = Some(actual);
    }
    Ok(size)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ASSERT_OPERATION_NAME, AddOperation, ArrayReference, ArrayReferenceDischarge, ArraySliceAxis, AssertOperation,
        AssertionError, AttachedRegions, Axis, Batch, BatchAxisSpecification, BatchedProgram, BatchingTracer,
        CALL_OPERATION_NAME, CallOperation, ComparisonDirection, Condition, ConditionOperation, DimensionAddOperation,
        DimensionValue, DimensionVariable, EffectClass, EmptyRegionDriver, GUARD_OPERATION_NAME, GuardOperation,
        Layout, MeshAxis, NegOperation, NestedTracingContext, ProgramBatchingOutputAxesPolicy, RecursiveBatchingDriver,
        ReferenceAddUpdate, ReferenceAtomicAddUpdate, ReferenceDischargeContext, ReferenceDischargeValue,
        ReferenceDischargeableOperation, ReferenceRead, ReferenceWrite, ReferenceWriteOperation, SCAN_OPERATION_NAME,
        ScanOperation, SemanticKeyEncoder, Shape, TiledLayout, Tracer,
    };

    use crate::authoring::{
        KernelCall, MappingExpression, ParameterWindow, accumulate, compare_dimension, dot, for_loop, mapped_call,
        scratch, tile_load, tile_store, whole_array_parameter, zeros,
    };
    use crate::calls::KERNEL_CALL_OPERATION_NAME;
    use crate::interpretation::{DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS, KernelDebugOptions};
    use crate::mappings::BoundaryPolicy;
    use crate::memory::{
        AsyncCopyOperation, MaskedLoadOperation, MaskedStoreOperation, WAIT_OPERATION_NAME, WaitOperation,
        WindowMaskOperation,
    };

    use super::*;

    /// Array IR values stored in kernel programs and passed to eager calls.
    type TestValue = ArrayIrValue<Array>;

    /// Builder for kernel programs with no extensions.
    type TestBuilder = ProgramBuilder<TestValue, KernelOperation>;

    /// Traces staged kernel calls and their surrounding array operations.
    type TestContext = TracingContext<TestValue, KernelOperation>;

    /// Evaluates portable kernel calls on host arrays.
    type TestEagerContext = EagerContext<TestValue, KernelOperation>;

    /// A packed array IR value with its mapped axis, if any.
    type TestBatch = ArrayIrBatch<TestValue>;

    /// Returns a kernel of `programs` grid points that copies an `f32` vector in place, one element per grid point in
    /// reverse order. This order has no affine proof, so qualification enumerates the grid.
    fn reversed_copy_definition(programs: usize) -> KernelDefinition {
        let call = mapped_call(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [programs]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(programs - 1) - MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| references[0].write(&references[0].read()?)).unwrap()
    }

    /// Returns an `f32` array type of the provided static `shape` placed on `dimensions` of a mesh with the explicit
    /// axes `x` and `y` and the manual axis `m`, each of extent 2.
    fn sharded_type(shape: &[usize], dimensions: Vec<ShardingDimension>) -> ArrayType {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        ArrayType::new_static(DataType::F32, shape.to_vec())
            .with_sharding(Sharding::new(mesh, dimensions).unwrap())
            .unwrap()
    }

    /// Returns a kernel over `f32[2]` items with a mapped input, a shared read-only input, a write-only output, and a
    /// read-write accumulator, whose body copies the input into the output and the shared input into the accumulator.
    fn copy_definition() -> KernelDefinition {
        let item = ArrayType::new_static(DataType::F32, [2]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(item.clone(), KernelParameterAccess::WriteOnly).unwrap(),
                whole_array_parameter(item, KernelParameterAccess::ReadWrite).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[2].write(&references[0].read()?)?;
            references[3].write(&references[1].read()?)
        })
        .unwrap()
    }

    /// Declares a copy between two whole arrays of the same type.
    fn copy_call(item: ArrayType) -> KernelCallOperation {
        KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(item, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap()
    }

    /// Copies one `i32` scalar from the input to the output.
    fn scalar_copy_definition() -> KernelDefinition {
        let call = copy_call(ArrayType::scalar(DataType::I32));
        KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap()
    }

    /// Declares a single write-only output whose initialization must be proved after batching.
    fn output_call(item: ArrayType) -> KernelCallOperation {
        let output = whole_array_parameter(item, KernelParameterAccess::WriteOnly).unwrap();
        KernelCallOperation::new(Grid::empty(), vec![output]).unwrap()
    }

    /// Builds a nested region that writes its second input into the reference passed as its first input.
    fn write_region(item: ArrayType) -> FlatProgram<TestEagerContext> {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(ArrayIrType::Reference(ReferenceType::new(item.clone())));
        let value = builder.add_input(ArrayIrType::Array(item));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
            .unwrap();
        builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()
    }

    /// Adds an `i32[2]` input to a read-write accumulator using only atomic updates on the accumulator.
    fn atomic_accumulator_definition() -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::ReadWrite).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| references[1].atomic_add_update(&references[0].read()?))
            .unwrap()
    }

    /// Copies one two-element integer vector between whole-array windows.
    fn vector_copy_definition() -> KernelDefinition {
        let call = copy_call(ArrayType::new_static(DataType::I32, [2]));
        KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap()
    }

    /// Builds an eager batching context with a static batch extent.
    fn batching_context(size: usize) -> BatchingContext<TestEagerContext, ArrayIrBatchingPolicy> {
        let extent = TestValue::Dimension(DimensionValue::constant(size).unwrap());
        BatchingContext::new(TestEagerContext::new(), extent)
    }

    /// Runs the batching rule directly on a call with its complete body and packed inputs.
    fn batch_call(
        context: &BatchingContext<TestEagerContext, ArrayIrBatchingPolicy>,
        definition: &KernelDefinition,
        inputs: &[TestBatch],
    ) -> Result<Vec<TestBatch>, BatchingError> {
        let callees = [Arc::new(definition.body().clone())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        KernelOperation::Call(definition.operation().clone()).batch(context, &driver, inputs)
    }

    /// Batches a mapped integer matrix and a replicated accumulator. Each item starts with the same accumulator.
    fn batch_replicated_accumulator(definition: &KernelDefinition) -> Result<Vec<TestBatch>, BatchingError> {
        let input = TestValue::Array(Array::matrix(3, 2, vec![1i32, 2, 3, 4, 5, 6]).unwrap());
        let accumulator = TestValue::Array(Array::vector(vec![10i32, 20]).unwrap());
        batch_call(
            &batching_context(3),
            definition,
            &[TestBatch::new(input, Some(0)).unwrap(), TestBatch::replicated(accumulator)],
        )
    }

    /// Runs a single-input kernel through eager batching and materializes its result with a leading batch axis.
    fn batch_array_call(
        definition: &KernelDefinition,
        input: TestValue,
        axis: BatchAxis,
        specification: BatchAxisSpecification<TestValue>,
    ) -> Result<TestValue, BatchingError> {
        TestEagerContext::new().batch(
            |input| {
                let input = ValueProjection::<ArrayType>::into_projected(input)?;
                let outputs = KernelCall::call_kernel(definition, &[input])?;
                Ok(outputs[0].clone().into_value())
            },
            input,
            axis,
            BatchAxis::from_position(0),
            specification,
        )
    }

    /// Stages a two-item batch through the caller's batching tracer. The kernels used here copy one array and
    /// preserve its batch axis, including when the input is replicated and the call can run once.
    fn stage_batched_copy(
        definition: &KernelDefinition,
        packed: ArrayType,
        axis: BatchAxis,
        sharding: ShardingDimension,
    ) -> FlatProgram<TestEagerContext> {
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let parent = inputs[0].context().clone();
                let extent = parent.lift(TestValue::Dimension(DimensionValue::constant(2)?))?;
                let context =
                    BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent).with_axis_sharding(sharding);
                let tracer = BatchingTracer::new(context, ArrayIrBatch::new(inputs[0].clone(), axis)?);
                let input = ValueProjection::<ArrayType>::into_projected(tracer)?;
                let outputs = KernelCall::call_kernel(definition, &[input])?;
                let output = outputs[0].clone().into_value().into_batch();
                assert_eq!(output.batch_axis(), axis);
                Ok(vec![output.into_value()])
            },
            vec![ArrayIrType::Array(packed)],
        )
        .unwrap();
        program
    }

    /// Applies the scalar copy's batching rule directly to an already packed input, without any work performed
    /// by the outer batching transform to materialize its result.
    fn stage_scalar_copy(
        packed: ArrayType,
        axis: BatchAxis,
        sharding: ShardingDimension,
    ) -> FlatProgram<TestEagerContext> {
        let definition = scalar_copy_definition();
        let callees = [Arc::new(definition.body().clone())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let parent = inputs[0].context().clone();
                let extent = parent.lift(TestValue::Dimension(DimensionValue::constant(2)?))?;
                let context =
                    BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent).with_axis_sharding(sharding);
                let input = ArrayIrBatch::new(inputs[0].clone(), axis)?;
                let operation: KernelOperation = KernelOperation::Call(definition.operation().clone());
                let outputs = operation.batch(&context, &driver, &[input])?;
                assert_eq!(outputs[0].batch_axis(), axis);
                Ok(outputs.into_iter().map(ArrayIrBatch::into_value).collect::<Vec<_>>())
            },
            vec![ArrayIrType::Array(packed)],
        )
        .unwrap();
        program
    }

    /// Batches a replicated scalar copy with a symbolic extent. The lower bound determines whether the kernel
    /// can safely execute once, independently of how many batch items the caller eventually supplies.
    fn stage_symbolic_copy(lower: usize) -> Result<FlatProgram<TestEagerContext>, ProgramError> {
        let definition = scalar_copy_definition();
        let callees = [Arc::new(definition.body().clone())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let extent = DimensionType::new("items", DimensionBounds::new(lower, Some(5)).unwrap());
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context =
                    BatchingContext::<_, ArrayIrBatchingPolicy>::new(inputs[0].context().clone(), inputs[0].clone());
                let input = ArrayIrBatch::replicated(inputs[1].clone());
                let operation: KernelOperation = KernelOperation::Call(definition.operation().clone());
                let outputs = operation.batch(&context, &driver, &[input])?;
                assert_eq!(outputs[0].batch_axis(), BatchAxis::replicated());
                Ok(outputs.into_iter().map(ArrayIrBatch::into_value).collect::<Vec<_>>())
            },
            vec![ArrayIrType::Dimension(extent), ArrayType::scalar(DataType::I32).into()],
        )?;
        Ok(program)
    }

    /// Builds a vector kernel that fails whenever its body executes. The access determines whether it writes a
    /// constant, copies a read-only input to a separate output, or updates its input in place.
    fn asserting_vector_definition(access: KernelParameterAccess) -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let mut parameters = vec![whole_array_parameter(vector.clone(), access).unwrap()];
        if access == KernelParameterAccess::ReadOnly {
            parameters.push(whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap());
        }
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let condition = context.lift(TestValue::Array(Array::scalar(false)?))?;
            context.bind(AssertOperation::<ArrayIrType>::new("must not execute"), vec![], &[condition])?;
            let value = match access {
                KernelParameterAccess::WriteOnly => context.lift(TestValue::Array(Array::vector(vec![1i32, 2])?))?,
                KernelParameterAccess::ReadOnly | KernelParameterAccess::ReadWrite => references[0].read()?,
            };
            references.last().unwrap().write(&value)
        })
        .unwrap()
    }

    /// Prepares a positive batch with three replicated inputs, so one unplaced call serves every item.
    fn replicated_copy_batch() -> PreparedKernelBatch<TestValue> {
        let input = TestBatch::replicated(TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        prepare_batched_inputs(&batching_context(2), &copy_definition(), vec![input; 3]).unwrap()
    }

    /// Packs two `f32[2]` items on the leading axis, placing the item dimension on `y`.
    fn mapped_copy_matrix(axis: ShardingDimension, elements: [f32; 4]) -> TestBatch {
        let r#type = sharded_type(&[2, 2], vec![axis, ShardingDimension::sharded(["y"])]);
        let matrix = Array::from_elements(r#type, &elements).unwrap();
        TestBatch::new(TestValue::Array(matrix), Some(0)).unwrap()
    }

    /// Places the mapped input of `copy_definition` on `x` and the two replicated items on `y`.
    fn placed_copy_inputs() -> [TestBatch; 3] {
        let mapped = mapped_copy_matrix(ShardingDimension::sharded(["x"]), [1.0, 2.0, 3.0, 4.0]);
        let item = sharded_type(&[2], vec![ShardingDimension::sharded(["y"])]);
        let shared = Array::from_elements(item.clone(), &[5f32, 6.0]).unwrap();
        let accumulator = Array::from_elements(item, &[7f32, 8.0]).unwrap();
        [mapped, TestBatch::replicated(TestValue::Array(shared)), TestBatch::replicated(TestValue::Array(accumulator))]
    }

    /// Packs the copy input by row and its accumulator by column on the same mesh axis. The second input
    /// stays shared across items.
    fn mapped_copy_inputs(placement: ShardingDimension) -> [TestBatch; 3] {
        let input = mapped_copy_matrix(placement.clone(), [1.0, 2.0, 3.0, 4.0]);
        let item = sharded_type(&[2], vec![ShardingDimension::sharded(["y"])]);
        let shared = Array::from_elements(item, &[5f32, 6.0]).unwrap();
        let accumulator_type = sharded_type(&[2, 2], vec![ShardingDimension::sharded(["y"]), placement]);
        let initial = Array::from_elements(accumulator_type, &[0f32; 4]).unwrap();
        let accumulator = TestBatch::new(TestValue::Array(initial), Some(1)).unwrap();
        [input, TestBatch::replicated(TestValue::Array(shared)), accumulator]
    }

    /// Prepares the placed copy, broadcasting the replicated accumulator onto the mapped input's batch axis.
    fn placed_copy_batch() -> PreparedKernelBatch<TestValue> {
        prepare_batched_inputs(&batching_context(2), &copy_definition(), placed_copy_inputs().into()).unwrap()
    }

    #[test]
    fn test_kernel_transform_error_display() {
        let error = ProgramError::MalformedProgram("missing entry region".to_owned());
        let kernel = KernelTransformError::from(KernelError::Program(error.clone()));
        let initialization = KernelTransformError::from(KernelInitializationError::Program(error));
        let batching = KernelTransformError::from(BatchingError::EmptyBatch);
        let unsupported =
            KernelTransformError::Unsupported { message: "batch axes must match every kernel parameter".to_owned() };
        assert_eq!(kernel.to_string(), "encountered malformed program: missing entry region");
        assert_eq!(initialization.to_string(), "encountered malformed program: missing entry region");
        assert_eq!(batching.to_string(), "encountered an empty batch");
        assert_eq!(
            unsupported.to_string(),
            "kernel transform is unsupported: batch axes must match every kernel parameter",
        );
    }

    #[test]
    fn test_kernel_transform_error_debug_equality_and_hash() {
        let error = ProgramError::MalformedProgram("missing entry region".to_owned());
        let kernel = KernelTransformError::Kernel(KernelError::Program(error.clone()));
        let initialization = KernelTransformError::Initialization(KernelInitializationError::Program(error));
        let batching = KernelTransformError::Batching(BatchingError::EmptyBatch);
        let unsupported =
            KernelTransformError::Unsupported { message: "batch axes must match every kernel parameter".to_owned() };
        assert_eq!(format!("{kernel:?}"), "Kernel(Program(MalformedProgram(\"missing entry region\")))");
        assert_eq!(
            format!("{initialization:?}"),
            "Initialization(Program(MalformedProgram(\"missing entry region\")))",
        );
        assert_eq!(format!("{batching:?}"), "Batching(EmptyBatch)");
        assert_eq!(
            format!("{unsupported:?}"),
            "Unsupported { message: \"batch axes must match every kernel parameter\" }",
        );

        assert_eq!(kernel, kernel.clone());
        assert_ne!(kernel, initialization);
        assert_ne!(batching, unsupported);
        let labels = HashMap::from([
            (kernel.clone(), "kernel"),
            (initialization.clone(), "initialization"),
            (batching.clone(), "batching"),
            (unsupported.clone(), "unsupported"),
        ]);
        assert_eq!(labels.get(&kernel), Some(&"kernel"));
        assert_eq!(labels.get(&initialization), Some(&"initialization"));
        assert_eq!(labels.get(&batching), Some(&"batching"));
        assert_eq!(labels.get(&unsupported), Some(&"unsupported"));
    }

    #[test]
    fn test_kernel_definition_mutated_inputs() {
        // Read-only inputs, unmutated read-write inputs, and trailing scalar prefetch inputs report `false`, while
        // write-only parameters have no call input slot and mutated read-write inputs (i.e., atomic or non-atomic)
        // report `true`.
        let scalar = ArrayType::scalar(DataType::I32);
        let call = mapped_call(
            Grid::empty(),
            vec![
                (scalar.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (scalar.clone(), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
                (scalar.clone(), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
                (scalar.clone(), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
                (scalar.clone(), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ],
            vec![scalar],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |(references, _, prefetch)| {
            let sum = references[0].context().bind(
                ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                vec![],
                &[references[0].read()?, references[2].read()?],
            )?;
            references[1].write(&sum[0])?;
            references[3].atomic_add_update(&prefetch[0])?;
            references[4].write(&prefetch[0])
        })
        .unwrap();
        assert_eq!(definition.mutated_inputs(), vec![false, false, true, true, false]);
    }

    #[test]
    fn test_kernel_definition_batched() {
        let batched = scalar_copy_definition().batched(3, &[Some(0), Some(0)], 3).unwrap();
        let operation = batched.operation();
        let vector = ArrayIrType::Array(ArrayType::new_static(DataType::I32, [3]));
        assert_eq!(operation.grid().axes(), &[GridAxis::parallel(3)]);
        assert_eq!(operation.input_types(), vec![vector.clone()]);
        assert_eq!(operation.output_types(), vec![vector]);
        for parameter in operation.parameters() {
            assert_eq!(parameter.mapping().block_shape(), &[1]);
            assert_eq!(parameter.mapping().tiling_axes(), Some(vec![Some(0)]));
        }
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:dimension<batch ∈ [0, 3)> .
                let %3:i32[] = reference_read [transforms=[index(axis=0, index=0)]] %0
                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                in ()"},
        );
        let input = Array::vector(vec![2i32, 5, 9]).unwrap();
        assert_eq!(batched.interpret(vec![input.clone()], 3), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_batched_shared_read_only() {
        let batched = scalar_copy_definition().batched(3, &[None, Some(0)], 3).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]>, %1:ref<i32[1]>, %2:dimension<batch ∈ [0, 3)> .
                let %3:i32[] = reference_read %0
                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                in ()"},
        );
        let input = Array::scalar(7i32).unwrap();
        assert_eq!(batched.interpret(vec![input], 3), Ok(vec![Array::vector(vec![7i32, 7, 7]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_batched_empty() {
        let batched = scalar_copy_definition().batched(0, &[Some(0), Some(0)], 0).unwrap();
        assert_eq!(batched.operation().grid().axes(), &[GridAxis::parallel(0)]);
        assert_eq!(batched.operation().parameters()[0].mapping().boundary_policy(), BoundaryPolicy::InBounds);
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:dimension<0> .
                let %3:i32[] = reference_read [transforms=[index(axis=0, index=0)]] %0
                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                in ()"},
        );
        let input = Array::vector(Vec::<i32>::new()).unwrap();
        assert_eq!(batched.interpret(vec![input.clone()], 0), Ok(vec![input.clone()]));

        // The only order has no bindings and returns the empty output even with a zero step budget.
        let options = KernelDebugOptions::new().with_maximum_programs(0).with_maximum_steps(0);
        let orders = batched.interpret_interleavings(vec![input.clone()], &options, 1).unwrap();
        assert_eq!(orders.len(), 1);
        assert!(orders[0].order().is_empty());
        assert!(orders[0].trace().is_empty());
        assert_eq!(orders[0].result(), &Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_batched_tile_load_and_store() {
        // Each item keeps its dynamic tile starts and the masked final tile after the static batch selection.
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let call = mapped_call(
            Grid::new(vec![GridAxis::sequential(2)]).unwrap(),
            vec![
                (vector.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (vector, KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let tile = tile_load(context, &references[0], [2], std::slice::from_ref(&coordinates[0]), -1i32)?;
            tile_store(context, &references[1], [2], std::slice::from_ref(&coordinates[0]), &tile)
        })
        .unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 3]>, %1:ref<i32[1, 3]>, \
                    %2:dimension<program_0 ∈ [0, 2)>, %3:dimension<batch ∈ [0, 2)> .
                let %4:dimension<2> = const 2
                    %5:dimension<program_0 * 2 ∈ [0, 3)> = dimension_mul %2 %4
                    %6:i32[] = const -1
                    %7:i32[2] = tile_load \
                        [block_shape=[2], boundary=Masked, transforms=[index(axis=0, index=0)]] %0 %5 %6
                    %8:dimension<2> = const 2
                    %9:dimension<program_0 * 2 ∈ [0, 3)> = dimension_mul %2 %8
                    () = tile_store \
                        [block_shape=[2], boundary=Masked, transforms=[index(axis=0, index=0)]] %1 %9 %7
                in ()"
            },
        );
        let source =
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let destination = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[0i32; 6]).unwrap();
        assert_eq!(batched.interpret(vec![source.clone(), destination], 10), Ok(vec![source]));
    }

    #[test]
    fn test_kernel_definition_batched_scratch() {
        // Scratch stays private to each invocation and retains the original item shape.
        let call = copy_call(ArrayType::new_static(DataType::I32, [2]));
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let local = scratch::<i32, _>(references[0].context(), [2], 4)?;
            local.write(&references[0].read()?)?;
            references[1].write(&local.read()?)
        })
        .unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 2]>, %1:ref<i32[1, 2]>, %2:dimension<batch ∈ [0, 2)> .
                let %3:ref<i32[2]> = scratch [alignment=4]
                    %4:i32[2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                    () = reference_write %3 %4
                    %5:i32[2] = reference_read %3
                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %5
                in ()"
            },
        );
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[10i32, 20, 30, 40]).unwrap();
        assert_eq!(batched.interpret(vec![input.clone()], 10), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_batched_independent_copy_transforms() {
        let call = copy_call(ArrayType::new_static(DataType::I32, [2]));
        let mut builder = TestBuilder::new();
        let source = builder.add_input(call.parameters()[0].body_type());
        let destination = builder.add_input(call.parameters()[1].body_type());
        let selection = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] };
        let token = builder
            .add_instruction(
                AsyncCopyOperation::new()
                    .with_source_transforms(vec![selection.clone()])
                    .with_destination_transforms(vec![selection]),
                vec![],
                vec![source, destination],
                None,
            )
            .unwrap()[0];
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let body = builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let batched = definition.batched(3, &[Some(0), Some(1)], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 2]>, %1:ref<i32[2, 1]>, %2:dimension<batch ∈ [0, 3)> .
                let %3:ref<token[]> = async_copy [
                    source_transforms=[index(axis=0, index=0), slice(axes=[0:2])],
                    destination_transforms=[index(axis=1, index=0), slice(axes=[0:2])],
                ] %0 %1
                    () = wait %3
                in ()"},
        );
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let output =
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 3, 5, 2, 4, 6]).unwrap();
        assert_eq!(batched.interpret(vec![input], 10), Ok(vec![output]));
    }

    #[test]
    fn test_kernel_definition_batched_window_masks() {
        // Selecting the unit batch axis restores the per-item mask that proves the entire output is initialized.
        let call = output_call(ArrayType::new_static(DataType::I32, [2]));
        let mut builder = TestBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let value = builder.add_constant(TestValue::Array(Array::vector(vec![5i32, 7]).unwrap()));
        let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
        builder
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let batched = definition.batched(2, &[Some(0)], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 2]>, %1:dimension<batch ∈ [0, 2)> .
                let %2:bool[2] = window_mask [transforms=[index(axis=0, index=0)]] %0
                    %3:i32[2] = const [5, 7]
                    () = masked_store [transforms=[index(axis=0, index=0)]] %0 %3 %2
                in ()"},
        );
        assert_eq!(
            batched.interpret(vec![], 10),
            Ok(vec![Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[5i32, 7, 5, 7]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_batched_sliced_window_mask() {
        // The mask and store must select the same prefix after the batch axis has been removed.
        let call = output_call(ArrayType::new_static(DataType::I32, [3]));
        let prefix = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] };
        let tail = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(2, 1, 1)] };
        let mut builder = TestBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let prefix_value = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
        let tail_value = builder.add_constant(TestValue::Array(Array::vector(vec![9i32]).unwrap()));
        let mask = builder
            .add_instruction(
                WindowMaskOperation::new().with_transforms(vec![prefix.clone()]),
                vec![],
                vec![output],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(
                MaskedStoreOperation::new().with_transforms(vec![prefix]),
                vec![],
                vec![output, prefix_value, mask],
                None,
            )
            .unwrap();
        builder
            .add_instruction(
                ReferenceWriteOperation::new().with_transforms(vec![tail]),
                vec![],
                vec![output, tail_value],
                None,
            )
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let batched = definition.batched(2, &[Some(0)], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 3]>, %1:dimension<batch ∈ [0, 2)> .
                let %2:bool[2] = window_mask [transforms=[index(axis=0, index=0), slice(axes=[0:2])]] %0
                    %3:i32[2] = const [1, 2]
                    %4:i32[1] = const [9]
                    () = masked_store [transforms=[index(axis=0, index=0), slice(axes=[0:2])]] %0 %3 %2
                    () = reference_write [transforms=[index(axis=0, index=0), slice(axes=[2:3])]] %0 %4
                in ()"},
        );
        let expected =
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 9, 1, 2, 9]).unwrap();
        assert_eq!(batched.interpret(vec![], 10), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_batched_masked_edge_tiles() {
        // The final tile of each item has only one valid element on both the read and write paths.
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::Masked,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let call = mapped_call(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (vector.clone(), KernelParameterAccess::ReadOnly, window.clone()),
                (vector, KernelParameterAccess::WriteOnly, window),
            ],
            vec![],
        )
        .unwrap();
        let mut builder = TestBuilder::new();
        let source = builder.add_input(call.parameters()[0].body_type());
        let destination = builder.add_input(call.parameters()[1].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let fallback = builder.add_constant(TestValue::Array(Array::vector(vec![0i32, 0]).unwrap()));
        let source_mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![source], None).unwrap()[0];
        let tile = builder
            .add_instruction(MaskedLoadOperation::new(), vec![], vec![source, source_mask, fallback], None)
            .unwrap()[0];
        let negated =
            builder.add_instruction(ArrayOperation::Neg(NegOperation::new()), vec![], vec![tile], None).unwrap()[0];
        let destination_mask =
            builder.add_instruction(WindowMaskOperation::new(), vec![], vec![destination], None).unwrap()[0];
        builder
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![destination, negated, destination_mask], None)
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder; 3], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 2]>, %1:ref<i32[1, 2]>, \
                    %2:dimension<program_0 ∈ [0, 2)>, %3:dimension<batch ∈ [0, 2)> .
                let %4:bool[2] = window_mask [transforms=[index(axis=0, index=0)]] %0
                    %5:i32[2] = const [0, 0]
                    %6:i32[2] = masked_load [transforms=[index(axis=0, index=0)]] %0 %4 %5
                    %7:i32[2] = neg %6
                    %8:bool[2] = window_mask [transforms=[index(axis=0, index=0)]] %1
                    () = masked_store [transforms=[index(axis=0, index=0)]] %1 %7 %8
                in ()"
            },
        );
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let expected =
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[-1i32, -2, -3, -4, -5, -6]).unwrap();
        assert_eq!(batched.interpret(vec![input], 10), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_batched_nested() {
        // The two batch coordinates select the input by column and the output by row.
        let definition = scalar_copy_definition();
        let once = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let twice = once.batched(3, &[Some(1), Some(0)], 10).unwrap();
        assert_eq!(twice.operation().grid().axes(), &[GridAxis::parallel(2), GridAxis::parallel(3)]);
        assert_eq!(twice.operation().parameters()[0].mapping().tiling_axes(), Some(vec![Some(0), Some(1)]));
        assert_eq!(twice.operation().parameters()[1].mapping().tiling_axes(), Some(vec![Some(1), Some(0)]));
        assert_eq!(
            twice.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 1]>, %1:ref<i32[1, 1]>, \
                    %2:dimension<batch ∈ [0, 2)>, %3:dimension<batch ∈ [0, 3)> .
                let %4:i32[] = reference_read [transforms=[index(axis=1, index=0), index(axis=0, index=0)]] %0
                    () = reference_write [transforms=[index(axis=0, index=0), index(axis=0, index=0)]] %1 %4
                in ()"
            },
        );
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let expected =
            Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[1i32, 4, 2, 5, 3, 6]).unwrap();
        assert_eq!(twice.interpret(vec![input.clone()], 10), Ok(vec![expected.clone()]));

        // Nesting the ordinary batching rule must produce the same transpose.
        let eager = TestEagerContext::new();
        let nested_output = eager
            .batch(
                |outer| {
                    let context = outer.context().clone();
                    Ok(context.batch(
                        |inner| {
                            let input = ValueProjection::<ArrayType>::into_projected(inner)?;
                            let outputs = KernelCall::call_kernel(&definition, &[input])?;
                            Ok(outputs[0].clone().into_value())
                        },
                        outer,
                        BatchAxis::from_position(0),
                        BatchAxis::from_position(0),
                        None,
                    )?)
                },
                TestValue::Array(input),
                BatchAxis::from_position(1),
                BatchAxis::from_position(0),
                None,
            )
            .unwrap();
        assert_eq!(nested_output, TestValue::Array(expected));
    }

    #[test]
    fn test_kernel_definition_batched_condition() {
        // Only the first tile along the reduction axis initializes its batch item's accumulator.
        let grid = Grid::new(vec![
            GridAxis::parallel(1).with_name("i").unwrap(),
            GridAxis::parallel(1).with_name("j").unwrap(),
            GridAxis::sequential(2).with_name("k").unwrap(),
        ])
        .unwrap();
        let window = |axes: [usize; 2]| ParameterWindow::BlockIndices {
            block_shape: vec![2, 2],
            boundary: BoundaryPolicy::InBounds,
            indices: axes.into_iter().map(MappingExpression::GridCoordinate).collect(),
        };
        let call = mapped_call(
            grid,
            vec![
                (ArrayType::new_static(DataType::F32, [2, 4]), KernelParameterAccess::ReadOnly, window([0, 2])),
                (ArrayType::new_static(DataType::F32, [4, 2]), KernelParameterAccess::ReadOnly, window([2, 1])),
                (ArrayType::new_static(DataType::F32, [2, 2]), KernelParameterAccess::WriteOnly, window([0, 1])),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let first = compare_dimension(context, &coordinates[2], ComparisonDirection::Equal, 0)?;
            let carried = first.condition(
                |values: Vec<Tracer<NestedTracingContext<TestContext>>>| {
                    values[0].write(&zeros::<f32, _>(values[0].context(), [2, 2])?)?;
                    Ok(values)
                },
                Ok,
                vec![references[2].clone()],
            )?;
            let left = references[0].read()?;
            let right = references[1].read()?;
            accumulate(context, &carried[0], &dot(&left, &right)?, BoundaryPolicy::InBounds)
        })
        .unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0), Some(0)], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<f32[1, 2, 2]>, %1:ref<f32[1, 2, 2]>, %2:ref<f32[1, 2, 2]>, \
                    %3:dimension<0>, %4:dimension<0>, %5:dimension<program_2 ∈ [0, 2)>, \
                    %6:dimension<batch ∈ [0, 2)> .
                let %7:dimension<0> = const 0
                    %8:bool[] = compare [direction=Equal] %5 %7
                    () = condition %8 %2 [
                        true={
                            lambda %0:ref<f32[1, 2, 2]> .
                            let %1:f32[2, 2] = zero [type=f32[2, 2]]
                                () = reference_write [transforms=[index(axis=0, index=0)]] %0 %1
                            in ()
                        },
                        false={
                            lambda %0:ref<f32[1, 2, 2]> .
                            in ()
                        },
                    ]
                    %9:f32[2, 2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                    %10:f32[2, 2] = reference_read [transforms=[index(axis=0, index=0)]] %1
                    %11:f32[2, 2] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %9 %10
                    () = reference_add_update [transforms=[index(axis=0, index=0)]] %2 %11
                in ()"
            },
        );
        let left = Array::from_elements(
            ArrayType::new_static(DataType::F32, [2, 2, 4]),
            &[
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, // Batch item 0.
                2.0, 0.0, 1.0, 3.0, 0.0, 1.0, 2.0, 4.0, // Batch item 1.
            ],
        )
        .unwrap();
        let right = Array::from_elements(
            ArrayType::new_static(DataType::F32, [2, 4, 2]),
            &[
                1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 2.0, // Batch item 0.
                1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0, 0.0, // Batch item 1.
            ],
        )
        .unwrap();
        let expected = Array::from_elements(
            ArrayType::new_static(DataType::F32, [2, 2, 2]),
            &[
                4.0f32, 13.0, 12.0, 29.0, // Batch item 0.
                8.0, 5.0, 11.0, 6.0, // Batch item 1.
            ],
        )
        .unwrap();
        assert_eq!(batched.interpret(vec![left, right], 10), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_batched_shared_condition_branches() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let output = whole_array_parameter(vector.clone(), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![output.clone(), output]).unwrap();
        let mut builder = TestBuilder::new();
        let rows = builder.add_input(call.parameters()[0].body_type());
        let columns = builder.add_input(call.parameters()[1].body_type());
        let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
        let value = builder.add_constant(TestValue::Array(Array::vector(vec![7i32, 9]).unwrap()));
        let branch = builder.import_program(write_region(vector));
        for reference in [rows, columns] {
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![branch, branch],
                    vec![predicate, reference, value],
                    None,
                )
                .unwrap();
        }
        let body = builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let batched = definition.batched(3, &[Some(0), Some(1)], 3).unwrap();

        // Both arms share one rewritten region per condition. The second condition selects a different batch axis
        // and therefore needs a separate rewrite of the same original region.
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 2]>, %1:ref<i32[2, 1]>, %2:dimension<batch ∈ [0, 3)> .
                let %3:bool[] = const true
                    %4:i32[2] = const [7, 9]
                    () = condition %3 %0 %4 [
                        true=^0={
                            lambda %0:ref<i32[1, 2]>, %1:i32[2] .
                            let () = reference_write [transforms=[index(axis=0, index=0)]] %0 %1
                            in ()
                        },
                        false=^0,
                    ]
                    () = condition %3 %1 %4 [
                        true=^1={
                            lambda %0:ref<i32[2, 1]>, %1:i32[2] .
                            let () = reference_write [transforms=[index(axis=1, index=0)]] %0 %1
                            in ()
                        },
                        false=^1,
                    ]
                in ()"
            },
        );
        let rows = Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[7i32, 9, 7, 9, 7, 9]).unwrap();
        let columns =
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[7i32, 7, 7, 9, 9, 9]).unwrap();
        assert_eq!(batched.interpret(vec![], 3), Ok(vec![rows, columns]));
    }

    #[test]
    fn test_kernel_definition_batched_while() {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::I32, [3]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context().clone();
            let initial = context.lift(TestValue::Array(Array::scalar(0i32)?))?;
            let carried = for_loop(&context, 0..2, vec![references[0].clone(), initial], |index, values| {
                let loop_context = index.context().clone();
                let element = values[0].read_through(
                    &[ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }],
                    std::slice::from_ref(&index),
                )?;
                let sum = loop_context.bind(AddOperation::new(), vec![], &[values[1].clone(), element])?.remove(0);
                Ok(vec![values[0].clone(), sum])
            })?;
            // Reading the last element through the loop result requires the batch axis to survive the loop.
            let last = carried[0].read_through(
                &[ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(2) }],
                &[],
            )?;
            let sum = context.bind(AddOperation::new(), vec![], &[carried[1].clone(), last])?.remove(0);
            references[1].write(&sum)
        })
        .unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 3]>, %1:ref<i32[1]>, %2:dimension<batch ∈ [0, 2)> .
                let %3:i64[] = const 0
                    %4:i32[] = const 0
                    %5:i64[], %6:ref<i32[1, 3]>, %7:i32[] = while [iteration_bound=2] %3 %0 %4 [
                        condition={
                            lambda %0:i64[], %1:ref<i32[1, 3]>, %2:i32[] .
                            let %3:i64[] = const 2
                                %4:bool[] = compare [direction=LessThan] %0 %3
                            in (%4)
                        },
                        body={
                            lambda %0:i64[], %1:ref<i32[1, 3]>, %2:i32[] .
                            let %3:i32[] = reference_read \
                                    [transforms=[index(axis=0, index=0), index(axis=0, index=dynamic)]] %1 %0
                                %4:i32[] = add %2 %3
                                %5:i64[] = const 1
                                %6:i64[] = add %0 %5
                            in (%6, %1, %4)
                        },
                    ]
                    %8:i32[] = reference_read [transforms=[index(axis=0, index=0), index(axis=0, index=2)]] %6
                    %9:i32[] = add %7 %8
                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %9
                in ()"
            },
        );
        let input =
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 3, 10, 20, 30]).unwrap();
        let expected = Array::vector(vec![6i32, 60]).unwrap();
        assert_eq!(batched.interpret(vec![input], 10), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_batched_shared_atomic_read_write() {
        let definition = atomic_accumulator_definition();
        let batched = definition.batched(3, &[Some(0), None], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 2]>, %1:ref<i32[2]>, %2:dimension<batch ∈ [0, 3)> .
                let %3:i32[2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                    () = reference_atomic_add_update %1 %3
                in ()"
            },
        );
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let initial = Array::vector(vec![10i32, 20]).unwrap();
        let expected = Array::vector(vec![19i32, 32]).unwrap();
        assert_eq!(batched.interpret(vec![input, initial], 10), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_batched_shared_unmutated_read_write() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[0].read()?, references[1].read()?];
            let sum = references[0].context().bind(AddOperation::new(), vec![], &inputs)?;
            references[2].write(&sum[0])
        })
        .unwrap();

        // Every item reads the same vector. The read-write result retains its original shape and value.
        assert_eq!(definition.mutated_inputs(), vec![false, false]);
        let batched = definition.batched(2, &[Some(0), None, Some(0)], 2).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 2]>, %1:ref<i32[2]>, %2:ref<i32[1, 2]>, %3:dimension<batch ∈ [0, 2)> .
                let %4:i32[2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                    %5:i32[2] = reference_read %1
                    %6:i32[2] = add %4 %5
                    () = reference_write [transforms=[index(axis=0, index=0)]] %2 %6
                in ()"},
        );
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[1i32, 2, 3, 4]).unwrap();
        let shared = Array::vector(vec![10i32, 20]).unwrap();
        let expected =
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[11i32, 22, 13, 24]).unwrap();
        assert_eq!(batched.interpret(vec![input, shared.clone()], 2), Ok(vec![shared, expected]));
    }

    #[test]
    fn test_kernel_definition_batched_rejects_shared_writes() {
        let copy = scalar_copy_definition();
        assert!(matches!(
            copy.batched(2, &[Some(0), None], 2),
            Err(KernelTransformError::Unsupported { message })
                if message == "writable parameter 1 requires a mapped batch axis",
        ));

        let item = ArrayType::scalar(DataType::I32);
        let parameter = whole_array_parameter(item, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call.clone(), |(references, _)| references[0].write(&references[0].read()?))
                .unwrap();
        assert!(matches!(
            definition.batched(2, &[None], 2),
            Err(KernelTransformError::Unsupported { message })
                if message == "writable parameter 0 requires a mapped batch axis",
        ));

        // An atomic accumulation can still race with another item's ordinary read.
        let mixed: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let current = references[0].read()?;
            references[0].atomic_add_update(&current)
        })
        .unwrap();
        assert!(matches!(
            mixed.batched(2, &[None], 2),
            Err(KernelTransformError::Unsupported { message })
                if message == "writable parameter 0 requires a mapped batch axis",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_invalid_axes() {
        let definition = scalar_copy_definition();

        // Explicit axes cover every parameter, including the output with no corresponding call input.
        assert!(matches!(
            definition.batched(2, &[Some(0)], 2),
            Err(KernelTransformError::Unsupported { message })
                if message == "batch axes must match every kernel parameter",
        ));
        assert!(matches!(
            definition.batched(2, &[Some(0), Some(0), None], 2),
            Err(KernelTransformError::Unsupported { message })
                if message == "batch axes must match every kernel parameter",
        ));
        assert!(matches!(
            definition.batched(2, &[Some(0), Some(2)], 2),
            Err(KernelTransformError::Batching(BatchingError::Type(TypeError::Invalid { message })))
                if message == "cannot insert dimension at index 2 for rank-0 array type",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_scalar_prefetch() {
        let scalar = ArrayType::scalar(DataType::I32);
        let call = mapped_call(
            Grid::empty(),
            vec![(scalar.clone(), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray)],
            vec![scalar],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace_with_prefetch(call, |(references, _, prefetch)| references[0].write(&prefetch[0]))
                .unwrap();
        assert!(matches!(
            definition.batched(2, &[Some(0)], 2),
            Err(KernelTransformError::Unsupported { message })
                if message == "scalar prefetched inputs must be specialized before batching",
        ));

        // Specialization leaves one constant in the body and no scalar input to map.
        let specialized = definition.specialize_prefetch(&[Array::scalar(7i32).unwrap()]).unwrap();
        let batched = specialized.batched(2, &[Some(0)], 2).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1]>, %1:dimension<batch ∈ [0, 2)> .
                let %2:i32[] = const 7
                    () = reference_write [transforms=[index(axis=0, index=0)]] %0 %2
                in ()"},
        );
        assert_eq!(batched.interpret(vec![], 2), Ok(vec![Array::vector(vec![7i32, 7]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_batched_rejects_mapped_layout() {
        let tiled_type = ArrayType::new_static(DataType::I32, [2, 2])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let parameter = whole_array_parameter(tiled_type, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[0].write(&references[0].read()?)).unwrap();
        assert!(matches!(
            definition.batched(2, &[Some(0)], 2),
            Err(KernelTransformError::Unsupported { message })
                if message == "mapped parameter 0 has an explicit layout",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_rejects_mapped_call_input() {
        // A call has no reference access path on which to prepend the batch selection.
        let scalar = ArrayType::scalar(DataType::I32);
        let call = output_call(scalar.clone());
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(call.parameters()[0].body_type());
        let value = builder.add_constant(TestValue::Array(Array::scalar(7i32).unwrap()));
        let callee = builder.import_program(write_region(scalar));
        builder.add_instruction(CallOperation::new(0), vec![callee], vec![reference, value], None).unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        assert!(matches!(
            definition.batched(2, &[Some(0)], 10),
            Err(KernelTransformError::Unsupported { message })
                if message == format!(
                    "operation `{CALL_OPERATION_NAME}` uses mapped reference input 0 outside a reference access",
                ),
        ));
    }

    #[test]
    fn test_kernel_definition_batched_rejects_aliased_scan_output() {
        // The scan forwards its mapped reference through an aliased output even though the caller drops it.
        let call = output_call(ArrayType::scalar(DataType::I32));
        let mut step = TestBuilder::new();
        step.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = step.add_input(call.parameters()[0].body_type());
        let constant = step.add_constant(TestValue::Array(Array::scalar(7i32).unwrap()));
        step.add_instruction(ReferenceWriteOperation::new(), vec![], vec![carry, constant], None).unwrap();
        let step = step
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![carry], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(call.parameters()[0].body_type());
        let step = builder.import_program(step);
        builder.add_instruction(ScanOperation::new(1, 2usize), vec![step], vec![reference], None).unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        assert!(matches!(
            definition.batched(2, &[Some(0)], 10),
            Err(KernelTransformError::Unsupported { message })
                if message == format!(
                    "operation `{SCAN_OPERATION_NAME}` forwards a mapped reference input through an aliased output",
                ),
        ));
    }

    #[test]
    fn test_kernel_definition_batched_unverified() {
        // The original launch fits the staging budget. Adding a second item defers the executable proof to a
        // consumer with a larger budget and keeps the ordered assertion on the call.
        let programs = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS / 2 + 1;
        let definition = reversed_copy_definition(programs);
        assert!(!definition.operation().effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(
            definition.batched(2, &[Some(0)], DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS).map(|_| ()),
            Err(KernelTransformError::Initialization(KernelInitializationError::QualificationLimit {
                programs: 2 * programs,
                maximum: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            })),
        );
        let batched = definition.batched_unverified(2, &[Some(0)]).unwrap();
        assert!(batched.operation().effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(validate_kernel_call(&batched), Ok(()));
        assert_eq!(VerifiedKernel::new(&batched, 2 * programs).map(|_| ()), Ok(()));
    }

    #[test]
    fn test_kernel_definition_batched_inputs() {
        // The packed columns become independent items and the write-only result stacks them on its leading axis.
        let definition = vector_copy_definition();
        let input = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
        let mapped = TestBatch::new(TestValue::Array(input.clone()), Some(1)).unwrap();
        let (batched, axes) = definition.batched_inputs(&[mapped], 3).unwrap();
        assert_eq!(axes, vec![Some(0)]);
        assert_eq!(
            batched.interpret(vec![input], 3),
            Ok(vec![Array::matrix(3, 2, vec![1i32, 4, 2, 5, 3, 6]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_batched_inputs_replicated() {
        // The call has three input slots and only two output slots. No batch axis is introduced.
        let definition = copy_definition();
        let input = TestBatch::replicated(TestValue::Array(Array::vector(vec![7f32, 9.0]).unwrap()));
        let (unmapped, axes) = definition.batched_inputs(&[input.clone(), input.clone(), input], 1).unwrap();
        assert_eq!(axes, vec![None, None]);
        assert_eq!(unmapped.semantic_key().unwrap(), definition.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_batched_inputs_replicated_qualification() {
        // An unchanged definition still needs an executable proof.
        let call = copy_call(ArrayType::new_static(DataType::I32, [2]));
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let input = TestBatch::replicated(TestValue::Array(Array::vector(vec![7i32, 9]).unwrap()));
        assert!(matches!(
            definition.batched_inputs(&[input], 1),
            Err(KernelTransformError::Initialization(KernelInitializationError::IncompleteBody { parameter: 1 })),
        ));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_rejects_packed_layout() {
        // Removing the mapped axis clears its layout. The packed signature must still reject that layout.
        let definition = vector_copy_definition();
        let layout = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let r#type = ArrayType::new_static(DataType::I32, [2, 3]).with_layout(layout);
        let input = Array::from_elements(r#type, &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let mapped = TestBatch::new(TestValue::Array(input), Some(1)).unwrap();
        assert!(matches!(
            definition.batched_inputs(&[mapped], 3),
            Err(KernelTransformError::Kernel(KernelError::Type(TypeError::Invalid { message })))
                if message == format!("`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature"),
        ));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_mismatched_extents() {
        let first = TestValue::Array(Array::matrix(2, 2, vec![1f32; 4]).unwrap());
        let shared = TestValue::Array(Array::vector(vec![0f32; 2]).unwrap());
        let last = TestValue::Array(Array::matrix(2, 3, vec![2f32; 6]).unwrap());
        let inputs = [
            TestBatch::new(first, Some(0)).unwrap(),
            TestBatch::replicated(shared),
            TestBatch::new(last, Some(1)).unwrap(),
        ];
        assert!(matches!(
            copy_definition().batched_inputs(&inputs, 3),
            Err(KernelTransformError::Unsupported { message })
                if message == "kernel inputs have different batch extents",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_rejects_dynamic_batch_extents() {
        let parent = TestContext::new();
        let items = DimensionVariable::new("items", DimensionBounds::new(0, Some(5)).unwrap());
        let shape = Shape::new(vec![Dimension::Dynamic(items), Dimension::Static(2)]);
        let values = parent.input(ArrayIrType::Array(ArrayType::new(DataType::I32, shape)));
        let mapped = ArrayIrBatch::new(values, Some(0)).unwrap();
        assert!(matches!(
            vector_copy_definition().batched_inputs(&[mapped], 1),
            Err(KernelTransformError::Unsupported { message })
                if message == "kernel batching requires a static extent for the batch grid axis",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_rejects_replicated_atomic_accumulator() {
        // Only explicit batching may share a mutated accumulator across items.
        let definition = atomic_accumulator_definition();
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let initial = Array::vector(vec![10i32, 20]).unwrap();
        let inputs = [
            ArrayIrBatch::new(TestValue::Array(input), Some(0)).unwrap(),
            ArrayIrBatch::replicated(TestValue::Array(initial)),
        ];
        assert_eq!(definition.mutated_inputs(), vec![false, true]);
        assert!(matches!(
            definition.batched_inputs(&inputs, 3),
            Err(KernelTransformError::Unsupported { message })
                if message == "writable parameter 1 requires a mapped batch axis",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_placed() {
        // Placement belongs to the packed call. The physical write-only result is unplaced, while a read-write
        // result preserves its input placement and mapped axis.
        let definition = copy_definition();
        let explicit = definition.batched(2, &[Some(0), None, Some(0), Some(1)], 4).unwrap().semantic_key().unwrap();
        for axis in ["x", "m"] {
            let placement = ShardingDimension::sharded([axis]);
            let inputs = mapped_copy_inputs(placement.clone());
            let (batched, axes) = definition.batched_inputs(&inputs, 4).unwrap();
            assert_eq!(axes, vec![Some(0), Some(1)]);
            let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
            assert_eq!(
                batched.operation().input_types(),
                vec![
                    ArrayIrType::Array(matrix.clone()),
                    ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2])),
                    ArrayIrType::Array(matrix.clone()),
                ],
            );
            assert_eq!(batched.semantic_key().unwrap(), explicit);

            // The host interpreter executes the placed arrays as ordinary host arrays.
            let values = inputs.map(|input| ValueProjection::<ArrayType>::into_projected(input.into_value()).unwrap());
            let accumulator_type = sharded_type(&[2, 2], vec![ShardingDimension::sharded(["y"]), placement]);
            let copied = Array::from_elements(matrix, &[1f32, 2.0, 3.0, 4.0]).unwrap();
            let updated = Array::from_elements(accumulator_type, &[5f32, 5.0, 6.0, 6.0]).unwrap();
            assert_eq!(batched.interpret(values.into(), 4), Ok(vec![copied, updated]));
        }
    }

    #[test]
    fn test_kernel_definition_batched_inputs_different_meshes() {
        let [mapped, shared, _] = placed_copy_inputs();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated]).unwrap();
        let other = ArrayType::new_static(DataType::F32, [2, 2]).with_sharding(sharding).unwrap();
        let values = TestValue::Array(Array::from_elements(other, &[0f32; 4]).unwrap());
        let accumulator = TestBatch::new(values, Some(0)).unwrap();
        assert!(matches!(
            copy_definition().batched_inputs(&[mapped, shared, accumulator], 4),
            Err(KernelTransformError::Kernel(KernelError::Type(TypeError::Invalid { message })))
                if message == format!("`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh"),
        ));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_unverified() {
        // The explicit size forms a batch even when every input is replicated.
        let definition = vector_copy_definition();
        let value = Array::vector(vec![3i32, 5]).unwrap();
        let inputs = [TestBatch::replicated(TestValue::Array(value.clone()))];
        let (repeated, axes) = definition.batched_inputs_unverified(&inputs, Some(2)).unwrap();
        assert_eq!(axes, vec![Some(0)]);
        assert_eq!(
            repeated.interpret(vec![value.clone()], 2),
            Ok(vec![Array::matrix(2, 2, vec![3i32, 5, 3, 5]).unwrap()]),
        );
        let (empty, axes) = definition.batched_inputs_unverified(&inputs, Some(0)).unwrap();
        assert_eq!(axes, vec![Some(0)]);
        assert_eq!(empty.operation().grid().axes()[0].extent(), &Dimension::Static(0));
        assert_eq!(empty.interpret(vec![value], 0), Ok(vec![Array::matrix(0, 2, Vec::<i32>::new()).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_unverified_mismatched_extent() {
        let definition = vector_copy_definition();
        let value = TestValue::Array(Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap());
        let input = TestBatch::new(value, Some(0)).unwrap();
        assert!(matches!(
            definition.batched_inputs_unverified(&[input], Some(3)),
            Err(KernelTransformError::Unsupported { message })
                if message == "kernel inputs have different batch extents",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_unverified_defers_qualification() {
        let call = output_call(ArrayType::scalar(DataType::I32));
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let (unverified, axes) = definition.batched_inputs_unverified::<TestValue>(&[], Some(2)).unwrap();
        assert_eq!(axes, vec![Some(0)]);
        assert!(matches!(
            VerifiedKernel::new(&unverified, 2),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        ));
    }

    #[test]
    fn test_kernel_operation_batch() {
        let definition = scalar_copy_definition();
        let value = TestValue::Array(Array::vector(vec![2i32, 5, 9]).unwrap());
        let axis = BatchAxis::from_position(0);
        let input = TestBatch::new(value.clone(), axis).unwrap();
        assert_eq!(
            batch_call(&batching_context(3), &definition, std::slice::from_ref(&input)),
            Ok(vec![input.clone()]),
        );
        assert_eq!(batch_array_call(&definition, value.clone(), axis, BatchAxisSpecification::default()), Ok(value));
    }

    #[test]
    fn test_kernel_operation_batch_portable_arrays() {
        // The projected array rule broadcasts a replicated scalar across the mapped input.
        let operation: KernelOperation = AddOperation::<ArrayType>::new().into();
        let input = TestValue::Array(Array::vector(vec![2i32, 5, 9]).unwrap());
        let offset = TestValue::Array(Array::scalar(4i32).unwrap());
        let axis = BatchAxis::from_position(0);
        let inputs = [TestBatch::new(input, axis).unwrap(), TestBatch::replicated(offset)];
        let expected = TestValue::Array(Array::vector(vec![6i32, 9, 13]).unwrap());
        assert_eq!(
            operation.batch(&batching_context(3), &EmptyRegionDriver, &inputs),
            Ok(vec![TestBatch::new(expected, axis).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_operation_batch_portable_dimensions() {
        // A first-class dimension is shared by all batch items.
        let left = DimensionValue::constant(2).unwrap();
        let right = DimensionValue::constant(5).unwrap();
        let operation: KernelOperation = DimensionAddOperation::new(&left.r#type(), &right.r#type()).unwrap().into();
        let inputs =
            [TestBatch::replicated(TestValue::Dimension(left)), TestBatch::replicated(TestValue::Dimension(right))];
        assert_eq!(
            operation.batch(&batching_context(3), &EmptyRegionDriver, &inputs),
            Ok(vec![TestBatch::replicated(TestValue::Dimension(DimensionValue::constant(7).unwrap()))]),
        );
    }

    #[test]
    fn test_kernel_operation_batch_rejects_standalone_assertions() {
        let assertion: KernelOperation = AssertOperation::<ArrayIrType>::new("expected true").into();
        let condition = TestBatch::replicated(TestValue::Array(Array::scalar(true).unwrap()));
        assert_eq!(
            assertion.batch(&batching_context(2), &EmptyRegionDriver, &[condition]),
            Err(BatchingError::UnsupportedOperation {
                message: format!("batching `{ASSERT_OPERATION_NAME}` in a kernel program is not supported"),
            }),
        );
    }

    #[test]
    fn test_kernel_operation_batch_requires_complete_call() {
        let wait: KernelOperation = KernelOperation::Wait(WaitOperation);
        let token = Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap();
        let input = TestBatch::replicated(TestValue::Reference(ArrayReference::new(token)));
        assert_eq!(
            wait.batch(&batching_context(2), &EmptyRegionDriver, &[input]),
            Err(BatchingError::UnsupportedOperation {
                message: format!(
                    "kernel operation `{WAIT_OPERATION_NAME}` must be batched through its complete kernel call",
                ),
            }),
        );
    }

    #[test]
    fn test_kernel_operation_batch_rejects_extra_regions() {
        let definition = scalar_copy_definition();
        let body = Arc::new(definition.body().clone());
        let callees = [body.clone(), body];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let input = TestBatch::replicated(TestValue::Array(Array::scalar(1i32).unwrap()));
        let operation = KernelOperation::Call(definition.operation().clone());
        assert_eq!(
            operation.batch(&batching_context(2), &driver, &[input]),
            Err(BatchingError::Program(ProgramError::MalformedProgram(format!(
                "operation `{KERNEL_CALL_OPERATION_NAME}` declares 1 region slots but 2 regions were attached",
            )))),
        );
    }

    #[test]
    fn test_kernel_operation_batch_replicated_symbolic_extent() {
        // A positive extent permits a single scalar call even though the grid requires static batch axes.
        let program = stage_symbolic_copy(1).unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<items ∈ [1, 5)>, %1:i32[] .
                let %2:i32[] = kernel_call [
                    grid=[],
                    parameter_0=read-only i32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                    parameter_1=write-only i32[] [] InBounds,
                    mapping_1={
                        lambda  .
                        in ()
                    },
                ] %1 [
                    body={
                        lambda %0:ref<i32[]>, %1:ref<i32[]> .
                        let %2:i32[] = reference_read %0
                            () = reference_write %1 %2
                        in ()
                    },
                ]
                in (%2)"},
        );
        let value = TestValue::Array(Array::scalar(13i32).unwrap());
        let extent = TestValue::Dimension(DimensionValue::constant(3).unwrap());
        assert_eq!(program.interpret(vec![extent, value.clone()]), Ok(vec![value]));

        // If the extent may be zero, executing one unbatched call would incorrectly run its body on an empty batch.
        assert_eq!(
            stage_symbolic_copy(0).unwrap_err(),
            ProgramError::custom(BatchingError::UnsupportedOperation {
                message: "kernel batching requires a static extent for the batch grid axis".to_owned(),
            }),
        );
    }

    #[test]
    fn test_kernel_operation_batch_replicated_atomic_read_write() {
        // Ordinary batching gives each item a private copy even when the accumulator admits atomic sharing.
        let definition = atomic_accumulator_definition();
        let expected = TestValue::Array(Array::matrix(3, 2, vec![11i32, 22, 13, 24, 15, 26]).unwrap());
        assert_eq!(
            batch_replicated_accumulator(&definition),
            Ok(vec![TestBatch::new(expected, BatchAxis::from_position(0)).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_operation_batch_replicated_read_write() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::ReadWrite).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].add_update(&references[0].read()?)).unwrap();
        let expected = TestValue::Array(Array::matrix(3, 2, vec![11i32, 22, 13, 24, 15, 26]).unwrap());
        assert_eq!(
            batch_replicated_accumulator(&definition),
            Ok(vec![TestBatch::new(expected, BatchAxis::from_position(0)).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_operation_batch_placed_inputs() {
        // Ordinary batching places the leading write-only result axis and leaves the accumulator axis in place.
        let definition = copy_definition();
        for axis in ["x", "m"] {
            let placement = ShardingDimension::sharded([axis]);
            let inputs = mapped_copy_inputs(placement.clone());
            let accumulator_type = sharded_type(&[2, 2], vec![ShardingDimension::sharded(["y"]), placement.clone()]);
            let copied_type = sharded_type(&[2, 2], vec![placement, ShardingDimension::Replicated]);
            let copied = Array::from_elements(copied_type, &[1f32, 2.0, 3.0, 4.0]).unwrap();
            let updated = Array::from_elements(accumulator_type, &[5f32, 5.0, 6.0, 6.0]).unwrap();
            assert_eq!(
                batch_call(&batching_context(2), &definition, &inputs),
                Ok(vec![
                    TestBatch::new(TestValue::Array(copied), Some(0)).unwrap(),
                    TestBatch::new(TestValue::Array(updated), Some(1)).unwrap(),
                ]),
            );
        }
    }

    #[test]
    fn test_kernel_operation_batch_threaded_extent() {
        let definition = scalar_copy_definition();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        let (_, staged) = TestContext::trace(
            |inputs: Vec<_>| {
                let input = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
                let outputs = KernelCall::call_kernel(&definition, &[input])?;
                Ok(vec![outputs[0].clone().into_value()])
            },
            vec![ArrayIrType::Array(scalar)],
        )
        .unwrap();
        assert_eq!(
            staged.to_string(),
            indoc! {"
                lambda %0:i32[][sharding={mesh<['x'=2:explicit]>, []}] .
                let %1:i32[] = kernel_call [
                    grid=[],
                    parameter_0=read-only i32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                    parameter_1=write-only i32[] [] InBounds,
                    mapping_1={
                        lambda  .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[]>, %1:ref<i32[]> .
                        let %2:i32[] = reference_read %0
                            () = reference_write %1 %2
                        in ()
                    },
                ]
                in (%1)"},
        );

        // Replaying the staged call threads the extent through the signature and places the write-only output.
        let batched = staged
            .batched_with_threaded_extent(
                DimensionType::from(Dimension::Static(2)),
                ShardingDimension::sharded(["x"]),
                &[BatchAxis::from_position(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap();
        assert_eq!(batched.output_axes(), &[BatchAxis::from_position(0)]);
        let (program, _) = batched.into_parts();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<2>, %1:i32[2][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] .
                let %2:i32[2] = kernel_call [
                    grid=[2:parallel],
                    identities=[0, 0, 0],
                    identity_0_bounds=[0, 2),
                    parameter_0=read-only i32[2] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<batch ∈ [0, 2)> .
                        in (%0)
                    },
                    parameter_1=write-only i32[2] [1] InBounds,
                    mapping_1={
                        lambda %0:dimension<batch ∈ [0, 2)> .
                        in (%0)
                    },
                ] %1 [
                    body={
                        lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:dimension<batch ∈ [0, 2)> .
                        let %3:i32[] = reference_read [transforms=[index(axis=0, index=0)]] %0
                            () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                        in ()
                    },
                ]
                    %3:i32[2][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] = reshard \
                        [sharding={mesh<['x'=2:explicit]>, [{'x'}]}] %2
                in (%0, %3)"
            },
        );
    }

    #[test]
    fn test_kernel_operation_batch_explicit_axis_sharding() {
        let definition = scalar_copy_definition();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let axis = ShardingDimension::sharded(["x"]);
        let sharding = Sharding::new(mesh.clone(), vec![axis.clone()]).unwrap();
        let packed = ArrayType::new_static(DataType::I32, [2]).with_sharding(sharding).unwrap();
        let program = stage_batched_copy(&definition, packed.clone(), BatchAxis::from_position(0), axis.clone());
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[2][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] .
                let %1:dimension<2> = const 2
                    %2:i32[2] = kernel_call [
                        grid=[2:parallel],
                        identities=[0, 0, 0],
                        identity_0_bounds=[0, 2),
                        parameter_0=read-only i32[2] [1] InBounds,
                        mapping_0={
                            lambda %0:dimension<batch ∈ [0, 2)> .
                            in (%0)
                        },
                        parameter_1=write-only i32[2] [1] InBounds,
                        mapping_1={
                            lambda %0:dimension<batch ∈ [0, 2)> .
                            in (%0)
                        },
                    ] %0 [
                        body={
                            lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:dimension<batch ∈ [0, 2)> .
                            let %3:i32[] = reference_read [transforms=[index(axis=0, index=0)]] %0
                                () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                            in ()
                        },
                    ]
                    %3:i32[2][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] = reshard \
                        [sharding={mesh<['x'=2:explicit]>, [{'x'}]}] %2
                in (%3)"
            },
        );

        // Replication leaves the scalar call unbatched. Materializing its output still places the axis on `x`.
        let scalar = ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        let input = TestValue::Array(Array::from_elements(scalar, &[11i32]).unwrap());
        let specification = BatchAxisSpecification::default()
            .with_extent(TestValue::Dimension(DimensionValue::constant(2).unwrap()))
            .with_sharding(axis);
        assert_eq!(
            batch_array_call(&definition, input, BatchAxis::replicated(), specification),
            Ok(TestValue::Array(Array::from_elements(packed, &[11i32, 11]).unwrap())),
        );
    }

    #[test]
    fn test_kernel_operation_batch_varying_manual_write_only() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        // Both explicit and manual batch placement must preserve the existing variation on `m`.
        for (axis, placed) in [
            ("x", "i32[2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, [{'x'}], varying_manual={'m'}}]"),
            ("m", "i32[2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, [{'m'}], varying_manual={'m'}}]"),
        ] {
            let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded([axis])])
                .unwrap()
                .with_varying_manual_axes(["m"])
                .unwrap();
            let packed = ArrayType::new_static(DataType::I32, [2]).with_sharding(sharding).unwrap();
            let program = stage_scalar_copy(packed, BatchAxis::from_position(0), ShardingDimension::Replicated);
            assert_eq!(
                program.to_string(),
                formatdoc! {"
                    lambda %0:{placed} .
                    let %1:dimension<2> = const 2
                        %2:i32[2][sharding={{mesh<['x'=2:explicit, 'm'=2:manual]>, \
                            [{{}}], varying_manual={{'m'}}}}] = kernel_call [
                            grid=[2:parallel],
                            identities=[0, 0, 0],
                            identity_0_bounds=[0, 2),
                            parameter_0=read-only i32[2] [1] InBounds,
                            mapping_0={{
                                lambda %0:dimension<batch ∈ [0, 2)> .
                                in (%0)
                            }},
                            parameter_1=write-only i32[2] [1] InBounds,
                            mapping_1={{
                                lambda %0:dimension<batch ∈ [0, 2)> .
                                in (%0)
                            }},
                        ] %0 [
                            body={{
                                lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:dimension<batch ∈ [0, 2)> .
                                let %3:i32[] = reference_read [transforms=[index(axis=0, index=0)]] %0
                                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                                in ()
                            }},
                        ]
                        %3:{placed} = broadcast [
                            output_type={placed},
                            output_axes=[0],
                        ] %2
                    in (%3)"},
            );
        }
    }

    #[test]
    fn test_kernel_operation_batch_manual_axis_after_explicit_axis() {
        // Lifting a reshard of the first result over the manual axis would produce an invalid manual target.
        // Both placements must survive the second batch, including the input's variation along `m`.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])
            .unwrap()
            .with_varying_manual_axes(["m"])
            .unwrap();
        let packed = ArrayType::new_static(DataType::I32, [2]).with_sharding(sharding).unwrap();
        let inner = stage_scalar_copy(packed, BatchAxis::from_position(0), ShardingDimension::Replicated);
        let (program, axes) = inner
            .batched_with_threaded_extent(
                DimensionType::from(Dimension::Static(2)),
                ShardingDimension::sharded(["m"]),
                &[BatchAxis::from_position(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(axes, vec![BatchAxis::from_position(0)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<2>, %1:i32[2, 2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, [{'m'}, {'x'}], \
                    varying_manual={'m'}}] .
                let %2:i32[2, 2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, [{}, {}], varying_manual={'m'}}] = \
                    kernel_call [
                    grid=[2:parallel, 2:parallel],
                    identities=[0, 1, 0, 1, 0, 1],
                    identity_0_bounds=[0, 2),
                    identity_1_bounds=[0, 2),
                    parameter_0=read-only i32[2, 2] [1, 1] InBounds,
                    mapping_0={
                        lambda %0:dimension<batch ∈ [0, 2)>, %1:dimension<batch ∈ [0, 2)> .
                        in (%1, %0)
                    },
                    parameter_1=write-only i32[2, 2] [1, 1] InBounds,
                    mapping_1={
                        lambda %0:dimension<batch ∈ [0, 2)>, %1:dimension<batch ∈ [0, 2)> .
                        in (%1, %0)
                    },
                ] %1 [
                    body={
                        lambda %0:ref<i32[1, 1]>, %1:ref<i32[1, 1]>, %2:dimension<batch ∈ [0, 2)>, %3:dimension<batch \
                            ∈ [0, 2)> .
                        let %4:i32[] = reference_read [transforms=[index(axis=0, index=0), index(axis=0, index=0)]] %0
                            () = reference_write [transforms=[index(axis=0, index=0), index(axis=0, index=0)]] %1 %4
                        in ()
                    },
                ]
                    %3:i32[2, 2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, [{'m'}, {}], varying_manual={'m'}}] \
                        = broadcast [
                        output_type=i32[2, 2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, [{'m'}, {}], \
                            varying_manual={'m'}}],
                        output_axes=[0, 1],
                    ] %2
                    %4:i32[2, 2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, [{'m'}, {'x'}], \
                        varying_manual={'m'}}] = broadcast [
                        output_type=i32[2, 2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, [{'m'}, {'x'}], \
                            varying_manual={'m'}}],
                        output_axes=[0, 1],
                    ] %3
                in (%0, %4)"
            },
        );
    }

    #[test]
    fn test_kernel_operation_batch_replicated_write_only() {
        // Preserve the shared mesh on the scalar result so the caller can place the materialized batch axis.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let scalar = ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        let program = stage_scalar_copy(scalar, BatchAxis::replicated(), ShardingDimension::sharded(["x"]));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, []}] .
                let %1:dimension<2> = const 2
                    %2:i32[] = kernel_call [
                        grid=[],
                        parameter_0=read-only i32[] [] InBounds,
                        mapping_0={
                            lambda  .
                            in ()
                        },
                        parameter_1=write-only i32[] [] InBounds,
                        mapping_1={
                            lambda  .
                            in ()
                        },
                    ] %0 [
                        body={
                            lambda %0:ref<i32[]>, %1:ref<i32[]> .
                            let %2:i32[] = reference_read %0
                                () = reference_write %1 %2
                            in ()
                        },
                    ]
                    %3:i32[][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, []}] = broadcast [
                        output_type=i32[][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, []}],
                        output_axes=[],
                    ] %2
                in (%3)"},
        );
    }

    #[test]
    fn test_kernel_operation_batch_mapped_qualification_budget() {
        // The new grid axis doubles the number of points that qualification must enumerate.
        let maximum = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS / 2;
        for (programs, deferred) in [(maximum, false), (maximum + 1, true)] {
            let last = programs - 1;
            let definition = reversed_copy_definition(programs);
            let packed = ArrayType::new_static(DataType::F32, [2, programs]);
            let program =
                stage_batched_copy(&definition, packed, BatchAxis::from_position(0), ShardingDimension::Replicated);
            assert_eq!(program.effects().classes().contains(EffectClass::OrderedAssertion), deferred);
            assert_eq!(
                program.to_string(),
                formatdoc! {"
                    lambda %0:f32[2, {programs}] .
                    let %1:dimension<2> = const 2
                        %2:f32[2, {programs}] = kernel_call [
                            grid=[{programs}:parallel, 2:parallel],
                            identities=[0, 1, 2, 1, 3],
                            identity_0_bounds=[0, {programs}),
                            identity_1_bounds=[0, 2),
                            identity_2_bounds=[0, {programs}),
                            identity_3_bounds=[0, {programs}),
                            parameter_0=read-write f32[2, {programs}] [1, 1] InBounds,
                            mapping_0={{
                                lambda %0:dimension<grid_axis_0 ∈ [0, {programs})>, %1:dimension<batch ∈ [0, 2)> .
                                let %2:dimension<{last}> = const {last}
                                    %3:dimension<{last} - grid_axis_0 ∈ [0, {programs})> = dimension_sub %2 %0
                                in (%1, %3)
                            }},
                        ] %0 [
                            body={{
                                lambda %0:ref<f32[1, 1]>, %1:dimension<program_0 ∈ [0, {programs})>, \
                                    %2:dimension<batch ∈ [0, 2)> .
                                let %3:f32[1] = reference_read [transforms=[index(axis=0, index=0)]] %0
                                    () = reference_write [transforms=[index(axis=0, index=0)]] %0 %3
                                in ()
                            }},
                        ]
                    in (%2)"},
            );
        }
    }

    #[test]
    fn test_kernel_operation_batch_replicated_qualification_budget() {
        // A positive replicated batch keeps the original grid and defers qualification at the original limit.
        let maximum = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
        for (programs, deferred) in [(maximum, false), (maximum + 1, true)] {
            let last = programs - 1;
            let definition = reversed_copy_definition(programs);
            let vector = ArrayType::new_static(DataType::F32, [programs]);
            let program =
                stage_batched_copy(&definition, vector, BatchAxis::replicated(), ShardingDimension::Replicated);
            assert_eq!(program.effects().classes().contains(EffectClass::OrderedAssertion), deferred);
            assert_eq!(
                program.to_string(),
                formatdoc! {"
                    lambda %0:f32[{programs}] .
                    let %1:dimension<2> = const 2
                        %2:f32[{programs}] = kernel_call [
                            grid=[{programs}:parallel],
                            identities=[0, 1, 2],
                            identity_0_bounds=[0, {programs}),
                            identity_1_bounds=[0, {programs}),
                            identity_2_bounds=[0, {programs}),
                            parameter_0=read-write f32[{programs}] [1] InBounds,
                            mapping_0={{
                                lambda %0:dimension<grid_axis_0 ∈ [0, {programs})> .
                                let %1:dimension<{last}> = const {last}
                                    %2:dimension<{last} - grid_axis_0 ∈ [0, {programs})> = dimension_sub %1 %0
                                in (%2)
                            }},
                        ] %0 [
                            body={{
                                lambda %0:ref<f32[1]>, %1:dimension<program_0 ∈ [0, {programs})> .
                                let %2:f32[1] = reference_read %0
                                    () = reference_write %0 %2
                                in ()
                            }},
                        ]
                    in (%2)"},
            );
        }
    }

    #[test]
    fn test_kernel_operation_batch_zero_inputs() {
        // With no input to map, the context alone supplies the extent of the new grid axis.
        let call = output_call(ArrayType::new_static(DataType::I32, [2]));
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(TestValue::Array(Array::vector(vec![3i32, 5])?))?;
            references[0].write(&value)
        })
        .unwrap();
        let repeated = TestValue::Array(Array::matrix(2, 2, vec![3i32, 5, 3, 5]).unwrap());
        assert_eq!(
            batch_call(&batching_context(2), &definition, &[]),
            Ok(vec![TestBatch::new(repeated, BatchAxis::from_position(0)).unwrap()]),
        );

        // An empty batch skips the body, including the assertion that fails on every execution.
        let failing = asserting_vector_definition(KernelParameterAccess::WriteOnly);
        let empty = TestValue::Array(Array::matrix(0, 2, Vec::<i32>::new()).unwrap());
        assert_eq!(
            batch_call(&batching_context(0), &failing, &[]),
            Ok(vec![TestBatch::new(empty, BatchAxis::from_position(0)).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_operation_batch_empty_replicated_read_only() {
        let definition = asserting_vector_definition(KernelParameterAccess::ReadOnly);
        let input = TestValue::Array(Array::vector(vec![3i32, 5]).unwrap());
        let empty =
            BatchAxisSpecification::default().with_extent(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
        assert_eq!(
            batch_array_call(&definition, input.clone(), BatchAxis::replicated(), empty),
            Ok(TestValue::Array(Array::matrix(0, 2, Vec::<i32>::new()).unwrap())),
        );

        // A single item permits the unbatched call and exposes the assertion in its body.
        let one =
            BatchAxisSpecification::default().with_extent(TestValue::Dimension(DimensionValue::constant(1).unwrap()));
        assert_eq!(
            batch_array_call(&definition, input, BatchAxis::replicated(), one),
            Err(BatchingError::Program(ProgramError::custom(AssertionError::Failed {
                message: "must not execute".to_owned(),
                observations: vec![],
            }))),
        );
    }

    #[test]
    fn test_kernel_operation_batch_empty_replicated_read_write() {
        // The mutable input must be broadcast to the empty output shape without running the body.
        let definition = asserting_vector_definition(KernelParameterAccess::ReadWrite);
        let input = TestValue::Array(Array::vector(vec![3i32, 5]).unwrap());
        let empty =
            BatchAxisSpecification::default().with_extent(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
        assert_eq!(
            batch_array_call(&definition, input, BatchAxis::replicated(), empty),
            Ok(TestValue::Array(Array::matrix(0, 2, Vec::<i32>::new()).unwrap())),
        );
    }

    #[test]
    fn test_kernel_operation_batch_discharged_guard() {
        // Both references share one runtime extent through `c`. Discharge must retain their distinct identities
        // so batching can refine the outputs to `a` and `b` independently.
        let bounds = DimensionBounds::positive(Some(8)).unwrap();
        let [p, q, a, b, c] = ["p", "q", "a", "b", "c"].map(|name| DimensionType::new(name, bounds));
        let vector = |dimension: &DimensionType| {
            ArrayType::new(DataType::F32, Shape::new(vec![dimension.simplified_dimension()]))
        };
        let retained = vec![a.to_variable(), b.to_variable()];
        let original = ArrayIrOperation::<Array>::Guard(
            GuardOperation::new(
                "region",
                vec![
                    ArrayIrType::from(ReferenceType::new(vector(&p))),
                    ArrayIrType::from(ReferenceType::new(vector(&q))),
                    p.clone().into(),
                    q.clone().into(),
                ],
            )
            .with_retained_identities(retained.clone()),
        );
        let (_, discharged) = TracingContext::<TestValue, ArrayIrOperation<Array>>::trace(
            |(first, second, dimension)| {
                let context = ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(first.context().clone());
                let first = context.bind_discharged(ReferenceType::new(vector(&a)), first)?;
                let second = context.bind_discharged(ReferenceType::new(vector(&b)), second)?;
                let outputs = original.discharge_references(
                    &context,
                    &EmptyRegionDriver,
                    &[
                        ReferenceDischargeValue::from(first),
                        ReferenceDischargeValue::from(second),
                        ReferenceDischargeValue::Value(dimension.clone()),
                        ReferenceDischargeValue::Value(dimension),
                    ],
                )?;
                outputs
                    .iter()
                    .map(|output| output.try_as_value("guard output").cloned())
                    .collect::<Result<Vec<_>, _>>()
            },
            (ArrayIrType::Array(vector(&a)), ArrayIrType::Array(vector(&b)), ArrayIrType::Dimension(c.clone())),
        )
        .unwrap();
        assert_eq!(
            discharged.to_string(),
            indoc! {r#"
                lambda %0:f32[a], %1:f32[b], %2:dimension<c ∈ [1, 8)> .
                let %3:f32[a], %4:f32[b], %5:dimension<a ∈ [1, 8)>, %6:dimension<b ∈ [1, 8)> = guard [
                    boundary="region",
                    declared_types=[f32[p], f32[q], dimension<p ∈ [1, 8)>, dimension<q ∈ [1, 8)>],
                    retained_identities=[a, b],
                    reference_anchor_inputs=[0, 1],
                ] %0 %1 %2 %2
                in (%5, %6)"#},
        );

        let batch_guard = |guard: &KernelOperation| {
            let input_types = (
                ArrayIrType::from(DimensionType::from(Dimension::Static(2))),
                ArrayIrType::from(ArrayType::new(
                    DataType::F32,
                    Shape::new(vec![Dimension::Static(2), a.simplified_dimension()]),
                )),
                ArrayIrType::from(vector(&b)),
                ArrayIrType::from(c.clone()),
            );
            TestContext::trace(
                |(extent, first, second, dimension)| {
                    let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(extent.context().clone(), extent);
                    let outputs = guard.batch(
                        &context,
                        &EmptyRegionDriver,
                        &[
                            ArrayIrBatch::new(first, BatchAxis::from_position(0))?,
                            ArrayIrBatch::replicated(second),
                            ArrayIrBatch::replicated(dimension.clone()),
                            ArrayIrBatch::replicated(dimension),
                        ],
                    )?;
                    assert_eq!(
                        outputs.iter().map(ArrayIrBatch::batch_axis).collect::<Vec<_>>(),
                        vec![
                            BatchAxis::from_position(0),
                            BatchAxis::replicated(),
                            BatchAxis::replicated(),
                            BatchAxis::replicated(),
                        ],
                    );
                    Ok(outputs.into_iter().map(ArrayIrBatch::into_value).collect::<Vec<_>>())
                },
                input_types,
            )
            .unwrap()
        };

        let anchored = KernelOperation::Portable(discharged.instructions()[0].operation().clone());
        let (output_types, anchored_program) = batch_guard(&anchored);
        assert_eq!(
            output_types,
            vec![
                ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), a.simplified_dimension()])).into(),
                vector(&b).into(),
                a.clone().into(),
                b.clone().into(),
            ],
        );
        assert_eq!(
            anchored_program.to_string(),
            indoc! {r#"
                lambda %0:dimension<2>, %1:f32[2, a], %2:f32[b], %3:dimension<c ∈ [1, 8)> .
                let %4:f32[2, a], %5:f32[b], %6:dimension<a ∈ [1, 8)>, %7:dimension<b ∈ [1, 8)> = guard [
                    boundary="region",
                    declared_types=[f32[2, p], f32[q], dimension<p ∈ [1, 8)>, dimension<q ∈ [1, 8)>],
                    retained_identities=[a, b],
                    reference_anchor_inputs=[0, 1],
                ] %1 %2 %3 %3
                in (%4, %5, %6, %7)"#},
        );
        assert_eq!(
            anchored_program.encode_semantic_key(&mut SemanticKeyEncoder::new()),
            Err(TypeError::invalid(format!(
                "`{GUARD_OPERATION_NAME}` operations with discharged reference anchors have no semantic key encoding",
            ))
            .into()),
        );

        // Without reference anchors both dimension results take the first retained identity. The ordinary value
        // guard also admits a semantic key.
        let unanchored = KernelOperation::Portable(ArrayIrOperation::Guard(
            GuardOperation::new("region", vec![vector(&p).into(), vector(&q).into(), p.clone().into(), q.into()])
                .with_retained_identities(retained),
        ));
        let (_, unanchored_program) = batch_guard(&unanchored);
        assert_eq!(
            unanchored_program.to_string(),
            indoc! {r#"
                lambda %0:dimension<2>, %1:f32[2, a], %2:f32[b], %3:dimension<c ∈ [1, 8)> .
                let %4:f32[2, a], %5:f32[b], %6:dimension<a ∈ [1, 8)>, %7:dimension<a ∈ [1, 8)> = guard [
                    boundary="region",
                    declared_types=[f32[2, p], f32[q], dimension<p ∈ [1, 8)>, dimension<q ∈ [1, 8)>],
                    retained_identities=[a, b],
                ] %1 %2 %3 %3
                in (%4, %5, %6, %7)"#},
        );
        unanchored_program.encode_semantic_key(&mut SemanticKeyEncoder::new()).unwrap();
    }

    #[test]
    fn test_prepared_kernel_batch_inputs() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        let input = Array::from_elements(matrix.clone(), &[1f32, 2.0, 3.0, 4.0]).unwrap();
        let mapped = TestBatch::new(TestValue::Array(input), Some(0)).unwrap();
        let shared = TestBatch::replicated(TestValue::Array(Array::vector(vec![5f32, 6.0]).unwrap()));
        let accumulator = TestBatch::replicated(TestValue::Array(Array::vector(vec![7f32, 8.0]).unwrap()));
        let inputs = vec![mapped.clone(), shared.clone(), accumulator];
        let prepared = prepare_batched_inputs(&batching_context(2), &copy_definition(), inputs).unwrap();

        // Input order excludes the write-only parameter. Only the replicated accumulator needs a private copy.
        let broadcast = Array::from_elements(matrix, &[7f32, 8.0, 7.0, 8.0]).unwrap();
        assert_eq!(prepared.inputs(), &[mapped, shared, TestBatch::new(TestValue::Array(broadcast), Some(0)).unwrap()]);
    }

    #[test]
    fn test_prepared_kernel_batch_explicit_batch_size() {
        assert_eq!(replicated_copy_batch().explicit_batch_size(), None);
        assert_eq!(placed_copy_batch().explicit_batch_size(), Some(2));
    }

    #[test]
    fn test_prepared_kernel_batch_mesh() {
        let item = sharded_type(&[2], vec![ShardingDimension::sharded(["y"])]);
        assert_eq!(replicated_copy_batch().mesh(), None);
        assert_eq!(placed_copy_batch().mesh(), Some(item.sharding().unwrap().mesh()));
    }

    #[test]
    fn test_prepared_kernel_batch_axis_sharding() {
        // A context can declare batch placement even when every input is replicated and unplaced.
        let axis = ShardingDimension::sharded(["x"]);
        let context = batching_context(2).with_axis_sharding(axis.clone());
        let input = TestBatch::replicated(TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        let prepared = prepare_batched_inputs(&context, &copy_definition(), vec![input; 3]).unwrap();
        assert_eq!(prepared.axis_sharding(), &axis);
        assert_eq!(replicated_copy_batch().axis_sharding(), &ShardingDimension::Replicated);
    }

    #[test]
    fn test_prepared_kernel_batch_into_parts() {
        let input = TestBatch::replicated(TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        assert_eq!(replicated_copy_batch().into_parts(), (vec![input; 3], None, None, ShardingDimension::Replicated));

        let placed = placed_copy_batch();
        let expected = (
            placed.inputs().to_vec(),
            placed.explicit_batch_size(),
            placed.mesh().cloned(),
            placed.axis_sharding().clone(),
        );
        assert_eq!(placed.into_parts(), expected);
    }

    #[test]
    fn test_prepared_kernel_batch_finish_outputs() {
        let definition = copy_definition();
        let context = batching_context(2);
        let varying_type = |shape: &[usize], dimensions| {
            let r#type = sharded_type(shape, dimensions);
            let sharding = r#type.sharding().unwrap().clone().with_varying_manual_axes(["m"]).unwrap();
            r#type.with_sharding(sharding).unwrap()
        };
        let x = ShardingDimension::sharded(["x"]);
        let y = ShardingDimension::sharded(["y"]);
        let mapped_type = varying_type(&[2, 2], vec![x.clone(), y.clone()]);
        let shared_type = varying_type(&[2], vec![y]);
        let mapped = Array::from_elements(mapped_type.clone(), &[1f32, 2.0, 3.0, 4.0]).unwrap();
        let shared = Array::from_elements(shared_type.clone(), &[5f32, 6.0]).unwrap();
        let accumulator = Array::from_elements(shared_type, &[0f32, 0.0]).unwrap();
        let inputs = vec![
            TestBatch::new(TestValue::Array(mapped), Some(0)).unwrap(),
            TestBatch::replicated(TestValue::Array(shared)),
            TestBatch::replicated(TestValue::Array(accumulator)),
        ];
        let prepared = prepare_batched_inputs(&context, &definition, inputs).unwrap();
        let (batched, axes) =
            definition.batched_inputs_unverified(prepared.inputs(), prepared.explicit_batch_size()).unwrap();
        let values = context
            .parent()
            .bind(
                batched.operation().clone(),
                vec![batched.body().clone()],
                &prepared.inputs().iter().map(|input| input.value().clone()).collect::<Vec<_>>(),
            )
            .unwrap();

        // Both outputs vary on `m`. Only the read-write output keeps its item sharding on `y`.
        let write_only_type = varying_type(&[2, 2], vec![x, ShardingDimension::Replicated]);
        let write_only = Array::from_elements(write_only_type, &[1f32, 2.0, 3.0, 4.0]).unwrap();
        let read_write = Array::from_elements(mapped_type, &[5f32, 6.0, 5.0, 6.0]).unwrap();
        assert_eq!(
            prepared.finish_outputs(context.parent(), &batched, &axes, values),
            Ok(vec![
                TestBatch::new(TestValue::Array(write_only), Some(0)).unwrap(),
                TestBatch::new(TestValue::Array(read_write), Some(0)).unwrap(),
            ]),
        );
    }

    #[test]
    fn test_prepared_kernel_batch_finish_outputs_counts() {
        let parent = TestEagerContext::new();
        let definition = copy_definition();
        let prepared = replicated_copy_batch();
        let values = vec![TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()); 2];
        assert_eq!(
            prepared.clone().finish_outputs(&parent, &definition, &[None], values),
            Err(BatchingError::MisalignedBatchAxes { message: "expected 2 output batch axes but got 1".to_owned() }),
        );
        assert_eq!(
            prepared.finish_outputs(&parent, &definition, &[None, None], vec![]),
            Err(BatchingError::Program(ProgramError::InvalidOutputCount { expected: 2, actual: 0 })),
        );
    }

    #[test]
    fn test_prepared_kernel_batch_finish_outputs_invalid_axis() {
        let prepared = placed_copy_batch();
        let (batched, _) = copy_definition()
            .batched_inputs_unverified(prepared.inputs(), prepared.explicit_batch_size())
            .unwrap();
        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        let write_only = Array::from_elements(matrix.clone(), &[1f32, 2.0, 3.0, 4.0]).unwrap();
        let values = vec![TestValue::Array(write_only), prepared.inputs()[2].value().clone()];
        assert_eq!(
            prepared.finish_outputs(&TestEagerContext::new(), &batched, &[Some(2), Some(0)], values),
            Err(BatchingError::BatchAxisOutOfBounds { r#type: Box::new(matrix), axis: Axis::from(2) }),
        );
    }

    #[test]
    fn test_prepared_kernel_batch_finish_outputs_non_array_write_only() {
        // Write-only values must be arrays even when the batch has no mesh placement.
        let values = vec![
            TestValue::Dimension(DimensionValue::constant(2).unwrap()),
            TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()),
        ];
        assert_eq!(
            replicated_copy_batch().finish_outputs(&TestEagerContext::new(), &copy_definition(), &[None, None], values),
            Err(BatchingError::from(TypeError::invalid("kernel write-only output must be an array"))),
        );
    }

    #[test]
    fn test_prepared_kernel_batch_finish_outputs_non_array_read_write() {
        let values = vec![
            TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()),
            TestValue::Dimension(DimensionValue::constant(2).unwrap()),
        ];
        assert_eq!(
            replicated_copy_batch().finish_outputs(&TestEagerContext::new(), &copy_definition(), &[None, None], values),
            Err(BatchingError::from(TypeError::invalid("kernel read-write output must be an array"))),
        );
    }

    #[test]
    fn test_prepared_kernel_batch_debug_and_equality() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let prepared = prepare_batched_inputs(&batching_context(2), &definition, vec![]).unwrap();
        assert_eq!(
            format!("{prepared:?}"),
            "PreparedKernelBatch { inputs: [], explicit_batch_size: Some(2), mesh: None, axis_sharding: Replicated }",
        );
        assert_eq!(prepared, prepared.clone());
        assert_ne!(prepared, prepare_batched_inputs(&batching_context(3), &definition, vec![]).unwrap());
    }

    #[test]
    fn test_prepare_batched_inputs() {
        let [mapped, shared, accumulator] = placed_copy_inputs();
        let axis = ShardingDimension::sharded(["x"]);
        let broadcast = mapped_copy_matrix(axis.clone(), [7.0, 8.0, 7.0, 8.0]);
        let item = sharded_type(&[2], vec![ShardingDimension::sharded(["y"])]);
        let expected = PreparedKernelBatch {
            inputs: vec![mapped.clone(), shared.clone(), broadcast],
            explicit_batch_size: Some(2),
            mesh: Some(item.sharding().unwrap().mesh().clone()),
            axis_sharding: axis,
        };
        assert_eq!(
            prepare_batched_inputs(&batching_context(2), &copy_definition(), vec![mapped, shared, accumulator]),
            Ok(expected),
        );
    }

    #[test]
    fn test_prepare_batched_inputs_invalid_signature() {
        let [mapped, _, _] = placed_copy_inputs();
        assert_eq!(
            prepare_batched_inputs(&batching_context(2), &copy_definition(), vec![mapped]),
            Err(BatchingError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
            )))),
        );
    }

    #[test]
    fn test_prepare_batched_inputs_mismatched_extent() {
        // The mapped dimension must agree with the context before broadcasting the replicated accumulator.
        let value = TestValue::Array(Array::matrix(2, 3, vec![1f32; 6]).unwrap());
        let mapped = TestBatch::new(value, Some(1)).unwrap();
        let shared = TestBatch::replicated(TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        assert_eq!(
            prepare_batched_inputs(&batching_context(2), &copy_definition(), vec![mapped, shared.clone(), shared]),
            Err(BatchingError::MismatchedBatchSizes { expected: 2, actual: 3 }),
        );
    }

    #[test]
    fn test_prepare_batched_inputs_invalid_extent_type() {
        let parent = TestEagerContext::new();
        let extent = TestValue::Array(Array::scalar(2i32).unwrap());
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
        let input = TestBatch::replicated(TestValue::Array(Array::scalar(1i32).unwrap()));
        assert_eq!(
            prepare_batched_inputs(&context, &scalar_copy_definition(), vec![input]),
            Err(BatchingError::from(TypeError::invalid("batch extent must be a dimension"))),
        );
    }

    #[test]
    fn test_prepare_batched_inputs_different_meshes() {
        // Matching axis names alone do not put the accumulator on the other inputs' mesh.
        let [mapped, shared, _] = placed_copy_inputs();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let dimensions = vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated];
        let r#type = ArrayType::new_static(DataType::F32, [2, 2])
            .with_sharding(Sharding::new(mesh, dimensions).unwrap())
            .unwrap();
        let value = TestValue::Array(Array::from_elements(r#type, &[0f32; 4]).unwrap());
        let accumulator = TestBatch::new(value, Some(0)).unwrap();
        assert_eq!(
            prepare_batched_inputs(&batching_context(2), &copy_definition(), vec![mapped, shared, accumulator]),
            Err(BatchingError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh",
            )))),
        );
    }

    #[test]
    fn test_prepare_batched_inputs_axis_sharding() {
        // A sharded batch axis takes precedence over replication and replication over an unconstrained dimension.
        let definition = copy_definition();
        let context = batching_context(2);
        let [sharded, shared, _] = placed_copy_inputs();
        let replicated = mapped_copy_matrix(ShardingDimension::Replicated, [0.0; 4]);
        let unconstrained = mapped_copy_matrix(ShardingDimension::Unconstrained, [0.0; 4]);
        let x = ShardingDimension::sharded(["x"]);
        for (first, last, expected) in [
            (&unconstrained, &unconstrained, &ShardingDimension::Unconstrained),
            (&replicated, &replicated, &ShardingDimension::Replicated),
            (&replicated, &unconstrained, &ShardingDimension::Replicated),
            (&unconstrained, &replicated, &ShardingDimension::Replicated),
            (&sharded, &sharded, &x),
            (&sharded, &unconstrained, &x),
            (&unconstrained, &sharded, &x),
            (&sharded, &replicated, &x),
            (&replicated, &sharded, &x),
        ] {
            let inputs = vec![first.clone(), shared.clone(), last.clone()];
            let prepared = prepare_batched_inputs(&context, &definition, inputs).unwrap();
            assert_eq!(prepared.axis_sharding(), expected);
        }
    }

    #[test]
    fn test_prepare_batched_inputs_conflicting_axis_shardings() {
        let definition = copy_definition();
        let [mapped, shared, accumulator] = placed_copy_inputs();
        let y = ShardingDimension::sharded(["y"]);
        let r#type = sharded_type(&[2, 2], vec![y.clone(), ShardingDimension::Replicated]);
        let values = TestValue::Array(Array::from_elements(r#type, &[0f32; 4]).unwrap());
        let other = TestBatch::new(values, Some(0)).unwrap();
        assert_eq!(
            prepare_batched_inputs(&batching_context(2), &definition, vec![mapped.clone(), shared.clone(), other]),
            Err(BatchingError::MisalignedBatchAxes {
                message: "mismatched batch axis sharding: `{'x'}` vs `{'y'}`".to_owned(),
            }),
        );

        let context = batching_context(2).with_axis_sharding(y);
        assert_eq!(
            prepare_batched_inputs(&context, &definition, vec![mapped, shared, accumulator]),
            Err(BatchingError::MisalignedBatchAxes {
                message: "the explicit batch axis sharding `{'y'}` conflicts with the batch axis sharding `{'x'}` of \
                          the mapped inputs"
                    .to_owned(),
            }),
        );
    }

    #[test]
    fn test_prepare_batched_inputs_invalid_explicit_axis_sharding() {
        // Validate the context's sharding even without broadcasts or write-only outputs.
        let item = ArrayType::new_static(DataType::F32, [2]);
        let parameter = whole_array_parameter(item, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[0].write(&references[0].read()?)).unwrap();
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let dimensions = vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])];
        let r#type = ArrayType::new_static(DataType::F32, [2, 2])
            .with_sharding(Sharding::new(mesh, dimensions).unwrap())
            .unwrap();
        let value = TestValue::Array(Array::from_elements(r#type, &[0f32; 4]).unwrap());
        let mapped = TestBatch::new(value, Some(0)).unwrap();
        for (axis, message) in [
            (ShardingDimension::Sharded(vec![]), "sharding dimension #0 has no axes"),
            (ShardingDimension::sharded(["z"]), "unknown mesh axis name: `z`"),
            (
                ShardingDimension::sharded(["a"]),
                "array types cannot record placement over auto mesh axes, but got sharding \
                 `{mesh<['a'=2:auto, 'x'=2:explicit]>, [{'a'}]}`; constrain the placement with \
                 `constrain_sharding` or use explicit mesh axes instead",
            ),
        ] {
            let context = batching_context(2).with_axis_sharding(axis);
            assert_eq!(
                prepare_batched_inputs(&context, &definition, vec![mapped.clone()]),
                Err(BatchingError::MisalignedBatchAxes { message: message.to_owned() }),
            );
        }
    }
}
