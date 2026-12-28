//! Batching and forward differentiation of kernel definitions.
//!
//! Kernel transforms preserve canonical regions, array metadata, and confined reference effects. When all items share
//! grid bounds and scalar prefetch values, batching adds a grid axis and assigns disjoint windows of each mapped array
//! to its coordinates. [Forward differentiation](VerifiedKernel::jvp) keeps the grid and assigns each tangent the same
//! window as its primal.
//!
//! # Batching Model
//!
//! [`KernelDefinition::batched`] appends a parallel grid axis whose extent is the batch size, so each item has its own
//! `batch` coordinate. Every mapped parameter gains a batch axis in its full array type and block shape. Its mapping
//! selects a window of extent 1 at the batch coordinate along that axis. Every reference access and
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
//! Batching rejects the inputs for which this rewrite is not sound, with a [`KernelTransformError::Unsupported`] that
//! names the rejected contract.
//!
//!   - Every write-only parameter and every read-write parameter with a non-atomic mutation or mixed read and atomic
//!     access must be mapped, because concurrent batch items would otherwise race on one shared array.
//!   - A mapped reference may only be accessed through reference accesses, queried with a
//!     [`WindowMaskOperation`](crate::memory::WindowMaskOperation), or carried across
//!     [`ConditionOperation`](ryft_core::ConditionOperation) and [`WhileOperation`](ryft_core::WhileOperation) regions.
//!     Passing it into an unsupported non-access input or forwarding it through another aliased reference output is
//!     rejected.
//!   - Mapped parameters must not have explicit layouts.
//!   - [`KernelDefinition::batched_inputs`], which derives the batch axes from packed batched inputs, rejects dynamic
//!     batch extents, because the new grid axis requires a static extent. It also rejects a replicated input of a
//!     read-write parameter that the body mutates in any way, because every batch item must update its own copy of that
//!     input, which only an explicit sharing request through [`KernelDefinition::batched`] may waive.
//!
//! The batched call and body are rebuilt through their canonical constructors. [`KernelDefinition::batched`] and
//! [`KernelDefinition::batched_inputs`] call [`KernelDefinition::verify_with_limit`] on the result. Their unverified
//! counterparts leave qualification to the caller so that staging can use [`KernelDefinition::validate_for_staging`].
//! Verification requires a static grid and specialized prefetch values. For host-known per-item launch extents,
//! specialize each item with [`KernelDefinition::specialize_grid`] and [`KernelDefinition::specialize_prefetch`]
//! before staging it for compilation.
//!
//! # Composition with Ordinary Batching
//!
//! [`KernelOperation`] implements [`BatchableOperation`], so a kernel call staged in an ordinary program batches under
//! the program transforms of `ryft-core`. The implementation rebuilds the complete definition from the call and its
//! attached body. A call with one or more inputs, all replicated, can run once for a known positive batch extent, even
//! a symbolic one. Otherwise the context must supply a static extent that agrees with every mapped input. Zero-input
//! calls also require a static extent. An empty batch never executes the kernel body.
//!
//! A shared scalar prefetch value can serve the entire grid. If a value differs across items, [`KernelBatch::scan`]
//! instead stages one call per item and stacks the results along a leading axis. Each call receives the original
//! scalar inputs, so a [prefetched grid bound](GridAxis::with_prefetch) can vary along with the windows and body.
//!
//! When forming a batch, [`KernelBatch::new`] broadcasts replicated inputs of mutated read-write parameters along a
//! leading batch axis so that each item updates its own copy. After binding the call in the parent context,
//! [`KernelBatch::wrap_outputs`] propagates batch axis sharding to write-only outputs over the shared mesh.
//! Kernel-specific body operations can only be batched as part of their complete kernel call.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::Arc;

use thiserror::Error;

use ryft_core::macros::check_count;
use ryft_core::{
    Array, ArrayIrBatch, ArrayIrBatchingPolicy, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation,
    ArrayReferenceTransform, ArrayReferenceTransformIndex, ArrayType, Atom, AtomId, Axis, BatchAxis,
    BatchableOperation, BatchingContext, BatchingDriver, BatchingError, BroadcastOperation, Context, DataType,
    DifferentiableOperation, DifferentiableType, DifferentiationContext, DifferentiationDriver, DifferentiationDual,
    DifferentiationError, DifferentiationPolicy, Dimension, DimensionBounds, DimensionType, EagerContext, FlatProgram,
    InputRegionProvenance, Instruction, LogicalMesh, MaybeZero, MemberDifferentiableOperation, MeshAxisType, Operation,
    Placeholder, Program, ProgramBuilder, ProgramError, ReferenceReadOperation, ReferenceType, ReferenceWriteOperation,
    Region, RegionId, RegionRef, ReshapeOperation, ReshardOperation, ResidualZeroProvider, ScanOperation, Sharding,
    ShardingDimension, TypeError, Typed, TypedProgram, Value, ValueProjection, Zero,
    rewrite_reference_access_transforms, validated_reference_access_descriptors,
};

use crate::calls::{KernelCallOperation, KernelDefinition, KernelError, KernelParameter};
use crate::compilation::VerifiedKernel;
use crate::contracts::KernelEffects;
use crate::grids::{Grid, GridAxis};
use crate::initialization::KernelInitializationError;
use crate::mappings::BlockMapping;
use crate::operations::{KernelExtension, KernelOperation, NoKernelExtension};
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

    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),

    #[error("kernel transform is unsupported: {message}")]
    Unsupported { message: String },
}

impl<Extension: KernelExtension> VerifiedKernel<'_, Extension> {
    /// Returns a kernel that computes this kernel's outputs and their Jacobian-vector product (JVP) in one launch.
    /// The body uses the [forward rules](ryft_core::Program::jvp_with_respect_to) of its array and reference
    /// operations. Each tangent parameter has the grid and window mapping of its primal.
    ///
    /// The call takes all primal inputs in their original order, then the tangents of the inputs selected by
    /// `input_indices`, in selection order. It returns all primal outputs followed by their tangents in output order.
    /// Arrays with zero differential space (e.g., integers) have no tangent slot on either side. An inexact output
    /// retains its tangent slot even when independent of the selected inputs.
    ///
    /// A tiled body can combine array operations, dimension arithmetic and comparisons with reference reads, writes,
    /// window masks and non-atomic tile or masked loads and stores. Its padding can carry a tangent only if the
    /// reference has a tangent too. Structured control flow requires a body entirely in array IR. A loop computes
    /// its tangents in the same iterations as its primal state.
    ///
    /// Like any new definition, the result needs [verification](KernelDefinition::verify) before compilation.
    ///
    /// # Parameters
    ///
    ///   - `input_indices`: Distinct positions among the call inputs, excluding write-only parameters. An empty
    ///     selection computes zero tangents.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTransformError::Unsupported`] for invalid selections, read-write parameters, scalar prefetch,
    /// or effects outside local reference state. Returns
    /// [`KernelTransformError::Differentiation`] if a forward rule fails and [`KernelTransformError::Kernel`] if the
    /// differentiated body or its call is invalid.
    pub fn jvp(&self, input_indices: &[usize]) -> Result<KernelDefinition<Extension>, KernelTransformError> {
        let definition = self.definition();
        let call = definition.operation();
        if !call.prefetch_types().is_empty() || !call.aliases().is_empty() {
            return Err(KernelTransformError::Unsupported {
                message: "kernel differentiation requires separate inputs and outputs without scalar prefetch"
                    .to_owned(),
            });
        }

        if KernelEffects::from(self.effects()) != KernelEffects::Local {
            return Err(KernelTransformError::Unsupported {
                message: "kernel differentiation requires effects confined to the kernel's arrays".to_owned(),
            });
        }

        // The body takes a reference for every parameter, including the fresh results. Select their tangent references
        // too, so a write to a result also writes its tangent, even for a constant result.
        let (inputs, outputs): (Vec<_>, Vec<_>) = (0..call.parameters().len())
            .partition(|&index| call.parameters()[index].access() == KernelParameterAccess::ReadOnly);

        let mut selected = BTreeSet::new();
        let mut parameters = call.parameters().to_vec();
        let mut tangents = Vec::new();
        for &input in input_indices {
            if input >= inputs.len() || !selected.insert(input) {
                return Err(KernelTransformError::Unsupported {
                    message: format!("invalid or repeated kernel differentiation input {input}"),
                });
            }
        }

        for index in input_indices.iter().map(|&input| inputs[input]).chain(outputs) {
            let parameter = &call.parameters()[index];
            let tangent = parameter.r#type().tangent()?;
            if !tangent.is_zero_space() {
                parameters.push(parameter.clone().with_type(tangent)?);
                tangents.push(index);
            }
        }

        // A body expressed entirely in array IR can use all its forward rules, including structured control flow.
        // For tile operations keep the kernel family so tangent accesses use the original starts and masks.
        let body = definition.body();
        let jvp = if body
            .regions()
            .iter()
            .flat_map(|region| region.instructions())
            .all(|instruction| matches!(instruction.operation(), KernelOperation::Portable(_)))
        {
            // The forward rule of a bounded loop computes the tangents in a separate scan that supports reverse mode
            // but has no kernel lowering. The rule of an unbounded loop adds them to the state of one loop with the
            // same number of iterations. Apply that rule and restore the original operation afterwards. The rule copies
            // the pipelining hint to its loop, so the hint can hold the position of the original in the meantime.
            let mut loops = Vec::new();
            let body = body
                .map_operations(|operation| {
                    let KernelOperation::Portable(operation) = operation else { unreachable!() };
                    let ArrayIrOperation::While(operation) = operation else { return Ok(operation.clone()) };
                    loops.push(*operation);
                    let position = NonZeroUsize::new(loops.len()).unwrap();
                    Ok(operation.with_iteration_bound(None)?.with_pipeline_stages(position).into())
                })
                .map_err(KernelError::from)?;
            body.jvp_with_respect_to(&tangents)?
                .map_operations(|operation| {
                    let ArrayIrOperation::While(operation) = operation else {
                        return Ok(KernelOperation::Portable(operation.clone()));
                    };
                    let position = operation.pipeline_stages().unwrap().get();
                    Ok(KernelOperation::Portable(loops[position - 1].into()))
                })
                .map_err(KernelError::from)?
        } else {
            let body = body
                .map_operations(|operation| {
                    operation.clone().map_extension::<NoKernelExtension>(|_| {
                        Err(ProgramError::UnsupportedOperation {
                            message: format!("kernel differentiation does not support `{}`", operation.name()),
                        })
                    })
                })
                .map_err(KernelError::from)?;
            tangent_window_masks(body.jvp_with_respect_to(&tangents)?, &tangents)
                .map_err(KernelError::from)?
                .map_operations(|operation| Ok(operation.clone().with_extension()))
                .map_err(KernelError::from)?
        };

        let operation = KernelCallOperation::from_parts(
            call.grid().clone(),
            parameters,
            call.coordinate_types().to_vec(),
            Vec::new(),
        )?;

        // The core JVP appends tangent references after all primal inputs. A kernel takes all references before
        // its grid coordinates, which belong to the primal body and have no tangents.
        let mut inputs = (0..jvp.input_count()).collect::<Vec<_>>();
        inputs[call.parameters().len()..].rotate_right(tangents.len());
        let body = jvp.with_boundary(&inputs, &[]).map_err(KernelError::from)?;
        Ok(KernelDefinition::new(operation, body)?)
    }
}

impl<C> DifferentiableOperation<C> for KernelOperation
where
    C: Context<Type = ArrayIrType, Operation = Self> + Zero<C::Value>,
    ArrayOperation<Array>: MemberDifferentiableOperation<C>,
    ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>: DifferentiableOperation<C>,
    ReferenceWriteOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>: DifferentiableOperation<C>,
{
    fn jvp<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        // A tile load's padding and a tile store's replacement play the same role in the JVP.
        let value = match self {
            Self::Portable(ArrayIrOperation::Array(operation)) => {
                return operation.jvp_in_parent(context, driver, inputs);
            }
            Self::Portable(ArrayIrOperation::ReferenceRead(operation)) => {
                return operation.jvp(context, driver, inputs);
            }
            Self::Portable(ArrayIrOperation::ReferenceWrite(operation)) => {
                return operation.jvp(context, driver, inputs);
            }
            Self::Portable(
                ArrayIrOperation::Dimension(_)
                | ArrayIrOperation::DimensionSize(_)
                | ArrayIrOperation::DimensionFromScalar(_)
                | ArrayIrOperation::DimensionToScalar(_)
                | ArrayIrOperation::Zero(_)
                | ArrayIrOperation::One(_)
                | ArrayIrOperation::Iota(_)
                | ArrayIrOperation::Compare(_),
            )
            | Self::WindowMask(_) => return context.jvp_structural_operation(self.clone(), inputs),
            Self::TileLoad(operation) => 1 + operation.block_shape().len(),
            Self::TileStore(operation) if !operation.is_atomic() => 1 + operation.block_shape().len(),
            Self::MaskedLoad(_) => 2,
            Self::MaskedStore(_) => 1,
            Self::Portable(
                ArrayIrOperation::ReferenceNew(_)
                | ArrayIrOperation::ReferenceSwap(_)
                | ArrayIrOperation::ReferenceAddUpdate(_)
                | ArrayIrOperation::ReferenceAtomicAddUpdate(_)
                | ArrayIrOperation::ReferenceFreeze(_)
                | ArrayIrOperation::ParallelAllGather(_)
                | ArrayIrOperation::ParallelSumScatter(_)
                | ArrayIrOperation::ParallelAllToAll(_)
                | ArrayIrOperation::ParallelRaggedAllToAll(_)
                | ArrayIrOperation::Reshape(_)
                | ArrayIrOperation::Broadcast(_)
                | ArrayIrOperation::Pad(_)
                | ArrayIrOperation::Concatenate(_)
                | ArrayIrOperation::DynamicSlice(_)
                | ArrayIrOperation::ShardMap(_)
                | ArrayIrOperation::Condition(_)
                | ArrayIrOperation::While(_)
                | ArrayIrOperation::Scan(_)
                | ArrayIrOperation::Rematerialize(_)
                | ArrayIrOperation::LinearCall(_)
                | ArrayIrOperation::Call(_)
                | ArrayIrOperation::RngBitGenerator(_)
                | ArrayIrOperation::Assert(_)
                | ArrayIrOperation::Guard(_)
                | ArrayIrOperation::Cast(_)
                | ArrayIrOperation::CustomCall(_)
                | ArrayIrOperation::Composite(_)
                | ArrayIrOperation::LiftedComposite(_)
                | ArrayIrOperation::CompositeTranspose(_)
                | ArrayIrOperation::LiftedCompositeTranspose(_),
            )
            | Self::Call(_)
            | Self::Scratch(_)
            | Self::TileStore(_)
            | Self::AsyncCopy(_)
            | Self::Wait(_)
            | Self::MaskedSwap(_)
            | Self::MaskedAtomicAddUpdate(_)
            | Self::Extension(_) => {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!("kernel differentiation does not support `{}`", self.name()),
                }
                .into());
            }
        };

        self.validate_region_count(driver.region_count())?;
        validated_reference_access_descriptors(self, inputs.len())?;

        let MaybeZero::Value(reference) = inputs[0].tangent() else {
            if matches!(inputs[value].tangent(), MaybeZero::Value(_)) {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!("`{}` requires a tangent reference for a live value tangent", self.name()),
                }
                .into());
            }
            return context.jvp_structural_operation(self.clone(), inputs);
        };

        let primal_inputs = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
        let primals = context.primal().bind(self.clone(), Vec::new(), &primal_inputs)?;

        // The tangent accesses the same elements as the primal. Only the reference and the padding or stored value
        // change. Starts, masks, and reference transform bindings remain primal.
        let mut tangent_inputs = vec![reference.clone()];
        for (index, input) in inputs.iter().enumerate().skip(1) {
            let primal = context.primal_to_tangent(input.primal().clone())?;
            tangent_inputs.push(if index == value {
                Self::materialize_zero_from_residual_sources(context.tangent(), input.tangent().clone(), [&primal])?
            } else {
                primal
            });
        }

        let tangents = context.tangent().bind(self.clone(), Vec::new(), &tangent_inputs)?;
        check_count!("output", tangents, primals.len(), ProgramError);

        primals
            .into_iter()
            .zip(tangents)
            .map(|(primal, tangent)| DifferentiationDual::new(primal, MaybeZero::Value(tangent)))
            .collect()
    }
}

/// Gives a store guarded by its own window mask the corresponding mask on its tangent reference. Both windows select
/// exactly the same elements, but initialization must see that each store covers its own valid elements. Other
/// consumers of the original mask, including stores guarded by a different window, retain it unchanged.
fn tangent_window_masks(
    body: FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation>>,
    tangents: &[usize],
) -> Result<FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation>>, ProgramError> {
    let entry = body.entry_region();
    if !entry
        .instructions()
        .iter()
        .any(|instruction| matches!(instruction.operation(), KernelOperation::MaskedStore(_)))
    {
        return Ok(body);
    }

    let (inputs, references) = entry.input_ids().split_at(entry.input_ids().len() - tangents.len());
    let primals = references
        .iter()
        .copied()
        .zip(tangents.iter().map(|&index| inputs[index]))
        .collect::<BTreeMap<_, _>>();
    let producers = entry.instruction_by_output();
    let mut atoms = entry.atoms().to_vec();
    let mut instructions = Vec::with_capacity(entry.instructions().len());
    for instruction in entry.instructions() {
        let (operation, mut inputs, outputs, regions, provenance) = instruction.clone().into_parts();
        if let KernelOperation::MaskedStore(store) = &operation
            && let Some(&primal) = primals.get(&inputs[0])
            && let Some(producer) = producers[inputs[2].index()].map(|index| &entry.instructions()[index])
            && let KernelOperation::WindowMask(mask) = producer.operation()
            && producer.inputs()[0] == primal
            && mask.transforms() == store.transforms()
            && producer.inputs()[1..] == inputs[3..]
        {
            let mut bindings = producer.inputs().to_vec();
            bindings[0] = inputs[0];
            let output = AtomId::new(atoms.len());
            atoms.push(entry.atoms()[inputs[2].index()].clone());
            instructions.push(
                Instruction::new(producer.operation().clone(), bindings, vec![output], vec![])
                    .with_provenance(producer.provenance().clone()),
            );
            inputs[2] = output;
        }
        instructions.push(Instruction::new(operation, inputs, outputs, regions).with_provenance(provenance));
    }

    let mut regions = body.regions().iter().cloned().collect::<Vec<_>>();
    regions[body.entry().index()] =
        Region::new(atoms, entry.input_ids().to_vec(), entry.output_ids().to_vec(), instructions);
    Program::new(body.input_structure().clone(), body.output_structure().clone(), regions, body.entry())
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
    /// rejected because restoring them on the selected referents is not justified. A new executable proof checks all
    /// transformed accesses, so [specialize](Self::specialize_prefetch) shared scalar prefetch values first or use
    /// [`Self::batched_unverified`] to defer verification until those values are available.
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
    /// Returns [`KernelTransformError::Unsupported`] when `axes` does not cover every parameter, when a parameter that
    /// requires disjoint storage is unmapped, when a mapped parameter has an explicit layout, or when the body uses a
    /// mapped reference in an unsupported non-access position. Returns [`KernelTransformError::Batching`] when a mapped
    /// axis is out of bounds, [`KernelTransformError::Kernel`] when canonical construction rejects the batched call or
    /// body, and [`KernelTransformError::Initialization`] when the new executable proof rejects the transformed
    /// accesses or requires specialization.
    #[inline]
    pub fn batched(
        &self,
        batch_size: usize,
        axes: &[Option<usize>],
        maximum_programs: usize,
    ) -> Result<Self, KernelTransformError> {
        let definition = self.batched_unverified(batch_size, axes)?;
        definition.verify_with_limit(maximum_programs)?;
        Ok(definition)
    }

    /// Batches this definition like [`KernelDefinition::batched`] without verifying the batched definition. Callers
    /// that stage the batched call use [`Self::validate_for_staging`] on the result so that the same validation applies
    /// as when staging the call directly. If qualification exceeds the staging budget, that validation can defer it to
    /// the consumer of the call. Shared scalar prefetch inputs stay after the new batch coordinate in both the
    /// mapping programs and the body, so callers can specialize them after batching.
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
        // Validate parameter coverage, then append the parallel batch axis to the grid.
        let call = self.operation();
        if axes.len() != call.parameters().len() {
            return Err(KernelTransformError::Unsupported {
                message: "batch axes must match every kernel parameter".to_owned(),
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

            // Mapping programs receive every grid coordinate before the prefetched dimensions. Restore the
            // original order for the splice, reserving the batch coordinate for the new unit window.
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let types = parameter.mapping().program().input_types();
            let (coordinates, prefetch) = types.split_at(call.grid().rank());
            let mut inputs = Vec::with_capacity(types.len());
            inputs.extend(coordinates.iter().cloned().map(|r#type| builder.add_input(r#type)));
            let batch = builder.add_input(ArrayIrType::Dimension(coordinate.clone()));
            inputs.extend(prefetch.iter().cloned().map(|r#type| builder.add_input(r#type)));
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

        // The body receives the same extra coordinate immediately before the prefetched arrays.
        let mut coordinates = call.coordinate_types().to_vec();
        let position = parameters.len() + coordinates.len();
        coordinates.push(coordinate.clone());
        let operation = KernelCallOperation::from_parts(grid, parameters, coordinates, call.prefetch_types().to_vec())?;
        let source = self.body();
        let mut entry_mapped_inputs = axes.to_vec();
        entry_mapped_inputs.resize(source.input_ids().len(), None);
        let mut batched_regions = BatchedRegionCache::new();
        let (body, _) = source.entry_region_ref().batch_kernel_region(
            &entry_mapped_inputs,
            Some((position, coordinate)),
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
    /// replicated inputs, [`Self::verify_with_limit`] checks the definition, which is returned unchanged with
    /// replicated result axes. Kernel batching adds a grid axis whose extent is the batch size. This axis requires a
    /// static extent because the launch has no sealed program boundary to transport a dynamic one. Every batch item
    /// uses the same statically shaped block windows.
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
    /// Returns [`KernelTransformError::Kernel`] when [`KernelCallOperation::output_types_for`] rejects the unbatched or
    /// packed input types (e.g., because of a signature mismatch, distinct meshes, or an explicit packed layout),
    /// [`KernelTransformError::Unsupported`] when a scalar prefetch input is mapped, a mapped input has a dynamic
    /// or inconsistent batch extent, or a batch is formed and a read-write parameter that the body mutates
    /// receives a replicated input, and otherwise the errors of [`KernelDefinition::batched`] and
    /// [`Self::verify_with_limit`].
    #[inline]
    pub fn batched_inputs<V: Value<Type = ArrayIrType>>(
        &self,
        inputs: &[ArrayIrBatch<V>],
        maximum_programs: usize,
    ) -> Result<(Self, Vec<Option<usize>>), KernelTransformError> {
        let (definition, axes) = self.batched_inputs_unverified(inputs, None)?;
        definition.verify_with_limit(maximum_programs)?;
        Ok((definition, axes))
    }

    /// Batches this definition from `inputs` like [`KernelDefinition::batched_inputs`] without verifying the result.
    /// Batching rules pass [`KernelBatch::explicit_batch_size`] and stage the result. An explicit extent forms a batch
    /// even when no input carries a mapped axis (e.g., for empty launches or zero-input calls).
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Packed input carriers in outer kernel call input order.
    ///   - `explicit_batch_size`: Static batch extent that every mapped input must match, or `None` to derive the
    ///     extent solely from mapped inputs.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KernelDefinition::batched_inputs`] other than [`KernelTransformError::Initialization`],
    /// and [`KernelTransformError::Unsupported`] when a mapped input has a batch extent other
    /// than `explicit_batch_size`.
    pub fn batched_inputs_unverified<V: Value<Type = ArrayIrType>>(
        &self,
        inputs: &[ArrayIrBatch<V>],
        explicit_batch_size: Option<usize>,
    ) -> Result<(Self, Vec<Option<usize>>), KernelTransformError> {
        let call = self.operation();
        let unbatched_types = inputs.iter().map(ArrayIrBatch::unbatched_type).collect::<Vec<_>>();
        call.output_types_for(&unbatched_types).map_err(KernelError::from)?;
        let prefetch = &inputs[inputs.len() - call.prefetch_types().len()..];
        if prefetch.iter().any(|input| !input.batch_axis().is_replicated()) {
            return Err(KernelTransformError::Unsupported {
                message: "mapped scalar prefetch requires a separate kernel call per item".to_owned(),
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

impl<C, Extension: KernelExtension> BatchableOperation<C, ArrayIrBatchingPolicy> for KernelCallOperation
where
    C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
{
    fn batch<D: BatchingDriver<C, ArrayIrBatchingPolicy>>(
        &self,
        context: &BatchingContext<C, ArrayIrBatchingPolicy>,
        driver: &D,
        inputs: &[ArrayIrBatch<C::Value>],
    ) -> Result<Vec<ArrayIrBatch<C::Value>>, BatchingError> {
        self.validate_region_count(driver.region_count())?;

        let definition =
            KernelDefinition::new(self.clone(), driver.region(0)?.to_program()).map_err(ProgramError::custom)?;
        let batch = KernelBatch::new(context, &definition, inputs.to_vec())?;

        if batch.requires_scan(self) {
            definition.validate_for_staging().map_err(ProgramError::custom)?;
            let (operation, body, _) = definition.into_parts();
            return batch.scan(context, driver, self, operation.into(), body);
        }

        // The batched call is bound directly, so it is validated here like every other staged call.
        let (definition, axes) = definition
            .batched_inputs_unverified(batch.inputs(), batch.explicit_batch_size())
            .and_then(|(definition, axes)| {
                definition.validate_for_staging()?;
                Ok((definition, axes))
            })
            .map_err(|error| match error {
                KernelTransformError::Kernel(KernelError::Type(error)) => error.into(),
                KernelTransformError::Batching(error) => error,
                error @ (KernelTransformError::Kernel(_)
                | KernelTransformError::Initialization(_)
                | KernelTransformError::Differentiation(_)
                | KernelTransformError::Unsupported { .. }) => ProgramError::custom(error).into(),
            })?;

        let values = context.parent().bind(
            definition.operation().clone(),
            vec![definition.body().clone()],
            &batch.inputs().iter().map(|input| input.value().clone()).collect::<Vec<_>>(),
        )?;

        batch.wrap_outputs(context.parent(), definition.operation(), &axes, values)
    }
}

/// Packed inputs, batch extent, and placement for a kernel call. [`Self::new`] prepares the inputs and reconciles their
/// batch axis sharding. After the call is bound or staged, [`Self::wrap_outputs`] uses that placement to wrap the
/// output values in [`ArrayIrBatch`] carriers.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelBatch<V: Value<Type = ArrayIrType>> {
    /// Packed input carriers, with replicated inputs of mutated read-write parameters broadcast to a leading batch axis
    /// when a batch is formed.
    inputs: Vec<ArrayIrBatch<V>>,

    /// Static batch extent when a batch grid axis is formed, or `None` when one unbatched call serves all items.
    explicit_batch_size: Option<usize>,

    /// Shared [`LogicalMesh`] of the placed array inputs, if any.
    mesh: Option<LogicalMesh>,

    /// Reconciled [`ShardingDimension`] of the batch axis across the batching context and mapped array inputs.
    axis_sharding: ShardingDimension,
}

impl<V: Value<Type = ArrayIrType>> KernelBatch<V> {
    /// Creates a batch for `definition` by preparing its packed `inputs` over [`BatchingContext::axis_extent`].
    /// [`KernelOperation`] and operation families that embed kernel calls share this preparation step.
    ///
    /// First, [`KernelCallOperation::output_types_for`] checks the unbatched input count, array types, memory spaces,
    /// layouts, pending reduction state, and shared mesh placement. A batch grid axis is required when any input is
    /// mapped, when the extent may be zero, or when the call has no inputs. In these cases the context and every mapped
    /// input must agree on a static extent before any broadcasts or per-device staging. Otherwise, one unbatched call
    /// serves all items, even for a symbolic positive extent.
    ///
    /// Among mapped inputs, a sharded batch axis takes precedence over replication, and replication takes precedence
    /// over an unconstrained axis. The resulting sharding is reconciled with [`BatchingContext::axis_sharding`] and
    /// checked against the shared mesh of placed inputs. When a batch is formed, the parent context broadcasts each
    /// replicated input marked by [`KernelDefinition::mutated_inputs`] along a leading axis so each item can update
    /// its own copy. Placed inputs use the reconciled sharding on that axis. A single prefetched scalar on a replicated
    /// batch axis of size one becomes a shared scalar.
    ///
    /// Use [`Self::scan`] if [`Self::requires_scan`] returns `true`. Otherwise, pass [`Self::inputs`] and
    /// [`Self::explicit_batch_size`] to [`KernelDefinition::batched_inputs_unverified`].
    ///
    /// # Parameters
    ///
    ///   - `context`: [`BatchingContext`] supplying the batch extent, explicit axis sharding, and parent context.
    ///   - `definition`: Target [`KernelDefinition`] whose call inputs are being prepared.
    ///   - `inputs`: Packed input carriers in outer kernel call input order.
    ///
    /// # Errors
    ///
    /// Returns [`BatchingError::Type`] when [`KernelCallOperation::output_types_for`] rejects the unbatched inputs or
    /// the batch extent is not a dimension, [`BatchingError::UnsupportedOperation`] when a required grid extent is
    /// dynamic, [`BatchingError::MismatchedBatchSizes`] when a mapped extent differs from the context extent, and
    /// [`BatchingError::MisalignedBatchAxes`] when the batch axis shardings conflict or the reconciled sharding is
    /// invalid on the shared mesh. Propagates errors from binding broadcasts and reshapes.
    pub fn new<C: Context<Type = ArrayIrType, Value = V>, Extension: KernelExtension>(
        context: &BatchingContext<C, ArrayIrBatchingPolicy>,
        definition: &KernelDefinition<Extension>,
        mut inputs: Vec<ArrayIrBatch<V>>,
    ) -> Result<Self, BatchingError>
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

        // Check the global batch size before staging broadcasts or passing the inputs to a per-device kernel batching
        // rule. A positive, entirely replicated batch can share a single unbatched invocation.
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
                        "the explicit batch axis sharding `{explicit}` conflicts with the batch axis sharding \
                         `{inferred}` of the mapped inputs",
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

        // Replicated mutable inputs need independent storage along the leading physical axis, including when an empty
        // launch needs an empty result. Read-only and unmutated inputs can stay shared.
        if let Some(batch_size) = explicit_batch_size {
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

        // A singleton stack contains one shared scalar. Removing the mapped axis keeps the ordinary one-call path.
        if explicit_batch_size == Some(1) && axis_sharding == ShardingDimension::Replicated {
            for input in inputs.iter_mut().rev().take(definition.operation().prefetch_types().len()) {
                if !input.batch_axis().is_replicated() {
                    let operation = ArrayOperation::Reshape(ReshapeOperation::new([1], []));
                    let mut scalar = context.parent().bind(operation, vec![], std::slice::from_ref(input.value()))?;
                    check_count!("output", scalar, 1, ProgramError);
                    *input = ArrayIrBatch::replicated(scalar.remove(0));
                }
            }
        }

        Ok(Self { inputs, explicit_batch_size, mesh, axis_sharding })
    }

    /// Returns the packed inputs of this batch.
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

    /// Returns whether this batch needs separate calls for each item of the original `call`. A mapped prefetch input
    /// can change the grid or mappings between calls. An empty batch must skip even a shared prefetch conversion
    /// because it can raise an assertion before the grid runs.
    #[inline]
    pub fn requires_scan(&self, call: &KernelCallOperation) -> bool {
        let count = call.prefetch_types().len();
        count != 0
            && (self.explicit_batch_size == Some(0)
                || self.inputs.iter().rev().take(count).any(|input| !input.batch_axis().is_replicated()))
    }

    /// Runs one kernel call per batch item when the grid or mappings need different scalar prefetch values. A single
    /// [scan](ScanOperation) slices each mapped input and stacks every output along a leading batch axis. Replicated
    /// inputs are loop invariants. The kernel's grid and reference windows stay unchanged. An explicitly sharded stack
    /// needs a replicated scan axis. Backends can avoid that redistribution by scanning local shards.
    ///
    /// # Parameters
    ///
    ///   - `context`: Batching context passed to [`Self::new`].
    ///   - `driver`: Batching driver used to move mapped input axes to the front.
    ///   - `call`: Original kernel call for one item, used to restore the placement of write-only outputs.
    ///   - `operation`: Validated `call` expressed in the operation family of `context`.
    ///   - `body`: Attached kernel body in the same operation family as `operation`.
    ///
    /// # Errors
    ///
    /// Returns [`BatchingError::UnsupportedOperation`] if there is no explicit batch size. Propagates errors from
    /// moving mapped axes, building the scan body, executing the scan or wrapping the stacked outputs.
    pub fn scan<C, D>(
        &self,
        context: &BatchingContext<C, ArrayIrBatchingPolicy>,
        driver: &D,
        call: &KernelCallOperation,
        operation: C::Operation,
        body: FlatProgram<C>,
    ) -> Result<Vec<ArrayIrBatch<V>>, BatchingError>
    where
        C: Context<Type = ArrayIrType, Value = V, Operation: From<ScanOperation<ArrayIrType>>>,
        C::Constant: ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        ArrayOperation<<C::Constant as ValueProjection<ArrayType>>::Projected>: Into<C::Operation>,
        D: BatchingDriver<C, ArrayIrBatchingPolicy>,
    {
        let count = self.explicit_batch_size.ok_or_else(|| BatchingError::UnsupportedOperation {
            message: "sequential kernel batching requires an explicit batch size".to_owned(),
        })?;

        // A scan takes invariant carries before the stacks. Restore the kernel's input order inside the body.
        let (carries, stacks): (Vec<_>, Vec<_>) =
            (0..self.inputs.len()).partition(|&index| self.inputs[index].batch_axis().is_replicated());
        let mut builder = ProgramBuilder::<C::Constant, C::Operation>::new();
        let index = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::I64)));
        let mut inputs = vec![index; self.inputs.len()];
        let mut packed = Vec::with_capacity(inputs.len());
        for &position in carries.iter().chain(&stacks) {
            let input = &self.inputs[position];
            inputs[position] = builder.add_input(input.unbatched_type());
            let mut value = match input.batch_axis_position() {
                None | Some(0) => input.value().clone(),
                Some(_) => driver.align_batch_axis(context, input.clone(), Axis::from(0))?.value().clone(),
            };

            // Slicing removes the scan axis, so first replicate a stack distributed along an explicit axis.
            if input.batch_axis_position().is_some()
                && let ArrayIrType::Array(array) = value.r#type().as_ref()
                && let Some(sharding) = array.sharding()
                && sharding.dimensions()[0].has_explicit_axis(sharding.mesh())
            {
                let mut dimensions = sharding.dimensions().to_vec();
                dimensions[0] = ShardingDimension::Replicated;
                let target = sharding
                    .with_dimensions(dimensions)
                    .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?;
                value = Self::place(context.parent(), &value, array, target)?;
            }
            packed.push(value);
        }

        let mut outputs = carries.iter().map(|&position| inputs[position]).collect::<Vec<_>>();
        let region = builder.import_program(body);
        outputs.extend_from_slice(builder.add_instruction(operation, vec![region], inputs, None)?);
        let output_count = outputs.len();
        let body = builder.build(outputs, vec![Placeholder; packed.len() + 1], vec![Placeholder; output_count])?;

        // The returned carries are unchanged. Each result stack inherits the placement of the mapped axis.
        let stacked = output_count - carries.len();
        let scan = ScanOperation::new(carries.len(), count)
            .with_stacked_axis_shardings(vec![self.axis_sharding.clone(); stacked]);
        let mut values = context.parent().bind(scan, vec![body], &packed)?;
        check_count!("output", values, output_count, ProgramError);
        values.drain(..carries.len());
        self.wrap_outputs(context.parent(), call, &vec![Some(0); stacked], values)
    }

    /// Restores the reconciled batch axis sharding onto write-only outputs over the shared mesh while preserving manual
    /// variation, and wraps `values` in [`ArrayIrBatch`] carriers at `axes`. When `axis` is `None` and the batch axis
    /// sharding is not replicated, the replicated write-only carrier is placed with replicated dimensions on the shared
    /// mesh so outer batch output materialization preserves that mesh and batch axis sharding.
    ///
    /// # Parameters
    ///
    ///   - `context`: Parent [`Context`] in which any output reshard or broadcast operation is bound.
    ///   - `call`: Batched or unbatched [`KernelCallOperation`] whose parameter accesses classify `values`.
    ///   - `axes`: Output batch axis position of each value in `values`, or `None` for a replicated output.
    ///   - `values`: Raw output values produced by binding or staging the kernel call in `context`.
    ///
    /// # Errors
    ///
    /// Returns [`BatchingError::MisalignedBatchAxes`] when `axes` does not match the non-read-only parameter count of
    /// `call` or when constructing the target output sharding fails, [`BatchingError::Program`] when `values` does not
    /// match that output count, [`BatchingError::Type`] when an output is not an array, and the errors of binding any
    /// output reshard or broadcast or constructing [`ArrayIrBatch`] carriers otherwise.
    pub fn wrap_outputs<C: Context<Type = ArrayIrType, Value = V>>(
        &self,
        context: &C,
        call: &KernelCallOperation,
        axes: &[Option<usize>],
        values: Vec<V>,
    ) -> Result<Vec<ArrayIrBatch<V>>, BatchingError>
    where
        C::Constant: ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        ArrayOperation<<C::Constant as ValueProjection<ArrayType>>::Projected>: Into<C::Operation>,
    {
        let output_count = call.parameter_output_types().count();
        if axes.len() != output_count {
            return Err(BatchingError::MisalignedBatchAxes {
                message: format!("expected {} output batch axes but got {}", output_count, axes.len()),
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

                    value = Self::place(context, &value, output_type, sharding)?;
                }

                ArrayIrBatch::new(value, batch_axis)
            })
            .collect::<Result<Vec<_>, _>>()
    }

    /// Decomposes this batch into `(inputs, explicit_batch_size, mesh, axis_sharding)`.
    #[inline]
    pub fn into_parts(self) -> (Vec<ArrayIrBatch<V>>, Option<usize>, Option<LogicalMesh>, ShardingDimension) {
        (self.inputs, self.explicit_batch_size, self.mesh, self.axis_sharding)
    }

    /// Changes the placement of a scan input or write-only output without changing its shape. A reshard cannot target
    /// a manual axis, including one introduced by a later batching level. An identity broadcast carries the placement
    /// across those levels while preserving the array's existing manual variation.
    fn place<C: Context<Type = ArrayIrType, Value = V>>(
        context: &C,
        value: &V,
        r#type: &ArrayType,
        sharding: Sharding,
    ) -> Result<V, BatchingError>
    where
        C::Constant: ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        ArrayOperation<<C::Constant as ValueProjection<ArrayType>>::Projected>: Into<C::Operation>,
    {
        let operation = if sharding.mesh().axes().iter().any(|axis| axis.r#type() == MeshAxisType::Manual) {
            let target = match r#type.sharding() {
                Some(existing) => sharding
                    .with_varying_manual_axes(existing.varying_manual_axes().iter().cloned())
                    .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?,
                None => sharding,
            };
            if r#type.sharding() == Some(&target) {
                return Ok(value.clone());
            }

            let target_type = r#type
                .clone()
                .with_sharding(target)
                .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?;
            ArrayOperation::Broadcast(BroadcastOperation::new(target_type, (0..r#type.rank()).collect()))
        } else {
            ArrayOperation::Reshard(ReshardOperation::new(sharding))
        };

        let mut placed = context.bind(operation, vec![], std::slice::from_ref(value))?;
        check_count!("output", placed, 1, ProgramError);
        Ok(placed.remove(0))
    }
}

/// Batches a [`RegionRef`] containing [`KernelOperation`]s for [`KernelDefinition::batched_unverified`].
trait RegionRefKernelBatchingExtension {
    /// Kernel extension used by the operations in this region.
    type Extension: KernelExtension;

    /// Returns the batched program for this region and one entry per output in region order. An output that forwards a
    /// mapped reference gets `Some(axis)` with that reference's batch axis. All other outputs get [`None`].
    ///
    /// For each `Some(axis)` in `mapped_inputs`, the array referenced by that input gains a dimension of extent 1 at
    /// `axis`. Reference accesses and window masks select index 0 along that dimension. Only the entry region receives
    /// the extra coordinate at the input position specified by `batch`.
    ///
    /// Recursively batches [`ConditionOperation`](ryft_core::ConditionOperation) and
    /// [`WhileOperation`](ryft_core::WhileOperation) regions, reusing a program from `batched_regions` when the region
    /// identifier and mapped input axes match.
    fn batch_kernel_region(
        self,
        mapped_inputs: &[Option<usize>],
        batch: Option<(usize, DimensionType)>,
        batched_regions: &mut BatchedRegionCache<Self::Extension>,
    ) -> Result<(BatchedRegionProgram<Self::Extension>, Vec<Option<usize>>), KernelTransformError>;
}

impl<Extension: KernelExtension> RegionRefKernelBatchingExtension
    for RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>
{
    type Extension = Extension;

    fn batch_kernel_region(
        self,
        mapped_inputs: &[Option<usize>],
        batch: Option<(usize, DimensionType)>,
        batched_regions: &mut BatchedRegionCache<Self::Extension>,
    ) -> Result<(BatchedRegionProgram<Self::Extension>, Vec<Option<usize>>), KernelTransformError> {
        // Widen mapped reference inputs with a unit batch dimension and preserve region constants.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<Extension>>::new();
        let mut atoms = vec![None; self.atoms().len()];
        let mut mapped = BTreeMap::new();

        let mut inputs = self.input_ids().iter().zip(mapped_inputs);
        let input_count = self.input_ids().len() + usize::from(batch.is_some());
        for position in 0..input_count {
            if let Some((index, coordinate)) = &batch
                && position == *index
            {
                builder.add_input(ArrayIrType::Dimension(coordinate.clone()));
                continue;
            }

            let (&original, &axis) = inputs.next().unwrap();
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
                        let (program, outputs) = child_region.batch_kernel_region(&key.1, None, batched_regions)?;
                        batched_regions.entry(key).or_insert((Arc::new(program), outputs))
                    };

                    attached.push(builder.intern_callee(program, None).map_err(KernelError::from)?);
                    child_outputs.push(outputs.clone());
                }

                // Every possible source of an output must agree on its axis, including an unmapped source. A loop can
                // also return its entering reference without executing the body.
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
                                "operation `{}` forwards incompatible mapped reference axes through output {}",
                                operation.name(),
                                output_index,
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
                                "operation `{}` uses mapped reference input {} outside a reference access",
                                instruction.operation().name(),
                                input_index,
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
                            "operation `{}` uses mapped reference input {} outside a reference access",
                            instruction.operation().name(),
                            input_index,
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
        let output_count = outputs.len();
        let program = builder
            .build(outputs, vec![Placeholder; input_count], vec![Placeholder; output_count])
            .map_err(KernelError::from)?;

        Ok((program, mapped_outputs))
    }
}

/// Program produced by batching a kernel body or one of its nested regions.
type BatchedRegionProgram<Extension> = FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>;

/// Maps each child region identifier and its mapped input axes to the batched program and its mapped output axes.
type BatchedRegionCache<Extension> =
    BTreeMap<(RegionId, Vec<Option<usize>>), (Arc<BatchedRegionProgram<Extension>>, Vec<Option<usize>>)>;

/// Validates the mapped dimensions of a signature-checked kernel call against each other and any explicit batch size. A
/// replicated input contributes no extent.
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
        AssertionError, AttachedRegions, Batch, BatchAxisSpecification, BatchedProgram, BatchingTracer,
        CALL_OPERATION_NAME, COMPOSITE_OPERATION_NAME, CallOperation, CollectiveOptions, ComparisonDirection,
        CompositeJvpRule, CompositeOperation, Condition, ConditionOperation, DimensionAddOperation, DimensionValue,
        DimensionVariable, Dot, DotDimensionNumbers, EffectClass, EmptyRegionDriver, GUARD_OPERATION_NAME,
        GuardOperation, Layout, MeshAxis, MulOperation, NegOperation, NestedTracingContext,
        PARALLEL_ALL_GATHER_OPERATION_NAME, ParallelAllGatherOperation, ParallelAllGatherOutputVariance, PartialValue,
        ProgramBatchingOutputAxesPolicy, RecursiveBatchingDriver, ReferenceAddUpdate, ReferenceAtomicAddUpdate,
        ReferenceDischargeContext, ReferenceDischargeValue, ReferenceDischargeableOperation, ReferenceRead,
        ReferenceWrite, ReferenceWriteOperation, SCAN_OPERATION_NAME, SemanticKeyEncoder, Shape, StagingContext,
        TiledLayout, Tracer, TracingContext, WhileOperation, ZeroOperation,
    };

    use ryft_macros::kernel;

    use crate::authoring::{KernelCall, KernelContextExtension, MappingExpression, ParameterWindow};
    use crate::calls::KERNEL_CALL_OPERATION_NAME;
    use crate::initialization::DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
    use crate::interpretation::KernelDebugOptions;
    use crate::mappings::BoundaryPolicy;
    use crate::memory::{
        AsyncCopyOperation, MaskedLoadOperation, MaskedStoreOperation, WAIT_OPERATION_NAME, WaitOperation,
        WindowMaskOperation,
    };
    use crate::operations::tests::TestExtension;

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
        let call = KernelCallOperation::from_windows(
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
                KernelParameter::whole_array(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(item.clone(), KernelParameterAccess::WriteOnly).unwrap(),
                KernelParameter::whole_array(item, KernelParameterAccess::ReadWrite).unwrap(),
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
                KernelParameter::whole_array(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(item, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap()
    }

    /// Copies one `i32` scalar from the input to the output.
    fn scalar_copy_definition() -> KernelDefinition {
        let call = copy_call(ArrayType::scalar(DataType::I32));
        KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap()
    }

    /// Copies one prefetched scalar into a write-only output.
    fn scalar_prefetch_definition() -> KernelDefinition {
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(scalar.clone(), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray)],
            vec![scalar],
        )
        .unwrap();
        KernelDefinition::trace_with_prefetch(call, |(references, _, prefetch)| references[0].write(&prefetch[0]))
            .unwrap()
    }

    /// Declares a single write-only output whose initialization must be proved after batching.
    fn output_call(item: ArrayType) -> KernelCallOperation {
        let output = KernelParameter::whole_array(item, KernelParameterAccess::WriteOnly).unwrap();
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
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap(),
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

    /// Stages a two-item batch through the caller's batching tracer. The kernels used here copy one array and preserve
    /// its batch axis, including when the input is replicated and the call can run once.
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

    /// Applies the scalar copy's batching rule directly to an already packed input, without any work performed by the
    /// outer batching transform to materialize its result.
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

    /// Batches a replicated scalar copy with a symbolic extent. The lower bound determines whether the kernel can
    /// safely execute once, independently of how many batch items the caller eventually supplies.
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
        let mut parameters = vec![KernelParameter::whole_array(vector.clone(), access).unwrap()];
        if access == KernelParameterAccess::ReadOnly {
            parameters.push(KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap());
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
    fn replicated_copy_batch() -> KernelBatch<TestValue> {
        let input = TestBatch::replicated(TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        KernelBatch::new(&batching_context(2), &copy_definition(), vec![input; 3]).unwrap()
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

    /// Packs the copy input by row and its accumulator by column on the same mesh axis. The second input stays shared
    /// across items.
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
    fn placed_copy_batch() -> KernelBatch<TestValue> {
        KernelBatch::new(&batching_context(2), &copy_definition(), placed_copy_inputs().into()).unwrap()
    }

    #[test]
    fn test_kernel_transform_error_display() {
        let error = ProgramError::MalformedProgram("missing entry region".to_owned());
        let kernel = KernelTransformError::from(KernelError::Program(error.clone()));
        let initialization = KernelTransformError::from(KernelInitializationError::Program(error));
        let batching = KernelTransformError::from(BatchingError::EmptyBatch);
        let differentiation = KernelTransformError::from(DifferentiationError::EmptyInput);
        let unsupported =
            KernelTransformError::Unsupported { message: "batch axes must match every kernel parameter".to_owned() };

        assert_eq!(kernel.to_string(), "encountered malformed program: missing entry region");
        assert_eq!(initialization.to_string(), "encountered malformed program: missing entry region");
        assert_eq!(batching.to_string(), "encountered an empty batch");
        assert_eq!(differentiation.to_string(), DifferentiationError::EmptyInput.to_string());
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
        let differentiation = KernelTransformError::Differentiation(DifferentiationError::EmptyInput);
        let unsupported =
            KernelTransformError::Unsupported { message: "batch axes must match every kernel parameter".to_owned() };

        assert_eq!(format!("{kernel:?}"), "Kernel(Program(MalformedProgram(\"missing entry region\")))");
        assert_eq!(
            format!("{initialization:?}"),
            "Initialization(Program(MalformedProgram(\"missing entry region\")))",
        );
        assert_eq!(format!("{batching:?}"), "Batching(EmptyBatch)");
        assert_eq!(format!("{differentiation:?}"), "Differentiation(EmptyInput)");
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
            (differentiation.clone(), "differentiation"),
            (unsupported.clone(), "unsupported"),
        ]);

        assert_eq!(labels.get(&kernel), Some(&"kernel"));
        assert_eq!(labels.get(&initialization), Some(&"initialization"));
        assert_eq!(labels.get(&batching), Some(&"batching"));
        assert_eq!(labels.get(&differentiation), Some(&"differentiation"));
        assert_eq!(labels.get(&unsupported), Some(&"unsupported"));
    }

    #[test]
    fn test_verified_kernel_jvp() {
        #[kernel(crate = "crate")]
        fn product(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[output(data_type = I32, shape = [])] saved: &mut Array,
            #[input(data_type = F32, rank = 0)] y: &Array,
        ) {
            output.store(x.load() * y.load());
            saved.store(index.load());
        }

        let scalar = ArrayType::scalar(DataType::F32);
        let definition = product::definition(&scalar, &ArrayType::scalar(DataType::I32), &scalar).unwrap();
        let batched = definition.batched(2, &[Some(0); 5], 2).unwrap();
        let verified = batched.verify().unwrap();
        let x = Array::vector(vec![2f32, 4.]).unwrap();
        let index = Array::vector(vec![1i32, 2]).unwrap();
        let y = Array::vector(vec![3f32, 5.]).unwrap();
        let product = Array::vector(vec![6f32, 20.]).unwrap();

        // Reverse the tangent inputs. Neither the integer input nor its copy occupies a tangent slot.
        let jvp = verified.jvp(&[2, 1, 0]).unwrap();
        assert_eq!(jvp.operation().grid(), batched.operation().grid());
        for (tangent, primal) in jvp.operation().parameters()[5..].iter().zip([4, 0, 1]) {
            assert_eq!(tangent.mapping(), batched.operation().parameters()[primal].mapping());
        }
        let dx = Array::vector(vec![7f32, 3.]).unwrap();
        let dy = Array::vector(vec![2f32, 6.]).unwrap();
        assert_eq!(
            jvp.interpret(vec![x.clone(), index.clone(), y.clone(), dy, dx], 2),
            Ok(vec![product.clone(), index.clone(), Array::vector(vec![25f32, 39.]).unwrap()]),
        );

        // An inactive floating-point output still needs a fully initialized tangent buffer.
        let jvp = verified.jvp(&[]).unwrap();
        assert_eq!(
            jvp.interpret(vec![x, index.clone(), y], 2),
            Ok(vec![product, index, Array::vector(vec![0f32, 0.]).unwrap()]),
        );
    }

    #[test]
    fn test_verified_kernel_jvp_tiles() {
        #[kernel(crate = "crate")]
        fn square(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [input.shape()[0]], tile = [2], boundary = masked)] squares: &mut Array,
        ) {
            let [i] = squares.tile_index();
            let tiles = input.tiles([2]).pad(0.0);
            let tile = tiles.load([i]);
            squares.store(tile * tile);
        }

        let definition = square::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
        let x = Array::vector(vec![2f32, -3., 4.]).unwrap();
        let dx = Array::vector(vec![1f32, 2., 3.]).unwrap();
        assert_eq!(
            jvp.interpret(vec![x.clone(), dx.clone()], 2),
            Ok(vec![Array::vector(vec![4f32, 9., 16.]).unwrap(), Array::vector(vec![4f32, -12., 24.]).unwrap()]),
        );

        // The direction is fixed. Differentiating the first tangent with respect to the primal gives 2 dx.
        let second = jvp.verify().unwrap().jvp(&[0]).unwrap();
        let outputs = second.interpret(vec![x, dx, Array::vector(vec![1f32; 3]).unwrap()], 2).unwrap();
        assert_eq!(outputs[3], Array::vector(vec![2f32, 4., 6.]).unwrap());
    }

    #[test]
    fn test_verified_kernel_jvp_window_masks() {
        let parameter = |size, access, boundary| {
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![2],
                boundary,
                indices: vec![MappingExpression::GridCoordinate(0)],
            };
            (ArrayType::new_static(DataType::F32, [size]), access, window)
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                parameter(3, KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
                parameter(4, KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
                parameter(3, KernelParameterAccess::WriteOnly, BoundaryPolicy::Masked),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let padded = context.masked_load_or(&references[0], -1f32)?;
            references[1].write(&padded)?;
            let valid = context.window_mask(&references[2])?;
            context.masked_store(&references[2], &padded, &valid)
        })
        .unwrap();

        // The first output exposes the padding and its zero tangent. Each store to the second output
        // initializes exactly its own valid elements, which the verifier checks on both references.
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
        jvp.verify().unwrap();
        let x = Array::vector(vec![1f32, 2., 3.]).unwrap();
        let dx = Array::vector(vec![4f32, 5., 6.]).unwrap();
        assert_eq!(
            jvp.interpret(vec![x.clone(), dx.clone()], 2),
            Ok(vec![
                Array::vector(vec![1f32, 2., 3., -1.]).unwrap(),
                x,
                Array::vector(vec![4f32, 5., 6., 0.]).unwrap(),
                dx
            ]),
        );
    }

    #[test]
    fn test_verified_kernel_jvp_dimension_comparison() {
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(2)]).unwrap(),
            vec![
                (vector.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (vector, KernelParameterAccess::WriteOnly, window),
                (ArrayType::scalar(DataType::Boolean), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let tile = context.tile_load(&references[0], [2], &coordinates[..1], Some(0f32))?;
            references[1].write(&tile)?;
            references[2].write(&context.compare_dimension(&coordinates[0], ComparisonDirection::NotEqual, 0)?)
        })
        .unwrap();

        // The comparison belongs to the primal body, and its Boolean output has no tangent slot. The flag holds the
        // value from the last step.
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
        let x = Array::vector(vec![1f32, 2., 3., 4.]).unwrap();
        let dx = Array::vector(vec![5f32, 6., 7., 8.]).unwrap();
        assert_eq!(jvp.interpret(vec![x.clone(), dx.clone()], 2), Ok(vec![x, Array::scalar(true).unwrap(), dx]));
    }

    #[test]
    fn test_verified_kernel_jvp_control_flow() {
        #[kernel(crate = "crate")]
        fn rectified_square(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let base = x.load();
            let mut total = base;
            if base > 0.0 {
                total = total * base;
            }
            output.store(total);
        }

        // Each branch of a body entirely in array IR computes its own tangent.
        let definition = rectified_square::definition(&ArrayType::scalar(DataType::F32)).unwrap();
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
        for (x, y, dy) in [(2f32, 4f32, 20f32), (-3.0, -3.0, 5.0)] {
            assert_eq!(
                jvp.interpret(vec![Array::scalar(x).unwrap(), Array::scalar(5f32).unwrap()], 1),
                Ok(vec![Array::scalar(y).unwrap(), Array::scalar(dy).unwrap()]),
            );
        }
    }

    #[test]
    fn test_verified_kernel_jvp_loops() {
        #[kernel(crate = "crate")]
        fn looped(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let base = x.load();
            let mut total = base;
            for outer in 0..2 {
                for inner in 0..3 {
                    total = total * base;
                }
                total = total + base;
                output.store(total);
            }
        }

        #[kernel(crate = "crate")]
        fn written_out(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let base = x.load();
            let first = base * base * base * base + base;
            output.store(first * base * base * base + base);
        }

        // The loops carry the tangent of the product and the tangent reference of the output.
        let scalar = ArrayType::scalar(DataType::F32);
        let inputs = vec![Array::scalar(2f32).unwrap(), Array::scalar(5f32).unwrap()];
        let expected = Ok(vec![Array::scalar(146f32).unwrap(), Array::scalar(2405f32).unwrap()]);
        for definition in [looped::definition(&scalar).unwrap(), written_out::definition(&scalar).unwrap()] {
            let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
            jvp.verify().unwrap();
            assert_eq!(jvp.interpret(inputs.clone(), 1), expected);
        }

        // Only the bound stops this loop, which computes the fourth power. The derivative keeps the bound and the hint.
        let input = KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(scalar, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        let mut body = TestBuilder::new();
        let references = call.parameters().iter().map(|parameter| body.add_input(parameter.body_type()));
        let references = references.collect::<Vec<_>>();
        let base = body.add_instruction(ReferenceReadOperation::new(), vec![], vec![references[0]], None).unwrap()[0];
        let r#type = body.atoms()[base.index()].r#type().into_owned();

        let mut condition = TestBuilder::new();
        let state = [condition.add_input(r#type.clone()), condition.add_input(r#type.clone())];
        let predicate = condition.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
        let condition: FlatProgram<TestEagerContext> =
            condition.build(vec![predicate], vec![Placeholder; state.len()], vec![Placeholder]).unwrap();

        let mut step = TestBuilder::new();
        let state = [step.add_input(r#type.clone()), step.add_input(r#type)];
        let multiply = ArrayIrOperation::Array(ArrayOperation::Mul(MulOperation::new()));
        let product = step.add_instruction(multiply, vec![], state.to_vec(), None).unwrap()[0];
        let step: FlatProgram<TestEagerContext> =
            step.build(vec![state[0], product], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();

        let operation = WhileOperation::<ArrayIrType>::new()
            .with_iteration_bound(3)
            .unwrap()
            .with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let regions = vec![body.import_program(condition), body.import_program(step)];
        let result = body.add_instruction(operation, regions, vec![base; 2], None).unwrap()[1];
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![references[1], result], None)
            .unwrap();
        let body = body.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();

        let loops = jvp.body().instructions().iter().filter_map(|instruction| {
            let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
                return None;
            };
            Some(*operation)
        });
        assert_eq!(loops.collect::<Vec<_>>(), vec![operation]);
        assert_eq!(jvp.interpret(inputs, 1), Ok(vec![Array::scalar(16f32).unwrap(), Array::scalar(160f32).unwrap()]),);
    }

    #[test]
    fn test_verified_kernel_jvp_invalid() {
        let copy = scalar_copy_definition();
        for (selection, index) in [(&[0, 0][..], 0), (&[1], 1)] {
            assert_eq!(
                copy.verify().unwrap().jvp(selection).unwrap_err(),
                KernelTransformError::Unsupported {
                    message: format!("invalid or repeated kernel differentiation input {index}"),
                },
            );
        }

        assert_eq!(
            copy_definition().verify().unwrap().jvp(&[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "kernel differentiation requires separate inputs and outputs without scalar prefetch"
                    .to_owned(),
            },
        );
        let assertion = asserting_vector_definition(KernelParameterAccess::ReadOnly);
        assert_eq!(
            assertion.verify().unwrap().jvp(&[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "kernel differentiation requires effects confined to the kernel's arrays".to_owned(),
            },
        );

        // A target operation has no forward rule, even when it only accesses the kernel's arrays.
        let operation = TestExtension::CopyInto { source_first: true, transforms: [vec![], vec![]] };
        let extension = KernelDefinition::trace(copy_call(ArrayType::scalar(DataType::I32)), |(references, _)| {
            references[0].context().bind(KernelOperation::Extension(operation), vec![], &references)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            extension.verify().unwrap().jvp(&[0]).unwrap_err(),
            KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                message: "kernel differentiation does not support `test_copy_into`".to_owned(),
            })),
        );

        // The padding comes from the second input, which has a tangent, while the masked reference has none.
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let input = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input.clone(), input, output]).unwrap();
        let padded: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mask = context.window_mask(&references[0])?;
            let inputs = [references[0].clone(), mask, references[1].read()?];
            let loaded = context.bind(MaskedLoadOperation::new(), vec![], &inputs)?;
            references[2].write(&loaded[0])
        })
        .unwrap();
        let verified = padded.verify().unwrap();
        assert_eq!(
            verified.jvp(&[1]).unwrap_err(),
            KernelTransformError::Differentiation(DifferentiationError::Program(ProgramError::UnsupportedOperation {
                message: "`masked_load` requires a tangent reference for a live value tangent".to_owned(),
            })),
        );
        verified.jvp(&[0, 1]).unwrap();

        // A masked load keeps the body out of array IR, whose rules the loop needs.
        let looped: KernelDefinition =
            KernelDefinition::trace(copy_call(ArrayType::scalar(DataType::F32)), |(references, _)| {
                let context = references[0].context();
                let mask = context.window_mask(&references[0])?;
                let inputs = [references[0].clone(), mask, references[0].read()?];
                let loaded = context.bind(MaskedLoadOperation::new(), vec![], &inputs)?.remove(0);
                context.for_loop(0..2, None, vec![references[1].clone(), loaded], |_, state| {
                    state[0].write(&state[1])?;
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap();
        assert_eq!(
            looped.verify().unwrap().jvp(&[0]).unwrap_err(),
            KernelTransformError::Differentiation(DifferentiationError::Program(ProgramError::UnsupportedOperation {
                message: "kernel differentiation does not support `while`".to_owned(),
            })),
        );
    }

    #[test]
    fn test_kernel_definition_mutated_inputs() {
        // Read-only inputs, unmutated read-write inputs, and trailing scalar prefetch inputs report `false`, while
        // write-only parameters have no call input slot and mutated read-write inputs (i.e., atomic or non-atomic)
        // report `true`.
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::from_windows(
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

        // The input repeats the same mixed-radix tiling across the batch. Qualify its bounds without enumerating
        // the grid, while still requiring disjoint output windows.
        let vector = ArrayType::new_static(DataType::I32, [8192]);
        let worker = MappingExpression::GridCoordinate(0);
        let step = MappingExpression::GridCoordinate(1);
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![worker + MappingExpression::Constant(128) * step],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(128), GridAxis::sequential(64)]).unwrap(),
            vec![
                (vector.clone(), KernelParameterAccess::ReadOnly, window.clone()),
                (vector, KernelParameterAccess::WriteOnly, window),
            ],
            vec![],
        )
        .unwrap();
        let copy: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();

        let batched = copy.batched(2, &[None, Some(0)], 0).unwrap();
        assert!(!batched.operation().may_exceed_qualification_limit(0));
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
        let call = KernelCallOperation::from_windows(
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
            let tile = context.tile_load(&references[0], [2], std::slice::from_ref(&coordinates[0]), Some(-1i32))?;
            context.tile_store(&references[1], [2], std::slice::from_ref(&coordinates[0]), &tile)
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
            let local = references[0].context().scratch::<i32>([2], 4)?;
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

        let call = KernelCallOperation::from_windows(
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

        let call = KernelCallOperation::from_windows(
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
            let first = context.compare_dimension(&coordinates[2], ComparisonDirection::Equal, 0)?;
            let carried = first.condition(
                |values: Vec<Tracer<NestedTracingContext<TestContext>>>| {
                    values[0].write(&values[0].context().zeros::<f32>([2, 2])?)?;
                    Ok(values)
                },
                Ok,
                vec![references[2].clone()],
            )?;

            let left = references[0].read()?;
            let right = references[1].read()?;
            let product = left.dot(&right, &DotDimensionNumbers::matmul())?;
            context.accumulate(&carried[0], &product, BoundaryPolicy::InBounds)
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
        let output = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::WriteOnly).unwrap();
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

        // Both arms share one rewritten region per condition. The second condition selects a different batch axis and
        // therefore needs a separate rewrite of the same original region.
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
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context().clone();
            let initial = context.lift(TestValue::Array(Array::scalar(0i32)?))?;
            let carried = context.for_loop(0..2, None, vec![references[0].clone(), initial], |index, values| {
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
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap(),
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
        let parameter = KernelParameter::whole_array(item, KernelParameterAccess::ReadWrite).unwrap();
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
        let definition = scalar_prefetch_definition();
        let batched = definition.batched_unverified(2, &[Some(0)]).unwrap();
        let input = Array::scalar(7i32).unwrap();
        let expected = Array::vector(vec![7i32, 7]).unwrap();
        assert_eq!(batched.interpret(vec![input.clone()], 2), Ok(vec![expected.clone()]));

        // Specialization and batching commute when every item uses the same scalar.
        let specialized = definition.specialize_prefetch(std::slice::from_ref(&input)).unwrap();
        let specialized_after = batched.specialize_prefetch(&[input]).unwrap();
        let batched = specialized.batched(2, &[Some(0)], 2).unwrap();
        assert_eq!(batched.semantic_key().unwrap(), specialized_after.semantic_key().unwrap());
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1]>, %1:dimension<batch ∈ [0, 2)> .
                let %2:i32[] = const 7
                    () = reference_write [transforms=[index(axis=0, index=0)]] %0 %2
                in ()"},
        );
        assert_eq!(batched.interpret(vec![], 2), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_batched_rejects_mapped_layout() {
        let tiled_type = ArrayType::new_static(DataType::I32, [2, 2])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let parameter = KernelParameter::whole_array(tiled_type, KernelParameterAccess::ReadWrite).unwrap();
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
        // The original launch fits the staging budget. Adding a second item defers the executable proof to a consumer
        // with a larger budget and keeps the ordered assertion on the call.
        let programs = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS / 2 + 1;
        let definition = reversed_copy_definition(programs);
        assert!(!definition.operation().effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(
            definition.batched(2, &[Some(0)], DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS).map(|_| ()),
            Err(KernelTransformError::Initialization(KernelInitializationError::QualificationLimit {
                programs: 2 * programs,
                maximum: DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
            })),
        );

        let batched = definition.batched_unverified(2, &[Some(0)]).unwrap();
        assert!(batched.operation().effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(batched.validate_for_staging(), Ok(()));
        assert_eq!(batched.verify_with_limit(2 * programs).map(|_| ()), Ok(()));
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
        // Placement belongs to the packed call. The physical write-only result is unplaced, while a read-write result
        // preserves its input placement and mapped axis.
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
    fn test_kernel_definition_batched_inputs_unverified_mapped_prefetch() {
        // A single definition cannot provide distinct scalar prefetch values to the same mapping.
        let definition = scalar_prefetch_definition();
        let input = TestBatch::new(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()), Some(0)).unwrap();
        assert!(matches!(
            definition.batched_inputs_unverified(&[input], None),
            Err(KernelTransformError::Unsupported { message })
                if message == "mapped scalar prefetch requires a separate kernel call per item",
        ));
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
        assert_eq!(unverified.verify().unwrap_err(), KernelInitializationError::IncompleteBody { parameter: 0 });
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
    fn test_kernel_operation_batch_scalar_prefetch() {
        // Each item adds a pair of elements at its own start to a private copy of a shared input.
        let pair = |start| ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![start],
        };
        let coordinate = MappingExpression::GridCoordinate(0);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::ReadOnly,
                    pair(coordinate.clone() + MappingExpression::Prefetch(0)),
                ),
                (ArrayType::new_static(DataType::I32, [2]), KernelParameterAccess::ReadWrite, pair(coordinate)),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition = KernelDefinition::trace_with_prefetch(call, |(references, _, _)| {
            references[1].add_update(&references[0].read()?)
        })
        .unwrap();
        let data = Array::matrix(4, 3, vec![1i32, 11, 21, 2, 12, 22, 3, 13, 23, 4, 14, 24]).unwrap();
        let accumulator = Array::vector(vec![100i32, 200]).unwrap();
        let inputs = [
            TestBatch::new(TestValue::Array(data), Some(1)).unwrap(),
            TestBatch::replicated(TestValue::Array(accumulator)),
            TestBatch::new(TestValue::Array(Array::vector(vec![0i32, 2, 1]).unwrap()), Some(0)).unwrap(),
        ];
        let expected = |values| {
            let output = TestValue::Array(Array::matrix(3, 2, values).unwrap());
            Ok(vec![TestBatch::new(output, Some(0)).unwrap()])
        };
        let context = batching_context(3);
        assert_eq!(batch_call(&context, &definition, &inputs), expected(vec![101i32, 202, 113, 214, 122, 223]));

        // With a shared scalar, one grid serves the entire batch. With shared data, the scan carries it unchanged.
        let mut shared = inputs.clone();
        shared[2] = TestBatch::replicated(TestValue::Array(Array::scalar(1i32).unwrap()));
        assert_eq!(batch_call(&context, &definition, &shared), expected(vec![102i32, 203, 112, 213, 122, 223]));

        let mut shared = inputs;
        shared[0] = TestBatch::replicated(TestValue::Array(Array::vector(vec![4i32, 3, 2, 1]).unwrap()));
        assert_eq!(batch_call(&context, &definition, &shared), expected(vec![104i32, 203, 102, 201, 103, 202]));
    }

    #[test]
    fn test_kernel_operation_batch_scalar_prefetch_bounded_grid() {
        // Each item writes its last `count` elements. Running even one extra program would access an
        // out-of-bounds window, including on the item that skips the entire launch.
        let programs = DimensionVariable::new("programs", DimensionBounds::non_negative(Some(4)).unwrap());
        let start = MappingExpression::Constant(3).saturating_sub(MappingExpression::Prefetch(0));
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![start + MappingExpression::GridCoordinate(0)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(programs).with_prefetch(0)]).unwrap(),
            vec![(ArrayType::new_static(DataType::I32, [3]), KernelParameterAccess::ReadWrite, window)],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(TestValue::Array(Array::vector(vec![7i32])?))?;
            references[0].write(&value)
        })
        .unwrap();
        let initial = TestValue::Array(Array::vector(vec![1i32, 2, 3]).unwrap());
        let counts = TestValue::Array(Array::vector(vec![3i32, 0, 1]).unwrap());
        let inputs = [TestBatch::replicated(initial), TestBatch::new(counts, Some(0)).unwrap()];
        let output = TestValue::Array(Array::matrix(3, 3, vec![7i32, 7, 7, 1, 2, 3, 1, 2, 7]).unwrap());

        assert_eq!(
            batch_call(&batching_context(3), &definition, &inputs),
            Ok(vec![TestBatch::new(output, Some(0)).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_operation_batch_scalar_prefetch_empty() {
        // Even a shared scalar would raise a conversion assertion if we bound a kernel on the empty grid.
        let definition = scalar_prefetch_definition();
        let invalid = TestBatch::replicated(TestValue::Array(Array::scalar(-1i32).unwrap()));
        let empty = TestBatch::new(TestValue::Array(Array::vector(Vec::<i32>::new()).unwrap()), Some(0)).unwrap();
        let context = batching_context(0);
        assert_eq!(batch_call(&context, &definition, &[invalid]), Ok(vec![empty.clone()]));
        assert_eq!(batch_call(&context, &definition, std::slice::from_ref(&empty)), Ok(vec![empty]));
    }

    #[test]
    fn test_kernel_operation_batch_scalar_prefetch_nested() {
        let inner = stage_batched_copy(
            &scalar_prefetch_definition(),
            ArrayType::new_static(DataType::I32, [2]),
            BatchAxis::from_position(0),
            ShardingDimension::Replicated,
        );
        let (program, axes) = inner
            .batched_with_threaded_extent(
                DimensionType::from(Dimension::Static(3)),
                ShardingDimension::Replicated,
                &[BatchAxis::from_position(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        let extent = TestValue::Dimension(DimensionValue::constant(3).unwrap());
        let input = TestValue::Array(Array::matrix(3, 2, vec![2i32, 0, 5, 1, 3, 4]).unwrap());

        // The inner scan keeps the leading stack axis. The outer batch axis follows it.
        assert_eq!(axes, vec![BatchAxis::from_position(1)]);
        let output = TestValue::Array(Array::matrix(2, 3, vec![2i32, 5, 3, 0, 1, 4]).unwrap());
        let residual = program
            .partially_evaluate(&[
                PartialValue::Known(extent.clone()),
                PartialValue::Unknown(input.r#type().into_owned()),
            ])
            .unwrap();
        assert_eq!(residual.interpret(&TestEagerContext::new(), &[input]), Ok(vec![extent, output]));
    }

    #[test]
    fn test_kernel_operation_batch_portable_constructor() {
        // Construct the mixed variant explicitly because lifting a static zero selects the projected array variant.
        let zero = ZeroOperation::new(ArrayType::scalar(DataType::I32));
        let operation = KernelOperation::Portable(ArrayIrOperation::Zero(zero));
        assert_eq!(
            operation.batch(&batching_context(2), &EmptyRegionDriver, &[]),
            Ok(vec![TestBatch::replicated(TestValue::Array(Array::scalar(0i32).unwrap()))]),
        );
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
    fn test_kernel_operation_batch_portable_call() {
        // The callee and its driver belong to the enclosing kernel family, even for a portable call.
        let (_, callee) = TestContext::trace(
            |inputs: Vec<_>| inputs[0].context().bind(ArrayOperation::Neg(NegOperation::new()), vec![], &inputs),
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))],
        )
        .unwrap();
        let callees = [Arc::new(callee)];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let call: KernelOperation = CallOperation::<ArrayIrType>::new(0).into();

        let input = TestBatch::new(TestValue::Array(Array::vector(vec![2i32, 5]).unwrap()), Some(0)).unwrap();
        let expected = TestBatch::new(TestValue::Array(Array::vector(vec![-2i32, -5]).unwrap()), Some(0)).unwrap();
        assert_eq!(call.batch(&batching_context(2), &driver, &[input]), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_operation_batch_rejects_standalone_collectives() {
        let gather = KernelOperation::Portable(ArrayIrOperation::ParallelAllGather(ParallelAllGatherOperation::new(
            ["x"],
            2,
            0,
            CollectiveOptions::default(),
            ParallelAllGatherOutputVariance::Varying,
        )));

        assert_eq!(
            gather.batch(&batching_context(2), &EmptyRegionDriver, &[]),
            Err(BatchingError::UnsupportedOperation {
                message: format!(
                    "batching `{PARALLEL_ALL_GATHER_OPERATION_NAME}` in a kernel program is not supported"
                ),
            }),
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
    fn test_kernel_operation_batch_rejects_standalone_composites() {
        let composite = KernelOperation::Portable(ArrayIrOperation::Composite(CompositeOperation::from_rule_regions(
            CompositeJvpRule::Absent,
            false,
        )));

        assert_eq!(
            composite.batch(&batching_context(2), &EmptyRegionDriver, &[]),
            Err(BatchingError::UnsupportedOperation {
                message: format!("batching `{COMPOSITE_OPERATION_NAME}` in a kernel program is not supported"),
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
    fn test_kernel_operation_batch_rejects_standalone_extensions() {
        // The extension has no batching rule of its own.
        let parent = EagerContext::<TestValue, KernelOperation<TestExtension>>::new();
        let extent = TestValue::Dimension(DimensionValue::constant(2).unwrap());
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
        let operation = KernelOperation::Extension(TestExtension::Synchronous);

        assert_eq!(
            operation.batch(&context, &EmptyRegionDriver, &[]),
            Err(BatchingError::UnsupportedOperation {
                message: "kernel operation `test_synchronous` must be batched through its complete kernel call"
                    .to_owned(),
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
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap(),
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
        // Lifting a reshard of the first result over the manual axis would produce an invalid manual target. Both
        // placements must survive the second batch, including the input's variation along `m`.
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
        let inner = stage_scalar_copy(packed.clone(), BatchAxis::from_position(0), ShardingDimension::Replicated);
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

        // A mapped prefetch also needs a replicated scan axis before the kernel call. The input and
        // output placement changes must both admit the later batch along the manual axis.
        let expected = packed.batched(1, Dimension::Static(2), ShardingDimension::sharded(["m"])).unwrap();
        let inner = stage_batched_copy(
            &scalar_prefetch_definition(),
            packed,
            BatchAxis::from_position(0),
            ShardingDimension::Replicated,
        );
        let (program, axes) = inner
            .batched_with_threaded_extent(
                DimensionType::from(Dimension::Static(2)),
                ShardingDimension::sharded(["m"]),
                &[BatchAxis::from_position(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();

        assert_eq!(axes, vec![BatchAxis::from_position(1)]);
        assert_eq!(program.output_types()[1], ArrayIrType::Array(expected));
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
        let maximum = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS / 2;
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
        let maximum = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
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
        // Both references share one runtime extent through `c`. Discharge must retain their distinct identities so
        // batching can refine the outputs to `a` and `b` independently.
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

        // Without reference anchors both dimension results take the first retained identity. The ordinary value guard
        // also admits a semantic key.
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
    fn test_kernel_batch_new() {
        let [mapped, shared, accumulator] = placed_copy_inputs();
        let axis = ShardingDimension::sharded(["x"]);
        let broadcast = mapped_copy_matrix(axis.clone(), [7.0, 8.0, 7.0, 8.0]);
        let item = sharded_type(&[2], vec![ShardingDimension::sharded(["y"])]);
        let expected = KernelBatch {
            inputs: vec![mapped.clone(), shared.clone(), broadcast],
            explicit_batch_size: Some(2),
            mesh: Some(item.sharding().unwrap().mesh().clone()),
            axis_sharding: axis,
        };

        assert_eq!(
            KernelBatch::new(&batching_context(2), &copy_definition(), vec![mapped, shared, accumulator]),
            Ok(expected),
        );
    }

    #[test]
    fn test_kernel_batch_new_invalid_signature() {
        let [mapped, _, _] = placed_copy_inputs();
        assert_eq!(
            KernelBatch::new(&batching_context(2), &copy_definition(), vec![mapped]),
            Err(BatchingError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
            )))),
        );
    }

    #[test]
    fn test_kernel_batch_new_mismatched_extent() {
        // The mapped dimension must agree with the context before broadcasting the replicated accumulator.
        let value = TestValue::Array(Array::matrix(2, 3, vec![1f32; 6]).unwrap());
        let mapped = TestBatch::new(value, Some(1)).unwrap();
        let shared = TestBatch::replicated(TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        assert_eq!(
            KernelBatch::new(&batching_context(2), &copy_definition(), vec![mapped, shared.clone(), shared]),
            Err(BatchingError::MismatchedBatchSizes { expected: 2, actual: 3 }),
        );
    }

    #[test]
    fn test_kernel_batch_new_invalid_extent_type() {
        let parent = TestEagerContext::new();
        let extent = TestValue::Array(Array::scalar(2i32).unwrap());
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
        let input = TestBatch::replicated(TestValue::Array(Array::scalar(1i32).unwrap()));

        assert_eq!(
            KernelBatch::new(&context, &scalar_copy_definition(), vec![input]),
            Err(BatchingError::from(TypeError::invalid("batch extent must be a dimension"))),
        );
    }

    #[test]
    fn test_kernel_batch_new_different_meshes() {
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
            KernelBatch::new(&batching_context(2), &copy_definition(), vec![mapped, shared, accumulator]),
            Err(BatchingError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh",
            )))),
        );
    }

    #[test]
    fn test_kernel_batch_new_axis_sharding() {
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
            let batch = KernelBatch::new(&context, &definition, inputs).unwrap();
            assert_eq!(batch.axis_sharding(), expected);
        }
    }

    #[test]
    fn test_kernel_batch_new_conflicting_axis_shardings() {
        let definition = copy_definition();
        let [mapped, shared, accumulator] = placed_copy_inputs();
        let y = ShardingDimension::sharded(["y"]);
        let r#type = sharded_type(&[2, 2], vec![y.clone(), ShardingDimension::Replicated]);
        let values = TestValue::Array(Array::from_elements(r#type, &[0f32; 4]).unwrap());
        let other = TestBatch::new(values, Some(0)).unwrap();

        assert_eq!(
            KernelBatch::new(&batching_context(2), &definition, vec![mapped.clone(), shared.clone(), other]),
            Err(BatchingError::MisalignedBatchAxes {
                message: "mismatched batch axis sharding: `{'x'}` vs `{'y'}`".to_owned(),
            }),
        );

        let context = batching_context(2).with_axis_sharding(y);
        assert_eq!(
            KernelBatch::new(&context, &definition, vec![mapped, shared, accumulator]),
            Err(BatchingError::MisalignedBatchAxes {
                message: "the explicit batch axis sharding `{'y'}` conflicts with the batch axis sharding `{'x'}` of \
                          the mapped inputs"
                    .to_owned(),
            }),
        );
    }

    #[test]
    fn test_kernel_batch_new_invalid_explicit_axis_sharding() {
        // Validate the context's sharding even without broadcasts or write-only outputs.
        let item = ArrayType::new_static(DataType::F32, [2]);
        let parameter = KernelParameter::whole_array(item, KernelParameterAccess::ReadWrite).unwrap();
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
                KernelBatch::new(&context, &definition, vec![mapped.clone()]),
                Err(BatchingError::MisalignedBatchAxes { message: message.to_owned() }),
            );
        }
    }

    #[test]
    fn test_kernel_batch_inputs() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        let input = Array::from_elements(matrix.clone(), &[1f32, 2.0, 3.0, 4.0]).unwrap();
        let mapped = TestBatch::new(TestValue::Array(input), Some(0)).unwrap();
        let shared = TestBatch::replicated(TestValue::Array(Array::vector(vec![5f32, 6.0]).unwrap()));
        let accumulator = TestBatch::replicated(TestValue::Array(Array::vector(vec![7f32, 8.0]).unwrap()));
        let inputs = vec![mapped.clone(), shared.clone(), accumulator];
        let batch = KernelBatch::new(&batching_context(2), &copy_definition(), inputs).unwrap();

        // Input order excludes the write-only parameter. Only the replicated accumulator needs a private copy.
        let broadcast = Array::from_elements(matrix, &[7f32, 8.0, 7.0, 8.0]).unwrap();
        assert_eq!(batch.inputs(), &[mapped, shared, TestBatch::new(TestValue::Array(broadcast), Some(0)).unwrap()]);
    }

    #[test]
    fn test_kernel_batch_explicit_batch_size() {
        assert_eq!(replicated_copy_batch().explicit_batch_size(), None);
        assert_eq!(placed_copy_batch().explicit_batch_size(), Some(2));
    }

    #[test]
    fn test_kernel_batch_mesh() {
        let item = sharded_type(&[2], vec![ShardingDimension::sharded(["y"])]);
        assert_eq!(replicated_copy_batch().mesh(), None);
        assert_eq!(placed_copy_batch().mesh(), Some(item.sharding().unwrap().mesh()));
    }

    #[test]
    fn test_kernel_batch_axis_sharding() {
        // A context can declare batch placement even when every input is replicated and unplaced.
        let axis = ShardingDimension::sharded(["x"]);
        let context = batching_context(2).with_axis_sharding(axis.clone());
        let input = TestBatch::replicated(TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        let batch = KernelBatch::new(&context, &copy_definition(), vec![input; 3]).unwrap();
        assert_eq!(batch.axis_sharding(), &axis);
        assert_eq!(replicated_copy_batch().axis_sharding(), &ShardingDimension::Replicated);
    }

    #[test]
    fn test_kernel_batch_requires_scan() {
        let definition = scalar_prefetch_definition();
        let input = TestBatch::new(TestValue::Array(Array::vector(vec![7i32]).unwrap()), Some(0)).unwrap();
        let context = batching_context(1);
        let batch = KernelBatch::new(&context, &definition, vec![input.clone()]).unwrap();

        // A singleton prefetch stack becomes a shared scalar and uses the same grid as an ordinary mapped input.
        assert_eq!(batch.inputs(), &[TestBatch::replicated(TestValue::Array(Array::scalar(7i32).unwrap()))]);
        assert!(!batch.requires_scan(definition.operation()));
        assert_eq!(batch_call(&context, &definition, std::slice::from_ref(&input)), Ok(vec![input]));

        let mapped = TestBatch::new(TestValue::Array(Array::vector(vec![0i32, 1]).unwrap()), Some(0)).unwrap();
        let batch = KernelBatch::new(&batching_context(2), &definition, vec![mapped]).unwrap();
        assert!(batch.requires_scan(definition.operation()));
    }

    #[test]
    fn test_kernel_batch_scan() {
        // The per-item write-only scalar has no placement. Its stack must recover the input's mesh.
        let definition = scalar_prefetch_definition();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let axis = ShardingDimension::sharded(["x"]);
        let sharding = Sharding::new(mesh, vec![axis.clone()]).unwrap();
        let packed = ArrayType::new_static(DataType::I32, [2]).with_sharding(sharding).unwrap();
        let input = TestValue::Array(Array::from_elements(packed, &[1i32, 7]).unwrap());
        let mapped = TestBatch::new(input, Some(0)).unwrap();
        let context = batching_context(2).with_axis_sharding(axis);
        let batch = KernelBatch::new(&context, &definition, vec![mapped.clone()]).unwrap();
        let call = definition.operation();
        let operation = KernelOperation::Call(call.clone());
        let body = definition.body().clone();

        assert_eq!(batch.scan(&context, &EmptyRegionDriver, call, operation.clone(), body.clone()), Ok(vec![mapped]));

        // A fully replicated batch runs the kernel once, so there is no axis to scan.
        let input = TestBatch::replicated(TestValue::Array(Array::scalar(7i32).unwrap()));
        let replicated = KernelBatch::new(&batching_context(2), &definition, vec![input]).unwrap();
        assert_eq!(
            replicated.scan(&context, &EmptyRegionDriver, call, operation, body),
            Err(BatchingError::UnsupportedOperation {
                message: "sequential kernel batching requires an explicit batch size".to_owned(),
            }),
        );
    }

    #[test]
    fn test_kernel_batch_wrap_outputs() {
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
        let batch = KernelBatch::new(&context, &definition, inputs).unwrap();
        let (batched, axes) =
            definition.batched_inputs_unverified(batch.inputs(), batch.explicit_batch_size()).unwrap();

        let values = context
            .parent()
            .bind(
                batched.operation().clone(),
                vec![batched.body().clone()],
                &batch.inputs().iter().map(|input| input.value().clone()).collect::<Vec<_>>(),
            )
            .unwrap();

        // Both outputs vary on `m`. Only the read-write output keeps its item sharding on `y`.
        let write_only_type = varying_type(&[2, 2], vec![x, ShardingDimension::Replicated]);
        let write_only = Array::from_elements(write_only_type, &[1f32, 2.0, 3.0, 4.0]).unwrap();
        let read_write = Array::from_elements(mapped_type, &[5f32, 6.0, 5.0, 6.0]).unwrap();

        assert_eq!(
            batch.wrap_outputs(context.parent(), batched.operation(), &axes, values),
            Ok(vec![
                TestBatch::new(TestValue::Array(write_only), Some(0)).unwrap(),
                TestBatch::new(TestValue::Array(read_write), Some(0)).unwrap(),
            ]),
        );
    }

    #[test]
    fn test_kernel_batch_wrap_outputs_counts() {
        let parent = TestEagerContext::new();
        let definition = copy_definition();
        let batch = replicated_copy_batch();
        let values = vec![TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()); 2];

        assert_eq!(
            batch.wrap_outputs(&parent, definition.operation(), &[None], values),
            Err(BatchingError::MisalignedBatchAxes { message: "expected 2 output batch axes but got 1".to_owned() }),
        );
        assert_eq!(
            batch.wrap_outputs(&parent, definition.operation(), &[None, None], vec![]),
            Err(BatchingError::Program(ProgramError::InvalidOutputCount { expected: 2, actual: 0 })),
        );
    }

    #[test]
    fn test_kernel_batch_wrap_outputs_invalid_axis() {
        let batch = placed_copy_batch();
        let (batched, _) =
            copy_definition().batched_inputs_unverified(batch.inputs(), batch.explicit_batch_size()).unwrap();
        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        let write_only = Array::from_elements(matrix.clone(), &[1f32, 2.0, 3.0, 4.0]).unwrap();
        let values = vec![TestValue::Array(write_only), batch.inputs()[2].value().clone()];

        assert_eq!(
            batch.wrap_outputs(&TestEagerContext::new(), batched.operation(), &[Some(2), Some(0)], values),
            Err(BatchingError::BatchAxisOutOfBounds { r#type: Box::new(matrix), axis: Axis::from(2) }),
        );
    }

    #[test]
    fn test_kernel_batch_wrap_outputs_non_array_write_only() {
        // Write-only values must be arrays even when the batch has no mesh placement.
        let values = vec![
            TestValue::Dimension(DimensionValue::constant(2).unwrap()),
            TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()),
        ];
        let batch = replicated_copy_batch();

        assert_eq!(
            batch.wrap_outputs(&TestEagerContext::new(), copy_definition().operation(), &[None, None], values),
            Err(BatchingError::from(TypeError::invalid("kernel write-only output must be an array"))),
        );
    }

    #[test]
    fn test_kernel_batch_wrap_outputs_non_array_read_write() {
        let values = vec![
            TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()),
            TestValue::Dimension(DimensionValue::constant(2).unwrap()),
        ];
        let batch = replicated_copy_batch();

        assert_eq!(
            batch.wrap_outputs(&TestEagerContext::new(), copy_definition().operation(), &[None, None], values),
            Err(BatchingError::from(TypeError::invalid("kernel read-write output must be an array"))),
        );
    }

    #[test]
    fn test_kernel_batch_into_parts() {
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
    fn test_kernel_batch_debug_and_equality() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let batch = KernelBatch::new(&batching_context(2), &definition, vec![]).unwrap();
        assert_eq!(
            format!("{batch:?}"),
            "KernelBatch { inputs: [], explicit_batch_size: Some(2), mesh: None, axis_sharding: Replicated }",
        );
        assert_eq!(batch, batch.clone());
        assert_ne!(batch, KernelBatch::new(&batching_context(3), &definition, vec![]).unwrap());
    }
}
