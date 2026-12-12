//! Transforms of kernel definitions, which currently consist of batching.
//!
//! Kernel transforms preserve canonical regions, array metadata, and confined reference effects. Batching turns a
//! [`KernelDefinition`] that processes one item into one that processes a batch of independent items in a single
//! launch. It adds a grid axis and assigns disjoint array windows to its coordinates.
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
//! that the body never mutates or mutates only through [`ReferenceAccessMode::AtomicAccumulate`] accesses. Parameter
//! types are physical, so the batch dimension has no placement, and the batched call accepts the packed inputs however
//! their batch axes are placed (refer to [`KernelCallOperation`]). At the call boundary, the result of a read-write
//! parameter has the type of its packed input, and a write-only result has no placement unless an input varies along
//! manual mesh axes.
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
//! The batched call and body are rebuilt through their canonical constructors, and the result is requalified by a new
//! executable proof (i.e., [`VerifiedKernel`]) that checks all transformed accesses.
//!
//! # Composition with Ordinary Batching
//!
//! [`KernelOperation`] implements [`BatchableOperation`], so a kernel call staged in an ordinary program batches
//! under the program transforms of `ryft-core`. The implementation rebuilds the complete definition from the call and
//! its attached body, batches empty launches and zero-input calls at the context's static batch extent so an empty
//! batch never executes the body, broadcasts every replicated input of a mutated read-write parameter to a leading
//! batch axis whenever a batch is formed (refer to [`KernelDefinition::mutated_inputs`]) so that each batch item
//! updates its own copy, binds the batched call in the parent context, and propagates batch axis sharding onto
//! write-only outputs over the mesh of placed inputs. When every input is replicated and the batch extent is positive,
//! it binds the unbatched call once instead, and that extent may be symbolic. Other kernel operations are only batched
//! as part of their complete kernel call.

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
    ReferenceAccessMode, ReferenceType, RegionId, RegionRef, ReshardOperation, Select, Sharding, ShardingDimension,
    StagingContext, StopGradient, TracingContext, Transpose, TypeError, Typed, TypedProgram, Value, ValueProjection,
    Zero, rewrite_reference_access_transforms, validated_reference_access_descriptors,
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

// TODO(eaplatanios): Review this module.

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
    /// Returns whether the body mutates the read-write parameter that receives each kernel call input, in call input
    /// order, including `false` for every trailing scalar prefetched input.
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

    /// Adds a parallel batch axis to the grid and canonical windows of extent 1 for mapped parameters. The body
    /// selects the original referents and window validity masks through folded access paths, widens carried mapped
    /// references across [`ConditionOperation`](ryft_core::ConditionOperation) and
    /// [`WhileOperation`](ryft_core::WhileOperation) regions, and executes once per batch item. Unmapped read-only
    /// arrays and unmapped read-write arrays that the body never mutates or mutates only through
    /// [`ReferenceAccessMode::AtomicAccumulate`] remain shared across batch items, whereas write-only parameters and
    /// non-atomically mutated read-write parameters must be mapped.
    ///
    /// `axes` follows all parameters, including write-only outputs. Each mapped axis is inserted into the full array
    /// and block shape of its parameter. The full array type is batched with
    /// [`ArrayType::batched`](ryft_core::ArrayType::batched), which preserves the data type and memory while clearing
    /// the layout. Parameter types are physical, so the batch dimension has no placement, and the batched call accepts
    /// packed inputs however their batch is placed (refer to [`KernelCallOperation`]). Explicit source layouts are
    /// rejected because restoring them on the selected referents is not justified. Scalar prefetched inputs must be
    /// specialized first (e.g., with [`KernelDefinition::specialize_prefetch`]). A new executable proof checks all
    /// transformed accesses.
    ///
    /// # Parameters
    ///
    ///   - `batch_size`: Static number of independent items. Zero produces an empty launch.
    ///   - `axes`: Position of the new batch axis in each mapped array, or `None` for a shared parameter.
    ///   - `maximum_programs`: Qualification budget of the batched definition, which bounds the grid points that
    ///     qualification enumerates and the first and later cases of carried axes that it analyzes (refer to
    ///     [`VerifiedKernel::new`]).
    ///
    /// # Errors
    ///
    /// Returns [`KernelTransformError::Unsupported`] when `axes` does not cover every parameter, when the call has
    /// scalar prefetched inputs, when a parameter that requires disjoint storage is unmapped, when a mapped parameter
    /// has an explicit layout, or when the body uses a mapped reference in an unsupported non-access position. Returns
    /// [`KernelTransformError::Batching`] when a mapped axis is out of bounds, [`KernelTransformError::Kernel`] when
    /// canonical construction rejects the batched call or body, and [`KernelTransformError::Initialization`] when the
    /// new executable proof rejects the transformed accesses.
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
    /// that stage the batched call use this function, because staging validates that call with
    /// [`validate_kernel_call`]. That validation leaves a qualification that may exceed the staging budget to the
    /// consumer of the call, so a batch is accepted whenever its call is accepted when it is staged directly.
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
            return Err(unsupported("batch axes must match every kernel parameter"));
        }
        if !call.prefetch_types().is_empty() {
            return Err(unsupported("scalar prefetched inputs must be specialized before batching"));
        }

        let mut grid_axes = call.grid().axes().to_vec();
        grid_axes.push(GridAxis::parallel(batch_size));
        let grid = Grid::new(grid_axes).map_err(KernelError::from)?;
        let coordinate = DimensionType::new("batch", DimensionBounds::non_negative(Some(batch_size.max(1))).unwrap());

        // Batch each parameter's array type, block shape, and mapping program.
        let mut parameters = Vec::with_capacity(axes.len());
        for (index, (parameter, axis)) in call.parameters().iter().zip(axes).enumerate() {
            if axis.is_none() && !self.allows_unmapped_parameter(index) {
                return Err(unsupported(format!("writable parameter {index} requires a mapped batch axis")));
            }
            if axis.is_some() && parameter.r#type().layout().is_some() {
                return Err(unsupported(format!("mapped parameter {index} has an explicit layout")));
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

        // Build the batched call operation and rewrite the attached body region.
        let mut coordinates = call.coordinate_types().to_vec();
        coordinates.push(coordinate.clone());
        let operation = KernelCallOperation::from_parts(grid, parameters, coordinates, vec![])?;
        let source = self.body();
        let mut entry_mapped_inputs = axes.to_vec();
        entry_mapped_inputs.resize(source.input_ids().len(), None);
        let mut rewritten_regions = BTreeMap::new();
        let (body, _) = Self::rewrite_region(
            source.entry_region_ref(),
            &entry_mapped_inputs,
            &[ArrayIrType::Dimension(coordinate)],
            &mut rewritten_regions,
        )?;
        Ok(Self::new(operation, body)?)
    }

    /// Derives parameter batch axes from canonical packed input carriers and batches the definition with
    /// [`KernelDefinition::batched`], returning the batched definition together with the batch axis of every output.
    ///
    /// Write-only results acquire a leading batch axis, and read-write results retain the axis of their input. Unlike
    /// the explicit axes of [`KernelDefinition::batched`], the derived axes never share a read-write input that the
    /// body mutates (refer to [`KernelDefinition::mutated_inputs`]), so such an input must already carry a batch axis
    /// whenever a batch is formed. With entirely replicated inputs, the definition is qualified with [`VerifiedKernel`]
    /// and returned unchanged together with replicated result axes. Kernel batching adds a grid axis whose extent is
    /// the batch size. This axis requires a static extent because the launch has no sealed program boundary to
    /// transport a dynamic one. Every batch item uses the same statically shaped block windows.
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
    ///     qualification enumerates and the first and later cases of carried axes that it analyzes (refer to
    ///     [`VerifiedKernel::new`]).
    ///
    /// # Errors
    ///
    /// Returns [`KernelTransformError::Kernel`] when [`KernelCallOperation::output_types_for`] rejects the unbatched or
    /// packed input types (e.g., because of a signature mismatch, distinct meshes, or an explicit packed layout),
    /// [`KernelTransformError::Unsupported`] when a mapped input has a dynamic batch extent or has a batch extent that
    /// differs from that of another input, or when a batch is formed and a read-write parameter that the body mutates
    /// receives a replicated input, and otherwise the errors of [`KernelDefinition::batched`] and
    /// [`VerifiedKernel::new`].
    pub fn batched_inputs<V: Value<Type = ArrayIrType>>(
        &self,
        inputs: &[ArrayIrBatch<V>],
        maximum_programs: usize,
    ) -> Result<(Self, Vec<Option<usize>>), KernelTransformError> {
        let (definition, axes) = self.batched_inputs_unverified(inputs, None)?;
        VerifiedKernel::new(&definition, maximum_programs)?;
        Ok((definition, axes))
    }

    /// Batches this definition from `inputs` like [`KernelDefinition::batched_inputs`] without verifying the result
    /// (refer to [`KernelDefinition::batched_unverified`]), optionally pinning the batch extent with
    /// `explicit_batch_size` when no input carries a mapped axis (e.g., for empty launches or zero-input kernel
    /// calls). Batching rules pass the extent that [`prepare_batched_inputs`] returns and stage the result.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Packed input carriers in outer kernel call input order.
    ///   - `explicit_batch_size`: Static batch extent when a batch grid axis is formed without any mapped input, or
    ///     `None` to derive the batch extent solely from mapped inputs.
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
        let unbatched_types = inputs.iter().map(ArrayIrBatch::unbatched_type).collect::<Vec<_>>();
        self.operation().output_types_for(&unbatched_types).map_err(KernelError::from)?;
        if !self.operation().prefetch_types().is_empty() {
            return Err(unsupported("scalar prefetched inputs must be specialized before batching"));
        }

        let mut batch_size = explicit_batch_size;
        for input in inputs {
            if let Some(axis) = input.batch_axis_position() {
                let r#type = input.value().r#type();
                let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };
                let Dimension::Static(extent) = r#type.shape().dimensions()[axis] else {
                    return Err(unsupported("kernel batching requires a static extent for the batch grid axis"));
                };
                if batch_size.is_some_and(|previous| previous != extent) {
                    return Err(unsupported("kernel inputs have different batch extents"));
                }
                batch_size = Some(extent);
            }
        }

        let Some(batch_size) = batch_size else {
            return Ok((self.clone(), vec![None; self.operation().parameter_output_types().count()]));
        };

        let input_types = inputs.iter().map(|input| input.value().r#type().into_owned()).collect::<Vec<_>>();
        let mut inputs = inputs.iter().zip(self.mutated_inputs());
        let axes = self
            .operation()
            .parameters()
            .iter()
            .enumerate()
            .map(|(index, parameter)| {
                if parameter.access() == KernelParameterAccess::WriteOnly {
                    return Ok(Some(0));
                }
                let (input, is_mutated) = inputs.next().unwrap();
                let axis = input.batch_axis_position();
                if is_mutated && axis.is_none() {
                    return Err(unsupported(format!("writable parameter {index} requires a mapped batch axis")));
                }
                Ok(axis)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let output_axes = self
            .operation()
            .parameters()
            .iter()
            .zip(&axes)
            .filter_map(|(parameter, axis)| (parameter.access() != KernelParameterAccess::ReadOnly).then_some(*axis))
            .collect();
        let batched = self.batched_unverified(batch_size, &axes)?;
        batched.operation().output_types_for(&input_types).map_err(KernelError::from)?;
        Ok((batched, output_axes))
    }

    /// Returns whether the parameter at `index` may remain unmapped across parallel batch items without racing.
    fn allows_unmapped_parameter(&self, index: usize) -> bool {
        match self.operation().parameters()[index].access() {
            KernelParameterAccess::ReadOnly => true,
            KernelParameterAccess::WriteOnly => false,
            KernelParameterAccess::ReadWrite => {
                let summary = self.references().parameter(index).unwrap();
                !summary.is_mutated()
                    || summary.modes().iter().all(|mode| *mode == ReferenceAccessMode::AtomicAccumulate)
            }
        }
    }

    /// Rewrites `region` so every reference input with `Some(axis)` in `mapped_inputs` has a unit batch dimension at
    /// `axis`, prepending `index(axis, 0)` to its reference accesses and window masks and rewriting nested
    /// [`ConditionOperation`](ryft_core::ConditionOperation) and [`WhileOperation`](ryft_core::WhileOperation) regions
    /// recursively.
    fn rewrite_region(
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        mapped_inputs: &[Option<usize>],
        extra_input_types: &[ArrayIrType],
        rewritten_regions: &mut RewrittenRegionCache<Extension>,
    ) -> Result<
        (FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>, Vec<Option<usize>>),
        KernelTransformError,
    > {
        // Widen mapped reference inputs with a unit batch dimension and preserve region constants.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<Extension>>::new();
        let mut atoms = vec![None; region.atoms().len()];
        let mut mapped = BTreeMap::new();
        for (&original, &axis) in region.input_ids().iter().zip(mapped_inputs) {
            let mut r#type = region.atoms()[original.index()].r#type().into_owned();
            if let Some(axis) = axis {
                let ArrayIrType::Reference(reference) = r#type else {
                    return Err(unsupported("mapped kernel region input must be an array reference"));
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
        for (index, atom) in region.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                atoms[index] = Some(builder.add_constant(value.clone()));
            }
        }

        // Import attached regions that are not rewritten recursively at most once per distinct region identifier.
        let verbatim_ids = region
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
            .map(|&id| region.with_id(id))
            .collect::<Result<Vec<_>, _>>()
            .map_err(KernelError::from)?;
        let imported = builder.import_regions(&verbatim_regions).map_err(KernelError::from)?;
        let verbatim_regions = verbatim_ids.into_iter().zip(imported).collect::<BTreeMap<_, _>>();

        // Rewrite instructions, widening carried mapped references across control flow and prepending static unit axis
        // selections onto window masks and reference accesses.
        for instruction in region.instructions() {
            if matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Condition(_) | ArrayIrOperation::While(_)),
            ) {
                let operation = instruction.operation();
                let mut attached = Vec::with_capacity(instruction.regions().len());
                let mut child_outputs = Vec::with_capacity(instruction.regions().len());
                for (region_index, &child_id) in instruction.regions().iter().enumerate() {
                    let child_region = region.with_id(child_id).map_err(KernelError::from)?;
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
                    let (imported_id, child_mapped_outputs) =
                        if let Some((program, outputs)) = rewritten_regions.get(&key) {
                            (builder.intern_callee(program, None).map_err(KernelError::from)?, outputs.clone())
                        } else {
                            let (child_program, outputs) =
                                Self::rewrite_region(child_region, &key.1, &[], rewritten_regions)?;
                            let child_program = Arc::new(child_program);
                            let imported_id = builder.intern_callee(&child_program, None).map_err(KernelError::from)?;
                            rewritten_regions.insert(key, (child_program, outputs.clone()));
                            (imported_id, outputs)
                        };
                    attached.push(imported_id);
                    child_outputs.push(child_mapped_outputs);
                }

                let mut instruction_mapped_outputs = Vec::with_capacity(instruction.outputs().len());
                for output_index in 0..instruction.outputs().len() {
                    let mut output_axis = operation
                        .reference_output_identity_input(output_index)
                        .and_then(|input_index| instruction.inputs().get(input_index))
                        .and_then(|input| mapped.get(input).copied());
                    let provenances = operation.output_region_provenance(output_index);
                    for provenance in &provenances {
                        let branch_axis = child_outputs[provenance.region_index][provenance.output_index];
                        match output_axis {
                            None => output_axis = branch_axis,
                            Some(existing) if Some(existing) == branch_axis => {}
                            Some(_) => {
                                return Err(unsupported(format!(
                                    "operation `{}` forwards incompatible mapped reference axes through output \
                                     {output_index}",
                                    operation.name(),
                                )));
                            }
                        }
                    }
                    if output_axis.is_some()
                        && provenances.iter().any(|provenance| {
                            child_outputs[provenance.region_index][provenance.output_index] != output_axis
                        })
                    {
                        return Err(unsupported(format!(
                            "operation `{}` forwards incompatible mapped reference axes through output {output_index}",
                            operation.name(),
                        )));
                    }
                    instruction_mapped_outputs.push(output_axis);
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
                        return Err(unsupported(format!(
                            "operation `{}` uses mapped reference input {input_index} outside a reference access",
                            instruction.operation().name(),
                        )));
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
                return Err(unsupported(format!(
                    "operation `{}` forwards a mapped reference input through an aliased output",
                    instruction.operation().name(),
                )));
            }

            let mut rewritten = instruction.clone();
            for (input_index, input) in instruction.inputs().iter().enumerate() {
                let Some(&axis) = mapped.get(input) else { continue };
                let descriptors =
                    validated_reference_access_descriptors(rewritten.operation(), rewritten.inputs().len())
                        .map_err(KernelError::from)?;
                let descriptor = descriptors[input_index].as_ref().ok_or_else(|| {
                    unsupported(format!(
                        "operation `{}` uses mapped reference input {input_index} outside a reference access",
                        instruction.operation().name(),
                    ))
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
        let mapped_outputs = region.output_ids().iter().map(|output| mapped.get(output).copied()).collect::<Vec<_>>();
        let outputs = region.output_ids().iter().map(|output| atoms[output.index()].unwrap()).collect::<Vec<_>>();
        let input_count = region.input_ids().len() + extra_input_types.len();
        let output_count = outputs.len();
        let program = builder
            .build(outputs, vec![Placeholder; input_count], vec![Placeholder; output_count])
            .map_err(KernelError::from)?;
        Ok((program, mapped_outputs))
    }
}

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
                error @ KernelTransformError::Kernel(_) => ProgramError::custom(error).into(),
                error @ KernelTransformError::Initialization(_) => ProgramError::custom(error).into(),
                KernelTransformError::Batching(error) => error,
                error @ KernelTransformError::Unsupported { .. } => ProgramError::custom(error).into(),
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
    /// does not match that output count, [`BatchingError::Type`] when a write-only output is not an array, and the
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
        let output_accesses = definition
            .operation()
            .parameters()
            .iter()
            .filter(|parameter| parameter.access() != KernelParameterAccess::ReadOnly)
            .map(KernelParameter::access)
            .collect::<Vec<_>>();
        if axes.len() != output_accesses.len() {
            return Err(BatchingError::MisalignedBatchAxes {
                message: format!("expected {} output batch axes but got {}", output_accesses.len(), axes.len()),
            });
        }
        check_count!("output", values, output_accesses.len(), ProgramError);
        values
            .into_iter()
            .zip(axes)
            .zip(output_accesses)
            .map(|((mut value, &axis), access)| {
                if access != KernelParameterAccess::WriteOnly {
                    return ArrayIrBatch::new(value, BatchAxis::from_optional_position(axis));
                }
                let ArrayIrType::Array(output_type) = value.r#type().into_owned() else {
                    return Err(TypeError::invalid("kernel write-only output must be an array").into());
                };
                if let Some(mesh) = &self.mesh
                    && !matches!(self.axis_sharding, ShardingDimension::Replicated)
                {
                    let mut dimensions = vec![ShardingDimension::Replicated; output_type.rank()];
                    if let (_, Some(batch_axis)) =
                        output_type.normalize_batch_axis(BatchAxis::from_optional_position(axis))?
                    {
                        dimensions[batch_axis] = self.axis_sharding.clone();
                    }
                    let sharding = Sharding::new(mesh.clone(), dimensions)
                        .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?;
                    let target_sharding = match output_type.sharding() {
                        Some(existing) => sharding
                            .clone()
                            .with_varying_manual_axes(existing.varying_manual_axes().iter().cloned())
                            .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?,
                        None => sharding.clone(),
                    };
                    if output_type.sharding() != Some(&target_sharding) {
                        let has_non_explicit_axis = axis.is_some()
                            && matches!(
                                &self.axis_sharding,
                                ShardingDimension::Sharded(names)
                                    if names.iter().any(|name| mesh.axis_type(name) != Some(MeshAxisType::Explicit)),
                            );
                        let operation = if has_non_explicit_axis {
                            let target_type = output_type
                                .clone()
                                .with_sharding(target_sharding)
                                .map_err(|error| BatchingError::MisalignedBatchAxes { message: error.to_string() })?;
                            ArrayOperation::Broadcast(BroadcastOperation::new(
                                target_type,
                                (0..output_type.rank()).collect(),
                            ))
                        } else {
                            ArrayOperation::Reshard(ReshardOperation::new(sharding))
                        };
                        value = context.bind(operation, vec![], std::slice::from_ref(&value))?.remove(0);
                    }
                }
                ArrayIrBatch::new(value, BatchAxis::from_optional_position(axis))
            })
            .collect::<Result<Vec<_>, _>>()
    }
}

/// Prepares the packed `inputs` of a call of `definition` for batching it over the batch extent of `context` (refer to
/// [`BatchingContext::axis_extent`]), for the batching rule of [`KernelOperation`] and for those of the operation
/// families that embed kernel calls.
///
/// Unbatched input types are first validated against [`KernelCallOperation::output_types_for`], which checks input
/// count, array types, memory spaces, layouts, pending reduction state, and shared mesh placement. The batch axis
/// sharding is the sharding of [`BatchingContext::axis_sharding`] reconciled with the sharding that the mapped array
/// inputs carry along their batch axes, and validated against the shared mesh when inputs are placed. A batch is formed
/// when an input is mapped, when the batch may be empty, or when the call has no inputs, and its grid axis requires a
/// static batch extent. Every batch item then updates its own copy of each read-write input that the body mutates
/// (refer to [`KernelDefinition::mutated_inputs`]), so each replicated input of such a parameter is broadcast in the
/// parent context to a leading batch axis, which the batch axis sharding places when the input is placed. Calls with
/// scalar prefetched inputs keep their inputs, because batching rejects them. Otherwise, every input is replicated and
/// the batch extent is positive, so one unbatched call serves every batch item and the extent may be symbolic.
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
/// when the batch extent is not a dimension, [`BatchingError::UnsupportedOperation`] when a batch is formed over an
/// extent that is not static, [`BatchingError::MisalignedBatchAxes`] when the mapped inputs place their batch axes
/// differently from each other or from the explicit sharding of `context` or when the reconciled sharding is invalid on
/// the shared mesh, and the errors of binding the broadcasts otherwise.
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

    // A batch is formed when an input is mapped, when the batch may be empty, or when the call has no inputs, and its
    // grid axis requires a static extent. Every batch item then updates its own copy of each read-write input that the
    // body mutates, so replicated inputs of such parameters are broadcast to a leading batch axis. On an empty batch,
    // the batched kernel thus appends an empty parallel grid axis and never executes its body.
    let is_batch_formed = extent_type.bounds().lower() == 0
        || inputs.is_empty()
        || inputs.iter().any(|input| !input.batch_axis().is_replicated());
    let explicit_batch_size = match extent_type.extent() {
        Some(batch_size) => is_batch_formed.then_some(batch_size),
        None if is_batch_formed => {
            return Err(BatchingError::UnsupportedOperation {
                message: "kernel batching requires a static extent for the batch grid axis".to_owned(),
            });
        }
        None => None,
    };
    if let Some(batch_size) = explicit_batch_size
        && definition.operation().prefetch_types().is_empty()
    {
        for (input, is_mutated) in inputs.iter_mut().zip(definition.mutated_inputs()) {
            if is_mutated && input.batch_axis().is_replicated() {
                let ArrayIrType::Array(array_type) = input.value().r#type().into_owned() else { unreachable!() };
                let batched_type = array_type.batched(0, Dimension::Static(batch_size), axis_sharding.clone())?;
                let output_axes = (1..=array_type.rank()).collect::<Vec<_>>();
                let broadcasted = context
                    .parent()
                    .bind(
                        ArrayOperation::Broadcast(BroadcastOperation::new(batched_type, output_axes)),
                        vec![],
                        std::slice::from_ref(input.value()),
                    )?
                    .remove(0);
                *input = ArrayIrBatch::new(broadcasted, BatchAxis::from_position(0))?;
            }
        }
    }
    Ok(PreparedKernelBatch { inputs, explicit_batch_size, mesh, axis_sharding })
}

/// Memoization table mapping `(region_id, mapped_input_axes)` to its rewritten region and mapped output axes.
type RewrittenRegionCache<Extension> = BTreeMap<
    (RegionId, Vec<Option<usize>>),
    (Arc<FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>>, Vec<Option<usize>>),
>;

/// Creates a diagnostic for an unsupported transform input contract.
fn unsupported(message: impl Into<String>) -> KernelTransformError {
    KernelTransformError::Unsupported { message: message.into() }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, ArrayReferenceDischarge, ArraySliceAxis, AssertOperation, AssertionError, AttachedRegions, Axis,
        Batch, BatchAxisSpecification, BatchedProgram, BatchingTracer, CALL_OPERATION_NAME, CallOperation,
        ComparisonDirection, Condition, ConditionOperation, DimensionValue, DimensionVariable, EffectClass,
        EmptyRegionDriver, GUARD_OPERATION_NAME, GuardOperation, Layout, MeshAxis, NegOperation, NestedTracingContext,
        ProgramBatchingOutputAxesPolicy, ProjectedValue, RecursiveBatchingDriver, ReferenceAddUpdate,
        ReferenceAtomicAddUpdate, ReferenceDischargeContext, ReferenceDischargeValue, ReferenceDischargeableOperation,
        ReferenceRead, ReferenceWrite, ReferenceWriteOperation, SCAN_OPERATION_NAME, ScanOperation, SemanticKeyEncoder,
        Shape, TiledLayout, Tracer,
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
    use crate::operations::NoKernelExtension;

    use super::*;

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
            Grid::new(vec![]).unwrap(),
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

    /// Batches a call of `definition`, whose parameters are a read-only `i32[2]` input and a read-write `i32[2]`
    /// accumulator, over the mapped input `[[1, 2], [3, 4], [5, 6]]` and the replicated accumulator `[10, 20]`.
    fn batch_replicated_accumulator(
        definition: &KernelDefinition,
    ) -> Result<Vec<ArrayIrBatch<ArrayIrValue<Array>>>, BatchingError> {
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
        );
        let callees = [Arc::new(definition.body().clone())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let accumulator = Array::vector(vec![10i32, 20]).unwrap();
        KernelOperation::Call(definition.operation().clone()).batch(
            &context,
            &driver,
            &[
                ArrayIrBatch::new(ArrayIrValue::Array(input), Some(0)).unwrap(),
                ArrayIrBatch::replicated(ArrayIrValue::Array(accumulator)),
            ],
        )
    }

    #[test]
    fn test_kernel_transform_error() {
        let kernel = KernelTransformError::Kernel(KernelError::Program(ProgramError::MalformedProgram(
            "missing entry region".to_owned(),
        )));
        let initialization = KernelTransformError::Initialization(KernelInitializationError::Program(
            ProgramError::MalformedProgram("missing entry region".to_owned()),
        ));
        let batching = KernelTransformError::Batching(BatchingError::EmptyBatch);
        let unsupported_error =
            KernelTransformError::Unsupported { message: "batch axes must match every kernel parameter".to_owned() };

        assert_eq!(kernel.to_string(), "encountered malformed program: missing entry region");
        assert_eq!(initialization.to_string(), "encountered malformed program: missing entry region");
        assert_eq!(batching.to_string(), BatchingError::EmptyBatch.to_string());
        assert_eq!(
            unsupported_error.to_string(),
            "kernel transform is unsupported: batch axes must match every kernel parameter",
        );

        assert_eq!(format!("{kernel:?}"), "Kernel(Program(MalformedProgram(\"missing entry region\")))");
        assert_eq!(
            format!("{initialization:?}"),
            "Initialization(Program(MalformedProgram(\"missing entry region\")))",
        );
        assert_eq!(format!("{batching:?}"), "Batching(EmptyBatch)");
        assert_eq!(
            format!("{unsupported_error:?}"),
            "Unsupported { message: \"batch axes must match every kernel parameter\" }",
        );

        assert_eq!(kernel, kernel.clone());
        assert_ne!(kernel, initialization);
        assert_ne!(batching, unsupported_error);
        let set = HashSet::from([kernel.clone(), initialization.clone(), batching.clone(), unsupported_error.clone()]);
        assert_eq!(set.len(), 4);
        assert!(set.contains(&kernel));
        assert!(set.contains(&initialization));
        assert!(set.contains(&batching));
        assert!(set.contains(&unsupported_error));
    }

    #[test]
    fn test_kernel_definition_mutated_inputs() {
        // Read-only inputs, unmutated read-write inputs, and trailing scalar prefetch inputs report `false`, while
        // write-only parameters have no call input slot and mutated read-write inputs (i.e., atomic or non-atomic)
        // report `true`.
        let scalar = ArrayType::scalar(DataType::I32);
        let call = mapped_call(
            Grid::new(vec![]).unwrap(),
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
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(scalar, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            references[1].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap();
        let batched = definition.batched(3, &[Some(0), Some(0)], 10).unwrap();
        assert_eq!(batched.operation().grid().rank(), 1);
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:dimension<batch ∈ [0, 3)> .
                let %3:i32[] = reference_read [transforms=[index(axis=0, index=0)]] %0
                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                in ()"},
        );
        assert_eq!(
            batched.operation().output_types(),
            vec![ArrayIrType::Array(ArrayType::new_static(DataType::I32, [3]))],
        );
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [3]), &[2i32, 5, 9]).unwrap();
        assert_eq!(batched.interpret(vec![input.clone()], 10).unwrap(), vec![input]);
        let shared = definition.batched(3, &[None, Some(0)], 10).unwrap();
        let input = Array::from_elements(ArrayType::scalar(DataType::I32), &[7i32]).unwrap();
        assert_eq!(
            shared.interpret(vec![input], 10).unwrap(),
            vec![Array::from_elements(ArrayType::new_static(DataType::I32, [3]), &[7i32, 7, 7]).unwrap()],
        );
        let empty = definition.batched(0, &[Some(0), Some(0)], 0).unwrap();
        assert_eq!(empty.operation().parameters()[0].mapping().boundary_policy(), BoundaryPolicy::InBounds);
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [0]), &[] as &[i32]).unwrap();
        assert_eq!(empty.interpret(vec![input.clone()], 0).unwrap(), vec![input.clone()]);
        assert_eq!(
            empty.interpret_interleavings(vec![input.clone()], &KernelDebugOptions::default(), 4).unwrap().len(),
            1,
        );
    }

    #[test]
    fn test_kernel_definition_batched_tile_load_and_store() {
        // Dynamically positioned tile loads and stores receive leading static batch selections on their mapped
        // references while keeping their per-item tile shapes and dynamic start arithmetic.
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
        // Local scratch allocations stay private per invocation and keep their per-item shape, while mapped
        // parameter accesses prepend their static batch selection.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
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
                in ()"},
        );
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[10i32, 20, 30, 40]).unwrap();
        assert_eq!(batched.interpret(vec![input.clone()], 10), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_batched_independent_copy_transforms() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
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
        assert_eq!(batched.interpret(vec![input], 10).unwrap(), vec![output]);
    }

    #[test]
    fn test_kernel_definition_batched_window_masks() {
        // Prepending `index(axis, 0)` onto a `WindowMaskOperation` squeezes out the unit batch axis, so the validity
        // mask retains its original shape and still qualifies the paired `MaskedStoreOperation` as a complete write.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![5i32, 7]).unwrap()));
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

        // Prepending `index(axis, 0)` onto a `WindowMaskOperation` that already carries transforms preserves those
        // downstream transforms after the batch selection.
        let prefix = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] };
        let tail = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(2, 1, 1)] };
        let sliced_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::I32, [3]), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut sliced_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = sliced_builder.add_input(sliced_call.parameters()[0].body_type());
        let head_value = sliced_builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
        let tail_value = sliced_builder.add_constant(ArrayIrValue::Array(Array::vector(vec![9i32]).unwrap()));
        let mask = sliced_builder
            .add_instruction(
                WindowMaskOperation::new().with_transforms(vec![prefix.clone()]),
                vec![],
                vec![output],
                None,
            )
            .unwrap()[0];
        sliced_builder
            .add_instruction(
                MaskedStoreOperation::new().with_transforms(vec![prefix]),
                vec![],
                vec![output, head_value, mask],
                None,
            )
            .unwrap();
        sliced_builder
            .add_instruction(
                ReferenceWriteOperation::new().with_transforms(vec![tail]),
                vec![],
                vec![output, tail_value],
                None,
            )
            .unwrap();
        let sliced_definition =
            KernelDefinition::new(sliced_call, sliced_builder.build(vec![], vec![Placeholder], vec![]).unwrap())
                .unwrap();
        let batched_sliced = sliced_definition.batched(2, &[Some(0)], 10).unwrap();
        assert_eq!(
            batched_sliced.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 3]>, %1:dimension<batch ∈ [0, 2)> .
                let %2:bool[2] = window_mask [transforms=[index(axis=0, index=0), slice(axes=[0:2])]] %0
                    %3:i32[2] = const [1, 2]
                    %4:i32[1] = const [9]
                    () = masked_store [transforms=[index(axis=0, index=0), slice(axes=[0:2])]] %0 %3 %2
                    () = reference_write [transforms=[index(axis=0, index=0), slice(axes=[2:3])]] %0 %4
                in ()"},
        );
        assert_eq!(
            batched_sliced.interpret(vec![], 10),
            Ok(vec![
                Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 9, 1, 2, 9]).unwrap(),
            ]),
        );

        // Masked edge tiles keep per-tile window validity when batched across multiple items.
        let tiled_window = ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::Masked,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let tiled_call = mapped_call(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (ArrayType::new_static(DataType::I32, [3]), KernelParameterAccess::ReadOnly, tiled_window.clone()),
                (ArrayType::new_static(DataType::I32, [3]), KernelParameterAccess::WriteOnly, tiled_window),
            ],
            vec![],
        )
        .unwrap();
        let mut tiled_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let source = tiled_builder.add_input(tiled_call.parameters()[0].body_type());
        let destination = tiled_builder.add_input(tiled_call.parameters()[1].body_type());
        tiled_builder.add_input(ArrayIrType::Dimension(tiled_call.coordinate_types()[0].clone()));
        let fallback = tiled_builder.add_constant(ArrayIrValue::Array(Array::vector(vec![0i32, 0]).unwrap()));
        let source_mask =
            tiled_builder.add_instruction(WindowMaskOperation::new(), vec![], vec![source], None).unwrap()[0];
        let tile = tiled_builder
            .add_instruction(MaskedLoadOperation::new(), vec![], vec![source, source_mask, fallback], None)
            .unwrap()[0];
        let negated = tiled_builder
            .add_instruction(ArrayIrOperation::from(ArrayOperation::Neg(NegOperation::new())), vec![], vec![tile], None)
            .unwrap()[0];
        let destination_mask =
            tiled_builder.add_instruction(WindowMaskOperation::new(), vec![], vec![destination], None).unwrap()[0];
        tiled_builder
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![destination, negated, destination_mask], None)
            .unwrap();
        let tiled_definition =
            KernelDefinition::new(tiled_call, tiled_builder.build(vec![], vec![Placeholder; 3], vec![]).unwrap())
                .unwrap();
        let batched_tiled = tiled_definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let expected =
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[-1i32, -2, -3, -4, -5, -6]).unwrap();
        assert_eq!(batched_tiled.interpret(vec![input], 10), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_batched_nested() {
        // Repeated batching appends independent batch grid coordinates and composes static unit axis selections, both
        // directly on `KernelDefinition` and through nested `Batch::batch` transforms.
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let once = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let twice = once.batched(3, &[Some(1), Some(0)], 10).unwrap();
        assert_eq!(twice.operation().grid().rank(), 2);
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

        let eager = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let nested_output = eager
            .batch(
                |outer| {
                    let context = outer.context().clone();
                    Ok(context.batch(
                        |inner| {
                            let outputs =
                                KernelCall::call_kernel(&definition, &[ProjectedValue::new(inner, scalar.clone())])?;
                            Ok(outputs[0].clone().into_value())
                        },
                        outer,
                        BatchAxis::from_position(0),
                        BatchAxis::from_position(0),
                        None,
                    )?)
                },
                ArrayIrValue::Array(input),
                BatchAxis::from_position(1),
                BatchAxis::from_position(0),
                None,
            )
            .unwrap();
        assert_eq!(nested_output, ArrayIrValue::Array(expected));
    }

    #[test]
    fn test_kernel_definition_batched_condition() {
        type BranchTracer = Tracer<NestedTracingContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>>;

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
                |values: Vec<BranchTracer>| {
                    values[0].write(&zeros::<f32, _>(values[0].context(), [2, 2])?)?;
                    Ok(values)
                },
                |values: Vec<BranchTracer>| Ok(values),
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

        // A shared branch attached to both arms with identical mapped inputs stays one interned region root.
        let scalar = ArrayType::scalar(DataType::I32);
        let shared_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = branch.add_input(shared_call.parameters()[0].body_type());
        let value = branch.add_input(ArrayIrType::Array(scalar));
        branch
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
            .unwrap();
        let branch = branch
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let mut shared_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = shared_builder.add_input(shared_call.parameters()[0].body_type());
        let predicate = shared_builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let value = shared_builder.add_constant(ArrayIrValue::Array(Array::scalar(7i32).unwrap()));
        let branch = shared_builder.import_region(branch.entry_region_ref());
        shared_builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch, branch],
                vec![predicate, reference, value],
                None,
            )
            .unwrap();
        let shared_definition =
            KernelDefinition::new(shared_call, shared_builder.build(vec![], vec![Placeholder], vec![]).unwrap())
                .unwrap();
        let batched_shared = shared_definition.batched(2, &[Some(0)], 10).unwrap();
        let attached = batched_shared.body().instructions()[0].regions();
        assert_eq!(attached.len(), 2);
        assert_eq!(attached[0], attached[1]);
        assert_eq!(
            batched_shared.interpret(vec![], 10),
            Ok(vec![Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[7i32, 7]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_batched_while() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::I32, [3]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context().clone();
            let initial = context.lift(ArrayIrValue::Array(Array::scalar(0i32)?))?;
            let carried = for_loop(&context, 0..3, vec![references[0].clone(), initial], |index, values| {
                let loop_context = index.context().clone();
                let element = values[0].read_through(
                    &[ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }],
                    std::slice::from_ref(&index),
                )?;
                let sum = loop_context
                    .bind(
                        ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                        vec![],
                        &[values[1].clone(), element],
                    )?
                    .remove(0);
                Ok(vec![values[0].clone(), sum])
            })?;
            references[1].write(&carried[1])
        })
        .unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 3]>, %1:ref<i32[1]>, %2:dimension<batch ∈ [0, 2)> .
                let %3:i64[] = const 0
                    %4:i32[] = const 0
                    %5:i64[], %6:ref<i32[1, 3]>, %7:i32[] = while [iteration_bound=3] %3 %0 %4 [
                        condition={
                            lambda %0:i64[], %1:ref<i32[1, 3]>, %2:i32[] .
                            let %3:i64[] = const 3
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
                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %7
                in ()"
            },
        );
        let input =
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 3, 10, 20, 30]).unwrap();
        let expected = Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[6i32, 60]).unwrap();
        assert_eq!(batched.interpret(vec![input], 10), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_batched_shared_atomic_read_write() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadWrite).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
            references[1].atomic_add_update(&references[0].read()?)
        })
        .unwrap();
        let batched = definition.batched(3, &[Some(0), None], 10).unwrap();
        assert_eq!(
            batched.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[1, 2]>, %1:ref<i32[2]>, %2:dimension<batch ∈ [0, 3)> .
                let %3:i32[2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                    () = reference_atomic_add_update %1 %3
                in ()"},
        );
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let initial = Array::from_elements(vector.clone(), &[10i32, 20]).unwrap();
        let expected = Array::from_elements(vector.clone(), &[19i32, 32]).unwrap();
        assert_eq!(batched.interpret(vec![input.clone(), initial.clone()], 10), Ok(vec![expected]));

        // Deriving the axes from batched inputs never shares a mutated read-write input, because every batch item
        // must update its own copy of it.
        assert_eq!(definition.mutated_inputs(), vec![false, true]);
        assert_eq!(
            definition
                .batched_inputs(
                    &[
                        ArrayIrBatch::new(ArrayIrValue::Array(input), Some(0)).unwrap(),
                        ArrayIrBatch::replicated(ArrayIrValue::Array(initial)),
                    ],
                    10,
                )
                .unwrap_err(),
            KernelTransformError::Unsupported {
                message: "writable parameter 1 requires a mapped batch axis".to_owned(),
            },
        );

        // An unmutated read-write parameter never writes, so sharing it across batch items is also race-free.
        let unmutated: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let _ = references[1].read()?;
            Ok(())
        })
        .unwrap();
        assert!(unmutated.batched(2, &[Some(0), None], 10).is_ok());
        assert_eq!(unmutated.mutated_inputs(), vec![false, false]);

        // Mixing reads with atomic accumulations on an unmapped read-write parameter would race across batch items.
        let mixed: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![whole_array_parameter(vector, KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap(),
            |(references, _)| {
                let current = references[0].read()?;
                references[0].atomic_add_update(&current)
            },
        )
        .unwrap();
        assert!(matches!(
            mixed.batched(2, &[None], 10),
            Err(KernelTransformError::Unsupported { message })
                if message == "writable parameter 0 requires a mapped batch axis",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_errors() {
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap();
        assert!(matches!(
            definition.batched(2, &[None], 10),
            Err(KernelTransformError::Unsupported { message })
                if message == "writable parameter 0 requires a mapped batch axis",
        ));
        assert!(matches!(
            definition.batched(2, &[], 10),
            Err(KernelTransformError::Unsupported { message })
                if message == "batch axes must match every kernel parameter",
        ));
        assert!(matches!(
            definition.batched(2, &[Some(2)], 10),
            Err(KernelTransformError::Batching(BatchingError::Type(TypeError::Invalid { message })))
                if message == "cannot insert dimension at index 2 for rank-0 array type",
        ));

        // Scalar prefetched inputs must be specialized before batching.
        let prefetched: KernelDefinition = KernelDefinition::trace_with_prefetch(
            KernelCallOperation::new_with_prefetch(Grid::new(vec![]).unwrap(), vec![], vec![scalar]).unwrap(),
            |_| Ok(()),
        )
        .unwrap();
        assert!(matches!(
            prefetched.batched(2, &[], 10),
            Err(KernelTransformError::Unsupported { message })
                if message == "scalar prefetched inputs must be specialized before batching",
        ));

        // Mapped parameters with an explicit physical layout are rejected.
        let tiled_type = ArrayType::new_static(DataType::I32, [2, 2])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let laid_out: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![whole_array_parameter(tiled_type, KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap(),
            |(references, _)| references[0].write(&references[0].read()?),
        )
        .unwrap();
        assert!(matches!(
            laid_out.batched(2, &[Some(0)], 10),
            Err(KernelTransformError::Unsupported { message })
                if message == "mapped parameter 0 has an explicit layout",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_rejects_non_access_reference_uses() {
        // Passing a mapped reference into an unsupported higher-order operation such as `call` has no access path to
        // receive the batch selection.
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let mut callee = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = callee.add_input(call.parameters()[0].body_type());
        let value = callee.add_input(ArrayIrType::Array(scalar));
        callee
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
            .unwrap();
        let callee = callee
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = builder.add_input(call.parameters()[0].body_type());
        let value = builder.add_constant(ArrayIrValue::Array(Array::scalar(7i32).unwrap()));
        let callee = builder.import_region(callee.entry_region_ref());
        builder
            .add_instruction(ArrayIrOperation::Call(CallOperation::new(0)), vec![callee], vec![reference, value], None)
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call.clone(), body).unwrap();
        assert!(matches!(
            definition.batched(2, &[Some(0)], 10),
            Err(KernelTransformError::Unsupported { message })
                if message == format!(
                    "operation `{CALL_OPERATION_NAME}` uses mapped reference input 0 outside a reference access",
                ),
        ));

        // Forwarding a mapped reference through an aliased reference output of an unsupported loop such as `scan` is
        // rejected before region construction.
        let mut step = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        step.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = step.add_input(call.parameters()[0].body_type());
        let constant = step.add_constant(ArrayIrValue::Array(Array::scalar(7i32).unwrap()));
        step.add_instruction(ReferenceWriteOperation::new(), vec![], vec![carry, constant], None).unwrap();
        let step = step
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![carry],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let mut scan_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = scan_builder.add_input(call.parameters()[0].body_type());
        let step = scan_builder.import_program(step);
        scan_builder
            .add_instruction(ArrayIrOperation::Scan(ScanOperation::new(1, 2usize)), vec![step], vec![reference], None)
            .unwrap();
        let scan_definition =
            KernelDefinition::new(call, scan_builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert!(matches!(
            scan_definition.batched(2, &[Some(0)], 10),
            Err(KernelTransformError::Unsupported { message })
                if message == format!(
                    "operation `{SCAN_OPERATION_NAME}` forwards a mapped reference input through an aliased output",
                ),
        ));
    }

    #[test]
    fn test_kernel_definition_batched_unverified() {
        // Two batch items of 5,001 enumerated programs exceed the staging budget, so the proof of `batched` runs out
        // of it. The unverified batch declares an assertion for that overrun, like every such call, so it is accepted
        // where it is staged, and a consumer with a larger budget completes its qualification.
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
        assert_eq!(definition.batched(2, &[Some(0)], 2 * programs).map(|_| ()), Ok(()));
    }

    #[test]
    fn test_kernel_definition_batched_inputs() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call.clone(), |(references, _)| references[1].write(&references[0].read()?))
                .unwrap();
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        let (batched, axes) = definition
            .batched_inputs(&[ArrayIrBatch::new(ArrayIrValue::Array(input.clone()), Some(1)).unwrap()], 3)
            .unwrap();
        assert_eq!(axes, vec![Some(0)]);
        assert_eq!(
            batched.interpret(vec![input], 3).unwrap(),
            vec![Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[1i32, 4, 2, 5, 3, 6]).unwrap()],
        );
        let value =
            ArrayIrValue::Array(Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[7i32, 9]).unwrap());
        let (unmapped, axes) =
            definition.batched_inputs(&[ArrayIrBatch::new(value.clone(), None).unwrap()], 1).unwrap();
        assert_eq!(axes, vec![None]);
        assert_eq!(unmapped.semantic_key().unwrap(), definition.semantic_key().unwrap());

        // Even when all inputs are replicated, executable qualification rejects an uninitialized write-only output.
        let uninitialized: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        assert!(matches!(
            uninitialized.batched_inputs(&[ArrayIrBatch::new(value, None).unwrap()], 1),
            Err(KernelTransformError::Initialization(KernelInitializationError::IncompleteBody { parameter: 1 })),
        ));

        // Batching clears the layout of a mapped parameter, so a packed input with an explicit layout is rejected with
        // the underlying call signature type error.
        let layout = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let r#type = ArrayType::new_static(DataType::I32, [2, 3]).with_layout(layout);
        let input = Array::from_elements(r#type, &[1i32, 2, 3, 4, 5, 6]).unwrap();
        assert!(matches!(
            definition.batched_inputs(&[ArrayIrBatch::new(ArrayIrValue::Array(input), Some(1)).unwrap()], 3),
            Err(KernelTransformError::Kernel(KernelError::Type(TypeError::Invalid { message })))
                if message == format!("`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature"),
        ));

        // Mapped inputs whose batch extents disagree are rejected.
        let two_input_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let two_input_definition: KernelDefinition =
            KernelDefinition::trace(two_input_call, |(references, _)| references[2].write(&references[0].read()?))
                .unwrap();
        let first = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[1i32, 2, 3, 4]).unwrap();
        let second =
            Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[1i32, 2, 3, 4, 5, 6]).unwrap();
        assert!(matches!(
            two_input_definition.batched_inputs(
                &[
                    ArrayIrBatch::new(ArrayIrValue::Array(first), Some(0)).unwrap(),
                    ArrayIrBatch::new(ArrayIrValue::Array(second), Some(0)).unwrap(),
                ],
                3,
            ),
            Err(KernelTransformError::Unsupported { message })
                if message == "kernel inputs have different batch extents",
        ));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_rejects_dynamic_batch_extents() {
        // The batch grid axis requires a static extent.
        type TestContext = TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;
        let vector = ArrayType::new_static(DataType::I32, [4]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let items = DimensionVariable::new("items", DimensionBounds::new(0, Some(5)).unwrap());
        TestContext::trace(
            |(_, values): (Tracer<TestContext>, Tracer<TestContext>)| {
                assert!(matches!(
                    definition.batched_inputs(&[ArrayIrBatch::new(values.clone(), Some(0)).unwrap()], 1),
                    Err(KernelTransformError::Unsupported { message })
                        if message == "kernel batching requires a static extent for the batch grid axis",
                ));
                Ok(values)
            },
            (
                ArrayIrType::Dimension(DimensionType::from(Dimension::Dynamic(items.clone()))),
                ArrayIrType::Array(ArrayType::new(
                    DataType::I32,
                    Shape::new(vec![Dimension::Dynamic(items), Dimension::Static(4)]),
                )),
            ),
        )
        .unwrap();
    }

    #[test]
    fn test_kernel_definition_batched_inputs_placed() {
        // The kernel is physical, and the packed inputs are placed over a mesh in three different ways. The batched
        // call accepts them as they are. At the definition level, the write-only result is unplaced, whereas ordinary
        // operation batching propagates the batch axis sharding onto the write-only result over the mesh of the inputs.
        let definition = copy_definition();
        let item = sharded_type(&[2], vec![ShardingDimension::sharded(["y"])]);
        let shared = Array::from_elements(item, &[5.0f32, 6.0]).unwrap();
        for axis in ["x", "m"] {
            let input_type =
                sharded_type(&[2, 2], vec![ShardingDimension::sharded([axis]), ShardingDimension::sharded(["y"])]);
            let accumulator_type =
                sharded_type(&[2, 2], vec![ShardingDimension::sharded(["y"]), ShardingDimension::sharded([axis])]);
            let input = Array::from_elements(input_type, &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
            let accumulator = Array::from_elements(accumulator_type.clone(), &[0.0f32; 4]).unwrap();
            let inputs = [
                ArrayIrBatch::new(ArrayIrValue::Array(input.clone()), Some(0)).unwrap(),
                ArrayIrBatch::new(ArrayIrValue::Array(shared.clone()), None).unwrap(),
                ArrayIrBatch::new(ArrayIrValue::Array(accumulator.clone()), Some(1)).unwrap(),
            ];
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
            assert_eq!(
                batched.semantic_key().unwrap(),
                definition.batched(2, &[Some(0), None, Some(0), Some(1)], 4).unwrap().semantic_key().unwrap(),
            );

            // The host interpreter executes the placed arrays as ordinary host arrays.
            let copied = Array::from_elements(matrix, &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
            let accumulated = Array::from_elements(accumulator_type, &[5.0f32, 5.0, 6.0, 6.0]).unwrap();
            let outputs = batched.interpret(vec![input, shared.clone(), accumulator], 4).unwrap();
            assert_eq!(outputs, vec![copied, accumulated.clone()]);

            // Ordinary batching binds the batched call on the packed inputs and places the write-only batch axis on
            // the common batch axis sharding of the inputs.
            let sharded_copied_type =
                sharded_type(&[2, 2], vec![ShardingDimension::sharded([axis]), ShardingDimension::Replicated]);
            let sharded_copied = Array::from_elements(sharded_copied_type, &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
            let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
            let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
                parent,
                ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            );
            let callees = [Arc::new(definition.body().clone())];
            let regions = AttachedRegions::Callees(&callees);
            let driver = RecursiveBatchingDriver::new(&regions);
            let outputs =
                KernelOperation::Call(definition.operation().clone()).batch(&context, &driver, &inputs).unwrap();
            assert_eq!(
                outputs,
                vec![
                    ArrayIrBatch::new(ArrayIrValue::Array(sharded_copied), Some(0)).unwrap(),
                    ArrayIrBatch::new(ArrayIrValue::Array(accumulated), Some(1)).unwrap(),
                ],
            );
        }

        // Placed inputs on distinct meshes preserve the underlying `KernelCallOperation::output_types_for` diagnostic.
        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let other = ArrayType::new_static(DataType::F32, [2, 2])
            .with_sharding(
                Sharding::new(other_mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let input_type =
            sharded_type(&[2, 2], vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])]);
        let batch = |r#type: ArrayType, axis: isize| {
            ArrayIrBatch::new(ArrayIrValue::Array(Array::from_elements(r#type, &[0.0f32; 4]).unwrap()), Some(axis))
                .unwrap()
        };
        let shared = ArrayIrBatch::new(ArrayIrValue::Array(shared), None).unwrap();
        assert!(matches!(
            definition.batched_inputs(&[batch(input_type, 0), shared, batch(other, 0)], 4),
            Err(KernelTransformError::Kernel(KernelError::Type(TypeError::Invalid { message })))
                if message == format!("`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh"),
        ));
    }

    #[test]
    fn test_kernel_definition_batched_inputs_unverified() {
        // Explicit batch sizes form a batch even when every input is replicated, reject conflicting mapped extents,
        // and leave qualification overruns to downstream consumers.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let replicated = ArrayIrBatch::replicated(ArrayIrValue::Array(Array::vector(vec![3i32, 5]).unwrap()));
        let (empty, empty_axes) =
            definition.batched_inputs_unverified(std::slice::from_ref(&replicated), Some(0)).unwrap();
        assert_eq!(empty_axes, vec![Some(0)]);
        assert_eq!(empty.operation().grid().axes()[0].extent(), &Dimension::Static(0));

        let (repeated, repeated_axes) =
            definition.batched_inputs_unverified(std::slice::from_ref(&replicated), Some(2)).unwrap();
        assert_eq!(repeated_axes, vec![Some(0)]);
        assert_eq!(
            repeated.interpret(vec![Array::vector(vec![3i32, 5]).unwrap()], 2),
            Ok(vec![Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[3i32, 5, 3, 5]).unwrap()]),
        );

        let mapped = ArrayIrBatch::new(
            ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[1i32, 2, 3, 4]).unwrap(),
            ),
            Some(0),
        )
        .unwrap();
        assert!(matches!(
            definition.batched_inputs_unverified(&[mapped], Some(3)),
            Err(KernelTransformError::Unsupported { message })
                if message == "kernel inputs have different batch extents",
        ));

        let programs = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS / 2 + 1;
        let large = reversed_copy_definition(programs);
        let packed = ArrayIrBatch::new(
            ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::F32, [2, programs]), &vec![0f32; 2 * programs])
                    .unwrap(),
            ),
            Some(0),
        )
        .unwrap();
        let (unverified, axes) = large.batched_inputs_unverified(&[packed], None).unwrap();
        assert_eq!(axes, vec![Some(0)]);
        assert_eq!(validate_kernel_call(&unverified), Ok(()));
    }

    #[test]
    fn test_kernel_operation_batch() {
        let scalar = ArrayType::scalar(DataType::I32);
        let definition: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap(),
            |(references, _)| references[1].write(&references[0].read()?),
        )
        .unwrap();
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
        );
        let callees = [Arc::new(definition.body().clone())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let value = ArrayIrValue::Array(
            Array::from_elements(ArrayType::new_static(DataType::I32, [3]), &[2i32, 5, 9]).unwrap(),
        );
        let outputs = KernelOperation::Call(definition.operation().clone())
            .batch(&context, &driver, &[ArrayIrBatch::new(value.clone(), Some(0)).unwrap()])
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].value(), &value);
        assert_eq!(outputs[0].batch_axis_position(), Some(0));

        // End-to-end batching through `Batch::batch` over `EagerContext`.
        let batched_output = parent
            .batch(
                |input| {
                    let outputs = KernelCall::call_kernel(&definition, &[ProjectedValue::new(input, scalar.clone())])?;
                    Ok(outputs[0].clone().into_value())
                },
                value.clone(),
                BatchAxis::from_position(0),
                BatchAxis::from_position(0),
                None,
            )
            .unwrap();
        assert_eq!(batched_output, value);

        // Non-`Call` kernel operations must be batched as part of their enclosing kernel call.
        assert!(matches!(
            KernelOperation::<NoKernelExtension>::Wait(WaitOperation).batch(&context, &driver, &[]),
            Err(BatchingError::UnsupportedOperation { message })
                if message == format!(
                    "kernel operation `{WAIT_OPERATION_NAME}` must be batched through its complete kernel call",
                ),
        ));

        // A symbolic batch extent in `BatchingContext` that may be empty forms a batch even when every input is
        // replicated, and the batch grid axis requires a static extent.
        let symbolic_input_types = |lower: usize| {
            let extent = DimensionVariable::new("items", DimensionBounds::new(lower, Some(5)).unwrap());
            vec![ArrayIrType::Dimension(DimensionType::from(Dimension::Dynamic(extent))), scalar.clone().into()]
        };
        TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let dynamic_context =
                    BatchingContext::<_, ArrayIrBatchingPolicy>::new(inputs[0].context().clone(), inputs[0].clone());
                let replicated = ArrayIrBatch::new(inputs[1].clone(), None).unwrap();
                let batched = KernelOperation::Call(definition.operation().clone()).batch(
                    &dynamic_context,
                    &driver,
                    &[replicated],
                );
                assert!(matches!(
                    batched,
                    Err(BatchingError::UnsupportedOperation { message })
                        if message == "kernel batching requires a static extent for the batch grid axis",
                ));
                Ok(Vec::<Tracer<TracingContext<ArrayIrValue<Array>, KernelOperation>>>::new())
            },
            symbolic_input_types(0),
        )
        .unwrap();

        // A positive symbolic batch extent needs no batch grid axis when every input is replicated, so the unbatched
        // call is bound once and its result is replicated.
        TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let dynamic_context =
                    BatchingContext::<_, ArrayIrBatchingPolicy>::new(inputs[0].context().clone(), inputs[0].clone());
                let replicated = ArrayIrBatch::new(inputs[1].clone(), None).unwrap();
                let outputs = KernelOperation::Call(definition.operation().clone())
                    .batch(&dynamic_context, &driver, &[replicated])
                    .unwrap();
                assert_eq!(outputs.len(), 1);
                assert_eq!(outputs[0].batch_axis_position(), None);
                assert_eq!(outputs[0].value().r#type().as_ref(), &ArrayIrType::from(scalar.clone()));
                Ok(vec![outputs[0].value().clone()])
            },
            symbolic_input_types(1),
        )
        .unwrap();
    }

    #[test]
    fn test_kernel_operation_batch_replicated_atomic_read_write() {
        // Every batch item accumulates atomically into its own copy of the replicated accumulator.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let definition: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(vector, KernelParameterAccess::ReadWrite).unwrap(),
                ],
            )
            .unwrap(),
            |(references, _)| references[1].atomic_add_update(&references[0].read()?),
        )
        .unwrap();
        let expected =
            Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[11i32, 22, 13, 24, 15, 26]).unwrap();
        assert_eq!(
            batch_replicated_accumulator(&definition),
            Ok(vec![ArrayIrBatch::new(ArrayIrValue::Array(expected), Some(0)).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_operation_batch_replicated_read_write() {
        // Every batch item updates its own copy of the replicated accumulator non-atomically.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let definition: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(vector, KernelParameterAccess::ReadWrite).unwrap(),
                ],
            )
            .unwrap(),
            |(references, _)| references[1].add_update(&references[0].read()?),
        )
        .unwrap();
        let expected =
            Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[11i32, 22, 13, 24, 15, 26]).unwrap();
        assert_eq!(
            batch_replicated_accumulator(&definition),
            Ok(vec![ArrayIrBatch::new(ArrayIrValue::Array(expected), Some(0)).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_operation_batch_staged() {
        let scalar = ArrayType::scalar(DataType::I32);
        let definition: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap(),
            |(references, _)| references[1].write(&references[0].read()?),
        )
        .unwrap();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_type = scalar.clone().with_sharding(Sharding::replicated(mesh.clone(), 0)).unwrap();
        let traced_input_type = input_type.clone();
        let (_, staged) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let projected = ProjectedValue::new(inputs[0].clone(), traced_input_type);
                let outputs = KernelCall::call_kernel(&definition, &[projected])?;
                Ok(vec![outputs[0].clone().into_value()])
            },
            vec![ArrayIrType::Array(input_type)],
        )
        .unwrap();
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

        // Tracing directly through `BatchingContext` with an explicit batch axis sharding stages the same resharded
        // write-only output, and `EagerContext::batch` produces the sharded output eagerly.
        let packed_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let packed_type = ArrayType::new_static(DataType::I32, [2]).with_sharding(packed_sharding).unwrap();
        let (_, direct_program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let parent = inputs[0].context().clone();
                let extent = parent.lift(ArrayIrValue::Dimension(DimensionValue::constant(2)?))?;
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent)
                    .with_axis_sharding(ShardingDimension::sharded(["x"]));
                let tracer =
                    BatchingTracer::new(context, ArrayIrBatch::new(inputs[0].clone(), BatchAxis::from_position(0))?);
                let outputs = KernelCall::call_kernel(&definition, &[ProjectedValue::new(tracer, scalar.clone())])?;
                Ok(vec![outputs[0].clone().into_value().into_batch().into_value()])
            },
            vec![ArrayIrType::Array(packed_type.clone())],
        )
        .unwrap();
        assert_eq!(
            direct_program.to_string(),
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

        let replicated_input = ArrayIrValue::Array(
            Array::from_elements(scalar.clone().with_sharding(Sharding::replicated(mesh, 0)).unwrap(), &[11i32])
                .unwrap(),
        );
        let eager = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let specification = BatchAxisSpecification::default()
            .with_extent(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()))
            .with_sharding(ShardingDimension::sharded(["x"]));
        let eager_output = eager
            .batch(
                |input| {
                    let outputs = KernelCall::call_kernel(&definition, &[ProjectedValue::new(input, scalar.clone())])?;
                    Ok(outputs[0].clone().into_value())
                },
                replicated_input,
                BatchAxis::replicated(),
                BatchAxis::from_position(0),
                specification,
            )
            .unwrap();
        assert_eq!(eager_output, ArrayIrValue::Array(Array::from_elements(packed_type, &[11i32, 11]).unwrap()));
    }

    #[test]
    fn test_kernel_operation_batch_varying_manual_write_only() {
        // Write-only outputs whose inputs vary over manual mesh axes retain that manual variation when batching
        // restores an explicit batch axis sharding through `reshard` or a manual batch axis sharding through
        // `broadcast`.
        let scalar = ArrayType::scalar(DataType::I32);
        let definition: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(scalar, KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap(),
            |(references, _)| references[1].write(&references[0].read()?),
        )
        .unwrap();
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let callees = [Arc::new(definition.body().clone())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let stage = |axis: &str| {
            let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded([axis])])
                .unwrap()
                .with_varying_manual_axes(["m"])
                .unwrap();
            let packed_type = ArrayType::new_static(DataType::I32, [2]).with_sharding(sharding).unwrap();
            let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| {
                    let parent = inputs[0].context().clone();
                    let extent = parent.lift(ArrayIrValue::Dimension(DimensionValue::constant(2)?))?;
                    let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
                    let outputs = KernelOperation::Call(definition.operation().clone()).batch(
                        &context,
                        &driver,
                        &[ArrayIrBatch::new(inputs[0].clone(), BatchAxis::from_position(0))?],
                    )?;
                    Ok(vec![outputs[0].clone().into_value()])
                },
                vec![ArrayIrType::Array(packed_type)],
            )
            .unwrap();
            program
        };

        assert_eq!(
            stage("x").to_string(),
            indoc! {"
                lambda %0:i32[2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, \
                    [{'x'}], varying_manual={'m'}}] .
                let %1:dimension<2> = const 2
                    %2:i32[2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, \
                        [{}], varying_manual={'m'}}] = kernel_call [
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
                    %3:i32[2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, \
                        [{'x'}], varying_manual={'m'}}] = reshard \
                        [sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, [{'x'}]}] %2
                in (%3)"
            },
        );

        assert_eq!(
            stage("m").to_string(),
            indoc! {"
                lambda %0:i32[2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, \
                    [{'m'}], varying_manual={'m'}}] .
                let %1:dimension<2> = const 2
                    %2:i32[2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, \
                        [{}], varying_manual={'m'}}] = kernel_call [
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
                    %3:i32[2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, \
                        [{'m'}], varying_manual={'m'}}] = broadcast [
                        output_type=i32[2][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, \
                            [{'m'}], varying_manual={'m'}}],
                        output_axes=[0],
                    ] %2
                in (%3)"
            },
        );

        // When every input is replicated across a positive batch extent and the batching context declares an explicit
        // `axis_sharding`, the replicated write-only carrier is placed with replicated dimensions on the shared mesh
        // so outer batch output materialization preserves that mesh and batch axis sharding.
        let replicated_type = ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        let (_, replicated_program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let parent = inputs[0].context().clone();
                let extent = parent.lift(ArrayIrValue::Dimension(DimensionValue::constant(2)?))?;
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent)
                    .with_axis_sharding(ShardingDimension::sharded(["x"]));
                let outputs = KernelOperation::Call(definition.operation().clone()).batch(
                    &context,
                    &driver,
                    &[ArrayIrBatch::replicated(inputs[0].clone())],
                )?;
                assert_eq!(outputs[0].batch_axis(), BatchAxis::replicated());
                Ok(vec![outputs[0].clone().into_value()])
            },
            vec![ArrayIrType::Array(replicated_type)],
        )
        .unwrap();
        assert_eq!(
            replicated_program.to_string(),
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
                    %3:i32[][sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, []}] = reshard \
                        [sharding={mesh<['x'=2:explicit, 'm'=2:manual]>, []}] %2
                in (%3)"
            },
        );
    }

    #[test]
    fn test_kernel_operation_batch_beyond_staging_budget() {
        // Batching a call stages its batched call, so it accepts every batch whose call staging accepts. A batched
        // call whose qualification may exceed the staging budget declares an assertion and is left to its consumer,
        // whether the batch adds the grid points (e.g., two items of 5,001 programs) or leaves the call as it is
        // (e.g., a replicated input of 10,001 programs).
        let batch = |programs: usize, axis: BatchAxis| {
            let definition = reversed_copy_definition(programs);
            let vector = ArrayType::new_static(DataType::F32, [programs]);
            let packed =
                if axis.is_replicated() { vector.clone() } else { ArrayType::new_static(DataType::F32, [2, programs]) };
            TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
                |inputs: Vec<_>| {
                    let parent = inputs[0].context().clone();
                    let extent = parent.lift(ArrayIrValue::Dimension(DimensionValue::constant(2)?))?;
                    let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
                    let tracer = BatchingTracer::new(context, ArrayIrBatch::new(inputs[0].clone(), axis)?);
                    let outputs = KernelCall::call_kernel(&definition, &[ProjectedValue::new(tracer, vector.clone())])?;
                    Ok(vec![outputs[0].clone().into_value().into_batch().into_value()])
                },
                vec![ArrayIrType::Array(packed.clone())],
            )
            .map(|(output_types, program)| {
                let has_assertion = program.effects().classes().contains(EffectClass::OrderedAssertion);
                (output_types == vec![ArrayIrType::Array(packed)], has_assertion)
            })
        };
        let maximum = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
        assert_eq!(batch(maximum / 2, BatchAxis::from_position(0)), Ok((true, false)));
        assert_eq!(batch(maximum / 2 + 1, BatchAxis::from_position(0)), Ok((true, true)));
        assert_eq!(batch(maximum, BatchAxis::replicated()), Ok((true, false)));
        assert_eq!(batch(maximum + 1, BatchAxis::replicated()), Ok((true, true)));
    }

    #[test]
    fn test_kernel_operation_batch_empty() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let empty_matrix = ArrayType::new_static(DataType::I32, [0, 2]);
        let expected_empty = Array::from_elements(empty_matrix.clone(), &[] as &[i32]).unwrap();
        let eager = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let empty_extent = ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap());

        // Zero-input kernel with a failing assertion in its body must never execute when batched over 0 items.
        let zero_input_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(vector.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let zero_input_definition: KernelDefinition = KernelDefinition::trace(zero_input_call, |(references, _)| {
            let context = references[0].context();
            let false_condition = context.lift(ArrayIrValue::Array(Array::scalar(false)?))?;
            let assertion = ArrayIrOperation::Assert(AssertOperation::new("must not execute"));
            context.bind(assertion, vec![], &[false_condition])?;
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![1i32, 2])?))?;
            references[0].write(&value)
        })
        .unwrap();
        let empty_context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(eager, empty_extent.clone());
        let zero_callees = [Arc::new(zero_input_definition.body().clone())];
        let zero_regions = AttachedRegions::Callees(&zero_callees);
        let zero_driver = RecursiveBatchingDriver::new(&zero_regions);
        let zero_outputs = KernelOperation::Call(zero_input_definition.operation().clone())
            .batch(&empty_context, &zero_driver, &[])
            .unwrap();
        assert_eq!(
            zero_outputs,
            vec![ArrayIrBatch::new(ArrayIrValue::Array(expected_empty.clone()), BatchAxis::from_position(0)).unwrap()],
        );

        // An empty batch with a replicated read-only input appends a grid axis of extent 0 and executes no programs.
        let replicated_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let replicated_definition: KernelDefinition = KernelDefinition::trace(replicated_call, |(references, _)| {
            let context = references[0].context();
            let false_condition = context.lift(ArrayIrValue::Array(Array::scalar(false)?))?;
            let assertion = ArrayIrOperation::Assert(AssertOperation::new("must not execute"));
            context.bind(assertion, vec![], &[false_condition])?;
            references[1].write(&references[0].read()?)
        })
        .unwrap();
        let replicated_value = ArrayIrValue::Array(Array::vector(vec![3i32, 5]).unwrap());
        let empty_replicated = eager
            .batch(
                |input| {
                    let outputs =
                        KernelCall::call_kernel(&replicated_definition, &[ProjectedValue::new(input, vector.clone())])?;
                    Ok(outputs[0].clone().into_value())
                },
                replicated_value.clone(),
                BatchAxis::replicated(),
                BatchAxis::from_position(0),
                Some(empty_extent.clone()),
            )
            .unwrap();
        assert_eq!(empty_replicated, ArrayIrValue::Array(expected_empty.clone()));
        let single_extent = ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap());
        let single_error = eager
            .batch(
                |input| {
                    let outputs =
                        KernelCall::call_kernel(&replicated_definition, &[ProjectedValue::new(input, vector.clone())])?;
                    Ok(outputs[0].clone().into_value())
                },
                replicated_value.clone(),
                BatchAxis::replicated(),
                BatchAxis::from_position(0),
                Some(single_extent),
            )
            .unwrap_err();
        assert!(matches!(
            single_error,
            BatchingError::Program(error) if error.downcast_custom::<AssertionError>().is_some(),
        ));

        // Replicated non-atomic read-write input on an empty batch is broadcast to `[0, 2]` and never executes.
        let read_write_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(vector.clone(), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let read_write_definition: KernelDefinition = KernelDefinition::trace(read_write_call, |(references, _)| {
            let context = references[0].context();
            let false_condition = context.lift(ArrayIrValue::Array(Array::scalar(false)?))?;
            let assertion = ArrayIrOperation::Assert(AssertOperation::new("must not execute"));
            context.bind(assertion, vec![], &[false_condition])?;
            references[0].write(&references[0].read()?)
        })
        .unwrap();
        let empty_read_write = eager
            .batch(
                |input| {
                    let outputs =
                        KernelCall::call_kernel(&read_write_definition, &[ProjectedValue::new(input, vector.clone())])?;
                    Ok(outputs[0].clone().into_value())
                },
                replicated_value,
                BatchAxis::replicated(),
                BatchAxis::from_position(0),
                Some(empty_extent),
            )
            .unwrap();
        assert_eq!(empty_read_write, ArrayIrValue::Array(expected_empty));
    }

    #[test]
    fn test_kernel_operation_batch_discharged_guard() {
        // Batching a `GuardOperation` whose reference inputs were previously discharged preserves its
        // `reference_anchor_inputs`, so each anchored input refines independently instead of unifying across `%3`.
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
        let discharge_tracing = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let discharge_context = ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(discharge_tracing.clone());
        let first_initial = discharge_tracing.input(vector(&a).into());
        let second_initial = discharge_tracing.input(vector(&b).into());
        let first_reference = discharge_context.bind_discharged(ReferenceType::new(vector(&a)), first_initial).unwrap();
        let second_reference =
            discharge_context.bind_discharged(ReferenceType::new(vector(&b)), second_initial).unwrap();
        let dimension_input = discharge_tracing.input(c.clone().into());
        original
            .discharge_references(
                &discharge_context,
                &EmptyRegionDriver,
                &[
                    ReferenceDischargeValue::from(first_reference),
                    ReferenceDischargeValue::from(second_reference),
                    ReferenceDischargeValue::Value(dimension_input.clone()),
                    ReferenceDischargeValue::Value(dimension_input),
                ],
            )
            .unwrap();
        let discharged = KernelOperation::<NoKernelExtension>::Portable(
            discharge_tracing.builder().borrow().instructions()[0].operation().clone(),
        );
        let unanchored = KernelOperation::<NoKernelExtension>::Portable(ArrayIrOperation::Guard(
            GuardOperation::new("region", vec![vector(&p).into(), vector(&q).into(), p.clone().into(), q.into()])
                .with_retained_identities(retained),
        ));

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
            TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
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

        let (output_types, anchored_program) = batch_guard(&discharged);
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

        let (_, unanchored_program) = batch_guard(&unanchored);
        assert_eq!(
            anchored_program.encode_semantic_key(&mut SemanticKeyEncoder::new()),
            Err(TypeError::invalid(format!(
                "`{GUARD_OPERATION_NAME}` operations with discharged reference anchors have no semantic key encoding",
            ))
            .into()),
        );
        assert!(unanchored_program.encode_semantic_key(&mut SemanticKeyEncoder::new()).is_ok());
    }

    #[test]
    fn test_prepared_kernel_batch_inputs() {
        let definition = copy_definition();
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let mapped = ArrayIrBatch::new(
            ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::F32, [2, 2]), &[1f32, 2.0, 3.0, 4.0]).unwrap(),
            ),
            Some(0),
        )
        .unwrap();
        let shared = ArrayIrBatch::replicated(ArrayIrValue::Array(Array::vector(vec![5f32, 6.0]).unwrap()));
        let accumulator = ArrayIrBatch::replicated(ArrayIrValue::Array(Array::vector(vec![0f32, 0.0]).unwrap()));
        let prepared =
            prepare_batched_inputs(&context, &definition, vec![mapped.clone(), shared.clone(), accumulator]).unwrap();
        assert_eq!(prepared.inputs().len(), 3);
        assert_eq!(prepared.inputs()[0], mapped);
        assert_eq!(prepared.inputs()[1], shared);
    }

    #[test]
    fn test_prepared_kernel_batch_explicit_batch_size() {
        let definition = copy_definition();
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let vector = ArrayIrBatch::replicated(ArrayIrValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        let unbatched =
            prepare_batched_inputs(&context, &definition, vec![vector.clone(), vector.clone(), vector]).unwrap();
        assert_eq!(unbatched.explicit_batch_size(), None);
    }

    #[test]
    fn test_prepared_kernel_batch_mesh() {
        let definition = copy_definition();
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let vector = ArrayIrBatch::replicated(ArrayIrValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        let unplaced =
            prepare_batched_inputs(&context, &definition, vec![vector.clone(), vector.clone(), vector]).unwrap();
        assert_eq!(unplaced.mesh(), None);
    }

    #[test]
    fn test_prepared_kernel_batch_axis_sharding() {
        let definition = copy_definition();
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        )
        .with_axis_sharding(ShardingDimension::sharded(["x"]));
        let vector = ArrayIrBatch::replicated(ArrayIrValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        let prepared =
            prepare_batched_inputs(&context, &definition, vec![vector.clone(), vector.clone(), vector]).unwrap();
        assert_eq!(prepared.axis_sharding(), &ShardingDimension::sharded(["x"]));
    }

    #[test]
    fn test_prepared_kernel_batch_into_parts() {
        let definition = copy_definition();
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let vector = ArrayIrBatch::replicated(ArrayIrValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        let prepared =
            prepare_batched_inputs(&context, &definition, vec![vector.clone(), vector.clone(), vector]).unwrap();
        let expected_inputs = prepared.inputs().to_vec();
        assert_eq!(prepared.into_parts(), (expected_inputs, None, None, ShardingDimension::Replicated));
    }

    #[test]
    fn test_prepared_kernel_batch_finish_outputs() {
        let definition = copy_definition();
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let mesh = sharded_type(&[2], vec![ShardingDimension::Replicated]).sharding().unwrap().mesh().clone();
        let mapped_sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])])
                .unwrap()
                .with_varying_manual_axes(["m"])
                .unwrap();
        let shared_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["y"])])
            .unwrap()
            .with_varying_manual_axes(["m"])
            .unwrap();
        let mapped_type = ArrayType::new_static(DataType::F32, [2, 2]).with_sharding(mapped_sharding).unwrap();
        let shared_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(shared_sharding).unwrap();
        let mapped = ArrayIrBatch::new(
            ArrayIrValue::Array(Array::from_elements(mapped_type.clone(), &[1f32, 2.0, 3.0, 4.0]).unwrap()),
            Some(0),
        )
        .unwrap();
        let shared = ArrayIrBatch::replicated(ArrayIrValue::Array(
            Array::from_elements(shared_type.clone(), &[5f32, 6.0]).unwrap(),
        ));
        let accumulator =
            ArrayIrBatch::replicated(ArrayIrValue::Array(Array::from_elements(shared_type, &[0f32, 0.0]).unwrap()));
        let prepared = prepare_batched_inputs(&context, &definition, vec![mapped, shared, accumulator]).unwrap();
        let (batched, axes) =
            definition.batched_inputs_unverified(prepared.inputs(), prepared.explicit_batch_size()).unwrap();
        let values = parent
            .bind(
                batched.operation().clone(),
                vec![batched.body().clone()],
                &prepared.inputs().iter().map(|input| input.value().clone()).collect::<Vec<_>>(),
            )
            .unwrap();
        let expected_write_only = Array::from_elements(
            ArrayType::new_static(DataType::F32, [2, 2])
                .with_sharding(
                    Sharding::new(
                        mapped_type.sharding().unwrap().mesh().clone(),
                        vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated],
                    )
                    .unwrap()
                    .with_varying_manual_axes(["m"])
                    .unwrap(),
                )
                .unwrap(),
            &[1f32, 2.0, 3.0, 4.0],
        )
        .unwrap();
        let expected_read_write = Array::from_elements(mapped_type, &[5f32, 6.0, 5.0, 6.0]).unwrap();
        assert_eq!(
            prepared.clone().finish_outputs(&parent, &batched, &axes, values.clone()),
            Ok(vec![
                ArrayIrBatch::new(ArrayIrValue::Array(expected_write_only), Some(0)).unwrap(),
                ArrayIrBatch::new(ArrayIrValue::Array(expected_read_write), Some(0)).unwrap(),
            ]),
        );

        // Mismatched axis counts, value counts, and out-of-bounds output batch axes are rejected explicitly.
        assert!(matches!(
            prepared.clone().finish_outputs(&parent, &batched, &[Some(0)], values.clone()),
            Err(BatchingError::MisalignedBatchAxes { message })
                if message == "expected 2 output batch axes but got 1",
        ));
        assert!(matches!(
            prepared.clone().finish_outputs(&parent, &batched, &axes, vec![]),
            Err(BatchingError::Program(ProgramError::InvalidOutputCount { expected: 2, actual: 0 })),
        ));
        let ArrayIrType::Array(raw_output_type) = values[0].r#type().into_owned() else { unreachable!() };
        assert_eq!(
            prepared.finish_outputs(&parent, &batched, &[Some(2), Some(0)], values),
            Err(BatchingError::BatchAxisOutOfBounds { r#type: Box::new(raw_output_type), axis: Axis::from(2) }),
        );

        // Non-array write-only outputs are rejected even when no mesh placement is active.
        let unplaced = PreparedKernelBatch {
            inputs: vec![],
            explicit_batch_size: None,
            mesh: None,
            axis_sharding: ShardingDimension::Replicated,
        };
        assert_eq!(
            unplaced.finish_outputs(
                &parent,
                &batched,
                &axes,
                vec![
                    ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
                    ArrayIrValue::Array(
                        Array::from_elements(ArrayType::new_static(DataType::F32, [2, 2]), &[0f32; 4]).unwrap(),
                    ),
                ],
            ),
            Err(BatchingError::from(TypeError::invalid("kernel write-only output must be an array"))),
        );
    }

    #[test]
    fn test_prepare_batched_inputs() {
        let definition = copy_definition();
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let mapped_type =
            sharded_type(&[2, 2], vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])]);
        let shared_type = sharded_type(&[2], vec![ShardingDimension::sharded(["y"])]);
        let expected_mesh = mapped_type.sharding().unwrap().mesh().clone();
        let mapped = ArrayIrBatch::new(
            ArrayIrValue::Array(Array::from_elements(mapped_type, &[1f32, 2.0, 3.0, 4.0]).unwrap()),
            Some(0),
        )
        .unwrap();
        let shared = ArrayIrBatch::replicated(ArrayIrValue::Array(
            Array::from_elements(shared_type.clone(), &[5f32, 6.0]).unwrap(),
        ));
        let accumulator =
            ArrayIrBatch::replicated(ArrayIrValue::Array(Array::from_elements(shared_type, &[0f32, 0.0]).unwrap()));

        let prepared =
            prepare_batched_inputs(&context, &definition, vec![mapped.clone(), shared.clone(), accumulator.clone()])
                .unwrap();
        assert_eq!(prepared, prepared.clone());
        assert_eq!(format!("{prepared:?}"), format!("{:?}", prepared.clone()));
        assert_eq!(prepared.inputs().len(), 3);
        assert_eq!(prepared.inputs()[0], mapped);
        assert_eq!(prepared.inputs()[1], shared);
        assert_eq!(prepared.inputs()[2].batch_axis_position(), Some(0));
        assert_eq!(
            prepared.inputs()[2].value().r#type().as_ref(),
            &ArrayIrType::Array(sharded_type(
                &[2, 2],
                vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])],
            )),
        );
        assert_eq!(prepared.explicit_batch_size(), Some(2));
        assert_eq!(prepared.mesh(), Some(&expected_mesh));
        assert_eq!(prepared.axis_sharding(), &ShardingDimension::sharded(["x"]));
        let (parts_inputs, parts_size, parts_mesh, parts_sharding) = prepared.clone().into_parts();
        assert_eq!(parts_inputs, prepared.inputs());
        assert_eq!(parts_size, Some(2));
        assert_eq!(parts_mesh, Some(expected_mesh));
        assert_eq!(parts_sharding, ShardingDimension::sharded(["x"]));

        // Validating `output_types_for` up front rejects signature mismatches and distinct meshes before sharding
        // reconciliation or broadcasts.
        assert!(matches!(
            prepare_batched_inputs(&context, &definition, vec![mapped.clone()]),
            Err(BatchingError::Type(TypeError::Invalid { message }))
                if message == format!("`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature"),
        ));
        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let other_sharded = ArrayType::new_static(DataType::F32, [2, 2])
            .with_sharding(
                Sharding::new(other_mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated])
                    .unwrap(),
            )
            .unwrap();
        let other_batch =
            ArrayIrBatch::new(ArrayIrValue::Array(Array::from_elements(other_sharded, &[0f32; 4]).unwrap()), Some(0))
                .unwrap();
        assert!(matches!(
            prepare_batched_inputs(&context, &definition, vec![mapped.clone(), shared.clone(), other_batch]),
            Err(BatchingError::Type(TypeError::Invalid { message }))
                if message == format!("`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh"),
        ));

        // Conflicting batch axis shardings across mapped inputs or against the explicit context sharding format their
        // sharding fragments in backticks.
        let y_batched_type =
            sharded_type(&[2, 2], vec![ShardingDimension::sharded(["y"]), ShardingDimension::Replicated]);
        let y_batched =
            ArrayIrBatch::new(ArrayIrValue::Array(Array::from_elements(y_batched_type, &[0f32; 4]).unwrap()), Some(0))
                .unwrap();
        assert!(matches!(
            prepare_batched_inputs(&context, &definition, vec![mapped.clone(), shared.clone(), y_batched]),
            Err(BatchingError::MisalignedBatchAxes { message })
                if message == "mismatched batch axis sharding: `{'x'}` vs `{'y'}`",
        ));
        let conflicting_context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        )
        .with_axis_sharding(ShardingDimension::sharded(["y"]));
        assert!(matches!(
            prepare_batched_inputs(&conflicting_context, &definition, vec![mapped, shared, accumulator]),
            Err(BatchingError::MisalignedBatchAxes { message })
                if message
                    == "the explicit batch axis sharding `{'y'}` conflicts with the batch axis sharding `{'x'}` of \
                        the mapped inputs",
        ));
    }

    #[test]
    fn test_prepare_batched_inputs_axis_sharding() {
        // Joining `Replicated` and `Unconstrained` mapped batch axes does not depend on input order (i.e.,
        // `Unconstrained < Replicated < Sharded`), while an all-`Unconstrained` batch retains `Unconstrained`.
        let definition = copy_definition();
        let parent = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            parent,
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let replicated_batch = ArrayIrBatch::new(
            ArrayIrValue::Array(
                Array::from_elements(
                    sharded_type(&[2, 2], vec![ShardingDimension::Replicated, ShardingDimension::sharded(["y"])]),
                    &[0f32; 4],
                )
                .unwrap(),
            ),
            Some(0),
        )
        .unwrap();
        let unconstrained_batch = ArrayIrBatch::new(
            ArrayIrValue::Array(
                Array::from_elements(
                    sharded_type(&[2, 2], vec![ShardingDimension::Unconstrained, ShardingDimension::sharded(["y"])]),
                    &[0f32; 4],
                )
                .unwrap(),
            ),
            Some(0),
        )
        .unwrap();
        let shared = ArrayIrBatch::replicated(ArrayIrValue::Array(
            Array::from_elements(sharded_type(&[2], vec![ShardingDimension::sharded(["y"])]), &[0f32; 2]).unwrap(),
        ));

        let replicated_first = prepare_batched_inputs(
            &context,
            &definition,
            vec![replicated_batch.clone(), shared.clone(), unconstrained_batch.clone()],
        )
        .unwrap();
        let unconstrained_first = prepare_batched_inputs(
            &context,
            &definition,
            vec![unconstrained_batch.clone(), shared.clone(), replicated_batch],
        )
        .unwrap();
        let both_unconstrained = prepare_batched_inputs(
            &context,
            &definition,
            vec![unconstrained_batch.clone(), shared, unconstrained_batch],
        )
        .unwrap();
        assert_eq!(replicated_first.axis_sharding(), &ShardingDimension::Replicated);
        assert_eq!(unconstrained_first.axis_sharding(), &ShardingDimension::Replicated);
        assert_eq!(both_unconstrained.axis_sharding(), &ShardingDimension::Unconstrained);

        // Explicit `axis_sharding` is validated against the shared mesh up front, even when the kernel has no
        // write-only outputs and needs no input broadcasts.
        let item = ArrayType::new_static(DataType::F32, [2]);
        let read_write_only: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![whole_array_parameter(item, KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap(),
            |(references, _)| references[0].write(&references[0].read()?),
        )
        .unwrap();
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let placed_input_type = ArrayType::new_static(DataType::F32, [2, 2])
            .with_sharding(
                Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]).unwrap(),
            )
            .unwrap();
        let mapped_input = ArrayIrBatch::new(
            ArrayIrValue::Array(Array::from_elements(placed_input_type, &[0f32; 4]).unwrap()),
            Some(0),
        )
        .unwrap();
        let prepare_with = |axis_sharding: ShardingDimension| {
            let explicit_context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
                parent,
                ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            )
            .with_axis_sharding(axis_sharding);
            prepare_batched_inputs(&explicit_context, &read_write_only, vec![mapped_input.clone()])
        };

        assert!(matches!(
            prepare_with(ShardingDimension::Sharded(vec![])),
            Err(BatchingError::MisalignedBatchAxes { message })
                if message == "sharding dimension #0 has no axes",
        ));
        assert!(matches!(
            prepare_with(ShardingDimension::sharded(["z"])),
            Err(BatchingError::MisalignedBatchAxes { message })
                if message == "unknown mesh axis name: `z`",
        ));
        assert!(matches!(
            prepare_with(ShardingDimension::sharded(["a"])),
            Err(BatchingError::MisalignedBatchAxes { message })
                if message
                    == "array types cannot record placement over auto mesh axes, but got sharding \
                        `{mesh<['a'=2:auto, 'x'=2:explicit]>, [{'a'}]}`; constrain the placement with \
                        `constrain_sharding` or use explicit mesh axes instead",
        ));
    }
}
