//! Functional kernel calls whose block references are confined to an attached body region.
//!
//! A kernel is an ordinary Ryft program, its _body_, that runs once per point of a logical [`Grid`] and that accesses
//! arrays only through references to block windows of those arrays. The call that applies a kernel owns the full array
//! signature, and the body sees only the window of each array that belongs to the current grid point. Each
//! [`KernelParameter`] declares the full array type of one parameter, its [`KernelParameterAccess`], and the
//! [`BlockMapping`] that selects its window for every grid point, and it derives the logical block reference type
//! through which the body accesses that window. Compiler, launch, and schedule metadata are intentionally absent, so
//! one definition serves every compiler and the interpreter.
//!
//! # Call Boundary
//!
//! [`KernelCallOperation`] is the higher-order [`KERNEL_CALL_OPERATION_NAME`] operation, which has exactly one attached
//! body region. The body inputs are the block references in parameter order, then one dimension coordinate per grid
//! axis, and then the scalar prefetched rank-0 integer arrays, whose values the block mappings receive as dimensions
//! after the grid coordinates. The body returns no values. Its stores produce the call outputs. The call takes the
//! readable arrays in parameter order, followed by the prefetched scalars, and returns the writable arrays in parameter
//! order. A read-write parameter contributes one input and one output that may share storage (refer to
//! [`KernelCallOperation::aliases`]). No reference or input mutation is visible outside the call. A mapping or scalar
//! prefetch conversion that may fail is an observable assertion of the call itself. [`KernelDefinition::effects`]
//! summarizes it together with the effects of the body.
//!
//! # Definitions and Validation
//!
//! [`KernelDefinition`] pairs a call with an immutable body that it validated before retaining either.
//! [`KernelDefinition::new`] and the tracing constructors [`KernelDefinition::trace`] and
//! [`KernelDefinition::trace_with_prefetch`] reject a body whose interface does not match the call signature, a body
//! that contains a [`shard_map`](ryft_core::ShardMapOperation) or a composite whose rules can call kernels anywhere in
//! its attached region closure, and a body whose reference accesses violate the parameter declarations. Each nested
//! call must match its own body and pass [`RegionRefKernelValidationExtension::validate_kernel_body`] with its own
//! access declarations, even when several calls share the same body.
//!
//! [`KernelDefinition::verify`] additionally checks initialization, bounds, complete output coverage, and whether
//! concurrent grid points may access overlapping windows. This step rejects surviving nested kernel calls, which the
//! execution backends do not support. [Interpretation](crate::interpretation) performs the same checks before it
//! replays a body.
//!
//! Dynamic grid extents and scalar prefetched values are specialized after tracing.
//! [`KernelDefinition::specialize_grid`] and [`KernelDefinition::specialize_prefetch`] bind grid
//! extents and scalar prefetched values without retracing the body. Specializing a scalar also binds any
//! [grid extent](crate::GridAxis::with_prefetch) that uses it. Both functions validate the resulting definition,
//! so no validation remains attached to changed semantics. Construction and validation failures are reported as
//! [`KernelError`]s.
//!
//! A definition holds its body in simplified form. [`KernelDefinition::new`] removes dead work with
//! [`Program::into_simplified`](ryft_core::Program::into_simplified) before it validates the body, so an instruction
//! with unused outputs and no observable effects is never part of a kernel. Validation,
//! qualification, interpretation, scheduling, serialization, semantic keys, and every compiler therefore see the same
//! instructions, and none of them depends on whether a caller simplified the body first.
//!
//! # Semantic Keys
//!
//! [`KernelDefinition::semantic_key`] encodes the call and body in a canonical format versioned by
//! [`KERNEL_KEY_VERSION`](crate::KERNEL_KEY_VERSION). It reuses the wire records of the
//! [`serialization`](crate::serialization) module where possible and uses separate records for operations outside the
//! transport schema. The key numbers nominal dimension identities in occurrence order and retains exact constant bytes
//! and floating-point bits. It omits diagnostic provenance, nominal dimension names, and grid axis names. Operations
//! whose identity is local to the process cannot participate. Execution integrations combine this key with the complete
//! configuration key of the compiler before reusing compiled work.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Display;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, SerializedProgram, deserialize_bounded_records,
};
use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayReferenceTransform, ArraySliceAxis,
    ArrayType, Atom, Context, DataType, Dimension, DimensionBounds, DimensionError, DimensionFromScalar,
    DimensionFromScalarOperation, DimensionType, DimensionVariable, EagerContext, EffectClass, EffectClasses, Effects,
    EffectsSummary, FlatProgram, InputRegionProvenance, Instruction, InstructionId, LogicalMesh, MAX_DIMENSION_EXTENT,
    Operation, OperationFormatter, PadOperation, PartialEvaluationContext, PartialEvaluationDriver,
    PartialEvaluationValue, PartiallyEvaluatableOperation, Placeholder, ProgramBuilder, ProgramError, ProgramKey,
    ReferenceAccessDescriptor, ReferenceAccessMode, ReferenceAccessOperation, ReferencePlacement, ReferenceType,
    RegionDataFlow, RegionInterface, RegionRef, RegionSlot, SemanticKeyEncoder, SerializedArrayType,
    SerializedDimension, ShardableType, Sharding, Tracer, TracingContext, Type, TypeError, TypeIdentityRenaming, Typed,
    TypedProgram,
};

use crate::authoring::{MAXIMUM_UNROLLED_ITERATIONS, with_kernel_unroll_budget};
use crate::contracts::KernelEffects;
use crate::grids::{Grid, GridError, SerializedGridAxis};
use crate::initialization::DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
use crate::mappings::{BlockMapping, BlockMappingError, BoundaryPolicy};
use crate::operations::{KernelExtension, KernelOperation, NoKernelExtension};
use crate::serialization::KernelSerializationError;
use crate::validation::{
    KernelBoundaryContract, KernelParameterAccess, KernelReferenceSummary, KernelValidationError,
    RegionRefKernelValidationExtension,
};

/// Tracer of a kernel body, which [`KernelDefinition::trace`] and [`KernelDefinition::trace_with_prefetch`] pass to
/// their tracing closures.
pub type KernelTracer<Extension = NoKernelExtension> =
    Tracer<TracingContext<ArrayIrValue<Array>, KernelOperation<Extension>>>;

/// Invalid kernel signature or body boundary.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelError {
    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Type(#[from] TypeError),

    #[error(transparent)]
    Grid(#[from] GridError),

    #[error(transparent)]
    Mapping(#[from] BlockMappingError),

    #[error(transparent)]
    Validation(#[from] KernelValidationError),

    #[error("kernel body instruction {instruction} applies `{operation}`, which kernel bodies do not support")]
    UnsupportedOperation { operation: &'static str, instruction: InstructionId },

    #[error("kernel parameter {parameter} mapping takes {actual} inputs but the call requires {expected}")]
    MappingInputCount { parameter: usize, expected: usize, actual: usize },

    #[error(
        "kernel parameter {parameter} mapping inputs {first_input} and {second_input} share a dimension identity but \
         may differ"
    )]
    MappingInputIdentity { parameter: usize, first_input: usize, second_input: usize },

    #[error("kernel parameter {parameter} mapping input {input} admits {actual}, but the grid requires {expected}")]
    MappingInputBounds { parameter: usize, input: usize, expected: DimensionBounds, actual: DimensionBounds },
}

/// An array parameter of a [`KernelCallOperation`]. Its [`Typed`] implementation returns the full array type at the
/// call boundary. At each grid point, the [`BlockMapping`] selects a window of that array. The body receives a
/// reference to the window with the access declared by [`Self::access`]. For example, if the full array has type
/// `f32[1024]` and the mapping selects blocks of 128 elements, [`Self::body_type`] returns `ref<f32[128]>` and
/// [`Self::referent_type`] returns `f32[128]`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelParameter {
    /// Full array type at the functional outer boundary.
    r#type: ArrayType,

    /// Access permitted on this parameter's body reference.
    access: KernelParameterAccess,

    /// Pure mapping from grid points to windows, with an explicit boundary policy.
    mapping: BlockMapping,

    /// Reference type derived from the full array type, block shape, and boundary policy during construction.
    body_type: ReferenceType<ArrayType>,
}

impl KernelParameter {
    /// Creates a parameter whose block rank agrees with its full array rank. The reference type is derived by the
    /// canonical [`ArrayReferenceTransform::Slice`] type rules, which preserve the layout and memory of a whole window
    /// and derive the layout and memory of a partial window. Masked windows have a fixed logical block type derived by
    /// slicing the valid origin window and applying the canonical padding type rules of [`PadOperation`]. Their private
    /// tile storage has no required physical layout. Invalid elements are accessible only through masked memory
    /// operations with an explicit fallback, and padding does not initialize them.
    ///
    /// The full array type is physical. It has a physical element data type (i.e., neither `token` nor `zero`), a
    /// static addressable shape within [`MAX_DIMENSION_EXTENT`], and no sharding, because a kernel runs on one device
    /// and every type in its body follows from its parameters. Input placement is a property of the call.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Mapping`] with [`BlockMappingError::RankMismatch`] when the block rank of `mapping`
    /// differs from the rank of `type`. Returns [`KernelError::Type`] or [`KernelError::Program`] when `type` has a
    /// non-physical element data type, a dynamic shape, an extent exceeding [`MAX_DIMENSION_EXTENT`], a sharding, or an
    /// invalid layout or unrepresentable storage size, or when the slice, padding, or addressing rules reject the
    /// derived block.
    pub fn new(r#type: ArrayType, access: KernelParameterAccess, mapping: BlockMapping) -> Result<Self, KernelError> {
        let block_rank = mapping.rank();
        let array_rank = r#type.rank();
        if block_rank != array_rank {
            return Err(BlockMappingError::RankMismatch { block_rank, array_rank }.into());
        }

        if matches!(r#type.data_type(), DataType::Token | DataType::Zero) {
            return Err(TypeError::invalid(format!(
                "kernel parameter type `{type}` must have a physical element data type",
            ))
            .into());
        }

        if r#type.sharding().is_some() {
            return Err(TypeError::invalid(format!(
                "kernel parameter type `{type}` has a sharding, but a kernel runs on one device and its call accepts \
                 placed inputs",
            ))
            .into());
        }

        let shape = r#type
            .static_shape()
            .ok_or_else(|| TypeError::invalid("kernel windows require a static full array shape"))?;

        for &extent in shape.dimensions() {
            if extent > MAX_DIMENSION_EXTENT {
                return Err(TypeError::from(DimensionError::ExtentExceedsBackendWidth {
                    value: extent,
                    maximum: MAX_DIMENSION_EXTENT,
                })
                .into());
            }
        }

        ArrayAddressing::new(r#type.clone())?;

        let referent = if mapping.boundary_policy() == BoundaryPolicy::Masked {
            let valid_shape = mapping
                .block_shape()
                .iter()
                .zip(shape.dimensions())
                .map(|(&block, &extent)| block.min(extent))
                .collect::<Vec<_>>();
            let transform = ArrayReferenceTransform::Slice {
                axes: valid_shape.iter().map(|&extent| ArraySliceAxis::new(0, extent, 1)).collect(),
            };
            let valid_type = transform.output_type(&r#type)?;

            let padding = PadOperation::<ArrayType>::new(
                vec![0; r#type.rank()],
                mapping
                    .block_shape()
                    .iter()
                    .zip(&valid_shape)
                    .map(|(&block, &valid)| i64::try_from(block - valid).unwrap())
                    .collect(),
                vec![0; r#type.rank()],
            )?;

            padding
                .infer_output_types(
                    &[valid_type, ArrayType::scalar(r#type.data_type()).with_memory(r#type.memory())],
                    &[],
                )?
                .remove(0)
                .with_layout(None)
        } else if shape.dimensions().contains(&0) && shape.dimensions() != mapping.block_shape() {
            // An empty launch can use a non-empty block on an empty axis because it selects no windows. Validate all
            // other axes with the slice rules, then give the body its declared block shape and memory.
            let axes = mapping
                .block_shape()
                .iter()
                .zip(shape.dimensions())
                .map(|(&block, &extent)| ArraySliceAxis::new(0, if extent == 0 { 0 } else { block }, 1))
                .collect();
            ArrayReferenceTransform::Slice { axes }.output_type(&r#type)?;
            ArrayType::new_static(r#type.data_type(), mapping.block_shape().to_vec()).with_memory(r#type.memory())
        } else {
            let transform = ArrayReferenceTransform::Slice {
                axes: mapping.block_shape().iter().map(|&extent| ArraySliceAxis::new(0, extent, 1)).collect(),
            };
            transform.output_type(&r#type)?
        };

        // Check the block's layout and storage size separately. A masked block can be larger than the full array, and
        // even an empty array can have a non-empty block.
        ArrayAddressing::new(referent.clone())?;

        Ok(Self { r#type, access, mapping, body_type: ReferenceType::new(referent) })
    }

    /// Creates a parameter whose window covers the entire array. Its [`BlockMapping`] starts at zero along every axis
    /// and uses [`BoundaryPolicy::InBounds`]. The mapping takes no inputs, so the call must have no grid axes or scalar
    /// prefetch values. For calls with either, use [`KernelCallOperation::from_windows`] with
    /// [`ParameterWindow::WholeArray`](crate::ParameterWindow::WholeArray).
    ///
    /// # Parameters
    ///
    ///   - `r#type`: Full [`ArrayType`] of the parameter, which must have a static shape.
    ///   - `access`: Declared [`KernelParameterAccess`] mode of the parameter.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] when `r#type` has a dynamic shape and [`KernelError::Mapping`] if building the
    /// whole array mapping fails. Propagates the errors of [`Self::new`].
    pub fn whole_array(r#type: ArrayType, access: KernelParameterAccess) -> Result<Self, KernelError> {
        let dimensions = r#type
            .static_dimensions()
            .ok_or_else(|| TypeError::invalid("whole array kernel parameters require a static shape"))?;
        Self::new(r#type, access, BlockMapping::whole_array(&[], dimensions)?)
    }

    /// Returns a parameter with `type` as its full array type and the same access and window mapping, recomputing its
    /// canonical body reference type.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::new`] for `type` and the retained mapping.
    #[inline]
    pub fn with_type(self, r#type: ArrayType) -> Result<Self, KernelError> {
        Self::new(r#type, self.access, self.mapping)
    }

    /// Returns this parameter with `access` as its declared body window access.
    #[inline]
    pub fn with_access(mut self, access: KernelParameterAccess) -> Self {
        self.access = access;
        self
    }

    /// Returns a parameter with `mapping` as its window mapping and the same full array type and access, recomputing
    /// its canonical body reference type.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::new`] for the retained full array type and `mapping`.
    #[inline]
    pub fn with_mapping(self, mapping: BlockMapping) -> Result<Self, KernelError> {
        Self::new(self.r#type, self.access, mapping)
    }

    /// Returns the declared access for the body window.
    #[inline]
    pub fn access(&self) -> KernelParameterAccess {
        self.access
    }

    /// Returns the mapping that selects a window for each grid point.
    #[inline]
    pub fn mapping(&self) -> &BlockMapping {
        &self.mapping
    }

    /// Returns the [`ArrayIrType::Reference`] input that the kernel body receives for this parameter. Its referent is
    /// the logical window described by [`Self::referent_type`].
    #[inline]
    pub fn body_type(&self) -> ArrayIrType {
        ArrayIrType::Reference(self.body_type.clone())
    }

    /// Returns the [`ArrayType`] of the window accessed through [`Self::body_type`]. An in-bounds window covering the
    /// whole array retains the full type returned by the [`Typed`] implementation. Partial windows derive their layout
    /// and memory from the slice rules. Masked windows use a private padded tile with no required layout.
    #[inline]
    pub fn referent_type(&self) -> &ArrayType {
        self.body_type.referent()
    }

    /// Encodes this [`KernelParameter`] into its [`KernelParameterKey`] semantic key record using `encoder`.
    fn encode_key(&self, encoder: &mut SemanticKeyEncoder) -> Result<KernelParameterKey, SerializationError> {
        let r#type = self.r#type.encode(encoder.encoder())?;
        let (mapping, block_shape, boundary_policy) = self.mapping.encode_key(encoder)?;
        Ok(KernelParameterKey { r#type, access: self.access, mapping, block_shape, boundary_policy })
    }

    /// Encodes this [`KernelParameter`] into its [`SerializedKernelParameter`] wire representation using `encoder`.
    fn encode(&self, encoder: &mut SerializationEncoder) -> Result<SerializedKernelParameter, SerializationError> {
        let r#type = self.r#type.encode(encoder)?;
        let (mapping, block_shape, boundary_policy) = self.mapping.encode(encoder)?;
        Ok(SerializedKernelParameter { r#type, access: self.access, mapping, block_shape, boundary_policy })
    }

    /// Reconstructs and validates a [`KernelParameter`] from its [`SerializedKernelParameter`] wire representation
    /// using `decoder`.
    fn decode(
        wire: SerializedKernelParameter,
        decoder: &SerializationDecoder,
    ) -> Result<Self, KernelSerializationError> {
        let r#type = ArrayType::decode(wire.r#type, decoder)?;
        let mapping = BlockMapping::decode(wire.mapping, wire.block_shape, wire.boundary_policy, decoder)?;
        Ok(Self::new(r#type, wire.access, mapping)?)
    }
}

impl Typed for KernelParameter {
    type Type = ArrayType;

    #[inline]
    fn r#type(&self) -> Cow<'_, ArrayType> {
        Cow::Borrowed(&self.r#type)
    }
}

/// Canonical name for the higher-order [`KernelCallOperation`].
pub const KERNEL_CALL_OPERATION_NAME: &str = "kernel_call";

/// Higher-order operation with one attached kernel body that preserves its block references.
///
/// Body reference inputs follow the order of [`Self::parameters`]. Outer inputs omit write-only parameters, and outer
/// outputs omit read-only parameters. A read-write parameter therefore contributes one ordinary input and one ordinary
/// output. This functional alias relationship does not expose a reference state slot or permit an input mutation
/// visible outside the call. The body returns no values, because its stores produce the declared array outputs.
///
/// The parameter and scalar prefetch types are physical and have no sharding, because a kernel runs on one device.
/// Placement belongs to the call. An input may have a sharding that places it over a mesh and that records manual
/// variation, as long as it carries no pending reduction and every such input uses the same mesh. A kernel may produce
/// different values on different devices, so every output varies along each manual axis along which any input varies.
/// A varying write-only output has its declared type replicated on the input mesh, as for a custom call output without
/// a declared sharding. A read-write output aliases its input and must have exactly the same type. Its input must
/// therefore vary along every manual axis along which another input varies. The backend checks at compilation whether
/// each placed input is a local shard on which one device can run the kernel.
///
/// The effects of a call describe a qualified definition. Both
/// [`KernelCallContext::call_kernel`](crate::KernelCallContext::call_kernel) and
/// [`KernelCallContext::call_projected_kernel`](crate::KernelCallContext::call_projected_kernel) stage calls through
/// [`KernelCallOperationFamily::stage_kernel_call`](crate::KernelCallOperationFamily::stage_kernel_call), which first
/// calls [`KernelDefinition::validate_for_staging`] to reject static qualification failures (e.g., a write-only output
/// that the body never writes). A builder that inserts a [`KernelCallOperation`] or [`KernelDefinition`] directly into
/// a program must perform the same validation because the call declares no effect for such a failure. On a verified
/// definition, the call declares an [`EffectClass::OrderedAssertion`] of its own whenever any of the following
/// conditions may cause specialization, launch qualification, or window evaluation to fail:
///
///   - A mapping program has an assertion effect (e.g., a division by a prefetched dimension that may be zero).
///   - A scalar prefetched value is converted to a dimension, which fails for a negative or out-of-bounds value even
///     when the call has no parameters.
///   - The grid retains an unspecialized dynamic extent, or an empty grid accompanies a non-empty write-only output.
///   - A parameter's [`BlockMapping`] cannot prove from the grid extents, the mapping output bounds, and the full array
///     shape that [`BlockMapping::evaluate`] succeeds for every grid point.
///   - Static qualification may run out of [`DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS`], the budget that staging
///     verifies with, because the grid has more points than that and qualifying a parameter enumerates them, or because
///     the launch has more carry cases than that. The call alone decides this, so every read-write parameter counts as
///     one that the body writes non-atomically, and a call may declare the assertion although the qualification of its
///     definition finishes. Staging cannot decide such a call, and a consumer with a larger budget may still find that
///     it fails. A consumer that verifies the definition discharges this assertion, so the effects of a
///     [`VerifiedKernel`](crate::VerifiedKernel) exclude it.
///
/// Such a failure is observable even when the outputs of the call are unused, so simplification retains the call and
/// preserves its order relative to other ordered effects. A call whose mapping programs are total, that converts no
/// scalar prefetched value, whose windows are proven (e.g., whole array windows, or tiles whose grid fits the array),
/// and whose qualification cannot run out of the staging budget by the last condition declares no effect, so it is
/// eliminated like pure work when its body is pure as well. [`KernelDefinition::effects`] combines these effects with
/// those of the body.
///
/// Residual policies classify the entire launch as one producer. A known call can be recomputed when all reference
/// state belongs to that invocation and the body has no atomic accumulations, runtime checks, separate derivative rules
/// or other effects. Each replay creates fresh block references from the call inputs.
///
/// Partial evaluation keeps the call residual even when all inputs are known, so the kernel body runs only when the
/// residual program executes. It can [specialize](KernelDefinition::specialize_prefetch) concrete scalar prefetch
/// inputs that do not vary across manual mesh axes when effect ordering permits and the specialized call passes the
/// same staging checks with unchanged output types.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelCallOperation {
    /// Logical execution grid, independent of native launch dimensions.
    grid: Grid,

    /// Logical kernel parameters in body input order.
    parameters: Vec<KernelParameter>,

    /// Canonical logical coordinate types, in grid axis order after the reference inputs.
    coordinate_types: Vec<DimensionType>,

    /// Rank-0 integer arrays read before mapping evaluation and supplied as private body values.
    prefetch_types: Vec<ArrayType>,
}

impl KernelCallOperation {
    /// Creates a call with one mapping coordinate per logical grid axis. Full body validation belongs to
    /// [`KernelDefinition::new`], and constructing metadata alone does not make an executable kernel.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::new_with_prefetch`].
    #[inline]
    pub fn new(grid: Grid, parameters: Vec<KernelParameter>) -> Result<Self, KernelError> {
        Self::new_with_prefetch(grid, parameters, vec![])
    }

    /// Creates a call with scalar prefetched arrays after its ordinary array inputs. Each mapping takes grid
    /// coordinates followed by checked dimensions converted from these rank-0 integer arrays. Body inputs append the
    /// original scalar arrays after references and coordinates. Values must be explicitly specialized before executable
    /// qualification, which preserves the ordinary array ABI at native call boundaries. A prefetched dimension cannot
    /// share its identity with a grid coordinate, because specialization binds it to a constant. Prefetched dimensions
    /// may share an identity with one another if their values agree at specialization.
    /// A [prefetched grid extent](crate::GridAxis::with_prefetch) uses the same scalar
    /// in the grid and mappings.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] when a prefetched type is not a rank-0 integer array type,
    /// has an invalid layout, or has a sharding, or when a grid axis selects a missing prefetch input.
    /// Returns [`KernelError::MappingInputCount`] when a mapping does not take one input per grid axis and
    /// prefetched array, [`KernelError::MappingInputIdentity`] when a coordinate shares an identity with a prefetched
    /// dimension or another coordinate that may differ, and [`KernelError::MappingInputBounds`] when a mapping input
    /// excludes a grid coordinate.
    pub fn new_with_prefetch(
        grid: Grid,
        parameters: Vec<KernelParameter>,
        prefetch_types: Vec<ArrayType>,
    ) -> Result<Self, KernelError> {
        for r#type in &prefetch_types {
            DimensionFromScalarOperation::new(DimensionVariable::new("prefetch", DimensionBounds::unbounded()).into())
                .infer_output_types(&[ArrayIrType::Array(r#type.clone())], &[])?;
            if r#type.sharding().is_some() {
                return Err(TypeError::invalid(format!(
                    "scalar prefetch type `{type}` has a sharding, but a kernel runs on one device and its call \
                     accepts placed inputs",
                ))
                .into());
            }
            r#type.validate_layout()?;
        }

        for (axis, declaration) in grid.axes().iter().enumerate() {
            if let Some(index) = declaration.prefetch()
                && index >= prefetch_types.len()
            {
                return Err(TypeError::invalid(format!(
                    "kernel grid axis {} selects scalar prefetch input {} but the call has {}",
                    axis,
                    index,
                    prefetch_types.len(),
                ))
                .into());
            }
        }

        let maximum_extents = grid
            .axes()
            .iter()
            .map(|axis| match axis.extent() {
                Dimension::Static(extent) => *extent,
                Dimension::Dynamic(variable) => variable.bounds().upper().unwrap() - 1,
            })
            .collect::<Vec<_>>();

        let empty_grid = maximum_extents.contains(&0);
        let expected = grid.rank() + prefetch_types.len();

        for (parameter, metadata) in parameters.iter().enumerate() {
            let input_types = metadata.mapping.program().input_types();
            let actual = input_types.len();
            if actual != expected {
                return Err(KernelError::MappingInputCount { parameter, expected, actual });
            }

            let (coordinates, prefetch) = input_types.split_at(grid.rank());
            let mut first_coordinates = HashMap::new();
            for (input, (r#type, &maximum)) in coordinates.iter().zip(&maximum_extents).enumerate() {
                let ArrayIrType::Dimension(r#type) = r#type else { unreachable!() };
                if let Some(variable) = r#type.variable() {
                    // Coordinates can share an identity only if both are always zero or the grid is empty.
                    let first_input = *first_coordinates.entry(variable).or_insert(input);
                    if !empty_grid && first_input != input && (maximum > 1 || maximum_extents[first_input] > 1) {
                        return Err(KernelError::MappingInputIdentity { parameter, first_input, second_input: input });
                    }
                }

                if !empty_grid {
                    let expected = DimensionBounds::non_negative(Some(maximum)).unwrap();
                    let actual = r#type.bounds();
                    if !actual.contains_bounds(expected) {
                        return Err(KernelError::MappingInputBounds { parameter, input, expected, actual });
                    }
                }
            }

            // Specialization binds each prefetched dimension to a constant. Even on an empty grid, it cannot preserve
            // an equality with an unbound coordinate. Equalities among prefetched values are checked by
            // `BlockMapping::specialize` when their values are known.
            for (offset, r#type) in prefetch.iter().enumerate() {
                let ArrayIrType::Dimension(r#type) = r#type else { unreachable!() };
                if let Some(&first_input) = r#type.variable().and_then(|variable| first_coordinates.get(variable)) {
                    return Err(KernelError::MappingInputIdentity {
                        parameter,
                        first_input,
                        second_input: grid.rank() + offset,
                    });
                }
            }
        }

        let coordinate_types = maximum_extents
            .iter()
            .enumerate()
            .map(|(axis, &extent)| {
                DimensionType::new(
                    format!("program_{axis}"),
                    DimensionBounds::non_negative(Some(extent.max(1))).unwrap(),
                )
            })
            .collect();

        Ok(Self { grid, parameters, coordinate_types, prefetch_types })
    }

    /// Reconstructs checked source metadata while retaining coordinate identities and bounds from specialization.
    pub(crate) fn from_parts(
        grid: Grid,
        parameters: Vec<KernelParameter>,
        coordinate_types: Vec<DimensionType>,
        prefetch_types: Vec<ArrayType>,
    ) -> Result<Self, KernelError> {
        let mut operation = Self::new_with_prefetch(grid, parameters, prefetch_types)?;
        if coordinate_types.len() != operation.coordinate_types.len() {
            return Err(TypeError::invalid("kernel coordinate type count differs from the grid rank").into());
        }

        let extents = operation.grid.axes().iter().filter_map(|axis| axis.extent().variable()).collect::<HashSet<_>>();
        let mut prefetch = HashSet::new();

        for parameter in &operation.parameters {
            for input in &parameter.mapping.program().input_types()[operation.grid.rank()..] {
                let ArrayIrType::Dimension(r#type) = input else { unreachable!() };
                if let Some(variable) = r#type.variable() {
                    prefetch.insert(variable.clone());
                }
            }
        }

        let mut coordinates = HashSet::new();
        for (axis, (actual, required)) in coordinate_types.iter().zip(&operation.coordinate_types).enumerate() {
            let Some(variable) = actual.variable() else {
                return Err(TypeError::invalid(format!(
                    "kernel coordinate {axis} type `{actual}` must carry a nominal dimension identity",
                ))
                .into());
            };

            if !actual.bounds().contains_bounds(required.bounds())
                || !actual.bounds().upper().is_some_and(|upper| upper - 1 <= MAX_DIMENSION_EXTENT)
            {
                return Err(TypeError::invalid(format!("kernel coordinate {axis} bounds do not admit the grid")).into());
            }

            if !coordinates.insert(variable) {
                return Err(TypeError::invalid(format!(
                    "kernel coordinate {axis} repeats an earlier coordinate identity",
                ))
                .into());
            }

            if extents.contains(variable) {
                return Err(TypeError::invalid(format!(
                    "kernel coordinate {axis} repeats a dynamic grid extent identity",
                ))
                .into());
            }

            if prefetch.contains(variable) {
                return Err(TypeError::invalid(format!(
                    "kernel coordinate {axis} repeats a scalar prefetch mapping input identity",
                ))
                .into());
            }
        }

        operation.coordinate_types = coordinate_types;
        Ok(operation)
    }

    /// Returns the logical grid.
    #[inline]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Returns parameter metadata in body input order.
    #[inline]
    pub fn parameters(&self) -> &[KernelParameter] {
        &self.parameters
    }

    /// Returns the declared array types of read-only and read-write parameters in declaration order. Use
    /// [`Self::input_types`] to include the prefetched scalars that follow these inputs.
    #[inline]
    pub fn parameter_input_types(&self) -> impl Iterator<Item = &ArrayType> {
        self.parameters
            .iter()
            .filter(|parameter| parameter.access != KernelParameterAccess::WriteOnly)
            .map(|parameter| &parameter.r#type)
    }

    /// Returns the declared array types of write-only and read-write parameters in declaration order. Use
    /// [`Self::output_types_for`] for the output types of a call with placed inputs.
    #[inline]
    pub fn parameter_output_types(&self) -> impl Iterator<Item = &ArrayType> {
        self.parameters
            .iter()
            .filter(|parameter| parameter.access != KernelParameterAccess::ReadOnly)
            .map(|parameter| &parameter.r#type)
    }

    /// Returns each parameter's outer array input and output positions, in declaration order. Read-write parameters
    /// occupy both slots. Scalar prefetch inputs follow the parameter inputs.
    pub fn parameter_slots(&self) -> impl ExactSizeIterator<Item = (Option<usize>, Option<usize>)> {
        let mut inputs = 0;
        let mut outputs = 0;
        self.parameters.iter().map(move |parameter| {
            let input = (parameter.access != KernelParameterAccess::WriteOnly).then_some(inputs);
            let output = (parameter.access != KernelParameterAccess::ReadOnly).then_some(outputs);
            inputs += usize::from(input.is_some());
            outputs += usize::from(output.is_some());
            (input, output)
        })
    }

    /// Returns `(output, input)` alias candidates for read-write parameters, which are local to this operation. The
    /// execution backend must honor its ordinary donation and liveness rules before reusing storage, because these are
    /// not external state slots.
    #[inline]
    pub fn aliases(&self) -> Vec<(usize, usize)> {
        self.parameter_slots().filter_map(|(input, output)| Some((output?, input?))).collect()
    }

    /// Returns coordinate types in logical grid axis order. Each identity belongs to this call definition and admits
    /// every possible coordinate. Construction uses `[0, 1)` for an empty axis. [`Self::specialize_grid`] retains the
    /// original bounds even when the specialized grid is smaller.
    #[inline]
    pub fn coordinate_types(&self) -> &[DimensionType] {
        &self.coordinate_types
    }

    /// Returns the types of the prefetched scalars in the order they appear in the call's inputs. Each scalar is a
    /// rank-0 integer array. The block mappings receive its value as a dimension, and the kernel body receives the
    /// original array.
    #[inline]
    pub fn prefetch_types(&self) -> &[ArrayType] {
        &self.prefetch_types
    }

    /// Returns the body signature, which consists of the block references, then the dimension coordinates, and then the
    /// scalar prefetched arrays.
    #[inline]
    pub fn body_input_types(&self) -> Vec<ArrayIrType> {
        self.parameters
            .iter()
            .map(KernelParameter::body_type)
            .chain(self.coordinate_types.iter().cloned().map(ArrayIrType::Dimension))
            .chain(self.prefetch_types.iter().cloned().map(ArrayIrType::Array))
            .collect()
    }

    /// Returns the declared outer array input types, excluding write-only outputs and appending scalar prefetch. An
    /// actual input may additionally be placed (refer to the type documentation).
    #[inline]
    pub fn input_types(&self) -> Vec<ArrayIrType> {
        self.parameter_input_types().chain(&self.prefetch_types).cloned().map(ArrayIrType::Array).collect()
    }

    /// Returns the declared output types in parameter order for inputs without a sharding. For placed inputs, use
    /// [`Self::output_types_for`].
    #[inline]
    pub fn output_types(&self) -> Vec<ArrayIrType> {
        self.parameter_output_types().cloned().map(ArrayIrType::Array).collect()
    }

    /// Returns the output types of this call for the provided `input_types`, which may be _placed_. A read-write
    /// parameter's output has the type of its input. A write-only output has its declared type, replicated on the mesh
    /// of the inputs and varying along each manual axis along which an input varies.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] when an input is not its declared array type up to its sharding, when an input's
    /// sharding is invalid for its declared array type (e.g., when its sharding rank differs from the array rank, or it
    /// references an auto mesh axis), when a placed input's layout is invalid for its shards, when an input carries a
    /// pending reduction, when placed inputs use different meshes, or when the input of a read-write parameter does not
    /// vary along a manual axis along which another input varies.
    pub fn output_types_for(&self, input_types: &[ArrayIrType]) -> Result<Vec<ArrayIrType>, TypeError> {
        let mismatch = || {
            TypeError::invalid(format!("`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature"))
        };

        if input_types.len() != self.base_input_count() {
            return Err(mismatch());
        }

        let mut mesh = None::<&LogicalMesh>;
        let mut varying_axes = BTreeSet::new();
        let declared = self.parameter_input_types().chain(&self.prefetch_types);

        for (actual, declared) in input_types.iter().zip(declared) {
            let ArrayIrType::Array(actual) = actual else { return Err(mismatch()) };
            if actual.data_type() != declared.data_type()
                || actual.shape() != declared.shape()
                || actual.memory() != declared.memory()
                || actual.layout() != declared.layout()
            {
                return Err(mismatch());
            }

            let Some(sharding) = actual.sharding() else { continue };
            declared.clone().with_sharding(sharding.clone())?;

            if let Some(layout) = actual.layout() {
                actual.validate_shard_layout(layout, Some(sharding), false)?;
            }

            if !sharding.unreduced_axes().is_empty() || !sharding.reduced_axes().is_empty() {
                return Err(TypeError::invalid(format!(
                    "`{KERNEL_CALL_OPERATION_NAME}` input type `{actual}` carries a pending reduction",
                )));
            }

            if mesh.is_some_and(|mesh| mesh != sharding.mesh()) {
                return Err(TypeError::invalid(format!(
                    "`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh",
                )));
            }

            mesh = Some(sharding.mesh());
            varying_axes.extend(sharding.varying_manual_axes().iter().cloned());
        }

        let mut inputs = input_types.iter();
        let mut outputs = Vec::new();

        for (index, parameter) in self.parameters.iter().enumerate() {
            match parameter.access {
                KernelParameterAccess::ReadOnly => {
                    inputs.next();
                }
                KernelParameterAccess::WriteOnly => {
                    let sharding = mesh
                        .filter(|_| !varying_axes.is_empty())
                        .map(|mesh| {
                            Sharding::replicated(mesh.clone(), parameter.r#type.rank())
                                .with_varying_manual_axes(varying_axes.clone())
                        })
                        .transpose()?;
                    outputs.push(ArrayIrType::Array(parameter.r#type.clone().with_sharding(sharding)?));
                }
                KernelParameterAccess::ReadWrite => {
                    // The output shares its input's storage and type. The input must allow the body to store
                    // a different value on each device.
                    let Some(ArrayIrType::Array(input)) = inputs.next() else { return Err(mismatch()) };
                    let varies = |axis: &String| {
                        input.sharding().is_some_and(|sharding| sharding.varying_manual_axes().contains(axis))
                    };
                    if let Some(axis) = varying_axes.iter().find(|axis| !varies(axis)) {
                        return Err(TypeError::invalid(format!(
                            "`{KERNEL_CALL_OPERATION_NAME}` read-write parameter {index} receives `{input}`, which \
                             does not vary along manual axis `{axis}` like another input, so its output could not \
                             hold a value that differs on each device",
                        )));
                    }

                    outputs.push(ArrayIrType::Array(input.clone()));
                }
            }
        }

        Ok(outputs)
    }

    /// Derives the body access declaration (i.e., the [`KernelBoundaryContract`]) from the parameter metadata without
    /// storing a second access table.
    #[inline]
    pub fn boundary_contract(&self) -> KernelBoundaryContract {
        KernelBoundaryContract::new(
            self.parameters
                .iter()
                .map(|parameter| Some(parameter.access))
                .chain(self.coordinate_types.iter().map(|_| None))
                .chain(self.prefetch_types.iter().map(|_| None))
                .collect(),
        )
    }

    /// Specializes bounded grid extents while retaining the original coordinate identities and body signature.
    /// Mapping programs and their bounds remain unchanged, and the concrete grid becomes part of semantic identity.
    /// [Prefetched extents](crate::GridAxis::with_prefetch) retain their input positions so that
    /// [`Self::specialize_prefetch`] can check the scalar values against these concrete extents.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Grid`] when [`Grid::specialize`] rejects `extents`.
    #[inline]
    pub fn specialize_grid(&self, extents: &[usize]) -> Result<Self, KernelError> {
        Ok(Self { grid: self.grid.specialize(extents)?, ..self.clone() })
    }

    /// Specializes prefetched values into the grid and every mapping. Each
    /// [prefetched extent](crate::GridAxis::with_prefetch) binds all axes with the same variable. Other variables
    /// stay symbolic. Use [`KernelDefinition::specialize_prefetch`] to bind the constants in an attached body as well.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] when the number or types of `values` differ from [`Self::prefetch_types`],
    /// [`KernelError::Program`] when a value does not convert to a dimension within the bounds of its mapping input,
    /// [`KernelError::Grid`] when an extent violates its bounds, disagrees with another binding, or makes the
    /// program count overflow, and [`KernelError::Mapping`] when [`BlockMapping::specialize`] rejects the dimensions.
    pub fn specialize_prefetch(&self, values: &[Array]) -> Result<Self, KernelError> {
        if values.len() != self.prefetch_types.len() {
            return Err(TypeError::invalid(format!(
                "kernel scalar prefetch value count must be {} but is {}",
                self.prefetch_types.len(),
                values.len(),
            ))
            .into());
        }

        for (position, (value, expected)) in values.iter().zip(&self.prefetch_types).enumerate() {
            if value.r#type().as_ref() != expected {
                return Err(TypeError::invalid(format!(
                    "kernel scalar prefetch {} expected type `{}` but received `{}`",
                    position,
                    expected,
                    value.r#type(),
                ))
                .into());
            }
        }

        // A call without parameters still checks every conversion, even when no mapping consumes the value.
        let grid = if self.parameters.is_empty() || self.grid.axes().iter().any(|axis| axis.prefetch().is_some()) {
            let mut extents = Vec::with_capacity(values.len());
            for (position, value) in values.iter().enumerate() {
                let variable = DimensionVariable::new(format!("prefetch_{position}"), DimensionBounds::unbounded());
                extents.push(value.to_dimension(variable)?.extent());
            }
            self.grid.specialize_prefetch(&extents)?
        } else {
            self.grid.clone()
        };

        let parameters = self
            .parameters
            .iter()
            .map(|parameter| {
                let dimensions = parameter
                    .mapping
                    .program()
                    .input_types()
                    .iter()
                    .skip(self.grid.rank())
                    .zip(values)
                    .map(|(r#type, value)| {
                        let ArrayIrType::Dimension(r#type) = r#type else { unreachable!() };
                        value.to_dimension(r#type.to_variable())
                    })
                    .collect::<Result<Vec<_>, ProgramError>>()?;
                Ok(KernelParameter { mapping: parameter.mapping.specialize(&dimensions)?, ..parameter.clone() })
            })
            .collect::<Result<Vec<_>, KernelError>>()?;

        Ok(Self { grid, parameters, coordinate_types: self.coordinate_types.clone(), prefetch_types: vec![] })
    }

    /// Partially evaluates a call to this kernel that belongs to a program of another operation family, after that
    /// family validated the call and specialized its scalar prefetch inputs. An operation family that can hold kernel
    /// calls uses this function in its [`PartiallyEvaluatableOperation`] implementation.
    ///
    /// A call whose inputs are all known runs on the known side. A staging known side records the call in its outer
    /// program, and an eager one executes it. Linearization relies on this, because the primal outputs of a kernel, and
    /// those of a composite whose forward rule calls a kernel, must be known. All other calls are residualized, and so
    /// are all calls while an eager context specializes a program with [`ReferencePlacement::Stage`].
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation of the enclosing family that holds this call.
    ///   - `regions`: Regions of the call, i.e., the body of this kernel.
    ///   - `context`: Context in which the call is partially evaluated.
    ///   - `inputs`: Inputs of the call.
    ///   - `output_types`: Output types of the call for the types of `inputs`.
    ///
    /// # Errors
    ///
    /// Returns an error if `regions` is empty or if the call cannot be bound in the selected context.
    pub fn fold_or_residualize_in_family<C: Context<Type = ArrayIrType>, O: Into<C::Operation>>(
        &self,
        operation: O,
        regions: Vec<FlatProgram<C>>,
        context: &PartialEvaluationContext<C>,
        inputs: &[PartialEvaluationValue<C::Value>],
        output_types: &[ArrayIrType],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        self.validate_region_count(regions.len())?;

        // The effects of a verified body stay in the arrays of its own call, so a known call can also run ahead of
        // ordered work that is already residual (e.g., the pushforward of an earlier kernel). The default rule orders
        // all effects, so fold such a call here and leave every other reason for deferring it to that rule.
        let effects = self.effects().summary().union(regions[0].entry_region_ref().effects());
        let is_specialization =
            context.reference_placement() == ReferencePlacement::Stage && context.parent().is_eager();
        if KernelEffects::from(effects) == KernelEffects::Local
            && context.can_fold_effects(EffectClasses::NONE)
            && context.allow_effect_folding()
            && context.allow_copy_folding()
            && !is_specialization
            && let Some(known) = inputs.iter().map(|input| input.as_known().cloned()).collect::<Option<Vec<_>>>()
        {
            let outputs = context.parent().bind(operation.into(), regions, &known)?;
            let outputs = outputs.into_iter().map(|output| context.known_value(output)).collect();
            return if inputs.iter().any(|input| input.declared_type().is_some()) {
                PartialEvaluationValue::with_declared_output_types(outputs, output_types)
            } else {
                Ok(outputs)
            };
        }

        context.fold_or_residualize(operation, regions, inputs, None)
    }

    /// Validates the exact attached body against the type signature and boundary contract of this call. A
    /// [`shard_map`](ryft_core::ShardMapOperation) or a composite whose rules can call kernels anywhere in the attached
    /// region closure fails first with [`KernelError::UnsupportedOperation`]. Each nested call is then checked against
    /// its actual input placements, output atoms, and attached body before this call's own boundary is checked.
    /// [`RegionRefKernelValidationExtension::validate_kernel_body`] also rejects consumption of any body input,
    /// as required by [`Self::allows_reference_access_through_region_input`].
    pub(crate) fn validate_body<Extension: KernelExtension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> Result<KernelReferenceSummary, KernelError> {
        // This structural restriction includes unselected branches and dormant transformation rules.
        if let Some((instruction, operation)) =
            region.instructions_in_closure().find_map(|(instruction_id, instruction)| {
                matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::ShardMap(_))
                        | KernelOperation::Composite(_)
                        | KernelOperation::CompositeTranspose(_)
                )
                .then(|| (instruction_id, instruction.operation().name()))
            })
        {
            return Err(KernelError::UnsupportedOperation { operation, instruction });
        }

        for (instruction_id, instruction) in region.instructions_in_closure() {
            let KernelOperation::Call(inner_call) = instruction.operation() else { continue };
            let &[body] = instruction.regions() else {
                return Err(TypeError::invalid(format!(
                    "`{KERNEL_CALL_OPERATION_NAME}` requires exactly one body region",
                ))
                .into());
            };

            let containing = region.with_id(instruction_id.region()).map_err(|error| {
                ProgramError::MalformedProgram(format!(
                    "`{}` at {} references missing containing region {}: {}",
                    KERNEL_CALL_OPERATION_NAME,
                    instruction_id,
                    instruction_id.region(),
                    error,
                ))
            })?;

            let inner_body = region.with_id(body).map_err(|error| {
                ProgramError::MalformedProgram(format!(
                    "`{KERNEL_CALL_OPERATION_NAME}` at {instruction_id} references missing body region {body}: {error}",
                ))
            })?;

            let actual_input_types = instruction
                .inputs()
                .iter()
                .map(|&atom| containing.atoms()[atom.index()].r#type().into_owned())
                .collect::<Vec<_>>();

            let expected_outputs =
                inner_call.infer_output_types(&actual_input_types, std::slice::from_ref(inner_body.interface()))?;
            if instruction.outputs().len() != expected_outputs.len() {
                return Err(TypeError::invalid(format!(
                    "`{}` at {} produces {} outputs but the instruction declares {}",
                    KERNEL_CALL_OPERATION_NAME,
                    instruction_id,
                    expected_outputs.len(),
                    instruction.outputs().len(),
                ))
                .into());
            }

            for (output_index, (&output_atom, expected_type)) in
                instruction.outputs().iter().zip(&expected_outputs).enumerate()
            {
                let actual_type = containing.atoms()[output_atom.index()].r#type();
                if actual_type.as_ref() != expected_type {
                    return Err(TypeError::invalid(format!(
                        "`{KERNEL_CALL_OPERATION_NAME}` at {instruction_id} output {output_index} has type \
                         `{expected_type}` but the instruction output atom has type `{actual_type}`",
                    ))
                    .into());
                }
            }

            inner_body.validate_kernel_body(&inner_call.boundary_contract())?;
        }

        self.infer_output_types(&self.input_types(), std::slice::from_ref(region.interface()))?;
        Ok(region.validate_kernel_body(&self.boundary_contract())?)
    }

    /// Returns the effect classes of this call, which exclude those of its body. `is_verified` states that static
    /// qualification of the definition of this call has succeeded, which discharges the assertion that the call
    /// otherwise declares for a qualification that may run out of the staging budget. The assertions of the mappings,
    /// the scalar prefetch conversions, and the launch grid and window checks remain, because they depend on values
    /// that qualification does not have.
    pub(crate) fn effect_classes(&self, is_verified: bool) -> EffectClasses {
        // The mappings of every grid point run before its body, after every scalar prefetched value is converted to a
        // dimension, and launch qualification and window evaluation check the grid and every selected window against
        // its full array. A failure of any of these is observable even when the outputs of the call are unused, so
        // their assertions belong to the call itself. Static qualification failures need no assertion here, because
        // `KernelDefinition::validate_for_staging` rejects them unless qualification exhausts the staging budget first.
        // A consumer with a larger budget can then still find such a failure, so the call keeps an assertion until one
        // verifies it. The body effects reach the call through its attached computation region, and a mapping has no
        // references, so the reference state of the body stays the only state of the call.
        let classes = self.mapping_program_effect_classes();
        let grid_extents = self.grid.axes().iter().map(|axis| axis.extent().clone()).collect::<Vec<_>>();
        let has_dynamic_grid = grid_extents.iter().any(|extent| matches!(extent, Dimension::Dynamic(_)));
        let has_uncovered_empty_launch = grid_extents.contains(&Dimension::Static(0))
            && self.parameters.iter().any(|parameter| {
                parameter.access == KernelParameterAccess::WriteOnly
                    && !parameter.r#type.shape().dimensions().contains(&Dimension::Static(0))
            });
        let has_partial_windows = self
            .parameters
            .iter()
            .any(|parameter| !parameter.mapping.has_total_windows_for_grid(&grid_extents, parameter.r#type.shape()));

        if has_dynamic_grid
            || has_uncovered_empty_launch
            || has_partial_windows
            || (!is_verified && self.may_exceed_qualification_limit(DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS))
        {
            classes.union(EffectClasses::single(EffectClass::OrderedAssertion))
        } else {
            classes
        }
    }

    /// Returns the effect classes of the mapping programs together with those of converting each scalar prefetched
    /// value to a dimension. These cover every failure that [`Self::specialize_prefetch`] can raise, and
    /// [`Self::effect_classes`] adds grid and window checks to them.
    fn mapping_program_effect_classes(&self) -> EffectClasses {
        let initial = if self.prefetch_types.is_empty() {
            EffectClasses::NONE
        } else {
            EffectClasses::single(EffectClass::OrderedAssertion)
        };

        self.parameters
            .iter()
            .fold(initial, |classes, parameter| classes.union(parameter.mapping.program().effects().classes()))
    }

    /// Encodes this [`KernelCallOperation`] into its [`KernelCallOperationKey`] semantic key record using `encoder`.
    pub(crate) fn encode_key(
        &self,
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<KernelCallOperationKey, SerializationError> {
        let grid = self.grid.encode_key(encoder)?;
        let parameters = self
            .parameters
            .iter()
            .map(|parameter| parameter.encode_key(encoder))
            .collect::<Result<Vec<_>, _>>()?;

        let coordinates = self
            .coordinate_types
            .iter()
            .map(|r#type| r#type.encode(encoder.encoder()))
            .collect::<Result<Vec<_>, _>>()?;

        let prefetch = self
            .prefetch_types
            .iter()
            .map(|r#type| r#type.encode(encoder.encoder()))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(KernelCallOperationKey { grid, parameters, coordinates, prefetch })
    }

    /// Encodes this [`KernelCallOperation`] into its [`SerializedKernelCallOperation`] wire representation using
    /// `encoder`.
    pub(crate) fn encode(
        &self,
        encoder: &mut SerializationEncoder,
    ) -> Result<SerializedKernelCallOperation, SerializationError> {
        let grid = self.grid.encode(encoder)?;
        encoder.reserve_records(self.parameters.len())?;
        let parameters =
            self.parameters.iter().map(|parameter| parameter.encode(encoder)).collect::<Result<Vec<_>, _>>()?;
        encoder.reserve_records(self.coordinate_types.len())?;
        let coordinates =
            self.coordinate_types.iter().map(|r#type| r#type.encode(encoder)).collect::<Result<Vec<_>, _>>()?;
        encoder.reserve_records(self.prefetch_types.len())?;
        let prefetch =
            self.prefetch_types.iter().map(|r#type| r#type.encode(encoder)).collect::<Result<Vec<_>, _>>()?;

        Ok(SerializedKernelCallOperation { grid, parameters, coordinates, prefetch })
    }

    /// Reconstructs and validates a [`KernelCallOperation`] from its [`SerializedKernelCallOperation`] wire
    /// representation using `decoder`.
    pub(crate) fn decode(
        wire: SerializedKernelCallOperation,
        decoder: &SerializationDecoder,
    ) -> Result<Self, KernelSerializationError> {
        let grid = Grid::decode(wire.grid, decoder)?;
        decoder.reserve_records(wire.parameters.len())?;
        decoder.reserve_records(wire.coordinates.len())?;
        decoder.reserve_records(wire.prefetch.len())?;

        let parameters = wire
            .parameters
            .into_iter()
            .map(|parameter| KernelParameter::decode(parameter, decoder))
            .collect::<Result<Vec<_>, _>>()?;

        let coordinates = wire
            .coordinates
            .into_iter()
            .map(|coordinate| DimensionType::decode(coordinate, decoder))
            .collect::<Result<Vec<_>, _>>()?;

        let prefetch = wire
            .prefetch
            .into_iter()
            .map(|r#type| ArrayType::decode(r#type, decoder))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self::from_parts(grid, parameters, coordinates, prefetch)?)
    }
}

impl Display for KernelCallOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for KernelCallOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        KERNEL_CALL_OPERATION_NAME
    }

    #[inline]
    fn region_slots(&self) -> &'static [RegionSlot] {
        const { &[RegionSlot::computation("body")] }
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        if region_interfaces.len() != 1 {
            return Err(TypeError::invalid(format!("`{KERNEL_CALL_OPERATION_NAME}` requires exactly one body region")));
        }

        let output_types = self.output_types_for(input_types)?;
        let expected = self.body_input_types();
        if region_interfaces[0].input_types() != expected {
            return Err(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` body input types do not match its logical block references and \
                 coordinates",
            )));
        }

        if !region_interfaces[0].output_types().is_empty() {
            return Err(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` body must write its outputs through the declared references",
            )));
        }

        Ok(output_types)
    }

    #[inline]
    fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
        if region_index != 0 {
            return InputRegionProvenance::None;
        }

        let local_count = self.parameters.len() + self.coordinate_types.len();
        if input_index < local_count {
            InputRegionProvenance::Local
        } else if input_index < local_count + self.prefetch_types.len() {
            let parameter_input_count = self.parameter_input_types().count();
            InputRegionProvenance::Input { index: parameter_input_count + (input_index - local_count) }
        } else {
            InputRegionProvenance::None
        }
    }

    #[inline]
    fn region_data_flow(&self) -> RegionDataFlow<'_> {
        // The body returns no values. Only the whole launch produces the output arrays. Reference analysis
        // checks whether its effects permit replay, including any atomic accumulations across grid points.
        RegionDataFlow::Atomic
    }

    #[inline]
    fn region_capture_input_count(&self, region_index: usize) -> Option<usize> {
        (region_index == 0).then_some(0)
    }

    #[inline]
    fn allows_reference_access_through_region_input(&self, region_index: usize, mode: ReferenceAccessMode) -> bool {
        // Even a parallel grid may use ordinary accumulation. `validate_kernel_initialization` treats it as a mutation
        // and rejects overlapping windows at unordered grid points with `OverlappingWindows`. Only parameters whose
        // accesses are exclusively atomic accumulations qualify for the overlap exemption.
        region_index == 0 && !mode.is_consuming()
    }

    fn effects(&self) -> Cow<'_, Effects> {
        let classes = self.effect_classes(false);
        if classes.is_empty() { Cow::Borrowed(Effects::empty()) } else { Cow::Owned(Effects::explicit(classes)) }
    }

    fn rename_type_identities(&self, renaming: &TypeIdentityRenaming<DimensionVariable>) -> Result<Self, TypeError> {
        // Rebuilding an unchanged mapping would give its program a fresh content identity and change call equality.
        if renaming.is_identity() {
            return Ok(self.clone());
        }

        let grid = self.grid.rename_type_identities(renaming)?;
        let parameters =
            self.parameters
                .iter()
                .map(|parameter| {
                    let original = parameter.mapping.program();
                    let program = original.rename_type_identities(renaming).map_err(TypeError::custom)?;

                    // A renaming from an enclosing program can leave this mapping intact. Mappings have no nested
                    // regions, and only atoms and operation payloads can change under a renaming.
                    if original.atoms() == program.atoms()
                        && original
                            .instructions()
                            .iter()
                            .map(Instruction::operation)
                            .eq(program.instructions().iter().map(Instruction::operation))
                    {
                        return Ok(parameter.clone());
                    }

                    let mapping = BlockMapping::new(
                        program,
                        parameter.mapping.block_shape().to_vec(),
                        parameter.mapping.boundary_policy(),
                    )
                    .map_err(TypeError::custom)?;
                    KernelParameter::new(parameter.r#type.rename_identities(renaming)?, parameter.access, mapping)
                        .map_err(|error| match error {
                            KernelError::Type(error) => error,
                            error => TypeError::custom(error),
                        })
                })
                .collect::<Result<Vec<_>, TypeError>>()?;

        let coordinate_types = self
            .coordinate_types
            .iter()
            .map(|coordinate| coordinate.rename_identities(renaming))
            .collect::<Result<Vec<_>, _>>()?;

        let prefetch_types = self
            .prefetch_types
            .iter()
            .map(|r#type| r#type.rename_identities(renaming))
            .collect::<Result<Vec<_>, _>>()?;

        Self::from_parts(grid, parameters, coordinate_types, prefetch_types).map_err(|error| match error {
            KernelError::Type(error) => error,
            error => TypeError::custom(error),
        })
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
            operation.field("grid", &self.grid)?;
            for (index, r#type) in self.prefetch_types.iter().enumerate() {
                operation.field(&format!("prefetch_{index}"), r#type)?;
            }

            // Number identities in encounter order so the rendering preserves shared identities across grid extents,
            // coordinates, and mapping values without exposing allocation addresses.
            let mut indices = HashMap::new();
            let mut identity_bounds = Vec::new();
            let mut occurrences = Vec::new();
            let mut record = |identity: &DimensionVariable| {
                let index = *indices.entry(identity.clone()).or_insert_with(|| {
                    identity_bounds.push(identity.bounds());
                    identity_bounds.len() - 1
                });
                occurrences.push(index);
            };

            for identity in self.grid.axes().iter().filter_map(|axis| axis.extent().variable()) {
                record(identity);
            }

            for identity in self.coordinate_types.iter().filter_map(DimensionType::variable) {
                record(identity);
            }

            // Parameter and prefetch arrays have static shapes, so only the mappings can add identities here.
            let regions = self.parameters.iter().flat_map(|parameter| parameter.mapping.program().regions());
            for atom in regions.flat_map(|region| region.atoms()) {
                for (_, identity) in atom.r#type().identities() {
                    record(identity);
                }
            }

            if !occurrences.is_empty() {
                operation.field("identities", format!("{occurrences:?}"))?;
                for (index, bounds) in identity_bounds.iter().enumerate() {
                    operation.field(&format!("identity_{index}_bounds"), bounds)?;
                }
            }

            for (index, parameter) in self.parameters.iter().enumerate() {
                operation.field(
                    &format!("parameter_{index}"),
                    format!(
                        "{} {} {:?} {:?}",
                        parameter.access,
                        parameter.r#type,
                        parameter.mapping.block_shape(),
                        parameter.mapping.boundary_policy(),
                    ),
                )?;
                operation.program(&format!("mapping_{index}"), parameter.mapping.program())?;
            }

            Ok(())
        })
    }
}

impl ReferenceAccessOperation for KernelCallOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        self.parameter_input_types().count() + self.prefetch_types.len()
    }

    #[inline]
    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        // The call takes ordinary arrays at its outer boundary, so it accesses no reference of the enclosing program.
        let _ = input_index;
        None
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        let _ = transforms;
        Err(ProgramError::MalformedProgram(format!(
            "operation `{}` does not support the requested transforms at input {}",
            self.name(),
            input_index,
        )))
    }
}

impl<Extension: KernelExtension, C> PartiallyEvaluatableOperation<C> for KernelCallOperation
where
    C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
{
    fn partially_evaluate<D: PartialEvaluationDriver<C>>(
        &self,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        // Validate the original signature before splitting off the trailing scalar prefetch inputs by position.
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let output_types = self.infer_output_types(&input_types, &driver.region_interfaces())?;

        let fold_or_residualize = || {
            self.fold_or_residualize_in_family(self.clone(), driver.region_programs(), context, inputs, &output_types)
        };

        // Specialization executes prefetch conversions and mapping arithmetic. Otherwise, the call keeps its prefetch
        // inputs, which reports any retained binding error and preserves the order of earlier staged effects.
        if self.prefetch_types.is_empty() || !context.can_fold_effects(self.mapping_program_effect_classes()) {
            return fold_or_residualize();
        }

        // A single constant cannot represent values that vary across manual mesh axes, even when dropping the prefetch
        // inputs would leave the output types unchanged (e.g., for a call without outputs).
        let remaining = inputs.len() - self.prefetch_types.len();
        if input_types[remaining..]
            .iter()
            .filter_map(ShardableType::sharding)
            .any(|sharding| !sharding.varying_manual_axes().is_empty())
        {
            return fold_or_residualize();
        }

        let values = inputs[remaining..]
            .iter()
            .map(|input| match context.parent().resolve(input.as_known()?).into_constant()? {
                ArrayIrValue::Array(array) => Some(array),
                _ => None,
            })
            .collect::<Option<Vec<_>>>();
        let Some(values) = values else { return fold_or_residualize() };

        // The original signature admits a sharding on a prefetch input. Bind the constant at its physical type.
        let values = values
            .iter()
            .zip(&self.prefetch_types)
            .map(|(value, r#type)| Array::from_logical_bytes(r#type.clone(), &value.logical_bytes()))
            .collect::<Result<Vec<_>, _>>()?;

        let definition =
            KernelDefinition::new(self.clone(), driver.region(0)?.to_program()).map_err(ProgramError::custom)?;
        let specialized = match definition.specialize_prefetch(&values) {
            Ok(specialized) => specialized,
            Err(error) if context.parent().is_eager() => return Err(ProgramError::custom(error)),
            Err(_) => {
                // Under a staging parent, a failing assertion in an untaken branch must remain staged.
                return fold_or_residualize();
            }
        };

        // Dropping the prefetch inputs can change output placement and remove the only assertion that makes a
        // qualification failure observable when the outputs are unused. Keep the original call in either case. Staging
        // accepts dynamic grids and launches over the default qualification budget when the specialized call declares
        // its own assertion for the qualification its consumer still performs.
        if specialized
            .operation()
            .output_types_for(&input_types[..remaining])
            .is_ok_and(|types| types == output_types)
            && specialized.validate_for_staging().is_ok()
        {
            let (operation, body, _) = specialized.into_parts();
            operation.fold_or_residualize_in_family(
                operation.clone(),
                vec![body],
                context,
                &inputs[..remaining],
                &output_types,
            )
        } else {
            fold_or_residualize()
        }
    }
}

/// Immutable simplified body and its validated logical call boundary. Rewrites produce a new [`FlatProgram`] and must
/// construct a new definition so reference validation cannot remain attached to changed semantics. Before execution,
/// [`Self::verify`] checks initialization, output coverage, bounds, and parallel races. The body remains an ordinary
/// Ryft program, with no compiler dependencies.
///
/// Each definition uses a [`KernelExtension`] family, defaulting to [`NoKernelExtension`] for portable kernels. This
/// bound gives construction and verification a common contract for reference accesses and memory semantics.
/// Construction checks the body against the call boundary. It leaves launch checks to [`Self::verify`].
///
/// ```rust
/// # use ryft_kernels::{KernelCallOperation, KernelDefinition, KernelExtension};
/// fn signature<E: KernelExtension>(definition: &KernelDefinition<E>) -> &KernelCallOperation {
///     definition.operation()
/// }
/// ```
///
/// A generic function that only inspects the definition still needs the [`KernelExtension`] bound. Describing reference
/// accesses alone is insufficient.
///
/// ```compile_fail,E0277
/// # use ryft_core::{ArrayIrType, ArrayReferenceTransform, ReferenceAccessOperation};
/// # use ryft_kernels::KernelDefinition;
/// fn inspect<E>(definition: &KernelDefinition<E>)
/// where
///     E: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
/// {}
/// ```
#[derive(Clone, Debug)]
pub struct KernelDefinition<Extension: KernelExtension = NoKernelExtension> {
    /// Full logical call metadata.
    operation: KernelCallOperation,

    /// Immutable ordinary program containing the kernel's reference operations.
    body: FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,

    /// Reference analysis and access decisions for this exact body.
    references: KernelReferenceSummary,
}

impl<Extension: KernelExtension> KernelDefinition<Extension> {
    /// Simplifies `body` with [`Program::into_simplified`](ryft_core::Program::into_simplified) and validates the
    /// simplified body and its call interface before retaining either. Simplification removes instructions with unused
    /// outputs and no observable effects. It preserves observable effects and their relative order, including reference
    /// accesses whose outputs are unused. The definition holds only the simplified body, so dead work is neither
    /// validated nor reported. Validation rejects reference constants, reference outputs, undeclared accesses,
    /// incompatible block types, and [`shard_map`](ryft_core::ShardMapOperation) instructions in the simplified body
    /// or any of its attached regions before a definition becomes observable.
    ///
    /// For a [counted loop](crate::KernelContextExtension::for_loop) in the entry region with
    /// [exchange points](crate::PeerKernel::exchange_points) directly in its body, each iteration becomes a sequence
    /// of entry instructions. This gives verification, scheduling and execution the same ordered set of points.
    /// The trip counts must be known and total at most 1024 iterations. Other loops stay intact. A body that defines
    /// dimensions (e.g., by decoding a scalar index) gets fresh identities for them in every iteration, and expansion
    /// then takes time that grows with the square of their total number.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Program`] when simplification fails, [`KernelError::UnsupportedOperation`] for a
    /// `shard_map` in the simplified body, [`KernelError::Type`] when the body interface does not match the call
    /// signature, and [`KernelError::Validation`] when [`RegionRefKernelValidationExtension::validate_kernel_body`]
    /// rejects the reference accesses of the simplified body. Expansion returns [`KernelError::Type`] for an
    /// unknown trip count or more than 1024 iterations and [`KernelError::Program`] for structural errors in the
    /// original loop.
    #[inline]
    pub fn new(
        operation: KernelCallOperation,
        body: FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
    ) -> Result<Self, KernelError> {
        Self::from_simplified_body(operation, body.into_simplified()?)?.expand_exchange_loops()
    }

    /// Validates a call against an already simplified body. A change to the access declarations or grid extents
    /// requires a new boundary check but leaves the sealed program and its cached analyses intact.
    fn from_simplified_body(
        operation: KernelCallOperation,
        body: FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
    ) -> Result<Self, KernelError> {
        let references = operation.validate_body(body.entry_region_ref())?;
        Ok(Self { operation, body, references })
    }

    /// Expands only loops that interrupt the body. Each iteration then has its own exchange instructions, so
    /// verification, interpretation and device execution all agree on where to suspend and which writes to publish.
    fn expand_exchange_loops(self) -> Result<Self, KernelError> {
        let program = self.body();
        let entry = program.entry_region_ref();
        let mut loops = BTreeMap::new();
        let mut iterations = 0usize;
        for (index, instruction) in entry.instructions().iter().enumerate() {
            let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
                continue;
            };

            let [condition, body] = instruction.regions() else { continue };
            let body = entry.with_id(*body)?;
            if !body.instructions().iter().any(|instruction| instruction.operation().is_exchange()) {
                continue;
            }

            // Even a zero-trip loop must preserve the reference in each carried slot.
            let types = instruction
                .inputs()
                .iter()
                .map(|input| entry.atoms()[input.index()].r#type().into_owned())
                .collect::<Vec<_>>();
            operation.validate_application(&types, entry.with_id(*condition)?, body)?;

            let id = InstructionId::new(entry.id(), index);
            let Some((_, range, None)) = self.loop_bounds(id) else {
                return Err(TypeError::invalid("an exchange loop requires a statically known trip count").into());
            };

            iterations = iterations.saturating_add(range.len());
            if iterations > MAXIMUM_UNROLLED_ITERATIONS {
                return Err(TypeError::invalid(format!(
                    "exchange loops exceed the limit of {MAXIMUM_UNROLLED_ITERATIONS} unrolled iterations",
                ))
                .into());
            }

            loops.insert(index, (body, range.len()));
        }

        if loops.is_empty() {
            return Ok(self);
        }

        // Even a discarded iteration has to obey operation, reference and asynchronous completion contracts.
        self.validate_structure().map_err(ProgramError::custom)?;

        // Map each entry atom to its replacement. Splicing threads all carries through the iterations, including
        // forwarded references, and gives each iteration fresh identities for dimensions defined inside the body.
        let mut builder = ProgramBuilder::new();
        let mut atoms = vec![None; entry.atoms().len()];
        for &input in entry.input_ids() {
            atoms[input.index()] = Some(builder.add_input(entry.atoms()[input.index()].r#type().into_owned()));
        }
        for (index, atom) in entry.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                atoms[index] = Some(builder.add_constant(value.clone()));
            }
        }

        // Import the regions of the other instructions together to preserve sharing across those instructions.
        let regions = entry
            .instructions()
            .iter()
            .enumerate()
            .filter(|(index, _)| !loops.contains_key(index))
            .flat_map(|(_, instruction)| instruction.regions())
            .map(|&id| entry.with_id(id))
            .collect::<Result<Vec<_>, _>>()?;
        let mut regions = builder.import_regions(&regions)?.into_iter();

        for (index, instruction) in entry.instructions().iter().enumerate() {
            let mut values = instruction
                .inputs()
                .iter()
                .map(|&id| atoms[id.index()].ok_or(ProgramError::UnboundAtomId { id }))
                .collect::<Result<Vec<_>, _>>()?;
            match loops.get(&index) {
                Some((_, 0)) => {}
                Some(&(body, count)) => {
                    let body = body.to_program();
                    for _ in 0..count {
                        values = builder.splice_program(&body, &values)?;
                    }
                }
                None => {
                    let regions = regions.by_ref().take(instruction.regions().len()).collect();
                    let operation = instruction.operation().clone();
                    let provenance = instruction.provenance().clone();
                    values = builder.add_instruction(operation, regions, values, Some(provenance))?.to_vec();
                }
            }

            for (output, value) in instruction.outputs().iter().zip(values) {
                atoms[output.index()] = Some(value);
            }
        }

        let body = builder.build(vec![], program.input_structure().clone(), program.output_structure().clone())?;
        Self::from_simplified_body(self.operation, body.into_simplified()?)
    }

    /// Traces a body through ordinary Ryft staging and validates the finalized program. The closure receives a tuple of
    /// reference tracers in parameter order and dimension tracers in grid axis order. Stores publish the declared
    /// outputs. The closure runs once during staging, and runtime branches and loops use canonical staged control flow
    /// capabilities. Prefetched scalars remain available to mappings. Use [`Self::trace_with_prefetch`] when the body
    /// also needs to read those scalars.
    ///
    /// Foreign tracers, escaped builders, discarded captures, and poisoned operations retain the existing tracing
    /// diagnostics. No partially constructed definition is returned after either tracing or validation fails.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Program`] when tracing or `function` fails, and the errors of [`Self::new`] when the
    /// traced body fails validation.
    #[inline]
    pub fn trace<F>(operation: KernelCallOperation, function: F) -> Result<Self, KernelError>
    where
        F: FnOnce((Vec<KernelTracer<Extension>>, Vec<KernelTracer<Extension>>)) -> Result<(), ProgramError>,
    {
        Self::trace_with_prefetch(operation, |(references, coordinates, _)| function((references, coordinates)))
    }

    /// Traces references, grid coordinates, and scalar prefetched arrays as three canonical parameter groups (i.e.,
    /// this is a more general version of [`Self::trace`]). Prefetched values remain private arrays in the body until
    /// explicit specialization binds their constants.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Program`] when tracing or `function` fails, and the errors of [`Self::new`] when the
    /// traced body fails validation.
    pub fn trace_with_prefetch<F>(operation: KernelCallOperation, function: F) -> Result<Self, KernelError>
    where
        F: FnOnce(
            (Vec<KernelTracer<Extension>>, Vec<KernelTracer<Extension>>, Vec<KernelTracer<Extension>>),
        ) -> Result<(), ProgramError>,
    {
        let body = Self::trace_body(&operation, function)?;
        Self::new(operation, body)
    }

    /// Records the body once, sharing the unroll budget across nested regions and inline helpers.
    fn trace_body<F>(
        operation: &KernelCallOperation,
        function: F,
    ) -> Result<FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>, ProgramError>
    where
        F: FnOnce(
            (Vec<KernelTracer<Extension>>, Vec<KernelTracer<Extension>>, Vec<KernelTracer<Extension>>),
        ) -> Result<(), ProgramError>,
    {
        let input_types = (
            operation.parameters().iter().map(KernelParameter::body_type).collect::<Vec<_>>(),
            operation.coordinate_types().iter().cloned().map(ArrayIrType::Dimension).collect::<Vec<_>>(),
            operation.prefetch_types().iter().cloned().map(ArrayIrType::Array).collect::<Vec<_>>(),
        );
        let (_, body) = TracingContext::<ArrayIrValue<Array>, KernelOperation<Extension>>::trace(
            |inputs| {
                with_kernel_unroll_budget(|| function(inputs))?;
                Ok(Vec::<KernelTracer<Extension>>::new())
            },
            input_types,
        )?;

        Ok(body.into_flat_program())
    }

    /// Returns this definition with `access` as the declared access of the parameter at `index` and the same body,
    /// which is validated against the new declaration. This changes the functional signature of the call. For example,
    /// a read-write parameter that the body only reads may be declared read-only, which drops the output
    /// that would otherwise forward its input unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] when `index` is not a parameter of the call and [`KernelError::Validation`] when
    /// the body violates `access` (e.g., when it writes a parameter that becomes read-only).
    pub fn with_parameter_access(&self, index: usize, access: KernelParameterAccess) -> Result<Self, KernelError> {
        let mut operation = self.operation.clone();
        let parameter = operation
            .parameters
            .get_mut(index)
            .ok_or_else(|| TypeError::invalid(format!("`{KERNEL_CALL_OPERATION_NAME}` has no parameter {index}")))?;

        // Access changes the outer slots and the body contract, but leaves all mappings and coordinates intact.
        parameter.access = access;

        Self::from_simplified_body(operation, self.body.clone())
    }

    /// Returns the underlying [`KernelCallOperation`].
    #[inline]
    pub fn operation(&self) -> &KernelCallOperation {
        &self.operation
    }

    /// Returns the underlying immutable program that represents the body of this [`KernelDefinition`].
    #[inline]
    pub fn body(&self) -> &FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>> {
        &self.body
    }

    /// Returns the reference summary for this [`KernelDefinition`].
    #[inline]
    pub fn references(&self) -> &KernelReferenceSummary {
        &self.references
    }

    /// Returns the observable effects of one application of this [`KernelDefinition`], which is the authoritative
    /// summary for every consumer that decides whether a call may be eliminated, replaced, or reordered (e.g., a pure
    /// fallback or a backend that builds a custom call). Like the effects of its call, they describe a definition that
    /// passes [`Self::validate_for_staging`]. This summary combines the effects of the call itself (i.e.,
    /// [`KernelCallOperation::effects`], whose mappings, scalar prefetch conversions, and window checks may fail) with
    /// those of the body, which is exactly what an enclosing program derives for an instruction that applies the call.
    /// The reference state of the body is local to the call and appears as [`EffectClass::OrderedState`] without an
    /// explicit declaration, which lets a backend discharge that state when it replaces the kernel call. A consumer
    /// that holds a [`VerifiedKernel`](crate::VerifiedKernel) of this definition uses
    /// [`VerifiedKernel::effects`](crate::VerifiedKernel::effects) instead, which excludes the assertion that
    /// verification discharges.
    #[inline]
    pub fn effects(&self) -> EffectsSummary {
        self.operation.effects().summary().union(self.body.effects())
    }

    /// Specializes a bounded grid without retracing the body. Existing coordinate identities and reference types remain
    /// valid, and the resulting definition is checked against its specialized call. Execution still verifies
    /// initialization and complete output coverage for the selected extents before allocating memory.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KernelCallOperation::specialize_grid`] and the body validation errors of [`Self::new`].
    #[inline]
    pub fn specialize_grid(&self, extents: &[usize]) -> Result<Self, KernelError> {
        Self::from_simplified_body(self.operation.specialize_grid(extents)?, self.body.clone())
    }

    /// Binds scalar prefetched arrays to [grid extents](crate::GridAxis::with_prefetch) and canonical mapping and body
    /// constants without executing body effects. The ordinary program splicer preserves nested regions and validates
    /// type identities. The resulting definition retains the functional boundary of arrays with these specialized
    /// inputs removed. Exact constant values participate in [`Self::semantic_key`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KernelCallOperation::specialize_prefetch`], [`KernelError::Program`] when splicing the
    /// body fails, and the errors of [`Self::new`].
    pub fn specialize_prefetch(&self, values: &[Array]) -> Result<Self, KernelError> {
        let operation = self.operation.specialize_prefetch(values)?;
        let input_types = self.body.input_types();
        let remaining = input_types.len() - values.len();
        let mut builder = ProgramBuilder::new();
        let mut inputs =
            input_types[..remaining].iter().cloned().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        inputs.extend(values.iter().cloned().map(|value| builder.add_constant(ArrayIrValue::Array(value))));
        let outputs = builder.splice_program(&self.body, &inputs)?;
        Self::new(operation, builder.build(outputs, vec![Placeholder; remaining], vec![])?)
    }

    /// Consumes this definition and returns its validated call metadata, immutable body program, and reference summary.
    #[inline]
    pub fn into_parts(
        self,
    ) -> (
        KernelCallOperation,
        FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
        KernelReferenceSummary,
    ) {
        (self.operation, self.body, self.references)
    }
}

/// Traces the body of a [`kernel`](ryft_macros::kernel) and removes unused branch inputs before reference validation.
/// The macro collects candidate captures from both arms of a static conditional and every unrolled loop. Only the
/// traced branches reveal which inputs are actually needed. [`Program::into_pruned`](ryft_core::Program::into_pruned)
/// takes the union across both arms of each staged conditional, including effects and dependencies of constants.
/// Explicit [`KernelDefinition::trace_with_prefetch`] callers retain their chosen region boundaries.
///
/// # Errors
///
/// Returns the errors of [`KernelDefinition::trace_with_prefetch`] and propagates failures of boundary pruning.
#[doc(hidden)]
pub fn trace_kernel<Extension: KernelExtension, F>(
    operation: KernelCallOperation,
    function: F,
) -> Result<KernelDefinition<Extension>, KernelError>
where
    F: FnOnce(
        (Vec<KernelTracer<Extension>>, Vec<KernelTracer<Extension>>, Vec<KernelTracer<Extension>>),
    ) -> Result<(), ProgramError>,
{
    let body = KernelDefinition::trace_body(&operation, function)?;
    KernelDefinition::new(operation, body.into_pruned()?)
}

/// Wire representation of [`KernelCallOperation`], including coordinate identities retained by specialization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SerializedKernelCallOperation {
    #[serde(deserialize_with = "deserialize_bounded_records")]
    grid: Vec<SerializedGridAxis>,

    #[serde(deserialize_with = "deserialize_bounded_records")]
    parameters: Vec<SerializedKernelParameter>,

    #[serde(deserialize_with = "deserialize_bounded_records")]
    coordinates: Vec<SerializedDimension>,

    #[serde(deserialize_with = "deserialize_bounded_records")]
    prefetch: Vec<SerializedArrayType>,
}

/// Wire representation of one [`KernelParameter`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SerializedKernelParameter {
    r#type: SerializedArrayType,

    access: KernelParameterAccess,

    mapping: SerializedProgram<ArrayIrValue<Array>, ArrayIrOperation<Array>>,

    #[serde(deserialize_with = "deserialize_bounded_records")]
    block_shape: Vec<usize>,

    boundary_policy: BoundaryPolicy,
}

/// Semantic key record of [`KernelCallOperation`], holding unnamed grid axis records and parameter key records in body
/// input order alongside the grid coordinate and scalar prefetch types.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct KernelCallOperationKey {
    /// Grid axis records in grid order, without the axis names.
    grid: Vec<SerializedGridAxis>,

    /// Semantic key records of the parameters in body input order.
    parameters: Vec<KernelParameterKey>,

    /// Serialized types of the grid coordinates that the body receives, in grid order.
    coordinates: Vec<SerializedDimension>,

    /// Serialized types of the scalar prefetches that the mappings and the body receive, in prefetch order.
    prefetch: Vec<SerializedArrayType>,
}

/// Semantic key record of one [`KernelParameter`]. It parallels [`SerializedKernelParameter`] and holds the semantic
/// key of the mapping program in place of its wire form.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct KernelParameterKey {
    /// Serialized type of the full parameter array.
    r#type: SerializedArrayType,

    /// Declared access of the body window.
    access: KernelParameterAccess,

    /// Semantic key of the block mapping program from grid coordinates and scalar prefetches to element starts.
    mapping: ProgramKey<ArrayIrValue<Array>, ArrayIrOperation<Array>>,

    /// Static shape of the block that each program accesses.
    block_shape: Vec<usize>,

    /// Required handling of a block that crosses the array boundary.
    boundary_policy: BoundaryPolicy,
}

#[cfg(test)]
mod tests {
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::programs::serialization::MAXIMUM_SERIALIZED_RECORDS;
    use ryft_core::{
        Add, AddOperation, AssertOperation, AssertionError, AtomId, AxisError, COMPOSITE_OPERATION_NAME,
        CompositeOperation, Condition, ConditionOperation, CustomRuleDefinition, CustomRuleRegistration,
        DIMENSION_DIV_OPERATION_NAME, DIMENSION_FROM_SCALAR_OPERATION_NAME, DimensionAddOperation, DimensionOperation,
        DimensionValue, Layout, Memory, MeshAxis, MeshAxisType, PartialEvaluationOutput, PartialTracer, PartialValue,
        PrintOperation, REFERENCE_READ_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME, ReferenceFreezeOperation,
        ReferenceRead, ReferenceReadOperation, ReferenceWrite, ReferenceWriteOperation, RegionId,
        SHARD_MAP_OPERATION_NAME, SerializedDimensionVariable, Shape, ShardMapBoundary, ShardMapOperation,
        ShardingDimension, ShardingError, StridedLayout, TiledLayout, Tracer, ZeroOperation,
    };

    use crate::authoring::{KernelContextExtension, MappingExpression, ParameterWindow};
    use crate::grids::GridAxis;
    use crate::initialization::KernelInitializationError;
    use crate::memory::{ScratchOperation, WindowMaskOperation};
    use crate::operations::tests::TestExtension;

    use super::*;

    /// Concrete array IR values used by kernel bodies and their block mappings.
    type TestValue = ArrayIrValue<Array>;

    /// Builder for a portable kernel body or a program that calls one.
    type TestBuilder = ProgramBuilder<TestValue, KernelOperation>;

    /// Flat kernel program with one value per input and output.
    type TestProgram = FlatProgram<EagerContext<TestValue, KernelOperation>>;

    /// Builder for dimension programs that compute block starts.
    type MappingBuilder = ProgramBuilder<TestValue, ArrayIrOperation<Array>>;

    /// Scalar block mappings take the given coordinate and prefetch dimensions but return no block starts.
    fn scalar_mapping(inputs: &[DimensionType]) -> BlockMapping {
        let mut builder = MappingBuilder::new();
        for input in inputs {
            builder.add_input(input.clone().into());
        }
        let program = builder.build(vec![], vec![Placeholder; inputs.len()], vec![]).unwrap();
        BlockMapping::new(program, vec![], BoundaryPolicy::InBounds).unwrap()
    }

    /// Maps a block to the array origin without grid coordinates or scalar prefetches.
    fn origin_mapping(block_shape: Vec<usize>, boundary_policy: BoundaryPolicy) -> BlockMapping {
        let rank = block_shape.len();
        let mut builder = MappingBuilder::new();
        let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
        let program = builder.build(vec![zero; rank], vec![], vec![Placeholder; rank]).unwrap();
        BlockMapping::new(program, block_shape, boundary_policy).unwrap()
    }

    /// Scalar parameter whose mapping depends on the signature of the enclosing call.
    fn scalar_parameter(inputs: &[DimensionType], access: KernelParameterAccess) -> KernelParameter {
        KernelParameter::new(ArrayType::scalar(DataType::I32), access, scalar_mapping(inputs)).unwrap()
    }

    /// A whole scalar parameter for a call with no grid axes or prefetch inputs.
    fn parameter(access: KernelParameterAccess) -> KernelParameter {
        scalar_parameter(&[], access)
    }

    /// Copy body whose input and output references remain internal to a functional call.
    fn copy_definition() -> KernelDefinition {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![parameter(KernelParameterAccess::ReadOnly), parameter(KernelParameterAccess::WriteOnly)],
        )
        .unwrap();

        let mut builder = TestBuilder::new();
        let input = builder.add_input(operation.parameters()[0].body_type());
        let output = builder.add_input(operation.parameters()[1].body_type());
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
        KernelDefinition::new(operation, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Empty body whose two grid axes share an extent identity only when `shared` is true.
    fn dynamic_definition(name: &str, upper: usize, shared: bool) -> KernelDefinition {
        let variable = DimensionVariable::new(name, DimensionBounds::non_negative(Some(upper)).unwrap());
        let second = if shared { variable.clone() } else { DimensionVariable::new(name, variable.bounds()) };
        let grid = Grid::new(vec![GridAxis::parallel(variable), GridAxis::parallel(second)]).unwrap();
        let coordinates = [
            DimensionType::new(name, DimensionBounds::unbounded()),
            DimensionType::new(name, DimensionBounds::unbounded()),
        ];
        let parameter = scalar_parameter(&coordinates, KernelParameterAccess::ReadOnly);
        let operation = KernelCallOperation::new(grid, vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |_| Ok(())).unwrap()
    }

    /// Maps a vector window at a prefetched offset and writes the offset itself to a scalar output.
    fn prefetch_definition() -> KernelDefinition {
        let coordinate = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(1)).unwrap());
        let offset = DimensionType::new("offset", DimensionBounds::non_negative(Some(8)).unwrap());
        let mut input_mapping = MappingBuilder::new();
        input_mapping.add_input(coordinate.clone().into());
        let offset_input = input_mapping.add_input(offset.clone().into());
        let input_mapping = BlockMapping::new(
            input_mapping.build(vec![offset_input], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let operation = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![GridAxis::parallel(1)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![8]),
                    KernelParameterAccess::ReadOnly,
                    input_mapping,
                )
                .unwrap(),
                scalar_parameter(&[coordinate, offset], KernelParameterAccess::WriteOnly),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        KernelDefinition::trace_with_prefetch(operation, |(references, _, values)| references[1].write(&values[0]))
            .unwrap()
    }

    /// Copies a scalar prefetch to a write-only output, with its mapping offset bounded to `[0, 4)`.
    fn scalar_prefetch_definition() -> KernelDefinition {
        let offset = DimensionType::new("offset", DimensionBounds::non_negative(Some(4)).unwrap());
        let call = KernelCallOperation::new_with_prefetch(
            Grid::empty(),
            vec![scalar_parameter(&[offset], KernelParameterAccess::WriteOnly)],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        KernelDefinition::trace_with_prefetch(call, |(references, _, values)| references[0].write(&values[0])).unwrap()
    }

    /// Read-only call with no outputs and an empty body whose single window starts at `start`, a mapping expression
    /// over one signed scalar prefetched value.
    fn prefetch_mapping_definition(start: MappingExpression) -> KernelDefinition {
        let operation = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![start],
                },
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        KernelDefinition::trace_with_prefetch(operation, |_| Ok(())).unwrap()
    }

    /// A named dynamic grid with a masked block offset by a prefetched value, for wire and key comparisons.
    fn masked_call(
        grid_name: &str,
        axis_name: &str,
        coordinate_name: &str,
        access: KernelParameterAccess,
    ) -> KernelCallOperation {
        let rows = DimensionVariable::new(grid_name, DimensionBounds::non_negative(Some(4)).unwrap());
        let mut mapping_builder = MappingBuilder::new();
        mapping_builder
            .add_input(DimensionType::new(coordinate_name, DimensionBounds::non_negative(Some(3)).unwrap()).into());
        let offset = mapping_builder
            .add_input(DimensionType::new("offset", DimensionBounds::non_negative(Some(7)).unwrap()).into());
        let mapping = BlockMapping::new(
            mapping_builder.build(vec![offset], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::Masked,
        )
        .unwrap();
        KernelCallOperation::new_with_prefetch(
            Grid::new(vec![GridAxis::parallel(rows).with_name(axis_name).unwrap()]).unwrap(),
            vec![KernelParameter::new(ArrayType::new_static(DataType::I32, [8]), access, mapping).unwrap()],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap()
    }

    /// Distinct array types and asymmetric slots make dropped, reordered, or reversed aliases observable.
    fn mixed_call() -> KernelCallOperation {
        KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(1)]).unwrap(),
            vec![
                (ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
                (
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::WholeArray,
                ),
                (ArrayType::scalar(DataType::F64), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (
                    ArrayType::new_static(DataType::F32, [3]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I64)],
        )
        .unwrap()
    }

    /// Applies `definition` to inputs in the enclosing program, with their actual placements.
    fn build_call(definition: &KernelDefinition, input_types: Vec<ArrayIrType>) -> (TestBuilder, Vec<AtomId>) {
        let mut builder = TestBuilder::new();
        let inputs = input_types.into_iter().map(|r#type| builder.add_input(r#type)).collect();
        let body = builder.import_region(definition.body().entry_region_ref());
        let outputs = builder
            .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![body], inputs, None)
            .unwrap()
            .to_vec();
        (builder, outputs)
    }

    /// Returns every output of the call so partial evaluation must preserve the full signature.
    fn call_program(definition: &KernelDefinition, input_types: Vec<ArrayIrType>) -> TestProgram {
        let inputs = vec![Placeholder; input_types.len()];
        let (builder, output_ids) = build_call(definition, input_types);
        let outputs = vec![Placeholder; output_ids.len()];
        builder.build(output_ids, inputs, outputs).unwrap()
    }

    /// Discards every output so only the effects of the call can keep it live.
    fn unused_call_program(definition: &KernelDefinition) -> TestProgram {
        let (builder, _) = build_call(definition, definition.operation().input_types());
        let inputs = vec![Placeholder; builder.input_ids().len()];
        builder.build(vec![], inputs, vec![]).unwrap()
    }

    /// Binds a call directly so program construction cannot reject invalid inputs before the rule sees them.
    fn bind_partial_call(
        definition: &KernelDefinition,
        inputs: &[PartialValue<TestValue>],
    ) -> Result<Vec<PartialTracer<EagerContext<TestValue, KernelOperation>>>, ProgramError> {
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, KernelOperation>::new());
        let inputs = inputs
            .iter()
            .enumerate()
            .map(|(index, input)| {
                let value = match input {
                    PartialValue::Known(value) => PartialEvaluationValue::known_input(value.clone()),
                    PartialValue::Unknown(r#type) => context.unknown_input(r#type.clone(), index),
                };
                PartialTracer::new(context.clone(), value)
            })
            .collect::<Vec<_>>();

        let operation = KernelOperation::Call(definition.operation().clone());
        context.bind(operation, vec![definition.body().clone()], &inputs)
    }

    /// A scalar prefetch and its input type on a mesh with one manual axis, `x`.
    fn placed_prefetch(varying_axes: &[&str]) -> (ArrayIrType, TestValue) {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 0).with_varying_manual_axes(varying_axes.iter().copied()).unwrap();
        let r#type = ArrayType::scalar(DataType::I32).with_sharding(Some(sharding)).unwrap();
        let bytes = Array::scalar(3i32).unwrap().logical_bytes();
        let value = Array::from_logical_bytes(r#type.clone(), &bytes).unwrap();
        (r#type.into(), TestValue::Array(value))
    }

    /// Writes a scalar through the only reference, leaving its access declaration to the enclosing call.
    fn write_body() -> TestProgram {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(parameter(KernelParameterAccess::WriteOnly).body_type());
        let value = builder.add_constant(TestValue::Array(Array::scalar(1i32).unwrap()));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
            .unwrap();
        builder.build(vec![], vec![Placeholder], vec![]).unwrap()
    }

    /// Attaches `branch` to a condition that always selects the other branch. Validation still inspects both.
    fn body_with_unselected_branch(branch: TestProgram) -> (TestProgram, RegionId) {
        let empty: TestProgram = TestBuilder::new().build(vec![], vec![], vec![]).unwrap();
        let mut builder = TestBuilder::new();
        let true_branch = builder.import_program(branch);
        let false_branch = builder.import_program(empty);
        let predicate = builder.add_constant(TestValue::Array(Array::scalar(false).unwrap()));
        builder
            .add_instruction(ConditionOperation::new(), vec![true_branch, false_branch], vec![predicate], None)
            .unwrap();
        (builder.build(vec![], vec![], vec![]).unwrap(), true_branch)
    }

    #[test]
    fn test_kernel_error_display() {
        let program = ProgramError::MalformedProgram("malformed body".to_owned());
        assert_eq!(KernelError::Program(program.clone()).to_string(), program.to_string());

        let r#type = TypeError::invalid("invalid body type");
        assert_eq!(KernelError::Type(r#type.clone()).to_string(), r#type.to_string());

        let grid = GridError::Axis(AxisError::EmptyAxisName);
        assert_eq!(KernelError::Grid(grid.clone()).to_string(), grid.to_string());

        let instruction = InstructionId::new(RegionId::new(0), 1);
        let mapping = BlockMappingError::UnsupportedOperation { operation: REFERENCE_READ_OPERATION_NAME, instruction };
        assert_eq!(KernelError::Mapping(mapping.clone()).to_string(), mapping.to_string());

        let validation = KernelValidationError::UndeclaredReferenceParameter { input_index: 0 };
        assert_eq!(KernelError::Validation(validation.clone()).to_string(), validation.to_string());

        assert_eq!(
            KernelError::UnsupportedOperation { operation: SHARD_MAP_OPERATION_NAME, instruction }.to_string(),
            format!(
                "kernel body instruction ^0[1] applies `{SHARD_MAP_OPERATION_NAME}`, which kernel bodies do not \
                 support",
            ),
        );
        assert_eq!(
            KernelError::MappingInputCount { parameter: 0, expected: 1, actual: 0 }.to_string(),
            "kernel parameter 0 mapping takes 0 inputs but the call requires 1",
        );
        assert_eq!(
            KernelError::MappingInputIdentity { parameter: 0, first_input: 0, second_input: 1 }.to_string(),
            "kernel parameter 0 mapping inputs 0 and 1 share a dimension identity but may differ",
        );

        let expected = DimensionBounds::non_negative(Some(2)).unwrap();
        let actual = DimensionBounds::non_negative(Some(1)).unwrap();
        assert_eq!(
            KernelError::MappingInputBounds { parameter: 0, input: 1, expected, actual }.to_string(),
            "kernel parameter 0 mapping input 1 admits [0, 1), but the grid requires [0, 2)",
        );
    }

    #[test]
    fn test_kernel_error_debug_equality_and_hash() {
        let error = KernelError::MappingInputCount { parameter: 0, expected: 1, actual: 0 };
        assert_eq!(format!("{error:?}"), "MappingInputCount { parameter: 0, expected: 1, actual: 0 }");
        assert_eq!(error.clone(), error);
        assert_ne!(error, KernelError::Grid(GridError::ProgramCountOverflow));

        let errors = HashMap::from([(error.clone(), "input count")]);
        assert_eq!(errors.get(&error), Some(&"input count"));
        assert_eq!(errors.get(&KernelError::MappingInputCount { parameter: 1, expected: 1, actual: 0 }), None);
    }

    #[test]
    fn test_kernel_parameter_debug_equality_and_hash() {
        let read_only = parameter(KernelParameterAccess::ReadOnly);
        let same_read_only = KernelParameter::new(
            ArrayType::scalar(DataType::I32),
            KernelParameterAccess::ReadOnly,
            read_only.mapping().clone(),
        )
        .unwrap();
        let write_only = read_only.clone().with_access(KernelParameterAccess::WriteOnly);
        assert_eq!(read_only.clone(), same_read_only);
        assert_ne!(read_only, write_only);
        assert_ne!(read_only, parameter(KernelParameterAccess::ReadOnly));
        assert_eq!(
            format!("{read_only:?}"),
            format!(
                "KernelParameter {{ type: {:?}, access: ReadOnly, mapping: {:?}, body_type: {:?} }}",
                read_only.r#type().as_ref(),
                read_only.mapping(),
                ReferenceType::new(read_only.referent_type().clone()),
            ),
        );

        // `BlockMapping` hashes the immutable region content identity even when `ArrayIrValue` can hold a reference.
        #[allow(clippy::mutable_key_type)]
        let lookup = HashMap::from([(read_only, "read_only")]);
        assert_eq!(lookup.get(&same_read_only), Some(&"read_only"));
        assert_eq!(lookup.get(&write_only), None);
    }

    #[test]
    fn test_kernel_parameter_new() {
        let full_type = ArrayType::new_static(DataType::I32, [8]);
        let mapping = origin_mapping(vec![2], BoundaryPolicy::InBounds);
        let parameter =
            KernelParameter::new(full_type.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap();

        assert_eq!(parameter.r#type().as_ref(), &full_type);
        assert_eq!(parameter.access(), KernelParameterAccess::ReadOnly);
        assert_eq!(parameter.mapping(), &mapping);
        assert_eq!(parameter.referent_type(), &ArrayType::new_static(DataType::I32, [2]));

        assert_eq!(
            KernelParameter::new(full_type, KernelParameterAccess::ReadOnly, scalar_mapping(&[])),
            Err(KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 0, array_rank: 1 })),
        );
    }

    #[test]
    fn test_kernel_parameter_new_masked_tiles() {
        let mapping = origin_mapping(vec![4], BoundaryPolicy::Masked);
        let memory = Memory::Host { pinned: true };
        let tile = ArrayType::new_static(DataType::F32, [4]).with_memory(memory);

        // Even a whole masked window uses a private tile without the full array's layout.
        for extent in [8, 4, 2, 0] {
            let full_type = ArrayType::new_static(DataType::F32, [extent])
                .with_memory(memory)
                .with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])));
            let parameter =
                KernelParameter::new(full_type.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap();
            assert_eq!(parameter.r#type().as_ref(), &full_type);
            assert_eq!(parameter.body_type(), ArrayIrType::Reference(ReferenceType::new(tile.clone())));
        }
    }

    #[test]
    fn test_kernel_parameter_new_rejects_non_physical_elements() {
        for data_type in [DataType::Token, DataType::Zero] {
            let r#type = ArrayType::scalar(data_type);
            assert_eq!(
                KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadOnly, scalar_mapping(&[])),
                Err(KernelError::Type(TypeError::invalid(format!(
                    "kernel parameter type `{type}` must have a physical element data type",
                )))),
            );
        }
    }

    #[test]
    fn test_kernel_parameter_new_rejects_shardings() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let r#type = ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        assert_eq!(
            KernelParameter::new(r#type, KernelParameterAccess::ReadOnly, scalar_mapping(&[])),
            Err(KernelError::Type(TypeError::invalid(
                "kernel parameter type `i32[][sharding={mesh<['x'=2:manual]>, []}]` has a sharding, but a kernel runs \
                 on one device and its call accepts placed inputs",
            ))),
        );
    }

    #[test]
    fn test_kernel_parameter_new_rejects_dynamic_and_oversized_extents() {
        let mapping = origin_mapping(vec![4], BoundaryPolicy::InBounds);
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionVariable::new("extent", DimensionBounds::unbounded()).into()]),
        );

        assert_eq!(
            KernelParameter::new(dynamic, KernelParameterAccess::ReadOnly, mapping.clone()),
            Err(KernelError::Type(TypeError::invalid("kernel windows require a static full array shape"))),
        );

        if let Some(wide) = MAX_DIMENSION_EXTENT.checked_add(1) {
            let oversized = ArrayType::new_static(DataType::F32, [wide]);
            assert_eq!(
                KernelParameter::new(oversized, KernelParameterAccess::ReadOnly, mapping),
                Err(KernelError::Type(
                    DimensionError::ExtentExceedsBackendWidth { value: wide, maximum: MAX_DIMENSION_EXTENT }.into(),
                )),
            );
        }
    }

    #[test]
    fn test_kernel_parameter_new_rejects_invalid_layouts() {
        let invalid_rank = ArrayType::scalar(DataType::F32).with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        assert_eq!(
            KernelParameter::new(invalid_rank, KernelParameterAccess::ReadOnly, scalar_mapping(&[])),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "strided layout rank 1 does not match array rank 0",
            )))),
        );

        let overflowing = ArrayType::new_static(DataType::F32, [3])
            .with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX])));
        assert_eq!(
            KernelParameter::new(
                overflowing.clone(),
                KernelParameterAccess::ReadOnly,
                origin_mapping(vec![1], BoundaryPolicy::InBounds),
            ),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
                "physical storage span for array type `{overflowing}` cannot be represented",
            ))))),
        );
    }

    #[test]
    fn test_kernel_parameter_new_rejects_unrepresentable_storage_sizes() {
        let oversized = ArrayType::new_static(DataType::F32, [MAX_DIMENSION_EXTENT]);
        let error = KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
            "array type `{oversized}` requires more bytes than can be represented",
        ))));

        // A small block cannot make the full array addressable.
        assert_eq!(
            KernelParameter::new(
                oversized,
                KernelParameterAccess::ReadOnly,
                origin_mapping(vec![1], BoundaryPolicy::InBounds),
            ),
            Err(error.clone()),
        );

        // Even an empty full array requires an addressable block in the body.
        assert_eq!(
            KernelParameter::new(
                ArrayType::new_static(DataType::F32, [0]),
                KernelParameterAccess::ReadOnly,
                origin_mapping(vec![MAX_DIMENSION_EXTENT], BoundaryPolicy::InBounds),
            ),
            Err(error),
        );
    }

    #[test]
    fn test_kernel_parameter_new_empty_arrays() {
        let mapping = origin_mapping(vec![4], BoundaryPolicy::InBounds);
        let memory = Memory::Host { pinned: true };
        let empty = ArrayType::new_static(DataType::F32, [0])
            .with_memory(memory)
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])));
        let parameter = KernelParameter::new(empty.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap();

        assert_eq!(parameter.r#type().as_ref(), &empty);
        assert_eq!(
            parameter.body_type(),
            ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4]).with_memory(memory))),
        );
        assert_eq!(
            KernelParameter::new(ArrayType::new_static(DataType::F32, [2]), KernelParameterAccess::ReadOnly, mapping),
            Err(KernelError::Type(TypeError::invalid(
                "reference slice on axis 0 with start 0 and size 4 exceeds input size 2",
            ))),
        );

        // An empty axis leaves the slice bounds on the other axes in force.
        let two_axis_mapping = origin_mapping(vec![4, 4], BoundaryPolicy::InBounds);
        let parameter = KernelParameter::new(
            ArrayType::new_static(DataType::F32, [0, 4]).with_memory(memory),
            KernelParameterAccess::ReadOnly,
            two_axis_mapping.clone(),
        )
        .unwrap();

        assert_eq!(
            parameter.body_type(),
            ArrayIrType::Reference(ReferenceType::new(
                ArrayType::new_static(DataType::F32, [4, 4]).with_memory(memory),
            )),
        );
        assert_eq!(
            KernelParameter::new(
                ArrayType::new_static(DataType::F32, [0, 2]),
                KernelParameterAccess::ReadOnly,
                two_axis_mapping,
            ),
            Err(KernelError::Type(TypeError::invalid(
                "reference slice on axis 1 with start 0 and size 4 exceeds input size 2",
            ))),
        );
    }

    #[test]
    fn test_kernel_parameter_new_zero_extent_blocks() {
        let mapping = origin_mapping(vec![0], BoundaryPolicy::InBounds);
        let memory = Memory::Host { pinned: true };
        let layout = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        let tile = ArrayType::new_static(DataType::F32, [0]).with_memory(memory);
        let empty = tile.clone().with_layout(layout.clone());
        let non_empty = ArrayType::new_static(DataType::F32, [2]).with_memory(memory).with_layout(layout);

        let whole = KernelParameter::new(empty.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap();
        assert_eq!(whole.referent_type(), &empty);

        let partial = KernelParameter::new(non_empty, KernelParameterAccess::ReadOnly, mapping.clone()).unwrap();
        assert_eq!(partial.referent_type(), &tile);

        let masked = KernelParameter::new(
            empty,
            KernelParameterAccess::ReadOnly,
            mapping.with_boundary_policy(BoundaryPolicy::Masked),
        )
        .unwrap();
        assert_eq!(masked.referent_type(), &tile);
    }

    #[test]
    fn test_kernel_parameter_whole_array() {
        let scalar_type = ArrayType::scalar(DataType::I32);
        let scalar_parameter =
            KernelParameter::whole_array(scalar_type.clone(), KernelParameterAccess::WriteOnly).unwrap();
        assert_eq!(scalar_parameter.r#type().as_ref(), &scalar_type);
        assert_eq!(scalar_parameter.access(), KernelParameterAccess::WriteOnly);
        assert_eq!(scalar_parameter.mapping().block_shape(), &[] as &[usize]);
        assert_eq!(scalar_parameter.mapping().evaluate(&[], &[]).unwrap().starts(), &[] as &[usize]);

        let r#type = ArrayType::new_static(DataType::F32, [2, 3]);
        let parameter = KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap();
        assert_eq!(parameter.r#type().as_ref(), &r#type);
        assert_eq!(parameter.mapping().block_shape(), &[2, 3]);
        assert_eq!(parameter.mapping().boundary_policy(), BoundaryPolicy::InBounds);
        assert_eq!(parameter.mapping().evaluate(&[], &[2, 3]).unwrap().starts(), &[0, 0]);
    }

    #[test]
    fn test_kernel_parameter_whole_array_rejects_dynamic_shape() {
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionVariable::new("n", DimensionBounds::unbounded()).into()]),
        );

        assert_eq!(
            KernelParameter::whole_array(dynamic, KernelParameterAccess::ReadOnly),
            Err(KernelError::Type(TypeError::invalid("whole array kernel parameters require a static shape"))),
        );
    }

    #[test]
    fn test_kernel_parameter_decode() {
        let parameter = KernelParameter::new(
            ArrayType::new_static(DataType::I32, [2]),
            KernelParameterAccess::ReadWrite,
            origin_mapping(vec![2], BoundaryPolicy::InBounds),
        )
        .unwrap();

        let mut encoder = SerializationEncoder::new();
        let mut wire = parameter.encode(&mut encoder).unwrap();
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded = KernelParameter::decode(wire.clone(), &decoder).unwrap();
        assert_eq!(decoded.r#type(), parameter.r#type());
        assert_eq!(decoded.access(), parameter.access());
        assert_eq!(decoded.body_type(), parameter.body_type());

        // The mapping remains well-formed on its own, but no longer fits this parameter.
        wire.block_shape[0] = 3;
        assert_eq!(
            KernelParameter::decode(wire, &decoder),
            Err(KernelSerializationError::Kernel(KernelError::Type(TypeError::invalid(
                "reference slice on axis 0 with start 0 and size 3 exceeds input size 2",
            )))),
        );
    }

    #[test]
    fn test_kernel_parameter_with_type() {
        let mapping = origin_mapping(vec![2], BoundaryPolicy::InBounds);
        let original = KernelParameter::new(
            ArrayType::new_static(DataType::I32, [4]),
            KernelParameterAccess::ReadWrite,
            mapping.clone(),
        )
        .unwrap();

        let memory = Memory::Host { pinned: true };
        let updated_type = ArrayType::new_static(DataType::F32, [6]).with_memory(memory);
        let updated = original.clone().with_type(updated_type.clone()).unwrap();
        assert_eq!(updated.r#type().as_ref(), &updated_type);
        assert_eq!(updated.access(), KernelParameterAccess::ReadWrite);
        assert_eq!(updated.mapping(), &mapping);
        assert_eq!(updated.referent_type(), &ArrayType::new_static(DataType::F32, [2]).with_memory(memory));

        assert_eq!(
            original.with_type(ArrayType::scalar(DataType::F32)),
            Err(KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 1, array_rank: 0 })),
        );
    }

    #[test]
    fn test_kernel_parameter_with_access() {
        let original = parameter(KernelParameterAccess::ReadOnly);
        let updated = original.clone().with_access(KernelParameterAccess::WriteOnly);
        assert_eq!(updated.r#type(), original.r#type());
        assert_eq!(updated.access(), KernelParameterAccess::WriteOnly);
        assert_eq!(updated.mapping(), original.mapping());
        assert_eq!(updated.body_type(), original.body_type());
    }

    #[test]
    fn test_kernel_parameter_with_mapping() {
        let layout = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        let full_type = ArrayType::new_static(DataType::F32, [4]).with_layout(layout);
        let in_bounds = origin_mapping(vec![4], BoundaryPolicy::InBounds);
        let masked = origin_mapping(vec![2], BoundaryPolicy::Masked);

        let original = KernelParameter::new(full_type.clone(), KernelParameterAccess::WriteOnly, in_bounds).unwrap();
        assert_eq!(original.referent_type(), &full_type);

        let updated = original.clone().with_mapping(masked.clone()).unwrap();
        assert_eq!(updated.r#type().as_ref(), &full_type);
        assert_eq!(updated.access(), KernelParameterAccess::WriteOnly);
        assert_eq!(updated.mapping(), &masked);
        assert_eq!(updated.referent_type(), &ArrayType::new_static(DataType::F32, [2]));

        assert_eq!(
            original.with_mapping(scalar_mapping(&[])),
            Err(KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 0, array_rank: 1 })),
        );
    }

    #[test]
    fn test_kernel_parameter_access() {
        assert_eq!(parameter(KernelParameterAccess::ReadWrite).access(), KernelParameterAccess::ReadWrite);
    }

    #[test]
    fn test_kernel_parameter_mapping() {
        let mapping = scalar_mapping(&[]);
        let parameter =
            KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, mapping.clone())
                .unwrap();
        assert_eq!(parameter.mapping(), &mapping);
    }

    #[test]
    fn test_kernel_parameter_body_type() {
        assert_eq!(
            parameter(KernelParameterAccess::ReadOnly).body_type(),
            ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32))),
        );
    }

    #[test]
    fn test_kernel_parameter_body_type_preserves_canonical_layout() {
        let memory = Memory::Host { pinned: true };
        let full_type = ArrayType::new_static(DataType::F32, [2, 3])
            .with_memory(memory)
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let whole = KernelParameter::new(
            full_type.clone(),
            KernelParameterAccess::ReadOnly,
            origin_mapping(vec![2, 3], BoundaryPolicy::InBounds),
        )
        .unwrap();

        assert_eq!(whole.body_type(), ArrayIrType::Reference(ReferenceType::new(full_type.clone())));

        let partial = KernelParameter::new(
            full_type,
            KernelParameterAccess::ReadOnly,
            origin_mapping(vec![1, 3], BoundaryPolicy::InBounds),
        )
        .unwrap();

        assert_eq!(
            partial.body_type(),
            ArrayIrType::Reference(ReferenceType::new(
                ArrayType::new_static(DataType::F32, [1, 3]).with_memory(memory),
            )),
        );
    }

    #[test]
    fn test_kernel_parameter_referent_type() {
        let scalar = parameter(KernelParameterAccess::ReadOnly);
        assert_eq!(scalar.referent_type(), &ArrayType::scalar(DataType::I32));

        let masked = KernelParameter::new(
            ArrayType::new_static(DataType::F32, [2]),
            KernelParameterAccess::WriteOnly,
            origin_mapping(vec![4], BoundaryPolicy::Masked),
        )
        .unwrap();

        assert_eq!(masked.referent_type(), &ArrayType::new_static(DataType::F32, [4]));
        assert_eq!(masked.body_type(), ArrayIrType::Reference(ReferenceType::new(masked.referent_type().clone())));
    }

    #[test]
    fn test_kernel_parameter_encode_key() {
        let full_type = ArrayType::new_static(DataType::I32, [4]);
        let mapping = origin_mapping(vec![2], BoundaryPolicy::InBounds);
        let parameter = KernelParameter::new(full_type, KernelParameterAccess::ReadOnly, mapping.clone()).unwrap();
        let key = parameter.encode_key(&mut SemanticKeyEncoder::new()).unwrap();

        // A fresh program identity does not change the semantic key.
        let same = parameter.clone().with_mapping(origin_mapping(vec![2], BoundaryPolicy::InBounds)).unwrap();
        assert_eq!(same.encode_key(&mut SemanticKeyEncoder::new()).unwrap(), key);

        let smaller = parameter.clone().with_mapping(mapping.clone().with_block_shape(vec![1]).unwrap()).unwrap();
        let masked = parameter.with_mapping(mapping.with_boundary_policy(BoundaryPolicy::Masked)).unwrap();
        assert_ne!(smaller.encode_key(&mut SemanticKeyEncoder::new()).unwrap(), key);
        assert_ne!(masked.encode_key(&mut SemanticKeyEncoder::new()).unwrap(), key);
    }

    #[test]
    fn test_kernel_parameter_type() {
        let full_type = ArrayType::new_static(DataType::I32, [4]);
        let parameter = KernelParameter::new(
            full_type.clone(),
            KernelParameterAccess::ReadOnly,
            origin_mapping(vec![2], BoundaryPolicy::InBounds),
        )
        .unwrap();

        assert_eq!(parameter.r#type(), Cow::Borrowed(&full_type));
    }

    #[test]
    fn test_kernel_call_operation_debug_equality_and_hash() {
        let operation = copy_definition().operation().clone();
        let same_operation = KernelCallOperation::new(Grid::empty(), operation.parameters().to_vec()).unwrap();
        let empty = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();

        assert_eq!(operation.clone(), same_operation);
        assert_ne!(operation, empty);
        assert_eq!(
            format!("{operation:?}"),
            format!(
                "KernelCallOperation {{ grid: {:?}, parameters: {:?}, coordinate_types: {:?}, prefetch_types: {:?} }}",
                operation.grid(),
                operation.parameters(),
                operation.coordinate_types(),
                operation.prefetch_types(),
            ),
        );

        // `BlockMapping` hashes the immutable region content identity even when `ArrayIrValue` can hold a reference.
        #[allow(clippy::mutable_key_type)]
        let calls = HashMap::from([(operation, "copy")]);
        assert_eq!(calls.get(&same_operation), Some(&"copy"));
        assert_eq!(calls.get(&empty), None);
    }

    #[test]
    fn test_kernel_call_operation_new() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![parameter(KernelParameterAccess::ReadOnly), parameter(KernelParameterAccess::WriteOnly)],
        )
        .unwrap();

        assert_eq!(
            operation.to_string(),
            indoc! {"
                kernel_call [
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
                ]"},
        );

        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        assert_eq!(
            KernelCallOperation::new(grid, vec![parameter(KernelParameterAccess::ReadOnly)]),
            Err(KernelError::MappingInputCount { parameter: 0, expected: 1, actual: 0 }),
        );
    }

    #[test]
    fn test_kernel_call_operation_new_coordinate_bounds() {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let bounds = DimensionBounds::non_negative(Some(2)).unwrap();
        let coordinate = DimensionType::new("coordinate", bounds);
        let input = scalar_parameter(&[coordinate], KernelParameterAccess::ReadOnly);
        let call = KernelCallOperation::new(grid.clone(), vec![input]).unwrap();
        assert_eq!(call.coordinate_types()[0].bounds(), bounds);

        // A positive lower bound excludes zero on every non-empty grid. An empty grid binds no coordinates.
        let positive = DimensionBounds::positive(Some(3)).unwrap();
        let input = scalar_parameter(&[DimensionType::new("positive", positive)], KernelParameterAccess::ReadOnly);
        let empty = Grid::new(vec![GridAxis::parallel(0)]).unwrap();
        let call = KernelCallOperation::new(empty, vec![input.clone()]).unwrap();

        assert_eq!(call.coordinate_types()[0].bounds(), DimensionBounds::non_negative(Some(1)).unwrap());
        assert_eq!(
            KernelCallOperation::new(grid, vec![input]),
            Err(KernelError::MappingInputBounds { parameter: 0, input: 0, expected: bounds, actual: positive }),
        );

        // A dynamic axis can reach its largest admitted extent, one below its exclusive upper bound.
        let extent = DimensionVariable::new("n", DimensionBounds::non_negative(Some(3)).unwrap());
        let grid = Grid::new(vec![GridAxis::parallel(extent)]).unwrap();
        let narrow = DimensionBounds::non_negative(Some(1)).unwrap();
        let input = scalar_parameter(&[DimensionType::new("narrow", narrow)], KernelParameterAccess::ReadOnly);

        assert_eq!(
            KernelCallOperation::new(grid, vec![input]),
            Err(KernelError::MappingInputBounds { parameter: 0, input: 0, expected: bounds, actual: narrow }),
        );
    }

    #[test]
    fn test_kernel_call_operation_new_shared_coordinates() {
        let coordinate = DimensionType::new("coordinate", DimensionBounds::unbounded());
        let input = scalar_parameter(&[coordinate.clone(), coordinate.clone()], KernelParameterAccess::ReadOnly);

        // The coordinates can never differ on a singleton grid or on an empty one.
        let singleton = Grid::new(vec![GridAxis::parallel(1); 2]).unwrap();
        let empty = Grid::new(vec![GridAxis::parallel(0), GridAxis::parallel(2)]).unwrap();
        assert_eq!(
            KernelCallOperation::new(singleton, vec![input.clone()]).unwrap().grid().static_extents(),
            Some(vec![1, 1]),
        );
        assert_eq!(
            KernelCallOperation::new(empty, vec![input.clone()]).unwrap().grid().static_extents(),
            Some(vec![0, 2]),
        );

        // Either axis may vary. A later conflict must name the first occurrence of the shared identity.
        for extents in [[1, 2], [2, 1], [2, 2]] {
            let grid = Grid::new(extents.map(GridAxis::parallel).to_vec()).unwrap();
            assert_eq!(
                KernelCallOperation::new(grid, vec![input.clone()]),
                Err(KernelError::MappingInputIdentity { parameter: 0, first_input: 0, second_input: 1 }),
            );
        }

        let grid = Grid::new(vec![GridAxis::parallel(1), GridAxis::parallel(1), GridAxis::parallel(2)]).unwrap();
        let input =
            scalar_parameter(&[coordinate.clone(), coordinate.clone(), coordinate], KernelParameterAccess::ReadOnly);
        assert_eq!(
            KernelCallOperation::new(grid, vec![input]),
            Err(KernelError::MappingInputIdentity { parameter: 0, first_input: 0, second_input: 2 }),
        );
    }

    #[test]
    fn test_kernel_call_operation_new_with_prefetch() {
        let definition = prefetch_definition();
        assert_eq!(
            definition.operation().input_types(),
            vec![ArrayType::new_static(DataType::I32, vec![8]).into(), ArrayType::scalar(DataType::I32).into()],
        );
        assert_eq!(
            definition.operation().body_input_types(),
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, vec![2]))),
                ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32))),
                ArrayIrType::Dimension(definition.operation().coordinate_types()[0].clone()),
                ArrayType::scalar(DataType::I32).into(),
            ],
        );

        let invalid = ArrayType::new_static(DataType::I32, vec![1]);
        assert_eq!(
            KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], vec![invalid.clone()]).unwrap_err(),
            KernelError::Type(TypeError::invalid(format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` input must be a rank-0 integer array but has type \
                 `{invalid}`",
            ))),
        );

        let invalid_layout = ArrayType::scalar(DataType::I32).with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        assert_eq!(
            KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], vec![invalid_layout]).unwrap_err(),
            KernelError::Type(TypeError::invalid("strided layout rank 1 does not match array rank 0")),
        );
    }

    #[test]
    fn test_kernel_call_operation_new_with_prefetch_rejects_shardings() {
        // A scalar prefetched input is physical, like every parameter.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        assert_eq!(
            KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], vec![scalar]),
            Err(KernelError::Type(TypeError::invalid(
                "scalar prefetch type `i32[][sharding={mesh<['x'=2:manual]>, []}]` has a sharding, but a kernel runs \
                 on one device and its call accepts placed inputs",
            ))),
        );
    }

    #[test]
    fn test_kernel_call_operation_new_with_prefetch_rejects_shared_coordinate() {
        // Binding a constant cannot preserve its equality with a coordinate, even on an empty grid.
        let coordinate = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(1)).unwrap());
        let input = scalar_parameter(&[coordinate.clone(), coordinate], KernelParameterAccess::ReadOnly);
        for extent in [0, 1] {
            let grid = Grid::new(vec![GridAxis::parallel(extent)]).unwrap();
            assert_eq!(
                KernelCallOperation::new_with_prefetch(
                    grid,
                    vec![input.clone()],
                    vec![ArrayType::scalar(DataType::I32)],
                ),
                Err(KernelError::MappingInputIdentity { parameter: 0, first_input: 0, second_input: 1 }),
            );
        }
    }

    #[test]
    fn test_kernel_call_operation_from_parts() {
        let operation = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        assert_eq!(KernelCallOperation::from_parts(Grid::empty(), vec![], vec![], vec![]), Ok(operation));

        let coordinate = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(1)).unwrap());
        assert_eq!(
            KernelCallOperation::from_parts(Grid::empty(), vec![], vec![coordinate], vec![]),
            Err(KernelError::Type(TypeError::invalid("kernel coordinate type count differs from the grid rank"))),
        );

        // Static dimension types without nominal identities are rejected.
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let static_coordinate = DimensionValue::constant(0).unwrap().r#type().into_owned();
        assert_eq!(
            KernelCallOperation::from_parts(grid.clone(), vec![], vec![static_coordinate.clone()], vec![]),
            Err(KernelError::Type(TypeError::invalid(format!(
                "kernel coordinate 0 type `{static_coordinate}` must carry a nominal dimension identity",
            )))),
        );

        // Coordinate bounds must be finite, fit `MAX_DIMENSION_EXTENT`, and admit the full grid coordinate envelope.
        let upper = MAX_DIMENSION_EXTENT.saturating_add(1);
        let widest = DimensionType::new("widest", DimensionBounds::non_negative(Some(upper)).unwrap());
        assert_eq!(
            KernelCallOperation::from_parts(grid.clone(), vec![], vec![widest.clone()], vec![])
                .map(|operation| operation.coordinate_types().to_vec()),
            Ok(vec![widest]),
        );

        for invalid_bounds in [
            DimensionBounds::unbounded(),
            DimensionBounds::non_negative(Some(1)).unwrap(),
            DimensionBounds::positive(Some(4)).unwrap(),
        ] {
            let bad_coordinate = DimensionType::new("coordinate", invalid_bounds);
            assert_eq!(
                KernelCallOperation::from_parts(grid.clone(), vec![], vec![bad_coordinate], vec![]),
                Err(KernelError::Type(TypeError::invalid("kernel coordinate 0 bounds do not admit the grid"))),
            );
        }

        if let Some(overflow_upper) = MAX_DIMENSION_EXTENT.checked_add(2) {
            let oversized_coordinate =
                DimensionType::new("coordinate", DimensionBounds::non_negative(Some(overflow_upper)).unwrap());
            assert_eq!(
                KernelCallOperation::from_parts(grid, vec![], vec![oversized_coordinate], vec![]),
                Err(KernelError::Type(TypeError::invalid("kernel coordinate 0 bounds do not admit the grid"))),
            );
        }
    }

    #[test]
    fn test_kernel_call_operation_from_parts_rejects_repeated_identities() {
        let shared = DimensionType::new("shared", DimensionBounds::non_negative(Some(4)).unwrap());
        let two_axis_grid = Grid::new(vec![GridAxis::parallel(2); 2]).unwrap();
        assert_eq!(
            KernelCallOperation::from_parts(two_axis_grid, vec![], vec![shared.clone(), shared], vec![]),
            Err(KernelError::Type(TypeError::invalid("kernel coordinate 1 repeats an earlier coordinate identity"))),
        );

        let extent = DimensionVariable::new("extent", DimensionBounds::non_negative(Some(4)).unwrap());
        let dynamic_grid = Grid::new(vec![GridAxis::parallel(extent.clone())]).unwrap();
        assert_eq!(
            KernelCallOperation::from_parts(dynamic_grid, vec![], vec![extent.into()], vec![]),
            Err(KernelError::Type(TypeError::invalid("kernel coordinate 0 repeats a dynamic grid extent identity"))),
        );

        let prefetch = prefetch_definition();
        let call = prefetch.operation();
        let ArrayIrType::Dimension(prefetch_input) = &call.parameters()[0].mapping().program().input_types()[1] else {
            unreachable!()
        };

        assert_eq!(
            KernelCallOperation::from_parts(
                call.grid().clone(),
                call.parameters().to_vec(),
                vec![prefetch_input.clone()],
                call.prefetch_types().to_vec(),
            ),
            Err(KernelError::Type(TypeError::invalid(
                "kernel coordinate 0 repeats a scalar prefetch mapping input identity",
            ))),
        );
    }

    #[test]
    fn test_kernel_call_operation_decode() {
        let operation = masked_call("rows", "row_axis", "row", KernelParameterAccess::ReadWrite);
        let mut encoder = SerializationEncoder::new();
        let wire = operation.encode(&mut encoder).unwrap();
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded = KernelCallOperation::decode(wire.clone(), &decoder).unwrap();

        assert_eq!(decoded.to_string(), operation.to_string());
        assert_eq!(decoded.grid().axes()[0].name(), Some("row_axis"));
        assert_eq!(decoded.grid().axes()[0].extent().variable().unwrap().name(), "rows");
        assert_ne!(decoded.grid().axes()[0].extent(), operation.grid().axes()[0].extent());
        assert_eq!(decoded.input_types(), operation.input_types());
        assert_eq!(decoded.output_types(), operation.output_types());
        assert_eq!(decoded.prefetch_types(), operation.prefetch_types());

        // Decoding enforces the record count budget, variable table bounds, and `from_parts` invariants.
        let exhausted = SerializationDecoder::new(Vec::new());
        exhausted.reserve_records(MAXIMUM_SERIALIZED_RECORDS).unwrap();
        assert_eq!(
            KernelCallOperation::decode(wire.clone(), &exhausted),
            Err(KernelSerializationError::Invalid {
                message: format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"),
            }),
        );
        assert_eq!(
            KernelCallOperation::decode(wire.clone(), &SerializationDecoder::new(Vec::new())),
            Err(KernelSerializationError::Invalid { message: "dimension identity 0 is out of bounds".to_owned() }),
        );

        let mut malformed = wire;
        malformed.coordinates.clear();
        assert_eq!(
            KernelCallOperation::decode(malformed, &decoder),
            Err(KernelSerializationError::Kernel(KernelError::Type(TypeError::invalid(
                "kernel coordinate type count differs from the grid rank",
            )))),
        );
    }

    #[test]
    fn test_kernel_call_operation_grid() {
        let grid = Grid::new(vec![GridAxis::parallel(4), GridAxis::sequential(2)]).unwrap();
        let call = KernelCallOperation::new(grid.clone(), vec![]).unwrap();
        assert_eq!(call.grid(), &grid);
    }

    #[test]
    fn test_kernel_call_operation_parameters() {
        let parameters = vec![parameter(KernelParameterAccess::ReadOnly), parameter(KernelParameterAccess::WriteOnly)];
        let call = KernelCallOperation::new(Grid::empty(), parameters.clone()).unwrap();
        assert_eq!(call.parameters(), parameters);
    }

    #[test]
    fn test_kernel_call_operation_parameter_input_types() {
        assert_eq!(
            mixed_call().parameter_input_types().collect::<Vec<_>>(),
            vec![
                &ArrayType::new_static(DataType::I32, [2]),
                &ArrayType::scalar(DataType::F64),
                &ArrayType::new_static(DataType::F32, [3]),
            ],
        );
    }

    #[test]
    fn test_kernel_call_operation_parameter_output_types() {
        assert_eq!(
            mixed_call().parameter_output_types().collect::<Vec<_>>(),
            vec![
                &ArrayType::scalar(DataType::F32),
                &ArrayType::new_static(DataType::I32, [2]),
                &ArrayType::new_static(DataType::F32, [3]),
            ],
        );
    }

    #[test]
    fn test_kernel_call_operation_coordinate_types() {
        let grid = Grid::new(vec![GridAxis::parallel(4), GridAxis::parallel(0)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let coordinates = call.coordinate_types();
        assert_eq!(
            coordinates.iter().map(DimensionType::bounds).collect::<Vec<_>>(),
            vec![DimensionBounds::non_negative(Some(4)).unwrap(), DimensionBounds::non_negative(Some(1)).unwrap()],
        );
        assert_ne!(coordinates[0].variable().unwrap(), coordinates[1].variable().unwrap());
    }

    #[test]
    fn test_kernel_call_operation_prefetch_types() {
        assert_eq!(
            mixed_call().prefetch_types(),
            &[ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I64)],
        );
    }

    #[test]
    fn test_kernel_call_operation_body_input_types() {
        let call = mixed_call();
        assert_eq!(
            call.body_input_types(),
            vec![
                ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32))),
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [2]))),
                ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F64))),
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [3]))),
                ArrayIrType::Dimension(call.coordinate_types()[0].clone()),
                ArrayIrType::Array(ArrayType::scalar(DataType::I32)),
                ArrayIrType::Array(ArrayType::scalar(DataType::I64)),
            ],
        );
    }

    #[test]
    fn test_kernel_call_operation_input_types() {
        assert_eq!(
            mixed_call().input_types(),
            vec![
                ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2])),
                ArrayIrType::Array(ArrayType::scalar(DataType::F64)),
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [3])),
                ArrayIrType::Array(ArrayType::scalar(DataType::I32)),
                ArrayIrType::Array(ArrayType::scalar(DataType::I64)),
            ],
        );
    }

    #[test]
    fn test_kernel_call_operation_output_types() {
        assert_eq!(
            mixed_call().output_types(),
            vec![
                ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
                ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2])),
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [3])),
            ],
        );
    }

    #[test]
    fn test_kernel_call_operation_output_types_for() {
        // The call has a read-only, a write-only, and a read-write `i32` scalar parameter, in this order, so it takes
        // two inputs and returns the write-only output followed by the read-write output.
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                parameter(KernelParameterAccess::ReadOnly),
                parameter(KernelParameterAccess::WriteOnly),
                parameter(KernelParameterAccess::ReadWrite),
            ],
        )
        .unwrap();

        let scalar = ArrayType::scalar(DataType::I32);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 0);
        let replicated = ArrayIrType::Array(scalar.clone().with_sharding(sharding.clone()).unwrap());
        let varying = sharding.with_varying_manual_axes(["x"]).unwrap();
        let varying = ArrayIrType::Array(scalar.clone().with_sharding(varying).unwrap());

        // Inputs without a sharding give the declared output types.
        let unplaced = ArrayIrType::Array(scalar);
        assert_eq!(operation.output_types_for(&[unplaced.clone(), unplaced.clone()]), Ok(operation.output_types()));

        // The output of the read-write parameter is the storage of its input and has the type of that input, placement
        // included. A placement alone does not reach the write-only output.
        assert_eq!(
            operation.output_types_for(&[unplaced.clone(), replicated.clone()]),
            Ok(vec![unplaced.clone(), replicated.clone()]),
        );
        assert_eq!(operation.output_types_for(&[replicated.clone(), unplaced.clone()]), Ok(operation.output_types()));

        // Every output varies along the manual axes along which an input varies. The write-only output is replicated on
        // the mesh of the inputs, and the read-write input must already vary, since its storage receives the output.
        assert_eq!(
            operation.output_types_for(&[varying.clone(), varying.clone()]),
            Ok(vec![varying.clone(), varying.clone()]),
        );
        assert_eq!(
            operation.output_types_for(&[unplaced.clone(), varying.clone()]),
            Ok(vec![varying.clone(), varying.clone()]),
        );

        for input in [unplaced, replicated] {
            assert_eq!(
                operation.output_types_for(&[varying.clone(), input.clone()]),
                Err(TypeError::invalid(format!(
                    "`{KERNEL_CALL_OPERATION_NAME}` read-write parameter 2 receives `{input}`, which does not vary \
                     along manual axis `x` like another input, so its output could not hold a value that differs on \
                     each device",
                ))),
            );
        }
    }

    #[test]
    fn test_kernel_call_operation_output_types_for_rejects_mismatched_inputs() {
        let definition = copy_definition();
        let operation = definition.operation();
        let scalar = ArrayType::scalar(DataType::I32);
        let mismatch = TypeError::invalid(format!(
            "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
        ));
        assert_eq!(operation.output_types_for(&[]), Err(mismatch.clone()));

        for input in [
            ArrayIrType::Dimension(DimensionType::new("dim", DimensionBounds::unbounded())),
            ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
            ArrayIrType::Array(ArrayType::new_static(DataType::I32, [1])),
            ArrayIrType::Array(scalar.clone().with_memory(Memory::Host { pinned: true })),
            ArrayIrType::Array(scalar.with_layout(Layout::Tiled(TiledLayout::new(vec![], vec![])))),
        ] {
            assert_eq!(operation.output_types_for(&[input]), Err(mismatch.clone()));
        }
    }

    #[test]
    fn test_kernel_call_operation_output_types_for_rejects_reductions_and_incompatible_meshes() {
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadOnly); 2]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let unplaced = ArrayIrType::Array(scalar.clone());
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh, 0);
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let reduced = replicated.clone().with_reduced_axes(["x"]).unwrap();
        let unreduced = ArrayIrType::Array(scalar.clone().with_sharding(unreduced).unwrap());
        let reduced = ArrayIrType::Array(scalar.clone().with_sharding(reduced).unwrap());

        assert_eq!(
            operation.output_types_for(&[unreduced, unplaced.clone()]),
            Err(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input type \
                 `i32[][sharding={{mesh<['x'=2:manual]>, [], unreduced={{'x'}}}}]` carries a pending reduction",
            ))),
        );
        assert_eq!(
            operation.output_types_for(&[reduced, unplaced]),
            Err(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input type \
                 `i32[][sharding={{mesh<['x'=2:manual]>, [], reduced={{'x'}}}}]` carries a pending reduction",
            ))),
        );

        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let first = ArrayIrType::Array(scalar.clone().with_sharding(replicated).unwrap());
        let second = ArrayIrType::Array(scalar.with_sharding(Sharding::replicated(other_mesh, 0)).unwrap());
        assert_eq!(
            operation.output_types_for(&[first, second]),
            Err(TypeError::invalid(format!("`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh"))),
        );
    }

    #[test]
    fn test_kernel_call_operation_output_types_for_shard_layout() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let laid_out_vector =
            ArrayType::new_static(DataType::I32, [4]).with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        let laid_out_call = KernelCallOperation::new(
            Grid::empty(),
            vec![KernelParameter::whole_array(laid_out_vector.clone(), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();

        let sharded_vector = laid_out_vector
            .with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();
        assert_eq!(
            laid_out_call.output_types_for(&[ArrayIrType::Array(sharded_vector.clone())]),
            Ok(vec![ArrayIrType::Array(sharded_vector)]),
        );

        let vector_call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let rank_mismatched_input = ArrayType::scalar(DataType::I32)
            .with_sharding(Sharding::replicated(mesh, 0))
            .unwrap()
            .with_shape([4]);
        assert_eq!(
            vector_call.output_types_for(&[ArrayIrType::Array(rank_mismatched_input)]),
            Err(TypeError::from(ShardingError::ShardingRankMismatch { sharding_rank: 0, array_rank: 1 })),
        );
    }

    #[test]
    fn test_kernel_call_operation_parameter_slots() {
        assert_eq!(
            mixed_call().parameter_slots().collect::<Vec<_>>(),
            vec![(None, Some(0)), (Some(0), Some(1)), (Some(1), None), (Some(2), Some(2))],
        );
    }

    #[test]
    fn test_kernel_call_operation_aliases() {
        // Each pair names the output first, then the input whose storage it may reuse.
        assert_eq!(mixed_call().aliases(), vec![(1, 0), (2, 2)]);
        assert!(copy_definition().operation().aliases().is_empty());
    }

    #[test]
    fn test_kernel_call_operation_boundary_contract() {
        assert_eq!(
            mixed_call().boundary_contract(),
            KernelBoundaryContract::new(vec![
                Some(KernelParameterAccess::WriteOnly),
                Some(KernelParameterAccess::ReadWrite),
                Some(KernelParameterAccess::ReadOnly),
                Some(KernelParameterAccess::ReadWrite),
                None,
                None,
                None,
            ]),
        );
    }

    #[test]
    fn test_kernel_call_operation_specialize_grid() {
        let definition = dynamic_definition("count", 4, true);
        let operation = definition.operation();
        let specialized = operation.specialize_grid(&[2, 2]).unwrap();

        assert_eq!(specialized.body_input_types(), operation.body_input_types());
        assert_eq!(specialized.coordinate_types(), operation.coordinate_types());
        assert_eq!(specialized.grid().axes()[0].extent(), &Dimension::Static(2));
        assert_eq!(operation.grid().axes()[0].extent().variable().map(DimensionVariable::name), Some("count"));
        assert_eq!(operation.grid().axes()[0].extent().bounds(), DimensionBounds::non_negative(Some(4)).unwrap());
        assert_eq!(
            operation.specialize_grid(&[2, 3]).unwrap_err(),
            KernelError::Grid(GridError::Dimension(DimensionError::InputDimensionMismatch {
                dimension: "count".to_owned(),
                expected: 2,
                actual: 3,
            })),
        );
    }

    #[test]
    fn test_kernel_call_operation_specialize_prefetch() {
        let definition = prefetch_definition();
        let specialized = definition.operation().specialize_prefetch(&[Array::scalar(2i32).unwrap()]).unwrap();
        assert_eq!(specialized.prefetch_types(), &[] as &[ArrayType]);
        assert_eq!(specialized.coordinate_types(), definition.operation().coordinate_types());
        assert_eq!(specialized.input_types(), vec![ArrayType::new_static(DataType::I32, vec![8]).into()]);
        assert_eq!(
            specialized.parameters()[0]
                .mapping()
                .evaluate(&[DimensionValue::constant(0).unwrap()], &[8])
                .unwrap()
                .starts(),
            &[2],
        );
    }

    #[test]
    fn test_kernel_call_operation_specialize_prefetch_checks_values() {
        let definition = prefetch_definition();
        let operation = definition.operation();
        assert_eq!(
            operation.specialize_prefetch(&[]).unwrap_err(),
            KernelError::Type(TypeError::invalid("kernel scalar prefetch value count must be 1 but is 0")),
        );
        assert_eq!(
            operation.specialize_prefetch(&[Array::scalar(1i64).unwrap()]).unwrap_err(),
            KernelError::Type(TypeError::invalid(
                "kernel scalar prefetch 0 expected type `i32[]` but received `i64[]`",
            )),
        );

        let ArrayIrType::Dimension(offset) = &operation.parameters()[0].mapping().program().input_types()[1] else {
            unreachable!()
        };
        for value in [-1i32, 8] {
            let array = Array::scalar(value).unwrap();
            let expected = array.to_dimension(offset.variable().unwrap().clone()).unwrap_err();
            assert_eq!(operation.specialize_prefetch(&[array]).unwrap_err(), KernelError::Program(expected));
        }

        assert_eq!(
            operation.specialize_prefetch(&[Array::scalar(0i32).unwrap()]).unwrap().prefetch_types(),
            &[] as &[ArrayType],
        );

        // Calls without parameters still validate every scalar prefetch value as a dimension.
        let empty_signed =
            KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], vec![ArrayType::scalar(DataType::I32)])
                .unwrap();
        let negative = Array::scalar(-5i32).unwrap();
        let expected = negative
            .to_dimension(DimensionVariable::new("prefetch_0", DimensionBounds::unbounded()))
            .unwrap_err();

        assert_eq!(empty_signed.specialize_prefetch(&[negative]).unwrap_err(), KernelError::Program(expected));
        assert_eq!(
            empty_signed.specialize_prefetch(&[Array::scalar(3i32).unwrap()]).unwrap().prefetch_types(),
            &[] as &[ArrayType],
        );

        let empty_unsigned =
            KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], vec![ArrayType::scalar(DataType::U64)])
                .unwrap();
        let overflow = Array::scalar(u64::MAX).unwrap();
        let expected = overflow
            .to_dimension(DimensionVariable::new("prefetch_0", DimensionBounds::unbounded()))
            .unwrap_err();

        assert_eq!(empty_unsigned.specialize_prefetch(&[overflow]).unwrap_err(), KernelError::Program(expected));
    }

    #[test]
    fn test_kernel_call_operation_specialize_prefetch_grid() {
        let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let rows = DimensionVariable::new("rows", bounds);
        let columns = DimensionVariable::new("columns", bounds);
        let grid = Grid::new(vec![
            GridAxis::parallel(2),
            GridAxis::parallel(rows.clone()),
            GridAxis::sequential(rows).with_prefetch(0),
            GridAxis::parallel(columns.clone()),
        ])
        .unwrap();
        let call =
            KernelCallOperation::new_with_prefetch(grid, vec![], vec![ArrayType::scalar(DataType::I32)]).unwrap();
        let bind = |call: &KernelCallOperation, rows: i32| call.specialize_prefetch(&[Array::scalar(rows).unwrap()]);

        // One scalar binds both occurrences of the same extent. The independent axis remains symbolic.
        let partial = bind(&call, 0).unwrap();
        assert_eq!(partial.grid().axes()[3], GridAxis::parallel(columns));
        assert_eq!(partial.grid().axes()[2], GridAxis::sequential(0));
        assert_eq!(partial.grid().axes()[1], GridAxis::parallel(0));
        assert_eq!(partial.coordinate_types(), call.coordinate_types());
        assert!(partial.prefetch_types().is_empty());

        // Either specialization order enforces the same equality.
        let extents = [2, 0, 0, 1];
        let explicit = call.specialize_grid(&extents).unwrap();
        assert_eq!(bind(&explicit, 0).unwrap(), partial.specialize_grid(&extents).unwrap());
        assert_eq!(
            bind(&explicit, 1),
            Err(KernelError::Grid(GridError::ExtentMismatch { axis: 2, expected: 0, actual: 1 })),
        );
        assert_eq!(
            bind(&call, 4),
            Err(KernelError::Grid(GridError::Dimension(DimensionError::BindingOutOfBounds {
                variable: "rows".to_owned(),
                value: 4,
                bounds,
            }))),
        );
    }

    #[test]
    fn test_kernel_call_operation_specialize_prefetch_grid_shared_identity() {
        let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid = Grid::new(vec![
            GridAxis::parallel(count.clone()).with_prefetch(1),
            GridAxis::parallel(count).with_prefetch(0),
        ])
        .unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::new_with_prefetch(grid, vec![], vec![scalar; 2]).unwrap();
        assert_eq!(
            call.specialize_prefetch(&[Array::scalar(2i32).unwrap(), Array::scalar(1i32).unwrap()]),
            Err(KernelError::Grid(GridError::Dimension(DimensionError::InputDimensionMismatch {
                dimension: "count".to_owned(),
                expected: 1,
                actual: 2,
            }))),
        );
    }

    #[test]
    fn test_kernel_call_operation_specialize_prefetch_shared_identity() {
        // A mapping may share an identity between two prefetch slots if both bind the same value.
        let offset = DimensionType::new("offset", DimensionBounds::unbounded());
        let input = scalar_parameter(&[offset.clone(), offset], KernelParameterAccess::ReadOnly);
        let call = KernelCallOperation::new_with_prefetch(
            Grid::empty(),
            vec![input],
            vec![ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I64)],
        )
        .unwrap();

        let one = Array::scalar(1i32).unwrap();
        let specialized = call.specialize_prefetch(&[one.clone(), Array::scalar(1i64).unwrap()]).unwrap();
        assert_eq!(specialized.input_types(), vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))]);
        assert_eq!(
            call.specialize_prefetch(&[one, Array::scalar(2i64).unwrap()]),
            Err(KernelError::Mapping(BlockMappingError::Program(ProgramError::Type(TypeError::from(
                DimensionError::InputDimensionMismatch { dimension: "offset".to_owned(), expected: 1, actual: 2 },
            ))))),
        );
    }

    #[test]
    fn test_kernel_call_operation_encode() {
        let operation = masked_call("rows", "row_axis", "row", KernelParameterAccess::ReadWrite);
        let mut encoder = SerializationEncoder::new();
        let wire = operation.encode(&mut encoder).unwrap();

        assert_eq!(
            serde_json::to_value(&wire.grid).unwrap(),
            serde_json::json!([{ "extent": { "Dynamic": 0 }, "name": "row_axis", "execution": "Parallel" }]),
        );
        assert_eq!(wire.parameters.len(), 1);
        assert_eq!(wire.parameters[0].access, KernelParameterAccess::ReadWrite);
        assert_eq!(wire.parameters[0].block_shape, vec![2]);
        assert_eq!(wire.parameters[0].boundary_policy, BoundaryPolicy::Masked);
        assert_eq!(wire.coordinates, vec![SerializedDimension::Dynamic(3)]);
        assert_eq!(wire.prefetch.len(), 1);
        assert_eq!(
            encoder.variables(),
            &[
                SerializedDimensionVariable::new("rows", 0, Some(4)),
                SerializedDimensionVariable::new("row", 0, Some(3)),
                SerializedDimensionVariable::new("offset", 0, Some(7)),
                SerializedDimensionVariable::new("program_0", 0, Some(3)),
            ],
        );

        let mut exhausted = SerializationEncoder::new();
        exhausted.reserve_records(MAXIMUM_SERIALIZED_RECORDS).unwrap();
        assert_eq!(
            operation.encode(&mut exhausted),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
    }

    #[test]
    fn test_kernel_call_operation_encode_key() {
        // Semantic keys strip nominal variable names and grid axis names while preserving semantic structure.
        let operation = masked_call("rows", "row_axis", "row", KernelParameterAccess::ReadOnly);
        let renamed = masked_call("other_rows", "other_axis", "other_row", KernelParameterAccess::ReadOnly);
        let mut encoder = SemanticKeyEncoder::new();
        let key = operation.encode_key(&mut encoder).unwrap();
        let mut renamed_encoder = SemanticKeyEncoder::new();
        assert_eq!(renamed.encode_key(&mut renamed_encoder).unwrap(), key);
        assert_eq!(renamed_encoder.into_variables(), encoder.into_variables());

        let different_access = masked_call("rows", "row_axis", "row", KernelParameterAccess::ReadWrite);
        assert_ne!(different_access.encode_key(&mut SemanticKeyEncoder::new()).unwrap(), key);
    }

    #[test]
    fn test_kernel_call_operation_name() {
        assert_eq!(copy_definition().operation().name(), KERNEL_CALL_OPERATION_NAME);
    }

    #[test]
    fn test_kernel_call_operation_region_slots() {
        assert_eq!(copy_definition().operation().region_slots(), &[RegionSlot::computation("body")]);
    }

    #[test]
    fn test_kernel_call_operation_type_inference() {
        let definition = copy_definition();
        let operation = definition.operation();
        assert_eq!(
            operation.infer_output_types(&operation.input_types(), std::slice::from_ref(definition.body().interface())),
            Ok(operation.output_types()),
        );
        assert_eq!(
            operation.infer_output_types(&operation.input_types(), &[]),
            Err(TypeError::invalid(format!("`{KERNEL_CALL_OPERATION_NAME}` requires exactly one body region"))),
        );
        assert_eq!(
            operation.infer_output_types(&[], std::slice::from_ref(definition.body().interface())),
            Err(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
            ))),
        );

        let empty_inputs = RegionInterface::new(vec![], vec![], EffectClasses::NONE);
        assert_eq!(
            operation.infer_output_types(&operation.input_types(), &[empty_inputs]),
            Err(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` body input types do not match its logical block references and \
                 coordinates",
            ))),
        );

        let non_empty_outputs = RegionInterface::new(
            operation.body_input_types(),
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))],
            EffectClasses::NONE,
        );

        assert_eq!(
            operation.infer_output_types(&operation.input_types(), &[non_empty_outputs]),
            Err(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` body must write its outputs through the declared references",
            ))),
        );
    }

    #[test]
    fn test_kernel_call_operation_input_region_provenance() {
        // The four references and the coordinate are local. The write-only parameter has no outer input.
        let call = mixed_call();
        for input in 0..5 {
            assert_eq!(call.input_region_provenance(0, input), InputRegionProvenance::Local);
        }

        assert_eq!(call.input_region_provenance(0, 5), InputRegionProvenance::Input { index: 3 });
        assert_eq!(call.input_region_provenance(0, 6), InputRegionProvenance::Input { index: 4 });
        assert_eq!(call.input_region_provenance(0, 7), InputRegionProvenance::None);
        assert_eq!(call.input_region_provenance(1, 0), InputRegionProvenance::None);
    }

    #[test]
    fn test_kernel_call_operation_region_capture_input_count() {
        let call = mixed_call();
        assert_eq!(call.region_capture_input_count(0), Some(0));
        assert_eq!(call.region_capture_input_count(1), None);
    }

    #[test]
    fn test_kernel_call_operation_allows_reference_access_through_region_input() {
        let parallel = KernelCallOperation::new(Grid::new(vec![GridAxis::parallel(2)]).unwrap(), vec![]).unwrap();
        let sequential = KernelCallOperation::new(Grid::new(vec![GridAxis::sequential(2)]).unwrap(), vec![]).unwrap();
        for mode in [
            ReferenceAccessMode::Read,
            ReferenceAccessMode::Write,
            ReferenceAccessMode::ReadWrite,
            ReferenceAccessMode::Accumulate,
            ReferenceAccessMode::AtomicAccumulate,
        ] {
            assert!(parallel.allows_reference_access_through_region_input(0, mode));
            assert!(sequential.allows_reference_access_through_region_input(0, mode));
            assert!(!parallel.allows_reference_access_through_region_input(1, mode));
        }

        assert!(!sequential.allows_reference_access_through_region_input(0, ReferenceAccessMode::Consume));
    }

    #[test]
    fn test_kernel_call_operation_effects() {
        let assertion = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion));

        // Calls without prefetch or partial windows are pure, and whole array mappings are total.
        let empty = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        assert_eq!(empty.effects().as_ref(), Effects::empty());
        assert_eq!(copy_definition().operation().effects().as_ref(), Effects::empty());

        // Converting a scalar prefetched value, even without parameter mappings, and evaluating a mapping that may fail
        // are both assertions until specialized.
        let prefetch_types = vec![ArrayType::scalar(DataType::I32)];
        let unused_prefetch = KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], prefetch_types).unwrap();
        assert_eq!(unused_prefetch.effects().as_ref(), &assertion);

        let division = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        assert_eq!(division.operation().effects().as_ref(), &assertion);

        let offset = prefetch_mapping_definition(MappingExpression::Prefetch(0));
        assert_eq!(offset.operation().effects().as_ref(), &assertion);

        let coordinate = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0) - MappingExpression::Constant(1)],
                },
            )],
            vec![],
        )
        .unwrap();
        assert_eq!(coordinate.effects().as_ref(), &assertion);

        // Explicit specialization rebuilds the mappings with exact effects and removes the conversions.
        let two = Array::scalar(2i32).unwrap();
        let specialized = unused_prefetch.specialize_prefetch(std::slice::from_ref(&two)).unwrap();
        assert_eq!(specialized.effects().as_ref(), Effects::empty());

        let specialized = division.specialize_prefetch(std::slice::from_ref(&two)).unwrap();
        assert_eq!(specialized.operation().effects().as_ref(), Effects::empty());

        let specialized = offset.specialize_prefetch(std::slice::from_ref(&two)).unwrap();
        assert_eq!(specialized.operation().effects().as_ref(), Effects::empty());
    }

    #[test]
    fn test_kernel_call_operation_effects_division_by_zero() {
        // The failing division is observable even when the enclosing program needs no output.
        let definition = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        let program = unused_call_program(&definition);
        let simplified = program.clone().into_simplified().unwrap();
        assert_eq!(simplified.to_string(), program.to_string());
        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let zero = Array::scalar(0i32).unwrap();
        let violation = ProgramError::custom(DimensionError::RequirementViolation {
            message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=0, right=0"),
        });

        let expected = KernelError::Mapping(BlockMappingError::Program(violation));
        let direct = definition.interpret(vec![input.clone(), zero.clone()], 1);
        assert_eq!(direct, Err(ProgramError::custom(expected.clone())));

        let inputs = vec![TestValue::Array(input), TestValue::Array(zero.clone())];
        assert_eq!(program.interpret(inputs.clone()), Err(ProgramError::custom(expected.clone())));
        assert_eq!(simplified.interpret(inputs), Err(ProgramError::custom(expected.clone())));
        assert_eq!(definition.specialize_prefetch(&[zero]).unwrap_err(), expected);
    }

    #[test]
    fn test_kernel_call_operation_effects_invalid_conversion() {
        let definition = prefetch_mapping_definition(MappingExpression::Prefetch(0));
        let program = unused_call_program(&definition);
        let simplified = program.clone().into_simplified().unwrap();
        assert_eq!(simplified.to_string(), program.to_string());

        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let negative = Array::scalar(-1i32).unwrap();
        let expected = KernelError::Program(ProgramError::custom(DimensionError::RequirementViolation {
            message: format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `prefetch_0` = -1 is outside its \
                 declared bounds [0, ∞)",
            ),
        }));

        let direct = definition.interpret(vec![input.clone(), negative.clone()], 1);
        assert_eq!(direct, Err(ProgramError::custom(expected.clone())));

        let inputs = vec![TestValue::Array(input), TestValue::Array(negative.clone())];
        assert_eq!(program.interpret(inputs.clone()), Err(ProgramError::custom(expected.clone())));
        assert_eq!(simplified.interpret(inputs), Err(ProgramError::custom(expected.clone())));
        assert_eq!(definition.specialize_prefetch(&[negative]).unwrap_err(), expected);
    }

    #[test]
    fn test_kernel_call_operation_effects_valid_prefetch() {
        // A valid prefetch succeeds, but the unspecialized call is retained because another value could fail.
        let definition = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        let program = unused_call_program(&definition);
        let simplified = program.clone().into_simplified().unwrap();
        assert_eq!(simplified.to_string(), program.to_string());

        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let two = Array::scalar(2i32).unwrap();
        assert_eq!(definition.interpret(vec![input.clone(), two.clone()], 1), Ok(vec![]));

        let inputs = vec![TestValue::Array(input.clone()), TestValue::Array(two.clone())];
        assert_eq!(program.interpret(inputs.clone()), Ok(vec![]));
        assert_eq!(simplified.interpret(inputs), Ok(vec![]));

        // After explicit specialization, the mapping is a constant start and the unused pure call is eliminated.
        let specialized = definition.specialize_prefetch(&[two]).unwrap();
        let program = unused_call_program(&specialized);
        assert_eq!(
            program.clone().into_simplified().unwrap().to_string(),
            indoc! {"
                lambda %0:i32[4] .
                in ()"},
        );
        assert_eq!(program.interpret(vec![TestValue::Array(input)]), Ok(vec![]));
    }

    #[test]
    fn test_kernel_call_operation_effects_order() {
        // A failing call and a failing conversion that precedes or follows it report the earlier failure in program
        // order, both directly and after simplification.
        let definition = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        let checked = DimensionVariable::new("checked", DimensionBounds::non_negative(Some(10)).unwrap());
        let program = |assertion_first: bool| {
            let mut builder = TestBuilder::new();
            let inputs = definition
                .operation()
                .input_types()
                .into_iter()
                .map(|r#type| builder.add_input(r#type))
                .collect::<Vec<_>>();
            let scalar = builder.add_input(ArrayType::scalar(DataType::I32).into());
            let body = builder.import_region(definition.body().entry_region_ref());
            let assertion = KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(
                DimensionFromScalarOperation::new(checked.clone().into()),
            ));
            let call = KernelOperation::Call(definition.operation().clone());
            if assertion_first {
                builder.add_instruction(assertion.clone(), vec![], vec![scalar], None).unwrap();
            }
            builder.add_instruction(call, vec![body], inputs, None).unwrap();
            if !assertion_first {
                builder.add_instruction(assertion, vec![], vec![scalar], None).unwrap();
            }
            builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 3], vec![]).unwrap()
        };

        let inputs = vec![
            TestValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap()),
            TestValue::Array(Array::scalar(0i32).unwrap()),
            TestValue::Array(Array::scalar(-1i32).unwrap()),
        ];
        let conversion = ProgramError::custom(DimensionError::RequirementViolation {
            message: format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `checked` = -1 is outside its \
                 declared bounds [0, 10)",
            ),
        });
        let division = ProgramError::custom(KernelError::Mapping(BlockMappingError::Program(ProgramError::custom(
            DimensionError::RequirementViolation {
                message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=0, right=0"),
            },
        ))));

        for (assertion_first, expected) in [(true, conversion), (false, division)] {
            let program = program(assertion_first);
            let simplified = program.clone().into_simplified().unwrap();
            assert_eq!(simplified.to_string(), program.to_string());
            assert_eq!(program.interpret(inputs.clone()), Err(expected.clone()));
            assert_eq!(simplified.interpret(inputs.clone()), Err(expected));
        }
    }

    #[test]
    fn test_kernel_call_operation_effects_window_failures() {
        // A total mapping may still produce an invalid window. Discarding the outputs must preserve that failure.
        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let assertion = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion));
        for (boundary, start, error) in [
            (BoundaryPolicy::InBounds, 4, BlockMappingError::OutOfBounds { axis: 0, start: 4, limit: 5, extent: 4 }),
            (
                BoundaryPolicy::Masked,
                MAX_DIMENSION_EXTENT,
                BlockMappingError::WindowLimitOverflow { axis: 0, start: MAX_DIMENSION_EXTENT, block_extent: 1 },
            ),
        ] {
            let operation = KernelCallOperation::from_windows(
                Grid::empty(),
                vec![(
                    ArrayType::new_static(DataType::I32, vec![4]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1],
                        boundary,
                        starts: vec![MappingExpression::Constant(start)],
                    },
                )],
                vec![],
            )
            .unwrap();

            assert_eq!(operation.parameters()[0].mapping().program().effects().classes(), EffectClasses::NONE);
            assert_eq!(operation.effects().as_ref(), &assertion);

            let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
            let program = unused_call_program(&definition);
            let simplified = program.clone().into_simplified().unwrap();
            assert_eq!(simplified.to_string(), program.to_string());

            let expected = ProgramError::custom(KernelInitializationError::Mapping(error));
            assert_eq!(definition.interpret(vec![input.clone()], 1), Err(expected.clone()));

            let inputs = vec![TestValue::Array(input.clone())];
            assert_eq!(program.interpret(inputs.clone()), Err(expected.clone()));
            assert_eq!(simplified.interpret(inputs), Err(expected));
        }
    }

    #[test]
    fn test_kernel_call_operation_effects_tiled_windows() {
        let assertion = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion));

        // Three blocks of two elements exceed an `i32[4]` unless they are masked.
        let tiled = |extent: usize, boundary: BoundaryPolicy| {
            KernelCallOperation::from_windows(
                Grid::new(vec![GridAxis::parallel(extent)]).unwrap(),
                vec![(
                    ArrayType::new_static(DataType::I32, vec![4]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                )],
                vec![],
            )
            .unwrap()
        };

        assert_eq!(tiled(2, BoundaryPolicy::InBounds).effects().as_ref(), Effects::empty());
        assert_eq!(tiled(3, BoundaryPolicy::InBounds).effects().as_ref(), &assertion);
        assert_eq!(tiled(3, BoundaryPolicy::Masked).effects().as_ref(), Effects::empty());

        let whole = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();
        assert_eq!(whole.effects().as_ref(), Effects::empty());

        let definition = KernelDefinition::trace(tiled(2, BoundaryPolicy::InBounds), |_| Ok(())).unwrap();
        assert_eq!(
            unused_call_program(&definition).into_simplified().unwrap().to_string(),
            indoc! {"
                lambda %0:i32[4] .
                in ()"},
        );
    }

    #[test]
    fn test_kernel_call_operation_effects_dynamic_grid() {
        let assertion = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion));

        // Unspecialized dynamic grids retain an assertion until specialized to static in-bounds extents.
        let dynamic = dynamic_definition("extent", 4, true);
        assert_eq!(dynamic.operation().effects().as_ref(), &assertion);

        let specialized = dynamic.specialize_grid(&[2, 2]).unwrap();
        assert_eq!(specialized.operation().effects().as_ref(), Effects::empty());

        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic_tiled = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(tiles)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();

        assert_eq!(dynamic_tiled.effects().as_ref(), &assertion);
        assert_eq!(dynamic_tiled.specialize_grid(&[2]).unwrap().effects().as_ref(), Effects::empty());
        assert_eq!(dynamic_tiled.specialize_grid(&[3]).unwrap().effects().as_ref(), &assertion);
    }

    #[test]
    fn test_kernel_call_operation_effects_empty_launch() {
        let assertion = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion));

        // An empty grid with a non-empty write-only output always fails launch qualification, so simplification must
        // retain the call, whereas an empty write-only output or a read-only input needs no assertion.
        let empty_grid = Grid::new(vec![GridAxis::parallel(0)]).unwrap();
        let uncovered = KernelCallOperation::from_windows(
            empty_grid.clone(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();

        assert_eq!(uncovered.effects().as_ref(), &assertion);
        let uncovered_definition = KernelDefinition::trace(uncovered, |_| Ok(())).unwrap();
        let program = unused_call_program(&uncovered_definition);
        assert_eq!(program.clone().into_simplified().unwrap().to_string(), program.to_string());

        let empty_output = KernelCallOperation::from_windows(
            empty_grid.clone(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![0]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();
        assert_eq!(empty_output.effects().as_ref(), Effects::empty());

        let read_only_empty = KernelCallOperation::from_windows(
            empty_grid,
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::WholeArray,
            )],
            vec![],
        )
        .unwrap();

        assert_eq!(read_only_empty.effects().as_ref(), Effects::empty());
    }

    #[test]
    fn test_kernel_call_operation_effects_qualification_limit() {
        let assertion = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion));

        // Every grid point selects the element after its coordinate, which leaves the first element out, so no
        // separable tiling proof describes the windows and qualifying a write-only output enumerates the grid.
        let shifted = |programs: usize, access: KernelParameterAccess| {
            KernelCallOperation::from_windows(
                Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
                vec![(
                    ArrayType::new_static(DataType::I32, vec![programs + 1]),
                    access,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Constant(1)],
                    },
                )],
                vec![],
            )
            .unwrap()
        };

        let maximum = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
        let programs = maximum + 1;
        let unwritten = shifted(programs, KernelParameterAccess::WriteOnly);
        assert_eq!(unwritten.parameters()[0].mapping().tiling_axes(), None);

        // A grid within the staging budget is qualified when its call is staged, so its call is pure, and so is a call
        // whose parameters are never enumerated, like an input with affine windows that do not overlap. A grid beyond
        // the budget whose qualification enumerates it keeps an assertion.
        assert_eq!(shifted(maximum, KernelParameterAccess::WriteOnly).effects().as_ref(), Effects::empty());
        assert_eq!(shifted(programs, KernelParameterAccess::ReadOnly).effects().as_ref(), Effects::empty());
        assert_eq!(shifted(programs, KernelParameterAccess::ReadWrite).effects().as_ref(), Effects::empty());
        assert_eq!(unwritten.effects().as_ref(), &assertion);

        // The body never writes its output, which qualification reports once its budget covers the grid. Staging cannot
        // tell, so the unused call survives simplification and fails where it is interpreted.
        let definition: KernelDefinition = KernelDefinition::trace(unwritten, |_| Ok(())).unwrap();
        let limit = ProgramError::custom(KernelInitializationError::QualificationLimit { programs, maximum });
        assert_eq!(definition.interpret(vec![], maximum), Err(limit.clone()));
        assert_eq!(
            definition.interpret(vec![], programs),
            Err(ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 })),
        );

        let program = unused_call_program(&definition);
        let simplified = program.clone().into_simplified().unwrap();
        assert_eq!(simplified.to_string(), program.to_string());
        assert_eq!(simplified.interpret(vec![]), Err(limit));
    }

    #[test]
    fn test_kernel_call_operation_rename_type_identities() {
        // An identity renaming must preserve the mapping programs' content identities as well as the signature.
        let definition = dynamic_definition("count", 4, true);
        let call = definition.operation();
        let mut identity = TypeIdentityRenaming::new();
        let coordinate = call.coordinate_types()[0].variable().unwrap();
        identity.insert(coordinate.clone(), coordinate.clone()).unwrap();
        assert_eq!(call.rename_type_identities(&TypeIdentityRenaming::new()), Ok(call.clone()));
        assert_eq!(call.rename_type_identities(&identity), Ok(call.clone()));

        // A replacement from the enclosing program may leave this call entirely unchanged.
        let mut unrelated = TypeIdentityRenaming::new();
        unrelated.insert_fresh(DimensionVariable::new("outer", coordinate.bounds()), &[]).unwrap();
        assert_eq!(call.rename_type_identities(&unrelated), Ok(call.clone()));
    }

    #[test]
    fn test_kernel_call_operation_rename_type_identities_across_mappings() {
        // Renames nominal dimension variables across dynamic grid extents, mapping coordinates and prefetch dimension
        // inputs, and generated coordinate types, while preserving static parameter and scalar prefetch array types.
        let grid_bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let coordinate_bounds = DimensionBounds::non_negative(Some(3)).unwrap();
        let prefetch_bounds = DimensionBounds::non_negative(Some(7)).unwrap();
        let grid_extent = DimensionVariable::new("grid_extent", grid_bounds);
        let mapping_coordinate = DimensionVariable::new("mapping_coordinate", coordinate_bounds);
        let mapping_prefetch = DimensionVariable::new("mapping_prefetch", prefetch_bounds);

        let mut mapping_builder = MappingBuilder::new();
        mapping_builder.add_input(ArrayIrType::Dimension(mapping_coordinate.clone().into()));
        let prefetch_input = mapping_builder.add_input(ArrayIrType::Dimension(mapping_prefetch.clone().into()));
        let mapping = BlockMapping::new(
            mapping_builder.build(vec![prefetch_input], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let operation = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![GridAxis::parallel(grid_extent.clone())]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![8]),
                    KernelParameterAccess::ReadOnly,
                    mapping,
                )
                .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let original_coordinate = operation.coordinate_types()[0].variable().unwrap().clone();

        let renamed_grid_extent = DimensionVariable::new("renamed_grid_extent", grid_bounds);
        let renamed_mapping_coordinate = DimensionVariable::new("renamed_mapping_coordinate", coordinate_bounds);
        let renamed_mapping_prefetch = DimensionVariable::new("renamed_mapping_prefetch", prefetch_bounds);
        let renamed_coordinate = DimensionVariable::new("renamed_coordinate", coordinate_bounds);

        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(grid_extent.clone(), renamed_grid_extent.clone()).unwrap();
        renaming.insert(mapping_coordinate.clone(), renamed_mapping_coordinate.clone()).unwrap();
        renaming.insert(mapping_prefetch.clone(), renamed_mapping_prefetch.clone()).unwrap();
        renaming.insert(original_coordinate.clone(), renamed_coordinate.clone()).unwrap();

        let renamed = operation.rename_type_identities(&renaming).unwrap();
        assert_ne!(renamed, operation);
        assert_eq!(renamed.grid().axes()[0].extent(), &Dimension::Dynamic(renamed_grid_extent));
        assert_eq!(renamed.coordinate_types()[0].variable(), Some(&renamed_coordinate));
        assert_eq!(renamed.prefetch_types(), &[ArrayType::scalar(DataType::I32)]);
        assert_eq!(renamed.input_types(), operation.input_types());
        assert_eq!(
            renamed.parameters()[0].mapping().program().input_types(),
            vec![
                ArrayIrType::Dimension(renamed_mapping_coordinate.into()),
                ArrayIrType::Dimension(renamed_mapping_prefetch.into()),
            ],
        );

        // Renaming to a variable whose bounds exceed the source variable's bounds is rejected.
        let mut invalid_renaming = TypeIdentityRenaming::new();
        let wider = DimensionVariable::new("wider", DimensionBounds::non_negative(Some(5)).unwrap());
        invalid_renaming.insert(grid_extent.clone(), wider).unwrap();
        assert_eq!(
            operation.rename_type_identities(&invalid_renaming),
            Err(TypeError::invalid(
                "cannot rename dimension variable grid_extent with bounds [0, 4) to wider with bounds [0, 5)",
            )),
        );

        // Narrowing coordinate or mapping bounds below the grid envelope or merging distinct identities is rejected by
        // `from_parts` revalidation.
        let narrow_bounds = DimensionBounds::non_negative(Some(2)).unwrap();
        let mut narrow_coordinate_renaming = TypeIdentityRenaming::new();
        narrow_coordinate_renaming
            .insert(original_coordinate.clone(), DimensionVariable::new("narrow_coordinate", narrow_bounds))
            .unwrap();

        assert_eq!(
            operation.rename_type_identities(&narrow_coordinate_renaming),
            Err(TypeError::invalid("kernel coordinate 0 bounds do not admit the grid")),
        );

        let mut narrow_mapping_renaming = TypeIdentityRenaming::new();
        narrow_mapping_renaming
            .insert(mapping_coordinate, DimensionVariable::new("narrow_mapping", narrow_bounds))
            .unwrap();

        assert_eq!(
            operation.rename_type_identities(&narrow_mapping_renaming),
            Err(TypeError::custom(KernelError::MappingInputBounds {
                parameter: 0,
                input: 0,
                expected: coordinate_bounds,
                actual: narrow_bounds,
            })),
        );

        let shared_variable = DimensionVariable::new("shared_variable", coordinate_bounds);
        let mut extent_collision_renaming = TypeIdentityRenaming::new();
        extent_collision_renaming.insert(grid_extent, shared_variable.clone()).unwrap();
        extent_collision_renaming.insert(original_coordinate.clone(), shared_variable.clone()).unwrap();

        assert_eq!(
            operation.rename_type_identities(&extent_collision_renaming),
            Err(TypeError::invalid("kernel coordinate 0 repeats a dynamic grid extent identity")),
        );

        let mut prefetch_collision_renaming = TypeIdentityRenaming::new();
        prefetch_collision_renaming.insert(mapping_prefetch, shared_variable.clone()).unwrap();
        prefetch_collision_renaming.insert(original_coordinate, shared_variable).unwrap();
        assert_eq!(
            operation.rename_type_identities(&prefetch_collision_renaming),
            Err(TypeError::invalid("kernel coordinate 0 repeats a scalar prefetch mapping input identity")),
        );

        let two_axis_call =
            KernelCallOperation::new(Grid::new(vec![GridAxis::parallel(2), GridAxis::parallel(2)]).unwrap(), vec![])
                .unwrap();
        let merged_coordinate =
            DimensionVariable::new("merged_coordinate", DimensionBounds::non_negative(Some(2)).unwrap());
        let mut coordinate_collision_renaming = TypeIdentityRenaming::new();

        for coordinate_type in two_axis_call.coordinate_types() {
            coordinate_collision_renaming
                .insert(coordinate_type.variable().unwrap().clone(), merged_coordinate.clone())
                .unwrap();
        }

        assert_eq!(
            two_axis_call.rename_type_identities(&coordinate_collision_renaming),
            Err(TypeError::invalid("kernel coordinate 1 repeats an earlier coordinate identity")),
        );
    }

    #[test]
    fn test_kernel_call_operation_rename_type_identities_in_mapping_operations() {
        // Static inputs refine the declared input types. Only the addition still carries the identity.
        let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let source = DimensionType::new("source", bounds);
        let target = DimensionType::new("target", bounds);
        let mut builder = MappingBuilder::new();
        let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
        let addition = DimensionAddOperation::new(&source, &source).unwrap();
        let sum = builder.add_instruction(addition, vec![], vec![zero, zero], None).unwrap()[0];
        let mapping = BlockMapping::new(
            builder.build(vec![sum], vec![], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let parameter =
            KernelParameter::new(ArrayType::new_static(DataType::I32, [1]), KernelParameterAccess::ReadOnly, mapping)
                .unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();

        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(source.variable().unwrap().clone(), target.variable().unwrap().clone()).unwrap();
        let renamed = call.rename_type_identities(&renaming).unwrap();
        let program = renamed.parameters()[0].mapping().program();

        assert_eq!(program.atoms(), call.parameters()[0].mapping().program().atoms());
        let ArrayIrOperation::Dimension(DimensionOperation::Add(addition)) = program.instructions()[0].operation()
        else {
            panic!("expected a dimension addition");
        };
        assert_eq!(addition.left_type(), &target);
        assert_eq!(addition.right_type(), &target);
    }

    #[test]
    fn test_kernel_call_operation_render() {
        /// Renders a [`KernelCallOperation`] with four spaces of base indentation.
        struct Indented<'o>(&'o KernelCallOperation);

        impl Display for Indented<'_> {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.render(formatter, 4)
            }
        }

        let extent = DimensionVariable::new("extent", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid = Grid::new(vec![GridAxis::parallel(extent.clone()), GridAxis::sequential(extent)]).unwrap();
        let row = DimensionType::new("x", DimensionBounds::non_negative(Some(3)).unwrap());
        let column = DimensionType::new("y", DimensionBounds::non_negative(Some(3)).unwrap());
        let offset = DimensionType::new("z", DimensionBounds::non_negative(Some(7)).unwrap());
        let mut mapping = MappingBuilder::new();
        mapping.add_input(row.into());
        mapping.add_input(column.into());
        let offset_input = mapping.add_input(offset.into());
        let mapping = BlockMapping::new(
            mapping.build(vec![offset_input], vec![Placeholder; 3], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::Masked,
        )
        .unwrap();

        let operation = KernelCallOperation::new_with_prefetch(
            grid,
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![8]),
                    KernelParameterAccess::ReadOnly,
                    mapping,
                )
                .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();

        assert_eq!(
            operation.to_string(),
            indoc! {"
                kernel_call [
                    grid=[extent ∈ [0, 4):parallel, extent ∈ [0, 4):sequential],
                    prefetch_0=i32[],
                    identities=[0, 0, 1, 2, 3, 4, 5],
                    identity_0_bounds=[0, 4),
                    identity_1_bounds=[0, 3),
                    identity_2_bounds=[0, 3),
                    identity_3_bounds=[0, 3),
                    identity_4_bounds=[0, 3),
                    identity_5_bounds=[0, 7),
                    parameter_0=read-only i32[8] [2] Masked,
                    mapping_0={
                        lambda %0:dimension<x ∈ [0, 3)>, %1:dimension<y ∈ [0, 3)>, %2:dimension<z ∈ [0, 7)> .
                        in (%2)
                    },
                ]"},
        );
        assert_eq!(
            Indented(&operation).to_string(),
            indoc! {"
                kernel_call [
                        grid=[extent ∈ [0, 4):parallel, extent ∈ [0, 4):sequential],
                        prefetch_0=i32[],
                        identities=[0, 0, 1, 2, 3, 4, 5],
                        identity_0_bounds=[0, 4),
                        identity_1_bounds=[0, 3),
                        identity_2_bounds=[0, 3),
                        identity_3_bounds=[0, 3),
                        identity_4_bounds=[0, 3),
                        identity_5_bounds=[0, 7),
                        parameter_0=read-only i32[8] [2] Masked,
                        mapping_0={
                            lambda %0:dimension<x ∈ [0, 3)>, %1:dimension<y ∈ [0, 3)>, %2:dimension<z ∈ [0, 7)> .
                            in (%2)
                        },
                    ]"},
        );
    }

    #[test]
    fn test_kernel_call_operation_base_input_count() {
        assert_eq!(mixed_call().base_input_count(), 5);
        assert_eq!(KernelCallOperation::new(Grid::empty(), vec![]).unwrap().base_input_count(), 0);
    }

    #[test]
    fn test_kernel_call_operation_reference_access_descriptor() {
        let operation = mixed_call();
        for index in 0..=operation.base_input_count() {
            assert_eq!(operation.reference_access_descriptor(index), None);
        }
    }

    #[test]
    fn test_kernel_call_operation_with_reference_access_transforms() {
        let operation = mixed_call();
        assert_eq!(
            operation.with_reference_access_transforms(
                0,
                vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] }],
            ),
            Err(ProgramError::MalformedProgram(format!(
                "operation `{KERNEL_CALL_OPERATION_NAME}` does not support the requested transforms at input 0",
            ))),
        );
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation() {
        // Even with all data known, the kernel body must run at invocation time.
        let definition = copy_definition();
        let program = call_program(&definition, definition.operation().input_types());
        let value = TestValue::Array(Array::scalar(7i32).unwrap());
        let evaluation = program.partially_evaluate(&[PartialValue::Known(value.clone())]).unwrap();

        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[] .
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
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(vec![value]));
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_prefetch() {
        let definition = scalar_prefetch_definition();
        let program = call_program(&definition, definition.operation().input_types());
        let value = TestValue::Array(Array::scalar(2i32).unwrap());
        let evaluation = program.partially_evaluate(&[PartialValue::Known(value.clone())]).unwrap();

        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda  .
                let %0:i32[] = kernel_call [
                    grid=[],
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                ] [
                    body={
                        lambda %0:ref<i32[]> .
                        let %1:i32[] = const 2
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%0)"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(vec![value.clone()]));

        let unknown = program
            .partially_evaluate(&[PartialValue::Unknown(ArrayType::scalar(DataType::I32).into())])
            .unwrap();

        assert_eq!(
            unknown.program().to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, 4),
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda %0:dimension<offset ∈ [0, 4)> .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[]>, %1:i32[] .
                        let () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%1)"},
        );

        let result = unknown.interpret(&EagerContext::new(), std::slice::from_ref(&value));
        assert_eq!(result, Ok(vec![value]));

        // A symbolic input is known to the outer trace, which thus contains the call. It cannot supply a constant for
        // prefetch specialization.
        let (_, outer) = TracingContext::<TestValue, KernelOperation>::trace(
            |prefetch: Tracer<TracingContext<TestValue, KernelOperation>>| {
                let context = prefetch.context().clone();
                let symbolic = program.partially_evaluate_in_context(&context, &[PartialValue::Known(prefetch)])?;
                assert!(symbolic.program().entry_region_ref().instructions().is_empty());
                match symbolic.outputs() {
                    [PartialEvaluationOutput::Known(output)] => Ok(output.clone()),
                    outputs => panic!("unexpected outputs {outputs:?}"),
                }
            },
            ArrayIrType::from(ArrayType::scalar(DataType::I32)),
        )
        .unwrap();
        assert_eq!(outer.to_string(), unknown.program().to_string());
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_mapping_failures() {
        let definition = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        let program = unused_call_program(&definition);
        let data = PartialValue::Unknown(ArrayType::new_static(DataType::I32, [4]).into());

        // An unknown divisor keeps the assertion live even though the call returns no outputs.
        let unknown = program
            .partially_evaluate(&[data.clone(), PartialValue::Unknown(ArrayType::scalar(DataType::I32).into())])
            .unwrap();

        assert_eq!(
            unknown.program().to_string(),
            indoc! {"
                lambda %0:i32[4], %1:i32[] .
                let () = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[4] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        let %1:dimension<0> = const 0
                            %2:dimension<0> = dimension_div [requires_runtime_assertion=true] %1 %0
                        in (%2)
                    },
                ] %0 %1 [
                    body={
                        lambda %0:ref<i32[1]>, %1:i32[] .
                        in ()
                    },
                ]
                in ()"},
        );

        // Under an eager parent, a known zero fails specialization exactly as interpretation does.
        let zero = TestValue::Array(Array::scalar(0i32).unwrap());
        let violation = ProgramError::custom(DimensionError::RequirementViolation {
            message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=0, right=0"),
        });
        let error = ProgramError::custom(KernelError::Mapping(BlockMappingError::Program(violation)));
        assert_eq!(program.partially_evaluate(&[data.clone(), PartialValue::Known(zero.clone())]).unwrap_err(), error);

        // A staging parent may be tracing an untaken branch. Only replay should report the failure.
        let staging = TracingContext::<TestValue, KernelOperation>::new();
        let staged_zero = staging.lift(zero.clone()).unwrap();
        let staged_data = PartialValue::Unknown(ArrayType::new_static(DataType::I32, [4]).into());
        let staged_evaluation = program
            .partially_evaluate_in_context(&staging, &[staged_data, PartialValue::Known(staged_zero)])
            .unwrap();
        assert_eq!(staged_evaluation.program().to_string(), unknown.program().to_string());

        let array = TestValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap());
        assert_eq!(staged_evaluation.program().interpret(vec![array, zero]), Err(error));

        // A known valid value specializes the mapping to a constant start, so the pure call is eliminated.
        let two = TestValue::Array(Array::scalar(2i32).unwrap());
        let known = program.partially_evaluate(&[data, PartialValue::Known(two)]).unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {"
                lambda %0:i32[4] .
                in ()"},
        );
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_unqualified_specialization() {
        // The body never initializes its write-only output. Prefetch defers qualification until launch.
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(
                ArrayType::new_static(DataType::I32, [4]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::WholeArray,
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();

        let definition = KernelDefinition::trace_with_prefetch(call, |_| Ok(())).unwrap();
        let program = unused_call_program(&definition);

        // Keep the original prefetch assertion so the failure survives elimination of unused outputs.
        let two = TestValue::Array(Array::scalar(2i32).unwrap());
        let evaluation = program.partially_evaluate(&[PartialValue::Known(two)]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[4] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=write-only i32[4] [4] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        let %1:dimension<0> = const 0
                        in (%1)
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[4]>, %1:i32[] .
                        in ()
                    },
                ]
                in ()"},
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[]),
            Err(ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 })),
        );
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_qualification_limit() {
        // The offset prevents a tiling proof, so qualification must enumerate more than the default budget allows.
        let programs = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS + 1;
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [programs + 1]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Prefetch(0)],
                },
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();

        let definition = KernelDefinition::trace_with_prefetch(call, |_| Ok(())).unwrap();
        let one = Array::scalar(1i32).unwrap();
        let specialized = definition.specialize_prefetch(std::slice::from_ref(&one)).unwrap();
        let limit = KernelInitializationError::QualificationLimit {
            programs,
            maximum: DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
        };

        assert_eq!(specialized.verify().unwrap_err(), limit);
        assert_eq!(
            specialized.verify_with_limit(programs).unwrap_err(),
            KernelInitializationError::IncompleteBody { parameter: 0 },
        );

        // The specialized call carries its own assertion, so launch still checks the unused output.
        let program = unused_call_program(&definition);
        let evaluation = program.partially_evaluate(&[PartialValue::Known(TestValue::Array(one))]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda  .
                let %0:i32[10002] = kernel_call [
                    grid=[10001:parallel],
                    identities=[0, 1, 2],
                    identity_0_bounds=[0, 10001),
                    identity_1_bounds=[0, 10001),
                    identity_2_bounds=[1, 10002),
                    parameter_0=write-only i32[10002] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<grid_axis_0 ∈ [0, 10001)> .
                        let %1:dimension<1> = const 1
                            %2:dimension<grid_axis_0 + 1 ∈ [1, 10002)> = dimension_add %0 %1
                        in (%2)
                    },
                ] [
                    body={
                        lambda %0:ref<i32[1]>, %1:dimension<program_0 ∈ [0, 10001)> .
                        in ()
                    },
                ]
                in ()"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Err(ProgramError::custom(limit)));
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_preserves_failure_order() {
        // An assertion precedes a read-only call whose mapping computes `0 / d` for the prefetched `d`.
        let definition = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        let mut builder = TestBuilder::new();
        let condition = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let input = builder.add_input(ArrayType::new_static(DataType::I32, [4]).into());
        let prefetch = builder.add_input(ArrayType::scalar(DataType::I32).into());
        builder
            .add_instruction(AssertOperation::<ArrayIrType>::new("first"), vec![], vec![condition], None)
            .unwrap();

        let region = builder.import_region(definition.body().entry_region_ref());
        builder
            .add_instruction(
                KernelOperation::Call(definition.operation().clone()),
                vec![region],
                vec![input, prefetch],
                None,
            )
            .unwrap();

        let program: TestProgram = builder.build(vec![], vec![Placeholder; 3], vec![]).unwrap();
        let predicate = TestValue::Array(Array::scalar(false).unwrap());
        let data = TestValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap());
        let zero = TestValue::Array(Array::scalar(0i32).unwrap());
        let first = AssertionError::Failed { message: "first".to_owned(), observations: vec![] };
        let error = program.interpret(vec![predicate.clone(), data.clone(), zero.clone()]).unwrap_err();
        assert_eq!(error.downcast_custom::<AssertionError>(), Some(&first));

        // Specializing the known divisor now would report division by zero before the earlier assertion runs.
        let evaluation = program
            .partially_evaluate(&[
                PartialValue::Unknown(ArrayType::scalar(DataType::Boolean).into()),
                PartialValue::Unknown(ArrayType::new_static(DataType::I32, [4]).into()),
                PartialValue::Known(zero),
            ])
            .unwrap();

        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:bool[], %1:i32[4], %2:i32[] .
                let () = assert [message="first", labels=[]] %0
                    () = kernel_call [
                        grid=[],
                        prefetch_0=i32[],
                        identities=[0],
                        identity_0_bounds=[0, ∞),
                        parameter_0=read-only i32[4] [1] InBounds,
                        mapping_0={
                            lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                            let %1:dimension<0> = const 0
                                %2:dimension<0> = dimension_div [requires_runtime_assertion=true] %1 %0
                            in (%2)
                        },
                    ] %1 %2 [
                        body={
                            lambda %0:ref<i32[1]>, %1:i32[] .
                            in ()
                        },
                    ]
                in ()"#},
        );

        let error = evaluation.interpret(&EagerContext::new(), &[predicate, data.clone()]).unwrap_err();
        assert_eq!(error.downcast_custom::<AssertionError>(), Some(&first));

        // When the earlier assertion passes, the mapping still fails at launch.
        let predicate = TestValue::Array(Array::scalar(true).unwrap());
        let violation = ProgramError::custom(DimensionError::RequirementViolation {
            message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=0, right=0"),
        });

        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[predicate, data]),
            Err(ProgramError::custom(KernelError::Mapping(BlockMappingError::Program(violation)))),
        );
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_retained_error() {
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, KernelOperation>::new());
        let predicate = context.lift(TestValue::Array(Array::scalar(false).unwrap())).unwrap();
        let outputs = context.bind(AssertOperation::<ArrayIrType>::new("first"), vec![], &[predicate]).unwrap();
        assert!(outputs.is_empty());

        // The retained assertion failure must surface before specializing a mapping that divides by zero.
        let definition = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        let program = unused_call_program(&definition);
        let data = context.unknown_input(ArrayType::new_static(DataType::I32, [4]).into(), 0);
        let zero = context.known_value(TestValue::Array(Array::scalar(0i32).unwrap()));
        let error = context.inline_program(&program, vec![data, zero]).unwrap_err();

        assert_eq!(
            error.downcast_custom::<AssertionError>(),
            Some(&AssertionError::Failed { message: "first".to_owned(), observations: vec![] }),
        );
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_rejects_invalid_inputs() {
        let definition = prefetch_mapping_definition(MappingExpression::Prefetch(0));

        let mismatch = ProgramError::Type(TypeError::invalid(format!(
            "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
        )));
        let data = PartialValue::Unknown(ArrayType::new_static(DataType::I32, [4]).into());
        let prefetch = PartialValue::Unknown(ArrayType::scalar(DataType::I32).into());
        let two = PartialValue::Known(TestValue::Array(Array::scalar(2i32).unwrap()));

        // Check arity before splitting off the trailing prefetch, even when its value is known.
        assert_eq!(bind_partial_call(&definition, &[]).unwrap_err(), mismatch);
        assert_eq!(bind_partial_call(&definition, std::slice::from_ref(&two)).unwrap_err(), mismatch);
        assert_eq!(bind_partial_call(&definition, &[prefetch]).unwrap_err(), mismatch);

        let array = TestValue::Array(Array::vector(vec![5i32, 6, 7, 8]).unwrap());
        assert_eq!(bind_partial_call(&definition, &[PartialValue::Known(array)]).unwrap_err(), mismatch);
        assert_eq!(bind_partial_call(&definition, &[data.clone(), data.clone(), two.clone()]).unwrap_err(), mismatch);

        // A wrong scalar type or reversed input order also violates the original signature.
        let wrong = PartialValue::Known(TestValue::Array(Array::scalar(2i64).unwrap()));
        assert_eq!(bind_partial_call(&definition, &[data.clone(), wrong]).unwrap_err(), mismatch);

        let wrong = PartialValue::Unknown(ArrayType::scalar(DataType::I64).into());
        assert_eq!(bind_partial_call(&definition, &[data.clone(), wrong]).unwrap_err(), mismatch);
        assert_eq!(bind_partial_call(&definition, &[two, data]).unwrap_err(), mismatch);
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_data_inputs() {
        let data_type = ArrayType::new_static(DataType::I32, [4]);
        let prefetch_type = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![
                (
                    data_type.clone(),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![MappingExpression::Prefetch(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [1]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![prefetch_type.clone()],
        )
        .unwrap();

        let definition = KernelDefinition::trace_with_prefetch(call, |(references, _, _)| {
            let value = references[0].read()?;
            references[1].write(&value)
        })
        .unwrap();
        let program = call_program(&definition, definition.operation().input_types());
        let data = TestValue::Array(Array::vector(vec![5i32, 6, 7, 8]).unwrap());
        let two = TestValue::Array(Array::scalar(2i32).unwrap());
        let unknown_data = PartialValue::Unknown(data_type.into());
        let unknown_prefetch = PartialValue::Unknown(prefetch_type.into());

        // Only the prefetch specializes. The residual call consumes the data even when it is already known.
        let expected = vec![TestValue::Array(Array::vector(vec![7i32]).unwrap())];
        let specialized = indoc! {"
            lambda %0:i32[4] .
            let %1:i32[1] = kernel_call [
                grid=[],
                parameter_0=read-only i32[4] [1] InBounds,
                mapping_0={
                    lambda  .
                    let %0:dimension<2> = const 2
                    in (%0)
                },
                parameter_1=write-only i32[1] [1] InBounds,
                mapping_1={
                    lambda  .
                    let %0:dimension<0> = const 0
                    in (%0)
                },
            ] %0 [
                body={
                    lambda %0:ref<i32[1]>, %1:ref<i32[1]> .
                    let %2:i32[1] = reference_read %0
                        () = reference_write %1 %2
                    in ()
                },
            ]
            in (%1)"};

        let evaluation = program.partially_evaluate(&[unknown_data.clone(), PartialValue::Known(two.clone())]).unwrap();
        assert_eq!(evaluation.program().to_string(), specialized);
        assert_eq!(evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&data)), Ok(expected.clone()));

        let evaluation = program
            .partially_evaluate(&[PartialValue::Known(data.clone()), PartialValue::Known(two.clone())])
            .unwrap();
        assert_eq!(evaluation.program().to_string(), specialized);
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(expected.clone()));

        // The residual program places the unknown prefetch before the known data, reversing the call input order.
        let evaluation =
            program.partially_evaluate(&[PartialValue::Known(data.clone()), unknown_prefetch.clone()]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[], %1:i32[4] .
                let %2:i32[1] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0, 0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[4] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        in (%0)
                    },
                    parameter_1=write-only i32[1] [1] InBounds,
                    mapping_1={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        let %1:dimension<0> = const 0
                        in (%1)
                    },
                ] %1 %0 [
                    body={
                        lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:i32[] .
                        let %3:i32[1] = reference_read %0
                            () = reference_write %1 %3
                        in ()
                    },
                ]
                in (%2)"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&two)), Ok(expected.clone()));

        let evaluation = program.partially_evaluate(&[unknown_data, unknown_prefetch]).unwrap();
        assert_eq!(evaluation.program().to_string(), program.to_string());
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[data, two]), Ok(expected));
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_mixed_prefetch_inputs() {
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(scalar.clone(), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray)],
            vec![scalar.clone(); 2],
        )
        .unwrap();

        let definition =
            KernelDefinition::trace_with_prefetch(call, |(references, _, values)| references[0].write(&values[1]))
                .unwrap();
        let program = call_program(&definition, definition.operation().input_types());
        let first = TestValue::Array(Array::scalar(1i32).unwrap());
        let second = TestValue::Array(Array::scalar(2i32).unwrap());
        let unknown = PartialValue::Unknown(scalar.into());

        // One unknown prefetch keeps both inputs in the call, regardless of which one the body reads.
        let evaluation = program.partially_evaluate(&[unknown.clone(), PartialValue::Known(second.clone())]).unwrap();
        assert_eq!(evaluation.program().to_string(), program.to_string());
        assert_eq!(evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&first)), Ok(vec![second.clone()]));

        // The known first input follows the unknown second input in the residual signature.
        let evaluation = program.partially_evaluate(&[PartialValue::Known(first), unknown]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[], %1:i32[] .
                let %2:i32[] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    prefetch_1=i32[],
                    identities=[0, 1],
                    identity_0_bounds=[0, ∞),
                    identity_1_bounds=[0, ∞),
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)>, %1:dimension<prefetch_1 ∈ [0, ∞)> .
                        in ()
                    },
                ] %1 %0 [
                    body={
                        lambda %0:ref<i32[]>, %1:i32[], %2:i32[] .
                        let () = reference_write %0 %2
                        in ()
                    },
                ]
                in (%2)"},
        );

        let result = evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&second));
        assert_eq!(result, Ok(vec![second]));
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_replicated_prefetch() {
        let definition = scalar_prefetch_definition();
        let (r#type, value) = placed_prefetch(&[]);
        let program = call_program(&definition, vec![r#type]);
        let expected = vec![TestValue::Array(Array::scalar(3i32).unwrap())];
        assert_eq!(program.interpret(vec![value.clone()]), Ok(expected.clone()));

        // A replicated prefetch specializes at its physical type and leaves the output unsharded.
        let evaluation = program.partially_evaluate(&[PartialValue::Known(value)]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda  .
                let %0:i32[] = kernel_call [
                    grid=[],
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                ] [
                    body={
                        lambda %0:ref<i32[]> .
                        let %1:i32[] = const 3
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%0)"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(expected));
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_varying_prefetch() {
        let definition = scalar_prefetch_definition();
        let (r#type, value) = placed_prefetch(&["x"]);
        let program = call_program(&definition, vec![r#type]);
        let expected = vec![value.clone()];
        assert_eq!(program.interpret(vec![value.clone()]), Ok(expected.clone()));

        // The output inherits the varying manual axis from the prefetch.
        let evaluation = program.partially_evaluate(&[PartialValue::Known(value)]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] .
                let %1:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, 4),
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda %0:dimension<offset ∈ [0, 4)> .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[]>, %1:i32[] .
                        let () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%1)"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(expected));
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_varying_prefetch_without_outputs() {
        // No output type records the variation, but the mapping still depends on the local offset.
        let definition = prefetch_mapping_definition(MappingExpression::Prefetch(0));
        let (prefetch_type, prefetch) = placed_prefetch(&["x"]);
        let data_type = ArrayIrType::Array(ArrayType::new_static(DataType::I32, [4]));
        let program = call_program(&definition, vec![data_type.clone(), prefetch_type]);
        let evaluation = program
            .partially_evaluate(&[PartialValue::Unknown(data_type), PartialValue::Known(prefetch)])
            .unwrap();

        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[4], %1:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] .
                let () = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[4] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        in (%0)
                    },
                ] %0 %1 [
                    body={
                        lambda %0:ref<i32[1]>, %1:i32[] .
                        in ()
                    },
                ]
                in ()"},
        );
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_varying_data_and_prefetch() {
        // The data already makes the output vary along the same axis. Preserving the output type alone cannot justify
        // replacing the prefetch with one constant across devices.
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();

        let definition = KernelDefinition::trace_with_prefetch(call, |(references, _, values)| {
            let data = references[0].read()?;
            references[1].write(&data.add(&values[0])?)
        })
        .unwrap();
        let (r#type, prefetch) = placed_prefetch(&["x"]);
        let program = call_program(&definition, vec![r#type.clone(); 2]);
        let evaluation =
            program.partially_evaluate(&[PartialValue::Unknown(r#type), PartialValue::Known(prefetch)]).unwrap();
        let varying = "i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}]";

        assert_eq!(
            evaluation.program().to_string(),
            formatdoc! {"
                lambda %0:{varying}, %1:{varying} .
                let %2:{varying} = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0, 0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[] [] InBounds,
                    mapping_0={{
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        in ()
                    }},
                    parameter_1=write-only i32[] [] InBounds,
                    mapping_1={{
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        in ()
                    }},
                ] %0 %1 [
                    body={{
                        lambda %0:ref<i32[]>, %1:ref<i32[]>, %2:i32[] .
                        let %3:i32[] = reference_read %0
                            %4:i32[] = add %3 %2
                            () = reference_write %1 %4
                        in ()
                    }},
                ]
                in (%2)"},
        );
    }

    #[test]
    fn test_kernel_call_operation_key() {
        let first = copy_definition().operation().encode_key(&mut SemanticKeyEncoder::new()).unwrap();
        let same_first = copy_definition().operation().encode_key(&mut SemanticKeyEncoder::new()).unwrap();
        let second = prefetch_definition().operation().encode_key(&mut SemanticKeyEncoder::new()).unwrap();

        assert_eq!(first.clone(), same_first);
        assert_ne!(first, second);
        assert_eq!(
            format!("{first:?}"),
            format!(
                "KernelCallOperationKey {{ grid: {:?}, parameters: {:?}, coordinates: {:?}, prefetch: {:?} }}",
                first.grid, first.parameters, first.coordinates, first.prefetch,
            ),
        );
        assert_eq!(
            serde_json::to_value(&first).unwrap(),
            serde_json::json!({
                "grid": first.grid,
                "parameters": first.parameters,
                "coordinates": first.coordinates,
                "prefetch": first.prefetch,
            }),
        );

        let empty = KernelCallOperation::new(Grid::empty(), vec![])
            .unwrap()
            .encode_key(&mut SemanticKeyEncoder::new())
            .unwrap();

        assert_eq!(
            serde_json::to_value(&empty).unwrap(),
            serde_json::json!({
                "grid": [],
                "parameters": [],
                "coordinates": [],
                "prefetch": [],
            }),
        );
    }

    #[test]
    fn test_kernel_definition_new() {
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::WriteOnly)]).unwrap();
        let definition = KernelDefinition::new(operation.clone(), write_body()).unwrap();

        assert_eq!(definition.operation(), &operation);
        assert_eq!(definition.body().input_types(), operation.body_input_types());
        assert_eq!(
            definition.references().parameter(0).unwrap().modes(),
            &BTreeSet::from([ReferenceAccessMode::Write]),
        );
        assert_eq!(
            format!("{definition:?}"),
            format!(
                "KernelDefinition {{ operation: {:?}, body: {:?}, references: {:?} }}",
                definition.operation(),
                definition.body(),
                definition.references(),
            ),
        );
    }

    #[test]
    fn test_kernel_definition_new_rejects_read_only_writes() {
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadOnly)]).unwrap();
        let body = write_body();
        let entry = body.entry_region_ref().id();

        assert_eq!(
            KernelDefinition::new(operation, body).unwrap_err(),
            KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: InstructionId::new(entry, 0),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_new_simplifies_bodies() {
        // The read must survive even though the only instruction that uses its value is dead.
        let operation = copy_definition().operation().clone();
        let mut builder = TestBuilder::new();
        let input = builder.add_input(operation.parameters()[0].body_type());
        let output = builder.add_input(operation.parameters()[1].body_type());
        builder
            .add_instruction(ZeroOperation::new(ArrayType::scalar(DataType::I32)), vec![], vec![], None)
            .unwrap();
        let initial = builder.add_constant(TestValue::Array(Array::scalar(9i32).unwrap()));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, initial], None)
            .unwrap();
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
        builder.add_instruction(AddOperation::new(), vec![], vec![value, value], None).unwrap();
        let body = builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
        assert_eq!(
            body.to_string(),
            indoc! {"
                lambda %0:ref<i32[]>, %1:ref<i32[]> .
                let %2:i32[] = zero [type=i32[]]
                    %3:i32[] = const 9
                    () = reference_write %1 %3
                    %4:i32[] = reference_read %0
                    %5:i32[] = add %4 %4
                in ()"},
        );

        let definition = KernelDefinition::new(operation.clone(), body.clone()).unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]>, %1:ref<i32[]> .
                let %2:i32[] = const 9
                    () = reference_write %1 %2
                    %3:i32[] = reference_read %0
                in ()"},
        );
        assert_eq!(definition.body().interface(), body.interface());
        assert_eq!(definition.body().effects(), body.effects());
        assert_eq!(
            definition.interpret(vec![Array::scalar(17i32).unwrap()], 1),
            Ok(vec![Array::scalar(9i32).unwrap()]),
        );

        // Simplifying before construction gives the same definition.
        let rebuilt = KernelDefinition::new(operation, body.into_simplified().unwrap()).unwrap();
        assert_eq!(rebuilt.body().to_string(), definition.body().to_string());
        assert_eq!(rebuilt.semantic_key().unwrap(), definition.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_new_keeps_instruction_order() {
        // The mask declares no access. Moving it to its first use would inspect the scratch after it was frozen.
        let parameter = KernelParameter::whole_array(
            ArrayType::new_static(DataType::Boolean, [2]),
            KernelParameterAccess::WriteOnly,
        )
        .unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();

        let mut builder = TestBuilder::new();
        let output = builder.add_input(operation.parameters()[0].body_type());
        let scratch = builder
            .add_instruction(
                ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap(),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        let initial = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![scratch, initial], None)
            .unwrap();
        let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![scratch], None).unwrap()[0];
        builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![scratch], None).unwrap();
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, mask], None).unwrap();

        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(operation, body).unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<bool[2]> .
                let %1:ref<i32[2]> = scratch [alignment=4]
                    %2:i32[2] = const [1, 2]
                    () = reference_write %1 %2
                    %3:bool[2] = window_mask %1
                    %4:i32[2] = reference_freeze %1
                    () = reference_write %0 %3
                in ()"},
        );
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::vector(vec![true, true]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_new_exchange_loops() {
        let parameters =
            [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly, KernelParameterAccess::WriteOnly]
                .map(|access| KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.to_vec()).unwrap();
        let point = KernelOperation::Extension(TestExtension::Exchange { publish: 1, receive: 1 });
        let definition = |count| {
            KernelDefinition::trace(call.clone(), |(references, _)| {
                let [local, partial, total] = references.as_slice() else { unreachable!() };
                let state = vec![partial.clone(), total.clone(), local.read()?];
                let state = local.context().for_loop(0..count, None, state, |_, mut state| {
                    state[0].write(&state[2])?;
                    state[0].context().bind(point.clone(), vec![], &state[..2])?;
                    state[2] = state[1].read()?;
                    Ok(state)
                })?;

                partial.write(&state[2])?;
                local.context().bind(point.clone(), vec![], &references[1..])?;
                Ok(())
            })
        };

        // Only the final publication survives an empty range. The last carry feeds that publication in every case. The
        // largest accepted count is the limit on the iterations and does not depend on the size of the expanded body.
        for count in [0, 3, 1024] {
            let definition = definition(count).unwrap();
            definition.verify().unwrap();
            let points =
                definition.body().instructions().iter().filter(|instruction| instruction.operation().is_exchange());
            assert_eq!(points.count(), count + 1);
        }

        assert_eq!(
            definition(1025).unwrap_err(),
            KernelError::Type(TypeError::invalid("exchange loops exceed the limit of 1024 unrolled iterations")),
        );

        // Expansion leaves an ordinary loop as it is, together with its regions.
        let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let context = references[0].context().clone();
            let state = context.for_loop(0..2, None, references, |_, state| {
                state[1].write(&state[0].read()?)?;
                state[0].context().bind(point.clone(), vec![], &state[1..])?;
                Ok(state)
            })?;
            context.for_loop(0..3, None, state, |_, state| {
                state[1].write(&state[2].read()?)?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<bool[]>, %1:ref<bool[]>, %2:ref<bool[]> .
                let %3:bool[] = reference_read %0
                    () = reference_write %1 %3
                    () = test_exchange %1 %2
                    %4:bool[] = reference_read %0
                    %5:i64[] = const 0
                    () = reference_write %1 %4
                    () = test_exchange %1 %2
                    %6:i64[], %7:ref<bool[]>, %8:ref<bool[]> = while [iteration_bound=3] %5 %1 %2 [
                        condition={
                            lambda %0:i64[], %1:ref<bool[]>, %2:ref<bool[]> .
                            let %3:i64[] = const 3
                                %4:bool[] = compare [direction=LessThan] %0 %3
                            in (%4)
                        },
                        body={
                            lambda %0:i64[], %1:ref<bool[]>, %2:ref<bool[]> .
                            let %3:bool[] = reference_read %2
                                %4:i64[] = const 1
                                () = reference_write %1 %3
                                %5:i64[] = add %0 %4
                            in (%5, %1, %2)
                        },
                    ]
                in ()"},
        );

        // A maximum number of iterations does not say how many times each rank will publish.
        let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let context = references[0].context().clone();
            context.while_loop(
                2,
                None,
                references,
                |_, state| state[0].read(),
                |body, state| {
                    state[1].write(&state[0].read()?)?;
                    body.bind(point.clone(), vec![], &state[1..])?;
                    Ok(state)
                },
            )?;
            Ok(())
        });
        assert_eq!(
            definition.unwrap_err(),
            KernelError::Type(TypeError::invalid("an exchange loop requires a statically known trip count")),
        );

        // Removing an empty loop cannot hide a copy that lacks its matching wait.
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context().clone();
            context.for_loop(0..0, None, references, |index, state| {
                state[1].write(&state[0].read()?)?;
                index.context().bind(point.clone(), vec![], &state[1..])?;
                index.context().async_copy(&state[0], &state[1])?;
                Ok(state)
            })?;
            Ok(())
        });
        let KernelError::Program(error) = definition.unwrap_err() else { unreachable!() };
        assert!(matches!(error.downcast_custom(), Some(KernelInitializationError::UnwaitedCopy { .. })));
    }

    #[test]
    fn test_kernel_definition_new_exchange_loop_dimensions() {
        let parameters = [
            (DataType::U32, KernelParameterAccess::ReadOnly),
            (DataType::Boolean, KernelParameterAccess::WriteOnly),
            (DataType::Boolean, KernelParameterAccess::WriteOnly),
        ]
        .map(|(data_type, access)| KernelParameter::whole_array(ArrayType::scalar(data_type), access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.to_vec()).unwrap();
        let point = KernelOperation::Extension(TestExtension::Exchange { publish: 1, receive: 1 });
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context().clone();
            context.for_loop(0..3, None, references, |index, state| {
                let context = index.context();
                let scalar = state[0].read()?;
                for _ in 0..2 {
                    let dimension = DimensionVariable::new("index", DimensionBounds::new(0, Some(5)).unwrap());
                    let decode = DimensionFromScalarOperation::new(dimension.into());
                    context.bind(decode, vec![], std::slice::from_ref(&scalar))?;
                }

                state[1].write(&context.lift(TestValue::Array(Array::scalar(true)?))?)?;
                context.bind(point.clone(), vec![], &state[1..])?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();

        // Each iteration decodes its own two dimensions, so no two iterations share an identity.
        let identities = definition.body().type_identity_signature().internal_identities();
        assert_eq!(identities.len(), 6);
        assert_eq!(identities.iter().collect::<HashSet<_>>().len(), 6);
    }

    #[test]
    fn test_kernel_definition_new_rejects_shard_maps() {
        // The identity map accepts a replicated scalar. A placed constant supplies its global input because kernel
        // parameters are unsharded.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh.clone(), 0);
        let boundary =
            ShardMapBoundary::new(mesh, vec![sharding.clone()], vec![sharding.clone()], vec!["x".to_owned()]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let mut identity = TestBuilder::new();

        let input = identity.add_input(boundary.local_input_type(0, &scalar).unwrap().into());
        let identity: TestProgram = identity.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let map = ShardMapOperation::from_program(&identity, vec![scalar.clone().into()], boundary).unwrap();
        let mut builder = TestBuilder::new();
        let region = builder.import_program(identity);
        let placed = Array::from_elements(scalar.with_sharding(sharding).unwrap(), &[0i32]).unwrap();
        let value = builder.add_constant(TestValue::Array(placed));
        let output = builder.add_instruction(map, vec![region], vec![value], None).unwrap()[0];
        let operation = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();

        // A dead map disappears before validation.
        let dead = builder.clone().build(vec![], vec![], vec![]).unwrap();
        let definition = KernelDefinition::new(operation.clone(), dead).unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda  .
                in ()"},
        );

        // Printing the output keeps the map live in both the entry region and an unselected branch.
        builder.add_instruction(PrintOperation::new("output"), vec![], vec![output], None).unwrap();
        let body = builder.build(vec![], vec![], vec![]).unwrap();
        let entry = body.entry_region_ref().id();

        assert_eq!(
            KernelDefinition::new(operation.clone(), body.clone()).unwrap_err(),
            KernelError::UnsupportedOperation {
                operation: SHARD_MAP_OPERATION_NAME,
                instruction: InstructionId::new(entry, 0),
            },
        );

        let (body, branch) = body_with_unselected_branch(body);
        assert_eq!(
            KernelDefinition::new(operation, body).unwrap_err(),
            KernelError::UnsupportedOperation {
                operation: SHARD_MAP_OPERATION_NAME,
                instruction: InstructionId::new(branch, 0),
            },
        );
    }

    #[test]
    fn test_kernel_definition_new_rejects_composites_with_kernel_rules() {
        let scalar = ArrayType::scalar(DataType::I32);
        let mut identity = TestBuilder::new();
        let input = identity.add_input(scalar.into());
        let identity: TestProgram = identity.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let rules = CustomRuleRegistration::new(CustomRuleDefinition::<TestValue, KernelOperation>::new("identity"));
        let mut builder = TestBuilder::new();
        let region = builder.import_program(identity);
        let value = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
        let composite = CompositeOperation::new(rules.reference());
        let output = builder.add_instruction(composite, vec![region], vec![value], None).unwrap()[0];
        builder.add_instruction(PrintOperation::new("output"), vec![], vec![output], None).unwrap();
        let body = builder.build(vec![], vec![], vec![]).unwrap();
        let instruction = InstructionId::new(body.entry_region_ref().id(), 0);
        assert_eq!(
            KernelDefinition::new(KernelCallOperation::new(Grid::empty(), vec![]).unwrap(), body).unwrap_err(),
            KernelError::UnsupportedOperation { operation: COMPOSITE_OPERATION_NAME, instruction },
        );
    }

    #[test]
    fn test_kernel_definition_new_nested_call_references() {
        // The nested copy writes a local block. Only the read belongs to the enclosing parameter.
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadOnly)]).unwrap();
        let inner = copy_definition();
        let mut builder = TestBuilder::new();
        let input = builder.add_input(operation.parameters()[0].body_type());

        let region = builder.import_region(inner.body().entry_region_ref());
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
        builder
            .add_instruction(KernelOperation::Call(inner.operation().clone()), vec![region], vec![value], None)
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();

        let definition = KernelDefinition::new(operation, body).unwrap();
        let input = definition.references().parameter(0).unwrap();
        assert_eq!(input.modes(), &BTreeSet::from([ReferenceAccessMode::Read]));
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]> .
                let %1:i32[] = reference_read %0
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
                    ] %1 [
                        body={
                            lambda %0:ref<i32[]>, %1:ref<i32[]> .
                            let %2:i32[] = reference_read %0
                                () = reference_write %1 %2
                            in ()
                        },
                    ]
                in ()"},
        );
    }

    #[test]
    fn test_kernel_definition_new_nested_call_effects() {
        // Both calls have empty bodies. Only the scalar conversion of the second call can fail.
        let operation = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let prefetch =
            KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], vec![ArrayType::scalar(DataType::I32)])
                .unwrap();
        let empty: TestProgram = TestBuilder::new().build(vec![], vec![], vec![]).unwrap();
        let mut inner = TestBuilder::new();
        inner.add_input(ArrayType::scalar(DataType::I32).into());
        let inner: TestProgram = inner.build(vec![], vec![Placeholder], vec![]).unwrap();

        let mut builder = TestBuilder::new();
        let pure = builder.import_program(empty);
        let checked = builder.import_program(inner);
        let value = builder.add_constant(TestValue::Array(Array::scalar(-1i32).unwrap()));
        builder.add_instruction(KernelOperation::Call(operation.clone()), vec![pure], vec![], None).unwrap();
        builder.add_instruction(KernelOperation::Call(prefetch), vec![checked], vec![value], None).unwrap();
        let body = builder.build(vec![], vec![], vec![]).unwrap();
        let definition = KernelDefinition::new(operation, body).unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda  .
                let %0:i32[] = const -1
                    () = kernel_call [grid=[], prefetch_0=i32[]] %0 [
                        body={
                            lambda %0:i32[] .
                            in ()
                        },
                    ]
                in ()"},
        );
        assert_eq!(
            definition.effects(),
            Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)).summary(),
        );
    }

    #[test]
    fn test_kernel_definition_new_validates_each_call_of_a_shared_body() {
        // The first call admits the store. Reusing its reference analysis must still check the second declaration.
        let writable =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadWrite)]).unwrap();
        let read_only =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadOnly)]).unwrap();
        let mut builder = TestBuilder::new();
        let shared = builder.import_program(write_body());
        let value = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
        builder.add_instruction(KernelOperation::Call(writable), vec![shared], vec![value], None).unwrap();
        builder.add_instruction(KernelOperation::Call(read_only), vec![shared], vec![value], None).unwrap();
        let body = builder.build(vec![], vec![], vec![]).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        assert_eq!(
            KernelDefinition::new(operation, body).unwrap_err(),
            KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: InstructionId::new(shared, 0),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_new_validates_calls_in_unselected_branches() {
        let inner = KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadOnly)]).unwrap();
        let mut builder = TestBuilder::new();
        let region = builder.import_program(write_body());
        let value = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
        builder.add_instruction(KernelOperation::Call(inner), vec![region], vec![value], None).unwrap();
        let branch = builder.build(vec![], vec![], vec![]).unwrap();
        let (body, branch) = body_with_unselected_branch(branch);
        let nested = body.entry_region_ref().with_id(branch).unwrap().instructions()[0].regions()[0];

        let operation = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        assert_eq!(
            KernelDefinition::new(operation, body).unwrap_err(),
            KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: InstructionId::new(nested, 0),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_new_rejects_incompatible_nested_call_placements() {
        // A read-write destination receives the second placed input and returns it with the same placement.
        let inner = copy_definition().with_parameter_access(1, KernelParameterAccess::ReadWrite).unwrap();
        let mesh_x = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let mesh_y = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let source = scalar.clone().with_sharding(Sharding::replicated(mesh_x, 0)).unwrap();
        let destination = scalar.with_sharding(Sharding::replicated(mesh_y, 0)).unwrap();

        let mut builder = TestBuilder::new();
        let region = builder.import_region(inner.body().entry_region_ref());
        let first = builder.add_constant(TestValue::Array(Array::from_elements(source, &[1i32]).unwrap()));
        let second =
            builder.add_constant(TestValue::Array(Array::from_elements(destination.clone(), &[2i32]).unwrap()));
        let output = builder.add_variable(destination.into());
        builder.add_instruction_unchecked(Instruction::new(
            KernelOperation::Call(inner.operation().clone()),
            vec![first, second],
            vec![output],
            vec![region],
        ));
        let body = builder.build(vec![], vec![], vec![]).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        assert_eq!(
            KernelDefinition::new(operation, body).unwrap_err(),
            KernelError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh",
            ))),
        );
    }

    #[test]
    fn test_kernel_definition_new_rejects_invalid_nested_call_outputs() {
        // Bypass instruction type inference to exercise validation of the declared outputs of an existing program.
        let operation = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let inner = copy_definition();
        let call = KernelOperation::Call(inner.operation().clone());
        let mut builder = TestBuilder::new();
        let region = builder.import_region(inner.body().entry_region_ref());
        let value = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));

        let mut missing = builder.clone();
        missing.add_instruction_unchecked(Instruction::new(call.clone(), vec![value], vec![], vec![region]));
        let body = missing.build(vec![], vec![], vec![]).unwrap();
        let instruction = InstructionId::new(body.entry_region_ref().id(), 0);

        assert_eq!(
            KernelDefinition::new(operation.clone(), body).unwrap_err(),
            KernelError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` at {instruction} produces 1 outputs but the instruction declares 0",
            ))),
        );

        let wrong_type = builder.add_variable(ArrayType::scalar(DataType::F32).into());
        builder.add_instruction_unchecked(Instruction::new(call, vec![value], vec![wrong_type], vec![region]));
        let body = builder.build(vec![], vec![], vec![]).unwrap();
        let instruction = InstructionId::new(body.entry_region_ref().id(), 0);

        assert_eq!(
            KernelDefinition::new(operation, body).unwrap_err(),
            KernelError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` at {instruction} output 0 has type `i32[]` but the instruction output \
                 atom has type `f32[]`",
            ))),
        );
    }

    #[test]
    fn test_kernel_definition_trace() {
        let explicit = copy_definition();
        let traced: KernelDefinition = KernelDefinition::trace(explicit.operation().clone(), |(references, _)| {
            references[1].write(&references[0].read()?)
        })
        .unwrap();

        assert_eq!(
            traced.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]>, %1:ref<i32[]> .
                let %2:i32[] = reference_read %0
                    () = reference_write %1 %2
                in ()"},
        );
        assert_eq!(traced.semantic_key().unwrap(), explicit.semantic_key().unwrap());
        assert_eq!(traced.body().interface(), explicit.body().interface());
    }

    #[test]
    fn test_kernel_definition_trace_failure() {
        let error = ProgramError::MalformedProgram("traceable helper rejected its arguments".to_owned());
        let operation = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        assert_eq!(
            KernelDefinition::<NoKernelExtension>::trace(operation, |_| Err(error.clone())).unwrap_err(),
            KernelError::Program(error),
        );
    }

    #[test]
    fn test_kernel_definition_trace_with_prefetch() {
        let definition = prefetch_definition();
        assert_eq!(definition.body().input_types(), definition.operation().body_input_types());
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:ref<i32[]>, %2:dimension<0>, %3:i32[] .
                let () = reference_write %1 %3
                in ()"},
        );
    }

    #[test]
    fn test_kernel_definition_with_parameter_access() {
        // The body of a copy only reads its source, which may therefore be declared with or without an output.
        let copy = copy_definition();
        let aliased = copy.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        assert_eq!(aliased.references().parameter(0).unwrap().access(), KernelParameterAccess::ReadWrite);
        assert_eq!(aliased.references().parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::Read]));
        assert_eq!(aliased.operation().input_types(), copy.operation().input_types());
        assert_eq!(aliased.operation().output_types(), vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32)); 2]);
        assert_eq!(aliased.body().entry_region().content_identity(), copy.body().entry_region().content_identity());

        let restored = aliased.with_parameter_access(0, KernelParameterAccess::ReadOnly).unwrap();
        assert_eq!(restored.operation(), copy.operation());
        assert_eq!(restored.semantic_key().unwrap(), copy.semantic_key().unwrap());

        // The body writes its destination, which a read-only declaration does not admit.
        let entry = copy.body().entry_region_ref().id();
        assert_eq!(
            copy.with_parameter_access(1, KernelParameterAccess::ReadOnly).unwrap_err(),
            KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 1,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: InstructionId::new(entry, 1),
            }),
        );
        assert_eq!(
            copy.with_parameter_access(2, KernelParameterAccess::ReadOnly).unwrap_err(),
            KernelError::Type(TypeError::invalid(format!("`{KERNEL_CALL_OPERATION_NAME}` has no parameter 2"))),
        );
    }

    #[test]
    fn test_kernel_definition_with_parameter_access_preserves_identities() {
        // Recreating the coordinate types from their bounds would break their identity with the body inputs.
        let dynamic = dynamic_definition("count", 4, true);
        let changed = dynamic.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        assert_eq!(changed.operation().grid(), dynamic.operation().grid());
        assert_eq!(changed.operation().coordinate_types(), dynamic.operation().coordinate_types());
        assert_eq!(dynamic.body().input_types(), changed.operation().body_input_types());

        let prefetched = prefetch_definition();
        let changed = prefetched.with_parameter_access(1, KernelParameterAccess::ReadWrite).unwrap();
        assert_eq!(changed.operation().prefetch_types(), prefetched.operation().prefetch_types());
        assert_eq!(changed.operation().parameters()[1].mapping(), prefetched.operation().parameters()[1].mapping());
        assert_eq!(prefetched.body().input_types(), changed.operation().body_input_types());
    }

    #[test]
    fn test_kernel_definition_operation() {
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadWrite)]).unwrap();
        let definition = KernelDefinition::new(operation.clone(), write_body()).unwrap();
        assert_eq!(definition.operation(), &operation);
    }

    #[test]
    fn test_kernel_definition_body() {
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::WriteOnly)]).unwrap();
        let definition = KernelDefinition::new(operation, write_body()).unwrap();

        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]> .
                let %1:i32[] = const 1
                    () = reference_write %0 %1
                in ()"},
        );
    }

    #[test]
    fn test_kernel_definition_references() {
        let definition = prefetch_definition();
        let references = definition.references();
        assert_eq!(references.parameters().len(), 4);

        let input = references.parameter(0).unwrap();
        assert_eq!(input.access(), KernelParameterAccess::ReadOnly);
        assert_eq!(input.modes(), &BTreeSet::new());

        let output = references.parameter(1).unwrap();
        assert_eq!(output.access(), KernelParameterAccess::WriteOnly);
        assert_eq!(output.modes(), &BTreeSet::from([ReferenceAccessMode::Write]));
        assert_eq!(references.parameter(2), None);
        assert_eq!(references.parameter(3), None);
    }

    #[test]
    fn test_kernel_definition_effects() {
        // The local reference state of a body is derived from its accesses and is never an explicit declaration.
        let copy = copy_definition();
        assert_eq!(copy.effects(), copy.body().effects());
        assert_eq!(copy.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
        assert!(!copy.effects().has_explicit_ordered_state());

        // Mapping and conversion assertions are added to the effects of the body.
        let assertion = EffectClasses::single(EffectClass::OrderedAssertion);
        let division = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        assert_eq!(division.body().effects(), EffectsSummary::PURE);
        assert_eq!(division.effects(), Effects::explicit(assertion).summary());

        let prefetch = prefetch_definition();
        assert_eq!(prefetch.effects().classes(), assertion.union(EffectClasses::single(EffectClass::OrderedState)));
        assert!(prefetch.effects().is_retained_when_unused());
        assert!(!prefetch.effects().has_explicit_ordered_state());

        // A specialized total mapping and an empty body leave a pure call.
        let two = Array::scalar(2i32).unwrap();
        assert_eq!(division.specialize_prefetch(&[two]).unwrap().effects(), EffectsSummary::PURE);
    }

    #[test]
    fn test_kernel_definition_specialize_grid() {
        let definition = dynamic_definition("count", 4, true);
        let specialized = definition.specialize_grid(&[2, 2]).unwrap();
        assert_eq!(
            specialized.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]>, %1:dimension<program_0 ∈ [0, 3)>, %2:dimension<program_1 ∈ [0, 3)> .
                in ()"},
        );

        let body = definition.body().entry_region().content_identity();
        assert_eq!(specialized.body().entry_region().content_identity(), body);
        assert_ne!(specialized.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(
            specialized.semantic_key().unwrap(),
            dynamic_definition("other", 4, true).specialize_grid(&[2, 2]).unwrap().semantic_key().unwrap(),
        );
        assert_eq!(specialized.interpret(vec![Array::scalar(7i32).unwrap()], 4), Ok(vec![]));
        assert_eq!(
            definition.specialize_grid(&[2, 3]).unwrap_err(),
            KernelError::Grid(GridError::Dimension(DimensionError::InputDimensionMismatch {
                dimension: "count".to_owned(),
                expected: 2,
                actual: 3,
            })),
        );
    }

    #[test]
    fn test_kernel_definition_specialize_prefetch() {
        let definition = prefetch_definition();
        let offset = Array::scalar(2i32).unwrap();
        let specialized = definition.specialize_prefetch(std::slice::from_ref(&offset)).unwrap();

        assert_eq!(specialized.body().input_types(), specialized.operation().body_input_types());
        assert_eq!(
            specialized.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:ref<i32[]>, %2:dimension<0> .
                let %3:i32[] = const 2
                    () = reference_write %1 %3
                in ()"},
        );

        let input = Array::vector(vec![0i32; 8]).unwrap();
        let expected = Ok(vec![offset.clone()]);
        assert_eq!(definition.interpret(vec![input.clone(), offset.clone()], 1), expected);
        assert_eq!(specialized.interpret(vec![input], 1), expected);

        // The value of a specialized constant participates in the key, independently of the original definition.
        let different = definition.specialize_prefetch(&[Array::scalar(3i32).unwrap()]).unwrap();
        let equivalent = prefetch_definition().specialize_prefetch(&[offset]).unwrap();
        assert_ne!(specialized.semantic_key().unwrap(), different.semantic_key().unwrap());
        assert_eq!(specialized.semantic_key().unwrap(), equivalent.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_specialize_prefetch_rejects_out_of_bounds_values() {
        let definition = prefetch_definition();
        let input = Array::vector(vec![0i32; 8]).unwrap();
        let invalid = Array::scalar(8i32).unwrap();
        let expected = KernelError::Program(ProgramError::custom(DimensionError::RequirementViolation {
            message: format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `offset` = 8 is outside its \
                 declared bounds [0, 8)",
            ),
        }));

        assert_eq!(definition.specialize_prefetch(std::slice::from_ref(&invalid)).unwrap_err(), expected);
        assert_eq!(definition.interpret(vec![input, invalid], 1), Err(ProgramError::custom(expected)));
    }

    #[test]
    fn test_kernel_definition_specialize_prefetch_rebuilds_mappings() {
        // The table window starts at the prefetched block index times the block extent, which may overflow for an
        // unbounded index and so requires a runtime assertion before specialization.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(1)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, vec![8]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::Prefetch(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, vec![2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(operation, |(references, _, _)| {
            references[1].write(&references[0].read()?)
        })
        .unwrap();

        assert_eq!(
            definition.operation().parameters()[0].mapping().program().effects().classes(),
            EffectClasses::single(EffectClass::OrderedAssertion),
        );

        // Specialization folds the start to a constant, so every mapping is pure.
        let block = Array::scalar(2i32).unwrap();
        let specialized = definition.specialize_prefetch(std::slice::from_ref(&block)).unwrap();
        assert_eq!(
            specialized.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:ref<i32[2]>, %2:dimension<0> .
                let %3:i32[2] = reference_read %0
                    () = reference_write %1 %3
                in ()"},
        );
        assert_eq!(
            specialized.operation().parameters()[0].mapping().program().to_string(),
            indoc! {"
                lambda %0:dimension<0> .
                let %1:dimension<4> = const 4
                in (%1)"
            },
        );
        assert_eq!(
            specialized
                .operation()
                .parameters()
                .iter()
                .map(|parameter| parameter.mapping().program().effects().classes())
                .collect::<Vec<_>>(),
            vec![EffectClasses::NONE; 2],
        );

        // The runtime prefetch value and its specialization select the same window.
        let table = Array::vector((0..8).collect::<Vec<i32>>()).unwrap();
        let expected = Ok(vec![Array::vector(vec![4i32, 5]).unwrap()]);
        assert_eq!(definition.interpret(vec![table.clone(), block], 1), expected);
        assert_eq!(specialized.interpret(vec![table], 1), expected);
    }

    #[test]
    fn test_kernel_definition_into_parts() {
        let expected = copy_definition();
        let (operation, body, references) = expected.clone().into_parts();
        assert_eq!(&operation, expected.operation());
        assert_eq!(body.entry_region().content_identity(), expected.body().entry_region().content_identity());
        assert_eq!(&references, expected.references());
    }

    #[test]
    fn test_trace_kernel() {
        // Tracing the same branches with an unused capture should be indistinguishable from tracing only the inputs
        // they need. A manual trace retains the precise region signatures provided by the caller.
        let operation = copy_definition().operation().clone();

        let write = |mut references: Vec<KernelTracer>, extra: bool| {
            let predicate = references[0].context().lift(TestValue::Array(Array::scalar(true)?))?;
            if extra {
                references.push(predicate.clone());
            }

            predicate.condition(
                |inputs| inputs[1].write(&inputs[0].read()?),
                |inputs| inputs[1].write(&inputs[1].context().lift(TestValue::Array(Array::scalar(0i32)?))?),
                references,
            )
        };

        let direct = KernelDefinition::trace(operation.clone(), |(inputs, _)| write(inputs, false)).unwrap();
        let explicit = KernelDefinition::trace(operation.clone(), |(inputs, _)| write(inputs, true)).unwrap();
        let generated = trace_kernel(operation, |(inputs, _, _)| write(inputs, true)).unwrap();
        assert_ne!(explicit.semantic_key().unwrap(), direct.semantic_key().unwrap());
        assert_eq!(generated.semantic_key().unwrap(), direct.semantic_key().unwrap());
        assert_eq!(generated.references(), direct.references());
        assert_eq!(generated.body().to_string(), direct.body().to_string());

        let input = Array::scalar(11i32).unwrap();
        assert_eq!(generated.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }
}
