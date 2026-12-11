//! Functional kernel calls whose block references are confined to an attached body region.
//!
//! A kernel is an ordinary Ryft program, its _body_, that runs once per point of a logical [`Grid`] and that accesses
//! arrays only through references to block windows of those arrays. The call that applies a kernel owns the full array
//! signature, and the body sees only the window of each array that belongs to the current grid point. Each
//! [`KernelParameter`] declares the full array type of one parameter, its [`KernelParameterAccess`], and the
//! [`BlockMapping`] that selects its window for every grid point, and it derives the logical block reference type
//! through which the body accesses that window. Compiler, launch, and schedule metadata are intentionally absent, so
//! one definition serves every compiler adapter and the interpreter.
//!
//! # Call Boundary
//!
//! [`KernelCallOperation`] is the higher-order [`KERNEL_CALL_OPERATION_NAME`] operation, which has exactly one attached
//! body region. The body inputs are the block references in parameter order, then one dimension coordinate per grid
//! axis, and then the scalar prefetched rank-0 integer arrays, whose values the block mappings receive as dimensions
//! after the grid coordinates. The body returns no values, because its stores produce the results of the call. Outside
//! the call, every parameter that is not write-only contributes an ordinary array input, the scalar prefetched arrays
//! follow those inputs, and every parameter that is not read-only contributes an ordinary array result. A read-write
//! parameter therefore contributes one input and one result that may share storage (refer to
//! [`KernelCallOperation::aliases`]), and no reference or input mutation is visible outside the call. A mapping or
//! scalar prefetch conversion that may fail is an observable assertion of the call itself, and
//! [`KernelDefinition::effects`] summarizes it together with the effects of the body.
//!
//! # Definitions and Validation
//!
//! [`KernelDefinition`] pairs a call with an immutable body that it validated before retaining either.
//! [`KernelDefinition::new`] and the tracing constructors [`KernelDefinition::trace`] and
//! [`KernelDefinition::trace_with_prefetch`] reject a body whose interface does not match the call signature, a body
//! that contains a [`shard_map`](ryft_core::ShardMapOperation) anywhere in its attached region closure, and a body
//! whose reference accesses [`validate_kernel_body`] rejects against the declared parameter accesses. This boundary
//! validation does not grant execution. [`VerifiedKernel`](crate::compilation::VerifiedKernel) additionally verifies
//! initialization, bounds, complete output coverage, and the disjointness of mutable windows across grid points before
//! a compiler adapter admits a definition. Interpretation in [`interpretation`](crate::interpretation) checks
//! initialization, output coverage, and races as well before it replays a body.
//!
//! Dynamic grid extents and scalar prefetched values are specialized after tracing.
//! [`KernelDefinition::specialize_grid`] and [`KernelDefinition::specialize_prefetch`] bind grid extents and scalar
//! prefetched values of an existing definition without retracing its body. These functions produce a new definition
//! that is validated again, so no validation remains attached to changed semantics. Construction and validation
//! failures are reported as [`KernelError`]s.
//!
//! A definition holds its body in simplified form. [`KernelDefinition::new`] removes dead work with
//! [`Program::into_simplified`](ryft_core::Program::into_simplified) before it validates the body, so an instruction
//! that has no observable consequence and whose results nothing uses is never part of a kernel. Validation,
//! qualification, interpretation, scheduling, serialization, semantic keys, and every compiler adapter therefore see
//! the same instructions, and none of them depends on whether a caller simplified the body first.
//!
//! # Semantic Keys
//!
//! [`KernelDefinition::semantic_key`] encodes the call and body of a definition into the same wire records as its
//! portable source (refer to [`serialization`](crate::serialization)), projects out what is not semantic (i.e.,
//! diagnostic provenance, nominal dimension names, and grid axis names), and serializes the result canonically after a
//! header that carries [`KERNEL_KEY_VERSION`](crate::serialization::KERNEL_KEY_VERSION). The key numbers nominal
//! dimension identities in occurrence order, retains exact constant bytes and floating-point bits, and rejects
//! operations whose identity is local to the process. It covers every valid definition, including features outside the
//! transport schema, which records used only for semantic keys encode. Execution integrations combine it with the
//! complete configuration key of a compiler adapter before reusing compiled work.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt::Display;

use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, SerializedProgram, deserialize_bounded_records,
};
use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayReferenceTransform, ArraySliceAxis,
    ArrayType, Context, DataType, Dimension, DimensionBounds, DimensionError, DimensionFromScalar,
    DimensionFromScalarOperation, DimensionType, DimensionVariable, EagerContext, EffectClass, EffectClasses, Effects,
    EffectsSummary, FlatProgram, InputRegionProvenance, InstructionId, LogicalMesh, MAX_DIMENSION_EXTENT, Operation,
    OperationFormatter, PadOperation, PartialEvaluationContext, PartialEvaluationDriver, PartialEvaluationValue,
    PartiallyEvaluatableOperation, Placeholder, ProgramBuilder, ProgramError, ProgramKey, ReferenceAccessDescriptor,
    ReferenceAccessMode, ReferenceAccessOperation, ReferenceType, RegionInterface, RegionRef, RegionSlot,
    SemanticKeyEncoder, SerializedArrayType, SerializedDimension, ShardableType, Sharding, Tracer, TracingContext,
    Type, TypeError, TypeIdentityRenaming, Typed, TypedProgram,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::authoring::validate_kernel_call;
use crate::grids::{Grid, GridError, SerializedGridAxis};
use crate::initialization::may_exceed_qualification_limit;
use crate::interpretation::DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
use crate::mappings::{BlockMapping, BlockMappingError, BoundaryPolicy};
use crate::operations::{KernelExtension, KernelOperation, NoKernelExtension};
use crate::serialization::KernelSerializationError;
use crate::validation::{
    KernelBoundaryContract, KernelParameterAccess, KernelReferenceSummary, KernelValidationError, validate_kernel_body,
};

// TODO(eaplatanios): Review this module.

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
    MappingInputCount {
        parameter: usize,

        /// Number of grid axes plus the number of scalar prefetched arrays.
        expected: usize,

        /// Number of inputs of the mapping program.
        actual: usize,
    },

    #[error(
        "kernel parameter {parameter} mapping inputs {first_input} and {second_input} share a dimension identity but \
         may differ"
    )]
    MappingInputIdentity {
        parameter: usize,

        /// Index of the first mapping input, which supplies a grid coordinate.
        first_input: usize,

        /// Index of the later mapping input with the same identity. This input supplies another grid coordinate or a
        /// prefetched value.
        second_input: usize,
    },

    #[error("kernel parameter {parameter} mapping input {input} admits {actual}, but the grid requires {expected}")]
    MappingInputBounds {
        parameter: usize,
        input: usize,

        /// Coordinate interval required by the declared grid envelope.
        expected: DimensionBounds,

        /// Coordinate interval admitted by the mapping input.
        actual: DimensionBounds,
    },
}

/// Full logical array, declared access, and window mapping for one body reference input.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelParameter {
    /// Full array type at the functional outer boundary.
    r#type: ArrayType,

    /// Access permitted on this parameter's body reference.
    access: KernelParameterAccess,

    /// Pure mapping from grid points to windows, with an explicit boundary policy.
    mapping: BlockMapping,

    /// Canonical reference type derived from the full array and logical block by the array slice transform rules.
    body_type: ArrayIrType,
}

impl KernelParameter {
    /// Creates a parameter whose block rank agrees with its full array rank. The reference type is derived by the
    /// canonical [`ArrayReferenceTransform::Slice`] type rules, which preserve the layout and memory of a whole window
    /// and derive the layout and memory of a partial window. Masked windows have a fixed logical block type derived by
    /// slicing the valid origin window and applying the canonical padding type rules of [`PadOperation`]. Their
    /// private tile storage has no required physical layout. Invalid elements are accessible only through masked
    /// memory operations with an explicit fallback, and padding does not initialize them.
    ///
    /// The full array type is physical. It has a physical element data type (i.e., neither `token` nor `zero`), a
    /// static addressable shape within [`MAX_DIMENSION_EXTENT`], and no sharding, because a kernel runs on one device
    /// and every type in its body follows from its parameters. How an argument is placed is a property of the call
    /// (refer to [`KernelCallOperation`]), which accepts placed inputs of this type.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Mapping`] with [`BlockMappingError::RankMismatch`] when the block rank of `mapping`
    /// differs from the rank of `type`. Returns [`KernelError::Type`] or [`KernelError::Program`] when `type` has a
    /// non-physical element data type, a dynamic shape, an extent exceeding [`MAX_DIMENSION_EXTENT`], a sharding, or
    /// an invalid layout or unrepresentable storage size, or when the slice, padding, or addressing rules reject the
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

        ArrayAddressing::new(referent.clone())?;
        let body_type = ArrayIrType::Reference(ReferenceType::new(referent));
        Ok(Self { r#type, access, mapping, body_type })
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

    /// Returns a parameter with `type` as its full array type and the same access and window mapping, recomputing its
    /// canonical body reference type.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::new`] for `type` and the retained mapping.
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

    /// Returns the canonical logical reference type of this parameter inside the body. Windows that cover the whole
    /// array retain the complete array type, and partial windows use the existing slice rules for layout and memory.
    /// Masked windows use a private padded tile with no required physical layout.
    #[inline]
    pub fn body_type(&self) -> ArrayIrType {
        self.body_type.clone()
    }

    /// Returns the canonical logical array type of the window that this parameter exposes inside the body, which is
    /// the referent of [`Self::body_type`].
    #[inline]
    pub fn referent_type(&self) -> &ArrayType {
        let ArrayIrType::Reference(reference) = &self.body_type else { unreachable!() };
        reference.referent()
    }

    /// Encodes this [`KernelParameter`] into its [`SerializedKernelParameter`] wire representation using `encoder`.
    fn encode(&self, encoder: &mut SerializationEncoder) -> Result<SerializedKernelParameter, SerializationError> {
        let r#type = self.r#type.encode(encoder)?;
        let (mapping, block_shape, boundary_policy) = self.mapping.encode(encoder)?;
        Ok(SerializedKernelParameter { r#type, access: self.access, mapping, block_shape, boundary_policy })
    }

    /// Encodes this [`KernelParameter`] into its [`KernelParameterKey`] semantic key record using `encoder`.
    fn encode_key(&self, encoder: &mut SemanticKeyEncoder) -> Result<KernelParameterKey, SerializationError> {
        let r#type = self.r#type.encode(encoder.encoder())?;
        let (mapping, block_shape, boundary_policy) = self.mapping.encode_key(encoder)?;
        Ok(KernelParameterKey { r#type, access: self.access, mapping, block_shape, boundary_policy })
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
/// results omit read-only parameters. A read-write parameter therefore contributes one ordinary input and one ordinary
/// result. This functional alias relationship does not expose a reference state slot or permit an input mutation
/// visible outside the call. The body returns no values, because its stores produce the declared array results.
///
/// The parameter and scalar prefetch types are physical and have no sharding, because a kernel runs on one device.
/// Placement belongs to the call. An input may have a sharding that places it over a mesh and that records manual
/// variation, as long as it carries no pending reduction and every such input uses the same mesh. A kernel cannot be
/// assumed to produce the same result on every device, so when an input varies along manual axes, every result varies
/// along them too. A write-only result has its declared type, placed replicated on the mesh of the inputs when it
/// varies, which is how a custom call types a result without a declared sharding. The result of a read-write
/// parameter is the storage of its input and has exactly the type of that input, which is what the alias of a custom
/// call requires, so that input must itself vary along every manual axis along which another input varies. Whether a
/// placed input is the local shard that one device can run the kernel on is decided where a kernel is compiled for a
/// backend and not here.
///
/// The effects of a call describe a qualified definition. Staging through
/// [`KernelCallFamily::stage_kernel_call`](crate::authoring::KernelCallFamily::stage_kernel_call), and therefore
/// through [`KernelCallContext::call_kernel`](crate::authoring::KernelCallContext::call_kernel) and
/// [`call_kernel_in`](crate::authoring::call_kernel_in), verifies the definition with
/// [`validate_kernel_call`] first, which rejects every launch that fails static qualification (e.g., a write-only
/// output that the body never writes). A builder that places an explicitly constructed [`KernelCallOperation`] or
/// [`KernelDefinition`] in a program directly must call [`validate_kernel_call`] itself, because the call declares
/// no effect for such a failure. On a verified definition, the call declares an [`EffectClass::OrderedAssertion`] of
/// its own whenever any of the following conditions may cause specialization, launch qualification, or window
/// evaluation to fail.
///
///   - A mapping program has an assertion effect (e.g., a division by a prefetched dimension that may be zero).
///   - A scalar prefetched value is converted to a dimension, which fails for a negative or out-of-bounds value even
///     when the call has no parameters.
///   - The grid retains an unspecialized dynamic extent, or an empty grid accompanies a non-empty write-only output.
///   - A parameter's [`BlockMapping`] cannot prove from the grid extents, the mapping output bounds, and the full
///     array shape that [`BlockMapping::evaluate`] succeeds for every grid point.
///   - Static qualification may run out of [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS`], the budget that
///     staging verifies with, because the grid has more points than that and qualifying a parameter enumerates them,
///     or because the launch has more carry cases than that (refer to
///     [`validate_kernel_initialization`](crate::initialization::validate_kernel_initialization)). The call alone
///     decides this, so every read-write parameter counts as one that the body writes non-atomically, and a call may
///     declare the assertion although the qualification of its definition finishes. Staging cannot decide such a
///     call, and a consumer with a larger budget may still find that it fails. A consumer that verifies the definition
///     discharges this assertion, so the effects of a [`VerifiedKernel`](crate::compilation::VerifiedKernel) exclude
///     it.
///
/// Such a failure is observable even when the results of the call are unused, so simplification retains the call and
/// preserves its order relative to other ordered effects. A call whose mapping programs are total, that converts no
/// scalar prefetched value, whose windows are proven (e.g., whole array windows, or tiles whose grid fits the array),
/// and whose qualification cannot run out of the staging budget by the last condition declares no effect, so it is
/// eliminated like pure work when its body is pure as well. [`KernelDefinition::effects`] combines these effects with
/// those of the body.
///
/// Partial evaluation keeps the call residual even when all inputs are known, so the kernel body runs only when
/// the residual program executes. It can [specialize](KernelDefinition::specialize_prefetch) concrete scalar
/// prefetch inputs that do not vary across manual mesh axes when effect ordering permits and the specialized call
/// passes the same staging checks with unchanged output types.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelCallOperation {
    /// Logical execution grid, independent of native launch dimensions.
    grid: Grid,

    /// Logical array parameters in body input order.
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
    pub fn new(grid: Grid, parameters: Vec<KernelParameter>) -> Result<Self, KernelError> {
        Self::new_with_prefetch(grid, parameters, vec![])
    }

    /// Creates a call with scalar prefetched arrays after its ordinary array inputs. Each mapping takes grid
    /// coordinates followed by checked dimensions converted from these rank-0 integer arrays. Body inputs append the
    /// original scalar arrays after references and coordinates. Values must be explicitly specialized before
    /// executable qualification, which preserves the ordinary array ABI at native call boundaries. A prefetched
    /// dimension cannot share its identity with a grid coordinate, because specialization binds it to a constant.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] when a prefetched type is not a rank-0 integer array type, has an invalid layout,
    /// or has a sharding, [`KernelError::MappingInputCount`] when a mapping does not take one input per grid axis and
    /// prefetched array, [`KernelError::MappingInputIdentity`] when two mapping inputs that may differ share a
    /// dimension identity, and [`KernelError::MappingInputBounds`] when a mapping input excludes a grid coordinate.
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

        let maximum_extents = grid
            .axes()
            .iter()
            .map(|axis| match axis.extent() {
                Dimension::Static(extent) => *extent,
                Dimension::Dynamic(variable) => variable.bounds().upper().unwrap() - 1,
            })
            .collect::<Vec<_>>();

        for (parameter, metadata) in parameters.iter().enumerate() {
            let actual = metadata.mapping.program().input_types().len();
            let expected = grid.rank() + prefetch_types.len();
            if actual != expected {
                return Err(KernelError::MappingInputCount { parameter, expected, actual });
            }

            // A permanently empty grid has no coordinate bindings to validate. Otherwise every mapping must admit
            // the full coordinate envelope, including zero for axes whose runtime extent can also be zero.
            if !maximum_extents.contains(&0) {
                for (input, (r#type, &maximum)) in
                    metadata.mapping.program().input_types().iter().zip(&maximum_extents).enumerate()
                {
                    let ArrayIrType::Dimension(r#type) = r#type else { unreachable!() };
                    for (first_input, first_type) in
                        metadata.mapping.program().input_types().iter().take(input).enumerate()
                    {
                        let ArrayIrType::Dimension(first_type) = first_type else { unreachable!() };
                        if first_type.variable().is_some()
                            && first_type.variable() == r#type.variable()
                            && (maximum > 1 || maximum_extents[first_input] > 1)
                        {
                            return Err(KernelError::MappingInputIdentity {
                                parameter,
                                first_input,
                                second_input: input,
                            });
                        }
                    }
                    let expected = DimensionBounds::non_negative(Some(maximum)).unwrap();
                    let actual = r#type.bounds();
                    if !actual.contains_bounds(expected) {
                        return Err(KernelError::MappingInputBounds { parameter, input, expected, actual });
                    }
                }
            }

            // Specialization binds every prefetched dimension to a constant, which cannot preserve a runtime equality
            // with a remaining grid coordinate, so `BlockMapping::specialize` rejects such a shared identity for every
            // prefetched value, even on an empty grid.
            let input_types = metadata.mapping.program().input_types();
            let (coordinate_types, prefetch_input_types) = input_types.split_at(grid.rank());
            for (offset, prefetch_type) in prefetch_input_types.iter().enumerate() {
                let ArrayIrType::Dimension(prefetch_type) = prefetch_type else { unreachable!() };
                for (first_input, r#type) in coordinate_types.iter().enumerate() {
                    let ArrayIrType::Dimension(r#type) = r#type else { unreachable!() };
                    if prefetch_type.variable().is_some() && r#type.variable() == prefetch_type.variable() {
                        return Err(KernelError::MappingInputIdentity {
                            parameter,
                            first_input,
                            second_input: grid.rank() + offset,
                        });
                    }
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
            if coordinate_types[..axis].iter().any(|earlier| earlier.variable() == Some(variable)) {
                return Err(TypeError::invalid(format!(
                    "kernel coordinate {axis} repeats an earlier coordinate identity",
                ))
                .into());
            }
            if operation
                .grid
                .axes()
                .iter()
                .any(|axis| matches!(axis.extent(), Dimension::Dynamic(extent) if extent == variable))
            {
                return Err(TypeError::invalid(format!(
                    "kernel coordinate {axis} repeats a dynamic grid extent identity",
                ))
                .into());
            }
            if operation.parameters.iter().any(|parameter| {
                parameter.mapping.program().input_types()[operation.grid.rank()..].iter().any(
                    |r#type| matches!(r#type, ArrayIrType::Dimension(r#type) if r#type.variable() == Some(variable)),
                )
            }) {
                return Err(TypeError::invalid(format!(
                    "kernel coordinate {axis} repeats a scalar prefetch mapping input identity",
                ))
                .into());
            }
        }

        operation.coordinate_types = coordinate_types;
        Ok(operation)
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

    /// Returns coordinate types in logical grid axis order. Each identity belongs to this call definition and admits
    /// indices from zero up to the maximum possible extent. Empty axes use `[0, 1)` because no invocation occurs.
    #[inline]
    pub fn coordinate_types(&self) -> &[DimensionType] {
        &self.coordinate_types
    }

    /// Returns the rank-0 integer array types in scalar prefetch order.
    #[inline]
    pub fn prefetch_types(&self) -> &[ArrayType] {
        &self.prefetch_types
    }

    /// Returns the body signature, which consists of the block references, then the dimension coordinates, and then
    /// the scalar prefetched arrays.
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
    pub fn input_types(&self) -> Vec<ArrayIrType> {
        self.parameters
            .iter()
            .filter(|parameter| parameter.access != KernelParameterAccess::WriteOnly)
            .map(|parameter| ArrayIrType::Array(parameter.r#type.clone()))
            .chain(self.prefetch_types.iter().cloned().map(ArrayIrType::Array))
            .collect()
    }

    /// Returns the declared result types in parameter order, which are the result types of a call on inputs without a
    /// sharding. [`Self::output_types_for`] returns the result types for placed inputs.
    pub fn output_types(&self) -> Vec<ArrayIrType> {
        self.parameters
            .iter()
            .filter(|parameter| parameter.access != KernelParameterAccess::ReadOnly)
            .map(|parameter| ArrayIrType::Array(parameter.r#type.clone()))
            .collect()
    }

    /// Returns the result types of this call for the provided actual `input_types`, which may be placed (refer to the
    /// type documentation). The result of a read-write parameter has the type of its input. A write-only result has
    /// its declared type, replicated on the mesh of the inputs and varying along each manual axis along which an input
    /// varies when there is such an axis.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] when an input is not its declared array type up to its sharding, when an input's
    /// sharding is invalid for its declared array type (e.g., when its sharding rank differs from the array rank or it
    /// references an auto mesh axis), when a placed input's layout is invalid for its shards, when an input carries a
    /// pending reduction, when placed inputs use different meshes, or when the input of a read-write parameter does not
    /// vary along a manual axis along which another input varies.
    pub fn output_types_for(&self, input_types: &[ArrayIrType]) -> Result<Vec<ArrayIrType>, TypeError> {
        let mismatch = || {
            TypeError::invalid(format!("`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature"))
        };
        let declared = self.input_types();
        if input_types.len() != declared.len() {
            return Err(mismatch());
        }

        let mut mesh = None::<&LogicalMesh>;
        let mut varying_axes = BTreeSet::new();
        for (actual, declared) in input_types.iter().zip(&declared) {
            let (ArrayIrType::Array(actual), ArrayIrType::Array(declared)) = (actual, declared) else {
                return Err(mismatch());
            };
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
                    // The result is the storage of the input, so it has the type of the input. The body may store a
                    // value that differs on each device into that storage, which the input must therefore admit.
                    let Some(ArrayIrType::Array(input)) = inputs.next() else { return Err(mismatch()) };
                    let varies = |axis: &String| {
                        input.sharding().is_some_and(|sharding| sharding.varying_manual_axes().contains(axis))
                    };
                    if let Some(axis) = varying_axes.iter().find(|axis| !varies(axis)) {
                        return Err(TypeError::invalid(format!(
                            "`{KERNEL_CALL_OPERATION_NAME}` read-write parameter {index} receives `{input}`, which \
                             does not vary along manual axis `{axis}` like another input, so its result could not \
                             hold a value that differs on each device",
                        )));
                    }
                    outputs.push(ArrayIrType::Array(input.clone()));
                }
            }
        }
        Ok(outputs)
    }

    /// Returns each parameter's outer array input and output positions, in declaration order.
    /// Read-write parameters occupy both slots. Scalar prefetch inputs follow the parameter inputs.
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
    pub fn aliases(&self) -> Vec<(usize, usize)> {
        self.parameter_slots().filter_map(|(input, output)| Some((output?, input?))).collect()
    }

    /// Derives the body access declaration (i.e., the [`KernelBoundaryContract`]) from the parameter metadata without
    /// storing a second access table.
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
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Grid`] when [`Grid::specialize`] rejects `extents`.
    pub fn specialize_grid(&self, extents: &[usize]) -> Result<Self, KernelError> {
        Ok(Self { grid: self.grid.specialize(extents)?, ..self.clone() })
    }

    /// Specializes scalar prefetched values into every mapping, checking the dimension bounds of each mapping. Body
    /// constants must be bound as well, so use [`KernelDefinition::specialize_prefetch`] for an attached definition.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] when the number or types of `values` differ from [`Self::prefetch_types`],
    /// [`KernelError::Program`] when a value does not convert to a dimension within the bounds of its mapping input,
    /// and [`KernelError::Mapping`] when [`BlockMapping::specialize`] rejects the converted dimensions.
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
                    "kernel scalar prefetch {position} expected type `{expected}` but received `{}`",
                    value.r#type(),
                ))
                .into());
            }
        }

        if self.parameters.is_empty() {
            for (position, value) in values.iter().enumerate() {
                value.to_dimension(DimensionVariable::new(
                    format!("prefetch_{position}"),
                    DimensionBounds::unbounded(),
                ))?;
            }
        }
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
        Ok(Self { parameters, prefetch_types: vec![], ..self.clone() })
    }

    /// Validates the exact attached body against the type signature and boundary contract of this call. A
    /// [`shard_map`](ryft_core::ShardMapOperation) anywhere in the attached region closure of the body is rejected
    /// first, with [`KernelError::UnsupportedOperation`]. The region access policy of this call, which ordinary
    /// program analysis applies to the body, admits every access that does not consume its parameter. The generic
    /// reference analysis that [`validate_kernel_body`] runs already rejects every consumption of a body input, so
    /// direct definitions and eager invocation enforce the same policy without checking it again.
    pub(crate) fn validate_body<Extension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> Result<KernelReferenceSummary, KernelError>
    where
        Extension: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
    {
        // Every attached region of the body executes as part of the kernel, including the regions of instructions whose
        // results are unused, so the whole closure is inspected.
        if let Some((instruction, operation)) =
            region.instructions_in_closure().find_map(|(instruction_id, instruction)| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ShardMap(_)))
                    .then(|| (instruction_id, instruction.operation().name()))
            })
        {
            return Err(KernelError::UnsupportedOperation { operation, instruction });
        }

        for (instruction_id, instruction) in region.instructions_in_closure() {
            if let KernelOperation::Call(inner_call) = instruction.operation() {
                if instruction.regions().len() != 1 {
                    return Err(TypeError::invalid(format!(
                        "`{KERNEL_CALL_OPERATION_NAME}` requires exactly one body region",
                    ))
                    .into());
                }
                let containing = region.with_id(instruction_id.region()).map_err(|error| {
                    ProgramError::MalformedProgram(format!(
                        "`{KERNEL_CALL_OPERATION_NAME}` at {instruction_id} references missing containing region {}: \
                         {error}",
                        instruction_id.region(),
                    ))
                })?;
                let inner_body = region.with_id(instruction.regions()[0]).map_err(|error| {
                    ProgramError::MalformedProgram(format!(
                        "`{KERNEL_CALL_OPERATION_NAME}` at {instruction_id} references missing body region {}: {error}",
                        instruction.regions()[0],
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
                        "`{KERNEL_CALL_OPERATION_NAME}` at {instruction_id} produces {} outputs but the instruction \
                         declares {}",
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
                validate_kernel_body(inner_body, &inner_call.boundary_contract())?;
            }
        }

        self.infer_output_types(&self.input_types(), std::slice::from_ref(region.interface()))?;
        Ok(validate_kernel_body(region, &self.boundary_contract())?)
    }

    /// Returns the effect classes of the mapping programs together with those of converting each scalar prefetched
    /// value to a dimension. These cover every failure that [`Self::specialize_prefetch`] can raise, and
    /// [`Self::effect_classes`] adds grid and window checks to them.
    pub(crate) fn mapping_program_effects(&self) -> EffectClasses {
        let initial = if self.prefetch_types.is_empty() {
            EffectClasses::NONE
        } else {
            EffectClasses::single(EffectClass::OrderedAssertion)
        };
        self.parameters
            .iter()
            .fold(initial, |classes, parameter| classes.union(parameter.mapping.program().effects().classes()))
    }

    /// Returns the effect classes of this call itself, which exclude those of its body. `is_verified` states that
    /// static qualification of the definition of this call has succeeded, which discharges the assertion that the
    /// call otherwise declares for a qualification that may run out of the staging budget. The assertions of the
    /// mappings, the scalar prefetch conversions, and the launch grid and window checks remain, because they depend
    /// on values that qualification does not have.
    pub(crate) fn effect_classes(&self, is_verified: bool) -> EffectClasses {
        // The mappings of every grid point run before its body, after every scalar prefetched value is converted to a
        // dimension, and launch qualification and window evaluation check the grid and every selected window against
        // its full array. A failure of any of these is observable even when the results of the call are unused, so
        // their assertions belong to the call itself. Static qualification failures need no assertion here, because
        // staging rejects them through `validate_kernel_call`, unless qualification may run out of the staging budget
        // first. A consumer with a larger budget can then still find such a failure, so the call keeps an assertion
        // until one verifies it. The body effects reach the call through its attached computation region, and a
        // mapping has no references, so the reference state of the body stays the only state of the call.
        let classes = self.mapping_program_effects();
        let grid_extents = self.grid.axes().iter().map(|axis| axis.extent().clone()).collect::<Vec<_>>();
        let has_dynamic_grid = grid_extents.iter().any(|extent| matches!(extent, Dimension::Dynamic(_)));
        let has_uncovered_empty_launch = grid_extents.contains(&Dimension::Static(0))
            && self.parameters.iter().any(|parameter| {
                parameter.access == KernelParameterAccess::WriteOnly
                    && parameter.r#type.static_shape().is_none_or(|shape| !shape.dimensions().contains(&0))
            });
        let has_partial_windows = self
            .parameters
            .iter()
            .any(|parameter| !parameter.mapping.has_total_windows_for_grid(&grid_extents, parameter.r#type.shape()));

        if has_dynamic_grid
            || has_uncovered_empty_launch
            || has_partial_windows
            || (!is_verified && may_exceed_qualification_limit(self, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS))
        {
            classes.union(EffectClasses::single(EffectClass::OrderedAssertion))
        } else {
            classes
        }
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

    /// Collects nominal identity occurrences in metadata order so rendering preserves relationships between grid
    /// extents, coordinate types, and mapping values without exposing allocation addresses.
    fn identity_occurrences(&self) -> Vec<DimensionVariable> {
        let mut identities = Vec::new();
        for axis in self.grid.axes() {
            if let Dimension::Dynamic(variable) = axis.extent() {
                identities.push(variable.clone());
            }
        }
        identities.extend(self.coordinate_types.iter().filter_map(DimensionType::variable).cloned());
        // Parameter and scalar prefetch array types always have static shapes, so they carry no dimension identities.
        for parameter in &self.parameters {
            for region in parameter.mapping.program().regions() {
                for atom in region.atoms() {
                    identities.extend(atom.r#type().identities().map(|(_, identity)| identity.clone()));
                }
            }
        }
        identities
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
                "`{KERNEL_CALL_OPERATION_NAME}` body must publish results through its declared output references",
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
            let parameter_input_count = self
                .parameters
                .iter()
                .filter(|parameter| parameter.access != KernelParameterAccess::WriteOnly)
                .count();
            InputRegionProvenance::Input { index: parameter_input_count + (input_index - local_count) }
        } else {
            InputRegionProvenance::None
        }
    }

    #[inline]
    fn region_capture_input_count(&self, region_index: usize) -> Option<usize> {
        (region_index == 0).then_some(0)
    }

    #[inline]
    fn allows_reference_access_through_region_input(&self, region_index: usize, mode: ReferenceAccessMode) -> bool {
        // Non-atomic accumulation is admitted on every grid, including grids with parallel axes. This is sound because
        // the launch window qualification of `validate_kernel_initialization` counts an accumulated parameter as
        // mutated and, unless every access of that parameter is atomic, rejects mutable windows of grid points that the
        // grid does not order and that overlap with `KernelInitializationError::OverlappingWindows`. So two grid points
        // that may run concurrently never accumulate into the same element.
        region_index == 0 && !mode.is_consuming()
    }

    fn effects(&self) -> Cow<'_, Effects> {
        let classes = self.effect_classes(false);
        if classes.is_empty() { Cow::Borrowed(Effects::empty()) } else { Cow::Owned(Effects::explicit(classes)) }
    }

    fn rename_type_identities(&self, renaming: &TypeIdentityRenaming<DimensionVariable>) -> Result<Self, TypeError> {
        let grid = self.grid.rename_type_identities(renaming)?;
        let parameters =
            self.parameters
                .iter()
                .map(|parameter| {
                    let program =
                        parameter.mapping.program().rename_type_identities(renaming).map_err(TypeError::custom)?;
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

            let mut identities = Vec::new();
            let occurrences = self
                .identity_occurrences()
                .into_iter()
                .map(|identity| {
                    if let Some(index) = identities.iter().position(|existing| existing == &identity) {
                        index
                    } else {
                        identities.push(identity);
                        identities.len() - 1
                    }
                })
                .collect::<Vec<_>>();
            if !occurrences.is_empty() {
                operation.field("identities", format!("{occurrences:?}"))?;
                for (index, identity) in identities.iter().enumerate() {
                    operation.field(&format!("identity_{index}_bounds"), identity.bounds())?;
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
        self.parameters
            .iter()
            .filter(|parameter| parameter.access != KernelParameterAccess::WriteOnly)
            .count()
            + self.prefetch_types.len()
    }

    #[inline]
    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        let _ = input_index;
        // The call takes ordinary arrays at its outer boundary, so it accesses no reference of the enclosing program.
        None
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        let _ = transforms;
        Err(ProgramError::MalformedProgram(format!(
            "operation `{}` does not support the requested transforms at input {input_index}",
            self.name(),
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
        let residualize = || context.residualize(self.clone(), driver.region_programs(), inputs);

        // Specialization executes the prefetch conversions and mapping arithmetic. An earlier residual ordered
        // effect must still run before any assertion they may raise. The kernel body itself always stays residual.
        if self.prefetch_types.is_empty() || !context.can_fold_effects(self.mapping_program_effects()) {
            return residualize();
        }

        // A single constant cannot represent values that vary across manual mesh axes, even when dropping the
        // prefetch inputs would leave the output types unchanged (e.g., for a call without outputs).
        let remaining = inputs.len() - self.prefetch_types.len();
        if input_types[remaining..]
            .iter()
            .filter_map(ShardableType::sharding)
            .any(|sharding| !sharding.varying_manual_axes().is_empty())
        {
            return residualize();
        }
        let values = inputs[remaining..]
            .iter()
            .map(|input| match context.parent().resolve(input.as_known()?).into_constant()? {
                ArrayIrValue::Array(array) => Some(array),
                _ => None,
            })
            .collect::<Option<Vec<_>>>();
        let Some(values) = values else { return residualize() };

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
            // Under a staging parent, a failing assertion in an untaken branch must remain staged.
            Err(_) => return residualize(),
        };

        // Dropping the prefetch inputs can change result placement and remove the only assertion that makes a
        // qualification failure observable when the results are unused. Keep the original call in either case.
        // Staging accepts dynamic grids and launches over the default qualification budget when the specialized
        // call declares its own assertion for the qualification its consumer still performs.
        if specialized
            .operation()
            .output_types_for(&input_types[..remaining])
            .is_ok_and(|types| types == output_types)
            && validate_kernel_call(&specialized).is_ok()
        {
            let (operation, body, _) = specialized.into_parts();
            context.residualize(operation, vec![body], &inputs[..remaining])
        } else {
            residualize()
        }
    }
}

/// Semantic key record of [`KernelCallOperation`], holding unnamed grid axis records and parameter key records in
/// body input order alongside the grid coordinate and scalar prefetch types.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct KernelCallOperationKey {
    /// Grid axes in logical order, without their diagnostic names.
    grid: Vec<SerializedGridAxis>,

    /// Kernel parameters in body input order.
    parameters: Vec<KernelParameterKey>,

    /// Dimension types of the grid coordinates.
    coordinates: Vec<SerializedDimension>,

    /// Types of the scalar prefetched inputs.
    prefetch: Vec<SerializedArrayType>,
}

/// Tracer of a kernel body, which [`KernelDefinition::trace`] and [`KernelDefinition::trace_with_prefetch`] pass to
/// their tracing closures.
pub type KernelTracer<Extension = NoKernelExtension> =
    Tracer<TracingContext<ArrayIrValue<Array>, KernelOperation<Extension>>>;

/// Immutable simplified body and its validated logical call boundary. Rewrites produce a new [`FlatProgram`] and must
/// construct a new definition so reference validation cannot remain attached to changed semantics.
///
/// This boundary validation does not yet grant execution, because initialization, output coverage, and parallel races
/// are checked by the kernel execution verifier (i.e., [`VerifiedKernel`](crate::compilation::VerifiedKernel)). The
/// body remains an ordinary Ryft program, with no adapter dependencies.
#[derive(Clone, Debug)]
pub struct KernelDefinition<Extension: Operation<Type = ArrayIrType> = NoKernelExtension> {
    /// Full logical call metadata.
    operation: KernelCallOperation,

    /// Immutable ordinary program containing the kernel's reference operations.
    body: FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,

    /// Reference analysis and access decisions for this exact body.
    references: KernelReferenceSummary,
}

impl<Extension: Operation<Type = ArrayIrType>> KernelDefinition<Extension> {
    /// Simplifies `body` with [`Program::into_simplified`](ryft_core::Program::into_simplified) and validates the
    /// result and its call interface before retaining either. Simplification removes dead work, which is every
    /// instruction that has no observable consequence and whose results nothing uses, and it keeps observable effects
    /// and their relative order, including reference accesses whose results are unused. The definition holds only the
    /// simplified body, so dead work is neither validated nor reported. Reference constants, reference outputs,
    /// undeclared accesses, incompatible block types, and [`shard_map`](ryft_core::ShardMapOperation) instructions
    /// anywhere in the attached region closure of the simplified body fail before a definition becomes observable.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Program`] when simplification fails, [`KernelError::UnsupportedOperation`] for a
    /// `shard_map` in the simplified body, [`KernelError::Type`] when the body interface does not match the call
    /// signature, and [`KernelError::Validation`] when [`validate_kernel_body`] rejects the reference accesses of the
    /// simplified body.
    pub fn new(
        operation: KernelCallOperation,
        body: FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
    ) -> Result<Self, KernelError>
    where
        Extension: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
    {
        let body = body.into_simplified()?;
        let references = operation.validate_body(body.entry_region_ref())?;
        Ok(Self { operation, body, references })
    }

    /// Traces a body through ordinary Ryft staging and validates the finalized program. The closure receives a
    /// tuple of reference tracers in parameter order and dimension tracers in grid axis order. Stores publish the
    /// declared outputs. The closure runs once during staging, and runtime branches and loops use canonical staged
    /// control flow capabilities. The canonical tuple parameter machinery flattens the finished body signature.
    ///
    /// Foreign tracers, escaped builders, discarded captures, and poisoned operations retain the existing tracing
    /// diagnostics. No partially constructed definition is returned after either tracing or validation fails.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Program`] when tracing or `function` fails, and the errors of [`Self::new`] when the
    /// traced body fails validation.
    pub fn trace<F>(operation: KernelCallOperation, function: F) -> Result<Self, KernelError>
    where
        Extension: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
        F: FnOnce((Vec<KernelTracer<Extension>>, Vec<KernelTracer<Extension>>)) -> Result<(), ProgramError>,
    {
        Self::trace_with_prefetch(operation, |(references, coordinates, _)| function((references, coordinates)))
    }

    /// Traces references, grid coordinates, and scalar prefetched arrays as three canonical parameter groups.
    /// Prefetched values remain private arrays in the body until explicit specialization binds their constants.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Program`] when tracing or `function` fails, and the errors of [`Self::new`] when the
    /// traced body fails validation.
    pub fn trace_with_prefetch<F>(operation: KernelCallOperation, function: F) -> Result<Self, KernelError>
    where
        Extension: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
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
                function(inputs)?;
                Ok(Vec::<KernelTracer<Extension>>::new())
            },
            input_types,
        )?;
        Self::new(operation, body.into_flat_program())
    }

    /// Returns this definition with `access` as the declared access of the parameter at `index` and the same body,
    /// which is validated against the new declaration. This changes the functional signature of the call (refer to
    /// [`KernelCallOperation`]). For example, a read-write parameter that the body only reads may be declared
    /// read-only, which removes its result, because that result is its input.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] when `index` is not a parameter of the call, and the errors of [`Self::new`]
    /// when the body does not conform to `access` (e.g., when it writes a parameter that becomes read-only).
    pub fn with_parameter_access(&self, index: usize, access: KernelParameterAccess) -> Result<Self, KernelError>
    where
        Extension: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
    {
        let call = &self.operation;
        let mut parameters = call.parameters.clone();
        let parameter = parameters
            .get_mut(index)
            .ok_or_else(|| TypeError::invalid(format!("`{KERNEL_CALL_OPERATION_NAME}` has no parameter {index}")))?;
        *parameter = parameter.clone().with_access(access);
        let operation = KernelCallOperation::from_parts(
            call.grid.clone(),
            parameters,
            call.coordinate_types.clone(),
            call.prefetch_types.clone(),
        )?;
        Self::new(operation, self.body.clone())
    }

    /// Returns the logical call metadata.
    #[inline]
    pub fn operation(&self) -> &KernelCallOperation {
        &self.operation
    }

    /// Returns the immutable body program.
    #[inline]
    pub fn body(&self) -> &FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>> {
        &self.body
    }

    /// Returns the reference summary for this exact immutable body.
    #[inline]
    pub fn references(&self) -> &KernelReferenceSummary {
        &self.references
    }

    /// Returns the observable effects of one application of this definition, which is the authoritative summary for
    /// every consumer that decides whether a call may be eliminated, replaced, or reordered (e.g., a pure fallback
    /// or a backend that builds a custom call). Like the effects of its call, they describe a definition that passes
    /// [`validate_kernel_call`](crate::authoring::validate_kernel_call). It combines the effects of the call itself
    /// (refer to [`KernelCallOperation`], whose mappings, scalar prefetch conversions, and window checks may fail)
    /// with those of the body, which is exactly what an enclosing program derives for an instruction that applies the
    /// call. The reference state of the body is local to the call and appears as [`EffectClass::OrderedState`] without
    /// an explicit declaration, which lets a backend discharge that state when it replaces the kernel call. A consumer
    /// that holds a [`VerifiedKernel`](crate::compilation::VerifiedKernel) of this definition uses
    /// [`VerifiedKernel::effects`](crate::compilation::VerifiedKernel::effects) instead, which excludes the assertion
    /// that verification discharges.
    pub fn effects(&self) -> EffectsSummary {
        self.operation.effects().summary().union(self.body.effects())
    }

    /// Specializes a bounded grid without retracing the body. Existing coordinate identities and reference types
    /// remain valid, and the resulting definition is checked against its specialized call. Execution still verifies
    /// initialization and complete output coverage for the selected extents before allocating memory.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KernelCallOperation::specialize_grid`] and of [`Self::new`].
    pub fn specialize_grid(&self, extents: &[usize]) -> Result<Self, KernelError>
    where
        Extension: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
    {
        Self::new(self.operation.specialize_grid(extents)?, self.body.clone())
    }

    /// Binds scalar prefetched arrays to canonical mapping and body constants without executing body effects. The
    /// ordinary program splicer preserves nested regions and validates type identities, and the resulting definition
    /// retains the functional boundary of arrays with these specialized inputs removed. Exact constant values
    /// participate in [`Self::semantic_key`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KernelCallOperation::specialize_prefetch`], [`KernelError::Program`] when splicing the
    /// body fails, and the errors of [`Self::new`].
    pub fn specialize_prefetch(&self, values: &[Array]) -> Result<Self, KernelError>
    where
        Extension: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
    {
        let operation = self.operation.specialize_prefetch(values)?;
        let remaining = self.body.input_types().len() - values.len();
        let mut builder = ProgramBuilder::new();
        let mut inputs = self
            .body
            .input_types()
            .into_owned()
            .into_iter()
            .take(remaining)
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        inputs.extend(values.iter().cloned().map(|value| builder.add_constant(ArrayIrValue::Array(value))));
        let outputs = builder.splice_program(&self.body, &inputs)?;
        Self::new(operation, builder.build(outputs, vec![Placeholder; remaining], vec![])?)
    }

    /// Consumes this definition and returns its validated call metadata, immutable body program, and reference
    /// summary.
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

/// Wire representation of one [`KernelParameter`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SerializedKernelParameter {
    /// Serialized type of the full parameter array.
    r#type: SerializedArrayType,

    /// Declared access of the body window.
    access: KernelParameterAccess,

    /// Serialized block mapping program from grid coordinates and scalar prefetches to element starts.
    mapping: SerializedProgram<ArrayIrValue<Array>, ArrayIrOperation<Array>>,

    /// Static shape of the block that each program accesses.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    block_shape: Vec<usize>,

    /// Required handling of a block that crosses the array boundary.
    boundary_policy: BoundaryPolicy,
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

/// Wire representation of [`KernelCallOperation`], including coordinate identities retained by specialization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SerializedKernelCallOperation {
    /// Grid axes in logical order.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    grid: Vec<SerializedGridAxis>,

    /// Kernel parameters in body input order.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    parameters: Vec<SerializedKernelParameter>,

    /// Dimension types of the grid coordinates.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    coordinates: Vec<SerializedDimension>,

    /// Types of the scalar prefetched inputs.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    prefetch: Vec<SerializedArrayType>,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::programs::serialization::MAXIMUM_SERIALIZED_RECORDS;
    use ryft_core::{
        Add, AddOperation, ArrayOperation, AssertOperation, AssertionError, AtomId, AxisError, ConditionOperation,
        DIMENSION_DIV_OPERATION_NAME, DIMENSION_FROM_SCALAR_OPERATION_NAME, DimensionValue, Instruction, Layout,
        Memory, MeshAxis, MeshAxisType, PartialEvaluation, PartialEvaluationOutput, PartialValue, PartitionedProgram,
        PrintOperation, REFERENCE_READ_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME, ReferenceFreezeOperation,
        ReferenceRead, ReferenceReadOperation, ReferenceWrite, ReferenceWriteOperation, RegionDriver, RegionId,
        SHARD_MAP_OPERATION_NAME, SerializedDimensionVariable, Shape, ShardMapBoundary, ShardMapOperation,
        ShardingDimension, ShardingError, StagingContext, StridedLayout, TiledLayout, ZeroOperation,
    };

    use crate::authoring::{MappingExpression, ParameterWindow, mapped_call, whole_array_parameter};
    use crate::compilation::VerifiedKernel;
    use crate::grids::{GridAxis, GridExecution};
    use crate::initialization::KernelInitializationError;
    use crate::memory::{ScratchOperation, WindowMaskOperation};

    use super::*;

    /// Constant rank-0 mapping used by the scalar call boundary tests.
    fn scalar_mapping() -> BlockMapping {
        let program: FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>> =
            ProgramBuilder::new().build(vec![], vec![], vec![]).unwrap();
        BlockMapping::new(program, vec![], BoundaryPolicy::InBounds).unwrap()
    }

    /// Scalar parameter with a singleton block that covers the whole value.
    fn parameter(access: KernelParameterAccess) -> KernelParameter {
        KernelParameter::new(ArrayType::scalar(DataType::I32), access, scalar_mapping()).unwrap()
    }

    /// Copy body whose input and output references remain internal to a functional call.
    fn copy_definition() -> KernelDefinition {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![parameter(KernelParameterAccess::ReadOnly), parameter(KernelParameterAccess::WriteOnly)],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_input(operation.parameters()[0].body_type());
        let output = builder.add_input(operation.parameters()[1].body_type());
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
        KernelDefinition::new(operation, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Empty scalar body with independently named mapping and grid identities.
    fn dynamic_definition(name: &str, upper: usize, shared: bool) -> KernelDefinition {
        let variable = DimensionVariable::new(name, DimensionBounds::non_negative(Some(upper)).unwrap());
        let second = if shared { variable.clone() } else { DimensionVariable::new(name, variable.bounds()) };
        let grid = Grid::new(vec![
            GridAxis::new(Dimension::Dynamic(variable), GridExecution::Parallel),
            GridAxis::new(Dimension::Dynamic(second), GridExecution::Parallel),
        ])
        .unwrap();
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        for _ in 0..2 {
            mapping.add_input(ArrayIrType::Dimension(DimensionType::new(name, DimensionBounds::unbounded())));
        }
        let parameter = KernelParameter::new(
            ArrayType::scalar(DataType::I32),
            KernelParameterAccess::ReadOnly,
            BlockMapping::new(
                mapping.build(vec![], vec![Placeholder; 2], vec![]).unwrap(),
                vec![],
                BoundaryPolicy::InBounds,
            )
            .unwrap(),
        )
        .unwrap();
        let operation = KernelCallOperation::new(grid, vec![parameter]).unwrap();
        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        for r#type in operation.body_input_types() {
            body.add_input(r#type);
        }
        KernelDefinition::new(operation, body.build(vec![], vec![Placeholder; 3], vec![]).unwrap()).unwrap()
    }

    /// Reads an array window at a prefetched offset and publishes the prefetched scalar through a singleton output.
    fn prefetch_definition() -> KernelDefinition {
        let coordinate = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(1)).unwrap());
        let offset = DimensionType::new("offset", DimensionBounds::non_negative(Some(8)).unwrap());
        let mut input_mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        input_mapping.add_input(coordinate.clone().into());
        let offset_input = input_mapping.add_input(offset.clone().into());
        let input_mapping = BlockMapping::new(
            input_mapping.build(vec![offset_input], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let mut output_mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        output_mapping.add_input(coordinate.into());
        output_mapping.add_input(offset.into());
        let output_mapping = BlockMapping::new(
            output_mapping.build(vec![], vec![Placeholder; 2], vec![]).unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let operation = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![GridAxis::new(Dimension::Static(1), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![8]),
                    KernelParameterAccess::ReadOnly,
                    input_mapping,
                )
                .unwrap(),
                KernelParameter::new(
                    ArrayType::scalar(DataType::I32),
                    KernelParameterAccess::WriteOnly,
                    output_mapping,
                )
                .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        KernelDefinition::trace_with_prefetch(operation, |(references, _, values)| references[1].write(&values[0]))
            .unwrap()
    }

    /// Copies a scalar prefetch to a write-only output, with its mapping offset bounded to `[0, 4)`.
    fn scalar_prefetch_definition() -> KernelDefinition {
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        mapping.add_input(DimensionType::new("offset", DimensionBounds::non_negative(Some(4)).unwrap()).into());
        let mapping = BlockMapping::new(
            mapping.build(vec![], vec![Placeholder], vec![]).unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let call = KernelCallOperation::new_with_prefetch(
            Grid::empty(),
            vec![
                KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, mapping)
                    .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        KernelDefinition::trace_with_prefetch(call, |(references, _, values)| references[0].write(&values[0])).unwrap()
    }

    /// Read-only call with no results and an empty body whose single window starts at `start`, a mapping expression
    /// over one signed scalar prefetched value.
    fn prefetch_mapping_definition(start: MappingExpression) -> KernelDefinition {
        let operation = mapped_call(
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

    /// Applies `definition` to the inputs of a program that leaves every result of the call unused.
    fn unused_call_program(
        definition: &KernelDefinition,
    ) -> FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation>> {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = definition
            .operation()
            .input_types()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        let body = builder.import_region(definition.body().entry_region_ref());
        builder
            .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![body], inputs.clone(), None)
            .unwrap();
        builder.build(vec![], vec![Placeholder; inputs.len()], vec![]).unwrap()
    }

    #[test]
    fn test_kernel_error() {
        // Wrapped errors render exactly as the errors that they wrap.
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

        let count_error = KernelError::MappingInputCount { parameter: 0, expected: 1, actual: 0 };
        assert_eq!(count_error.clone(), count_error);
        assert_ne!(count_error, KernelError::Program(program));
        assert_eq!(format!("{count_error:?}"), "MappingInputCount { parameter: 0, expected: 1, actual: 0 }");
        let errors = HashMap::from([(count_error.clone(), "input count")]);
        assert_eq!(errors.get(&count_error), Some(&"input count"));
        assert_eq!(errors.get(&KernelError::MappingInputCount { parameter: 1, expected: 1, actual: 0 }), None);

        assert_eq!(
            KernelError::UnsupportedOperation { operation: SHARD_MAP_OPERATION_NAME, instruction }.to_string(),
            format!(
                "kernel body instruction ^0[1] applies `{SHARD_MAP_OPERATION_NAME}`, which kernel bodies do not \
                 support",
            ),
        );
        assert_eq!(count_error.to_string(), "kernel parameter 0 mapping takes 0 inputs but the call requires 1");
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

    // `BlockMapping` hashes its immutable region content identity rather than the reference mutexes that `ArrayIrValue`
    // can represent in general.
    #[allow(clippy::mutable_key_type)]
    #[test]
    fn test_kernel_parameter_new() {
        let mapping = scalar_mapping();
        let read_only =
            KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, mapping.clone())
                .unwrap();
        let same_read_only =
            KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, mapping.clone())
                .unwrap();
        let write_only =
            KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, mapping).unwrap();
        assert_eq!(read_only.r#type().as_ref(), &ArrayType::scalar(DataType::I32));
        assert_eq!(read_only.clone(), same_read_only);
        assert_ne!(read_only, write_only);
        assert_eq!(
            format!("{read_only:?}"),
            format!(
                "KernelParameter {{ type: {:?}, access: ReadOnly, mapping: {:?}, body_type: {:?} }}",
                read_only.r#type().as_ref(),
                read_only.mapping(),
                read_only.body_type(),
            ),
        );

        let lookup = HashMap::from([(read_only, "read_only")]);
        assert_eq!(lookup.get(&same_read_only), Some(&"read_only"));
        assert_eq!(lookup.get(&write_only), None);

        assert_eq!(
            KernelParameter::new(
                ArrayType::new_static(DataType::I32, [2]),
                KernelParameterAccess::ReadOnly,
                scalar_mapping(),
            ),
            Err(KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 0, array_rank: 1 })),
        );

        let invalid_layout = ArrayType::scalar(DataType::F32).with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        assert_eq!(
            KernelParameter::new(invalid_layout, KernelParameterAccess::ReadOnly, scalar_mapping()),
            Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
                "strided layout rank 1 does not match array rank 0",
            )))),
        );
    }

    #[test]
    fn test_kernel_parameter_new_masked_tiles() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let mapping = BlockMapping::new(
            builder.build(vec![zero], vec![], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::Masked,
        )
        .unwrap();
        // Full, partial, empty, and smaller full array windows all have the same fixed logical block type.
        for extent in [8, 4, 2, 0] {
            let full_type = ArrayType::new_static(DataType::F32, [extent])
                .with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])));
            let parameter =
                KernelParameter::new(full_type.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap();
            assert_eq!(parameter.r#type().as_ref(), &full_type);
            assert_eq!(
                parameter.body_type(),
                ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4]))),
            );
        }
    }

    #[test]
    fn test_kernel_parameter_new_rejects_shardings() {
        // A kernel runs on one device, so its parameter types are physical, whatever the placement.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let r#type = ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        assert_eq!(
            KernelParameter::new(r#type, KernelParameterAccess::ReadOnly, scalar_mapping()),
            Err(KernelError::Type(TypeError::invalid(
                "kernel parameter type `i32[][sharding={mesh<['x'=2:manual]>, []}]` has a sharding, but a kernel runs \
                 on one device and its call accepts placed inputs",
            ))),
        );
    }

    #[test]
    fn test_kernel_parameter_new_rejects_non_physical_elements_and_dynamic_shapes() {
        for data_type in [DataType::Token, DataType::Zero] {
            let r#type = ArrayType::scalar(data_type);
            assert_eq!(
                KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadOnly, scalar_mapping()),
                Err(KernelError::Type(TypeError::invalid(format!(
                    "kernel parameter type `{type}` must have a physical element data type",
                )))),
            );
        }

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let mapping = BlockMapping::new(
            builder.build(vec![zero], vec![], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionVariable::new("extent", DimensionBounds::unbounded()).into()]),
        );
        assert_eq!(
            KernelParameter::new(dynamic, KernelParameterAccess::ReadOnly, mapping.clone()),
            Err(KernelError::Type(TypeError::invalid("kernel windows require a static full array shape"))),
        );

        if let Some(wide) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                KernelParameter::new(
                    ArrayType::new_static(DataType::F32, [wide]),
                    KernelParameterAccess::ReadOnly,
                    mapping.clone(),
                ),
                Err(KernelError::Type(
                    DimensionError::ExtentExceedsBackendWidth { value: wide, maximum: MAX_DIMENSION_EXTENT }.into(),
                )),
            );
        }

        // Zero extent static arrays construct cleanly with `InBounds` windows on empty launches while preserving
        // memory placement, and non-zero axes smaller than their block extents still fail canonical slice validation.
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

        let mut two_axis_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let origin = two_axis_builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let two_axis_mapping = BlockMapping::new(
            two_axis_builder.build(vec![origin, origin], vec![], vec![Placeholder; 2]).unwrap(),
            vec![4, 4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let valid_partial_empty = KernelParameter::new(
            ArrayType::new_static(DataType::F32, [0, 4]).with_memory(memory),
            KernelParameterAccess::ReadOnly,
            two_axis_mapping.clone(),
        )
        .unwrap();
        assert_eq!(
            valid_partial_empty.body_type(),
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
    fn test_kernel_parameter_with_type() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let mapping = BlockMapping::new(
            builder.build(vec![zero], vec![], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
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
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let program = builder.build(vec![zero], vec![], vec![Placeholder]).unwrap();
        let in_bounds = BlockMapping::new(program.clone(), vec![4], BoundaryPolicy::InBounds).unwrap();
        let masked = BlockMapping::new(program, vec![2], BoundaryPolicy::Masked).unwrap();

        let original = KernelParameter::new(full_type.clone(), KernelParameterAccess::WriteOnly, in_bounds).unwrap();
        assert_eq!(original.referent_type(), &full_type);

        let updated = original.clone().with_mapping(masked.clone()).unwrap();
        assert_eq!(updated.r#type().as_ref(), &full_type);
        assert_eq!(updated.access(), KernelParameterAccess::WriteOnly);
        assert_eq!(updated.mapping(), &masked);
        assert_eq!(updated.referent_type(), &ArrayType::new_static(DataType::F32, [2]));

        assert_eq!(
            original.with_mapping(scalar_mapping()),
            Err(KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 0, array_rank: 1 })),
        );
    }

    #[test]
    fn test_kernel_parameter_access() {
        assert_eq!(parameter(KernelParameterAccess::ReadWrite).access(), KernelParameterAccess::ReadWrite);
    }

    #[test]
    fn test_kernel_parameter_mapping() {
        assert_eq!(parameter(KernelParameterAccess::ReadOnly).mapping().boundary_policy(), BoundaryPolicy::InBounds);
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
        let full_type = ArrayType::new_static(DataType::F32, [2, 3])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let program = builder.build(vec![zero, zero], vec![], vec![Placeholder; 2]).unwrap();
        let whole = KernelParameter::new(
            full_type.clone(),
            KernelParameterAccess::ReadOnly,
            BlockMapping::new(program.clone(), vec![2, 3], BoundaryPolicy::InBounds).unwrap(),
        )
        .unwrap();
        assert_eq!(whole.body_type(), ArrayIrType::Reference(ReferenceType::new(full_type.clone())));

        let partial = KernelParameter::new(
            full_type.clone(),
            KernelParameterAccess::ReadOnly,
            BlockMapping::new(program, vec![1, 3], BoundaryPolicy::InBounds).unwrap(),
        )
        .unwrap();
        let transform =
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1), ArraySliceAxis::new(0, 3, 1)] };
        assert_eq!(
            partial.body_type(),
            ArrayIrType::Reference(ReferenceType::new(transform.output_type(&full_type).unwrap())),
        );
    }

    #[test]
    fn test_kernel_parameter_referent_type() {
        let scalar = parameter(KernelParameterAccess::ReadOnly);
        assert_eq!(scalar.referent_type(), &ArrayType::scalar(DataType::I32));
        assert_eq!(ArrayIrType::Reference(ReferenceType::new(scalar.referent_type().clone())), scalar.body_type());

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let masked_mapping = BlockMapping::new(
            builder.build(vec![zero], vec![], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::Masked,
        )
        .unwrap();
        let full_type = ArrayType::new_static(DataType::F32, [2])
            .with_memory(Memory::Host { pinned: true })
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])));
        let masked = KernelParameter::new(full_type, KernelParameterAccess::WriteOnly, masked_mapping).unwrap();
        assert_eq!(
            masked.referent_type(),
            &ArrayType::new_static(DataType::F32, [4]).with_memory(Memory::Host { pinned: true }),
        );
        assert_eq!(ArrayIrType::Reference(ReferenceType::new(masked.referent_type().clone())), masked.body_type());
    }

    #[test]
    fn test_kernel_parameter_type() {
        assert_eq!(parameter(KernelParameterAccess::ReadOnly).r#type().into_owned(), ArrayType::scalar(DataType::I32));
    }

    // `BlockMapping` hashes its immutable region content identity rather than the reference mutexes that `ArrayIrValue`
    // can represent in general.
    #[allow(clippy::mutable_key_type)]
    #[test]
    fn test_kernel_call_operation_new() {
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

        let calls = HashMap::from([(operation.clone(), "copy")]);
        assert_eq!(calls.get(&same_operation), Some(&"copy"));
        assert_eq!(calls.get(&empty), None);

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
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap();
        let error = KernelCallOperation::new(grid, vec![parameter(KernelParameterAccess::ReadOnly)]).unwrap_err();
        assert_eq!(error, KernelError::MappingInputCount { parameter: 0, expected: 1, actual: 0 });
        assert_eq!(error.to_string(), "kernel parameter 0 mapping takes 0 inputs but the call requires 1");
    }

    #[test]
    fn test_kernel_call_operation_new_coordinate_bounds() {
        // Builds a call over a grid of one axis with `extent` points whose mapping coordinate admits `bounds`.
        let call = |extent: usize, bounds: DimensionBounds| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            builder.add_input(ArrayIrType::Dimension(DimensionType::new("coordinate", bounds)));
            let mapping = BlockMapping::new(
                builder.build(vec![], vec![Placeholder], vec![]).unwrap(),
                vec![],
                BoundaryPolicy::InBounds,
            )
            .unwrap();
            let grid = Grid::new(vec![GridAxis::new(Dimension::Static(extent), GridExecution::Parallel)]).unwrap();
            KernelCallOperation::new(
                grid,
                vec![
                    KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, mapping)
                        .unwrap(),
                ],
            )
        };

        // Coordinate bounds that admit the whole grid are accepted, and an empty grid binds no coordinate at all.
        let grid_bounds = DimensionBounds::non_negative(Some(2)).unwrap();
        assert_eq!(call(2, grid_bounds).map(|operation| operation.coordinate_types()[0].bounds()), Ok(grid_bounds));
        assert_eq!(
            call(0, DimensionBounds::positive(Some(3)).unwrap())
                .map(|operation| operation.coordinate_types()[0].bounds()),
            Ok(DimensionBounds::non_negative(Some(1)).unwrap()),
        );

        // Coordinate bounds that exclude a grid point are rejected.
        let narrow_bounds = DimensionBounds::non_negative(Some(1)).unwrap();
        assert_eq!(
            call(2, narrow_bounds).unwrap_err(),
            KernelError::MappingInputBounds { parameter: 0, input: 0, expected: grid_bounds, actual: narrow_bounds },
        );
        let positive_bounds = DimensionBounds::positive(Some(3)).unwrap();
        assert_eq!(
            call(2, positive_bounds).unwrap_err(),
            KernelError::MappingInputBounds { parameter: 0, input: 0, expected: grid_bounds, actual: positive_bounds },
        );
    }

    #[test]
    fn test_kernel_call_operation_new_rejects_coordinate_identity_aliasing() {
        // Builds a call over a grid with the given `extents` whose mapping uses one identity for both coordinates.
        let call = |extents: [usize; 2]| {
            let coordinate = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            builder.add_input(ArrayIrType::Dimension(coordinate.clone()));
            builder.add_input(ArrayIrType::Dimension(coordinate));
            let mapping = BlockMapping::new(
                builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap(),
                vec![],
                BoundaryPolicy::InBounds,
            )
            .unwrap();
            KernelCallOperation::new(
                Grid::new(
                    extents
                        .into_iter()
                        .map(|extent| GridAxis::new(Dimension::Static(extent), GridExecution::Parallel))
                        .collect(),
                )
                .unwrap(),
                vec![
                    KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, mapping)
                        .unwrap(),
                ],
            )
        };
        let coordinate_bounds = |operation: KernelCallOperation| {
            operation.coordinate_types().iter().map(DimensionType::bounds).collect::<Vec<_>>()
        };

        // A shared identity is rejected when the two coordinates may differ.
        let error = call([2, 2]).unwrap_err();
        assert_eq!(error, KernelError::MappingInputIdentity { parameter: 0, first_input: 0, second_input: 1 });
        assert_eq!(
            error.to_string(),
            "kernel parameter 0 mapping inputs 0 and 1 share a dimension identity but may differ",
        );
        assert_eq!(
            call([1, 2]).unwrap_err(),
            KernelError::MappingInputIdentity { parameter: 0, first_input: 0, second_input: 1 },
        );

        // A shared identity is accepted when both coordinates are always zero or when the grid is empty.
        let singleton_bounds = DimensionBounds::non_negative(Some(1)).unwrap();
        assert_eq!(call([1, 1]).map(coordinate_bounds), Ok(vec![singleton_bounds, singleton_bounds]));
        assert_eq!(
            call([0, 2]).map(coordinate_bounds),
            Ok(vec![singleton_bounds, DimensionBounds::non_negative(Some(2)).unwrap()]),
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
    fn test_kernel_call_operation_new_with_prefetch_rejects_prefetch_identity_aliasing() {
        // A prefetched dimension that shares its identity with a grid coordinate can never be specialized, because
        // binding it to a constant cannot preserve the runtime equality with the remaining coordinate.
        let coordinate = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(1)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        builder.add_input(coordinate.clone().into());
        builder.add_input(coordinate.into());
        let mapping = BlockMapping::new(
            builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let error = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![GridAxis::new(Dimension::Static(1), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, mapping)
                    .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap_err();
        assert_eq!(error, KernelError::MappingInputIdentity { parameter: 0, first_input: 0, second_input: 1 });
        assert_eq!(
            error.to_string(),
            "kernel parameter 0 mapping inputs 0 and 1 share a dimension identity but may differ",
        );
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
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap();
        let static_coordinate = DimensionValue::constant(0).unwrap().r#type().into_owned();
        assert_eq!(
            KernelCallOperation::from_parts(grid.clone(), vec![], vec![static_coordinate.clone()], vec![]),
            Err(KernelError::Type(TypeError::invalid(format!(
                "kernel coordinate 0 type `{static_coordinate}` must carry a nominal dimension identity",
            )))),
        );

        // Coordinate bounds must be finite, fit `MAX_DIMENSION_EXTENT`, and admit the full grid coordinate envelope.
        let widest =
            DimensionType::new("widest", DimensionBounds::non_negative(Some(MAX_DIMENSION_EXTENT + 1)).unwrap());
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

        // Coordinate identities cannot repeat an earlier coordinate, a dynamic grid extent, or a scalar prefetch
        // mapping input.
        let shared = DimensionType::new("shared", DimensionBounds::non_negative(Some(4)).unwrap());
        let two_axis_grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel); 2]).unwrap();
        assert_eq!(
            KernelCallOperation::from_parts(two_axis_grid, vec![], vec![shared.clone(), shared], vec![]),
            Err(KernelError::Type(TypeError::invalid("kernel coordinate 1 repeats an earlier coordinate identity"))),
        );

        let extent = DimensionVariable::new("extent", DimensionBounds::non_negative(Some(4)).unwrap());
        let dynamic_grid =
            Grid::new(vec![GridAxis::new(Dimension::Dynamic(extent.clone()), GridExecution::Parallel)]).unwrap();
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
        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let mut mapping_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        mapping_builder.add_input(DimensionType::new("row", DimensionBounds::non_negative(Some(3)).unwrap()).into());
        let offset = mapping_builder
            .add_input(DimensionType::new("offset", DimensionBounds::non_negative(Some(7)).unwrap()).into());
        let mapping = BlockMapping::new(
            mapping_builder.build(vec![offset], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::Masked,
        )
        .unwrap();
        let operation = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![GridAxis::parallel(rows.clone()).with_name("row_axis").unwrap()]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [8]),
                    KernelParameterAccess::ReadWrite,
                    mapping,
                )
                .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();

        let mut encoder = SerializationEncoder::new();
        let wire = operation.encode(&mut encoder).unwrap();
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded = KernelCallOperation::decode(wire.clone(), &decoder).unwrap();
        assert_eq!(decoded.to_string(), operation.to_string());
        assert_eq!(decoded.grid().axes()[0].name(), Some("row_axis"));
        assert_eq!(decoded.grid().axes()[0].extent().variable().unwrap().name(), "rows");
        assert_ne!(decoded.grid().axes()[0].extent(), &Dimension::Dynamic(rows));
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
        assert_eq!(copy_definition().operation().grid(), &Grid::empty());
    }

    #[test]
    fn test_kernel_call_operation_parameters() {
        let definition = copy_definition();
        assert_eq!(
            definition.operation().parameters().iter().map(KernelParameter::access).collect::<Vec<_>>(),
            vec![KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly],
        );
    }

    #[test]
    fn test_kernel_call_operation_coordinate_types() {
        let operation = KernelCallOperation::new(
            Grid::new(vec![
                GridAxis::new(Dimension::Static(4), GridExecution::Parallel),
                GridAxis::new(Dimension::Static(0), GridExecution::Parallel),
            ])
            .unwrap(),
            vec![],
        )
        .unwrap();
        assert_eq!(
            operation.coordinate_types().iter().map(DimensionType::bounds).collect::<Vec<_>>(),
            vec![DimensionBounds::non_negative(Some(4)).unwrap(), DimensionBounds::non_negative(Some(1)).unwrap()],
        );
        assert_eq!(operation.input_types(), Vec::<ArrayIrType>::new());
        assert_eq!(operation.boundary_contract(), KernelBoundaryContract::new(vec![None, None]));
    }

    #[test]
    fn test_kernel_call_operation_prefetch_types() {
        assert_eq!(prefetch_definition().operation().prefetch_types(), &[ArrayType::scalar(DataType::I32)]);
    }

    #[test]
    fn test_kernel_call_operation_body_input_types() {
        let definition = dynamic_definition("extent", 4, true);
        let operation = definition.operation();
        assert_eq!(operation.body_input_types(), definition.body().input_types().into_owned());
        assert_eq!(operation.body_input_types()[0], operation.parameters()[0].body_type());
        assert_eq!(
            &operation.body_input_types()[1..],
            operation.coordinate_types().iter().cloned().map(ArrayIrType::Dimension).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn test_kernel_call_operation_input_types() {
        assert_eq!(
            copy_definition().operation().input_types(),
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))],
        );
    }

    #[test]
    fn test_kernel_call_operation_output_types() {
        assert_eq!(
            copy_definition().operation().output_types(),
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))],
        );
    }

    #[test]
    fn test_kernel_call_operation_output_types_for() {
        // The call has a read-only, a write-only, and a read-write `i32` scalar parameter, in this order, so it takes
        // two inputs and returns the write-only result followed by the read-write result.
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
        let placed = |sharding: Sharding| ArrayIrType::Array(scalar.clone().with_sharding(sharding).unwrap());
        let replicated = Sharding::replicated(mesh.clone(), 0);
        let varying = replicated.clone().with_varying_manual_axes(["x"]).unwrap();

        // Inputs without a sharding give the declared result types.
        let unplaced = ArrayIrType::Array(scalar.clone());
        assert_eq!(operation.output_types_for(&[unplaced.clone(), unplaced.clone()]), Ok(operation.output_types()));

        // The result of the read-write parameter is the storage of its input and has the type of that input, placement
        // included. A placement alone does not reach the write-only result.
        assert_eq!(
            operation.output_types_for(&[unplaced.clone(), placed(replicated.clone())]),
            Ok(vec![unplaced.clone(), placed(replicated.clone())]),
        );
        assert_eq!(
            operation.output_types_for(&[placed(replicated.clone()), unplaced.clone()]),
            Ok(operation.output_types()),
        );

        // Every result varies along the manual axes along which an input varies. The write-only result is replicated on
        // the mesh of the inputs, and the read-write input must already vary, since its storage receives the result.
        assert_eq!(
            operation.output_types_for(&[placed(varying.clone()), placed(varying.clone())]),
            Ok(vec![placed(varying.clone()), placed(varying.clone())]),
        );
        assert_eq!(
            operation.output_types_for(&[unplaced.clone(), placed(varying.clone())]),
            Ok(vec![placed(varying.clone()), placed(varying.clone())]),
        );
        for input in [unplaced.clone(), placed(replicated.clone())] {
            assert_eq!(
                operation.output_types_for(&[placed(varying.clone()), input.clone()]),
                Err(TypeError::invalid(format!(
                    "`{KERNEL_CALL_OPERATION_NAME}` read-write parameter 2 receives `{input}`, which does not vary \
                     along manual axis `x` like another input, so its result could not hold a value that differs on \
                     each device",
                ))),
            );
        }

        // Only the sharding of an input is free, a pending reduction is not a placement, and placed inputs share one
        // mesh.
        let mismatch = TypeError::invalid(format!(
            "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
        ));
        assert_eq!(operation.output_types_for(std::slice::from_ref(&unplaced)), Err(mismatch.clone()));
        assert_eq!(
            operation.output_types_for(&[
                ArrayIrType::Dimension(DimensionType::new("dim", DimensionBounds::unbounded())),
                unplaced.clone(),
            ]),
            Err(mismatch.clone()),
        );
        assert_eq!(
            operation.output_types_for(&[ArrayIrType::Array(ArrayType::scalar(DataType::F32)), unplaced.clone()]),
            Err(mismatch.clone()),
        );
        assert_eq!(
            operation.output_types_for(&[
                ArrayIrType::Array(scalar.clone().with_memory(Memory::Host { pinned: true })),
                unplaced.clone(),
            ]),
            Err(mismatch.clone()),
        );
        assert_eq!(
            operation.output_types_for(&[
                ArrayIrType::Array(scalar.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![], vec![])))),
                unplaced.clone(),
            ]),
            Err(mismatch),
        );
        assert_eq!(
            operation
                .output_types_for(&[placed(replicated.clone().with_unreduced_axes(["x"]).unwrap()), unplaced.clone()]),
            Err(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input type \
                 `i32[][sharding={{mesh<['x'=2:manual]>, [], unreduced={{'x'}}}}]` carries a pending reduction",
            ))),
        );
        assert_eq!(
            operation.output_types_for(&[placed(replicated.clone().with_reduced_axes(["x"]).unwrap()), unplaced]),
            Err(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input type \
                 `i32[][sharding={{mesh<['x'=2:manual]>, [], reduced={{'x'}}}}]` carries a pending reduction",
            ))),
        );
        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        assert_eq!(
            operation.output_types_for(&[placed(replicated), placed(Sharding::replicated(other_mesh, 0))]),
            Err(TypeError::invalid(format!("`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh"))),
        );

        // Placed inputs validate their sharding rank and axes against the declared parameter type and validate shard
        // layouts when an explicit layout is present.
        let laid_out_vector =
            ArrayType::new_static(DataType::I32, [4]).with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        let laid_out_call = KernelCallOperation::new(
            Grid::empty(),
            vec![whole_array_parameter(laid_out_vector.clone(), KernelParameterAccess::ReadWrite).unwrap()],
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
                whole_array_parameter(ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::ReadOnly)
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
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                parameter(KernelParameterAccess::WriteOnly),
                parameter(KernelParameterAccess::ReadOnly),
                parameter(KernelParameterAccess::ReadWrite),
            ],
        )
        .unwrap();
        assert_eq!(
            operation.parameter_slots().collect::<Vec<_>>(),
            vec![(None, Some(0)), (Some(0), None), (Some(1), Some(1))],
        );
    }

    #[test]
    fn test_kernel_call_operation_aliases() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                parameter(KernelParameterAccess::ReadOnly),
                parameter(KernelParameterAccess::WriteOnly),
                parameter(KernelParameterAccess::ReadWrite),
            ],
        )
        .unwrap();
        assert_eq!(operation.aliases(), vec![(1, 1)]);
        assert_eq!(copy_definition().operation().aliases(), vec![]);
    }

    #[test]
    fn test_kernel_call_operation_boundary_contract() {
        assert_eq!(
            copy_definition().operation().boundary_contract(),
            KernelBoundaryContract::new(vec![
                Some(KernelParameterAccess::ReadOnly),
                Some(KernelParameterAccess::WriteOnly),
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
    fn test_kernel_call_operation_encode() {
        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let mut mapping_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        mapping_builder.add_input(DimensionType::new("row", DimensionBounds::non_negative(Some(3)).unwrap()).into());
        let offset = mapping_builder
            .add_input(DimensionType::new("offset", DimensionBounds::non_negative(Some(7)).unwrap()).into());
        let mapping = BlockMapping::new(
            mapping_builder.build(vec![offset], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::Masked,
        )
        .unwrap();
        let operation = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![GridAxis::parallel(rows).with_name("row_axis").unwrap()]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [8]),
                    KernelParameterAccess::ReadWrite,
                    mapping,
                )
                .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();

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
        let build_call = |grid_name: &str, axis_name: &str, coordinate_name: &str, access: KernelParameterAccess| {
            let rows = DimensionVariable::new(grid_name, DimensionBounds::non_negative(Some(4)).unwrap());
            let mut mapping_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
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
        };

        // Semantic keys strip nominal variable names and grid axis names while preserving semantic structure.
        let operation = build_call("rows", "row_axis", "row", KernelParameterAccess::ReadOnly);
        let renamed = build_call("other_rows", "other_axis", "other_row", KernelParameterAccess::ReadOnly);
        let mut encoder = SemanticKeyEncoder::new();
        let key = operation.encode_key(&mut encoder).unwrap();
        let mut renamed_encoder = SemanticKeyEncoder::new();
        assert_eq!(renamed.encode_key(&mut renamed_encoder).unwrap(), key);
        assert_eq!(renamed_encoder.into_variables(), encoder.into_variables());

        let different_access = build_call("rows", "row_axis", "row", KernelParameterAccess::ReadWrite);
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
                "`{KERNEL_CALL_OPERATION_NAME}` body must publish results through its declared output references",
            ))),
        );
    }

    #[test]
    fn test_kernel_call_operation_input_region_provenance() {
        let definition = dynamic_definition("extent", 4, true);
        let operation = definition.operation();
        // The reference and both generated coordinates share the same local provenance category.
        assert_eq!(operation.input_region_provenance(0, 0), InputRegionProvenance::Local);
        assert_eq!(operation.input_region_provenance(0, 1), InputRegionProvenance::Local);
        assert_eq!(operation.input_region_provenance(0, 2), InputRegionProvenance::Local);
        assert_eq!(operation.input_region_provenance(0, 3), InputRegionProvenance::None);
        assert_eq!(operation.input_region_provenance(1, 0), InputRegionProvenance::None);

        // Scalar prefetch body inputs map to their outer array input positions after parameters that are not
        // write-only.
        let prefetch = prefetch_definition();
        let prefetch_operation = prefetch.operation();
        assert_eq!(prefetch_operation.input_region_provenance(0, 0), InputRegionProvenance::Local);
        assert_eq!(prefetch_operation.input_region_provenance(0, 1), InputRegionProvenance::Local);
        assert_eq!(prefetch_operation.input_region_provenance(0, 2), InputRegionProvenance::Local);
        assert_eq!(prefetch_operation.input_region_provenance(0, 3), InputRegionProvenance::Input { index: 1 });
        assert_eq!(prefetch_operation.input_region_provenance(0, 4), InputRegionProvenance::None);

        let mixed = mapped_call(
            Grid::empty(),
            vec![
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ],
            vec![ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I64)],
        )
        .unwrap();
        assert_eq!(mixed.input_region_provenance(0, 0), InputRegionProvenance::Local);
        assert_eq!(mixed.input_region_provenance(0, 1), InputRegionProvenance::Local);
        assert_eq!(mixed.input_region_provenance(0, 2), InputRegionProvenance::Local);
        assert_eq!(mixed.input_region_provenance(0, 3), InputRegionProvenance::Input { index: 2 });
        assert_eq!(mixed.input_region_provenance(0, 4), InputRegionProvenance::Input { index: 3 });
        assert_eq!(mixed.input_region_provenance(0, 5), InputRegionProvenance::None);
    }

    #[test]
    fn test_kernel_call_operation_region_capture_input_count() {
        assert_eq!(copy_definition().operation().region_capture_input_count(0), Some(0));
        assert_eq!(copy_definition().operation().region_capture_input_count(1), None);
    }

    #[test]
    fn test_kernel_call_operation_allows_reference_access_through_region_input() {
        let parallel = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![],
        )
        .unwrap();
        let sequential = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Sequential)]).unwrap(),
            vec![],
        )
        .unwrap();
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

        // Converting a scalar prefetched value, even without parameter mappings, and evaluating a mapping that may
        // fail are both assertions until specialized.
        let prefetch_types = vec![ArrayType::scalar(DataType::I32)];
        let unused_prefetch = KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], prefetch_types).unwrap();
        assert_eq!(unused_prefetch.effects().as_ref(), &assertion);
        let division = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        assert_eq!(division.operation().effects().as_ref(), &assertion);
        let offset = prefetch_mapping_definition(MappingExpression::Prefetch(0));
        assert_eq!(offset.operation().effects().as_ref(), &assertion);
        let coordinate = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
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
        // A read-only call with no results whose mapping computes `0 / d` fails for a prefetched `d` of zero, when it
        // is interpreted directly and after simplification of an enclosing program that discards the call.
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
        let inputs = vec![ArrayIrValue::Array(input), ArrayIrValue::Array(zero.clone())];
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
        let inputs = vec![ArrayIrValue::Array(input), ArrayIrValue::Array(negative.clone())];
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
        let inputs = vec![ArrayIrValue::Array(input.clone()), ArrayIrValue::Array(two.clone())];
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
        assert_eq!(program.interpret(vec![ArrayIrValue::Array(input)]), Ok(vec![]));
    }

    #[test]
    fn test_kernel_call_operation_effects_order() {
        // A failing call and a failing conversion that precedes or follows it report the earlier failure in program
        // order, both directly and after simplification.
        let definition = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        let checked = DimensionVariable::new("checked", DimensionBounds::non_negative(Some(10)).unwrap());
        let program = |assertion_first: bool| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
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
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
                .unwrap()
        };
        let inputs = vec![
            ArrayIrValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap()),
            ArrayIrValue::Array(Array::scalar(0i32).unwrap()),
            ArrayIrValue::Array(Array::scalar(-1i32).unwrap()),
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
        // A read-only call with no results whose total mapping selects a window that fails its boundary checks fails
        // when it is interpreted directly and after simplification of an enclosing program that discards the call.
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
            let operation = mapped_call(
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
            let inputs = vec![ArrayIrValue::Array(input.clone())];
            assert_eq!(program.interpret(inputs.clone()), Err(expected.clone()));
            assert_eq!(simplified.interpret(inputs), Err(expected));
        }

        // Windows whose bounds prove the checks declare no effect, so an unused pure call is eliminated. Three blocks
        // of two elements exceed an `i32[4]` unless they are masked.
        let tiled = |extent: usize, boundary: BoundaryPolicy| {
            mapped_call(
                Grid::new(vec![GridAxis::new(Dimension::Static(extent), GridExecution::Parallel)]).unwrap(),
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
        let whole = mapped_call(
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
    fn test_kernel_call_operation_effects_grid_and_empty_launch() {
        let assertion = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion));

        // Unspecialized dynamic grids retain an assertion until specialized to static in-bounds extents.
        let dynamic = dynamic_definition("extent", 4, true);
        assert_eq!(dynamic.operation().effects().as_ref(), &assertion);
        let specialized = dynamic.specialize_grid(&[2, 2]).unwrap();
        assert_eq!(specialized.operation().effects().as_ref(), Effects::empty());

        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic_tiled = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Dynamic(tiles), GridExecution::Parallel)]).unwrap(),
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

        // An empty grid with a non-empty write-only output always fails launch qualification, so simplification must
        // retain the call, whereas an empty write-only output or a read-only input needs no assertion.
        let empty_grid = Grid::new(vec![GridAxis::new(Dimension::Static(0), GridExecution::Parallel)]).unwrap();
        let uncovered = mapped_call(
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

        let empty_output = mapped_call(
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

        let read_only_empty = mapped_call(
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
            mapped_call(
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
        let maximum = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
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

        // The body never writes its output, which qualification reports once its budget covers the grid. Staging
        // cannot tell, so the unused call survives simplification and fails where it is interpreted.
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
        // Identity renaming on a static call preserves its signature and rendering.
        let static_call = copy_definition().operation().clone();
        let renamed_static = static_call.rename_type_identities(&TypeIdentityRenaming::new()).unwrap();
        assert_eq!(renamed_static.grid(), static_call.grid());
        assert_eq!(renamed_static.input_types(), static_call.input_types());
        assert_eq!(renamed_static.output_types(), static_call.output_types());
        assert_eq!(renamed_static.to_string(), static_call.to_string());

        // Renames nominal dimension variables across dynamic grid extents, mapping coordinates and prefetch dimension
        // inputs, and generated coordinate types, while preserving static parameter and scalar prefetch array types.
        let grid_bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let coordinate_bounds = DimensionBounds::non_negative(Some(3)).unwrap();
        let prefetch_bounds = DimensionBounds::non_negative(Some(7)).unwrap();
        let grid_extent = DimensionVariable::new("grid_extent", grid_bounds);
        let mapping_coordinate = DimensionVariable::new("mapping_coordinate", coordinate_bounds);
        let mapping_prefetch = DimensionVariable::new("mapping_prefetch", prefetch_bounds);

        let mut mapping_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        mapping_builder.add_input(ArrayIrType::Dimension(mapping_coordinate.clone().into()));
        let prefetch_input = mapping_builder.add_input(ArrayIrType::Dimension(mapping_prefetch.clone().into()));
        let mapping = BlockMapping::new(
            mapping_builder.build(vec![prefetch_input], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let operation = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![GridAxis::new(Dimension::Dynamic(grid_extent.clone()), GridExecution::Parallel)]).unwrap(),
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
    fn test_kernel_call_operation_render() {
        /// Renders a [`KernelCallOperation`] with four spaces of base indentation.
        struct Indented<'o>(&'o KernelCallOperation);

        impl Display for Indented<'_> {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.render(formatter, 4)
            }
        }

        let extent = DimensionVariable::new("extent", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid = Grid::new(vec![
            GridAxis::new(Dimension::Dynamic(extent.clone()), GridExecution::Parallel),
            GridAxis::new(Dimension::Dynamic(extent), GridExecution::Sequential),
        ])
        .unwrap();
        let row = DimensionType::new("x", DimensionBounds::non_negative(Some(3)).unwrap());
        let column = DimensionType::new("y", DimensionBounds::non_negative(Some(3)).unwrap());
        let offset = DimensionType::new("z", DimensionBounds::non_negative(Some(7)).unwrap());
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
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
        let operation = mapped_call(
            Grid::empty(),
            vec![
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ],
            vec![ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I64)],
        )
        .unwrap();
        assert_eq!(operation.base_input_count(), 4);
        assert_eq!(operation.base_input_count(), operation.input_types().len());
        assert_eq!(KernelCallOperation::new(Grid::empty(), vec![]).unwrap().base_input_count(), 0);
    }

    #[test]
    fn test_kernel_call_operation_reference_access_descriptor() {
        let operation = mapped_call(
            Grid::empty(),
            vec![
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ],
            vec![ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I64)],
        )
        .unwrap();
        for index in 0..=operation.base_input_count() {
            assert_eq!(operation.reference_access_descriptor(index), None);
        }
    }

    #[test]
    fn test_kernel_call_operation_with_reference_access_transforms() {
        let operation = copy_definition().operation().clone();
        assert_eq!(
            operation.with_reference_access_transforms(
                1,
                vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] }],
            ),
            Err(ProgramError::MalformedProgram(format!(
                "operation `{KERNEL_CALL_OPERATION_NAME}` does not support the requested transforms at input 1",
            ))),
        );
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation() {
        let definition = scalar_prefetch_definition();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let region = builder.import_region(definition.body().entry_region_ref());
        let outputs = builder
            .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![region], vec![input], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        let value = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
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
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(vec![value]));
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

        // A symbolic input is known to the outer trace but cannot supply a constant for prefetch specialization.
        let staging = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let prefetch = staging.input(ArrayType::scalar(DataType::I32).into());
        let symbolic = program.partially_evaluate_in_context(&staging, &[PartialValue::Known(prefetch)]).unwrap();
        assert_eq!(symbolic.program().to_string(), unknown.program().to_string());
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_mapping_failures() {
        let definition = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        let program = unused_call_program(&definition);
        let data = PartialValue::Unknown(ArrayType::new_static(DataType::I32, vec![4]).into());

        // An unknown prefetched value residualizes the call, which retains its assertion although it has no results.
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
        let zero = ArrayIrValue::Array(Array::scalar(0i32).unwrap());
        let violation = ProgramError::custom(DimensionError::RequirementViolation {
            message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=0, right=0"),
        });
        assert_eq!(
            program.partially_evaluate(&[data.clone(), PartialValue::Known(zero.clone())]).err(),
            Some(ProgramError::custom(KernelError::Mapping(BlockMappingError::Program(violation.clone())))),
        );

        // Under a staging parent, a known zero that fails prefetch specialization keeps the unspecialized call
        // residual instead of aborting partitioning at trace time, so untaken branches retain their runtime assertion.
        let staging = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let staged_zero = staging.lift(zero).unwrap();
        let staged_data = PartialValue::Unknown(ArrayType::new_static(DataType::I32, vec![4]).into());
        let staged_evaluation = program
            .partially_evaluate_in_context(&staging, &[staged_data, PartialValue::Known(staged_zero)])
            .unwrap();
        assert_eq!(staged_evaluation.program().to_string(), unknown.program().to_string());
        assert_eq!(
            staged_evaluation.program().interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap()),
                ArrayIrValue::Array(Array::scalar(0i32).unwrap()),
            ]),
            Err(ProgramError::custom(KernelError::Mapping(BlockMappingError::Program(violation)))),
        );

        // A known valid value specializes the mapping to a constant start, so the pure call is eliminated.
        let two = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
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
        // A rank-0 call whose write-only output the body never writes. Its unspecialized scalar prefetch defers
        // qualification to the launch, and the prefetch conversion keeps an assertion on the call.
        let call = mapped_call(
            Grid::empty(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::WholeArray,
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |_| Ok(())).unwrap();
        let program = unused_call_program(&definition);

        // The specialized definition fails qualification, so the original call remains with its assertion and the
        // residual program still reports the failure although the result is unused.
        let two = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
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

        // A call over one more parallel grid point than the default qualification budget, whose write-only output
        // window starts at the grid coordinate plus the prefetched value. That mapping is not a tiling, so qualifying
        // the specialized definition has to enumerate the grid, which the default budget does not allow, while a
        // sufficient budget finds that the body never writes the output.
        let programs = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS + 1;
        let call = mapped_call(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![programs + 1]),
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
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |_| Ok(())).unwrap();
        let specialized = definition.specialize_prefetch(&[Array::scalar(1i32).unwrap()]).unwrap();
        assert_eq!(
            VerifiedKernel::new(&specialized, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS).err(),
            Some(KernelInitializationError::QualificationLimit {
                programs,
                maximum: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            }),
        );
        assert_eq!(
            VerifiedKernel::new(&specialized, programs).err(),
            Some(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let program = unused_call_program(&definition);

        // The specialized definition is not decided within the default budget, so the specialized call replaces the
        // original one and declares an assertion of its own. The residual program therefore still qualifies the launch
        // although the result is unused, and the sufficient budget above finds the failure of that call.
        let one = ArrayIrValue::Array(Array::scalar(1i32).unwrap());
        let evaluation = program.partially_evaluate(&[PartialValue::Known(one)]).unwrap();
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
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[]),
            Err(ProgramError::custom(KernelInitializationError::QualificationLimit {
                programs,
                maximum: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            })),
        );
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_preserves_failure_order() {
        // An assertion precedes a read-only call whose mapping computes `0 / d` for the prefetched `d`.
        let definition = prefetch_mapping_definition(MappingExpression::Constant(0) / MappingExpression::Prefetch(0));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let condition = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let input = builder.add_input(ArrayType::new_static(DataType::I32, vec![4]).into());
        let prefetch = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let assertion = KernelOperation::Portable(ArrayIrOperation::Assert(AssertOperation::new("first")));
        builder.add_instruction(assertion, vec![], vec![condition], None).unwrap();
        let region = builder.import_region(definition.body().entry_region_ref());
        builder
            .add_instruction(
                KernelOperation::Call(definition.operation().clone()),
                vec![region],
                vec![input, prefetch],
                None,
            )
            .unwrap();
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
            .unwrap();
        let data = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let zero = Array::scalar(0i32).unwrap();
        let first = AssertionError::Failed { message: "first".to_owned(), observations: vec![] };
        assert!(matches!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::scalar(false).unwrap()),
                ArrayIrValue::Array(data.clone()),
                ArrayIrValue::Array(zero.clone()),
            ]),
            Err(error) if error.downcast_custom::<AssertionError>() == Some(&first),
        ));

        // A residual assertion keeps the known zero from being specialized ahead of it, so the original call and its
        // prefetched input remain residual and the assertion still fails first.
        let evaluation = program
            .partially_evaluate(&[
                PartialValue::Unknown(ArrayType::scalar(DataType::Boolean).into()),
                PartialValue::Unknown(ArrayType::new_static(DataType::I32, vec![4]).into()),
                PartialValue::Known(ArrayIrValue::Array(zero)),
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
        let condition = |value: bool| ArrayIrValue::Array(Array::scalar(value).unwrap());
        assert!(matches!(
            evaluation.interpret(&EagerContext::new(), &[condition(false), ArrayIrValue::Array(data.clone())]),
            Err(error) if error.downcast_custom::<AssertionError>() == Some(&first),
        ));
        let violation = ProgramError::custom(DimensionError::RequirementViolation {
            message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=0, right=0"),
        });
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[condition(true), ArrayIrValue::Array(data)]),
            Err(ProgramError::custom(KernelError::Mapping(BlockMappingError::Program(violation)))),
        );
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_inputs() {
        /// Region driver that exposes the body of one kernel call and supports no recursive partial evaluation.
        struct CallBodyDriver<'o> {
            /// Kernel definition whose entry body region this driver exposes.
            definition: &'o KernelDefinition,
        }

        impl RegionDriver<ArrayIrValue<Array>, KernelOperation> for CallBodyDriver<'_> {
            fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, ArrayIrValue<Array>, KernelOperation>>
            where
                ArrayIrValue<Array>: 'r,
                KernelOperation: 'r,
            {
                std::iter::once(self.definition.body().entry_region_ref())
            }
        }

        impl PartialEvaluationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation>> for CallBodyDriver<'_> {
            fn partially_evaluate_region(
                &self,
                context: &PartialEvaluationContext<EagerContext<ArrayIrValue<Array>, KernelOperation>>,
                index: usize,
                inputs: Vec<PartialEvaluationValue<ArrayIrValue<Array>>>,
            ) -> Result<Vec<PartialEvaluationValue<ArrayIrValue<Array>>>, ProgramError> {
                let _ = (context, index, inputs);
                panic!("a kernel call never partially evaluates its body")
            }

            fn partially_evaluate_program(
                &self,
                context: &PartialEvaluationContext<EagerContext<ArrayIrValue<Array>, KernelOperation>>,
                region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
                knowledge: &[PartialValue<ArrayIrValue<Array>>],
            ) -> Result<PartialEvaluation<EagerContext<ArrayIrValue<Array>, KernelOperation>>, ProgramError>
            {
                let _ = (context, region, knowledge);
                panic!("a kernel call never partially evaluates its body")
            }

            fn partition_program(
                &self,
                context: &PartialEvaluationContext<EagerContext<ArrayIrValue<Array>, KernelOperation>>,
                region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
                input_known: &[bool],
            ) -> Result<PartitionedProgram<ArrayIrValue<Array>, KernelOperation>, ProgramError> {
                let _ = (context, region, input_known);
                panic!("a kernel call never partitions its body")
            }
        }

        // A call that copies the element of its `i32[4]` data input at the prefetched start into its `i32[1]` result,
        // whose logical inputs are therefore `[i32[4], i32[]]`.
        let data_type = ArrayType::new_static(DataType::I32, vec![4]);
        let prefetch_type = ArrayType::scalar(DataType::I32);
        let call = mapped_call(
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
                    ArrayType::new_static(DataType::I32, vec![1]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![prefetch_type.clone()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |(references, _, _)| {
            let value = references[0].read()?;
            references[1].write(&value)
        })
        .unwrap();
        let driver = CallBodyDriver { definition: &definition };
        let operation = definition.operation();
        let data = ArrayIrValue::Array(Array::vector(vec![5i32, 6, 7, 8]).unwrap());
        let two = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
        let evaluate = |inputs: &[Option<ArrayIrValue<Array>>], types: &[ArrayType]| {
            let context = PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation>::new());
            let inputs = inputs
                .iter()
                .zip(types)
                .enumerate()
                .map(|(index, (input, r#type))| match input {
                    Some(value) => PartialEvaluationValue::known_input(value.clone()),
                    None => context.unknown_input(r#type.clone().into(), index),
                })
                .collect::<Vec<_>>();
            let outputs = operation.partially_evaluate(&context, &driver, &inputs)?;
            context.into_evaluation(outputs)
        };
        let mismatch = ProgramError::Type(TypeError::invalid(format!(
            "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
        )));

        // Inputs that do not match the original signature are rejected before the prefetch values are split off,
        // whether the trailing input is known or not.
        let i64_two = ArrayIrValue::Array(Array::scalar(2i64).unwrap());
        let i64_type = ArrayType::scalar(DataType::I64);
        assert_eq!(evaluate(&[], &[]).map(|_| ()), Err(mismatch.clone()));
        let prefetch_types = std::slice::from_ref(&prefetch_type);
        assert_eq!(evaluate(&[Some(two.clone())], prefetch_types).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(evaluate(&[None], prefetch_types).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(
            evaluate(&[Some(data.clone())], std::slice::from_ref(&data_type)).map(|_| ()),
            Err(mismatch.clone()),
        );
        assert_eq!(
            evaluate(&[None, None, Some(two.clone())], &[data_type.clone(), data_type.clone(), prefetch_type.clone()])
                .map(|_| ()),
            Err(mismatch.clone()),
        );
        assert_eq!(
            evaluate(&[None, Some(i64_two)], &[data_type.clone(), i64_type.clone()]).map(|_| ()),
            Err(mismatch.clone()),
        );
        assert_eq!(evaluate(&[None, None], &[data_type.clone(), i64_type]).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(
            evaluate(&[Some(two.clone()), None], &[prefetch_type.clone(), data_type.clone()]).map(|_| ()),
            Err(mismatch),
        );

        // A known prefetch value specializes the call, whose residual takes only the data input, known or not.
        let expected = vec![ArrayIrValue::Array(Array::vector(vec![7i32]).unwrap())];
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
        let evaluation = evaluate(&[None, Some(two.clone())], &[data_type.clone(), prefetch_type.clone()]).unwrap();
        assert_eq!(evaluation.program().to_string(), specialized);
        assert_eq!(evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&data)), Ok(expected.clone()));
        let evaluation =
            evaluate(&[Some(data.clone()), Some(two.clone())], &[data_type.clone(), prefetch_type.clone()]).unwrap();
        assert_eq!(evaluation.program().to_string(), specialized);
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(expected.clone()));

        // An unknown prefetch value leaves the original call and its complete input list residual. The known data input
        // becomes a residual program input after the unknown prefetch value.
        let evaluation = evaluate(&[Some(data.clone()), None], &[data_type.clone(), prefetch_type.clone()]).unwrap();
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
        let evaluation = evaluate(&[None, None], &[data_type, prefetch_type]).unwrap();
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[data, two]), Ok(expected));
    }

    #[test]
    fn test_kernel_call_operation_partial_evaluation_prefetch_placement() {
        // A call that copies its scalar prefetch into its write-only result.
        let definition = scalar_prefetch_definition();
        let program = |input_type: ArrayType| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_input(ArrayIrType::Array(input_type));
            let region = builder.import_region(definition.body().entry_region_ref());
            let outputs = builder
                .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![region], vec![input], None)
                .unwrap()
                .to_vec();
            let structure = vec![Placeholder];
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, structure.clone(), structure)
                .unwrap()
        };
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let bytes = Array::scalar(3i32).unwrap().logical_bytes();
        let placed = |sharding: Sharding| {
            let r#type = ArrayType::scalar(DataType::I32).with_sharding(Some(sharding)).unwrap();
            (r#type.clone(), ArrayIrValue::Array(Array::from_logical_bytes(r#type, &bytes).unwrap()))
        };

        // A merely replicated prefetch value specializes like its physical value, and the result keeps the type that
        // the original call infers from it.
        let (replicated_type, replicated) = placed(Sharding::replicated(mesh.clone(), 0));
        let replicated_program = program(replicated_type);
        let expected = replicated_program.interpret(vec![replicated.clone()]).unwrap();
        assert_eq!(expected, vec![ArrayIrValue::Array(Array::scalar(3i32).unwrap())]);
        let evaluation = replicated_program.partially_evaluate(&[PartialValue::Known(replicated)]).unwrap();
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

        // A prefetch value that varies along `x` makes the result vary along `x`, which the specialized call could not
        // express, so the original call remains residual with its prefetched input.
        let varying_sharding = Sharding::replicated(mesh, 0).with_varying_manual_axes(["x"]).unwrap();
        let (varying_type, varying) = placed(varying_sharding.clone());
        let varying_program = program(varying_type.clone());
        let expected = varying_program.interpret(vec![varying.clone()]).unwrap();
        let evaluation = varying_program.partially_evaluate(&[PartialValue::Known(varying.clone())]).unwrap();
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

        // Even when the call has zero outputs, so specialized and original output type lists are both empty, a
        // prefetch input that varies along a manual axis must never be specialized into an invariant constant.
        let zero_output_definition = prefetch_mapping_definition(MappingExpression::Prefetch(0));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let data_input = builder.add_input(ArrayType::new_static(DataType::I32, vec![4]).into());
        let prefetch_input = builder.add_input(ArrayIrType::Array(varying_type.clone()));
        let region = builder.import_region(zero_output_definition.body().entry_region_ref());
        builder
            .add_instruction(
                KernelOperation::Call(zero_output_definition.operation().clone()),
                vec![region],
                vec![data_input, prefetch_input],
                None,
            )
            .unwrap();
        let zero_output_program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let zero_output_evaluation = zero_output_program
            .partially_evaluate(&[
                PartialValue::Unknown(ArrayType::new_static(DataType::I32, vec![4]).into()),
                PartialValue::Known(varying.clone()),
            ])
            .unwrap();
        assert_eq!(
            zero_output_evaluation.program().to_string(),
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

        // Likewise, when another data input already carries the same `varying_manual` axes, so removing the prefetch
        // input leaves the output sharding unchanged, the prefetch input that varies along that manual axis must still
        // remain residual instead of being baked into one host constant across devices.
        let shared_variation_call = mapped_call(
            Grid::empty(),
            vec![
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let shared_variation_definition: KernelDefinition =
            KernelDefinition::trace_with_prefetch(shared_variation_call, |(references, _, values)| {
                let data = references[0].read()?;
                references[1].write(&data.add(&values[0])?)
            })
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let data_input = builder.add_input(ArrayIrType::Array(varying_type.clone()));
        let prefetch_input = builder.add_input(ArrayIrType::Array(varying_type.clone()));
        let region = builder.import_region(shared_variation_definition.body().entry_region_ref());
        let outputs = builder
            .add_instruction(
                KernelOperation::Call(shared_variation_definition.operation().clone()),
                vec![region],
                vec![data_input, prefetch_input],
                None,
            )
            .unwrap()
            .to_vec();
        let shared_variation_program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                outputs,
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let shared_variation_evaluation = shared_variation_program
            .partially_evaluate(&[
                PartialValue::Unknown(ArrayIrType::Array(varying_type)),
                PartialValue::Known(varying),
            ])
            .unwrap();
        let expected_program = indoc! {"
            lambda %0:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}], \
                %1:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] .
            let %2:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = kernel_call [
                grid=[],
                prefetch_0=i32[],
                identities=[0, 0],
                identity_0_bounds=[0, ∞),
                parameter_0=read-only i32[] [] InBounds,
                mapping_0={
                    lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                    in ()
                },
                parameter_1=write-only i32[] [] InBounds,
                mapping_1={
                    lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                    in ()
                },
            ] %0 %1 [
                body={
                    lambda %0:ref<i32[]>, %1:ref<i32[]>, %2:i32[] .
                    let %3:i32[] = reference_read %0
                        %4:i32[] = add %3 %2
                        () = reference_write %1 %4
                    in ()
                },
            ]
            in (%2)"
        };
        assert_eq!(shared_variation_evaluation.program().to_string(), expected_program);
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
        let definition = copy_definition();
        assert_eq!(definition.references().parameters().len(), 2);
        assert_eq!(
            format!("{definition:?}"),
            format!(
                "KernelDefinition {{ operation: {:?}, body: {:?}, references: {:?} }}",
                definition.operation(),
                definition.body(),
                definition.references(),
            ),
        );
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = builder.add_input(parameter(KernelParameterAccess::ReadOnly).body_type());
        let value = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let entry = body.entry_region_ref().id();
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadOnly)]).unwrap();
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
        // The unused `zero` and the unused sum of the value that is read are dead work, and the read stays because a
        // reference access is observable.
        let operation = copy_definition().operation().clone();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_input(operation.parameters()[0].body_type());
        let output = builder.add_input(operation.parameters()[1].body_type());
        builder
            .add_instruction(
                ArrayIrOperation::from(ArrayOperation::Zero(ZeroOperation::new(ArrayType::scalar(DataType::I32)))),
                vec![],
                vec![],
                None,
            )
            .unwrap();
        let initial = builder.add_constant(ArrayIrValue::Array(Array::scalar(9i32).unwrap()));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, initial], None)
            .unwrap();
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
        builder
            .add_instruction(
                ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                vec![],
                vec![value, value],
                None,
            )
            .unwrap();
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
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
                    () = reference_write %1 %4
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
                    () = reference_write %1 %3
                in ()"},
        );
        assert_eq!(definition.body().interface(), body.interface());
        assert_eq!(definition.body().effects(), body.effects());
        let input = Array::scalar(17i32).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));

        // A body that a caller simplified first, and the body of a definition, give the same definition.
        let simplified = body.into_simplified().unwrap();
        assert_eq!(simplified.to_string(), definition.body().to_string());
        for body in [simplified, definition.body().clone()] {
            let rebuilt = KernelDefinition::new(operation.clone(), body).unwrap();
            assert_eq!(rebuilt.body().to_string(), definition.body().to_string());
            assert_eq!(rebuilt.semantic_key().unwrap(), definition.semantic_key().unwrap());
        }
    }

    #[test]
    fn test_kernel_definition_new_keeps_instruction_order() {
        // The mask of the scratch is taken before the scratch is frozen and is written afterward. Taking the mask
        // declares no reference access, so only its position keeps it ahead of the instruction that consumes the
        // scratch, and a definition that moved it to its first use would be rejected.
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::Boolean, [2]), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(operation.body_input_types()[0].clone());
        let scratch = builder
            .add_instruction(
                ScratchOperation::new(ArrayType::new_static(DataType::F32, [2]), 4).unwrap(),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        let initial = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![scratch, initial], None)
            .unwrap();
        let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![scratch], None).unwrap()[0];
        builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![scratch], None).unwrap();
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, mask], None).unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(operation, body.clone()).unwrap();
        assert_eq!(definition.body().to_string(), body.to_string());
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::vector(vec![true, true]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_new_rejects_shard_maps() {
        // A kernel body runs on one device, so a `shard_map` anywhere in the attached region closure of its body is
        // rejected, whether it is applied in the body itself or inside a nested region.

        /// Builds an identity `shard_map` over an `i32` scalar that is replicated along the manual mesh axis `x`,
        /// whose body is attached as a kernel family region. Its global input and output types carry the replicated
        /// sharding.
        fn identity_shard_map() -> (ShardMapOperation, FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation>>)
        {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
            let boundary = ShardMapBoundary::new(
                mesh.clone(),
                vec![Sharding::replicated(mesh.clone(), 0)],
                vec![Sharding::replicated(mesh, 0)],
                vec!["x".to_string()],
            )
            .unwrap();
            let scalar_type = ArrayType::scalar(DataType::I32);
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_input(boundary.local_input_type(0, &scalar_type).unwrap().into());
            let body = builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
            let operation = ShardMapOperation::from_program(&body, vec![scalar_type.into()], boundary).unwrap();
            (operation, body)
        }

        /// Builds a scalar copy kernel whose body also runs `apply` on a constant of the placed type `r#type` between
        /// its read and its write. Kernel parameters are physical, so only such a constant can have the global type of
        /// a `shard_map` boundary. The body prints the result of `apply`, which keeps it live.
        fn definition(
            r#type: &ArrayType,
            apply: impl FnOnce(&mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation>, AtomId) -> AtomId,
        ) -> (Result<KernelDefinition, KernelError>, RegionId) {
            let scalar = ArrayType::scalar(DataType::I32);
            let operation = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::new(scalar.clone(), KernelParameterAccess::ReadOnly, scalar_mapping()).unwrap(),
                    KernelParameter::new(scalar, KernelParameterAccess::WriteOnly, scalar_mapping()).unwrap(),
                ],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_input(operation.parameters()[0].body_type());
            let output = builder.add_input(operation.parameters()[1].body_type());
            let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
            let placed =
                builder.add_constant(ArrayIrValue::Array(Array::from_elements(r#type.clone(), &[0i32]).unwrap()));
            let result = apply(&mut builder, placed);
            let print = ArrayOperation::<Array>::Print(PrintOperation::new("result"));
            builder.add_instruction(print, vec![], vec![result], None).unwrap();
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
            let body = builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
            let entry = body.entry_region_ref().id();
            (KernelDefinition::new(operation, body), entry)
        }

        // Every case stages a body with valid types, because the constant that the `shard_map` receives has the global
        // type of the identity `shard_map` boundary.
        let (operation, _) = identity_shard_map();
        assert_eq!(operation.global_output_types(), operation.global_input_types());
        let global_type = <&ArrayType>::try_from(&operation.global_input_types()[0]).unwrap().clone();

        // A `shard_map` of arrays in the body itself.
        let (result, entry) = definition(&global_type, |builder, value| {
            let (operation, body) = identity_shard_map();
            let body = builder.import_program(body);
            builder
                .add_instruction(ArrayIrOperation::ShardMap(operation), vec![body], vec![value], None)
                .unwrap()[0]
        });
        let error = result.unwrap_err();
        assert_eq!(
            error,
            KernelError::UnsupportedOperation {
                operation: SHARD_MAP_OPERATION_NAME,
                instruction: InstructionId::new(entry, 1),
            },
        );
        assert_eq!(
            error.to_string(),
            format!(
                "kernel body instruction {} applies `{SHARD_MAP_OPERATION_NAME}`, which kernel bodies do not support",
                InstructionId::new(entry, 1),
            ),
        );

        // A `shard_map` inside a nested region of the body is found through the attached region closure, and the error
        // names its instruction in that nested region.
        let mut nested_region = None;
        let (result, _) = definition(&global_type, |builder, value| {
            let branch = |nested: bool| {
                let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
                let input = branch.add_input(global_type.clone().into());
                let output = if nested {
                    let (operation, body) = identity_shard_map();
                    let body = branch.import_program(body);
                    branch
                        .add_instruction(ArrayIrOperation::ShardMap(operation), vec![body], vec![input], None)
                        .unwrap()[0]
                } else {
                    input
                };
                branch
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                        vec![output],
                        vec![Placeholder],
                        vec![Placeholder],
                    )
                    .unwrap()
            };
            let true_branch = builder.import_program(branch(true));
            nested_region = Some(true_branch);
            let false_branch = builder.import_program(branch(false));
            let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            builder
                .add_instruction(
                    ConditionOperation::<ArrayIrType>::new(),
                    vec![true_branch, false_branch],
                    vec![predicate, value],
                    None,
                )
                .unwrap()[0]
        });
        assert_eq!(
            result.unwrap_err(),
            KernelError::UnsupportedOperation {
                operation: SHARD_MAP_OPERATION_NAME,
                instruction: InstructionId::new(nested_region.unwrap(), 0),
            },
        );
    }

    #[test]
    fn test_kernel_definition_new_validates_nested_calls() {
        // A valid nested `kernel_call` that writes its own `WriteOnly` block reference is admitted inside an outer
        // kernel whose own parameter is `ReadOnly`.
        let valid_inner = copy_definition();
        let read_only_outer =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadOnly)]).unwrap();
        let mut valid_outer_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let outer_reference = valid_outer_builder.add_input(read_only_outer.parameters()[0].body_type());
        let valid_inner_region = valid_outer_builder.import_program(valid_inner.body().clone());
        let outer_value = valid_outer_builder
            .add_instruction(ReferenceReadOperation::new(), vec![], vec![outer_reference], None)
            .unwrap()[0];
        let nested_value = valid_outer_builder
            .add_instruction(
                KernelOperation::Call(valid_inner.operation().clone()),
                vec![valid_inner_region],
                vec![outer_value],
                None,
            )
            .unwrap()[0];
        valid_outer_builder
            .add_instruction(ArrayOperation::Print(PrintOperation::new("inner")), vec![], vec![nested_value], None)
            .unwrap();
        let valid_outer_body = valid_outer_builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let valid_definition = KernelDefinition::new(read_only_outer, valid_outer_body).unwrap();
        assert_eq!(
            valid_definition.references().parameter(0).unwrap().modes(),
            &BTreeSet::from([ReferenceAccessMode::Read]),
        );

        // An unvalidated nested `kernel_call` whose attached body writes to a read-only parameter is rejected whether
        // it appears directly in the outer body or inside a nested region.
        let inner_call =
            KernelCallOperation::new(Grid::empty(), vec![parameter(KernelParameterAccess::ReadOnly)]).unwrap();
        let invalid_inner_body = || {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = builder.add_input(inner_call.parameters()[0].body_type());
            let one = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, one], None).unwrap();
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap()
        };

        let outer_call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let mut outer_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inner_region = outer_builder.import_program(invalid_inner_body());
        let zero = outer_builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
        outer_builder
            .add_instruction(KernelOperation::Call(inner_call.clone()), vec![inner_region], vec![zero], None)
            .unwrap();
        let outer_body = outer_builder.build(vec![], vec![], vec![]).unwrap();
        assert_eq!(
            KernelDefinition::new(outer_call.clone(), outer_body).unwrap_err(),
            KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: InstructionId::new(inner_region, 0),
            }),
        );

        // Also check a nested `kernel_call` inside an attached `condition` branch.
        let mut branch_true = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let nested_inner = branch_true.import_program(invalid_inner_body());
        let branch_input = branch_true.add_input(ArrayType::scalar(DataType::I32).into());
        branch_true
            .add_instruction(KernelOperation::Call(inner_call), vec![nested_inner], vec![branch_input], None)
            .unwrap();
        let branch_true = branch_true
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();
        let mut branch_false = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        branch_false.add_input(ArrayType::scalar(DataType::I32).into());
        let branch_false = branch_false
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        let mut outer_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let true_region = outer_builder.import_program(branch_true);
        let false_region = outer_builder.import_program(branch_false);
        let predicate = outer_builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let zero = outer_builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
        outer_builder
            .add_instruction(
                ConditionOperation::<ArrayIrType>::new(),
                vec![true_region, false_region],
                vec![predicate, zero],
                None,
            )
            .unwrap();
        let outer_body = outer_builder.build(vec![], vec![], vec![]).unwrap();
        let nested_call_region =
            outer_body.entry_region_ref().with_id(true_region).unwrap().instructions()[0].regions()[0];
        assert_eq!(
            KernelDefinition::new(outer_call.clone(), outer_body).unwrap_err(),
            KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: InstructionId::new(nested_call_region, 0),
            }),
        );

        // Nested `kernel_call` instructions are also validated against their actual instruction input placements and
        // declared output atom types.
        let two_input_inner = KernelCallOperation::new(
            Grid::empty(),
            vec![
                parameter(KernelParameterAccess::ReadOnly),
                parameter(KernelParameterAccess::ReadOnly),
                parameter(KernelParameterAccess::WriteOnly),
            ],
        )
        .unwrap();
        let valid_two_input_body = {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let left = builder.add_input(two_input_inner.parameters()[0].body_type());
            builder.add_input(two_input_inner.parameters()[1].body_type());
            let output = builder.add_input(two_input_inner.parameters()[2].body_type());
            let loaded = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![left], None).unwrap()[0];
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, loaded], None).unwrap();
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
                .unwrap()
        };

        let mesh_x = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let mesh_y = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let placed_x = Array::from_elements(
            ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh_x, 0)).unwrap(),
            &[1i32],
        )
        .unwrap();
        let placed_y = Array::from_elements(
            ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh_y, 0)).unwrap(),
            &[2i32],
        )
        .unwrap();

        let mut incompatible_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let valid_region = incompatible_builder.import_program(valid_two_input_body.clone());
        let first_placed = incompatible_builder.add_constant(ArrayIrValue::Array(placed_x));
        let second_placed = incompatible_builder.add_constant(ArrayIrValue::Array(placed_y));
        let inner_output = incompatible_builder.add_variable(ArrayType::scalar(DataType::I32).into());
        incompatible_builder.add_instruction_unchecked(Instruction::new(
            KernelOperation::Call(two_input_inner.clone()),
            vec![first_placed, second_placed],
            vec![inner_output],
            vec![valid_region],
        ));
        incompatible_builder
            .add_instruction(ArrayOperation::Print(PrintOperation::new("inner")), vec![], vec![inner_output], None)
            .unwrap();
        let incompatible_body = incompatible_builder.build(vec![], vec![], vec![]).unwrap();
        assert_eq!(
            KernelDefinition::new(outer_call.clone(), incompatible_body).unwrap_err(),
            KernelError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` placed inputs must use the same mesh",
            ))),
        );

        let mut missing_region_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let zero = missing_region_builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
        let inner_output = missing_region_builder.add_variable(ArrayType::scalar(DataType::I32).into());
        missing_region_builder.add_instruction_unchecked(Instruction::new(
            KernelOperation::Call(two_input_inner.clone()),
            vec![zero, zero],
            vec![inner_output],
            vec![],
        ));
        assert_eq!(
            missing_region_builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
                .map_err(KernelError::from)
                .and_then(|body| KernelDefinition::new(outer_call.clone(), body))
                .unwrap_err(),
            KernelError::Program(ProgramError::MalformedProgram(format!(
                "operation `{KERNEL_CALL_OPERATION_NAME}` declares 1 region slots but 0 regions were attached",
            ))),
        );

        let mut arity_mismatch_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let valid_region = arity_mismatch_builder.import_program(valid_two_input_body.clone());
        let zero = arity_mismatch_builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
        arity_mismatch_builder.add_instruction_unchecked(Instruction::new(
            KernelOperation::Call(two_input_inner.clone()),
            vec![zero, zero],
            vec![],
            vec![valid_region],
        ));
        let arity_mismatch_body = arity_mismatch_builder.build(vec![], vec![], vec![]).unwrap();
        let arity_mismatch_entry = arity_mismatch_body.clone().into_simplified().unwrap().entry_region_ref().id();
        assert_eq!(
            KernelDefinition::new(outer_call.clone(), arity_mismatch_body).unwrap_err(),
            KernelError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` at {} produces 1 outputs but the instruction declares 0",
                InstructionId::new(arity_mismatch_entry, 0),
            ))),
        );

        let mut mismatched_output_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let valid_region = mismatched_output_builder.import_program(valid_two_input_body);
        let zero = mismatched_output_builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
        let wrong_output = mismatched_output_builder.add_variable(ArrayType::scalar(DataType::F32).into());
        mismatched_output_builder.add_instruction_unchecked(Instruction::new(
            KernelOperation::Call(two_input_inner),
            vec![zero, zero],
            vec![wrong_output],
            vec![valid_region],
        ));
        mismatched_output_builder
            .add_instruction(ArrayOperation::Print(PrintOperation::new("inner")), vec![], vec![wrong_output], None)
            .unwrap();
        let mismatched_output_body = mismatched_output_builder.build(vec![], vec![], vec![]).unwrap();
        let simplified_entry = mismatched_output_body.clone().into_simplified().unwrap().entry_region_ref().id();
        assert_eq!(
            KernelDefinition::new(outer_call, mismatched_output_body).unwrap_err(),
            KernelError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` at {} output 0 has type `i32[]` but the instruction output atom has \
                 type `f32[]`",
                InstructionId::new(simplified_entry, 0),
            ))),
        );
    }

    #[test]
    fn test_kernel_definition_trace() {
        let explicit = copy_definition();
        let traced = KernelDefinition::<NoKernelExtension>::trace(
            explicit.operation().clone(),
            |(references, _): (Vec<KernelTracer>, Vec<KernelTracer>)| {
                let value = references[0].read()?;
                references[1].write(&value)
            },
        )
        .unwrap();
        assert_eq!(traced.body().to_string(), explicit.body().to_string());
        assert_eq!(traced.semantic_key().unwrap(), explicit.semantic_key().unwrap());
        assert_eq!(traced.body().interface(), explicit.body().interface());
    }

    #[test]
    fn test_kernel_definition_trace_failure() {
        let result = KernelDefinition::<NoKernelExtension>::trace(copy_definition().operation().clone(), |_| {
            Err(ProgramError::MalformedProgram("traceable helper rejected its arguments".to_owned()))
        });
        assert_eq!(
            result.unwrap_err(),
            KernelError::Program(ProgramError::MalformedProgram("traceable helper rejected its arguments".to_owned())),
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
        // The body of a copy only reads its source, which may therefore be declared with or without a result.
        let copy = copy_definition();
        assert_eq!(copy.operation().output_types().len(), 1);
        let aliased = copy.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        assert_eq!(aliased.operation().parameters()[0].access(), KernelParameterAccess::ReadWrite);
        assert_eq!(aliased.operation().input_types(), copy.operation().input_types());
        assert_eq!(aliased.operation().output_types().len(), 2);
        assert_eq!(aliased.operation().coordinate_types(), copy.operation().coordinate_types());
        assert_eq!(aliased.body().to_string(), copy.body().to_string());
        assert_eq!(aliased.mutated_inputs(), vec![false]);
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
    fn test_kernel_definition_operation() {
        assert_eq!(copy_definition().operation().name(), KERNEL_CALL_OPERATION_NAME);
    }

    #[test]
    fn test_kernel_definition_body() {
        assert_eq!(
            copy_definition().body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]>, %1:ref<i32[]> .
                let %2:i32[] = reference_read %0
                    () = reference_write %1 %2
                in ()"},
        );
    }

    #[test]
    fn test_kernel_definition_references() {
        let definition = copy_definition();
        assert_eq!(
            definition
                .references()
                .parameters()
                .iter()
                .map(|parameter| parameter.as_ref().unwrap().access())
                .collect::<Vec<_>>(),
            vec![KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly],
        );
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
        assert_eq!(specialized.body().to_string(), definition.body().to_string());
        assert_eq!(specialized.body().input_types(), definition.body().input_types());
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
        let specialized = definition.specialize_prefetch(&[Array::scalar(2i32).unwrap()]).unwrap();
        assert_eq!(specialized.body().input_types(), specialized.operation().body_input_types());
        assert_eq!(
            specialized.interpret(vec![Array::vector(vec![0i32; 8]).unwrap()], 1),
            Ok(vec![Array::scalar(2i32).unwrap()]),
        );
        assert_ne!(
            specialized.semantic_key().unwrap(),
            definition.specialize_prefetch(&[Array::scalar(3i32).unwrap()]).unwrap().semantic_key().unwrap(),
        );
        assert_eq!(
            specialized.semantic_key().unwrap(),
            prefetch_definition()
                .specialize_prefetch(&[Array::scalar(2i32).unwrap()])
                .unwrap()
                .semantic_key()
                .unwrap(),
        );
    }

    #[test]
    fn test_kernel_definition_specialize_prefetch_matches_runtime_binding() {
        let definition = prefetch_definition();
        let input = Array::vector(vec![0i32; 8]).unwrap();
        let offset = Array::scalar(2i32).unwrap();
        let specialized = definition.specialize_prefetch(std::slice::from_ref(&offset)).unwrap();
        assert_eq!(definition.interpret(vec![input.clone(), offset], 1), specialized.interpret(vec![input.clone()], 1));
        let invalid = Array::scalar(8i32).unwrap();
        let expected = definition.specialize_prefetch(std::slice::from_ref(&invalid)).unwrap_err();
        assert_eq!(definition.interpret(vec![input, invalid], 1), Err(ProgramError::custom(expected)));
    }

    #[test]
    fn test_kernel_definition_specialize_prefetch_rebuilds_mappings() {
        // The table window starts at the prefetched block index times the block extent, which may overflow for an
        // unbounded index and so requires a runtime assertion before specialization.
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(1), GridExecution::Parallel)]).unwrap(),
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
        assert_eq!(body.to_string(), expected.body().to_string());
        assert_eq!(body.interface(), expected.body().interface());
        assert_eq!(references.parameters(), expected.references().parameters());
    }
}
