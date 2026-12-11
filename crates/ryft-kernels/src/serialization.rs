//! Checked, format-independent serialization of portable kernel definitions.
//!
//! This module turns a [`KernelDefinition`] into a versioned wire representation and back, so that a kernel can be
//! stored, cached, or sent to another process and reconstructed there exactly. [`KernelDefinition::from_source`]
//! validates and reconstructs a definition from an opaque [`KernelSource`], and [`KernelDefinition::to_source`] encodes
//! one. Both report a typed [`KernelSerializationError`]. The [`Serialize`] and [`Deserialize`] implementations of
//! [`KernelDefinition`] are thin wrappers over these functions that convert the error into a `serde` error message, so
//! a [`KernelSource`] can be written in any `serde` format and decoded separately when the caller needs the typed
//! error.
//!
//! # Source Model
//!
//! A [`KernelSource`] wraps the shared serialization infrastructure of `ryft-core` (i.e., [`SerializationEncoder`],
//! [`SerializationDecoder`], [`SerializedDimensionVariable`], and [`SerializedProgram`]) together with the colocated
//! wire representations of [`Grid`](crate::grids::Grid), [`BlockMapping`](crate::mappings::BlockMapping),
//! [`KernelParameter`](crate::calls::KernelParameter), [`KernelCallOperation`], and [`KernelOperation`].
//!
//!   - Each nominal [`DimensionVariable`](ryft_core::DimensionVariable) is recorded once with its bounds in a shared
//!     identity table spanning the call metadata, every parameter mapping program, and every region of the body.
//!     Symbolic dimensions index that table directly and reconstruct one fresh variable per entry.
//!   - Mapping programs serialize as [`SerializedProgram`]s over [`ArrayIrOperation`](ryft_core::ArrayIrOperation), and
//!     the kernel body serializes as a [`SerializedProgram`] over [`KernelOperation`], preserving shared region edges,
//!     exact literal bytes, instruction provenance, and canonical reference access transform paths.
//!   - Portable operations delegate to [`SerializedArrayIrOperation`](ryft_core::SerializedArrayIrOperation), while
//!     kernel memory and tile operations use their colocated wire records and revalidate omitted runtime window checks
//!     against the reconstructed input types.
//!   - Runtime device placements, portable operations outside the transport wire subset (e.g., guards, calls, custom
//!     calls, composites, and rematerialization), dynamically shaped arrays with explicit layouts, static dimensions
//!     exceeding [`MAX_DIMENSION_EXTENT`](ryft_core::MAX_DIMENSION_EXTENT), nested kernel calls, kernel extensions,
//!     and valid definitions that exceed the transport record, string, depth, or literal budgets fail with
//!     [`KernelSerializationError::Unsupported`].
//!
//! # Semantic Keys and Schema Versions
//!
//! [`KernelDefinition::semantic_key`] encodes a separate, one-way family of records with the same envelope. A key
//! reuses the wire record of every construct that has one, projects out diagnostic provenance, nominal variable names,
//! and grid axis names, ignores transport size budgets, and holds structural key records for nested kernel calls,
//! kernel extensions, custom calls, composites, and guards, which have no wire record. A key is serialized and
//! compared, and it is never decoded.
//!
//! Every [`KernelSource`] records [`KERNEL_SOURCE_VERSION`], which is independent of [`KERNEL_KEY_VERSION`].
//! Deserializing a [`KernelSource`] performs bounded structural decoding only, and [`KernelDefinition::from_source`]
//! rejects any schema version other than [`KERNEL_SOURCE_VERSION`] with [`KernelSerializationError::Schema`].

use std::fmt::{Debug, Formatter};

use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, SerializedProgram, deserialize_bounded_records,
};
use ryft_core::{
    Array, ArrayIrValue, Program, ProgramError, ProgramKey, SemanticKeyEncoder, SerializedDimensionVariable, TypeError,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::calls::{
    KernelCallOperation, KernelCallOperationKey, KernelDefinition, KernelError, SerializedKernelCallOperation,
};
use crate::operations::{KernelExtension, KernelOperation};

// TODO(eaplatanios): Review this module.

/// Errors admitting or reconstructing a portable serialized kernel.
///
/// Lower-level [`SerializationError`]s from `ryft-core` convert into the corresponding schema, unsupported feature,
/// invalid source, or [`ProgramError`] variants of this enum.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelSerializationError {
    #[error("unsupported kernel source schema version {version}")]
    Schema { version: u32 },

    #[error("kernel source serialization does not support {feature}")]
    Unsupported { feature: String },

    #[error("invalid serialized kernel source: {message}")]
    Invalid { message: String },

    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Kernel(#[from] KernelError),
}

impl From<SerializationError> for KernelSerializationError {
    #[inline]
    fn from(error: SerializationError) -> Self {
        match error {
            SerializationError::Unsupported { feature } => Self::Unsupported { feature },
            SerializationError::Invalid { message } => Self::Invalid { message },
            SerializationError::Program(error) => Self::Program(error),
            SerializationError::Type(error) => Self::Program(ProgramError::Type(error)),
        }
    }
}

/// Version of the encoding of a [`KernelSource`], which is independent of [`KERNEL_KEY_VERSION`]. The version stays at
/// 1 until the first release of `ryft-kernels`, and after that release every incompatible change to the produced
/// records increments it.
pub const KERNEL_SOURCE_VERSION: u32 = 1;

/// Version of the encoding of kernel semantic keys, which [`KernelDefinition::semantic_key`] writes in its header and
/// in its JSON key envelope. The version stays at 1 until the first release of `ryft-kernels`, and unreleased encoding
/// changes reuse it. After that release, every incompatible change to the encoded semantics increments it. This
/// version is independent of [`KERNEL_SOURCE_VERSION`] and of adapter artifact and executable persistence versions.
pub const KERNEL_KEY_VERSION: u32 = 1;

/// Versioned wire representation of one [`KernelDefinition`].
///
/// A source is produced by [`KernelDefinition::to_source`] and consumed by [`KernelDefinition::from_source`].
/// Deserializing a source performs only bounded structural decoding (i.e., checking record shapes and collection size
/// budgets), while [`KernelDefinition::from_source`] validates the schema version, resolves indices, reconstructs
/// programs, and reports a typed [`KernelSerializationError`] for every rejected source.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelSource {
    /// Schema version that the source was written with.
    version: u32,

    /// Canonical identity table of every nominal [`DimensionVariable`](ryft_core::DimensionVariable) in the source.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    variables: Vec<SerializedDimensionVariable>,

    /// Serialized kernel call metadata.
    call: SerializedKernelCallOperation,

    /// Serialized kernel body program.
    body: SerializedProgram<ArrayIrValue<Array>, KernelOperation>,
}

impl KernelSource {
    /// Returns the schema version that this [`KernelSource`] was written with.
    #[inline]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

impl Debug for KernelSource {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("KernelSource").field("version", &self.version).finish_non_exhaustive()
    }
}

impl KernelDefinition {
    /// Reconstructs and validates the definition described by a [`KernelSource`].
    ///
    /// Decoding checks the schema version first, then reconstructs every dimension identity, type, literal, and
    /// operation through its canonical constructor, and finally revalidates the region graph and the kernel boundary
    /// just as [`KernelDefinition::new`] does for an explicitly built definition. The [`Deserialize`] implementation
    /// of [`KernelDefinition`] deserializes a [`KernelSource`] and calls this function.
    ///
    /// # Errors
    ///
    /// Returns [`KernelSerializationError::Schema`] when the source has a different schema version,
    /// [`KernelSerializationError::Invalid`] when it is internally inconsistent (e.g., an index is out of bounds, an
    /// instruction output signature disagrees with type inference, or a literal exceeds its allocation budget),
    /// [`KernelSerializationError::Unsupported`] when it describes a payload outside the transport schema, and
    /// [`KernelSerializationError::Program`] or [`KernelSerializationError::Kernel`] when canonical reconstruction or
    /// kernel boundary validation fails.
    pub fn from_source(source: KernelSource) -> Result<Self, KernelSerializationError> {
        if source.version != KERNEL_SOURCE_VERSION {
            return Err(KernelSerializationError::Schema { version: source.version });
        }
        let decoder = SerializationDecoder::from_variables(source.variables)?;
        let call = KernelCallOperation::decode(source.call, &decoder)?;
        let body = Program::<ArrayIrValue<Array>, KernelOperation, _, _>::decode(source.body, &decoder)?;
        Ok(Self::new(call, body)?)
    }

    /// Encodes this definition as a versioned [`KernelSource`].
    ///
    /// The source preserves the call metadata, the exact body program, its shared region edges, literal data bits, and
    /// diagnostic provenance, and it records each nominal dimension identity once. The [`Serialize`] implementation of
    /// [`KernelDefinition`] serializes this source directly.
    ///
    /// # Errors
    ///
    /// Returns [`KernelSerializationError::Unsupported`] when the definition uses a feature outside the transport
    /// schema (e.g., an operation outside the portable subset, a dynamically shaped array with an explicit layout, a
    /// nested kernel call, or more records, string bytes, nesting depth, or literal bytes than the transport budgets
    /// admit), and [`KernelSerializationError::Program`] when canonical metadata such as literal addressing or
    /// reference access descriptors cannot be computed.
    pub fn to_source(&self) -> Result<KernelSource, KernelSerializationError> {
        let mut encoder = SerializationEncoder::new();
        let call = self.operation().encode(&mut encoder)?;
        let body = self.body().encode(&mut encoder)?;
        Ok(KernelSource { version: KERNEL_SOURCE_VERSION, variables: encoder.into_variables(), call, body })
    }
}

impl<Extension: KernelExtension> KernelDefinition<Extension> {
    /// Returns a versioned structural key of this definition, which identifies its semantics for caching.
    ///
    /// The key reuses the wire records of [`KernelDefinition::to_source`] for everything that has one, and it is
    /// written after the header `kernel key {KERNEL_KEY_VERSION}` and a line break as compact JSON. It is a one-way
    /// record that projects out what is not semantic. Nominal dimension names are dropped, and identities are numbered
    /// in order of occurrence, while bounds and repeated identity relationships remain significant. Grid axis names
    /// and instruction provenance are excluded. Typed literal arrays retain their exact logical bytes in both atom and
    /// operation payloads, including mapping programs, and floating-point metadata retains its IEEE bits. Adapter
    /// options, schedules, and invocation values do not belong to this key.
    ///
    /// This is an encoding of cache identity, not an executable roundtrip serialization format, and it covers
    /// definitions beyond the transport subset whose semantics do not depend on state that is local to the process or
    /// runtime. Features that [`KernelDefinition::to_source`] rejects are encoded through records used only for
    /// semantic keys. Nested kernel calls, calls, custom calls, attached and named composites, and guards are encoded
    /// structurally, and a registered extension provides its exact versioned payload through
    /// [`KernelExtension::semantic_key`]. Shardings keep their mesh axis names, which are semantic. Definitions whose
    /// identity is local to the process or runtime return an error instead of inheriting it from diagnostic
    /// formatting.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] when a mapping program or the body contains a reference constant, an extension without
    /// an exact semantic identity, a guard with discharged reference anchors, or an operation whose identity is local
    /// to the process or runtime (e.g., [`PlaceOperation`](ryft_core::PlaceOperation),
    /// [`RematerializeOperation`](ryft_core::RematerializeOperation),
    /// [`CompositeOperation`](ryft_core::CompositeOperation) calls with retained rules that are not named composites,
    /// and [`CompositeTransposeOperation`](ryft_core::CompositeTransposeOperation) carriers).
    pub fn semantic_key(&self) -> Result<String, TypeError> {
        let key = KernelKey::encode(self).map_err(|error| match error {
            SerializationError::Type(error) | SerializationError::Program(ProgramError::Type(error)) => error,
            error => TypeError::invalid(error.to_string()),
        })?;
        let key = serde_json::to_string(&key).map_err(|error| TypeError::invalid(error.to_string()))?;
        Ok(format!("kernel key {KERNEL_KEY_VERSION}\n{key}"))
    }
}

impl Serialize for KernelDefinition {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.to_source().map_err(serde::ser::Error::custom)?.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for KernelDefinition {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::from_source(KernelSource::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Semantic key of one [`KernelDefinition`]. It has the envelope of a [`KernelSource`] with key records in place of
/// wire records, so that one identity table spans the call record, every mapping program, and the body.
#[derive(Serialize)]
#[serde(bound(serialize = ""))]
struct KernelKey<Extension: KernelExtension> {
    /// Schema version of the semantic key envelope, which is [`KERNEL_KEY_VERSION`].
    version: u32,

    /// Canonical identity table of every nominal [`DimensionVariable`](ryft_core::DimensionVariable) in the key, which
    /// records bounds only.
    variables: Vec<SerializedDimensionVariable>,

    /// Semantic key record of the kernel call metadata.
    call: KernelCallOperationKey,

    /// Semantic key of the kernel body program.
    body: ProgramKey<ArrayIrValue<Array>, KernelOperation<Extension>>,
}

impl<Extension: KernelExtension> KernelKey<Extension> {
    /// Encodes the semantic key of `definition` using a single shared [`SemanticKeyEncoder`].
    fn encode(definition: &KernelDefinition<Extension>) -> Result<Self, SerializationError> {
        let mut encoder = SemanticKeyEncoder::new();
        let call = definition.operation().encode_key(&mut encoder)?;
        let body = definition.body().encode_semantic_key(&mut encoder)?;
        Ok(Self { version: KERNEL_KEY_VERSION, variables: encoder.into_variables(), call, body })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use ryft_core::programs::serialization::MAXIMUM_SERIALIZED_RECORDS;
    use ryft_core::{
        ADD_OPERATION_NAME, AddOperation, ArrayIrOperation, ArrayIrType, ArrayOperation, ArrayReferenceTransform,
        ArrayReferenceTransformIndex, ArrayType, BROADCAST_OPERATION_NAME, BroadcastOperation,
        COMPOSITE_OPERATION_NAME, COMPOSITE_TRANSPOSE_OPERATION_NAME, CompositeAttribute, CompositeJvpRule,
        CompositeKey, CompositeOperation, CompositeTransposeOperation, ConditionOperation, ConstantOperation, Context,
        CustomCallAttribute, CustomCallOperation, CustomRuleDefinition, CustomRuleRegistration, DataType, Dimension,
        DimensionBounds, DimensionMulOperation, DimensionType, DimensionValue, DimensionVariable,
        DynamicBroadcastOperation, EagerContext, EffectClass, FlatProgram, GUARD_OPERATION_NAME,
        GatherDimensionNumbers, GatherMode, GatherOperation, GuardOperation, Layout, LogicalMesh, MAX_DIMENSION_EXTENT,
        MeshAxis, MeshAxisType, NamedComposite, NothingSavable, Operation, Placeholder, PrintOperation, ProgramBuilder,
        Provenance, ProvenanceScope, REFERENCE_READ_OPERATION_NAME, REFERENCE_SWAP_OPERATION_NAME,
        REMATERIALIZE_OPERATION_NAME, ReduceOperation, ReductionKind, ReferenceAccessOperation, ReferenceRead,
        ReferenceReadOperation, ReferenceSwapOperation, ReferenceWrite, ReferenceWriteOperation,
        RematerializeOperation, ReshapeOperation, ResidualPolicyReference, SIN_OPERATION_NAME, ScatterDimensionNumbers,
        ScatterMode, ScatterOperation, ScatterReductionKind, Shape, Sharding, ShardingDimension, StridedLayout, Tile,
        TileDimension, TiledLayout, Tracer, TracingContext, Typed, UnreducedKind, ZeroOperation, bf16, f8e4m3fn, i4,
    };
    use ryft_macros::kernel;

    use crate::authoring::{MappingExpression, ParameterWindow, mapped_call, whole_array_parameter};
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelParameter};
    use crate::grids::{Grid, GridAxis, GridExecution};
    use crate::indexing::{TILE_LOAD_OPERATION_NAME, TileLoadOperation, TileStoreOperation};
    use crate::interpretation::DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
    use crate::mappings::{BlockMapping, BlockMappingError, BoundaryPolicy};
    use crate::memory::{
        AsyncCopyOperation, MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedStoreOperation,
        MaskedSwapOperation, ScratchOperation, WaitOperation, WindowMaskOperation,
    };
    use crate::operations::NoKernelExtension;
    use crate::operations::tests::TestExtension;
    use crate::validation::KernelParameterAccess;

    use super::*;

    /// Roundtrips a definition through the public `serde` contract and verifies its semantic key and bytes.
    fn roundtrip(definition: &KernelDefinition) -> KernelDefinition {
        let encoded = serde_json::to_vec(definition).unwrap();
        let decoded: KernelDefinition = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(serde_json::to_vec(&decoded).unwrap(), encoded);
        decoded
    }

    /// Constructs a write-only scalar kernel preserving the supplied literal bits.
    fn literal_definition(value: Array) -> KernelDefinition {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![whole_array_parameter(value.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context
                .bind(ArrayIrOperation::Array(ArrayOperation::Constant(ConstantOperation::new(value))), vec![], &[])?
                .remove(0);
            context.bind(ReferenceWriteOperation::new(), vec![], &[references[0].clone(), value])?;
            Ok(())
        })
        .unwrap()
    }

    /// Builds a read-only body whose single access carries `transform` and an optional dynamic scalar `binding`.
    fn viewed_read_definition(transform: ArrayReferenceTransform, binding: Option<i64>) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::I32, [2, 2]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let root = builder.add_input(call.body_input_types()[0].clone());
        let mut inputs = vec![root];
        if let Some(binding) = binding {
            inputs.push(builder.add_constant(ArrayIrValue::Array(Array::scalar(binding).unwrap())));
        }
        builder
            .add_instruction(ReferenceReadOperation::new().with_transforms(vec![transform]), vec![], inputs, None)
            .unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap()
    }

    /// Builds a kernel that reads the block of its single `parameter` whole.
    fn parameter_definition(parameter: KernelParameter) -> KernelDefinition {
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[0].context().bind(ReferenceReadOperation::new(), vec![], &[references[0].clone()])?;
            Ok(())
        })
        .unwrap()
    }

    /// Constant rank-0 mapping used by scalar semantic key fixtures.
    fn scalar_mapping() -> BlockMapping {
        let program: FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>> =
            ProgramBuilder::new().build(vec![], vec![], vec![]).unwrap();
        BlockMapping::new(program, vec![], BoundaryPolicy::InBounds).unwrap()
    }

    /// Copy body whose input and output references remain internal to a functional call.
    fn copy_definition() -> KernelDefinition {
        let scalar = |access| KernelParameter::new(ArrayType::scalar(DataType::I32), access, scalar_mapping()).unwrap();
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![scalar(KernelParameterAccess::ReadOnly), scalar(KernelParameterAccess::WriteOnly)],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_input(operation.parameters()[0].body_type());
        let output = builder.add_input(operation.parameters()[1].body_type());
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
        KernelDefinition::new(operation, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Empty scalar body with independently named mapping and grid identities for semantic key tests.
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

    /// Gathers one element of an `f32[2]` input at the start index held by an `i32[1, 1]` input with `operation`.
    fn gather_definition(operation: GatherOperation) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::F32, vec![2]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(
                    ArrayType::new_static(DataType::I32, vec![1, 1]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                whole_array_parameter(ArrayType::new_static(DataType::F32, vec![1]), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let input = references[0].read()?;
            let indices = references[1].read()?;
            let gathered = references[0].context().bind(
                ArrayIrOperation::Array(ArrayOperation::Gather(operation)),
                vec![],
                &[input, indices],
            )?;
            references[2].write(&gathered[0])
        })
        .unwrap()
    }

    #[test]
    fn test_kernel_serialization_error() {
        let schema = KernelSerializationError::Schema { version: 999 };
        assert_eq!(schema.to_string(), "unsupported kernel source schema version 999");
        assert_eq!(schema.clone(), schema);
        assert_eq!(format!("{schema:?}"), "Schema { version: 999 }");

        let unsupported =
            KernelSerializationError::from(SerializationError::unsupported(format!("`{SIN_OPERATION_NAME}`")));
        assert_eq!(
            unsupported.to_string(),
            format!("kernel source serialization does not support `{SIN_OPERATION_NAME}`"),
        );
        assert_ne!(schema, unsupported);

        let errors = HashMap::from([(schema.clone(), "schema mismatch")]);
        assert_eq!(errors.get(&schema), Some(&"schema mismatch"));
        assert_eq!(errors.get(&unsupported), None);

        assert_eq!(
            KernelSerializationError::from(SerializationError::invalid("entry region is out of bounds")).to_string(),
            "invalid serialized kernel source: entry region is out of bounds",
        );
        assert_eq!(
            KernelSerializationError::from(SerializationError::Type(TypeError::invalid("bad layout"))).to_string(),
            "bad layout",
        );
        assert_eq!(
            KernelSerializationError::Program(ProgramError::MalformedProgram("missing entry region".to_owned()))
                .to_string(),
            "encountered malformed program: missing entry region",
        );
        let kernel = KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 1, array_rank: 2 });
        assert_eq!(
            KernelSerializationError::from(kernel).to_string(),
            "block shape has rank 1 but the array has rank 2",
        );
    }

    #[test]
    fn test_kernel_source() {
        let definition = literal_definition(Array::scalar(-0.0f32).unwrap());
        let source = definition.to_source().unwrap();
        assert_eq!(source.clone(), source);
        assert_ne!(source, literal_definition(Array::scalar(1.0f32).unwrap()).to_source().unwrap());
        assert_eq!(format!("{source:?}"), format!("KernelSource {{ version: {KERNEL_SOURCE_VERSION}, .. }}"));
        let bytes = serde_json::to_vec(&source).unwrap();
        assert_eq!(bytes, serde_json::to_vec(&definition).unwrap());
        assert_eq!(serde_json::from_slice::<KernelSource>(&bytes).unwrap(), source);
    }

    #[test]
    fn test_kernel_source_version() {
        let source = literal_definition(Array::scalar(-0.0f32).unwrap()).to_source().unwrap();
        assert_eq!(source.version(), KERNEL_SOURCE_VERSION);
    }

    #[test]
    fn test_kernel_definition_from_source() {
        let definition = literal_definition(Array::scalar(-0.0f32).unwrap());
        let decoded = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
        assert_eq!(decoded.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(serde_json::to_vec(&decoded).unwrap(), serde_json::to_vec(&definition).unwrap());
    }

    #[test]
    fn test_kernel_definition_from_source_schema() {
        let definition = literal_definition(Array::scalar(1.0f32).unwrap());
        let mut wire = serde_json::to_value(definition).unwrap();
        wire["version"] = serde_json::json!(999);
        let source = serde_json::from_value::<KernelSource>(wire.clone()).unwrap();
        assert_eq!(source.version(), 999);
        assert_eq!(
            KernelDefinition::from_source(source).unwrap_err(),
            KernelSerializationError::Schema { version: 999 },
        );
        assert_eq!(
            serde_json::from_value::<KernelDefinition>(wire).unwrap_err().to_string(),
            "unsupported kernel source schema version 999",
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_indices() {
        let definition = literal_definition(Array::scalar(1.0f32).unwrap());
        let mut wire = serde_json::to_value(definition).unwrap();
        wire["body"]["entry"] = serde_json::json!(999);
        let source = serde_json::from_value::<KernelSource>(wire).unwrap();
        assert_eq!(
            KernelDefinition::from_source(source).unwrap_err(),
            KernelSerializationError::Invalid { message: "entry region is out of bounds".to_owned() },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_coordinate_identity() {
        let variable = DimensionVariable::new("programs", DimensionBounds::non_negative(Some(2)).unwrap());
        let grid = Grid::new(vec![GridAxis::new(Dimension::Dynamic(variable), GridExecution::Parallel)]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
        let mut wire = serde_json::to_value(definition).unwrap();
        wire["call"]["coordinates"][0] = serde_json::json!({ "Dynamic": 999 });
        let source = serde_json::from_value::<KernelSource>(wire).unwrap();
        assert_eq!(
            KernelDefinition::from_source(source).unwrap_err(),
            KernelSerializationError::Invalid { message: "dimension identity 999 is out of bounds".to_owned() },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_region_edge() {
        let definition = literal_definition(Array::scalar(1.0f32).unwrap());
        let mut wire = serde_json::to_value(definition).unwrap();
        wire["body"]["regions"][0]["instructions"][0]["regions"] = serde_json::json!([0]);
        let source = serde_json::from_value::<KernelSource>(wire).unwrap();
        assert_eq!(
            KernelDefinition::from_source(source).unwrap_err(),
            KernelSerializationError::Invalid {
                message: "region edge must reference an earlier arena entry".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_reference_binding_count() {
        let definition = viewed_read_definition(
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            Some(1),
        );
        let mut wire = serde_json::to_value(&definition).unwrap();
        wire["body"]["regions"][0]["instructions"][0]["inputs"] = serde_json::json!([0]);
        let source = serde_json::from_value::<KernelSource>(wire).unwrap();
        assert_eq!(
            KernelDefinition::from_source(source).unwrap_err(),
            KernelSerializationError::Invalid {
                message: format!(
                    "operation `{REFERENCE_READ_OPERATION_NAME}` reference transforms require 2 inputs but the \
                     instruction has 1",
                ),
            },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_reference_descriptor() {
        let definition = viewed_read_definition(
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) },
            None,
        );
        let mut wire = serde_json::to_value(&definition).unwrap();
        wire["body"]["regions"][0]["instructions"][0]["reference_transforms"][0]["input_index"] = serde_json::json!(1);
        let source = serde_json::from_value::<KernelSource>(wire).unwrap();
        assert_eq!(
            KernelDefinition::from_source(source).unwrap_err(),
            KernelSerializationError::Invalid {
                message: "reference transform descriptors do not match the operation's access inputs".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_instruction_outputs() {
        // Verify that a crafted `KernelSource` declaring 0 outputs on `reference_swap` returns a typed
        // `KernelSerializationError::Invalid` rather than panicking during boundary or reference analysis.
        let scalar = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::scalar(1.0f32)?))?;
            context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?;
            Ok(())
        })
        .unwrap();
        let mut swap_wire = serde_json::to_value(&definition).unwrap();
        swap_wire["body"]["regions"][0]["instructions"][0]["outputs"] = serde_json::json!([]);
        let swap_source = serde_json::from_value::<KernelSource>(swap_wire).unwrap();
        assert_eq!(
            KernelDefinition::from_source(swap_source).unwrap_err(),
            KernelSerializationError::Invalid {
                message: format!(
                    "operation `{REFERENCE_SWAP_OPERATION_NAME}` produces 1 outputs but the instruction declares 0",
                ),
            },
        );

        // Likewise, an ill-typed `add` over incompatible inputs or a mismatched output atom type must fail cleanly.
        let add_call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let add_definition: KernelDefinition = KernelDefinition::trace(add_call, |(references, _)| {
            let context = references[0].context();
            let input = context.bind(ReferenceReadOperation::new(), vec![], &[references[0].clone()])?.remove(0);
            let sum = context
                .bind(
                    ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                    vec![],
                    &[input.clone(), input],
                )?
                .remove(0);
            context.bind(ReferenceWriteOperation::new(), vec![], &[references[1].clone(), sum])?;
            Ok(())
        })
        .unwrap();
        let mut wrong_output_wire = serde_json::to_value(&add_definition).unwrap();
        wrong_output_wire["body"]["regions"][0]["atoms"][3]["Variable"]["Array"]["data_type"] =
            serde_json::json!("I32");
        let wrong_output_source = serde_json::from_value::<KernelSource>(wrong_output_wire).unwrap();
        assert_eq!(
            KernelDefinition::from_source(wrong_output_source).unwrap_err(),
            KernelSerializationError::Invalid {
                message: format!(
                    "operation `{ADD_OPERATION_NAME}` output 0 has type `f32[]` but the instruction output atom has \
                     type `i32[]`",
                ),
            },
        );

        let mut wrong_read_output_wire = serde_json::to_value(&add_definition).unwrap();
        wrong_read_output_wire["body"]["regions"][0]["atoms"][2]["Variable"]["Array"]["data_type"] =
            serde_json::json!("I32");
        let wrong_read_output_source = serde_json::from_value::<KernelSource>(wrong_read_output_wire).unwrap();
        assert_eq!(
            KernelDefinition::from_source(wrong_read_output_source).unwrap_err(),
            KernelSerializationError::Invalid {
                message: format!(
                    "operation `{REFERENCE_READ_OPERATION_NAME}` output 0 has type `f32[]` but the instruction output \
                     atom has type `i32[]`",
                ),
            },
        );

        let mut incompatible_inputs_wire = serde_json::to_value(&add_definition).unwrap();
        incompatible_inputs_wire["body"]["regions"][0]["atoms"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "Constant": {
                    "Array": {
                        "type": {
                            "data_type": "Boolean",
                            "shape": [],
                            "layout": null,
                            "memory": "Device",
                            "sharding": null
                        },
                        "bytes": "01"
                    }
                }
            }));
        incompatible_inputs_wire["body"]["regions"][0]["instructions"][1]["inputs"] = serde_json::json!([2, 4]);
        let incompatible_inputs_source = serde_json::from_value::<KernelSource>(incompatible_inputs_wire).unwrap();
        let expected_add_error = AddOperation::<ArrayType>::new()
            .infer_output_types(&[scalar, ArrayType::scalar(DataType::Boolean)], &[])
            .unwrap_err();
        assert_eq!(
            KernelDefinition::from_source(incompatible_inputs_source).unwrap_err(),
            KernelSerializationError::Program(ProgramError::Type(expected_add_error)),
        );
    }

    #[test]
    fn test_kernel_definition_from_source_key_records_and_sharded_roundtrip() {
        // `GatherOperation` and sharded body values roundtrip through `to_source`, forged sharded parameter types are
        // rejected by `KernelParameter::new`, and semantic keys, whose operation records are key records, are rejected
        // by `KernelSource` deserialization.
        let gather = GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0], vec![0]), vec![1]);
        let gather_sample = gather_definition(gather);
        roundtrip(&gather_sample);

        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1);
        let sharded_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(sharding.clone()).unwrap();
        let mut sharded_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let sharded_constant = sharded_body
            .add_constant(ArrayIrValue::Array(Array::from_elements(sharded_type.clone(), &[1.0f32, 2.0]).unwrap()));
        sharded_body
            .add_instruction(
                ArrayOperation::Add(AddOperation::new()),
                vec![],
                vec![sharded_constant, sharded_constant],
                None,
            )
            .unwrap();
        let sharded_body_definition = KernelDefinition::new(
            KernelCallOperation::new(Grid::empty(), vec![]).unwrap(),
            sharded_body.build(vec![], vec![], vec![]).unwrap(),
        )
        .unwrap();
        roundtrip(&sharded_body_definition);

        let mut forged_sharded_parameter = serde_json::to_value(&gather_sample).unwrap();
        forged_sharded_parameter["call"]["parameters"][0]["type"]["sharding"] =
            serde_json::to_value(&sharding).unwrap();
        assert_eq!(
            KernelDefinition::from_source(serde_json::from_value(forged_sharded_parameter).unwrap()).unwrap_err(),
            KernelSerializationError::Kernel(KernelError::Type(TypeError::invalid(format!(
                "kernel parameter type `{sharded_type}` has a sharding, but a kernel runs on one device and its call \
                 accepts placed inputs",
            )))),
        );

        let scalar = ArrayType::scalar(DataType::F32);
        let print_call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(scalar, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let print_definition: KernelDefinition = KernelDefinition::trace(print_call, |(references, _)| {
            let context = references[0].context();
            let input = context.bind(ReferenceReadOperation::new(), vec![], &[references[0].clone()])?.remove(0);
            let printed =
                context.bind(ArrayOperation::Print(PrintOperation::new("value")), vec![], &[input])?.remove(0);
            context.bind(ReferenceWriteOperation::new(), vec![], &[references[1].clone(), printed])?;
            Ok(())
        })
        .unwrap();
        let key_document = serde_json::to_string(&KernelKey::encode(&print_definition).unwrap()).unwrap();
        assert!(key_document.contains(r#"{"Portable":{"Array":{"Wire":{"Print":"#));
        let error = serde_json::from_str::<KernelSource>(&key_document).unwrap_err();
        assert!(error.to_string().contains("unknown variant `Wire`"));

        let mut extension_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
        extension_builder
            .add_instruction(
                KernelOperation::Extension(TestExtension::HiddenKey { key: 7, exact: true }),
                vec![],
                vec![],
                None,
            )
            .unwrap();
        let extension_definition = KernelDefinition::new(
            KernelCallOperation::new(Grid::empty(), vec![]).unwrap(),
            extension_builder.build(vec![], vec![], vec![]).unwrap(),
        )
        .unwrap();
        let extension_document = serde_json::to_string(&KernelKey::encode(&extension_definition).unwrap()).unwrap();
        let error = serde_json::from_str::<KernelSource>(&extension_document).unwrap_err();
        assert!(error.to_string().contains("unknown variant `Extension`"));
    }

    #[test]
    fn test_kernel_definition_from_source_tile_window_checks() {
        let definition = |refined: bool| {
            let matrix = ArrayType::new_static(DataType::F32, [2, 4]);
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    whole_array_parameter(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(matrix, KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap();
            let input_types = call.body_input_types();
            let row_slice = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
            let start = DimensionValue::constant(3).unwrap();
            let mut load = TileLoadOperation::new(vec![1], BoundaryPolicy::InBounds)
                .unwrap()
                .with_transforms(vec![row_slice.clone()]);
            let mut store =
                TileStoreOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap().with_transforms(vec![row_slice]);
            if refined {
                load = load
                    .with_input_types(&[
                        input_types[0].clone(),
                        ArrayIrType::Dimension(start.r#type().into_owned()),
                        ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
                    ])
                    .unwrap();
                store = store
                    .with_input_types(&[
                        input_types[1].clone(),
                        ArrayIrType::Dimension(start.r#type().into_owned()),
                        ArrayIrType::Array(ArrayType::new_static(DataType::F32, [1])),
                    ])
                    .unwrap();
            }
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let inputs = input_types.into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
            let start = builder.add_constant(ArrayIrValue::Dimension(start));
            let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
            let tile = builder.add_instruction(load, vec![], vec![inputs[0], start, other], None).unwrap()[0];
            builder.add_instruction(store, vec![], vec![inputs[1], start, tile], None).unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
        };
        let asserts =
            |definition: &KernelDefinition| definition.effects().classes().contains(EffectClass::OrderedAssertion);

        let (refined, conservative) = (definition(true), definition(false));
        assert!(!asserts(&refined));
        assert!(asserts(&conservative));
        assert_ne!(refined.semantic_key().unwrap(), conservative.semantic_key().unwrap());
        for candidate in [&refined, &conservative] {
            let restored = roundtrip(candidate);
            assert_eq!(asserts(&restored), asserts(candidate));
            assert_eq!(restored.body().to_string(), candidate.body().to_string());
        }

        // Tampering with the start constant so that the window exceeds the source fails type inference, which runs
        // after the transforms are reattached.
        let text = serde_json::to_string(&refined.to_source().unwrap()).unwrap();
        let invalid_load: serde_json::Value =
            serde_json::from_str(&text.replace(r#"{"extent":3}"#, r#"{"extent":4}"#)).unwrap();
        assert_eq!(
            KernelDefinition::from_source(serde_json::from_value(invalid_load).unwrap()).err(),
            Some(KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` was constructed without a runtime window check but these input types \
                 require one",
            ))))),
        );
    }

    #[test]
    fn test_kernel_definition_to_source() {
        let definition = literal_definition(Array::scalar(-0.0f32).unwrap());
        assert_eq!(
            serde_json::to_string_pretty(&definition.to_source().unwrap()).unwrap(),
            indoc! {r#"
            {
              "version": 1,
              "variables": [],
              "call": {
                "grid": [],
                "parameters": [
                  {
                    "type": {
                      "data_type": "F32",
                      "shape": [],
                      "layout": null,
                      "memory": "Device",
                      "sharding": null
                    },
                    "access": "WriteOnly",
                    "mapping": {
                      "regions": [
                        {
                          "atoms": [],
                          "inputs": [],
                          "outputs": [],
                          "instructions": []
                        }
                      ],
                      "entry": 0
                    },
                    "block_shape": [],
                    "boundary_policy": "InBounds"
                  }
                ],
                "coordinates": [],
                "prefetch": []
              },
              "body": {
                "regions": [
                  {
                    "atoms": [
                      {
                        "Variable": {
                          "Reference": {
                            "data_type": "F32",
                            "shape": [],
                            "layout": null,
                            "memory": "Device",
                            "sharding": null
                          }
                        }
                      },
                      {
                        "Variable": {
                          "Array": {
                            "data_type": "F32",
                            "shape": [],
                            "layout": null,
                            "memory": "Device",
                            "sharding": null
                          }
                        }
                      }
                    ],
                    "inputs": [
                      0
                    ],
                    "outputs": [],
                    "instructions": [
                      {
                        "operation": {
                          "Portable": {
                            "Array": {
                              "Constant": {
                                "type": {
                                  "data_type": "F32",
                                  "shape": [],
                                  "layout": null,
                                  "memory": "Device",
                                  "sharding": null
                                },
                                "bytes": "00000080"
                              }
                            }
                          }
                        },
                        "reference_transforms": [],
                        "inputs": [],
                        "outputs": [
                          1
                        ],
                        "regions": [],
                        "provenance": {
                          "nodes": [
                            "Unknown"
                          ],
                          "root": 0
                        }
                      },
                      {
                        "operation": {
                          "Portable": "ReferenceWrite"
                        },
                        "reference_transforms": [
                          {
                            "input_index": 0,
                            "transforms": []
                          }
                        ],
                        "inputs": [
                          0,
                          1
                        ],
                        "outputs": [],
                        "regions": [],
                        "provenance": {
                          "nodes": [
                            "Unknown"
                          ],
                          "root": 0
                        }
                      }
                    ]
                  }
                ],
                "entry": 0
              }
            }"#},
        );
    }

    #[test]
    fn test_kernel_definition_to_source_unsupported_operation() {
        let r#type = ArrayType::scalar(DataType::F32);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(r#type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let input = context.bind(ReferenceReadOperation::new(), vec![], &[references[0].clone()])?.remove(0);
            let guard = GuardOperation::new("value", vec![r#type.clone()]);
            let output =
                context.bind(ArrayIrOperation::Array(ArrayOperation::Guard(guard)), vec![], &[input])?.remove(0);
            context.bind(ReferenceWriteOperation::new(), vec![], &[references[1].clone(), output])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.to_source().unwrap_err(),
            KernelSerializationError::Unsupported { feature: format!("`{GUARD_OPERATION_NAME}`") },
        );
        assert_eq!(
            serde_json::to_vec(&definition).unwrap_err().to_string(),
            format!("kernel source serialization does not support `{GUARD_OPERATION_NAME}`"),
        );

        // Nested kernel calls use records specific to semantic keys and are rejected in transport mode. The outer body
        // writes the result of the nested call, which writes a constant.
        let output_call = || {
            KernelCallOperation::new(
                Grid::empty(),
                vec![whole_array_parameter(r#type.clone(), KernelParameterAccess::WriteOnly).unwrap()],
            )
            .unwrap()
        };
        let inner = KernelDefinition::<NoKernelExtension>::trace(output_call(), |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::scalar(1f32)?))?;
            context.bind(ReferenceWriteOperation::new(), vec![], &[references[0].clone(), value])?;
            Ok(())
        })
        .unwrap();
        let mut outer = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = outer.add_input(output_call().parameters()[0].body_type());
        let inner_body = outer.import_program(inner.body().clone());
        let value = outer
            .add_instruction(KernelOperation::Call(inner.operation().clone()), vec![inner_body], vec![], None)
            .unwrap()[0];
        outer.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
        let nested =
            KernelDefinition::new(output_call(), outer.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(
            nested.to_source().unwrap_err(),
            KernelSerializationError::Unsupported { feature: format!("nested `{KERNEL_CALL_OPERATION_NAME}`") },
        );
        assert!(nested.semantic_key().is_ok());
    }

    #[test]
    fn test_kernel_definition_to_source_invalid_array_types() {
        let read = |definition: &KernelDefinition, layout: Vec<isize>| {
            let mut source = serde_json::to_value(definition).unwrap();
            source["call"]["parameters"][0]["type"]["layout"] = serde_json::json!({ "Strided": { "strides": layout } });
            KernelDefinition::from_source(serde_json::from_value(source).unwrap()).map(|_| ())
        };
        let whole = |r#type: ArrayType| {
            parameter_definition(whole_array_parameter(r#type, KernelParameterAccess::ReadOnly).unwrap())
        };
        let body_zero = |r#type: ArrayType| {
            let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let operation = ArrayIrOperation::Array(ArrayOperation::Zero(ZeroOperation::new(r#type)));
            let zero = builder.add_instruction(operation, vec![], vec![], None).unwrap()[0];
            builder
                .add_instruction(ArrayOperation::Print(PrintOperation::new("zero")), vec![], vec![zero], None)
                .unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap()
        };

        let scalar = ArrayType::scalar(DataType::F32);
        let strided = scalar.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        let error = KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(
            "strided layout rank 1 does not match array rank 0",
        )));
        assert_eq!(body_zero(strided).to_source().map(|_| ()), Err(error.clone()));
        assert_eq!(read(&whole(scalar), vec![4]), Err(error));

        let vector = ArrayType::new_static(DataType::F32, [3]);
        let strided = vector.clone().with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX])));
        let error = KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(
            "physical storage span for array type `f32[3][layout=strided{9223372036854775807}]` cannot be represented",
        )));
        assert_eq!(body_zero(strided).to_source().map(|_| ()), Err(error.clone()));
        assert_eq!(read(&whole(vector), vec![isize::MAX]), Err(error));
    }

    #[test]
    fn test_kernel_definition_to_source_wide_static_dimensions() {
        let Some(wide) = MAX_DIMENSION_EXTENT.checked_add(1) else {
            return;
        };
        // Builds a body that prints a zero array whose first extent is `extent`, which keeps the zero live.
        let definition = |extent: usize, dynamic: bool| {
            let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap();
            let call = KernelCallOperation::new(grid, vec![]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let coordinate = builder.add_input(call.body_input_types().remove(0));
            let zero = if dynamic {
                let shape = Shape::new(vec![Dimension::Static(extent), call.coordinate_types()[0].dimension().clone()]);
                let operation = ArrayIrOperation::Zero(ZeroOperation::new(ArrayType::new(DataType::F32, shape)));
                builder.add_instruction(operation, vec![], vec![coordinate], None).unwrap()[0]
            } else {
                let r#type = ArrayType::new_static(DataType::F32, [extent, 0]);
                let operation = ArrayIrOperation::Array(ArrayOperation::Zero(ZeroOperation::new(r#type)));
                builder.add_instruction(operation, vec![], vec![], None).unwrap()[0]
            };
            builder
                .add_instruction(ArrayOperation::Print(PrintOperation::new("zero")), vec![], vec![zero], None)
                .unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap()
        };
        let error = KernelSerializationError::Unsupported {
            feature: format!("dimension extent {wide} exceeding backend width"),
        };
        assert_eq!(definition(wide, false).to_source().map(|_| ()), Err(error.clone()));
        assert_eq!(definition(wide, true).to_source().map(|_| ()), Err(error));

        let mut source = serde_json::to_value(definition(1, false)).unwrap();
        source["body"]["regions"][0]["instructions"][0]["operation"]["Portable"]["Array"]["Zero"]["shape"][0] =
            serde_json::json!({ "Static": wide });
        assert_eq!(
            KernelDefinition::from_source(serde_json::from_value(source).unwrap()).map(|_| ()),
            Err(KernelSerializationError::Invalid {
                message: format!("dimension extent {wide} exceeds backend width"),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_to_source_record_budget() {
        // Builds a body that prints a zero array of rank `rank`, which keeps the zero live.
        let definition = |rank: usize| {
            let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let r#type = ArrayType::new_static(DataType::F32, vec![1; rank]);
            let operation = ArrayIrOperation::Array(ArrayOperation::Zero(ZeroOperation::new(r#type)));
            let zero = builder.add_instruction(operation, vec![], vec![], None).unwrap()[0];
            builder
                .add_instruction(ArrayOperation::Print(PrintOperation::new("zero")), vec![], vec![zero], None)
                .unwrap();
            KernelDefinition::new(call, builder.build(vec![], Vec::<Placeholder>::new(), vec![]).unwrap()).unwrap()
        };
        let valid = definition(1_000);
        assert_eq!(
            KernelDefinition::from_source(valid.to_source().unwrap()).unwrap().semantic_key(),
            valid.semantic_key(),
        );
        assert_eq!(
            definition(MAXIMUM_SERIALIZED_RECORDS).to_source().map(|_| ()),
            Err(KernelSerializationError::Unsupported {
                feature: format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_semantic_key() {
        let first = dynamic_definition("first", 4, true);
        let renamed = dynamic_definition("second", 4, true);
        let independent = dynamic_definition("first", 4, false);
        let wider = dynamic_definition("first", 5, true);
        let key = first.semantic_key().unwrap();
        assert_eq!(key, first.clone().semantic_key().unwrap());
        assert_eq!(key, renamed.semantic_key().unwrap());
        assert_ne!(key, independent.semantic_key().unwrap());
        assert_ne!(key, wider.semantic_key().unwrap());
        assert!(!key.contains("first"));
        assert!(key.starts_with(&format!("kernel key {KERNEL_KEY_VERSION}\n")));
    }

    #[test]
    fn test_kernel_definition_semantic_key_preserves_constant_bits() {
        let [first, second] = [0x7fc0_0001, 0x7fc0_0002].map(|bits| {
            let operation = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::new(
                        ArrayType::scalar(DataType::F32),
                        KernelParameterAccess::WriteOnly,
                        scalar_mapping(),
                    )
                    .unwrap(),
                ],
            )
            .unwrap();
            KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _coordinates)| {
                let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(f32::from_bits(bits))?))?;
                references[0].write(&value)
            })
            .unwrap()
        });
        // Diagnostic floating-point rendering deliberately omits NaN payloads, but semantic identity must retain them.
        assert_eq!(first.body().to_string(), second.body().to_string());
        assert_ne!(first.semantic_key().unwrap(), second.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key_preserves_operation_constant_bits() {
        let definitions = [0x7fc0_0001, 0x7fc0_0002].map(|bits| {
            let mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let mapping =
                BlockMapping::new(mapping.build(vec![], vec![], vec![]).unwrap(), vec![], BoundaryPolicy::InBounds)
                    .unwrap();
            let operation = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::new(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly, mapping)
                        .unwrap(),
                ],
            )
            .unwrap();
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = body.add_input(operation.body_input_types()[0].clone());
            let value = body
                .add_instruction(
                    ArrayOperation::Constant(ConstantOperation::new(Array::scalar(f32::from_bits(bits)).unwrap())),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None).unwrap();
            KernelDefinition::new(operation, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap()
        });
        assert_eq!(definitions[0].body().to_string(), definitions[1].body().to_string());
        assert_eq!(definitions[0].operation().to_string(), definitions[1].operation().to_string());
        assert_ne!(definitions[0].semantic_key().unwrap(), definitions[1].semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key_gather_fill_bits() {
        // Two NaN fills that differ only in their payload bits produce distinct results on the fill path, so their
        // gathers must have distinct keys and must not reuse each other's cached results.
        let gather = || GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0], vec![0]), vec![1]);
        let fill = |bits: u32| {
            gather().with_mode(GatherMode::Fill { value: Some(Box::new(Array::scalar(f32::from_bits(bits)).unwrap())) })
        };
        let definitions = [0x7fc0_0001, 0x7fc0_0002].map(|bits| gather_definition(fill(bits)));
        let input = Array::vector(vec![1f32, 2f32]).unwrap();
        let out_of_bounds = Array::matrix(1, 1, vec![5i32]).unwrap();
        let gathered_bits = |definition: &KernelDefinition| {
            let outputs = definition.interpret(vec![input.clone(), out_of_bounds.clone()], 1).unwrap();
            outputs[0].elements::<f32>().unwrap()[0].to_bits()
        };
        assert_eq!(definitions.iter().map(gathered_bits).collect::<Vec<_>>(), vec![0x7fc0_0001, 0x7fc0_0002]);
        let keys = definitions.iter().map(|definition| definition.semantic_key().unwrap()).collect::<Vec<_>>();
        assert_ne!(keys[0], keys[1]);
        let mut cache = HashMap::new();
        cache.insert(keys[0].clone(), gathered_bits(&definitions[0]));
        assert_eq!(cache.get(&keys[1]), None);
        cache.insert(keys[1].clone(), gathered_bits(&definitions[1]));
        assert_eq!(cache.get(&keys[0]), Some(&0x7fc0_0001));
        assert_eq!(cache.get(&keys[1]), Some(&0x7fc0_0002));

        // A gather constructed twice has the same key, and every mode and promise has a distinct key.
        assert_eq!(gather_definition(fill(0x7fc0_0001)).semantic_key().unwrap(), keys[0]);
        let distinct = [
            gather(),
            gather().with_mode(GatherMode::Clip),
            gather().with_mode(GatherMode::Fill { value: None }),
            fill(0x7fc0_0001),
            fill(0x7fc0_0002),
            gather().with_indices_are_sorted(true),
            gather().with_unique_indices(true),
        ]
        .into_iter()
        .map(|operation| gather_definition(operation).semantic_key().unwrap())
        .collect::<HashSet<_>>();
        assert_eq!(distinct.len(), 7);
    }

    #[test]
    fn test_kernel_definition_semantic_key_scatter() {
        /// Scatters an `f32[2]` update into an `f32[4]` input at the start indices held by an `i32[2, 1]` input with
        /// `operation`.
        fn scatter_definition(operation: ScatterOperation) -> KernelDefinition {
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    whole_array_parameter(
                        ArrayType::new_static(DataType::F32, vec![4]),
                        KernelParameterAccess::ReadOnly,
                    )
                    .unwrap(),
                    whole_array_parameter(
                        ArrayType::new_static(DataType::I32, vec![2, 1]),
                        KernelParameterAccess::ReadOnly,
                    )
                    .unwrap(),
                    whole_array_parameter(
                        ArrayType::new_static(DataType::F32, vec![2]),
                        KernelParameterAccess::ReadOnly,
                    )
                    .unwrap(),
                    whole_array_parameter(
                        ArrayType::new_static(DataType::F32, vec![4]),
                        KernelParameterAccess::WriteOnly,
                    )
                    .unwrap(),
                ],
            )
            .unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let inputs = references[..3].iter().map(|reference| reference.read()).collect::<Result<Vec<_>, _>>()?;
                let scattered = references[0].context().bind(
                    ArrayIrOperation::Array(ArrayOperation::Scatter(operation)),
                    vec![],
                    &inputs,
                )?;
                references[3].write(&scattered[0])
            })
            .unwrap()
        }

        let scatter = |kind| ScatterOperation::new(ScatterDimensionNumbers::new(vec![], vec![0], vec![0]), kind);
        let input = Array::vector(vec![1f32, 2f32, 3f32, 4f32]).unwrap();
        let indices = Array::matrix(2, 1, vec![1i32, 5]).unwrap();
        let updates = Array::vector(vec![10f32, 20f32]).unwrap();

        // Each update semantics and bounds handling produces a distinct result and has a distinct key.
        let variants = [
            (scatter(ScatterReductionKind::Overwrite).with_mode(ScatterMode::Drop), vec![1f32, 10f32, 3f32, 4f32]),
            (scatter(ScatterReductionKind::Add).with_mode(ScatterMode::Drop), vec![1f32, 12f32, 3f32, 4f32]),
            (scatter(ScatterReductionKind::Add).with_mode(ScatterMode::Clip), vec![1f32, 12f32, 3f32, 24f32]),
        ];
        let mut keys = HashSet::new();
        for (operation, expected) in variants {
            let definition = scatter_definition(operation.clone());
            assert_eq!(
                definition.interpret(vec![input.clone(), indices.clone(), updates.clone()], 1),
                Ok(vec![Array::vector(expected).unwrap()]),
            );
            assert_eq!(scatter_definition(operation).semantic_key(), definition.semantic_key());
            keys.insert(definition.semantic_key().unwrap());
        }
        assert_eq!(keys.len(), 3);

        // Every reduction kind and promise has a distinct key.
        let distinct = [
            scatter(ScatterReductionKind::Overwrite),
            scatter(ScatterReductionKind::Add),
            scatter(ScatterReductionKind::Mul),
            scatter(ScatterReductionKind::Min),
            scatter(ScatterReductionKind::Max),
            scatter(ScatterReductionKind::Add).with_indices_are_sorted(true),
            scatter(ScatterReductionKind::Add).with_unique_indices(true),
        ]
        .into_iter()
        .map(|operation| scatter_definition(operation).semantic_key().unwrap())
        .collect::<HashSet<_>>();
        assert_eq!(distinct.len(), 7);
    }

    #[test]
    fn test_kernel_definition_semantic_key_shardings() {
        // Builds a kernel without parameters whose body reshapes an `f32[4]` constant that carries `sharding` and
        // prints the result, which keeps it live. Kernel parameters are physical, so a sharding can only appear on such
        // a body value.
        let definition = |sharding: Option<Sharding>| {
            let r#type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let shape = r#type.shape().clone();
            let value = builder.add_constant(ArrayIrValue::Array(Array::from_elements(r#type, &[0.0f32; 4]).unwrap()));
            let reshape = ArrayOperation::<Array>::Reshape(ReshapeOperation::new(shape.clone(), shape));
            let reshaped = builder.add_instruction(reshape, vec![], vec![value], None).unwrap()[0];
            let print = ArrayOperation::<Array>::Print(PrintOperation::new("reshaped"));
            builder.add_instruction(print, vec![], vec![reshaped], None).unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap()
        };
        let mesh = |name: &str, size: usize, r#type: MeshAxisType| {
            LogicalMesh::new(vec![MeshAxis::new(name, size, r#type).unwrap()]).unwrap()
        };
        let sharded = |name: &str, size: usize, r#type: MeshAxisType| {
            Sharding::new(mesh(name, size, r#type), vec![ShardingDimension::sharded([name])]).unwrap()
        };
        let replicated = |r#type: MeshAxisType| Sharding::replicated(mesh("x", 2, r#type), 1);

        // Separately constructed equal shardings share a key, which records the sharding structurally.
        let key = definition(Some(sharded("x", 2, MeshAxisType::Explicit))).semantic_key().unwrap();
        assert_eq!(definition(Some(sharded("x", 2, MeshAxisType::Explicit))).semantic_key().unwrap(), key);
        assert!(key.contains(r#""sharding":{"mesh":[{"name":"x","size":2,"type":"Explicit"}],"#));

        // Mesh axis names, sizes, and types, placements, and reduction state are all semantic.
        let distinct = [
            None,
            Some(sharded("x", 2, MeshAxisType::Explicit)),
            Some(sharded("y", 2, MeshAxisType::Explicit)),
            Some(sharded("x", 4, MeshAxisType::Explicit)),
            Some(sharded("x", 2, MeshAxisType::Manual)),
            Some(replicated(MeshAxisType::Explicit)),
            Some(Sharding::new(mesh("x", 2, MeshAxisType::Explicit), vec![ShardingDimension::Unconstrained]).unwrap()),
            Some(replicated(MeshAxisType::Explicit).with_unreduced_axes(["x"]).unwrap()),
            Some(
                replicated(MeshAxisType::Explicit)
                    .with_unreduced_axes(["x"])
                    .unwrap()
                    .with_unreduced_kind(UnreducedKind::Max)
                    .unwrap(),
            ),
            Some(replicated(MeshAxisType::Explicit).with_reduced_axes(["x"]).unwrap()),
            Some(replicated(MeshAxisType::Manual).with_varying_manual_axes(["x"]).unwrap()),
        ]
        .into_iter()
        .map(|sharding| definition(sharding).semantic_key().unwrap())
        .collect::<HashSet<_>>();
        assert_eq!(distinct.len(), 11);
    }

    #[test]
    fn test_kernel_definition_semantic_key_output_shardings() {
        // Builds a kernel without parameters whose body reduces an `f32[4, 2]` constant sharded along `x` over its
        // first axis with `operation` and prints the result, which keeps it live. Kernel parameters are physical, so
        // only a body value can be sharded.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let definition = |operation: ReduceOperation| {
            let sharding =
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated])
                    .unwrap();
            let input_type = ArrayType::new_static(DataType::F32, [4, 2]).with_sharding(sharding).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = Array::from_elements(input_type, &[0.0f32; 8]).unwrap();
            let input = builder.add_constant(ArrayIrValue::Array(input));
            let reduced = builder
                .add_instruction(ArrayOperation::<Array>::Reduce(operation), vec![], vec![input], None)
                .unwrap()[0];
            let print = ArrayOperation::<Array>::Print(PrintOperation::new("reduced"));
            builder.add_instruction(print, vec![], vec![reduced], None).unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap()
        };
        let reduce = || ReduceOperation::new(vec![0], ReductionKind::Sum);
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();

        // Separately constructed equal requests share a key.
        let key = definition(reduce().with_output_sharding(replicated.clone()).unwrap()).semantic_key().unwrap();
        assert_eq!(definition(reduce().with_output_sharding(replicated.clone()).unwrap()).semantic_key().unwrap(), key);
        assert!(key.contains(r#"{"Reduce":{"axes":[0],"kind":"Sum","output_sharding":"#));

        // The absence of a request and distinct requests have distinct keys.
        let distinct = [
            reduce(),
            reduce().with_output_sharding(replicated).unwrap(),
            reduce().with_output_sharding(unreduced).unwrap(),
        ]
        .into_iter()
        .map(|operation| definition(operation).semantic_key().unwrap())
        .collect::<HashSet<_>>();
        assert_eq!(distinct.len(), 3);
    }

    #[test]
    fn test_kernel_definition_semantic_key_preserves_custom_attribute_kinds_and_bits() {
        // Builds a kernel whose body applies a foreign call with one attribute. The call has no results, so it declares
        // a side effect, which keeps it in the body.
        let definition = |attribute| {
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            body.add_instruction(
                ArrayIrOperation::CustomCall(
                    CustomCallOperation::new("test.foreign", vec![])
                        .with_attribute("value", attribute)
                        .with_side_effect(),
                ),
                vec![],
                vec![],
                None,
            )
            .unwrap();
            KernelDefinition::new(
                KernelCallOperation::new(Grid::empty(), vec![]).unwrap(),
                body.build(vec![], vec![], vec![]).unwrap(),
            )
            .unwrap()
        };

        // Attributes of different kinds render differently (e.g., strings are quoted and narrow integers carry their
        // width), and their keys differ as well.
        for (attributes, renderings) in [
            (
                [CustomCallAttribute::String("true".to_owned()), CustomCallAttribute::Boolean(true)],
                ["value=\"true\"", "value=true"],
            ),
            ([CustomCallAttribute::String("1".to_owned()), CustomCallAttribute::I64(1)], ["value=\"1\"", "value=1"]),
            ([CustomCallAttribute::I32(1), CustomCallAttribute::I64(1)], ["value=1i32", "value=1"]),
            (
                [CustomCallAttribute::Bytes(vec![0, 255]), CustomCallAttribute::String("bytes [00, ff]".to_owned())],
                ["value=bytes [00, ff]", "value=\"bytes [00, ff]\""],
            ),
        ] {
            let definitions = attributes.map(definition);
            for (definition, rendering) in definitions.iter().zip(renderings) {
                assert_eq!(
                    definition.body().to_string(),
                    formatdoc! {"
                        lambda  .
                        let () = custom_call [target=test.foreign, {rendering}, has_side_effect=true]
                        in ()"},
                );
            }
            assert_ne!(definitions[0].semantic_key().unwrap(), definitions[1].semantic_key().unwrap());
        }

        // Floating-point attributes that differ only in their NaN payload render identically, but the key preserves
        // their bits.
        for attributes in [
            [
                CustomCallAttribute::F64(f64::from_bits(0x7ff8_0000_0000_0001)),
                CustomCallAttribute::F64(f64::from_bits(0x7ff8_0000_0000_0002)),
            ],
            [
                CustomCallAttribute::F32(f32::from_bits(0x7fc0_0001)),
                CustomCallAttribute::F32(f32::from_bits(0x7fc0_0002)),
            ],
        ] {
            let definitions = attributes.map(definition);
            assert_eq!(definitions[0].body().to_string(), definitions[1].body().to_string());
            assert_ne!(definitions[0].semantic_key().unwrap(), definitions[1].semantic_key().unwrap());
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_exact_extension_payload() {
        let keys = [0, 1, 256, u32::MAX].map(|payload| {
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            let extension = TestExtension::HiddenKey { key: payload, exact: true };
            body.add_instruction(KernelOperation::Extension(extension), vec![], vec![], None).unwrap();
            let definition = KernelDefinition::new(
                KernelCallOperation::new(Grid::empty(), vec![]).unwrap(),
                body.build(vec![], vec![], vec![]).unwrap(),
            )
            .unwrap();
            let key = definition.semantic_key().unwrap();
            assert_eq!(key, definition.clone().semantic_key().unwrap());
            key
        });
        for (position, key) in keys.iter().enumerate() {
            for other in &keys[position + 1..] {
                assert_ne!(key, other);
            }
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_extension_dimension_identities() {
        // Builds a kernel over a grid with two dynamic extents of equal bounds, named `names`, whose body holds an
        // extension that carries the extent identity of grid axis `selected` in its payload.
        let key = |names: [&str; 2], selected: usize| {
            let bounds = DimensionBounds::non_negative(Some(8)).unwrap();
            let extents = names.map(|name| DimensionVariable::new(name, bounds));
            let grid = Grid::new(
                extents
                    .iter()
                    .map(|extent| GridAxis::new(Dimension::Dynamic(extent.clone()), GridExecution::Parallel))
                    .collect(),
            )
            .unwrap();
            let operation = KernelCallOperation::new(grid, vec![]).unwrap();
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            for r#type in operation.body_input_types() {
                body.add_input(r#type);
            }
            let extension = TestExtension::Dimension(extents[selected].clone());
            body.add_instruction(KernelOperation::Extension(extension), vec![], vec![], None).unwrap();
            let definition =
                KernelDefinition::new(operation, body.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
            definition.semantic_key().unwrap()
        };

        // Independently constructed definitions that differ only in the names of their identities share a key.
        assert_eq!(key(["rows", "columns"], 0), key(["height", "width"], 0));
        assert_eq!(key(["rows", "columns"], 1), key(["height", "width"], 1));

        // Selecting the other of two distinct identities with equal names and bounds changes the key.
        assert_ne!(key(["extent", "extent"], 0), key(["extent", "extent"], 1));
        assert_ne!(key(["rows", "columns"], 0), key(["rows", "columns"], 1));
    }

    #[test]
    fn test_kernel_definition_semantic_key_extension_payload_identities() {
        // Builds a kernel whose body holds two extensions that carry identities named `names` only in their payloads,
        // which are one shared identity when `shared` is set and two independent identities otherwise.
        let key = |names: [&str; 2], shared: bool| {
            let bounds = DimensionBounds::non_negative(Some(8)).unwrap();
            let first = DimensionVariable::new(names[0], bounds);
            let second = if shared { first.clone() } else { DimensionVariable::new(names[1], bounds) };
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            for variable in [first, second] {
                let extension = KernelOperation::Extension(TestExtension::Dimension(variable));
                builder.add_instruction(extension, vec![], vec![], None).unwrap();
            }
            let body = builder.build(vec![], vec![], vec![]).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
            KernelDefinition::new(call, body).unwrap().semantic_key().unwrap()
        };

        // Extensions that refer to one identity differ from extensions over independent identities with equal names.
        assert_ne!(key(["extent", "extent"], true), key(["extent", "extent"], false));

        // Extensions that differ only in the names of their identities share a key.
        assert_eq!(key(["extent", "extent"], true), key(["rows", "columns"], true));
        assert_eq!(key(["extent", "extent"], false), key(["rows", "columns"], false));
    }

    #[test]
    fn test_kernel_definition_semantic_key_rejects_extension_without_exact_identity() {
        for payload in [1, 2] {
            let extension = TestExtension::HiddenKey { key: payload, exact: false };
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            body.add_instruction(KernelOperation::Extension(extension), vec![], vec![], None).unwrap();
            let definition = KernelDefinition::new(
                KernelCallOperation::new(Grid::empty(), vec![]).unwrap(),
                body.build(vec![], vec![], vec![]).unwrap(),
            )
            .unwrap();
            assert_eq!(
                definition.semantic_key(),
                Err(TypeError::invalid(
                    "kernel extension `hidden_key_extension` has no exact semantic identity contract",
                )),
            );
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_composites() {
        // Builds a kernel whose body applies `operation` to one scalar constant, with `region_count` attached regions
        // that are each the scalar identity, and writes its result to the only parameter.
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::F32).into();
        let definition = |operation: ArrayIrOperation<Array>, region_count: usize| {
            let mut identity = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = identity.add_input(scalar_type.clone());
            let identity = identity
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![input],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap();
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = body.add_input(call.parameters()[0].body_type());
            let regions = (0..region_count).map(|_| body.import_program(identity.clone())).collect::<Vec<_>>();
            let input = body.add_constant(ArrayIrValue::Array(Array::scalar(1f32).unwrap()));
            let result =
                body.add_instruction(KernelOperation::Portable(operation), regions, vec![input], None).unwrap()[0];
            body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, result], None).unwrap();
            KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap()
        };

        // A call with attached rules is encoded structurally, because its rules are regions of the body.
        let attached = || CompositeOperation::from_rule_regions(CompositeJvpRule::Absent, false);
        assert_eq!(
            definition(ArrayIrOperation::Composite(attached()), 1).semantic_key().unwrap(),
            definition(ArrayIrOperation::Composite(attached()), 1).semantic_key().unwrap(),
        );

        // Calls and carriers with retained rules have no encoding, whether their rules are registered in this family or
        // lifted from the array member family, because the identity of their rules is local to the process.
        let retained = |name: &str| {
            Err(TypeError::invalid(format!(
                "`{name}` operations with retained rules have no semantic key encoding, because the identity of their \
                 rules is local to the process",
            )))
        };
        let rules = CustomRuleRegistration::new(
            CustomRuleDefinition::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new("retained"),
        );
        assert_eq!(
            definition(ArrayIrOperation::Composite(CompositeOperation::new(rules.reference())), 1).semantic_key(),
            retained(COMPOSITE_OPERATION_NAME),
        );
        let member_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<Array, ArrayOperation<Array>>::new("member"));
        assert_eq!(
            definition(
                ArrayIrOperation::from(ArrayOperation::Composite(CompositeOperation::new(member_rules.reference()))),
                1,
            )
            .semantic_key(),
            retained(COMPOSITE_OPERATION_NAME),
        );
        let carrier = CompositeTransposeOperation::new(
            rules.reference(),
            0,
            vec![scalar_type.clone()],
            vec![scalar_type.clone()],
        );
        assert_eq!(
            definition(ArrayIrOperation::CompositeTranspose(carrier), 0).semantic_key(),
            retained(COMPOSITE_TRANSPOSE_OPERATION_NAME),
        );

        // Calls of named composites are encoded by their keys, so separately registered definitions with equal keys
        // encode equally, in either family.
        let named = |attribute: CompositeAttribute| {
            let key = CompositeKey::new("ryft.tests.kernel_named", 1).with_attribute("attribute", attribute);
            CustomRuleRegistration::new(
                CustomRuleDefinition::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new("named")
                    .with_named_composite(NamedComposite::new(
                        key,
                        |types: &[ArrayIrType]| Ok(types.to_vec()),
                        |inputs: &[Tracer<TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>]| {
                            Ok(inputs.to_vec())
                        },
                    )),
            )
        };
        let named_key = |rules: &CustomRuleRegistration<ArrayIrValue<Array>, ArrayIrOperation<Array>>| {
            definition(ArrayIrOperation::Composite(CompositeOperation::new(rules.reference())), 1).semantic_key()
        };
        let (first, second, other) = (named(true.into()), named(true.into()), named(false.into()));
        assert_ne!(first.definition().id(), second.definition().id());
        assert_eq!(named_key(&first).unwrap(), named_key(&second).unwrap());
        assert_ne!(named_key(&first).unwrap(), named_key(&other).unwrap());

        // Semantic descriptors preserve scalar kinds, optional structure, and float bits at every nesting level.
        for [left, right] in [
            [CompositeAttribute::Float(0.0), CompositeAttribute::Float(-0.0)],
            [
                CompositeAttribute::Float(f64::from_bits(0x7ff8_0000_0000_0001)),
                CompositeAttribute::Float(f64::from_bits(0x7ff8_0000_0000_0002)),
            ],
            [
                CompositeAttribute::from(Some((f64::from_bits(0x7ff8_0000_0000_0001), u64::MAX))),
                CompositeAttribute::from(Some((f64::from_bits(0x7ff8_0000_0000_0002), u64::MAX))),
            ],
            [CompositeAttribute::Integer(1), CompositeAttribute::Float(1.0)],
            [CompositeAttribute::from(None::<u64>), CompositeAttribute::from(Some(None::<u64>))],
            [CompositeAttribute::from(vec![1, 2]), CompositeAttribute::from(vec![2, 1])],
        ] {
            let (first, repeated, other) = (named(left.clone()), named(left), named(right));
            assert_eq!(named_key(&first).unwrap(), named_key(&repeated).unwrap());
            assert_ne!(named_key(&first).unwrap(), named_key(&other).unwrap());
        }

        let named_member = || {
            CustomRuleRegistration::new(
                CustomRuleDefinition::<Array, ArrayOperation<Array>>::new("member").with_named_composite(
                    NamedComposite::new(
                        CompositeKey::new("ryft.tests.kernel_named_member", 1),
                        |types: &[ArrayType]| Ok(types.to_vec()),
                        |inputs: &[Tracer<TracingContext<Array, ArrayOperation<Array>>>]| Ok(inputs.to_vec()),
                    ),
                ),
            )
        };
        let named_member_key = |rules: &CustomRuleRegistration<Array, ArrayOperation<Array>>| {
            definition(ArrayIrOperation::from(ArrayOperation::Composite(CompositeOperation::new(rules.reference()))), 1)
                .semantic_key()
        };
        let (first, second) = (named_member(), named_member());
        assert_ne!(first.definition().id(), second.definition().id());
        assert_eq!(named_member_key(&first).unwrap(), named_member_key(&second).unwrap());

        // A carrier with an attached backward rule is an unresolved reverse mode obligation, so it has no encoding
        // either.
        let carrier =
            CompositeTransposeOperation::from_backward_region(0, vec![scalar_type.clone()], vec![scalar_type.clone()]);
        assert_eq!(
            definition(ArrayIrOperation::CompositeTranspose(carrier), 1).semantic_key(),
            Err(TypeError::invalid(format!(
                "`{COMPOSITE_TRANSPOSE_OPERATION_NAME}` operations have no semantic key encoding",
            ))),
        );
    }

    #[test]
    fn test_kernel_definition_semantic_key_rejects_rematerialize() {
        // Builds a kernel whose body applies `operation` to one scalar constant through an attached scalar identity and
        // writes its result to the only parameter.
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::F32).into();
        let definition = |operation: ArrayIrOperation<Array>| {
            let mut identity = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = identity.add_input(scalar_type.clone());
            let identity = identity
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![input],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap();
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = body.add_input(call.parameters()[0].body_type());
            let region = body.import_program(identity);
            let input = body.add_constant(ArrayIrValue::Array(Array::scalar(1f32).unwrap()));
            let result =
                body.add_instruction(KernelOperation::Portable(operation), vec![region], vec![input], None).unwrap()[0];
            body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, result], None).unwrap();
            KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap()
        };

        // Each registration mints a new policy identity that is local to the process, so calls in either family have
        // no encoding.
        let expected = Err(TypeError::invalid(format!(
            "`{REMATERIALIZE_OPERATION_NAME}` operations have no semantic key encoding, because the identity of their \
             residual policies is local to the process",
        )));
        let array_operation = ArrayIrOperation::from(ArrayOperation::Rematerialize(RematerializeOperation::new(
            ResidualPolicyReference::new(NothingSavable),
        )));
        assert_eq!(definition(array_operation).semantic_key(), expected);
        let array_ir_operation =
            ArrayIrOperation::Rematerialize(RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable)));
        assert_eq!(definition(array_ir_operation).semantic_key(), expected);
    }

    #[test]
    fn test_kernel_definition_semantic_key_ignores_grid_axis_names() {
        let key = |axis: GridAxis| {
            let operation = KernelCallOperation::new(Grid::new(vec![axis]).unwrap(), vec![]).unwrap();
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            for r#type in operation.body_input_types() {
                body.add_input(r#type);
            }
            let definition =
                KernelDefinition::new(operation, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
            definition.semantic_key().unwrap()
        };
        let unnamed = GridAxis::new(Dimension::Static(2), GridExecution::Parallel);
        let named = key(unnamed.clone().with_name("rows").unwrap());
        assert_eq!(named, key(unnamed.clone()));
        assert_eq!(named, key(unnamed.with_name("columns").unwrap()));
        assert_ne!(named, key(GridAxis::new(Dimension::Static(2), GridExecution::Sequential)));
        assert_ne!(named, key(GridAxis::new(Dimension::Static(3), GridExecution::Parallel)));
    }

    #[test]
    fn test_kernel_definition_semantic_key_ignores_dimension_names() {
        // A dimension arithmetic operation caches the name of its output, which is derived from the names of its
        // inputs and survives identity renaming, so the key must not depend on how a mapping names its coordinate.
        let key = |name: &str| {
            let coordinate_type = DimensionType::new(name, DimensionBounds::non_negative(Some(2)).unwrap());
            let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let coordinate = mapping.add_input(ArrayIrType::Dimension(coordinate_type.clone()));
            let size = DimensionValue::constant(1).unwrap();
            let multiplication = DimensionMulOperation::new(&coordinate_type, size.r#type().as_ref()).unwrap();
            let size = mapping.add_constant(ArrayIrValue::Dimension(size));
            let start = mapping
                .add_instruction(ArrayIrOperation::from(multiplication), vec![], vec![coordinate, size], None)
                .unwrap()[0];
            let mapping = BlockMapping::new(
                mapping.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
                vec![1],
                BoundaryPolicy::InBounds,
            )
            .unwrap();
            let r#type = ArrayType::new_static(DataType::F32, [2]);
            let parameter = KernelParameter::new(r#type, KernelParameterAccess::WriteOnly, mapping).unwrap();
            let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap();
            let operation = KernelCallOperation::new(grid, vec![parameter]).unwrap();
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = body.add_input(operation.body_input_types()[0].clone());
            body.add_input(operation.body_input_types()[1].clone());
            let value = Array::from_elements(ArrayType::new_static(DataType::F32, [1]), &[1.5f32]).unwrap();
            let value = body.add_constant(ArrayIrValue::Array(value));
            body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None).unwrap();
            let definition =
                KernelDefinition::new(operation, body.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
            definition.semantic_key().unwrap()
        };
        assert_eq!(key("row"), key("column"));
    }

    #[test]
    fn test_kernel_definition_semantic_key_ignores_provenance() {
        let operation = copy_definition().operation().clone();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_input(operation.parameters()[0].body_type());
        let output = builder.add_input(operation.parameters()[1].body_type());
        let provenance = Provenance::scope(ProvenanceScope::new("copy"), Provenance::unknown());
        let value = builder
            .add_instruction(ReferenceReadOperation::new(), vec![], vec![input], Some(provenance.clone()))
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], Some(provenance))
            .unwrap();
        let definition =
            KernelDefinition::new(operation, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        assert_ne!(
            definition.body().entry_region().instructions()[0].provenance(),
            copy_definition().body().entry_region().instructions()[0].provenance(),
        );
        assert_eq!(definition.semantic_key().unwrap(), copy_definition().semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key_matches_source_roundtrip() {
        /// Reads an array window at a prefetched offset and publishes the prefetched scalar through a singleton
        /// output.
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
            KernelDefinition::trace_with_prefetch(operation, |(references, _coordinates, values)| {
                references[1].write(&values[0])
            })
            .unwrap()
        }

        // Decoding creates fresh nominal identities that keep their names, and the key matches either way.
        for definition in [
            copy_definition(),
            dynamic_definition("first", 4, true),
            dynamic_definition("first", 4, false),
            dynamic_definition("first", 4, true).specialize_grid(&[2, 2]).unwrap(),
            prefetch_definition(),
            prefetch_definition().specialize_prefetch(&[Array::scalar(2i32).unwrap()]).unwrap(),
        ] {
            let decoded = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
            assert_eq!(decoded.semantic_key().unwrap(), definition.semantic_key().unwrap());
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_unsupported_source_features() {
        // Builds a scalar copy kernel that guards its value at `boundary` on the way.
        let definition = |boundary: &str| {
            let operation = copy_definition().operation().clone();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_input(operation.parameters()[0].body_type());
            let output = builder.add_input(operation.parameters()[1].body_type());
            let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
            let guard = GuardOperation::new(boundary, vec![ArrayType::scalar(DataType::I32)]);
            let value = builder.add_instruction(ArrayOperation::Guard(guard), vec![], vec![value], None).unwrap()[0];
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
            KernelDefinition::new(operation, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
        };

        // The transport schema rejects the guard, but the key still encodes it exactly.
        let error = definition("first").to_source().err().unwrap();
        assert_eq!(error, KernelSerializationError::Unsupported { feature: format!("`{GUARD_OPERATION_NAME}`") });
        assert_eq!(error.to_string(), format!("kernel source serialization does not support `{GUARD_OPERATION_NAME}`"));
        assert_eq!(definition("first").semantic_key().unwrap(), definition("first").semantic_key().unwrap());
        assert_ne!(definition("first").semantic_key().unwrap(), definition("second").semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key_format() {
        let coordinate_type = DimensionType::new("row", DimensionBounds::non_negative(Some(2)).unwrap());
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = mapping.add_input(ArrayIrType::Dimension(coordinate_type.clone()));
        let size = DimensionValue::constant(1).unwrap();
        let multiplication = DimensionMulOperation::new(&coordinate_type, size.r#type().as_ref()).unwrap();
        let size = mapping.add_constant(ArrayIrValue::Dimension(size));
        let start = mapping
            .add_instruction(ArrayIrOperation::from(multiplication), vec![], vec![coordinate, size], None)
            .unwrap()[0];
        let parameter = KernelParameter::new(
            ArrayType::new_static(DataType::F32, [2]),
            KernelParameterAccess::WriteOnly,
            BlockMapping::new(
                mapping.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
                vec![1],
                BoundaryPolicy::InBounds,
            )
            .unwrap(),
        )
        .unwrap();
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap();
        let operation = KernelCallOperation::new(grid, vec![parameter]).unwrap();
        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = body.add_input(operation.body_input_types()[0].clone());
        body.add_input(operation.body_input_types()[1].clone());
        let value = Array::from_elements(ArrayType::new_static(DataType::F32, [1]), &[1.5f32]).unwrap();
        let value = body.add_constant(ArrayIrValue::Array(value));
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None).unwrap();
        let definition =
            KernelDefinition::new(operation, body.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();

        // After the first release of `ryft-kernels`, a deliberate change to this string requires a `KERNEL_KEY_VERSION`
        // bump.
        assert_eq!(
            definition.semantic_key().unwrap(),
            concat!(
                "kernel key 1\n",
                r#"{"version":1,"variables":[{"name":"","lower":0,"upper":2},{"name":"","lower":0,"upper":2},"#,
                r#"{"name":"","lower":0,"upper":2}],"call":{"grid":[{"extent":{"Static":2},"name":null,"#,
                r#""execution":"Parallel"}],"parameters":[{"type":{"data_type":"F32","shape":[{"Static":2}],"#,
                r#""layout":null,"memory":"Device","sharding":null},"access":"WriteOnly","#,
                r#""mapping":{"regions":[{"atoms":[{"Variable":{"Dimension":{"Dynamic":0}}},"#,
                r#"{"Constant":{"Dimension":{"extent":1}}},{"Variable":{"Dimension":{"Dynamic":1}}}],"inputs":[0],"#,
                r#""outputs":[2],"instructions":[{"operation":{"Dimension":{"Wire":{"Mul":{"left":{"Dynamic":0},"#,
                r#""right":{"Static":1}}}}},"reference_transforms":[],"inputs":[0,1],"outputs":[2],"regions":[],"#,
                r#""provenance":{"nodes":["Unknown"],"root":0}}]}],"entry":0},"block_shape":[1],"#,
                r#""boundary_policy":"InBounds"}],"coordinates":[{"Dynamic":2}],"prefetch":[]},"#,
                r#""body":{"regions":[{"atoms":[{"Variable":{"Reference":{"data_type":"F32","shape":[{"Static":1}],"#,
                r#""layout":null,"memory":"Device","sharding":null}}},{"Variable":{"Dimension":{"Dynamic":2}}},"#,
                r#"{"Constant":{"Array":{"type":{"data_type":"F32","shape":[{"Static":1}],"layout":null,"#,
                r#""memory":"Device","sharding":null},"bytes":"0000c03f"}}}],"inputs":[0,1],"outputs":[],"#,
                r#""instructions":[{"operation":{"Portable":{"Wire":"ReferenceWrite"}},"reference_transforms":[{"#,
                r#""input_index":0,"transforms":[]}],"inputs":[0,2],"outputs":[],"regions":[],"#,
                r#""provenance":{"nodes":["Unknown"],"root":0}}]}],"entry":0}}"#,
            ),
        );
    }

    #[test]
    fn test_kernel_definition_semantic_key_reference_transforms() {
        let mut keys = Vec::new();
        for index in [0, 1] {
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    whole_array_parameter(ArrayType::new_static(DataType::I32, [2]), KernelParameterAccess::ReadOnly)
                        .unwrap(),
                ],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_input(call.body_input_types()[0].clone());
            builder
                .add_instruction(
                    ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                        axis: 0,
                        index: ArrayReferenceTransformIndex::Static(index),
                    }]),
                    vec![],
                    vec![input],
                    None,
                )
                .unwrap();
            let definition =
                KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
            keys.push(definition.semantic_key().unwrap());
        }
        assert_ne!(keys[0], keys[1]);
    }

    #[test]
    fn test_kernel_definition_semantic_key_window_mask() {
        // A body that stores under the validity mask of its output differs from one that stores under a constant mask.
        let mut keys = Vec::new();
        for window_mask in [false, true] {
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    whole_array_parameter(ArrayType::new_static(DataType::I32, [2]), KernelParameterAccess::WriteOnly)
                        .unwrap(),
                ],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(call.body_input_types()[0].clone());
            let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![5i32, 7]).unwrap()));
            let mask = if window_mask {
                builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0]
            } else {
                builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true, true]).unwrap()))
            };
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
            let definition =
                KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
            keys.push(definition.semantic_key().unwrap());
        }
        assert_ne!(keys[0], keys[1]);
        assert!(keys[1].contains(r#"{"operation":{"Wire":{"WindowMask":{"transforms":[]}}},"#));
    }

    #[test]
    fn test_kernel_definition_semantic_key_guard_identities() {
        // Builds a kernel over a 2×2 grid whose body guards its two coordinates with declared dimensions named
        // `names`, which are one shared identity when `shared` is set and two independent identities otherwise.
        let key = |names: [&str; 2], shared: bool| {
            let bounds = DimensionBounds::unbounded();
            let first = DimensionType::new(names[0], bounds);
            let second = if shared { first.clone() } else { DimensionType::new(names[1], bounds) };
            let declared_types = vec![ArrayIrType::Dimension(first), ArrayIrType::Dimension(second)];
            let guard = GuardOperation::new("coordinates", declared_types);
            let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel); 2]).unwrap();
            let call = KernelCallOperation::new(grid, vec![]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect();
            builder.add_instruction(ArrayIrOperation::Guard(guard), vec![], inputs, None).unwrap();
            let body = builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
            KernelDefinition::new(call, body).unwrap().semantic_key().unwrap()
        };

        // A guard that requires equal coordinates differs from one over independent identities with equal names.
        assert_ne!(key(["extent", "extent"], true), key(["extent", "extent"], false));

        // Guards that differ only in the names of their identities share a key.
        assert_eq!(key(["extent", "extent"], true), key(["rows", "columns"], true));
        assert_eq!(key(["extent", "extent"], false), key(["rows", "columns"], false));

        // The guards of the array member family number their identities in the same way.
        let key = |names: [&str; 2], shared: bool| {
            let bounds = DimensionBounds::unbounded();
            let first = DimensionVariable::new(names[0], bounds);
            let second = if shared { first.clone() } else { DimensionVariable::new(names[1], bounds) };
            let declared_types = [first, second]
                .map(|variable| ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(variable)])));
            let guard = ArrayOperation::Guard(GuardOperation::new("arrays", declared_types.to_vec()));
            let vector = ArrayType::new_static(DataType::F32, [2]);
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(vector, KernelParameterAccess::ReadOnly).unwrap(),
                ],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let left_reference = builder.add_input(call.body_input_types()[0].clone());
            let right_reference = builder.add_input(call.body_input_types()[1].clone());
            let left =
                builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![left_reference], None).unwrap()[0];
            let right =
                builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![right_reference], None).unwrap()[0];
            builder.add_instruction(guard, vec![], vec![left, right], None).unwrap();
            let body = builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
            KernelDefinition::new(call, body).unwrap().semantic_key().unwrap()
        };
        assert_ne!(key(["extent", "extent"], true), key(["extent", "extent"], false));
        assert_eq!(key(["extent", "extent"], true), key(["rows", "columns"], true));
        assert_eq!(key(["extent", "extent"], false), key(["rows", "columns"], false));
    }

    #[test]
    fn test_kernel_definition_semantic_key_guard_identity_scopes() {
        // Builds a kernel over a 2×2 grid whose body holds two guards that each require its two coordinates to be
        // equal, where the second guard declares the identity of the first one when `reused` is set and an independent
        // identity with the same name and bounds otherwise. Each guard retains the identity of the coordinate that
        // `retained` selects.
        let key = |reused: bool, retained: [usize; 2]| {
            let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel); 2]).unwrap();
            let call = KernelCallOperation::new(grid, vec![]).unwrap();
            let coordinates =
                call.coordinate_types().iter().map(|r#type| r#type.variable().unwrap().clone()).collect::<Vec<_>>();
            let bounds = DimensionBounds::unbounded();
            let first = DimensionType::new("extent", bounds);
            let second = if reused { first.clone() } else { DimensionType::new("extent", bounds) };
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let inputs =
                call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
            for (declared, retained) in [first, second].into_iter().zip(retained) {
                let declared_types = vec![ArrayIrType::Dimension(declared.clone()), ArrayIrType::Dimension(declared)];
                let guard = GuardOperation::new("coordinates", declared_types)
                    .with_retained_identities(vec![coordinates[retained].clone()]);
                builder.add_instruction(ArrayIrOperation::Guard(guard), vec![], inputs.clone(), None).unwrap();
            }
            let body = builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
            KernelDefinition::new(call, body).unwrap().semantic_key().unwrap()
        };

        // The declared identities of each guard are local to it, so equal guards share a key whether or not they
        // declare the same identity.
        assert_eq!(key(true, [0, 0]), key(false, [0, 0]));

        // The retained identities of the guards belong to the whole key, so retaining the same coordinate in both
        // guards differs from retaining a different coordinate in each.
        assert_ne!(key(false, [0, 0]), key(false, [0, 1]));
    }

    #[test]
    fn test_kernel_definition_serialize() {
        let definition = copy_definition();
        let decoded = roundtrip(&definition);
        assert_eq!(decoded.operation().to_string(), definition.operation().to_string());
        assert_eq!(decoded.operation().input_types(), definition.operation().input_types());
        assert_eq!(decoded.operation().output_types(), definition.operation().output_types());
        assert_eq!(decoded.body().to_string(), definition.body().to_string());
        let input = Array::scalar(42i32).unwrap();
        assert_eq!(decoded.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_serialize_kernel_memory_operations() {
        let matrix = ArrayType::new_static(DataType::I32, [2, 2]);
        let row = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(matrix, KernelParameterAccess::ReadWrite).unwrap(),
            ],
        )
        .unwrap();
        let dynamic_row = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let scratch = context.bind(ScratchOperation::new(row.clone(), 16).unwrap(), vec![], &[])?.remove(0);
            let source_index = context.lift(ArrayIrValue::Array(Array::scalar(0i64)?))?;
            let destination_index = context.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
            let copy = AsyncCopyOperation::new().with_source_transforms(vec![dynamic_row.clone()]);
            let token = context
                .bind(copy, vec![], &[references[0].clone(), scratch.clone(), source_index.clone()])?
                .remove(0);
            context.bind(WaitOperation::new(), vec![], &[token])?;
            let mask = context
                .bind(
                    WindowMaskOperation::new().with_transforms(vec![dynamic_row.clone()]),
                    vec![],
                    &[references[1].clone(), destination_index.clone()],
                )?
                .remove(0);
            let fallback = context.lift(ArrayIrValue::Array(Array::vector(vec![0i32, 0])?))?;
            let loaded = context
                .bind(MaskedLoadOperation::new(), vec![], &[scratch, mask.clone(), fallback.clone()])?
                .remove(0);
            context.bind(
                MaskedAtomicAddUpdateOperation::new().with_transforms(vec![dynamic_row.clone()]),
                vec![],
                &[references[1].clone(), loaded.clone(), mask.clone(), destination_index.clone()],
            )?;
            let swapped = context
                .bind(
                    MaskedSwapOperation::new().with_transforms(vec![dynamic_row.clone()]),
                    vec![],
                    &[references[1].clone(), loaded, mask.clone(), fallback, destination_index.clone()],
                )?
                .remove(0);
            context.bind(
                MaskedStoreOperation::new().with_transforms(vec![dynamic_row]),
                vec![],
                &[references[1].clone(), swapped, mask, destination_index],
            )?;
            Ok(())
        })
        .unwrap();
        let decoded = roundtrip(&definition);
        assert_eq!(decoded.body().to_string(), definition.body().to_string());
        let input = Array::matrix(2, 2, vec![10i32, 20, 30, 40]).unwrap();
        let target = Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap();
        assert_eq!(
            decoded.interpret(vec![input, target], 1),
            Ok(vec![Array::matrix(2, 2, vec![1i32, 2, 13, 24]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_serialize_prefetch() {
        let grid = Grid::new(vec![GridAxis::parallel(1)]).unwrap();
        let call = mapped_call(
            grid,
            vec![
                (
                    ArrayType::new_static(DataType::I32, [6]),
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
        let definition: KernelDefinition =
            KernelDefinition::trace_with_prefetch(call, |(references, _, prefetched)| {
                let context = references[0].context();
                let block = context.bind(ReferenceReadOperation::new(), vec![], &[references[0].clone()])?.remove(0);
                let offset = context
                    .bind(
                        ArrayOperation::Broadcast(BroadcastOperation::new(
                            ArrayType::new_static(DataType::I32, [2]),
                            vec![],
                        )),
                        vec![],
                        &[prefetched[0].clone()],
                    )?
                    .remove(0);
                let sum = context.bind(ArrayOperation::Add(AddOperation::new()), vec![], &[block, offset])?.remove(0);
                context.bind(ReferenceWriteOperation::new(), vec![], &[references[1].clone(), sum])?;
                Ok(())
            })
            .unwrap();
        let decoded = roundtrip(&definition);
        assert_eq!(decoded.operation().prefetch_types(), &[ArrayType::scalar(DataType::I32)]);
        let table = Array::vector(vec![10i32, 20, 30, 40, 50, 60]).unwrap();
        let block_index = Array::scalar(2i32).unwrap();
        assert_eq!(decoded.interpret(vec![table, block_index], 1), Ok(vec![Array::vector(vec![52i32, 62]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_serialize_tiled_layout_and_low_precision_literals() {
        let tiled_type = ArrayType::new_static(DataType::F32, [2, 4])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![Tile::new(vec![TileDimension::Sized(2)])])));
        let tiled_definition =
            parameter_definition(whole_array_parameter(tiled_type.clone(), KernelParameterAccess::ReadOnly).unwrap());
        let decoded_tiled = roundtrip(&tiled_definition);
        assert_eq!(decoded_tiled.operation().parameters()[0].r#type().as_ref(), &tiled_type);

        let bf16_array = Array::vector(vec![bf16::from_f32(-0.0), bf16::from_f32(1.5)]).unwrap();
        let f8_array = Array::vector(vec![f8e4m3fn::from_bits(0x80), f8e4m3fn::from_f64(1.5).unwrap()]).unwrap();
        let i4_array = Array::vector(vec![i4::new(-8).unwrap(), i4::new(-1).unwrap(), i4::new(7).unwrap()]).unwrap();
        for literal in [bf16_array, f8_array, i4_array] {
            let definition = literal_definition(literal.clone());
            let decoded = roundtrip(&definition);
            let output = decoded.interpret(vec![], DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS).unwrap();
            assert_eq!(output[0].r#type(), literal.r#type());
            assert_eq!(output[0].logical_bytes(), literal.logical_bytes());
        }
    }

    #[test]
    fn test_kernel_definition_serialize_shared_regions_and_control_flow() {
        /// Multiplies two matrices using padded tile loads on a parallel grid over the output tiles.
        #[kernel(crate = "crate", requires = left.shape()[1] == right.shape()[0])]
        fn tiled_matmul(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], tile = [2, 2], boundary = masked)]
            output: &mut Array,
        ) {
            let [row, column] = output.tile_index();
            let left_tiles = left.tiles([2, 2]).pad(0.0);
            let right_tiles = right.tiles([2, 2]).pad(0.0);
            let mut accumulator = zeros::<f32>([2, 2]);
            for depth in 0..left.shape()[1].div_ceil(2) {
                let left_tile = left_tiles.load([row, depth]);
                let right_tile = right_tiles.load([depth, column]);
                accumulator += left_tile.dot(right_tile);
            }
            output.store(accumulator);
        }

        let left =
            Array::from_elements(ArrayType::new_static(DataType::F32, [2, 3]), &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
                .unwrap();
        let right = Array::from_elements(
            ArrayType::new_static(DataType::F32, [3, 3]),
            &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        )
        .unwrap();
        let definition = tiled_matmul::definition(&left.r#type(), &right.r#type()).unwrap();
        let decoded = roundtrip(&definition);
        assert_eq!(
            decoded.interpret(vec![left, right], DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS).unwrap()[0]
                .elements::<f32>()
                .unwrap(),
            vec![30.0, 36.0, 42.0, 66.0, 81.0, 96.0],
        );
        assert_eq!(decoded.body().regions().len(), definition.body().regions().len());
        assert_eq!(
            decoded.body().entry_region().instructions()[0].provenance(),
            definition.body().entry_region().instructions()[0].provenance(),
        );

        // Shared region attachments preserve DAG sharing and dynamic reference transform bindings.
        let shared_call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::I32, [2, 2]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let branch_reference = branch.add_input(shared_call.parameters()[0].body_type());
        let branch_index = branch.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::I64)));
        branch
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Dynamic,
                }]),
                vec![],
                vec![branch_reference, branch_index],
                None,
            )
            .unwrap();
        let branch = branch
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let mut shared_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let root_reference = shared_body.add_input(shared_call.parameters()[0].body_type());
        let index = shared_body.add_constant(ArrayIrValue::Array(Array::scalar(1i64).unwrap()));
        let predicate = shared_body.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let branch_id = shared_body.import_region(branch.entry_region_ref());
        shared_body
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch_id, branch_id],
                vec![predicate, root_reference, index],
                None,
            )
            .unwrap();
        let shared_definition =
            KernelDefinition::new(shared_call, shared_body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let decoded_shared = roundtrip(&shared_definition);
        let attached = decoded_shared.body().instructions()[0].regions();
        assert_eq!(attached.len(), 2);
        assert_eq!(attached[0], attached[1]);
        let decoded_branch = decoded_shared.body().region_ref(attached[0]).unwrap();
        assert_eq!(
            decoded_branch.instructions()[0].operation().reference_access_descriptor(0).unwrap().bindings(),
            1..2,
        );

        // Singleton dynamic bounds survive roundtripping intact. The body prints its broadcast, which keeps it live.
        let extent = DimensionVariable::new("programs", DimensionBounds::new(2, Some(3)).unwrap());
        let grid = Grid::new(vec![GridAxis::new(Dimension::Dynamic(extent), GridExecution::Sequential)]).unwrap();
        let dynamic_definition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |(_, coordinates)| {
                let context = coordinates[0].context();
                let value = context.lift(ArrayIrValue::Array(Array::scalar(1.5f32)?))?;
                let broadcast = context
                    .bind(
                        ArrayIrOperation::Broadcast(DynamicBroadcastOperation::new(vec![])),
                        vec![],
                        &[value, coordinates[0].clone()],
                    )?
                    .remove(0);
                context.bind(ArrayOperation::Print(PrintOperation::new("broadcast")), vec![], &[broadcast])?;
                Ok(())
            })
            .unwrap();
        let decoded_dynamic = roundtrip(&dynamic_definition);
        assert_eq!(decoded_dynamic.operation().grid().axes()[0].execution(), GridExecution::Sequential);
        let Dimension::Dynamic(variable) = decoded_dynamic.operation().grid().axes()[0].extent() else {
            panic!("expected a dynamic grid extent");
        };
        assert_eq!(variable.name(), "programs");
        assert_eq!(variable.bounds(), DimensionBounds::new(2, Some(3)).unwrap());

        // A layout that a source adds to a dynamically shaped atom decodes as part of its type, which type inference
        // then finds to differ from the output type of the operation that defines the atom.
        let mut source = serde_json::to_value(&dynamic_definition).unwrap();
        source["body"]["regions"][0]["atoms"][2]["Variable"]["Array"]["layout"] =
            serde_json::json!({ "Strided": { "strides": [4] } });
        assert_eq!(
            KernelDefinition::from_source(serde_json::from_value(source).unwrap()).map(|_| ()),
            Err(KernelSerializationError::Invalid {
                message: format!(
                    "operation `{BROADCAST_OPERATION_NAME}` output 0 has type `f32[program_0]` but the instruction \
                     output atom has type `f32[program_0][layout=strided{{4}}]`",
                ),
            }),
        );
    }
}
