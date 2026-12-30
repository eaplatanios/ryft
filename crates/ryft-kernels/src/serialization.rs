//! Checked, format-independent serialization of portable kernel definitions.
//!
//! [`KernelDefinition::to_source`] encodes a portable [`KernelDefinition`] as an opaque, versioned [`KernelSource`].
//! [`KernelDefinition::from_source`] reconstructs the definition and checks its program and kernel boundary. Both
//! functions report a typed [`KernelSerializationError`]. The [`Serialize`] and [`Deserialize`] implementations of
//! [`KernelDefinition`] delegate to these functions and convert failures into serializer or deserializer errors.
//! Deserialize a [`KernelSource`] first to handle reconstruction errors by variant.
//!
//! Source transport is available for the default [`NoKernelExtension`](crate::NoKernelExtension) family.
//! [`KernelDefinition::semantic_key`] also supports extensions that provide an exact [`KernelExtension::semantic_key`].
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
//!   - Mapping programs serialize as [`SerializedProgram`]s over [`ArrayIrOperation`]. The kernel body serializes
//!     as a [`SerializedProgram`] over [`KernelOperation`], preserving shared region edges,
//!     exact literal bytes, instruction provenance, and canonical reference access transform paths.
//!   - Portable operations delegate to [`SerializedArrayIrOperation`](ryft_core::SerializedArrayIrOperation), while
//!     kernel memory and tile operations use their colocated wire records and revalidate omitted runtime window checks
//!     against the reconstructed input types.
//!   - Explicit layouts on dynamically shaped arrays are checked at the lower bounds of the dynamic extents,
//!     as described by [`ArrayType::encode`](ryft_core::ArrayType::encode).
//!   - Runtime device placements, operations outside the transport subset (e.g., guards, calls, custom calls,
//!     composites, and rematerialization), nested kernel calls, static dimensions exceeding
//!     [`MAX_DIMENSION_EXTENT`](ryft_core::MAX_DIMENSION_EXTENT), and definitions exceeding the transport budgets for
//!     records, strings, nesting depth, or literal storage fail with [`KernelSerializationError::Unsupported`].
//!
//! # Semantic Keys and Schema Versions
//!
//! [`KernelDefinition::semantic_key`] encodes a separate, one-way family of records with the same envelope. A key
//! reuses wire records, omits diagnostic provenance, nominal variable names, grid axis names, and loop pipeline hints,
//! and ignores transport size budgets. It holds structural key records for nested kernel calls, kernel extensions,
//! custom calls, composites, and guards, which have no wire record. A key is serialized and compared, and it is never
//! decoded.
//!
//! [`KernelDefinition::to_source`] writes [`KERNEL_SOURCE_VERSION`], which is independent of [`KERNEL_KEY_VERSION`].
//! [`KernelDefinition::from_source`] also accepts version 1 in formats such as JSON that allow missing fields. For
//! positional formats that do not record field counts, use the original reader to convert version 1 loops and tile
//! stores and grids to JSON before upgrading.

use std::fmt::{Debug, Formatter};
use std::num::NonZeroUsize;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, SerializedProgram, deserialize_bounded_records,
};
use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, Program, ProgramError, ProgramKey, SemanticKeyEncoder,
    SerializedDimensionVariable, TypeError,
};

use crate::calls::{
    KernelCallOperation, KernelCallOperationKey, KernelDefinition, KernelError, SerializedKernelCallOperation,
};
use crate::operations::{KernelExtension, KernelOperation};

/// Errors admitting or reconstructing a portable serialized kernel. The kernel envelope owns the schema version.
/// A [`SerializationError`] from `ryft-core` retains its category, with type errors wrapped in [`ProgramError::Type`]
/// and reported as [`Self::Program`].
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

/// Version of the encoding of a [`KernelSource`], independent of [`KERNEL_KEY_VERSION`]. Incompatible changes to a
/// released schema increment this version. Version 2 adds the pipeline stage count to `while` operations and the
/// update mode to tile stores. It also records grid extents bound to scalar prefetch inputs.
pub const KERNEL_SOURCE_VERSION: u32 = 2;

/// Version of the encoding of kernel semantic keys, which [`KernelDefinition::semantic_key`] writes in its header and
/// in its JSON key envelope. The version stays at 1 until the first release of `ryft-kernels`, and unreleased encoding
/// changes reuse it. After that release, every incompatible change to the encoded semantics increments it. This version
/// is independent of [`KERNEL_SOURCE_VERSION`] and of compiler artifact and executable persistence versions.
pub const KERNEL_KEY_VERSION: u32 = 1;

/// Versioned wire representation of one [`KernelDefinition`]. [`KernelDefinition::to_source`] produces a source.
/// Deserialization checks the record structure and limits the size of individual record collections. It places no limit
/// on raw literal bytes. [`KernelDefinition::from_source`] checks the schema version, resolves identities, and enforces
/// the cumulative record and literal storage budgets across the call, its mappings, and the body.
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
    /// After checking the schema version, this function reconstructs the call, mappings, and body using one shared
    /// dimension identity table. [`Program::decode`] checks region edges and instruction signatures before
    /// [`KernelDefinition::new`] simplifies the body and validates its boundary and reference accesses. Launch
    /// qualification remains the responsibility of [`Self::verify`].
    ///
    /// # Errors
    ///
    /// Returns [`KernelSerializationError::Schema`] when the source has an unsupported schema version,
    /// [`KernelSerializationError::Invalid`] when it is internally inconsistent (e.g., an index is out of bounds,
    /// an instruction output signature disagrees with type inference, or a literal exceeds its allocation budget),
    /// [`KernelSerializationError::Unsupported`] when it describes a payload outside the transport schema, and
    /// [`KernelSerializationError::Program`] or [`KernelSerializationError::Kernel`] when canonical reconstruction
    /// or kernel boundary validation fails.
    pub fn from_source(source: KernelSource) -> Result<Self, KernelSerializationError> {
        if !matches!(source.version, 1 | KERNEL_SOURCE_VERSION) {
            return Err(KernelSerializationError::Schema { version: source.version });
        }

        let decoder = SerializationDecoder::from_variables(source.variables)?;
        let call = KernelCallOperation::decode(source.call, &decoder)?;
        let body = Program::decode(source.body, &decoder)?;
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
    /// Returns [`KernelSerializationError::Unsupported`] for operations outside the transport subset, nested kernel
    /// calls, unrepresentable dimensions, or exceeded transport budgets. Returns [`KernelSerializationError::Program`]
    /// when validating array types, literal addressing, or reference access descriptors fails.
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
    /// The key consists of the header `kernel key {KERNEL_KEY_VERSION}`, a newline, and a compact JSON record. It
    /// reuses wire records where available and preserves region sharing and arena order. The call, mapping programs,
    /// and body share a table that numbers dimensions in order of occurrence. Each guard numbers its declared
    /// dimensions locally and uses the shared table for identities it retains from the program. Bounds and repeated
    /// identities are significant within each scope.
    ///
    /// Dimension names, grid axis names, and instruction provenance are diagnostic and are omitted or replaced by their
    /// defaults. Mesh axis names remain significant.
    ///
    /// The key preserves dimension constants in mappings, the exact logical bytes of array literals in body atoms and
    /// operation payloads, and the IEEE bits of floating-point metadata. Compiler options, the kernel schedule, and
    /// invocation values are external to the definition. Keys for compiled artifacts must also account for the
    /// [loop pipeline hints](Self::loop_pipeline_stages), which affect compilation only.
    ///
    /// This one-way encoding ignores transport budgets. Nested kernel calls, calls without a device mesh, custom calls,
    /// attached and named composites, and guards have structural key records even though they have no wire records.
    /// Extensions supply their exact versioned payloads through [`KernelExtension::semantic_key`].
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] for an extension without an exact semantic identity or a payload whose identity depends
    /// on process or runtime state. Examples include reference constants, guards with discharged reference anchors,
    /// [`CallOperation`](ryft_core::CallOperation)s with a device or function mesh,
    /// [`PlaceOperation`](ryft_core::PlaceOperation), [`RematerializeOperation`](ryft_core::RematerializeOperation),
    /// unnamed [`CompositeOperation`](ryft_core::CompositeOperation)s with retained rules, and
    /// [`CompositeTransposeOperation`](ryft_core::CompositeTransposeOperation) carriers.
    pub fn semantic_key(&self) -> Result<String, TypeError> {
        let key = KernelKey::encode(self).map_err(|error| match error {
            SerializationError::Type(error) | SerializationError::Program(ProgramError::Type(error)) => error,
            error => TypeError::invalid(error.to_string()),
        })?;
        let key = serde_json::to_string(&key).map_err(|error| TypeError::invalid(error.to_string()))?;
        Ok(format!("kernel key {KERNEL_KEY_VERSION}\n{key}"))
    }

    /// Returns each explicit loop pipeline hint paired with the zero-based position of its instruction in the body.
    /// Positions count all instructions in region arena order, the same order as [`Self::semantic_key`]. This lets a
    /// compiler distinguish hints on different loops independently of source locations.
    pub fn loop_pipeline_stages(&self) -> impl Iterator<Item = (usize, NonZeroUsize)> + '_ {
        let instructions = self.body().regions().iter().flat_map(|region| region.instructions());
        instructions.enumerate().filter_map(|(index, instruction)| {
            let KernelOperation::Portable(operation) = instruction.operation() else { return None };
            let stages = match operation {
                ArrayIrOperation::While(operation) => operation.pipeline_stages(),
                ArrayIrOperation::Array(ArrayOperation::While(operation)) => operation.pipeline_stages(),
                _ => None,
            };
            Some((index, stages?))
        })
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

    /// Bounds of the program's nominal [`DimensionVariable`](ryft_core::DimensionVariable)s in identity order. Each
    /// guard carries a separate table for its declarations.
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
    use serde_json::{Value, json};

    use ryft_core::programs::serialization::{
        MAXIMUM_SERIALIZED_LITERAL_BYTES, MAXIMUM_SERIALIZED_RECORDS, MAXIMUM_SERIALIZED_STRING_BYTES,
    };
    use ryft_core::{
        ADD_OPERATION_NAME, AddOperation, ArrayIrType, ArrayReferenceTransform, ArrayReferenceTransformIndex,
        ArrayType, BROADCAST_OPERATION_NAME, BroadcastOperation, CALL_OPERATION_NAME, COMPOSITE_OPERATION_NAME,
        COMPOSITE_TRANSPOSE_OPERATION_NAME, CallOperation, CompositeAttribute, CompositeJvpRule, CompositeKey,
        CompositeOperation, CompositeTransposeOperation, ConditionOperation, ConstantOperation, Context,
        CustomCallAttribute, CustomCallOperation, CustomRuleDefinition, CustomRuleRegistration, DataType, Device,
        DeviceMesh, Dimension, DimensionBounds, DimensionMulOperation, DimensionType, DimensionValue,
        DimensionVariable, DynamicBroadcastOperation, EffectClass, GUARD_OPERATION_NAME, GatherDimensionNumbers,
        GatherMode, GatherOperation, GuardOperation, InstructionId, Layout, LogicalMesh, MAX_DIMENSION_EXTENT,
        MeshAxis, MeshAxisType, NamedComposite, NothingSavable, Operation, Placeholder, PrintOperation, ProgramBuilder,
        Provenance, ProvenanceScope, REFERENCE_READ_OPERATION_NAME, REFERENCE_SWAP_OPERATION_NAME,
        REFERENCE_WRITE_OPERATION_NAME, REMATERIALIZE_OPERATION_NAME, ReduceOperation, ReductionKind,
        ReferenceAccessMode, ReferenceAccessOperation, ReferenceRead, ReferenceReadOperation, ReferenceSwapOperation,
        ReferenceWrite, ReferenceWriteOperation, RematerializeOperation, ReshapeOperation, ResidualPolicyReference,
        ScatterDimensionNumbers, ScatterMode, ScatterOperation, ScatterReductionKind, Shape, Sharding,
        ShardingDimension, StridedLayout, Tile, TileDimension, TiledLayout, Tracer, TracingContext, Typed,
        TypedProgram, UnreducedKind, ZeroOperation, bf16, f8e4m3fn, i4,
    };
    use ryft_macros::kernel;

    use crate::authoring::{MappingExpression, ParameterWindow};
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelParameter};
    use crate::grids::{Grid, GridAxis, GridExecution};
    use crate::indexing::{TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation};
    use crate::initialization::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelInitializationError};
    use crate::mappings::{BlockMapping, BlockMappingError, BoundaryPolicy};
    use crate::memory::{
        AsyncCopyOperation, MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedStoreOperation,
        MaskedSwapOperation, ScratchOperation, WaitOperation, WindowMaskOperation,
    };
    use crate::operations::tests::TestExtension;
    use crate::validation::{KernelParameterAccess, KernelValidationError};

    use super::*;

    /// Builds the portable body programs used by the serialization fixtures.
    type TestBuilder = ProgramBuilder<ArrayIrValue<Array>, KernelOperation>;

    /// Decodes a structurally valid source whose contents violate a reconstruction invariant.
    fn decode_error(wire: Value) -> KernelSerializationError {
        KernelDefinition::from_source(serde_json::from_value(wire).unwrap()).unwrap_err()
    }

    /// Parses the compact JSON following the public semantic key header.
    fn key_document(key: &str) -> Value {
        let (header, document) = key.split_once('\n').unwrap();
        assert_eq!(header, format!("kernel key {KERNEL_KEY_VERSION}"));
        serde_json::from_str(document).unwrap()
    }

    /// Roundtrips a definition through the public `serde` contract and verifies its semantic key and bytes.
    fn roundtrip(definition: &KernelDefinition) -> KernelDefinition {
        let encoded = serde_json::to_vec(definition).unwrap();
        let decoded: KernelDefinition = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(serde_json::to_vec(&decoded).unwrap(), encoded);
        decoded
    }

    /// Writes an array literal through a `ConstantOperation`, preserving its exact bits.
    fn literal_definition(value: Array) -> KernelDefinition {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![KernelParameter::whole_array(value.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let constant = ArrayOperation::Constant(ConstantOperation::new(value));
            let value = references[0].context().bind(constant, vec![], &[])?;
            references[0].write(&value[0])
        })
        .unwrap()
    }

    /// Builds a read-only body whose single access carries `transform` and an optional dynamic scalar `binding`.
    fn viewed_read_definition(transform: ArrayReferenceTransform, binding: Option<i64>) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [2, 2]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let mut builder = TestBuilder::new();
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

    /// Reads the whole array so that the parameter and body both use the supplied type.
    fn read_definition(r#type: ArrayType) -> KernelDefinition {
        let parameter = KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[0].read()?;
            Ok(())
        })
        .unwrap()
    }

    /// Declares the scalar input and output shared by the copy, addition, and guard fixtures.
    fn scalar_copy_call(data_type: DataType) -> KernelCallOperation {
        let scalar = ArrayType::scalar(data_type);
        KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(scalar, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap()
    }

    /// Copies one scalar between references with unknown provenance.
    fn copy_definition() -> KernelDefinition {
        copy_definition_with_provenance(None)
    }

    /// Applies the same diagnostic provenance to the read and the write of a scalar copy.
    fn copy_definition_with_provenance(provenance: Option<Provenance>) -> KernelDefinition {
        let operation = scalar_copy_call(DataType::I32);
        let mut builder = TestBuilder::new();
        let input = builder.add_input(operation.parameters()[0].body_type());
        let output = builder.add_input(operation.parameters()[1].body_type());
        let value = builder
            .add_instruction(ReferenceReadOperation::new(), vec![], vec![input], provenance.clone())
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], provenance)
            .unwrap();
        KernelDefinition::new(operation, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Builds a grid whose two axes share one nominal extent only when `shared` is true.
    fn dynamic_definition(name: &str, upper: usize, shared: bool) -> KernelDefinition {
        let first = DimensionVariable::new(name, DimensionBounds::non_negative(Some(upper)).unwrap());
        let second = if shared { first.clone() } else { DimensionVariable::new(name, first.bounds()) };
        let grid = Grid::new(vec![GridAxis::parallel(first), GridAxis::parallel(second)]).unwrap();
        let call = KernelCallOperation::from_windows(
            grid,
            vec![(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |_| Ok(())).unwrap()
    }

    /// Prints the broadcast so that simplification retains its dynamic shape and optional layout.
    fn dynamic_broadcast_definition(layout: Option<Layout>) -> KernelDefinition {
        let extent = DimensionVariable::new("programs", DimensionBounds::new(2, Some(3)).unwrap());
        let grid = Grid::new(vec![GridAxis::sequential(extent)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        KernelDefinition::trace(call, |(_, coordinates)| {
            let context = coordinates[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::scalar(1.5f32)?))?;
            let operation = DynamicBroadcastOperation::new(vec![]).with_output_layout(layout);
            let broadcast =
                context.bind(ArrayIrOperation::Broadcast(operation), vec![], &[value, coordinates[0].clone()])?;
            context.bind(ArrayOperation::Print(PrintOperation::new("broadcast")), vec![], &broadcast)?;
            Ok(())
        })
        .unwrap()
    }

    /// Reads one prefetched block and adds its block index to each element.
    fn prefetch_definition() -> KernelDefinition {
        let grid = Grid::new(vec![GridAxis::parallel(1)]).unwrap();
        let call = KernelCallOperation::from_windows(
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
        KernelDefinition::trace_with_prefetch(call, |(references, _, prefetched)| {
            let context = references[0].context();

            let block = references[0].read()?;
            let broadcast = BroadcastOperation::new(ArrayType::new_static(DataType::I32, [2]), vec![]);
            let offset = context.bind(ArrayOperation::Broadcast(broadcast), vec![], &prefetched)?;
            let sum = context.bind(ArrayOperation::Add(AddOperation::new()), vec![], &[block, offset[0].clone()])?;
            references[1].write(&sum[0])
        })
        .unwrap()
    }

    /// Prints a zero so its type remains in the simplified program, even when the array has no elements.
    fn zero_definition(r#type: ArrayType) -> KernelDefinition {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let mut builder = TestBuilder::new();
        let operation = ArrayOperation::Zero(ZeroOperation::new(r#type));
        let zero = builder.add_instruction(operation, vec![], vec![], None).unwrap()[0];
        builder
            .add_instruction(ArrayOperation::Print(PrintOperation::new("zero")), vec![], vec![zero], None)
            .unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap()
    }

    /// Guards the copied value at `boundary`. Guards participate in keys but have no portable record.
    fn guarded_definition(boundary: &str) -> KernelDefinition {
        let call = scalar_copy_call(DataType::I32);
        KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            let guard = GuardOperation::new(boundary, vec![ArrayType::scalar(DataType::I32)]);
            let result = references[0].context().bind(ArrayOperation::Guard(guard), vec![], &[value])?;
            references[1].write(&result[0])
        })
        .unwrap()
    }

    /// Publishes the scalar produced by an inner call. Its mapping policy and literal vary independently.
    fn nested_definition(boundary: BoundaryPolicy, value: f32) -> KernelDefinition {
        let scalar = ArrayType::scalar(DataType::F32);
        let program = ProgramBuilder::new().build(vec![], vec![], vec![]).unwrap();
        let mapping = BlockMapping::new(program, vec![], boundary).unwrap();
        let output = KernelParameter::new(scalar.clone(), KernelParameterAccess::WriteOnly, mapping).unwrap();
        let inner: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(Grid::empty(), vec![output]).unwrap(),
            |(references, _)| {
                let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(value)?))?;
                references[0].write(&value)
            },
        )
        .unwrap();

        let output = KernelParameter::whole_array(scalar, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![output]).unwrap();
        let mut body = TestBuilder::new();
        let output = body.add_input(call.parameters()[0].body_type());
        let region = body.import_program(inner.body().clone());
        let value = body
            .add_instruction(KernelOperation::Call(inner.operation().clone()), vec![region], vec![], None)
            .unwrap()[0];
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
        KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap()
    }

    /// Gathers one element of an `f32[2]` input at the start index held by an `i32[1, 1]` input with `operation`.
    fn gather_definition(operation: GatherOperation) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [1, 1]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [1]),
                    KernelParameterAccess::WriteOnly,
                )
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

    /// Produces separate read and arithmetic results whose declared types can be checked independently on decode.
    fn addition_definition() -> KernelDefinition {
        let call = scalar_copy_call(DataType::F32);
        KernelDefinition::trace(call, |(references, _)| {
            let input = references[0].read()?;
            let sum = references[0].context().bind(
                ArrayOperation::Add(AddOperation::new()),
                vec![],
                &[input.clone(), input],
            )?;
            references[1].write(&sum[0])
        })
        .unwrap()
    }

    /// Loads and stores separate windows of a row. Only a refined access omits its runtime window check.
    fn tile_definition(refined: bool) -> KernelDefinition {
        let matrix = ArrayType::new_static(DataType::F32, [2, 4]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(matrix, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let input_types = call.body_input_types();
        let row_slice = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
        let source_start = DimensionValue::constant(3).unwrap();
        let destination_start = DimensionValue::constant(2).unwrap();
        let mut load = TileLoadOperation::new(vec![1], BoundaryPolicy::InBounds)
            .unwrap()
            .with_transforms(vec![row_slice.clone()]);
        let mut store =
            TileStoreOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap().with_transforms(vec![row_slice]);
        if refined {
            load = load
                .with_input_types(&[
                    input_types[0].clone(),
                    ArrayIrType::Dimension(source_start.r#type().into_owned()),
                    ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
                ])
                .unwrap();
            store = store
                .with_input_types(&[
                    input_types[1].clone(),
                    ArrayIrType::Dimension(destination_start.r#type().into_owned()),
                    ArrayIrType::Array(ArrayType::new_static(DataType::F32, [1])),
                ])
                .unwrap();
        }

        let mut builder = TestBuilder::new();
        let inputs = input_types.into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let source_start = builder.add_constant(ArrayIrValue::Dimension(source_start));
        let destination_start = builder.add_constant(ArrayIrValue::Dimension(destination_start));
        let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
        let tile = builder.add_instruction(load, vec![], vec![inputs[0], source_start, other], None).unwrap()[0];
        builder.add_instruction(store, vec![], vec![inputs[1], destination_start, tile], None).unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Returns the key record of one instruction in a kernel with a single body region.
    fn operation_key(document: &Value, index: usize) -> &Value {
        &document["body"]["regions"][0]["instructions"][index]["operation"]
    }

    /// Stores the scalar as a constant atom. The separate [`literal_definition`] fixture uses a constant operation.
    fn constant_atom_definition(value: Array) -> KernelDefinition {
        let output =
            KernelParameter::whole_array(value.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![output]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(value))?;
            references[0].write(&value)
        })
        .unwrap()
    }

    /// Selects a one-element window from the vector input of [`gather_definition`].
    fn vector_gather() -> GatherOperation {
        GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0], vec![0]), vec![1])
    }

    /// Fills out-of-bounds windows with the exact floating-point pattern `bits`.
    fn filled_gather(bits: u32) -> GatherOperation {
        let value = Array::scalar(f32::from_bits(bits)).unwrap();
        vector_gather().with_mode(GatherMode::Fill { value: Some(Box::new(value)) })
    }

    /// Scatters two updates into an `f32[4]` input using indices from an `i32[2, 1]` input.
    fn scatter_definition(operation: ScatterOperation) -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let indices = ArrayType::new_static(DataType::I32, [2, 1]);
        let updates = ArrayType::new_static(DataType::F32, [2]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(indices, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(updates, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[0].read()?, references[1].read()?, references[2].read()?];
            let scattered = references[0].context().bind(ArrayOperation::Scatter(operation), vec![], &inputs)?;
            references[3].write(&scattered[0])
        })
        .unwrap()
    }

    /// Keeps the operation and its possibly sharded input constant live without placing a kernel parameter.
    fn printed_definition(input: Array, operation: ArrayOperation<Array>) -> KernelDefinition {
        let mut builder = TestBuilder::new();
        let input = builder.add_constant(ArrayIrValue::Array(input));
        let output = builder.add_instruction(operation, vec![], vec![input], None).unwrap()[0];
        let print = ArrayOperation::<Array>::Print(PrintOperation::new("value"));
        builder.add_instruction(print, vec![], vec![output], None).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap()
    }

    /// Reshapes a constant `f32[4]` array carrying the requested sharding.
    fn sharded_definition(sharding: Option<Sharding>) -> KernelDefinition {
        let r#type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
        let shape = r#type.shape().clone();
        let input = Array::from_elements(r#type, &[0f32; 4]).unwrap();
        printed_definition(input, ArrayOperation::Reshape(ReshapeOperation::new(shape.clone(), shape)))
    }

    /// Partitions a vector along the only axis of a mesh.
    fn vector_sharding(name: &str, size: usize, axis_type: MeshAxisType) -> Sharding {
        let mesh = LogicalMesh::new(vec![MeshAxis::new(name, size, axis_type).unwrap()]).unwrap();
        Sharding::new(mesh, vec![ShardingDimension::sharded([name])]).unwrap()
    }

    /// Checks how a side-effecting custom call displays its single attribute and returns its encoded attributes.
    fn custom_call_attributes(attribute: CustomCallAttribute, rendering: &str) -> Value {
        let operation = CustomCallOperation::new("test.foreign", vec![])
            .with_attribute("value", attribute)
            .with_side_effect();
        let mut builder = TestBuilder::new();
        builder.add_instruction(ArrayIrOperation::CustomCall(operation), vec![], vec![], None).unwrap();

        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let definition = KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap();
        assert_eq!(
            definition.body().to_string(),
            formatdoc! {"
                lambda  .
                let () = custom_call [target=test.foreign, value={rendering}, has_side_effect=true]
                in ()"},
        );

        let document = key_document(&definition.semantic_key().unwrap());
        operation_key(&document, 0)["Portable"]["CustomCall"]["attributes"].clone()
    }

    /// Builds a parameterless kernel containing a single effectful extension.
    fn extension_definition(extension: TestExtension) -> KernelDefinition<TestExtension> {
        extension_definition_on_grid(Grid::empty(), [extension])
    }

    /// Attaches the extensions to one body so their payload identities share the key's grid identity table.
    fn extension_definition_on_grid(
        grid: Grid,
        extensions: impl IntoIterator<Item = TestExtension>,
    ) -> KernelDefinition<TestExtension> {
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
        for r#type in call.body_input_types() {
            builder.add_input(r#type);
        }
        for extension in extensions {
            builder.add_instruction(KernelOperation::Extension(extension), vec![], vec![], None).unwrap();
        }
        let inputs = vec![Placeholder; call.grid().rank()];
        KernelDefinition::new(call, builder.build(vec![], inputs, vec![]).unwrap()).unwrap()
    }

    /// Refers to one of two grid extents with identical bounds from an extension payload.
    fn grid_extension_key(names: [&str; 2], selected: usize) -> String {
        let bounds = DimensionBounds::non_negative(Some(8)).unwrap();
        let extents = names.map(|name| DimensionVariable::new(name, bounds));
        let grid = Grid::new(vec![GridAxis::parallel(&extents[0]), GridAxis::parallel(&extents[1])]).unwrap();
        let extension = TestExtension::Dimension(extents[selected].clone());
        extension_definition_on_grid(grid, [extension]).semantic_key().unwrap()
    }

    /// Encodes two identities that occur only in extension payloads.
    fn payload_extension_key(first: &DimensionVariable, second: &DimensionVariable) -> String {
        let extensions = [TestExtension::Dimension(first.clone()), TestExtension::Dimension(second.clone())];
        extension_definition_on_grid(Grid::empty(), extensions).semantic_key().unwrap()
    }

    /// Declares either one repeated identity or two independent identities with the same bounds.
    fn guard_dimensions(names: [&str; 2], shared: bool) -> [DimensionVariable; 2] {
        let first = DimensionVariable::new(names[0], DimensionBounds::unbounded());
        let second = if shared { first.clone() } else { DimensionVariable::new(names[1], first.bounds()) };
        [first, second]
    }

    /// Guards the coordinates of a two-dimensional grid against the declared dimension identities.
    fn coordinate_guard_key(names: [&str; 2], shared: bool) -> String {
        let declared = guard_dimensions(names, shared).map(|variable| ArrayIrType::Dimension(variable.into()));
        let guard = ArrayIrOperation::Guard(GuardOperation::new("coordinates", declared.to_vec()));
        let grid = Grid::new(vec![GridAxis::parallel(2); 2]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(_, coordinates)| {
            coordinates[0].context().bind(guard, vec![], &coordinates)?;
            Ok(())
        })
        .unwrap();
        definition.semantic_key().unwrap()
    }

    /// Guards the lengths of two vectors against the declared dimension identities.
    fn array_guard_key(names: [&str; 2], shared: bool) -> String {
        let declared = guard_dimensions(names, shared)
            .map(|variable| ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(variable)])));
        let guard = ArrayOperation::Guard(GuardOperation::new("arrays", declared.to_vec()));
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let parameter = KernelParameter::whole_array(vector, KernelParameterAccess::ReadOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter; 2]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[0].read()?, references[1].read()?];
            references[0].context().bind(guard, vec![], &inputs)?;
            Ok(())
        })
        .unwrap();
        definition.semantic_key().unwrap()
    }

    /// Each guard declares equal coordinates and retains one coordinate from the surrounding call.
    fn scoped_guard_key(reused: bool, retained: [usize; 2]) -> String {
        let grid = Grid::new(vec![GridAxis::parallel(2); 2]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let retained = retained.map(|index| call.coordinate_types()[index].variable().unwrap().clone());
        let declared = guard_dimensions(["extent"; 2], reused);
        let definition: KernelDefinition = KernelDefinition::trace(call, |(_, coordinates)| {
            for (declared, retained) in declared.into_iter().zip(retained) {
                let types = vec![ArrayIrType::Dimension(declared.into()); 2];
                let guard = GuardOperation::new("coordinates", types).with_retained_identities(vec![retained]);
                coordinates[0].context().bind(ArrayIrOperation::Guard(guard), vec![], &coordinates)?;
            }
            Ok(())
        })
        .unwrap();
        definition.semantic_key().unwrap()
    }

    /// Applies a unary scalar operation to a constant and writes its result to a single output. Each attached region
    /// implements the scalar identity, including the primal region of a composite or rematerialization.
    fn scalar_operation_definition(operation: ArrayIrOperation<Array>) -> KernelDefinition {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let mut body = TestBuilder::new();
        let output = body.add_input(call.parameters()[0].body_type());
        let mut regions = vec![];

        for _ in operation.region_slots() {
            let mut identity = TestBuilder::new();
            let input = identity.add_input(ArrayType::scalar(DataType::F32).into());
            let identity = identity
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![input],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();
            regions.push(body.import_program(identity));
        }

        let input = body.add_constant(ArrayIrValue::Array(Array::scalar(1f32).unwrap()));
        let result = body.add_instruction(KernelOperation::Portable(operation), regions, vec![input], None).unwrap()[0];
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, result], None).unwrap();
        KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap()
    }

    /// Registers a named identity in the array IR family with one semantic attribute.
    fn named_composite(
        attribute: CompositeAttribute,
    ) -> CustomRuleRegistration<ArrayIrValue<Array>, ArrayIrOperation<Array>> {
        let key = CompositeKey::new("ryft.tests.kernel_named", 1).with_attribute("attribute", attribute);
        let composite = NamedComposite::new(
            key,
            |types: &[ArrayIrType]| Ok(types.to_vec()),
            |inputs: &[Tracer<TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>]| Ok(inputs.to_vec()),
        );
        CustomRuleRegistration::new(
            CustomRuleDefinition::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new("named")
                .with_named_composite(composite),
        )
    }

    /// Returns the semantic key of a kernel calling a registered array IR composite.
    fn named_composite_key(rules: &CustomRuleRegistration<ArrayIrValue<Array>, ArrayIrOperation<Array>>) -> String {
        let operation = ArrayIrOperation::Composite(CompositeOperation::new(rules.reference()));
        scalar_operation_definition(operation).semantic_key().unwrap()
    }

    /// Registers a named identity in the array member family so its rules must be lifted into the array IR family.
    fn named_member_composite() -> CustomRuleRegistration<Array, ArrayOperation<Array>> {
        let composite = NamedComposite::new(
            CompositeKey::new("ryft.tests.kernel_named_member", 1),
            |types: &[ArrayType]| Ok(types.to_vec()),
            |inputs: &[Tracer<TracingContext<Array, ArrayOperation<Array>>>]| Ok(inputs.to_vec()),
        );
        CustomRuleRegistration::new(
            CustomRuleDefinition::<Array, ArrayOperation<Array>>::new("member").with_named_composite(composite),
        )
    }

    /// Builds a kernel whose only input is the coordinate of `axis`.
    fn single_axis_definition(axis: GridAxis) -> KernelDefinition {
        let operation = KernelCallOperation::new(Grid::new(vec![axis]).unwrap(), vec![]).unwrap();
        KernelDefinition::trace(operation, |_| Ok(())).unwrap()
    }

    /// Writes the same value at each coordinate. The multiplication in the mapping derives its output name from `name`,
    /// so the fixture also exercises names cached by dimension arithmetic.
    fn mapped_definition(name: &str) -> KernelDefinition {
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
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let operation = KernelCallOperation::new(grid, vec![parameter]).unwrap();
        let mut body = TestBuilder::new();
        let reference = body.add_input(operation.body_input_types()[0].clone());
        body.add_input(operation.body_input_types()[1].clone());
        let value = Array::vector(vec![1.5f32]).unwrap();
        let value = body.add_constant(ArrayIrValue::Array(value));
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None).unwrap();
        KernelDefinition::new(operation, body.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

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

    #[test]
    fn test_kernel_serialization_error() {
        let schema = KernelSerializationError::Schema { version: 999 };
        assert_eq!(schema.to_string(), "unsupported kernel source schema version 999");
        assert_eq!(schema.clone(), schema);
        assert_eq!(format!("{schema:?}"), "Schema { version: 999 }");

        let unsupported =
            KernelSerializationError::from(SerializationError::unsupported(format!("`{GUARD_OPERATION_NAME}`")));
        assert_eq!(
            unsupported.to_string(),
            format!("kernel source serialization does not support `{GUARD_OPERATION_NAME}`"),
        );
        assert_ne!(schema, unsupported);

        let errors = HashMap::from([(schema.clone(), "schema mismatch")]);
        assert_eq!(errors.get(&schema), Some(&"schema mismatch"));
        assert_eq!(errors.get(&unsupported), None);

        assert_eq!(
            KernelSerializationError::from(SerializationError::invalid("entry region is out of bounds")).to_string(),
            "invalid serialized kernel source: entry region is out of bounds",
        );

        let error = TypeError::invalid("bad layout");
        assert_eq!(
            KernelSerializationError::from(SerializationError::Type(error.clone())),
            KernelSerializationError::Program(ProgramError::Type(error)),
        );

        let error = ProgramError::MalformedProgram("missing entry region".to_owned());
        let program = KernelSerializationError::from(SerializationError::Program(error.clone()));
        assert_eq!(program, KernelSerializationError::Program(error));
        assert_eq!(program.to_string(), "encountered malformed program: missing entry region");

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
        assert_ne!(source, literal_definition(Array::scalar(0.0f32).unwrap()).to_source().unwrap());
        assert_eq!(format!("{source:?}"), format!("KernelSource {{ version: {KERNEL_SOURCE_VERSION}, .. }}"));

        let bytes = serde_json::to_vec(&source).unwrap();
        assert_eq!(serde_json::from_slice::<KernelSource>(&bytes).unwrap(), source);
    }

    #[test]
    fn test_kernel_source_version() {
        let source = literal_definition(Array::scalar(-0.0f32).unwrap()).to_source().unwrap();
        assert_eq!(source.version(), KERNEL_SOURCE_VERSION);
    }

    #[test]
    fn test_kernel_source_deserialize_unknown_field() {
        let mut wire = serde_json::to_value(copy_definition()).unwrap();
        wire["extra"] = json!(true);
        assert_eq!(
            serde_json::from_value::<KernelSource>(wire).unwrap_err().to_string(),
            "unknown field `extra`, expected one of `version`, `variables`, `call`, `body`",
        );
    }

    #[test]
    fn test_kernel_source_deserialize_key_records() {
        // The JSON payload alone still contains operation variants outside the source schema. Serde appends the list of
        // all variants of the underlying operation family to each diagnostic.
        let definition = literal_definition(Array::scalar(1f32).unwrap());
        let document = key_document(&definition.semantic_key().unwrap());
        let error = serde_json::from_value::<KernelSource>(document).unwrap_err().to_string();
        assert_eq!(error.split_once(", expected ").unwrap().0, "unknown variant `Wire`");

        let extended = extension_definition(TestExtension::HiddenKey { key: 7, exact: true });
        let document = key_document(&extended.semantic_key().unwrap());
        let error = serde_json::from_value::<KernelSource>(document).unwrap_err().to_string();
        assert_eq!(error.split_once(", expected ").unwrap().0, "unknown variant `Extension`");
    }

    #[test]
    fn test_kernel_definition_from_source() {
        let definition = copy_definition();
        let source = definition.to_source().unwrap();
        let decoded = KernelDefinition::from_source(source.clone()).unwrap();
        assert_eq!(decoded.to_source(), Ok(source));
        assert_eq!(decoded.operation().input_types(), definition.operation().input_types());
        assert_eq!(decoded.operation().output_types(), definition.operation().output_types());
        assert_eq!(decoded.body().to_string(), definition.body().to_string());

        let input = Array::scalar(42i32).unwrap();
        assert_eq!(decoded.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_from_source_schema() {
        // Schema validation precedes any attempt to resolve indices in the payload.
        let mut wire = serde_json::to_value(copy_definition()).unwrap();
        wire["version"] = json!(999);
        wire["body"]["entry"] = json!(999);
        let source = serde_json::from_value::<KernelSource>(wire).unwrap();

        assert_eq!(source.version(), 999);
        assert_eq!(
            KernelDefinition::from_source(source).unwrap_err(),
            KernelSerializationError::Schema { version: 999 },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_dimension_identities() {
        // Each decode creates fresh identities, while repeated uses in the call and body must still agree.
        let definition = dynamic_definition("tiles", 4, true);
        let source = definition.to_source().unwrap();
        let decoded = KernelDefinition::from_source(source.clone()).unwrap();
        let second = KernelDefinition::from_source(source).unwrap();
        let axes = decoded.operation().grid().axes();

        assert_eq!(axes[0].extent(), axes[1].extent());
        assert_ne!(axes[0].extent(), definition.operation().grid().axes()[0].extent());
        assert_ne!(axes[0].extent(), second.operation().grid().axes()[0].extent());

        let variable = axes[0].extent().variable().unwrap();
        assert_eq!(variable.name(), "tiles");
        assert_eq!(variable.bounds(), DimensionBounds::non_negative(Some(4)).unwrap());
        assert_eq!(decoded.body().input_types(), decoded.operation().body_input_types());
        assert_eq!(decoded.semantic_key().unwrap(), definition.semantic_key().unwrap());

        let independent = dynamic_definition("tiles", 4, false);
        let decoded = KernelDefinition::from_source(independent.to_source().unwrap()).unwrap();
        let axes = decoded.operation().grid().axes();
        assert_ne!(axes[0].extent(), axes[1].extent());
        assert_eq!(decoded.semantic_key().unwrap(), independent.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_from_source_grid_prefetch() {
        let extent = DimensionVariable::new("steps", DimensionBounds::non_negative(Some(5)).unwrap());
        let grid = Grid::new(vec![GridAxis::sequential(extent).with_prefetch(1)]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::new_with_prefetch(grid, vec![], vec![scalar; 2]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |_| Ok(())).unwrap();
        let mut wire = serde_json::to_value(&definition).unwrap();
        let restored: KernelDefinition = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(restored.operation().grid().axes()[0].prefetch(), Some(1));
        assert_eq!(definition.semantic_key(), restored.semantic_key());

        // The binding participates in the key. A missing input must fail during reconstruction.
        wire["call"]["grid"][0]["prefetch"] = json!(0);
        let other: KernelDefinition = serde_json::from_value(wire.clone()).unwrap();
        assert_ne!(definition.semantic_key(), other.semantic_key());
        wire["call"]["grid"][0]["prefetch"] = json!(2);
        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Kernel(KernelError::Type(TypeError::invalid(
                "kernel grid axis 0 selects scalar prefetch input 2 but the call has 2",
            ))),
        );
    }

    #[test]
    fn test_kernel_definition_from_source_disallowed_access() {
        // Changing only the access declaration leaves all program types valid. The kernel boundary rejects the write.
        let definition = copy_definition();
        let mut wire = serde_json::to_value(&definition).unwrap();
        wire["call"]["parameters"][1]["access"] = json!("ReadOnly");

        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Kernel(KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 1,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: InstructionId::new(definition.body().entry_region_ref().id(), 1),
            })),
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_entry_region() {
        let definition = literal_definition(Array::scalar(1.0f32).unwrap());
        let mut wire = serde_json::to_value(definition).unwrap();
        wire["body"]["entry"] = json!(999);
        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Invalid { message: "entry region is out of bounds".to_owned() },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_coordinate_identity() {
        let variable = DimensionVariable::new("programs", DimensionBounds::non_negative(Some(2)).unwrap());
        let definition = single_axis_definition(GridAxis::parallel(variable));
        let mut wire = serde_json::to_value(definition).unwrap();
        wire["call"]["coordinates"][0] = json!({ "Dynamic": 999 });

        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Invalid { message: "dimension identity 999 is out of bounds".to_owned() },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_region_edge() {
        let definition = literal_definition(Array::scalar(1.0f32).unwrap());
        let mut wire = serde_json::to_value(definition).unwrap();
        wire["body"]["regions"][0]["instructions"][0]["regions"] = json!([0]);
        assert_eq!(
            decode_error(wire),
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
        wire["body"]["regions"][0]["instructions"][0]["inputs"] = json!([0]);

        assert_eq!(
            decode_error(wire),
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
        wire["body"]["regions"][0]["instructions"][0]["reference_transforms"][0]["input_index"] = json!(1);

        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Invalid {
                message: "reference transform descriptors do not match the operation's access inputs".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_swap_output_count() {
        let scalar = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![KernelParameter::whole_array(scalar, KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::scalar(1.0f32)?))?;
            context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?;
            Ok(())
        })
        .unwrap();

        let mut wire = serde_json::to_value(&definition).unwrap();
        wire["body"]["regions"][0]["instructions"][0]["outputs"] = json!([]);
        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Invalid {
                message: format!(
                    "operation `{REFERENCE_SWAP_OPERATION_NAME}` produces 1 outputs but the instruction declares 0",
                ),
            },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_instruction_output_types() {
        let definition = addition_definition();
        for (atom, operation) in [(2, REFERENCE_READ_OPERATION_NAME), (3, ADD_OPERATION_NAME)] {
            let mut wire = serde_json::to_value(&definition).unwrap();
            wire["body"]["regions"][0]["atoms"][atom]["Variable"]["Array"]["data_type"] = json!("I32");
            assert_eq!(
                decode_error(wire),
                KernelSerializationError::Invalid {
                    message: format!(
                        "operation `{operation}` output 0 has type `f32[]` but the instruction output atom has type \
                         `i32[]`",
                    ),
                },
            );
        }
    }

    #[test]
    fn test_kernel_definition_from_source_incompatible_instruction_inputs() {
        let mut wire = serde_json::to_value(addition_definition()).unwrap();
        let region = &mut wire["body"]["regions"][0];
        let mut boolean = region["atoms"][2]["Variable"]["Array"].clone();
        boolean["data_type"] = json!("Boolean");
        region["atoms"]
            .as_array_mut()
            .unwrap()
            .push(json!({"Constant": {"Array": {"type": boolean, "bytes": "01"}}}));
        region["instructions"][1]["inputs"] = json!([2, 4]);

        let inputs = [ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::Boolean)];
        let error = AddOperation::<ArrayType>::new().infer_output_types(&inputs, &[]).unwrap_err();
        assert_eq!(decode_error(wire), KernelSerializationError::Program(ProgramError::Type(error)));
    }

    #[test]
    fn test_kernel_definition_from_source_sharded_parameter() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 0);
        let sharded = ArrayType::scalar(DataType::I32).with_sharding(sharding.clone()).unwrap();
        let mut wire = serde_json::to_value(copy_definition()).unwrap();
        wire["call"]["parameters"][0]["type"]["sharding"] = json!(sharding);

        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Kernel(KernelError::Type(TypeError::invalid(format!(
                "kernel parameter type `{sharded}` has a sharding, but a kernel runs on one device and its call \
                 accepts placed inputs",
            )))),
        );
    }

    #[test]
    fn test_kernel_definition_from_source_invalid_layout() {
        let mut wire = serde_json::to_value(copy_definition()).unwrap();
        wire["call"]["parameters"][0]["type"]["layout"] = json!({"Strided": {"strides": [4]}});
        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(
                "strided layout rank 1 does not match array rank 0",
            ))),
        );

        let vector = ArrayType::new_static(DataType::F32, [3]);
        let definition = read_definition(vector);
        let mut wire = serde_json::to_value(definition).unwrap();
        wire["call"]["parameters"][0]["type"]["layout"] = json!({"Strided": {"strides": [isize::MAX]}});

        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(format!(
                "physical storage span for array type `f32[3][layout=strided{{{}}}]` cannot be represented",
                isize::MAX,
            )))),
        );
    }

    #[test]
    fn test_kernel_definition_from_source_inconsistent_dynamic_layout() {
        // The atom has a valid layout, but the broadcast does not declare that layout on its output.
        let mut wire = serde_json::to_value(dynamic_broadcast_definition(None)).unwrap();
        wire["body"]["regions"][0]["atoms"][2]["Variable"]["Array"]["layout"] = json!({"Strided": {"strides": [4]}});
        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Invalid {
                message: format!(
                    "operation `{BROADCAST_OPERATION_NAME}` output 0 has type `f32[program_0]` but the instruction \
                     output atom has type `f32[program_0][layout=strided{{4}}]`",
                ),
            },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_oversized_extent() {
        let Some(wide) = MAX_DIMENSION_EXTENT.checked_add(1) else { return };
        let definition = zero_definition(ArrayType::new_static(DataType::F32, [1, 0]));
        let mut wire = serde_json::to_value(definition).unwrap();
        let operation = &mut wire["body"]["regions"][0]["instructions"][0]["operation"];
        operation["Portable"]["Array"]["Zero"]["shape"][0] = json!({"Static": wide});

        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Invalid { message: format!("dimension extent {wide} exceeds backend width") },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_literal_storage_budget() {
        // Only eight bytes are encoded, but the stride puts the second element beyond the storage budget.
        let definition = literal_definition(Array::vector(vec![1f32, 2.0]).unwrap());
        let mut wire = serde_json::to_value(definition).unwrap();
        let operation = &mut wire["body"]["regions"][0]["instructions"][0]["operation"];
        operation["Portable"]["Array"]["Constant"]["type"]["layout"] =
            json!({"Strided": {"strides": [MAXIMUM_SERIALIZED_LITERAL_BYTES]}});

        assert_eq!(
            decode_error(wire),
            KernelSerializationError::Invalid {
                message: format!("literal storage exceeds {MAXIMUM_SERIALIZED_LITERAL_BYTES} bytes"),
            },
        );
    }

    #[test]
    fn test_kernel_definition_from_source_tile_window_checks() {
        let refined = tile_definition(true);
        let conservative = tile_definition(false);
        let decoded = roundtrip(&refined);
        let checked = roundtrip(&conservative);

        assert!(!decoded.effects().classes().contains(EffectClass::OrderedAssertion));
        assert!(checked.effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(decoded.body().to_string(), refined.body().to_string());
        assert_eq!(checked.body().to_string(), conservative.body().to_string());
        assert_ne!(decoded.semantic_key().unwrap(), checked.semantic_key().unwrap());

        // Decoding accepts the in-bounds store. Launch qualification still requires the entire output to be written.
        assert_eq!(decoded.verify().unwrap_err(), KernelInitializationError::IncompleteBody { parameter: 1 });
    }

    #[test]
    fn test_kernel_definition_from_source_unproven_tile_windows() {
        // Moving just one start past the selected row must invalidate the proof for that access alone.
        let definition = tile_definition(true);
        for (index, operation) in [(0, TILE_LOAD_OPERATION_NAME), (1, TILE_STORE_OPERATION_NAME)] {
            let mut wire = serde_json::to_value(&definition).unwrap();
            let region = &mut wire["body"]["regions"][0];
            let start = region["instructions"][index]["inputs"][1].as_u64().unwrap() as usize;
            region["atoms"][start]["Constant"]["Dimension"]["extent"] = json!(4);

            assert_eq!(
                decode_error(wire),
                KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(format!(
                    "`{operation}` was constructed without a runtime window check but these input types require one",
                )))),
            );
        }
    }

    #[test]
    fn test_kernel_definition_to_source() {
        let definition = literal_definition(Array::scalar(-0.0f32).unwrap());
        assert_eq!(
            serde_json::to_string_pretty(&definition.to_source().unwrap()).unwrap(),
            indoc! {r#"
                {
                  "version": 2,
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
        assert_eq!(
            guarded_definition("value").to_source(),
            Err(KernelSerializationError::Unsupported { feature: format!("`{GUARD_OPERATION_NAME}`") }),
        );
    }

    #[test]
    fn test_kernel_definition_to_source_nested_call() {
        let definition = nested_definition(BoundaryPolicy::InBounds, 1f32);
        assert_eq!(
            definition.to_source(),
            Err(KernelSerializationError::Unsupported { feature: format!("nested `{KERNEL_CALL_OPERATION_NAME}`") }),
        );
    }

    #[test]
    fn test_kernel_definition_to_source_invalid_layout() {
        let scalar = ArrayType::scalar(DataType::F32).with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        assert_eq!(
            zero_definition(scalar).to_source(),
            Err(KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(
                "strided layout rank 1 does not match array rank 0",
            )))),
        );

        let vector = ArrayType::new_static(DataType::F32, [3])
            .with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX])));
        assert_eq!(
            zero_definition(vector.clone()).to_source(),
            Err(KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(format!(
                "physical storage span for array type `{vector}` cannot be represented",
            ))))),
        );
    }

    #[test]
    fn test_kernel_definition_to_source_oversized_extent() {
        let Some(wide) = MAX_DIMENSION_EXTENT.checked_add(1) else { return };
        let error = KernelSerializationError::Unsupported {
            feature: format!("dimension extent {wide} exceeding backend width"),
        };
        let empty = zero_definition(ArrayType::new_static(DataType::F32, [wide, 0]));
        assert_eq!(empty.to_source(), Err(error.clone()));

        // A static axis in an otherwise dynamic array has the same width restriction.
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let mut builder = TestBuilder::new();
        let coordinate = builder.add_input(call.body_input_types().remove(0));
        let shape = Shape::new(vec![Dimension::Static(wide), call.coordinate_types()[0].dimension().clone()]);

        let operation = ArrayIrOperation::Zero(ZeroOperation::new(ArrayType::new(DataType::F32, shape)));
        let zero = builder.add_instruction(operation, vec![], vec![coordinate], None).unwrap()[0];
        builder
            .add_instruction(ArrayOperation::Print(PrintOperation::new("zero")), vec![], vec![zero], None)
            .unwrap();
        let dynamic = KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(dynamic.to_source(), Err(error));
    }

    #[test]
    fn test_kernel_definition_to_source_record_budget() {
        let valid = zero_definition(ArrayType::new_static(DataType::F32, vec![1; 1_000]));
        roundtrip(&valid);

        // The shape fits one collection, but the enclosing program also consumes records.
        let large = zero_definition(ArrayType::new_static(DataType::F32, vec![1; MAXIMUM_SERIALIZED_RECORDS]));
        assert_eq!(
            large.to_source(),
            Err(KernelSerializationError::Unsupported {
                feature: format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_to_source_string_budget() {
        // Axis names are diagnostic. Even a name that exceeds the source budget leaves the key unchanged.
        let name = "x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES);
        let valid = single_axis_definition(GridAxis::parallel(2).with_name(name.clone()).unwrap());
        let oversized = single_axis_definition(GridAxis::parallel(2).with_name(format!("{name}x")).unwrap());
        roundtrip(&valid);

        assert_eq!(
            oversized.to_source(),
            Err(KernelSerializationError::Unsupported {
                feature: format!("string byte length {} exceeding {MAXIMUM_SERIALIZED_STRING_BYTES}", name.len() + 1),
            }),
        );
        assert_eq!(oversized.semantic_key().unwrap(), valid.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key() {
        let first = dynamic_definition("first", 4, true);
        let key = first.semantic_key().unwrap();
        assert_eq!(first.clone().semantic_key(), Ok(key.clone()));
        assert_eq!(dynamic_definition("second", 4, true).semantic_key(), Ok(key.clone()));
        assert_ne!(dynamic_definition("first", 4, false).semantic_key().unwrap(), key);
        assert_ne!(dynamic_definition("first", 5, true).semantic_key().unwrap(), key);

        // The two axes refer to one identity whose bounds survive removal of its diagnostic name.
        let document = key_document(&key);
        assert_eq!(document["version"], KERNEL_KEY_VERSION);
        assert_eq!(document["variables"][0], json!({"name": "", "lower": 0, "upper": 4}));
        assert_eq!(document["call"]["grid"][0]["extent"], json!({"Dynamic": 0}));
        assert_eq!(document["call"]["grid"][1]["extent"], json!({"Dynamic": 0}));
    }

    #[test]
    fn test_kernel_definition_semantic_key_constant_bits() {
        // Diagnostic rendering omits NaN payloads. Both forms of constant preserve their exact logical bytes.
        let first = Array::scalar(f32::from_bits(0x7fc0_0001)).unwrap();
        let second = Array::scalar(f32::from_bits(0x7fc0_0002)).unwrap();
        let atoms = [constant_atom_definition(first.clone()), constant_atom_definition(second.clone())];
        let operations = [literal_definition(first), literal_definition(second)];
        assert_eq!(atoms[0].body().to_string(), atoms[1].body().to_string());
        assert_eq!(operations[0].operation().to_string(), operations[1].operation().to_string());
        assert_eq!(operations[0].body().to_string(), operations[1].body().to_string());

        let atom_keys = atoms.map(|definition| definition.semantic_key().unwrap());
        let operation_keys = operations.map(|definition| definition.semantic_key().unwrap());
        assert_ne!(atom_keys[0], atom_keys[1]);
        assert_ne!(operation_keys[0], operation_keys[1]);

        for (index, bytes) in ["0100c07f", "0200c07f"].into_iter().enumerate() {
            let atom = key_document(&atom_keys[index]);
            assert_eq!(atom["body"]["regions"][0]["atoms"][1]["Constant"]["Array"]["bytes"], bytes);

            let operation = key_document(&operation_keys[index]);
            assert_eq!(operation_key(&operation, 0)["Portable"]["Array"]["Wire"]["Constant"]["bytes"], bytes);
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_gather_fill_bits() {
        // The out-of-bounds index selects the fill scalar, making a collision observable in the result.
        let input = Array::vector(vec![1f32, 2.0]).unwrap();
        let indices = Array::matrix(1, 1, vec![5i32]).unwrap();
        let mut cache = HashMap::new();

        for (bits, bytes) in [(0x7fc0_0001, "0100c07f"), (0x7fc0_0002, "0200c07f")] {
            let definition = gather_definition(filled_gather(bits));
            let key = definition.semantic_key().unwrap();
            let document = key_document(&key);
            let gather = &operation_key(&document, 2)["Portable"]["Array"]["Wire"]["Gather"];

            assert_eq!(gather["mode"]["Fill"]["bytes"], bytes);
            let outputs = definition.interpret(vec![input.clone(), indices.clone()], 1).unwrap();
            let result = outputs[0].elements::<f32>().unwrap()[0].to_bits();
            assert_eq!(result, bits);
            assert_eq!(cache.insert(key, result), None);
        }

        let first = gather_definition(filled_gather(0x7fc0_0001)).semantic_key().unwrap();
        let second = gather_definition(filled_gather(0x7fc0_0002)).semantic_key().unwrap();
        assert_eq!(cache.get(&first), Some(&0x7fc0_0001));
        assert_eq!(cache.get(&second), Some(&0x7fc0_0002));
    }

    #[test]
    fn test_kernel_definition_semantic_key_gather_options() {
        let variants = [
            vector_gather(),
            vector_gather().with_mode(GatherMode::Clip),
            vector_gather().with_mode(GatherMode::Fill { value: None }),
            filled_gather(0x7fc0_0001),
            filled_gather(0x7fc0_0002),
            vector_gather().with_indices_are_sorted(true),
            vector_gather().with_unique_indices(true),
        ];
        let keys = variants.map(|operation| gather_definition(operation).semantic_key().unwrap());

        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
    }

    #[test]
    fn test_kernel_definition_semantic_key_scatter() {
        let dimensions = ScatterDimensionNumbers::new(vec![], vec![0], vec![0]);
        let overwrite = ScatterOperation::new(dimensions.clone(), ScatterReductionKind::Overwrite);
        let add = ScatterOperation::new(dimensions, ScatterReductionKind::Add);
        let input = Array::vector(vec![1f32, 2.0, 3.0, 4.0]).unwrap();
        let indices = Array::matrix(2, 1, vec![1i32, 5]).unwrap();
        let updates = Array::vector(vec![10f32, 20.0]).unwrap();

        // The first update distinguishes addition from replacement. The second is out of bounds.
        let mut keys = HashSet::new();
        for (operation, expected) in [
            (overwrite.with_mode(ScatterMode::Drop), vec![1f32, 10.0, 3.0, 4.0]),
            (add.clone().with_mode(ScatterMode::Drop), vec![1f32, 12.0, 3.0, 4.0]),
            (add.with_mode(ScatterMode::Clip), vec![1f32, 12.0, 3.0, 24.0]),
        ] {
            let definition = scatter_definition(operation.clone());
            let inputs = vec![input.clone(), indices.clone(), updates.clone()];
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![Array::vector(expected).unwrap()]));

            let key = definition.semantic_key().unwrap();
            assert_eq!(scatter_definition(operation).semantic_key(), Ok(key.clone()));
            assert!(keys.insert(key));
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_scatter_options() {
        let dimensions = ScatterDimensionNumbers::new(vec![], vec![0], vec![0]);
        let add = ScatterOperation::new(dimensions.clone(), ScatterReductionKind::Add);
        let variants = [
            ScatterOperation::new(dimensions.clone(), ScatterReductionKind::Overwrite),
            add.clone(),
            ScatterOperation::new(dimensions.clone(), ScatterReductionKind::Mul),
            ScatterOperation::new(dimensions.clone(), ScatterReductionKind::Min),
            ScatterOperation::new(dimensions, ScatterReductionKind::Max),
            add.clone().with_indices_are_sorted(true),
            add.with_unique_indices(true),
        ];
        let keys = variants.map(|operation| scatter_definition(operation).semantic_key().unwrap());

        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
    }

    #[test]
    fn test_kernel_definition_semantic_key_shardings() {
        let sharding = vector_sharding("x", 2, MeshAxisType::Explicit);
        let key = sharded_definition(Some(sharding.clone())).semantic_key().unwrap();
        let document = key_document(&key);
        let r#type = &document["body"]["regions"][0]["atoms"][0]["Constant"]["Array"]["type"];
        assert_eq!(r#type["sharding"]["mesh"], json!([{"name": "x", "size": 2, "type": "Explicit"}]));
        assert_eq!(r#type["sharding"]["dimensions"], json!([{"Sharded": ["x"]}]));

        // Mesh axis names, sizes and types contribute to identity along with placement and reduction state.
        let mesh = sharding.mesh().clone();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let manual = vector_sharding("x", 2, MeshAxisType::Manual);
        let replicated_manual = Sharding::replicated(manual.mesh().clone(), 1);
        let variants = [
            None,
            Some(vector_sharding("x", 2, MeshAxisType::Explicit)),
            Some(vector_sharding("y", 2, MeshAxisType::Explicit)),
            Some(vector_sharding("x", 4, MeshAxisType::Explicit)),
            Some(manual),
            Some(replicated.clone()),
            Some(Sharding::new(mesh, vec![ShardingDimension::Unconstrained]).unwrap()),
            Some(unreduced.clone()),
            Some(unreduced.with_unreduced_kind(UnreducedKind::Max).unwrap()),
            Some(replicated.with_reduced_axes(["x"]).unwrap()),
            Some(replicated_manual.clone()),
            Some(replicated_manual.with_varying_manual_axes(["x"]).unwrap()),
        ];

        let keys = variants.map(|placement| sharded_definition(placement).semantic_key().unwrap());
        assert_eq!(keys[1], key);
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
    }

    #[test]
    fn test_kernel_definition_semantic_key_output_shardings() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated])
                .unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [4, 2]).with_sharding(sharding).unwrap();
        let input = Array::from_elements(r#type, &[0f32; 8]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();

        // An explicit request must survive even when inference would produce the same replicated output.
        let keys = [None, Some(replicated), Some(unreduced)].map(|request| {
            let reduce =
                ReduceOperation::new(vec![0], ReductionKind::Sum).with_output_sharding(request.clone()).unwrap();
            let definition = printed_definition(input.clone(), ArrayOperation::Reduce(reduce));
            let key = definition.semantic_key().unwrap();
            let document = key_document(&key);

            assert_eq!(
                operation_key(&document, 0)["Portable"]["Array"]["Wire"]["Reduce"],
                json!({"axes": [0], "kind": "Sum", "output_sharding": request}),
            );
            key
        });
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());

        let reduce = ReduceOperation::new(vec![0], ReductionKind::Sum)
            .with_output_sharding(Sharding::replicated(mesh, 1))
            .unwrap();
        let repeated = printed_definition(input, ArrayOperation::Reduce(reduce));
        assert_eq!(repeated.semantic_key().unwrap(), keys[1]);
    }

    #[test]
    fn test_kernel_definition_semantic_key_custom_attribute_kinds() {
        // Similar display text must not collapse distinct attribute types.
        for (attribute, rendering, expected) in [
            (CustomCallAttribute::String("true".to_owned()), r#""true""#, json!({"String": "true"})),
            (CustomCallAttribute::Boolean(true), "true", json!({"Boolean": true})),
            (CustomCallAttribute::String("1".to_owned()), r#""1""#, json!({"String": "1"})),
            (CustomCallAttribute::I32(1), "1i32", json!({"I32": 1})),
            (CustomCallAttribute::I64(1), "1", json!({"I64": 1})),
            (CustomCallAttribute::Bytes(vec![0, 255]), "bytes [00, ff]", json!({"Bytes": [0, 255]})),
            (
                CustomCallAttribute::String("bytes [00, ff]".to_owned()),
                r#""bytes [00, ff]""#,
                json!({"String": "bytes [00, ff]"}),
            ),
        ] {
            assert_eq!(custom_call_attributes(attribute, rendering), json!([["value", expected]]));
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_custom_attribute_bits() {
        // NaN payloads of the same width display identically but retain distinct IEEE bits in the key.
        for bits in [0x7fc0_0001, 0x7fc0_0002] {
            let attribute = CustomCallAttribute::F32(f32::from_bits(bits));
            assert_eq!(custom_call_attributes(attribute, "NaNf32"), json!([["value", {"F32": bits}]]));
        }
        for bits in [0x7ff8_0000_0000_0001, 0x7ff8_0000_0000_0002] {
            let attribute = CustomCallAttribute::F64(f64::from_bits(bits));
            assert_eq!(custom_call_attributes(attribute, "NaN"), json!([["value", {"F64": bits}]]));
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_exact_extension_payload() {
        let keys = [0, 1, 256, u32::MAX].map(|payload| {
            let extension = TestExtension::HiddenKey { key: payload, exact: true };
            let definition = extension_definition(extension);
            let key = definition.semantic_key().unwrap();
            let document = key_document(&key);
            let mut expected = b"test.hidden_key_extension\0v1\0".to_vec();
            expected.extend_from_slice(&payload.to_le_bytes());

            assert_eq!(operation_key(&document, 0), &json!({"Extension": expected}));
            assert_eq!(definition.clone().semantic_key(), Ok(key.clone()));
            key
        });
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
    }

    #[test]
    fn test_kernel_definition_semantic_key_extension_dimension_identities() {
        // Renaming either grid extent leaves its identity intact, even when both extents have the same name.
        let rows = grid_extension_key(["rows", "columns"], 0);
        let columns = grid_extension_key(["rows", "columns"], 1);
        assert_eq!(rows, grid_extension_key(["height", "width"], 0));
        assert_eq!(columns, grid_extension_key(["height", "width"], 1));
        assert_eq!(rows, grid_extension_key(["extent", "extent"], 0));
        assert_eq!(columns, grid_extension_key(["extent", "extent"], 1));
        assert_ne!(rows, columns);
    }

    #[test]
    fn test_kernel_definition_semantic_key_extension_payload_identities() {
        let bounds = DimensionBounds::non_negative(Some(8)).unwrap();
        let first = DimensionVariable::new("extent", bounds);
        let second = DimensionVariable::new("extent", bounds);
        let rows = DimensionVariable::new("rows", bounds);
        let columns = DimensionVariable::new("columns", bounds);
        let shared = payload_extension_key(&first, &first);
        let independent = payload_extension_key(&first, &second);

        assert_ne!(shared, independent);
        assert_eq!(shared, payload_extension_key(&rows, &rows));
        assert_eq!(independent, payload_extension_key(&rows, &columns));
    }

    #[test]
    fn test_kernel_definition_semantic_key_rejects_extension_without_exact_identity() {
        for key in [1, 2] {
            let extension = TestExtension::HiddenKey { key, exact: false };
            let error = TypeError::invalid(format!(
                "kernel extension `{}` has no exact semantic identity contract",
                extension.name(),
            ));
            assert_eq!(extension_definition(extension).semantic_key(), Err(error));
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_attached_composite() {
        let operation = CompositeOperation::from_rule_regions(CompositeJvpRule::Absent, false);
        let first = scalar_operation_definition(ArrayIrOperation::Composite(operation.clone()));
        let repeated = scalar_operation_definition(ArrayIrOperation::Composite(operation.clone()));
        let parameterized = scalar_operation_definition(ArrayIrOperation::Composite(
            operation.with_non_differentiated_count(1).unwrap(),
        ));
        let key = first.semantic_key().unwrap();

        assert_eq!(key, repeated.semantic_key().unwrap());
        assert_ne!(key, parameterized.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key_named_composite() {
        // A named composite takes its identity from its key even across independent registrations.
        let first = named_composite(true.into());
        let second = named_composite(true.into());
        let other = named_composite(false.into());
        assert_ne!(first.definition().id(), second.definition().id());

        let key = named_composite_key(&first);
        assert_eq!(key, named_composite_key(&second));
        assert_ne!(key, named_composite_key(&other));
    }

    #[test]
    fn test_kernel_definition_semantic_key_named_composite_attributes() {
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
            let first = named_composite_key(&named_composite(left.clone()));
            assert_eq!(first, named_composite_key(&named_composite(left)));
            assert_ne!(first, named_composite_key(&named_composite(right)));
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_named_member_composite() {
        let first = named_member_composite();
        let second = named_member_composite();
        assert_ne!(first.definition().id(), second.definition().id());

        let [first, second] = [&first, &second].map(|rules| {
            let operation = ArrayOperation::Composite(CompositeOperation::new(rules.reference()));
            scalar_operation_definition(operation.into()).semantic_key().unwrap()
        });
        assert_eq!(first, second);
    }

    #[test]
    fn test_kernel_definition_semantic_key_rejects_unnamed_retained_rules() {
        let rules = CustomRuleRegistration::new(
            CustomRuleDefinition::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new("retained"),
        );
        let member_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<Array, ArrayOperation<Array>>::new("member"));

        let operation = ArrayIrOperation::Composite(CompositeOperation::new(rules.reference()));
        let member = ArrayOperation::Composite(CompositeOperation::new(member_rules.reference()));
        let expected = Err(TypeError::invalid(format!(
            "`{COMPOSITE_OPERATION_NAME}` operations with retained rules have no semantic key encoding, because the \
             identity of their rules is local to the process",
        )));
        assert_eq!(scalar_operation_definition(operation).semantic_key(), expected);
        assert_eq!(scalar_operation_definition(member.into()).semantic_key(), expected);
    }

    #[test]
    fn test_kernel_definition_semantic_key_rejects_composite_transpose() {
        let scalar = ArrayType::scalar(DataType::F32);
        let rules = CustomRuleRegistration::new(
            CustomRuleDefinition::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new("retained"),
        );
        let retained = CompositeTransposeOperation::new(
            rules.reference(),
            0,
            vec![scalar.clone().into()],
            vec![scalar.clone().into()],
        );
        let retained = scalar_operation_definition(ArrayIrOperation::CompositeTranspose(retained));
        let member_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<Array, ArrayOperation<Array>>::new("member"));
        let member =
            CompositeTransposeOperation::new(member_rules.reference(), 0, vec![scalar.clone()], vec![scalar.clone()]);
        let lifted = scalar_operation_definition(ArrayOperation::CompositeTranspose(member).into());

        let expected = Err(TypeError::invalid(format!(
            "`{COMPOSITE_TRANSPOSE_OPERATION_NAME}` operations with retained rules have no semantic key encoding, \
             because the identity of their rules is local to the process",
        )));
        assert_eq!(retained.semantic_key(), expected);
        assert_eq!(lifted.semantic_key(), expected);

        // Even an attached backward rule represents an unresolved reverse mode obligation.
        let attached =
            CompositeTransposeOperation::from_backward_region(0, vec![scalar.clone().into()], vec![scalar.into()]);
        let attached = scalar_operation_definition(ArrayIrOperation::CompositeTranspose(attached));
        assert_eq!(
            attached.semantic_key(),
            Err(TypeError::invalid(format!(
                "`{COMPOSITE_TRANSPOSE_OPERATION_NAME}` operations have no semantic key encoding",
            ))),
        );
    }

    #[test]
    fn test_kernel_definition_semantic_key_rejects_rematerialize() {
        // Lifting a policy from the array family preserves its process-local identity.
        let expected = Err(TypeError::invalid(format!(
            "`{REMATERIALIZE_OPERATION_NAME}` operations have no semantic key encoding, because the identity of their \
             residual policies is local to the process",
        )));
        let array_operation = ArrayIrOperation::from(ArrayOperation::Rematerialize(RematerializeOperation::new(
            ResidualPolicyReference::new(NothingSavable),
        )));

        assert_eq!(scalar_operation_definition(array_operation).semantic_key(), expected);
        let array_ir_operation =
            ArrayIrOperation::Rematerialize(RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable)));
        assert_eq!(scalar_operation_definition(array_ir_operation).semantic_key(), expected);
    }

    #[test]
    fn test_kernel_definition_semantic_key_ignores_grid_axis_names() {
        let axis = GridAxis::parallel(2);
        let unnamed = single_axis_definition(axis.clone());
        let rows = single_axis_definition(axis.clone().with_name("rows").unwrap());
        let columns = single_axis_definition(axis.with_name("columns").unwrap());
        let restored = KernelDefinition::from_source(rows.to_source().unwrap()).unwrap();
        assert_eq!(restored.operation().grid().axes()[0].name(), Some("rows"));

        let key = rows.semantic_key().unwrap();
        assert_eq!(key, unnamed.semantic_key().unwrap());
        assert_eq!(key, columns.semantic_key().unwrap());
        assert_ne!(key, single_axis_definition(GridAxis::sequential(2)).semantic_key().unwrap());
        assert_ne!(key, single_axis_definition(GridAxis::parallel(3)).semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key_ignores_dimension_names() {
        let row = mapped_definition("row");
        let column = mapped_definition("column");
        assert_ne!(row.to_source().unwrap(), column.to_source().unwrap());
        assert_eq!(row.semantic_key().unwrap(), column.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key_ignores_provenance() {
        let provenance = Provenance::scope(ProvenanceScope::new("copy"), Provenance::unknown());
        let copy = copy_definition();
        let scoped = copy_definition_with_provenance(Some(provenance.clone()));
        let restored = KernelDefinition::from_source(scoped.to_source().unwrap()).unwrap();
        let instructions = restored.body().entry_region().instructions();

        assert_eq!(instructions[0].provenance(), &provenance);
        assert_eq!(instructions[1].provenance(), &provenance);
        assert_eq!(copy.body().entry_region().instructions()[0].provenance(), &Provenance::unknown());
        assert_eq!(scoped.semantic_key().unwrap(), copy.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key_nested_call() {
        let original = nested_definition(BoundaryPolicy::InBounds, 1f32);
        let changed_body = nested_definition(BoundaryPolicy::InBounds, 2f32);
        let changed_call = nested_definition(BoundaryPolicy::Masked, 1f32);
        let key = original.semantic_key().unwrap();
        assert_ne!(changed_body.semantic_key().unwrap(), key);
        assert_ne!(changed_call.semantic_key().unwrap(), key);
    }

    #[test]
    fn test_kernel_definition_semantic_key_call() {
        let call = CallOperation::new(0);
        let first = scalar_operation_definition(ArrayIrOperation::Call(call.clone()));
        let repeated = scalar_operation_definition(ArrayIrOperation::Call(call.clone()));
        assert_eq!(first.semantic_key().unwrap(), repeated.semantic_key().unwrap());

        // Explicit device assignments tie a call to runtime state.
        let logical = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical, vec![Device::new(0, 0)]).unwrap();
        let placed = scalar_operation_definition(ArrayIrOperation::Call(call.with_function_mesh(&mesh)));
        assert_eq!(
            placed.semantic_key(),
            Err(TypeError::invalid(format!("serialization does not support `{CALL_OPERATION_NAME}`"))),
        );
    }

    #[test]
    fn test_kernel_definition_semantic_key_specialization() {
        let dynamic = dynamic_definition("tiles", 4, true);
        let specialized = dynamic.specialize_grid(&[2, 2]).unwrap();
        let prefetched = prefetch_definition();
        let bound = prefetched.specialize_prefetch(&[Array::scalar(2i32).unwrap()]).unwrap();

        assert_ne!(dynamic.semantic_key().unwrap(), specialized.semantic_key().unwrap());
        assert_ne!(prefetched.semantic_key().unwrap(), bound.semantic_key().unwrap());
        roundtrip(&specialized);
        roundtrip(&bound);
    }

    #[test]
    fn test_kernel_definition_semantic_key_guard_boundary() {
        // A semantic string stays significant even beyond the source string budget.
        let prefix = "x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES);
        let first = guarded_definition(&format!("{prefix}a")).semantic_key().unwrap();
        let second = guarded_definition(&format!("{prefix}b")).semantic_key().unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn test_kernel_definition_semantic_key_format() {
        // After the first release, changing these bytes requires a `KERNEL_KEY_VERSION` bump.
        let definition = mapped_definition("row");
        let document = indoc! {r#"
            {"version":1,"variables":[{"name":"","lower":0,"upper":2},{"name":"","lower":0,"upper":2},
            {"name":"","lower":0,"upper":2}],"call":{"grid":[{"extent":{"Static":2},"name":null,
            "execution":"Parallel"}],"parameters":[{"type":{"data_type":"F32","shape":[{"Static":2}],
            "layout":null,"memory":"Device","sharding":null},"access":"WriteOnly",
            "mapping":{"regions":[{"atoms":[{"Variable":{"Dimension":{"Dynamic":0}}},
            {"Constant":{"Dimension":{"extent":1}}},{"Variable":{"Dimension":{"Dynamic":1}}}],"inputs":[0],
            "outputs":[2],"instructions":[{"operation":{"Dimension":{"Wire":{"Mul":{"left":{"Dynamic":0},
            "right":{"Static":1}}}}},"reference_transforms":[],"inputs":[0,1],"outputs":[2],"regions":[],
            "provenance":{"nodes":["Unknown"],"root":0}}]}],"entry":0},"block_shape":[1],
            "boundary_policy":"InBounds"}],"coordinates":[{"Dynamic":2}],"prefetch":[]},
            "body":{"regions":[{"atoms":[{"Variable":{"Reference":{"data_type":"F32","shape":[{"Static":1}],
            "layout":null,"memory":"Device","sharding":null}}},{"Variable":{"Dimension":{"Dynamic":2}}},
            {"Constant":{"Array":{"type":{"data_type":"F32","shape":[{"Static":1}],"layout":null,
            "memory":"Device","sharding":null},"bytes":"0000c03f"}}}],"inputs":[0,1],"outputs":[],
            "instructions":[{"operation":{"Portable":{"Wire":"ReferenceWrite"}},"reference_transforms":[{
            "input_index":0,"transforms":[]}],"inputs":[0,2],"outputs":[],"regions":[],
            "provenance":{"nodes":["Unknown"],"root":0}}]}],"entry":0}}
        "#}
        .replace('\n', "");

        assert_eq!(definition.semantic_key().unwrap(), format!("kernel key 1\n{document}"));
    }

    #[test]
    fn test_kernel_definition_semantic_key_reference_transforms() {
        let first = viewed_read_definition(
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
            None,
        );
        let second = viewed_read_definition(
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) },
            None,
        );

        assert_ne!(first.semantic_key().unwrap(), second.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_semantic_key_tile_store() {
        // The same transformed tile store can replace or add when the caller supplies an initialized destination.
        let mut source = serde_json::to_value(tile_definition(true)).unwrap();
        source["call"]["parameters"][1]["access"] = json!("ReadWrite");
        let store = serde_json::from_value::<KernelDefinition>(source.clone()).unwrap();
        let key = store.semantic_key().unwrap();
        assert_eq!(
            operation_key(&key_document(&key), 1),
            &json!({"Wire": {"TileStore": {
                "block_shape": [1], "boundary_policy": "InBounds", "requires_runtime_assertion": false,
            }}}),
        );

        // Version 1 omitted the update mode. Its tile stores still replace the destination.
        let mut legacy = source.clone();
        legacy["version"] = json!(1);
        let restored = serde_json::from_value::<KernelDefinition>(legacy).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), key);
        assert_eq!(serde_json::to_value(restored).unwrap(), source);

        let mut keys = vec![key];
        for mode in ["AtomicAdd", "ReduceSum"] {
            source["body"]["regions"][0]["instructions"][1]["operation"]["TileStore"]["mode"] = json!(mode);
            let definition = serde_json::from_value::<KernelDefinition>(source.clone()).unwrap();
            let key = roundtrip(&definition).semantic_key().unwrap();
            assert!(!keys.contains(&key));
            keys.push(key);
        }
    }

    #[test]
    fn test_kernel_definition_semantic_key_window_mask() {
        // A body that stores under the validity mask of its output differs from one that stores under a constant mask.
        let [constant, window] = [false, true].map(|window_mask| {
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::whole_array(
                        ArrayType::new_static(DataType::I32, [2]),
                        KernelParameterAccess::WriteOnly,
                    )
                    .unwrap(),
                ],
            )
            .unwrap();

            let mut builder = TestBuilder::new();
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
            definition.semantic_key().unwrap()
        });
        assert_ne!(constant, window);
        assert_eq!(operation_key(&key_document(&window), 0), &json!({"Wire": {"WindowMask": {"transforms": []}}}));
    }

    #[test]
    fn test_kernel_definition_semantic_key_guard_identities() {
        let shared = coordinate_guard_key(["extent"; 2], true);
        let independent = coordinate_guard_key(["extent"; 2], false);
        assert_ne!(shared, independent);
        assert_eq!(shared, coordinate_guard_key(["rows"; 2], true));
        assert_eq!(independent, coordinate_guard_key(["rows", "columns"], false));
    }

    #[test]
    fn test_kernel_definition_semantic_key_array_guard_identities() {
        let shared = array_guard_key(["extent"; 2], true);
        let independent = array_guard_key(["extent"; 2], false);
        assert_ne!(shared, independent);
        assert_eq!(shared, array_guard_key(["rows"; 2], true));
        assert_eq!(independent, array_guard_key(["rows", "columns"], false));
    }

    #[test]
    fn test_kernel_definition_semantic_key_guard_identity_scopes() {
        // Declared identities are local to each guard. Retained coordinates belong to the surrounding call.
        let key = scoped_guard_key(false, [0, 0]);
        assert_eq!(key, scoped_guard_key(true, [0, 0]));
        assert_ne!(key, scoped_guard_key(false, [0, 1]));
    }

    #[test]
    fn test_kernel_definition_loop_pipeline_stages() {
        /// Swapping the two hints changes the schedule while preserving the arithmetic of both loops.
        #[kernel(crate = "crate")]
        fn count<const FIRST: usize, const SECOND: usize>(#[output(data_type = U32, shape = [])] output: &mut Array) {
            let mut total = 0u32;
            #[bound(4)]
            #[pipeline(stages = FIRST)]
            while true {
                total += 1u32;
            }

            #[bound(4)]
            #[pipeline(stages = SECOND)]
            while true {
                total += 2u32;
            }
            output.store(total);
        }

        let first = count::definition::<1, 3>().unwrap();
        let second = count::definition::<3, 1>().unwrap();
        assert_eq!(first.semantic_key().unwrap(), second.semantic_key().unwrap());

        let decoded = roundtrip(&first);
        let hints = decoded.loop_pipeline_stages().collect::<Vec<_>>();
        let [(left, one), (right, three)] = hints[..] else { panic!("expected two loop hints") };
        assert!(left < right);
        assert_eq!((one.get(), three.get()), (1, 3));
        assert_eq!(second.loop_pipeline_stages().collect::<Vec<_>>(), [(left, three), (right, one)]);
    }

    #[test]
    fn test_kernel_definition_serialize() {
        let definition = literal_definition(Array::scalar(-0.0f32).unwrap());
        let source = definition.to_source().unwrap();
        assert_eq!(serde_json::to_vec(&definition).unwrap(), serde_json::to_vec(&source).unwrap());
    }

    #[test]
    fn test_kernel_definition_serialize_unsupported_operation() {
        assert_eq!(
            serde_json::to_vec(&guarded_definition("value")).unwrap_err().to_string(),
            format!("kernel source serialization does not support `{GUARD_OPERATION_NAME}`"),
        );
    }

    #[test]
    fn test_kernel_definition_deserialize() {
        let definition = copy_definition();
        let bytes = serde_json::to_vec(&definition.to_source().unwrap()).unwrap();
        let decoded = serde_json::from_slice::<KernelDefinition>(&bytes).unwrap();
        assert_eq!(decoded.operation().to_string(), definition.operation().to_string());
        assert_eq!(decoded.semantic_key().unwrap(), definition.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_definition_deserialize_schema() {
        let mut wire = serde_json::to_value(copy_definition()).unwrap();
        wire["version"] = json!(3);
        assert_eq!(
            serde_json::from_value::<KernelDefinition>(wire).unwrap_err().to_string(),
            "unsupported kernel source schema version 3",
        );
    }

    #[test]
    fn test_kernel_definition_deserialize_sharded_body() {
        // The print consumes the sharded value, so the simplified program still has to serialize its placement.
        let sharding = vector_sharding("x", 2, MeshAxisType::Explicit);
        let decoded = roundtrip(&sharded_definition(Some(sharding.clone())));
        let input_type = decoded.body().entry_region().atoms()[0].r#type();
        let expected = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
        assert_eq!(input_type.as_ref(), &ArrayIrType::Array(expected));
    }

    #[test]
    fn test_kernel_definition_deserialize_gather() {
        let decoded = roundtrip(&gather_definition(vector_gather()));
        let input = Array::vector(vec![1f32, 2.0]).unwrap();
        let indices = Array::matrix(1, 1, vec![1i32]).unwrap();
        assert_eq!(decoded.interpret(vec![input, indices], 1), Ok(vec![Array::vector(vec![2f32]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_deserialize_memory_operations() {
        let matrix = ArrayType::new_static(DataType::I32, [2, 2]);
        let row = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(matrix, KernelParameterAccess::ReadWrite).unwrap(),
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
    fn test_kernel_definition_deserialize_prefetch() {
        let definition = prefetch_definition();
        let decoded = roundtrip(&definition);
        assert_eq!(decoded.operation().prefetch_types(), &[ArrayType::scalar(DataType::I32)]);

        // Both mappings use the same identities for the coordinate and the prefetched index.
        let parameters = decoded.operation().parameters();
        let inputs = parameters[0].mapping().program().input_types();
        assert_eq!(inputs, parameters[1].mapping().program().input_types());
        assert_ne!(inputs[0], inputs[1]);

        let table = Array::vector(vec![10i32, 20, 30, 40, 50, 60]).unwrap();
        let block_index = Array::scalar(2i32).unwrap();
        assert_eq!(decoded.interpret(vec![table, block_index], 1), Ok(vec![Array::vector(vec![52i32, 62]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_deserialize_tiled_layout() {
        let tiled_type = ArrayType::new_static(DataType::F32, [2, 4])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![Tile::new(vec![TileDimension::Sized(2)])])));
        let decoded = roundtrip(&read_definition(tiled_type.clone()));
        assert_eq!(decoded.operation().parameters()[0].r#type().as_ref(), &tiled_type);
    }

    #[test]
    fn test_kernel_definition_deserialize_low_precision_literals() {
        let bf16_array = Array::vector(vec![bf16::from_f32(-0.0), bf16::from_f32(1.5)]).unwrap();
        let f8_array = Array::vector(vec![f8e4m3fn::from_bits(0x80), f8e4m3fn::from_f64(1.5).unwrap()]).unwrap();
        let i4_array = Array::vector(vec![i4::new(-8).unwrap(), i4::new(-1).unwrap(), i4::new(7).unwrap()]).unwrap();

        for literal in [bf16_array, f8_array, i4_array] {
            let definition = literal_definition(literal.clone());
            let decoded = roundtrip(&definition);
            let output = decoded.interpret(vec![], DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS).unwrap();
            assert_eq!(output.len(), 1);
            assert_eq!(output[0].r#type(), literal.r#type());
            assert_eq!(output[0].logical_bytes(), literal.logical_bytes());
        }
    }

    #[test]
    fn test_kernel_definition_deserialize_tiled_loop() {
        let left = Array::matrix(2, 3, vec![1f32, 2., 3., 4., 5., 6.]).unwrap();
        let right = Array::matrix(3, 3, vec![1f32, 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
        let definition = tiled_matmul::definition(&left.r#type(), &right.r#type()).unwrap();
        let decoded = roundtrip(&definition);
        let expected = Array::matrix(2, 3, vec![30f32, 36., 42., 66., 81., 96.]).unwrap();

        assert_eq!(
            decoded.interpret(vec![left, right], DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS),
            Ok(vec![expected]),
        );
        assert_eq!(decoded.body().regions().len(), definition.body().regions().len());
        assert_eq!(
            decoded.body().entry_region().instructions()[0].provenance(),
            definition.body().entry_region().instructions()[0].provenance(),
        );

        // Version 1 used the same JSON record for a loop without a pipeline hint.
        let mut legacy = serde_json::to_value(&definition).unwrap();
        legacy["version"] = json!(1);
        let restored = serde_json::from_value::<KernelDefinition>(legacy).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(restored.to_source().unwrap().version(), KERNEL_SOURCE_VERSION);
    }

    #[test]
    fn test_kernel_definition_deserialize_shared_regions() {
        // Shared region attachments preserve DAG sharing and dynamic reference transform bindings.
        let shared_call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [2, 2]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let mut branch = TestBuilder::new();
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

        let mut shared_body = TestBuilder::new();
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
    }

    #[test]
    fn test_kernel_definition_deserialize_dynamic_layout() {
        let layout = Layout::Strided(StridedLayout::new(vec![4]));
        let definition = dynamic_broadcast_definition(Some(layout.clone()));
        let decoded = roundtrip(&definition);
        let axis = &decoded.operation().grid().axes()[0];

        assert_eq!(axis.execution(), GridExecution::Sequential);
        let variable = axis.extent().variable().unwrap();
        assert_eq!(variable.name(), "programs");
        assert_eq!(variable.bounds(), DimensionBounds::new(2, Some(3)).unwrap());

        // The broadcast result is sized by the reconstructed coordinate, which is distinct from the grid extent.
        let coordinate = decoded.operation().coordinate_types()[0].dimension().clone();
        let expected = ArrayType::new(DataType::F32, Shape::new(vec![coordinate])).with_layout(layout);
        let output = decoded.body().entry_region().atoms()[2].r#type();
        assert_eq!(output.as_ref(), &ArrayIrType::Array(expected));
    }
}
