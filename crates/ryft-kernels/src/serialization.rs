//! Contains checked, format independent serialization of portable kernel source.
//!
//! This module turns a [`KernelDefinition`] into a versioned wire representation and back, so that a kernel can be
//! stored, cached, or sent to another process and reconstructed there exactly. [`KernelDefinition::to_source`] encodes
//! a definition as an opaque [`KernelSource`], and [`KernelDefinition::from_source`] validates and reconstructs one.
//! Both report a typed [`KernelSerializationError`]. The [`Serialize`] and [`Deserialize`] implementations of
//! [`KernelDefinition`] are thin wrappers over these functions that convert the error into a `serde` error message, so
//! a [`KernelSource`] can be written in any `serde` format and decoded separately when the caller needs the typed
//! error.
//!
//! # Source Model
//!
//! A [`KernelSource`] wraps the shared serialization infrastructure of `ryft-core` (i.e., [`SerializationEncoder`],
//! [`SerializationDecoder`], [`SerializedDimensionVariable`], and [`SerializedProgram`]) together with the colocated wire
//! representations of [`Grid`](crate::grids::Grid), [`BlockMapping`](crate::mappings::BlockMapping),
//! [`KernelParameter`](crate::calls::KernelParameter), [`KernelCallOperation`], and [`KernelOperation`].
//!
//!   - Each nominal [`DimensionVariable`](ryft_core::DimensionVariable) is recorded once with its bounds in a shared
//!     identity table spanning the call metadata, every parameter mapping program, and every region of the body.
//!     Symbolic dimensions index that table directly and reconstruct one fresh variable per entry.
//!   - Mapping programs serialize as [`SerializedProgram`]s over [`ArrayIrOperation`](ryft_core::ArrayIrOperation), and the
//!     kernel body serializes as a [`SerializedProgram`] over [`KernelOperation`], preserving shared region edges, exact
//!     literal bytes, instruction provenance, and canonical reference access transform paths.
//!   - Portable operations delegate to [`SerializedArrayIrOperation`](ryft_core::SerializedArrayIrOperation), while
//!     kernel memory and tile operations use their colocated wire records and revalidate omitted runtime window checks
//!     against the reconstructed input types.
//!   - Runtime device placements, dynamically shaped arrays with explicit layouts, nested kernel calls, kernel
//!     extensions, and valid definitions that exceed the transport record, string, depth, or literal budgets fail with
//!     [`KernelSerializationError::Unsupported`].
//!
//! # Semantic Keys and Schema Version
//!
//! [`KernelDefinition::semantic_key`] encodes a separate, one-way family of records with the same envelope. A key
//! reuses the wire record of every construct that has one, projects out diagnostic provenance, nominal variable
//! names, and grid axis names, ignores transport size budgets, and holds structural key records for nested kernel
//! calls, kernel extensions, custom calls, composites, and guards, which have no wire record. A key is serialized and
//! compared, and it is never decoded.
//!
//! Every [`KernelSource`] records its schema version, which is independent of [`KERNEL_KEY_VERSION`]. Deserializing a
//! [`KernelSource`] performs bounded structural decoding only, and [`KernelDefinition::from_source`] rejects any
//! schema version other than the current one with [`KernelSerializationError::Schema`].

use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, SerializedProgram, deserialize_bounded_records,
};
use ryft_core::{
    Array, ArrayIrValue, Program, ProgramError, ProgramKey, SemanticKeyEncoder, SerializedDimensionVariable, TypeError,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::calls::{
    KERNEL_KEY_VERSION, KernelCallOperation, KernelCallOperationKey, KernelDefinition, KernelError,
    SerializedKernelCallOperation,
};
use crate::operations::{KernelExtension, KernelOperation, NoKernelExtension};

// TODO(eaplatanios): Review this module.

/// Errors admitting or reconstructing a portable serialized kernel.
///
/// Lower-level [`SerializationError`]s from `ryft-core` convert into the corresponding schema, unsupported feature,
/// invalid source, or [`ProgramError`] variants of this enum.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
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
const KERNEL_SOURCE_VERSION: u32 = 1;

/// Versioned wire representation of one [`KernelDefinition`].
///
/// A source is produced by [`KernelDefinition::to_source`] and consumed by [`KernelDefinition::from_source`].
/// Deserializing a source performs only bounded structural decoding (i.e., checking record shapes and collection size
/// budgets), while [`KernelDefinition::from_source`] validates the schema version, resolves indices, reconstructs
/// programs, and reports a typed [`KernelSerializationError`] for every rejected source.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(serialize = "", deserialize = ""))]
pub struct KernelSource<Extension: KernelExtension = NoKernelExtension> {
    /// Schema version that the source was written with.
    version: u32,

    /// Canonical identity table of every nominal [`DimensionVariable`](ryft_core::DimensionVariable) in the source.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    variables: Vec<SerializedDimensionVariable>,

    /// Serialized kernel call metadata.
    call: SerializedKernelCallOperation,

    /// Serialized kernel body program.
    body: SerializedProgram<ArrayIrValue<Array>, KernelOperation<Extension>>,
}

impl<Extension: KernelExtension> KernelSource<Extension> {
    /// Encodes `definition` using a single shared [`SerializationEncoder`].
    fn encode(definition: &KernelDefinition<Extension>) -> Result<Self, SerializationError> {
        let mut encoder = SerializationEncoder::new();
        let call = definition.operation().encode(&mut encoder)?;
        let body = definition.body().encode(&mut encoder)?;
        Ok(Self { version: KERNEL_SOURCE_VERSION, variables: encoder.into_variables(), call, body })
    }
}

impl KernelSource {
    /// Validates the schema version and reconstructs and validates a [`KernelDefinition`].
    fn decode(self) -> Result<KernelDefinition, KernelSerializationError> {
        if self.version != KERNEL_SOURCE_VERSION {
            return Err(KernelSerializationError::Schema { version: self.version });
        }
        let decoder = SerializationDecoder::from_variables(self.variables)?;
        let call = KernelCallOperation::decode(self.call, &decoder)?;
        let body = Program::<ArrayIrValue<Array>, KernelOperation, _, _>::decode(self.body, &decoder)?;
        Ok(KernelDefinition::new(call, body)?)
    }
}

impl<Extension: KernelExtension> std::fmt::Debug for KernelSource<Extension> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("KernelSource").field("version", &self.version).finish_non_exhaustive()
    }
}

impl KernelDefinition {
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
        Ok(KernelSource::encode(self)?)
    }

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
        source.decode()
    }
}

impl Serialize for KernelDefinition {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.to_source().map_err(serde::ser::Error::custom)?.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for KernelDefinition {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::from_source(KernelSource::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Semantic key of one [`KernelDefinition`]. It has the envelope of a [`KernelSource`] with key records in place of
/// wire records, so that one identity table spans the call record, every mapping program, and the body.
#[derive(Serialize)]
#[serde(bound(serialize = ""))]
struct KernelKey<Extension: KernelExtension> {
    /// Schema version of the envelope, which is that of a [`KernelSource`].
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
        Ok(Self { version: KERNEL_SOURCE_VERSION, variables: encoder.into_variables(), call, body })
    }
}

/// Encodes the [`KernelDefinition::semantic_key`] of `definition`, which consists of the header
/// `kernel key {KERNEL_KEY_VERSION}` and a line break followed by the compact JSON serialization of the [`KernelKey`]
/// of `definition`.
///
/// # Errors
///
/// Returns a [`TypeError`] when the body contains a reference constant, an extension without an exact semantic
/// identity, or an operation whose identity is local to the process (e.g., `rematerialize` operations, `composite`
/// calls with retained rules that are not named composites, and `composite_transpose` carriers).
pub(crate) fn encode_semantic_key<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
) -> Result<String, TypeError> {
    let key = KernelKey::encode(definition).map_err(|error| match error {
        SerializationError::Type(error) | SerializationError::Program(ProgramError::Type(error)) => error,
        error => TypeError::invalid(error.to_string()),
    })?;
    let key = serde_json::to_string(&key).map_err(|error| TypeError::invalid(error.to_string()))?;
    Ok(format!("kernel key {KERNEL_KEY_VERSION}\n{key}"))
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::programs::serialization::MAXIMUM_SERIALIZED_RECORDS;
    use ryft_core::{
        AddOperation, ArrayIrOperation, ArrayIrType, ArrayOperation, ArrayReferenceTransform,
        ArrayReferenceTransformIndex, ArrayType, BroadcastOperation, ConditionOperation, ConstantOperation, Context,
        DataType, Dimension, DimensionBounds, DimensionValue, DimensionVariable, DynamicBroadcastOperation,
        EffectClass, GatherDimensionNumbers, GatherOperation, GuardOperation, Layout, LogicalMesh,
        MAX_DIMENSION_EXTENT, MeshAxis, MeshAxisType, Placeholder, PrintOperation, ProgramBuilder,
        ReferenceAccessOperation, ReferenceReadOperation, ReferenceSwapOperation, ReferenceWriteOperation, Shape,
        Sharding, StridedLayout, Tile, TileDimension, TiledLayout, Typed, ZeroOperation, bf16, f8e4m3fn, i4,
    };
    use ryft_macros::kernel;

    use crate::authoring::{MappingExpression, ParameterWindow, mapped_call, whole_array_parameter};
    use crate::calls::KernelParameter;
    use crate::grids::{Grid, GridAxis, GridExecution};
    use crate::indexing::{TileLoadOperation, TileStoreOperation};
    use crate::interpretation::DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
    use crate::mappings::{BlockMappingError, BoundaryPolicy};
    use crate::memory::{
        AsyncCopyOperation, MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedStoreOperation,
        MaskedSwapOperation, ScratchOperation, WaitOperation, WindowMaskOperation,
    };
    use crate::operations::tests::TestExtension;
    use crate::validation::KernelParameterAccess;

    use super::*;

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
            Grid::new(vec![]).unwrap(),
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
            Grid::new(vec![]).unwrap(),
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
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![parameter]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[0].context().bind(ReferenceReadOperation::new(), vec![], &[references[0].clone()])?;
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_kernel_serialization_error() {
        assert_eq!(
            KernelSerializationError::Schema { version: 999 }.to_string(),
            "unsupported kernel source schema version 999",
        );
        assert_eq!(
            KernelSerializationError::from(SerializationError::unsupported("`sin`")).to_string(),
            "kernel source serialization does not support `sin`",
        );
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
        assert_eq!(format!("{source:?}"), format!("KernelSource {{ version: {KERNEL_SOURCE_VERSION}, .. }}"));
        assert_eq!(serde_json::to_vec(&source).unwrap(), serde_json::to_vec(&definition).unwrap());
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
            Grid::new(vec![]).unwrap(),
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
            KernelSerializationError::Unsupported { feature: "`guard`".to_owned() },
        );
        assert_eq!(
            serde_json::to_vec(&definition).unwrap_err().to_string(),
            "kernel source serialization does not support `guard`",
        );

        // Nested kernel calls are key-only and rejected in transport mode. The outer body writes the result of the
        // nested call, which writes a constant.
        let output_call = || {
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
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
            KernelSerializationError::Unsupported { feature: "nested `kernel_call`".to_owned() },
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

        let scalar = ArrayType::scalar(DataType::F32);
        let strided = scalar.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        let error = KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(
            "strided layout rank 1 does not match array rank 0",
        )));
        assert_eq!(whole(strided).to_source().map(|_| ()), Err(error.clone()));
        assert_eq!(read(&whole(scalar), vec![4]), Err(error));

        let vector = ArrayType::new_static(DataType::F32, [3]);
        let strided = vector.clone().with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX])));
        let error = KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(
            "physical storage span for array type `f32[3][layout=strided{9223372036854775807}]` cannot be represented",
        )));
        assert_eq!(whole(strided).to_source().map(|_| ()), Err(error.clone()));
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
            let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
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
                message: "operation `reference_read` reference transforms require 2 inputs but the instruction has 1"
                    .to_owned(),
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
        // Regression check: a crafted `KernelSource` declaring 0 outputs on `reference_swap` must return a typed
        // `KernelSerializationError::Invalid` rather than panicking during boundary or reference analysis.
        let scalar = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
                message: "operation `reference_swap` produces 1 outputs but the instruction declares 0".to_owned(),
            },
        );

        // Likewise, an ill-typed `add` over incompatible operands or a mismatched output atom type must fail cleanly.
        let add_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(scalar, KernelParameterAccess::WriteOnly).unwrap(),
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
                message: "operation `add` output 0 has type `f32[]` but the instruction output atom has type `i32[]`"
                    .to_owned(),
            },
        );

        let mut incompatible_inputs_wire = serde_json::to_value(&add_definition).unwrap();
        incompatible_inputs_wire["body"]["regions"][0]["atoms"][2]["Variable"]["Array"]["data_type"] =
            serde_json::json!("I32");
        let incompatible_inputs_source = serde_json::from_value::<KernelSource>(incompatible_inputs_wire).unwrap();
        assert!(matches!(
            KernelDefinition::from_source(incompatible_inputs_source),
            Err(KernelSerializationError::Invalid { .. } | KernelSerializationError::Program(_)),
        ));
    }

    #[test]
    fn test_kernel_definition_from_source_key_only_records_and_sharded_roundtrip() {
        // `GatherOperation` and sharded body values roundtrip through `to_source`, forged sharded parameter types are
        // rejected by `KernelParameter::new`, and semantic keys, whose operation records are key records, are rejected
        // by `KernelSource` deserialization.
        let gather = GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0], vec![0]), vec![1]);
        let gather_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::F32, [2]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(ArrayType::new_static(DataType::I32, [1, 1]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(ArrayType::new_static(DataType::F32, [1]), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let gather_definition: KernelDefinition = KernelDefinition::trace(gather_call, |(references, _)| {
            let context = references[0].context();
            let input = context.bind(ReferenceReadOperation::new(), vec![], &[references[0].clone()])?.remove(0);
            let indices = context.bind(ReferenceReadOperation::new(), vec![], &[references[1].clone()])?.remove(0);
            let result = context.bind(ArrayOperation::Gather(gather), vec![], &[input, indices])?.remove(0);
            context.bind(ReferenceWriteOperation::new(), vec![], &[references[2].clone(), result])?;
            Ok(())
        })
        .unwrap();
        let decoded_gather = roundtrip(&gather_definition);
        assert_eq!(decoded_gather.semantic_key().unwrap(), gather_definition.semantic_key().unwrap());

        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1);
        let sharded_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(sharding.clone()).unwrap();
        let mut sharded_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let sharded_const =
            sharded_body.add_constant(ArrayIrValue::Array(Array::from_elements(sharded_type, &[1.0f32, 2.0]).unwrap()));
        sharded_body
            .add_instruction(ArrayOperation::Add(AddOperation::new()), vec![], vec![sharded_const, sharded_const], None)
            .unwrap();
        let sharded_body_definition = KernelDefinition::new(
            KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap(),
            sharded_body.build(vec![], vec![], vec![]).unwrap(),
        )
        .unwrap();
        let decoded_sharded_body = roundtrip(&sharded_body_definition);
        assert_eq!(decoded_sharded_body.semantic_key().unwrap(), sharded_body_definition.semantic_key().unwrap());

        let mut forged_sharded_param = serde_json::to_value(&gather_definition).unwrap();
        forged_sharded_param["call"]["parameters"][0]["type"]["sharding"] = serde_json::to_value(&sharding).unwrap();
        assert!(matches!(
            KernelDefinition::from_source(serde_json::from_value(forged_sharded_param).unwrap()),
            Err(KernelSerializationError::Kernel(_)),
        ));

        let scalar = ArrayType::scalar(DataType::F32);
        let print_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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

        let mut ext_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
        ext_builder
            .add_instruction(
                KernelOperation::Extension(TestExtension::HiddenKey { key: 7, exact: true }),
                vec![],
                vec![],
                None,
            )
            .unwrap();
        let ext_definition = KernelDefinition::new(
            KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap(),
            ext_builder.build(vec![], vec![], vec![]).unwrap(),
        )
        .unwrap();
        let ext_document = serde_json::to_string(&KernelKey::encode(&ext_definition).unwrap()).unwrap();
        let error = serde_json::from_str::<KernelSource<TestExtension>>(&ext_document).unwrap_err();
        assert!(error.to_string().contains("unknown variant `Extension`"));
    }

    #[test]
    fn test_kernel_definition_source_tile_window_checks() {
        let definition = |refined: bool| {
            let matrix = ArrayType::new_static(DataType::F32, [2, 4]);
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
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
            Some(KernelSerializationError::Program(ProgramError::Type(TypeError::invalid(
                "`tile_load` was constructed without a runtime window check but these input types require one",
            )))),
        );
    }

    #[test]
    fn test_kernel_definition_serialize_kernel_memory_operations() {
        let matrix = ArrayType::new_static(DataType::I32, [2, 2]);
        let row = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
            Ok(vec![Array::matrix(2, 2, vec![1i32, 2, 13, 24]).unwrap()])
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
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::I32, [2, 2]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let branch_ref = branch.add_input(shared_call.parameters()[0].body_type());
        let branch_idx = branch.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::I64)));
        branch
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Dynamic,
                }]),
                vec![],
                vec![branch_ref, branch_idx],
                None,
            )
            .unwrap();
        let branch = branch
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let mut shared_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let root_ref = shared_body.add_input(shared_call.parameters()[0].body_type());
        let index = shared_body.add_constant(ArrayIrValue::Array(Array::scalar(1i64).unwrap()));
        let predicate = shared_body.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let branch_id = shared_body.import_region(branch.entry_region_ref());
        shared_body
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch_id, branch_id],
                vec![predicate, root_ref, index],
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
                message: "operation `broadcast` output 0 has type `f32[program_0]` but the instruction output atom \
                          has type `f32[program_0][layout=strided{4}]`"
                    .to_owned(),
            }),
        );
    }
}
