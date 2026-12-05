//! Deterministic semantic keys for [`Program`]s and [`Operation`](crate::Operation)s.
//!
//! A semantic key is a structural record of everything that decides what a program computes, and of nothing else. Two
//! programs with equal keys can share derived state, such as a compiled kernel, across processes. A key is therefore
//! a one-way encoding. It is serialized and hashed, and it is never decoded.
//!
//! Keys reuse the wire records of the [`serialization`](crate::programs::serialization) module for every construct
//! that has one, so that a field added to a wire record is part of the key without further work. They differ from
//! a transport document in three ways:
//!
//!   - Diagnostic metadata is projected out. Nominal [`DimensionVariable`]s are numbered in first-occurrence order and
//!     lose their names, and [`Provenance`](crate::programs::provenance::Provenance) is replaced by an unknown origin.
//!   - The resource budgets of transport documents are not enforced, because a key is produced from a trusted in-memory
//!     program and is not parsed back.
//!   - Operations that have no wire record can still have a key record. [`SemanticKeyOperation`] is the extension point
//!     through which an operation family supplies those records.

use serde::Serialize;

use crate::arrays::DimensionVariable;
use crate::parameters::Parameterized;
use crate::programs::identities::TypeIdentityRenaming;
use crate::programs::programs::Program;
use crate::programs::references::ReferenceAccessOperation;
use crate::programs::serialization::{
    ProgramDocument, SerializableOperation, SerializableValue, SerializationEncoder, SerializationError,
    SerializedDimensionVariable, encode_program_document,
};

/// Stateful encoder for one semantic key. It owns a [`SerializationEncoder`] that numbers nominal [`DimensionVariable`]
/// identities in occurrence order without their diagnostic names and that enforces no transport budget. Every record of
/// a key that has a wire form is encoded through [`Self::encoder`], so that all records of one key share one identity
/// table.
#[derive(Clone, Debug)]
pub struct SemanticKeyEncoder {
    /// Wire encoder that produces the records that keys share with transport documents.
    encoder: SerializationEncoder,
}

impl SemanticKeyEncoder {
    /// Creates a new [`SemanticKeyEncoder`] with an empty identity table.
    #[inline]
    pub fn new() -> Self {
        Self { encoder: SerializationEncoder::for_semantic_key() }
    }

    /// Returns the [`SerializationEncoder`] that encodes the wire records of this key.
    #[inline]
    pub fn encoder(&mut self) -> &mut SerializationEncoder {
        &mut self.encoder
    }

    /// Returns a [`TypeIdentityRenaming`] that maps every registered [`DimensionVariable`] to a fresh variable with the
    /// same bounds and the canonical name `dimension_{index}`. Key records that fall back to a rendering of a payload
    /// apply it first, so that the rendering does not depend on diagnostic names.
    pub fn canonical_renaming(&self) -> TypeIdentityRenaming<DimensionVariable> {
        let mut renaming = TypeIdentityRenaming::new();
        for (index, variable) in self.encoder.ordered_identities().iter().enumerate() {
            renaming
                .insert(variable.clone(), DimensionVariable::new(format!("dimension_{index}"), variable.bounds()))
                .unwrap();
        }
        renaming
    }

    /// Consumes this encoder and returns its nominal dimension variable table in registration order. The entries carry
    /// bounds only, because diagnostic names are projected out of semantic keys.
    #[inline]
    pub fn into_variables(self) -> Vec<SerializedDimensionVariable> {
        self.encoder.into_variables()
    }
}

impl Default for SemanticKeyEncoder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// [`SerializableOperation`] family whose operation payloads have semantic key records over [`SerializableValue`] `V`.
/// A family implements this trait alongside [`SerializableOperation`]. Payloads that have a wire record normally use it
/// as their key record, and the remaining payloads supply a record of their own or report that they have no key.
pub trait SemanticKeyOperation<V: SerializableValue>: SerializableOperation<V> {
    /// Semantic key record of operation payloads in this family.
    type Key: Serialize;

    /// Encodes this operation payload into its semantic key record using the instruction's `input_types` and `encoder`.
    fn encode_operation_key(
        &self,
        input_types: &[V::Type],
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<Self::Key, SerializationError>;
}

/// Semantic key of a [`Program`] over the [`SerializableValue`] family `V` and the [`SemanticKeyOperation`] family `O`.
/// It is the [`ProgramDocument`] that a transport document also uses, with key records in the operation position.
pub type ProgramKey<V, O> = ProgramDocument<
    <V as SerializableValue>::TypeWire,
    <V as SerializableValue>::Wire,
    <O as SemanticKeyOperation<V>>::Key,
    <O as ReferenceAccessOperation>::Transform,
>;

impl<V: SerializableValue, O: SemanticKeyOperation<V>, Input: Parameterized<V>, Output: Parameterized<V>>
    Program<V, O, Input, Output>
{
    /// Encodes this [`Program`] into its [`ProgramKey`] using `encoder`. The key is independent of the diagnostic names
    /// of [`DimensionVariable`]s and of instruction provenance, and it preserves region sharing and arena order.
    #[inline]
    pub fn encode_semantic_key(
        &self,
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<ProgramKey<V, O>, SerializationError> {
        encode_program_document(self, encoder, SemanticKeyEncoder::encoder, O::encode_operation_key)
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, DataType, Dimension,
        DimensionBounds, Shape,
    };
    use crate::operations::AddOperation;
    use crate::parameters::Placeholder;
    use crate::programs::builders::ProgramBuilder;
    use crate::programs::provenance::{Provenance, ProvenanceScope};

    use super::*;

    type TestProgram =
        Program<ArrayIrValue<Array>, ArrayIrOperation<Array>, Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>;

    /// Builds a program that adds a vector whose extent is a fresh [`DimensionVariable`] named `extent_name` to
    /// itself `addition_count` times, attaching a provenance scope named `scope_name` to each addition.
    fn doubling_program(extent_name: &str, scope_name: &str, addition_count: usize) -> TestProgram {
        let extent = DimensionVariable::new(extent_name, DimensionBounds::positive(Some(8)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let mut value = builder
            .add_input(ArrayIrType::Array(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))));
        for _ in 0..addition_count {
            value = builder
                .add_instruction(
                    ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                    vec![],
                    vec![value, value],
                    Some(Provenance::scope(ProvenanceScope::new(scope_name), Provenance::unknown())),
                )
                .unwrap()[0];
        }
        builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![value],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap()
    }

    #[test]
    fn test_semantic_key_encoder() {
        let bounds = DimensionBounds::new(2, Some(8)).unwrap();
        let first = DimensionVariable::new("first", bounds);
        let second = DimensionVariable::new("second", DimensionBounds::positive(None).unwrap());

        // Identities are numbered in first-occurrence order and shared by every record of one key.
        let mut encoder = SemanticKeyEncoder::default();
        assert_eq!(encoder.encoder().identity(&second), Ok(0));
        assert_eq!(encoder.encoder().identity(&first), Ok(1));
        assert_eq!(encoder.encoder().identity(&second), Ok(0));

        // Canonical renaming replaces diagnostic names with positions and preserves bounds.
        let renaming = encoder.canonical_renaming();
        let renamed_first = renaming.target(&first).unwrap();
        let renamed_second = renaming.target(&second).unwrap();
        assert_eq!(renamed_first.name(), "dimension_1");
        assert_eq!(renamed_first.bounds(), bounds);
        assert_eq!(renamed_second.name(), "dimension_0");
        assert_eq!(renamed_second.bounds(), second.bounds());

        // The variable table carries bounds only.
        assert_eq!(
            encoder.into_variables(),
            vec![SerializedDimensionVariable::new("", 1, None), SerializedDimensionVariable::new("", 2, Some(8))],
        );
    }

    #[test]
    fn test_program_encode_semantic_key() {
        // Diagnostic names of dimension variables and instruction provenance do not affect the key.
        let program = doubling_program("extent", "outer", 1);
        let mut encoder = SemanticKeyEncoder::new();
        let key = program.encode_semantic_key(&mut encoder).unwrap();
        let mut renamed_encoder = SemanticKeyEncoder::new();
        let renamed_key = doubling_program("renamed", "inner", 1).encode_semantic_key(&mut renamed_encoder).unwrap();
        assert_eq!(key, renamed_key);
        assert_eq!(encoder.into_variables(), renamed_encoder.into_variables());

        // Programs that compute different results have different keys.
        let longer_key = doubling_program("extent", "outer", 2).encode_semantic_key(&mut SemanticKeyEncoder::new());
        assert_ne!(key, longer_key.unwrap());

        // A key uses the document layout of the wire form, with key records in the operation position.
        assert_eq!(
            serde_json::to_string_pretty(&key).unwrap(),
            indoc! {r#"
            {
              "regions": [
                {
                  "atoms": [
                    {
                      "Variable": {
                        "Array": {
                          "data_type": "F32",
                          "shape": [
                            {
                              "Dynamic": 0
                            }
                          ],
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
                          "shape": [
                            {
                              "Dynamic": 0
                            }
                          ],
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
                  "outputs": [
                    1
                  ],
                  "instructions": [
                    {
                      "operation": {
                        "Array": {
                          "Wire": "Add"
                        }
                      },
                      "reference_transforms": [],
                      "inputs": [
                        0,
                        0
                      ],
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
                    }
                  ]
                }
              ],
              "entry": 0
            }"#},
        );
    }
}
