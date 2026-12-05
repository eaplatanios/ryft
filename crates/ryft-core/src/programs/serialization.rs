//! Checked, format-independent serialization infrastructure for [`Program`]s, [`Type`]s, [`Value`]s, and
//! [`Operation`](crate::Operation)s. This module provides the shared wire vocabulary, resource budgets, nominal
//! [`DimensionVariable`] identity tables, and region arena encoding and decoding used by Ryft's transport documents.
//! Value and operation families participate by implementing [`SerializableValue`] and [`SerializableOperation`]
//! alongside their canonical definitions.
//!
//! [`SerializationEncoder`] produces a portable document that can be sent across processes and reconstructed through
//! [`SerializationDecoder`]. It preserves diagnostic metadata such as [`Provenance`] and nominal variable names,
//! enforces the record, string, literal, provenance depth, and region depth budgets, and rejects features outside the
//! portable schema with [`SerializationError::Unsupported`]. Every wire record that it produces can be decoded.
//! Deterministic cache keys are a separate, one-way encoding that is built by the
//! [`keys`](crate::programs::keys) module on top of the same wire records.
//!
//! # Untrusted Input Validation
//!
//! Decoding treats wire data as untrusted input. It trusts no index, size, or type that a document states, and it
//! derives again every fact that sealing a [`Program`] relies on.
//!
//!   - Bounded `serde` helpers stop at the element, string byte, and literal byte limits while parsing, so that one
//!     oversized field fails before it is materialized. The cumulative record budget is charged after parsing, as
//!     each payload is decoded.
//!   - Nominal [`DimensionVariable`] bounds and static extents are checked against [`MAX_DIMENSION_EXTENT`], and each
//!     entry in the identity table mints one fresh variable shared across all occurrences of its index.
//!   - [`Program::decode`] validates region indices, topological attachment order, region Directed Acyclic
//!     Graph (DAG) nesting depth, atom indices, reference access transform descriptors, attached [`RegionInterface`]s,
//!     and inferred instruction output types before sealing the arena through [`Program::new`].
//!
//! Decoding stops at the checks of sealing and of type inference. It does not run the reference lifetime and reference
//! boundary checks of [`ProgramBuilder::add_instruction`](crate::ProgramBuilder::add_instruction), so a decoded
//! [`Program`] has the standing of one that was rebuilt through
//! [`ProgramBuilder::add_instruction_unchecked`](crate::ProgramBuilder::add_instruction_unchecked).
//! Reference misuse in it (e.g., an access that follows a consuming one) is reported by
//! [`ReferenceAnalysis`](crate::ReferenceAnalysis) when a transform first needs it.

use std::cell::Cell;
use std::collections::HashMap;
use std::marker::PhantomData;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::arrays::{DimensionBounds, DimensionVariable, Layout, MAX_DIMENSION_EXTENT, Sharding};
use crate::parameters::{Parameterized, Placeholder};
use crate::programs::ProgramError;
use crate::programs::atoms::{Atom, AtomId};
use crate::programs::identities::{TypeIdentityPosition, TypeIdentityRenaming};
use crate::programs::instructions::Instruction;
use crate::programs::programs::Program;
use crate::programs::provenance::{Provenance, SerializedProvenance};
use crate::programs::references::{ReferenceAccessOperation, validated_reference_access_descriptors};
use crate::programs::regions::{Region, RegionArena, RegionId, RegionInterface, RegionRef};
use crate::programs::types::{Type, TypeError, Typed};
use crate::programs::values::Value;

/// Errors produced while encoding or decoding serialized programs, types, values, and operations.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SerializationError {
    #[error("serialization does not support {feature}")]
    Unsupported { feature: String },

    #[error("invalid serialized program: {message}")]
    Invalid { message: String },

    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Type(#[from] TypeError),
}

impl SerializationError {
    /// Creates a [`SerializationError::Unsupported`] error naming the unsupported `feature`.
    #[inline]
    pub fn unsupported<F: Into<String>>(feature: F) -> Self {
        Self::Unsupported { feature: feature.into() }
    }

    /// Creates a [`SerializationError::Invalid`] error describing a malformed serialized payload with `message`.
    #[inline]
    pub fn invalid<M: Into<String>>(message: M) -> Self {
        Self::Invalid { message: message.into() }
    }
}

/// Default budget of a [`SerializationEncoder`] or [`SerializationDecoder`] for the total physical
/// storage bytes of the literals in one transport document, including layout holes and tile padding. Refer to
/// [`SerializationEncoder::with_maximum_literal_bytes`] and [`SerializationDecoder::with_maximum_literal_bytes`]
/// for how to replace it.
pub const MAXIMUM_SERIALIZED_LITERAL_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of records permitted in a single collection of a transport document, and default budget of a
/// [`SerializationEncoder`] or [`SerializationDecoder`] for the records of one whole document. The bound on a single
/// collection is fixed, because it is enforced while a document is parsed, before any decoder sees it. Refer to
/// [`SerializationEncoder::with_maximum_records`] and [`SerializationDecoder::with_maximum_records`] for how to
/// replace the budget of a document.
pub const MAXIMUM_SERIALIZED_RECORDS: usize = 1_000_000;

/// Maximum UTF-8 byte length permitted for a single serialized string in a transport document.
pub const MAXIMUM_SERIALIZED_STRING_BYTES: usize = 64 * 1024;

/// Maximum nesting depth permitted for diagnostic [`Provenance`] trees in a transport document.
pub const MAXIMUM_SERIALIZED_PROVENANCE_DEPTH: usize = 128;

/// Maximum nesting depth permitted for attached [`Region`]s in a [`Program`] Directed Acyclic Graph (DAG).
pub const MAXIMUM_SERIALIZED_REGION_DEPTH: usize = 128;

/// Maximum number of nested [`Tile`](crate::Tile)s permitted in a serialized [`TiledLayout`](crate::TiledLayout). Every
/// nested tile can add a physical dimension, and addressing a tiled array costs time that grows with the cube of the
/// nesting depth, so untrusted documents cannot be allowed to nest tiles up to the record budget.
pub const MAXIMUM_SERIALIZED_LAYOUT_TILES: usize = 16;

/// Deserializes a sequence of at most [`MAXIMUM_SERIALIZED_RECORDS`] elements without trusting the deserializer's
/// reported size hint when allocating.
#[inline]
pub fn deserialize_bounded_records<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    deserialize_bounded_collection::<_, _, MAXIMUM_SERIALIZED_RECORDS>(deserializer)
}

/// Deserializes a sequence of at most `LIMIT` elements without trusting the deserializer's reported size hint when
/// allocating. [`deserialize_bounded_records`] is the instance of this function for [`MAXIMUM_SERIALIZED_RECORDS`].
#[inline]
pub fn deserialize_bounded_collection<'de, D: Deserializer<'de>, T: Deserialize<'de>, const LIMIT: usize>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    Ok(BoundedCollection::<T, LIMIT>::deserialize(deserializer)?.0)
}

/// Deserializes a UTF-8 string of at most [`MAXIMUM_SERIALIZED_STRING_BYTES`] bytes.
#[inline]
pub fn deserialize_bounded_string<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    Ok(BoundedString::deserialize(deserializer)?.0)
}

/// Deserializes an optional UTF-8 string whose value, when present, has at most [`MAXIMUM_SERIALIZED_STRING_BYTES`]
/// bytes.
#[inline]
pub fn deserialize_bounded_optional_string<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    Ok(Option::<BoundedString>::deserialize(deserializer)?.map(|value| value.0))
}

/// Deserializes a sequence of at most [`MAXIMUM_SERIALIZED_RECORDS`] UTF-8 strings, each of at most
/// [`MAXIMUM_SERIALIZED_STRING_BYTES`] bytes.
#[inline]
pub fn deserialize_bounded_strings<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    let strings = BoundedCollection::<BoundedString, MAXIMUM_SERIALIZED_RECORDS>::deserialize(deserializer)?;
    Ok(strings.0.into_iter().map(|value| value.0).collect())
}

/// Serialization helpers for the bytes of one literal. Human-readable formats carry the bytes as one lowercase
/// hexadecimal string, which is several times smaller than a sequence of numbers, and every other format carries
/// them as a native byte string. Parsing does not bound the bytes, because it cannot see the literal budget of the
/// [`SerializationDecoder`](super::SerializationDecoder), which is charged when the literal is decoded. Refer to
/// [`SerializationDecoder::reserve_literal_bytes`](super::SerializationDecoder::reserve_literal_bytes) for more
/// information.
pub(crate) mod literal_bytes {
    use serde::{Deserializer, Serializer};

    /// Lowercase hexadecimal digits in value order.
    const HEXADECIMAL_DIGITS: &[u8; 16] = b"0123456789abcdef";

    /// Serializes `bytes` as a lowercase hexadecimal string in human-readable formats and as a byte string otherwise.
    pub(crate) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        if !serializer.is_human_readable() {
            return serializer.serialize_bytes(bytes);
        }
        let mut digits = String::with_capacity(2 * bytes.len());
        for byte in bytes {
            digits.push(char::from(HEXADECIMAL_DIGITS[usize::from(byte >> 4)]));
            digits.push(char::from(HEXADECIMAL_DIGITS[usize::from(byte & 0x0f)]));
        }
        serializer.serialize_str(&digits)
    }

    /// Deserializes bytes from a hexadecimal string in human-readable formats and from a byte string otherwise.
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        if deserializer.is_human_readable() {
            deserializer.deserialize_str(Visitor)
        } else {
            deserializer.deserialize_byte_buf(Visitor)
        }
    }

    /// Visitor that reads the bytes of one literal.
    struct Visitor;

    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = Vec<u8>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("the bytes of a literal")
        }

        fn visit_str<E: serde::de::Error>(self, digits: &str) -> Result<Self::Value, E> {
            let digits = digits.as_bytes();
            if !digits.len().is_multiple_of(2) {
                return Err(E::custom("serialized literal has an odd number of hexadecimal digits"));
            }
            let value = |digit: u8| match digit {
                b'0'..=b'9' => Ok(digit - b'0'),
                b'a'..=b'f' => Ok(digit - b'a' + 10),
                _ => {
                    Err(E::custom("serialized literal contains a character that is not a lowercase hexadecimal digit"))
                }
            };
            digits.as_chunks::<2>().0.iter().map(|pair| Ok((value(pair[0])? << 4) | value(pair[1])?)).collect()
        }

        fn visit_bytes<E: serde::de::Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
            Ok(bytes.to_vec())
        }

        fn visit_byte_buf<E: serde::de::Error>(self, bytes: Vec<u8>) -> Result<Self::Value, E> {
            Ok(bytes)
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
            // Formats without a native byte string present the bytes as a sequence. Start from an empty vector so
            // that an untrusted size hint cannot force a large allocation before any element is read.
            let mut bytes = Vec::new();
            while let Some(byte) = sequence.next_element()? {
                bytes.push(byte);
            }
            Ok(bytes)
        }
    }
}

/// Bit-exact [`f32`] serialization helper that encodes values by their IEEE 754 `u32` bit patterns. It has no
/// deserialization counterpart because only semantic key records, which are never decoded, hold [`f32`] values.
pub(crate) mod f32_bits {
    use serde::Serializer;

    /// Serializes `value` as its IEEE 754 `u32` bit pattern.
    #[inline]
    pub(crate) fn serialize<S: Serializer>(value: &f32, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(value.to_bits())
    }
}

/// Bit-exact [`f64`] serialization helpers that encode values by their IEEE 754 `u64` bit patterns.
pub(crate) mod f64_bits {
    use serde::{Deserialize, Deserializer, Serializer};

    /// Serializes `value` as its IEEE 754 `u64` bit pattern.
    #[inline]
    pub(crate) fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u64(value.to_bits())
    }

    /// Deserializes an [`f64`] from its IEEE 754 `u64` bit pattern.
    #[inline]
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        u64::deserialize(deserializer).map(f64::from_bits)
    }
}

/// Bit-exact `Vec<f32>` serialization helper that encodes elements by their IEEE 754 `u32` bit patterns. Refer to the
/// documentation of [`f32_bits`] for why it has no deserialization counterpart.
pub(crate) mod f32_vec_bits {
    use serde::Serializer;

    /// Serializes `values` as a sequence of IEEE 754 `u32` bit patterns.
    #[inline]
    pub(crate) fn serialize<S: Serializer>(values: &[f32], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(values.iter().map(|value| value.to_bits()))
    }
}

/// Bit-exact `Vec<f64>` serialization helper that encodes elements by their IEEE 754 `u64` bit patterns. Refer to the
/// documentation of [`f32_bits`] for why it has no deserialization counterpart.
pub(crate) mod f64_vec_bits {
    use serde::Serializer;

    /// Serializes `values` as a sequence of IEEE 754 `u64` bit patterns.
    #[inline]
    pub(crate) fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(values.iter().map(|value| value.to_bits()))
    }
}

// TODO(eaplatanios): Review from here onwards.

/// Wire record for one nominal [`DimensionVariable`] entry in a document's shared identity table. [`DimensionVariable`]
/// uses this explicit table record rather than deriving [`Serialize`] and [`Deserialize`] directly because each table
/// slot must mint exactly one shared allocation referenced by index across the document, semantic keys project out the
/// diagnostic `name`, and bound validation runs in [`SerializationDecoder::from_variables`] after envelope schema
/// version checks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerializedDimensionVariable {
    /// Diagnostic name of the variable, which is empty in semantic keys.
    #[serde(deserialize_with = "deserialize_bounded_string")]
    name: String,

    /// Inclusive lower bound of the variable.
    lower: usize,

    /// Exclusive upper bound of the variable, or [`None`] when unbounded.
    upper: Option<usize>,
}

impl SerializedDimensionVariable {
    /// Creates a new [`SerializedDimensionVariable`] record from its diagnostic `name` and bounds.
    #[inline]
    pub fn new<N: Into<String>>(name: N, lower: usize, upper: Option<usize>) -> Self {
        Self { name: name.into(), lower, upper }
    }
}

/// Stateful encoder that interns nominal [`DimensionVariable`] identities in occurrence order and enforces transport
/// resource budgets across one document.
#[derive(Clone, Debug)]
pub struct SerializationEncoder {
    /// Whether this encoder produces a portable transport document, which enforces the resource budgets and keeps
    /// diagnostic names and provenance. It is `false` only for the encoder that a
    /// [`SemanticKeyEncoder`](crate::programs::keys::SemanticKeyEncoder) owns.
    portable: bool,

    /// Assigned table index for each registered [`DimensionVariable`].
    identities: HashMap<DimensionVariable, usize>,

    /// Serialized variable descriptors in table order.
    variables: Vec<SerializedDimensionVariable>,

    /// Record budget of a portable document.
    maximum_records: usize,

    /// Cumulative number of records validated in a portable document.
    total_records: usize,

    /// Literal storage budget of a portable document, in bytes.
    maximum_literal_bytes: usize,

    /// Cumulative physical literal bytes reserved in a portable document.
    literal_bytes: usize,
}

impl SerializationEncoder {
    /// Creates a new [`SerializationEncoder`] for a portable transport document, with an empty identity table, a
    /// record budget of [`MAXIMUM_SERIALIZED_RECORDS`], and a literal budget of [`MAXIMUM_SERIALIZED_LITERAL_BYTES`].
    #[inline]
    pub fn new() -> Self {
        Self {
            portable: true,
            identities: HashMap::new(),
            variables: Vec::new(),
            maximum_records: MAXIMUM_SERIALIZED_RECORDS,
            total_records: 0,
            maximum_literal_bytes: MAXIMUM_SERIALIZED_LITERAL_BYTES,
            literal_bytes: 0,
        }
    }

    /// Creates a new [`SerializationEncoder`] for a semantic key, with an empty identity table. It enforces no resource
    /// budget and projects out diagnostic names and provenance, because neither can affect what a key identifies.
    #[inline]
    pub(crate) fn for_semantic_key() -> Self {
        Self { portable: false, ..Self::new() }
    }

    /// Returns this [`SerializationEncoder`] with the record budget of its document replaced by `maximum_records`
    /// (e.g., [`usize::MAX`] for a document that only trusted readers decode). A single collection stays bounded by
    /// [`MAXIMUM_SERIALIZED_RECORDS`] whatever the budget is, and a reader needs a decoder with at least the same
    /// budget (refer to [`SerializationDecoder::with_maximum_records`]).
    #[inline]
    pub fn with_maximum_records(mut self, maximum_records: usize) -> Self {
        self.maximum_records = maximum_records;
        self
    }

    /// Returns this [`SerializationEncoder`] with the literal budget of its document replaced by
    /// `maximum_literal_bytes` (e.g., [`usize::MAX`] for a document that only trusted readers decode). A reader needs a
    /// decoder with at least the same budget (refer to [`SerializationDecoder::with_maximum_literal_bytes`]).
    #[inline]
    pub fn with_maximum_literal_bytes(mut self, maximum_literal_bytes: usize) -> Self {
        self.maximum_literal_bytes = maximum_literal_bytes;
        self
    }

    /// Returns whether this encoder produces a portable transport document. Refer to the documentation of
    /// [`Self::for_semantic_key`] for what the other kind of encoder skips.
    #[inline]
    pub(crate) const fn is_portable(&self) -> bool {
        self.portable
    }

    /// Returns the serialized nominal dimension variables registered so far, in table order.
    #[inline]
    pub fn variables(&self) -> &[SerializedDimensionVariable] {
        &self.variables
    }

    /// Returns the record budget of the document of this encoder, which [`Self::validate_records`] enforces.
    #[inline]
    pub const fn maximum_records(&self) -> usize {
        self.maximum_records
    }

    /// Returns the literal budget of the document of this encoder in bytes, which [`Self::reserve_literal_bytes`]
    /// enforces.
    #[inline]
    pub const fn maximum_literal_bytes(&self) -> usize {
        self.maximum_literal_bytes
    }

    /// Validates and accumulates the `count` records of one collection against [`Self::maximum_records`]. The
    /// collection itself must also fit [`MAXIMUM_SERIALIZED_RECORDS`], which parsing enforces for every collection
    /// whatever the budget of the reader is.
    pub fn validate_records(&mut self, count: usize) -> Result<(), SerializationError> {
        if !self.portable {
            return Ok(());
        }
        let maximum_records = self.maximum_records;
        self.total_records = self
            .total_records
            .checked_add(count)
            .filter(|&total| total <= maximum_records)
            .ok_or_else(|| SerializationError::unsupported(format!("record count exceeding {maximum_records}")))?;
        if count > MAXIMUM_SERIALIZED_RECORDS {
            return Err(SerializationError::unsupported(format!(
                "collection of more than {MAXIMUM_SERIALIZED_RECORDS} records",
            )));
        }
        Ok(())
    }

    /// Validates that `value` does not exceed [`MAXIMUM_SERIALIZED_STRING_BYTES`].
    pub fn validate_string(&self, value: &str) -> Result<(), SerializationError> {
        if self.portable && value.len() > MAXIMUM_SERIALIZED_STRING_BYTES {
            return Err(SerializationError::unsupported(format!(
                "string byte length {} exceeding {MAXIMUM_SERIALIZED_STRING_BYTES}",
                value.len(),
            )));
        }
        Ok(())
    }

    /// Validates the tile nesting of `layout` against [`MAXIMUM_SERIALIZED_LAYOUT_TILES`] and charges its nested
    /// records against the transport budget.
    pub(crate) fn validate_layout(&mut self, layout: &Layout) -> Result<(), SerializationError> {
        if self.portable
            && let Layout::Tiled(layout) = layout
            && layout.tiles().len() > MAXIMUM_SERIALIZED_LAYOUT_TILES
        {
            return Err(SerializationError::unsupported(format!(
                "tiled layout with more than {MAXIMUM_SERIALIZED_LAYOUT_TILES} tiles",
            )));
        }
        self.validate_records(layout.record_count())
    }

    /// Validates the mesh axis names and charges the nested records of `sharding` against the transport budget.
    pub(crate) fn validate_sharding(&mut self, sharding: &Sharding) -> Result<(), SerializationError> {
        for axis in sharding.mesh().axes() {
            self.validate_string(axis.name())?;
        }
        self.validate_records(sharding.record_count())
    }

    /// Reserves `bytes` of physical literal storage against [`Self::maximum_literal_bytes`].
    pub fn reserve_literal_bytes(&mut self, bytes: usize) -> Result<(), SerializationError> {
        if !self.portable {
            return Ok(());
        }
        let maximum_literal_bytes = self.maximum_literal_bytes;
        self.literal_bytes = self
            .literal_bytes
            .checked_add(bytes)
            .filter(|&total| total <= maximum_literal_bytes)
            .ok_or_else(|| {
                SerializationError::unsupported(format!("literal storage exceeding {maximum_literal_bytes} bytes"))
            })?;
        Ok(())
    }

    /// Returns the sequential table index of `variable`, registering it on first encounter. The diagnostic name is
    /// validated with [`Self::validate_string`], the bounds are checked against [`MAX_DIMENSION_EXTENT`], and inserting
    /// a new variable counts one record toward [`Self::validate_records`].
    pub fn identity(&mut self, variable: &DimensionVariable) -> Result<usize, SerializationError> {
        if let Some(&index) = self.identities.get(variable) {
            return Ok(index);
        }

        // Validate the variable's diagnostic name and bound widths for a portable document, or project out the
        // diagnostic name for a semantic key so that variable naming never affects cache keys.
        let bounds = variable.bounds();
        let name = if self.portable {
            self.validate_string(variable.name())?;
            if bounds.lower() > MAX_DIMENSION_EXTENT {
                return Err(SerializationError::unsupported(format!(
                    "dimension bound {} exceeding backend width",
                    bounds.lower(),
                )));
            }
            if let Some(upper) = bounds.upper()
                && (upper < 1 || upper - 1 > MAX_DIMENSION_EXTENT)
            {
                return Err(SerializationError::unsupported(format!(
                    "dimension bound {upper} exceeding backend width"
                )));
            }
            variable.name().to_owned()
        } else {
            String::new()
        };

        // Charge one record for the new identity table entry and record its sequential index.
        self.validate_records(1)?;
        let index = self.variables.len();
        self.variables.push(SerializedDimensionVariable::new(name, bounds.lower(), bounds.upper()));
        self.identities.insert(variable.clone(), index);
        Ok(index)
    }

    /// Runs `encode` against a fresh local identity table while keeping this encoder's cumulative budgets, and restores
    /// the outer identity table before returning.
    ///
    /// Operations with locally scoped declared identities (e.g., [`GuardOperation`](crate::operations::GuardOperation))
    /// use this helper so that their local identities are numbered independently of the surrounding document.
    pub fn with_local_identities<T, F>(
        &mut self,
        encode: F,
    ) -> Result<(Vec<SerializedDimensionVariable>, T), SerializationError>
    where
        F: FnOnce(&mut Self) -> Result<T, SerializationError>,
    {
        // Swap out the document-level identity tables while keeping `total_records` and `literal_bytes` active so local
        // encodings still count toward the enclosing document's budgets, then restore the outer tables unconditionally.
        let identities = std::mem::take(&mut self.identities);
        let variables = std::mem::take(&mut self.variables);
        let result = encode(self);
        let local_variables = std::mem::replace(&mut self.variables, variables);
        self.identities = identities;
        Ok((local_variables, result?))
    }

    /// Consumes this encoder and returns its serialized nominal dimension variable table in registration order.
    #[inline]
    pub fn into_variables(self) -> Vec<SerializedDimensionVariable> {
        self.variables
    }
}

impl Default for SerializationEncoder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Stateful decoder that resolves nominal [`DimensionVariable`] table indices and enforces cumulative record and
/// literal budgets across one document.
#[derive(Debug)]
pub struct SerializationDecoder {
    /// Reconstructed nominal [`DimensionVariable`]s in table order.
    variables: Vec<DimensionVariable>,

    /// Record budget of the document.
    maximum_records: usize,

    /// Cumulative records validated while decoding the document.
    total_records: Cell<usize>,

    /// Literal storage budget of the document, in bytes.
    maximum_literal_bytes: usize,

    /// Cumulative physical storage bytes reserved for decoded literals.
    literal_bytes: Cell<usize>,
}

impl SerializationDecoder {
    /// Creates a new [`SerializationDecoder`] over existing `variables`, with nothing charged yet against its record
    /// budget of [`MAXIMUM_SERIALIZED_RECORDS`] and its literal budget of [`MAXIMUM_SERIALIZED_LITERAL_BYTES`].
    #[inline]
    pub fn new(variables: Vec<DimensionVariable>) -> Self {
        Self {
            variables,
            maximum_records: MAXIMUM_SERIALIZED_RECORDS,
            total_records: Cell::new(0),
            maximum_literal_bytes: MAXIMUM_SERIALIZED_LITERAL_BYTES,
            literal_bytes: Cell::new(0),
        }
    }

    /// Reconstructs one fresh [`DimensionVariable`] per entry in `variables` after validating the table size and
    /// verifying that every bound is representable within [`MAX_DIMENSION_EXTENT`].
    pub fn from_variables(variables: Vec<SerializedDimensionVariable>) -> Result<Self, SerializationError> {
        // Charge the variable table itself against the document record budget before reconstructing entries.
        let mut decoder = Self::new(Vec::new());
        decoder.validate_records(variables.len())?;

        // Validate each entry's bounds against `DimensionBounds::new` and the backend extent limit, then mint one
        // fresh `DimensionVariable` allocation per table slot so every reference to the same table index shares that
        // reconstructed identity.
        decoder.variables = variables
            .into_iter()
            .map(|variable| {
                if variable.lower > MAX_DIMENSION_EXTENT {
                    return Err(SerializationError::invalid(format!(
                        "dimension bound {} exceeds backend width",
                        variable.lower,
                    )));
                }
                let bounds = DimensionBounds::new(variable.lower, variable.upper)
                    .map_err(|error| SerializationError::invalid(error.to_string()))?;
                if let Some(upper) = variable.upper
                    && (upper < 1 || upper - 1 > MAX_DIMENSION_EXTENT)
                {
                    return Err(SerializationError::invalid(format!("dimension bound {upper} exceeds backend width")));
                }
                Ok(DimensionVariable::new(variable.name, bounds))
            })
            .collect::<Result<Vec<_>, SerializationError>>()?;
        Ok(decoder)
    }

    /// Returns this [`SerializationDecoder`] with the record budget of its document replaced by `maximum_records`.
    /// Only a reader that trusts the origin of its documents should raise the budget, because it bounds the work
    /// that decoding one document can cost. A single collection stays bounded by [`MAXIMUM_SERIALIZED_RECORDS`]
    /// whatever the budget is, because that bound is enforced while the document is parsed.
    #[inline]
    pub fn with_maximum_records(mut self, maximum_records: usize) -> Self {
        self.maximum_records = maximum_records;
        self
    }

    /// Returns this [`SerializationDecoder`] with the literal budget of its document replaced by
    /// `maximum_literal_bytes`. Only a reader that trusts the origin of its documents should raise the budget, because
    /// it bounds the storage that decoding one document can allocate.
    #[inline]
    pub fn with_maximum_literal_bytes(mut self, maximum_literal_bytes: usize) -> Self {
        self.maximum_literal_bytes = maximum_literal_bytes;
        self
    }

    /// Returns the reconstructed [`DimensionVariable`] at `index` in the identity table.
    #[inline]
    pub fn variable(&self, index: usize) -> Result<DimensionVariable, SerializationError> {
        self.variables
            .get(index)
            .cloned()
            .ok_or_else(|| SerializationError::invalid(format!("dimension identity {index} is out of bounds")))
    }

    /// Returns all reconstructed [`DimensionVariable`]s in table order.
    #[inline]
    pub fn variables(&self) -> &[DimensionVariable] {
        &self.variables
    }

    /// Returns the record budget of the document of this decoder, which [`Self::validate_records`] enforces.
    #[inline]
    pub const fn maximum_records(&self) -> usize {
        self.maximum_records
    }

    /// Returns the literal budget of the document of this decoder in bytes, which [`Self::reserve_literal_bytes`]
    /// enforces.
    #[inline]
    pub const fn maximum_literal_bytes(&self) -> usize {
        self.maximum_literal_bytes
    }

    /// Validates and accumulates `count` decoded records against [`Self::maximum_records`].
    pub fn validate_records(&self, count: usize) -> Result<(), SerializationError> {
        let total = self
            .total_records
            .get()
            .checked_add(count)
            .filter(|&total| total <= self.maximum_records)
            .ok_or_else(|| SerializationError::invalid(format!("record count exceeds {}", self.maximum_records)))?;
        self.total_records.set(total);
        Ok(())
    }

    /// Reserves `bytes` of physical literal storage against [`Self::maximum_literal_bytes`].
    pub fn reserve_literal_bytes(&self, bytes: usize) -> Result<(), SerializationError> {
        let allocated = self
            .literal_bytes
            .get()
            .checked_add(bytes)
            .filter(|&allocated| allocated <= self.maximum_literal_bytes)
            .ok_or_else(|| {
                SerializationError::invalid(format!("literal storage exceeds {} bytes", self.maximum_literal_bytes))
            })?;
        self.literal_bytes.set(allocated);
        Ok(())
    }
}

/// [`Value`] family whose [`Type`]s and stored constants have checked wire representations.
pub trait SerializableValue: Value {
    /// Wire representation of stored constants of this value family.
    type Wire: Serialize + DeserializeOwned;

    /// Wire representation of [`Typed::Type`] descriptors.
    type TypeWire: Serialize + DeserializeOwned;

    /// Encodes `r#type` into its wire representation using `encoder`.
    fn encode_type(
        r#type: &Self::Type,
        encoder: &mut SerializationEncoder,
    ) -> Result<Self::TypeWire, SerializationError>;

    /// Reconstructs and validates a [`Typed::Type`] from its `wire` representation using `decoder`.
    fn decode_type(wire: Self::TypeWire, decoder: &SerializationDecoder) -> Result<Self::Type, SerializationError>;

    /// Encodes this constant value into its wire representation using `encoder`.
    fn encode_value(&self, encoder: &mut SerializationEncoder) -> Result<Self::Wire, SerializationError>;

    /// Reconstructs and validates a constant value from its `wire` representation using `decoder`.
    fn decode_value(wire: Self::Wire, decoder: &SerializationDecoder) -> Result<Self, SerializationError>;
}

/// [`ReferenceAccessOperation`] family whose operation payloads and reference transforms have checked wire
/// representations over [`SerializableValue`] `V`.
pub trait SerializableOperation<V: SerializableValue>:
    ReferenceAccessOperation<Type = V::Type, Transform: Serialize + DeserializeOwned> + Sized
{
    /// Wire representation of operation payloads in this family.
    type Wire: Serialize + DeserializeOwned;

    /// Validates cumulative transport budgets for one reference access `transform` using `encoder`.
    #[inline]
    fn validate_encoded_transform(
        transform: &Self::Transform,
        encoder: &mut SerializationEncoder,
    ) -> Result<(), SerializationError> {
        let _ = (transform, encoder);
        Ok(())
    }

    /// Validates cumulative transport budgets for one decoded reference access `transform` using `decoder`.
    #[inline]
    fn validate_decoded_transform(
        transform: &Self::Transform,
        decoder: &SerializationDecoder,
    ) -> Result<(), SerializationError> {
        let _ = (transform, decoder);
        Ok(())
    }

    /// Encodes this operation payload into its wire representation using the instruction's `input_types` and `encoder`.
    fn encode(
        &self,
        input_types: &[V::Type],
        encoder: &mut SerializationEncoder,
    ) -> Result<Self::Wire, SerializationError>;

    /// Reconstructs an operation payload from its `wire` representation using the instruction's `input_types` and
    /// `decoder`.
    fn decode(
        wire: Self::Wire,
        input_types: &[V::Type],
        decoder: &SerializationDecoder,
    ) -> Result<Self, SerializationError>;

    /// Finalizes this decoded operation after its reference access transforms have been reattached and validated,
    /// using the instruction's `input_types`. The default implementation returns `self` unchanged.
    #[inline]
    fn finalize_decoded_operation(self, input_types: &[V::Type]) -> Result<Self, SerializationError> {
        let _ = input_types;
        Ok(self)
    }
}

/// Document that holds a [`Program`]'s shared [`Region`] arena and entry region index, generic over its records. `T`
/// is the record of a [`Type`], `C` the record of a stored constant, `O` the record of an operation payload, and `R`
/// the record of a reference access transform.
///
/// A transport document is the [`SerializedProgram`] instance of this type, which holds the wire records of a value
/// and operation family, and is produced by [`Program::encode`] and consumed by [`Program::decode`]. A semantic key is
/// the [`ProgramKey`](crate::programs::keys::ProgramKey) instance, which holds key records in the operation
/// position and is never decoded.
///
/// [`Program`] uses this document rather than deriving [`Serialize`] and [`Deserialize`] directly so that encoding and
/// decoding thread [`SerializationEncoder`] and [`SerializationDecoder`] identity and budget state across the
/// topological [`RegionArena`] Directed Acyclic Graph (DAG), detach canonical reference access transform paths onto
/// instructions, and re-run full region interface and instruction type inference before sealing via [`Program::new`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    bound(deserialize = "T: Deserialize<'de>, C: Deserialize<'de>, O: Deserialize<'de>, R: Deserialize<'de>")
)]
pub struct ProgramDocument<T, C, O, R> {
    /// Serialized [`Region`] arena in topological order, with every attached region before the regions that attach it.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    regions: Vec<SerializedRegion<T, C, O, R>>,

    /// Zero-based index of the entry [`Region`] in `regions`.
    entry: usize,
}

/// Wire representation of a [`Program`] over the [`SerializableValue`] family `V` and the [`SerializableOperation`]
/// family `O`. Refer to the documentation of [`ProgramDocument`] for more information.
pub type SerializedProgram<V, O> = ProgramDocument<
    <V as SerializableValue>::TypeWire,
    <V as SerializableValue>::Wire,
    <O as SerializableOperation<V>>::Wire,
    <O as ReferenceAccessOperation>::Transform,
>;

impl<V: SerializableValue, O: SerializableOperation<V>, Input: Parameterized<V>, Output: Parameterized<V>>
    Program<V, O, Input, Output>
{
    /// Encodes this [`Program`] into its [`SerializedProgram`] wire representation using `encoder`, preserving region
    /// sharing and arena order.
    pub fn encode(&self, encoder: &mut SerializationEncoder) -> Result<SerializedProgram<V, O>, SerializationError> {
        encode_program_document(
            self,
            encoder,
            |encoder| encoder,
            |operation, input_types, encoder| operation.encode(input_types, encoder),
        )
    }
}

impl<V: SerializableValue, O: SerializableOperation<V>> Program<V, O, Vec<V>, Vec<V>> {
    /// Validates and reconstructs a flat [`Program`] from its `wire` representation using `decoder`. Every region is
    /// decoded and type-checked in arena order, so that each one can inspect the interfaces of the regions attached to
    /// it, and the arena is then sealed through [`Program::new`].
    pub fn decode(wire: SerializedProgram<V, O>, decoder: &SerializationDecoder) -> Result<Self, SerializationError> {
        // Charge the region list against the cumulative record budget and check that the entry index is in bounds
        // before decoding any region payloads.
        decoder.validate_records(wire.regions.len())?;
        if wire.entry >= wire.regions.len() {
            return Err(SerializationError::invalid("entry region is out of bounds"));
        }

        let mut arena = RegionArena::<V, O>::new();
        let mut depths = Vec::with_capacity(wire.regions.len());
        for (region_index, region) in wire.regions.into_iter().enumerate() {
            // Validate cumulative record counts and check that every region input and output atom index is in bounds.
            decoder.validate_records(region.atoms.len())?;
            decoder.validate_records(region.inputs.len())?;
            decoder.validate_records(region.outputs.len())?;
            decoder.validate_records(region.instructions.len())?;

            let atom_count = region.atoms.len();
            let validate_atoms = |indices: &[usize]| -> Result<(), SerializationError> {
                if indices.iter().any(|&index| index >= atom_count) {
                    return Err(SerializationError::invalid("atom index is out of bounds"));
                }
                Ok(())
            };
            validate_atoms(&region.inputs)?;
            validate_atoms(&region.outputs)?;

            // Check instruction edge indices and topological region ordering before decoding payloads so malformed
            // structural references fail fast and cannot exceed the region nesting budget.
            let mut max_child_depth = 0usize;
            for instruction in &region.instructions {
                decoder.validate_records(instruction.inputs.len())?;
                decoder.validate_records(instruction.outputs.len())?;
                decoder.validate_records(instruction.regions.len())?;
                validate_atoms(&instruction.inputs)?;
                validate_atoms(&instruction.outputs)?;
                for &attached in &instruction.regions {
                    if attached >= region_index {
                        return Err(SerializationError::invalid("region edge must reference an earlier arena entry"));
                    }
                    max_child_depth = max_child_depth.max(depths[attached]);
                }
            }
            let depth = max_child_depth + 1;
            if depth > MAXIMUM_SERIALIZED_REGION_DEPTH {
                return Err(SerializationError::invalid(format!(
                    "region nesting exceeds {MAXIMUM_SERIALIZED_REGION_DEPTH}",
                )));
            }
            depths.push(depth);

            // Reconstruct all atoms in the region so instruction input and output types can be resolved by index.
            let atoms = region
                .atoms
                .into_iter()
                .map(|atom| {
                    Ok(match atom {
                        SerializedAtom::Constant(value) => Atom::Constant(V::decode_value(value, decoder)?),
                        SerializedAtom::Variable(r#type) => Atom::Variable(V::decode_type(r#type, decoder)?),
                    })
                })
                .collect::<Result<Vec<Atom<V>>, SerializationError>>()?;

            // Reconstruct and type-check each instruction against its resolved atom types and the interfaces of its
            // attached regions, which are already decoded.
            let instructions = region
                .instructions
                .into_iter()
                .map(|instruction| {
                    let input_types =
                        instruction.inputs.iter().map(|&index| atoms[index].r#type().into_owned()).collect::<Vec<_>>();
                    let mut operation = O::decode(instruction.operation, &input_types, decoder)?;

                    // Verify that the serialized reference transform descriptors cover the exact set of accessed
                    // reference inputs in ascending input order, then reattach and validate them against the
                    // instruction's binding arity.
                    let mut accesses =
                        operation.effects().reference_accesses().map(|(input, _)| input).collect::<Vec<_>>();
                    accesses.sort_unstable();
                    if instruction.reference_transforms.iter().map(|path| path.input_index).collect::<Vec<_>>()
                        != accesses
                    {
                        return Err(SerializationError::invalid(
                            "reference transform descriptors do not match the operation's access inputs",
                        ));
                    }
                    for path in instruction.reference_transforms {
                        decoder.validate_records(path.transforms.len())?;
                        for transform in &path.transforms {
                            O::validate_decoded_transform(transform, decoder)?;
                        }
                        operation = operation.with_reference_access_transforms(path.input_index, path.transforms)?;
                    }
                    validated_reference_access_descriptors(&operation, instruction.inputs.len()).map_err(|error| {
                        match error {
                            ProgramError::MalformedProgram(message) => SerializationError::invalid(message),
                            error => error.into(),
                        }
                    })?;

                    // Allow operations whose validity depends on reattached reference transforms (e.g., tile window
                    // proofs) to run the checks that need those transforms before full type inference.
                    operation = operation.finalize_decoded_operation(&input_types)?;

                    // Validate attached child region signatures, infer the operation's expected output types, and
                    // check its effect application contract.
                    let region_interfaces = RegionInterface::collect(
                        instruction
                            .regions
                            .iter()
                            .map(|&attached| RegionRef::new(&arena, RegionId::new(attached)).unwrap().interface()),
                    );
                    operation.validate_region_interfaces(region_interfaces.as_ref())?;
                    let expected_outputs = operation.infer_output_types(&input_types, region_interfaces.as_ref())?;
                    operation
                        .effects()
                        .validate_application(operation.name(), &input_types, &expected_outputs)
                        .map_err(|error| match error {
                            ProgramError::MalformedProgram(message) => SerializationError::invalid(message),
                            error => error.into(),
                        })?;

                    // Verify that the instruction's output arity matches inference and that every output slot names a
                    // variable atom rather than a constant.
                    if instruction.outputs.len() != expected_outputs.len() {
                        return Err(SerializationError::invalid(format!(
                            "operation `{}` produces {} outputs but the instruction declares {}",
                            operation.name(),
                            expected_outputs.len(),
                            instruction.outputs.len(),
                        )));
                    }
                    let mut actual_outputs = Vec::with_capacity(instruction.outputs.len());
                    for &output_atom in &instruction.outputs {
                        let Atom::Variable(actual_type) = &atoms[output_atom] else {
                            return Err(SerializationError::invalid("instruction output atom was not a variable"));
                        };
                        actual_outputs.push(actual_type);
                    }

                    // Most operations produce outputs whose identities come directly from their inputs or payload, so
                    // `actual_outputs` equals `expected_outputs` directly. Operations such as symbolic dimension
                    // arithmetic instead mint fresh identities in definition position inside `infer_output_types` that
                    // differ nominally from the identities decoded from the region's atom table. Reconcile those two
                    // signatures by checking that a bijection exists exclusively on freshly minted identities in
                    // definition position while leaving all preexisting identities and bounds unchanged.
                    if !actual_outputs.iter().copied().eq(expected_outputs.iter()) {
                        // Identify every nominal identity already in scope from the operation payload, its inputs, or
                        // its attached region interfaces so neither side of a renaming can forge or alias an existing
                        // identity.
                        let declared_identities = operation.defined_type_identities();
                        let is_preexisting =
                            |identity: &<V::Type as Type>::Identity| {
                                declared_identities.contains(identity)
                                    || input_types
                                        .iter()
                                        .any(|r#type| r#type.identities().any(|(_, candidate)| candidate == identity))
                                    || region_interfaces.iter().any(|interface| {
                                        interface.input_types().iter().chain(interface.output_types().iter()).any(
                                            |r#type| r#type.identities().any(|(_, candidate)| candidate == identity),
                                        )
                                    })
                            };

                        // Derive the candidate identity mapping from `expected_outputs` to `actual_outputs`, reporting
                        // the first mismatched output slot when the types disagree in more than their identities.
                        let Ok(renaming) =
                            V::Type::derive_identity_renaming(expected_outputs.iter(), actual_outputs.iter().copied())
                        else {
                            let mismatch = actual_outputs
                                .iter()
                                .zip(&expected_outputs)
                                .position(|(actual, expected)| *actual != expected)
                                .unwrap_or(0);
                            return Err(SerializationError::invalid(format!(
                                "operation `{}` output {} has type `{}` but the instruction output atom has type `{}`",
                                operation.name(),
                                mismatch,
                                expected_outputs[mismatch],
                                actual_outputs[mismatch],
                            )));
                        };

                        // Ensure that every non-trivial replacement renames a freshly defined output identity to an
                        // unused atom identity, and construct the inverse renaming to reject many-to-one collisions.
                        let mut inverse = TypeIdentityRenaming::new();
                        for (source, target) in renaming.replacements() {
                            let defined_in_expected = expected_outputs.iter().any(|r#type| {
                                r#type.identities().any(|(position, candidate)| {
                                    position == TypeIdentityPosition::Definition && candidate == source
                                })
                            });
                            if source != target
                                && (!defined_in_expected || is_preexisting(source) || is_preexisting(target))
                            {
                                return Err(SerializationError::invalid(format!(
                                    "operation `{}` output type identity `{}` does not match instruction output atom \
                                     identity `{}`",
                                    operation.name(),
                                    source,
                                    target,
                                )));
                            }
                            if inverse.insert(target.clone(), source.clone()).is_err() {
                                return Err(SerializationError::invalid(format!(
                                    "operation `{}` output type identities collide at `{}`",
                                    operation.name(),
                                    target,
                                )));
                            }
                        }

                        // Check equality after renaming in both directions so that variable bounds and all other type
                        // metadata agree exactly rather than merely refining one another.
                        for (index, (expected, &actual)) in expected_outputs.iter().zip(&actual_outputs).enumerate() {
                            let renamed_match = expected
                                .rename_identities(&renaming)
                                .and_then(|renamed| {
                                    Ok(&renamed == actual && &actual.rename_identities(&inverse)? == expected)
                                })
                                .unwrap_or(false);
                            if !renamed_match {
                                return Err(SerializationError::invalid(format!(
                                    "operation `{}` output {} has type `{}` but the instruction output atom has type \
                                     `{}`",
                                    operation.name(),
                                    index,
                                    expected,
                                    actual,
                                )));
                            }
                        }
                    }

                    // Decode diagnostic provenance and construct the validated instruction.
                    let provenance = Provenance::decode(instruction.provenance, decoder)?;
                    Ok(Instruction::new(
                        operation,
                        instruction.inputs.into_iter().map(AtomId::new).collect(),
                        instruction.outputs.into_iter().map(AtomId::new).collect(),
                        instruction.regions.into_iter().map(RegionId::new).collect(),
                    )
                    .with_provenance(provenance))
                })
                .collect::<Result<Vec<_>, SerializationError>>()?;

            // Seal the decoded region into the arena so later regions can inspect its `RegionInterface`.
            arena.push(Region::new(
                atoms,
                region.inputs.into_iter().map(AtomId::new).collect(),
                region.outputs.into_iter().map(AtomId::new).collect(),
                instructions,
            ))?;
        }

        // Seal the arena into a program whose structures are the flat boundary of the entry region.
        let regions = arena.into_regions();
        let entry = RegionId::new(wire.entry);
        let entry_region = &regions[entry.index()];
        let input_count = entry_region.input_ids().len();
        let output_count = entry_region.output_ids().len();
        Ok(Program::new(vec![Placeholder; input_count], vec![Placeholder; output_count], regions, entry)?)
    }
}

/// Encodes `program` into a [`ProgramDocument`] whose operation records are produced by `encode_operation`, preserving
/// region sharing and arena order. The walk is shared by transport documents and semantic keys, which differ only in
/// the operation record and in the encoder `E` that produces it, so `wire_encoder` returns the [`SerializationEncoder`]
/// that encodes every other record.
pub(crate) fn encode_program_document<V, O, Input, Output, E, K>(
    program: &Program<V, O, Input, Output>,
    encoder: &mut E,
    wire_encoder: fn(&mut E) -> &mut SerializationEncoder,
    encode_operation: impl Fn(&O, &[V::Type], &mut E) -> Result<K, SerializationError>,
) -> Result<ProgramDocument<V::TypeWire, V::Wire, K, O::Transform>, SerializationError>
where
    V: SerializableValue,
    O: SerializableOperation<V>,
    Input: Parameterized<V>,
    Output: Parameterized<V>,
{
    wire_encoder(encoder).validate_records(program.regions().len())?;
    let mut depths = Vec::with_capacity(program.regions().len());
    let regions = program
        .regions()
        .iter()
        .enumerate()
        .map(|(region_index, region)| {
            // Account for the region's atom, boundary, and instruction sequences against the record budget.
            wire_encoder(encoder).validate_records(region.atoms().len())?;
            wire_encoder(encoder).validate_records(region.input_ids().len())?;
            wire_encoder(encoder).validate_records(region.output_ids().len())?;
            wire_encoder(encoder).validate_records(region.instructions().len())?;

            // Verify that every attached region precedes this one in the arena and enforce the maximum region DAG
            // depth of a portable document.
            let mut max_child_depth = 0usize;
            for instruction in region.instructions() {
                for attached in instruction.regions() {
                    if attached.index() >= region_index {
                        return Err(SerializationError::invalid("region edge must reference an earlier arena entry"));
                    }
                    max_child_depth = max_child_depth.max(depths[attached.index()]);
                }
            }
            let depth = max_child_depth + 1;
            if wire_encoder(encoder).is_portable() && depth > MAXIMUM_SERIALIZED_REGION_DEPTH {
                return Err(SerializationError::unsupported(format!(
                    "region nesting deeper than {MAXIMUM_SERIALIZED_REGION_DEPTH}",
                )));
            }
            depths.push(depth);

            // Encode each atom as either a literal constant or a typed variable before encoding instructions so
            // nominal identities appear in deterministic arena order.
            let atoms = region
                .atoms()
                .iter()
                .map(|atom| {
                    Ok(match atom {
                        Atom::Constant(value) => SerializedAtom::Constant(value.encode_value(wire_encoder(encoder))?),
                        Atom::Variable(r#type) => {
                            SerializedAtom::Variable(V::encode_type(r#type, wire_encoder(encoder))?)
                        }
                    })
                })
                .collect::<Result<Vec<_>, SerializationError>>()?;

            // Encode each instruction along with its canonical reference transform paths, atom and region edges,
            // and diagnostic provenance.
            let instructions = region
                .instructions()
                .iter()
                .map(|instruction| {
                    wire_encoder(encoder).validate_records(instruction.inputs().len())?;
                    wire_encoder(encoder).validate_records(instruction.outputs().len())?;
                    wire_encoder(encoder).validate_records(instruction.regions().len())?;

                    // Extract the reference transform path of every accessed reference input and charge it
                    // against the record budget.
                    let descriptors =
                        validated_reference_access_descriptors(instruction.operation(), instruction.inputs().len())?;
                    let mut reference_transforms = Vec::new();
                    for (input_index, descriptor) in descriptors.iter().enumerate() {
                        let Some(descriptor) = descriptor else { continue };
                        wire_encoder(encoder).validate_records(descriptor.transforms().len())?;
                        for transform in descriptor.transforms() {
                            O::validate_encoded_transform(transform, wire_encoder(encoder))?;
                        }
                        reference_transforms.push(SerializedReferenceAccessDescriptor {
                            input_index,
                            transforms: descriptor.transforms().to_vec(),
                        });
                    }

                    // Supply the resolved input types to the operation codec so that operations whose payload
                    // repeats facts of their inputs can omit that metadata on the wire.
                    let input_types = instruction
                        .inputs()
                        .iter()
                        .map(|id| region.atoms()[id.index()].r#type().into_owned())
                        .collect::<Vec<_>>();
                    Ok(SerializedInstruction {
                        operation: encode_operation(instruction.operation(), &input_types, encoder)?,
                        reference_transforms,
                        inputs: instruction.inputs().iter().map(|id| id.index()).collect(),
                        outputs: instruction.outputs().iter().map(|id| id.index()).collect(),
                        regions: instruction.regions().iter().map(|id| id.index()).collect(),
                        provenance: instruction.provenance().encode(wire_encoder(encoder))?,
                    })
                })
                .collect::<Result<Vec<_>, SerializationError>>()?;

            Ok(SerializedRegion {
                atoms,
                inputs: region.input_ids().iter().map(|id| id.index()).collect(),
                outputs: region.output_ids().iter().map(|id| id.index()).collect(),
                instructions,
            })
        })
        .collect::<Result<Vec<_>, SerializationError>>()?;

    Ok(ProgramDocument { regions, entry: program.entry().index() })
}

/// Record of one [`Region`] inside a [`ProgramDocument`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    bound(deserialize = "T: Deserialize<'de>, C: Deserialize<'de>, O: Deserialize<'de>, R: Deserialize<'de>")
)]
struct SerializedRegion<T, C, O, R> {
    /// Atoms of the region in arena order.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    atoms: Vec<SerializedAtom<T, C>>,

    /// Indices of the region input atoms in `atoms`.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    inputs: Vec<usize>,

    /// Indices of the region output atoms in `atoms`.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    outputs: Vec<usize>,

    /// Instructions of the region in evaluation order.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    instructions: Vec<SerializedInstruction<O, R>>,
}

/// Record of one [`Atom`] inside a [`SerializedRegion`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum SerializedAtom<T, C> {
    /// Stored constant atom.
    Constant(C),

    /// Typed variable atom.
    Variable(T),
}

/// Record of one [`Instruction`] inside a [`SerializedRegion`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "O: Deserialize<'de>, R: Deserialize<'de>"))]
struct SerializedInstruction<O, R> {
    /// Encoded operation payload.
    operation: O,

    /// Canonical reference access transform descriptors, in increasing input order.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    reference_transforms: Vec<SerializedReferenceAccessDescriptor<R>>,

    /// Indices of the instruction input atoms in [`SerializedRegion::atoms`].
    #[serde(deserialize_with = "deserialize_bounded_records")]
    inputs: Vec<usize>,

    /// Indices of the instruction output atoms in [`SerializedRegion::atoms`].
    #[serde(deserialize_with = "deserialize_bounded_records")]
    outputs: Vec<usize>,

    /// Indices of the attached regions in [`ProgramDocument::regions`].
    #[serde(deserialize_with = "deserialize_bounded_records")]
    regions: Vec<usize>,

    /// Encoded diagnostic provenance of the instruction.
    provenance: SerializedProvenance,
}

/// Wire representation of one reference input's ordered transform path on an instruction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "R: Deserialize<'de>"))]
struct SerializedReferenceAccessDescriptor<R> {
    /// Index of the accessed reference in the instruction's ordered input list.
    input_index: usize,

    /// Ordered transforms applied from the reference root outward.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    transforms: Vec<R>,
}

/// Sequence wrapper that deserializes at most `LIMIT` elements without trusting size hints when allocating.
struct BoundedCollection<T, const LIMIT: usize>(
    /// Deserialized elements.
    Vec<T>,
);

impl<'de, T: Deserialize<'de>, const LIMIT: usize> Deserialize<'de> for BoundedCollection<T, LIMIT> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// Sequence visitor enforcing `LIMIT` without allocating from untrusted size hints.
        struct Visitor<T, const LIMIT: usize>(
            /// Element type marker.
            PhantomData<T>,
        );

        impl<'de, T: Deserialize<'de>, const LIMIT: usize> serde::de::Visitor<'de> for Visitor<T, LIMIT> {
            type Value = BoundedCollection<T, LIMIT>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(formatter, "a sequence with at most {LIMIT} entries")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
                // Reject oversized hints immediately while starting from an empty vector so an untrusted size hint
                // cannot force a large allocation before elements are actually read.
                if sequence.size_hint().is_some_and(|size| size > LIMIT) {
                    return Err(serde::de::Error::custom(format!("serialized sequence exceeds {LIMIT} entries")));
                }
                let mut values = Vec::new();
                while let Some(value) = sequence.next_element()? {
                    if values.len() == LIMIT {
                        return Err(serde::de::Error::custom(format!("serialized sequence exceeds {LIMIT} entries")));
                    }
                    values.push(value);
                }
                Ok(BoundedCollection(values))
            }
        }

        deserializer.deserialize_seq(Visitor::<T, LIMIT>(PhantomData))
    }
}

/// String wrapper that rejects UTF-8 payloads exceeding [`MAXIMUM_SERIALIZED_STRING_BYTES`].
struct BoundedString(
    /// Validated UTF-8 string.
    String,
);

impl<'de> Deserialize<'de> for BoundedString {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// String visitor enforcing [`MAXIMUM_SERIALIZED_STRING_BYTES`] before copying borrowed slices.
        struct Visitor;

        impl serde::de::Visitor<'_> for Visitor {
            type Value = BoundedString;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(formatter, "a string with at most {MAXIMUM_SERIALIZED_STRING_BYTES} bytes")
            }

            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                if value.len() > MAXIMUM_SERIALIZED_STRING_BYTES {
                    return Err(E::custom(format!(
                        "serialized string exceeds {MAXIMUM_SERIALIZED_STRING_BYTES} bytes",
                    )));
                }
                Ok(BoundedString(value.to_owned()))
            }

            fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Self::Value, E> {
                if value.len() > MAXIMUM_SERIALIZED_STRING_BYTES {
                    return Err(E::custom(format!(
                        "serialized string exceeds {MAXIMUM_SERIALIZED_STRING_BYTES} bytes",
                    )));
                }
                Ok(BoundedString(value))
            }
        }

        deserializer.deserialize_string(Visitor)
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrType, ArrayIrValue, ArrayReferenceTransform, ArrayReferenceTransformIndex, ArrayType, DataType,
        DimensionType, LogicalMesh, MeshAxis, MeshAxisType, SerializedArrayIrType, SerializedDimension,
        ShardingDimension, StridedLayout, Tile, TileDimension, TiledLayout,
    };
    use crate::operations::{AddOperation, DimensionAddOperation, ReferenceReadOperation, ReferenceWriteOperation};
    use crate::programs::builders::ProgramBuilder;
    use crate::programs::effects::Effects;
    use crate::programs::operations::Operation;
    use crate::programs::provenance::ProvenanceScope;
    use crate::programs::references::{ReferenceAccessDescriptor, ReferenceType};
    use crate::programs::regions::RegionSlot;

    use super::*;

    /// Compact operation fixture over [`ArrayIrValue<Array>`] used to test [`SerializedProgram`] independently of the
    /// full operation-family codecs.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum TestSerializableOperation {
        /// Elementwise array addition.
        Add(AddOperation<ArrayType>),

        /// Symbolic dimension addition that mints a fresh output [`DimensionVariable`] during inference.
        DimensionAdd(DimensionAddOperation),

        /// Reference read with an optional selection path.
        ReferenceRead(ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>),

        /// Reference write with an optional selection path.
        ReferenceWrite(ReferenceWriteOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>),

        /// Region-carrying operation whose output types match its first attached region's outputs and whose declared
        /// slot count equals `slot_count`.
        Call { slot_count: usize },

        /// Unary array identity operation that records whether [`SerializableOperation::finalize_decoded_operation`]
        /// ran after reference transform reattachment.
        Finalized { finalized: bool },
    }

    /// Wire record of a [`TestSerializableOperation`].
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    enum TestOperationWire {
        Add,
        DimensionAdd { left: SerializedDimension, right: SerializedDimension },
        ReferenceRead,
        ReferenceWrite,
        Call { slot_count: usize },
        Finalized,
    }

    impl Operation for TestSerializableOperation {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::Add(operation) => operation.name(),
                Self::DimensionAdd(operation) => operation.name(),
                Self::ReferenceRead(operation) => operation.name(),
                Self::ReferenceWrite(operation) => operation.name(),
                Self::Call { .. } => "test_call",
                Self::Finalized { .. } => "test_finalized",
            }
        }

        fn region_slots(&self) -> &'static [RegionSlot] {
            const ONE: &[RegionSlot] = &[RegionSlot::computation("callee_0")];
            const TWO: &[RegionSlot] = &[RegionSlot::computation("callee_0"), RegionSlot::computation("callee_1")];
            match self {
                Self::Call { slot_count: 1 } => ONE,
                Self::Call { slot_count: 2 } => TWO,
                _ => &[],
            }
        }

        fn validate_region_interfaces(
            &self,
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<(), ProgramError> {
            self.validate_region_count(region_interfaces.len())?;
            if let Self::Call { slot_count: 2 } = self
                && region_interfaces[0].output_types() != region_interfaces[1].output_types()
            {
                return Err(TypeError::invalid("attached callees must have matching output types").into());
            }
            Ok(())
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            match self {
                Self::Add(operation) => {
                    let inputs = input_types
                        .iter()
                        .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok(operation.infer_output_types(&inputs, &[])?.into_iter().map(ArrayIrType::Array).collect())
                }
                Self::DimensionAdd(operation) => {
                    let inputs = input_types
                        .iter()
                        .map(|r#type| <&DimensionType>::try_from(r#type).cloned())
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok(operation.infer_output_types(&inputs, &[])?.into_iter().map(ArrayIrType::Dimension).collect())
                }
                Self::ReferenceRead(operation) => operation.infer_output_types(input_types, region_interfaces),
                Self::ReferenceWrite(operation) => operation.infer_output_types(input_types, region_interfaces),
                Self::Call { .. } => {
                    let first = region_interfaces
                        .first()
                        .ok_or_else(|| TypeError::invalid("`test_call` requires at least one attached region"))?;
                    if first.input_types() != input_types {
                        return Err(TypeError::invalid("`test_call` inputs do not match callee inputs"));
                    }
                    Ok(first.output_types().to_vec())
                }
                Self::Finalized { finalized } => {
                    if !finalized {
                        return Err(TypeError::invalid("`test_finalized` was not finalized during decoding"));
                    }
                    if input_types.len() != 1 {
                        return Err(TypeError::invalid("`test_finalized` expects 1 input"));
                    }
                    let _ = <&ArrayType>::try_from(&input_types[0])?;
                    Ok(vec![input_types[0].clone()])
                }
            }
        }

        fn effects(&self) -> Cow<'_, Effects> {
            match self {
                Self::ReferenceRead(operation) => operation.effects(),
                Self::ReferenceWrite(operation) => operation.effects(),
                _ => Cow::Borrowed(Effects::empty()),
            }
        }

        fn rename_type_identities(
            &self,
            renaming: &TypeIdentityRenaming<DimensionVariable>,
        ) -> Result<Self, TypeError> {
            Ok(match self {
                Self::Add(operation) => Self::Add(operation.clone()),
                Self::DimensionAdd(operation) => Self::DimensionAdd(operation.rename_type_identities(renaming)?),
                Self::ReferenceRead(operation) => Self::ReferenceRead(operation.clone()),
                Self::ReferenceWrite(operation) => Self::ReferenceWrite(operation.clone()),
                Self::Call { slot_count } => Self::Call { slot_count: *slot_count },
                Self::Finalized { finalized } => Self::Finalized { finalized: *finalized },
            })
        }
    }

    impl ReferenceAccessOperation for TestSerializableOperation {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            match self {
                Self::ReferenceRead(operation) => operation.base_input_count(),
                Self::ReferenceWrite(operation) => operation.base_input_count(),
                _ => 0,
            }
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
            match self {
                Self::ReferenceRead(operation) => operation.reference_access_descriptor(input_index),
                Self::ReferenceWrite(operation) => operation.reference_access_descriptor(input_index),
                _ => None,
            }
        }

        fn with_reference_access_transforms(
            &self,
            input_index: usize,
            transforms: Vec<Self::Transform>,
        ) -> Result<Self, ProgramError> {
            match self {
                Self::ReferenceRead(operation) => {
                    Ok(Self::ReferenceRead(operation.with_reference_access_transforms(input_index, transforms)?))
                }
                Self::ReferenceWrite(operation) => {
                    Ok(Self::ReferenceWrite(operation.with_reference_access_transforms(input_index, transforms)?))
                }
                _ => Err(ProgramError::MalformedProgram(format!("`{}` has no reference access", self.name()))),
            }
        }
    }

    impl SerializableOperation<ArrayIrValue<Array>> for TestSerializableOperation {
        type Wire = TestOperationWire;

        fn encode(
            &self,
            _input_types: &[ArrayIrType],
            encoder: &mut SerializationEncoder,
        ) -> Result<Self::Wire, SerializationError> {
            Ok(match self {
                Self::Add(_) => TestOperationWire::Add,
                Self::DimensionAdd(operation) => TestOperationWire::DimensionAdd {
                    left: operation.left_type().encode(encoder)?,
                    right: operation.right_type().encode(encoder)?,
                },
                Self::ReferenceRead(_) => TestOperationWire::ReferenceRead,
                Self::ReferenceWrite(_) => TestOperationWire::ReferenceWrite,
                Self::Call { slot_count } => TestOperationWire::Call { slot_count: *slot_count },
                Self::Finalized { .. } => TestOperationWire::Finalized,
            })
        }

        fn decode(
            wire: Self::Wire,
            _input_types: &[ArrayIrType],
            decoder: &SerializationDecoder,
        ) -> Result<Self, SerializationError> {
            Ok(match wire {
                TestOperationWire::Add => Self::Add(AddOperation::new()),
                TestOperationWire::DimensionAdd { left, right } => Self::DimensionAdd(
                    DimensionAddOperation::new(
                        &DimensionType::decode(left, decoder)?,
                        &DimensionType::decode(right, decoder)?,
                    )
                    .map_err(ProgramError::from)?,
                ),
                TestOperationWire::ReferenceRead => Self::ReferenceRead(ReferenceReadOperation::new()),
                TestOperationWire::ReferenceWrite => Self::ReferenceWrite(ReferenceWriteOperation::new()),
                TestOperationWire::Call { slot_count } => Self::Call { slot_count },
                TestOperationWire::Finalized => Self::Finalized { finalized: false },
            })
        }

        fn finalize_decoded_operation(self, input_types: &[ArrayIrType]) -> Result<Self, SerializationError> {
            match self {
                Self::Finalized { .. } => {
                    if input_types.len() != 1 {
                        return Err(SerializationError::invalid("`test_finalized` expects 1 input"));
                    }
                    Ok(Self::Finalized { finalized: true })
                }
                other => Ok(other),
            }
        }
    }

    type TestProgram =
        Program<ArrayIrValue<Array>, TestSerializableOperation, Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>;

    type TestSerializedProgram = SerializedProgram<ArrayIrValue<Array>, TestSerializableOperation>;

    /// Builds a [`TestProgram`] with a callee region that is attached twice, symbolic dimension arithmetic that mints a
    /// fresh identity, reference accesses with transform paths, an operation that is finalized during decoding, and
    /// provenance scopes.
    fn nested_program() -> TestProgram {
        let rows = DimensionType::new("rows", DimensionBounds::new(2, Some(6)).unwrap());
        let columns = DimensionType::new("columns", DimensionBounds::new(1, Some(4)).unwrap());

        let mut callee_builder = ProgramBuilder::<ArrayIrValue<Array>, TestSerializableOperation>::new();
        let callee_input = callee_builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::F32)));
        let callee_output = callee_builder
            .add_instruction(
                TestSerializableOperation::Finalized { finalized: true },
                vec![],
                vec![callee_input],
                Some(Provenance::scope(ProvenanceScope::new("callee"), Provenance::unknown())),
            )
            .unwrap()[0];
        let callee = Arc::new(callee_builder.build(vec![callee_output], vec![Placeholder], vec![Placeholder]).unwrap());

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, TestSerializableOperation>::new();
        let callee_region = builder.intern_callee(&callee, None).unwrap();
        let left_dimension = builder.add_input(ArrayIrType::Dimension(rows.clone()));
        let right_dimension = builder.add_input(ArrayIrType::Dimension(columns.clone()));
        let reference_input =
            builder.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [2]))));
        let index = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
        let sum_dimension = builder
            .add_instruction(
                TestSerializableOperation::DimensionAdd(DimensionAddOperation::new(&rows, &columns).unwrap()),
                vec![],
                vec![left_dimension, right_dimension],
                None,
            )
            .unwrap()[0];
        let read_value = builder
            .add_instruction(
                TestSerializableOperation::ReferenceRead(ReferenceReadOperation::new().with_transforms(vec![
                    ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
                ])),
                vec![],
                vec![reference_input, index],
                None,
            )
            .unwrap()[0];
        let called = builder
            .add_instruction(
                TestSerializableOperation::Call { slot_count: 2 },
                vec![callee_region, callee_region],
                vec![read_value],
                Some(Provenance::scope(ProvenanceScope::new("entry"), Provenance::unknown())),
            )
            .unwrap()[0];
        builder
            .add_instruction(
                TestSerializableOperation::ReferenceWrite(ReferenceWriteOperation::new().with_transforms(vec![
                    ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
                ])),
                vec![],
                vec![reference_input, called],
                None,
            )
            .unwrap();
        builder.build(vec![sum_dimension], vec![Placeholder; 3], vec![Placeholder]).unwrap()
    }

    /// [`Deserializer`] that presents an empty sequence whose size hint is [`usize::MAX`], for testing that bounded
    /// sequence helpers reject an oversized hint before allocating.
    struct HugeHintDeserializer;

    impl<'de> Deserializer<'de> for HugeHintDeserializer {
        type Error = serde::de::value::Error;

        fn deserialize_any<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.deserialize_seq(visitor)
        }

        fn deserialize_seq<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            struct HugeSeqAccess;

            impl<'de> serde::de::SeqAccess<'de> for HugeSeqAccess {
                type Error = serde::de::value::Error;

                fn next_element_seed<T: serde::de::DeserializeSeed<'de>>(
                    &mut self,
                    _seed: T,
                ) -> Result<Option<T::Value>, Self::Error> {
                    Ok(None)
                }

                fn size_hint(&self) -> Option<usize> {
                    Some(usize::MAX)
                }
            }

            visitor.visit_seq(HugeSeqAccess)
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct tuple
            tuple_struct map struct enum identifier ignored_any
        }
    }

    #[test]
    fn test_serialization_error() {
        assert_eq!(SerializationError::unsupported("`print`").to_string(), "serialization does not support `print`");
        assert_eq!(
            SerializationError::invalid("entry region is out of bounds").to_string(),
            "invalid serialized program: entry region is out of bounds",
        );
        assert_eq!(
            SerializationError::from(ProgramError::MalformedProgram("missing root".to_owned())).to_string(),
            "encountered malformed program: missing root",
        );
        assert_eq!(SerializationError::from(TypeError::invalid("bad type")).to_string(), "bad type");
    }

    #[test]
    fn test_deserialize_bounded_records() {
        let mut deserializer = serde_json::Deserializer::from_str("[1,2,3]");
        assert_eq!(deserialize_bounded_records::<_, usize>(&mut deserializer).unwrap(), vec![1, 2, 3]);

        // A size hint above the limit is rejected before any element is read.
        assert_eq!(
            deserialize_bounded_records::<_, usize>(HugeHintDeserializer).unwrap_err().to_string(),
            format!("serialized sequence exceeds {MAXIMUM_SERIALIZED_RECORDS} entries"),
        );
    }

    #[test]
    fn test_deserialize_bounded_collection() {
        let sequence = serde::de::value::SeqDeserializer::<_, serde::de::value::Error>::new([1u8, 2, 3].into_iter());
        assert_eq!(deserialize_bounded_collection::<_, u8, 3>(sequence), Ok(vec![1, 2, 3]));

        // A sequence that reports its size is rejected by its size hint.
        let sequence = serde::de::value::SeqDeserializer::<_, serde::de::value::Error>::new([1u8, 2, 3].into_iter());
        assert_eq!(
            deserialize_bounded_collection::<_, u8, 2>(sequence).unwrap_err().to_string(),
            "serialized sequence exceeds 2 entries",
        );

        // A filtered iterator has no exact size, so the elements themselves are counted as they are read.
        let unsized_sequence = serde::de::value::SeqDeserializer::<_, serde::de::value::Error>::new(
            [1u8, 2, 3].into_iter().filter(|_| true),
        );
        assert_eq!(
            deserialize_bounded_collection::<_, u8, 2>(unsized_sequence).unwrap_err().to_string(),
            "serialized sequence exceeds 2 entries",
        );
    }

    #[test]
    fn test_deserialize_bounded_string() {
        // Bounded strings accept strings up to the limit and reject longer ones.
        let longest_json = serde_json::to_string(&"a".repeat(MAXIMUM_SERIALIZED_STRING_BYTES)).unwrap();
        let mut longest_deserializer = serde_json::Deserializer::from_str(&longest_json);
        assert_eq!(
            deserialize_bounded_string(&mut longest_deserializer).unwrap(),
            "a".repeat(MAXIMUM_SERIALIZED_STRING_BYTES),
        );

        let oversized_json = serde_json::to_string(&"a".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1)).unwrap();
        let mut oversized_deserializer = serde_json::Deserializer::from_str(&oversized_json);
        assert_eq!(
            deserialize_bounded_string(&mut oversized_deserializer).unwrap_err().to_string(),
            format!(
                "serialized string exceeds {MAXIMUM_SERIALIZED_STRING_BYTES} bytes at line 1 column {}",
                MAXIMUM_SERIALIZED_STRING_BYTES + 3,
            ),
        );
    }

    #[test]
    fn test_deserialize_bounded_optional_string() {
        let mut none_deserializer = serde_json::Deserializer::from_str("null");
        assert_eq!(deserialize_bounded_optional_string(&mut none_deserializer).unwrap(), None);

        let mut some_deserializer = serde_json::Deserializer::from_str(r#""name""#);
        assert_eq!(deserialize_bounded_optional_string(&mut some_deserializer).unwrap(), Some("name".to_owned()));

        let oversized_json = serde_json::to_string(&"a".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1)).unwrap();
        let mut oversized_deserializer = serde_json::Deserializer::from_str(&oversized_json);
        assert_eq!(
            deserialize_bounded_optional_string(&mut oversized_deserializer).unwrap_err().to_string(),
            format!(
                "serialized string exceeds {MAXIMUM_SERIALIZED_STRING_BYTES} bytes at line 1 column {}",
                MAXIMUM_SERIALIZED_STRING_BYTES + 3,
            ),
        );
    }

    #[test]
    fn test_deserialize_bounded_strings() {
        let mut deserializer = serde_json::Deserializer::from_str(r#"["x","y"]"#);
        assert_eq!(deserialize_bounded_strings(&mut deserializer).unwrap(), vec!["x".to_owned(), "y".to_owned()]);

        // Both the number of strings and the length of each string are bounded.
        assert_eq!(
            deserialize_bounded_strings(HugeHintDeserializer).unwrap_err().to_string(),
            format!("serialized sequence exceeds {MAXIMUM_SERIALIZED_RECORDS} entries"),
        );
        let oversized_json = serde_json::to_string(&["a".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1)]).unwrap();
        let mut oversized_deserializer = serde_json::Deserializer::from_str(&oversized_json);
        assert_eq!(
            deserialize_bounded_strings(&mut oversized_deserializer).unwrap_err().to_string(),
            format!(
                "serialized string exceeds {MAXIMUM_SERIALIZED_STRING_BYTES} bytes at line 1 column {}",
                MAXIMUM_SERIALIZED_STRING_BYTES + 4,
            ),
        );
    }

    #[test]
    fn test_literal_bytes() {
        #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
        struct LiteralBytesFixture {
            #[serde(with = "literal_bytes")]
            bytes: Vec<u8>,
        }

        struct ByteStringDeserializer(Vec<u8>);

        impl<'de> Deserializer<'de> for ByteStringDeserializer {
            type Error = serde::de::value::Error;

            fn is_human_readable(&self) -> bool {
                false
            }

            fn deserialize_any<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
                visitor.visit_byte_buf(self.0)
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }

        // Human-readable formats carry the bytes as one lowercase hexadecimal string.
        for (bytes, json) in [(vec![0x00, 0x0f, 0xa5, 0xff], r#"{"bytes":"000fa5ff"}"#), (vec![], r#"{"bytes":""}"#)] {
            let fixture = LiteralBytesFixture { bytes };
            assert_eq!(serde_json::to_string(&fixture).unwrap(), json);
            assert_eq!(serde_json::from_str::<LiteralBytesFixture>(json).unwrap(), fixture);
        }
        for (json, message) in [
            (r#"{"bytes":"0"}"#, "serialized literal has an odd number of hexadecimal digits at line 1 column 12"),
            (
                r#"{"bytes":"0g"}"#,
                "serialized literal contains a character that is not a lowercase hexadecimal digit at line 1 column 13",
            ),
            (
                r#"{"bytes":"0A"}"#,
                "serialized literal contains a character that is not a lowercase hexadecimal digit at line 1 column 13",
            ),
        ] {
            assert_eq!(serde_json::from_str::<LiteralBytesFixture>(json).unwrap_err().to_string(), message);
        }

        // Formats that are not human-readable carry the bytes as a byte string.
        assert_eq!(literal_bytes::deserialize(ByteStringDeserializer(vec![1, 2, 3])), Ok(vec![1, 2, 3]));
        assert_eq!(
            literal_bytes::deserialize(ByteStringDeserializer(vec![0; MAXIMUM_SERIALIZED_LITERAL_BYTES + 1]))
                .unwrap_err()
                .to_string(),
            format!("serialized literal exceeds {MAXIMUM_SERIALIZED_LITERAL_BYTES} bytes"),
        );

        // A size hint above the limit is rejected before any element is read.
        assert_eq!(
            literal_bytes::deserialize(HugeHintDeserializer).unwrap_err().to_string(),
            format!("serialized literal exceeds {MAXIMUM_SERIALIZED_LITERAL_BYTES} bytes"),
        );
    }

    #[test]
    fn test_f32_bits() {
        #[derive(Serialize)]
        struct Fixture(#[serde(with = "f32_bits")] f32);

        // Negative zero and `NaN` payloads keep their exact bit patterns.
        let nan = f32::from_bits(0x7fc0_1234);
        assert_eq!(serde_json::to_value(Fixture(-0.0)).unwrap(), serde_json::json!((-0.0f32).to_bits()));
        assert_eq!(serde_json::to_value(Fixture(nan)).unwrap(), serde_json::json!(nan.to_bits()));
    }

    #[test]
    fn test_f64_bits() {
        #[derive(Serialize, Deserialize)]
        struct Fixture(#[serde(with = "f64_bits")] f64);

        // Negative zero and `NaN` payloads keep their exact bit patterns in both directions.
        for value in [-0.0, f64::from_bits(0x7ff8_0000_0000_abcd), -2.25] {
            let json = serde_json::to_value(Fixture(value)).unwrap();
            assert_eq!(json, serde_json::json!(value.to_bits()));
            assert_eq!(serde_json::from_value::<Fixture>(json).unwrap().0.to_bits(), value.to_bits());
        }
    }

    #[test]
    fn test_f32_vec_bits() {
        #[derive(Serialize)]
        struct Fixture(#[serde(with = "f32_vec_bits")] Vec<f32>);

        let nan = f32::from_bits(0x7fc0_1234);
        assert_eq!(
            serde_json::to_value(Fixture(vec![-0.0, nan, 1.5])).unwrap(),
            serde_json::json!([(-0.0f32).to_bits(), nan.to_bits(), 1.5f32.to_bits()]),
        );
    }

    #[test]
    fn test_f64_vec_bits() {
        #[derive(Serialize)]
        struct Fixture(#[serde(with = "f64_vec_bits")] Vec<f64>);

        let nan = f64::from_bits(0x7ff8_0000_0000_abcd);
        assert_eq!(
            serde_json::to_value(Fixture(vec![-0.0, nan, -2.25])).unwrap(),
            serde_json::json!([(-0.0f64).to_bits(), nan.to_bits(), (-2.25f64).to_bits()]),
        );
    }

    #[test]
    fn test_serialized_dimension_variable() {
        let variable = SerializedDimensionVariable::new("batch", 1, Some(9));
        assert_eq!(variable.name, "batch");
        assert_eq!(variable.lower, 1);
        assert_eq!(variable.upper, Some(9));
        let json = serde_json::to_string(&variable).unwrap();
        assert_eq!(json, r#"{"name":"batch","lower":1,"upper":9}"#);
        assert_eq!(serde_json::from_str::<SerializedDimensionVariable>(&json).unwrap(), variable);

        // The diagnostic name is bounded while parsing.
        let oversized_json =
            format!(r#"{{"name":"{}","lower":0,"upper":null}}"#, "a".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1));
        assert_eq!(
            serde_json::from_str::<SerializedDimensionVariable>(&oversized_json).unwrap_err().to_string(),
            format!(
                "serialized string exceeds {MAXIMUM_SERIALIZED_STRING_BYTES} bytes at line 1 column {}",
                MAXIMUM_SERIALIZED_STRING_BYTES + 11,
            ),
        );
    }

    #[test]
    fn test_serialization_encoder() {
        // A transport encoder is portable and a semantic key encoder is not. Both start with an empty identity table.
        let encoder = SerializationEncoder::new();
        assert!(encoder.is_portable());
        assert!(encoder.variables().is_empty());
        assert!(SerializationEncoder::default().is_portable());

        let key_encoder = SerializationEncoder::for_semantic_key();
        assert!(!key_encoder.is_portable());
        assert!(key_encoder.variables().is_empty());
    }

    #[test]
    fn test_serialization_encoder_validate_records() {
        // The budget is cumulative across one document and a rejected charge leaves it unchanged.
        let mut encoder = SerializationEncoder::new();
        assert_eq!(encoder.validate_records(MAXIMUM_SERIALIZED_RECORDS - 1), Ok(()));
        assert_eq!(
            encoder.validate_records(2),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
        assert_eq!(encoder.validate_records(1), Ok(()));
        assert_eq!(
            encoder.validate_records(usize::MAX),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );

        // A semantic key has no record budget.
        let mut key_encoder = SerializationEncoder::for_semantic_key();
        assert_eq!(key_encoder.validate_records(MAXIMUM_SERIALIZED_RECORDS + 1), Ok(()));
    }

    #[test]
    fn test_serialization_encoder_validate_string() {
        let longest = "x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES);
        let oversized = "x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1);
        let encoder = SerializationEncoder::new();
        assert_eq!(encoder.validate_string(&longest), Ok(()));
        assert_eq!(
            encoder.validate_string(&oversized),
            Err(SerializationError::unsupported(format!(
                "string byte length {} exceeding {MAXIMUM_SERIALIZED_STRING_BYTES}",
                MAXIMUM_SERIALIZED_STRING_BYTES + 1,
            ))),
        );

        // A semantic key has no string budget.
        assert_eq!(SerializationEncoder::for_semantic_key().validate_string(&oversized), Ok(()));
    }

    #[test]
    fn test_serialization_encoder_validate_layout() {
        let nested = |tile_count: usize| {
            Layout::Tiled(TiledLayout::new(vec![0], vec![Tile::new(vec![TileDimension::Sized(1)]); tile_count]))
        };

        // A tiled layout charges its permutation, its tiles, and the dimensions of every tile, so the deepest accepted
        // nesting leaves exactly the rest of the record budget.
        let mut encoder = SerializationEncoder::new();
        assert_eq!(encoder.validate_layout(&nested(MAXIMUM_SERIALIZED_LAYOUT_TILES)), Ok(()));
        assert_eq!(
            encoder.validate_records(MAXIMUM_SERIALIZED_RECORDS - (1 + 2 * MAXIMUM_SERIALIZED_LAYOUT_TILES)),
            Ok(()),
        );
        assert_eq!(
            encoder.validate_records(1),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
        assert_eq!(
            encoder.validate_layout(&nested(MAXIMUM_SERIALIZED_LAYOUT_TILES + 1)),
            Err(SerializationError::unsupported(format!(
                "tiled layout with more than {MAXIMUM_SERIALIZED_LAYOUT_TILES} tiles",
            ))),
        );

        // A strided layout charges one record per stride.
        let mut encoder = SerializationEncoder::new();
        assert_eq!(encoder.validate_layout(&Layout::Strided(StridedLayout::new(vec![8, 4]))), Ok(()));
        assert_eq!(encoder.validate_records(MAXIMUM_SERIALIZED_RECORDS - 2), Ok(()));
        assert_eq!(
            encoder.validate_records(1),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );

        // A semantic key has no limit on the tile nesting.
        let mut key_encoder = SerializationEncoder::for_semantic_key();
        assert_eq!(key_encoder.validate_layout(&nested(MAXIMUM_SERIALIZED_LAYOUT_TILES + 1)), Ok(()));
    }

    #[test]
    fn test_serialization_encoder_validate_sharding() {
        let sharding = |axis_name: &str| {
            let mesh = LogicalMesh::new(vec![
                MeshAxis::new(axis_name, 2, MeshAxisType::Explicit).unwrap(),
                MeshAxis::new("model", 2, MeshAxisType::Explicit).unwrap(),
            ])
            .unwrap();
            Sharding::new(mesh, vec![ShardingDimension::sharded([axis_name]), ShardingDimension::replicated()]).unwrap()
        };

        // A sharding charges its mesh axes, its dimensions, and the axes of every sharded dimension.
        let mut encoder = SerializationEncoder::new();
        assert_eq!(encoder.validate_sharding(&sharding("data")), Ok(()));
        assert_eq!(encoder.validate_records(MAXIMUM_SERIALIZED_RECORDS - 5), Ok(()));
        assert_eq!(
            encoder.validate_records(1),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );

        // Mesh axis names are bounded like every other string of a transport document.
        let oversized_name = "x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1);
        assert_eq!(
            SerializationEncoder::new().validate_sharding(&sharding(&oversized_name)),
            Err(SerializationError::unsupported(format!(
                "string byte length {} exceeding {MAXIMUM_SERIALIZED_STRING_BYTES}",
                MAXIMUM_SERIALIZED_STRING_BYTES + 1,
            ))),
        );
        assert_eq!(SerializationEncoder::for_semantic_key().validate_sharding(&sharding(&oversized_name)), Ok(()));
    }

    #[test]
    fn test_serialization_encoder_reserve_literal_bytes() {
        // The budget is cumulative across one document and a rejected reservation leaves it unchanged.
        let mut encoder = SerializationEncoder::new();
        assert_eq!(encoder.reserve_literal_bytes(MAXIMUM_SERIALIZED_LITERAL_BYTES - 1), Ok(()));
        assert_eq!(
            encoder.reserve_literal_bytes(2),
            Err(SerializationError::unsupported(format!(
                "literal storage exceeding {MAXIMUM_SERIALIZED_LITERAL_BYTES} bytes",
            ))),
        );
        assert_eq!(encoder.reserve_literal_bytes(1), Ok(()));
        assert_eq!(
            encoder.reserve_literal_bytes(usize::MAX),
            Err(SerializationError::unsupported(format!(
                "literal storage exceeding {MAXIMUM_SERIALIZED_LITERAL_BYTES} bytes",
            ))),
        );

        // A semantic key has no literal budget.
        let mut key_encoder = SerializationEncoder::for_semantic_key();
        assert_eq!(key_encoder.reserve_literal_bytes(MAXIMUM_SERIALIZED_LITERAL_BYTES + 1), Ok(()));
    }

    #[test]
    fn test_serialization_encoder_identity() {
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(8)).unwrap());
        let columns = DimensionVariable::new("columns", DimensionBounds::unbounded());

        // Identities are numbered by first occurrence, and each new one adds a table entry and charges one record.
        let mut encoder = SerializationEncoder::new();
        assert_eq!(encoder.identity(&rows), Ok(0));
        assert_eq!(encoder.identity(&columns), Ok(1));
        assert_eq!(encoder.identity(&rows), Ok(0));
        assert_eq!(
            encoder.variables(),
            &[
                SerializedDimensionVariable::new("rows", 1, Some(8)),
                SerializedDimensionVariable::new("columns", 0, None),
            ],
        );
        assert_eq!(encoder.validate_records(MAXIMUM_SERIALIZED_RECORDS - 2), Ok(()));
        assert_eq!(encoder.identity(&columns), Ok(1));
        assert_eq!(
            encoder.identity(&DimensionVariable::new("extra", DimensionBounds::unbounded())),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
        assert_eq!(encoder.variables().len(), 2);

        // A transport document rejects names beyond the string budget and bounds beyond the backend width.
        let mut encoder = SerializationEncoder::new();
        let oversized =
            DimensionVariable::new("x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1), DimensionBounds::unbounded());
        assert_eq!(
            encoder.identity(&oversized),
            Err(SerializationError::unsupported(format!(
                "string byte length {} exceeding {MAXIMUM_SERIALIZED_STRING_BYTES}",
                MAXIMUM_SERIALIZED_STRING_BYTES + 1,
            ))),
        );
        if let Some(wide) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                encoder.identity(&DimensionVariable::new("wide", DimensionBounds::at_least(wide))),
                Err(SerializationError::unsupported(format!("dimension bound {wide} exceeding backend width"))),
            );
            assert_eq!(
                encoder.identity(&DimensionVariable::new("wide", DimensionBounds::new(0, Some(wide + 1)).unwrap())),
                Err(SerializationError::unsupported(format!("dimension bound {} exceeding backend width", wide + 1))),
            );
            assert_eq!(
                encoder.identity(&DimensionVariable::new("widest", DimensionBounds::new(0, Some(wide)).unwrap())),
                Ok(0),
            );
        }

        // A semantic key projects out the diagnostic name and skips the checks of a transport document.
        let mut key_encoder = SerializationEncoder::for_semantic_key();
        assert_eq!(key_encoder.identity(&rows), Ok(0));
        assert_eq!(key_encoder.identity(&oversized), Ok(1));
        assert_eq!(
            key_encoder.into_variables(),
            vec![SerializedDimensionVariable::new("", 1, Some(8)), SerializedDimensionVariable::new("", 0, None)],
        );
    }

    #[test]
    fn test_serialization_encoder_with_local_identities() {
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(8)).unwrap());
        let local = DimensionVariable::new("local", DimensionBounds::positive(Some(4)).unwrap());
        let mut encoder = SerializationEncoder::new();
        assert_eq!(encoder.identity(&rows), Ok(0));

        // Local identities are numbered from zero in their own table, including the outer ones that they repeat.
        assert_eq!(
            encoder.with_local_identities(|encoder| Ok((encoder.identity(&local)?, encoder.identity(&rows)?))),
            Ok((
                vec![
                    SerializedDimensionVariable::new("local", 1, Some(4)),
                    SerializedDimensionVariable::new("rows", 1, Some(8)),
                ],
                (0, 1),
            )),
        );

        // The outer table is restored afterward and never holds the local identities.
        assert_eq!(encoder.variables(), &[SerializedDimensionVariable::new("rows", 1, Some(8))]);
        assert_eq!(encoder.identity(&local), Ok(1));

        // Local encodings are charged against the budgets of the enclosing document, and the outer table is restored
        // even when the local encoding fails.
        assert_eq!(encoder.validate_records(MAXIMUM_SERIALIZED_RECORDS - 4), Ok(()));
        assert_eq!(
            encoder.with_local_identities(|encoder| encoder.identity(&rows)),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
        assert_eq!(
            encoder.variables(),
            &[
                SerializedDimensionVariable::new("rows", 1, Some(8)),
                SerializedDimensionVariable::new("local", 1, Some(4))
            ],
        );
    }

    #[test]
    fn test_serialization_decoder() {
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(8)).unwrap());
        let decoder = SerializationDecoder::new(vec![rows.clone()]);
        assert_eq!(decoder.variables(), &[rows.clone()]);
        assert_eq!(decoder.variable(0), Ok(rows));
        assert_eq!(decoder.variable(1), Err(SerializationError::invalid("dimension identity 1 is out of bounds")));
    }

    #[test]
    fn test_serialization_decoder_from_variables() {
        // Each table entry mints one fresh identity with the same name and bounds, shared by every use of its index.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(8)).unwrap());
        let mut encoder = SerializationEncoder::new();
        assert_eq!(encoder.identity(&rows), Ok(0));
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded_rows = decoder.variable(0).unwrap();
        assert_ne!(decoded_rows, rows);
        assert_eq!(decoded_rows.name(), "rows");
        assert_eq!(decoded_rows.bounds(), rows.bounds());
        assert_eq!(decoder.variable(0), Ok(decoded_rows));

        // The table itself is charged against the record budget of the document.
        assert_eq!(decoder.validate_records(MAXIMUM_SERIALIZED_RECORDS - 1), Ok(()));
        assert_eq!(
            decoder.validate_records(1),
            Err(SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"))),
        );

        // Tables with invalid bounds or with bounds beyond the backend width are rejected.
        assert_eq!(
            SerializationDecoder::from_variables(vec![SerializedDimensionVariable::new("bad", 4, Some(4))])
                .unwrap_err(),
            SerializationError::invalid("invalid dimension bounds [4, 4)"),
        );
        if let Some(wide) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                SerializationDecoder::from_variables(vec![SerializedDimensionVariable::new("wide", wide, None)])
                    .unwrap_err(),
                SerializationError::invalid(format!("dimension bound {wide} exceeds backend width")),
            );
            assert_eq!(
                SerializationDecoder::from_variables(vec![SerializedDimensionVariable::new("wide", 0, Some(wide + 1))])
                    .unwrap_err(),
                SerializationError::invalid(format!("dimension bound {} exceeds backend width", wide + 1)),
            );
            let widest =
                SerializationDecoder::from_variables(vec![SerializedDimensionVariable::new("widest", 0, Some(wide))])
                    .unwrap();
            assert_eq!(widest.variable(0).unwrap().bounds(), DimensionBounds::new(0, Some(wide)).unwrap());
        }
    }

    #[test]
    fn test_serialization_decoder_validate_records() {
        // The budget is cumulative across one document and a rejected charge leaves it unchanged.
        let decoder = SerializationDecoder::new(Vec::new());
        assert_eq!(decoder.validate_records(MAXIMUM_SERIALIZED_RECORDS - 1), Ok(()));
        assert_eq!(
            decoder.validate_records(2),
            Err(SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
        assert_eq!(decoder.validate_records(1), Ok(()));
        assert_eq!(
            decoder.validate_records(usize::MAX),
            Err(SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
    }

    #[test]
    fn test_serialization_decoder_reserve_literal_bytes() {
        // The budget is cumulative across one document and a rejected reservation leaves it unchanged.
        let decoder = SerializationDecoder::new(Vec::new());
        assert_eq!(decoder.reserve_literal_bytes(MAXIMUM_SERIALIZED_LITERAL_BYTES - 1), Ok(()));
        assert_eq!(
            decoder.reserve_literal_bytes(2),
            Err(SerializationError::invalid(format!(
                "literal storage exceeds {MAXIMUM_SERIALIZED_LITERAL_BYTES} bytes",
            ))),
        );
        assert_eq!(decoder.reserve_literal_bytes(1), Ok(()));
        assert_eq!(
            decoder.reserve_literal_bytes(usize::MAX),
            Err(SerializationError::invalid(format!(
                "literal storage exceeds {MAXIMUM_SERIALIZED_LITERAL_BYTES} bytes",
            ))),
        );
    }

    #[test]
    fn test_program_encode() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, TestSerializableOperation>::new();
        let left = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::F32)));
        let right = builder.add_constant(ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()));
        let output = builder
            .add_instruction(TestSerializableOperation::Add(AddOperation::new()), vec![], vec![left, right], None)
            .unwrap()[0];
        let program: TestProgram = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let wire = program.encode(&mut SerializationEncoder::new()).unwrap();
        assert_eq!(
            serde_json::to_string_pretty(&wire).unwrap(),
            indoc! {r#"
            {
              "regions": [
                {
                  "atoms": [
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
                    },
                    {
                      "Constant": {
                        "Array": {
                          "type": {
                            "data_type": "F32",
                            "shape": [],
                            "layout": null,
                            "memory": "Device",
                            "sharding": null
                          },
                          "bytes": "00000040"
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
                  "outputs": [
                    2
                  ],
                  "instructions": [
                    {
                      "operation": "Add",
                      "reference_transforms": [],
                      "inputs": [
                        0,
                        1
                      ],
                      "outputs": [
                        2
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

        // A region that is attached twice is encoded once and referenced by its arena index, the transform path of
        // every reference access is detached onto its instruction, and identities are numbered by first occurrence.
        let mut encoder = SerializationEncoder::new();
        let wire = nested_program().encode(&mut encoder).unwrap();
        assert_eq!(wire.entry, 1);
        assert_eq!(wire.regions.len(), 2);
        assert_eq!(wire.regions[1].instructions[2].regions, vec![0, 0]);
        assert_eq!(
            wire.regions[1].instructions[1].reference_transforms,
            vec![SerializedReferenceAccessDescriptor {
                input_index: 0,
                transforms: vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Dynamic,
                }],
            }],
        );
        assert_eq!(
            wire.regions[1].instructions[3].reference_transforms,
            vec![SerializedReferenceAccessDescriptor {
                input_index: 0,
                transforms: vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(0),
                }],
            }],
        );
        assert_eq!(
            encoder.variables(),
            &[
                SerializedDimensionVariable::new("rows", 2, Some(6)),
                SerializedDimensionVariable::new("columns", 1, Some(4)),
                SerializedDimensionVariable::new("rows + columns", 3, Some(9)),
            ],
        );
    }

    #[test]
    fn test_program_encode_region_depth_limit() {
        // Nest callees until the region depth reaches the limit, which a transport document still accepts.
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, TestSerializableOperation>::new();
        let input = builder.add_input(scalar.clone());
        let mut program: TestProgram = builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let nest = |callee: TestProgram| -> TestProgram {
            let callee = Arc::new(callee);
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, TestSerializableOperation>::new();
            let region = builder.intern_callee(&callee, None).unwrap();
            let input = builder.add_input(scalar.clone());
            let output = builder
                .add_instruction(TestSerializableOperation::Call { slot_count: 1 }, vec![region], vec![input], None)
                .unwrap()[0];
            builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        for _ in 1..MAXIMUM_SERIALIZED_REGION_DEPTH {
            program = nest(program);
        }
        assert_eq!(
            program.encode(&mut SerializationEncoder::new()).map(|wire| wire.regions.len()),
            Ok(MAXIMUM_SERIALIZED_REGION_DEPTH),
        );

        // One more level exceeds the limit.
        assert_eq!(
            nest(program).encode(&mut SerializationEncoder::new()),
            Err(SerializationError::unsupported(format!(
                "region nesting deeper than {MAXIMUM_SERIALIZED_REGION_DEPTH}",
            ))),
        );
    }

    #[test]
    fn test_program_decode() {
        let program = nested_program();
        let mut encoder = SerializationEncoder::new();
        let wire = program.encode(&mut encoder).unwrap();

        // The document survives a format roundtrip unchanged.
        let json = serde_json::to_string(&wire).unwrap();
        let reparsed: TestSerializedProgram = serde_json::from_str(&json).unwrap();
        assert_eq!(reparsed, wire);

        // Decoding restores the shared region, the transform paths, the finalized operation, and the provenance.
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded = TestProgram::decode(reparsed, &decoder).unwrap();
        assert_eq!(decoded.regions().len(), 2);
        assert_eq!(decoded.instructions()[2].regions(), &[RegionId::new(0), RegionId::new(0)]);
        assert_eq!(decoded.instructions()[1].operation(), program.instructions()[1].operation());
        assert_eq!(decoded.instructions()[3].operation(), program.instructions()[3].operation());
        assert_eq!(decoded.instructions()[2].provenance(), program.instructions()[2].provenance());
        assert_eq!(decoded.to_string(), program.to_string());
        assert_eq!(
            decoded.to_string(),
            indoc! {"
                lambda %0:dimension<rows ∈ [2, 6)>, %1:dimension<columns ∈ [1, 4)>, %2:ref<f32[2]> .
                let %3:i32[] = const 1
                    %4:dimension<rows + columns ∈ [3, 9)> = dimension_add %0 %1
                    %5:f32[] = reference_read %2 %3
                    %6:f32[] = test_call %5 [
                        callee_0=^0={
                            lambda %0:f32[] .
                            let %1:f32[] = test_finalized %0
                            in (%1)
                        },
                        callee_1=^0,
                    ]
                    () = reference_write %2 %6
                in (%4)"},
        );
    }

    #[test]
    fn test_program_decode_validation_errors() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, TestSerializableOperation>::new();
        let input = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::F32)));
        let output = builder
            .add_instruction(TestSerializableOperation::Add(AddOperation::new()), vec![], vec![input, input], None)
            .unwrap()[0];
        let program: TestProgram = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let wire = program.encode(&mut SerializationEncoder::new()).unwrap();
        let decoder = SerializationDecoder::new(Vec::new());

        // An entry index outside the arena.
        let mut invalid = wire.clone();
        invalid.entry = 5;
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("entry region is out of bounds"),
        );

        // An atom index outside the region on a region input, a region output, an instruction input, and an
        // instruction output.
        let mut invalid = wire.clone();
        invalid.regions[0].inputs[0] = 99;
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("atom index is out of bounds"),
        );
        let mut invalid = wire.clone();
        invalid.regions[0].outputs[0] = 99;
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("atom index is out of bounds"),
        );
        let mut invalid = wire.clone();
        invalid.regions[0].instructions[0].inputs[0] = 99;
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("atom index is out of bounds"),
        );
        let mut invalid = wire.clone();
        invalid.regions[0].instructions[0].outputs[0] = 99;
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("atom index is out of bounds"),
        );

        // A region edge that names the region itself or a later one.
        let mut invalid = wire.clone();
        invalid.regions[0].instructions[0].regions = vec![0];
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("region edge must reference an earlier arena entry"),
        );

        // An error of the finalization hook, which runs before type inference.
        let mut invalid = wire.clone();
        invalid.regions[0].instructions[0].operation = TestOperationWire::Finalized;
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("`test_finalized` expects 1 input"),
        );

        // An output count that differs from the inferred one, a constant output atom, and an output atom of another
        // type.
        let mut invalid = wire.clone();
        invalid.regions[0].instructions[0].outputs = vec![];
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("operation `add` produces 1 outputs but the instruction declares 0"),
        );
        let mut invalid = wire.clone();
        invalid.regions[0].atoms[1] = SerializedAtom::Constant(
            ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())
                .encode(&mut SerializationEncoder::new())
                .unwrap(),
        );
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("instruction output atom was not a variable"),
        );
        let mut invalid = wire.clone();
        invalid.regions[0].atoms[1] = SerializedAtom::Variable(SerializedArrayIrType::Array(
            ArrayType::scalar(DataType::F64).encode(&mut SerializationEncoder::new()).unwrap(),
        ));
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid(
                "operation `add` output 0 has type `f32[]` but the instruction output atom has type `f64[]`",
            ),
        );

        // A document that needs more records than the cumulative budget of its decoder has left.
        let exhausted_decoder = SerializationDecoder::new(Vec::new());
        assert_eq!(exhausted_decoder.validate_records(MAXIMUM_SERIALIZED_RECORDS - 1), Ok(()));
        assert_eq!(
            TestProgram::decode(wire, &exhausted_decoder).unwrap_err(),
            SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}")),
        );
    }

    #[test]
    fn test_program_decode_reference_transforms() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, TestSerializableOperation>::new();
        let reference =
            builder.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [2]))));
        let index = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
        let value = builder
            .add_instruction(
                TestSerializableOperation::ReferenceRead(ReferenceReadOperation::new().with_transforms(vec![
                    ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
                ])),
                vec![],
                vec![reference, index],
                None,
            )
            .unwrap()[0];
        let program: TestProgram = builder.build(vec![value], vec![Placeholder], vec![Placeholder]).unwrap();
        let wire = program.encode(&mut SerializationEncoder::new()).unwrap();
        let decoder = SerializationDecoder::new(Vec::new());

        // The operation record holds no transforms. They are reattached from the descriptor of the instruction.
        assert_eq!(wire.regions[0].instructions[0].operation, TestOperationWire::ReferenceRead);
        let decoded = TestProgram::decode(wire.clone(), &decoder).unwrap();
        assert_eq!(decoded.instructions()[0].operation(), program.instructions()[0].operation());

        // The descriptors must name exactly the reference inputs that the operation accesses.
        let mut invalid = wire.clone();
        invalid.regions[0].instructions[0].reference_transforms.clear();
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("reference transform descriptors do not match the operation's access inputs"),
        );
        let mut invalid = wire.clone();
        invalid.regions[0].instructions[0].reference_transforms[0].input_index = 1;
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid("reference transform descriptors do not match the operation's access inputs"),
        );

        // A path that binds fewer dynamic index inputs than the instruction supplies is rejected.
        let mut invalid = wire;
        invalid.regions[0].instructions[0].reference_transforms[0].transforms =
            vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) }];
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid(
                "operation `reference_read` reference transforms require 1 inputs but the instruction has 2",
            ),
        );
    }

    #[test]
    fn test_program_decode_output_identities() {
        let rows = DimensionType::new("rows", DimensionBounds::new(3, Some(6)).unwrap());
        let columns = DimensionType::new("columns", DimensionBounds::new(0, Some(4)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, TestSerializableOperation>::new();
        let left = builder.add_input(ArrayIrType::Dimension(rows.clone()));
        let right = builder.add_input(ArrayIrType::Dimension(columns.clone()));
        let sum = builder
            .add_instruction(
                TestSerializableOperation::DimensionAdd(DimensionAddOperation::new(&rows, &columns).unwrap()),
                vec![],
                vec![left, right],
                None,
            )
            .unwrap()[0];
        let program: TestProgram = builder.build(vec![sum], vec![Placeholder; 2], vec![Placeholder]).unwrap();
        let mut encoder = SerializationEncoder::new();
        let wire = program.encode(&mut encoder).unwrap();
        let mut variables = encoder.into_variables();
        assert_eq!(
            variables,
            vec![
                SerializedDimensionVariable::new("rows", 3, Some(6)),
                SerializedDimensionVariable::new("columns", 0, Some(4)),
                SerializedDimensionVariable::new("rows + columns", 3, Some(9)),
            ],
        );
        assert_eq!(
            wire.regions[0].atoms[2],
            SerializedAtom::Variable(SerializedArrayIrType::Dimension(SerializedDimension::Dynamic(2))),
        );
        variables.push(SerializedDimensionVariable::new("renamed", 3, Some(9)));
        variables.push(SerializedDimensionVariable::new("narrow", 3, Some(5)));
        variables.push(SerializedDimensionVariable::new("wide", 0, None));
        let decoder = SerializationDecoder::from_variables(variables).unwrap();

        // The fresh identity that type inference mints for the sum is renamed to the identity of the output atom,
        // whichever table entry that atom names, as long as their bounds are equal.
        let decoded = TestProgram::decode(wire.clone(), &decoder).unwrap();
        assert_eq!(
            decoded.entry_region().atoms()[2].r#type().into_owned(),
            ArrayIrType::Dimension(DimensionType::from(decoder.variable(2).unwrap())),
        );
        let mut renamed = wire.clone();
        renamed.regions[0].atoms[2] =
            SerializedAtom::Variable(SerializedArrayIrType::Dimension(SerializedDimension::Dynamic(3)));
        let decoded = TestProgram::decode(renamed, &decoder).unwrap();
        assert_eq!(
            decoded.entry_region().atoms()[2].r#type().into_owned(),
            ArrayIrType::Dimension(DimensionType::from(decoder.variable(3).unwrap())),
        );

        // An output atom cannot claim an identity that is already in scope, because that would forge an equality
        // between the sum and one of its operands.
        let mut invalid = wire.clone();
        invalid.regions[0].atoms[2] =
            SerializedAtom::Variable(SerializedArrayIrType::Dimension(SerializedDimension::Dynamic(0)));
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid(
                "operation `dimension_add` output type identity `rows + columns` does not match instruction output \
                 atom identity `rows`",
            ),
        );

        // The bounds of the output atom must equal the inferred ones. Narrower and wider bounds are both rejected.
        let mut invalid = wire.clone();
        invalid.regions[0].atoms[2] =
            SerializedAtom::Variable(SerializedArrayIrType::Dimension(SerializedDimension::Dynamic(4)));
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid(
                "operation `dimension_add` output 0 has type `dimension<rows + columns ∈ [3, 9)>` but the \
                 instruction output atom has type `dimension<narrow ∈ [3, 5)>`",
            ),
        );
        let mut invalid = wire;
        invalid.regions[0].atoms[2] =
            SerializedAtom::Variable(SerializedArrayIrType::Dimension(SerializedDimension::Dynamic(5)));
        assert_eq!(
            TestProgram::decode(invalid, &decoder).unwrap_err(),
            SerializationError::invalid(
                "operation `dimension_add` output 0 has type `dimension<rows + columns ∈ [3, 9)>` but the \
                 instruction output atom has type `dimension<wide ∈ [0, ∞)>`",
            ),
        );
    }

    #[test]
    fn test_program_decode_region_depth_limit() {
        // Construct a chain of nested regions one deeper than `MAXIMUM_SERIALIZED_REGION_DEPTH`.
        let depth_count = MAXIMUM_SERIALIZED_REGION_DEPTH + 1;
        let scalar_wire = ArrayType::scalar(DataType::F32).encode(&mut SerializationEncoder::new()).unwrap();
        let mut regions = Vec::with_capacity(depth_count);
        regions.push(SerializedRegion {
            atoms: vec![SerializedAtom::Variable(SerializedArrayIrType::Array(scalar_wire.clone()))],
            inputs: vec![0],
            outputs: vec![0],
            instructions: vec![],
        });
        for region_index in 1..depth_count {
            regions.push(SerializedRegion {
                atoms: vec![
                    SerializedAtom::Variable(SerializedArrayIrType::Array(scalar_wire.clone())),
                    SerializedAtom::Variable(SerializedArrayIrType::Array(scalar_wire.clone())),
                ],
                inputs: vec![0],
                outputs: vec![1],
                instructions: vec![SerializedInstruction {
                    operation: TestOperationWire::Call { slot_count: 1 },
                    reference_transforms: vec![],
                    inputs: vec![0],
                    outputs: vec![1],
                    regions: vec![region_index - 1],
                    provenance: Provenance::unknown().encode(&mut SerializationEncoder::new()).unwrap(),
                }],
            });
        }
        let wire: TestSerializedProgram = ProgramDocument { regions, entry: depth_count - 1 };
        assert_eq!(
            TestProgram::decode(wire, &SerializationDecoder::new(Vec::new())).unwrap_err(),
            SerializationError::invalid(format!("region nesting exceeds {MAXIMUM_SERIALIZED_REGION_DEPTH}")),
        );
    }
}
