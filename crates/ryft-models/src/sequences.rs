//! Inputs and aligned next token targets shared by decoders.
//!
//! Use [`DecoderInputs::pack`] to shift rendered supervision within each document for teacher forcing. Use
//! [`DecoderInputs::new`] for prepared arrays, including chunks continuing a previous sequence.

use std::ops::Range;

use ryft_core::{Add, And, Array, ArrayMemberType, ArrayOperations, DataType, Or, Parameter, ProgramError};
use ryft_macros::Parameterized;
use ryft_sequences::RenderedConversation;

use crate::layers::{delay, static_shape};

/// Inputs of a decoder for a batch of token sequences. A sequence may pack several documents one after another, and it
/// may end with padding.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct DecoderInputs<P: Parameter> {
    /// Token identifiers, as an `i32` array of shape `[batch, sequence]`.
    tokens: P,

    /// Position of every token within its document, as an `i32` array of shape `[batch, sequence]`. Positions start at
    /// zero and increase by one within a document.
    positions: P,

    /// Identifier of the document of every token within its sequence, as an `i32` array of shape `[batch, sequence]`.
    /// Tokens attend and convolve only within their own document.
    segments: P,

    /// Whether every position holds a token rather than padding, as a Boolean array of shape `[batch, sequence]`.
    valid: P,
}

impl<P: Parameter> DecoderInputs<P> {
    /// Groups arrays of shape `[batch, sequence]`. Tokens, positions and segments are `i32`, validity is Boolean. Each
    /// document forms one contiguous segment, with absolute positions starting at zero.
    #[inline]
    pub fn new(tokens: P, positions: P, segments: P, valid: P) -> Self {
        Self { tokens, positions, segments, valid }
    }

    /// Returns the token identifiers.
    #[inline]
    pub fn tokens(&self) -> &P {
        &self.tokens
    }

    /// Returns the position of every token within its document.
    #[inline]
    pub fn positions(&self) -> &P {
        &self.positions
    }

    /// Returns the identifier of the document of every token within its sequence.
    #[inline]
    pub fn segments(&self) -> &P {
        &self.segments
    }

    /// Returns whether every position holds a token rather than padding.
    #[inline]
    pub fn valid(&self) -> &P {
        &self.valid
    }
}

impl DecoderInputs<Array> {
    /// Packs documents into one padded row. Each supervised token contributes unit weight at its predecessor, excluding
    /// the first token of each document and media placeholders.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the documents do not fit, a document is empty or a token or extent exceeds the
    /// range of an `i32`.
    pub fn pack(documents: &[RenderedConversation], length: usize) -> Result<(Self, Targets<Array>), ProgramError> {
        let count = documents.iter().try_fold(0usize, |count, document| count.checked_add(document.tokens().len()));
        if length == 0
            || length > i32::MAX as usize
            || documents.is_empty()
            || documents.iter().any(|document| document.tokens().is_empty())
            || count.is_none_or(|count| count > length)
        {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected non-empty documents fitting a row of length `{length}` in `1..=i32::MAX`"),
            });
        }

        let mut tokens = vec![0i32; length];
        let mut positions = vec![0i32; length];
        let mut segments = vec![documents.len() as i32; length];
        let mut valid = vec![false; length];
        let mut labels = vec![0i32; length];
        let mut weights = vec![0f32; length];
        let mut start = 0;
        for (segment, document) in documents.iter().enumerate() {
            for (position, &token) in document.tokens().iter().enumerate() {
                let index = start + position;
                tokens[index] = i32::try_from(token).map_err(|_| ProgramError::InvalidArgument {
                    message: format!("token identifier `{token}` exceeds `i32::MAX`"),
                })?;
                positions[index] = position as i32;
                segments[index] = segment as i32;
                valid[index] = true;

                if position > 0 && document.supervision()[position] {
                    labels[index - 1] = tokens[index];
                    weights[index - 1] = 1.0;
                }
            }

            start += document.tokens().len();
        }

        let inputs = Self::new(
            Array::matrix(1, length, tokens)?,
            Array::matrix(1, length, positions)?,
            Array::matrix(1, length, segments)?,
            Array::matrix(1, length, valid)?,
        );
        let targets = Targets::new(Array::matrix(1, length, labels)?, Array::matrix(1, length, weights)?);
        Ok((inputs, targets))
    }
}

impl<V: ArrayOperations> DecoderInputs<V>
where
    V::Type: ArrayMemberType,
{
    /// Checks array types, non-empty extents and active token bounds and returns the batch and sequence lengths. The
    /// batch producer establishes document boundaries and continuity with prior state.
    pub fn validate(&self, vocabulary_size: usize) -> Result<(usize, usize), ProgramError> {
        let shape = static_shape(&self.tokens)?;
        let [batch, length] = shape[..] else {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected decoder tokens of shape `[batch, sequence]` but got `{shape:?}`"),
            });
        };
        if batch == 0 || length == 0 || batch.checked_mul(length).is_none_or(|count| count > i32::MAX as usize) {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected between 1 and `i32::MAX` token slots but got shape `{shape:?}`"),
            });
        }

        validate_array(&self.tokens, "tokens", DataType::I32, &shape)?;
        validate_array(&self.positions, "positions", DataType::I32, &shape)?;
        validate_array(&self.segments, "segments", DataType::I32, &shape)?;
        validate_array(&self.valid, "validity mask", DataType::Boolean, &shape)?;

        let tokens = self.valid.select(&self.tokens, &self.tokens.zero_like()?)?;
        validate_indices(&tokens, vocabulary_size, "token identifier outside the vocabulary")?;
        Ok((batch, length))
    }

    /// Checks a full sequence, including increasing segment identifiers, positions starting at zero and trailing
    /// padding. For chunks with prior history use [`Self::validate`] and check against the cache.
    pub fn validate_documents(&self, vocabulary_size: usize) -> Result<(usize, usize), ProgramError> {
        let shape = self.validate(vocabulary_size)?;
        let previous = delay(&self.segments, 1)?;
        let first = self.positions.iota_like(1, DataType::I32)?.equal(&self.positions.zero_like()?)?;
        let start = Or::or(&first, &self.segments.greater_than(&previous)?)?;
        let same = self.segments.equal(&previous)?;

        // A later document cannot reuse an earlier identifier, even if its positions start over.
        let ordered = Or::or(&start, &same)?;
        let contiguous = Or::or(&first, &delay(&self.valid, 1)?)?;
        let next = Add::add(&delay(&self.positions, 1)?, &self.positions.fill_like(1i32)?)?;
        let position = self.positions.equal(&start.select(&self.positions.zero_like()?, &next)?)?;
        let valid = And::and(&And::and(&ordered, &contiguous)?, &position)?;
        let padding = self.valid.equal(&self.valid.zero_like()?)?;
        Or::or(&padding, &valid)?.reduce_all(&[0, 1])?.assert(
            "expected contiguous documents with increasing segments, positions starting at zero and trailing padding",
            &[],
        )?;
        Ok(shape)
    }
}

/// Next token labels and their non-negative supervision weights. The input at position `t` predicts the label at
/// position `t`. Use [`DecoderInputs::pack`] to shift a renderer's mask and tokens together.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Targets<P: Parameter> {
    /// Token identifiers to predict, as an `i32` array with the shape of the decoder tokens.
    labels: P,

    /// Supervision weight of every label, as an `f32` array with the shape of the decoder tokens.
    weights: P,
}

impl<P: Parameter> Targets<P> {
    /// Groups already aligned `i32` labels and `f32` weights with the same shape as the decoder tokens.
    pub fn new(labels: P, weights: P) -> Self {
        Self { labels, weights }
    }

    /// Returns the token identifiers to predict.
    pub fn labels(&self) -> &P {
        &self.labels
    }

    /// Returns the supervision weights. A zero excludes a position from both the loss and its denominator.
    pub fn weights(&self) -> &P {
        &self.weights
    }
}

impl<V: ArrayOperations> Targets<V>
where
    V::Type: ArrayMemberType,
{
    /// Checks alignment with the inputs and returns labels suitable for scoring. Ignored labels become zero so that an
    /// invalid index cannot produce a NaN before weighting.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible arrays, non-finite or negative weights, supervision on padding, or a
    /// supervised label outside the vocabulary.
    pub fn validate_labels(&self, inputs: &DecoderInputs<V>, vocabulary_size: usize) -> Result<V, ProgramError> {
        let shape = static_shape(inputs.tokens())?;
        let [batch, length] = shape[..] else {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected tokens of shape `[batch, sequence]` but got `{shape:?}`"),
            });
        };
        validate_array(inputs.valid(), "validity mask", DataType::Boolean, &shape)?;
        let labels = self.validate_supervision(batch, length, vocabulary_size)?;
        Or::or(inputs.valid(), &self.weights.equal(&self.weights.zero_like()?)?)?
            .reduce_all(&[0, 1])?
            .assert("padding must have zero supervision weight", &[])?;
        Ok(labels)
    }

    /// Validates the labels and weights against `[batch, length]` and returns the supervised labels, with ignored
    /// labels replaced by zero. Unlike [`Self::validate_labels`], it does not check padding, so it also serves scoring
    /// of already projected logits.
    pub(crate) fn validate_supervision(
        &self,
        batch: usize,
        length: usize,
        vocabulary_size: usize,
    ) -> Result<V, ProgramError> {
        validate_array(&self.labels, "labels", DataType::I32, &[batch, length])?;
        validate_array(&self.weights, "weights", DataType::F32, &[batch, length])?;

        let finite = self.weights.less_than_or_equal(&self.weights.fill_like(f32::MAX)?)?;
        And::and(&finite, &self.weights.greater_than_or_equal(&self.weights.zero_like()?)?)?
            .reduce_all(&[0, 1])?
            .assert("supervision weights must be finite and non-negative", &[])?;
        let labels = self
            .weights
            .greater_than(&self.weights.zero_like()?)?
            .select(&self.labels, &self.labels.zero_like()?)?;
        validate_indices(&labels, vocabulary_size, "supervised label outside the vocabulary")?;
        Ok(labels)
    }
}

/// Replaces the token embeddings in one non-empty media span with the corresponding learned features. The embeddings
/// have shape `[batch, sequence, width]` and the features have shape `[span.len(), width]`. Both arrays must have the
/// same element type. Gradients flow into the features and into the unchanged positions of the embeddings.
pub fn insert_features<V: ArrayOperations>(
    embeddings: &V,
    features: &V,
    row: usize,
    span: Range<usize>,
) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let shape = static_shape(embeddings)?;
    if shape.len() != 3
        || row >= shape[0]
        || span.is_empty()
        || span.end > shape[1]
        || static_shape(features)? != [span.len(), shape[2]]
    {
        return Err(ProgramError::InvalidArgument {
            message: format!("media features do not fit row `{row}` and span `{span:?}` of embeddings `{shape:?}`"),
        });
    }
    embeddings.update_slice(&features.reshape([1, span.len(), shape[2]])?, &[row, span.start, 0])
}

/// Converts embeddings that a caller supplies to a `model` in place of its token lookup to `compute_type` and zeros
/// their padding rows. The Boolean `valid` mask has shape `[batch, sequence, 1]`, and the `F32` or `BF16` embeddings
/// must have shape `[batch, sequence, width]`.
pub(crate) fn prepare_embeddings<V: ArrayOperations>(
    model: &str,
    embeddings: &V,
    valid: &V,
    width: usize,
    compute_type: DataType,
) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let mut shape = static_shape(valid)?;
    shape.pop();
    shape.push(width);
    if static_shape(embeddings)? != shape
        || !matches!(embeddings.r#type().as_array_type()?.data_type(), DataType::BF16 | DataType::F32)
    {
        return Err(ProgramError::InvalidArgument {
            message: format!("expected {model} embeddings of shape `[batch, sequence, hidden]` in `f32` or `bf16`"),
        });
    }

    // A masked attention weight of zero still propagates NaNs from unused value rows.
    let embeddings = embeddings.convert_element_type(compute_type)?;
    valid.select(&embeddings, &embeddings.zero_like()?)
}

/// Checks the element type and all extents without inspecting array data.
pub(crate) fn validate_array<V: ArrayOperations>(
    value: &V,
    name: &str,
    data_type: DataType,
    shape: &[usize],
) -> Result<(), ProgramError>
where
    V::Type: ArrayMemberType,
{
    let r#type = value.r#type();
    let array = r#type.as_array_type()?;
    if array.data_type() != data_type || array.static_dimensions().as_deref() != Some(shape) {
        return Err(ProgramError::InvalidArgument {
            message: format!("expected {name} of type `{data_type}` and shape `{shape:?}` but got `{array}`"),
        });
    }
    Ok(())
}

/// Checks each index before an operation that would otherwise silently clamp it.
pub(crate) fn validate_indices<V: ArrayOperations>(indices: &V, count: usize, message: &str) -> Result<(), ProgramError>
where
    V::Type: ArrayMemberType,
{
    if count == 0 || count > i32::MAX as usize {
        return Err(ProgramError::InvalidArgument { message: format!("invalid index bound `{count}`") });
    }
    let axes = (0..indices.r#type().as_array_type()?.rank()).collect::<Vec<_>>();
    And::and(
        &indices.greater_than_or_equal(&indices.zero_like()?)?,
        &indices.less_than(&indices.fill_like(count as i32)?)?,
    )?
    .reduce_all(&axes)?
    .assert(message, &[])
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use pretty_assertions::assert_eq;
    use ryft_core::{AssertionError, Reduce, ReductionKind, Reshape, Typed, differentiate_at};
    use ryft_sequences::{Alignment, AlignmentBuilder, Messages, Projection, Tokens};

    use super::*;

    /// Returns decoder inputs of shape `[1, 3]` with the provided metadata and in-vocabulary tokens.
    fn decoder_inputs(segments: Vec<i32>, positions: Vec<i32>, valid: Vec<bool>) -> DecoderInputs<Array> {
        DecoderInputs::new(
            Array::matrix(1, 3, vec![1i32; 3]).unwrap(),
            Array::matrix(1, 3, positions).unwrap(),
            Array::matrix(1, 3, segments).unwrap(),
            Array::matrix(1, 3, valid).unwrap(),
        )
    }

    #[test]
    fn test_decoder_inputs_pack() {
        // The image provides context for token 4. Neither its placeholders nor the start of document 2 are targets.
        let image_span = 1..3;
        let first = RenderedConversation::new(vec![1, 2, 3, 4], vec![true, false, false, true])
            .unwrap()
            .with_image_spans(vec![image_span])
            .unwrap();
        let second = RenderedConversation::new(vec![5, 6, 7], vec![true, false, true]).unwrap();
        let documents = [first, second];
        let (inputs, targets) = DecoderInputs::pack(&documents, 8).unwrap();
        assert_eq!(inputs.validate_documents(8), Ok((1, 8)));
        assert_eq!(inputs.tokens().elements::<i32>().unwrap(), [1, 2, 3, 4, 5, 6, 7, 0]);
        assert_eq!(inputs.positions().elements::<i32>().unwrap(), [0, 1, 2, 3, 0, 1, 2, 0]);
        assert_eq!(inputs.segments().elements::<i32>().unwrap(), [0, 0, 0, 0, 1, 1, 1, 2]);
        assert_eq!(inputs.valid().elements::<bool>().unwrap(), [true, true, true, true, true, true, true, false]);
        assert_eq!(targets.weights().elements::<f32>().unwrap(), [0., 0., 1., 0., 0., 1., 0., 0.]);
        assert_eq!(targets.validate_labels(&inputs, 8).unwrap().elements::<i32>().unwrap(), [0, 0, 4, 0, 0, 7, 0, 0]);
        assert!(matches!(
            DecoderInputs::pack(&documents, 6),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected non-empty documents fitting a row of length `6` in `1..=i32::MAX`",
        ));
    }

    #[test]
    fn test_decoder_inputs_pack_message_origins() {
        // Messages 1 and 2 share a token in both documents. The format generates the last token of the first document
        // and the second token of the second one.
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(0..1, 0..1);
        builder.add_shared(1..3, 1..2);
        builder.add_generated(2..3);
        let first: Alignment<Messages, Tokens> = builder.build(3, 3).unwrap();
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(0..1, 0..1);
        builder.add_generated(1..2);
        builder.add_shared(1..3, 2..3);
        builder.add_shared(2..3, 3..4);
        let second: Alignment<Messages, Tokens> = builder.build(3, 4).unwrap();
        let alignments = [first, second];
        let documents = [
            RenderedConversation::new(vec![1, 2, 3], vec![false, true, true]).unwrap(),
            RenderedConversation::new(vec![4, 5, 6, 7], vec![true, false, true, true]).unwrap(),
        ];
        let (inputs, targets) = DecoderInputs::pack(&documents, 8).unwrap();

        // An index identifies a message only within its document, whose start moves the positions of its tokens. The
        // token at position `i` of a document is the target of the input before it.
        let targets_of = |document: usize, messages: Range<usize>| {
            let start = documents[..document].iter().map(|document| document.tokens().len()).sum::<usize>();
            let positions = alignments[document].targets(from_ref(&messages), Projection::Overlapping).unwrap();
            let positions = positions.into_iter().flatten();
            positions
                .filter(|&position| position > 0 && documents[document].supervision()[position])
                .map(|position| start + position - 1)
                .collect::<Vec<_>>()
        };
        assert!(targets_of(0, 0..1).is_empty());
        assert_eq!(targets_of(0, 1..2), [0]);
        assert_eq!(targets_of(0, 2..3), [0]);
        assert_eq!(targets_of(0, 1..3), [0]);
        assert!(targets_of(1, 0..1).is_empty());
        assert_eq!(targets_of(1, 1..2), [4]);
        assert_eq!(targets_of(1, 2..3), [4, 5]);

        // Input 1 predicts the generated token. Input 2 is the last one of its document and predicts nothing, although
        // the next document starts with a supervised token. The padding belongs to neither document.
        assert_eq!(targets.weights().elements::<f32>().unwrap(), [1., 1., 0., 0., 1., 1., 0., 0.]);
        assert_eq!(targets.validate_labels(&inputs, 8).unwrap().elements::<i32>().unwrap(), [2, 3, 0, 0, 6, 7, 0, 0]);
        assert_eq!(inputs.segments().elements::<i32>().unwrap(), [0, 0, 0, 1, 1, 1, 1, 2]);
    }

    #[test]
    fn test_decoder_inputs_validate() {
        let tokens = Array::matrix(1, 2, vec![1i32, -1]).unwrap();
        let positions = Array::matrix(1, 2, vec![0i32, 0]).unwrap();
        let valid = Array::matrix(1, 2, vec![true, false]).unwrap();
        let inputs = DecoderInputs::new(tokens, positions.clone(), positions, valid);
        assert_eq!(inputs.validate(2), Ok((1, 2)));
        let error = inputs.validate(1).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "token identifier outside the vocabulary",
        ));

        // Shapes and data types are checked before any token.
        let tokens = Array::vector(vec![1i32, 0]).unwrap();
        let inputs = DecoderInputs::new(tokens.clone(), tokens.clone(), tokens.clone(), tokens);
        assert!(matches!(
            inputs.validate(2),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected decoder tokens of shape `[batch, sequence]` but got `[2]`",
        ));
        let tokens = Array::matrix(0, 2, Vec::<i32>::new()).unwrap();
        let inputs = DecoderInputs::new(tokens.clone(), tokens.clone(), tokens.clone(), tokens);
        assert!(matches!(
            inputs.validate(2),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected between 1 and `i32::MAX` token slots but got shape `[0, 2]`",
        ));
        let tokens = Array::matrix(1, 2, vec![1i32, 0]).unwrap();
        let positions = Array::matrix(1, 2, vec![0f32, 1.]).unwrap();
        let valid = Array::matrix(1, 2, vec![true, true]).unwrap();
        let inputs = DecoderInputs::new(tokens.clone(), positions, tokens, valid);
        assert!(matches!(
            inputs.validate(2),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected positions of type `i32` and shape `[1, 2]` but got `f32[1, 2]`",
        ));
    }

    #[test]
    fn test_decoder_inputs_validate_documents() {
        let inputs = decoder_inputs(vec![2, 2, 5], vec![0, 1, 0], vec![true; 3]);
        assert_eq!(inputs.validate_documents(2), Ok((1, 3)));

        // Reusing a segment, failing to reset positions and resuming after padding each break isolation.
        let expected =
            "expected contiguous documents with increasing segments, positions starting at zero and trailing padding";
        let error = decoder_inputs(vec![2, 5, 2], vec![0, 0, 0], vec![true; 3]).validate_documents(2).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == expected,
        ));
        let error = decoder_inputs(vec![2, 2, 5], vec![0, 1, 2], vec![true; 3]).validate_documents(2).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == expected,
        ));
        let error = decoder_inputs(vec![2, 2, 5], vec![0, 1, 0], vec![true, false, true])
            .validate_documents(2)
            .unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == expected,
        ));
    }

    #[test]
    fn test_targets_validate_labels() {
        let document = RenderedConversation::new(vec![1, 2], vec![false, true]).unwrap();
        let (inputs, targets) = DecoderInputs::pack(&[document], 3).unwrap();
        let weights = Array::matrix(1, 3, vec![1f32, 0.0, 0.25]).unwrap();
        let error = Targets::new(targets.labels().clone(), weights).validate_labels(&inputs, 3).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "padding must have zero supervision weight",
        ));

        let labels = Array::matrix(1, 3, vec![3i32, 0, 0]).unwrap();
        let error = Targets::new(labels, targets.weights().clone()).validate_labels(&inputs, 3).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "supervised label outside the vocabulary",
        ));
    }

    #[test]
    fn test_insert_features() {
        let embeddings = Array::vector(vec![1f32, 2., 3.]).unwrap().reshape([1, 3, 1]).unwrap();
        let features = Array::matrix(1, 1, vec![7f32]).unwrap();
        let output = insert_features(&embeddings, &features, 0, 1..2).unwrap();
        assert_eq!(output.elements::<f32>().unwrap(), [1., 7., 3.]);
        assert!(matches!(
            insert_features(&embeddings, &features, 0, 1..3),
            Err(ProgramError::InvalidArgument { message })
                if message == "media features do not fit row `0` and span `1..3` of embeddings `[1, 3, 1]`",
        ));

        let (embeddings, features) = differentiate_at((embeddings, features))
            .gradient(|(embeddings, features)| {
                insert_features(&embeddings, &features, 0, 1..2)?.reduce(&[0, 1, 2], ReductionKind::Sum)
            })
            .unwrap();
        assert_eq!(embeddings.elements::<f32>().unwrap(), [1., 0., 1.]);
        assert_eq!(features.elements::<f32>().unwrap(), [1.]);
    }

    #[test]
    fn test_prepare_embeddings() {
        // Padding rows become zeros even when they hold NaNs.
        let valid = Array::vector(vec![true, false]).unwrap().reshape([1, 2, 1]).unwrap();
        let embeddings = Array::vector(vec![1f32, 2., f32::NAN, f32::NAN]).unwrap().reshape([1, 2, 2]).unwrap();
        let output = prepare_embeddings("Test", &embeddings, &valid, 2, DataType::BF16).unwrap();
        assert_eq!(output.r#type().data_type(), DataType::BF16);
        assert_eq!(output.converted_to(DataType::F32).unwrap().elements::<f32>().unwrap(), [1., 2., 0., 0.]);

        // The width and the element type are checked.
        assert!(matches!(
            prepare_embeddings("Test", &embeddings, &valid, 3, DataType::F32),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected Test embeddings of shape `[batch, sequence, hidden]` in `f32` or `bf16`",
        ));
        let integers = Array::vector(vec![0i32; 4]).unwrap().reshape([1, 2, 2]).unwrap();
        assert!(matches!(
            prepare_embeddings("Test", &integers, &valid, 2, DataType::F32),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected Test embeddings of shape `[batch, sequence, hidden]` in `f32` or `bf16`",
        ));
    }
}
