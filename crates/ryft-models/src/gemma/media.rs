//! Alignment between rendered Gemma 4 conversations and learned media features.
//!
//! Use [`Gemma4Media::pack`] to prepare one padded row. After [embedding](crate::gemma::Gemma4Model::embed) the tokens,
//! [insert](Gemma4Media::insert) the media features and supply the resulting embeddings and
//! [visual groups](Gemma4Media::visual_groups) to the [decoder](crate::gemma::Gemma4Model::hidden_states).

use std::ops::Range;

use ryft_core::{Array, ArrayMemberType, ArrayOperations, ProgramError};
use ryft_sequences::RenderedConversation;

use crate::layers::static_shape;
use crate::sequences::validate_array;
use crate::{DecoderInputs, Targets};

/// Media locations and visual attention groups of a packed row, in the coordinates of the decoder inputs. The host
/// retains the locations. Only the visual group identifiers and the features need to reach the model.
#[derive(Clone, Debug)]
pub struct Gemma4Media {
    /// Placeholder spans of the images, in presentation order.
    images: Vec<Range<usize>>,

    /// Placeholder spans of the sampled video frames, in presentation order.
    video_frames: Vec<Range<usize>>,

    /// Placeholder spans of the audio clips, in presentation order.
    audio: Vec<Range<usize>>,

    /// Visual attention group identifiers returned by [`Self::visual_groups`].
    visual_groups: Array,
}

impl Gemma4Media {
    /// Packs rendered documents using [`DecoderInputs::pack`]. All media positions remain valid and use the padding
    /// token for Gemma's per-layer embedding lookups. Media features replace their ordinary embeddings. As in the
    /// renderer, timestamps and delimiters belong to the text stream.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the documents cannot be packed into a row of `length` tokens or an image occupies
    /// multiple placeholder spans. Gemma expects one contiguous run of features per image.
    pub fn pack(
        documents: &[RenderedConversation],
        length: usize,
    ) -> Result<(DecoderInputs<Array>, Targets<Array>, Self), ProgramError> {
        let (inputs, targets) = DecoderInputs::pack(documents, length)?;
        let mut tokens = inputs.tokens().elements::<i32>()?;
        let mut images = Vec::new();
        let mut video_frames = Vec::new();
        let mut audio = Vec::new();
        let mut groups = vec![0i32; length];
        let mut group = 0;
        let mut start = 0;
        for (index, document) in documents.iter().enumerate() {
            if document.image_groups().len() != document.image_spans().len() {
                return Err(ProgramError::InvalidArgument {
                    message: format!("expected one placeholder span per Gemma 4 image in document `{index}`"),
                });
            }

            let end = start + document.tokens().len();
            let shift = |span: &Range<usize>| start + span.start..start + span.end;
            images.extend(document.image_spans().iter().map(shift));
            video_frames.extend(document.video_spans().iter().map(shift));
            audio.extend(document.audio_spans().iter().map(shift));

            // Each contiguous run of visual placeholders forms one group. A timestamp or document boundary starts a new
            // run even when the two frames come from the same video.
            for span in document.image_spans().iter().chain(document.video_spans()) {
                groups[shift(span)].fill(1);
            }
            let mut previous = false;
            for value in &mut groups[start..end] {
                let visual = *value != 0;
                if visual {
                    group += i32::from(!previous);
                    *value = group;
                }
                previous = visual;
            }
            start = end;
        }

        for span in images.iter().chain(&video_frames).chain(&audio) {
            tokens[span.clone()].fill(0);
        }

        let inputs = DecoderInputs::new(
            Array::matrix(1, length, tokens)?,
            inputs.positions().clone(),
            inputs.segments().clone(),
            inputs.valid().clone(),
        );
        let visual_groups = Array::matrix(1, length, groups)?;
        Ok((inputs, targets, Self { images, video_frames, audio, visual_groups }))
    }

    /// Returns `i32` identifiers of shape `[1, length]`. Images and video frames have positive group identifiers. Text,
    /// audio and padding have identifier zero.
    #[inline]
    pub fn visual_groups(&self) -> &Array {
        &self.visual_groups
    }

    /// Replaces placeholders in `[1, length, width]` token embeddings. Provide one `[tokens, width]` array per image,
    /// sampled frame and audio clip in presentation order within each modality. Gradients flow into both the inserted
    /// features and the unchanged token embeddings.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for a mismatch in feature counts, shapes or element types.
    pub fn insert<V: ArrayOperations>(
        &self,
        embeddings: &V,
        images: &[V],
        video_frames: &[V],
        audio: &[V],
    ) -> Result<V, ProgramError>
    where
        V::Type: ArrayMemberType,
    {
        let shape = static_shape(embeddings)?;
        if shape.len() != 3 || shape[..2] != static_shape(&self.visual_groups)? {
            return Err(ProgramError::InvalidArgument {
                message: format!("Gemma 4 embeddings of shape `{shape:?}` do not match the packed row"),
            });
        }

        let data_type = embeddings.r#type().as_array_type()?.data_type();
        let mut replacements = Vec::new();
        for (kind, spans, features) in [
            ("image", &self.images, images),
            ("video frame", &self.video_frames, video_frames),
            ("audio", &self.audio, audio),
        ] {
            if spans.len() != features.len() {
                return Err(ProgramError::InvalidArgument {
                    message: format!("expected {} {kind} feature arrays but got {}", spans.len(), features.len()),
                });
            }
            for (span, feature) in spans.iter().zip(features) {
                validate_array(feature, kind, data_type, &[span.len(), shape[2]])?;
                replacements.push((span, feature));
            }
        }
        if replacements.is_empty() {
            return Ok(embeddings.clone());
        }

        // Merge the modalities in token order. Concatenating once avoids copying the entire row for each frame.
        replacements.sort_unstable_by_key(|(span, _)| span.start);
        let mut pieces = Vec::with_capacity(2 * replacements.len() + 1);
        let mut start = 0;
        for (span, feature) in replacements {
            if start < span.start {
                pieces.push(embeddings.slice_axis(1, start, span.start, 1)?);
            }
            pieces.push(feature.reshape([1, span.len(), shape[2]])?);
            start = span.end;
        }
        if start < shape[1] {
            pieces.push(embeddings.slice_axis(1, start, shape[1], 1)?);
        }
        V::concatenate(pieces.iter(), 1)
    }
}

#[cfg(test)]
mod tests {
    use std::iter::once;

    use pretty_assertions::assert_eq;
    use ryft_core::{Reduce, ReductionKind, Reshape, Typed, differentiate_at};

    use super::*;

    /// Two images separated by text and another image just across a document boundary.
    fn documents() -> [RenderedConversation; 2] {
        [
            RenderedConversation::new(vec![1, 99, 99, 2, 99], vec![false; 5])
                .unwrap()
                .with_image_spans(vec![1..3, 4..5])
                .unwrap(),
            RenderedConversation::new(vec![99, 99, 3], vec![false; 3])
                .unwrap()
                .with_image_spans(once(0..2).collect())
                .unwrap(),
        ]
    }

    #[test]
    fn test_gemma_4_media_pack() {
        let (inputs, _, media) = Gemma4Media::pack(&documents(), 9).unwrap();
        assert_eq!(inputs.tokens().elements::<i32>().unwrap(), vec![1, 0, 0, 2, 0, 0, 0, 3, 0]);
        assert_eq!(
            inputs.valid().elements::<bool>().unwrap(),
            vec![true, true, true, true, true, true, true, true, false],
        );

        // The spans of the second document start after the five tokens of the first.
        assert_eq!(media.images, vec![1..3, 4..5, 5..7]);
        assert!(media.video_frames.is_empty());
        assert!(media.audio.is_empty());
    }

    #[test]
    fn test_gemma_4_media_pack_image_grid() {
        let grid = RenderedConversation::new(vec![1, 99, 99, 2, 99, 99, 3], vec![false; 7])
            .unwrap()
            .with_image_groups(vec![vec![1..3, 4..6]])
            .unwrap();
        assert!(matches!(
            Gemma4Media::pack(&[grid], 7),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected one placeholder span per Gemma 4 image in document `0`",
        ));
    }

    #[test]
    fn test_gemma_4_media_visual_groups() {
        let (_, _, media) = Gemma4Media::pack(&documents(), 9).unwrap();
        assert_eq!(media.visual_groups().elements::<i32>().unwrap(), vec![0, 1, 1, 0, 2, 3, 3, 0, 0]);
    }

    #[test]
    fn test_gemma_4_media_insert() {
        let (_, _, media) = Gemma4Media::pack(&documents(), 9).unwrap();
        let embeddings = Array::matrix(1, 9, vec![0.0f32; 9]).unwrap().reshape([1, 9, 1]).unwrap();
        let mut images = [
            Array::matrix(2, 1, vec![1.0f32, 2.0]).unwrap(),
            Array::matrix(1, 1, vec![3.0f32]).unwrap(),
            Array::matrix(2, 1, vec![4.0f32, 5.0]).unwrap(),
        ];
        let merged = media.insert(&embeddings, &images, &[], &[]).unwrap();
        assert_eq!(merged.elements::<f32>().unwrap(), vec![0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 5.0, 0.0, 0.0]);
        assert!(matches!(
            media.insert(&embeddings, &images[..2], &[], &[]),
            Err(ProgramError::InvalidArgument { message }) if message == "expected 3 image feature arrays but got 2",
        ));

        // A transposed feature matrix has the right element count but the wrong number of placeholders.
        images[0] = images[0].reshape([1, 2]).unwrap();
        let actual = images[0].r#type();
        assert!(matches!(
            media.insert(&embeddings, &images, &[], &[]),
            Err(ProgramError::InvalidArgument { message })
                if message == format!("expected image of type `f32` and shape `[2, 1]` but got `{actual}`"),
        ));
    }

    #[test]
    fn test_gemma_4_media_insert_interleaved() {
        // The frames have different lengths. Their timestamps and the trailing text stay in the embedding stream.
        let first = RenderedConversation::new(vec![1, 2, 3, 4, 5, 6], vec![false; 6])
            .unwrap()
            .with_image_spans(once(4..6).collect())
            .unwrap()
            .with_video_spans(once(2..3).collect())
            .unwrap()
            .with_audio_spans(vec![0..1, 3..4])
            .unwrap();
        let second = RenderedConversation::new(vec![7, 8, 9, 10], vec![false; 4])
            .unwrap()
            .with_video_spans(once(1..3).collect())
            .unwrap();
        let (_, _, media) = Gemma4Media::pack(&[first, second], 10).unwrap();
        assert_eq!(media.video_frames, vec![2..3, 7..9]);
        assert_eq!(media.visual_groups().elements::<i32>().unwrap(), [0, 0, 1, 0, 2, 2, 0, 3, 3, 0]);

        let embeddings = Array::vector(vec![0f32, 2., 0., 0., 0., 0., 7., 0., 0., 10.]).unwrap();
        let embeddings = embeddings.reshape([1, 10, 1]).unwrap();
        let images = vec![Array::matrix(2, 1, vec![5f32, 6.]).unwrap()];
        let frames = vec![Array::matrix(1, 1, vec![3f32]).unwrap(), Array::matrix(2, 1, vec![8f32, 9.]).unwrap()];
        let audio = vec![Array::matrix(1, 1, vec![1f32]).unwrap(), Array::matrix(1, 1, vec![4f32]).unwrap()];
        let output = media.insert(&embeddings, &images, &frames, &audio).unwrap();
        assert_eq!(output.elements::<f32>().unwrap(), [1., 2., 3., 4., 5., 6., 7., 8., 9., 10.]);

        let (text, images, frames, audio) = differentiate_at((embeddings, images, frames, audio))
            .gradient(|(text, images, frames, audio)| {
                media.insert(&text, &images, &frames, &audio)?.reduce(&[0, 1, 2], ReductionKind::Sum)
            })
            .unwrap();
        assert_eq!(text.elements::<f32>().unwrap(), [0., 1., 0., 0., 0., 0., 1., 0., 0., 1.]);
        assert_eq!(images[0].elements::<f32>().unwrap(), [1., 1.]);
        assert_eq!(frames[1].elements::<f32>().unwrap(), [1., 1.]);
        assert_eq!(audio[0].elements::<f32>().unwrap(), [1.]);
    }
}
