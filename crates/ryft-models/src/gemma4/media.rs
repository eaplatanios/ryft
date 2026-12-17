//! Alignment between rendered Gemma 4 conversations and learned media features.
//!
//! Use [`Gemma4Media::pack`] to prepare one padded row. After [embedding](crate::gemma4::Gemma4Model::embed)
//! the tokens, [insert](Gemma4Media::insert) the media features and supply the resulting embeddings and
//! [visual groups](Gemma4Media::visual_groups) to the [decoder](crate::gemma4::Gemma4Model::hidden_states).

use std::ops::Range;

use ryft_core::{Array, ArrayMemberType, ArrayOperations, ProgramError};

use crate::layers::static_shape;
use crate::sequences::insert_features;
use crate::{DecoderInputs, RenderedConversation, Targets};

/// Media locations and visual attention groups of a packed row, in the coordinates of the decoder inputs.
/// The host retains the locations. Only the visual group identifiers and the features need to reach the model.
#[derive(Clone, Debug)]
pub struct Gemma4Media {
    images: Vec<Range<usize>>,
    video_frames: Vec<Range<usize>>,
    audio: Vec<Range<usize>>,
    visual_groups: Array,
}

impl Gemma4Media {
    /// Packs rendered documents using [`DecoderInputs::pack`]. All media positions remain valid and use the
    /// padding token for Gemma's per-layer embedding lookups. Media features replace their ordinary embeddings.
    /// As in the renderer, timestamps and delimiters belong to the text stream.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the documents cannot be packed into a row of `length` tokens.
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
        for document in documents {
            let end = start + document.tokens().len();
            let shift = |span: &Range<usize>| start + span.start..start + span.end;
            images.extend(document.image_spans().iter().map(shift));
            video_frames.extend(document.video_spans().iter().map(shift));
            audio.extend(document.audio_spans().iter().map(shift));

            // Each contiguous run of visual placeholders forms one group. A timestamp or document boundary
            // starts a new run even when the two frames come from the same video.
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

    /// Returns `i32` identifiers of shape `[1, length]`. Images and video frames have positive group identifiers.
    /// Text, audio and padding have identifier zero.
    #[inline]
    pub fn visual_groups(&self) -> &Array {
        &self.visual_groups
    }

    /// Replaces placeholders in `[1, length, width]` token embeddings. Provide one `[tokens, width]` array
    /// per image, sampled frame and audio clip in presentation order within each modality. Gradients flow into
    /// both the inserted features and the unchanged token embeddings.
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
                message: format!("Gemma 4 embeddings of shape {shape:?} do not match the packed row"),
            });
        }

        let mut output = embeddings.clone();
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
                output = insert_features(&output, feature, 0, span.clone())?;
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::Reshape;

    use super::*;

    /// Two images separated by text and another image just across a document boundary.
    fn documents() -> [RenderedConversation; 2] {
        [
            RenderedConversation::new(vec![1, 99, 99, 2, 99], vec![true; 5], vec![1..3, 4..5]).unwrap(),
            RenderedConversation::new(vec![99, 99, 3], vec![true; 3], std::iter::once(0..2).collect()).unwrap(),
        ]
    }

    #[test]
    fn test_gemma4_media_pack() {
        let (inputs, targets, _) = Gemma4Media::pack(&documents(), 9).unwrap();
        assert_eq!(inputs.tokens().elements::<i32>().unwrap(), vec![1, 0, 0, 2, 0, 0, 0, 3, 0]);
        assert_eq!(
            inputs.valid().elements::<bool>().unwrap(),
            vec![true, true, true, true, true, true, true, true, false]
        );
        assert_eq!(targets.weights().elements::<f32>().unwrap(), vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn test_gemma4_media_visual_groups() {
        let (_, _, media) = Gemma4Media::pack(&documents(), 9).unwrap();
        assert_eq!(media.visual_groups().elements::<i32>().unwrap(), vec![0, 1, 1, 0, 2, 3, 3, 0, 0]);
    }

    #[test]
    fn test_gemma4_media_insert() {
        let (_, _, media) = Gemma4Media::pack(&documents(), 9).unwrap();
        let embeddings = Array::matrix(1, 9, vec![0.0f32; 9]).unwrap().reshape([1, 9, 1]).unwrap();
        let images = [
            Array::matrix(2, 1, vec![1.0f32, 2.0]).unwrap(),
            Array::matrix(1, 1, vec![3.0f32]).unwrap(),
            Array::matrix(2, 1, vec![4.0f32, 5.0]).unwrap(),
        ];
        let merged = media.insert(&embeddings, &images, &[], &[]).unwrap();
        assert_eq!(merged.elements::<f32>().unwrap(), vec![0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 5.0, 0.0, 0.0]);
        assert!(matches!(
            media.insert(&embeddings, &images[..2], &[], &[]),
            Err(ProgramError::InvalidArgument { message }) if message == "expected 3 image feature arrays but got 2"
        ));
    }
}
