//! Transform sequences in steps and trace the final output back to the original input.
//!
//! A [`Processor`] transforms one sequence into another. [`Processor::process`] returns only the output, and
//! [`Processor::process_with_alignment`] returns an [`AlignedOutput`] that pairs the output with its [`Alignment`].
//! [`Processor::then`] runs another processor on the output and joins both alignments, so the result relates the final
//! output to the original input. A [`StreamingProcessor`] transforms a sequence as its chunks arrive.
//!
//! The type parameters of an alignment name what the positions on each side count. This crate
//! defines [`Bytes`](crate::Bytes), [`Tokens`](crate::Tokens), [`Messages`](crate::Messages), and
//! [`PathNodes`](crate::PathNodes). An application adds a type for its own values, such as `Words` in the following
//! example. Derive [`Clone`] and [`Debug`] for that type if you need them for the values that refer to it.
//!
//! # Tracing an Output to Its Input
//!
//! The pipeline in the following example joins the words `ab` and `c` and encodes the result, which merges `b` and `c`
//! into one token. In the diagrams, numbers mark the boundaries, and each element is below those that it came from:
//!
//! ```rust
//! # use ryft_sequences::{
//! #     AlignedOutput, AlignmentBuilder, AlignmentError, Bytes, HuggingFaceTokenizer, Processor, Projection,
//! #     SpecialTokenEncoding, Tokenizer,
//! # };
//!
//! /// Positions in a list of words.
//! struct Words;
//!
//! /// Joins (i.e., concatenates) words that are next to each other.
//! struct Join;
//!
//! impl Processor<[&str]> for Join {
//!     type Source = Words;
//!     type Target = Bytes;
//!     type Output = String;
//!     type Error = AlignmentError;
//!
//!     //           0       1   2
//!     // Words:    |  ab   | c |
//!     // Bytes:    | a | b | c |
//!     //           0   1   2   3
//!     fn process_with_alignment(
//!         &self,
//!         words: &[&str],
//!     ) -> Result<AlignedOutput<Words, Bytes, String>, AlignmentError> {
//!         let mut text = String::new();
//!         let mut builder = AlignmentBuilder::new();
//!         for (index, word) in words.iter().enumerate() {
//!             let start = text.len();
//!             text.push_str(word);
//!
//!             // Every byte of the word comes from the element at `index`.
//!             builder.add_shared(index..index + 1, start..text.len());
//!         }
//!
//!         let alignment = builder.build(words.len(), text.len())?;
//!         AlignedOutput::new(words.len(), text.len(), text, alignment)
//!     }
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let tokenizer = HuggingFaceTokenizer::from_json(r#"{
//!     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
//!     "decoder": {"type": "ByteLevel"},
//!     "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2, "bc": 3}, "merges": [["b", "c"]]}
//! }"#)?;
//!
//! // The composed processor relates the words directly to the tokens.
//! //
//! //           0       1   2
//! // Words:    |  ab   | c |
//! // Bytes:    | a | b | c |
//! // Tokens:   | a |  bc   |
//! //           0   1       2
//! let pipeline = Join.then(tokenizer.encoding_processor(SpecialTokenEncoding::Literal));
//! let (tokens, alignment) = pipeline.process_with_alignment(&["ab", "c"])?.into_parts();
//! assert_eq!(tokens, [0, 3]);
//!
//! // The second token merges the end of the first word with the second word.
//! assert_eq!(alignment.sources(&[1..2])?, [0..2]);
//!
//! // The first word overlaps both tokens, but it contains all sources of only the first one.
//! assert_eq!(alignment.targets(&[0..1], Projection::Overlapping)?, [0..2]);
//! assert_eq!(alignment.targets(&[0..1], Projection::Contained)?, [0..1]);
//!
//! // If you only need the tokens, the tokenizer does not record an alignment. `Join` still does, because it does not
//! // override `process`.
//! assert_eq!(pipeline.process(&["ab", "c"])?, [0, 3]);
//! # Ok(())
//! # }
//! ```
//!
//! # Processing a Stream
//!
//! A [`StreamingProcessor`] takes one chunk of its input at a time and keeps the state of the stream between them.
//! [`StreamingProcessor::then`] passes the output for each chunk to another streaming processor. The stream in the
//! following example decodes tokens and removes repeated spaces from the text, even if they are in separate chunks:
//!
//! ```rust
//! # use std::convert::Infallible;
//! # use ryft_sequences::{HuggingFaceTokenizer, SpecialTokenDecoding, StreamingProcessor, Tokenizer};
//!
//! /// Replaces each run of spaces with its first space.
//! #[derive(Default)]
//! struct CollapseSpaces {
//!     /// Whether the last character of the stream is a space.
//!     after_space: bool,
//! }
//!
//! impl StreamingProcessor<str> for CollapseSpaces {
//!     type Output = String;
//!     type Error = Infallible;
//!
//!     fn process(&mut self, text: &str) -> Result<String, Infallible> {
//!         let mut output = String::new();
//!         for character in text.chars() {
//!             if character != ' ' || !self.after_space {
//!                 output.push(character);
//!             }
//!             self.after_space = character == ' ';
//!         }
//!         Ok(output)
//!     }
//!
//!     fn finish(mut self, text: &str) -> Result<String, Infallible> {
//!         self.process(text)
//!     }
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let tokenizer = HuggingFaceTokenizer::from_json(r#"{
//!     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
//!     "decoder": {"type": "ByteLevel"},
//!     "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ġ": 2}, "merges": []}
//! }"#)?;
//!
//! let mut stream = tokenizer.decoder(SpecialTokenDecoding::Keep).then(CollapseSpaces::default());
//! assert_eq!(stream.process(&[0, 2])?, "a ");
//! assert_eq!(stream.process(&[2, 1])?, "b");
//! assert_eq!(stream.finish(&[])?, "");
//! # Ok(())
//! # }
//! ```

use std::borrow::Borrow;
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{Alignment, AlignmentError};

/// Error that resulted from composing two processors using [`Processor::then`] or [`StreamingProcessor::then`].
///
/// [`Self::First`] and [`Self::Second`] hold the error of the processor that failed. [`Self::Alignment`] means that
/// both processors succeeded, but the second one reported an input extent that differs from the output extent of the
/// first. Only [`Processor::process_with_alignment`] returns it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum CompositionError<First, Second> {
    #[error(transparent)]
    First(First),

    #[error(transparent)]
    Second(Second),

    #[error(transparent)]
    Alignment(#[from] AlignmentError),
}

/// Output of a [`Processor`] with the [`Alignment`] from the input to the output.
///
/// This type can be serialized and deserialized if `Output` can. Deserialization checks the alignment, but it cannot
/// check that the output has the extent that the alignment expects.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "Output: Serialize", deserialize = "Output: Deserialize<'de>"))]
pub struct AlignedOutput<Source, Target, Output> {
    /// Transformed sequence.
    output: Output,

    /// Relation between the positions of the input and the output.
    alignment: Alignment<Source, Target>,
}

impl<Source, Target, Output> AlignedOutput<Source, Target, Output> {
    /// Creates an [`AlignedOutput`] from an `output` and its `alignment`.
    ///
    /// # Parameters
    ///
    ///   - `source_extent`: Number of positions in the input, measured in the units of `Source`.
    ///   - `target_extent`: Number of positions in `output`, measured in the units of `Target`.
    ///   - `output`: Transformed sequence.
    ///   - `alignment`: Relation between the positions of the input and the output.
    ///
    /// # Errors
    ///
    /// Returns [`AlignmentError::ExtentMismatch`] if `alignment` is for an input or output with another extent.
    pub fn new(
        source_extent: usize,
        target_extent: usize,
        output: Output,
        alignment: Alignment<Source, Target>,
    ) -> Result<Self, AlignmentError> {
        let extents = [(source_extent, alignment.source_extent()), (target_extent, alignment.target_extent())];
        for (expected, actual) in extents {
            if expected != actual {
                return Err(AlignmentError::ExtentMismatch { expected, actual });
            }
        }
        Ok(Self { output, alignment })
    }

    /// Returns the transformed sequence.
    #[inline]
    pub fn output(&self) -> &Output {
        &self.output
    }

    /// Returns the relation between the positions of the input and the output.
    #[inline]
    pub fn alignment(&self) -> &Alignment<Source, Target> {
        &self.alignment
    }

    /// Returns the transformed sequence and its alignment.
    #[inline]
    pub fn into_parts(self) -> (Output, Alignment<Source, Target>) {
        (self.output, self.alignment)
    }
}

/// Processor that can transform sequences and record where each element of its output sequences came from.
///
/// A processor sees its whole input and can change the type, number and order of the elements. The input can contain
/// more than the sequence itself. For example, a renderer can take a request with a list of actions and a library that
/// they refer to. The [module documentation](crate::processors) has an example.
///
/// A processor borrows its input, so a single processor can handle inputs with separate lifetimes. For any processor
/// `P`, `&P` forwards to `P`, so several pipelines can share a step. Use a [`StreamingProcessor`] to transform a
/// sequence whose chunks arrive over time. Do not implement both traits for the same type, because calls to `then`
/// would be ambiguous.
pub trait Processor<Input: ?Sized> {
    /// Unit of the positions in the input (e.g., [`Bytes`](crate::Bytes)).
    type Source;

    /// Unit of the positions in the output (e.g., [`Tokens`](crate::Tokens)).
    type Target;

    /// Type of the transformed sequence.
    type Output;

    /// Type of the errors that this [`Processor`] returns.
    type Error;

    /// Transforms `input`.
    ///
    /// The default implementation calls [`Self::process_with_alignment`] and drops the alignment. Processors override
    /// this function to avoid the work of recording it.
    ///
    /// # Errors
    ///
    /// Returns an error if the processor does not support `input`.
    #[inline]
    fn process(&self, input: &Input) -> Result<Self::Output, Self::Error> {
        Ok(self.process_with_alignment(input)?.into_parts().0)
    }

    /// Transforms `input` like [`Self::process`] and aligns the output with the input.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::process`], or an error if the processor cannot align its output with `input`.
    fn process_with_alignment(
        &self,
        input: &Input,
    ) -> Result<AlignedOutput<Self::Source, Self::Target, Self::Output>, Self::Error>;

    /// Returns a processor that applies this one and passes its output to `next`. The composed processor aligns the
    /// output of `next` with the input of this processor and drops the intermediate sequence. To inspect or annotate
    /// that sequence, call each processor yourself instead. If you only need the output, [`Self::process`] on the
    /// composed processor calls [`Self::process`] on both and does not join any alignments.
    ///
    /// The composed processor stops at the first failure and returns it as a [`CompositionError`]. It accepts a single
    /// type of input. If that type contains references (e.g., `Request<'o>`), they must outlive the composed processor.
    ///
    /// The positions of the output must have the same unit as those of the next input. The compiler therefore rejects
    /// a processor for bytes after one that produces tokens.
    ///
    /// ```compile_fail,E0271
    /// # use ryft_sequences::{Bytes, Processor, Tokens};
    /// fn compose<P, Q>(first: P, second: Q) -> impl Processor<String>
    /// where
    ///     P: Processor<String, Target = Tokens>,
    ///     Q: Processor<P::Output, Source = Bytes>,
    /// {
    ///     first.then(second)
    /// }
    /// ```
    #[inline]
    fn then<Next: Processor<Self::Output, Source = Self::Target>>(
        self,
        next: Next,
    ) -> ComposedProcessor<Input, Self, Next>
    where
        Self: Sized,
    {
        ComposedProcessor { first: self, second: next, input: PhantomData }
    }
}

impl<Input: ?Sized, P: Processor<Input> + ?Sized> Processor<Input> for &P {
    type Source = P::Source;
    type Target = P::Target;
    type Output = P::Output;
    type Error = P::Error;

    #[inline]
    fn process(&self, input: &Input) -> Result<Self::Output, Self::Error> {
        (**self).process(input)
    }

    #[inline]
    fn process_with_alignment(
        &self,
        input: &Input,
    ) -> Result<AlignedOutput<Self::Source, Self::Target, Self::Output>, Self::Error> {
        (**self).process_with_alignment(input)
    }
}

/// [`Processor`] that applies two processors in sequence. Create one with [`Processor::then`].
pub struct ComposedProcessor<Input: ?Sized, First, Second> {
    /// Processor of the original input.
    first: First,

    /// Processor of the output of `first`.
    second: Second,

    /// Type of the original input. Without it, the compiler could not infer which input a processor that accepts
    /// several types takes.
    input: PhantomData<fn(&Input)>,
}

impl<Input: ?Sized, First: Processor<Input>, Second: Processor<First::Output, Source = First::Target>> Processor<Input>
    for ComposedProcessor<Input, First, Second>
{
    type Source = First::Source;
    type Target = Second::Target;
    type Output = Second::Output;
    type Error = CompositionError<First::Error, Second::Error>;

    fn process(&self, input: &Input) -> Result<Self::Output, Self::Error> {
        let output = self.first.process(input).map_err(CompositionError::First)?;
        self.second.process(&output).map_err(CompositionError::Second)
    }

    fn process_with_alignment(
        &self,
        input: &Input,
    ) -> Result<AlignedOutput<Self::Source, Self::Target, Self::Output>, Self::Error> {
        let first = self.first.process_with_alignment(input).map_err(CompositionError::First)?;
        let second = self.second.process_with_alignment(&first.output).map_err(CompositionError::Second)?;
        Ok(AlignedOutput { output: second.output, alignment: first.alignment.then(&second.alignment)? })
    }
}

/// Processor that transforms a sequence as its chunks arrive. Concatenate the outputs of all chunks to get the output
/// for the entire sequence.
///
/// Later chunks can change the output at the end of a chunk, so the output for a chunk can be empty or belong to
/// earlier chunks. Unlike a [`Processor`], which can transform any number of sequences, a streaming processor holds
/// the state of a single stream. It does not return an [`Alignment`], since that relates entire sequences. The
/// [module documentation](crate::processors) has an example.
///
/// Any chunk can be empty and does not end the stream. For example, the previous step of a composed processor may have
/// no output yet. `Chunk` is therefore a type with an empty value, such as [`str`] or as a slice.
pub trait StreamingProcessor<Chunk: ?Sized> {
    /// Type of the output for a chunk.
    type Output;

    /// Type of the errors that this processor returns.
    type Error;

    /// Consumes the next `chunk` and returns the output determined so far.
    ///
    /// # Errors
    ///
    /// Returns an error if the processor does not support the sequence. Do not continue the stream after an error,
    /// unless the documentation of the processor states that the error leaves it unchanged.
    fn process(&mut self, chunk: &Chunk) -> Result<Self::Output, Self::Error>;

    /// Consumes the last `chunk` and returns the remaining output. Pass an empty chunk if the stream has already ended.
    ///
    /// # Errors
    ///
    /// Returns an error if the processor does not support the sequence.
    fn finish(self, chunk: &Chunk) -> Result<Self::Output, Self::Error>;

    /// Returns a streaming processor that applies this one and passes its output for each chunk to `next`. The output
    /// can own the chunk that `next` takes. For example, a processor that takes a [`str`] can follow one that returns
    /// a [`String`].
    ///
    /// The composed processor stops at the first failure and returns it as a [`CompositionError`]. If `next` fails,
    /// this processor has already consumed the chunk, so the stream cannot continue.
    ///
    /// The composed processor accepts a single type of chunk. If that type contains references (e.g., `[&str]`), they
    /// must outlive the composed processor. If `next` accepts several types of chunks, specify the one to use (e.g.,
    /// `then::<str, _>(next)`).
    #[inline]
    fn then<NextChunk: ?Sized, Next: StreamingProcessor<NextChunk>>(
        self,
        next: Next,
    ) -> ComposedStreamingProcessor<Chunk, NextChunk, Self, Next>
    where
        Self: Sized,
        Self::Output: Borrow<NextChunk>,
    {
        ComposedStreamingProcessor { first: self, second: next, chunks: PhantomData }
    }
}

/// [`StreamingProcessor`] that applies two streaming processors in sequence. Create one with
/// [`StreamingProcessor::then`].
pub struct ComposedStreamingProcessor<FirstChunk: ?Sized, SecondChunk: ?Sized, First, Second> {
    /// Processor of the original stream.
    first: First,

    /// Processor of the outputs of `first`.
    second: Second,

    /// Types of the chunks that `first` and `second` take. `second` borrows its chunks from the outputs of `first`.
    chunks: PhantomData<fn(&FirstChunk, &SecondChunk)>,
}

impl<
    FirstChunk: ?Sized,
    SecondChunk: ?Sized,
    First: StreamingProcessor<FirstChunk>,
    Second: StreamingProcessor<SecondChunk>,
> StreamingProcessor<FirstChunk> for ComposedStreamingProcessor<FirstChunk, SecondChunk, First, Second>
where
    First::Output: Borrow<SecondChunk>,
{
    type Output = Second::Output;
    type Error = CompositionError<First::Error, Second::Error>;

    fn process(&mut self, chunk: &FirstChunk) -> Result<Self::Output, Self::Error> {
        let output = self.first.process(chunk).map_err(CompositionError::First)?;
        self.second.process(output.borrow()).map_err(CompositionError::Second)
    }

    fn finish(self, chunk: &FirstChunk) -> Result<Self::Output, Self::Error> {
        let output = self.first.finish(chunk).map_err(CompositionError::First)?;
        self.second.finish(output.borrow()).map_err(CompositionError::Second)
    }
}

#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::convert::Infallible;
    use std::error::Error;
    use std::ops::Range;

    use pretty_assertions::assert_eq;
    use serde_json::{from_value, json, to_value};

    use crate::{
        AlignmentBuilder, Annotations, Bytes, HuggingFaceTokenizer, Projection, SpecialTokenDecoding,
        SpecialTokenEncoding, TokenId, Tokenizer, TokenizerError, Tokens,
    };

    use super::*;

    /// Copies the bytes at the given positions of a text or returns the first position that is out of bounds.
    #[derive(Clone)]
    struct Select(Vec<usize>);

    impl<Text: AsRef<str> + ?Sized> Processor<Text> for Select {
        type Source = Bytes;
        type Target = Bytes;
        type Output = String;
        type Error = usize;

        fn process_with_alignment(&self, text: &Text) -> Result<AlignedOutput<Bytes, Bytes, String>, usize> {
            let text = text.as_ref();
            let mut output = String::new();
            let mut builder = AlignmentBuilder::new();
            for &position in &self.0 {
                builder.add_consecutive(position, output.len()..output.len() + 1);
                output.push_str(text.get(position..position + 1).ok_or(position)?);
            }

            let alignment = builder.build(text.len(), output.len()).unwrap();
            Ok(AlignedOutput::new(text.len(), output.len(), output, alignment).unwrap())
        }
    }

    /// Unit of positions that count the actions of a [`Request`].
    struct Actions;

    /// Action of an application, which can refer to a program in the library of its [`Request`].
    enum Action {
        /// Adds this text.
        Say(&'static str),

        /// Shows the program with this name before the text and the executions.
        Program(&'static str),

        /// Repeats the program with this name at the position of the action.
        Execute(&'static str),

        /// Contributes no text.
        Note,
    }

    /// Input of [`RenderActions`].
    struct Request {
        /// Actions in the order in which they happened.
        actions: Vec<Action>,

        /// Texts of the programs by name.
        library: BTreeMap<&'static str, &'static str>,
    }

    /// Renders a [`Request`] as text. The text of an execution comes from both the action and the program that it
    /// names.
    struct RenderActions;

    impl Processor<Request> for RenderActions {
        type Source = Actions;
        type Target = Bytes;
        type Output = String;
        type Error = AlignmentError;

        fn process_with_alignment(
            &self,
            request: &Request,
        ) -> Result<AlignedOutput<Actions, Bytes, String>, AlignmentError> {
            let mut text = String::new();
            let mut builder = AlignmentBuilder::new();
            let mut programs = BTreeMap::new();
            for (index, action) in request.actions.iter().enumerate() {
                if let Action::Program(name) = action {
                    let start = text.len();
                    text.push_str(request.library[name]);
                    builder.add_shared(index..index + 1, start..text.len());
                    programs.insert(name, index);
                }
            }

            for (index, action) in request.actions.iter().enumerate() {
                let start = text.len();
                match action {
                    Action::Say(content) => {
                        text.push_str(content);
                        builder.add_shared(index..index + 1, start..text.len());
                    }
                    Action::Execute(name) => {
                        text.push_str(request.library[name]);
                        builder.add_shared(index..index + 1, start..text.len());
                        builder.add_shared(programs[name]..programs[name] + 1, start..text.len());
                    }
                    Action::Note => builder.add_boundary(index, start),
                    Action::Program(_) => {}
                }
            }

            let alignment = builder.build(request.actions.len(), text.len())?;
            AlignedOutput::new(request.actions.len(), text.len(), text, alignment)
        }
    }

    /// Replaces each run of spaces with its first space.
    struct CollapseSpaces;

    impl Processor<String> for CollapseSpaces {
        type Source = Bytes;
        type Target = Bytes;
        type Output = String;
        type Error = AlignmentError;

        fn process_with_alignment(&self, text: &String) -> Result<AlignedOutput<Bytes, Bytes, String>, AlignmentError> {
            let mut output = String::new();
            let mut builder = AlignmentBuilder::new();
            for (position, character) in text.char_indices() {
                if character != ' ' || !output.ends_with(' ') {
                    let start = output.len();
                    output.push(character);
                    builder.add_consecutive(position, start..output.len());
                }
            }

            let alignment = builder.build(text.len(), output.len())?;
            AlignedOutput::new(text.len(), output.len(), output, alignment)
        }
    }

    /// Replaces each run of spaces in a stream with its first space.
    #[derive(Default)]
    struct CollapseSpacesStream {
        /// Whether the last character of the stream is a space.
        after_space: bool,
    }

    impl StreamingProcessor<str> for CollapseSpacesStream {
        type Output = String;
        type Error = Infallible;

        fn process(&mut self, text: &str) -> Result<String, Infallible> {
            let mut output = String::new();
            for character in text.chars() {
                if character != ' ' || !self.after_space {
                    output.push(character);
                }
                self.after_space = character == ' ';
            }
            Ok(output)
        }

        fn finish(mut self, text: &str) -> Result<String, Infallible> {
            self.process(text)
        }
    }

    /// Unit of positions that count the texts of a [`Segment`] tree from left to right.
    struct Leaves;

    /// Tree of texts. No token crosses the start or the end of a group.
    enum Segment {
        /// Leaf with this text.
        Text(&'static str),

        /// Segments under this label.
        Group(&'static str, Vec<Segment>),
    }

    /// Encodes a [`Segment`] tree and returns its tokens and the range of leaves in each group.
    struct EncodeSegments(HuggingFaceTokenizer);

    impl EncodeSegments {
        /// Adds the leaves below `segment` to `runs` and its groups to `groups`. Each run is encoded separately, and
        /// a new one begins at the start and at the end of every group.
        fn visit(segment: &Segment, runs: &mut Vec<Vec<&'static str>>, groups: &mut Vec<(Range<usize>, &'static str)>) {
            match segment {
                Segment::Text(text) => runs.last_mut().unwrap().push(text),
                Segment::Group(label, children) => {
                    let start = runs.iter().map(Vec::len).sum();
                    runs.push(Vec::new());
                    children.iter().for_each(|child| Self::visit(child, runs, groups));
                    groups.push((start..runs.iter().map(Vec::len).sum(), label));
                    runs.push(Vec::new());
                }
            }
        }
    }

    impl Processor<Segment> for EncodeSegments {
        type Source = Leaves;
        type Target = Tokens;
        type Output = (Vec<TokenId>, Vec<(Range<usize>, &'static str)>);
        type Error = Box<dyn Error>;

        fn process_with_alignment(
            &self,
            segment: &Segment,
        ) -> Result<AlignedOutput<Leaves, Tokens, Self::Output>, Self::Error> {
            let (mut runs, mut groups) = (vec![Vec::new()], Vec::new());
            Self::visit(segment, &mut runs, &mut groups);
            let (mut tokens, mut leaf_count) = (Vec::new(), 0);
            let mut builder = AlignmentBuilder::new();
            for run in runs {
                let mut text = String::new();
                let mut run_builder = AlignmentBuilder::new();
                run_builder.add_boundary(0, 0);
                for (leaf, content) in run.iter().enumerate() {
                    let start = text.len();
                    text.push_str(content);
                    run_builder.add_shared(leaf..leaf + 1, start..text.len());
                    run_builder.add_boundary(leaf + 1, text.len());
                }

                let rendered = run_builder.build::<Leaves, Bytes>(run.len(), text.len())?;
                let encoded =
                    self.0.encoding_processor(SpecialTokenEncoding::Literal).process_with_alignment(text.as_str())?;
                builder.add_alignment(&rendered.then(encoded.alignment())?, leaf_count, tokens.len());
                leaf_count += run.len();
                tokens.extend(encoded.into_parts().0);
            }

            let alignment = builder.build(leaf_count, tokens.len())?;
            Ok(AlignedOutput::new(leaf_count, tokens.len(), (tokens, groups), alignment)?)
        }
    }

    /// Returns a byte level tokenizer that splits text into words and merges `foot`, `ball` and `football`. The token
    /// `Ġ` represents a space.
    fn tokenizer() -> HuggingFaceTokenizer {
        let definition = json!({
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\w+|\\s+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            ]},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "Ġ": 0, "a": 1, "b": 2, "f": 3, "l": 4, "o": 5, "t": 6, "fo": 7, "foo": 8, "foot": 9, "ba": 10,
                    "bal": 11, "ball": 12, "football": 13,
                },
                "merges": [
                    ["f", "o"], ["fo", "o"], ["foo", "t"], ["b", "a"], ["ba", "l"], ["bal", "l"], ["foot", "ball"],
                ],
            },
        });
        HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap()
    }

    #[test]
    fn test_composition_error() {
        let mismatch = AlignmentError::ExtentMismatch { expected: 8, actual: 7 };
        let range = AlignmentError::InvalidRange { range: 3..9, extent: 8 };
        let error = CompositionError::<_, AlignmentError>::First(range.clone());
        assert_eq!(error.to_string(), range.to_string());
        let error = CompositionError::<AlignmentError, _>::Second(range.clone());
        assert_eq!(error.to_string(), range.to_string());
        let error = CompositionError::<AlignmentError, AlignmentError>::from(mismatch.clone());
        assert_eq!(error, CompositionError::Alignment(mismatch.clone()));
        assert_eq!(error.to_string(), mismatch.to_string());
    }

    #[test]
    fn test_aligned_output_new() {
        assert!(AlignedOutput::<Bytes, Bytes, _>::new(2, 2, "ab", Alignment::identity(2)).is_ok());
        assert_eq!(
            AlignedOutput::<Bytes, Bytes, _>::new(3, 2, "ab", Alignment::identity(2)).unwrap_err(),
            AlignmentError::ExtentMismatch { expected: 3, actual: 2 },
        );
        assert_eq!(
            AlignedOutput::<Bytes, Bytes, _>::new(2, 1, "a", Alignment::identity(2)).unwrap_err(),
            AlignmentError::ExtentMismatch { expected: 1, actual: 2 },
        );
    }

    #[test]
    fn test_aligned_output_output() {
        let aligned = AlignedOutput::<Bytes, Bytes, _>::new(2, 2, "ab", Alignment::identity(2)).unwrap();
        assert_eq!(aligned.output(), &"ab");
    }

    #[test]
    fn test_aligned_output_alignment() {
        let aligned = AlignedOutput::<Bytes, Bytes, _>::new(2, 2, "ab", Alignment::identity(2)).unwrap();
        assert_eq!(aligned.alignment().sources(&[1..2]), Ok(vec![1..2]));
    }

    #[test]
    fn test_aligned_output_into_parts() {
        let aligned = AlignedOutput::<Bytes, Bytes, _>::new(2, 2, "ab", Alignment::identity(2)).unwrap();
        let (output, alignment) = aligned.into_parts();
        assert_eq!(output, "ab");
        assert_eq!(alignment.sources(&[1..2]), Ok(vec![1..2]));
    }

    #[test]
    fn test_aligned_output_serialization() {
        let output = "ab".to_string();
        let aligned = AlignedOutput::<Bytes, Bytes, _>::new(2, 2, output, Alignment::identity(2)).unwrap();
        let serialized = json!({
            "output": "ab",
            "alignment": {
                "source_extent": 2,
                "target_extent": 2,
                "origins": [[{"start": 0, "end": 2}, {"Consecutive": 0}]],
                "boundaries": [[{"start": 0, "end": 3}, {"Consecutive": 0}]],
            },
        });
        assert_eq!(to_value(&aligned).unwrap(), serialized);
        let deserialized = from_value::<AlignedOutput<Bytes, Bytes, String>>(serialized.clone()).unwrap();
        assert_eq!(to_value(&deserialized).unwrap(), serialized);
    }

    #[test]
    fn test_processor_then() {
        // The steps turn `abc` into `caab`, `ab` and `bab`.
        let first = Select(vec![2, 0, 0, 1]);
        let second = Select(vec![2, 3]);
        let third = Select(vec![1, 0, 1]);
        let left = first.clone().then(second.clone()).then(third.clone());
        let right = first.then(second.then(third));
        assert_eq!(left.process("abc"), Ok("bab".to_string()));
        assert_eq!(right.process("abc"), Ok("bab".to_string()));
        for aligned in [left.process_with_alignment("abc").unwrap(), right.process_with_alignment("abc").unwrap()] {
            assert_eq!(aligned.output(), "bab");
            assert_eq!(aligned.alignment().source_extent(), 3);
            assert_eq!(aligned.alignment().sources(&[0..1]), Ok(vec![1..2]));
            assert_eq!(aligned.alignment().sources(&[1..2]), Ok(vec![0..1]));
            assert_eq!(aligned.alignment().targets(&[1..2], Projection::Contained), Ok(vec![0..1, 2..3]));
            assert_eq!(aligned.alignment().targets(&[2..3], Projection::Overlapping), Ok(vec![]));
        }
    }

    #[test]
    fn test_processor_then_separate_inputs() {
        // A single pipeline processes inputs that it outlives.
        let pipeline = Select(vec![1, 0]).then(Select(vec![1]));
        for length in 2..4 {
            let text = "abc"[..length].to_string();
            let aligned = pipeline.process_with_alignment(&text).unwrap();
            assert_eq!(aligned.output(), "a");
            assert_eq!(aligned.alignment().source_extent(), length);
        }
    }

    #[test]
    fn test_processor_then_errors() {
        /// Reports the wrong extent for its input.
        struct Discard;

        impl Processor<String> for Discard {
            type Source = Bytes;
            type Target = Bytes;
            type Output = String;
            type Error = AlignmentError;

            fn process_with_alignment(
                &self,
                _text: &String,
            ) -> Result<AlignedOutput<Bytes, Bytes, String>, AlignmentError> {
                AlignedOutput::new(0, 0, String::new(), Alignment::identity(0))
            }
        }

        // The first failure wins, and each level of the composition keeps the error of its step.
        let pipeline = Select(vec![0, 3]).then(Select(vec![5])).then(Select(vec![7]));
        assert_eq!(
            pipeline.process_with_alignment("abc").unwrap_err(),
            CompositionError::First(CompositionError::First(3)),
        );
        assert_eq!(
            pipeline.process_with_alignment("abcd").unwrap_err(),
            CompositionError::First(CompositionError::Second(5)),
        );
        let pipeline = Select(vec![0]).then(Select(vec![7]));
        assert_eq!(pipeline.process_with_alignment("abc").unwrap_err(), CompositionError::Second(7));
        assert_eq!(pipeline.process("abc"), Err(CompositionError::Second(7)));

        // The output alone does not depend on the extents that the steps report.
        let pipeline = Select(vec![0]).then(Discard);
        assert_eq!(
            pipeline.process_with_alignment("abc").unwrap_err(),
            CompositionError::Alignment(AlignmentError::ExtentMismatch { expected: 1, actual: 0 }),
        );
        assert_eq!(pipeline.process("abc"), Ok(String::new()));
        assert_eq!(pipeline.process(""), Err(CompositionError::First(0)));
    }

    #[test]
    fn test_processor_then_without_alignment() {
        /// Repeats its input but cannot align its output.
        struct Repeat;

        impl Processor<String> for Repeat {
            type Source = Bytes;
            type Target = Bytes;
            type Output = String;
            type Error = AlignmentError;

            fn process(&self, text: &String) -> Result<String, AlignmentError> {
                Ok(text.repeat(2))
            }

            fn process_with_alignment(
                &self,
                _text: &String,
            ) -> Result<AlignedOutput<Bytes, Bytes, String>, AlignmentError> {
                unimplemented!()
            }
        }

        // The composition and the reference to a processor both avoid the alignment.
        assert_eq!(Select(vec![1]).then(&Repeat).then(Repeat).process("abc"), Ok("bbbb".to_string()));
    }

    #[test]
    fn test_processor_then_send() {
        fn assert_send(_: impl Send) {}

        // The compiler checks each step, including those that an earlier call to `then` composed.
        let tokenizer = tokenizer();
        let encoder = tokenizer.encoding_processor(SpecialTokenEncoding::Literal);
        assert_send(CollapseSpaces.then(CollapseSpaces).then(encoder));
    }

    #[test]
    fn test_processor_then_actions() {
        let tokenizer = tokenizer();
        let processor = tokenizer.encoding_processor(SpecialTokenEncoding::Literal);
        let actions =
            vec![Action::Say("ball"), Action::Program("kick"), Action::Note, Action::Note, Action::Execute("kick")];
        let request = Request { actions, library: BTreeMap::from([("kick", "foot  ")]) };
        let aligned = RenderActions.then(CollapseSpaces).then(processor).process_with_alignment(&request).unwrap();
        assert_eq!(aligned.output(), &[9, 0, 12, 9, 0]);

        // The program moves to the front, and its text appears again in the execution. The two notes have no text, but
        // both keep their point between the tokens.
        let labels = [(0..1, "say"), (1..2, "program"), (2..2, "first note"), (3..3, "second note"), (4..5, "execute")];
        let annotations = Annotations::<Actions, _>::new(5, labels).unwrap();
        let projected = annotations.project(aligned.alignment(), Projection::Overlapping).unwrap();
        let ranges = projected.groups().iter().map(|((_, label), ranges)| (*label, ranges.clone())).collect::<Vec<_>>();
        assert_eq!(
            ranges,
            vec![
                ("say", vec![2..3]),
                ("program", vec![0..2, 3..5]),
                ("first note", vec![3..3]),
                ("second note", vec![3..3]),
                ("execute", vec![3..5]),
            ],
        );
    }

    #[test]
    fn test_processor_then_merged_actions() {
        // Both actions contribute to a single token, and neither of them contains all of its sources.
        let tokenizer = tokenizer();
        let request = Request { actions: vec![Action::Say("foot"), Action::Say("ball")], library: BTreeMap::new() };
        let pipeline = RenderActions.then(tokenizer.encoding_processor(SpecialTokenEncoding::Literal));
        let (tokens, alignment) = pipeline.process_with_alignment(&request).unwrap().into_parts();
        assert_eq!(tokens, vec![13]);
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![0..2]));
        assert_eq!(alignment.targets(&[0..1], Projection::Overlapping), Ok(vec![0..1]));
        assert_eq!(alignment.targets(&[0..1], Projection::Contained), Ok(vec![]));
    }

    #[test]
    fn test_processor_then_text_prefix() {
        // Label a prefix of the text and its end before the normalizer removes a space. The token `football` is not in
        // the prefix `foot`, whose end is inside that token.
        let tokenizer = tokenizer();
        let pipeline = CollapseSpaces.then(tokenizer.encoding_processor(SpecialTokenEncoding::Literal));
        for (text, length, expected_tokens, expected_prefix, expected_end) in [
            ("foot  ball", 6, vec![9, 0, 12], vec![0..2], vec![2..2]),
            ("foot  ball", 4, vec![9, 0, 12], vec![0..1], vec![1..1]),
            ("football", 4, vec![13], vec![], vec![]),
        ] {
            let (tokens, alignment) = pipeline.process_with_alignment(&text.to_string()).unwrap().into_parts();
            let labels = [(0..length, "prefix"), (length..length, "end")];
            let annotations = Annotations::<Bytes, _>::new(text.len(), labels).unwrap();
            let projected = annotations.project(&alignment, Projection::Contained).unwrap();
            assert_eq!(tokens, expected_tokens);
            assert_eq!(projected.groups()[0].1, expected_prefix);
            assert_eq!(projected.groups()[1].1, expected_end);
        }
    }

    #[test]
    fn test_processor_process_with_alignment_segment_tree() {
        // Two alternative replies follow the same instruction, which contains a policy.
        //
        //                              root
        //              ┌────────────────┼───────────┐
        //           instruct          reply       reply
        //         ┌────┼─────┐      ┌───┴───┐       │
        //         │  policy  │      │       │       │
        // Leaves: foot ball  _      foot  ball      ball
        // Tokens: foot ball  _      football        ball
        let tree = Segment::Group(
            "root",
            vec![
                Segment::Group(
                    "instruct",
                    vec![
                        Segment::Text("foot"),
                        Segment::Group("policy", vec![Segment::Text("ball")]),
                        Segment::Text(" "),
                    ],
                ),
                Segment::Group("reply", vec![Segment::Text("foot"), Segment::Text("ball")]),
                Segment::Group("reply", vec![Segment::Text("ball")]),
            ],
        );
        let ((tokens, groups), alignment) =
            EncodeSegments(tokenizer()).process_with_alignment(&tree).unwrap().into_parts();
        assert_eq!(tokens, vec![9, 12, 0, 13, 12]);

        // Each group covers consecutive leaves, so its label projects to its tokens.
        let annotations = Annotations::<Leaves, _>::new(alignment.source_extent(), groups).unwrap();
        let projected = annotations.project(&alignment, Projection::Contained).unwrap();
        let ranges = projected.groups().iter().map(|((_, label), ranges)| (*label, ranges.clone())).collect::<Vec<_>>();
        assert_eq!(
            ranges,
            vec![
                ("instruct", vec![0..3]),
                ("root", vec![0..5]),
                ("policy", vec![1..2]),
                ("reply", vec![3..4]),
                ("reply", vec![4..5]),
            ],
        );

        // The texts of the first reply share a token. The boundary between them is inside it, unlike the one between
        // the replies.
        assert_eq!(alignment.sources(&[3..4]), Ok(vec![3..5]));
        assert_eq!(alignment.target_boundaries(4), Ok(vec![]));
        assert_eq!(alignment.target_boundaries(5), Ok(vec![4]));

        // The path to the second reply skips the first one.
        assert_eq!(alignment.targets(&[0..3, 5..6], Projection::Contained), Ok(vec![0..3, 4..5]));
    }

    #[test]
    fn test_processor_forwarding() {
        // Both steps of the pipeline borrow the same processor.
        let rotate = Select(vec![1, 2, 0]);
        let aligned = (&rotate).then(&rotate).process_with_alignment("abc").unwrap();
        assert_eq!(aligned.output(), "cab");
        assert_eq!(aligned.alignment().sources(&[0..1]), Ok(vec![2..3]));
    }

    #[test]
    fn test_streaming_processor_then() {
        // The second step sees the spaces at the end of the first chunk and at the start of the second one.
        let tokenizer = tokenizer();
        let mut stream = tokenizer.decoder(SpecialTokenDecoding::Keep).then(CollapseSpacesStream::default());
        assert_eq!(stream.process(&[9, 0]), Ok("foot ".to_string()));
        assert_eq!(stream.process(&[0, 12]), Ok("ball".to_string()));
        assert_eq!(stream.finish(&[0, 0]), Ok(" ".to_string()));

        // The end of the stream reaches the encoder, which holds back the last space until then, through both steps
        // before it.
        let stream = || {
            let decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
            decoder.then(CollapseSpacesStream::default().then(tokenizer.encoder(SpecialTokenEncoding::Literal)))
        };
        let mut last_chunk = stream();
        assert_eq!(last_chunk.process(&[9, 0]), Ok(vec![9]));
        assert_eq!(last_chunk.finish(&[0, 12]), Ok(vec![0, 12]));

        // The first step holds back `foot` until the end of the stream, because more letters can follow.
        let encoder = tokenizer.encoder(SpecialTokenEncoding::Literal);
        let mut held_back = encoder.then(tokenizer.decoder(SpecialTokenDecoding::Keep));
        assert_eq!(held_back.process("foot"), Ok(String::new()));
        assert_eq!(held_back.finish("ball"), Ok("football".to_string()));

        // For every chunk length, the stream returns the same tokens as the pipeline for complete sequences.
        let input = [0, 0, 9, 12, 0, 0, 0, 3, 5, 0, 13, 0, 0];
        let pipeline = tokenizer
            .decoding_processor(SpecialTokenDecoding::Keep)
            .then(CollapseSpaces)
            .then(tokenizer.encoding_processor(SpecialTokenEncoding::Literal));
        let expected = pipeline.process(&input).unwrap();
        assert_eq!(expected, [0, 13, 0, 7, 0, 13, 0]);
        for chunk_length in 1..=input.len() {
            let mut stream = stream();
            let mut tokens = Vec::new();
            for chunk in input.chunks(chunk_length) {
                tokens.extend(stream.process(chunk).unwrap());
            }
            tokens.extend(stream.finish(&[]).unwrap());
            assert_eq!(tokens, expected, "chunks of {chunk_length}");
        }
    }

    #[test]
    fn test_streaming_processor_then_send() {
        fn assert_send(_: impl Send) {}

        // The compiler checks each step, including the opaque types that the tokenizer returns.
        let tokenizer = tokenizer();
        let decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        let encoder = tokenizer.encoder(SpecialTokenEncoding::Literal);
        assert_send(decoder.then(CollapseSpacesStream::default()).then(encoder));
    }

    #[test]
    fn test_streaming_processor_then_errors() {
        let tokenizer = tokenizer();
        let error = TokenizerError::Decoding { message: "unknown token identifier 99".to_string() };
        let mut stream = tokenizer.decoder(SpecialTokenDecoding::Keep).then(CollapseSpacesStream::default());
        assert_eq!(stream.process(&[99]), Err(CompositionError::First(error.clone())));
        assert_eq!(stream.finish(&[99]), Err(CompositionError::First(error)));

        let error = TokenizerError::Encoding { message: "the vocabulary has no token for the byte `0x78`".to_string() };
        let mut stream = CollapseSpacesStream::default().then(tokenizer.encoder(SpecialTokenEncoding::Literal));
        assert_eq!(stream.process("x"), Ok(vec![]));
        assert_eq!(stream.finish(""), Err(CompositionError::Second(error)));
    }
}
