#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-sequences.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-sequences.svg"
)]

//! Convert text and conversations to the token sequences that language models read and convert the tokens that they
//! sample back. Find the text or the values of your application that each token came from. This crate runs on the host
//! and depends on no other Ryft crate, so data preparation and serving code can use it without array operations or a
//! native runtime.
//!
//!   - [`tokenizers`] encodes text as token identifiers and decodes them all at once or as they arrive.
//!     A [`HuggingFaceTokenizer`](tokenizers::HuggingFaceTokenizer) reads the `tokenizer.json` file of a release
//!     and  a [`TekkenTokenizer`](tokenizers::TekkenTokenizer) reads `tekken.json`.
//!   - [`renderers`] turns a conversation into the tokens and supervision mask that a chat model expects and parses its
//!     responses. A [`Renderer`](renderers::Renderer) implements the format of one model family with the tokenizer that
//!     you supply.
//!   - [`alignments`] relates the positions of a transformed sequence to those of its input. An [`Alignment`] answers
//!     which bytes a token came from and which tokens a byte ended up in.
//!   - [`annotations`] attaches labels to spans and points of a sequence. [`Annotations`] finds the labels
//!     at a position and projects them through an [`Alignment`].
//!   - [`processors`] composes transformations. A [`Processor`] returns the transformed sequence with its
//!     [`Alignment`], and [`Processor::then`] joins the alignments of consecutive processors.

pub mod alignments;
pub mod annotations;
pub mod errors;
pub mod processors;
pub mod renderers;
pub mod tokenizers;

pub use alignments::{Alignment, AlignmentBuilder, AlignmentError, Projection};
pub use annotations::{AnnotationError, Annotations, ProjectedAnnotations};
pub use errors::CompositionError;
pub use processors::{Bytes, Processed, Processor, Tokens};
