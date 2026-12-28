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
//!   - [`tokenizers`] encodes text as token identifiers and decodes them all at once or as they arrive. Build a
//!     [`BytePairEncodingTokenizer`] from ranked byte strings or load a model release with [`HuggingFaceTokenizer`]
//!     (i.e., a `tokenizer.json`) or [`TekkenTokenizer`] (i.e., a `tekken.json`). [`BatchEncoder`] packs the tokens of
//!     independent documents into one buffer.
//!   - [`renderers`] turns a conversation into the tokens and supervision mask that a chat model expects and parses its
//!     responses. A [`Renderer`] implements the format of one model family with the tokenizer that you supply. It can
//!     also report the message, turn and region that each token belongs to.
//!   - [`alignments`] relates the positions of a transformed sequence to those of its input. An [`Alignment`] answers
//!     which bytes a token came from and which tokens a byte ended up in.
//!   - [`annotations`] attaches labels to spans and points of a sequence. [`Annotations`] finds the labels
//!     at a position and projects them through an [`Alignment`].
//!   - [`processors`] composes transformations. A [`Processor`] can return the transformed sequence with its
//!     [`Alignment`], and [`Processor::then`] joins the alignments of consecutive processors. A [`StreamingProcessor`]
//!     transforms a sequence as its chunks arrive.
//!   - [`trees`] joins sequences that start alike. A [`Tree`] stores the values that they share once. A
//!     [`TreeLayout`] places its nodes one after another, so that a model processes shared tokens only once. It
//!     provides the positions and blocks that keep the branches apart.
//!   - [`graphs`] represents sequences that branch and join again. [`Graph::unfold`] turns a [`Graph`] into a [`Tree`]
//!     with the same paths.

pub mod alignments;
pub mod annotations;
pub mod graphs;
pub mod processors;
pub mod renderers;
pub mod tokenizers;
pub mod trees;

pub use alignments::{Alignment, AlignmentBuilder, AlignmentError, Projection};
pub use annotations::{AnnotationError, Annotations, ProjectedAnnotations};
pub use graphs::{Graph, GraphError, GraphNode, GraphNodeId};
pub use processors::{
    ComposedProcessor, ComposedStreamingProcessor, CompositionError, Processed, Processor, StreamingProcessor,
};
pub use renderers::{
    AnnotatedConversation, ContentPart, Conversation, ConversationProcessor, Gemma4Renderer, Gemma4Template,
    Inkling2Renderer, JsonError, JsonFormat, JsonValue, Message, Messages, Mistral5Renderer, MuseGlimmer1_5Renderer,
    ReasoningEffort, Region, RenderedConversation, Renderer, RendererError, Role, Tool, ToolCall, Turn,
};
pub use trees::{NodeId, Tree, TreeBlock, TreeError, TreeLayout, TreeNode};

// The path starts with `self` because the external `tokenizers` crate has the same name as the module.
pub use self::tokenizers::{
    BatchEncoder, BatchEncodingError, BytePairEncodingError, BytePairEncodingTokenizer, Bytes, HuggingFaceTokenizer,
    SpecialTokenDecoding, SpecialTokenEncoding, TekkenTokenizer, TokenBatch, TokenId, TokenizationDecodingProcessor,
    TokenizationEncodingProcessor, Tokenizer, TokenizerError, Tokens,
};

#[cfg(feature = "parallel")]
pub use self::tokenizers::ParallelBatchEncoder;
