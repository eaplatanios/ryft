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
//!     (i.e., a `tokenizer.json`) or [`TekkenTokenizer`] (i.e., a `tekken.json`). [`BatchTokenEncoder`] packs tokens
//!     from independent documents into one buffer. [`SplitTokenEncoder`] keeps tokens of labeled parts of a text apart.
//!   - [`renderers`] turns a conversation into the tokens and supervision mask that a chat model expects and parses its
//!     responses. A [`Renderer`] implements the format of one model family with the tokenizer that you supply. It can
//!     also report the message, turn and region that each token belongs to. A [`ResponseParser`] returns the text and
//!     the tool calls of a response while the model samples it.
//!   - [`alignments`] relates the positions of a transformed sequence to those of its input. An [`Alignment`] answers
//!     which bytes a token came from and which tokens a byte ended up in.
//!   - [`annotations`] attaches labels to spans and points of a sequence. [`Annotations`] finds the labels at a
//!     position and projects them through an [`Alignment`]. [`AnnotatedText`] labels a text while you write it.
//!   - [`processors`] composes transformations. A [`Processor`] can return the transformed sequence with its
//!     [`Alignment`], and [`Processor::then`] joins the alignments of consecutive processors. A [`StreamingProcessor`]
//!     transforms a sequence as its chunks arrive.
//!   - [`trees`] joins sequences that start alike. A [`Tree`] stores the values that they share once. A [`TreeLayout`]
//!     places its nodes one after another, so that a model processes shared tokens only once. It provides the positions
//!     and blocks that keep the branches apart. [`Tree::insert_path`] adds the output of a [`Processor`] for a whole
//!     sequence.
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
pub use annotations::{AnnotatedText, AnnotationError, AnnotationId, Annotations, ProjectedAnnotations};
pub use graphs::{Graph, GraphError, GraphNode, GraphNodeId};
pub use processors::{
    AlignedOutput, ComposedProcessor, ComposedStreamingProcessor, CompositionError, Processor, StreamingProcessor,
};
pub use renderers::{
    AnnotatedConversation, ArgumentSyntax, ContentPart, Conversation, GemmaRenderer, GemmaResponseFormat,
    GemmaTemplate, GemmaToolCall, GemmaToolCallPiece, GlmRenderer, GlmResponseFormat, GlmTemplate, GlmToolCall,
    InklingRenderer, InklingResponseFormat, InklingTemplate, JsonError, JsonFormat, JsonValue, MarkerScanner, Message,
    MessageBuilder, MessagePart, Messages, MistralRenderer, MistralResponseFormat, MistralTemplate, MuseRenderer,
    MuseResponseFormat, MuseTemplate, ReasoningEffort, Region, RenderedConversation, Renderer, RendererError,
    RenderingProcessor, ResponseBoundary, ResponseDelta, ResponseDeltas, ResponseEnd, ResponseFormat, ResponseParser,
    ResponsePartKind, ResponsePiece, ResponseTextParser, ResponseTokens, ResponseWriter, Role, Tool, ToolCall,
    ToolCallArguments, ToolCallDelta, ToolDeclaration, ToolNamespace, ToolOutput, ToolResult, TrackedResponseParser,
    Turn, ValueDelta, VideoFrame, VideoTimestamp,
};
pub use trees::{PathNodes, ProcessedTreeNode, Tree, TreeBlock, TreeError, TreeLayout, TreeNode, TreeNodeId};

// The path starts with `self` because the external `tokenizers` crate has the same name as the module.
pub use self::tokenizers::{
    BatchEncodingError, BatchTokenEncoder, BytePairEncodingError, BytePairEncodingTokenizer, Bytes,
    HuggingFaceTokenDecoder, HuggingFaceTokenizer, SpecialTokenDecoding, SpecialTokenEncoding, SplitTokenEncoder,
    TekkenTokenizer, TokenBatch, TokenId, TokenizationDecodingProcessor, TokenizationEncodingProcessor, Tokenizer,
    TokenizerError, Tokens,
};

#[cfg(feature = "parallel")]
pub use self::tokenizers::ParallelBatchTokenEncoder;
