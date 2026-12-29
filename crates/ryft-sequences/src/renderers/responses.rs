//! Parse one generation from [sampled tokens](ResponseParser) or [decoded text](ResponseTextParser).
//!
//! Each call returns the [deltas](ResponseDelta) that are ready. A fragment can finish several parts or leave a marker
//! or UTF-8 character pending. Use a [`MessageBuilder`] to collect a message or inspect the deltas directly for speech
//! and tool previews. Only a successfully parsed and validated call is a candidate for execution.
//!
//! For example, a GLM 5.2 tool call can follow text without a separator. The closing delimiter of each field makes the
//! preceding value available. The caller can then use the schema to interpret the literal `123`.
//!
//! ```text
//! Input                          New Deltas
//! ─────────────────────────────  ─────────────────────────────────────
//! Checking                       PartStart(Text), Text("Checking")
//! <tool_call>lookup              PartEnd, PartStart(ToolCall)
//! <arg_key>code</arg_key>        Name("lookup"), Argument("code")
//! <arg_value>12
//! 3</arg_value>                  Value(Literal("123"))
//! </tool_call><|observation|>    PartEnd, End(Stop)
//! ```
//!
//! # Collecting a Message
//!
//! When a [prompt](crate::RenderedConversation) continues an assistant message, create the collector with
//! [`ResponseParser::message_builder`] before passing any sampled tokens to the parser. The collector includes the
//! prompt prefix and the parser emits only the new deltas. For decoded text, feed the prefix through both stages once.
//! Always use the result of [`StreamingProcessor::process`], which can already contain the message.
//!
//! ```rust
//! use ryft_sequences::{Message, MessageBuilder, Mistral5ResponseFormat, ResponseTextParser, Role, StreamingProcessor};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
//! let mut replies = parser.then(MessageBuilder::new());
//! assert_eq!(replies.process("[THINK]Greet.[/THINK]Hel")?, None);
//! let message = Message::new(Role::Assistant).with_reasoning("Greet.").with_text("Hello");
//! assert_eq!(replies.process("lo</s>")?, Some(message));
//! assert_eq!(replies.finish("")?, None);
//! # Ok(())
//! # }
//! ```
//!
//! # Interruption and Errors
//!
//! With no stop, [`StreamingProcessor::finish`] returns [`ResponseEnd::Interrupted`]. The collector keeps recoverable
//! text and omits unfinished calls. [`ResponseParser::parse`] instead accepts an omitted stop at a legal endpoint.
//! A format error identifies an input position without quoting the response. Positions count tokens or UTF-8 bytes.
//! After an error from `process`, call the parser directly with an empty chunk to drain preceding deltas from the
//! failed chunk. A composed processor short-circuits on error and a failed `finish` consumes the parser.

use std::borrow::Cow;
use std::collections::HashMap;
use std::mem::{replace, take};
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::renderers::RendererError;
use crate::renderers::conversations::{ContentPart, Message, MessagePart, Region, ToolCall};
use crate::renderers::json::{JsonObject, JsonValue, MAXIMUM_DEPTH};
use crate::{
    Alignment, AlignmentBuilder, Annotations, Bytes, SpecialTokenDecoding, StreamingProcessor, TokenId, Tokenizer,
    Tokens,
};

/// Kind of a [`MessagePart`] in the response of a model.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ResponsePartKind {
    /// Text for the user, which becomes a [`ContentPart::Text`].
    Text,

    /// Update for the user while the model is still working, which becomes a [`MessagePart::Commentary`].
    Commentary,

    /// Reasoning of the model, which becomes a [`MessagePart::Reasoning`].
    Reasoning,

    /// Call of a tool, which becomes a [`MessagePart::ToolCall`].
    ToolCall,
}

/// One addition to a response. Parts never overlap. Pass all deltas to a [`MessageBuilder`] to collect the message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResponseDelta {
    /// Opens a part.
    PartStart(ResponsePartKind),

    /// Appends to the current text, reasoning or commentary.
    Text(String),

    /// Extends the current tool call.
    ToolCall(ToolCallDelta),

    /// Closes the current part.
    PartEnd,

    /// Separates actions in one generation.
    Boundary(ResponseBoundary),

    /// Ends the generation. No further deltas can follow.
    End(ResponseEnd),
}

/// A separator after which the same generation can continue.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ResponseBoundary {
    /// Ends an action within the turn.
    Action,

    /// Ends a turn before another turn in the same generation.
    Turn,
}

/// Reason why a response ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResponseEnd {
    /// The format reached a stop marker or the complete input ended at a legal stopping point.
    Stop,

    /// The model handed control to a tool or another participant.
    Handoff,

    /// Input ended before a stop. An unfinished call cannot be executed.
    Interrupted {
        /// Unconfirmed name of the interrupted tool, if the format could recover it.
        tool_name: Option<String>,
    },
}

/// One field of a tool call or a step in reading an argument. The name can follow the arguments. Wait for a validated
/// part before using its arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolCallDelta {
    /// Identifier supplied by the model, if any.
    Id(String),

    /// Confirmed function name. A name in a JSON envelope can follow its arguments.
    Name(String),

    /// Starts one named argument. Its value follows.
    Argument(String),

    /// Contributes to the current argument.
    Value(ValueDelta),
}

/// One step in reading a value. Arrays contain values and objects contain key and value pairs. A number arrives only
/// when its spelling is complete. A literal holds an entire unquoted field for a consumer to interpret according to the
/// tool's schema. String content arrives decoded, including across escapes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueDelta {
    /// JSON null.
    Null,

    /// Boolean literal.
    Boolean(bool),

    /// Complete number in its original spelling, including any exponent.
    Number(String),

    /// Complete field whose interpretation depends on the tool schema.
    Literal(String),

    /// Opens a string. An empty string has no intervening content.
    StringStart,

    /// Nonempty decoded string fragment. A single escape can span multiple pushes.
    StringContent(String),

    /// Closes the current string.
    StringEnd,

    /// Opens an array.
    ArrayStart,

    /// Closes the innermost array.
    ArrayEnd,

    /// Opens an object nested in an argument.
    ObjectStart,

    /// Decoded key in the innermost object. Its value follows.
    Key(String),

    /// Closes the innermost object.
    ObjectEnd,
}

/// Syntax of the original [arguments](ToolCallArguments) of a tool call.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArgumentSyntax {
    /// A JSON object, including the original whitespace, key order, escapes and number spelling.
    Json,

    /// Model-specific syntax, such as the key and value tags of GLM 5.2.
    Native,
}

/// Label for the UTF-8 byte range of one completed call's arguments in the decoded response.
///
/// [Token parsers](ResponseParser::with_argument_annotations) and
/// [text parsers](ResponseTextParser::with_argument_annotations) report the spelling that the format validated.
/// For example, Inkling 2 selects just the `args` object inside the envelope. A GLM 5.2 call with no arguments
/// contributes a point immediately before `</tool_call>`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolCallArguments {
    /// Index of the call in the assistant message.
    part: usize,

    /// Syntax of the annotated bytes.
    syntax: ArgumentSyntax,
}

impl ToolCallArguments {
    /// Creates a label for the arguments of the tool call at index `part` in [`Message::parts`].
    #[inline]
    pub fn new(part: usize, syntax: ArgumentSyntax) -> Self {
        Self { part, syntax }
    }

    /// Returns the index in [`Message::parts`], counting all parts, including those continued from the prompt.
    #[inline]
    pub fn part(&self) -> usize {
        self.part
    }

    /// Returns the syntax of the annotated bytes.
    #[inline]
    pub fn syntax(&self) -> ArgumentSyntax {
        self.syntax
    }
}

/// Input to one step of a [`ResponseFormat`]. The format chooses the active [markers](ResponseFormat::markers)
/// for its current state and [interprets](ResponseFormat::process) each piece. The parser decides which pieces
/// are markers based on the input it receives.
///
/// For example, when `[THINK]` is active, a [`ResponseParser`] delivers a single token spelling `[THINK]`
/// as a [marker](Self::Marker). Several ordinary tokens spelling the same string remain [text](Self::Text).
/// A [`ResponseTextParser`] has no token identities and recognizes `[THINK]` even across a split between
/// `[TH` and `INK]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ResponsePiece<'o> {
    /// An active marker or, on the token path, any special token. A marker need not change the structure of
    /// the response. For example, the format can pass a quote inside a JSON string to its JSON reader.
    Marker(&'o str),

    /// Non-empty ordinary text, possibly just a fragment of a longer run.
    Text(&'o str),
}

/// State machine that parses the responses of one model family. Implement this trait to support another format.
/// A [`ResponseParser`] or a [`ResponseTextParser`] supplies the pieces of the response, so that the state machine
/// does not depend on whether its input is tokens or text.
///
/// This format ends a single text part at a caller-supplied delimiter.
///
/// # Example
///
/// ```rust
/// # use std::ops::Range;
/// # use ryft_sequences::{
/// #     Message, MessageBuilder, RendererError, ResponseFormat, ResponsePartKind, ResponsePiece, ResponseTextParser,
/// #     ResponseWriter, Role, StreamingProcessor,
/// # };
///
/// struct Answer<'a>([&'a str; 1]);
///
/// impl ResponseFormat for Answer<'_> {
///     fn markers(&self) -> &[&str] {
///         &self.0
///     }
///
///     fn process(
///         &mut self,
///         piece: ResponsePiece<'_>,
///         range: Range<usize>,
///         writer: &mut ResponseWriter,
///     ) -> Result<(), RendererError> {
///         match piece {
///             ResponsePiece::Marker(_) => {
///                 self.finish(range.start, writer)?;
///                 writer.end_response();
///             }
///             ResponsePiece::Text(text) => {
///                 if writer.open_part().is_none() {
///                     writer.start_part(ResponsePartKind::Text, range.start);
///                 }
///                 writer.push_text(text);
///             }
///         }
///         Ok(())
///     }
///
///     fn finish(&mut self, position: usize, writer: &mut ResponseWriter) -> Result<(), RendererError> {
///         writer.end_part(position);
///         Ok(())
///     }
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut answers = ResponseTextParser::new(Answer(["<end>"])).then(MessageBuilder::new());
/// assert_eq!(answers.process("Hi<en")?, None);
/// assert_eq!(answers.process("d>")?, Some(Message::text(Role::Assistant, "Hi")));
/// assert_eq!(answers.finish("")?, None);
/// # Ok(())
/// # }
/// ```
pub trait ResponseFormat: Send {
    /// Returns the markers that have a meaning in the current state (e.g., only the closing quote inside a string). If
    /// several of them match, the first one wins. Everything else is text, except that a [`ResponseParser`] also treats
    /// every special token of the vocabulary as a marker.
    ///
    /// Both parsers search ahead before passing a piece to the format. Only a marker can introduce new markers on the
    /// token path. On the text path [`ResponseWriter::consume_prefix`] can also request a new search over the remainder
    /// of a piece after the format changes state.
    fn markers(&self) -> &[&str];

    /// Selects the grammar for the start of unconsumed text before [`ResponseTextParser`] scans for markers.
    /// For example, a format can wait for a separator before deciding whether a language name is ordinary text.
    ///
    /// Return `false` to wait for more input. The next call includes the same prefix, so remember the offset already
    /// examined for a long field. At the end of input the parser delivers any unresolved prefix as a single
    /// [partial](ResponseWriter::is_partial_marker) text piece. The token parser uses token identity instead.
    fn text_ready(&mut self, rest: &str) -> bool {
        let _ = rest;
        true
    }

    /// Processes the next piece of the response and adds the result to `writer`. A stop marker ends the response with
    /// [`Self::finish`] and [`ResponseWriter::end_response`].
    ///
    /// # Parameters
    ///
    ///   - `piece`: Next piece of the response.
    ///   - `range`: Range of the tokens, or the bytes of text, that the piece consists of.
    ///   - `writer`: Writer for the current chunk.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] if the format does not allow `piece` here. The message cannot quote
    /// the response.
    fn process(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        writer: &mut ResponseWriter,
    ) -> Result<(), RendererError>;

    /// Ends the open part of the response, if any, at `position`, where a stop marker or the end of the input is.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] if the open part requires more input. The part then stays open.
    fn finish(&mut self, position: usize, writer: &mut ResponseWriter) -> Result<(), RendererError>;
}

/// Output of a [`ResponseFormat`] for the current chunk. Part boundaries count input tokens or text bytes.
///
/// The suffix `_from` identifies the source of an emitted [`ResponseDelta`]. Pass the decoded UTF-8 byte range
/// that produced the delta to [`Self::push_text_from`], [`Self::push_tool_call_from`] or [`Self::boundary_from`].
/// For example, if the format holds back a newline until the next piece, use the range of the original newline.
///
/// [`Self::annotate_arguments`] labels the decoded byte range itself. It emits no delta. A single annotation can
/// span many argument deltas or mark the position of an empty argument list. Both kinds of ranges use the
/// coordinates of [`Self::bytes`], including any prompt continuation.
#[derive(Clone, Debug, Default)]
pub struct ResponseWriter {
    /// Deltas waiting to be drained, including the valid prefix of a failed push.
    deltas: Vec<ResponseDelta>,

    /// Optional byte origins across all pushes, independent of the token regions of completed parts.
    origins: Option<Box<DeltaOrigins>>,

    /// Direct collector used only when the caller requests a complete message.
    collector: Option<Box<ResponseCollector>>,

    /// Number of prompt tokens before the first sampled token.
    continued_length: usize,

    /// Number of completed parts, including those entirely inside the prompt.
    parts: usize,

    /// Kind of the part being parsed, if any.
    open_part: Option<ResponsePartKind>,

    /// First token or byte of the current part, including any opening delimiter.
    part_start: usize,

    /// Absolute decoded byte range of the piece being processed, including the prompt.
    bytes: Range<usize>,

    /// Length of the prefix accepted by the format when it returns early.
    consumed: Option<usize>,

    /// Whether the current piece is a marker, which can supply the origin of a structural delta.
    is_marker: bool,

    /// Whether the final piece was a possible prefix of a longer marker.
    partial_marker: bool,

    /// Whether the driver recognizes markers in decoded text.
    text_input: bool,

    /// Whether the caller has pushed a chunk, even an empty or invalid one. Priming from the prompt does not count.
    started: bool,

    /// Decoded byte ranges of completed calls when requested by the caller.
    arguments: Option<Box<ArgumentSpans>>,

    /// Whether the format is flushing after the input ended without a stop.
    interrupted: bool,

    /// Whether the writer has emitted a terminal delta.
    is_ended: bool,

    /// Whether the format has explicitly discarded the remaining input.
    ignored: bool,
}

impl ResponseWriter {
    /// Starts before the first input piece.
    fn new() -> Self {
        Self::default()
    }

    /// Returns whether markers were recognized in decoded text. A marker spelling inside a quoted string can be literal
    /// on this path even when a special token with that spelling would be invalid.
    #[inline]
    pub fn is_text_input(&self) -> bool {
        self.text_input
    }

    /// Returns whether the last piece was held back for a possible longer marker. It can be a shorter marker or text
    /// that could have become a marker with more input. A format can withhold such a suffix when publishing it would
    /// turn markup into speech.
    #[inline]
    pub fn is_partial_marker(&self) -> bool {
        self.partial_marker
    }

    /// Returns whether [`ResponseFormat::finish`] is recovering a stream that ran out of input before a stop. This is
    /// `false` for complete responses, even when the sampler omitted the stop marker.
    #[inline]
    pub fn is_interrupted(&self) -> bool {
        self.interrupted
    }

    /// Returns the decoded bytes of this piece, counting the prompt continuation and all markers.
    #[inline]
    pub fn bytes(&self) -> Range<usize> {
        self.bytes.clone()
    }

    /// Returns the kind of the open part, or [`None`] if no part is open.
    #[inline]
    pub fn open_part(&self) -> Option<ResponsePartKind> {
        self.open_part
    }

    /// Returns the position at which the open part starts.
    #[inline]
    pub fn part_start(&self) -> usize {
        self.part_start
    }

    /// Starts a part of `kind` at the position `start`, which is that of its first marker or text.
    ///
    /// # Panics
    ///
    /// Panics if another part is open or the response has ended.
    pub fn start_part(&mut self, kind: ResponsePartKind, start: usize) {
        assert!(!self.is_ended, "a part should start before the response ends");
        assert!(self.open_part.is_none(), "the previous part should end before the next one starts");
        self.open_part = Some(kind);
        self.part_start = start;
        self.emit(ResponseDelta::PartStart(kind), self.syntax());
    }

    /// Appends `text` from the current piece to the open part.
    ///
    /// # Panics
    ///
    /// Panics outside an open text, reasoning or commentary part.
    pub fn push_text(&mut self, text: &str) {
        self.push_text_from(text, self.bytes());
    }

    /// Appends `text` from the decoded byte range `bytes`. Use this when the source differs from the current
    /// piece, for example when the format held back a newline in a previous piece.
    ///
    /// # Panics
    ///
    /// Panics outside an open text, reasoning or commentary part.
    pub fn push_text_from(&mut self, text: &str, bytes: Range<usize>) {
        let kind = self.open_part.expect("text should belong to an open part");
        assert_ne!(kind, ResponsePartKind::ToolCall);

        if text.is_empty() {
            return;
        }

        if let Some(collector) = &mut self.collector {
            collector.push_text(text);
        } else {
            self.emit(ResponseDelta::Text(text.to_string()), bytes);
        }
    }

    /// Adds a field or argument value from the decoded byte range `bytes` to the current tool call.
    ///
    /// # Panics
    ///
    /// Panics outside a tool call.
    pub fn push_tool_call_from(&mut self, delta: ToolCallDelta, bytes: Range<usize>) {
        assert_eq!(self.open_part, Some(ResponsePartKind::ToolCall), "a tool field should belong to an open tool call");
        self.emit(ResponseDelta::ToolCall(delta), bytes);
    }

    /// Labels the original arguments of the current tool call. Call this once after validating the call and immediately
    /// before [closing the part](Self::end_part). Both endpoints must lie on UTF-8 character boundaries in the decoded
    /// response. Use the positions from [`Self::bytes`], including any prompt continuation. An empty range marks the
    /// position of an empty argument list.
    ///
    /// # Panics
    ///
    /// Panics outside a tool call.
    pub fn annotate_arguments(&mut self, bytes: Range<usize>, syntax: ArgumentSyntax) {
        assert_eq!(self.open_part, Some(ResponsePartKind::ToolCall), "arguments should belong to an open tool call");
        if let Some(arguments) = &mut self.arguments
            && self.parts >= arguments.first_part
        {
            arguments.entries.push((bytes, ToolCallArguments::new(self.parts, syntax)));
        }
    }

    /// Closes the open part at the exclusive input position `end`. Does nothing if no part is open.
    pub fn end_part(&mut self, end: usize) {
        if self.open_part.take().is_none() {
            return;
        }

        if let Some(collector) = &mut self.collector {
            collector.end_part(self.parts, self.part_start..end, self.continued_length);
        }

        self.parts += 1;

        self.emit(ResponseDelta::PartEnd, self.syntax());
    }

    /// Reports a separator that allows another action.
    pub fn boundary(&mut self, boundary: ResponseBoundary) {
        self.boundary_from(boundary, self.syntax());
    }

    /// Reports a separator from the decoded byte range `bytes`. Use this when the format recognizes a separator
    /// within a piece or holds it back until later input or a final flush.
    pub fn boundary_from(&mut self, boundary: ResponseBoundary, bytes: Range<usize>) {
        self.emit(ResponseDelta::Boundary(boundary), bytes);
    }

    /// Ends the response at a stop marker.
    ///
    /// # Panics
    ///
    /// Panics if the response has ended or a part is still open.
    pub fn end_response(&mut self) {
        self.end(ResponseEnd::Stop);
    }

    /// Ends the response with the supplied `reason`.
    ///
    /// # Panics
    ///
    /// Panics after a previous end or if a part stays open without an interruption.
    pub fn end(&mut self, reason: ResponseEnd) {
        assert!(!self.is_ended, "a response should end only once");
        assert!(
            self.open_part.is_none() || matches!(reason, ResponseEnd::Interrupted { .. }),
            "the last part should end before the response ends"
        );
        self.is_ended = true;
        self.emit(ResponseDelta::End(reason), self.syntax());
    }

    /// Ends an unfinished tool call with its unconfirmed `name`. The decoded byte range `name_bytes` covers the
    /// name alone. The interruption generates the end of the response.
    ///
    /// # Panics
    ///
    /// Panics if the response has already ended.
    pub fn interrupt_tool_call(&mut self, name: String, name_bytes: Range<usize>) {
        if let Some(origins) = &mut self.origins
            && !name_bytes.is_empty()
        {
            origins.builder.add_shared(name_bytes, origins.count..origins.count + 1);
        }
        self.end(ResponseEnd::Interrupted { tool_name: Some(name) });
    }

    /// Ignores the rest of this chunk and all future input. The parser still flushes the format at the end.
    pub fn ignore_rest(&mut self) {
        self.ignored = true;
    }

    /// Consumes only the first `length` bytes of this text piece. The text parser searches the remainder for the
    /// markers of the new state. The token parser keeps ordinary text separate from marker tokens. The parser rejects
    /// an empty prefix, a split character, or a length outside the piece.
    pub fn consume_prefix(&mut self, length: usize) {
        self.consumed = Some(length);
    }

    /// Omits a call already open in the prompt, even if its arguments start in the sample.
    fn track_arguments(&mut self) {
        let first_part = self.parts + usize::from(self.open_part == Some(ResponsePartKind::ToolCall));
        self.arguments = Some(Box::new(ArgumentSpans { first_part, entries: Vec::new() }));
    }

    /// Builds the index only after the last piece has been validated.
    fn take_arguments(&mut self, extent: usize) -> Result<Annotations<Bytes, ToolCallArguments>, RendererError> {
        Annotations::new(extent, self.arguments.take().unwrap().entries)
            .map_err(|_| RendererError::MalformedResponse { message: "invalid tool call argument range".to_string() })
    }

    /// Returns the marker responsible for a transition or an empty range for an implicit transition.
    fn syntax(&self) -> Range<usize> {
        if self.is_marker { self.bytes() } else { self.bytes.start..self.bytes.start }
    }

    /// Adds a delta and its contributing bytes to this chunk.
    fn emit(&mut self, delta: ResponseDelta, bytes: Range<usize>) {
        if let Some(origins) = &mut self.origins {
            origins.push(&delta, bytes);
        }

        if let Some(collector) = &mut self.collector {
            collector.push(delta);
        } else {
            self.deltas.push(delta);
        }
    }

    /// Delivers one piece and returns the number of bytes the format consumed.
    fn process(
        &mut self,
        format: &mut dyn ResponseFormat,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
    ) -> Result<usize, RendererError> {
        let (ResponsePiece::Text(text) | ResponsePiece::Marker(text)) = piece;

        self.is_marker = matches!(piece, ResponsePiece::Marker(_));
        self.bytes = self.bytes.end..self.bytes.end + text.len();

        let start = range.start;
        if self.is_ended {
            return Err(RendererError::MalformedResponse {
                message: format!("unexpected text at position {start} after the stop token"),
            });
        }

        // A partial marker at interruption can be invalid as text and still be a valid response prefix.
        if let Err(error) = format.process(piece, range, self)
            && (self.is_marker || !self.partial_marker)
        {
            return Err(error);
        }

        let length = self.consumed.take().unwrap_or(text.len());
        if length == 0 || !text.is_char_boundary(length) || (self.is_marker && length != text.len()) {
            return Err(RendererError::MalformedResponse {
                message: format!("invalid piece length at position {start}"),
            });
        }

        self.bytes.end = self.bytes.start + length;

        Ok(length)
    }

    /// Flushes an interrupted part without inventing a completed call.
    fn end_input(&mut self, format: &mut dyn ResponseFormat, position: usize) {
        if !self.is_ended {
            self.is_marker = false;
            if !self.partial_marker {
                self.bytes.start = self.bytes.end;
            }

            self.interrupted = true;

            if format.finish(position, self).is_err() && self.open_part != Some(ResponsePartKind::ToolCall) {
                self.end_part(position);
            }

            if !self.is_ended {
                self.end(ResponseEnd::Interrupted { tool_name: None });
            }
        }
    }
}

/// [`StreamingProcessor`] that parses the sampled tokens of a response. Create one with
/// [`Renderer::response_parser`](crate::Renderer::response_parser). See the
/// [module documentation](crate::renderers::responses) for an overview.
///
/// A token is a marker if it is a special token or if its string is one of the [`ResponseFormat::markers`]. The
/// tokenizer decodes the tokens between two markers. An answer that spells a marker with several tokens remains text.
///
/// This type has no parameters for the tokenizer and the format, so that a `dyn Renderer` can return it.
pub struct ResponseParser<'o> {
    /// State machine of the format.
    format: Box<dyn ResponseFormat + 'o>,

    /// Deltas of the current chunk.
    writer: ResponseWriter,

    /// Deltas from the prompt that prime a new message builder.
    prefix: Vec<ResponseDelta>,

    /// Function that returns the string of a token if it is special or one of the given markers, and [`None`] for every
    /// other token.
    marker: Box<dyn FnMut(TokenId, &[&str]) -> Option<&'o str> + Send + 'o>,

    /// Function that decodes the next tokens between two markers. The second argument is whether they are the last ones
    /// before a marker or the end of the response.
    decode: Box<dyn FnMut(&[TokenId], bool, Option<&mut TokenOrigins>) -> Result<String, RendererError> + Send + 'o>,

    /// Unfinished decoding run in the prompt. Released on the first plain push or transferred to the tracker.
    continuation: Option<Box<DecodingRun>>,

    /// Present only when the caller requests a final alignment.
    origins: Option<Box<TokenOrigins>>,

    /// Number of tokens that the parser has processed.
    position: usize,

    /// Position of the first token after the text that the format has received since the last marker, or [`None`] if no
    /// token followed that marker.
    text_start: Option<usize>,
}

impl<'o> ResponseParser<'o> {
    /// Creates a [`ResponseParser`] that has already processed `continued_tokens`. It returns no deltas for them,
    /// but the final message contains their parts.
    ///
    /// # Parameters
    ///
    ///   - `tokenizer`: Tokenizer of the model.
    ///   - `format`: State machine in its state after the generation prefix of the prompt.
    ///   - `continued_tokens`: Tokens of the response that the prompt already contains, which
    ///     [`RenderedConversation::continued_tokens`](crate::RenderedConversation::continued_tokens) returns.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] if `continued_tokens` are malformed or contain a stop token,
    /// and [`RendererError::Tokenizer`] if decoding fails.
    pub fn new(
        tokenizer: &'o impl Tokenizer,
        format: impl ResponseFormat + 'o,
        continued_tokens: &[TokenId],
    ) -> Result<Self, RendererError> {
        // The default special token check decodes the token. Cache its spelling and classification, but check the
        // active markers each time because they depend on the state of the format.
        let mut checked_tokens = HashMap::new();
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        let mut parser = Self {
            format: Box::new(format),
            writer: ResponseWriter::new(),
            prefix: Vec::new(),
            marker: Box::new(move |token, markers| {
                let (text, is_special) = *checked_tokens
                    .entry(token)
                    .or_insert_with(|| (tokenizer.token(token), tokenizer.is_special_token(token)));
                text.filter(|text| is_special || markers.contains(text))
            }),
            continuation: None,
            origins: None,
            decode: Box::new(move |tokens, is_last, origins| {
                let text = if is_last {
                    replace(&mut decoder, tokenizer.decoder(SpecialTokenDecoding::Keep)).finish(tokens)
                } else {
                    decoder.process(tokens)
                }?;
                if let Some(origins) = origins {
                    origins.decode(tokenizer, tokens, &text, is_last)?;
                }
                Ok(text)
            }),
            position: 0,
            text_start: None,
        };

        parser.writer.continued_length = continued_tokens.len();
        parser.process_tokens(continued_tokens)?;

        if parser.writer.is_ended {
            return Err(RendererError::MalformedResponse {
                message: format!("unexpected stop token at position {}", parser.position - 1),
            });
        }

        parser.prefix = take(&mut parser.writer.deltas);
        Ok(parser)
    }

    /// Annotates the original arguments of completed tool calls. Optionally chain an alignment method on the returned
    /// [`TrackedResponseParser`] before the first push. Clears `destination` now and publishes it only on successful
    /// [`StreamingProcessor::finish`]. An interrupted call and a call already open in the prompt have no entry.
    ///
    /// Retain the decoded response to slice it with [`Annotations::entries`]. Byte zero starts at the first
    /// [continued token](crate::RenderedConversation::continued_tokens), or the first sampled token if there
    /// is no continuation. Include each marker's spelling and decode the runs between markers with
    /// [`SpecialTokenDecoding::Keep`], continuing across the prompt boundary. Tokens ignored after
    /// a stop do not contribute bytes. A range can start or end inside a token.
    #[inline]
    pub fn with_argument_annotations(
        self,
        destination: &mut Option<Annotations<Bytes, ToolCallArguments>>,
    ) -> TrackedResponseParser<'_, Self, Tokens> {
        self.track().with_argument_annotations(destination)
    }

    /// Tracks the sampled tokens contributing to each delta. Call this before the first push. The parser clears
    /// `destination` now and writes it only on successful [`StreamingProcessor::finish`], including interruption.
    /// Contributions from the prompt are marked generated. The parser retains ordinary tokens until the decoder
    /// flushes, then uses [`Tokenizer::decode_with_alignment`] once to recover their byte origins. A tokenizer can
    /// conservatively relate an entire run to every byte in it.
    #[inline]
    pub fn with_alignment(
        self,
        destination: &mut Option<Alignment<Tokens, ResponseDeltas>>,
    ) -> TrackedResponseParser<'_, Self, Tokens> {
        self.track().with_alignment(destination)
    }

    /// Also aligns concatenated UTF-8 bytes of [`ResponseDelta::Text`] and [`ValueDelta::StringContent`], in emission
    /// order. This lets a consumer locate a substring within a delta. Escapes share their entire spelling and the
    /// precision of a token source depends on the tokenizer. Both results are published together.
    #[inline]
    pub fn with_content_alignment<'a>(
        self,
        destination: &'a mut Option<Alignment<Tokens, ResponseDeltas>>,
        content: &'a mut Option<Alignment<Tokens, Bytes>>,
    ) -> TrackedResponseParser<'a, Self, Tokens> {
        self.track().with_content_alignment(destination, content)
    }

    /// Creates a collector that already includes the prompt continuation. Call this before the first input chunk,
    /// then pass the collector to [`StreamingProcessor::then`].
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] if the format emitted an invalid prefix.
    #[inline]
    pub fn message_builder(&self) -> Result<MessageBuilder, RendererError> {
        let mut builder = MessageBuilder::new();
        builder.process(&self.prefix)?;
        Ok(builder)
    }

    /// Parses `tokens`, the entire response to the prompt of this parser, at once. The result is the same as that of
    /// [`Renderer::parse_with_regions`](crate::Renderer::parse_with_regions), except that it takes the prompt into
    /// account. If the prompt continues a message, the result contains the parts of that message as well, and the
    /// regions cover only `tokens`.
    ///
    /// The end of `tokens` counts as a stop token, because samplers can omit it. Use [`StreamingProcessor::finish`]
    /// for a response that was interrupted.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] for malformed output, tokens after a stop token, or a response
    /// that ends where the format requires more input, and [`RendererError::Tokenizer`] if decoding fails.
    pub fn parse(mut self, tokens: &[TokenId]) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        self.writer.collector = Some(Box::new(ResponseCollector::new(self.message_builder()?)));
        self.prefix = Vec::new();
        self.continuation = None;

        self.process_tokens(tokens)?;
        self.process_text(&[], true)?;

        if !self.writer.is_ended {
            self.writer.is_marker = false;
            self.writer.bytes.start = self.writer.bytes.end;
            self.format.finish(self.position, &mut self.writer)?;
            if !self.writer.is_ended {
                self.writer.end_response();
            }
        }

        self.writer.collector.unwrap().finish(tokens.len())
    }

    /// Starts tracking only if the parser has processed at most the prompt continuation.
    fn track<'a>(self) -> TrackedResponseParser<'a, Self, Tokens> {
        let failed = self.writer.started;
        TrackedResponseParser::new(self, failed)
    }

    /// Continues the last ordinary decoding run of the prompt. Earlier prompt bytes have no sampled source.
    fn track_tokens(&mut self) {
        let run = self.continuation.take().map(|run| *run).unwrap_or_default();
        let bytes = self.writer.bytes.end - run.text.len();
        let tokens = self.position - run.tokens.len();

        let mut builder = AlignmentBuilder::new();
        if bytes != 0 {
            builder.add_generated(0..bytes);
        }

        self.origins = Some(Box::new(TokenOrigins { run, tokens, bytes, builder }));
    }

    /// Splits `tokens` into pieces and passes them to the format.
    fn process_tokens(&mut self, mut tokens: &[TokenId]) -> Result<(), RendererError> {
        while !tokens.is_empty() && !self.writer.ignored {
            if self.writer.is_ended {
                return Err(RendererError::MalformedResponse {
                    message: format!("unexpected token at position {} after the stop token", self.position),
                });
            }

            let markers = self.format.markers();
            let text_end = tokens.iter().position(|token| (self.marker)(*token, markers).is_some());

            self.process_text(&tokens[..text_end.unwrap_or(tokens.len())], text_end.is_some())?;

            if self.writer.ignored {
                return Ok(());
            }

            let Some(text_end) = text_end else { return Ok(()) };
            tokens = &tokens[text_end..];

            // The text can remove markers, so check the token again.
            if let Some(marker) = (self.marker)(tokens[0], self.format.markers()) {
                let range = self.position..self.position + 1;
                self.position += 1;

                if let Some(origins) = &mut self.origins {
                    origins.marker(marker);
                }

                self.writer.process(&mut *self.format, ResponsePiece::Marker(marker), range)?;

                tokens = &tokens[1..];
            }
        }

        Ok(())
    }

    /// Decodes `tokens`, none of which are markers, and passes their text to the format. `is_last` is whether a marker
    /// or the end of the response follows, so that the decoder must return the text that it holds back.
    fn process_text(&mut self, tokens: &[TokenId], is_last: bool) -> Result<(), RendererError> {
        if tokens.is_empty() && self.text_start.is_none() {
            return Ok(());
        }

        let start = self.text_start.unwrap_or(self.position);
        let text = (self.decode)(tokens, is_last, self.origins.as_deref_mut())?;

        self.position += tokens.len();
        self.text_start = (!is_last).then_some(if text.is_empty() { start } else { self.position });

        let mut rest = text.as_str();
        while !rest.is_empty() && !self.writer.ignored {
            let length = self.writer.process(&mut *self.format, ResponsePiece::Text(rest), start..self.position)?;
            rest = &rest[length..];
        }

        if !is_last && self.position <= self.writer.continued_length && !tokens.is_empty() {
            self.continuation = Some(Box::new(DecodingRun { tokens: tokens.to_vec(), text }));
        }

        Ok(())
    }

    /// Flushes the decoder before asking the format to recover an interrupted response.
    fn finish_tokens(&mut self, tokens: &[TokenId]) -> Result<(), RendererError> {
        self.process_tokens(tokens)?;
        self.process_text(&[], true)?;
        self.writer.end_input(&mut *self.format, self.position);
        Ok(())
    }
}

impl StreamingProcessor<[TokenId]> for ResponseParser<'_> {
    type Output = Vec<ResponseDelta>;
    type Error = RendererError;

    fn process(&mut self, tokens: &[TokenId]) -> Result<Vec<ResponseDelta>, RendererError> {
        self.writer.started = true;
        self.continuation = None;
        self.prefix = Vec::new();
        self.process_tokens(tokens)?;
        Ok(take(&mut self.writer.deltas))
    }

    fn finish(mut self, tokens: &[TokenId]) -> Result<Vec<ResponseDelta>, RendererError> {
        self.finish_tokens(tokens)?;
        Ok(self.writer.deltas)
    }
}

/// [`StreamingProcessor`] that parses the text of a response, in which markers are spelled out. See the
/// [module documentation](crate::renderers::responses) for an example.
///
/// The parser returns text immediately, except for an ending that could be the start of a marker. Text cannot
/// distinguish a marker from the same characters in an answer, so use a [`ResponseParser`] if the tokens are available.
///
/// To continue a message, process its prefix through both the parser and the collector before new text arrives.
#[derive(Clone, Debug)]
pub struct ResponseTextParser<F> {
    /// State machine of the format.
    format: F,

    /// Deltas of the current chunk.
    writer: ResponseWriter,

    /// Scanner that finds the markers of the format.
    scanner: MarkerScanner,

    /// Number of bytes that the format has received.
    position: usize,
}

impl<F: ResponseFormat> ResponseTextParser<F> {
    /// Creates a [`ResponseTextParser`] for `format`, a state machine in its state after the generation prefix.
    #[inline]
    pub fn new(format: F) -> Self {
        Self {
            format,
            writer: ResponseWriter { text_input: true, ..ResponseWriter::new() },
            scanner: MarkerScanner::default(),
            position: 0,
        }
    }

    /// Annotates the original arguments of completed tool calls. Optionally chain an alignment method on the
    /// returned [`TrackedResponseParser`] before the first push. Clears `destination` now and publishes it only on
    /// successful [`StreamingProcessor::finish`]. Completed calls before an interruption keep their entries.
    ///
    /// Retain the concatenation of the input chunks, including markers and any prefix fed to the parser. Each range
    /// in [`Annotations::entries`] selects the original UTF-8 bytes in that string.
    #[inline]
    pub fn with_argument_annotations(
        self,
        destination: &mut Option<Annotations<Bytes, ToolCallArguments>>,
    ) -> TrackedResponseParser<'_, Self, Bytes> {
        self.track().with_argument_annotations(destination)
    }

    /// Tracks the UTF-8 bytes contributing to each delta across all chunks. Call this before the first push. Clears
    /// `destination` immediately and writes it only after a successful [`StreamingProcessor::finish`]. A delta is one
    /// unit. If it contains a language and speech, both share the entire range after composition.
    #[inline]
    pub fn with_alignment(
        self,
        destination: &mut Option<Alignment<Bytes, ResponseDeltas>>,
    ) -> TrackedResponseParser<'_, Self, Bytes> {
        self.track().with_alignment(destination)
    }

    /// Also aligns concatenated UTF-8 bytes of [`ResponseDelta::Text`] and [`ValueDelta::StringContent`], in emission
    /// order. This lets a consumer locate a substring within a delta. Escapes share their entire spelling and the
    /// precision of a token source depends on the tokenizer. Both results are published together.
    #[inline]
    pub fn with_content_alignment<'a>(
        self,
        destination: &'a mut Option<Alignment<Bytes, ResponseDeltas>>,
        content: &'a mut Option<Alignment<Bytes, Bytes>>,
    ) -> TrackedResponseParser<'a, Self, Bytes> {
        self.track().with_content_alignment(destination, content)
    }

    /// Passes this chunk's deltas to `consume` and returns its result. Like [`StreamingProcessor::process`], this
    /// can produce an empty batch. A caller that handles each batch immediately can borrow the deltas here so that
    /// the parser reuses the allocation on the next push. Call [`StreamingProcessor::finish`] for the final batch.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] if the format rejects the input. The callback is skipped.
    /// Pass an empty chunk to drain any deltas that preceded the error.
    pub fn process_with<R>(
        &mut self,
        text: &str,
        consume: impl FnOnce(&[ResponseDelta]) -> R,
    ) -> Result<R, RendererError> {
        self.push(text)?;
        let result = consume(&self.writer.deltas);
        self.writer.deltas.clear();
        Ok(result)
    }

    /// Starts tracking only if no chunk has reached the parser, including a pending marker.
    fn track<'a>(self) -> TrackedResponseParser<'a, Self, Bytes> {
        let failed = self.writer.started;
        TrackedResponseParser::new(self, failed)
    }

    /// Discards the unconsumed input on error so the caller can still drain the preceding deltas.
    fn push(&mut self, text: &str) -> Result<(), RendererError> {
        self.writer.started = true;
        self.process_text(text, false).inspect_err(|_| self.scanner = MarkerScanner::default())
    }

    /// Splits `text` into pieces and passes them to the format.
    fn process_text(&mut self, text: &str, last: bool) -> Result<(), RendererError> {
        if self.writer.ignored {
            return Ok(());
        }

        // Borrow the chunk unless a marker or a field from the previous chunk is still pending.
        let buffered = !self.scanner.rest().is_empty();
        let mut rest = if buffered {
            self.scanner.push(text);
            self.scanner.rest()
        } else {
            text
        };

        let input_length = rest.len();
        while !self.writer.ignored && !rest.is_empty() {
            if self.writer.is_ended {
                return Err(RendererError::MalformedResponse {
                    message: format!("unexpected text at position {} after the stop token", self.position),
                });
            }

            self.writer.partial_marker = false;
            let ready = self.format.text_ready(rest);
            let markers = self.format.markers();
            let (length, marker) = match ready.then(|| MarkerScanner::find(rest, markers)).flatten() {
                Some(piece) => piece,
                None if last => {
                    // At EOF a complete shorter delimiter wins over an unfinished longer one.
                    let marker = markers.iter().copied().find(|marker| ready && rest.starts_with(marker));
                    self.writer.partial_marker = true;
                    (marker.map_or(rest.len(), str::len), marker)
                }
                None => break,
            };

            let text = &rest[..length];
            let piece = if marker.is_some() { ResponsePiece::Marker(text) } else { ResponsePiece::Text(text) };
            let range = self.position..self.position + length;
            let consumed = self.writer.process(&mut self.format, piece, range)?;
            self.position += consumed;
            rest = &rest[consumed..];
        }

        let consumed = input_length - rest.len();
        if buffered {
            self.scanner.skip(consumed);
        } else if !rest.is_empty() && !self.writer.ignored {
            self.scanner.push(&text[consumed..]);
        }

        Ok(())
    }

    /// Resolves pending markers before the final format transition.
    fn finish_text(&mut self, text: &str) -> Result<(), RendererError> {
        self.process_text(text, true)?;
        self.writer.end_input(&mut self.format, self.position);
        Ok(())
    }
}

impl<F: ResponseFormat> StreamingProcessor<str> for ResponseTextParser<F> {
    type Output = Vec<ResponseDelta>;
    type Error = RendererError;

    fn process(&mut self, text: &str) -> Result<Vec<ResponseDelta>, RendererError> {
        self.push(text)?;
        Ok(take(&mut self.writer.deltas))
    }

    fn finish(mut self, text: &str) -> Result<Vec<ResponseDelta>, RendererError> {
        self.finish_text(text)?;
        Ok(self.writer.deltas)
    }
}

/// A [`ResponseParser`] or [`ResponseTextParser`] that also produces alignments or argument annotations.
///
/// Chain the tracking methods in either order before the first push. Each method clears the destinations it receives
/// and replaces only those destinations. For example, [`Self::with_alignment`] replaces the delta alignment while
/// preserving any request for content alignment or argument annotations.
///
/// The parser publishes all requested results together on a successful [`StreamingProcessor::finish`], including an
/// interruption. If a push fails or tracking is configured after the first push, all destinations stay empty, even
/// if the caller drains earlier deltas and finishes successfully. An empty push counts as the first push.
///
/// The input unit `U` is [`Tokens`] for sampled tokens and [`Bytes`] for text. Argument ranges always refer to
/// decoded bytes, including any response prefix continued from the prompt.
pub struct TrackedResponseParser<'a, P, U> {
    /// Parser that consumes the input and produces the deltas.
    parser: P,

    /// Destinations held until the parser finishes.
    tracking: Tracking<'a, U>,

    /// Input units received so far, excluding the prompt. Stays [`None`] until the first chunk.
    extent: Option<usize>,

    /// Whether a failed push or late configuration prevents publication.
    failed: bool,
}

impl<'a, P, U> TrackedResponseParser<'a, P, U> {
    /// Wraps a parser before any destinations have been selected.
    fn new(parser: P, failed: bool) -> Self {
        let tracking = Tracking { alignment: None, content: None, arguments: None };
        Self { parser, tracking, extent: None, failed }
    }

    /// Requests [argument annotations](ToolCallArguments) for completed calls in the decoded response.
    pub fn with_argument_annotations(
        mut self,
        destination: &'a mut Option<Annotations<Bytes, ToolCallArguments>>,
    ) -> Self {
        *destination = None;
        self.tracking.arguments = Some(destination);
        self.failed |= self.extent.is_some();
        self
    }

    /// Requests the input origins of each [`ResponseDelta`] across all chunks.
    pub fn with_alignment(mut self, destination: &'a mut Option<Alignment<U, ResponseDeltas>>) -> Self {
        *destination = None;
        self.tracking.alignment = Some(destination);
        self.failed |= self.extent.is_some();
        self
    }

    /// Requests the origins of each delta and of the concatenated UTF-8 bytes of [`ResponseDelta::Text`] and
    /// [`ValueDelta::StringContent`] in emission order.
    pub fn with_content_alignment(
        mut self,
        destination: &'a mut Option<Alignment<U, ResponseDeltas>>,
        content: &'a mut Option<Alignment<U, Bytes>>,
    ) -> Self {
        *content = None;
        self.tracking.content = Some(content);
        self.with_alignment(destination)
    }
}

impl<F: ResponseFormat> TrackedResponseParser<'_, ResponseTextParser<F>, Bytes> {
    /// Counts all input bytes, including any suffix the format ignores.
    fn advance(&mut self, length: usize) -> usize {
        let extent = self.extent.get_or_insert_with(|| {
            self.tracking.start(&mut self.parser.writer);
            0
        });
        *extent += length;
        *extent
    }
}

impl TrackedResponseParser<'_, ResponseParser<'_>, Tokens> {
    /// Starts token tracking before the first push can release the continuation of the prompt.
    fn advance(&mut self, length: usize) -> usize {
        let extent = self.extent.get_or_insert_with(|| {
            self.tracking.start(&mut self.parser.writer);
            if self.tracking.alignment.is_some() {
                self.parser.track_tokens();
            }
            0
        });
        *extent += length;
        *extent
    }
}

impl<F: ResponseFormat> StreamingProcessor<str> for TrackedResponseParser<'_, ResponseTextParser<F>, Bytes> {
    type Output = Vec<ResponseDelta>;
    type Error = RendererError;

    fn process(&mut self, text: &str) -> Result<Self::Output, RendererError> {
        self.advance(text.len());
        self.parser.process(text).inspect_err(|_| self.failed = true)
    }

    fn finish(mut self, text: &str) -> Result<Self::Output, RendererError> {
        let extent = self.advance(text.len());
        self.parser.finish_text(text)?;
        let mut writer = self.parser.writer;

        if !self.failed {
            // Finish every fallible operation before publishing any result.
            let arguments = self.tracking.arguments.as_ref().map(|_| writer.take_arguments(extent)).transpose()?;
            if let Some(destination) = self.tracking.alignment {
                let (deltas, content) = writer.origins.unwrap().finish(extent)?;
                if let Some(output) = self.tracking.content {
                    *output = content;
                }
                *destination = Some(deltas);
            }

            if let Some(destination) = self.tracking.arguments {
                *destination = arguments;
            }
        }

        Ok(writer.deltas)
    }
}

impl StreamingProcessor<[TokenId]> for TrackedResponseParser<'_, ResponseParser<'_>, Tokens> {
    type Output = Vec<ResponseDelta>;
    type Error = RendererError;

    fn process(&mut self, tokens: &[TokenId]) -> Result<Self::Output, RendererError> {
        self.advance(tokens.len());
        self.parser.process(tokens).inspect_err(|_| self.failed = true)
    }

    fn finish(mut self, tokens: &[TokenId]) -> Result<Self::Output, RendererError> {
        let extent = self.advance(tokens.len());
        self.parser.finish_tokens(tokens)?;
        let mut writer = self.parser.writer;

        if !self.failed {
            let arguments =
                self.tracking.arguments.as_ref().map(|_| writer.take_arguments(writer.bytes.end)).transpose()?;
            if let Some(destination) = self.tracking.alignment {
                let decoded = self.parser.origins.unwrap().finish(writer.continued_length, extent)?;
                let (deltas, bytes) = writer.origins.unwrap().finish(decoded.target_extent())?;
                let alignment = decoded.then(&deltas)?;
                if let Some(content) = self.tracking.content {
                    *content = bytes.map(|alignment| decoded.then(&alignment)).transpose()?;
                }
                *destination = Some(alignment);
            }

            if let Some(destination) = self.tracking.arguments {
                *destination = arguments;
            }
        }

        Ok(writer.deltas)
    }
}

/// Collects one assistant [message](Message) from a stream of [response deltas](ResponseDelta).
///
/// The call to [`process`](StreamingProcessor::process) or [`finish`](StreamingProcessor::finish) that receives
/// [`ResponseDelta::End`] returns the message. Consume the result of each call because an empty flush after the end
/// returns [`None`]. An interrupted message keeps unfinished text but omits an open tool call.
///
/// A tool call needs one name, at most one identifier and one value per argument. The name and identifier may follow
/// the arguments. For repeated keys, the first position and the last value are retained as in [`JsonValue::parse`].
/// A format can reject repeated keys before closing the call. An argument can contain up to 128 nested objects and
/// arrays. [`ValueDelta::Literal`] supplies a whole argument and is interpreted as JSON if possible or as a string
/// otherwise.
///
/// # Errors
///
/// Returns [`RendererError::MalformedResponse`] if deltas are out of order, a value is malformed, or the stream
/// finishes without [`ResponseDelta::End`]. Positions count deltas across chunks, starting at zero.
#[derive(Clone, Debug, Default)]
pub struct MessageBuilder {
    /// Completed parts awaiting the end of the response.
    parts: Vec<MessagePart>,

    /// Part being assembled, if any.
    part: Option<Part>,

    /// Position of the next delta.
    position: usize,

    /// Whether a previous call returned the message.
    ended: bool,
}

impl MessageBuilder {
    /// Creates an empty builder. To collect a continued response with its prefix,
    /// use [`ResponseParser::message_builder`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the completed parts in order. When the response ends, these parts move into the returned [`Message`].
    #[inline]
    pub fn parts(&self) -> &[MessagePart] {
        &self.parts
    }

    /// Appends ordinary text directly from the decoder when parsing a complete response.
    fn push_text(&mut self, text: &str) -> Result<(), RendererError> {
        match self.part.as_mut() {
            Some(Part::Text(value) | Part::Commentary(value) | Part::Reasoning(value)) => value.push_str(text),
            None | Some(Part::ToolCall(_)) => {
                return Err(RendererError::MalformedResponse {
                    message: format!("invalid response delta at position {}", self.position),
                });
            }
        }
        Ok(())
    }

    /// The collector can transfer the strings of a call directly. A streaming consumer borrows the caller's deltas.
    fn push_tool_call(&mut self, delta: Cow<'_, ToolCallDelta>) -> Result<(), RendererError> {
        let invalid = || RendererError::MalformedResponse {
            message: format!("invalid response delta at position {}", self.position),
        };
        let Some(Part::ToolCall(call)) = &mut self.part else { return Err(invalid()) };
        call.push(delta).ok_or_else(invalid)
    }

    /// Applies one delta. An invalid transition reports only its position because the payload can be private.
    fn push(&mut self, delta: &ResponseDelta) -> Result<Option<Message>, RendererError> {
        let position = self.position;
        let invalid =
            || RendererError::MalformedResponse { message: format!("invalid response delta at position {position}") };
        if self.ended {
            return Err(invalid());
        }

        match delta {
            ResponseDelta::PartStart(kind) if self.part.is_none() => {
                self.part = Some(match kind {
                    ResponsePartKind::Text => Part::Text(String::new()),
                    ResponsePartKind::Commentary => Part::Commentary(String::new()),
                    ResponsePartKind::Reasoning => Part::Reasoning(String::new()),
                    ResponsePartKind::ToolCall => Part::ToolCall(Call::default()),
                });
            }
            ResponseDelta::Text(text) if !text.is_empty() => self.push_text(text)?,
            ResponseDelta::ToolCall(delta) => self.push_tool_call(Cow::Borrowed(delta))?,
            ResponseDelta::PartEnd => self.parts.push(self.part.take().and_then(Part::finish).ok_or_else(invalid)?),
            ResponseDelta::Boundary(_) if self.part.is_none() => {}
            ResponseDelta::End(reason) => {
                let complete = match reason {
                    ResponseEnd::Stop | ResponseEnd::Handoff if self.part.is_none() => true,
                    ResponseEnd::Stop | ResponseEnd::Handoff => return Err(invalid()),
                    ResponseEnd::Interrupted { tool_name } => {
                        if tool_name.is_some()
                            && !matches!(&self.part, Some(Part::ToolCall(call)) if call.name.is_none())
                        {
                            return Err(invalid());
                        }

                        if let Some(part) = self.part.take()
                            && !matches!(part, Part::ToolCall(_))
                        {
                            self.parts.push(part.finish().unwrap());
                        }

                        false
                    }
                };

                self.ended = true;
                return Ok(Some(Message::from_parsed_parts(take(&mut self.parts), complete)));
            }
            ResponseDelta::PartStart(_) | ResponseDelta::Text(_) | ResponseDelta::Boundary(_) => return Err(invalid()),
        }

        Ok(None)
    }
}

impl StreamingProcessor<[ResponseDelta]> for MessageBuilder {
    type Output = Option<Message>;
    type Error = RendererError;

    fn process(&mut self, chunk: &[ResponseDelta]) -> Result<Self::Output, Self::Error> {
        let mut message = None;
        for delta in chunk {
            message = self.push(delta)?;
            self.position += 1;
        }
        Ok(message)
    }

    fn finish(mut self, chunk: &[ResponseDelta]) -> Result<Self::Output, Self::Error> {
        let message = self.process(chunk)?;
        if !self.ended {
            return Err(RendererError::MalformedResponse {
                message: format!("expected the end of the response at position {}", self.position),
            });
        }
        Ok(message)
    }
}

/// Splits text that arrives in chunks into markers and the text between them.
///
/// [`ResponseTextParser`]s uses such scanners. Use it on its own for parsers that do not build [`Message`]s.
///
/// Add each chunk with [`Self::push`] and then call [`Self::next`] until it returns [`None`]. The scanner returns text
/// immediately and holds back only an ending that could be the start of a marker. This is what happens for the markers
/// `<b>` and `</b>`:
///
/// ```text
/// Chunk     Pieces                       Rest
/// ────────  ───────────────────────────  ──────
/// "a<"      Text("a")                    "<"
/// "b>c</b"  Marker("<b>"), Text("c")     "</b"
/// "r>"      Text("</br>")                ""
/// ```
///
/// Each call takes the markers to look for, because they can depend on what came before. If several markers match at
/// the same position, the first one wins. If a marker is the start of another one, put the longer one first. The
/// scanner then waits until it can distinguish them. No marker can be empty.
///
/// The time is linear in the length of the text for any chunks.
///
/// # Example
///
/// This parser ignores markers inside a quoted string:
///
/// ```rust
/// # use ryft_sequences::{MarkerScanner, ResponsePiece};
/// let mut scanner = MarkerScanner::default();
/// let mut in_string = false;
/// let mut calls = vec![String::new()];
/// for chunk in ["f(\"<e", "nd>\")<en", "d>g()"] {
///     scanner.push(chunk);
///     while let Some(piece) = scanner.next(if in_string { &["\""] } else { &["\"", "<end>"] }) {
///         let call = calls.last_mut().unwrap();
///         match piece {
///             ResponsePiece::Marker("<end>") => calls.push(String::new()),
///             ResponsePiece::Marker(quote) => {
///                 call.push_str(quote);
///                 in_string = !in_string;
///             }
///             ResponsePiece::Text(text) => call.push_str(text),
///         }
///     }
/// }
/// assert_eq!(calls, ["f(\"<end>\")", "g()"]);
/// ```
#[derive(Clone, Debug, Default)]
pub struct MarkerScanner {
    /// Text that starts with [`Self::position`] consumed bytes.
    text: String,

    /// Number of consumed bytes.
    position: usize,
}

impl MarkerScanner {
    /// Returns the text that is not consumed yet. After [`Self::next`] returned [`None`], this is empty or the start
    /// of a marker.
    #[inline]
    pub fn rest(&self) -> &str {
        &self.text[self.position..]
    }

    /// Returns the piece that [`Self::next`] would return, but does not consume it. Use this to decide by its first
    /// marker how to read the text that follows.
    #[inline]
    pub fn peek<'o>(&'o self, markers: &[&'o str]) -> Option<ResponsePiece<'o>> {
        let (length, marker) = Self::find(self.rest(), markers)?;
        Some(marker.map_or_else(|| ResponsePiece::Text(&self.rest()[..length]), ResponsePiece::Marker))
    }

    /// Adds the next chunk of the text.
    pub fn push(&mut self, chunk: &str) {
        self.text.drain(..self.position);
        self.position = 0;
        self.text.push_str(chunk);
    }

    /// Consumes and returns the next marker or the text before it. Returns [`None`] if this requires another chunk,
    /// because the rest is empty or could be the start of a marker.
    pub fn next<'o>(&'o mut self, markers: &[&'o str]) -> Option<ResponsePiece<'o>> {
        let start = self.position;
        let (length, marker) = Self::find(self.rest(), markers)?;
        self.position += length;
        Some(marker.map_or_else(|| ResponsePiece::Text(&self.text[start..self.position]), ResponsePiece::Marker))
    }

    /// Consumes the first `length` bytes of the [`Self::rest`].
    ///
    /// # Panics
    ///
    /// Panics if the rest has no character boundary at `length`.
    #[inline]
    pub fn skip(&mut self, length: usize) {
        assert!(self.rest().is_char_boundary(length), "the skipped text should end between two characters of the rest");
        self.position += length;
    }

    /// Returns the length of the next piece and, if it is a marker, that marker. Returns [`None`] if the rest is empty
    /// or could be the start of a marker.
    fn find<'o>(rest: &str, markers: &[&'o str]) -> Option<(usize, Option<&'o str>)> {
        for (index, _) in rest.char_indices() {
            let candidate = &rest[index..];

            // Most characters cannot start any marker. Only compare the full prefix on a matching first byte.
            let marker = markers.iter().find(|marker| {
                marker.as_bytes().first().is_none_or(|first| *first == candidate.as_bytes()[0])
                    && (candidate.starts_with(**marker) || marker.starts_with(candidate))
            });

            if let Some(marker) = marker {
                return if index > 0 {
                    Some((index, None))
                } else {
                    candidate.starts_with(marker).then_some((marker.len(), Some(*marker)))
                };
            }
        }

        (!rest.is_empty()).then_some((rest.len(), None))
    }
}

/// Position unit counting individual [`ResponseDelta`]s across all output chunks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResponseDeltas;

/// Complete parsing consumes each delta as the format produces it. Even a single input chunk can contain thousands
/// of calls, so only the final message and its regions need to grow with the number of parts.
#[derive(Clone, Debug)]
struct ResponseCollector {
    /// Collects the parts of the message, starting with any continuation from the prompt.
    builder: MessageBuilder,

    /// Stays `Ok(None)` until the builder completes the message or rejects a delta. A later format error takes
    /// precedence over a builder error.
    message: Result<Option<Message>, RendererError>,

    /// Sampled token ranges of completed parts. Parts entirely in the prompt still count toward the part index.
    regions: Vec<(Range<usize>, Region)>,
}

impl ResponseCollector {
    /// Starts with a builder that has already processed any prompt continuation.
    fn new(builder: MessageBuilder) -> Self {
        Self { builder, message: Ok(None), regions: Vec::new() }
    }

    /// Appends decoded text directly to the open part without allocating a text delta.
    fn push_text(&mut self, text: &str) {
        self.collect(|builder| builder.push_text(text).map(|()| None));
    }

    /// Transfers owned tool names and argument keys to the builder.
    fn push(&mut self, delta: ResponseDelta) {
        match delta {
            ResponseDelta::ToolCall(delta) => {
                self.collect(|builder| builder.push_tool_call(Cow::Owned(delta)).map(|()| None));
            }
            _ => self.collect(|builder| builder.push(&delta)),
        }
    }

    /// Records only the sampled portion of the part. Its index still counts parts completed in the prompt.
    fn end_part(&mut self, part: usize, range: Range<usize>, continued_length: usize) {
        let range = range.start.saturating_sub(continued_length)..range.end.saturating_sub(continued_length);
        if !range.is_empty() {
            self.regions.push((range, Region::Part { message: 0, part }));
        }
    }

    /// Returns the message and its regions over the `length` sampled tokens after the format has finished.
    fn finish(self, length: usize) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        let message = self
            .message?
            .ok_or_else(|| RendererError::MalformedResponse { message: "missing response end".to_string() })?;
        let regions = Annotations::new(length, self.regions)
            .map_err(|_| RendererError::MalformedResponse { message: "invalid response region".to_string() })?;
        Ok((message, regions))
    }

    /// Retains the first message or error. Let the format finish so its diagnostic takes precedence if it fails.
    fn collect(&mut self, push: impl FnOnce(&mut MessageBuilder) -> Result<Option<Message>, RendererError>) {
        if matches!(self.message, Ok(None)) {
            self.message = push(&mut self.builder);
            self.builder.position += 1;
        }
    }
}

/// The open part retains only the text or call being assembled.
#[derive(Clone, Debug)]
enum Part {
    /// Text of the assistant's reply so far.
    Text(String),

    /// Update for the user while the assistant is working.
    Commentary(String),

    /// Reasoning accumulated since the start of this part.
    Reasoning(String),

    /// Tool call awaiting its name or arguments, or the delimiter that confirms it.
    ToolCall(Call),
}

impl Part {
    /// Returns the completed part, or [`None`] for a call missing its name or the end of a value.
    fn finish(self) -> Option<MessagePart> {
        Some(match self {
            Self::Text(text) => MessagePart::Content(ContentPart::Text(text)),
            Self::Commentary(text) => MessagePart::Commentary(text),
            Self::Reasoning(text) => MessagePart::Reasoning(text),
            Self::ToolCall(call) => {
                let Scope::Object(arguments, None) = call.scope else { return None };
                if !call.parents.is_empty() {
                    return None;
                }

                let mut result = ToolCall::new(call.name?, arguments.into_value()).ok()?;
                if let Some(id) = call.id {
                    result = result.with_id(id);
                }

                MessagePart::ToolCall(result)
            }
        })
    }
}

/// A tool call starts in the implicit object of its named arguments. Each nested value suspends its parent until the
/// matching end delta supplies the finished value.
#[derive(Clone, Debug, Default)]
struct Call {
    /// Optional identifier supplied by the model.
    id: Option<String>,

    /// Function name, which can follow the arguments.
    name: Option<String>,

    /// String being assembled. Keep it outside the container stack so calls with only scalar arguments do not need
    /// to allocate the stack.
    string: Option<String>,

    /// Innermost unfinished array or object, starting with the argument object.
    scope: Scope,

    /// Outer containers in the order they opened.
    parents: Vec<Scope>,
}

impl Call {
    /// Consumes one call delta, returning [`None`] for an invalid transition.
    fn push(&mut self, delta: Cow<'_, ToolCallDelta>) -> Option<()> {
        if let ToolCallDelta::Value(value) = delta.as_ref() {
            return self.push_value(value);
        }

        if !self.parents.is_empty() {
            return None;
        }

        let Scope::Object(_, key @ None) = &mut self.scope else { return None };
        match delta.into_owned() {
            ToolCallDelta::Id(id) if self.id.is_none() => self.id = Some(id),
            ToolCallDelta::Name(name) if self.name.is_none() => self.name = Some(name),
            ToolCallDelta::Argument(name) => *key = Some(name),
            ToolCallDelta::Id(_) | ToolCallDelta::Name(_) | ToolCallDelta::Value(_) => return None,
        }

        Some(())
    }

    /// Opens a new value, adds content to a string or object, or commits one completed value to its parent.
    fn push_value(&mut self, delta: &ValueDelta) -> Option<()> {
        if self.string.is_some() && !matches!(delta, ValueDelta::StringContent(_) | ValueDelta::StringEnd) {
            return None;
        }

        let value = match delta {
            ValueDelta::Null => JsonValue::Null,
            ValueDelta::Boolean(value) => JsonValue::Boolean(*value),
            ValueDelta::Number(text) => match JsonValue::parse(text).ok()? {
                value @ (JsonValue::Integer(_) | JsonValue::Float(_)) if text.trim() == text => value,
                _ => return None,
            },
            ValueDelta::Literal(text) => {
                if !self.parents.is_empty() {
                    return None;
                }
                JsonValue::parse(text).unwrap_or_else(|_| JsonValue::String(text.clone()))
            }
            ValueDelta::StringStart => {
                if matches!(self.scope, Scope::Object(_, None)) {
                    return None;
                }
                self.string = Some(String::new());
                return Some(());
            }
            ValueDelta::StringContent(text) => {
                if text.is_empty() {
                    return None;
                }
                self.string.as_mut()?.push_str(text);
                return Some(());
            }
            ValueDelta::StringEnd => JsonValue::String(self.string.take()?),
            ValueDelta::ArrayStart => return self.open(Scope::Array(Vec::new())),
            ValueDelta::ArrayEnd => {
                let Scope::Array(values) = replace(&mut self.scope, self.parents.pop()?) else { return None };
                JsonValue::Array(values)
            }
            ValueDelta::ObjectStart => return self.open(Scope::default()),
            ValueDelta::Key(name) => {
                if self.parents.is_empty() {
                    return None;
                }
                let Scope::Object(_, key @ None) = &mut self.scope else { return None };
                *key = Some(name.clone());
                return Some(());
            }
            ValueDelta::ObjectEnd => {
                let Scope::Object(object, None) = replace(&mut self.scope, self.parents.pop()?) else { return None };
                object.into_value()
            }
        };

        match &mut self.scope {
            Scope::Array(values) => values.push(value),
            Scope::Object(object, key) => {
                object.insert(key.take()?, value);
            }
        }

        Some(())
    }

    /// Starts a nested value only where an array element or the value of a named entry can occur.
    fn open(&mut self, scope: Scope) -> Option<()> {
        if matches!(self.scope, Scope::Object(_, None)) || self.parents.len() == MAXIMUM_DEPTH {
            return None;
        }

        self.parents.push(replace(&mut self.scope, scope));
        Some(())
    }
}

/// An unfinished container. An object's pending key belongs to that object even while its value is open.
#[derive(Clone, Debug)]
enum Scope {
    /// Completed array elements in input order.
    Array(Vec<JsonValue>),

    /// Completed entries and the key awaiting its value, if any. The outermost object holds the named arguments.
    Object(JsonObject, Option<String>),
}

impl Default for Scope {
    fn default() -> Self {
        Self::Object(JsonObject::default(), None)
    }
}

/// Alignment of decoded pieces to the deltas already emitted, including those from earlier chunks.
#[derive(Clone, Debug, Default)]
struct DeltaOrigins {
    /// Origins count decoded bytes even on the token path. The decoder supplies the other half at the end of a run.
    builder: AlignmentBuilder,

    /// Number of emitted deltas, excluding any hidden prefix.
    count: usize,

    /// Marker shared by adjacent deltas. Only its outer boundaries are exact.
    previous: Option<Range<usize>>,

    /// Optional origins of concatenated text and string contents.
    content: Option<AlignmentBuilder>,

    /// Number of bytes of content emitted so far.
    length: usize,
}

impl DeltaOrigins {
    /// Records one range. Implicit events have no source, even at an exact input position.
    fn push(&mut self, delta: &ResponseDelta, bytes: Range<usize>) {
        if let Some(content) = &mut self.content
            && let ResponseDelta::Text(text)
            | ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent(text))) = delta
        {
            let target = self.length..self.length + text.len();
            self.length = target.end;

            if bytes.is_empty() {
                content.add_generated(target);
            } else if bytes.len() == text.len() {
                content.add_consecutive(bytes.start, target);
            } else {
                content.add_boundary(bytes.start, target.start);
                content.add_boundary(bytes.end, target.end);
                content.add_shared(bytes.clone(), target);
            }
        }

        if self.previous.as_ref() != Some(&bytes) {
            if let Some(previous) = self.previous.take() {
                self.builder.add_boundary(previous.end, self.count);
            }

            if !bytes.is_empty() {
                self.builder.add_boundary(bytes.start, self.count);
                self.previous = Some(bytes.clone());
            }
        }

        if bytes.is_empty() {
            self.builder.add_generated(self.count..self.count + 1);
        } else {
            self.builder.add_shared(bytes, self.count..self.count + 1);
        }

        self.count += 1;
    }

    /// Completes the relation after the final flush.
    fn finish(
        mut self,
        extent: usize,
    ) -> Result<(Alignment<Bytes, ResponseDeltas>, Option<Alignment<Bytes, Bytes>>), RendererError> {
        if let Some(previous) = self.previous {
            self.builder.add_boundary(previous.end, self.count);
        }
        let content = self.content.map(|builder| builder.build(extent, self.length)).transpose()?;
        Ok((self.builder.build(extent, self.count)?, content))
    }
}

/// One ordinary decoding run between markers. A partially decoded prompt can continue in the first sampled chunk.
#[derive(Default)]
struct DecodingRun {
    /// Tokens since the last marker.
    tokens: Vec<TokenId>,

    /// Text the streaming decoder returned for those tokens.
    text: String,
}

/// Alignment from tokens to the concatenated spellings of markers and ordinary text.
#[derive(Default)]
struct TokenOrigins {
    /// Current run of ordinary tokens.
    run: DecodingRun,

    /// Number of tokens, including markers, before the run.
    tokens: usize,

    /// Number of decoded bytes before the run.
    bytes: usize,

    /// Origins for completed runs and marker tokens.
    builder: AlignmentBuilder,
}

impl TokenOrigins {
    /// Accounts for a marker without decoding it as ordinary input.
    fn marker(&mut self, marker: &str) {
        self.builder.add_boundary(self.tokens, self.bytes);
        if !marker.is_empty() {
            self.builder.add_shared(self.tokens..self.tokens + 1, self.bytes..self.bytes + marker.len());
        }
        self.tokens += 1;
        self.bytes += marker.len();
        self.builder.add_boundary(self.tokens, self.bytes);
    }

    /// Reconciles an entire run once. The decoder can hold a partial character across any number of pushes.
    fn decode(
        &mut self,
        tokenizer: &impl Tokenizer,
        tokens: &[TokenId],
        text: &str,
        last: bool,
    ) -> Result<(), RendererError> {
        self.run.tokens.extend_from_slice(tokens);
        self.run.text.push_str(text);

        if last {
            let result = tokenizer.decode_with_alignment(&self.run.tokens, SpecialTokenDecoding::Keep)?;
            if result.output() != &self.run.text {
                return Err(RendererError::MalformedResponse {
                    message: format!("inconsistent decoding at token position {}", self.tokens),
                });
            }

            self.builder.add_alignment(result.alignment(), self.tokens, self.bytes);

            self.tokens += self.run.tokens.len();
            self.bytes += self.run.text.len();

            self.run.tokens.clear();
            self.run.text.clear();
        }

        Ok(())
    }

    /// Clips all sources to sampled tokens. A delta can come from both the hidden prefix and the sample.
    fn finish(self, prefix: usize, sampled: usize) -> Result<Alignment<Tokens, Bytes>, RendererError> {
        let alignment = self.builder.build::<Tokens, Bytes>(prefix + sampled, self.bytes)?;
        if prefix == 0 {
            return Ok(alignment);
        }

        let mut inputs = AlignmentBuilder::new();
        inputs.add_generated(0..prefix);
        inputs.add_consecutive(0, prefix..prefix + sampled);
        Ok(inputs.build(sampled, prefix + sampled)?.then(&alignment)?)
    }
}

/// Argument spans collected independently of the origins of individual deltas.
#[derive(Clone, Debug)]
struct ArgumentSpans {
    /// Index of the first part that can contribute an entry.
    first_part: usize,

    /// Validated argument ranges in the decoded response.
    entries: Vec<(Range<usize>, ToolCallArguments)>,
}

/// Destinations for the optional results of a [`TrackedResponseParser`].
struct Tracking<'a, U> {
    /// Origins of every emitted delta in input units.
    alignment: Option<&'a mut Option<Alignment<U, ResponseDeltas>>>,

    /// Origins of concatenated text and string contents, requested together with the delta alignment.
    content: Option<&'a mut Option<Alignment<U, Bytes>>>,

    /// Validated argument spans in decoded bytes, independent of the input unit.
    arguments: Option<&'a mut Option<Annotations<Bytes, ToolCallArguments>>>,
}

impl<U> Tracking<'_, U> {
    /// Initializes only the requested collectors, once the caller has supplied all destinations.
    fn start(&self, writer: &mut ResponseWriter) {
        if self.arguments.is_some() {
            writer.track_arguments();
        }

        if self.alignment.is_some() {
            writer.origins = Some(Box::new(DeltaOrigins {
                content: self.content.is_some().then(AlignmentBuilder::new),
                ..DeltaOrigins::default()
            }));
        }
    }
}

/// Appends one delta inside the argument object. Only its own keys at depth one become argument names.
pub(super) fn push_json_argument(writer: &mut ResponseWriter, delta: ValueDelta, bytes: Range<usize>, depth: usize) {
    let delta = match delta {
        ValueDelta::Key(name) if depth == 1 => ToolCallDelta::Argument(name),
        value => ToolCallDelta::Value(value),
    };
    writer.push_tool_call_from(delta, bytes);
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::renderers::conversations::{Role, ToolCall};
    use crate::renderers::gemma_4::Gemma4ResponseFormat;
    use crate::renderers::glm_5_2::Glm5_2ResponseFormat;
    use crate::renderers::inkling_2::Inkling2ResponseFormat;
    use crate::renderers::json::JsonValue;
    use crate::renderers::mistral_5::Mistral5ResponseFormat;
    use crate::renderers::responses::ResponseDelta::{End, PartEnd, PartStart, Text, ToolCall as CallDelta};
    use crate::renderers::responses::ToolCallDelta::{Argument, Id, Name, Value};

    use crate::renderers::tests::{TestTokenizer, final_message, parse_chunks, tokens};
    use crate::{HuggingFaceTokenizer, Projection, SpecialTokenEncoding};

    use super::*;

    /// A colon opens the body. Its two possible terminators share a prefix.
    struct BodyFormat<'o> {
        /// Handoff marker followed by the shorter stop marker.
        terminators: [&'o str; 2],

        /// Whether the parser has consumed the colon that opens the body.
        in_body: bool,
    }

    impl ResponseFormat for BodyFormat<'_> {
        fn markers(&self) -> &[&str] {
            if self.in_body { &self.terminators } else { &[] }
        }

        fn process(
            &mut self,
            piece: ResponsePiece<'_>,
            range: Range<usize>,
            writer: &mut ResponseWriter,
        ) -> Result<(), RendererError> {
            match piece {
                ResponsePiece::Marker(marker) => {
                    self.finish(range.start, writer)?;
                    writer.end(if marker == self.terminators[0] { ResponseEnd::Handoff } else { ResponseEnd::Stop });
                    writer.ignore_rest();
                }
                ResponsePiece::Text(text) if self.in_body => writer.push_text(text),
                ResponsePiece::Text(text) => {
                    if let Some(index) = text.find(':') {
                        self.in_body = true;
                        writer.consume_prefix(index + 1);
                        writer.start_part(ResponsePartKind::Text, range.start + index + 1);
                    }
                }
            }
            Ok(())
        }

        fn finish(&mut self, position: usize, writer: &mut ResponseWriter) -> Result<(), RendererError> {
            writer.end_part(position);
            Ok(())
        }
    }

    /// Returns a [`TestTokenizer`] with the special tokens of a Mistral 5 response.
    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new(Mistral5ResponseFormat::default().markers())
    }

    /// Returns a [`ResponseParser`] for the Mistral 5 format.
    fn parser(tokenizer: &TestTokenizer) -> ResponseParser<'_> {
        ResponseParser::new(tokenizer, Mistral5ResponseFormat::default(), &[]).unwrap()
    }

    #[test]
    fn test_tool_call_arguments_new() {
        let arguments = ToolCallArguments::new(2, ArgumentSyntax::Json);
        assert_eq!(arguments.part(), 2);
        assert_eq!(arguments.syntax(), ArgumentSyntax::Json);
    }

    #[test]
    fn test_response_writer_bytes() {
        // A marker and a multibyte character can each occupy one token.
        let mut format = Mistral5ResponseFormat::default();
        let mut writer = ResponseWriter::new();
        assert_eq!(writer.process(&mut format, ResponsePiece::Marker("[THINK]"), 0..1), Ok(7));
        assert_eq!(writer.bytes(), 0..7);
        assert_eq!(writer.process(&mut format, ResponsePiece::Text("é"), 1..2), Ok(2));
        assert_eq!(writer.bytes(), 7..9);
    }

    #[test]
    fn test_response_writer_open_part() {
        let mut writer = ResponseWriter::new();
        assert_eq!(writer.open_part(), None);
        writer.start_part(ResponsePartKind::Commentary, 0);
        assert_eq!(writer.open_part(), Some(ResponsePartKind::Commentary));
    }

    #[test]
    fn test_response_writer_part_start() {
        let mut writer = ResponseWriter::new();
        writer.start_part(ResponsePartKind::Text, 2);
        assert_eq!(writer.part_start(), 2);
    }

    #[test]
    fn test_response_writer_start_part() {
        let mut writer = ResponseWriter::new();
        writer.start_part(ResponsePartKind::Reasoning, 0);
        assert_eq!(writer.deltas, [ResponseDelta::PartStart(ResponsePartKind::Reasoning)]);
    }

    #[test]
    #[should_panic(expected = "the previous part should end before the next one starts")]
    fn test_response_writer_start_part_open() {
        let mut writer = ResponseWriter::new();
        writer.start_part(ResponsePartKind::Text, 0);
        writer.start_part(ResponsePartKind::Text, 0);
    }

    #[test]
    #[should_panic(expected = "a part should start before the response ends")]
    fn test_response_writer_start_part_ended() {
        let mut writer = ResponseWriter::new();
        writer.end_response();
        writer.start_part(ResponsePartKind::Text, 0);
    }

    #[test]
    fn test_response_writer_push_text() {
        // Empty text produces no delta.
        let mut writer = ResponseWriter::new();
        writer.start_part(ResponsePartKind::Text, 0);
        writer.push_text("");
        writer.push_text("A");
        assert_eq!(writer.deltas[1..], [ResponseDelta::Text("A".to_string())]);
    }

    #[test]
    #[should_panic(expected = "text should belong to an open part")]
    fn test_response_writer_push_text_closed() {
        ResponseWriter::new().push_text("A");
    }

    #[test]
    fn test_response_writer_push_text_from() {
        let mut writer = ResponseWriter::new();
        writer.start_part(ResponsePartKind::Reasoning, 0);
        writer.push_text_from("\n", 0..1);
        assert_eq!(writer.deltas[1..], [ResponseDelta::Text("\n".to_string())]);
    }

    #[test]
    fn test_response_writer_push_tool_call_from() {
        let mut writer = ResponseWriter::new();
        writer.start_part(ResponsePartKind::ToolCall, 0);
        writer.push_tool_call_from(ToolCallDelta::Name("f".to_string()), 1..2);
        assert_eq!(writer.deltas[1..], [ResponseDelta::ToolCall(ToolCallDelta::Name("f".to_string()))]);
    }

    #[test]
    #[should_panic(expected = "a tool field should belong to an open tool call")]
    fn test_response_writer_push_tool_call_from_text() {
        let mut writer = ResponseWriter::new();
        writer.start_part(ResponsePartKind::Text, 0);
        writer.push_tool_call_from(ToolCallDelta::Name("f".to_string()), 0..1);
    }

    #[test]
    fn test_response_writer_annotate_arguments() {
        let mut writer = ResponseWriter::new();
        writer.track_arguments();
        writer.start_part(ResponsePartKind::ToolCall, 0);
        writer.annotate_arguments(4..8, ArgumentSyntax::Native);
        assert_eq!(writer.deltas, [PartStart(ResponsePartKind::ToolCall)]);
        let annotations = writer.take_arguments(10).unwrap();
        assert_eq!(annotations.entries(), &[(4..8, ToolCallArguments::new(0, ArgumentSyntax::Native))]);
    }

    #[test]
    #[should_panic(expected = "arguments should belong to an open tool call")]
    fn test_response_writer_annotate_arguments_closed() {
        ResponseWriter::new().annotate_arguments(0..0, ArgumentSyntax::Json);
    }

    #[test]
    fn test_response_writer_end_part() {
        let mut writer = ResponseWriter::new();
        writer.end_part(0);
        assert!(writer.deltas.is_empty());

        writer.collector = Some(Box::new(ResponseCollector::new(MessageBuilder::new())));
        writer.start_part(ResponsePartKind::Commentary, 0);
        writer.end_part(0);
        assert_eq!(writer.open_part(), None);
        assert!(writer.deltas.is_empty());

        // A part without tokens has no region but still counts toward the index of the next part.
        writer.start_part(ResponsePartKind::Reasoning, 0);
        writer.end_part(2);
        writer.end_response();
        let (message, regions) = writer.collector.unwrap().finish(2).unwrap();
        assert_eq!(message, Message::new(Role::Assistant).with_commentary("").with_reasoning(""));
        assert_eq!(regions.entries(), &[(0..2, Region::Part { message: 0, part: 1 })]);
    }

    #[test]
    fn test_response_writer_boundary() {
        let mut writer = ResponseWriter::new();
        writer.boundary(ResponseBoundary::Turn);
        writer.start_part(ResponsePartKind::Text, 0);
        assert_eq!(
            writer.deltas,
            [ResponseDelta::Boundary(ResponseBoundary::Turn), ResponseDelta::PartStart(ResponsePartKind::Text)],
        );
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_response_writer_boundary_from() {
        let mut writer = ResponseWriter { origins: Some(Box::default()), ..ResponseWriter::new() };
        writer.boundary_from(ResponseBoundary::Action, 2..4);
        assert_eq!(writer.deltas, [ResponseDelta::Boundary(ResponseBoundary::Action)]);
        let (alignment, _) = writer.origins.unwrap().finish(5).unwrap();
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![2..4]));
    }

    #[test]
    fn test_response_writer_end_response() {
        let mut writer = ResponseWriter::new();
        writer.end_response();
        assert_eq!(writer.deltas, [ResponseDelta::End(ResponseEnd::Stop)]);
    }

    #[test]
    #[should_panic(expected = "the last part should end before the response ends")]
    fn test_response_writer_end_response_open() {
        let mut writer = ResponseWriter::new();
        writer.start_part(ResponsePartKind::Text, 0);
        writer.end_response();
    }

    #[test]
    #[should_panic(expected = "a response should end only once")]
    fn test_response_writer_end_response_ended() {
        let mut writer = ResponseWriter::new();
        writer.end_response();
        writer.end_response();
    }

    #[test]
    fn test_response_writer_end() {
        let mut writer = ResponseWriter::new();
        writer.start_part(ResponsePartKind::ToolCall, 0);
        let reason = ResponseEnd::Interrupted { tool_name: Some("partial".to_string()) };
        writer.end(reason.clone());
        assert_eq!(writer.deltas, [ResponseDelta::PartStart(ResponsePartKind::ToolCall), ResponseDelta::End(reason)]);
    }

    #[test]
    fn test_response_writer_ignore_rest() {
        // The parser discards the remainder of this chunk and all subsequent chunks.
        let format = BodyFormat { terminators: ["<end><next>", "<end>"], in_body: false };
        let tokenizer = TestTokenizer::new(&format.terminators);
        let parser = ResponseParser::new(&tokenizer, format, &[]).unwrap();
        let mut annotations = None;
        let mut parser = parser.with_argument_annotations(&mut annotations);
        let response = tokens(&tokenizer, "name:é<end>ignored");
        assert_eq!(final_message(&parser.process(&response).unwrap()), Message::text(Role::Assistant, "é"));
        assert_eq!(parser.finish(&response), Ok(vec![]));
        assert_eq!(annotations.unwrap().extent(), "name:é<end>".len());

        // Text input already has a byte position for every character, even those the format ignores.
        let format = BodyFormat { terminators: ["<end><next>", "<end>"], in_body: false };
        let mut annotations = None;
        let mut parser = ResponseTextParser::new(format).with_argument_annotations(&mut annotations);
        parser.process("name:é<end>ignored").unwrap();
        assert_eq!(parser.finish("more"), Ok(vec![]));
        assert_eq!(annotations.unwrap().extent(), "name:é<end>ignoredmore".len());
    }

    #[test]
    fn test_response_writer_consume_prefix() {
        // The colon and the end of the body occur in the same piece under the initial grammar.
        let terminator = String::from("<end>");
        let handoff = format!("{terminator}<next>");
        let format = BodyFormat { terminators: [&handoff, &terminator], in_body: false };
        let mut parser = ResponseTextParser::new(format);
        assert_eq!(
            parser.process("name:é<end>"),
            Ok(vec![ResponseDelta::PartStart(ResponsePartKind::Text), ResponseDelta::Text("é".to_string())]),
        );
        assert_eq!(
            parser.process("<next>ignored"),
            Ok(vec![ResponseDelta::PartEnd, ResponseDelta::End(ResponseEnd::Handoff)]),
        );
        assert_eq!(parser.finish("ignored"), Ok(vec![]));

        let format = BodyFormat { terminators: [&handoff, &terminator], in_body: false };
        let parser = ResponseTextParser::new(format);
        assert_eq!(
            parser.then(MessageBuilder::new()).finish("name:é<end>").unwrap(),
            Some(Message::text(Role::Assistant, "é"))
        );
    }

    #[test]
    fn test_response_writer_consume_prefix_errors() {
        /// Requests a prefix that is empty, ends inside a character or exceeds the piece.
        struct InvalidPrefix(usize);

        impl ResponseFormat for InvalidPrefix {
            fn markers(&self) -> &[&str] {
                &[]
            }

            fn process(
                &mut self,
                _: ResponsePiece<'_>,
                _: Range<usize>,
                writer: &mut ResponseWriter,
            ) -> Result<(), RendererError> {
                writer.consume_prefix(self.0);
                Ok(())
            }

            fn finish(&mut self, _: usize, _: &mut ResponseWriter) -> Result<(), RendererError> {
                Ok(())
            }
        }

        for length in [0, 1, 3] {
            let mut parser = ResponseTextParser::new(InvalidPrefix(length));
            assert!(matches!(
                parser.process("é"),
                Err(RendererError::MalformedResponse { message }) if message == "invalid piece length at position 0",
            ));
        }
    }

    #[test]
    fn test_response_parser_new() {
        // The two bytes of `é` are separate tokens, and the prompt ends between them.
        let tokenizer = tokenizer();
        let response = tokens(&tokenizer, "[THINK]A[/THINK]Bé</s>");
        let format = Mistral5ResponseFormat::default();
        let mut parser = ResponseParser::new(&tokenizer, format.clone(), &response[..5]).unwrap();
        let mut builder = parser.message_builder().unwrap();
        let deltas = parser.process(&response[5..6]).unwrap();
        assert_eq!(deltas, [ResponseDelta::Text("é".to_string())]);
        assert_eq!(builder.process(&deltas), Ok(None));
        let message = Message::new(Role::Assistant).with_reasoning("A").with_text("Bé");
        assert_eq!(builder.finish(&parser.finish(&response[6..]).unwrap()), Ok(Some(message.clone())));

        // The regions cover only the new tokens.
        let parser = ResponseParser::new(&tokenizer, format.clone(), &response[..5]).unwrap();
        let (parsed, regions) = parser.parse(&response[5..]).unwrap();
        assert_eq!(parsed, message);
        assert_eq!(regions.extent(), 2);
        assert_eq!(regions.entries(), &[(0..1, Region::Part { message: 0, part: 1 })]);

        assert!(matches!(
            ResponseParser::new(&tokenizer, format.clone(), &tokens(&tokenizer, "A[ARGS]")),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected control token at position 1",
        ));
        assert!(matches!(
            ResponseParser::new(&tokenizer, format, &tokens(&tokenizer, "A</s>")),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected stop token at position 1",
        ));
    }

    #[test]
    fn test_response_parser_with_argument_annotations() {
        let tokenizer = TestTokenizer::new(&[
            "<tool_call>",
            "</tool_call>",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
        ]);
        let arguments = "<arg_key>code</arg_key><arg_value> 001 </arg_value>";
        let response = format!("<tool_call>f{arguments}</tool_call><tool_call>g</tool_call><tool_call>h");
        let parser = ResponseParser::new(&tokenizer, Glm5_2ResponseFormat::default(), &[]).unwrap();
        let mut annotations = None;
        let mut stream = parser.with_argument_annotations(&mut annotations).then(MessageBuilder::new());
        for token in tokens(&tokenizer, &response) {
            assert_eq!(stream.process(&[token]), Ok(None));
        }
        assert_eq!(stream.finish(&[]).unwrap().unwrap().parts().len(), 2);

        let annotations = annotations.unwrap();
        let start = "<tool_call>f".len();
        let point = response.find("</tool_call><tool_call>h").unwrap();
        let empty = (point..point, ToolCallArguments::new(1, ArgumentSyntax::Native));
        assert_eq!(annotations.extent(), response.len());
        assert_eq!(
            annotations.entries(),
            &[(start..start + arguments.len(), ToolCallArguments::new(0, ArgumentSyntax::Native)), empty.clone()],
        );
        assert_eq!(annotations.points_at(point).unwrap().collect::<Vec<_>>(), [&empty]);
    }

    #[test]
    fn test_response_parser_with_argument_annotations_inside_token() {
        // The entire envelope is one ordinary token. Its token range cannot isolate the argument object.
        let tokenizer = HuggingFaceTokenizer::from_json(
            r#"{
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
                "decoder": {"type": "ByteLevel"},
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "<|content_invoke_tool_json|>": 0,
                        "{\"name\":\"f\",\"args\":{}}": 1,
                        "<|end_message|>": 2
                    },
                    "merges": []
                }
            }"#,
        )
        .unwrap();
        let parser = ResponseParser::new(&tokenizer, Inkling2ResponseFormat::default(), &[]).unwrap();
        let mut annotations = None;
        parser.with_argument_annotations(&mut annotations).finish(&[0, 1, 2]).unwrap();
        let start = r#"<|content_invoke_tool_json|>{"name":"f","args":"#.len();
        assert_eq!(
            annotations.unwrap().entries(),
            &[(start..start + 2, ToolCallArguments::new(0, ArgumentSyntax::Json))]
        );
    }

    #[test]
    fn test_response_parser_with_argument_annotations_continuation() {
        // The first call opens in the prompt. Only the second call contributes an entry, at its full message index.
        let tokenizer = tokenizer();
        let prefix = "é[TOOL_CALLS]f";
        let sample = "[ARGS]{}[TOOL_CALLS]g[ARGS]";
        let parser =
            ResponseParser::new(&tokenizer, Mistral5ResponseFormat::default(), &tokens(&tokenizer, prefix)).unwrap();
        let builder = parser.message_builder().unwrap();
        let mut annotations = None;
        let mut stream = parser.with_argument_annotations(&mut annotations).then(builder);
        assert_eq!(stream.process(&tokens(&tokenizer, sample)), Ok(None));
        let message = stream.finish(&tokens(&tokenizer, "{}</s>")).unwrap().unwrap();
        assert_eq!(message.parts().len(), 3);

        let start = prefix.len() + sample.len();
        let annotations = annotations.unwrap();
        assert_eq!(annotations.extent(), start + "{}</s>".len());
        assert_eq!(annotations.entries(), &[(start..start + 2, ToolCallArguments::new(2, ArgumentSyntax::Json))]);
    }

    #[test]
    fn test_response_parser_with_argument_annotations_error() {
        let tokenizer = TestTokenizer::new(&["[TOOL_CALLS]", "[ARGS]", "[THINK]"]);
        let parser = ResponseParser::new(&tokenizer, Mistral5ResponseFormat::default(), &[]).unwrap();
        let mut annotations = None;
        let mut stream = parser.with_argument_annotations(&mut annotations);
        assert!(stream.process(&tokens(&tokenizer, "[TOOL_CALLS]f[ARGS]{}[THINK]")).is_err());
        assert!(!stream.process(&[]).unwrap().is_empty());
        stream.finish(&[]).unwrap();
        assert_eq!(annotations, None);
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_response_parser_with_alignment() {
        // Both bytes of a character contribute to its text delta, even if the first push returns nothing.
        let tokenizer = tokenizer();
        let response = tokens(&tokenizer, "é</s>");
        let mut origins = None;
        let mut stream = parser(&tokenizer).with_alignment(&mut origins);
        assert_eq!(stream.process(&response[..1]), Ok(vec![]));
        assert_eq!(stream.process(&[]), Ok(vec![]));
        assert_eq!(
            stream.process(&response[1..2]),
            Ok(vec![ResponseDelta::PartStart(ResponsePartKind::Text), ResponseDelta::Text("é".to_string())]),
        );
        assert_eq!(
            stream.finish(&response[2..]),
            Ok(vec![ResponseDelta::PartEnd, ResponseDelta::End(ResponseEnd::Stop)]),
        );

        let origins = origins.unwrap();
        assert_eq!(origins.source_extent(), 3);
        assert_eq!(origins.target_extent(), 4);
        assert_eq!(origins.has_generated_part(0), Ok(true));
        assert_eq!(origins.sources(&[0..1]), Ok(vec![]));
        assert_eq!(origins.sources(&[1..2]), Ok(vec![0..2]));
        assert_eq!(origins.targets(&[0..1], Projection::Overlapping), Ok(vec![1..2]));
        assert_eq!(origins.targets(&[0..1], Projection::Contained), Ok(vec![]));
        assert_eq!(origins.target_boundaries(1), Ok(vec![]));

        // One stop token closes both the text and the response.
        assert_eq!(origins.targets(&[2..3], Projection::Contained), Ok(vec![2..4]));
        assert_eq!(origins.source_boundaries(3), Ok(vec![]));
        assert_eq!(origins.target_boundaries(3), Ok(vec![4]));
        assert_eq!(origins.source_boundaries(4), Ok(vec![3]));
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_response_parser_with_alignment_continuation() {
        // The collector sees the open call from the prompt. Only the last three letters of the name come from sampling.
        let tokenizer = TestTokenizer::new(&["<tool_call>", "</tool_call>", "<|user|>"]);
        let response = tokens(&tokenizer, "<tool_call>query</tool_call><|user|>");
        let parser = ResponseParser::new(&tokenizer, Glm5_2ResponseFormat::default(), &response[..3]).unwrap();
        let builder = parser.message_builder().unwrap();
        let mut origins = None;
        let mut stream = parser.with_alignment(&mut origins).then(builder);
        assert_eq!(stream.process(&response[3..6]), Ok(None));
        let call = ToolCall::new("query", JsonValue::Object(vec![])).unwrap();
        let message = Message::new(Role::Assistant).with_tool_call(call);
        assert_eq!(stream.finish(&response[6..]), Ok(Some(message)));
        let origins = origins.unwrap();
        assert_eq!(origins.source_extent(), 5);
        assert_eq!(origins.target_extent(), 3);
        assert_eq!(origins.sources(&[0..1]), Ok(vec![0..3]));
        assert_eq!(origins.has_generated_part(0), Ok(true));
        assert_eq!(origins.targets(&[0..3], Projection::Contained), Ok(vec![]));
        assert_eq!(origins.targets(&[0..3], Projection::Overlapping), Ok(vec![0..1]));
        assert_eq!(origins.sources(&[1..2]), Ok(vec![3..4]));
        assert_eq!(origins.has_generated_part(1), Ok(false));
        assert_eq!(origins.sources(&[2..3]), Ok(vec![4..5]));

        // The first sampled marker can also commit a name entirely contained in the prompt.
        let parser = ResponseParser::new(&tokenizer, Glm5_2ResponseFormat::default(), &response[..6]).unwrap();
        let mut origins = None;
        let deltas = parser.with_alignment(&mut origins).finish(&response[6..]).unwrap();
        assert_eq!(deltas[0], ResponseDelta::ToolCall(ToolCallDelta::Name("query".to_string())));
        let origins = origins.unwrap();
        assert_eq!(origins.sources(&[0..1]), Ok(vec![]));
        assert_eq!(origins.has_generated_part(0), Ok(true));

        // With no sample at all, even the recovered name has no source in the sampled domain.
        let parser = ResponseParser::new(&tokenizer, Glm5_2ResponseFormat::default(), &response[..3]).unwrap();
        let mut origins = None;
        let reason = ResponseEnd::Interrupted { tool_name: Some("qu".to_string()) };
        assert_eq!(parser.with_alignment(&mut origins).finish(&[]), Ok(vec![ResponseDelta::End(reason)]));
        let origins = origins.unwrap();
        assert_eq!(origins.source_extent(), 0);
        assert_eq!(origins.has_generated_part(0), Ok(true));
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_response_parser_with_alignment_conservative_decoder() {
        // TestTokenizer aligns each decoded byte with the whole run, including tokens in later chunks.
        let tokenizer = tokenizer();
        let mut origins = None;
        let mut stream = parser(&tokenizer).with_alignment(&mut origins);
        stream.process(&tokens(&tokenizer, "a")).unwrap();
        stream.process(&tokens(&tokenizer, "b")).unwrap();
        assert_eq!(
            stream.finish(&[]),
            Ok(vec![ResponseDelta::PartEnd, ResponseDelta::End(ResponseEnd::Interrupted { tool_name: None })]),
        );
        let origins = origins.unwrap();
        assert_eq!(origins.sources(&[1..2]), Ok(vec![0..2]));
        assert_eq!(origins.sources(&[2..3]), Ok(vec![0..2]));
        assert_eq!(origins.target_boundaries(1), Ok(vec![]));
        assert_eq!(origins.has_generated_part(3), Ok(true));
        assert_eq!(origins.has_generated_part(4), Ok(true));
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_response_parser_with_content_alignment() {
        let tokenizer = tokenizer();
        let mut deltas = None;
        let mut content = None;
        let stream = parser(&tokenizer).with_content_alignment(&mut deltas, &mut content);
        stream.finish(&tokens(&tokenizer, "[THINK]Hi[/THINK]en: Go</s>")).unwrap();
        // The test tokenizer only knows which run produced the text.
        assert_eq!(deltas.unwrap().sources(&[4..5]), Ok(vec![4..10]));
        assert_eq!(content.unwrap().sources(&[6..8]), Ok(vec![4..10]));
    }

    #[test]
    fn test_response_parser_message_builder() {
        // The prompt contains the beginning of the thought. Only the new tokens reach the streaming processor.
        let tokenizer = tokenizer();
        let response = tokens(&tokenizer, "[THINK]AB[/THINK]C</s>");
        let parser = ResponseParser::new(&tokenizer, Mistral5ResponseFormat::default(), &response[..2]).unwrap();
        let builder = parser.message_builder().unwrap();
        let mut stream = parser.then(builder);
        assert_eq!(stream.process(&response[2..4]), Ok(None));
        let message = Message::new(Role::Assistant).with_reasoning("AB").with_text("C");
        assert_eq!(stream.process(&response[4..]), Ok(Some(message)));
        assert_eq!(stream.finish(&[]), Ok(None));
    }

    #[test]
    fn test_response_parser_parse() {
        // Text that spells a marker with several tokens is text.
        let tokenizer = tokenizer();
        let response = [
            tokenizer.encode("[THINK]", SpecialTokenEncoding::Literal).unwrap(),
            tokens(&tokenizer, "[THINK]A[/THINK]</s>"),
        ]
        .concat();
        let (message, regions) = parser(&tokenizer).parse(&response).unwrap();
        assert_eq!(message, Message::new(Role::Assistant).with_text("[THINK]").with_reasoning("A"));
        assert_eq!(
            regions.entries(),
            &[(0..7, Region::Part { message: 0, part: 0 }), (7..10, Region::Part { message: 0, part: 1 })],
        );

        // The stop token is optional, but the response must end where the format allows it.
        let (message, _) = parser(&tokenizer).parse(&tokens(&tokenizer, "A")).unwrap();
        assert_eq!(message, Message::text(Role::Assistant, "A"));
        assert!(matches!(
            parser(&tokenizer).parse(&tokens(&tokenizer, "[THINK]A")),
            Err(RendererError::MalformedResponse { message })
                if message == "the reasoning at position 0 ends without `[/THINK]`",
        ));
    }

    #[test]
    fn test_response_parser_parse_error_precedence() {
        /// Emits a call without a name and optionally rejects the response when the input ends.
        struct UnnamedCall {
            /// Whether the format also fails after the builder rejects the call.
            reject: bool,
        }

        impl ResponseFormat for UnnamedCall {
            fn markers(&self) -> &[&str] {
                &[]
            }

            fn process(
                &mut self,
                _: ResponsePiece<'_>,
                range: Range<usize>,
                writer: &mut ResponseWriter,
            ) -> Result<(), RendererError> {
                writer.start_part(ResponsePartKind::Text, range.start);
                writer.push_text("A");
                writer.end_part(range.end);
                writer.start_part(ResponsePartKind::ToolCall, range.end);
                writer.end_part(range.end);
                Ok(())
            }

            fn finish(&mut self, _: usize, _: &mut ResponseWriter) -> Result<(), RendererError> {
                if self.reject {
                    return Err(RendererError::MalformedResponse { message: "missing tool name".to_string() });
                }
                Ok(())
            }
        }

        let tokenizer = tokenizer();
        let response = tokens(&tokenizer, "A");
        let parser = ResponseParser::new(&tokenizer, UnnamedCall { reject: false }, &[]).unwrap();
        assert!(matches!(
            parser.parse(&response),
            Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 4",
        ));

        let parser = ResponseParser::new(&tokenizer, UnnamedCall { reject: true }, &[]).unwrap();
        assert!(matches!(
            parser.parse(&response),
            Err(RendererError::MalformedResponse { message }) if message == "missing tool name",
        ));
    }

    #[test]
    fn test_response_parser_process() {
        let tokenizer = tokenizer();
        let mut parser = parser(&tokenizer);
        let kind = ResponsePartKind::Text;
        assert_eq!(parser.process(&[]), Ok(vec![]));
        let deltas = parser.process(&tokens(&tokenizer, "A"));
        assert_eq!(deltas, Ok(vec![ResponseDelta::PartStart(kind), ResponseDelta::Text("A".to_string())]));
        let deltas = parser.process(&tokens(&tokenizer, "B</s>"));
        assert_eq!(
            deltas,
            Ok(vec![
                ResponseDelta::Text("B".to_string()),
                ResponseDelta::PartEnd,
                ResponseDelta::End(ResponseEnd::Stop)
            ]),
        );
        assert_eq!(parser.process(&[]), Ok(vec![]));
        assert!(matches!(
            parser.process(&tokens(&tokenizer, "C")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token at position 3 after the stop token",
        ));
    }

    #[test]
    fn test_response_parser_process_error() {
        let tokenizer = tokenizer();
        let mut parser = parser(&tokenizer);
        assert!(matches!(
            parser.process(&tokens(&tokenizer, "A</s>B")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token at position 2 after the stop token",
        ));
        assert_eq!(final_message(&parser.process(&[]).unwrap()), Message::text(Role::Assistant, "A"));
        assert_eq!(parser.process(&[]), Ok(vec![]));
    }

    #[test]
    fn test_response_parser_process_after_text_stop() {
        // A format can end at punctuation even if the driver already found another marker later in the chunk.
        struct Stop;

        impl ResponseFormat for Stop {
            fn markers(&self) -> &[&str] {
                &["</s>"]
            }

            fn process(
                &mut self,
                piece: ResponsePiece<'_>,
                _: Range<usize>,
                writer: &mut ResponseWriter,
            ) -> Result<(), RendererError> {
                assert!(matches!(piece, ResponsePiece::Text(_)));
                writer.consume_prefix(1);
                writer.end_response();
                Ok(())
            }

            fn finish(&mut self, _: usize, _: &mut ResponseWriter) -> Result<(), RendererError> {
                Ok(())
            }
        }

        let tokenizer = tokenizer();
        for response in [".next", ".</s>"] {
            let mut parser = ResponseParser::new(&tokenizer, Stop, &[]).unwrap();
            assert!(matches!(
                parser.process(&tokens(&tokenizer, response)),
                Err(RendererError::MalformedResponse { .. }),
            ));
            assert_eq!(parser.process(&[]), Ok(vec![ResponseDelta::End(ResponseEnd::Stop)]));
        }
    }

    #[test]
    fn test_response_parser_process_ordinary_markers() {
        /// [`ResponseFormat`] with text up to `</s>`, in which `[THINK]` is a marker only at the start.
        #[derive(Clone, Default)]
        struct TestFormat {
            /// Whether the response has text.
            has_text: bool,
        }

        impl ResponseFormat for TestFormat {
            fn markers(&self) -> &[&str] {
                if self.has_text { &["</s>"] } else { &["[THINK]", "</s>"] }
            }

            fn process(
                &mut self,
                piece: ResponsePiece<'_>,
                range: Range<usize>,
                writer: &mut ResponseWriter,
            ) -> Result<(), RendererError> {
                match piece {
                    ResponsePiece::Marker("</s>") => {
                        self.finish(range.start, writer)?;
                        writer.end_response();
                    }
                    ResponsePiece::Marker(_) => {}
                    ResponsePiece::Text(text) => {
                        if !self.has_text {
                            writer.start_part(ResponsePartKind::Text, range.start);
                        }
                        writer.push_text(text);
                        self.has_text = true;
                    }
                }
                Ok(())
            }

            fn finish(&mut self, position: usize, writer: &mut ResponseWriter) -> Result<(), RendererError> {
                writer.end_part(position);
                Ok(())
            }
        }

        // `[THINK]` is one token, but not a special one. It is a marker if the format looks for it, and its characters
        // as separate tokens are always text.
        let tokenizer = HuggingFaceTokenizer::from_json(
            r#"{
            "added_tokens": [
                {"id": 8, "content": "[THINK]", "special": false},
                {"id": 9, "content": "[/THINK]", "special": false},
                {"id": 10, "content": "</s>", "special": true}
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {"[": 0, "T": 1, "H": 2, "I": 3, "N": 4, "K": 5, "]": 6, "A": 7},
                "merges": []
            }
        }"#,
        )
        .unwrap();
        let parser = ResponseParser::new(&tokenizer, Mistral5ResponseFormat::default(), &[]).unwrap();
        let message = Message::new(Role::Assistant).with_text("[THINK]").with_reasoning("A");
        assert_eq!(final_message(&parser.finish(&[0, 1, 2, 3, 4, 5, 6, 8, 7, 9, 10]).unwrap()), message);

        // The text `A` removes the marker, whether or not the marker is in the same chunk.
        let message = Message::text(Role::Assistant, "A[THINK]");
        for chunk_length in 1..=4 {
            let parser = ResponseParser::new(&tokenizer, TestFormat::default(), &[]).unwrap();
            let deltas = parse_chunks(parser, &[8, 7, 8, 10].chunks(chunk_length).collect::<Vec<_>>()).unwrap();
            assert_eq!(final_message(&deltas), message);
        }
        let parser = ResponseTextParser::new(TestFormat::default());
        assert_eq!(final_message(&parser.finish("[THINK]A[THINK]</s>").unwrap()), message);
    }

    #[test]
    fn test_response_parser_finish() {
        // The message keeps the text of an open part, including a character that is incomplete.
        let tokenizer = tokenizer();
        let deltas = parser(&tokenizer).finish(&tokens(&tokenizer, "[THINK]Aé")[..3]).unwrap();
        let message = Message::new(Role::Assistant).with_reasoning("A\u{fffd}").with_is_complete(false);
        assert_eq!(final_message(&deltas), message);

        // A tool call needs all of its arguments, but not a stop token.
        let response = tokens(&tokenizer, "A[TOOL_CALLS]f[ARGS]{}");
        let message = Message::text(Role::Assistant, "A").with_is_complete(false);
        assert_eq!(final_message(&parser(&tokenizer).finish(&response[..5]).unwrap()), message);
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        assert_eq!(final_message(&parser(&tokenizer).finish(&response).unwrap()), message.with_tool_call(call));

        // A stop token already ended the response.
        let mut parser = parser(&tokenizer);
        parser.process(&tokens(&tokenizer, "A</s>")).unwrap();
        assert_eq!(parser.finish(&[]), Ok(vec![]));
    }

    #[test]
    fn test_response_parser_send() {
        fn assert_send(_: impl Send) {}
        assert_send(parser(&tokenizer()));
    }

    #[test]
    fn test_response_text_parser_with_argument_annotations() {
        let arguments = r#" { "z" : "\u0041", "x" : -1.234500e+12 }  "#;
        let response = format!("[TOOL_CALLS]f[ARGS]{arguments}</s>");
        let mut annotations = None;
        for split in 0..=response.len() {
            let parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
            let mut stream = parser.with_argument_annotations(&mut annotations);
            stream.process(&response[..split]).unwrap();
            stream.finish(&response[split..]).unwrap();
            let annotations = annotations.take().unwrap();
            let start = "[TOOL_CALLS]f[ARGS]".len();
            assert_eq!(annotations.extent(), response.len());
            assert_eq!(
                annotations.entries(),
                &[(start..start + arguments.len(), ToolCallArguments::new(0, ArgumentSyntax::Json))],
            );
        }
    }

    #[test]
    fn test_response_text_parser_with_argument_annotations_error() {
        let parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        let mut annotations = Some(Annotations::new(0, []).unwrap());
        let mut deltas = None;
        let mut content = None;
        let mut stream =
            parser.with_content_alignment(&mut deltas, &mut content).with_argument_annotations(&mut annotations);
        assert!(stream.process("[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]g[THINK]").is_err());
        assert!(!stream.process("").unwrap().is_empty());
        stream.finish("").unwrap();
        assert!(deltas.is_none());
        assert!(content.is_none());
        assert_eq!(annotations, None);
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_response_text_parser_with_alignment() {
        /// Position unit for a downstream consumer that combines each key and value into a single argument.
        struct Arguments;

        let mut builder = AlignmentBuilder::new();
        builder.add_shared(2..4, 0..1);
        let arguments = builder.build::<ResponseDeltas, Arguments>(6, 1).unwrap();

        let text = "<tool_call>query<arg_key>city</arg_key><arg_value>東京</arg_value></tool_call><|user|>";
        for split in (0..=text.len()).filter(|index| text.is_char_boundary(*index)) {
            let (first, last) = text.split_at(split);
            let mut plain = ResponseTextParser::new(Glm5_2ResponseFormat::default());
            let mut origins = None;
            let mut stream = plain.clone().with_alignment(&mut origins);
            assert_eq!(stream.process(first), plain.process(first));
            assert_eq!(stream.finish(last), plain.finish(last));

            // Each marker commits the preceding field but contributes no bytes to its value.
            let origins = origins.unwrap();
            assert_eq!(origins.source_extent(), text.len());
            assert_eq!(origins.target_extent(), 6);
            let ranges = [0..11, 11..16, 25..29, 50..56, 68..80, 80..88];
            for (delta, range) in ranges.into_iter().enumerate() {
                assert_eq!(origins.sources(&[delta..delta + 1]), Ok(vec![range]));
                assert_eq!(origins.has_generated_part(delta), Ok(false));
            }
            assert_eq!(origins.source_boundaries(2), Ok(vec![16, 25]));
            assert_eq!(origins.target_boundaries(50), Ok(vec![3]));
            assert_eq!(origins.target_boundaries(51), Ok(vec![]));
            assert_eq!(origins.targets(&[50..53], Projection::Contained), Ok(vec![]));
            assert_eq!(origins.targets(&[50..53], Projection::Overlapping), Ok(vec![3..4]));

            let joined = origins.then(&arguments).unwrap();
            assert_eq!(joined.sources(&[0..1]), Ok(vec![25..29, 50..56]));
            assert_eq!(joined.targets(&[25..29], Projection::Contained), Ok(vec![]));
            assert_eq!(joined.targets(&[25..29, 50..56], Projection::Contained), Ok(vec![0..1]));
        }
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_response_text_parser_with_alignment_delayed_newline() {
        let mut origins = None;
        let mut stream = ResponseTextParser::new(Gemma4ResponseFormat::default()).with_alignment(&mut origins);
        assert_eq!(
            stream.process("<|channel>thought\né\n"),
            Ok(vec![ResponseDelta::PartStart(ResponsePartKind::Reasoning), ResponseDelta::Text("é".to_string())]),
        );
        assert_eq!(stream.process(""), Ok(vec![]));
        assert_eq!(
            stream.process("B\n"),
            Ok(vec![ResponseDelta::Text("\n".to_string()), ResponseDelta::Text("B".to_string())]),
        );
        stream.finish("<channel|><turn|>").unwrap();

        // The first newline belongs to the earlier chunk. The second belongs to the template.
        let origins = origins.unwrap();
        assert_eq!(origins.sources(&[1..2]), Ok(vec![18..20]));
        assert_eq!(origins.sources(&[2..3]), Ok(vec![20..21]));
        assert_eq!(origins.sources(&[3..4]), Ok(vec![21..22]));
        assert_eq!(origins.targets(&[22..23], Projection::Overlapping), Ok(vec![]));
        assert_eq!(origins.sources(&[4..5]), Ok(vec![23..33]));
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_response_text_parser_with_alignment_interruption() {
        let mut origins = None;
        let mut stream = ResponseTextParser::new(Glm5_2ResponseFormat::default()).with_alignment(&mut origins);
        stream.process("<tool_call>qu").unwrap();
        assert_eq!(stream.process("ery<arg_"), Ok(vec![]));
        let reason = ResponseEnd::Interrupted { tool_name: Some("query".to_string()) };
        assert_eq!(stream.finish(""), Ok(vec![ResponseDelta::End(reason)]));
        let origins = origins.unwrap();
        assert_eq!(origins.sources(&[1..2]), Ok(vec![11..16]));
        assert_eq!(origins.has_generated_part(1), Ok(true));
    }

    #[test]
    fn test_response_text_parser_with_alignment_publication() {
        let parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        let mut origins = None;
        let reason = ResponseEnd::Interrupted { tool_name: None };
        assert_eq!(parser.clone().with_alignment(&mut origins).finish(""), Ok(vec![ResponseDelta::End(reason)]));
        let empty = origins.as_ref().unwrap();
        assert_eq!(empty.source_extent(), 0);
        assert_eq!(empty.target_extent(), 1);
        assert_eq!(empty.has_generated_part(0), Ok(true));

        // Even a terminal delta does not publish a relation before a successful flush.
        {
            let mut stream = parser.clone().with_alignment(&mut origins);
            stream.process("a</s>").unwrap();
        }
        assert!(origins.is_none());

        let mut stream = parser.clone().with_alignment(&mut origins);
        assert!(matches!(
            stream.process("a</s>b"),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected text at position 5 after the stop token",
        ));
        assert_eq!(final_message(&stream.process("").unwrap()), Message::text(Role::Assistant, "a"));
        assert_eq!(stream.finish(""), Ok(vec![]));
        assert!(origins.is_none());

        assert!(matches!(
            parser.with_alignment(&mut origins).finish("a</s>b"),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected text at position 5 after the stop token",
        ));
        assert!(origins.is_none());
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_response_text_parser_with_content_alignment() {
        let mut deltas = None;
        let mut content = None;
        let parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        let stream = parser.with_content_alignment(&mut deltas, &mut content);
        let output = stream.finish("[THINK]Hi[/THINK]en: Go</s>").unwrap();
        assert_eq!(output[4], ResponseDelta::Text("en: Go".to_string()));
        assert_eq!(deltas.unwrap().sources(&[4..5]), Ok(vec![17..23]));
        let content = content.unwrap();
        assert_eq!(content.target_extent(), 8);
        assert_eq!(content.sources(&[6..8]), Ok(vec![21..23]));
        assert_eq!(content.target_boundaries(21), Ok(vec![6]));
    }

    #[test]
    fn test_response_text_parser_process_with() {
        let mut parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        let mut builder = MessageBuilder::new();
        assert_eq!(parser.process_with("Hi</", |deltas| builder.process(deltas)), Ok(Ok(None)));
        assert_eq!(parser.process_with("", <[_]>::len), Ok(0));
        assert!(parser.process_with("s>extra", |_| panic!("failed chunk")).is_err());

        let message = parser.process_with("", |deltas| builder.process(deltas)).unwrap().unwrap();
        assert_eq!(message, Some(Message::text(Role::Assistant, "Hi")));
        assert_eq!(parser.finish(""), Ok(vec![]));
    }

    #[test]
    fn test_response_text_parser_process() {
        let mut parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        let kind = ResponsePartKind::Text;
        let deltas = parser.process("A [T");
        assert_eq!(deltas, Ok(vec![ResponseDelta::PartStart(kind), ResponseDelta::Text("A ".to_string())]));
        assert_eq!(parser.process("H"), Ok(vec![]));
        assert_eq!(parser.process("E"), Ok(vec![ResponseDelta::Text("[THE".to_string())]));
        assert_eq!(parser.process("</s>"), Ok(vec![ResponseDelta::PartEnd, ResponseDelta::End(ResponseEnd::Stop)]));
        assert!(matches!(
            parser.process("B"),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected text at position 10 after the stop token",
        ));

        // The deltas before an error are still available, no matter how much text follows it.
        let mut parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        assert!(matches!(
            parser.process("A</s>B</s>C"),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected text at position 5 after the stop token",
        ));
        assert_eq!(final_message(&parser.process("").unwrap()), Message::text(Role::Assistant, "A"));
    }

    #[test]
    fn test_response_text_parser_process_split_markers() {
        let mut parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        assert_eq!(parser.process("é[TH"), Ok(vec![PartStart(ResponsePartKind::Text), Text("é".to_string())]));

        // The same chunk resolves the first marker and leaves the next one pending.
        assert_eq!(
            parser.process("INK]東京[/TH"),
            Ok(vec![PartEnd, PartStart(ResponsePartKind::Reasoning), Text("東京".to_string())]),
        );
        assert_eq!(parser.process("INK]"), Ok(vec![PartEnd]));
        assert_eq!(parser.process("λ</"), Ok(vec![PartStart(ResponsePartKind::Text), Text("λ".to_string())]));
        assert_eq!(parser.finish("s>"), Ok(vec![PartEnd, End(ResponseEnd::Stop)]));
    }

    #[test]
    fn test_response_text_parser_process_continuation() {
        // Prime both stages before joining them. A partial marker yields an empty input for the collector.
        let mut parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        let mut builder = MessageBuilder::new();
        assert_eq!(builder.process(&parser.process("A").unwrap()), Ok(None));
        let mut stream = parser.then(builder);
        assert_eq!(stream.process("[TH"), Ok(None));
        assert_eq!(stream.process("INK]B[/THINK]"), Ok(None));
        let message = Message::text(Role::Assistant, "A").with_reasoning("B");
        assert_eq!(stream.finish("C</s>"), Ok(Some(message.with_text("C"))));
    }

    #[test]
    fn test_response_text_parser_finish() {
        // The start of a marker is text if the response stops there.
        let parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        let message = Message::text(Role::Assistant, "A [TH").with_is_complete(false);
        assert_eq!(final_message(&parser.finish("A [TH").unwrap()), message);

        // After a stop token, it is malformed like any other text.
        assert!(matches!(
            ResponseTextParser::new(Mistral5ResponseFormat::default()).finish("A</s>["),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected text at position 5 after the stop token",
        ));
    }

    #[test]
    fn test_response_text_parser_send() {
        fn assert_send(_: impl Send) {}
        assert_send(ResponseTextParser::new(Mistral5ResponseFormat::default()));
    }

    #[test]
    fn test_tracked_response_parser_with_argument_annotations() {
        let prefix = "[TOOL_CALLS]f[ARGS]";
        let input = format!("{prefix}{{}}[TOOL_CALLS]g");
        let mut alignment = None;
        let mut previous = Some(Annotations::new(0, []).unwrap());
        let mut arguments = None;
        let parser = ResponseTextParser::new(Mistral5ResponseFormat::default())
            .with_alignment(&mut alignment)
            .with_argument_annotations(&mut previous)
            .with_argument_annotations(&mut arguments);

        // The second call is interrupted. The first still has an annotation and all deltas have origins.
        let deltas = parser.finish(&input).unwrap();
        assert_eq!(previous, None);
        assert_eq!(alignment.unwrap().target_extent(), deltas.len());
        let range = prefix.len()..prefix.len() + 2;
        assert_eq!(arguments.unwrap().entries(), &[(range, ToolCallArguments::new(0, ArgumentSyntax::Json))]);
    }

    #[test]
    fn test_tracked_response_parser_with_alignment() {
        // Replacing only the delta alignment preserves both other destinations.
        let mut previous = Some(AlignmentBuilder::new().build(0, 0).unwrap());
        let mut alignment = None;
        let mut content = None;
        let mut arguments = None;
        let parser = ResponseTextParser::new(Mistral5ResponseFormat::default())
            .with_content_alignment(&mut previous, &mut content)
            .with_argument_annotations(&mut arguments)
            .with_alignment(&mut alignment);
        let input = r#"[TOOL_CALLS]f[ARGS]{"x":"é"}</s>"#;
        let deltas = parser.finish(input).unwrap();
        assert!(previous.is_none());
        assert_eq!(alignment.unwrap().target_extent(), deltas.len());
        assert_eq!(content.unwrap().target_extent(), "é".len());
        assert_eq!(arguments.unwrap().extent(), input.len());
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_tracked_response_parser_with_content_alignment() {
        // A character spans the prompt boundary. Its sampled byte has a token origin and its first byte is generated.
        let tokenizer = tokenizer();
        let prefix = "é[TOOL_CALLS]f[ARGS]";
        let input = tokens(&tokenizer, &format!("{prefix}{{}}</s>"));
        let parser = ResponseParser::new(&tokenizer, Mistral5ResponseFormat::default(), &input[..1]).unwrap();
        let builder = parser.message_builder().unwrap();
        let mut alignment = None;
        let mut content = None;
        let mut arguments = None;
        let mut stream = parser
            .with_argument_annotations(&mut arguments)
            .with_content_alignment(&mut alignment, &mut content)
            .then(builder);
        assert_eq!(stream.process(&[]), Ok(None));
        let message = stream.finish(&input[1..]).unwrap().unwrap();
        assert_eq!(message.parts().len(), 2);

        assert_eq!(alignment.unwrap().source_extent(), input.len() - 1);
        let content = content.unwrap();
        assert_eq!(content.sources(&[0..2]), Ok(vec![0..1]));
        assert_eq!(content.has_generated_part(0), Ok(true));
        let range = prefix.len()..prefix.len() + 2;
        assert_eq!(arguments.unwrap().entries(), &[(range, ToolCallArguments::new(1, ArgumentSyntax::Json))]);
    }

    #[test]
    fn test_tracked_response_parser_late_configuration() {
        let mut alignment = None;
        let mut arguments = None;
        let mut parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        assert!(matches!(
            parser.process_with("[ARGS]", |_| ()),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected control token at position 0",
        ));
        parser.with_alignment(&mut alignment).finish("").unwrap();
        assert!(alignment.is_none());

        let tokenizer = tokenizer();
        let mut parser = ResponseParser::new(&tokenizer, Mistral5ResponseFormat::default(), &[])
            .unwrap()
            .with_argument_annotations(&mut arguments);
        assert_eq!(parser.process(&[]), Ok(vec![]));
        let mut tokens = None;
        parser.with_alignment(&mut tokens).finish(&[]).unwrap();
        assert!(tokens.is_none());
        assert_eq!(arguments, None);
    }

    #[test]
    fn test_message_builder_new() {
        fn assert_send(_: impl Send) {}
        assert_send(MessageBuilder::new());
        assert!(MessageBuilder::new().parts().is_empty());
    }

    #[test]
    fn test_message_builder_parts() {
        let mut builder = MessageBuilder::new();
        let reasoning = [PartStart(ResponsePartKind::Reasoning), Text("Check".to_string()), PartEnd];
        assert_eq!(builder.process(&reasoning), Ok(None));
        assert_eq!(builder.process(&[PartStart(ResponsePartKind::Commentary)]), Ok(None));
        assert_eq!(builder.parts(), &[MessagePart::Reasoning("Check".to_string())]);

        let message = Message::new(Role::Assistant).with_reasoning("Check").with_commentary("");
        assert_eq!(builder.process(&[PartEnd, End(ResponseEnd::Stop)]), Ok(Some(message)));
        assert!(builder.parts().is_empty());
    }

    #[test]
    fn test_message_builder_process() {
        let mut builder = MessageBuilder::new();
        assert_eq!(builder.process(&[PartStart(ResponsePartKind::Text), Text("Hel".to_string())]), Ok(None));
        assert_eq!(builder.process(&[]), Ok(None));

        let message = Message::text(Role::Assistant, "Hello");
        assert_eq!(builder.process(&[Text("lo".to_string()), PartEnd, End(ResponseEnd::Stop)]), Ok(Some(message)));
        assert_eq!(builder.finish(&[]), Ok(None));
    }

    #[test]
    fn test_message_builder_process_tool_call() {
        let deltas = [
            PartStart(ResponsePartKind::ToolCall),
            CallDelta(Argument("x".to_string())),
            CallDelta(Value(ValueDelta::Null)),
            CallDelta(Argument("y".to_string())),
            CallDelta(Value(ValueDelta::ArrayStart)),
            CallDelta(Value(ValueDelta::Boolean(true))),
            CallDelta(Value(ValueDelta::ObjectStart)),
            CallDelta(Value(ValueDelta::Key("k".to_string()))),
            CallDelta(Value(ValueDelta::Number("-1".to_string()))),
            CallDelta(Value(ValueDelta::Key("k".to_string()))),
            CallDelta(Value(ValueDelta::StringStart)),
            CallDelta(Value(ValueDelta::StringContent("a".to_string()))),
            CallDelta(Value(ValueDelta::StringContent("b".to_string()))),
            CallDelta(Value(ValueDelta::StringEnd)),
            CallDelta(Value(ValueDelta::ObjectEnd)),
            CallDelta(Value(ValueDelta::ArrayEnd)),
            CallDelta(Argument("x".to_string())),
            CallDelta(Value(ValueDelta::Number("3e2".to_string()))),
            CallDelta(Name("f".to_string())),
            CallDelta(Id("id".to_string())),
            PartEnd,
            End(ResponseEnd::Handoff),
        ];
        let arguments = JsonValue::parse(r#"{"x":300.0,"y":[true,{"k":"ab"}]}"#).unwrap();
        let call = ToolCall::new("f", arguments).unwrap().with_id("id");
        let message = Message::new(Role::Assistant).with_tool_call(call);
        for split in 0..deltas.len() {
            let mut builder = MessageBuilder::new();
            assert_eq!(builder.process(&deltas[..split]), Ok(None));
            assert_eq!(builder.finish(&deltas[split..]), Ok(Some(message.clone())));
        }
    }

    #[test]
    fn test_message_builder_process_literals() {
        let deltas = [
            PartStart(ResponsePartKind::ToolCall),
            CallDelta(Name("f".to_string())),
            CallDelta(Argument("a".to_string())),
            CallDelta(Value(ValueDelta::Literal("123".to_string()))),
            CallDelta(Argument("b".to_string())),
            CallDelta(Value(ValueDelta::Literal("001".to_string()))),
            PartEnd,
            End(ResponseEnd::Stop),
        ];
        let arguments = JsonValue::parse(r#"{"a":123,"b":"001"}"#).unwrap();
        let message = Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", arguments).unwrap());
        assert_eq!(MessageBuilder::new().finish(&deltas), Ok(Some(message)));
    }

    #[test]
    fn test_message_builder_process_invalid_order() {
        let mut builder = MessageBuilder::new();
        assert!(matches!(
            builder.process(&[Text("private".to_string())]),
            Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 0",
        ));

        let mut builder = MessageBuilder::new();
        assert_eq!(builder.process(&[PartStart(ResponsePartKind::Text)]), Ok(None));
        assert!(matches!(
            builder.process(&[End(ResponseEnd::Stop)]),
            Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 1",
        ));

        let mut builder = MessageBuilder::new();
        assert_eq!(builder.process(&[End(ResponseEnd::Stop)]), Ok(Some(Message::new(Role::Assistant))));
        assert!(matches!(
            builder.finish(&[End(ResponseEnd::Stop)]),
            Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 1",
        ));
    }

    #[test]
    fn test_message_builder_process_invalid_call() {
        let mut builder = MessageBuilder::new();
        assert_eq!(builder.process(&[PartStart(ResponsePartKind::ToolCall)]), Ok(None));
        assert!(matches!(
            builder.clone().process(&[PartEnd]),
            Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 1",
        ));

        assert_eq!(builder.process(&[CallDelta(Name("f".to_string()))]), Ok(None));
        assert!(matches!(
            builder.clone().process(&[CallDelta(Name("g".to_string()))]),
            Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 2",
        ));

        assert_eq!(builder.process(&[CallDelta(Argument("x".to_string()))]), Ok(None));
        for invalid in [
            PartEnd,
            CallDelta(Argument("y".to_string())),
            CallDelta(Value(ValueDelta::Number("private".to_string()))),
            CallDelta(Value(ValueDelta::Number("1e400".to_string()))),
            CallDelta(Value(ValueDelta::ObjectEnd)),
            CallDelta(Value(ValueDelta::StringContent("a".to_string()))),
        ] {
            assert!(matches!(
                builder.clone().process(&[invalid]),
                Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 3",
            ));
        }

        let mut string = builder.clone();
        assert_eq!(string.process(&[CallDelta(Value(ValueDelta::StringStart))]), Ok(None));
        assert!(matches!(
            string.process(&[CallDelta(Value(ValueDelta::Null))]),
            Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 4",
        ));

        assert_eq!(builder.process(&[CallDelta(Value(ValueDelta::ObjectStart))]), Ok(None));
        assert_eq!(builder.process(&[CallDelta(Value(ValueDelta::Key("k".to_string())))]), Ok(None));
        assert!(matches!(
            builder.process(&[CallDelta(Value(ValueDelta::ObjectEnd))]),
            Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 5",
        ));
    }

    #[test]
    fn test_message_builder_process_depth_limit() {
        let mut builder = MessageBuilder::new();
        let start = [PartStart(ResponsePartKind::ToolCall), CallDelta(Argument("x".to_string()))];
        assert_eq!(builder.process(&start), Ok(None));
        assert_eq!(builder.process(&vec![CallDelta(Value(ValueDelta::ArrayStart)); 128]), Ok(None));
        assert!(matches!(
            builder.process(&[CallDelta(Value(ValueDelta::ObjectStart))]),
            Err(RendererError::MalformedResponse { message }) if message == "invalid response delta at position 130",
        ));
    }

    #[test]
    fn test_message_builder_finish() {
        let mut builder = MessageBuilder::new();
        assert_eq!(builder.process(&[PartStart(ResponsePartKind::Text), Text("A".to_string())]), Ok(None));
        let message = Message::text(Role::Assistant, "A").with_is_complete(false);
        let end = End(ResponseEnd::Interrupted { tool_name: None });
        assert_eq!(builder.clone().finish(&[end]), Ok(Some(message.clone())));

        let deltas = [PartEnd, PartStart(ResponsePartKind::ToolCall)];
        assert_eq!(builder.process(&deltas), Ok(None));
        let end = End(ResponseEnd::Interrupted { tool_name: Some("part".to_string()) });
        assert_eq!(builder.finish(&[end]), Ok(Some(message)));
    }

    #[test]
    fn test_message_builder_finish_missing_end() {
        assert!(matches!(
            MessageBuilder::new().finish(&[PartStart(ResponsePartKind::Reasoning), PartEnd]),
            Err(RendererError::MalformedResponse { message })
                if message == "expected the end of the response at position 2",
        ));
    }

    #[test]
    fn test_marker_scanner_rest() {
        let mut scanner = MarkerScanner::default();
        assert_eq!(scanner.rest(), "");
        scanner.push("A<");
        assert_eq!(scanner.rest(), "A<");
        scanner.next(&["<b>"]);
        assert_eq!(scanner.rest(), "<");
    }

    #[test]
    fn test_marker_scanner_peek() {
        let mut scanner = MarkerScanner::default();
        assert_eq!(scanner.peek(&["<b>"]), None);
        scanner.push("<b>A<");
        assert_eq!(scanner.peek(&["<b>"]), Some(ResponsePiece::Marker("<b>")));
        assert_eq!(scanner.peek(&["</b>"]), Some(ResponsePiece::Text("<b>A")));
        assert_eq!(scanner.rest(), "<b>A<");
    }

    #[test]
    fn test_marker_scanner_push() {
        // A chunk continues the start of a marker, also if other text precedes that marker.
        let mut scanner = MarkerScanner::default();
        scanner.push("A<");
        scanner.push("b");
        assert_eq!(scanner.next(&["<b>"]), Some(ResponsePiece::Text("A")));
        assert_eq!(scanner.next(&["<b>"]), None);
        scanner.push(">B");
        assert_eq!(scanner.next(&["<b>"]), Some(ResponsePiece::Marker("<b>")));
        assert_eq!(scanner.rest(), "B");
    }

    #[test]
    fn test_marker_scanner_next() {
        let mut scanner = MarkerScanner::default();
        scanner.push("é</b><<b>A</");
        let markers = ["<b>", "</b>"];
        assert_eq!(scanner.next(&markers), Some(ResponsePiece::Text("é")));
        assert_eq!(scanner.next(&markers), Some(ResponsePiece::Marker("</b>")));
        assert_eq!(scanner.next(&markers), Some(ResponsePiece::Text("<")));
        assert_eq!(scanner.next(&markers), Some(ResponsePiece::Marker("<b>")));
        assert_eq!(scanner.next(&markers), Some(ResponsePiece::Text("A")));

        // The rest can start the second marker, but it is text for other markers.
        assert_eq!(scanner.next(&markers), None);
        assert_eq!(scanner.next(&["<b>"]), Some(ResponsePiece::Text("</")));
        assert_eq!(scanner.next(&["<b>"]), None);

        // The first marker that matches wins, so the scanner waits while a longer one is possible.
        scanner.push("<b>");
        assert_eq!(scanner.next(&["<b></b>", "<b>"]), None);
        scanner.push("A");
        assert_eq!(scanner.next(&["<b></b>", "<b>"]), Some(ResponsePiece::Marker("<b>")));
    }

    #[test]
    fn test_marker_scanner_skip() {
        let mut scanner = MarkerScanner::default();
        scanner.push("éA");
        scanner.skip("é".len());
        assert_eq!(scanner.rest(), "A");
        scanner.skip(1);
        assert_eq!(scanner.rest(), "");
    }

    #[test]
    #[should_panic(expected = "the skipped text should end between two characters of the rest")]
    fn test_marker_scanner_skip_character_boundary() {
        let mut scanner = MarkerScanner::default();
        scanner.push("é");
        scanner.skip(1);
    }

    #[test]
    fn test_token_origins_decode() {
        // The stream and the complete decoder must agree before assigning origins to the buffered text.
        let tokenizer = tokenizer();
        let mut origins = TokenOrigins::default();
        origins.marker("[THINK]");
        assert_eq!(origins.decode(&tokenizer, &tokens(&tokenizer, "A"), "B", false), Ok(()));
        assert!(matches!(
            origins.decode(&tokenizer, &[], "", true),
            Err(RendererError::MalformedResponse { message }) if message == "inconsistent decoding at token position 1",
        ));
    }
}
