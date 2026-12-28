//! Parse the response of a chat model while the model samples it, from tokens or from text.
//!
//! [`Renderer::response_parser`](crate::Renderer::response_parser) returns a [`ResponseParser`] for the response to a
//! prompt. It is a [`StreamingProcessor`] that takes the sampled tokens in chunks of any size and returns a
//! [`ResponseEvent`] for everything that they add to the message. Use it whenever you have the tokens. If you only have
//! their text (e.g., from a server that decodes them), use a [`ResponseTextParser`], which does the same for text. It
//! cannot distinguish a marker from an answer that spells the same characters.
//!
//! Both parsers split their input into [`ResponsePiece`]s, which are the markers of the format and the text between
//! them. The [`ResponseFormat`] of a model is a state machine that turns these pieces into events. This is how a
//! Mistral 5 response becomes a message:
//!
//! ```text
//! Tokens             Pieces                   Events
//! ─────────────────  ───────────────────────  ─────────────────────────────────────
//! [THINK]            Marker("[THINK]")        PartStart(Reasoning)
//! Add                Text("Add")              Delta(Reasoning, "Add")
//!  them              Text(" them")            Delta(Reasoning, " them")
//! [/THINK]           Marker("[/THINK]")       PartEnd(Reasoning("Add them"))
//! [TOOL_CALLS]       Marker("[TOOL_CALLS]")   PartStart(ToolCall)
//! add                Text("add")
//! [ARGS]             Marker("[ARGS]")         ToolName("add")
//! {"x":              Text("{\"x\":")          Delta(ToolCall, "{\"x\":")
//! 1}                 Text("1}")               Delta(ToolCall, "1}")
//! </s>               Marker("</s>")           PartEnd(ToolCall(add({"x": 1}))), End(message)
//! ```
//!
//! The chunks determine only how the text is divided into [`ResponseEvent::Delta`]s. Everything else is the same for
//! any chunks, including the message, which equals the result of [`ResponseParser::parse`] for a response with a stop
//! token.
//!
//! # Example
//!
//! This example speaks the answer of a Mistral 5 model as soon as each piece of it arrives:
//!
//! ```rust
//! use ryft_sequences::{
//!     Message, Mistral5ResponseFormat, ResponseEvent, ResponsePartKind, ResponseTextParser, Role, StreamingProcessor,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
//! let mut spoken = Vec::new();
//! let mut response = None;
//! for chunk in ["[THI", "NK]Greet.[/THINK]Hel", "lo [", "you]</s>"] {
//!     for event in parser.process(chunk)? {
//!         match event {
//!             ResponseEvent::Delta { kind: ResponsePartKind::Text, text } => spoken.push(text),
//!             ResponseEvent::End { message } => response = Some(message),
//!             _ => {}
//!         }
//!     }
//! }
//!
//! // The parser holds back `[` until the next chunk shows that it does not start a marker.
//! assert_eq!(spoken, ["Hel", "lo ", "[you]"]);
//! assert_eq!(response, Some(Message::new(Role::Assistant).with_reasoning("Greet.").with_text("Hello [you]")));
//! # Ok(())
//! # }
//! ```
//!
//! # Responses That Stop Early
//!
//! A response without a stop token is not an error for a stream. [`StreamingProcessor::finish`] then ends the open part
//! and returns [`ResponseEvent::End`] with an [incomplete](Message::is_complete) message. A tool call is part of that
//! message only if its arguments are complete. Syntax that no further input could correct is an error.
//!
//! Input after a stop token is also an error, so stop when the parser returns [`ResponseEvent::End`]. After an error,
//! call [`StreamingProcessor::process`] once more with an empty chunk to get the events before that error.
//!
//! An error describes the problem and its position in the response, which counts tokens or, for text, bytes. It never
//! contains what the model wrote, because that can be private.

use std::collections::HashMap;
use std::mem::{replace, take};
use std::ops::Range;

use crate::renderers::conversations::{ContentPart, Message, MessagePart, ToolCall};
use crate::renderers::{Region, RendererError, is_special_token};
use crate::{Annotations, SpecialTokenDecoding, StreamingProcessor, TokenId, Tokenizer, TokenizerError, Tokens};

// TODO(eaplatanios): Review this module.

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

/// Something that the next piece of a response adds to its [`Message`]. A response has one part at a time, so the
/// events between a [`Self::PartStart`] and the next [`Self::PartEnd`] belong to the same part.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponseEvent {
    /// A part starts.
    PartStart {
        /// Kind of the part.
        kind: ResponsePartKind,
    },

    /// The open part continues with more text, which is never empty.
    ///
    /// The text of a tool call is its payload in the spelling of the model. In Gemma 4, GLM 5.2, Kimi K2.6 and Mistral
    /// 5 the payload consists of the arguments. In Inkling 2 and Muse Glimmer 1.5 it also contains the name of the
    /// function.
    Delta {
        /// Kind of the open part.
        kind: ResponsePartKind,

        /// Text that continues the part.
        text: String,
    },

    /// The name of the function that the open tool call calls is known. Every finished tool call has one such event.
    ///
    /// In Gemma 4, GLM 5.2, Kimi K2.6 and Mistral 5 it precedes the arguments. In Inkling 2 and Muse Glimmer 1.5 the
    /// name is in the payload, so this event comes after the entire payload and right before [`Self::PartEnd`].
    ToolName {
        /// Name of the function.
        name: String,
    },

    /// The open part ends. A tool call that the response leaves unfinished has no such event.
    PartEnd {
        /// The entire part, including the parsed arguments of a tool call.
        part: MessagePart,
    },

    /// The response ends. No other event follows.
    End {
        /// Message with all parts of the response. It is [incomplete](Message::is_complete) if the response has no stop
        /// token.
        message: Message,
    },
}

/// Piece of the input of a [`ResponseFormat`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ResponsePiece<'o> {
    /// String that structures the response (e.g., `[THINK]`).
    Marker(&'o str),

    /// Non-empty text between two markers, or a part of it.
    Text(&'o str),
}

/// State machine that parses the responses of one model family.
///
/// Implement this trait to support another format. A [`ResponseParser`] or a [`ResponseTextParser`] supplies the pieces
/// of the response, so that the state machine does not depend on whether its input is tokens or text.
pub trait ResponseFormat: Send {
    /// Returns the markers that have a meaning in the current state (e.g., only the closing quote inside a string). If
    /// several of them match, the first one wins. Everything else is text, except that a [`ResponseParser`] also treats
    /// every special token of the vocabulary as a marker.
    ///
    /// A piece of text can remove markers from the result, but only a marker can add some. The parsers search a chunk
    /// for the next marker before they pass on the text in front of it, so they would miss a marker that this text
    /// adds.
    fn markers(&self) -> &'static [&'static str];

    /// Processes the next piece of the response and adds the result to `builder`. A stop marker ends the response with
    /// [`Self::finish`] and [`ResponseBuilder::end_response`].
    ///
    /// # Parameters
    ///
    ///   - `piece`: Next piece of the response.
    ///   - `range`: Range of the tokens, or the bytes of text, that the piece consists of.
    ///   - `builder`: Builder of the message and its events.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] if the format does not allow `piece` here. The message cannot quote
    /// the response.
    fn process(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        builder: &mut ResponseBuilder,
    ) -> Result<(), RendererError>;

    /// Ends the open part of the response, if any, at `position`, where a stop marker or the end of the input is.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] if the open part requires more input. The part then stays open.
    fn finish(&mut self, position: usize, builder: &mut ResponseBuilder) -> Result<(), RendererError>;
}

/// Message that a [`ResponseFormat`] builds and the [`ResponseEvent`]s that describe its progress. At most one part is
/// open at a time.
#[derive(Clone, Debug)]
pub struct ResponseBuilder {
    /// Events that the parser has not returned yet.
    events: Vec<ResponseEvent>,

    /// Finished parts in the order in which the model produced them.
    parts: Vec<MessagePart>,

    /// Ranges of the finished parts, which exclude the start of the response that comes from the prompt.
    regions: Vec<(Range<usize>, Region)>,

    /// Number of tokens at the start of the response that the prompt already contains.
    continued_length: usize,

    /// Kind of the open part, or [`None`] if no part is open.
    open_part: Option<ResponsePartKind>,

    /// Position at which the open part starts.
    part_start: usize,

    /// Text of the open part.
    text: String,

    /// Whether the response has ended.
    is_ended: bool,
}

impl ResponseBuilder {
    /// Creates a [`ResponseBuilder`] for an empty response.
    fn new() -> Self {
        Self {
            events: Vec::new(),
            parts: Vec::new(),
            regions: Vec::new(),
            continued_length: 0,
            open_part: None,
            part_start: 0,
            text: String::new(),
            is_ended: false,
        }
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

    /// Returns the text of the open part so far.
    #[inline]
    pub fn text(&self) -> &str {
        &self.text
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
        self.events.push(ResponseEvent::PartStart { kind });
    }

    /// Appends `text` to the open part.
    ///
    /// # Panics
    ///
    /// Panics if no part is open.
    pub fn push_text(&mut self, text: &str) {
        let kind = self.open_part.expect("text should belong to an open part");
        if !text.is_empty() {
            self.text.push_str(text);
            self.events.push(ResponseEvent::Delta { kind, text: text.to_string() });
        }
    }

    /// Reports `name` as the name of the function of the open tool call.
    ///
    /// # Panics
    ///
    /// Panics if the open part is not a tool call.
    pub fn push_tool_name(&mut self, name: impl Into<String>) {
        assert_eq!(self.open_part, Some(ResponsePartKind::ToolCall), "a tool name should belong to an open tool call");
        self.events.push(ResponseEvent::ToolName { name: name.into() });
    }

    /// Ends the open text, commentary or reasoning at the position `end`. Does nothing if no part is open.
    ///
    /// # Panics
    ///
    /// Panics if the open part is a tool call, which [`Self::end_tool_call`] ends.
    pub fn end_part(&mut self, end: usize) {
        let text = take(&mut self.text);
        let part = match self.open_part {
            None => return,
            Some(ResponsePartKind::Text) => MessagePart::Content(ContentPart::Text(text)),
            Some(ResponsePartKind::Commentary) => MessagePart::Commentary(text),
            Some(ResponsePartKind::Reasoning) => MessagePart::Reasoning(text),
            Some(ResponsePartKind::ToolCall) => panic!("a tool call should end with its parsed value"),
        };
        self.push_part(part, end);
    }

    /// Ends the open tool call, whose value is `call`, at the position `end`.
    ///
    /// # Panics
    ///
    /// Panics if the open part is not a tool call.
    pub fn end_tool_call(&mut self, call: ToolCall, end: usize) {
        assert_eq!(self.open_part, Some(ResponsePartKind::ToolCall), "only a tool call should end with its value");
        self.text.clear();
        self.push_part(MessagePart::ToolCall(call), end);
    }

    /// Ends the response at a stop marker.
    ///
    /// # Panics
    ///
    /// Panics if a part is open or the response has already ended.
    pub fn end_response(&mut self) {
        assert!(!self.is_ended, "a response should end only once");
        assert!(self.open_part.is_none(), "the last part should end before the response ends");
        self.end(true);
    }

    /// Adds `part`, which ends at the position `end`, to the message.
    fn push_part(&mut self, part: MessagePart, end: usize) {
        let region = Region::Part { message: 0, part: self.parts.len() };
        let range = self.part_start.saturating_sub(self.continued_length)..end.saturating_sub(self.continued_length);
        if !range.is_empty() {
            self.regions.push((range, region));
        }
        self.open_part = None;
        self.parts.push(part.clone());
        self.events.push(ResponseEvent::PartEnd { part });
    }

    /// Ends the response with a message that is complete if `is_complete` is `true`.
    fn end(&mut self, is_complete: bool) {
        self.is_ended = true;
        let message = Message::from_parsed_parts(take(&mut self.parts), is_complete);
        self.events.push(ResponseEvent::End { message });
    }

    /// Ends a response whose input ends at `position`, unless a stop marker already ended it. The message keeps the
    /// text of a part that `format` requires more input for.
    fn end_input(&mut self, format: &mut (impl ResponseFormat + ?Sized), position: usize) {
        if !self.is_ended {
            if format.finish(position, self).is_err() && self.open_part != Some(ResponsePartKind::ToolCall) {
                self.end_part(position);
            }
            self.end(false);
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

    /// Message and events of the response.
    builder: ResponseBuilder,

    /// Function that returns the string of a token if it is special or one of the given markers, and [`None`] for every
    /// other token.
    marker: Box<dyn FnMut(TokenId, &[&str]) -> Option<&'o str> + Send + 'o>,

    /// Function that decodes the next tokens between two markers. The second argument is whether they are the last ones
    /// before a marker or the end of the response.
    decode: Box<dyn FnMut(&[TokenId], bool) -> Result<String, TokenizerError> + Send + 'o>,

    /// Number of tokens that the parser has processed.
    position: usize,

    /// Position of the first token after the text that the format has received since the last marker, or [`None`] if no
    /// token followed that marker.
    text_start: Option<usize>,
}

impl<'o> ResponseParser<'o> {
    /// Creates a [`ResponseParser`] that has already processed `continued_tokens`. It returns no events for them, but
    /// the final message contains their parts.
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
    /// Returns [`RendererError::MalformedResponse`] if `continued_tokens` are malformed or contain a stop token, and
    /// [`RendererError::Tokenizer`] if decoding fails.
    pub fn new(
        tokenizer: &'o impl Tokenizer,
        format: impl ResponseFormat + 'o,
        continued_tokens: &[TokenId],
    ) -> Result<Self, RendererError> {
        // The check decodes the token, which is slow, so remember the result for the next time that it occurs.
        let mut checked_tokens = HashMap::new();
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        let mut parser = Self {
            format: Box::new(format),
            builder: ResponseBuilder::new(),
            marker: Box::new(move |token, markers| {
                let (text, is_special) = *checked_tokens
                    .entry(token)
                    .or_insert_with(|| (tokenizer.token(token), is_special_token(tokenizer, token)));
                text.filter(|text| is_special || markers.contains(text))
            }),
            decode: Box::new(move |tokens, is_last| {
                if is_last {
                    replace(&mut decoder, tokenizer.decoder(SpecialTokenDecoding::Keep)).finish(tokens)
                } else {
                    decoder.process(tokens)
                }
            }),
            position: 0,
            text_start: None,
        };
        parser.process_tokens(continued_tokens)?;
        if parser.builder.is_ended {
            return Err(malformed(format!("unexpected stop token at position {}", parser.position - 1)));
        }

        parser.builder.continued_length = continued_tokens.len();
        parser.builder.events.clear();
        parser.builder.regions.clear();
        Ok(parser)
    }

    /// Parses `tokens`, the entire response to the prompt of this parser, at once. The result is the same as that of
    /// [`Renderer::parse_with_regions`](crate::Renderer::parse_with_regions), except that it takes the prompt into
    /// account. If the prompt continues a message, the result contains the parts of that message as well, and the
    /// regions cover only `tokens`.
    ///
    /// The end of `tokens` counts as a stop token, because samplers can omit it. Use [`StreamingProcessor::finish`] for
    /// a response that was interrupted.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] for malformed output, tokens after a stop token, or a response that
    /// ends where the format requires more input, and [`RendererError::Tokenizer`] if decoding fails.
    pub fn parse(mut self, tokens: &[TokenId]) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        self.process_tokens(tokens)?;
        self.process_text(&[], true)?;
        if !self.builder.is_ended {
            self.format.finish(self.position, &mut self.builder)?;
            self.builder.end_response();
        }
        let Some(ResponseEvent::End { message }) = self.builder.events.pop() else { unreachable!() };
        Ok((message, Annotations::new(tokens.len(), self.builder.regions).unwrap()))
    }

    /// Splits `tokens` into pieces and passes them to the format.
    fn process_tokens(&mut self, mut tokens: &[TokenId]) -> Result<(), RendererError> {
        while !tokens.is_empty() {
            if self.builder.is_ended {
                return Err(malformed(format!("unexpected token at position {} after the stop token", self.position)));
            }

            let markers = self.format.markers();
            let text_end = tokens.iter().position(|token| (self.marker)(*token, markers).is_some());
            self.process_text(&tokens[..text_end.unwrap_or(tokens.len())], text_end.is_some())?;
            let Some(text_end) = text_end else { return Ok(()) };
            tokens = &tokens[text_end..];

            // The text can remove markers, so check the token again.
            if let Some(marker) = (self.marker)(tokens[0], self.format.markers()) {
                let range = self.position..self.position + 1;
                self.position += 1;
                self.format.process(ResponsePiece::Marker(marker), range, &mut self.builder)?;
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
        let text = (self.decode)(tokens, is_last)?;
        self.position += tokens.len();
        self.text_start = (!is_last).then_some(if text.is_empty() { start } else { self.position });
        if !text.is_empty() {
            self.format.process(ResponsePiece::Text(&text), start..self.position, &mut self.builder)?;
        }
        Ok(())
    }
}

impl StreamingProcessor<[TokenId]> for ResponseParser<'_> {
    type Output = Vec<ResponseEvent>;
    type Error = RendererError;

    fn process(&mut self, tokens: &[TokenId]) -> Result<Vec<ResponseEvent>, RendererError> {
        self.process_tokens(tokens)?;
        Ok(take(&mut self.builder.events))
    }

    fn finish(mut self, tokens: &[TokenId]) -> Result<Vec<ResponseEvent>, RendererError> {
        self.process_tokens(tokens)?;
        self.process_text(&[], true)?;
        self.builder.end_input(&mut *self.format, self.position);
        Ok(self.builder.events)
    }
}

/// [`StreamingProcessor`] that parses the text of a response, in which markers are spelled out. See the
/// [module documentation](crate::renderers::responses) for an example.
///
/// The parser returns text immediately, except for an ending that could be the start of a marker. Text cannot
/// distinguish a marker from the same characters in an answer, so use a [`ResponseParser`] if the tokens are available.
///
/// To continue a message, process its text first and ignore the events for it.
#[derive(Clone, Debug)]
pub struct ResponseTextParser<F> {
    /// State machine of the format.
    format: F,

    /// Message and events of the response.
    builder: ResponseBuilder,

    /// Scanner that finds the markers of the format.
    scanner: MarkerScanner,

    /// Number of bytes that the format has received.
    position: usize,
}

impl<F: ResponseFormat> ResponseTextParser<F> {
    /// Creates a [`ResponseTextParser`] for `format`, a state machine in its state after the generation prefix.
    #[inline]
    pub fn new(format: F) -> Self {
        Self { format, builder: ResponseBuilder::new(), scanner: MarkerScanner::default(), position: 0 }
    }

    /// Splits `text` into pieces and passes them to the format.
    fn process_text(&mut self, text: &str) -> Result<(), RendererError> {
        self.scanner.push(text);
        while let Some(piece) = self.scanner.next(self.format.markers()) {
            if self.builder.is_ended {
                return Err(unexpected_text(self.position));
            }

            let start = self.position;
            let (ResponsePiece::Marker(text) | ResponsePiece::Text(text)) = piece;
            self.position += text.len();
            self.format.process(piece, start..self.position, &mut self.builder)?;
        }
        Ok(())
    }
}

impl<F: ResponseFormat> StreamingProcessor<str> for ResponseTextParser<F> {
    type Output = Vec<ResponseEvent>;
    type Error = RendererError;

    fn process(&mut self, text: &str) -> Result<Vec<ResponseEvent>, RendererError> {
        // Drop the text after an error, so that the next call can return the events before it.
        self.process_text(text).inspect_err(|_| self.scanner = MarkerScanner::default())?;
        Ok(take(&mut self.builder.events))
    }

    fn finish(mut self, text: &str) -> Result<Vec<ResponseEvent>, RendererError> {
        self.process_text(text)?;

        let rest = self.scanner.rest();
        if !rest.is_empty() {
            if self.builder.is_ended {
                return Err(unexpected_text(self.position));
            }

            // The response can stop inside a marker, so the rest is not malformed if the format rejects it as text.
            let start = self.position;
            self.position += rest.len();
            self.format.process(ResponsePiece::Text(rest), start..self.position, &mut self.builder).ok();
        }

        self.builder.end_input(&mut self.format, self.position);
        Ok(self.builder.events)
    }
}

/// Splits text that arrives in chunks into markers and the text between them.
///
/// A [`ResponseTextParser`] uses this scanner. Use it on its own for a parser that does not build a [`Message`].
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
/// use ryft_sequences::{MarkerScanner, ResponsePiece};
///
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
    /// Returns the text that is not consumed yet. After [`Self::next`] returned [`None`], this is empty or the start of
    /// a marker.
    #[inline]
    pub fn rest(&self) -> &str {
        &self.text[self.position..]
    }

    /// Returns the piece that [`Self::next`] would return, but does not consume it. Use this to decide by its first
    /// marker how to read the text that follows.
    pub fn peek<'o>(&'o self, markers: &[&'o str]) -> Option<ResponsePiece<'o>> {
        let (length, marker) = self.find(markers)?;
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
        let (length, marker) = self.find(markers)?;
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
    fn find<'o>(&self, markers: &[&'o str]) -> Option<(usize, Option<&'o str>)> {
        let rest = self.rest();
        for (index, _) in rest.char_indices() {
            let candidate = &rest[index..];
            let marker = markers.iter().find(|marker| candidate.starts_with(**marker) || marker.starts_with(candidate));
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

/// Returns the error for a malformed response with `message`, which cannot quote the response.
pub(super) fn malformed(message: impl Into<String>) -> RendererError {
    RendererError::MalformedResponse { message: message.into() }
}

/// Returns the error for text at `position`, which is after the stop marker.
fn unexpected_text(position: usize) -> RendererError {
    malformed(format!("unexpected text at position {position} after the stop token"))
}

/// Returns the error for a marker at `position` that the format does not allow there.
pub(super) fn unexpected_marker(position: usize) -> RendererError {
    malformed(format!("unexpected control token at position {position}"))
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::renderers::conversations::Role;
    use crate::renderers::json::JsonValue;
    use crate::renderers::mistral_5::Mistral5ResponseFormat;
    use crate::renderers::tests::{TestTokenizer, final_message, parse_chunks, tokens};
    use crate::{HuggingFaceTokenizer, SpecialTokenEncoding};

    use super::*;

    /// Returns a [`TestTokenizer`] with the special tokens of a Mistral 5 response.
    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new(Mistral5ResponseFormat::default().markers())
    }

    /// Returns a [`ResponseParser`] for the Mistral 5 format.
    fn parser(tokenizer: &TestTokenizer) -> ResponseParser<'_> {
        ResponseParser::new(tokenizer, Mistral5ResponseFormat::default(), &[]).unwrap()
    }

    /// Returns the event for `text` that continues a part of `kind`.
    fn delta(kind: ResponsePartKind, text: &str) -> ResponseEvent {
        ResponseEvent::Delta { kind, text: text.to_string() }
    }

    #[test]
    fn test_response_builder_open_part() {
        let mut builder = ResponseBuilder::new();
        assert_eq!(builder.open_part(), None);
        builder.start_part(ResponsePartKind::Commentary, 0);
        assert_eq!(builder.open_part(), Some(ResponsePartKind::Commentary));
    }

    #[test]
    fn test_response_builder_part_start() {
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::Text, 2);
        assert_eq!(builder.part_start(), 2);
    }

    #[test]
    fn test_response_builder_text() {
        let mut builder = ResponseBuilder::new();
        assert_eq!(builder.text(), "");
        builder.start_part(ResponsePartKind::Text, 0);
        builder.push_text("A");
        builder.push_text("B");
        assert_eq!(builder.text(), "AB");
    }

    #[test]
    fn test_response_builder_start_part() {
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::Reasoning, 0);
        assert_eq!(builder.events, [ResponseEvent::PartStart { kind: ResponsePartKind::Reasoning }]);
    }

    #[test]
    #[should_panic(expected = "the previous part should end before the next one starts")]
    fn test_response_builder_start_part_open() {
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::Text, 0);
        builder.start_part(ResponsePartKind::Text, 0);
    }

    #[test]
    #[should_panic(expected = "a part should start before the response ends")]
    fn test_response_builder_start_part_ended() {
        let mut builder = ResponseBuilder::new();
        builder.end_response();
        builder.start_part(ResponsePartKind::Text, 0);
    }

    #[test]
    fn test_response_builder_push_text() {
        // Empty text is not an event.
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::Text, 0);
        builder.push_text("");
        builder.push_text("A");
        assert_eq!(builder.events[1..], [delta(ResponsePartKind::Text, "A")]);
    }

    #[test]
    #[should_panic(expected = "text should belong to an open part")]
    fn test_response_builder_push_text_closed() {
        ResponseBuilder::new().push_text("A");
    }

    #[test]
    fn test_response_builder_push_tool_name() {
        // The name is not a part of the text.
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::ToolCall, 0);
        builder.push_tool_name("f");
        assert_eq!(builder.events[1..], [ResponseEvent::ToolName { name: "f".to_string() }]);
        assert_eq!(builder.text(), "");
    }

    #[test]
    #[should_panic(expected = "a tool name should belong to an open tool call")]
    fn test_response_builder_push_tool_name_text() {
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::Text, 0);
        builder.push_tool_name("f");
    }

    #[test]
    fn test_response_builder_end_part() {
        // Without an open part there is nothing to end.
        let mut builder = ResponseBuilder::new();
        builder.end_part(1);
        assert!(builder.events.is_empty());

        // The next part starts without the text of the previous one. A part without tokens has no region.
        for (kind, end, part) in [
            (ResponsePartKind::Text, 1, MessagePart::Content(ContentPart::Text("A".to_string()))),
            (ResponsePartKind::Commentary, 3, MessagePart::Commentary("A".to_string())),
            (ResponsePartKind::Reasoning, 4, MessagePart::Reasoning("A".to_string())),
        ] {
            builder.start_part(kind, 1);
            builder.push_text("A");
            builder.end_part(end);
            assert_eq!(builder.open_part(), None);
            assert_eq!(builder.events.last(), Some(&ResponseEvent::PartEnd { part }));
        }
        let regions = [(1..3, Region::Part { message: 0, part: 1 }), (1..4, Region::Part { message: 0, part: 2 })];
        assert_eq!(builder.regions, regions);
    }

    #[test]
    #[should_panic(expected = "a tool call should end with its parsed value")]
    fn test_response_builder_end_part_tool_call() {
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::ToolCall, 0);
        builder.end_part(1);
    }

    #[test]
    fn test_response_builder_end_tool_call() {
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::ToolCall, 1);
        builder.push_text("{}");
        builder.end_tool_call(call.clone(), 4);
        assert_eq!(builder.open_part(), None);
        assert_eq!(builder.text(), "");
        assert_eq!(builder.regions, [(1..4, Region::Part { message: 0, part: 0 })]);
        assert_eq!(builder.events.last(), Some(&ResponseEvent::PartEnd { part: MessagePart::ToolCall(call) }));
    }

    #[test]
    #[should_panic(expected = "only a tool call should end with its value")]
    fn test_response_builder_end_tool_call_closed() {
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        ResponseBuilder::new().end_tool_call(call, 1);
    }

    #[test]
    fn test_response_builder_end_response() {
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::Text, 0);
        builder.push_text("A");
        builder.end_part(1);

        // The final message keeps the parts whose events the parser has already returned.
        builder.events.clear();
        builder.start_part(ResponsePartKind::Text, 1);
        builder.push_text("B");
        builder.end_part(2);
        builder.end_response();
        assert_eq!(final_message(&builder.events), Message::text(Role::Assistant, "A").with_text("B"));
    }

    #[test]
    #[should_panic(expected = "the last part should end before the response ends")]
    fn test_response_builder_end_response_open() {
        let mut builder = ResponseBuilder::new();
        builder.start_part(ResponsePartKind::Text, 0);
        builder.end_response();
    }

    #[test]
    #[should_panic(expected = "a response should end only once")]
    fn test_response_builder_end_response_ended() {
        let mut builder = ResponseBuilder::new();
        builder.end_response();
        builder.end_response();
    }

    #[test]
    fn test_response_parser_new() {
        // The two bytes of `é` are separate tokens, and the prompt ends between them.
        let tokenizer = tokenizer();
        let response = tokens(&tokenizer, "[THINK]A[/THINK]Bé</s>");
        let format = Mistral5ResponseFormat::default();
        let mut parser = ResponseParser::new(&tokenizer, format.clone(), &response[..5]).unwrap();
        assert_eq!(parser.process(&response[5..6]), Ok(vec![delta(ResponsePartKind::Text, "é")]));
        let message = Message::new(Role::Assistant).with_reasoning("A").with_text("Bé");
        assert_eq!(final_message(&parser.finish(&response[6..]).unwrap()), message);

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
    fn test_response_parser_process() {
        let tokenizer = tokenizer();
        let mut parser = parser(&tokenizer);
        let kind = ResponsePartKind::Text;
        assert_eq!(parser.process(&[]), Ok(vec![]));
        let events = parser.process(&tokens(&tokenizer, "A"));
        assert_eq!(events, Ok(vec![ResponseEvent::PartStart { kind }, delta(kind, "A")]));
        let events = parser.process(&tokens(&tokenizer, "B</s>"));
        let end = ResponseEvent::PartEnd { part: MessagePart::Content(ContentPart::Text("AB".to_string())) };
        let message = Message::text(Role::Assistant, "AB");
        assert_eq!(events, Ok(vec![delta(kind, "B"), end, ResponseEvent::End { message }]));
        assert_eq!(parser.process(&[]), Ok(vec![]));
        assert!(matches!(
            parser.process(&tokens(&tokenizer, "C")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token at position 3 after the stop token",
        ));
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
            fn markers(&self) -> &'static [&'static str] {
                if self.has_text { &["</s>"] } else { &["[THINK]", "</s>"] }
            }

            fn process(
                &mut self,
                piece: ResponsePiece<'_>,
                range: Range<usize>,
                builder: &mut ResponseBuilder,
            ) -> Result<(), RendererError> {
                match piece {
                    ResponsePiece::Marker("</s>") => {
                        self.finish(range.start, builder)?;
                        builder.end_response();
                    }
                    ResponsePiece::Marker(_) => {}
                    ResponsePiece::Text(text) => {
                        if !self.has_text {
                            builder.start_part(ResponsePartKind::Text, range.start);
                        }
                        builder.push_text(text);
                        self.has_text = true;
                    }
                }
                Ok(())
            }

            fn finish(&mut self, position: usize, builder: &mut ResponseBuilder) -> Result<(), RendererError> {
                builder.end_part(position);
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
            let events = parse_chunks(parser, &[8, 7, 8, 10].chunks(chunk_length).collect::<Vec<_>>()).unwrap();
            assert_eq!(final_message(&events), message);
        }
        let parser = ResponseTextParser::new(TestFormat::default());
        assert_eq!(final_message(&parser.finish("[THINK]A[THINK]</s>").unwrap()), message);
    }

    #[test]
    fn test_response_parser_finish() {
        // The message keeps the text of an open part, including a character that is incomplete.
        let tokenizer = tokenizer();
        let events = parser(&tokenizer).finish(&tokens(&tokenizer, "[THINK]Aé")[..3]).unwrap();
        let message = Message::new(Role::Assistant).with_reasoning("A\u{fffd}").with_is_complete(false);
        assert_eq!(final_message(&events), message);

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
    fn test_response_text_parser_process() {
        let mut parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        let kind = ResponsePartKind::Text;
        let events = parser.process("A [T");
        assert_eq!(events, Ok(vec![ResponseEvent::PartStart { kind }, delta(kind, "A ")]));
        assert_eq!(parser.process("H"), Ok(vec![]));
        assert_eq!(parser.process("E"), Ok(vec![delta(kind, "[THE")]));
        assert_eq!(final_message(&parser.process("</s>").unwrap()), Message::text(Role::Assistant, "A [THE"));
        assert!(matches!(
            parser.process("B"),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected text at position 10 after the stop token",
        ));

        // The events before an error are still available, no matter how much text follows it.
        let mut parser = ResponseTextParser::new(Mistral5ResponseFormat::default());
        assert!(parser.process("A</s>B</s>C").is_err());
        assert_eq!(final_message(&parser.process("").unwrap()), Message::text(Role::Assistant, "A"));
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
}
