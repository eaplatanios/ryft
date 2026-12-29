//! [`MistralRenderer`] renders conversations using a [`MistralTemplate`]. [`MistralResponseFormat`] parses the
//! responses that the model samples.

use std::mem::take;
use std::ops::Range;
use std::slice::from_ref;

use crate::renderers::conversations::{
    ContentPart, Conversation, Message, MessagePart, ReasoningEffort, Region, RenderedConversation,
    RenderedConversationBuilder, Role, Tool,
};
use crate::renderers::json::{JsonError, JsonFormat, JsonReader, write_string};
use crate::renderers::responses::{
    ArgumentSyntax, ResponseFormat, ResponseParser, ResponsePartKind, ResponsePiece, ResponseWriter, ToolCallDelta,
    ValueDelta, push_json_argument,
};
use crate::renderers::{Renderer, RendererError, impl_render_methods, require_special_token};
use crate::{TokenId, Tokenizer};

// TODO(eaplatanios): Review this module.

/// Chat template of a Mistral checkpoint.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MistralTemplate {
    /// Mistral 5 Nano, which uses the V15 instruct encoding of `mistral-common`.
    V5,
}

impl MistralTemplate {
    /// Returns the maximum context length of the template in tokens.
    #[inline]
    pub fn maximum_sequence_length(self) -> usize {
        match self {
            Self::V5 => 1_048_576,
        }
    }
}

/// [`Renderer`] for Mistral 5 models that use the [V15 instruct encoding] of `mistral-common`.
///
/// [V15 instruct encoding]:
///   https://github.com/mistralai/mistral-common/blob/c248fdd7/src/mistral_common/tokens/tokenizers/instruct.py#L1372
///
/// # Format
///
/// The renderer emits `<s>` followed by the messages in order. It encodes each text part separately with
/// [`SpecialTokenEncoding::Literal`](crate::SpecialTokenEncoding::Literal), so text that spells a special
/// token cannot inject that token.
///
///   - A system message is `[SYSTEM_PROMPT]` text `[/SYSTEM_PROMPT]`. The format has no developer role.
///   - The first user message is preceded by `[AVAILABLE_TOOLS]` tools `[/AVAILABLE_TOOLS]` if the conversation
///     declares tools, and then by `[MODEL_SETTINGS]{"reasoning_effort": "{effort}"}[/MODEL_SETTINGS]`. The tools are a
///     JSON array of objects with the keys `type` and `function`, whose value has the keys `name`, `description` and
///     `parameters`. The effort is `high` by default, and the other named efforts are `low` and `max`. Numeric efforts
///     are not supported. A conversation without user messages has neither block. The format omits return schemas
///     and deferral flags. The renderer rejects namespaces.
///   - Every user message is `[INST]` text and image grids `[/INST]`.
///   - An assistant message starts with its text and its reasoning in any order, where non-empty reasoning is `[THINK]`
///     reasoning `[/THINK]`. It continues with `[TOOL_CALLS]` name `[ARGS]` arguments for each tool call and ends with
///     `</s>`, which is also the stop token. It must have reasoning, content or tool calls. An empty [`Message::text`]
///     string counts as absent, but an explicit empty [`ContentPart::Text`] counts as a part and can produce just
///     `</s>`.
///   - Each result in a tool message is `[TOOL_RESULTS]` text `[/TOOL_RESULTS]`.
///
/// The format omits author names and tool call identifiers. The renderer accepts calls without identifiers and
/// preserves the order and boundaries of messages. Apply any `mistral-common` normalization (e.g., merging consecutive
/// messages of the same role or reordering tool results) before rendering.
/// [`JsonFormat::Spaced`] preserves the insertion order of keys and uses the default separators of Python's
/// `json.dumps` with `ensure_ascii=False`.
///
/// The supervision mask is `true` for exactly the tokens of assistant messages, through `</s>`. The model samples its
/// response right after the last message, so [`Renderer::render_prompt`] requires a conversation that ends with a user
/// or tool message, optionally followed by an incomplete message.
///
/// # Message Parts
///
/// A user message can interleave text with [image grids](ContentPart::ImageGrid). Each row has one `[IMG]` token per
/// column of image features followed by `[IMG_BREAK]` or, for the last row, `[IMG_END]`. Each image contributes one
/// [group](RenderedConversation::image_groups) of feature spans, one span per row excluding the marker. The renderer
/// rejects [flat images](ContentPart::Image) because their token counts do not specify row boundaries.
///
/// An assistant message can have text and reasoning in any order before its tool calls. Nothing marks the end of the
/// arguments of a tool call, so only another call can follow it in the same message. The renderer rejects text and
/// reasoning there.
///
/// The encoding has no commentary, so the renderer rejects it.
///
/// A result is text. The renderer rejects JSON results and failed results, because the encoding has no form for them.
///
/// An [incomplete message](Message::with_is_complete) has no `</s>` and, if its last part is reasoning, no `[/THINK]`,
/// like the prefix messages and open thinking chunks of the encoding. If its only part is a
/// [string](Message::string_content), the renderer also strips trailing spaces, because most tokens for words start
/// with a space. The encoding strips them from a complete string too, but the renderer keeps them there, so that
/// rendering a parsed response returns its tokens.
///
/// # Sampled Tokens
///
/// An assistant message with [sampled tokens](Message::with_sampled_tokens) must follow a user or tool message. Its
/// tokens take the place of everything that the format renders for an assistant message, including `</s>`. If sampling
/// ended before `</s>` and another message follows, the renderer appends `</s>` as context. To continue sampling
/// instead, mark the message as [incomplete](Message::with_is_complete).
///
/// # Parsing
///
/// [`Renderer::parse`] reads text and `[THINK]` reasoning `[/THINK]` spans in any order, then any number of
/// `[TOOL_CALLS]` name `[ARGS]` arguments blocks, until the end of the tokens or `</s>`. Each span becomes reasoning,
/// the text before, between and after the spans becomes text parts, and each block becomes a tool call whose arguments
/// must be a JSON object. A lone `</s>` parses as an empty assistant message. Use [`Message::with_sampled_tokens`] to
/// retain that response for the next prompt.
#[derive(Clone, Debug)]
pub struct MistralRenderer<T: Tokenizer> {
    /// Tokenizer of the model.
    tokenizer: T,

    /// Chat template of the checkpoint.
    template: MistralTemplate,

    /// Identifiers of the special tokens of the format.
    special_tokens: MistralSpecialTokens,
}

impl<T: Tokenizer> MistralRenderer<T> {
    /// Creates a [`MistralRenderer`] that uses `tokenizer` and `template`.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MissingSpecialToken`] if `tokenizer` lacks a special token of the text format.
    /// The renderer only requires the three image tokens when rendering an [image grid](ContentPart::ImageGrid).
    pub fn new(tokenizer: T, template: MistralTemplate) -> Result<Self, RendererError> {
        // Some text-only vocabularies omit the image tokens. Report the missing token only for a grid.
        let image_tokens = || {
            Ok([
                require_special_token(&tokenizer, "[IMG]")?,
                require_special_token(&tokenizer, "[IMG_BREAK]")?,
                require_special_token(&tokenizer, "[IMG_END]")?,
            ])
        };
        let special_tokens = MistralSpecialTokens {
            sequence_start: require_special_token(&tokenizer, "<s>")?,
            sequence_end: require_special_token(&tokenizer, "</s>")?,
            instruction_start: require_special_token(&tokenizer, "[INST]")?,
            instruction_end: require_special_token(&tokenizer, "[/INST]")?,
            available_tools_start: require_special_token(&tokenizer, "[AVAILABLE_TOOLS]")?,
            available_tools_end: require_special_token(&tokenizer, "[/AVAILABLE_TOOLS]")?,
            tool_results_start: require_special_token(&tokenizer, "[TOOL_RESULTS]")?,
            tool_results_end: require_special_token(&tokenizer, "[/TOOL_RESULTS]")?,
            tool_calls: require_special_token(&tokenizer, "[TOOL_CALLS]")?,
            arguments: require_special_token(&tokenizer, "[ARGS]")?,
            system_prompt_start: require_special_token(&tokenizer, "[SYSTEM_PROMPT]")?,
            system_prompt_end: require_special_token(&tokenizer, "[/SYSTEM_PROMPT]")?,
            think_start: require_special_token(&tokenizer, "[THINK]")?,
            think_end: require_special_token(&tokenizer, "[/THINK]")?,
            model_settings_start: require_special_token(&tokenizer, "[MODEL_SETTINGS]")?,
            model_settings_end: require_special_token(&tokenizer, "[/MODEL_SETTINGS]")?,
            image: image_tokens(),
        };

        Ok(Self { tokenizer, template, special_tokens })
    }

    /// Returns the tokenizer of this renderer.
    #[inline]
    pub fn tokenizer(&self) -> &T {
        &self.tokenizer
    }

    /// Returns the chat template of this renderer.
    #[inline]
    pub fn template(&self) -> MistralTemplate {
        self.template
    }

    /// Appends the blocks of `conversation` to `rendering`. The format has no generation prefix, so a prompt only
    /// differs in the messages that can end it.
    fn render_turns(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        conversation: &Conversation,
        prompt: bool,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        let effort = match conversation.reasoning_effort() {
            None => "high",
            Some(ReasoningEffort::Named(name)) if matches!(name.as_str(), "low" | "high" | "max") => name,
            Some(ReasoningEffort::Named(name)) => {
                return Err(RendererError::InvalidConversation {
                    message: format!("unknown reasoning effort `{name}`, expected `low`, `high`, or `max`"),
                });
            }
            Some(ReasoningEffort::Value(value)) => {
                return Err(RendererError::InvalidConversation {
                    message: format!("the Mistral 5 renderer accepts only named reasoning efforts but got `{value}`"),
                });
            }
        };

        conversation.validate()?;
        let messages = conversation.messages();

        rendering.push_tokens(&[special_tokens.sequence_start])?;

        let mut settings_pending = true;
        for (index, message) in messages.iter().enumerate() {
            // The tool declarations and the settings are blocks of their own before the first user turn.
            if settings_pending && message.role() == Role::User {
                if !conversation.tools().is_empty() {
                    rendering.push_tokens(&[special_tokens.available_tools_start])?;
                    rendering.push_text("[", None);
                    for (tool_index, declaration) in conversation.tools().iter().enumerate() {
                        let tool = declaration.function("Mistral 5")?;
                        if tool_index > 0 {
                            rendering.push_text(", ", None);
                        }
                        rendering.begin_region(Region::ToolDeclaration { tool: tool_index });
                        rendering.push_text(&format_tool(tool)?, None);
                        rendering.end_region();
                    }
                    rendering.push_text("]", None);
                    rendering.push_tokens(&[special_tokens.available_tools_end])?;
                }

                rendering.begin_region(Region::Setting);
                rendering.push_tokens(&[special_tokens.model_settings_start])?;
                rendering.push_text(&format!("{{\"reasoning_effort\": \"{effort}\"}}"), None);
                rendering.push_tokens(&[special_tokens.model_settings_end])?;
                rendering.end_region();
                settings_pending = false;
            }

            // The model samples a response only where a prompt can end.
            let previous = index.checked_sub(1).map(|previous| messages[previous].role());
            if message.is_response() && !matches!(previous, Some(Role::User | Role::Tool)) {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the response in the `assistant` message at index {index} must follow a `user` or `tool` \
                        message",
                    ),
                });
            }

            rendering.begin_turn();
            rendering.add_message(index);
            match message.role() {
                Role::System => {
                    self.render_block(
                        rendering,
                        special_tokens.system_prompt_start,
                        message,
                        index,
                        special_tokens.system_prompt_end,
                    )?;
                }
                Role::Developer => {
                    return Err(RendererError::InvalidConversation {
                        message: "the Mistral 5 format has no developer messages".to_string(),
                    });
                }
                Role::User => {
                    self.render_block(
                        rendering,
                        special_tokens.instruction_start,
                        message,
                        index,
                        special_tokens.instruction_end,
                    )?;
                }
                Role::Assistant => match message.response_tokens() {
                    Some(response_tokens) => {
                        // A response that sampling left unfinished gets its end as context before a later message.
                        let stop_token = rendering.push_response_tokens(
                            response_tokens,
                            self.stop_tokens(),
                            index,
                            message.is_complete(),
                        )?;
                        if stop_token.is_none() && index + 1 < messages.len() {
                            rendering.push_tokens(&[special_tokens.sequence_end])?;
                        }
                    }
                    None => self.render_assistant_message(rendering, message, index)?,
                },
                Role::Tool => {
                    for (part, result) in message.tool_results().enumerate() {
                        rendering.begin_region(Region::Part { message: index, part });
                        rendering.push_tokens(&[special_tokens.tool_results_start])?;
                        for content in result.require_content("Mistral 5")? {
                            let ContentPart::Text(text) = content else {
                                return Err(RendererError::InvalidConversation {
                                    message: "the Mistral 5 format has no media in tool results".to_string(),
                                });
                            };
                            rendering.push_text(text, Some(index));
                            rendering.end_fragment()?;
                        }
                        rendering.push_tokens(&[special_tokens.tool_results_end])?;
                        rendering.end_region();
                    }
                }
            }
            rendering.end_turn();
        }

        // Without a user turn there was no declaration block in which to check the tools.
        if settings_pending {
            for declaration in conversation.tools() {
                declaration.function("Mistral 5")?;
            }
        }

        let last = messages.last();
        if prompt && !last.is_some_and(|last| matches!(last.role(), Role::User | Role::Tool) || !last.is_complete()) {
            return Err(RendererError::InvalidConversation {
                message: "a prompt must end with a `user` or `tool` message or an incomplete message".to_string(),
            });
        }
        Ok(())
    }

    /// Appends `start`, the parts of the system or user `message`, whose index is `index`, and `end` to
    /// `rendering`, encoding each part on its own.
    fn render_block(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        start: TokenId,
        message: &Message,
        index: usize,
        end: TokenId,
    ) -> Result<(), RendererError> {
        rendering.push_tokens(&[start])?;
        for (part, content) in message.content().enumerate() {
            match content {
                ContentPart::Text(text) => {
                    rendering.push_part(text, index, part);
                    rendering.end_fragment()?;
                }
                ContentPart::ImageGrid { rows, columns } if message.role() == Role::User => {
                    let tokens = self.special_tokens.image.clone()?;
                    rendering.begin_region(Region::Part { message: index, part });
                    rendering.push_image_grid(tokens, *rows, *columns, index)?;
                    rendering.end_region();
                }
                ContentPart::ImageGrid { .. }
                | ContentPart::Image { .. }
                | ContentPart::Audio { .. }
                | ContentPart::Video { .. } => {
                    if message.role() == Role::User {
                        return Err(RendererError::InvalidConversation {
                            message: "Mistral 5 user messages accept only text and image grids".to_string(),
                        });
                    }
                    return Err(RendererError::InvalidConversation {
                        message: "the Mistral 5 format has no media in system messages".to_string(),
                    });
                }
            }
        }
        rendering.push_tokens(&[end])
    }

    /// Appends the tokens of `message`, an assistant message whose index is `index`, to `rendering`, supervising all of
    /// them.
    fn render_assistant_message(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        message: &Message,
        index: usize,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        let is_empty = message.parts().iter().all(|part| match part {
            MessagePart::Content(_) => message.string_content() == Some(""),
            MessagePart::Reasoning(reasoning) => reasoning.is_empty(),
            MessagePart::Commentary(_) | MessagePart::ToolCall(_) | MessagePart::ToolResult(_) => false,
        });
        if is_empty && message.is_complete() {
            return Err(RendererError::InvalidConversation {
                message: "`assistant` messages must have reasoning, content or tool calls".to_string(),
            });
        }

        rendering.set_supervised(true)?;
        let mut has_calls = false;
        for (part_index, part) in message.parts().iter().enumerate() {
            if has_calls && !matches!(part, MessagePart::ToolCall(_)) {
                return Err(RendererError::InvalidConversation {
                    message: "the Mistral 5 format has no text or reasoning after a tool call of the same message"
                        .to_string(),
                });
            }

            let is_open = message.open_part() == Some(part_index);
            match part {
                MessagePart::Content(ContentPart::Text(text)) => {
                    let mut text = text.as_str();
                    if is_open && message.parts().len() == 1 && message.string_content().is_some() {
                        text = text.trim_end_matches(' ');
                    }
                    rendering.push_part(text, index, part_index);
                    rendering.end_fragment()?;
                }
                MessagePart::Content(_) => {
                    return Err(RendererError::InvalidConversation {
                        message: "the Mistral 5 format has no media in assistant messages".to_string(),
                    });
                }
                MessagePart::Commentary(_) => {
                    return Err(RendererError::InvalidConversation {
                        message: "the Mistral 5 format has no commentary".to_string(),
                    });
                }
                MessagePart::Reasoning(reasoning) => {
                    if reasoning.is_empty() && !is_open {
                        continue;
                    }

                    rendering.begin_region(Region::Part { message: index, part: part_index });
                    rendering.push_tokens(&[special_tokens.think_start])?;
                    rendering.push_text(reasoning, Some(index));
                    if !is_open {
                        rendering.push_tokens(&[special_tokens.think_end])?;
                    }
                    rendering.end_region();
                }
                MessagePart::ToolCall(tool_call) => {
                    has_calls = true;
                    rendering.begin_region(Region::Part { message: index, part: part_index });
                    rendering.push_tokens(&[special_tokens.tool_calls])?;
                    rendering.push_text(tool_call.name(), Some(index));
                    rendering.push_tokens(&[special_tokens.arguments])?;
                    rendering.push_text(&tool_call.arguments().to_json(JsonFormat::Spaced)?, Some(index));
                    rendering.end_fragment()?;
                    rendering.end_region();
                }
                MessagePart::ToolResult(_) => unreachable!("only tool messages have tool results"),
            }
        }

        if message.is_complete() {
            rendering.push_tokens(&[special_tokens.sequence_end])?;
        }
        rendering.set_supervised(false)
    }
}

impl<T: Tokenizer> Renderer for MistralRenderer<T> {
    #[inline]
    fn maximum_sequence_length(&self) -> usize {
        self.template.maximum_sequence_length()
    }

    impl_render_methods!();

    #[inline]
    fn stop_tokens(&self) -> &[TokenId] {
        from_ref(&self.special_tokens.sequence_end)
    }

    #[inline]
    fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
        let continued_tokens = prompt.continued_tokens(self.stop_tokens());
        ResponseParser::new(&self.tokenizer, MistralResponseFormat::default(), continued_tokens)
    }
}

/// [`ResponseFormat`] of Mistral 5, which starts at the beginning of a response.
///
/// A response has text and `[THINK]` reasoning `[/THINK]` in any order, followed by `[TOOL_CALLS]` name `[ARGS]`
/// and one JSON object per call. The parser emits argument names and values as it reads the object. The next
/// `[TOOL_CALLS]` or the end of the response closes the call. A marker spelled inside a JSON string is literal text.
/// An actual special token still controls the token parser.
#[derive(Clone, Debug, Default)]
pub struct MistralResponseFormat {
    /// Part of the response that comes next.
    state: MistralResponseState,
}

impl ResponseFormat for MistralResponseFormat {
    #[inline]
    fn markers(&self) -> &[&str] {
        // In a string the next quote can restore the outer grammar, even in the middle of the current chunk.
        // The JSON reader decides whether the quote was escaped.
        if let MistralResponseState::Arguments(arguments) = &self.state
            && arguments.in_text_string()
        {
            return &["\""];
        }
        &["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"]
    }

    fn process(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        writer: &mut ResponseWriter,
    ) -> Result<(), RendererError> {
        match (&mut self.state, piece) {
            (_, ResponsePiece::Marker("</s>")) => {
                self.finish(range.start, writer)?;
                writer.end_response();
            }
            (MistralResponseState::Content, ResponsePiece::Text(text)) => {
                if writer.open_part().is_none() {
                    writer.start_part(ResponsePartKind::Text, range.start);
                }
                writer.push_text(text);
            }
            (MistralResponseState::Content, ResponsePiece::Marker("[THINK]")) => {
                writer.end_part(range.start);
                writer.start_part(ResponsePartKind::Reasoning, range.start);
                self.state = MistralResponseState::Reasoning;
            }
            (MistralResponseState::Reasoning, ResponsePiece::Text(text)) => writer.push_text(text),
            (MistralResponseState::Reasoning, ResponsePiece::Marker("[/THINK]")) => {
                writer.end_part(range.end);
                self.state = MistralResponseState::Content;
            }
            (
                MistralResponseState::Content | MistralResponseState::Arguments(_),
                ResponsePiece::Marker("[TOOL_CALLS]"),
            ) => {
                self.finish(range.start, writer)?;
                writer.start_part(ResponsePartKind::ToolCall, range.start);
                self.state = MistralResponseState::ToolName(String::new());
            }
            (MistralResponseState::ToolName(name), ResponsePiece::Text(text)) => {
                if !writer.is_partial_marker() {
                    name.push_str(text);
                }
            }
            (MistralResponseState::ToolName(name), ResponsePiece::Marker("[ARGS]")) => {
                let bytes = writer.bytes();
                let start = bytes.start.saturating_sub(name.len());
                writer.push_tool_call_from(ToolCallDelta::Name(take(name)), start..bytes.start);
                self.state = MistralResponseState::Arguments(MistralArguments::new(bytes.end, writer.is_text_input()));
            }
            (MistralResponseState::Arguments(arguments), ResponsePiece::Text(text)) => arguments.push(text, writer),
            (MistralResponseState::Arguments(arguments), ResponsePiece::Marker("\"")) if arguments.in_text_string() => {
                arguments.push("\"", writer);
            }
            (_, ResponsePiece::Marker(_)) => {
                return Err(RendererError::MalformedResponse {
                    message: format!("unexpected control token at position {}", range.start),
                });
            }
        }
        Ok(())
    }

    fn finish(&mut self, position: usize, writer: &mut ResponseWriter) -> Result<(), RendererError> {
        let start = writer.part_start();
        match &mut self.state {
            MistralResponseState::Content => writer.end_part(position),
            MistralResponseState::Reasoning => {
                return Err(RendererError::MalformedResponse {
                    message: format!("the reasoning at position {start} ends without `[/THINK]`"),
                });
            }
            MistralResponseState::ToolName(name) if writer.is_interrupted() && !name.is_empty() => {
                let end = writer.bytes().start;
                let bytes = end.saturating_sub(name.len())..end;
                writer.interrupt_tool_call(take(name), bytes);
            }
            MistralResponseState::ToolName(_) => {
                return Err(RendererError::MalformedResponse {
                    message: format!("the tool call at position {start} ends without `[ARGS]`"),
                });
            }
            MistralResponseState::Arguments(arguments) => {
                arguments.finish().map_err(|error| RendererError::MalformedResponse {
                    message: format!("the arguments of the tool call at position {start} are not valid: {error}"),
                })?;
                if !arguments.object {
                    return Err(RendererError::MalformedResponse {
                        message: format!("the arguments of the tool call at position {start} must be a JSON object"),
                    });
                }
                writer.annotate_arguments(arguments.start..writer.bytes().start, ArgumentSyntax::Json);
                writer.end_part(position);
            }
        }
        Ok(())
    }
}

/// Identifiers of the special tokens of the Mistral 5 format.
#[derive(Clone, Debug)]
struct MistralSpecialTokens {
    /// Token that starts every conversation, `<s>`.
    sequence_start: TokenId,

    /// Token that ends assistant messages and stops sampling, `</s>`.
    sequence_end: TokenId,

    /// Token that starts user messages, `[INST]`.
    instruction_start: TokenId,

    /// Token that ends user messages, `[/INST]`.
    instruction_end: TokenId,

    /// Token that starts the tool declarations, `[AVAILABLE_TOOLS]`.
    available_tools_start: TokenId,

    /// Token that ends the tool declarations, `[/AVAILABLE_TOOLS]`.
    available_tools_end: TokenId,

    /// Token that starts a tool result, `[TOOL_RESULTS]`.
    tool_results_start: TokenId,

    /// Token that ends a tool result, `[/TOOL_RESULTS]`.
    tool_results_end: TokenId,

    /// Token that starts each tool call, `[TOOL_CALLS]`.
    tool_calls: TokenId,

    /// Token that separates the function name of a tool call from its arguments, `[ARGS]`.
    arguments: TokenId,

    /// Token that starts system messages, `[SYSTEM_PROMPT]`.
    system_prompt_start: TokenId,

    /// Token that ends system messages, `[/SYSTEM_PROMPT]`.
    system_prompt_end: TokenId,

    /// Token that starts the reasoning of assistant messages, `[THINK]`.
    think_start: TokenId,

    /// Token that ends the reasoning of assistant messages, `[/THINK]`.
    think_end: TokenId,

    /// Token that starts the model settings, `[MODEL_SETTINGS]`.
    model_settings_start: TokenId,

    /// Token that ends the model settings, `[/MODEL_SETTINGS]`.
    model_settings_end: TokenId,

    /// Tokens for an image patch, the end of a row and the end of an image, in that order.
    image: Result<[TokenId; 3], RendererError>,
}

/// State of a [`MistralResponseFormat`].
#[derive(Clone, Debug, Default)]
enum MistralResponseState {
    /// Text, or the start of another part, before the tool calls.
    #[default]
    Content,

    /// Reasoning before `[/THINK]`.
    Reasoning,

    /// Function name of a tool call before `[ARGS]`, with the name so far.
    ToolName(String),

    /// JSON argument object after `[ARGS]`.
    Arguments(MistralArguments),
}

/// Reads one argument object. The format reports malformed arguments only at the end of the call, so that a
/// truncated stream can still return the preceding parts.
#[derive(Clone, Debug)]
struct MistralArguments {
    /// Byte position immediately after `[ARGS]`, before any leading whitespace.
    start: usize,

    /// Whether the input consists of text fragments without token identities.
    text_input: bool,

    /// Incremental reader or the first syntax error, awaiting the call boundary.
    reader: Result<JsonReader, JsonError>,

    /// Whether the root value is an object.
    object: bool,

    /// Open arrays and objects, including the outer argument object.
    depth: usize,
}

impl MistralArguments {
    /// Starts a JSON document at byte position `start` in the decoded response.
    fn new(start: usize, text_input: bool) -> Self {
        Self { start, text_input, reader: Ok(JsonReader::new(false)), object: false, depth: 0 }
    }

    /// Returns whether marker spellings in the text belong to a quoted key or string.
    fn in_text_string(&self) -> bool {
        self.text_input && self.reader.as_ref().is_ok_and(JsonReader::in_string)
    }

    /// Streams members of the root object. Other root values must first pass JSON syntax validation before
    /// the format rejects their shape.
    fn push(&mut self, text: &str, writer: &mut ResponseWriter) {
        let Ok(reader) = &mut self.reader else { return };
        let result = reader.push(text, |delta, bytes| {
            if self.depth == 0 {
                self.object = matches!(delta, ValueDelta::ObjectStart);
            }

            // Count the containers around this delta, excluding the one that it opens or closes.
            let opening = matches!(delta, ValueDelta::ArrayStart | ValueDelta::ObjectStart);
            if matches!(delta, ValueDelta::ArrayEnd | ValueDelta::ObjectEnd) {
                self.depth -= 1;
            }
            if self.object && self.depth > 0 {
                push_json_argument(writer, delta, self.start + bytes.start..self.start + bytes.end, self.depth);
            }
            if opening {
                self.depth += 1;
            }
        });
        if let Err(error) = result {
            self.reader = Err(error);
        }
    }

    /// Checks for unfinished syntax. Only a number at the root can still produce a delta at the end of valid
    /// input, and that cannot be an argument object.
    fn finish(&mut self) -> Result<(), JsonError> {
        match &mut self.reader {
            Ok(reader) => reader.finish(|_, _| {}),
            Err(error) => Err(error.clone()),
        }
    }
}

/// Formats the declaration of `tool` in the order of the V15 tool schema, preserving the key order in the parameter
/// schema.
fn format_tool(tool: &Tool) -> Result<String, JsonError> {
    let mut json = String::from(r#"{"type": "#);
    write_string(tool.r#type(), &mut json);
    json.push_str(r#", "function": {"name": "#);
    write_string(tool.name(), &mut json);
    json.push_str(r#", "description": "#);
    write_string(tool.description(), &mut json);
    json.push_str(r#", "parameters": "#);
    tool.parameters().write_json(JsonFormat::Spaced, &mut json)?;
    json.push_str("}}");
    Ok(json)
}

#[cfg(test)]
mod tests {
    use std::env::var;
    use std::path::Path;
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::renderers::conversations::{ToolCall, ToolNamespace, ToolResult, Turn};
    use crate::renderers::json::JsonValue;
    use crate::renderers::responses::{ResponseDelta, ResponseEnd, ResponseTextParser};
    use crate::renderers::tests::{
        CheckedRenderer, TestTokenizer, assert_continued, assert_labels, assert_origins, assert_parsed_regions,
        assert_response_regions, assert_resumed, assert_sampled_response, assert_streamed, object, rendered,
        supervised_tokens, tokens,
    };
    use crate::{HuggingFaceTokenizer, Projection, StreamingProcessor, TekkenTokenizer, TokenizerError};

    use super::*;

    /// Special tokens of the [`TestTokenizer`] of these tests, whose identifiers are 256 onward in this order.
    const SPECIAL_TOKENS: [&str; 16] = [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[THINK]",
        "[/THINK]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
    ];

    /// Model settings block for the default effort.
    const DEFAULT_SETTINGS: &str = "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";

    /// Returns a [`MistralRenderer`] that uses a [`TestTokenizer`] with [`SPECIAL_TOKENS`].
    fn renderer() -> CheckedRenderer<MistralRenderer<TestTokenizer>> {
        CheckedRenderer(MistralRenderer::new(TestTokenizer::new(&SPECIAL_TOKENS), MistralTemplate::V5).unwrap())
    }

    #[test]
    fn test_mistral_template_maximum_sequence_length() {
        assert_eq!(MistralTemplate::V5.maximum_sequence_length(), 1_048_576);
    }

    #[test]
    fn test_mistral_renderer_new() {
        MistralRenderer::new(TestTokenizer::new(&SPECIAL_TOKENS), MistralTemplate::V5).unwrap();

        let special_tokens = SPECIAL_TOKENS.iter().copied().filter(|token| *token != "[ARGS]").collect::<Vec<_>>();
        assert!(matches!(
            MistralRenderer::new(TestTokenizer::new(&special_tokens), MistralTemplate::V5),
            Err(RendererError::MissingSpecialToken { token }) if token == "[ARGS]",
        ));
    }

    #[test]
    fn test_mistral_renderer_tokenizer() {
        assert_eq!(renderer().tokenizer().vocabulary_size(), 272);
    }

    #[test]
    fn test_mistral_renderer_template() {
        assert_eq!(renderer().template(), MistralTemplate::V5);
    }

    #[test]
    fn test_mistral_renderer_maximum_sequence_length() {
        assert_eq!(renderer().maximum_sequence_length(), MistralTemplate::V5.maximum_sequence_length());
    }

    #[test]
    fn test_mistral_renderer_render() {
        // The `chat-v15-default-high` fixture of `mistral-common` at `c248fdd7` supplies the expected text.
        let renderer = renderer();
        let empty = JsonValue::Object(Vec::new());
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "S"),
            Message::text(Role::User, "U1"),
            Message::text(Role::Assistant, "A1")
                .with_tool_call(ToolCall::new("F1", empty.clone()).unwrap().with_id("c1"))
                .with_tool_call(ToolCall::new("F2", empty).unwrap().with_id("c2")),
            Message::new(Role::Tool)
                .with_tool_result(ToolResult::new("R1").with_call_id("c1"))
                .with_tool_result(ToolResult::new("R2").with_call_id("c2")),
            Message::text(Role::Assistant, "A2"),
            Message::text(Role::User, "U2"),
        ]);

        // One message can hold both results, which render like the separate tool messages of the fixture.
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]", false),
                    (DEFAULT_SETTINGS, false),
                    ("[INST]U1[/INST]", false),
                    ("A1[TOOL_CALLS]F1[ARGS]{}[TOOL_CALLS]F2[ARGS]{}</s>", true),
                    ("[TOOL_RESULTS]R1[/TOOL_RESULTS][TOOL_RESULTS]R2[/TOOL_RESULTS]", false),
                    ("A2</s>", true),
                    ("[INST]U2[/INST]", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_mistral_renderer_render_message_order() {
        // The V15 chat API merges the users and orders the results before encoding. The renderer accepts the
        // caller's order and boundaries, like the instruct encoder when given the same messages directly.
        let renderer = renderer();
        let call = |id| ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap().with_id(id);
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "A"),
            Message::text(Role::User, "B"),
            Message::new(Role::Assistant).with_tool_call(call("1")).with_tool_call(call("2")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("second").with_call_id("2")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("first").with_call_id("1")),
        ]);

        let expected = rendered(
            renderer.tokenizer(),
            &[
                ("<s>", false),
                (DEFAULT_SETTINGS, false),
                ("[INST]A[/INST][INST]B[/INST]", false),
                ("[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]{}</s>", true),
                ("[TOOL_RESULTS]second[/TOOL_RESULTS][TOOL_RESULTS]first[/TOOL_RESULTS]", false),
            ],
            Vec::new(),
        );
        assert_eq!(renderer.render(&conversation), expected);
        assert_eq!(renderer.render_prompt(&conversation), expected);
    }

    #[test]
    fn test_mistral_renderer_render_text_parts() {
        // Keep just the Mistral 5 Nano tokens needed to see the merge of `h` and `i` within a single part.
        let special_tokens = SPECIAL_TOKENS
            .iter()
            .zip([1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 17, 18, 34, 35, 36, 37])
            .map(|(content, id)| json!({"id": id, "content": content, "special": true}))
            .collect::<Vec<_>>();
        let definition = json!({
            "added_tokens": special_tokens,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"h": 1104, "i": 1105, "hi": 4420}, "merges": [["h", "i"]]},
        });
        let tokenizer = HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap();
        let renderer = MistralRenderer::new(tokenizer, MistralTemplate::V5).unwrap();

        let conversation = Conversation::new(vec![
            Message::text(Role::System, "h").with_content_part(ContentPart::Text("i".to_string())),
            Message::text(Role::Assistant, "hi"),
        ]);
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render(&conversation).unwrap());
        assert_eq!(aligned.output().rendered().tokens(), &[1, 17, 1104, 1105, 18, 4420, 2]);
        assert_eq!(
            aligned.output().regions().entries(),
            &[
                (2..3, Region::Part { message: 0, part: 0 }),
                (3..4, Region::Part { message: 0, part: 1 }),
                (5..6, Region::Part { message: 1, part: 0 }),
            ],
        );
    }

    #[test]
    fn test_mistral_renderer_render_tools() {
        let renderer = renderer();
        let parameters = object(vec![
            ("type", JsonValue::String("object".to_string())),
            ("properties", object(vec![("city", object(vec![("type", JsonValue::String("string".to_string()))]))])),
        ]);
        let arguments = object(vec![
            ("city", JsonValue::String("Paris".to_string())),
            ("note", JsonValue::String("a,b: \"c\"".to_string())),
            ("detail", JsonValue::Array(vec![JsonValue::Float(1.0), JsonValue::Null])),
        ]);
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "Be brief."),
            Message::text(Role::User, "Paris?"),
            Message::new(Role::Assistant).with_tool_call(ToolCall::new("get_weather", arguments).unwrap()),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("sunny")),
            Message::text(Role::User, "Thanks."),
        ])
        .with_tool(Tool::new("get_weather").with_description("Weather — précis.").with_parameters(parameters))
        .with_tool(
            Tool::new("f")
                .with_description("A \"quote\".")
                .with_type("custom")
                .with_return_schema(object(vec![]))
                .with_defer_loading(true),
        );

        // Tools and settings precede only the first user message, and JSON keeps its key order and Python's spacing.
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]", false),
                    (
                        concat!(
                            r#"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "#,
                            r#""description": "Weather — précis.", "parameters": {"type": "object", "#,
                            r#""properties": {"city": {"type": "string"}}}}}, {"type": "custom", "#,
                            r#""function": {"name": "f", "description": "A \"quote\".", "parameters": {}}}]"#,
                            "[/AVAILABLE_TOOLS]",
                        ),
                        false,
                    ),
                    (DEFAULT_SETTINGS, false),
                    ("[INST]Paris?[/INST]", false),
                    (
                        concat!(
                            r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "note": "a,b: \"c\"", "#,
                            r#""detail": [1.0, null]}</s>"#,
                        ),
                        true,
                    ),
                    ("[TOOL_RESULTS]sunny[/TOOL_RESULTS][INST]Thanks.[/INST]", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_mistral_renderer_render_reasoning_effort() {
        let renderer = renderer();

        // Without user messages, the conversation has no settings.
        assert_eq!(
            renderer.render(&Conversation::new(vec![Message::text(Role::System, "S")])),
            rendered(renderer.tokenizer(), &[("<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]", false)], Vec::new()),
        );

        for effort in ["low", "high", "max"] {
            let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")])
                .with_reasoning_effort(ReasoningEffort::Named(effort.to_string()));
            let settings = format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]");
            assert_eq!(
                renderer.render(&conversation),
                rendered(renderer.tokenizer(), &[(&settings, false), ("[INST]Hi[/INST]", false)], Vec::new()),
                "{effort}",
            );
        }

        // The renderer validates the effort even if there is no user message.
        let effort = ReasoningEffort::Named("medium".to_string());
        assert!(matches!(
            renderer.render(&Conversation::default().with_reasoning_effort(effort)),
            Err(RendererError::InvalidConversation { message })
                if message == "unknown reasoning effort `medium`, expected `low`, `high`, or `max`",
        ));
        assert!(matches!(
            renderer.render(&Conversation::default().with_reasoning_effort(ReasoningEffort::Value(0.5))),
            Err(RendererError::InvalidConversation { message })
                if message == "the Mistral 5 renderer accepts only named reasoning efforts but got `0.5`",
        ));
    }

    #[test]
    fn test_mistral_renderer_render_assistant_messages() {
        let renderer = renderer();
        let tool_call = ToolCall::new("f", object(vec![("x", JsonValue::Integer(1))])).unwrap();
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_reasoning("Think.").with_text("Hi"),
            Message::new(Role::Assistant).with_reasoning("").with_text("Hi"),
            Message::new(Role::Assistant).with_reasoning("Think."),
            Message::text(Role::Assistant, "").with_tool_call(tool_call),
            Message::new(Role::Assistant).with_content_part(ContentPart::Text(String::new())),
        ]);

        // Empty reasoning renders nothing, and every assistant message ends with the stop token.
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<s>", false),
                    ("[THINK]Think.[/THINK]Hi</s>", true),
                    ("Hi</s>", true),
                    ("[THINK]Think.[/THINK]</s>", true),
                    ("[TOOL_CALLS]f[ARGS]{\"x\": 1}</s>", true),
                    ("</s>", true),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_mistral_renderer_render_sampled_tokens() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();

        // The model spells the arguments without the space that the renderer writes after a colon.
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let call = tokens(tokenizer, "[TOOL_CALLS]f[ARGS]{\"x\":1}</s>");
        let conversation = conversation
            .with_message(renderer.parse(&call).unwrap().with_sampled_tokens(call.clone()))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("done")));

        // Each prompt extends the previous prompt and the response that the model sampled from it.
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        assert_sampled_response(&next_prompt, &prompt, &call, 0);
        assert_eq!(next_prompt.sampled_spans().len(), 1);
        assert_eq!(
            &next_prompt.tokens()[prompt.tokens().len() + call.len()..],
            tokens(tokenizer, "[TOOL_RESULTS]done[/TOOL_RESULTS]"),
        );

        let answer = tokens(tokenizer, "Bye</s>");
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(answer.clone()));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &next_prompt, &answer, 1);
        assert_eq!(rendered.sampled_spans().len(), 2);
        assert_eq!(rendered.sampled_spans()[0], next_prompt.sampled_spans()[0]);
        assert_eq!(supervised_tokens(&rendered), [call, answer].concat());
    }

    #[test]
    fn test_mistral_renderer_render_sampled_tokens_malformed() {
        // A malformed call takes precedence over the authored fields and can have a tool result.
        let renderer = renderer();
        let malformed = tokens(renderer.tokenizer(), "[TOOL_CALLS]f[ARGS]{</s>");
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant)
                .with_reasoning("Ignored")
                .with_text("Ignored")
                .with_sampled_tokens(malformed.clone()),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("done")),
        ]);
        let rendered = renderer.render(&conversation).unwrap();
        assert_eq!(supervised_tokens(&rendered), malformed);
        assert_eq!(
            &rendered.tokens()[rendered.sampled_spans()[0].end..],
            tokens(renderer.tokenizer(), "[TOOL_RESULTS]done[/TOOL_RESULTS]"),
        );
    }

    #[test]
    fn test_mistral_renderer_render_sampled_tokens_unfinished() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let sampled = tokens(tokenizer, "[THINK]Hm");
        let conversation =
            conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(sampled.clone()));

        // An unfinished response ends at the last sampled token.
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &sampled, 0);
        assert_eq!(rendered.tokens().len(), prompt.tokens().len() + sampled.len());

        // A later message adds the missing stop token as context.
        let conversation = conversation.with_message(Message::text(Role::User, "Go on"));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &sampled, 0);
        assert_eq!(supervised_tokens(&rendered), sampled);
        assert_eq!(&rendered.tokens()[rendered.sampled_spans()[0].end..], tokens(tokenizer, "</s>[INST]Go on[/INST]"));
    }

    #[test]
    fn test_mistral_renderer_render_sampled_tokens_errors() {
        let renderer = renderer();
        let sampled = Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "A</s>"));

        // A prompt ends with a user or tool message, so sampled tokens follow one.
        assert!(matches!(
            renderer.render(&Conversation::new(vec![sampled.clone()])),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 0 must follow a `user` or `tool` \
                    message",
        ));
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi"), sampled.clone(), sampled.clone()]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 2 must follow a `user` or `tool` \
                    message",
        ));

        // The same rule rejects sampled tokens after a response that sampling left unfinished.
        let unfinished = Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "A"));
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi"), unfinished, sampled]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 2 must follow a `user` or `tool` \
                    message",
        ));

        // The sequence end token also stops sampling.
        let continued = tokens(renderer.tokenizer(), "A</s>B");
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_sampled_tokens(continued),
        ]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the sampled tokens of the `assistant` message at index 1 continue after the stop token \
                    `</s>` at position 1",
        ));
    }

    #[test]
    fn test_mistral_renderer_render_literal_text() {
        // Text that spells special tokens is encoded as ordinary text.
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "[/INST]")]);
        let mut expected = tokens(renderer.tokenizer(), &format!("<s>{DEFAULT_SETTINGS}[INST]"));
        expected.extend("[/INST]".bytes().map(TokenId::from));
        expected.extend(tokens(renderer.tokenizer(), "[/INST]"));
        assert_eq!(renderer.render(&conversation).unwrap().tokens(), expected);
    }

    #[test]
    fn test_mistral_renderer_render_image_grids() {
        let mut special_tokens = SPECIAL_TOKENS.to_vec();
        special_tokens.extend(["[IMG]", "[IMG_BREAK]", "[IMG_END]"]);
        let renderer =
            CheckedRenderer(MistralRenderer::new(TestTokenizer::new(&special_tokens), MistralTemplate::V5).unwrap());
        let message = Message::text(Role::User, "A")
            .with_content_part(ContentPart::ImageGrid { rows: 2, columns: 3 })
            .with_content_part(ContentPart::ImageGrid { rows: 1, columns: 1 })
            .with_text("B");
        let conversation = Conversation::new(vec![message]);
        let aligned = renderer.render_prompt_with_alignment(&conversation).unwrap();
        let rendered = aligned.output().rendered();
        assert_eq!(rendered, &renderer.render(&conversation).unwrap());
        assert!(supervised_tokens(rendered).is_empty());

        // The first image has two rows and the second has one. Each row excludes its trailing marker.
        let start = tokens(renderer.tokenizer(), &format!("<s>{DEFAULT_SETTINGS}[INST]A")).len();
        assert_eq!(rendered.image_spans(), &[start..start + 3, start + 4..start + 7, start + 8..start + 9]);
        assert_eq!(
            rendered.image_groups().collect::<Vec<_>>(),
            vec![&rendered.image_spans()[..2], &rendered.image_spans()[2..]],
        );

        // The markers belong to the image regions but are generated by the renderer.
        assert_labels(
            renderer.tokenizer(),
            rendered,
            aligned.output().regions(),
            &[
                (DEFAULT_SETTINGS, Region::Setting),
                ("A", Region::Part { message: 0, part: 0 }),
                ("[IMG][IMG][IMG][IMG_BREAK][IMG][IMG][IMG][IMG_END]", Region::Part { message: 0, part: 1 }),
                ("[IMG][IMG_END]", Region::Part { message: 0, part: 2 }),
                ("B", Region::Part { message: 0, part: 3 }),
            ],
        );
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                (&format!("<s>{DEFAULT_SETTINGS}[INST]"), &[]),
                ("A[IMG][IMG][IMG]", &[0]),
                ("[IMG_BREAK]", &[]),
                ("[IMG][IMG][IMG]", &[0]),
                ("[IMG_END]", &[]),
                ("[IMG]", &[0]),
                ("[IMG_END]", &[]),
                ("B", &[0]),
                ("[/INST]", &[]),
            ],
        );
    }

    #[test]
    fn test_mistral_renderer_render_missing_image_tokens() {
        // Even a single row requires a tokenizer with all three image tokens.
        let image = ContentPart::ImageGrid { rows: 1, columns: 1 };
        let conversation = Conversation::new(vec![Message::new(Role::User).with_content_part(image)]);
        let mut special_tokens = SPECIAL_TOKENS.to_vec();
        for token in ["[IMG]", "[IMG_BREAK]", "[IMG_END]"] {
            let renderer = MistralRenderer::new(TestTokenizer::new(&special_tokens), MistralTemplate::V5).unwrap();
            assert_eq!(
                renderer.render(&conversation),
                Err(RendererError::MissingSpecialToken { token: token.to_string() }),
            );
            special_tokens.push(token);
        }
    }

    #[test]
    fn test_mistral_renderer_render_errors() {
        let renderer = renderer();

        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")])
            .with_tool(ToolNamespace::new("files").with_tool(Tool::new("read")));
        assert_eq!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation {
                message: "the Mistral 5 format has no tool namespaces".to_string(),
            }),
        );

        for message in [Message::new(Role::Developer), Message::text(Role::Developer, "A")] {
            assert!(matches!(
                renderer.render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation { message })
                    if message == "the Mistral 5 format has no developer messages",
            ));
        }

        // Only image grids have a representation, and only in user messages.
        let image = ContentPart::ImageGrid { rows: 1, columns: 1 };
        for (message, position) in [
            (Message::new(Role::System).with_content_part(image.clone()), "system messages"),
            (Message::new(Role::Assistant).with_content_part(image.clone()), "assistant messages"),
            (Message::new(Role::Tool).with_tool_result(ToolResult::new(vec![image])), "tool results"),
        ] {
            assert_eq!(
                renderer.render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation {
                    message: format!("the Mistral 5 format has no media in {position}"),
                }),
            );
        }
        let flat_image = ContentPart::Image { token_count: 1 };
        for part in [flat_image, ContentPart::Audio { token_count: 1 }, ContentPart::video(1, [Duration::ZERO])] {
            let message = Message::text(Role::User, "Look.").with_content_part(part);
            assert!(matches!(
                renderer.render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation { message })
                    if message == "Mistral 5 user messages accept only text and image grids",
            ));
        }

        // An empty string contributes no content to an assistant message.
        assert!(matches!(
            renderer.render(&Conversation::new(vec![Message::new(Role::Assistant).with_reasoning("").with_text("")])),
            Err(RendererError::InvalidConversation { message })
                if message == "`assistant` messages must have reasoning, content or tool calls",
        ));

        // The arguments of a call have no end, so only another call can follow it.
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        for message in [
            Message::new(Role::Assistant).with_tool_call(call.clone()).with_text("A"),
            Message::new(Role::Assistant).with_tool_call(call).with_reasoning("A"),
        ] {
            assert!(matches!(
                renderer.render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation { message })
                    if message == "the Mistral 5 format has no text or reasoning after a tool call of the same message",
            ));
        }
        let message = Message::new(Role::Assistant).with_commentary("A");
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message }) if message == "the Mistral 5 format has no commentary",
        ));
        let message = Message::new(Role::Tool).with_tool_result(ToolResult::new(JsonValue::Null));
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "the Mistral 5 format has no JSON tool results",
        ));

        // Non-finite numbers cannot be serialized as JSON arguments.
        let arguments = object(vec![("x", JsonValue::Float(f64::INFINITY))]);
        let message = Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", arguments).unwrap());
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::Json(JsonError::Invalid { message }))
                if message == "cannot serialize the non-finite float `inf`",
        ));
    }

    #[test]
    fn test_mistral_renderer_render_with_alignment() {
        let renderer = renderer();
        let call = ToolCall::new("f", object(vec![("k", JsonValue::Integer(1))])).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "a").with_content_part(ContentPart::Text("b".to_string())),
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_reasoning("Hm").with_text("C").with_tool_call(call),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("x")),
            Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "D")),
            Message::text(Role::User, "E"),
        ])
        .with_tool(Tool::new("f"))
        .with_tool(Tool::new("g"));
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render(&conversation).unwrap());

        let f = r#"{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}"#;
        let g = r#"{"type": "function", "function": {"name": "g", "description": "", "parameters": {}}}"#;
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                ("<s>[SYSTEM_PROMPT]", &[]),
                ("ab", &[0]),
                (
                    &format!("[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{f}, {g}][/AVAILABLE_TOOLS]{DEFAULT_SETTINGS}[INST]"),
                    &[],
                ),
                ("Hi", &[1]),
                ("[/INST][THINK]", &[]),
                ("Hm", &[2]),
                ("[/THINK]", &[]),
                ("C", &[2]),
                ("[TOOL_CALLS]", &[]),
                ("f", &[2]),
                ("[ARGS]", &[]),
                (r#"{"k": 1}"#, &[2]),
                ("</s>[TOOL_RESULTS]", &[]),
                ("x", &[3]),
                ("[/TOOL_RESULTS]", &[]),
                ("D", &[4]),
                ("</s>[INST]", &[]),
                ("E", &[5]),
                ("[/INST]", &[]),
            ],
        );

        // Every message is a turn. The turn of the sampled response includes the end that the format supplies.
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                ("[SYSTEM_PROMPT]ab[/SYSTEM_PROMPT]", Turn::new(0, vec![0])),
                ("[INST]Hi[/INST]", Turn::new(1, vec![1])),
                (r#"[THINK]Hm[/THINK]C[TOOL_CALLS]f[ARGS]{"k": 1}</s>"#, Turn::new(2, vec![2])),
                ("[TOOL_RESULTS]x[/TOOL_RESULTS]", Turn::new(3, vec![3])),
                ("D</s>", Turn::new(4, vec![4])),
                ("[INST]E[/INST]", Turn::new(5, vec![5])),
            ],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[
                ("a", Region::Part { message: 0, part: 0 }),
                ("b", Region::Part { message: 0, part: 1 }),
                (f, Region::ToolDeclaration { tool: 0 }),
                (g, Region::ToolDeclaration { tool: 1 }),
                (DEFAULT_SETTINGS, Region::Setting),
                ("Hi", Region::Part { message: 1, part: 0 }),
                ("[THINK]Hm[/THINK]", Region::Part { message: 2, part: 0 }),
                ("C", Region::Part { message: 2, part: 1 }),
                (r#"[TOOL_CALLS]f[ARGS]{"k": 1}"#, Region::Part { message: 2, part: 2 }),
                ("[TOOL_RESULTS]x[/TOOL_RESULTS]", Region::Part { message: 3, part: 0 }),
                ("E", Region::Part { message: 5, part: 0 }),
            ],
        );
    }

    #[test]
    fn test_mistral_renderer_render_prompt() {
        // The model samples its response right after the last user or tool message.
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        assert_eq!(
            renderer.render_prompt(&conversation),
            rendered(renderer.tokenizer(), &[(&format!("<s>{DEFAULT_SETTINGS}[INST]Hi[/INST]"), false)], Vec::new()),
        );

        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", object(vec![])).unwrap()))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("done")));
        assert_eq!(renderer.render_prompt(&conversation), Ok(renderer.render(&conversation).unwrap()));
    }

    #[test]
    #[ignore = "requires a Mistral 5 Nano tokenizer in `RYFT_MISTRAL_5_RELEASE_DIRECTORY`"]
    fn test_mistral_renderer_render_prompt_release_parity() {
        let directory = var("RYFT_MISTRAL_5_RELEASE_DIRECTORY").unwrap();
        let tokenizer = TekkenTokenizer::from_file(Path::new(&directory).join("tekken.json")).unwrap();
        let renderer = CheckedRenderer(MistralRenderer::new(tokenizer, MistralTemplate::V5).unwrap());

        // V15 prompts from `mistral-common` 1.13.1 with the release at `001e8a39c5a0` and high reasoning effort.
        let prefix = &[1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3][..];
        for (rows, columns, expected) in [
            (1, 1, &[10, 13][..]),
            (1, 3, &[10, 10, 10, 13]),
            (3, 1, &[10, 12, 10, 12, 10, 13]),
            (2, 3, &[10, 10, 10, 12, 10, 10, 10, 13]),
            (3, 2, &[10, 10, 12, 10, 10, 12, 10, 10, 13]),
        ] {
            let image = ContentPart::ImageGrid { rows, columns };
            let conversation = Conversation::new(vec![Message::new(Role::User).with_content_part(image.clone())]);
            assert_eq!(renderer.render_prompt(&conversation).unwrap().tokens(), [prefix, expected, &[4]].concat());

            let message = Message::text(Role::User, "A").with_content_part(image).with_text("B");
            let conversation = Conversation::new(vec![message]);
            assert_eq!(
                renderer.render_prompt(&conversation).unwrap().tokens(),
                [prefix, &[1065], expected, &[1066, 4]].concat(),
            );
        }
    }

    #[test]
    fn test_mistral_renderer_render_prompt_incomplete_sampled_tokens() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let response = "[THINK]Hm[/THINK]A[TOOL_CALLS]f[ARGS]{}</s>";
        assert_resumed(&renderer, &conversation, &tokens(renderer.tokenizer(), response));
    }

    #[test]
    fn test_mistral_renderer_render_prompt_incomplete_message() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let assistant = Message::new(Role::Assistant);
        let call = ToolCall::new("f", object(vec![])).unwrap();
        for (message, expected) in [
            (assistant.clone().with_reasoning("Hm"), "[THINK]Hm"),
            (assistant.clone().with_reasoning(""), "[THINK]"),
            (assistant.clone().with_reasoning("Hm").with_text("The answer is"), "[THINK]Hm[/THINK]The answer is"),
            (assistant.clone().with_text("A").with_tool_call(call), "A[TOOL_CALLS]f[ARGS]{}"),
            // Only a string without other parts loses its trailing spaces, like a prefix message in `mistral-common`.
            (assistant.clone().with_text("A  "), "A"),
            (assistant.clone().with_reasoning("Hm").with_text("A  "), "[THINK]Hm[/THINK]A  "),
            (assistant.with_content_part(ContentPart::Text("A  ".to_string())), "A  "),
        ] {
            assert_continued(&renderer, renderer.tokenizer(), &conversation, message, expected);
        }
    }

    #[test]
    fn test_mistral_renderer_render_prompt_errors() {
        let renderer = renderer();

        // A valid conversation can end somewhere the model cannot start sampling.
        assert!(matches!(
            renderer.render_prompt(&Conversation::default()),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt must end with a `user` or `tool` message or an incomplete message",
        ));
        let conversation =
            Conversation::new(vec![Message::text(Role::User, "Hi"), Message::text(Role::Assistant, "A")]);
        assert!(matches!(
            renderer.render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt must end with a `user` or `tool` message or an incomplete message",
        ));

        // An incomplete message is a response, which cannot start the conversation.
        let conversation = Conversation::new(vec![Message::text(Role::Assistant, "A").with_is_complete(false)]);
        assert!(matches!(
            renderer.render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 0 must follow a `user` or `tool` \
                    message",
        ));

        // Message validation takes precedence over the prompt ending.
        let conversation = Conversation::new(vec![
            Message::new(Role::User).with_reasoning("Hmm.").with_text("Hi"),
            Message::text(Role::Assistant, "A"),
        ]);
        assert!(matches!(
            renderer.render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the `user` message at index 0 cannot have reasoning",
        ));
    }

    #[test]
    fn test_mistral_renderer_render_prompt_with_alignment() {
        // The format has no generation prefix, so a valid prompt has the same tokens and labels as the conversation.
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let aligned = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output(), renderer.render_with_alignment(&conversation).unwrap().output());
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[(&format!("<s>{DEFAULT_SETTINGS}[INST]"), &[]), ("Hi", &[0]), ("[/INST]", &[])],
        );

        let conversation = conversation.with_message(Message::text(Role::Assistant, "Yes"));
        assert!(matches!(
            renderer.render_prompt_with_alignment(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt must end with a `user` or `tool` message or an incomplete message",
        ));
    }

    #[test]
    fn test_mistral_renderer_stop_tokens() {
        let renderer = renderer();
        assert_eq!(renderer.stop_tokens(), &[renderer.tokenizer().token_id("</s>").unwrap()]);
    }

    #[test]
    fn test_mistral_renderer_parse() {
        let renderer = renderer();

        // Rendering and then parsing an assistant message round trips, with or without the stop token.
        let arguments = object(vec![
            ("city", JsonValue::String("Tokyo".to_string())),
            ("nested", object(vec![("b", JsonValue::Array(vec![JsonValue::Float(1.0)])), ("a", JsonValue::Null)])),
        ]);
        let message = Message::new(Role::Assistant)
            .with_reasoning("Let me check.")
            .with_text("Checking.")
            .with_tool_call(ToolCall::new("get_weather", arguments).unwrap())
            .with_tool_call(ToolCall::new("get_time", JsonValue::Object(Vec::new())).unwrap());
        let rendered = renderer.render(&Conversation::new(vec![message.clone()])).unwrap();
        let sampled = supervised_tokens(&rendered);
        assert_eq!(renderer.parse(&sampled), Ok(message.clone()));
        assert_eq!(renderer.parse(&sampled[..sampled.len() - 1]), Ok(message));

        // Empty input and a lone stop token have the same structured interpretation.
        assert_eq!(renderer.parse(&[]), Ok(Message::new(Role::Assistant)));
        assert_eq!(renderer.parse(&tokens(renderer.tokenizer(), "</s>")), Ok(Message::new(Role::Assistant)));

        // An explicit empty reasoning block survives parsing.
        assert_eq!(
            renderer.parse(&tokens(renderer.tokenizer(), "[THINK][/THINK]Hi")),
            Ok(Message::new(Role::Assistant).with_reasoning("").with_text("Hi")),
        );
    }

    #[test]
    fn test_mistral_renderer_parse_errors() {
        let renderer = renderer();

        // The sequence end token must be last.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "</s>x")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token at position 1 after the stop token",
        ));

        // Reasoning must end before the next block.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[THINK]a")),
            Err(RendererError::MalformedResponse { message })
                if message == "the reasoning at position 0 ends without `[/THINK]`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[THINK]a[INST]")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected control token at position 2",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "a[/THINK]b")),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected control token at position 1",
        ));

        // A tool call has a name followed by an arguments block.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[TOOL_CALLS]f")),
            Err(RendererError::MalformedResponse { message })
                if message == "the tool call at position 0 ends without `[ARGS]`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[TOOL_CALLS]f[TOOL_CALLS]")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected control token at position 2",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[TOOL_CALLS]f[ARGS]{}[INST]")),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected control token at position 5",
        ));

        // The arguments must form a single JSON object.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[TOOL_CALLS]f[ARGS]{")),
            Err(RendererError::MalformedResponse { message })
                if message == "the arguments of the tool call at position 0 are not valid: invalid JSON: unexpected \
                end of input at byte 1",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[TOOL_CALLS]f[ARGS][]")),
            Err(RendererError::MalformedResponse { message })
                if message == "the arguments of the tool call at position 0 must be a JSON object",
        ));

        assert!(matches!(
            renderer.parse(&[999]),
            Err(RendererError::Tokenizer(TokenizerError::Decoding { message }))
                if message == "unknown token identifier 999",
        ));
    }

    #[test]
    fn test_mistral_renderer_parse_with_regions() {
        let call = ToolCall::new("f", object(vec![("x", JsonValue::Integer(1))])).unwrap();
        let message = Message::new(Role::Assistant)
            .with_reasoning("Hm.")
            .with_text("Hi")
            .with_tool_call(call.clone())
            .with_tool_call(call);
        assert_parsed_regions(&renderer(), &message);

        // Text and reasoning can alternate.
        let message = Message::text(Role::Assistant, "A")
            .with_reasoning("B")
            .with_reasoning("C")
            .with_text("D")
            .with_reasoning("E");
        assert_parsed_regions(&renderer(), &message);

        // An empty response has no regions, even if it has a stop token.
        assert_response_regions(&renderer(), renderer().tokenizer(), "</s>", &[]);
    }

    #[test]
    fn test_mistral_response_format() {
        let call = ToolCall::new("q", object(vec![("é", JsonValue::String("q".to_string()))])).unwrap();
        let message = Message::text(Role::Assistant, "qé")
            .with_reasoning("é q")
            .with_reasoning("")
            .with_text("q")
            .with_tool_call(call.clone())
            .with_tool_call(call);
        assert_streamed(
            renderer().tokenizer(),
            MistralResponseFormat::default(),
            "qé[THINK]é q[/THINK][THINK][/THINK]q[TOOL_CALLS]q[ARGS]{\"é\": \"q\"}\
            [TOOL_CALLS]q[ARGS]{\"é\": \"q\"}</s>",
            &message,
            &[
                ToolCallDelta::Name("q".to_string()),
                ToolCallDelta::Argument("é".to_string()),
                ToolCallDelta::Value(ValueDelta::StringStart),
                ToolCallDelta::Value(ValueDelta::StringContent("q".to_string())),
                ToolCallDelta::Value(ValueDelta::StringEnd),
            ],
        );
    }

    #[test]
    fn test_mistral_response_format_process() {
        let mut parser = ResponseTextParser::new(MistralResponseFormat::default());
        let start = ResponseDelta::PartStart(ResponsePartKind::ToolCall);
        assert_eq!(parser.process("[TOOL_CALLS]look").unwrap(), [start]);
        assert_eq!(
            parser.process(r#"up[ARGS] {"k":[-1.20e"#).unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Name("lookup".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("k".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::ArrayStart)),
            ],
        );
        assert!(parser.process("3").unwrap().is_empty());
        assert_eq!(
            parser.process(r#","A"#).unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Number("-1.20e3".to_string()))),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringStart)),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("A".to_string()))),
            ],
        );
        assert_eq!(
            parser.process(r#""]}"#).unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringEnd)),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::ArrayEnd)),
            ],
        );

        // Even when the object has closed, the call can still be followed by invalid input.
        assert_eq!(
            parser.finish("").unwrap(),
            [ResponseDelta::PartEnd, ResponseDelta::End(ResponseEnd::Interrupted { tool_name: None })],
        );
    }

    #[test]
    fn test_mistral_response_format_process_quoted_markers() {
        let response = r#"[TOOL_CALLS]f[ARGS]{"note":"[ARGS]\"</s>"}</s>"#;
        let mut parser = ResponseTextParser::new(MistralResponseFormat::default());
        let (prefix, rest) = response.split_at(response.find("</s>").unwrap() + 3);
        let deltas = parser.process(prefix).unwrap();
        assert_eq!(
            deltas.last(),
            Some(&ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("</s".to_string())))),
        );
        assert_eq!(
            parser.finish(rest).unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent(">".to_string()))),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringEnd)),
                ResponseDelta::PartEnd,
                ResponseDelta::End(ResponseEnd::Stop),
            ],
        );

        let renderer = renderer();
        let response = tokens(renderer.tokenizer(), response);
        assert!(matches!(
            renderer.parse(&response),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected control token at position 12",
        ));
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_mistral_response_format_process_escaped_origins() {
        let response = r#"[TOOL_CALLS]f[ARGS]{"k":"\u0041\uD834\uDD1E!"}</s>"#;
        for split in 0..=response.len() {
            let mut origins = None;
            let mut content = None;
            let parser = ResponseTextParser::new(MistralResponseFormat::default());
            let mut stream = parser.with_content_alignment(&mut origins, &mut content);
            let mut deltas = stream.process(&response[..split]).unwrap();
            deltas.extend(stream.finish(&response[split..]).unwrap());
            assert_eq!(
                deltas[4..6],
                [
                    ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("A".to_string()))),
                    ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("𝄞".to_string()))),
                ],
            );

            let origins = origins.unwrap();
            assert_eq!(origins.sources(&[1..2]), Ok(vec![12..13]));
            assert_eq!(origins.sources(&[2..3]), Ok(vec![20..23]));
            assert_eq!(origins.sources(&[4..5]), Ok(vec![25..31]));
            assert_eq!(origins.sources(&[5..6]), Ok(vec![31..43]));
            assert_eq!(origins.targets(&[25..30], Projection::Contained), Ok(vec![]));
            assert_eq!(origins.targets(&[25..30], Projection::Overlapping), Ok(vec![4..5]));
            assert_eq!(origins.has_generated_part(4), Ok(false));
            assert_eq!(origins.target_boundaries(25), Ok(vec![4]));
            assert_eq!(origins.target_boundaries(26), Ok(vec![]));
            assert_eq!(origins.source_boundaries(5), Ok(vec![31]));

            // The four bytes of a supplementary character share the complete pair of surrogate escapes.
            let content = content.unwrap();
            assert_eq!(content.sources(&[2..3]), Ok(vec![31..43]));
            assert_eq!(content.source_boundaries(2), Ok(vec![]));
            assert_eq!(content.target_boundaries(37), Ok(vec![]));
        }
    }

    #[test]
    fn test_mistral_response_format_finish() {
        let parser = ResponseTextParser::new(MistralResponseFormat::default());
        assert_eq!(
            parser.finish("[TOOL_CALLS]look[AR").unwrap(),
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::End(ResponseEnd::Interrupted { tool_name: Some("look".to_string()) }),
            ],
        );
    }
}
