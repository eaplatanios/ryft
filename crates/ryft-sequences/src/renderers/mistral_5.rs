//! [`Mistral5Renderer`] implements [`Renderer`] for Mistral 5 with a limit of [`MAXIMUM_SEQUENCE_LENGTH`] tokens.

use std::slice::from_ref;

use crate::renderers::json::{JsonError, JsonFormat, JsonValue, write_string};
use crate::renderers::{
    AnnotatedConversation, ContentPart, Conversation, Message, Messages, ReasoningEffort, Region, RenderedConversation,
    RenderedConversationBuilder, Renderer, RendererError, Role, Tool, ToolCall, describe_token, next_special_token,
    special_token, tokens_before_stop_token, validate_message_fields,
};
use crate::{Annotations, Processed, SpecialTokenDecoding, TokenId, Tokenizer, Tokens};

// TODO(eaplatanios): Review this module.

/// Context length of Mistral 5 Nano in tokens, which bounds the conversations that a [`Mistral5Renderer`] renders.
pub const MAXIMUM_SEQUENCE_LENGTH: usize = 1_048_576;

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
///   - A system message is `[SYSTEM_PROMPT]` text `[/SYSTEM_PROMPT]`.
///   - The first user message is preceded by `[AVAILABLE_TOOLS]` tools `[/AVAILABLE_TOOLS]` if the conversation
///     declares tools, and then by `[MODEL_SETTINGS]{"reasoning_effort": "{effort}"}[/MODEL_SETTINGS]`. The tools are a
///     JSON array of objects with the keys `type` and `function`, whose value has the keys `name`, `description` and
///     `parameters`. The effort is `high` by default, and the other named efforts are `low` and `max`. Numeric efforts
///     are not supported. A conversation without user messages has neither block.
///   - Every user message is `[INST]` text `[/INST]`.
///   - An assistant message starts with `[THINK]` reasoning `[/THINK]` if its reasoning is not empty, continues with
///     its text and with `[TOOL_CALLS]` name `[ARGS]` arguments for each tool call, and ends with `</s>`, which is also
///     the stop token. It must have reasoning, content or tool calls. An empty [`Message::text`] string counts as
///     absent, but an explicit empty [`ContentPart::Text`] counts as a part and can produce just `</s>`.
///   - A tool message is `[TOOL_RESULTS]` text `[/TOOL_RESULTS]`.
///
/// The format omits author names and tool call identifiers. The renderer accepts calls without identifiers and
/// preserves the order and boundaries of messages. Apply any `mistral-common` normalization (e.g., merging consecutive
/// messages of the same role or reordering tool results) before rendering. The renderer rejects media parts because
/// Mistral images need row break tokens that [`ContentPart::Image`] cannot express. [`JsonFormat::Spaced`] preserves
/// the insertion order of keys and uses the default separators of Python's `json.dumps` with `ensure_ascii=False`.
///
/// The supervision mask is `true` for exactly the tokens of assistant messages, through `</s>`. The model samples its
/// response right after the last message, so [`Renderer::render_prompt`] requires a conversation that ends with a user
/// or tool message.
///
/// # Sampled Tokens
///
/// An assistant message with [sampled tokens](Message::with_sampled_tokens) must follow a user or tool message. Its
/// tokens take the place of everything that the format renders for an assistant message, including `</s>`. If sampling
/// ended before `</s>` and another message follows, the renderer appends `</s>` as context.
///
/// # Parsing
///
/// [`Renderer::parse`] reads an optional leading `[THINK]` reasoning `[/THINK]` span, then text, then any number of
/// `[TOOL_CALLS]` name `[ARGS]` arguments blocks, until the end of the tokens or `</s>`. The span forms the reasoning
/// of the message, non-empty text becomes a text part, and each block becomes a tool call whose arguments must be a
/// JSON object. A lone `</s>` parses as an empty assistant message. Use [`Message::with_sampled_tokens`] to retain that
/// response for the next prompt.
#[derive(Clone, Debug)]
pub struct Mistral5Renderer<T: Tokenizer> {
    /// Tokenizer of the model.
    tokenizer: T,

    /// Identifiers of the special tokens of the format.
    special_tokens: Mistral5SpecialTokens,
}

impl<T: Tokenizer> Mistral5Renderer<T> {
    /// Creates a [`Mistral5Renderer`] that uses `tokenizer`.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MissingSpecialToken`] if `tokenizer` lacks a special token of the format.
    pub fn new(tokenizer: T) -> Result<Self, RendererError> {
        let special_tokens = Mistral5SpecialTokens {
            sequence_start: special_token(&tokenizer, "<s>")?,
            sequence_end: special_token(&tokenizer, "</s>")?,
            instruction_start: special_token(&tokenizer, "[INST]")?,
            instruction_end: special_token(&tokenizer, "[/INST]")?,
            available_tools_start: special_token(&tokenizer, "[AVAILABLE_TOOLS]")?,
            available_tools_end: special_token(&tokenizer, "[/AVAILABLE_TOOLS]")?,
            tool_results_start: special_token(&tokenizer, "[TOOL_RESULTS]")?,
            tool_results_end: special_token(&tokenizer, "[/TOOL_RESULTS]")?,
            tool_calls: special_token(&tokenizer, "[TOOL_CALLS]")?,
            arguments: special_token(&tokenizer, "[ARGS]")?,
            system_prompt_start: special_token(&tokenizer, "[SYSTEM_PROMPT]")?,
            system_prompt_end: special_token(&tokenizer, "[/SYSTEM_PROMPT]")?,
            think_start: special_token(&tokenizer, "[THINK]")?,
            think_end: special_token(&tokenizer, "[/THINK]")?,
            model_settings_start: special_token(&tokenizer, "[MODEL_SETTINGS]")?,
            model_settings_end: special_token(&tokenizer, "[/MODEL_SETTINGS]")?,
        };

        Ok(Self { tokenizer, special_tokens })
    }

    /// Returns the tokenizer of this renderer.
    #[inline]
    pub fn tokenizer(&self) -> &T {
        &self.tokenizer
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

        rendering.push_tokens(&[special_tokens.sequence_start])?;

        let messages = conversation.messages();
        let mut settings_pending = true;
        for (index, message) in messages.iter().enumerate() {
            validate_message_fields(message)?;

            // The tool declarations and the settings are blocks of their own before the first user turn.
            if settings_pending && message.role() == Role::User {
                if !conversation.tools().is_empty() {
                    rendering.push_tokens(&[special_tokens.available_tools_start])?;
                    rendering.push_text("[", None);
                    for (tool_index, tool) in conversation.tools().iter().enumerate() {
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
                Role::User => {
                    self.render_block(
                        rendering,
                        special_tokens.instruction_start,
                        message,
                        index,
                        special_tokens.instruction_end,
                    )?;
                }
                Role::Assistant => match message.sampled_tokens() {
                    Some(tokens) => {
                        // The model samples a response only where a prompt can end.
                        let previous = index.checked_sub(1).map(|previous| messages[previous].role());
                        if !matches!(previous, Some(Role::User | Role::Tool)) {
                            return Err(RendererError::InvalidConversation {
                                message: format!(
                                    "the sampled tokens of the `assistant` message at index {index} must follow a \
                                    `user` or `tool` message",
                                ),
                            });
                        }

                        // A response that sampling left unfinished gets its end as context before a later message.
                        let stop_token = rendering.push_sampled_tokens(tokens, self.stop_tokens(), index)?;
                        if stop_token.is_none() && index + 1 < messages.len() {
                            rendering.push_tokens(&[special_tokens.sequence_end])?;
                        }
                    }
                    None => self.render_assistant_message(rendering, message, index)?,
                },
                Role::Tool => {
                    rendering.begin_region(Region::ToolResult { message: index });
                    self.render_block(
                        rendering,
                        special_tokens.tool_results_start,
                        message,
                        index,
                        special_tokens.tool_results_end,
                    )?;
                    rendering.end_region();
                }
            }
            rendering.end_turn();
        }

        if prompt && !matches!(messages.last().map(Message::role), Some(Role::User | Role::Tool)) {
            return Err(RendererError::InvalidConversation {
                message: "a prompt must end with a `user` or `tool` message".to_string(),
            });
        }
        Ok(())
    }

    /// Appends `start`, the text parts of `message`, whose index is `index`, and `end` to `rendering`.
    fn render_block(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        start: TokenId,
        message: &Message,
        index: usize,
        end: TokenId,
    ) -> Result<(), RendererError> {
        rendering.push_tokens(&[start])?;
        self.render_content(rendering, message, index)?;
        rendering.push_tokens(&[end])
    }

    /// Appends the text parts of `message`, whose index is `index`, to `rendering`, encoding each part on its own.
    fn render_content(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        message: &Message,
        index: usize,
    ) -> Result<(), RendererError> {
        for (part_index, part) in message.content().iter().enumerate() {
            match part {
                ContentPart::Text(text) => {
                    rendering.push_content(text, index, part_index);
                    rendering.end_fragment()?;
                }
                ContentPart::Image { .. } | ContentPart::Audio { .. } | ContentPart::Video { .. } => {
                    return Err(RendererError::InvalidConversation {
                        message: "the Mistral 5 renderer accepts only text".to_string(),
                    });
                }
            }
        }
        Ok(())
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
        let reasoning = message.reasoning().unwrap_or_default();
        let empty_content = message.content().is_empty() || message.string_content() == Some("");
        if reasoning.is_empty() && empty_content && message.tool_calls().is_empty() {
            return Err(RendererError::InvalidConversation {
                message: "`assistant` messages must have reasoning, content or tool calls".to_string(),
            });
        }

        rendering.set_supervised(true);
        if !reasoning.is_empty() {
            rendering.begin_region(Region::Reasoning { message: index });
            rendering.push_tokens(&[special_tokens.think_start])?;
            rendering.push_text(reasoning, Some(index));
            rendering.push_tokens(&[special_tokens.think_end])?;
            rendering.end_region();
        }

        self.render_content(rendering, message, index)?;

        for (call_index, tool_call) in message.tool_calls().iter().enumerate() {
            rendering.begin_region(Region::ToolCall { message: index, call: call_index });
            rendering.push_tokens(&[special_tokens.tool_calls])?;
            rendering.push_text(tool_call.name(), Some(index));
            rendering.push_tokens(&[special_tokens.arguments])?;
            rendering.push_text(&tool_call.arguments().to_json(JsonFormat::Spaced)?, Some(index));
            rendering.end_region();
        }

        rendering.push_tokens(&[special_tokens.sequence_end])?;
        rendering.set_supervised(false);
        Ok(())
    }
}

impl<T: Tokenizer> Renderer for Mistral5Renderer<T> {
    #[inline]
    fn maximum_sequence_length(&self) -> usize {
        MAXIMUM_SEQUENCE_LENGTH
    }

    fn render(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
        let mut rendering = RenderedConversationBuilder::new(&self.tokenizer, self.maximum_sequence_length());
        self.render_turns(&mut rendering, conversation, false)?;
        rendering.finish()
    }

    fn render_with_alignment(
        &self,
        conversation: &Conversation,
    ) -> Result<Processed<Messages, Tokens, AnnotatedConversation>, RendererError> {
        let capacity = self.maximum_sequence_length();
        let mut rendering = RenderedConversationBuilder::with_alignment(&self.tokenizer, capacity, conversation);
        self.render_turns(&mut rendering, conversation, false)?;
        rendering.finish_with_alignment()
    }

    fn render_prompt(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
        let mut rendering = RenderedConversationBuilder::new(&self.tokenizer, self.maximum_sequence_length());
        self.render_turns(&mut rendering, conversation, true)?;
        rendering.finish()
    }

    fn render_prompt_with_alignment(
        &self,
        conversation: &Conversation,
    ) -> Result<Processed<Messages, Tokens, AnnotatedConversation>, RendererError> {
        let capacity = self.maximum_sequence_length();
        let mut rendering = RenderedConversationBuilder::with_alignment(&self.tokenizer, capacity, conversation);
        self.render_turns(&mut rendering, conversation, true)?;
        rendering.finish_with_alignment()
    }

    #[inline]
    fn stop_tokens(&self) -> &[TokenId] {
        from_ref(&self.special_tokens.sequence_end)
    }

    fn parse_with_regions(&self, tokens: &[TokenId]) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        let special_tokens = &self.special_tokens;
        let extent = tokens.len();
        let tokens = tokens_before_stop_token(&self.tokenizer, tokens, self.stop_tokens())?;

        let mut message = Message::new(Role::Assistant);
        let mut regions = Vec::new();
        let mut position = 0;
        if tokens.first() == Some(&special_tokens.think_start) {
            position = next_special_token(&self.tokenizer, tokens, 1);
            match tokens.get(position) {
                Some(token) if *token == special_tokens.think_end => {}
                Some(token) => {
                    return Err(RendererError::MalformedResponse {
                        message: format!(
                            "expected `[/THINK]` at position {position} but found {}",
                            describe_token(&self.tokenizer, *token),
                        ),
                    });
                }
                None => {
                    return Err(RendererError::MalformedResponse {
                        message: "the reasoning at position 0 ends without `[/THINK]`".to_string(),
                    });
                }
            }
            message = message.with_reasoning(self.tokenizer.decode(&tokens[1..position], SpecialTokenDecoding::Keep)?);
            position += 1;
            regions.push((0..position, Region::Reasoning { message: 0 }));
        }

        let text_end = next_special_token(&self.tokenizer, tokens, position);
        let text = self.tokenizer.decode(&tokens[position..text_end], SpecialTokenDecoding::Keep)?;
        if !text.is_empty() {
            message = message.with_content_part(ContentPart::Text(text));
            regions.push((position..text_end, Region::Content { message: 0, part: 0 }));
        }

        position = text_end;
        while position < tokens.len() {
            let call_start = position;
            if tokens[position] != special_tokens.tool_calls {
                return Err(RendererError::MalformedResponse {
                    message: format!(
                        "unexpected token {} at position {position}",
                        describe_token(&self.tokenizer, tokens[position]),
                    ),
                });
            }

            let name_end = next_special_token(&self.tokenizer, tokens, position + 1);
            match tokens.get(name_end) {
                Some(token) if *token == special_tokens.arguments => {}
                Some(token) => {
                    return Err(RendererError::MalformedResponse {
                        message: format!(
                            "expected `[ARGS]` at position {name_end} but found {}",
                            describe_token(&self.tokenizer, *token),
                        ),
                    });
                }
                None => {
                    return Err(RendererError::MalformedResponse {
                        message: format!("the tool call at position {call_start} ends without `[ARGS]`"),
                    });
                }
            }
            let name = self.tokenizer.decode(&tokens[position + 1..name_end], SpecialTokenDecoding::Keep)?;

            position = next_special_token(&self.tokenizer, tokens, name_end + 1);
            let arguments = self.tokenizer.decode(&tokens[name_end + 1..position], SpecialTokenDecoding::Keep)?;
            let arguments = JsonValue::parse(&arguments).map_err(|error| RendererError::MalformedResponse {
                message: format!("the arguments of the tool call at position {call_start} are not valid: {error}"),
            })?;
            let call = ToolCall::new(name, arguments).map_err(|_| RendererError::MalformedResponse {
                message: format!("the arguments of the tool call at position {call_start} must be a JSON object"),
            })?;
            regions.push((call_start..position, Region::ToolCall { message: 0, call: message.tool_calls().len() }));
            message = message.with_tool_call(call);
        }

        Ok(message.into_parsed(extent, regions))
    }
}

/// Identifiers of the special tokens of the Mistral 5 format.
#[derive(Copy, Clone, Debug)]
struct Mistral5SpecialTokens {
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

    /// Token that starts tool messages, `[TOOL_RESULTS]`.
    tool_results_start: TokenId,

    /// Token that ends tool messages, `[/TOOL_RESULTS]`.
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
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::renderers::Turn;
    use crate::renderers::tests::{
        CheckedRenderer, TestTokenizer, assert_labels, assert_origins, assert_parsed_regions, assert_response_regions,
        assert_sampled_response, object, rendered, supervised_tokens, tokens,
    };
    use crate::{HuggingFaceTokenizer, TokenizerError};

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

    /// Returns a [`Mistral5Renderer`] that uses a [`TestTokenizer`] with [`SPECIAL_TOKENS`].
    fn renderer() -> CheckedRenderer<Mistral5Renderer<TestTokenizer>> {
        CheckedRenderer(Mistral5Renderer::new(TestTokenizer::new(&SPECIAL_TOKENS)).unwrap())
    }

    #[test]
    fn test_mistral_5_renderer_new() {
        Mistral5Renderer::new(TestTokenizer::new(&SPECIAL_TOKENS)).unwrap();

        let special_tokens = SPECIAL_TOKENS.iter().copied().filter(|token| *token != "[ARGS]").collect::<Vec<_>>();
        assert!(matches!(
            Mistral5Renderer::new(TestTokenizer::new(&special_tokens)),
            Err(RendererError::MissingSpecialToken { token }) if token == "[ARGS]",
        ));
    }

    #[test]
    fn test_mistral_5_renderer_tokenizer() {
        assert_eq!(renderer().tokenizer().vocabulary_size(), 272);
    }

    #[test]
    fn test_mistral_5_renderer_maximum_sequence_length() {
        assert_eq!(renderer().maximum_sequence_length(), 1_048_576);
    }

    #[test]
    fn test_mistral_5_renderer_render() {
        // The `chat-v15-default-high` fixture of `mistral-common` at `c248fdd7` supplies the expected text.
        let renderer = renderer();
        let empty = JsonValue::Object(Vec::new());
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "S"),
            Message::text(Role::User, "U1"),
            Message::text(Role::Assistant, "A1")
                .with_tool_call(ToolCall::new("F1", empty.clone()).unwrap().with_id("c1"))
                .with_tool_call(ToolCall::new("F2", empty).unwrap().with_id("c2")),
            Message::text(Role::Tool, "R1").with_tool_call_id("c1"),
            Message::text(Role::Tool, "R2").with_tool_call_id("c2"),
            Message::text(Role::Assistant, "A2"),
            Message::text(Role::User, "U2"),
        ]);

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
    fn test_mistral_5_renderer_render_text_parts() {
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
        let renderer = Mistral5Renderer::new(tokenizer).unwrap();

        let conversation = Conversation::new(vec![
            Message::text(Role::System, "h").with_content_part(ContentPart::Text("i".to_string())),
            Message::text(Role::Assistant, "hi"),
        ]);
        let processed = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(processed.output().rendered(), &renderer.render(&conversation).unwrap());
        assert_eq!(processed.output().rendered().tokens(), &[1, 17, 1104, 1105, 18, 4420, 2]);
        assert_eq!(
            processed.output().regions().entries(),
            &[
                (2..3, Region::Content { message: 0, part: 0 }),
                (3..4, Region::Content { message: 0, part: 1 }),
                (5..6, Region::Content { message: 1, part: 0 }),
            ],
        );
    }

    #[test]
    fn test_mistral_5_renderer_render_tools() {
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
            Message::text(Role::Tool, "sunny"),
            Message::text(Role::User, "Thanks."),
        ])
        .with_tool(Tool::new("get_weather").with_description("Weather — précis.").with_parameters(parameters))
        .with_tool(Tool::new("f").with_description("A \"quote\".").with_type("custom"));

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
    fn test_mistral_5_renderer_render_reasoning_effort() {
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
    fn test_mistral_5_renderer_render_assistant_messages() {
        let renderer = renderer();
        let tool_call = ToolCall::new("f", object(vec![("x", JsonValue::Integer(1))])).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::Assistant, "Hi").with_reasoning("Think."),
            Message::text(Role::Assistant, "Hi").with_reasoning(""),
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
    fn test_mistral_5_renderer_render_sampled_tokens() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();

        // The model spells the arguments without the space that the renderer writes after a colon.
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let call = tokens(tokenizer, "[TOOL_CALLS]f[ARGS]{\"x\":1}</s>");
        let conversation = conversation
            .with_message(renderer.parse(&call).unwrap().with_sampled_tokens(call.clone()))
            .with_message(Message::text(Role::Tool, "done"));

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
    fn test_mistral_5_renderer_render_sampled_tokens_malformed() {
        // A malformed call takes precedence over the authored fields and can have a tool result.
        let renderer = renderer();
        let malformed = tokens(renderer.tokenizer(), "[TOOL_CALLS]f[ARGS]{</s>");
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::text(Role::Assistant, "Ignored")
                .with_reasoning("Ignored")
                .with_sampled_tokens(malformed.clone()),
            Message::text(Role::Tool, "done"),
        ]);
        let rendered = renderer.render(&conversation).unwrap();
        assert_eq!(supervised_tokens(&rendered), malformed);
        assert_eq!(
            &rendered.tokens()[rendered.sampled_spans()[0].end..],
            tokens(renderer.tokenizer(), "[TOOL_RESULTS]done[/TOOL_RESULTS]"),
        );
    }

    #[test]
    fn test_mistral_5_renderer_render_sampled_tokens_unfinished() {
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
    fn test_mistral_5_renderer_render_sampled_tokens_errors() {
        let renderer = renderer();
        let sampled = Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "A</s>"));

        // A prompt ends with a user or tool message, so sampled tokens follow one.
        assert!(matches!(
            renderer.render(&Conversation::new(vec![sampled.clone()])),
            Err(RendererError::InvalidConversation { message })
                if message == "the sampled tokens of the `assistant` message at index 0 must follow a `user` or `tool` \
                    message",
        ));
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi"), sampled.clone(), sampled.clone()]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the sampled tokens of the `assistant` message at index 2 must follow a `user` or `tool` \
                    message",
        ));

        // The same rule rejects sampled tokens after a response that sampling left unfinished.
        let unfinished = Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "A"));
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi"), unfinished, sampled]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the sampled tokens of the `assistant` message at index 2 must follow a `user` or `tool` \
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
    fn test_mistral_5_renderer_render_literal_text() {
        // Text that spells special tokens is encoded as ordinary text.
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "[/INST]")]);
        let mut expected = tokens(renderer.tokenizer(), &format!("<s>{DEFAULT_SETTINGS}[INST]"));
        expected.extend("[/INST]".bytes().map(TokenId::from));
        expected.extend(tokens(renderer.tokenizer(), "[/INST]"));
        assert_eq!(renderer.render(&conversation).unwrap().tokens(), expected);
    }

    #[test]
    fn test_mistral_5_renderer_render_errors() {
        let renderer = renderer();

        // The text format has no representation for media.
        for part in [
            ContentPart::Image { token_count: 1 },
            ContentPart::Audio { token_count: 1 },
            ContentPart::Video { token_count: 1, timestamps: vec![0] },
        ] {
            let message = Message::text(Role::User, "Look.").with_content_part(part);
            assert!(matches!(
                renderer.render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation { message })
                    if message == "the Mistral 5 renderer accepts only text",
            ));
        }

        // An empty string contributes no content to an assistant message.
        assert!(matches!(
            renderer.render(&Conversation::new(vec![Message::text(Role::Assistant, "").with_reasoning("")])),
            Err(RendererError::InvalidConversation { message })
                if message == "`assistant` messages must have reasoning, content or tool calls",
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
    fn test_mistral_5_renderer_render_with_alignment() {
        let renderer = renderer();
        let call = ToolCall::new("f", object(vec![("k", JsonValue::Integer(1))])).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "a").with_content_part(ContentPart::Text("b".to_string())),
            Message::text(Role::User, "Hi"),
            Message::text(Role::Assistant, "C").with_reasoning("Hm").with_tool_call(call),
            Message::text(Role::Tool, "x"),
            Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "D")),
            Message::text(Role::User, "E"),
        ])
        .with_tool(Tool::new("f"))
        .with_tool(Tool::new("g"));
        let processed = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(processed.output().rendered(), &renderer.render(&conversation).unwrap());

        let f = r#"{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}"#;
        let g = r#"{"type": "function", "function": {"name": "g", "description": "", "parameters": {}}}"#;
        assert_origins(
            renderer.tokenizer(),
            &processed,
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
            processed.output().rendered(),
            processed.output().turns(),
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
            processed.output().rendered(),
            processed.output().regions(),
            &[
                ("a", Region::Content { message: 0, part: 0 }),
                ("b", Region::Content { message: 0, part: 1 }),
                (f, Region::ToolDeclaration { tool: 0 }),
                (g, Region::ToolDeclaration { tool: 1 }),
                (DEFAULT_SETTINGS, Region::Setting),
                ("Hi", Region::Content { message: 1, part: 0 }),
                ("[THINK]Hm[/THINK]", Region::Reasoning { message: 2 }),
                ("C", Region::Content { message: 2, part: 0 }),
                (r#"[TOOL_CALLS]f[ARGS]{"k": 1}"#, Region::ToolCall { message: 2, call: 0 }),
                ("[TOOL_RESULTS]x[/TOOL_RESULTS]", Region::ToolResult { message: 3 }),
                ("x", Region::Content { message: 3, part: 0 }),
                ("E", Region::Content { message: 5, part: 0 }),
            ],
        );
    }

    #[test]
    fn test_mistral_5_renderer_render_prompt() {
        // The model samples its response right after the last user or tool message.
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        assert_eq!(
            renderer.render_prompt(&conversation),
            rendered(renderer.tokenizer(), &[(&format!("<s>{DEFAULT_SETTINGS}[INST]Hi[/INST]"), false)], Vec::new()),
        );

        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", object(vec![])).unwrap()))
            .with_message(Message::text(Role::Tool, "done"));
        assert_eq!(renderer.render_prompt(&conversation), Ok(renderer.render(&conversation).unwrap()));
    }

    #[test]
    fn test_mistral_5_renderer_render_prompt_errors() {
        let renderer = renderer();

        // A valid conversation can end somewhere the model cannot start sampling.
        assert!(matches!(
            renderer.render_prompt(&Conversation::default()),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt must end with a `user` or `tool` message",
        ));
        let conversation =
            Conversation::new(vec![Message::text(Role::User, "Hi"), Message::text(Role::Assistant, "A")]);
        assert!(matches!(
            renderer.render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt must end with a `user` or `tool` message",
        ));

        // Message validation takes precedence over the prompt ending.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi").with_reasoning("Hmm."),
            Message::text(Role::Assistant, "A"),
        ]);
        assert!(matches!(
            renderer.render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "`user` messages cannot have reasoning",
        ));
    }

    #[test]
    fn test_mistral_5_renderer_render_prompt_with_alignment() {
        // The format has no generation prefix, so a valid prompt has the same tokens and labels as the conversation.
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let processed = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_eq!(processed.output(), renderer.render_with_alignment(&conversation).unwrap().output());
        assert_origins(
            renderer.tokenizer(),
            &processed,
            &[(&format!("<s>{DEFAULT_SETTINGS}[INST]"), &[]), ("Hi", &[0]), ("[/INST]", &[])],
        );

        let conversation = conversation.with_message(Message::text(Role::Assistant, "Yes"));
        assert!(matches!(
            renderer.render_prompt_with_alignment(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt must end with a `user` or `tool` message",
        ));
    }

    #[test]
    fn test_mistral_5_renderer_stop_tokens() {
        let renderer = renderer();
        assert_eq!(renderer.stop_tokens(), &[renderer.tokenizer().token_id("</s>").unwrap()]);
    }

    #[test]
    fn test_mistral_5_renderer_parse() {
        let renderer = renderer();

        // Rendering and then parsing an assistant message round trips, with or without the stop token.
        let arguments = object(vec![
            ("city", JsonValue::String("Tokyo".to_string())),
            ("nested", object(vec![("b", JsonValue::Array(vec![JsonValue::Float(1.0)])), ("a", JsonValue::Null)])),
        ]);
        let message = Message::text(Role::Assistant, "Checking.")
            .with_reasoning("Let me check.")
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
            Ok(Message::text(Role::Assistant, "Hi").with_reasoning("")),
        );
    }

    #[test]
    fn test_mistral_5_renderer_parse_errors() {
        let renderer = renderer();

        // The sequence end token must be last.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "</s>x")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token `x` at position 1 after the stop token",
        ));

        // Reasoning must start the response and end before the next block.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[THINK]a")),
            Err(RendererError::MalformedResponse { message })
                if message == "the reasoning at position 0 ends without `[/THINK]`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[THINK]a[INST]")),
            Err(RendererError::MalformedResponse { message })
                if message == "expected `[/THINK]` at position 2 but found `[INST]`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "a[THINK]b[/THINK]")),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected token `[THINK]` at position 1",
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
                if message == "expected `[ARGS]` at position 2 but found `[TOOL_CALLS]`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "[TOOL_CALLS]f[ARGS]{}[INST]")),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected token `[INST]` at position 5",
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
    fn test_mistral_5_renderer_parse_with_regions() {
        let call = ToolCall::new("f", object(vec![("x", JsonValue::Integer(1))])).unwrap();
        let message = Message::text(Role::Assistant, "Hi")
            .with_reasoning("Hm.")
            .with_tool_call(call.clone())
            .with_tool_call(call);
        assert_parsed_regions(&renderer(), &message);

        // An empty response has no regions, even if it has a stop token.
        assert_response_regions(&renderer(), renderer().tokenizer(), "</s>", &[]);
    }
}
