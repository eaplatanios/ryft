use std::collections::HashMap;
use std::ops::Range;
use std::slice::from_ref;

use crate::renderers::conversations::{
    ContentPart, Conversation, EncodedFragment, MediaKind, Message, MessagePart, ReasoningEffort, Region,
    RenderedConversation, RenderedConversationBuilder, Role, ToolCall, ToolResult,
};
use crate::renderers::json::{JsonError, JsonFormat, JsonReader, JsonValue, write_string};
use crate::renderers::responses::{
    ArgumentSyntax, ResponseFormat, ResponseParser, ResponsePartKind, ResponsePiece, ResponseWriter, ToolCallDelta,
    ValueDelta, push_json_argument,
};
use crate::renderers::{Renderer, RendererError, impl_render_methods, require_special_token};
use crate::{TokenId, Tokenizer};

/// Chat template of an Inkling checkpoint.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum InklingTemplate {
    /// Inkling 2 Mini and Small share the same chat template.
    V2,
}

impl InklingTemplate {
    /// Returns the maximum context length of the template in tokens.
    #[inline]
    pub fn maximum_sequence_length(self) -> usize {
        match self {
            Self::V2 => 1_048_576,
        }
    }
}

/// [`Renderer`] for the [Inkling 2 chat template].
///
/// # Format
///
/// A rendered conversation is a sequence of blocks. Each block consists of a role token (e.g., `<|message_user|>`),
/// optional author name text, a content token (e.g., `<|content_text|>`), payload text, and `<|end_message|>`.
/// Author names and payloads are encoded separately with
/// [`SpecialTokenEncoding::Literal`](crate::SpecialTokenEncoding::Literal), so text that spells a special token cannot
/// inject that token. A conversation is rendered as follows:
///
///   - If the conversation declares tools, it starts with the block `<|message_system|>tool_declare<|content_xml|>`
///     whose payload is the JSON array of the tool specifications (i.e., objects with the keys `description`, `name`,
///     `parameters`, and `type`), serialized compactly with all object keys sorted. The template uses `{}` for a
///     parameter schema that Jinja treats as false and `function` for an empty tool type. It omits return schemas
///     and deferral flags. The renderer rejects namespaces.
///   - The block `<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>` immediately
///     precedes the first message that is not a system message, or ends the conversation if there is no such message.
///     The effort is `0.9` by default, and the named efforts `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, and
///     `max` are `0`, `0.1`, `0.2`, `0.7`, `0.9`, `0.99`, and `0.99`, respectively. Numeric efforts must be within
///     `[0.0, 0.99]` and are spelled like Python floats, except that zero is spelled `0`.
///   - The template rejects developer messages because there is no role token for them.
///   - Each part of a message has its own blocks, in the order of the parts. A block header contains the role token
///     and, for tool results and named assistant messages, the author name. When a tool result has a missing or empty
///     name, the template looks up its non-empty call identifier and concatenates the function names of all matching
///     assistant calls in conversation order, including later calls. System and user names are ignored.
///   - Each non-empty reasoning part of an assistant message is a `<|content_thinking|>` block.
///   - Each text part is a `<|content_text|>` block, and each image part is a `<|content_image|>` block whose payload
///     consists of `token_count` `<|unused_200054|>` placeholder tokens. Only user messages and tool results can
///     contain images. When an assistant message has reasoning or tool calls, the template omits an empty string from
///     [`Message::with_text`]. An explicit empty [`ContentPart::Text`] still produces an empty block.
///   - Each tool call of an assistant message is a block with the header `<|message_model|>` followed by the function
///     name, the content token `<|content_invoke_tool_json|>`, and the payload `{"name":...,"args":{...}}`. The
///     template sorts the argument keys and serializes each value compactly, preserving the insertion order of nested
///     keys.
///   - Every complete assistant message ends with `<|content_model_end_sampling|>`, which is also the stop token.
///
/// The supervision mask is `true` for exactly the tokens of assistant messages, from their first block through
/// `<|content_model_end_sampling|>`. JSON is spelled like Python's `json.dumps` with `ensure_ascii=False`, as described
/// in [`JsonValue::to_json`].
///
/// # Message Parts
///
/// The parts of an assistant message can have any order. The template receives the reasoning, the content and the tool
/// calls of a message separately and writes them in this order. Because each block is self-contained, the renderer also
/// writes any other order that the model can sample.
///
/// The format has no blocks for commentary, so the renderer rejects it.
///
/// A result consists of text and images, and a result with an empty list of content renders nothing. The renderer
/// rejects JSON results and failed results, because the template has no blocks for them. The template never uses the
/// content token `<|content_tool_error|>`, which the model can sample.
///
/// An [incomplete message](Message::with_is_complete) has no `<|content_model_end_sampling|>`. If its last part is text
/// or reasoning, the block of that part also has no `<|end_message|>`.
///
/// # Sampled Tokens
///
/// The tokens of an assistant message with [sampled tokens](Message::with_sampled_tokens) take the place of all of its
/// blocks, including `<|content_model_end_sampling|>`. The format has no generation prefix, so a prompt is the rendered
/// conversation. If sampling ended before the stop token, neither a prompt nor another sampled response can follow
/// directly. Before a later authored message, the renderer supplies the missing stop token as context, preceded by
/// `<|end_message|>` if sampling ended inside a block. To continue sampling instead, mark the message as
/// [incomplete](Message::with_is_complete). The tool calls that [`Renderer::parse`] returns have no identifiers,
/// so give each tool result after sampled tokens a non-empty [name](ToolResult::with_name).
///
/// # Parsing
///
/// [`Renderer::parse`] reads blocks of the form
/// `[<|message_model|> [author name]] content_token payload <|end_message|>` until the end of the tokens or the stop
/// token. The model emits the leading `<|message_model|>`, but the parser also accepts blocks without it. Each block
/// becomes one part of the message, in order. `<|content_thinking|>` blocks become reasoning, `<|content_text|>`,
/// `<|content_tool_error|>`, and `<|content_invoke_tool_text|>` blocks become text, and `<|content_invoke_tool_json|>`
/// blocks become tool calls. The parser ignores author names. See [`InklingResponseFormat`] for the tool call format.
///
/// [Inkling 2 chat template]: https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja
#[derive(Clone, Debug)]
pub struct InklingRenderer<T: Tokenizer> {
    /// Tokenizer of the model.
    tokenizer: T,

    /// Chat template of the checkpoint.
    template: InklingTemplate,

    /// Identifiers of the special tokens of the format.
    special_tokens: InklingSpecialTokens,
}

impl<T: Tokenizer> InklingRenderer<T> {
    /// Creates an [`InklingRenderer`] that uses `tokenizer` and `template`.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MissingSpecialToken`] if a required token is missing or is an ordinary token.
    pub fn new(tokenizer: T, template: InklingTemplate) -> Result<Self, RendererError> {
        let special_tokens = InklingSpecialTokens {
            message_user: require_special_token(&tokenizer, "<|message_user|>")?,
            message_model: require_special_token(&tokenizer, "<|message_model|>")?,
            message_system: require_special_token(&tokenizer, "<|message_system|>")?,
            message_tool: require_special_token(&tokenizer, "<|message_tool|>")?,
            content_text: require_special_token(&tokenizer, "<|content_text|>")?,
            content_image: require_special_token(&tokenizer, "<|content_image|>")?,
            content_thinking: require_special_token(&tokenizer, "<|content_thinking|>")?,
            content_xml: require_special_token(&tokenizer, "<|content_xml|>")?,
            content_invoke_tool_json: require_special_token(&tokenizer, "<|content_invoke_tool_json|>")?,
            end_message: require_special_token(&tokenizer, "<|end_message|>")?,
            content_model_end_sampling: require_special_token(&tokenizer, "<|content_model_end_sampling|>")?,
            image_placeholder: require_special_token(&tokenizer, "<|unused_200054|>")?,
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
    pub fn template(&self) -> InklingTemplate {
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

        let value = match conversation.reasoning_effort() {
            None => 0.9,
            Some(ReasoningEffort::Named(name)) => match name.trim() {
                "none" => 0.0,
                "minimal" => 0.1,
                "low" => 0.2,
                "medium" => 0.7,
                "high" => 0.9,
                "xhigh" | "max" => 0.99,
                _ => {
                    return Err(RendererError::InvalidConversation {
                        message: format!(
                            "unknown reasoning effort `{name}`, expected `none`, `minimal`, `low`, `medium`, `high`, \
                            `xhigh`, or `max`",
                        ),
                    });
                }
            },
            Some(ReasoningEffort::Value(value)) => *value,
        };

        if !(0.0..=0.99).contains(&value) {
            return Err(RendererError::InvalidConversation {
                message: format!("reasoning effort `{value}` is outside `[0.0, 0.99]`"),
            });
        }

        // The template spells zero as an integer, including when the caller supplies negative zero.
        let mut effort = String::from("Thinking effort level: ");
        if value == 0.0 {
            effort.push('0');
        } else {
            JsonValue::Float(value).write_json(JsonFormat::Compact, &mut effort)?;
        }

        conversation.validate()?;

        let messages = conversation.messages();

        if !conversation.tools().is_empty() {
            rendering.push_text("tool_declare", None);
            let author = rendering.encode_fragment()?;
            self.render_header(rendering, special_tokens.message_system, &author, special_tokens.content_xml)?;
            rendering.push_text("[", None);
            for (tool_index, declaration) in conversation.tools().iter().enumerate() {
                let tool = declaration.function("Inkling 2")?;
                if tool_index > 0 {
                    rendering.push_text(",", None);
                }

                // The template sorts the keys of the declaration and every object in the parameter schema.
                let mut json = String::from(r#"{"description":"#);
                write_string(tool.description(), &mut json);
                json.push_str(r#","name":"#);
                write_string(tool.name(), &mut json);
                json.push_str(r#","parameters":"#);

                if tool.parameters().is_truthy() {
                    tool.parameters().write_json(JsonFormat::SortedCompact, &mut json)?;
                } else {
                    json.push_str("{}");
                }

                json.push_str(r#","type":"#);
                write_string(if tool.r#type().is_empty() { "function" } else { tool.r#type() }, &mut json);
                json.push('}');

                rendering.begin_region(Region::ToolDeclaration { tool: tool_index });
                rendering.push_text(&json, None);
                rendering.end_region();
            }

            rendering.push_text("]", None);
            rendering.push_tokens(&[special_tokens.end_message])?;
        }

        // An unnamed result takes its author from every call with the same identifier, including later calls.
        // Keep the message indices so each name can be attributed to its own message.
        let mut tool_authors = HashMap::new();
        for result in messages.iter().flat_map(Message::tool_results) {
            if result.name().is_none_or(str::is_empty)
                && let Some(id) = result.call_id().filter(|id| !id.is_empty())
            {
                tool_authors.insert(id, Vec::new());
            }
        }

        if !tool_authors.is_empty() {
            for (index, message) in messages.iter().enumerate() {
                for call in message.tool_calls() {
                    if let Some(author) = call.id().and_then(|id| tool_authors.get_mut(id)) {
                        author.push((call.name(), index));
                    }
                }
            }
        }

        let mut effort_rendered = false;
        let stop_token = special_tokens.content_model_end_sampling;
        for (index, message) in messages.iter().enumerate() {
            if message.role() == Role::Developer {
                return Err(RendererError::InvalidConversation {
                    message: "the Inkling 2 format has no developer messages".to_string(),
                });
            }

            if !effort_rendered && message.role() != Role::System {
                self.render_effort(rendering, &effort)?;
                effort_rendered = true;
            }

            // An unfinished response needs another authored message before the model can sample again.
            let previous = index.checked_sub(1).and_then(|previous| messages[previous].sampled_tokens());
            if message.is_response() && previous.is_some_and(|tokens| tokens.last() != Some(&stop_token)) {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the response in the `assistant` message at index {index} follows sampled tokens that do not \
                         end with a stop token",
                    ),
                });
            }

            rendering.begin_turn();
            rendering.add_message(index);

            match message.response_tokens() {
                Some(response_tokens) => {
                    // A response that sampling left unfinished gets its end as context before a later message.
                    let stop = rendering.push_response_tokens(
                        response_tokens,
                        self.stop_tokens(),
                        index,
                        message.is_complete(),
                    )?;
                    if stop.is_none() && index + 1 < messages.len() {
                        if response_tokens.sampled_tokens().last() != Some(&special_tokens.end_message) {
                            rendering.push_tokens(&[special_tokens.end_message])?;
                        }
                        rendering.push_tokens(&[stop_token])?;
                    }
                }
                None => self.render_message(rendering, message, index, &tool_authors)?,
            }

            rendering.end_turn();
        }

        if !effort_rendered {
            self.render_effort(rendering, &effort)?;
        }

        // The model continues an incomplete message, so only the sampled tokens of a complete one need a stop token.
        let last = messages.last().filter(|message| message.is_complete()).and_then(Message::sampled_tokens);
        if prompt && last.is_some_and(|tokens| tokens.last() != Some(&stop_token)) {
            return Err(RendererError::InvalidConversation {
                message: "a prompt cannot follow sampled tokens that do not end with a stop token".to_string(),
            });
        }

        Ok(())
    }

    /// Appends the block with the text `effort`, which states the thinking effort, to `rendering`.
    fn render_effort(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        effort: &str,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        rendering.begin_region(Region::Setting);
        rendering.push_tokens(&[special_tokens.message_system, special_tokens.content_text])?;
        rendering.push_text(effort, None);
        rendering.push_tokens(&[special_tokens.end_message])?;
        rendering.end_region();
        Ok(())
    }

    /// Appends the start `role_token author content_token` of a block to `rendering`.
    fn render_header(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        role_token: TokenId,
        author: &EncodedFragment,
        content_token: TokenId,
    ) -> Result<(), RendererError> {
        rendering.push_tokens(&[role_token])?;
        rendering.push_fragment(author)?;
        rendering.push_tokens(&[content_token])
    }

    /// Appends the blocks of `message`, whose index is `index`, using `tool_authors` to resolve unnamed tool results
    /// by call identifier.
    fn render_message(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        message: &Message,
        index: usize,
        tool_authors: &HashMap<&str, Vec<(&str, usize)>>,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        let role = message.role();
        let name = message.name().filter(|_| role == Role::Assistant).unwrap_or_default();

        // Every block of the message repeats its author, which is therefore encoded only once.
        rendering.push_text(name, Some(index));
        let author = rendering.encode_fragment()?;

        rendering.set_supervised(role == Role::Assistant)?;
        let omit_text = message.string_content() == Some("")
            && (message.tool_calls().next().is_some() || message.reasoning().any(|reasoning| !reasoning.is_empty()));
        for (part_index, part) in message.parts().iter().enumerate() {
            let is_open = message.open_part() == Some(part_index);
            let is_omitted = match part {
                MessagePart::Content(_) => omit_text,
                MessagePart::Reasoning(reasoning) => reasoning.is_empty(),
                MessagePart::Commentary(_) | MessagePart::ToolCall(_) | MessagePart::ToolResult(_) => false,
            };
            if is_omitted && !is_open {
                continue;
            }

            rendering.begin_region(Region::Part { message: index, part: part_index });

            match part {
                MessagePart::Content(content) => self.render_content(rendering, role, &author, content, index)?,
                MessagePart::Commentary(_) => {
                    return Err(RendererError::InvalidConversation {
                        message: "the Inkling 2 format has no commentary".to_string(),
                    });
                }
                MessagePart::Reasoning(reasoning) => {
                    let role_token = special_tokens.message_model;
                    self.render_header(rendering, role_token, &author, special_tokens.content_thinking)?;
                    rendering.push_text(reasoning, Some(index));
                }
                MessagePart::ToolCall(tool_call) => self.render_tool_call(rendering, name, tool_call, index)?,
                MessagePart::ToolResult(result) => {
                    self.render_tool_result(rendering, result, index, tool_authors)?;
                }
            }

            // The model writes the end of the block that it continues. The blocks of a result have their own ends.
            if !is_open && !matches!(part, MessagePart::ToolResult(_)) {
                rendering.push_tokens(&[special_tokens.end_message])?;
            }

            rendering.end_region();
        }

        if role == Role::Assistant && message.is_complete() {
            rendering.push_tokens(&[special_tokens.content_model_end_sampling])?;
        }

        rendering.set_supervised(false)
    }

    /// Appends the block of `content` without its `<|end_message|>` to `rendering`.
    ///
    /// # Parameters
    ///
    ///   - `rendering`: Conversation under construction.
    ///   - `role`: Role of the message that contains `content`.
    ///   - `author`: Author name in the header of the block.
    ///   - `content`: Text or image.
    ///   - `index`: Index of the message.
    fn render_content(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        role: Role,
        author: &EncodedFragment,
        content: &ContentPart,
        index: usize,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        let role_token = match role {
            Role::System => special_tokens.message_system,
            Role::Developer => unreachable!("developer messages are rejected before rendering their parts"),
            Role::User => special_tokens.message_user,
            Role::Assistant => special_tokens.message_model,
            Role::Tool => special_tokens.message_tool,
        };

        match content {
            ContentPart::Text(text) => {
                self.render_header(rendering, role_token, author, special_tokens.content_text)?;
                rendering.push_text(text, Some(index));
                Ok(())
            }
            ContentPart::Image { token_count } => {
                if !matches!(role, Role::User | Role::Tool) {
                    return Err(RendererError::InvalidConversation {
                        message: format!(
                            "images are only supported in `user` and `tool` messages, not in `{role}` messages",
                        ),
                    });
                }

                self.render_header(rendering, role_token, author, special_tokens.content_image)?;
                rendering.push_media(MediaKind::Image, special_tokens.image_placeholder, *token_count, index)
            }
            ContentPart::ImageGrid { .. } => Err(RendererError::InvalidConversation {
                message: "the Inkling 2 format has no image grids".to_string(),
            }),
            ContentPart::Audio { .. } | ContentPart::Video { .. } => Err(RendererError::InvalidConversation {
                message: "the Inkling 2 format accepts only text and images".to_string(),
            }),
        }
    }

    /// Appends the block of `tool_call` without its `<|end_message|>` to `rendering`. The call is a part of the message
    /// at index `index` from the author `name`.
    fn render_tool_call(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        name: &str,
        tool_call: &ToolCall,
        index: usize,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        if !name.is_empty() && name != tool_call.name() {
            return Err(RendererError::InvalidConversation {
                message: format!(
                    "assistant name `{}` does not match the function name `{}` of its tool call",
                    name,
                    tool_call.name(),
                ),
            });
        }

        // Only the outer argument keys are sorted. `ToolCall::new` validates that the arguments form an object.
        let JsonValue::Object(arguments) = tool_call.arguments() else { unreachable!() };
        let mut arguments = arguments.iter().collect::<Vec<_>>();
        arguments.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));

        let mut quoted_name = String::new();
        write_string(tool_call.name(), &mut quoted_name);
        let mut payload = String::new();
        JsonValue::write_object(arguments, JsonFormat::Compact, &mut payload)?;

        rendering.push_text(tool_call.name(), Some(index));
        let author = rendering.encode_fragment()?;
        let content_token = special_tokens.content_invoke_tool_json;
        self.render_header(rendering, special_tokens.message_model, &author, content_token)?;

        rendering.push_text(r#"{"name":"#, None);
        rendering.push_text(&quoted_name, Some(index));
        rendering.push_text(r#","args":"#, None);
        rendering.push_text(&payload, Some(index));
        rendering.push_text("}", None);

        Ok(())
    }

    /// Appends the blocks of `result`, which is a part of the message at index `index`, to `rendering`. An unnamed
    /// result has the author that `tool_authors` gives for its call identifier.
    fn render_tool_result(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        result: &ToolResult,
        index: usize,
        tool_authors: &HashMap<&str, Vec<(&str, usize)>>,
    ) -> Result<(), RendererError> {
        let name = result.name().unwrap_or_default();
        rendering.push_text(name, Some(index));

        if name.is_empty() {
            let calls = result.call_id().and_then(|id| tool_authors.get(id));
            for &(name, source) in calls.into_iter().flatten() {
                rendering.push_text(name, Some(source));
            }
        }

        let author = rendering.encode_fragment()?;
        for content in result.require_content("Inkling 2")? {
            self.render_content(rendering, Role::Tool, &author, content, index)?;
            rendering.push_tokens(&[self.special_tokens.end_message])?;
        }

        Ok(())
    }
}

impl<T: Tokenizer> Renderer for InklingRenderer<T> {
    #[inline]
    fn maximum_sequence_length(&self) -> usize {
        self.template.maximum_sequence_length()
    }

    impl_render_methods!();

    #[inline]
    fn stop_tokens(&self) -> &[TokenId] {
        from_ref(&self.special_tokens.content_model_end_sampling)
    }

    #[inline]
    fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
        let continued_tokens = prompt.continued_tokens(self.stop_tokens());
        ResponseParser::new(&self.tokenizer, InklingResponseFormat::default(), continued_tokens)
    }
}

/// [`ResponseFormat`] of Inkling 2, which starts at the beginning of a response.
///
/// Each part of a response is a block that consists of an optional `<|message_model|>` with an author name, a content
/// token, a payload and `<|end_message|>`. A tool call is a JSON object with exactly one string `name` and one object
/// `args`, in either order. Within `args`, repeated keys follow [`JsonValue::parse`]. Arguments stream as they arrive.
/// The parser validates the envelope and confirms the [name](ToolCallDelta::Name) at the end of the block.
#[derive(Clone, Debug)]
pub struct InklingResponseFormat {
    /// Part of the block that comes next.
    state: InklingResponseState,
}

impl Default for InklingResponseFormat {
    #[inline]
    fn default() -> Self {
        Self { state: InklingResponseState::Header(None) }
    }
}

impl ResponseFormat for InklingResponseFormat {
    #[inline]
    fn markers(&self) -> &[&str] {
        // While reading a JSON string, emit marker prefixes as ordinary text. After each quote the reader determines
        // whether the string ended and the block delimiters apply again.
        if let InklingResponseState::Call(call) = &self.state
            && call.in_text_string()
        {
            return &["\""];
        }
        &[
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_tool_error|>",
            "<|content_invoke_tool_text|>",
            "<|content_invoke_tool_json|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        ]
    }

    fn process(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        writer: &mut ResponseWriter,
    ) -> Result<(), RendererError> {
        match (&mut self.state, piece) {
            (InklingResponseState::Call(call), ResponsePiece::Marker("\"")) if call.in_text_string() => {
                call.push("\"", writer)
            }
            (_, ResponsePiece::Marker("<|content_model_end_sampling|>")) => {
                self.finish(range.start, writer)?;
                writer.end_response();
            }
            (InklingResponseState::Header(None), ResponsePiece::Marker("<|message_model|>")) => {
                self.state = InklingResponseState::Header(Some(range.start));
            }
            (InklingResponseState::Header(Some(_)), ResponsePiece::Text(_)) => {
                // A parsed message has no author name.
            }
            (InklingResponseState::Header(start), piece) => {
                let kind = match piece {
                    ResponsePiece::Marker("<|content_thinking|>") => ResponsePartKind::Reasoning,
                    ResponsePiece::Marker(
                        "<|content_text|>" | "<|content_tool_error|>" | "<|content_invoke_tool_text|>",
                    ) => ResponsePartKind::Text,
                    ResponsePiece::Marker("<|content_invoke_tool_json|>") => ResponsePartKind::ToolCall,
                    ResponsePiece::Marker(_) | ResponsePiece::Text(_) => {
                        return Err(RendererError::MalformedResponse {
                            message: format!("expected a content token at position {}", range.start),
                        });
                    }
                };

                writer.start_part(kind, start.unwrap_or(range.start));

                self.state = if kind == ResponsePartKind::ToolCall {
                    InklingResponseState::Call(Box::new(InklingToolCall::new(
                        writer.bytes().end,
                        writer.is_text_input(),
                    )))
                } else {
                    InklingResponseState::Payload
                };
            }
            (InklingResponseState::Payload, ResponsePiece::Text(text)) => writer.push_text(text),
            (InklingResponseState::Call(call), ResponsePiece::Text(text)) => call.push(text, writer),
            (
                state @ (InklingResponseState::Payload | InklingResponseState::Call(_)),
                ResponsePiece::Marker("<|end_message|>"),
            ) => {
                if let InklingResponseState::Call(call) = state {
                    call.finish(writer)?;
                }

                writer.end_part(range.end);

                self.state = InklingResponseState::Header(None);
            }
            (InklingResponseState::Payload | InklingResponseState::Call(_), ResponsePiece::Marker(_)) => {
                return Err(RendererError::MalformedResponse {
                    message: format!("unexpected control token at position {}", range.start),
                });
            }
        }

        Ok(())
    }

    fn finish(&mut self, _position: usize, writer: &mut ResponseWriter) -> Result<(), RendererError> {
        match &mut self.state {
            InklingResponseState::Header(None) => Ok(()),
            InklingResponseState::Header(Some(start)) => Err(RendererError::MalformedResponse {
                message: format!("the block at position {start} ends before its content token"),
            }),
            InklingResponseState::Call(call) if writer.is_interrupted() => {
                if let Some((name, bytes)) = call.envelope.name.take() {
                    writer.interrupt_tool_call(name, bytes);
                }
                Ok(())
            }
            InklingResponseState::Payload | InklingResponseState::Call(_) => {
                let start = writer.part_start();
                Err(RendererError::MalformedResponse {
                    message: format!("the block at position {start} ends without `<|end_message|>`"),
                })
            }
        }
    }
}

/// Identifiers of the special tokens of the Inkling 2 format.
#[derive(Copy, Clone, Debug)]
struct InklingSpecialTokens {
    /// Role token of user messages, `<|message_user|>`.
    message_user: TokenId,

    /// Role token of assistant messages, `<|message_model|>`.
    message_model: TokenId,

    /// Role token of system messages, `<|message_system|>`.
    message_system: TokenId,

    /// Role token of tool messages, `<|message_tool|>`.
    message_tool: TokenId,

    /// Content token of text blocks, `<|content_text|>`.
    content_text: TokenId,

    /// Content token of image blocks, `<|content_image|>`.
    content_image: TokenId,

    /// Content token of reasoning blocks, `<|content_thinking|>`.
    content_thinking: TokenId,

    /// Content token of the tool declaration block, `<|content_xml|>`.
    content_xml: TokenId,

    /// Content token of JSON tool call blocks, `<|content_invoke_tool_json|>`.
    content_invoke_tool_json: TokenId,

    /// Token that ends every block, `<|end_message|>`.
    end_message: TokenId,

    /// Token that ends assistant messages and stops sampling, `<|content_model_end_sampling|>`.
    content_model_end_sampling: TokenId,

    /// Image placeholder token, `<|unused_200054|>`.
    image_placeholder: TokenId,
}

/// State of an [`InklingResponseFormat`].
#[derive(Clone, Debug)]
enum InklingResponseState {
    /// Before the content token of a block, with the position of its `<|message_model|>` if it has one.
    Header(Option<usize>),

    /// Text or reasoning before `<|end_message|>`.
    Payload,

    /// JSON tool call before `<|end_message|>`.
    Call(Box<InklingToolCall>),
}

/// Reads a tool call incrementally. Only the block delimiter confirms a call or reports its malformed payload.
#[derive(Clone, Debug)]
struct InklingToolCall {
    /// Incremental reader or the first syntax error, awaiting the block delimiter.
    reader: Result<JsonReader, JsonError>,

    /// Fields observed by the reader.
    envelope: InklingEnvelope,

    /// The text parser can encounter the spelling of a control token in an ordinary string.
    text_input: bool,
}

impl InklingToolCall {
    /// Starts the payload at decoded byte `start`.
    fn new(start: usize, text_input: bool) -> Self {
        Self {
            reader: Ok(JsonReader::new(true)),
            envelope: InklingEnvelope { start, ..InklingEnvelope::default() },
            text_input,
        }
    }

    /// Returns whether a marker spelling belongs to a JSON string.
    fn in_text_string(&self) -> bool {
        self.text_input && self.reader.as_ref().is_ok_and(JsonReader::in_string)
    }

    /// Reads a fragment without retaining the payload.
    fn push(&mut self, text: &str, writer: &mut ResponseWriter) {
        let Ok(reader) = &mut self.reader else { return };
        if let Err(error) = reader.push(text, |delta, bytes| self.envelope.push(delta, bytes, writer)) {
            self.reader = Err(error);
        }
    }

    /// Checks both required fields before publishing the name and closing the call.
    fn finish(&mut self, writer: &mut ResponseWriter) -> Result<(), RendererError> {
        let position = writer.part_start();
        match &mut self.reader {
            Ok(reader) => reader.finish(|_, _| {}),
            Err(error) => Err(error.clone()),
        }
        .map_err(|error| RendererError::MalformedResponse {
            message: format!("the payload of the tool call block at position {position} is not valid: {error}"),
        })?;

        let envelope = &mut self.envelope;
        let (Some((name, bytes)), Some(arguments), false) =
            (envelope.name.take(), envelope.arguments.take(), envelope.extra_field)
        else {
            return Err(RendererError::MalformedResponse {
                message: format!(
                    "the payload of the tool call block at position {position} must be a JSON object with exactly a \
                    string `name` and an object `args`",
                ),
            });
        };

        writer.push_tool_call_from(ToolCallDelta::Name(name), bytes);
        writer.annotate_arguments(arguments, ArgumentSyntax::Json);

        Ok(())
    }
}

/// The fields of the outer object. Only values inside `args` contribute argument deltas.
#[derive(Clone, Debug, Default)]
struct InklingEnvelope {
    /// First byte of the document in the response.
    start: usize,

    /// Number of open containers, including the envelope.
    depth: usize,

    /// Current top-level key.
    field: String,

    /// Function name and its source bytes in the response, excluding quotes.
    name: Option<(String, Range<usize>)>,

    /// Span of the argument object in the decoded response, including the braces.
    arguments: Option<Range<usize>>,

    /// Whether the envelope has a `name` key, regardless of the type of its value.
    seen_name: bool,

    /// Whether the envelope has an `args` key, regardless of the type of its value.
    seen_arguments: bool,

    /// Whether the envelope has a repeated or unknown field.
    extra_field: bool,
}

impl InklingEnvelope {
    /// Converts document-relative spans to response positions while keeping nested keys inside their values.
    fn push(&mut self, delta: ValueDelta, bytes: Range<usize>, writer: &mut ResponseWriter) {
        let source = self.start + bytes.start..self.start + bytes.end;
        let opening = matches!(delta, ValueDelta::ArrayStart | ValueDelta::ObjectStart);
        if matches!(delta, ValueDelta::ArrayEnd | ValueDelta::ObjectEnd) {
            self.depth -= 1;
        }

        match (self.depth, self.field.as_str(), delta) {
            (1, _, ValueDelta::Key(key)) => {
                // Check decoded keys before reading their values. An invalid field cannot contribute deltas,
                // but the reader still checks the rest of the JSON before the block ends.
                match key.as_str() {
                    "name" if !self.seen_name => self.seen_name = true,
                    "args" if !self.seen_arguments => self.seen_arguments = true,
                    _ => {
                        self.extra_field = true;
                        self.field.clear();
                        return;
                    }
                }

                self.field = key;
            }
            (1, "name", ValueDelta::StringStart) => self.name = Some((String::new(), source.end..source.end)),
            (1, "name", ValueDelta::StringContent(text)) => {
                let (name, span) = self.name.as_mut().unwrap();
                name.push_str(&text);
                span.end = source.end;
            }
            (1, "args", ValueDelta::ObjectStart) => self.arguments = Some(source),
            (1, "args", ValueDelta::ObjectEnd) => self.arguments.as_mut().unwrap().end = source.end,
            (2.., "args", delta) if self.arguments.is_some() => {
                push_json_argument(writer, delta, source, self.depth - 1);
            }
            _ => {}
        }

        if opening {
            self.depth += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::env::var;
    use std::path::Path;
    use std::time::Duration;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::renderers::conversations::{Tool, ToolNamespace, Turn};
    use crate::renderers::responses::{ResponseDelta, ResponseEnd, ResponseTextParser, ToolCallArguments};
    use crate::renderers::tests::{
        CheckedRenderer, TestTokenizer, assert_continued, assert_labels, assert_origins, assert_parsed_regions,
        assert_response_regions, assert_resumed, assert_sampled_response, assert_streamed, final_message, object,
        rendered, supervised_tokens, tokens,
    };
    use crate::{HuggingFaceTokenizer, StreamingProcessor, TokenizerError};

    use super::*;

    /// Special tokens of the [`TestTokenizer`] of these tests, whose identifiers are 256 onward in this order.
    const SPECIAL_TOKENS: [&str; 14] = [
        "<|message_user|>",
        "<|message_model|>",
        "<|message_system|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_image|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|content_invoke_tool_text|>",
        "<|content_tool_error|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|unused_200054|>",
    ];

    /// Thinking effort block for the default effort.
    const DEFAULT_EFFORT: &str = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";

    /// Repeated envelope keys, including escaped spellings and fields whose first value has the wrong type.
    const REPEATED_TOOL_CALL_FIELDS: [&str; 4] = [
        r#"{"name":"f","args":{},"name":"g"}"#,
        r#"{"args":{},"args":{"x":1},"name":"f"}"#,
        r#"{"name":null,"na\u006de":"f","args":{}}"#,
        r#"{"name":"f","args":[],"\u0061rgs":{"x":1}}"#,
    ];

    /// Returns an [`InklingRenderer`] that uses a [`TestTokenizer`] with [`SPECIAL_TOKENS`].
    fn renderer() -> CheckedRenderer<InklingRenderer<TestTokenizer>> {
        CheckedRenderer(InklingRenderer::new(TestTokenizer::new(&SPECIAL_TOKENS), InklingTemplate::V2).unwrap())
    }

    /// Loads the tokenizer for the Inkling 2 Mini release parity tests.
    fn release_renderer() -> CheckedRenderer<InklingRenderer<HuggingFaceTokenizer>> {
        let directory = var("RYFT_INKLING_2_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        CheckedRenderer(InklingRenderer::new(tokenizer, InklingTemplate::V2).unwrap())
    }

    #[test]
    fn test_inkling_template_maximum_sequence_length() {
        assert_eq!(InklingTemplate::V2.maximum_sequence_length(), 1_048_576);
    }

    #[test]
    fn test_inkling_renderer_new() {
        InklingRenderer::new(TestTokenizer::new(&SPECIAL_TOKENS), InklingTemplate::V2).unwrap();

        let special_tokens =
            SPECIAL_TOKENS.iter().copied().filter(|token| *token != "<|content_xml|>").collect::<Vec<_>>();
        assert!(matches!(
            InklingRenderer::new(TestTokenizer::new(&special_tokens), InklingTemplate::V2),
            Err(RendererError::MissingSpecialToken { token }) if token == "<|content_xml|>",
        ));
    }

    #[test]
    fn test_inkling_renderer_tokenizer() {
        assert_eq!(renderer().tokenizer().vocabulary_size(), 270);
    }

    #[test]
    fn test_inkling_renderer_template() {
        assert_eq!(renderer().template(), InklingTemplate::V2);
    }

    #[test]
    fn test_inkling_renderer_maximum_sequence_length() {
        assert_eq!(renderer().maximum_sequence_length(), InklingTemplate::V2.maximum_sequence_length());
    }

    #[test]
    fn test_inkling_renderer_render() {
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "Be brief."),
            Message::text(Role::User, "Hi"),
            Message::text(Role::Assistant, "Hello!"),
            Message::text(Role::User, "Bye"),
        ]);
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    ("<|message_system|><|content_text|>Be brief.<|end_message|>", false),
                    (DEFAULT_EFFORT, false),
                    ("<|message_user|><|content_text|>Hi<|end_message|>", false),
                    ("<|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|>", true),
                    ("<|message_user|><|content_text|>Bye<|end_message|>", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_inkling_renderer_render_thinking_effort() {
        // Without messages, or with system messages only, the effort block ends the conversation.
        assert_eq!(
            renderer().render(&Conversation::default()),
            rendered(renderer().tokenizer(), &[(DEFAULT_EFFORT, false)], Vec::new()),
        );
        assert_eq!(
            renderer().render(&Conversation::new(vec![Message::text(Role::System, "Be helpful.")])),
            rendered(
                renderer().tokenizer(),
                &[("<|message_system|><|content_text|>Be helpful.<|end_message|>", false), (DEFAULT_EFFORT, false)],
                Vec::new(),
            ),
        );

        // Named efforts map to fixed values, and numeric efforts are spelled like Python floats except for zero.
        let cases = [
            (ReasoningEffort::Named("none".to_string()), "0"),
            (ReasoningEffort::Named("minimal".to_string()), "0.1"),
            (ReasoningEffort::Named("low".to_string()), "0.2"),
            (ReasoningEffort::Named("medium".to_string()), "0.7"),
            (ReasoningEffort::Named(" high ".to_string()), "0.9"),
            (ReasoningEffort::Named("xhigh".to_string()), "0.99"),
            (ReasoningEffort::Named("max".to_string()), "0.99"),
            (ReasoningEffort::Value(0.0), "0"),
            (ReasoningEffort::Value(-0.0), "0"),
            (ReasoningEffort::Value(0.35), "0.35"),
            (ReasoningEffort::Value(0.99), "0.99"),
            (ReasoningEffort::Value(1e-5), "1e-05"),
        ];
        for (effort, expected) in cases {
            let effort_block =
                format!("<|message_system|><|content_text|>Thinking effort level: {expected}<|end_message|>");
            assert_eq!(
                renderer().render(&Conversation::default().with_reasoning_effort(effort.clone())),
                rendered(renderer().tokenizer(), &[(&effort_block, false)], Vec::new()),
                "{effort:?}",
            );
        }

        // Reject unknown names and values outside the closed interval, including NaN.
        let effort = ReasoningEffort::Named("extreme".to_string());
        assert!(matches!(
            renderer().render(&Conversation::default().with_reasoning_effort(effort)),
            Err(RendererError::InvalidConversation { message })
                if message == "unknown reasoning effort `extreme`, expected `none`, `minimal`, `low`, `medium`, \
                `high`, `xhigh`, or `max`",
        ));
        assert!(matches!(
            renderer().render(&Conversation::default().with_reasoning_effort(ReasoningEffort::Value(1.0))),
            Err(RendererError::InvalidConversation { message })
                if message == "reasoning effort `1` is outside `[0.0, 0.99]`",
        ));
        assert!(matches!(
            renderer().render(&Conversation::default().with_reasoning_effort(ReasoningEffort::Value(f64::NAN))),
            Err(RendererError::InvalidConversation { message })
                if message == "reasoning effort `NaN` is outside `[0.0, 0.99]`",
        ));
    }

    #[test]
    fn test_inkling_renderer_render_tools() {
        let parameters = object(vec![
            ("type", JsonValue::String("object".to_string())),
            ("properties", object(vec![("city", object(vec![("type", JsonValue::String("string".to_string()))]))])),
        ]);
        let arguments = object(vec![
            ("days", JsonValue::Integer(3)),
            ("city", JsonValue::String("Paris".to_string())),
            (
                "options",
                object(vec![
                    ("units", JsonValue::String("metric".to_string())),
                    ("detail", JsonValue::Array(vec![JsonValue::Float(1.0), JsonValue::Null])),
                ]),
            ),
        ]);
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Paris?"),
            Message::text(Role::Assistant, "")
                .with_tool_call(ToolCall::new("get_weather", arguments).unwrap().with_id("call_1")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("sunny").with_call_id("call_1")),
            Message::text(Role::Assistant, "Sunny."),
        ])
        .with_tool(Tool::new("get_weather").with_description("Weather — précis.").with_parameters(parameters));

        // Tool specifications are sorted recursively, while only the top level of tool arguments is sorted.
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (
                        "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Weather — précis.\",\
                        \"name\":\"get_weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\
                        \"type\":\"object\"},\"type\":\"function\"}]<|end_message|>",
                        false,
                    ),
                    (DEFAULT_EFFORT, false),
                    ("<|message_user|><|content_text|>Paris?<|end_message|>", false),
                    (
                        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":\
                        {\"city\":\"Paris\",\"days\":3,\"options\":{\"units\":\"metric\",\"detail\":[1.0,null]}}}\
                        <|end_message|><|content_model_end_sampling|>",
                        true,
                    ),
                    ("<|message_tool|>get_weather<|content_text|>sunny<|end_message|>", false),
                    ("<|message_model|><|content_text|>Sunny.<|end_message|><|content_model_end_sampling|>", true),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_inkling_renderer_render_tool_defaults() {
        // The template replaces every false-valued schema with an empty object, even the Boolean schema `false`.
        let conversation = Conversation::default()
            .with_tool(Tool::new("f").with_type("").with_parameters(JsonValue::Null))
            .with_tool(
                Tool::new("g")
                    .with_parameters(JsonValue::Boolean(false))
                    .with_return_schema(object(vec![]))
                    .with_defer_loading(true),
            );
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (
                        concat!(
                            "<|message_system|>tool_declare<|content_xml|>",
                            r#"[{"description":"","name":"f","parameters":{},"type":"function"},"#,
                            r#"{"description":"","name":"g","parameters":{},"type":"function"}]"#,
                            "<|end_message|>",
                        ),
                        false,
                    ),
                    (DEFAULT_EFFORT, false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_inkling_renderer_render_tool_authors() {
        let first = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap().with_id("call");
        let second = ToolCall::new("g", JsonValue::Object(Vec::new())).unwrap().with_id("call");
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_tool_call(first),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("a").with_name("search").with_call_id("call")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("b").with_name("").with_call_id("call")),
            Message::new(Role::Assistant).with_tool_call(second),
            Message::new(Role::Tool)
                .with_tool_result(ToolResult::new("c").with_call_id("other"))
                .with_tool_result(ToolResult::new("d")),
        ]);

        // A non-empty name takes precedence. The second result uses both matching calls, even the later one. One
        // message can hold several results.
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (DEFAULT_EFFORT, false),
                    (
                        "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|>\
                        <|content_model_end_sampling|>",
                        true,
                    ),
                    ("<|message_tool|>search<|content_text|>a<|end_message|>", false),
                    ("<|message_tool|>fg<|content_text|>b<|end_message|>", false),
                    (
                        "<|message_model|>g<|content_invoke_tool_json|>{\"name\":\"g\",\"args\":{}}<|end_message|>\
                        <|content_model_end_sampling|>",
                        true,
                    ),
                    ("<|message_tool|><|content_text|>c<|end_message|>", false),
                    ("<|message_tool|><|content_text|>d<|end_message|>", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_inkling_renderer_render_assistant_messages() {
        let conversation = Conversation::new(vec![
            Message::text(Role::User, ""),
            Message::new(Role::Assistant).with_reasoning("Think.").with_text(""),
            Message::new(Role::Assistant)
                .with_reasoning("Think.")
                .with_content_part(ContentPart::Text(String::new())),
            Message::new(Role::Assistant),
            Message::new(Role::Assistant).with_name("helper").with_reasoning("").with_text("Hi"),
            Message::text(Role::Assistant, ""),
        ]);

        // Only the empty scalar is omitted alongside reasoning. Every assistant message ends with the stop token.
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (DEFAULT_EFFORT, false),
                    ("<|message_user|><|content_text|><|end_message|>", false),
                    ("<|message_model|><|content_thinking|>Think.<|end_message|><|content_model_end_sampling|>", true),
                    ("<|message_model|><|content_thinking|>Think.<|end_message|>", true),
                    ("<|message_model|><|content_text|><|end_message|><|content_model_end_sampling|>", true),
                    ("<|content_model_end_sampling|>", true),
                    ("<|message_model|>helper<|content_text|>Hi<|end_message|><|content_model_end_sampling|>", true),
                    ("<|message_model|><|content_text|><|end_message|><|content_model_end_sampling|>", true),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_inkling_renderer_render_images() {
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Look.").with_content_part(ContentPart::Image { token_count: 2 }),
            Message::new(Role::Tool)
                .with_tool_result(ToolResult::new(vec![ContentPart::Image { token_count: 1 }]).with_name("camera")),
        ]);
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (DEFAULT_EFFORT, false),
                    ("<|message_user|><|content_text|>Look.<|end_message|>", false),
                    ("<|message_user|><|content_image|><|unused_200054|><|unused_200054|><|end_message|>", false),
                    ("<|message_tool|>camera<|content_image|><|unused_200054|><|end_message|>", false),
                ],
                vec![39..41, 50..51],
            ),
        );
    }

    #[test]
    fn test_inkling_renderer_render_sampled_tokens() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();

        // The model spells the arguments with a space that the renderer does not write after a colon.
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let call_text = "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"x\": 1}}\
                         <|end_message|><|content_model_end_sampling|>";
        let call = tokens(tokenizer, call_text);
        let conversation = conversation
            .with_message(renderer.parse(&call).unwrap().with_sampled_tokens(call.clone()))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("done").with_name("f")));

        // Each prompt starts with the previous prompt followed by the sampled response.
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        let answer_text = "<|message_model|><|content_text|>Bye<|end_message|><|content_model_end_sampling|>";
        let answer = tokens(tokenizer, answer_text);
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(answer.clone()));
        let rendered_conversation = renderer.render(&conversation).unwrap();
        assert_sampled_response(&next_prompt, &prompt, &call, 0);
        assert_sampled_response(&rendered_conversation, &prompt, &call, 0);
        assert_sampled_response(&rendered_conversation, &next_prompt, &answer, 1);

        // The observed result between the two responses belongs entirely to the context.
        let result = prompt.tokens().len() + call.len()..next_prompt.tokens().len();
        assert_eq!(
            &rendered_conversation.tokens()[result.clone()],
            tokens(tokenizer, "<|message_tool|>f<|content_text|>done<|end_message|>"),
        );
        assert_eq!(&rendered_conversation.supervision()[result.clone()], vec![false; result.len()]);
    }

    #[test]
    fn test_inkling_renderer_render_sampled_tokens_unfinished() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let user = format!("{DEFAULT_EFFORT}<|message_user|><|content_text|>Hi<|end_message|>");
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();

        // The last message keeps its unfinished block, even when the message also has authored fields.
        let unfinished_text = "<|message_model|><|content_text|>Hel";
        let unfinished = tokens(tokenizer, unfinished_text);
        let conversation = conversation.with_message(
            Message::text(Role::Assistant, "Ignored")
                .with_name("ignored")
                .with_sampled_tokens(unfinished.clone()),
        );
        let rendered_conversation = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered_conversation, &prompt, &unfinished, 0);
        assert_eq!(rendered_conversation.tokens().len(), prompt.tokens().len() + unfinished.len());

        // Before a later user message, the renderer supplies both missing delimiters as context.
        let conversation = conversation.with_message(Message::text(Role::User, "Go on"));
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (&user, false),
                (unfinished_text, true),
                (
                    "<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>Go on<|end_message|>",
                    false,
                ),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(next_prompt.tokens(), expected.tokens());
        assert_eq!(next_prompt.supervision(), expected.supervision());

        let answer =
            tokens(tokenizer, "<|message_model|><|content_text|>Ok<|end_message|><|content_model_end_sampling|>");
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(answer.clone()));
        let rendered_conversation = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered_conversation, &prompt, &unfinished, 0);
        assert_sampled_response(&rendered_conversation, &next_prompt, &answer, 1);

        // A response truncated between blocks needs only its stop token.
        let thinking_text = "<|message_model|><|content_thinking|>Hm<|end_message|>";
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, thinking_text)),
            Message::text(Role::User, "Go on"),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (&user, false),
                (thinking_text, true),
                ("<|content_model_end_sampling|><|message_user|><|content_text|>Go on<|end_message|>", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
    }

    #[test]
    fn test_inkling_renderer_render_sampled_tokens_positions() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let answer_text = "<|message_model|><|content_text|>Bye<|end_message|><|content_model_end_sampling|>";
        let answer = Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, answer_text));

        // The effort block precedes a sampled response even when the response starts the conversation.
        let rendered_conversation = renderer.render(&Conversation::new(vec![answer.clone()])).unwrap();
        let expected = rendered(tokenizer, &[(DEFAULT_EFFORT, false), (answer_text, true)], Vec::new()).unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());

        // Sampled tokens can follow a system message and other sampled tokens that end with the stop token.
        let conversation = Conversation::new(vec![Message::text(Role::System, "Be brief."), answer.clone(), answer]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let system = format!("<|message_system|><|content_text|>Be brief.<|end_message|>{DEFAULT_EFFORT}");
        let expected = rendered(tokenizer, &[(&system, false), (answer_text, true), (answer_text, true)], Vec::new())
            .unwrap()
            .with_sampled_spans(vec![41..48, 48..55])
            .unwrap();
        assert_eq!(rendered_conversation, expected);
    }

    #[test]
    fn test_inkling_renderer_render_sampled_tokens_malformed_call() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();

        // A named tool result can follow sampled tokens that do not parse.
        let malformed_text =
            "<|message_model|>f<|content_invoke_tool_json|>{<|end_message|><|content_model_end_sampling|>";
        let malformed = tokens(tokenizer, malformed_text);
        assert!(matches!(
            renderer.parse(&malformed),
            Err(RendererError::MalformedResponse { message })
                if message == "the payload of the tool call block at position 0 is not valid: invalid JSON: unexpected \
                    end of input at byte 1",
        ));
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_sampled_tokens(malformed),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("done").with_name("f")),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (DEFAULT_EFFORT, false),
                (malformed_text, true),
                ("<|message_tool|>f<|content_text|>done<|end_message|>", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
    }

    #[test]
    fn test_inkling_renderer_render_sampled_tokens_errors() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();

        // Sampling cannot resume immediately after an unfinished response.
        let unfinished = Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "<|message_model|>"));
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi"), unfinished.clone(), unfinished]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 2 follows sampled tokens that do not \
                    end with a stop token",
        ));

        // Inkling ends sampling at the dedicated stop token, even if a new model block follows.
        let continued = tokens(tokenizer, "<|content_model_end_sampling|><|message_model|>");
        assert!(matches!(
            renderer.render(&Conversation::new(vec![Message::new(Role::Assistant).with_sampled_tokens(continued)])),
            Err(RendererError::InvalidConversation { message })
                if message == "the sampled tokens of the `assistant` message at index 0 continue after the stop token \
                    `<|content_model_end_sampling|>` at position 0",
        ));
    }

    #[test]
    fn test_inkling_renderer_render_literal_text() {
        // Text that spells special tokens is encoded as ordinary text.
        let conversation = Conversation::new(vec![Message::text(Role::User, "<|end_message|>")]);
        let mut expected_tokens =
            tokens(renderer().tokenizer(), &format!("{DEFAULT_EFFORT}<|message_user|><|content_text|>"));
        expected_tokens.extend("<|end_message|>".bytes().map(TokenId::from));
        expected_tokens.extend(tokens(renderer().tokenizer(), "<|end_message|>"));
        let supervision = vec![false; expected_tokens.len()];
        assert_eq!(renderer().render(&conversation), RenderedConversation::new(expected_tokens, supervision));
    }

    #[test]
    fn test_inkling_renderer_render_errors() {
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")])
            .with_tool(ToolNamespace::new("files").with_tool(Tool::new("read")));
        assert_eq!(
            renderer().render(&conversation),
            Err(RendererError::InvalidConversation {
                message: "the Inkling 2 format has no tool namespaces".to_string(),
            }),
        );

        for message in [Message::new(Role::Developer), Message::text(Role::Developer, "A")] {
            assert!(matches!(
                renderer().render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation { message })
                    if message == "the Inkling 2 format has no developer messages",
            ));
        }

        // Images belong to user and tool messages.
        let message = Message::new(Role::Assistant).with_content_part(ContentPart::Image { token_count: 1 });
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "images are only supported in `user` and `tool` messages, not in `assistant` messages",
        ));
        let message = Message::new(Role::System).with_content_part(ContentPart::Image { token_count: 1 });
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "images are only supported in `user` and `tool` messages, not in `system` messages",
        ));

        let message = Message::new(Role::User).with_content_part(ContentPart::ImageGrid { rows: 2, columns: 3 });
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message }) if message == "the Inkling 2 format has no image grids",
        ));

        // Audio and video are unsupported even for the roles that can send images.
        let message = Message::new(Role::User).with_content_part(ContentPart::Audio { token_count: 1 });
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "the Inkling 2 format accepts only text and images",
        ));
        let video = ContentPart::video(1, [Duration::ZERO]);
        let message = Message::new(Role::Tool).with_tool_result(ToolResult::new(vec![video]));
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "the Inkling 2 format accepts only text and images",
        ));

        // A named assistant can only call the function with its name.
        let tool_call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let message = Message::new(Role::Assistant).with_name("helper").with_tool_call(tool_call);
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "assistant name `helper` does not match the function name `f` of its tool call",
        ));

        // The format has no blocks for these parts.
        let message = Message::new(Role::Assistant).with_commentary("A");
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message }) if message == "the Inkling 2 format has no commentary",
        ));
        let message = Message::new(Role::Tool).with_tool_result(ToolResult::new("A").with_is_error(true));
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "the Inkling 2 format has no failed tool results",
        ));

        // The sorted arguments still use strict JSON serialization.
        let arguments = object(vec![("x", JsonValue::Float(f64::INFINITY))]);
        let message = Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", arguments).unwrap());
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::Json(JsonError::Invalid { message }))
                if message == "cannot serialize the non-finite float `inf`",
        ));
    }

    #[test]
    #[ignore = "requires the Inkling 2 release directory in `RYFT_INKLING_2_RELEASE_DIRECTORY`"]
    fn test_inkling_renderer_render_release_parity() {
        /// Conversation with the tokens and the supervision mask that the chat template of the Inkling 2 Mini release
        /// produces for it with the reference tokenizer.
        struct ReleaseParityCase {
            /// Name of the case.
            name: &'static str,

            /// Input to the reference chat template, expressed as a Ryft conversation.
            conversation: Conversation,

            /// Tokens of the rendered conversation.
            tokens: &'static [TokenId],

            /// Supervision of every token, as one `1` (supervised) or `0` character per token.
            supervision: &'static str,
        }

        let renderer = release_renderer();
        let greeting =
            Conversation::new(vec![Message::text(Role::User, "Hi"), Message::text(Role::Assistant, "Hello!")]);

        let parameters = JsonValue::parse(indoc! {r#"
            {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"]
            }
        "#})
        .unwrap();
        let weather = Tool::new("get_weather")
            .with_description("Returns the <b>forecast</b> for a city's weather & more — précis.")
            .with_parameters(parameters);
        let paris = JsonValue::parse(r#"{"days":3,"city":"Paris"}"#).unwrap();
        let tokyo =
            JsonValue::parse(r#"{"city":"Tokyo","ratio":0.5,"nested":{"b":[1,2],"a":null},"flag":true}"#).unwrap();

        let scale = JsonValue::parse(indoc! {r#"
            {
                "z": 1.0,
                "tiny": 1e-07,
                "big": 1e+16,
                "text": "a\"b\\c\né\u0001",
                "list": [1.5, -2, false, null]
            }
        "#})
        .unwrap();

        let cases = [
            ReleaseParityCase {
                name: "single_turn",
                conversation: Conversation::new(vec![
                    Message::text(Role::User, "What is 2 + 2?"),
                    Message::text(Role::Assistant, "4"),
                ]),
                tokens: &[
                    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 1775,
                    149884, 220, 17, 196986, 220, 17, 30, 200010, 200001, 200004, 19, 200010, 200006,
                ],
                supervision: "0000000000000000000000011111",
            },
            ReleaseParityCase {
                name: "system_and_multi_turn",
                conversation: Conversation::new(vec![
                    Message::text(Role::System, "You are terse."),
                    Message::text(Role::User, "Name a prime."),
                    Message::text(Role::Assistant, "7"),
                    Message::text(Role::User, "Another."),
                    Message::text(Role::Assistant, "11"),
                ]),
                tokens: &[
                    200002, 200004, 1735, 149914, 172044, 13, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25,
                    220, 15, 13, 24, 200010, 200000, 200004, 1353, 149878, 152200, 13, 200010, 200001, 200004, 22,
                    200010, 200006, 200000, 200004, 83355, 13, 200010, 200001, 200004, 68052, 200010, 200006,
                ],
                supervision: "00000000000000000000000000111110000011111",
            },
            ReleaseParityCase {
                name: "generation_prompt",
                conversation: Conversation::new(vec![Message::text(Role::User, "Tell me a joke.")]),
                tokens: &[
                    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 34751,
                    149991, 149878, 193279, 13, 200010,
                ],
                supervision: "00000000000000000000",
            },
            ReleaseParityCase {
                name: "reasoning",
                conversation: Conversation::new(vec![
                    Message::text(Role::User, "Is 91 prime?"),
                    Message::new(Role::Assistant).with_reasoning("91 = 7 × 13.").with_text("No, 91 = 7 × 13."),
                ])
                .with_reasoning_effort(ReasoningEffort::Named("low".to_string())),
                tokens: &[
                    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 17, 200010, 200000, 200004, 1583, 220,
                    70631, 152200, 30, 200010, 200001, 200008, 70631, 196977, 220, 22, 150766, 220, 68079, 13, 200010,
                    200001, 200004, 982, 11, 220, 70631, 196977, 220, 22, 150766, 220, 68079, 13, 200010, 200006,
                ],
                supervision: "0000000000000000000011111111111111111111111111",
            },
            ReleaseParityCase {
                name: "effort_none",
                conversation: greeting.clone().with_reasoning_effort(ReasoningEffort::Named("none".to_string())),
                tokens: &[
                    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 4896, 200010,
                    200001, 200004, 32269, 0, 200010, 200006,
                ],
                supervision: "00000000000000111111",
            },
            ReleaseParityCase {
                name: "effort_number",
                conversation: greeting.with_reasoning_effort(ReasoningEffort::Value(0.35)),
                tokens: &[
                    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 68337, 200010, 200000, 200004, 4896,
                    200010, 200001, 200004, 32269, 0, 200010, 200006,
                ],
                supervision: "0000000000000000111111",
            },
            ReleaseParityCase {
                name: "tool_call_round_trip",
                conversation: Conversation::new(vec![
                    Message::text(Role::User, "Weather in Paris for 3 days?"),
                    Message::text(Role::Assistant, "")
                        .with_tool_call(ToolCall::new("get_weather", paris).unwrap().with_id("call_1")),
                    Message::new(Role::Tool).with_tool_result(
                        ToolResult::new(r#"{"forecast":["sun","rain","sun"]}"#).with_call_id("call_1"),
                    ),
                    Message::text(Role::Assistant, "Sun, then rain, then sun."),
                ])
                .with_tool(weather.clone()),
                tokens: &[
                    200002, 2251, 62, 76529, 200024, 58, 90, 1, 70469, 1, 25, 1, 80116, 149876, 196982, 65, 29, 92058,
                    27, 14, 65, 29, 149887, 149878, 152652, 6, 82, 154046, 196992, 150033, 150220, 163113, 13, 1, 11,
                    1, 930, 1, 25, 1, 832, 62, 30847, 1, 11, 1, 71968, 1, 25, 90, 1, 71961, 1, 25, 90, 1, 2958, 1, 25,
                    90, 1, 1008, 1, 25, 1, 1485, 1, 92, 11, 1, 70095, 1, 25, 90, 1, 1008, 1, 25, 1, 4252, 1, 92, 92,
                    11, 1, 69812, 1, 25, 58, 1, 2958, 1, 60, 11, 1, 1008, 1, 25, 1, 3156, 1, 92, 11, 1, 1008, 1, 25, 1,
                    36404, 1, 92, 60, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010,
                    200000, 200004, 35120, 149881, 152717, 149887, 220, 18, 151135, 30, 200010, 200001, 832, 62, 30847,
                    200049, 90, 1, 930, 1, 25, 1, 832, 62, 30847, 1, 11, 1, 70747, 1, 25, 90, 1, 2958, 1, 25, 1, 3967,
                    1, 11, 1, 70095, 1, 25, 18, 92, 92, 200010, 200006, 200003, 832, 62, 30847, 200004, 90, 1, 92058,
                    1, 25, 58, 1, 3705, 1, 11, 1, 1650, 1, 11, 1, 3705, 1, 60, 92, 200010, 200001, 200004, 3744, 11,
                    150126, 154005, 11, 150126, 151483, 13, 200010, 200006,
                ],
                supervision: concat!(
                    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "0000000000000000000000000000000000000001111111111111111111111111111111111111100000000000000000000",
                    "00000111111111111",
                ),
            },
            ReleaseParityCase {
                name: "tool_call_with_reasoning_and_text",
                conversation: Conversation::new(vec![
                    Message::text(Role::System, "Use tools when needed."),
                    Message::text(Role::User, "Check Tokyo."),
                    Message::new(Role::Assistant)
                        .with_reasoning("I should call the tool.")
                        .with_text("Checking now.")
                        .with_tool_call(ToolCall::new("get_weather", tokyo).unwrap().with_id("call_a")),
                    Message::new(Role::Tool).with_tool_result(ToolResult::new("cloudy").with_name("get_weather")),
                    Message::text(Role::Assistant, "It is cloudy in Tokyo."),
                ])
                .with_tool(weather),
                tokens: &[
                    200002, 2251, 62, 76529, 200024, 58, 90, 1, 70469, 1, 25, 1, 80116, 149876, 196982, 65, 29, 92058,
                    27, 14, 65, 29, 149887, 149878, 152652, 6, 82, 154046, 196992, 150033, 150220, 163113, 13, 1, 11,
                    1, 930, 1, 25, 1, 832, 62, 30847, 1, 11, 1, 71968, 1, 25, 90, 1, 71961, 1, 25, 90, 1, 2958, 1, 25,
                    90, 1, 1008, 1, 25, 1, 1485, 1, 92, 11, 1, 70095, 1, 25, 90, 1, 1008, 1, 25, 1, 4252, 1, 92, 92,
                    11, 1, 69812, 1, 25, 58, 1, 2958, 1, 60, 11, 1, 1008, 1, 25, 1, 3156, 1, 92, 11, 1, 1008, 1, 25, 1,
                    36404, 1, 92, 60, 200010, 200002, 200004, 1795, 152804, 150075, 151835, 13, 200010, 200002, 200004,
                    34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 3598, 182416, 13, 200010,
                    200001, 200008, 40, 150201, 151272, 149876, 151955, 13, 200010, 200001, 200004, 3598, 279, 150386,
                    13, 200010, 200001, 832, 62, 30847, 200049, 90, 1, 930, 1, 25, 1, 832, 62, 30847, 1, 11, 1, 70747,
                    1, 25, 90, 1, 2958, 1, 25, 1, 34664, 1, 11, 1, 3385, 1, 25, 1750, 11, 1, 112324, 1, 25, 90, 1, 65,
                    1, 25, 58, 16, 11, 17, 60, 11, 1, 64, 1, 25, 2451, 92, 11, 1, 34981, 1, 25, 15, 13, 20, 92, 92,
                    200010, 200006, 200003, 832, 62, 30847, 200004, 365, 275, 1971, 200010, 200001, 200004, 1256,
                    149884, 151731, 275, 1971, 149881, 182416, 13, 200010, 200006,
                ],
                supervision: concat!(
                    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "0000000000000000000000000000000000000000001111111111111111111111111111111111111111111111111111111",
                    "11111111111111111111111111111000000000111111111111",
                ),
            },
            ReleaseParityCase {
                name: "image_and_text_parts",
                conversation: Conversation::new(vec![
                    Message::text(Role::User, "Describe this image.")
                        .with_content_part(ContentPart::Image { token_count: 1 }),
                    Message::text(Role::Assistant, "A cat on a mat."),
                ]),
                tokens: &[
                    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 30777,
                    39891, 149928, 150641, 13, 200010, 200000, 200005, 200054, 200010, 200001, 200004, 32, 151683,
                    149894, 149878, 151131, 13, 200010, 200006,
                ],
                supervision: "0000000000000000000000001111111111",
            },
            ReleaseParityCase {
                name: "empty_user_message",
                conversation: Conversation::new(vec![
                    Message::text(Role::User, ""),
                    Message::text(Role::Assistant, "You sent nothing."),
                ]),
                tokens: &[
                    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 200010,
                    200001, 200004, 1735, 150678, 153575, 13, 200010, 200006,
                ],
                supervision: "00000000000000011111111",
            },
            ReleaseParityCase {
                name: "assistant_name_and_float_arguments",
                conversation: Conversation::new(vec![
                    Message::text(Role::User, "Scale it."),
                    Message::text(Role::Assistant, "")
                        .with_name("scale")
                        .with_tool_call(ToolCall::new("scale", scale).unwrap()),
                    Message::new(Role::Tool).with_tool_result(
                        ToolResult::new(vec![
                            ContentPart::Text("done".to_string()),
                            ContentPart::Text("really".to_string()),
                        ])
                        .with_name("scale"),
                    ),
                ])
                .with_tool(Tool::new("scale").with_parameters(JsonValue::parse(r#"{"type":"object"}"#).unwrap()))
                .with_reasoning_effort(ReasoningEffort::Named("xhigh".to_string())),
                tokens: &[
                    200002, 2251, 62, 76529, 200024, 58, 90, 1, 70469, 1, 25, 68723, 11, 1, 930, 1, 25, 1, 2275, 1, 11,
                    1, 71968, 1, 25, 90, 1, 1008, 1, 25, 1, 3156, 1, 92, 11, 1, 1008, 1, 25, 1, 36404, 1, 92, 60,
                    200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 68436, 200010, 200000, 200004,
                    31448, 149921, 13, 200010, 200001, 2275, 200049, 90, 1, 930, 1, 25, 1, 2275, 1, 11, 1, 70747, 1,
                    25, 90, 1, 3197, 1, 25, 16, 68, 10, 68080, 11, 1, 1229, 1, 25, 58, 16, 13, 20, 11, 12, 17, 11,
                    2121, 11, 2451, 60, 11, 1, 911, 1, 25, 1, 64, 59, 1, 65, 68566, 66, 59, 68229, 59, 84, 68128, 16,
                    1, 11, 1, 31457, 1, 25, 16, 68, 12, 68620, 11, 1, 89, 1, 25, 16, 13, 15, 92, 92, 200010, 200006,
                    200003, 2275, 200004, 2503, 200010, 200003, 2275, 200004, 70866, 200010,
                ],
                supervision: concat!(
                    "0000000000000000000000000000000000000000000000000000000000000001111111111111111111111111111111111",
                    "1111111111111111111111111111111111111111111111110000000000",
                ),
            },
            ReleaseParityCase {
                name: "only_system",
                conversation: Conversation::new(vec![Message::text(Role::System, "Be helpful.")]),
                tokens: &[
                    200002, 200004, 1618, 160385, 13, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15,
                    13, 24, 200010,
                ],
                supervision: "000000000000000000",
            },
        ];

        for case in cases {
            let name = case.name;
            let expected_supervision = case.supervision.chars().map(|character| character == '1').collect::<Vec<_>>();
            let rendered = renderer.render(&case.conversation).unwrap();
            assert_eq!(rendered.tokens(), case.tokens, "{name}");
            assert_eq!(rendered.supervision(), expected_supervision.as_slice(), "{name}");
        }
    }

    #[test]
    fn test_inkling_renderer_render_with_alignment() {
        let renderer = renderer();
        let f = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap().with_id("call");
        let g = ToolCall::new("g", JsonValue::Object(Vec::new())).unwrap().with_id("call");
        let sampled = tokens(renderer.tokenizer(), "<|message_model|><|content_text|>B");
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "S"),
            Message::new(Role::Assistant).with_reasoning("Hm").with_text("").with_tool_call(f),
            Message::new(Role::Tool).with_tool_result(
                ToolResult::new(vec![ContentPart::Text("a".to_string()), ContentPart::Image { token_count: 1 }])
                    .with_call_id("call"),
            ),
            Message::new(Role::User),
            Message::new(Role::Assistant).with_tool_call(g),
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_sampled_tokens(sampled),
            Message::text(Role::User, "C"),
        ])
        .with_tool(Tool::new("f"));
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render(&conversation).unwrap());

        // Both calls with the identifier of the tool result supply its author, which every block of the result repeats.
        let declaration = r#"{"description":"","name":"f","parameters":{},"type":"function"}"#;
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                (
                    &format!(
                        "<|message_system|>tool_declare<|content_xml|>[{declaration}]<|end_message|>\
                        <|message_system|><|content_text|>",
                    ),
                    &[],
                ),
                ("S", &[0]),
                (&format!("<|end_message|>{DEFAULT_EFFORT}<|message_model|><|content_thinking|>"), &[]),
                ("Hm", &[1]),
                ("<|end_message|><|message_model|>", &[]),
                ("f", &[1]),
                (r#"<|content_invoke_tool_json|>{"name":"#, &[]),
                (r#""f""#, &[1]),
                (r#","args":"#, &[]),
                ("{}", &[1]),
                ("}<|end_message|><|content_model_end_sampling|><|message_tool|>", &[]),
                ("f", &[1]),
                ("g", &[4]),
                ("<|content_text|>", &[]),
                ("a", &[2]),
                ("<|end_message|><|message_tool|>", &[]),
                ("f", &[1]),
                ("g", &[4]),
                ("<|content_image|>", &[]),
                ("<|unused_200054|>", &[2]),
                ("<|end_message|><|message_model|>", &[]),
                ("g", &[4]),
                (r#"<|content_invoke_tool_json|>{"name":"#, &[]),
                (r#""g""#, &[4]),
                (r#","args":"#, &[]),
                ("{}", &[4]),
                ("}<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>", &[]),
                ("Hi", &[5]),
                ("<|end_message|>", &[]),
                ("<|message_model|><|content_text|>B", &[6]),
                ("<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>", &[]),
                ("C", &[7]),
                ("<|end_message|>", &[]),
            ],
        );

        // Every message is a turn. The user message without content has no tokens, so there is no range for turn 3.
        let reasoning = "<|message_model|><|content_thinking|>Hm<|end_message|>";
        let first_call = r#"<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{}}<|end_message|>"#;
        let second_call = r#"<|message_model|>g<|content_invoke_tool_json|>{"name":"g","args":{}}<|end_message|>"#;
        let text = "<|message_tool|>fg<|content_text|>a<|end_message|>";
        let image = "<|message_tool|>fg<|content_image|><|unused_200054|><|end_message|>";
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                ("<|message_system|><|content_text|>S<|end_message|>", Turn::new(0, vec![0])),
                (&format!("{reasoning}{first_call}<|content_model_end_sampling|>"), Turn::new(1, vec![1])),
                (&format!("{text}{image}"), Turn::new(2, vec![2])),
                (&format!("{second_call}<|content_model_end_sampling|>"), Turn::new(4, vec![4])),
                ("<|message_user|><|content_text|>Hi<|end_message|>", Turn::new(5, vec![5])),
                (
                    "<|message_model|><|content_text|>B<|end_message|><|content_model_end_sampling|>",
                    Turn::new(6, vec![6]),
                ),
                ("<|message_user|><|content_text|>C<|end_message|>", Turn::new(7, vec![7])),
            ],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[
                (declaration, Region::ToolDeclaration { tool: 0 }),
                ("<|message_system|><|content_text|>S<|end_message|>", Region::Part { message: 0, part: 0 }),
                (DEFAULT_EFFORT, Region::Setting),
                (reasoning, Region::Part { message: 1, part: 0 }),
                (first_call, Region::Part { message: 1, part: 2 }),
                (&format!("{text}{image}"), Region::Part { message: 2, part: 0 }),
                (second_call, Region::Part { message: 4, part: 0 }),
                ("<|message_user|><|content_text|>Hi<|end_message|>", Region::Part { message: 5, part: 0 }),
                ("<|message_user|><|content_text|>C<|end_message|>", Region::Part { message: 7, part: 0 }),
            ],
        );
    }

    #[test]
    fn test_inkling_renderer_render_prompt() {
        // The model samples its own header.
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        assert_eq!(
            renderer().render_prompt(&conversation),
            rendered(
                renderer().tokenizer(),
                &[(DEFAULT_EFFORT, false), ("<|message_user|><|content_text|>Hi<|end_message|>", false)],
                Vec::new(),
            ),
        );

        // No prompt can follow a response that sampling left unfinished.
        let unfinished = tokens(renderer().tokenizer(), "<|message_model|><|content_text|>Hel");
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(unfinished));
        assert!(matches!(
            renderer().render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt cannot follow sampled tokens that do not end with a stop token",
        ));

        // A malformed message takes precedence over an invalid prompt ending.
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi").with_sampled_tokens(vec![65])]);
        assert!(matches!(
            renderer().render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the `user` message at index 0 cannot have sampled tokens",
        ));
    }

    #[test]
    fn test_inkling_renderer_render_prompt_incomplete_sampled_tokens() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let response = "<|message_model|><|content_thinking|>Hm<|end_message|>\
            <|message_model|><|content_text|>A<|end_message|><|content_model_end_sampling|>";
        assert_resumed(&renderer, &conversation, &tokens(renderer.tokenizer(), response));
    }

    #[test]
    fn test_inkling_renderer_render_prompt_incomplete_message() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let assistant = Message::new(Role::Assistant);
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();

        // If the last part is text or reasoning, it has no `<|end_message|>`, even if it is empty. A tool call is
        // always complete.
        for (message, expected) in [
            (assistant.clone().with_reasoning("Hm"), "<|message_model|><|content_thinking|>Hm"),
            (
                assistant.clone().with_reasoning("Hm").with_text(""),
                "<|message_model|><|content_thinking|>Hm<|end_message|><|message_model|><|content_text|>",
            ),
            (
                assistant.with_text("A").with_tool_call(call),
                "<|message_model|><|content_text|>A<|end_message|>\
                <|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|>",
            ),
        ] {
            assert_continued(&renderer, renderer.tokenizer(), &conversation, message, expected);
        }

        // The new message starts after the stop token of a complete one.
        let answered = conversation.clone().with_message(Message::text(Role::Assistant, "A"));
        let message = Message::text(Role::Assistant, "B");
        let expected = "<|message_model|><|content_text|>B";
        assert_continued(&renderer, renderer.tokenizer(), &answered, message, expected);

        // An unfinished response cannot be continued by a message.
        let sampled = Message::new(Role::Assistant)
            .with_sampled_tokens(tokens(renderer.tokenizer(), "<|message_model|><|content_text|>A"));
        let message = Message::text(Role::Assistant, "B").with_is_complete(false);
        assert!(matches!(
            renderer.render_prompt(&conversation.with_message(sampled).with_message(message)),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 2 follows sampled tokens that do not \
                    end with a stop token",
        ));
    }

    #[test]
    #[ignore = "requires the Inkling 2 release directory in `RYFT_INKLING_2_RELEASE_DIRECTORY`"]
    fn test_inkling_renderer_render_prompt_sampled_tokens_release_parity() {
        let renderer = release_renderer();
        let tokenizer = renderer.tokenizer();

        // The model spells `Hello` in two pieces, which the release tokenizer does not produce for that text.
        let pieces = [tokens(tokenizer, "Hel"), tokens(tokenizer, "lo")].concat();
        assert_ne!(pieces, tokens(tokenizer, "Hello"));
        let sampled = [
            tokens(tokenizer, "<|message_model|><|content_text|>"),
            pieces,
            tokens(tokenizer, "<|end_message|><|content_model_end_sampling|>"),
        ]
        .concat();
        let response = renderer.parse(&sampled).unwrap();
        assert_eq!(response, Message::text(Role::Assistant, "Hello"));

        // The next prompt keeps the sampled spelling after the first prompt.
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let conversation = conversation
            .with_message(response.with_sampled_tokens(sampled.clone()))
            .with_message(Message::text(Role::User, "Bye"));
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        assert_sampled_response(&next_prompt, &prompt, &sampled, 0);
    }

    #[test]
    fn test_inkling_renderer_render_prompt_with_alignment() {
        // The format has no generation prefix, so a valid prompt has the same tokens and labels as the conversation.
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let aligned = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output(), renderer.render_with_alignment(&conversation).unwrap().output());
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                (&format!("{DEFAULT_EFFORT}<|message_user|><|content_text|>"), &[]),
                ("Hi", &[0]),
                ("<|end_message|>", &[]),
            ],
        );

        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(vec![1]));
        assert!(matches!(
            renderer.render_prompt_with_alignment(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt cannot follow sampled tokens that do not end with a stop token",
        ));
    }

    #[test]
    fn test_inkling_renderer_stop_tokens() {
        let renderer = renderer();
        assert_eq!(renderer.stop_tokens(), &[renderer.tokenizer().token_id("<|content_model_end_sampling|>").unwrap()]);
    }

    #[test]
    fn test_inkling_renderer_parse() {
        let renderer = renderer();

        // An assistant message with sorted argument names survives rendering and parsing.
        let arguments = object(vec![
            ("city", JsonValue::String("Tokyo".to_string())),
            ("nested", object(vec![("b", JsonValue::Array(vec![JsonValue::Integer(1)])), ("a", JsonValue::Null)])),
        ]);
        let message = Message::new(Role::Assistant)
            .with_reasoning("Let me check.")
            .with_text("Checking.")
            .with_tool_call(ToolCall::new("get_weather", arguments).unwrap());
        let rendered = renderer.render(&Conversation::new(vec![message.clone()])).unwrap();
        let sampled = supervised_tokens(&rendered);
        assert_eq!(renderer.parse(&sampled), Ok(message.clone()));
        assert_eq!(renderer.parse(&sampled[..sampled.len() - 1]), Ok(message));

        // An explicit empty block is distinct from a response without any blocks.
        let empty = Message::text(Role::Assistant, "");
        let rendered = renderer.render(&Conversation::new(vec![empty.clone()])).unwrap();
        assert_eq!(renderer.parse(&supervised_tokens(&rendered)), Ok(empty));
        let empty_part = Message::new(Role::Assistant)
            .with_reasoning("Think.")
            .with_content_part(ContentPart::Text(String::new()));
        let rendered = renderer.render(&Conversation::new(vec![empty_part.clone()])).unwrap();
        assert_eq!(renderer.parse(&supervised_tokens(&rendered)), Ok(empty_part));

        assert_eq!(renderer.parse(&[]), Ok(Message::new(Role::Assistant)));
        assert_eq!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|content_model_end_sampling|>")),
            Ok(Message::new(Role::Assistant)),
        );
    }

    #[test]
    fn test_inkling_renderer_parse_tool_call_depth() {
        // The envelope adds one level of nesting to an argument object at the JSON depth limit.
        let arguments = JsonValue::parse(&format!(r#"{{"x":{}0{}}}"#, "[".repeat(127), "]".repeat(127))).unwrap();
        let message = Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", arguments).unwrap());
        let renderer = renderer();
        let rendered = renderer.render(&Conversation::new(vec![message.clone()])).unwrap();
        assert_eq!(renderer.parse(&supervised_tokens(&rendered)), Ok(message));
    }

    #[test]
    fn test_inkling_renderer_parse_repeated_fields() {
        let renderer = renderer();
        for payload in REPEATED_TOOL_CALL_FIELDS {
            let response = format!("<|content_invoke_tool_json|>{payload}<|end_message|>");
            assert!(matches!(
                renderer.parse(&tokens(renderer.tokenizer(), &response)),
                Err(RendererError::MalformedResponse { message })
                    if message == "the payload of the tool call block at position 0 must be a JSON object with exactly a \
                    string `name` and an object `args`",
            ));
        }
    }

    #[test]
    fn test_inkling_renderer_parse_lenient_blocks() {
        // Blocks may omit `<|message_model|>`, author names are ignored, and tool errors and text tool calls are text.
        assert_eq!(
            renderer().parse(&tokens(
                renderer().tokenizer(),
                "<|content_text|>Hi<|end_message|><|message_model|>helper<|content_tool_error|>oops<|end_message|>\
                <|content_invoke_tool_text|>f()<|end_message|><|content_thinking|>a<|end_message|>\
                <|content_thinking|>b<|end_message|>",
            )),
            Ok(Message::text(Role::Assistant, "Hi")
                .with_text("oops")
                .with_text("f()")
                .with_reasoning("a")
                .with_reasoning("b")),
        );
    }

    #[test]
    fn test_inkling_renderer_parse_errors() {
        let renderer = renderer();

        // The stop token ends the entire response.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|content_model_end_sampling|>x")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token at position 1 after the stop token",
        ));

        // Each block needs a content token that the assistant can emit.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|message_model|>name")),
            Err(RendererError::MalformedResponse { message })
                if message == "the block at position 0 ends before its content token",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|message_model|><|end_message|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "expected a content token at position 1",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|content_xml|>x<|end_message|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "expected a content token at position 0",
        ));

        // Only the end marker can close a block.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|content_text|>Hi")),
            Err(RendererError::MalformedResponse { message })
                if message == "the block at position 0 ends without `<|end_message|>`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|content_text|>Hi<|content_text|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected control token at position 3",
        ));

        // A tool payload must be valid JSON with exactly the two fields of the call envelope.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|content_invoke_tool_json|>{<|end_message|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "the payload of the tool call block at position 0 is not valid: invalid JSON: unexpected \
                end of input at byte 1",
        ));
        assert!(matches!(
            renderer.parse(&tokens(
                renderer.tokenizer(),
                "<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":[]}<|end_message|>",
            )),
            Err(RendererError::MalformedResponse { message })
                if message == "the payload of the tool call block at position 0 must be a JSON object with exactly a \
                string `name` and an object `args`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(
                renderer.tokenizer(),
                "<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{},\"id\":\"x\"}<|end_message|>",
            )),
            Err(RendererError::MalformedResponse { message })
                if message == "the payload of the tool call block at position 0 must be a JSON object with exactly a \
                string `name` and an object `args`",
        ));

        // Unknown identifiers must be rejected even when they occur in an author name discarded by the parser.
        assert!(matches!(
            renderer.parse(&[257, 999, 260, 267]),
            Err(RendererError::Tokenizer(TokenizerError::Decoding { message }))
                if message == "unknown token identifier 999",
        ));
        assert!(matches!(
            renderer.parse(&[260, 999, 267]),
            Err(RendererError::Tokenizer(TokenizerError::Decoding { message }))
                if message == "unknown token identifier 999",
        ));
    }

    #[test]
    fn test_inkling_renderer_parse_with_regions() {
        let call = ToolCall::new("f", object(vec![("x", JsonValue::Integer(1))])).unwrap();
        let message = Message::new(Role::Assistant).with_reasoning("Hm.").with_text("Hi").with_tool_call(call.clone());
        assert_parsed_regions(&renderer(), &message);

        // Blocks can have any order.
        let message = Message::text(Role::Assistant, "A")
            .with_reasoning("B")
            .with_tool_call(call.clone())
            .with_text("C")
            .with_tool_call(call)
            .with_reasoning("D");
        assert_parsed_regions(&renderer(), &message);

        // A region includes the author of its block.
        assert_response_regions(
            &renderer(),
            renderer().tokenizer(),
            "<|message_model|>f<|content_text|>b<|end_message|><|content_model_end_sampling|>",
            &[("<|message_model|>f<|content_text|>b<|end_message|>", Region::Part { message: 0, part: 0 })],
        );
    }

    #[test]
    fn test_inkling_response_format() {
        let call = ToolCall::new("q", object(vec![("é", JsonValue::Integer(1))])).unwrap();
        let message = Message::new(Role::Assistant)
            .with_reasoning("é q")
            .with_tool_call(call)
            .with_text("qé")
            .with_text("");
        assert_streamed(
            renderer().tokenizer(),
            InklingResponseFormat::default(),
            "<|content_thinking|>é q<|end_message|>\
            <|message_model|>q<|content_invoke_tool_json|>{\"args\":{\"é\":1},\"name\":\"q\"}<|end_message|>\
            <|message_model|><|content_text|>qé<|end_message|><|content_tool_error|><|end_message|>\
            <|content_model_end_sampling|>",
            &message,
            &[
                ToolCallDelta::Argument("é".to_string()),
                ToolCallDelta::Value(ValueDelta::Number("1".to_string())),
                ToolCallDelta::Name("q".to_string()),
            ],
        );
    }

    #[test]
    fn test_inkling_response_format_arguments() {
        let mut parser = ResponseTextParser::new(InklingResponseFormat::default());
        assert_eq!(
            parser.process(r#"<|content_invoke_tool_json|>{"name":"f","args":{"x":"Hi"#).unwrap(),
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("x".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringStart)),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("Hi".to_string()))),
            ],
        );
        assert_eq!(
            parser.process("<|end_").unwrap(),
            [ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("<|end_".to_string())))],
        );
        assert_eq!(
            parser.process(r#"message|>"}}"#).unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("message|>".to_string()))),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringEnd)),
            ],
        );
        assert_eq!(
            parser.finish("<|end_message|><|content_model_end_sampling|>").unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Name("f".to_string())),
                ResponseDelta::PartEnd,
                ResponseDelta::End(ResponseEnd::Stop),
            ],
        );

        // An actual control token always closes the block, even if the JSON string is incomplete.
        let renderer = renderer();
        let response = r#"<|content_invoke_tool_json|>{"name":"f","args":{"x":"Hi<|end_message|>"#;
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), response)),
            Err(RendererError::MalformedResponse { message })
                if message == "the payload of the tool call block at position 0 is not valid: invalid JSON: \
                unterminated string at byte 27",
        ));
    }

    #[test]
    fn test_inkling_response_format_repeated_fields() {
        for payload in REPEATED_TOOL_CALL_FIELDS {
            let mut annotations = None;
            let parser = ResponseTextParser::new(InklingResponseFormat::default());
            let mut stream = parser.with_argument_annotations(&mut annotations);
            assert_eq!(
                stream.process("<|content_invoke_tool_json|>").unwrap(),
                [ResponseDelta::PartStart(ResponsePartKind::ToolCall)],
            );

            // Split even the escapes in the keys. A repeated field must not publish replacement arguments.
            for index in 0..payload.len() {
                assert_eq!(stream.process(&payload[index..index + 1]), Ok(vec![]));
            }
            assert_eq!(stream.process("<|end_"), Ok(vec![]));
            assert!(matches!(
                stream.process("message|>"),
                Err(RendererError::MalformedResponse { message })
                    if message == "the payload of the tool call block at position 0 must be a JSON object with exactly a \
                    string `name` and an object `args`",
            ));

            assert_eq!(stream.process(""), Ok(vec![]));
            stream.finish("").unwrap();
            assert_eq!(annotations, None);
        }
    }

    #[test]
    fn test_inkling_response_format_repeated_argument_keys() {
        let arguments = r#"{ "data": [ {"name":"a","name":"\u0041"} ], "args": 0, "args": -1.20e2 }"#;
        let call = ToolCall::new("g", JsonValue::parse(r#"{"data":[{"name":"A"}],"args":-120.0}"#).unwrap()).unwrap();
        let message = Message::new(Role::Assistant).with_tool_call(call);
        let renderer = renderer();
        for response in [
            format!(r#"<|content_invoke_tool_json|>{{"args": {arguments} ,"name":"g"}}"#),
            format!(r#"<|content_invoke_tool_json|>{{"name":"g","args": {arguments} }}"#),
        ] {
            let mut annotations = None;
            let parser = ResponseTextParser::new(InklingResponseFormat::default());
            let mut stream = parser.with_argument_annotations(&mut annotations);
            let mut deltas = stream.process(&response).unwrap();
            deltas.extend(stream.finish("<|end_message|><|content_model_end_sampling|>").unwrap());
            assert_eq!(final_message(&deltas), message);

            let start = response.find(arguments).unwrap();
            let label = ToolCallArguments::new(0, ArgumentSyntax::Json);
            assert_eq!(annotations.unwrap().entries(), &[(start..start + arguments.len(), label)]);

            let response = format!("{response}<|end_message|>");
            assert_eq!(renderer.parse(&tokens(renderer.tokenizer(), &response)), Ok(message.clone()));
        }
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_inkling_response_format_name_origin() {
        let payload = r#"<|content_invoke_tool_json|>{"name":"a\u0062","args":{}}"#;
        let start = payload.find(r#"a\u0062"#).unwrap();
        let mut origins = None;
        let parser = ResponseTextParser::new(InklingResponseFormat::default());
        let mut stream = parser.with_alignment(&mut origins);
        assert_eq!(stream.process(payload).unwrap(), [ResponseDelta::PartStart(ResponsePartKind::ToolCall)]);
        let deltas = stream.finish("<|end_message|>").unwrap();
        assert_eq!(deltas[0], ResponseDelta::ToolCall(ToolCallDelta::Name("ab".to_string())));
        assert_eq!(origins.unwrap().sources(&[1..2]), Ok(vec![start..start + 7]));
    }

    #[test]
    fn test_inkling_response_format_interrupted() {
        let parser = ResponseTextParser::new(InklingResponseFormat::default());
        let deltas = parser.finish(r#"<|content_invoke_tool_json|>{"args":{},"name":"foo"#).unwrap();
        assert_eq!(
            deltas,
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::End(ResponseEnd::Interrupted { tool_name: Some("foo".to_string()) }),
            ],
        );
        assert_eq!(final_message(&deltas), Message::new(Role::Assistant).with_is_complete(false));

        // Without a closing delimiter, only the first name and the original argument preview are available.
        let mut annotations = None;
        let parser = ResponseTextParser::new(InklingResponseFormat::default());
        let mut stream = parser.with_argument_annotations(&mut annotations);
        let mut deltas = stream.process(r#"<|content_invoke_tool_json|>{"name":"first","args":{"x":1},"#).unwrap();
        deltas.extend(stream.finish(r#""args":{"y":2},"name":"second"}"#).unwrap());
        assert_eq!(
            deltas,
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("x".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Number("1".to_string()))),
                ResponseDelta::End(ResponseEnd::Interrupted { tool_name: Some("first".to_string()) }),
            ],
        );
        assert_eq!(final_message(&deltas), Message::new(Role::Assistant).with_is_complete(false));
        assert!(annotations.unwrap().entries().is_empty());
    }
}
