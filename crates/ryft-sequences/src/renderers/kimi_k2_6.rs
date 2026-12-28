//! [`KimiK2_6Renderer`] implements [`Renderer`] for Kimi K2.6 with a limit of [`MAXIMUM_SEQUENCE_LENGTH`] tokens.

use std::mem::take;
use std::ops::Range;
use std::slice::from_ref;

use crate::renderers::conversations::{
    ContentPart, Conversation, Message, MessagePart, ReasoningEffort, Role, Tool, ToolCall, ToolDeclaration, ToolResult,
};
use crate::renderers::json::{JsonError, JsonFormat, JsonValue, write_string};
use crate::renderers::responses::ResponsePiece::{Marker, Text};
use crate::renderers::responses::{
    ResponseBuilder, ResponseFormat, ResponseParser, ResponsePartKind, ResponsePiece, malformed, unexpected_marker,
};
use crate::renderers::typescript::format_declaration;
use crate::renderers::{
    AnnotatedConversation, MediaKind, Messages, Region, RenderedConversation, RenderedConversationBuilder, Renderer,
    RendererError, content_output, special_token, unsupported,
};
use crate::{AlignedOutput, Annotations, TokenId, Tokenizer, Tokens};

use self::KimiK2_6ResponseState::{Arguments, Calls, Content, End, Identifier, Reasoning};

// TODO(eaplatanios): Review this module.

/// Context length of Kimi K2.6 in tokens, which bounds the conversations that a [`KimiK2_6Renderer`] renders. It is
/// `max_position_embeddings` in the configuration of the release.
pub const MAXIMUM_SEQUENCE_LENGTH: usize = 262_144;

/// Markers of the format that `tokenizer_config.json` of the release does not flag as special tokens. Pass them to
/// [`HuggingFaceTokenizer::with_special_tokens`](crate::HuggingFaceTokenizer::with_special_tokens).
pub const SPECIAL_TOKENS: &[&str] = &[
    "<|tool_calls_section_begin|>",
    "<|tool_calls_section_end|>",
    "<|tool_call_begin|>",
    "<|tool_call_argument_begin|>",
    "<|tool_call_end|>",
    "<think>",
    "</think>",
];

/// [`Renderer`] for Kimi K2.6 models, which implements the [chat template] of the release.
///
/// [chat template]: https://huggingface.co/moonshotai/Kimi-K2.6/blob/main/chat_template.jinja
///
/// # Format
///
/// A rendered conversation is a sequence of blocks. Each block consists of a role token (i.e., `<|im_system|>`,
/// `<|im_user|>` or `<|im_assistant|>`), the name of the author, `<|im_middle|>`, content and `<|im_end|>`, which is
/// also the stop token. Nothing separates the blocks. A conversation is rendered as follows.
///
///   - If the conversation declares tools, it starts with the block `<|im_system|>tool_declare<|im_middle|>`, whose
///     content describes the tools as explained [below](#tool-declarations).
///   - The name in a block is the name of its message. Without a name or with an empty one, it is the role.
///   - System and developer messages both start with `<|im_system|>`. Their content and that of user messages consists
///     of text and images. An image is `<|media_begin|>image`, `<|media_content|>`, `token_count` `<|media_pad|>`
///     placeholder tokens, `<|media_end|>` and a line break.
///   - The content of an assistant message is `<think>` reasoning `</think>`, text, and `<|tool_calls_section_begin|>`
///     calls `<|tool_calls_section_end|>` if it has tool calls. The two tokens around the reasoning are present even if
///     there is none. Each call is `<|tool_call_begin|>` identifier `<|tool_call_argument_begin|>` arguments
///     `<|tool_call_end|>`. Calls built with [`ToolCall::from_json`] retain the exact argument string, including
///     whitespace. Calls built with [`ToolCall::new`] use [`JsonFormat::Spaced`]. Both forms encode the arguments
///     as literal text. Tokenizing the entire template with special tokens enabled can interpret a string such as
///     `"<|tool_call_end|>"` inside the arguments as the end of the call.
///   - Each result in a tool message has its own block. The role token is `<|im_system|>`, the name is that of the
///     [result](ToolResult::with_name) or `tool`, and the content is `## Return of ` identifier, a line break, and the
///     text and images of the result.
///   - A prompt ends with the generation prefix `<|im_assistant|>assistant<|im_middle|><think>`.
///
/// The renderer rejects videos. The template writes a placeholder for them that is not a token of the vocabulary and
/// that only the processor of the release can replace.
///
/// # Reasoning
///
/// Thinking is enabled by default. Set [`ReasoningEffort::Named`] to `none` to disable it, or to `enabled` to state the
/// default. The renderer rejects all other efforts. If thinking is disabled, the generation prefix ends with
/// `<think></think>`, and the template removes the reasoning of all assistant messages.
///
/// The template always removes the reasoning of every assistant message up to and including the last one without tool
/// calls. The model therefore sees its earlier reasoning only while it works on an answer with tools. In a conversation
/// that ends with an answer, no authored reasoning remains. To train on it, use [`Self::with_preserve_reasoning`],
/// which keeps all reasoning, or [sampled tokens](#sampled-tokens).
///
/// The supervision mask is `true` for the content of assistant messages after `<think>`, through `<|im_end|>`. It
/// excludes the `</think>` of a message whose reasoning the template removes, because the model did not answer without
/// reasoning there. If thinking is disabled, it also excludes every `</think>` right after `<think>`, which is in the
/// generation prefix. Reasoning that [`Self::with_preserve_reasoning`] keeps is supervised even then.
///
/// # Tool Declarations
///
/// The tokenizer of the release describes tools in TypeScript, with one function type for each tool:
///
/// ```text
/// # Tools
///
/// ## functions
/// namespace functions {
/// // Get the weather.
/// type get_weather = (_: {
///   // Name of the city
///   city: string,
///   // maximum: 7, minimum: 1
///   // Default: 1
///   days?: number
/// }) => any;
/// }
/// ```
///
/// The descriptions, defaults, and limits of numbers, strings and arrays become comments. Definitions in `$defs` become
/// interfaces. The other keywords with a meaning are `type`, `properties`, `required`, `additionalProperties`, `items`,
/// `enum`, `anyOf` and `$ref`, and all others are ignored. A list of types loses the properties and items of its types,
/// and options in `anyOf` lose their descriptions. The parameters of a tool are always an object, so `$ref`, `enum` and
/// `anyOf` at the top of their schema have no effect.
///
/// If a non-empty schema has none of `type`, `enum`, `anyOf` and `$ref` (e.g., because it uses `oneOf`) or if a
/// reference has no definition in `$defs`, the release declares all tools as a JSON array instead, spelled in
/// [`JsonFormat::SortedCompact`]. The renderer does the same. It also uses JSON if an `enum` contains arrays or
/// objects, which the release writes in the syntax of Python.
///
/// The TypeScript form always declares the return type as `any` and ignores deferred loading. The JSON form
/// retains the [return schema](Tool::return_schema) as `function.response` and the [loading
/// flag](Tool::defer_loading) as `function.defer_loading` when supplied. The TypeScript form omits namespaces and
/// tools whose type is not `function`, so the renderer rejects them in both forms.
///
/// # Tool Call Identifiers
///
/// The format has no other place for the name of a function than the identifier of the call, which the model writes as
/// `functions.{name}:{index}` (e.g., `functions.get_weather:0`). The renderer writes each [identifier](ToolCall::id)
/// verbatim and returns an error if it is missing or does not contain the name in this form, because the model would
/// not see which function the call refers to. Every result also needs the [identifier](ToolResult::with_call_id) of its
/// call. Parsing returns calls with their identifiers.
///
/// # Message Parts
///
/// An assistant message has at most one reasoning part, which comes first, then text, and then tool calls. The renderer
/// rejects any other order, commentary, and images in assistant messages.
///
/// A result consists of text and images. The renderer rejects JSON results and failed results, because the template has
/// no form for them.
///
/// An [incomplete message](Message::with_is_complete) has no `<|im_end|>`. If its last part is reasoning, it also has
/// no `</think>`. If its last part is a tool call, it has no `<|tool_calls_section_end|>`, so the model can write
/// another call. Reasoning in such a message requires that thinking is enabled, because the generation prefix otherwise
/// ends the thought.
///
/// # Sampled Tokens
///
/// The tokens of an assistant message with [sampled tokens](Message::with_sampled_tokens) follow the generation prefix
/// and include `<|im_end|>` and the reasoning. Neither sampled tokens nor an incomplete message count as the last
/// message without tool calls, because the prompt for them contains the reasoning before them. A later message without
/// sampled tokens can still remove authored reasoning. A response has the name `assistant` of the generation prefix, so
/// the renderer rejects other names.
///
/// If sampling ended before `<|im_end|>`, neither a prompt nor another response can follow directly. Before a later
/// authored message, the renderer supplies `<|im_end|>` as context, after a `</think>` if the thought is still open. To
/// continue sampling instead, mark the message as incomplete.
///
/// # Parsing
///
/// The prompt opens the thought if thinking is enabled, so use [`Renderer::response_parser`] with the prompt to parse a
/// response. Without the prompt, [`Renderer::parse`] recognizes reasoning by its `</think>` and treats an unfinished
/// thought as text. An empty thought is not a part. Text and an optional section with tool calls follow the thought.
/// The identifier of each call must have the form above, and its arguments must be a JSON object. Parsing returns
/// structured arguments. Keep the [recording](Message::with_recorded_response) to replay the original tokens.
///
/// # Tokenizer
///
/// The renderer requires that all markers of the format are special tokens, so that no text of a message or a tool can
/// inject a marker. The release has a `tiktoken.model` file and Python code instead of a `tokenizer.json` file. In the
/// directory of the release, the converter of the `transformers` library writes one for
/// [`HuggingFaceTokenizer`](crate::HuggingFaceTokenizer):
///
/// ```python
/// from transformers import AutoTokenizer
/// from transformers.convert_slow_tokenizer import TikTokenConverter
///
/// tokenizer = AutoTokenizer.from_pretrained(".", trust_remote_code=True)
/// special_tokens = sorted(tokenizer.special_tokens, key=tokenizer.special_tokens.get)
/// converter = TikTokenConverter("tiktoken.model", tokenizer.pat_str, extra_special_tokens=special_tokens)
/// converter.converted().save("tokenizer.json")
/// ```
///
/// This file flags all markers. If a file from another source has the flags of `tokenizer_config.json` in the release,
/// pass the [`SPECIAL_TOKENS`] to
/// [`HuggingFaceTokenizer::with_special_tokens`](crate::HuggingFaceTokenizer::with_special_tokens) after loading it.
#[derive(Clone, Debug)]
pub struct KimiK2_6Renderer<T: Tokenizer> {
    /// Tokenizer of the model.
    tokenizer: T,

    /// Whether the reasoning up to the last assistant message without tool calls is rendered.
    preserve_reasoning: bool,

    /// Identifiers of the special tokens of the format.
    special_tokens: KimiK2_6SpecialTokens,
}

impl<T: Tokenizer> KimiK2_6Renderer<T> {
    /// Creates a [`KimiK2_6Renderer`] without preserved reasoning that uses `tokenizer`.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MissingSpecialToken`] if a token of the format is missing or is an ordinary token of
    /// `tokenizer`.
    pub fn new(tokenizer: T) -> Result<Self, RendererError> {
        let special_tokens = KimiK2_6SpecialTokens {
            system: special_token(&tokenizer, "<|im_system|>")?,
            user: special_token(&tokenizer, "<|im_user|>")?,
            assistant: special_token(&tokenizer, "<|im_assistant|>")?,
            middle: special_token(&tokenizer, "<|im_middle|>")?,
            end: special_token(&tokenizer, "<|im_end|>")?,
            think_start: special_token(&tokenizer, "<think>")?,
            think_end: special_token(&tokenizer, "</think>")?,
            tool_calls_start: special_token(&tokenizer, "<|tool_calls_section_begin|>")?,
            tool_calls_end: special_token(&tokenizer, "<|tool_calls_section_end|>")?,
            tool_call_start: special_token(&tokenizer, "<|tool_call_begin|>")?,
            tool_call_arguments: special_token(&tokenizer, "<|tool_call_argument_begin|>")?,
            tool_call_end: special_token(&tokenizer, "<|tool_call_end|>")?,
            media_start: special_token(&tokenizer, "<|media_begin|>")?,
            media_content: special_token(&tokenizer, "<|media_content|>")?,
            media_placeholder: special_token(&tokenizer, "<|media_pad|>")?,
            media_end: special_token(&tokenizer, "<|media_end|>")?,
        };

        Ok(Self { tokenizer, preserve_reasoning: false, special_tokens })
    }

    /// Returns this renderer with `preserve_reasoning`, which determines whether the reasoning of all assistant
    /// messages is rendered, like the `preserve_thinking` option of the chat template. When it is `false`, as by
    /// default, the reasoning up to the last assistant message without tool calls is dropped, and all of it if thinking
    /// is disabled.
    pub fn with_preserve_reasoning(mut self, preserve_reasoning: bool) -> Self {
        self.preserve_reasoning = preserve_reasoning;
        self
    }

    /// Returns the tokenizer of this renderer.
    #[inline]
    pub fn tokenizer(&self) -> &T {
        &self.tokenizer
    }

    /// Returns whether the renderer keeps the reasoning of all assistant messages.
    #[inline]
    pub fn preserve_reasoning(&self) -> bool {
        self.preserve_reasoning
    }

    /// Appends the blocks of `conversation` to `rendering`. If `prompt` is `true`, the tokens end where the model
    /// starts or continues its response.
    fn render_turns(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        conversation: &Conversation,
        prompt: bool,
    ) -> Result<(), RendererError> {
        let thinking = match conversation.reasoning_effort() {
            None => true,
            Some(ReasoningEffort::Named(name)) if name == "enabled" => true,
            Some(ReasoningEffort::Named(name)) if name == "none" => false,
            Some(ReasoningEffort::Named(_) | ReasoningEffort::Value(_)) => {
                return Err(RendererError::InvalidConversation {
                    message: "the Kimi K2.6 reasoning effort must be `none` or `enabled`".to_string(),
                });
            }
        };

        let messages = conversation.messages();
        conversation.validate()?;

        if !conversation.tools().is_empty() {
            self.render_tools(rendering, conversation.tools())?;
        }

        // The prompt for a response contains the reasoning before it, so a response does not end the history.
        let is_answer = |message: &Message| {
            message.role() == Role::Assistant && !message.is_response() && message.tool_calls().next().is_none()
        };
        let history_length = messages.iter().rposition(is_answer).map_or(0, |index| index + 1);

        let mut is_unfinished = false;
        for (index, message) in messages.iter().enumerate() {
            if message.is_response() {
                validate_response(message, index, is_unfinished)?;
            }

            rendering.begin_turn();
            rendering.add_message(index);
            is_unfinished = false;
            match message.role() {
                Role::System | Role::Developer | Role::User => {
                    self.render_header(rendering, message.role(), message.name(), Some(index))?;
                    for (part, content) in message.content().enumerate() {
                        rendering.begin_region(Region::Part { message: index, part });
                        self.render_content(rendering, content, index)?;
                        rendering.end_region();
                    }
                    rendering.push_tokens(&[self.special_tokens.end])?;
                }
                Role::Assistant => {
                    self.render_header(rendering, Role::Assistant, message.name(), Some(index))?;
                    if let Some(response) = message.recorded_response() {
                        self.render_think_prefix(rendering, thinking)?;
                        let is_complete = message.is_complete();
                        let stop_token =
                            rendering.push_recorded_response(response, self.stop_tokens(), index, is_complete)?;
                        is_unfinished = stop_token.is_none();
                        if is_unfinished && index + 1 < messages.len() {
                            // Before a later message, end the response with unsupervised context.
                            if thinking && !response.tokens().contains(&self.special_tokens.think_end) {
                                rendering.push_tokens(&[self.special_tokens.think_end])?;
                            }
                            rendering.push_tokens(&[self.special_tokens.end])?;
                        }
                    } else {
                        let keeps_reasoning = self.preserve_reasoning || (thinking && index >= history_length);
                        self.render_assistant_content(rendering, message, index, thinking, keeps_reasoning)?;
                    }
                }
                Role::Tool => {
                    for (part, result) in message.tool_results().enumerate() {
                        rendering.begin_region(Region::Part { message: index, part });
                        self.render_tool_result(rendering, result, index, part)?;
                        rendering.end_region();
                    }
                }
            }
            rendering.end_turn();
        }

        // An incomplete message already has the generation prefix.
        if prompt && messages.last().is_none_or(Message::is_complete) {
            if is_unfinished {
                return Err(RendererError::InvalidConversation {
                    message: "a prompt cannot follow sampled tokens that do not end with a stop token".to_string(),
                });
            }

            rendering.begin_turn();
            rendering.begin_region(Region::GenerationPrefix);
            self.render_header(rendering, Role::Assistant, None, None)?;
            self.render_think_prefix(rendering, thinking)?;
            rendering.end_region();
        }

        Ok(())
    }

    /// Appends the block that declares `tools` to `rendering`, in TypeScript or, if a schema has no such form, in JSON.
    fn render_tools(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        tools: &[ToolDeclaration],
    ) -> Result<(), RendererError> {
        // Check all declaration kinds before formatting any parameter schema.
        for declaration in tools {
            if declaration.function("Kimi K2.6")?.r#type() != "function" {
                return Err(unsupported("Kimi K2.6", "tools with a type other than `function`"));
            }
        }

        // One unsupported parameter schema switches the whole list to JSON, including any preceding functions.
        let functions = tools.iter().map(|declaration| declaration.function("Kimi K2.6"));
        let declarations = functions
            .clone()
            .map(|function| Ok(format_declaration(function?)?))
            .collect::<Result<Option<Vec<_>>, RendererError>>()?;
        let (start, separator, end, declarations) = match declarations {
            Some(declarations) => ("# Tools\n\n## functions\nnamespace functions {\n", "\n", "\n}\n", declarations),
            None => {
                let declarations =
                    functions.map(|function| Ok(format_tool(function?)?)).collect::<Result<_, RendererError>>()?;
                ("[", ",", "]", declarations)
            }
        };

        rendering.begin_turn();
        self.render_header(rendering, Role::System, Some("tool_declare"), None)?;
        rendering.push_text(start, None);
        for (index, declaration) in declarations.iter().enumerate() {
            if index > 0 {
                rendering.push_text(separator, None);
            }
            rendering.begin_region(Region::ToolDeclaration { tool: index });
            rendering.push_text(declaration, None);
            rendering.end_region();
        }
        rendering.push_text(end, None);
        rendering.push_tokens(&[self.special_tokens.end])?;
        rendering.end_turn();
        Ok(())
    }

    /// Appends the start `role_token name <|im_middle|>` of a block to `rendering`.
    ///
    /// # Parameters
    ///
    ///   - `rendering`: Conversation under construction.
    ///   - `role`: Role of the author, which determines the role token.
    ///   - `name`: Name of the author. If it is missing or empty, the block contains the name of the role.
    ///   - `source`: Index of the message that supplied `name`, or [`None`] if the format generated it.
    fn render_header(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        role: Role,
        name: Option<&str>,
        source: Option<usize>,
    ) -> Result<(), RendererError> {
        rendering.push_tokens(&[match role {
            Role::System | Role::Developer | Role::Tool => self.special_tokens.system,
            Role::User => self.special_tokens.user,
            Role::Assistant => self.special_tokens.assistant,
        }])?;
        match name.filter(|name| !name.is_empty()) {
            Some(name) => rendering.push_text(name, source),
            None => rendering.push_text(&role.to_string(), None),
        }
        rendering.push_tokens(&[self.special_tokens.middle])
    }

    /// Appends the part of the generation prefix after `<|im_middle|>`, which opens a thought and also ends it unless
    /// `thinking` is enabled.
    fn render_think_prefix(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        thinking: bool,
    ) -> Result<(), RendererError> {
        rendering.push_tokens(&[self.special_tokens.think_start])?;
        if !thinking {
            rendering.push_tokens(&[self.special_tokens.think_end])?;
        }
        Ok(())
    }

    /// Appends `content`, which is in the message at index `index`, to `rendering`. Adjacent text is encoded together,
    /// including the line break after an image.
    fn render_content(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        content: &ContentPart,
        index: usize,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        match content {
            ContentPart::Text(text) => rendering.push_text(text, Some(index)),
            ContentPart::Image { token_count } => {
                rendering.push_tokens(&[special_tokens.media_start])?;
                rendering.push_text("image", None);
                rendering.push_tokens(&[special_tokens.media_content])?;
                rendering.push_media(MediaKind::Image, special_tokens.media_placeholder, *token_count, index)?;
                rendering.push_tokens(&[special_tokens.media_end])?;
                rendering.push_text("\n", None);
            }
            ContentPart::ImageGrid { .. } => return Err(unsupported("Kimi K2.6", "image grids")),
            ContentPart::Audio { .. } | ContentPart::Video { .. } => {
                return Err(RendererError::InvalidConversation {
                    message: "the Kimi K2.6 format accepts only text and images".to_string(),
                });
            }
        }
        Ok(())
    }

    /// Appends the content of the assistant message `message`, whose index is `index`, and its `<|im_end|>` to
    /// `rendering`. `thinking` is whether thinking is enabled, and `keeps_reasoning` is whether the template keeps the
    /// reasoning of the message.
    fn render_assistant_content(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        message: &Message,
        index: usize,
        thinking: bool,
        keeps_reasoning: bool,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        let (reasoning, parts) = match message.parts() {
            [MessagePart::Reasoning(reasoning), parts @ ..] => (Some(reasoning), parts),
            parts => (None, parts),
        };
        let is_open = message.open_part().is_some() && parts.is_empty();
        let reasoning = reasoning.filter(|reasoning| is_open || !reasoning.is_empty());
        if reasoning.is_some() && !message.is_complete() && !thinking {
            return Err(RendererError::InvalidConversation {
                message: "reasoning in an incomplete Kimi K2.6 message requires that thinking is enabled".to_string(),
            });
        }

        if let Some(reasoning) = reasoning.filter(|_| keeps_reasoning) {
            rendering.begin_region(Region::Part { message: index, part: 0 });
            rendering.push_tokens(&[special_tokens.think_start])?;
            rendering.set_supervised(true)?;
            rendering.push_text(reasoning, Some(index));
            if !is_open {
                rendering.push_tokens(&[special_tokens.think_end])?;
            }
            rendering.end_region();
        } else {
            // The model only samples the end of an empty thought if the prompt opens the thought.
            rendering.push_tokens(&[special_tokens.think_start])?;
            rendering.set_supervised(thinking && reasoning.is_none())?;
            rendering.push_tokens(&[special_tokens.think_end])?;
            rendering.set_supervised(true)?;
        }

        let mut has_calls = false;
        let first_part = message.parts().len() - parts.len();
        for (part_index, part) in (first_part..).zip(parts) {
            match part {
                MessagePart::Content(_) if has_calls => {
                    return Err(unsupported("Kimi K2.6", "text after a tool call of the same message"));
                }
                MessagePart::Content(ContentPart::Text(text)) => rendering.push_part(text, index, part_index),
                MessagePart::Content(_) => return Err(unsupported("Kimi K2.6", "media in `assistant` messages")),
                MessagePart::Commentary(_) => return Err(unsupported("Kimi K2.6", "commentary")),
                MessagePart::Reasoning(_) => {
                    return Err(unsupported("Kimi K2.6", "reasoning after another part of the same message"));
                }
                MessagePart::ToolCall(tool_call) => {
                    if !has_calls {
                        rendering.push_tokens(&[special_tokens.tool_calls_start])?;
                        has_calls = true;
                    }

                    let id = tool_call.id().filter(|id| function_name(id) == Some(tool_call.name()));
                    let id = id.ok_or_else(|| RendererError::InvalidConversation {
                        message: format!(
                            "the tool call in part {part_index} of the `assistant` message at index {index} must have \
                            an identifier of the form `functions.{{name}}:{{index}}` with the name of its function",
                        ),
                    })?;

                    rendering.begin_region(Region::Part { message: index, part: part_index });
                    rendering.push_tokens(&[special_tokens.tool_call_start])?;
                    rendering.push_text(id, Some(index));
                    rendering.push_tokens(&[special_tokens.tool_call_arguments])?;
                    match tool_call.arguments_json() {
                        Some(json) => rendering.push_text(json, Some(index)),
                        None => rendering.push_text(&tool_call.arguments().to_json(JsonFormat::Spaced)?, Some(index)),
                    }
                    rendering.push_tokens(&[special_tokens.tool_call_end])?;
                    rendering.end_region();
                }
                MessagePart::ToolResult(_) => unreachable!("only tool messages have tool results"),
            }
        }

        if message.is_complete() {
            if has_calls {
                rendering.push_tokens(&[special_tokens.tool_calls_end])?;
            }
            rendering.push_tokens(&[special_tokens.end])?;
        }
        rendering.set_supervised(false)
    }

    /// Appends the block of `result`, which is the part at index `part` of the message at index `index`, to
    /// `rendering`.
    fn render_tool_result(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        result: &ToolResult,
        index: usize,
        part: usize,
    ) -> Result<(), RendererError> {
        let id = result.call_id().filter(|id| !id.is_empty()).ok_or_else(|| RendererError::InvalidConversation {
            message: format!(
                "the tool result in part {part} of the `tool` message at index {index} must have the identifier of its \
                call",
            ),
        })?;

        self.render_header(rendering, Role::Tool, result.name(), Some(index))?;
        rendering.push_text("## Return of ", None);
        rendering.push_text(id, Some(index));
        rendering.push_text("\n", None);
        for content in content_output(result, "Kimi K2.6")? {
            self.render_content(rendering, content, index)?;
        }
        rendering.push_tokens(&[self.special_tokens.end])
    }
}

impl<T: Tokenizer> Renderer for KimiK2_6Renderer<T> {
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
    ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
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
    ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
        let capacity = self.maximum_sequence_length();
        let mut rendering = RenderedConversationBuilder::with_alignment(&self.tokenizer, capacity, conversation);
        self.render_turns(&mut rendering, conversation, true)?;
        rendering.finish_with_alignment()
    }

    #[inline]
    fn stop_tokens(&self) -> &[TokenId] {
        from_ref(&self.special_tokens.end)
    }

    fn parse_with_regions(&self, tokens: &[TokenId]) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        // Without a prompt, only the end of a thought identifies a response starting inside it.
        let in_thought = tokens.contains(&self.special_tokens.think_end);
        ResponseParser::new(&self.tokenizer, KimiK2_6ResponseFormat::new(in_thought), &[])?.parse(tokens)
    }

    #[inline]
    fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
        // The generation prefix leaves the thought open if it ends with the token that opens it.
        let continued_tokens = prompt.continued_tokens(self.stop_tokens());
        let prefix = &prompt.tokens()[..prompt.tokens().len() - continued_tokens.len()];
        let in_thought = prefix.last() == Some(&self.special_tokens.think_start);
        ResponseParser::new(&self.tokenizer, KimiK2_6ResponseFormat::new(in_thought), continued_tokens)
    }
}

/// [`ResponseFormat`] of Kimi K2.6.
///
/// If the prompt opens a thought, the response starts with reasoning up to `</think>`. Text and an optional section of
/// tool calls between `<|tool_calls_section_begin|>` and `<|tool_calls_section_end|>` follow. Each call is
/// `<|tool_call_begin|>` identifier `<|tool_call_argument_begin|>` arguments `<|tool_call_end|>`, and its identifier
/// contains the name of the function.
#[derive(Clone, Debug, Default)]
pub struct KimiK2_6ResponseFormat {
    /// Part of the response that comes next.
    state: KimiK2_6ResponseState,
}

impl KimiK2_6ResponseFormat {
    /// Creates a [`KimiK2_6ResponseFormat`]. `in_thought` is whether the generation prefix of the prompt opens a
    /// thought, which it does if thinking is enabled.
    #[inline]
    pub fn new(in_thought: bool) -> Self {
        Self { state: if in_thought { Reasoning } else { Content } }
    }
}

impl ResponseFormat for KimiK2_6ResponseFormat {
    #[inline]
    fn markers(&self) -> &'static [&'static str] {
        &[
            "<think>",
            "</think>",
            "<|tool_calls_section_begin|>",
            "<|tool_calls_section_end|>",
            "<|tool_call_begin|>",
            "<|tool_call_argument_begin|>",
            "<|tool_call_end|>",
            "<|im_end|>",
        ]
    }

    fn process(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        builder: &mut ResponseBuilder,
    ) -> Result<(), RendererError> {
        match (&mut self.state, piece) {
            (_, Marker("<|im_end|>")) => {
                self.finish(range.start, builder)?;
                builder.end_response();
            }
            (Reasoning, Text(text)) => {
                if builder.open_part().is_none() {
                    builder.start_part(ResponsePartKind::Reasoning, range.start);
                }
                builder.push_text(text);
            }
            (Reasoning, Marker("</think>")) => {
                builder.end_part(range.end);
                self.state = Content;
            }
            (Content, Text(text)) => {
                if builder.open_part().is_none() {
                    builder.start_part(ResponsePartKind::Text, range.start);
                }
                builder.push_text(text);
            }
            (Content, Marker("<|tool_calls_section_begin|>")) => {
                builder.end_part(range.start);
                self.state = Calls;
            }
            (Calls, Marker("<|tool_call_begin|>")) => {
                builder.start_part(ResponsePartKind::ToolCall, range.start);
                self.state = Identifier(String::new());
            }
            (Identifier(id), Text(text)) => id.push_str(text),
            (Identifier(id), Marker("<|tool_call_argument_begin|>")) => {
                let name = function_name(id).ok_or_else(|| {
                    malformed(format!(
                        "the identifier of the tool call at position {} must have the form \
                        `functions.{{name}}:{{index}}`",
                        builder.part_start(),
                    ))
                })?;
                builder.push_tool_name(name);
                self.state = Arguments(take(id));
            }
            (Arguments(_), Text(text)) => builder.push_text(text),
            (Arguments(id), Marker("<|tool_call_end|>")) => {
                let start = builder.part_start();
                let arguments = JsonValue::parse(builder.text()).map_err(|error| {
                    malformed(format!("the arguments of the tool call at position {start} are not valid: {error}"))
                })?;
                let name = function_name(id).expect("the identifier should have been checked before the arguments");
                let call = ToolCall::new(name, arguments).map_err(|_| {
                    malformed(format!("the arguments of the tool call at position {start} must be a JSON object"))
                })?;
                builder.end_tool_call(call.with_id(take(id)), range.end);
                self.state = Calls;
            }
            (Calls, Marker("<|tool_calls_section_end|>")) => self.state = End,
            (Calls | End, Text(_)) => {
                return Err(malformed(format!("unexpected text at position {} outside a tool call", range.start)));
            }
            (_, Marker(_)) => return Err(unexpected_marker(range.start)),
        }
        Ok(())
    }

    fn finish(&mut self, position: usize, builder: &mut ResponseBuilder) -> Result<(), RendererError> {
        let start = builder.part_start();
        match self.state {
            Content | End => {
                builder.end_part(position);
                Ok(())
            }
            Reasoning => Err(malformed("the reasoning at position 0 ends without `</think>`")),
            Calls => Err(malformed(format!(
                "the tool calls before position {position} end without `<|tool_calls_section_end|>`",
            ))),
            Identifier(_) => Err(malformed(format!(
                "the tool call at position {start} ends without `<|tool_call_argument_begin|>`",
            ))),
            Arguments(_) => {
                Err(malformed(format!("the tool call at position {start} ends without `<|tool_call_end|>`")))
            }
        }
    }
}

/// Identifiers of the special tokens of the Kimi K2.6 format.
#[derive(Copy, Clone, Debug)]
struct KimiK2_6SpecialTokens {
    /// Token that starts system messages, tool declarations and tool results, `<|im_system|>`.
    system: TokenId,

    /// Token that starts user messages, `<|im_user|>`.
    user: TokenId,

    /// Token that starts assistant messages, `<|im_assistant|>`.
    assistant: TokenId,

    /// Token between the name of the author and the content, `<|im_middle|>`.
    middle: TokenId,

    /// Token that ends every block and stops sampling, `<|im_end|>`.
    end: TokenId,

    /// Token that starts the reasoning of assistant messages, `<think>`.
    think_start: TokenId,

    /// Token that ends the reasoning of assistant messages, `</think>`.
    think_end: TokenId,

    /// Token that starts the tool calls of a message, `<|tool_calls_section_begin|>`.
    tool_calls_start: TokenId,

    /// Token that ends the tool calls of a message, `<|tool_calls_section_end|>`.
    tool_calls_end: TokenId,

    /// Token that starts each tool call, `<|tool_call_begin|>`.
    tool_call_start: TokenId,

    /// Token that separates the identifier of a tool call from its arguments, `<|tool_call_argument_begin|>`.
    tool_call_arguments: TokenId,

    /// Token that ends each tool call, `<|tool_call_end|>`.
    tool_call_end: TokenId,

    /// Token that starts an image, `<|media_begin|>`.
    media_start: TokenId,

    /// Token between the kind of the media and its placeholders, `<|media_content|>`.
    media_content: TokenId,

    /// Image placeholder, `<|media_pad|>`.
    media_placeholder: TokenId,

    /// Token that ends an image, `<|media_end|>`.
    media_end: TokenId,
}

/// State of a [`KimiK2_6ResponseFormat`].
#[derive(Clone, Debug, Default)]
enum KimiK2_6ResponseState {
    /// Reasoning before `</think>`.
    Reasoning,

    /// Text before the tool calls.
    #[default]
    Content,

    /// Next tool call or the end of the tool calls.
    Calls,

    /// Identifier of a tool call before `<|tool_call_argument_begin|>`, with the identifier so far.
    Identifier(String),

    /// Arguments of a tool call before `<|tool_call_end|>`, with the identifier of the call.
    Arguments(String),

    /// End of the response after the tool calls.
    End,
}

/// Validates `message`, a response whose index is `index`. `is_unfinished` is whether it follows a complete message
/// whose sampled tokens do not end with a stop token.
fn validate_response(message: &Message, index: usize, is_unfinished: bool) -> Result<(), RendererError> {
    if is_unfinished {
        return Err(RendererError::InvalidConversation {
            message: format!(
                "the response in the `assistant` message at index {index} follows sampled tokens that do not end with \
                a stop token",
            ),
        });
    }

    if message.name().is_some_and(|name| !matches!(name, "" | "assistant")) {
        return Err(RendererError::InvalidConversation {
            message: format!(
                "the response in the `assistant` message at index {index} cannot have a name, because the generation \
                prefix contains the name `assistant`",
            ),
        });
    }

    Ok(())
}

/// Returns the name of the function in the tool call identifier `id`, or [`None`] if `id` does not have the form
/// `functions.{name}:{index}`.
fn function_name(id: &str) -> Option<&str> {
    let (name, index) = id.strip_prefix("functions.")?.rsplit_once(':')?;
    let is_index = !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit());
    (is_index && !name.is_empty()).then_some(name)
}

/// Formats the declaration of `tool`, whose type is `function`, with sorted keys and without spaces.
fn format_tool(tool: &Tool) -> Result<String, JsonError> {
    let mut json = String::from(r#"{"function":{"#);
    if let Some(defer_loading) = tool.defer_loading() {
        json.push_str(r#""defer_loading":"#);
        json.push_str(if defer_loading { "true," } else { "false," });
    }
    json.push_str(r#""description":"#);
    write_string(tool.description(), &mut json);
    json.push_str(r#","name":"#);
    write_string(tool.name(), &mut json);
    json.push_str(r#","parameters":"#);
    tool.parameters().write_json(JsonFormat::SortedCompact, &mut json)?;
    if let Some(schema) = tool.return_schema() {
        json.push_str(r#","response":"#);
        schema.write_json(JsonFormat::SortedCompact, &mut json)?;
    }
    json.push_str(r#"},"type":"function"}"#);
    Ok(json)
}

#[cfg(test)]
mod tests {
    use std::env::var;
    use std::path::Path;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::HuggingFaceTokenizer;
    use crate::renderers::Turn;
    use crate::renderers::conversations::{RecordedResponse, ToolNamespace};
    use crate::renderers::responses::{ResponseEvent, ResponseTextParser};
    use crate::renderers::tests::{
        CheckedRenderer, TestTokenizer, assert_continued, assert_labels, assert_origins, assert_parsed_regions,
        assert_response_regions, assert_resumed, assert_sampled_response, assert_streamed, final_message, object,
        parse_chunks, rendered, supervised_tokens, tokens,
    };

    use super::*;

    /// Special tokens of the format, in the order of their identifiers in the tokenizers of these tests.
    const FORMAT_TOKENS: [&str; 16] = [
        "<|im_system|>",
        "<|im_user|>",
        "<|im_assistant|>",
        "<|im_middle|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|tool_calls_section_begin|>",
        "<|tool_calls_section_end|>",
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_end|>",
        "<|media_begin|>",
        "<|media_content|>",
        "<|media_pad|>",
        "<|media_end|>",
    ];

    /// Returns a [`KimiK2_6Renderer`] that uses a [`TestTokenizer`] with [`FORMAT_TOKENS`].
    fn renderer() -> CheckedRenderer<KimiK2_6Renderer<TestTokenizer>> {
        CheckedRenderer(KimiK2_6Renderer::new(TestTokenizer::new(&FORMAT_TOKENS)).unwrap())
    }

    /// Loads the converted tokenizer of the release parity tests.
    fn release_renderer() -> CheckedRenderer<KimiK2_6Renderer<HuggingFaceTokenizer>> {
        let directory = var("RYFT_KIMI_K2_6_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        let renderer = KimiK2_6Renderer::new(tokenizer).unwrap();
        assert_eq!(renderer.stop_tokens(), &[163586]);
        CheckedRenderer(renderer)
    }

    /// Returns a call of the function `name` without arguments and with the index `index` in its identifier.
    fn call(name: &str, index: usize) -> ToolCall {
        ToolCall::new(name, object(vec![])).unwrap().with_id(format!("functions.{name}:{index}"))
    }

    /// Returns the message with the result `output` of the call with the identifier `id`.
    fn result(id: &str, output: &str) -> Message {
        Message::new(Role::Tool).with_tool_result(ToolResult::new(output).with_call_id(id))
    }

    /// Returns a conversation with a tool, reasoning, a call and its result.
    fn tool_conversation() -> Conversation {
        let parameters = JsonValue::parse(r#"{"type":"object","properties":{"city":{"type":"string"}}}"#).unwrap();
        let arguments = JsonValue::parse(r#"{"city":"São Paulo","days":2}"#).unwrap();
        Conversation::new(vec![
            Message::text(Role::User, "What's the weather in 圣保罗?"),
            Message::new(Role::Assistant)
                .with_reasoning("I need the weather.")
                .with_text("Let me check.")
                .with_tool_call(ToolCall::new("weather", arguments).unwrap().with_id("functions.weather:0")),
            result("functions.weather:0", "Sunny\n25°C"),
        ])
        .with_tool(Tool::new("weather").with_description("Get the weather.").with_parameters(parameters))
    }

    #[test]
    fn test_kimi_k2_6_renderer_new() {
        KimiK2_6Renderer::new(TestTokenizer::new(&FORMAT_TOKENS)).unwrap();

        let special_tokens = FORMAT_TOKENS.iter().copied().filter(|token| *token != "<|im_end|>").collect::<Vec<_>>();
        assert!(matches!(
            KimiK2_6Renderer::new(TestTokenizer::new(&special_tokens)),
            Err(RendererError::MissingSpecialToken { token }) if token == "<|im_end|>",
        ));

        // The release does not flag all tokens of the format as special.
        let added_tokens = FORMAT_TOKENS
            .iter()
            .enumerate()
            .map(|(id, token)| json!({"id": id, "content": token, "special": !SPECIAL_TOKENS.contains(token)}))
            .collect::<Vec<_>>();
        let definition = json!({
            "added_tokens": added_tokens,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {}, "merges": []},
        });
        let tokenizer = HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap();
        assert!(matches!(
            KimiK2_6Renderer::new(tokenizer.clone()),
            Err(RendererError::MissingSpecialToken { token }) if token == "<think>",
        ));
        assert!(KimiK2_6Renderer::new(tokenizer.with_special_tokens(SPECIAL_TOKENS).unwrap()).is_ok());
    }

    #[test]
    fn test_kimi_k2_6_renderer_with_preserve_reasoning() {
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_reasoning("Hm").with_text("A"),
            Message::new(Role::Assistant).with_reasoning("Oh").with_tool_call(call("f", 0)),
        ]);
        let tool_calls = "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{}\
            <|tool_call_end|><|tool_calls_section_end|><|im_end|>";

        // The model did not sample the end of the thought that the template empties.
        let renderer = renderer();
        assert!(!renderer.preserve_reasoning());
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<|im_assistant|>assistant<|im_middle|><think></think>", false),
                    ("A<|im_end|>", true),
                    ("<|im_assistant|>assistant<|im_middle|><think>", false),
                    (&format!("Oh</think>{tool_calls}"), true),
                ],
                Vec::new(),
            ),
        );

        // The option also keeps the reasoning if thinking is disabled.
        let renderer = CheckedRenderer(renderer.0.with_preserve_reasoning(true));
        assert!(renderer.preserve_reasoning());
        for effort in ["enabled", "none"] {
            let effort = ReasoningEffort::Named(effort.to_string());
            assert_eq!(
                renderer.render(&conversation.clone().with_reasoning_effort(effort)),
                rendered(
                    renderer.tokenizer(),
                    &[
                        ("<|im_assistant|>assistant<|im_middle|><think>", false),
                        ("Hm</think>A<|im_end|>", true),
                        ("<|im_assistant|>assistant<|im_middle|><think>", false),
                        (&format!("Oh</think>{tool_calls}"), true),
                    ],
                    Vec::new(),
                ),
            );
        }

        // A message can consist of reasoning alone, and empty reasoning has the same effect as none.
        let assistant = Message::new(Role::Assistant);
        let conversation =
            Conversation::new(vec![assistant.clone().with_reasoning("Hm"), assistant.with_reasoning("")])
                .with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<|im_assistant|>assistant<|im_middle|><think>", false),
                    ("Hm</think><|im_end|>", true),
                    ("<|im_assistant|>assistant<|im_middle|><think></think>", false),
                    ("<|im_end|>", true),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_tokenizer() {
        assert_eq!(renderer().tokenizer().vocabulary_size(), 272);
    }

    #[test]
    fn test_kimi_k2_6_renderer_maximum_sequence_length() {
        assert_eq!(renderer().maximum_sequence_length(), 262_144);
    }

    #[test]
    fn test_kimi_k2_6_renderer_render() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "S"),
            Message::text(Role::User, "a").with_content_part(ContentPart::Text("b".to_string())),
            Message::text(Role::Assistant, "A1"),
            Message::text(Role::System, "T"),
            Message::text(Role::User, "U2"),
            Message::text(Role::Assistant, "A2"),
            Message::new(Role::Assistant),
        ]);

        // Every message has its own block, and every assistant message has a thought that the prompt opens.
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<|im_system|>system<|im_middle|>S<|im_end|>", false),
                    ("<|im_user|>user<|im_middle|>ab<|im_end|>", false),
                    ("<|im_assistant|>assistant<|im_middle|><think>", false),
                    ("</think>A1<|im_end|>", true),
                    ("<|im_system|>system<|im_middle|>T<|im_end|>", false),
                    ("<|im_user|>user<|im_middle|>U2<|im_end|>", false),
                    ("<|im_assistant|>assistant<|im_middle|><think>", false),
                    ("</think>A2<|im_end|>", true),
                    ("<|im_assistant|>assistant<|im_middle|><think>", false),
                    ("</think><|im_end|>", true),
                ],
                Vec::new(),
            ),
        );
        assert_eq!(renderer.render(&Conversation::default()), Ok(RenderedConversation::default()));
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_names() {
        // An empty name has the same effect as no name.
        let renderer = renderer();
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "S").with_name("rules"),
            Message::text(Role::Developer, "D").with_name("policy"),
            Message::text(Role::Developer, "E"),
            Message::text(Role::User, "U").with_name("ann"),
            Message::text(Role::User, "U").with_name(""),
            Message::text(Role::Assistant, "A").with_name("bob"),
            Message::new(Role::Tool)
                .with_tool_result(ToolResult::new("x").with_call_id("functions.f:0").with_name("f"))
                .with_tool_result(ToolResult::new("y").with_call_id("functions.f:1").with_name("")),
        ]);
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<|im_system|>rules<|im_middle|>S<|im_end|>", false),
                    ("<|im_system|>policy<|im_middle|>D<|im_end|>", false),
                    ("<|im_system|>developer<|im_middle|>E<|im_end|>", false),
                    ("<|im_user|>ann<|im_middle|>U<|im_end|><|im_user|>user<|im_middle|>U<|im_end|>", false),
                    ("<|im_assistant|>bob<|im_middle|><think>", false),
                    ("</think>A<|im_end|>", true),
                    ("<|im_system|>f<|im_middle|>## Return of functions.f:0\nx<|im_end|>", false),
                    ("<|im_system|>tool<|im_middle|>## Return of functions.f:1\ny<|im_end|>", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_tools() {
        let renderer = renderer();
        let string = object(vec![("type", JsonValue::String("string".to_string()))]);
        let parameters = object(vec![
            ("type", JsonValue::String("object".to_string())),
            ("properties", object(vec![("b", object(vec![])), ("a", string.clone())])),
            ("required", JsonValue::Array(vec![JsonValue::String("b".to_string())])),
        ]);
        let arguments = object(vec![
            ("b", JsonValue::String("é: \"c\"".to_string())),
            ("a", object(vec![("z", JsonValue::Null), ("y", JsonValue::Integer(1))])),
        ]);
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant)
                .with_text("Hm.")
                .with_tool_call(ToolCall::new("get", arguments).unwrap().with_id("functions.get:3"))
                .with_tool_call(call("ns:do.it", 4)),
            Message::new(Role::Tool)
                .with_tool_result(ToolResult::new("x").with_call_id("functions.get:3"))
                .with_tool_result(ToolResult::new(Vec::new()).with_call_id("call 4")),
        ])
        .with_tool(Tool::new("get").with_description("A \"quote\" — é.").with_parameters(parameters))
        .with_tool(Tool::new("f"));
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    (
                        concat!(
                            "<|im_system|>tool_declare<|im_middle|># Tools\n\n## functions\nnamespace functions {\n",
                            "// A \"quote\" — é.\ntype get = (_: {\n  b: any,\n  a?: string\n}) => any;\n",
                            "type f = (_: {}) => any;\n}\n<|im_end|>",
                        ),
                        false,
                    ),
                    ("<|im_assistant|>assistant<|im_middle|><think>", false),
                    (
                        concat!(
                            "</think>Hm.<|tool_calls_section_begin|><|tool_call_begin|>functions.get:3",
                            r#"<|tool_call_argument_begin|>{"b": "é: \"c\"", "a": {"z": null, "y": 1}}"#,
                            "<|tool_call_end|><|tool_call_begin|>functions.ns:do.it:4<|tool_call_argument_begin|>{}",
                            "<|tool_call_end|><|tool_calls_section_end|><|im_end|>",
                        ),
                        true,
                    ),
                    ("<|im_system|>tool<|im_middle|>## Return of functions.get:3\nx<|im_end|>", false),
                    ("<|im_system|>tool<|im_middle|>## Return of call 4\n<|im_end|>", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_verbatim_arguments() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let source = r#" { "value" : ["<|tool_call_end|>", "\u00e9", 1e2] } "#;
        let verbatim = ToolCall::from_json("f", source).unwrap().with_id("functions.f:0");
        let structured = ToolCall::new("f", verbatim.arguments().clone()).unwrap().with_id("functions.f:0");
        let message = Message::new(Role::Assistant).with_tool_call(verbatim);
        let conversation = Conversation::new(vec![message]);
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        let rendered = aligned.output().rendered();

        // A delimiter inside the JSON string occupies ordinary tokens. Only the following marker ends the call.
        let start = "<|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>";
        let expected = [
            tokens(tokenizer, &format!("</think><|tool_calls_section_begin|>{start}")),
            source.bytes().map(TokenId::from).collect(),
            tokens(tokenizer, "<|tool_call_end|><|tool_calls_section_end|><|im_end|>"),
        ];
        let sampled = supervised_tokens(rendered);
        assert_eq!(sampled, expected.concat());
        let parsed = Message::new(Role::Assistant).with_tool_call(structured);
        assert_eq!(renderer.parse(&sampled), Ok(parsed.clone()));

        // The literal delimiter and the Unicode escape can both span several chunks.
        let prompt = renderer.render_prompt(&Conversation::new(vec![Message::text(Role::User, "Hi")])).unwrap();
        for end in 0..=sampled.len() {
            let parser = renderer.response_parser(&prompt).unwrap();
            let events = parse_chunks(parser, &[&sampled[..end], &sampled[end..]]).unwrap();
            assert_eq!(final_message(&events), parsed);
        }

        // A text stream has no token IDs to distinguish literal markers. Escape the opening angle bracket in JSON.
        let source_text = source.replace('<', r"\u003c");
        let text = format!(
            "</think><|tool_calls_section_begin|>{start}{source_text}<|tool_call_end|><|tool_calls_section_end|>\
            <|im_end|>",
        );
        for end in 0..=text.len() {
            let parser = ResponseTextParser::new(KimiK2_6ResponseFormat::new(true));
            let events = parse_chunks(parser, &[&text[..end], &text[end..]]).unwrap();
            assert_eq!(final_message(&events), parsed);
        }

        assert_labels(
            tokenizer,
            rendered,
            aligned.output().regions(),
            &[(&format!("{start}{source}<|tool_call_end|>"), Region::Part { message: 0, part: 0 })],
        );
        assert_origins(
            tokenizer,
            &aligned,
            &[
                (
                    "<|im_assistant|>assistant<|im_middle|><think></think><|tool_calls_section_begin|>\
                    <|tool_call_begin|>",
                    &[],
                ),
                ("functions.f:0", &[0]),
                ("<|tool_call_argument_begin|>", &[]),
                (source, &[0]),
                ("<|tool_call_end|><|tool_calls_section_end|><|im_end|>", &[]),
            ],
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_tools_json() {
        // The first schema has no TypeScript form, so both tools are declared in JSON with sorted keys and no spaces.
        let renderer = renderer();
        let parameters = JsonValue::parse(r#"{"type": "object", "properties": {"x": {"oneOf": [1.0]}, "a": {}}}"#);
        let conversation = Conversation::default()
            .with_tool(Tool::new("get").with_description("A \"quote\" — é.").with_parameters(parameters.unwrap()))
            .with_tool(
                Tool::new("f")
                    .with_return_schema(JsonValue::parse(r#"{"type":"object","description":"Result"}"#).unwrap())
                    .with_defer_loading(false),
            );
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[(
                    concat!(
                        r#"<|im_system|>tool_declare<|im_middle|>[{"function":{"description":"A \"quote\" — é.","#,
                        r#""name":"get","parameters":{"properties":{"a":{},"x":{"oneOf":[1.0]}},"type":"object"}},"#,
                        r#""type":"function"},{"function":{"defer_loading":false,"description":"","name":"f","#,
                        r#""parameters":{},"response":{"description":"Result","type":"object"}},"type":"function"}]"#,
                        "<|im_end|>",
                    ),
                    false,
                )],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_reasoning_effort() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![
            Message::text(Role::Assistant, "A"),
            Message::new(Role::Assistant).with_reasoning("Hm").with_tool_call(call("f", 0)),
        ]);
        let enabled = conversation.clone().with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        assert_eq!(renderer.render(&enabled), renderer.render(&conversation));
        assert_eq!(renderer.render_prompt(&enabled), renderer.render_prompt(&conversation));

        // Without thinking, the prompt ends the thought, and the template removes all reasoning.
        let disabled = conversation.with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        assert_eq!(
            renderer.render_prompt(&disabled),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<|im_assistant|>assistant<|im_middle|><think></think>", false),
                    ("A<|im_end|>", true),
                    ("<|im_assistant|>assistant<|im_middle|><think></think>", false),
                    (
                        "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{}\
                        <|tool_call_end|><|tool_calls_section_end|><|im_end|>",
                        true,
                    ),
                    ("<|im_assistant|>assistant<|im_middle|><think></think>", false),
                ],
                Vec::new(),
            ),
        );

        for effort in [ReasoningEffort::Named("high".to_string()), ReasoningEffort::Value(0.5)] {
            assert!(matches!(
                renderer.render(&Conversation::default().with_reasoning_effort(effort)),
                Err(RendererError::InvalidConversation { message })
                    if message == "the Kimi K2.6 reasoning effort must be `none` or `enabled`",
            ));
        }
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_reasoning() {
        let renderer = renderer();
        let step =
            |reasoning: &str| Message::new(Role::Assistant).with_reasoning(reasoning).with_tool_call(call("f", 0));
        let conversation = Conversation::new(vec![
            Message::text(Role::Assistant, "S"),
            step("R1"),
            result("functions.f:0", "x"),
            Message::new(Role::Assistant).with_reasoning("R2").with_text("A"),
            Message::text(Role::User, "U"),
            step("R3"),
            step(""),
        ]);

        // The last answer `A` removes its own reasoning and the reasoning before it, but not the reasoning after it.
        let step = |reasoning: &str| {
            format!(
                "{reasoning}<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0\
                <|tool_call_argument_begin|>{{}}<|tool_call_end|><|tool_calls_section_end|><|im_end|>",
            )
        };
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<|im_assistant|>assistant<|im_middle|><think>", false),
                    ("</think>S<|im_end|>", true),
                    ("<|im_assistant|>assistant<|im_middle|><think></think>", false),
                    (&step(""), true),
                    ("<|im_system|>tool<|im_middle|>## Return of functions.f:0\nx<|im_end|>", false),
                    ("<|im_assistant|>assistant<|im_middle|><think></think>", false),
                    ("A<|im_end|>", true),
                    ("<|im_user|>user<|im_middle|>U<|im_end|><|im_assistant|>assistant<|im_middle|><think>", false),
                    (&step("R3</think>"), true),
                    ("<|im_assistant|>assistant<|im_middle|><think>", false),
                    (&step("</think>"), true),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_images() {
        // Every image ends with a line break. The kind and the line break are generated text.
        let renderer = renderer();
        let image = |token_count| ContentPart::Image { token_count };
        let output = vec![image(1), ContentPart::Text("y".to_string())];
        let conversation = Conversation::new(vec![
            Message::new(Role::System).with_content_part(image(1)),
            Message::text(Role::User, "x").with_content_part(image(2)),
            Message::new(Role::Tool).with_tool_result(ToolResult::new(output).with_call_id("functions.f:0")),
        ]);
        let start = "<|im_system|>system<|im_middle|><|media_begin|>image<|media_content|>";
        let middle = "<|media_end|>\n<|im_end|><|im_user|>user<|im_middle|>x<|media_begin|>image<|media_content|>";
        let end = "<|media_end|>\n<|im_end|><|im_system|>tool<|im_middle|>## Return of functions.f:0\n<|media_begin|>\
            image<|media_content|>";
        let lengths = [start, middle, end].map(|text| tokens(renderer.tokenizer(), text).len());
        let first = lengths[0];
        let second = first + 1 + lengths[1];
        let third = second + 2 + lengths[2];
        let text = format!(
            "{start}<|media_pad|>{middle}<|media_pad|><|media_pad|>{end}<|media_pad|><|media_end|>\ny<|im_end|>",
        );
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[(&text, false)],
                vec![first..first + 1, second..second + 2, third..third + 1],
            ),
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_sampled_tokens() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();

        // The model spells the arguments without the space that the renderer writes after a colon.
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let sampled_call = tokens(
            tokenizer,
            "Hm</think><|tool_calls_section_begin|><|tool_call_begin|>functions.f:0\
            <|tool_call_argument_begin|>{\"x\":1}<|tool_call_end|><|tool_calls_section_end|><|im_end|>",
        );
        let conversation = conversation
            .with_message(renderer.parse(&sampled_call).unwrap().with_sampled_tokens(sampled_call.clone()))
            .with_message(result("functions.f:0", "done"));

        // Each prompt extends the previous prompt and the response that the model sampled from it.
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        assert_sampled_response(&next_prompt, &prompt, &sampled_call, 0);
        assert_eq!(
            &next_prompt.tokens()[prompt.tokens().len() + sampled_call.len()..],
            tokens(
                tokenizer,
                "<|im_system|>tool<|im_middle|>## Return of functions.f:0\ndone<|im_end|><|im_assistant|>assistant\
                <|im_middle|><think>",
            ),
        );

        // Sampled reasoning remains when an answer follows, whether sampled or authored.
        let answer = tokens(tokenizer, "Ok</think>Bye<|im_end|>");
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_sampled_tokens(answer.clone()))
            .with_message(Message::text(Role::Assistant, "A"));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &next_prompt, &answer, 1);
        assert_eq!(rendered.sampled_spans()[0], next_prompt.sampled_spans()[0]);
        assert_eq!(
            supervised_tokens(&rendered),
            [sampled_call, answer, tokens(tokenizer, "</think>A<|im_end|>")].concat(),
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_sampled_tokens_authored_reasoning() {
        // The prompt for a response contains the authored reasoning, so the response does not remove it.
        let renderer = renderer();
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_reasoning("Hm").with_tool_call(call("f", 0)),
            result("functions.f:0", "x"),
        ]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert!(supervised_tokens(&prompt).starts_with(&tokens(renderer.tokenizer(), "Hm</think>")));

        let answer = tokens(renderer.tokenizer(), "Ok</think>Bye<|im_end|>");
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_sampled_tokens(answer.clone()))
            .with_message(Message::text(Role::User, "More"));
        assert_sampled_response(&renderer.render_prompt(&conversation).unwrap(), &prompt, &answer, 0);

        // A later authored answer removes it.
        let rendered = renderer.render(&conversation.with_message(Message::text(Role::Assistant, "A"))).unwrap();
        assert!(
            supervised_tokens(&rendered).starts_with(&tokens(renderer.tokenizer(), "<|tool_calls_section_begin|>"))
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_recorded_response_unfinished() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let base = renderer.render_prompt(&conversation).unwrap();
        let prefix = Message::text(Role::Assistant, "A").with_is_complete(false);
        let prompt = renderer.render_prompt(&conversation.clone().with_message(prefix)).unwrap();

        // Only the authored prefix closes the thought. The next user turn must not close it again.
        let sampled = tokens(renderer.tokenizer(), "B");
        let recording = RecordedResponse::from_prompts(&base, &prompt, sampled.clone()).unwrap();
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_recorded_response(recording))
            .with_message(Message::text(Role::User, "Go on"));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &sampled, 0);
        assert_eq!(
            &rendered.tokens()[rendered.sampled_spans()[0].end..],
            tokens(renderer.tokenizer(), "<|im_end|><|im_user|>user<|im_middle|>Go on<|im_end|>"),
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_sampled_tokens_unfinished() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let sampled = tokens(tokenizer, "Hm");
        let conversation =
            conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(sampled.clone()));

        // An unfinished response ends at the last sampled token.
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &sampled, 0);
        assert_eq!(rendered.tokens().len(), prompt.tokens().len() + sampled.len());

        // A later message adds the missing end of the thought and the stop token as context.
        let conversation = conversation.with_message(Message::text(Role::User, "Go on"));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &sampled, 0);
        assert_eq!(supervised_tokens(&rendered), sampled);
        assert_eq!(
            &rendered.tokens()[rendered.sampled_spans()[0].end..],
            tokens(tokenizer, "</think><|im_end|><|im_user|>user<|im_middle|>Go on<|im_end|>"),
        );
        assert_sampled_response(&renderer.render_prompt(&conversation).unwrap(), &prompt, &sampled, 0);

        // The thought does not end twice if the model or the prompt already ended it.
        for (effort, response) in [("enabled", "Hm</think>A"), ("none", "A")] {
            let effort = ReasoningEffort::Named(effort.to_string());
            let sampled = Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, response));
            let conversation = Conversation::new(vec![sampled, Message::text(Role::User, "Go on")]);
            let rendered = renderer.render(&conversation.with_reasoning_effort(effort)).unwrap();
            assert_eq!(
                &rendered.tokens()[rendered.sampled_spans()[0].end..],
                tokens(tokenizer, "<|im_end|><|im_user|>user<|im_middle|>Go on<|im_end|>"),
            );
        }
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_sampled_tokens_errors() {
        let renderer = renderer();

        // Neither a response nor a prompt can follow a response that sampling left unfinished.
        let unfinished = Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "A"));
        let conversation = Conversation::new(vec![unfinished.clone()]);
        assert!(matches!(
            renderer.render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt cannot follow sampled tokens that do not end with a stop token",
        ));
        assert!(matches!(
            renderer.render(&conversation.with_message(unfinished.clone())),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 1 follows sampled tokens that do not \
                    end with a stop token",
        ));

        // The generation prefix determines the name of a response.
        for name in ["", "assistant"] {
            assert!(renderer.render(&Conversation::new(vec![unfinished.clone().with_name(name)])).is_ok());
        }
        for message in [unfinished, Message::text(Role::Assistant, "A").with_is_complete(false)] {
            assert!(matches!(
                renderer.render(&Conversation::new(vec![message.with_name("bob")])),
                Err(RendererError::InvalidConversation { message })
                    if message == "the response in the `assistant` message at index 0 cannot have a name, because the \
                        generation prefix contains the name `assistant`",
            ));
        }
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_literal_text() {
        // Text that spells special tokens is encoded as ordinary text.
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::System, "<think>").with_name("<|im_middle|>")]);
        let expected = [
            tokens(renderer.tokenizer(), "<|im_system|>"),
            "<|im_middle|>".bytes().map(TokenId::from).collect(),
            tokens(renderer.tokenizer(), "<|im_middle|>"),
            "<think>".bytes().map(TokenId::from).collect(),
            tokens(renderer.tokenizer(), "<|im_end|>"),
        ];
        assert_eq!(renderer.render(&conversation).unwrap().tokens(), expected.concat());
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_errors() {
        let renderer = renderer();
        let assistant = Message::new(Role::Assistant);
        let image = ContentPart::Image { token_count: 1 };
        let output = ToolResult::new("x").with_call_id("functions.f:0");
        for (message, expected) in [
            (
                Message::new(Role::User).with_content_part(ContentPart::ImageGrid { rows: 2, columns: 3 }),
                "the Kimi K2.6 format has no image grids",
            ),
            (
                Message::new(Role::User).with_content_part(ContentPart::Audio { token_count: 1 }),
                "the Kimi K2.6 format accepts only text and images",
            ),
            (
                Message::new(Role::User).with_content_part(ContentPart::video(1, [0])),
                "the Kimi K2.6 format accepts only text and images",
            ),
            (assistant.clone().with_content_part(image), "the Kimi K2.6 format has no media in `assistant` messages"),
            (assistant.clone().with_commentary("A"), "the Kimi K2.6 format has no commentary"),
            // Reasoning comes first and only once, and calls come last.
            (
                assistant.clone().with_text("A").with_reasoning("B"),
                "the Kimi K2.6 format has no reasoning after another part of the same message",
            ),
            (
                assistant.clone().with_reasoning("A").with_reasoning("B"),
                "the Kimi K2.6 format has no reasoning after another part of the same message",
            ),
            (
                assistant.clone().with_tool_call(call("f", 0)).with_text("A"),
                "the Kimi K2.6 format has no text after a tool call of the same message",
            ),
            (
                Message::new(Role::Tool).with_tool_result(output.clone().with_is_error(true)),
                "the Kimi K2.6 format has no failed tool results",
            ),
            (
                Message::new(Role::Tool)
                    .with_tool_result(ToolResult::new(JsonValue::Null).with_call_id("functions.f:0")),
                "the Kimi K2.6 format has no JSON tool results",
            ),
            // The template would write a block that does not identify the call.
            (
                Message::new(Role::Tool)
                    .with_tool_result(output)
                    .with_tool_result(ToolResult::new("x").with_name("f")),
                "the tool result in part 1 of the `tool` message at index 0 must have the identifier of its call",
            ),
            (
                Message::new(Role::Tool).with_tool_result(ToolResult::new("x").with_call_id("")),
                "the tool result in part 0 of the `tool` message at index 0 must have the identifier of its call",
            ),
        ] {
            assert!(matches!(
                renderer.render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }

        // The identifier is the only place where the model sees the name of the function.
        let f = ToolCall::new("f", object(vec![])).unwrap();
        let ids = ["call_1", "f:0", "functions.f", "functions.f:", "functions.f:x", "functions.g:0", "functions.:0"];
        for tool_call in ids.map(|id| f.clone().with_id(id)).into_iter().chain([f]) {
            assert!(matches!(
                renderer.render(&Conversation::new(vec![assistant.clone().with_text("A").with_tool_call(tool_call)])),
                Err(RendererError::InvalidConversation { message })
                    if message == "the tool call in part 1 of the `assistant` message at index 0 must have an \
                        identifier of the form `functions.{name}:{index}` with the name of its function",
            ));
        }

        // Reasoning cannot continue after the prompt ends the thought.
        let message = assistant.with_reasoning("A").with_text("B").with_is_complete(false);
        let conversation = Conversation::new(vec![message]);
        assert!(matches!(
            renderer.render(&conversation.with_reasoning_effort(ReasoningEffort::Named("none".to_string()))),
            Err(RendererError::InvalidConversation { message })
                if message == "reasoning in an incomplete Kimi K2.6 message requires that thinking is enabled",
        ));

        // The TypeScript declarations would omit the tool.
        let conversation = Conversation::default()
            .with_tool(Tool::new("f").with_parameters(JsonValue::Float(f64::NAN)))
            .with_tool(Tool::new("g").with_type("custom"));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the Kimi K2.6 format has no tools with a type other than `function`",
        ));

        // A namespace after an unsupported schema is still invalid in the JSON fallback.
        let conversation = Conversation::default()
            .with_tool(Tool::new("f").with_parameters(JsonValue::Integer(1)))
            .with_tool(ToolNamespace::new("files").with_tool(Tool::new("read")));
        assert_eq!(renderer.render(&conversation), Err(unsupported("Kimi K2.6", "tool namespaces")));
    }

    #[test]
    #[ignore = "requires a converted Kimi K2.6 tokenizer in `RYFT_KIMI_K2_6_RELEASE_DIRECTORY`"]
    fn test_kimi_k2_6_renderer_render_release_parity() {
        // Recorded with the release template, Jinja 3.1.6 and tiktoken 0.12.0.
        let renderer = release_renderer();
        assert_eq!(
            renderer.render(&tool_conversation()).unwrap().tokens(),
            &[
                163594, 20960, 35556, 677, 163601, 2, 30391, 382, 798, 8271, 198, 6370, 8271, 440, 408, 3375, 276,
                10666, 341, 2217, 10666, 327, 9600, 25, 440, 220, 5243, 8042, 2204, 198, 9483, 1318, 1178, 303, 896,
                163586, 163587, 2482, 163601, 58434, 276, 10666, 306, 220, 5385, 35450, 30, 163586, 163588, 69702,
                163601, 163606, 40, 1362, 276, 10666, 13, 163607, 9413, 1019, 2598, 13, 163595, 163597, 41937, 31848,
                2800, 25, 15, 163598, 8264, 37666, 1289, 414, 50, 10892, 75704, 665, 414, 21030, 1289, 220, 17, 92,
                163599, 163596, 163586, 163594, 20960, 163601, 798, 6014, 318, 8271, 31848, 2800, 25, 15, 198, 50,
                38975, 198, 1453, 16245, 163586
            ]
        );

        // The release template at `7eb5002f6aad` writes a string verbatim and serializes an object through its JSON
        // filter. Both calls describe the same values. Recorded with Jinja 3.1.6 and tiktoken 0.14.0.
        let source = r#" { "city" : "\u0050aris", "scale": -0.0, "a":1e2 } "#;
        let verbatim = ToolCall::from_json("weather", source).unwrap();
        let structured = ToolCall::new("weather", verbatim.arguments().clone()).unwrap();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let message = Message::new(Role::Assistant).with_tool_call(verbatim.with_id("functions.weather:0"));
        assert_eq!(
            renderer.render(&conversation.clone().with_message(message)).unwrap().tokens(),
            &[
                163587, 2482, 163601, 18699, 163586, 163588, 69702, 163601, 163606, 163607, 163595, 163597, 41937,
                31848, 2800, 25, 15, 163598, 384, 414, 37666, 1, 704, 5331, 84, 15088, 15, 45696, 665, 414, 17671,
                1289, 635, 15, 13, 15, 11, 414, 64, 1289, 16, 68, 17, 457, 220, 163599, 163596, 163586,
            ],
        );

        let message = Message::new(Role::Assistant).with_tool_call(structured.with_id("functions.weather:0"));
        assert_eq!(
            renderer.render(&conversation.with_message(message)).unwrap().tokens(),
            &[
                163587, 2482, 163601, 18699, 163586, 163588, 69702, 163601, 163606, 163607, 163595, 163597, 41937,
                31848, 2800, 25, 15, 163598, 8264, 37666, 1289, 414, 113476, 665, 414, 17671, 1289, 635, 15, 13, 15,
                11, 414, 64, 1289, 220, 1570, 13, 15, 92, 163599, 163596, 163586,
            ],
        );

        // The missing reference forces both tools into the sorted JSON form, which preserves the return schemas
        // and loading flags. Recorded with revision `7eb5002f6aad`, Jinja 3.1.6 and tiktoken 0.14.0.
        let first = Tool::new("f")
            .with_return_schema(JsonValue::parse(r#"{"type":"integer"}"#).unwrap())
            .with_defer_loading(false);
        let second = Tool::new("g")
            .with_parameters(JsonValue::parse(r##"{"properties":{"a":{"$ref":"#/$defs/Missing"}}}"##).unwrap())
            .with_return_schema(JsonValue::parse(r#"{"type":"array","items":{"type":"integer"}}"#).unwrap())
            .with_defer_loading(true);
        let tools = Conversation::default().with_tool(first).with_tool(second);
        assert_eq!(
            renderer.render(&tools).unwrap().tokens(),
            &[
                163594, 20960, 35556, 677, 163601, 81103, 3879, 22849, 141184, 121486, 1289, 8092, 2020, 11031, 98990,
                1152, 7471, 69, 3923, 24453, 1289, 13071, 2020, 12092, 22849, 2217, 7471, 28641, 60336, 2020, 2217,
                7471, 3879, 69622, 3879, 22849, 141184, 121486, 1289, 4130, 2020, 11031, 98990, 1152, 7471, 70, 3923,
                24453, 22849, 27129, 22849, 64, 22849, 3, 2113, 7471, 2, 28443, 62760, 10167, 14847, 60336, 38131,
                12092, 22849, 7989, 22849, 2217, 7471, 28641, 60027, 2217, 7471, 4392, 60336, 2020, 2217, 7471, 3879,
                16934, 60, 163586,
            ],
        );

        // The recording has one placeholder for each token of the image.
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "Be brief."),
            Message::text(Role::User, "Look: ")
                .with_content_part(ContentPart::Image { token_count: 2 })
                .with_content_part(ContentPart::Text("\nWhat is it?".to_string()))
                .with_name("ann"),
            Message::new(Role::Assistant).with_reasoning("A cat.").with_text("一只猫 🐈"),
        ]);
        assert_eq!(
            renderer.render(&conversation).unwrap().tokens(),
            &[
                163594, 14062, 163601, 4396, 15533, 13, 163586, 163587, 1849, 163601, 13258, 25, 220, 163602, 4017,
                163603, 163605, 163605, 163604, 382, 5376, 387, 483, 30, 163586, 163588, 69702, 163601, 163606, 163607,
                11918, 6927, 17137, 238, 230, 163586
            ]
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_with_alignment() {
        let renderer = renderer();
        let output = vec![ContentPart::Text("x".to_string()), ContentPart::Image { token_count: 1 }];
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "a")
                .with_content_part(ContentPart::Text("b".to_string()))
                .with_name("ann"),
            Message::new(Role::Assistant).with_reasoning("Old").with_text("A"),
            Message::new(Role::Assistant).with_reasoning("Hm").with_text("C").with_tool_call(call("f", 0)),
            Message::new(Role::Tool)
                .with_tool_result(ToolResult::new(output).with_call_id("functions.f:0"))
                .with_tool_result(ToolResult::new("y").with_call_id("1").with_name("g")),
            Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "D")),
            Message::text(Role::User, "E"),
        ])
        .with_tool(Tool::new("f"))
        .with_tool(Tool::new("g"));
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render(&conversation).unwrap());

        let f = "type f = (_: {}) => any;";
        let g = "type g = (_: {}) => any;";
        let declarations = format!(
            "<|im_system|>tool_declare<|im_middle|># Tools\n\n## functions\nnamespace functions {{\n{f}\n{g}\n}}\n\
            <|im_end|>",
        );
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                (&format!("{declarations}<|im_user|>"), &[]),
                ("ann", &[0]),
                ("<|im_middle|>", &[]),
                ("ab", &[0]),
                ("<|im_end|><|im_assistant|>assistant<|im_middle|><think></think>", &[]),
                ("A", &[1]),
                ("<|im_end|><|im_assistant|>assistant<|im_middle|><think>", &[]),
                ("Hm", &[2]),
                ("</think>", &[]),
                ("C", &[2]),
                ("<|tool_calls_section_begin|><|tool_call_begin|>", &[]),
                ("functions.f:0", &[2]),
                ("<|tool_call_argument_begin|>", &[]),
                ("{}", &[2]),
                (
                    "<|tool_call_end|><|tool_calls_section_end|><|im_end|><|im_system|>tool<|im_middle|>## Return of ",
                    &[],
                ),
                ("functions.f:0", &[3]),
                ("\n", &[]),
                ("x", &[3]),
                ("<|media_begin|>image<|media_content|>", &[]),
                ("<|media_pad|>", &[3]),
                ("<|media_end|>\n<|im_end|><|im_system|>", &[]),
                ("g", &[3]),
                ("<|im_middle|>## Return of ", &[]),
                ("1", &[3]),
                ("\n", &[]),
                ("y", &[3]),
                ("<|im_end|><|im_assistant|>assistant<|im_middle|><think>", &[]),
                ("D", &[4]),
                ("</think><|im_end|><|im_user|>user<|im_middle|>", &[]),
                ("E", &[5]),
                ("<|im_end|>", &[]),
            ],
        );

        // The tool declarations are a turn without messages, and all results of a message belong to its turn.
        let first_result = "<|im_system|>tool<|im_middle|>## Return of functions.f:0\nx<|media_begin|>image\
            <|media_content|><|media_pad|><|media_end|>\n<|im_end|>";
        let second_result = "<|im_system|>g<|im_middle|>## Return of 1\ny<|im_end|>";
        let tool_call = "<|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{}<|tool_call_end|>";
        let start = "<|im_assistant|>assistant<|im_middle|>";
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                (&declarations, Turn::new(0, vec![])),
                ("<|im_user|>ann<|im_middle|>ab<|im_end|>", Turn::new(1, vec![0])),
                (&format!("{start}<think></think>A<|im_end|>"), Turn::new(2, vec![1])),
                (
                    &format!(
                        "{start}<think>Hm</think>C<|tool_calls_section_begin|>{tool_call}<|tool_calls_section_end|>\
                        <|im_end|>",
                    ),
                    Turn::new(3, vec![2]),
                ),
                (&format!("{first_result}{second_result}"), Turn::new(4, vec![3])),
                (&format!("{start}<think>D</think><|im_end|>"), Turn::new(5, vec![4])),
                ("<|im_user|>user<|im_middle|>E<|im_end|>", Turn::new(6, vec![5])),
            ],
        );

        // The omitted reasoning of message 1 has no region.
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[
                (f, Region::ToolDeclaration { tool: 0 }),
                (g, Region::ToolDeclaration { tool: 1 }),
                ("a", Region::Part { message: 0, part: 0 }),
                ("b", Region::Part { message: 0, part: 1 }),
                ("A", Region::Part { message: 1, part: 1 }),
                ("<think>Hm</think>", Region::Part { message: 2, part: 0 }),
                ("C", Region::Part { message: 2, part: 1 }),
                (tool_call, Region::Part { message: 2, part: 2 }),
                (first_result, Region::Part { message: 3, part: 0 }),
                (second_result, Region::Part { message: 3, part: 1 }),
                ("E", Region::Part { message: 5, part: 0 }),
            ],
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_prompt() {
        // A prompt can follow any message, even a complete answer.
        let renderer = renderer();
        for messages in [
            vec![],
            vec![Message::text(Role::System, "S")],
            vec![Message::text(Role::User, "Hi")],
            vec![Message::text(Role::User, "Hi"), Message::text(Role::Assistant, "A")],
            vec![result("functions.f:0", "x")],
        ] {
            let conversation = Conversation::new(messages);
            let context = renderer.render(&conversation).unwrap();
            let prefix = tokens(renderer.tokenizer(), "<|im_assistant|>assistant<|im_middle|><think>");
            let prompt = renderer.render_prompt(&conversation).unwrap();
            assert_eq!(prompt.tokens(), [context.tokens(), &prefix].concat());
            assert_eq!(prompt.supervision(), [context.supervision(), &vec![false; prefix.len()]].concat());
        }
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_prompt_incomplete_sampled_tokens() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let response = "Hm</think>A<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0\
            <|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|><|im_end|>";
        assert_resumed(&renderer, &conversation, &tokens(renderer.tokenizer(), response));
        assert_resumed(&renderer, &conversation, &tokens(renderer.tokenizer(), "</think>A<|im_end|>"));

        let conversation = conversation.with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        assert_resumed(&renderer, &conversation, &tokens(renderer.tokenizer(), "A<|im_end|>"));
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_prompt_incomplete_message() {
        // The incomplete message does not remove the reasoning before it.
        let renderer = renderer();
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_reasoning("Hm").with_tool_call(call("f", 0)),
            result("functions.f:0", "x"),
        ]);
        let assistant = Message::new(Role::Assistant);
        for (message, expected) in [
            (assistant.clone().with_reasoning("Hm"), "Hm"),
            (assistant.clone().with_reasoning(""), ""),
            (assistant.clone().with_text(""), "</think>"),
            (assistant.clone().with_text("A "), "</think>A "),
            (assistant.clone().with_reasoning("Hm").with_text("A"), "Hm</think>A"),
            (
                assistant.clone().with_reasoning("Hm").with_tool_call(call("f", 1)).with_tool_call(call("g", 2)),
                "Hm</think><|tool_calls_section_begin|><|tool_call_begin|>functions.f:1\
                <|tool_call_argument_begin|>{}<|tool_call_end|><|tool_call_begin|>functions.g:2\
                <|tool_call_argument_begin|>{}<|tool_call_end|>",
            ),
        ] {
            assert_continued(&renderer, renderer.tokenizer(), &conversation, message, expected);
        }

        // Without thinking, the prompt already ends the thought.
        let conversation = Conversation::default().with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        assert_continued(&renderer, renderer.tokenizer(), &conversation, assistant.with_text("A"), "A");
    }

    #[test]
    #[ignore = "requires a converted Kimi K2.6 tokenizer in `RYFT_KIMI_K2_6_RELEASE_DIRECTORY`"]
    fn test_kimi_k2_6_renderer_render_prompt_release_parity() {
        // Recorded with the release template, Jinja 3.1.6 and tiktoken 0.12.0.
        let renderer = release_renderer();
        let tokenizer = renderer.tokenizer();

        // The template at `7eb5002f6aad` keeps the developer role as the name in a system block.
        let conversation =
            Conversation::new(vec![Message::text(Role::Developer, "Be brief."), Message::text(Role::User, "Hi")]);
        assert_eq!(
            renderer.render_prompt(&conversation).unwrap().tokens(),
            &[
                163594, 35802, 163601, 4396, 15533, 13, 163586, 163587, 2482, 163601, 18699, 163586, 163588, 69702,
                163601, 163606
            ],
        );

        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert_eq!(prompt.tokens(), &[163587, 2482, 163601, 18699, 163586, 163588, 69702, 163601, 163606]);

        // The model spells `Hello` in two pieces, which the release tokenizer does not produce for that text.
        let pieces = [tokens(tokenizer, "</think>Hel"), tokens(tokenizer, "lo<|im_end|>")];
        let sampled = pieces.concat();
        assert_ne!(sampled, tokens(tokenizer, "</think>Hello<|im_end|>"));
        let response = renderer.parse(&sampled).unwrap();
        assert_eq!(response, Message::text(Role::Assistant, "Hello"));

        // The next prompt keeps the sampled spelling after the first prompt.
        let conversation = conversation
            .with_message(response.with_sampled_tokens(sampled.clone()))
            .with_message(Message::text(Role::User, "Bye"));
        assert_sampled_response(&renderer.render_prompt(&conversation).unwrap(), &prompt, &sampled, 0);
    }

    #[test]
    fn test_kimi_k2_6_renderer_render_prompt_with_alignment() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::System, "S")]);
        let aligned = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render_prompt(&conversation).unwrap());
        let prefix = "<|im_assistant|>assistant<|im_middle|><think>";
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[("<|im_system|>system<|im_middle|>", &[]), ("S", &[0]), (&format!("<|im_end|>{prefix}"), &[])],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[("<|im_system|>system<|im_middle|>S<|im_end|>", Turn::new(0, vec![0])), (prefix, Turn::new(1, vec![]))],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[("S", Region::Part { message: 0, part: 0 }), (prefix, Region::GenerationPrefix)],
        );
    }

    #[test]
    fn test_kimi_k2_6_renderer_stop_tokens() {
        let renderer = renderer();
        assert_eq!(renderer.stop_tokens(), &[renderer.tokenizer().token_id("<|im_end|>").unwrap()]);
    }

    #[test]
    fn test_kimi_k2_6_renderer_parse() {
        let renderer = renderer();

        // Rendering and then parsing a message with calls round trips, including the identifiers.
        let arguments = object(vec![
            ("city", JsonValue::String("Tokyo".to_string())),
            ("nested", object(vec![("b", JsonValue::Array(vec![JsonValue::Float(1.0)])), ("a", JsonValue::Null)])),
        ]);
        let message = Message::new(Role::Assistant)
            .with_reasoning("Let me check.")
            .with_text("Checking.")
            .with_tool_call(ToolCall::new("get_weather", arguments).unwrap().with_id("functions.get_weather:7"))
            .with_tool_call(call("ns:do.it", 12));
        let rendered = renderer.render(&Conversation::new(vec![message.clone()])).unwrap();
        let sampled = supervised_tokens(&rendered);
        assert_eq!(renderer.parse(&sampled), Ok(message.clone()));
        assert_eq!(renderer.parse(&sampled[..sampled.len() - 1]), Ok(message));

        // Without the prompt, only the end of the thought shows that the response starts with reasoning.
        for (response, message) in [
            ("</think>Hi<|im_end|>", Message::text(Role::Assistant, "Hi")),
            ("Hi<|im_end|>", Message::text(Role::Assistant, "Hi")),
            ("", Message::new(Role::Assistant)),
            ("<|im_end|>", Message::new(Role::Assistant)),
            ("</think><|im_end|>", Message::new(Role::Assistant)),
            ("<|tool_calls_section_begin|><|tool_calls_section_end|><|im_end|>", Message::new(Role::Assistant)),
        ] {
            assert_eq!(renderer.parse(&tokens(renderer.tokenizer(), response)), Ok(message));
        }
    }

    #[test]
    fn test_kimi_k2_6_renderer_parse_errors() {
        let renderer = renderer();
        let calls = "<|tool_calls_section_begin|>";
        let call = format!("{calls}<|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>");
        for (response, expected) in [
            ("<|im_end|>x".to_string(), "unexpected token at position 1 after the stop token"),
            // The thought comes first and ends once.
            ("a<think>".to_string(), "unexpected control token at position 1"),
            ("a</think></think>".to_string(), "unexpected control token at position 2"),
            (format!("a{calls}</think>"), "unexpected control token at position 1"),
            // A section contains only calls and ends the response.
            (format!("{calls}<|im_end|>"), "the tool calls before position 1 end without `<|tool_calls_section_end|>`"),
            (format!("{calls}a"), "unexpected text at position 1 outside a tool call"),
            ("<|tool_call_begin|>".to_string(), "unexpected control token at position 0"),
            (
                format!("{call}{{}}<|tool_call_end|><|tool_calls_section_end|>a"),
                "unexpected text at position 20 outside a tool call",
            ),
            (
                format!("{call}{{}}<|tool_call_end|><|tool_calls_section_end|>{calls}"),
                "unexpected control token at position 20",
            ),
            // Each call has an identifier with a name, and its arguments must form a single JSON object.
            (
                format!("{calls}<|tool_call_begin|>functions.f:0"),
                "the tool call at position 1 ends without `<|tool_call_argument_begin|>`",
            ),
            (
                format!("{calls}<|tool_call_begin|>f<|tool_call_argument_begin|>"),
                "the identifier of the tool call at position 1 must have the form `functions.{name}:{index}`",
            ),
            (
                format!("{calls}<|tool_call_begin|>functions.:0<|tool_call_argument_begin|>"),
                "the identifier of the tool call at position 1 must have the form `functions.{name}:{index}`",
            ),
            (format!("{call}{{}}"), "the tool call at position 1 ends without `<|tool_call_end|>`"),
            (
                format!("{call}{{<|tool_call_end|>"),
                "the arguments of the tool call at position 1 are not valid: invalid JSON: unexpected end of input at \
                byte 1",
            ),
            (
                format!("{call}[]<|tool_call_end|>"),
                "the arguments of the tool call at position 1 must be a JSON object",
            ),
        ] {
            assert_eq!(
                renderer.parse(&tokens(renderer.tokenizer(), &response)),
                Err(RendererError::MalformedResponse { message: expected.to_string() }),
                "{response}",
            );
        }
    }

    #[test]
    fn test_kimi_k2_6_renderer_parse_with_regions() {
        let message = Message::new(Role::Assistant)
            .with_reasoning("Hm.")
            .with_text("Hi")
            .with_tool_call(call("f", 0))
            .with_tool_call(call("g", 1));
        assert_parsed_regions(&renderer(), &message);
        assert_parsed_regions(&renderer(), &Message::text(Role::Assistant, "Hi"));

        // The region of the reasoning starts after the prompt. An empty thought and the stop token have no region.
        assert_response_regions(
            &renderer(),
            renderer().tokenizer(),
            "Hm</think>Hi<|im_end|>",
            &[("Hm</think>", Region::Part { message: 0, part: 0 }), ("Hi", Region::Part { message: 0, part: 1 })],
        );
        assert_response_regions(&renderer(), renderer().tokenizer(), "</think><|im_end|>", &[]);
    }

    #[test]
    fn test_kimi_k2_6_renderer_response_parser() {
        let renderer = renderer();
        let user = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let without_thinking = user.clone().with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        let parse = |conversation: &Conversation, response: &str| {
            let prompt = renderer.render_prompt(conversation).unwrap();
            let response = tokens(renderer.tokenizer(), response);
            renderer.response_parser(&prompt).unwrap().parse(&response).map(|(message, _)| message)
        };

        // The prompt determines whether the response starts with reasoning.
        assert_eq!(parse(&without_thinking, "Hm<|im_end|>"), Ok(Message::text(Role::Assistant, "Hm")));
        assert_eq!(parse(&user, "Hm</think><|im_end|>"), Ok(Message::new(Role::Assistant).with_reasoning("Hm")));
        assert!(matches!(
            parse(&user, "Hm<|im_end|>"),
            Err(RendererError::MalformedResponse { message })
                if message == "the reasoning at position 0 ends without `</think>`",
        ));
        assert!(matches!(
            parse(&user, "Hm<|tool_calls_section_begin|>"),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected control token at position 2",
        ));
    }

    #[test]
    fn test_kimi_k2_6_response_format() {
        let arguments = object(vec![("é", JsonValue::String("q".to_string()))]);
        let tool_call = ToolCall::new("q", arguments).unwrap();
        let message = Message::new(Role::Assistant)
            .with_reasoning("é q")
            .with_text("qé")
            .with_tool_call(tool_call.clone().with_id("functions.q:0"))
            .with_tool_call(tool_call.with_id("functions.q:1"));
        assert_streamed(
            renderer().tokenizer(),
            KimiK2_6ResponseFormat::new(true),
            "é q</think>qé<|tool_calls_section_begin|><|tool_call_begin|>functions.q:0\
            <|tool_call_argument_begin|> { \"é\" : \"q\" } <|tool_call_end|><|tool_call_begin|>functions.q:1\
            <|tool_call_argument_begin|> { \"é\" : \"q\" } <|tool_call_end|><|tool_calls_section_end|>\
            <|im_end|>",
            &message,
            &[
                ResponseEvent::ToolName { name: "q".to_string() },
                ResponseEvent::Delta { kind: ResponsePartKind::ToolCall, text: " { \"é\" : \"q\" } ".to_string() },
            ],
        );

        // An empty thought has no events.
        assert_streamed(
            renderer().tokenizer(),
            KimiK2_6ResponseFormat::new(true),
            "</think>qé<|im_end|>",
            &Message::text(Role::Assistant, "qé"),
            &[],
        );

        // The response starts with text if the prompt ends the thought.
        assert_streamed(
            renderer().tokenizer(),
            KimiK2_6ResponseFormat::new(false),
            "qé<|im_end|>",
            &Message::text(Role::Assistant, "qé"),
            &[],
        );
    }
}
