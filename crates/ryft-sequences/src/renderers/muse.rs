use std::borrow::Cow;
use std::cell::LazyCell;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::mem::take;
use std::ops::Range;
use std::slice::from_ref;

use crate::renderers::conversations::{
    ContentPart, Conversation, MediaKind, Message, MessagePart, ReasoningEffort, Region, RenderedConversation,
    RenderedConversationBuilder, Role, ToolCall, ToolDeclaration, ToolNamespace, ToolResult,
};
use crate::renderers::json::{JsonFormat, JsonValue, write_string};
use crate::renderers::responses::{
    ArgumentSyntax, MarkerScanner, ResponseFormat, ResponseParser, ResponsePartKind, ResponsePiece, ResponseWriter,
    ToolCallDelta, ValueDelta,
};
use crate::renderers::{Renderer, RendererError, impl_render_methods, require_special_token};
use crate::{TokenId, Tokenizer};

/// Chat template of a Muse checkpoint.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MuseTemplate {
    /// [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/chat_template.jinja).
    Glimmer1_5,
}

impl MuseTemplate {
    /// Returns the maximum context length of the template in tokens.
    pub const fn maximum_sequence_length(self) -> usize {
        match self {
            Self::Glimmer1_5 => 1_048_576,
        }
    }
}

/// First paragraph of the system block.
const IDENTITY: &str = "You are an open source large language model trained by Meta Superintelligence Labs";

/// Knowledge cutoff date that the system block states.
const KNOWLEDGE_CUTOFF: &str = "2026-02-28";

/// Parameter schema of tools whose schema is empty.
const EMPTY_PARAMETERS: &str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";

/// Instructions that precede the JSON lines of the tool definitions.
const TOOL_DEFINITIONS_PREFIX: &str = concat!(
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
    "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n",
    "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n",
    "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n",
    "</atem:invoke>\n</atem:function_calls>\n\n",
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. ",
    "Note that spaces for string values are not stripped. ",
    "The output is not expected to be valid XML and is parsed with regular expressions.\n",
    "Here are the functions available in JSONSchema format:\n",
    "// Tool metadata",
);

/// Examples and constraints that follow the JSON lines of the tool definitions.
const TOOL_DEFINITIONS_SUFFIX: &str = concat!(
    "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its ",
    "own message (one tool call per message) in consecutive messages, as shown below:\n",
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than ",
    "`example_tool_name_1.example_function_name_1`)\n\n",
    "to=example_tool_name_1.example_function_name_1\n\n",
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n",
    "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n",
    "</atem:invoke>\n</atem:function_calls>\n\n",
    "to=example_tool_name_2.example_function_name_2\n\n",
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n",
    "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n",
    "\"multiple\" lines\n</atem:parameter>\n",
    "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n",
    "</atem:invoke>\n</atem:function_calls>\n\n",
    "Tool Use Constraints:\n",
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across ",
    "separate messages in the same assistant turn, one per message.",
);

/// [`Renderer`] for Muse models that implements the [chat template](MuseTemplate::Glimmer1_5) of Muse Glimmer 1.5.
///
/// # Format
///
/// A conversation starts with `<|begin_of_text|>` and consists of blocks `<|start|>{header}<|message|>{body}{end}`.
/// The end token is `<|eot|>` at the end of a turn or `<|eom|>` when the assistant continues. The template escapes each
/// part before joining them. It writes `<|` as `< |`, `<image>` as `< image>`, and `<video>` as `< video>`. A sequence
/// split across parts stays intact. Headers also replace line breaks with spaces. The renderer encodes headers and
/// bodies with [`SpecialTokenEncoding::Literal`](crate::SpecialTokenEncoding::Literal) so text cannot produce control
/// tokens.
///
///   - The first block has the header `system`. Blank lines separate its paragraphs. It starts with `You are an open
///     source large language model trained by Meta Superintelligence Labs` and `Knowledge cutoff: 2026-02-28.`. If
///     [`Self::with_current_date`] sets a date, `Current date: {date}.` follows with the date inserted verbatim. A
///     leading system or developer message follows with `reasoning effort` renamed to `reasoning strength` in four
///     capitalizations. The block then gives the tool definitions if present, `Reasoning strength: {strength}.` unless
///     the leading message states a strength, and the valid recipients.
///   - The named efforts `low`, `medium`, `high`, and `xhigh` select `8`, `32`, `256`, and `512`, respectively.
///     A missing or empty name selects `512`. The renderer requires named efforts, even though the template treats
///     numeric zero as a missing effort. To set a custom strength, state it in the leading instructions.
///   - The tool definitions contain one JSON object per tool with its name, description, and parameter schema, spelled
///     like Python's `json.dumps` with its default separators `, ` and `: `. A parameter schema without the key
///     `additionalProperties` gains `"additionalProperties": false`, and an empty schema becomes `{"type": "object",
///     "properties": {}, "additionalProperties": false}`. The template omits return schemas. The recipients `self`,
///     `commentary`, and `user` are reserved and cannot be tool names.
///   - A [`ToolNamespace`] contributes one metadata entry and qualifies the names of its functions with the namespace
///     name and a period. Use the full name (e.g., `travel.weather`) in calls and results. The valid recipients include
///     one wildcard per namespace and the first standalone function as an example.
///   - Deferred functions omit their parameter schemas. In a deferred namespace the default template only
///     lists a function if it explicitly opts out of deferral and at least one other member does not. Use
///     [`Self::with_deferred_tool_names_only`] to also list the deferred members without their descriptions.
///   - Later system, developer and user messages have their role as the header of their block. A tool result is a
///     block with the header `tool {name}` and the body `<tool_output name="{name}">\n{content}\n</tool_output>`,
///     in which the name is escaped like an XML attribute. If the name is absent or empty, the renderer looks up the
///     function name of the last call in the conversation with the same identifier, falling back to the identifier
///     itself. The renderer ignores the names of messages.
///   - Each image part is `<|image_start|>`, `token_count` `<|patch|>` placeholder tokens, and `<|image_end|>`, which
///     is the expansion by the processor of the release of the single `<|patch|>` that the template emits per image.
///     Images are only allowed in user messages and tool results. Audio and video parts are rejected, although the
///     release also accepts videos.
///   - An assistant message is a sequence of blocks with the header `assistant to={recipient}`, one for each part that
///     is not empty. Adjacent content parts share a block. The [table below](#message-parts) lists the recipients. The
///     body of a tool call is
///     `<atem:function_calls>\n<atem:invoke name="{name}">\n{parameters}</atem:invoke>\n</atem:function_calls>`. There
///     is one `<atem:parameter name="{key}">{value}</atem:parameter>\n` per argument, in which strings are written as
///     they are, other scalars as JSON, and arrays and objects as JSON with the separators of the tool definitions. The
///     renderer rejects argument values containing `</atem:parameter>` because the format cannot escape the closing
///     tag.
///   - [`Renderer::render_prompt`] appends `<|start|>assistant`, unless the model continues the last part or the
///     sampled tokens of an [incomplete message](#message-parts).
///
/// The supervision mask is `true` for the tokens of assistant messages, except for the `<|start|>assistant` that opens
/// an assistant turn because it is the generation prompt. The model samples that opener itself after `<|eom|>`, so it
/// is supervised there. Sampling stops at `<|end_of_text|>` or `<|eot|>`. The last tool call of a turn ends with
/// `<|eot|>`, so `<|eom|>` does not stop sampling.
///
/// # Message Parts
///
/// The parts of an assistant message can have any order. The recipient of a block depends on its part, and the end
/// token tells whether the assistant continues:
///
/// | Part of the Message          | Recipient     | End Token                  |
/// | ---------------------------- | ------------- | -------------------------- |
/// | Reasoning                    | `self`        | `<\|eom\|>`                |
/// | Commentary                   | `commentary`  | `<\|eom\|>`                |
/// | Content before other parts   | `commentary`  | `<\|eom\|>`                |
/// | Content at the end           | `user`        | `<\|eot\|>`                |
/// | Tool call before other parts | function name | `<\|eom\|>`                |
/// | Tool call at the end         | function name | `<\|eot\|>` or `<\|eom\|>` |
///
/// The template receives the reasoning, the content and the tool calls of a message separately and writes them in this
/// order. It sends the content of a message with tool calls to `commentary`, because messages to `user` end the turn.
/// The renderer applies the same rule to every other order. A call at the end of a message ends with `<|eom|>` if
/// another authored assistant message follows it or if the message is incomplete, because the assistant then continues.
/// A complete message without any non-empty part is an empty block to `user`.
///
/// Commentary is the text that the model sends to `commentary`. Because content before another part goes there too,
/// a parsed response has [`MessagePart::Commentary`] in its place.
///
/// A result consists of text and images. The renderer rejects JSON results and failed results, because the template has
/// no form for them.
///
/// If the last part of an [incomplete message](Message::with_is_complete) is text, commentary or reasoning, its block
/// has no end token and the prompt ends there. After a tool call, the prompt ends with the `<|start|>assistant` of the
/// next block.
///
/// # Sampled Tokens
///
/// [Response tokens](Message::with_response_tokens) replace all the assistant blocks of a message, including their last
/// `<|eot|>`. The renderer supplies the generation prompt `<|start|>assistant` as context. If the preceding assistant
/// message contains authored tool calls, the last call ends with `<|eot|>` as it would at the end of the prompt.
///
/// No message can follow sampled tokens that end with `<|end_of_text|>`. If sampling stops inside a block, a prompt
/// or another sampled response cannot follow it directly. The renderer supplies `<|eot|>` as context before a later
/// authored message. To continue sampling instead, mark the message as [incomplete](Message::with_is_complete). A
/// response ending in `<|eom|>` already completes a block, so sampling can resume immediately. [`Renderer::parse`]
/// returns tool calls without identifiers. Give each subsequent tool result a non-empty [name](ToolResult::with_name).
///
/// # Parsing
///
/// [`Renderer::parse`] reads blocks until the end of the tokens or a stop token. The first block may omit the
/// `<|start|>assistant` that the prompt supplies, in which case it starts with ` to={recipient}`. Each block becomes
/// one part of the message, in order. Blocks to `self` become reasoning, blocks to `commentary` become commentary,
/// blocks to `user` become text, and blocks to other recipients become tool calls whose function names and arguments
/// come from their `<atem:invoke>` markup, even if the header names another function. The template parses arguments
/// as JSON when possible and keeps other values as strings. For example, an argument written as `true` parses as a
/// boolean even if the caller supplied a string. The parser decodes XML entities in tool and parameter names, rejects
/// duplicate parameters, and preserves the template's escaping (e.g., `< |`).
#[derive(Clone, Debug)]
pub struct MuseRenderer<T: Tokenizer> {
    /// Tokenizer of the model.
    tokenizer: T,

    /// Chat template of the checkpoint.
    template: MuseTemplate,

    /// Optional current date that the system block states, where [`None`] omits it.
    current_date: Option<String>,

    /// Whether the system block names deferred functions without giving their descriptions.
    deferred_tool_names_only: bool,

    /// Identifiers of the special tokens of the format.
    special_tokens: MuseSpecialTokens,

    /// End of text and end of turn, in generation configuration order.
    stop_tokens: [TokenId; 2],
}

impl<T: Tokenizer> MuseRenderer<T> {
    /// Creates a [`MuseRenderer`] for `template` with the given `tokenizer` and no current date.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MissingSpecialToken`] if a token of the format is missing or is an ordinary token
    /// of `tokenizer`.
    pub fn new(tokenizer: T, template: MuseTemplate) -> Result<Self, RendererError> {
        let special_tokens = MuseSpecialTokens {
            begin_of_text: require_special_token(&tokenizer, "<|begin_of_text|>")?,
            end_of_text: require_special_token(&tokenizer, "<|end_of_text|>")?,
            start: require_special_token(&tokenizer, "<|start|>")?,
            message: require_special_token(&tokenizer, "<|message|>")?,
            end_of_message: require_special_token(&tokenizer, "<|eom|>")?,
            end_of_turn: require_special_token(&tokenizer, "<|eot|>")?,
            image_start: require_special_token(&tokenizer, "<|image_start|>")?,
            image_end: require_special_token(&tokenizer, "<|image_end|>")?,
            image_placeholder: require_special_token(&tokenizer, "<|patch|>")?,
        };
        let stop_tokens = [special_tokens.end_of_text, special_tokens.end_of_turn];
        Ok(Self {
            tokenizer,
            template,
            current_date: None,
            deferred_tool_names_only: false,
            special_tokens,
            stop_tokens,
        })
    }

    /// Returns this renderer with the current date `current_date` (e.g., `2026-12-19`), which the system block states
    /// after the knowledge cutoff. The chat template of the release uses the date of the system clock when its caller
    /// supplies none, so set the date to reproduce its output. Without a date, or with an empty one, the system block
    /// omits it like the template does for a `current_date` of `None`.
    #[inline]
    pub fn with_current_date(mut self, current_date: impl Into<String>) -> Self {
        let current_date = current_date.into();
        self.current_date = (!current_date.is_empty()).then_some(current_date);
        self
    }

    /// Selects the template's `tool_name_only` mode when `enabled` is true. The system block then names deferred
    /// members of a deferred namespace and omits the descriptions of deferred functions and namespaces. The default
    /// `tool_name_and_description` mode preserves their descriptions but hides deferred members of deferred namespaces.
    #[inline]
    pub fn with_deferred_tool_names_only(mut self, enabled: bool) -> Self {
        self.deferred_tool_names_only = enabled;
        self
    }

    /// Returns the tokenizer of this renderer.
    #[inline]
    pub fn tokenizer(&self) -> &T {
        &self.tokenizer
    }

    /// Returns the chat template of this renderer.
    #[inline]
    pub fn template(&self) -> MuseTemplate {
        self.template
    }

    /// Returns the date included in the system block, or [`None`] if the renderer omits the date.
    #[inline]
    pub fn current_date(&self) -> Option<&str> {
        self.current_date.as_deref()
    }

    /// Returns whether the template uses [name-only mode](Self::with_deferred_tool_names_only) for deferred tools.
    pub fn deferred_tool_names_only(&self) -> bool {
        self.deferred_tool_names_only
    }

    /// Appends the blocks of `conversation` to `rendering`, followed by the generation prompt `<|start|>assistant` if
    /// `prompt` is `true` and no block is open. A prompt cannot follow sampled tokens that end the conversation or that
    /// end inside a block.
    fn render_turns(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        conversation: &Conversation,
        prompt: bool,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        let strength = match conversation.reasoning_effort() {
            None => "512",
            Some(ReasoningEffort::Named(name)) => match name.as_str() {
                "low" => "8",
                "medium" => "32",
                "high" => "256",
                "" | "xhigh" => "512",
                _ => {
                    return Err(RendererError::InvalidConversation {
                        message: format!(
                            "unknown reasoning effort `{name}`, expected `low`, `medium`, `high`, or `xhigh`"
                        ),
                    });
                }
            },
            Some(ReasoningEffort::Value(value)) => {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the Muse Glimmer 1.5 renderer accepts only named reasoning efforts but got `{value}`"
                    ),
                });
            }
        };

        let messages = conversation.messages();
        conversation.validate()?;

        rendering.push_tokens(&[special_tokens.begin_of_text])?;

        // A leading system or developer message joins the system block.
        let system = messages.first().filter(|message| matches!(message.role(), Role::System | Role::Developer));
        self.render_system_block(rendering, system, conversation.tools(), strength)?;

        // The model samples the opener of an assistant message only when the previous message ended with `<|eom|>`.
        let mut continuing = false;

        // Sampled tokens can end the conversation or stop inside a block. Nothing can follow the former, and neither a
        // prompt nor other sampled tokens can follow the latter directly.
        let mut ended = false;
        let mut unfinished = false;

        // Resolve unnamed results only when needed. The last matching call wins, even if it follows the result.
        let tool_names = LazyCell::new(|| {
            let mut names = HashMap::new();
            for (index, message) in messages.iter().enumerate() {
                for call in message.tool_calls() {
                    if let Some(id) = call.id() {
                        names.insert(id, (call.name(), index));
                    }
                }
            }
            names
        });

        for (index, message) in messages.iter().enumerate().skip(usize::from(system.is_some())) {
            if ended {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the `{}` message at index {} follows sampled tokens that end the conversation \
                         with `<|end_of_text|>`",
                        index,
                        message.role(),
                    ),
                });
            }

            // The model samples a response only where a prompt can end, which excludes the inside of a block.
            if unfinished && message.is_response() {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the response in the `assistant` message at index {index} follows sampled tokens that end \
                         inside a block",
                    ),
                });
            }

            if !continuing || message.role() != Role::Assistant {
                rendering.begin_turn();
            }

            rendering.add_message(index);
            unfinished = false;
            continuing = match message.role() {
                Role::System => {
                    self.render_block(rendering, "system", message, index)?;
                    false
                }
                Role::Developer => {
                    self.render_block(rendering, "developer", message, index)?;
                    false
                }
                Role::User => {
                    self.render_block(rendering, "user", message, index)?;
                    false
                }
                Role::Tool => {
                    for (part, result) in message.tool_results().enumerate() {
                        let (name, source) = match (result.name(), result.call_id()) {
                            (Some(name), _) if !name.is_empty() => (name, index),
                            (_, Some(id)) => tool_names.get(id).copied().unwrap_or((id, index)),
                            (_, None) => ("", index),
                        };

                        if name.is_empty() {
                            return Err(RendererError::InvalidConversation {
                                message: format!(
                                    "a tool result in the message at index {index} has no name and no call identifier \
                                    that gives one",
                                ),
                            });
                        }

                        rendering.begin_region(Region::Part { message: index, part });
                        self.render_tool_result(rendering, name, source, result, index)?;
                        rendering.end_region();
                    }

                    false
                }
                Role::Assistant => match message.response_tokens() {
                    Some(response_tokens) => {
                        self.render_generation_prompt(rendering)?;

                        let stop_token = rendering.push_response_tokens(
                            response_tokens,
                            &self.stop_tokens,
                            index,
                            message.is_complete(),
                        )?;
                        let ends_with_message =
                            response_tokens.sampled_tokens().last() == Some(&special_tokens.end_of_message);

                        ended = stop_token == Some(special_tokens.end_of_text);
                        unfinished = stop_token.is_none() && !ends_with_message;

                        // A response that sampling left inside a block gets its end as context before a later message.
                        if unfinished && index + 1 < messages.len() {
                            rendering.push_tokens(&[special_tokens.end_of_turn])?;
                        }

                        ends_with_message
                    }
                    None => {
                        // The prompt for a response ends the turn of the message before it.
                        let followed_by_assistant = messages
                            .get(index + 1)
                            .is_some_and(|next| next.role() == Role::Assistant && !next.is_response());
                        self.render_assistant_message(rendering, message, index, continuing, followed_by_assistant)?
                    }
                },
            };
        }

        // The model continues sampled tokens or an open part right where they end.
        let is_open = messages.last().is_some_and(|last| {
            !last.is_complete() && (last.response_tokens().is_some() || last.open_part().is_some())
        });
        if prompt && !is_open {
            if ended {
                return Err(RendererError::InvalidConversation {
                    message: "a prompt cannot follow sampled tokens that end the conversation".to_string(),
                });
            }

            if unfinished {
                return Err(RendererError::InvalidConversation {
                    message: "a prompt cannot follow sampled tokens that end inside a block".to_string(),
                });
            }

            if !continuing {
                rendering.begin_turn();
            }

            rendering.begin_region(Region::GenerationPrefix);
            self.render_generation_prompt(rendering)?;
            rendering.end_region();
        }

        Ok(())
    }

    /// Appends the first block of the conversation to `rendering`, whose paragraphs are encoded together.
    ///
    /// # Parameters
    ///
    ///   - `rendering`: Conversation under construction.
    ///   - `system`: System or developer message at the start of the conversation, if there is one.
    ///   - `tools`: Tools that the block defines.
    ///   - `strength`: Reasoning strength, which the block states unless `system` does.
    fn render_system_block(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        system: Option<&Message>,
        tools: &[ToolDeclaration],
        strength: &str,
    ) -> Result<(), RendererError> {
        let mut instructions = String::new();
        let mut instruction_ends = Vec::new();
        if let Some(system) = system {
            for part in system.content() {
                let ContentPart::Text(value) = part else {
                    return Err(unsupported_media(system.role(), part));
                };

                // The template renames the phrase in the joined text, so its first bytes can be in earlier parts.
                let start = (instructions.len() + 1).saturating_sub("reasoning effort".len());
                let start = instructions.floor_char_boundary(start);
                instructions.push_str(&escape(value));
                let renamed = instructions
                    .split_off(start)
                    .replace("Reasoning effort", "Reasoning strength")
                    .replace("Reasoning Effort", "Reasoning Strength")
                    .replace("reasoning effort", "reasoning strength")
                    .replace("REASONING EFFORT", "REASONING STRENGTH");
                instructions.push_str(&renamed);
                instruction_ends.push(instructions.len());
            }
        }

        rendering.begin_turn();
        rendering.push_tokens(&[self.special_tokens.start])?;
        rendering.push_text("system", None);
        rendering.push_tokens(&[self.special_tokens.message])?;

        rendering.push_text(IDENTITY, None);
        rendering.push_text(&format!("\n\nKnowledge cutoff: {KNOWLEDGE_CUTOFF}."), None);
        if let Some(current_date) = self.current_date() {
            rendering.push_text("\n\n", None);
            rendering.begin_region(Region::Setting);
            rendering.push_text(&format!("Current date: {current_date}."), None);
            rendering.end_region();
        }

        if system.is_some() {
            rendering.add_message(0);
        }
        if !instructions.is_empty() {
            rendering.push_text("\n\n", None);
            let mut start = 0;
            for (part, end) in instruction_ends.into_iter().enumerate() {
                rendering.push_part(&instructions[start..end], 0, part);
                start = end;
            }
        }

        let mut recipients = if tools.is_empty() {
            Vec::new()
        } else {
            rendering.push_text("\n\n", None);
            let recipients = self.render_tools(rendering, tools)?;
            rendering.push_text(TOOL_DEFINITIONS_SUFFIX, None);
            recipients
        };

        if !instructions.to_lowercase().contains("reasoning strength:") {
            rendering.push_text("\n\n", None);
            rendering.begin_region(Region::Setting);
            rendering.push_text(&format!("Reasoning strength: {strength}."), None);
            rendering.end_region();
        }

        rendering.push_text(
            "\n\nUse the appropriate recipient for each message:\n\n\
             - \"self\": private reasoning and tool planning.\n\
             - \"commentary\": user-visible intermediate updates while the assistant will continue working, \
             including messages sent to the user before or between tool calls.\n",
            None,
        );
        if !tools.is_empty() {
            rendering.push_text("- \"tool\" or \"[tool name]\": the name of the tool to call.\n", None);
        }
        rendering.push_text(
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification question \
             that waits for the user's reply; do not use for pre-tool updates or partial responses.\n",
            None,
        );

        // The template sorts the unescaped names by Unicode code point before escaping them for the header.
        recipients.sort_unstable();
        recipients.dedup();
        rendering.push_text("\n# Valid recipients: \"self\", \"commentary\"", None);
        for recipient in recipients {
            rendering.push_text(", \"", None);
            rendering.push_text(&escape_header(&recipient), None);
            rendering.push_text("\"", None);
        }

        rendering.push_text(", \"user\".", None);
        rendering.push_tokens(&[self.special_tokens.end_of_turn])
    }

    /// Writes metadata first, then schemas in declaration order. The shared metadata entry for standalone tools
    /// belongs to the template. A namespace's entry and all its member schemas belong to the same declaration.
    /// Returns a wildcard per namespace and an example of a standalone function for the list of valid recipients.
    fn render_tools(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        tools: &[ToolDeclaration],
    ) -> Result<Vec<String>, RendererError> {
        let mut recipients = Vec::new();
        let mut json = String::new();
        let names_only = self.deferred_tool_names_only;

        rendering.push_text(TOOL_DEFINITIONS_PREFIX, None);
        let mut standalone = false;
        let mut names = None;
        for (index, declaration) in tools.iter().enumerate() {
            match declaration {
                ToolDeclaration::Function(tool) => {
                    if !standalone {
                        recipients.push(format!("[func_name] (e.g., {})", tool.name()));
                        rendering.push_text("\n{\"name\": \"\", \"description\": \"\"}", None);
                        standalone = true;
                    }
                }
                ToolDeclaration::Namespace(namespace) => {
                    names.get_or_insert_with(HashSet::new);
                    recipients.push(format!("{}.*", namespace.name()));

                    // Deferred namespaces advertise the lookup mechanism even when every member is hidden.
                    json.clear();
                    json.push_str(r#"{"name": "#);
                    write_string(&escape(namespace.name()), &mut json);
                    json.push_str(r#", "description": "#);
                    let description = escape(namespace.description());
                    if namespace.defer_loading() {
                        let description = match (names_only, description.is_empty()) {
                            (true, _) => "[deferred: use tool_search to load descriptions and schemas]".to_string(),
                            (false, true) => "[deferred: use tool_search to discover functions]".to_string(),
                            (false, false) => {
                                format!("{description} [deferred: use tool_search to discover functions]")
                            }
                        };
                        write_string(&description, &mut json);
                        json.push_str(r#", "has_deferred_functions": true"#);
                    } else {
                        write_string(&description, &mut json);
                    }
                    json.push('}');

                    rendering.push_text("\n", None);
                    rendering.begin_region(Region::ToolDeclaration { tool: index });
                    rendering.push_text(&json, None);
                    rendering.end_region();
                }
            }
        }

        rendering.push_text("\n// Function schemas", None);
        for (index, declaration) in tools.iter().enumerate() {
            let (namespace, functions) = match declaration {
                ToolDeclaration::Function(tool) => (None, from_ref(tool)),
                ToolDeclaration::Namespace(namespace) => (Some(namespace), namespace.tools()),
            };
            let deferred_namespace = namespace.is_some_and(ToolNamespace::defer_loading);

            // If every member opts out, the template still defers the entire namespace. An explicit false takes effect
            // only when at least one member inherits deferral or explicitly requests it.
            let has_deferred_member =
                deferred_namespace && functions.iter().any(|tool| tool.defer_loading() != Some(false));
            for tool in functions {
                let name = match namespace {
                    Some(namespace) => Cow::Owned(format!("{}.{}", namespace.name(), tool.name())),
                    None => Cow::Borrowed(tool.name()),
                };
                validate_tool_name(&name)?;

                if tool.r#type() == "namespace" {
                    return Err(RendererError::InvalidConversation {
                        message: format!(
                            "tool `{name}` has the type `namespace`, whose member functions a `Tool` cannot declare",
                        ),
                    });
                }

                // A qualified name can collide with a standalone name or with another dotted declaration.
                if let Some(names) = &mut names
                    && !names.insert(escape_header(&name).into_owned())
                {
                    return Err(RendererError::InvalidConversation {
                        message: format!("the Muse Glimmer 1.5 recipient `{name}` names more than one function"),
                    });
                }

                let deferred = if deferred_namespace {
                    !has_deferred_member || tool.defer_loading() != Some(false)
                } else {
                    tool.defer_loading().unwrap_or(false)
                };
                if deferred_namespace && deferred && !names_only {
                    continue;
                }

                json.clear();
                json.push_str(r#"{"name": "#);
                write_string(&escape(&name), &mut json);
                json.push_str(r#", "description": "#);
                if deferred {
                    // The space before the annotation is present even for an empty description in the default mode.
                    let mut description =
                        if names_only { String::new() } else { format!("{} ", escape(tool.description())) };
                    description.push_str("[deferred: use tool_search to load full schema]");
                    write_string(&description, &mut json);
                    json.push_str(r#", "defer_loading": true"#);
                } else {
                    write_string(&escape(tool.description()), &mut json);
                    json.push_str(r#", "parameters": "#);

                    // The template supplies a schema for empty parameters and closes object schemas by default.
                    let parameters = tool.parameters();
                    if parameters.is_truthy() {
                        let mut schema = parameters.to_json(JsonFormat::Spaced)?;
                        if matches!(parameters, JsonValue::Object(_))
                            && parameters.get("additionalProperties").is_none()
                        {
                            schema.pop();
                            schema.push_str(", \"additionalProperties\": false}");
                        }
                        json.push_str(&escape(&schema));
                    } else {
                        json.push_str(EMPTY_PARAMETERS);
                    }
                }
                json.push('}');

                rendering.push_text("\n", None);
                rendering.begin_region(Region::ToolDeclaration { tool: index });
                rendering.push_text(&json, None);
                rendering.end_region();
            }
        }

        rendering.push_text("\n\n", None);
        Ok(recipients)
    }

    /// Appends the generation prompt `<|start|>assistant` to `rendering`. The model samples the text after it, so it is
    /// encoded alone.
    fn render_generation_prompt(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
    ) -> Result<(), RendererError> {
        rendering.push_tokens(&[self.special_tokens.start])?;
        rendering.push_text("assistant", None);
        rendering.end_fragment()
    }

    /// Appends the block `<|start|>{header}<|message|>{content}<|eot|>` with the content of `message`, whose index is
    /// `index`, to `rendering`.
    fn render_block(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        header: &str,
        message: &Message,
        index: usize,
    ) -> Result<(), RendererError> {
        rendering.push_tokens(&[self.special_tokens.start])?;
        rendering.push_text(header, None);
        rendering.push_tokens(&[self.special_tokens.message])?;
        for (part, content) in message.content().enumerate() {
            rendering.begin_region(Region::Part { message: index, part });
            self.render_content(rendering, message.role(), content, index)?;
            rendering.end_region();
        }
        rendering.push_tokens(&[self.special_tokens.end_of_turn])
    }

    /// Appends the block of `result` to `rendering`.
    ///
    /// # Parameters
    ///
    ///   - `rendering`: Conversation under construction.
    ///   - `name`: Name of the function that returned the result.
    ///   - `source`: Index of the message that supplied `name`.
    ///   - `result`: Result of the call.
    ///   - `index`: Index of the message that contains `result`.
    fn render_tool_result(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        name: &str,
        source: usize,
        result: &ToolResult,
        index: usize,
    ) -> Result<(), RendererError> {
        rendering.push_tokens(&[self.special_tokens.start])?;
        rendering.push_text("tool ", None);
        rendering.push_text(&escape_header(name), Some(source));
        rendering.push_tokens(&[self.special_tokens.message])?;
        rendering.push_text("<tool_output name=\"", None);
        rendering.push_text(&escape_attribute(name), Some(source));
        rendering.push_text("\">\n", None);
        for content in result.require_content("Muse Glimmer 1.5")? {
            self.render_content(rendering, Role::Tool, content, index)?;
        }
        rendering.push_text("\n</tool_output>", None);
        rendering.push_tokens(&[self.special_tokens.end_of_turn])
    }

    /// Appends `content`, which is in the message with the role `role` and the index `index`, to `rendering`.
    /// Adjacent text is encoded together so that merges can cross the boundaries of content parts.
    fn render_content(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        role: Role,
        content: &ContentPart,
        index: usize,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        match content {
            ContentPart::Text(text) => {
                rendering.push_text(&escape(text), Some(index));
                Ok(())
            }
            ContentPart::Image { token_count } if matches!(role, Role::User | Role::Tool) => {
                rendering.push_tokens(&[special_tokens.image_start])?;
                rendering.push_media(MediaKind::Image, special_tokens.image_placeholder, *token_count, index)?;
                rendering.push_tokens(&[special_tokens.image_end])
            }
            ContentPart::Image { .. }
            | ContentPart::ImageGrid { .. }
            | ContentPart::Audio { .. }
            | ContentPart::Video { .. } => Err(unsupported_media(role, content)),
        }
    }

    /// Appends the blocks of the assistant `message` to `rendering` and returns whether they end with `<|eom|>`,
    /// after which the model samples the opener of the next assistant message.
    ///
    /// # Parameters
    ///
    ///   - `rendering`: Conversation under construction.
    ///   - `message`: Assistant message.
    ///   - `index`: Index of `message`.
    ///   - `continuing`: Whether the previous message ended with `<|eom|>`, which makes the opener of this message
    ///     supervised if the message is complete. The prompt supplies the opener of an incomplete message.
    ///   - `followed_by_assistant`: Whether a complete assistant message without sampled tokens follows this one,
    ///     in which case its last tool call ends with `<|eom|>` instead of `<|eot|>`.
    fn render_assistant_message(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        message: &Message,
        index: usize,
        continuing: bool,
        followed_by_assistant: bool,
    ) -> Result<bool, RendererError> {
        let special_tokens = &self.special_tokens;
        let parts = message
            .parts()
            .iter()
            .enumerate()
            .filter(|(part_index, part)| {
                let is_empty = match part {
                    MessagePart::Content(ContentPart::Text(text)) => text.is_empty(),
                    MessagePart::Commentary(text) | MessagePart::Reasoning(text) => text.is_empty(),
                    MessagePart::Content(_) | MessagePart::ToolCall(_) | MessagePart::ToolResult(_) => false,
                };
                !is_empty || message.open_part() == Some(*part_index)
            })
            .collect::<Vec<_>>();

        rendering.set_supervised(continuing && message.is_complete())?;
        if parts.is_empty() {
            self.render_assistant_header(rendering, "user", None)?;
            rendering.push_tokens(&[special_tokens.end_of_turn])?;
            rendering.set_supervised(false)?;
            return Ok(false);
        }

        // Each block holds adjacent content parts or a single other part.
        let mut ends_with_message = false;
        let mut blocks = parts
            .chunk_by(|(_, left), (_, right)| {
                matches!((left, right), (MessagePart::Content(_), MessagePart::Content(_)))
            })
            .peekable();
        while let Some(block) = blocks.next() {
            let (part_index, part) = block[0];
            let is_last = blocks.peek().is_none();
            let ends_turn = is_last
                && match part {
                    MessagePart::Content(_) => true,
                    MessagePart::ToolCall(_) => message.is_complete() && !followed_by_assistant,
                    MessagePart::Commentary(_) | MessagePart::Reasoning(_) | MessagePart::ToolResult(_) => false,
                };

            let block_end = if is_last && message.open_part().is_some() {
                [].as_slice()
            } else if ends_turn {
                from_ref(&special_tokens.end_of_turn)
            } else {
                from_ref(&special_tokens.end_of_message)
            };

            ends_with_message = !ends_turn;

            // The region of content excludes the header, which adjacent content parts share.
            if let MessagePart::Content(_) = part {
                self.render_assistant_header(rendering, if is_last { "user" } else { "commentary" }, None)?;
                for (part_index, content) in block {
                    let MessagePart::Content(content) = content else { unreachable!() };
                    rendering.begin_region(Region::Part { message: index, part: *part_index });
                    self.render_content(rendering, Role::Assistant, content, index)?;
                    rendering.end_region();
                }
                rendering.push_tokens(block_end)?;
                continue;
            }

            rendering.begin_region(Region::Part { message: index, part: part_index });
            match part {
                MessagePart::Commentary(text) => {
                    self.render_assistant_header(rendering, "commentary", None)?;
                    rendering.push_text(&escape(text), Some(index));
                }
                MessagePart::Reasoning(text) => {
                    self.render_assistant_header(rendering, "self", None)?;
                    rendering.push_text(&escape(text), Some(index));
                }
                MessagePart::ToolCall(tool_call) => self.render_tool_call(rendering, tool_call, index)?,
                MessagePart::Content(_) | MessagePart::ToolResult(_) => unreachable!(),
            }
            rendering.push_tokens(block_end)?;
            rendering.end_region();
        }

        rendering.set_supervised(false)?;
        Ok(ends_with_message)
    }

    /// Appends the block of `tool_call`, which is in message `index`, without its end token to `rendering`.
    fn render_tool_call(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        tool_call: &ToolCall,
        index: usize,
    ) -> Result<(), RendererError> {
        validate_tool_name(tool_call.name())?;

        // `ToolCall::new` validates that the arguments form an object.
        let JsonValue::Object(arguments) = tool_call.arguments() else { unreachable!() };
        let mut markup = String::new();
        for (key, value) in arguments {
            let value = if let JsonValue::String(text) = value {
                Cow::Borrowed(text.as_str())
            } else {
                Cow::Owned(value.to_json(JsonFormat::Spaced)?)
            };

            // The release has no escape for this delimiter, even in strings inside JSON values.
            if value.contains("</atem:parameter>") {
                return Err(RendererError::InvalidConversation {
                    message: format!("the value of tool argument `{key}` contains the closing tag `</atem:parameter>`"),
                });
            }

            writeln!(markup, "<atem:parameter name=\"{}\">{}</atem:parameter>", escape_attribute(key), escape(&value))
                .unwrap();
        }

        self.render_assistant_header(rendering, &escape_header(tool_call.name()), Some(index))?;
        rendering.push_text("<atem:function_calls>\n<atem:invoke name=\"", None);
        rendering.push_text(&escape_attribute(tool_call.name()), Some(index));
        rendering.push_text("\">\n", None);
        rendering.push_text(&markup, Some(index));
        rendering.push_text("</atem:invoke>\n</atem:function_calls>", None);
        Ok(())
    }

    /// Appends the start `<|start|>assistant to={recipient}<|message|>` of an assistant block to `rendering`. Every
    /// token after `<|start|>assistant` is supervised, and the opener keeps the current supervision. `source` is the
    /// index of the message that supplied `recipient`, or [`None`] if the format defines it.
    fn render_assistant_header(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        recipient: &str,
        source: Option<usize>,
    ) -> Result<(), RendererError> {
        self.render_generation_prompt(rendering)?;
        rendering.set_supervised(true)?;
        rendering.push_text(" to=", None);
        rendering.push_text(recipient, source);
        rendering.push_tokens(&[self.special_tokens.message])
    }
}

impl<T: Tokenizer> Renderer for MuseRenderer<T> {
    impl_render_methods!();

    #[inline]
    fn stop_tokens(&self) -> &[TokenId] {
        &self.stop_tokens
    }

    #[inline]
    fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
        let continued_tokens = prompt.continued_tokens(self.stop_tokens());
        ResponseParser::new(&self.tokenizer, MuseResponseFormat::default(), continued_tokens)
    }
}

/// [`ResponseFormat`] of Muse Glimmer 1.5, which starts after the `<|start|>assistant` that ends a prompt.
///
/// Each part of a response is a block `<|start|>assistant to={recipient}<|message|>{body}<|eom|>`, where the first
/// block can lack the `<|start|>assistant` from the prompt and the last one can end with `<|eot|>`. The recipient
/// determines the kind of the part. Each parameter produces a [`ValueDelta::Literal`] at its closing tag. The
/// [`MessageBuilder`](crate::MessageBuilder) parses it as JSON if possible and otherwise keeps the exact text.
/// The invocation determines the function name, which can differ from the recipient. The parser publishes that
/// name after the arguments, once it has validated the entire block.
#[derive(Clone, Debug, Default)]
pub struct MuseResponseFormat {
    /// Part of the block that comes next.
    state: MuseResponseState,
}

impl MuseResponseFormat {
    /// Ends the open block, if any, at the marker in `range`, which is empty if the block has no end marker.
    fn end_block(&mut self, range: Range<usize>, writer: &mut ResponseWriter) -> Result<(), RendererError> {
        match &mut self.state {
            MuseResponseState::Start | MuseResponseState::End => {}
            MuseResponseState::Header { start, .. } => {
                return Err(RendererError::MalformedResponse {
                    message: format!("the block at position {start} ends before `<|message|>`"),
                });
            }
            MuseResponseState::Body if writer.open_part() == Some(ResponsePartKind::Text) => {
                // The region of content excludes the end marker, like the region of a rendered content part.
                writer.end_part(range.start)
            }
            MuseResponseState::Body => writer.end_part(range.end),
            MuseResponseState::Call(call) => call.finish(range.end, writer)?,
        }
        Ok(())
    }
}

impl ResponseFormat for MuseResponseFormat {
    #[inline]
    fn markers(&self) -> &[&str] {
        &["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"]
    }

    fn process(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        writer: &mut ResponseWriter,
    ) -> Result<(), RendererError> {
        match (&mut self.state, piece) {
            (_, ResponsePiece::Marker("<|eot|>")) => {
                self.end_block(range, writer)?;
                writer.end_response();
            }
            (_, ResponsePiece::Marker("<|end_of_text|>")) => {
                self.finish(range.start, writer)?;
                writer.end_response();
            }
            (MuseResponseState::Start | MuseResponseState::End, ResponsePiece::Marker("<|start|>")) => {
                self.state =
                    MuseResponseState::Header { start: range.start, prefix: "assistant to=", text: String::new() };
            }
            (MuseResponseState::Start, ResponsePiece::Text(_)) => {
                self.state = MuseResponseState::Header { start: range.start, prefix: " to=", text: String::new() };
                return self.process(piece, range, writer);
            }
            (
                MuseResponseState::Header { start, prefix, text },
                ResponsePiece::Text(_) | ResponsePiece::Marker("<|message|>"),
            ) => {
                if let ResponsePiece::Text(next) = piece {
                    text.push_str(next);
                }

                // A partial prefix can still match until the message marker closes the header.
                let recipient = text.strip_prefix(*prefix);
                let partial = matches!(piece, ResponsePiece::Text(_));
                if partial && (recipient.is_some() || prefix.starts_with(text.as_str())) {
                    return Ok(());
                }

                let (kind, start) = match recipient {
                    Some("self") => (ResponsePartKind::Reasoning, *start),
                    Some("commentary") => (ResponsePartKind::Commentary, *start),
                    Some("user") => {
                        // The region of content excludes the header, like the region of a rendered content part.
                        (ResponsePartKind::Text, range.end)
                    }
                    Some(_) => (ResponsePartKind::ToolCall, *start),
                    None => {
                        return Err(RendererError::MalformedResponse {
                            message: format!(
                                "expected the header `{prefix}{{recipient}}` in the block at position {start}",
                            ),
                        });
                    }
                };

                writer.start_part(kind, start);

                self.state = if kind == ResponsePartKind::ToolCall {
                    MuseResponseState::Call(MuseToolCall::new(writer.bytes().end))
                } else {
                    MuseResponseState::Body
                };
            }
            (MuseResponseState::Body, ResponsePiece::Text(text)) => writer.push_text(text),
            (MuseResponseState::Call(call), ResponsePiece::Text(text)) => call.process(text, writer),
            (MuseResponseState::Body | MuseResponseState::Call(_), ResponsePiece::Marker("<|eom|>")) => {
                self.end_block(range, writer)?;
                self.state = MuseResponseState::End;
            }
            (MuseResponseState::End, ResponsePiece::Text(_)) => {
                return Err(RendererError::MalformedResponse {
                    message: format!("expected `<|start|>` at position {}", range.start),
                });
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
        self.end_block(position..position, writer)
    }
}

/// Identifiers of the special tokens of the Muse Glimmer 1.5 format.
#[derive(Copy, Clone, Debug)]
struct MuseSpecialTokens {
    /// Start of the conversation, `<|begin_of_text|>`.
    begin_of_text: TokenId,

    /// End of text, `<|end_of_text|>`, which stops sampling.
    end_of_text: TokenId,

    /// Start of every block, `<|start|>`.
    start: TokenId,

    /// Separator between the header and the body of a block, `<|message|>`.
    message: TokenId,

    /// End of an assistant block after which the assistant continues, `<|eom|>`.
    end_of_message: TokenId,

    /// End of a block that ends a turn, `<|eot|>`, which stops sampling.
    end_of_turn: TokenId,

    /// Start of an image, `<|image_start|>`.
    image_start: TokenId,

    /// End of an image, `<|image_end|>`.
    image_end: TokenId,

    /// Image placeholder token, `<|patch|>`.
    image_placeholder: TokenId,
}

/// State of a [`MuseResponseFormat`].
#[derive(Clone, Debug, Default)]
enum MuseResponseState {
    /// Start of the response, where the header can continue the `<|start|>assistant` of the prompt.
    #[default]
    Start,

    /// Header of a block before `<|message|>`.
    Header {
        /// Position at which the block starts.
        start: usize,

        /// Text that must precede the recipient.
        prefix: &'static str,

        /// Text of the header so far.
        text: String,
    },

    /// Body of a text, reasoning or commentary block.
    Body,

    /// Tool call in the body of an invocation block.
    Call(MuseToolCall),

    /// After the `<|eom|>` of a block.
    End,
}

/// One `<atem:function_calls>` block. Its tags are ordinary text even on the token path.
#[derive(Clone, Debug, Default)]
struct MuseToolCall {
    /// First byte after `<|message|>`, including any whitespace before the opening tag.
    start: usize,

    /// Next element of the markup.
    state: MuseToolCallState,

    /// Scanner for tags and quotes that can span several decoded pieces.
    scanner: MarkerScanner,

    /// Attribute or parameter value before its closing delimiter.
    field: String,

    /// Function name and the bytes that spell it, held until the block closes.
    name: Option<(String, Range<usize>)>,

    /// Decoded names of the parameters already seen in this call.
    keys: HashSet<String>,
}

impl MuseToolCall {
    /// Starts the invocation payload at decoded byte `start`, immediately after `<|message|>`.
    fn new(start: usize) -> Self {
        Self { start, ..Self::default() }
    }

    /// Emits parameter names at their closing quotes and values at their closing tags. Even valid JSON can become plain
    /// text if more characters follow. Invalid markup is reported only when the block ends.
    fn process(&mut self, text: &str, writer: &mut ResponseWriter) {
        if self.state == MuseToolCallState::Invalid
            || (self.state == MuseToolCallState::Name && writer.is_partial_marker())
        {
            return;
        }

        self.scanner.push(text);
        loop {
            let markers: &[&str] = match self.state {
                MuseToolCallState::Opening => &["<atem:function_calls>"],
                MuseToolCallState::Invoke => &["<atem:invoke name=\""],
                MuseToolCallState::Name | MuseToolCallState::Key => &["\""],
                MuseToolCallState::AfterName | MuseToolCallState::AfterKey => &[">"],
                MuseToolCallState::Parameter => &["<atem:parameter name=\"", "</atem:invoke>"],
                MuseToolCallState::Value => &["</atem:parameter>"],
                MuseToolCallState::Closing => &["</atem:function_calls>"],
                MuseToolCallState::Complete => &[],
                MuseToolCallState::Invalid => return,
            };

            // A tag can start in an earlier piece. Count back from the end of the current one.
            let position = writer.bytes().end - self.scanner.rest().len();
            let Some(piece) = self.scanner.next(markers) else { return };
            self.state = match (self.state, piece) {
                (
                    MuseToolCallState::Opening
                    | MuseToolCallState::Invoke
                    | MuseToolCallState::Parameter
                    | MuseToolCallState::Closing
                    | MuseToolCallState::Complete,
                    ResponsePiece::Text(text),
                ) if text.trim().is_empty() => self.state,
                (MuseToolCallState::Opening, ResponsePiece::Marker(_)) => MuseToolCallState::Invoke,
                (MuseToolCallState::Invoke, ResponsePiece::Marker(_)) => MuseToolCallState::Name,
                (
                    MuseToolCallState::Name | MuseToolCallState::Key | MuseToolCallState::Value,
                    ResponsePiece::Text(text),
                ) => {
                    self.field.push_str(text);
                    self.state
                }
                (MuseToolCallState::Name | MuseToolCallState::Key, ResponsePiece::Marker(_)) => {
                    let bytes = position - self.field.len()..position;
                    let name = unescape_attribute(take(&mut self.field));
                    if self.state == MuseToolCallState::Name && validate_tool_name(&name).is_ok() {
                        self.name = Some((name, bytes));
                        MuseToolCallState::AfterName
                    } else if self.state == MuseToolCallState::Key && self.keys.insert(name.clone()) {
                        writer.push_tool_call_from(ToolCallDelta::Argument(name), bytes);
                        MuseToolCallState::AfterKey
                    } else {
                        MuseToolCallState::Invalid
                    }
                }
                (MuseToolCallState::AfterName, ResponsePiece::Marker(_)) => MuseToolCallState::Parameter,
                (MuseToolCallState::Parameter, ResponsePiece::Marker("</atem:invoke>")) => MuseToolCallState::Closing,
                (MuseToolCallState::Parameter, ResponsePiece::Marker(_)) => MuseToolCallState::Key,
                (MuseToolCallState::AfterKey, ResponsePiece::Marker(_)) => MuseToolCallState::Value,
                (MuseToolCallState::Value, ResponsePiece::Marker(_)) => {
                    let bytes = position - self.field.len()..position;
                    writer.push_tool_call_from(ToolCallDelta::Value(ValueDelta::Literal(take(&mut self.field))), bytes);
                    MuseToolCallState::Parameter
                }
                (MuseToolCallState::Closing, ResponsePiece::Marker(_)) => MuseToolCallState::Complete,
                _ => MuseToolCallState::Invalid,
            };
        }
    }

    /// Closes a complete call at `end`, including any end marker in the part but excluding it from the arguments.
    /// An interrupted invocation can still supply a full or partial function name if the markup is valid so far.
    fn finish(&mut self, end: usize, writer: &mut ResponseWriter) -> Result<(), RendererError> {
        if self.state == MuseToolCallState::Complete {
            let (name, bytes) = self.name.take().unwrap();
            writer.push_tool_call_from(ToolCallDelta::Name(name), bytes);
            writer.annotate_arguments(self.start..writer.bytes().start, ArgumentSyntax::Native);
            writer.end_part(end);
            return Ok(());
        }

        if writer.is_interrupted() && self.state != MuseToolCallState::Invalid {
            if let Some((name, bytes)) = self.name.take() {
                writer.interrupt_tool_call(name, bytes);
                return Ok(());
            }

            if self.state == MuseToolCallState::Name && !self.field.is_empty() {
                let name_end = writer.bytes().start;
                let bytes = name_end - self.field.len()..name_end;
                writer.interrupt_tool_call(unescape_attribute(take(&mut self.field)), bytes);
                return Ok(());
            }
        }

        Err(RendererError::MalformedResponse {
            message: format!(
                "the tool call block at position {} is not valid `<atem:function_calls>` markup",
                writer.part_start(),
            ),
        })
    }
}

/// Delimiter or field expected next in a [`MuseToolCall`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum MuseToolCallState {
    /// Waiting for `<atem:function_calls>` after any leading whitespace.
    #[default]
    Opening,

    /// Waiting for `<atem:invoke name="` inside the function call block.
    Invoke,

    /// Collecting the function name up to the closing quote. The parser holds the name until the block ends.
    Name,

    /// Waiting for `>` immediately after the closing quote of the function name.
    AfterName,

    /// Waiting for the next `<atem:parameter name="` or for `</atem:invoke>` if no more parameters follow.
    Parameter,

    /// Collecting the parameter name up to the closing quote, where the parser checks for duplicate names.
    Key,

    /// Waiting for `>` immediately after the closing quote of the parameter name.
    AfterKey,

    /// Collecting the literal parameter value up to `</atem:parameter>`, preserving whitespace.
    Value,

    /// Waiting for `</atem:function_calls>` after `</atem:invoke>`.
    Closing,

    /// The markup is complete. Only whitespace may follow before the block ends.
    Complete,

    /// The markup is invalid. The parser ignores further text and reports the error when the block ends.
    Invalid,
}

/// Returns the error for `content`, which is media that messages with the role `role` cannot have.
fn unsupported_media(role: Role, content: &ContentPart) -> RendererError {
    if matches!(content, ContentPart::ImageGrid { .. }) {
        return RendererError::InvalidConversation {
            message: "the Muse Glimmer 1.5 format has no image grids".to_string(),
        };
    }
    let message = if matches!(content, ContentPart::Image { .. }) {
        format!("images are unsupported in `{role}` messages")
    } else {
        "the Muse Glimmer 1.5 renderer accepts only text and images".to_string()
    };
    RendererError::InvalidConversation { message }
}

/// Rejects tool names that the template reserves for reasoning and visible assistant text.
fn validate_tool_name(name: &str) -> Result<(), RendererError> {
    if matches!(name, "self" | "commentary" | "user") {
        return Err(RendererError::InvalidConversation {
            message: format!("the Muse Glimmer 1.5 recipient `{name}` is reserved and cannot name a tool"),
        });
    }
    Ok(())
}

/// Escapes each text part before concatenation, as the template does for control strings and media placeholders.
fn escape(text: &str) -> Cow<'_, str> {
    if !text.contains('<') {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>"))
}

/// Escapes `text` for a block header, which also cannot contain line breaks.
fn escape_header(text: &str) -> Cow<'_, str> {
    let header = escape(text);
    if !header.contains(['\r', '\n']) {
        return header;
    }
    Cow::Owned(header.replace(['\r', '\n'], " "))
}

/// Escapes `text` for an attribute value of the `<tool_output>` and `<atem:...>` markup.
fn escape_attribute(text: &str) -> Cow<'_, str> {
    let header = escape_header(text);
    if !header.contains(['&', '"', '\'', '<', '>']) {
        return header;
    }
    Cow::Owned(
        header
            .replace('&', "&amp;")
            .replace('"', "&quot;")
            .replace('\'', "&#39;")
            .replace('<', "&lt;")
            .replace('>', "&gt;"),
    )
}

/// Reverts the XML entities of [`escape_attribute`] in `text`.
fn unescape_attribute(text: String) -> String {
    if !text.contains('&') {
        return text;
    }
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&#39;", "'")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use std::env::var;
    use std::path::Path;
    use std::time::Duration;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use sha2::{Digest, Sha256};

    use crate::renderers::conversations::{ResponseTokens, Tool, Turn};
    use crate::renderers::json::JsonError;
    use crate::renderers::responses::{ResponseDelta, ResponseEnd, ResponseTextParser, ToolCallArguments};
    use crate::renderers::tests::{
        CheckedRenderer, TestTokenizer, assert_continued, assert_labels, assert_origins, assert_parsed_regions,
        assert_response_regions, assert_resumed, assert_sampled_response, assert_streamed, object, rendered,
        supervised_tokens, tokens,
    };
    use crate::{
        Annotations, HuggingFaceTokenizer, SpecialTokenDecoding, SpecialTokenEncoding, StreamingProcessor,
        TokenizerError,
    };

    use super::*;

    /// Special tokens of the [`TestTokenizer`] of these tests, whose identifiers are 256 onward in this order.
    const SPECIAL_TOKENS: [&str; 9] = [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start|>",
        "<|message|>",
        "<|eom|>",
        "<|eot|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|patch|>",
    ];

    /// Start of every rendered conversation through the knowledge cutoff paragraph of the system block.
    const PREAMBLE: &str = indoc! { "
        <|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta \
        Superintelligence Labs

        Knowledge cutoff: 2026-02-28."
    };

    /// Valid recipients paragraph of conversations without tools, followed by the end of the system block.
    const RECIPIENTS: &str = indoc! { "
        Use the appropriate recipient for each message:

        - \"self\": private reasoning and tool planning.
        - \"commentary\": user-visible intermediate updates while the assistant will continue working, including \
        messages sent to the user before or between tool calls.
        - \"user\": messages that end the assistant turn, such as a completed response or clarification question that \
        waits for the user's reply; do not use for pre-tool updates or partial responses.

        # Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"
    };

    /// Tool result and the next generation prompt in the weather conversation.
    const WEATHER_RESULT: &str = indoc! { r#"
        <|start|>tool get_weather<|message|><tool_output name="get_weather">
        sunny
        </tool_output><|eot|><|start|>assistant"#
    };

    /// Text for [`tool_conversation`] from the Muse Glimmer 1.5 template with Jinja 3.1.6, split by supervision.
    const TOOL_SEGMENTS: &[(&str, bool)] = &[
        (
            indoc! { "
                <|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta \
                Superintelligence Labs

                Knowledge cutoff: 2026-02-28.

                Current date: 2026-12-19.

                Be brief.

                In this environment you have access to a set of tools you can use to answer the user's question.

                You can invoke a function by writing a \"<atem:function_calls>\" block like the following:
                <atem:function_calls>
                <atem:invoke name=\"$FUNCTION_NAME\">
                <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>
                ...
                </atem:invoke>
                </atem:function_calls>

                String and scalar parameters should be specified as is, while lists and objects should use JSON \
                format. Note that spaces for string values are not stripped. The output is not expected to be valid \
                XML and is parsed with regular expressions.
                Here are the functions available in JSONSchema format:
                // Tool metadata
                {\"name\": \"\", \"description\": \"\"}
                // Function schemas
                {\"name\": \"get_weather\", \"description\": \"Weather < |now|>.\", \"parameters\": {\"type\": \
                \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"additionalProperties\": false}}
                {\"name\": \"get_time\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": \
                {}, \"additionalProperties\": false}}
                {\"name\": \"search\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \
                \"additionalProperties\": true}}

                Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each \
                call as its own message (one tool call per message) in consecutive messages, as shown below:
                (If the tool namespace is not specified, invoke the function directly as `example_function_name_1` \
                rather than `example_tool_name_1.example_function_name_1`)

                to=example_tool_name_1.example_function_name_1

                <atem:function_calls>
                <atem:invoke name=\"example_tool_name_1.example_function_name_1\">
                <atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>
                </atem:invoke>
                </atem:function_calls>

                to=example_tool_name_2.example_function_name_2

                <atem:function_calls>
                <atem:invoke name=\"example_tool_name_2.example_function_name_2\">
                <atem:parameter name=\"example_parameter_2\">This is the value for the second parameter
                that can span
                \"multiple\" lines
                </atem:parameter>
                <atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>
                </atem:invoke>
                </atem:function_calls>

                Tool Use Constraints:
                You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them \
                across separate messages in the same assistant turn, one per message.

                Reasoning strength: 512.

                Use the appropriate recipient for each message:

                - \"self\": private reasoning and tool planning.
                - \"commentary\": user-visible intermediate updates while the assistant will continue working, \
                including messages sent to the user before or between tool calls.
                - \"tool\" or \"[tool name]\": the name of the tool to call.
                - \"user\": messages that end the assistant turn, such as a completed response or clarification \
                question that waits for the user's reply; do not use for pre-tool updates or partial responses.

                # Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\".<|eot|>"
            },
            false,
        ),
        ("<|start|>user<|message|>Paris?<|eot|><|start|>assistant", false),
        (
            indoc! { "
                 to=self<|message|>Check.<|eom|><|start|>assistant \
                to=commentary<|message|>Checking.<|eom|><|start|>assistant \
                to=get_weather<|message|><atem:function_calls>
                <atem:invoke name=\"get_weather\">
                <atem:parameter name=\"city\">Paris</atem:parameter>
                <atem:parameter name=\"days\">3</atem:parameter>
                <atem:parameter name=\"options\">{\"units\": [1.5, null]}</atem:parameter>
                </atem:invoke>
                </atem:function_calls><|eot|>"
            },
            true,
        ),
        (WEATHER_RESULT, false),
        (" to=user<|message|>Sunny.<|eot|>", true),
    ];

    /// Returns a [`MuseRenderer`] that uses a [`TestTokenizer`] with [`SPECIAL_TOKENS`].
    fn renderer() -> CheckedRenderer<MuseRenderer<TestTokenizer>> {
        CheckedRenderer(MuseRenderer::new(TestTokenizer::new(&SPECIAL_TOKENS), MuseTemplate::Glimmer1_5).unwrap())
    }

    /// Returns the system block of a conversation without tools whose paragraphs after the knowledge cutoff and before
    /// the valid recipients are `paragraphs`.
    fn system_block(paragraphs: &str) -> String {
        format!("{PREAMBLE}\n\n{paragraphs}\n\n{RECIPIENTS}")
    }

    /// Conversation for the release fixture with three tool declarations and a call to the first tool.
    fn tool_conversation() -> Conversation {
        let parameters = JsonValue::parse(r#"{"type":"object","properties":{"city":{"type":"string"}}}"#).unwrap();
        let arguments = JsonValue::parse(r#"{"city":"Paris","days":3,"options":{"units":[1.5,null]}}"#).unwrap();
        Conversation::new(vec![
            Message::text(Role::System, "Be brief."),
            Message::text(Role::User, "Paris?"),
            Message::new(Role::Assistant)
                .with_reasoning("Check.")
                .with_text("Checking.")
                .with_tool_call(ToolCall::new("get_weather", arguments).unwrap().with_id("call_1")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("sunny").with_call_id("call_1")),
            Message::text(Role::Assistant, "Sunny."),
        ])
        .with_tool(Tool::new("get_weather").with_description("Weather <|now|>.").with_parameters(parameters))
        .with_tool(Tool::new("get_time").with_parameters(JsonValue::Null))
        .with_tool(
            Tool::new("search")
                .with_parameters(JsonValue::parse(r#"{"type":"object","additionalProperties":true}"#).unwrap()),
        )
    }

    #[test]
    fn test_muse_template_maximum_sequence_length() {
        assert_eq!(MuseTemplate::Glimmer1_5.maximum_sequence_length(), 1_048_576);
    }

    #[test]
    fn test_muse_renderer_new() {
        MuseRenderer::new(TestTokenizer::new(&SPECIAL_TOKENS), MuseTemplate::Glimmer1_5).unwrap();

        let special_tokens = SPECIAL_TOKENS.iter().copied().filter(|token| *token != "<|eom|>").collect::<Vec<_>>();
        assert!(matches!(
            MuseRenderer::new(TestTokenizer::new(&special_tokens), MuseTemplate::Glimmer1_5),
            Err(RendererError::MissingSpecialToken { token }) if token == "<|eom|>",
        ));
    }

    #[test]
    fn test_muse_renderer_with_current_date() {
        let conversation = Conversation::default();
        assert_eq!(
            CheckedRenderer(renderer().0.with_current_date("2026-12-19")).render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[(&system_block("Current date: 2026-12-19.\n\nReasoning strength: 512."), false)],
                Vec::new(),
            ),
        );

        // An empty date is omitted like a missing one.
        let renderer = renderer().0.with_current_date("2026-12-19").with_current_date("");
        assert_eq!(renderer.current_date(), None);
        assert_eq!(
            renderer.render(&conversation),
            rendered(renderer.tokenizer(), &[(&system_block("Reasoning strength: 512."), false)], Vec::new()),
        );
    }

    #[test]
    fn test_muse_renderer_with_deferred_tool_names_only() {
        let files = ToolNamespace::new("files")
            .with_description("Files")
            .with_defer_loading(true)
            .with_tool(Tool::new("read").with_defer_loading(false));
        let conversation = Conversation::default().with_tool(files);
        let renderer = renderer();
        let rendered = renderer.render(&conversation).unwrap();
        let text = renderer.tokenizer().decode(rendered.tokens(), SpecialTokenDecoding::Keep).unwrap();

        // Even an explicit false inherits deferral if every member supplied false.
        let (_, declarations) = text.split_once("// Tool metadata\n").unwrap();
        assert_eq!(
            declarations.split_once("\n\nHere are examples").unwrap().0,
            concat!(
                "{\"name\": \"files\", \"description\": \"Files [deferred: use tool_search to discover functions]\", ",
                "\"has_deferred_functions\": true}\n// Function schemas",
            ),
        );

        let renderer = CheckedRenderer(renderer.0.with_deferred_tool_names_only(true));
        let rendered = renderer.render(&conversation).unwrap();
        let text = renderer.tokenizer().decode(rendered.tokens(), SpecialTokenDecoding::Keep).unwrap();
        let (_, declarations) = text.split_once("// Tool metadata\n").unwrap();
        assert_eq!(
            declarations.split_once("\n\nHere are examples").unwrap().0,
            concat!(
                r#"{"name": "files", "description": "[deferred: use tool_search to load descriptions and schemas]", "#,
                "\"has_deferred_functions\": true}\n// Function schemas\n",
                "{\"name\": \"files.read\", \"description\": \"[deferred: use tool_search to load full schema]\", ",
                "\"defer_loading\": true}",
            ),
        );
    }

    #[test]
    fn test_muse_renderer_tokenizer() {
        assert_eq!(renderer().tokenizer().vocabulary_size(), 265);
    }

    #[test]
    fn test_muse_renderer_template() {
        assert_eq!(renderer().template(), MuseTemplate::Glimmer1_5);
    }

    #[test]
    fn test_muse_renderer_current_date() {
        assert_eq!(renderer().current_date(), None);
        assert_eq!(renderer().0.with_current_date("2026-12-19").current_date(), Some("2026-12-19"));
    }

    #[test]
    fn test_muse_renderer_deferred_tool_names_only() {
        assert!(!renderer().deferred_tool_names_only());
        assert!(renderer().0.with_deferred_tool_names_only(true).deferred_tool_names_only());
    }

    #[test]
    fn test_muse_renderer_maximum_sequence_length() {
        assert_eq!(renderer().maximum_sequence_length(), MuseTemplate::Glimmer1_5.maximum_sequence_length());
    }

    #[test]
    fn test_muse_renderer_render() {
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "Be brief. Reasoning effort matters."),
            Message::text(Role::User, "Hi"),
            Message::text(Role::Assistant, "Hello!"),
            Message::text(Role::System, "Reasoning effort is not renamed here."),
            Message::text(Role::User, "Bye").with_name("ignored"),
        ]);

        // Only the leading system message joins the system block, and the opener of each turn is not supervised.
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (&system_block("Be brief. Reasoning strength matters.\n\nReasoning strength: 512."), false),
                    ("<|start|>user<|message|>Hi<|eot|><|start|>assistant", false),
                    (" to=user<|message|>Hello!<|eot|>", true),
                    ("<|start|>system<|message|>Reasoning effort is not renamed here.<|eot|>", false),
                    ("<|start|>user<|message|>Bye<|eot|>", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_muse_renderer_render_developer() {
        let conversation = Conversation::new(vec![
            Message::text(Role::Developer, "Reasoning effort: 7."),
            Message::text(Role::Developer, "Reasoning effort: 8."),
        ]);
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (&system_block("Reasoning strength: 7."), false),
                    ("<|start|>developer<|message|>Reasoning effort: 8.<|eot|>", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_muse_renderer_render_reasoning_strength() {
        let cases = [
            (ReasoningEffort::Named("low".to_string()), "8"),
            (ReasoningEffort::Named("medium".to_string()), "32"),
            (ReasoningEffort::Named("high".to_string()), "256"),
            (ReasoningEffort::Named("xhigh".to_string()), "512"),
            (ReasoningEffort::Named(String::new()), "512"),
        ];
        for (effort, strength) in cases {
            assert_eq!(
                renderer().render(&Conversation::default().with_reasoning_effort(effort.clone())),
                rendered(
                    renderer().tokenizer(),
                    &[(&system_block(&format!("Reasoning strength: {strength}.")), false)],
                    Vec::new(),
                ),
                "{effort:?}",
            );
        }

        // A leading system message that states a strength, also as a renamed effort, replaces the strength paragraph.
        let conversation = Conversation::new(vec![Message::text(Role::System, "REASONING EFFORT: 7.")])
            .with_reasoning_effort(ReasoningEffort::Named("low".to_string()));
        assert_eq!(
            renderer().render(&conversation),
            rendered(renderer().tokenizer(), &[(&system_block("REASONING STRENGTH: 7."), false)], Vec::new()),
        );

        let effort = ReasoningEffort::Named("max".to_string());
        assert!(matches!(
            renderer().render(&Conversation::default().with_reasoning_effort(effort)),
            Err(RendererError::InvalidConversation { message })
                if message == "unknown reasoning effort `max`, expected `low`, `medium`, `high`, or `xhigh`",
        ));

        // Numeric zero is outside the renderer's named effort contract, even though the template defaults it.
        assert!(matches!(
            renderer().render(&Conversation::default().with_reasoning_effort(ReasoningEffort::Value(0.0))),
            Err(RendererError::InvalidConversation { message })
                if message == "the Muse Glimmer 1.5 renderer accepts only named reasoning efforts but got `0`",
        ));
    }

    #[test]
    fn test_muse_renderer_render_tools() {
        // Schemas gain `additionalProperties` unless they already have it. The first tool names the example recipient.
        assert_eq!(
            CheckedRenderer(renderer().0.with_current_date("2026-12-19")).render(&tool_conversation()),
            rendered(renderer().tokenizer(), TOOL_SEGMENTS, Vec::new()),
        );
    }

    #[test]
    fn test_muse_renderer_render_namespaces() {
        let renderer = renderer();
        let conversation = Conversation::default()
            .with_tool(ToolNamespace::new("z").with_tool(Tool::new("find").with_defer_loading(true)))
            .with_tool(Tool::new("lookup"))
            .with_tool(ToolNamespace::new("a").with_tool(Tool::new("find")))
            .with_tool(ToolNamespace::new("a"));
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        let rendered = aligned.output().rendered();
        let text = renderer.tokenizer().decode(rendered.tokens(), SpecialTokenDecoding::Keep).unwrap();
        assert_eq!(
            text.lines().last().unwrap(),
            r#"# Valid recipients: "self", "commentary", "[func_name] (e.g., lookup)", "a.*", "z.*", "user".<|eot|>"#,
        );

        // Metadata and function lines retain declaration order and the index of the enclosing namespace.
        let regions = aligned.output().regions();
        let entries = regions.entries().iter().filter(|(_, region)| matches!(region, Region::ToolDeclaration { .. }));
        assert_labels(
            renderer.tokenizer(),
            rendered,
            &Annotations::new(regions.extent(), entries.cloned()).unwrap(),
            &[
                (r#"{"name": "z", "description": ""}"#, Region::ToolDeclaration { tool: 0 }),
                (r#"{"name": "a", "description": ""}"#, Region::ToolDeclaration { tool: 2 }),
                (r#"{"name": "a", "description": ""}"#, Region::ToolDeclaration { tool: 3 }),
                (
                    "{\"name\": \"z.find\", \"description\": \" [deferred: use tool_search to load full schema]\", \
                    \"defer_loading\": true}",
                    Region::ToolDeclaration { tool: 0 },
                ),
                (
                    &format!("{{\"name\": \"lookup\", \"description\": \"\", \"parameters\": {EMPTY_PARAMETERS}}}"),
                    Region::ToolDeclaration { tool: 1 },
                ),
                (
                    &format!("{{\"name\": \"a.find\", \"description\": \"\", \"parameters\": {EMPTY_PARAMETERS}}}"),
                    Region::ToolDeclaration { tool: 2 },
                ),
            ],
        );

        let ambiguous = conversation.with_tool(Tool::new("a.find"));
        assert!(matches!(
            renderer.render(&ambiguous),
            Err(RendererError::InvalidConversation { message })
                if message == "the Muse Glimmer 1.5 recipient `a.find` names more than one function",
        ));
    }

    #[test]
    fn test_muse_renderer_render_qualified_call() {
        let renderer = renderer();
        let call = ToolCall::new("a&b.search", object(vec![])).unwrap();
        let conversation = Conversation::default()
            .with_tool(ToolNamespace::new("a&b").with_tool(Tool::new("search")))
            .with_message(Message::new(Role::Assistant).with_tool_call(call.clone().with_id("lookup")))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("ok").with_call_id("lookup")));
        let rendered = renderer.render(&conversation).unwrap();
        let text = renderer.tokenizer().decode(rendered.tokens(), SpecialTokenDecoding::Keep).unwrap();
        assert_eq!(
            text.split_once("<|eot|>").unwrap().1,
            concat!(
                "<|start|>assistant to=a&b.search<|message|><atem:function_calls>\n",
                "<atem:invoke name=\"a&amp;b.search\">\n</atem:invoke>\n</atem:function_calls><|eot|>",
                "<|start|>tool a&b.search<|message|><tool_output name=\"a&amp;b.search\">\nok\n</tool_output><|eot|>",
            ),
        );
        assert_eq!(
            renderer.parse(&supervised_tokens(&rendered)),
            Ok(Message::new(Role::Assistant).with_tool_call(call)),
        );
    }

    #[test]
    fn test_muse_renderer_render_tool_messages() {
        let first = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap().with_id("call");
        let second = ToolCall::new("g", JsonValue::Object(Vec::new())).unwrap().with_id("call");
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_tool_call(first).with_tool_call(second),
            Message::text(Role::Assistant, "Done."),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("a").with_name("search").with_call_id("call")),
            Message::new(Role::Tool)
                .with_tool_result(ToolResult::new("b").with_call_id("call"))
                .with_tool_result(ToolResult::new("c").with_call_id("other")),
        ]);

        // Parallel calls end with `<|eom|>` before another assistant message, whose opener the model then samples. A
        // name takes precedence over the identifier, which resolves to the last matching call or else names the tool.
        // One message can hold several results.
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (&system_block("Reasoning strength: 512."), false),
                    ("<|start|>assistant", false),
                    (
                        indoc! { r#"
                             to=f<|message|><atem:function_calls>
                            <atem:invoke name="f">
                            </atem:invoke>
                            </atem:function_calls><|eom|><|start|>assistant to=g<|message|><atem:function_calls>
                            <atem:invoke name="g">
                            </atem:invoke>
                            </atem:function_calls><|eom|><|start|>assistant to=user<|message|>Done.<|eot|>"#
                        },
                        true,
                    ),
                    ("<|start|>tool search<|message|><tool_output name=\"search\">\na\n</tool_output><|eot|>", false),
                    ("<|start|>tool g<|message|><tool_output name=\"g\">\nb\n</tool_output><|eot|>", false),
                    ("<|start|>tool other<|message|><tool_output name=\"other\">\nc\n</tool_output><|eot|>", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_muse_renderer_render_assistant_messages() {
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_reasoning("Think."),
            Message::new(Role::Assistant).with_name("ignored").with_reasoning("").with_text("Hello!"),
            Message::new(Role::Assistant),
        ]);

        // Reasoning without content ends with `<|eom|>`, and an assistant message without either is an empty answer.
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (&system_block("Reasoning strength: 512."), false),
                    ("<|start|>user<|message|>Hi<|eot|><|start|>assistant", false),
                    (" to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>", true),
                    ("<|start|>assistant", false),
                    (" to=user<|message|><|eot|>", true),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_muse_renderer_render_part_order() {
        let message = Message::text(Role::Assistant, "A")
            .with_text("B")
            .with_reasoning("C")
            .with_commentary("")
            .with_commentary("D")
            .with_text("E");

        // Adjacent content parts share a block, and only the content at the end goes to `user` and ends the turn.
        assert_eq!(
            renderer().render(&Conversation::new(vec![message])),
            rendered(
                renderer().tokenizer(),
                &[
                    (&system_block("Reasoning strength: 512."), false),
                    ("<|start|>assistant", false),
                    (" to=commentary<|message|>AB<|eom|><|start|>assistant to=self<|message|>C<|eom|>", true),
                    ("<|start|>assistant to=commentary<|message|>D<|eom|>", true),
                    ("<|start|>assistant to=user<|message|>E<|eot|>", true),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_muse_renderer_render_sampled_tokens() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Paris?")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();

        // The model spells the array without the space that the renderer writes after a comma.
        let call = tokens(
            tokenizer,
            indoc! { r#"
                 to=self<|message|>Check.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
                <atem:invoke name="get_weather">
                <atem:parameter name="days">[1,2]</atem:parameter>
                </atem:invoke>
                </atem:function_calls><|eot|>"#
            },
        );
        let conversation = conversation
            .with_message(renderer.parse(&call).unwrap().with_sampled_tokens(call.clone()))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("sunny").with_name("get_weather")));

        // The result and the next opener are context, and the next response preserves the previous spellings.
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        assert_sampled_response(&next_prompt, &prompt, &call, 0);
        let start = next_prompt.sampled_spans()[0].end;
        let result = tokens(tokenizer, WEATHER_RESULT);
        assert_eq!(&next_prompt.tokens()[start..], result);
        assert_eq!(&next_prompt.supervision()[start..], vec![false; result.len()]);

        let answer = tokens(tokenizer, " to=user<|message|>Sunny.<|eot|>");
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(answer.clone()));
        let rendered = renderer.render(&conversation).unwrap();
        assert_eq!(rendered.sampled_spans().len(), 2);
        assert_sampled_response(&rendered, &prompt, &call, 0);
        assert_sampled_response(&rendered, &next_prompt, &answer, 1);
    }

    #[test]
    fn test_muse_renderer_render_sampled_tokens_after_tool_call() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let tool_call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![Message::new(Role::Assistant).with_tool_call(tool_call)]);

        // A prompt ends the turn of the preceding assistant message, even when another assistant message follows.
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let answer = tokens(tokenizer, " to=user<|message|>Sunny.<|eot|>");
        let conversation =
            conversation.with_message(Message::text(Role::Assistant, "Ignored").with_sampled_tokens(answer.clone()));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &answer, 0);
        let ending = tokens(tokenizer, "<|eot|><|start|>assistant");
        let start = prompt.tokens().len() - ending.len();
        assert_eq!(&prompt.tokens()[start..], ending);
        assert!(prompt.supervision()[start]);
        assert_eq!(&prompt.supervision()[start + 1..], vec![false; ending.len() - 1]);
    }

    #[test]
    fn test_muse_renderer_render_response_tokens_after_tool_call() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let base = renderer.render_prompt(&conversation).unwrap();
        let call = ToolCall::new("f", object(vec![])).unwrap();
        let assistant = Message::new(Role::Assistant).with_tool_call(call);
        let incomplete = assistant.clone().with_is_complete(false);
        let prompt = renderer.render_prompt(&conversation.clone().with_message(incomplete)).unwrap();

        // The unsupervised opener after the authored call starts a new block. The parser for this prompt sees
        // just the new answer. Parsing the full response from the original prompt recovers both parts exactly once.
        let sampled = tokens(renderer.tokenizer(), " to=user<|message|>A<|eot|>");
        let (answer, _) = renderer.response_parser(&prompt).unwrap().parse(&sampled).unwrap();
        assert_eq!(answer, Message::text(Role::Assistant, "A"));

        // Pause just before the stop marker. Resuming keeps the same boundary after the opener.
        let (first, last) = sampled.split_at(sampled.len() - 1);
        let mut response_tokens = ResponseTokens::from_prompts(&base, &prompt, first.to_vec()).unwrap();
        let partial = assistant.clone().with_response_tokens(response_tokens.clone()).with_is_complete(false);
        let history = conversation.clone().with_message(partial);
        let resumed = renderer.render_prompt(&history).unwrap();
        let aligned = renderer.render_prompt_with_alignment(&history).unwrap();
        assert_eq!(aligned.output().rendered(), &resumed);
        assert!(aligned.alignment().has_generated_part(prompt.tokens().len() - 1).unwrap());
        assert_sampled_response(&resumed, &prompt, first, 0);
        assert_eq!(renderer.response_parser(&resumed).unwrap().parse(last).unwrap().0, answer);

        response_tokens.append_sampled_tokens(last);
        let (response, _) = renderer.response_parser(&base).unwrap().parse(response_tokens.tokens()).unwrap();
        assert_eq!(response, assistant.with_text("A"));

        let history = conversation.with_message(response.with_response_tokens(response_tokens));
        let rendered = renderer.render(&history).unwrap();
        let aligned = renderer.render_with_alignment(&history).unwrap();
        assert_eq!(aligned.output().rendered(), &rendered);
        assert!(aligned.alignment().has_generated_part(prompt.tokens().len() - 1).unwrap());
        assert_sampled_response(&rendered, &prompt, &sampled, 0);
        assert_eq!(&rendered.supervision()[..prompt.tokens().len()], prompt.supervision());
        assert_eq!(rendered.tokens().len(), prompt.tokens().len() + sampled.len());
    }

    #[test]
    fn test_muse_renderer_render_sampled_tokens_malformed() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Paris?")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();

        // A named tool result can follow a sampled call even when its markup is incomplete.
        let malformed = tokens(tokenizer, " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\"><|eot|>");
        assert!(matches!(
            renderer.parse(&malformed),
            Err(RendererError::MalformedResponse { message })
                if message == "the tool call block at position 0 is not valid `<atem:function_calls>` markup",
        ));
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_sampled_tokens(malformed.clone()))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("sunny").with_name("f")));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &malformed, 0);
        let start = rendered.sampled_spans()[0].end;
        let result =
            tokens(tokenizer, "<|start|>tool f<|message|><tool_output name=\"f\">\nsunny\n</tool_output><|eot|>");
        assert_eq!(&rendered.tokens()[start..], result);
        assert_eq!(&rendered.supervision()[start..], vec![false; result.len()]);
    }

    #[test]
    fn test_muse_renderer_render_sampled_tokens_unfinished() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let unfinished = tokens(tokenizer, " to=user<|message|>Hel");
        let conversation =
            conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(unfinished.clone()));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &unfinished, 0);
        assert_eq!(rendered.tokens().len(), rendered.sampled_spans()[0].end);

        // A later user message closes the unfinished turn as context, after which sampling can resume.
        let conversation = conversation.with_message(Message::text(Role::User, "Go on"));
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        let suffix = tokens(tokenizer, "<|eot|><|start|>user<|message|>Go on<|eot|><|start|>assistant");
        assert_eq!(&next_prompt.tokens()[rendered.tokens().len()..], suffix);
        assert_eq!(&next_prompt.supervision()[rendered.tokens().len()..], vec![false; suffix.len()]);

        let answer = tokens(tokenizer, " to=user<|message|>Ok<|eot|>");
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(answer.clone()));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &unfinished, 0);
        assert_sampled_response(&rendered, &next_prompt, &answer, 1);
    }

    #[test]
    fn test_muse_renderer_render_sampled_tokens_end_of_message() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let reasoning = tokens(tokenizer, " to=self<|message|>Hm.<|eom|>");
        let conversation =
            conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(reasoning.clone()));

        // A complete block needs no closing token before another prompt or user message.
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        assert_sampled_response(&next_prompt, &prompt, &reasoning, 0);
        let start = next_prompt.sampled_spans()[0].end;
        let opener = tokens(tokenizer, "<|start|>assistant");
        assert_eq!(&next_prompt.tokens()[start..], opener);
        assert_eq!(&next_prompt.supervision()[start..], vec![false; opener.len()]);

        let answer = tokens(tokenizer, " to=user<|message|>Ok<|eot|>");
        let message = Message::new(Role::Assistant).with_sampled_tokens(answer.clone());
        let rendered = renderer.render(&conversation.clone().with_message(message)).unwrap();
        assert_sampled_response(&rendered, &next_prompt, &answer, 1);

        let rendered = renderer.render(&conversation.with_message(Message::text(Role::User, "Go on"))).unwrap();
        let user = tokens(tokenizer, "<|start|>user<|message|>Go on<|eot|>");
        assert_eq!(&rendered.tokens()[start..], user);
        assert_eq!(&rendered.supervision()[start..], vec![false; user.len()]);
    }

    #[test]
    fn test_muse_renderer_render_sampled_tokens_errors() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();

        // No message or prompt can follow the end of text.
        let conversation = Conversation::new(vec![Message::text(Role::System, "Be brief.")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let ended = tokens(tokenizer, " to=user<|message|>Bye<|end_of_text|>");
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(ended.clone()));
        assert_sampled_response(&renderer.render(&conversation).unwrap(), &prompt, &ended, 0);
        assert!(matches!(
            renderer.render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt cannot follow sampled tokens that end the conversation",
        ));
        assert!(matches!(
            renderer.render(&conversation.with_message(Message::text(Role::User, "Hi"))),
            Err(RendererError::InvalidConversation { message })
                if message == "the `user` message at index 2 follows sampled tokens that end the conversation with \
                    `<|end_of_text|>`",
        ));

        // Sampling cannot resume directly inside a block.
        let unfinished = Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, " to=user<|message|>Hel"));
        assert!(matches!(
            renderer.render_prompt(&Conversation::new(vec![unfinished.clone()])),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt cannot follow sampled tokens that end inside a block",
        ));
        let conversation =
            Conversation::new(vec![Message::text(Role::System, "Be brief."), unfinished.clone(), unfinished]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 2 follows sampled tokens that end \
                    inside a block",
        ));
    }

    #[test]
    fn test_muse_renderer_render_images() {
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Look.")
                .with_content_part(ContentPart::Image { token_count: 2 })
                .with_content_part(ContentPart::Text("Here.".to_string())),
            Message::new(Role::Tool)
                .with_tool_result(ToolResult::new(vec![ContentPart::Image { token_count: 1 }]).with_name("camera")),
        ]);
        let system = system_block("Reasoning strength: 512.");
        let offset = tokens(renderer().tokenizer(), &system).len();
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (&system, false),
                    ("<|start|>user<|message|>Look.<|image_start|><|patch|><|patch|><|image_end|>Here.<|eot|>", false),
                    (
                        indoc! { r#"
                            <|start|>tool camera<|message|><tool_output name="camera">
                            <|image_start|><|patch|><|image_end|>
                            </tool_output><|eot|>"#
                        },
                        false,
                    ),
                ],
                vec![offset + 12..offset + 14, offset + 63..offset + 64],
            ),
        );
    }

    #[test]
    fn test_muse_renderer_render_escaping() {
        let arguments = JsonValue::parse(r#"{"a\"b":"<|eot|>","list":["<|x"]}"#).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "<|eot|> <image> <video> <im")
                .with_content_part(ContentPart::Text("age>".to_string())),
            Message::new(Role::Assistant)
                .with_reasoning("<|eom|>")
                .with_tool_call(ToolCall::new("f\n<'&>", arguments).unwrap().with_id("call")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("<|start|>").with_name("x\"<y>\r")),
        ]);

        // Escaping precedes concatenation, so the final split image placeholder stays intact. Headers lose their line
        // breaks and attributes use XML entities.
        assert_eq!(
            renderer().render(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (&system_block("Reasoning strength: 512."), false),
                    ("<|start|>user<|message|>< |eot|> < image> < video> <image><|eot|><|start|>assistant", false),
                    (
                        indoc! { "
                             to=self<|message|>< |eom|><|eom|><|start|>assistant to=f <'&><|message|>\
                            <atem:function_calls>
                            <atem:invoke name=\"f &lt;&#39;&amp;&gt;\">
                            <atem:parameter name=\"a&quot;b\">< |eot|></atem:parameter>
                            <atem:parameter name=\"list\">[\"< |x\"]</atem:parameter>
                            </atem:invoke>
                            </atem:function_calls><|eot|>"
                        },
                        true,
                    ),
                    (
                        indoc! { r#"
                            <|start|>tool x"<y> <|message|><tool_output name="x&quot;&lt;y&gt; ">
                            < |start|>
                            </tool_output><|eot|>"#
                        },
                        false,
                    ),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_muse_renderer_render_tool_errors() {
        // A reserved recipient would route a tool call into visible content or reasoning.
        let conversation = Conversation::default().with_tool(Tool::new("self"));
        assert!(matches!(
            renderer().render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the Muse Glimmer 1.5 recipient `self` is reserved and cannot name a tool",
        ));
        let call = ToolCall::new("user", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![Message::new(Role::Assistant).with_tool_call(call)]);
        assert!(matches!(
            renderer().render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the Muse Glimmer 1.5 recipient `user` is reserved and cannot name a tool",
        ));

        // A closing tag in an argument could turn one argument into two, even inside a serialized object.
        let arguments = JsonValue::parse(r#"{"x":"a</atem:parameter><atem:parameter name=\"b\">2"}"#).unwrap();
        let nested = JsonValue::parse(r#"{"x":{"text":"</atem:parameter>"}}"#).unwrap();
        for value in [arguments, nested] {
            let message = Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", value).unwrap());
            assert!(matches!(
                renderer().render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation { message })
                    if message == "the value of tool argument `x` contains the closing tag `</atem:parameter>`",
            ));
        }

        // A type tag alone cannot declare a namespace. Argument values must be finite.
        let conversation = Conversation::default().with_tool(Tool::new("files").with_type("namespace"));
        assert!(matches!(
            renderer().render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "tool `files` has the type `namespace`, whose member functions a `Tool` cannot declare",
        ));
        let arguments = JsonValue::Object(vec![("x".to_string(), JsonValue::Float(f64::INFINITY))]);
        let message = Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", arguments).unwrap());
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::Json(JsonError::Invalid { message }))
                if message == "cannot serialize the non-finite float `inf`",
        ));
    }

    #[test]
    fn test_muse_renderer_render_errors() {
        // Only user and tool messages accept images.
        let message = Message::new(Role::Assistant).with_content_part(ContentPart::Image { token_count: 1 });
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "images are unsupported in `assistant` messages",
        ));
        let message = Message::new(Role::System).with_content_part(ContentPart::Image { token_count: 1 });
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "images are unsupported in `system` messages",
        ));

        let message = Message::new(Role::User).with_content_part(ContentPart::ImageGrid { rows: 2, columns: 3 });
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "the Muse Glimmer 1.5 format has no image grids",
        ));

        // Both the text and image paths reject audio and video.
        let message = Message::new(Role::User).with_content_part(ContentPart::Audio { token_count: 1 });
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "the Muse Glimmer 1.5 renderer accepts only text and images",
        ));
        let message = Message::new(Role::Assistant).with_content_part(ContentPart::video(1, [Duration::ZERO]));
        assert!(matches!(
            renderer().render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "the Muse Glimmer 1.5 renderer accepts only text and images",
        ));

        // An empty tool name needs a call identifier.
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "A"),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("B").with_name("")),
        ]);
        assert!(matches!(
            renderer().render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a tool result in the message at index 1 has no name and no call identifier that gives \
                    one",
        ));

        // The template has no form for a failed result.
        let result = ToolResult::new("A").with_name("f").with_is_error(true);
        assert!(matches!(
            renderer().render(&Conversation::new(vec![Message::new(Role::Tool).with_tool_result(result)])),
            Err(RendererError::InvalidConversation { message })
                if message == "the Muse Glimmer 1.5 format has no failed tool results",
        ));
    }

    #[test]
    fn test_muse_renderer_render_with_alignment() {
        let renderer = CheckedRenderer(renderer().0.with_current_date("2026-12-19"));
        let arguments = JsonValue::parse(r#"{"k":"<v>"}"#).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "Reasoning eff").with_content_part(ContentPart::Text("ort: 7".to_string())),
            Message::text(Role::User, "a <|b").with_content_part(ContentPart::Image { token_count: 2 }),
            Message::new(Role::Assistant)
                .with_reasoning("Hm")
                .with_text("C")
                .with_tool_call(ToolCall::new("f", arguments).unwrap().with_id("call")),
            Message::text(Role::Assistant, "D"),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("x").with_call_id("call")),
        ]);
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render(&conversation).unwrap());

        // The renamed phrase crosses content parts, and the first of them ends inside the new word.
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                (&format!("{PREAMBLE}\n\nCurrent date: 2026-12-19.\n\n"), &[]),
                ("Reasoning strength: 7", &[0]),
                (&format!("\n\n{RECIPIENTS}<|start|>user<|message|>"), &[]),
                ("a < |b", &[1]),
                ("<|image_start|>", &[]),
                ("<|patch|><|patch|>", &[1]),
                ("<|image_end|><|eot|><|start|>assistant to=self<|message|>", &[]),
                ("Hm", &[2]),
                ("<|eom|><|start|>assistant to=commentary<|message|>", &[]),
                ("C", &[2]),
                ("<|eom|><|start|>assistant to=", &[]),
                ("f", &[2]),
                ("<|message|><atem:function_calls>\n<atem:invoke name=\"", &[]),
                ("f", &[2]),
                ("\">\n", &[]),
                ("<atem:parameter name=\"k\"><v></atem:parameter>\n", &[2]),
                ("</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=user<|message|>", &[]),
                ("D", &[3]),
                ("<|eot|><|start|>tool ", &[]),
                ("f", &[2]),
                ("<|message|><tool_output name=\"", &[]),
                ("f", &[2]),
                ("\">\n", &[]),
                ("x", &[4]),
                ("\n</tool_output><|eot|>", &[]),
            ],
        );

        // The assistant messages share a turn because the call at the end of the first one ends with `<|eom|>`.
        let system = format!("{PREAMBLE}\n\nCurrent date: 2026-12-19.\n\nReasoning strength: 7\n\n{RECIPIENTS}");
        let reasoning = "<|start|>assistant to=self<|message|>Hm<|eom|>";
        let call = "<|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n\
            <atem:parameter name=\"k\"><v></atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>";
        let result = "<|start|>tool f<|message|><tool_output name=\"f\">\nx\n</tool_output><|eot|>";
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                (system.strip_prefix("<|begin_of_text|>").unwrap(), Turn::new(0, vec![0])),
                (
                    "<|start|>user<|message|>a < |b<|image_start|><|patch|><|patch|><|image_end|><|eot|>",
                    Turn::new(1, vec![1]),
                ),
                (
                    &format!(
                        "{reasoning}<|start|>assistant to=commentary<|message|>C<|eom|>{call}<|start|>assistant \
                        to=user<|message|>D<|eot|>",
                    ),
                    Turn::new(2, vec![2, 3]),
                ),
                (result, Turn::new(3, vec![4])),
            ],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[
                ("Current date: 2026-12-19.", Region::Setting),
                ("Reasoning str", Region::Part { message: 0, part: 0 }),
                ("ength: 7", Region::Part { message: 0, part: 1 }),
                ("a < |b", Region::Part { message: 1, part: 0 }),
                ("<|image_start|><|patch|><|patch|><|image_end|>", Region::Part { message: 1, part: 1 }),
                (reasoning, Region::Part { message: 2, part: 0 }),
                ("C", Region::Part { message: 2, part: 1 }),
                (call, Region::Part { message: 2, part: 2 }),
                ("D", Region::Part { message: 3, part: 0 }),
                (result, Region::Part { message: 4, part: 0 }),
            ],
        );

        // The regions of the tool declarations contain only their JSON objects.
        let conversation = tool_conversation();
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        let conversation = aligned.output();
        let entries = conversation.regions().entries().iter();
        let entries = entries.filter(|(_, region)| matches!(region, Region::ToolDeclaration { .. })).cloned();
        assert_labels(
            renderer.tokenizer(),
            conversation.rendered(),
            &Annotations::new(conversation.regions().extent(), entries).unwrap(),
            &[
                (
                    "{\"name\": \"get_weather\", \"description\": \"Weather < |now|>.\", \"parameters\": {\"type\": \
                    \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"additionalProperties\": false}}",
                    Region::ToolDeclaration { tool: 0 },
                ),
                (
                    "{\"name\": \"get_time\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \
                    \"properties\": {}, \"additionalProperties\": false}}",
                    Region::ToolDeclaration { tool: 1 },
                ),
                (
                    "{\"name\": \"search\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \
                    \"additionalProperties\": true}}",
                    Region::ToolDeclaration { tool: 2 },
                ),
            ],
        );
    }

    #[test]
    fn test_muse_renderer_render_prompt() {
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        assert_eq!(
            renderer().render_prompt(&conversation),
            rendered(
                renderer().tokenizer(),
                &[
                    (&system_block("Reasoning strength: 512."), false),
                    ("<|start|>user<|message|>Hi<|eot|><|start|>assistant", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_muse_renderer_render_prompt_incomplete_sampled_tokens() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);

        // One of the cuts is right after `<|eom|>`, where the model also samples the opener of the next block.
        let response = " to=self<|message|>Hm<|eom|><|start|>assistant to=user<|message|>A<|eot|>";
        assert_resumed(&renderer, &conversation, &tokens(renderer.tokenizer(), response));
    }

    #[test]
    fn test_muse_renderer_render_prompt_incomplete_message() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let assistant = Message::new(Role::Assistant);

        // If the last part is text, commentary or reasoning, its block has no end, even if it is empty.
        for (message, expected) in [
            (assistant.clone().with_reasoning("Hm"), " to=self<|message|>Hm"),
            (assistant.clone().with_commentary("A"), " to=commentary<|message|>A"),
            (
                assistant.clone().with_reasoning("Hm").with_text(""),
                " to=self<|message|>Hm<|eom|><|start|>assistant to=user<|message|>",
            ),
        ] {
            assert_continued(&renderer, renderer.tokenizer(), &conversation, message, expected);
        }

        // The prompt also supplies the opener after a complete assistant message, so the model does not sample it.
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        for previous in [assistant.clone().with_reasoning("Hm"), assistant.clone().with_tool_call(call.clone())] {
            let conversation = conversation.clone().with_message(previous);
            let message = Message::text(Role::Assistant, "A");
            assert_continued(&renderer, renderer.tokenizer(), &conversation, message, " to=user<|message|>A");
        }

        // A tool call is always complete, so the prompt starts the next block.
        let continued = conversation.clone().with_message(assistant.with_tool_call(call).with_is_complete(false));
        let call_block = concat!(
            " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n",
            "</atem:invoke>\n</atem:function_calls><|eom|>",
        );
        assert_eq!(
            renderer.render_prompt(&continued),
            rendered(
                renderer.tokenizer(),
                &[
                    (&system_block("Reasoning strength: 512."), false),
                    ("<|start|>user<|message|>Hi<|eot|><|start|>assistant", false),
                    (call_block, true),
                    ("<|start|>assistant", false),
                ],
                Vec::new(),
            ),
        );

        // A message cannot continue a response that sampling left inside a block.
        let sampled =
            Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), " to=user<|message|>A"));
        let message = Message::text(Role::Assistant, "B").with_is_complete(false);
        assert!(matches!(
            renderer.render_prompt(&conversation.with_message(sampled).with_message(message)),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 2 follows sampled tokens that end \
                    inside a block",
        ));
    }

    #[test]
    #[ignore = "requires a Muse Glimmer 1.5 tokenizer in `RYFT_MUSE_GLIMMER_1_5_RELEASE_DIRECTORY`"]
    fn test_muse_renderer_render_prompt_release_parity() {
        let directory = var("RYFT_MUSE_GLIMMER_1_5_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        let renderer = MuseRenderer::new(&tokenizer, MuseTemplate::Glimmer1_5).unwrap().with_current_date("2026-12-19");
        let renderer = CheckedRenderer(renderer);

        // At `4bc2b4050e6e`, a developer message after the initial instructions keeps its own header.
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "System."),
            Message::text(Role::Developer, "Be brief."),
            Message::text(Role::User, "Hi"),
        ]);
        let system = system_block("Current date: 2026-12-19.\n\nSystem.\n\nReasoning strength: 512.");
        let text = format!(
            "{system}<|start|>developer<|message|>Be brief.<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant",
        );
        let expected = tokenizer.encode(&text, SpecialTokenEncoding::Parse).unwrap();
        assert_eq!(expected.len(), 162);
        assert_eq!(renderer.render_prompt(&conversation).unwrap().tokens(), expected);

        // The release encodes the whole rendered template at once. `tokenizers` 0.23.3 gives 843 tokens here.
        let mut text = TOOL_SEGMENTS.iter().map(|(text, _)| *text).collect::<String>();
        text.push_str("<|start|>assistant");
        let expected = tokenizer.encode(&text, SpecialTokenEncoding::Parse).unwrap();
        assert_eq!(expected.len(), 843);
        assert_eq!(renderer.render_prompt(&tool_conversation()).unwrap().tokens(), expected);

        // SHA-256 of all little-endian u32 token IDs from the release template at `4bc2b4050e6e`, Jinja 3.1.6
        // and tokenizers 0.23.3. The template omits return schemas in both standalone and qualified declarations.
        let weather = Tool::new("weather")
            .with_description("Look up the weather.")
            .with_parameters(JsonValue::parse(r#"{"type":"object"}"#).unwrap())
            .with_return_schema(
                JsonValue::parse(r#"{"type":"object","description":"Weather at the requested city."}"#).unwrap(),
            );
        let namespace = ToolNamespace::new("travel").with_description("Travel").with_tool(weather.clone());
        let lookup = Tool::new("lookup").with_description("Look things up.");
        let deferred =
            namespace.clone().with_defer_loading(true).with_tool(Tool::new("search").with_defer_loading(false));
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let cases = [
            (
                conversation.clone().with_tool(weather),
                false,
                "ec895b6008e8245a6dcf085250447332f2911afa1120fbde5028636537542c23",
            ),
            (
                conversation.clone().with_tool(namespace.clone()),
                false,
                "8fef4d68317f77844b36c7ff457f2971a579339b88a703ca173d5c573acbd09e",
            ),
            (
                conversation.clone().with_tool(lookup).with_tool(namespace),
                false,
                "5f0d1acbff31a6d0bd718e832ea25bcbc188829c18c52f62c24866e7d36c5e67",
            ),
            (
                conversation.clone().with_tool(deferred.clone()),
                false,
                "53aae75bb8a7572adb7a0b0f6cd7a826a14a708232f2f4d84c29221a37ac07b2",
            ),
            (
                conversation.with_tool(deferred),
                true,
                "8302e24de2fd546277786d66cb2732dc476d650a37c41bc60fe88d388081df9f",
            ),
        ];
        for (conversation, names_only, expected) in cases {
            let renderer = CheckedRenderer(renderer.0.clone().with_deferred_tool_names_only(names_only));
            let rendered = renderer.render_prompt(&conversation).unwrap();
            let mut digest = Sha256::new();
            for &token in rendered.tokens() {
                digest.update(u32::try_from(token).unwrap().to_le_bytes());
            }
            let actual = digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect::<String>();
            assert_eq!(actual, expected, "{conversation:?}");
        }
    }

    #[test]
    fn test_muse_renderer_render_prompt_with_alignment() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let aligned = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render_prompt(&conversation).unwrap());

        // The prompt starts a turn that has no message yet.
        let system = system_block("Reasoning strength: 512.");
        let system_turn = system.strip_prefix("<|begin_of_text|>").unwrap();
        let user_turn = "<|start|>user<|message|>Hi<|eot|>";
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                (system_turn, Turn::new(0, vec![])),
                (user_turn, Turn::new(1, vec![0])),
                ("<|start|>assistant", Turn::new(2, vec![])),
            ],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[
                ("Reasoning strength: 512.", Region::Setting),
                ("Hi", Region::Part { message: 0, part: 0 }),
                ("<|start|>assistant", Region::GenerationPrefix),
            ],
        );

        // After `<|eom|>` the prompt continues the turn of the sampled response, whose own opener is generated.
        let sampled = tokens(renderer.tokenizer(), " to=self<|message|>Hm<|eom|>");
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(sampled));
        let aligned = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                (&format!("{system}<|start|>user<|message|>"), &[]),
                ("Hi", &[0]),
                ("<|eot|><|start|>assistant", &[]),
                (" to=self<|message|>Hm<|eom|>", &[1]),
                ("<|start|>assistant", &[]),
            ],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                (system_turn, Turn::new(0, vec![])),
                (user_turn, Turn::new(1, vec![0])),
                ("<|start|>assistant to=self<|message|>Hm<|eom|><|start|>assistant", Turn::new(2, vec![1])),
            ],
        );
    }

    #[test]
    fn test_muse_renderer_stop_tokens() {
        assert_eq!(renderer().stop_tokens(), &[257, 261]);
    }

    #[test]
    fn test_muse_renderer_parse() {
        let renderer = renderer();

        // Tool and parameter names round trip through XML entities. The final stop token is optional.
        let arguments =
            JsonValue::parse(r#"{"a\"b&<c>'":"Tokyo","days":3,"nested":{"b":[1.5,true],"a":null}}"#).unwrap();
        let message = Message::new(Role::Assistant)
            .with_reasoning("Let me check.")
            .with_commentary("Checking.")
            .with_tool_call(ToolCall::new("get&weather", arguments).unwrap())
            .with_tool_call(ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap());
        let rendered = renderer.render(&Conversation::new(vec![message.clone()])).unwrap();
        let sampled = supervised_tokens(&rendered);
        assert_eq!(renderer.parse(&sampled), Ok(message.clone()));
        assert_eq!(renderer.parse(&sampled[..sampled.len() - 1]), Ok(message));

        // A string that spells a JSON value loses its quotes in the template.
        let arguments = JsonValue::parse(r#"{"flag":"true"}"#).unwrap();
        let call = ToolCall::new("f", arguments).unwrap();
        let message = Message::new(Role::Assistant).with_tool_call(call);
        let rendered = renderer.render(&Conversation::new(vec![message])).unwrap();
        let response = renderer.parse(&supervised_tokens(&rendered)).unwrap();
        assert_eq!(response.tool_calls().next().unwrap().arguments(), &JsonValue::parse(r#"{"flag":true}"#).unwrap());

        // The reasoning and the final answer remain separate.
        let message = Message::new(Role::Assistant).with_reasoning("Think.").with_text("Hello!");
        let rendered = renderer.render(&Conversation::new(vec![message.clone()])).unwrap();
        assert_eq!(renderer.parse(&supervised_tokens(&rendered)), Ok(message));

        // The invocation determines the function name even if the recipient names another namespace.
        let response = tokens(
            renderer.tokenizer(),
            " to=a.find<|message|><atem:function_calls><atem:invoke name=\"b.find\"></atem:invoke>\
            </atem:function_calls><|eot|>",
        );
        let call = ToolCall::new("b.find", object(vec![])).unwrap();
        assert_eq!(renderer.parse(&response), Ok(Message::new(Role::Assistant).with_tool_call(call)));

        // The parser accepts the opener that the prompt supplies.
        assert_eq!(
            renderer.parse(&tokens(
                renderer.tokenizer(),
                "<|start|>assistant to=commentary<|message|>a<|eom|>\
                <|start|>assistant to=user<|message|>b<|end_of_text|>",
            )),
            Ok(Message::new(Role::Assistant).with_commentary("a").with_text("b")),
        );

        // An empty response contains no blocks.
        assert_eq!(renderer.parse(&[]), Ok(Message::new(Role::Assistant)));
        assert_eq!(renderer.parse(&tokens(renderer.tokenizer(), "<|eot|>")), Ok(Message::new(Role::Assistant)));
    }

    #[test]
    fn test_muse_renderer_parse_tool_errors() {
        let renderer = renderer();
        let invalid = [
            // A block needs the outer tags, one invocation and only parameter elements in its body.
            r#"<atem:invoke name="f"></atem:invoke>"#,
            r#"<atem:function_calls><atem:invoke name="f">x</atem:invoke></atem:function_calls>"#,
            // A missing quote must not consume a later attribute, and the closing quote must precede `>`.
            indoc! { r#"
                <atem:function_calls><atem:invoke name="f>
                <atem:parameter name="x"></atem:invoke></atem:function_calls>"#
            },
            r#"<atem:function_calls><atem:invoke name="f" extra="x"></atem:invoke></atem:function_calls>"#,
            indoc! { r#"
                <atem:function_calls><atem:invoke name="f">
                <atem:parameter name="x" extra="y">2</atem:parameter>
                </atem:invoke></atem:function_calls>"#
            },
            // Parameter names must be unique after decoding XML entities.
            indoc! { r#"
                <atem:function_calls><atem:invoke name="f">
                <atem:parameter name="x&amp;y">1</atem:parameter>
                <atem:parameter name="x&y">2</atem:parameter>
                </atem:invoke></atem:function_calls>"#
            },
            // A generic tool header cannot turn a reserved recipient into a function name.
            r#"<atem:function_calls><atem:invoke name="commentary"></atem:invoke></atem:function_calls>"#,
        ];
        for body in invalid {
            let sampled = tokens(renderer.tokenizer(), &format!(" to=tool<|message|>{body}<|eot|>"));
            assert!(
                matches!(
                    renderer.parse(&sampled),
                    Err(RendererError::MalformedResponse { message })
                        if message == "the tool call block at position 0 is not valid `<atem:function_calls>` markup",
                ),
                "{body}",
            );
        }
    }

    #[test]
    fn test_muse_renderer_parse_errors() {
        let renderer = renderer();

        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|eot|>x")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token at position 1 after the stop token",
        ));

        // A turn can continue after the end of a message only with another block header.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), " to=user<|message|>a<|eom|>é")),
            Err(RendererError::MalformedResponse { message })
                if message == "expected `<|start|>` at position 11",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|start|>user<|message|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "expected the header `assistant to={recipient}` in the block at position 0",
        ));

        // A header must lead into the body, which can end at a block delimiter or the end of sampling.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|start|>assistant to=user")),
            Err(RendererError::MalformedResponse { message })
                if message == "the block at position 0 ends before `<|message|>`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|start|>assistant to=user<|eom|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected control token at position 18",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), " to=user<|message|>Hi<|start|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected control token at position 11",
        ));

        assert!(matches!(
            renderer.parse(&[999]),
            Err(RendererError::Tokenizer(TokenizerError::Decoding { message }))
                if message == "unknown token identifier 999",
        ));
    }

    #[test]
    fn test_muse_renderer_parse_with_regions() {
        let call = ToolCall::new("f", JsonValue::parse(r#"{"x":1}"#).unwrap()).unwrap();
        let message = Message::new(Role::Assistant)
            .with_reasoning("Hm.")
            .with_commentary("Hi")
            .with_tool_call(call.clone())
            .with_tool_call(call.clone());
        assert_parsed_regions(&renderer(), &message);
        assert_parsed_regions(&renderer(), &Message::new(Role::Assistant).with_reasoning("Hm.").with_text("Hi"));

        // Blocks can have any order, and text can follow a tool call.
        let message = Message::new(Role::Assistant)
            .with_commentary("A")
            .with_reasoning("B")
            .with_tool_call(call.clone())
            .with_reasoning("C")
            .with_tool_call(call)
            .with_commentary("D")
            .with_text("E");
        assert_parsed_regions(&renderer(), &message);

        // The region of a text part excludes the header and the end of its block. An empty part has no region.
        assert_response_regions(
            &renderer(),
            renderer().tokenizer(),
            " to=user<|message|><|eom|><|start|>assistant to=user<|message|>b<|eot|>",
            &[("b", Region::Part { message: 0, part: 1 })],
        );

        // The token `<|eot|>` ends a block, and `<|end_of_text|>` does not.
        for (text, expected) in [
            (" to=self<|message|>a<|eot|>", " to=self<|message|>a<|eot|>"),
            (" to=self<|message|>a<|end_of_text|>", " to=self<|message|>a"),
        ] {
            let expected = [(expected, Region::Part { message: 0, part: 0 })];
            assert_response_regions(&renderer(), renderer().tokenizer(), text, &expected);
        }
    }

    #[test]
    fn test_muse_response_format() {
        let markup = "<atem:function_calls><atem:invoke name=\"q\">\
            <atem:parameter name=\"é\">q</atem:parameter></atem:invoke></atem:function_calls>";
        let call = ToolCall::new("q", object(vec![("é", JsonValue::String("q".to_string()))])).unwrap();
        let message = Message::new(Role::Assistant)
            .with_reasoning("é q")
            .with_commentary("qé")
            .with_tool_call(call)
            .with_text("q");
        assert_streamed(
            renderer().tokenizer(),
            MuseResponseFormat::default(),
            &format!(
                " to=self<|message|>é q<|eom|><|start|>assistant to=commentary<|message|>qé<|eom|>\
                <|start|>assistant to=q<|message|>{markup}<|eom|><|start|>assistant to=user<|message|>q<|eot|>",
            ),
            &message,
            &[
                ToolCallDelta::Argument("é".to_string()),
                ToolCallDelta::Value(ValueDelta::Literal("q".to_string())),
                ToolCallDelta::Name("q".to_string()),
            ],
        );

        // Reject a partial prefix as soon as the next text contradicts it or the marker closes the header.
        for next in ["q", "<|message|>"] {
            let mut parser = ResponseTextParser::new(MuseResponseFormat::default());
            assert_eq!(parser.process(" t"), Ok(Vec::new()));
            assert!(matches!(
                parser.process(next),
                Err(RendererError::MalformedResponse { message })
                    if message == "expected the header ` to={recipient}` in the block at position 0",
            ));
        }
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_muse_response_format_tool_call() {
        let mut origins = None;
        let mut parser = ResponseTextParser::new(MuseResponseFormat::default()).with_alignment(&mut origins);
        assert_eq!(
            parser.process(" to=tool<|message|>\n<atem:function_calls> <atem:invoke name=\"a&amp").unwrap(),
            [ResponseDelta::PartStart(ResponsePartKind::ToolCall)],
        );
        assert!(parser.process(";b.f\"><atem:parameter name=\"k&qu").unwrap().is_empty());

        // The prefix `12` can still be a number. Even after the space it can be followed by a unit.
        assert_eq!(
            parser.process("ot;\">12 ").unwrap(),
            [ResponseDelta::ToolCall(ToolCallDelta::Argument("k\"".to_string()))],
        );
        assert!(parser.process("kg</atem:param").unwrap().is_empty());
        assert_eq!(
            parser.process("eter>").unwrap(),
            [ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Literal("12 kg".to_string())))],
        );
        assert!(parser.process("</atem:invoke>\n</atem:function_calls> ").unwrap().is_empty());
        assert_eq!(
            parser.finish("<|eot|>").unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Name("a&b.f".to_string())),
                ResponseDelta::PartEnd,
                ResponseDelta::End(ResponseEnd::Stop),
            ],
        );

        let origins = origins.unwrap();
        assert_eq!(origins.sources(&[1..2]), Ok(vec![94..101]));
        assert_eq!(origins.sources(&[2..3]), Ok(vec![103..108]));
        assert_eq!(origins.sources(&[3..4]), Ok(vec![61..70]));
    }

    #[test]
    fn test_muse_response_format_argument_annotations() {
        let header = " to=tool<|message|>";
        let first = "\n<atem:function_calls><atem:invoke name=\"a&amp;b\"><atem:parameter name=\"x\">";
        let last = " { \"y\": 1e1 } </atem:parameter></atem:invoke></atem:function_calls>\n";
        let range = header.len()..header.len() + first.len() + last.len();

        // A complete invocation can also end at the end of input if the sampler omits the stop marker.
        for stop in ["<|eot|>", ""] {
            let mut annotations = None;
            let parser = ResponseTextParser::new(MuseResponseFormat::default());
            let mut stream = parser.with_argument_annotations(&mut annotations);
            stream.process(header).unwrap();
            stream.process(first).unwrap();
            stream.process(last).unwrap();
            stream.finish(stop).unwrap();

            let expected = ToolCallArguments::new(0, ArgumentSyntax::Native);
            assert_eq!(annotations.unwrap().entries(), &[(range.clone(), expected)]);
        }
    }

    #[test]
    fn test_muse_response_format_interrupted_name() {
        let parser = ResponseTextParser::new(MuseResponseFormat::default());
        assert_eq!(
            parser.finish(" to=tool<|message|><atem:function_calls><atem:invoke name=\"a&amp;b.f<|eo").unwrap(),
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::End(ResponseEnd::Interrupted { tool_name: Some("a&b.f".to_string()) }),
            ],
        );

        // A complete attribute still belongs to an unfinished invocation.
        let mut parser = ResponseTextParser::new(MuseResponseFormat::default());
        parser.process(" to=tool<|message|><atem:function_calls><atem:invoke name=\"a&amp;b.f\">").unwrap();
        assert_eq!(
            parser.finish("<atem:parameter").unwrap(),
            [ResponseDelta::End(ResponseEnd::Interrupted { tool_name: Some("a&b.f".to_string()) })],
        );
    }
}
